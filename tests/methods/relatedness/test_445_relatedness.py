"""Release 4.45.0 regression tests for science/relatedness and stages/relatedness (I07).

Covers every verified bug fix, speedup, and peak-RAM cut from Audits A10, A36, and A39:
- M-B04 / A10-B01 / A39-01: 2-source child_terms observed mask (exact 0.0 on unobserved cells; 100%-missing rejection)
- M-B10 / A10-B06: ancestry.local_states(M=0) guard against SIGSEGV
- M-H09 / A10-B02: rate.estimate_rate bootstrap material units built at estimated rate (not supplied fallback)
- M-H09 / A10-B03: rate.estimate_rate rejects degenerate 1-3-site n=3 families (no used_families/CI blowup)
- A10-B04: 0-read sample never hijacks observed founders via exact-tie tie-breaking
- A10-B05: rate._exclude_inconsistent breaks ties by canonical table order (sample-order invariant)
- A10-B08 / A39-13: terms.family_terms finite on all-zero GL and p in {0, 1}
- A10-B09: ancestry.fit_sources own-site dosage init restores per-site REF/ALT swap invariance
- A10-B12: search.fit(N=0) and ancestry.source_warnings(depth=nan) edge cases
- A10-S01: _merge_one pre-checks acyclicity without mutation, drift, or version bumps
- M-P09 / A10-P01..P06: Numba _site_frequencies/_expectations, screen_all, pair_tables, _bootstrap GEMM,
  class_kernels packed-55 & symmetry, and spaced_sites exact equivalence
- M-R06 / A10-P07 / A36-14: windowed loo_frequencies in evidence_pass, streaming combine_with_sources,
  and calibrated working_set_bytes in stages/relatedness/tasks.py.
"""

from __future__ import annotations

import math
import subprocess
import sys
import warnings
from types import SimpleNamespace

import numpy as np
from numba.typed import List
from support import rate_reference

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.evidence.read_sharing import ReadSharing
from haplotype_reconstruction.science.relatedness import (
    ancestry,
    class_kernels,
    family_kernels,
    rate,
    run,
    search,
    terms,
)
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters, RateParameters
from haplotype_reconstruction.science.relatedness.partition import _Partition
from haplotype_reconstruction.stages.evidence import records as evidence_records
from haplotype_reconstruction.stages.relatedness import evidence_pass as ep_mod
from haplotype_reconstruction.stages.relatedness import tasks as rel_tasks
from haplotype_reconstruction.store.protocol import publish
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.relatedness import _builders as B


def _make_gl_from_geno(geno: np.ndarray, depth: float, rng: np.random.Generator, err: float = 0.01):
    """Simulate genotype likelihoods [N, M, 3] and observation mask [N, M] from true dosages."""
    n_samples, n_sites = geno.shape
    dp = rng.poisson(depth, size=(n_samples, n_sites))
    obs = dp > 0
    p_alt = np.where(geno == 0, err, np.where(geno == 2, 1.0 - err, 0.5))
    alt = rng.binomial(dp, p_alt)
    ref = dp - alt
    log_e = math.log(err)
    log_1me = math.log(1.0 - err)
    log_half = math.log(0.5)
    ll = np.stack([alt * log_e + ref * log_1me, dp * log_half, ref * log_e + alt * log_1me], axis=2)
    ll -= ll.max(axis=2, keepdims=True)
    gl = np.where(obs[..., None], np.exp(ll), 1.0)
    return gl, obs


# ---------------------------------------------------------------------------
# P0: M-B04 / A10-B01 / A39-01 — 2-source child_terms observed mask
# ---------------------------------------------------------------------------


def test_two_source_child_terms_unobserved_cells_emit_exact_zero():
    """Unobserved cells in 2-source child_terms emit exact 0.0 (unpacked 100 and packed 55), eliminating 1x bias."""
    rng = np.random.default_rng(44501)
    n_sites = 400
    a_f = np.where(np.arange(n_sites) % 4 == 0, 0.02, rng.uniform(0.15, 0.85, n_sites))
    g_true = rng.binomial(2, a_f)[None, :]
    gl, obs = _make_gl_from_geno(g_true, depth=1.0, rng=rng)
    scaled = terms.scaled_likelihoods(gl, obs)
    # Pure-A local state and F2-like local state both must score exact 0.0 wherever obs == False.
    for state_vec in ([1.0, 0.0, 0.0], [0.25, 0.5, 0.25], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]):
        others = np.broadcast_to(np.asarray(state_vec, dtype=np.float64), (1, n_sites, 3)).copy()
        ct_full = ancestry.child_terms(scaled, others, 0.01, 1e-300, observed=obs)
        ct_pack = ancestry.child_terms(scaled, others, 0.01, 1e-300, observed=obs, packed=True)
        unobs = ~obs[0]
        assert int(unobs.sum()) > 50
        # Unobserved sites emit exact 0.0 by construction (zero reads => zero log-likelihood contribution).
        assert np.all(ct_full[0, unobs, :] == 0.0)
        assert np.all(ct_pack[0, unobs, :] == 0.0)
        # Packed upper-triangle entries equal unpacked entries exactly on observed sites too.
        idx = 0
        for u in range(10):
            for v in range(u, 10):
                np.testing.assert_array_equal(ct_pack[0, :, idx], ct_full[0, :, 10 * u + v])
                idx += 1


def test_two_source_missing_samples_are_not_absorbed_into_f2_or_merged():
    """100%-missing samples stay singletons with member_support == 0.0 in 2-source mode (and packed == unpacked)."""
    rng = np.random.default_rng(44502)
    m_sites = 800
    a_freq = np.where(np.arange(m_sites) % 4 == 0, 0.02, rng.uniform(0.15, 0.85, m_sites))
    b_freq = np.where(np.arange(m_sites) % 4 == 0, 0.98, rng.uniform(0.15, 0.85, m_sites))
    pos = np.arange(m_sites, dtype=np.float64) * 50_000.0
    coords = pos * 1e-7  # 4.0 Morgans total

    def transmit(h1, h2):
        step = np.diff(coords)
        flips = rng.random(m_sites - 1) < (0.5 * (1.0 - np.exp(-2.0 * step)))
        state = np.empty(m_sites, dtype=np.int64)
        state[0] = int(rng.integers(0, 2))
        state[1:] = (state[0] + np.cumsum(flips)) & 1
        return np.where(state == 1, h2, h1)

    pa0 = (rng.binomial(1, a_freq), rng.binomial(1, a_freq))
    pa1 = (rng.binomial(1, a_freq), rng.binomial(1, a_freq))
    pb0 = (rng.binomial(1, b_freq), rng.binomial(1, b_freq))
    pb1 = (rng.binomial(1, b_freq), rng.binomial(1, b_freq))
    f1_0 = (transmit(*pa0), transmit(*pb0))
    f1_1 = (transmit(*pa1), transmit(*pb1))
    haps = [pa0, pa1, pb0, pb1, f1_0, f1_1]
    for _ in range(5):  # F2 sibship (indices 6..10)
        haps.append((transmit(*f1_0), transmit(*f1_1)))
    for _ in range(3):  # pure-A sibship (indices 11..13)
        haps.append((transmit(*pa0), transmit(*pa1)))
    for _ in range(2):  # completely unobserved samples (indices 14, 15)
        haps.append((np.zeros(m_sites, dtype=np.int64), np.zeros(m_sites, dtype=np.int64)))

    geno = np.stack([h1 + h2 for h1, h2 in haps], axis=0)
    gl, obs = _make_gl_from_geno(geno, depth=8.0, rng=rng)
    obs[14:] = False
    gl[14:] = 1.0
    p_hat = np.clip(geno[:14].mean(axis=0) / 2.0, 0.05, 0.95)
    params = FamilyParameters(source_populations=2)

    child, log_prior, log_post = terms.family_terms(gl, obs, p_hat, params)
    scaled = terms.scaled_likelihoods(gl, obs, params).astype(np.float32)
    ct = run.ContigTerms(child, log_prior, log_post, coords, pos, scaled, obs)
    sids = tuple(f"S{i}" for i in range(len(haps)))

    # Path 1: unpacked apply_sources + concatenate_terms
    ct2, model = run.with_sources((ct,), params)
    assert np.all(ct2[0].ancestry_child[14:] == 0.0)
    ft_unpacked = run.concatenate_terms(sids, ("chr1",), ct2, params, model)
    res_unpacked = run.fit_families(ft_unpacked, params, sources=model)

    # Path 2: streaming combine_with_sources (packed 55-entry symmetric ancestry_child)
    ft_packed, model_packed = run.combine_with_sources(sids, ("chr1",), [ct], params, consume=True, packed=True)
    assert ft_packed.ancestry_child.shape == (len(haps), m_sites, ancestry.PACKED_PAIR_COUNT)
    res_packed = run.fit_families(ft_packed, params, sources=model_packed)

    for res in (res_unpacked, res_packed):
        # Empty samples 14 and 15 must each be isolated singletons with 0.0 support.
        assert res.family[14] != res.family[15]
        assert int((res.family == res.family[14]).sum()) == 1
        assert int((res.family == res.family[15]).sum()) == 1
        assert res.family[14] not in set(res.family[6:11])
        assert res.family[15] not in set(res.family[6:11])
        assert res.member_support[14] == 0.0
        assert res.member_support[15] == 0.0
        # Real F2 sibship remains intact.
        assert len(set(res.family[6:11].tolist())) == 1

    # Packed-55 streaming path must be scientifically identical to unpacked 100-entry path.
    np.testing.assert_array_equal(res_packed.family, res_unpacked.family)
    np.testing.assert_array_equal(res_packed.parents, res_unpacked.parents)
    np.testing.assert_allclose(res_packed.member_support, res_unpacked.member_support, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(res_packed.loglik, res_unpacked.loglik, rtol=1e-9, atol=1e-10)

    # All-missing cohort (N=6) in 2-source mode must yield 6 singletons with 0.0 support.
    n_miss, m_miss = 6, 120
    gl_m = np.ones((n_miss, m_miss, 3), dtype=np.float64)
    obs_m = np.zeros((n_miss, m_miss), dtype=np.bool_)
    p_m = np.full(m_miss, 0.5, dtype=np.float64)
    c_m, lp_m, lpo_m = terms.family_terms(gl_m, obs_m, p_m, params)
    ct_m = run.ContigTerms(
        c_m,
        lp_m,
        lpo_m,
        np.linspace(0.0, 2.0, m_miss),
        np.arange(m_miss, dtype=np.float64) * 5000.0,
        gl_m.astype(np.float32),
        obs_m,
    )
    ft_m, mod_m = run.combine_with_sources(tuple(f"M{i}" for i in range(n_miss)), ("c1",), [ct_m], params, consume=True)
    res_m = run.fit_families(ft_m, params, sources=mod_m)
    assert len(set(res_m.family.tolist())) == n_miss
    np.testing.assert_array_equal(res_m.member_support, np.zeros(n_miss))


# ---------------------------------------------------------------------------
# P0: M-B10 / A10-B06 — ancestry.local_states(M=0) no-SIGSEGV
# ---------------------------------------------------------------------------


def test_local_states_m0_does_not_segfault():
    """Calling exported ancestry.local_states with M=0 returns cleanly in-process and in a fresh subprocess."""
    em = np.empty((3, 0, 3), dtype=np.float64)
    shares = np.full((3, 3), 1.0 / 3.0, dtype=np.float64)
    coords = np.empty(0, dtype=np.float64)
    others = np.empty((3, 0, 3), dtype=np.float64)
    smoothed = np.empty((3, 0, 3), dtype=np.float64)
    ancestry.local_states(em, shares, coords, 4.0, others, smoothed)
    assert others.shape == (3, 0, 3) and smoothed.shape == (3, 0, 3)

    code = (
        "import numpy as np; from haplotype_reconstruction.science.relatedness import ancestry; "
        "em = np.empty((2, 0, 3)); sh = np.full((2, 3), 1.0/3.0); co = np.empty(0); "
        "ot = np.empty((2, 0, 3)); sm = np.empty((0, 0, 3)); "
        "ancestry.local_states(em, sh, co, 4.0, ot, sm); print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# P1: M-H09 / A10-B02 & A10-B03 — rate.py estimated-rate units & small families
# ---------------------------------------------------------------------------


def _simulate_rate_cohorts(rng, n_chr, chr_len_bp, m_chr, fam_sizes, true_rate_cm_mb=5.0, depth=12.0):
    """Build multi-family ContigTerms tuples with sequenced parents and Haldane crossovers."""
    true_c_bp = true_rate_cm_mb * 1e-8
    n_total = sum(2 + k for k in fam_sizes)
    family = np.empty(n_total, dtype=np.int64)
    parents_list = []
    offsets = []
    fid = 0
    off = 0
    for k in fam_sizes:
        offsets.append((off, k))
        family[off] = fid
        parents_list.append([-1, -1])
        fid += 1
        family[off + 1] = fid
        parents_list.append([-1, -1])
        fid += 1
        family[off + 2 : off + 2 + k] = fid
        parents_list.append([off, off + 1])
        fid += 1
        off += 2 + k
    parents = np.asarray(parents_list, dtype=np.int64)

    contig_data = []
    for _ in range(n_chr):
        pos = np.linspace(0.0, chr_len_bp, m_chr)
        p = rng.uniform(0.05, 0.95, m_chr)
        geno = np.empty((n_total, m_chr), dtype=np.int64)
        for o, k in offsets:
            uh1, uh2 = rng.binomial(1, p), rng.binomial(1, p)
            vh1, vh2 = rng.binomial(1, p), rng.binomial(1, p)
            geno[o] = uh1 + uh2
            geno[o + 1] = vh1 + vh2
            for j in range(k):
                n_u = int(rng.poisson(true_c_bp * chr_len_bp))
                n_v = int(rng.poisson(true_c_bp * chr_len_bp))
                bu = np.sort(rng.uniform(0.0, chr_len_bp, n_u))
                bv = np.sort(rng.uniform(0.0, chr_len_bp, n_v))
                pu = (np.searchsorted(bu, pos) + int(rng.integers(0, 2))) % 2
                pv = (np.searchsorted(bv, pos) + int(rng.integers(0, 2))) % 2
                geno[o + 2 + j] = np.where(pu == 0, uh1, uh2) + np.where(pv == 0, vh1, vh2)
        gl, obs = _make_gl_from_geno(geno, depth=depth, rng=rng, err=0.005)
        ch, lp, lpo = terms.family_terms(gl, obs, p)
        sc = terms.scaled_likelihoods(gl, obs).astype(np.float32)
        contig_data.append((pos, ch, lp, lpo, sc, obs))
    sids = tuple(f"S{i}" for i in range(n_total))
    contigs = tuple(f"chr{i + 1}" for i in range(n_chr))
    return sids, contigs, contig_data, family, parents


def test_rate_bootstrap_units_follow_estimated_rate_not_supplied_fallback():
    """A10-B02: 10x-low fallback still rescues 5 true Morgans; 10x-high fallback cannot fake-pass 0.5 true Morgans."""
    fast = RateParameters(
        rate_points=24,
        artefacts=((0.0, 20.0),),
        error_rates=(0.0, 0.01),
        bootstrap_replicates=150,
        minimum_determined_sites=500.0,
    )
    # 1) 5 true Morgans (5 x 20 Mb at 5 cM/Mb), 4 families: supplied 0.5, 5.0, 50.0 must all agree and pass.
    sids, contigs, data_5m, fam_5m, par_5m = _simulate_rate_cohorts(
        np.random.default_rng(44503),
        n_chr=5,
        chr_len_bp=20e6,
        m_chr=700,
        fam_sizes=[10, 10, 10, 10],
    )
    fits_5m = {}
    for supplied in (0.5, 5.0, 50.0):
        cts = tuple(
            run.ContigTerms(ch, lp, lpo, pos * (supplied * 1e-8), pos, sc, obs) for pos, ch, lp, lpo, sc, obs in data_5m
        )
        ft = run.concatenate_terms(sids, contigs, cts)
        fits_5m[supplied] = rate.estimate_rate(ft, fam_5m, par_5m, fast)
    for supplied, rf in fits_5m.items():
        assert rf.interval_kind == "family_unit", (supplied, rf.gate_reason)
        assert rf.gate_passed, (supplied, rf.gate_reason)
        np.testing.assert_allclose(rf.estimate, fits_5m[5.0].estimate, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(rf.interval, fits_5m[5.0].interval, rtol=1e-9, atol=1e-10)

    # 2) 0.5 true Morgans (1 x 10 Mb at 5 cM/Mb), 4 families: supplied 50.0 (10x high) must NOT fake-pass.
    sids_s, contigs_s, data_05m, fam_05m, par_05m = _simulate_rate_cohorts(
        np.random.default_rng(44504),
        n_chr=1,
        chr_len_bp=10e6,
        m_chr=1200,
        fam_sizes=[14, 14, 14, 14],
    )
    fits_05m = {}
    for supplied in (5.0, 50.0):
        cts = tuple(
            run.ContigTerms(ch, lp, lpo, pos * (supplied * 1e-8), pos, sc, obs)
            for pos, ch, lp, lpo, sc, obs in data_05m
        )
        ft = run.concatenate_terms(sids_s, contigs_s, cts)
        rf = rate.estimate_rate(ft, fam_05m, par_05m, fast)
        fits_05m[supplied] = rf
        # D03-33: continuous Student-t sandwich CI stays wide (half-width >> 25%) without hard count-5 regime switch.
        assert rf.interval_kind == "family_unit"
        assert not rf.gate_passed
        assert (rf.interval[1] - rf.interval[0]) / (2.0 * rf.estimate) > fast.maximum_half_width
    np.testing.assert_allclose(fits_05m[50.0].estimate, fits_05m[5.0].estimate, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(fits_05m[50.0].interval, fits_05m[5.0].interval, rtol=1e-9, atol=1e-10)


def test_rate_excludes_degenerate_n3_families_and_keeps_tight_ci():
    """A10-B03 + D03-32/D03-14: 3-sib sequenced families contribute negligible Fisher info (N_eff ~ 2, tight CI,
    conservative Empirical-Bayes shrinkage) without needing a hard n < 4 family cliff."""
    fast = RateParameters(
        rate_points=24,
        artefacts=((0.0, 20.0),),
        error_rates=(0.0, 0.01),
        bootstrap_replicates=200,
        minimum_determined_sites=500.0,
    )
    sids, contigs, data, fam, par = _simulate_rate_cohorts(
        np.random.default_rng(44505),
        n_chr=5,
        chr_len_bp=20e6,
        m_chr=800,
        fam_sizes=[12, 12, 3, 3, 3],
        depth=20.0,
    )
    cts = tuple(run.ContigTerms(ch, lp, lpo, pos * 5e-8, pos, sc, obs) for pos, ch, lp, lpo, sc, obs in data)
    ft = run.concatenate_terms(sids, contigs, cts)
    rf = rate.estimate_rate(ft, fam, par, fast)
    assert rf.effective_families < 2.6, f"degenerate n=3 families inflated N_eff: {rf.effective_families}"
    assert rf.gate_passed, rf.gate_reason
    assert rf.interval[1] < 12.0, f"CI upper bound exploded: {rf.interval}"
    assert rf.interval[0] > 2.0, f"CI lower bound collapsed: {rf.interval}"
    # Empirical-Bayes adoption sees N_eff ~ 2.4 (<< 5) and shrinks heavily toward supplied rate (1.0 cM/Mb).
    dec = rate.decide(rf, contigs, supplied_rate=1.0, map_free_contigs=contigs, rate_estimate="adopt", parameters=fast)
    assert dec.working_rate_cm_per_mb < 1.25, f"degenerate n=3 families caused aggressive adoption: {dec.working_rate_cm_per_mb}"


# ---------------------------------------------------------------------------
# P1: A10-B04 — 0-read sample never hijacks observed founders
# ---------------------------------------------------------------------------


def test_unobserved_sample_does_not_hijack_observed_founders():
    """A10-B04: 0-read samples stay isolated singletons and never absorb observed parents leaving for a singleton."""
    rng = np.random.default_rng(44506)
    m_sites = 800
    p = rng.uniform(0.15, 0.85, m_sites)
    h0 = (rng.binomial(1, p), rng.binomial(1, p))
    h1 = (rng.binomial(1, p), rng.binomial(1, p))
    haps = [h0, h1]
    for _ in range(5):
        ka = np.where(rng.integers(0, 2, m_sites) == 0, h0[0], h0[1])
        kb = np.where(rng.integers(0, 2, m_sites) == 0, h1[0], h1[1])
        haps.append((ka, kb))
    # Two completely unobserved samples (indices 7, 8)
    haps.append((np.zeros(m_sites, dtype=np.int64), np.zeros(m_sites, dtype=np.int64)))
    haps.append((np.zeros(m_sites, dtype=np.int64), np.zeros(m_sites, dtype=np.int64)))

    geno = np.stack([a + b for a, b in haps], axis=0)
    gl, obs = _make_gl_from_geno(geno, depth=10.0, rng=rng)
    obs[7:] = False
    gl[7:] = 1.0
    child, lp, lpost = terms.family_terms(gl, obs, p)
    coords = np.linspace(0.0, 2.0, m_sites)
    ct = run.ContigTerms(
        child,
        lp,
        lpost,
        coords,
        np.arange(m_sites, dtype=np.float64) * 5000.0,
        terms.scaled_likelihoods(gl, obs).astype(np.float32),
        obs,
    )
    sids = tuple(f"S{i}" for i in range(len(haps)))
    ft = run.concatenate_terms(sids, ("chr1",), (ct,))
    res = run.fit_families(ft)

    # Empty samples 7 and 8 must remain isolated singletons; founders 0 and 1 must not merge with them.
    assert res.family[7] != res.family[8]
    assert int((res.family == res.family[7]).sum()) == 1
    assert int((res.family == res.family[8]).sum()) == 1
    assert res.family[0] != res.family[7] and res.family[0] != res.family[8]
    assert res.family[1] != res.family[7] and res.family[1] != res.family[8]

    # Directly verify best_placement returns -1 (not the empty family) on exact tie with solo.
    part = _Partition(child.copy(), lp.copy(), lpost.copy())
    part.singletons()
    for obs_idx in range(7):
        _, target = part.best_placement(obs_idx)
        assert target not in (int(part.of[7]), int(part.of[8]))


# ---------------------------------------------------------------------------
# P1: A10-B05 — rate._exclude_inconsistent sample-order invariance
# ---------------------------------------------------------------------------


def test_exclude_inconsistent_tie_break_is_sample_order_invariant():
    """A10-B05: permuting family IDs on tied inconsistent groups keeps the exact same table group."""
    r_len = len(rate.rate_grid())
    prof_ok = -((np.arange(r_len) - 20.0) ** 2)
    prof_bad = -((np.arange(r_len) - 5.0) ** 2)
    tbl_ok = np.broadcast_to(prof_ok, (1, 1, 1, r_len)).copy()
    tbl_bad = np.broadcast_to(prof_bad, (1, 1, 1, r_len)).copy()

    fams_a = [
        rate._Family(0, 6, "xor", 15, tbl_ok, 200.0),
        rate._Family(1, 6, "xor", 15, tbl_ok, 200.0),
        rate._Family(2, 6, "xor", 15, tbl_bad, 200.0),
        rate._Family(3, 6, "xor", 15, tbl_bad, 200.0),
    ]
    fams_b = [
        rate._Family(3, 6, "xor", 15, tbl_ok, 200.0),
        rate._Family(2, 6, "xor", 15, tbl_ok, 200.0),
        rate._Family(1, 6, "xor", 15, tbl_bad, 200.0),
        rate._Family(0, 6, "xor", 15, tbl_bad, 200.0),
    ]
    kept_a, _ = rate._exclude_inconsistent(fams_a, 10.0)
    kept_b, _ = rate._exclude_inconsistent(fams_b, 10.0)
    assert len(kept_a) == len(kept_b) == 2
    sum_a = sum(item.table for item in kept_a)
    sum_b = sum(item.table for item in kept_b)
    np.testing.assert_allclose(sum_a, sum_b, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# Medium / Low Bugs: A10-B08, A10-B09, A10-B12, A10-S01
# ---------------------------------------------------------------------------


def test_family_terms_finite_on_zero_gl_and_boundary_p():
    """A10-B08 / A39-13: zero-sum GL and p in {0, 1} emit finite log_prior and log_posterior with zero warnings."""
    gl = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]])
    obs = np.ones((1, 3), dtype=np.bool_)
    p = np.array([0.5, 0.0, 1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        child, lp, lpost = terms.family_terms(gl, obs, p)
    assert not caught
    assert np.all(np.isfinite(child))
    assert np.all(np.isfinite(lp))
    assert np.all(np.isfinite(lpost))


def test_fit_sources_own_dosage_init_is_per_site_ref_alt_swap_invariant():
    """A10-B09: swapping REF/ALT on non-picked sites flips f -> 1 - f with zero inverted polarities."""
    rng = np.random.default_rng(44508)
    m_sites, n_samples = 500, 30
    m_vals = np.clip(rng.normal(0.5, 0.12, n_samples), 0.2, 0.8)
    pol = rng.integers(0, 2, m_sites)
    a_true = np.where(pol == 0, 0.02, 0.98)
    b_true = np.where(pol == 0, 0.98, 0.02)
    geno = np.empty((n_samples, m_sites), dtype=np.int64)
    for n in range(n_samples):
        s1 = np.repeat(rng.binomial(1, m_vals[n], 10), m_sites // 10)
        s2 = np.repeat(rng.binomial(1, m_vals[n], 10), m_sites // 10)
        geno[n] = rng.binomial(1, np.where(s1 == 0, a_true, b_true)) + rng.binomial(
            1, np.where(s2 == 0, a_true, b_true)
        )
    gl, obs = _make_gl_from_geno(geno, depth=6.0, rng=rng)
    scaled = terms.scaled_likelihoods(gl, obs).astype(np.float32)
    p_hat = np.clip(geno.mean(axis=0) / 2.0, 0.05, 0.95)
    ch, lp, lpo = terms.family_terms(gl, obs, p_hat)
    coords = np.linspace(0.0, 2.0, m_sites)
    pos = np.arange(m_sites, dtype=np.float64) * 5000.0
    params = FamilyParameters(source_populations=2, source_fit_sites=200)
    ct = run.ContigTerms(ch, lp, lpo, coords, pos, scaled, obs)
    picks = ancestry._subsample((ct,), params.source_fit_sites)[0]
    in_pick = np.zeros(m_sites, dtype=np.bool_)
    in_pick[picks] = True

    mod1 = ancestry.fit_sources((ct,), params)
    scaled_sw = scaled.copy()
    scaled_sw[:, ~in_pick, :] = scaled_sw[:, ~in_pick, ::-1]
    ct_sw = run.ContigTerms(ch, lp, lpo, coords, pos, scaled_sw, obs)
    mod2 = ancestry.fit_sources((ct_sw,), params)

    # Picked sites are untouched so z is identical; non-picked sites must satisfy f_swap == 1 - f.
    np.testing.assert_allclose(mod2.sample_shares, mod1.sample_shares, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(
        mod2.frequencies[0][:, ~in_pick],
        1.0 - mod1.frequencies[0][:, ~in_pick],
        rtol=1e-9,
        atol=1e-10,
    )


def test_edge_cases_n0_fit_nan_depth_warning_and_cyclic_merge_no_mutation():
    """A10-B12 & A10-S01: search.fit(N=0), source_warnings(depth=nan), and cyclic _merge_one leaves state untouched."""
    # N = 0 fit
    empty_fit = search.fit(np.empty((0, 10, 9)), np.zeros((10, 3)), np.empty((0, 10, 3)), (), max_sweeps=5)
    assert empty_fit.members == () and empty_fit.parents.shape == (0, 2) and empty_fit.converged

    # NaN depth triggers low-depth warning
    w_nan = ancestry.source_warnings(0.5, float("nan"), FamilyParameters(source_populations=2))
    assert len(w_nan) == 1

    # Cyclic merge pre-check leaves shared_sum, versions, and S untouched
    rng = np.random.default_rng(44509)
    n_s, m_s = 4, 200
    c_raw = rng.uniform(-5.0, 0.0, (n_s, m_s, 9))
    c_raw = 0.5 * (c_raw + c_raw.reshape(n_s, m_s, 3, 3).transpose(0, 1, 3, 2).reshape(n_s, m_s, 9))
    c_raw[3] = c_raw[2]
    logpi = np.log(np.full((m_s, 3), [0.25, 0.5, 0.25]))
    logpost = np.log(np.full((n_s, m_s, 3), [0.25, 0.5, 0.25]))
    part = _Partition(c_raw, logpi, logpost)
    part.singletons()
    f0, f2, f3 = int(part.of[0]), int(part.of[2]), int(part.of[3])
    part.slots[f0] = [3, -1]
    part.ll[f0] = part.score(f0)
    part.touch(f0)
    part.slots[f2] = [0, -1]
    part.ll[f2] = part.score(f2)
    part.touch(f2)
    v_before = (int(part.version[f2]), int(part.version[f3]))
    shared_before = bool(part.shared_sum[f2])
    s_before = part.S[f2].copy()
    assert search._merge_one(part) == 0
    assert (int(part.version[f2]), int(part.version[f3])) == v_before
    assert bool(part.shared_sum[f2]) is shared_before
    np.testing.assert_array_equal(part.S[f2], s_before)


# ---------------------------------------------------------------------------
# Speedups & Peak-RAM Cuts: A10-P01..P07 & A36-14 equivalence checks
# ---------------------------------------------------------------------------


def test_speedup_kernels_match_reference_mathematics():
    """Verify numerical equivalence for _site_frequencies, screen_all, pair_tables, _bootstrap, class_kernels."""
    rng = np.random.default_rng(44510)

    # 1) _site_frequencies Numba vs pure-NumPy EM reference (float32 and float64)
    n_s, m_s = 25, 80
    g32 = rng.uniform(0.05, 1.0, (n_s, m_s, 3)).astype(np.float32)
    obs = rng.random((n_s, m_s)) > 0.15
    z = rng.dirichlet([1.0, 1.0, 1.0], n_s)
    start = rng.uniform(0.1, 0.9, (2, m_s))
    f_got32 = ancestry._site_frequencies(g32, obs, z, start, 10, 0.01)
    f_got64 = ancestry._site_frequencies(g32.astype(np.float64), obs, z, start, 10, 0.01)
    # Independent pure-NumPy reference
    g64 = g32.astype(np.float64)
    w = obs.astype(np.float64)
    f_ref = start.copy()
    for _ in range(10):
        alt = np.zeros((2, m_s))
        ref = np.zeros((2, m_s))
        total = np.zeros((n_s, m_s))
        parts = []
        for s_idx, (f1, f2) in enumerate(((f_ref[0], f_ref[0]), (f_ref[0], f_ref[1]), (f_ref[1], f_ref[1]))):
            j00 = ((1 - f1) * (1 - f2))[None] * g64[..., 0]
            j10 = (f1 * (1 - f2))[None] * g64[..., 1]
            j01 = ((1 - f1) * f2)[None] * g64[..., 1]
            j11 = (f1 * f2)[None] * g64[..., 2]
            like = j00 + j10 + j01 + j11
            joint = z[:, s_idx, None] * like
            total += joint
            parts.append((joint, (j10 + j11) / np.maximum(like, 1e-300), (j01 + j11) / np.maximum(like, 1e-300)))
        total = np.maximum(total, 1e-300)
        for s_idx, (joint, h1, h2) in enumerate(parts):
            r = w * joint / total
            for src, dose in ((0 if s_idx < 2 else 1, h1), (0 if s_idx < 1 else 1, h2)):
                alt[src] += (r * dose).sum(axis=0)
                ref[src] += (r * (1.0 - dose)).sum(axis=0)
        f_ref = ancestry._frequencies(alt, ref, 0.01)
    np.testing.assert_allclose(f_got32, f_ref, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(f_got64, f_ref, rtol=1e-9, atol=1e-10)

    # 2) screen_all upper-triangle prange matches screen_one pair by pair across odd/even N and tile sizes
    for n_f, tile in ((1, 4), (17, 4), (35, 16)):
        m_k = 30
        c_arr = rng.uniform(-4.0, 0.0, (n_f, m_k, 9))
        logpi = np.log(rng.dirichlet([1.0, 1.0, 1.0], m_k))
        s_list = List([np.ascontiguousarray(c_arr[i]) for i in range(n_f)])
        w_mat = np.ascontiguousarray((logpi[:, :, None] + logpi[:, None, :]).reshape(m_k, 9))
        mm = np.empty((n_f, m_k))
        aa = np.empty((n_f, m_k, 9), dtype=np.float32)
        yy = np.empty((n_f, m_k))
        yy3 = np.empty((n_f, m_k, 3), dtype=np.float32)
        family_kernels.screen_shapes(s_list, np.arange(n_f, dtype=np.int64), w_mat / 2.0, logpi, mm, aa, yy, yy3)
        base = mm.sum(axis=1)
        out_all = np.full(n_f * (n_f - 1) // 2, np.nan)
        family_kernels.screen_all(s_list, w_mat, mm, aa, base, n_f, tile, out_all)
        for f_i in range(n_f - 1):
            others = np.arange(f_i + 1, n_f, dtype=np.int64)
            out_one = np.empty(len(others))
            family_kernels.screen_one(s_list, w_mat, mm, aa, base, f_i, others, out_one)
            lo_idx = f_i * (2 * n_f - f_i - 1) // 2
            np.testing.assert_allclose(out_all[lo_idx : lo_idx + len(others)], out_one, rtol=1e-9, atol=1e-10)

    # 3) the shipped rate._pair_tables_window (hoisted exp()) matches the plain chain oracle for xor=False and True
    n_p, m_r = 4, 80
    base_r = rng.uniform(-10.0, 0.0, (m_r, 9))
    base_r[:, 4] += 30.0
    c_r = rng.uniform(-1.0, 0.0, (n_p, m_r, 9))
    g_r = rng.uniform(0.1, 1.0, (n_p, m_r, 3))
    obs_r = np.ones((n_p, m_r), dtype=np.bool_)
    pos_r = np.sort(rng.uniform(0.0, 20e6, m_r))
    unit_r = np.minimum((pos_r / 7e6).astype(np.int64), 2)
    pairs_r = np.array([[0, 1], [2, 3]], dtype=np.int64)
    rates_r = np.array([1e-8, 5e-8, 2e-7])
    rhos_r = np.array([0.0, 1e-6])
    ells_r = np.array([20e3, 200e3])
    epss_r = np.array([0.0, 0.03])
    for xor_flag in (False, True):
        ll_got, cnt = rate_reference.production_tables(
            xor_flag, base_r, base_r, c_r, g_r, obs_r, pos_r, unit_r, pairs_r, rates_r, rhos_r, ells_r, epss_r,
            0.5, 0.0, 3,
        )
        ll_ref = np.zeros_like(ll_got)
        for t_i in range(2):
            em_b = np.empty((m_r, 4))
            x_b = np.empty(m_r)
            u_b = np.empty(m_r, dtype=np.int64)
            n_sel, eff_sel = rate_reference.site_emissions(
                base_r,
                base_r,
                c_r[pairs_r[t_i, 0]],
                c_r[pairs_r[t_i, 1]],
                g_r[pairs_r[t_i, 0]],
                g_r[pairs_r[t_i, 1]],
                obs_r[pairs_r[t_i, 0]],
                obs_r[pairs_r[t_i, 1]],
                pos_r,
                unit_r,
                0.5,
                0.0,
                xor_flag,
                em_b,
                x_b,
                u_b,
            )
            np.testing.assert_allclose(cnt[t_i], eff_sel, rtol=1e-9, atol=1e-10)
            for z_i in range(2):
                for q_i in range(2):
                    for r_i in range(3):
                        rate_reference.chain_loglik(
                            em_b,
                            x_b,
                            u_b,
                            n_sel,
                            rates_r[r_i],
                            rhos_r[q_i],
                            ells_r[q_i],
                            xor_flag,
                            epss_r[z_i],
                            ll_ref[t_i, z_i, q_i, r_i],
                        )
        np.testing.assert_allclose(ll_got, ll_ref, rtol=1e-9, atol=1e-10)

    # 4) rate._bootstrap GEMM handles -inf without 0 * (-inf) = NaN
    r_grid = rate.rate_grid(RateParameters(rate_points=12))
    x_inf = -rng.uniform(1.0, 10.0, (4, 6, 2, 1, 12))
    x_inf[:, :, 0, 0, :] = -np.inf
    ci_inf, kind_inf = rate._bootstrap(x_inf, r_grid, RateParameters(rate_points=12, bootstrap_replicates=30))
    assert kind_inf == "family_unit" and np.all(np.isfinite(ci_inf))

    # 5) class_family_table & class_half_sib_tasks packed-55 == unpacked-100 (including deep underflow!)
    m_c, k_c, g_c = 12, 3, 10
    raw_a = rng.uniform(-10.0, -5.0, (m_c, g_c, g_c))
    raw_sym = 0.5 * (raw_a + raw_a.transpose(0, 2, 1))
    raw_sym[:, 0, 0] = -0.1
    sf_full = np.ascontiguousarray(170.0 * raw_sym.reshape(m_c, g_c * g_c))
    iu, iv = np.triu_indices(g_c)
    sf_pack = np.ascontiguousarray(170.0 * raw_sym[:, iu, iv])
    laws = rng.dirichlet(np.ones(g_c), (k_c, m_c))
    laws[1:, :, 0] = 0.0  # force deep underflow log-domain fallback
    laws[1:] /= laws[1:].sum(axis=2, keepdims=True)
    slot_laws = np.log(np.clip(laws[:1], 1e-300, 1.0))
    t_full = np.empty((k_c, k_c))
    t_pack = np.empty((k_c, k_c))
    class_kernels.class_family_table(sf_full, sf_full, 0.0, -1, -1, laws, slot_laws, 0, m_c, t_full)
    class_kernels.class_family_table(sf_pack, sf_pack, 0.0, -1, -1, laws, slot_laws, 0, m_c, t_pack)
    np.testing.assert_allclose(t_pack, t_full, rtol=1e-9, atol=1e-10)
    hs_full = np.empty((1, k_c, k_c, k_c))
    hs_pack = np.empty((1, k_c, k_c, k_c))
    class_kernels.class_half_sib_tasks(List([sf_full, sf_full]), np.array([0]), np.array([1]), laws, 0, m_c, hs_full)
    class_kernels.class_half_sib_tasks(List([sf_pack, sf_pack]), np.array([0]), np.array([1]), laws, 0, m_c, hs_pack)
    np.testing.assert_allclose(hs_pack, hs_full, rtol=1e-9, atol=1e-10)

    # 6) spaced_sites Numba kernel preserves minimum gap >= reach_bp and chromosome-mirror symmetry
    pos_sp = np.cumsum(rng.integers(10, 400, size=500)).astype(np.int64)
    sites_sp = np.arange(len(pos_sp), dtype=np.int64)
    fwd = run.spaced_sites(sites_sp, pos_sp, 500)
    assert np.all(np.diff(pos_sp[fwd]) >= 500)
    rev_pos = pos_sp[-1] - pos_sp[::-1]
    rev = run.spaced_sites(sites_sp, rev_pos, 500)
    np.testing.assert_array_equal(fwd, (len(pos_sp) - 1 - rev)[::-1])


def test_evidence_pass_uses_windowed_loo_and_tasks_declares_working_set(tmp_path, monkeypatch):
    """M-R06 / A10-P07 / A36-14: evidence_pass skips dense loo_frequencies & tasks sets working_set_bytes."""
    store = CheckpointStore(tmp_path, nthreads=1)
    sample_ids = ("s0", "s1", "s2", "s3")
    n, m = len(sample_ids), 1000
    pos = np.arange(m, dtype=np.int64) * 2000
    p = np.full(m, 0.4, dtype=np.float64)
    cohort = B.hw_law(p)
    rng = np.random.default_rng(44511)
    loo = np.clip(rng.uniform(0.1, 0.45, size=(n, m, 2)), 0.05, 0.45).astype(np.float32)
    gl = rng.uniform(0.1, 1.0, size=(n, m, 3))
    obs = np.ones((n, m), dtype=np.bool_)
    ident = "ev-c1"
    f = store.contig("c1")
    publish(
        f,
        evidence_records.EVIDENCE,
        ident,
        dict(
            schema=evidence_records.SCHEMA,
            gl_encoding="dense",
            sample_ids=list(sample_ids),
            positions=pos,
            likelihoods=gl,
            observed=obs,
            cohort_frequencies=cohort,
            loo_frequencies=loo,
            search_alleles_reversed=False,
        ),
    )
    z = np.zeros(2, dtype=np.float64)
    sharing = ReadSharing(
        jackknife=None,
        edges=np.array([0, 500, 2000], dtype=np.int64),
        excess=z,
        standard_error=z,
        retained=np.array([False, False], dtype=np.bool_),
        phi_bins=z,
        range_bp=0,
        applied_tail=None,
        status="none_detected",
        pairs=np.array([10, 10], dtype=np.int64),
        samples=n,
        sites=m,
        dispersion=1.0,
        excess_dispersion=0.0,
        pooled=z,
        pooled_se=z,
        split=z,
        split_se=z,
        split_share=z,
        split_determined=np.array([True, True], dtype=np.bool_),
        pair_depth_ratio=z,
        intensity_scale=z,
        clipped=z,
        unseparated=z,
        depth_spread=0.0,
        omitted=0.0,
        omitted_upper=0.0,
        correction=0.0,
        horizon_bp=2000,
        neighbour_weight=0.0,
        neighbour_weight_se=0.0,
        poisson_dispersion=1.0,
        poisson_dispersion_se=0.0,
    )
    evidence_records.write_read_sharing(f, sharing, ident)

    requested_items = []
    real_read_items = ep_mod.read_items

    def spy_read_items(file, key, identity, items, **kwargs):
        requested_items.append(tuple(items))
        return real_read_items(file, key, identity, items, **kwargs)

    monkeypatch.setattr(ep_mod, "read_items", spy_read_items)
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    params = FamilyParameters(max_contig_sites=50)
    inputs = (ep_mod.EvidenceInput("c1", ident, gmap),)
    got = ep_mod.evidence_pass(
        tmp_path,
        inputs,
        sample_ids,
        lambda item, ev: run.contig_terms(ev, item.genetic_map, params, outlier_rate=0.05),
    )[0]
    # read_items in _read must NEVER eagerly load dense loo_frequencies!
    assert requested_items
    assert all("loo_frequencies" not in items for items in requested_items)

    # Windowed result must match dense reference identically.
    dense_ev = B.evidence(gl, obs, cohort, pos, loo=loo)
    want = run.contig_terms(dense_ev, gmap, params, outlier_rate=0.05)
    np.testing.assert_allclose(got.child, want.child, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(got.log_posterior, want.log_posterior, rtol=1e-9, atol=1e-10)

    # tasks.py declares calibrated working_set_bytes scaling with sample count and source_populations.
    ctx1 = SimpleNamespace(
        scratch=None,
        root=tmp_path,
        resolved=SimpleNamespace(
            sample_ids=tuple(f"s{i}" for i in range(100)),
            contigs=("c1", "c2"),
            parameters=SimpleNamespace(relatedness=FamilyParameters(source_populations=1)),
        ),
        maps=None,
        manifest={"ties": {"reverse": False}},
        cores=8,
    )
    ctx2 = SimpleNamespace(
        scratch=None,
        root=tmp_path,
        resolved=SimpleNamespace(
            sample_ids=tuple(f"s{i}" for i in range(100)),
            contigs=("c1", "c2"),
            parameters=SimpleNamespace(relatedness=FamilyParameters(source_populations=2)),
        ),
        maps=None,
        manifest={"ties": {"reverse": False}},
        cores=8,
    )
    t1 = rel_tasks.task("rel", ctx1)
    t2 = rel_tasks.task("rel", ctx2)
    assert t1.resources.working_set_bytes > 0
    assert t2.resources.working_set_bytes > t1.resources.working_set_bytes


def test_adv2_f5_expectations_zero_samples_initializes_alt_ref():
    """ADV-2 F5: _expectations_kernel and _expectations zero-fill alt/ref when N == 0 and M > 0."""
    m = 7
    gl = np.empty((0, m, 3), dtype=np.float64)
    obs = np.empty((0, m), dtype=np.bool_)
    z = np.empty((0, 3), dtype=np.float64)
    a = np.full(m, 0.3, dtype=np.float64)
    b = np.full(m, 0.7, dtype=np.float64)
    mass = np.empty((0, 3), dtype=np.float64)
    alt = np.full((2, m), np.nan, dtype=np.float64)
    ref = np.full((2, m), np.nan, dtype=np.float64)

    ll = ancestry._expectations_kernel(
        ancestry._ro_array(gl),
        ancestry._ro_array(obs),
        ancestry._ro_array(z),
        ancestry._ro_array(a),
        ancestry._ro_array(b),
        mass,
        alt,
        ref,
    )
    assert ll == 0.0
    np.testing.assert_array_equal(alt, np.zeros((2, m), dtype=np.float64))  # exact: zero-filled by construction
    np.testing.assert_array_equal(ref, np.zeros((2, m), dtype=np.float64))  # exact: zero-filled by construction

    ll2, mass2, alt2, ref2 = ancestry._expectations(gl, np.empty((0, m), dtype=np.float64), z, a, b)
    assert ll2 == 0.0 and mass2.shape == (0, 3)
    np.testing.assert_array_equal(alt2, np.zeros((2, m), dtype=np.float64))  # exact: zero-filled by construction
    np.testing.assert_array_equal(ref2, np.zeros((2, m), dtype=np.float64))  # exact: zero-filled by construction
