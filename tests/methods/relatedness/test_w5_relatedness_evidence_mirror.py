"""Wave 5 scientific, symmetry, and contract-isolation tests:
- B-018: 3-generation acyclic parent assignment & mask-keyed _slot_logliks cache invalidation
- B-020: deterministic spectral two-source ancestry fit (sample-perm, 0/1-swap, mirror invariance)
- B-129: read_sharing occupied mask uses w1[1:] > 0 (for range rule & SharingJackknife)
- B-135: calibration._cal_hmm_bins wide-block chromosome-mirror invariance
- B-140 / B-271: spaced_sites, support_axis, _correlation_curves, _two_means mirror & perm invariance
- B-243: contracts/{evidence,assembly,painting} have zero top-level runtime science.* imports & preserve payload round-trips
"""

from __future__ import annotations

import ast
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from haplotype_reconstruction.contracts.evidence import (
    EvidenceDecisions,
    FixedFitDetails,
    ReadModelDecision,
    ReadModelFit,
    SampleQualityDecision,
    SiteQualityDecision,
)
from haplotype_reconstruction.contracts.payload import from_payload, to_payload
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.evidence import read_sharing as rs_mod
from haplotype_reconstruction.science.painting import states as painting_states
from haplotype_reconstruction.science.pedigree import map_scale
from haplotype_reconstruction.science.pedigree.map_scale_parameters import MapScaleParameters
from haplotype_reconstruction.science.relatedness import ancestry, search
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.partition import _Partition
from haplotype_reconstruction.science.relatedness.run import ContigTerms, spaced_sites, support_axis
from haplotype_reconstruction.science.shared import calibration, material, reads, symmetry
from tests.methods.relatedness import _builders as B


# ---------------------------------------------------------------------------
# B-018: 3-generation acyclic parent assignment & _slot_logliks cache invalidation
# ---------------------------------------------------------------------------


def test_b018_three_generation_excludes_descendants_before_candidate_selection():
    """When family f's highest-gain non-member is its own descendant (child/grandchild), excluding descendants
    from ``allowed`` lets _assign_parents pick f's true acyclic parent instead of proposing the cyclic child
    and failing acyclic_with_parent."""
    rng = np.random.default_rng(5180)
    # 3-generation pedigree:
    # 0, 1: founders (grandparents); 2: child of (0, 1); 3: unrelated mate; 4, 5, 6, 7: children of (2, 3).
    # Make sample 2's children (4..7) already point to 2 as their parent, and give sample 4 higher depth/evidence
    # than 0 so that WITHOUT descendant exclusion, 4 could outscore 0 as a parent candidate for family [2],
    # or a direct child [4] could block [2] from naming grandparent 0.
    pedigree = [None, None, (0, 1), None, (2, 3), (2, 3), (2, 3), (2, 3)]
    _, gl, observed, p = B.simulate(pedigree, 260, rng, missing=0.05)
    # Give BOTH grandparents 0, 1 extra missingness so descendants 4..7 strictly outscore both 0 and 1 as slot
    # candidates for [2] (proving _assign_parents only finds 0/1 because descendants are excluded beforehand!).
    observed_mod = observed.copy()
    observed_mod[[0, 1], ::3] = False
    gl_mod = gl.copy()
    gl_mod[[0, 1], ::3] = 1.0 / 3.0
    C, logpi, logpost = B.terms(gl_mod, observed_mod, p)
    part = _Partition(C, logpi, logpost)
    f_gp0 = part.new_family([0])
    f_gp1 = part.new_family([1])
    f_parent = part.new_family([2])
    f_mate = part.new_family([3])
    f_kids = part.new_family([4, 5, 6, 7])
    # Pre-assign 2 and 3 as parents of f_kids (so 4..7 are descendants of 2).
    part.slots[f_kids] = (2, 3)
    part.ll[f_kids] = part.score(f_kids)
    part.touch(f_kids)

    # Confirm a descendant in {4..7} indeed outscores grandparents {0, 1} when descendants are NOT excluded:
    raw_allowed = np.ones(part.N, dtype=bool)
    raw_allowed[2] = False
    raw_gains = part.slot_logliks(f_parent, raw_allowed) - part.ll[f_parent]
    assert int(np.nanargmax(raw_gains)) in {4, 5, 6, 7}

    assert part.descendants_of([2]) == {4, 5, 6, 7}
    assert part.descendants_of([0]) == set()

    # Now run _assign_parents: family f_parent ([2]) MUST exclude {4..7} via descendants_of and invalidate the
    # cached raw_allowed entry above, naming an acyclic grandparent in {0, 1}!
    changed = search._assign_parents(part, float(np.log(part.N)))
    assert changed >= 1
    assert part.acyclic()
    assigned_parent = int(part.slots[f_parent, 0])
    assert assigned_parent in (0, 1)
    assert {2, 4, 5, 6, 7}.issubset(part.descendants_of([assigned_parent]))
    assert f_gp0 != f_gp1 and f_mate >= 0


def test_b018_slot_logliks_cache_invalidates_on_allowed_mask_change_and_empty_allowed():
    """_slot_logliks caches (allowed.tobytes(), out) per (f, version) so changing ``allowed`` without bumping
    version[f] recomputes rather than returning stale NaN-screened entries, and empty ``allowed`` returns all NaN."""
    rng = np.random.default_rng(5181)
    pedigree = [None, None, (0, 1), (0, 1), None, None]
    _, gl, observed, p = B.simulate(pedigree, 150, rng, missing=0.05)
    C, logpi, logpost = B.terms(gl, observed, p)
    part = _Partition(C, logpi, logpost)
    f_kids = part.new_family([2, 3])
    for s in (0, 1, 4, 5):
        part.new_family([s])

    # Empty allowed mask returns all NaN immediately.
    empty = part.slot_logliks(f_kids, np.zeros(part.N, dtype=bool))
    assert np.all(np.isnan(empty))

    # First call allows {0, 1, 4, 5}: 0/1 dominate and screen out 4/5 (so out1[4] and out1[5] are NaN or below 0/1).
    mask_all = np.array([True, True, False, False, True, True], dtype=bool)
    out1 = part.slot_logliks(f_kids, mask_all)
    ver_before = int(part.version[f_kids])
    cached_entry = part._slot_logliks[(int(f_kids), ver_before)]
    assert isinstance(cached_entry, tuple) and cached_entry[0] == mask_all.tobytes()

    # Second call with SAME (f, version) but narrowed mask {4, 5} MUST NOT reuse stale mask_all cache!
    mask_only_45 = np.array([False, False, False, False, True, True], dtype=bool)
    out2 = part.slot_logliks(f_kids, mask_only_45)
    assert int(part.version[f_kids]) == ver_before
    assert np.any(np.isfinite(out2[[4, 5]]))
    assert part._slot_logliks[(int(f_kids), ver_before)][0] == mask_only_45.tobytes()

    # _offer_gain cleanly unpacks the (mask_bytes, kept) tuple without error.
    best_45 = 4 if np.isfinite(out2[4]) else 5
    gain, target = search._offer_gain(part, int(f_kids), 0, best_45, False)
    assert target is None
    # Same log-likelihood difference computed via cache lookup; rtol=1e-9/atol=1e-10 far above ULP drift, far below decision scale.
    np.testing.assert_allclose(gain, out2[best_45] - part.ll[f_kids], rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# B-020: ancestry.py sample-perm, 0/1-swap, and chromosome-mirror invariance
# ---------------------------------------------------------------------------


def _two_source_terms(rng: np.random.Generator):
    # Asymmetric group sizes (9 pure A, 7 F1, 12 pure B) so eigenvector sign canonicalization is strictly unique.
    group = np.asarray([0] * 9 + [1] * 7 + [2] * 12, dtype=np.int64)
    a_freq = rng.uniform(0.05, 0.95, size=90)
    b_freq = np.clip(1.0 - a_freq + rng.uniform(-0.1, 0.1, size=90), 0.05, 0.95)
    left = np.where(group[:, None] == 2, b_freq, a_freq)
    right = np.where(group[:, None] == 0, a_freq, b_freq)
    geno = (rng.random(left.shape) < left).astype(int) + (rng.random(right.shape) < right)
    gl = np.full((*geno.shape, 3), 0.005, dtype=np.float32)
    np.put_along_axis(gl, geno[..., None], 1.0, axis=2)
    obs = rng.random(geno.shape) > 0.12
    gl[~obs] = 1.0
    coords_c1 = np.sort(rng.uniform(0.0, 1.0, size=50))
    coords_c2 = np.sort(rng.uniform(0.0, 0.8, size=40))
    return gl, obs, (coords_c1, coords_c2)


def _pack_terms(gl: np.ndarray, obs: np.ndarray, coord_list: tuple[np.ndarray, ...]) -> tuple[ContigTerms, ...]:
    out = []
    offset = 0
    for coords in coord_list:
        m = len(coords)
        sub_gl = np.ascontiguousarray(gl[:, offset : offset + m])
        sub_obs = np.ascontiguousarray(obs[:, offset : offset + m])
        c, lp, lpost = B.terms(sub_gl, sub_obs, np.full(m, 0.5))
        out.append(ContigTerms(c, lp, lpost, np.asarray(coords, dtype=np.float64), scaled=sub_gl, observed=sub_obs))
        offset += m
    return tuple(out)


def _align_sources(z_ref: np.ndarray, z_cmp: np.ndarray, f_ref: np.ndarray, f_cmp: np.ndarray):
    """Account for arbitrary source-label exchange A <-> B."""
    d_same = np.max(np.abs(z_ref - z_cmp))
    d_swap = np.max(np.abs(z_ref - z_cmp[:, ::-1]))
    if d_swap < d_same:
        return z_cmp[:, ::-1], f_cmp[::-1]
    return z_cmp, f_cmp


def test_b020_ancestry_fit_is_sample_perm_01_swap_and_mirror_invariant():
    rng = np.random.default_rng(5201)
    gl, obs, coords = _two_source_terms(rng)
    params = FamilyParameters(
        source_populations=2,
        source_fit_sites=60,
        source_starts=4,
        source_iterations=40,
        source_site_iterations=8,
        source_chunk=25,
    )
    base_terms = _pack_terms(gl, obs, coords)
    base = ancestry.fit_sources(base_terms, params)
    # Different source_seed yields identical deterministic spectral fit.
    base_other_seed = ancestry.fit_sources(base_terms, FamilyParameters(
        source_populations=2,
        source_fit_sites=60,
        source_starts=4,
        source_iterations=40,
        source_site_iterations=8,
        source_chunk=25,
        source_seed=999999,
    ))
    # Identical deterministic spectral EM trajectory regardless of source_seed; rtol=1e-9/atol=1e-10 well above float64 rounding.
    np.testing.assert_allclose(base_other_seed.sample_shares, base.sample_shares, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(base_other_seed.loglik, base.loglik, rtol=1e-9, atol=1e-10)

    # 1. Sample permutation invariance:
    # Iterative EM with permuted summation order: 1e-6 on shares/freqs is far below biological scale; 1e-9/1e-8 on loglik.
    perm = rng.permutation(gl.shape[0])
    inv_perm = np.argsort(perm)
    perm_model = ancestry.fit_sources(_pack_terms(gl[perm], obs[perm], coords), params)
    z_p, f_p0 = _align_sources(base.sample_shares, perm_model.sample_shares[inv_perm], base.frequencies[0], perm_model.frequencies[0])
    np.testing.assert_allclose(z_p, base.sample_shares, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(f_p0, base.frequencies[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(perm_model.loglik, base.loglik, rtol=1e-9, atol=1e-8)

    # 2. 0/1 REF/ALT swap invariance (gl[..., ::-1] -> frequencies become 1 - f):
    # Iterative EM with complemented allele frequencies: 1e-6 on shares/freqs, 1e-9/1e-8 on loglik well above ULP drift.
    swap_model = ancestry.fit_sources(_pack_terms(gl[..., ::-1], obs, coords), params)
    z_s, f_s0 = _align_sources(base.sample_shares, swap_model.sample_shares, 1.0 - base.frequencies[0], swap_model.frequencies[0])
    np.testing.assert_allclose(z_s, base.sample_shares, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(f_s0, 1.0 - base.frequencies[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(swap_model.loglik, base.loglik, rtol=1e-9, atol=1e-8)

    # 3. Chromosome mirror reversal invariance (reverse sites & coords within each contig):
    # Iterative EM with reversed site summation order: 1e-6 on shares/freqs, 1e-9/1e-8 on loglik well above ULP drift.
    c1_len = len(coords[0])
    gl_rev = np.concatenate((gl[:, :c1_len][:, ::-1], gl[:, c1_len:][:, ::-1]), axis=1)
    obs_rev = np.concatenate((obs[:, :c1_len][:, ::-1], obs[:, c1_len:][:, ::-1]), axis=1)
    coords_rev = (coords[0][-1] - coords[0][::-1], coords[1][-1] - coords[1][::-1])
    rev_model = ancestry.fit_sources(_pack_terms(gl_rev, obs_rev, coords_rev), params)
    z_r, f_r0 = _align_sources(base.sample_shares, rev_model.sample_shares, base.frequencies[0], rev_model.frequencies[0][:, ::-1])
    np.testing.assert_allclose(z_r, base.sample_shares, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(f_r0, base.frequencies[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(rev_model.loglik, base.loglik, rtol=1e-9, atol=1e-8)


# ---------------------------------------------------------------------------
# B-129: read_sharing occupied mask uses w1[1:] > 0
# ---------------------------------------------------------------------------


def test_b129_read_sharing_occupied_uses_w1_not_pairs():
    """A lag bin with pairs > 0 solely between zero-depth sites has w1 == 0 and must not be treated as occupied
    by _range or SharingJackknife (so real sharing in subsequent bins is still detected)."""
    rng = np.random.default_rng(5129)
    n_samples = 24
    # Place 600 active close pairs at lag 60 bp (bin [50, 75)) spaced 2,000 bp apart,
    # PLUS 40 completely zero-depth pairs at lag 10 bp (bin [0, 25))!
    # Bin 0 ([0, 25)) therefore has pairs[0] = 40 > 0, but w1[1] == 0.0!
    active_starts = np.arange(600, dtype=np.int64) * 2_000 + 10_000
    active_pos = np.column_stack((active_starts, active_starts + 60)).ravel()
    zero_starts = np.arange(40, dtype=np.int64) * 100 + 100
    zero_pos = np.column_stack((zero_starts, zero_starts + 10)).ravel()
    positions = np.concatenate((zero_pos, active_pos))

    factor = np.linspace(0.5, 1.5, n_samples)[:, None]
    shared = rng.poisson(2.0 * factor, (n_samples, 600))
    indep = rng.poisson(1.5 * factor[..., None], (n_samples, 600, 2))
    active_depth = (shared[..., None] + indep).reshape(n_samples, -1)
    depth = np.concatenate((np.zeros((n_samples, len(zero_pos)), dtype=np.int64), active_depth), axis=1)

    res = rs_mod.read_sharing(depth, positions)
    assert int(res.pairs[0]) == 40
    # With w1[1:] > 0, bin 0 is NOT occupied, so _band(0, ...) advances to the active [50, 75) bin and detects sharing!
    assert res.status != "none_detected"
    assert res.range_bp >= 75
    assert res.jackknife is not None
    assert not bool(res.jackknife.bins[0])


# ---------------------------------------------------------------------------
# B-135: calibration._cal_hmm_bins wide-block mirror invariance
# ---------------------------------------------------------------------------


def test_b135_cal_hmm_bins_wide_block_mirror_invariance():
    rng = np.random.default_rng(5135)
    # Non-uniform coordinates with gaps > max_bin_morgans (deserts) and wide clusters.
    island1 = np.sort(rng.uniform(0.0, 0.0011, size=31))
    island2 = np.sort(rng.uniform(0.0025, 0.0039, size=44))
    morgans = np.concatenate((island1, island2))
    limit = 0.00025

    s_fwd, e_fwd = calibration._cal_hmm_bins(morgans, limit)
    m_rev = morgans[-1] - morgans[::-1]
    s_rev, e_rev = calibration._cal_hmm_bins(m_rev, limit)
    n = len(morgans)
    # Exact mirror of integer bin intervals.
    np.testing.assert_array_equal(s_rev, n - e_fwd[::-1])
    np.testing.assert_array_equal(e_rev, n - s_fwd[::-1])
    assert int(s_fwd[0]) == 0 and int(e_fwd[-1]) == n
    assert np.all(s_fwd[1:] == e_fwd[:-1])
    for lo, hi in zip(s_fwd.tolist(), e_fwd.tolist(), strict=True):
        assert float(morgans[hi - 1] - morgans[lo]) <= limit + 1e-10


# ---------------------------------------------------------------------------
# B-140 / B-271: spaced_sites, support_axis, _correlation_curves, _two_means
# ---------------------------------------------------------------------------


def test_b140_spaced_sites_mirror_invariance_and_separation():
    rng = np.random.default_rng(5140)
    for reach in (250, 750, 1500):
        pos = np.cumsum(rng.integers(30, 1200, size=400, dtype=np.int64))
        sites = np.arange(len(pos), dtype=np.int64)
        fwd = spaced_sites(sites, pos, reach)
        assert np.all(np.diff(pos[fwd]) >= reach)
        rev_pos = pos[-1] - pos[::-1]
        rev = spaced_sites(sites, rev_pos, reach)
        assert np.all(np.diff(rev_pos[rev]) >= reach)
        np.testing.assert_array_equal(fwd, (len(pos) - 1) - rev[::-1])


def test_b140_support_axis_and_partition_coordinates_mirror_invariance():
    rng = np.random.default_rng(5141)
    coords = np.sort(rng.uniform(0.0, 3.7, size=85))
    dense_f, parts_f = material.partition_coordinates(coords, 1.0, 0.5)
    dense_r, parts_r = material.partition_coordinates(coords[-1] - coords[::-1], 1.0, 0.5)
    n = len(coords)
    k = len(parts_f)
    assert dense_r.tolist() == [k - 1 - int(u) for u in reversed(dense_f.tolist())]
    assert tuple((n - e, n - s) for s, e, _, _ in reversed(parts_f)) == tuple((s, e) for s, e, _, _ in parts_r)
    # Reversed midpoint-cut differences differ only by float64 cancellation; rtol=1e-9/atol=1e-10 well above ULP drift.
    np.testing.assert_allclose(
        [w for _, _, w, _ in parts_r], [w for _, _, w, _ in reversed(parts_f)], rtol=1e-9, atol=1e-10
    )


def test_b140_correlation_curves_mirror_and_two_means_permutation_invariance():
    rng = np.random.default_rng(5142)
    # Non-uniform positions so rightward-only pairing would break mirror symmetry.
    positions = np.cumsum(rng.integers(5, 80, size=300, dtype=np.int64))
    depth = rng.poisson(4.0, size=(10, len(positions))).astype(np.float64)
    lags = (25, 75, 150)

    c_fwd = reads._correlation_curves(depth, positions, lags)
    c_rev = reads._correlation_curves(depth[:, ::-1], positions[-1] - positions[::-1], lags)
    # Float64 dot products in reversed order: rtol=1e-9 / atol=1e-10 far above ULP drift.
    np.testing.assert_allclose(c_rev, c_fwd, rtol=1e-9, atol=1e-10)

    # _two_means with tied min/max seed values and an exact midpoint sample:
    # samples 0,1 tie at min in seed lag (col 0) with different col 1; samples 4,5 tie at max; sample 2 is exact midpoint.
    curves = np.array(
        [
            [0.10, 0.05],
            [0.10, 0.25],
            [0.50, 0.50],
            [0.50, 0.50],
            [0.90, 0.75],
            [0.90, 0.95],
        ],
        dtype=np.float64,
    )
    g_base = reads._two_means(curves, (25, 75), 25, 10)
    for seed_p in range(10):
        perm = np.random.default_rng(100 + seed_p).permutation(len(curves))
        g_perm = reads._two_means(curves[perm], (25, 75), 25, 10)
        np.testing.assert_array_equal(g_perm, g_base[perm])


# ---------------------------------------------------------------------------
# B-243: contracts/{evidence,assembly,painting} zero top-level runtime science.* imports
# ---------------------------------------------------------------------------


def test_b243_contracts_have_zero_top_level_runtime_science_imports_and_round_trip():
    root = Path(__file__).resolve().parents[3] / "haplotype_reconstruction" / "contracts"
    for name in ("evidence.py", "assembly.py", "painting.py"):
        tree = ast.parse((root / name).read_bytes(), filename=name)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert ".science." not in alias.name and not alias.name.startswith("science."), (name, alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "science" not in mod.split("."), (name, mod)

    # Fresh subprocess check: importing all three contracts loads zero haplotype_reconstruction.science.* modules!
    code = (
        "import sys; "
        "import haplotype_reconstruction.contracts.evidence, "
        "haplotype_reconstruction.contracts.assembly, "
        "haplotype_reconstruction.contracts.painting; "
        "bad = sorted(m for m in sys.modules if m.startswith('haplotype_reconstruction.science')); "
        "assert not bad, bad"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # Verify SampleQualityDecision default_factory and EvidenceDecisions payload round-trip work without NameError.
    n = 2
    sq = SampleQualityDecision(
        applied=True,
        reason=None,
        passing_sites=10,
        heterozygote_balance=0.5,
        balance_interval=(0.45, 0.55),
        balance_reason=None,
        error_rate=0.002,
        flagged=np.zeros(n, dtype=bool),
        lrt=np.zeros(n, dtype=np.float64),
        plain_lrt=np.zeros(n, dtype=np.float64),
        foreign_fraction=np.zeros(n, dtype=np.float64),
        foreign_share=np.zeros(n, dtype=np.float64),
        heterozygote_fit=np.full(n, 0.5, dtype=np.float64),
        heterozygote_dispersion=np.zeros(n, dtype=np.float64),
        error_fit=np.full(n, 0.002, dtype=np.float64),
        artefact_share=np.zeros(n, dtype=np.float64),
        artefact_peak=np.zeros(n, dtype=np.float64),
        detection_limit_same_population=np.full(n, 0.05, dtype=np.float64),
        detection_limit_divergent=np.full(n, 0.02, dtype=np.float64),
        detection_limit_same_population_capped=np.zeros(n, dtype=bool),
        detection_limit_divergent_capped=np.zeros(n, dtype=bool),
        c_pop=0.04,
        observed_cells=np.full(n, 10, dtype=np.int64),
        eligible_cells=np.full(n, 10, dtype=np.int64),
        eligible_windows=np.full(n, 2.0, dtype=np.float64),
        minor_cells=np.zeros(n, dtype=np.int64),
        near_private_cells=np.zeros(n, dtype=np.int64),
        significance_threshold=15.0,
        minimum_fraction=0.005,
        fraction_ceiling=0.5,
        carrier_level=0.01,
        artefact_regions=4,
    )
    decisions = EvidenceDecisions(
        contig="c1",
        input_positions=np.array([10, 20], dtype=np.int64),
        dropped={},
        site_quality=SiteQualityDecision(enabled=False, applied=False, reason="off", kept=np.ones(2, dtype=bool)),
        sample_quality=sq,
        read_model=ReadModelDecision(
            applied=False,
            selected="fixed",
            fallback_reason="off",
            fold_observations=(),
            observations_used=0,
            high_depth_excluded=0,
            candidates={
                "fixed": ReadModelFit(
                    name="fixed",
                    error_logit=np.zeros(n),
                    balance_logit=np.zeros(n),
                    log_concentration=None,
                    mixing=np.zeros((n, 2)),
                    success=True,
                    details=FixedFitDetails(error=0.01),
                )
            },
        ),
    )
    restored = from_payload(EvidenceDecisions, to_payload(decisions))
    assert restored.sample_quality is not None
    assert restored.sample_quality.config == sq.config


# ---------------------------------------------------------------------------
# Wave 5 Review (5R-2) regressions: B-221, B-271/B-135, B-243, B-020, B-140
# ---------------------------------------------------------------------------


def test_b221_consistency_avoids_neg_inf_subtraction_nan_and_guards_nonfinite_deviance():
    """Shared -inf cells (e.g. impossible error-run nuisance) must not turn pooled - fam[f] into NaN and collapse an
    outlier's z-score to 0.0; non-finite family estimates must remain unresolved (NaN, consistent=False)."""
    params = MapScaleParameters(bootstrap_replicates=32)
    grid = params.error_run_grid()
    R = len(grid)

    # 1. Nuisance 0 is -inf for all families; nuisance 1 has 3 clean families at 4.0 and an extreme outlier at 15.0.
    # Previously pooled - fam[3] produced (-inf) - (-inf) = NaN at nuisance 0, poisoning rest and collapsing z to 0.0!
    cells = np.full((6, 4, R, 2), -np.inf, dtype=np.float64)
    clean_prof = -80.0 * (np.log(grid) - np.log(4.0)) ** 2
    bad_prof = -80.0 * (np.log(grid) - np.log(15.0)) ** 2
    for f in range(3):
        cells[:, f, :, 1] = clean_prof[None, :]
    cells[:, 3, :, 1] = bad_prof[None, :]

    kept, dropped, rows, z_crit, consistent, _ = map_scale.consistency(cells, grid, params)
    assert kept == [0, 1, 2]
    assert [f for f, _ in dropped] == [3]
    assert math.isfinite(dropped[0][1]) and abs(dropped[0][1]) > z_crit * params.drop_margin
    assert consistent is True
    assert all(math.isfinite(r[1]) for r in rows)

    # 2. Disjoint finite support on an outlier (pf + pr == -inf everywhere) yields z = +-inf and drops the outlier.
    disjoint = np.full((4, 3, R, 1), -np.inf, dtype=np.float64)
    mid = R // 2
    disjoint[:, 0, mid - 2 : mid + 3, 0] = clean_prof[mid - 2 : mid + 3]
    disjoint[:, 1, mid - 2 : mid + 3, 0] = clean_prof[mid - 2 : mid + 3]
    disjoint[:, 2, -1, 0] = -10.0  # finite only at top grid point where f=0,1 are -inf
    kept_d, dropped_d, _, _, consistent_d, _ = map_scale.consistency(disjoint, grid, params)
    assert kept_d == [0, 1]
    assert [f for f, _ in dropped_d] == [2]
    assert math.isinf(dropped_d[0][1])
    assert consistent_d is True

    # 3. Non-finite family (all -inf) must never collapse via max(0.0, nan) == 0.0 into consistent=True.
    all_bad_fam = np.full((4, 3, R, 1), -np.inf, dtype=np.float64)
    all_bad_fam[:, 0, :, 0] = clean_prof[None, :]
    all_bad_fam[:, 1, :, 0] = clean_prof[None, :]
    _, dropped_b, rows_b, _, consistent_b, _ = map_scale.consistency(all_bad_fam, grid, params)
    assert dropped_b == []
    assert consistent_b is False
    assert all(math.isnan(r[1]) for r in rows_b)


def test_b221_curvature_variance_returns_inf_on_adjacent_neg_inf_and_masks_nan():
    """_curvature_variance must return inf (never 0.0) when a neighbor of the peak is -inf, and mask NaN to -inf."""
    grid = np.geomspace(1.0, 10.0, 9)
    # Interior peak at index 4, left neighbor index 3 is -inf -> curvature c = -inf -> must return inf, not 0.0!
    table_adj = np.full((9, 2), -np.inf, dtype=np.float64)
    table_adj[4, 0] = -1.0
    table_adj[5, 0] = -2.0
    assert math.isinf(map_scale._curvature_variance(table_adj, grid))

    # NaN in one nuisance must be masked to -inf so the clean nuisance still yields its exact finite curvature variance.
    clean = -20.0 * (np.log(grid) - np.log(3.0)) ** 2
    table_clean = clean[:, None]
    table_nan = np.column_stack((np.full(9, np.nan, dtype=np.float64), clean))
    v_clean = map_scale._curvature_variance(table_clean, grid)
    v_nan = map_scale._curvature_variance(table_nan, grid)
    assert math.isfinite(v_clean) and v_clean > 0.0
    # Identical 3-point finite difference after masking NaN nuisance; rtol=1e-9/atol=1e-10 well above rounding.
    np.testing.assert_allclose(v_nan, v_clean, rtol=1e-9, atol=1e-10)


def test_b271_ceil_snap_abs_tol_and_small_limit_morgan_bins():
    """ceil_snap never snaps tiny positive ratios to 0 and keeps abs_tol unscaled by nearest; symmetric_morgan_bins
    and painting._symmetric_morgan_split emit 11 bins (not 10) for 10.4e-10 / 1e-10 with exact mirror symmetry."""
    assert symmetry.ceil_snap(0.0) == 0
    assert symmetry.ceil_snap(-1e-12) == 0
    assert symmetry.ceil_snap(1e-12) == 1
    assert symmetry.ceil_snap(1e-12, abs_tol=1e-6) == 1
    assert symmetry.ceil_snap(10.4, abs_tol=1e-3) == 11
    assert symmetry.ceil_snap(10.0 + 5e-4, abs_tol=1e-3) == 10

    # 10.4e-10 / 1e-10 -> 11 bins (previously snap_tol=0.1 multiplied by nearest=10 snapped 10.4 down to 10).
    m = np.linspace(0.0, 10.4e-10, 100, dtype=np.float64)
    limit = 1e-10
    s_fwd, e_fwd = symmetry.symmetric_morgan_bins(m, limit)
    assert len(s_fwd) == 11
    s_rev, e_rev = symmetry.symmetric_morgan_bins(m[-1] - m[::-1], limit)
    np.testing.assert_array_equal(s_rev, len(m) - e_fwd[::-1])
    np.testing.assert_array_equal(e_rev, len(m) - s_fwd[::-1])

    # Painting _symmetric_morgan_split on mapped chromosome with coord_scale=1.0 and limit=1e-10 also emits 11 bins.
    pos = np.arange(len(m), dtype=np.int64) * 10
    m_off = 1.0 + m
    sp_fwd = painting_states._symmetric_morgan_split(
        pos, m_off, 0, len(m), limit, has_map=True, fallback_rate=0.0, coord_scale=1.0
    )
    sp_rev = painting_states._symmetric_morgan_split(
        pos, m_off[-1] - m_off[::-1], 0, len(m), limit, has_map=True, fallback_rate=0.0, coord_scale=1.0
    )
    assert len(sp_fwd) == 11
    assert sp_rev == [(len(m) - e, len(m) - s) for s, e in reversed(sp_fwd)]

    # Even n_int split_symmetric_distances remains exact mirror-symmetric without an unused bucket gap.
    pts = np.array([0.0, 0.2, 0.3, 0.7, 0.8, 1.0], dtype=np.float64)
    b_even = symmetry.split_symmetric_distances(0, len(pts), pts, 1.0 - pts, 1.0, 4, 1.0)
    b_even_rev = symmetry.split_symmetric_distances(0, len(pts), 1.0 - pts[::-1], pts[::-1], 1.0, 4, 1.0)
    assert b_even == [(0, 2), (2, 3), (3, 4), (4, 6)]
    assert b_even_rev == [(len(pts) - e, len(pts) - s) for s, e in reversed(b_even)]


def test_b243_sample_quality_decision_rejects_invalid_config():
    """SampleQualityDecision.__post_init__ rejects non-mapping, non-SampleQualityParameters configs with InputError."""
    from haplotype_reconstruction.science.evidence.quality.parameters import SampleQualityParameters

    n = 2
    base_kwargs = dict(
        applied=True,
        reason=None,
        passing_sites=10,
        heterozygote_balance=0.5,
        balance_interval=(0.45, 0.55),
        balance_reason=None,
        error_rate=0.002,
        flagged=np.zeros(n, dtype=bool),
        lrt=np.zeros(n, dtype=np.float64),
        plain_lrt=np.zeros(n, dtype=np.float64),
        foreign_fraction=np.zeros(n, dtype=np.float64),
        foreign_share=np.zeros(n, dtype=np.float64),
        heterozygote_fit=np.full(n, 0.5, dtype=np.float64),
        heterozygote_dispersion=np.zeros(n, dtype=np.float64),
        error_fit=np.full(n, 0.002, dtype=np.float64),
        artefact_share=np.zeros(n, dtype=np.float64),
        artefact_peak=np.zeros(n, dtype=np.float64),
        detection_limit_same_population=np.full(n, 0.05, dtype=np.float64),
        detection_limit_divergent=np.full(n, 0.02, dtype=np.float64),
        detection_limit_same_population_capped=np.zeros(n, dtype=bool),
        detection_limit_divergent_capped=np.zeros(n, dtype=bool),
        c_pop=0.04,
        observed_cells=np.full(n, 10, dtype=np.int64),
        eligible_cells=np.full(n, 10, dtype=np.int64),
        eligible_windows=np.full(n, 2.0, dtype=np.float64),
        minor_cells=np.zeros(n, dtype=np.int64),
        near_private_cells=np.zeros(n, dtype=np.int64),
        significance_threshold=15.0,
        minimum_fraction=0.005,
        fraction_ceiling=0.5,
        carrier_level=0.01,
        artefact_regions=4,
    )
    for bad_cfg in (123, "invalid", None, FixedFitDetails(error=0.01), SampleQualityParameters):
        with pytest.raises(InputError, match="SampleQualityDecision.config"):
            SampleQualityDecision(**base_kwargs, config=bad_cfg)
    # Mapping payload still coerces cleanly to SampleQualityParameters.
    sq_map = SampleQualityDecision(**base_kwargs, config=to_payload(SampleQualityParameters()))
    assert isinstance(sq_map.config, SampleQualityParameters)
    assert sq_map.config == SampleQualityParameters()


def test_b020_ancestry_subsample_respects_limit_and_mirror_symmetry_with_many_contigs():
    """When every contig decrements 1 -> 0 in _subsample, the fallback must stay <= limit and mirror-symmetric."""
    class _Stub:
        def __init__(self, m: int):
            self.coordinates = np.linspace(0.0, 1.0, m, dtype=np.float64)

    # 20 contigs of 10 (even) sites each (total=200): limit=20 gives (10*20)//200=1 -> decremented to 0 on every contig.
    terms_20 = tuple(_Stub(10) for _ in range(20))
    for limit in (20, 15, 5, 2, 1):
        picks = ancestry._subsample(terms_20, limit)
        total_picked = sum(len(p) for p in picks)
        assert 1 <= total_picked <= limit
        if limit >= 2:
            for p in picks:
                if len(p):
                    np.testing.assert_array_equal(p, 9 - p[::-1])

    # Mixed even/odd contigs (20 contigs) also never exceed limit.
    terms_mix = tuple(_Stub(10 if i % 2 == 0 else 9) for i in range(20))
    for limit in (20, 11, 3, 1):
        picks = ancestry._subsample(terms_mix, limit)
        assert 1 <= sum(len(p) for p in picks) <= limit

    # Extra spectral starts (n_starts > 5) remain permutation-, 0/1-swap-, and mirror-invariant.
    rng = np.random.default_rng(5209)
    gl, obs, coords = _two_source_terms(rng)
    params7 = FamilyParameters(
        source_populations=2, source_fit_sites=60, source_starts=7, source_iterations=40,
        source_site_iterations=8, source_chunk=25,
    )
    base = ancestry.fit_sources(_pack_terms(gl, obs, coords), params7)
    assert len(base.start_logliks) == 7
    swap = ancestry.fit_sources(_pack_terms(gl[..., ::-1], obs, coords), params7)
    z_s, _ = _align_sources(base.sample_shares, swap.sample_shares, 1.0 - base.frequencies[0], swap.frequencies[0])
    # Iterative EM under 0/1 swap with 7 starts: 1e-6 on shares, 1e-9/1e-8 on loglik well above ULP drift.
    np.testing.assert_allclose(z_s, base.sample_shares, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(swap.loglik, base.loglik, rtol=1e-9, atol=1e-8)


def test_b140_spaced_sites_asymmetric_equal_gap_cluster_is_mirror_symmetric():
    """Cluster [1050, 1150] has equal immediate gaps (1000 == 1000) and equal flanking counts (2 == 2), but asymmetric
    endpoint distances (1350 vs 1050); tie-breaking by endpoint distance preserves exact mirror symmetry."""
    pos = np.array([0, 50, 1050, 1150, 2150, 2500], dtype=np.int64)
    sites = np.arange(len(pos), dtype=np.int64)
    reach = 1000
    fwd = spaced_sites(sites, pos, reach)
    rev_pos = pos[-1] - pos[::-1]
    rev = spaced_sites(sites, rev_pos, reach)
    assert np.all(np.diff(pos[fwd]) >= reach)
    assert np.all(np.diff(rev_pos[rev]) >= reach)
    np.testing.assert_array_equal(fwd, (len(pos) - 1) - rev[::-1])
