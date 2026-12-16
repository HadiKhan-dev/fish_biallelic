"""Tests for v4.47.0 I47-12c: bounded-RAM 2-source relatedness, T2-48 _assign_parents, and batched _collapsed_counts."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.relatedness import (
    ancestry,
    keys,
    parameters as rel_params,
    partition,
    rate,
    run,
    search,
    terms as rel_terms,
)
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters, RateParameters
from haplotype_reconstruction.simulation import reads
from haplotype_reconstruction.simulation.design import ReadModel
from tests.methods.relatedness import _builders as RB


def _make_gl_from_geno(geno: np.ndarray, depth: float, rng: np.random.Generator, error: float = 0.01):
    n, m = geno.shape
    cov = rng.poisson(depth, size=(n, m))
    alt = np.zeros_like(cov)
    alt[geno == 0] = rng.binomial(cov[geno == 0], error)
    alt[geno == 1] = rng.binomial(cov[geno == 1], 0.5)
    alt[geno == 2] = rng.binomial(cov[geno == 2], 1.0 - error)
    ref = cov - alt
    gl = np.empty((n, m, 3), dtype=np.float64)
    p_alt = (error, 0.5, 1.0 - error)
    for g_idx, pa in enumerate(p_alt):
        gl[:, :, g_idx] = ref * np.log(1.0 - pa) + alt * np.log(pa)
    gl -= gl.max(axis=2, keepdims=True)
    gl = np.exp(gl)
    obs = cov > 0
    gl[~obs] = 1.0
    return gl, obs


def _two_source_fixture(seed: int = 44712, contig_sizes: tuple[int, ...] = (120, 0, 140)):
    rng = np.random.default_rng(seed)
    total_m = sum(contig_sizes)
    a_freq = rng.uniform(0.02, 0.25, size=total_m)
    b_freq = rng.uniform(0.75, 0.98, size=total_m)

    def transmit(h0, h1):
        sw = rng.random(total_m) < 0.02
        pick = (np.cumsum(sw) + int(rng.integers(0, 2))) % 2
        return np.where(pick == 0, h0, h1)

    pa0 = (rng.binomial(1, a_freq), rng.binomial(1, a_freq))
    pa1 = (rng.binomial(1, a_freq), rng.binomial(1, a_freq))
    pb0 = (rng.binomial(1, b_freq), rng.binomial(1, b_freq))
    pb1 = (rng.binomial(1, b_freq), rng.binomial(1, b_freq))
    f1_0 = (transmit(*pa0), transmit(*pb0))
    f1_1 = (transmit(*pa1), transmit(*pb1))
    haps = [pa0, pa1, pb0, pb1, f1_0, f1_1]
    for _ in range(5):  # F2 sibship (f1_0 x f1_1)
        haps.append((transmit(*f1_0), transmit(*f1_1)))
    for _ in range(4):  # half-sibship (f1_0 x pa1)
        haps.append((transmit(*f1_0), transmit(*pa1)))
    for _ in range(2):  # unobserved samples
        haps.append((np.zeros(total_m, dtype=np.int64), np.zeros(total_m, dtype=np.int64)))

    geno = np.stack([h0 + h1 for h0, h1 in haps], axis=0)
    gl, obs = _make_gl_from_geno(geno, depth=7.0, rng=rng)
    obs[-2:] = False
    gl[-2:] = 1.0
    p_hat = np.clip(geno[:-2].mean(axis=0) / 2.0, 0.05, 0.95)
    params = FamilyParameters(source_populations=2, source_starts=2, source_iterations=40)
    contigs = []
    lo = 0
    for m in contig_sizes:
        hi = lo + m
        if m == 0:
            n = len(haps)
            contigs.append(
                run.ContigTerms(
                    np.empty((n, 0, 9)), np.empty((0, 3)), np.empty((n, 0, 3)),
                    np.empty(0), np.empty(0), np.empty((n, 0, 3), dtype=np.float32), np.empty((n, 0), dtype=np.bool_),
                )
            )
            continue
        ch, lp, lpo = rel_terms.family_terms(gl[:, lo:hi], obs[:, lo:hi], p_hat[lo:hi], params)
        sc = rel_terms.scaled_likelihoods(gl[:, lo:hi], obs[:, lo:hi], params).astype(np.float32)
        pos = (np.arange(1, m + 1, dtype=np.float64)) * 250_000.0
        coords = pos * 5e-8
        contigs.append(run.ContigTerms(ch, lp, lpo, coords, pos, sc, obs[:, lo:hi]))
        lo = hi
    sids = tuple(f"S{i}" for i in range(len(haps)))
    names = tuple(f"chr{i + 1}" for i in range(len(contig_sizes)))
    return sids, names, tuple(contigs), params


def _ref_collapsed_counts(positions, allele, start, end, copies, homologue_depth, model, rng, target=None, duplicate=0.0):
    """Verbatim pre-4.47 single-batch reference for _collapsed_counts."""
    sites = len(positions)
    out = np.zeros((sites, 2), dtype=np.int64)
    segment = np.searchsorted(start, positions, side="right") - 1
    inside = (segment >= 0) & (positions < end[np.maximum(segment, 0)])
    if not model.read_length_bp and not model.long_read_mean_bp:
        rate_arr = np.where(inside, copies[np.maximum(segment, 0)] * homologue_depth, 0.0)
        if target is not None:
            rate_arr = rate_arr * target
        n = rng.poisson(rate_arr)
        out[:, 1] = np.where(allele == 1, n, 0)
        out[:, 0] = n - out[:, 1]
        return out
    if model.long_read_mean_bp:
        mu, sigma, f_min, f_max, covered = reads._long_read_lengths(model)
    else:
        r, mean, sd = int(model.read_length_bp), float(model.fragment_mean_bp), float(model.fragment_sd_bp)
        _, f_max, covered = reads._paired_covered_bases(r, mean, sd)
    peak = np.ones(len(start))
    if target is not None:
        peak = np.zeros(len(start))
        np.maximum.at(peak, segment[inside], target[inside])
    widths = (end - start).astype(np.float64)
    n = rng.poisson(copies * homologue_depth * peak * (widths + f_max) / covered)
    total = int(n.sum())
    if total == 0:
        return out
    which = np.repeat(np.arange(len(start)), n)
    lo, hi = start[which], end[which]
    first_start = lo - f_max + np.floor(rng.random(total) * (hi - lo + f_max)).astype(np.int64)
    copy_alt = allele == 1
    if model.long_read_mean_bp:
        length = np.clip(np.rint(np.exp(rng.normal(mu, sigma, size=total))), f_min, f_max).astype(np.int64)
        a = np.searchsorted(positions, np.clip(first_start, lo, hi))
        b = np.searchsorted(positions, np.clip(first_start + length, lo, hi))
        spans = [(a, b)]
    else:
        length = np.clip(np.rint(rng.normal(mean, sd, size=total)), reads.MINIMUM_FRAGMENT_BP, f_max).astype(np.int64)
        first_end = first_start + np.minimum(length, r)
        second_from = np.maximum(first_start + length - r, first_end)
        a1 = np.searchsorted(positions, np.clip(first_start, lo, hi))
        b1 = np.searchsorted(positions, np.clip(first_end, lo, hi))
        a2 = np.searchsorted(positions, np.clip(second_from, lo, hi))
        b2 = np.searchsorted(positions, np.clip(first_start + length, lo, hi))
        if model.reference_bias:
            prefix = np.r_[0, np.cumsum(copy_alt, dtype=np.int64)]
            second_full = np.searchsorted(positions, np.clip(np.maximum(first_start + length - r, first_start), lo, hi))
            k = np.stack((prefix[b1] - prefix[a1], prefix[b2] - prefix[second_full]), axis=1).astype(np.float64)
            lost = rng.random(k.shape) < -np.expm1(-model.reference_bias * k**model.reference_bias_power)
            a2 = np.where(lost[:, 0], second_full, a2)
            b1 = np.where(lost[:, 0], a1, b1)
            b2 = np.where(lost[:, 1], a2, b2)
        spans = [(a1, b1), (a2, b2)]
    site_parts, read_parts = [], []
    for first, stop in spans:
        size = np.maximum(stop - first, 0)
        keep = size > 0
        if not np.any(keep):
            continue
        hits, src = reads._expand_intervals(first[keep], size[keep])
        site_parts.append(hits)
        read_parts.append(np.flatnonzero(keep)[src])
    if not site_parts:
        return out
    site, read = np.concatenate(site_parts), np.concatenate(read_parts)
    if target is not None:
        mark = rng.random(total)
        keep_h = mark[read] < target[site] / peak[which[read]]
        site, read = site[keep_h], read[keep_h]
    if model.long_read_mean_bp and model.reference_bias:
        k = reads._window_alt_counts(copy_alt.astype(np.int8), positions, int(model.reference_bias_window_bp))[site]
        hazard = -np.expm1(-model.reference_bias * k.astype(np.float64) ** model.reference_bias_power)
        kept_h = rng.random(len(site)) >= hazard
        site, read = site[kept_h], read[kept_h]
    if duplicate:
        dup_copies = rng.poisson(duplicate / (1.0 - duplicate), size=total)
        depth_counts = np.bincount(site, weights=1 + dup_copies[read], minlength=sites).astype(np.int64)
    else:
        depth_counts = np.bincount(site, minlength=sites).astype(np.int64)
    out[:, 1] = np.where(allele == 1, depth_counts, 0)
    out[:, 0] = depth_counts - out[:, 1]
    return out


# ---------------------------------------------------------------------------
# Item 1: Bounded-RAM two-source ancestry_child / ancestry_posterior / S
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("packed", [True, False])
def test_lazy_ancestry_views_indexing_and_dtype_parity(dtype, packed):
    rng = np.random.default_rng(101 + int(packed) + (10 if dtype is np.float64 else 0))
    n, m, g_len = 7, 19, len(ancestry.CONFIGURATIONS)
    scaled = rng.uniform(0.001, 1.0, size=(n, m, 3)).astype(dtype)
    raw_st = rng.uniform(0.01, 1.0, size=(n, m, 3))
    states = raw_st / raw_st.sum(axis=2, keepdims=True)
    obs = rng.random((n, m)) > 0.25
    obs[6] = False
    scaled[~obs] = 1.0
    conf_diag = rng.uniform(0.01, 1.0, size=(m, g_len))
    err, floor = 0.01, 1e-300

    dense_c = ancestry.child_terms(scaled, states, err, floor, observed=obs, packed=packed)
    lazy_c = ancestry.LazyAncestryChild(scaled, states, obs, err, floor, packed=packed)
    joint = states[:, :, ancestry._STATE] * conf_diag[None] * np.asarray(scaled, dtype=np.float64)[:, :, ancestry._GENOTYPE]
    joint /= np.maximum(joint.sum(axis=2, keepdims=True), ancestry._TINY)
    dense_p = np.log(np.maximum(joint, floor))
    lazy_p = ancestry.LazyAncestryPosterior(scaled, states, conf_diag, floor)

    assert lazy_c.shape == dense_c.shape and lazy_c.dtype == dense_c.dtype and len(lazy_c) == n
    assert lazy_p.shape == dense_p.shape and lazy_p.dtype == dense_p.dtype and len(lazy_p) == n
    assert_array_equal(lazy_c[6:], 0.0)  # unobserved cells are exact 0.0 by construction

    mask_m = rng.random(m) > 0.5
    mask_2d = rng.random((n, m)) > 0.6
    for idx in (
        slice(None),
        slice(2, 6),
        0,
        (1, 7),
        (1, 7, 3),
        (slice(None), slice(3, 11), 2),
        (Ellipsis, -1),
        (np.array([0, 3, 5]), slice(4, 9)),
        (np.array([1, 4]), np.array([2, 10])),
        (slice(None), mask_m),
        mask_2d,
        (None, slice(0, 2), slice(0, 4)),
        (0, slice(None), None),
        slice(0, 0),
    ):
        # Computed float64 log-terms; rtol=1e-9 / atol=1e-10 well above ULP drift, far below nats scale.
        assert_allclose(lazy_c[idx], dense_c[idx], rtol=1e-9, atol=1e-10)
        assert_allclose(lazy_p[idx], dense_p[idx], rtol=1e-9, atol=1e-10)
        assert np.shape(lazy_c[idx]) == np.shape(dense_c[idx])
        assert np.shape(lazy_p[idx]) == np.shape(dense_p[idx])

    assert_allclose(np.asarray(lazy_c), dense_c, rtol=1e-9, atol=1e-10)
    assert_allclose(np.asarray(lazy_p), dense_p, rtol=1e-9, atol=1e-10)

    # Family sums via fill_family_sums match canonical sum_members.
    off = np.array([0, 3, 4, 6], dtype=np.int64)
    ids = np.array([0, 2, 6, 4, 1, 5], dtype=np.int64)
    out = np.empty((3, 12, lazy_c.width), dtype=np.float64)
    lazy_c.fill_family_sums(off, ids, 5, 13, out)
    for lf, group in enumerate(([0, 2, 6], [4], [1, 5])):
        assert_allclose(out[lf, :8], dense_c[group, 5:13].sum(axis=0), rtol=1e-9, atol=1e-10)


def test_composition_accumulator_multi_contig_and_chunk_parity(monkeypatch):
    rng = np.random.default_rng(202)
    n = 9
    sizes = (15, 0, 22, 11)
    total = sum(sizes)
    emissions = [rng.uniform(0.05, 1.0, size=(n, m, 3)) for m in sizes]
    coords = [np.cumsum(rng.uniform(0.01, 0.05, size=m)) if m else np.empty(0) for m in sizes]
    raw_sh = rng.uniform(0.05, 1.0, size=(n, 3))
    sample_shares = raw_sh / raw_sh.sum(axis=1, keepdims=True)
    shares = np.array([0.0, 0.5, 1.0])
    classes = ancestry.class_types(shares)
    ranges = ((0, total), (0, 20), (20, 40), (40, total), (5, 45))

    em_all = np.concatenate(emissions, axis=1)
    gaps_all = np.concatenate([np.concatenate(([np.inf], np.diff(c))) for c in coords if len(c)])
    ref_tab, ref_ct, ref_st, _ = ancestry.composition(
        em_all, sample_shares, gaps_all, np.asarray(ranges, dtype=np.int64), shares, classes, 4.0
    )

    monkeypatch.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 256)  # force multiple sample chunks per contig
    acc = ancestry.CompositionAccumulator(n, ranges, sample_shares, shares, classes, 4.0)
    lo = 0
    for em, co in zip(emissions, coords, strict=True):
        acc.add_contig(lo, em, co)
        lo += len(co)
    got_tab, got_ct, got_st = acc.finalize()
    assert_array_equal(got_ct, ref_ct)
    assert_array_equal(got_st, ref_st)
    # Cross-contig sums may reassociate by 1 ULP; rtol=1e-9 / atol=1e-10 covers float64 rounding.
    assert_allclose(got_tab, ref_tab, rtol=1e-9, atol=1e-10)


def test_lazy_evidence_ranks_head_and_tail_ties_parity(monkeypatch):
    rng = np.random.default_rng(303)
    n, m = 8, 30
    scaled = np.broadcast_to(rng.uniform(0.1, 1.0, size=(1, m, 3)).astype(np.float32), (n, m, 3)).copy()
    raw_st = rng.uniform(0.1, 1.0, size=(1, m, 3))
    states = np.broadcast_to(raw_st / raw_st.sum(axis=2, keepdims=True), (n, m, 3)).copy()
    obs = np.ones((n, m), dtype=np.bool_)
    # Keep samples 0..4 identical on sites 0..24; diverge at site 25; keep 5 and 6 exact clones of 0.
    scaled[1, 25, 2] = 0.05
    scaled[2, 25, 2] = 0.99
    scaled[3, 29, 0] = 0.02
    scaled[4, 2, 1] = 0.03
    scaled[7, 0, 0] = 0.01

    dense = ancestry.child_terms(scaled, states, 0.01, 1e-300, observed=obs, packed=True)
    lazy = ancestry.LazyAncestryChild(scaled, states, obs, 0.01, 1e-300, packed=True)
    monkeypatch.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 512)  # forces m_head = 1 and tail streaming
    assert_array_equal(keys._evidence_ranks(lazy), keys._evidence_ranks(dense))


def test_combine_with_sources_fit_and_rate_lazy_parity(monkeypatch):
    sids, names, contigs, params = _two_source_fixture()
    rate_p = RateParameters(bootstrap_replicates=20)

    # Dense unpacked (with_sources + concatenate_terms)
    ct_dense, mod_dense = run.with_sources(contigs, params)
    ft_unpacked = run.concatenate_terms(sids, names, ct_dense, params, mod_dense)
    res_unpacked = run.fit_families(ft_unpacked, params, sources=mod_dense)
    rf_unpacked = rate.estimate_rate(ft_unpacked, res_unpacked.family, res_unpacked.parents, rate_p)

    # Dense packed (combine_with_sources)
    ft_packed, mod_packed = run.combine_with_sources(sids, names, list(contigs), params, consume=True, packed=True)
    assert isinstance(ft_packed.ancestry_child, np.ndarray)
    res_packed = run.fit_families(ft_packed, params, sources=mod_packed)
    rf_packed = rate.estimate_rate(ft_packed, res_packed.family, res_packed.parents, rate_p)

    # Lazy packed (combine_with_sources) with tiny cache ceiling & chunk budget (forces many site/sample chunks)
    with monkeypatch.context() as mp:
        mp.setattr(rel_params, "ANCESTRY_CHILD_CACHE_BYTES", 0)
        mp.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 4096)
        ft_lazy, mod_lazy = run.combine_with_sources(sids, names, list(contigs), params, consume=True, packed=True)
        assert isinstance(ft_lazy.ancestry_child, ancestry.LazyAncestryChild)
        assert isinstance(ft_lazy.ancestry_posterior, ancestry.LazyAncestryPosterior)
        assert ft_lazy.ancestry_child.shape == ft_packed.ancestry_child.shape
        assert ft_lazy.ancestry_posterior.shape == ft_packed.ancestry_posterior.shape
        res_lazy = run.fit_families(ft_lazy, params, sources=mod_lazy)
        rf_lazy = rate.estimate_rate(ft_lazy, res_lazy.family, res_lazy.parents, rate_p)

        # Direct rate._class_weights parity across all four (u, v) slot combinations (latent & sequenced).
        laws = np.ascontiguousarray(np.exp(ft_packed.ancestry_prior))
        rows = np.array([6, 7, 8, 9, 10], dtype=np.int64)
        for slots in ((-1, -1), (4, -1), (-1, 5), (4, 5)):
            ref_sw, ref_bw = rate._class_weights(ft_packed, rows, slots, laws=laws)
            got_sw, got_bw = rate._class_weights(ft_lazy, rows, slots, laws=laws)
            assert_allclose(got_sw, ref_sw, rtol=1e-9, atol=1e-10)
            assert_allclose(got_bw, ref_bw, rtol=1e-9, atol=1e-10)

        # Lazy unpacked (with_sources + concatenate_terms)
        ct_lazy, mod_wl = run.with_sources(contigs, params)
        assert all(isinstance(t.ancestry_child, ancestry.LazyAncestryChild) for t in ct_lazy)
        ft_wl = run.concatenate_terms(sids, names, list(ct_lazy), params, mod_wl, consume=True)
        assert isinstance(ft_wl.ancestry_child, ancestry.LazyAncestryChild)
        res_wl = run.fit_families(ft_wl, params, sources=mod_wl)

        # Read-only dense C/logpost passed directly to search.fit (DenseAncestryChild zero-copy chunked path).
        c_ro = ft_packed.ancestry_child.copy()
        lp_ro = ft_packed.ancestry_posterior.copy()
        c_ro.setflags(write=False)
        lp_ro.setflags(write=False)
        fit_ro = search.fit(
            c_ro, ft_packed.log_prior, lp_ro, ft_packed.ranges, ft_packed.weights,
            max_sweeps=params.max_sweeps, parameters=params,
            class_prior=ft_packed.ancestry_prior, composition=ft_packed.ancestry_composition,
        )
        res_ro = run.publish_families(ft_packed, fit_ro, mod_packed, params)

    for res in (res_packed, res_lazy, res_wl, res_ro):
        assert_array_equal(res.family, res_unpacked.family)
        assert_array_equal(res.parents, res_unpacked.parents)
        assert_array_equal(res.half_sib, res_unpacked.half_sib)
        assert_array_equal(res.sources.slot_class, res_unpacked.sources.slot_class)
        assert res.search == res_unpacked.search and res.converged == res_unpacked.converged
        # Multi-chunk log-likelihood sums may drift by a few ULPs; rtol=1e-9 / atol=1e-10 well below nats scale.
        assert_allclose(res.loglik, res_unpacked.loglik, rtol=1e-9, atol=1e-10)
        assert_allclose(res.member_support, res_unpacked.member_support, rtol=1e-9, atol=1e-10)
        assert_allclose(res.parent_support, res_unpacked.parent_support, rtol=1e-9, atol=1e-10)
        assert_allclose(res.half_sib_gain, res_unpacked.half_sib_gain, rtol=1e-9, atol=1e-10)
        assert_allclose(res.sources.slot_class_probability, res_unpacked.sources.slot_class_probability, rtol=1e-9, atol=1e-10)

    for rf in (rf_packed, rf_lazy):
        assert rf.used_families == rf_unpacked.used_families
        assert rf.status == rf_unpacked.status
        assert_allclose(rf.estimate, rf_unpacked.estimate, rtol=1e-9, atol=1e-10)


def test_lazy_ancestry_bounds_peak_ram_and_handles_empty_range_and_snapshot(monkeypatch):
    rng = np.random.default_rng(404)
    n, m = 120, 1000  # dense packed-55 ancestry_child alone = 52.8 MB (+ 9.6 MB posterior)
    scaled = rng.uniform(0.05, 1.0, size=(n, m, 3)).astype(np.float32)
    obs = np.ones((n, m), dtype=np.bool_)
    child = np.zeros((n, m, 9), dtype=np.float64)
    log_prior = np.zeros((m, 3), dtype=np.float64)
    log_post = np.zeros((n, m, 3), dtype=np.float64)
    coords = np.linspace(0.0, 0.5, m)
    pos = np.arange(1, m + 1, dtype=np.float64) * 1000.0
    ct = run.ContigTerms(child, log_prior, log_post, coords, pos, scaled, obs)
    params = FamilyParameters(source_populations=2, source_fit_sites=64, source_starts=1, source_iterations=5, source_site_iterations=3)
    sids = tuple(f"s{i}" for i in range(n))

    with monkeypatch.context() as mp:
        mp.setattr(rel_params, "ANCESTRY_CHILD_CACHE_BYTES", 0)
        mp.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 2 << 20)
        tracemalloc.start()
        try:
            ft, _ = run.combine_with_sources(sids, ("c1",), [ct], params, consume=False, packed=True)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    assert isinstance(ft.ancestry_child, ancestry.LazyAncestryChild)
    assert isinstance(ft.ancestry_posterior, ancestry.LazyAncestryPosterior)
    # 1-source base buffers in combine_with_sources are ~13.9 MB + states 2.9 MB + <= 2 MiB chunk scratch,
    # strictly below the 52.8 MB dense ancestry_child + 9.6 MB ancestry_posterior that would push peak > 76 MB.
    assert peak_bytes < 32 << 20

    # Empty site range (M = 0) and snapshot/restore with tuple keys instead of dense S arrays.
    g_len = len(ancestry.CONFIGURATIONS)
    empty_c = ancestry.LazyAncestryChild(
        np.empty((4, 0, 3), dtype=np.float32), np.empty((4, 0, 3)), np.empty((4, 0), dtype=np.bool_), 0.01, 1e-300
    )
    empty_p = ancestry.LazyAncestryPosterior(
        np.empty((4, 0, 3), dtype=np.float32), np.empty((4, 0, 3)), np.empty((0, g_len)), 1e-300
    )
    pt0 = partition._Partition(
        empty_c, np.empty((0, 3)), empty_p, FamilyParameters(source_populations=2),
        class_prior=np.log(np.full((6, 0, g_len), 1.0 / g_len)),
    )
    f0 = pt0.new_family([0, 1])
    f1 = pt0.new_family([2, 3])
    assert pt0.class_half_sib_gains([f0], [f1]).shape == (1,)
    assert_allclose(pt0.class_half_sib_gains([f0], [f1]), [0.0], rtol=1e-9, atol=1e-10)
    assert all(pt0.S[i].shape == (0, ancestry.PACKED_PAIR_COUNT) for i in range(4))

    # Non-empty read-only dense C triggers chunked mode and snapshot(keep=True) stores tuples, not S arrays.
    with monkeypatch.context() as mp:
        mp.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 2048)
        c_small = rng.normal(-2.0, 0.3, size=(6, 12, ancestry.PACKED_PAIR_COUNT))
        c_small.setflags(write=False)
        lp_small = np.log(rng.dirichlet(np.ones(g_len), size=(6, 12)))
        cp_small = np.log(rng.dirichlet(np.ones(g_len), size=(4, 12)))
        pt = partition._Partition(c_small, np.zeros((12, 3)), lp_small, class_prior=cp_small)
        assert pt._chunked_class is True
        fa = pt.new_family([0, 1, 2])
        fb = pt.new_family([3, 4])
        pt.new_family([5])
        pt.slots[fa] = (5, -1)
        pt.touch(fa)
        pt.sync_estimates(pt.live())
        snap = pt.snapshot(keep=True)
        assert all(isinstance(v, tuple) for v in snap[4]["S"].values())
        assert all(pt.S[i].shape == (0, ancestry.PACKED_PAIR_COUNT) for i in range(6))
        # Multi-chunk class_values with lo == hi and with sequenced + latent slots (logsumexp of 4 uniform logw = 0).
        v_empty = pt.class_values(partition.FAMILY, [fa], slots=(5, -1), lo=4, hi=4)
        assert_allclose(v_empty, [0.0], rtol=1e-9, atol=1e-10)
        pt.move(0, fb)
        pt.restore(snap)
        assert sorted(pt.members[fa]) == [0, 1, 2]
        assert int(pt.slots[fa, 0]) == 5


# ---------------------------------------------------------------------------
# Item 2: T2-48 _assign_parents selective excl_cache & blocked_included
# ---------------------------------------------------------------------------


def _ref_assign_parents(part: partition._Partition, penalty: float) -> int:
    """Naive _assign_parents that always recomputes blocked_for_any and never sets blocked_included."""
    live = part.live()
    open_families = [int(f) for f in live if -1 in part.slots[f]]
    movers = [p for f in open_families if len(part.members[f]) >= 2 for p in part.members[f]]
    part.sync_estimates(live)
    part.sync_leave(movers)
    part.prefetch_near_best(movers)
    offers = []
    for f in open_families:
        k = int(np.flatnonzero(part.slots[f] == -1)[0])
        other = int(part.slots[f][1 - k])
        allowed = np.ones(part.N, dtype=np.bool_)
        allowed[part.members[f]] = False
        if other >= 0:
            allowed[other] = False
        desc = part.descendants_of(part.members[f])
        if desc:
            allowed[list(desc)] = False
        gains = np.where(allowed, part.slot_logliks(f, allowed), np.nan) - part.ll[f]
        if np.isfinite(gains).any():
            p = keys._top(gains, part.evidence_rank, part.parameters.gain_tolerance)
            offers.append((float(gains[p]), int(f), k, p, False))
        if len(part.members[f]) >= 2:
            for p in part.members[f]:
                gain, _ = search._offer_gain(part, int(f), k, p, True, excluded=None)
                offers.append((float(gain), int(f), k, p, True))
    live_ids = [int(f) for f in part.live()]
    fk = {f: part.key(f) for f in live_ids}
    offers = keys._ranked(offers, tolerance=part.parameters.gain_tolerance, key=lambda o: (part.evidence_rank[o[3]], fk[o[1]]))
    changed, used_f, used_p = 0, set(), set()
    for ranked, f, k, p, member in offers:
        if ranked <= penalty or f in used_f or p in used_p or not part.members[f]:
            continue
        if part.slots[f][k] != -1 or p in part.slots[f]:
            continue
        current = search._offer_gain(part, f, k, p, member, excluded=None)
        if current is None or not current[0] > penalty:
            continue
        undo = None
        if member:
            undo = f
            part.move(p, current[1])
        part.slots[f][k] = p
        if not part.acyclic_with_parent(f, p):
            part.slots[f][k] = -1
            if undo is not None:
                part.move(p, undo)
            continue
        part.ll[f] = part.score(f)
        part.touch(f)
        used_f.add(f)
        used_p.add(p)
        changed += 1
    return changed


def test_t2_48_assign_parents_selective_excl_cache_and_blocked_included_parity(monkeypatch):
    for seed in range(6):
        rng = np.random.default_rng(500 + seed)
        n = 18
        _, gl, obs, p = RB.simulate([None] * n, 35, rng, error=0.03)
        C, logpi, logpost = RB.terms(gl, obs, p)
        params = FamilyParameters(gain_tolerance=1e-6)

        def build():
            dag_rng = np.random.default_rng(1500 + seed)
            pt = partition._Partition(C.copy(), logpi.copy(), logpost.copy(), params)
            fams = [pt.new_family([i, i + 1]) for i in range(0, 12, 2)]
            fams.append(pt.new_family([12, 13, 14]))
            fams.extend(pt.new_family([i]) for i in range(15, 18))
            # Wire the exact same random acyclic initial DAG with up to 1 parent slot filled for both ref and got.
            for idx in range(1, len(fams)):
                if dag_rng.random() < 0.65:
                    par = int(dag_rng.choice([s for g in fams[:idx] for s in pt.members[g]]))
                    pt.slots[fams[idx], 0] = par
                    pt.ll[fams[idx]] = pt.score(fams[idx])
                    pt.touch(fams[idx])
            return pt

        pt_ref = build()
        pt_got = build()
        penalty = -1e9  # force many member and non-member parent assignments + DAG rewiring
        c_ref = _ref_assign_parents(pt_ref, penalty)

        bf_any_calls = 0
        bf_in_targets = 0
        orig_any = pt_got.blocked_for_any
        orig_bf = pt_got.blocked_for
        orig_targets = pt_got.targets
        in_offer = False
        orig_offer = search._offer_gain

        def spy_any(seeds):
            nonlocal bf_any_calls
            bf_any_calls += 1
            return orig_any(seeds)

        def spy_bf(c):
            nonlocal bf_in_targets
            if in_offer:
                bf_in_targets += 1
            return orig_bf(c)

        def spy_offer(*args, **kwargs):
            nonlocal in_offer
            in_offer = True
            try:
                return orig_offer(*args, **kwargs)
            finally:
                in_offer = False

        with monkeypatch.context() as mp:
            mp.setattr(pt_got, "blocked_for_any", spy_any)
            mp.setattr(pt_got, "blocked_for", spy_bf)
            mp.setattr(pt_got, "targets", orig_targets)
            mp.setattr(search, "_offer_gain", spy_offer)
            c_got = search._assign_parents(pt_got, penalty)

        assert c_got == c_ref
        assert pt_got.acyclic()
        assert pt_got.members == pt_ref.members
        assert_array_equal(pt_got.slots, pt_ref.slots)
        assert_allclose(pt_got.ll, pt_ref.ll, rtol=1e-9, atol=1e-10)
        assert bf_in_targets == 0  # _offer_gain skips redundant blocked_for(p)
        # <= N (prefetch_near_best) + <= F (offer collection) + <= N (apply loop) -> strictly O(N) calls.
        assert bf_any_calls <= 3 * n


def test_t2_48_assign_parents_disjoint_and_chain_call_bound(monkeypatch):
    # On a deep chain of N/2 two-member families (N = 40), blocked_for_any runs <= F (offer) + <= N (apply) = O(N).
    rng = np.random.default_rng(606)
    n = 40
    _, gl, obs, p = RB.simulate([None] * n, 12, rng, error=0.05)
    C, logpi, logpost = RB.terms(gl, obs, p)
    pt = partition._Partition(C, logpi, logpost, FamilyParameters())
    fams = [pt.new_family([2 * i, 2 * i + 1]) for i in range(n // 2)]
    # Disjoint families (no parents): accepting a member move to -1 must not invalidate unrelated excl_cache.
    # Suppress non-member offers by making slot_logliks return NaN, and ignore prefetch_near_best's own blocked_for calls.
    in_prefetch = False
    orig_prefetch = pt.prefetch_near_best
    calls = 0
    orig_any = pt.blocked_for_any

    def spy_prefetch(samples):
        nonlocal in_prefetch
        in_prefetch = True
        try:
            return orig_prefetch(samples)
        finally:
            in_prefetch = False

    def spy_any(seeds):
        nonlocal calls
        if not in_prefetch:
            calls += 1
        return orig_any(seeds)

    monkeypatch.setattr(pt, "prefetch_near_best", spy_prefetch)
    monkeypatch.setattr(pt, "blocked_for_any", spy_any)
    monkeypatch.setattr(pt, "slot_logliks", lambda f, allowed: np.full(pt.N, np.nan))
    monkeypatch.setattr(pt, "best_placement", lambda c, exclude=(), **kw: (float(pt.leave_gain(c) + pt.solo[c]), -1))
    changed = search._assign_parents(pt, penalty=-1e9)
    assert changed == len(fams)
    assert pt.acyclic()
    # Every family's excl_cache entry seeded during offer collection stays valid for all other disjoint families!
    assert calls == len(fams)


# ---------------------------------------------------------------------------
# Item 3: Bounded-RAM batched _collapsed_counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["independent", "paired", "long"])
def test_collapsed_counts_single_batch_bit_exact_vs_reference(mode):
    rng_data = np.random.default_rng(707)
    positions = np.sort(rng_data.choice(np.arange(1, 20_000, dtype=np.int64), size=400, replace=False))
    start = np.array([1000, 5000, 12000], dtype=np.int64)
    end = np.array([3000, 5050, 15000], dtype=np.int64)
    copies = np.array([2, 0, 1], dtype=np.int64)
    allele = rng_data.choice([-1, 0, 1], size=len(positions)).astype(np.int8)
    target = rng_data.uniform(0.2, 2.5, size=len(positions))
    bias_bounds = None
    dup = 0.0
    if mode == "independent":
        model = ReadModel(error_rate=0.01)
    elif mode == "paired":
        model = ReadModel(read_length_bp=120, fragment_mean_bp=280.0, fragment_sd_bp=50.0, reference_bias=0.08, duplicate_rate=0.25)
        dup = 0.25
    else:
        model = ReadModel(long_read_mean_bp=800.0, long_read_length_sigma=0.3, reference_bias=0.05, reference_bias_window_bp=200)
        bias_bounds = (
            np.searchsorted(positions, positions - 200),
            np.searchsorted(positions, positions + 200, side="right"),
        )
    ref = _ref_collapsed_counts(positions, allele, start, end, copies, 6.0, model, np.random.default_rng(999), target, dup)
    got = reads._collapsed_counts(
        positions, allele, start, end, copies, 6.0, model, np.random.default_rng(999), target, dup, bias_bounds=bias_bounds
    )
    assert_array_equal(got, ref)

    # Empty positions, empty segments, and zero-SNP active segment return exact zeros.
    assert reads._collapsed_counts(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8), start, end, copies, 5.0, model, np.random.default_rng(1)).shape == (0, 2)
    assert_array_equal(
        reads._collapsed_counts(positions, allele, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 5.0, model, np.random.default_rng(1)),
        np.zeros((len(positions), 2), dtype=np.int64),
    )
    assert_array_equal(
        reads._collapsed_counts(positions, allele, np.array([50_000]), np.array([51_000]), np.array([3]), 5.0, model, np.random.default_rng(1)),
        np.zeros((len(positions), 2), dtype=np.int64),
    )


def test_collapsed_counts_multibatch_subbatch_bounds_and_unbiased_mean(monkeypatch):
    # 1. Clustered sites trigger incidence sub-batching including splitting a single giant read (> max_inc),
    #    never exceeding max_inc in _expand_intervals and never calling full-contig bincount.
    positions = np.concatenate([
        np.arange(1, 500, dtype=np.int64),  # 499 sites packed in [1, 500)
        np.arange(10_000, 25_000, 10, dtype=np.int64),  # 1500 distant sites
    ])
    n_sites = len(positions)
    allele = np.ones(n_sites, dtype=np.int8)
    start = np.array([1], dtype=np.int64)
    end = np.array([500], dtype=np.int64)
    copies = np.array([2], dtype=np.int64)
    target = np.linspace(0.5, 1.5, n_sites)
    m_lr = ReadModel(long_read_mean_bp=800.0, long_read_length_sigma=0.1, reference_bias=0.002, reference_bias_window_bp=100)
    m_pe = ReadModel(read_length_bp=200, fragment_mean_bp=400.0, fragment_sd_bp=20.0, reference_bias=0.002, duplicate_rate=0.2)

    ref_lr = _ref_collapsed_counts(positions, allele, start, end, copies, 20.0, m_lr, np.random.default_rng(77), target, 0.0)
    ref_pe = _ref_collapsed_counts(positions, allele, start, end, copies, 20.0, m_pe, np.random.default_rng(78), target, 0.2)

    max_expanded = 0
    full_bincounts = 0
    win_alt_calls = 0
    orig_expand = reads._expand_intervals
    orig_bincount = np.bincount
    orig_win_alt = reads._window_alt_counts

    def spy_expand(first, size):
        nonlocal max_expanded
        max_expanded = max(max_expanded, int(size.sum()))
        return orig_expand(first, size)

    def spy_bincount(x, weights=None, minlength=0):
        nonlocal full_bincounts
        if int(minlength) >= n_sites:
            full_bincounts += 1
        return orig_bincount(x, weights=weights, minlength=minlength)

    def spy_win_alt(*args, **kwargs):
        nonlocal win_alt_calls
        win_alt_calls += 1
        return orig_win_alt(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(reads, "_expand_intervals", spy_expand)
        mp.setattr(reads.np, "bincount", spy_bincount)
        mp.setattr(reads, "_window_alt_counts", spy_win_alt)
        mp.setattr(reads, "READ_BATCH_READS", 10_000)
        mp.setattr(reads, "READ_BATCH_INCIDENCES", 64)  # smaller than one read's 499-site span!
        # Also test multi-read-batch determinism and bounds.
        got_lr_a = reads._collapsed_counts(positions, allele, start, end, copies, 20.0, m_lr, np.random.default_rng(77), target, 0.0)
        got_lr_b = reads._collapsed_counts(positions, allele, start, end, copies, 20.0, m_lr, np.random.default_rng(77), target, 0.0)
        got_pe_a = reads._collapsed_counts(positions, allele, start, end, copies, 20.0, m_pe, np.random.default_rng(78), target, 0.2)
    assert_array_equal(got_lr_a, got_lr_b)
    assert max_expanded <= 64
    assert full_bincounts == 0
    assert win_alt_calls == 2  # once per call (got_lr_a, got_lr_b), not once per batch!
    assert got_lr_a[:, 0].sum() == 0 and got_lr_a[500:].sum() == 0
    assert got_pe_a[:, 0].sum() == 0 and got_pe_a[500:].sum() == 0
    # Total read counts remain on the exact same scale as the unbatched reference.
    assert abs(float(got_lr_a[:, 1].sum()) - float(ref_lr[:, 1].sum())) < 0.25 * float(ref_lr[:, 1].sum())
    assert abs(float(got_pe_a[:, 1].sum()) - float(ref_pe[:, 1].sum())) < 0.25 * float(ref_pe[:, 1].sum())

    # 2. Pure incidence sub-batching inside a single read batch (1 giant read with total=1, size=499 > max_inc=64)
    #    is bit-identical to un-sub-batched when not (long_bias and duplicate > 0).
    with monkeypatch.context() as mp:
        mp.setattr(reads, "READ_BATCH_INCIDENCES", 64)
        checked_one = 0
        for seed in range(50):
            _, _, _, f_max_lr, cov_lr = reads._long_read_lengths(m_lr)
            n_draw = int(np.random.default_rng(seed).poisson(0.5 * float(target[:499].max()) * (499 + f_max_lr) / cov_lr))
            if n_draw == 1:
                r1 = _ref_collapsed_counts(positions, allele, start, end, np.array([1]), 0.5, m_lr, np.random.default_rng(seed), target, 0.0)
                g1 = reads._collapsed_counts(positions, allele, start, end, np.array([1]), 0.5, m_lr, np.random.default_rng(seed), target, 0.0)
                assert_array_equal(g1, r1)
                checked_one += 1
                if checked_one >= 3:
                    break
        assert checked_one >= 1

    # 3. Unbiased mean depth across many read batches (paired-end with duplicates + target + multiple segments).
    pos_u = np.arange(100, 10_100, 50, dtype=np.int64)  # 200 sites
    al_u = np.ones(len(pos_u), dtype=np.int8)
    st_u = np.array([100, 4000, 7000], dtype=np.int64)
    en_u = np.array([3000, 6000, 10_100], dtype=np.int64)
    cp_u = np.array([1, 2, 1], dtype=np.int64)
    tgt_u = np.where(pos_u < 4000, 0.5, 1.5)
    dup = 0.25
    m_unb = ReadModel(read_length_bp=100, fragment_mean_bp=250.0, fragment_sd_bp=30.0, duplicate_rate=dup)
    with monkeypatch.context() as mp:
        mp.setattr(reads, "READ_BATCH_READS", 37)  # ~100+ batches spanning segment boundaries
        mp.setattr(reads, "READ_BATCH_INCIDENCES", 120)
        got_u = reads._collapsed_counts(pos_u, al_u, st_u, en_u, cp_u, 120.0, m_unb, np.random.default_rng(808), tgt_u, dup)
    # Expected per-site depth = copies * homologue_depth * target * (1 + dup/(1-dup)) = copies * 120 * target / 0.75.
    seg1 = (pos_u >= 100) & (pos_u < 3000)
    seg2 = (pos_u >= 4000) & (pos_u < 6000)
    seg3 = (pos_u >= 7000) & (pos_u < 10_100)
    gap = ~(seg1 | seg2 | seg3)
    assert got_u[gap].sum() == 0
    assert_allclose(got_u[seg1, 1].mean(), 1 * 120.0 * 0.5 / (1.0 - dup), rtol=0.12)  # Monte Carlo 58-site mean
    assert_allclose(got_u[seg2, 1].mean(), 2 * 120.0 * 1.5 / (1.0 - dup), rtol=0.12)  # Monte Carlo 40-site mean
    assert_allclose(got_u[seg3, 1].mean(), 1 * 120.0 * 1.5 / (1.0 - dup), rtol=0.12)  # Monte Carlo 62-site mean


def test_collapsed_counts_memory_stays_bounded_at_high_read_count(monkeypatch):
    # total ~ 300k reads (unbatched read arrays alone would exceed 45 MB); batching at 4096 keeps peak tiny.
    positions = np.array([50, 100, 150, 200], dtype=np.int64)
    allele = np.ones(4, dtype=np.int8)
    start = np.array([0], dtype=np.int64)
    end = np.array([250], dtype=np.int64)
    copies = np.array([2], dtype=np.int64)
    model = ReadModel(long_read_mean_bp=2000.0, long_read_length_sigma=0.2)
    with monkeypatch.context() as mp:
        mp.setattr(reads, "READ_BATCH_READS", 4096)
        mp.setattr(reads, "READ_BATCH_INCIDENCES", 16_384)
        tracemalloc.start()
        try:
            got = reads._collapsed_counts(positions, allele, start, end, copies, 20_000.0, model, np.random.default_rng(909))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert got[:, 1].sum() > 0
    assert peak < 4 << 20
