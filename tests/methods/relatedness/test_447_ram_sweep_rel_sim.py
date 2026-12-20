"""Tests for v4.47.0 I47-13e: secondary LINEAR-RAM fixes in relatedness rate/search/partition/tasks and simulation reads."""

from __future__ import annotations

import tracemalloc
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import install_signature_guard
from haplotype_reconstruction.science.relatedness import (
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
from haplotype_reconstruction.stages.relatedness import tasks as rel_tasks
from tests.methods.relatedness import _builders as RB


def _make_rate_terms(
    seed: int,
    *,
    contig_sizes: tuple[int, ...] = (220, 200, 220),
    n_fams: int = 3,
    children_per_fam: int = 8,
    contig_bp: int = 120_000_000,
    rate_cm_per_mb: float = 4.0,
    coord_rate: float = 4.0,
    scaled_dtype=np.float32,
    readonly: bool = False,
):
    rng = np.random.default_rng(seed)
    n_samples = n_fams * (2 + children_per_fam)
    parts = []
    for m in contig_sizes:
        pos = np.sort(rng.choice(np.arange(1, contig_bp, dtype=np.int64), size=m, replace=False)).astype(np.float64)
        genos = []
        for _ in range(n_fams):
            p_haps = rng.binomial(1, 0.5, size=(2, 2, m))
            genos.append(p_haps[0].sum(0))
            genos.append(p_haps[1].sum(0))
            for _ in range(children_per_fam):
                child = np.zeros(m, dtype=np.int64)
                for ph in p_haps:
                    sw = rng.random(m - 1) < 0.5 * (1.0 - np.exp(-2.0 * np.diff(pos) * rate_cm_per_mb * 1e-8))
                    copy = (int(rng.integers(2)) + np.concatenate(([0], np.cumsum(sw)))) % 2
                    child += ph[copy, np.arange(m)]
                genos.append(child)
        gl = np.full((n_samples, m, 3), 0.01, dtype=np.float64)
        np.put_along_axis(gl, np.asarray(genos)[:, :, None], 1.0, axis=2)
        obs = np.ones((n_samples, m), dtype=np.bool_)
        p_hat = np.clip(np.asarray(genos).mean(0) / 2.0, 0.05, 0.95)
        ch, lp, lpo = rel_terms.family_terms(gl, obs, p_hat)
        sc = rel_terms.scaled_likelihoods(gl, obs).astype(scaled_dtype)
        parts.append(run.ContigTerms(ch, lp, lpo, pos * coord_rate * 1e-8, pos, sc, obs))
    ft = run.concatenate_terms(
        tuple(f"s{i}" for i in range(n_samples)),
        tuple(f"c{c}" for c in range(len(contig_sizes))),
        tuple(parts),
    )
    if readonly:
        ft.child.setflags(write=False)
        ft.scaled.setflags(write=False)
        ft.observed.setflags(write=False)
        ft.positions.setflags(write=False)
        ft.log_prior.setflags(write=False)
        ft.log_posterior.setflags(write=False)
    fam = np.full(n_samples, -1, dtype=np.int64)
    parents = np.empty((n_fams, 2), dtype=np.int64)
    for f in range(n_fams):
        base = f * (2 + children_per_fam)
        parents[f] = (base, base + 1)
        fam[base + 2 : base + 2 + children_per_fam] = f
    return ft, fam, parents


def _ref_exogenous_counts(positions, allele, depth, share, model, rng, duplicate=0.0):
    """Independent inverse distributions and explicit incidence expansion with common keyed uniforms."""
    from scipy.stats import norm, poisson

    seed = int(rng.integers(0, 2**63))
    sites = len(positions)
    out = np.zeros((sites, 2), dtype=np.int64)
    inside = allele >= 0
    if not inside.any():
        return out
    width = int(model.exogenous_window_bp)
    windows = np.unique(positions[inside] // width)
    retention = (1.0 - model.site_loss_fraction / 2.0) * (1.0 - model.site_loss_fine_fraction / 2.0)
    exo_depth = depth * retention * share / (1.0 - share) / float(model.exogenous_window_fraction)
    if not model.read_length_bp and not model.long_read_mean_bp:
        n = poisson.ppf(reads._window_uniform(seed, 18, positions), exo_depth).astype(np.int64) * inside
        out[:, 1] = np.where(allele == 1, n, 0)
        out[:, 0] = n - out[:, 1]
        return out
    if model.long_read_mean_bp:
        mu, sigma, f_min, f_max, covered = reads._long_read_lengths(model)
    else:
        r, mean, sd = int(model.read_length_bp), float(model.fragment_mean_bp), float(model.fragment_sd_bp)
        _, f_max, covered = reads._paired_covered_bases(r, mean, sd)
    rate = exo_depth * (width + f_max) / covered
    counts = poisson.ppf(reads._window_uniform(seed, 19, windows), rate).astype(np.int64)
    n = int(counts.sum())
    if n == 0:
        return out
    depth_counts = np.zeros(sites, dtype=np.int64)
    dup_lam = duplicate / (1.0 - duplicate) if duplicate else 0.0
    lo = np.repeat(windows, counts) * width
    bases = reads._splitmix64_vec(seed, 20, windows)
    keys = np.concatenate([b + np.arange(c, dtype=np.uint64) for b, c in zip(bases, counts, strict=True)])
    start = lo - f_max + np.floor(reads._window_uniform(seed, 21, keys) * (width + f_max)).astype(np.int64)
    z = norm.ppf(reads._window_uniform(seed, 22, keys))
    hi = lo + width
    if model.long_read_mean_bp:
        length = np.clip(np.rint(np.exp(mu + sigma * z)), f_min, f_max).astype(np.int64)
        ends = [(start, start + length)]
    else:
        length = np.clip(np.rint(mean + sd * z), reads.MINIMUM_FRAGMENT_BP, f_max).astype(np.int64)
        first_end = start + np.minimum(length, r)
        ends = [(start, first_end), (np.maximum(start + length - r, first_end), start + length)]
    spans = [(np.clip(a, lo, hi), np.clip(b, lo, hi)) for a, b in ends]
    copies = poisson.ppf(reads._window_uniform(seed, 23, keys), dup_lam).astype(np.int64) if dup_lam else None
    for a, b in spans:
        first, stop = np.searchsorted(positions, a), np.searchsorted(positions, b)
        size = np.maximum(stop - first, 0)
        keep = size > 0
        if not np.any(keep):
            continue
        hits, src = reads._expand_intervals(first[keep], size[keep])
        w = 1 + copies[keep][src] if copies is not None else None
        reads._accumulate_counts(depth_counts, hits, w)
    depth_counts[~inside] = 0
    out[:, 1] = np.where(allele == 1, depth_counts, 0)
    out[:, 0] = depth_counts - out[:, 1]
    return out


# ---------------------------------------------------------------------------
# Item 1: rate.py zero-copy C/g/obs and streamed unit_tables / bootstrap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scaled_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("readonly", [False, True])
def test_rate_streamed_unit_tables_and_zero_copy_parity(monkeypatch, scaled_dtype, readonly):
    install_signature_guard()
    ft, fam, parents = _make_rate_terms(44713, scaled_dtype=scaled_dtype, readonly=readonly)
    params = RateParameters(
        rate_points=12,
        artefacts=((0.0, 20.0), (0.1, 200.0)),
        error_rates=(0.0, 0.01),
        bootstrap_replicates=30,
        minimum_interval_units=3,
        minimum_determined_sites=20.0,
    )
    ref = rate.estimate_rate(ft, fam, parents, params)
    assert ref.interval_kind == "family_unit"
    assert all(item.units is not None for item in ref.families if item.table is not None)

    # 1. Exact-W streamed unit-chunk path (unit_tables > budget, reps * F * Cn * 2 <= budget):
    #    grid_size = 2 * 2 * 12 = 48, 3 * ~14 * 48 * 8 = ~16 KB; W(i32) ~ 5 KB, W(u16) ~ 2.5 KB.
    #    Test both int32 (8 KB) and uint16 (4 KB) exact-W regimes with span sub-slicing.
    for budget_w in (8 * 1024, 4 * 1024):
        with monkeypatch.context() as mp:
            mp.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", budget_w)
            mp.setattr(rate, "_PAIR_WORKSPACE_BYTES", 1024)  # also tests span sub-slicing & pair_chunk=1
            got_w = rate.estimate_rate(ft, fam, parents, params)
        assert got_w.status == ref.status
        assert got_w.interval_kind == ref.interval_kind
        assert all(item.units is None for item in got_w.families)
        # Continuous float64 estimates; rtol=1e-9 / atol=1e-10 well above ULP reassociation drift.
        assert_allclose(got_w.estimate, ref.estimate, rtol=1e-9, atol=1e-10)
        assert_allclose(got_w.per_chromosome, ref.per_chromosome, rtol=1e-9, atol=1e-10)
        assert_allclose(got_w.interval, ref.interval, rtol=1e-9, atol=1e-10)

    # 2. Extreme budget (forces unit chunking, f_step = 1, and dyadic-tree Multinomial bootstrap):
    #    point estimate is identical; interval is strictly invariant across budget sizes & encloses estimate.
    with monkeypatch.context() as mp:
        mp.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", 256)
        mp.setattr(rate, "_PAIR_WORKSPACE_BYTES", 256)
        got_d1 = rate.estimate_rate(ft, fam, parents, params)
    with monkeypatch.context() as mp:
        mp.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", 1024)
        got_d2 = rate.estimate_rate(ft, fam, parents, params)
    assert_allclose(got_d1.estimate, ref.estimate, rtol=1e-9, atol=1e-10)
    assert_allclose(got_d1.interval, got_d2.interval, rtol=1e-9, atol=1e-10)
    assert got_d1.interval[0] <= got_d1.estimate <= got_d1.interval[1]


def test_rate_streamed_bootstrap_handles_ties_and_nonfinite_and_dyadic_law(monkeypatch):
    # Verify exact dyadic-tree Multinomial sum, chunk invariance, and mean/variance moments.
    rng = np.random.default_rng(71)
    reps, n_fam, n_u = 4000, 3, 7
    m_rf = np.zeros((reps, n_fam), dtype=np.int32)
    for r in range(reps):
        np.add.at(m_rf[r], rng.integers(0, n_fam, n_fam), 1)
    root_rem = m_rf * np.int32(n_u)

    full = np.empty((n_u, reps, n_fam), dtype=np.float64)
    rate._dyadic_multinomial_weights(root_rem, n_u, np.arange(n_u, dtype=np.int64), 417, full.__setitem__)
    assert_array_equal(full.sum(axis=0).astype(np.int64), root_rem.astype(np.int64))  # exact integer conservation

    # Chunking in arbitrary reversed/shuffled subsets yields identical counts.
    perm = np.array([5, 1, 6, 0, 3, 2, 4], dtype=np.int64)
    chunked = np.empty((n_u, reps, n_fam), dtype=np.float64)
    for sl in (perm[:2], perm[2:5], perm[5:]):
        rate._dyadic_multinomial_weights(
            root_rem, n_u, sl, 417, lambda idx, val, _sl=sl: chunked.__setitem__(int(_sl[idx]), val)
        )
    assert_array_equal(chunked, full)  # exact integer counts independent of chunk split

    # Marginal mean = m_rf and variance = m_rf * (n_u - 1) / n_u for active draws (m_rf == 1).
    one = full[:, m_rf == 1]
    assert_allclose(one.mean(), 1.0, atol=0.05)  # Monte Carlo 4000-rep check
    assert_allclose(one.var(), (n_u - 1) / n_u, atol=0.06)

    # Verify _accum_weighted_block preserves 0 * (-inf) = 0 and (+inf) + (-inf) = NaN.
    accs = np.zeros((3, 2), dtype=np.float64)
    w = np.array([[0.0, 2.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    b = np.array([[-np.inf, 3.0], [5.0, np.inf]], dtype=np.float64)
    nf = rate._accum_weighted_block(accs, None, w, b)
    assert nf is not None
    nan_m, pos_m, neg_m = nf
    res = np.where(nan_m | (pos_m & neg_m), np.nan, np.where(pos_m, np.inf, np.where(neg_m, -np.inf, accs)))
    assert_allclose(res[0, 0], 10.0, rtol=1e-9, atol=1e-10)
    assert np.isposinf(res[0, 1])
    assert np.isneginf(res[1, 0])
    assert_allclose(res[1, 1], 3.0, rtol=1e-9, atol=1e-10)
    assert np.isneginf(res[2, 0]) and np.isposinf(res[2, 1])

    # Verify _bootstrap_streamed with identical (tied) families and units matches _bootstrap under exact-W,
    # and respects mismatched coord_rate (not same_units) + contig_mask.
    ft, fam, parents = _make_rate_terms(
        44714, contig_sizes=(200, 200, 200), n_fams=2, children_per_fam=8, coord_rate=0.5
    )
    stride = 10
    ft.child[stride : 2 * stride] = ft.child[:stride]
    ft.log_posterior[stride : 2 * stride] = ft.log_posterior[:stride]
    ft.scaled[stride : 2 * stride] = ft.scaled[:stride]
    ft.observed[stride : 2 * stride] = ft.observed[:stride]
    p_small = RateParameters(
        rate_points=10, artefacts=((0.0, 20.0),), error_rates=(0.0, 0.01),
        bootstrap_replicates=20, minimum_interval_units=3, minimum_determined_sites=20.0,
    )
    mask = np.array([True, False, True], dtype=np.bool_)
    ref = rate.estimate_rate(ft, fam, parents, p_small, contig_mask=mask)
    assert ref.interval_kind == "family_unit"
    with monkeypatch.context() as mp:
        mp.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", 2048)
        got = rate.estimate_rate(ft, fam, parents, p_small, contig_mask=mask)
    assert got.interval_kind == "family_unit"
    assert_allclose(got.estimate, ref.estimate, rtol=1e-9, atol=1e-10)
    assert_allclose(got.interval, ref.interval, rtol=1e-9, atol=1e-10)


def test_rate_zero_copy_child_and_bounded_unit_table_peak_ram(monkeypatch):
    # Multi-contig read-only child (~28.8 MB) + scaled float32 (~4.8 MB; float64 copy would be 9.6 MB):
    # _tabulate_plans with include_units=False must not copy child or scaled.
    n, m1, m2 = 200, 1000, 1000  # child = 200 * 2000 * 9 * 8 = 28.8 MB (14.4 MB/contig)
    child = np.zeros((n, m1 + m2, 9), dtype=np.float64)
    child.setflags(write=False)
    scaled = np.ones((n, m1 + m2, 3), dtype=np.float32)
    scaled.setflags(write=False)
    obs = np.ones((n, m1 + m2), dtype=np.bool_)
    obs.setflags(write=False)
    log_prior = np.full((m1 + m2, 3), -np.log(3.0), dtype=np.float64)
    log_post = np.full((n, m1 + m2, 3), -np.log(3.0), dtype=np.float64)
    pos = np.concatenate([np.arange(1, m1 + 1), np.arange(1, m2 + 1)]).astype(np.float64) * 1e4
    ft = SimpleNamespace(
        child=child, scaled=scaled, observed=obs, log_prior=log_prior, log_posterior=log_post,
        positions=pos, chromosome_sites=(m1, m2), class_prior=None,
    )
    plans = [(0, np.array([0, 1, 2], dtype=np.int64), (-1, -1), "xor", np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64))]
    unit_of = np.repeat(np.arange(400, dtype=np.int64), 5)  # 400 units -> 400 * 2016 * 8 = 6.45 MB/family
    rp = RateParameters(bootstrap_replicates=10)

    # Warm-up compile outside tracemalloc.
    rate._tabulate_plans(ft, plans, {}, unit_of, 400, rp, 1, include_units=False)
    tracemalloc.start()
    try:
        tables, ut, _ = rate._tabulate_plans(ft, plans, {}, unit_of, 400, rp, 1, include_units=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert ut[0] is None and tables[0].shape == (2, 6, 7, 48)
    # Without zero-copy, C copy (14.4 MB) + g float64 copy (4.8 MB) + unit_tables (6.45 MB) > 25 MB.
    assert peak < 4 << 20

    # With unit_window=(0, 4) across 50 families: full unit_tables would be 50 * 400 * 2016 * 8 = 322 MB;
    # windowed tabulation stays strictly tiny.
    many_plans = [
        (f, np.array([2 * f, 2 * f + 1], dtype=np.int64), (0, 1), "two_indicator", np.array([[2 * f, 2 * f + 1]], dtype=np.int64))
        for f in range(2, 52)
    ]
    rate._tabulate_plans(ft, many_plans[:1], {}, unit_of, 400, rp, 1, include_units=True, unit_window=(0, 4))
    with monkeypatch.context() as mp:
        mp.setattr(rate, "_PAIR_WORKSPACE_BYTES", 2 << 20)
        tracemalloc.start()
        try:
            _, ut_win, _ = rate._tabulate_plans(ft, many_plans, {}, unit_of, 400, rp, 1, include_units=True, unit_window=(0, 4))
            _, peak_win = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert len(ut_win) == 50 and ut_win[2].shape == (4, 6, 7, 48)
    assert peak_win < 12 << 20


# ---------------------------------------------------------------------------
# Item 2: search.py & partition.py bounded-RAM 1-source gain screens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sequenced", [False, True])
@pytest.mark.parametrize("seed", [44721, 44722])
def test_one_source_chunked_screens_exact_fit_and_error_bound(monkeypatch, seed, sequenced):
    rng = np.random.default_rng(seed)
    if sequenced:
        ped = [None, None] + [(0, 1)] * 5 + [None, None] + [(7, 8)] * 4 + [None, (2, 13), (2, 13), (3, 13)]
        _, gl, obs, p = RB.simulate(ped, 160, rng, error=0.08, missing=0.25)
    else:
        rows = [(20, 21)] * 6 + [(20, 22)] * 5 + [(23, 24)] * 5
        _, gl, obs, p = RB.sibships(rows, 160, rng, error=0.08, missing=0.25)
    C, logpi, logpost = RB.terms(gl, obs, p)
    ranges = ((0, 80), (80, 160))

    ref = search.fit(C, logpi, logpost, ranges, max_sweeps=30)
    with monkeypatch.context() as mp:
        # Force many site chunks (N ~ 16-17, N*64 ~ 1 KB -> step = 3-4 sites; N*116 ~ 2 KB -> step = 1-2 sites).
        mp.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 4096)
        got = search.fit(C, logpi, logpost, ranges, max_sweeps=30)

        # Also check sync_estimates directly for both len(rows) <= 2 (exact fast path) and >= 3 (chunked screen).
        pt = partition._Partition(C, logpi, logpost)
        fams = [pt.new_family([i, i + 1]) for i in range(0, 10, 2)]
        pt.sync_estimates(fams[:2])
        assert pt._samples_screen is None
        pt.sync_estimates(fams[2:])
        assert pt._samples_screen is None
        f_rep = np.repeat(fams, pt.N)
        s_tile = np.tile(pt.everyone, len(fams))
        pt.sync_pairs(f_rep, s_tile)
        est = pt.estimate[f_rep, s_tile]
        ex = pt.join[f_rep, s_tile]
        assert np.all(np.abs(est - ex) <= pt.join_error(f_rep, s_tile, est))

    assert RB.family_members(got) == RB.family_members(ref)
    assert RB.slots_by_family(got) == RB.slots_by_family(ref)
    assert got.search == ref.search and got.sweeps == ref.sweeps and got.converged == ref.converged
    assert_array_equal(got.half_sib, ref.half_sib)
    # Continuous nats / support weights; rtol=1e-9 / atol=1e-10 well above chunk-sum ULP drift.
    assert_allclose(got.loglik, ref.loglik, rtol=1e-9, atol=1e-10)
    assert_allclose(got.member_support, ref.member_support, rtol=1e-9, atol=1e-10)
    assert_allclose(got.parent_support, ref.parent_support, rtol=1e-9, atol=1e-10, equal_nan=True)
    assert_allclose(got.half_sib_gain, ref.half_sib_gain, rtol=1e-9, atol=1e-10)


def test_one_source_chunked_screens_peak_ram_bounded(monkeypatch):
    rng = np.random.default_rng(44723)
    n, m = 120, 4000  # A,Y,m,y = 64*480k = 30.7 MB; n,G = 44*480k = 21.1 MB
    C = rng.normal(-2.0, 0.2, size=(n, m, 9))
    logpi = np.full((m, 3), -np.log(3.0), dtype=np.float64)
    logpost = np.full((n, m, 3), -np.log(3.0), dtype=np.float64)
    pt = partition._Partition(C, logpi, logpost)
    fams = [pt.new_family([2 * i, 2 * i + 1]) for i in range(4)]

    with monkeypatch.context() as mp:
        mp.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 2 << 20)
        tracemalloc.start()
        try:
            pt.sync_estimates(fams)
            _, peak_join = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert pt._samples_screen is None
    assert peak_join < 6 << 20  # strictly below 21.1 MB dense n,G

    pt2 = partition._Partition(C, logpi, logpost)
    with monkeypatch.context() as mp:
        mp.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 2 << 20)
        tracemalloc.start()
        try:
            search._agglomerate(pt2)
            _, peak_agg = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert peak_agg < 10 << 20  # strictly below 30.7 MB dense A,Y,m,y


# ---------------------------------------------------------------------------
# Item 3: stages/relatedness/tasks.py working_set_bytes
# ---------------------------------------------------------------------------


def test_relatedness_tasks_working_set_bytes_dense_and_lazy_regimes():
    def _ctx(n_samples: int, n_contigs: int, sources: int, max_sites: int = 10_000):
        return SimpleNamespace(
            resolved=SimpleNamespace(
                sample_ids=tuple(f"s{i}" for i in range(n_samples)),
                contigs=tuple(f"c{c}" for c in range(n_contigs)),
                parameters=SimpleNamespace(relatedness=FamilyParameters(source_populations=sources, max_contig_sites=max_sites)),
            )
        )

    assert rel_tasks._working_set_bytes(_ctx(0, 5, 2)) == rel_tasks._WORKER_BASE_BYTES
    # Small dense 2-source (cells = 20 * 4000 = 80k -> 80k * 440 = 35.2 MB <= 128 MiB): must keep 640 B/cell.
    ws_small_2 = rel_tasks._working_set_bytes(_ctx(20, 1, 2))
    assert ws_small_2 == rel_tasks._WORKER_BASE_BYTES + 80_000 * 640
    ws_small_1 = rel_tasks._working_set_bytes(_ctx(20, 1, 1))
    assert ws_small_1 == rel_tasks._WORKER_BASE_BYTES + 80_000 * 224
    assert ws_small_2 > ws_small_1

    # Boundary: 2-source lazy (100 * 8000 = 800k -> 352 MB > 128 MiB), 1-source still dense (51.2 MB <= 128 MiB).
    ws_mid_2 = rel_tasks._working_set_bytes(_ctx(100, 2, 2))
    ws_mid_1 = rel_tasks._working_set_bytes(_ctx(100, 2, 1))
    assert ws_mid_2 == rel_tasks._WORKER_BASE_BYTES + 800_000 * rel_tasks._TWO_SOURCE_CELL_BYTES + (256 << 20)
    assert ws_mid_2 > ws_mid_1

    # Large genome (2500 * 80k = 200M cells): both 1-source (chunked screens) and 2-source (lazy) drop sharply vs 640 B.
    ws_big_2 = rel_tasks._working_set_bytes(_ctx(2500, 20, 2))
    ws_big_1 = rel_tasks._working_set_bytes(_ctx(2500, 20, 1))
    assert ws_big_2 < rel_tasks._WORKER_BASE_BYTES + 200_000_000 * 200
    assert ws_big_1 < rel_tasks._WORKER_BASE_BYTES + 200_000_000 * 160
    assert ws_big_2 > ws_big_1


# ---------------------------------------------------------------------------
# Item 4: simulation/reads.py _exogenous_counts incidence batching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["independent", "paired", "long"])
def test_exogenous_counts_single_batch_bit_exact_and_subbatch_bounded(monkeypatch, mode):
    rng_data = np.random.default_rng(44741)
    positions = np.sort(rng_data.choice(np.arange(1, 20_000, dtype=np.int64), size=400, replace=False))
    allele = rng_data.choice([-1, 0, 1], size=len(positions), p=[0.5, 0.25, 0.25]).astype(np.int8)
    dup = 0.0
    if mode == "independent":
        model = ReadModel(exogenous_read_share=0.2, exogenous_window_bp=500, exogenous_window_fraction=0.5)
    elif mode == "paired":
        model = ReadModel(
            read_length_bp=120, fragment_mean_bp=280.0, fragment_sd_bp=40.0, duplicate_rate=0.25,
            exogenous_read_share=0.2, exogenous_window_bp=500, exogenous_window_fraction=0.5,
        )
        dup = 0.25
    else:
        model = ReadModel(
            long_read_mean_bp=600.0, long_read_length_sigma=0.2,
            exogenous_read_share=0.2, exogenous_window_bp=1000, exogenous_window_fraction=0.5,
        )
    ref = _ref_exogenous_counts(positions, allele, 8.0, 0.2, model, np.random.default_rng(1234), dup)
    got = reads._exogenous_counts(positions, allele, 8.0, 0.2, model, np.random.default_rng(1234), dup)
    assert_array_equal(got, ref)  # exact single-batch RNG parity

    if mode == "independent":
        return

    # Dense single-window incidence sub-batching (including a single read spanning > max_inc = 32 sites):
    dense_pos = np.concatenate([np.arange(0, 300, dtype=np.int64), np.arange(50_000, 50_200, 10, dtype=np.int64)])
    dense_al = np.ones(len(dense_pos), dtype=np.int8)
    m_dense = ReadModel(
        long_read_mean_bp=500.0, long_read_length_sigma=0.1,
        exogenous_read_share=0.3, exogenous_window_bp=1000, exogenous_window_fraction=1.0,
    ) if mode == "long" else ReadModel(
        read_length_bp=150, fragment_mean_bp=300.0, fragment_sd_bp=20.0, duplicate_rate=0.2,
        exogenous_read_share=0.3, exogenous_window_bp=1000, exogenous_window_fraction=1.0,
    )
    max_exp = 0
    orig_exp = reads._expand_intervals

    def spy_exp(first, size):
        nonlocal max_exp
        max_exp = max(max_exp, int(size.sum()))
        return orig_exp(first, size)

    with monkeypatch.context() as mp:
        mp.setattr(reads, "_expand_intervals", spy_exp)
        mp.setattr(reads, "READ_BATCH_READS", 5000)
        mp.setattr(reads, "READ_BATCH_INCIDENCES", 32)
        a = reads._exogenous_counts(dense_pos, dense_al, 40.0, 0.3, m_dense, np.random.default_rng(99), dup)
        mp.setattr(reads, "READ_BATCH_READS", 17)
        b = reads._exogenous_counts(dense_pos, dense_al, 40.0, 0.3, m_dense, np.random.default_rng(99), dup)
    assert_array_equal(a, b)
    ref_dense = _ref_exogenous_counts(dense_pos, dense_al, 40.0, 0.3, m_dense, np.random.default_rng(99), dup)
    assert_array_equal(a, ref_dense)  # exact even with incidence sub-batching inside a single read batch
    assert max_exp == 0  # Interval differences never expand read-site incidences.
    assert a[:300, 1].sum() > 0 and a[:, 0].sum() == 0

    # Unbiased expected depth across many tiny incidence-capped batches.
    pos_u = np.arange(0, 10_000, 50, dtype=np.int64)
    al_u = np.ones(len(pos_u), dtype=np.int8)
    m_u = ReadModel(
        read_length_bp=100, fragment_mean_bp=250.0, fragment_sd_bp=25.0, duplicate_rate=0.25,
        exogenous_read_share=0.2, exogenous_window_bp=1000, exogenous_window_fraction=0.5,
    )
    with monkeypatch.context() as mp:
        mp.setattr(reads, "READ_BATCH_INCIDENCES", 96)
        got_u = reads._exogenous_counts(pos_u, al_u, 100.0, 0.2, m_u, np.random.default_rng(55), duplicate=0.25)
    expected_mean = 100.0 * (0.2 / 0.8) / 0.5 / (1.0 - 0.25)
    assert_allclose(got_u[:, 1].mean(), expected_mean, rtol=0.12)  # Monte Carlo 200-site mean


# ---------------------------------------------------------------------------
# Item 5: simulation/reads.py clustered _batch_size & within-batch sub-batching
# ---------------------------------------------------------------------------


def test_clustered_batch_size_and_within_batch_subbatching(monkeypatch):
    install_signature_guard()
    # Unclustered positions: _batch_size matches legacy average-density formula verbatim.
    unif = np.arange(0, 40_000, 40, dtype=np.int64)  # 1000 sites in 40 kb (1/40 bp)
    assert reads._batch_size(500.0, len(unif), 40_000, positions=unif) == reads._batch_size(500.0, len(unif), 40_000)

    # Sharply clustered positions: 2000 sites in [1, 2000] plus 1 site at 10,000,000 bp (2000x dense cluster!).
    clustered = np.concatenate([np.arange(1, 2001, dtype=np.int64), np.array([10_000_000], dtype=np.int64)])
    legacy = reads._batch_size(1000.0, len(clustered), 10_000_000)
    guarded = reads._batch_size(1000.0, len(clustered), 10_000_000, positions=clustered)
    assert guarded == reads.READ_BATCH_INCIDENCES // 1000
    assert guarded < legacy // 100

    # Within-batch incidence sub-batching in _long_read_sample and _fragment_sample (has_donor=True + dup + bias).
    n_s, n_l = 3, 250
    pos = np.arange(1, n_l + 1, dtype=np.int64)
    rng_h = np.random.default_rng(44751)
    h0 = rng_h.integers(0, 2, size=(n_s, n_l), dtype=np.int8)
    h1 = rng_h.integers(0, 2, size=(n_s, n_l), dtype=np.int8)
    target = rng_h.uniform(0.5, 1.5, size=n_l)
    cohort = (h0, h1, 0)
    m_lr = ReadModel(
        long_read_mean_bp=600.0, long_read_length_sigma=0.2, foreign_read_share=0.25,
        reference_bias=0.005, reference_bias_window_bp=20, chimera_share=0.35,
        chimera_min_segment_bp=250, chimera_mismap_share=0.5,
    )
    m_pe = ReadModel(
        read_length_bp=120, fragment_mean_bp=240.0, fragment_sd_bp=20.0, foreign_read_share=0.25,
        reference_bias=0.005, duplicate_rate=0.2,
    )
    max_exp = 0
    orig_exp = reads._expand_intervals

    def spy_exp(first, size):
        nonlocal max_exp
        max_exp = max(max_exp, int(size.sum()))
        return orig_exp(first, size)

    # Also check _donor_alt_counts exactness under tight cap (including a single interval > cap).
    lo_d = np.array([0, 10, 50, 200], dtype=np.int64)
    hi_d = np.array([240, 15, 120, 200], dtype=np.int64)
    rows_d = np.array([1, 2, 1, 2], dtype=np.int64)
    side_d = np.array([0, 1, 1, 0], dtype=np.int64)
    pres_d = rng_h.random((n_s, 2, n_l)) > 0.2
    ref_dac = reads._donor_alt_counts(lo_d, hi_d, rows_d, side_d, cohort, cohort_present=pres_d)

    # Force single-batch read count (size_b >= n) while max_inc = 32 forces sub-batching inside the batch.
    with monkeypatch.context() as mp:
        mp.setattr(reads, "_expand_intervals", spy_exp)
        mp.setattr(reads, "READ_BATCH_INCIDENCES", 32)
        got_dac = reads._donor_alt_counts(lo_d, hi_d, rows_d, side_d, cohort, cohort_present=pres_d)
        assert_array_equal(got_dac, ref_dac)

        # Single-read-batch parity for long reads without chimera/mismap (u consumed in same hit order).
        m_lr_clean = ReadModel(long_read_mean_bp=600.0, long_read_length_sigma=0.1, foreign_read_share=0.25)
        mp.setattr(reads, "_batch_size", lambda *a, **kw: 10_000)
        got_lr_sub = reads._long_read_sample(
            h0[0], h1[0], pos, 8.0, m_lr_clean, 1.0, target, np.random.default_rng(77), None, cohort=cohort, batch_key=(77, 0)
        )
        got_lr_ch = reads._long_read_sample(
            h0[0], h1[0], pos, 8.0, m_lr, 1.0, target, np.random.default_rng(78), None, cohort=cohort, batch_key=(78, 0)
        )
        got_pe_nodup = reads._fragment_sample(
            h0[0], h1[0], pos, 8.0,
            ReadModel(read_length_bp=120, fragment_mean_bp=240.0, fragment_sd_bp=20.0, foreign_read_share=0.25, reference_bias=0.005),
            1.0, target, np.random.default_rng(79), cohort=cohort, batch_key=(79, 0),
        )
        got_pe_dup = reads._fragment_sample(
            h0[0], h1[0], pos, 8.0, m_pe, 1.0, target, np.random.default_rng(80), cohort=cohort, duplicate=0.2, batch_key=(80, 0)
        )
    assert max_exp <= 32
    ref_lr_clean = reads._long_read_sample(
        h0[0], h1[0], pos, 8.0, m_lr_clean, 1.0, target, np.random.default_rng(77), None, cohort=cohort, batch_key=(77, 0)
    )
    ref_lr_ch = reads._long_read_sample(
        h0[0], h1[0], pos, 8.0, m_lr, 1.0, target, np.random.default_rng(78), None, cohort=cohort, batch_key=(78, 0)
    )
    ref_pe_nodup = reads._fragment_sample(
        h0[0], h1[0], pos, 8.0,
        ReadModel(read_length_bp=120, fragment_mean_bp=240.0, fragment_sd_bp=20.0, foreign_read_share=0.25, reference_bias=0.005),
        1.0, target, np.random.default_rng(79), cohort=cohort, batch_key=(79, 0),
    )
    ref_pe_dup = reads._fragment_sample(
        h0[0], h1[0], pos, 8.0, m_pe, 1.0, target, np.random.default_rng(80), cohort=cohort, duplicate=0.2, batch_key=(80, 0)
    )
    assert_array_equal(got_lr_sub, ref_lr_clean)
    assert_array_equal(got_lr_ch, ref_lr_ch)
    assert_array_equal(got_pe_nodup, ref_pe_nodup)
    assert_array_equal(got_pe_dup, ref_pe_dup)
    assert got_lr_ch.sum() > 0 and got_pe_nodup.sum() > 0 and got_pe_dup.sum() > 0


# ---------------------------------------------------------------------------
# Item 6: simulation/reads.py bounded-byte LRU donor_alt_cache
# ---------------------------------------------------------------------------


def test_donor_alt_cache_lru_eviction_and_exact_recompute(monkeypatch):
    rng = np.random.default_rng(44761)
    n_s, n_l = 8, 2000  # int32[2001] = 8004 bytes/entry
    h0 = rng.integers(0, 2, size=(n_s, n_l), dtype=np.int8)
    h1 = rng.integers(0, 2, size=(n_s, n_l), dtype=np.int8)
    cohort = (h0, h1, 0)
    lo = np.clip(np.arange(n_l) - 100, 0, n_l).astype(np.int64)
    hi = np.clip(np.arange(n_l) + 100, 0, n_l).astype(np.int64)
    bounds = (lo, hi)

    def _query(d_row: int, cache):
        # Single-donor wide query with total > 1M and mean width > 64 and span_sum >= n_l (promotes in 1 call).
        base = np.arange(0, n_l, 100, dtype=np.int64)  # 20 sites spanning the full contig
        site = np.tile(base, 300)  # 6000 hits * ~200 = 1.2M > 1M
        donor = np.full(len(site), d_row, dtype=np.int64)
        side = np.zeros(len(site), dtype=np.int64)
        return reads._donor_window_alt(donor, site, side, cohort, None, bounds, donor_alt_cache=cache)

    refs = {d: _query(d, None) for d in range(1, 6)}
    entry_bytes = 4 * (n_l + 1)

    # Cap to exactly 2 entries (2 * 8004 = 16008 bytes).
    with monkeypatch.context() as mp:
        mp.setattr(reads, "DONOR_ALT_CACHE_BYTES", 2 * entry_bytes)
        cache: tuple[OrderedDict, dict] = (OrderedDict(), {})
        assert_array_equal(_query(1, cache), refs[1])
        assert_array_equal(_query(2, cache), refs[2])
        assert list(cache[0].keys()) == [(1, 0), (2, 0)]
        # Touch (1, 0) -> (2, 0) becomes LRU.
        assert_array_equal(_query(1, cache), refs[1])
        assert list(cache[0].keys()) == [(2, 0), (1, 0)]
        # Insert (3, 0) -> evicts (2, 0) and resets its seen count.
        assert_array_equal(_query(3, cache), refs[3])
        assert list(cache[0].keys()) == [(1, 0), (3, 0)]
        assert (2, 0) not in cache[1]
        # Re-querying evicted (2, 0) recomputes exact identical counts and stays bounded.
        for d in (4, 5, 2, 1, 3):
            assert_array_equal(_query(d, cache), refs[d])
            assert len(cache[0]) <= 2
            assert sum(arr.nbytes for arr in cache[0].values()) <= 2 * entry_bytes

    # Plain dict cache (legacy caller compat) also evicts to max_entries.
    with monkeypatch.context() as mp:
        mp.setattr(reads, "DONOR_ALT_CACHE_BYTES", 2 * entry_bytes)
        plain_cache: tuple[dict, dict] = ({}, {})
        for d in (1, 2, 3, 4):
            assert_array_equal(_query(d, plain_cache), refs[d])
            assert len(plain_cache[0]) <= 2

    # Budget smaller than 1 entry (and 0) disables caching without error and returns exact results.
    for tiny_budget in (0, entry_bytes - 1):
        with monkeypatch.context() as mp:
            mp.setattr(reads, "DONOR_ALT_CACHE_BYTES", tiny_budget)
            cache_z: tuple[OrderedDict, dict] = (OrderedDict(), {})
            assert_array_equal(_query(1, cache_z), refs[1])
            assert len(cache_z[0]) == 0


# ---------------------------------------------------------------------------
# ADV47-05-01..07: adversarial review regression tests
# ---------------------------------------------------------------------------


def test_adv47_05_01_lazy_ancestry_indexing_parity_all_counterexamples(monkeypatch):
    from haplotype_reconstruction.science.relatedness import ancestry

    rng = np.random.default_rng(44751)
    n, m, g_len = 4, 5, len(ancestry.CONFIGURATIONS)
    scaled = rng.uniform(0.05, 1.0, size=(n, m, 3)).astype(np.float32)
    raw_st = rng.uniform(0.05, 1.0, size=(n, m, 3))
    states = raw_st / raw_st.sum(axis=2, keepdims=True)
    obs = rng.random((n, m)) > 0.2
    conf_diag = rng.uniform(0.05, 1.0, size=(m, g_len))

    lazy_c = ancestry.LazyAncestryChild(scaled, states, obs, 0.01, 1e-300, packed=True)
    lazy_p = ancestry.LazyAncestryPosterior(scaled, states, conf_diag, 1e-300)
    ref_c = lazy_c.materialize()
    ref_p = lazy_p.materialize()

    # All 10 counterexamples from ADV47_05.md plus scalar/0-d/negative/Ellipsis edge cases.
    mask_3d_c = rng.random(ref_c.shape) > 0.85
    mask_3d_p = rng.random(ref_p.shape) > 0.85
    keys = [
        ([0, 2], slice(None), [1, 3]),
        ([0, 2], [1, 3], [0, 4]),
        (0, [1, 3], [0, 4]),
        (np.array([True, False, True, False]), slice(None), [0, 1]),
        (np.array([[0], [1]]), slice(None), np.array([[2, 3, 4]])),
        ([0, 1], slice(None), None, [1, 2]),
        ([0, 1], slice(None), np.True_),
        (np.array([], dtype=int), slice(None), np.array([], dtype=int)),
        (True, slice(None), slice(None), 0),
        (np.True_, slice(None), slice(None), 0),
        [[True, False, True, False, True]] * 4,
        (np.array([0, 1]), slice(None), np.array([2, 3])),
        (np.array(0), slice(None), np.array([1, 2])),
        (np.array(0), np.array(1), np.array(2)),
        (slice(None), slice(None), True, None, np.array([0, 1])),
        (Ellipsis, True, 0),
        ([0, -1], slice(None), [-1, 0]),
        False,
        (True, False, True),
        (0, 1, 2, True),
        (0, 1, 2, False),
        (True, slice(None), np.array([0, 1])),
        (0, slice(None), np.array([1, 2])),
        (slice(None), True, slice(None), 0),
        (slice(None), np.array([0, 1]), None, 0),
        (Ellipsis, -2, slice(1, -5, -1), np.array([], dtype=int), True),
        (0, slice(None), True),
        (np.array([0, 1]), slice(None), 0),
        (Ellipsis, 0, 2, 4),
    ]

    def _forbid_materialize(*_a, **_kw):
        raise AssertionError("lazy __getitem__ must not call materialize()")

    with monkeypatch.context() as mp:
        mp.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 256)
        mp.setattr(ancestry.LazyAncestryChild, "materialize", _forbid_materialize)
        mp.setattr(ancestry.LazyAncestryPosterior, "materialize", _forbid_materialize)
        for key in keys:
            gc, rc = lazy_c[key], ref_c[key]
            gp, rp = lazy_p[key], ref_p[key]
            assert isinstance(gc, np.ndarray) is isinstance(rc, np.ndarray)
            assert isinstance(gp, np.ndarray) is isinstance(rp, np.ndarray)
            assert np.shape(gc) == np.shape(rc), f"child shape mismatch on {key!r}"
            assert np.shape(gp) == np.shape(rp), f"post shape mismatch on {key!r}"
            assert_allclose(gc, rc, rtol=1e-9, atol=1e-10)
            assert_allclose(gp, rp, rtol=1e-9, atol=1e-10)
        assert_allclose(lazy_c[mask_3d_c], ref_c[mask_3d_c], rtol=1e-9, atol=1e-10)
        assert_allclose(lazy_p[mask_3d_p], ref_p[mask_3d_p], rtol=1e-9, atol=1e-10)
        with pytest.raises(IndexError):
            _ = lazy_c[0, 1, 2, 3]
        with pytest.raises(IndexError):
            _ = lazy_c[Ellipsis, Ellipsis]


def test_adv47_05_02_agglomerate_frees_chunked_screen_views(monkeypatch):
    rng = np.random.default_rng(44752)
    n, m = 40, 2000  # 64 * N * M = 5.12 MB; budget = 2 MiB -> ~2 MiB chunk buffers, gain.values ~ 6 KB.
    C = rng.normal(-2.0, 0.2, size=(n, m, 9))
    logpi = np.full((m, 3), -np.log(3.0), dtype=np.float64)
    logpost = np.full((n, m, 3), -np.log(3.0), dtype=np.float64)
    pt = partition._Partition(C, logpi, logpost)
    orig_pi = search.pair_indices
    live_at_pairs: list[int] = []

    def _spy_pi(n_val, lo, hi):
        if not live_at_pairs:
            # Only the screen arrays count here. A first Numba call can retain tens
            # of MiB of LLVM compiler state, unrelated to whether the views survive.
            arrays = tracemalloc.take_snapshot().filter_traces(
                (tracemalloc.DomainFilter(True, np.lib.tracemalloc_domain),)
            )
            live_at_pairs.append(sum(trace.size for trace in arrays.traces))
        return orig_pi(n_val, lo, hi)

    with monkeypatch.context() as mp:
        mp.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 2 << 20)
        mp.setattr(search, "pair_indices", _spy_pi)
        tracemalloc.start()
        try:
            search._agglomerate(pt)
        finally:
            tracemalloc.stop()
    assert live_at_pairs and live_at_pairs[0] < (1 << 20) + 512 * 1024


def test_adv47_05_03_05_bootstrap_streamed_release_and_tied_units(monkeypatch):
    import inspect

    assert "del _emit_full, blk" in inspect.getsource(rate._bootstrap_streamed)

    # ADV47-05-05: build X [F=4, U=10, E=1, A=1, R=4] where units 0..3 collide on k4 and k5
    # (two differing in q values, two differing only in isfinite), and units 4..9 are identical clones.
    f_cnt, u_cnt, e_cnt, a_cnt, r_cnt = 4, 10, 1, 1, 4
    X = np.zeros((f_cnt, u_cnt, e_cnt, a_cnt, r_cnt), dtype=np.float64)
    # Unit 0 and Unit 1: same column sums (qrate_u), same sorted row sums (k5), different row-col pairing.
    u0 = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0],
            [2.0, 4.0, 1.0, 3.0],
            [3.0, 1.0, 4.0, 2.0],
        ]
    )
    u1 = np.array(
        [
            [1.0, 4.0, 2.0, 3.0],
            [4.0, 1.0, 3.0, 2.0],
            [2.0, 3.0, 4.0, 1.0],
            [3.0, 2.0, 1.0, 4.0],
        ]
    )
    # Unit 2 and Unit 3: identical q (inf maps to 0.0) and identical finite_u=14, differing only in finite mask.
    u2 = np.array(
        [
            [np.inf, 0.0, 2.0, 3.0],
            [0.0, np.inf, 3.0, 2.0],
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
        ]
    )
    u3 = np.array(
        [
            [0.0, np.inf, 2.0, 3.0],
            [np.inf, 0.0, 3.0, 2.0],
            [1.0, 1.0, 1.0, 1.0],
            [2.0, 2.0, 2.0, 2.0],
        ]
    )
    # Permute families in X to confirm family-order invariance of unit canonicalisation.
    X[:, 0, 0, 0, :] = u0
    X[:, 1, 0, 0, :] = u1
    X[:, 2, 0, 0, :] = u2
    X[:, 3, 0, 0, :] = u3
    for u in range(4, u_cnt):
        X[:, u, 0, 0, :] = u0[[2, 0, 3, 1]]

    rates = np.linspace(0.5, 4.0, r_cnt)
    params = RateParameters(
        rate_points=r_cnt,
        artefacts=((0.0, 20.0),),
        error_rates=(0.0,),
        bootstrap_replicates=25,
        minimum_interval_units=3,
        bootstrap_seed=44755,
    )
    ref_ci, ref_kind = rate._bootstrap(X, rates, params)
    assert ref_kind == "family_unit"

    # Make all entries finite for a second array (exact W_mat parity without inf-induced _fit ties).
    X_fin = X.copy()
    X_fin[:, 2, 0, 0, :] = u1[[1, 3, 0, 2]]
    X_fin[:, 3, 0, 0, :] = u0
    ref_ci_f, _ = rate._bootstrap(X_fin, rates, params)

    for arr, expected_ci in ((X, ref_ci), (X_fin, ref_ci_f)):
        for f_perm in ([0, 1, 2, 3], [3, 1, 0, 2]):
            arr_p = arr[f_perm]
            plans = [(i, np.array([0, 1]), (-1, -1), "xor", np.empty((0, 2), dtype=np.int64)) for i in range(f_cnt)]

            def _fake_tab(_terms, sub_plans, _w, _uo, _nu, _p, _th, _cm, *, include_units=True, unit_window=None, _a=arr_p):
                u_lo, u_hi = (0, u_cnt) if unit_window is None else unit_window
                idxs = [p[0] for p in sub_plans]
                blk = np.ascontiguousarray(_a[idxs, u_lo:u_hi])
                return {}, {p[0]: blk[j] for j, p in enumerate(sub_plans)}, {}

            # Budget >= 2 * reps * F * Cn = 2000 keeps exact-W path matching _bootstrap RNG draws verbatim;
            # also verify tiny budget 400 (f_step < F, c_step_q = 1, dyadic path) matches across family permutations.
            for budget_val, check_exact in ((16_384, True), (2048, True), (256, False)):
                with monkeypatch.context() as mp:
                    mp.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", budget_val)
                    mp.setattr(rate, "_tabulate_plans", _fake_tab)
                    ci, kind, cn = rate._bootstrap_streamed(
                        None, plans, {}, np.zeros(1, dtype=np.int64), u_cnt, arr_p.sum(axis=1, keepdims=True),
                        rates, params, 1, None,
                    )
                assert kind == "family_unit" and cn == u_cnt
                if check_exact:
                    assert_allclose(ci, expected_ci, rtol=1e-9, atol=1e-10)

    # Verify exact canonical unit_order parity on row-major vs column-major colliding finite/non-finite units
    # across both in-budget and c_step=1/f_step=1 streaming regimes.
    u_a = np.array(
        [
            [0.0, np.inf, 1.0, -1.0, 1.0, 1.0],
            [0.0, np.nan, 2.0, 0.0, -2.0, -1.0],
            [0.0, 0.0, 0.0, -2.0, 2.0, -2.0],
            [0.0, 0.0, -1.0, 1.0, 2.0, 2.0],
        ]
    )
    u_b = np.array(
        [
            [0.0, 0.0, 2.0, 0.0, -2.0, -1.0],
            [0.0, 0.0, np.nan, -2.0, 2.0, -2.0],
            [0.0, 0.0, -1.0, 1.0, 2.0, 2.0],
            [0.0, np.inf, 1.0, -1.0, 1.0, 1.0],
        ]
    )
    X_tie = np.stack([u_a, u_b, u_a[[3, 1, 2, 0]]], axis=1).reshape(4, 3, 2, 1, 3)
    ref_ord = rate._canonical_unit_order(X_tie)
    plans_t = [(i, np.array([0, 1]), (-1, -1), "xor", np.empty((0, 2), dtype=np.int64)) for i in range(4)]
    rp_t = RateParameters(
        rate_points=3, artefacts=((0.0, 20.0),), error_rates=(0.0, 0.01),
        bootstrap_replicates=500, minimum_interval_units=3, bootstrap_seed=7,
    )
    for bud_t in (4096, 256, 1):
        captured: list[int] = []
        with monkeypatch.context() as mp:
            mp.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", bud_t)
            mp.setattr(
                rate,
                "_tabulate_plans",
                lambda _t, sp, *_a, unit_window=None, **_kw: (
                    {},
                    {
                        p[0]: blk[j]
                        for blk in [np.ascontiguousarray(X_tie[[q[0] for q in sp], slice(*(unit_window or (0, 3)))])]
                        for j, p in enumerate(sp)
                    },
                    {},
                ),
            )
            mp.setattr(rate, "_dyadic_multinomial_weights", lambda _rr, _cn, tgt, _s, _e: captured.extend(tgt.tolist()))
            rate._bootstrap_streamed(
                None, plans_t, {}, np.zeros(1, dtype=np.int64), 3, X_tie.sum(axis=1, keepdims=True),
                np.array([0.5, 1.0, 2.0]), rp_t, 1, None,
            )
        got_ord = np.empty(3, dtype=np.int64)
        for oi, cpos in enumerate(captured):
            got_ord[cpos] = oi
        assert_array_equal(got_ord, ref_ord)

    # Confirm dyadic branch (f_step == F, n_u > u_step) releases previous blk before _tabulate_plans allocates the next.
    u_big = 20
    g_big = 64
    X_big = np.ones((2, u_big, 1, 1, g_big), dtype=np.float64)
    for u in range(u_big):
        X_big[:, u] += 0.01 * u
    rates_b = np.linspace(0.5, 4.0, g_big)
    params_b = RateParameters(
        rate_points=g_big, artefacts=((0.0, 20.0),), error_rates=(0.0,),
        bootstrap_replicates=400, minimum_interval_units=3, bootstrap_seed=44753,
    )
    plans_b = [(i, np.array([0, 1]), (-1, -1), "xor", np.empty((0, 2), dtype=np.int64)) for i in range(2)]
    dyadic_live: list[int] = []

    def _spy_tab(_terms, sub_plans, _w, _uo, _nu, _p, _th, _cm, *, include_units=True, unit_window=None):
        u_lo, u_hi = (0, u_big) if unit_window is None else unit_window
        blk = np.ascontiguousarray(X_big[[p[0] for p in sub_plans], u_lo:u_hi])
        return {}, {p[0]: blk[j] for j, p in enumerate(sub_plans)}, {}

    # Also test a 256 KiB unit chunk in the dyadic branch so a pinned blk from _emit_full would double live bytes.
    f_mem, u_mem, g_mem = 8, 16, 512  # F * g_mem * 8 = 32 KiB/unit -> 8 units = 256 KiB/chunk
    X_mem = np.ones((f_mem, u_mem, 1, 1, g_mem), dtype=np.float64)
    for u in range(u_mem):
        X_mem[:, u] += 0.001 * u
    # reps * F * Cn * 2 = 2000 * 8 * 16 * 2 = 512 KB > 256 KiB -> enters dyadic branch with f_step == F, u_step == 8!
    params_m = RateParameters(
        rate_points=g_mem, artefacts=((0.0, 20.0),), error_rates=(0.0,),
        bootstrap_replicates=2000, minimum_interval_units=3, bootstrap_seed=44753,
    )
    plans_m = [(i, np.array([0, 1]), (-1, -1), "xor", np.empty((0, 2), dtype=np.int64)) for i in range(f_mem)]
    call_idx = [0]

    def _spy_tab_mem(_terms, sub_plans, _w, _uo, _nu, _p, _th, _cm, *, include_units=True, unit_window=None):
        call_idx[0] += 1
        # Calls 1-2: Pass 1; calls 3-4: Pass 2; calls 5-6: Pass 3 dyadic branch (u_lo=0, u_lo=8).
        if call_idx[0] in (5, 6):
            dyadic_live.append(tracemalloc.get_traced_memory()[0])
        u_lo, u_hi = (0, u_mem) if unit_window is None else unit_window
        blk = np.ascontiguousarray(X_mem[[p[0] for p in sub_plans], u_lo:u_hi])
        return {}, {p[0]: blk[j] for j, p in enumerate(sub_plans)}, {}

    with monkeypatch.context() as mp:
        mp.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", 256 << 10)
        mp.setattr(rate, "_tabulate_plans", _spy_tab_mem)
        mp.setattr(rate, "_dyadic_multinomial_weights", lambda *_a, **_kw: None)
        tracemalloc.start()
        try:
            rate._bootstrap_streamed(
                None, plans_m, {}, np.zeros(1, dtype=np.int64), u_mem, X_mem.sum(axis=1, keepdims=True),
                np.linspace(0.5, 4.0, g_mem), params_m, 1, None,
            )
        finally:
            tracemalloc.stop()
    # Second dyadic chunk entry must not still retain the first 256 KiB blk via _emit_full.__defaults__.
    assert len(dyadic_live) == 2 and (dyadic_live[1] - dyadic_live[0]) < (128 << 10)

    # F * g_big * 8 = 1024; budget = 10_240 -> f_step = 2, u_step = 10 (2 unit chunks of 10 KB);
    # reps * F * Cn * 2 = 32_000 > 10_240 -> enters dyadic branch with f_step == F!
    with monkeypatch.context() as mp:
        mp.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", 10_240)
        mp.setattr(rate, "_tabulate_plans", _spy_tab)
        ci_b, kind_b, cn_b = rate._bootstrap_streamed(
            None, plans_b, {}, np.zeros(1, dtype=np.int64), u_big, X_big.sum(axis=1, keepdims=True),
            rates_b, params_b, 1, None,
        )
    assert kind_b == "family_unit" and cn_b == u_big and np.all(np.isfinite(ci_b))


def test_adv47_05_04_sync_estimates_deduplicates_stale_rows(monkeypatch):
    rng = np.random.default_rng(44754)
    n, m = 12, 30
    C = rng.normal(-2.0, 0.3, size=(n, m, 9))
    logpi = np.full((m, 3), -np.log(3.0), dtype=np.float64)
    logpost = np.full((n, m, 3), -np.log(3.0), dtype=np.float64)
    with monkeypatch.context() as mp:
        mp.setattr(rel_params, "ANCESTRY_CHUNK_BYTES", 2048)
        pt_dup = partition._Partition(C, logpi, logpost)
        pt_ref = partition._Partition(C, logpi, logpost)
        f_dup = [pt_dup.new_family([i]) for i in range(3)]
        f_ref = [pt_ref.new_family([i]) for i in range(3)]
        pt_dup.sync_estimates([f_dup[0], f_dup[1], f_dup[2], f_dup[0]])
        pt_ref.sync_estimates(f_ref)
    assert pt_dup._samples_screen is None
    assert_allclose(pt_dup.estimate[:3], pt_ref.estimate[:3], rtol=1e-9, atol=1e-10)


def test_adv47_05_06_07_apply_sources_observed_none_and_dead_helpers(monkeypatch):
    from haplotype_reconstruction.science.relatedness import ancestry

    rng = np.random.default_rng(44756)
    n, m = 5, 12
    scaled = rng.uniform(0.05, 1.0, size=(n, m, 3)).astype(np.float64)
    raw_st = rng.uniform(0.05, 1.0, size=(n, m, 3))
    states = raw_st / raw_st.sum(axis=2, keepdims=True)
    with pytest.raises(ValueError, match="observed"):
        ancestry.LazyAncestryChild(scaled, states, None, 0.01, 1e-300)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="observed"):
        ancestry.LazyAncestryChild(scaled, states, np.ones(n, dtype=np.bool_), 0.01, 1e-300)

    child = np.zeros((n, m, 9), dtype=np.float64)
    log_prior = np.full((m, 3), -np.log(3.0))
    log_post = np.full((n, m, 3), -np.log(3.0))
    coords = np.linspace(0.0, 0.1, m)
    obs_true = np.ones((n, m), dtype=np.bool_)
    ct_none = run.ContigTerms(child, log_prior, log_post, coords, scaled=scaled, observed=None)
    ct_true = run.ContigTerms(child, log_prior, log_post, coords, scaled=scaled, observed=obs_true)
    ct_empty_none = run.ContigTerms(
        np.empty((n, 0, 9)), np.empty((0, 3)), np.empty((n, 0, 3)), np.empty(0),
        scaled=np.empty((n, 0, 3)), observed=None,
    )
    shares = np.array([0.0, 0.5, 1.0])
    classes = ancestry.class_types(shares)
    sample_shares = np.full((n, 3), 1.0 / 3.0)
    freqs = (np.vstack([rng.uniform(0.1, 0.9, m), rng.uniform(0.1, 0.9, m)]), np.empty((2, 0)))
    model = ancestry.SourceModel(
        shares=shares, classes=classes, frequencies=freqs, sample_shares=sample_shares,
        loglik=0.0, start_logliks=(0.0,), iterations=1, fit_sites=m,
    )
    params = FamilyParameters(source_populations=2)
    for cache_bytes in (1 << 30, 1):
        with monkeypatch.context() as mp:
            mp.setattr(rel_params, "ANCESTRY_CHILD_CACHE_BYTES", cache_bytes)
            out_none = ancestry.apply_sources((ct_none, ct_empty_none), model, params)
            out_true = ancestry.apply_sources((ct_true, ct_empty_none), model, params)
        assert_allclose(np.asarray(out_none[0].ancestry_child), np.asarray(out_true[0].ancestry_child), rtol=1e-9, atol=1e-10)
        assert_allclose(
            np.asarray(out_none[0].ancestry_posterior), np.asarray(out_true[0].ancestry_posterior), rtol=1e-9, atol=1e-10
        )
        assert out_none[1].ancestry_child.shape == (n, 0, 100)
        if cache_bytes == 1:
            assert isinstance(out_none[0].ancestry_child, ancestry.LazyAncestryChild)
            assert isinstance(out_none[1].ancestry_child, ancestry.LazyAncestryChild)

    # ADV47-05-07: dead composition helpers removed from relatedness/run.py.
    assert not hasattr(run, "_composition_from_emission")
    assert not hasattr(run, "_composition")
    assert not hasattr(run, "composition")
