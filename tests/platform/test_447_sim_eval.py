"""Regression tests for release 4.47 simulation/ correctness, O(L), and linear-RAM fixes."""

from __future__ import annotations

import hashlib
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.simulation import genealogy, injection, reads, sites, source
from haplotype_reconstruction.simulation.artefacts import ArtefactModel, apply_artefacts
from haplotype_reconstruction.simulation.design import (
    PopulationSpec,
    ReadModel,
    SimulationConfig,
    SiteSpec,
    SourceSpec,
    StockSpec,
)
from haplotype_reconstruction.simulation.haplotypes import Extent, Mosaic, source_at
from haplotype_reconstruction.simulation.structure import DELETION, INVERSION, ContigStructure, filter_crossovers


def _digest(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        contig = np.ascontiguousarray(arr)
        h.update(str(contig.shape).encode() + str(contig.dtype).encode())
        h.update(contig.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# ACT-03 (AUDIT-11 B3): genealogy._traverse_kernel ceiling when record=False
# ---------------------------------------------------------------------------


def _make_traverse_args(length: float, root_time: float = 1.0, n_seg: int = 4, seed: int = 11):
    pp = np.array([-1], dtype=np.int64)
    ps = np.array([np.inf], dtype=np.float64)
    pz = np.array([1.0], dtype=np.float64)
    parent = np.array([2, 2, -1], dtype=np.int64)
    left = np.array([-1, -1, 0], dtype=np.int64)
    right = np.array([-1, -1, 1], dtype=np.int64)
    time_arr = np.array([0.0, 0.0, root_time], dtype=np.float64)
    npop = np.zeros(3, dtype=np.int64)
    seg_x = np.linspace(0.0, length, n_seg + 1, dtype=np.float64)
    carried = np.ones((n_seg, 2), dtype=np.bool_)
    empty = np.empty(0, dtype=np.float64)
    rng = np.random.default_rng(seed)
    return (
        2, length, pp, ps, pz, rng, seg_x, carried, empty, empty, empty, empty,
        parent, left, right, time_arr, npop,
    )


def test_act03_genealogy_ceiling_enforced_when_record_false(monkeypatch):
    # Moderate length with many cuts: record=False must abort at ceiling in both Numba and py_func.
    for py in (False, True):
        args = _make_traverse_args(length=100.0, seed=19)
        fn = genealogy._traverse_kernel.py_func if py else genealogy._traverse_kernel
        with pytest.raises(ValueError, match="genealogy interval record reached its stated ceiling"):
            fn(*args[:12], False, 8, 5, *args[12:], -1)

    # Extreme deep-branch length (lam = 2e15 -> nextafter-sized steps) terminates immediately at ceiling=25.
    args_deep = _make_traverse_args(length=1.0, root_time=1e15, seed=23)
    with pytest.raises(ValueError, match="genealogy interval record reached its stated ceiling"):
        genealogy._traverse_kernel(*args_deep[:12], False, 8, 25, *args_deep[12:], -1)

    # Valid run strictly below ceiling: record=False matches record=True cut count and summary.
    ref_args = _make_traverse_args(length=10.0, seed=31)
    ref = genealogy._traverse_kernel(*ref_args[:12], True, 8, 10_000, *ref_args[12:], -1)
    got_args = _make_traverse_args(length=10.0, seed=31)
    got = genealogy._traverse_kernel(*got_args[:12], False, 8, ref[2], *got_args[12:], -1)
    assert got[2] == ref[2] and got[2] > 0
    assert_allclose(got[4], ref[4], rtol=1e-9, atol=1e-10, err_msg="same tree summary within float tolerance")
    assert len(got[0]) == 0

    # One cut tighter than exact cut count raises ValueError when record=False.
    tight_args = _make_traverse_args(length=10.0, seed=31)
    with pytest.raises(ValueError, match="genealogy interval record reached its stated ceiling"):
        genealogy._traverse_kernel(*tight_args[:12], False, 8, ref[2] - 1, *tight_args[12:], -1)

    # Zero-length traversal succeeds even at ceiling=0 when record=False (0 cuts attempted).
    z_args = _make_traverse_args(length=0.0, n_seg=1, seed=7)
    z_res = genealogy._traverse_kernel(*z_args[:12], False, 1, 0, *z_args[12:], -1)
    assert z_res[2] == 0

    # Public callers (mutations, tree_summaries) surface ceiling breach as InputError via _run.
    monkeypatch.setattr(genealogy, "GENEALOGY_INTERVAL_LIMIT", 3)
    lp = np.array([0, 0], dtype=np.int64)
    pp = np.array([-1], dtype=np.int64)
    ps = np.array([np.inf], dtype=np.float64)
    pz = np.array([1.0], dtype=np.float64)
    seg_x = np.array([0.0, 200.0], dtype=np.float64)
    carried = np.ones((1, 2), dtype=np.bool_)
    with pytest.raises(InputError, match="reached ceiling"):
        genealogy.mutations(lp, pp, ps, pz, 200.0, np.random.default_rng(5), seg_x, carried, np.array([]), np.array([]))
    with pytest.raises(InputError, match="reached ceiling"):
        genealogy.tree_summaries(lp, pp, ps, pz, 200.0, np.random.default_rng(5), seg_x, carried)


# ---------------------------------------------------------------------------
# ACT-53 (AUDIT-11 B1a/b/c, B2): _accumulate_counts & cached cum_weight
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "site_vals,weight_vals,readonly",
    [
        ([], None, False),
        ([], [], False),
        ([0, 0, 1, 2, 1], None, False),  # dense, lo_s == 0
        ([500, 502, 500, 505, 503], [1, 0, 3, 2, 1], False),  # dense, lo_s > 0
        ([10, 13], None, False),  # boundary span_s == 2 * len(site)
        ([10, 14], None, False),  # boundary span_s == 2 * len(site) + 1 (sparse)
        ([3, 9_999, 3, 4_200, 9_999], None, False),  # sparse unweighted
        ([3, 9_999, 3, 4_200, 9_999], [2, 5, 1, 0, 4], False),  # sparse weighted
        ([3, 9_999, 3, 4_200, 9_999], None, True),  # sparse read-only site
        ([3, 9_999, 3, 4_200, 9_999], [2, -1, 1, 7, 4], True),  # sparse read-only site + weights
        ([100, 101, 102], [0, 0, 0], False),  # dense all-zero weights
    ],
)
def test_act53_accumulate_counts_parity(site_vals, weight_vals, readonly):
    n_sites = 10_005
    rng = np.random.default_rng(77)
    base = rng.integers(0, 10, size=n_sites, dtype=np.int64)
    got = base.copy()
    site = np.array(site_vals, dtype=np.int64)
    weights = None if weight_vals is None else np.array(weight_vals, dtype=np.int64)
    if readonly:
        site.flags.writeable = False
        if weights is not None:
            weights.flags.writeable = False

    reads._accumulate_counts(got, site, weights)

    expected = base.copy()
    if len(site_vals):
        if weight_vals is None:
            expected += np.bincount(site_vals, minlength=n_sites)
        else:
            expected += np.bincount(site_vals, weights=weight_vals, minlength=n_sites).astype(np.int64)
    assert_array_equal(got, expected)


def test_act53_accumulate_counts_precision_dispatch_and_overloads(monkeypatch):
    # Strided non-contiguous int32 inputs in sparse and dense regimes.
    dest = np.zeros(5_000, dtype=np.int64)
    site_buf = np.array([10, 999, 4_900, 999, 10, 999], dtype=np.int32)
    w_buf = np.array([3, 99, 7, 99, 2, 99], dtype=np.int32)
    reads._accumulate_counts(dest, site_buf[::2], w_buf[::2])
    assert int(dest[10]) == 5 and int(dest[4_900]) == 7 and int(dest.sum()) == 12

    # float64 precision guard: 2**53 + 1 must remain exact in int64 even on the dense path.
    dest_hi = np.zeros(32, dtype=np.int64)
    big = 1 << 53
    reads._accumulate_counts(dest_hi, np.array([5, 5, 6], dtype=np.int64), np.array([big, 1, 7], dtype=np.int64))
    assert int(dest_hi[5]) == big + 1
    assert int(dest_hi[6]) == 7

    # Sparse dispatch must bypass np.bincount; dense dispatch must use minlength == span_s, not len(dest).
    real_bincount = np.bincount
    seen_minlengths: list[int] = []

    def spy_bincount(x, weights=None, minlength=0):
        seen_minlengths.append(int(minlength))
        return real_bincount(x, weights=weights, minlength=minlength)

    monkeypatch.setattr(reads.np, "bincount", spy_bincount)
    big_dest = np.zeros(100_000, dtype=np.int64)
    reads._accumulate_counts(big_dest, np.array([5, 99_990], dtype=np.int64))
    reads._accumulate_counts(big_dest, np.array([5, 99_990], dtype=np.int64), np.array([2, 3], dtype=np.int64))
    assert seen_minlengths == []
    reads._accumulate_counts(big_dest, np.array([40_000, 40_001, 40_002], dtype=np.int64))
    assert seen_minlengths == [3]

    # Bounds and length checks.
    with pytest.raises(IndexError):
        reads._accumulate_counts(dest_hi, np.array([-1, 0], dtype=np.int64))
    with pytest.raises(IndexError):
        reads._accumulate_counts(dest_hi, np.array([0, 32], dtype=np.int64))
    with pytest.raises(ValueError, match="same length"):
        reads._accumulate_counts(dest_hi, np.array([0, 1], dtype=np.int64), np.array([1], dtype=np.int64))

    # Exercise all read-only / writable combinations and verify zero undeclared or duplicate overloads.
    for ro_s in (False, True):
        s = np.array([0, 4_000], dtype=np.int64)
        s.flags.writeable = not ro_s
        reads._accumulate_counts(dest, s)
        for ro_w in (False, True):
            w = np.array([1, 2], dtype=np.int64)
            w.flags.writeable = not ro_w
            reads._accumulate_counts(dest, s, w)

    for fn in (reads._scatter_add_one_kernel, reads._scatter_add_weights_kernel):
        decl = fn.kernel_declaration
        assert decl.cache is True
        assert len(decl.overloads) == len(set(decl.overloads))
        compiled = set(fn.overloads)
        assert compiled and compiled <= set(decl.overloads), compiled - set(decl.overloads)
        assert (decl.module, decl.function) in {(d.module, d.function) for d in core_kernels.declarations()}


def test_act53_place_reads_caches_cum_weight(monkeypatch):
    rng = np.random.default_rng(91)
    positions = np.arange(1, 2001, dtype=np.int64) * 50
    target = rng.uniform(0.2, 3.0, size=len(positions))
    _, windows = reads._window_candidates(positions, target, lo=-500, span=101_000, f_max=500, rate=1e-3, rng=rng)
    assert "cum_weight" in windows
    expected_cw = np.cumsum(windows["local"] * windows["widths"])
    assert_allclose(windows["cum_weight"], expected_cw, rtol=1e-9, atol=1e-10, err_msg="cached cumulative window weights")

    real_cumsum = np.cumsum
    cumsum_calls = 0

    def spy_cumsum(*args, **kwargs):
        nonlocal cumsum_calls
        cumsum_calls += 1
        return real_cumsum(*args, **kwargs)

    monkeypatch.setattr(reads.np, "cumsum", spy_cumsum)
    for seed in range(5):
        reads._place_reads(np.random.default_rng(seed), 16, -500, 101_000, windows)
    assert cumsum_calls == 0

    # Hand-built windows dict without cum_weight populates it once on first call and matches uncached draws.
    bare = {k: windows[k] for k in ("edges", "widths", "local")}
    ref_starts, ref_env = reads._place_reads(np.random.default_rng(123), 24, -500, 101_000, windows)
    got_starts, got_env = reads._place_reads(np.random.default_rng(123), 24, -500, 101_000, bare)
    assert cumsum_calls == 1
    assert "cum_weight" in bare
    assert_array_equal(got_starts, ref_starts)
    assert_allclose(got_env, ref_env, rtol=1e-9, atol=1e-10, err_msg="placed-read envelopes agree within tolerance")
    got_starts2, _ = reads._place_reads(np.random.default_rng(123), 24, -500, 101_000, bare)
    assert cumsum_calls == 1
    assert_array_equal(got_starts2, ref_starts)


def test_act53_multibatch_samplers_skip_full_contig_bincount_and_place_cumsum(monkeypatch):
    rng = np.random.default_rng(612)
    n_samples, n_sites = 3, 2_000
    pos = np.arange(1, n_sites + 1, dtype=np.int64) * 100
    h0 = rng.integers(0, 2, size=(n_samples, n_sites), dtype=np.int8)
    h1 = rng.integers(0, 2, size=(n_samples, n_sites), dtype=np.int8)
    monkeypatch.setattr(reads, "READ_BATCH_INCIDENCES", 30)
    monkeypatch.setattr(reads, "READ_BATCH_READS", 15)

    real_bincount = np.bincount
    real_cumsum = np.cumsum
    real_place = reads._place_reads
    in_place = False
    place_calls = 0
    place_cumsums = 0
    full_bincounts = 0

    def spy_bincount(x, weights=None, minlength=0):
        nonlocal full_bincounts
        if int(minlength) >= n_sites:
            full_bincounts += 1
        return real_bincount(x, weights=weights, minlength=minlength)

    def spy_cumsum(*args, **kwargs):
        nonlocal place_cumsums
        if in_place:
            place_cumsums += 1
        return real_cumsum(*args, **kwargs)

    def spy_place(*args, **kwargs):
        nonlocal in_place, place_calls
        place_calls += 1
        in_place = True
        try:
            return real_place(*args, **kwargs)
        finally:
            in_place = False

    monkeypatch.setattr(reads.np, "bincount", spy_bincount)
    monkeypatch.setattr(reads.np, "cumsum", spy_cumsum)
    monkeypatch.setattr(reads, "_place_reads", spy_place)

    m_lr = ReadModel(
        long_read_mean_bp=600.0, long_read_length_sigma=0.2,
        site_depth_cv=0.4, chimera_share=0.5, foreign_read_share=0.1,
        exogenous_read_share=0.1, exogenous_window_bp=1000, exogenous_window_fraction=0.5,
    )
    ri_lr = reads.read_inputs(h0, h1, pos, 2.0, m_lr, np.random.default_rng(701))
    assert int(reads.read_rows(ri_lr, 0, n_samples).sum()) > 0
    assert place_calls > n_samples and place_cumsums == 0

    m_pe = ReadModel(
        read_length_bp=100, fragment_mean_bp=250.0, fragment_sd_bp=30.0,
        foreign_read_share=0.15, duplicate_rate=0.2,
        exogenous_read_share=0.1, exogenous_window_bp=1000, exogenous_window_fraction=0.5,
    )
    ri_pe = reads.read_inputs(h0, h1, pos, 2.0, m_pe, np.random.default_rng(702))
    ri_pe = replace(ri_pe, duplicate_rate=reads.duplicate_rates(("a", "b", "c"), m_pe, 702))
    assert int(reads.read_rows(ri_pe, 0, n_samples).sum()) > 0
    assert full_bincounts == 0


# ---------------------------------------------------------------------------
# T2-15 (STAGES-SIM P2-6): ContigStructure sorts _del_starts defensively
# ---------------------------------------------------------------------------


def test_t2_15_contig_structure_sorts_unsorted_deletions():
    kind = np.array([DELETION, INVERSION, DELETION, DELETION], dtype=np.int8)
    start = np.array([1000, 500, 100, 2000], dtype=np.int64)
    end = np.array([1200, 700, 300, 2500], dtype=np.int64)
    target = np.array([1000, 500, 100, 2000], dtype=np.int64)
    carriers = np.array(
        [
            [True, False, True, False],
            [False, False, False, True],
        ],
        dtype=bool,
    )
    unsorted = ContigStructure("c1", kind, start, end, target, carriers, seed=1, paralog_divergence=0.01)
    assert not unsorted._del_starts.flags.writeable
    assert_array_equal(unsorted._del_starts, [100, 1000, 2000])
    assert_array_equal(unsorted._del_ends, [300, 1200, 2500])
    assert_array_equal(unsorted._del_idx, [2, 0, 3])

    order = np.argsort(start)
    ordered = ContigStructure(
        "c1", kind[order], start[order], end[order], target[order], carriers[:, order], seed=1, paralog_divergence=0.01
    )
    events = np.array([50.0, 100.0, 150.0, 300.0, 1050.0, 1200.0, 2250.0, 2500.0])
    states_u = np.array([[True, False, True, False], [False, False, False, False]], dtype=bool)
    states_o = states_u[:, order]
    got = filter_crossovers(events, unsorted, states_u)
    expected = filter_crossovers(events, ordered, states_o)
    # Kept crossovers are exact subset elements of input events (no arithmetic modification).
    assert_array_equal(got, expected)
    assert_array_equal(got, [50.0, 100.0, 300.0, 1200.0, 2250.0, 2500.0])


# ---------------------------------------------------------------------------
# LINEAR-RAM & O(L) cleanups
# ---------------------------------------------------------------------------


def test_linear_ram_injection_parity_and_bounded_peak():
    rng = np.random.default_rng(1447)
    h0 = rng.integers(0, 2, size=(64, 200), dtype=np.int8)
    h1 = rng.integers(0, 2, size=(64, 200), dtype=np.int8)

    dosage_ref = h0.astype(np.int64) + h1.astype(np.int64)
    q0 = (dosage_ref == 0).sum(axis=0) / h0.shape[0]
    q1 = (dosage_ref == 1).sum(axis=0) / h0.shape[0]
    ref_law = np.stack((q0, q0 + q1 / 2.0, q0 + q1, np.ones_like(q0)), axis=1)
    assert_allclose(injection.ordered_law(h0, h1), ref_law, rtol=1e-9, atol=1e-10, err_msg="ordered_law matches int64 ref")

    # Empty sample and site axes.
    empty_s = injection.ordered_law(np.zeros((0, 5), dtype=np.int8), np.zeros((0, 5), dtype=np.int8))
    assert_allclose(empty_s, np.tile([0.0, 0.0, 0.0, 1.0], (5, 1)), rtol=1e-9, atol=1e-10)
    assert injection.ordered_law(np.zeros((3, 0), dtype=np.int8), np.zeros((3, 0), dtype=np.int8)).shape == (0, 4)

    # Narrow int8 values exceeding int8 sum capacity (127 + 127 = 254 != -2) and int64 fallback stay exact.
    hi = np.full((2, 3), 127, dtype=np.int8)
    assert_allclose(injection.ordered_law(hi, hi), np.tile([0.0, 0.0, 0.0, 1.0], (3, 1)), rtol=1e-9, atol=1e-10)
    assert_allclose(
        injection.ordered_law(h0.astype(np.int64), h1.astype(np.int64)),
        ref_law,
        rtol=1e-9,
        atol=1e-10,
    )

    # Multi-slab peak allocation stays far below 3 * int64[N, L] (120 * 100_000 * 24 = 288 MB).
    big0 = rng.integers(0, 2, size=(120, 100_000), dtype=np.int8)
    big1 = rng.integers(0, 2, size=(120, 100_000), dtype=np.int8)
    tracemalloc.start()
    try:
        law_big = injection.ordered_law(big0, big1)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert law_big.shape == (100_000, 4)
    assert peak < 40 * 1024 * 1024, f"unexpected ordered_law peak {peak} bytes"


def test_sites_smc_bp_starts_no_midpoint_overflow_at_2_pow_62(monkeypatch):
    lo = 1 << 62
    hi = lo + 8192
    cut_pull = lo + 1024
    cut_push = lo + 6144
    extent = Extent(float(lo), float(hi))

    class _StubMap:
        def cumulative_morgans(self, x):
            return np.zeros_like(x, dtype=np.float64)

        def inverse_morgans(self, _m):
            # Force segment 1 to overestimate (pull-back binary search) and segment 2 to underestimate (push-forward).
            return np.array([float(hi), float(lo)], dtype=np.float64)

    def fake_rows(_extent, _cmap, positions, _starts, _keys):
        pos = np.asarray(positions, dtype=np.int64)
        assert np.all(pos >= lo), f"midpoint overflowed to {pos.min()}"
        return np.where(pos >= cut_push, 2, np.where(pos >= cut_pull, 1, 0))

    monkeypatch.setattr(sites, "_separating_rows", fake_rows)
    starts = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    bp = sites._smc_bp_starts(extent, _StubMap(), lo, hi, starts, None)
    assert_array_equal(bp, [lo, cut_pull, cut_push])


def test_source_coalescent_avoids_np_unique_for_ids_and_sentinel(monkeypatch):
    rng = np.random.default_rng(314)
    positions = np.sort(rng.choice(np.arange(1, 500, dtype=np.int64), size=40, replace=False))
    # Multi-segment founders with empty gap segments, boundary-aligned sites, unused source IDs, and one single-segment.
    founders = [
        (
            Mosaic([1.0, float(positions[10]), float(positions[10]) + 0.5, 490.0], [2, 5, 1, 7], [0, 0, 0, 0], []),
            Mosaic([1.0], [3], [1], []),
        ),
        (
            Mosaic([1.0, 2.0, 3.0, 4.0, 5.0], [0, 4, 6, 0, 2], [2, 2, 2, 2, 2], []),
            Mosaic([1.0, float(positions[-1])], [3, 6], [3, 3], []),
        ),
    ]
    total = 8
    ref_ids = np.unique(np.concatenate([source_at(h, positions) for pair in founders for h in pair])).astype(np.int32)

    cfg = SimulationConfig(
        contigs=("c1",),
        seed=17,
        cohorts=(4,),
        source=SourceSpec(kind="coalescent", populations=(PopulationSpec("p0", 50.0),)),
        stocks=(StockSpec("st", "p0", founders=4, size=4, generations=1),),
        founders=(("st", 2),),
        length_bp=600,
        sites=SiteSpec(count=40, spurious_fraction=0.0),
    )
    records, order = source.prepare_stocks(cfg, 17, None)
    maps = [ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0)]

    monkeypatch.setattr(source, "draw_site_set", lambda *a, **kw: (positions, np.zeros(len(positions), bool), np.empty(0, np.int64)))
    real_unique = np.unique
    real_mutations = source.mutations
    unique_calls = 0
    counting = False

    def spy_unique(*args, **kwargs):
        nonlocal unique_calls
        if counting:
            unique_calls += 1
        return real_unique(*args, **kwargs)

    def spy_mutations(*args, **kwargs):
        nonlocal counting
        res = real_mutations(*args, **kwargs)
        counting = True
        return res

    monkeypatch.setattr(source.np, "unique", spy_unique)
    monkeypatch.setattr(source, "mutations", spy_mutations)
    panel, _ = source.coalescent_panel(cfg, records, founders, Extent(1.0, 600.0), maps[0], 17, "c1")
    assert counting and unique_calls == 0
    counting = False
    assert_array_equal(panel.source_id, ref_ids)
    assert panel.source_id.dtype == np.int32

    # Tiny position set (len(h.starts) >= n_pos) and empty position set both match source_at.
    tiny_pos = np.array([10, 200], dtype=np.int64)
    monkeypatch.setattr(source, "draw_site_set", lambda *a, **kw: (tiny_pos, np.zeros(2, bool), np.empty(0, np.int64)))
    ref_tiny = real_unique(np.concatenate([source_at(h, tiny_pos) for pair in founders for h in pair])).astype(np.int32)
    unique_calls = 0
    counting = False
    panel_tiny, _ = source.coalescent_panel(cfg, records, founders, Extent(1.0, 600.0), maps[0], 17, "c1")
    assert counting and unique_calls == 0
    counting = False
    assert_array_equal(panel_tiny.source_id, ref_tiny)

    empty_pos = np.empty(0, dtype=np.int64)
    monkeypatch.setattr(source, "draw_site_set", lambda *a, **kw: (empty_pos, np.zeros(0, bool), np.empty(0, np.int64)))
    unique_calls = 0
    counting = False
    panel_empty, _ = source.coalescent_panel(cfg, records, founders, Extent(1.0, 600.0), maps[0], 17, "c1")
    assert counting and unique_calls == 0
    counting = False
    assert len(panel_empty.source_id) == 0 and panel_empty.source_id.dtype == np.int32

    # prepare_contig sentinel construction for end_bp > last, == last, < last (absent/present), and empty panel.
    real_streamed = source.streamed_cross
    captured: list[np.ndarray] = []

    def spy_streamed(*args, **kwargs):
        nonlocal counting
        assert counting and unique_calls == 0
        counting = False
        captured.append(np.asarray(kwargs["positions"], dtype=np.int64))
        return real_streamed(*args, **kwargs)

    monkeypatch.setattr(source, "streamed_cross", spy_streamed)
    for p_arr, end_bp in (
        (np.array([5, 10, 20], dtype=np.int64), 30),
        (np.array([5, 10, 30], dtype=np.int64), 30),
        (np.array([5, 10, 40], dtype=np.int64), 30),
        (np.array([5, 30, 40], dtype=np.int64), 30),
        (np.empty(0, dtype=np.int64), 30),
    ):
        fake_panel = source.SourcePanel(
            positions=p_arr,
            alleles=np.zeros((len(ref_ids), len(p_arr)), dtype=np.int8),
            source_id=ref_ids,
            population=np.zeros(len(ref_ids), dtype=np.int32),
            reference_derived=np.zeros(len(p_arr), dtype=bool),
            total_sources=total,
            spurious=np.zeros(len(p_arr), dtype=bool),
        )
        cfg_s = replace(cfg, length_bp=end_bp, sites=SiteSpec(count=max(1, len(p_arr))))

        def fake_coalescent(*a, fp=fake_panel, **kw):
            nonlocal counting, unique_calls
            unique_calls = 0
            counting = True
            return fp, np.empty(0, np.int64)

        monkeypatch.setattr(source, "coalescent_panel", fake_coalescent)
        captured.clear()
        source.prepare_contig(cfg_s, 17, 0, maps, None, records, order)
        assert_array_equal(captured[0], real_unique(np.r_[p_arr, end_bp]).astype(np.int64))


def test_artefacts_disabled_skips_counts_copy_and_preserves_contract():
    dosage = np.array([[0, 1, 2]], dtype=np.int8)
    counts = np.array([[[4, 0], [2, 3], [0, 5]]], dtype=np.int32)
    positions = np.array([10, 20, 30], dtype=np.int64)
    off = ArtefactModel(enabled=False)

    res = apply_artefacts(dosage, counts, positions, 1, "c1", ("s0",), off, heterozygote_alt_probability=0.5)
    assert res.missed is None and res.systematic_site is None
    assert_array_equal(res.counts, counts)
    assert not res.counts.flags.writeable
    assert counts.flags.writeable
    assert np.shares_memory(res.counts, counts)

    ro_counts = counts.copy()
    ro_counts.flags.writeable = False
    res_ro = apply_artefacts(dosage, ro_counts, positions, 1, "c1", ("s0",), off, heterozygote_alt_probability=0.5)
    assert res_ro.counts is ro_counts

    # Validation still executes when disabled.
    bad_counts = counts.copy()
    bad_counts[0, 0, 0] = -1
    with pytest.raises(InputError, match="nonnegative"):
        apply_artefacts(dosage, bad_counts, positions, 1, "c1", ("s0",), off, heterozygote_alt_probability=0.5)


def test_reads_exogenous_windows_avoids_np_unique_and_matches_reference(monkeypatch):
    rng = np.random.default_rng(88)
    positions = np.sort(rng.choice(np.arange(1, 20_000, dtype=np.int64), size=200, replace=False))
    h0 = rng.integers(0, 2, size=(3, 200), dtype=np.int8)
    h1 = rng.integers(0, 2, size=(3, 200), dtype=np.int8)
    model = ReadModel(exogenous_read_share=0.1, exogenous_window_bp=750, exogenous_window_fraction=0.45)

    real_unique = np.unique
    unique_calls = 0

    def spy_unique(*args, **kwargs):
        nonlocal unique_calls
        unique_calls += 1
        return real_unique(*args, **kwargs)

    monkeypatch.setattr(reads.np, "unique", spy_unique)
    ri = reads.read_inputs(h0, h1, positions, 5.0, model, np.random.default_rng(505))
    assert unique_calls == 0

    # v4.53.0 D02-19: exogenous windows are keyed by physical window index (SplitMix64) avoiding np.unique.
    g = np.random.default_rng(505)
    _ = int(g.integers(0, 2**63))
    exo_seed = int(g.integers(0, 2**63))
    wins, inv = real_unique(positions // model.exogenous_window_bp, return_inverse=True)
    conserved = reads._window_uniform(exo_seed, 11, wins) < model.exogenous_window_fraction
    base = (reads._window_uniform(exo_seed, 12, positions) < model.exogenous_alt_probability).astype(np.int8)
    expected = np.where(conserved[inv], base, -1).astype(np.int8)
    assert_array_equal(ri.exogenous_allele, expected)


# ---------------------------------------------------------------------------
# Fixed simulation stream records, including physical keys for 4.53
# ---------------------------------------------------------------------------


def test_simulator_streams_on_fixed_inputs(monkeypatch):
    expected = {
        "coal": "b75f618074eb3d397a0d86e45764da23509d8f4db34a55024ceb06e1aaee1a9f",
        "coal_end": "d5a33747ea2d6a5f099e871aa0a53eb0e73a5d636a0f10d5fc60f1a591fb2029",
        "inj_clustered": "71d2d598d5091213d15e05a3fd80776b13e9ec73ecb066716d37c815ba3029f2",
        "inj_heterogeneous": "9dbafc1d07eb3822c5c7edd8a112ce0394644eaba7086b923aa327dfec391674",
        "inj_misspecified": "079f7e26873b4d4055dbb41417bd339ce553edb1c0df47282915398812f362e0",
        "inj_stretch": "e9cdf82e93ef4234623b26499fb38e37772680b7669012a710f5bd9f9b17b025",
        "inj_uniform": "cb07f2c5b4f9806b1212b7d277e86aa807fdeee49ecc59b403e8b745397ca73c",
        # Sample-keyed read streams widened to 128-bit hashes (4.51, P1-16) and physical-window-keyed
        # site/region/exogenous factors via SplitMix64 (4.53, D02-19).
        "is": "2628c360e98ae2f033aa78bf4966d7de0ee7f0fa81ffdfaeda4820d6b3f1c0fe",
        # Mixed long-read model with physical-window-keyed factors (4.53, D02-19).
        "lr": "33c4e8182b4063c0449d28cbde02332c4c79ae9682602dcbd58040c30e44cc94",
        "lr0": "ac4efc2582fce05dc6580c070adfcc5aff1b1e764fc4bf4bacc114def4dce665",
        # Paired-end fragment sampling with physical-window-keyed factors & per-window exogenous RNG (4.53, D02-19).
        "pe": "2efd164fc29acd002bbc3463a8ae8e78b37bebb35e30be7f09c40e2829afaf59",
        "pe0": "aaa4b8bdafd383c50e1b960f3baa4862b56bcde342be3bc201b6d2a58532d95a",
    }
    monkeypatch.setattr(reads, "READ_BATCH_INCIDENCES", 50)
    monkeypatch.setattr(reads, "READ_BATCH_READS", 25)

    rng = np.random.default_rng(42447)
    n_samples, n_sites = 6, 400
    pos = np.sort(rng.choice(np.arange(1, 50_000, dtype=np.int64), size=n_sites, replace=False))
    h0 = rng.integers(0, 2, size=(n_samples, n_sites), dtype=np.int8)
    h1 = rng.integers(0, 2, size=(n_samples, n_sites), dtype=np.int8)
    sids = tuple(f"s{i}" for i in range(n_samples))
    got: dict[str, str] = {}

    m_pe = ReadModel(
        read_length_bp=120, fragment_mean_bp=300.0, fragment_sd_bp=60.0,
        error_rate=0.02, reference_bias=0.15, site_depth_cv=0.6, count_dispersion=0.3,
        foreign_read_share=0.1, contamination_share=0.15, contamination_sample_fraction=0.5,
        duplicate_rate=0.2, exogenous_read_share=0.1, exogenous_window_bp=1000,
        exogenous_window_fraction=0.5, exogenous_sample_fraction=0.8,
    )
    ri_pe = reads.read_inputs(h0, h1, pos, 8.0, m_pe, np.random.default_rng(101))
    c_share, c_donor = reads.contamination_levels(sids, m_pe, 101)
    ri_pe = replace(
        ri_pe,
        contamination_share=c_share,
        contamination_donor=c_donor,
        exogenous_share=reads.exogenous_shares(sids, m_pe, 101),
        duplicate_rate=reads.duplicate_rates(sids, m_pe, 101),
    )
    ri_pe = reads.precompute_read_aggregates(ri_pe)
    got["pe"] = _digest(reads.read_rows(ri_pe, 0, n_samples), ri_pe.exogenous_allele)

    m_pe0 = ReadModel(
        read_length_bp=100, fragment_mean_bp=250.0, fragment_sd_bp=40.0,
        error_rate=0.01, foreign_read_share=0.15, duplicate_rate=0.25,
        exogenous_read_share=0.12, exogenous_window_bp=1500,
        exogenous_window_fraction=0.4, exogenous_sample_fraction=1.0,
    )
    ri_pe0 = reads.read_inputs(h0, h1, pos, 5.0, m_pe0, np.random.default_rng(102))
    ri_pe0 = replace(
        ri_pe0,
        exogenous_share=reads.exogenous_shares(sids, m_pe0, 102),
        duplicate_rate=reads.duplicate_rates(sids, m_pe0, 102),
    )
    got["pe0"] = _digest(reads.read_rows(ri_pe0, 0, n_samples), ri_pe0.exogenous_allele)

    m_lr = ReadModel(
        long_read_mean_bp=1500.0, long_read_length_sigma=0.4,
        read_quality_mean=15.0, read_quality_sd=2.0,
        reference_bias=0.1, reference_bias_window_bp=500, reference_pull=0.05,
        site_depth_cv=0.5, count_dispersion=0.2, context_sites=0.1,
        chimera_share=0.15, chimera_min_segment_bp=300, chimera_mismap_share=0.3,
        foreign_read_share=0.1, contamination_share=0.12, contamination_sample_fraction=0.5,
        exogenous_read_share=0.08, exogenous_window_bp=1200,
        exogenous_window_fraction=0.4, exogenous_sample_fraction=0.8,
    )
    ri_lr = reads.read_inputs(h0, h1, pos, 6.0, m_lr, np.random.default_rng(202))
    c_share, c_donor = reads.contamination_levels(sids, m_lr, 202)
    ri_lr = replace(
        ri_lr,
        contamination_share=c_share,
        contamination_donor=c_donor,
        exogenous_share=reads.exogenous_shares(sids, m_lr, 202),
    )
    ri_lr = reads.precompute_read_aggregates(ri_lr)
    got["lr"] = _digest(reads.read_rows(ri_lr, 0, n_samples), ri_lr.exogenous_allele)

    m_lr0 = ReadModel(
        long_read_mean_bp=1500.0, long_read_length_sigma=0.3,
        chimera_share=0.2, chimera_mismap_share=0.5, foreign_read_share=0.08,
    )
    ri_lr0 = reads.read_inputs(h0, h1, pos, 5.0, m_lr0, np.random.default_rng(303))
    got["lr0"] = _digest(reads.read_rows(ri_lr0, 0, n_samples))

    m_is = ReadModel(
        exogenous_read_share=0.1, exogenous_window_bp=800,
        exogenous_window_fraction=0.6, exogenous_sample_fraction=0.7,
    )
    ri_is = reads.read_inputs(h0, h1, pos, 10.0, m_is, np.random.default_rng(404))
    ri_is = replace(ri_is, exogenous_share=reads.exogenous_shares(sids, m_is, 404))
    got["is"] = _digest(reads.read_rows(ri_is, 0, n_samples), ri_is.exogenous_allele)

    for pat in injection.PATTERNS:
        got[f"inj_{pat}"] = _digest(*injection.inject(h0, h1, 0.15, pat, 555, sids))

    cfg = SimulationConfig(
        contigs=("c1",),
        seed=777,
        cohorts=(4, 6),
        source=SourceSpec(kind="coalescent", populations=(PopulationSpec("p0", 100.0),)),
        stocks=(StockSpec("st", "p0", founders=4, size=6, generations=3),),
        founders=(("st", 2),),
        length_bp=200_000,
        sites=SiteSpec(count=150, spurious_fraction=0.1),
        mutation_rate_per_bp=1e-4,
        reads=m_pe,
    )
    maps = [ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0)]
    records, order = source.prepare_stocks(cfg, 777, None)
    task = source.prepare_contig(cfg, 777, 0, maps, None, records, order)
    got["coal"] = _digest(
        task.panel.positions, task.panel.alleles, task.panel.source_id,
        task.panel.population, task.panel.reference_derived, task.panel.spurious,
    )

    cfg2 = replace(cfg, length_bp=100, sites=SiteSpec(count=100, spurious_fraction=0.0))
    records2, order2 = source.prepare_stocks(cfg2, 777, None)
    task2 = source.prepare_contig(cfg2, 777, 0, maps, None, records2, order2)
    got["coal_end"] = _digest(
        task2.panel.positions, task2.panel.alleles, task2.panel.source_id,
        task2.panel.population, task2.panel.reference_derived, task2.panel.spurious,
    )

    assert got == expected
