"""v4.53.0 Tier-3A continuity tests for science.recombination.junctions (D10-33, D10-34)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.recombination import junctions as rj
from haplotype_reconstruction.science.recombination.parameters import JunctionParameters

RTOL = 1e-9
ATOL = 1e-10


def _build_two_cluster_problem(gap_shift: int, *, add_bridge: bool = False, extra_unrelated: bool = False):
    """Build two 8-call clusters near [1000, 1500] and [1500 + gap_shift, 2000 + gap_shift],
    plus optional wide bridge call and optional unrelated locus at [9000, 9500]."""
    names = ("p0", "p1", *[f"c{i}" for i in range(16)])
    parents = np.repeat([0, 1], 8).astype(np.int64)
    children = np.arange(2, 18, dtype=np.int64)
    co_rows, rep_rows, co_off = [], [], [0]
    b_lo = 1500 + gap_shift
    b_hi = 2000 + gap_shift
    for edge in range(16):
        local = edge % 8
        if local < 4:
            # Cluster A
            co_rows.append([1100.0, 1400.0, 0.99, 0.99, 0.0])
            rep_rows.append([1000, 1500])
            # Cluster B (same 8 meioses -> strongly paired with A)
            co_rows.append([float(b_lo + 100), float(b_hi - 100), 0.99, 0.99, 0.0])
            rep_rows.append([b_lo, b_hi])
        if add_bridge and edge == 4:
            # Wide stray bridge spanning both clusters
            co_rows.append([1200.0, float(b_hi - 100), 0.99, 0.99, 0.0])
            rep_rows.append([1150, b_hi - 50])
        if extra_unrelated and local < 3:
            # Unrelated third locus far away
            co_rows.append([9100.0, 9400.0, 0.99, 0.99, 0.0])
            rep_rows.append([9000, 9500])
        co_off.append(len(co_rows))
    spans = np.tile([0.0, 20_000_000.0, 0.0], (16, 1))
    sp_off = np.arange(17, dtype=np.int64)
    gmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0)
    cfg = JunctionParameters(minimum_parents=2, flag_log_likelihood_ratio=2.0)
    return (
        names,
        parents,
        children,
        np.asarray(co_rows, dtype=np.float64),
        np.asarray(co_off, dtype=np.int64),
        np.asarray(rep_rows, dtype=np.int64),
        spans,
        sp_off,
        cfg,
        gmap,
    )


@pytest.mark.method_unit("rc06")
def test_d10_33_touching_intervals_and_spatial_multiplicity_floor():
    """D10-33: touching intervals (+1 / 0 / -1 bp) stay distinct and the spatial penalty is a floor."""
    res_sep = rj.detect_junctions("chr1", *_build_two_cluster_problem(+1))
    res_touch = rj.detect_junctions("chr1", *_build_two_cluster_problem(0))
    res_ov1 = rj.detect_junctions("chr1", *_build_two_cluster_problem(-1))
    assert len(res_sep) == 2 and len(res_touch) == 2 and len(res_ov1) == 2
    for a, b in ((res_sep, res_touch), (res_sep, res_ov1)):
        for i in range(2):
            assert a[i].calls == b[i].calls == 8
            assert a[i].odd_meioses == b[i].odd_meioses == 8
            assert a[i].pairing_tests == b[i].pairing_tests
            assert_allclose(a[i].mixing_log_lr, b[i].mixing_log_lr, rtol=RTOL, atol=ATOL)
            assert_allclose(a[i].pairing_log_lr, b[i].pairing_log_lr, rtol=RTOL, atol=ATOL)
            assert_allclose(a[i].junction_log_lr, b[i].junction_log_lr, rtol=RTOL, atol=ATOL)

    # Adding a stray wide bridging interval never fuses the two modes into one locus.
    res_bridge = rj.detect_junctions("chr1", *_build_two_cluster_problem(2000, add_bridge=True))
    assert len(res_bridge) == 2

    # Here the span already covers both family sizes, so only the reported number of possible pairs changes.
    res_extra = rj.detect_junctions("chr1", *_build_two_cluster_problem(2000, extra_unrelated=True))
    res_plain = rj.detect_junctions("chr1", *_build_two_cluster_problem(2000, extra_unrelated=False))
    assert len(res_extra) == 3 and len(res_plain) == 2
    for i in range(2):
        assert res_extra[i].pairing_tests == 3 and res_plain[i].pairing_tests == 1
        assert_allclose(res_extra[i].junction_log_lr, res_plain[i].junction_log_lr, rtol=RTOL, atol=ATOL)

    # Exact chromosome-mirror symmetry on touching intervals.
    names, parents, children, co, co_off, rep, spans, sp_off, cfg, gmap = _build_two_cluster_problem(-1)
    c_mir = 20_000_000
    co_m = co.copy()
    co_m[:, 0] = c_mir - co[:, 1]
    co_m[:, 1] = c_mir - co[:, 0]
    rep_m = np.column_stack((c_mir - rep[:, 1], c_mir - rep[:, 0]))
    fwd = rj.detect_junctions("chr1", names, parents, children, co, co_off, rep, spans, sp_off, cfg, gmap, reverse=False)
    mir = rj.detect_junctions("chr1", names, parents, children, co_m, co_off, rep_m, spans, sp_off, cfg, gmap, reverse=True)
    assert len(fwd) == len(mir) == 2
    for i in range(2):
        assert fwd[i].left_bp == c_mir - mir[1 - i].right_bp
        assert fwd[i].right_bp == c_mir - mir[1 - i].left_bp
        assert fwd[i].pairing_tests == mir[1 - i].pairing_tests
        assert_allclose(fwd[i].junction_log_lr, mir[1 - i].junction_log_lr, rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("rc06")
def test_d10_34_exact_branch_and_bound_matches_dense_and_no_512_cliff():
    """D10-34: deduplicated exact branch-and-bound pairing matches dense O(M^2) bit-for-bit across
    mixed distinct/duplicate patterns with missingness and concordant parents, and handles >512 loci cleanly."""
    rng = np.random.default_rng(45334)
    n_parents = 3
    p_sizes = np.array([8, 10, 6], dtype=np.int64)
    n_edges = int(p_sizes.sum())
    parents = np.repeat(np.arange(n_parents, dtype=np.int64), p_sizes)
    p_off = np.r_[0, np.cumsum(p_sizes)].astype(np.int64)
    p_edges = np.arange(n_edges, dtype=np.int64)

    # 1. Exact agreement with dense _pairing_log_lr on 80 heterogeneous loci (duplicates, flips, missingness, concordant parents).
    m = 80
    dec = rng.random((m, n_edges)) > 0.15
    odd = rng.integers(0, 2, size=(m, n_edges), dtype=np.uint8)
    # Plant exact flipped duplicates and concordant-parent edge cases.
    dec[10] = dec[0]
    odd[10] = 1 - odd[0]
    dec[11] = dec[0]
    odd[11] = odd[0]
    # Parent 1 all-concordant at locus 20, missing at locus 21 -> tests concordant-parent drop UB soundness!
    dec[20] = True
    odd[20, :8] = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.uint8)
    odd[20, 8:18] = 0
    odd[20, 18:] = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
    dec[21] = dec[20].copy()
    dec[21, 8:18] = False
    odd[21] = odd[20].copy()

    loci = [dict(decidable=dec[i], odd=odd[i]) for i in range(m)]
    mixed = np.zeros(m, dtype=np.int64)
    for i in range(m):
        for p in range(n_parents):
            s0, s1 = int(p_off[p]), int(p_off[p + 1])
            d = dec[i, s0:s1]
            k = int((odd[i, s0:s1] & d).sum())
            n = int(d.sum())
            if 0 < k < n:
                mixed[i] += 1
    dense = rj._pairing_log_lr(loci, parents, parent_offsets=p_off, parent_edges=p_edges, positive_only=True)
    for rev in (False, True):
        bj, bs = rj._best_pairing_scores(dec, loci, p_off, p_edges, mixed, reverse=rev)
        for i in range(m):
            row = dense[i].copy()
            row[i] = -np.inf
            best_val = float(row.max())
            if best_val > 0.0:
                ties = np.flatnonzero(row == best_val)
                exp_j = int(ties[-1] if rev else ties[0])
                assert int(bj[i]) == exp_j
                assert_allclose(float(bs[i]), best_val, rtol=RTOL, atol=ATOL)
            else:
                assert int(bj[i]) == -1 and float(bs[i]) == 0.0

    # 2. >512 distinct active loci (600 distinct + paired patterns): zero omitted loci, exact recovery of planted pair.
    m_big = 600
    dec_b = np.ones((m_big, n_edges), dtype=bool)
    odd_b = rng.integers(0, 2, size=(m_big, n_edges), dtype=np.uint8)
    # Plant a unique strong pair at loci (598, 599) — past the former 512 cutoff!
    odd_b[598] = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0], dtype=np.uint8)
    odd_b[599] = 1 - odd_b[598]
    loci_b = [dict(decidable=dec_b[i], odd=odd_b[i]) for i in range(m_big)]
    mixed_b = np.ones(m_big, dtype=np.int64)
    status_b = np.full(m_big, "inactive", dtype="U8")
    bj_b, bs_b = rj._best_pairing_scores(
        dec_b, loci_b, p_off, p_edges, mixed_b, reverse=False, mixing_scores=np.zeros(m_big), search_status=status_b
    )
    assert np.all(status_b == "full")
    assert int(bj_b[598]) == 599 and int(bj_b[599]) == 598
    assert float(bs_b[598]) > 5.0

@pytest.mark.method_unit("rc06")
def test_concordant_parent_contributes_to_pair_pruning_bound():
    parents = np.repeat([0, 1], [2, 20])
    offsets = np.array([0, 2, 22])
    edges = np.arange(22)
    odd = np.zeros(22, np.uint8)
    odd[0] = 1
    # The weak first locus comes first on the obsolete bound. Both other
    # loci see nearly all of the concordant second parent's children.
    dec = edges[None, :] < np.array([5, 22, 21])[:, None]
    loci = [dict(odd=odd, decidable=d) for d in dec]
    dense = rj._pairing_log_lr(loci, parents, parent_offsets=offsets, parent_edges=edges, positive_only=True)
    assert dense[1, 2] > dense[0, 1] + 1.
    for reverse in (False, True):
        partner, score = rj._best_pairing_scores(dec, loci, offsets, edges, [1, 1, 1], reverse=reverse)
        assert_array_equal(partner, [2 if reverse else 1, 2, 1])
        assert_allclose(score, dense.max(axis=1), rtol=RTOL, atol=ATOL)


@pytest.mark.method_unit("rc06")
def test_merged_peak_cannot_send_calls_across_a_disjoint_gap():
    reported = np.array([[0, 20], [0, 20], [14, 34], [35, 37]])
    for reverse in (False, True):
        spans = 37 - reported[:, ::-1] if reverse else reported
        groups = rj._cluster_reported_intervals(spans, np.arange(4), reverse=reverse)
        assert sorted(sorted(edge for edge, _ in members) for _, _, members in groups) == [[0, 1, 2], [3]]


@pytest.mark.method_unit("rc06")
def test_bridge_cannot_join_tall_piles_and_narrow_call_follows_uphill_mode():
    for calls, expected in (
        ([[1000, 1100]] * 10 + [[1200, 1300]] * 10 + [[1000, 1300]], [10, 11]),
        ([[94, 98]] * 2 + [[100, 104]] + [[99, 119]] * 6, [2, 7]),
    ):
        intervals = np.array(calls, dtype=np.int64)
        ids = np.arange(len(calls))
        groups = rj._cluster_reported_intervals(intervals, ids)
        mirror = rj._cluster_reported_intervals(10_000 - intervals[:, ::-1], ids, reverse=True)
        assert sorted(len(g[2]) for g in groups) == expected
        assert sorted(sorted(g[2]) for g in mirror) == sorted(sorted(g[2]) for g in groups)


@pytest.mark.method_unit("rc06")
def test_unassigned_wide_switch_cannot_supply_a_negative_at_another_peak():
    # A call assigned to an inadmissible one-parent peak is still a
    # possible switch inside the narrow peak. Only five edges are known.
    names = tuple("abcdefgh")
    parents = np.array([0, 0, 0, 1, 1, 1])
    children = np.arange(2, 8)
    offsets = np.arange(7)
    reported = np.array([[1, 101]] + [[81, 83]] * 5)
    cross = np.column_stack((reported, np.ones((6, 2)), np.zeros(6)))
    spans = np.tile([0., 150., 0.], (6, 1))
    rows = rj.detect_junctions(
        "chr1", names, parents, children, cross, offsets, reported, spans, offsets,
        JunctionParameters(minimum_parents=2), ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0),
    )
    assert len(rows) == 1 and rows[0].decidable_meioses == rows[0].odd_meioses == 5
    assert rows[0].mixed_parents == 0


@pytest.mark.method_unit("rc06")
def test_non_dyadic_remote_peak_cannot_move_a_saddle_tie():
    near = np.array([[100, 200], [175, 275]])
    remote = np.array([[10_000_000, 10_000_013], [10_000_002, 10_000_011]])
    full = np.vstack((near, remote))
    expected = rj._cluster_reported_intervals(near, np.arange(2))
    assert len(expected) == 1
    assert rj._cluster_reported_intervals(full, np.arange(4))[:1] == expected
