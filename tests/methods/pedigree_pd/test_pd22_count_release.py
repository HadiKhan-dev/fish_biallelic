"""PD22: full-marker count release (score every candidate of unresolved/count-only pedigree targets; exclude only
certifiable scores reaching log(2N/alpha); reject threshold-straddling intervals on certifiable dyads; remove compatible
reverse directions supported by non-withheld outgoing edges; release M0/M1 count only under complete evidence,
sufficient informative units, no graph conflict, <= 1 survivor, concordance with supported & complete parents, and no
guard-withheld edge; keep resampling flags unchanged)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import (
    M0,
    M1,
    M2,
    NO_PARENT,
    UNRESOLVED,
    ConfigurationCalls,
    CountExclusion,
    CountReleaseBasis,
    ExclusionEvidence,
    ParentEligibility,
    PartialEdges,
)
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import count, exclusion

pytestmark = pytest.mark.method_unit("pd22")


# ------------------------------------------------------------------------- exclusion helpers
def test_log_threshold_contig_weights_and_combine():
    assert exclusion.log_threshold(10, 0.01) == pytest.approx(math.log(2000.0), rel=1e-9, abs=1e-10)

    # Weights: w_k = m_k / sum(m); zero-material contig gets -inf.
    lw = exclusion.contig_log_weights([2.0, 0.0, 6.0])
    # Exact log ratios of 2/8 and 6/8; machine-epsilon tolerance.
    np.testing.assert_allclose([lw[0], lw[2]], [math.log(0.25), math.log(0.75)], rtol=1e-9, atol=1e-10)
    assert lw[1] == -np.inf

    with pytest.raises(InputError):
        exclusion.contig_log_weights([-1.0, 2.0])
    with pytest.raises(InputError):
        exclusion.contig_log_weights([0.0, 0.0])

    # Combine two contigs: genome e-value is w0 * exp(e0) + w1 * exp(e1).
    dyads = np.array([[0, 1], [0, 2]], dtype=np.int64)
    ev0 = ExclusionEvidence("chr1", dyads, np.array([2.0, 4.0]), np.array([10, 20], np.int64), 50,
                            log_e_upper=np.array([2.5, 4.0]), log_weight=math.log(0.25))
    ev1 = ExclusionEvidence("chr2", dyads, np.array([3.0, 1.0]), np.array([30, 5], np.int64), 40,
                            log_e_upper=None, log_weight=math.log(0.75))
    lower, upper, obs = exclusion.combine([ev0, ev1])
    exp_lower = np.log(0.25 * np.exp([2.0, 4.0]) + 0.75 * np.exp([3.0, 1.0]))
    exp_upper = np.log(0.25 * np.exp([2.5, 4.0]) + 0.75 * np.exp([3.0, 1.0]))
    # logaddexp vs direct log(sum(w*exp)); tiny floating-point slack.
    np.testing.assert_allclose(lower, exp_lower, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(upper, exp_upper, rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(obs, np.array([40, 25], dtype=np.int64))

    with pytest.raises(InputError, match="finite log weight"):
        exclusion.combine([ExclusionEvidence("chr1", dyads, np.zeros(2), np.ones(2, np.int64), 10, log_weight=-np.inf)])


def test_site_exclusion_ratio_and_range_ratio_closed_form():
    """Verify _mixed_ratio against direct formula and _range_ratio as the minimum over the four rate-interval corners."""
    x = (0.98, 0.015, 0.005)  # strong AA
    y = (0.005, 0.015, 0.98)  # strong BB (opposite homozygotes)
    bx, by = 0.3, 0.4
    ex, ey = 0.02, 0.05

    a = [(1 - ex) * xi + ex * bx for xi in x]
    b = [(1 - ey) * yi + ey * by for yi in y]
    compat = max(a[0] * max(b[0], b[1]), a[1] * max(b[0], b[1], b[2]), a[2] * max(b[1], b[2]))
    expected = 0.5 * (a[0] * b[2] + a[2] * b[0]) / compat
    got = exclusion._mixed_ratio(*x, *y, bx, by, ex, ey)
    # Direct algebraic identity; rounding tolerance only.
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-10)
    assert got > 5.0  # opposite homozygotes give strong exclusion ratio

    # Compatible pair (both AA) has ratio near 0.
    compat_ratio = exclusion._mixed_ratio(*x, *x, bx, bx, ex, ex)
    assert compat_ratio < 0.05

    # Range ratio equals minimum over the 4 corners at d=0.
    lo_x, hi_x, lo_y, hi_y = 0.01, 0.04, 0.02, 0.06
    corners = [exclusion._mixed_ratio(*x, *y, bx, by, rx, ry) for rx in (lo_x, hi_x) for ry in (lo_y, hi_y)]
    np.testing.assert_allclose(
        exclusion._range_ratio(*x, *y, bx, by, lo_x, hi_x, lo_y, hi_y, 0.0),
        min(corners),
        rtol=1e-9,
        atol=1e-10,
    )


# ------------------------------------------------------------------------- target_dyads
def test_target_dyads_selects_only_unresolved_and_count_only_children():
    n = 4
    alt = builders.small_alternatives(n)
    ids = builders.names(n)
    eligibility = ParentEligibility.unrestricted(ids)
    # Child 0: exact M0 (row >= 0, named 0 == state 0) -> NOT a target
    # Child 1: exact M1 (row >= 0, named 1 == state 1) -> NOT a target
    # Child 2: count-only M1 (state 1, row -1 -> named 0 != 1) -> TARGET
    # Child 3: unresolved (state -1) -> TARGET
    calls = ConfigurationCalls(
        state=np.array([M0, M1, M1, UNRESOLVED], dtype=np.int8),
        row=np.array([builders.row_of(alt, 0), builders.row_of(alt, 1, (0,)), -1, -1], dtype=np.int64),
        status=("ok",) * n,
    )
    dyads = count.target_dyads(calls, alt.rows, eligibility)
    expected = [(2, 0), (2, 1), (2, 3), (3, 0), (3, 1), (3, 2)]
    assert [tuple(row) for row in dyads.tolist()] == expected


# ------------------------------------------------------------------------- release_counts
def _basis(
    alt,
    *,
    call_state,
    call_row,
    partial_parents,
    partial_supported,
    complete_state,
    complete_row,
    graph_conflict=None,
    informative=None,
):
    n = alt.n_samples
    ids = builders.names(n)
    calls = ConfigurationCalls(
        np.asarray(call_state, dtype=np.int8),
        np.asarray(call_row, dtype=np.int64),
        ("pre_status",) * n,
        state_pass=np.zeros(n, dtype=bool),
        identity_pass=np.zeros(n, dtype=bool),
        orientation_withheld=np.zeros(n, dtype=bool),
        parent_flags=np.zeros((n, 2), dtype=bool),
    )
    partial = PartialEdges(
        np.asarray(partial_parents, dtype=np.int64),
        np.asarray(partial_supported, dtype=bool),
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=np.int64),
        np.full(n, 2, dtype=np.int64),
        calls.state.copy(),
        ("pre_partial",) * n,
        ("unit_resampling",) * n,
    )
    comp = ConfigurationCalls(np.asarray(complete_state, dtype=np.int8), np.asarray(complete_row, dtype=np.int64), ("comp",) * n)
    gc = np.zeros(n, dtype=bool) if graph_conflict is None else np.asarray(graph_conflict, dtype=bool)
    inf = np.full(n, 10.0) if informative is None else np.asarray(informative, dtype=np.float64)
    return CountReleaseBasis(calls, partial, comp, gc, inf, alt.rows, ParentEligibility.unrestricted(ids))


def test_release_counts_m0_m1_reverse_removal_and_withheld_reverse():
    """Verify M0 release via reverse-direction removal (when outgoing edge is NOT withheld), M1 release with 1 survivor
    matching supported & complete parent, preservation of original resampling flags, and blocking when reverse edge is
    withheld."""
    n = 4
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()
    thr = exclusion.log_threshold(n, params.exclusion.alpha)

    # Pedigree structure:
    # - Sample 0 is parent of sample 2 (outgoing supported edge 0 -> 2). Sample 0 is unresolved, complete row is M0.
    #   Candidates of 0: 1 (excluded at exact threshold), 2 (compatible, but 0 -> 2 is supported outgoing -> reverse!),
    #   3 (excluded above threshold). So survivors(0) = {} == supported(0) == complete(0) -> M0 released!
    # - Sample 1 is unresolved, has marginal supported parent 3 (edge 3 -> 1) and complete row M1 (3,).
    #   Candidates of 1: 0 (excluded), 2 (excluded), 3 (compatible, below threshold).
    #   Survivors(1) = {3} == supported(1) == complete(1) -> M1 released!
    r0_m0 = builders.row_of(alt, 0)
    r1_m1 = builders.row_of(alt, 1, (3,))
    r2_m1 = builders.row_of(alt, 2, (0,))
    r3_m0 = builders.row_of(alt, 3)

    partial_parents = np.array([[NO_PARENT, NO_PARENT], [3, NO_PARENT], [0, NO_PARENT], [NO_PARENT, NO_PARENT]])
    partial_supported = np.array([[False, False], [True, False], [True, False], [False, False]])
    basis = _basis(
        alt,
        call_state=[UNRESOLVED, UNRESOLVED, M1, M0],
        call_row=[-1, -1, r2_m1, r3_m0],
        partial_parents=partial_parents,
        partial_supported=partial_supported,
        complete_state=[M0, M1, M1, M0],
        complete_row=[r0_m0, r1_m1, r2_m1, r3_m0],
    )
    dyads = np.array([[0, 1], [0, 2], [0, 3], [1, 0], [1, 2], [1, 3]], dtype=np.int64)
    # Candidate (0, 1) sits at exact inclusive threshold `thr`; (0, 2) and (1, 3) are compatible (0.0).
    log_e = np.array([thr, 0.0, thr + 2.0, thr + 1.0, thr + 1.0, 0.0])
    bounds = CountExclusion(dyads, log_e, np.full(len(dyads), 100, dtype=np.int64))

    res = count.release_counts(basis, bounds, params)
    assert res.released.tolist() == [True, True, False, False]
    assert res.kept[0] == () and res.kept[1] == (3,)
    assert res.calls.state[0] == M0 and res.calls.row[0] == r0_m0
    assert res.calls.state[1] == M1 and res.calls.row[1] == r1_m1
    assert res.calls.status[0] == "fixed_genome_directed_exclusion"
    assert res.calls.status[1] == "fixed_genome_directed_exclusion"
    assert res.partial.release_evidence[0] == "mendelian_exclusion_and_supported_direction"
    assert res.partial.release_evidence[1] == "mendelian_exclusion_and_supported_direction"
    assert res.partial.count_minimum[0] == 0 and res.partial.count_maximum[0] == 0
    assert res.partial.count_minimum[1] == 1 and res.partial.count_maximum[1] == 1
    # Original resampling flags are preserved unchanged.
    assert not np.any(res.calls.state_pass) and not np.any(res.calls.identity_pass)

    # Diagnostic for child 0 records reverse removal of 2 and uses_supported_directions=True.
    diag0 = {r.child: r for r in res.records}[0]
    assert diag0.compatible == (2,) and diag0.reverse == (2,) and diag0.remaining == ()
    assert diag0.uses_supported_directions is True and diag0.released is True

    # If the outgoing edge (0, 2) is WITHHELD by the guard, 2 is NOT removed as reverse -> 0 stays unreleased!
    res_withheld_rev = count.release_counts(basis, bounds, params, withheld=frozenset({(0, 2)}))
    assert bool(res_withheld_rev.released[0]) is False
    assert bool(res_withheld_rev.released[1]) is True
    diag0_w = {r.child: r for r in res_withheld_rev.records}[0]
    assert diag0_w.reverse == () and diag0_w.remaining == (2,)

    # If child 1's own supported edge (3, 1) is WITHHELD by the guard, child 1 is NOT released!
    res_withheld_own = count.release_counts(basis, bounds, params, withheld=frozenset({(3, 1)}))
    assert bool(res_withheld_own.released[0]) is True
    assert bool(res_withheld_own.released[1]) is False


def test_release_counts_rejects_straddling_certifiable_interval_and_respects_certifiable_flag():
    n = 3
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()
    thr = exclusion.log_threshold(n, params.exclusion.alpha)
    basis = _basis(
        alt,
        call_state=[UNRESOLVED, M0, M0],
        call_row=[-1, builders.row_of(alt, 1), builders.row_of(alt, 2)],
        partial_parents=np.full((n, 2), NO_PARENT),
        partial_supported=np.zeros((n, 2), dtype=bool),
        complete_state=[M0, M0, M0],
        complete_row=[builders.row_of(alt, 0), builders.row_of(alt, 1), builders.row_of(alt, 2)],
    )
    dyads = np.array([[0, 1], [0, 2]], dtype=np.int64)
    obs = np.array([50, 50], dtype=np.int64)

    # Straddling interval on a certifiable dyad raises InputError.
    straddle = CountExclusion(dyads, np.array([thr - 0.5, thr + 1.0]), obs,
                              log_e_upper=np.array([thr + 0.5, thr + 1.0]),
                              certifiable=np.array([True, True]))
    with pytest.raises(InputError, match="exact refinement"):
        count.release_counts(basis, straddle, params)

    # Same interval when NOT certifiable does NOT raise, and non-certifiable dyad is NOT excluded -> not released!
    uncert = CountExclusion(dyads, np.array([thr + 5.0, thr + 5.0]), obs,
                            log_e_upper=np.array([thr + 6.0, thr + 6.0]),
                            certifiable=np.array([False, True]))
    res_uncert = count.release_counts(basis, uncert, params)
    assert bool(res_uncert.released[0]) is False
    assert res_uncert.records[0].compatible == (1,)

    # Certified non-straddling interval above threshold releases M0 and sets weakest_log_e=NaN when non-exact.
    non_exact = CountExclusion(dyads, np.array([thr + 1.0, thr + 2.0]), obs,
                               log_e_upper=np.array([thr + 1.5, thr + 2.0]),
                               certifiable=np.array([True, True]))
    res_ne = count.release_counts(basis, non_exact, params)
    assert bool(res_ne.released[0]) is True
    rec = res_ne.records[0]
    assert rec.weakest_exact is False and np.isnan(rec.weakest_log_e)
    assert rec.weakest_lower == thr + 1.0 and rec.weakest_upper == thr + 1.5


@pytest.mark.parametrize("failure_mode", ["incomplete", "units", "conflict", "two_survivors", "complete_mismatch"])
def test_release_counts_blocks_on_each_safety_and_concordance_gate(failure_mode):
    n = 4
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()
    thr = exclusion.log_threshold(n, params.exclusion.alpha)

    graph_conflict = np.array([failure_mode == "conflict", False, False, False])
    informative = np.array([2.0 if failure_mode == "units" else 10.0, 10.0, 10.0, 10.0])
    comp_state = [M1 if failure_mode == "complete_mismatch" else M0, M0, M0, M0]
    comp_row = [
        builders.row_of(alt, 0, (1,)) if failure_mode == "complete_mismatch" else builders.row_of(alt, 0),
        builders.row_of(alt, 1),
        builders.row_of(alt, 2),
        builders.row_of(alt, 3),
    ]
    basis = _basis(
        alt,
        call_state=[UNRESOLVED, M0, M0, M0],
        call_row=[-1, builders.row_of(alt, 1), builders.row_of(alt, 2), builders.row_of(alt, 3)],
        partial_parents=np.full((n, 2), NO_PARENT),
        partial_supported=np.zeros((n, 2), dtype=bool),
        complete_state=comp_state,
        complete_row=comp_row,
        graph_conflict=graph_conflict,
        informative=informative,
    )
    if failure_mode == "incomplete":
        dyads = np.array([[0, 1], [0, 2]], dtype=np.int64)  # missing candidate 3
        log_e = np.array([thr + 2.0, thr + 2.0])
    elif failure_mode == "two_survivors":
        dyads = np.array([[0, 1], [0, 2], [0, 3]], dtype=np.int64)
        log_e = np.array([0.0, 0.0, thr + 2.0])  # 1 and 2 both survive
    else:
        dyads = np.array([[0, 1], [0, 2], [0, 3]], dtype=np.int64)
        log_e = np.array([thr + 2.0, thr + 2.0, thr + 2.0])

    res = count.release_counts(basis, CountExclusion(dyads, log_e, np.full(len(dyads), 50, np.int64)), params)
    assert bool(res.released[0]) is False
    if failure_mode == "incomplete":
        assert res.records[0].complete_evidence is False
