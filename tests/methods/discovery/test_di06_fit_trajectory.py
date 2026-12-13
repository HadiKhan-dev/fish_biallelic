"""DI06 fit trajectory and complete usage-schedule families (docs/methods/discovery.md#di06)."""

import math
from dataclasses import replace

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.science.discovery.fixed_k.fit import (
    _best_cycle_state,
    fit_families,
    fit_starts,
    prepare_workspace,
)
from haplotype_reconstruction.science.discovery.panel import panel_key
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters

# The unexplained copy's mass of these fixtures: small, so that unknown copies stay costly (a fixture value).
MASS = 1e-6

pytestmark = pytest.mark.method_unit("di06")

# Per-sample Viterbi and total NLL versus the independent reference: well above last-bit reassociation drift
# and far below any block NLL quantum (>= 2^-10 nats).
COST = dict(rtol=1e-9, atol=1e-10)


def _norm_gl(log_weights):
    arr = np.asarray(log_weights, dtype=np.float64)
    arr = arr - arr.max(axis=-1, keepdims=True)
    probs = np.exp(arr)
    return probs / probs.sum(axis=-1, keepdims=True)


def _cyclic_evidence(bg_offsets=(0.5, 0.5, 0.5)):
    """4 samples x 3 sites, K=1: three samples whose cells are cyclic shifts of one another over the sites (a strong
    ALT, a weak ALT and a middling REF cell) and one weak-REF background sample with per-site offsets. With equal
    offsets the block is invariant under the cyclic shift of sites and samples, so the rows [1, 1, 0], [0, 1, 1],
    [1, 0, 1] have one NLL, as have [1, 0, 0], [0, 1, 0], [0, 0, 1]. (Before 4.30 the H step's cost cap made the map
    cycle through these six states; without the cap the map is a coordinate descent and reaches a fixed point.)"""
    strong1 = [-10.0, -10.0, 0.0]
    weak1 = [-1.5, -1.5, 0.0]
    mid0 = [0.0, -2.5, -2.5]
    bg = [[0.0, -w, -w] for w in bg_offsets]
    gl = _norm_gl(
        [
            [strong1, weak1, mid0],
            [mid0, strong1, weak1],
            [weak1, mid0, strong1],
            bg,
        ]
    )
    observed = np.ones((4, 3), dtype=bool)
    model = FixedKModelParameters()
    return gl, observed, model


SIX_STATES = ([1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1])


def _state_nll(gl, observed, model, workspace, row):
    """The reference NLL of the one-row panel ``row``."""
    cost = B.ref_assign(
        gl, observed, np.array([row], dtype=np.int64), None, model.snps_per_bin, workspace.switch_cost(1),
        workspace.quanta.sample, workspace.unknown_entry(1),
    )[1]
    return math.fsum(cost.tolist())


def _usage_tie_fixture():
    """3 samples x 2 sites, K=2, penalty=5.0: exact usage tie (3 == 3) at H0 = [[0, 0], [0, 1]].

    Sample 0 is (0, 0) preferring 1 weakly at site 0; sample 1 is (1, 1) preferring 1 weakly at site 0;
    sample 2 is (0, 1) strongly heterozygous at both sites. Whichever founder updates first at site 0 flips to 1,
    forcing the other to remain 0: schedule False reaches [[1, 0], [0, 1]] and schedule True reaches [[0, 0], [1, 1]].
    """
    weak1 = [0.40, 0.05, 0.55]
    strong0 = [0.998, 0.001, 0.001]
    strong1 = [0.001, 0.998, 0.001]
    strong2 = [0.001, 0.001, 0.998]
    gl = np.array(
        [
            [weak1, strong0],
            [weak1, strong2],
            [strong1, strong1],
        ],
        dtype=np.float64,
    )
    observed = np.ones((3, 2), dtype=bool)
    model = FixedKModelParameters()
    h0 = np.array([[0, 0], [0, 1]], dtype=np.int64)
    return gl, observed, model, h0


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("schedule_reverse", [False, True])
def test_fit_starts_matches_reference_trajectory(seed, k, schedule_reverse):
    rng = np.random.default_rng(100 * seed + k)
    likelihoods, observed = B.random_likelihoods(rng, 10, 12, missing=0.15)
    model = FixedKModelParameters(pattern_chunk_sites=4)
    workspace = prepare_workspace(likelihoods, observed, model, bin_reset=B.BIN_RESET)
    starts = [B.distinct_rows(rng, k, 12) for _ in range(4)]

    results = fit_starts(workspace, starts, max_iterations=25, schedule_reverse=schedule_reverse)
    for start, result in zip(starts, results, strict=True):
        ref_rows, ref_assign, ref_cost, ref_slots, ref_nll, _status = B.ref_fit(
            likelihoods, observed, start, model, workspace.quanta, limit=25, schedule_reverse=schedule_reverse
        )
        np.testing.assert_array_equal(result[0], ref_rows)
        np.testing.assert_array_equal(result[1], ref_assign)
        np.testing.assert_array_equal(result[3], ref_slots)
        np.testing.assert_allclose(result[2], ref_cost, **COST)
        np.testing.assert_allclose(result[5], ref_nll, **COST)


def test_zero_max_iterations_is_assignment_only(rng):
    likelihoods, observed = B.random_likelihoods(rng, 8, 10, missing=0.1)
    model = FixedKModelParameters()
    workspace = prepare_workspace(likelihoods, observed, model, bin_reset=B.BIN_RESET)
    start = B.distinct_rows(rng, 2, 10)

    (result,) = fit_starts(workspace, [start], max_iterations=0)
    ref_assign, ref_cost, ref_slots, _, _ = B.ref_assign(
        likelihoods,
        observed,
        start,
        None,
        model.snps_per_bin,
        workspace.switch_cost(len(start)),
        workspace.quanta.sample,
        workspace.unknown_entry(len(start)),
    )
    np.testing.assert_array_equal(result[0], start)
    np.testing.assert_array_equal(result[1], ref_assign)
    np.testing.assert_array_equal(result[3], ref_slots)
    assert result[4] == 0
    np.testing.assert_allclose(result[2], ref_cost, **COST)
    np.testing.assert_allclose(result[5], math.fsum(ref_cost.tolist()), **COST)


# A seed whose start needs five H steps to reach its fixed point (found by trying seeds 0, 1, ...).
TRAJECTORY_SEED, TRAJECTORY_STEPS = 1, 5


def _slow_start():
    """A block and a 3-row start whose trajectory needs TRAJECTORY_STEPS H steps to reach its fixed point (the test
    checks it)."""
    rng = np.random.default_rng(TRAJECTORY_SEED)
    likelihoods, observed = B.random_likelihoods(rng, 12, 16, missing=0.15)
    return likelihoods, observed, FixedKModelParameters(pattern_chunk_sites=4), B.distinct_rows(rng, 3, 16)


def test_trajectory_cap_stops_at_max_iterations_without_certifying():
    gl, observed, model, start = _slow_start()
    workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET)
    *_, status = B.ref_fit(gl, observed, start, model, workspace.quanta, limit=25)
    assert status == "fixed_point"
    for limit in range(1, TRAJECTORY_STEPS):
        (result,) = fit_starts(workspace, [start], max_iterations=limit)
        ref_rows, ref_assign, ref_cost, ref_slots, ref_nll, status = B.ref_fit(
            gl, observed, start, model, workspace.quanta, limit=limit
        )
        assert status == "limit"
        np.testing.assert_array_equal(result[0], ref_rows)
        np.testing.assert_array_equal(result[1], ref_assign)
        np.testing.assert_array_equal(result[3], ref_slots)
        assert result[4] == limit
        np.testing.assert_allclose(result[5], ref_nll, **COST)
        assert not workspace.certifies_fixed_point(result[0])
    (result,) = fit_starts(workspace, [start], max_iterations=25)
    assert workspace.certifies_fixed_point(result[0]) and result[4] < 25


def test_the_uncapped_map_descends_to_a_fixed_point_on_the_former_cycle_fixture():
    for offsets in ((0.5, 0.5, 0.5), (0.4, 0.5, 0.6)):
        gl, observed, model = _cyclic_evidence(offsets)
        workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET)
        for row in SIX_STATES:
            start = np.array([row], dtype=np.int64)
            (result,) = fit_starts(workspace, [start], max_iterations=20)
            ref_rows, _assign, _cost, _slots, ref_nll, status = B.ref_fit(
                gl, observed, start, model, workspace.quanta, limit=20
            )
            assert status == "fixed_point" and result[4] < 20
            np.testing.assert_array_equal(result[0], ref_rows)
            np.testing.assert_allclose(result[5], ref_nll, **COST)
            assert workspace.certifies_fixed_point(result[0])
            # a coordinate descent: the endpoint is no worse than the start
            assert result[5] <= _state_nll(gl, observed, model, workspace, row) + 1e-9


@pytest.mark.parametrize("offsets", [(0.5, 0.5, 0.5), (0.4, 0.5, 0.6)])
@pytest.mark.parametrize("first", range(6))
@pytest.mark.parametrize("reverse", [False, True])
def test_cycle_guard_returns_the_lowest_nll_state_canonically_within_the_quantum(offsets, first, reverse):
    """The guard for a repeated state collects every cycle state within the block's nll quantum of the
    cycle minimum and selects canonically by row bytes, applying ``cycle_policy.reverse`` independently of
    the cycle's visit order."""
    gl, observed, model = _cyclic_evidence(offsets)
    workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET, reverse=reverse)
    order = [SIX_STATES[(first + step) % 6] for step in range(6)]
    keys = [workspace.state_key(np.array([row], dtype=np.int64)) for row in order]
    key, record = _best_cycle_state(workspace, keys)
    nll = [_state_nll(gl, observed, model, workspace, row) for row in order]
    min_nll = min(nll)
    tied_indices = [index for index in range(6) if nll[index] <= min_nll + workspace.quanta.nll]
    pick = max if workspace.cycle_policy.reverse else min
    best = pick(tied_indices, key=lambda idx: np.array([order[idx]], dtype=np.int8).tobytes())
    assert key == keys[best]
    np.testing.assert_allclose(record[3], nll[best], **COST)
    if offsets == (0.5, 0.5, 0.5):
        # Symmetric block: 3 tied lowest states; winner is visit-order-invariant and flips under reverse.
        assert len(tied_indices) == 3
        expected_row = [1, 1, 0] if reverse else [0, 1, 1]
        assert order[best] == expected_row
    else:
        assert len(tied_indices) == 1


def test_usage_tie_row_order_changes_single_schedule_trajectory():
    gl, observed, model, h0 = _usage_tie_fixture()
    workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET, unknown_copy_mass=MASS)

    (forward_a,) = fit_starts(workspace, [h0], max_iterations=10, schedule_reverse=False)
    (forward_b,) = fit_starts(workspace, [h0[::-1]], max_iterations=10, schedule_reverse=False)
    (reverse_a,) = fit_starts(workspace, [h0], max_iterations=10, schedule_reverse=True)

    # Changing row order changes the single-schedule endpoint (distinct even as unordered sets).
    assert B.rows_as_set(forward_a[0]) == B.rows_as_set(np.array([[1, 0], [0, 1]]))
    assert B.rows_as_set(forward_b[0]) == B.rows_as_set(np.array([[0, 0], [1, 1]]))
    assert B.rows_as_set(reverse_a[0]) == B.rows_as_set(forward_b[0])
    assert panel_key(forward_a[0]) != panel_key(forward_b[0])


def test_fit_families_carries_both_usage_schedules_only_when_tied():
    gl, observed, model, h0 = _usage_tie_fixture()
    workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET, unknown_copy_mass=MASS)

    (family,) = fit_families(workspace, [h0], max_iterations=10)
    assert len(family) == 2
    assert workspace.fit_schedule_counts["family_starts"] == 1
    assert workspace.fit_schedule_counts["branched_starts"] == 1
    keys = [panel_key(item[0]) for item in family]
    assert keys == sorted(keys)
    assert {B.rows_as_set(item[0]) for item in family} == {
        B.rows_as_set(np.array([[1, 0], [0, 1]])),
        B.rows_as_set(np.array([[0, 0], [1, 1]])),
    }

    # Reordering input rows to fit_families canonicalises the start and yields the exact same family.
    ws2 = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET, unknown_copy_mass=MASS)
    (family_perm,) = fit_families(ws2, [h0[::-1]], max_iterations=10)
    assert [panel_key(item[0]) for item in family_perm] == keys


def test_fit_families_skips_second_schedule_without_usage_tie():
    # Give founder 0 strictly higher usage (4 vs 2) by adding a second (0, 0) sample.
    gl, observed, model, h0 = _usage_tie_fixture()
    gl_untied = np.concatenate([gl, gl[:1]], axis=0)
    obs_untied = np.ones((4, 2), dtype=bool)
    workspace = prepare_workspace(gl_untied, obs_untied, model, bin_reset=B.BIN_RESET, unknown_copy_mass=MASS)

    (family,) = fit_families(workspace, [h0], max_iterations=10)
    assert len(family) == 1
    assert workspace.fit_schedule_counts["family_starts"] == 1
    assert workspace.fit_schedule_counts["branched_starts"] == 0
    assert B.rows_as_set(family[0][0]) == B.rows_as_set(np.array([[1, 0], [0, 1]]))
