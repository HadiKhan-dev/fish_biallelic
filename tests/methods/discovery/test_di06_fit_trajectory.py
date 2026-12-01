"""DI06 fit trajectory and complete usage-schedule families (docs/methods/discovery.md#di06)."""

import math
from dataclasses import replace

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.science.discovery.fixed_k.fit import fit_families, fit_starts, prepare_workspace
from haplotype_reconstruction.science.discovery.panel import panel_key
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters

pytestmark = pytest.mark.method_unit("di06")

# Per-sample Viterbi and total NLL versus the independent reference: well above last-bit reassociation drift
# and far below any block NLL quantum (>= 2^-10 nats).
COST = dict(rtol=1e-9, atol=1e-10)


def _norm_gl(log_weights):
    arr = np.asarray(log_weights, dtype=np.float64)
    arr = arr - arr.max(axis=-1, keepdims=True)
    probs = np.exp(arr)
    return probs / probs.sum(axis=-1, keepdims=True)


def _six_cycle_evidence(bg_offsets=(0.5, 0.5, 0.5)):
    """4 samples x 3 sites, K=1, penalty=1.0: exact 6-cycle [1,0,0]->[1,1,0]->[0,1,0]->[0,1,1]->[0,0,1]->[1,0,1]->[1,0,0].

    At penalty=1.0 (cost_ww = -log(max GL) + 2.0), the three cyclic samples have a strong 1 (10 nats, capped +2),
    weak 1 (1.5 nats, uncapped +1.5), and mid 0 (2.5 nats, capped -2), and sample 3 is an always-active weak-0
    background (capped -bg_offsets[l]). Every assignment margin is >= 2 nats and every H-step margin is >= 0.4 nats.
    """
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
    model = FixedKModelParameters(unknown_copy_penalty=1.0, snps_per_bin=10)
    return gl, observed, model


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
    model = FixedKModelParameters(unknown_copy_penalty=5.0, snps_per_bin=10)
    h0 = np.array([[0, 0], [0, 1]], dtype=np.int64)
    return gl, observed, model, h0


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("schedule_reverse", [False, True])
def test_fit_starts_matches_reference_trajectory(seed, k, schedule_reverse):
    rng = np.random.default_rng(100 * seed + k)
    likelihoods, observed = B.random_likelihoods(rng, 10, 12, missing=0.15)
    model = FixedKModelParameters(unknown_copy_penalty=0.5, snps_per_bin=4)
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
        model.unknown_copy_penalty,
        model.snps_per_bin,
        workspace.switch_cost(len(start)),
        workspace.quanta.sample,
    )
    np.testing.assert_array_equal(result[0], start)
    np.testing.assert_array_equal(result[1], ref_assign)
    np.testing.assert_array_equal(result[3], ref_slots)
    assert result[4] == 0
    np.testing.assert_allclose(result[2], ref_cost, **COST)
    np.testing.assert_allclose(result[5], math.fsum(ref_cost.tolist()), **COST)


def test_trajectory_cap_stops_at_max_iterations_without_certifying():
    gl, observed, model = _six_cycle_evidence()
    workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET)
    start = np.array([[1, 0, 0]], dtype=np.int64)

    for limit, expected_row in [(1, [1, 1, 0]), (2, [0, 1, 0]), (3, [0, 1, 1])]:
        (result,) = fit_starts(workspace, [start], max_iterations=limit)
        ref_rows, ref_assign, ref_cost, ref_slots, ref_nll, status = B.ref_fit(
            gl, observed, start, model, workspace.quanta, limit=limit
        )
        assert status == "limit"
        np.testing.assert_array_equal(result[0], np.array([expected_row]))
        np.testing.assert_array_equal(result[0], ref_rows)
        np.testing.assert_array_equal(result[1], ref_assign)
        np.testing.assert_array_equal(result[3], ref_slots)
        assert result[4] == limit
        np.testing.assert_allclose(result[5], ref_nll, **COST)
        assert not workspace.certifies_fixed_point(result[0])


def test_cycle_returns_first_visited_tied_best_state_unconverged():
    gl, observed, model = _six_cycle_evidence(bg_offsets=(0.5, 0.5, 0.5))
    workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET)
    start = np.array([[1, 0, 0]], dtype=np.int64)

    (result,) = fit_starts(workspace, [start], max_iterations=20)
    ref_rows, ref_assign, ref_cost, ref_slots, ref_nll, status = B.ref_fit(
        gl, observed, start, model, workspace.quanta, limit=20
    )
    assert status == "cycle"
    # [1, 1, 0], [0, 1, 1], [1, 0, 1] tie at minimum NLL; [1, 1, 0] is visited first from [1, 0, 0].
    np.testing.assert_array_equal(result[0], np.array([[1, 1, 0]]))
    np.testing.assert_array_equal(result[0], ref_rows)
    np.testing.assert_array_equal(result[1], ref_assign)
    np.testing.assert_array_equal(result[3], ref_slots)
    assert result[4] == 20  # unconverged cycle reports max_iterations
    np.testing.assert_allclose(result[5], ref_nll, **COST)
    assert not workspace.certifies_fixed_point(result[0])


@pytest.mark.parametrize("limit", [8, 9, 15, 20])
def test_cycle_returns_unique_best_state_independent_of_limit_parity(limit):
    # Breaking the 3-way symmetry makes [1, 1, 0] strictly lowest-NLL in the 6-cycle by >= 0.1 nats.
    gl, observed, model = _six_cycle_evidence(bg_offsets=(0.4, 0.5, 0.6))
    workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET)
    for start_row in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
        start = np.array([start_row], dtype=np.int64)
        (result,) = fit_starts(workspace, [start], max_iterations=limit)
        np.testing.assert_array_equal(result[0], np.array([[1, 1, 0]]))
        assert result[4] == limit
        assert not workspace.certifies_fixed_point(result[0])


def test_usage_tie_row_order_changes_single_schedule_trajectory():
    gl, observed, model, h0 = _usage_tie_fixture()
    workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET)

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
    workspace = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET)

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
    ws2 = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET)
    (family_perm,) = fit_families(ws2, [h0[::-1]], max_iterations=10)
    assert [panel_key(item[0]) for item in family_perm] == keys


def test_fit_families_skips_second_schedule_without_usage_tie():
    # Give founder 0 strictly higher usage (4 vs 2) by adding a second (0, 0) sample.
    gl, observed, model, h0 = _usage_tie_fixture()
    gl_untied = np.concatenate([gl, gl[:1]], axis=0)
    obs_untied = np.ones((4, 2), dtype=bool)
    workspace = prepare_workspace(gl_untied, obs_untied, model, bin_reset=B.BIN_RESET)

    (family,) = fit_families(workspace, [h0], max_iterations=10)
    assert len(family) == 1
    assert workspace.fit_schedule_counts["family_starts"] == 1
    assert workspace.fit_schedule_counts["branched_starts"] == 0
    assert B.rows_as_set(family[0][0]) == B.rows_as_set(np.array([[1, 0], [0, 1]]))
