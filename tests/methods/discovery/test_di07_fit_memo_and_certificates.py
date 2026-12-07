"""DI07 fit memo, frontier batching and fixed-point certificates (docs/methods/discovery.md#di07)."""

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.science.discovery.fixed_k.fit import (
    fit_families,
    fit_panels,
    fit_starts,
    prepare_workspace,
)
from haplotype_reconstruction.science.discovery.panel import panel_key
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters

# The unexplained copy's mass of the tie fixtures: small, so that unknown copies stay costly (a fixture value).
MASS = 1e-6

pytestmark = pytest.mark.method_unit("di07")

# Exact equality holds for discrete outputs; continuous costs from batched vs scalar kernels agree far above
# last-bit drift and far below any block NLL quantum (>= 2^-10 nats).
COST = dict(rtol=1e-9, atol=1e-10)


def _usage_tie_data():
    weak1 = [0.40, 0.05, 0.55]
    strong0 = [0.998, 0.001, 0.001]
    strong1 = [0.001, 0.998, 0.001]
    strong2 = [0.001, 0.001, 0.998]
    gl = np.array([[weak1, strong0], [weak1, strong2], [strong1, strong1]], dtype=np.float64)
    obs = np.ones((3, 2), dtype=bool)
    model = FixedKModelParameters(snps_per_bin=10)
    h0 = np.array([[0, 0], [0, 1]], dtype=np.int64)
    return gl, obs, model, h0


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("schedule_reverse", [False, True])
def test_frontier_batching_matches_scalar_fits_in_fresh_workspaces(seed, schedule_reverse):
    rng = np.random.default_rng(50 + seed)
    likelihoods, observed = B.random_likelihoods(rng, 18, 15, missing=0.15)
    model = FixedKModelParameters(snps_per_bin=5)
    starts = [B.distinct_rows(rng, 3, 15) for _ in range(10)]

    batched_ws = prepare_workspace(likelihoods, observed, model, bin_reset=B.BIN_RESET)
    batched = fit_starts(batched_ws, starts, max_iterations=20, with_initial=True, schedule_reverse=schedule_reverse)

    for start, (b_init, b_final) in zip(starts, batched, strict=True):
        scalar_ws = prepare_workspace(likelihoods, observed, model, bin_reset=B.BIN_RESET)
        ((s_init, s_final),) = fit_starts(
            scalar_ws, [start], max_iterations=20, with_initial=True, schedule_reverse=schedule_reverse
        )
        for batch_rec, scalar_rec in ((b_init, s_init), (b_final, s_final)):
            np.testing.assert_array_equal(batch_rec[0], scalar_rec[0])
            np.testing.assert_array_equal(batch_rec[1], scalar_rec[1])
            np.testing.assert_array_equal(batch_rec[3], scalar_rec[3])
            assert batch_rec[4] == scalar_rec[4]
            np.testing.assert_allclose(batch_rec[2], scalar_rec[2], **COST)
            np.testing.assert_allclose(batch_rec[5], scalar_rec[5], **COST)
            np.testing.assert_array_equal(batch_rec[6], scalar_rec[6])
            np.testing.assert_array_equal(batch_rec[7], scalar_rec[7])


def test_evicted_transitions_and_fits_recompute_identically(rng):
    likelihoods, observed = B.random_likelihoods(rng, 12, 10, missing=0.1)
    model = FixedKModelParameters(snps_per_bin=4)
    starts = [B.distinct_rows(rng, 2, 10) for _ in range(6)]

    ws = prepare_workspace(likelihoods, observed, model, bin_reset=B.BIN_RESET)
    first = fit_families(ws, starts, max_iterations=20)
    evals_after_first = ws.fit_schedule_counts["a_evaluations"]
    sweeps_after_first = ws.fit_schedule_counts["h_sweeps"]

    # Warm memo reuse: zero new evaluations and identical results.
    second = fit_families(ws, starts, max_iterations=20)
    assert ws.fit_schedule_counts["a_evaluations"] == evals_after_first
    assert ws.fit_schedule_counts["h_sweeps"] == sweeps_after_first

    # Clearing caches (simulating LRU eviction) recomputes exact same endpoints.
    ws.fits.clear()
    ws.transitions.clear()
    ws.assignments.clear()
    recomputed = fit_families(ws, starts, max_iterations=20)
    assert ws.fit_schedule_counts["a_evaluations"] > evals_after_first

    for f1, f2, f3 in zip(first, second, recomputed, strict=True):
        assert len(f1) == len(f2) == len(f3)
        for r1, r2, r3 in zip(f1, f2, f3, strict=True):
            for other in (r2, r3):
                np.testing.assert_array_equal(r1[0], other[0])
                np.testing.assert_array_equal(r1[1], other[1])
                np.testing.assert_array_equal(r1[3], other[3])
                assert r1[4] == other[4]
                np.testing.assert_allclose(r1[5], other[5], **COST)


def test_memo_keys_include_row_order_and_schedule_when_non_commuting():
    gl, observed, model, h0 = _usage_tie_data()
    ws = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET, unknown_copy_mass=MASS)

    (r_false,) = fit_starts(ws, [h0], max_iterations=10, schedule_reverse=False)
    key = ws.state_key(h0)
    # Non-commuting tied transition is NOT shared to the opposite schedule slot.
    assert ws.cached_transition(key, schedule_reverse=False) is not None
    assert ws.cached_transition(key, schedule_reverse=True) is None

    (r_true,) = fit_starts(ws, [h0], max_iterations=10, schedule_reverse=True)
    assert panel_key(r_false[0]) != panel_key(r_true[0])
    assert ws.cached_transition(key, schedule_reverse=True) is not None


def test_commuting_tied_transition_shares_both_schedules():
    # Two founders with equal usage (2 == 2) and NO heterozygous sample between them: updates commute.
    strong0 = [0.998, 0.001, 0.001]
    strong2 = [0.001, 0.001, 0.998]
    gl = np.array([[strong2, strong0], [strong0, strong2]], dtype=np.float64)
    obs = np.ones((2, 2), dtype=bool)
    model = FixedKModelParameters()
    h0 = np.array([[0, 0], [0, 1]], dtype=np.int64)  # sample 0 -> (0,0), sample 1 -> (1,1)

    ws = prepare_workspace(gl, obs, model, bin_reset=B.BIN_RESET, unknown_copy_mass=MASS)
    (r_false,) = fit_starts(ws, [h0], max_iterations=10, schedule_reverse=False)
    key = ws.state_key(h0)
    assert ws.fit_schedule_counts["commuting_tied_h_sweeps"] >= 1
    assert ws.cached_transition(key, schedule_reverse=False) is not None
    assert ws.cached_transition(key, schedule_reverse=True) is not None

    ws_fresh = prepare_workspace(gl, obs, model, bin_reset=B.BIN_RESET, unknown_copy_mass=MASS)
    (r_true,) = fit_starts(ws_fresh, [h0], max_iterations=10, schedule_reverse=True)
    np.testing.assert_array_equal(r_false[0], r_true[0])


def test_fixed_point_certificate_requires_both_schedules_when_endpoint_is_tied():
    gl, observed, model, h0 = _usage_tie_data()
    ws = prepare_workspace(gl, observed, model, bin_reset=B.BIN_RESET, unknown_copy_mass=MASS)

    (r_false,) = fit_starts(ws, [h0], max_iterations=10, schedule_reverse=False)
    endpoint = r_false[0]  # [[1, 0], [0, 1]], still has equal usage 3 == 3
    assert ws.certifies_fixed_point(endpoint, schedule_reverse=False)
    # Endpoint's final transition had a usage tie, so remember_fit does NOT certify the opposite schedule.
    assert not ws.certifies_fixed_point(endpoint, schedule_reverse=True)
    assert not ws.certifies_fixed_point(endpoint)

    # Once the opposite schedule also reaches a fixed point at the same ordered panel, both certify it.
    (r_true,) = fit_starts(ws, [endpoint], max_iterations=10, schedule_reverse=True)
    np.testing.assert_array_equal(r_true[0], endpoint)
    assert ws.certifies_fixed_point(endpoint, schedule_reverse=True)
    assert ws.certifies_fixed_point(endpoint)


def test_certificate_availability_does_not_change_fitted_endpoint():
    sim = B.simulate_block(7, n=16, length=16, k=3, depth=4.0)
    model = FixedKModelParameters()
    starts = [sim.founders, B.distinct_rows(np.random.default_rng(9), 3, 16)]

    # Warm workspace already certifies sim.founders as a fixed point.
    ws_warm = prepare_workspace(sim.likelihoods, sim.observed, model, bin_reset=B.BIN_RESET)
    fit_families(ws_warm, [sim.founders], max_iterations=20)
    assert ws_warm.certifies_fixed_point(np.array(sorted(sim.founders.tolist())))
    sync_warm, refit_warm = fit_panels(ws_warm, starts, max_iterations=20)

    ws_cold = prepare_workspace(sim.likelihoods, sim.observed, model, bin_reset=B.BIN_RESET)
    sync_cold, refit_cold = fit_panels(ws_cold, starts, max_iterations=20)

    assert [s.key for s in sync_warm] == [s.key for s in sync_cold]
    assert [s.key for s in refit_warm] == [s.key for s in refit_cold]
    for a, b in zip(refit_warm, refit_cold, strict=True):
        np.testing.assert_array_equal(a.haplotypes, b.haplotypes)
        np.testing.assert_array_equal(a.assignments, b.assignments)
        np.testing.assert_allclose(a.nll, b.nll, **COST)
