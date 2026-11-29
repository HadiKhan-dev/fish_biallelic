"""PD14: M0 prior sensitivity (reselect the full-data birth-order posterior under each declared M0 sensitivity prior
without resampling the birth order, reusing the nominal selection when equal; require agreement for an M0 state and its
exact graph configuration at release with explicit status precedence; resampled fits do not repeat prior analysis)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import M0, M1, UNRESOLVED, ParentEligibility
from haplotype_reconstruction.science.pedigree import decision, release, resampling, selection

pytestmark = pytest.mark.method_unit("pd14")


def test_full_selection_reuses_nominal_prior_and_does_not_resample_birth_order():
    params = builders.fast_parameters()
    scores = builders.pedigree_scores(parents={2: (0, 1)}, n=4, units=6, unit_morgans=2.5, parameters=params)
    start = decision.start_inputs(scores, ParentEligibility.unrestricted(scores.sample_ids), params)
    chosen = decision.full_selection(start.inputs, params)

    declared = params.selection.prior_sensitivity
    assert len(chosen.sensitivity) == len(declared)
    for (priors, sens_sel), expected_priors in zip(chosen.sensitivity, declared, strict=True):
        assert priors == tuple(expected_priors)
        if priors == tuple(params.selection.state_priors):
            assert sens_sel is chosen.full
        else:
            direct = selection.select(chosen.adjusted, start.inputs.alternatives, priors, chosen.orientation, params)
            np.testing.assert_array_equal(sens_sel.local_state, direct.local_state)
            np.testing.assert_array_equal(sens_sel.local_row, direct.local_row)
            np.testing.assert_array_equal(sens_sel.graph_row, direct.graph_row)
            # Identical deterministic reselection of the same OrderFit; allow tiny floating-point slack only.
            np.testing.assert_allclose(sens_sel.state_log_evidence, direct.state_log_evidence, rtol=1e-9, atol=1e-10)


def test_m0_agreement_veto_and_status_precedence():
    """Verify M0 local/graph prior agreement, non-M0 immunity, and veto status precedence over low state support."""
    n = 4
    alt = builders.small_alternatives(n)
    ids = builders.names(n)
    eligibility = ParentEligibility.unrestricted(ids)
    params = builders.fast_parameters()

    # Full fit: children 0, 1, 3 are M0; child 2 is M1 (parent 0).
    local_rows = {
        0: builders.row_of(alt, 0),
        1: builders.row_of(alt, 1),
        2: builders.row_of(alt, 2, (0,)),
        3: builders.row_of(alt, 3),
    }
    full = builders.release_selection(alt, local_rows)

    # Sensitivity prior 1 agrees everywhere; sensitivity prior 2:
    # - child 0 flips local state to M1 -> m0_state_agreement=False, m0_veto=True
    # - child 1 keeps local M0 but graph_row flips to M1 -> m0_state_agreement=True, m0_graph_agreement=False
    # - child 2 (M1 in full) flips to M0 -> unaffected because full state is not M0
    # - child 3 stays M0 everywhere -> released exact M0
    sens_agree = full
    sens_flip = builders.release_selection(
        alt,
        local_rows={
            0: builders.row_of(alt, 0, (1,)),
            1: builders.row_of(alt, 1),
            2: builders.row_of(alt, 2),
            3: builders.row_of(alt, 3),
        },
        graph_rows={1: builders.row_of(alt, 1, (0,))},
    )
    sensitivity = [((0.5, 0.3, 0.2), sens_agree), ((0.2, 0.3, 0.5), sens_flip)]

    # Give child 0 zero bootstrap state support too, to verify m0_prior_sensitivity takes precedence over state support.
    counts = builders.support_counts(full, alt, fits=100, state={(0, M0): 0})
    resampled = builders.resampling_of(counts)
    informative = np.full(n, 10.0)
    log_odds = np.full((n, n), 6.0)

    ev = release.child_evidence(full, sensitivity, resampled, alt, informative, log_odds, params)
    assert ev.m0_state_agreement.tolist() == [False, True, True, True]
    assert ev.m0_graph_agreement.tolist() == [False, False, True, True]
    assert ev.m0_veto.tolist() == [True, False, False, False]

    calls = release.tier_calls("tier_b", params.release.tier_b, full, ev, eligibility, params)
    # Child 0: vetoed with explicit precedence over insufficient state support.
    assert calls.state[0] == UNRESOLVED and calls.row[0] == -1
    assert calls.status[0] == "unresolved_tier_b_m0_prior_sensitivity"
    # Child 1: state passes (local M0 agreed), exact configuration withheld because graph M0 disagreed.
    assert calls.state[1] == M0 and calls.row[1] == -1
    assert calls.status[1] == "tier_b_parent_state_supported_identity_unresolved"
    # Child 2: non-M0 unaffected by prior flip; released exact M1.
    assert calls.state[2] == M1 and calls.row[2] == local_rows[2]
    assert calls.status[2] == "tier_b_supported_one_observed_parent"
    # Child 3: full M0 agreement -> released exact M0.
    assert calls.state[3] == M0 and calls.row[3] == local_rows[3]
    assert calls.status[3] == "tier_b_supported_zero_observed_parents"


def test_marginal_m0_child_flips_under_low_m0_sensitivity_prior():
    """Closed-form prior shift: M0 leads M1 by 0.30 nats under uniform prior (1/3,1/3,1/3), but under (0.2,0.3,0.5)
    log(0.2/0.3) = -0.4055 nats flips child 0 to M1, triggering the M0 prior-sensitivity veto."""
    n = 4
    alt = builders.small_alternatives(n)
    ids = builders.names(n)
    params = builders.fast_parameters()

    scores = np.full(len(alt.rows), -30.0)
    for c in range(n):
        scores[builders.row_of(alt, c)] = 0.0
    # Give child 0 M1 rows equal log-score -0.30 (so log mean M1 score = -0.30 vs M0 = 0.0).
    for p in range(1, n):
        scores[builders.row_of(alt, 0, (p,))] = -0.30
    fit = builders.order_fit(scores, rank=np.arange(n, dtype=float))
    orient = builders.neutral_orientation(n)

    nominal = selection.select(fit, alt, params.selection.state_priors, orient, params)
    assert nominal.local_state[0] == M0
    sensitivity = [
        (tuple(p), nominal if tuple(p) == tuple(params.selection.state_priors) else selection.select(fit, alt, p, orient, params))
        for p in params.selection.prior_sensitivity
    ]
    assert sensitivity[-1][1].local_state[0] == M1  # under (0.2, 0.3, 0.5)

    counts = builders.support_counts(nominal, alt, fits=100)
    ev = release.child_evidence(nominal, sensitivity, builders.resampling_of(counts), alt, np.full(n, 10.0),
                                np.full((n, n), 6.0), params)
    assert bool(ev.m0_veto[0]) and not bool(ev.m0_state_agreement[0])
    calls = release.tier_calls("tier_b", params.release.tier_b, nominal, ev, ParentEligibility.unrestricted(ids), params)
    assert calls.status[0] == "unresolved_tier_b_m0_prior_sensitivity"
    assert calls.state[0] == UNRESOLVED


def test_resampled_fits_do_not_depend_on_prior_sensitivity():
    params_a = builders.fast_parameters()
    params_b = replace(
        params_a,
        selection=replace(params_a.selection, prior_sensitivity=((0.9, 0.05, 0.05), (0.05, 0.9, 0.05))),
    )
    scores = builders.pedigree_scores(parents={2: (0, 1)}, n=4, units=6, unit_morgans=2.5, parameters=params_a)
    start = decision.start_inputs(scores, ParentEligibility.unrestricted(scores.sample_ids), params_a)

    plan_a = resampling.plan(start.inputs, params_a, cpus=1)
    plan_b = resampling.plan(start.inputs, params_b, cpus=1)
    res_a = resampling.combine(start.inputs, plan_a, [resampling.evaluate_task(start.inputs, t) for t in plan_a.tasks])
    res_b = resampling.combine(start.inputs, plan_b, [resampling.evaluate_task(start.inputs, t) for t in plan_b.tasks])

    np.testing.assert_array_equal(res_a.bootstrap.local_state, res_b.bootstrap.local_state)
    np.testing.assert_array_equal(res_a.bootstrap.local_configuration, res_b.bootstrap.local_configuration)
    np.testing.assert_array_equal(res_a.loco.local_state, res_b.loco.local_state)
    np.testing.assert_array_equal(res_a.loco.local_configuration, res_b.loco.local_configuration)
