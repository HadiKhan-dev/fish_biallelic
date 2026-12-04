"""PD18, PD19, PD20: Tier B state and exact-configuration release (PD18), complete acyclic best-guess view (PD19),
and marginal / partial parent edges (PD20)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import (
    M0,
    M1,
    M2,
    NO_PARENT,
    UNRESOLVED,
    ParentEligibility,
)
from haplotype_reconstruction.science.pedigree import release, selection
from haplotype_reconstruction.science.shared.parameters import RELEASE_LOG_ODDS

pytestmark = pytest.mark.method_unit("pd18", "pd19", "pd20")


# ------------------------------------------------------------------------- PD18: Tier B state & exact configuration
def test_pd18_orientation_cutoff_closed_form():
    params = builders.fast_parameters()
    p = params.release.orientation_reversal_probability
    expected = math.log((1.0 - p) / p)
    # Algebraically equivalent log-odds calculations may differ at the last bit.
    np.testing.assert_allclose(expected, RELEASE_LOG_ODDS, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(release.orientation_cutoff(params), expected, rtol=1e-9, atol=1e-10)


def test_pd18_inclusive_threshold_boundaries():
    """Every fraction and orientation threshold in tier_calls is inclusive (>=)."""
    n = 4
    alt = builders.small_alternatives(n)
    ids = builders.names(n)
    eligibility = ParentEligibility.unrestricted(ids)
    params = builders.fast_parameters()
    t = params.release.tier_b

    local_rows = {
        0: builders.row_of(alt, 0, (1,)),  # exact boundary -> passes
        1: builders.row_of(alt, 1, (0,)),  # state_bootstrap 1e-6 below -> fails state
        2: builders.row_of(alt, 2, (0,)),  # parent_loco 1e-6 below -> fails unidentified M1
        3: builders.row_of(alt, 3, (0,)),  # config_graph_loco 1e-6 below -> state passes, identity fails
    }
    full = builders.release_selection(alt, local_rows)
    ev = builders.passing_evidence(
        full,
        alt,
        informative_units=np.full(n, params.release.minimum_informative_units),
        state_bootstrap=np.array([t.configuration_bootstrap, t.configuration_bootstrap - 1e-6, t.configuration_bootstrap, t.configuration_bootstrap]),
        state_loco=np.full(n, t.lobo_fraction),
        configuration_bootstrap=np.full(n, t.configuration_bootstrap),
        configuration_graph_bootstrap=np.full(n, t.configuration_bootstrap),
        configuration_loco=np.full(n, t.lobo_fraction),
        configuration_graph_loco=np.array([t.lobo_fraction, t.lobo_fraction, t.lobo_fraction, t.lobo_fraction - 1e-6]),
        parent_bootstrap=np.array([[t.parent_bootstrap, np.nan]] * n),
        parent_loco=np.array([[t.lobo_fraction, np.nan], [t.lobo_fraction, np.nan], [t.lobo_fraction - 1e-6, np.nan], [t.lobo_fraction, np.nan]]),
    )
    calls = release.tier_calls(full, ev, eligibility, params)
    assert calls.state[0] == M1 and calls.row[0] == local_rows[0]
    assert calls.status[0] == "tier_b_supported_one_observed_parent"
    assert calls.state[1] == UNRESOLVED and calls.status[1] == "unresolved_below_tier_b_state_support"
    assert calls.state[2] == UNRESOLVED and calls.status[2] == "unresolved_tier_b_no_stable_parent"
    assert calls.state[3] == M1 and calls.row[3] == -1
    assert calls.status[3] == "tier_b_parent_state_supported_identity_unresolved"


def test_pd18_orientation_cutoff_boundary_in_child_evidence():
    n = 4
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()
    cutoff = release.orientation_cutoff(params)
    full = builders.release_selection(alt, {0: builders.row_of(alt, 0, (1,)), 1: builders.row_of(alt, 1, (2,))})
    counts = builders.support_counts(full, alt, fits=100)
    log_odds = np.zeros((n, n))
    log_odds[0, 1] = cutoff           # exact boundary -> oriented
    log_odds[1, 2] = cutoff - 1e-6    # strictly below -> not oriented
    ev = release.child_evidence(full, builders.resampling_of(counts), alt, np.full(n, 10.0), log_odds, params)
    assert bool(ev.orientation_resolved[0, 0]) is True
    assert bool(ev.orientation_resolved[1, 0]) is False


def test_pd18_releases_marginal_m0_under_uniform_prior_with_resampling_support():
    n = 4
    alt = builders.small_alternatives(n)
    params = builders.fast_parameters()

    # With a uniform state prior, a 0.3-nat evidence lead over M1 still selects M0 for child 0.
    scores = np.full(len(alt.rows), -30.0)
    for child in range(n):
        scores[builders.row_of(alt, child)] = 0.0
    for parent in range(1, n):
        scores[builders.row_of(alt, 0, (parent,))] = -0.3
    fit = builders.order_fit(scores, rank=np.arange(n, dtype=float))
    full = selection.select(fit, alt, params.selection.state_priors, builders.neutral_orientation(n), params)

    assert full.local_state[0] == M0
    counts = builders.support_counts(full, alt, fits=100)
    evidence = release.child_evidence(full, builders.resampling_of(counts), alt, np.full(n, 10.0),
                                      np.zeros((n, n)), params)
    calls = release.tier_calls(full, evidence, ParentEligibility.unrestricted(builders.names(n)), params)
    assert calls.state[0] == M0
    assert calls.row[0] == builders.row_of(alt, 0)
    assert calls.status[0] == "tier_b_supported_zero_observed_parents"


def test_pd18_status_precedence_all_branches():
    """Verify exact status precedence: ineligible > no_stable_parent > below_state_support;
    and among passed states with non-exact config: graph_conflict > orientation_unresolved > identity_unresolved."""
    n = 7
    alt = builders.small_alternatives(n)
    ids = builders.names(n)
    children_mask = np.ones(n, dtype=bool)
    children_mask[0] = False  # child 0 ineligible
    eligibility = ParentEligibility(ids, children_mask, ~np.eye(n, dtype=bool))
    params = builders.fast_parameters()

    local_rows = {
        0: builders.row_of(alt, 0),          # ineligible
        1: builders.row_of(alt, 1),          # M0 with low state support
        2: builders.row_of(alt, 2, (0, 1)),  # M2 with NO stable parent -> no_stable_parent
        3: builders.row_of(alt, 3, (0,)),    # low state support -> below_state_support
        4: builders.row_of(alt, 4, (0,)),    # graph_conflict AND orientation unresolved -> graph_conflict wins
        5: builders.row_of(alt, 5, (0,)),    # config passes, stable parent, orientation False -> orientation_unresolved
        6: builders.row_of(alt, 6, (0, 1)),  # state passes (parent 0 stable, parent 1 unstable) -> identity_unresolved
    }
    full = builders.release_selection(alt, local_rows, graph_rows={4: builders.row_of(alt, 4, (1,))})
    ev = builders.passing_evidence(full, alt)
    # Apply targeted overrides for each child's branch.
    state_boot = ev.state_bootstrap.copy()
    state_boot[[0, 1]] = 0.0  # ineligibility takes precedence over low state support
    state_boot[3] = 0.0
    parent_boot = ev.parent_bootstrap.copy()
    parent_boot[2, :] = 0.0   # child 2: neither M2 parent stable
    parent_boot[6, 1] = 0.0   # child 6: slot 0 stable, slot 1 unstable -> state passes!
    config_boot = ev.configuration_bootstrap.copy()
    config_boot[6] = 0.0      # child 6: configuration unstable
    oriented = ev.orientation_resolved.copy()
    oriented[4, 0] = False
    oriented[5, 0] = False

    ev = replace(
        ev,
        state_bootstrap=state_boot,
        parent_bootstrap=parent_boot,
        configuration_bootstrap=config_boot,
        orientation_resolved=oriented,
    )
    calls = release.tier_calls(full, ev, eligibility, params)
    assert calls.status == (
        "excluded_by_parent_eligibility",
        "unresolved_below_tier_b_state_support",
        "unresolved_tier_b_no_stable_parent",
        "unresolved_below_tier_b_state_support",
        "tier_b_parent_state_supported_graph_conflict",
        "tier_b_parent_state_supported_orientation_unresolved",
        "tier_b_parent_state_supported_identity_unresolved",
    )
    assert calls.state.tolist() == [UNRESOLVED, UNRESOLVED, UNRESOLVED, UNRESOLVED, M1, M1, M2]
    assert calls.row.tolist() == [-1] * n
    assert calls.orientation_withheld.tolist() == [False, False, False, False, False, True, False]
    # Child 5: orientation_resolved is False so parent_flags[5, 0] is False, yet state still passed.
    assert bool(calls.state_pass[5]) is True and bool(calls.identity_pass[5]) is False
    assert bool(calls.parent_flags[5, 0]) is False


# ------------------------------------------------------------------------- PD19: Complete view
def test_pd19_complete_calls_statuses_and_displaced_row_tier_ineligibility():
    n = 6
    alt = builders.small_alternatives(n)
    ids = builders.names(n)
    children_mask = np.ones(n, dtype=bool)
    children_mask[0] = False
    eligibility = ParentEligibility(ids, children_mask, ~np.eye(n, dtype=bool))
    params = builders.fast_parameters()

    local_rows = {
        0: builders.row_of(alt, 0),
        1: builders.row_of(alt, 1, (0,)),     # matches graph -> selected_one_observed_parent
        2: builders.row_of(alt, 2, (0,)),     # graph displaced with direction_resolved=True
        3: builders.row_of(alt, 3, (0,)),     # graph displaced with direction_resolved=False
    }
    graph_rows = {
        2: builders.row_of(alt, 2, (1,)),
        3: builders.row_of(alt, 3),           # displaced to M0
    }
    full = builders.release_selection(
        alt,
        local_rows,
        graph_rows=graph_rows,
        states={4: M1, 5: UNRESOLVED},
        reasons={4: "custom_identity_tie", 5: "custom_state_tie"},
    )
    dir_resolved = np.zeros(n, dtype=bool)
    dir_resolved[2] = True
    full = replace(full, direction_resolved=dir_resolved)

    comp = release.complete_calls(full, eligibility, alt)
    assert comp.status == (
        "excluded_by_parent_eligibility",
        "selected_one_observed_parent",
        "graph_displaced_direction_resolved_same_state_hypothesis_not_tier_eligible",
        "graph_displaced_hypothesis_not_tier_eligible",
        "custom_identity_tie",
        "custom_state_tie",
    )
    assert comp.state.tolist() == [UNRESOLVED, M1, M1, M0, M1, UNRESOLVED]
    assert comp.row.tolist() == [-1, local_rows[1], graph_rows[2], graph_rows[3], -1, -1]

    # Displaced rows (2 and 3) are acyclic in complete view but NOT tier-eligible for exact release.
    ev = builders.passing_evidence(full, alt)
    tier_b = release.tier_calls(full, ev, eligibility, params)
    assert tier_b.row[2] == -1 and tier_b.status[2] == "tier_b_parent_state_supported_graph_conflict"
    assert tier_b.row[3] == -1 and tier_b.status[3] == "tier_b_parent_state_supported_graph_conflict"


# ------------------------------------------------------------------------- PD20: Marginal (partial) edges
def test_pd20_marginal_edges_independent_of_state_release_and_respects_orientation_conflict_and_units():
    n = 6
    alt = builders.small_alternatives(n)
    ids = builders.names(n)
    eligibility = ParentEligibility.unrestricted(ids)
    params = builders.fast_parameters()
    t = params.release.tier_b

    # Child 0: exact M2 release -> copied directly, count_minimum == count_maximum == 2.
    # Child 1: state UNRESOLVED (state_bootstrap=0.0), local==graph M2 (0, 2); parent 0 passes all 4 supports +
    #          oriented, parent 2 fails graph_parent_loco -> releases ONLY parent 0, raises count_minimum to 1 while
    #          keeping count_maximum == 2!
    # Child 2: state UNRESOLVED, local==graph M1 (0,), all 4 parent supports pass, orientation_resolved=False ->
    #          withheld as tier_b_marginal_parent_orientation_unresolved, count_minimum stays 0.
    # Child 3: graph_conflict=True -> no marginal edge despite 1.0 parent supports.
    # Child 4: informative_units < 3 -> no marginal edge despite 1.0 parent supports.
    # Child 5: no graph_conflict flag (local_row == -1), local_parents != graph_parents -> skipped.
    local_rows = {
        0: builders.row_of(alt, 0, (1, 2)),
        1: builders.row_of(alt, 1, (0, 2)),
        2: builders.row_of(alt, 2, (0,)),
        3: builders.row_of(alt, 3, (0,)),
        4: builders.row_of(alt, 4, (0,)),
    }
    full = builders.release_selection(
        alt,
        local_rows,
        graph_rows={3: builders.row_of(alt, 3, (1,)), 5: builders.row_of(alt, 5, (0,))},
    )
    ev = builders.passing_evidence(full, alt)
    state_boot = ev.state_bootstrap.copy()
    state_boot[[1, 2, 3, 4]] = 0.0  # force state UNRESOLVED on children 1..4
    gp_loco = ev.graph_parent_loco.copy()
    gp_loco[1, 1] = t.lobo_fraction - 0.05  # child 1 slot 1 fails graph_parent_loco
    oriented = ev.orientation_resolved.copy()
    oriented[2, 0] = False                  # child 2 slot 0 fails orientation
    info = ev.informative_units.copy()
    info[4] = params.release.minimum_informative_units - 1.0  # child 4 insufficient units

    ev = replace(
        ev,
        state_bootstrap=state_boot,
        graph_parent_loco=gp_loco,
        orientation_resolved=oriented,
        informative_units=info,
    )
    calls = release.tier_calls(full, ev, eligibility, params)
    assert calls.state[0] == M2 and calls.row[0] == local_rows[0]
    assert all(calls.state[c] == UNRESOLVED for c in (1, 2, 3, 4, 5))

    partial = release.partial_edges(calls, ev, alt, params)
    # Child 0: exact M2
    assert bool(partial.exact[0]) is True
    assert partial.parents[0].tolist() == [1, 2]
    assert partial.count_minimum[0] == 2 and partial.count_maximum[0] == 2
    # Child 1: marginal parent 0 retained even though state did NOT pass tier!
    assert bool(partial.exact[1]) is False
    assert partial.parents[1].tolist() == [0, NO_PARENT]
    assert partial.supported[1].tolist() == [True, False]
    assert partial.count_minimum[1] == 1 and partial.count_maximum[1] == 2
    assert partial.status[1] == "tier_b_marginal_parent_support"
    # Child 2: orientation withheld
    assert partial.parents[2].tolist() == [NO_PARENT, NO_PARENT]
    assert partial.supported[2].tolist() == [False, False]
    assert partial.count_minimum[2] == 0 and partial.count_maximum[2] == 2
    assert partial.status[2] == "tier_b_marginal_parent_orientation_unresolved"
    # Children 3, 4, 5: blocked by graph_conflict / insufficient units / parent mismatch
    for c in (3, 4, 5):
        assert partial.supported[c].tolist() == [False, False]
        assert partial.count_minimum[c] == 0 and partial.count_maximum[c] == 2
