"""PD05: the exposure gate (inclusive exposed-bin, exposure-fraction and unit thresholds without a tie band; each
exposed unit counts one, once even when a bootstrap weight repeats it; an untestable row keeps M0 as its state score
and has no finite identity score; edge membership is validated)."""

from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import M0, M1, M2, ParentEligibility
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import alternatives as alternatives_module
from haplotype_reconstruction.science.pedigree import selection

pytestmark = pytest.mark.method_unit("pd05")

H = 14
CHILD, PARENT = 2, 5  # the probed edge (any ordered pair is a candidate)


def _inputs(parameters, edge_profile, pair_profile=None):
    """Fit inputs where edge (CHILD, PARENT) (and every panel pair holding it) is exposed ``edge_profile`` [H] bins,
    every other edge and pair 60 of 100 bins per unit."""
    scores = builders.pedigree_scores(parameters=parameters, units=H)
    edge = int(np.flatnonzero((scores.edges[:, 0] == CHILD) & (scores.edges[:, 1] == PARENT))[0])
    edge_exposed = np.array(scores.edge_exposed, copy=True)
    edge_exposed[:, edge] = edge_profile
    trios = scores.panel.trios
    pairs = np.flatnonzero((trios[:, 0] == CHILD) & ((trios[:, 1] == PARENT) | (trios[:, 2] == PARENT)))
    pair_exposed = np.array(scores.pair_exposed, copy=True)
    if pair_profile is not None:
        pair_exposed[:, pairs] = np.asarray(pair_profile)[:, None]
    scores = builders.with_unit_values(scores, edge_exposed=edge_exposed, pair_exposed=pair_exposed)
    return builders.fit_inputs(scores, parameters), pairs


def _row(inputs, state, parent=PARENT):
    alt = inputs.alternatives
    named = (alt.rows[:, 1] == parent) | (alt.rows[:, 2] == parent)
    return np.flatnonzero((alt.rows[:, 0] == CHILD) & (alt.states == state) & named)


def _profile(values):
    profile = np.zeros(H)
    profile[: len(values)] = values
    return profile


@pytest.mark.parametrize(
    "values, testable",
    [
        ((50.0, 50.0, 40.0), True),  # 140 of 1400 bins: fraction exactly the 0.1 minimum, 3 units: inclusive
        ((50.0, 50.0, 39.5), False),  # just below the fraction
        ((100.0, 100.0), False),  # 200 bins but only 2 of the 3 required units
        ((100.0, 100.0, 100.0), True),
    ],
)
def test_fraction_and_unit_thresholds_are_inclusive(values, testable):
    parameters = builders.fast_parameters()
    inputs, _ = _inputs(parameters, _profile(values))
    gate = selection.testable(np.ones(H), inputs, parameters.exposure)
    assert gate[_row(inputs, M1)].tolist() == [testable]
    assert np.all(gate[inputs.alternatives.states == M0])


@pytest.mark.parametrize("bins, testable", [(100.0, True), (99.5, False)])
def test_exposed_bin_threshold_is_inclusive(bins, testable):
    base = builders.fast_parameters()
    parameters = replace(base, exposure=replace(base.exposure, minimum_edge_exposed_bins=100.0,
                                                minimum_exposed_fraction=0.0, minimum_exposed_units=1.0))
    inputs, _ = _inputs(parameters, _profile((bins,)))
    gate = selection.testable(np.ones(H), inputs, parameters.exposure)
    assert gate[_row(inputs, M1)].tolist() == [testable]


def test_a_repeated_bootstrap_unit_counts_once():
    """Three draws of one exposed unit are one exposed unit; three distinct exposed units pass."""
    parameters = builders.fast_parameters()
    inputs, _ = _inputs(parameters, _profile((300.0, 300.0, 300.0)))
    row = _row(inputs, M1)
    repeated = np.zeros(H)
    repeated[0] = 3.0
    repeated[5:] = 1.0  # unexposed units keep the fit's painted bins large
    assert selection.testable(repeated, inputs, parameters.exposure)[row].tolist() == [False]
    distinct = np.zeros(H)
    distinct[[0, 1, 2]] = 1.0
    distinct[5:] = 1.0
    assert selection.testable(distinct, inputs, parameters.exposure)[row].tolist() == [True]


def test_m2_needs_both_edges_and_the_pair():
    parameters = builders.fast_parameters()
    inputs, _ = _inputs(parameters, np.full(H, 60.0), pair_profile=np.zeros(H))
    gate = selection.testable(np.ones(H), inputs, parameters.exposure)
    assert not gate[_row(inputs, M2)].any()  # the pair is never exposed
    assert gate[_row(inputs, M1)].all()
    inputs, _ = _inputs(parameters, np.zeros(H), pair_profile=np.full(H, 60.0))
    gate = selection.testable(np.ones(H), inputs, parameters.exposure)
    assert not gate[_row(inputs, M2)].any()  # one of its edges is never exposed


def test_untestable_row_keeps_m0_state_score_and_no_identity():
    parameters = builders.fast_parameters()
    inputs, _ = _inputs(parameters, np.zeros(H))
    trace = {}
    selection.fit(np.ones(H), inputs, parameters, trace)
    alt = inputs.alternatives
    rows = np.concatenate([_row(inputs, M1), _row(inputs, M2)])
    assert not trace["testable"][rows].any()
    # the state score is copied from the child's M0 aggregate: exact
    np.testing.assert_array_equal(trace["structural_state"][rows], trace["genetic"][alt.m0_row[rows]])
    assert np.all(trace["structural_identity"][rows] == -np.inf)
    testable = np.flatnonzero(trace["testable"] & (alt.states != M0))
    np.testing.assert_array_equal(trace["structural_identity"][testable], trace["genetic"][testable])


@pytest.mark.parametrize("omitted", [0, 2, 9])
def test_leave_one_unit_out_gate_equals_the_zero_weight_gate(omitted):
    parameters = builders.fast_parameters()
    inputs, _ = _inputs(parameters, _profile((50.0, 50.0, 40.0, 1.0)))
    weights = np.ones(H)
    weights[omitted] = 0.0
    expected = selection.testable(weights, inputs, parameters.exposure)
    assert np.array_equal(selection.testable(np.empty(0), inputs, parameters.exposure, omitted=omitted), expected)


def test_rows_naming_a_parent_outside_the_eligible_edges_are_refused():
    parameters = builders.fast_parameters()
    scores = builders.pedigree_scores(parameters=parameters)
    alt = alternatives_module.build(scores, ParentEligibility.unrestricted(scores.sample_ids))
    keep = ~((scores.edges[:, 0] == CHILD) & (scores.edges[:, 1] == PARENT))
    short = replace(scores, edges=np.ascontiguousarray(scores.edges[keep]),
                    edge_exposed=np.ascontiguousarray(scores.edge_exposed[:, keep]))
    with pytest.raises(InputError, match="outside the eligible edges"):
        selection.build_exposure(short, alt, parameters.exposure)
