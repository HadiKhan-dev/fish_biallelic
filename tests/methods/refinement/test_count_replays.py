"""Count bounds, ancestry and nearest shadows on controlled founder panels."""

import itertools
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.assembly import CountDecisionRecord
from haplotype_reconstruction.science.assembly.count_rule.criterion import founder_code
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import count
from tests.methods.refinement import _builders as B


def count_fixture(*, redundant=False, both_founders=False, copies=None):
    blocks = 2
    sites = 6
    rows = [[0, 0], [1, 1], [0, 1] if redundant else [2, 2]]
    truth = np.tile([[0] * sites, [1] * sites, [0, 1] * 3], (1, blocks))
    present = 2 if redundant or both_founders else 3
    carriers = np.repeat(np.arange(present), 5 if copies is None else copies)
    labels = np.broadcast_to(carriers[:, None, None], (len(carriers), 2, blocks)).copy()
    return B.make_component(
        60, founders=3, blocks=blocks, sites=sites, samples=len(carriers), truth=truth, labels=labels, start_rows=rows
    )


def code(fixture):
    """The fixture component's founder path code over its prepared rows."""
    return founder_code([len(panel.inference) for panel in fixture.panels])


def count_inputs(fixture):
    engine = B.engine(B.workspace(fixture))
    geometry = RowGeometry.from_panels(fixture.panels)
    rows = np.ascontiguousarray(fixture.component.rows, dtype=np.int64)
    return engine, geometry, rows, B.team()


@pytest.mark.method_unit("rc09")
@pytest.mark.method_unit("rc11")
def test_count_refits_the_only_founder_without_private_cells_then_stops_at_two():
    fixture = count_fixture(redundant=True)
    component, result = B.refine(fixture)
    assert_array_equal(component.rows, [[0, 0], [1, 1]])
    assert result.founders_before == 3 and result.founders == 2
    assert [(item.kind, item.founders) for item in result.decisions] == [("deletion", 3)]
    (round_,) = result.decisions
    assert not round_.skipped_by_bound and not round_.accept_larger
    assert len(round_.refitted) == 1
    assert round_.refitted == (round_.selected,)
    assert round_.margin < -0.1


@pytest.mark.method_unit("rc10")
def test_common_block_options_bound_every_deletion_and_certify_the_skip():
    # 20 carriers per founder: the replicate-wise bound then proves the band by about 37 nats against the start
    # terms of 60 samples (at 10 per founder the exact call is still clear, band [11.6, 128.8], but the bound is
    # 0.1 nats short of proving it and the round runs).
    fixture = count_fixture(copies=20)
    engine, _, rows, budget = count_inputs(fixture)
    work = engine.workspace
    sigma, offsets = count.option_scores(work.leaves, work.offsets, work.windows.view(2), 2)
    normalisers = engine.normalisers(2, budget)
    total_bound = float(np.maximum.reduceat(sigma.sum(axis=1), offsets[:-1]).sum() + normalisers.sum())
    # Exact ordered-pair dynamic programme scores all nine possible row omissions in two blocks.
    exact = []
    for omitted in itertools.product(range(3), repeat=2):
        panel = np.asarray([[row for row in range(3) if row != missing] for missing in omitted]).T
        exact.append(B.reference_scores(fixture.panels, fixture.evidence, fixture.genetic_map, panel).sum())
    # float32 emissions in the independent and compiled recurrences: rounding near 1e-7 of the summed scores.
    assert max(exact) <= total_bound + 2e-5 + 1e-7 * abs(total_bound)
    per_sample = np.maximum.reduceat(sigma, offsets[:-1], axis=0).sum() + normalisers.sum()
    assert per_sample - total_bound > 5
    component, result = B.refine(fixture)
    assert_array_equal(component.rows, rows)
    (round_,) = result.decisions
    assert round_.accept_larger and not round_.ambiguous and round_.skipped_by_bound
    assert not round_.refitted and round_.band_bound > 5


@pytest.mark.method_unit("rc12")
def test_symmetric_null_scores_the_complete_nearest_family_when_the_total_clears_cost():
    fixture = count_fixture(copies=[7, 7, 5])
    engine, geometry, rows, budget = count_inputs(fixture)
    larger = engine.per_sample(rows, budget)
    smaller = engine.per_sample(rows[:2], budget)
    assert larger.sum() - smaller.sum() > 20
    view = count._CountSamples(engine.workspace.count_samples)
    rule = CountRuleParameters(bootstrap_resamples=40, shadow_combinations=64)
    decision, without, cells, details = count._symmetric_decision(
        engine, geometry, rows, larger, smaller, budget, code(fixture), rule, ["symmetric", 7], "deletion", view
    )
    assert decision.accept_larger
    assert not without and cells == 2
    assert details["sequence_null"] == "larger_minus_death_class"
    assert details["death_class"] == (2,)
    assert details["combinations"] == details["evaluated"] == 4
    assert details["verdicts"] == (True,) * 4
    assert min(details["sequence_margins"]) > 1


@pytest.mark.method_unit("rc13")
def test_refit_family_expansion_keeps_both_endpoints_before_resolving_the_content_class():
    fixture = count_fixture(both_founders=True, copies=1)
    fixture.evidence[:] = 0.0
    engine, _, rows, budget = count_inputs(fixture)
    primary = engine.converge(rows[:2], "deletion", budget)
    alternate_rows = np.array([[0, 1], [1, 0]], dtype=np.int64)
    alternate = engine.converge(alternate_rows, "alternate", budget)
    # Fixed-K endpoint scores are exactly zero because this evidence has no informative site.
    assert primary.summary.F == alternate.summary.F == 0.0
    alternate = replace(alternate, summary=replace(alternate.summary, label="deletion"))
    other = replace(primary, summary=replace(primary.summary, label="other"))
    first_key = tuple(map(tuple, primary.rows))
    second_key = tuple(map(tuple, alternate.rows))
    tagged = replace(primary, summary=replace(primary.summary, tied_panels=(first_key, second_key)))
    token = ("deletion", engine.ledger.invocations["deletion"])
    engine.ledger.fits[token] = [alternate, primary]
    origins, endpoints, expanded = count._count_refit_endpoints(engine, [2, 1], [tagged, other])
    assert expanded and origins == [2, 2, 1]
    assert [tuple(map(tuple, item.rows)) for item in endpoints] == [first_key, second_key, first_key]
    assert all(not item.summary.tied_panels for item in endpoints)
    # Content ranks both tied endpoints ahead of a decisively lower objective, in either convention.
    pick, members = count._refit_choice([5.0, 5.0, 4.0], [first_key, second_key, first_key], 5.0, reverse=True)
    assert pick == 1 and members == [1, 0]


@pytest.mark.method_unit("rc15")
def test_restored_comparisons_attach_the_recorded_failed_deletion_and_computed_adjacent_fit():
    fixture = count_fixture(redundant=True)
    engine, geometry, rows, budget = count_inputs(fixture)
    smaller = rows[:2].copy()
    larger_scores = engine.per_sample(rows, budget)
    smaller_scores = engine.per_sample(smaller, budget)
    rule = CountRuleParameters(bootstrap_resamples=40)
    view = count._CountSamples(engine.workspace.count_samples)
    actual, _, _, _ = count._symmetric_decision(
        engine,
        geometry,
        rows,
        larger_scores,
        smaller_scores,
        budget,
        code(fixture),
        rule,
        ["restore", 5],
        "deletion",
        view,
    )
    entry = CountDecisionRecord(
        "deletion",
        "r2",
        3,
        False,
        actual.accept_larger,
        actual.ambiguous,
        margin=actual.margin,
        band=actual.band,
        criterion=actual.record(),
    )
    best = {2: (float(smaller_scores.sum()), smaller, "r2.del", smaller_scores, None)}
    comparison = count._restored_comparisons(
        engine,
        geometry,
        budget,
        rows,
        larger_scores,
        best,
        [entry],
        [(rows, smaller)],
        code(fixture),
        rule,
        ["restore", 5],
        view,
    )
    assert comparison["ambiguous"] and comparison["fails_own_deletion_test"]
    assert comparison["own_deletion_test"]["source"] == "recorded_round"
    assert comparison["own_deletion_test"]["round"] == "r2"
    adjacent = comparison["deletion_vs_best_smaller"]
    assert adjacent["fit"] == "r2.del" and adjacent["founders"] == 2
    assert not adjacent["accept_larger"] and adjacent["margin"] < -0.1
    assert comparison["addition_vs_best_larger"] is None


@pytest.mark.method_unit("rc16")
def test_terminal_family_rechecks_same_count_scores_and_picks_content_first_at_equal_switches():
    fixture = count_fixture(both_founders=True, copies=1)
    fixture.evidence[:] = 0.0  # no informative sites, every panel has identically zero path cost and switch count
    engine, _, rows, budget = count_inputs(fixture)
    left = engine.converge(rows[:2], "left", budget)
    second = np.array([[0, 1], [1, 2]], dtype=np.int64)
    right = engine.converge(second, "right", budget)
    different_count = engine.converge(rows, "three", budget)
    matched, scores, families = count._terminal_family(
        engine, [right, different_count, left], right, engine.per_sample(second, budget), budget
    )
    assert_array_equal(matched.rows, rows[:2])
    # Scores and switch counts are exactly zero by construction on empty informative site sets.
    assert_array_equal(scores, np.zeros_like(scores))
    (family,) = families
    assert family["panels"] == (((0, 0), (1, 1)), ((0, 1), (1, 2)))
    assert family["minimum_switches"] == (0, 0)
    assert family["reason"] == "same_k_equal_F" and not family["unresolved_search"]


@pytest.mark.method_unit("rc17")
def test_incoming_root_exceeding_leaf_budget_remains_unperformed():
    fixture = count_fixture(both_founders=True)
    rows = ((0, 0), (1, 1))
    alternative = ((0, 0), (2, 2))
    fixture.component = replace(fixture.component, rows=np.asarray(rows, dtype=np.int32))
    incoming = (
        dict(
            start=0,
            stop=2,
            source_level=1,
            reason="equal_join_scores",
            panels=(rows, alternative),
            unresolved_search=False,
        ),
    )
    component, result = B.refine(fixture, branches=1, incoming=incoming)
    assert_array_equal(component.rows, rows)
    assert result.branch_evaluations == 1 and result.branch_status == "unresolved_budget"
    (unperformed,) = result.release_alternatives
    assert unperformed["panels"] == (rows, alternative) and unperformed["unresolved_search"]
    assert unperformed["reason"] == "unresolved_branch_budget"
    assert result.alternatives == ()
