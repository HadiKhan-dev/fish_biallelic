"""Component orchestration, sweep resumption and verified polish moves."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import ComponentRefinement, CountDecisionRecord
from haplotype_reconstruction.science.assembly.refinement import costs
from haplotype_reconstruction.science.assembly.refinement.run import macro_context
from haplotype_reconstruction.stages.assembly import records
from haplotype_reconstruction.stages.assembly.refinement import _gather_level
from tests.methods.refinement import _builders as B


def known_paths(start=None, *, blocks=4, sites=4):
    truth = np.repeat([[0], [1]], blocks * sites, axis=1).astype(np.int8)
    carriers = np.repeat(np.arange(2), 3)
    labels = np.broadcast_to(carriers[:, None, None], (len(carriers), 2, blocks)).copy()
    return B.make_component(
        85, founders=2, blocks=blocks, sites=sites, samples=len(carriers), labels=labels, truth=truth, start_rows=start
    )


def independent_scores(fixture, rows):
    return B.reference_scores(fixture.panels, fixture.evidence, fixture.genetic_map, rows)


@pytest.mark.method_unit("rc18")
def test_component_window_stop_restores_inputs_and_keeps_unperformed_search_separate():
    fixture = known_paths([[0, 0, 0, 0], [1, 0, 1, 1]])
    incoming = dict(
        start=0,
        stop=2,
        source_level=1,
        reason="tied_join",
        status="same_k_tie",
        panels=(((0, 0), (1, 1)), ((0, 1), (1, 0))),
    )
    edge = replace(fixture.component, start=0, stop=1, rows=fixture.component.rows[:, :1])
    assert macro_context(fixture.component, (edge,)) is None
    component, result = B.refine(fixture, work=1, incoming=(incoming,))
    assert result.reason == "window_work_bound" and not result.changed
    assert_array_equal(component.rows, fixture.component.rows)
    assert result.decisions == result.fits == ()
    preserved, stop = result.release_alternatives
    assert preserved == incoming
    assert stop["source_level"] == 3 and stop["status"] == "unperformed_window_search"
    assert stop["unresolved_search"] and not stop["panels"]
    assert result.window_stop.domain.complete_conditional_domain
    assert not result.window_stop.domain.evaluated


@pytest.mark.method_unit("rc19")
@pytest.mark.method_unit("rs14")
def test_polish_of_decided_panel_runs_only_forward_and_leaves_the_count_calls_untouched():
    fixture = known_paths(blocks=2, sites=2)
    scoped = B.MemoryRecords()
    component, result = B.refine(fixture, records=scoped, polish=True)
    assert_array_equal(component.rows, fixture.component.rows)
    assert result.decisions == () and result.founders_before == result.founders == 2
    fit, polish = result.fits
    assert (fit.label, polish.label) == ("start", "polish")
    assert fit.F_rev is not None and polish.F_rev is None
    assert result.polish["starts"] == 1 and result.polish["fits"] == ("polish",)
    assert not result.polish["changed"] and not result.polish["count_reevaluated"]
    (sweep,) = [value["entry"] for name, value in scoped.store.items() if name.endswith("/polish.fwd.sweep0")]
    assert sweep.accepted == 0
    assert sweep.proposals["escape"]["windows"] > 0
    assert sweep.proposals["long"]["windows"] > 0
    assert sweep.proposals.get("bridge") is None
    # The independent ordered-state dynamic programme is at float32 input precision.
    assert_allclose(result.F, independent_scores(fixture, component.rows).sum(), atol=2e-5, rtol=0.0)


@pytest.mark.method_unit("rc20")
def test_level_census_uses_component_records_in_genomic_order_and_admission_is_dimension_based():
    fixture = known_paths()
    settings = B.settings(fixture)
    left = replace(fixture.component, start=0, stop=1, rows=fixture.component.rows[:, :1])
    right = replace(fixture.component, start=1, stop=4, rows=fixture.component.rows[:, 1:])
    small = costs.component_work(6, fixture.panels[0].sites, left.founders)
    large = costs.component_work(6, sum(item.sites for item in fixture.panels[1:]), right.founders)
    assert small == 192 and large == 576
    assert costs.component_work(6, 12, 4) == 8 * large
    scoped = B.MemoryRecords()
    results = [
        (left, ComponentRefinement(0, 0, 1, False, "single_block_or_founder", 2, 2)),
        (right, ComponentRefinement(1, 1, 4, False, None, 2, 2)),
    ]
    level = _gather_level(settings, results, scoped, perf_counter())
    assert tuple((item.start, item.stop) for item in level.components) == ((0, 1), (1, 4))
    assert level.summary["components"] == 2 and level.summary["fits"] == 0
    assert scoped.load("level")["work_counters"] == level.summary["work_counters"]


@pytest.mark.method_unit("rc21")
def test_typed_component_roundtrip_and_derivation_depend_on_ordered_macro_alphabet():
    fixture = known_paths()
    settings = B.settings(fixture)
    context = ([(1, 3)], [np.array([[0, 0], [1, 1]], dtype=np.int64)])
    ident = records.component_derivation("parent-a", fixture.component, level=3, context=context, parameters=settings)
    reversed_context = (context[0], [context[1][0][::-1].copy()])
    assert ident != records.component_derivation(
        "parent-a", fixture.component, level=3, context=reversed_context, parameters=settings
    )
    assert ident != records.component_derivation(
        "parent-b", fixture.component, level=3, context=context, parameters=settings
    )
    _, result = B.refine(fixture, work=1)
    restored = records.decode_refinement(records.encode_refinement(result))
    assert restored.reason == result.reason
    assert restored.window_stop.domain == result.window_stop.domain
    assert restored.work_counters == result.work_counters
    # A stored refinement with count decisions decodes at the record's current schema (4.36: schema 3).
    decision = CountDecisionRecord("deletion", "r1", 2, False, True, False, margin=1.5, band=(0.0, 1.0))
    with_decision = replace(result, decisions=(decision,))
    assert records.decode_refinement(records.encode_refinement(with_decision)).decisions == (decision,)


@pytest.mark.method_unit("rs11")
def test_fixed_count_resumes_after_saved_first_move_then_confirms_zero_move_sweep():
    fixture = known_paths([[0, 0, 0], [1, 0, 1]], blocks=3, sites=2)
    rows = fixture.component.rows.astype(np.int64)
    memory = B.MemoryRecords()
    workspace = B.workspace(fixture)
    budget = B.team()
    first = B.engine(workspace, records=memory, sweep_limit=1).converge(rows, "repair", budget)
    assert not first.summary.converged
    assert first.summary.F - first.summary.F0 > 10
    # The checkpoint contains only complete sweep records, as after an interrupted search.
    interrupted = B.MemoryRecords({key: value for key, value in memory.store.items() if key.endswith(".sweep0")})
    final = B.engine(workspace, records=interrupted).converge(rows, "repair", budget)
    assert final.summary.converged and final.summary.sweeps == 2
    assert_array_equal(final.rows, [[0, 0, 0], [1, 1, 1]])
    for direction in ("fwd", "rev"):
        record = interrupted.load(f"repair.{direction}.done")["record"]
        assert record["resumed_sweeps"] == 1
        accepted, zero = record["history"]
        assert accepted.reverse != zero.reverse and accepted.accepted > 0 and zero.accepted == 0
        # This compares a sum of local predicted deltas with two full rescans.
        assert_allclose(accepted.dF, accepted.dF_accounted, atol=2e-5, rtol=0.0)
        assert_allclose(zero.dF, 0.0, atol=1e-10, rtol=0.0)


@pytest.mark.method_unit("rs12")
def test_fixed_count_keeps_best_of_both_directions_in_canonical_founder_order():
    fixture = known_paths([[1, 1, 1, 1], [0, 0, 0, 0]])
    memory = B.MemoryRecords()
    engine = B.engine(B.workspace(fixture), records=memory)
    budget = B.team()
    rows = fixture.component.rows.astype(np.int64)
    chosen = engine.converge(rows, "start", budget)
    canonical = [[0, 0, 0, 0], [1, 1, 1, 1]]
    assert_array_equal(chosen.rows, canonical)
    assert chosen.summary.converged and not chosen.summary.tied_panels
    assert (chosen.summary.F_fwd, chosen.summary.F_rev) == pytest.approx(
        [independent_scores(fixture, canonical).sum()] * 2, abs=2e-5, rel=0.0
    )  # float32 emissions in both direction scores
    assert engine.minimum_switches(chosen.rows, budget) == 0
    assert engine.converge(rows, "start", budget) is chosen and engine.reused_fits == 1


@pytest.mark.method_unit("rs15")
def test_beam_escape_maps_the_improving_focal_back_to_current_labels_and_checks_full_gain():
    fixture = known_paths([[1, 0, 1, 1], [0, 0, 0, 0]])
    engine = B.engine(B.workspace(fixture), polish=True)
    budget = B.team()
    rows = fixture.component.rows.astype(np.int64)
    start = engine.per_sample(rows, budget).sum()
    found, scores, gain, report, fine = engine.beam_escape(rows, start, budget, False)
    assert_array_equal(found, [[1, 1, 1, 1], [0, 0, 0, 0]])
    assert report["accepted"] >= 1 and any(focal == 0 for _, _, focal, _ in fine)
    expected = independent_scores(fixture, found)
    assert expected.sum() - start > 10
    # Site scoring uses the fixture's stored float32 likelihoods in the same evidence mask.
    assert_allclose(scores, expected, atol=2e-5, rtol=0.0)
    assert_allclose(gain, expected.sum() - start, atol=2e-5, rtol=0.0)


@pytest.mark.method_unit("rs16")
@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("reuse", [False, True])
def test_context_free_long_repair_guards_only_the_acceptance_pass(monkeypatch, step, reuse):
    from haplotype_reconstruction.science.assembly.refinement import fit

    fixture = known_paths([[0] * 7, [1, 0, 0, 0, 0, 0, 1]], blocks=7)
    engine = B.engine(B.workspace(fixture, message_step=step), polish=True)
    budget = B.team()
    rows = fixture.component.rows.astype(np.int64)
    start = engine.per_sample(rows, budget).sum()
    plain = engine._full_messages(rows, False, budget)
    passes = []
    accept = fit.accept_pass

    def observe(orientation, panel, bwd, bcnt, bscale, props, win, guarded, team, **kwargs):
        passes.append((guarded, bcnt is not None, kwargs["start_fcnt"] is not None))
        return accept(orientation, panel, bwd, bcnt, bscale, props, win, guarded, team, **kwargs)

    monkeypatch.setattr(fit, "accept_pass", observe)
    result, _, _, _ = engine.long_repair(
        rows, start, budget, False, canonical_messages=(lambda: plain) if reuse else None
    )
    assert passes == [(True, True, True)]
    assert_array_equal(result, [[0] * 7, [1] * 7])
    assert not engine.guarded and plain[0].counts is None and plain[1].counts is None
    engine.beam_escape(rows, start, budget, False, canonical_messages=lambda: plain)
    assert passes[1:] == [(False, False, False)]


@pytest.mark.method_unit("rs16")
def test_long_repair_enumerates_private_corrections_and_selects_the_exact_gain_winner():
    # Use a 5-block changed span (> long_correction=4) so symmetric private-correction windows
    # strictly subdivide [c0, c1) without leaking past the changed span boundary.
    fixture = known_paths([[0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 1]], blocks=7)
    engine = B.engine(B.workspace(fixture), polish=True)
    budget = B.team()
    rows = fixture.component.rows.astype(np.int64)
    start = engine.per_sample(rows, budget).sum()
    found, scores, gain, report = engine.long_repair(rows, start, budget, False)
    assert_array_equal(found, [[0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]])
    assert report["candidates"] > report["offers"] >= 1 and report["accepted"] >= 1
    expected = independent_scores(fixture, found).sum() - independent_scores(fixture, rows).sum()
    assert expected > 10
    # Gains sum exact per-site score differences, with float32 input precision.
    assert_allclose([gain, scores.sum() - start], expected, atol=2e-5, rtol=0.0)


@pytest.mark.method_unit("rs17")
def test_bridge_combines_the_best_precursor_and_suffix_exchange_by_full_score():
    fixture = known_paths([[0, 0, 1, 1], [1, 0, 0, 0]])
    engine = B.engine(B.workspace(fixture), polish=True)
    budget = B.team()
    rows = fixture.component.rows.astype(np.int64)
    precursor = (0, 4, 1, np.array([1, 1, 0, 0], dtype=np.int64))
    found, predicted, report = engine.bridge(rows, [precursor], budget, convention=False)
    assert_array_equal(found, [[0, 0, 0, 0], [1, 1, 1, 1]])
    assert report["cut"] == 2 and report["pair"] == [0, 1]
    assert report["windows"] == 1 and report["exchanges_evaluated"] == 3
    private = rows.copy()
    private[1] = precursor[-1]
    candidates = []
    for cut in (1, 2, 3):
        panel = private.copy()
        panel[:, cut:] = panel[::-1, cut:]
        candidates.append(independent_scores(fixture, panel).sum())
    assert candidates[1] - max(candidates[0], candidates[2]) > 10
    expected = candidates[1] - independent_scores(fixture, rows).sum()
    assert expected > 10
    # The local bridge sum and independent full scan may add float32-derived terms in different orders.
    assert_allclose(predicted, expected, atol=2e-5, rtol=0.0)
