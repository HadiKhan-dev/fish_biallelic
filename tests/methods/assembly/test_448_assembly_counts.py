"""Count certificates and ambiguity handling on synthetic competing founder panels."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import founder_gate
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import count
from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("refinement:rc10", "refinement:rc12", "refinement:rc13", "aj37")


def _panel(block, haplotypes):
    n = haplotypes.shape[1]
    return PreparedPanel(
        block, block * n, np.arange(block * n + 1, (block + 1) * n + 1), np.ones(n, bool),
        haplotypes, haplotypes, haplotypes.astype(float), np.ones(haplotypes.shape),
    )


def test_coupled_deletion_needs_sequence_certificate():
    # Three paths use three different edges across blocks 0,1, even after replacing
    # the private patch of the third founder by its unique nearest row in block 2.
    common = np.repeat(np.arange(2, dtype=np.int8)[:, None], 40, axis=1)
    last = np.vstack((common, common[1]))
    last[2, 18:22] = 0
    panels = (_panel(0, common), _panel(1, common), _panel(2, last))
    rows = np.array([[0, 0, 0], [1, 1, 1], [0, 1, 2]])
    rho = 2 / (1 + math.exp(6))
    map_step = -100 * math.log1p(-rho) / B.COPYING_RATE
    genetic_map = ChromosomeGeneticMap(
        "synthetic", positions_bp=np.arange(1, 121, dtype=float),
        map_cm=np.repeat(np.arange(3) * map_step, 40),
    )
    h = np.array([1.96, 1, .04], np.float32)
    j = h[::-1]
    evidence = np.empty((601, 120, 3), np.float32)
    evidence[:] = j
    evidence[:240] = h
    evidence[480:600, :40] = h
    evidence[480:600, 98:102] = 1
    evidence[480, 98:100] = h
    evidence[600, :39] = 1
    evidence[600, 39] = h
    # Unique in-block gaps give unambiguous per-sample tie keys for the bootstrap.
    a, b = np.triu_indices(38, k=1)
    evidence[np.arange(600), 1 + a[:600]] = 1
    evidence[np.arange(600), 1 + b[:600]] = 1
    ws = B.workspace(SimpleNamespace(panels=panels, evidence=evidence, genetic_map=genetic_map))
    engine, team = B.engine(ws), B.team()
    gate = founder_gate(panels, genetic_map, evidence)
    cost = criterion.founder_code([2, 2, 3]).at(3, include_start=False)
    assert gate.bound_skips(rows, cost.threshold)
    geometry = RowGeometry.from_panels(panels)
    assert list(count._death_class(engine, rows, team)) == [2]
    scores = engine.per_sample(rows, team)
    shadows = count._unique_death_shadows(engine, geometry, rows, team)
    view = count._CountSamples(ws.count_samples, ws.evidence)
    options, starts = count.option_scores(ws.leaves, ws.offsets, ws.windows.view(2), 2)
    rule, seed = CountRuleParameters(), ["ibd", "deletion"]
    args = (
        ws, rows, scores, options, starts, engine.normalisers(2, team), cost, rule, seed, view, team,
    )
    # The total-only certificate succeeds. The sequence test loses one of the
    # two supporting observations to a sample previously assigned to founder 1.
    assert count._coupled_deletion_bound_excludes(*args)[0]
    direct = criterion.decide(
        view(scores), view(engine.per_sample(rows[:2].copy(), team)), view(shadows[0]), cost,
        kind="deletion", config=rule, seed_key=seed, sample_keys=view.sample_keys,
    )
    assert direct.total.passes and not direct.sequence.passes
    assert not count._coupled_deletion_bound_excludes(*args, shadow_scores=lambda: shadows)[0]
    # A positive point sequence margin concentrated in one sample still cannot
    # exclude ambiguity. Distributed support can, with the identical total bound.
    one = scores.copy()
    one[0] -= 10
    assert not count._coupled_deletion_bound_excludes(*args, shadow_scores=lambda: [one])[0]
    assert count._coupled_deletion_bound_excludes(*args, shadow_scores=lambda: [scores - 1])[0]


def test_gate_complementary_row_orbits_and_identical_copies():
    from haplotype_reconstruction.science.assembly.count_rule.founder_gate import mosaic_evidence_components

    panels = tuple(_panel(b, np.array([[0], [1]], np.int8)) for b in range(4))
    rows = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 1]])
    h = np.array([2.56, .67, .001], np.float32)
    # Four copies of the two-sample cohort: the forward-backward gate (4.52 D06-02) shares responsibility between
    # rows 0 and 2 on the three blocks where they are identical, so one copy (1.87 nats) no longer clears the
    # 2.37-nat threshold; four copies give 7.46 nats, a clear margin for the invariance checks below.
    evidence = np.array([[h] * 4, [h[::-1], np.ones(3), np.ones(3), h]] * 4, np.float32)
    genetic_map = ChromosomeGeneticMap("synthetic", default_rate_cm_per_mb=1.)
    threshold = criterion.founder_code([2] * 4).at(3).threshold
    gate = founder_gate(panels, genetic_map, evidence)
    baseline = gate.panel_evidence(rows)
    assert baseline[0] > threshold
    perm = [1, 0, 2]
    for flip, mirror in [(False, False), (True, False), (False, True), (True, True)]:
        ev = evidence[:, :, ::-1] if flip else evidence
        candidate = 1 - rows[perm] if flip else rows[perm]
        if mirror:
            candidate, ev = candidate[:, ::-1], ev[:, ::-1]
        gate = founder_gate(panels, genetic_map, np.ascontiguousarray(ev))
        assert gate.admits(candidate, 1, "join_birth", threshold)
        np.testing.assert_allclose(gate.panel_evidence(candidate), baseline[perm], atol=1e-8, rtol=1e-8)

    def evaluate(coded, tested):
        return mosaic_evidence_components(
            evidence, np.arange(4), np.ones(4, bool), np.zeros(4, bool), np.array([0., 1e-6, 1e-6, 1e-6]),
            coded, np.array(tested), rows[1:], False, 1e-15, 1,
        )[0]

    # An isolated complementary pair has two distinct minimizing orientations.
    values = evaluate(rows[:2], [0, 1])
    np.testing.assert_allclose(evaluate(rows[[1, 0]], [1, 0]), values, atol=1e-8, rtol=1e-8)
    twins = rows[[0, 0, 1]]
    values = evaluate(twins, [0, 1])
    np.testing.assert_allclose(values[0], values[1], atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(evaluate(twins, [1]), values[:1], atol=1e-8, rtol=1e-8)


def test_report_overflowing_nonrepresentative_death_reference():
    from tests.methods.refinement.test_446_k3_refinement import _StubEngine

    # Row 1 has two nearest replacements in each block, the others only one.
    leaves = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]], np.int8)
    geometry = RowGeometry([leaves, leaves])
    rows = np.array([[0, 0], [1, 1], [2, 2]])
    engine = _StubEngine(lambda p: np.full(6, 0. if len(p) == 2 else (8. if 0 not in p else 6.)), samples=6)
    view = count._CountSamples(None, None)
    decision, _, _, detail = count._symmetric_decision(
        engine, geometry, rows, np.full(6, 10.), np.zeros(6), B.team(),
        criterion.founder_code([3, 3]), CountRuleParameters(bootstrap_resamples=32, shadow_combinations=1),
        ["tie"], "deletion", view,
    )
    assert decision.accept_larger and detail["sequence_founder"] == 0
    assert detail["count_unverified"]
    report, = count._verification_records([dict(detail, candidate=0)], "deletion", "r1", 3)
    assert report["scope"]["founder"] == 1 and report["domain_size"] == 4
    assert report["evaluated"] == 1 and report["panels"] == ()
    guard, = count._verification_records(
        [dict(candidate=0, guard_founders=3, guard_shadow=detail)], "deletion", "r1", 4,
    )
    assert guard["scope"]["kind"] == "deletion_guard" and guard["scope"]["founders"] == 3


def test_private_latent_copies_share_without_reusing_different_roles():
    from haplotype_reconstruction.science.assembly.count_rule.founder_gate import mosaic_evidence_components

    calls = np.array([[0, 0, 0, -2], [0, 0, 0, -3], [1, 1, 1, 1]], np.int16)
    other = np.array([[0, 0, 0, 1], [1, 1, 1, 1]], np.int16)
    h = np.array([2.56, .67, .001], np.float32)
    evidence = np.array([[h] * 4, [h[::-1], np.ones(3), np.ones(3), h]], np.float32)

    def evaluate(rows, alternatives, tested=(0, 1)):
        return mosaic_evidence_components(
            evidence, np.arange(4), np.ones(4, bool), np.any(rows < 0, axis=0), np.array([0., 1e-6, 1e-6, 1e-6]),
            rows, np.array(tested), alternatives, False, 1e-15, 1,
        )[0]

    tol = dict(atol=1e-8, rtol=1e-8)  # Log evidence tolerance absorbs libm rounding.
    score = evaluate(calls, other)
    assert score.min() > .5
    np.testing.assert_allclose(score[0], score[1], **tol)
    renamed = calls.copy()
    renamed[:2, 3] = [-7, -21]
    np.testing.assert_allclose(evaluate(renamed[[1, 0, 2]], other, (1,)), score[:1], **tol)
    # An alternative that shares one of the unknowns distinguishes the two.
    other[0, 3] = -2
    linked = evaluate(calls, other)
    other[0, 3] = -7
    np.testing.assert_allclose(evaluate(renamed[[1, 0, 2]], other, (1, 0)), linked, **tol)


def test_tied_batch_guard_compares_each_target_before_continuation(monkeypatch):
    from tests.methods.refinement.test_446_k3_refinement import _disable_option_bounds, _make_panels, _StubEngine

    n = 20
    _disable_option_bounds(monkeypatch, n)
    geom = RowGeometry.from_panels(_make_panels(2, 8, seed=44702))
    code = criterion.founder_code([8, 8])
    cost = code.at(5, include_start=False).threshold
    true4 = {(i, i) for i in range(4)}
    weak = (4, 4)
    rows = np.array([(i, i) for i in range(5)] + [(i, i + 1) for i in range(3)])

    def score(panel):
        present = set(map(tuple, panel))
        total = 5000. * len(present & true4) if len(panel) != 4 else 20000.
        if weak in present and len(panel) >= 5:
            total += 1.6 * cost
        return np.full(n, (total - (2 * cost if len(panel) >= 6 else 0.)) / n)

    class Gate:
        def bound_skips(self, panel, threshold):
            return False

        def carrier_evidence(self, panel, row, target):
            if len(panel) != 5 or len(target) != 4:
                return 100.
            # The two possible aggregate values straddle the same C5 threshold.
            n_absent = len(count._absent_rows(panel, target))
            return (cost + (1e-5 if weak not in set(map(tuple, target)) else -1e-5)) / n_absent

    decisions = []
    for start in (rows, rows[::-1].copy()):
        engine = _StubEngine(score, samples=n, blocks=2, rows_per_block=8, gallop_start=2)
        result = count.count_pass(
            engine, geom, start, code, CountRuleParameters(bootstrap_resamples=32, shadow_combinations=8),
            B.team(), ["veto"], gate=Gate(), record_hidden_failures=False,
        )
        step = next(d for d in result.decisions if d.founders == 6 and d.shadow_alternatives)
        comparisons = [item for item in step.shadow_alternatives if item.get("guard_shadow")]
        assert {s["guard_decision"]["accept_larger"] for s in comparisons} == {False, True}
        assert len({item["guard_fit"] for item in comparisons}) == 1
        assert step.continuation_key is not None and step.ambiguous_k
        assert all(len(panel) != 4 or weak in panel for panel in step.unresolved_panels)
        decisions.append((step.selected, step.unresolved_panels, result.rows.tolist()))
    assert decisions[0] == decisions[1]
