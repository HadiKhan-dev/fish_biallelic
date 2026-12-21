"""Exact sparse shadow scoring against full-panel Viterbi, including streaming evidence."""
import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.count_rule.shadow_family import _bounded_shadow_subset
from haplotype_reconstruction.science.assembly.refinement import count
from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc08", "rc09")


@pytest.mark.parametrize("resident", [True, False])
@pytest.mark.parametrize("founders,blocks", [(3, 1), (4, 9), (8, 14), (30, 5), (5, 15)])
def test_bounded_subset_preserves_scores_and_order(founders, blocks, resident, monkeypatch):
    syn = B.make_component(
        454 + blocks, founders=founders, blocks=blocks, sites=8, samples=7, uncalled=0.16,
        not_kept=0.2, missing=0.23, extra_rows=1,
    )
    ws = B.workspace(syn, resident=resident, capacity=None if resident else 3)
    eng = B.engine(ws)
    team = B.team(1)
    # At 15 blocks, keep the leading, intervening and trailing regions fixed.
    variable = {2, 5, 10, 12} if blocks == 15 else set(range(blocks))
    choices = tuple(
        (i, (i + 1) % founders, founders) if b in variable and (b + i) % 3 == 0 else (i,)
        for i in range(founders) for b in range(blocks)
    )
    paths = _bounded_shadow_subset(choices, tuple(p[0] for p in choices), 19, reverse=False)
    assert len(paths) > 1
    shape = (founders, blocks)
    reference = np.array([eng.per_sample(np.asarray(p).reshape(shape), team) for p in paths])
    cache = count._RoundScoreCache()
    for members in (paths, paths, paths[::-1], paths[::2]):
        if len(members) <= 1:
            continue
        scores = count._bounded_family_scores(eng, choices, members, shape, team, cache)
        expected = reference[[paths.index(p) for p in members]]
        # Meet-in-the-middle reverses accumulation on the suffix only.
        np.testing.assert_allclose(scores, expected, atol=1e-9, rtol=1e-9)
    monkeypatch.setattr(count, "FAMILY_BYTES", 1)
    assert count._bounded_family_scores(eng, choices, paths, shape, team) is None


@pytest.mark.method_unit("rc12")
@pytest.mark.parametrize("reverse", [False, True])
def test_overflow_preserves_death_class_and_ambiguity(reverse, monkeypatch):
    from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
    from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
    from tests.methods.refinement.test_count_replays import code, count_fixture, count_inputs

    fixture = count_fixture(copies=[7, 7, 5])
    engine, _, rows, team = count_inputs(fixture)
    geometry = RowGeometry.from_panels(fixture.panels, reverse=reverse)
    args = (
        engine, geometry, rows, engine.per_sample(rows, team), engine.per_sample(rows[:2], team),
        team, code(fixture), CountRuleParameters(shadow_combinations=2), ["overflow", 7], "deletion",
        count._CountSamples(engine.workspace.count_samples),
    )
    used = []
    score = count._bounded_family_scores

    def traced(*a, **kw):
        result = score(*a, **kw)
        used.append(result is not None)
        return result

    monkeypatch.setattr(count, "_bounded_family_scores", traced)
    fast, _, _, detail = count._symmetric_decision(*args)
    assert any(used)
    used.clear()
    assert detail["evaluated"] == 2 and detail["count_unverified"]
    monkeypatch.setattr(count, "FAMILY_BYTES", 1)
    direct, _, _, expected = count._symmetric_decision(*args)
    assert used and not any(used)
    assert (fast.accept_larger, fast.ambiguous) == (direct.accept_larger, direct.ambiguous)
    for key in ("verdicts", "unresolved", "death_class", "complete", "evaluated", "count_unverified"):
        assert detail[key] == expected[key]
    # A reversed suffix changes the addition order of the same per-site log terms.
    np.testing.assert_allclose(fast.band, direct.band, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(detail["sequence_margins"], expected["sequence_margins"], atol=1e-9, rtol=1e-9)
