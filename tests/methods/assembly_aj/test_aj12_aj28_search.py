"""Search decisions on a two-block join with known founder paths."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinInputs
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join.alternatives import observed_plateau_family
from haplotype_reconstruction.science.assembly.join.count_step import count_step, deaths, final_census
from haplotype_reconstruction.science.assembly.join.emissions import EmissionLayout
from haplotype_reconstruction.science.assembly.join.moves import improves
from haplotype_reconstruction.science.assembly.join.proposals import (
    boundary_vote_matrix,
    conditional_fields,
    replacement_candidates,
)
from haplotype_reconstruction.science.assembly.join.search import PanelSearch, _admissible
from haplotype_reconstruction.science.assembly.parameters import JoinParameters
from tests.methods.assembly_aj._builders import viterbi
from tests.methods.assembly_aj.test_aj01_aj04_join_objective import component


PATHS = [(0, 0), (1, 0), (0, 1), (1, 1)]
FOUNDERS = [(0, 0), (1, 1)]


def join_inputs(dosages):
    """Each of two well-separated blocks has a reference and alternate founder."""
    starts = [0, 4, 11]
    blocks = tuple(
        component([[0] * sites, [1] * sites], np.arange(sites) * 10 + 1000 * j + 100, start=j)
        for j, sites in enumerate(np.diff(starts))
    )
    truth = np.repeat(np.array(dosages), np.diff(starts), axis=1)
    gl = np.full((len(dosages), starts[-1], 3), 0.09, dtype=np.float32)
    np.put_along_axis(gl, truth[:, :, None], 2.82, axis=2)
    return JoinInputs(blocks, gl, np.array(starts), np.arange(len(dosages), dtype=np.int64))


def make_search(dosages=((0, 0),) * 6 + ((2, 2),) * 6, *, paths=PATHS, runner=None, linkage=None, quota=2, tied=False):
    beam = [(path, 0.0) for path in paths]
    inputs = join_inputs(dosages)
    if tied:
        # Both homozygotes have the same informative evidence, with a clear margin over the heterozygote.
        law = np.array([1.25, 0.5, 1.25], dtype=np.float32)
        inputs = replace(inputs, gl=np.broadcast_to(law, inputs.gl.shape).copy())
    return PanelSearch(
        inputs,
        beam,
        (lambda quota, overrides: beam) if runner is None else runner,
        config=JoinParameters(paths_per_endpoint=quota, full_scores_per_kind=4),
        count_rule_config=CountRuleParameters(),
        founder_code=criterion.founder_code([len(block.inference) for block in inputs.blocks]),
        linkage=linkage,
        genetic_map=ChromosomeGeneticMap("contig"),
    )


def install_panel(search, paths):
    scores = viterbi(search.layout, paths, search.penalty)
    search.set_panel(paths, scores, float(scores.sum()))


@pytest.mark.method_unit("aj12")
def test_start_scores_distinct_covering_anchors_before_selecting_one():
    linkage_calls = []
    search = make_search(linkage=lambda path: linkage_calls.append(path) or 0.0)
    left, right = [(0, 0), (1, 0)], [(0, 0), (0, 1)]
    totals = [viterbi(search.layout, panel, search.penalty).sum() for panel in (left, right)]
    assert totals[1] > totals[0] + 10
    assert [trial.anchor for trial in search.initialization] == [0, 1]
    # The reference performs independently ordered float64 reductions over at most 12 samples.
    assert_allclose([trial.likelihood for trial in search.initialization], totals, atol=1e-10, rtol=0.0)
    assert search.selected_anchor == 1
    assert search.selected == right
    assert linkage_calls == []


@pytest.mark.method_unit("aj13")
def test_search_restarts_tier_one_after_gain_and_certifies_after_count_stall():
    search = make_search()
    result = search.run()
    assert_array_equal(result.paths, FOUNDERS)
    summary = result.summary
    events = summary.events
    assert "sweep" in events[0] and events[0]["accepted"] is not None
    second_sweep = next(i for i, event in enumerate(events) if event.get("sweep") == 2)
    death = next(i for i, event in enumerate(events) if event.get("stage") == "count_death")
    tier_two = next(i for i, event in enumerate(events) if event.get("tier") == 2)
    saturation = next(i for i, event in enumerate(events) if event.get("stage") == "pool_saturation")
    assert 0 < second_sweep < death < tier_two < saturation
    assert events[second_sweep]["accepted"] is None
    assert events[tier_two]["accepted"] is None
    assert summary.certified and not summary.backstop_reached and not summary.pool_backstop
    assert summary.tier1_sweeps == 2 and summary.tier2_passes == 1 and summary.tier2_accepted == 0


@pytest.mark.method_unit("aj14")
def test_admissibility_keeps_slot_witnesses_and_seed_exemptions():
    old = [(0, 1), (0, 0), (1, 1)]
    shuffled = [(0, 0), (0, 1), (1, 1)]
    assert _admissible(old, old)
    assert not _admissible(old, shuffled)  # (0, 1) would lose every private cell
    assert _admissible(old, shuffled, exempt={1})
    assert not _admissible(FOUNDERS, [(0, 0), (0, 0)])
    assert _admissible(FOUNDERS, [(0, 0), (0, 0)], exempt={1})
    assert improves(-999.99, -1000.0)
    assert not improves(-999.99999999, -1000.0)
    assert not improves(-1000.0, -1000.0)


@pytest.mark.method_unit("aj15")
def test_fixed_painting_proposals_replace_homozygotes_once_and_merge_maxima():
    layout = EmissionLayout(4, [2], [1])
    emission = layout.block(0)
    emission[:, :, 0] = [[3, 1, 0], [5, 2, 1], [-1, 1, 4], [0, 2, 2.5]]
    painted = np.array([[0], [0], [3], [3]], dtype=np.int32)
    local = np.array([0, 1], dtype=np.int64)
    unary, pair = conditional_fields(emission, painted, local, 2, 2)
    expected = np.array(
        [[0.0, (emission[:2, 2] - emission[:2, 0]).sum()],
         [(emission[2:, 0] - emission[2:, 2]).sum(), 0.0]]
    )
    # Ordinary float64 addition of a few sample emissions has negligible reordering drift.
    assert_allclose(unary, expected, atol=1e-10, rtol=0.0)
    assert_allclose(pair, 0.0, atol=1e-10, rtol=0.0)
    edits = replacement_candidates(np.array([[8.0, 3.0], [6.0, 0.0]]), [0, 1])
    edits.merge(replacement_candidates(np.array([[2.0, 5.0], [9.0, 1.0]]), [0, 1]))
    assert [edit for _, edit in edits.ranked(2, reverse=False)] == [("replace", 1, 0), ("replace", 0, 0)]
    votes = boundary_vote_matrix(np.array([[0, 3], [1, 3], [3, 0]], dtype=np.int32), 1, 2)
    assert_array_equal(votes, [[0, 3], [2, 1]])


@pytest.mark.method_unit("aj16")
def test_tier_one_selects_the_exact_score_of_the_recovered_founders():
    search = make_search()
    best, record = search._tier1_sweep(search.selected, search.baseline_scores, search.likelihood)
    assert sorted(best[1]) == FOUNDERS
    assert record["accepted"] is not None and record["sparse_scores"] > 0
    assert any(record["evaluated_by_kind"].values())
    assert best[0] > search.likelihood + 10
    # The independent full recurrence also checks the sweep's sparse exact scores.
    assert_allclose(best[4], viterbi(search.layout, FOUNDERS, search.penalty), atol=1e-10, rtol=0.0)


@pytest.mark.method_unit("aj16")
@pytest.mark.parametrize("reverse", [False, True])
def test_proxy_allowance_retains_a_complete_cut_class(reverse):
    edits = replacement_candidates(np.array([[6.0, 6.0, 2.0]]), [0, 1, 2])
    order = [1, 0] if reverse else [0, 1]
    assert [edit for _, edit in edits.ranked(1, reverse=reverse)] == [("replace", 0, c) for c in order]


@pytest.mark.method_unit("aj20")
def test_certifier_finds_the_clear_best_admissible_bounded_move():
    search = make_search()
    move, record, _ = search.certify(search.selected, search.candidates, 0, True, search.capacity)
    assert sorted(move[3]) == FOUNDERS
    assert 0 < record["exact_scores"] <= record["survivors"] <= record["moves"]
    assert record["accepted"] is not None and record["accepted_likelihood_change"] > 10
    # The certificate must carry the true sample scores of its materialised winning witness.
    assert_allclose(move[4][1], viterbi(search.layout, FOUNDERS, search.penalty), atol=1e-10, rtol=0.0)


@pytest.mark.method_unit("aj21")
def test_pure_path_death_cleans_up_before_testing_a_supported_path():
    search = make_search()
    install_panel(search, [(0, 0), (0, 1), (1, 1)])
    original_likelihood = search.likelihood
    assert deaths(search, search.panel_forwards(search.selected))
    assert search.selected == FOUNDERS
    events = [event for event in search.events if event.get("stage") == "count_death"]
    assert events[0]["pure_mosaic"] and events[0]["deleted"]
    assert not events[1]["pure_mosaic"] and not events[1]["deleted"]
    assert search.count["pure_mosaic_deaths"] == search.count["deaths"] == 1
    # The clean cohort never benefits from the mosaic and the death leaves the join objective unchanged.
    assert_allclose(search.likelihood, original_likelihood, atol=1e-10, rtol=0.0)


@pytest.mark.method_unit("aj22")
@pytest.mark.parametrize("alternate_carriers", [1, 6])
def test_birth_pays_the_path_code_and_reuses_the_exact_evidence(alternate_carriers):
    search = make_search(dosages=((0, 0),) * 6 + ((2, 2),) * alternate_carriers)
    install_panel(search, [(0, 0)])
    panel, base = search.selected, search.baseline_scores
    forwards = search.panel_forwards(panel)
    found, larger, scores, traps = search.counter.birth(panel, [*PATHS, PATHS[-1]], forwards, base)
    assert found["novel"] == 3 and traps == 0
    # The birth's margin is its total gain less the start terms and the founder code of K = 2 (aj30).
    cost = search.code.at(2)
    assert_allclose(found["margin"], found["total_gain"] - len(base) * cost.start - cost.threshold, rtol=1e-9)
    if alternate_carriers == 1:
        # One carrier pays the code (about 21 nats of gain against 9.5 charged: no sample-count requirement), and
        # resampling drops it in about a third of the replicates: the birth is made and flagged ambiguous.
        assert larger == FOUNDERS and found["accepted"] == [1, 1] and found["margin"] > 5
        assert found["ambiguous"] and found["band"][0] < 0.0 < found["band"][1]
    else:
        assert larger == FOUNDERS and found["accepted"] == [1, 1] and found["total_gain"] > 35
        assert not found["ambiguous"]
        # The bound-selected sparse evaluation agrees with the whole-panel recurrence.
        assert_allclose(scores, viterbi(search.layout, FOUNDERS, search.penalty), atol=1e-10, rtol=0.0)
        prior = search.counter.exact_sample_scores
        memo = search.counter._memo
        cached = [entry for key, entry in memo.items() if key != "novelty"]
        assert cached
        again, panel_again, scores_again, _ = search.counter.birth(panel, PATHS, forwards, base)
        assert again["accepted"] == [1, 1] and panel_again == FOUNDERS
        assert search.counter._memo is memo
        assert search.counter.exact_sample_scores == 2 * prior  # The memo retains the logical work counters.
        assert not np.shares_memory(scores_again, scores)
        # Memoized calls copy the exact score array.
        assert_array_equal(scores_again, scores)


@pytest.mark.method_unit("aj23")
def test_pure_mosaic_indicator_refits_each_founder_seed():
    search = make_search(dosages=((0, 0),) * 4 + ((0, 2),) * 8 + ((2, 2),) * 4)
    install_panel(search, FOUNDERS)
    count_step(search, search.panel_forwards(search.selected), pool=[(0, 1)], seeds=True)
    seeds = [event for event in search.events if event.get("stage") == "count_seed"]
    assert search.count["trap_indicators"] == search.count["traps_confirmed"] == 1
    assert search.count["seed_refits"] == 2
    assert [event["seed"] for event in seeds] == [0, 1]
    assert all(event["refit_passes"] >= 1 and event["settled_size"] >= 1 for event in seeds)


@pytest.mark.method_unit("aj23")
def test_a_trap_that_fails_on_its_exact_score_is_reported_and_starts_no_seed_refit(monkeypatch):
    search = make_search(dosages=((0, 0),) * 4 + ((0, 2),) * 8 + ((2, 2),) * 4)
    install_panel(search, FOUNDERS)
    monkeypatch.setattr(search.counter, "_trap_confirmed", lambda *_a: False)
    count_step(search, search.panel_forwards(search.selected), pool=[(0, 1)], seeds=True)
    assert search.count["trap_indicators"] == 1 and search.count["traps_confirmed"] == 0
    assert search.count["seed_refits"] == 0


@pytest.mark.method_unit("aj25")
def test_sweep_limit_stops_without_a_certificate_or_terminal_census():
    search = make_search()
    # Exercise the same safety boundary with one allowed sweep instead of dozens.
    search.sweep_backstop = 1
    summary = search.run().summary
    assert summary.backstop_reached and not summary.certified and not summary.pool_backstop
    assert summary.tier1_sweeps == 1 and summary.tier2_passes == 0
    assert summary.count.final_paths_failing_death_test is None


@pytest.mark.method_unit("aj25")
def test_terminal_census_reports_a_pure_path_without_changing_the_panel():
    search = make_search()
    install_panel(search, [(0, 0), (0, 1), (1, 1)])
    before = list(search.selected)
    assert final_census(search, search.panel_forwards(search.selected)) == 1
    assert search.selected == before


@pytest.mark.method_unit("aj26")
def test_extension_keeps_original_pool_order_and_applies_multiplicity_overrides():
    calls = []

    def runner(quota, overrides):
        calls.append((quota, overrides))
        return [(path, 0.0) for path in [(0, 1), (1, 0), (0, 0), (1, 0)]]

    original = [(0, 0), (0, 1), (1, 1)]
    search = make_search(paths=original, runner=runner)
    panel = [(0, 0), (0, 1)]
    for _ in range(2):
        assert search._extension_pool(4, panel) == [*original, (1, 0)]
    assert calls == [(4, {(0, 0): 8})]
    assert search._extension_pool(2, FOUNDERS) == original


@pytest.mark.method_unit("aj26")
def test_saturation_scores_only_new_pool_paths_on_each_rung():
    def runner(quota, overrides):
        paths = FOUNDERS if quota < 4 else [*FOUNDERS, (0, 1)]
        return [(path, 0.0) for path in paths]

    summary = make_search(paths=FOUNDERS, runner=runner).run().summary
    rungs = [event for event in summary.events if event.get("stage") == "pool_saturation"]
    assert [event["tested_quota"] for event in rungs[:3]] == [4, 8, 16]
    assert [event["new_paths"] for event in rungs[:3]] == [1, 0, 0]
    assert summary.saturation_accepted == 0 and summary.certified


@pytest.mark.method_unit("aj11", "aj27")
def test_likelihood_dominates_linkage_except_inside_its_tie_class():
    search = make_search(linkage=lambda path: 2.0 * path[1])
    items = [((0, 0), 5.0), ((0, 1), 5.0), ((1, 0), 5.5)]
    winner = search.class_winner("test", items, lambda item: item[1], lambda item: item[0],
                                 link=lambda item: search.linkage(item[0]))
    assert winner == items[2]
    winner = search.class_winner("test", items[:2], lambda item: item[1], lambda item: item[0],
                                 link=lambda item: search.linkage(item[0]))
    assert winner == items[1]


@pytest.mark.method_unit("aj27")
def test_symmetric_representative_keeps_full_replay_family_after_smaller_count_prior():
    search = make_search(tied=True)
    options = [FOUNDERS, [(0, 0)], [(1, 1)]]
    values = [viterbi(search.layout, panel, search.penalty).sum() for panel in options]
    chosen = search.prefer_panels("assembly.join_start", options, values, "fixture")
    assert options[chosen] == [(0, 0)]
    family = search.release_families[-1]
    assert family["representative_prior"] == "smaller_K_then_exact_minimum_switches"
    assert family["panels"] == sorted(tuple(panel) for panel in options)
    assert family["minimum_switches"] == [0, None, 0]
    assert family["unresolved_search"]


@pytest.mark.method_unit("aj28")
def test_terminal_plateau_has_no_continuation_if_nominal_is_outside_the_winning_family():
    nominal = ((0, 0), (0, 1))
    equal = ((0, 0), (1, 0))
    weaker = ((0, 0), (1, 1))
    observed = {equal: (-5.0, "t2/1"), weaker: (-6.0, "t2/1")}
    family = observed_plateau_family(nominal, -5.0, observed)
    assert family["panels"] == [nominal, equal]
    assert family["source_passes"] == ["terminal_representative", "t2/1"]
    assert family["status"] == "unresolved_plateau_continuation"
    assert observed_plateau_family(nominal, -5.5, observed) is None


@pytest.mark.method_unit("aj28")
def test_terminal_choice_continues_an_observed_neighbour_without_recertifying_the_predecessor():
    search = make_search(tied=True)
    install_panel(search, [(1, 1)])
    move, record, _ = search.certify(search.selected, search.candidates, 0, True, search.capacity, key="t2/1")
    assert move is None and record["observed_plateau_neighbours"] == 3
    assert search._continue_terminal_family()
    assert search.selected == [(0, 0)]
    assert search.count_steps == 0 and search.count["decisions"] == 0
    move, _, _ = search.certify(search.selected, search.candidates, 0, True, search.capacity, key="t2/2")
    assert move is None
    assert not search._continue_terminal_family()
    assert search.selected == [(0, 0)]
    assert search.release_families[-1]["cycle_excluded_panels"] == [((1, 1),)]
