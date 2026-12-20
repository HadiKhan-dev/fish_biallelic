"""Bank admission, comparisons across starts, and conservative local releases."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.selection import PathFit, PathRelease, SearchOutcome
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.selection import bank, rounds
from haplotype_reconstruction.science.selection.objective import ContextFounders
from haplotype_reconstruction.science.selection.parameters import CandidateBankParameters, PathReleaseParameters, SelectionParameters
from haplotype_reconstruction.science.shared.copying_model import _unknown_count
from haplotype_reconstruction.science.selection.release import release
from haplotype_reconstruction.stages.selection.records import SelectionRecords
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from tests.methods.selection import _builders as builders


def _outcome(rows, score=0.0, probability=None):
    panel = np.asarray(rows, dtype=np.int64)
    frequencies = np.full(len(panel), 1 / len(panel))
    probability = np.where(panel == 0, 0.05, 0.95) if probability is None else np.asarray(probability)
    fit = PathFit(panel, frequencies, probability, None, score, score, True, "conditional_fixed_point")
    return SearchOutcome(fit=fit, selection_objective=score, trace=(), search_start="start", round_backstop=False,
                         context_founders=None, free_rows=len(panel), input_key="", work=())


def _ref_evidence(n, sites=8):
    gl = np.broadcast_to([0.995, 0.004, 0.001], (n, sites, 3)).copy()
    return gl, np.ones(gl.shape[:2], dtype=bool)


def _task(panel):
    length = panel.shape[1]
    return rounds.BlockTask(index=0, block=7, site_start=0, positions=np.arange(length) * 1000 + 1,
                            kept=np.ones(length, dtype=bool), columns=np.arange(length),
                            intervals=np.full(length - 1, 0.01), latent=panel, proposals=(), founders=None,
                            incumbent=None, incumbent_release=None, memo=None, keep_memo=True)


@pytest.mark.method_unit("ls14")
def test_best_outcome_keeps_distinct_complete_ties_of_the_preferred_count():
    first = _outcome([[0, 0, 0]], -4.0)
    second = _outcome([[0, 0, 1]], -4.001)
    more_rows = _outcome([[0, 0, 0], [1, 1, 1]], -3.999)
    separate = _outcome([[1, 0, 0]], -4.04)
    candidates = (second, first, more_rows, separate, first)
    ties = TieCounter()
    winner, alternatives = rounds._best_outcome(candidates, 0.01, ties, reverse=False)
    assert winner is first
    assert [item.fit.panel.tolist() for item in alternatives] == [[[0, 0, 0]], [[0, 0, 1]]]
    mirror, alternatives = rounds._best_outcome(candidates, 0.01, ties, reverse=True)
    assert mirror is second
    assert {item.fit.panel.tobytes() for item in alternatives} == {first.fit.panel.tobytes(), second.fit.panel.tobytes()}
    assert ties.record().entries[0].inside_tie == 2


@pytest.mark.method_unit("ls15", "ls21")
@pytest.mark.parametrize("previous_rescue", [0, 1])
def test_round_retains_incumbent_and_only_reuses_evidence_only_release(previous_rescue):
    gl, observed = _ref_evidence(4)
    task = _task(np.zeros((1, gl.shape[1]), dtype=np.int64))
    config = (SelectionParameters(), DiscoveryParameters(), 3.0, 0.01)  # the last: a fixture unexplained copy's mass
    first = rounds.select_block(task, gl, observed, config, reverse=False)
    assert_array_equal(first.release.calls, task.latent)
    assert_array_equal(first.release.supporters, np.full(task.latent.shape, 4))
    previous = replace(first.release, context_cells=previous_rescue)
    follow = replace(task, incumbent=first.outcome, incumbent_release=previous, memo=first.memo)
    next_round = rounds.select_block(follow, gl, observed, config, reverse=False)
    assert next_round.summary.incumbent_retained
    assert next_round.outcome is first.outcome
    assert next_round.summary.release_reused == (previous_rescue == 0)
    assert (next_round.release is previous) == (previous_rescue == 0)
    assert next_round.release.context_cells == 0
    assert_array_equal(next_round.release.calls, first.release.calls)


@pytest.mark.method_unit("ls16")
def test_initial_bank_deduplicates_rows_but_keeps_distinct_start_mass():
    a, b = [0, 0, 1], [1, 0, 1]
    gl, observed = _ref_evidence(4, 3)
    start = np.array([a, b, a])
    starts, rows, summary = bank.candidate_bank(
        gl, observed, start, (), DiscoveryParameters(), CandidateBankParameters(), reverse=False, bin_reset=1e-4,
        alternatives=(start[::-1], np.array([b, a, b])), unknown_mass=0.01,
    )
    assert len(starts) == 2 and summary is None
    assert {int((panel == a).all(axis=1).sum()) for panel in starts} == {1, 2}
    assert_array_equal(rows, [a, b])


@pytest.mark.method_unit("ls17")
def test_partial_proposal_uses_all_closest_donors_and_drops_overflowing_combinations():
    latent = np.array([[0, 0, 0], [1, 1, 1]])
    proposal = np.array([[0, 1, -1], [1, 0, 0], [-1, -1, -1]])
    generous, rows, missing, overflow = bank.complete_proposals(latent, (proposal,), 2)
    assert (missing, overflow) == (4, 0)
    assert len(generous) == 3
    assert {tuple(source[0]) for source in generous[1:]} == {(0, 1, 0), (0, 1, 1)}
    tight, tight_rows, _, overflow = bank.complete_proposals(latent, (proposal,), 1)
    assert overflow == 1 and len(tight) == 2
    # D04-24: retains variant_cap=1 deterministic completion instead of stripping partial rows to [[1, 0, 0]].
    assert len(tight[1]) == 2 and [1, 0, 0] in tight[1].tolist()
    assert tuple(tight[1][0]) in {(0, 1, 0), (0, 1, 1)}
    assert_array_equal(rows, tight_rows)


@pytest.mark.method_unit("ls18")
def test_bank_uses_each_releases_own_latent_row_and_deduplicates_complete_starts(monkeypatch):
    gl, observed = _ref_evidence(4, 3)
    own = np.array([[0, 0, 0]])
    latent = np.array([[1, 0, 1]])
    called = np.array([[-1, 1, -1]])
    chosen = [SimpleNamespace(haplotypes=np.array([[1, 1, 0]]))]
    monkeypatch.setattr(bank, "_bank_search", lambda *args, **kwargs: (chosen, ((called, latent), (called, latent)), "BIC"))
    starts, rows, summary = bank.candidate_bank(
        gl, observed, own, (called,), DiscoveryParameters(), CandidateBankParameters(), reverse=False, bin_reset=1e-4,
        unknown_mass=0.01,  # a fixture mass
    )
    assert summary == "BIC"
    assert len(starts) == 1
    assert_array_equal(starts[0], [[1, 1, 1]])
    assert_array_equal(rows, [[0, 0, 0], [1, 1, 0], [1, 1, 1]])


@pytest.mark.method_unit("ls18")
# Seeds whose fixed-K refits include a four-founder panel that fits better than the truth (NLL lower by 4.6 and 13.6);
# on other seeds the bank also selects the truth, but no scored panel out-fits it.
@pytest.mark.parametrize("seed", [0, 10])
def test_bank_ranks_by_the_marginal_score_not_the_fit_and_scores_each_panel_once(monkeypatch, seed):
    """The bank's choice on a simulated two-founder block is the panel with the best marginal-likelihood score among
    everything it scored, the true panel; the best-fitting (lowest NLL) scored panel holds more founders and loses on
    the score, so a ranking by the fit (the old max-path NLL or a weak BIC charge) would choose differently. Proposals
    re-encounter panels; each panel key is scored once."""
    data = builders.simulate_block(np.random.default_rng(seed), n=20, length=16, k=2, depth=3.0)
    truth = data["founders"]
    near = truth[0].copy()
    near[3] ^= 1
    overfit = np.vstack([truth, near, 1 - truth[1]])
    seen = []
    real = bank.score_solutions

    def spy(workspace, solutions, active, tie_masks=None):
        scores = real(workspace, solutions, active, tie_masks)
        seen.extend(scores)
        return scores

    monkeypatch.setattr(bank, "score_solutions", spy)
    selected, _starts, summary = bank._bank_search(
        data["gl"], data["observed"], truth, (truth[:1], overfit, overfit), DiscoveryParameters(),
        CandidateBankParameters(), reverse=False, bin_reset=1e-3, intervals=np.full(truth.shape[1] - 1, 0.01),
        unknown_mass=0.01,  # a fixture mass
    )
    keys = [score.solution.key for score in seen]
    assert len(keys) == len(set(keys)) == summary.scored
    best = max(seen, key=lambda score: score.log_score)
    assert [solution.key for solution in selected] == [best.solution.key]
    assert_array_equal(np.unique(selected[0].haplotypes, axis=0), truth)
    tightest = min(seen, key=lambda score: score.solution.nll)
    assert tightest.solution.k > selected[0].k
    assert tightest.solution.nll < selected[0].nll
    # Scores are float sums; the margin is many nats, far above any rounding difference.
    assert best.log_score - tightest.log_score > 1.0


@pytest.mark.method_unit("ls18")
def test_bank_nested_classes_include_score_peers_before_training_score_and_count():
    def entry(key, k, score, nll):
        return SimpleNamespace(solution=SimpleNamespace(k=k, key=key, nll=nll), score=score)

    items = [entry(b"c", 2, 0.004, 3.0), entry(b"b", 1, 0.007, 3.003),
             entry(b"a", 1, 0.0, 3.0), entry(b"d", 1, 0.032, 0.0)]
    levels = ((lambda item: item.score, 0.01, 0.0), (lambda item: item.solution.nll, 0.01, 0.0))
    kept = bank.nested_tie_set(items, levels, kind="ls.bank.marginal", reverse=True)
    assert [item.solution.key for item in kept] == [b"a", b"b"]


@pytest.mark.method_unit("ls19")
def test_bank_neighbours_visit_drops_then_additions_then_closest_replacements():
    first, last, extra = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 1]])
    panel = np.stack([first, last])
    neighbours = bank._neighbours(panel, np.stack([first, extra, last]))
    assert len(neighbours) == 5
    assert_array_equal(neighbours[0], last[None])
    assert_array_equal(neighbours[1], first[None])
    assert_array_equal(neighbours[2], np.stack([first, last, extra]))
    assert_array_equal(neighbours[3], np.stack([extra, last]))
    assert_array_equal(neighbours[4], np.stack([first, extra]))


@pytest.mark.method_unit("ls20")
@pytest.mark.parametrize(("room", "expected"), [(1, []), (2, [b"b", b"c"]), (3, [b"b", b"c", b"d"])])
def test_bank_score_cap_admits_whole_overlapping_endpoint_families(room, expected):
    keys = [b"a", b"b", b"c", b"d"]
    solutions = [SimpleNamespace(key=key, nll=float(index)) for index, key in enumerate(keys)]
    added, limited = bank._admit_endpoint_families(
        solutions, [[b"a", b"b"], [b"b", b"c"], [b"d"]], {b"a"}, room, BlockQuanta.floors(), reverse=False
    )
    assert [entry.key for entry in added] == expected
    assert limited == (room < 3)


@pytest.mark.method_unit("ls22")
def test_context_rescue_only_promotes_eligible_witnessed_alleles():
    gl, observed = _ref_evidence(1)
    gl[0, 4] = [0.38, 0.24, 0.38]  # evidence gives this allele no confidence advantage
    prepared = builders.prepared(gl, observed, np.full(gl.shape[1] - 1, 0.01))
    fit = _outcome(np.zeros((1, gl.shape[1]), dtype=int)).fit
    context = ContextFounders(fit.panel)
    witnesses = np.zeros_like(fit.panel, dtype=bool)
    witnesses[0, [1, 4]] = True
    params = PathReleaseParameters(min_supporters=2)
    unsupported = release(fit, prepared, params)
    rescued = release(fit, prepared, params, context=context, witness=witnesses)
    assert_array_equal(unsupported.calls, np.full_like(fit.panel, -1))
    assert_array_equal(rescued.calls, [[-1, 0, -1, -1, -1, -1, -1, -1]])
    assert rescued.context_cells == 1


@pytest.mark.method_unit("ls23")
def test_unknown_slots_use_banded_map_and_keep_two_for_a_sample_without_depth():
    assert _unknown_count(0.325, 0.34, 0.335, 0.05)[:2] == (0, 1)
    assert _unknown_count(0.10, 0.44, 0.46, 0.05)[:2] == (1, 2)
    assert _unknown_count(0.20, 0.30, 0.50, 0.05)[:2] == (2, 2)
    gl, observed = _ref_evidence(2)
    observed[1] = False
    gl[1] = 1 / 3
    prepared = builders.prepared(gl, observed, np.full(gl.shape[1] - 1, 0.01))
    fit = _outcome(np.zeros((1, gl.shape[1]), dtype=int)).fit
    result = release(fit, prepared, PathReleaseParameters())
    assert_array_equal(result.has_depth, [True, False])
    assert_array_equal(result.unknown_slots, [0, 2])
    assert result.unknown_mass == 0.0  # the only observed sample has zero unknown slots


@pytest.mark.method_unit("ls24")
def test_tied_panel_consensus_intersects_rows_and_combines_released_uncertainty(monkeypatch):
    first = _outcome([[0, 0], [1, 0]], probability=[[0.1, 0.2], [0.95, 0.1]])
    peer = _outcome([[0, 0], [1, 1]], probability=[[0.2, 0.3], [0.95, 0.95]])

    def released(calls, support, slots):
        return PathRelease(np.array(calls, dtype=np.int8), np.full((2, 2), 0.95), np.array(support),
                           0.0, np.array([True, True]), np.array(slots, dtype=np.int8), 0.0)

    own = released([[0, 0], [1, 0]], [[3, 2], [3, 3]], [0, 0])
    other = released([[0, -1], [1, 1]], [[2, 0], [3, 3]], [1, 0])
    monkeypatch.setattr(rounds, "release", lambda *args, **kwargs: other)
    result, withheld = rounds._consensus_panel(_task(first.fit.panel), first, own, [first, peer], None,
                                              PathReleaseParameters())
    assert withheld == 1
    # Row 0 agrees at both latent sites (site 1 call-disagreed); row 1 preserves agreed site 0 and withholds site 1.
    assert_array_equal(result.calls, [[0, -1], [1, -1]])
    assert_array_equal(result.support, [[2, 0], [3, 0]])
    assert_array_equal(result.unknown_slots, [1, 0])
    # Each latent-agreed site takes the least confident ALT probability; latent-disagreed sites reset to 0.5.
    # Stored values copied from the inputs: the tolerance only allows for the float conversion of the literals.
    assert_allclose(result.alt_probability, [[0.2, 0.3], [0.95, 0.5]], rtol=0, atol=1e-10)
    assert result.unknown_mass == 0.25  # one unknown copy among four


@pytest.mark.method_unit("ls24")
def test_tied_panel_consensus_stores_a_posterior_that_reads_as_a_call_only_where_every_alternative_does(monkeypatch):
    from haplotype_reconstruction.science.assembly.prepared import read_alleles

    # Row 0 ([1, 1, 0] in both): site 0 is held at 0.99 by one alternative and 0.75 by the other, site 1 at 0.99 and
    # 0.90, site 2 on different sides of 1/2 (0.10 and 0.60). Row 1 ([0, 0, 1] vs [0, 1, 1]) agrees at sites 0 and 2.
    first = _outcome([[1, 1, 0], [0, 0, 1]], probability=[[0.99, 0.99, 0.10], [0.05, 0.05, 0.95]])
    peer = _outcome([[1, 1, 0], [0, 1, 1]], probability=[[0.75, 0.90, 0.60], [0.05, 0.95, 0.95]])

    def released(calls):
        return PathRelease(np.array(calls, dtype=np.int8), np.full((2, 3), 0.95), np.full((2, 3), 3.0),
                           0.0, np.array([True, True]), np.zeros(2, dtype=np.int8), 0.0)

    own = released([[1, 1, 0], [0, 0, 1]])
    other = released([[-1, 1, -1], [0, 1, 1]])
    monkeypatch.setattr(rounds, "release", lambda *args, **kwargs: other)
    level = PathReleaseParameters().min_call_probability
    result, withheld = rounds._consensus_panel(_task(first.fit.panel), first, own, [first, peer], None,
                                              PathReleaseParameters())
    assert withheld == 1
    # Lexsort orders [-1, 1, -1] (row 0) before [0, -1, 1] (row 1).
    assert_array_equal(result.calls, [[-1, 1, -1], [0, -1, 1]])
    # Values copied from the alternatives or the exact constant 1/2: equal by construction.
    assert_array_equal(result.alt_probability, [[0.75, 0.90, 0.5], [0.05, 0.5, 0.95]])
    reading = read_alleles(result.alt_probability, result.kept, level)
    assert_array_equal(reading[0], [-1, 1, -1])  # the alternatives' mean (0.87, 0.945, 0.35) would read site 0 as ALT
    assert_array_equal(reading[1], [0, -1, 1])  # agreed sites 0 and 2 preserved, disagreed site 1 withheld
    # REF and ALT exchanged: the mirrored posteriors give the mirrored stored value
    assert_array_equal(rounds._least_confident([[0.01, 0.01, 0.90], [0.25, 0.10, 0.40]]), [0.25, 0.10, 0.5])
    assert_array_equal(rounds._least_confident([[0.5, 0.85], [0.5, 0.85]]), [0.5, 0.85])


@pytest.mark.method_unit("ls30")
def test_selection_round_publishes_block_and_memo_before_checked_completion(tmp_path):
    gl, observed = _ref_evidence(4)
    task = _task(np.zeros((1, gl.shape[1]), dtype=np.int64))
    config = (SelectionParameters(), DiscoveryParameters(), 3.0, 0.01)  # the last: a fixture unexplained copy's mass
    calculated = rounds.select_block(task, gl, observed, config, reverse=False)
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    file.put("earlier-stage", {"complete": True})
    records = SelectionRecords(file, "c1", "initial", "initial-round")
    assert records.load_block(0) is None and records.selected() is None
    with pytest.raises(InvariantError, match="missing records"):
        records.complete((0,))
    records.save_block(calculated)
    assert records.selected() is None and records.load_memo(0) is not None
    records.complete((0,))
    reopened = SelectionRecords(file, "c1", "initial", "initial-round")
    loaded, = reopened.load_selections()
    assert_array_equal(loaded.panel.calls, calculated.panel.calls)
    assert_array_equal(loaded.outcome.fit.frequencies, calculated.outcome.fit.frequencies)  # stored float64
    assert loaded.memo is not None and reopened.load_block(0, memos=False).memo is None
    different = SelectionRecords(file, "c1", "initial", "new-round-identity")
    with pytest.raises(CheckpointMismatch):
        different.selected()


@pytest.mark.method_unit("ls31")
def test_release_census_records_near_ties_and_does_not_change_calls():
    gl, observed = _ref_evidence(4)
    gl[0, 2] = [0.49, 0.02, 0.49]
    fit = _outcome(np.zeros((1, gl.shape[1]), dtype=int)).fit
    prepared = builders.prepared(gl, observed, np.full(gl.shape[1] - 1, 0.01))
    config = PathReleaseParameters()
    expected = release(fit, prepared, config)
    events, counts = [], TieCounter()
    actual = release(fit, prepared, config, counts, "c1/initial/i0", census_sink=events.append)
    assert_array_equal(actual.calls, expected.calls)
    assert_array_equal(actual.supporters, expected.supporters)
    assert_array_equal(actual.unknown_slots, expected.unknown_slots)
    assert any(event.kind == "ls.favourable.band" and event.key.endswith("/n0/a0/s2") for event in events)
    assert any(row.kind == "ls.favourable.band" and row.inside_tie for row in counts.record().entries)
