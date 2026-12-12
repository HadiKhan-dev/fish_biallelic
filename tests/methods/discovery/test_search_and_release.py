"""Search completeness, conservative founder calls and restartable block records."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import _discovery_builders as builders
from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter
from haplotype_reconstruction.science.discovery import search
from haplotype_reconstruction.science.discovery.marginal import PanelScore
from haplotype_reconstruction.science.discovery.diagnostics import BlockDiagnostics, DiagnosticOptions
from haplotype_reconstruction.science.discovery.panel import FixedKSolution, panel_key
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters, ReleaseRuleParameters
from haplotype_reconstruction.science.discovery.release import materialise, release_alleles
from haplotype_reconstruction.science.discovery.run import discover_block
from haplotype_reconstruction.science.discovery.search import BlockSearch, SearchState, SearchSummary, _Archive, _search
from haplotype_reconstruction.stages.discovery import records, tasks
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from haplotype_reconstruction.store.protocol import NumericalPolicy, resume
from haplotype_reconstruction.contracts.discovery import DiscoveryBlockResult, UnexplainedCopyEstimate
from haplotype_reconstruction.contracts.payload import from_payload, to_payload


def _panel(rows, *, cost, assignments=None):
    rows = np.asarray(rows, dtype=np.int64)
    pairs = np.zeros((4, 2), dtype=np.int64) if assignments is None else np.asarray(assignments, dtype=np.int64)
    return FixedKSolution(rows, pairs, np.full(len(pairs), cost / len(pairs)),
                          (pairs == len(rows)).sum(axis=1), 0, cost, False, panel_key(rows))


def _strong_ref():
    gl = np.broadcast_to([0.98, 0.01, 0.01], (4, 8, 3)).copy()
    return gl, np.ones(gl.shape[:2], dtype=bool)


@pytest.mark.method_unit("di21")
def test_archive_keeps_fitted_keys_even_when_leading_class_overflows_the_beam():
    counter = TieCounter()
    archive = _Archive(1, BlockQuanta.floors(), lambda row: row.key, counter)
    tied = [_panel([row], cost=10.0) for row in ((0, 0), (0, 1), (1, 0))]
    archive.add(tied)
    # Z04: an overlarge leading class keeps its first 2 x width members (tie-convention order), never an empty K.
    assert len(archive.first_class(1)) == 2
    assert set(archive.fitted) == {row.key for row in tied}
    omitted, = archive.omissions
    assert omitted["kind"] == "tie_class_at_budget" and omitted["count"] == 1
    better = _panel([[1, 1]], cost=8.0)
    archive.add([better, *tied])
    assert [panel.key for panel in archive.first_class(1)] == [better.key]
    # The two tied panels the first add kept now rank below the better one: an ordinary ranked truncation.
    assert len(archive.fitted) == 4 and len(archive.omissions) == 2
    assert archive.omissions[1]["kind"] == "ranked_truncation" and archive.omissions[1]["count"] == 2


@pytest.mark.method_unit("di22")
def test_score_refresh_prefers_nearest_count_and_charges_only_a_novel_score(monkeypatch):
    gl, observed = _strong_ref()
    config = DiscoveryParameters()
    config = replace(config, search=replace(config.search, exact_score_backstop_base=1, exact_score_backstop_per_founder=0))
    state = SearchState(gl, observed, config, bin_reset=builders.BIN_RESET)
    one = _panel([np.zeros(8, dtype=int)], cost=4.0)
    two = _panel([np.zeros(8, dtype=int), np.ones(8, dtype=int)], cost=5.0,
                 assignments=((0, 0), (0, 0), (0, 0), (1, 1)))
    evaluated = []

    def score_once(_workspace, panels, _active):
        evaluated.extend(panel.key for panel in panels)
        return [PanelScore(panel, -8.0, -1.0, -1.0, -10.0) for panel in panels]

    monkeypatch.setattr(search, "score_solutions", score_once)
    state.archive.add((one, two))
    assert not state.refresh(2)
    assert state.exact_scores == 1 and set(state.score_cache) == {two.key}
    assert set(state.scores) == {2}
    assert state.omissions[0]["cause"] == "exact_score_ranked_truncation"
    assert state.omissions[0]["scope"].startswith("K=1 ")
    state.refresh(2)
    assert state.exact_scores == 1 and len(state.omissions) == 1
    assert evaluated == [two.key]


@pytest.mark.method_unit("di23")
def test_other_counts_can_bridge_the_score_class_but_only_selected_count_wins():
    gl, observed = _strong_ref()
    state = SearchState(gl, observed, DiscoveryParameters(), bin_reset=builders.BIN_RESET)
    q = state.quanta.nll

    def score(rows, value):
        panel = _panel(rows, cost=1.0)
        return PanelScore(panel, value, 0.0, 0.0, value)

    a = score([[0, 0]], -10.0)
    b = score([[1, 1]], -10.0 - 1.5 * q)
    bridge = score([[0, 0], [1, 1]], -10.0 - 0.75 * q)
    other = score([[0, 0], [0, 1], [1, 1]], -10.0 + 0.75 * q)
    state.class_scores = {1: (a, b), 2: (bridge,), 3: (other,)}
    selected, margin, ties = state.margin_and_ties()
    assert selected.k == 1 and ties == 1
    assert {row.solution.key for row in state.winning_scores()} == {a.solution.key, b.solution.key}
    # The chained distances are separated from the tie quantum by a quarter of its width.
    assert_allclose(margin, -0.75 * q, atol=1e-10, rtol=0)


@pytest.mark.method_unit("di24", "di25")
def test_expansion_backstop_preserves_the_incumbent_and_reports_ranked_omission():
    gl, observed = _strong_ref()
    base = DiscoveryParameters()
    cfg = replace(base, search=replace(base.search, expansion_backstop_base=1, expansion_backstop_per_founder=0))
    searched = _search(gl, observed, cfg, bin_reset=builders.BIN_RESET)
    assert searched.selected is not None and searched.selected.k == 1
    assert_array_equal(searched.selected.haplotypes, np.zeros((1, 8), dtype=int))
    summary = searched.summary
    assert summary.expansions == 1 and summary.stop_reason == "expansion_backstop"
    assert not summary.unresolved and not summary.certified and not summary.search_incomplete
    assert any(omit["cause"] == "expansion_ranked_truncation" and omit["kind"] == "ranked_truncation"
               for omit in summary.omissions)


@pytest.mark.method_unit("di26")
def test_raw_alleles_use_signed_odds_and_count_each_informative_sample_once():
    strong_alt = [0.1, 0.0, 0.9]
    strong_ref = strong_alt[::-1]
    missing = [1 / 3] * 3
    gl = np.array([[strong_alt, strong_alt, missing], [strong_alt, strong_alt, missing], [strong_ref, missing, missing]])
    gl = (gl + 0.001) / 1.003
    observed = np.array([[True, True, False], [True, True, False], [True, False, False]])
    haplotypes = np.array([[1, 1, 1]])
    rule = ReleaseRuleParameters(min_supporters=3, min_call_probability=0.85)
    prob, support, calls = release_alleles(gl, haplotypes, np.zeros((3, 2), dtype=int), observed, None, rule)
    assert_array_equal(support, [[3, 2, 0]])
    assert_array_equal(calls, [[1, -1, -1]])
    odds = (0.9 + 0.001) / (0.1 + 0.001)
    # One REF supporter cancels one ALT supporter, and a missing site has neutral odds.
    assert_allclose(prob, [[odds / (1 + odds), odds**2 / (1 + odds**2), 0.5]], atol=1e-10, rtol=0)


@pytest.mark.method_unit("di27")
def test_latent_unknowns_and_ambiguity_survive_known_content_deduplication():
    gl = np.broadcast_to([0.998, 0.001, 0.001], (4, 3, 3)).copy()
    observed = np.tile([True, False, True], (4, 1))
    gl[:, 1] = 1 / 3
    keep = np.array([True, True, False])
    config = DiscoveryParameters(release=ReleaseRuleParameters(min_supporters=2, min_call_probability=0.85))
    summary = SearchSummary(
        k_values=np.array([1], dtype=np.int16), k_log_scores=np.array([-4.0]), natural_k_ceiling=4,
        expansions=2, data_starts=2, exact_scores=2, exact_score_cache_hits=0, residual_calls=1, residual_rows=0,
        limits=(), heuristic_gauge_cuts=False, stop_reason="generated_neighbourhood_local_optimum", certified=True,
        ambiguous=True, tied_alternatives=1,
    )
    selected = _panel([[0, 1]], cost=1.0)
    same_known_calls = _panel([[0, 0]], cost=1.0)
    result = materialise(0, 0, np.array([10, 20, 30]), keep, gl, observed,
                         BlockSearch(selected, summary, (same_known_calls,)), config)
    assert_array_equal(result.latent, [[0, 1]])
    assert_array_equal(result.latent_unknown, [[False, True]])
    assert_array_equal(result.calls, [[0, -1, -1]])
    assert result.unknown_mass == 0.0  # all observed samples are assigned two known copies
    assert result.search.ambiguous and result.search.tied_alternatives == 1
    assert result.tied_panels == ()


@pytest.mark.method_unit("di28")
def test_checked_block_receipt_resumes_and_binds_evidence_and_observation(tmp_path, monkeypatch):
    gl, observed = _strong_ref()
    evidence = builders.block_evidence(gl, observed)
    config = DiscoveryParameters()
    inputs = dict(contig="c1", blocks=1, evidence_identity="evidence-v1", observation_identity="obs-v1",
                  map_identity="map-v1", numerical_policy=NumericalPolicy.current(), ties=tasks._DEFAULT_TIES)
    ids = records.identities(config, **inputs)
    assert ids != records.identities(config, **{**inputs, "observation_identity": "obs-v2"})
    assert ids != records.identities(config, **{**inputs, "evidence_identity": "evidence-v2"})
    assert ids != records.identities(config, **{**inputs, "map_identity": "map-v2"})  # the working map prices a switch
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    key = records.block_key(0)
    tasks.publish_plan(file, ids[records.PLAN], np.array([[0, 8]], dtype=np.int64))
    first = tasks.execute_block(file, ids[key], evidence, config, outlier_rate=0.0, bin_reset=builders.BIN_RESET)
    assert first is not None
    assert resume(file, records.diagnostic_key(0), ids[key]) is not None
    receipts = tasks.complete_contig_receipt(file, "c1", ids)
    assert set(receipts.values()) == set(ids.values())
    monkeypatch.setattr(tasks, "discover_block", lambda *a, **kw: pytest.fail("the completed block was recomputed"))
    resumed = tasks.execute_block(file, ids[key], evidence, config, outlier_rate=0.0, bin_reset=builders.BIN_RESET)
    assert_array_equal(resumed.calls, first.calls)
    with pytest.raises(CheckpointMismatch):
        tasks.execute_block(file, "different-identity", evidence, config, outlier_rate=0.0, bin_reset=builders.BIN_RESET)


@pytest.mark.method_unit("di29")
def test_convention_reversal_and_census_keep_a_clear_founder_call():
    gl, observed = _strong_ref()
    evidence = builders.block_evidence(gl, observed, sample_ids=("x", "b", "a", "d"))
    config = DiscoveryParameters(release=ReleaseRuleParameters(min_supporters=2, min_call_probability=0.85))
    collector = BlockDiagnostics(DiagnosticOptions(clique_statistics=True))
    default = discover_block(evidence, config, outlier_rate=0.0, bin_reset=builders.BIN_RESET)
    reverse = discover_block(evidence, config, outlier_rate=0.0, reverse=True, diagnostics=collector, bin_reset=builders.BIN_RESET)
    assert default is not None and reverse is not None
    assert_array_equal(default.calls, np.zeros((1, 8), dtype=np.int8))
    assert_array_equal(reverse.calls, default.calls)
    assert_array_equal(reverse.support, default.support)
    assert_allclose(reverse.alt_probability, default.alt_probability, atol=1e-10, rtol=0)  # reordered carrier sums
    snapshot = collector.snapshot()
    assert any(row.kind == "discovery.release.cell_band" and row.decisions == 32 for row in snapshot.tie_events.entries)


def _unexplained_block(seed, injected, *, n=40, length=30, k=3, depth=6.0):
    """A block of n samples copying k founders, ``injected`` of whose 2n copies are replaced by private random
    haplotypes (copies no founder explains): (likelihoods, observed, the true unknown copies of samples with depth)."""
    rng = np.random.default_rng(seed)
    founders = builders.distinct_rows(rng, k, length)
    pairs = rng.integers(0, k, (n, 2))
    copies = founders[pairs]  # [n, 2, L]
    chosen = rng.choice(2 * n, size=injected, replace=False)
    for index in chosen:
        copies[index // 2, index % 2] = rng.integers(0, 2, length)
    likelihoods, observed = builders.read_likelihoods(rng, copies.sum(axis=1), depth)
    has_depth = observed.any(axis=1)
    truth = int(sum(has_depth[index // 2] for index in chosen))
    return likelihoods, observed, truth


@pytest.mark.method_unit("di27")
def test_the_block_counts_recover_a_known_unexplained_share_under_either_allele_coding():
    """The contig's estimate reads each block's MAP unknown copies of its selected panel: on a block with a known
    number of copies that no founder explains it recovers that number (within one copy), and exchanging REF and ALT
    leaves the counts unchanged."""
    likelihoods, observed, truth = _unexplained_block(436, 4)
    config = DiscoveryParameters()
    result = discover_block(builders.block_evidence(likelihoods, observed), config, outlier_rate=0.0,
                            bin_reset=builders.BIN_RESET)
    assert result is not None and result.founders == 3
    assert result.copies == 2 * int(observed.any(axis=1).sum())
    assert abs(result.unknown_copies - truth) <= 1
    assert_allclose(result.unknown_mass, result.unknown_copies / result.copies, rtol=1e-9, atol=1e-10)
    swapped = discover_block(builders.block_evidence(likelihoods[..., ::-1], observed), config, outlier_rate=0.0,
                             bin_reset=builders.BIN_RESET)
    assert (swapped.unknown_copies, swapped.copies) == (result.unknown_copies, result.copies)
    estimate = UnexplainedCopyEstimate.of([result, None])
    assert_allclose(estimate.mass, (truth + 0.5) / (result.copies + 1.0), atol=1.0 / result.copies)


@pytest.mark.method_unit("di28")
def test_the_published_blocks_give_the_estimate_selection_and_painting_read(tmp_path):
    """The cross-stage input: each block's counts are stored beside its panel (DiscoveryBlockResult) and the reader
    sums them without decoding the panels; the sum equals the decoded blocks' (the selection stage's route)."""
    config = DiscoveryParameters()
    inputs = dict(contig="c1", blocks=2, evidence_identity="evidence-v1", observation_identity="obs-v1",
                  map_identity="map-v1", numerical_policy=NumericalPolicy.current(), ties=tasks._DEFAULT_TIES)
    ids = records.identities(config, **inputs)
    file = CheckpointFile(tmp_path / "c1.ckpt", name="c1", kind="contig")
    tasks.publish_plan(file, ids[records.PLAN], np.array([[0, 30], [30, 60]], dtype=np.int64))
    blocks = []
    for index, (seed, injected) in enumerate(((11, 3), (12, 5))):
        likelihoods, observed, _ = _unexplained_block(seed, injected)
        evidence = builders.block_evidence(likelihoods, observed, block=index)
        blocks.append(tasks.execute_block(file, ids[records.block_key(index)], evidence, config, outlier_rate=0.0,
                                          bin_reset=builders.BIN_RESET))
    stored = from_payload(DiscoveryBlockResult, to_payload(DiscoveryBlockResult(block=0, kind="discovered",
                                                                                result=blocks[0])))
    assert (stored.unknown_copies, stored.copies) == (blocks[0].unknown_copies, blocks[0].copies)
    assert from_payload(DiscoveryBlockResult, to_payload(DiscoveryBlockResult(0, "uninformative", None))).copies == 0
    read = records.Reader(file, ids, "copy_mass", 2).copy_mass()
    assert read == UnexplainedCopyEstimate.of(blocks)
    assert read.copies == sum(block.copies for block in blocks) > 0
