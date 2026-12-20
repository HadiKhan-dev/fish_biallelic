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
    # Under leader-anchored bands (D01-02 / D04-04), ``other`` (-10 + 0.75 q) anchors the top band [-10 - 0.25 q, ...],
    # admitting ``a`` (-10.0) without chaining across ``bridge`` to ``b`` (-10 - 1.5 q); smaller K=1 wins.
    assert selected.k == 1 and ties == 0
    assert {row.solution.key for row in state.winning_scores()} == {a.solution.key}
    # Margin is selected - best other-K score = -10.0 - (-10.0 + 0.75 q) = -0.75 q.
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
    assert not summary.unresolved and not summary.certified and summary.search_incomplete
    assert any(omit["cause"] == "expansion_ranked_truncation" and omit["kind"] == "backstop"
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
    assert swapped.copies == result.copies
    # Computed fractional unknown-copy sum under swapped allele frame; 1e-9 / 1e-10 is far above ULP drift.
    assert_allclose(swapped.unknown_copies, result.unknown_copies, rtol=1e-9, atol=1e-10)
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


@pytest.mark.method_unit("di27")
def test_c2_fractional_unknown_copies_round_trip_parity_symmetry_and_schema3_rejection(tmp_path):
    """C2: fractional observed-site-weighted unknown_copies survives materialise, DiscoveryBlockResult
    checkpoint round-trip, and Reader.copy_mass() vs UnexplainedCopyEstimate.of parity without integer
    rounding; REF/ALT swap and reverse-sample mirror stay invariant; legacy schema=3 records are rejected."""
    from haplotype_reconstruction.contracts.discovery import BLOCK_SCHEMA
    from haplotype_reconstruction.core.errors import InputError
    from haplotype_reconstruction.science.discovery.panel import BinAssignments, canonical_solution
    from haplotype_reconstruction.science.discovery.fixed_k.fit import prepare_workspace
    from haplotype_reconstruction.store.protocol import publish

    assert BLOCK_SCHEMA == 4
    n, length, k = 10, 10, 2
    rows = np.array([[0, 1] * 5, [1, 0] * 5], dtype=np.int64)
    gl = np.full((n, length, 3), 1.0 / 3.0, dtype=np.float64)
    obs = np.ones((n, length), dtype=bool)
    for s in range(n):
        g = rows[0] + rows[1]
        for l in range(length):
            gl[s, l] = 0.01
            gl[s, l, g[l]] = 0.98
    ws = prepare_workspace(gl, obs, DiscoveryParameters().model, bin_reset=builders.BIN_RESET)

    # Sample 0 has one unknown copy on 4 of 10 observed sites (0.4), others 0.0 -> 0.4 per block, 20 copies/block.
    # Two identical blocks must yield (0.8 + 0.5) / (40 + 1) = 1.3 / 41 (NOT rounded to 0 -> 0.5 / 41).
    u_frac = np.zeros(n, dtype=np.float64)
    u_frac[0] = 0.4
    rle = BinAssignments(
        k=k,
        n_samples=n,
        n_bins=2,
        bin_starts=np.array([0, 4], dtype=np.int64),
        bin_stops=np.array([4, 10], dtype=np.int64),
        seg_offsets=np.array([0, 2] + list(range(3, n + 2)), dtype=np.int32),
        seg_bstart=np.array([0, 1] + [0] * (n - 1), dtype=np.int32),
        seg_bstop=np.array([1, 2] + [2] * (n - 1), dtype=np.int32),
        seg_a=np.zeros(n + 1, dtype=np.int16),
        seg_b=np.array([2, 1] + [1] * (n - 1), dtype=np.int16),
        seg_cat=np.array([1, 0] + [0] * (n - 1), dtype=np.int8),
        tie_offsets=np.zeros(n + 2, dtype=np.int32),
        tie_states=np.zeros(0, dtype=np.int32),
        unknown_float=u_frac,
    )
    for arr in (
        rle.bin_starts, rle.bin_stops, rle.seg_offsets, rle.seg_bstart, rle.seg_bstop,
        rle.seg_a, rle.seg_b, rle.seg_cat, rle.tie_offsets, rle.tie_states, rle.unknown_float,
    ):
        arr.setflags(write=False)

    asg = np.tile(np.array([0, 1], dtype=np.int64), (n, 1))
    asg[0] = [0, 2]
    cost = np.ones(n, dtype=np.float64)
    unk = np.zeros(n, dtype=np.int64)
    unk[0] = 1
    sol = canonical_solution((rows, asg, cost, unk, 1, float(cost.sum()), None, None, rle), ws)
    summary = SearchSummary(
        k_values=np.array([k], dtype=np.int16),
        k_log_scores=np.array([0.0], dtype=np.float64),
        natural_k_ceiling=2 * n,
        expansions=1,
        data_starts=1,
        exact_scores=1,
        exact_score_cache_hits=0,
        residual_calls=0,
        residual_rows=0,
        limits=(),
        heuristic_gauge_cuts=False,
        stop_reason="generated_neighbourhood_local_optimum",
        certified=True,
    )
    config = DiscoveryParameters()
    pos = np.arange(length, dtype=np.int64) * 100
    kept = np.ones(length, dtype=bool)
    b0 = materialise(0, 0, pos, kept, gl, obs, BlockSearch(selected=sol, summary=summary), config)
    b1 = materialise(1, length, pos + 1000, kept, gl, obs, BlockSearch(selected=sol, summary=summary), config)

    assert isinstance(b0.unknown_copies, float)
    # Computed fsum and ratio of observed-site-weighted unknown fractions; 1e-9 / 1e-10 is well above ULP drift.
    assert_allclose(b0.unknown_copies, 0.4, rtol=1e-9, atol=1e-10)
    assert_allclose(b0.unknown_mass, 0.4 / 20.0, rtol=1e-9, atol=1e-10)

    # Round-trip through DiscoveryBlockResult & CheckpointFile, verify Reader.copy_mass() == UnexplainedCopyEstimate.of.
    ids = records.identities(
        config,
        contig="c1",
        blocks=2,
        evidence_identity="ev-c2",
        observation_identity="obs-c2",
        map_identity="map-c2",
        numerical_policy=NumericalPolicy.current(),
        ties=tasks._DEFAULT_TIES,
    )
    file = CheckpointFile(tmp_path / "c2.ckpt", name="c1", kind="contig")
    tasks.publish_plan(file, ids[records.PLAN], np.array([[0, length], [length, 2 * length]], dtype=np.int64))
    adapter = records.BlockAdapter()
    for blk in (b0, b1):
        res = DiscoveryBlockResult(block=blk.block, kind="discovered", result=blk)
        assert res.schema == 4
        # Exact by construction: stored float64 copied verbatim into DiscoveryBlockResult and read back via payload.
        assert res.unknown_copies == blk.unknown_copies
        decoded = from_payload(DiscoveryBlockResult, to_payload(res))
        assert decoded.unknown_copies == res.unknown_copies
        publish(file, records.block_key(blk.block), ids[records.block_key(blk.block)], adapter.encode(res))

    via_reader = records.Reader(file, ids, "copy_mass", 2).copy_mass()
    via_of = UnexplainedCopyEstimate.of([b0, b1])
    # Exact by construction: both paths run math.fsum over the identical stored float64 sequence in block order.
    assert via_reader == via_of
    assert via_reader.copies == 40
    # Computed multi-block fsum and Jeffreys ratio; 1e-9 / 1e-10 is well above ULP drift.
    assert_allclose(via_reader.unknown_copies, 0.8, rtol=1e-9, atol=1e-10)
    assert_allclose(via_reader.mass, 1.3 / 41.0, rtol=1e-9, atol=1e-10)

    # REF/ALT swap and site-mirror symmetry on a recombinant fractional-unknown block.
    rng = np.random.default_rng(44102)
    f = builders.distinct_rows(rng, 2, 24)
    genotypes = np.empty((16, 24), dtype=np.int64)
    for i in range(16):
        if i == 0:
            # First half copies f[0]+f[1], second half has an unexplained copy (all ALT where f[0]=f[1]=0 or random).
            genotypes[i, :12] = f[0, :12] + f[1, :12]
            genotypes[i, 12:] = 2 - (f[0, 12:] + f[1, 12:])
        else:
            genotypes[i] = f[i % 2] + f[(i + 1) % 2]
    gl_sym = np.full((16, 24, 3), 0.005, dtype=np.float64)
    gl_sym[np.arange(16)[:, None], np.arange(24)[None, :], genotypes] = 0.99
    obs_sym = np.ones((16, 24), dtype=bool)
    iv = np.full(23, 0.0005, dtype=np.float64)
    br = 0.002
    r_orig = discover_block(builders.block_evidence(gl_sym, obs_sym), config, outlier_rate=0.0, bin_reset=br, intervals=iv)
    r_swap = discover_block(
        builders.block_evidence(np.ascontiguousarray(gl_sym[..., ::-1]), obs_sym),
        config,
        outlier_rate=0.0,
        bin_reset=br,
        intervals=iv,
    )
    r_mirror = discover_block(
        builders.block_evidence(np.ascontiguousarray(gl_sym[:, ::-1, :]), np.ascontiguousarray(obs_sym[:, ::-1])),
        config,
        outlier_rate=0.0,
        bin_reset=br,
        intervals=iv[::-1],
    )
    assert r_orig is not None and r_swap is not None and r_mirror is not None
    assert r_swap.copies == r_orig.copies and r_mirror.copies == r_orig.copies
    # Computed fractional unknown-copy sums under swapped/mirrored inputs; 1e-9 / 1e-10 is far above ULP drift.
    assert_allclose(r_swap.unknown_copies, r_orig.unknown_copies, rtol=1e-9, atol=1e-10)
    assert_allclose(r_mirror.unknown_copies, r_orig.unknown_copies, rtol=1e-9, atol=1e-10)

    # Legacy schema=3 rejection on both BlockAdapter.decode and Reader.copy_mass().
    legacy_payload = dict(to_payload(DiscoveryBlockResult(block=0, kind="uninformative", result=None)), schema=3)
    with pytest.raises(InputError, match="schema 3"):
        adapter.decode(legacy_payload)
    file_legacy = CheckpointFile(tmp_path / "legacy_s3.ckpt", name="c1", kind="contig")
    tasks.publish_plan(file_legacy, ids[records.PLAN], np.array([[0, length], [length, 2 * length]], dtype=np.int64))
    publish(file_legacy, records.block_key(0), ids[records.block_key(0)], legacy_payload)
    publish(file_legacy, records.block_key(1), ids[records.block_key(1)], legacy_payload)
    with pytest.raises(InputError, match="schema 3"):
        records.Reader(file_legacy, ids, "copy_mass", 2).copy_mass()
