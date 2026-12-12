"""Prepared candidate laws, bound queries and the chromosome profiles they publish."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import softmax

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.pedigree import CandidatePanel, CompactM1, ParentEligibility
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import block_scoring, pair_bound_screen, panel, prepare, projection, read_score
from haplotype_reconstruction.science.pedigree.resident import resident
from haplotype_reconstruction.science.pedigree.selective_m1 import search_batch
from haplotype_reconstruction.stages.painting.compute import paint_chromosome
from haplotype_reconstruction.stages.pedigree import scores, screen
from tests.methods.painting import _builders as paint
from tests.methods.pedigree_ps import _builders as builders


def _samples(n):
    return ParentEligibility.unrestricted(tuple(f"sample_{i}" for i in range(n)))


def _compact(n, parents, contigs=1):
    parents = np.asarray(parents, dtype=np.int64)
    return CompactM1(
        np.r_[0, np.full(n, len(parents), dtype=np.int64)], parents, np.zeros((contigs, len(parents))),
        np.zeros(n), np.full(n, -2.0), np.zeros((contigs, n)), np.full((contigs, n), -2.0 / contigs),
        np.full(contigs, 12.0), np.full(n, n - 1, dtype=np.int64),
    )


@pytest.mark.method_unit("ps01", "ps16")
def test_component_scoring_falls_back_to_raw_available_sources_and_keeps_a_separate_floor():
    eligibility = _samples(4)
    assert_array_equal(eligibility.children, np.ones(4, dtype=bool))
    assert_array_equal(eligibility.parents, ~np.eye(4, dtype=bool))
    component = builders.component(seed=21, n=4, states=2, bins=2, per_bin=2, unavailable=(2, 3))
    prepared = builders.chromosome("chr1", (component,))
    compact = _compact(4, [1, 2, 3])
    candidates = CandidatePanel(np.array([[0, 1, 2], [0, 2, 3]]), np.zeros((4, 4)))
    result = block_scoring.score(prepared, compact, 0, candidates, eligibility, builders.parameters(), 0.0, 0)
    piece = result.pieces
    assert_array_equal(piece.retained_pairs, [[0, 1], [0, 2], [0, 3]])
    # Fallbacks are equivalent observation models, with a small tolerance for independent reductions.
    assert_allclose(piece.two[:, 0], piece.one_raw[:, 0], rtol=0, atol=1e-10)
    assert_allclose(piece.two[:, 1], piece.zero[:, 0], rtol=0, atol=1e-10)
    assert_allclose(piece.one_raw[:, 1:], np.repeat(piece.zero[:, :1], 2, axis=1), rtol=0, atol=1e-10)
    assert_array_equal(piece.edge_exposed[:, 1:3], np.zeros_like(piece.edge_exposed[:, 1:3]))
    assert_array_equal(result.floor, compact.floors[0])  # copied profile, not applied to each piece


@pytest.mark.method_unit("ps02")
def test_marker_subsampling_respects_bin_edges_and_exact_evidence_positions():
    positions = np.array([1, 2, 3, 4, 5, 7, 8, 10, 11, 12])
    selected, counts = prepare.selected_markers(positions, np.array([1, 7, 9, 15]), 2)
    assert_array_equal(selected, [0, 2, 5, 6, 7, 8])
    assert_array_equal(counts, [2, 2, 2])
    assert_array_equal(prepare._evidence_sites(positions, positions[selected], contig="chr1"), selected)
    with pytest.raises(InputError, match="position=6"):
        prepare._evidence_sites(positions, np.array([6, 8]), contig="chr1")
    gl = np.tile([0.8, 0.15, 0.05], (3, len(positions), 1))
    gl[1] = 1 / 3
    observed = np.ones((3, len(positions)), dtype=bool)
    observed[2, selected] = False
    assert_array_equal(prepare._informative_counts(gl, observed, selected, 0.01), [6, 0, 0])


@pytest.mark.method_unit("ps04")
def test_selector_intervals_and_configured_chromosome_material_include_map_tails():
    positions = np.arange(1, 7, dtype=np.int64) * 100_000
    inference = np.array([[0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]], dtype=np.int8)
    gl = np.where(2 * inference[[0, 1, 0], :, None] == np.arange(3), 0.998, 0.001)
    observed = np.ones(gl.shape[:2], dtype=bool)
    cohort = paint.flat_cohort(3, 6)
    source = paint.evidence(gl, observed, cohort)
    map_ = ChromosomeGeneticMap("c1", [250_000, 400_000], [0.0, 20.0], default_rate_cm_per_mb=5.0)
    config = paint.config(
        max_bin_sites=2, reference_window_max_sites=2, reference_window_min_sites=1,
        max_bin_morgans=1.0, reference_window_morgans=1.0, reference_window_merge_max_morgans=1.0,
        reference_window_max_bp=1_000_000, reference_window_min_bp=0, read_classes=1,
    )
    painted = paint_chromosome(
        (paint.make_panel(inference, positions=positions),), source, config, map_,
        reverse=False, robustness_epsilon=0.001, site_correlation=0.0, batch_samples=3, copy_mass=paint.COPY_MASS,
    )
    evidence = ContigEvidence(
        payload_identity="", contig="c1", sample_ids=source.sample_ids, counts=None, positions=positions,
        likelihoods=gl, observed=observed, discovery_sites=np.ones(6, dtype=bool), founder_excluded=np.zeros(3, bool),
        site_information=np.zeros(6, dtype=np.float64), loo_frequencies=cohort,
    )
    prep = prepare.prepare_chromosome(painted, evidence, map_, builders.parameters().preparation)
    component, = prep.components
    expected = -np.expm1(-2 * np.array([0.005 + 0.2 * (2 / 3), 0.0075 + 0.2 / 3])) / 2
    # Haldane fractions depend on the two known centre-to-centre distances.
    assert_allclose(component.selector_switch_probability, expected, rtol=0, atol=1e-10)
    assert_allclose(prep.configured_morgans, 0.0125 + 0.2 + 0.01, rtol=0, atol=1e-10)


@pytest.mark.method_unit("ps06")
def test_projection_transmits_named_and_conditioned_background_laws_on_their_own_axes():
    named = np.array([[0, -1, 1, 0], [1, 1, 0, -1]], dtype=np.int8)
    component = builders.component(
        seed=6, n=3, states=3, bins=2, per_bin=2, named=named,
    )
    # without the painting-failure process the projection transmits the prepared laws themselves
    projected = projection.project(component, source_gap_support_sites=0, bridge_tolerance=2e-13,
                                   bridge_max_iterations=128, reverse=False, failure_rate=0.0,
                                   failure_length=0.0025)
    background = np.array([0.5, 2 / 3, 0.5, 1 / 3])
    expected = np.where(named >= 0, named, background)
    # The uncalled named-state law uses the shared background frequency, with a margin for arithmetic.
    assert_allclose(projected.candidate_alt[:, :, :2], np.broadcast_to(expected.T, (3, 4, 2)), rtol=0, atol=1e-10)
    assert_array_equal(projected.candidate_alt[:, :, 2], component.sources.background_alt)  # direct retained values
    assert np.max(np.abs(projected.candidate_alt[:, :, 2] - background)) > 0.01


@pytest.mark.method_unit("ps11")
def test_block_upper_certificates_cover_every_exact_parent_score():
    prepared = builders.chromosome("chr1", (builders.component(seed=11, n=5, states=3, bins=3, unavailable=(4,)),))
    eligibility = _samples(5)
    state = screen.setup(prepared, eligibility, builders.parameters())
    children = np.array([0, 1])
    allowed = eligibility.parents[children]
    state, upper = screen.bound(state, children, allowed)
    native = np.argwhere(allowed)
    requests = np.column_stack((children[native[:, 0]], native[:, 1]))
    _, exact = screen.query(state, requests, 0, 2)
    assert np.isfinite(exact).all()
    assert np.all(exact <= upper[native[:, 0], native[:, 1]])
    unavailable = requests[:, 1] == 4
    assert_allclose(exact[unavailable], state.zero[children], rtol=0, atol=1e-10)  # identical M0 fallbacks


@pytest.mark.method_unit("ps12")
def test_screen_retains_leave_one_contig_out_parent_and_the_inclusive_cutoff():
    null = np.array([[-10.0], [-12.0], [-14.0]])
    delta = np.array([[0.5, -9, -2, -0.5, 0], [0.4, 1, -2, -1, 0], [0.2, 0, -2, -2, 0]])
    exact = null[:, :, None] + delta[:, None]
    eligible = np.array([[True, True, True, True, False]])
    children = np.array([4])
    seen = []

    def score(requests):
        assert np.all(requests[:, 1] == 4)
        seen.extend(tuple(row) for row in requests)
        return exact[requests[:, 0], 0, requests[:, 2]]

    result = search_batch(exact + 0.125, children, eligible, null, np.array([2, 3, 1]),
                          builders.parameters(null_anchored_retention_nats=1.5), score)
    assert_array_equal(result["retained"][0], [0, 1, 3])
    assert len(set(seen)) == len(seen)
    # Floors partition the cutoff by bin count, independent of the raw retained candidate.
    assert_allclose(result["floors"][:, 0], null[:, 0] - [0.5, 0.75, 0.25], rtol=0, atol=1e-10)
    assert_allclose(result["chromosome_best"][:, 0], exact[:, 0, :4].max(axis=1), rtol=0, atol=1e-10)
    assert_allclose(result["values"][:, 0, [0, 1, 3]], exact[:, 0, [0, 1, 3]], rtol=0, atol=1e-10)


@pytest.mark.method_unit("ps13")
def test_diagnostic_screen_uses_full_strength_softmax_and_canonical_tied_ranks():
    eligible = _samples(3)
    config = builders.parameters()
    config = replace(config, panel=replace(config.panel, rank_weight=0.0, chromosome_contamination=0.1))
    given = np.array([[0.0, -2.0], [-3.0, 0.0]])

    def rows(child, parents):
        return given if child == 0 else np.full((2, len(parents)), -20.0)

    utility = panel.robust_screen_values(rows, 2, 3, np.array([100, 400]), eligible, config)
    expected = (0.9 * softmax(given, axis=1) + 0.05).T @ np.array([1 / 3, 2 / 3])
    # SciPy's independent stable softmax and weighted sum agree within a continuous tolerance.
    assert_allclose(utility[0, 1:], expected, rtol=0, atol=1e-10)
    assert_allclose(utility[1, [0, 2]], [0.5, 0.5], rtol=0, atol=1e-10)
    candidate = CandidatePanel(np.array([[0, 1, 2]]), utility)
    calls = np.array([[1, 2], [-1, -1], [-1, -1]])
    first = panel.search_diagnostics(candidate, eligible, calls)[0]
    assert (first.parent1_screen_rank, first.parent2_screen_rank) == (2, 1)


@pytest.mark.method_unit("ps14")
def test_capped_child_ranking_scores_every_eligible_pair_on_full_data():
    eligibility = _samples(4)
    cfg = builders.parameters()
    cfg = replace(cfg, panel=replace(cfg.panel, max_pairs_per_child=1))
    comp = builders.component(seed=14, n=4, states=2, bins=2, per_bin=2, unavailable=(3,))
    source = builders.chromosome("chr1", (comp,))
    compact = _compact(4, [1, 2, 3])
    found, _ = pair_bound_screen.chromosome_ranking(source, compact, cfg, eligibility=eligibility)
    prepared = resident(comp, cfg, include_pair_masses=False)
    pairs = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3]])
    exact = read_score.component_m2(prepared.projection, prepared.terms, pairs)
    assert len(found) == 3
    # Ranking keys are conservatively rounded to float32; retain a small absolute error budget in nats.
    assert_allclose(found, exact, atol=3e-6, rtol=0)
    assert np.ptp(exact) > 0.001


@pytest.mark.method_unit("ps15")
def test_m2_cap_keeps_indeterminate_keys_and_every_pair_tied_at_boundary():
    eligibility = _samples(5)
    compact = _compact(5, [1, 2, 3, 4])
    config = builders.parameters()
    config = replace(config, panel=replace(config.panel, max_pairs_per_child=3))
    utility = np.full((5, 5), 0.2)
    keys = np.array([[np.nan, 9, 8, 8, 7, 1]], dtype=np.float64)
    selected, summary = panel.bounded_panel(compact, keys, utility, eligibility, config)
    assert_array_equal(selected.trios, [[0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 2, 3]])
    assert selected.capped_children == (0,) and summary["panel_rows"] == 4
    full, _ = panel.bounded_panel(compact, keys, utility, eligibility,
                                replace(config, panel=replace(config.panel, max_pairs_per_child=6)))
    assert len(full.trios) == 6 and not full.capped_children


@pytest.mark.method_unit("ps22")
def test_piece_identity_binds_placement_and_scoring_parameters_and_ignores_release_thresholds():
    config = builders.parameters()
    candidates = CandidatePanel(np.array([[0, 1, 2]]), np.zeros((3, 3)))
    a = SimpleNamespace(offset=0.5, last=2, cuts=np.array([[0, 0, 2]]))
    base = scores.derivation(config, "prepared", "screen", candidates, a)
    assert scores.derivation(config, "prepared", "other-screen", candidates, a) != base
    b = SimpleNamespace(offset=0.5, last=2, cuts=np.array([[0, 0, 1], [0, 1, 2]]))
    assert scores.derivation(config, "prepared", "screen", candidates, b) != base
    changed = replace(config, scoring=replace(config.scoring, null_anchored_retention_nats=6.0))
    assert scores.derivation(changed, "prepared", "screen", candidates, a) != base
    release_changed = replace(config, release=replace(config.release, minimum_informative_units=2.0))
    assert scores.derivation(release_changed, "prepared", "screen", candidates, a) == base


@pytest.mark.method_unit("ps22")
@pytest.mark.parametrize("name,value", [("failure_region_rate", 0.4), ("failure_region_length", 0.005)])
def test_the_transmitted_failure_process_is_bound_by_every_scoring_identity(name, value):
    """Sol R3 #2: the projection mixes the failure process into every transmitted law, so the screen, its bounds and
    the contig scores must change identity with either setting, the prepared inputs held fixed."""
    config = builders.parameters()
    changed = replace(config, relationship=replace(config.relationship, **{name: value}))
    candidates = CandidatePanel(np.array([[0, 1, 2]]), np.zeros((3, 3)))
    a = SimpleNamespace(offset=0.5, last=2, cuts=np.array([[0, 0, 2]]))
    prepared = (("c1", "prepared-1"),)
    assert screen.screen_derivation(changed, "eligible", prepared) != screen.screen_derivation(config, "eligible", prepared)
    assert screen.bound_derivation(changed, "prepared", "screen") != screen.bound_derivation(config, "prepared", "screen")
    assert (scores.derivation(changed, "prepared", "screen", candidates, a)
            != scores.derivation(config, "prepared", "screen", candidates, a))
