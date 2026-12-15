"""Discovery geometry and the supported boundaries of founder proposals."""

from dataclasses import replace

import _discovery_builders as B
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit

from haplotype_reconstruction.science.discovery import landmarks, moves, residual_births as residual
from haplotype_reconstruction.science.discovery._cliques import screened_components
from haplotype_reconstruction.science.discovery.fixed_k.fit import fit_starts, prepare_workspace
from haplotype_reconstruction.science.discovery.panel import canonical_solution
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.discovery.search import _search


def _likelihood(dosage):
    return np.where(np.asarray(dosage)[..., None] == np.arange(3), 0.998, 0.001)


def _fit(workspace, haplotypes):
    (result,) = fit_starts(workspace, [np.ascontiguousarray(haplotypes, dtype=np.int64)], 10)
    return canonical_solution(result, workspace)


def _two_founders():
    rows = np.repeat([[0], [1]], 8, axis=1)
    dosage = 2 * rows[[0, 0, 0, 0, 1, 1]]
    gl = _likelihood(dosage)
    observed = np.ones(dosage.shape, dtype=bool)
    params = DiscoveryParameters()
    return rows, gl, observed, params, prepare_workspace(gl, observed, params.model, bin_reset=B.BIN_RESET)


@pytest.mark.method_unit("di11")
def test_equal_weight_density_merges_are_order_independent_and_a_single_point_is_noise():
    distance = np.where(np.repeat([0, 1], 3)[:, None] == np.repeat([0, 1], 3)[None, :], 0.10, 0.90)
    np.fill_diagonal(distance, 0.0)

    def groups(order):
        labels, stranded, hierarchy = residual.level_density_cluster(distance[np.ix_(order, order)], 2, 1, False)
        members = {frozenset(order[labels == label]) for label in set(labels) - {-1}}
        assert not stranded.any()
        return members, {frozenset(order[list(group)]) for group in hierarchy}

    first, second = frozenset([0, 1, 2]), frozenset([3, 4, 5])
    normal = groups(np.arange(6))
    assert normal[0] == {first, second}
    assert groups(np.array([4, 2, 3, 0, 5, 1])) == normal
    assert_array_equal(residual.exact_density_labels(np.zeros((1, 1)), 2, 1, False), [-1])


@pytest.mark.method_unit("di12")
def test_landmark_budget_keeps_a_whole_class_and_lifts_duplicate_records():
    rows = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=np.int8)
    omissions = []
    limited = landmarks.select(rows, 2, kind="hamming", omissions=omissions)
    assert len(limited.anchors) == 1
    assert limited.distances.shape == (3, 1)
    assert omissions[0]["cause"] == "hamming_landmark_tie_class_at_budget"
    assert omissions[0]["count"] == 2
    complete = landmarks.select(rows, 3, kind="hamming")
    base = np.flatnonzero((complete.rows[complete.anchors] == 0).all(axis=1))[0]
    assert complete.lift((base,)) == (0, 2)
    assert complete.lift((0, 1, 2)) == (0, 1, 2, 3)


@pytest.mark.method_unit("di13")
def test_decisive_sample_fallback_admits_the_leading_seeds_of_an_overlarge_class():
    """Z04: a decisive-sample seed class larger than twice data_seed_count admits its first 2 x data_seed_count seeds
    (tie-convention order) and records the rest as a search limit, instead of leaving the block unresolved."""
    rows = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1]])
    gl = _likelihood(2 * rows)
    observed = np.ones(rows.shape, dtype=bool)
    base = DiscoveryParameters()
    limited = replace(base, search=replace(base.search, seed_min_cluster_size=8, data_seed_count=1))
    result = _search(gl, observed, limited, bin_reset=B.BIN_RESET)
    assert result.selected is not None and not result.summary.unresolved
    assert any(event["cause"] == "k1_sample_seed_tie_class_at_budget" and event["count"] == 2
               for event in result.summary.omissions)
    spacious = replace(limited, search=replace(limited.search, data_seed_count=4))
    ws = prepare_workspace(gl, observed, spacious.model, bin_reset=B.BIN_RESET)
    fitted = moves.initial_solutions(ws, gl, np.ones(len(gl), dtype=bool), spacious)
    assert fitted and all(candidate.k == 1 for candidate in fitted)


@pytest.mark.method_unit("di14")
def test_death_candidates_delete_every_row_and_screen_by_fixed_panel_fit():
    rows, _, _, _, workspace = _two_founders()
    three_rows = np.vstack((rows, np.tile([0, 1], 4)))
    from types import SimpleNamespace
    parent = SimpleNamespace(k=3, haplotypes=three_rows)
    deletions = moves.death_starts(parent)
    assert len(deletions) == 3
    for i, start in enumerate(deletions):
        assert_array_equal(start, three_rows[np.arange(3) != i])
    omitted = []
    chosen, = moves._screen_starts(workspace, deletions, 1, "death", omitted)
    assert_array_equal(chosen, rows)
    assert [(row["cause"], row["count"]) for row in omitted] == [("death_screen_ranked_truncation", 2)]


@pytest.mark.method_unit("di15")
def test_gauge_cut_family_keeps_canonical_prefix_and_records_found_ties():
    rows = np.array([[0, 0], [0, 1], [1, 0]])
    weights = np.ones((3, 3), dtype=np.int64) - np.eye(3, dtype=np.int64)
    cuts = moves.MaximumCuts(8)
    complete = moves.gauge_cut_family(cuts, weights, rows, 8)
    assert len(complete) >= 2 and cuts.heuristic(3)
    assert all(not side[0] and np.count_nonzero(side[:, None] != side[None, :]) // 2 == 2 for side in complete)
    assert [tuple(side) for side in complete] == sorted(tuple(side) for side in complete)
    omissions = []
    retained, = moves.gauge_cut_family(cuts, weights, rows, 1, omissions)
    assert_array_equal(retained, complete[0])
    event, = omissions
    assert (event["kind"], event["cause"], event["count_kind"], event["count"]) == (
        "tie_class_truncated", "gauge_tie_class_truncated", "lower_bound", len(complete)
    )


@pytest.mark.method_unit("di16")
def test_data_birth_fits_the_missing_founder_from_more_misfit_observed_carriers():
    rows, gl, observed, config, workspace = _two_founders()
    parent = _fit(workspace, rows[:1])
    assert_array_equal(parent.haplotypes, rows[:1])
    growth = moves.growth_inputs(gl, observed)
    order, classes, _ = moves.data_birth_order(
        parent.per_sample_cost - growth.oracle_nll, growth.observed_sites, range(len(gl)),
        workspace.quanta.sample, reverse=False,
    )
    assert order[:2] == [4, 5] and classes[0] == classes[1]
    outcome = moves.data_births(workspace, parent, growth, config.model.max_iterations, config.search)
    assert outcome.children and not outcome.tie_cut
    assert all(child.k == 2 for child in outcome.children)
    assert any(np.array_equal(child.haplotypes, rows) for child in outcome.children)


@pytest.mark.method_unit("di17")
def test_equal_dominant_partners_both_route_one_residual_and_missing_sites_add_no_support():
    gl = np.array([[[0.1, 0.8, 0.1], [1 / 3] * 3]])
    observed = np.array([[True, False]])
    rows = np.array([[0, 1], [1, 0]], dtype=np.int64)
    args = (np.array([[0.25, 0.5, 0.25]]), np.array([0, 0, 1]), np.array([0, 1, 1]), 2,
            gl, observed, rows, 0.75, 0.6, 0.01, 0.01)
    sample, subtracted, weight, alt, hard, compatible, odds, membership = residual._residual_records(*args)
    assert_array_equal(sample, [0, 0])
    assert_array_equal(subtracted, [0, 1])
    assert_array_equal(weight, [1.0, 1.0])  # exactly one expected copy per row
    assert_array_equal(membership, np.ones((2, 2)))
    assert residual._partner_routes(subtracted, membership) == {(0, 0): (0,), (0, 1): (0,), (1, 0): (1,), (1, 1): (1,)}
    assert_array_equal(hard, [[1, -1], [0, -1]])
    assert_array_equal(compatible, [[True, False], [True, False]])
    assert_array_equal(odds[:, 1], [0, 0])  # missing cells carry the neutral log odds
    assert_allclose(alt[:, 0], [8 / 9, 1 / 9], atol=1e-10, rtol=0)  # arithmetic on the input GL ratios


@pytest.mark.method_unit("di18")
def test_residual_clique_budget_is_independent_for_each_lifted_connected_component():
    adjacent = {0: [1, 2, 3], 1: [0], 2: [0], 3: [0], 4: [5], 5: [4]}
    keys = [bytes([i]) for i in range(6)]
    memberships = np.array([[1], [2], [4], [8], [16 | 64], [32]], dtype=np.uint64)
    omissions = []
    kept, limited, work, groups = screened_components(
        ((0, 1, 2, 3), (4, 5)), adjacent, keys, 1, memberships, 7, omissions
    )
    assert kept == [(4, 5, 6)]
    assert limited and groups == 4 and work > 0
    assert len(omissions) == 1 and omissions[0]["count"] == 3


@pytest.mark.method_unit("di19")
def test_soft_consensus_caps_each_sample_and_hardens_identical_seeds_once():
    samples = np.array([0, 0, 1])
    weights = np.array([0.75, 0.75, 0.5])
    mask = np.array([[True, True, False], [True, False, False], [True, True, False]])
    odds = np.array([[8.0, -8.0, 99.0], [0.0, -16.0, 99.0], [-2.0, 2.0, 99.0]])
    prob, fraction = residual._consensus(np.arange(3), samples, weights, mask, odds, 0.9)
    # At the first site sample 0's total weight is capped, while missing support is neutral.
    assert_allclose(prob, expit([3.0, -5.0, 0.0]), rtol=0, atol=1e-10)
    assert_allclose(fraction, 2 / 3, rtol=0, atol=1e-10)
    gl = _likelihood(np.array([[2, 0, 0], [2, 0, 0]]))
    hard, = moves._hardened_rows(np.stack([prob, prob]), gl, reverse=False)
    assert_array_equal(hard, [1, 0, 0])


@pytest.mark.method_unit("di20")
def test_birth_delete_replacements_screen_distinct_same_count_starts():
    rows, _, _, config, workspace = _two_founders()
    # A12-08c: replacements excludes parent.key itself; keep parent distinct from both birth rows (0 EM steps).
    alt_parent_row = np.array([[0, 1, 0, 1, 0, 1, 0, 1]], dtype=np.int64)
    parent = canonical_solution(fit_starts(workspace, [alt_parent_row], 0)[0], workspace)
    birth = _fit(workspace, rows)
    search = replace(config.search, replacement_screen_width=1)
    omissions = []
    children, omitted = moves.replacements(workspace, parent, [birth, birth, parent],
                                            replace(config, search=search), omissions=omissions)
    assert omitted == 1
    assert children and all(child.k == 1 for child in children)
    assert all(child.key != parent.key for child in children)
    assert [(row["cause"], row["count"]) for row in omissions] == [("replacement_screen_ranked_truncation", 1)]
    # When parent is a row of birth, parent.key itself is never emitted as its own replacement.
    parent_in_birth = _fit(workspace, rows[:1])
    own_children, _ = moves.replacements(workspace, parent_in_birth, [birth], config)
    assert all(child.key != parent_in_birth.key for child in own_children)
