"""DI01 block inputs and preparation: informative test, neutral missing cells, canonical sample order, active samples
and the founder-count ceiling (docs/methods/discovery.md#di01)."""

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.discovery.run import discover_block, search_block
from haplotype_reconstruction.science.discovery.search import natural_k_ceiling

pytestmark = pytest.mark.method_unit("di01")

# Released probabilities and NLLs of the same block searched along another route: sums may be reassociated, so
# 1e-9 nats / 1e-9 absolute probability is far above last-bit drift and far below any decision scale.
TOL = dict(rtol=1e-9, atol=1e-9)


def assert_same_block(a, b):
    """Discrete products exactly, continuous ones within TOL."""
    assert a.founders == b.founders
    np.testing.assert_array_equal(a.latent, b.latent)
    np.testing.assert_array_equal(a.latent_unknown, b.latent_unknown)
    np.testing.assert_array_equal(a.calls, b.calls)
    np.testing.assert_array_equal(a.support, b.support)
    np.testing.assert_allclose(a.alt_probability, b.alt_probability, **TOL)
    np.testing.assert_allclose(a.nll, b.nll, **TOL)
    np.testing.assert_allclose(a.unknown_mass, b.unknown_mass, **TOL)
    np.testing.assert_array_equal(a.search.k_values, b.search.k_values)
    assert a.search.ambiguous == b.search.ambiguous and a.search.certified == b.search.certified


@pytest.mark.parametrize(
    "samples,sites,expected",
    [(3, 2, 4), (1, 1, 2), (100, 3, 8), (2, 10, 4), (5, 0, 1), (0, 5, 0), (64, 7, 128), (64, 6, 64)],
)
def test_founder_count_ceiling_is_min_of_two_copies_per_sample_and_distinct_rows(samples, sites, expected):
    # min(2 N_active, 2^L), written out independently.
    assert natural_k_ceiling(samples, sites) == min(2 * samples, 2**sites) == expected


def test_block_without_informative_evidence_has_no_panel(config):
    sim = B.simulate_block(3, n=6, length=8, k=2)
    no_sites = B.block_evidence(sim.likelihoods, sim.observed, kept=np.zeros(8, dtype=bool))
    assert discover_block(no_sites, config, outlier_rate=0.0, bin_reset=B.BIN_RESET) is None
    unobserved = np.zeros_like(sim.observed)
    blank = B.block_evidence(np.full_like(sim.likelihoods, 1.0 / 3.0), unobserved)
    assert discover_block(blank, config, outlier_rate=0.0, bin_reset=B.BIN_RESET) is None
    # Depth only at a non-discovery site is still no informative evidence.
    kept = np.ones(8, dtype=bool)
    kept[0] = False
    only_dropped = np.zeros_like(sim.observed)
    only_dropped[:, 0] = True
    assert discover_block(B.block_evidence(sim.likelihoods, only_dropped, kept=kept), config, outlier_rate=0.0, bin_reset=B.BIN_RESET) is None


def test_unobserved_cells_are_neutral(known_block, known_result, config, rng):
    likelihoods = known_block.likelihoods.copy()
    noise = rng.uniform(1e-3, 1.0, likelihoods.shape)
    noise /= noise.sum(axis=2, keepdims=True)
    likelihoods[~known_block.observed] = noise[~known_block.observed]
    evidence = B.block_evidence(likelihoods, known_block.observed, known_block.sample_ids)
    assert_same_block(discover_block(evidence, config, outlier_rate=0.0, bin_reset=B.BIN_RESET), known_result)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_input_sample_order_does_not_change_the_search(known_block, known_result, config, seed):
    order = np.random.default_rng(seed).permutation(len(known_block.sample_ids))
    names = tuple(known_block.sample_ids[i] for i in order)
    evidence = B.block_evidence(known_block.likelihoods[order], known_block.observed[order], names)
    assert_same_block(discover_block(evidence, config, outlier_rate=0.0, bin_reset=B.BIN_RESET), known_result)


def test_per_sample_fields_return_in_input_order(known_block, config):
    order = np.random.default_rng(7).permutation(len(known_block.sample_ids))
    base = search_block(known_block.likelihoods, known_block.observed, config, sample_ids=known_block.sample_ids, bin_reset=B.BIN_RESET)
    moved = search_block(
        known_block.likelihoods[order],
        known_block.observed[order],
        config,
        sample_ids=tuple(known_block.sample_ids[i] for i in order),
        bin_reset=B.BIN_RESET,
    )
    assert moved.selected.key == base.selected.key
    np.testing.assert_array_equal(moved.selected.assignments, base.selected.assignments[order])
    np.testing.assert_array_equal(moved.selected.unknown_slots, base.selected.unknown_slots[order])
    # Per-sample Viterbi costs, computed in the same canonical order: 1e-12 relative is last-bit scale.
    np.testing.assert_allclose(moved.selected.per_sample_cost, base.selected.per_sample_cost[order], rtol=1e-9)


def test_sample_names_supply_no_biological_information(known_block, known_result, config):
    # Other names in the same sorted order: the identical canonical axis, so the identical search.
    renamed = tuple("sample-" + name.upper() for name in known_block.sample_ids)
    evidence = B.block_evidence(known_block.likelihoods, known_block.observed, renamed)
    assert_same_block(discover_block(evidence, config, outlier_rate=0.0, bin_reset=B.BIN_RESET), known_result)


def test_samples_without_depth_are_inactive(known_block, known_result, config):
    extra = 5
    likelihoods = np.concatenate((known_block.likelihoods, np.full((extra, 30, 3), 1.0 / 3.0)))
    observed = np.concatenate((known_block.observed, np.zeros((extra, 30), dtype=bool)))
    names = known_block.sample_ids + tuple(f"z{i}" for i in range(extra))
    result = discover_block(B.block_evidence(likelihoods, observed, names), config, outlier_rate=0.0, bin_reset=B.BIN_RESET)
    assert_same_block(result, known_result)
    assert result.search.natural_k_ceiling == known_result.search.natural_k_ceiling == min(2 * 24, 2**30)


@pytest.mark.parametrize("sites", [1, 2])
def test_selected_count_respects_the_identifiability_ceiling(config, sites):
    sim = B.simulate_block(5, n=10, length=sites, k=2**sites, depth=8.0)
    result = discover_block(B.block_evidence(sim.likelihoods, sim.observed), config, outlier_rate=0.0, bin_reset=B.BIN_RESET)
    ceiling = min(2 * int(sim.observed.any(axis=1).sum()), 2**sites)
    assert result.search.natural_k_ceiling == ceiling
    assert result.founders <= ceiling
    assert result.search.archive_max_k <= ceiling


def test_inputs_are_not_modified(known_block, config):
    likelihoods = known_block.likelihoods.copy()
    observed = known_block.observed.copy()
    evidence = B.block_evidence(likelihoods, observed, known_block.sample_ids)
    discover_block(evidence, config, outlier_rate=0.0, bin_reset=B.BIN_RESET)
    # Exact equality by construction: the arrays must be untouched.
    np.testing.assert_array_equal(likelihoods, known_block.likelihoods)
    np.testing.assert_array_equal(observed, known_block.observed)


def test_sample_names_must_cover_the_block(known_block, config):
    with pytest.raises(InvariantError):
        search_block(known_block.likelihoods, known_block.observed, config, sample_ids=known_block.sample_ids[:-1], bin_reset=B.BIN_RESET)


def test_duplicate_sample_names_are_refused(known_block, config):
    names = known_block.sample_ids[:-1] + known_block.sample_ids[:1]
    with pytest.raises(ValueError, match="unique"):
        search_block(known_block.likelihoods, known_block.observed, config, sample_ids=names, bin_reset=B.BIN_RESET)


def test_outlier_scoring_requires_the_cohort_law(known_block, config):
    evidence = B.block_evidence(known_block.likelihoods, known_block.observed, known_block.sample_ids)
    with pytest.raises(InvariantError, match="cohort"):
        discover_block(evidence, config, outlier_rate=0.01, bin_reset=B.BIN_RESET)


def test_one_thread_block_allocates_no_site_oriented_tables(known_block, config):
    # Cost and scope: unified RLE sweeps never allocate (L, N, c) site-oriented tables.
    from haplotype_reconstruction.science.discovery.fixed_k.fit import fit_starts, prepare_workspace

    workspace = prepare_workspace(known_block.likelihoods, known_block.observed, config.model, threads=1, bin_reset=B.BIN_RESET)
    fit_starts(workspace, [known_block.founders], config.model.max_iterations)
    assert getattr(workspace, "_costs_by_site", None) is None
