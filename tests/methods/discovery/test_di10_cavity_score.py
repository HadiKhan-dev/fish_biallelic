"""DI10 cavity score: state prior, founder mean field, endpoint classes, predictive, K prior and set code
(docs/methods/discovery.md#di10). The nll band on cavity logits is DI02's."""

import math
from dataclasses import replace

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.core.ties import BlockQuanta
from haplotype_reconstruction.science.discovery.cavity import CavityWorkspace, score_solutions
from haplotype_reconstruction.science.discovery.fixed_k.assign import assign
from haplotype_reconstruction.science.discovery.fixed_k.fit import prepare_workspace
from haplotype_reconstruction.science.discovery.panel import canonical_solution, compact_ties
from haplotype_reconstruction.science.discovery.parameters import CavityScoreParameters, DiscoveryParameters
from haplotype_reconstruction.science.discovery.run import discover_block

pytestmark = pytest.mark.method_unit("di10")

PARAMS = CavityScoreParameters()
QUANTA = BlockQuanta.floors()
# Closed forms versus the kernels' reassociated sums over <= 20 samples x 12 sites: 1e-10 relative is far above
# last-bit drift and far below any score difference that selection resolves (2^-10 nats).
SCORE = dict(rtol=1e-10, atol=1e-10)


def build_solution(rows, memberships, quanta=QUANTA):
    """A canonical FixedKSolution from canonical rows and per-sample tied state sets."""
    rows = np.asarray(rows, dtype=np.int64)
    k = len(rows)
    every = B.states(k)
    n = len(memberships)
    mask = np.zeros((n, len(every)), dtype=np.uint8)
    assignments = np.empty((n, 2), dtype=np.int64)
    slots = np.empty(n, dtype=np.int64)
    for s, members in enumerate(memberships):
        indices = [every.index(pair) for pair in members]
        mask[s, indices] = 1
        assignments[s] = B.multiset_meet(list(members), k)
        slots[s] = 0 if members[0][1] < k else (1 if members[0][0] < k else 2)
    offsets, states = compact_ties(mask)
    fit = (rows, assignments, np.zeros(n), slots, 1, 0.0, offsets, states)
    solution = canonical_solution(fit, None, quanta)
    np.testing.assert_array_equal(solution.haplotypes, rows)  # rows were given in canonical order
    return solution, mask


def score(likelihoods, solution, params=PARAMS):
    workspace = CavityWorkspace(likelihoods, params)
    return score_solutions(workspace, [solution], np.ones(len(likelihoods), dtype=bool))[0]


def edge_free_memberships(rng, n, k, fractional):
    memberships = []
    for _ in range(n):
        kind = rng.integers(0, 3)
        a, b = sorted(rng.choice(k, 2, replace=k < 2))
        if kind == 0:
            members = [(a, a)] if not fractional or a == b else [(a, a), (b, b)]
        elif kind == 1:
            members = [(a, k)] if not fractional or a == b else [(a, k), (b, k)]
        else:
            members = [(k, k)]
        memberships.append(members)
    return memberships


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("fractional", [False, True])
def test_edge_free_panel_matches_the_closed_form(seed, k, fractional):
    rng = np.random.default_rng(10 * seed + k)
    n, sites = 9, 7
    likelihoods, _ = B.random_likelihoods(rng, n, sites, missing=0.0, low=0.02)
    rows = np.array(sorted(B.distinct_rows(rng, k, sites).tolist()))
    solution, mask = build_solution(rows, edge_free_memberships(rng, n, k, fractional))
    result = score(likelihoods, solution)
    expected = B.ref_edge_free_cavity(likelihoods, rows, mask, PARAMS, QUANTA.nll).sum()
    np.testing.assert_allclose(result.cavity_log_predictive, expected, **SCORE)
    assert result.mean_field_failures == 0


@pytest.mark.parametrize("k,sites", [(1, 4), (2, 5), (4, 9), (7, 3)])
def test_k_prior_and_set_code(k, sites):
    """The founder prior is the unexplained copy's law: a panel is an unordered set of K haplotypes drawn from the
    cohort, code sum over rows and sites of -log P(allele) - log K!. Without a cohort an allele is a fair coin."""
    rng = np.random.default_rng(k)
    rows = np.array(sorted(B.distinct_rows(rng, k, sites).tolist()))
    likelihoods, _ = B.random_likelihoods(rng, 5, sites, missing=0.0)
    solution = build_solution(rows, [[(k, k)]] * 5)[0]
    result = score(likelihoods, solution)
    # The same closed-form constants computed independently: 1e-10 nats.
    np.testing.assert_allclose(result.log_k_prior, -math.log(k) - math.log(k + 1), rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.log_set_code, -(k * sites * math.log(2.0) - math.lgamma(k + 1.0)), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(
        result.log_score, result.cavity_log_predictive + result.log_k_prior + result.log_set_code, rtol=1e-9
    )
    # With a cohort every allele costs minus the log of its cohort frequency (the sites' mean over samples).
    cohort = B.random_cohort(rng, 5, sites)
    frequency = (cohort[..., 1] + 0.5 * (1.0 - cohort.sum(axis=-1))).mean(axis=0)
    workspace = CavityWorkspace(likelihoods, PARAMS, cohort=cohort)
    result = score_solutions(workspace, [solution], np.ones(5, dtype=bool))[0]
    code = -np.where(rows == 1, np.log(frequency), np.log1p(-frequency)).sum() - math.lgamma(k + 1.0)
    np.testing.assert_allclose(result.log_set_code, -code, rtol=1e-9, atol=1e-10)


def test_set_code_prices_undetermined_alleles_at_the_cohort_mode(rng):
    """An allele of a row that no observed carrier bears on is priced at the cohort's more frequent allele, whatever
    value the fit left there: -log max(f, 1 - f)."""
    sites, k = 8, 2
    rows = np.array([[0, 0, 1, 1, 0, 1, 0, 1], [1, 1, 0, 0, 1, 0, 1, 1]])
    likelihoods, _ = B.random_likelihoods(rng, 4, sites, missing=0.0)
    observed = np.ones((4, sites), dtype=bool)
    observed[0, :3] = False  # row 0's only carrier does not observe sites 0-2
    observed[1:3, 5:] = False  # row 1's carriers do not observe sites 5-7
    cohort = B.random_cohort(rng, 4, sites)
    frequency = (cohort[..., 1] + 0.5 * (1.0 - cohort.sum(axis=-1))).mean(axis=0)
    solution = build_solution(rows, [[(0, 0)], [(1, 1)], [(1, k)], [(k, k)]])[0]
    workspace = CavityWorkspace(likelihoods, PARAMS, cohort=cohort, observed=observed)
    result = score_solutions(workspace, [solution], np.ones(4, dtype=bool))[0]
    allele = -np.where(rows == 1, np.log(frequency), np.log1p(-frequency))
    mode = -np.log(np.maximum(frequency, 1.0 - frequency))
    undetermined = np.zeros((k, sites), dtype=bool)
    undetermined[0, :3] = True
    undetermined[1, 5:] = True
    code = np.where(undetermined, mode[None, :], allele).sum() - math.lgamma(k + 1.0)
    # sums of 16 logs of probabilities away from zero: 1e-9 relative is far above rounding
    np.testing.assert_allclose(result.log_set_code, -code, rtol=1e-9, atol=1e-10)
    flipped = rows.copy()
    flipped[0, 1:3] ^= 1  # site 0 kept, so the rows stay in canonical order
    flipped[1, 5:] ^= 1
    other = build_solution(flipped, [[(0, 0)], [(1, 1)], [(1, k)], [(k, k)]])[0]
    again = score_solutions(workspace, [other], np.ones(4, dtype=bool))[0]
    np.testing.assert_allclose(again.log_set_code, result.log_set_code, rtol=1e-9, atol=1e-10)


def panel_with_edges(seed, n=14, sites=10, k=3):
    """A realistic solution with heterozygous assignments (founder edges), from the A step of a simulated block."""
    sim = B.simulate_block(seed, n=n, length=sites, k=k, depth=5.0)
    workspace = prepare_workspace(sim.likelihoods, sim.observed, DiscoveryParameters().model, bin_reset=B.BIN_RESET)
    rows = np.array(sorted(sim.founders.tolist()))
    assignments, cost, slots, mask = assign(workspace, rows, with_ties=True)
    offsets, states = compact_ties(mask)
    fit = (rows, assignments, cost, slots, 1, float(cost.sum()), offsets, states)
    return sim, canonical_solution(fit, workspace)


@pytest.mark.parametrize("seed", range(3))
def test_uniform_evidence_scores_exactly_one_third_per_cell(seed):
    sim, solution = panel_with_edges(seed)
    assert ((solution.assignments[:, 0] != solution.assignments[:, 1]) & (solution.assignments[:, 1] < 3)).any()
    uniform = np.full_like(sim.likelihoods, 1.0 / 3.0)
    result = score(uniform, solution)
    np.testing.assert_allclose(result.cavity_log_predictive, uniform.shape[0] * uniform.shape[1] * math.log(1 / 3),
                               **SCORE)


@pytest.mark.parametrize("seed", range(3))
def test_an_unobserved_site_is_neutral(seed):
    """Adding a site with evidence 1/3 for every sample adds log(1/3) per sample, whatever the founders carry."""
    sim, solution = panel_with_edges(seed)
    base = score(sim.likelihoods, solution).cavity_log_predictive
    for allele in (0, 1):
        likelihoods = np.concatenate((sim.likelihoods, np.full((len(sim.likelihoods), 1, 3), 1.0 / 3.0)), axis=1)
        rows = np.ascontiguousarray(np.hstack((solution.haplotypes, np.full((solution.k, 1), allele))), dtype=np.int64)
        rows.flags.writeable = False
        extended = replace(solution, haplotypes=rows, key=np.ascontiguousarray(rows, dtype=np.int8).tobytes())
        result = score(likelihoods, extended)
        np.testing.assert_allclose(result.cavity_log_predictive, base + len(likelihoods) * math.log(1 / 3), **SCORE)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_double_unknown_assignments_still_integrate_the_known_state_prior(k, rng):
    """Unsupported rows have allele probability 1/2, while one copied row can supply both alleles."""
    likelihoods, _ = B.random_likelihoods(rng, 6, 8, missing=0.0)
    rows = np.array(sorted(B.distinct_rows(rng, k, 8).tolist()))
    solution, mask = build_solution(rows, [[(k, k)]] * 6)
    result = score(likelihoods, solution)
    expected = B.ref_edge_free_cavity(likelihoods, rows, mask, PARAMS, QUANTA.nll).sum()
    # A same-row state has positive prior mass and cannot emit dosage one.
    only_unknown = np.log(likelihoods @ np.array([0.25, 0.5, 0.25])).sum()
    assert abs(expected - only_unknown) > 1e-3
    np.testing.assert_allclose(result.cavity_log_predictive, expected, **SCORE)


@pytest.mark.parametrize("seed", range(3))
def test_score_is_symmetric_under_sample_relabelling(seed):
    sim, solution = panel_with_edges(seed)
    base = score(sim.likelihoods, solution).cavity_log_predictive
    order = np.random.default_rng(seed).permutation(len(sim.likelihoods))
    moved = canonical_solution(
        (solution.haplotypes.copy(), solution.assignments[order], solution.per_sample_cost[order],
         solution.unknown_slots[order], 1, solution.nll, *compact_ties(_mask_of(solution)[order])),
        None,
        solution.quanta,
    )
    np.testing.assert_allclose(score(sim.likelihoods[order], moved).cavity_log_predictive, base, **SCORE)


def _mask_of(solution):
    from haplotype_reconstruction.science.discovery.panel import solution_tie_mask

    return np.ascontiguousarray(solution_tie_mask(solution))


@pytest.mark.parametrize("delta,zeroed", [(5e-4, True), (4e-3, False)])
def test_a_founder_logit_inside_the_nll_band_is_exactly_zero(delta, zeroed):
    """Held out C, the other two carriers' log odds of ALT sum to delta: inside the 2^-10 band the founder's
    posterior is exactly 1/2; beyond it, the sigmoid. The closed form applies the same band rule."""
    likelihoods = np.array([[[1.0, 1e-3, 0.1]], [[0.1, 1e-3, math.exp(delta)]], [[0.6, 0.1, 0.3]]])
    likelihoods /= likelihoods.sum(axis=2, keepdims=True)
    solution, mask = build_solution([[0]], [[(0, 0)]] * 3)
    result = score(likelihoods, solution)
    expected = B.ref_edge_free_cavity(likelihoods, np.array([[0]]), mask, PARAMS, QUANTA.nll).sum()
    np.testing.assert_allclose(result.cavity_log_predictive, expected, **SCORE)
    unbanded = B.ref_edge_free_cavity(likelihoods, np.array([[0]]), mask, PARAMS, 0.0).sum()
    assert (abs(unbanded - expected) > 1e-6) == zeroed  # the band is what decides this case


def test_a_failed_mean_field_solve_is_counted_not_removed():
    sim, solution = panel_with_edges(1)
    params = replace(PARAMS, mean_field_max_iterations=1)
    workspace = CavityWorkspace(sim.likelihoods, params)
    results = score_solutions(workspace, [solution, solution], np.ones(len(sim.likelihoods), dtype=bool))
    assert len(results) == 2
    for result in results:
        assert result.mean_field_failures > 0 and math.isfinite(result.log_score)
    assert score(sim.likelihoods, solution).mean_field_failures == 0


def test_mean_field_failures_prevent_certification_but_keep_the_answer(known_block):
    config = DiscoveryParameters()
    config = replace(config, cavity=replace(config.cavity, mean_field_max_iterations=1))
    evidence = B.block_evidence(known_block.likelihoods, known_block.observed, known_block.sample_ids)
    result = discover_block(evidence, config, outlier_rate=0.0, bin_reset=B.BIN_RESET)
    assert result.founders > 0 and not result.search.unresolved
    assert "mean_field_nonconvergence" in result.search.limits
    assert not result.search.certified
    assert result.search.selected_mean_field_failures + result.search.other_mean_field_failures > 0
