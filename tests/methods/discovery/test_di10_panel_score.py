"""DI10 panel score: the marginal likelihood of a fitted panel (docs/methods/discovery.md#di10): the copying model's
forward likelihood with local selection's copy frequencies, the proper K prior and the rows' code under the cohort law."""

import math

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.core.ties import BlockQuanta
from haplotype_reconstruction.science.discovery.marginal import (
    ScoreWorkspace,
    copy_frequencies,
    score_solutions,
    uniform_intervals,
)
from haplotype_reconstruction.science.discovery.panel import canonical_solution, compact_ties
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.discovery.run import discover_block
from haplotype_reconstruction.science.shared.copying_model import PreparedBlock, log_likelihood
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE

# The unexplained copy's mass of these fixtures (a fixture value; the pipeline estimates it per contig).
COPY_MASS = 0.01

pytestmark = pytest.mark.method_unit("di10")

QUANTA = BlockQuanta.floors()
# Sums over <= 40 samples x 60 sites in another order: 1e-9 relative is far above last-bit drift and far below any
# score difference the search resolves (2^-10 nats).
SCORE = dict(rtol=1e-9, atol=1e-10)


def build_solution(rows, pairs):
    """A canonical FixedKSolution of canonical ``rows`` with each sample's one state ``pairs`` int[N, 2]."""
    rows = np.asarray(rows, dtype=np.int64)
    k = len(rows)
    every = B.states(k)
    n = len(pairs)
    mask = np.zeros((n, len(every)), dtype=np.uint8)
    assignments = np.asarray(pairs, dtype=np.int64)
    for s, pair in enumerate(assignments):
        mask[s, every.index(tuple(int(x) for x in pair))] = 1
    slots = (assignments >= k).sum(axis=1).astype(np.int64)
    offsets, states = compact_ties(mask)
    solution = canonical_solution((rows, assignments, np.zeros(n), slots, 1, 0.0, offsets, states), None, QUANTA)
    np.testing.assert_array_equal(solution.haplotypes, rows)
    return solution


def workspace(likelihoods, observed, cohort=None, intervals=None):
    length = likelihoods.shape[1]
    intervals = np.full(length - 1, 1e-4) if intervals is None else intervals
    return ScoreWorkspace(likelihoods, observed, intervals, COPY_MASS, cohort=cohort)


def test_score_is_the_forward_likelihood_plus_the_k_prior_minus_the_code():
    """log_score = log p(G | H, f) - log K - log(K + 1) - C(H), f the copy frequencies (copy_frequencies); without a cohort an
    allele is a fair coin, C(H) = K L log 2 - log K!."""
    sim = B.simulate_block(4, n=20, length=24, k=3)
    rows = np.array(sorted(sim.founders.tolist()))
    order = {tuple(row): index for index, row in enumerate(rows.tolist())}
    pairs = np.array([[order[tuple(sim.founders[a])], order[tuple(sim.founders[b])]] for a, b in sim.pairs])
    pairs = np.sort(pairs, axis=1)
    solution = build_solution(rows, pairs)
    space = workspace(sim.likelihoods, sim.observed)
    result = score_solutions(space, [solution], np.ones(20, dtype=bool))[0]
    prepared = PreparedBlock(sim.likelihoods, sim.observed, np.full(23, 1e-4), COPYING_RATE, COPY_MASS)
    expected = log_likelihood(rows, copy_frequencies(pairs, 3), prepared)
    np.testing.assert_allclose(result.log_likelihood, expected, **SCORE)
    # Tolerance above float ULP/FMA/SIMD drift, well below score decision scale.
    np.testing.assert_allclose(result.log_k_prior, -math.log(3) - math.log(4), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(result.log_set_code, -(3 * 24 * math.log(2.0) - math.lgamma(4.0)), **SCORE)
    np.testing.assert_allclose(result.log_score, result.log_likelihood + result.log_k_prior + result.log_set_code,
                               **SCORE)


def test_copy_frequencies_take_one_extra_count_spread_uniformly():
    """(c_k + 1/K) / (C + 1), local selection's frequency law; the unexplained copy (index K) is not counted."""
    assignments = np.array([[0, 0], [0, 1], [1, 3], [3, 3]])
    expected = (np.array([3.0, 2.0, 0.0]) + 1.0 / 3.0) / 6.0
    # Tolerance above float ULP/FMA/SIMD drift, well below frequency scale.
    np.testing.assert_allclose(copy_frequencies(assignments, 3), expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("sites, centre_gap", [(41, 10.0), (5, 4.0), (11, 9.6), (12, 10.0)])
def test_uniform_intervals_reproduce_the_bin_reset(sites, centre_gap):
    """Evenly spaced sites whose copying reset between the fixed-K model's bin centres is the block's bin reset:
    uniform 10-site bins with smooth single-to-two-bin gap blending across ``snps_per_bin`` (D04-41 + D03-63)."""
    from haplotype_reconstruction.science.discovery.fixed_k.workspace import bin_layout
    from haplotype_reconstruction.science.shared.copying import typical_bin_gap

    expected = typical_bin_gap([np.arange(sites, dtype=float)], bin_layout(sites, 10)[0])
    # Tolerance above float arithmetic rounding, well below site-spacing scale.
    np.testing.assert_allclose(expected, centre_gap, rtol=1e-9, atol=1e-10)
    for reset in (1e-4, 0.01, 0.3):
        gap = uniform_intervals(sites, reset, 10)
        assert gap.shape == (sites - 1,) and np.all(gap == gap[0])
        # Tolerance above float ULP/FMA/SIMD drift, well below reset probability scale.
        np.testing.assert_allclose(-math.expm1(-COPYING_RATE * gap[0] * expected), reset, rtol=1e-9, atol=1e-10)
    assert uniform_intervals(1, 0.01, 10).shape == (0,) and uniform_intervals(0, 0.01, 10).shape == (0,)


def test_forward_likelihood_matches_an_exhaustive_path_sum():
    """The panel score's likelihood is the sum over every ordered pair of copying paths (each homologue a founder row
    or the unexplained copy; at each site it keeps its state with probability 1 - r and redraws from
    pi = ((1 - w) f, w) with probability r; the unexplained copy's allele is ALT with the sample's cohort frequency,
    two unexplained copies draw the cohort genotype; an unobserved cell emits 1), computed here by enumeration on a
    tiny block with unequal intervals, an asymmetric cohort law and unequal frequencies."""
    import itertools

    rng = np.random.default_rng(11)
    n, length, w = 3, 3, 0.2
    rows = np.array([[0, 1, 1], [1, 0, 1]])
    frequencies = np.array([0.7, 0.3])
    likelihoods = rng.dirichlet(np.ones(3), size=(n, length))
    observed = np.ones((n, length), dtype=bool)
    observed[1, 1] = False
    cohort = rng.uniform(0.05, 0.45, size=(n, length, 2))  # (q0, q2) homozygote shares
    intervals = np.array([0.03, 0.2])
    prepared = PreparedBlock(likelihoods, observed, intervals, COPYING_RATE, w, cohort=cohort)
    pi = np.append((1 - w) * frequencies / frequencies.sum(), w)
    r = -np.expm1(-COPYING_RATE * intervals)

    def emission(s, site, a, b):
        if not observed[s, site]:
            return 1.0
        g = likelihoods[s, site]
        q0, q2 = cohort[s, site]
        q1 = 1.0 - q0 - q2
        f = q2 + 0.5 * q1
        if a == 2 and b == 2:
            return q0 * g[0] + q1 * g[1] + q2 * g[2]
        if a == 2 or b == 2:
            x = rows[b if a == 2 else a, site]
            return (1 - f) * g[x] + f * g[x + 1]
        return g[rows[a, site] + rows[b, site]]

    def step(state, previous, site):
        return (1 - r[site - 1]) * (state == previous) + r[site - 1] * pi[state]

    expected = 0.0
    for s in range(n):
        total = 0.0
        for path in itertools.product(range(3), repeat=2 * length):
            a, b = path[:length], path[length:]
            p = pi[a[0]] * pi[b[0]] * emission(s, 0, a[0], b[0])
            for site in range(1, length):
                p *= step(a[site], a[site - 1], site) * step(b[site], b[site - 1], site) * emission(s, site, a[site], b[site])
            total += p
        expected += math.log(total)
    # 3^6 paths of a few products each, summed in another order: 1e-9 relative.
    np.testing.assert_allclose(log_likelihood(rows, frequencies, prepared), expected, rtol=1e-9)


@pytest.mark.parametrize("seed", range(3))
def test_the_true_count_wins_on_a_known_block(seed):
    """On a clean block of three distinct founders the search's preferred count is three (the criterion's optimum
    tracks the truth, as the lab's truth check found on the benchmark designs)."""
    sim = B.simulate_block(seed, n=40, length=60, k=3, depth=4.0)
    evidence = B.block_evidence(sim.likelihoods, sim.observed, sim.sample_ids)
    result = discover_block(evidence, DiscoveryParameters(), outlier_rate=0.0, bin_reset=B.BIN_RESET)
    assert result is not None and result.latent.shape[0] == 3


def test_the_score_does_not_depend_on_the_candidate_map():
    """Independent candidates scored on a concurrent map give the scores of a sequential one."""
    from concurrent.futures import ThreadPoolExecutor

    sim = B.simulate_block(7, n=16, length=20, k=2)
    rows = np.array(sorted(sim.founders.tolist()))
    pairs = [build_solution(rows, np.sort(np.array([[0, 1]] * 16), axis=1)),
             build_solution(rows, np.sort(np.array([[0, 0]] * 8 + [[1, 1]] * 8), axis=1))]
    serial = score_solutions(workspace(sim.likelihoods, sim.observed), pairs, np.ones(16, dtype=bool))
    with ThreadPoolExecutor(2) as pool:
        space = ScoreWorkspace(sim.likelihoods, sim.observed, np.full(19, 1e-4), COPY_MASS, threads=2,
                               map_work=pool.map)
        parallel = score_solutions(space, pairs, np.ones(16, dtype=bool))
    # Parallel and serial scoring agree above float ULP/FMA/SIMD drift, well below score decision scale.
    np.testing.assert_allclose([p.log_score for p in parallel], [s.log_score for s in serial], rtol=1e-9, atol=1e-10)
