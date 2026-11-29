"""RS02: secondary keys of maximum-score paths: the lexicographic switch cost and the integer switch count.

Hand inputs use dyadic values (multiples of 1/8), so every sum is exact in binary floating point and exact score
ties in the enumeration are the ties the recursion sees.
"""

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rs02")


def _routes(founders, cost):
    """Every (previous state, homologue changes) route into every unordered state, both homologue matchings."""
    from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs

    first, second = unordered_pairs(founders)
    states = list(zip(first.tolist(), second.tolist()))
    routes = []
    for a, b in states:
        options = []
        for i, (x, y) in enumerate(states):
            for changes in (int(a != x) + int(b != y), int(a != y) + int(b != x)):
                options.append((i, changes))
        routes.append(options)
    return states, routes


@pytest.mark.parametrize("founders", [2, 4])
@pytest.mark.parametrize("cost", [0.0, 0.125, 2.0])
def test_switch_count_is_the_fewest_among_exact_maximisers(founders, cost):
    from haplotype_reconstruction.science.assembly.refinement.objective import transition_count

    states, routes = _routes(founders, cost)
    rng = np.random.default_rng(founders * 10 + int(cost * 8))
    initial = rng.integers(0, 3, size=len(states)).astype(np.float64)  # many exact ties
    counts = rng.integers(0, 9, size=len(states)).astype(np.int64)
    expected_v, expected_k = [], []
    for options in routes:
        scored = [(initial[i] - cost * c, int(counts[i]) + c) for i, c in options]
        best = max(v for v, _ in scored)
        expected_v.append(best)
        expected_k.append(min(k for v, k in scored if v == best))  # exact: dyadic arithmetic
    row, cnt = initial.copy(), counts.copy()
    transition_count(row, cnt, cost, np.empty(founders), np.empty(founders, np.int64))
    np.testing.assert_array_equal(row, expected_v)  # exact: dyadic values
    np.testing.assert_array_equal(cnt, expected_k)


@pytest.mark.parametrize("founders", [2, 3, 5])
@pytest.mark.parametrize("cost", [0.125, 2.0])
def test_lexicographic_switch_cost_is_the_lowest_among_exact_maximisers(founders, cost):
    from haplotype_reconstruction.science.assembly.refinement.objective import transition_lex

    states, routes = _routes(founders, cost)
    rng = np.random.default_rng(founders * 7 + int(cost * 8))
    initial = rng.integers(0, 3, size=len(states)).astype(np.float64)
    carried = rng.integers(0, 6, size=len(states)).astype(np.float64) * 0.125
    expected_v, expected_c = [], []
    for options in routes:
        scored = [(initial[i] - cost * c, carried[i] + cost * c) for i, c in options]
        best = max(v for v, _ in scored)
        expected_v.append(best)
        expected_c.append(min(k for v, k in scored if v == best))
    row, cst = initial.copy(), carried.copy()
    transition_lex(row, cst, cost, np.empty(founders), np.empty(founders))
    np.testing.assert_array_equal(row, expected_v)  # exact: dyadic values
    np.testing.assert_array_equal(cst, expected_c)


def test_plain_and_switch_count_recursions_give_bitwise_equal_scores():
    """The secondary keys use exact score equality and never move the primary score (RS02)."""
    from haplotype_reconstruction.science.assembly.refinement.objective import score_direct, score_switches_direct
    from haplotype_reconstruction.science.assembly.refinement.objective import selected_alleles

    syn = B.make_component(61, founders=3, blocks=4, sites=5, samples=6, missing=0.2)
    ws = B.workspace(syn)
    for rows in (np.asarray(syn.component.rows, np.int64), np.array([[0, 1, 2, 0], [1, 1, 0, 2], [2, 0, 1, 1]])):
        haps = selected_alleles(ws.leaves, ws.offsets, np.ascontiguousarray(rows, np.int64))
        win = ws.windows.view(3)
        plain = score_direct(haps, win, 0, ws.samples)
        scores, switches = score_switches_direct(haps, win, 0, ws.samples)
        np.testing.assert_array_equal(scores, plain)  # documented bitwise equality
        assert np.all(switches >= 0)


def test_minimum_switches_count_the_homologue_changes_a_clean_sample_needs():
    """Two complementary founders and error-free evidence: a sample needs exactly the homologue changes of its
    diplotype (a change of both homologues counts two), and none when its diplotype is constant."""
    from haplotype_reconstruction.science.assembly.refinement.objective import score_switches_direct, selected_alleles

    # Give each ancestry segment enough evidence to pay for its entry and exit transitions.
    blocks, sites = 4, 24
    truth = np.repeat(np.array([[0], [1]], np.int8), blocks * sites, axis=1)
    labels = np.array(
        [
            [[0] * 4, [0] * 4],  # {0,0} throughout: 0
            [[0] * 4, [1] * 4],  # {0,1} throughout: 0
            [[0, 0, 1, 1], [0, 0, 1, 1]],  # {0,0} -> {1,1}: both homologues change once: 2
            [[0, 0, 0, 0], [0, 0, 1, 1]],  # {0,0} -> {0,1}: 1
            [[0, 1, 0, 1], [0, 0, 0, 0]],  # three changes of one homologue: 3
        ]
    )
    syn = B.make_component(62, founders=2, blocks=blocks, sites=sites, truth=truth, labels=labels, error=0.001)
    ws = B.workspace(syn)
    haps = selected_alleles(ws.leaves, ws.offsets, np.asarray(syn.component.rows, np.int64))
    _, switches = score_switches_direct(haps, ws.windows.view(2), 0, ws.samples)
    np.testing.assert_array_equal(switches, [0, 0, 2, 1, 3])
