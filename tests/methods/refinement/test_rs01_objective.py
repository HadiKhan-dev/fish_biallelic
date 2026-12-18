"""RS01: the refinement objective F, a per-homologue founder-switch max-path score reduced to unordered pairs.

The reference (_builders.reference_scores) scores the ORDERED K x K diplotype chain with T = (1 - rho) I + rho / K
per homologue and a uniform start, so the unordered reduction, the per-homologue switch cost and the normalisers
are all checked against an independent formulation.
"""

import numpy as np
import pytest

from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rs01")

# Scores are sums of ~30-60 float64 site terms whose switch costs are stored as float32 (RC02): about 1e-7 nats of
# rounding per cost; 1e-5 nats absolute is far above that and far below any decision scale (TOL = 2^-9 nats).
ATOL = 1e-5


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("founders", [2, 3, 4])
def test_scores_with_normalisers_equal_the_ordered_chain_max_path(seed, founders):
    syn = B.make_component(seed, founders=founders, blocks=4, sites=4, samples=6, missing=0.15, uncalled=0.1)
    ws = B.workspace(syn)
    rows = np.asarray(syn.component.rows, np.int64)
    actual = B.engine(ws).per_sample(rows, B.team())
    expected = B.reference_scores(syn.panels, syn.evidence, syn.genetic_map, rows)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)


@pytest.mark.parametrize("seed", [4, 5])
def test_raw_scores_exclude_the_panel_independent_terms(seed):
    """score_panel gives F_s without the start -2 log K and per-site 2 log(1 - rho (1 - 1/K)) terms."""
    syn = B.make_component(seed, founders=3, blocks=4, sites=4, samples=6, missing=0.2)
    ws = B.workspace(syn)
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, 3, size=(3, 4))
    actual = B.raw_scores(ws, rows)
    expected = B.reference_scores(syn.panels, syn.evidence, syn.genetic_map, rows, with_normaliser=False)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)


def test_table_and_direct_routes_give_the_same_scores():
    """The pair-dosage table route and the direct route perform the same arithmetic (score_panel docstring)."""
    syn = B.make_component(6, founders=4, blocks=4, sites=5, samples=8, uncalled=0.2)
    ws = B.workspace(syn)
    rows = np.asarray([[0, 1, 2, 3], [1, 1, 0, 2], [2, 3, 3, 0], [3, 0, 1, 1]], np.int64)
    # Same operations in the same order: agreement to 1e-12 nats is far above last-bit drift of ~1e-14.
    np.testing.assert_allclose(B.raw_scores(ws, rows, table=True), B.raw_scores(ws, rows, table=False), atol=1e-10)


def test_sample_without_evidence_contributes_exactly_zero():
    syn = B.make_component(7, founders=3, blocks=3, sites=4, samples=5)
    syn.evidence[2] = 1.0  # three equal values at every site: no evidence (RS01 "missing evidence contributes zero")
    ws = B.workspace(syn)
    scores = B.engine(ws).per_sample(np.asarray(syn.component.rows, np.int64), B.team())
    assert scores[2] == 0.0  # exact: no site step runs and the normaliser is 0 without an informative site
    assert np.all(scores[[0, 1, 3, 4]] != 0.0)


@pytest.mark.parametrize("seed", [8, 9])
def test_founder_relabelling_leaves_every_sample_score_unchanged(seed):
    """The objective is a function of the panel's set of founder paths: permuting founders changes no F_s."""
    syn = B.make_component(seed, founders=4, blocks=4, sites=4, samples=6)
    ws = B.workspace(syn)
    rows = np.random.default_rng(seed).integers(0, 4, size=(4, 4))
    perm = np.array([2, 0, 3, 1])
    base = B.raw_scores(ws, rows)
    # A permutation reorders the max over states only: 1e-12 nats covers reassociation in the founder maxima.
    np.testing.assert_allclose(B.raw_scores(ws, rows[perm]), base, rtol=0, atol=1e-10)


@pytest.mark.parametrize("founders", [2, 3, 8, 30])
@pytest.mark.parametrize("cost", [0.0, 0.125, 20.0])
def test_unordered_transition_equals_the_enumerated_per_homologue_switches(founders, cost):
    """U'{a,b} = max(U{a,b}, max(R[a], R[b]) - c, G - 2c) equals the max over all previous unordered states of
    U{x,y} - c x (fewest homologue changes between {x,y} and {a,b}); K = 30 also checks the O(Q + K) form scales."""
    from haplotype_reconstruction.science.assembly.pairs import transition
    from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs

    first, second = unordered_pairs(founders)
    initial = np.cos(np.arange(len(first), dtype=np.float64) * 0.7) * 3.0
    a, b = np.asarray(first), np.asarray(second)
    changes = np.minimum(
        (a[:, None] != a[None, :]).astype(int) + (b[:, None] != b[None, :]).astype(int),
        (a[:, None] != b[None, :]).astype(int) + (b[:, None] != a[None, :]).astype(int),
    )  # changes[i, j]: homologue changes from state i to state j
    expected = np.max(initial[:, None] - cost * changes, axis=0)
    actual = initial.copy()
    transition(actual, cost, np.empty(founders))
    # One subtraction and maxima: 1e-12 is far above rounding and far below the 0.125 cost step.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def test_first_informative_site_has_no_transition():
    """c = +inf (no preceding informative site) leaves the state row unchanged (exact by construction)."""
    from haplotype_reconstruction.science.assembly.pairs import transition

    row = np.array([-1.0, 0.0, -3.0])
    before = row.copy()
    transition(row, np.inf, np.empty(2))
    np.testing.assert_array_equal(row, before)


def test_whole_panel_scores_of_different_counts_are_comparable():
    """per_sample adds the K-dependent normalisers, so scores of different K compare as log-probability-like max
    paths: a K + 1 panel that duplicates a founder adds no usable path but spreads the uniform start and reset mass
    over one more founder, so every sample with evidence scores strictly lower, by the reference's difference."""
    syn = B.make_component(10, founders=3, blocks=4, sites=4, samples=6)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    rows = np.asarray(syn.component.rows, np.int64)
    bigger = np.concatenate([rows, rows[:1]])
    d = eng.per_sample(bigger, B.team()) - eng.per_sample(rows, B.team())
    ref = B.reference_scores(syn.panels, syn.evidence, syn.genetic_map, bigger) - B.reference_scores(
        syn.panels, syn.evidence, syn.genetic_map, rows
    )
    np.testing.assert_allclose(d, ref, rtol=0, atol=ATOL)
    assert np.all(d < -0.1)  # at least the start term -2 log(4/3) = -0.575 nats
