"""FP04: the exact sample block (sources + children's gauge) and its Viterbi tie rule: incumbents kept within the tie
threshold, gauge zero at the start and continuity at inner bins, current sources with zero gauge at the final bin,
the retained argument's score continuing the recurrence, scan reversal changing only arbitrary preferences, and
scratch marks reset after use. (Optimality against brute-force enumeration is FP25.)"""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.contracts.phase import PhaseRates
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp04")


def _flat_rates(B, theta_m=0.1):
    return PhaseRates(np.full(B - 1, 0.1), np.full(B - 1, theta_m), np.full(B - 1, 0.01), np.full(B - 1, 0.2))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("incumbent", [(0, 0), (2, 1), (1, 2), (2, 2)])
def test_exactly_tied_constant_paths_keep_the_incumbent_in_both_conventions(reverse, incumbent):
    """All-zero emissions make every constant label path score exactly the same (identical float terms); the block
    keeps the sample's current labels whatever the scan order."""
    S, B = 3, 5
    model = fb.label_model(np.zeros((1, S, S, B)), [[-1, -1]], _flat_rates(B), reverse=reverse)
    model.X[0, 0], model.X[0, 1] = incumbent
    path0, path1, gpath, _ = model.block(0)
    assert path0.tolist() == [incumbent[0]] * B
    assert path1.tolist() == [incumbent[1]] * B
    assert gpath.tolist() == [0] * B


@pytest.mark.parametrize("reverse, expected", [(False, 1), (True, 2)])
def test_ties_without_the_incumbent_go_to_the_lowest_index_or_the_highest_under_reversal(reverse, expected):
    """Labels 1 and 2 explain the data equally (0 nats) and label 0 does not (-5 nats): the four constant pairs over
    {1, 2} tie exactly. The incumbent (0, 0) is not among them, so the remaining arbitrary preference decides: the
    lowest index by default, the highest under the explicit reversal."""
    S, B = 3, 4
    E = np.full((1, S, S, B), -5.0)
    E[0, 1:, 1:, :] = 0.0
    model = fb.label_model(E, [[-1, -1]], _flat_rates(B), reverse=reverse)
    path0, path1, _, _ = model.block(0)
    assert path0.tolist() == [expected] * B and path1.tolist() == [expected] * B


@pytest.mark.parametrize("reverse", [False, True])
def test_gauge_starts_at_zero_and_keeps_continuity_when_children_cannot_tell(reverse, rng):
    """A homozygous parent (labels 1, 1) with theta_m = 1/2 on every edge: every gauge path scores exactly the same
    (the child's copied labels do not change and chain stay/switch terms are equal). The gauge stays 0 throughout:
    zero at bin 0, continuity at inner bins and the zero-gauge preference at the final bin."""
    S, B = 3, 6
    E = np.zeros((2, S, S, B))
    E[0] = -8.0
    E[0, 1, 1] = 0.0  # the parent is clearly (1, 1)
    E[1] = fb.symmetric_emissions(rng, 1, S, B)[0]
    rates = _flat_rates(B, theta_m=0.5)
    model = fb.label_model(E, [[-1, -1], [0, -1]], rates, reverse=reverse)
    model.X[0] = 1
    model.V[1, 0] = rng.integers(0, 2, B)  # an arbitrary chain for the child
    model.X[1, 0] = 1
    path0, path1, gpath, _ = model.block(0)
    assert path0.tolist() == [1] * B and path1.tolist() == [1] * B
    assert gpath.tolist() == [0] * B


def test_retained_incumbent_score_not_the_numerical_maximum_continues_the_recurrence():
    """With a tie threshold of 0.5 nats, the incumbent constant path (0, 0) is within 0.4 nats of the better (1, 1)
    path and is kept; the block reports the retained path's own score, below the numerical maximum."""
    S, B = 2, 3
    E = np.full((1, S, S, B), -10.0)
    E[0, 0, 0, :] = 0.0
    E[0, 1, 1, :] = 0.4 / B  # 0.4 nats better over the whole path, within the 0.5-nat tie threshold
    rates = _flat_rates(B)
    config = PhaseParameters(tie_quantum=0.5)
    model = fb.label_model(E, [[-1, -1]], rates, config)
    path0, path1, _, score = model.block(0)
    assert path0.tolist() == [0] * B and path1.tolist() == [0] * B
    reference = fb.Reference(E, [[-1, -1]], rates, config)
    X = np.zeros((1, 2, B), dtype=np.int64)
    # a free sample's block score is its own terms (its uniform start is a constant)
    np.testing.assert_allclose(score, reference.sample_terms(0, X, model.V), rtol=0, atol=1e-10)
    best = reference.sample_terms(0, np.ones((1, 2, B), dtype=np.int64), model.V)
    assert best - score == pytest.approx(0.4, abs=1e-10)  # the maximum is 0.4 nats above what is retained
    # with the default 1e-9 threshold the better path wins
    strict = fb.label_model(E, [[-1, -1]], rates)
    p0, p1, _, s = strict.block(0)
    assert p0.tolist() == [1] * B and p1.tolist() == [1] * B
    np.testing.assert_allclose(s, best, rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", [31, 32, 33])
def test_scan_reversal_changes_only_arbitrary_preferences(seed):
    """Both conventions reach block optima of equal objective with the same unordered label pairs; they may differ
    only by exact symmetries (e.g. an unlinked parent's homologue order with its children's chains flipped, or the
    gauge over a child's not-a-copy run)."""
    rng = np.random.default_rng(seed)
    par = [[-1, -1], [-1, -1], [0, 1], [2, -1]]
    S, B = 3, 6
    E = fb.symmetric_emissions(rng, 4, S, B, scale=3.0)
    rates = fb.random_rates(rng, B)
    reference = fb.Reference(E, par, rates)
    X, V = fb.random_state(rng, par, S, B)
    for n in range(4):
        outcomes = []
        for convention in (False, True):
            model = fb.label_model(E, par, rates, reverse=convention)
            model.X[:], model.V[:] = X, V
            kinds = model.kinds(n)
            model.apply(n, *model.block(n, kinds)[:3], kinds)
            outcomes.append((model.X.copy(), model.V.copy()))
        (Xa, Va), (Xb, Vb) = outcomes
        np.testing.assert_allclose(reference.objective(Xa, Va), reference.objective(Xb, Vb), rtol=0, atol=1e-9)
        np.testing.assert_array_equal(np.sort(Xa, axis=1), np.sort(Xb, axis=1))


def test_descendant_scratch_marks_are_reset_after_every_block(rng):
    par = [[-1, -1], [-1, -1], [0, 1], [2, -1], [3, 0]]
    S, B = 3, 5
    model = fb.label_model(fb.symmetric_emissions(rng, 5, S, B), par, fb.random_rates(rng, B))
    X, V = fb.random_state(rng, par, S, B)
    model.X[:], model.V[:] = X, V
    for n in range(5):
        model.block(n)
        assert np.all(model.mark == -1)


def test_block_space_has_the_documented_state_counts(rng):
    """A linked slot has S + 2 states (copy of either parental homologue, or not a copy with each label), a free slot
    S labels, and a sample with children carries a two-state gauge: the returned paths stay inside those ranges."""
    par = [[-1, -1], [0, -1], [1, 0]]
    S, B = 3, 8
    E = fb.symmetric_emissions(rng, 3, S, B, scale=4.0)
    model = fb.label_model(E, par, fb.random_rates(rng, B))
    X, V = fb.random_state(rng, par, S, B, not_copy=0.3)
    model.X[:], model.V[:] = X, V
    for n, ranges in ((0, (S, S, 2)), (1, (S + 2, S, 2)), (2, (S + 2, S + 2, 1))):
        paths = model.block(n)[:3]
        for path, size in zip(paths, ranges):
            assert path.min() >= 0 and path.max() < size
        assert paths[2][0] == 0
    assert math.isfinite(model.block(0)[3])
