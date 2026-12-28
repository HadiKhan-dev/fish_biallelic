"""Independent full-truth checks for diploid genotype and phase scoring."""

from itertools import product

import numpy as np
import pytest

from haploom.scoring import score_diploids

HET = (0, 1)
FLIP = (1, 0)
REF = (0, 0)
ALT = (1, 1)
MISSING = (-1, -1)
CERTAIN_HET = (0, 1, 0)


def _check(score, genotypes, sites, adjacent, successive, brier):
    assert (score.genotypes, score.called_genotypes, score.missing_genotypes, score.genotype_errors) == genotypes
    hets = (score.truth_hets, score.correct_hets, score.phased_hets)
    assert (*hets, score.scored_sets, score.phase_site_errors) == sites
    assert (score.truth_pairs, score.covered_pairs, score.pair_switches) == adjacent
    assert (score.comparisons, score.switches) == successive
    # Allow normalization and summation roundoff, far below any loss contrast in these fixtures.
    assert score.genotype_brier_sum == pytest.approx(brier, rel=1e-9, abs=1e-10)


def test_identical_per_site_genotypes_cannot_establish_phase():
    # With independent-site AD (1,1) twice, both 00|11 and 01|10 fit equally well.
    truth = [[HET, HET]]
    perfect = score_diploids(truth, truth, [[CERTAIN_HET] * 2], [[1, 1]], [[0]])
    _check(perfect, (2, 2, 0, 0), (2, 2, 2, 1, 0), (1, 1, 0), (1, 0), 0)
    wrong = score_diploids(truth, [[HET, FLIP]], [[CERTAIN_HET] * 2], [[1, 1]], [[0]])
    _check(wrong, (2, 2, 0, 0), (2, 2, 2, 1, 1), (1, 1, 1), (1, 1), 0)


def test_splitting_a_reversed_tail_spends_one_truth_opportunity():
    args = ([[HET] * 4], [[HET, HET, FLIP, FLIP]], [[CERTAIN_HET] * 4], [[1] * 4])
    whole = score_diploids(*args, [[0, 0, 0]])
    split = score_diploids(*args, [[0, 1, 0]])
    _check(whole, (4, 4, 0, 0), (4, 4, 4, 1, 2), (3, 3, 1), (3, 1), 0)
    _check(split, (4, 4, 0, 0), (4, 4, 4, 2, 0), (3, 2, 0), (2, 0), 0)


@pytest.mark.parametrize(
    "middle, phased, last, counts, sites, adjacent, successive",
    [
        (FLIP, 1, HET, (3, 3, 0, 0), (3, 3, 3, 1, 1), (2, 2, 2), (2, 2)),
        (FLIP, 0, HET, (3, 3, 0, 0), (3, 3, 2, 1, 0), (2, 0, 0), (1, 0)),
        (MISSING, 0, HET, (3, 2, 1, 0), (3, 2, 2, 1, 0), (2, 0, 0), (1, 0)),
        ((-1, 1), 0, FLIP, (3, 2, 1, 0), (3, 2, 2, 1, 1), (2, 0, 0), (1, 1)),
        (REF, 1, FLIP, (3, 3, 0, 1), (3, 2, 2, 1, 1), (2, 0, 0), (1, 1)),
    ],
)
def test_lost_middle_het_can_hide_two_switches(middle, phased, last, counts, sites, adjacent, successive):
    # Same posterior for every release decision. The uncertain middle contributes 3/8 even if withheld.
    weights = [[CERTAIN_HET, (1, 2, 1), CERTAIN_HET]]
    score = score_diploids([[HET] * 3], [[HET, middle, last]], weights, [[1, phased, 1]], [[0, 0]])
    _check(score, counts, sites, adjacent, successive, 3 / 8)


@pytest.mark.parametrize("weights, loss", [((2, 3, 0), 18 / 25), (CERTAIN_HET, 2), ((1e308, 1e308, 0), 1 / 2)])
def test_wrong_call_with_varying_confidence_and_no_phase_opportunity(weights, loss):
    score = score_diploids([[REF]], [[HET]], [[weights]], [[1]], [[]])
    _check(score, (1, 1, 0, 1), (0, 0, 0, 0, 0), (0, 0, 0), (0, 0), loss)


def test_abstaining_everywhere_keeps_all_truth_and_posterior_losses():
    truth = np.array([[HET, HET]], dtype=np.uint8)
    calls = np.full((1, 2, 2), -1, dtype=np.int8)
    weights = np.array([[(0.5, 0.5, 0.0), (1.0, 0.0, 0.0)]])
    phased = np.zeros((1, 2), dtype=bool)
    breaks = np.zeros((1, 1), dtype=bool)
    for array in (truth, calls, weights, phased, breaks):
        array.flags.writeable = False
    score = score_diploids(truth, calls, weights, phased, breaks)
    _check(score, (2, 0, 2, 0), (2, 0, 0, 0, 0), (1, 0, 0), (0, 0), 5 / 2)


def test_break_across_a_homozygote_still_separates_two_singletons():
    args = ([[HET, REF, HET]], [[HET, REF, FLIP]], [[CERTAIN_HET, (1, 0, 0), CERTAIN_HET]], [[1, 0, 1]])
    _check(score_diploids(*args, [[0, 0]]), (3, 3, 0, 0), (2, 2, 2, 1, 1), (1, 1, 1), (1, 1), 0)
    _check(score_diploids(*args, [[1, 0]]), (3, 3, 0, 0), (2, 2, 2, 2, 0), (1, 0, 0), (0, 0), 0)


def test_sample_order_set_exchange_and_reference_recoding():
    truth = np.array([[HET, HET, HET, REF, HET], [HET, HET, ALT, HET, HET]])
    calls = np.array([[HET, FLIP, MISSING, REF, FLIP], [FLIP, HET, REF, HET, HET]])
    weights = np.tile(CERTAIN_HET, (2, 5, 1))
    weights[0, 2], weights[0, 3], weights[1, 2] = (1, 2, 1), (2, 1, 0), (1, 0, 0)
    phased = np.array([[1, 1, 0, 0, 1], [1, 1, 0, 1, 1]], dtype=bool)
    breaks = np.array([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=bool)
    # Tiny independent oracle. Try every assignment of the three sets to the two possible truth copies.
    orientations = ((0, 1, 1), (1, 0), (0, 0))
    best = min(
        sum(sum(x != choice for x in group) for choice, group in zip(choices, orientations, strict=True))
        for choices in product((0, 1), repeat=3)
    )
    expected = ((10, 9, 1, 1), (8, 7, 7, 3, best), (6, 3, 2), (4, 2), 3 / 8 + 2 / 9 + 2)
    inputs = (truth, calls, weights, phased, breaks)
    _check(score_diploids(*inputs), *expected)
    _check(score_diploids(*(a[::-1] for a in inputs)), *expected)
    _check(score_diploids(truth[..., ::-1], calls, weights, phased, breaks), *expected)
    calls[1, 2:] = calls[1, 2:, ::-1]
    _check(score_diploids(*inputs), *expected)
    flip = [0, 2, 3]
    truth[:, flip] = 1 - truth[:, flip]
    calls[:, flip] = np.where(calls[:, flip] < 0, -1, 1 - calls[:, flip])
    weights[:, flip] = weights[:, flip, ::-1]
    _check(score_diploids(*inputs), *expected)


@pytest.mark.parametrize(
    "field, invalid",
    [
        (0, [[HET]]),  # A lost truth marker must not silently shrink the denominator.
        (0, [[MISSING, HET]]),
        (1, [[(0, 2), HET]]),
        (2, [[(0, 0, 0), CERTAIN_HET]]),  # Even a withheld call needs posterior mass.
        (2, [[(1, -1, 1), CERTAIN_HET]]),
        (2, [[(1, np.nan, 1), CERTAIN_HET]]),
        (3, [[0, 2]]),
        (4, [[0, 0]]),
    ],
)
def test_invalid_truth_calls_weights_and_boundaries(field, invalid):
    args = [[[HET, HET]], [[MISSING, HET]], [[CERTAIN_HET] * 2], [[0, 1]], [[0]]]
    args[field] = invalid
    with pytest.raises(ValueError):
        score_diploids(*args)


@pytest.mark.parametrize("field", range(5))
def test_masked_values_cannot_turn_into_scored_data(field):
    # Masked arrays retain plausible underlying values. Plain asarray would
    # turn an unknown or withheld middle genotype into a correct call.
    args = [[[HET] * 3], [[HET] * 3], [[CERTAIN_HET] * 3], [[1] * 3], [[0, 0]]]
    masked = np.ma.array(args[field])
    masked[0, 1] = np.ma.masked
    args[field] = masked
    with pytest.raises(ValueError, match="masked"):
        score_diploids(*args)


@pytest.mark.parametrize("per_site", [False, True])
def test_stacked_samples_or_sites_keep_their_masks(per_site):
    truth = np.array([[HET, FLIP]], dtype=np.uint8)
    calls = np.ma.array(truth, mask=False)
    calls[0, 0, 1] = np.ma.masked
    rows = [tuple(calls[0])] if per_site else [calls[0]]
    with pytest.raises(ValueError, match="masked"):
        score_diploids(truth, rows, [[CERTAIN_HET] * 2], [[1, 1]], [[0]])


def test_sample_grant_keeps_boundaries_and_restores_caller_threads():
    from numba import get_num_threads

    truth = np.tile(np.array(HET, np.int8), (15, 4, 1))
    calls = truth.copy()
    calls[:, 2:] = FLIP
    phase = np.ones((15, 4), dtype=bool)
    breaks = np.zeros((15, 3), dtype=bool)
    breaks[:8, 1] = True
    weights = np.tile(np.array(CERTAIN_HET, float), (15, 4, 1))
    args = truth, calls, weights, phase, breaks
    before = get_num_threads()
    for team in {1, min(before, 2)}:
        result = score_diploids(*args, threads=team)
        _check(result, (60, 60, 0, 0), (60, 60, 60, 23, 14), (45, 37, 7), (37, 7), 0)
        assert get_num_threads() == before
        assert all(a.flags.writeable for a in args)
        # Withhold the final call. Its weights still need checking on its worker.
        calls[-1, -1] = MISSING
        weights[-1, -1, 0] = np.inf
        with pytest.raises(ValueError):
            score_diploids(*args, threads=team)
        assert get_num_threads() == before
        calls[-1, -1] = FLIP
        weights[-1, -1] = CERTAIN_HET
    with pytest.raises(ValueError, match="threads"):
        score_diploids(*args, threads=0)


def test_complex_mass_cannot_be_projected_onto_a_real_genotype():
    masses = [[[1 + 2j, 0, 0]]]
    for weights in (masses, np.asarray(masses)):
        with pytest.raises(ValueError):
            score_diploids([[REF]], [[REF]], weights, [[0]], [[]])
