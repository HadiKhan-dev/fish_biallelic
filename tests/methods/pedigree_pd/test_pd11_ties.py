"""PD11: tie-aware winners (the first strict finite maximum and the runner-up; abstain within the magnitude-aware
tolerance, exact ties included; never resolve by row index), rank groups anchored at their first value, and the
full-fit tie census (resampled selections record nothing)."""

import numpy as np
import pytest

from haplotype_reconstruction.core.ties import TieCounter
from haplotype_reconstruction.science.pedigree import ties
from haplotype_reconstruction.science.pedigree.numerical_parameters import WINNER_NUMERICS

pytestmark = pytest.mark.method_unit("pd11")

EPS = np.finfo(np.float64).eps


def test_tolerance_is_magnitude_aware_with_an_absolute_floor():
    assert ties.winner_tolerance(1.0) == WINNER_NUMERICS.noise_floor == 2.0**-15
    big = 1e12
    assert ties.winner_tolerance(big) == 512 * EPS * big
    assert ties.winner_tolerance(big) > 2.0**-15


@pytest.mark.parametrize("scale", [1.0, 50.0, 1e12])
def test_margin_at_the_tolerance_is_a_tie_and_just_above_is_a_winner(scale):
    rows = np.arange(3)
    second, third = -scale, -2.0 * scale
    tol = ties.winner_tolerance(2.0 * scale)  # the largest finite magnitude among the scores is 2 x scale
    for best, expected in ((second + tol * 0.5, None), (second + tol * 4, 1)):
        scores = np.array([second, best, third])
        row, margin = ties.unique_finite_winner(rows, scores)
        assert row == expected
        assert margin == pytest.approx(best - second)


def test_exact_ties_abstain_whatever_their_position():
    scores = np.array([-3.0, 1.0, 1.0, -np.inf])
    for permutation in ([0, 1, 2, 3], [2, 3, 1, 0], [1, 0, 3, 2]):
        rows = np.array(permutation)
        row, margin = ties.unique_finite_winner(rows, scores)
        assert row is None and margin == 0.0


def test_first_strict_maximum_wins_and_nonfinite_values_are_ignored():
    scores = np.array([np.nan, 2.0, -np.inf, 5.0, np.inf, 1.0])
    rows = np.array([0, 1, 2, 3, 5])  # row 4 (+inf) not among the candidates
    row, margin = ties.unique_finite_winner(rows, scores)
    assert row == 3 and margin == 3.0
    assert ties.unique_finite_winner(np.array([0, 2]), scores) == (None, 0.0)  # no finite value
    assert ties.unique_finite_winner(np.array([1, 2]), scores) == (1, np.inf)  # a single finite value


def test_tie_census_counts_full_fit_decisions_only_on_request():
    counter = TieCounter()
    scores = np.array([1.0, 1.0 + 2.0**-17, -4.0])
    ties.unique_finite_winner(np.arange(3), scores, key="state/c0", counter=counter)
    ties.unique_finite_winner(np.arange(3), np.array([0.0, 3.0, 1.0]), key="state/c1", counter=counter)
    ties.unique_finite_winner(np.arange(3), scores)  # no key: nothing recorded
    entries = {e.kind: e for e in counter.record().entries}
    assert entries["pedigree.winner"].decisions == 2
    assert entries["pedigree.winner"].inside_tie == 1
    # the first tie sits inside the absolute floor but above 512 ULP: also counted as a noise-floor tie
    assert entries["pedigree.winner.noise_floor"].decisions == 1


def test_rank_groups_anchor_at_their_first_value():
    """Values a, a - 0.9 tol, a - 1.8 tol: the second joins the first's group, the third (within tol of the second
    but not of the first) starts a new group; evidence (n - average rank)/n, normalised."""
    tol = ties.NOISE_FLOOR
    a = 3.0
    values = np.array([a - 1.8 * tol, a, a - 0.9 * tol, a - 50.0])
    got = ties.tied_rank_probabilities(values)
    ranks = np.array([2.0, 0.5, 0.5, 3.0])  # group {a, a - 0.9 tol} shares rank (0 + 1)/2
    expected = (4 - ranks) / 4
    np.testing.assert_allclose(got, expected / expected.sum(), rtol=1e-9)
    assert ties.tied_rank_probabilities(np.array([7.0])).tolist() == [1.0]


def test_full_fit_tie_census_has_its_own_informative_unit_scope(family_decision):
    """The decision's census holds the full fit's winner decisions (state and identity scans of each child) and the
    informative-unit scans under their own kind; resampled fits add nothing."""
    entries = {e.kind: e for e in family_decision.tie_events.entries}
    n = len(family_decision.scores.sample_ids)
    h = len(family_decision.scores.contigs)
    assert entries["pedigree.informative_unit.winner"].decisions == n * h
    # one state scan per child, plus one identity scan per child whose chosen state has several finite candidates
    # (an M0 state has one row and records no scan); no cycle in this fixture
    several = int(np.count_nonzero(family_decision.full.local_state > 0))
    assert entries["pedigree.winner"].decisions == n + several
    assert set(entries) <= {"pedigree.winner", "pedigree.winner.noise_floor", "pedigree.informative_unit.winner",
                            "pedigree.informative_unit.winner.noise_floor"}
