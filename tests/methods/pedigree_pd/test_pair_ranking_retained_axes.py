"""Capping M2 ranking preserves the canonical child and parent-pair axes."""

from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.pedigree import CompactM1, ParentEligibility
from haplotype_reconstruction.science.pedigree.pair_bound_screen import (
    RankedPieces,
    chromosome_ranking,
    ranking_child_ranges,
    retained_pair_count,
    retained_pair_offsets,
)


def test_retained_pairs_respect_empty_rows_and_ranking_ranges_cover_the_children():
    compact = CompactM1(
        np.array([0, 3, 3, 5, 6]),
        np.array([1, 2, 3, 0, 1, 0]),
        np.full((1, 6), -2.0), np.full(4, -2.0), np.full(4, -3.0),
        np.full((1, 4), -2.0), np.full((1, 4), -3.0),
        np.array([30.0]), np.full(4, 3),
    )
    expected = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [2, 0, 1]]
    assert retained_pair_count(compact) == len(expected)
    assert_array_equal(retained_pair_offsets(compact), [0, 3, 3, 4, 4])

    ranges = ranking_child_ranges(compact, cap=2, parts=3)
    assert ranges[0][0] == 0 and ranges[-1][-1] == compact.n_samples
    assert tuple(stop for _, stop in ranges[:-1]) == tuple(first for first, _ in ranges[1:])
    params = SimpleNamespace(panel=SimpleNamespace(max_pairs_per_child=3))
    eligibility = ParentEligibility.unrestricted(("a", "b", "c", "d"))
    values, pieces = chromosome_ranking(None, compact, params, eligibility=eligibility, child_range=(2, 4))
    assert_array_equal(values, [0.0])  # Ranking is skipped for the child with one admissible pair.
    assert pieces is None


def test_ranked_material_scores_realign_to_the_released_panel_order():
    cuts = np.array([4, 11, 18])
    table = RankedPieces(
        np.array([[0, 1, 2], [0, 1, 3], [2, 0, 1]]),
        cuts,
        np.array([[-3.0, -2.0, -1.0], [-9.0, -8.0, -7.0], [-6.0, -5.0, -4.0]]),
    )
    panel = np.array([[2, 0, 1], [1, 0, 3], [0, 1, 2], [3, 0, 1]])
    # Cached scores are copied with their material cuts and missing rows are left for scoring.
    assert_array_equal(table.for_panel(panel, cuts),
                       [table.values[2], np.full(3, np.nan), table.values[0], np.full(3, np.nan)])
    assert table.for_panel(panel, np.array([4, 12, 18])) is None
