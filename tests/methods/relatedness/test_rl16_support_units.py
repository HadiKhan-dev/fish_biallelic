"""rl16: support units on the working map. The family sites of every contig are pooled into one axis in configured
contig order (each contig's first site at the running offset, no gap between contigs), partitioned mirror-symmetrically
onto a center-anchored fixed-width ``unit`` grid (``split_center_anchored``, D03-38; empty buckets omitted; units may
straddle contigs); each occupied unit's weight is bounded by exact telescoping midpoint cuts between adjacent occupied
units so weights sum to the axis length and reverse identically under axis reversal; an axis of no length is one unit
of weight 1."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.run import ContigTerms, concatenate_terms, support_axis
from haplotype_reconstruction.science.shared.material import partition_coordinates
from haplotype_reconstruction.science.shared.symmetry import split_center_anchored

pytestmark = pytest.mark.method_unit("rl16")


def _contig(coordinates):
    m = len(coordinates)
    return ContigTerms(np.zeros((1, m, 9)), np.zeros((m, 3)), np.zeros((1, m, 3)), np.asarray(coordinates, float))


def _reference(contigs, unit, tail):
    """Center-anchored fixed-width midpoint-cut support units (v4.53.0 D03-38)."""
    axis, offset = [], 0.0
    for c in contigs:
        c = np.asarray(c, float)
        if len(c):
            axis.extend(offset + (c - c[0]))
            offset += c[-1] - c[0]
    if not axis:
        return (), ()
    axis = np.asarray(axis, dtype=np.float64)
    c0, c1 = float(axis[0]), float(axis[-1])
    span = c1 - c0
    scale = max(1.0, span, abs(c0), abs(c1))
    buckets = split_center_anchored(0, len(axis), axis - c0, c1 - axis, span, float(unit), scale)
    ranges, weights = [], []
    for first, stop in buckets:
        left_edge = c0 if first == 0 else 0.5 * (float(axis[first - 1]) + float(axis[first]))
        right_edge = c1 if stop == len(axis) else 0.5 * (float(axis[stop - 1]) + float(axis[stop]))
        ranges.append((first, stop))
        weights.append(right_edge - left_edge)
    if sum(weights) <= 0:
        return ((0, len(axis)),), (1.0,)
    for i in (0, -1):
        if len(weights) > 1 and weights[i] < tail - 1e-10:
            j = 0 if i == 0 else len(weights) - 2
            ranges[j:j + 2] = [(ranges[j][0], ranges[j + 1][1])]
            weights[j:j + 2] = [sum(weights[j:j + 2])]
    if len(ranges) == 1 and span >= unit + tail and not np.any(np.isclose(axis, span / 2, rtol=1e-9, atol=1e-10)):
        split = sum(axis < span / 2)
        edge = (axis[split - 1] + axis[split]) / 2
        if min(edge, span - edge) >= tail:
            return ((0, split), (split, len(axis))), (edge, span - edge)
    return tuple(ranges), tuple(weights)


@pytest.mark.parametrize(
    "length,expected_ranges",
    # v4.53.0 D03-38: center-anchored fixed-width 1.0 M grid stays continuous across 1.5 M (no 1 -> 3 -> 2 cliff).
    [(1.4, [(0, 3)]), (1.5, [(0, 3)]), (1.6, [(0, 3)]), (1.75, [(0, 2), (2, 3)])],
)
def test_tail_rule_is_inclusive_at_half_a_unit(length, expected_ranges):
    ranges, weights = support_axis((_contig([0.0, 0.75, length]),), 1.0, 0.5)
    assert list(ranges) == expected_ranges
    # Midpoint-cut weights telescope exactly to the axis length (rtol=1e-9 well above float64 rounding).
    np.testing.assert_allclose(sum(weights), length, rtol=1e-9, atol=1e-10)


def test_symmetric_midpoint_cut_weights_and_reversal():
    coords = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.6])
    ranges, weights = support_axis((_contig(coords),), 1.0, 0.5)
    assert ranges == ((0, 2), (2, 4), (4, 6))
    # Midpoint cuts at 0.75 and 1.75: weights (0.75, 1.0, 0.85) telescope to 2.6.
    np.testing.assert_allclose(weights, (0.75, 1.0, 0.85), rtol=1e-9, atol=1e-10)
    rev_coords = coords[-1] - coords[::-1]
    rev_ranges, rev_weights = support_axis((_contig(rev_coords),), 1.0, 0.5)
    n = len(coords)
    assert rev_ranges == tuple((n - stop, n - first) for first, stop in reversed(ranges))
    np.testing.assert_allclose(rev_weights, tuple(reversed(weights)), rtol=1e-9, atol=1e-10)


def test_contigs_are_pooled_without_gaps_and_units_straddle_them():
    a = _contig([10.0, 10.4, 10.8])  # first site at the running offset 0
    b = _contig([3.0, 3.5, 4.1])  # starts at 0.8 on the pooled axis
    ranges, weights = support_axis((a, b), 1.0, 0.5)
    # v4.53.0 D03-38: pooled axis 0, 0.4, 0.8, 0.8, 1.3, 1.9 (mid=0.95 -> center [0.45, 1.45]):
    # left tail [0, 0.4] -> (0, 2), center [0.8, 0.8, 1.3] -> (2, 5), right tail [1.9] -> (5, 6);
    # midpoint cuts at 0.6 and 1.6 give weights (0.6, 1.0, 0.3) telescoping to 1.9.
    # Merge the 0.3 M right tail.
    assert ranges == ((0, 2), (2, 6))
    np.testing.assert_allclose(weights, (0.6, 1.3), rtol=1e-9, atol=1e-10)
    swapped, _ = support_axis((b, a), 1.0, 0.5)
    assert swapped != ranges  # unit composition follows the configured order


def test_empty_units_are_omitted_and_a_gap_is_split_symmetrically():
    ranges, weights = support_axis((_contig([0.0, 0.2, 3.4, 3.6]),), 1.0, 0.5)
    assert ranges == ((0, 2), (2, 4))
    # Midpoint cut at 0.5 * (0.2 + 3.4) = 1.8 splits the empty desert equally between the two flanking units.
    np.testing.assert_allclose(weights, (1.8, 1.8), rtol=1e-9, atol=1e-10)


def test_degenerate_axes():
    assert support_axis((_contig([]),), 1.0, 0.5) == ((), ())
    assert support_axis((_contig([2.0, 2.0, 2.0]),), 1.0, 0.5) == (((0, 3),), (1.0,))


@pytest.mark.parametrize("seed", [91, 92, 93, 94])
@pytest.mark.parametrize("unit,tail", [(1.0, 0.5), (0.3, 0.1), (2.0, 1.5)])
def test_units_agree_with_the_documented_rule(seed, unit, tail):
    rng = np.random.default_rng(seed)
    contigs = [np.sort(rng.uniform(0, rng.uniform(0.1, 4.0), rng.integers(0, 60))) + rng.uniform(0, 5) for _ in range(4)]
    want_ranges, want_weights = _reference(contigs, unit, tail)
    ranges, weights = support_axis(tuple(_contig(c) for c in contigs), unit, tail)
    assert ranges == want_ranges
    # Same midpoint-cut coordinate differences: rtol=1e-9 / atol=1e-10 above float64 rounding.
    np.testing.assert_allclose(weights, want_weights, rtol=1e-9, atol=1e-10)
    if ranges:
        total_sites = sum(len(c) for c in contigs)
        assert ranges[0][0] == 0 and ranges[-1][1] == total_sites
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))  # consecutive, nonempty, covering
        rev_contigs = tuple(_contig(c[-1] - c[::-1]) if len(c) else _contig([]) for c in reversed(contigs))
        rev_ranges, rev_weights = support_axis(rev_contigs, unit, tail)
        assert rev_ranges == tuple((total_sites - stop, total_sites - first) for first, stop in reversed(ranges))
        np.testing.assert_allclose(rev_weights, tuple(reversed(weights)), rtol=1e-9, atol=1e-10)


def test_concatenated_terms_carry_the_pooled_units():
    a, b = _contig([0.0, 0.6, 1.2]), _contig([5.0, 5.9])
    parameters = FamilyParameters(support_unit_morgans=1.0, support_tail_morgans=0.5)
    terms = concatenate_terms(("s",), ("a", "b"), (a, b), parameters)
    assert (terms.ranges, terms.weights) == support_axis((a, b), 1.0, 0.5)
    coords = np.array([0.0, 0.6, 1.2, 1.2, 2.1])
    dense, parts = partition_coordinates(coords, 1.0, 0.5)
    assert tuple((first, stop) for first, stop, _, _ in parts) == terms.ranges
    # v4.53.0 D03-38: center-anchored 1.0 M grid on [0, 2.1] (mid=1.05 -> center [0.55, 1.55]):
    # 0.0 -> unit 0; (0.6, 1.2, 1.2) -> unit 1; 2.1 -> unit 2.
    # The midpoint masses of the two tails are 0.3 and 0.45 M, so both join the middle.
    # The two-unit fallback can split at the midpoint gap without dividing the plateau.
    assert dense.tolist() == [0, 0, 1, 1, 1]
    # Exact reversal symmetry on partition_coordinates:
    rev_dense, rev_parts = partition_coordinates(coords[-1] - coords[::-1], 1.0, 0.5)
    n_units = len(parts)
    assert rev_dense.tolist() == [n_units - 1 - int(u) for u in reversed(dense.tolist())]
    assert tuple((len(coords) - stop, len(coords) - first) for first, stop, _, _ in reversed(parts)) == tuple(
        (first, stop) for first, stop, _, _ in rev_parts
    )
    np.testing.assert_allclose(
        [w for _, _, w, _ in rev_parts],
        [w for _, _, w, _ in reversed(parts)],
        rtol=1e-9,
        atol=1e-10,
    )
