"""rl16: support units on the working map. The family sites of every contig are pooled into one axis in configured
contig order (each contig's first site at the running offset, no gap between contigs), cut into consecutive units of
``support_unit_morgans``; a final piece shorter than ``support_tail_morgans`` joins the unit before it; a site
exactly at a cut belongs to the unit on its right; empty units are omitted; units may straddle contigs; a unit's
weight is its last site's coordinate minus the previous unit's last site's, so weights sum to the axis length; an
axis of no length is one unit of weight 1."""

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness.run import ContigTerms, concatenate_terms, support_axis
from haplotype_reconstruction.science.shared.material import partition_coordinates
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters

pytestmark = pytest.mark.method_unit("rl16")


def _contig(coordinates):
    m = len(coordinates)
    return ContigTerms(np.zeros((1, m, 9)), np.zeros((m, 3)), np.zeros((1, m, 3)), np.asarray(coordinates, float))


def _reference(contigs, unit, tail):
    """Units written from the documentation: (site ranges, weights) on the pooled axis."""
    axis, offset = [], 0.0
    for c in contigs:
        c = np.asarray(c, float)
        if len(c):
            axis.extend(offset + (c - c[0]))
            offset += c[-1] - c[0]
    if not axis:
        return (), ()
    axis = np.asarray(axis)
    total = axis[-1]
    whole = math.floor(total / unit)
    count = 1 if whole == 0 else whole + (total - whole * unit >= tail)
    nominal = [min(int(math.floor(x / unit)), count - 1) for x in axis]
    ranges, weights, previous = [], [], 0.0
    for k in sorted(set(nominal)):
        sites = [i for i, v in enumerate(nominal) if v == k]
        ranges.append((sites[0], sites[-1] + 1))
        weights.append(axis[sites[-1]] - previous)
        previous = axis[sites[-1]]
    if sum(weights) <= 0:
        return ((0, len(axis)),), (1.0,)
    return tuple(ranges), tuple(weights)


@pytest.mark.parametrize(
    "length,pieces", [(1.4, 1), (1.5, 2), (1.6, 2)]
)
def test_tail_rule_is_inclusive_at_half_a_unit(length, pieces):
    ranges, weights = support_axis((_contig([0.0, 0.75, length]),), 1.0, 0.5)
    assert list(ranges) == ([(0, 3)] if pieces == 1 else [(0, 2), (2, 3)])
    # weights are differences of the input coordinates; they sum to the axis length up to one rounding
    np.testing.assert_allclose(sum(weights), length, rtol=1e-9, atol=0.0)


def test_a_site_exactly_at_a_cut_belongs_to_the_unit_on_its_right():
    ranges, weights = support_axis((_contig([0.0, 0.5, 1.0, 1.5, 2.0, 2.6]),), 1.0, 0.5)
    assert ranges == ((0, 2), (2, 4), (4, 6))
    np.testing.assert_allclose(weights, (0.5, 1.0, 1.1), rtol=1e-9)  # each unit's last site minus the previous


def test_contigs_are_pooled_without_gaps_and_units_straddle_them():
    a = _contig([10.0, 10.4, 10.8])  # first site at the running offset 0
    b = _contig([3.0, 3.5, 4.1])  # starts at 0.8 on the pooled axis
    ranges, weights = support_axis((a, b), 1.0, 0.5)
    # pooled axis 0, 0.4, 0.8, 0.8, 1.3, 1.9: the first unit straddles both contigs
    assert ranges == ((0, 4), (4, 6))
    np.testing.assert_allclose(weights, (0.8, 1.1), rtol=1e-9)
    swapped, _ = support_axis((b, a), 1.0, 0.5)
    assert swapped != ranges  # unit composition follows the configured order


def test_empty_units_are_omitted_and_a_gap_is_carried_by_the_next_unit():
    ranges, weights = support_axis((_contig([0.0, 0.2, 3.4, 3.6]),), 1.0, 0.5)
    assert ranges == ((0, 2), (2, 4))
    np.testing.assert_allclose(weights, (0.2, 3.4), rtol=1e-9)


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
    # the same differences of pooled coordinates computed in another order
    np.testing.assert_allclose(weights, want_weights, rtol=1e-9, atol=1e-10)
    if ranges:
        assert ranges[0][0] == 0 and ranges[-1][1] == sum(len(c) for c in contigs)
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))  # consecutive, nonempty, covering


def test_concatenated_terms_carry_the_pooled_units():
    a, b = _contig([0.0, 0.6, 1.2]), _contig([5.0, 5.9])
    parameters = FamilyParameters(support_unit_morgans=1.0, support_tail_morgans=0.5)
    terms = concatenate_terms(("s",), ("a", "b"), (a, b), parameters)
    assert (terms.ranges, terms.weights) == support_axis((a, b), 1.0, 0.5)
    dense, parts = partition_coordinates(np.array([0.0, 0.6, 1.2, 1.2, 2.1]), 1.0, 0.5)
    assert tuple((first, stop) for first, stop, _, _ in parts) == terms.ranges
    assert dense.tolist() == [0, 0, 1, 1, 1]  # the 0.1 M tail joins the unit before it
