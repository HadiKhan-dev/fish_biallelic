"""Pooled working-map support and reflected marker grids."""

import numpy as np
import pytest

from haploom.family_axis import center_cells, support_units


@pytest.mark.parametrize("axis,expected,weights", [
    ([], [], []),
    ([1., 1., 1.], [[0, 3]], [1.]),
    ([0., .75, 1.5], [[0, 3]], [1.5]),
    ([0., .74, .76, 1.5], [[0, 2], [2, 4]], [.75, .75]),
    ([0., .75, 1.75], [[0, 2], [2, 3]], [1.25, .5]),
    ([0., .5, 1., 1.5, 2., 2.6], [[0, 2], [2, 4], [4, 6]], [.75, 1., .85]),
    ([0., 0., 2., 2., 2., 4.], [[0, 2], [2, 5], [5, 6]], [1., 2., 1.]),
    ([0., 8.], [[0, 1], [1, 2]], [4., 4.]),
])
def test_support_units(axis, expected, weights):
    ranges, mass = support_units(axis)
    assert ranges.shape == (len(weights), 2)
    assert ranges.tolist() == expected
    # Well below map resolution, allowing for accumulated roundoff.
    np.testing.assert_allclose(mass, weights, rtol=1e-9, atol=1e-10)
    mirrored, reverse = support_units(9.5 - np.array(axis)[::-1])
    np.testing.assert_array_equal(mirrored, len(axis) - ranges[::-1, ::-1])
    np.testing.assert_allclose(reverse, mass[::-1], rtol=1e-9, atol=1e-10)


def test_inward_ties_keep_plateaus_and_commute_with_reflection():
    x = np.array([-5000., -24., -24., -8., 0., 8., 24., 5000.])
    expected = [-312, -1, -1, 0, 0, 0, 1, 312]
    assert center_cells(x, 16.).tolist() == expected
    assert center_cells(7. - x[::-1], 16.).tolist() == [-i for i in expected[::-1]]
