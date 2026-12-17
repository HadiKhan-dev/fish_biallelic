"""A Fortran-strided reduction preserves the order of all retained axes."""

import numpy as np
import pytest

from haplotype_reconstruction.core.numerics import ordered_sum


@pytest.mark.parametrize("axis", range(-4, 4))
@pytest.mark.parametrize("weighted", (False, True))
def test_fortran_axis_order(axis, weighted):
    values = np.asfortranarray(np.arange(120.0).reshape(2, 3, 4, 5))
    weights = np.arange(values.shape[axis]) + 1 if weighted else None
    actual = ordered_sum(values, axis=axis, weights=weights)
    rows = np.moveaxis(values, axis, -1)
    expected = np.sum(rows if weights is None else rows * weights, axis=-1)
    # All terms and totals are exactly representable small integers.
    np.testing.assert_array_equal(actual, expected)
