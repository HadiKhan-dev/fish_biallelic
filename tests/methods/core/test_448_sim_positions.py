"""A projection on the position axis must preserve ordering, ties and unmatched coordinates."""

import numpy as np
import pytest

from haplotype_reconstruction.core.positions import insertion_indices


@pytest.mark.parametrize("right", [True, False])
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
def test_insertion_indices(dtype, right):
    axis = np.array([3, 3, 5, 7, 9, 9, 9], dtype=dtype)
    axis.flags.writeable = False
    q = np.array([1, 2, 3, 3, 3, 4, 6, 7, 8, 9, 10, 11], dtype=dtype)
    for x, y in ((axis, q), (axis, q[::-1]), (axis, q[::2]), (axis, q[:1]), (axis[:0], q), (axis, q[:0])):
        np.testing.assert_array_equal(
            insertion_indices(x, y, right=right), np.searchsorted(x, y, side="right" if right else "left")
        )


def test_stable_radix_order_includes_all_bytes(rng):
    from haplotype_reconstruction.core.positions import radix_order

    keys = rng.integers(0, 2**64, size=5000, dtype=np.uint64)
    keys[::3] = np.uint64(2**64 - 1)
    keys[::5] = 0
    np.testing.assert_array_equal(radix_order(keys), np.argsort(keys, kind="stable"))


@pytest.mark.parametrize("dtype", [np.float64, np.int64])
def test_unordered_signed_coordinates_duplicates_and_zero(rng, dtype):
    from haplotype_reconstruction.core.positions import coordinate_order

    x = rng.integers(-500, 500, size=4000).astype(dtype)
    x[::3], x[1::3] = 0, -0.0
    order = coordinate_order(x)
    np.testing.assert_array_equal(order, np.argsort(x, kind="stable"))
    axis = x[order]
    np.testing.assert_array_equal(insertion_indices(axis, x, right=True), np.searchsorted(axis, x, side="right"))
