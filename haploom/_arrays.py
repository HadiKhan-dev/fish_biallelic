"""Shared input conventions for scientific arrays."""

from numbers import Real

import numpy as np

# Complete AD pairs above this depth use sparse histogram storage.
# Checkpoint admission and the histogram must share the same boundary.
DENSE_DEPTH = 32


def readonly(data, dtype):
    """One contiguous read-only kernel signature without changing the caller's flags."""
    result = np.ascontiguousarray(data, dtype=dtype).view()
    result.flags.writeable = False
    return result


def integer_order(*keys):
    """Stable lexicographic order, highest priority key first.

    NumPy uses radix sorting for stable fixed-width integer keys.
    Each pass preserves the order within ties from preceding passes.
    """
    order = keys[-1].argsort(kind="stable")
    for key in reversed(keys[:-1]):
        order = order[key[order].argsort(kind="stable")]
    return order


def largest_first(items, *sizes):
    """Descending integer priorities, preserving input order for exact ties."""
    items = tuple(items)
    keys = [np.fromiter((size(x) for x in items), np.int64, len(items)) for size in sizes]
    return tuple(items[i] for i in integer_order(*(~key for key in keys)))


def check_entries(values, *, allow_flags=False):
    """Catch masks and mixed-in flags before NumPy strips or coerces them."""
    if isinstance(values, (list, tuple)):
        for item in values:
            check_entries(item, allow_flags=allow_flags)
    elif isinstance(values, np.ma.MaskedArray) and np.ma.is_masked(values):
        raise ValueError("supply complete arrays without masked values")
    elif not allow_flags and (isinstance(values, (bool, np.bool_))
                              or isinstance(values, np.ndarray) and values.dtype.kind == "b"):
        raise ValueError("expected numeric values, got a boolean flag")


def real_array(values, name, *, probability=False):
    """Retain masks and range information until the float64 conversion is checked."""
    check_entries(values, allow_flags=True)
    x = np.asarray(values)
    # JSON integers wider than uint64 can produce object arrays. Compare
    # range limits on the original numbers before any narrowing conversion.
    if x.dtype.kind not in "iufb" and not (x.dtype.kind == "O" and all(isinstance(v, Real) for v in x.flat)):
        raise ValueError(f"expected real {name}")
    with np.errstate(under="ignore", over="ignore"):
        data = np.require(x, np.float64, ["C", "A"])
    if x.dtype.itemsize > 8 or x.dtype.kind == "O":
        if np.any((x != data) & np.isinf(data)) or np.any((x != 0) & (data == 0)):
            raise ValueError(f"{name} outside binary64 range")
        if probability and np.any((x != 1) & (data == 1)):
            raise ValueError("reset rounds to a full redraw in binary64")
    return data


def marker_vector(positions):
    """Check shape and storage. The caller must still check marker order."""
    check_entries(positions)
    bp = np.asarray(positions)
    if (bp.ndim != 1 or not bp.size or bp.dtype.kind not in "iu" or bp[0] < 1
            or bp.dtype.kind == "u" and np.any(bp > np.iinfo(np.int64).max)):
        raise ValueError("positions_bp must be strictly increasing positive int64 positions")
    return bp


def marker_positions(positions):
    """A private copy of ordered, positive, 1-based integer marker positions."""
    bp = marker_vector(positions)
    if np.any(bp[1:] <= bp[:-1]):
        raise ValueError("positions_bp must be strictly increasing positive int64 positions")
    return bp.astype(np.int64)
