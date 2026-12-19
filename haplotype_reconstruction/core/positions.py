"""Order-preserving projection between position axes."""

from __future__ import annotations

import numpy as np

from .kernels import kernel, ro_view


@kernel(overloads="u64[1]:ro", cache=True, nogil=True)
def _radix_order(keys):
    """Stable integer argsort. Each scatter depends on the preceding digit offsets."""
    order = np.arange(len(keys), dtype=np.int64)
    scratch = np.empty_like(order)
    offsets = np.empty(256, dtype=np.int64)
    for shift in range(0, 64, 8):
        offsets[:] = 0
        for key in keys:
            offsets[(key >> shift) & 255] += 1
        if offsets.max() == len(keys):
            continue
        cursor = 0
        for d in range(256):
            count = offsets[d]
            offsets[d] = cursor
            cursor += count
        for i in order:
            digit = (keys[i] >> shift) & 255
            scratch[offsets[digit]] = i
            offsets[digit] += 1
        order, scratch = scratch, order
    return order


def radix_order(keys: np.ndarray) -> np.ndarray:
    """Ascending stable permutation of unsigned 64-bit keys in O(n) time and scratch."""
    if len(keys) < 1024:
        return np.argsort(keys, kind="stable")
    return _radix_order(ro_view(np.ascontiguousarray(keys, dtype=np.uint64)))


def coordinate_order(values: np.ndarray) -> np.ndarray:
    """Stable permutation for finite floating-point or integer coordinates, including negative map origins."""
    values = np.asarray(values)
    if len(values) < 1024:
        return np.argsort(values, kind="stable")
    kind = values.dtype.kind
    sign = np.uint64(1 << 63)
    if kind == "f" and values.dtype.itemsize <= 8:
        # Widen float16/float32 losslessly to float64; IEEE 754 magnitude order reverses on the negative side.
        # Compare -0.0 and +0.0 equally.
        f64 = np.ascontiguousarray(values, dtype=np.float64)
        keys = f64.view(np.uint64).copy()
        keys[f64 == 0] = 0
        keys ^= np.where(f64 < 0, np.uint64(2**64 - 1), sign)
        return radix_order(keys)
    if kind == "u" and values.dtype.itemsize <= 8:
        # Unsigned integers are already monotonically ordered as uint64 (no sign-bit flip).
        return radix_order(np.ascontiguousarray(values, dtype=np.uint64))
    if kind == "i" and values.dtype.itemsize <= 8:
        keys = np.ascontiguousarray(values, dtype=np.int64).view(np.uint64) ^ sign
        return radix_order(keys)
    return np.argsort(values, kind="stable")


@kernel(overloads=("i64[1]:ro, i64[1]:ro, b", "f64[1]:ro, f64[1]:ro, b"), cache=True, nogil=True)
def _merge_unique(a, b, exclusive):
    """Linear union (or symmetric difference) of sorted positions, one dependent merge cursor."""
    out = np.empty(len(a) + len(b), dtype=a.dtype)
    i = j = count = 0
    while i < len(a) or j < len(b):
        take_a = j == len(b) or (i < len(a) and a[i] <= b[j])
        value = a[i] if take_a else b[j]
        both = take_a and j < len(b) and value == b[j]
        if not (exclusive and both):
            out[count] = value
            count += 1
        if take_a:
            i += 1
        else:
            j += 1
        while i < len(a) and a[i] == value:
            i += 1
        while j < len(b) and b[j] == value:
            j += 1
    return out[:count]


def merge_unique(a, b, *, exclusive=False):
    """Combine sorted finite int64 or float64 coordinates of the same dtype."""
    return _merge_unique(ro_view(np.ascontiguousarray(a)), ro_view(np.ascontiguousarray(b)), exclusive)


@kernel(overloads=("i64[1]:ro, i64[1]:ro, b", "f64[1]:ro, f64[1]:ro, b"), cache=True, nogil=True)
def _merge_indices(axis, queries, right):
    """Each query continues at the preceding cursor. One dependent pass, no auxiliary index."""
    indices = np.empty(len(queries), dtype=np.int64)
    cursor = 0
    for i in range(len(queries)):
        value = queries[i]
        while cursor < len(axis) and (axis[cursor] < value or (right and axis[cursor] == value)):
            cursor += 1
        indices[i] = cursor
    return indices


def insertion_indices(axis: np.ndarray, queries: np.ndarray, *, right: bool = False) -> np.ndarray:
    """Equivalent to searchsorted for finite 1D coordinates on a nondecreasing axis.

    Ordered queries cost O(len(axis) + len(queries)), including duplicates. For sparse requests
    binary searches cost at most one scan. Unordered requests retain their input order.
    Callers requiring actual matches must still check the upper bound and coordinate equality.
    """
    axis, queries = np.asarray(axis), np.asarray(queries)
    if queries.ndim != 1 or len(queries) * max(1, len(axis).bit_length()) <= len(axis):
        return np.searchsorted(axis, queries, side="right" if right else "left")
    dtype = np.float64 if axis.dtype.kind == "f" or queries.dtype.kind == "f" else np.int64
    axis = ro_view(np.ascontiguousarray(axis, dtype=dtype))
    queries = np.ascontiguousarray(queries, dtype=dtype)
    if np.any(queries[1:] < queries[:-1]):
        order = coordinate_order(queries)
        indices = np.empty(len(order), np.int64)
        indices[order] = _merge_indices(axis, ro_view(queries[order]), right)
        return indices
    return _merge_indices(axis, ro_view(queries), right)


@kernel(overloads="f64[1]:ro*4", cache=True, nogil=True)
def _merge_plateaus(axis, bp, queries, query_bp):
    """Upper bounds on sorted (genetic, physical) pairs. The physical key only breaks ties."""
    indices = np.empty(len(queries), dtype=np.int64)
    cursor = 0
    for i in range(len(queries)):
        while cursor < len(axis) and (
            axis[cursor] < queries[i] or (axis[cursor] == queries[i] and bp[cursor] <= query_bp[i])
        ):
            cursor += 1
        indices[i] = cursor
    return indices


def plateau_indices(axis, bp, queries, query_bp):
    """Right insertion indices in a (genetic, physical) axis for sorted coordinate pairs."""
    return _merge_plateaus(*(
        ro_view(np.ascontiguousarray(x, dtype=np.float64)) for x in (axis, bp, queries, query_bp)
    ))
