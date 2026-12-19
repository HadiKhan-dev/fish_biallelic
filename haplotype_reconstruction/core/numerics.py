"""Provide stable natural-log sums and correctly rounded sums independent of workers, layout and input order.

Scalar log addition and contiguous-vector log sums handle non-finite inputs
explicitly. ordered_sum and expansion_sum return math.fsum's correctly rounded value;
the axis form of ordered_sum also takes per-term weights. No tolerance, model or
search rule is selected here.
"""

from __future__ import annotations

import itertools
import math
from typing import overload

import numpy as np

from .kernels import kernel

__all__ = [
    "log_add",
    "log_add3",
    "ordered_sum",
    "expansion_sum",
    "max_range",
]

# Skip exp(-gap) only beyond float64 underflow; the gap is in natural-log units.
_EXP_UNDERFLOW = 750.0

# Exact axis sums (_column_sums). Columns per block: four float64 running values per column,
# 16 KiB, stay in L1 cache while every row of the block streams through.
_COLUMN_BLOCK = 512
# Certify only columns whose sum of |terms| is at most 2**1000 (no partial sum of any order can
# overflow, so fsum cannot raise) and, when the error sum was itself rounded, whose rounded total is
# at least 2**-500 (the error bound and the float spacing are normal numbers). Other columns take the
# fsum route; these are scale limits, not tolerances, and change no value.
_CERTIFIED_MAXIMUM = 2.0**1000
_CERTIFIED_MINIMUM = 2.0**-500
# Float64 elements (~1.8 MiB as a Python list) streamed into C math.fsum per chunk on the uncertified path;
# math.fsum preserves a single continuous Shewchuk expansion across chunks (exact, no cross-chunk rounding).
_FSUM_CHUNK = 65_536
_AXIS_CHUNK_ELEMS = 2 << 20  # 16 MiB float64 cap for general non-contiguous multi-axis staging


def _fsum_1d(values: np.ndarray) -> float:
    """Exact math.fsum over a 1-D float64 array without materializing a full Python list."""
    n = len(values)
    if n <= _FSUM_CHUNK:
        return math.fsum(values.tolist())
    return math.fsum(
        itertools.chain.from_iterable(values[i : i + _FSUM_CHUNK].tolist() for i in range(0, n, _FSUM_CHUNK))
    )


def _iter_fsum_chunks(values: np.ndarray):
    with np.nditer(
        values,
        flags=("external_loop", "buffered"),
        op_flags=("readonly",),
        order="C",
        buffersize=_FSUM_CHUNK,
    ) as it:
        for chunk in it:
            n = len(chunk)
            if n <= _FSUM_CHUNK:
                yield chunk.tolist()
            else:
                for i in range(0, n, _FSUM_CHUNK):
                    yield chunk[i : i + _FSUM_CHUNK].tolist()


def _fsum_c_order(values: np.ndarray) -> float:
    """Exact math.fsum in C order over a non-empty float64 array using bounded buffered chunks."""
    if values.size <= _FSUM_CHUNK:
        return math.fsum(np.ascontiguousarray(values).ravel(order="C").tolist())
    return math.fsum(itertools.chain.from_iterable(_iter_fsum_chunks(values)))


@kernel(overloads="f64, f64", cache=True, nogil=True, inline="always")
def log_add(a: float, b: float) -> float:
    """Return log(exp(a) + exp(b)) for finite/infinite nats, propagating NaN."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a == b and math.isinf(a):
        return a
    gap = abs(a - b)
    return max(a, b) + (0.0 if gap > _EXP_UNDERFLOW else math.log1p(math.exp(-gap)))


@kernel(overloads="f64, f64, f64", cache=True, nogil=True, inline="always")
def log_add3(a: float, b: float, c: float) -> float:
    """Return log(exp(a) + exp(b) + exp(c)) for finite/infinite nats, propagating NaN."""
    return log_add(log_add(a, b), c)


@overload
def ordered_sum(values: np.ndarray, *, axis: None = None) -> float: ...


@overload
def ordered_sum(values: np.ndarray, *, axis: int, weights: np.ndarray | None = None) -> np.ndarray: ...


def ordered_sum(
    values: np.ndarray, *, axis: int | None = None, weights: np.ndarray | None = None
) -> float | np.ndarray:
    """Return the correctly rounded sum of float64 values: math.fsum's value, independent of input order.

    With axis=None, return one scalar (math.fsum). Otherwise reduce that axis and retain the
    remaining axes; ``weights`` (float64, one per position along ``axis``) then multiply each
    term first, so a term is the rounded product weights[i] * value (a zero weight still
    multiplies: 0 * inf is NaN) and no weighted copy of ``values`` is made. Empty reductions
    return positive zero; non-finite values and intermediate overflow follow math.fsum.
    Inputs are never mutated.
    """
    values = np.asarray(values, dtype=np.float64)
    if axis is None:
        if weights is not None:
            raise ValueError("weights require an explicit axis")
        if values.size == 0:
            return 0.0
        if values.flags.c_contiguous:
            flat = values.ravel(order="C")
            total, ok = _sum1d_certified(flat)
            return float(total) if ok else _fsum_1d(flat)
        if values.flags.f_contiguous:
            flat = values.ravel(order="F")
            total, ok = _sum1d_certified(flat)
            if ok:
                return float(total)
            return _fsum_c_order(values)
        if values.ndim == 1:
            total, ok = _sum1d_certified(values)
            return float(total) if ok else _fsum_1d(values)
        if values.size <= _FSUM_CHUNK:
            flat = np.ascontiguousarray(values).ravel(order="C")
            total, ok = _sum1d_certified(flat)
            return float(total) if ok else _fsum_1d(flat)
        return _fsum_c_order(values)

    ndim = values.ndim
    if axis < -ndim or axis >= ndim:
        # Delegate to moveaxis for the canonical NumPy AxisError.
        np.moveaxis(values, axis, 0)
    norm_axis = axis if axis >= 0 else axis + ndim

    if norm_axis == ndim - 1 and values.flags.c_contiguous:
        shape = values.shape[:-1]
        terms = values.shape[-1]
        rows = values.reshape(math.prod(shape), terms)
        if weights is None:
            return _row_sums(rows).reshape(shape)
        weight_arr = np.array(weights, dtype=np.float64).reshape(-1)
        if len(weight_arr) != terms:
            raise ValueError(f"{len(weight_arr)} weights for an axis of {terms} terms")
        return _row_sums_weighted(rows, weight_arr).reshape(shape)

    columns = np.moveaxis(values, norm_axis, 0)
    shape = columns.shape[1:]
    terms = columns.shape[0]
    weight_arr = None
    if weights is not None:
        weight_arr = np.array(weights, dtype=np.float64).reshape(-1)
        if len(weight_arr) != terms:
            raise ValueError(f"{len(weight_arr)} weights for an axis of {terms} terms")
    n_cols = math.prod(shape)
    if terms == 0:
        return np.zeros(shape, dtype=np.float64)
    if n_cols == 0:
        return np.empty(shape, dtype=np.float64)
    try:
        cols_2d = np.reshape(columns, (terms, n_cols), copy=False)
    except ValueError:
        cols_2d = None
    if cols_2d is not None:
        reduced = _column_sums_unweighted(cols_2d) if weight_arr is None else _column_sums(cols_2d, weight_arr)
        return reduced.reshape(shape)
    # Non-trailing middle axis on ndim >= 3 (or strided ND): reduce zero-copy slabs or <= 16 MiB chunks
    # instead of copying the full array via columns.reshape(terms, n_cols).
    if values.flags.c_contiguous:
        outer = math.prod(values.shape[:norm_axis])
        inner = math.prod(values.shape[norm_axis + 1 :])
        view3 = values.reshape(outer, terms, inner)
        out = np.empty((outer, inner), dtype=np.float64)
        for o in range(outer):
            slab = view3[o]
            out[o] = _column_sums_unweighted(slab) if weight_arr is None else _column_sums(slab, weight_arr)
        return out.reshape(shape)
    if values.flags.f_contiguous:
        outer = math.prod(values.shape[:norm_axis])
        inner = math.prod(values.shape[norm_axis + 1 :])
        view3 = values.reshape((outer, terms, inner), order="F")
        out = np.empty((outer, inner), dtype=np.float64, order="F")
        for k in range(inner):
            slab = view3[:, :, k].T
            out[:, k] = _column_sums_unweighted(slab) if weight_arr is None else _column_sums(slab, weight_arr)
        # Both retained groups were collapsed in Fortran index order (zero-copy reshape).
        return out.reshape(shape, order="F")
    if terms * n_cols <= _AXIS_CHUNK_ELEMS:
        cols_2d = np.ascontiguousarray(columns).reshape(terms, n_cols)
        reduced = _column_sums_unweighted(cols_2d) if weight_arr is None else _column_sums(cols_2d, weight_arr)
        return reduced.reshape(shape)
    split = 0
    while split < len(shape) and terms * math.prod(shape[split:]) > _AXIS_CHUNK_ELEMS:
        split += 1
    out = np.empty(shape, dtype=np.float64)
    tail = math.prod(shape[split:])
    axis_len = shape[split - 1]
    step = max(1, _AXIS_CHUNK_ELEMS // max(1, terms * tail))
    for prefix in np.ndindex(shape[: split - 1]):
        for start in range(0, axis_len, step):
            stop = min(axis_len, start + step)
            chunk = np.ascontiguousarray(columns[(slice(None), *prefix, slice(start, stop))]).reshape(
                terms, (stop - start) * tail
            )
            reduced = _column_sums_unweighted(chunk) if weight_arr is None else _column_sums(chunk, weight_arr)
            out[(*prefix, slice(start, stop))] = reduced.reshape((stop - start, *shape[split:]))
    return out


@kernel(overloads="f64[1]:?|f64[1]:A|f64[1]:A:ro, omit(None)|none|f64[1]", cache=True, nogil=True)
def expansion_sum(values, partials=None):
    """Finite-value expansion sum (the fsum reference, including halfway correction).

    The partials retain low bits discarded by ordinary addition. This makes population and
    cluster reductions independent of sample order, including cancellation of log odds.
    Values are finite float64; they are not mutated. Non-finite inputs or intermediate
    overflows leave the expansion loop immediately so the sum stays O(len(values)) instead
    of growing ``partials`` with NaNs, accumulating any remaining non-finite values so
    ``inf + NaN`` and ``+inf + -inf`` still yield ``NaN``. Optional float64 scratch must
    have at least len(values) elements and is overwritten. A single -0.0 stays negative.
    """
    m = len(values)
    if partials is None:
        partials = np.empty(m, dtype=np.float64)
    n = 0
    for idx in range(m):
        x = values[idx]
        if not math.isfinite(x):
            acc = x
            if math.isnan(acc):
                return acc
            for k in range(idx + 1, m):
                v = values[k]
                if not math.isfinite(v):
                    acc += v
                    if math.isnan(acc):
                        return acc
            return acc
        i = 0
        for j in range(n):
            y = partials[j]
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            if not math.isfinite(hi):
                acc = hi
                if math.isnan(acc):
                    return acc
                for k in range(idx + 1, m):
                    v = values[k]
                    if not math.isfinite(v):
                        acc += v
                        if math.isnan(acc):
                            return acc
                return acc
            lo = y - (hi - x)
            if lo != 0.0:
                partials[i] = lo
                i += 1
            x = hi
        partials[i] = x
        n = i + 1
    hi = 0.0
    lo = 0.0
    if n:
        n -= 1
        hi = partials[n]
        while n:
            x = hi
            n -= 1
            y = partials[n]
            hi = x + y
            lo = y - (hi - x)
            if lo != 0.0:
                break
        if n and ((lo < 0.0 and partials[n - 1] < 0.0) or (lo > 0.0 and partials[n - 1] > 0.0)):
            y = lo * 2.0
            x = hi + y
            if y == x - hi:
                hi = x
    return hi


@kernel(overloads="f64[1]:?, f64[1]", cache=True, nogil=True, inline="always")
def _fsum_row(row, partials):
    """math.fsum of one contiguous row, including its special values; ``partials`` is scratch of len(row).

    The finite path uses expansion_sum unchanged. An exceptional row is split at
    its non-finite values: fsum resets its finite partials there, but still raises
    on intermediate overflow in any finite segment or on opposing infinities.
    """
    total = expansion_sum(row, partials)
    if math.isfinite(total):
        # fsum starts at +0.0, whereas expansion_sum preserves a single -0.0.
        return total if total != 0.0 else 0.0
    special_sum = 0.0
    inf_sum = 0.0
    start = 0
    for index in range(len(row)):
        value = row[index]
        if not math.isfinite(value):
            if not math.isfinite(expansion_sum(row[start:index], partials)):
                raise OverflowError("intermediate overflow in fsum")
            special_sum += value
            if math.isinf(value):
                inf_sum += value
            start = index + 1
    if not math.isfinite(expansion_sum(row[start:], partials)):
        raise OverflowError("intermediate overflow in fsum")
    if math.isnan(inf_sum):
        raise ValueError("-inf + inf in fsum")
    return special_sum


@kernel(overloads="f64[1]:?|f64[1]:A|f64[1]:A:ro", cache=True, nogil=True)
def _sum1d_certified(values):
    """4-way TwoSum with Sterbenz error certification over a 1D float64 vector.

    Returns ``(rounded, True)`` when ``rounded`` is certified equal to ``math.fsum(values)``,
    or ``(0.0, False)`` when the caller must take the exact ``_fsum_row`` / ``math.fsum`` fallback.
    """
    n = len(values)
    s0 = s1 = s2 = s3 = 0.0
    e0 = e1 = e2 = e3 = 0.0
    d0 = d1 = d2 = d3 = 0.0
    m0 = m1 = m2 = m3 = 0.0
    i = 0
    while i + 4 <= n:
        t = values[i]
        tot = s0 + t
        v = tot - s0
        err = (s0 - (tot - v)) + (t - v)
        s0 = tot
        lt = e0 + err
        lv = lt - e0
        d0 += abs((e0 - (lt - lv)) + (err - lv))
        e0 = lt
        m0 += abs(t)

        t = values[i + 1]
        tot = s1 + t
        v = tot - s1
        err = (s1 - (tot - v)) + (t - v)
        s1 = tot
        lt = e1 + err
        lv = lt - e1
        d1 += abs((e1 - (lt - lv)) + (err - lv))
        e1 = lt
        m1 += abs(t)

        t = values[i + 2]
        tot = s2 + t
        v = tot - s2
        err = (s2 - (tot - v)) + (t - v)
        s2 = tot
        lt = e2 + err
        lv = lt - e2
        d2 += abs((e2 - (lt - lv)) + (err - lv))
        e2 = lt
        m2 += abs(t)

        t = values[i + 3]
        tot = s3 + t
        v = tot - s3
        err = (s3 - (tot - v)) + (t - v)
        s3 = tot
        lt = e3 + err
        lv = lt - e3
        d3 += abs((e3 - (lt - lv)) + (err - lv))
        e3 = lt
        m3 += abs(t)
        i += 4
    while i < n:
        t = values[i]
        tot = s0 + t
        v = tot - s0
        err = (s0 - (tot - v)) + (t - v)
        s0 = tot
        lt = e0 + err
        lv = lt - e0
        d0 += abs((e0 - (lt - lv)) + (err - lv))
        e0 = lt
        m0 += abs(t)
        i += 1
    mag = (m0 + m1) + (m2 + m3)
    if mag == 0.0:
        return 0.0, True
    if not (mag <= _CERTIFIED_MAXIMUM):
        return 0.0, False
    s = s0
    e = e0
    d = (d0 + d1) + (d2 + d3)
    for t in (s1, s2, s3, e1, e2, e3):
        tot = s + t
        v = tot - s
        err = (s - (tot - v)) + (t - v)
        s = tot
        lt = e + err
        lv = lt - e
        d += abs((e - (lt - lv)) + (err - lv))
        e = lt
    rounded = s + e
    if d == 0.0:
        if rounded != 0.0:
            return rounded, True
    elif abs(rounded) >= _CERTIFIED_MINIMUM:
        v = rounded - s
        res = (s - (rounded - v)) + (e - v)
        mant, exp = math.frexp(abs(rounded))
        half = math.ldexp(1.0, exp - (55 if mant == 0.5 else 54))
        bound = 2.0 * d
        if bound < 0.5 * half and half - abs(res) > bound:
            return rounded, True
    return 0.0, False


@kernel(overloads="f64[2]:?", cache=True, nogil=True)
def _row_sums(values):
    """float64 [I]: for every row i of C-contiguous ``values`` [I, J], math.fsum over j."""
    n_rows, terms = values.shape
    result = np.empty(n_rows, dtype=np.float64)
    partials = np.empty(0, dtype=np.float64)
    for r in range(n_rows):
        row = values[r]
        total, ok = _sum1d_certified(row)
        if ok:
            result[r] = total
        else:
            if len(partials) != terms:
                partials = np.empty(terms, dtype=np.float64)
            result[r] = _fsum_row(row, partials)
    return result


@kernel(overloads="f64[2]:?, f64[1]", cache=True, nogil=True)
def _row_sums_weighted(values, weights):
    """float64 [I]: for every row i of C-contiguous ``values`` [I, J], math.fsum of weights[j] * values[i, j]."""
    n_rows, terms = values.shape
    result = np.empty(n_rows, dtype=np.float64)
    buf = np.empty(0, dtype=np.float64)
    partials = np.empty(0, dtype=np.float64)
    for r in range(n_rows):
        row = values[r]
        s0 = s1 = s2 = s3 = 0.0
        e0 = e1 = e2 = e3 = 0.0
        d0 = d1 = d2 = d3 = 0.0
        m0 = m1 = m2 = m3 = 0.0
        j = 0
        while j + 4 <= terms:
            t = weights[j] * row[j]
            tot = s0 + t
            v = tot - s0
            err = (s0 - (tot - v)) + (t - v)
            s0 = tot
            lt = e0 + err
            lv = lt - e0
            d0 += abs((e0 - (lt - lv)) + (err - lv))
            e0 = lt
            m0 += abs(t)

            t = weights[j + 1] * row[j + 1]
            tot = s1 + t
            v = tot - s1
            err = (s1 - (tot - v)) + (t - v)
            s1 = tot
            lt = e1 + err
            lv = lt - e1
            d1 += abs((e1 - (lt - lv)) + (err - lv))
            e1 = lt
            m1 += abs(t)

            t = weights[j + 2] * row[j + 2]
            tot = s2 + t
            v = tot - s2
            err = (s2 - (tot - v)) + (t - v)
            s2 = tot
            lt = e2 + err
            lv = lt - e2
            d2 += abs((e2 - (lt - lv)) + (err - lv))
            e2 = lt
            m2 += abs(t)

            t = weights[j + 3] * row[j + 3]
            tot = s3 + t
            v = tot - s3
            err = (s3 - (tot - v)) + (t - v)
            s3 = tot
            lt = e3 + err
            lv = lt - e3
            d3 += abs((e3 - (lt - lv)) + (err - lv))
            e3 = lt
            m3 += abs(t)
            j += 4
        while j < terms:
            t = weights[j] * row[j]
            tot = s0 + t
            v = tot - s0
            err = (s0 - (tot - v)) + (t - v)
            s0 = tot
            lt = e0 + err
            lv = lt - e0
            d0 += abs((e0 - (lt - lv)) + (err - lv))
            e0 = lt
            m0 += abs(t)
            j += 1
        mag = (m0 + m1) + (m2 + m3)
        if mag == 0.0:
            result[r] = 0.0
            continue
        if mag <= _CERTIFIED_MAXIMUM:
            s = s0
            e = e0
            d = (d0 + d1) + (d2 + d3)
            for t in (s1, s2, s3, e1, e2, e3):
                tot = s + t
                v = tot - s
                err = (s - (tot - v)) + (t - v)
                s = tot
                lt = e + err
                lv = lt - e
                d += abs((e - (lt - lv)) + (err - lv))
                e = lt
            rounded = s + e
            if d == 0.0:
                if rounded != 0.0:
                    result[r] = rounded
                    continue
            elif abs(rounded) >= _CERTIFIED_MINIMUM:
                v = rounded - s
                res = (s - (rounded - v)) + (e - v)
                mant, exp = math.frexp(abs(rounded))
                half = math.ldexp(1.0, exp - (55 if mant == 0.5 else 54))
                bound = 2.0 * d
                if bound < 0.5 * half and half - abs(res) > bound:
                    result[r] = rounded
                    continue
        if len(buf) != terms:
            buf = np.empty(terms, dtype=np.float64)
            partials = np.empty(terms, dtype=np.float64)
        for j in range(terms):
            buf[j] = weights[j] * row[j]
        result[r] = _fsum_row(buf, partials)
    return result


@kernel(overloads="f64[2]:?|f64[2]:F|f64[2]:F:ro|f64[2]:A|f64[2]:A:ro", cache=True, nogil=True)
def _column_sums_unweighted(values):
    """float64 [J]: for every column j of ``values`` [I, J], math.fsum over i without weight multiplication."""
    terms, n_columns = values.shape
    result = np.empty(n_columns, dtype=np.float64)
    running = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    errors = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    inexact = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    magnitude = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    row = np.empty(0, dtype=np.float64)
    partials = np.empty(0, dtype=np.float64)
    for start in range(0, n_columns, _COLUMN_BLOCK):
        width = min(_COLUMN_BLOCK, n_columns - start)
        running[:width] = 0.0
        errors[:width] = 0.0
        inexact[:width] = 0.0
        magnitude[:width] = 0.0
        for i in range(terms):
            line = values[i, start : start + width]
            for b in range(width):
                term = line[b]
                before = running[b]
                total = before + term
                virtual = total - before
                error = (before - (total - virtual)) + (term - virtual)
                running[b] = total
                low = errors[b]
                low_total = low + error
                low_virtual = low_total - low
                inexact[b] += abs((low - (low_total - low_virtual)) + (error - low_virtual))
                errors[b] = low_total
                magnitude[b] += abs(term)
        for b in range(width):
            size = magnitude[b]
            if size == 0.0:
                result[start + b] = 0.0
                continue
            if size <= _CERTIFIED_MAXIMUM:
                total = running[b]
                low = errors[b]
                rounded = total + low
                missing = inexact[b]
                if missing == 0.0:
                    if rounded != 0.0:
                        result[start + b] = rounded
                        continue
                elif abs(rounded) >= _CERTIFIED_MINIMUM:
                    virtual = rounded - total
                    residual = (total - (rounded - virtual)) + (low - virtual)
                    mantissa, exponent = math.frexp(abs(rounded))
                    half_spacing = math.ldexp(1.0, exponent - (55 if mantissa == 0.5 else 54))
                    bound = 2.0 * missing
                    if bound < 0.5 * half_spacing and half_spacing - abs(residual) > bound:
                        result[start + b] = rounded
                        continue
            if len(row) != terms:
                row = np.empty(terms, dtype=np.float64)
                partials = np.empty(terms, dtype=np.float64)
            for i in range(terms):
                row[i] = values[i, start + b]
            result[start + b] = _fsum_row(row, partials)
    return result


@kernel(overloads="f64[2]:?|f64[2]:F|f64[2]:F:ro|f64[2]:A|f64[2]:A:ro, f64[1]", cache=True, nogil=True)
def _column_sums(values, weights):
    """float64 [J]: for every column j of ``values`` [I, J], math.fsum of the rounded products
    weights[i] * values[i, j] over i: the correctly rounded value of their exact sum.

    Columns are summed in blocks whose running values stay in cache while the I rows stream
    through, with no weighted copy. Each column carries an error-free (TwoSum) running sum s,
    the TwoSum sum sigma of s's exact addition errors, and the float sum D of the |errors| of
    sigma itself, so that the exact total is s + sigma + d with |d| <= 2 D. Then r = s + sigma
    (rounded) is the correctly rounded total, hence fsum's value: always when D = 0 (s + sigma
    is the exact total), and otherwise when |e| + 2 D stays below half the float spacing around
    r (the smaller spacing when |r| is a power of two), e being the exact error of r. A column
    that does not certify (r = 0, non-finite or extreme magnitudes, a total too close to a
    rounding boundary) is summed by _fsum_row in its original order, so special values,
    exceptions and every finite result are exactly fsum's.
    """
    terms, n_columns = values.shape
    result = np.empty(n_columns, dtype=np.float64)
    running = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    errors = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    inexact = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    magnitude = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    row = np.empty(0, dtype=np.float64)
    partials = np.empty(0, dtype=np.float64)
    for start in range(0, n_columns, _COLUMN_BLOCK):
        width = min(_COLUMN_BLOCK, n_columns - start)
        running[:width] = 0.0
        errors[:width] = 0.0
        inexact[:width] = 0.0
        magnitude[:width] = 0.0
        for i in range(terms):
            weight = weights[i]
            line = values[i, start : start + width]
            for b in range(width):
                term = weight * line[b]
                before = running[b]
                total = before + term
                virtual = total - before
                error = (before - (total - virtual)) + (term - virtual)
                running[b] = total
                low = errors[b]
                low_total = low + error
                low_virtual = low_total - low
                inexact[b] += abs((low - (low_total - low_virtual)) + (error - low_virtual))
                errors[b] = low_total
                magnitude[b] += abs(term)
        for b in range(width):
            size = magnitude[b]
            if size == 0.0:
                # Every term is a signed zero; fsum returns +0.0.
                result[start + b] = 0.0
                continue
            if size <= _CERTIFIED_MAXIMUM:
                total = running[b]
                low = errors[b]
                rounded = total + low
                missing = inexact[b]
                if missing == 0.0:
                    if rounded != 0.0:
                        result[start + b] = rounded
                        continue
                elif abs(rounded) >= _CERTIFIED_MINIMUM:
                    virtual = rounded - total
                    residual = (total - (rounded - virtual)) + (low - virtual)
                    mantissa, exponent = math.frexp(abs(rounded))
                    half_spacing = math.ldexp(1.0, exponent - (55 if mantissa == 0.5 else 54))
                    bound = 2.0 * missing
                    if bound < 0.5 * half_spacing and half_spacing - abs(residual) > bound:
                        result[start + b] = rounded
                        continue
            if len(row) != terms:
                row = np.empty(terms, dtype=np.float64)
                partials = np.empty(terms, dtype=np.float64)
            for i in range(terms):
                row[i] = weights[i] * values[i, start + b]
            result[start + b] = _fsum_row(row, partials)
    return result


@kernel(
    overloads="f32[1]:?|f32[1]:A|f32[1]:A:ro|f64[1]|f64[1]:ro|f64[1]:A|f64[1]:A:ro, i64, i64, f64",
    cache=True, inline="always", nogil=True,
)
def max_range(values, lo, hi, initial):
    """max(initial, values[lo:hi]) through eight independent running maxima (two below eight
    values), propagating NaN from either initial or any element in values[lo:hi]."""
    if hi - lo < 8:
        m0 = initial
        m1 = -np.inf
        z = lo
        while z + 2 <= hi:
            v = float(values[z])
            m0 = v if (v > m0 or math.isnan(v)) else m0
            v = float(values[z + 1])
            m1 = v if (v > m1 or math.isnan(v)) else m1
            z += 2
        if z < hi:
            v = float(values[z])
            m0 = v if (v > m0 or math.isnan(v)) else m0
        return m1 if (m1 > m0 or math.isnan(m1)) else m0
    m0 = initial
    m1 = m2 = m3 = m4 = m5 = m6 = m7 = -np.inf
    z = lo
    while z + 8 <= hi:
        v = float(values[z])
        m0 = v if (v > m0 or math.isnan(v)) else m0
        v = float(values[z + 1])
        m1 = v if (v > m1 or math.isnan(v)) else m1
        v = float(values[z + 2])
        m2 = v if (v > m2 or math.isnan(v)) else m2
        v = float(values[z + 3])
        m3 = v if (v > m3 or math.isnan(v)) else m3
        v = float(values[z + 4])
        m4 = v if (v > m4 or math.isnan(v)) else m4
        v = float(values[z + 5])
        m5 = v if (v > m5 or math.isnan(v)) else m5
        v = float(values[z + 6])
        m6 = v if (v > m6 or math.isnan(v)) else m6
        v = float(values[z + 7])
        m7 = v if (v > m7 or math.isnan(v)) else m7
        z += 8
    while z < hi:
        v = float(values[z])
        m0 = v if (v > m0 or math.isnan(v)) else m0
        z += 1
    m0 = m1 if (m1 > m0 or math.isnan(m1)) else m0
    m2 = m3 if (m3 > m2 or math.isnan(m3)) else m2
    m4 = m5 if (m5 > m4 or math.isnan(m5)) else m4
    m6 = m7 if (m7 > m6 or math.isnan(m7)) else m6
    m0 = m2 if (m2 > m0 or math.isnan(m2)) else m0
    m4 = m6 if (m6 > m4 or math.isnan(m6)) else m4
    return m4 if (m4 > m0 or math.isnan(m4)) else m0
