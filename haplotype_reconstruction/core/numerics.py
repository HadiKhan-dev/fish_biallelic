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
            return float(total) if ok else float(_fsum_1d_compiled(flat))
        if values.flags.f_contiguous:
            flat = values.ravel(order="F")
            total, ok = _sum1d_certified(flat)
            if ok:
                return float(total)
            return float(_fsum_1d_compiled(flat)) if values.ndim <= 1 else _fsum_c_order(values)
        if values.ndim == 1:
            total, ok = _sum1d_certified(values)
            return float(total) if ok else float(_fsum_1d_compiled(np.ascontiguousarray(values)))
        if values.ndim == 2:
            total, ok = _sum2d_strided(values)
            if ok:
                return float(total)
            return _fsum_c_order(values)
        if values.size <= _FSUM_CHUNK:
            flat = np.ascontiguousarray(values).ravel(order="C")
            total, ok = _sum1d_certified(flat)
            return float(total) if ok else float(_fsum_1d_compiled(flat))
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


@kernel(overloads="i64[1]", cache=True, nogil=True, inline="always")
def _xsum_carry(sacc):
    """Propagate carries through 67-limb superaccumulator ``sacc`` and return the top carry."""
    carry = np.int64(0)
    for c in range(67):
        v = sacc[c] + carry
        sacc[c] = v & np.int64(0xFFFFFFFF)
        carry = v >> np.int64(32)
    return carry


@kernel(overloads="f64[1]:?, i64[1]", cache=True, nogil=True, inline="always")
def _xsum_accumulate(row, sacc):
    """Accumulate C-contiguous finite ``row`` (with ``sum(|row|) <= 2**1000``) into 67-limb superaccumulator ``sacc``."""
    u = row.view(np.uint64)
    n = len(u)
    chunk_step = 1 << 27
    start = 0
    while start < n:
        stop = start + chunk_step
        if stop > n:
            stop = n
        for i in range(start, stop):
            bits = u[i]
            exp = (bits >> np.uint64(52)) & np.uint64(0x7FF)
            mant = bits & np.uint64(0xFFFFFFFFFFFFF)
            if exp != np.uint64(0):
                mant |= np.uint64(0x10000000000000)
                bit_pos = np.int64(exp) - np.int64(1)
            else:
                if mant == np.uint64(0):
                    continue
                bit_pos = np.int64(0)
            chunk = bit_pos >> 5
            shift = np.uint64(bit_pos & 31)
            m_lo = mant & np.uint64(0xFFFFFFFF)
            m_hi = mant >> np.uint64(32)
            p0 = m_lo << shift
            p1 = m_hi << shift
            lo = np.int64(p0 & np.uint64(0xFFFFFFFF))
            mid = np.int64((p0 >> np.uint64(32)) + (p1 & np.uint64(0xFFFFFFFF)))
            hi = np.int64(p1 >> np.uint64(32))
            mask = -np.int64(bits >> np.uint64(63))
            sacc[chunk] += (lo ^ mask) - mask
            sacc[chunk + 1] += (mid ^ mask) - mask
            sacc[chunk + 2] += (hi ^ mask) - mask
        if stop < n:
            _xsum_carry(sacc)
        start = stop


@kernel(overloads="i64[1]", cache=True, nogil=True, inline="always")
def _xsum_finalize(sacc):
    """Carry-propagate and round 67-limb superaccumulator ``sacc`` to exact IEEE-754 float64 (``math.fsum``)."""
    # Intermediate _xsum_carry calls normalize sacc mod 2**2144 and discard their carry-out, so a
    # negative sum already has guard limb sacc[66] == 0xFFFFFFFF and final carry == 0. Because every
    # caller guarantees sum(|values|) <= 2**1000 (|S| <= 2**2074 < 2**2112), sacc[66]'s sign bit is exact.
    _xsum_carry(sacc)
    neg = (sacc[66] & np.int64(0x80000000)) != 0
    if neg:
        c2 = np.int64(1)
        for c in range(67):
            v = ((~sacc[c]) & np.int64(0xFFFFFFFF)) + c2
            sacc[c] = v & np.int64(0xFFFFFFFF)
            c2 = v >> np.int64(32)
    top = 66
    while top >= 0 and sacc[top] == 0:
        top -= 1
    if top < 0:
        return 0.0
    w = np.uint64(sacc[top])
    hb = 31
    while hb > 0 and ((w >> np.uint64(hb)) & np.uint64(1)) == np.uint64(0):
        hb -= 1
    msb = top * 32 + hb
    if msb >= 52:
        low_bit = msb - 52
        lc = low_bit >> 5
        ls = np.uint64(low_bit & 31)
        sig = np.uint64(sacc[lc]) >> ls
        if lc + 1 <= top:
            sig |= np.uint64(sacc[lc + 1]) << (np.uint64(32) - ls)
        if lc + 2 <= top and ls > np.uint64(11):
            sig |= np.uint64(sacc[lc + 2]) << (np.uint64(64) - ls)
        sig &= np.uint64(0x1FFFFFFFFFFFFF)
        rpos = low_bit - 1
        rbit = np.uint64(0)
        sticky = np.uint64(0)
        if rpos >= 0:
            rc = rpos >> 5
            rs = np.uint64(rpos & 31)
            rbit = (np.uint64(sacc[rc]) >> rs) & np.uint64(1)
            if rs > np.uint64(0):
                if np.uint64(sacc[rc]) & ((np.uint64(1) << rs) - np.uint64(1)):
                    sticky = np.uint64(1)
            if sticky == np.uint64(0):
                for k in range(rc - 1, -1, -1):
                    if sacc[k] != 0:
                        sticky = np.uint64(1)
                        break
        if rbit != np.uint64(0) and (sticky != np.uint64(0) or (sig & np.uint64(1)) != np.uint64(0)):
            sig += np.uint64(1)
            if sig == np.uint64(0x20000000000000):
                sig >>= np.uint64(1)
                msb += 1
        ieee_exp = msb - 51
        out_bits = (np.uint64(ieee_exp) << np.uint64(52)) | (sig & np.uint64(0xFFFFFFFFFFFFF))
    else:
        out_bits = np.uint64(sacc[0]) | (np.uint64(sacc[1]) << np.uint64(32))
    if neg:
        out_bits |= np.uint64(0x8000000000000000)
    tmp = np.empty(1, dtype=np.uint64)
    tmp[0] = out_bits
    return tmp.view(np.float64)[0]


@kernel(overloads="f64[1]:?, i64[1]", cache=True, nogil=True, inline="always")
def _xsum_1d(row, sacc):
    """Exact math.fsum of C-contiguous finite ``row`` (``sum(|row|) <= 2**1000``) via superaccumulator."""
    for c in range(67):
        sacc[c] = 0
    _xsum_accumulate(row, sacc)
    return _xsum_finalize(sacc)


@kernel(overloads="f64[1]:?, f64[1]", cache=True, nogil=True, inline="always")
def _fsum_special_or_exact(row, partials):
    """O(N) fast path for non-finite rows whose finite terms cannot overflow, else exact ``_fsum_row``."""
    finite_mag = 0.0
    special_sum = 0.0
    inf_sum = 0.0
    has_nonfinite = False
    for index in range(len(row)):
        value = row[index]
        if math.isfinite(value):
            finite_mag += abs(value)
        else:
            has_nonfinite = True
            special_sum += value
            if math.isinf(value):
                inf_sum += value
    if has_nonfinite and finite_mag <= _CERTIFIED_MAXIMUM:
        if math.isnan(inf_sum):
            raise ValueError("-inf + inf in fsum")
        return special_sum
    return _fsum_row(row, partials)


@kernel(overloads="f64[1]:?", cache=True, nogil=True)
def _fsum_1d_compiled(values):
    """Compiled exact math.fsum fallback for C-contiguous 1D arrays (avoids Python ``.tolist()``)."""
    finite_mag = 0.0
    special_sum = 0.0
    inf_sum = 0.0
    has_nonfinite = False
    for index in range(len(values)):
        value = values[index]
        if math.isfinite(value):
            finite_mag += abs(value)
        else:
            has_nonfinite = True
            special_sum += value
            if math.isinf(value):
                inf_sum += value
    if not has_nonfinite and finite_mag <= _CERTIFIED_MAXIMUM:
        sacc = np.zeros(67, dtype=np.int64)
        _xsum_accumulate(values, sacc)
        return _xsum_finalize(sacc)
    if has_nonfinite and finite_mag <= _CERTIFIED_MAXIMUM:
        if math.isnan(inf_sum):
            raise ValueError("-inf + inf in fsum")
        return special_sum
    partials = np.empty(len(values), dtype=np.float64)
    return _fsum_row(values, partials)


@kernel(overloads="f64[2]:A|f64[2]:A:ro", cache=True, nogil=True)
def _sum2d_strided(values):
    """Compiled scalar sum over a strided 2D float64 view: TwoSum certification + superaccumulator fallback."""
    rows, cols = values.shape
    s0 = s1 = s2 = s3 = 0.0
    e0 = e1 = e2 = e3 = 0.0
    d0 = d1 = d2 = d3 = 0.0
    m0 = m1 = m2 = m3 = 0.0
    for r in range(rows):
        row = values[r]
        j = 0
        while j + 4 <= cols:
            t = row[j]
            tot = s0 + t
            v = tot - s0
            err = (s0 - (tot - v)) + (t - v)
            s0 = tot
            lt = e0 + err
            lv = lt - e0
            d0 += abs((e0 - (lt - lv)) + (err - lv))
            e0 = lt
            m0 += abs(t)

            t = row[j + 1]
            tot = s1 + t
            v = tot - s1
            err = (s1 - (tot - v)) + (t - v)
            s1 = tot
            lt = e1 + err
            lv = lt - e1
            d1 += abs((e1 - (lt - lv)) + (err - lv))
            e1 = lt
            m1 += abs(t)

            t = row[j + 2]
            tot = s2 + t
            v = tot - s2
            err = (s2 - (tot - v)) + (t - v)
            s2 = tot
            lt = e2 + err
            lv = lt - e2
            d2 += abs((e2 - (lt - lv)) + (err - lv))
            e2 = lt
            m2 += abs(t)

            t = row[j + 3]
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
        while j < cols:
            t = row[j]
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
        return 0.0, True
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
                return rounded, True
        elif abs(rounded) >= _CERTIFIED_MINIMUM:
            v = rounded - s
            res = (s - (rounded - v)) + (e - v)
            mant, exp = math.frexp(abs(rounded))
            half = math.ldexp(1.0, exp - (55 if mant == 0.5 else 54))
            bound = 2.0 * d
            if bound < 0.5 * half and half - abs(res) > bound:
                return rounded, True
        sacc = np.zeros(67, dtype=np.int64)
        buf_cap = cols if cols < 65536 else 65536
        row_buf = np.empty(buf_cap, dtype=np.float64)
        since_carry = 0
        carry_limit = 1 << 27
        for r in range(rows):
            row = values[r]
            c0 = 0
            while c0 < cols:
                c1 = c0 + buf_cap
                if c1 > cols:
                    c1 = cols
                m = c1 - c0
                for j in range(m):
                    row_buf[j] = row[c0 + j]
                _xsum_accumulate(row_buf[:m], sacc)
                since_carry += m
                if since_carry >= carry_limit:
                    _xsum_carry(sacc)
                    since_carry = 0
                c0 = c1
        return _xsum_finalize(sacc), True
    return 0.0, False


@kernel(overloads="f64[2]:?", cache=True, nogil=True)
def _row_sums(values):
    """float64 [I]: for every row i of C-contiguous ``values`` [I, J], math.fsum over j."""
    n_rows, terms = values.shape
    result = np.empty(n_rows, dtype=np.float64)
    partials = np.empty(0, dtype=np.float64)
    sacc = np.empty(67, dtype=np.int64)
    for r in range(n_rows):
        row = values[r]
        total, ok = _sum1d_certified(row)
        if ok:
            result[r] = total
        else:
            finite_mag = 0.0
            has_nonfinite = False
            for j in range(terms):
                v = row[j]
                if math.isfinite(v):
                    finite_mag += abs(v)
                else:
                    has_nonfinite = True
                    break
            if not has_nonfinite and finite_mag <= _CERTIFIED_MAXIMUM:
                result[r] = _xsum_1d(row, sacc)
            else:
                if len(partials) != terms:
                    partials = np.empty(terms, dtype=np.float64)
                result[r] = _fsum_special_or_exact(row, partials)
    return result


@kernel(overloads="f64[2]:?, f64[1]", cache=True, nogil=True)
def _row_sums_weighted(values, weights):
    """float64 [I]: for every row i of C-contiguous ``values`` [I, J], math.fsum of weights[j] * values[i, j]."""
    n_rows, terms = values.shape
    result = np.empty(n_rows, dtype=np.float64)
    buf = np.empty(0, dtype=np.float64)
    partials = np.empty(0, dtype=np.float64)
    sacc = np.empty(67, dtype=np.int64)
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
        for j in range(terms):
            buf[j] = weights[j] * row[j]
        if mag <= _CERTIFIED_MAXIMUM:
            result[r] = _xsum_1d(buf, sacc)
        else:
            if len(partials) != terms:
                partials = np.empty(terms, dtype=np.float64)
            result[r] = _fsum_special_or_exact(buf, partials)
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
    bad_idx = np.empty(_COLUMN_BLOCK, dtype=np.int64)
    xsum_idx = np.empty(_COLUMN_BLOCK, dtype=np.int64)
    spec_idx = np.empty(_COLUMN_BLOCK, dtype=np.int64)
    spec_fmag = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    spec_ssum = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    spec_isum = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    spec_nf = np.empty(_COLUMN_BLOCK, dtype=np.uint8)
    bad_buf = np.empty((0, 0), dtype=np.float64)
    saccs = np.empty((0, 67), dtype=np.int64)
    col_buf = np.empty(0, dtype=np.float64)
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
        n_bad = 0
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
            bad_idx[n_bad] = b
            n_bad += 1
        if n_bad > 0:
            n_xsum = 0
            n_spec = 0
            for k in range(n_bad):
                b = bad_idx[k]
                if magnitude[b] <= _CERTIFIED_MAXIMUM:
                    xsum_idx[n_xsum] = b
                    n_xsum += 1
                else:
                    spec_idx[n_spec] = b
                    n_spec += 1
            if n_xsum > 0:
                # Bounded <= 16 MiB row-major block transpose avoids strided cache thrashing and OOM (MED-10).
                row_tile = (2 * 1024 * 1024) // n_xsum
                if row_tile < 1:
                    row_tile = 1
                if row_tile > terms:
                    row_tile = terms
                if bad_buf.shape[0] < n_xsum or bad_buf.shape[1] < row_tile:
                    bad_buf = np.empty((n_xsum, row_tile), dtype=np.float64)
                if saccs.shape[0] < n_xsum:
                    saccs = np.empty((n_xsum, 67), dtype=np.int64)
                for k in range(n_xsum):
                    for c in range(67):
                        saccs[k, c] = 0
                since_carry = 0
                carry_limit = 1 << 27
                t0 = 0
                while t0 < terms:
                    t1 = t0 + row_tile
                    if t1 > terms:
                        t1 = terms
                    tlen = t1 - t0
                    for i in range(t0, t1):
                        line = values[i, start : start + width]
                        off = i - t0
                        for k in range(n_xsum):
                            bad_buf[k, off] = line[xsum_idx[k]]
                    for k in range(n_xsum):
                        _xsum_accumulate(bad_buf[k, :tlen], saccs[k])
                    since_carry += tlen
                    if since_carry >= carry_limit:
                        for k in range(n_xsum):
                            _xsum_carry(saccs[k])
                        since_carry = 0
                    t0 = t1
                for k in range(n_xsum):
                    result[start + xsum_idx[k]] = _xsum_finalize(saccs[k])
            if n_spec > 0:
                for k in range(n_spec):
                    spec_fmag[k] = 0.0
                    spec_ssum[k] = 0.0
                    spec_isum[k] = 0.0
                    spec_nf[k] = 0
                for i in range(terms):
                    line = values[i, start : start + width]
                    for k in range(n_spec):
                        v = line[spec_idx[k]]
                        if math.isfinite(v):
                            spec_fmag[k] += abs(v)
                        else:
                            spec_nf[k] = 1
                            spec_ssum[k] += v
                            if math.isinf(v):
                                spec_isum[k] += v
                for k in range(n_spec):
                    b = spec_idx[k]
                    if spec_nf[k] != 0 and spec_fmag[k] <= _CERTIFIED_MAXIMUM:
                        if math.isnan(spec_isum[k]):
                            raise ValueError("-inf + inf in fsum")
                        result[start + b] = spec_ssum[k]
                    else:
                        if len(col_buf) != terms:
                            col_buf = np.empty(terms, dtype=np.float64)
                        if len(partials) != terms:
                            partials = np.empty(terms, dtype=np.float64)
                        col = start + b
                        for i in range(terms):
                            col_buf[i] = values[i, col]
                        result[col] = _fsum_row(col_buf, partials)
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
    rounding boundary) is transposed in row-major order and summed via the exact superaccumulator
    or ``_fsum_special_or_exact``, so special values, exceptions and every finite result are
    exactly fsum's.
    """
    terms, n_columns = values.shape
    result = np.empty(n_columns, dtype=np.float64)
    running = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    errors = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    inexact = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    magnitude = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    bad_idx = np.empty(_COLUMN_BLOCK, dtype=np.int64)
    xsum_idx = np.empty(_COLUMN_BLOCK, dtype=np.int64)
    spec_idx = np.empty(_COLUMN_BLOCK, dtype=np.int64)
    spec_fmag = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    spec_ssum = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    spec_isum = np.empty(_COLUMN_BLOCK, dtype=np.float64)
    spec_nf = np.empty(_COLUMN_BLOCK, dtype=np.uint8)
    bad_buf = np.empty((0, 0), dtype=np.float64)
    saccs = np.empty((0, 67), dtype=np.int64)
    col_buf = np.empty(0, dtype=np.float64)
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
        n_bad = 0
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
            bad_idx[n_bad] = b
            n_bad += 1
        if n_bad > 0:
            n_xsum = 0
            n_spec = 0
            for k in range(n_bad):
                b = bad_idx[k]
                if magnitude[b] <= _CERTIFIED_MAXIMUM:
                    xsum_idx[n_xsum] = b
                    n_xsum += 1
                else:
                    spec_idx[n_spec] = b
                    n_spec += 1
            if n_xsum > 0:
                row_tile = (2 * 1024 * 1024) // n_xsum
                if row_tile < 1:
                    row_tile = 1
                if row_tile > terms:
                    row_tile = terms
                if bad_buf.shape[0] < n_xsum or bad_buf.shape[1] < row_tile:
                    bad_buf = np.empty((n_xsum, row_tile), dtype=np.float64)
                if saccs.shape[0] < n_xsum:
                    saccs = np.empty((n_xsum, 67), dtype=np.int64)
                for k in range(n_xsum):
                    for c in range(67):
                        saccs[k, c] = 0
                since_carry = 0
                carry_limit = 1 << 27
                t0 = 0
                while t0 < terms:
                    t1 = t0 + row_tile
                    if t1 > terms:
                        t1 = terms
                    tlen = t1 - t0
                    for i in range(t0, t1):
                        weight = weights[i]
                        line = values[i, start : start + width]
                        off = i - t0
                        for k in range(n_xsum):
                            bad_buf[k, off] = weight * line[xsum_idx[k]]
                    for k in range(n_xsum):
                        _xsum_accumulate(bad_buf[k, :tlen], saccs[k])
                    since_carry += tlen
                    if since_carry >= carry_limit:
                        for k in range(n_xsum):
                            _xsum_carry(saccs[k])
                        since_carry = 0
                    t0 = t1
                for k in range(n_xsum):
                    result[start + xsum_idx[k]] = _xsum_finalize(saccs[k])
            if n_spec > 0:
                for k in range(n_spec):
                    spec_fmag[k] = 0.0
                    spec_ssum[k] = 0.0
                    spec_isum[k] = 0.0
                    spec_nf[k] = 0
                for i in range(terms):
                    weight = weights[i]
                    line = values[i, start : start + width]
                    for k in range(n_spec):
                        v = weight * line[spec_idx[k]]
                        if math.isfinite(v):
                            spec_fmag[k] += abs(v)
                        else:
                            spec_nf[k] = 1
                            spec_ssum[k] += v
                            if math.isinf(v):
                                spec_isum[k] += v
                for k in range(n_spec):
                    b = spec_idx[k]
                    if spec_nf[k] != 0 and spec_fmag[k] <= _CERTIFIED_MAXIMUM:
                        if math.isnan(spec_isum[k]):
                            raise ValueError("-inf + inf in fsum")
                        result[start + b] = spec_ssum[k]
                    else:
                        if len(col_buf) != terms:
                            col_buf = np.empty(terms, dtype=np.float64)
                        if len(partials) != terms:
                            partials = np.empty(terms, dtype=np.float64)
                        col = start + b
                        for i in range(terms):
                            col_buf[i] = weights[i] * values[i, col]
                        result[col] = _fsum_row(col_buf, partials)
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
