"""Linking proxies: the sites of an input component the linker (and the batch partition) reads.

When a component has at most ``max_sites`` sites (or at most ``max_sites`` usable sites), all sites
(respectively all usable sites) are kept unchanged so sparse and level-1 blocks lose no information.
For larger components (higher assembly levels or dense sequencing), the selector locks the first and
last ``endpoint_anchors`` usable sites so component boundaries stay densely anchored, caps contiguous
interior zero-Morgan coldspot plateaus (``ΔM = 0``) within the genetic map's knot span ``[knots[0],
knots[-1]]`` to at most ``coldspot_cap`` sites, and allocates the remaining interior budget across an
odd number of equal-Morgan strata with exact chromosome-mirror symmetry. When no genetic map is
supplied (or a map-free contig has zero fallback rate), the interior budget is filled by mirror-safe
symmetric uniform stride without coldspot capping.

Owns the linker proxies boundary (AJ05). Must not read files, clocks or
environment, allocate execution resources or publish diagnostics.
Method: docs/methods/assembly.md#linker.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from haplotype_reconstruction.core.kernels import kernel

from ...shared.symmetry import ceil_snap as _ceil_snap
from ...shared.symmetry import symmetric_stride as _shared_symmetric_stride
from ..parameters import LINKER_TARGET_SPACING_MORGANS, LinkerParameters

if TYPE_CHECKING:
    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap

_DEFAULT_LINKER = LinkerParameters()
DEFAULT_ENDPOINT_ANCHORS = _DEFAULT_LINKER.endpoint_anchors
DEFAULT_COLDSPOT_CAP = _DEFAULT_LINKER.coldspot_cap
DEFAULT_TARGET_SPACING_MORGANS = LINKER_TARGET_SPACING_MORGANS
_SNAP_TOL = 1e-11


def _symmetric_target(n: int, target: int, *, allow_zero: bool) -> int:
    """Adjust ``target`` so ``symmetric_stride`` on ``n`` items is exact under chromosome reversal.

    An odd proper subset of an even-length sequence cannot be a palindrome; decrementing by 1 restores
    exact mirror symmetry whenever doing so does not empty the entire proxy output.
    """
    t = min(n, max(0, int(target)))
    if 0 < t < n and n % 2 == 0 and t % 2 == 1:
        if t >= 2 or allow_zero:
            t -= 1
    if t == 0 and not allow_zero and n > 0:
        t = 1
    return t


def _nonempty_fallback(cand: np.ndarray, limit: int) -> np.ndarray:
    """Guarantee at least one usable proxy site (mirror-symmetric when ``limit >= 2``)."""
    n = len(cand)
    if n == 0 or limit <= 0:
        return cand[:0]
    t = 2 if (limit >= 2 and n % 2 == 0) else 1
    return symmetric_stride(cand, min(n, t))


def symmetric_stride(indices: np.ndarray, target: int, *, right_bias: bool = False) -> np.ndarray:
    """Select ``target`` elements from ascending ``indices`` by uniform chromosome-mirror-symmetric spacing.

    For ``target >= 2`` and ``len(indices) > target``, keeps both endpoints and places paired picks at
    ``idx`` and ``(len(indices) - 1) - idx``. When ``target`` is odd and ``len(indices)`` is even, the
    middle pick breaks the exact tie toward the left (``(n - 1) // 2``) when ``right_bias=False`` and
    toward the right (``n // 2``) when ``right_bias=True``, so mirrored halves map onto each other
    identically.
    """
    if right_bias:
        return _shared_symmetric_stride(indices[::-1], target)[::-1]
    return _shared_symmetric_stride(indices, target)


@kernel(overloads="f64[1], i64, f64, f64", cache=True, nogil=True)
def _cap_plateaus_kernel(coords, cap, c_first, c_last):
    """Streaming plateau cap over ascending ``coords``: returns ``(capped, local_indices)``.

    When no contiguous ``ΔM == 0`` run exceeds ``cap``, returns ``(False, empty)`` with zero allocations.
    ``c_first`` and ``c_last`` are the full interior's Morgan endpoints so odd-``cap`` tie breaking mirrors
    symmetrically even when ``coords`` is a partial-knot sub-slice.
    """
    n = len(coords)
    if n < 2 or (cap > 0 and n <= cap):
        return False, np.empty(0, dtype=np.int64)
    span_m = c_last - c_first
    any_oversized = False
    total_out = 0
    s = 0
    while s < n:
        c = coords[s]
        e = s + 1
        while e < n and coords[e] == c:
            e += 1
        run_len = e - s
        if run_len >= 2 and run_len > cap:
            any_oversized = True
            t = cap
            if t > 0 and t % 2 == 1 and run_len % 2 == 0:
                if span_m > 0.0:
                    is_mid = abs((c - c_first) - (c_last - coords[e - 1])) <= _SNAP_TOL * span_m
                else:
                    is_mid = s == (n - e)
                if is_mid:
                    t -= 1
            total_out += t
        else:
            total_out += run_len
        s = e
    if not any_oversized:
        return False, np.empty(0, dtype=np.int64)

    out = np.empty(total_out, dtype=np.int64)
    pos = 0
    s = 0
    while s < n:
        c = coords[s]
        e = s + 1
        while e < n and coords[e] == c:
            e += 1
        run_len = e - s
        if run_len >= 2 and run_len > cap:
            t = cap
            rb = False
            if span_m > 0.0:
                d_l = c - c_first
                d_r = c_last - coords[e - 1]
                is_mid = abs(d_l - d_r) <= _SNAP_TOL * span_m
                rb = d_l > d_r
            else:
                is_mid = s == (n - e)
                rb = s > (n - e)
            if is_mid and t > 0 and t % 2 == 1 and run_len % 2 == 0:
                t -= 1
            if t > 0:
                if t == 1:
                    out[pos] = s + (run_len // 2 if rb else (run_len - 1) // 2)
                else:
                    half = t // 2
                    denom = t - 1
                    span = run_len - 1
                    for k in range(half):
                        idx = (k * span + denom // 2) // denom
                        out[pos + k] = s + idx
                        out[pos + t - 1 - k] = s + span - idx
                    if t % 2 == 1:
                        out[pos + half] = s + (run_len // 2 if rb else (run_len - 1) // 2)
                pos += t
        else:
            for j in range(s, e):
                out[pos] = j
                pos += 1
        s = e
    return True, out


@kernel(overloads="f64[1], f64, i64", cache=True, nogil=True)
def _group_morgan_strata(m_int, span, g_count):
    """Single-pass mirror-symmetric Morgan-stratum grouping into ``(uniq, first_idx, counts)`` (O(G) memory).

    Snaps ``(d / span) * g_count`` within ``1e-11 * max(1, val)`` of an integer boundary so 1-ULP
    ``cumulative_morgans`` drift under chromosome mirroring or coordinate translation never shifts a stratum.
    """
    n = len(m_int)
    m0 = m_int[0]
    m1 = m_int[n - 1]
    mid_stratum = g_count // 2
    g_float = float(g_count)
    tol = _SNAP_TOL
    uniq = np.empty(g_count, dtype=np.int64)
    first_idx = np.empty(g_count, dtype=np.int64)
    counts = np.empty(g_count, dtype=np.int64)
    n_occ = 0
    prev = -1
    for i in range(n):
        d_left = m_int[i] - m0
        d_right = m1 - m_int[i]
        if abs(d_left - d_right) <= tol * span:
            g = mid_stratum
        elif d_left < d_right:
            val = (d_left / span) * g_float
            nearest = math.floor(val + 0.5)
            scale = val if val > 1.0 else 1.0
            if abs(val - nearest) <= tol * scale:
                g = int(nearest)
            else:
                g = int(math.floor(val))
            if g >= g_count:
                g = g_count - 1
            elif g < 0:
                g = 0
        else:
            val = (d_right / span) * g_float
            nearest = math.floor(val + 0.5)
            scale = val if val > 1.0 else 1.0
            if abs(val - nearest) <= tol * scale:
                g = int(nearest)
            else:
                g = int(math.floor(val))
            if g >= g_count:
                g = g_count - 1
            elif g < 0:
                g = 0
            g = (g_count - 1) - g
        if g < prev:
            g = prev
        if g != prev:
            if n_occ > 0:
                counts[n_occ - 1] = i - first_idx[n_occ - 1]
            uniq[n_occ] = g
            first_idx[n_occ] = i
            n_occ += 1
            prev = g
    if n_occ > 0:
        counts[n_occ - 1] = n - first_idx[n_occ - 1]
    return uniq[:n_occ], first_idx[:n_occ], counts[:n_occ]


def _mutable_c_float64(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array, dtype=np.float64).reshape(-1)
    if arr.flags.c_contiguous and arr.flags.writeable:
        return arr
    return np.array(arr, dtype=np.float64, order="C", copy=True)


def proxy_from_usable(
    usable: np.ndarray,
    max_sites: int,
    positions: np.ndarray | None = None,
    genetic_map: ChromosomeGeneticMap | None = None,
    *,
    endpoint_anchors: int = DEFAULT_ENDPOINT_ANCHORS,
    coldspot_cap: int = DEFAULT_COLDSPOT_CAP,
    target_spacing_morgans: float = DEFAULT_TARGET_SPACING_MORGANS,
) -> np.ndarray:
    """Site indices (int64, ascending) of a block's linking proxy from its usable-site mask.

    A block with at most ``max_sites`` total sites keeps every site (emissions marginalise unknown alleles
    at partial sites). A block without any usable site keeps every site (unresolved pass-through). A larger
    block with at most ``max_sites`` usable sites keeps all usable sites. Otherwise:

    1. Lock the first ``e`` and last ``e`` usable sites, ``e = min(endpoint_anchors, max_sites // 2)``.
    2. When ``genetic_map`` and ``positions`` are supplied:
       - On a supplied map (``genetic_map.has_map``), cap contiguous interior ``ΔM == 0`` plateaus strictly
         within ``[knots[0], knots[-1]]`` to at most ``coldspot_cap`` sites (unmapped fallback tails are not
         coldspot-capped), then allocate the remaining interior budget across an odd number ``G`` of
         equal-Morgan strata by water-filling with exact chromosome-mirror symmetry.
       - On a map-free contig, use relative coordinates ``(pos - pos[0]) * fallback_rate_per_bp`` when
         ``fallback_rate_per_bp > 0`` (eliminating origin-cancellation drift), or fall back directly to
         mirror-safe ``symmetric_stride`` when ``fallback_rate_per_bp == 0``.
    3. When ``genetic_map`` or ``positions`` is ``None``, fill the interior budget via mirror-safe
       ``symmetric_stride``. Never returns an empty array when ``max_sites >= 1`` and usable sites exist.
    """
    usable_arr = np.asarray(usable, dtype=np.bool_)
    total = len(usable_arr)
    limit = int(max_sites)
    if limit <= 0:
        return np.empty(0, dtype=np.int64)
    if total <= limit:
        return np.arange(total, dtype=np.int64)
    cand = np.flatnonzero(usable_arr).astype(np.int64, copy=False)
    n_cand = len(cand)
    if n_cand == 0:
        return np.arange(total, dtype=np.int64)
    if n_cand <= limit:
        return cand

    e = min(max(0, int(endpoint_anchors)), limit // 2)
    left_ep = cand[:e]
    right_ep = cand[n_cand - e :]
    interior = cand[e : n_cand - e]
    budget = limit - 2 * e
    if budget <= 0:
        out = np.concatenate((left_ep, right_ep))
        return out if len(out) > 0 else _nonempty_fallback(cand, limit)
    if len(interior) <= budget:
        return np.concatenate((left_ep, interior, right_ep))

    if genetic_map is None or positions is None:
        sel = symmetric_stride(interior, _symmetric_target(len(interior), budget, allow_zero=(e > 0)))
        out = np.concatenate((left_ep, sel, right_ep))
        return out if len(out) > 0 else _nonempty_fallback(cand, limit)

    pos_int = positions[e : total - e] if n_cand == total else positions[interior]
    cap = max(0, int(coldspot_cap))

    if not genetic_map.has_map:
        rate = float(genetic_map.fallback_rate_per_bp)
        span = float(genetic_map.interval_morgans(float(pos_int[0]), float(pos_int[-1])))
        if rate <= 0.0 or span <= 0.0:
            # Map-free zero-rate contigs are not map coldspots: fall back directly to symmetric stride.
            sel = symmetric_stride(interior, _symmetric_target(len(interior), budget, allow_zero=(e > 0)))
            out = np.concatenate((left_ep, sel, right_ep))
            return out if len(out) > 0 else _nonempty_fallback(cand, limit)
        # Relative positions from pos_int[0] avoid large-coordinate cancellation under mirroring/translation.
        m_int = _mutable_c_float64((pos_int - pos_int[0]).astype(np.float64) * rate)
    else:
        span = float(genetic_map.interval_morgans(float(pos_int[0]), float(pos_int[-1])))
        knots = genetic_map.positions_bp
        if np.issubdtype(pos_int.dtype, np.integer):
            lo_k = 0 if pos_int[0] >= knots[0] else int(np.searchsorted(pos_int, math.ceil(knots[0]), side="left"))
            hi_k = (
                len(pos_int)
                if pos_int[-1] <= knots[-1]
                else int(np.searchsorted(pos_int, math.floor(knots[-1]), side="right"))
            )
        else:
            lo_k = 0 if pos_int[0] >= knots[0] else int(np.searchsorted(pos_int, knots[0], side="left"))
            hi_k = len(pos_int) if pos_int[-1] <= knots[-1] else int(np.searchsorted(pos_int, knots[-1], side="right"))

        # Check span <= 0.0 BEFORE coldspot capping so odd flat interiors are not coerced to even cap first.
        if span <= 0.0:
            if lo_k == 0 and hi_k == len(interior):
                raw_target = min(budget, cap) if cap > 0 else 0
                if raw_target == 0:
                    return np.concatenate((left_ep, right_ep)) if e > 0 else _nonempty_fallback(cand, limit)
                sel = symmetric_stride(interior, _symmetric_target(len(interior), raw_target, allow_zero=(e > 0)))
            elif hi_k - lo_k == 0:
                sel = symmetric_stride(interior, _symmetric_target(len(interior), budget, allow_zero=(e > 0)))
            else:
                if hi_k - lo_k >= 2 and (hi_k - lo_k) > cap:
                    d_left_i = lo_k
                    d_right_i = len(interior) - hi_k
                    if d_left_i == d_right_i:
                        t_mid = _symmetric_target(hi_k - lo_k, cap, allow_zero=True)
                        mid_sel = symmetric_stride(interior[lo_k:hi_k], t_mid) if t_mid > 0 else interior[:0]
                    else:
                        rb = d_left_i > d_right_i
                        mid_sel = symmetric_stride(interior[lo_k:hi_k], cap, right_bias=rb) if cap > 0 else interior[:0]
                    interior = np.concatenate((interior[:lo_k], mid_sel, interior[hi_k:]))
                if len(interior) > budget:
                    sel = symmetric_stride(interior, _symmetric_target(len(interior), budget, allow_zero=(e > 0)))
                else:
                    sel = interior
            out = np.concatenate((left_ep, sel, right_ep))
            return out if len(out) > 0 else _nonempty_fallback(cand, limit)

        m_int = _mutable_c_float64(genetic_map.cumulative_morgans(pos_int))
        # Restrict coldspot plateau capping strictly to sites within [knots[0], knots[-1]].
        if hi_k - lo_k >= 2 and (cap <= 0 or (hi_k - lo_k) > cap):
            c_first = float(m_int[0])
            c_last = float(m_int[-1])
            m_mid = m_int if (lo_k == 0 and hi_k == len(m_int)) else _mutable_c_float64(m_int[lo_k:hi_k])
            capped, keep_local = _cap_plateaus_kernel(m_mid, cap, c_first, c_last)
            if capped:
                if lo_k == 0 and hi_k == len(interior):
                    interior = interior[keep_local]
                    m_int = _mutable_c_float64(m_int[keep_local])
                    pos_int = pos_int[keep_local]
                else:
                    keep_all = np.concatenate(
                        (
                            np.arange(0, lo_k, dtype=np.int64),
                            keep_local + lo_k,
                            np.arange(hi_k, len(interior), dtype=np.int64),
                        )
                    )
                    interior = interior[keep_all]
                    m_int = _mutable_c_float64(m_int[keep_all])
                    pos_int = pos_int[keep_all]
                if len(interior) == 0:
                    return np.concatenate((left_ep, right_ep)) if e > 0 else _nonempty_fallback(cand, limit)
                if len(interior) <= budget:
                    return np.concatenate((left_ep, interior, right_ep))
                span = float(genetic_map.interval_morgans(float(pos_int[0]), float(pos_int[-1])))
                if span <= 0.0:
                    sel = symmetric_stride(interior, _symmetric_target(len(interior), budget, allow_zero=(e > 0)))
                    out = np.concatenate((left_ep, sel, right_ep))
                    return out if len(out) > 0 else _nonempty_fallback(cand, limit)

    # Odd stratum count G <= budget guarantees strict midpoint symmetry around the chromosome centre.
    g_count = min(budget, max(1, _ceil_snap(span / float(target_spacing_morgans))))
    if g_count % 2 == 0 and g_count > 1:
        g_count = g_count - 1 if g_count == budget else g_count + 1
    mid_stratum = g_count // 2

    uniq, first_idx, counts = _group_morgan_strata(m_int, span, g_count)
    n_occ = len(uniq)

    # Water-filling allocation across occupied strata up to ``budget``.
    lo, hi = 1, int(counts.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if int(np.minimum(counts, mid).sum()) <= budget:
            lo = mid
        else:
            hi = mid - 1
    alloc = np.minimum(counts, lo).astype(np.int64)
    rem = int(budget - alloc.sum())
    if rem > 0:
        spare = np.flatnonzero(counts > alloc)
        if len(spare) > 0:
            take_n = min(rem, len(spare))
            # Avoid an odd pick from an even-sized spare list so remainder distribution stays mirror-exact.
            if take_n % 2 == 1 and len(spare) % 2 == 0:
                take_n -= 1
            if take_n > 0:
                alloc[symmetric_stride(spare, take_n)] += 1

    # Exact centre-stratum parity safeguard: an even-sized centre stratum maps to itself under reversal,
    # so an odd proper subset of it cannot be a palindrome. Adjust by 1 symmetrically on both orientations.
    mid_pos = int(np.searchsorted(uniq, mid_stratum))
    if mid_pos < n_occ and int(uniq[mid_pos]) == mid_stratum:
        c_mid = int(counts[mid_pos])
        k_mid = int(alloc[mid_pos])
        if 0 < k_mid < c_mid and c_mid % 2 == 0 and k_mid % 2 == 1:
            total_alloc = int(alloc.sum())
            if k_mid == 1 and total_alloc < budget:
                alloc[mid_pos] = 2
            elif k_mid >= 2 or e > 0 or n_occ > 1:
                alloc[mid_pos] = k_mid - 1

    total_sel = int(alloc.sum())
    out = np.empty(2 * e + total_sel, dtype=np.int64)
    if e > 0:
        out[:e] = left_ep
    cursor = e
    for idx in range(n_occ):
        k = int(alloc[idx])
        if k <= 0:
            continue
        s = int(first_idx[idx])
        c = int(counts[idx])
        if k >= c:
            out[cursor : cursor + c] = interior[s : s + c]
            cursor += c
        elif k == 1:
            pick = s + (c // 2 if int(uniq[idx]) > mid_stratum else (c - 1) // 2)
            out[cursor] = interior[pick]
            cursor += 1
        else:
            rb = int(uniq[idx]) > mid_stratum
            out[cursor : cursor + k] = symmetric_stride(interior[s : s + c], k, right_bias=rb)
            cursor += k
    if e > 0:
        out[cursor:] = right_ep
    return out if len(out) > 0 else _nonempty_fallback(cand, limit)


def proxy_indices(
    inference: np.ndarray,
    kept: np.ndarray,
    max_sites: int,
    positions: np.ndarray | None = None,
    genetic_map: ChromosomeGeneticMap | None = None,
    *,
    endpoint_anchors: int = DEFAULT_ENDPOINT_ANCHORS,
    coldspot_cap: int = DEFAULT_COLDSPOT_CAP,
    target_spacing_morgans: float = DEFAULT_TARGET_SPACING_MORGANS,
) -> np.ndarray:
    """Linking-proxy site indices of a block from its pre-fill calls int8[K, L] and kept mask."""
    return proxy_from_usable(
        np.any(inference >= 0, axis=0) & kept,
        max_sites,
        positions=positions,
        genetic_map=genetic_map,
        endpoint_anchors=endpoint_anchors,
        coldspot_cap=coldspot_cap,
        target_spacing_morgans=target_spacing_morgans,
    )


__all__ = [
    "DEFAULT_COLDSPOT_CAP",
    "DEFAULT_ENDPOINT_ANCHORS",
    "DEFAULT_TARGET_SPACING_MORGANS",
    "proxy_from_usable",
    "proxy_indices",
    "symmetric_stride",
]
