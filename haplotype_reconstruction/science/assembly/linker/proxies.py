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

from ...shared.symmetry import ceil_snap as _ceil_snap  # noqa: F401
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


@kernel(overloads="f64[1], i64, i64, i64, i64, f64", cache=True, nogil=True)
def _smooth_proxy_select_kernel(dm, target, lo_k, hi_k, cap, target_spacing):
    """O(L) chromosome-mirror-exact continuous density water-filling selector over interior sites (D05-08).

    Each interior site i receives weight w[i] = local_dm[i] + floor[i], where local_dm[i] is the symmetric local
    Morgan spacing and floor[i] smoothly scales coldspot sites inside [lo_k, hi_k) by (cap / target) * arm_dm
    while unmapped fallback tails outside [lo_k, hi_k) keep arm_dm. Capacity-constrained water-filling solves
    sum_i min(1, lam * w[i]) = target in O(L) time, guaranteeing:
      - Zero 2000->2001 collapse (at n_int = target + 1 only 1 site is dropped).
      - Zero Delta-M = 0 -> 1e-12 slope cliff (coldspot weight varies continuously with local_dm).
      - Coldspots in mixed arm+coldspot components stay bounded <= cap while arms receive the remaining budget.
      - Bit-exact chromosome-mirror symmetry via paired symmetric reductions and two-ended cumulative selection.
    """
    n = len(dm) + 1
    out = np.empty(target, dtype=np.int64)
    # Symmetric sum of dm for bit-exact span under chromosome reversal.
    m = n - 1
    span = 0.0
    for k in range(m // 2):
        a = dm[k]
        b = dm[m - 1 - k]
        if a < 0.0:
            a = 0.0
        if b < 0.0:
            b = 0.0
        span += a + b
    if m % 2 == 1:
        c = dm[m // 2]
        if c > 0.0:
            span += c

    ref_span = span if span > target_spacing else target_spacing
    arm_dm = ref_span / float(n)
    cold_frac = (float(cap) / float(target)) if cap > 0 else 1e-12
    cold_floor = cold_frac * arm_dm
    tail_floor = arm_dm

    w = np.empty(n, dtype=np.float64)
    for i in range(n):
        if i == 0:
            local_m = dm[0] if dm[0] > 0.0 else 0.0
        elif i == n - 1:
            local_m = dm[n - 2] if dm[n - 2] > 0.0 else 0.0
        else:
            dl = dm[i - 1] if dm[i - 1] > 0.0 else 0.0
            dr = dm[i] if dm[i] > 0.0 else 0.0
            local_m = 0.5 * (dl + dr)
        floor_i = cold_floor if (lo_k <= i < hi_k) else tail_floor
        w[i] = local_m + floor_i

    # Symmetric initial sum of weights.
    w_sum = 0.0
    for i in range(n // 2):
        w_sum += w[i] + w[n - 1 - i]
    if n % 2 == 1:
        w_sum += w[n // 2]

    t_float = float(target)
    lam = t_float / w_sum if w_sum > 0.0 else 1.0
    # Monotone piecewise-linear Newton water-filling: converges in ~1-6 passes.
    for _ in range(64):
        n_sat = 0
        unsat_w = 0.0
        for i in range(n // 2):
            j = n - 1 - i
            si = lam * w[i] >= 1.0
            sj = lam * w[j] >= 1.0
            if si:
                n_sat += 1
            if sj:
                n_sat += 1
            unsat_w += (0.0 if si else w[i]) + (0.0 if sj else w[j])
        if n % 2 == 1:
            mid = n // 2
            if lam * w[mid] >= 1.0:
                n_sat += 1
            else:
                unsat_w += w[mid]
        if n_sat >= target or not (unsat_w > 0.0):
            break
        new_lam = (t_float - float(n_sat)) / unsat_w
        if abs(new_lam - lam) <= 1e-13 * (new_lam if new_lam > 1.0 else 1.0):
            lam = new_lam
            break
        lam = new_lam

    # Ensure total mass >= target (preventing 1-ULP underflow collision in the two-ended walk).
    total_p = 0.0
    for i in range(n // 2):
        pi = lam * w[i]
        pj = lam * w[n - 1 - i]
        if pi > 1.0:
            pi = 1.0
        if pj > 1.0:
            pj = 1.0
        total_p += pi + pj
    if n % 2 == 1:
        pm = lam * w[n // 2]
        if pm > 1.0:
            pm = 1.0
        total_p += pm
    if total_p < t_float:
        lam *= 1.0 + 1e-12

    # Exact mirror-symmetric two-ended cumulative walk.
    half = target // 2
    cum_l = 0.0
    i = 0
    kl = 0
    while kl < half and i < n:
        pi = lam * w[i]
        if pi > 1.0:
            pi = 1.0
        cum_l += pi
        if cum_l >= float(kl) + 0.5:
            out[kl] = i
            kl += 1
        i += 1
    cum_r = 0.0
    j = n - 1
    kr = 0
    while kr < half and j >= 0:
        pj = lam * w[j]
        if pj > 1.0:
            pj = 1.0
        cum_r += pj
        if cum_r >= float(kr) + 0.5:
            out[target - 1 - kr] = j
            kr += 1
        j -= 1

    if target % 2 == 1:
        lo_mid = (out[half - 1] + 1) if half > 0 else 0
        hi_mid = (out[target - half] - 1) if half > 0 else (n - 1)
        if lo_mid >= hi_mid:
            out[half] = lo_mid if lo_mid < n else n - 1
        else:
            span_mid = hi_mid - lo_mid + 1
            lb = np.empty(span_mid, dtype=np.float64)
            acc = cum_l
            for idx in range(span_mid):
                lb[idx] = acc
                pi = lam * w[lo_mid + idx]
                if pi > 1.0:
                    pi = 1.0
                acc += pi
            ra = np.empty(span_mid, dtype=np.float64)
            acc = cum_r
            for idx in range(span_mid - 1, -1, -1):
                ra[idx] = acc
                pj = lam * w[lo_mid + idx]
                if pj > 1.0:
                    pj = 1.0
                acc += pj
            best_pos = lo_mid
            best_diff = math.inf
            center_idx = (n - 1) * 0.5
            best_cdist = math.inf
            for idx in range(span_mid):
                diff = abs(lb[idx] - ra[idx])
                site_i = lo_mid + idx
                cdist = abs(float(site_i) - center_idx)
                if diff < best_diff - 1e-12 * t_float or (
                    abs(diff - best_diff) <= 1e-12 * t_float and cdist < best_cdist
                ):
                    best_diff = diff
                    best_cdist = cdist
                    best_pos = site_i
            out[half] = best_pos
    return out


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
    target = _symmetric_target(len(interior), budget, allow_zero=(e > 0))
    if target <= 0:
        return np.concatenate((left_ep, right_ep)) if e > 0 else _nonempty_fallback(cand, limit)

    if not genetic_map.has_map:
        rate = float(genetic_map.fallback_rate_per_bp)
        if rate <= 0.0:
            # Map-free zero-rate contigs are not map coldspots: fall back directly to symmetric stride.
            sel = symmetric_stride(interior, target)
            out = np.concatenate((left_ep, sel, right_ep))
            return out if len(out) > 0 else _nonempty_fallback(cand, limit)
        dm = _mutable_c_float64(np.diff(pos_int).astype(np.float64) * rate)
        lo_k = 0
        hi_k = 0
    else:
        dm = _mutable_c_float64(genetic_map.interval_morgans(pos_int[:-1], pos_int[1:]))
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

    local_sel = _smooth_proxy_select_kernel(dm, target, lo_k, hi_k, cap, float(target_spacing_morgans))
    sel = interior[local_sel]
    out = np.concatenate((left_ep, sel, right_ep))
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
