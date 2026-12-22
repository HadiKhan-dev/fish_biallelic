"""Hybrid window proposals for the binned max-plus surrogate H.

The box certificate precedes an exact frontier programme with at most 64 kept
paths. Overflow selects heuristic seeded search with shared max-plus messages;
the ordinary recurrence rescores its offer without an optimality certificate.
Seeded search does not count as a beam truncation. Exact site-level F and the
acceptance guards decide which proposals enter the panel. Canonical ties prefer
the incumbent, then content order. A complete joint solve stands. On exhaustion
after setup, each founder retries with its share of the budget and can use a
separate seeded reserve. Exhausting setup or the reserve stops the template.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, exp, floor, fsum, isfinite, isqrt, log

import numpy as np
from numba import prange
from numba.typed import List

from haplotype_reconstruction.core.errors import InputError, InvariantError, SettingsError
from haplotype_reconstruction.core.kernels import THREAD_WORK_FLOOR, kernel, ro_view

from . import seeded_search
from .seeded_search import _RUNS_MAX_BINS, _ro_f64_list
from .component_workspace import check_alphabet_bound
from .costs import seeded_search_bytes
from .emissions import pair_index
from .objective import row_max
from .overloads import overloads_for
from .parameters import (
    BOX_ARITHMETIC_MARGIN,
    CANONICAL_SKIP_ABSOLUTE_MARGIN,
    CANONICAL_SKIP_RELATIVE_MARGIN,
    CANONICAL_TOL,
    COARSE_WINDOW_MAX,
    COARSE_WINDOW_MIN,
    COARSE_WINDOW_MORGANS,
    DEFAULT_WINDOW_WORK_COEFFICIENT,
    DOMINANCE_ABSOLUTE_MARGIN,
    DOMINANCE_CACHE_BYTES,
    DOMINANCE_RELATIVE_MARGIN,
    DOMINANCE_TOLERANCE,
    FINE_WINDOW_MAX,
    FINE_WINDOW_MIN,
    FINE_WINDOW_MORGANS,
    HYBRID_FRONTIER,
    INTERVAL_SEED_STARTS,
    LOCAL_ITERATIONS,
    LONG_CORRECTION_MAX,
    LONG_CORRECTION_MIN,
    LONG_WINDOW_MAX,
    LONG_WINDOW_MIN,
    LONG_WINDOW_MORGANS,
    PROGRAMME_RELATIVE_MARGIN,
    SEED_DEBIT_CAP,
    SEED_STARTS,
)
from .work_limit import WindowWorkState

# Baseline memory of the child messages a programme stores per unit (scaled with K by _store_limit).
STORE_BYTES = 128 * 1024**2
# Maximum per-unit bin count that materialises O(N b^2) background segment tables (when 6 * b <= Q).
# Coarse L2+ units with larger b use exact O(b Q) linear DP scans with 0 segment-table bytes.
_SEG_TABLE_MAX_BINS = 16


def _store_limit(samples: int, founders: int) -> int:
    """Cached parent-background and child-message slot budget for one window_dp call.

    Scales the byte budget proportionally to K (in 8-founder bands, keeping K <= 8 at 128 MiB
    and K = 30 at 512 MiB) so large-K frontiers (HYBRID_FRONTIER = 64) stay cached instead of
    thrashing background recomputations.
    """
    states = founders * (founders + 1) // 2
    budget = STORE_BYTES * max(1, (founders + 7) // 8)
    return max(1, budget // max(1, 8 * samples * states))

OK, INFEASIBLE, BACKSTOP = 0, 1, 2
# Empty arrays disable _child's floor shortcut during canonical fixing (read only).
NO_FLOOR = np.empty(0)
NO_FLOOR2 = np.empty((0, 0))
# Focal statuses (the exact hybrid attempt stops on frontier overflow).
UNCHANGED, CHANGED, LOST = 0, 1, 3

# Artifact-only numerical work account; caller supplies an explicit budget, default off.
WORK_LIMIT = 4
# work[WINDOW_SHARED], work[WINDOW_SHARED + 1]: the units of solve_template's window-shared debits (phases 0 and 13,
# once per call whatever its focal count), which merge_focal_chunks counts once per template.
WINDOW_SHARED = 22
# Optional work[WINDOW_FIX_CAP] (present when len(work) > WINDOW_FIX_CAP): per-unit probe cap in
# _canonical_restricted (0 = exact unbounded; >0 used only on intermediate R-3b step >= 2 probes).
WINDOW_FIX_CAP = WINDOW_SHARED + 2
# Exact sub-quantum remainder tracking slots for shift > 0 (eliminates 2**shift ceiling inflation; D07-01).
# work[WINDOW_REM] holds remaining sub-quantum budget in [0, 2**shift);
# work[WINDOW_USED_REM] holds accumulated sub-quantum debits in [0, 2**shift).
# Keep sub-quantum work by phase as well as by template. In particular,
# repeated setup is charged once, even when both chunks end mid-quantum.
WINDOW_PHASE_REM = WINDOW_FIX_CAP + 1
WINDOW_REM = WINDOW_PHASE_REM + 16
WINDOW_USED_REM = WINDOW_REM + 1


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _work_exhausted(work):
    return len(work) > 2 and work[2] == WORK_LIMIT


def _check_work(work):
    """Propagate a numerical stop only after the compiled frame released its arrays.

    Raising inside Numba strands live frontier and message buffers. Native
    calls return immediately on a stopped account. No partial score escapes
    the Python wrapper to a caller expecting a complete answer.
    """
    if len(work) > 2 and work[2] == WORK_LIMIT:
        raise RuntimeError("window work limit")


@kernel(overloads=overloads_for(__name__, "_debit_core"), cache=True, nogil=True)
def _debit_core(work, phase, a, b, c, d, e, f):
    """Charge exact work units (or exact remainder-tracked scaled units when ``shift > 0``; D07-01).

    O(1) time and storage. When ``len(work) > WINDOW_USED_REM`` (all ``_new_work`` accounts),
    ``shift > 0`` accumulates exact sub-quantum remainders in ``work[WINDOW_REM]`` /
    ``work[WINDOW_USED_REM]`` so there is zero ``2**shift`` ceiling quantization cliff across
    ``budget = 2**61``. Legacy 24-slot arrays retain the ceiling fallback.
    """
    if len(work) == 0 or _work_exhausted(work):
        return
    shift = work[20]
    if shift == 0:
        # Use exact integer debits for ordinary-sized accounts.
        amount = 1
        for factor in (a, b, c, d, e, f):
            if factor == 0:
                return
            if amount > work[0] // factor:
                work[2], work[3] = WORK_LIMIT, phase
                return
            amount *= factor
        work[0] -= amount
        work[1] += amount
        work[4 + phase] += amount
        return
    # Exact partial product = quotient * quantum + remainder. Shape checks
    # bound individual factors; shift<=31 bounds the remainder product.
    exact_rem = len(work) > WINDOW_USED_REM
    mask = (1 << shift) - 1
    quotient, remainder = 0, 1
    for factor in (a, b, c, d, e, f):
        if factor == 0:
            return
        if quotient > work[0] // factor:
            work[2], work[3] = WORK_LIMIT, phase
            return
        quotient *= factor
        high = factor >> shift
        if high and remainder > (work[0] - quotient) // high:
            work[2], work[3] = WORK_LIMIT, phase
            return
        quotient += remainder * high
        product = remainder * (factor & mask)
        carry = product >> shift
        if carry > work[0] - quotient:
            work[2], work[3] = WORK_LIMIT, phase
            return
        quotient += carry
        remainder = product & mask
        if quotient == work[0]:
            rem_avail = work[WINDOW_REM] if exact_rem else 0
            if remainder > rem_avail:
                work[2], work[3] = WORK_LIMIT, phase
                return
    if exact_rem:
        borrow = 1 if remainder > work[WINDOW_REM] else 0
        if quotient > work[0] - borrow:
            work[2], work[3] = WORK_LIMIT, phase
            return
        work[0] -= quotient + borrow
        work[WINDOW_REM] = (work[WINDOW_REM] + (borrow << shift)) - remainder
        used_rem = work[WINDOW_USED_REM] + remainder
        used_carry = used_rem >> shift
        work[WINDOW_USED_REM] = used_rem & mask
        amount = quotient + used_carry
        phase_rem = work[WINDOW_PHASE_REM + phase] + remainder
        work[WINDOW_PHASE_REM + phase] = phase_rem & mask
        work[4 + phase] += quotient + (phase_rem >> shift)
    else:
        amount = quotient + int(remainder != 0)
        work[0] -= amount
        work[4 + phase] += amount
    work[1] += amount


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _debit(work, phase, a, b=1, c=1, d=1, e=1, f=1):
    """Inline dispatch stub casting integer literals/defaults to int64 so _debit_core needs one overload."""
    if len(work) == 0:
        return
    _debit_core(
        work,
        np.int64(phase),
        np.int64(a),
        np.int64(b),
        np.int64(c),
        np.int64(d),
        np.int64(e),
        np.int64(f),
    )


@kernel(overloads=overloads_for(__name__, "_charge_window"), cache=True, nogil=True)
def _charge_window(work, phase, emissions, cols, domain):
    """Conservative normalized loop domains; factor128 is not a literal FLOP count.

    O(W) dimension scan; debits normalized loop domains.
    """
    if len(work) == 0:
        return
    n, w, k = emissions[0].shape[0], len(emissions), cols.shape[1]
    q, b, r = k * (k + 1) // 2, 0, 0
    for u in range(w):
        b = max(b, emissions[u].shape[2])
        r = max(r, domain[u] if phase == 0 else domain[u + 1] - domain[u])
    use_seg = 1 < b <= _SEG_TABLE_MAX_BINS and 6 * b <= q
    b_quad = b * b if (b <= 1 or use_seg) else b * q
    if phase == 0:
        st_cost = q * (b + 1) ** 2 if use_seg else q * (b + 1)
        _debit(work, phase, 128, n, w, st_cost + k + r + 1)
        _debit(work, phase, 128, w * (k + r + 1) + q + 1)
    elif phase == 1:
        _debit(work, phase, 128, n, w, q * (b + 1) + r * (b * k + b_quad + 1) + q + b_quad + k + r + 1)
    elif phase == 12:
        # Post-R-4 _canonical_restricted runs 1 _parent, 1 final _extend, at most 2 mid==lo _extend
        # calls (when max_probes >= 2 probes held first), and at most r + 1 _child calls per unit (ACT-07).
        _debit(work, phase, 128, n, w, 4 * q * (b + 1) + (r + 1) * (b * k + b_quad + 1))
        _debit(work, phase, 128, w, w, r + 1, r + 1)
    elif phase == 13:
        _debit(work, phase, 128, n, w * (q * (b + 1) + 1) + q + 1)
    elif phase == 14:
        _debit(work, phase, 128, 4 * n * q + w + 1)


@kernel(overloads=(), inline="always", nogil=True)
def _comb_max(a, b, add):
    """max_z (a[z] + b[z] if add else a[z] - b[z]) (non-empty, no NaN) via four interleaved running maxima."""
    n = len(a)
    m0 = a[0] + b[0] if add else a[0] - b[0]
    m1 = m2 = m3 = m0
    z = 1
    while z + 4 <= n:
        v0 = a[z] + b[z] if add else a[z] - b[z]
        if v0 > m0:
            m0 = v0
        v1 = a[z + 1] + b[z + 1] if add else a[z + 1] - b[z + 1]
        if v1 > m1:
            m1 = v1
        v2 = a[z + 2] + b[z + 2] if add else a[z + 2] - b[z + 2]
        if v2 > m2:
            m2 = v2
        v3 = a[z + 3] + b[z + 3] if add else a[z + 3] - b[z + 3]
        if v3 > m3:
            m3 = v3
        z += 4
    while z < n:
        v = a[z] + b[z] if add else a[z] - b[z]
        if v > m0:
            m0 = v
        z += 1
    if m1 > m0:
        m0 = m1
    if m2 > m0:
        m0 = m2
    if m3 > m0:
        m0 = m3
    return m0


@kernel(overloads=overloads_for(__name__, "_sum_max"), inline="always", nogil=True)
def _sum_max(a, b):
    """max_z (a[z] + b[z]) (non-empty, no NaN) with four interleaved running maxima. O(Q) time."""
    return _comb_max(a, b, True)


@kernel(overloads=overloads_for(__name__, "_diff_max"), inline="always", nogil=True)
def _diff_max(a, b):
    """max_z (a[z] - b[z]) (non-empty, no NaN) with four interleaved running maxima. O(Q) time."""
    return _comb_max(a, b, False)


@kernel(overloads=overloads_for(__name__, "_extend"), cache=True, nogil=True)
def _extend(parent_n, parent_c, emis, col, focal, row, first, second, penalty, out_n, out_c):
    """Closed normalised message of a partial path extended by `row` on one unit.

    O(N b Q) time for N samples, b unit bins and Q pair states.
    """
    samples, states = parent_n.shape
    bins = emis.shape[2]
    pidx = np.empty(states, np.int64)
    for z in range(states):
        a = first[z]
        b = second[z]
        ra = row if a == focal else col[a]
        rb = row if b == focal else col[b]
        pidx[z] = pair_index(ra, rb)
    total = 0.0
    for s in range(samples):
        for z in range(states):
            out_n[s, z] = parent_n[s, z]
        for bn in range(bins):
            sw = row_max(out_n[s]) - penalty
            for z in range(states):
                v = out_n[s, z]
                if sw > v:
                    v = sw
                out_n[s, z] = v + emis[s, pidx[z], bn]
        m = row_max(out_n[s])
        lo = m - penalty
        for z in range(states):
            v = out_n[s, z]
            if lo > v:
                v = lo
            out_n[s, z] = v - m
        out_c[s] = parent_c[s] + m
        total += out_c[s]
    return total


@kernel(overloads=overloads_for(__name__, "_join"), cache=True, nogil=True)
def _join(msg_n, msg_c, tail):
    """sum_s [C_s + max_z (N_s(z) + tail_s(z))].

    O(N Q) time.
    """
    samples = msg_n.shape[0]
    total = 0.0
    for s in range(samples):
        total += msg_c[s] + _sum_max(msg_n[s], tail[s])
    return total


@kernel(overloads=overloads_for(__name__, "_dominance"), cache=True, nogil=True)
def _dominance(n_i, t_i, n_j, t_j, tol):
    """True iff no completion makes i better than j by more than tol. O(N Q) time."""
    return _dominance_value(n_i, t_i, n_j, t_j, tol)[0]


@kernel(overloads=overloads_for(__name__, "_stable_order"), cache=True, nogil=True)
def _stable_order(keys_float, keys_inc, par, cho):
    """Order by (-T, incumbent row first, parent, row), stable and deterministic.

    O(C log C) time for C children.
    """
    order = np.argsort(cho, kind="mergesort")
    order = order[np.argsort(par[order], kind="mergesort")]
    order = order[np.argsort(-keys_inc[order], kind="mergesort")]
    order = order[np.argsort(-keys_float[order], kind="mergesort")]
    return order


# --------------------------------------------------------------------------------------
# Shared-background kernels (O(K^2) per unit and sample for one focal founder).
#
# Only the K states containing the focal founder f depend on f's row. Every other
# ("background") state z has emissions fixed by the other founders' rows, so within a
# unit of t bins its value, from a parent message N, is exactly
#     x[z] = max(P[z], max_{l >= 1} (s_l + E_{l..t-1}[z])),
#     P[z] = max(N[z], m_0 - pen) + E_{0..t-1}[z],  s_l = m_l - pen,
# where m_l is the maximum over all states before bin l (the switch floor) and E are
# sums of z's bin emissions (one bin: x[z] = max(N[z], -pen) + e[z], shared by all
# children). A child therefore carries its K focal values and t scalars; the background
# enters through per-unit segment maxima max_z E_{a..c}[z] and per-parent maxima. For
# one-bin units every child quantity used for ordering (totals) and every frontier
# message (materialised by _extend) equals the all-state reference recursion's (tests); for
# multi-bin units the decomposition is exact in real arithmetic. Bounds only prune (a margin
# covers rounding); dominance decisions are taken from the shared-part formulas only when
# they clear the tolerance by a float margin, otherwise both messages are materialised
# and _dominance (the all-state test) decides.
# --------------------------------------------------------------------------------------
@kernel(overloads=overloads_for(__name__, "_focal_layout"), cache=True, nogil=True)
def _focal_layout(focal, first, second):
    """fz[c] = state {f, c}; bg = the states without f (in state order).

    O(Q) time.
    """
    states = len(first)
    founders = second[states - 1] + 1
    fz = np.empty(founders, np.int64)
    bg = np.empty(states - founders, np.int64)
    count = 0
    for z in range(states):
        a = first[z]
        b = second[z]
        if a == focal:
            fz[b] = z
        elif b == focal:
            fz[a] = z
        else:
            bg[count] = z
            count += 1
    return fz, bg


@kernel(overloads=overloads_for(__name__, "_state_tables"), cache=True, nogil=True, error_model="numpy")
def _state_tables_ro(emis, col, first, second):
    """Focal-independent sums of one unit for every state z (rows fixed by col), shared by every focal problem of a
    window: P[s, z, k] = sum_{m <= k} e_m(z), T[s, z, k] = sum_{m >= k} e_m(z) (T[.., t] = 0).

    When ``1 < bins <= _SEG_TABLE_MAX_BINS`` and ``6 * bins <= states``, also computes per-(s, a, c) segment maxima
    ``(best, bx, by, mx, my)`` on the fly in O(1) scratch (zero ``runs`` allocation). Otherwise returns 0-sized
    sentinels so downstream kernels run exact O(bins * Q) linear DP scans in O(N Q bins) total RAM and time.
    """
    samples = emis.shape[0]
    bins = emis.shape[2]
    states = len(first)
    P = np.empty((samples, states, bins))
    T = np.zeros((samples, states, bins + 1))
    pidx = np.empty(states, np.int64)
    for z in range(states):
        pidx[z] = pair_index(col[first[z]], col[second[z]])
    use_seg = 1 < bins <= _SEG_TABLE_MAX_BINS and 6 * bins <= states
    if not use_seg:
        for s in range(samples):
            for z in range(states):
                pz = pidx[z]
                acc = 0.0
                for k in range(bins):
                    acc += emis[s, pz, k]
                    P[s, z, k] = acc
                acc = 0.0
                for k in range(bins - 1, -1, -1):
                    acc += emis[s, pz, k]
                    T[s, z, k] = acc
        empty_f = np.empty((0, 0, 0), np.float64)
        empty_i = np.empty((0, 0, 0), np.int64)
        return P, T, empty_f, empty_i, empty_i, empty_f, empty_f
    best = np.full((samples, bins, bins), -np.inf)
    bx = np.zeros((samples, bins, bins), np.int64)
    by = np.zeros((samples, bins, bins), np.int64)
    mx = np.full((samples, bins, bins), -np.inf)
    my = np.full((samples, bins, bins), -np.inf)
    for s in range(samples):
        for z in range(states):
            pz = pidx[z]
            acc = 0.0
            for k in range(bins):
                acc += emis[s, pz, k]
                P[s, z, k] = acc
            acc = 0.0
            for k in range(bins - 1, -1, -1):
                acc += emis[s, pz, k]
                T[s, z, k] = acc
            fz0 = first[z]
            fz1 = second[z]
            for a in range(bins):
                run = 0.0
                for c in range(a, bins):
                    run += emis[s, pz, c]
                    if run > best[s, a, c]:
                        best[s, a, c] = run
                        bx[s, a, c] = fz0
                        by[s, a, c] = fz1
        for z in range(states):
            pz = pidx[z]
            fz0 = first[z]
            fz1 = second[z]
            for a in range(bins):
                run = 0.0
                for c in range(a, bins):
                    run += emis[s, pz, c]
                    x = bx[s, a, c]
                    y = by[s, a, c]
                    if fz0 != x and fz1 != x and run > mx[s, a, c]:
                        mx[s, a, c] = run
                    if fz0 != y and fz1 != y and run > my[s, a, c]:
                        my[s, a, c] = run
    return P, T, best, bx, by, mx, my


def _state_tables(emis, col, first, second):
    """Python entry normalizing ``emis`` to a read-only view for ``_state_tables_ro``."""
    return _state_tables_ro(ro_view(emis), col, first, second)


_state_tables.kernel_declaration = _state_tables_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "_unit_tables"), cache=True, nogil=True)
def _unit_tables(P, T, best, bx, by, mx, my, focal, bg):
    """Background sums of one unit for focal founder f (from _state_tables): prefix[s, b, k] = sum_{m <= k} e_m,
    suffix[s, b, k] = sum_{m >= k} e_m (suffix[.., t] = 0) of background state bg[b], and seg[s, a, c] = max_b
    sum_{m=a}^{c} e_m over the background (empty sentinel when ``best`` is empty for linear-DP units).
    """
    samples = P.shape[0]
    bins = P.shape[2]
    nb = len(bg)
    prefix = np.empty((samples, nb, bins))
    suffix = np.empty((samples, nb, bins + 1))
    has_seg = best.shape[0] > 0
    seg = np.full((samples, bins, bins), -np.inf) if has_seg else np.empty((0, 0, 0), np.float64)
    for s in range(samples):
        for b in range(nb):
            z = bg[b]
            for k in range(bins):
                prefix[s, b, k] = P[s, z, k]
            for k in range(bins + 1):
                suffix[s, b, k] = T[s, z, k]
        if has_seg:
            for a in range(bins):
                for c in range(a, bins):
                    if focal == bx[s, a, c]:
                        seg[s, a, c] = mx[s, a, c]
                    elif focal == by[s, a, c]:
                        seg[s, a, c] = my[s, a, c]
                    else:
                        seg[s, a, c] = best[s, a, c]
    return prefix, suffix, seg


@kernel(overloads=overloads_for(__name__, "window_box"), cache=True, nogil=True, error_model="numpy")
def _window_box_ro(emissions, cols, cands, offsets, focal, first, second, penalty, end, fz, bg, prefixes, suffixes, segs):
    """U[u] >= the value of units u.. plus the end flank from any state, per sample.

    Each sample may choose f's row of every later unit freely (a relaxation); the backward bin recursion is
    emission-then-switch, matching the forward one. Shared background: per row only the K focal states and t
    switch maxima m_k are carried when ``seg`` is populated; when ``seg`` is empty (linear-DP units) and
    ``bins <= _SEG_TABLE_MAX_BINS``, builds a single-sample O(b^2) L1 scratch ``seg_s`` (<= 2 KB, O(1) in N)
    once per sample to avoid O(R b Q) scattered reads (F035); larger units pack contiguous ``bg_em[b, nb]``.
    """
    units = len(emissions)
    samples, states = end.shape
    founders = len(fz)
    nb = len(bg)
    upper = np.empty((units + 1, samples, states))
    upper[units] = end
    yf = np.empty(founders)
    yb = np.empty(nb)
    bg_pidx = np.empty(nb, np.int64)
    seg_s = np.empty((_SEG_TABLE_MAX_BINS, _SEG_TABLE_MAX_BINS))
    for u in range(units - 1, -1, -1):
        emis = emissions[u]
        bins = emis.shape[2]
        col = cols[u]
        prefix, suffix, seg = prefixes[u], suffixes[u], segs[u]
        linear_bg = bins > 1 and seg.shape[0] == 0
        use_local_seg = linear_bg and bins <= _SEG_TABLE_MAX_BINS and nb > 0
        if linear_bg:
            for b in range(nb):
                z = bg[b]
                bg_pidx[b] = pair_index(col[first[z]], col[second[z]])
        best_m = np.empty(bins)
        mrow = np.empty(bins)
        ue = np.empty(bins)
        begin = offsets[u]
        rows = offsets[u + 1] - begin
        if use_local_seg and rows <= 2:
            use_local_seg = False
        bg_em = np.empty((bins, nb)) if (linear_bg and not use_local_seg) else np.empty((0, 0))
        ra, rb = _unit_rows(cands, begin, rows, col, focal, first, second, fz)
        pidx = np.empty((rows, founders), np.int64)
        for g in range(rows):
            for c in range(founders):
                pidx[g, c] = pair_index(ra[g, c], rb[g, c])
        start = np.empty(founders)
        top = np.empty(founders)
        for s in range(samples):
            if not linear_bg or use_local_seg:
                # ue[k] = max over background of the no-floor chain U + e_k + ... + e_{t-1}.
                for k in range(bins):
                    ue[k] = -np.inf
                for b in range(nb):
                    ub = upper[u + 1, s, bg[b]]
                    for k in range(bins):
                        v = ub + suffix[s, b, k]
                        if v > ue[k]:
                            ue[k] = v
                if use_local_seg:
                    for a_i in range(bins):
                        for c_i in range(a_i, bins):
                            seg_s[a_i, c_i] = -np.inf
                    for b in range(nb):
                        pz = bg_pidx[b]
                        for a_i in range(bins):
                            run = 0.0
                            for c_i in range(a_i, bins):
                                run += emis[s, pz, c_i]
                                if run > seg_s[a_i, c_i]:
                                    seg_s[a_i, c_i] = run
            else:
                for b in range(nb):
                    pz = bg_pidx[b]
                    for k in range(bins):
                        bg_em[k, b] = emis[s, pz, k]
            for c in range(founders):
                start[c] = upper[u + 1, s, fz[c]]
                top[c] = -np.inf
            for k in range(bins):
                best_m[k] = -np.inf
            for g in range(rows):
                gp = pidx[g]
                if bins == 1:
                    # The general step below for one bin, its passes merged (same operations and
                    # comparison order per value).
                    m = ue[0]
                    for c in range(founders):
                        y = start[c] + emis[s, gp[c], 0]
                        yf[c] = y
                        if y > m:
                            m = y
                    sw = m - penalty
                    for c in range(founders):
                        y = yf[c]
                        if sw > y:
                            y = sw
                        if y > top[c]:
                            top[c] = y
                    if m > best_m[0]:
                        best_m[0] = m
                    continue
                for c in range(founders):
                    yf[c] = start[c]
                if use_local_seg:
                    for k in range(bins - 1, -1, -1):
                        m = ue[k]
                        for l in range(k + 1, bins):
                            v = mrow[l] - penalty + seg_s[k, l - 1]
                            if v > m:
                                m = v
                        for c in range(founders):
                            yf[c] += emis[s, gp[c], k]
                            if yf[c] > m:
                                m = yf[c]
                        mrow[k] = m
                        sw = m - penalty
                        for c in range(founders):
                            if sw > yf[c]:
                                yf[c] = sw
                elif linear_bg:
                    for b in range(nb):
                        yb[b] = upper[u + 1, s, bg[b]]
                    for k in range(bins - 1, -1, -1):
                        m = -np.inf
                        for b in range(nb):
                            v = yb[b] + bg_em[k, b]
                            yb[b] = v
                            if v > m:
                                m = v
                        for c in range(founders):
                            v = yf[c] + emis[s, gp[c], k]
                            yf[c] = v
                            if v > m:
                                m = v
                        mrow[k] = m
                        sw = m - penalty
                        for b in range(nb):
                            if sw > yb[b]:
                                yb[b] = sw
                        for c in range(founders):
                            if sw > yf[c]:
                                yf[c] = sw
                else:
                    for k in range(bins - 1, -1, -1):
                        m = ue[k]
                        for l in range(k + 1, bins):
                            v = mrow[l] - penalty + seg[s, k, l - 1]
                            if v > m:
                                m = v
                        for c in range(founders):
                            yf[c] += emis[s, gp[c], k]
                            if yf[c] > m:
                                m = yf[c]
                        mrow[k] = m
                        sw = m - penalty
                        for c in range(founders):
                            if sw > yf[c]:
                                yf[c] = sw
                for c in range(founders):
                    if yf[c] > top[c]:
                        top[c] = yf[c]
                for k in range(bins):
                    if mrow[k] > best_m[k]:
                        best_m[k] = mrow[k]
            for c in range(founders):
                upper[u, s, fz[c]] = top[c]
            for b in range(nb):
                z = bg[b]
                v = upper[u + 1, s, z] + suffix[s, b, 0]
                for k in range(bins):
                    w = best_m[k] - penalty + (prefix[s, b, k - 1] if k > 0 else 0.0)
                    if w > v:
                        v = w
                upper[u, s, z] = v
    return upper


def window_box(emissions, cols, cands, offsets, focal, first, second, penalty, end, fz, bg, prefixes, suffixes, segs):
    """U[u] >= the value of units u.. plus the end flank from any state, per sample (normalises ``emissions`` to ``:ro``)."""
    return _window_box_ro(
        _ro_f64_list(emissions), cols, cands, offsets, focal, first, second, penalty, end, fz, bg, prefixes, suffixes, segs
    )


window_box.kernel_declaration = _window_box_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "_parent"), cache=True, nogil=True)
def _parent(parent_n, bg, fz, prefix, unext, penalty, pmax, pb, tp, hi, lo, arg, a0, background):
    """Row-independent tables of one parent on one unit, per sample: the parent's maximum pmax, pb[s, k] = max_b
    P_k[b] (the background chain after bin k without later floors), tp[s] = max_b (P_{t-1}[b] + U[b]), the
    extremes and the argmax of P_{t-1} over the background (the dominance shortcuts), the focal states after the
    unit's first switch a0[s, c] = max(N[fz[c]], pmax - pen) (every child's first step) and, when `background`
    has rows, the background states P_{t-1}[z] of every child (its shared form: max(N[z], pmax - pen) +
    E_{0..t-1}[z]). One pass over the background serves all of them; computed once per parent, not per child.

    O(N (Q b+K+b^2)) time.
    """
    samples = parent_n.shape[0]
    bins = prefix.shape[2]
    nb = len(bg)
    founders = len(fz)
    store = background.shape[0] > 0
    if bins == 1 and nb > 0:
        for s in range(samples):
            m = row_max(parent_n[s])
            pmax[s] = m
            sw = m - penalty
            h0 = -np.inf
            l0 = np.inf
            t0 = -np.inf
            i0 = 0
            for b in range(nb):
                z = bg[b]
                v = parent_n[s, z]
                if sw > v:
                    v = sw
                x = v + prefix[s, b, 0]
                if x > h0:
                    h0 = x
                    i0 = b
                if x < l0:
                    l0 = x
                w = x + unext[s, z]
                if w > t0:
                    t0 = w
                if store:
                    background[s, z] = x
            pb[s, 0] = h0
            hi[s] = h0
            arg[s] = i0
            lo[s] = l0
            tp[s] = t0
            for c in range(founders):
                v = parent_n[s, fz[c]]
                if sw > v:
                    v = sw
                a0[s, c] = v
        return
    for s in range(samples):
        m = row_max(parent_n[s])
        pmax[s] = m
        sw = m - penalty
        for k in range(bins):
            pb[s, k] = -np.inf
        tp[s] = -np.inf
        hi[s] = -np.inf
        lo[s] = np.inf
        arg[s] = 0
        for b in range(nb):
            v = parent_n[s, bg[b]]
            if sw > v:
                v = sw
            for k in range(bins):
                w = v + prefix[s, b, k]
                if w > pb[s, k]:
                    pb[s, k] = w
            last = v + prefix[s, b, bins - 1]
            if last > hi[s]:
                hi[s] = last
                arg[s] = b
            if last < lo[s]:
                lo[s] = last
            w = last + unext[s, bg[b]]
            if w > tp[s]:
                tp[s] = w
            if store:
                background[s, bg[b]] = last
        for c in range(founders):
            v = parent_n[s, fz[c]]
            if sw > v:
                v = sw
            a0[s, c] = v


@kernel(overloads=overloads_for(__name__, "_row_pairs"), cache=True, nogil=True)
def _row_pairs(row, col, focal, first, second, fz, out_a, out_b):
    """Emission row indices (out_a[c], out_b[c]) of the focal states {f, c} when f takes `row`.

    O(K) time.
    """
    for c in range(len(fz)):
        z = fz[c]
        out_a[c] = row if first[z] == focal else col[first[z]]
        out_b[c] = row if second[z] == focal else col[second[z]]


@kernel(overloads=overloads_for(__name__, "_unit_rows"), cache=True, nogil=True)
def _unit_rows(cands, begin, rows, col, focal, first, second, fz):
    """_row_pairs of a unit's candidate rows cands[begin:begin + rows]: (rows, K) int64 arrays.

    O(R K) time.
    """
    founders = len(fz)
    ra = np.empty((rows, founders), np.int64)
    rb = np.empty((rows, founders), np.int64)
    for g in range(rows):
        _row_pairs(cands[begin + g], col, focal, first, second, fz, ra[g], rb[g])
    return ra, rb


@kernel(overloads=overloads_for(__name__, "_focal_values"), cache=True, nogil=True)
def _focal_values(values, fz):
    """values[:, fz] as a contiguous (S, K) array.

    O(N K) time.
    """
    samples = values.shape[0]
    out = np.empty((samples, len(fz)))
    for s in range(samples):
        for c in range(len(fz)):
            out[s, c] = values[s, fz[c]]
    return out


@kernel(overloads=overloads_for(__name__, "_row_maxima"), cache=True, nogil=True)
def _row_maxima(emis, ra, rb):
    """emax[g, s, k] = max_c e_k(ra[g, c], rb[g, c]): the largest bin-k emission of any focal state of a child
    taking row g (with _parent_floor, the floor test of _child).

    O(N R b K) time.
    """
    rows, founders = ra.shape
    samples = emis.shape[0]
    bins = emis.shape[2]
    emax = np.empty((rows, samples, bins))
    pidx = np.empty(founders, np.int64)
    for g in range(rows):
        for c in range(founders):
            pidx[c] = pair_index(ra[g, c], rb[g, c])
        for s in range(samples):
            for k in range(bins):
                m = emis[s, pidx[0], k]
                for c in range(1, founders):
                    v = emis[s, pidx[c], k]
                    if v > m:
                        m = v
                emax[g, s, k] = m
    return emax


@kernel(overloads=overloads_for(__name__, "_parent_floor"), cache=True, nogil=True)
def _parent_floor(parent_c, pmax, pb, tp, a0, seg, te, ubmax, ufz, penalty, amax, fmb, fs, fm, flo, fd, fcs, fsb):
    """The outcome every child of the parent shares in sample s when its focal states never reach the background's
    maximum within the unit nor its closing floor (_child's floor test): the bin maxima fmb[s, k] and switch
    floors fs[s, k] are then the background's (pb and the earlier floors through seg), the unit-end maximum fm,
    every closed focal value fd = lo - m, and the sample's terms of the child's total (fcs) and bound (fsb) are
    fixed. Computed by _child's operations in its order; amax[s] = max_c a0[s, c] starts the test.

    O(N (K+b^2)) time.
    """
    samples, founders = a0.shape
    bins = pb.shape[1]
    for s in range(samples):
        a = a0[s, 0]
        for c in range(1, founders):
            if a0[s, c] > a:
                a = a0[s, c]
        amax[s] = a
        fs[s, 0] = pmax[s] - penalty
        fmb[s, 0] = pmax[s]
        for k in range(1, bins):
            m = pb[s, k - 1]
            for l in range(1, k):
                v = fs[s, l] + seg[s, l, k - 1]
                if v > m:
                    m = v
            fmb[s, k] = m
            fs[s, k] = m - penalty
        m = pb[s, bins - 1]
        for l in range(1, bins):
            v = fs[s, l] + seg[s, l, bins - 1]
            if v > m:
                m = v
        fm[s] = m
        lo = m - penalty
        flo[s] = lo
        cs = parent_c[s] + m
        best = tp[s] - m
        v = lo - m + ubmax[s]
        if v > best:
            best = v
        for l in range(1, bins):
            v = fs[s, l] - m + te[s, l]
            if v > best:
                best = v
        d = lo - m
        fd[s] = d
        for c in range(founders):
            w = d + ufz[s, c]
            if w > best:
                best = w
        fcs[s] = cs
        fsb[s] = cs + best


@kernel(overloads=(), cache=True, nogil=True)
def _parent_floor_linear(
    parent_n, parent_c, pmax, pb, tp, a0, bg, bg_pidx, emis, te, ubmax, ufz, penalty,
    amax, fmb, fs, fm, flo, fd, fcs, fsb,
):
    """Exact linear-in-bins equivalent of ``_parent_floor`` using O(N b Q) scan and O(Q) scratch (zero ``seg``)."""
    samples, founders = a0.shape
    bins = pb.shape[1]
    nb = len(bg)
    bg_v = np.empty(nb)
    for s in range(samples):
        a = a0[s, 0]
        for c in range(1, founders):
            if a0[s, c] > a:
                a = a0[s, c]
        amax[s] = a
        sw0 = pmax[s] - penalty
        fs[s, 0] = sw0
        fmb[s, 0] = pmax[s]
        if bins == 1:
            m = pb[s, 0]
        else:
            for b in range(nb):
                v = parent_n[s, bg[b]]
                if sw0 > v:
                    v = sw0
                bg_v[b] = v + emis[s, bg_pidx[b], 0]
            for k in range(1, bins):
                m = -np.inf
                for b in range(nb):
                    if bg_v[b] > m:
                        m = bg_v[b]
                fmb[s, k] = m
                sw = m - penalty
                fs[s, k] = sw
                for b in range(nb):
                    v = bg_v[b]
                    if sw > v:
                        v = sw
                    bg_v[b] = v + emis[s, bg_pidx[b], k]
            m = -np.inf
            for b in range(nb):
                if bg_v[b] > m:
                    m = bg_v[b]
        fm[s] = m
        lo = m - penalty
        flo[s] = lo
        cs = parent_c[s] + m
        best = tp[s] - m
        v = lo - m + ubmax[s]
        if v > best:
            best = v
        for l in range(1, bins):
            v = fs[s, l] - m + te[s, l]
            if v > best:
                best = v
        d = lo - m
        fd[s] = d
        for c in range(founders):
            w = d + ufz[s, c]
            if w > best:
                best = w
        fcs[s] = cs
        fsb[s] = cs + best


@kernel(overloads=(), cache=True, nogil=True, error_model="numpy")
def _child_range_linear(
    parent_n,
    parent_c,
    pmax,
    pb,
    tp,
    a0,
    bg,
    bg_pidx,
    te,
    ubmax,
    ufz,
    emis,
    ra,
    rb,
    penalty,
    out_m,
    out_f,
    out_s,
    amax,
    emax,
    fmb,
    fs,
    fm,
    flo,
    fd,
    fcs,
    fsb,
    s_lo,
    s_hi,
):
    """Exact linear-in-bins equivalent of ``_child_range`` stepping background states in O(N b Q) (zero ``seg``)."""
    founders = a0.shape[1]
    bins = emis.shape[2]
    nb = len(bg)
    pidx = np.empty(founders, np.int64)
    for c in range(founders):
        pidx[c] = pair_index(ra[c], rb[c])
    xf = np.empty(founders)
    bg_v = np.empty(nb)
    total = 0.0
    bound = 0.0
    floor = len(amax) > 0
    for s in range(s_lo, s_hi):
        sw0 = pmax[s] - penalty
        out_s[s, 0] = sw0
        if floor:
            x = amax[s] + emax[s, 0]
            below = True
            for k in range(1, bins):
                if x > fmb[s, k]:
                    below = False
                    break
                y = fs[s, k]
                if x > y:
                    y = x
                x = y + emax[s, k]
            if below and x <= flo[s]:
                d = fd[s]
                out_m[s] = fm[s]
                for k in range(1, bins):
                    out_s[s, k] = fs[s, k]
                for c in range(founders):
                    out_f[s, c] = d
                total += fcs[s]
                bound += fsb[s]
                continue
        if bins == 1:
            m = pb[s, 0]
            for c in range(founders):
                x = a0[s, c] + emis[s, pidx[c], 0]
                xf[c] = x
                if x > m:
                    m = x
        else:
            for b in range(nb):
                v = parent_n[s, bg[b]]
                if sw0 > v:
                    v = sw0
                bg_v[b] = v + emis[s, bg_pidx[b], 0]
            for c in range(founders):
                xf[c] = a0[s, c] + emis[s, pidx[c], 0]
            for k in range(1, bins):
                m = -np.inf
                for b in range(nb):
                    if bg_v[b] > m:
                        m = bg_v[b]
                for c in range(founders):
                    if xf[c] > m:
                        m = xf[c]
                sw = m - penalty
                out_s[s, k] = sw
                for b in range(nb):
                    v = bg_v[b]
                    if sw > v:
                        v = sw
                    bg_v[b] = v + emis[s, bg_pidx[b], k]
                for c in range(founders):
                    v = xf[c]
                    if sw > v:
                        v = sw
                    xf[c] = v + emis[s, pidx[c], k]
            m = -np.inf
            for b in range(nb):
                if bg_v[b] > m:
                    m = bg_v[b]
            for c in range(founders):
                if xf[c] > m:
                    m = xf[c]
        out_m[s] = m
        lo = m - penalty
        cs = parent_c[s] + m
        total += cs
        best = tp[s] - m
        v = lo - m + ubmax[s]
        if v > best:
            best = v
        for l in range(1, bins):
            v = out_s[s, l] - m + te[s, l]
            if v > best:
                best = v
        for c in range(founders):
            v = xf[c]
            if lo > v:
                v = lo
            v = v - m
            out_f[s, c] = v
            w = v + ufz[s, c]
            if w > best:
                best = w
        term = cs + best
        bound += term
    return total, bound


@kernel(overloads=(), cache=True, nogil=True, error_model="numpy")
def _child_range(
    parent_c,
    pmax,
    pb,
    tp,
    a0,
    seg,
    te,
    ubmax,
    ufz,
    emis,
    ra,
    rb,
    penalty,
    out_m,
    out_f,
    out_s,
    amax,
    emax,
    fmb,
    fs,
    fm,
    flo,
    fd,
    fcs,
    fsb,
    s_lo,
    s_hi,
):
    """Fill ``out_m``, ``out_f``, ``out_s`` and return ``(total, bound)`` for samples ``[s_lo, s_hi)``."""
    founders = a0.shape[1]
    bins = emis.shape[2]
    pidx = np.empty(founders, np.int64)
    for c in range(founders):
        pidx[c] = pair_index(ra[c], rb[c])
    xf = np.empty(founders)
    total = 0.0
    bound = 0.0
    floor = len(amax) > 0
    for s in range(s_lo, s_hi):
        sw = pmax[s] - penalty
        out_s[s, 0] = sw
        if floor:
            x = amax[s] + emax[s, 0]
            below = True
            for k in range(1, bins):
                if x > fmb[s, k]:
                    below = False
                    break
                y = fs[s, k]
                if x > y:
                    y = x
                x = y + emax[s, k]
            if below and x <= flo[s]:
                d = fd[s]
                out_m[s] = fm[s]
                for k in range(1, bins):
                    out_s[s, k] = fs[s, k]
                for c in range(founders):
                    out_f[s, c] = d
                total += fcs[s]
                bound += fsb[s]
                continue
        if bins == 1:
            # The unit-end maximum over the background (pb) and the focal states, taken as the
            # focal states are formed (the comparisons of the general case, in the same order).
            m = pb[s, 0]
            for c in range(founders):
                x = a0[s, c] + emis[s, pidx[c], 0]
                xf[c] = x
                if x > m:
                    m = x
        else:
            for c in range(founders):
                xf[c] = a0[s, c] + emis[s, pidx[c], 0]
            for k in range(1, bins):
                m = pb[s, k - 1]
                for l in range(1, k):
                    v = out_s[s, l] + seg[s, l, k - 1]
                    if v > m:
                        m = v
                for c in range(founders):
                    if xf[c] > m:
                        m = xf[c]
                sw = m - penalty
                out_s[s, k] = sw
                for c in range(founders):
                    v = xf[c]
                    if sw > v:
                        v = sw
                    xf[c] = v + emis[s, pidx[c], k]
            m = pb[s, bins - 1]
            for l in range(1, bins):
                v = out_s[s, l] + seg[s, l, bins - 1]
                if v > m:
                    m = v
            for c in range(founders):
                if xf[c] > m:
                    m = xf[c]
        out_m[s] = m
        lo = m - penalty
        cs = parent_c[s] + m
        total += cs
        best = tp[s] - m
        v = lo - m + ubmax[s]
        if v > best:
            best = v
        for l in range(1, bins):
            v = out_s[s, l] - m + te[s, l]
            if v > best:
                best = v
        for c in range(founders):
            v = xf[c]
            if lo > v:
                v = lo
            v = v - m
            out_f[s, c] = v
            w = v + ufz[s, c]
            if w > best:
                best = w
        term = cs + best
        bound += term
    return total, bound


@kernel(overloads=overloads_for(__name__, "_child"), cache=True, nogil=True)
def _child(
    parent_c,
    pmax,
    pb,
    tp,
    a0,
    seg,
    te,
    ubmax,
    ufz,
    emis,
    ra,
    rb,
    penalty,
    out_m,
    out_f,
    out_s,
    amax,
    emax,
    fmb,
    fs,
    fm,
    flo,
    fd,
    fcs,
    fsb,
):
    """One child (a parent extended by one row on one unit) without its background states.

    From the parent's tables (_parent: pmax, pb, tp, a0), the unit's suffix bound at the focal states ufz = U[u
    + 1][:, fz] and the row's focal emission indices ra, rb (_row_pairs); fills per sample the unit-end maximum
    out_m, the closed focal values out_f and the switch floors out_s[k] = m_k - pen; returns the child's total
    (sum of its constants, the reference's ordering key) and its bound (the reference's _join against U[u + 1]);

    Floor shortcut (when amax has entries: _parent_floor and the row's _row_maxima emax): X_k, an upper bound on
    every focal state after bin k (X_0 = amax + emax_0, X_k = max(X_{k-1}, fs_k) + emax_k; rounding is
    monotone), is checked against the background's maximum of each next bin and the closing floor. A sample that
    passes never lets a focal state set a maximum or close above the floor, so it takes the parent's shared
    outcome: the values the full computation produces.

    O(N (b K+b^2)) time.
    """
    return _child_range(
        parent_c, pmax, pb, tp, a0, seg, te, ubmax, ufz, emis, ra, rb, penalty,
        out_m, out_f, out_s, amax, emax, fmb, fs, fm, flo, fd, fcs, fsb, np.int64(0), np.int64(a0.shape[0]),
    )


@kernel(overloads=overloads_for(__name__, "_assemble_one_bin"), cache=True, nogil=True)
def _assemble_one_bin(parent_c, background, bg, fz, m_i, f_i, penalty, out_n, out_c):
    """The closed message of a one-bin child from its parent's shared background (_parent) and its own focal values
    (_child): the values _extend computes, by the same operations (the unit-end maximum m_i and the closed focal
    values are the child's; background states close as max(P[z], m - pen) - m; constants parent_c + m). Returns
    the child's total.

    O(N Q) time.
    """
    samples = len(m_i)
    total = 0.0
    for s in range(samples):
        m = m_i[s]
        lo = m - penalty
        for b in range(len(bg)):
            z = bg[b]
            v = background[s, z]
            if lo > v:
                v = lo
            out_n[s, z] = v - m
        for c in range(len(fz)):
            out_n[s, fz[c]] = f_i[s, c]
        out_c[s] = parent_c[s] + m
        total += out_c[s]
    return total


@kernel(overloads=overloads_for(__name__, "_background_at"), inline="always", nogil=True)
def _background_at(p_last, m, floors, s, suffix, b, bins, penalty):
    """Closed background value max(-pen, P_{t-1} - M, max_{l >= 1} (s_l - M + E_{l..t-1})) of sample s and background
    state b, with floors[s, l] = s_l and suffix[s, b, l] = E_{l..t-1}. Inlined and read in place: it runs for every
    sample and background state of a dominance test, and passing it the rows floors[s] and suffix[s, b] would form two
    array views per call, each an atomic reference-count increment and decrement around O(b) work (several times the
    arithmetic on some processors, e.g. Sapphire Rapids).

    O(b) time.
    """
    v = p_last - m
    for l in range(1, bins):
        w = floors[s, l] - m + suffix[s, b, l]
        if w > v:
            v = w
    if -penalty > v:
        v = -penalty
    return v


@kernel(overloads=overloads_for(__name__, "_same_parent_bounds"), cache=True, nogil=True)
def _same_parent_bounds(
    mi, fi, si, ti, mj, fj, sj, tj, bins, pmax, hi, lo, arg, parent_n, bg, prefix, suffix, probes, penalty, stop_above
):
    """Upper and lower bounds on d(i, j) = t_i - t_j + sum_s max_z (n_i - n_j) for two children of one parent, from
    their focal values and floors.

    Focal states are compared directly. Background: one bin -> the closed values are max(P - M, -pen), a
    monotone function of the shared P, so the largest difference is at the extremes of P (bounds equal); several
    bins -> upper bound max(0, max_l alpha_i,l - alpha_j,l) (alpha_0 = -M, alpha_l = s_l - M) and, as the lower
    bound, the exact difference at probe states (the argmax of P_{t-1} and of each E_{l..t-1}). Stops once the
    lower bound exceeds stop_above (upper returned as inf). When ``stop_above`` is infinite, the ``O(b^2)``
    background-probe lower bound is skipped while leaving ``upper_sum`` identical.

    O(N (K+b^2)) time (O(N (K+b)) when ``stop_above`` is infinite).
    """
    samples = fi.shape[0]
    founders = fi.shape[1]
    d = ti - tj
    if d > stop_above:
        return np.inf, d
    need_lb = stop_above < np.inf
    upper_sum = d
    lower_sum = d
    for s in range(samples):
        fd = fi[s, 0] - fj[s, 0]
        for c in range(1, founders):
            v = fi[s, c] - fj[s, c]
            if v > fd:
                fd = v
        a = mi[s]
        b2 = mj[s]
        if len(bg) == 0:
            ub = -np.inf
            lb = -np.inf
        elif bins == 1:
            h1 = max(hi[s] - a, -penalty) - max(hi[s] - b2, -penalty)
            h2 = max(lo[s] - a, -penalty) - max(lo[s] - b2, -penalty)
            ub = max(h1, h2)
            lb = ub
        else:
            ub = b2 - a
            if ub < 0.0:
                ub = 0.0
            for l in range(1, bins):
                v = (si[s, l] - a) - (sj[s, l] - b2)
                if v > ub:
                    ub = v
            lb = -np.inf
            if need_lb:
                floor0 = pmax[s] - penalty
                q_step = 1 if bins <= _SEG_TABLE_MAX_BINS else (bins + _SEG_TABLE_MAX_BINS - 1) // _SEG_TABLE_MAX_BINS
                q = 0
                while q < bins:
                    b = arg[s] if q == 0 else probes[s, q]
                    v0 = parent_n[s, bg[b]]
                    if floor0 > v0:
                        v0 = floor0
                    p_last = v0 + prefix[s, b, bins - 1]
                    v = _background_at(p_last, a, si, s, suffix, b, bins, penalty) - _background_at(
                        p_last, b2, sj, s, suffix, b, bins, penalty
                    )
                    if v > lb:
                        lb = v
                    if q_step > 1 and q < bins - 1 and q + q_step >= bins:
                        q = bins - 1
                    else:
                        q += q_step
        upper_sum += max(fd, ub)
        lower_sum += max(0.0, max(fd, lb))
        if lower_sum > stop_above:
            return np.inf, lower_sum
    return upper_sum, lower_sum


@kernel(overloads=overloads_for(__name__, "_safety"), cache=True, nogil=True)
def _safety(ti, tj, tk):
    """Float margin around a dominance threshold (covers both arithmetics' rounding).

    O(1) time.
    """
    return DOMINANCE_ABSOLUTE_MARGIN + DOMINANCE_RELATIVE_MARGIN * (abs(ti) + abs(tj) + abs(tk))


@kernel(overloads=overloads_for(__name__, "_dominance_value"), cache=True, nogil=True)
def _dominance_value(n_i, t_i, n_j, t_j, tol):
    """_dominance with the accumulated value: (dominated, d), d complete when dominated.

    O(N Q) time.
    """
    samples = n_i.shape[0]
    d = t_i - t_j
    if d > tol:
        return False, d
    for s in range(samples):
        d += _diff_max(n_i[s], n_j[s])
        if d > tol:
            return False, d
    return True, d


@kernel(overloads=overloads_for(__name__, "_rows3"), cache=True, nogil=True)
def _rows3(buffer, rows, a, b):
    """A scratch array of at least `rows` leading entries (a fresh one only when `buffer` is too small; contents
    are not kept).

    O(1) view construction.
    """
    if buffer.shape[0] >= rows:
        return buffer
    return np.empty((max(rows, 2 * buffer.shape[0]), a, b))


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fill_dom_bc_slice(n_j, bg, suffix, bins, s_lo, s_hi, out_b, out_c):
    """Precompute ``B_j`` and ``C_{j,l-1}`` on sample slice ``[s_lo, s_hi)`` into ``out_b[sr]``, ``out_c[l-1, sr]``."""
    nb = len(bg)
    for s in range(s_lo, s_hi):
        sr = s - s_lo
        mb = -np.inf
        for l in range(1, bins):
            out_c[l - 1, sr] = -np.inf
        for bi in range(nb):
            nj = n_j[s, bg[bi]]
            vb = -nj
            if vb > mb:
                mb = vb
            for l in range(1, bins):
                vc = suffix[s, bi, l] - nj
                if vc > out_c[l - 1, sr]:
                    out_c[l - 1, sr] = vc
        out_b[sr] = mb


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fill_dom_a_slice(p, cache_bg, p_bg, front_n, p_max, prefix, bg, bins, penalty, n_j, s_lo, s_hi, out_a):
    """Precompute ``A_{p,j}`` on sample slice ``[s_lo, s_hi)`` into ``out_a[sr]``."""
    nb = len(bg)
    last_bin = bins - 1
    for s in range(s_lo, s_hi):
        sr = s - s_lo
        ma = -np.inf
        if cache_bg:
            for bi in range(nb):
                z = bg[bi]
                va = p_bg[p, s, z] - n_j[s, z]
                if va > ma:
                    ma = va
        else:
            sw = p_max[p, s] - penalty
            for bi in range(nb):
                z = bg[bi]
                v0 = front_n[p, s, z]
                if sw > v0:
                    v0 = sw
                va = (v0 + prefix[s, bi, last_bin]) - n_j[s, z]
                if va > ma:
                    ma = va
        out_a[sr] = ma


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _dom_scan_slice(
    m2, f2, s2, nj_arr, fz, st_dom_a, st_dom_b, st_dom_c,
    s_lo, s_hi, founders, bins, one_bin, finite_pen, penalty, d, upper_lim,
):
    """Accumulate factored dominance discrepancy across ``[s_lo, s_hi)``, stopping once ``d > upper_lim``."""
    for s in range(s_lo, s_hi):
        sr = s - s_lo
        best = -np.inf
        for c in range(founders):
            v = f2[s, c] - nj_arr[s, fz[c]]
            if v > best:
                best = v
        m = m2[s]
        va = st_dom_a[sr] - m
        if va > best:
            best = va
        if finite_pen:
            vb = st_dom_b[sr] - penalty
            if vb > best:
                best = vb
        if not one_bin:
            for l in range(1, bins):
                vc = s2[s, l] - m + st_dom_c[l - 1, sr]
                if vc > best:
                    best = vc
        d += best
        if d > upper_lim:
            return True, d
    return False, d


@kernel(overloads=(), cache=True, nogil=True)
def _push_dom_stream(
    j,
    parents,
    rows,
    samples,
    founders,
    bins,
    nb,
    one_bin,
    penalty,
    dom_tol,
    cache_bg,
    store,
    s_tile,
    order,
    par,
    totals,
    kept_i,
    kept_n,
    kept_t,
    kept_lt,
    kept_m,
    kept_f,
    kept_s,
    front_n,
    front_c,
    p_max,
    p_hi,
    p_lo,
    p_arg,
    p_pb,
    p_tp,
    p_a0,
    p_amax,
    p_fmb,
    p_fs,
    p_fm,
    p_flo,
    p_fd,
    p_fcs,
    p_fsb,
    p_bg,
    bg,
    fz,
    prefix,
    suffix,
    seg,
    bg_pidx,
    te,
    ubmax,
    ufz,
    probes,
    emis,
    ra,
    rb,
    emax,
    c_m,
    c_f,
    c_s,
    scratch_m,
    scratch_f,
    scratch_s,
    rem_head,
    rem_off,
    rem_pos,
    alive_dom,
    cand_act,
    cand_d,
    par_need,
    st_dom_a,
    st_dom_b,
    st_dom_c,
    work,
):
    """Eagerly mark remaining alive children dominated by newly kept child ``j`` in bounded ``O(s_tile * b)`` RAM.

    Executes the exact same ascending-sample factored ``(A_{p,j}, B_j, C_{j,l})`` dominance test as
    ``_dominance_factored`` (plus ``_same_parent_bounds`` for same-parent pairs) while storing only one
    ``s_tile``-wide slab of ``A, B, C`` at a time, keeping complexity ``O(N W F^2 K^3)`` for all ``N``.
    """
    pj = par[kept_i[j]]
    tj = kept_t[j]
    linear_bg = bins > 1 and seg.shape[0] == 0
    child_cost = bins * (founders + nb) + 1 if linear_bg else bins * founders + bins * bins + 1
    sp_cost = founders + (bins * bins if bins <= _SEG_TABLE_MAX_BINS else bins * _SEG_TABLE_MAX_BINS) + 1
    finite_pen = penalty < np.inf
    nj_arr = kept_n[j]
    single_tile = s_tile >= samples
    bc_done = False
    pj_a_done = False
    any_need = False
    for p in range(parents):
        par_need[p] = False
        is_same = p == pj
        for idx in range(rem_head[p], rem_off[p + 1]):
            i2 = order[rem_pos[idx]]
            if alive_dom[i2]:
                continue
            ti2 = totals[i2]
            safety_f = _safety(ti2, tj, 0.0)
            if ti2 - tj > dom_tol + safety_f:
                continue
            if is_same:
                _debit(work, 7, 128, samples, sp_cost)
                if _work_exhausted(work):
                    return
                if store:
                    m2, f2, s2 = c_m[i2], c_f[i2], c_s[i2]
                else:
                    _debit(work, 7, 128, samples, child_cost)
                    if _work_exhausted(work):
                        return
                    g2 = i2 % rows
                    if linear_bg:
                        _child_range_linear(
                            front_n[p], front_c[p], p_max[p], p_pb[p], p_tp[p], p_a0[p], bg, bg_pidx, te, ubmax, ufz,
                            emis, ra[g2], rb[g2], penalty, scratch_m, scratch_f, scratch_s, p_amax[p], emax[g2],
                            p_fmb[p], p_fs[p], p_fm[p], p_flo[p], p_fd[p], p_fcs[p], p_fsb[p], np.int64(0), np.int64(samples),
                        )
                    else:
                        _child(
                            front_c[p], p_max[p], p_pb[p], p_tp[p], p_a0[p], seg, te, ubmax, ufz, emis, ra[g2], rb[g2],
                            penalty, scratch_m, scratch_f, scratch_s, p_amax[p], emax[g2], p_fmb[p], p_fs[p], p_fm[p],
                            p_flo[p], p_fd[p], p_fcs[p], p_fsb[p],
                        )
                    m2, f2, s2 = scratch_m, scratch_f, scratch_s
                safety_s = _safety(ti2, kept_lt[j], 0.0)
                up, low = _same_parent_bounds(
                    m2, f2, s2, ti2, kept_m[j], kept_f[j], kept_s[j], kept_lt[j], bins, p_max[p], p_hi[p], p_lo[p],
                    p_arg[p], front_n[p], bg, prefix, suffix, probes, penalty, dom_tol + safety_s,
                )
                if low > dom_tol + safety_s:
                    continue
                if up <= dom_tol - safety_s:
                    alive_dom[i2] = True
                    continue
                if (not store) and single_tile:
                    # Single-tile same-parent pair: finish factored dominance while scratch still holds i2.
                    if not bc_done:
                        _debit(work, 7, 128, samples, nb * bins + 1)
                        if _work_exhausted(work):
                            return
                        _fill_dom_bc_slice(nj_arr, bg, suffix, bins, np.int64(0), samples, st_dom_b, st_dom_c)
                        bc_done = True
                    if not pj_a_done:
                        _debit(work, 7, 128, samples, nb + 1)
                        if _work_exhausted(work):
                            return
                        _fill_dom_a_slice(
                            pj, cache_bg, p_bg, front_n, p_max, prefix, bg, bins, penalty, nj_arr, np.int64(0), samples, st_dom_a
                        )
                        pj_a_done = True
                    rejected_sp, d_sp = _dom_scan_slice(
                        m2, f2, s2, nj_arr, fz, st_dom_a, st_dom_b, st_dom_c,
                        np.int64(0), samples, founders, bins, one_bin, finite_pen, penalty, ti2 - tj, dom_tol + safety_f,
                    )
                    if (not rejected_sp) and d_sp <= dom_tol - safety_f:
                        alive_dom[i2] = True
                    continue
            cand_act[i2] = 1
            cand_d[i2] = ti2 - tj
            par_need[p] = True
            any_need = True
    if not any_need:
        return
    if not bc_done:
        _debit(work, 7, 128, samples, nb * bins + 1)
        if _work_exhausted(work):
            return
    for p in range(parents):
        if par_need[p]:
            _debit(work, 7, 128, samples, nb + 1)
            if _work_exhausted(work):
                return
    s_lo = 0
    while s_lo < samples:
        s_hi = s_lo + s_tile if s_lo + s_tile < samples else samples
        if not (s_lo == 0 and bc_done):
            _fill_dom_bc_slice(nj_arr, bg, suffix, bins, s_lo, s_hi, st_dom_b, st_dom_c)
        any_left = False
        for p in range(parents):
            if not par_need[p]:
                continue
            p_has = False
            for idx in range(rem_head[p], rem_off[p + 1]):
                if cand_act[order[rem_pos[idx]]] == 1:
                    p_has = True
                    break
            if not p_has:
                par_need[p] = False
                continue
            _fill_dom_a_slice(p, cache_bg, p_bg, front_n, p_max, prefix, bg, bins, penalty, nj_arr, s_lo, s_hi, st_dom_a)
            is_same = p == pj
            for idx in range(rem_head[p], rem_off[p + 1]):
                i2 = order[rem_pos[idx]]
                if cand_act[i2] != 1:
                    continue
                if s_lo == 0 and not is_same:
                    _debit(work, 7, 128, samples, founders + bins + 1)
                    if _work_exhausted(work):
                        return
                if store:
                    m2, f2, s2 = c_m[i2], c_f[i2], c_s[i2]
                else:
                    _debit(work, 7, 128, s_hi - s_lo, child_cost)
                    if _work_exhausted(work):
                        return
                    g2 = i2 % rows
                    if linear_bg:
                        _child_range_linear(
                            front_n[p], front_c[p], p_max[p], p_pb[p], p_tp[p], p_a0[p], bg, bg_pidx, te, ubmax, ufz,
                            emis, ra[g2], rb[g2], penalty, scratch_m, scratch_f, scratch_s, p_amax[p], emax[g2],
                            p_fmb[p], p_fs[p], p_fm[p], p_flo[p], p_fd[p], p_fcs[p], p_fsb[p], np.int64(s_lo), np.int64(s_hi),
                        )
                    else:
                        _child_range(
                            front_c[p], p_max[p], p_pb[p], p_tp[p], p_a0[p], seg, te, ubmax, ufz, emis, ra[g2], rb[g2],
                            penalty, scratch_m, scratch_f, scratch_s, p_amax[p], emax[g2], p_fmb[p], p_fs[p], p_fm[p],
                            p_flo[p], p_fd[p], p_fcs[p], p_fsb[p], np.int64(s_lo), np.int64(s_hi),
                        )
                    m2, f2, s2 = scratch_m, scratch_f, scratch_s
                safety_f = _safety(totals[i2], tj, 0.0)
                rejected, d = _dom_scan_slice(
                    m2, f2, s2, nj_arr, fz, st_dom_a, st_dom_b, st_dom_c,
                    s_lo, s_hi, founders, bins, one_bin, finite_pen, penalty, cand_d[i2], dom_tol + safety_f,
                )
                if rejected:
                    cand_act[i2] = 0
                else:
                    cand_d[i2] = d
                    if s_hi == samples:
                        cand_act[i2] = 0
                        if d <= dom_tol - safety_f:
                            alive_dom[i2] = True
                    else:
                        any_left = True
        if not any_left:
            break
        s_lo = s_hi


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fill_dom_bc(n_j, bg, suffix, bins, out_b, out_c):
    """Precompute B_j[s] = max_{z in bg}(-n_j[s, z]) and C_{j,l-1}[s] = max_{z in bg}(E_{l..b-1}[s, z] - n_j[s, z])."""
    samples = n_j.shape[0]
    nb = len(bg)
    for s in range(samples):
        mb = -np.inf
        for l in range(1, bins):
            out_c[l - 1, s] = -np.inf
        for bi in range(nb):
            nj = n_j[s, bg[bi]]
            vb = -nj
            if vb > mb:
                mb = vb
            for l in range(1, bins):
                vc = suffix[s, bi, l] - nj
                if vc > out_c[l - 1, s]:
                    out_c[l - 1, s] = vc
        out_b[s] = mb


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _fill_dom_a(p, cache_bg, p_bg, front_n, p_max, prefix, bg, bins, penalty, n_j, out_a):
    """Precompute A_{p,j}[s] = max_{z in bg}(P_p[s, z] - n_j[s, z]) once per (parent p, kept j) pair."""
    samples = n_j.shape[0]
    nb = len(bg)
    last_bin = bins - 1
    for s in range(samples):
        ma = -np.inf
        if cache_bg:
            for bi in range(nb):
                z = bg[bi]
                va = p_bg[p, s, z] - n_j[s, z]
                if va > ma:
                    ma = va
        else:
            sw = p_max[p, s] - penalty
            for bi in range(nb):
                z = bg[bi]
                v0 = front_n[p, s, z]
                if sw > v0:
                    v0 = sw
                va = (v0 + prefix[s, bi, last_bin]) - n_j[s, z]
                if va > ma:
                    ma = va
        out_a[s] = ma


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _dominance_factored(
    m_i, f_i, s_i, t_i, fz, n_j, t_j, dom_a, dom_b, dom_c, dom_tol, safety, penalty, has_bg, one_bin
):
    """Exact O(N (K + b)) dominance test via factored background maxima (A_{p,j}, B_j, C_{j,l}).

    Sound-conservative on ``|d - dom_tol| <= safety`` (returns False, never dropping an undominated path),
    eliminating per-child O(N Q b) background scans, LRU thrashing, and multi-bin fallback ``_extend`` calls.
    """
    samples = f_i.shape[0]
    founders = len(fz)
    bins = 1 if one_bin else s_i.shape[1]
    upper_lim = dom_tol + safety
    finite_pen = penalty < np.inf
    d = t_i - t_j
    if d > upper_lim:
        return False, d
    for s in range(samples):
        best = -np.inf
        for c in range(founders):
            v = f_i[s, c] - n_j[s, fz[c]]
            if v > best:
                best = v
        if has_bg:
            m = m_i[s]
            va = dom_a[s] - m
            if va > best:
                best = va
            if finite_pen:
                vb = dom_b[s] - penalty
                if vb > best:
                    best = vb
            if not one_bin:
                for l in range(1, bins):
                    vc = s_i[s, l] - m + dom_c[l - 1, s]
                    if vc > best:
                        best = vc
        d += best
        if d > upper_lim:
            return False, d
    return d <= dom_tol - safety, d


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _unit_bounds(unext, bg, suffix, bins, need_probes):
    """Per-unit background bound tables ``(te, ubmax, probes)`` (``probes`` populated when ``need_probes``)."""
    samples = unext.shape[0]
    nb = len(bg)
    te = np.full((samples, bins), -np.inf)
    ubmax = np.full(samples, -np.inf)
    probes = np.zeros((samples, bins), np.int64) if need_probes else np.zeros((0, 0), np.int64)
    best = np.empty(bins) if need_probes else np.empty(0)
    for s in range(samples):
        if need_probes:
            for l in range(bins):
                best[l] = -np.inf
        for b in range(nb):
            ub = unext[s, bg[b]]
            if ub > ubmax[s]:
                ubmax[s] = ub
            for l in range(1, bins):
                v = suffix[s, b, l] + ub
                if v > te[s, l]:
                    te[s, l] = v
                if need_probes and suffix[s, b, l] > best[l]:
                    best[l] = suffix[s, b, l]
                    probes[s, l] = b
    return te, ubmax, probes


@kernel(overloads=(), cache=True, nogil=True)
def _window_dp_core_ro(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    penalty,
    start_n,
    start_c,
    unit0,
    end,
    upper,
    lower,
    margin,
    dom_tol,
    backstop,
    store_limit,
    fz,
    bg,
    prefixes,
    suffixes,
    segs,
    work,
    dom_bytes,
):
    """Exact maximum of H over f's rows on units unit0.. from one partial path.

    Returns (status, value, path of units unit0.., maximum frontier, zero). Status 1 means no path reaches
    lower-margin; status 2 means the frontier exceeded backstop. With fixed frontier F and factored
    per-(parent, kept) dominance maxima (A_{p,j}, B_j, C_{j,l}), time per unit is
    O(N (F^2 (R (K + b) + Q) + F Q b)); Q=K(K+1)/2 (O(N W F^2 K^3) across K focals when R = O(K)). The all-state programme (tests) with the same child order,
    bound pruning, dominance decisions and kept messages: children are formed per parent from the shared
    background (O(S (t K + t^2)) each instead of O(S t Q)); a child's full message is materialised (_extend)
    only when it is kept or must be compared with a child of another parent. A child dominated by a kept path j,
    through an earlier sibling c dominated by j, is dropped when d(i, c) + d(c, j) <= tol clears the float
    margin (d is subadditive). Work arrays are reused across units (the frontier and the kept paths swap
    buffers); their sizes never change a value or a decision.
    """
    units = len(emissions)
    samples, states = start_n.shape
    width = units - unit0
    _debit(work, 3, 128, samples, states + width + 1)
    if _work_exhausted(work):
        return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
    path = np.empty(width, np.int64)
    if width == 0:
        value = _join(start_n, start_c, end)
        if value < lower - margin:
            return INFEASIBLE, value, path, 1, 0
        return OK, value, path, 1, 0
    founders = len(fz)
    nb = len(bg)
    # The frontier (`parents` paths) and the paths kept on the current unit (`count`) live in
    # two buffers that swap roles after every unit.
    front_n = np.empty((1, samples, states))
    front_c = np.empty((1, samples))
    front_n[0] = start_n
    front_c[0] = start_c
    parents = 1
    kept_n = np.empty((0, samples, states))
    kept_c = np.empty((0, samples))
    history_par = np.empty(64, np.int64)
    history_cho = np.empty(64, np.int64)
    history_off = np.zeros(width + 1, np.int64)
    max_frontier = 1
    truncated = 0
    p_a0 = np.empty((0, samples, founders))
    p_bg = np.empty((0, samples, states))
    no_background = np.empty((0, states))
    c_m = np.empty((0, samples))
    c_f = np.empty((0, samples, founders))
    c_s_buf = np.empty(0)
    scratch_m = np.empty(samples)
    scratch_f = np.empty((samples, founders))
    scratch_s_buf = np.empty(0)
    for u in range(unit0, units):
        emis = emissions[u]
        col = cols[u]
        bins = emis.shape[2]
        begin, stop = offsets[u], offsets[u + 1]
        rows = stop - begin
        # Gate complete child family before allocating or evaluating it.
        prefix, suffix, seg = prefixes[u], suffixes[u], segs[u]
        linear_bg = bins > 1 and seg.shape[0] == 0
        unit_child_cost = bins * (founders + nb) + 1 if linear_bg else bins * founders + bins * bins + 1
        sp_bound_cost = founders + (bins * bins if bins <= _SEG_TABLE_MAX_BINS else bins * _SEG_TABLE_MAX_BINS) + 1
        _debit(work, 4, 128, samples, states, bins + 1, parents + 1)
        _debit(work, 4, 128, samples, unit_child_cost, parents + rows + 1)
        _debit(work, 4, 128, samples, unit_child_cost, parents, rows)
        _debit(work, 4, 128, parents, rows)
        if _work_exhausted(work):
            return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
        children = parents * rows
        unext = upper[u + 1]
        bg_pidx = np.empty(nb if linear_bg else 0, np.int64)
        if linear_bg:
            for b in range(nb):
                z = bg[b]
                bg_pidx[b] = pair_index(col[first[z]], col[second[z]])
        # Unit tables of the bound and of the multi-bin dominance probes.
        te, ubmax, probes = _unit_bounds(unext, bg, suffix, bins, np.bool_(True))
        ufz = _focal_values(unext, fz)
        ra, rb = _unit_rows(cands, begin, rows, col, focal, first, second, fz)
        # Per parent: its row-independent tables and, when cached (cache_bg), its children's
        # shared background. When parents > store_limit, p_bg is unused (no_background is passed).
        one_bin = bins == 1
        cache_bg = parents <= store_limit
        p_max = np.empty((parents, samples))
        p_pb = np.empty((parents, samples, bins))
        p_tp = np.empty((parents, samples))
        p_hi = np.empty((parents, samples))
        p_lo = np.empty((parents, samples))
        p_arg = np.empty((parents, samples), np.int64)
        p_a0 = _rows3(p_a0, np.int64(parents), samples, founders)
        if cache_bg:
            p_bg = _rows3(p_bg, np.int64(parents), samples, states)
        else:
            p_bg = np.empty((0, samples, states))
        for p in range(parents):
            _parent(
                front_n[p],
                bg,
                fz,
                prefix,
                unext,
                penalty,
                p_max[p],
                p_pb[p],
                p_tp[p],
                p_hi[p],
                p_lo[p],
                p_arg[p],
                p_a0[p],
                p_bg[p] if cache_bg else no_background,
            )
        # The children's floor shortcut (_child, _parent_floor, _row_maxima).
        emax = _row_maxima(emis, ra, rb)
        p_amax = np.empty((parents, samples))
        p_fmb = np.empty((parents, samples, bins))
        p_fs = np.empty((parents, samples, bins))
        p_fm = np.empty((parents, samples))
        p_flo = np.empty((parents, samples))
        p_fd = np.empty((parents, samples))
        p_fcs = np.empty((parents, samples))
        p_fsb = np.empty((parents, samples))
        for p in range(parents):
            if linear_bg:
                _parent_floor_linear(
                    front_n[p],
                    front_c[p],
                    p_max[p],
                    p_pb[p],
                    p_tp[p],
                    p_a0[p],
                    bg,
                    bg_pidx,
                    emis,
                    te,
                    ubmax,
                    ufz,
                    penalty,
                    p_amax[p],
                    p_fmb[p],
                    p_fs[p],
                    p_fm[p],
                    p_flo[p],
                    p_fd[p],
                    p_fcs[p],
                    p_fsb[p],
                )
            else:
                _parent_floor(
                    front_c[p],
                    p_max[p],
                    p_pb[p],
                    p_tp[p],
                    p_a0[p],
                    seg,
                    te,
                    ubmax,
                    ufz,
                    penalty,
                    p_amax[p],
                    p_fmb[p],
                    p_fs[p],
                    p_fm[p],
                    p_flo[p],
                    p_fd[p],
                    p_fcs[p],
                    p_fsb[p],
                )
        par = np.empty(children, np.int64)
        cho = np.empty(children, np.int64)
        totals = np.empty(children)
        bounds = np.empty(children)
        inc = np.empty(children, np.int64)
        # Same memory budget as the reference's stored child messages (store_limit of them);
        # reuse c_s across units via a flat float64 backing buffer reshaped to C-contiguous (c_rows, samples, bins).
        store = children * (founders + bins + 1) <= store_limit * states
        c_rows = children if store else 1
        if c_m.shape[0] < c_rows:
            c_m = np.empty((max(c_rows, 2 * c_m.shape[0]), samples))
        c_f = _rows3(c_f, np.int64(c_rows), samples, founders)
        need_cs = c_rows * samples * bins
        if len(c_s_buf) < need_cs:
            c_s_buf = np.empty(need_cs)
        c_s = c_s_buf[:need_cs].reshape((c_rows, samples, bins))
        for i in range(children):
            p = i // rows
            g = i % rows
            r = cands[begin + g]
            par[i] = p
            cho[i] = r
            inc[i] = 1 if r == incumbent[u] else 0
            slot = i if store else 0
            if linear_bg:
                totals[i], bounds[i] = _child_range_linear(
                    front_n[p],
                    front_c[p],
                    p_max[p],
                    p_pb[p],
                    p_tp[p],
                    p_a0[p],
                    bg,
                    bg_pidx,
                    te,
                    ubmax,
                    ufz,
                    emis,
                    ra[g],
                    rb[g],
                    penalty,
                    c_m[slot],
                    c_f[slot],
                    c_s[slot],
                    p_amax[p],
                    emax[g],
                    p_fmb[p],
                    p_fs[p],
                    p_fm[p],
                    p_flo[p],
                    p_fd[p],
                    p_fcs[p],
                    p_fsb[p],
                    np.int64(0),
                    np.int64(samples),
                )
            else:
                totals[i], bounds[i] = _child(
                    front_c[p],
                    p_max[p],
                    p_pb[p],
                    p_tp[p],
                    p_a0[p],
                    seg,
                    te,
                    ubmax,
                    ufz,
                    emis,
                    ra[g],
                    rb[g],
                    penalty,
                    c_m[slot],
                    c_f[slot],
                    c_s[slot],
                    p_amax[p],
                    emax[g],
                    p_fmb[p],
                    p_fs[p],
                    p_fm[p],
                    p_flo[p],
                    p_fd[p],
                    p_fcs[p],
                    p_fsb[p],
                )
        alive = 0
        for i in range(children):
            if bounds[i] >= lower - margin:
                alive += 1
        if alive == 0:
            return INFEASIBLE, -np.inf, path, max_frontier, truncated
        levels = 1
        power = 2
        while power < children:
            levels += 1
            power *= 2
        _debit(work, 5, 128, 4, children, levels + 1)
        if _work_exhausted(work):
            return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
        order = _stable_order(totals, inc, par, cho)
        cap = min(alive, min(64, max(1, backstop)))
        if kept_n.shape[0] < cap:
            kept_n = np.empty((cap, samples, states))
            kept_c = np.empty((cap, samples))
        cap = kept_n.shape[0]
        kept_t = np.empty(cap)
        kept_i = np.empty(cap, np.int64)
        kept_lt = np.empty(cap)
        kept_m = np.empty((cap, samples))
        kept_f = np.empty((cap, samples, founders))
        kept_s = np.empty((cap, samples, bins))
        count = 0
        # Per parent: the first child dropped as dominated, its dominator and d.
        sib_child = np.full(parents, -1, np.int64)
        sib_kept = np.zeros(parents, np.int64)
        sib_d = np.zeros(parents)
        sib_m = np.empty((parents, samples))
        sib_f = np.empty((parents, samples, founders))
        sib_s = np.empty((parents, samples, bins))
        sib_t = np.zeros(parents)
        need_ss = samples * bins
        if len(scratch_s_buf) < need_ss:
            scratch_s_buf = np.empty(need_ss)
        scratch_s = scratch_s_buf[:need_ss].reshape((samples, bins))
        c_bins = bins - 1 if bins > 1 else 0
        # Always use factored (A, B, C) dominance (cached when within dom_bytes, else streamed),
        # never reverting to O(N Q b) unfactored scans when backstop > HYBRID_FRONTIER (ACT-55).
        use_dom_cache = nb == 0 or (max(1, backstop) * (parents + c_bins + 1) * samples <= dom_bytes // 8)
        stream_dom_cache = not use_dom_cache
        if use_dom_cache and nb > 0:
            dom_a = np.empty((cap, parents, samples))
            dom_a_ready = np.zeros((cap, parents), np.bool_)
            dom_b = np.empty((cap, samples))
            dom_c = np.empty((cap, c_bins, samples))
            dom_bc_ready = np.zeros(cap, np.bool_)
        else:
            dom_a = np.empty((0, 0, 0))
            dom_a_ready = np.zeros((0, 0), np.bool_)
            dom_b = np.empty((0, 0))
            dom_c = np.empty((0, 0, 0))
            dom_bc_ready = np.zeros(0, np.bool_)
        if stream_dom_cache:
            s_tile = max(1, dom_bytes // max(1, 8 * (c_bins + 2)))
            if s_tile > samples:
                s_tile = samples
            st_dom_a = np.empty(s_tile)
            st_dom_b = np.empty(s_tile)
            st_dom_c = np.empty((c_bins, s_tile))
            rem_cnt = np.zeros(parents, np.int64)
            for position in range(children):
                i = order[position]
                if bounds[i] >= lower - margin:
                    rem_cnt[par[i]] += 1
            rem_off = np.zeros(parents + 1, np.int64)
            rem_head = np.empty(parents, np.int64)
            for p_idx in range(parents):
                rem_off[p_idx + 1] = rem_off[p_idx] + rem_cnt[p_idx]
                rem_cnt[p_idx] = rem_off[p_idx]
                rem_head[p_idx] = rem_off[p_idx]
            rem_pos = np.empty(alive, np.int64)
            for position in range(children):
                i = order[position]
                if bounds[i] >= lower - margin:
                    p_idx = par[i]
                    rem_pos[rem_cnt[p_idx]] = position
                    rem_cnt[p_idx] += 1
            alive_dom = np.zeros(children, np.bool_)
            cand_act = np.zeros(children, np.int8)
            cand_d = np.empty(children)
            par_need = np.zeros(parents, np.bool_)
        else:
            s_tile = 1
            st_dom_a = np.empty(0)
            st_dom_b = np.empty(0)
            st_dom_c = np.empty((0, 0))
            rem_off = np.empty(0, np.int64)
            rem_head = np.empty(0, np.int64)
            rem_pos = np.empty(0, np.int64)
            alive_dom = np.zeros(0, np.bool_)
            cand_act = np.zeros(0, np.int8)
            cand_d = np.empty(0)
            par_need = np.zeros(0, np.bool_)
        dom_empty1 = np.empty(0)
        dom_empty2 = np.empty((0, 0))
        for position in range(children):
            i = order[position]
            if bounds[i] < lower - margin:
                continue
            p = par[i]
            if stream_dom_cache:
                while rem_head[p] < rem_off[p + 1] and rem_pos[rem_head[p]] <= position:
                    rem_head[p] += 1
                if alive_dom[i]:
                    continue
            _debit(work, 6, 128, samples, unit_child_cost)
            if _work_exhausted(work):
                return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
            if store:
                cur_m = c_m[i]
                cur_f = c_f[i]
                cur_s = c_s[i]
            else:
                cur_m = scratch_m
                cur_f = scratch_f
                cur_s = scratch_s
                g = i % rows
                if linear_bg:
                    _child_range_linear(
                        front_n[p],
                        front_c[p],
                        p_max[p],
                        p_pb[p],
                        p_tp[p],
                        p_a0[p],
                        bg,
                        bg_pidx,
                        te,
                        ubmax,
                        ufz,
                        emis,
                        ra[g],
                        rb[g],
                        penalty,
                        cur_m,
                        cur_f,
                        cur_s,
                        p_amax[p],
                        emax[g],
                        p_fmb[p],
                        p_fs[p],
                        p_fm[p],
                        p_flo[p],
                        p_fd[p],
                        p_fcs[p],
                        p_fsb[p],
                        np.int64(0),
                        np.int64(samples),
                    )
                else:
                    _child(
                        front_c[p],
                        p_max[p],
                        p_pb[p],
                        p_tp[p],
                        p_a0[p],
                        seg,
                        te,
                        ubmax,
                        ufz,
                        emis,
                        ra[g],
                        rb[g],
                        penalty,
                        cur_m,
                        cur_f,
                        cur_s,
                        p_amax[p],
                        emax[g],
                        p_fmb[p],
                        p_fs[p],
                        p_fm[p],
                        p_flo[p],
                        p_fd[p],
                        p_fcs[p],
                        p_fsb[p],
                    )
            dominated = False
            dom_j = -1
            dom_d = 0.0
            bg_slot = p if cache_bg else -1
            # (1) Through an earlier sibling c already dropped as dominated by kept j:
            # d(i, j) <= d(i, c) + d(c, j). (Skipped when stream_dom_cache already pushed every kept j.)
            if (not stream_dom_cache) and sib_child[p] >= 0:
                up, _ = _same_parent_bounds(
                    cur_m,
                    cur_f,
                    cur_s,
                    totals[i],
                    sib_m[p],
                    sib_f[p],
                    sib_s[p],
                    sib_t[p],
                    bins,
                    p_max[p],
                    p_hi[p],
                    p_lo[p],
                    p_arg[p],
                    front_n[p],
                    bg,
                    prefix,
                    suffix,
                    probes,
                    penalty,
                    np.inf,
                )
                if up + sib_d[p] <= dom_tol - _safety(totals[i], sib_t[p], kept_t[sib_kept[p]]):
                    dominated = True
            # (2) Kept children of the same parent (shortcut first), then (3) kept children of other parents.
            for pass_idx in range(0 if stream_dom_cache else 2):
                if dominated:
                    break
                check_same = pass_idx == 0
                for j in range(count):
                    if (par[kept_i[j]] == p) != check_same:
                        continue
                    if check_same:
                        _debit(work, 7, 128, samples, sp_bound_cost)
                        if _work_exhausted(work):
                            return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
                        safety = _safety(totals[i], kept_lt[j], 0.0)
                        up, low = _same_parent_bounds(
                            cur_m, cur_f, cur_s, totals[i], kept_m[j], kept_f[j], kept_s[j], kept_lt[j],
                            bins, p_max[p], p_hi[p], p_lo[p], p_arg[p], front_n[p], bg, prefix, suffix,
                            probes, penalty, dom_tol + safety,
                        )
                        if low > dom_tol + safety:
                            continue
                        if up <= dom_tol - safety:
                            dominated, dom_j, dom_d = True, j, up
                            break
                    if not check_same:
                        _debit(work, 7, 128, samples, founders + bins + 1)
                        if _work_exhausted(work):
                            return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
                    safety_f = _safety(totals[i], kept_t[j], 0.0)
                    if totals[i] - kept_t[j] > dom_tol + safety_f:
                        continue
                    if nb > 0:
                        if not dom_bc_ready[j]:
                            _debit(work, 7, 128, samples, nb * bins + 1)
                            if _work_exhausted(work):
                                return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
                            _fill_dom_bc(kept_n[j], bg, suffix, bins, dom_b[j], dom_c[j])
                            dom_bc_ready[j] = True
                        if not dom_a_ready[j, p]:
                            _debit(work, 7, 128, samples, nb + 1)
                            if _work_exhausted(work):
                                return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
                            _fill_dom_a(
                                p, cache_bg, p_bg, front_n, p_max, prefix, bg, bins, penalty, kept_n[j], dom_a[j, p]
                            )
                            dom_a_ready[j, p] = True
                    flag, value = _dominance_factored(
                        cur_m, cur_f, cur_s, totals[i], fz, kept_n[j], kept_t[j],
                        dom_a[j, p] if nb > 0 else dom_empty1,
                        dom_b[j] if nb > 0 else dom_empty1,
                        dom_c[j] if nb > 0 else dom_empty2,
                        dom_tol, safety_f, penalty, nb > 0, one_bin,
                    )
                    if flag:
                        dominated, dom_j, dom_d = True, j, value + safety_f
                        break
            if dominated:
                if sib_child[p] < 0 and dom_j >= 0:
                    sib_child[p] = i
                    sib_kept[p] = dom_j
                    sib_d[p] = dom_d
                    sib_m[p] = cur_m
                    sib_f[p] = cur_f
                    sib_s[p] = cur_s
                    sib_t[p] = totals[i]
                continue
            if count >= backstop:
                return BACKSTOP, -np.inf, path, count + 1, truncated
            if count == kept_n.shape[0]:
                grow = min(backstop, max(1, 2 * count))
                new_n = np.empty((grow, samples, states))
                new_c = np.empty((grow, samples))
                new_n[:count] = kept_n[:count]
                new_c[:count] = kept_c[:count]
                kept_n, kept_c = new_n, new_c
            if count == kept_t.shape[0]:
                grow = min(backstop, max(1, 2 * count))
                new_t = np.empty(grow)
                new_i = np.empty(grow, np.int64)
                new_lt = np.empty(grow)
                new_m = np.empty((grow, samples))
                new_f = np.empty((grow, samples, founders))
                new_s = np.empty((grow, samples, bins))
                new_t[:count] = kept_t[:count]
                new_i[:count] = kept_i[:count]
                new_lt[:count] = kept_lt[:count]
                new_m[:count] = kept_m[:count]
                new_f[:count] = kept_f[:count]
                new_s[:count] = kept_s[:count]
                kept_t, kept_i, kept_lt = new_t, new_i, new_lt
                kept_m, kept_f, kept_s = new_m, new_f, new_s
                if use_dom_cache and nb > 0:
                    new_da = np.empty((grow, parents, samples))
                    new_dar = np.zeros((grow, parents), np.bool_)
                    new_db = np.empty((grow, samples))
                    new_dc = np.empty((grow, c_bins, samples))
                    new_dbcr = np.zeros(grow, np.bool_)
                    new_da[:count] = dom_a[:count]
                    new_dar[:count] = dom_a_ready[:count]
                    new_db[:count] = dom_b[:count]
                    new_dc[:count] = dom_c[:count]
                    new_dbcr[:count] = dom_bc_ready[:count]
                    dom_a, dom_a_ready = new_da, new_dar
                    dom_b, dom_c, dom_bc_ready = new_db, new_dc, new_dbcr
            if one_bin and bg_slot >= 0:
                mat_t = _assemble_one_bin(
                    front_c[p], p_bg[bg_slot], bg, fz, cur_m, cur_f, penalty, kept_n[count], kept_c[count]
                )
            else:
                mat_t = _extend(
                    front_n[p],
                    front_c[p],
                    emis,
                    col,
                    focal,
                    cho[i],
                    first,
                    second,
                    penalty,
                    kept_n[count],
                    kept_c[count],
                )
            kept_t[count] = mat_t
            kept_i[count] = i
            kept_lt[count] = totals[i]
            kept_m[count] = cur_m
            kept_f[count] = cur_f
            kept_s[count] = cur_s
            if stream_dom_cache and position + 1 < children:
                _push_dom_stream(
                    np.int64(count), np.int64(parents), rows, samples, founders, bins, nb, one_bin, penalty, dom_tol, cache_bg, store,
                    np.int64(s_tile), order, par, totals, kept_i, kept_n, kept_t, kept_lt, kept_m, kept_f, kept_s,
                    front_n, front_c, p_max, p_hi, p_lo, p_arg, p_pb, p_tp, p_a0, p_amax, p_fmb, p_fs, p_fm, p_flo,
                    p_fd, p_fcs, p_fsb, p_bg, bg, fz, prefix, suffix, seg, bg_pidx, te, ubmax, ufz, probes, emis, ra, rb, emax,
                    c_m, c_f, c_s, scratch_m, scratch_f, scratch_s, rem_head, rem_off, rem_pos, alive_dom, cand_act,
                    cand_d, par_need, st_dom_a, st_dom_b, st_dom_c, work,
                )
                if _work_exhausted(work):
                    return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
            count += 1
        # A kept child may be dominated by one kept after it (later in the order).
        _debit(work, 9, 128, count + 1, samples * (states + founders + bins + 1) + width + 1)
        if _work_exhausted(work):
            return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
        remove = np.zeros(count, np.bool_)
        for x in range(count):
            px = par[kept_i[x]]
            for y in range(x + 1, count):
                verdict = -1
                if par[kept_i[y]] == px:
                    _debit(work, 8, 128, samples, sp_bound_cost)
                    if _work_exhausted(work):
                        return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
                    safety = _safety(kept_lt[x], kept_lt[y], 0.0)
                    up, low = _same_parent_bounds(
                        kept_m[x],
                        kept_f[x],
                        kept_s[x],
                        kept_lt[x],
                        kept_m[y],
                        kept_f[y],
                        kept_s[y],
                        kept_lt[y],
                        bins,
                        p_max[px],
                        p_hi[px],
                        p_lo[px],
                        p_arg[px],
                        front_n[px],
                        bg,
                        prefix,
                        suffix,
                        probes,
                        penalty,
                        dom_tol + safety,
                    )
                    if low > dom_tol + safety:
                        continue
                    if up <= dom_tol - safety:
                        verdict = 1
                if verdict == 1:
                    remove[x] = True
                    break
                _debit(work, 8, 128, samples, states + 1)
                if _work_exhausted(work):
                    return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
                if _dominance(kept_n[x], kept_t[x], kept_n[y], kept_t[y], dom_tol):
                    remove[x] = True
                    break
        survivors = count - int(remove.sum())
        hp = np.empty(survivors, np.int64)
        hc = np.empty(survivors, np.int64)
        w = 0
        for x in range(count):
            if remove[x]:
                continue
            if w != x:
                kept_n[w] = kept_n[x]
                kept_c[w] = kept_c[x]
            hp[w] = par[kept_i[x]]
            hc[w] = cho[kept_i[x]]
            w += 1
        # The survivors become the frontier; the former frontier's buffers hold the next unit's
        # kept paths.
        front_n, kept_n = kept_n, front_n
        front_c, kept_c = kept_c, front_c
        parents = survivors
        step = u - unit0
        need = history_off[step] + survivors
        if need > len(history_par):
            size = max(need, 2 * len(history_par))
            grown_par = np.empty(size, np.int64)
            grown_cho = np.empty(size, np.int64)
            grown_par[: history_off[step]] = history_par[: history_off[step]]
            grown_cho[: history_off[step]] = history_cho[: history_off[step]]
            history_par, history_cho = grown_par, grown_cho
        history_par[history_off[step] : need] = hp
        history_cho[history_off[step] : need] = hc
        history_off[step + 1] = need
        if survivors > max_frontier:
            max_frontier = survivors
    _debit(work, 9, 128, samples, states, parents)
    _debit(work, 9, 128, width + 1)
    if _work_exhausted(work):
        return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0, 0
    best = -1
    best_value = -np.inf
    for x in range(parents):
        value = _join(front_n[x], front_c[x], end)
        if value > best_value:
            best_value = value
            best = x
    if best_value < lower - margin:
        return INFEASIBLE, best_value, path, max_frontier, truncated
    index = best
    for step in range(width - 1, -1, -1):
        path[step] = history_cho[history_off[step] + index]
        index = history_par[history_off[step] + index]
    return OK, best_value, path, max_frontier, truncated


def _window_dp_core(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    penalty,
    start_n,
    start_c,
    unit0,
    end,
    upper,
    lower,
    margin,
    dom_tol,
    backstop,
    store_limit,
    fz,
    bg,
    prefixes,
    suffixes,
    segs,
    work,
    dom_bytes,
):
    """Python entry normalizing ``emissions`` to read-only views for ``_window_dp_core_ro``."""
    result = _window_dp_core_ro(
        _ro_f64_list(emissions), cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c,
        np.int64(unit0), end, upper, lower, margin, dom_tol, np.int64(backstop), store_limit, fz, bg,
        prefixes, suffixes, segs, work, np.int64(dom_bytes),
    )
    _check_work(work)
    return result


@kernel(overloads=overloads_for(__name__, "window_dp"), cache=True, nogil=True)
def _window_dp_ro(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    penalty,
    start_n,
    start_c,
    unit0,
    end,
    upper,
    lower,
    margin,
    dom_tol,
    backstop,
    store_limit,
    fz,
    bg,
    prefixes,
    suffixes,
    segs,
    work,
):
    """Exact maximum of H over f's rows on units unit0.. from one partial path (delegates to ``_window_dp_core_ro``)."""
    if backstop > HYBRID_FRONTIER:
        raise InputError("window_dp backstop exceeds HYBRID_FRONTIER")
    return _window_dp_core_ro(
        emissions, cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c, np.int64(unit0),
        end, upper, lower, margin, dom_tol, np.int64(backstop), store_limit, fz, bg, prefixes, suffixes, segs, work,
        np.int64(DOMINANCE_CACHE_BYTES),
    )


def window_dp(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    penalty,
    start_n,
    start_c,
    unit0,
    end,
    upper,
    lower,
    margin,
    dom_tol,
    backstop,
    store_limit,
    fz,
    bg,
    prefixes,
    suffixes,
    segs,
    work,
):
    """Exact maximum of H over f's rows on units unit0.. from one partial path (normalises ``emissions`` to ``:ro``)."""
    result = _window_dp_ro(
        _ro_f64_list(emissions), cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c,
        np.int64(unit0), end, upper, lower, margin, dom_tol, np.int64(backstop), store_limit, fz, bg,
        prefixes, suffixes, segs, work,
    )
    _check_work(work)
    return result


window_dp.kernel_declaration = _window_dp_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "path_value"), cache=True, nogil=True)
def _path_value_ro(emissions, cols, focal, rows, first, second, penalty, start_n, start_c, end):
    """H of one complete path, in the dynamic programme's arithmetic.

    O(N B Q) time for B total window bins.
    """
    samples, states = start_n.shape
    n = start_n.copy()
    c = start_c.copy()
    out_n = np.empty((samples, states))
    out_c = np.empty(samples)
    for u in range(len(emissions)):
        _extend(n, c, emissions[u], cols[u], focal, rows[u], first, second, penalty, out_n, out_c)
        n[:] = out_n
        c[:] = out_c
    return _join(n, c, end)


def path_value(emissions, cols, focal, rows, first, second, penalty, start_n, start_c, end):
    """H of one complete path, in the dynamic programme's arithmetic (normalises ``emissions`` to ``:ro``)."""
    return _path_value_ro(_ro_f64_list(emissions), cols, focal, rows, first, second, penalty, start_n, start_c, end)


path_value.kernel_declaration = _path_value_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "_closed_start"), cache=True, nogil=True)
def _closed_start(start, penalty):
    """The closed normalised start message (maximum 0, entries >= -penalty) and the per-sample maxima subtracted.

    O(N Q) time.
    """
    samples, states = start.shape
    out = np.empty((samples, states))
    top = np.empty(samples)
    for s in range(samples):
        m = row_max(start[s])
        top[s] = m
        for z in range(states):
            out[s, z] = max(start[s, z] - m, -penalty)
    return out, top


@kernel(overloads=overloads_for(__name__, "_closed_end"), cache=True, nogil=True)
def _closed_end(end, penalty):
    """The closed end message: per sample max(end - max(end), -penalty). O(N Q) time."""
    return _closed_start(end, penalty)[0]


@kernel(overloads=overloads_for(__name__, "_restrict_unit"), cache=True, nogil=True)
def _restrict_unit(cands, offsets, u, rows):
    """cands / offsets with unit u's alphabet replaced by rows.

    O(C) time for C candidate rows over the window.
    """
    units = len(offsets) - 1
    delta = len(rows) - (offsets[u + 1] - offsets[u])
    offsets2 = offsets.copy()
    for v in range(u + 1, units + 1):
        offsets2[v] = offsets[v] + delta
    cands2 = np.empty(offsets2[units], np.int64)
    cands2[: offsets[u]] = cands[: offsets[u]]
    cands2[offsets[u] : offsets2[u + 1]] = rows
    cands2[offsets2[u + 1] :] = cands[offsets[u + 1] :]
    return cands2, offsets2


@kernel(overloads=overloads_for(__name__, "_restricted_programme"), cache=True, nogil=True)
def _restricted_programme_ro(
    emissions,
    cols,
    focal,
    incumbent,
    first,
    second,
    penalty,
    end,
    alphabet,
    alphabet_offsets,
    prefix_n,
    prefix_c,
    unit0,
    upper,
    target,
    backstop,
    store_limit,
    fz,
    bg,
    prefixes,
    suffixes,
    segs,
    work,
):
    """Canonical reachability under box bounds. One window_dp, O(W N (F^2 R (Q (b+1)+b K+b^2)+F Q b^2))."""
    _charge_window(work, np.int64(14), emissions, cols, alphabet_offsets)
    if _work_exhausted(work):
        return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0
    status, found, tail, reached, _ = _window_dp_ro(
        emissions,
        cols,
        alphabet,
        alphabet_offsets,
        focal,
        incumbent,
        first,
        second,
        penalty,
        prefix_n.copy(),
        prefix_c.copy(),
        np.int64(unit0),
        end,
        upper,
        target,
        PROGRAMME_RELATIVE_MARGIN * max(1.0, abs(target)),
        0.0,
        np.int64(backstop),
        store_limit,
        fz,
        bg,
        prefixes,
        suffixes,
        segs,
        work,
    )
    if _work_exhausted(work):
        return WORK_LIMIT, -np.inf, np.empty(0, np.int64), 0
    return status, found, tail, reached


def _restricted_programme(
    emissions,
    cols,
    focal,
    incumbent,
    first,
    second,
    penalty,
    end,
    alphabet,
    alphabet_offsets,
    prefix_n,
    prefix_c,
    unit0,
    upper,
    target,
    backstop,
    store_limit,
    fz,
    bg,
    prefixes,
    suffixes,
    segs,
    work,
):
    """Python entry normalizing ``emissions`` to read-only views for ``_restricted_programme_ro``."""
    result = _restricted_programme_ro(
        _ro_f64_list(emissions), cols, focal, incumbent, first, second, penalty, end, alphabet, alphabet_offsets,
        prefix_n, prefix_c, np.int64(unit0), upper, target, np.int64(backstop), store_limit, fz, bg,
        prefixes, suffixes, segs, work,
    )
    _check_work(work)
    return result


_restricted_programme.kernel_declaration = _restricted_programme_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "_canonical_restricted"), cache=True, nogil=True)
def _canonical_restricted_ro(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    penalty,
    start_n,
    start_c,
    end,
    upper,
    path,
    target,
    backstop,
    store_limit,
    fz,
    bg,
    prefixes,
    suffixes,
    segs,
    work,
):
    """First path reaching target in incumbent-first content order.

    Box bounds skip impossible rows; restricted programmes binary-search remaining rows using each probe's
    witness path to shrink the upper bracket. At most W * (1 + ceil(log2 R)) programmes; each uses the same
    bounded frontier. The row advance costs O(N b Q), and bound tests O(N R (b K+b^2)) per unit.
    """
    _charge_window(work, np.int64(12), emissions, cols, offsets)
    if _work_exhausted(work):
        return WORK_LIMIT, path.copy(), 0, 0
    units = len(emissions)
    samples, states = start_n.shape
    founders = len(fz)
    best = path.copy()
    prefix_n = start_n.copy()
    prefix_c = start_c.copy()
    out_n = np.empty_like(prefix_n)
    out_c = np.empty_like(prefix_c)
    lazy_m = np.empty(samples)
    lazy_f = np.empty((samples, founders))
    row_a = np.empty(founders, np.int64)
    row_b = np.empty(founders, np.int64)
    # Local empty writeable placeholders share _child's single overload (globals NO_FLOOR* compile as :ro).
    no_floor = np.empty(0)
    no_floor2 = np.empty((0, 0))
    fixing = 0
    frontier = 0
    max_probes = int(work[WINDOW_FIX_CAP]) if len(work) > WINDOW_FIX_CAP else 0
    for u in range(units):
        skip_below = (
            target
            - PROGRAMME_RELATIVE_MARGIN * max(1.0, abs(target))
            - CANONICAL_SKIP_ABSOLUTE_MARGIN
            - CANONICAL_SKIP_RELATIVE_MARGIN * abs(target)
        )
        held = incumbent[u]
        count = offsets[u + 1] - offsets[u]
        emis = emissions[u]
        bins = emis.shape[2]
        unext = upper[u + 1]
        prefix, suffix, seg = prefixes[u], suffixes[u], segs[u]
        linear_bg = bins > 1 and seg.shape[0] == 0
        bg_pidx = np.empty(len(bg) if linear_bg else 0, np.int64)
        if linear_bg:
            for bi in range(len(bg)):
                zb = bg[bi]
                bg_pidx[bi] = pair_index(cols[u, first[zb]], cols[u, second[zb]])
        lazy_s = np.empty((samples, bins))
        te, ubmax, _ = _unit_bounds(unext, bg, suffix, bins, np.bool_(False))
        pm, pbv, tpv, a0 = (
            np.empty(samples), np.empty((samples, bins)), np.empty(samples), np.empty((samples, founders))
        )
        _parent(
            prefix_n, bg, fz, prefix, unext, penalty, pm, pbv, tpv,
            np.empty(samples), np.empty(samples), np.empty(samples, np.int64), a0, np.empty((0, states)),
        )
        ufz = _focal_values(unext, fz)
        tests = np.empty(count + 1, np.int64)
        n_tests = 0
        for position in range(count + 1):
            if position == 0:
                r = held
            else:
                r = cands[offsets[u] + position - 1]
                if r == held:
                    continue
            if r == best[u]:
                break
            _row_pairs(r, cols[u], focal, first, second, fz, row_a, row_b)
            if linear_bg:
                _, bound = _child_range_linear(
                    prefix_n,
                    prefix_c,
                    pm,
                    pbv,
                    tpv,
                    a0,
                    bg,
                    bg_pidx,
                    te,
                    ubmax,
                    ufz,
                    emis,
                    row_a,
                    row_b,
                    penalty,
                    lazy_m,
                    lazy_f,
                    lazy_s,
                    no_floor,
                    no_floor2,
                    no_floor2,
                    no_floor2,
                    no_floor,
                    no_floor,
                    no_floor,
                    no_floor,
                    no_floor,
                    np.int64(0),
                    np.int64(samples),
                )
            else:
                _, bound = _child(
                    prefix_c,
                    pm,
                    pbv,
                    tpv,
                    a0,
                    seg,
                    te,
                    ubmax,
                    ufz,
                    emis,
                    row_a,
                    row_b,
                    penalty,
                    lazy_m,
                    lazy_f,
                    lazy_s,
                    no_floor,
                    no_floor2,
                    no_floor2,
                    no_floor2,
                    no_floor,
                    no_floor,
                    no_floor,
                    no_floor,
                    no_floor,
                )
            if bound < skip_below:
                continue
            tests[n_tests] = r
            n_tests += 1
        lo = 0
        hi = n_tests
        first_probe = n_tests > 1
        unit_probes = 0
        while lo < hi:
            if max_probes > 0 and unit_probes >= max_probes:
                break
            if max_probes > 0 and unit_probes == 0 and tests[0] == held:
                mid = 0
            else:
                mid = hi - 1 if first_probe else (lo + hi) // 2
            first_probe = False
            unit_probes += 1
            if mid == lo:
                r = tests[lo]
                _extend(prefix_n, prefix_c, emis, cols[u], focal, r, first, second, penalty, out_n, out_c)
                fixing += 1
                status, found, tail, reached = _restricted_programme_ro(
                    emissions,
                    cols,
                    focal,
                    incumbent,
                    first,
                    second,
                    penalty,
                    end,
                    cands,
                    offsets,
                    out_n,
                    out_c,
                    np.int64(u + 1),
                    upper,
                    target,
                    np.int64(backstop),
                    store_limit,
                    fz,
                    bg,
                    prefixes,
                    suffixes,
                    segs,
                    work,
                )
                if _work_exhausted(work):
                    return WORK_LIMIT, path.copy(), 0, 0
                if status == BACKSTOP:
                    return BACKSTOP, best, fixing, reached
                if reached > frontier:
                    frontier = reached
                if status == OK and found >= target:
                    best[u] = r
                    best[u + 1 :] = tail
                    hi = lo
                else:
                    lo = lo + 1
            else:
                cands2, offsets2 = _restrict_unit(cands, offsets, u, tests[lo : mid + 1])
                fixing += 1
                status, found, tail, reached = _restricted_programme_ro(
                    emissions,
                    cols,
                    focal,
                    incumbent,
                    first,
                    second,
                    penalty,
                    end,
                    cands2,
                    offsets2,
                    prefix_n,
                    prefix_c,
                    np.int64(u),
                    upper,
                    target,
                    np.int64(backstop),
                    store_limit,
                    fz,
                    bg,
                    prefixes,
                    suffixes,
                    segs,
                    work,
                )
                if _work_exhausted(work):
                    return WORK_LIMIT, path.copy(), 0, 0
                if status == BACKSTOP:
                    return BACKSTOP, best, fixing, reached
                if reached > frontier:
                    frontier = reached
                if status == OK and found >= target:
                    best[u:] = tail
                    win_r = tail[0]
                    w_idx = mid
                    for idx in range(lo, mid + 1):
                        if tests[idx] == win_r:
                            w_idx = idx
                            break
                    hi = w_idx
                else:
                    lo = mid + 1
        _extend(prefix_n, prefix_c, emis, cols[u], focal, best[u], first, second, penalty, out_n, out_c)
        prefix_n[:] = out_n
        prefix_c[:] = out_c
    return OK, best, fixing, frontier


def _canonical_restricted(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    penalty,
    start_n,
    start_c,
    end,
    upper,
    path,
    target,
    backstop,
    store_limit,
    fz,
    bg,
    prefixes,
    suffixes,
    segs,
    work,
):
    """Python entry normalizing ``emissions`` to read-only views for ``_canonical_restricted_ro``."""
    result = _canonical_restricted_ro(
        _ro_f64_list(emissions), cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c,
        end, upper, path, target, np.int64(backstop), store_limit, fz, bg, prefixes, suffixes, segs, work,
    )
    _check_work(work)
    return result


_canonical_restricted.kernel_declaration = _canonical_restricted_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _active_incumbent_scale(emissions, cols, start_n, start_c, end, incumbent_value):
    """incumbent_value excluding path-independent offsets of samples with all-zero active emissions in the window.

    Scans only active pairs (diagonal or touching a current panel row in ``cols``) so coarse emissions
    gathered by ``_gather_macro_active_ro`` never have uninitialized off-panel x off-panel slots read.
    """
    samples, states = start_n.shape
    units = len(emissions)
    founders = cols.shape[1]
    sample_active = np.zeros(samples, np.bool_)
    n_inactive = samples
    for u in range(units):
        if n_inactive == 0:
            break
        e = emissions[u]
        pairs = e.shape[1]
        bins = e.shape[2]
        n_rows = np.int64(np.sqrt(np.float64(2 * pairs)))
        while (n_rows + 1) * (n_rows + 2) // 2 <= pairs:
            n_rows += 1
        while n_rows * (n_rows + 1) // 2 > pairs:
            n_rows -= 1
        in_col = np.zeros(n_rows, np.bool_)
        for f in range(founders):
            idx = cols[u, f]
            if 0 <= idx < n_rows:
                in_col[idx] = True
        n_act = 0
        for b_idx in range(n_rows):
            if in_col[b_idx]:
                n_act += b_idx + 1
            else:
                for a_idx in range(b_idx + 1):
                    if a_idx == b_idx or in_col[a_idx]:
                        n_act += 1
        act_pidx = np.empty(n_act, np.int64)
        k_act = 0
        p = 0
        for b_idx in range(n_rows):
            b_in = in_col[b_idx]
            for a_idx in range(b_idx + 1):
                if a_idx == b_idx or b_in or in_col[a_idx]:
                    act_pidx[k_act] = p
                    k_act += 1
                p += 1
        for s in range(samples):
            if sample_active[s]:
                continue
            found = False
            for k_i in range(n_act):
                dp = act_pidx[k_i]
                for t in range(bins):
                    if e[s, dp, t] != 0.0:
                        found = True
                        break
                if found:
                    break
            if found:
                sample_active[s] = True
                n_inactive -= 1
    inactive = 0.0
    for s in range(samples):
        if not sample_active[s]:
            m = start_n[s, 0] + end[s, 0]
            for z in range(1, states):
                v = start_n[s, z] + end[s, z]
                if v > m:
                    m = v
            inactive += start_c[s] + m
    return incumbent_value - inactive


@kernel(overloads=(), cache=True, nogil=True)
def _seeded_fallback(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    fz,
    bg,
    penalty,
    start_n,
    start_c,
    end,
    upper,
    incumbent_value,
    tol,
    work,
):
    """Shared seeded-search fallback after frontier overflow in solve_focal and solve_template_stage2 (inlined)."""
    units = len(emissions)
    samples, states = start_n.shape
    total_bins = 0
    max_rows = 0
    # Non-literal bool initialisation prevents Numba pass-1 typing search_emissions with Literal[bool](False).
    reversed_order = units < 0
    for u in range(units):
        total_bins += emissions[u].shape[2]
        max_rows = max(max_rows, offsets[u + 1] - offsets[u])
        if offsets[u + 1] - offsets[u] > 1:
            reversed_order = cands[offsets[u]] > cands[offsets[u + 1] - 1]
    seeds = samples + 1
    seed_levels = 1
    seed_pow = 2
    while seed_pow < seeds:
        seed_levels += 1
        seed_pow *= 2
    seed_cap = seeds if seeds < SEED_DEBIT_CAP else SEED_DEBIT_CAP
    starts = 1 + SEED_STARTS + INTERVAL_SEED_STARTS
    linear_ss = total_bins > _RUNS_MAX_BINS
    bin_term = states if linear_ss else (len(fz) + total_bins + 1)
    _debit(work, 15, 128, samples, total_bins + units + 1, states + max_rows * len(fz) + 1)
    if not linear_ss:
        _debit(work, 15, 128, samples, total_bins, total_bins, states + 1)
    _debit(work, 15, 128, samples, max_rows, total_bins, bin_term)
    _debit(work, 15, 128, seeds, seed_levels + 1, units)
    _debit(work, 15, 128, samples, units, units, total_bins)
    _debit(work, 15, 128, samples, seed_cap, units, total_bins * bin_term + units * len(fz))
    _debit(work, 15, 128, INTERVAL_SEED_STARTS + SEED_STARTS + 1, seeds, units, units * (units + 1))
    _debit(
        work,
        15,
        128,
        starts,
        LOCAL_ITERATIONS,
        samples,
        (max_rows + 1) * total_bins * bin_term + units * total_bins,
    )
    _debit(work, 15, 128, starts, LOCAL_ITERATIONS, len(cands) + 1, units)
    _debit(work, 15, 128, samples, total_bins, states + 1)
    if _work_exhausted(work):
        return WORK_LIMIT, incumbent.copy(), 0
    whole = start_n + start_c.reshape((len(start_c), 1))
    best, _, stats = seeded_search._search_emissions_kernel(
        emissions,
        cols,
        cands,
        offsets,
        focal,
        incumbent,
        first,
        second,
        fz,
        bg,
        penalty,
        whole,
        end,
        upper,
        tol,
        np.bool_(reversed_order),
        np.int64(seeded_search._SEARCH_EMISSIONS_BUDGET_BYTES),
    )
    exact = _path_value_ro(emissions, cols, focal, best, first, second, penalty, start_n, start_c, end)
    status = CHANGED if exact > incumbent_value + tol else UNCHANGED
    return status, best, stats[7]


# ------------------------------------------------------------------ two-stage template solve (shared sweep 0)
# solve_template split where the content-order convention first enters (a fit's two searches share stage 1 of every
# sweep-0 template: SweepEngine._shared_sweep0). Stage 1 (convention-free): the window-shared tables, and per focal
# the box certificate and frontier programme (window_dp). Stage 2 (per convention): canonical fixing and seeded search
# on frontier overflow, reusing stage 1's work account without debiting tables or box bounds again.
S1_CERTIFIED, S1_UNCHANGED, S1_LOST, S1_CANONICAL, S1_LIMIT = 0, 1, 2, 3, 4


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _template_axes(sizes, founders, reverse):
    """Build flattened candidate offsets/alphabet and unordered founder-pair index arrays."""
    units = len(sizes)
    offsets = np.zeros(units + 1, np.int64)
    for u in range(units):
        offsets[u + 1] = offsets[u] + sizes[u]
    cands = np.empty(offsets[units], np.int64)
    for u in range(units):
        for r in range(sizes[u]):
            cands[offsets[u] + r] = sizes[u] - 1 - r if reverse else r
    states = founders * (founders + 1) // 2
    first = np.empty(states, np.int64)
    second = np.empty(states, np.int64)
    q = 0
    for a in range(founders):
        for b in range(a, founders):
            first[q], second[q] = a, b
            q += 1
    return offsets, cands, first, second


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _empty_template_results(n, units):
    """Allocate the zero-initialised 7-tuple returned by solve_template and solve_template_stage2."""
    return (
        np.zeros(n, np.int64),
        np.zeros((n, units), np.int64),
        np.zeros(n, np.bool_),
        np.zeros(n, np.bool_),
        np.zeros(n, np.int64),
        np.zeros(n, np.int64),
        np.zeros(n, np.int64),
    )


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _charge_shared_init(work, emissions, cols, sizes):
    shared = len(work) > WINDOW_SHARED + 1
    _charge_window(work, np.int64(0), emissions, cols, sizes)
    if shared:
        work[WINDOW_SHARED] = work[4]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _charge_shared_incumbent(work, emissions, cols, offsets):
    shared = len(work) > WINDOW_SHARED + 1
    _charge_window(work, np.int64(13), emissions, cols, offsets)
    if shared:
        work[WINDOW_SHARED + 1] = work[17]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _focal_setup(emissions, cols, cands, offsets, focal, first, second, penalty, end, tables):
    """Build one focal founder's layout, unit tables, and suffix box bounds."""
    units = len(emissions)
    fz, bg = _focal_layout(focal, first, second)
    prefixes, suffixes, segs = List(), List(), List()
    for u in range(units):
        P, T, best, bx, by, mx, my = tables[u]
        prefix, suffix, seg = _unit_tables(P, T, best, bx, by, mx, my, focal, bg)
        prefixes.append(prefix)
        suffixes.append(suffix)
        segs.append(seg)
    upper = _window_box_ro(
        emissions, cols, cands, offsets, focal, first, second, penalty, end, fz, bg, prefixes, suffixes, segs
    )
    return fz, bg, prefixes, suffixes, segs, upper


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _focal_scales(emissions, cols, start_n, start_c, end, incumbent_value):
    """Return ``(scale_mag, tol, certificate)`` for one window problem."""
    scale_mag = max(1.0, abs(_active_incumbent_scale(emissions, cols, start_n, start_c, end, incumbent_value)))
    tol = CANONICAL_TOL + PROGRAMME_RELATIVE_MARGIN * scale_mag
    certificate = incumbent_value + tol - BOX_ARITHMETIC_MARGIN * scale_mag
    return scale_mag, tol, certificate


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _focal_stage1_eval(
    emissions, cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c, end, upper,
    incumbent_value, scale_mag, tol, certificate, store_limit, fz, bg, prefixes, suffixes, segs, work,
):
    """Convention-free box certificate and frontier-64 programme: ``(S1_*, value, path, reached)``."""
    if _join(start_n, start_c, upper[0]) <= certificate:
        return S1_CERTIFIED, 0.0, np.empty(0, np.int64), 0
    # Keep the exact second work-account debit that solve_focal_reference charged on entry.
    _charge_window(work, np.int64(1), emissions, cols, offsets)
    if _work_exhausted(work):
        return S1_LOST, 0.0, np.empty(0, np.int64), 0
    margin = tol + (len(emissions) + 1) * DOMINANCE_TOLERANCE + PROGRAMME_RELATIVE_MARGIN * scale_mag
    status, found, path, reached, _ = _window_dp_ro(
        emissions, cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c, np.int64(0), end,
        upper, incumbent_value, margin, DOMINANCE_TOLERANCE, np.int64(HYBRID_FRONTIER), store_limit, fz, bg,
        prefixes, suffixes, segs, work,
    )
    if _work_exhausted(work):
        return S1_LOST, 0.0, np.empty(0, np.int64), 0
    if status == BACKSTOP:
        return S1_LIMIT, found, path, reached
    if status != OK:
        return S1_LOST, found, path, reached
    if incumbent_value >= found - tol:
        return S1_UNCHANGED, found, path, reached
    return S1_CANONICAL, found, path, reached


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _focal_stage2_eval(
    emissions, cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c, end, upper,
    incumbent_value, tol, store_limit, fz, bg, prefixes, suffixes, segs, work, s1_code, found, path, reached_most,
):
    """Convention-dependent canonical fixing and seeded fallback on overflow: ``(status, rows, frontier, fixed, tied)``."""
    fixed = 0
    have_dp_opt = False
    dp_best = path
    if s1_code == S1_CANONICAL:
        st, chosen, fixed, reached = _canonical_restricted_ro(
            emissions, cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c, end,
            upper, path, found - tol, np.int64(HYBRID_FRONTIER), store_limit, fz, bg, prefixes, suffixes, segs, work,
        )
        if _work_exhausted(work):
            return WORK_LIMIT, incumbent.copy(), reached_most, fixed, 0
        if reached > reached_most:
            reached_most = reached
        if st != BACKSTOP:
            changed = False
            for u in range(len(emissions)):
                if chosen[u] != incumbent[u]:
                    changed = True
            return (CHANGED if changed else UNCHANGED), chosen, reached_most, fixed, 0
        # D07-08: stage-2 frontier overflow must not discard the already-certified exact stage-1 DP optimum.
        # Retain whichever of chosen (partial canonical improvement) or stage-1 path satisfies the optimum band.
        have_dp_opt = True
        dp_best = chosen
    s_status, seeded, s_tied = _seeded_fallback(
        emissions, cols, cands, offsets, focal, incumbent, first, second, fz, bg, penalty,
        start_n, start_c, end, upper, incumbent_value, tol, work,
    )
    if _work_exhausted(work):
        return WORK_LIMIT, incumbent.copy(), reached_most, fixed, 0
    if have_dp_opt:
        val_dp = _path_value_ro(emissions, cols, focal, dp_best, first, second, penalty, start_n, start_c, end)
        val_path = _path_value_ro(emissions, cols, focal, path, first, second, penalty, start_n, start_c, end)
        if val_path > val_dp + tol or (val_dp < found - tol and val_path >= val_dp):
            dp_best = path
            val_dp = val_path
        val_seeded = _path_value_ro(emissions, cols, focal, seeded, first, second, penalty, start_n, start_c, end)
        units = len(emissions)
        reversed_order = units < 0
        for u in range(units):
            if offsets[u + 1] - offsets[u] > 1:
                reversed_order = cands[offsets[u]] > cands[offsets[u + 1] - 1]
        use_seeded = (val_seeded > val_dp + tol) or (
            val_seeded >= val_dp - tol
            and val_seeded > incumbent_value + tol
            and seeded_search.before(seeded, dp_best, incumbent, reversed_order)
        )
        if not use_seeded and val_dp > incumbent_value + tol:
            changed = False
            for u in range(units):
                if dp_best[u] != incumbent[u]:
                    changed = True
            out_tied = s_tied if s_tied >= 2 else np.int64(2)
            return (CHANGED if changed else UNCHANGED), dp_best, reached_most, fixed, out_tied
    return s_status, seeded, reached_most, fixed, s_tied


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _solve_focal_with_scales(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    penalty,
    start_n,
    start_c,
    end,
    incumbent_value,
    scale_mag,
    tol,
    certificate,
    tables,
    store_limit,
    work,
):
    _charge_window(work, np.int64(1), emissions, cols, offsets)
    if _work_exhausted(work):
        return WORK_LIMIT, incumbent.copy(), False, False, 0, 0, 0
    fz, bg, prefixes, suffixes, segs, upper = _focal_setup(
        emissions, cols, cands, offsets, focal, first, second, penalty, end, tables
    )
    s1_code, found, path, reached = _focal_stage1_eval(
        emissions, cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c, end, upper,
        incumbent_value, scale_mag, tol, certificate, store_limit, fz, bg, prefixes, suffixes, segs, work,
    )
    if _work_exhausted(work):
        return WORK_LIMIT, incumbent.copy(), False, False, 0, 0, 0
    if s1_code == S1_CERTIFIED:
        return UNCHANGED, incumbent.copy(), True, False, 0, 0, 0
    if s1_code == S1_LOST:
        return LOST, incumbent.copy(), False, True, reached, 0, 0
    if s1_code == S1_UNCHANGED:
        return UNCHANGED, incumbent.copy(), False, True, reached, 0, 0
    st, chosen, frontier, fixing, tied = _focal_stage2_eval(
        emissions, cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c, end, upper,
        incumbent_value, tol, store_limit, fz, bg, prefixes, suffixes, segs, work, s1_code, found, path, reached,
    )
    if _work_exhausted(work):
        return WORK_LIMIT, incumbent.copy(), False, False, 0, 0, 0
    return st, chosen, False, True, frontier, fixing, tied


@kernel(overloads=overloads_for(__name__, "solve_focal"), cache=True, nogil=True)
def _solve_focal_ro(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    penalty,
    start_n,
    start_c,
    end,
    incumbent_value,
    tables,
    store_limit,
    work,
):
    """Box certificate, frontier-64 exact attempt, heuristic seeded answer on overflow."""
    scale_mag, tol, certificate = _focal_scales(emissions, cols, start_n, start_c, end, incumbent_value)
    return _solve_focal_with_scales(
        emissions, cols, cands, offsets, focal, incumbent, first, second, penalty, start_n, start_c, end,
        incumbent_value, scale_mag, tol, certificate, tables, store_limit, work,
    )


def solve_focal(
    emissions,
    cols,
    cands,
    offsets,
    focal,
    incumbent,
    first,
    second,
    penalty,
    start_n,
    start_c,
    end,
    incumbent_value,
    tables,
    store_limit,
    work,
):
    """Box certificate, frontier-64 exact attempt, heuristic seeded answer on overflow.

    The seeded offer is rescored by ordinary H and carries no optimality certificate. Preparation is
    O(N B (Q+R K)); seeded search is polynomial in its declared domains (seeded_search.search); ordinary H
    rescoring is O(N B Q). Returns ``(status, rows, box, dp, frontier, fixing, seeded_order)``.
    """
    result = _solve_focal_ro(
        _ro_f64_list(emissions), cols, cands, offsets, focal, incumbent, first, second, penalty,
        start_n, start_c, end, incumbent_value, tables, store_limit, work,
    )
    _check_work(work)
    return result


solve_focal.kernel_declaration = _solve_focal_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "solve_template"), cache=True, nogil=True)
def _solve_template_ro(
    emissions, cols, sizes, focals, penalty, start, end, store_limit, reverse, work,
    seeded_only,
):
    """Every listed focal founder's problem of one window (shared read-only emissions and flanks)."""
    end = _closed_end(end, penalty)
    _charge_shared_init(work, emissions, cols, sizes)
    units = len(emissions)
    offsets, cands, first, second = _template_axes(sizes, cols.shape[1], reverse)
    n = len(focals)
    status, rows, box, dp, frontier, fixing, tied = _empty_template_results(n, units)
    if n == 0 or _work_exhausted(work):
        return status, rows, box, dp, frontier, fixing, tied
    start_n, start_c = _closed_start(start, penalty)
    k0 = focals[0]
    _charge_shared_incumbent(work, emissions, cols, offsets)
    if _work_exhausted(work):
        return status, rows, box, dp, frontier, fixing, tied
    incumbent_value = _path_value_ro(
        emissions, cols, k0, np.ascontiguousarray(cols[:, k0]), first, second, penalty, start_n, start_c, end
    )
    scale_mag, tol, certificate = _focal_scales(emissions, cols, start_n, start_c, end, incumbent_value)
    tables = List()
    for u in range(units):
        tables.append(_state_tables_ro(emissions[u], cols[u], first, second))
    for i in range(n):
        k = focals[i]
        incumbent = np.ascontiguousarray(cols[:, k])
        if seeded_only:
            # Same pair-state order, closed flanks, tolerances, score and
            # work charges as ordinary frontier overflow.
            _charge_window(work, np.int64(1), emissions, cols, offsets)
            if _work_exhausted(work):
                return status, rows, box, dp, frontier, fixing, tied
            fz, bg, _, _, _, upper = _focal_setup(
                emissions, cols, cands, offsets, k, first, second, penalty, end, tables
            )
            st, r, tie = _seeded_fallback(
                emissions, cols, cands, offsets, k, incumbent, first, second, fz, bg, penalty,
                start_n, start_c, end, upper, incumbent_value, tol, work,
            )
            if _work_exhausted(work):
                return status, rows, box, dp, frontier, fixing, tied
            bx, used, fr, fx = False, False, 0, 0
        else:
            st, r, bx, used, fr, fx, tie = _solve_focal_with_scales(
                emissions, cols, cands, offsets, k, incumbent, first, second, penalty,
                start_n, start_c, end, incumbent_value, scale_mag, tol, certificate, tables, store_limit, work,
            )
            if _work_exhausted(work):
                return status, rows, box, dp, frontier, fixing, tied
        status[i], rows[i], box[i], dp[i], frontier[i], fixing[i], tied[i] = st, r, bx, used, fr, fx, tie
    return status, rows, box, dp, frontier, fixing, tied


def solve_template(
    emissions, cols, sizes, focals, penalty, start, end, store_limit, reverse, work, *, seeded_only=False,
):
    """Every listed focal founder's problem of one window (shared emissions and flanks).

    Returns per focal ``(status, rows, box_certified, dp, frontier, fixing_dps, seeded_order)`` as arrays.
    Both flanks are closed under the Potts switch penalty (_closed_start / _closed_end; proposals only).
    O(K) focal calls sharing O(N W Q b^2) tables; the template account bounds admitted work.
    """
    result = _solve_template_ro(
        _ro_f64_list(emissions), cols, sizes, focals, penalty, start, end, store_limit, reverse, work, seeded_only,
    )
    _check_work(work)
    return result


solve_template.kernel_declaration = _solve_template_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "solve_template_stage1"), cache=True, nogil=True)
def _solve_template_stage1_ro(emissions, cols, sizes, focals, penalty, start, end, store_limit, work):
    """Per focal: (code S1_*, programme value, programme path, frontier) of the convention-free stage."""
    end = _closed_end(end, penalty)
    _charge_shared_init(work, emissions, cols, sizes)
    units = len(emissions)
    offsets, cands, first, second = _template_axes(sizes, cols.shape[1], np.bool_(False))
    n = len(focals)
    code = np.zeros(n, np.int64)
    value = np.zeros(n)
    paths = np.zeros((n, units), np.int64)
    frontier = np.zeros(n, np.int64)
    if n == 0 or _work_exhausted(work):
        return code, value, paths, frontier
    start_n, start_c = _closed_start(start, penalty)
    k0 = focals[0]
    _charge_shared_incumbent(work, emissions, cols, offsets)
    if _work_exhausted(work):
        return code, value, paths, frontier
    incumbent_value = _path_value_ro(
        emissions, cols, k0, np.ascontiguousarray(cols[:, k0]), first, second, penalty, start_n, start_c, end
    )
    scale_mag, tol, certificate = _focal_scales(emissions, cols, start_n, start_c, end, incumbent_value)
    tables = List()
    for u in range(units):
        tables.append(_state_tables_ro(emissions[u], cols[u], first, second))
    for i in range(n):
        k = focals[i]
        incumbent = np.ascontiguousarray(cols[:, k])
        _charge_window(work, np.int64(1), emissions, cols, offsets)
        if _work_exhausted(work):
            return code, value, paths, frontier
        fz, bg, prefixes, suffixes, segs, upper = _focal_setup(
            emissions, cols, cands, offsets, k, first, second, penalty, end, tables
        )
        s1_code, found, path, reached = _focal_stage1_eval(
            emissions, cols, cands, offsets, k, incumbent, first, second, penalty, start_n, start_c, end, upper,
            incumbent_value, scale_mag, tol, certificate, store_limit, fz, bg, prefixes, suffixes, segs, work,
        )
        if _work_exhausted(work):
            return code, value, paths, frontier
        code[i] = s1_code
        frontier[i] = reached
        if s1_code == S1_CANONICAL:
            value[i] = found
            paths[i] = path
    return code, value, paths, frontier


def solve_template_stage1(emissions, cols, sizes, focals, penalty, start, end, store_limit, work):
    """Per focal: (code S1_*, programme value, programme path, frontier) of the convention-free stage."""
    result = _solve_template_stage1_ro(
        _ro_f64_list(emissions), cols, sizes, focals, penalty, start, end, store_limit, work
    )
    _check_work(work)
    return result


solve_template_stage1.kernel_declaration = _solve_template_stage1_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "solve_template_stage2"), cache=True, nogil=True)
def _solve_template_stage2_ro(
    emissions, cols, sizes, focals, penalty, start, end, store_limit, reverse, work, code, value, paths, frontier1
):
    """solve_template's results from stage 1's: per focal (status, rows, box_certified, dp, frontier, fixing_dps,
    seeded_tie), equal to solve_template's for the same convention."""
    end = _closed_end(end, penalty)
    units = len(emissions)
    offsets, cands, first, second = _template_axes(sizes, cols.shape[1], reverse)
    n = len(focals)
    status, rows, box, dp, frontier, fixing, tied = _empty_template_results(n, units)
    if n == 0 or _work_exhausted(work):
        return status, rows, box, dp, frontier, fixing, tied
    start_n, start_c = _closed_start(start, penalty)
    needed = False
    for i in range(n):
        if code[i] == S1_CANONICAL or code[i] == S1_LIMIT:
            needed = True
    incumbent_value = 0.0
    scale_mag = 1.0
    tables = List()
    if needed:
        k0 = focals[0]
        incumbent_value = _path_value_ro(
            emissions, cols, k0, np.ascontiguousarray(cols[:, k0]), first, second, penalty, start_n, start_c, end
        )
        scale_mag = max(1.0, abs(_active_incumbent_scale(emissions, cols, start_n, start_c, end, incumbent_value)))
    for u in range(units):
        if needed:
            tables.append(_state_tables_ro(emissions[u], cols[u], first, second))
    tol = CANONICAL_TOL + PROGRAMME_RELATIVE_MARGIN * scale_mag
    for i in range(n):
        k = focals[i]
        incumbent = np.ascontiguousarray(cols[:, k])
        rows[i] = incumbent
        c = code[i]
        if c == S1_CERTIFIED:
            status[i] = UNCHANGED
            box[i] = True
            continue
        dp[i] = True
        frontier[i] = frontier1[i]
        if c == S1_LOST or c == S1_UNCHANGED:
            status[i] = LOST if c == S1_LOST else UNCHANGED
            continue
        fz, bg, prefixes, suffixes, segs, upper = _focal_setup(
            emissions, cols, cands, offsets, k, first, second, penalty, end, tables
        )
        st, chosen, reached_most, fixed, tie = _focal_stage2_eval(
            emissions, cols, cands, offsets, k, incumbent, first, second, penalty, start_n, start_c, end, upper,
            incumbent_value, tol, store_limit, fz, bg, prefixes, suffixes, segs, work,
            c, value[i], np.ascontiguousarray(paths[i]), frontier1[i],
        )
        if _work_exhausted(work):
            return status, rows, box, dp, frontier, fixing, tied
        status[i], rows[i], frontier[i], fixing[i], tied[i] = st, chosen, reached_most, fixed, tie
    return status, rows, box, dp, frontier, fixing, tied


def solve_template_stage2(
    emissions, cols, sizes, focals, penalty, start, end, store_limit, reverse, work, code, value, paths, frontier1
):
    """solve_template's results from stage 1's: per focal (status, rows, box_certified, dp, frontier, fixing_dps,
    seeded_tie), equal to solve_template's for the same convention."""
    result = _solve_template_stage2_ro(
        _ro_f64_list(emissions), cols, sizes, focals, penalty, start, end, store_limit, reverse, work,
        code, value, paths, frontier1,
    )
    _check_work(work)
    return result


solve_template_stage2.kernel_declaration = _solve_template_stage2_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "slice_list"), cache=True, nogil=True)
def _slice_list_ro(items, a, c):
    """Typed list of items[a:c] (without a Python-level list construction).

    O(W) time for W selected units.
    """
    out = List()
    for i in range(a, c):
        out.append(items[i])
    return out


def slice_list(items, a, c):
    """Typed list of read-only views ``items[a:c]``."""
    return _slice_list_ro(_ro_f64_list(items), a, c)


slice_list.kernel_declaration = _slice_list_ro.kernel_declaration  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "gather_macro"), cache=True, parallel=True, nogil=True)
def _gather_macro_ro(emissions, groups, rows_by_group):
    """Coarse-unit emissions: for L1 span groups[g] = (first, end) prepared blocks and its alphabet
    rows_by_group[g] (A_g row tuples over the span), out[g][s, pair_index(a, b), :] concatenates the blocks'
    binned emissions of the row pairs (rows[a, block], rows[b, block]).

    One task per group, which reads each source block of its group from the typed List once and copies it for
    every sample: every List element read updates a reference count shared by all threads, including the window
    workers that gather their problems concurrently from the component's one List, so reads per (group, sample,
    block) serialised them.

    O(N sum_g A_g^2 B_g) time for group alphabet A_g and bin count B_g.
    """
    outputs = List()
    for group in range(len(groups)):
        start, stop = groups[group]
        bins = 0
        for block in range(start, stop):
            bins += emissions[block].shape[2]
        count = len(rows_by_group[group])
        outputs.append(np.empty((emissions[0].shape[0], count * (count + 1) // 2, bins)))
    samples = emissions[0].shape[0]
    for group_index in prange(len(groups)):
        group = np.int64(group_index)
        rows, output = rows_by_group[group], outputs[group]
        start, stop = groups[group]
        offset = 0
        for block in range(start, stop):
            value = emissions[block]
            n_rows = len(rows)
            n_pairs = n_rows * (n_rows + 1) // 2
            src_pidx = np.empty(n_pairs, np.int64)
            p = 0
            for b_idx in range(n_rows):
                bb = rows[b_idx, block - start]
                for a_idx in range(b_idx + 1):
                    src_pidx[p] = pair_index(rows[a_idx, block - start], bb)
                    p += 1
            n_bins = value.shape[2]
            for sample in range(samples):
                for p in range(n_pairs):
                    sp = src_pidx[p]
                    for site in range(n_bins):
                        output[sample, p, offset + site] = value[sample, sp, site]
            offset += n_bins
    return outputs


@kernel(overloads=overloads_for(__name__, "_gather_macro_active_ro"), cache=True, parallel=True, nogil=True)
def _gather_macro_active_ro(emissions, groups, rows_by_group, cols):
    """Coarse-unit emissions gathering only active pairs (diagonal or touching a current panel row in ``cols``).

    Single-focal window search only evaluates ``(col[a], col[b])``, ``(cand, col[b])``, and ``(cand, cand)``;
    skipping off-panel x off-panel pairs reduces gather work and page touches from O(N A^2 B) to O(N A K B) (F035).
    """
    outputs = List()
    for group in range(len(groups)):
        start, stop = groups[group]
        bins = 0
        for block in range(start, stop):
            bins += emissions[block].shape[2]
        count = len(rows_by_group[group])
        outputs.append(np.empty((emissions[0].shape[0], count * (count + 1) // 2, bins)))
    samples = emissions[0].shape[0]
    founders = cols.shape[1]
    for group_index in prange(len(groups)):
        group = np.int64(group_index)
        rows, output = rows_by_group[group], outputs[group]
        start, stop = groups[group]
        n_rows = len(rows)
        in_col = np.zeros(n_rows, np.bool_)
        for f in range(founders):
            idx = cols[group, f]
            if 0 <= idx < n_rows:
                in_col[idx] = True
        n_active = 0
        for b_idx in range(n_rows):
            if in_col[b_idx]:
                n_active += b_idx + 1
            else:
                for a_idx in range(b_idx + 1):
                    if a_idx == b_idx or in_col[a_idx]:
                        n_active += 1
        dst_pidx = np.empty(n_active, np.int64)
        src_pidx = np.empty(n_active, np.int64)
        offset = 0
        for block in range(start, stop):
            value = emissions[block]
            k_act = 0
            p = 0
            for b_idx in range(n_rows):
                bb = rows[b_idx, block - start]
                b_in = in_col[b_idx]
                for a_idx in range(b_idx + 1):
                    if a_idx == b_idx or b_in or in_col[a_idx]:
                        dst_pidx[k_act] = p
                        src_pidx[k_act] = pair_index(rows[a_idx, block - start], bb)
                        k_act += 1
                    p += 1
            n_bins = value.shape[2]
            for sample in range(samples):
                for k_i in range(n_active):
                    dp = dst_pidx[k_i]
                    sp = src_pidx[k_i]
                    for site in range(n_bins):
                        output[sample, dp, offset + site] = value[sample, sp, site]
            offset += n_bins
    return outputs


def gather_macro(emissions, groups, rows_by_group):
    """Coarse-unit emissions (normalises ``emissions`` to read-only views for ``_gather_macro_ro``)."""
    return _gather_macro_ro(_ro_f64_list(emissions), groups, rows_by_group)


gather_macro.kernel_declaration = _gather_macro_ro.kernel_declaration  # type: ignore[attr-defined]


# ------------------------------------------------------------------ Python level
_WINDOW_SNAP_REL = 1e-11
# Smooth span log-shift (Morgans) and half-integer dual-scale overlap band (D07-05).
_SPAN_LOG_EPS = 1e-6
_DUAL_SCALE_BAND = 0.15


def _smooth_span_scale(spans: list[float]) -> float:
    """Smooth, outlier-resistant, bit-exact chromosome-mirror-invariant typical Morgan span (D07-05).

    Uses a shifted geometric mean ``exp(mean(log(s + eps))) - eps`` accumulated with sorted ``fsum``:
    ``C^infinity`` in every block/L1 span, exact on uniform spans, resistant to isolated desert spans,
    and bit-identical under chromosome reversal.
    """
    if not spans:
        return 0.0
    vals = [max(0.0, float(s)) for s in spans]
    if max(vals) <= 0.0:
        return 0.0
    mean_log = fsum(sorted(log(s + _SPAN_LOG_EPS) for s in vals)) / float(len(vals))
    return max(0.0, exp(mean_log) - _SPAN_LOG_EPS)


@dataclass(frozen=True)
class RefinementWindows:
    """Morgan-clamped refinement window widths, strides and long-repair correction (H10, D07-05)."""

    fine_window: int
    fine_stride: int
    coarse_window: int
    coarse_stride: int
    long_window: int
    long_stride: int
    long_correction: int
    fine_ratio: float | None = field(default=None, compare=False, repr=False)
    coarse_ratio: float | None = field(default=None, compare=False, repr=False)


def _morgan_window_width(median_morgans: float, target_morgans: float, low: int, high: int) -> int:
    """Deterministic Morgan-clamped window width in units; falls back to ``high`` on 0 cM coldspots."""
    m = float(median_morgans)
    if not isfinite(m) or m <= 0.0 or float(target_morgans) >= int(high) * m:
        return int(high)
    if float(target_morgans) <= int(low) * m:
        return int(low)
    ratio = float(target_morgans) / m
    # Half-up with relative ULP snap so exact half-integers stay invariant under 500-1000 cM chromosome reversal.
    width = int(floor(ratio + 0.5 + _WINDOW_SNAP_REL * max(1.0, ratio)))
    return max(int(low), min(int(high), width))


def _morgan_window_ratio(span_morgans: float, target_morgans: float, low: int, high: int) -> float | None:
    """Continuous clamped ``target_morgans / span_morgans`` ratio when strictly inside ``(low, high)``."""
    m = float(span_morgans)
    if not isfinite(m) or m <= 0.0:
        return None
    ratio = float(target_morgans) / m
    if ratio <= float(low) or ratio >= float(high):
        return None
    return ratio


def refinement_windows(panels, groups, genetic_map) -> RefinementWindows:
    """Derive Morgan-clamped fine, coarse and long-repair windows from smooth typical block / L1-span Morgan widths.

    - Fine window: target 1.5 cM (0.015 M), clamped [4, 12] prepared blocks, stride max(1, w // 2).
    - Coarse window (L2+ L1 spans): target 8.0 cM (0.08 M), clamped [2, 6] L1 spans, stride max(1, w // 2).
    - Long polish window: target 12.0 cM (0.12 M), clamped [16, 64] prepared blocks, stride max(1, w // 4),
      correction max(4, min(16, fine_window)).
    Uses smooth shifted-geometric typical span scales and records continuous ``fine_ratio`` / ``coarse_ratio``
    for half-integer dual-scale overlap in ``window_templates`` (D07-05). Handles 0 cM coldspots and missing
    maps cleanly by falling back to the upper clamps without dividing by zero.
    """
    m_block = 0.0
    if panels and genetic_map is not None:
        block_spans = [
            float(genetic_map.interval_morgans(int(panel.positions[0]), int(panel.positions[-1])))
            if len(panel.positions) >= 2
            else 0.0
            for panel in panels
        ]
        if block_spans:
            m_block = _smooth_span_scale(block_spans)
    fine_window = _morgan_window_width(m_block, FINE_WINDOW_MORGANS, FINE_WINDOW_MIN, FINE_WINDOW_MAX)
    fine_stride = max(1, fine_window // 2)
    fine_ratio = _morgan_window_ratio(m_block, FINE_WINDOW_MORGANS, FINE_WINDOW_MIN, FINE_WINDOW_MAX)
    long_window = _morgan_window_width(m_block, LONG_WINDOW_MORGANS, LONG_WINDOW_MIN, LONG_WINDOW_MAX)
    long_stride = max(1, long_window // 4)
    long_correction = max(LONG_CORRECTION_MIN, min(LONG_CORRECTION_MAX, fine_window))

    m_l1 = 0.0
    if groups is not None and len(groups) > 0 and panels and genetic_map is not None:
        l1_spans = [
            float(genetic_map.interval_morgans(int(panels[a].positions[0]), int(panels[b - 1].positions[-1])))
            if len(panels[a].positions) > 0
            and len(panels[b - 1].positions) > 0
            and int(panels[b - 1].positions[-1]) >= int(panels[a].positions[0])
            else 0.0
            for a, b in groups
        ]
        if l1_spans:
            m_l1 = _smooth_span_scale(l1_spans)
    coarse_window = _morgan_window_width(m_l1, COARSE_WINDOW_MORGANS, COARSE_WINDOW_MIN, COARSE_WINDOW_MAX)
    coarse_stride = max(1, coarse_window // 2)
    coarse_ratio = _morgan_window_ratio(m_l1, COARSE_WINDOW_MORGANS, COARSE_WINDOW_MIN, COARSE_WINDOW_MAX)
    return RefinementWindows(
        fine_window=fine_window,
        fine_stride=fine_stride,
        coarse_window=coarse_window,
        coarse_stride=coarse_stride,
        long_window=long_window,
        long_stride=long_stride,
        long_correction=long_correction,
        fine_ratio=fine_ratio,
        coarse_ratio=coarse_ratio,
    )


def symmetric_window_starts(total: int, width: int, stride: int) -> list[int]:
    """Chromosome-mirror-symmetric (palindromic) window starts covering [0, total) with width and max gap <= stride.

    For ``last = total - width`` (returning ``[0]`` when ``width >= total``), satisfies:
    - exact palindrome: ``[last - a for a in reversed(starts)] == starts``,
    - coverage: ``starts[0] == 0`` and ``starts[-1] == last``,
    - bounded step: ``1 <= starts[i + 1] - starts[i] <= stride`` for all ``i``,
    - exact match to ``range(0, last + 1, stride)`` whenever ``last % stride == 0``,
    - at most ``+1`` window compared with the left-anchored grid ``sorted(set(range(0, last + 1, stride)) | {last})``
      (the ``+1`` occurs only when ``ceil(last / stride)`` is even and ``last`` is odd, where parity forbids an
      even-step integer palindrome).
    """
    n = int(total)
    w = int(width)
    s = max(1, int(stride))
    if w >= n:
        return [0]
    last = n - w
    steps = (last + s - 1) // s
    if steps % 2 == 0 and last % 2 == 1:
        steps += 1
    q, r = divmod(last, steps)
    half_r = r // 2
    center_extra = r % 2
    mid = steps // 2
    starts = [0]
    pos = 0
    for i in range(steps):
        if i < half_r or i >= steps - half_r or (center_extra and i == mid):
            pos += q + 1
        else:
            pos += q
        starts.append(pos)
    return starts


def _resolve_window_span(windows, default_w, attr_w, attr_s, ov_w, ov_s):
    w = default_w if windows is None else int(getattr(windows, attr_w))
    if ov_w is not None:
        w = int(ov_w)
    s = max(1, w // 2) if (windows is None or ov_w is not None) else int(getattr(windows, attr_s))
    if ov_s is not None:
        s = int(ov_s)
    return w, s


def _template_spans(total: int, width: int, stride: int, ratio: float | None, low: int, high: int) -> list[tuple[int, int]]:
    """Mirror-palindromic window spans, blending adjacent widths across half-integer ratio transitions (D07-05)."""
    spans = [(a, min(total, a + width)) for a in symmetric_window_starts(total, width, stride)]
    if ratio is not None and float(low) < ratio < float(high):
        w_lo = max(int(low), int(floor(ratio)))
        w_hi = min(int(high), int(ceil(ratio)))
        if w_lo < w_hi and abs(ratio - (float(w_lo) + 0.5)) <= _DUAL_SCALE_BAND:
            alt_w = w_hi if width == w_lo else w_lo
            alt_s = max(1, alt_w // 2)
            seen = set(spans)
            for a in symmetric_window_starts(total, alt_w, alt_s):
                sp = (a, min(total, a + alt_w))
                if sp not in seen:
                    seen.add(sp)
                    spans.append(sp)
            # Canonical sorted order preserves exact mirror symmetry: (a, c) in S <=> (total - c, total - a) in S.
            spans.sort()
    return spans


def window_templates(
    blocks,
    groups,
    *,
    windows: RefinementWindows | None = None,
    fine_window: int | None = None,
    fine_stride: int | None = None,
    coarse_window: int | None = None,
    coarse_stride: int | None = None,
):
    """Fine windows over blocks and coarse windows over L1 spans: [(kind, first unit, end unit)]."""
    fw, fs = _resolve_window_span(windows, FINE_WINDOW_MAX, "fine_window", "fine_stride", fine_window, fine_stride)
    cw, cs = _resolve_window_span(windows, COARSE_WINDOW_MAX, "coarse_window", "coarse_stride", coarse_window, coarse_stride)
    f_ratio = None if (windows is None or fine_window is not None or fine_stride is not None) else windows.fine_ratio
    c_ratio = None if (windows is None or coarse_window is not None or coarse_stride is not None) else windows.coarse_ratio
    tasks = [("fine", a, c) for a, c in _template_spans(blocks, fw, fs, f_ratio, FINE_WINDOW_MIN, FINE_WINDOW_MAX)]
    if groups:
        units = len(groups)
        tasks.extend(("coarse", a, c) for a, c in _template_spans(units, cw, cs, c_ratio, COARSE_WINDOW_MIN, COARSE_WINDOW_MAX))
    return tasks


def _work_shape_terms(samples, width, founders, rows, bins, frontier):
    """Python integers for shape expressions formed before compiled factored debits."""
    n, w, k, r, b, p = map(int, (samples, width, founders, rows, bins, frontier))
    q = k * (k + 1) // 2
    use_seg = 1 < b <= _SEG_TABLE_MAX_BINS and 6 * b <= q
    b_quad = b * b if (b <= 1 or use_seg) else b * q
    st_cost = q * (b + 1) ** 2 if use_seg else q * (b + 1)
    row = b * k + b_quad + 1
    return (
        k * (k + 1),
        r * (r + 1),
        w * r,
        st_cost + k + r + 1,
        w * (k + r + 1) + q + 1,
        q * (b + 1) + r * row + q + b_quad + k + r + 1,
        4 * q * (b + 1) + (r + 1) * row,
        w * (q * (b + 1) + 1) + q + 1,
        4 * n * q + w + 1,
        q + w + 1,
        q * (b + 1) + row,
        n * (q + k + b + 1) + w + 1,
        p + r + 1,
        # Children, sort doubling, frontier/history growth and storage comparison.
        2 * p * r,
        p * r * (k + b + 1),
        2 * p * w,
        n + 1,
        w * b + w + 1,
        q + r * k + 1,
        (w * b) * (k + w * b + 1) + w * k,
        (r + 1) * w * b * (k + w * b + 1) + w * w * b,
        w * (w + 1),
    )


def _new_work(work_budget, samples, width, founders, rows, bins, frontier, *, limit_units=None, fixing_probe_cap=0):
    budget = int(work_budget)
    if budget <= 0:
        raise SettingsError("window work budget must be positive")
    shift = max(0, budget.bit_length() - 61)
    if budget >> shift > 1 << 60:
        shift += 1
    if shift > 31:
        raise SettingsError("window work budget exceeds scaled int64 accounting range")
    if max(_work_shape_terms(samples, width, founders, rows, bins, frontier)) >= 2**63:
        raise SettingsError("window work shape exceeds supported int64 accounting")
    # work[21]: reserved zero for existing beam-truncation receipt readers; work[22:24]: shared debits;
    # work[WINDOW_FIX_CAP]: per-unit canonical-fixing probe cap (>0 only on intermediate R-3b probes);
    # work[WINDOW_REM], work[WINDOW_USED_REM]: exact sub-quantum budget & debit remainders for shift > 0 (D07-01).
    fix_cap = max(0, int(fixing_probe_cap))
    work = np.zeros(WINDOW_USED_REM + 1, np.int64)
    full_units = budget >> shift
    units = full_units if limit_units is None else max(1, min(full_units, int(limit_units)))
    work[0], work[20] = units, shift
    if shift > 0 and limit_units is None:
        work[WINDOW_REM] = budget & ((1 << shift) - 1)
    if fix_cap > 0:
        work[WINDOW_FIX_CAP] = fix_cap
    return work


def _chunk_work_units(account, chunks: int) -> tuple[int, int]:
    """Return ``(full_units, chunk_units)`` at the shared account shift so parallel chunks spend <= O(work_budget)."""
    _, samples, width, founders, rows, bins, _ = account
    base = _new_work(*account)
    full_units = int(base[0])
    quantum = 1 << int(base[20])
    q = founders * (founders + 1) // 2
    st_cost = q * (bins + 1) ** 2 if (1 < bins <= _SEG_TABLE_MAX_BINS and 6 * bins <= q) else q * (bins + 1)
    p0_a = 128 * samples * width * (st_cost + founders + rows + 1)
    p0_b = 128 * (width * (founders + rows + 1) + q + 1)
    p13 = 128 * (samples * (width * (q * (bins + 1) + 1) + q + 1))
    shared_units = (
        (p0_a + quantum - 1) // quantum
        + (p0_b + quantum - 1) // quantum
        + (p13 + quantum - 1) // quantum
    )
    fair = max(1, (2 * full_units + chunks - 1) // chunks)
    return full_units, max(1, min(full_units, shared_units + fair))


def _work_receipt(work, budget):
    """One final cumulative receipt per template; raw units use Python integers."""
    shift = int(work[20])
    phases = tuple(map(int, work[4:20]))
    used_rem = int(work[WINDOW_USED_REM]) if (shift > 0 and len(work) > WINDOW_USED_REM) else 0
    return dict(
        account_scope="template",
        work_budget=int(budget),
        work_used=(int(work[1]) << shift) + used_rem,
        phase_work=tuple(
            (units << shift) + (int(work[WINDOW_PHASE_REM + i]) if shift and len(work) > WINDOW_USED_REM else 0)
            for i, units in enumerate(phases)
        ),
        work_quantum=1 << shift,
        work_used_units=int(work[1]),
        phase_work_units=phases,
        beam_truncations=int(work[21]) if len(work) > 21 else 0,
    )


def focal_chunks(samples, units, bins, founders, focals):
    """The most chunks a template's focal problems are worth splitting into: each chunk keeps at least
    THREAD_WORK_FLOOR cells of focal work (a focal problem's sample-unit-state-bin cells, samples x units x
    states x (bins + 1), a lower bound on its work), the work floor of the sample kernels' threads, so a chunk's
    fixed costs (its thread and its own copy of the window-shared tables) stay small beside its work. Chunks
    change scheduling only (merge_focal_chunks).
    """
    states = founders * (founders + 1) // 2
    cells = samples * units * states * (bins + 1)
    return max(1, min(focals, focals * cells // THREAD_WORK_FLOOR))


def _merge_work_chunks(works, *, total_budget=None):
    """Merge independent focal-chunk work arrays in arbitrary-precision Python int before writing back to int64.

    Avoids signed int64 wrap-around when summing many near-budget chunks (e.g. K=30 coarse templates).
    Returns the merged int64 work array, or None if any chunk or the deduplicated total exceeds budget.
    """
    if any(int(w[2]) == WORK_LIMIT for w in works):
        return None
    base = works[0]
    shift = int(base[20])
    has_rem = shift > 0 and len(base) > WINDOW_USED_REM
    phases = [sum(int(w[4 + p]) for w in works) for p in range(16)]
    tail_len = min(len(base), WINDOW_SHARED + 2) - 21
    tail = [sum(int(w[21 + t]) for w in works) for t in range(tail_len)]
    repeated_units = 0
    for phase, slot in ((0, WINDOW_SHARED), (13, WINDOW_SHARED + 1)):
        t_idx = slot - 21
        repeated = tail[t_idx] - int(base[slot])
        phases[phase] -= repeated
        tail[t_idx] -= repeated
        repeated_units += repeated
    if has_rem:
        mask = (1 << shift) - 1
        budget_raw = (
            ((int(base[0]) + int(base[1])) << shift) + int(base[WINDOW_REM]) + int(base[WINDOW_USED_REM])
            if total_budget is None
            else (int(total_budget) << shift)
        )
        used_raw = (
            sum((int(w[1]) << shift) + (int(w[WINDOW_USED_REM]) if len(w) > WINDOW_USED_REM else 0) for w in works)
            - (repeated_units << shift)
            - sum(int(w[WINDOW_PHASE_REM + p]) for w in works[1:] for p in (0, 13))
        )
        if used_raw < 0 or used_raw > budget_raw:
            return None
        rem_raw = budget_raw - used_raw
        work = base.copy()
        work[0] = rem_raw >> shift
        work[WINDOW_REM] = rem_raw & mask
        work[1] = used_raw >> shift
        work[WINDOW_USED_REM] = used_raw & mask
    else:
        budget = int(base[0]) + int(base[1]) if total_budget is None else int(total_budget)
        total_used = sum(int(w[1]) for w in works) - repeated_units
        if total_used > budget or total_used < 0:
            return None
        work = base.copy()
        work[1] = total_used
        work[0] = budget - total_used
    for p in range(16):
        work[4 + p] = phases[p]
        if has_rem and p not in (0, 13):
            carry, rest = divmod(sum(int(w[WINDOW_PHASE_REM + p]) for w in works), 1 << shift)
            work[4 + p] += carry
            work[WINDOW_PHASE_REM + p] = rest
    for t in range(len(tail)):
        work[21 + t] = tail[t]
    return work


def merge_focal_chunks(chunks, *, total_budget=None):
    """Merge independent focal chunks into the one-template result and account.

    Every chunk solves once and pays the same window-shared debits. Count them once in the merged account. If
    any chunk or the total exhausts the allowance, return None so the single call supplies the deterministic
    stop receipt.
    """
    work = _merge_work_chunks([w for _, _, w in chunks], total_budget=total_budget)
    if work is None:
        return None
    solved = {}
    for part, _, _ in chunks:
        solved.update(part)
    return solved, 0, work


class WindowSolver:
    """The window problems of one component: templates, coarse alphabets and their hybrid solves.

    arrays: the prepared blocks' binned emissions float64 (S, R_b * (R_b + 1) // 2, bins_b) (workspace).
    context: None, or (groups, paths) of the L1 context (run.macro_context): groups[u] = (first,
    end) prepared blocks of L1 span u (fully contained spans; uncovered edges are allowed), paths[u] = int64[P_u, end -
    first] the distinct L1 row paths offered on that span. penalty: ComponentWorkspace.penalty. Every solve
    uses a fixed frontier and dimension-derived seeded-search storage.
    """

    def __init__(self, arrays, context, penalty, work_coefficient, source_start=0, *, windows: RefinementWindows | None = None):
        if not isinstance(work_coefficient, (int, np.integer)) or work_coefficient <= 0:
            raise SettingsError("window_work_coefficient must be a positive integer")
        self.work_coefficient = int(work_coefficient)
        self.work = WindowWorkState(source_start)
        self.arrays = list(arrays)
        self.sizes = [(isqrt(8 * array.shape[1] + 1) - 1) // 2 for array in self.arrays]
        # One typed List of read-only views for the kernels (built once so every solve hits the single :ro overload).
        self.emissions = _ro_f64_list(self.arrays)
        self.blocks = len(self.arrays)
        self.penalty = float(penalty)
        self.coarse = None
        if context is not None:
            groups, paths = context
            parsed = [tuple(int(x) for x in group) for group in groups]
            for idx_g, (g0, g1) in enumerate(parsed):
                if not (0 <= g0 < g1 <= self.blocks):
                    raise InvariantError(
                        f"coarse context group {idx_g} {(g0, g1)} out of bounds for {self.blocks} blocks"
                    )
                if idx_g > 0 and parsed[idx_g - 1][1] != g0:
                    raise InvariantError(
                        f"coarse context groups must be contiguous: {parsed[idx_g - 1]} followed by {(g0, g1)}"
                    )
            self.coarse = (
                parsed,
                [np.ascontiguousarray(path, np.int64) for path in paths],
            )
        self.windows = windows
        self.templates = window_templates(
            self.blocks, None if self.coarse is None else self.coarse[0], windows=self.windows
        )
        # Block range [a, c) of every template (proposal caches hold flank messages there).
        self.spans = [
            (a, c) if kind == "fine" else (self.coarse[0][a][0], self.coarse[0][c - 1][1])
            for kind, a, c in self.templates
        ]

    @property
    def coarse_units(self):
        return None if self.coarse is None else len(self.coarse[0])

    def template_bytes(self, kind, a, c, samples, founders):
        """Planned bytes of one window solve (the search's item estimate): the window's per-state
        unit sums (_state_tables) and one focal problem's unit tables (each two per unit and bin plus one per unit)
        and box bounds of S x Q float64, a planned frontier of HYBRID_FRONTIER paths (two and a half copies of S
        (Q + K + bins + 2) float64 each), the optional parent-background cache (at most
        min(HYBRID_FRONTIER, _store_limit) copies of S x Q float64 when parents <= _store_limit,
        and 0 otherwise) and stored child buffers (c_m, c_f, c_s_buf up to _store_limit * Q / (K + bins + 1)
        children), and, for coarse windows, the gathered span emissions (S x A(A+1)/2 x bins float64 per unit,
        A <= founders + context paths) and their multi-bin tables.
        The seeded search holds gathered emissions, background runs, wish restrictions,
        boundary focal values and suffix covectors for one active focal."""
        states = founders * (founders + 1) // 2
        if kind == "fine":
            unit_bins = [int(array.shape[2]) for array in self.arrays[a:c]]
            alphabets = None
        else:
            groups, context = self.coarse
            unit_bins = [sum(int(self.arrays[b].shape[2]) for b in range(*groups[u])) for u in range(a, c)]
            alphabets = [founders + len(context[u]) for u in range(a, c)]
        bins = max(unit_bins)
        total_bins = sum(unit_bins)
        rows = max(self.sizes[a:c]) if alphabets is None else max(alphabets)
        store_limit = _store_limit(samples, founders)
        bg_cache = min(HYBRID_FRONTIER, store_limit) * 8 * samples * states
        stored_children = max(1, min(HYBRID_FRONTIER * rows, (store_limit * states) // max(1, founders + bins + 1)))
        child_store = 8 * samples * (founders + bins + 1) * stored_children
        tables = 8 * samples * states * (4 * total_bins + 2 * len(unit_bins) + 1)
        seg_tables = 48 * samples * sum(u * u for u in unit_bins if 1 < u <= _SEG_TABLE_MAX_BINS and 6 * u <= states)
        frontier = 20 * samples * (states + founders + bins + 2) * HYBRID_FRONTIER + bg_cache + child_store
        if states > founders:
            frontier += min(DOMINANCE_CACHE_BYTES, 8 * samples * HYBRID_FRONTIER * (HYBRID_FRONTIER + bins))
        coarse = (
            0
            if alphabets is None
            else sum(
                8 * samples * (width * (width + 1) // 2) * unit + 16 * samples * states * unit
                for width, unit in zip(alphabets, unit_bins, strict=True)
            )
        )
        search = seeded_search_bytes(samples, len(unit_bins), total_bins, rows, founders)
        return tables + seg_tables + frontier + coarse + search

    def _prepare_window(self, emissions, cols, sizes, start, end, focals=None):
        """Close the end flank and prepare contiguous arrays, work budget, and account tuple for one window."""
        # Close the end flank under the surrogate's flat switch penalty, as _closed_start does for the start flank.
        end = np.maximum(end, end.max(axis=1, keepdims=True) - self.penalty)
        founders = int(cols.shape[1])
        samples = int(start.shape[0])
        width = len(emissions)
        bins = max(int(array.shape[2]) for array in emissions)
        rows = max(map(int, sizes))
        height = max(founders, rows)
        if min(samples, width, bins, founders, rows) <= 0:
            raise InputError("window work requires nonempty samples, units, bins and rows")
        check_alphabet_bound(rows, founders, context="WindowSolver")
        work_budget = self.work_coefficient * samples * width * bins * bins * height**3
        work_shape = dict(samples=samples, units=width, bins=bins, founders=founders, alphabet=rows, height=height)
        focals_arr = np.arange(founders, dtype=np.int64) if focals is None else np.asarray(focals, np.int64)
        account = (work_budget, samples, width, founders, rows, bins, HYBRID_FRONTIER)
        return (
            end,
            founders,
            samples,
            width,
            bins,
            work_budget,
            work_shape,
            focals_arr,
            _store_limit(samples, founders),
            np.ascontiguousarray(cols, np.int64),
            np.asarray(sizes, np.int64),
            account,
        )

    @staticmethod
    def _run_chunk_call(focals, work, fn):
        """Invoke a template kernel, returning ``(solved_dict, 0, work)`` and swallowing WORK_LIMIT aborts."""
        solved = {}
        try:
            status, rows, box, dp, frontier, fixing, tied = fn()
        except RuntimeError:
            if work[2] != WORK_LIMIT:
                raise
            return solved, 0, work
        for i, k in enumerate(focals):
            solved[int(k)] = (status[i], rows[i].copy(), box[i], dp[i], frontier[i], fixing[i], tied[i])
        return solved, 0, work

    def _template(
        self,
        emissions,
        bins,
        cols,
        sizes,
        start,
        end,
        focals=None,
        convention=False,
        team=None,
        stage1=None,
        split=1,
        *,
        fixing_probe_cap=0,
    ):
        """Every (listed) founder's problem of one window in one nogil call. Returns [(focal, choices | None, diag)]."""
        end, founders, samples, width, bins, work_budget, work_shape, focals, store_limit, cols, sizes, account = (
            self._prepare_window(emissions, cols, sizes, start, end, focals)
        )

        def solve_chunk(chosen, limit_units=None):
            return self._solve_chunk(
                emissions,
                cols,
                sizes,
                chosen,
                start,
                end,
                store_limit,
                convention,
                account,
                limit_units=limit_units,
                fixing_probe_cap=fixing_probe_cap,
            )

        solution = None
        stage2_limit = False
        if stage1 is not None and not stage1.get("limited", False):
            s1_use = stage1
            if len(focals) != founders:
                s1_use = dict(
                    code=np.ascontiguousarray(stage1["code"][focals], np.int64),
                    value=np.ascontiguousarray(stage1["value"][focals], np.float64),
                    paths=np.ascontiguousarray(stage1["paths"][focals], np.int64),
                    frontier=np.ascontiguousarray(stage1["frontier"][focals], np.int64),
                    work=stage1["work"],
                    limited=False,
                )
            solution = self._solve_stage2(
                emissions,
                cols,
                sizes,
                focals,
                start,
                end,
                store_limit,
                convention,
                s1_use,
                team=team,
                split=split,
                samples=samples,
                width=width,
                bins=bins,
                founders=founders,
                fixing_probe_cap=fixing_probe_cap,
            )
            if solution[2][2] == WORK_LIMIT:
                # The two stages debit in another order than one call: jump straight to the single-call
                # solve below to produce the deterministic exhaustion receipt without a wasted chunk retry.
                solution = None
                stage2_limit = True
        if solution is not None:
            solved, step, work = solution
        elif stage2_limit:
            solved, step, work = solve_chunk(focals)
        else:
            chunks = 1
            if team is not None:
                chunks = min(
                    len(focals),
                    max(int(team.threads()), int(split)),
                    focal_chunks(samples, width, bins, founders, len(focals)),
                )
            solution = None
            if chunks > 1:
                # Contiguous chunks with a bounded per-chunk slice of the shared budget so parallel over-spend
                # stays O(work_budget) rather than O(chunks * work_budget) (R-NEW-4). Skewed single-focal
                # aborts retry once sequentially with the remaining budget when the total can still fit.
                parts = [np.ascontiguousarray(focals[c::chunks]) for c in range(chunks)]
                full_units, chunk_units = _chunk_work_units(account, chunks)
                raw = team.thread_map(
                    lambda part: solve_chunk(part, limit_units=chunk_units),
                    parts,
                    label="founder_refinement focal chunks",
                )
                solution = merge_focal_chunks(raw, total_budget=full_units)
                if solution is None and chunk_units < full_units:
                    ok_items = [item for item in raw if int(item[2][2]) != WORK_LIMIT]
                    bad_parts = [part for part, item in zip(parts, raw, strict=True) if int(item[2][2]) == WORK_LIMIT]
                    if ok_items and bad_parts:
                        shared_one = int(ok_items[0][2][WINDOW_SHARED]) + int(ok_items[0][2][WINDOW_SHARED + 1])
                        ok_non = sum(
                            int(it[2][1]) - int(it[2][WINDOW_SHARED]) - int(it[2][WINDOW_SHARED + 1]) for it in ok_items
                        )
                        spent_all = sum(
                            int(it[2][1]) - int(it[2][WINDOW_SHARED]) - int(it[2][WINDOW_SHARED + 1]) for it in raw
                        )
                        if spent_all + shared_one <= full_units and ok_non < full_units:
                            rem_focals = np.ascontiguousarray(np.concatenate(bad_parts))
                            retry = solve_chunk(rem_focals, limit_units=full_units - ok_non)
                            solution = merge_focal_chunks([*ok_items, retry], total_budget=full_units)
            solved, step, work = solve_chunk(focals) if solution is None else solution
        extra = {}
        seeded = set()
        # A completed whole template always retains its exact answers.
        # A cache completion can safely stand alone below one focal share:
        # even if the whole template overflows, the requested focals fit
        # their individual allowances. Otherwise check the whole problem.
        allowance = max(1, work_budget // founders)
        primary = _work_receipt(work, work_budget)
        stopped = work[2] == WORK_LIMIT
        phase = int(work[3])
        if len(focals) < founders and (stopped or primary["work_used"] > allowance):
            full = self._template(
                emissions, bins, cols, sizes, start, end, convention=convention,
                team=team, split=split, fixing_probe_cap=fixing_probe_cap,
            )
            return [full[int(k)] for k in focals]
        if stopped and phase != 0:
            # The stopping point of a failed sweep depends on focal order.
            # Charge its full budget once and publish the order-independent
            # phases of the individual retries instead. Each pays for its
            # own setup. Only a focal exhausting its share needs the reserve.
            reserve = min(1 << 91, DEFAULT_WINDOW_WORK_COEFFICIENT * (work_budget // self.work_coefficient))
            reserve_share = max(1, reserve // founders)

            def retry_focal(focal):
                one = np.array([focal], dtype=np.int64)
                exact, _, charge = self._solve_chunk(
                    emissions, cols, sizes, one, start, end, store_limit, convention, (allowance, *account[1:]),
                    fixing_probe_cap=fixing_probe_cap,
                )
                receipt = _work_receipt(charge, allowance)
                if charge[2] != WORK_LIMIT:
                    return exact, receipt, None
                account2 = _new_work(reserve_share, *account[1:])
                fallback, _, _ = self._run_chunk_call(
                    one, account2,
                    lambda: solve_template(
                        emissions, cols, sizes, one, self.penalty, start, end, int(store_limit), bool(convention),
                        account2, seeded_only=True,
                    ),
                )
                return fallback, receipt, account2

            # Respect the ordinary template's concurrency and memory plan.
            lanes = min(
                len(focals), max(int(team.threads()), int(split)) if team is not None else 1,
                focal_chunks(samples, width, bins, founders, len(focals)),
            )
            if lanes > 1 and team is not None:
                def retry_part(part):
                    return [(k, retry_focal(k)) for k in part]
                retries = team.thread_map(
                    retry_part, [focals[c::lanes] for c in range(lanes)],
                    label="founder_refinement focal retries",
                )
                results = [entry for part in retries for entry in part]
            else:
                results = [(k, retry_focal(k)) for k in focals]

            solved = {}
            reserve_used = 0
            stopped = False
            phases = [0] * 16
            for focal, (answer, receipt, reserved) in results:
                solved.update(answer)
                for i, amount in enumerate(receipt["phase_work"]):
                    phases[i] += amount
                if reserved is not None:
                    seeded.add(int(focal))
                    reserve_used += _work_receipt(reserved, reserve_share)["work_used"]
                    if reserved[2] == WORK_LIMIT:
                        phase = min(phase, int(reserved[3])) if stopped else int(reserved[3])
                        stopped = True
            quantum = primary["work_quantum"]
            primary.update(
                work_used=sum(phases), work_used_units=sum(phases) // quantum,
                phase_work=tuple(phases), phase_work_units=tuple(x // quantum for x in phases),
            )
            extra = dict(
                work_abandoned_budget=work_budget, work_reserve_budget=reserve,
                work_reserve_used=reserve_used, work_reserve_focals=len(seeded),
            )
            step += 1
        if stopped:
            # Shared setup or the bounded reserve itself ran out of work.
            out = [
                (
                    int(k),
                    None,
                    dict(
                        certified=False,
                        dp=False,
                        frontier=0,
                        fixing_dps=0,
                        fallback=False,
                        status=WORK_LIMIT,
                        work_limit=True,
                        work_phase=phase,
                        work_retries=step,
                        work_discarded=len(solved),
                    ),
                )
                for k in focals
            ]
            if out:
                out[0][2].update(
                    primary, work_coefficient=self.work_coefficient, work_shape=work_shape, **extra
                )
            return out
        out = []
        for k in focals:
            status, rows, box, dp, frontier, fixing, tied = solved[int(k)]
            if status == LOST:
                raise InvariantError("window dynamic programme lost every feasible path")
            out.append(
                (
                    int(k),
                    rows if status == CHANGED else None,
                    dict(
                        certified=bool(box),
                        dp=bool(dp),
                        frontier=int(frontier),
                        fixing_dps=int(fixing),
                        # Either the original or a restricted programme can
                        # hit frontier+1. Seeded search returns an ordinary
                        # CHANGED/UNCHANGED verdict in both cases.
                        fallback=bool(int(k) in seeded or frontier > HYBRID_FRONTIER),
                        seeded_reserve=int(k) in seeded,
                        beam_fallback=False,
                        status=int(status),
                        work_limit=False,
                        work_retries=step,
                        seeded_tie=bool(tied == 2),
                        seeded_tie_any=bool(tied >= 1),
                    ),
                )
            )
        if out:
            out[0][2].update(
                primary, work_coefficient=self.work_coefficient, work_shape=work_shape, **extra
            )
        return out

    def _solve_chunk(
        self,
        emissions,
        cols,
        sizes,
        focals,
        start,
        end,
        store_limit,
        convention,
        account,
        *,
        limit_units=None,
        fixing_probe_cap=0,
    ):
        """Solve listed focals once; the merger owns the one-template account."""
        work = _new_work(*account, limit_units=limit_units, fixing_probe_cap=fixing_probe_cap)
        return self._run_chunk_call(
            focals,
            work,
            lambda: solve_template(
                emissions, cols, sizes, focals, self.penalty, start, end, int(store_limit), bool(convention), work
            ),
        )

    def _stage1(self, emissions, cols, sizes, start, end):
        """The convention-free stage of one window problem (solve_template_stage1, every focal) with its work account."""
        end, *_, focals, store_limit, cols, sizes, account = self._prepare_window(emissions, cols, sizes, start, end)
        work = _new_work(*account)
        try:
            code, value, paths, frontier = solve_template_stage1(
                emissions, cols, sizes, focals, self.penalty, start, end, int(store_limit), work
            )
        except RuntimeError:
            if work[2] != WORK_LIMIT:
                raise
            return dict(work=work, limited=True)
        return dict(code=code, value=value, paths=paths, frontier=frontier, work=work, limited=False)

    def _solve_stage2(
        self,
        emissions,
        cols,
        sizes,
        focals,
        start,
        end,
        store_limit,
        convention,
        stage1,
        *,
        team=None,
        split=1,
        samples=None,
        width=None,
        bins=None,
        founders=None,
        fixing_probe_cap=0,
    ):
        """_solve_chunk of every focal from a stage-1 state: the account continues stage 1's (a copy).

        When ``team`` is provided and multiple focals require stage-2 work (``S1_CANONICAL`` or ``S1_LIMIT``),
        splits focals across ``team.thread_map`` reusing ``focal_chunks`` and merges delta work onto ``stage1['work']``.
        """
        work = stage1["work"].copy()
        if stage1["limited"]:
            return {}, 0, work
        fix_cap = max(0, int(fixing_probe_cap))
        if fix_cap > 0:
            if len(work) <= WINDOW_FIX_CAP:
                extended = np.zeros(WINDOW_FIX_CAP + 1, np.int64)
                extended[: len(work)] = work
                work = extended
            work[WINDOW_FIX_CAP] = fix_cap
        code = stage1["code"]
        value = stage1["value"]
        paths = stage1["paths"]
        frontier1 = stage1["frontier"]
        active_pos = [i for i in range(len(focals)) if int(code[i]) in (S1_CANONICAL, S1_LIMIT)]
        chunks = 1
        if team is not None and len(active_pos) > 1:
            n_samples = int(start.shape[0]) if samples is None else int(samples)
            n_width = len(emissions) if width is None else int(width)
            n_bins = max(int(arr.shape[2]) for arr in emissions) if bins is None else int(bins)
            n_founders = int(cols.shape[1]) if founders is None else int(founders)
            chunks = min(
                len(active_pos),
                max(int(team.threads()), int(split)),
                focal_chunks(n_samples, n_width, n_bins, n_founders, len(active_pos)),
            )
        if chunks > 1:
            inactive_pos = [i for i in range(len(focals)) if int(code[i]) not in (S1_CANONICAL, S1_LIMIT)]
            part_indices: list[list[int]] = [active_pos[c::chunks] for c in range(chunks)]
            if inactive_pos:
                part_indices[0] = [*part_indices[0], *inactive_pos]
            base_rem = int(work[0])
            base_used = int(work[1])
            full_units = base_rem + base_used
            chunk_rem = max(1, min(base_rem, (2 * base_rem + chunks - 1) // chunks)) if base_rem > 0 else 0

            def _make_delta_work(limit_rem: int):
                w = np.zeros_like(work)
                w[0] = limit_rem
                w[20] = work[20]
                if len(w) > WINDOW_FIX_CAP:
                    w[WINDOW_FIX_CAP] = work[WINDOW_FIX_CAP]
                return w

            def _run_stage2_part(idxs: list[int], limit_rem: int):
                sub_f = np.ascontiguousarray(focals[idxs], np.int64)
                sub_code = np.ascontiguousarray(code[idxs], np.int64)
                sub_val = np.ascontiguousarray(value[idxs], np.float64)
                sub_paths = np.ascontiguousarray(paths[idxs], np.int64)
                sub_fr = np.ascontiguousarray(frontier1[idxs], np.int64)
                w = _make_delta_work(limit_rem)
                return self._run_chunk_call(
                    sub_f,
                    w,
                    lambda: solve_template_stage2(
                        emissions, cols, sizes, sub_f, self.penalty, start, end, int(store_limit),
                        bool(convention), w, sub_code, sub_val, sub_paths, sub_fr,
                    ),
                )

            def _merge_stage2(items):
                if any(int(it[2][2]) == WORK_LIMIT for it in items):
                    return None
                shift = int(work[20])
                has_rem = shift > 0 and len(work) > WINDOW_USED_REM
                merged_w = work.copy()
                if has_rem:
                    mask = (1 << shift) - 1
                    budget_raw = (
                        ((int(work[0]) + int(work[1])) << shift) + int(work[WINDOW_REM]) + int(work[WINDOW_USED_REM])
                    )
                    used_raw = (
                        (int(work[1]) << shift)
                        + int(work[WINDOW_USED_REM])
                        + sum(
                            (int(it[2][1]) << shift)
                            + (int(it[2][WINDOW_USED_REM]) if len(it[2]) > WINDOW_USED_REM else 0)
                            for it in items
                        )
                    )
                    if used_raw < 0 or used_raw > budget_raw:
                        return None
                    rem_raw = budget_raw - used_raw
                    merged_w[0] = rem_raw >> shift
                    merged_w[WINDOW_REM] = rem_raw & mask
                    merged_w[1] = used_raw >> shift
                    merged_w[WINDOW_USED_REM] = used_raw & mask
                else:
                    delta_used = sum(int(it[2][1]) for it in items)
                    total_used = base_used + delta_used
                    if total_used > full_units or total_used < 0:
                        return None
                    merged_w[1] = total_used
                    merged_w[0] = full_units - total_used
                for p in range(16):
                    merged_w[4 + p] = int(work[4 + p]) + sum(int(it[2][4 + p]) for it in items)
                    if has_rem:
                        rem = int(work[WINDOW_PHASE_REM + p]) + sum(int(it[2][WINDOW_PHASE_REM + p]) for it in items)
                        merged_w[4 + p] += rem >> shift
                        merged_w[WINDOW_PHASE_REM + p] = rem & mask
                tail_len = min(len(work), WINDOW_SHARED + 2) - 21
                for t in range(tail_len):
                    merged_w[21 + t] = int(work[21 + t]) + sum(int(it[2][21 + t]) for it in items)
                solved_all = {}
                for part_solved, _, _ in items:
                    solved_all.update(part_solved)
                return solved_all, 0, merged_w

            raw = team.thread_map(
                lambda idxs: _run_stage2_part(idxs, chunk_rem),
                part_indices,
                label="founder_refinement stage2 focal chunks",
            )
            merged = _merge_stage2(raw)
            if merged is None and chunk_rem < base_rem:
                ok_items = [item for item in raw if int(item[2][2]) != WORK_LIMIT]
                bad_idxs = [
                    i
                    for idxs, item in zip(part_indices, raw, strict=True)
                    if int(item[2][2]) == WORK_LIMIT
                    for i in idxs
                ]
                if ok_items and bad_idxs:
                    ok_delta = sum(int(it[2][1]) for it in ok_items)
                    spent_delta = sum(int(it[2][1]) for it in raw)
                    if base_used + spent_delta <= full_units and base_used + ok_delta < full_units:
                        retry = _run_stage2_part(bad_idxs, full_units - base_used - ok_delta)
                        merged = _merge_stage2([*ok_items, retry])
            if merged is not None:
                return merged
            # Fall through to deterministic single-call stage2 (or WORK_LIMIT receipt) when chunks exhaust budget.
        return self._run_chunk_call(
            focals,
            work,
            lambda: solve_template_stage2(
                emissions, cols, sizes, focals, self.penalty, start, end, int(store_limit), bool(convention),
                work, code, value, paths, frontier1,
            ),
        )

    def stage1(self, index, X, fwd, bwd):
        """The convention-free stage of template `index` for panel X with flanks fwd, bwd (every focal)."""
        kind, a, c = self.templates[index]
        if kind == "fine":
            emissions = slice_list(self.emissions, a, c)
            return self._stage1(emissions, X[:, a:c].T, self.sizes[a:c], fwd[a], bwd[c])
        emissions, cols, sizes, _, a0, c0 = self._coarse_problem(X, a, c)
        return self._stage1(emissions, cols, sizes, fwd[a0], bwd[c0])

    def _coarse_problem(self, X, i, j):
        """coarse_window's inputs over L1 spans [i, j): (gathered emissions, cols, sizes, alphabets, first block,
        end block)."""
        groups, context = self.coarse
        alphabets, lookups = [], []
        for unit in range(i, j):
            start, stop = groups[unit]
            distinct = {}
            for row in [*X[:, start:stop], *context[unit]]:
                row = np.ascontiguousarray(row, np.int64)
                distinct.setdefault(row.tobytes(), row)
            rows = sorted(distinct.values(), key=lambda row: tuple(int(v) for v in row))
            check_alphabet_bound(len(rows), len(X), context="WindowSolver coarse")
            lookup = {row.tobytes(): index for index, row in enumerate(rows)}
            alphabets.append(np.asarray(rows, np.int64))
            lookups.append(lookup)
        cols = np.empty((j - i, len(X)), np.int64)
        for u, unit in enumerate(range(i, j)):
            start, stop = groups[unit]
            for founder in range(len(X)):
                cols[u, founder] = lookups[u][np.ascontiguousarray(X[founder, start:stop], np.int64).tobytes()]
        emissions = _ro_f64_list(
            _gather_macro_active_ro(
                _ro_f64_list(self.emissions), np.asarray(groups[i:j], np.int64), List(alphabets), cols
            )
        )
        return emissions, cols, [len(x) for x in alphabets], alphabets, groups[i][0], groups[j - 1][1]

    def focal_chunk_cap(self, index, samples, founders):
        """focal_chunks of template ``index`` for a panel of ``founders``: the most CPUs its solve can use."""
        kind, a, c = self.templates[index]
        if kind == "fine":
            bins = max(int(self.arrays[b].shape[2]) for b in range(a, c))
        else:
            groups = self.coarse[0]
            bins = max(sum(int(self.arrays[b].shape[2]) for b in range(*groups[unit])) for unit in range(a, c))
        return focal_chunks(samples, c - a, bins, founders, founders)

    def fine(
        self,
        X,
        fwd,
        bwd,
        a,
        c,
        focals=None,
        convention=False,
        *,
        ordinal=None,
        team=None,
        stage1=None,
        completion=False,
        split=1,
        fixing_probe_cap=0,
    ):
        """Proposals of every (listed) founder on blocks [a, c): [(kind, a, c, k, rows | None,
        diagnostic)]; team: the solve's CPU share or None (_template); completion: no work receipt is recorded
        (solve)."""
        self.work.check(ordinal)
        emissions = slice_list(self.emissions, a, c)
        sizes = self.sizes[a:c]
        bins = max(self.arrays[b].shape[2] for b in range(a, c))
        solved = self._template(
            emissions,
            bins,
            X[:, a:c].T,
            sizes,
            fwd[a],
            bwd[c],
            focals,
            convention,
            team,
            stage1=stage1,
            split=split,
            fixing_probe_cap=fixing_probe_cap,
        )
        if not completion:
            self.work.finish_bound(
                ordinal, solved, X, "fine", [(b, b + 1) for b in range(a, c)], sizes, None, bool(convention)
            )
        return [("fine", a, c, k, rows, diagnostic) for k, rows, diagnostic in solved]

    def coarse_window(
        self,
        X,
        fwd,
        bwd,
        i,
        j,
        convention=False,
        *,
        ordinal=None,
        team=None,
        stage1=None,
        focals=None,
        completion=False,
        split=1,
        fixing_probe_cap=0,
    ):
        """Proposals of every founder over L1 spans [i, j). A span's alphabet: the distinct row
        tuples the founders use there and the L1 context paths, sorted lexicographically. The
        window programme's canonical-tie order "incumbent, then ascending index" therefore
        means incumbent, then content."""
        self.work.check(ordinal)
        groups, _ = self.coarse
        emissions, cols, sizes, alphabets, a, c = self._coarse_problem(X, i, j)
        bins = max(sum(self.arrays[b].shape[2] for b in range(*groups[unit])) for unit in range(i, j))
        solved = self._template(
            emissions,
            bins,
            cols,
            sizes,
            fwd[a],
            bwd[c],
            focals,
            convention=convention,
            team=team,
            stage1=stage1,
            split=split,
            fixing_probe_cap=fixing_probe_cap,
        )
        if not completion:
            self.work.finish_bound(ordinal, solved, X, "coarse", groups[i:j], sizes, alphabets, bool(convention))
        out = []
        for k, choice, diagnostic in solved:
            rows = None
            if choice is not None:
                rows = np.concatenate([alphabets[u][int(choice[u])] for u in range(j - i)])
                if np.array_equal(rows, X[k, a:c]):
                    rows = None
            out.append(("coarse", a, c, k, rows, diagnostic))
        return out

    def solve(
        self,
        index,
        X,
        fwd,
        bwd,
        convention=False,
        *,
        ordinal=None,
        team=None,
        stage1=None,
        focals=None,
        completion=False,
        split=1,
        fixing_probe_cap=0,
    ):
        """The proposals of template `index` for panel X with messages fwd, bwd (a pure function of
        X's rows in the window and the flank messages fwd[a], bwd[c], within its work account);
        team: the solve's CPU share or None (_template); stage1: its convention-free stage for this panel and
        these flanks (WindowSolver.stage1), or None; focals: the founders to solve (default all). completion:
        the listed focals of a template whose other focals are reused exactly (a restated template: cache.relabel):
        the call is checked against the logical stop (work.check) but records no work receipt, since the caller
        receipts the whole template."""
        kind, a, c = self.templates[index]
        if kind == "fine":
            return self.fine(
                X,
                fwd,
                bwd,
                a,
                c,
                focals,
                convention=convention,
                ordinal=ordinal,
                team=team,
                stage1=stage1,
                completion=completion,
                split=split,
                fixing_probe_cap=fixing_probe_cap,
            )
        return self.coarse_window(
            X,
            fwd,
            bwd,
            a,
            c,
            convention,
            ordinal=ordinal,
            team=team,
            stage1=stage1,
            focals=focals,
            completion=completion,
            split=split,
            fixing_probe_cap=fixing_probe_cap,
        )


__all__ = [
    "window_box",
    "window_dp",
    "path_value",
    "solve_focal",
    "solve_template",
    "solve_template_stage1",
    "solve_template_stage2",
    "slice_list",
    "gather_macro",
    "RefinementWindows",
    "refinement_windows",
    "symmetric_window_starts",
    "window_templates",
    "focal_chunks",
    "merge_focal_chunks",
    "WindowSolver",
]
