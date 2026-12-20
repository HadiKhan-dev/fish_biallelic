"""Shared exact O(B * K^2) 1+2-homologue Viterbi forward-backward DP and pair-meet helpers.

Used by both ``science.discovery.fixed_k.assign`` (A-step) and ``science.shared.calibration``
(switch-aware panel calibration). States for ``K`` panel rows and one unknown copy ``U = K``
are indexed as:

- ``0 .. n_pairs - 1``: sorted known pairs ``(i, j)`` with ``i <= j``, row-major
  (``n_pairs = K * (K + 1) // 2``);
- ``n_pairs .. n_pairs + K - 1``: single-known states ``(r, U)``, ``r`` ascending;
- ``n_pairs + K``: all-unknown state ``(U, U)``.

All 2D DP tables use unit-stride ``(n_bins, n_states)`` layout. Under the symmetric entry/drop
convention ``add_pen = max(entry, 0)`` and ``drop_pen = max(-entry, 0)``, bin 0 pays
``u * add_pen + (2 - u) * drop_pen`` and edge ``e = (b - 1, b)`` pays
``d * penalties[e] + add_pen * max(0, du) + drop_pen * max(0, -du)``, yielding exact detailed
balance and chromosome-reversal invariance for either sign of ``entry``. The backward transition
is the exact transpose of the forward transition (swapping ``add_pen`` and ``drop_pen``).
"""

from __future__ import annotations

import numpy as np

from ...core.kernels import kernel

__all__ = [
    "category_bounds",
    "decode_state",
    "encode_state",
    "meet_pairs",
    "viterbi_12_fb_inplace",
    "viterbi_12_fwd_excluding",
]


@kernel(overloads="i64*3", cache=True, inline="always", nogil=True)
def category_bounds(category, n_pairs, k):
    """Half-open state index range ``(lo, hi)`` for unknown-copy category ``0``, ``1`` or ``2``."""
    if category == 0:
        return 0, n_pairs
    if category == 1:
        return n_pairs, n_pairs + k
    return n_pairs + k, n_pairs + k + 1


@kernel(
    overloads=(
        "i64, i64[1], i64[1], i64, i64",
        "i64, i64[1]:ro, i64[1]:ro, i64, i64",
    ),
    cache=True,
    inline="always",
    nogil=True,
)
def decode_state(state, first, second, n_pairs, k):
    """Sorted diploid endpoints ``(a, b)`` with ``a <= b`` and ``k`` denoting the unknown copy."""
    if state < n_pairs:
        return first[state], second[state]
    if state < n_pairs + k:
        return state - n_pairs, k
    return k, k


@kernel(overloads="i64*4", cache=True, inline="always", nogil=True)
def encode_state(a, b, n_pairs, k):
    """Flat state index for sorted diploid endpoints ``(a, b)`` with ``a <= b <= k``."""
    if a < k and b < k:
        return a * k - (a * (a - 1)) // 2 + (b - a)
    if a < k:
        return n_pairs + a
    return n_pairs + k


@kernel(overloads="i64*5", cache=True, inline="always", nogil=True)
def meet_pairs(m0, m1, c, d, k):
    """Multiset intersection of sorted founder pairs ``(m0, m1)`` and ``(c, d)`` (``k`` = unknown copy)."""
    y0 = c
    y1 = d
    out0 = k
    out1 = k
    shared = 0
    if m0 < k:
        if y0 == m0:
            y0 = -1
            out0 = m0
            shared = 1
        elif y1 == m0:
            y1 = -1
            out0 = m0
            shared = 1
    if m1 < k:
        matched = False
        if y0 == m1:
            y0 = -1
            matched = True
        elif y1 == m1:
            y1 = -1
            matched = True
        if matched:
            if shared == 0:
                out0 = m1
            else:
                out1 = m1
    if out1 < out0:
        out0, out1 = out1, out0
    return out0, out1


@kernel(
    overloads=(
        "f64[1], i64[1], i64[1], f64*3, i64, f64[1]*3, b, f64[1]",
        "f64[1], i64[1]:ro, i64[1]:ro, f64*3, i64, f64[1]*3, b, f64[1]",
    ),
    cache=True,
    inline="always",
    nogil=True,
)
def _viterbi_12_step(src, first, second, c1, add_pen, drop_pen, k, best_wk, best_ku, dst, add_em, em):
    """Single O(K^2) max-plus 1+2-homologue transition step from ``src`` into ``dst`` (adding ``em`` if ``add_em``)."""
    n_pairs = len(first)
    c2 = 2.0 * c1
    c1_ku = c1 + add_pen
    c2_ku = c2 + add_pen
    c2_2u = c2 + 2.0 * add_pen
    c1_uk = c1 + drop_pen
    c2_uk = c2 + drop_pen
    c2_2k = c2 + 2.0 * drop_pen

    for r in range(k):
        best_wk[r] = -np.inf
    best0 = -np.inf
    for p in range(n_pairs):
        v = src[p]
        if v > best0:
            best0 = v
        i = first[p]
        j = second[p]
        if v > best_wk[i]:
            best_wk[i] = v
        if v > best_wk[j]:
            best_wk[j] = v
    best1 = -np.inf
    for r in range(k):
        v = src[n_pairs + r]
        best_ku[r] = v
        if v > best1:
            best1 = v
    best2 = src[n_pairs + k]

    d2_to_pair = best0 - c2
    v_tmp = best1 - c2_uk
    if v_tmp > d2_to_pair:
        d2_to_pair = v_tmp
    v_tmp = best2 - c2_2k
    if v_tmp > d2_to_pair:
        d2_to_pair = v_tmp
    for p in range(n_pairs):
        i = first[p]
        j = second[p]
        m = src[p]
        w_ij = best_wk[i] if best_wk[i] > best_wk[j] else best_wk[j]
        v1 = w_ij - c1
        if v1 > m:
            m = v1
        ku_ij = best_ku[i] if best_ku[i] > best_ku[j] else best_ku[j]
        v2 = ku_ij - c1_uk
        if v2 > m:
            m = v2
        if d2_to_pair > m:
            m = d2_to_pair
        dst[p] = em[p] + m if add_em else m

    tail_to_ku = best1 - c1
    v_tmp = best2 - c1_uk
    if v_tmp > tail_to_ku:
        tail_to_ku = v_tmp
    v_tmp = best0 - c2_ku
    if v_tmp > tail_to_ku:
        tail_to_ku = v_tmp
    for r in range(k):
        st = n_pairs + r
        m = src[st]
        v1 = best_wk[r] - c1_ku
        if v1 > m:
            m = v1
        if tail_to_ku > m:
            m = tail_to_ku
        dst[st] = em[st] + m if add_em else m

    st_uu = n_pairs + k
    m = src[st_uu]
    v1 = best1 - c1_ku
    if v1 > m:
        m = v1
    v2 = best0 - c2_2u
    if v2 > m:
        m = v2
    dst[st_uu] = em[st_uu] + m if add_em else m


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _forward_table(emissions, first, second, penalties, add_pen, drop_pen, k, alpha, best_wk, best_ku):
    """Unrestricted optimal prefix scores for each state and bin."""
    n_bins, n_states = emissions.shape
    n_pairs = len(first)

    em0 = emissions[0]
    a0 = alpha[0]
    for p in range(n_pairs):
        a0[p] = em0[p] - 2.0 * drop_pen
    for r in range(k):
        a0[n_pairs + r] = em0[n_pairs + r] - add_pen - drop_pen
    a0[n_pairs + k] = em0[n_pairs + k] - 2.0 * add_pen

    for b in range(1, n_bins):
        _viterbi_12_step(
            alpha[b - 1], first, second, penalties[b - 1], add_pen, drop_pen, k,
            best_wk, best_ku, alpha[b], True, emissions[b],
        )


@kernel(overloads="f64[2], i64[1]:ro*2, f64[1]:ro, f64, i64, f64[2], f64[1]*2, b[1]", cache=True, nogil=True)
def viterbi_12_witness(emissions, first, second, penalties, entry, k, alpha, best_wk, best_ku, used):
    """Return the optimum and mark known copies on one maximizing path.

    Deleting any unmarked founder cannot improve the unrestricted optimum
    and the witness remains available. Other tied paths do not matter.
    Trace one predecessor from each prefix table, with the same transition
    costs as _viterbi_12_step. No backward table or tie enumeration.
    """
    add_pen = max(0.0, entry)
    drop_pen = max(0.0, -entry)
    _forward_table(emissions, first, second, penalties, add_pen, drop_pen, k, alpha, best_wk, best_ku)
    n_pairs = len(first)
    last = emissions.shape[0] - 1
    state = np.argmax(alpha[last])
    optimum = alpha[last, state]
    used[:] = False
    for b in range(last, -1, -1):
        x, y = decode_state(state, first, second, n_pairs, k)
        if x < k:
            used[x] = True
        if y < k:
            used[y] = True
        if b == 0:
            break
        previous = alpha[b - 1]
        best = previous[state]
        c = penalties[b - 1]
        unknown = int(x == k) + int(y == k)
        for p in range(len(previous)):
            # The unchanged state has no penalty. Every other state
            # costs at least one switch, with possible entry/exit costs.
            if previous[p] - c <= best:
                continue
            u, v = decode_state(p, first, second, n_pairs, k)
            switches = 1 if u == x or u == y or v == x or v == y else 2
            change = unknown - int(u == k) - int(v == k)
            penalty = switches * c + (change * add_pen if change > 0 else -change * drop_pen)
            score = previous[p] - penalty
            if score > best:
                state, best = p, score
    return optimum


@kernel(
    overloads=(
        "f64[2], i64[1], i64[1], f64[1]:?, f64, i64, f64[2], f64[2], f64[1]*5",
        "f64[2], i64[1]:ro, i64[1]:ro, f64[1]:?, f64, i64, f64[2], f64[2], f64[1]*5",
    ),
    cache=True,
    nogil=True,
)
def viterbi_12_fb_inplace(
    emissions, first, second, penalties, entry, k, alpha, beta, best_wk, best_ku, g, g_wk, g_ku
):
    """Exact O(B * K^2) 1+2-homologue forward-backward max-marginal Viterbi on ``(n_bins, n_states)`` layout.

    Writes forward scores ``alpha`` and backward scores ``beta`` in place and returns the optimal
    path score ``v_star = max_st alpha[n_bins - 1, st]``.
    """
    n_bins, n_states = emissions.shape
    add_pen = max(0.0, entry)
    drop_pen = max(0.0, -entry)
    _forward_table(emissions, first, second, penalties, add_pen, drop_pen, k, alpha, best_wk, best_ku)

    v_star = -np.inf
    last = n_bins - 1
    a_last = alpha[last]
    b_last = beta[last]
    for st in range(n_states):
        b_last[st] = 0.0
        if a_last[st] > v_star:
            v_star = a_last[st]

    for b in range(n_bins - 2, -1, -1):
        b_next = beta[b + 1]
        em_next = emissions[b + 1]
        for st in range(n_states):
            g[st] = b_next[st] + em_next[st]
        _viterbi_12_step(
            g, first, second, penalties[b], drop_pen, add_pen, k,
            g_wk, g_ku, beta[b], False, g,
        )

    return v_star


@kernel(
    overloads=(
        "f64[2], i64[1], i64[1], f64[1]:?, f64, i64, i64, f64[1]*4",
        "f64[2], i64[1]:ro, i64[1]:ro, f64[1]:?, f64, i64, i64, f64[1]*4",
    ),
    cache=True,
    nogil=True,
)
def viterbi_12_fwd_excluding(emissions, first, second, penalties, entry, k, drop_r, cur, nxt, best_wk, best_ku):
    """Exact O(B * K^2) forward switching-Viterbi score with founder ``drop_r`` forbidden (D04-15).

    Mathematically identical to running full switching Viterbi on the ``(K - 1)``-row panel
    obtained by deleting row ``drop_r``, reusing the already-computed ``K``-row emission table.
    """
    n_bins, n_states = emissions.shape
    n_pairs = len(first)
    add_pen = entry if entry >= 0.0 else 0.0
    drop_pen = -entry if entry < 0.0 else 0.0

    em0 = emissions[0]
    for p in range(n_pairs):
        if first[p] == drop_r or second[p] == drop_r:
            cur[p] = -np.inf
        else:
            cur[p] = em0[p] - 2.0 * drop_pen
    for r in range(k):
        if r == drop_r:
            cur[n_pairs + r] = -np.inf
        else:
            cur[n_pairs + r] = em0[n_pairs + r] - add_pen - drop_pen
    cur[n_pairs + k] = em0[n_pairs + k] - 2.0 * add_pen

    for b in range(1, n_bins):
        _viterbi_12_step(
            cur, first, second, penalties[b - 1], add_pen, drop_pen, k,
            best_wk, best_ku, nxt, True, emissions[b],
        )
        for p in range(n_pairs):
            if first[p] == drop_r or second[p] == drop_r:
                nxt[p] = -np.inf
        nxt[n_pairs + drop_r] = -np.inf
        for st in range(n_states):
            cur[st] = nxt[st]

    v_star = -np.inf
    for st in range(n_states):
        if cur[st] > v_star:
            v_star = cur[st]
    return v_star
