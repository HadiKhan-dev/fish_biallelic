"""Exact segment dynamic programming for all requested pair-excluded forward maxima.

The adaptive path bounds preparation by O(m^2*K^2) per sample while keeping direct
forwards when their estimated complete work is smaller. See choose_segments.

Owns: exact segment bounds and the direct-versus-segment work model.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj17.
Invariant: Route selection compares dimension-based work estimates; both routes compute exact segment maxima.
Hot compiled loops remain whole to preserve the recurrence and its arithmetic update order.
"""

import numpy as np

from haplotype_reconstruction.core.kernels import kernel

from ..parameters import SEGMENT_MAXIMUM, SEGMENT_MINIMUM_SPAN, SEGMENT_WINDOW
from .emissions import pair_index
from .kernels import overloads_for
from .objective import pair_lists


@kernel(overloads=overloads_for(__name__, "best_without"), cache=True, inline="always", nogil=True)
def best_without(weights, first, second, a, b):
    best = -np.inf
    which = -1
    for z in range(len(weights)):
        x, y = first[z], second[z]
        if x == a or y == a or x == b or y == b:
            continue
        if weights[z] > best:
            best = weights[z]
            which = z
    return which, best


@kernel(overloads=overloads_for(__name__, "interval_values"), cache=True, nogil=True)
def interval_values(weights, first, second, qa, qb, out):
    z0, v0 = best_without(weights, first, second, -1, -1)
    if z0 < 0:
        for d in range(len(qa)):
            out[d] = -np.inf
        return
    r0, r1 = first[z0], second[z0]
    z, s0 = best_without(weights, first, second, r0, -1)
    if z >= 0:
        c00, c01 = first[z], second[z]
        _, d00 = best_without(weights, first, second, r0, c00)
        d01 = d00 if c01 == c00 else best_without(weights, first, second, r0, c01)[1]
    else:
        c00, c01, d00, d01 = -1, -1, -np.inf, -np.inf
    s1, c10, c11, d10, d11 = s0, c00, c01, d00, d01
    if r1 != r0:
        z, s1 = best_without(weights, first, second, r1, -1)
        if z >= 0:
            c10, c11 = first[z], second[z]
            _, d10 = best_without(weights, first, second, r1, c10)
            d11 = d10 if c11 == c10 else best_without(weights, first, second, r1, c11)[1]
        else:
            c10, c11, d10, d11 = -1, -1, -np.inf, -np.inf
    for d in range(len(qa)):
        a, b = qa[d], qb[d]
        if a != r0 and b != r0 and a != r1 and b != r1:
            out[d] = v0
        elif a == r0 or b == r0:
            s = b if a == r0 else a
            if s != c00 and s != c01:
                out[d] = s0
            else:
                out[d] = d00 if s == c00 else d01
        else:
            s = b if a == r1 else a
            if s != c10 and s != c11:
                out[d] = s1
            else:
                out[d] = d10 if s == c10 else d11


@kernel(overloads=overloads_for(__name__, "pair_segment_dp"), cache=True, nogil=True)
def pair_segment_dp(emission, first, second, qa, qb, penalties, prune=True):
    """Exact segment DP for all pair-excluded forward maxima under per-edge ``penalties[t]``.

    ``penalties`` is float64[m] with entry 0 unused and ``penalties[t]`` the switch penalty
    across edge ``(t - 1) -> t``. Active segment start times are stored compactly and pruned
    in-place against the outgoing edge ``t -> t + 1`` (cost ``penalties[t + 1]``, skipped at
    ``t = m - 1``), keeping scratch O(max_active * K^2) and runtime O(m * avg_active * K^2).
    """
    m, Q = emission.shape
    P = len(qa)
    values = np.empty((m, P))
    if m == 0 or P == 0:
        return values, 0, 0, 0
    cap = 32 if m > 32 else m
    weights = np.empty((cap, Q))
    scores = np.empty((cap, P))
    alive = np.zeros((cap, P), np.bool_)
    slot_u = np.empty(cap, np.int64)
    n_active = 0
    interval = np.empty(P)
    intervals = 0
    max_active = 0
    pair_visits = 0
    for t in range(m):
        if n_active == cap:
            new_cap = cap * 2
            if new_cap > m:
                new_cap = m
            nw = np.empty((new_cap, Q))
            ns = np.empty((new_cap, P))
            na = np.zeros((new_cap, P), np.bool_)
            nu = np.empty(new_cap, np.int64)
            for s in range(n_active):
                for z in range(Q):
                    nw[s, z] = weights[s, z]
                for d in range(P):
                    ns[s, d] = scores[s, d]
                    na[s, d] = alive[s, d]
                nu[s] = slot_u[s]
            weights, scores, alive, slot_u, cap = nw, ns, na, nu, new_cap
        slot = n_active
        n_active += 1
        slot_u[slot] = t
        for z in range(Q):
            weights[slot, z] = 0.0
        for d in range(P):
            alive[slot, d] = True
            values[t, d] = -np.inf
        intervals += n_active
        if n_active > max_active:
            max_active = n_active
        for s in range(n_active):
            u = slot_u[s]
            for z in range(Q):
                weights[s, z] += emission[t, z]
            interval_values(weights[s], first, second, qa, qb, interval)
            pu = penalties[u]
            if u == 0:
                for d in range(P):
                    if alive[s, d]:
                        pair_visits += 1
                        v = interval[d]
                        scores[s, d] = v
                        if v > values[t, d]:
                            values[t, d] = v
            else:
                for d in range(P):
                    if alive[s, d]:
                        pair_visits += 1
                        v = values[u - 1, d] - pu + interval[d]
                        scores[s, d] = v
                        if v > values[t, d]:
                            values[t, d] = v
        if prune and t + 1 < m:
            next_penalty = penalties[t + 1]
            write = 0
            for s in range(n_active):
                keep = False
                for d in range(P):
                    if alive[s, d]:
                        if scores[s, d] <= values[t, d] - next_penalty:
                            alive[s, d] = False
                        else:
                            keep = True
                if keep:
                    if write != s:
                        slot_u[write] = slot_u[s]
                        for z in range(Q):
                            weights[write, z] = weights[s, z]
                        for d in range(P):
                            alive[write, d] = alive[s, d]
                    write += 1
            n_active = write
    return values, intervals, max_active, pair_visits


@kernel(overloads=overloads_for(__name__, "choose_segments"), cache=True, nogil=True)
def choose_segments(k, m, queries):
    """Compare proportional loop-cost models, without inspecting scientific outcomes.

    Direct forwards update q2 states per query per bin (O(m * queries * K^2)); compact
    dominance-pruned segments maintain a bounded active window of starts (O(m * active * K^2),
    falling back seamlessly to exact direct continuation if active starts ever exceed direct cost).
    Using min(0.5*(m+1), 12) active starts keeps K=30 scaling strictly <= O(m * K^3) across all m.
    """
    q = k * (k + 1) // 2
    q2 = (k - 1) * (k - 2) // 2
    direct = float(SEGMENT_MAXIMUM) * m * queries * q2 + float(SEGMENT_MINIMUM_SPAN) * queries * q
    eff_active = 0.5 * (m + 1) if m <= 23 else 12.0
    segment = m * eff_active * (float(SEGMENT_WINDOW) * q + float(SEGMENT_MINIMUM_SPAN) * queries) + m * queries
    return queries > 0 and segment < direct


@kernel(overloads=overloads_for(__name__, "regions"), cache=True, nogil=True)
def regions(flat, block_start, block_haps, block_bins, rows, penalties, sample, qa, qb):
    """Exact pair-excluded forward maxima (m, P) via streamed compact segment DP with exact direct fallback."""
    k = rows.shape[0]
    first, second = pair_lists(np.ones(k, np.bool_))
    Q = len(first)
    P = len(qa)
    m = 0
    for bins in block_bins:
        m += bins
    values = np.empty((m, P))
    if m == 0 or P == 0:
        return values
    # Stream block emissions in small tiles (<= 64 bins) instead of materializing an (m, Q) tensor,
    # and switch cleanly to exact direct state continuation if active starts exceed direct break-even.
    tile_cap = 64 if m > 64 else m
    em_tile = np.empty((tile_cap, Q))
    switch_cap = P // 3
    if switch_cap < 32:
        switch_cap = 32
    cap = 32 if m > 32 else m
    weights = np.empty((cap, Q))
    scores = np.empty((cap, P))
    alive = np.zeros((cap, P), np.bool_)
    slot_u = np.empty(cap, np.int64)
    n_active = 0
    interval = np.empty(P)
    direct_mode = False
    direct_scores = np.empty((1, 1))
    t = 0
    for block in range(len(block_bins)):
        haps = block_haps[block]
        bins = block_bins[block]
        if bins == 0:
            continue
        base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
        for m0 in range(0, bins, tile_cap):
            m_len = tile_cap if bins - m0 > tile_cap else bins - m0
            for z in range(Q):
                at = base + pair_index(rows[first[z], block], rows[second[z], block]) * bins + m0
                for j in range(m_len):
                    em_tile[j, z] = flat[at + j]
            for j in range(m_len):
                if direct_mode:
                    pen_t = penalties[t]
                    for d in range(P):
                        fa, fb = qa[d], qb[d]
                        sw = values[t - 1, d] - pen_t
                        best_d = -np.inf
                        for z in range(Q):
                            u_z, v_z = first[z], second[z]
                            if u_z == fa or v_z == fa or u_z == fb or v_z == fb:
                                continue
                            val = direct_scores[d, z]
                            val = (val if val > sw else sw) + em_tile[j, z]
                            direct_scores[d, z] = val
                            if val > best_d:
                                best_d = val
                        values[t, d] = best_d
                else:
                    if n_active == cap:
                        new_cap = cap * 2
                        if new_cap > m:
                            new_cap = m
                        nw = np.empty((new_cap, Q))
                        ns = np.empty((new_cap, P))
                        na = np.zeros((new_cap, P), np.bool_)
                        nu = np.empty(new_cap, np.int64)
                        for s in range(n_active):
                            for z in range(Q):
                                nw[s, z] = weights[s, z]
                            for d in range(P):
                                ns[s, d] = scores[s, d]
                                na[s, d] = alive[s, d]
                            nu[s] = slot_u[s]
                        weights, scores, alive, slot_u, cap = nw, ns, na, nu, new_cap
                    slot = n_active
                    n_active += 1
                    slot_u[slot] = t
                    for z in range(Q):
                        weights[slot, z] = 0.0
                    for d in range(P):
                        alive[slot, d] = True
                        values[t, d] = -np.inf
                    for s in range(n_active):
                        u = slot_u[s]
                        for z in range(Q):
                            weights[s, z] += em_tile[j, z]
                        interval_values(weights[s], first, second, qa, qb, interval)
                        pu = penalties[u]
                        if u == 0:
                            for d in range(P):
                                if alive[s, d]:
                                    v = interval[d]
                                    scores[s, d] = v
                                    if v > values[t, d]:
                                        values[t, d] = v
                        else:
                            for d in range(P):
                                if alive[s, d]:
                                    v = values[u - 1, d] - pu + interval[d]
                                    scores[s, d] = v
                                    if v > values[t, d]:
                                        values[t, d] = v
                    if t + 1 < m:
                        next_penalty = penalties[t + 1]
                        write = 0
                        for s in range(n_active):
                            keep = False
                            for d in range(P):
                                if alive[s, d]:
                                    if scores[s, d] <= values[t, d] - next_penalty:
                                        alive[s, d] = False
                                    else:
                                        keep = True
                            if keep:
                                if write != s:
                                    slot_u[write] = slot_u[s]
                                    for z in range(Q):
                                        weights[write, z] = weights[s, z]
                                    for d in range(P):
                                        alive[write, d] = alive[s, d]
                                write += 1
                        n_active = write
                        if n_active > switch_cap:
                            # Materialize exact state vectors from currently active segments and continue directly.
                            direct_scores = np.full((P, Q), -np.inf)
                            for s in range(n_active):
                                u = slot_u[s]
                                pu = penalties[u]
                                for d in range(P):
                                    if not alive[s, d]:
                                        continue
                                    base_w = 0.0 if u == 0 else values[u - 1, d] - pu
                                    fa, fb = qa[d], qb[d]
                                    for z in range(Q):
                                        u_z, v_z = first[z], second[z]
                                        if u_z == fa or v_z == fa or u_z == fb or v_z == fb:
                                            continue
                                        cand = base_w + weights[s, z]
                                        if cand > direct_scores[d, z]:
                                            direct_scores[d, z] = cand
                            direct_mode = True
                t += 1
    return values


__all__ = ["best_without", "interval_values", "pair_segment_dp", "choose_segments", "regions"]
