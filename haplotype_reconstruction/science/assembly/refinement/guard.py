"""The coarse-move guard ("shared junction"): switch events of sample paths and shared savings.

Owns local tracebacks and the shared-switch charge; never decides a count.
Overlap marking uses a two-pass linear sweep-line per sorted transition group, preserving exact sharing.
Method: docs/methods/founder_refinement.md#shared-switch-guard (RC08).

A long founder edit (a coarse move copying an L1 span) can raise F by letting several samples drop
the switch of a crossover they share (descendants of one meiosis carry the same breakpoint),
turning the founder into an artificial recombinant. A coarse move that lowers the genotype fit
E = F + switch cost (of the samples' lexicographic maximum paths) is refused unless its F gain
exceeds the acceptance tolerance once every saved switch at a shared one-way junction is
uncredited: dF - C_shared > TOL, C_shared = sum over samples of min(switch cost the sample saves,
the cost of its removed switch events at shared one-way junctions). Switch costs are map-derived
per-homologue costs (objective.py); an event changing both homologues costs 2c.
A removed event is a founder transition u -> v of one homologue; it is one-way unless it leaves the edited founder
and the same path later rejoins it (an excursion of the founder's own carrier, the signature of a row that is
wrong there: descendants sharing both breakpoints of a short double crossover is improbable under
crossover interference); it is shared when another sample's one-way removed event is the same
transition with an overlapping evidence interval (the stretch between the sample's nearest
informative sites where u and v differ). Moves that do not lower E, and moves whose gain comes from
switch savings at unshared junctions or from excursions, pass. The acceptance pass
(acceptance._uncredited_switches) traces the paths with and without the move.

Event identity: the traceback places a switch at one site of the stretch where the two
states' genotypes are equal for the sample (or the sample has no evidence), and which site it picks there follows
exact float ties. Removed events are therefore compared by (transition, evidence interval): every event's site is
moved to the leftmost site of its interval (canonical_sites) before the set difference, using the alleles of the
panel the path was traced on (with or without the move).
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel, ro_view

from ..prepared import ASSEMBLY_CODES
from .emissions import CENTER
from .objective import _LEX_COST_EPS, lex_better, pair_code7, row_max, unordered_pairs
from .overloads import overloads_for
from .window import (
    _LOCAL_PROBE,
    BASE,
    COST_ORIENT,
    FIRST,
    FOUNDERS,
    LAST,
    LENGTH,
    RESIDENT,
    SITES,
    _edge_cost,
    _hazard_sum,
    _hazard_sum_direct,
    _resolve_stream_bounds,
    _ro_win,
    capacity,
    cover,
    gap_cost,
    locate,
    site_logs,
    skipped,
)
from .window import site_cost as cost_at


@kernel(overloads=overloads_for(__name__, "_lex_take"), inline="always", nogil=True)
def _lex_take(v, k, w, l, reverse):
    """(v, k) replaces the running lexicographic maximum (w, l): strictly better under ULP-immune
    Lagrangian tie-break, or (under the convention reversal) exactly equal (the last state among ties)."""
    if not math.isfinite(w):
        return math.isfinite(v) or (reverse and v == w and k == l)
    if not math.isfinite(v):
        return False
    dv = (v - w) - _LEX_COST_EPS * (k - l)
    return dv > 0.0 or (dv == 0.0 and (k < l or (reverse and k == l)))


# Distinguishing LLR wall (nats) above which a boundary site acts as a hard interval stop (D07-11).
# Calibrated below the single-site centred robust ceiling (~1.99 nats) so a single clean high-depth
# SNP (>= 1.4 nats, >= 4:1 LR) is 100% opaque (O(1) fast path, zero leakage on disjoint intervals),
# while weak/low-depth reads (0..1.4 nats) transition C^1-smoothly.
_GUARD_WALL_HI = 1.4
# Cap on weak distinguishing sites walked past a permeable boundary so soft flanks stay O(1) per event.
_GUARD_SOFT_WALK_CAP = np.int64(64)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _guard_smoothstep(x):
    """C^1 cubic Hermite smoothstep clamped to [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _site_uv_evidence(win, s, site, hu, hv, hp):
    """Distinguishing log-likelihood spread |e(u, p) - e(v, p)| for sample ``s`` at ``site`` (D07-11)."""
    e = np.empty(ASSEMBLY_CODES)
    fj, kj, rj = locate(win, s, site)
    if not site_logs(win, s, fj, kj, rj, e):
        return 0.0
    if hp >= 0:
        cu = pair_code7(hu, hp)
        cv = pair_code7(hv, hp)
        return abs(e[cu] - e[cv])
    if hu >= 0 and hv >= 0:
        d0 = abs(e[pair_code7(hu, np.int16(0))] - e[pair_code7(hv, np.int16(0))])
        d1 = abs(e[pair_code7(hu, np.int16(1))] - e[pair_code7(hv, np.int16(1))])
        return d0 if d0 > d1 else d1
    mn = e[0]
    mx = e[0]
    if e[1] < mn:
        mn = e[1]
    if e[1] > mx:
        mx = e[1]
    if e[2] < mn:
        mn = e[2]
    if e[2] > mx:
        mx = e[2]
    return mx - mn


# Initial per-sample event buffer cap in path_switch_events (2-tier allocation): typical paths have
# 0-8 switches; capping initial buffers at 64 cuts peak RAM by 100-1000x (1.5-6.1 GiB -> ~1 MiB)
# while rare samples with >64 events are retraced cleanly into an exact CSR buffer (sum(ev_s)).
_EVENT_INITIAL_CAP = 64
# Target cap on simultaneous per-thread Viterbi traceback scratch across active prange samples.
# Combined with 2-bit route packing (4 states/byte, ~193 B/site at K=30), this bounds peak scratch
# to <= 256 MiB (down from ~41.1 GB at T=76, width=1M, K=30) with bit-identical tracebacks.
_TRACE_SCRATCH_BUDGET_BYTES = 256 << 20


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _trace_sample_batch(width, founders, states, budget):
    """Maximum concurrent samples in _trace_one_sample keeping total scratch <= budget (min 1)."""
    route_cols = (states + 3) >> 2
    if route_cols < 1:
        route_cols = 1
    per_sample = width * (route_cols + 2 * founders + 16)
    if per_sample <= 0 or budget <= 0:
        return np.int64(1)
    batch = budget // per_sample
    return batch if batch >= 1 else np.int64(1)


@kernel(overloads=(), cache=True, nogil=True)
def _trace_one_sample(
    i,
    s,
    haps,
    leaves,
    win,
    offsets,
    f_start,
    fcnt_start,
    g_end,
    gcnt_end,
    a,
    c,
    lo,
    hi,
    width,
    founders,
    states,
    first,
    second,
    index,
    focal,
    p1,
    p2,
    rows,
    reverse,
    use_stream_scan,
    reverse_win,
    ev,
    kept,
    hazards,
    sites_total,
    K_cost,
    cap,
    start_state,
    end_state,
    total,
    counts,
    out_events,
    out_costs,
    mat_block,
    suf_perm,
    bound_site,
    haz_tree,
    haz_leaves,
):
    """Forward lexicographic Viterbi and traceback for one sample ``s`` into ``out_events[:cap]``."""
    route_cols = (states + 3) >> 2
    if route_cols < 1:
        route_cols = 1
    route = np.zeros((width, route_cols), np.uint8)
    partner = np.empty((width, founders), np.int16)
    source = np.full(width, -1, np.int64)
    site_cost = np.zeros(width)
    R = np.empty(founders)
    Rc = np.empty(founders)
    Ry = np.zeros(founders, np.int64)
    e = np.empty(ASSEMBLY_CODES)
    row = f_start[i].copy()
    cst = fcnt_start[i].copy()
    seen = False
    last = np.int64(-1)
    mass = 0.0
    nxt = sites_total
    if use_stream_scan:
        if not reverse_win:
            last = bound_site
            seen = last >= 0
            if seen and lo - last <= _LOCAL_PROBE:
                for t in range(last + 1, lo):
                    mass += hazards[t]
        else:
            nxt = bound_site
    for b in range(a, c):
        override = focal >= 0 and p1 <= b < p2
        use_perm = b >= mat_block
        r = rows[b - p1] if override else 0
        leaf = leaves[b]
        base = offsets[b]
        for j in range(offsets[b], offsets[b + 1]):
            if use_stream_scan and not reverse_win and seen and j - last <= _LOCAL_PROBE:
                mass += hazards[j]
            fj, kj, rj = locate(win, s, j)
            if not site_logs(win, s, fj, kj, rj, e):
                continue
            if use_stream_scan:
                if not reverse_win:
                    if not seen:
                        cj = np.float32(np.inf)
                    elif j - last > _LOCAL_PROBE:
                        if haz_leaves > 0:
                            mass = _hazard_sum(hazards, haz_tree, haz_leaves, last + 1, j + 1)
                        else:
                            mass = _hazard_sum_direct(hazards, last + 1, j + 1)
                        cj = _edge_cost(win[0], win[1], hazards, s, last, j, mass, K_cost, gap_cost(mass, K_cost))
                    else:
                        cj = _edge_cost(win[0], win[1], hazards, s, last, j, mass, K_cost, gap_cost(mass, K_cost))
                    seen = True
                    last = j
                    mass = 0.0
                else:
                    if nxt >= sites_total:
                        cj = np.float32(np.inf)
                    elif nxt - fj > _LOCAL_PROBE:
                        if haz_leaves > 0:
                            rmass = _hazard_sum(hazards, haz_tree, haz_leaves, fj + 1, nxt + 1)
                        else:
                            rmass = _hazard_sum_direct(hazards, fj + 1, nxt + 1)
                        cj = _edge_cost(win[0], win[1], hazards, s, fj, nxt, rmass, K_cost, gap_cost(rmass, K_cost))
                    else:
                        rmass = 0.0
                        for t in range(fj + 1, nxt + 1):
                            rmass += hazards[t]
                        cj = _edge_cost(win[0], win[1], hazards, s, fj, nxt, rmass, K_cost, gap_cost(rmass, K_cost))
                    nxt = fj
            else:
                cj = cost_at(win, s, fj, kj, rj)
            if cj < np.inf:
                G = -np.inf
                Gc = 0.0
                Gq = 0
                for x in range(founders):
                    R[x] = -np.inf
                    Rc[x] = 0.0
                for q in range(states):
                    x = first[q]
                    y = second[q]
                    v = row[q]
                    k = cst[q]
                    if _lex_take(v, k, G, Gc, reverse):
                        G, Gc, Gq = v, k, q
                    if _lex_take(v, k, R[x], Rc[x], reverse):
                        R[x], Rc[x], Ry[x] = v, k, y
                    if x != y and _lex_take(v, k, R[y], Rc[y], reverse):
                        R[y], Rc[y], Ry[y] = v, k, x
                source[j - lo] = Gq
                site_cost[j - lo] = cj
                for x in range(founders):
                    partner[j - lo, x] = Ry[x]
                both = G - 2.0 * cj
                both_c = Gc + 2.0 * cj
                for q in range(states):
                    x = first[q]
                    y = second[q]
                    v = row[q]
                    k = cst[q]
                    taken = 0
                    if _lex_take(R[y], Rc[y], R[x], Rc[x], reverse):
                        w, wc, wr = R[y] - cj, Rc[y] + cj, 2
                    else:
                        w, wc, wr = R[x] - cj, Rc[x] + cj, 1
                    if lex_better(w, wc, v, k):
                        v, k, taken = w, wc, wr
                    if lex_better(both, both_c, v, k):
                        v, k, taken = both, both_c, 3
                    row[q] = v
                    cst[q] = k
                    if taken != 0:
                        b_idx = q >> 2
                        route[j - lo, b_idx] = route[j - lo, b_idx] | np.uint8(taken << ((q & 3) << 1))
            for q in range(states):
                x = first[q]
                y = second[q]
                if use_perm:
                    if override:
                        d = pair_code7(
                            leaf[r, j - base] if x == focal else haps[suf_perm[x], j],
                            leaf[r, j - base] if y == focal else haps[suf_perm[y], j],
                        )
                    else:
                        d = pair_code7(haps[suf_perm[x], j], haps[suf_perm[y], j])
                elif override:
                    d = pair_code7(
                        leaf[r, j - base] if x == focal else haps[x, j],
                        leaf[r, j - base] if y == focal else haps[y, j],
                    )
                else:
                    d = pair_code7(haps[x, j], haps[y, j])
                row[q] += e[d] - CENTER
        m = row_max(row)
        if math.isfinite(m):
            for q in range(states):
                row[q] -= m
    best_value = -np.inf
    best_cnt = 0.0
    end = 0
    for q in range(states):
        v = row[q] + g_end[i, q]
        k = cst[q] + gcnt_end[i, q]
        if _lex_take(v, k, best_value, best_cnt, reverse):
            best_value = v
            best_cnt = k
            end = q
    q = end
    nev = 0
    spent = 0.0
    for j in range(hi - 1, lo - 1, -1):
        if source[j - lo] < 0:
            continue
        taken = (np.int64(route[j - lo, q >> 2]) >> ((q & 3) << 1)) & 3
        if taken == 0:
            continue
        x = first[q]
        y = second[q]
        if taken == 1:
            before = index[x, partner[j - lo, x]]
        elif taken == 2:
            before = index[y, partner[j - lo, y]]
        else:
            before = source[j - lo]
        cost_ev = site_cost[j - lo] * (2.0 if taken == 3 else 1.0)
        if nev < cap:
            out_events[nev, 0] = j
            out_events[nev, 1] = before
            out_events[nev, 2] = q
            out_costs[nev] = cost_ev
        spent += cost_ev
        nev += 1
        q = before
    start_state[i] = q
    end_state[i] = end
    counts[i] = nev
    total[i] = fcnt_start[i, q] + spent + gcnt_end[i, end]


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _trace_batch_initial_par(
    c0,
    c1,
    samples,
    haps,
    leaves,
    win,
    offsets,
    f_start,
    fcnt_start,
    g_end,
    gcnt_end,
    a,
    c,
    lo,
    hi,
    width,
    founders,
    states,
    first,
    second,
    index,
    focal,
    p1,
    p2,
    rows,
    reverse,
    use_stream_scan,
    reverse_win,
    ev,
    kept,
    hazards,
    sites_total,
    K_cost,
    cap,
    start_state,
    end_state,
    total,
    counts,
    events,
    event_costs,
    mat_block,
    suf_perm,
    stream_bound,
    haz_tree,
    haz_leaves,
):
    """Run one parallel batch ``[c0, c1)`` of initial ``_trace_one_sample`` calls."""
    for k_i in prange(c1 - c0):
        i = np.int64(c0 + k_i)
        b_site = stream_bound[i] if use_stream_scan else np.int64(-1)
        _trace_one_sample(
            i, samples[i], haps, leaves, win, offsets, f_start, fcnt_start, g_end, gcnt_end,
            a, c, lo, hi, width, founders, states, first, second, index, focal, p1, p2, rows,
            reverse, use_stream_scan, reverse_win, ev, kept, hazards, sites_total, K_cost, cap,
            start_state, end_state, total, counts, events[i], event_costs[i], mat_block, suf_perm,
            b_site, haz_tree, haz_leaves,
        )


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _trace_batch_overflow_par(
    c0,
    c1,
    overflow,
    ev_offsets,
    samples,
    haps,
    leaves,
    win,
    offsets,
    f_start,
    fcnt_start,
    g_end,
    gcnt_end,
    a,
    c,
    lo,
    hi,
    width,
    founders,
    states,
    first,
    second,
    index,
    focal,
    p1,
    p2,
    rows,
    reverse,
    use_stream_scan,
    reverse_win,
    ev,
    kept,
    hazards,
    sites_total,
    K_cost,
    start_state,
    end_state,
    total,
    counts,
    ev_flat,
    cost_flat,
    mat_block,
    suf_perm,
    stream_bound,
    haz_tree,
    haz_leaves,
):
    """Run one parallel batch ``[c0, c1)`` of overflow-retrace ``_trace_one_sample`` calls."""
    for k_i in prange(c1 - c0):
        idx = np.int64(overflow[c0 + k_i])
        o0 = ev_offsets[idx]
        o1 = ev_offsets[idx + 1]
        b_site_ov = stream_bound[idx] if use_stream_scan else np.int64(-1)
        _trace_one_sample(
            idx, samples[idx], haps, leaves, win, offsets, f_start, fcnt_start, g_end, gcnt_end,
            a, c, lo, hi, width, founders, states, first, second, index, focal, p1, p2, rows,
            reverse, use_stream_scan, reverse_win, ev, kept, hazards, sites_total, K_cost, np.int64(o1 - o0),
            start_state, end_state, total, counts, ev_flat[o0:o1], cost_flat[o0:o1], mat_block, suf_perm,
            b_site_ov, haz_tree, haz_leaves,
        )


@kernel(overloads=(), cache=True, nogil=True)
def _path_switch_events_impl(
    haps,
    leaves,
    win,
    offsets,
    f_start,
    fcnt_start,
    g_end,
    gcnt_end,
    a,
    c,
    samples,
    focal,
    p1,
    p2,
    rows,
    reverse,
    mat_block,
    suf_perm,
):
    """Internal path_switch_events reading logical row ``suf_perm[x]`` for blocks ``>= mat_block``.

    Returns exact CSR event storage ``(start_state, end_state, total, counts, ev_offsets, ev_flat, cost_flat)``
    of length ``sum(counts)`` (avoiding dense ``n * max_ev`` padding when one sample overflows
    ``_EVENT_INITIAL_CAP``) and chunks parallel tracebacks so simultaneous scratch stays within
    ``_TRACE_SCRATCH_BUDGET_BYTES``.
    """
    founders = np.int64(len(haps))
    first, second = unordered_pairs(founders)
    states = np.int64(len(first))
    n = np.int64(len(samples))
    lo, hi = offsets[a], offsets[c]
    width = np.int64(max(hi - lo, 1))
    cap = np.int64(width if width < _EVENT_INITIAL_CAP else _EVENT_INITIAL_CAP)
    start_state = np.empty(n, np.int64)
    end_state = np.empty(n, np.int64)
    total = np.empty(n)
    counts = np.zeros(n, np.int64)
    if n == 0:
        return (
            start_state,
            end_state,
            total,
            counts,
            np.zeros(1, np.int64),
            np.empty((0, 3), np.int64),
            np.empty(0, np.float64),
        )
    events = np.empty((n, cap, 3), np.int64)
    event_costs = np.empty((n, cap))
    meta = win[8]
    reverse_win = win[9]
    use_stream_scan = False
    if meta[RESIDENT] == 0 and hi > lo:
        s_lo = samples[0]
        s_hi = samples[0]
        for i in range(1, n):
            sv = samples[i]
            if sv < s_lo:
                s_lo = sv
            if sv > s_hi:
                s_hi = sv
        s_hi += 1
        sites_total = meta[SITES]
        f_lo, f_hi = (sites_total - hi, sites_total - lo) if reverse_win else (lo, hi)
        already = (
            meta[LENGTH] > 0
            and f_lo >= meta[BASE]
            and f_hi <= meta[BASE] + meta[LENGTH]
            and s_lo >= meta[FIRST]
            and s_hi <= meta[LAST]
            and meta[COST_ORIENT] == (1 if reverse_win else 0)
        )
        if not already:
            # Never clobber a caller's wider cached sample window with a narrow subset cover().
            wider_cached = meta[LENGTH] > 0 and (meta[LAST] - meta[FIRST]) > (s_hi - s_lo)
            if not wider_cached and hi - lo <= capacity(win) and (s_hi - s_lo) <= max(2 * n, 32):
                cover(win, lo, hi, s_lo, s_hi, np.bool_(False))
            else:
                use_stream_scan = True
    index = np.empty((founders, founders), np.int64)
    for q in range(len(first)):
        index[first[q], second[q]] = q
        index[second[q], first[q]] = q
    ev = win[0]
    kept = win[1]
    hazards = win[3]
    sites_total = meta[SITES]
    K_cost = float(meta[FOUNDERS])
    if use_stream_scan:
        stream_bound, haz_tree, haz_leaves = _resolve_stream_bounds(
            ev, kept, hazards, samples, lo, sites_total, reverse_win
        )
    else:
        stream_bound = np.empty(0, np.int64)
        haz_tree = np.empty(0, np.float64)
        haz_leaves = np.int64(0)
    batch = _trace_sample_batch(width, founders, states, np.int64(_TRACE_SCRATCH_BUDGET_BYTES))
    if batch <= 1 or n <= 1:
        for i in range(n):
            ii = np.int64(i)
            b_site = stream_bound[ii] if use_stream_scan else np.int64(-1)
            _trace_one_sample(
                ii, samples[ii], haps, leaves, win, offsets, f_start, fcnt_start, g_end, gcnt_end,
                a, c, lo, hi, width, founders, states, first, second, index, focal, p1, p2, rows,
                reverse, use_stream_scan, reverse_win, ev, kept, hazards, sites_total, K_cost, cap,
                start_state, end_state, total, counts, events[ii], event_costs[ii], mat_block, suf_perm,
                b_site, haz_tree, haz_leaves,
            )
    else:
        for c0 in range(0, n, batch):
            c1 = c0 + batch if c0 + batch < n else n
            _trace_batch_initial_par(
                np.int64(c0), np.int64(c1), samples, haps, leaves, win, offsets, f_start, fcnt_start, g_end, gcnt_end,
                a, c, lo, hi, width, founders, states, first, second, index, focal, p1, p2, rows,
                reverse, use_stream_scan, reverse_win, ev, kept, hazards, sites_total, K_cost, cap,
                start_state, end_state, total, counts, events, event_costs, mat_block, suf_perm,
                stream_bound, haz_tree, haz_leaves,
            )
    ev_offsets = np.empty(n + 1, np.int64)
    ev_offsets[0] = 0
    n_over = 0
    for i in range(n):
        c_i = counts[i]
        ev_offsets[i + 1] = ev_offsets[i] + c_i
        if c_i > cap:
            n_over += 1
    total_ev = ev_offsets[n]
    ev_flat = np.empty((total_ev, 3), np.int64)
    cost_flat = np.empty(total_ev, np.float64)
    if n_over == 0:
        for i in range(n):
            o0 = ev_offsets[i]
            c_i = counts[i]
            for ev_i in range(c_i):
                ev_flat[o0 + ev_i, 0] = events[i, ev_i, 0]
                ev_flat[o0 + ev_i, 1] = events[i, ev_i, 1]
                ev_flat[o0 + ev_i, 2] = events[i, ev_i, 2]
                cost_flat[o0 + ev_i] = event_costs[i, ev_i]
    else:
        overflow = np.empty(n_over, np.int64)
        pos_ov = 0
        for i in range(n):
            c_i = counts[i]
            if c_i <= cap:
                o0 = ev_offsets[i]
                for ev_i in range(c_i):
                    ev_flat[o0 + ev_i, 0] = events[i, ev_i, 0]
                    ev_flat[o0 + ev_i, 1] = events[i, ev_i, 1]
                    ev_flat[o0 + ev_i, 2] = events[i, ev_i, 2]
                    cost_flat[o0 + ev_i] = event_costs[i, ev_i]
            else:
                overflow[pos_ov] = i
                pos_ov += 1
        if batch <= 1 or n_over <= 1:
            for ov in range(n_over):
                idx = np.int64(overflow[ov])
                o0 = ev_offsets[idx]
                o1 = ev_offsets[idx + 1]
                b_site_ov = stream_bound[idx] if use_stream_scan else np.int64(-1)
                _trace_one_sample(
                    idx, samples[idx], haps, leaves, win, offsets, f_start, fcnt_start, g_end, gcnt_end,
                    a, c, lo, hi, width, founders, states, first, second, index, focal, p1, p2, rows,
                    reverse, use_stream_scan, reverse_win, ev, kept, hazards, sites_total, K_cost, np.int64(o1 - o0),
                    start_state, end_state, total, counts, ev_flat[o0:o1], cost_flat[o0:o1], mat_block, suf_perm,
                    b_site_ov, haz_tree, haz_leaves,
                )
        else:
            for c0 in range(0, n_over, batch):
                c1 = c0 + batch if c0 + batch < n_over else n_over
                _trace_batch_overflow_par(
                    np.int64(c0), np.int64(c1), overflow, ev_offsets, samples, haps, leaves, win, offsets,
                    f_start, fcnt_start, g_end, gcnt_end, a, c, lo, hi, width, founders, states, first, second,
                    index, focal, p1, p2, rows, reverse, use_stream_scan, reverse_win, ev, kept, hazards,
                    sites_total, K_cost, start_state, end_state, total, counts, ev_flat, cost_flat, mat_block,
                    suf_perm, stream_bound, haz_tree, haz_leaves,
                )
    return start_state, end_state, total, counts, ev_offsets, ev_flat, cost_flat


@kernel(overloads=overloads_for(__name__, "path_switch_events"), cache=True, nogil=True)
def path_switch_events(
    haps, leaves, win, offsets, f_start, fcnt_start, g_end, gcnt_end, a, c, samples, focal, p1, p2, rows, reverse
):
    """Switch events of each listed sample's lexicographic maximum path on blocks [a, c).

    The path is the traceback of the accumulators of messages_lex (maximum score, then the lowest
    switch cost among exact maxima) started from the current messages f_start / fcnt_start at
    boundary a and closed by g_end / gcnt_end at boundary c (one row per listed sample). With
    focal >= 0 founder focal's rows are replaced on blocks [p1, p2) by `rows`. Per site and state
    the traceback keeps the route taken (stay; one homologue from the founder maximum R[x] of the
    state's first or second founder, whose partner is recorded; both from the overall maximum),
    first state among exact ties (last under the convention reversal). Returns the path's state at
    boundaries a and c, its whole switch cost (prefix and suffix costs from the messages), its
    number of events inside [a, c), the events (site, state before, state after) and their costs
    (c at the site per changed homologue). The window covers [a, c) first (a longer stretch is read
    beyond its capacity through the exact fallback).

    Production callers (``acceptance._uncredited_switches_impl``) call ``_path_switch_events_impl``
    directly to consume exact CSR storage without dense ``n * max_ev`` padding; this public wrapper
    materializes the dense 3-D compatibility view for existing callers and tests."""
    start_state, end_state, total, counts, ev_offsets, ev_flat, cost_flat = _path_switch_events_impl(
        haps,
        leaves,
        win,
        offsets,
        f_start,
        fcnt_start,
        g_end,
        gcnt_end,
        a,
        c,
        samples,
        focal,
        p1,
        p2,
        rows,
        reverse,
        np.int64(len(offsets)),
        np.arange(len(haps), dtype=np.int64),
    )
    n = len(samples)
    width = max(offsets[c] - offsets[a], 1)
    out_cap = width if width < _EVENT_INITIAL_CAP else _EVENT_INITIAL_CAP
    for i in range(n):
        if counts[i] > out_cap:
            out_cap = counts[i]
    dense_events = np.empty((n, out_cap, 3), np.int64)
    dense_costs = np.empty((n, out_cap), np.float64)
    for i in range(n):
        o0 = ev_offsets[i]
        c_i = counts[i]
        for ev_i in range(c_i):
            dense_events[i, ev_i, 0] = ev_flat[o0 + ev_i, 0]
            dense_events[i, ev_i, 1] = ev_flat[o0 + ev_i, 1]
            dense_events[i, ev_i, 2] = ev_flat[o0 + ev_i, 2]
            dense_costs[i, ev_i] = cost_flat[o0 + ev_i]
    return start_state, end_state, total, counts, dense_events, dense_costs


_path_switch_events_kernel = path_switch_events


def path_switch_events(
    haps, leaves, win, offsets, f_start, fcnt_start, g_end, gcnt_end, a, c, samples, focal, p1, p2, rows, reverse
):
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _path_switch_events_kernel(
        haps, leaves, _ro_win(win), ro_view(offsets), f_start, fcnt_start, g_end, gcnt_end,
        a, c, samples, focal, p1, p2, rows, reverse,
    )


path_switch_events.__doc__ = _path_switch_events_kernel.__doc__
path_switch_events.kernel_declaration = _path_switch_events_kernel.kernel_declaration  # type: ignore[attr-defined]
path_switch_events.overloads = _path_switch_events_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "transition_intervals"), cache=True, nogil=True)
def transition_intervals(haps, win, samples, from_founder, to_founder, sites, lo_site, hi_site):
    """Evidence interval (lo, hi] of founder transitions in sample paths.

    For the transition of sample samples[e] from founder from_founder[e] to to_founder[e] placed at
    site sites[e], lo is the last site before it and hi the first site at or after it where the
    sample is informative and the two founders carry different alleles (lo_site - 1 and hi_site
    when there is none inside [lo_site, hi_site)). The sample's data cannot place the breakpoint
    elsewhere than in (lo, hi]: inside it the two paths have equal emissions."""
    n = len(samples)
    if n == 0:
        return np.empty((0, 2), np.int64)
    lo_i = np.int64(lo_site)
    hi_i = np.int64(hi_site)
    if hi_i <= lo_i:
        out = np.empty((n, 2), np.int64)
        for e in range(n):
            out[e, 0] = lo_i - 1
            out[e, 1] = hi_i
        return out
    ent_partner = np.full(n, -1, np.int64)
    suf_perm = np.arange(haps.shape[0], dtype=np.int64)
    return _compute_shared_intervals(
        np.int64(n),
        samples,
        from_founder,
        to_founder,
        ent_partner,
        sites,
        haps,
        win,
        lo_i,
        hi_i,
        hi_i,
        suf_perm,
        np.bool_(True),
    )


_transition_intervals_kernel = transition_intervals


def transition_intervals(haps, win, samples, from_founder, to_founder, sites, lo_site, hi_site):
    """Python boundary normalising ``win`` to ``TUP5``."""
    return _transition_intervals_kernel(haps, _ro_win(win), samples, from_founder, to_founder, sites, lo_site, hi_site)


transition_intervals.__doc__ = _transition_intervals_kernel.__doc__
transition_intervals.kernel_declaration = _transition_intervals_kernel.kernel_declaration  # type: ignore[attr-defined]
transition_intervals.overloads = _transition_intervals_kernel.overloads  # type: ignore[attr-defined]
transition_intervals.py_func = _transition_intervals_kernel.py_func  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "transition_list"), cache=True, nogil=True)
def transition_list(first, second, before, after, out):
    """Founder transitions (u -> v) of one homologue turning state `before` into `after`;
    writes them to out (4 x 2) and returns how many (1 when one homologue changes, else the 4
    candidate pairings)."""
    x1, y1, x2, y2 = first[before], second[before], first[after], second[after]
    if x1 == x2:
        out[0, 0], out[0, 1] = y1, y2
        return 1
    if x1 == y2:
        out[0, 0], out[0, 1] = y1, x2
        return 1
    if y1 == x2:
        out[0, 0], out[0, 1] = x1, y2
        return 1
    if y1 == y2:
        out[0, 0], out[0, 1] = x1, x2
        return 1
    out[0, 0], out[0, 1] = x1, x2
    out[1, 0], out[1, 1] = y1, y2
    out[2, 0], out[2, 1] = x1, y2
    out[3, 0], out[3, 1] = y1, x2
    return 4


@kernel(overloads=overloads_for(__name__, "event_order"), cache=True, nogil=True)
def event_order(events, count):
    """Indices of a path's first `count` switch events (site, before, after) in lexicographic
    order."""
    if count <= 1:
        return np.arange(count, dtype=np.int64)
    tmp = np.empty(count, np.int64)
    for i in range(count):
        tmp[i] = events[i, 2]
    order = np.argsort(tmp, kind="mergesort")
    order2 = np.empty(count, np.int64)
    for i in range(count):
        tmp[i] = events[order[i], 1]
    p1 = np.argsort(tmp, kind="mergesort")
    for i in range(count):
        order2[i] = order[p1[i]]
    for i in range(count):
        tmp[i] = events[order2[i], 0]
    p0 = np.argsort(tmp, kind="mergesort")
    for i in range(count):
        order[i] = order2[p0[i]]
    return order


@kernel(overloads=(), cache=True, nogil=True)
def _canonical_sites_impl(
    events, count, s, haps, leaves, win, offsets, first, second, focal, p1, p2, rows, lo_site, mat_site, suf_perm
):
    """Internal canonical_sites reading logical row ``suf_perm[x]`` for sites ``>= mat_site``."""
    out = events[:count].copy()
    if count <= 0:
        return out
    use_ov = focal >= 0 and p2 > p1
    lo_override = offsets[p1] if use_ov else np.int64(0)
    hi_override = offsets[p2] if use_ov else np.int64(0)
    if count == 1:
        order = np.arange(1, dtype=np.int64)
    else:
        tmp = np.empty(count, np.int64)
        for i in range(count):
            tmp[i] = events[i, 0]
        order = np.argsort(tmp, kind="mergesort")
        order2 = np.empty(count, np.int64)
        for i in range(count):
            tmp[i] = events[order[i], 2]
        pk2 = np.argsort(tmp, kind="mergesort")
        for i in range(count):
            order2[i] = order[pk2[i]]
        for i in range(count):
            tmp[i] = events[order2[i], 1]
        pk1 = np.argsort(tmp, kind="mergesort")
        for i in range(count):
            order[i] = order2[pk1[i]]
    prev_s1 = np.int64(-1)
    prev_s2 = np.int64(-1)
    scan_j = lo_site
    prev_lo = lo_site - 1
    for idx in range(count):
        e = order[idx]
        s1 = events[e, 1]
        s2 = events[e, 2]
        if idx == 0 or s1 != prev_s1 or s2 != prev_s2:
            prev_s1 = s1
            prev_s2 = s2
            scan_j = lo_site
            prev_lo = lo_site - 1
        j = events[e, 0]
        if j <= scan_j:
            out[e, 0] = prev_lo + 1
            continue
        x1, y1 = first[s1], second[s1]
        x2, y2 = first[s2], second[s2]
        px1, py1 = suf_perm[x1], suf_perm[y1]
        px2, py2 = suf_perm[x2], suf_perm[y2]
        lo = prev_lo
        b = np.int64(p1)
        if use_ov and j - 1 >= lo_override and scan_j < hi_override:
            top_i = j - 1 if j - 1 < hi_override else hi_override - 1
            b = np.searchsorted(offsets, top_i, side="right") - 1
            if b >= p2:
                b = p2 - 1
            elif b < p1:
                b = p1
        for i in range(j - 1, scan_j - 1, -1):
            use_p = i >= mat_site
            if use_ov and lo_override <= i < hi_override:
                while b > p1 and offsets[b] > i:
                    b -= 1
                own = leaves[b][rows[b - p1], i - offsets[b]]
                if use_p:
                    d1 = pair_code7(own if x1 == focal else haps[px1, i], own if y1 == focal else haps[py1, i])
                    d2 = pair_code7(own if x2 == focal else haps[px2, i], own if y2 == focal else haps[py2, i])
                else:
                    d1 = pair_code7(own if x1 == focal else haps[x1, i], own if y1 == focal else haps[y1, i])
                    d2 = pair_code7(own if x2 == focal else haps[x2, i], own if y2 == focal else haps[y2, i])
            elif use_p:
                d1 = pair_code7(haps[px1, i], haps[py1, i])
                d2 = pair_code7(haps[px2, i], haps[py2, i])
            else:
                d1 = pair_code7(haps[x1, i], haps[y1, i])
                d2 = pair_code7(haps[x2, i], haps[y2, i])
            if d1 != d2 and not skipped(win, s, i):
                lo = i
                break
        prev_lo = lo
        scan_j = j
        out[e, 0] = lo + 1
    return out


@kernel(overloads=overloads_for(__name__, "canonical_sites"), cache=True, nogil=True)
def canonical_sites(events, count, s, haps, leaves, win, offsets, first, second, focal, p1, p2, rows, lo_site):
    """A copy of one path's first `count` switch events (site, state before, state after) with every site moved to
    the leftmost site of the event's evidence interval: lo + 1, lo the last site before it (lo_site - 1 when there is
    none at or after lo_site) where sample s has evidence and the two states' genotypes differ. With focal >= 0
    founder focal's rows are replaced on blocks [p1, p2) by `rows` (the panel with the move). Inside the interval the
    two states have equal emissions, so the event is the same switch wherever the traceback placed it there."""
    return _canonical_sites_impl(
        events,
        count,
        s,
        haps,
        leaves,
        win,
        offsets,
        first,
        second,
        focal,
        p1,
        p2,
        rows,
        lo_site,
        np.int64(haps.shape[1]),
        np.arange(haps.shape[0], dtype=np.int64),
    )


_canonical_sites_kernel = canonical_sites


def canonical_sites(events, count, s, haps, leaves, win, offsets, first, second, focal, p1, p2, rows, lo_site):
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _canonical_sites_kernel(
        events, count, s, haps, leaves, _ro_win(win), ro_view(offsets), first, second, focal, p1, p2, rows, lo_site
    )


canonical_sites.__doc__ = _canonical_sites_kernel.__doc__
canonical_sites.kernel_declaration = _canonical_sites_kernel.kernel_declaration  # type: ignore[attr-defined]
canonical_sites.overloads = _canonical_sites_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads="i64[2], i64[2], i64, i64[2], i64, f64[1]", cache=True, nogil=True)
def removed_events_raw(old_canonical, old_raw, old_count, new_canonical, new_count, old_costs):
    """sorted(set(old_canonical) - set(new_canonical)) of two paths' switch events, keeping each
    removed event's unshifted traceback site ``old_raw[e, 0]`` with canonical states
    ``old_canonical[e, 1:3]`` and old path cost ``old_costs[e]``."""
    oa = event_order(old_canonical, old_count)
    ob = event_order(new_canonical, new_count)
    keep = np.zeros(old_count, np.bool_)
    n = 0
    j = 0
    for i in range(old_count):
        e = oa[i]
        if i > 0:
            p = oa[i - 1]
            if (
                old_canonical[e, 0] == old_canonical[p, 0]
                and old_canonical[e, 1] == old_canonical[p, 1]
                and old_canonical[e, 2] == old_canonical[p, 2]
            ):
                continue  # set semantics
        ka = (old_canonical[e, 0], old_canonical[e, 1], old_canonical[e, 2])
        while (
            j < new_count
            and (new_canonical[ob[j], 0], new_canonical[ob[j], 1], new_canonical[ob[j], 2]) < ka
        ):
            j += 1
        if (
            j < new_count
            and (new_canonical[ob[j], 0], new_canonical[ob[j], 1], new_canonical[ob[j], 2]) == ka
        ):
            continue
        keep[i] = True
        n += 1
    out = np.empty((n, 3), np.int64)
    out_costs = np.empty(n)
    m = 0
    for i in range(old_count):
        if keep[i]:
            e = oa[i]
            out[m, 0] = old_raw[e, 0]
            out[m, 1] = old_canonical[e, 1]
            out[m, 2] = old_canonical[e, 2]
            out_costs[m] = old_costs[e]
            m += 1
    return out, out_costs


@kernel(overloads=(), cache=True, nogil=True)
def _compute_shared_intervals_group(
    sg,
    s_bounds,
    order,
    ent_sample,
    pair_key,
    ent_partner,
    ent_site,
    haps,
    win,
    lo_site,
    total_sites,
    mat_site,
    suf_perm,
    two_founder_break,
    founders_n,
    intervals,
):
    """Sweep one sample group ``sg`` of sorted one-way transition entries."""
    g0 = s_bounds[sg]
    g1 = s_bounds[sg + 1]
    s = ent_sample[order[g0]]
    last_p = np.empty(founders_n + 1, np.int64)
    first_p = np.empty(founders_n + 1, np.int64)
    pg0 = g0
    while pg0 < g1:
        pk = pair_key[order[pg0]]
        pg1 = pg0 + 1
        while pg1 < g1 and pair_key[order[pg1]] == pk:
            pg1 += 1
        u = pk // founders_n
        v = pk % founders_n
        if u == v:
            for t in range(pg0, pg1):
                et = order[t]
                intervals[et, 0] = lo_site - 1
                intervals[et, 1] = total_sites
            pg0 = pg1
            continue
        pu = suf_perm[u]
        pv = suf_perm[v]
        p0 = ent_partner[order[pg0]]
        same_p = True
        for t in range(pg0 + 1, pg1):
            if ent_partner[order[t]] != p0:
                same_p = False
                break
        if same_p:
            pp0 = suf_perm[p0] if p0 >= 0 else np.int64(-1)
            scan_j = np.int64(lo_site)
            prev_lo = np.int64(lo_site - 1)
            for t in range(pg0, pg1):
                et = order[t]
                j = ent_site[et]
                if j > total_sites:
                    j = total_sites
                if j <= scan_j:
                    intervals[et, 0] = prev_lo
                    continue
                lo = prev_lo
                for i in range(j - 1, scan_j - 1, -1):
                    use_p = i >= mat_site
                    hu = haps[pu if use_p else u, i]
                    hv = haps[pv if use_p else v, i]
                    if hu != hv and not skipped(win, s, i):
                        if hu >= 0 or hv >= 0 or (two_founder_break and p0 < 0 and founders_n <= 2):
                            lo = i
                            break
                        if p0 >= 0:
                            hw = haps[pp0 if use_p else p0, i]
                            if hw == hu or hw == hv:
                                lo = i
                                break
                        else:
                            matched = False
                            for w in range(founders_n):
                                if w != u and w != v:
                                    hw = haps[suf_perm[w] if use_p else w, i]
                                    if hw == hu or hw == hv:
                                        matched = True
                                        break
                            if matched:
                                lo = i
                                break
                prev_lo = lo
                scan_j = j
                intervals[et, 0] = lo
            scan_j = total_sites
            prev_hi = total_sites
            for t in range(pg1 - 1, pg0 - 1, -1):
                et = order[t]
                j = ent_site[et]
                if j < lo_site:
                    j = np.int64(lo_site)
                if j >= scan_j:
                    intervals[et, 1] = prev_hi
                    continue
                hi = prev_hi
                for i in range(j, scan_j):
                    use_p = i >= mat_site
                    hu = haps[pu if use_p else u, i]
                    hv = haps[pv if use_p else v, i]
                    if hu != hv and not skipped(win, s, i):
                        if hu >= 0 or hv >= 0 or (two_founder_break and p0 < 0 and founders_n <= 2):
                            hi = i
                            break
                        if p0 >= 0:
                            hw = haps[pp0 if use_p else p0, i]
                            if hw == hu or hw == hv:
                                hi = i
                                break
                        else:
                            matched = False
                            for w in range(founders_n):
                                if w != u and w != v:
                                    hw = haps[suf_perm[w] if use_p else w, i]
                                    if hw == hu or hw == hv:
                                        matched = True
                                        break
                            if matched:
                                hi = i
                                break
                prev_hi = hi
                scan_j = j
                intervals[et, 1] = hi
        else:
            scan_j = np.int64(lo_site)
            last_uncond = np.int64(lo_site - 1)
            for q in range(founders_n + 1):
                last_p[q] = lo_site - 1
            for t in range(pg0, pg1):
                et = order[t]
                j = ent_site[et]
                if j > total_sites:
                    j = total_sites
                pt = ent_partner[et]
                if j > scan_j:
                    is_last = t == pg1 - 1
                    for i in range(j - 1, scan_j - 1, -1):
                        use_p = i >= mat_site
                        hu = haps[pu if use_p else u, i]
                        hv = haps[pv if use_p else v, i]
                        if hu == hv or skipped(win, s, i):
                            continue
                        if hu >= 0 or hv >= 0:
                            last_uncond = i
                            break
                        cnt_u = 0
                        cnt_v = 0
                        for w in range(founders_n):
                            hw = haps[suf_perm[w] if use_p else w, i]
                            if hw == hu:
                                cnt_u += 1
                                if last_p[w + 1] < i:
                                    last_p[w + 1] = i
                            elif hw == hv:
                                cnt_v += 1
                                if last_p[w + 1] < i:
                                    last_p[w + 1] = i
                        if (cnt_u >= 2 or cnt_v >= 2) and last_p[0] < i:
                            last_p[0] = i
                        if is_last and last_p[pt + 1] >= scan_j:
                            break
                    scan_j = j
                lp = last_p[pt + 1]
                intervals[et, 0] = last_uncond if last_uncond > lp else lp
            scan_j = total_sites
            first_uncond = total_sites
            for q in range(founders_n + 1):
                first_p[q] = total_sites
            for t in range(pg1 - 1, pg0 - 1, -1):
                et = order[t]
                j = ent_site[et]
                if j < lo_site:
                    j = np.int64(lo_site)
                pt = ent_partner[et]
                if j < scan_j:
                    is_first = t == pg0
                    for i in range(j, scan_j):
                        use_p = i >= mat_site
                        hu = haps[pu if use_p else u, i]
                        hv = haps[pv if use_p else v, i]
                        if hu == hv or skipped(win, s, i):
                            continue
                        if hu >= 0 or hv >= 0:
                            first_uncond = i
                            break
                        cnt_u = 0
                        cnt_v = 0
                        for w in range(founders_n):
                            hw = haps[suf_perm[w] if use_p else w, i]
                            if hw == hu:
                                cnt_u += 1
                                if first_p[w + 1] > i:
                                    first_p[w + 1] = i
                            elif hw == hv:
                                cnt_v += 1
                                if first_p[w + 1] > i:
                                    first_p[w + 1] = i
                        if (cnt_u >= 2 or cnt_v >= 2) and first_p[0] > i:
                            first_p[0] = i
                        if is_first and first_p[pt + 1] < scan_j:
                            break
                    scan_j = j
                fp = first_p[pt + 1]
                intervals[et, 1] = first_uncond if first_uncond < fp else fp
        pg0 = pg1


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _compute_shared_intervals_par(
    n_sg,
    s_bounds,
    order,
    ent_sample,
    pair_key,
    ent_partner,
    ent_site,
    haps,
    win,
    lo_site,
    total_sites,
    mat_site,
    suf_perm,
    two_founder_break,
    founders_n,
    intervals,
):
    """Parallel dispatch of ``_compute_shared_intervals_group`` across sample groups."""
    for sg in prange(n_sg):
        _compute_shared_intervals_group(
            np.int64(sg), s_bounds, order, ent_sample, pair_key, ent_partner, ent_site, haps, win,
            lo_site, total_sites, mat_site, suf_perm, two_founder_break, founders_n, intervals,
        )


@kernel(overloads=(), cache=True, nogil=True)
def _compute_shared_intervals(
    n_entries,
    ent_sample,
    ent_u,
    ent_v,
    ent_partner,
    ent_site,
    haps,
    win,
    lo_site,
    total_sites,
    mat_site,
    suf_perm,
    two_founder_break,
):
    """Exact evidence intervals ``(lo, hi]`` for all one-way transition entries.

    Groups entries by ``(sample, min(u, v), max(u, v))`` sorted by site ascending (``O(M log M)``)
    and sweeps each group with monotonic left/right cursors in parallel across samples, so each
    site is visited at most once per ``(sample, unordered pair)`` in each direction (eliminating
    the ``O(N_aff E_max L K)`` serial interval scan while preserving exact partner and uncalled
    allele semantics). Logical founder ``x`` maps to physical row ``suf_perm[x]`` for sites
    ``>= mat_site``.
    """
    founders_n = np.int64(haps.shape[0])
    intervals = np.empty((n_entries, 2), np.int64)
    if n_entries == 0:
        return intervals
    pair_key = np.empty(n_entries, np.int64)
    for e in range(n_entries):
        u = ent_u[e]
        v = ent_v[e]
        if u > v:
            u, v = v, u
        pair_key[e] = u * founders_n + v
    order = np.argsort(ent_site, kind="mergesort")
    tmp = np.empty(n_entries, np.int64)
    order2 = np.empty(n_entries, np.int64)
    for i in range(n_entries):
        tmp[i] = pair_key[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_entries):
        order2[i] = order[p[i]]
    for i in range(n_entries):
        tmp[i] = ent_sample[order2[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_entries):
        order[i] = order2[p[i]]
    s_bounds = np.empty(n_entries + 1, np.int64)
    n_sg = 0
    s_bounds[0] = 0
    for i in range(1, n_entries):
        if ent_sample[order[i]] != ent_sample[order[i - 1]]:
            n_sg += 1
            s_bounds[n_sg] = i
    n_sg += 1
    s_bounds[n_sg] = n_entries
    _compute_shared_intervals_par(
        np.int64(n_sg), s_bounds, order, ent_sample, pair_key, ent_partner, ent_site, haps, win,
        lo_site, total_sites, mat_site, suf_perm, two_founder_break, founders_n, intervals,
    )
    return intervals


@kernel(overloads=(), cache=True, nogil=True)
def _shared_savings_impl(
    rem_sample,
    rem_offsets,
    rem_events,
    rem_costs,
    saved,
    focal,
    first,
    second,
    haps,
    win,
    total_sites,
    mat_site,
    suf_perm,
    missing_witness=False,
):
    """Internal shared_savings returning ``(total, span_lo, span_hi)`` with lazy suffix ``suf_perm``."""
    founders_n = haps.shape[0]
    trans = np.empty((4, 2), np.int64)
    # one-way events (O(1) FIFO pairing via 2K intrusive queues per sample)
    n_events = len(rem_events)
    one_way = np.ones(n_events, np.bool_)
    n_queues = 2 * founders_n
    q_head = np.full(n_queues, -1, np.int64)
    q_tail = np.full(n_queues, -1, np.int64)
    q_next = np.full(n_events, -1, np.int64)
    touched = np.empty(n_queues, np.int64)
    in_touched = np.zeros(n_queues, np.bool_)
    for i in range(len(rem_sample)):
        lo, hi = rem_offsets[i], rem_offsets[i + 1]
        n_touched = 0
        for e in range(hi - lo):
            idx = lo + e
            n = transition_list(first, second, rem_events[idx, 1], rem_events[idx, 2], trans)
            if n != 1:
                continue
            u, v = trans[0, 0], trans[0, 1]
            if focal != u and focal != v:
                continue
            if u == v:
                q_self = u
                q_opp = u
            elif u == focal:
                q_self = v
                q_opp = founders_n + v
            else:
                q_self = founders_n + u
                q_opp = u
            partner = q_head[q_opp]
            if partner >= 0:
                nxt = q_next[partner]
                q_head[q_opp] = nxt
                if nxt < 0:
                    q_tail[q_opp] = -1
                one_way[partner] = False
                one_way[idx] = False
            else:
                q_next[idx] = -1
                tl = q_tail[q_self]
                if tl >= 0:
                    q_next[tl] = idx
                else:
                    q_head[q_self] = idx
                    if not in_touched[q_self]:
                        in_touched[q_self] = True
                        touched[n_touched] = q_self
                        n_touched += 1
                q_tail[q_self] = idx
        for t in range(n_touched):
            qi = touched[t]
            q_head[qi] = -1
            q_tail[qi] = -1
            in_touched[qi] = False
    if missing_witness:
        # Any untraced carrier can be the only matching witness. Debit the
        # full one-way costs, preserving reciprocal pairs and the per-sample
        # net-savings cap. No interval outside the traced span is consulted.
        total = 0.0
        for i in range(len(rem_sample)):
            cost = 0.0
            for e in range(rem_offsets[i], rem_offsets[i + 1]):
                if one_way[e]:
                    cost += rem_costs[e]
            total += min(saved[rem_sample[i]], cost)
        return total, total_sites, np.int64(0)
    # entries: every transition of every one-way event
    n_entries = 0
    for i in range(len(rem_sample)):
        for e in range(rem_offsets[i], rem_offsets[i + 1]):
            if one_way[e]:
                n_entries += transition_list(first, second, rem_events[e, 1], rem_events[e, 2], trans)
    if n_entries == 0:
        return 0.0, total_sites, np.int64(0)
    ent_sample = np.empty(n_entries, np.int64)
    ent_event = np.empty(n_entries, np.int64)
    ent_u = np.empty(n_entries, np.int64)
    ent_v = np.empty(n_entries, np.int64)
    ent_partner = np.full(n_entries, -1, np.int64)
    ent_site = np.empty(n_entries, np.int64)
    ev_first = np.full(n_events, -1, np.int64)
    ev_count = np.zeros(n_events, np.int64)
    m = 0
    for i in range(len(rem_sample)):
        for e in range(rem_offsets[i], rem_offsets[i + 1]):
            if not one_way[e]:
                continue
            before = rem_events[e, 1]
            after = rem_events[e, 2]
            n = transition_list(first, second, before, after, trans)
            partner = -1
            if n == 1:
                x1, y1 = first[before], second[before]
                x2, y2 = first[after], second[after]
                partner = x1 if (x1 == x2 or x1 == y2) else y1
            ev_first[e] = m
            ev_count[e] = n
            for t in range(n):
                ent_sample[m] = rem_sample[i]
                ent_event[m] = e
                ent_u[m] = trans[t, 0]
                ent_v[m] = trans[t, 1]
                ent_partner[m] = partner
                ent_site[m] = rem_events[e, 0]
                m += 1
    # Filter to ordered (u, v) transitions present in >= 2 distinct samples (a single-sample
    # transition can never overlap another sample) and restrict interval scanning to
    # [min(ent_site), max(ent_site) + 1). Since every entry satisfies lo_e < site_e <= hi_e and
    # site_a <= site_b implies lo_a < site_a <= site_b <= hi_b, restricting the distinguishing-site
    # search to [lo_bound, hi_bound) produces the exact same overlap predicate (lo_b < hi_a) on
    # every pair of entries while keeping cost O(hi_bound - lo_bound) = O(1) in L across IBD runs.
    uv_sample = np.full(founders_n * founders_n, -1, np.int64)
    uv_multi = np.zeros(founders_n * founders_n, np.bool_)
    for e in range(n_entries):
        key_uv = ent_u[e] * founders_n + ent_v[e]
        s_e = ent_sample[e]
        prev_s = uv_sample[key_uv]
        if prev_s < 0:
            uv_sample[key_uv] = s_e
        elif prev_s != s_e:
            uv_multi[key_uv] = True
    n_act = 0
    for e in range(n_entries):
        if uv_multi[ent_u[e] * founders_n + ent_v[e]]:
            n_act += 1
    if n_act == 0:
        return 0.0, total_sites, np.int64(0)
    act_idx = np.empty(n_act, np.int64)
    act_sample = np.empty(n_act, np.int64)
    act_event = np.empty(n_act, np.int64)
    act_u = np.empty(n_act, np.int64)
    act_v = np.empty(n_act, np.int64)
    act_partner = np.empty(n_act, np.int64)
    act_site = np.empty(n_act, np.int64)
    lo_bound = total_sites
    hi_bound = np.int64(0)
    a_pos = 0
    for e in range(n_entries):
        if uv_multi[ent_u[e] * founders_n + ent_v[e]]:
            act_idx[a_pos] = e
            act_sample[a_pos] = ent_sample[e]
            act_event[a_pos] = ent_event[e]
            act_u[a_pos] = ent_u[e]
            act_v[a_pos] = ent_v[e]
            act_partner[a_pos] = ent_partner[e]
            s_e = ent_site[e]
            act_site[a_pos] = s_e
            if s_e < lo_bound:
                lo_bound = s_e
            if s_e + 1 > hi_bound:
                hi_bound = s_e + 1
            a_pos += 1
    if lo_bound < 0:
        lo_bound = np.int64(0)
    if hi_bound > total_sites:
        hi_bound = total_sites
    if lo_bound > hi_bound:
        lo_bound = hi_bound
    intervals = _compute_shared_intervals(
        np.int64(n_act),
        act_sample,
        act_u,
        act_v,
        act_partner,
        act_site,
        haps,
        win,
        lo_bound,
        hi_bound,
        mat_site,
        suf_perm,
        np.bool_(False),
    )
    span_lo = total_sites
    span_hi = np.int64(0)
    for e in range(n_act):
        lv = intervals[e, 0]
        hv = intervals[e, 1]
        if lv < span_lo:
            span_lo = lv
        if hv + 1 > span_hi:
            span_hi = hv + 1
    if span_lo < lo_bound:
        span_lo = lo_bound
    if span_hi > hi_bound:
        span_hi = hi_bound
    # group by (u, v), sort by (lo, hi, sample, event), mark overlapping pairs of samples
    # Stable O(n log n) multi-key radix mergesort preserving exact lexicographic tie order.
    order = np.argsort(act_event, kind="mergesort")
    order2 = np.empty(n_act, np.int64)
    tmp = np.empty(n_act, np.int64)
    for i in range(n_act):
        tmp[i] = act_sample[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_act):
        tmp[i] = intervals[order[i], 1]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_act):
        tmp[i] = intervals[order[i], 0]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_act):
        tmp[i] = act_v[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_act):
        tmp[i] = act_u[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order = order2
    # Exact 2-pass linear sweep-line per (u, v) group (order is non-decreasing in lo):
    # forward pass tracks top-2 distinct-sample hi; backward pass tracks bottom-2 distinct-sample lo.
    shared = np.zeros(n_entries, np.bool_)
    g0 = 0
    while g0 < n_act:
        a0 = order[g0]
        gu = act_u[a0]
        gv = act_v[a0]
        g1 = g0 + 1
        while g1 < n_act and act_u[order[g1]] == gu and act_v[order[g1]] == gv:
            g1 += 1
        best_hi1 = np.int64(0)
        best_s1 = np.int64(-1)
        best_hi2 = np.int64(0)
        best_s2 = np.int64(-1)
        for x in range(g0, g1):
            a = order[x]
            la = intervals[a, 0]
            ha = intervals[a, 1]
            if la >= ha:
                continue
            sa = act_sample[a]
            if best_s1 >= 0 and best_s1 != sa:
                if la < best_hi1:
                    shared[act_idx[a]] = True
            elif best_s2 >= 0 and la < best_hi2:
                shared[act_idx[a]] = True
            if best_s1 == sa:
                if ha > best_hi1:
                    best_hi1 = ha
            elif best_s1 < 0 or ha > best_hi1:
                best_hi2, best_s2 = best_hi1, best_s1
                best_hi1, best_s1 = ha, sa
            elif best_s2 == sa:
                if ha > best_hi2:
                    best_hi2 = ha
            elif best_s2 < 0 or ha > best_hi2:
                best_hi2, best_s2 = ha, sa
        min_lo1 = np.int64(0)
        min_s1 = np.int64(-1)
        min_lo2 = np.int64(0)
        min_s2 = np.int64(-1)
        for x in range(g1 - 1, g0 - 1, -1):
            a = order[x]
            la = intervals[a, 0]
            ha = intervals[a, 1]
            if la >= ha:
                continue
            sa = act_sample[a]
            if min_s1 >= 0 and min_s1 != sa:
                if min_lo1 < ha:
                    shared[act_idx[a]] = True
            elif min_s2 >= 0 and min_lo2 < ha:
                shared[act_idx[a]] = True
            if min_s1 == sa:
                if la < min_lo1:
                    min_lo1 = la
            elif min_s1 < 0 or la < min_lo1:
                min_lo2, min_s2 = min_lo1, min_s1
                min_lo1, min_s1 = la, sa
            elif min_s2 == sa:
                if la < min_lo2:
                    min_lo2 = la
            elif min_s2 < 0 or la < min_lo2:
                min_lo2, min_s2 = la, sa
        g0 = g1
    total = 0.0
    for i in range(len(rem_sample)):
        cost = 0.0
        for e in range(rem_offsets[i], rem_offsets[i + 1]):
            f = ev_first[e]
            if f < 0:
                continue
            if ev_count[e] == 1:
                if shared[f]:
                    cost += rem_costs[e]
            else:
                # rem_costs[e] = 2c: c per shared transition of the better consistent pairing
                pairing_a = int(shared[f]) + int(shared[f + 1])
                pairing_b = int(shared[f + 2]) + int(shared[f + 3])
                cost += 0.5 * rem_costs[e] * max(pairing_a, pairing_b)
        if cost > 0.0:
            total += min(saved[rem_sample[i]], cost)
    return total, span_lo, span_hi


@kernel(overloads=(), cache=True, nogil=True)
def _soft_interval_flanks(
    n_act, act_sample, act_u, act_v, act_partner, intervals, haps, win, lo_bound, hi_bound, mat_site, suf_perm
):
    """Compute evidence-permeable soft flanks ``(soft_lo, soft_hi, perm_lo, perm_hi)`` around hard intervals (D07-11).

    O(1) fast path when a boundary site's distinguishing LLR already meets ``_GUARD_WALL_HI`` (1.4 nats).
    Otherwise walks at most ``_GUARD_SOFT_WALK_CAP`` weak distinguishing sites inside ``[lo_bound, hi_bound)``.
    """
    founders_n = haps.shape[0]
    soft_lo = np.empty(n_act, np.int64)
    soft_hi = np.empty(n_act, np.int64)
    perm_lo = np.zeros(n_act, np.float64)
    perm_hi = np.zeros(n_act, np.float64)
    for a in range(n_act):
        la = intervals[a, 0]
        ha = intervals[a, 1]
        soft_lo[a] = la
        soft_hi[a] = ha
        if la >= ha:
            continue
        s = act_sample[a]
        u = act_u[a]
        v = act_v[a]
        if u == v:
            continue
        pu = suf_perm[u]
        pv = suf_perm[v]
        pt = act_partner[a]
        ppt = suf_perm[pt] if pt >= 0 else np.int64(-1)
        if lo_bound <= la < hi_bound:
            use_p = la >= mat_site
            hu = haps[pu if use_p else u, la]
            hv = haps[pv if use_p else v, la]
            hp = haps[ppt if use_p else pt, la] if pt >= 0 else np.int16(-1)
            e_lo = _site_uv_evidence(win, s, la, hu, hv, hp)
            if e_lo < _GUARD_WALL_HI:
                perm_lo[a] = _guard_smoothstep((_GUARD_WALL_HI - e_lo) / _GUARD_WALL_HI)
                acc_e = e_lo
                s_lo = lo_bound - 1
                walked = np.int64(0)
                for i in range(la - 1, lo_bound - 1, -1):
                    up = i >= mat_site
                    iu = haps[pu if up else u, i]
                    iv = haps[pv if up else v, i]
                    if iu == iv or skipped(win, s, i):
                        continue
                    is_dist = iu >= 0 or iv >= 0
                    if not is_dist:
                        if pt >= 0:
                            iw = haps[ppt if up else pt, i]
                            is_dist = iw == iu or iw == iv
                        else:
                            for w in range(founders_n):
                                if w != u and w != v:
                                    iw = haps[suf_perm[w] if up else w, i]
                                    if iw == iu or iw == iv:
                                        is_dist = True
                                        break
                    if not is_dist:
                        continue
                    ip = haps[ppt if up else pt, i] if pt >= 0 else np.int16(-1)
                    acc_e += _site_uv_evidence(win, s, i, iu, iv, ip)
                    walked += 1
                    if acc_e >= _GUARD_WALL_HI or walked >= _GUARD_SOFT_WALK_CAP:
                        s_lo = i
                        break
                soft_lo[a] = s_lo
        if lo_bound <= ha < hi_bound:
            use_p = ha >= mat_site
            hu = haps[pu if use_p else u, ha]
            hv = haps[pv if use_p else v, ha]
            hp = haps[ppt if use_p else pt, ha] if pt >= 0 else np.int16(-1)
            e_hi = _site_uv_evidence(win, s, ha, hu, hv, hp)
            if e_hi < _GUARD_WALL_HI:
                perm_hi[a] = _guard_smoothstep((_GUARD_WALL_HI - e_hi) / _GUARD_WALL_HI)
                acc_e = e_hi
                s_hi = hi_bound
                walked = np.int64(0)
                for i in range(ha + 1, hi_bound):
                    up = i >= mat_site
                    iu = haps[pu if up else u, i]
                    iv = haps[pv if up else v, i]
                    if iu == iv or skipped(win, s, i):
                        continue
                    is_dist = iu >= 0 or iv >= 0
                    if not is_dist:
                        if pt >= 0:
                            iw = haps[ppt if up else pt, i]
                            is_dist = iw == iu or iw == iv
                        else:
                            for w in range(founders_n):
                                if w != u and w != v:
                                    iw = haps[suf_perm[w] if up else w, i]
                                    if iw == iu or iw == iv:
                                        is_dist = True
                                        break
                    if not is_dist:
                        continue
                    ip = haps[ppt if up else pt, i] if pt >= 0 else np.int16(-1)
                    acc_e += _site_uv_evidence(win, s, i, iu, iv, ip)
                    walked += 1
                    if acc_e >= _GUARD_WALL_HI or walked >= _GUARD_SOFT_WALK_CAP:
                        s_hi = i
                        break
                soft_hi[a] = s_hi
    return soft_lo, soft_hi, perm_lo, perm_hi


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _seg_top2_update(p1, s1, p2, s2, node, val, sample):
    """Maintain top-2 distinct-sample weights at segment-tree ``node`` (M3)."""
    if sample == s1[node]:
        if val > p1[node]:
            p1[node] = val
    elif val > p1[node]:
        p2[node] = p1[node]
        s2[node] = s1[node]
        p1[node] = val
        s1[node] = sample
    elif sample == s2[node]:
        if val > p2[node]:
            p2[node] = val
    elif val > p2[node]:
        p2[node] = val
        s2[node] = sample


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _bisect_left_i64(arr, n, target):
    lo = np.int64(0)
    hi = np.int64(n)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _bisect_right_i64(arr, n, target):
    lo = np.int64(0)
    hi = np.int64(n)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@kernel(overloads=(), cache=True, nogil=True)
def _shared_savings_smooth_impl(
    rem_sample,
    rem_offsets,
    rem_events,
    rem_costs,
    saved,
    witness_weights,
    focal,
    first,
    second,
    haps,
    win,
    total_sites,
    mat_site,
    suf_perm,
):
    """Smooth shared_savings returning ``(total, span_lo, span_hi)`` (D07-10 / D07-11).

    Replaces binary witness inclusion and hard 1-site boundary stops with:
    1. Continuous witness activity weights ``witness_weights[s]`` in ``[0, 1]``;
    2. Evidence-permeable soft boundary flanks around weak distinguishing sites (``< 2.0`` nats);
    3. Strictly O(M log M + M_sites) 2-pass linear sweep-line per ``(u, v)`` group and zero global
       ``missing_witness`` contagion across unrelated coalesced samples.
    """
    founders_n = haps.shape[0]
    trans = np.empty((4, 2), np.int64)
    n_events = len(rem_events)
    one_way = np.ones(n_events, np.bool_)
    n_queues = 2 * founders_n
    q_head = np.full(n_queues, -1, np.int64)
    q_tail = np.full(n_queues, -1, np.int64)
    q_next = np.full(n_events, -1, np.int64)
    touched = np.empty(n_queues, np.int64)
    in_touched = np.zeros(n_queues, np.bool_)
    for i in range(len(rem_sample)):
        lo, hi = rem_offsets[i], rem_offsets[i + 1]
        n_touched = 0
        for e in range(hi - lo):
            idx = lo + e
            n = transition_list(first, second, rem_events[idx, 1], rem_events[idx, 2], trans)
            if n != 1:
                continue
            u, v = trans[0, 0], trans[0, 1]
            if focal != u and focal != v:
                continue
            if u == v:
                q_self = u
                q_opp = u
            elif u == focal:
                q_self = v
                q_opp = founders_n + v
            else:
                q_self = founders_n + u
                q_opp = u
            partner = q_head[q_opp]
            if partner >= 0:
                nxt = q_next[partner]
                q_head[q_opp] = nxt
                if nxt < 0:
                    q_tail[q_opp] = -1
                one_way[partner] = False
                one_way[idx] = False
            else:
                q_next[idx] = -1
                tl = q_tail[q_self]
                if tl >= 0:
                    q_next[tl] = idx
                else:
                    q_head[q_self] = idx
                    if not in_touched[q_self]:
                        in_touched[q_self] = True
                        touched[n_touched] = q_self
                        n_touched += 1
                q_tail[q_self] = idx
        for t in range(n_touched):
            qi = touched[t]
            q_head[qi] = -1
            q_tail[qi] = -1
            in_touched[qi] = False
    n_entries = 0
    for i in range(len(rem_sample)):
        for e in range(rem_offsets[i], rem_offsets[i + 1]):
            if one_way[e]:
                n_entries += transition_list(first, second, rem_events[e, 1], rem_events[e, 2], trans)
    if n_entries == 0:
        return 0.0, total_sites, np.int64(0)
    ent_sample = np.empty(n_entries, np.int64)
    ent_event = np.empty(n_entries, np.int64)
    ent_u = np.empty(n_entries, np.int64)
    ent_v = np.empty(n_entries, np.int64)
    ent_partner = np.full(n_entries, -1, np.int64)
    ent_site = np.empty(n_entries, np.int64)
    ev_first = np.full(n_events, -1, np.int64)
    ev_count = np.zeros(n_events, np.int64)
    m = 0
    for i in range(len(rem_sample)):
        for e in range(rem_offsets[i], rem_offsets[i + 1]):
            if not one_way[e]:
                continue
            before = rem_events[e, 1]
            after = rem_events[e, 2]
            n = transition_list(first, second, before, after, trans)
            partner = -1
            if n == 1:
                x1, y1 = first[before], second[before]
                x2, y2 = first[after], second[after]
                partner = x1 if (x1 == x2 or x1 == y2) else y1
            ev_first[e] = m
            ev_count[e] = n
            for t in range(n):
                ent_sample[m] = rem_sample[i]
                ent_event[m] = e
                ent_u[m] = trans[t, 0]
                ent_v[m] = trans[t, 1]
                ent_partner[m] = partner
                ent_site[m] = rem_events[e, 0]
                m += 1
    uv_sample = np.full(founders_n * founders_n, -1, np.int64)
    uv_multi = np.zeros(founders_n * founders_n, np.bool_)
    for e in range(n_entries):
        s_e = ent_sample[e]
        if witness_weights[s_e] <= 0.0 and saved[s_e] <= 0.0:
            continue
        key_uv = ent_u[e] * founders_n + ent_v[e]
        prev_s = uv_sample[key_uv]
        if prev_s < 0:
            uv_sample[key_uv] = s_e
        elif prev_s != s_e:
            uv_multi[key_uv] = True
    n_act = 0
    for e in range(n_entries):
        if uv_multi[ent_u[e] * founders_n + ent_v[e]]:
            n_act += 1
    if n_act == 0:
        return 0.0, total_sites, np.int64(0)
    act_idx = np.empty(n_act, np.int64)
    act_sample = np.empty(n_act, np.int64)
    act_event = np.empty(n_act, np.int64)
    act_u = np.empty(n_act, np.int64)
    act_v = np.empty(n_act, np.int64)
    act_partner = np.empty(n_act, np.int64)
    act_site = np.empty(n_act, np.int64)
    lo_bound = total_sites
    hi_bound = np.int64(0)
    a_pos = 0
    for e in range(n_entries):
        if uv_multi[ent_u[e] * founders_n + ent_v[e]]:
            act_idx[a_pos] = e
            act_sample[a_pos] = ent_sample[e]
            act_event[a_pos] = ent_event[e]
            act_u[a_pos] = ent_u[e]
            act_v[a_pos] = ent_v[e]
            act_partner[a_pos] = ent_partner[e]
            s_e = ent_site[e]
            act_site[a_pos] = s_e
            if s_e < lo_bound:
                lo_bound = s_e
            if s_e + 1 > hi_bound:
                hi_bound = s_e + 1
            a_pos += 1
    if lo_bound < 0:
        lo_bound = np.int64(0)
    if hi_bound > total_sites:
        hi_bound = total_sites
    if lo_bound > hi_bound:
        lo_bound = hi_bound
    intervals = _compute_shared_intervals(
        np.int64(n_act),
        act_sample,
        act_u,
        act_v,
        act_partner,
        act_site,
        haps,
        win,
        lo_bound,
        hi_bound,
        mat_site,
        suf_perm,
        np.bool_(False),
    )
    soft_lo, soft_hi, perm_lo, perm_hi = _soft_interval_flanks(
        np.int64(n_act),
        act_sample,
        act_u,
        act_v,
        act_partner,
        intervals,
        haps,
        win,
        lo_bound,
        hi_bound,
        mat_site,
        suf_perm,
    )
    span_lo = total_sites
    span_hi = np.int64(0)
    for e in range(n_act):
        lv = soft_lo[e]
        hv = soft_hi[e]
        if lv < span_lo:
            span_lo = lv
        if hv + 1 > span_hi:
            span_hi = hv + 1
    if span_lo < lo_bound:
        span_lo = lo_bound
    if span_hi > hi_bound:
        span_hi = hi_bound
    order = np.argsort(act_event, kind="mergesort")
    order2 = np.empty(n_act, np.int64)
    tmp = np.empty(n_act, np.int64)
    for i in range(n_act):
        tmp[i] = act_sample[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_act):
        tmp[i] = intervals[order[i], 1]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_act):
        tmp[i] = intervals[order[i], 0]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_act):
        tmp[i] = act_v[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_act):
        tmp[i] = act_u[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_act):
        order2[i] = order[p[i]]
    order = order2
    shared_w = np.zeros(n_entries, np.float64)
    g0 = 0
    while g0 < n_act:
        a0 = order[g0]
        gu = act_u[a0]
        gv = act_v[a0]
        g1 = g0 + 1
        while g1 < n_act and act_u[order[g1]] == gu and act_v[order[g1]] == gv:
            g1 += 1
        # Forward sweep over full witnesses (w_wit >= 1 - 1e-12) for hard overlap & query left soft flanks.
        best_hi1 = np.int64(0)
        best_s1 = np.int64(-1)
        best_hi2 = np.int64(0)
        best_s2 = np.int64(-1)
        n_part = 0
        n_soft_hi = 0
        n_soft_lo = 0
        for x in range(g0, g1):
            a = order[x]
            la = intervals[a, 0]
            ha = intervals[a, 1]
            if la >= ha:
                continue
            sa = act_sample[a]
            wa = witness_weights[sa]
            if 0.0 < wa < 1.0 - 1e-12:
                n_part += 1
            idx_a = act_idx[a]
            other_hi = best_hi1 if (best_s1 >= 0 and best_s1 != sa) else (best_hi2 if best_s2 >= 0 else np.int64(-1))
            if other_hi >= 0:
                if la < other_hi:
                    shared_w[idx_a] = 1.0
                elif perm_lo[a] > shared_w[idx_a] and soft_lo[a] < other_hi:
                    shared_w[idx_a] = perm_lo[a]
            if wa >= 1.0 - 1e-12:
                if best_s1 == sa:
                    if ha > best_hi1:
                        best_hi1 = ha
                elif best_s1 < 0 or ha > best_hi1:
                    best_hi2, best_s2 = best_hi1, best_s1
                    best_hi1, best_s1 = ha, sa
                elif best_s2 == sa:
                    if ha > best_hi2:
                        best_hi2 = ha
                elif best_s2 < 0 or ha > best_hi2:
                    best_hi2, best_s2 = ha, sa
                if perm_hi[a] > 0.0 and soft_hi[a] > ha:
                    n_soft_hi += 1
                if perm_lo[a] > 0.0 and soft_lo[a] < la:
                    n_soft_lo += 1
        # Backward sweep over full witnesses for hard overlap & query right soft flanks.
        min_lo1 = np.int64(0)
        min_s1 = np.int64(-1)
        min_lo2 = np.int64(0)
        min_s2 = np.int64(-1)
        for x in range(g1 - 1, g0 - 1, -1):
            a = order[x]
            la = intervals[a, 0]
            ha = intervals[a, 1]
            if la >= ha:
                continue
            sa = act_sample[a]
            wa = witness_weights[sa]
            idx_a = act_idx[a]
            other_lo = min_lo1 if (min_s1 >= 0 and min_s1 != sa) else (min_lo2 if min_s2 >= 0 else total_sites + 1)
            if other_lo <= total_sites:
                if other_lo < ha:
                    shared_w[idx_a] = 1.0
                elif perm_hi[a] > shared_w[idx_a] and other_lo < soft_hi[a]:
                    shared_w[idx_a] = perm_hi[a]
            if wa >= 1.0 - 1e-12:
                if min_s1 == sa:
                    if la < min_lo1:
                        min_lo1 = la
                elif min_s1 < 0 or la < min_lo1:
                    min_lo2, min_s2 = min_lo1, min_s1
                    min_lo1, min_s1 = la, sa
                elif min_s2 == sa:
                    if la < min_lo2:
                        min_lo2 = la
                elif min_s2 < 0 or la < min_lo2:
                    min_lo2, min_s2 = la, sa
        # Exact O(M log M) witness soft-flank passes (M3): for every query with shared_w < 1 (no hard overlap
        # with any different-sample full witness), witness right flank overlaps iff hb <= la < soft_hi[b], and
        # witness left flank overlaps iff soft_lo[b] < ha <= lb. Iterative segment tree with top-2 distinct-sample
        # max permeability per node computes exact maxima without dropping shorter high-permeability witnesses.
        if n_soft_hi > 0 or n_soft_lo > 0:
            n_q = np.int64(0)
            for x in range(g0, g1):
                a = order[x]
                if intervals[a, 0] < intervals[a, 1] and shared_w[act_idx[a]] < 1.0:
                    n_q += 1
            if n_q > 0:
                q_act = np.empty(n_q, np.int64)
                q_la = np.empty(n_q, np.int64)
                qi = np.int64(0)
                for x in range(g0, g1):
                    a = order[x]
                    if intervals[a, 0] < intervals[a, 1] and shared_w[act_idx[a]] < 1.0:
                        q_act[qi] = a
                        q_la[qi] = intervals[a, 0]
                        qi += 1
                size = np.int64(1)
                while size < n_q:
                    size <<= 1
                p1 = np.zeros(2 * size, np.float64)
                p2 = np.zeros(2 * size, np.float64)
                s1 = np.full(2 * size, np.int64(-1), np.int64)
                s2 = np.full(2 * size, np.int64(-1), np.int64)
                if n_soft_hi > 0:
                    for x in range(g0, g1):
                        b = order[x]
                        lb = intervals[b, 0]
                        hb = intervals[b, 1]
                        if lb >= hb:
                            continue
                        sb = act_sample[b]
                        if witness_weights[sb] >= 1.0 - 1e-12 and perm_hi[b] > 0.0 and soft_hi[b] > hb:
                            l_idx = _bisect_left_i64(q_la, n_q, hb)
                            r_idx = _bisect_left_i64(q_la, n_q, soft_hi[b])
                            pb = perm_hi[b]
                            seg_l = l_idx + size
                            seg_r = r_idx + size
                            while seg_l < seg_r:
                                if seg_l & 1:
                                    _seg_top2_update(p1, s1, p2, s2, seg_l, pb, sb)
                                    seg_l += 1
                                if seg_r & 1:
                                    seg_r -= 1
                                    _seg_top2_update(p1, s1, p2, s2, seg_r, pb, sb)
                                seg_l >>= 1
                                seg_r >>= 1
                    for q in range(n_q):
                        a = q_act[q]
                        sa = act_sample[a]
                        idx_a = act_idx[a]
                        best_w = shared_w[idx_a]
                        v = np.int64(q) + size
                        while v >= 1:
                            wv = p1[v] if (s1[v] >= 0 and s1[v] != sa) else (p2[v] if s2[v] >= 0 else 0.0)
                            if wv > best_w:
                                best_w = wv
                            v >>= 1
                        shared_w[idx_a] = best_w
                if n_soft_lo > 0:
                    if n_soft_hi > 0:
                        for v in range(2 * size):
                            p1[v] = 0.0
                            p2[v] = 0.0
                            s1[v] = np.int64(-1)
                            s2[v] = np.int64(-1)
                    q_ha_raw = np.empty(n_q, np.int64)
                    for q in range(n_q):
                        q_ha_raw[q] = intervals[q_act[q], 1]
                    p_ha = np.argsort(q_ha_raw, kind="mergesort")
                    q_ha = np.empty(n_q, np.int64)
                    q_act_ha = np.empty(n_q, np.int64)
                    for q in range(n_q):
                        idx_q = p_ha[q]
                        q_ha[q] = q_ha_raw[idx_q]
                        q_act_ha[q] = q_act[idx_q]
                    for x in range(g0, g1):
                        b = order[x]
                        lb = intervals[b, 0]
                        hb = intervals[b, 1]
                        if lb >= hb:
                            continue
                        sb = act_sample[b]
                        if witness_weights[sb] >= 1.0 - 1e-12 and perm_lo[b] > 0.0 and soft_lo[b] < lb:
                            l_idx = _bisect_right_i64(q_ha, n_q, soft_lo[b])
                            r_idx = _bisect_right_i64(q_ha, n_q, lb)
                            pb = perm_lo[b]
                            seg_l = l_idx + size
                            seg_r = r_idx + size
                            while seg_l < seg_r:
                                if seg_l & 1:
                                    _seg_top2_update(p1, s1, p2, s2, seg_l, pb, sb)
                                    seg_l += 1
                                if seg_r & 1:
                                    seg_r -= 1
                                    _seg_top2_update(p1, s1, p2, s2, seg_r, pb, sb)
                                seg_l >>= 1
                                seg_r >>= 1
                    for q in range(n_q):
                        a = q_act_ha[q]
                        sa = act_sample[a]
                        idx_a = act_idx[a]
                        best_w = shared_w[idx_a]
                        v = np.int64(q) + size
                        while v >= 1:
                            wv = p1[v] if (s1[v] >= 0 and s1[v] != sa) else (p2[v] if s2[v] >= 0 else 0.0)
                            if wv > best_w:
                                best_w = wv
                            v >>= 1
                        shared_w[idx_a] = best_w
        if n_part > 0:
            # Rare near-threshold partial witnesses (1e-9 < activity < 1e-3): exact smooth witness weight.
            part_pos = np.empty(n_part, np.int64)
            pp = 0
            for x in range(g0, g1):
                a = order[x]
                if intervals[a, 0] < intervals[a, 1]:
                    wa = witness_weights[act_sample[a]]
                    if 0.0 < wa < 1.0 - 1e-12:
                        part_pos[pp] = a
                        pp += 1
            for x in range(g0, g1):
                a = order[x]
                la = intervals[a, 0]
                ha = intervals[a, 1]
                idx_a = act_idx[a]
                if la >= ha or shared_w[idx_a] >= 1.0:
                    continue
                sa = act_sample[a]
                for pi in range(pp):
                    b = part_pos[pi]
                    sb = act_sample[b]
                    if sb == sa:
                        continue
                    wb = witness_weights[sb]
                    if wb <= shared_w[idx_a]:
                        continue
                    lb = intervals[b, 0]
                    hb = intervals[b, 1]
                    ov = 0.0
                    if la < hb and lb < ha:
                        ov = 1.0
                    else:
                        if perm_lo[a] > ov and soft_lo[a] < hb and lb < ha:
                            ov = perm_lo[a]
                        if perm_hi[a] > ov and la < hb and lb < soft_hi[a]:
                            ov = perm_hi[a]
                        if perm_lo[b] > ov and la < hb and soft_lo[b] < ha:
                            ov = perm_lo[b]
                        if perm_hi[b] > ov and la < soft_hi[b] and lb < ha:
                            ov = perm_hi[b]
                    cand_w = wb * ov
                    if cand_w > shared_w[idx_a]:
                        shared_w[idx_a] = cand_w
        g0 = g1
    total = 0.0
    for i in range(len(rem_sample)):
        cost = 0.0
        for e in range(rem_offsets[i], rem_offsets[i + 1]):
            f = ev_first[e]
            if f < 0:
                continue
            if ev_count[e] == 1:
                w_e = shared_w[f]
                if w_e > 0.0:
                    cost += w_e * rem_costs[e]
            else:
                pairing_a = shared_w[f] + shared_w[f + 1]
                pairing_b = shared_w[f + 2] + shared_w[f + 3]
                best_p = pairing_a if pairing_a > pairing_b else pairing_b
                if best_p > 0.0:
                    cost += 0.5 * rem_costs[e] * best_p
        if cost > 0.0:
            total += min(saved[rem_sample[i]], cost)
    return total, span_lo, span_hi


@kernel(overloads=overloads_for(__name__, "shared_savings"), cache=True, nogil=True)
def shared_savings(rem_sample, rem_offsets, rem_events, rem_costs, saved, focal, first, second, haps, win, total_sites):
    """Uncredited saved switch cost of the guard on flattened removed events: sample rem_sample[i]
    has the sorted events rem_events[rem_offsets[i]:rem_offsets[i + 1]] with costs rem_costs;
    saved[s] = net switch cost sample s saves. Returns the sum over samples of min(saved, the cost
    of its removed homologue transitions at shared one-way junctions).

    A removed event that changes one homologue is one transition
    (cost c); one that changes both is two transitions of cost c each under one of its two
    consistent pairings (x1 -> x2, y1 -> y2) or (x1 -> y2, y1 -> x2). Every transition is tested for
    sharing separately, and a double change is charged c per shared transition of its better
    pairing (at most 2c), never its whole 2c for one shared homologue.

    Declared approximation: this is a CONSERVATIVE UPPER BOUND on the shared cost,
    not an identified attribution. Each ambiguous double change picks its own best pairing and
    other samples may match its other alternative (so the total can exceed every globally
    consistent pairing), and events are compared as whole diplotype events (removed_events), so a
    homologue transition that persists while the other homologue changes counts as removed. Both
    errors only uncredit more, so the guard can reject more coarse moves than an exact attribution
    would, never fewer; the rejections are counted (guard_rejected). Unordered tracebacks do not
    identify homologue pairings, and resolving the pairings jointly would be a combinatorial search."""
    total, _, _ = _shared_savings_impl(
        rem_sample,
        rem_offsets,
        rem_events,
        rem_costs,
        saved,
        focal,
        first,
        second,
        haps,
        win,
        total_sites,
        np.int64(haps.shape[1]),
        np.arange(haps.shape[0], dtype=np.int64),
        np.bool_(False),
    )
    return total


_shared_savings_kernel = shared_savings


def shared_savings(rem_sample, rem_offsets, rem_events, rem_costs, saved, focal, first, second, haps, win, total_sites):
    """Python boundary normalising ``win`` to ``TUP5``."""
    return _shared_savings_kernel(
        rem_sample, rem_offsets, rem_events, rem_costs, saved, focal, first, second, haps, _ro_win(win), total_sites
    )


shared_savings.__doc__ = _shared_savings_kernel.__doc__
shared_savings.kernel_declaration = _shared_savings_kernel.kernel_declaration  # type: ignore[attr-defined]
shared_savings.overloads = _shared_savings_kernel.overloads  # type: ignore[attr-defined]


__all__ = [
    "path_switch_events",
    "transition_intervals",
    "transition_list",
    "event_order",
    "canonical_sites",
    "removed_events_raw",
    "shared_savings",
]
