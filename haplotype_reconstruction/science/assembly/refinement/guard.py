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

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel

from .emissions import CENTER
from .objective import lex_better, pair_code7, row_max, unordered_pairs
from .overloads import overloads_for
from .window import (
    BASE,
    COST_ORIENT,
    FIRST,
    FOUNDERS,
    LAST,
    LENGTH,
    RESIDENT,
    SITES,
    capacity,
    cover,
    gap_cost,
    informative_at,
    locate,
    site_logs,
    skipped,
)
from .window import site_cost as cost_at


@kernel(overloads=overloads_for(__name__, "_lex_take"), inline="always", nogil=True)
def _lex_take(v, k, w, l, reverse):
    """(v, k) replaces the running lexicographic maximum (w, l): strictly better, or (under the
    convention reversal) exactly equal (the last state among exact ties)."""
    return v > w or (v == w and (k < l or (reverse and k == l)))


# Initial per-sample event buffer cap in path_switch_events (2-tier allocation): typical paths have
# 0-8 switches; capping initial buffers at 64 cuts peak RAM by 100-1000x (1.5-6.1 GiB -> ~1 MiB)
# while rare samples with >64 events are retraced cleanly into an exact max_ev-sized buffer.
_EVENT_INITIAL_CAP = 64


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
    events,
    event_costs,
    mat_block,
    suf_perm,
):
    """Forward lexicographic Viterbi and traceback for one sample ``s`` into ``events[i, :cap]``."""
    route = np.zeros((width, states), np.int8)
    partner = np.empty((width, founders), np.int16)
    source = np.full(width, -1, np.int64)
    site_cost = np.zeros(width)
    R = np.empty(founders)
    Rc = np.empty(founders)
    Ry = np.zeros(founders, np.int64)
    e = np.empty(7)
    row = f_start[i].copy()
    cst = fcnt_start[i].copy()
    seen = False
    mass = 0.0
    nxt = sites_total
    if use_stream_scan:
        if not reverse_win:
            prev = lo - 1
            while prev >= 0 and not informative_at(ev, kept, s, prev):
                prev -= 1
            seen = prev >= 0
            if seen:
                for t in range(prev + 1, lo):
                    mass += hazards[t]
        else:
            nxt = sites_total - lo
            while nxt < sites_total and not informative_at(ev, kept, s, nxt):
                nxt += 1
    for b in range(a, c):
        override = focal >= 0 and p1 <= b < p2
        use_perm = b >= mat_block
        r = rows[b - p1] if override else 0
        leaf = leaves[b]
        base = offsets[b]
        for j in range(offsets[b], offsets[b + 1]):
            if use_stream_scan and not reverse_win and seen:
                mass += hazards[j]
            fj, kj, rj = locate(win, s, j)
            if not site_logs(win, s, fj, kj, rj, e):
                continue
            if use_stream_scan:
                if not reverse_win:
                    cj = gap_cost(mass, K_cost) if seen else np.float32(np.inf)
                    seen = True
                    mass = 0.0
                else:
                    if nxt >= sites_total:
                        cj = np.float32(np.inf)
                    else:
                        rmass = 0.0
                        for t in range(fj + 1, nxt + 1):
                            rmass += hazards[t]
                        cj = gap_cost(rmass, K_cost)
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
                    route[j - lo, q] = taken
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
        for q in range(states):
            row[q] -= m
    best_value = -np.inf
    best_cnt = 0.0
    end = 0
    for q in range(states):
        v = row[q] + g_end[i, q]
        k = cst[q] + gcnt_end[i, q]
        if v > best_value or (v == best_value and (k < best_cnt or (reverse and k == best_cnt))):
            best_value = v
            best_cnt = k
            end = q
    q = end
    nev = 0
    spent = 0.0
    for j in range(hi - 1, lo - 1, -1):
        if source[j - lo] < 0:
            continue
        taken = route[j - lo, q]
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
            events[i, nev, 0] = j
            events[i, nev, 1] = before
            events[i, nev, 2] = q
            event_costs[i, nev] = cost_ev
        spent += cost_ev
        nev += 1
        q = before
    start_state[i] = q
    end_state[i] = end
    counts[i] = nev
    total[i] = fcnt_start[i, q] + spent + gcnt_end[i, end]


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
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
    """Internal path_switch_events reading logical row ``suf_perm[x]`` for blocks ``>= mat_block``."""
    founders = len(haps)
    first, second = unordered_pairs(founders)
    states = len(first)
    n = len(samples)
    lo, hi = offsets[a], offsets[c]
    width = max(hi - lo, 1)
    cap = width if width < _EVENT_INITIAL_CAP else _EVENT_INITIAL_CAP
    start_state = np.empty(n, np.int64)
    end_state = np.empty(n, np.int64)
    total = np.empty(n)
    counts = np.zeros(n, np.int64)
    events = np.empty((n, cap, 3), np.int64)
    event_costs = np.empty((n, cap))
    if n == 0:
        return start_state, end_state, total, counts, events, event_costs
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
                cover(win, lo, hi, s_lo, s_hi, False)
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
    for i in prange(n):
        _trace_one_sample(
            i,
            samples[i],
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
        )
    max_ev = 0
    for i in range(n):
        if counts[i] > max_ev:
            max_ev = counts[i]
    if max_ev > cap:
        big_events = np.empty((n, max_ev, 3), np.int64)
        big_costs = np.empty((n, max_ev))
        overflow = np.empty(n, np.int64)
        n_over = 0
        for i in range(n):
            c_i = counts[i]
            if c_i <= cap:
                for ev_i in range(c_i):
                    big_events[i, ev_i, 0] = events[i, ev_i, 0]
                    big_events[i, ev_i, 1] = events[i, ev_i, 1]
                    big_events[i, ev_i, 2] = events[i, ev_i, 2]
                    big_costs[i, ev_i] = event_costs[i, ev_i]
            else:
                overflow[n_over] = i
                n_over += 1
        for ov in prange(n_over):
            idx = overflow[ov]
            _trace_one_sample(
                idx,
                samples[idx],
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
                max_ev,
                start_state,
                end_state,
                total,
                counts,
                big_events,
                big_costs,
                mat_block,
                suf_perm,
            )
        return start_state, end_state, total, counts, big_events, big_costs
    return start_state, end_state, total, counts, events, event_costs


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
    beyond its capacity through the exact fallback)."""
    return _path_switch_events_impl(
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


@kernel(overloads=overloads_for(__name__, "transition_intervals"), cache=True, nogil=True)
def transition_intervals(haps, win, samples, from_founder, to_founder, sites, lo_site, hi_site):
    """Evidence interval (lo, hi] of founder transitions in sample paths.

    For the transition of sample samples[e] from founder from_founder[e] to to_founder[e] placed at
    site sites[e], lo is the last site before it and hi the first site at or after it where the
    sample is informative and the two founders carry different alleles (lo_site - 1 and hi_site
    when there is none inside [lo_site, hi_site)). The sample's data cannot place the breakpoint
    elsewhere than in (lo, hi]: inside it the two paths have equal emissions."""
    n = len(samples)
    founders_n = haps.shape[0]
    out = np.empty((n, 2), np.int64)
    for e in range(n):
        s = samples[e]
        u = from_founder[e]
        v = to_founder[e]
        j = sites[e]
        lo = lo_site - 1
        for i in range(j - 1, lo_site - 1, -1):
            hu = haps[u, i]
            hv = haps[v, i]
            if hu != hv and not skipped(win, s, i):
                if hu >= 0 or hv >= 0 or founders_n <= 2:
                    lo = i
                    break
                matched = False
                for w in range(founders_n):
                    if w != u and w != v and (haps[w, i] == hu or haps[w, i] == hv):
                        matched = True
                        break
                if matched:
                    lo = i
                    break
        hi = hi_site
        for i in range(j, hi_site):
            hu = haps[u, i]
            hv = haps[v, i]
            if hu != hv and not skipped(win, s, i):
                if hu >= 0 or hv >= 0 or founders_n <= 2:
                    hi = i
                    break
                matched = False
                for w in range(founders_n):
                    if w != u and w != v and (haps[w, i] == hu or haps[w, i] == hv):
                        matched = True
                        break
                if matched:
                    hi = i
                    break
        out[e, 0] = lo
        out[e, 1] = hi
    return out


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


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _compute_shared_intervals(
    n_entries, ent_sample, ent_u, ent_v, ent_partner, ent_site, haps, win, total_sites, mat_site, suf_perm
):
    """Exact evidence intervals ``(lo, hi]`` for all one-way transition entries.

    Groups entries by ``(sample, min(u, v), max(u, v))`` sorted by site ascending (``O(M log M)``)
    and sweeps each group with monotonic left/right cursors in parallel across samples, so each
    site is visited at most once per ``(sample, unordered pair)`` in each direction (eliminating
    the ``O(N_aff E_max L K)`` serial interval scan while preserving exact partner and uncalled
    allele semantics). Logical founder ``x`` maps to physical row ``suf_perm[x]`` for sites
    ``>= mat_site``.
    """
    founders_n = haps.shape[0]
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
    for sg in prange(n_sg):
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
                    intervals[et, 0] = -1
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
                scan_j = np.int64(0)
                prev_lo = np.int64(-1)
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
                            if hu >= 0 or hv >= 0:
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
                    if j < 0:
                        j = np.int64(0)
                    if j >= scan_j:
                        intervals[et, 1] = prev_hi
                        continue
                    hi = prev_hi
                    for i in range(j, scan_j):
                        use_p = i >= mat_site
                        hu = haps[pu if use_p else u, i]
                        hv = haps[pv if use_p else v, i]
                        if hu != hv and not skipped(win, s, i):
                            if hu >= 0 or hv >= 0:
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
                scan_j = np.int64(0)
                last_uncond = np.int64(-1)
                for q in range(founders_n + 1):
                    last_p[q] = -1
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
                    if j < 0:
                        j = np.int64(0)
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
    intervals = _compute_shared_intervals(
        n_entries, ent_sample, ent_u, ent_v, ent_partner, ent_site, haps, win, total_sites, mat_site, suf_perm
    )
    span_lo = total_sites
    span_hi = np.int64(0)
    for e in range(n_entries):
        lv = intervals[e, 0]
        hv = intervals[e, 1]
        if lv < span_lo:
            span_lo = lv
        if hv + 1 > span_hi:
            span_hi = hv + 1
    if span_lo < 0:
        span_lo = np.int64(0)
    if span_hi > total_sites:
        span_hi = total_sites
    # group by (u, v), sort by (lo, hi, sample, event), mark overlapping pairs of samples
    # Stable O(n log n) multi-key radix mergesort preserving exact lexicographic tie order.
    order = np.argsort(ent_event, kind="mergesort")
    order2 = np.empty(n_entries, np.int64)
    tmp = np.empty(n_entries, np.int64)
    for i in range(n_entries):
        tmp[i] = ent_sample[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_entries):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_entries):
        tmp[i] = intervals[order[i], 1]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_entries):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_entries):
        tmp[i] = intervals[order[i], 0]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_entries):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_entries):
        tmp[i] = ent_v[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_entries):
        order2[i] = order[p[i]]
    order, order2 = order2, order
    for i in range(n_entries):
        tmp[i] = ent_u[order[i]]
    p = np.argsort(tmp, kind="mergesort")
    for i in range(n_entries):
        order2[i] = order[p[i]]
    order = order2
    # Exact 2-pass linear sweep-line per (u, v) group (order is non-decreasing in lo):
    # forward pass tracks top-2 distinct-sample hi; backward pass tracks bottom-2 distinct-sample lo.
    shared = np.zeros(n_entries, np.bool_)
    g0 = 0
    while g0 < n_entries:
        a0 = order[g0]
        gu = ent_u[a0]
        gv = ent_v[a0]
        g1 = g0 + 1
        while g1 < n_entries and ent_u[order[g1]] == gu and ent_v[order[g1]] == gv:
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
            sa = ent_sample[a]
            if best_s1 >= 0 and best_s1 != sa:
                if la < best_hi1:
                    shared[a] = True
            elif best_s2 >= 0 and la < best_hi2:
                shared[a] = True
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
            sa = ent_sample[a]
            if min_s1 >= 0 and min_s1 != sa:
                if min_lo1 < ha:
                    shared[a] = True
            elif min_s2 >= 0 and min_lo2 < ha:
                shared[a] = True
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
    )
    return total


__all__ = [
    "path_switch_events",
    "transition_intervals",
    "transition_list",
    "event_order",
    "canonical_sites",
    "removed_events_raw",
    "shared_savings",
]
