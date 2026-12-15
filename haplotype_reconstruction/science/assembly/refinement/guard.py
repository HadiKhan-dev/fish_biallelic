"""The coarse-move guard ("shared junction"): switch events of sample paths and shared savings.

Owns local tracebacks and the shared-switch charge; never decides a count.
The event scan remains quadratic within a transition group; no unreviewed shortcut changes sharing.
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
                if override:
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


@kernel(overloads=overloads_for(__name__, "path_switch_events"), cache=True, parallel=True, nogil=True)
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
            )
        return start_state, end_state, total, counts, big_events, big_costs
    return start_state, end_state, total, counts, events, event_costs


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
    order = np.arange(count)
    for i in range(1, count):
        j = i
        while j > 0:
            a, b = order[j - 1], order[j]
            if (events[a, 0], events[a, 1], events[a, 2]) > (events[b, 0], events[b, 1], events[b, 2]):
                order[j - 1], order[j] = b, a
                j -= 1
            else:
                break
    return order


@kernel(overloads=overloads_for(__name__, "canonical_sites"), cache=True, nogil=True)
def canonical_sites(events, count, s, haps, leaves, win, offsets, first, second, focal, p1, p2, rows, lo_site):
    """A copy of one path's first `count` switch events (site, state before, state after) with every site moved to
    the leftmost site of the event's evidence interval: lo + 1, lo the last site before it (lo_site - 1 when there is
    none at or after lo_site) where sample s has evidence and the two states' genotypes differ. With focal >= 0
    founder focal's rows are replaced on blocks [p1, p2) by `rows` (the panel with the move). Inside the interval the
    two states have equal emissions, so the event is the same switch wherever the traceback placed it there."""
    out = events[:count].copy()
    lo_override = offsets[p1] if focal >= 0 else 0
    hi_override = offsets[p2] if focal >= 0 else 0
    for e in range(count):
        j = events[e, 0]
        x1, y1 = first[events[e, 1]], second[events[e, 1]]
        x2, y2 = first[events[e, 2]], second[events[e, 2]]
        lo = lo_site - 1
        b = len(offsets) - 2
        while b > 0 and offsets[b] > j - 1:
            b -= 1
        for i in range(j - 1, lo_site - 1, -1):
            while b > 0 and offsets[b] > i:
                b -= 1
            if skipped(win, s, i):
                continue
            if focal >= 0 and lo_override <= i < hi_override:
                r = rows[b - p1]
                own = leaves[b][r, i - offsets[b]]
                d1 = pair_code7(own if x1 == focal else haps[x1, i], own if y1 == focal else haps[y1, i])
                d2 = pair_code7(own if x2 == focal else haps[x2, i], own if y2 == focal else haps[y2, i])
            else:
                d1 = pair_code7(haps[x1, i], haps[y1, i])
                d2 = pair_code7(haps[x2, i], haps[y2, i])
            if d1 != d2:
                lo = i
                break
        out[e, 0] = lo + 1
    return out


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
    trans = np.empty((4, 2), np.int64)
    # one-way events (FIFO pairing of the focal founder's excursions per sample)
    n_events = len(rem_events)
    one_way = np.ones(n_events, np.bool_)
    for i in range(len(rem_sample)):
        lo, hi = rem_offsets[i], rem_offsets[i + 1]
        open_flag = np.zeros(hi - lo, np.bool_)
        key_u = np.full(hi - lo, -1, np.int64)
        key_v = np.full(hi - lo, -1, np.int64)
        for e in range(hi - lo):
            ev = rem_events[lo + e]
            n = transition_list(first, second, ev[1], ev[2], trans)
            if n != 1:
                continue
            u, v = trans[0, 0], trans[0, 1]
            if focal != u and focal != v:
                continue
            key_u[e], key_v[e] = u, v
            partner = -1
            for w in range(e):
                if open_flag[w] and key_u[w] == v and key_v[w] == u:
                    partner = w
                    break
            if partner >= 0:
                open_flag[partner] = False
                one_way[lo + partner] = False
                one_way[lo + e] = False
            else:
                open_flag[e] = True
    # entries: every transition of every one-way event
    n_entries = 0
    for i in range(len(rem_sample)):
        for e in range(rem_offsets[i], rem_offsets[i + 1]):
            if one_way[e]:
                n_entries += transition_list(first, second, rem_events[e, 1], rem_events[e, 2], trans)
    if n_entries == 0:
        return 0.0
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
    intervals = np.empty((n_entries, 2), np.int64)
    founders_n = haps.shape[0]
    for e in range(n_entries):
        s = ent_sample[e]
        u = ent_u[e]
        v = ent_v[e]
        partner = ent_partner[e]
        j = ent_site[e]
        lo = -1
        for i in range(j - 1, -1, -1):
            hu = haps[u, i]
            hv = haps[v, i]
            if hu != hv and not skipped(win, s, i):
                if partner >= 0:
                    hw = haps[partner, i]
                    if pair_code7(hu, hw) != pair_code7(hv, hw):
                        lo = i
                        break
                elif hu >= 0 or hv >= 0:
                    lo = i
                    break
                else:
                    matched = False
                    for w in range(founders_n):
                        if w != u and w != v and (haps[w, i] == hu or haps[w, i] == hv):
                            matched = True
                            break
                    if matched:
                        lo = i
                        break
        hi = total_sites
        for i in range(j, total_sites):
            hu = haps[u, i]
            hv = haps[v, i]
            if hu != hv and not skipped(win, s, i):
                if partner >= 0:
                    hw = haps[partner, i]
                    if pair_code7(hu, hw) != pair_code7(hv, hw):
                        hi = i
                        break
                elif hu >= 0 or hv >= 0:
                    hi = i
                    break
                else:
                    matched = False
                    for w in range(founders_n):
                        if w != u and w != v and (haps[w, i] == hu or haps[w, i] == hv):
                            matched = True
                            break
                    if matched:
                        hi = i
                        break
        intervals[e, 0] = lo
        intervals[e, 1] = hi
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
    shared = np.zeros(n_entries, np.bool_)
    for x in range(n_entries):
        a = order[x]
        for y in range(x + 1, n_entries):
            b = order[y]
            if ent_u[b] != ent_u[a] or ent_v[b] != ent_v[a]:
                break
            if intervals[b, 0] >= intervals[a, 1]:
                break
            if ent_sample[a] != ent_sample[b] and max(intervals[a, 0], intervals[b, 0]) < min(
                intervals[a, 1], intervals[b, 1]
            ):
                shared[a] = True
                shared[b] = True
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
