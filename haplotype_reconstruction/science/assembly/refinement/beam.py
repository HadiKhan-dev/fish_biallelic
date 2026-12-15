"""The polish's bounded window-beam proposer of the map-aware binned surrogate; proposals only.

Owns the map-aware bounded escape proposer; never accepts a move or changes K.
Method: docs/methods/founder_refinement.md#polish (RS15–RS16).

The window problems maximise a binned unordered (Potts) surrogate H whose switch costs are
per-sample and per-bin map-derived (the Q-state reset law of rho composed between the
midpoints of a sample's informative bins), with the surrogate's own flank messages
(potts_bin_messages). For every (founder, window) a bounded beam (BEAM_WIDTH partial paths per
unit, box bounds, pairwise dominance that never lets an incumbent prefix erase a distinct one)
finds the best path that differs from the incumbent; it is offered only if its H exceeds the
incumbent's by the offer quantum. A window whose box bound cannot
exceed the incumbent's H by the offer quantum offers nothing and skips the beam. Exact acceptance (acceptance.py)
decides every
move. The beam is an approximate H search by design; its cut counts are reported as
beam_cut / beam_binding in the proposal statistics. It reads the workspace's binned emissions (the window
programmes' surrogate: floor-2 robust emissions over kept sites with a called local row, predictive classes for
uncalled alleles). Used only by the polish (fit.SweepEngine.beam_escape and long_repair).
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange
from numba.typed import List

from haplotype_reconstruction.core.kernels import kernel, sigs

from ...shared.alleles import complement_calls
from .. import orders as tie_rules
from ..pairs import emission_pair_index as pair
from .objective import row_max, unordered_pairs
from .overloads import overloads_for
from .parameters import POLISH_BEAM_WIDTH as BEAM_WIDTH
from .parameters import PROGRAMME_RELATIVE_MARGIN
from .proposals import refinement_windows, window_templates
from .window import switch_cost


@kernel(cache=True, overloads=(), inline="always", nogil=True)
def bin_cost(rho, s, j, states):
    """Q-state switch cost of sample s entering bin j (+inf without a preceding informative bin)."""
    return switch_cost(rho[s, j], states)


@kernel(overloads=overloads_for(__name__, "compose_bin_resets"), cache=True, parallel=True, nogil=True)
def compose_bin_resets(flags, hazards):
    """float64 (S, bins) reset probability entering each informative bin of every sample (0 at a
    sample's first informative bin and at uninformative bins): rho = 1 - exp(-sum of the bin-midpoint
    hazards since the previous informative bin)."""
    samples, bins = flags.shape
    out = np.zeros((samples, bins))
    for s in prange(samples):
        seen = False
        mass = 0.0
        for j in range(bins):
            if seen:
                mass += hazards[j]
            if not flags[s, j]:
                continue
            if seen:
                out[s, j] = -math.expm1(-mass)
            seen = True
            mass = 0.0
    return out


@kernel(overloads=overloads_for(__name__, "rank_table"), cache=True, parallel=True, nogil=True)
def rank_table(emissions, bin_offsets, max_pairs):
    """(S, bins, 1 + max_pairs) surrogate table: column 0 the informative-bin flag, columns 1 + pair
    the binned pair emissions (component_workspace.binned_emissions laid out per bin)."""
    samples = emissions[0].shape[0]
    out = np.zeros((samples, bin_offsets[-1], 1 + max_pairs))
    for s in prange(samples):
        for b in range(len(emissions)):
            e = emissions[b]
            for t in range(e.shape[2]):
                j = bin_offsets[b] + t
                informative = False
                for z in range(e.shape[1]):
                    v = e[s, z, t]
                    out[s, j, 1 + z] = v
                    if v != 0.0:
                        informative = True
                out[s, j, 0] = 1.0 if informative else 0.0
    return out


@kernel(overloads=overloads_for(__name__, "rank_table_ragged"), cache=True, parallel=True, nogil=True)
def rank_table_ragged(emissions, bin_offsets, col_offsets):
    """Compact ragged surrogate table ``flat[S, sum_j (1 + pairs_j)]`` plus ``informative[S, bins]``.

    Eliminates both the 2 unused columns and up to 13x rectangular padding across mixed-R blocks (A18-10).
    """
    samples = emissions[0].shape[0]
    total_bins = bin_offsets[-1]
    flat = np.zeros((samples, col_offsets[-1]), np.float64)
    inf = np.zeros((samples, total_bins), np.bool_)
    for s in prange(samples):
        for b in range(len(emissions)):
            e = emissions[b]
            for t in range(e.shape[2]):
                j = bin_offsets[b] + t
                base = col_offsets[j]
                informative = False
                for z in range(e.shape[1]):
                    v = e[s, z, t]
                    flat[s, base + 1 + z] = v
                    if v != 0.0:
                        informative = True
                flat[s, base] = 1.0 if informative else 0.0
                inf[s, j] = informative
    return flat, inf


@kernel(overloads=overloads_for(__name__, "potts_bin_messages_ragged"), cache=True, parallel=True, nogil=True)
def potts_bin_messages_ragged(haps, flat_logs, col_offsets, offsets, rho):
    """Normalised Potts flank messages directly over compact ragged bin emissions (zero 3D padding)."""
    first, second = unordered_pairs(len(haps))
    qn = len(first)
    blocks = len(offsets) - 1
    n = flat_logs.shape[0]
    f = np.zeros((blocks + 1, n, qn))
    g = np.zeros_like(f)
    for s in prange(n):
        row = np.zeros(qn)
        for b in range(blocks):
            for j in range(offsets[b], offsets[b + 1]):
                base = col_offsets[j]
                if flat_logs[s, base] == 0.0:
                    continue
                floor = row_max(row) - bin_cost(rho, s, j, qn)
                for q in range(qn):
                    row[q] = max(row[q], floor) + flat_logs[s, base + 1 + pair(haps[first[q], j], haps[second[q], j])]
            row -= row_max(row)
            f[b + 1, s] = row
        row = np.zeros(qn)
        for b in range(blocks - 1, -1, -1):
            for j in range(offsets[b + 1] - 1, offsets[b] - 1, -1):
                base = col_offsets[j]
                if flat_logs[s, base] == 0.0:
                    continue
                for q in range(qn):
                    row[q] += flat_logs[s, base + 1 + pair(haps[first[q], j], haps[second[q], j])]
                floor = row_max(row) - bin_cost(rho, s, j, qn)
                for q in range(qn):
                    row[q] = max(row[q], floor)
            row -= row_max(row)
            g[b, s] = row
    return f, g


@kernel(overloads=overloads_for(__name__, "_slice_unit_logs_ragged"), cache=True, nogil=True)
def _slice_unit_logs_ragged(flat_logs, col_offsets, lo, hi, unit_max_pairs):
    """Materialise one active unit's compact (S, hi - lo, 1 + unit_max_pairs) table from ragged storage."""
    n = flat_logs.shape[0]
    width = hi - lo
    out = np.zeros((n, width, 1 + unit_max_pairs), np.float64)
    for s in range(n):
        for t in range(width):
            j = lo + t
            base = col_offsets[j]
            ncols = col_offsets[j + 1] - base
            for k in range(ncols):
                out[s, t, k] = flat_logs[s, base + k]
    return out


@kernel(overloads=overloads_for(__name__, "potts_bin_messages"), cache=True, parallel=True, nogil=True)
def potts_bin_messages(haps, logs, offsets, rho):
    """The surrogate's own normalised flank messages at every block boundary: forward
    switch-then-emission, backward emission-then-switch, per informative bin, Q-state map costs."""
    first, second = unordered_pairs(len(haps))
    qn = len(first)
    blocks = len(offsets) - 1
    n = len(logs)
    f = np.zeros((blocks + 1, n, qn))
    g = np.zeros_like(f)
    for s in prange(n):
        row = np.zeros(qn)
        for b in range(blocks):
            for j in range(offsets[b], offsets[b + 1]):
                if logs[s, j, 0] == 0.0:
                    continue
                floor = row_max(row) - bin_cost(rho, s, j, qn)
                for q in range(qn):
                    row[q] = max(row[q], floor) + logs[s, j, 1 + pair(haps[first[q], j], haps[second[q], j])]
            row -= row_max(row)
            f[b + 1, s] = row
        row = np.zeros(qn)
        for b in range(blocks - 1, -1, -1):
            for j in range(offsets[b + 1] - 1, offsets[b] - 1, -1):
                if logs[s, j, 0] == 0.0:
                    continue
                for q in range(qn):
                    row[q] += logs[s, j, 1 + pair(haps[first[q], j], haps[second[q], j])]
                floor = row_max(row) - bin_cost(rho, s, j, qn)
                for q in range(qn):
                    row[q] = max(row[q], floor)
            row -= row_max(row)
            g[b, s] = row
    return f, g


_F64_3 = sigs("f64[3]")[0][0]
_BEAM_TABLE = sigs("(f64[3]*2, i16[3]*2, f64[3]*2)")[0][0]


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _sum_max_row(a, b):
    """max_z (a[z] + b[z]) without allocating a (Q,) temporary."""
    n = len(a)
    best = a[0] + b[0]
    for z in range(1, n):
        v = a[z] + b[z]
        if v > best:
            best = v
    return best


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _focal_partition(first, second, focal):
    """Split pair states into focal-active (with partner founder) and background indices in O(Q)."""
    q = len(first)
    n_act = 0
    for z in range(q):
        if first[z] == focal or second[z] == focal:
            n_act += 1
    active = np.empty(n_act, np.int64)
    active_other = np.empty(n_act, np.int64)
    bg = np.empty(q - n_act, np.int64)
    ai = 0
    bi = 0
    for z in range(q):
        aa = first[z]
        bb = second[z]
        if aa == focal:
            active[ai] = z
            active_other[ai] = bb
            ai += 1
        elif bb == focal:
            active[ai] = z
            active_other[ai] = aa
            ai += 1
        else:
            bg[bi] = z
            bi += 1
    return active, active_other, bg


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _fill_unit_prefix_seg(logs, cols, first, second, bg, prefix, seg):
    """Fill background prefix sums and segment maxima into preallocated buffers (unit-stride over bg)."""
    n, b, _ = logs.shape
    nb = len(bg)
    for s in range(n):
        for zi in range(nb):
            prefix[s, 0, zi] = 0.0
        for j in range(b):
            if logs[s, j, 0] != 0.0:
                for zi in range(nb):
                    state = bg[zi]
                    e = logs[s, j, 1 + pair(cols[first[state], j], cols[second[state], j])]
                    prefix[s, j + 1, zi] = prefix[s, j, zi] + e
            else:
                for zi in range(nb):
                    prefix[s, j + 1, zi] = prefix[s, j, zi]
        for t in range(b):
            for j in range(t, b):
                best = -np.inf
                for zi in range(nb):
                    v = prefix[s, j + 1, zi] - prefix[s, t, zi]
                    if v > best:
                        best = v
                seg[s, t, j] = best


@kernel(overloads="f64[3], i64[2], i64[1], i64[1]", cache=True, nogil=True)
def _beam_state_tables(logs, cols, first, second):
    """Focal-independent unit tables shared across all focals of a window:
    all_prefix[s, j, z] = sum_{m < j} e_m(z) and per-(s, t, j) top-state segment maxima
    (best, bx, by, mx, my) so any focal's background seg[s, t, j] extracts in O(1)."""
    n, b, _ = logs.shape
    q = len(first)
    all_prefix = np.zeros((n, b + 1, q))
    seg_best = np.full((n, b, b), -np.inf)
    seg_bx = np.full((n, b, b), -1, np.int16)
    seg_by = np.full((n, b, b), -1, np.int16)
    seg_mx = np.full((n, b, b), -np.inf)
    seg_my = np.full((n, b, b), -np.inf)
    for s in range(n):
        for j in range(b):
            if logs[s, j, 0] != 0.0:
                for z in range(q):
                    e = logs[s, j, 1 + pair(cols[first[z], j], cols[second[z], j])]
                    all_prefix[s, j + 1, z] = all_prefix[s, j, z] + e
            else:
                for z in range(q):
                    all_prefix[s, j + 1, z] = all_prefix[s, j, z]
        for t in range(b):
            for j in range(t, b):
                best_v = -np.inf
                bx_v = -1
                by_v = -1
                for z in range(q):
                    v = all_prefix[s, j + 1, z] - all_prefix[s, t, z]
                    if v > best_v:
                        best_v = v
                        bx_v = first[z]
                        by_v = second[z]
                seg_best[s, t, j] = best_v
                seg_bx[s, t, j] = np.int16(bx_v)
                seg_by[s, t, j] = np.int16(by_v)
                mx_v = -np.inf
                my_v = -np.inf
                if bx_v >= 0:
                    for z in range(q):
                        v = all_prefix[s, j + 1, z] - all_prefix[s, t, z]
                        fa = first[z]
                        fb = second[z]
                        if fa != bx_v and fb != bx_v and v > mx_v:
                            mx_v = v
                        if fa != by_v and fb != by_v and v > my_v:
                            my_v = v
                seg_mx[s, t, j] = mx_v
                seg_my[s, t, j] = my_v
    return all_prefix, seg_best, seg_bx, seg_by, seg_mx, seg_my


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _extract_focal_seg(seg_best, seg_bx, seg_by, seg_mx, seg_my, focal, seg_out):
    """Extract focal-specific background segment maxima into reusable seg_out in O(N b^2)."""
    n, b, _ = seg_best.shape
    f16 = np.int16(focal)
    for s in range(n):
        for t in range(b):
            for j in range(t, b):
                if seg_bx[s, t, j] == f16:
                    seg_out[s, t, j] = seg_mx[s, t, j]
                elif seg_by[s, t, j] == f16:
                    seg_out[s, t, j] = seg_my[s, t, j]
                else:
                    seg_out[s, t, j] = seg_best[s, t, j]


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _extend_inplace(buf, logs, rho, states, cols, candidate, first, second, focal):
    """In-place full-state recursion of one unit on buf (N, Q), zero heap allocations."""
    n, b, _ = logs.shape
    q = len(first)
    for s in range(n):
        for j in range(b):
            if logs[s, j, 0] == 0.0:
                continue
            floor = row_max(buf[s]) - bin_cost(rho, s, j, states)
            cj = candidate[j]
            for z in range(q):
                aa = first[z]
                bb = second[z]
                ra = cj if aa == focal else cols[aa, j]
                rb = cj if bb == focal else cols[bb, j]
                v = buf[s, z]
                if floor > v:
                    v = floor
                buf[s, z] = v + logs[s, j, 1 + pair(ra, rb)]


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _extend_normalize_into(src, dst, logs, rho, states, cols, candidate, first, second, focal):
    """Fused copy + extend + normalize per sample into dst (N, Q), zero heap allocations."""
    n, b, _ = logs.shape
    q = len(first)
    total = 0.0
    for s in range(n):
        for z in range(q):
            dst[s, z] = src[s, z]
        for j in range(b):
            if logs[s, j, 0] == 0.0:
                continue
            floor = row_max(dst[s]) - bin_cost(rho, s, j, states)
            cj = candidate[j]
            for z in range(q):
                aa = first[z]
                bb = second[z]
                ra = cj if aa == focal else cols[aa, j]
                rb = cj if bb == focal else cols[bb, j]
                v = dst[s, z]
                if floor > v:
                    v = floor
                dst[s, z] = v + logs[s, j, 1 + pair(ra, rb)]
        top = row_max(dst[s])
        for z in range(q):
            dst[s, z] -= top
        total += top
    return total


@kernel(
    overloads="f64[3], f64[2], i64, i64[2], i64[2], i64, i64[1]*3, f64[3], f64[3], f64[2]*3",
    cache=True, nogil=True,
)
def _box_unit_core(
    logs,
    rho,
    states,
    cols,
    candidates,
    focal,
    active,
    active_other,
    bg,
    prefix,
    seg,
    tail,
    out,
    endseg,
):
    """Allocation-free inner loop for window box bound per unit into out (optionally saving endseg)."""
    n, b, _ = logs.shape
    k = len(active)
    nb = len(bg)
    rmax = len(candidates)
    save_endseg = endseg.shape[0] > 0
    indexed_prefix = prefix.shape[2] != nb
    ue = np.empty(b)
    best_floor = np.empty(b)
    tail_active = np.empty(k)
    out_active = np.empty(k)
    vals = np.empty(k)
    floors = np.empty(b)
    tail_plus_b = np.empty(nb)
    bg_out = np.empty(nb)
    for s in range(n):
        if indexed_prefix:
            for zi in range(nb):
                z = bg[zi]
                tail_plus_b[zi] = tail[s, z] + prefix[s, b, z]
            for j in range(b):
                best_ue = -np.inf
                for zi in range(nb):
                    v = tail_plus_b[zi] - prefix[s, j, bg[zi]]
                    if v > best_ue:
                        best_ue = v
                ue[j] = best_ue
                if save_endseg:
                    endseg[s, j] = best_ue
                best_floor[j] = -np.inf
        else:
            for zi in range(nb):
                tail_plus_b[zi] = tail[s, bg[zi]] + prefix[s, b, zi]
            for j in range(b):
                best_ue = -np.inf
                for zi in range(nb):
                    v = tail_plus_b[zi] - prefix[s, j, zi]
                    if v > best_ue:
                        best_ue = v
                ue[j] = best_ue
                if save_endseg:
                    endseg[s, j] = best_ue
                best_floor[j] = -np.inf
        for zi in range(k):
            tail_active[zi] = tail[s, active[zi]]
            out_active[zi] = -np.inf
        for r in range(rmax):
            for zi in range(k):
                vals[zi] = tail_active[zi]
            for j in range(b):
                floors[j] = -np.inf
            for j in range(b - 1, -1, -1):
                if logs[s, j, 0] == 0.0:
                    continue
                top = ue[j]
                for t in range(j + 1, b):
                    v = floors[t] + seg[s, j, t - 1]
                    if v > top:
                        top = v
                cr = candidates[r, j]
                for zi in range(k):
                    other = active_other[zi]
                    rb = cr if other == focal else cols[other, j]
                    v = vals[zi] + logs[s, j, 1 + pair(cr, rb)]
                    vals[zi] = v
                    if v > top:
                        top = v
                fl = top - bin_cost(rho, s, j, states)
                floors[j] = fl
                for zi in range(k):
                    if fl > vals[zi]:
                        vals[zi] = fl
            for zi in range(k):
                if vals[zi] > out_active[zi]:
                    out_active[zi] = vals[zi]
            for j in range(b):
                if floors[j] > best_floor[j]:
                    best_floor[j] = floors[j]
        for zi in range(k):
            out[s, active[zi]] = out_active[zi]
        for zi in range(nb):
            bg_out[zi] = tail_plus_b[zi]
        if indexed_prefix:
            for j in range(b):
                bf = best_floor[j]
                for zi in range(nb):
                    v = bf + prefix[s, j, bg[zi]]
                    if v > bg_out[zi]:
                        bg_out[zi] = v
        else:
            for j in range(b):
                bf = best_floor[j]
                for zi in range(nb):
                    v = bf + prefix[s, j, zi]
                    if v > bg_out[zi]:
                        bg_out[zi] = v
        for zi in range(nb):
            out[s, bg[zi]] = bg_out[zi]


@kernel(
    overloads="f64[3], i64, f64[3], f64[2], i64, i64[2], i64[2], i64, i64[1]*3, f64[3], f64[3], f64[2]*3",
    cache=True, nogil=True,
)
def _rank_children_core(
    messages,
    n_parents,
    logs,
    rho,
    states,
    cols,
    candidates,
    focal,
    active,
    active_other,
    bg,
    prefix,
    seg,
    endseg,
    tail,
    totals,
):
    """Allocation-free inner loop for child upper bounds into totals[:n_parents, :rmax]."""
    n, b, _ = logs.shape
    rmax = len(candidates)
    k = len(active)
    nb = len(bg)
    indexed_prefix = prefix.shape[2] != nb
    bgbase = np.empty(b)
    parent_active = np.empty(k)
    tail_active = np.empty(k)
    focalvals = np.empty(k)
    floors = np.empty(b)
    for p in range(n_parents):
        for r in range(rmax):
            totals[p, r] = 0.0
    for p in range(n_parents):
        for s in range(n):
            endbase = -np.inf
            bgstart = -np.inf
            if indexed_prefix:
                for zi in range(nb):
                    z = bg[zi]
                    mz = messages[p, s, z]
                    if mz > bgstart:
                        bgstart = mz
                    eb = mz + prefix[s, b, z] + tail[s, z]
                    if eb > endbase:
                        endbase = eb
                for j in range(b):
                    bb_j = -np.inf
                    for zi in range(nb):
                        z = bg[zi]
                        v = messages[p, s, z] + prefix[s, j + 1, z]
                        if v > bb_j:
                            bb_j = v
                    bgbase[j] = bb_j
            else:
                for zi in range(nb):
                    z = bg[zi]
                    mz = messages[p, s, z]
                    if mz > bgstart:
                        bgstart = mz
                    eb = mz + prefix[s, b, zi] + tail[s, z]
                    if eb > endbase:
                        endbase = eb
                for j in range(b):
                    bb_j = -np.inf
                    for zi in range(nb):
                        v = messages[p, s, bg[zi]] + prefix[s, j + 1, zi]
                        if v > bb_j:
                            bb_j = v
                    bgbase[j] = bb_j
            for zi in range(k):
                z = active[zi]
                parent_active[zi] = messages[p, s, z]
                tail_active[zi] = tail[s, z]
            for r in range(rmax):
                for zi in range(k):
                    focalvals[zi] = parent_active[zi]
                bgmax = bgstart
                for j in range(b):
                    if logs[s, j, 0] != 0.0:
                        fmax = -np.inf
                        for zi in range(k):
                            if focalvals[zi] > fmax:
                                fmax = focalvals[zi]
                        fl = (bgmax if bgmax > fmax else fmax) - bin_cost(rho, s, j, states)
                        floors[j] = fl
                        cr = candidates[r, j]
                        for zi in range(k):
                            other = active_other[zi]
                            rb = cr if other == focal else cols[other, j]
                            v = focalvals[zi]
                            if fl > v:
                                v = fl
                            focalvals[zi] = v + logs[s, j, 1 + pair(cr, rb)]
                    else:
                        floors[j] = -np.inf
                    bgmax = bgbase[j]
                    for t in range(j + 1):
                        v = floors[t] + seg[s, t, j]
                        if v > bgmax:
                            bgmax = v
                value = endbase
                for t in range(b):
                    v = floors[t] + endseg[s, t]
                    if v > value:
                        value = v
                for zi in range(k):
                    v = focalvals[zi] + tail_active[zi]
                    if v > value:
                        value = v
                totals[p, r] += value


@kernel(overloads=overloads_for(__name__, "unit_tables"), cache=True, nogil=True)
def unit_tables(logs, cols, first, second, focal, tail):
    """Background segment maxima, shared by every child and parent at this unit."""
    n, b, _ = logs.shape
    active, _, bg = _focal_partition(first, second, focal)
    nb = len(bg)
    prefix = np.empty((n, b + 1, nb))
    seg = np.full((n, b, b), -np.inf)
    endseg = np.full((n, b), -np.inf)
    _fill_unit_prefix_seg(logs, cols, first, second, bg, prefix, seg)
    tail_plus_b = np.empty(nb)
    for s in range(n):
        for zi in range(nb):
            tail_plus_b[zi] = tail[s, bg[zi]] + prefix[s, b, zi]
        for t in range(b):
            best = -np.inf
            for zi in range(nb):
                v = tail_plus_b[zi] - prefix[s, t, zi]
                if v > best:
                    best = v
            endseg[s, t] = best
    return active, bg, prefix, seg, endseg


@kernel(overloads=overloads_for(__name__, "rank_children"), cache=True, nogil=True)
def rank_children(
    messages, logs, rho, states, cols, candidates, first, second, focal, tail, active, bg, prefix, seg, endseg
):
    """Child upper bounds, O(B N b Q + B R N (b K + b^2)); no Q loop inside child ranking."""
    parents = messages.shape[0]
    rmax = len(candidates)
    k = len(active)
    active_other = np.empty(k, np.int64)
    for zi in range(k):
        z = active[zi]
        active_other[zi] = second[z] if first[z] == focal else first[z]
    totals = np.empty((parents, rmax))
    _rank_children_core(
        messages,
        parents,
        logs,
        rho,
        states,
        cols,
        candidates,
        focal,
        active,
        active_other,
        bg,
        prefix,
        seg,
        endseg,
        tail,
        totals,
    )
    return totals


@kernel(overloads=overloads_for(__name__, "extend"), cache=True, nogil=True)
def extend(message, logs, rho, states, cols, candidate, first, second, focal):
    """Full-state recursion of one unit, used only for the beam's survivors."""
    out = message.copy()
    _extend_inplace(out, logs, rho, states, cols, candidate, first, second, focal)
    return out


@kernel(overloads=overloads_for(__name__, "box_unit"), cache=True, nogil=True)
def box_unit(logs, rho, states, cols, candidates, first, second, focal, tail):
    """Window box bound per unit (backward: emission then switch; absent bins identity);
    each sample may choose its own row."""
    n, b, _ = logs.shape
    active, active_other, bg = _focal_partition(first, second, focal)
    nb = len(bg)
    prefix = np.empty((n, b + 1, nb))
    seg = np.full((n, b, b), -np.inf)
    _fill_unit_prefix_seg(logs, cols, first, second, bg, prefix, seg)
    out = np.empty_like(tail)
    dummy_endseg = np.empty((0, 0))
    _box_unit_core(
        logs,
        rho,
        states,
        cols,
        candidates,
        focal,
        active,
        active_other,
        bg,
        prefix,
        seg,
        tail,
        out,
        dummy_endseg,
    )
    return out


@kernel(overloads=overloads_for(__name__, "normalized"), cache=True, nogil=True)
def normalized(message):
    out = message.copy()
    total = 0.0
    n, q = out.shape
    for s in range(n):
        top = row_max(out[s])
        for z in range(q):
            out[s, z] -= top
        total += top
    return out, total


@kernel(overloads=overloads_for(__name__, "dominates"), cache=True, nogil=True)
def dominates(loser, loser_total, winner, winner_total, tolerance):
    """sum_s max_z (M_loser - M_winner) + T_loser - T_winner <= tolerance (normalised messages)."""
    difference = loser_total - winner_total
    if not (difference <= tolerance):
        return False
    n, q = loser.shape
    if q == 0:
        return difference <= tolerance
    for s in range(n):
        best = loser[s, 0] - winner[s, 0]
        for z in range(1, q):
            v = loser[s, z] - winner[s, z]
            if v > best or v != v:
                best = v
        difference += best
        if not (difference <= tolerance):
            return False
    return difference <= tolerance


@kernel(
    overloads=(
        "list(f64[3]), list(f64[2]), i64, list(i64[2]), list(i64[2]), i64[1], i64[1], i64, i64[2], f64[2], f64[3], "
        "i64*3, i64[2], f64, f64, i64[1]*3, list(f64[3]), list(f64[3]), list(f64[2]), "
        "list((f64[3], f64[3], i16[3], i16[3], f64[3], f64[3])), f64[3]"
    ),
    cache=True, nogil=True,
)
def _beam_forward_loop(
    logs,
    costs,
    states,
    cols,
    candidates,
    first,
    second,
    focal,
    groups,
    start_msg,
    upper,
    a,
    c,
    width,
    current,
    quantum,
    incumbent,
    active,
    active_other,
    bg,
    prefixes,
    segs,
    endsegs,
    shared_tables,
    seg_buf,
):
    """Allocation-minimized forward beam sweep reusing preallocated scratch and ping-pong buffers."""
    n, q = start_msg.shape
    w = c - a
    use_shared = len(shared_tables) > 0
    cap = width if width > 1 else 1
    max_cohort = 2 * cap
    messages = np.empty((cap, n, q))
    next_messages = np.empty((cap, n, q))
    material = np.empty((max_cohort, n, q))
    totals = np.empty(cap)
    next_totals = np.empty(cap)
    distinct = np.zeros(cap, np.bool_)
    next_distinct = np.zeros(cap, np.bool_)
    paths = np.full((cap, w), -1, np.int64)
    next_paths = np.full((cap, w), -1, np.int64)
    mt = np.empty(max_cohort)
    md = np.empty(max_cohort, np.bool_)
    keep = np.empty(max_cohort, np.bool_)
    selected = np.empty(cap, np.int64)

    # Normalise start message directly into messages[0] (zero extra copy).
    initial = 0.0
    for s in range(n):
        top = row_max(start_msg[s])
        for z in range(q):
            messages[0, s, z] = start_msg[s, z] - top
        initial += top
    totals[0] = initial
    distinct[0] = False
    n_parents = np.int64(1)
    max_dropped = -np.inf
    children = 0
    cuts = 0
    tie_cuts = 0
    dominated = 0
    peak = 1

    for u in range(a, c):
        rmax = len(candidates[u])
        bounds = np.empty((n_parents, rmax))
        if use_shared:
            all_prefix, seg_best, seg_bx, seg_by, seg_mx, seg_my = shared_tables[u - a]
            _extract_focal_seg(seg_best, seg_bx, seg_by, seg_mx, seg_my, focal, seg_buf)
            _rank_children_core(
                messages,
                np.int64(n_parents),
                logs[u],
                costs[u],
                states,
                cols[u],
                candidates[u],
                focal,
                active,
                active_other,
                bg,
                all_prefix,
                seg_buf,
                endsegs[u - a],
                upper[u - a + 1],
                bounds,
            )
        else:
            _rank_children_core(
                messages,
                np.int64(n_parents),
                logs[u],
                costs[u],
                states,
                cols[u],
                candidates[u],
                focal,
                active,
                active_other,
                bg,
                prefixes[u - a],
                segs[u - a],
                endsegs[u - a],
                upper[u - a + 1],
                bounds,
            )
        flat = bounds.ravel()
        n_flat = len(flat)
        children += n_flat
        for v in range(n_flat):
            flat[v] += totals[v // rmax]
        # Rank keys anchored at the unit's best bound: the bounds are totals (~|H|) that a GL
        # perturbation shifts in common by far more than the quantum. Anchoring at the best quantises only
        # contrasts, avoiding rank changes from rounding a common shift on a fixed grid.
        anchor = -np.inf
        for v in range(n_flat):
            if flat[v] > anchor:
                anchor = flat[v]
        if not np.isfinite(anchor):
            anchor = 0.0
        keys = np.empty(n_flat)
        for v in range(n_flat):
            keys[v] = np.floor((flat[v] - anchor) / quantum + 0.5)
        ranked = np.argsort(-keys, kind="mergesort")
        size = min(width, n_flat)
        cohort = size
        if cohort < n_flat:
            cutkey = keys[ranked[size - 1]]
            lim = min(2 * width, n_flat)
            while cohort < lim and keys[ranked[cohort]] == cutkey:
                cohort += 1
        for t in range(cohort, n_flat):
            if flat[ranked[t]] > max_dropped:
                max_dropped = flat[ranked[t]]
            cuts += 1
            if keys[ranked[t]] == keys[ranked[size - 1]]:
                tie_cuts += 1
        order = ranked[:cohort]
        for j in range(cohort):
            v = order[j]
            p = v // rmax
            r = v % rmax
            add = _extend_normalize_into(
                messages[p], material[j], logs[u], costs[u], states, cols[u], candidates[u][r], first, second, focal
            )
            mt[j] = totals[p] + add
            md[j] = distinct[p] or r != current[u, focal]
            keep[j] = True
        for j in range(cohort):
            if not keep[j]:
                continue
            for v in range(cohort):
                if v == j or not keep[v] or (md[j] and not md[v]):
                    continue
                if dominates(material[j], mt[j], material[v], mt[v], 0.0):
                    mutual = dominates(material[v], mt[v], material[j], mt[j], 0.0)
                    if mutual and order[v] > order[j]:
                        continue
                    keep[j] = False
                    dominated += 1
                    break
        used = 0
        for j in range(cohort):
            if not keep[j]:
                continue
            if used < width:
                selected[used] = j
                used += 1
            else:
                if flat[order[j]] > max_dropped:
                    max_dropped = flat[order[j]]
                cuts += 1
        sel = selected[:used]
        canon = np.argsort(order[sel], kind="mergesort")
        sel = sel[canon]
        step = u - a
        for j in range(used):
            v = sel[j]
            p = order[v] // rmax
            r = order[v] % rmax
            next_messages[j] = material[v]
            next_totals[j] = mt[v]
            next_distinct[j] = md[v]
            for uu in range(step):
                next_paths[j, uu] = paths[p, uu]
            next_paths[j, step] = r
        messages, next_messages = next_messages, messages
        totals, next_totals = next_totals, totals
        distinct, next_distinct = next_distinct, distinct
        paths, next_paths = next_paths, paths
        n_parents = used
        if used > peak:
            peak = used

    vals = np.empty(n_parents, np.float64)
    best_all = incumbent
    global_best = -np.inf
    has_distinct = False
    for p in range(n_parents):
        value = totals[p]
        for s in range(n):
            value += _sum_max_row(messages[p, s], upper[w, s])
        vals[p] = value
        if value > best_all:
            best_all = value
        if distinct[p]:
            if (not has_distinct) or value > global_best:
                global_best = value
                has_distinct = True
    best = -np.inf
    chosen = np.full(w, -1, np.int64)
    if has_distinct:
        # Exact two-pass transitive selection against the global distinct maximum: pick the first
        # canonical distinct path whose gap to global_best rounds to zero quanta, while ensuring a
        # valid offer (> incumbent + quantum) is never suppressed by a sub-threshold near-tie.
        must_offer = global_best > incumbent + quantum
        for p in range(n_parents):
            if not distinct[p]:
                continue
            value = vals[p]
            if (
                value == global_best or np.floor((global_best - value) / quantum + 0.5) == 0.0
            ) and (not must_offer or value > incumbent + quantum):
                best = value
                for uu in range(w):
                    chosen[uu] = paths[p, uu]
                break
    cert = np.array([best_all, max_dropped, max(0.0, max_dropped - best_all), incumbent, best])
    counts = np.array([peak, children, cuts, tie_cuts, dominated], np.int64)
    return chosen, best - incumbent, counts, cert


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _zero_inactive_flanks(logs, a, c, start_in, end_in):
    """Return (start_msg, end_msg) with samples lacking informative bins in [a, c) zeroed out.

    Guarantees exact invariance of beam bounds, box-skip tolerances, and certificates to arbitrary
    flanks of samples with zero evidence in [a, c) (matching PolishStores.beam_problem's active key).
    """
    n, q = start_in.shape
    start_out = start_in.copy()
    end_out = end_in.copy()
    for s in range(n):
        has = False
        for u in range(a, c):
            lu = logs[u]
            bu = lu.shape[1]
            for j in range(bu):
                if lu[s, j, 0] != 0.0:
                    has = True
                    break
            if has:
                break
        if not has:
            for z in range(q):
                start_out[s, z] = 0.0
                end_out[s, z] = 0.0
    return start_out, end_out


@kernel(overloads=overloads_for(__name__, "beam_template"), cache=True, nogil=True)
def beam_template(
    logs, costs, states, cols, candidates, first, second, focal, groups, fwd, bwd, a, c, width, current, quantum
):
    """One (founder, window) beam: the best distinct path, its H gain over the incumbent, counts and
    the H certificate (best, largest dropped bound, gap, incumbent, best distinct)."""
    n, q = fwd.shape[1:]
    w = c - a
    active, active_other, bg = _focal_partition(first, second, focal)
    nb = len(bg)
    prefixes = List()
    segs = List()
    endsegs = List()
    for u in range(a, c):
        b_u = logs[u].shape[1]
        prefixes.append(np.empty((n, b_u + 1, nb)))
        segs.append(np.full((n, b_u, b_u), -np.inf))
        endsegs.append(np.empty((n, b_u)))
    start_msg, end_msg = _zero_inactive_flanks(logs, a, c, fwd[groups[a, 0]], bwd[groups[c - 1, 1]])
    upper = np.empty((w + 1, n, q))
    upper[w] = end_msg
    for u in range(c - 1, a - 1, -1):
        _fill_unit_prefix_seg(logs[u], cols[u], first, second, bg, prefixes[u - a], segs[u - a])
        _box_unit_core(
            logs[u],
            costs[u],
            states,
            cols[u],
            candidates[u],
            focal,
            active,
            active_other,
            bg,
            prefixes[u - a],
            segs[u - a],
            upper[u - a + 1],
            upper[u - a],
            endsegs[u - a],
        )
    base = start_msg.copy()
    for u in range(a, c):
        _extend_inplace(base, logs[u], costs[u], states, cols[u], candidates[u][current[u, focal]], first, second, focal)
    incumbent = 0.0
    for s in range(n):
        incumbent += _sum_max_row(base[s], upper[w, s])
    # The box bound over every path of the window (each sample choosing its own rows)
    # cannot beat the incumbent by more than the offer quantum -> no distinct path would be offered
    # so the beam is skipped by the box certificate. The margin covers the bound's
    # different summation order.
    bound = 0.0
    for s in range(n):
        bound += _sum_max_row(start_msg[s], upper[0, s])
    if not bound > incumbent + quantum - PROGRAMME_RELATIVE_MARGIN * max(1.0, abs(incumbent)):
        return (
            np.full(w, -1, np.int64),
            -np.inf,
            np.array([1, 0, 0, 0, 0], np.int64),
            np.array([incumbent, -np.inf, 0.0, incumbent, -np.inf]),
        )
    dummy_shared = List.empty_list(_BEAM_TABLE)
    dummy_seg_buf = np.empty((0, 0, 0))
    return _beam_forward_loop(
        logs,
        costs,
        states,
        cols,
        candidates,
        first,
        second,
        focal,
        groups,
        start_msg,
        upper,
        a,
        c,
        width,
        current,
        quantum,
        incumbent,
        active,
        active_other,
        bg,
        prefixes,
        segs,
        endsegs,
        dummy_shared,
        dummy_seg_buf,
    )


@kernel(
    overloads=(
        "list(f64[3]), list(f64[2]), i64, list(i64[2]), list(i64[2]), i64[1], i64[1], i64, i64[2], f64[3], f64[3], "
        "i64*3, i64[2], f64, list((f64[3], f64[3], i16[3], i16[3], f64[3], f64[3]))"
    ),
    cache=True, nogil=True,
)
def _beam_template_shared(
    logs,
    costs,
    states,
    cols,
    candidates,
    first,
    second,
    focal,
    groups,
    fwd,
    bwd,
    a,
    c,
    width,
    current,
    quantum,
    shared_tables,
):
    """beam_template reusing focal-independent unit state tables across all K focals of a window."""
    n, q = fwd.shape[1:]
    w = c - a
    active, active_other, bg = _focal_partition(first, second, focal)
    max_b = 1
    endsegs = List()
    for u in range(a, c):
        b_u = logs[u].shape[1]
        if b_u > max_b:
            max_b = b_u
        endsegs.append(np.empty((n, b_u)))
    seg_buf = np.full((n, max_b, max_b), -np.inf)
    start_msg, end_msg = _zero_inactive_flanks(logs, a, c, fwd[groups[a, 0]], bwd[groups[c - 1, 1]])
    upper = np.empty((w + 1, n, q))
    upper[w] = end_msg
    for u in range(c - 1, a - 1, -1):
        all_prefix, seg_best, seg_bx, seg_by, seg_mx, seg_my = shared_tables[u - a]
        _extract_focal_seg(seg_best, seg_bx, seg_by, seg_mx, seg_my, focal, seg_buf)
        _box_unit_core(
            logs[u],
            costs[u],
            states,
            cols[u],
            candidates[u],
            focal,
            active,
            active_other,
            bg,
            all_prefix,
            seg_buf,
            upper[u - a + 1],
            upper[u - a],
            endsegs[u - a],
        )
    base = start_msg.copy()
    for u in range(a, c):
        _extend_inplace(base, logs[u], costs[u], states, cols[u], candidates[u][current[u, focal]], first, second, focal)
    incumbent = 0.0
    for s in range(n):
        incumbent += _sum_max_row(base[s], upper[w, s])
    bound = 0.0
    for s in range(n):
        bound += _sum_max_row(start_msg[s], upper[0, s])
    if not bound > incumbent + quantum - PROGRAMME_RELATIVE_MARGIN * max(1.0, abs(incumbent)):
        return (
            np.full(w, -1, np.int64),
            -np.inf,
            np.array([1, 0, 0, 0, 0], np.int64),
            np.array([incumbent, -np.inf, 0.0, incumbent, -np.inf]),
        )
    dummy_prefixes = List.empty_list(_F64_3)
    dummy_segs = List.empty_list(_F64_3)
    return _beam_forward_loop(
        logs,
        costs,
        states,
        cols,
        candidates,
        first,
        second,
        focal,
        groups,
        start_msg,
        upper,
        a,
        c,
        width,
        current,
        quantum,
        incumbent,
        active,
        active_other,
        bg,
        dummy_prefixes,
        dummy_segs,
        endsegs,
        shared_tables,
        seg_buf,
    )


def _leaf_content_keys(leaves, search_alleles_reversed):
    # Keep row identities for the beam and reflect only allele bytes in its
    # alphabetical keys. REF/ALT exchange then leaves the beam order unchanged.
    return tuple(
        tuple(row.tobytes() for row in (complement_calls(block) if search_alleles_reversed else block))
        for block in leaves
    )


class WindowBeam:
    """The component's beam proposer (fixed binned inputs, templates and coarse context)."""

    def __init__(self, workspace, context, genetic_map, reset_rate, probability_floor, *, windows=None):
        self.ws = workspace
        self.leaf_content_keys = _leaf_content_keys(workspace.leaves, workspace.search_alleles_reversed)
        self.blocks = workspace.blocks
        emissions = workspace.emissions
        self.bin_counts = np.asarray([e.shape[2] for e in emissions], np.int64)
        self.bin_offsets = np.r_[0, np.cumsum(self.bin_counts)].astype(np.int64)
        pair_counts = [int(e.shape[1]) for e in emissions]
        self._max_pairs = max(pair_counts)
        self._min_pairs = min(pair_counts)
        self.n_samples = int(emissions[0].shape[0])
        self._bin_pair_counts = np.repeat(np.asarray(pair_counts, np.int64), self.bin_counts)
        self._dense_logs_lazy = None
        if self._min_pairs == self._max_pairs:
            self._dense_logs = rank_table(List(emissions), self.bin_offsets, self._max_pairs)
            self._flat_logs = None
            self._col_offsets = None
            self.informative = np.ascontiguousarray(self._dense_logs[:, :, 0] != 0.0)
        else:
            self._dense_logs = None
            self._col_offsets = np.r_[0, np.cumsum(1 + self._bin_pair_counts)].astype(np.int64)
            self._flat_logs, self.informative = rank_table_ragged(List(emissions), self.bin_offsets, self._col_offsets)
        centers = np.asarray(workspace.bin_centers_morgans, np.float64)
        hazards = np.zeros(len(centers), np.float64)
        if len(centers) > 1:
            floor_hazard = -math.log1p(-float(probability_floor))
            hazards[1:] = np.maximum(float(reset_rate) * np.maximum(np.diff(centers), 0.0), floor_hazard)
        self.rho = compose_bin_resets(self.informative, hazards)
        self.coarse = (
            None
            if context is None
            else ([tuple(int(x) for x in g) for g in context[0]], [np.asarray(p, np.int64) for p in context[1]])
        )
        self.windows = (
            refinement_windows(getattr(workspace, "panels", None), None if self.coarse is None else self.coarse[0], genetic_map)
            if windows is None
            else windows
        )
        self.templates = window_templates(
            self.blocks, None if self.coarse is None else self.coarse[0], windows=self.windows
        )

    @property
    def logs(self):
        """3D (S, total_bins, 1 + max_pairs) view: zero-copy when uniform-R, lazily materialised on demand if mixed-R."""
        if self._dense_logs is not None:
            return self._dense_logs
        if self._dense_logs_lazy is None:
            self._dense_logs_lazy = rank_table(List(self.ws.emissions), self.bin_offsets, self._max_pairs)
        return self._dense_logs_lazy

    @property
    def _logs_nbytes(self) -> int:
        if self._dense_logs is not None:
            return int(self._dense_logs.nbytes)
        return int(self._flat_logs.nbytes + self._col_offsets.nbytes + self.informative.nbytes)

    def nbytes(self):
        keys = sum(len(key) for block in self.leaf_content_keys for key in block)
        return int(self._logs_nbytes + self.rho.nbytes + keys)

    def scratch_bytes(self, founders, threads=1, templates=None, width=None):
        n = self.ws.samples
        q = founders * (founders + 1) // 2
        spans = [
            (a, c) if kind == "fine" else (self.coarse[0][a][0], self.coarse[0][c - 1][1])
            for kind, a, c in (self.templates if templates is None else templates)
            if kind == "fine" or self.coarse is not None
        ]
        b = max((int(self.bin_offsets[c] - self.bin_offsets[a]) for a, c in spans), default=0)
        # + one contiguous copy of the rank table, resets and bin rows per unit kind (generate's unit lists).
        width = BEAM_WIDTH if width is None else int(width)
        return int(
            max(1, threads) * (8 * n * q * (6 * width + 12 + b) + 8 * n * b * b)
            + 16 * (self.blocks + 1) * n * q
            + 2 * (self._logs_nbytes + self.rho.nbytes)
            + 16 * founders * int(self.bin_offsets[-1])
        )

    def _units(self, X, kind):
        if kind == "fine":
            groups = [(b, b + 1) for b in range(self.blocks)]
            paths = [np.arange(panel.rows, dtype=np.int64)[:, None] for panel in self.ws.panels]
        else:
            groups, context = self.coarse
            paths = []
            for u, (a, c) in enumerate(groups):
                unique = {tuple(map(int, row)) for row in (*X[:, a:c], *context[u])}
                paths.append(np.asarray(sorted(unique), np.int64))
        return groups, paths

    def potts_messages(self, X, budget):
        """Compute Potts bin-level forward/backward messages once for panel X."""
        X = np.ascontiguousarray(X, np.int64)
        haps = np.ascontiguousarray(np.repeat(X, self.bin_counts, axis=1), np.int64)
        threads = max(1, int(budget.threads()))
        with budget.scope(threads):
            if self._dense_logs is not None:
                return potts_bin_messages(haps, self._dense_logs, self.bin_offsets, self.rho)
            return potts_bin_messages_ragged(haps, self._flat_logs, self._col_offsets, self.bin_offsets, self.rho)

    def generate(self, X, budget, convention=None, focals=None, templates=None, width=None, stores=None, *, potts=None):
        """Proposals [(kind, first block, end block, founder, rows)] for panel X and statistics. templates:
        [(kind, first unit, end unit)] to solve instead of the component's (the polish's long windows).
        stores: this polish search's last beam problems, restored in current focal order.
        potts: optional precomputed (ff, gg) from potts_messages(X, budget) for reuse across escapes."""
        templates = self.templates if templates is None else templates
        width = BEAM_WIDTH if width is None else int(width)
        X = np.ascontiguousarray(X, np.int64)
        focals = np.arange(len(X)) if focals is None else np.asarray(focals, np.int64)
        reverse = bool(convention)
        stats = dict(
            windows=0,
            certified=0,
            dp=0,
            fixing_dps=0,
            max_frontier=0,
            fallbacks=0,
            changed=0,
            templates_solved=0,
            templates_reused=0,
            beam_truncations=0,
            beam_fallbacks=0,
            beam_cut=0,
            beam_tie_cut=0,
            beam_binding=0,
            dominated=0,
            children=0,
            box_max_gap=0.0,
        )
        proposals = []
        if not len(templates) or not len(focals):
            return proposals, stats
        if not any(label == "fine" or self.coarse is not None for label, _, _ in templates):
            return proposals, stats
        seen = set()
        first, second = unordered_pairs(len(X))
        states = len(first)
        quantum = float(tie_rules.quantum("refine_F", 0.0))
        haps = np.ascontiguousarray(np.repeat(X, self.bin_counts, axis=1), np.int64)
        threads = max(1, int(budget.threads()))
        if potts is not None:
            ff, gg = potts
        else:
            with budget.scope(threads):
                if self._dense_logs is not None:
                    ff, gg = potts_bin_messages(haps, self._dense_logs, self.bin_offsets, self.rho)
                else:
                    ff, gg = potts_bin_messages_ragged(
                        haps, self._flat_logs, self._col_offsets, self.bin_offsets, self.rho
                    )
        per = len(focals)
        # Polish requests every focal. Other callers' restricted banks
        # remain fresh; no partial result can populate a complete slot.
        retained = stores is not None and np.array_equal(focals, np.arange(len(X)))
        # Shared zero-byte C-contiguous dummy arrays keep inactive unit slots
        # type- and index-identical inside the Numba typed Lists without slicing.
        empty_logs = np.empty((0, 0, 1), np.float64)
        empty_cc = np.empty((0, 0), np.float64)
        empty_cols = np.empty((0, 0), np.int64)
        empty_choices = np.empty((0, 0), np.int64)

        for kind in ("fine", "coarse"):
            if kind == "coarse" and self.coarse is None:
                continue
            kind_templates = [(a, c) for label, a, c in templates if label == kind]
            if not kind_templates:
                continue
            groups = [(b, b + 1) for b in range(self.blocks)] if kind == "fine" else self.coarse[0]
            tasks = np.asarray(
                [(a, c, int(f)) for a, c in kind_templates for f in focals], np.int64
            )
            results = [None] * len(tasks)
            problems = []
            if retained:
                for j, (a, c) in enumerate(kind_templates):
                    A, C = groups[a][0], groups[c - 1][1]
                    key, frame, position = stores.beam_problem(
                        kind, a, c, width, reverse, X[:, A:C], ff[A], gg[C]
                    )
                    slot = kind, int(a), int(c), int(width)
                    found = stores.lookup(stores.beam, slot, key)
                    problems.append((slot, key, frame))
                    if found is not None:
                        results[j * per : (j + 1) * per] = [found[position[f]] for f in focals]
            todo = [t for t in range(len(tasks)) if results[t] is None]

            # Lazy per-unit alphabet construction (prepared-row content orders each
            # unit's alphabet; unknown aliases are row-specific): only build units
            # needed by uncached todo tasks or by winning offers decoded below.
            alphabets_cache: dict[int, np.ndarray] = {}

            def get_alphabet(
                u: int,
                _kind: str = kind,
                _groups: list[tuple[int, int]] = groups,
                _cache: dict[int, np.ndarray] = alphabets_cache,
            ) -> np.ndarray:
                arr = _cache.get(u)
                if arr is not None:
                    return arr
                a, c = _groups[u]
                if _kind == "fine":
                    p = np.arange(self.ws.panels[a].rows, dtype=np.int64)[:, None]
                else:
                    context = self.coarse[1]
                    unique = {tuple(map(int, row)) for row in (*X[:, a:c], *context[u])}
                    p = np.asarray(sorted(unique), np.int64)
                order_u = sorted(
                    range(len(p)),
                    key=lambda r: (
                        tuple(self.leaf_content_keys[b][p[r, b - a]] for b in range(a, c)),
                        tuple(p[r]),
                    ),
                    reverse=reverse,
                )
                arr = p[order_u]
                _cache[u] = arr
                return arr

            if todo:
                # Only units touched by at least one uncached todo task are sliced.
                active_u = np.zeros(len(groups), dtype=np.bool_)
                for t in todo:
                    a, c, _ = tasks[t]
                    active_u[a:c] = True
                cur = np.zeros((len(groups), len(X)), np.int64)
                logs = List()
                cc = List()
                cols = List()
                choices = List()
                unit_cost = np.zeros(len(groups), np.int64)
                for u, (a, c) in enumerate(groups):
                    if not active_u[u]:
                        logs.append(empty_logs)
                        cc.append(empty_cc)
                        cols.append(empty_cols)
                        choices.append(empty_choices)
                        continue
                    p = get_alphabet(u)
                    for f in range(len(X)):
                        cur[u, f] = next(r for r, path in enumerate(p) if np.array_equal(path, X[f, a:c]))
                    lo, hi = int(self.bin_offsets[a]), int(self.bin_offsets[c])
                    if self._dense_logs is not None:
                        logs.append(np.ascontiguousarray(self._dense_logs[:, lo:hi]))
                    else:
                        unit_max_pairs = int(self._bin_pair_counts[lo:hi].max()) if hi > lo else 0
                        logs.append(
                            _slice_unit_logs_ragged(self._flat_logs, self._col_offsets, lo, hi, unit_max_pairs)
                        )
                    cc.append(np.ascontiguousarray(self.rho[:, lo:hi]))
                    cols.append(np.ascontiguousarray(haps[:, lo:hi]))
                    choices.append(
                        np.ascontiguousarray(
                            np.concatenate(
                                [
                                    np.repeat(p[:, b - a : b - a + 1], self.bin_counts[b], axis=1)
                                    for b in range(a, c)
                                ],
                                axis=1,
                            ),
                            np.int64,
                        )
                    )
                    unit_cost[u] = len(p) * int(hi - lo)
                groups_arr = np.asarray(groups, np.int64)
                # Group uncached tasks by window template (a, c) so focal-independent unit
                # state tables are built once per unique active unit (even across overlapping
                # templates, in memory-bounded waves) when sharing beats per-focal tables.
                unit_work = np.r_[0, np.cumsum(unit_cost)]
                nb = states - len(X)
                by_template: dict[tuple[int, int], list[int]] = {}
                for t in todo:
                    key_t = (int(tasks[t, 0]), int(tasks[t, 1]))
                    by_template.setdefault(key_t, []).append(t)
                shared_templates = []
                direct_tasks = []
                for (a_t, c_t), ts in by_template.items():
                    if len(ts) * (nb - 1) > 3 * states:
                        shared_templates.append((a_t, c_t, ts))
                    else:
                        direct_tasks.extend(ts)

                if direct_tasks:
                    direct_order = sorted(
                        direct_tasks,
                        key=lambda t: (-int(unit_work[tasks[t, 1]] - unit_work[tasks[t, 0]]), t),
                    )

                    def solve_direct(t, problem=(tasks, logs, cc, cols, choices, groups_arr, cur)):
                        tasks, logs, cc, cols, choices, groups, current = problem
                        a, c, f = tasks[t]
                        return beam_template(
                            logs,
                            cc,
                            states,
                            cols,
                            choices,
                            first,
                            second,
                            f,
                            groups,
                            ff,
                            gg,
                            a,
                            c,
                            width,
                            current,
                            quantum,
                        )

                    for t, result in zip(direct_order, budget.map(solve_direct, direct_order), strict=True):
                        results[t] = result
                    del solve_direct

                if shared_templates:
                    # Build _beam_state_tables ONCE per unique active shared unit in <= 128 MiB waves,
                    # avoiding 2x-4x redundant builds across overlapping windows (e.g. long_repair).
                    shared_templates.sort(key=lambda item: (item[0], item[1]))
                    n_samples = self.n_samples
                    table_budget = 128 << 20
                    wave_templates: list[list[tuple[int, int, list[int]]]] = []
                    cur_wave: list[tuple[int, int, list[int]]] = []
                    cur_units: set[int] = set()
                    cur_bytes = 0
                    for item in shared_templates:
                        a_t, c_t, _ = item
                        add_bytes = 0
                        for u in range(a_t, c_t):
                            if u not in cur_units:
                                bu = int(logs[u].shape[1])
                                add_bytes += 8 * n_samples * ((bu + 1) * states + 5 * bu * bu)
                        if cur_wave and cur_bytes + add_bytes > table_budget:
                            wave_templates.append(cur_wave)
                            cur_wave = []
                            cur_units = set()
                            cur_bytes = 0
                            add_bytes = sum(
                                8 * n_samples * ((int(logs[u].shape[1]) + 1) * states + 5 * int(logs[u].shape[1]) ** 2)
                                for u in range(a_t, c_t)
                            )
                        cur_wave.append(item)
                        cur_units.update(range(a_t, c_t))
                        cur_bytes += add_bytes
                    if cur_wave:
                        wave_templates.append(cur_wave)

                    def build_unit_table(u, _logs=logs, _cols=cols):
                        return _beam_state_tables(_logs[u], _cols[u], first, second)

                    def solve_shared(item, problem=(tasks, logs, cc, cols, choices, groups_arr, cur)):
                        tasks, logs, cc, cols, choices, groups, current = problem
                        t, st_list = item
                        a, c, f = tasks[t]
                        return _beam_template_shared(
                            logs,
                            cc,
                            states,
                            cols,
                            choices,
                            first,
                            second,
                            f,
                            groups,
                            ff,
                            gg,
                            a,
                            c,
                            width,
                            current,
                            quantum,
                            st_list,
                        )

                    for wave in wave_templates:
                        wave_units = sorted({u for a_t, c_t, _ in wave for u in range(a_t, c_t)})
                        unit_tables_map = dict(
                            zip(wave_units, budget.map(build_unit_table, wave_units), strict=True)
                        )
                        shared_work_items = []
                        for a_t, c_t, ts in wave:
                            st_list = List.empty_list(_BEAM_TABLE)
                            for u in range(a_t, c_t):
                                st_list.append(unit_tables_map[u])
                            for t in ts:
                                shared_work_items.append((t, st_list))
                        shared_work_items.sort(
                            key=lambda pair_t: (
                                -int(unit_work[tasks[pair_t[0], 1]] - unit_work[tasks[pair_t[0], 0]]),
                                pair_t[0],
                            )
                        )
                        for (t, _), result in zip(
                            shared_work_items, budget.map(solve_shared, shared_work_items), strict=True
                        ):
                            results[t] = result
                        del shared_work_items, unit_tables_map
                    del build_unit_table, solve_shared
                if retained:
                    for j in sorted({t // per for t in todo}):
                        slot, key, frame = problems[j]
                        block = results[j * per : (j + 1) * per]
                        stores.put(stores.beam, slot, key, [block[f] for f in frame])
                del logs, cc, cols, choices

            paths = [result[0] for result in results]
            values = np.asarray([result[1] for result in results])
            counts = np.asarray([result[2] for result in results])
            cert = np.asarray([result[3] for result in results])
            del results
            stats["max_frontier"] = max(stats["max_frontier"], int(counts[:, 0].max(initial=0)))
            stats["children"] += int(counts[:, 1].sum())
            stats["beam_cut"] += int(counts[:, 2].sum())
            stats["beam_tie_cut"] += int(counts[:, 3].sum())
            stats["dominated"] += int(counts[:, 4].sum())
            stats["beam_binding"] += int(np.count_nonzero(counts[:, 2]))
            stats["box_max_gap"] = max(stats["box_max_gap"], float(cert[:, 2].max(initial=0.0)))
            for t, (i, j, f) in enumerate(tasks):
                a, c = groups[i][0], groups[j - 1][1]
                stats["certified"] += int(cert[t, 2] <= quantum)
                path = paths[t][: j - i]
                if np.any(path < 0):
                    continue
                # Offer only a surrogate improvement above the offer quantum.
                if not values[t] > quantum:
                    continue
                rows = np.concatenate([get_alphabet(u)[path[u - i]] for u in range(i, j)])
                if np.array_equal(rows, X[f, a:c]):
                    continue
                key = kind, a, c, int(f), tuple(map(int, rows))
                if key in seen:
                    continue
                seen.add(key)
                proposals.append((kind, a, c, int(f), rows))
            stats["windows"] += len(tasks)
            stats["dp"] += len(todo)
            stats["templates_solved"] += len(todo) // max(1, per)
            stats["templates_reused"] += (len(tasks) - len(todo)) // max(1, per)
        stats.update(changed=len(proposals))
        return proposals, stats


__all__ = [
    "pair",
    "bin_cost",
    "compose_bin_resets",
    "rank_table",
    "potts_bin_messages",
    "unit_tables",
    "rank_children",
    "extend",
    "box_unit",
    "normalized",
    "dominates",
    "beam_template",
    "WindowBeam",
]
