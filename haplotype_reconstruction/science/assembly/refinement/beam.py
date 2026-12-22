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
import threading

import numpy as np
from numba import prange
from numba.typed import List

from haplotype_reconstruction.core.kernels import kernel, sigs

from ...shared.alleles import complement_calls
from .. import orders as tie_rules
from ..pairs import emission_pair_index as pair
from . import checkpoints
from .component_workspace import check_alphabet_bound
from .objective import row_max, unordered_pairs
from .overloads import overloads_for
from .parameters import POLISH_BEAM_WIDTH as BEAM_WIDTH
from .parameters import PROGRAMME_RELATIVE_MARGIN
from .proposals import refinement_windows, window_templates
from .window import switch_cost

# Storage-only memory budgets (bytes) for WindowBeam and Potts flank messages.
# Crossing any threshold switches to an exact checkpointed or sample-tiled/streamed route;
# no scientific threshold, cap, tie rule or output decision changes.
# Above POTTS_MESSAGE_BYTES (both directions dense), Potts messages use a 3-level cube-root
# checkpoint hierarchy (O(B^(1/3) N Q) retained checkpoints, O(B N Q) total work).
POTTS_MESSAGE_BYTES = 256 << 20
# Per-direction baseline L3 scratch slab cap for checkpointed Potts reconstruction;
# L3 is always allowed at least r - 1 entries (one full L2 segment interior, O(B^(1/3) N Q) RAM)
# so ascending backward reads stay <= 3 B total block steps per direction.
POTTS_FLANK_CACHE_BYTES = 64 << 20
# Combined (f + g) pre-materialised boundary flank budget per WindowBeam.generate wave (128 MiB).
BEAM_WAVE_FLANK_BYTES = 128 << 20
# Target total scratch across concurrent beam solves inside one WindowBeam.generate call (2 GiB),
# and per-solve ceiling when fewer threads run or when beam_template is called directly (128 MiB).
BEAM_SCRATCH_BYTES = 2 << 30
BEAM_THREAD_BYTES = 128 << 20
# Above BEAM_LOGS_CACHE_BYTES, WindowBeam skips copying workspace.emissions into a full
# rank_table / rank_table_ragged array and streams directly from workspace.emissions.
BEAM_LOGS_CACHE_BYTES = 256 << 20
# Per-wave budget for pre-sliced active-unit log tables in WindowBeam.generate (128 MiB).
BEAM_UNIT_LOGS_BYTES = 128 << 20
# Per-wave budget for hoisted focal-independent _beam_state_tables (128 MiB); templates whose
# own state tables exceed this run on the direct sample-tiled path instead of bursting past it.
BEAM_TABLE_BYTES = 128 << 20

_F64_2 = sigs("f64[2]")[0][0]
_F64_3 = sigs("f64[3]")[0][0]
_I64_2 = sigs("i64[2]")[0][0]
_BEAM_TABLE = sigs("(f64[3]*2, i16[3]*2, f64[3]*2)")[0][0]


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


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _potts_bin_messages_impl(haps, logs, flat_logs, col_offsets, offsets, rho, ragged):
    """Shared dense/ragged normalised Potts flank messages at every block boundary."""
    first, second = unordered_pairs(len(haps))
    qn = len(first)
    blocks = len(offsets) - 1
    n = flat_logs.shape[0] if ragged else len(logs)
    f = np.zeros((blocks + 1, n, qn))
    g = np.zeros_like(f)
    for s in prange(n):
        row = np.zeros(qn)
        for b in range(blocks):
            for j in range(offsets[b], offsets[b + 1]):
                if ragged:
                    base = col_offsets[j]
                    if flat_logs[s, base] == 0.0:
                        continue
                    floor = row_max(row) - bin_cost(rho, s, j, qn)
                    for q in range(qn):
                        row[q] = max(row[q], floor) + flat_logs[s, base + 1 + pair(haps[first[q], j], haps[second[q], j])]
                else:
                    if logs[s, j, 0] == 0.0:
                        continue
                    floor = row_max(row) - bin_cost(rho, s, j, qn)
                    for q in range(qn):
                        row[q] = max(row[q], floor) + logs[s, j, 1 + pair(haps[first[q], j], haps[second[q], j])]
            top = row_max(row)
            if math.isfinite(top):
                row -= top
            f[b + 1, s] = row
        row = np.zeros(qn)
        for b in range(blocks - 1, -1, -1):
            for j in range(offsets[b + 1] - 1, offsets[b] - 1, -1):
                if ragged:
                    base = col_offsets[j]
                    if flat_logs[s, base] == 0.0:
                        continue
                    for q in range(qn):
                        row[q] += flat_logs[s, base + 1 + pair(haps[first[q], j], haps[second[q], j])]
                else:
                    if logs[s, j, 0] == 0.0:
                        continue
                    for q in range(qn):
                        row[q] += logs[s, j, 1 + pair(haps[first[q], j], haps[second[q], j])]
                floor = row_max(row) - bin_cost(rho, s, j, qn)
                for q in range(qn):
                    row[q] = max(row[q], floor)
            top = row_max(row)
            if math.isfinite(top):
                row -= top
            g[b, s] = row
    return f, g


@kernel(overloads=overloads_for(__name__, "potts_bin_messages_ragged"), cache=True, nogil=True)
def potts_bin_messages_ragged(haps, flat_logs, col_offsets, offsets, rho):
    """Normalised Potts flank messages directly over compact ragged bin emissions (zero 3D padding)."""
    return _potts_bin_messages_impl(haps, np.empty((0, 0, 0)), flat_logs, col_offsets, offsets, rho, True)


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


@kernel(overloads=overloads_for(__name__, "potts_bin_messages"), cache=True, nogil=True)
def potts_bin_messages(haps, logs, offsets, rho):
    """The surrogate's own normalised flank messages at every block boundary: forward
    switch-then-emission, backward emission-then-switch, per informative bin, Q-state map costs."""
    return _potts_bin_messages_impl(haps, logs, np.empty((0, 0)), np.empty(0, np.int64), offsets, rho, False)


@kernel(overloads=overloads_for(__name__, "_informative_flags"), cache=True, parallel=True, nogil=True)
def _informative_flags(emissions, bin_offsets):
    """Compact bool (S, total_bins) mask of bins with any non-zero pair emission (no float64 copy)."""
    samples = emissions[0].shape[0]
    total_bins = bin_offsets[-1]
    inf = np.zeros((samples, total_bins), np.bool_)
    for s in prange(samples):
        for b in range(len(emissions)):
            e = emissions[b]
            npairs = e.shape[1]
            nbins = e.shape[2]
            base_j = bin_offsets[b]
            for t in range(nbins):
                flag = False
                for z in range(npairs):
                    if e[s, z, t] != 0.0:
                        flag = True
                        break
                inf[s, base_j + t] = flag
    return inf


@kernel(overloads=overloads_for(__name__, "_slice_unit_logs_emissions"), cache=True, nogil=True)
def _slice_unit_logs_emissions(unit_emissions, unit_max_pairs, s0, s1):
    """Materialise one unit's (s1 - s0, bins, 1 + unit_max_pairs) table directly from block emissions."""
    width = 0
    for b in range(len(unit_emissions)):
        width += unit_emissions[b].shape[2]
    n = s1 - s0
    out = np.zeros((n, width, 1 + unit_max_pairs), np.float64)
    for si in range(n):
        s = s0 + si
        pos = 0
        for b in range(len(unit_emissions)):
            e = unit_emissions[b]
            npairs = e.shape[1]
            nbins = e.shape[2]
            for t in range(nbins):
                j = pos + t
                flag = False
                for z in range(npairs):
                    v = e[s, z, t]
                    out[si, j, 1 + z] = v
                    if v != 0.0:
                        flag = True
                out[si, j, 0] = 1.0 if flag else 0.0
            pos += nbins
    return out


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _potts_advance_impl(
    haps, logs, flat_logs, col_offsets, emissions, informative, offsets, rho,
    init_msg, start_b, end_b, bounds_out, out_buf, forward, mode,
):
    """Advance normalised Potts messages over [start_b, end_b) and record boundaries in bounds_out.

    ``mode`` selects the emission backing: 0 = dense 3D ``logs``, 1 = ragged ``flat_logs``,
    2 = ``workspace.emissions`` + ``informative`` mask (zero float64 duplication).
    """
    first, second = unordered_pairs(len(haps))
    qn = len(first)
    n = init_msg.shape[0]
    m = len(bounds_out)
    for s in prange(n):
        row = np.empty(qn)
        for q in range(qn):
            row[q] = init_msg[s, q]
        if forward:
            ci = 0
            if m > 0 and bounds_out[0] == start_b:
                for q in range(qn):
                    out_buf[0, s, q] = row[q]
                ci = 1
            for b in range(start_b, end_b):
                b_lo = offsets[b]
                b_hi = offsets[b + 1]
                for j in range(b_lo, b_hi):
                    if mode == 0:
                        if logs[s, j, 0] == 0.0:
                            continue
                        floor = row_max(row) - bin_cost(rho, s, j, qn)
                        for q in range(qn):
                            row[q] = max(row[q], floor) + logs[s, j, 1 + pair(haps[first[q], j], haps[second[q], j])]
                    elif mode == 1:
                        base = col_offsets[j]
                        if flat_logs[s, base] == 0.0:
                            continue
                        floor = row_max(row) - bin_cost(rho, s, j, qn)
                        for q in range(qn):
                            row[q] = max(row[q], floor) + flat_logs[
                                s, base + 1 + pair(haps[first[q], j], haps[second[q], j])
                            ]
                    else:
                        if not informative[s, j]:
                            continue
                        eb = emissions[b]
                        t = j - b_lo
                        floor = row_max(row) - bin_cost(rho, s, j, qn)
                        for q in range(qn):
                            row[q] = max(row[q], floor) + eb[s, pair(haps[first[q], j], haps[second[q], j]), t]
                top = row_max(row)
                if math.isfinite(top):
                    for q in range(qn):
                        row[q] -= top
                if ci < m and b + 1 == bounds_out[ci]:
                    for q in range(qn):
                        out_buf[ci, s, q] = row[q]
                    ci += 1
        else:
            ci = m - 1
            if ci >= 0 and bounds_out[ci] == end_b:
                for q in range(qn):
                    out_buf[ci, s, q] = row[q]
                ci -= 1
            for b in range(end_b - 1, start_b - 1, -1):
                b_lo = offsets[b]
                b_hi = offsets[b + 1]
                for j in range(b_hi - 1, b_lo - 1, -1):
                    if mode == 0:
                        if logs[s, j, 0] == 0.0:
                            continue
                        for q in range(qn):
                            row[q] += logs[s, j, 1 + pair(haps[first[q], j], haps[second[q], j])]
                    elif mode == 1:
                        base = col_offsets[j]
                        if flat_logs[s, base] == 0.0:
                            continue
                        for q in range(qn):
                            row[q] += flat_logs[s, base + 1 + pair(haps[first[q], j], haps[second[q], j])]
                    else:
                        if not informative[s, j]:
                            continue
                        eb = emissions[b]
                        t = j - b_lo
                        for q in range(qn):
                            row[q] += eb[s, pair(haps[first[q], j], haps[second[q], j]), t]
                    floor = row_max(row) - bin_cost(rho, s, j, qn)
                    for q in range(qn):
                        row[q] = max(row[q], floor)
                top = row_max(row)
                if math.isfinite(top):
                    for q in range(qn):
                        row[q] -= top
                if ci >= 0 and b == bounds_out[ci]:
                    for q in range(qn):
                        out_buf[ci, s, q] = row[q]
                    ci -= 1


@kernel(overloads=overloads_for(__name__, "_potts_advance_dense"), cache=True, nogil=True)
def _potts_advance_dense(haps, logs, offsets, rho, init_msg, start_b, end_b, bounds_out, out_buf, forward):
    """Advance normalised Potts messages over dense 3D bin logs into ``out_buf``."""
    _potts_advance_impl(
        haps, logs, np.empty((0, 0)), np.empty(0, np.int64), List.empty_list(_F64_3), np.empty((0, 0), np.bool_),
        offsets, rho, init_msg, start_b, end_b, bounds_out, out_buf, forward, 0,
    )


@kernel(overloads=overloads_for(__name__, "_potts_advance_ragged"), cache=True, nogil=True)
def _potts_advance_ragged(
    haps, flat_logs, col_offsets, offsets, rho, init_msg, start_b, end_b, bounds_out, out_buf, forward
):
    """Advance normalised Potts messages over compact ragged bin logs into ``out_buf``."""
    _potts_advance_impl(
        haps, np.empty((0, 0, 0)), flat_logs, col_offsets, List.empty_list(_F64_3), np.empty((0, 0), np.bool_),
        offsets, rho, init_msg, start_b, end_b, bounds_out, out_buf, forward, 1,
    )


@kernel(overloads=overloads_for(__name__, "_potts_advance_emissions"), cache=True, nogil=True)
def _potts_advance_emissions(
    haps, emissions, informative, offsets, rho, init_msg, start_b, end_b, bounds_out, out_buf, forward
):
    """Advance normalised Potts messages directly over ``workspace.emissions`` into ``out_buf``."""
    _potts_advance_impl(
        haps, np.empty((0, 0, 0)), np.empty((0, 0)), np.empty(0, np.int64), emissions, informative,
        offsets, rho, init_msg, start_b, end_b, bounds_out, out_buf, forward, 2,
    )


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


@kernel(overloads=(), inline="always", cache=True, nogil=True, error_model="numpy")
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


@kernel(overloads=(), inline="always", cache=True, nogil=True, error_model="numpy")
def _extend_inplace(buf, logs, rho, states, cols, candidate, first, second, focal):
    """In-place full-state recursion of one unit on buf (N, Q), zero heap allocations."""
    n, b, _ = logs.shape
    q = len(first)
    pidx = np.empty((b, q), np.int64)
    for j in range(b):
        cj = candidate[j]
        for z in range(q):
            aa = first[z]
            bb = second[z]
            ra = cj if aa == focal else cols[aa, j]
            rb = cj if bb == focal else cols[bb, j]
            pidx[j, z] = 1 + pair(ra, rb)
    for s in range(n):
        for j in range(b):
            if logs[s, j, 0] == 0.0:
                continue
            floor = row_max(buf[s]) - bin_cost(rho, s, j, states)
            for z in range(q):
                v = buf[s, z]
                if floor > v:
                    v = floor
                buf[s, z] = v + logs[s, j, pidx[j, z]]


@kernel(overloads=(), inline="always", cache=True, nogil=True, error_model="numpy")
def _extend_normalize_acc(src, dst, logs, rho, states, cols, candidate, first, second, focal, total):
    """Fused copy + extend + normalize per sample into dst (N, Q), accumulating row maxima onto ``total``."""
    n, b, _ = logs.shape
    q = len(first)
    pidx = np.empty((b, q), np.int64)
    for j in range(b):
        cj = candidate[j]
        for z in range(q):
            aa = first[z]
            bb = second[z]
            ra = cj if aa == focal else cols[aa, j]
            rb = cj if bb == focal else cols[bb, j]
            pidx[j, z] = 1 + pair(ra, rb)
    for s in range(n):
        for z in range(q):
            dst[s, z] = src[s, z]
        for j in range(b):
            if logs[s, j, 0] == 0.0:
                continue
            floor = row_max(dst[s]) - bin_cost(rho, s, j, states)
            for z in range(q):
                v = dst[s, z]
                if floor > v:
                    v = floor
                dst[s, z] = v + logs[s, j, pidx[j, z]]
        top = row_max(dst[s])
        if math.isfinite(top):
            for z in range(q):
                dst[s, z] -= top
        total += top
    return total


@kernel(overloads=(), inline="always", cache=True, nogil=True, error_model="numpy")
def _extend_normalize_into(src, dst, logs, rho, states, cols, candidate, first, second, focal):
    """Fused copy + extend + normalize per sample into dst (N, Q), zero heap allocations."""
    return _extend_normalize_acc(src, dst, logs, rho, states, cols, candidate, first, second, focal, 0.0)


@kernel(
    overloads="f64[3], f64[2], i64, i64[2], i64[2], i64, i64[1]*3, f64[3], f64[3], f64[2]*3",
    cache=True, nogil=True, error_model="numpy",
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


@kernel(overloads=(), cache=True, nogil=True, error_model="numpy")
def _rank_children_acc(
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
    """Accumulate per-sample child upper bounds onto ``totals[:n_parents, :rmax]`` in exact sample order.

    Iterates sample-outer, parent-inner so ``prefix[s]``, ``seg[s]``, ``endseg[s]``, ``tail[s]``,
    ``logs[s]``, and hoisted ``bin_cost`` / pair-index tables stay L1/L2-resident across all parents (F027).
    """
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
    bin_c = np.empty(b)
    bin_inf = np.empty(b, np.bool_)
    p_plus_t = np.empty(nb)
    pref_bg = np.empty((b, nb)) if indexed_prefix else np.empty((0, 0))
    cand_pidx = np.empty((rmax, b, k), np.int64)
    for r in range(rmax):
        for j in range(b):
            cr = candidates[r, j]
            for zi in range(k):
                other = active_other[zi]
                rb = cr if other == focal else cols[other, j]
                cand_pidx[r, j, zi] = 1 + pair(cr, rb)
    for s in range(n):
        for j in range(b):
            inf_j = logs[s, j, 0] != 0.0
            bin_inf[j] = inf_j
            bin_c[j] = bin_cost(rho, s, j, states) if inf_j else 0.0
        for zi in range(k):
            tail_active[zi] = tail[s, active[zi]]
        if indexed_prefix:
            for zi in range(nb):
                z = bg[zi]
                p_plus_t[zi] = prefix[s, b, z] + tail[s, z]
            for j in range(b):
                for zi in range(nb):
                    pref_bg[j, zi] = prefix[s, j + 1, bg[zi]]
        else:
            for zi in range(nb):
                p_plus_t[zi] = prefix[s, b, zi] + tail[s, bg[zi]]
        for p in range(n_parents):
            endbase = -np.inf
            bgstart = -np.inf
            for zi in range(nb):
                mz = messages[p, s, bg[zi]]
                if mz > bgstart:
                    bgstart = mz
                eb = mz + p_plus_t[zi]
                if eb > endbase:
                    endbase = eb
            if indexed_prefix:
                for j in range(b):
                    bb_j = -np.inf
                    for zi in range(nb):
                        v = messages[p, s, bg[zi]] + pref_bg[j, zi]
                        if v > bb_j:
                            bb_j = v
                    bgbase[j] = bb_j
            else:
                for j in range(b):
                    bb_j = -np.inf
                    for zi in range(nb):
                        v = messages[p, s, bg[zi]] + prefix[s, j + 1, zi]
                        if v > bb_j:
                            bb_j = v
                    bgbase[j] = bb_j
            for zi in range(k):
                parent_active[zi] = messages[p, s, active[zi]]
            for r in range(rmax):
                for zi in range(k):
                    focalvals[zi] = parent_active[zi]
                bgmax = bgstart
                for j in range(b):
                    if bin_inf[j]:
                        fmax = -np.inf
                        for zi in range(k):
                            if focalvals[zi] > fmax:
                                fmax = focalvals[zi]
                        fl = (bgmax if bgmax > fmax else fmax) - bin_c[j]
                        floors[j] = fl
                        for zi in range(k):
                            v = focalvals[zi]
                            if fl > v:
                                v = fl
                            focalvals[zi] = v + logs[s, j, cand_pidx[r, j, zi]]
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
    rmax = len(candidates)
    for p in range(n_parents):
        for r in range(rmax):
            totals[p, r] = 0.0
    _rank_children_acc(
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
    )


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
        if math.isfinite(top):
            for z in range(q):
                out[s, z] -= top
        total += top
    return out, total


@kernel(overloads=overloads_for(__name__, "dominates"), cache=True, nogil=True, error_model="numpy")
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
        if math.isfinite(top):
            for z in range(q):
                messages[0, s, z] = start_msg[s, z] - top
        else:
            for z in range(q):
                messages[0, s, z] = start_msg[s, z]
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
            messages[j] = material[v]
            next_totals[j] = mt[v]
            next_distinct[j] = md[v]
            for uu in range(step):
                next_paths[j, uu] = paths[p, uu]
            next_paths[j, step] = r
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


@kernel(overloads=(), cache=True, nogil=True)
def _load_unit_chunk(
    log_mode,
    logs,
    costs,
    dense_logs,
    flat_logs,
    col_offsets,
    emissions,
    rho,
    groups,
    bin_offsets,
    unit_max_pairs,
    u,
    s0,
    s1,
    log_raw,
    rho_raw,
):
    """Return C-contiguous (cs, b_u, 1 + mp_u) logs and (cs, b_u) resets for unit ``u`` on ``[s0, s1)``."""
    if log_mode == 0:
        return logs[u][s0:s1], costs[u][s0:s1]
    a_u = groups[u, 0]
    c_u = groups[u, 1]
    lo = bin_offsets[a_u]
    hi = bin_offsets[c_u]
    b_u = hi - lo
    mp = unit_max_pairs[u]
    cs_cur = s1 - s0
    out_log = log_raw[: cs_cur * b_u * (1 + mp)].reshape((cs_cur, b_u, 1 + mp))
    out_rho = rho_raw[: cs_cur * b_u].reshape((cs_cur, b_u))
    for si in range(cs_cur):
        s = s0 + si
        for t in range(b_u):
            out_rho[si, t] = rho[s, lo + t]
    if log_mode == 1:
        for si in range(cs_cur):
            s = s0 + si
            for t in range(b_u):
                j = lo + t
                for k in range(1 + mp):
                    out_log[si, t, k] = dense_logs[s, j, k]
    elif log_mode == 2:
        for si in range(cs_cur):
            s = s0 + si
            for t in range(b_u):
                j = lo + t
                base = col_offsets[j]
                ncols = col_offsets[j + 1] - base
                for k in range(ncols):
                    out_log[si, t, k] = flat_logs[s, base + k]
                for k in range(ncols, 1 + mp):
                    out_log[si, t, k] = 0.0
    else:
        has_bits = len(col_offsets) > 0
        total_bins = bin_offsets[len(bin_offsets) - 1]
        for si in range(cs_cur):
            s = s0 + si
            pos = 0
            for b in range(a_u, c_u):
                e = emissions[b]
                npairs = e.shape[1]
                nbins = e.shape[2]
                for t in range(nbins):
                    t_out = pos + t
                    if has_bits:
                        bit = s * total_bins + (lo + t_out)
                        flag = ((np.uint64(col_offsets[bit >> 6]) >> np.uint64(bit & 63)) & np.uint64(1)) != np.uint64(0)
                        for z in range(npairs):
                            out_log[si, t_out, 1 + z] = e[s, z, t]
                    else:
                        flag = False
                        for z in range(npairs):
                            v = e[s, z, t]
                            out_log[si, t_out, 1 + z] = v
                            if v != 0.0:
                                flag = True
                    out_log[si, t_out, 0] = 1.0 if flag else 0.0
                    for z in range(npairs, mp):
                        out_log[si, t_out, 1 + z] = 0.0
                pos += nbins
    return out_log, out_rho


@kernel(overloads=(), cache=True, nogil=True)
def _get_unit_chunk(
    log_mode,
    logs,
    costs,
    dense_logs,
    flat_logs,
    col_offsets,
    emissions,
    rho,
    groups,
    bin_offsets,
    unit_max_pairs,
    u,
    s0,
    s1,
    log_raw,
    rho_raw,
    loaded_u,
):
    """Fetch unit ``u`` on ``[s0, s1)``, reusing ``log_raw``/``rho_raw`` if already loaded for this chunk."""
    if log_mode == 0:
        return logs[u][s0:s1], costs[u][s0:s1], loaded_u
    if loaded_u == u:
        b_u = bin_offsets[groups[u, 1]] - bin_offsets[groups[u, 0]]
        mp = unit_max_pairs[u]
        cs_cur = s1 - s0
        return (
            log_raw[: cs_cur * b_u * (1 + mp)].reshape((cs_cur, b_u, 1 + mp)),
            rho_raw[: cs_cur * b_u].reshape((cs_cur, b_u)),
            loaded_u,
        )
    lu, ru = _load_unit_chunk(
        log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
        groups, bin_offsets, unit_max_pairs, u, s0, s1, log_raw, rho_raw,
    )
    return lu, ru, np.int64(u)


@kernel(overloads=(), cache=True, nogil=True)
def _replay_chunk_messages(
    step,
    n_parents,
    parent_needed,
    paths,
    init_c,
    stack_v,
    msg_v,
    a,
    cs_cur,
    q,
    states,
    focal,
    first,
    second,
    cols,
    candidates,
    log_mode,
    logs,
    costs,
    dense_logs,
    flat_logs,
    col_offsets,
    emissions,
    rho,
    groups,
    bin_offsets,
    unit_max_pairs,
    s0,
    s1,
    log_raw,
    rho_raw,
    loaded_u,
):
    """Fill ``msg_v[p]`` for every needed parent ``p`` on ``[s0, s1)`` using shared-prefix trie replay."""
    if step == 0:
        if n_parents > 0 and parent_needed[0]:
            for si in range(cs_cur):
                for z in range(q):
                    msg_v[0, si, z] = init_c[si, z]
        return loaded_u
    prev_p = -1
    for p in range(n_parents):
        if not parent_needed[p]:
            continue
        d0 = 0
        if prev_p >= 0:
            while d0 < step and paths[p, d0] == paths[prev_p, d0]:
                d0 += 1
        for d in range(d0, step):
            u_d = a + d
            lu, ru, loaded_u = _get_unit_chunk(
                log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                groups, bin_offsets, unit_max_pairs, u_d, s0, s1, log_raw, rho_raw, loaded_u,
            )
            src = init_c if d == 0 else stack_v[d - 1]
            _extend_normalize_into(
                src, stack_v[d], lu, ru, states, cols[u_d], candidates[u_d][paths[p, d]], first, second, focal
            )
        top_stack = stack_v[step - 1]
        for si in range(cs_cur):
            for z in range(q):
                msg_v[p, si, z] = top_stack[si, z]
        prev_p = p
    return loaded_u


@kernel(overloads=overloads_for(__name__, "_beam_template_tiled"), cache=True, nogil=True)
def _beam_template_tiled(
    logs,
    costs,
    dense_logs,
    flat_logs,
    col_offsets,
    emissions,
    rho,
    bin_offsets,
    unit_max_pairs,
    log_mode,
    states,
    cols,
    candidates,
    first,
    second,
    focal,
    groups,
    start_in,
    end_in,
    a,
    c,
    width,
    current,
    quantum,
    shared_tables,
    use_shared,
    sample_budget,
):
    """Sample-tiled (founder, window) beam solve keeping scratch bounded to ``sample_budget`` bytes.

    Uses flat reusable buffers reshaped per chunk so every call to ``_box_unit_core``,
    ``_rank_children_core``, and ``_extend_normalize_into`` receives C-contiguous arrays
    (zero extra Numba overloads) while reproducing the exact dense beam search.
    """
    n, q = start_in.shape
    w = c - a
    if w == 0:
        return (
            np.full(0, -1, np.int64),
            -np.inf,
            np.array([1, 0, 0, 0, 0], np.int64),
            np.array([0.0, -np.inf, 0.0, 0.0, -np.inf]),
        )
    active, active_other, bg = _focal_partition(first, second, focal)
    nb = len(bg)
    cap = width if width > 1 else 1
    max_cohort = 2 * cap
    max_b = np.int64(1)
    max_mp = np.int64(0)
    for u in range(a, c):
        b_u = logs[u].shape[1] if log_mode == 0 else (bin_offsets[groups[u, 1]] - bin_offsets[groups[u, 0]])
        if b_u > max_b:
            max_b = b_u
        if log_mode != 0 and unit_max_pairs[u] > max_mp:
            max_mp = unit_max_pairs[u]
    u_stride = np.int64(1)
    while u_stride * u_stride < w:
        u_stride += 1
    n_ckpts = (w + u_stride - 1) // u_stride + 1
    upper_cache_bytes = np.int64(8) * (n_ckpts + u_stride + 1) * n * q
    cache_upper = w > 2 and n > 0 and upper_cache_bytes <= sample_budget // 3
    used_budget = upper_cache_bytes if cache_upper else np.int64(0)
    # Single in-place fwd_cur buffer (updated chunk-by-chunk via mat_v) halves forward-cache RAM
    # and caches as many samples as fit within 75% of remaining budget (eliminating O(W^2) replay; F023).
    one_sample_fwd = np.int64(8) * cap * q
    fwd_allow = ((sample_budget - used_budget) * 3) // 4
    if n > 0 and one_sample_fwd > 0 and fwd_allow >= one_sample_fwd:
        n_fwd_cached = fwd_allow // one_sample_fwd
        if n_fwd_cached > n:
            n_fwd_cached = np.int64(n)
    else:
        n_fwd_cached = np.int64(0)
    all_fwd_cached = n_fwd_cached >= n
    if n_fwd_cached > 0:
        used_budget += n_fwd_cached * one_sample_fwd
    rem_budget = sample_budget - used_budget
    if rem_budget < 1:
        rem_budget = np.int64(1)
    per_sample = np.int64(8) * (
        q * (3 * cap + (0 if all_fwd_cached else w) + 7)
        + (0 if use_shared else (max_b + 1) * nb)
        + max_b * max_b
        + max_b
        + (max_b * (2 + max_mp) if log_mode != 0 else 0)
    )
    if per_sample < 1:
        per_sample = np.int64(1)
    if n > 0:
        cs = rem_budget // per_sample
        if cs < 1:
            cs = np.int64(1)
        elif cs > n:
            cs = np.int64(n)
    else:
        cs = np.int64(1)

    start_raw = np.empty(cs * q)
    end_raw = np.empty(cs * q)
    base_raw = np.empty(cs * q)
    upper_a_raw = np.empty(cs * q)
    upper_b_raw = np.empty(cs * q)
    prefix_raw = np.empty(1 if use_shared else cs * (max_b + 1) * (nb if nb > 1 else 1))
    seg_raw = np.empty(cs * max_b * max_b)
    endseg_raw = np.empty(cs * max_b)
    log_raw = np.empty(1 if log_mode == 0 else cs * max_b * (1 + max_mp))
    rho_raw = np.empty(1 if log_mode == 0 else cs * max_b)
    empty_endseg = np.empty((0, 0))
    active_s = np.zeros(n, np.bool_)
    upper_ckpts = np.empty((n_ckpts, n, q)) if cache_upper else np.empty((0, 0, 0))
    upper_seg = np.empty((u_stride + 1, n, q)) if cache_upper else np.empty((0, 0, 0))

    # Pass 0: box-skip check and incumbent score in O(cs * Q) RAM without allocating beam buffers.
    incumbent = 0.0
    bound = 0.0
    for s0 in range(0, n, cs):
        s1 = s0 + cs if s0 + cs < n else n
        cs_cur = s1 - s0
        loaded_u = np.int64(-1)
        start_c = start_raw[: cs_cur * q].reshape((cs_cur, q))
        end_c = end_raw[: cs_cur * q].reshape((cs_cur, q))
        base_c = base_raw[: cs_cur * q].reshape((cs_cur, q))
        upper_cur = upper_a_raw[: cs_cur * q].reshape((cs_cur, q))
        upper_nxt = upper_b_raw[: cs_cur * q].reshape((cs_cur, q))
        for si in range(cs_cur):
            s = s0 + si
            has = False
            if log_mode == 0:
                for u in range(a, c):
                    lu0 = logs[u]
                    for j in range(lu0.shape[1]):
                        if lu0[s, j, 0] != 0.0:
                            has = True
                            break
                    if has:
                        break
            elif log_mode == 1:
                for j in range(bin_offsets[groups[a, 0]], bin_offsets[groups[c - 1, 1]]):
                    if dense_logs[s, j, 0] != 0.0:
                        has = True
                        break
            elif log_mode == 2:
                for j in range(bin_offsets[groups[a, 0]], bin_offsets[groups[c - 1, 1]]):
                    if flat_logs[s, col_offsets[j]] != 0.0:
                        has = True
                        break
            else:
                if len(col_offsets) > 0:
                    total_bins = bin_offsets[len(bin_offsets) - 1]
                    for j in range(bin_offsets[groups[a, 0]], bin_offsets[groups[c - 1, 1]]):
                        bit = s * total_bins + j
                        if ((np.uint64(col_offsets[bit >> 6]) >> np.uint64(bit & 63)) & np.uint64(1)) != np.uint64(0):
                            has = True
                            break
                else:
                    for b in range(groups[a, 0], groups[c - 1, 1]):
                        eb = emissions[b]
                        for t in range(eb.shape[2]):
                            for z in range(eb.shape[1]):
                                if eb[s, z, t] != 0.0:
                                    has = True
                                    break
                            if has:
                                break
                        if has:
                            break
            active_s[s] = has
            if has:
                for z in range(q):
                    sv = start_in[s, z]
                    ev = end_in[s, z]
                    start_c[si, z] = sv
                    base_c[si, z] = sv
                    end_c[si, z] = ev
                    upper_cur[si, z] = ev
            else:
                for z in range(q):
                    start_c[si, z] = 0.0
                    base_c[si, z] = 0.0
                    end_c[si, z] = 0.0
                    upper_cur[si, z] = 0.0
        if cache_upper:
            upper_ckpts[n_ckpts - 1, s0:s1] = upper_cur
        for u in range(c - 1, a - 1, -1):
            lu, ru, loaded_u = _get_unit_chunk(
                log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                groups, bin_offsets, unit_max_pairs, u, s0, s1, log_raw, rho_raw, loaded_u,
            )
            b_u = lu.shape[1]
            seg_v = seg_raw[: cs_cur * b_u * b_u].reshape((cs_cur, b_u, b_u))
            if use_shared:
                u_pref, sb, sbx, sby, smx, smy = shared_tables[u - a]
                _extract_focal_seg(sb[s0:s1], sbx[s0:s1], sby[s0:s1], smx[s0:s1], smy[s0:s1], focal, seg_v)
                _box_unit_core(
                    lu, ru, states, cols[u], candidates[u], focal, active, active_other, bg,
                    u_pref[s0:s1], seg_v, upper_cur, upper_nxt, empty_endseg,
                )
            else:
                pref_v = prefix_raw[: cs_cur * (b_u + 1) * nb].reshape((cs_cur, b_u + 1, nb))
                _fill_unit_prefix_seg(lu, cols[u], first, second, bg, pref_v, seg_v)
                _box_unit_core(
                    lu, ru, states, cols[u], candidates[u], focal, active, active_other, bg,
                    pref_v, seg_v, upper_cur, upper_nxt, empty_endseg,
                )
            upper_cur, upper_nxt = upper_nxt, upper_cur
            if cache_upper:
                rel = u - a
                if rel % u_stride == 0:
                    upper_ckpts[rel // u_stride, s0:s1] = upper_cur
        for u in range(a, c):
            lu, ru, loaded_u = _get_unit_chunk(
                log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                groups, bin_offsets, unit_max_pairs, u, s0, s1, log_raw, rho_raw, loaded_u,
            )
            _extend_inplace(base_c, lu, ru, states, cols[u], candidates[u][current[u, focal]], first, second, focal)
        for si in range(cs_cur):
            incumbent += _sum_max_row(base_c[si], end_c[si])
            bound += _sum_max_row(start_c[si], upper_cur[si])

    if not bound > incumbent + quantum - PROGRAMME_RELATIVE_MARGIN * max(1.0, abs(incumbent)):
        return (
            np.full(w, -1, np.int64),
            -np.inf,
            np.array([1, 0, 0, 0, 0], np.int64),
            np.array([incumbent, -np.inf, 0.0, incumbent, -np.inf]),
        )

    msg_raw = np.empty(cap * cs * q)
    mat_raw = np.empty(max_cohort * cs * q)
    stack_raw = np.empty(1 if all_fwd_cached else w * cs * q)
    ext_raw = np.empty(cs * q)
    fwd_cur = np.empty((cap, n_fwd_cached, q)) if n_fwd_cached > 0 else np.empty((0, 0, 0))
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
    parent_needed = np.empty(cap, np.bool_)
    child_needed = np.empty(max_cohort, np.bool_)
    dom_diff = np.empty((max_cohort, max_cohort))
    dom_alive = np.empty((max_cohort, max_cohort), np.bool_)
    tail_plus_b = np.empty(nb if nb > 1 else 1)

    initial = 0.0
    for s in range(n):
        if active_s[s] and q > 0:
            top = row_max(start_in[s])
            initial += top
            if s < n_fwd_cached:
                if math.isfinite(top):
                    for z in range(q):
                        fwd_cur[0, s, z] = start_in[s, z] - top
                else:
                    for z in range(q):
                        fwd_cur[0, s, z] = start_in[s, z]
        elif s < n_fwd_cached:
            for z in range(q):
                fwd_cur[0, s, z] = 0.0
    totals[0] = initial
    distinct[0] = False
    n_parents = np.int64(1)
    max_dropped = -np.inf
    children = 0
    cuts = 0
    tie_cuts = 0
    dominated = 0
    peak = 1
    seg_lo = np.int64(-1)
    seg_hi = np.int64(-1)

    for u in range(a, c):
        if n_parents == 0:
            break
        step = u - a
        rmax = len(candidates[u])
        bounds = np.zeros((n_parents, rmax))
        if cache_upper:
            need_idx = step + 1
            if seg_lo < 0 or need_idx > seg_hi:
                seg_lo = ((need_idx - 1) // u_stride) * u_stride
                seg_hi = seg_lo + u_stride
                if seg_hi > w:
                    seg_hi = w
                ckpt_id = n_ckpts - 1 if seg_hi == w else seg_hi // u_stride
                upper_seg[seg_hi - seg_lo] = upper_ckpts[ckpt_id]
                if seg_hi - seg_lo > 1:
                    for s0 in range(0, n, cs):
                        s1 = s0 + cs if s0 + cs < n else n
                        cs_cur = s1 - s0
                        loaded_u = np.int64(-1)
                        upper_cur = upper_a_raw[: cs_cur * q].reshape((cs_cur, q))
                        upper_nxt = upper_b_raw[: cs_cur * q].reshape((cs_cur, q))
                        upper_cur[:] = upper_ckpts[ckpt_id, s0:s1]
                        for uu in range(a + seg_hi - 1, a + seg_lo, -1):
                            lu, ru, loaded_u = _get_unit_chunk(
                                log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                                groups, bin_offsets, unit_max_pairs, uu, s0, s1, log_raw, rho_raw, loaded_u,
                            )
                            b_uu = lu.shape[1]
                            seg_v = seg_raw[: cs_cur * b_uu * b_uu].reshape((cs_cur, b_uu, b_uu))
                            if use_shared:
                                u_pref, sb, sbx, sby, smx, smy = shared_tables[uu - a]
                                _extract_focal_seg(
                                    sb[s0:s1], sbx[s0:s1], sby[s0:s1], smx[s0:s1], smy[s0:s1], focal, seg_v
                                )
                                _box_unit_core(
                                    lu, ru, states, cols[uu], candidates[uu], focal, active, active_other, bg,
                                    u_pref[s0:s1], seg_v, upper_cur, upper_nxt, empty_endseg,
                                )
                            else:
                                pref_v = prefix_raw[: cs_cur * (b_uu + 1) * nb].reshape((cs_cur, b_uu + 1, nb))
                                _fill_unit_prefix_seg(lu, cols[uu], first, second, bg, pref_v, seg_v)
                                _box_unit_core(
                                    lu, ru, states, cols[uu], candidates[uu], focal, active, active_other, bg,
                                    pref_v, seg_v, upper_cur, upper_nxt, empty_endseg,
                                )
                            upper_cur, upper_nxt = upper_nxt, upper_cur
                            upper_seg[uu - a - seg_lo, s0:s1] = upper_cur
        for p in range(n_parents):
            parent_needed[p] = True
        s0 = np.int64(0)
        while s0 < n:
            s1 = s0 + cs
            if s0 < n_fwd_cached and s1 > n_fwd_cached:
                s1 = n_fwd_cached
            if s1 > n:
                s1 = n
            cs_cur = s1 - s0
            chunk_cached = s1 <= n_fwd_cached
            loaded_u = np.int64(-1)
            msg_v = msg_raw[: n_parents * cs_cur * q].reshape((n_parents, cs_cur, q))
            if chunk_cached:
                for p in range(n_parents):
                    msg_v[p] = fwd_cur[p, s0:s1]
            else:
                init_c = base_raw[: cs_cur * q].reshape((cs_cur, q))
                for si in range(cs_cur):
                    s = s0 + si
                    if active_s[s]:
                        top = row_max(start_in[s]) if q > 0 else 0.0
                        if math.isfinite(top):
                            for z in range(q):
                                init_c[si, z] = start_in[s, z] - top
                        else:
                            for z in range(q):
                                init_c[si, z] = start_in[s, z]
                    else:
                        for z in range(q):
                            init_c[si, z] = 0.0
                stack_v = stack_raw[: w * cs_cur * q].reshape((w, cs_cur, q))
                loaded_u = _replay_chunk_messages(
                    step, n_parents, parent_needed, paths, init_c, stack_v, msg_v,
                    a, cs_cur, q, states, focal, first, second, cols, candidates,
                    log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                    groups, bin_offsets, unit_max_pairs, s0, s1, log_raw, rho_raw, loaded_u,
                )
            if cache_upper:
                upper_cur = upper_seg[step + 1 - seg_lo, s0:s1]
            else:
                upper_cur = upper_a_raw[: cs_cur * q].reshape((cs_cur, q))
                upper_nxt = upper_b_raw[: cs_cur * q].reshape((cs_cur, q))
                for si in range(cs_cur):
                    s = s0 + si
                    if active_s[s]:
                        for z in range(q):
                            upper_cur[si, z] = end_in[s, z]
                    else:
                        for z in range(q):
                            upper_cur[si, z] = 0.0
                for uu in range(c - 1, u, -1):
                    lu, ru, loaded_u = _get_unit_chunk(
                        log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                        groups, bin_offsets, unit_max_pairs, uu, s0, s1, log_raw, rho_raw, loaded_u,
                    )
                    b_uu = lu.shape[1]
                    seg_v = seg_raw[: cs_cur * b_uu * b_uu].reshape((cs_cur, b_uu, b_uu))
                    if use_shared:
                        u_pref, sb, sbx, sby, smx, smy = shared_tables[uu - a]
                        _extract_focal_seg(sb[s0:s1], sbx[s0:s1], sby[s0:s1], smx[s0:s1], smy[s0:s1], focal, seg_v)
                        _box_unit_core(
                            lu, ru, states, cols[uu], candidates[uu], focal, active, active_other, bg,
                            u_pref[s0:s1], seg_v, upper_cur, upper_nxt, empty_endseg,
                        )
                    else:
                        pref_v = prefix_raw[: cs_cur * (b_uu + 1) * nb].reshape((cs_cur, b_uu + 1, nb))
                        _fill_unit_prefix_seg(lu, cols[uu], first, second, bg, pref_v, seg_v)
                        _box_unit_core(
                            lu, ru, states, cols[uu], candidates[uu], focal, active, active_other, bg,
                            pref_v, seg_v, upper_cur, upper_nxt, empty_endseg,
                        )
                    upper_cur, upper_nxt = upper_nxt, upper_cur
            lu, ru, loaded_u = _get_unit_chunk(
                log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                groups, bin_offsets, unit_max_pairs, u, s0, s1, log_raw, rho_raw, loaded_u,
            )
            b_u = lu.shape[1]
            seg_v = seg_raw[: cs_cur * b_u * b_u].reshape((cs_cur, b_u, b_u))
            endseg_v = endseg_raw[: cs_cur * b_u].reshape((cs_cur, b_u))
            if use_shared:
                all_pref, sb, sbx, sby, smx, smy = shared_tables[u - a]
                _extract_focal_seg(sb[s0:s1], sbx[s0:s1], sby[s0:s1], smx[s0:s1], smy[s0:s1], focal, seg_v)
                for si in range(cs_cur):
                    s = s0 + si
                    for zi in range(nb):
                        z = bg[zi]
                        tail_plus_b[zi] = upper_cur[si, z] + all_pref[s, b_u, z]
                    for j in range(b_u):
                        best_ue = -np.inf
                        for zi in range(nb):
                            v_ue = tail_plus_b[zi] - all_pref[s, j, bg[zi]]
                            if v_ue > best_ue:
                                best_ue = v_ue
                        endseg_v[si, j] = best_ue
                _rank_children_acc(
                    msg_v, np.int64(n_parents), lu, ru, states, cols[u], candidates[u], focal,
                    active, active_other, bg, all_pref[s0:s1], seg_v, endseg_v, upper_cur, bounds,
                )
            else:
                pref_v = prefix_raw[: cs_cur * (b_u + 1) * nb].reshape((cs_cur, b_u + 1, nb))
                _fill_unit_prefix_seg(lu, cols[u], first, second, bg, pref_v, seg_v)
                for si in range(cs_cur):
                    for zi in range(nb):
                        tail_plus_b[zi] = upper_cur[si, bg[zi]] + pref_v[si, b_u, zi]
                    for j in range(b_u):
                        best_ue = -np.inf
                        for zi in range(nb):
                            v_ue = tail_plus_b[zi] - pref_v[si, j, zi]
                            if v_ue > best_ue:
                                best_ue = v_ue
                        endseg_v[si, j] = best_ue
                _rank_children_acc(
                    msg_v, np.int64(n_parents), lu, ru, states, cols[u], candidates[u], focal,
                    active, active_other, bg, pref_v, seg_v, endseg_v, upper_cur, bounds,
                )
            s0 = s1

        flat = bounds.ravel()
        n_flat = len(flat)
        children += n_flat
        for v in range(n_flat):
            flat[v] += totals[v // rmax]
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
        for p in range(n_parents):
            parent_needed[p] = False
        for j in range(cohort):
            v = order[j]
            p = v // rmax
            r = v % rmax
            mt[j] = 0.0
            md[j] = distinct[p] or r != current[u, focal]
            keep[j] = True
            parent_needed[p] = True

        # Pass 1: accumulate exact normalised child additions in flat 0..n-1 sample order,
        # then add totals[p] once (matching _beam_forward_loop bit-for-bit before tolerance-0 dominance).
        single_chunk = cs >= n and (all_fwd_cached or n_fwd_cached == 0)
        if cohort > 0:
            s0 = np.int64(0)
            while s0 < n:
                s1 = s0 + cs
                if s0 < n_fwd_cached and s1 > n_fwd_cached:
                    s1 = n_fwd_cached
                if s1 > n:
                    s1 = n
                cs_cur = s1 - s0
                chunk_cached = s1 <= n_fwd_cached
                loaded_u = np.int64(-1)
                if not chunk_cached and not single_chunk:
                    init_c = base_raw[: cs_cur * q].reshape((cs_cur, q))
                    for si in range(cs_cur):
                        s = s0 + si
                        if active_s[s]:
                            top = row_max(start_in[s]) if q > 0 else 0.0
                            if math.isfinite(top):
                                for z in range(q):
                                    init_c[si, z] = start_in[s, z] - top
                            else:
                                for z in range(q):
                                    init_c[si, z] = start_in[s, z]
                        else:
                            for z in range(q):
                                init_c[si, z] = 0.0
                    msg_v = msg_raw[: n_parents * cs_cur * q].reshape((n_parents, cs_cur, q))
                    stack_v = stack_raw[: w * cs_cur * q].reshape((w, cs_cur, q))
                    loaded_u = _replay_chunk_messages(
                        step, n_parents, parent_needed, paths, init_c, stack_v, msg_v,
                        a, cs_cur, q, states, focal, first, second, cols, candidates,
                        log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                        groups, bin_offsets, unit_max_pairs, s0, s1, log_raw, rho_raw, loaded_u,
                    )
                else:
                    msg_v = msg_raw[: n_parents * cs_cur * q].reshape((n_parents, cs_cur, q))
                lu, ru, loaded_u = _get_unit_chunk(
                    log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                    groups, bin_offsets, unit_max_pairs, u, s0, s1, log_raw, rho_raw, loaded_u,
                )
                if single_chunk:
                    mat_v = mat_raw[: cohort * cs_cur * q].reshape((cohort, cs_cur, q))
                    for j in range(cohort):
                        v = order[j]
                        p = v // rmax
                        r = v % rmax
                        src_p = fwd_cur[p, s0:s1] if chunk_cached else msg_v[p]
                        mt[j] = _extend_normalize_acc(
                            src_p, mat_v[j], lu, ru, states, cols[u], candidates[u][r], first, second, focal, mt[j]
                        )
                else:
                    ext_v = ext_raw[: cs_cur * q].reshape((cs_cur, q))
                    for j in range(cohort):
                        v = order[j]
                        p = v // rmax
                        r = v % rmax
                        src_p = fwd_cur[p, s0:s1] if chunk_cached else msg_v[p]
                        mt[j] = _extend_normalize_acc(
                            src_p, ext_v, lu, ru, states, cols[u], candidates[u][r], first, second, focal, mt[j]
                        )
                s0 = s1
            for j in range(cohort):
                mt[j] = totals[order[j] // rmax] + mt[j]

        # Pass 2: exact pairwise dominance across sample chunks in 0..n-1 order with early exit.
        # Compute dom_alive for all j != v (including distinct vs incumbent) so mutual checks match exactly.
        if cohort > 1:
            any_alive = False
            for j in range(cohort):
                for v in range(cohort):
                    if v == j:
                        dom_alive[j, v] = False
                        continue
                    diff0 = mt[j] - mt[v]
                    if diff0 <= 0.0:
                        dom_diff[j, v] = diff0
                        dom_alive[j, v] = True
                        any_alive = True
                    else:
                        dom_alive[j, v] = False
            s0 = np.int64(0)
            while s0 < n and any_alive:
                s1 = s0 + cs
                if s0 < n_fwd_cached and s1 > n_fwd_cached:
                    s1 = n_fwd_cached
                if s1 > n:
                    s1 = n
                cs_cur = s1 - s0
                chunk_cached = s1 <= n_fwd_cached
                mat_v = mat_raw[: cohort * cs_cur * q].reshape((cohort, cs_cur, q))
                if not single_chunk:
                    for j in range(cohort):
                        child_needed[j] = False
                    for p in range(n_parents):
                        parent_needed[p] = False
                    for j in range(cohort):
                        for v in range(cohort):
                            if dom_alive[j, v]:
                                child_needed[j] = True
                                child_needed[v] = True
                    for j in range(cohort):
                        if child_needed[j]:
                            parent_needed[order[j] // rmax] = True
                    loaded_u = np.int64(-1)
                    if not chunk_cached:
                        init_c = base_raw[: cs_cur * q].reshape((cs_cur, q))
                        for si in range(cs_cur):
                            s = s0 + si
                            if active_s[s]:
                                top = row_max(start_in[s]) if q > 0 else 0.0
                                if math.isfinite(top):
                                    for z in range(q):
                                        init_c[si, z] = start_in[s, z] - top
                                else:
                                    for z in range(q):
                                        init_c[si, z] = start_in[s, z]
                            else:
                                for z in range(q):
                                    init_c[si, z] = 0.0
                        msg_v = msg_raw[: n_parents * cs_cur * q].reshape((n_parents, cs_cur, q))
                        stack_v = stack_raw[: w * cs_cur * q].reshape((w, cs_cur, q))
                        loaded_u = _replay_chunk_messages(
                            step, n_parents, parent_needed, paths, init_c, stack_v, msg_v,
                            a, cs_cur, q, states, focal, first, second, cols, candidates,
                            log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                            groups, bin_offsets, unit_max_pairs, s0, s1, log_raw, rho_raw, loaded_u,
                        )
                    else:
                        msg_v = msg_raw[: n_parents * cs_cur * q].reshape((n_parents, cs_cur, q))
                    lu, ru, loaded_u = _get_unit_chunk(
                        log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                        groups, bin_offsets, unit_max_pairs, u, s0, s1, log_raw, rho_raw, loaded_u,
                    )
                    for j in range(cohort):
                        if child_needed[j]:
                            v = order[j]
                            p = v // rmax
                            r = v % rmax
                            src_p = fwd_cur[p, s0:s1] if chunk_cached else msg_v[p]
                            _extend_normalize_into(
                                src_p, mat_v[j], lu, ru, states, cols[u], candidates[u][r], first, second, focal
                            )
                any_alive = False
                for j in range(cohort):
                    for v in range(cohort):
                        if not dom_alive[j, v]:
                            continue
                        diff = dom_diff[j, v]
                        alive = True
                        for si in range(cs_cur):
                            if q > 0:
                                best_d = mat_v[j, si, 0] - mat_v[v, si, 0]
                                for z in range(1, q):
                                    val_d = mat_v[j, si, z] - mat_v[v, si, z]
                                    if val_d > best_d or val_d != val_d:
                                        best_d = val_d
                                diff += best_d
                            if not (diff <= 0.0):
                                alive = False
                                break
                        dom_diff[j, v] = diff
                        dom_alive[j, v] = alive
                        if alive:
                            any_alive = True
                s0 = s1
            for j in range(cohort):
                if not keep[j]:
                    continue
                for v in range(cohort):
                    if v == j or not keep[v] or (md[j] and not md[v]):
                        continue
                    if dom_alive[j, v]:
                        if dom_alive[v, j] and order[v] > order[j]:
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
        if n_fwd_cached > 0 and used > 0:
            if single_chunk and all_fwd_cached and cohort > 0:
                mat_v = mat_raw[: cohort * n * q].reshape((cohort, n, q))
                for j in range(used):
                    fwd_cur[j] = mat_v[sel[j]]
            else:
                for s0 in range(0, n_fwd_cached, cs):
                    s1 = s0 + cs if s0 + cs < n_fwd_cached else n_fwd_cached
                    cs_cur = s1 - s0
                    loaded_u = np.int64(-1)
                    lu, ru, loaded_u = _get_unit_chunk(
                        log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                        groups, bin_offsets, unit_max_pairs, u, s0, s1, log_raw, rho_raw, loaded_u,
                    )
                    mat_v = mat_raw[: used * cs_cur * q].reshape((used, cs_cur, q))
                    for j in range(used):
                        v = sel[j]
                        p = order[v] // rmax
                        r = order[v] % rmax
                        _extend_normalize_into(
                            fwd_cur[p, s0:s1], mat_v[j], lu, ru, states, cols[u], candidates[u][r],
                            first, second, focal,
                        )
                    for j in range(used):
                        fwd_cur[j, s0:s1] = mat_v[j]
        for j in range(used):
            v = sel[j]
            p = order[v] // rmax
            r = order[v] % rmax
            next_totals[j] = mt[v]
            next_distinct[j] = md[v]
            for uu in range(step):
                next_paths[j, uu] = paths[p, uu]
            next_paths[j, step] = r
        totals, next_totals = next_totals, totals
        distinct, next_distinct = next_distinct, distinct
        paths, next_paths = next_paths, paths
        n_parents = used
        if used > peak:
            peak = used

    vals = np.empty(n_parents, np.float64)
    if n_parents > 0:
        for p in range(n_parents):
            vals[p] = totals[p]
            parent_needed[p] = True
        if n_fwd_cached > 0:
            for p in range(n_parents):
                for s in range(n_fwd_cached):
                    if active_s[s]:
                        vals[p] += _sum_max_row(fwd_cur[p, s], end_in[s])
        if n_fwd_cached < n:
            for s0 in range(n_fwd_cached, n, cs):
                s1 = s0 + cs if s0 + cs < n else n
                cs_cur = s1 - s0
                loaded_u = np.int64(-1)
                init_c = base_raw[: cs_cur * q].reshape((cs_cur, q))
                end_c = end_raw[: cs_cur * q].reshape((cs_cur, q))
                for si in range(cs_cur):
                    s = s0 + si
                    if active_s[s]:
                        top = row_max(start_in[s]) if q > 0 else 0.0
                        if math.isfinite(top):
                            for z in range(q):
                                init_c[si, z] = start_in[s, z] - top
                        else:
                            for z in range(q):
                                init_c[si, z] = start_in[s, z]
                        for z in range(q):
                            end_c[si, z] = end_in[s, z]
                    else:
                        for z in range(q):
                            init_c[si, z] = 0.0
                            end_c[si, z] = 0.0
                msg_v = msg_raw[: n_parents * cs_cur * q].reshape((n_parents, cs_cur, q))
                stack_v = stack_raw[: w * cs_cur * q].reshape((w, cs_cur, q))
                loaded_u = _replay_chunk_messages(
                    w, n_parents, parent_needed, paths, init_c, stack_v, msg_v,
                    a, cs_cur, q, states, focal, first, second, cols, candidates,
                    log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                    groups, bin_offsets, unit_max_pairs, s0, s1, log_raw, rho_raw, loaded_u,
                )
                for p in range(n_parents):
                    for si in range(cs_cur):
                        vals[p] += _sum_max_row(msg_v[p, si], end_c[si])

    best_all = incumbent
    global_best = -np.inf
    has_distinct = False
    for p in range(n_parents):
        value = vals[p]
        if value > best_all:
            best_all = value
        if distinct[p]:
            if (not has_distinct) or value > global_best:
                global_best = value
                has_distinct = True
    best = -np.inf
    chosen = np.full(w, -1, np.int64)
    if has_distinct:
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


@kernel(overloads=(), cache=True, nogil=True)
def _beam_template_impl(
    logs,
    costs,
    dense_logs,
    flat_logs,
    col_offsets,
    emissions,
    rho,
    bin_offsets,
    unit_max_pairs,
    log_mode,
    states,
    cols,
    candidates,
    first,
    second,
    focal,
    groups,
    start_in,
    end_in,
    a,
    c,
    width,
    current,
    quantum,
    shared_tables,
    use_shared,
    sample_budget,
):
    """Shared direct / hoisted-table ``(founder, window)`` beam solve with exact sample-tiled fallback."""
    n, q = start_in.shape
    w = c - a
    if w == 0:
        return (
            np.full(0, -1, np.int64),
            -np.inf,
            np.array([1, 0, 0, 0, 0], np.int64),
            np.array([0.0, -np.inf, 0.0, 0.0, -np.inf]),
        )
    cap = width if width > 1 else 1
    nb_est = q - len(current[0]) if len(current) > 0 else q
    if nb_est < 0:
        nb_est = np.int64(0)
    dense_extra = np.int64(0)
    win_logs_extra = np.int64(0)
    max_b = np.int64(1)
    for u in range(a, c):
        b_u = logs[u].shape[1] if log_mode == 0 else (bin_offsets[groups[u, 1]] - bin_offsets[groups[u, 0]])
        if log_mode != 0:
            win_logs_extra += b_u * (2 + unit_max_pairs[u])
        if not use_shared:
            dense_extra += (b_u + 1) * nb_est + b_u * b_u
        elif b_u > max_b:
            max_b = b_u
    if use_shared:
        dense_extra = max_b * max_b
    dense_bytes = np.int64(8) * n * (q * (3 * cap + w + 4) + dense_extra + win_logs_extra)
    if dense_bytes > sample_budget:
        return _beam_template_tiled(
            logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho, bin_offsets, unit_max_pairs,
            log_mode, states, cols, candidates, first, second, focal, groups, start_in, end_in,
            a, c, width, current, quantum, shared_tables, bool(use_shared), sample_budget,
        )
    if log_mode != 0:
        # Materialise only the w active window units once (already verified <= sample_budget) so
        # streamed log modes take the exact O(W) dense path instead of sample-tiled replay.
        win_logs = List.empty_list(_F64_3)
        win_costs = List.empty_list(_F64_2)
        win_cols = List.empty_list(_I64_2)
        win_cands = List.empty_list(_I64_2)
        for u in range(a, c):
            b_u = bin_offsets[groups[u, 1]] - bin_offsets[groups[u, 0]]
            mp_u = unit_max_pairs[u]
            lr = np.empty(n * b_u * (1 + mp_u))
            rr = np.empty(n * b_u)
            lu, ru, _ = _get_unit_chunk(
                log_mode, logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho,
                groups, bin_offsets, unit_max_pairs, u, np.int64(0), np.int64(n), lr, rr, np.int64(-1),
            )
            win_logs.append(lu)
            win_costs.append(ru)
            win_cols.append(cols[u])
            win_cands.append(candidates[u])
        logs = win_logs
        costs = win_costs
        cols = win_cols
        candidates = win_cands
        groups = groups[a:c]
        current = current[a:c]
        a = np.int64(0)
        c = np.int64(w)
    active, active_other, bg = _focal_partition(first, second, focal)
    nb = len(bg)
    prefixes = List.empty_list(_F64_3)
    segs = List.empty_list(_F64_3)
    endsegs = List()
    for u in range(a, c):
        b_u = logs[u].shape[1]
        if not use_shared:
            prefixes.append(np.empty((n, b_u + 1, nb)))
            segs.append(np.full((n, b_u, b_u), -np.inf))
        endsegs.append(np.empty((n, b_u)))
    seg_buf = np.full((n, max_b, max_b), -np.inf) if use_shared else np.empty((0, 0, 0))
    start_msg, end_msg = _zero_inactive_flanks(logs, a, c, start_in, end_in)
    upper = np.empty((w + 1, n, q))
    upper[w] = end_msg
    for u in range(c - 1, a - 1, -1):
        if use_shared:
            u_prefix, seg_best, seg_bx, seg_by, seg_mx, seg_my = shared_tables[u - a]
            _extract_focal_seg(seg_best, seg_bx, seg_by, seg_mx, seg_my, focal, seg_buf)
            u_seg = seg_buf
        else:
            u_prefix = prefixes[u - a]
            u_seg = segs[u - a]
            _fill_unit_prefix_seg(logs[u], cols[u], first, second, bg, u_prefix, u_seg)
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
            u_prefix,
            u_seg,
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
    # Skip the beam when the per-sample box bound cannot beat incumbent + quantum (modulo rounding margin).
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
        shared_tables,
        seg_buf,
    )


@kernel(overloads=overloads_for(__name__, "beam_template"), cache=True, nogil=True)
def beam_template(
    logs, costs, states, cols, candidates, first, second, focal, groups, fwd, bwd, a, c, width, current, quantum
):
    """One (founder, window) beam: the best distinct path, its H gain over the incumbent, counts and
    the H certificate (best, largest dropped bound, gap, incumbent, best distinct)."""
    return _beam_template_impl(
        logs, costs, np.empty((0, 0, 0)), np.empty((0, 0)), np.empty(0, np.int64), List.empty_list(_F64_3),
        np.empty((0, 0)), np.empty(0, np.int64), np.empty(0, np.int64), np.int64(0),
        states, cols, candidates, first, second, focal, groups, fwd[groups[a, 0]], bwd[groups[c - 1, 1]],
        a, c, width, current, quantum, List.empty_list(_BEAM_TABLE), np.bool_(False), np.int64(BEAM_THREAD_BYTES),
    )


@kernel(
    overloads=(
        "list(f64[3]), list(f64[2]), i64, list(i64[2]), list(i64[2]), i64[1], i64[1], i64, i64[2], f64[3], f64[3], "
        "i64*3, i64[2], f64, list((f64[3], f64[3], i16[3], i16[3], f64[3], f64[3]))"
    ),
    cache=True, nogil=True,
)
def _beam_template_shared(
    logs, costs, states, cols, candidates, first, second, focal, groups, fwd, bwd, a, c, width, current, quantum,
    shared_tables,
):
    """beam_template reusing focal-independent unit state tables across all K focals of a window."""
    return _beam_template_impl(
        logs, costs, np.empty((0, 0, 0)), np.empty((0, 0)), np.empty(0, np.int64), List.empty_list(_F64_3),
        np.empty((0, 0)), np.empty(0, np.int64), np.empty(0, np.int64), np.int64(0),
        states, cols, candidates, first, second, focal, groups, fwd[groups[a, 0]], bwd[groups[c - 1, 1]],
        a, c, width, current, quantum, shared_tables, np.bool_(True), np.int64(BEAM_THREAD_BYTES),
    )


@kernel(overloads=overloads_for(__name__, "_beam_template_budget"), cache=True, nogil=True)
def _beam_template_budget(
    logs,
    costs,
    dense_logs,
    flat_logs,
    col_offsets,
    emissions,
    rho,
    bin_offsets,
    unit_max_pairs,
    log_mode,
    states,
    cols,
    candidates,
    first,
    second,
    focal,
    groups,
    start_in,
    end_in,
    a,
    c,
    width,
    current,
    quantum,
    shared_tables,
    use_shared,
    sample_budget,
):
    """(founder, window) beam taking 2D boundary flanks, optional streamed log backing, and explicit byte budget."""
    return _beam_template_impl(
        logs, costs, dense_logs, flat_logs, col_offsets, emissions, rho, bin_offsets, unit_max_pairs,
        log_mode, states, cols, candidates, first, second, focal, groups, start_in, end_in,
        a, c, width, current, quantum, shared_tables, use_shared, sample_budget,
    )


def _leaf_content_keys(leaves, search_alleles_reversed):
    # Keep row identities for the beam and reflect only allele bytes in its
    # alphabetical keys. REF/ALT exchange then leaves the beam order unchanged.
    def reflected(block):
        # A graded allele occupies six slots per owner, in ascending ALT order.
        return np.where(block > 1, block + 5 - 2 * ((block - 2) % 6), complement_calls(block))

    return tuple(
        tuple(row.tobytes() for row in (reflected(block) if search_alleles_reversed else block))
        for block in leaves
    )


def _potts_radix(blocks: int) -> int:
    """Exact ceil(blocks ** (1/3)) radix (min 2 for blocks >= 2) for 3-level Potts checkpointing."""
    b = int(blocks)
    if b <= 1:
        return 1
    r = max(2, int(round(b ** (1.0 / 3.0))))
    while r * r * r < b:
        r += 1
    while r > 2 and (r - 1) ** 3 >= b:
        r -= 1
    return r


def potts_message_bytes(blocks: int, samples: int, founders: int, *, include_scratch: bool = True) -> int:
    """Dimension-only byte footprint of ``WindowBeam.potts_messages`` (both directions combined).

    Dense when ``<= POTTS_MESSAGE_BYTES``; otherwise 3-level cube-root checkpoints (``L1`` + active
    ``L2`` + ``L3`` holding up to one full ``L2`` segment interior of ``r - 1`` boundaries +
    per-wave flank pool ``<= BEAM_WAVE_FLANK_BYTES``).
    """
    b = int(blocks)
    n = int(samples)
    k = int(founders)
    if b < 0 or n <= 0 or k <= 0:
        return 0
    q = k * (k + 1) // 2
    per_boundary = 8 * n * q
    dense = 2 * (b + 1) * per_boundary
    if dense <= int(POTTS_MESSAGE_BYTES):
        return int(dense)
    r = _potts_radix(b)
    s1 = r * r
    n1 = (b + s1 - 1) // s1 + 1 if b > 0 else 1
    seg1 = min(b, s1)
    n2 = (seg1 + r - 1) // r + 1 if seg1 > 0 else 1
    if n2 <= 2:
        n2 = 0
    stored = 2 * n1 * per_boundary
    if not include_scratch:
        return int(stored)
    l2 = 2 * n2 * per_boundary
    l3_cap = max(2, r - 1, int(POTTS_FLANK_CACHE_BYTES) // max(1, per_boundary))
    l3_entries = min(max(0, b - 1), max(0, r - 1), l3_cap)
    l3 = 2 * l3_entries * per_boundary
    wave_entries = min(2 * (b + 1), max(2, int(BEAM_WAVE_FLANK_BYTES) // max(1, per_boundary)))
    wave_flanks = wave_entries * per_boundary
    return int(stored + l2 + l3 + wave_flanks)


def beam_per_thread_bytes(
    samples: int,
    founders: int,
    units: int,
    max_bins: int,
    width: int,
    threads: int = 1,
    *,
    max_pairs: int = 0,
) -> tuple[int, int]:
    """Return ``(per_worker_bytes, max_concurrent_workers)`` for bounded-RAM beam solves."""
    t = max(1, int(threads))
    n = max(0, int(samples))
    w = max(0, int(units))
    k = max(0, int(founders))
    if n == 0 or w == 0 or k == 0:
        return 0, t
    q = k * (k + 1) // 2
    nb = max(0, q - k)
    cap = max(1, int(width))
    mb = max(1, int(max_bins))
    dense = 8 * n * (q * (3 * cap + w + 4) + w * (mb + 1) * nb + w * mb * mb + w * mb)
    thread_budget = max(1, min(int(BEAM_THREAD_BYTES), int(BEAM_SCRATCH_BYTES) // t))
    if dense <= thread_budget:
        return int(dense), t
    per_sample = 8 * (
        q * (3 * cap + w + 7)
        + (mb + 1) * nb
        + mb * mb
        + mb
        + mb * (2 + max(0, int(max_pairs)))
    )
    cs = max(1, min(n, thread_budget // max(1, per_sample)))
    overhead = 16 * (2 * cap) * (2 * cap)
    solve_bytes = cs * per_sample + overhead
    max_workers = max(1, min(t, int(BEAM_SCRATCH_BYTES) // max(1, solve_bytes)))
    return int(solve_bytes), int(max_workers)


def beam_working_bytes(
    samples: int,
    founders: int,
    units: int,
    max_bins: int,
    width: int,
    threads: int = 1,
    *,
    max_pairs: int = 0,
) -> int:
    """Total concurrent beam-solve scratch across up to ``threads`` workers (bytes)."""
    per_worker, workers = beam_per_thread_bytes(
        samples, founders, units, max_bins, width, threads, max_pairs=max_pairs
    )
    return int(workers * per_worker)


def _require_cw(arr: np.ndarray, dtype=np.float64) -> np.ndarray:
    if arr.dtype == dtype and arr.flags.c_contiguous and arr.flags.writeable:
        return arr
    return np.array(arr, dtype=dtype, order="C", copy=True)


def _bounded_map(budget, fn, items, max_workers: int):
    """Map ``fn`` over ``items`` using at most ``max_workers`` concurrent threads, preserving order."""
    threads = max(1, int(budget.threads()))
    live = bool(getattr(budget, "live", False))
    if len(items) <= 1 or (not live and (max_workers >= threads or threads <= 1)):
        return budget.map(fn, items)
    workers = max(1, min(int(max_workers), len(items)))
    if workers == 1:
        with budget.scope(1):
            return [fn(item) for item in items]
    buckets = [items[i::workers] for i in range(workers)]
    done = budget.map(lambda bucket: [fn(item) for item in bucket], buckets)
    out = [None] * len(items)
    for i, bucket_res in enumerate(done):
        out[i::workers] = bucket_res
    return out


class _PottsBoundary:
    """Thread-safe 3-level cube-root checkpointed Potts boundary view (``O(B^(1/3) N Q)`` RAM).

    Retains ``L1`` checkpoints spaced by ``r^2`` (``r = ceil(B^(1/3))``), reconstructs at most one
    active ``L1`` segment's ``L2`` sub-checkpoints (spaced by ``r``), and caches up to
    ``max(max_cache_bytes // per_boundary, r - 1)`` entries of the active ``L2`` sub-segment in
    ``L3`` (filling the full ``L2`` interior on a miss so total work stays ``<= 3 B`` block steps).
    Call ``clear()`` to drop the transient ``L2``/``L3`` slabs between ``WindowBeam.generate`` calls
    while keeping ``L1``.
    """

    def __init__(
        self,
        backing,
        haps: np.ndarray,
        bin_offsets: np.ndarray,
        rho: np.ndarray,
        states: int,
        forward: bool,
        l1_bounds: np.ndarray,
        l1_data: np.ndarray,
        *,
        max_cache_bytes: int | None = None,
    ) -> None:
        self._backing = backing
        self._haps = haps
        self._bin_offsets = bin_offsets
        self._rho = rho
        self.blocks = int(l1_bounds[-1])
        self.shape = (self.blocks + 1, int(l1_data.shape[1]), int(states))
        self.dtype = np.dtype(np.float64)
        self.forward = bool(forward)
        self._r = _potts_radix(self.blocks)
        self._l1_bounds = l1_bounds
        self._l1_data = l1_data
        self._l1_map = {int(b): i for i, b in enumerate(l1_bounds.tolist())}
        self._l2_tag = -1
        self._l2_bounds: np.ndarray | None = None
        self._l2_data: np.ndarray | None = None
        self._l2_map: dict[int, int] = {}
        self._l3_tag = (-1, -1)
        self._l3_data: np.ndarray | None = None
        self._l3_map: dict[int, int] = {}
        per_boundary = max(1, 8 * int(l1_data.shape[1]) * int(states))
        cap_bytes = int(POTTS_FLANK_CACHE_BYTES) if max_cache_bytes is None else int(max_cache_bytes)
        self._max_entries = max(2, self._r - 1, cap_bytes // per_boundary)
        self._lock = threading.Lock()

    def _advance(self, init_msg: np.ndarray, start_b: int, end_b: int, bounds_out: np.ndarray, out_buf: np.ndarray) -> None:
        init_cw = _require_cw(init_msg, np.float64)
        mode = self._backing[0]
        if mode == 0:
            _potts_advance_dense(
                self._haps, self._backing[1], self._bin_offsets, self._rho,
                init_cw, int(start_b), int(end_b), bounds_out, out_buf, self.forward,
            )
        elif mode == 1:
            _potts_advance_ragged(
                self._haps, self._backing[1], self._backing[2], self._bin_offsets, self._rho,
                init_cw, int(start_b), int(end_b), bounds_out, out_buf, self.forward,
            )
        else:
            _potts_advance_emissions(
                self._haps, self._backing[1], self._backing[2], self._bin_offsets, self._rho,
                init_cw, int(start_b), int(end_b), bounds_out, out_buf, self.forward,
            )

    def _anchor(self, b_idx: int) -> np.ndarray:
        k2 = self._l2_map.get(b_idx)
        if k2 is not None and self._l2_data is not None:
            return self._l2_data[k2]
        return self._l1_data[self._l1_map[b_idx]]

    def __getitem__(self, index: int) -> np.ndarray:
        idx = int(index)
        if idx < 0:
            idx += self.shape[0]
        if idx < 0 or idx >= self.shape[0]:
            raise IndexError(index)
        with self._lock:
            k1 = self._l1_map.get(idx)
            if k1 is not None:
                return self._l1_data[k1]
            k2 = self._l2_map.get(idx)
            if k2 is not None and self._l2_data is not None:
                return self._l2_data[k2]
            k3 = self._l3_map.get(idx)
            if k3 is not None and self._l3_data is not None:
                return self._l3_data[k3]
            t1 = int(np.searchsorted(self._l1_bounds, idx, side="right")) - 1
            a1, c1 = int(self._l1_bounds[t1]), int(self._l1_bounds[t1 + 1])
            if self._l2_tag != t1:
                self._l2_tag = -1
                self._l2_bounds = None
                self._l2_data = None
                self._l2_map = {}
                self._l3_data = None
                self._l3_map = {}
                self._l3_tag = (-1, -1)
                l2_rel = checkpoints.boundaries(c1 - a1, self._r) + a1
                if len(l2_rel) > 2:
                    init1 = self._l1_data[t1] if self.forward else self._l1_data[t1 + 1]
                    l2_out = np.empty((len(l2_rel), self.shape[1], self.shape[2]), np.float64)
                    self._advance(init1, a1, c1, l2_rel, l2_out)
                    self._l2_data = l2_out
                    self._l2_map = {int(b): i for i, b in enumerate(l2_rel.tolist())}
                self._l2_bounds = l2_rel
                self._l2_tag = t1
                k2 = self._l2_map.get(idx)
                if k2 is not None and self._l2_data is not None:
                    return self._l2_data[k2]
            assert self._l2_bounds is not None
            t2 = int(np.searchsorted(self._l2_bounds, idx, side="right")) - 1
            a2, c2 = int(self._l2_bounds[t2]), int(self._l2_bounds[t2 + 1])
            same_l3 = self._l3_tag == (t1, t2) and self._l3_data is not None
            interior = c2 - a2 - 1
            if interior <= self._max_entries:
                from_l3 = False
                save = np.arange(a2 + 1, c2, dtype=np.int64)
                if self.forward:
                    init2 = self._anchor(a2)
                    start_b, end_b = a2, c2 - 1
                else:
                    init2 = self._anchor(c2)
                    start_b, end_b = a2 + 1, c2
            elif self.forward:
                p = a2
                from_l3 = False
                if same_l3:
                    for b_cached in self._l3_map:
                        if a2 <= b_cached < idx and b_cached > p:
                            p = b_cached
                            from_l3 = True
                init2 = self._l3_data[self._l3_map[p]] if from_l3 and self._l3_data is not None else self._anchor(a2)
                span = idx - p
                if span <= self._max_entries:
                    save = np.arange(p + 1, idx + 1, dtype=np.int64)
                else:
                    pts = sorted(
                        {p + 1 + ((k + 1) * (span - 1)) // self._max_entries for k in range(self._max_entries)} | {idx}
                    )
                    save = np.asarray(pts[-self._max_entries :], dtype=np.int64)
                start_b, end_b = p, idx
            else:
                p = c2
                from_l3 = False
                if same_l3:
                    for b_cached in self._l3_map:
                        if idx < b_cached <= c2 and b_cached < p:
                            p = b_cached
                            from_l3 = True
                init2 = self._l3_data[self._l3_map[p]] if from_l3 and self._l3_data is not None else self._anchor(c2)
                span = p - idx
                if span <= self._max_entries:
                    save = np.arange(idx, p, dtype=np.int64)
                else:
                    pts = sorted(
                        {idx + (k * (span - 1)) // self._max_entries for k in range(self._max_entries)} | {idx}
                    )
                    save = np.asarray(pts[: self._max_entries], dtype=np.int64)
                start_b, end_b = idx, p
            if from_l3:
                init2 = init2.copy()
            self._l3_tag = (-1, -1)
            self._l3_data = None
            self._l3_map = {}
            l3_out = np.empty((len(save), self.shape[1], self.shape[2]), np.float64)
            self._advance(init2, start_b, end_b, save, l3_out)
            self._l3_tag = (t1, t2)
            self._l3_data = l3_out
            self._l3_map = {int(b): i for i, b in enumerate(save.tolist())}
            return l3_out[self._l3_map[idx]]

    @property
    def nbytes(self) -> int:
        with self._lock:
            l2 = self._l2_data
            l3 = self._l3_data
            return int(
                self._l1_data.nbytes
                + (0 if l2 is None else l2.nbytes)
                + (0 if l3 is None else l3.nbytes)
            )

    def clear(self) -> None:
        with self._lock:
            self._l2_tag = -1
            self._l2_bounds = None
            self._l2_data = None
            self._l2_map = {}
            self._l3_tag = (-1, -1)
            self._l3_data = None
            self._l3_map = {}

    def copy(self) -> np.ndarray:
        out = np.empty(self.shape, np.float64)
        init = np.zeros((self.shape[1], self.shape[2]), np.float64)
        self._advance(init, 0, self.blocks, np.arange(self.blocks + 1, dtype=np.int64), out)
        return out


def _detach_flank(arr: np.ndarray, owner) -> np.ndarray:
    """Return a writeable C-contiguous 2D flank without pinning an evicted multi-boundary L2/L3 slab."""
    if isinstance(owner, _PottsBoundary) and arr.base is not None and arr.base is not owner._l1_data:
        return np.array(arr, dtype=np.float64, order="C", copy=True)
    return _require_cw(arr, np.float64)


def _pack_informative_bits(inf: np.ndarray) -> np.ndarray:
    """Pack bool (S, total_bins) informative mask into little-endian int64 words for streaming mode (D07-29)."""
    flat = np.ascontiguousarray(inf, dtype=np.bool_).ravel()
    if flat.size == 0:
        return np.empty(0, dtype=np.int64)
    packed_u8 = np.packbits(flat, bitorder="little")
    rem = packed_u8.size & 7
    if rem:
        packed_u8 = np.pad(packed_u8, (0, 8 - rem), mode="constant")
    return np.ascontiguousarray(packed_u8.view(np.int64))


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
        self._emissions_list = None
        raw_bin_inf = getattr(workspace, "bin_informative_counts", None)
        explicit_inf = None
        if raw_bin_inf is not None:
            raw_arr = np.asarray(raw_bin_inf)
            if raw_arr.shape == (self.n_samples, int(self.bin_offsets[-1])):
                explicit_inf = np.ascontiguousarray(raw_arr > 0, dtype=np.bool_)
        self._has_explicit_inf = explicit_inf is not None
        self._packed_informative = np.empty(0, dtype=np.int64)
        total_cols = int(self._bin_pair_counts.sum() + self.bin_offsets[-1])
        raw_table_bytes = 8 * self.n_samples * total_cols
        if raw_table_bytes > int(BEAM_LOGS_CACHE_BYTES):
            # Stream directly from workspace.emissions instead of duplicating up to tens of GiB.
            self._dense_logs = None
            self._flat_logs = None
            self._col_offsets = None
            self._emissions_list = self._get_emissions_list()
            if explicit_inf is not None:
                self.informative = explicit_inf
                self._packed_informative = _pack_informative_bits(explicit_inf)
            else:
                self.informative = _informative_flags(self._emissions_list, self.bin_offsets)
        elif self._min_pairs == self._max_pairs:
            self._dense_logs = rank_table(List(emissions), self.bin_offsets, self._max_pairs)
            self._flat_logs = None
            self._col_offsets = None
            if explicit_inf is not None:
                self._dense_logs[:, :, 0] = explicit_inf
                self.informative = explicit_inf
            else:
                self.informative = np.ascontiguousarray(self._dense_logs[:, :, 0] != 0.0)
        else:
            self._dense_logs = None
            self._col_offsets = np.r_[0, np.cumsum(1 + self._bin_pair_counts)].astype(np.int64)
            self._flat_logs, inf_raw = rank_table_ragged(List(emissions), self.bin_offsets, self._col_offsets)
            if explicit_inf is not None:
                if len(self._col_offsets) > 1:
                    self._flat_logs[:, self._col_offsets[:-1]] = explicit_inf
                self.informative = explicit_inf
            else:
                self.informative = inf_raw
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

    def _get_emissions_list(self):
        if self._emissions_list is None:
            lst = List.empty_list(_F64_3)
            for e in self.ws.emissions:
                lst.append(_require_cw(e, np.float64))
            self._emissions_list = lst
        return self._emissions_list

    @property
    def logs(self):
        """3D (S, total_bins, 1 + max_pairs) view: zero-copy when uniform-R, lazily materialised on demand otherwise."""
        if self._dense_logs is not None:
            return self._dense_logs
        if self._dense_logs_lazy is None:
            arr = rank_table(List(self.ws.emissions), self.bin_offsets, self._max_pairs)
            if self._has_explicit_inf:
                arr[:, :, 0] = self.informative
            self._dense_logs_lazy = arr
        return self._dense_logs_lazy

    @property
    def _logs_nbytes(self) -> int:
        if self._dense_logs is not None:
            return int(self._dense_logs.nbytes)
        if self._flat_logs is not None:
            return int(self._flat_logs.nbytes + self._col_offsets.nbytes + self.informative.nbytes)
        return int(self.informative.nbytes)

    def nbytes(self):
        keys = sum(len(key) for block in self.leaf_content_keys for key in block)
        return int(self._logs_nbytes + self.rho.nbytes + keys)

    def scratch_bytes(self, founders, threads=1, templates=None, width=None):
        n = self.ws.samples
        q = founders * (founders + 1) // 2
        active = self.templates if templates is None else templates
        max_units = 0
        max_unit_bins = 0
        for kind, a, c in active:
            if kind == "fine":
                max_units = max(max_units, int(c - a))
                for u in range(a, c):
                    max_unit_bins = max(max_unit_bins, int(self.bin_offsets[u + 1] - self.bin_offsets[u]))
            elif self.coarse is not None:
                groups = self.coarse[0]
                max_units = max(max_units, int(c - a))
                for u in range(a, c):
                    ga, gc = groups[u]
                    max_unit_bins = max(max_unit_bins, int(self.bin_offsets[gc] - self.bin_offsets[ga]))
        width = BEAM_WIDTH if width is None else int(width)
        beam_work = beam_working_bytes(n, founders, max_units, max_unit_bins, width, threads, max_pairs=self._max_pairs)
        potts = potts_message_bytes(self.blocks, n, founders)
        total_cols = int(self._bin_pair_counts.sum() + self.bin_offsets[-1])
        unit_logs_wave = min(8 * n * total_cols, int(BEAM_UNIT_LOGS_BYTES))
        raw_tables = 8 * n * (int(self.bin_offsets[-1] + self.blocks) * q + 5 * max_units * max(1, max_unit_bins) ** 2)
        tables_wave = min(raw_tables, int(BEAM_TABLE_BYTES)) if max_units > 0 else 0
        return int(
            beam_work
            + potts
            + self.nbytes()
            + unit_logs_wave
            + tables_wave
            + self.rho.nbytes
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
        """Compute Potts bin-level forward/backward messages once for panel X.

        Returns dense ``(f, g)`` ``ndarray``s when ``16 * (B + 1) * N * Q <= POTTS_MESSAGE_BYTES``,
        and a pair of thread-safe 3-level cube-root checkpointed ``_PottsBoundary`` views otherwise.
        """
        X = np.ascontiguousarray(X, np.int64)
        haps = np.ascontiguousarray(np.repeat(X, self.bin_counts, axis=1), np.int64)
        states = len(X) * (len(X) + 1) // 2
        dense_bytes = 16 * (self.blocks + 1) * self.n_samples * states
        threads = max(1, int(budget.threads()))
        with budget.scope(threads):
            if dense_bytes <= int(POTTS_MESSAGE_BYTES):
                if self._dense_logs is not None:
                    return potts_bin_messages(haps, self._dense_logs, self.bin_offsets, self.rho)
                if self._flat_logs is not None:
                    return potts_bin_messages_ragged(haps, self._flat_logs, self._col_offsets, self.bin_offsets, self.rho)
                em_list = self._get_emissions_list()
                all_b = np.arange(self.blocks + 1, dtype=np.int64)
                init = np.zeros((self.n_samples, states), np.float64)
                f_out = np.empty((self.blocks + 1, self.n_samples, states), np.float64)
                g_out = np.empty((self.blocks + 1, self.n_samples, states), np.float64)
                _potts_advance_emissions(
                    haps, em_list, self.informative, self.bin_offsets, self.rho, init, 0, self.blocks, all_b, f_out, True
                )
                _potts_advance_emissions(
                    haps, em_list, self.informative, self.bin_offsets, self.rho, init, 0, self.blocks, all_b, g_out, False
                )
                return f_out, g_out
            if self._dense_logs is not None:
                backing = (0, _require_cw(self._dense_logs, np.float64))
            elif self._flat_logs is not None:
                backing = (1, _require_cw(self._flat_logs, np.float64), self._col_offsets)
            else:
                backing = (2, self._get_emissions_list(), self.informative)
            r = _potts_radix(self.blocks)
            l1_bounds = checkpoints.boundaries(self.blocks, r * r)
            init = np.zeros((self.n_samples, states), np.float64)
            f_l1 = np.empty((len(l1_bounds), self.n_samples, states), np.float64)
            g_l1 = np.empty((len(l1_bounds), self.n_samples, states), np.float64)
            ff = _PottsBoundary(backing, haps, self.bin_offsets, self.rho, states, True, l1_bounds, f_l1)
            gg = _PottsBoundary(backing, haps, self.bin_offsets, self.rho, states, False, l1_bounds, g_l1)
            ff._advance(init, 0, self.blocks, l1_bounds, f_l1)
            gg._advance(init, 0, self.blocks, l1_bounds, g_l1)
            return ff, gg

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
        n_samples = self.n_samples
        threads = max(1, int(budget.threads()))
        thread_budget = max(1, min(int(BEAM_THREAD_BYTES), int(BEAM_SCRATCH_BYTES) // threads))
        unit_logs_budget = max(1, int(BEAM_UNIT_LOGS_BYTES))
        wave_flank_budget = max(1, int(BEAM_WAVE_FLANK_BYTES))
        table_budget = max(1, int(BEAM_TABLE_BYTES))
        flank_bytes = 8 * n_samples * states
        ff, gg = self.potts_messages(X, budget) if potts is None else potts
        is_potts_lazy = isinstance(ff, _PottsBoundary) or isinstance(gg, _PottsBoundary)
        per = len(focals)
        # Polish requests every focal. Other callers' restricted banks
        # remain fresh; no partial result can populate a complete slot.
        retained = stores is not None and np.array_equal(focals, np.arange(len(X)))
        # Shared zero-byte C-contiguous dummy placeholders for unused typed kernel arguments.
        empty_dense = np.empty((0, 0, 0), np.float64)
        empty_flat = np.empty((0, 0), np.float64)
        empty_col_off = np.empty(0, np.int64)
        empty_em = List.empty_list(_F64_3)
        empty_rho = np.empty((0, 0), np.float64)
        empty_i64 = np.empty(0, np.int64)
        empty_shared = List.empty_list(_BEAM_TABLE)

        try:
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
                problems = [None] * len(kind_templates)
                if retained:
                    scan_order = (
                        sorted(
                            range(len(kind_templates)),
                            key=lambda j: (
                                groups[kind_templates[j][0]][0],
                                groups[kind_templates[j][1] - 1][1],
                                j,
                            ),
                        )
                        if is_potts_lazy
                        else range(len(kind_templates))
                    )
                    if is_potts_lazy:
                        with budget.scope(threads):
                            for j in scan_order:
                                a, c = kind_templates[j]
                                A, C = groups[a][0], groups[c - 1][1]
                                key, frame, position = stores.beam_problem(
                                    kind, a, c, width, reverse, X[:, A:C], ff[A], gg[C]
                                )
                                slot = kind, int(a), int(c), int(width)
                                found = stores.lookup(stores.beam, slot, key)
                                problems[j] = (slot, key, frame)
                                if found is not None:
                                    results[j * per : (j + 1) * per] = [found[position[f]] for f in focals]
                    else:
                        for j in scan_order:
                            a, c = kind_templates[j]
                            A, C = groups[a][0], groups[c - 1][1]
                            key, frame, position = stores.beam_problem(
                                kind, a, c, width, reverse, X[:, A:C], ff[A], gg[C]
                            )
                            slot = kind, int(a), int(c), int(width)
                            found = stores.lookup(stores.beam, slot, key)
                            problems[j] = (slot, key, frame)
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
                    check_alphabet_bound(len(p), len(X), context=f"WindowBeam({_kind})")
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
                    n_units = len(groups)
                    groups_arr = np.asarray(groups, np.int64)
                    unit_bins = np.empty(n_units, np.int64)
                    unit_max_pairs = np.zeros(n_units, np.int64)
                    unit_log_nbytes = np.zeros(n_units, np.int64)
                    unit_table_nbytes = np.zeros(n_units, np.int64)
                    use_dense_backing = self._dense_logs is not None
                    for u, (a, c) in enumerate(groups):
                        lo, hi = int(self.bin_offsets[a]), int(self.bin_offsets[c])
                        bu = hi - lo
                        unit_bins[u] = bu
                        if bu > 0:
                            mp = int(self._max_pairs) if use_dense_backing else int(self._bin_pair_counts[lo:hi].max())
                        else:
                            mp = 0
                        unit_max_pairs[u] = mp
                        # Include both the (1 + mp) log table and the per-bin reset slice cc_l.
                        unit_log_nbytes[u] = 8 * n_samples * bu * (2 + mp)
                        unit_table_nbytes[u] = 8 * n_samples * ((bu + 1) * states + 5 * bu * bu)

                    by_template: dict[tuple[int, int], list[int]] = {}
                    for t in todo:
                        by_template.setdefault((int(tasks[t, 0]), int(tasks[t, 1])), []).append(t)
                    all_active_u = sorted({u for a_t, c_t in by_template for u in range(a_t, c_t)})
                    cur = np.zeros((n_units, len(X)), np.int64)
                    unit_cost = np.zeros(n_units, np.int64)
                    for u in all_active_u:
                        a_u, c_u = groups[u]
                        p = get_alphabet(u)
                        for f in range(len(X)):
                            cur[u, f] = next(r for r, path in enumerate(p) if np.array_equal(path, X[f, a_u:c_u]))
                        unit_cost[u] = len(p) * int(unit_bins[u])
                    unit_work = np.r_[0, np.cumsum(unit_cost)]
                    nb = states - len(X)
                    cap = max(1, int(width))

                    def _dense_solve_bytes(
                        a_t: int,
                        c_t: int,
                        shared_flag: bool,
                        _ub=unit_bins,
                        _cap=cap,
                        _nb=nb,
                    ) -> int:
                        w_t = c_t - a_t
                        if shared_flag:
                            mb = int(_ub[a_t:c_t].max()) if w_t > 0 else 1
                            extra = max(1, mb) ** 2
                        else:
                            sl = _ub[a_t:c_t]
                            extra = int(np.sum((sl + 1) * _nb + sl * sl))
                        return int(8 * n_samples * (states * (3 * _cap + w_t + 4) + extra))

                    def _fetch_wave_flanks(wave_items, _groups=groups):
                        if not is_potts_lazy:
                            return None, None
                        a_set = sorted({int(_groups[a_t][0]) for a_t, _, _ in wave_items})
                        c_set = sorted({int(_groups[c_t - 1][1]) for _, c_t, _ in wave_items})
                        with budget.scope(threads):
                            w_ff = {A: _detach_flank(ff[A], ff) for A in a_set}
                            # Materialise backward flanks descending to follow gg's natural sweep direction.
                            w_gg = {C: _detach_flank(gg[C], gg) for C in reversed(c_set)}
                        return w_ff, w_gg

                    def _wave_sorted_units(wave_items) -> list[int]:
                        # Templates inside every wave are sorted by (a_t, c_t); merge covered units in O(|units|).
                        units: list[int] = []
                        hi = -1
                        for a_t, c_t, _ in wave_items:
                            start = a_t if a_t > hi else hi
                            if c_t > start:
                                units.extend(range(start, c_t))
                                hi = c_t
                        return units

                    def _build_wave_lists(wave_units: list[int], *, include_logs: bool, _groups=groups):
                        # Dense O(|wave_units|) typed Lists indexed by local wave position (avoids O(B^2) padding).
                        logs_l = List.empty_list(_F64_3)
                        cc_l = List.empty_list(_F64_2)
                        cols_l = List.empty_list(_I64_2)
                        choices_l = List.empty_list(_I64_2)
                        em_all = None if (not include_logs or self._dense_logs is not None or self._flat_logs is not None) else self._get_emissions_list()
                        for u in wave_units:
                            a_u, c_u = _groups[u]
                            lo, hi = int(self.bin_offsets[a_u]), int(self.bin_offsets[c_u])
                            if include_logs:
                                if self._dense_logs is not None:
                                    logs_l.append(np.ascontiguousarray(self._dense_logs[:, lo:hi]))
                                elif self._flat_logs is not None:
                                    logs_l.append(
                                        _slice_unit_logs_ragged(
                                            self._flat_logs, self._col_offsets, lo, hi, int(unit_max_pairs[u])
                                        )
                                    )
                                else:
                                    u_em = List.empty_list(_F64_3)
                                    for b in range(a_u, c_u):
                                        u_em.append(em_all[b])
                                    sliced = _slice_unit_logs_emissions(u_em, int(unit_max_pairs[u]), 0, n_samples)
                                    if self._has_explicit_inf:
                                        sliced[:, :, 0] = self.informative[:, lo:hi]
                                    logs_l.append(sliced)
                                cc_l.append(np.ascontiguousarray(self.rho[:, lo:hi]))
                            p = get_alphabet(u)
                            cols_l.append(np.ascontiguousarray(haps[:, lo:hi]))
                            choices_l.append(
                                np.ascontiguousarray(
                                    np.concatenate(
                                        [
                                            np.repeat(p[:, b - a_u : b - a_u + 1], self.bin_counts[b], axis=1)
                                            for b in range(a_u, c_u)
                                        ],
                                        axis=1,
                                    ),
                                    np.int64,
                                )
                            )
                        return logs_l, cc_l, cols_l, choices_l

                    unit_log_prefix = np.r_[0, np.cumsum(unit_log_nbytes)]
                    unit_table_prefix = np.r_[0, np.cumsum(unit_table_nbytes)]
                    sliced_templates = []
                    stream_templates = []
                    for a_t, c_t in sorted(by_template):
                        ts = by_template[(a_t, c_t)]
                        s_log = int(unit_log_prefix[c_t] - unit_log_prefix[a_t])
                        if s_log <= unit_logs_budget:
                            sliced_templates.append((a_t, c_t, ts))
                        else:
                            stream_templates.append((a_t, c_t, ts))

                    # Pack sliced templates into memory-bounded log + flank waves.
                    log_waves: list[list[tuple[int, int, list[int]]]] = []
                    cur_lw: list[tuple[int, int, list[int]]] = []
                    cur_l_hi = -1
                    cur_la: set[int] = set()
                    cur_lc: set[int] = set()
                    cur_lb = 0
                    for item in sliced_templates:
                        a_t, c_t, _ = item
                        start_u = a_t if a_t > cur_l_hi else cur_l_hi
                        add_lb = int(unit_log_prefix[c_t] - unit_log_prefix[start_u]) if c_t > start_u else 0
                        A_t, C_t = int(groups[a_t][0]), int(groups[c_t - 1][1])
                        next_fb = (
                            flank_bytes * (len(cur_la) + (A_t not in cur_la) + len(cur_lc) + (C_t not in cur_lc))
                            if is_potts_lazy
                            else 0
                        )
                        if cur_lw and (cur_lb + add_lb > unit_logs_budget or (is_potts_lazy and next_fb > wave_flank_budget)):
                            log_waves.append(cur_lw)
                            cur_lw = []
                            cur_l_hi = -1
                            cur_la = set()
                            cur_lc = set()
                            cur_lb = 0
                            add_lb = int(unit_log_prefix[c_t] - unit_log_prefix[a_t])
                        cur_lw.append(item)
                        if c_t > cur_l_hi:
                            cur_l_hi = c_t
                        cur_la.add(A_t)
                        cur_lc.add(C_t)
                        cur_lb += add_lb
                    if cur_lw:
                        log_waves.append(cur_lw)

                    for lwave in log_waves:
                        lwave_units = _wave_sorted_units(lwave)
                        lwave_idx = np.asarray(lwave_units, np.int64)
                        lwave_pos = {u: i for i, u in enumerate(lwave_units)}
                        groups_w = np.ascontiguousarray(groups_arr[lwave_idx], np.int64)
                        cur_w = np.ascontiguousarray(cur[lwave_idx], np.int64)
                        logs, cc, cols, choices = _build_wave_lists(lwave_units, include_logs=True)
                        wave_ff, wave_gg = _fetch_wave_flanks(lwave)
                        direct_tasks = []
                        shared_templates = []
                        for a_t, c_t, ts in lwave:
                            s_tab = int(unit_table_prefix[c_t] - unit_table_prefix[a_t])
                            if len(ts) * (nb - 1) > 3 * states and s_tab <= table_budget:
                                shared_templates.append((a_t, c_t, ts))
                            else:
                                direct_tasks.extend(ts)

                        if direct_tasks:
                            direct_order = sorted(
                                direct_tasks,
                                key=lambda t: (-int(unit_work[tasks[t, 1]] - unit_work[tasks[t, 0]]), t),
                            )
                            d_max_u = max(int(tasks[t, 1] - tasks[t, 0]) for t in direct_tasks)
                            d_units = {u for t in direct_tasks for u in range(int(tasks[t, 0]), int(tasks[t, 1]))}
                            d_max_b = max((int(unit_bins[u]) for u in d_units), default=1)
                            _, d_workers = beam_per_thread_bytes(
                                n_samples, len(X), d_max_u, d_max_b, width, threads, max_pairs=self._max_pairs
                            )

                            def solve_direct(
                                t,
                                problem=(tasks, logs, cc, cols, choices, groups_w, cur_w, lwave_pos, wave_ff, wave_gg),
                                _dense_ok=_dense_solve_bytes,
                            ):
                                tasks, logs, cc, cols, choices, g_arr, current, u_pos, w_ff, w_gg = problem
                                a, c, f = tasks[t]
                                ai, ci = int(a), int(c)
                                a_i = u_pos[ai] if ai < ci else 0
                                c_i = a_i + (ci - ai)
                                a_loc, c_loc = np.int64(a_i), np.int64(c_i)
                                if not is_potts_lazy and _dense_ok(ai, ci, False) <= thread_budget:
                                    return beam_template(
                                        logs, cc, states, cols, choices, first, second, f, g_arr,
                                        ff, gg, a_loc, c_loc, width, current, quantum,
                                    )
                                A, C = int(g_arr[a_i, 0]), int(g_arr[c_i - 1, 1])
                                s_in = w_ff[A] if w_ff is not None else _require_cw(ff[A], np.float64)
                                e_in = w_gg[C] if w_gg is not None else _require_cw(gg[C], np.float64)
                                return _beam_template_budget(
                                    logs, cc, empty_dense, empty_flat, empty_col_off, empty_em, empty_rho,
                                    empty_i64, empty_i64, np.int64(0), states, cols, choices, first, second,
                                    f, g_arr, s_in, e_in, a_loc, c_loc, width, current, quantum,
                                    empty_shared, False, np.int64(thread_budget),
                                )

                            for t, result in zip(
                                direct_order, _bounded_map(budget, solve_direct, direct_order, d_workers), strict=True
                            ):
                                results[t] = result
                            del solve_direct

                        if shared_templates:
                            shared_templates.sort(key=lambda item: (item[0], item[1]))
                            wave_templates: list[list[tuple[int, int, list[int]]]] = []
                            cur_wave: list[tuple[int, int, list[int]]] = []
                            cur_t_hi = -1
                            cur_bytes = 0
                            for item in shared_templates:
                                a_t, c_t, _ = item
                                start_u = a_t if a_t > cur_t_hi else cur_t_hi
                                add_bytes = int(unit_table_prefix[c_t] - unit_table_prefix[start_u]) if c_t > start_u else 0
                                if cur_wave and cur_bytes + add_bytes > table_budget:
                                    wave_templates.append(cur_wave)
                                    cur_wave = []
                                    cur_t_hi = -1
                                    cur_bytes = 0
                                    add_bytes = int(unit_table_prefix[c_t] - unit_table_prefix[a_t])
                                cur_wave.append(item)
                                if c_t > cur_t_hi:
                                    cur_t_hi = c_t
                                cur_bytes += add_bytes
                            if cur_wave:
                                wave_templates.append(cur_wave)

                            def build_unit_table(u, _logs=logs, _cols=cols, _pos=lwave_pos):
                                ul = _pos[u]
                                return _beam_state_tables(_logs[ul], _cols[ul], first, second)

                            def solve_shared(
                                item,
                                problem=(tasks, logs, cc, cols, choices, groups_w, cur_w, lwave_pos, wave_ff, wave_gg),
                                _dense_ok=_dense_solve_bytes,
                            ):
                                tasks, logs, cc, cols, choices, g_arr, current, u_pos, w_ff, w_gg = problem
                                t, st_list = item
                                a, c, f = tasks[t]
                                ai, ci = int(a), int(c)
                                a_i = u_pos[ai] if ai < ci else 0
                                c_i = a_i + (ci - ai)
                                a_loc, c_loc = np.int64(a_i), np.int64(c_i)
                                if not is_potts_lazy and _dense_ok(ai, ci, True) <= thread_budget:
                                    return _beam_template_shared(
                                        logs, cc, states, cols, choices, first, second, f, g_arr,
                                        ff, gg, a_loc, c_loc, width, current, quantum, st_list,
                                    )
                                A, C = int(g_arr[a_i, 0]), int(g_arr[c_i - 1, 1])
                                s_in = w_ff[A] if w_ff is not None else _require_cw(ff[A], np.float64)
                                e_in = w_gg[C] if w_gg is not None else _require_cw(gg[C], np.float64)
                                return _beam_template_budget(
                                    logs, cc, empty_dense, empty_flat, empty_col_off, empty_em, empty_rho,
                                    empty_i64, empty_i64, np.int64(0), states, cols, choices, first, second,
                                    f, g_arr, s_in, e_in, a_loc, c_loc, width, current, quantum,
                                    st_list, True, np.int64(thread_budget),
                                )

                            for twave in wave_templates:
                                wave_units = _wave_sorted_units(twave)
                                unit_tables_map = dict(
                                    zip(wave_units, budget.map(build_unit_table, wave_units), strict=True)
                                )
                                shared_work_items = []
                                for a_t, c_t, ts in twave:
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
                                s_max_u = max(c_t - a_t for a_t, c_t, _ in twave)
                                s_max_b = max((int(unit_bins[u]) for u in wave_units), default=1)
                                _, s_workers = beam_per_thread_bytes(
                                    n_samples, len(X), s_max_u, s_max_b, width, threads, max_pairs=self._max_pairs
                                )
                                for (t, _), result in zip(
                                    shared_work_items,
                                    _bounded_map(budget, solve_shared, shared_work_items, s_workers),
                                    strict=True,
                                ):
                                    results[t] = result
                                del shared_work_items, unit_tables_map
                            del build_unit_table, solve_shared
                        del logs, cc, cols, choices, groups_w, cur_w, lwave_pos, wave_ff, wave_gg

                    if stream_templates:
                        # Templates whose unit logs exceed BEAM_UNIT_LOGS_BYTES stream per-chunk directly
                        # from dense/ragged/emissions storage without allocating a full-window log copy.
                        if self._dense_logs is not None:
                            s_mode = np.int64(1)
                            s_dense = _require_cw(self._dense_logs, np.float64)
                            s_flat, s_coff, s_em = empty_flat, empty_col_off, empty_em
                        elif self._flat_logs is not None:
                            s_mode = np.int64(2)
                            s_dense = empty_dense
                            s_flat = _require_cw(self._flat_logs, np.float64)
                            s_coff, s_em = self._col_offsets, empty_em
                        else:
                            s_mode = np.int64(3)
                            s_dense, s_flat = empty_dense, empty_flat
                            s_coff = self._packed_informative if self._has_explicit_inf else empty_col_off
                            s_em = self._get_emissions_list()
                        s_rho = _require_cw(self.rho, np.float64)

                        flank_waves: list[list[tuple[int, int, list[int]]]] = []
                        if is_potts_lazy:
                            cur_fw: list[tuple[int, int, list[int]]] = []
                            cur_fa: set[int] = set()
                            cur_fc: set[int] = set()
                            for item in stream_templates:
                                a_t, c_t, _ = item
                                A_t, C_t = int(groups[a_t][0]), int(groups[c_t - 1][1])
                                next_fb = flank_bytes * (
                                    len(cur_fa) + (A_t not in cur_fa) + len(cur_fc) + (C_t not in cur_fc)
                                )
                                if cur_fw and next_fb > wave_flank_budget:
                                    flank_waves.append(cur_fw)
                                    cur_fw = []
                                    cur_fa = set()
                                    cur_fc = set()
                                cur_fw.append(item)
                                cur_fa.add(A_t)
                                cur_fc.add(C_t)
                            if cur_fw:
                                flank_waves.append(cur_fw)
                        else:
                            flank_waves.append(stream_templates)

                        for fwave in flank_waves:
                            fwave_units = _wave_sorted_units(fwave)
                            fwave_idx = np.asarray(fwave_units, np.int64)
                            fwave_pos = {u: i for i, u in enumerate(fwave_units)}
                            groups_w = np.ascontiguousarray(groups_arr[fwave_idx], np.int64)
                            cur_w = np.ascontiguousarray(cur[fwave_idx], np.int64)
                            ump_w = np.ascontiguousarray(unit_max_pairs[fwave_idx], np.int64)
                            logs_e, cc_e, cols, choices = _build_wave_lists(fwave_units, include_logs=False)
                            wave_ff, wave_gg = _fetch_wave_flanks(fwave)
                            st_tasks = [t for _, _, ts in fwave for t in ts]
                            st_order = sorted(
                                st_tasks,
                                key=lambda t: (-int(unit_work[tasks[t, 1]] - unit_work[tasks[t, 0]]), t),
                            )
                            st_max_u = max(c_t - a_t for a_t, c_t, _ in fwave)
                            st_max_b = max((int(unit_bins[u]) for u in fwave_units), default=1)
                            _, st_workers = beam_per_thread_bytes(
                                n_samples, len(X), st_max_u, st_max_b, width, threads, max_pairs=self._max_pairs
                            )

                            def solve_stream(
                                t,
                                problem=(tasks, logs_e, cc_e, cols, choices, groups_w, cur_w, ump_w, fwave_pos, wave_ff, wave_gg),
                            ):
                                tasks, logs_e, cc_e, cols, choices, g_arr, current, ump, u_pos, w_ff, w_gg = problem
                                a, c, f = tasks[t]
                                ai, ci = int(a), int(c)
                                a_i = u_pos[ai] if ai < ci else 0
                                c_i = a_i + (ci - ai)
                                A, C = int(g_arr[a_i, 0]), int(g_arr[c_i - 1, 1])
                                s_in = w_ff[A] if w_ff is not None else _require_cw(ff[A], np.float64)
                                e_in = w_gg[C] if w_gg is not None else _require_cw(gg[C], np.float64)
                                return _beam_template_budget(
                                    logs_e, cc_e, s_dense, s_flat, s_coff, s_em, s_rho,
                                    self.bin_offsets, ump, s_mode, states, cols, choices,
                                    first, second, f, g_arr, s_in, e_in, np.int64(a_i), np.int64(c_i),
                                    width, current, quantum, empty_shared, False, np.int64(thread_budget),
                                )

                            for t, result in zip(
                                st_order, _bounded_map(budget, solve_stream, st_order, st_workers), strict=True
                            ):
                                results[t] = result
                            del solve_stream, logs_e, cc_e, cols, choices, groups_w, cur_w, ump_w, fwave_pos, wave_ff, wave_gg

                    if retained:
                        for j in sorted({t // per for t in todo}):
                            slot, key, frame = problems[j]
                            block = results[j * per : (j + 1) * per]
                            stores.put(stores.beam, slot, key, [block[f] for f in frame])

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
        finally:
            if isinstance(ff, _PottsBoundary):
                ff.clear()
            if isinstance(gg, _PottsBoundary):
                gg.clear()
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
