"""Exact normalised block-boundary messages of the objective F (objective.py).

Owns fixed-order message recurrences and their clamped reverse views; no storage or thread admission.
Method: docs/methods/founder_refinement.md#messages (RC05–RC07).

For every sample F_s is a max-plus chain, so for any panel edit confined to blocks [a, c) the exact
change of F is

    dF = sum_s [max_q (f_s(a) (x) T_new[a, c) (x) g_s(c))_q - max_q (f_s(a) (x) T_old[a, c) (x) g_s(c))_q]

with f the carried forward message (transition-then-emission per informative site) and g the
stored backward message (emission-then-transition), both normalised to maximum 0 at every block
boundary (the per-block normalisers are kept: fscale, bscale). A suffix exchange of two founders
relabels the suffix states only (the transition is founder-symmetric), so its gain needs the two
messages at its junction alone.

The optional switch costs form a lexicographic max-plus pair (score first, then the lower switch
cost among exact score ties). They give the genotype-fit term E = F + switch cost of a
maximum-score path, decomposed exactly like F; only the coarse-move guard reads them. They never
change F.

Every kernel reads the log evidence and the switch costs of its orientation and K through a window
(window.py): it covers each stretch of whole blocks before it reads it, a stretch at
most the window's capacity (the whole component for a resident window), and carries every sample's
message from stretch to stretch, so the recursion and its values are those of one pass. The
chromosome-wide kernels compute the samples of a range [s0, s1) into arrays the caller allocates
(every sample's recursion is its own, so a search runs them range by range, re-reading its thread
share between ranges) and build the shared pair-dosage table per segment of whole blocks of at most
DOSAGE_BYTES, so it stays small at large K. All kernels use the inline site steps of objective.py:
the forward recursion of messages(), its in-place update, advance() and the forward chain perform the
same operations, so their messages are bitwise equal (the updates' early stops and the proposal
cache rely on it).
"""

from __future__ import annotations

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel, ro_view

from ..prepared import ASSEMBLY_CODES
from ..pairs import transition
from .objective import (
    backward_sites,
    backward_sites_lex,
    forward_sites,
    forward_sites_lex,
    normalise,
    pair_dosages,
    pair_founders,
    row_max,
    transition_lex,
    unordered_pairs,
)
from .overloads import overloads_for
from .window import FOUNDERS, _ro_win, capacity, cover, samples_of, stretch, stretch_back
from .window import boundary_costs as _boundary_costs


# Largest pair-dosage table (sites x states int8) of one segment of a chromosome-wide message
# kernel or of a candidate's blocks; a block larger than this forms its own segment.
DOSAGE_BYTES = 32 * 1024**2


@kernel(overloads=overloads_for(__name__, "segments"), cache=True, nogil=True)
def segments(offsets, states, limit):
    """Boundaries 0 = t_0 < ... < t_n = B of consecutive segments of whole blocks whose
    pair-dosage tables fit DOSAGE_BYTES and that hold at most `limit` sites (a window's capacity); a
    larger block is a segment of its own."""
    blocks = len(offsets) - 1
    limit = min(limit, max(1, DOSAGE_BYTES // max(1, states)))
    bounds = np.empty(blocks + 2, np.int64)
    bounds[0] = 0
    n = 0
    for b in range(1, blocks):
        if offsets[b + 1] - offsets[bounds[n]] > limit:
            n += 1
            bounds[n] = b
    if blocks > 0:
        n += 1
        bounds[n] = blocks
    return bounds[: n + 1]


@kernel(overloads=(), cache=True, nogil=True)
def _fwd_stretch_sample(s, founders, b0, b1, out_base, lo, dos, win, offsets, out, out_cnt, scale, write_scale, use_lex):
    """Advance one sample's carried forward messages over blocks ``[b0, b1)``."""
    R = np.empty(founders)
    Rc = np.empty(founders if use_lex else 0)
    e = np.empty(ASSEMBLY_CODES)
    row = out[b0 - out_base, s].copy()
    cnt = out_cnt[b0 - out_base, s].copy() if use_lex else np.empty(0)
    for b in range(b0, b1):
        if use_lex:
            forward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
        else:
            forward_sites(row, dos, lo, win, s, offsets[b], offsets[b + 1], R, e)
        m = normalise(row)
        if write_scale:
            scale[b - out_base, s] = m
        out[b - out_base + 1, s] = row
        if use_lex:
            out_cnt[b - out_base + 1, s] = cnt


@kernel(overloads=(), cache=True, nogil=True)
def _bwd_stretch_sample(s, founders, b0, b1, out_base, lo, dos, win, offsets, out, out_cnt, scale, use_lex):
    """Advance one sample's stored backward messages over blocks ``[b0, b1)`` right to left."""
    R = np.empty(founders)
    Rc = np.empty(founders if use_lex else 0)
    e = np.empty(ASSEMBLY_CODES)
    row = out[b1 - out_base, s].copy()
    cnt = out_cnt[b1 - out_base, s].copy() if use_lex else np.empty(0)
    for b in range(b1 - 1, b0 - 1, -1):
        if use_lex:
            backward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
        else:
            backward_sites(row, dos, lo, win, s, offsets[b], offsets[b + 1], R, e)
        scale[b - out_base, s] = normalise(row)
        out[b - out_base, s] = row
        if use_lex:
            out_cnt[b - out_base, s] = cnt


@kernel(overloads=(), cache=True, nogil=True)
def _advance_sample(s, founders, b0, b1, lo, dos, win, offsets, out, out_cnt, use_lex):
    """Advance one sample's forward message in place over blocks ``[b0, b1)``."""
    R = np.empty(founders)
    Rc = np.empty(founders if use_lex else 0)
    e = np.empty(ASSEMBLY_CODES)
    row = out[s]
    cnt = out_cnt[s] if use_lex else np.empty(0)
    for b in range(b0, b1):
        if use_lex:
            forward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
        else:
            forward_sites(row, dos, lo, win, s, offsets[b], offsets[b + 1], R, e)
        normalise(row)


@kernel(overloads=(), cache=True, nogil=True)
def _clamp_reverse_one(carried_row, carried_cnt_row, entering_row, out_row, out_cnt_row, use_lex):
    """Clamp one boundary slice ``(S, Q)`` into ``(out_row, out_cnt_row)`` in parallel-safe form (F013)."""
    samples, states = carried_row.shape
    founders = np.int64(pair_founders(states))
    R = np.empty(founders)
    Rc = np.empty(founders if use_lex else 0)
    row = np.empty(states)
    cnt = np.empty(states if use_lex else 0)
    for s in range(samples):
        m = row_max(carried_row[s])
        row[:] = carried_row[s]
        if use_lex:
            cnt[:] = carried_cnt_row[s]
            transition_lex(row, cnt, entering_row[s], R, Rc)
        else:
            transition(row, entering_row[s], R)
        for q in range(states):
            out_row[s, q] = row[q] - m
            if use_lex:
                out_cnt_row[s, q] = cnt[q]


@kernel(overloads=(), cache=True, nogil=True)
def _clamp_reverse_slice(c, nb, samples, states, founders, carried, carried_cnt, entering, out, out_cnt, use_lex):
    """Clamp and reverse one boundary slice ``c`` of carried forward messages across all samples."""
    R = np.empty(founders)
    Rc = np.empty(founders if use_lex else 0)
    row = np.empty(states)
    cnt = np.empty(states if use_lex else 0)
    for s in range(samples):
        m = row_max(carried[c, s])
        row[:] = carried[c, s]
        if use_lex:
            cnt[:] = carried_cnt[c, s]
            transition_lex(row, cnt, entering[c, s], R, Rc)
        else:
            transition(row, entering[c, s], R)
        for q in range(states):
            out[nb - 1 - c, s, q] = row[q] - m
            if use_lex:
                out_cnt[nb - 1 - c, s, q] = cnt[q]


@kernel(overloads=(), cache=True, nogil=True)
def _update_fwd_sample(s, s0, founders, states, b0, b1, lo, dos, win, offsets, changed, dirty, fwd, fcnt, fscale, use_lex):
    """Incrementally update one sample's forward messages over segment blocks ``[b0, b1)``."""
    row = np.empty(states)
    cnt = np.empty(states if use_lex else 0)
    R = np.empty(founders)
    Rc = np.empty(founders if use_lex else 0)
    e = np.empty(ASSEMBLY_CODES)
    for b in range(b0, b1):
        if not (dirty[s - s0] or changed[b]):
            continue
        row[:] = fwd[b, s]
        if use_lex:
            cnt[:] = fcnt[b, s]
            forward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
        else:
            forward_sites(row, dos, lo, win, s, offsets[b], offsets[b + 1], R, e)
        fscale[b, s] = normalise(row)
        same = True
        for q in range(states):
            same = same and row[q] == fwd[b + 1, s, q]
            fwd[b + 1, s, q] = row[q]
            if use_lex:
                same = same and cnt[q] == fcnt[b + 1, s, q]
                fcnt[b + 1, s, q] = cnt[q]
        dirty[s - s0] = not same


@kernel(overloads=(), cache=True, nogil=True)
def _update_bwd_sample(
    s, s0, founders, states, b0, b1, lo, dos, win, offsets, changed, dirty, bwd, bcnt, bscale, backward_known, use_lex
):
    """Incrementally update one sample's backward messages over segment blocks ``[b0, b1)``."""
    row = np.empty(states)
    cnt = np.empty(states if use_lex else 0)
    R = np.empty(founders)
    Rc = np.empty(founders if use_lex else 0)
    e = np.empty(ASSEMBLY_CODES)
    for b in range(b1 - 1, b0 - 1, -1):
        if not (dirty[s - s0] or changed[b]):
            continue
        row[:] = bwd[b + 1, s]
        if use_lex:
            cnt[:] = bcnt[b + 1, s]
            backward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
        else:
            backward_sites(row, dos, lo, win, s, offsets[b], offsets[b + 1], R, e)
        bscale[b, s] = normalise(row)
        same = backward_known
        for q in range(states):
            same = same and row[q] == bwd[b, s, q]
            bwd[b, s, q] = row[q]
            if use_lex:
                same = same and cnt[q] == bcnt[b, s, q]
                bcnt[b, s, q] = cnt[q]
        dirty[s - s0] = not same


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _messages_impl(haps, win, offsets, s0, s1, fwd, bwd, fcnt, bcnt, fscale, bscale, use_lex):
    """Shared plain/lex forward-backward boundary message kernel over samples ``[s0, s1)``."""
    founders = np.int64(len(haps))
    first, second = unordered_pairs(founders)
    bounds = segments(offsets, len(first), capacity(win))
    zero = np.int64(0)
    fwd_flag = np.bool_(False)
    bwd_flag = np.bool_(True)
    for t in range(len(bounds) - 1):
        b0, b1 = bounds[t], bounds[t + 1]
        lo = offsets[b0]
        cover(win, lo, offsets[b1], s0, s1, fwd_flag)
        dos = pair_dosages(haps, first, second, lo, offsets[b1])
        for s in prange(s0, s1):
            _fwd_stretch_sample(
                np.int64(s), founders, b0, b1, zero, lo, dos, win, offsets, fwd, fcnt, fscale, bwd_flag, use_lex
            )
    for t in range(len(bounds) - 2, -1, -1):
        b0, b1 = bounds[t], bounds[t + 1]
        lo = offsets[b0]
        cover(win, lo, offsets[b1], s0, s1, bwd_flag)
        dos = pair_dosages(haps, first, second, lo, offsets[b1])
        for s in prange(s0, s1):
            _bwd_stretch_sample(
                np.int64(s), founders, b0, b1, zero, lo, dos, win, offsets, bwd, bcnt, bscale, use_lex
            )


@kernel(overloads=overloads_for(__name__, "messages"), cache=True, nogil=True)
def messages(haps, win, offsets, s0, s1, fwd, bwd, fscale, bscale):
    """Normalised forward (carried) and backward (stored) messages at every block boundary of the
    samples [s0, s1), into zeroed arrays (message_arrays): fwd[b + 1] = (fwd[b] processed over
    block b) - fscale[b] and bwd[b] = (bwd[b + 1] processed backwards over block b) - bscale[b], so
    the unnormalised backward message at x is bwd[x] + sum_{b >= x} bscale[b]."""
    empty = np.empty((0, 0, 0))
    _messages_impl(haps, win, offsets, s0, s1, fwd, bwd, empty, empty, fscale, bscale, np.bool_(False))


_messages_kernel = messages


def messages(haps, win, offsets, s0, s1, fwd, bwd, fscale, bscale):
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _messages_kernel(haps, _ro_win(win), ro_view(offsets), s0, s1, fwd, bwd, fscale, bscale)


messages.__doc__ = _messages_kernel.__doc__
messages.kernel_declaration = _messages_kernel.kernel_declaration  # type: ignore[attr-defined]
messages.overloads = _messages_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "messages_lex"), cache=True, nogil=True)
def messages_lex(haps, win, offsets, s0, s1, fwd, bwd, fcnt, bcnt, fscale, bscale):
    """messages() plus the switch costs of the lexicographic (score, -switch cost) maxima, of the
    samples [s0, s1), into zeroed arrays (message_arrays(..., lex=True))."""
    _messages_impl(haps, win, offsets, s0, s1, fwd, bwd, fcnt, bcnt, fscale, bscale, np.bool_(True))


_messages_lex_kernel = messages_lex


def messages_lex(haps, win, offsets, s0, s1, fwd, bwd, fcnt, bcnt, fscale, bscale):
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _messages_lex_kernel(haps, _ro_win(win), ro_view(offsets), s0, s1, fwd, bwd, fcnt, bcnt, fscale, bscale)


messages_lex.__doc__ = _messages_lex_kernel.__doc__
messages_lex.kernel_declaration = _messages_lex_kernel.kernel_declaration  # type: ignore[attr-defined]
messages_lex.overloads = _messages_lex_kernel.overloads  # type: ignore[attr-defined]


# The range kernels below run over stretches of whole blocks of at most the window's capacity, left to
# right (forward recursions) or right to left (backward ones), each covered before it is read; a sample's
# message is carried from stretch to stretch in the output arrays.
@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _advance_impl(haps, win, offsets, start, start_cnt, a, c, use_lex):
    """Shared plain/lex advance over blocks ``[a, c)``."""
    founders = np.int64(len(haps))
    first, second = unordered_pairs(founders)
    samples = samples_of(win)
    site_limit = min(capacity(win), max(1, DOSAGE_BYTES // max(1, len(first))))
    out = start.copy()
    out_cnt = start_cnt.copy() if use_lex else np.empty((0, 0))
    zero = np.int64(0)
    fwd_flag = np.bool_(False)
    b0 = a
    while b0 < c:
        b1 = stretch(offsets, b0, c, site_limit)
        lo = offsets[b0]
        cover(win, lo, offsets[b1], zero, samples, fwd_flag)
        dos = pair_dosages(haps, first, second, lo, offsets[b1])
        for s in prange(samples):
            _advance_sample(np.int64(s), founders, b0, b1, lo, dos, win, offsets, out, out_cnt, use_lex)
        b0 = b1
    return out, out_cnt


@kernel(overloads=overloads_for(__name__, "advance"), cache=True, nogil=True)
def advance(haps, win, offsets, start, a, c):
    """Carry the normalised forward messages start (S x Q) from boundary a over blocks [a, c)."""
    out, _ = _advance_impl(haps, win, offsets, start, np.empty((0, 0)), a, c, np.bool_(False))
    return out


@kernel(overloads=overloads_for(__name__, "advance_lex"), cache=True, nogil=True)
def advance_lex(haps, win, offsets, start, start_cnt, a, c):
    """advance() with the lexicographic switch costs."""
    return _advance_impl(haps, win, offsets, start, start_cnt, a, c, np.bool_(True))


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _forward_boundaries_impl(haps, site_base, win, offsets, start, start_cnt, a, c, use_lex):
    """Shared plain/lex/local forward-boundary chain over blocks ``[a, c)``."""
    founders = np.int64(len(haps))
    first, second = unordered_pairs(founders)
    states = len(first)
    samples = samples_of(win)
    site_limit = min(capacity(win), max(1, DOSAGE_BYTES // max(1, states)))
    out = np.empty((c - a + 1, samples, states))
    out_cnt = np.empty((c - a + 1, samples, states)) if use_lex else np.empty((0, 0, 0))
    out[0] = start
    if use_lex:
        out_cnt[0] = start_cnt
    empty_scale = np.empty((0, 0))
    zero = np.int64(0)
    fwd_flag = np.bool_(False)
    b0 = a
    while b0 < c:
        b1 = stretch(offsets, b0, c, site_limit)
        lo = offsets[b0]
        cover(win, lo, offsets[b1], zero, samples, fwd_flag)
        dos = pair_dosages(haps, first, second, lo - site_base, offsets[b1] - site_base)
        for s in prange(samples):
            _fwd_stretch_sample(
                np.int64(s), founders, b0, b1, a, lo, dos, win, offsets, out, out_cnt, empty_scale, fwd_flag, use_lex
            )
        b0 = b1
    return out, out_cnt


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _backward_chain_impl(haps, site_base, win, offsets, end, end_cnt, gperm, a, c, use_lex):
    """Shared plain/lex/local backward boundary chain over blocks ``[a, c)``."""
    founders = np.int64(len(haps))
    first, second = unordered_pairs(founders)
    states = len(first)
    samples = samples_of(win)
    out = np.empty((c - a + 1, samples, states))
    out_cnt = np.empty((c - a + 1, samples, states)) if use_lex else np.empty((0, 0, 0))
    scale = np.zeros((max(c - a, 0), samples))
    for s in prange(samples):
        for q in range(states):
            out[c - a, s, q] = end[s, gperm[q]]
            if use_lex:
                out_cnt[c - a, s, q] = end_cnt[s, gperm[q]]
    site_limit = min(capacity(win), max(1, DOSAGE_BYTES // max(1, states)))
    zero = np.int64(0)
    bwd_flag = np.bool_(True)
    b1 = c
    while b1 > a:
        b0 = stretch_back(offsets, a, b1, site_limit)
        lo = offsets[b0]
        cover(win, lo, offsets[b1], zero, samples, bwd_flag)
        dos = pair_dosages(haps, first, second, lo - site_base, offsets[b1] - site_base)
        for s in prange(samples):
            _bwd_stretch_sample(np.int64(s), founders, b0, b1, a, lo, dos, win, offsets, out, out_cnt, scale, use_lex)
        b1 = b0
    return out, out_cnt, scale


@kernel(overloads=overloads_for(__name__, "forward_boundaries"), cache=True, nogil=True)
def forward_boundaries(haps, win, offsets, start, a, c):
    """Normalised carried forward messages at boundaries a..c (index 0..c-a) from start (S x Q) at
    a over blocks [a, c) of the panel haps (advance()'s recursion, every boundary kept)."""
    out, _ = _forward_boundaries_impl(haps, np.int64(0), win, offsets, start, np.empty((0, 0)), a, c, np.bool_(False))
    return out


@kernel(overloads=overloads_for(__name__, "backward_chain"), cache=True, nogil=True)
def backward_chain(haps, win, offsets, end, gperm, a, c):
    """Exact stored-convention backward messages at boundaries a..c (index 0..c-a) and the
    per-block normalisers (index b - a for blocks a..c-1). end is the stored message at c, read
    through the label permutation gperm (current state -> stored state)."""
    out, _, scale = _backward_chain_impl(
        haps, np.int64(0), win, offsets, end, np.empty((0, 0)), gperm, a, c, np.bool_(False)
    )
    return out, scale


@kernel(overloads=overloads_for(__name__, "backward_chain_lex"), cache=True, nogil=True)
def backward_chain_lex(haps, win, offsets, end, end_cnt, gperm, a, c):
    """backward_chain() with the lexicographic switch costs."""
    return _backward_chain_impl(haps, np.int64(0), win, offsets, end, end_cnt, gperm, a, c, np.bool_(True))


@kernel(overloads=overloads_for(__name__, "forward_boundaries_lex"), cache=True, nogil=True)
def forward_boundaries_lex(haps, win, offsets, start, start_cnt, a, c):
    """Carried forward messages and lexicographic switch costs at boundaries a..c (index 0..c-a)."""
    return _forward_boundaries_impl(haps, np.int64(0), win, offsets, start, start_cnt, a, c, np.bool_(True))


def boundary_costs(win, offsets):
    """float64 (B + 1, S): the switch cost (the forward window's K) entering each sample's first
    informative site at or after every block boundary (+inf when there is none, or it is the
    sample's first)."""
    return _boundary_costs(ro_view(win[0]), ro_view(win[1]), ro_view(win[3]), ro_view(offsets), int(win[8][FOUNDERS]))


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _clamp_reverse_impl(carried, carried_cnt, entering, use_lex):
    """Shared plain/lex stored-convention reversal of carried forward messages."""
    nb, samples, states = carried.shape
    founders = np.int64(pair_founders(states))
    out = np.empty_like(carried)
    out_cnt = np.empty_like(carried_cnt) if use_lex else np.empty((0, 0, 0))
    for c in prange(nb):
        _clamp_reverse_slice(
            np.int64(c), nb, samples, states, founders, carried, carried_cnt, entering, out, out_cnt, use_lex
        )
    return out, out_cnt


@kernel(overloads=overloads_for(__name__, "clamp_reverse"), cache=True, nogil=True)
def clamp_reverse(carried, entering):
    """Stored messages of the reversed orientation from carried forward messages: out[B - c] is
    carried[c] taken through the transition entering the sample's next informative site (forward
    order; the reversed orientation's stored convention ends with it), renormalised. entering:
    boundary_costs() of the forward orientation."""
    out, _ = _clamp_reverse_impl(carried, np.empty((0, 0, 0)), entering, np.bool_(False))
    return out


@kernel(overloads=overloads_for(__name__, "clamp_reverse_lex"), cache=True, nogil=True)
def clamp_reverse_lex(carried, carried_cnt, entering):
    """clamp_reverse() with the lexicographic switch costs."""
    return _clamp_reverse_impl(carried, carried_cnt, entering, np.bool_(True))


@kernel(overloads=overloads_for(__name__, "forward_boundaries_local"), cache=True, nogil=True)
def forward_boundaries_local(haps_local, site_base, win, offsets, start, a, c):
    """forward_boundaries() reading alleles from a window-sliced int16 (K, span) array anchored at site_base."""
    out, _ = _forward_boundaries_impl(haps_local, site_base, win, offsets, start, np.empty((0, 0)), a, c, np.bool_(False))
    return out


_forward_boundaries_local_kernel = forward_boundaries_local


def forward_boundaries_local(haps_local, site_base, win, offsets, start, a, c):
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _forward_boundaries_local_kernel(haps_local, site_base, _ro_win(win), ro_view(offsets), start, a, c)


forward_boundaries_local.__doc__ = _forward_boundaries_local_kernel.__doc__
forward_boundaries_local.kernel_declaration = _forward_boundaries_local_kernel.kernel_declaration  # type: ignore[attr-defined]
forward_boundaries_local.overloads = _forward_boundaries_local_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "backward_chain_local"), cache=True, nogil=True)
def backward_chain_local(haps_local, site_base, win, offsets, end, gperm, a, c):
    """backward_chain() reading alleles from a window-sliced int16 (K, span) array anchored at site_base."""
    out, _, scale = _backward_chain_impl(
        haps_local, site_base, win, offsets, end, np.empty((0, 0)), gperm, a, c, np.bool_(False)
    )
    return out, scale


_backward_chain_local_kernel = backward_chain_local


def backward_chain_local(haps_local, site_base, win, offsets, end, gperm, a, c):
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _backward_chain_local_kernel(haps_local, site_base, _ro_win(win), ro_view(offsets), end, gperm, a, c)


backward_chain_local.__doc__ = _backward_chain_local_kernel.__doc__
backward_chain_local.kernel_declaration = _backward_chain_local_kernel.kernel_declaration  # type: ignore[attr-defined]
backward_chain_local.overloads = _backward_chain_local_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=(), cache=True, parallel=True, nogil=True)
def _update_messages_impl(haps, win, offsets, changed, fwd, bwd, fcnt, bcnt, fscale, bscale, backward_known, s0, s1, use_lex):
    """Shared plain/lex incremental message update over samples ``[s0, s1)``."""
    founders = np.int64(len(haps))
    first, second = unordered_pairs(founders)
    states = len(first)
    bounds = segments(offsets, states, capacity(win))
    fwd_flag = np.bool_(False)
    bwd_flag = np.bool_(True)
    # dirty[s - s0]: sample s's message at the current segment boundary changed.
    dirty = np.zeros(s1 - s0, np.bool_)
    for t in range(len(bounds) - 1):
        b0, b1 = bounds[t], bounds[t + 1]
        if not (dirty.any() or changed[b0:b1].any()):
            continue
        lo = offsets[b0]
        cover(win, lo, offsets[b1], s0, s1, fwd_flag)
        dos = pair_dosages(haps, first, second, lo, offsets[b1])
        for s in prange(s0, s1):
            _update_fwd_sample(
                np.int64(s), s0, founders, states, b0, b1, lo, dos, win, offsets, changed, dirty, fwd, fcnt, fscale, use_lex
            )
    if not backward_known:
        zero = np.int64(0)
        for t in range(len(bounds) - 2, -1, -1):
            b0, b1 = bounds[t], bounds[t + 1]
            lo = offsets[b0]
            cover(win, lo, offsets[b1], s0, s1, bwd_flag)
            dos = pair_dosages(haps, first, second, lo, offsets[b1])
            for s in prange(s0, s1):
                _bwd_stretch_sample(
                    np.int64(s), founders, b0, b1, zero, lo, dos, win, offsets, bwd, bcnt, bscale, use_lex
                )
        return
    dirty[:] = False
    for t in range(len(bounds) - 2, -1, -1):
        b0, b1 = bounds[t], bounds[t + 1]
        if not (dirty.any() or changed[b0:b1].any()):
            continue
        lo = offsets[b0]
        cover(win, lo, offsets[b1], s0, s1, bwd_flag)
        dos = pair_dosages(haps, first, second, lo, offsets[b1])
        for s in prange(s0, s1):
            _update_bwd_sample(
                np.int64(s), s0, founders, states, b0, b1, lo, dos, win, offsets, changed, dirty, bwd, bcnt, bscale,
                backward_known, use_lex,
            )


@kernel(overloads=overloads_for(__name__, "update_messages"), cache=True, nogil=True)
def update_messages(haps, win, offsets, changed, fwd, bwd, fscale, bscale, backward_known, s0, s1):
    """messages() of the current panel (haps) for the samples [s0, s1), in place on those of an
    earlier panel whose alleles differ only on the blocks where changed[b]: fwd, fscale always,
    bwd, bscale when backward_known (otherwise every block is computed into them; bwd[B] must
    hold zeros).

    Bitwise messages() of the current panel. Only the segments it recomputes are covered."""
    empty = np.empty((0, 0, 0))
    _update_messages_impl(
        haps, win, offsets, changed, fwd, bwd, empty, empty, fscale, bscale, backward_known, s0, s1, np.bool_(False)
    )


_update_messages_kernel = update_messages


def update_messages(haps, win, offsets, changed, fwd, bwd, fscale, bscale, backward_known, s0, s1):
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _update_messages_kernel(
        haps, _ro_win(win), ro_view(offsets), changed, fwd, bwd, fscale, bscale, backward_known, s0, s1
    )


update_messages.__doc__ = _update_messages_kernel.__doc__
update_messages.kernel_declaration = _update_messages_kernel.kernel_declaration  # type: ignore[attr-defined]
update_messages.overloads = _update_messages_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "update_messages_lex"), cache=True, nogil=True)
def update_messages_lex(haps, win, offsets, changed, fwd, bwd, fcnt, bcnt, fscale, bscale, backward_known, s0, s1):
    """update_messages() for messages_lex(): the messages and their switch costs (a run ends where
    both equal the earlier ones), samples [s0, s1). Bitwise messages_lex() of the current panel."""
    _update_messages_impl(
        haps, win, offsets, changed, fwd, bwd, fcnt, bcnt, fscale, bscale, backward_known, s0, s1, np.bool_(True)
    )


_update_messages_lex_kernel = update_messages_lex


def update_messages_lex(haps, win, offsets, changed, fwd, bwd, fcnt, bcnt, fscale, bscale, backward_known, s0, s1):
    """Python boundary normalising ``win`` and ``offsets`` to zero-copy read-only views."""
    return _update_messages_lex_kernel(
        haps, _ro_win(win), ro_view(offsets), changed, fwd, bwd, fcnt, bcnt, fscale, bscale, backward_known, s0, s1
    )


update_messages_lex.__doc__ = _update_messages_lex_kernel.__doc__
update_messages_lex.kernel_declaration = _update_messages_lex_kernel.kernel_declaration  # type: ignore[attr-defined]
update_messages_lex.overloads = _update_messages_lex_kernel.overloads  # type: ignore[attr-defined]


__all__ = [
    "segments",
    "messages",
    "messages_lex",
    "advance",
    "advance_lex",
    "forward_boundaries",
    "forward_boundaries_local",
    "forward_boundaries_lex",
    "backward_chain",
    "backward_chain_local",
    "backward_chain_lex",
    "boundary_costs",
    "clamp_reverse",
    "clamp_reverse_lex",
    "update_messages",
    "update_messages_lex",
]
