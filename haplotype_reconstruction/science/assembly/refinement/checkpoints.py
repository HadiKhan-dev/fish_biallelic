"""Sparse block messages, reconstructed by the dense block-normalised recursion.

Owns bounded message reconstruction and two-segment view lifetimes; values equal the dense recurrence.
Method: docs/methods/founder_refinement.md#messages (RC07).

Large, wide message sets keep both ends and every CHECKPOINT_BLOCKS boundary,
plus per-block normalisers. Others retain every boundary and use the dense kernels.
Updates stop only at unchanged checkpoints (scores and switch costs). A reversed pass
reconstructs the clamped forward recursion, rather than a differently rounded
reverse backward recursion. Reader caches are private; checkpoints and start-panel alleles
are read-only until the next sweep, after all readers have finished.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel, ro_view

from ..prepared import ASSEMBLY_CODES
from . import messages as M
from .objective import (
    backward_sites,
    backward_sites_lex,
    forward_sites,
    forward_sites_lex,
    normalise,
    pair_dosages,
    unordered_pairs,
)
from .overloads import overloads_for
from .window import _ro_win, capacity, cover, stretch, stretch_back

# Fixed storage policy: sparse boundaries trade message storage for reconstruction work.
CHECKPOINT_BLOCKS = 16
# Two segments accommodate a junction and a proposal's other flank.
CACHE_SEGMENTS = 2
# Fixed byte budget for stored boundary messages (fwd + bwd, plus counts when guarded).
# Never scales with block count, so long modest-N components smoothly increase checkpoint stride.
MESSAGE_BYTES = 512 << 20
# Per-direction LRU cap for checkpointed proposal flanks (512 MiB across fwd + bwd),
# avoiding O(B N Q) full-boundary dict materialisation when step > 1.
FLANK_CACHE_BYTES = 256 << 20


def _populate_segment_cache(
    cache_dict: OrderedDict[int, np.ndarray],
    max_entries: int,
    source: tuple,
    idx: int,
) -> np.ndarray:
    """Read boundary ``idx`` via ``source`` and populate its reconstructed segment into a bounded LRU (F012)."""
    arr = read(source, idx)[0].copy()
    data, _, bounds, _, _, offsets, _, reverse, _, seg_cache, _, tags, _ = source
    n_bounds = len(bounds)
    total_b = len(offsets)
    if n_bounds < total_b and max_entries > 1:
        y = total_b - 1 - idx if reverse else idx
        t = min(n_bounds - 2, y // int(bounds[1]))
        a, c = int(bounds[t]), int(bounds[t + 1])
        n_slots = seg_cache.shape[0]
        slot = -1
        for s_i in range(n_slots):
            if int(tags[s_i]) == t:
                slot = s_i
                break
        if slot >= 0:
            span = c - a + 1
            if span <= max_entries:
                for off in range(span):
                    y_i = c - off if reverse else a + off
                    b_idx = total_b - 1 - y_i if reverse else y_i
                    if b_idx == idx:
                        continue
                    if b_idx not in cache_dict:
                        cache_dict[b_idx] = seg_cache[slot, off].copy()
                    else:
                        cache_dict.move_to_end(b_idx)
            else:
                # Cache a local window of neighbors around idx within max_entries - 1.
                cur_off = c - y if reverse else y - a
                half = (max_entries - 1) // 2
                lo_off = max(0, cur_off - half)
                hi_off = min(span, lo_off + max_entries - 1)
                lo_off = max(0, hi_off - (max_entries - 1))
                for off in range(lo_off, hi_off):
                    y_i = c - off if reverse else a + off
                    b_idx = total_b - 1 - y_i if reverse else y_i
                    if b_idx == idx:
                        continue
                    if b_idx not in cache_dict:
                        cache_dict[b_idx] = seg_cache[slot, off].copy()
                    else:
                        cache_dict.move_to_end(b_idx)
    cache_dict[idx] = arr
    cache_dict.move_to_end(idx)
    while len(cache_dict) > max_entries:
        cache_dict.popitem(last=False)
    return arr


class _LazyFlanks:
    """Thread-safe bounded-LRU boundary view over a checkpointed ``BoundaryMessages`` instance."""

    def __init__(self, messages: BoundaryMessages, *, max_bytes: int = FLANK_CACHE_BYTES) -> None:
        self._messages = messages
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        per_boundary = max(1, 8 * int(messages.shape[1]) * int(messages.shape[2]))
        self._max_entries = max(2, int(max_bytes) // per_boundary)
        self._source = None
        self.shape = messages.shape

    def __getitem__(self, index: int) -> np.ndarray:
        idx = int(index)
        if idx < 0:
            idx += self.shape[0]
        if idx < 0 or idx >= self.shape[0]:
            raise IndexError(index)
        with self._lock:
            cached = self._cache.get(idx)
            if cached is not None:
                self._cache.move_to_end(idx)
                return cached
            if self._source is None:
                self._source = self._messages.source(private_view=True)
            return _populate_segment_cache(self._cache, self._max_entries, self._source, idx)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._source = None


def boundaries(blocks, step=CHECKPOINT_BLOCKS):
    return np.asarray([*range(0, blocks, step), blocks], np.int64)


@kernel(overloads=(), cache=True, nogil=True)
def _update_stretch_sample(s, s0, b0, b1, lo, founders, forward, lex, dirty, edited, carry, carry_cnt, dos, win, offsets, scales):
    """Advance one sample's carried checkpoint message across blocks ``[b0, b1)``."""
    if not (dirty[s - s0] or edited):
        return
    row = carry[s - s0]
    cnt = carry_cnt[s - s0] if lex else carry_cnt[0]
    R, Rc, e = np.empty(founders), np.empty(founders if lex else 0), np.empty(ASSEMBLY_CODES)
    for j in range(b1 - b0):
        b = b0 + j if forward else b1 - 1 - j
        if forward:
            if lex:
                forward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
            else:
                forward_sites(row, dos, lo, win, s, offsets[b], offsets[b + 1], R, e)
        else:
            if lex:
                backward_sites_lex(row, cnt, dos, lo, win, s, offsets[b], offsets[b + 1], R, Rc, e)
            else:
                backward_sites(row, dos, lo, win, s, offsets[b], offsets[b + 1], R, e)
        scales[b, s] = normalise(row)


@kernel(overloads=overloads_for(__name__, "update"), cache=True, parallel=True, nogil=True)
def update(haps, win, offsets, bounds, changed, data, counts, scales, known, forward, lex, s0, s1):
    """Update one direction, comparing only checkpoint ends, over samples [s0, s1)."""
    founders = len(haps)
    first, second = unordered_pairs(founders)
    states = len(first)
    dirty = np.full(s1 - s0, not known, np.bool_)
    carry = np.empty((s1 - s0, states))
    carry_cnt = np.empty((s1 - s0, states)) if lex else np.empty((1, 1))
    n = len(bounds) - 1
    for step in range(n):
        t = step if forward else n - 1 - step
        a, c = bounds[t], bounds[t + 1]
        edited = changed[a:c].any()
        if not (edited or dirty.any()):
            continue
        source, target = (t, t + 1) if forward else (t + 1, t)
        for s in prange(s0, s1):
            if dirty[s - s0] or edited:
                carry[s - s0] = data[source, s]
                if lex:
                    carry_cnt[s - s0] = counts[source, s]
        edge = a if forward else c
        while edge < c if forward else edge > a:
            if forward:
                b0 = edge
                b1 = stretch(offsets, b0, c, min(capacity(win), M.DOSAGE_BYTES // max(1, states)))
            else:
                b1 = edge
                b0 = stretch_back(offsets, a, b1, min(capacity(win), M.DOSAGE_BYTES // max(1, states)))
            lo = offsets[b0]
            cover(win, lo, offsets[b1], s0, s1, np.bool_(not forward))
            dos = pair_dosages(haps, first, second, lo, offsets[b1])
            for s in prange(s0, s1):
                _update_stretch_sample(
                    np.int64(s), s0, b0, b1, lo, founders, forward, lex, dirty, edited, carry, carry_cnt, dos, win, offsets, scales
                )
            edge = b1 if forward else b0
        for s in prange(s0, s1):
            if not (dirty[s - s0] or edited):
                continue
            same = known
            for q in range(states):
                same = same and carry[s - s0, q] == data[target, s, q]
                data[target, s, q] = carry[s - s0, q]
                if lex:
                    same = same and carry_cnt[s - s0, q] == counts[target, s, q]
                    counts[target, s, q] = carry_cnt[s - s0, q]
            dirty[s - s0] = not same


_update_kernel = update


def update(haps, win, offsets, bounds, changed, data, counts, scales, known, forward, lex, s0, s1):
    """Update one direction, comparing only checkpoint ends, over samples [s0, s1)."""
    return _update_kernel(
        haps, _ro_win(win), ro_view(offsets), bounds, changed, data, counts, scales, known, forward, lex, s0, s1
    )


update.kernel_declaration = _update_kernel.kernel_declaration  # type: ignore[attr-defined]
update.overloads = _update_kernel.overloads  # type: ignore[attr-defined]


@kernel(overloads=overloads_for(__name__, "read"), cache=True, nogil=True)
def read(source, x):
    """One boundary from a private two-segment LRU cache. Views last until its slot is refilled."""
    data, counts, bounds, haps, win, offsets, forward, reverse, entering, cache, cc, tags, lex = source
    # Dense sources are already in pass order when not lazy-reversed; a lazy-reversed dense source
    # clamps a single boundary on demand into cache[0, 0] with zero full-array copy (F013).
    if len(bounds) == len(offsets):
        if not reverse:
            return data[x], counts[x] if lex else counts[0]
        y = len(offsets) - 1 - x
        n_slots = cache.shape[0]
        slot = -1
        for s_i in range(n_slots):
            if tags[s_i] == y:
                slot = s_i
                break
        if slot < 0:
            for s_i in range(n_slots):
                if tags[s_i] < 0:
                    slot = s_i
                    break
            if slot < 0:
                last_slot = tags[n_slots] if len(tags) > n_slots else np.int64(0)
                slot = (last_slot + 1) % n_slots
            M._clamp_reverse_one(
                data[y],
                counts[y] if lex else counts[0],
                entering[y],
                cache[slot, 0],
                cc[slot, 0] if lex else counts[0],
                lex,
            )
            tags[slot] = y
        if len(tags) > n_slots:
            tags[n_slots] = slot
        return cache[slot, 0], cc[slot, 0] if lex else counts[0]
    y = len(offsets) - 1 - x if reverse else x
    # boundaries() starts at zero with regular spacing until the short tail.
    # The inclusive terminal endpoint belongs to the last segment.
    t = min(len(bounds) - 2, y // bounds[1])
    a, c = bounds[t], bounds[t + 1]
    if not reverse and y == a:
        return data[t], counts[t] if lex else counts[0]
    if not reverse and y == c:
        return data[t + 1], counts[t + 1] if lex else counts[0]
    n_slots = cache.shape[0]
    slot = -1
    for s_i in range(n_slots):
        if tags[s_i] == t:
            slot = s_i
            break
    if slot < 0:
        for s_i in range(n_slots):
            if tags[s_i] < 0:
                slot = s_i
                break
        if slot < 0:
            last_slot = tags[n_slots] if len(tags) > n_slots else np.int64(0)
            slot = (last_slot + 1) % n_slots
        if forward:
            if lex:
                values, costs = M.forward_boundaries_lex(haps, win, offsets, data[t], counts[t], a, c)
            else:
                values = M.forward_boundaries(haps, win, offsets, data[t], a, c)
                costs = counts
            if reverse:
                if lex:
                    values, costs = M.clamp_reverse_lex(values, costs, entering[a : c + 1])
                else:
                    values = M.clamp_reverse(values, entering[a : c + 1])
        else:
            ident = np.arange(data.shape[2])
            if lex:
                values, costs, _ = M.backward_chain_lex(haps, win, offsets, data[t + 1], counts[t + 1], ident, a, c)
            else:
                values, _ = M.backward_chain(haps, win, offsets, data[t + 1], ident, a, c)
                costs = counts
        cache[slot, : c - a + 1] = values
        if lex:
            cc[slot, : c - a + 1] = costs
        tags[slot] = t
    if len(tags) > n_slots:
        tags[n_slots] = slot
    i = c - y if reverse else y - a
    return cache[slot, i], cc[slot, i] if lex else counts[0]


class BoundaryMessages:
    """Boundary indexing for proposals/polish; Numba acceptance reads source().

    Parallel proposal solves receive flank dictionaries, so they do not share a mutable
    reconstruction cache or allocate a streaming window per proposal worker.
    """

    def __init__(self, data, counts, bounds, haps, orientation, forward, reverse=False, entering=None):
        self.data, self.counts, self.bounds = data, counts, bounds
        self.haps, self.orientation, self.forward = haps, orientation, forward
        self.reverse, self.entering = reverse, entering
        self.shape = (orientation.blocks + 1, *data.shape[1:])
        self._source = None
        self._bcache: OrderedDict[int, np.ndarray] = OrderedDict()
        per_boundary = max(1, 8 * int(self.shape[1]) * int(self.shape[2]))
        self._bcache_max = max(2, FLANK_CACHE_BYTES // per_boundary)
        self.dense = len(bounds) == self.shape[0] and not reverse

    @property
    def nbytes(self):
        return self.data.nbytes

    def source(self, *, private_view: bool = False):
        samples, states = self.data.shape[1:]
        lex = self.counts is not None
        dense_raw = len(self.bounds) == self.shape[0]
        width = 1 if dense_raw else (int(np.max(np.diff(self.bounds))) + 1)
        if dense_raw and not self.reverse:
            shape = (1, 1, 1, 1)
            tag_len = 1
        elif dense_raw:
            shape = (CACHE_SEGMENTS, 1, samples, states)
            tag_len = CACHE_SEGMENTS + 1
        else:
            shape = (CACHE_SEGMENTS, width, samples, states)
            tag_len = CACHE_SEGMENTS + 1
        # On a reversed pass over checkpointed forward messages (COST_ORIENT ping-pong) or a
        # checkpointed forward pass (backward segment reconstruction vs forward pass walk),
        # give checkpoint reconstruction a segment-sized private streaming window so it never
        # thrashes the pass's leased streaming window.
        windows = self.orientation.workspace.windows
        if not dense_raw and (self.reverse or private_view) and not windows.resident and hasattr(windows, "private_view"):
            seg_sites = int(np.max(self.orientation.offsets[self.bounds[1:]] - self.orientation.offsets[self.bounds[:-1]]))
            win = windows.private_view(len(self.haps), self.orientation.reverse, capacity=seg_sites)
        else:
            win = self.orientation.window(len(self.haps))
        return (
            self.data,
            self.counts if lex else np.zeros((1, 1, 1)),
            self.bounds,
            self.haps,
            win,
            ro_view(self.orientation.offsets),
            self.forward,
            self.reverse,
            self.entering if self.entering is not None else np.zeros((1, 1)),
            np.empty(shape),
            np.empty(shape) if lex else np.empty((1, 1, 1, 1)),
            np.full(tag_len, -1, np.int64),
            lex,
        )

    def __getitem__(self, index):
        if self.dense:
            return self.data[index]
        if np.ndim(index):
            return np.asarray([self[int(i)] for i in index])
        idx = int(index)
        if idx < 0:
            idx += self.shape[0]
        if idx < 0 or idx >= self.shape[0]:
            raise IndexError(index)
        cached = self._bcache.get(idx)
        if cached is not None:
            self._bcache.move_to_end(idx)
            return cached.copy()
        if self._source is None:
            self._source = self.source()
        return _populate_segment_cache(self._bcache, self._bcache_max, self._source, idx).copy()

    def clear(self):
        self._source = None
        self._bcache.clear()

    def flanks(self, indices):
        if self.dense:
            return self.data
        result = {int(i): self[int(i)] for i in sorted(set(indices))}
        self.clear()
        return result

    def lazy_flanks(self, *, max_bytes: int = FLANK_CACHE_BYTES):
        """Return ``self.data`` when dense, else a thread-safe bounded-LRU ``_LazyFlanks`` view."""
        if self.dense:
            return self.data
        return _LazyFlanks(self, max_bytes=max_bytes)

    def reversed(self, entering, *, lazy: bool = False):
        if self.dense and not lazy:
            if self.counts is None:
                data, counts = M.clamp_reverse(self.data, entering), None
            else:
                data, counts = M.clamp_reverse_lex(self.data, self.counts, entering)
            return BoundaryMessages(data, counts, self.bounds, self.haps, self.orientation, False)
        return BoundaryMessages(
            self.data, self.counts, self.bounds, self.haps, self.orientation, True, reverse=True, entering=entering
        )


def allocate(founders, blocks, samples, lex, haps, orientation, step):
    bounds = boundaries(blocks, step)
    shape = (len(bounds), samples, founders * (founders + 1) // 2)
    fc, bc = (np.zeros(shape), np.zeros(shape)) if lex else (None, None)
    fwd = BoundaryMessages(np.zeros(shape), fc, bounds, haps, orientation, True)
    bwd = BoundaryMessages(np.zeros(shape), bc, bounds, haps, orientation, False)
    return fwd, bwd, fc, bc, np.zeros((blocks, samples)), np.zeros((blocks, samples))


__all__ = ["boundaries", "update", "read", "BoundaryMessages", "allocate"]


def stride(founders, blocks, samples, guarded):
    blocks = int(blocks)
    if blocks <= 1:
        return 1
    arrays = 4 if guarded else 2
    per_boundary = arrays * 8 * int(samples) * (int(founders) * (int(founders) + 1) // 2)
    if per_boundary <= 0:
        return 1
    dense_bytes = (blocks + 1) * per_boundary
    if dense_bytes <= MESSAGE_BYTES:
        return 1
    max_checks = MESSAGE_BYTES // per_boundary
    if max_checks >= 2:
        needed = (blocks + max_checks - 2) // (max_checks - 1)
    else:
        needed = blocks
    # Cap stride at O(sqrt(B)) so stored checkpoints and CACHE_SEGMENTS reconstruction caches stay balanced.
    cap = max(2, math.isqrt(blocks))
    return min(blocks, cap, max(2, needed))
