"""Row geometry of the count rule: private cells, nearest rows, shadows and novelty.

A panel is a K x B matrix of rows (one local row per founder and block). A cell (block, row) is
*private* to a founder when no other founder of the panel uses that row at that block. The
shadow X+^sigma of a decided founder f replaces each of f's cells that the smaller panel does not
use by the row the smaller panel uses at that block nearest to it (Hamming distance over sites
called in both rows). Equally nearest rows form a complete factored shadow domain; the count
callers evaluate or explicitly flag that domain. The scalar helper chooses a representative
for scalar diagnostic queries. A founder without a private cell is a pure mosaic
of the others: its sequence part q is exactly zero.

Distances are measured on the pre-fill inference calls, the calls every likelihood of the join and
of founder refinement reads (-1 at a completion fill and at every not-kept site). A completion fill
is a published call that no likelihood sees, so it never makes two rows differ or agree here: the
nearest rows and shadows see exactly the alleles the scores they feed see. A path close to another owns the
sequence of its private cells; the count rule's sequence test prices it (a near-duplicate's few differing sites
must pay a founder's whole path code), so no near-identity rate is declared.

Owns: row distances, nearest shadows and completeness accounting.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj32.
Invariant: evaluated completeness is distinct from fitting the enumeration budget.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np

# Per-RowGeometry LRU caps so arbitrary cover subsets never retain O(B R_b 2^{R_b}) memory.
_NEAREST_CACHE_ENTRIES = 4096
_DISTANCE_CACHE_SLOTS = 1_048_576
_MAX_DISTANCE_ROWS = 512
_MAX_DISTANCE_CELLS = 16 << 20


def _hamming_distances(target: np.ndarray, candidates: np.ndarray, no_overlap: int) -> np.ndarray:
    n_rows, n_sites = candidates.shape
    if n_rows == 0:
        return np.empty(0, dtype=np.int64)
    if candidates.size <= _MAX_DISTANCE_CELLS:
        both = (target >= 0)[None, :] & (candidates >= 0)
        distance = ((candidates != target[None, :]) & both).sum(axis=1, dtype=np.int64)
        distance[both.sum(axis=1, dtype=np.int64) == 0] = no_overlap
        return distance
    # Stream across sites in bounded chunks so large L3/L4 blocks never allocate O(K * L) bool buffers.
    chunk = max(1, _MAX_DISTANCE_CELLS // max(1, n_rows))
    distance = np.zeros(n_rows, dtype=np.int64)
    overlap = np.zeros(n_rows, dtype=np.int64)
    for start in range(0, n_sites, chunk):
        stop = min(n_sites, start + chunk)
        t_seg = target[start:stop]
        c_seg = candidates[:, start:stop]
        both = (t_seg >= 0)[None, :] & (c_seg >= 0)
        distance += ((c_seg != t_seg[None, :]) & both).sum(axis=1, dtype=np.int64)
        overlap += both.sum(axis=1, dtype=np.int64)
    distance[overlap == 0] = no_overlap
    return distance


class RowGeometry:
    """Called-site distances between the rows of a batch's blocks (computed lazily, cached).

    ``calls``: per block, int8[K_b, L_b] alleles of its rows (-1 = no call).
    nearest(b, r, covered): sigma_b(r), the covered row nearest to r (Hamming over sites called in
    both; ties to the lowest row, or highest under reversal).
    """

    def __init__(self, calls: Sequence[np.ndarray], *, reverse: bool = False):
        self.reverse = reverse
        self.calls = [np.asarray(value, dtype=np.int8) for value in calls]
        self._lock = threading.Lock()
        self._nearest_options: OrderedDict[tuple[int, int, tuple[int, ...]], tuple[int, ...]] = OrderedDict()
        self._row_distances: OrderedDict[tuple[int, int], tuple[int, ...]] = OrderedDict()
        self._distance_slots = 0
        self._stream_key: str | None = None

    def stream_key(self) -> str:
        """Content key of this span for the count bootstrap: a digest of its layout (per site: the block's rows and
        sites, and how many rows call it). Reading the chromosome from its other end, shifting its coordinates or
        exchanging REF and ALT at any site leaves it unchanged, so none of them changes a decision's draws."""
        if self._stream_key is None:
            layout = np.vstack([np.empty((0, 3), np.int64), *(
                np.column_stack((
                    np.full(calls.shape[1], calls.shape[0]), np.full(calls.shape[1], calls.shape[1]),
                    np.count_nonzero(calls >= 0, axis=0),
                )).astype(np.int64) for calls in self.calls
            )])
            mirrored = layout[::-1]
            differs = np.argwhere(layout != mirrored)
            if len(differs) and mirrored[tuple(differs[0])] < layout[tuple(differs[0])]:
                layout = mirrored
            self._stream_key = hashlib.sha256(np.ascontiguousarray(layout).tobytes()).hexdigest()[:16]
        return self._stream_key

    @classmethod
    def from_panels(cls, panels, *, reverse: bool = False) -> RowGeometry:
        """Geometry of a sequence of panels over their ``inference`` calls (prepared panels for
        founder refinement, a batch's materialised components for the join)."""
        return cls([panel.inference for panel in panels], reverse=reverse)

    def nearest(self, block: int, row: int, covered: tuple[int, ...]) -> int:
        options = self.nearest_options(block, row, covered)
        return options[-1] if self.reverse else options[0]

    def nearest_options(self, block, row, covered):
        """All equally nearest rows, cached in a bounded thread-safe LRU independently of convention."""
        if not covered:
            return ()
        block_i, row_i = int(block), int(row)
        key = (block_i, row_i, covered)
        rkey = (block_i, row_i)
        with self._lock:
            found = self._nearest_options.get(key)
            if found is not None:
                self._nearest_options.move_to_end(key)
                return found
            dist_row = self._row_distances.get(rkey)
            if dist_row is not None:
                self._row_distances.move_to_end(rkey)

        block_calls = self.calls[block_i]
        n_rows, n_sites = block_calls.shape
        no_overlap = n_sites + 1
        # Cached entry stores only an O(n_rows) tuple of ints; chunked _hamming_distances bounds transient RAM.
        if dist_row is None and n_rows <= _MAX_DISTANCE_ROWS:
            computed = tuple(_hamming_distances(block_calls[row_i], block_calls, no_overlap).tolist())
            with self._lock:
                existing = self._row_distances.get(rkey)
                if existing is not None:
                    self._row_distances.move_to_end(rkey)
                    dist_row = existing
                else:
                    self._row_distances[rkey] = computed
                    self._distance_slots += len(computed)
                    while self._distance_slots > _DISTANCE_CACHE_SLOTS and len(self._row_distances) > 1:
                        _, evicted = self._row_distances.popitem(last=False)
                        self._distance_slots -= len(evicted)
                    dist_row = computed

        if dist_row is not None:
            best = no_overlap
            winners: list[int] = []
            for candidate in covered:
                c_int = int(candidate)
                d = dist_row[c_int]
                if d < best:
                    best = d
                    winners = [c_int]
                elif d == best:
                    winners.append(c_int)
            found = tuple(winners)
        else:
            distance = _hamming_distances(block_calls[row_i], block_calls[list(covered)], no_overlap)
            best = int(distance.min())
            if best == no_overlap:
                found = tuple(int(c) for c in covered)
            else:
                found = tuple(int(covered[i]) for i in np.flatnonzero(distance == best))

        if len(covered) <= _MAX_DISTANCE_ROWS:
            with self._lock:
                if key in self._nearest_options:
                    self._nearest_options.move_to_end(key)
                else:
                    self._nearest_options[key] = found
                    if len(self._nearest_options) > _NEAREST_CACHE_ENTRIES:
                        self._nearest_options.popitem(last=False)
        return found


def covered_rows(rows) -> list[tuple[int, ...]]:
    """Per block, the sorted tuple of rows used by the panel (rows: int[K, B])."""
    rows = np.asarray(rows)
    return [tuple(sorted(set(int(r) for r in rows[:, b]))) for b in range(rows.shape[1])]


def private_mask(rows) -> np.ndarray:
    """bool[K, B]: private[i, b] iff path i is the only path using its row at block b (the paths using
    each cell counted by one comparison of all path pairs: O(K^2 B))."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 2 or rows.shape[0] == 0:
        return np.zeros(rows.shape, dtype=bool)
    return (rows[:, None, :] == rows[None, :, :]).sum(axis=1) == 1


def shadow_path(path, smaller_cover, geometry: RowGeometry):
    """f^sigma: f's cells not used by the smaller panel replaced by its nearest rows there.

    Returns (shadow path as a tuple, number of replaced cells).
    """
    result = list(path)
    lost = 0
    for b, row in enumerate(path):
        if row not in smaller_cover[b]:
            result[b] = geometry.nearest(b, int(row), smaller_cover[b])
            lost += 1
    return tuple(result), lost


def novel_paths(panel) -> np.ndarray:
    """novel[i]: path i owns sequence the other paths lack (a private cell). A path without one is a pure
    mosaic of the others (q = 0): never added, deleted first, never the result of a same-count move."""
    return private_mask(np.asarray(panel, dtype=np.int64)).any(axis=1)


def has_novelty(path, cover) -> bool:
    """A candidate path owns a cell the panel (``cover`` = its covered rows per block) lacks."""
    return any(row not in cover[b] for b, row in enumerate(path))


def shadow_choices(path, smaller_cover, geometry: RowGeometry):
    """Factored complete nearest-row shadow family, independent of tie traversal.

    Choices describe hypothetical count-test shadows, not additional inferred founders.
    Returning the factorization avoids constructing an exponential path Cartesian product.
    """
    choices = []
    lost = 0
    for block, row in enumerate(path):
        covered = smaller_cover[block]
        if row in covered:
            choices.append((int(row),))
            continue
        lost += 1
        choices.append(geometry.nearest_options(block, int(row), covered))
    return tuple(choices), lost


__all__ = ["RowGeometry", "covered_rows", "private_mask", "shadow_path", "novel_paths", "has_novelty", "shadow_choices"]
