"""Row geometry of the count rule: private cells, nearest rows, shadows and novelty.

A panel is a K x B matrix of rows (one local row per founder and block). A cell (block, row) is
*private* to a founder when no other founder of the panel uses that row at that block. The
shadow X+^sigma of a decided founder f replaces each of f's cells that the smaller panel does not
use by the row the smaller panel uses at that block nearest to it (Hamming distance over sites
called in both rows). Equally nearest rows form a complete factored shadow domain; the count
callers evaluate or explicitly flag that domain. The scalar helper chooses a representative
for scalar diagnostic queries. A founder without a private cell is a pure mosaic
of the others: its sequence part q is exactly zero.

Distances use the same eligible cells as the graded likelihood. Expected mismatch
uses the stored posterior probabilities at those cells. A path close to another owns the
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

from ..prepared import scoring_alleles

# Per-RowGeometry LRU caps so arbitrary cover subsets never retain O(B R_b 2^{R_b}) memory.
_NEAREST_CACHE_ENTRIES = 4096
_NEAREST_CACHE_SLOTS = 1_048_576
_DISTANCE_CACHE_SLOTS = 1_048_576
_MAX_DISTANCE_CELLS = 16 << 20
# Laplace smoothing prior (Beta(alpha, alpha) at alpha = 0.5): yields smooth distance 0.5 at
# zero overlap (eliminating the overlap == 0 -> n_sites + 1 cliff; D06-27) and prefers 99/100
# matches over 1/1 matches while preserving exact REF/ALT and mirror symmetry.
_LAPLACE_ALPHA = 0.5
# Tie tolerance on continuous Laplace distances in nearest_options (well above ULP drift,
# far below any 1-site or allele-probability difference).
_DISTANCE_TIE_REL = 1e-12
# Distinct nearest-row questions one batch may record for a probability replay, over all of its searches
# (NearestLog; hierarchy.batch.run_batch shares the budget). Saved level-one and level-two batches ask 51 to 94.
# A batch past the cap records nothing reusable and is recomputed in full on its next visit.
NEAREST_LOG_ENTRIES = 4_096
# Upper bytes of one recorded question held by a NearestLog: its dict slot, key and three tuples (400), and one
# pointer per covered and per answered row (16 a row).
_NEAREST_LOG_ENTRY_BYTES = 400
_NEAREST_LOG_ROW_BYTES = 16


def nearest_log_bytes(rows: int) -> int:
    """Upper bytes of a batch's nearest-row logs at ``rows`` founders a block (hierarchy.costs.batch_memory_bytes)."""
    return NEAREST_LOG_ENTRIES * (_NEAREST_LOG_ENTRY_BYTES + _NEAREST_LOG_ROW_BYTES * max(1, int(rows)))


class NearestLog:
    """Every distinct ``nearest_options(block, row, covered)`` question a search asked, with its full tied answer.

    The stored ALT probabilities of a batch enter its join through two readers only: the graded calls
    (prepared.scoring_alleles, discrete) and these answers. A search is a deterministic function of its other inputs
    and of the answers it receives, so a batch whose other inputs and grades are unchanged repeats the recorded
    search exactly when its new probabilities give every recorded question the recorded answer (``agrees``): by
    induction over the questions in the order one thread asks them, the first question is the same, its answer is
    the same, hence so is everything computed up to the next question. The distances themselves are read nowhere
    else. Thread-safe; bounded by ``limit`` distinct questions (``overflow`` then withdraws the log).
    """

    __slots__ = ("limit", "entries", "overflow", "_lock")

    def __init__(self, limit: int = NEAREST_LOG_ENTRIES) -> None:
        self.limit = max(0, int(limit))
        self.entries: dict[tuple[int, int, tuple[int, ...]], tuple[int, ...]] = {}
        self.overflow = False
        self._lock = threading.Lock()

    def record(self, key: tuple[int, int, tuple[int, ...]], found: tuple[int, ...]) -> None:
        with self._lock:
            if key in self.entries:
                return
            if len(self.entries) >= self.limit:
                self.overflow = True
                return
            self.entries[key] = found

    def encode(self) -> dict[str, np.ndarray]:
        """The log as flat integer arrays in sorted question order (a record payload)."""
        with self._lock:
            items = sorted(self.entries.items())
        covered_sizes = np.fromiter((len(key[2]) for key, _ in items), dtype=np.int64, count=len(items))
        found_sizes = np.fromiter((len(found) for _, found in items), dtype=np.int64, count=len(items))
        return dict(
            questions=len(items),
            block=np.fromiter((key[0] for key, _ in items), dtype=np.int32, count=len(items)),
            row=np.fromiter((key[1] for key, _ in items), dtype=np.int32, count=len(items)),
            covered_stop=np.cumsum(covered_sizes),
            covered=np.fromiter(
                (r for key, _ in items for r in key[2]), dtype=np.int32, count=int(covered_sizes.sum())
            ),
            found_stop=np.cumsum(found_sizes),
            found=np.fromiter((r for _, found in items for r in found), dtype=np.int32, count=int(found_sizes.sum())),
        )


def nearest_log_agrees(geometry: RowGeometry, encoded) -> bool:
    """Whether ``geometry`` gives every question of an encoded NearestLog its recorded answer (all tied rows).

    A question outside the geometry (another block count or row count) disagrees, and so does a log that is not
    whole: its stated question count, its per-question arrays and the ends of its row lists must all correspond.
    A log of no questions agrees with every geometry (its search read no probability beyond the grades). Cost: one
    distance row per distinct (block, row), O(rows x sites) each, plus the covered rows of every question.
    """
    blocks = np.asarray(encoded["block"]).tolist()
    rows = np.asarray(encoded["row"]).tolist()
    covered_stop = np.asarray(encoded["covered_stop"]).tolist()
    found_stop = np.asarray(encoded["found_stop"]).tolist()
    covered = np.asarray(encoded["covered"]).tolist()
    found = np.asarray(encoded["found"]).tolist()
    questions = encoded.get("questions")
    if questions is None or not int(questions) == len(blocks) == len(rows) == len(covered_stop) == len(found_stop):
        return False
    if (covered_stop[-1] if covered_stop else 0) != len(covered):
        return False
    if (found_stop[-1] if found_stop else 0) != len(found):
        return False
    sizes = [calls.shape[0] for calls in geometry.calls]
    c0 = f0 = 0
    for block, row, c1, f1 in zip(blocks, rows, covered_stop, found_stop, strict=True):
        question = tuple(covered[c0:c1])
        answer = tuple(found[f0:f1])
        c0, f0 = c1, f1
        if not 0 <= block < len(sizes) or not 0 <= row < sizes[block] or not question or not answer:
            return False
        if min(question) < 0 or max(question) >= sizes[block]:
            return False
        if geometry.nearest_options(block, row, question) != answer:
            return False
    return True


def _laplace_distances(
    target: np.ndarray,
    candidates: np.ndarray,
    target_prob: np.ndarray | None = None,
    candidate_probs: np.ndarray | None = None,
) -> np.ndarray:
    """float64[n_rows] Laplace-regularised expected allele mismatch rates over jointly called sites (D06-27).

    ``d(t, c) = (sum_{both} [p_t (1 - p_c) + (1 - p_t) p_c] + alpha) / (overlap + 2 * alpha)`` with
    ``alpha = 0.5``. Continuous in soft allele probabilities and overlap, strictly REF/ALT and
    chromosome-mirror invariant, and smoothly bounded in ``(0, 1)`` (``0.5`` when ``overlap == 0``).
    """
    n_rows, n_sites = candidates.shape
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)
    use_probs = target_prob is not None and candidate_probs is not None
    if candidates.size <= _MAX_DISTANCE_CELLS:
        both = (target >= 0)[None, :] & (candidates >= 0)
        overlap = both.sum(axis=1, dtype=np.int64).astype(np.float64)
        if use_probs:
            tp = np.clip(np.asarray(target_prob, dtype=np.float64), 0.0, 1.0)
            cp = np.clip(np.asarray(candidate_probs, dtype=np.float64), 0.0, 1.0)
            mismatch = np.where(both, tp[None, :] * (1.0 - cp) + (1.0 - tp[None, :]) * cp, 0.0).sum(
                axis=1, dtype=np.float64
            )
        else:
            mismatch = ((candidates != target[None, :]) & both).sum(axis=1, dtype=np.int64).astype(np.float64)
        return (mismatch + _LAPLACE_ALPHA) / (overlap + 2.0 * _LAPLACE_ALPHA)
    # Stream across sites in bounded chunks so large L3/L4 blocks never allocate O(K * L) buffers.
    chunk = max(1, _MAX_DISTANCE_CELLS // max(1, n_rows))
    mismatch = np.zeros(n_rows, dtype=np.float64)
    overlap = np.zeros(n_rows, dtype=np.float64)
    for start in range(0, n_sites, chunk):
        stop = min(n_sites, start + chunk)
        t_seg = target[start:stop]
        c_seg = candidates[:, start:stop]
        both = (t_seg >= 0)[None, :] & (c_seg >= 0)
        overlap += both.sum(axis=1, dtype=np.int64)
        if use_probs:
            tp = np.clip(np.asarray(target_prob[start:stop], dtype=np.float64), 0.0, 1.0)
            cp = np.clip(np.asarray(candidate_probs[:, start:stop], dtype=np.float64), 0.0, 1.0)
            mismatch += np.where(both, tp[None, :] * (1.0 - cp) + (1.0 - tp[None, :]) * cp, 0.0).sum(
                axis=1, dtype=np.float64
            )
        else:
            mismatch += ((c_seg != t_seg[None, :]) & both).sum(axis=1, dtype=np.int64)
    return (mismatch + _LAPLACE_ALPHA) / (overlap + 2.0 * _LAPLACE_ALPHA)


def _usable_alt_probability(block_calls: np.ndarray, prob: np.ndarray | None) -> np.ndarray | None:
    """Return float64 ``alt_probability`` iff shape matches and it is not a placeholder all-0.5 array (m5b)."""
    if prob is None:
        return None
    arr = np.asarray(prob, dtype=np.float64)
    if arr.shape != block_calls.shape or not arr.size:
        return None
    n_rows, n_sites = block_calls.shape
    chunk = max(1, _MAX_DISTANCE_CELLS // max(1, n_rows))
    for start in range(0, n_sites, chunk):
        stop = min(n_sites, start + chunk)
        seg_c = block_calls[:, start:stop] >= 0
        if np.any(seg_c) and np.any(np.abs(arr[:, start:stop][seg_c] - 0.5) > 1e-12):
            return arr
    return None


class RowGeometry:
    """Called-site distances between the rows of a batch's blocks (computed lazily, cached).

    ``calls``: per block, int8[K_b, L_b] alleles of its rows (-1 = no call).
    ``alt_probabilities``: optional per-block float64[K_b, L_b] posterior P(ALT) on called sites.
    nearest_options(b, r, covered) returns every covered row tied for minimum Laplace-regularised
    expected allele distance over jointly called sites.
    """

    def __init__(
        self,
        calls: Sequence[np.ndarray],
        *,
        alt_probabilities: Sequence[np.ndarray | None] | None = None,
        reverse: bool = False,
        log: NearestLog | None = None,
    ):
        self.reverse = reverse
        # The join's record of the questions this geometry answers (None: nothing is recorded).
        self.log = log
        self.calls = [np.asarray(value, dtype=np.int8) for value in calls]
        if alt_probabilities is None:
            self.alt_probabilities: list[np.ndarray | None] = [None] * len(self.calls)
        else:
            self.alt_probabilities = [
                _usable_alt_probability(block_calls, prob)
                for block_calls, prob in zip(self.calls, alt_probabilities, strict=True)
            ]
        self._lock = threading.Lock()
        self._nearest_options: OrderedDict[tuple[int, int, tuple[int, ...]], tuple[int, ...]] = OrderedDict()
        self._nearest_slots = 0
        self._row_distances: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._distance_slots = 0
        self._stream_key: str | None = None

    def stream_key(self) -> str:
        """Content key of this span (diagnostic metadata; no longer seeds count-rule intervals; D06-41): a digest of
        its layout (per site: the block's rows and sites, and how many rows call it). Reading the chromosome from its
        other end, shifting its coordinates or exchanging REF and ALT at any site leaves it unchanged."""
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
    def from_panels(cls, panels, *, reverse: bool = False, log: NearestLog | None = None) -> RowGeometry:
        """Geometry over scoring eligibility and stored ``alt_probability`` posteriors
        (prepared panels for founder refinement, a batch's materialised components for the join)."""
        return cls(
            [scoring_alleles(panel) for panel in panels],
            alt_probabilities=[getattr(panel, "alt_probability", None) for panel in panels],
            reverse=reverse,
            log=log,
        )

    def nearest_options(self, block, row, covered):
        """All equally nearest rows (within float tie tolerance), cached in a bounded thread-safe LRU."""
        if not covered:
            return ()
        block_i, row_i = int(block), int(row)
        cov_key = covered if isinstance(covered, tuple) else tuple(int(c) for c in covered)
        key = (block_i, row_i, cov_key)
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
        block_probs = self.alt_probabilities[block_i]
        n_rows, _ = block_calls.shape
        cov_arr = np.asarray(cov_key, dtype=np.intp)
        if n_rows <= _DISTANCE_CACHE_SLOTS:
            # Blocks up to 2048 rows compute the full row once in a single vectorized pass
            # (smooth across the old 512 -> 513 cliff); larger blocks lazily populate only
            # requested candidate columns into a compact float64[n_rows] array bounded by
            # _DISTANCE_CACHE_SLOTS.
            if dist_row is None:
                if n_rows <= 2048:
                    t_prob = None if block_probs is None else block_probs[row_i]
                    computed_full = _laplace_distances(block_calls[row_i], block_calls, t_prob, block_probs)
                    with self._lock:
                        existing = self._row_distances.get(rkey)
                        if existing is not None:
                            self._row_distances.move_to_end(rkey)
                            dist_row = existing
                        else:
                            dist_row = np.asarray(computed_full, dtype=np.float64)
                            self._row_distances[rkey] = dist_row
                            self._distance_slots += n_rows
                            while self._distance_slots > _DISTANCE_CACHE_SLOTS and len(self._row_distances) > 1:
                                _, evicted = self._row_distances.popitem(last=False)
                                self._distance_slots -= int(evicted.size)
                else:
                    with self._lock:
                        dist_row = self._row_distances.get(rkey)
                        if dist_row is None:
                            dist_row = np.full(n_rows, np.nan, dtype=np.float64)
                            self._row_distances[rkey] = dist_row
                            self._distance_slots += n_rows
                            while self._distance_slots > _DISTANCE_CACHE_SLOTS and len(self._row_distances) > 1:
                                _, evicted = self._row_distances.popitem(last=False)
                                self._distance_slots -= int(evicted.size)
                        else:
                            self._row_distances.move_to_end(rkey)
            with self._lock:
                vals = dist_row[cov_arr].copy()
            missing_mask = np.isnan(vals)
            if np.any(missing_mask):
                miss_idx = cov_arr[missing_mask]
                if miss_idx.size > 1:
                    miss_unique, inv = np.unique(miss_idx, return_inverse=True)
                else:
                    miss_unique = miss_idx
                    inv = None
                t_prob = None if block_probs is None else block_probs[row_i]
                c_probs = None if block_probs is None else block_probs[miss_unique]
                computed = _laplace_distances(block_calls[row_i], block_calls[miss_unique], t_prob, c_probs)
                # Populate vals locally so an intervening LRU eviction + NaN re-insertion of rkey
                # can never overwrite non-missing entries in vals with NaN.
                vals[missing_mask] = computed if inv is None else computed[inv]
                with self._lock:
                    live = self._row_distances.get(rkey)
                    if live is not None:
                        self._row_distances.move_to_end(rkey)
                        live[cov_arr] = vals
                    else:
                        dist_row[cov_arr] = vals
            best = float(vals.min())
            tol = _DISTANCE_TIE_REL * max(1.0, abs(best))
            found = tuple(int(cov_key[i]) for i in np.flatnonzero(vals <= best + tol))
        else:
            t_prob = None if block_probs is None else block_probs[row_i]
            c_probs = None if block_probs is None else block_probs[cov_arr]
            distance = _laplace_distances(block_calls[row_i], block_calls[cov_arr], t_prob, c_probs)
            best = float(distance.min())
            tol = _DISTANCE_TIE_REL * max(1.0, abs(best))
            found = tuple(int(cov_key[i]) for i in np.flatnonzero(distance <= best + tol))

        entry_slots = len(cov_key) + len(found)
        if entry_slots <= _NEAREST_CACHE_SLOTS:
            with self._lock:
                if key in self._nearest_options:
                    self._nearest_options.move_to_end(key)
                else:
                    self._nearest_options[key] = found
                    self._nearest_slots += entry_slots
                    while (
                        len(self._nearest_options) > _NEAREST_CACHE_ENTRIES
                        or self._nearest_slots > _NEAREST_CACHE_SLOTS
                    ) and len(self._nearest_options) > 1:
                        old_k, old_v = self._nearest_options.popitem(last=False)
                        self._nearest_slots -= len(old_k[2]) + len(old_v)
        if self.log is not None:
            # Every answer leaves through this line or the cache above, and a cached answer was recorded when it
            # was computed (the log keeps it after the LRU evicts it).
            self.log.record((block_i, row_i, tuple(int(candidate) for candidate in cov_key)), found)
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


__all__ = [
    "NEAREST_LOG_ENTRIES",
    "NearestLog",
    "nearest_log_agrees",
    "nearest_log_bytes",
    "RowGeometry",
    "covered_rows",
    "private_mask",
    "novel_paths",
    "has_novelty",
    "shadow_choices",
]
