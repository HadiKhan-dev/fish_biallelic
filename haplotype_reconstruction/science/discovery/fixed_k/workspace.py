"""Evidence-only tables of one block's fixed-K model (Option 4B Morgan HMM bins + byte chunks) and fit caches.

Everything here depends on the block's evidence, genetic-map intervals and model settings only,
never on a panel, so one workspace serves every fit of a block search (thousands of starts).
Missing cells (no depth) contribute nothing: zero log emissions, zero unknown-copy cost, and a
sample without any observed site is forced to the unknown-unknown state.

Per-site costs of a sample s at site l, GL the block's mixed likelihoods (the run's outlier rate
against the cohort law, science.shared.observation, so every GL is positive and no floor applies),
(q0, q1, q2) the cell's leave-one-out cohort genotype shares and f = q2 + q1 / 2 their ALT allele
frequency (the unexplained copy's law, science.shared.misfit):
* genotype g: -log GL[s, l, g] (``log_probs`` holds the logarithm);
* both copies unknown: -log((q0 GL[0] + q2 GL[2]) + q1 GL[1]) (``cost_ww``);
* one known copy with allele h and one unknown copy: -log((1 - f) GL[h] + f GL[h + 1]).
An unknown copy also pays its prior odds against a row once, where a state holding it begins
(``unknown_entry``).

Option 4B decouples scientific switching resolution from pattern-table storage:
* Scientific HMM bins ``[bin_starts[b], bin_stops[b])`` depend purely on the genetic map
  (``Delta M <= model.max_bin_morgans`` = 0.00025 M = 0.025 cM), with exact per-edge 1-homologue
  switch penalties ``PATH_DIVISOR * switch_cost(rho_e, K + 1)`` (and 2x for simultaneous
  2-homologue switches).
* Inside each HMM bin, execution-only chunks ``[chunk_starts[c], chunk_stops[c])`` of width
  ``w_c <= model.pattern_chunk_sites <= 8`` index jagged ``uint8`` ``PatternTables`` (at most
  256 slots per chunk), with a zero-build ``all_unit`` (``w_c == 1``) fast path and a direct
  ``one_chunk_per_bin`` (``n_chunks == n_bins``) fast path.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict

import numpy as np
from numba import prange

from ....core.concurrency import ThreadSource, thread_count
from ....core.kernels import kernel
from ....core.ties import BlockQuanta, block_scale, fixed_policy
from ...shared.copying import switch_cost
from ...shared.misfit import cohort_law
from ...shared.parameters import PATH_DIVISOR
from ..blocks import chunk_layout, edge_penalties, hmm_bin_layout
from ..panel import lexicographic_row_order
from ..parameters import FixedKModelParameters
from .assign import _ASSIGN_KEEP_BYTES, _ASSIGN_TILE

# Cache bounds by entry count and cumulative payload bytes across assignments, transitions, and fits.
FIT_CACHE_ENTRIES = 4096
TRANSITION_CACHE_ENTRIES = 16384
FIXED_POINT_CACHE_ENTRIES = 4 * FIT_CACHE_ENTRIES
WORKSPACE_CACHE_BYTES = 128 * 1024 * 1024
# Initial pattern slots per chunk of the lazily filled tables (doubled on demand).
_PATTERN_INITIAL_SLOTS = 32

_EMPTY_TABLE = np.zeros((1, 1), dtype=np.float64)


def _arr_bytes(obj) -> int:
    return int(obj.nbytes) if obj is not None and hasattr(obj, "nbytes") else 0


def _bin_rle_bytes(rle) -> int:
    if rle is None:
        return 0
    if not hasattr(rle, "bin_starts"):
        return _arr_bytes(rle)
    return (
        _arr_bytes(rle.bin_starts)
        + _arr_bytes(rle.bin_stops)
        + _arr_bytes(rle.seg_offsets)
        + _arr_bytes(rle.seg_bstart)
        + _arr_bytes(rle.seg_bstop)
        + _arr_bytes(rle.seg_a)
        + _arr_bytes(rle.seg_b)
        + _arr_bytes(rle.seg_cat)
        + _arr_bytes(rle.tie_offsets)
        + _arr_bytes(rle.tie_states)
        + _arr_bytes(rle.unknown_float)
        + 256
    )


def _key_bytes(key) -> int:
    if isinstance(key, tuple) and key and isinstance(key[-1], (bytes, bytearray)):
        return len(key[-1]) + 64
    return 64


def _record_bytes(record) -> int:
    if record is None:
        return 0
    total = _arr_bytes(record[0]) + _arr_bytes(record[1]) + _arr_bytes(record[2]) + 256
    if len(record) > 4:
        total += _arr_bytes(record[4])
    if len(record) > 5:
        total += _arr_bytes(record[5])
    if len(record) > 6:
        total += _bin_rle_bytes(record[6])
    return total


def _schedules_bytes(key, schedules) -> int:
    total = _key_bytes(key) + 128
    for item in schedules:
        if item is None:
            continue
        next_key = item[0]
        total += _key_bytes(next_key) + 64
    return total


def _endpoint_payload_bytes(packed, payload) -> int:
    total = _key_bytes(packed) + 256
    for idx in (0, 1, 2, 4, 5):
        if len(payload) > idx:
            total += _arr_bytes(payload[idx])
    if len(payload) > 6:
        total += _bin_rle_bytes(payload[6])
    return total


class _TrackedOrderedDict(OrderedDict):
    """OrderedDict tracking cumulative estimated payload bytes (safe under direct pop/del/clear)."""

    __slots__ = ("_sizes", "nbytes")

    def __init__(self, *args, **kwargs):
        self._sizes: dict = {}
        self.nbytes: int = 0
        super().__init__(*args, **kwargs)

    def put(self, key, value, size: int) -> None:
        old = self._sizes.get(key, 0)
        super().__setitem__(key, value)
        self.move_to_end(key)
        self._sizes[key] = size
        self.nbytes += size - old

    def __delitem__(self, key) -> None:
        super().__delitem__(key)
        self.nbytes -= self._sizes.pop(key, 0)

    def pop(self, key, *args):
        existed = key in self
        val = super().pop(key, *args)
        if existed:
            self.nbytes -= self._sizes.pop(key, 0)
        return val

    def popitem(self, last: bool = True):
        key, val = super().popitem(last=last)
        self.nbytes -= self._sizes.pop(key, 0)
        return key, val

    def clear(self) -> None:
        super().clear()
        self._sizes.clear()
        self.nbytes = 0


class _FitsCache(_TrackedOrderedDict):
    """Fit memo deduplicating shared endpoint payloads across converging starts."""

    __slots__ = ("_endpoints",)

    def __init__(self, *args, **kwargs):
        self._endpoints: dict[tuple, list] = {}
        super().__init__(*args, **kwargs)

    def _release_endpoint(self, packed) -> None:
        ep = self._endpoints.get(packed)
        if ep is None:
            return
        ep[2] -= 1
        if ep[2] <= 0:
            self._endpoints.pop(packed, None)
            self.nbytes -= ep[1]

    def put_fit(self, key, packed, payload, iterations: int, usage_tie: bool, key_size: int, payload_size: int) -> None:
        old_entry = super().get(key)
        if old_entry is not None:
            self._release_endpoint(old_entry[0])
        ep = self._endpoints.get(packed)
        if ep is None:
            self._endpoints[packed] = [payload, payload_size, 1]
            self.nbytes += payload_size
        else:
            ep[2] += 1
        super().put(key, (packed, int(iterations), bool(usage_tie)), key_size)

    def endpoint_payload(self, packed):
        ep = self._endpoints.get(packed)
        return None if ep is None else ep[0]

    def __delitem__(self, key) -> None:
        entry = super().get(key)
        if entry is not None:
            self._release_endpoint(entry[0])
        super().__delitem__(key)

    def pop(self, key, *args):
        existed = key in self
        val = super().pop(key, *args)
        if existed and val is not None:
            self._release_endpoint(val[0])
        return val

    def popitem(self, last: bool = True):
        key, val = super().popitem(last=last)
        if val is not None:
            self._release_endpoint(val[0])
        return key, val

    def clear(self) -> None:
        self._endpoints.clear()
        super().clear()


def _ro_view(array: np.ndarray, dtype) -> np.ndarray:
    """Zero-copy read-only C-contiguous view for single-overload kernel dispatch."""
    view = np.ascontiguousarray(array, dtype=dtype).view()
    view.flags.writeable = False
    return view


@kernel(overloads="f64[3]:ro, b[2]:ro, f64[3]:ro, i64[1]:ro, i64[1]:ro", cache=True, parallel=True, nogil=True)
def _prepare_sample_tables(likelihoods, observed, cohort, bin_starts, bin_stops):
    """Fused single-pass emission, cost and bin-base initialization (zero exp(log(GL)) round-trips)."""
    n, length, _ = likelihoods.shape
    n_bins = len(bin_starts)
    log_probs = np.empty((n, length, 3), dtype=np.float64)
    cost_ww = np.empty((n, length), dtype=np.float64)
    ww_total = np.empty(n, dtype=np.float64)
    genotype_cost_by_sample = np.empty((n, 3, length), dtype=np.float64)
    unknown_cost_by_sample = np.empty((n, 2, length), dtype=np.float64)
    c0b = np.empty((n, n_bins), dtype=np.float64)
    kw_cb = np.empty((n, n_bins), dtype=np.float64)
    ww_b = np.empty((n, n_bins), dtype=np.float64)
    obs_bin_counts = np.empty((n, n_bins), dtype=np.int32)
    sample_max_abs = np.zeros(n, dtype=np.float64)
    for s in prange(n):
        ww_sum = 0.0
        max_abs = 0.0
        for b in range(n_bins):
            s0 = bin_starts[b]
            s1 = bin_stops[b]
            acc0 = 0.0
            acck = 0.0
            accw = 0.0
            obs_cnt = 0
            for l in range(s0, s1):
                v0 = likelihoods[s, l, 0]
                v1 = likelihoods[s, l, 1]
                v2 = likelihoods[s, l, 2]
                if (
                    not observed[s, l]
                    or not (math.isfinite(v0) and math.isfinite(v1) and math.isfinite(v2))
                    or v0 < 0.0
                    or v1 < 0.0
                    or v2 < 0.0
                    or (v0 + v1 + v2) <= 0.0
                ):
                    log_probs[s, l, 0] = 0.0
                    log_probs[s, l, 1] = 0.0
                    log_probs[s, l, 2] = 0.0
                    cost_ww[s, l] = 0.0
                    genotype_cost_by_sample[s, 0, l] = 0.0
                    genotype_cost_by_sample[s, 1, l] = 0.0
                    genotype_cost_by_sample[s, 2, l] = 0.0
                    unknown_cost_by_sample[s, 0, l] = 0.0
                    unknown_cost_by_sample[s, 1, l] = 0.0
                    continue
                obs_cnt += 1
                q0 = cohort[s, l, 0]
                q2 = cohort[s, l, 1]
                q1 = 1.0 - (q0 + q2)
                if q1 < 0.0:
                    q1 = 0.0
                half_q1 = 0.5 * q1
                f_alt = q2 + half_q1
                f_ref = q0 + half_q1
                v0 = v0 if v0 > 1e-300 else 1e-300
                v1 = v1 if v1 > 1e-300 else 1e-300
                v2 = v2 if v2 > 1e-300 else 1e-300
                lp0 = math.log(v0)
                lp1 = math.log(v1)
                lp2 = math.log(v2)
                mixture = (q0 * v0 + q2 * v2) + q1 * v1
                c_ww = -math.log(mixture if mixture > 1e-300 else 1e-300)
                p01 = f_ref * v0 + f_alt * v1
                p12 = f_ref * v1 + f_alt * v2
                m01 = math.log(p01 if p01 > 1e-300 else 1e-300)
                m12 = math.log(p12 if p12 > 1e-300 else 1e-300)
                log_probs[s, l, 0] = lp0
                log_probs[s, l, 1] = lp1
                log_probs[s, l, 2] = lp2
                cost_ww[s, l] = c_ww
                g0 = -lp0
                g1 = -lp1
                g2 = -lp2
                u0 = -m01
                u1 = -m12
                genotype_cost_by_sample[s, 0, l] = g0
                genotype_cost_by_sample[s, 1, l] = g1
                genotype_cost_by_sample[s, 2, l] = g2
                unknown_cost_by_sample[s, 0, l] = u0
                unknown_cost_by_sample[s, 1, l] = u1
                a0 = abs(g0)
                if a0 > max_abs:
                    max_abs = a0
                a1 = abs(g1)
                if a1 > max_abs:
                    max_abs = a1
                a2 = abs(g2)
                if a2 > max_abs:
                    max_abs = a2
                au0 = abs(u0)
                if au0 > max_abs:
                    max_abs = au0
                au1 = abs(u1)
                if au1 > max_abs:
                    max_abs = au1
                ww_sum += c_ww
                acc0 += lp0
                acck += m01
                accw -= c_ww
            c0b[s, b] = acc0
            kw_cb[s, b] = acck
            ww_b[s, b] = accw
            obs_bin_counts[s, b] = np.int32(obs_cnt)
        ww_total[s] = ww_sum
        sample_max_abs[s] = max_abs
    return (
        log_probs,
        cost_ww,
        ww_total,
        genotype_cost_by_sample,
        unknown_cost_by_sample,
        c0b,
        kw_cb,
        ww_b,
        obs_bin_counts,
        sample_max_abs,
    )


@kernel(overloads="f64[3]:ro, f64[3]:ro", cache=True, parallel=True, nogil=True)
def _contraction_diffs_by_site(log_probs, unknown_cost_by_sample):
    """Site-major contraction inputs from already-computed log_probs and unknown_cost (zero transcendental ops)."""
    n, length, _ = log_probs.shape
    diff1 = np.empty((length, n), dtype=np.float64)
    w = np.empty((length, n), dtype=np.float64)
    kw_diff = np.empty((length, n), dtype=np.float64)
    for l in prange(length):
        for s in range(n):
            a0 = log_probs[s, l, 0]
            a1 = log_probs[s, l, 1]
            a2 = log_probs[s, l, 2]
            diff1[l, s] = a1 - a0
            w[l, s] = (a0 + a2) - 2.0 * a1
            # unknown_cost = -m, so m12 - m01 == unknown_cost[0] - unknown_cost[1]
            kw_diff[l, s] = unknown_cost_by_sample[s, 0, l] - unknown_cost_by_sample[s, 1, l]
    return diff1, w, kw_diff


@kernel(overloads="u8[2]:?, i64[1]:ro, i32[1], i32[1]", cache=True, nogil=True)
def _assign_jagged_slots(patterns, slot_offsets, slot_of, n_used):
    """Assign flat 2D global slots into slot_of using chunk base offset slot_offsets[c], bounding scratch to remaining slots."""
    n_rows, n_chunks = patterns.shape
    next_sl = int(n_used[0])
    max_total = 1 + int(slot_offsets[n_chunks]) - n_chunks if n_chunks > 0 else 1
    remaining = max_total - next_sl
    if remaining < 0:
        remaining = 0
    total_cells = n_rows * n_chunks
    cap = total_cells if total_cells < remaining else remaining
    new_c = np.empty(cap, dtype=np.int64)
    new_p = np.empty(cap, dtype=np.int64)
    new_s = np.empty(cap, dtype=np.int64)
    cnt = 0
    if cap > 0:
        for row in range(n_rows):
            for c in range(n_chunks):
                pat = int(patterns[row, c])
                idx = slot_offsets[c] + pat
                if slot_of[idx] < 0:
                    slot_of[idx] = np.int32(next_sl)
                    new_c[cnt] = c
                    new_p[cnt] = pat
                    new_s[cnt] = next_sl
                    next_sl += 1
                    cnt += 1
                    if cnt == cap:
                        break
            if cnt == cap:
                break
    n_used[0] = np.int32(next_sl)
    return new_c[:cnt], new_p[:cnt], new_s[:cnt], next_sl


@kernel(overloads="u8[2]:?, i64[1]:ro, i32[1]", cache=True, nogil=True)
def _lookup_jagged_slots(patterns, slot_offsets, slot_of):
    n_rows, n_chunks = patterns.shape
    out = np.empty((n_rows, n_chunks), dtype=np.int32)
    for row in range(n_rows):
        for c in range(n_chunks):
            out[row, c] = slot_of[slot_offsets[c] + int(patterns[row, c])]
    return out


@kernel(
    overloads=(
        "f64[2]*3, i64[1]*5, f64[2]*3",
        "f64[2]*3, i64[1]:ro, i64[1]:ro, i64[1]*3, f64[2]*3",
        "f64[2]:ro*3, i64[1]*5, f64[2]*3",
        "f64[2]:ro*3, i64[1]:ro, i64[1]:ro, i64[1]*3, f64[2]*3",
    ),
    cache=True, nogil=True,
)
def _fill_chunk_rows(
    diff1, w, kw_diff, chunk_starts, chunk_stops, new_c, new_p, new_s, d_tab, w_tab, k_tab
):
    """Contract unseen chunk patterns into flat 2D global slots in fixed ascending bit order."""
    n_samples = diff1.shape[1]
    for idx in range(len(new_c)):
        c = new_c[idx]
        pat = new_p[idx]
        sl = new_s[idx]
        s0 = chunk_starts[c]
        width = chunk_stops[c] - s0
        d_row = d_tab[sl]
        w_row = w_tab[sl]
        k_row = k_tab[sl]
        for s in range(n_samples):
            d_row[s] = 0.0
            w_row[s] = 0.0
            k_row[s] = 0.0
        for bit in range(width):
            if (pat >> bit) & 1:
                l = s0 + bit
                for s in range(n_samples):
                    d_row[s] = d_row[s] + diff1[l, s]
                    w_row[s] = w_row[s] + w[l, s]
                    k_row[s] = k_row[s] + kw_diff[l, s]


@kernel(overloads="i64[2]:?", cache=True, nogil=True)
def _pack_state(matrix):
    """The little-endian packed key, directly from the ordered panel."""
    k, length = matrix.shape
    packed = np.zeros((k * length + 7) // 8, dtype=np.uint8)
    for row in range(k):
        for site in range(length):
            index = row * length + site
            if np.uint8(matrix[row, site]) != 0:
                packed[index // 8] |= np.uint8(1 << (index % 8))
    return packed


@kernel(overloads="u8[1]:ro, i64, i64", cache=True, nogil=True)
def _unpack_state(packed, k, length):
    """Decode directly to int64, without an intermediate unpacked uint8 panel."""
    matrix = np.empty((k, length), dtype=np.int64)
    for row in range(k):
        for site in range(length):
            index = row * length + site
            matrix[row, site] = (packed[index // 8] >> (index % 8)) & 1
    return matrix


class PatternTables:
    """Option 4B lazily filled flat-jagged 2D ``uint8`` chunk tables (``1 <= w_c <= 8``).

    Each chunk allocates only the global rows it actually uses (shared slot 0 for ``pat == 0``,
    at most ``(1 << w_c) - 1`` non-zero rows per chunk), so heterogeneous multi-bin WGS blocks
    (e.g. one 8-site bin plus 792 1-site bins) never suffer rectangular capacity bloat. When every
    chunk has width 1 (``all_unit == True``), allocates zero pattern tables.
    """

    def __init__(
        self,
        diff1: np.ndarray,
        w: np.ndarray,
        kw_diff: np.ndarray,
        chunk_starts: np.ndarray,
        chunk_stops: np.ndarray,
    ):
        self.diff1 = diff1
        self.w = w
        self.kw_diff = kw_diff
        self.chunk_starts = chunk_starts
        self.chunk_stops = chunk_stops
        self.n_chunks = int(len(chunk_starts))
        self.n_samples = int(diff1.shape[1])
        widths = chunk_stops - chunk_starts
        if self.n_chunks and (int(widths.min()) < 1 or int(widths.max()) > 8):
            raise ValueError(
                f"PatternTables chunk widths must lie in [1, 8]; got [{int(widths.min())}, {int(widths.max())}]"
            )
        self.max_width = int(widths.max()) if self.n_chunks else 0
        self.all_unit = bool(self.n_chunks == 0 or np.all(widths == 1))

        if self.all_unit:
            empty64 = np.zeros(0, dtype=np.int64)
            empty64.setflags(write=False)
            self.slot_offsets = empty64
            self.slot_of = np.zeros(0, dtype=np.int32)
            self._n_used = np.zeros(0, dtype=np.int32)
            self.max_total_slots = 0
            self._tables: list[np.ndarray] | None = None
        else:
            sizes = (1 << widths).astype(np.int64)
            slot_offsets = np.zeros(self.n_chunks + 1, dtype=np.int64)
            np.cumsum(sizes, out=slot_offsets[1:])
            slot_offsets.setflags(write=False)
            self.slot_offsets = slot_offsets
            self.slot_of = np.full(int(slot_offsets[-1]), -1, dtype=np.int32)
            # Shared global slot 0 holds the all-zero row for every chunk's pat == 0.
            self.slot_of[slot_offsets[:-1]] = 0
            self._n_used = np.array([1], dtype=np.int32)
            self.max_total_slots = 1 + int(np.sum(sizes - 1))
            capacity = min(max(_PATTERN_INITIAL_SLOTS, 4 * self.n_chunks), self.max_total_slots)
            self._tables = [np.empty((capacity, self.n_samples), dtype=np.float64) for _ in range(3)]
            for table in self._tables:
                table[0, :] = 0.0

    @property
    def diff1_table(self) -> np.ndarray:
        return _EMPTY_TABLE if self._tables is None else self._tables[0]

    @property
    def w_table(self) -> np.ndarray:
        return _EMPTY_TABLE if self._tables is None else self._tables[1]

    @property
    def kw_diff_table(self) -> np.ndarray:
        return _EMPTY_TABLE if self._tables is None else self._tables[2]

    def slots(self, patterns: np.ndarray) -> np.ndarray:
        """Global flat slots of within-chunk ``uint8`` patterns (last axis = chunk), contracting unseen patterns."""
        if self.all_unit:
            return np.zeros(patterns.shape, dtype=np.int32)
        assert self._tables is not None
        values = np.ascontiguousarray(patterns, dtype=np.uint8)
        flat = values.reshape(-1, self.n_chunks)
        if int(self._n_used[0]) < self.max_total_slots:
            new_c, new_p, new_s, needed = _assign_jagged_slots(flat, self.slot_offsets, self.slot_of, self._n_used)
            if len(new_c):
                capacity = self._tables[0].shape[0]
                if needed > capacity:
                    while capacity < needed:
                        capacity = min(self.max_total_slots, capacity * 2)
                    for index, table in enumerate(self._tables):
                        grown = np.empty((capacity, self.n_samples), dtype=np.float64)
                        grown[: table.shape[0], :] = table
                        self._tables[index] = grown
                _fill_chunk_rows(
                    self.diff1,
                    self.w,
                    self.kw_diff,
                    self.chunk_starts,
                    self.chunk_stops,
                    new_c,
                    new_p,
                    new_s,
                    self._tables[0],
                    self._tables[1],
                    self._tables[2],
                )
        return _lookup_jagged_slots(flat, self.slot_offsets, self.slot_of).reshape(values.shape)

    def current_bytes(self) -> int:
        if self.all_unit or self._tables is None:
            return 0
        return int(
            self.slot_of.nbytes
            + self.slot_offsets.nbytes
            + self._n_used.nbytes
            + sum(tab.nbytes for tab in self._tables)
        )

    def max_possible_bytes(self) -> int:
        if self.all_unit:
            return 0
        return int(
            self.slot_of.nbytes
            + self.slot_offsets.nbytes
            + self._n_used.nbytes
            + 3 * 8 * self.max_total_slots * self.n_samples
        )


def search_bytes(
    samples: int,
    sites: int,
    founders: int,
    snps_per_bin: int = 8,
    *,
    max_chunk_sites: int | None = None,
    threads: int = 1,
) -> int:
    """Planned peak bytes of one block's Option 4B workspace for panels of up to ``founders`` rows.

    Accurately bounds worst-case persistent evidence/bin/site-cost tables, flat-jagged ``uint8``
    chunk tables over any heterogeneous bin layout (exact convex ceiling over chunk widths
    ``1 <= w_c <= chunk_width <= 8``; 0 for unit chunks), entry-bounded RLE assignment and
    transition caches, and per-thread switching-DP + frontier scratch.
    """
    n, length, k = max(0, int(samples)), max(0, int(sites)), max(0, int(founders))
    chunk_width = min(8, max(1, int(snps_per_bin if max_chunk_sites is None else max_chunk_sites)))
    if length == 0 or chunk_width == 1:
        patterns = 0
    else:
        full_chunks, rem = divmod(length, chunk_width)
        # Convexity of (2^w - 1) / w guarantees this upper-bounds sum_c (2^{w_c} - 1) for every layout.
        max_total_slots = 1 + full_chunks * ((1 << chunk_width) - 1) + ((1 << rem) - 1)
        max_slot_of = full_chunks * (1 << chunk_width) + ((1 << rem) if rem else 0)
        patterns = 3 * 8 * max_total_slots * n + 4 * max_slot_of + 8 * (length + 1) + 4
    # Persistent per-site + worst-case per-bin tables (cohort, log_probs, cost_ww, sample-major
    # genotype/unknown costs, diff1/w/kw_diff, c0b/kw_cb/ww_b/obs_bin_counts, and views).
    tables = 165 * n * length
    packed = -(-k * length // 8) + 120
    # RLE assignment record: O(N) segments independent of n_bins (~2 segments/sample planned).
    rle_per_record = 80 * n + 400
    caches = (
        TRANSITION_CACHE_ENTRIES * (rle_per_record + packed + 150)
        + FIT_CACHE_ENTRIES * (2 * packed + 300)
        + 16384 * packed
    )
    membership = TRANSITION_CACHE_ENTRIES * (8 * (n + 1) + 2 * 4 * n)
    n_states = k * (k + 1) // 2 + k + 1
    dp_slabs = max(4, int(threads))
    # Per-thread DP scratch (em/alpha/beta across up to length bins) + dynamic RLE output + thread-scaled frontier cap.
    dp_scratch = 3 * 8 * n_states * length * dp_slabs + 34 * n + n * n_states
    # The tiled certificate keeps a whole bin-by-state-by-sample tile per active worker only when it fits.
    # There can be fewer bins than sites, so an oversized site upper bound still needs the full cap.
    dp_scratch += max(1, int(threads)) * min(_ASSIGN_KEEP_BYTES, 8 * length * n_states * _ASSIGN_TILE)
    frontier_cap = max(32 << 20, (4 << 20) * max(1, int(threads)))
    transient = max(64 << 20, dp_scratch + frontier_cap)
    return tables + patterns + caches + membership + transient


def state_switch_cost(bin_reset: float, k: int) -> float:
    """Nats a sample pays per 1-homologue switch between adjacent bins at reset probability ``bin_reset``."""
    return PATH_DIVISOR * switch_cost(float(bin_reset), int(k) + 1)


def bin_layout(n_sites: int, snps_per_bin: int) -> tuple[int, int]:
    """(snps per bin, bins): uniform ``max(1, snps_per_bin)`` sites per bin for all positive block lengths
    (eliminates the ``n_sites == snps_per_bin`` -> ``snps_per_bin + 1`` layout discontinuity, D04-41)."""
    n = int(n_sites)
    width = max(1, int(snps_per_bin))
    if n <= 0:
        return width, 0
    return width, int(math.ceil(n / width))


class FixedKWorkspace:
    """One block's fixed-K Option 4B model tables and fit caches (see the module docstring).

    Fit caches are exact memos of deterministic functions of an *ordered* panel: the A(H)
    assignment record (with RLE per-bin segments), two schedule-specific H(A) transitions and
    complete fits per (schedule, start, iteration limit). Untied transitions share both schedule
    slots. ``fixed_point_keys`` holds schedule-specific certificates; a public family certificate
    requires both schedules. Caches are bounded by entry count (LRU eviction).
    """

    @property
    def threads(self) -> int:
        """Threads for the next kernel: the fixed count, or the live share re-read now."""
        return thread_count(self._threads)

    @threads.setter
    def threads(self, value: ThreadSource) -> None:
        self._threads = value if callable(value) else int(value)

    def refresh_threads(self) -> int:
        """Re-read the thread source at a work boundary whose kernels take the calling thread's team as it stands."""
        return self.threads

    def unknown_entry(self, k: int) -> float:
        """Signed prior odds of an unknown copy against one of the K rows, PATH_DIVISOR * log((1 - w) / (K w)) nats.

        The decoder charges them as add = max(odds, 0) and drop = max(-odds, 0): a state with u unknown copies pays
        u * add + (2 - u) * drop at the first bin, and a change of the unknown count by du across an edge pays
        add * max(0, du) + drop * max(0, -du). Negative odds are therefore never a credit (fixed_k/assign.py)."""
        w = self.unknown_copy_mass
        return PATH_DIVISOR * math.log((1.0 - w) / (int(k) * w))

    def switch_cost(self, k: int) -> float:
        """Scalar 1-homologue switch cost at ``self.bin_reset`` (used when ``intervals`` is omitted)."""
        return state_switch_cost(self.bin_reset, k)

    def edge_penalties(self, k: int) -> np.ndarray:
        """float64[max(0, n_bins - 1)]: exact per-edge 1-homologue switch penalty for ``k`` founders."""
        k_int = int(k)
        cached = self._edge_penalties_cache.get(k_int)
        if cached is not None:
            return cached
        if self.morgans is not None:
            pen = edge_penalties(self.morgans, self.bin_starts, self.bin_stops, k_int)
        else:
            pen = np.full(max(0, self.n_bins - 1), state_switch_cost(self.bin_reset, k_int), dtype=np.float64)
            pen.setflags(write=False)
        self._edge_penalties_cache[k_int] = pen
        return pen

    def __init__(
        self,
        likelihoods: np.ndarray,
        observed: np.ndarray,
        model: FixedKModelParameters,
        quanta: BlockQuanta | None = None,
        *,
        bin_reset: float,
        intervals: np.ndarray | None = None,
        cohort: np.ndarray | None = None,
        reverse: bool = False,
        threads: ThreadSource = 1,
        unknown_copy_mass: float,
    ):
        """Construct one block's fixed-K Option 4B workspace.

        When ``intervals`` (float64[max(0, L - 1)] Morgans between adjacent discovery sites) is
        provided, HMM bins are partitioned purely on the genetic map (``Delta M <= model.max_bin_morgans``)
        with exact per-edge switching penalties; when omitted (unit fixtures supplying only
        ``bin_reset``), falls back cleanly to uniform ``bin_layout(L, model.pattern_chunk_sites)``
        bins priced at ``state_switch_cost(bin_reset, k)``.
        """
        self.reverse = bool(reverse)
        self._threads = threads if callable(threads) else int(threads)
        raw_gl = np.asarray(likelihoods, dtype=np.float64, order="C")
        raw_obs = np.asarray(observed, dtype=np.bool_, order="C")
        valid_gl = np.isfinite(raw_gl).all(axis=2) & (raw_gl.min(axis=2) >= 0.0) & (raw_gl.sum(axis=2) > 0.0)
        if (raw_obs & ~valid_gl).any():
            obs_clean = np.ascontiguousarray(raw_obs & valid_gl, dtype=np.bool_)
            gl_clean = raw_gl.copy()
            gl_clean[~obs_clean] = 1.0 / 3.0
            likelihoods = gl_clean
            observed = obs_clean
        else:
            likelihoods = raw_gl
            observed = raw_obs
        self.cohort = cohort_law(cohort, likelihoods.shape[:2])
        self.unknown_copy_mass = float(unknown_copy_mass)
        if not 0.0 < self.unknown_copy_mass < 1.0:
            raise ValueError(f"the unexplained copy's mass must lie in (0, 1); got {self.unknown_copy_mass}")
        self.quanta = (
            quanta
            if quanta is not None
            else BlockQuanta.for_scale(block_scale(likelihoods, observed, self.cohort))
        )
        self.a_policy = fixed_policy("discovery.fixed_k.a_band", self.quanta.sample, reverse=self.reverse)
        self.h_policy = fixed_policy("discovery.fixed_k.h_flip", self.quanta.h_step, reverse=self.reverse)
        self.cycle_policy = fixed_policy("discovery.fixed_k.cycle", self.quanta.nll, reverse=self.reverse)
        self.bin_reset = float(bin_reset)
        self.max_bin_morgans = float(model.max_bin_morgans)
        self.pattern_chunk_sites = min(8, max(1, int(model.pattern_chunk_sites)))
        self.snps_per_bin = self.pattern_chunk_sites

        self.likelihoods = likelihoods.view()
        self.observed = observed.view()
        self.uninformative = np.ascontiguousarray(~self.observed.any(axis=1))
        n, length, _ = likelihoods.shape

        if intervals is not None:
            iv = np.ascontiguousarray(intervals, dtype=np.float64)
            expected_len = max(0, length - 1)
            if iv.ndim != 1 or len(iv) != expected_len:
                raise ValueError(f"intervals must have shape ({expected_len},); got {iv.shape}")
            morgans = np.zeros(length, dtype=np.float64)
            if length > 1:
                morgans[1:] = np.cumsum(np.maximum(iv, 0.0))
            morgans.setflags(write=False)
            self.morgans: np.ndarray | None = morgans
            bin_starts, bin_stops = hmm_bin_layout(morgans, self.max_bin_morgans)
        else:
            self.morgans = None
            width, _ = bin_layout(length, self.pattern_chunk_sites)
            if length == 0:
                bin_starts = np.zeros(0, dtype=np.int64)
                bin_stops = np.zeros(0, dtype=np.int64)
            else:
                bin_starts = np.arange(0, length, width, dtype=np.int64)
                bin_stops = np.minimum(bin_starts + width, length)
            bin_starts.setflags(write=False)
            bin_stops.setflags(write=False)

        self.bin_starts = bin_starts
        self.bin_stops = bin_stops
        self.n_bins = int(len(bin_starts))
        (
            self.chunk_starts,
            self.chunk_stops,
            self.bin_chunk_starts,
            self.bin_chunk_stops,
        ) = chunk_layout(bin_starts, bin_stops, self.pattern_chunk_sites)
        self.n_chunks = int(len(self.chunk_starts))
        self.one_chunk_per_bin = bool(self.n_chunks == self.n_bins)

        (
            self.log_probs,
            self.cost_ww,
            self.ww_total_cost,
            self.genotype_cost_by_sample,
            self.unknown_cost_by_sample,
            self.c0b,
            self.kw_cb,
            self.ww_bin_emissions,
            self.obs_bin_counts,
            sample_max_abs,
        ) = _prepare_sample_tables(
            _ro_view(likelihoods, np.float64),
            _ro_view(self.observed, np.bool_),
            _ro_view(self.cohort, np.float64),
            _ro_view(self.bin_starts, np.int64),
            _ro_view(self.bin_stops, np.int64),
        )
        self.h_term_bound = 2.0 * float(np.max(sample_max_abs, initial=0.0))

        diff1, w_arr, kw_diff = _contraction_diffs_by_site(
            _ro_view(self.log_probs, np.float64),
            _ro_view(self.unknown_cost_by_sample, np.float64),
        )
        self.diff1 = diff1
        self.w = w_arr
        self.kw_diff = kw_diff
        self.patterns = PatternTables(diff1, w_arr, kw_diff, self.chunk_starts, self.chunk_stops)
        self.all_unit = self.patterns.all_unit
        self._edge_penalties_cache: dict[int, np.ndarray] = {}

        for value in (
            self.likelihoods,
            self.observed,
            self.uninformative,
            self.log_probs,
            self.cost_ww,
            self.ww_total_cost,
            self.genotype_cost_by_sample,
            self.unknown_cost_by_sample,
            self.ww_bin_emissions,
            self.c0b,
            self.kw_cb,
            self.obs_bin_counts,
            self.diff1,
            self.w,
            self.kw_diff,
        ):
            value.flags.writeable = False

        self.fits: _FitsCache = _FitsCache()
        self.assignments: _TrackedOrderedDict = _TrackedOrderedDict()
        self.transitions: _TrackedOrderedDict = _TrackedOrderedDict()
        self.fixed_point_keys: OrderedDict = OrderedDict()
        # Compact eviction-immune certificate digests (D04-59): LRU eviction of fixed_point_keys
        # never flips certifies_fixed_point_key from True back to False.
        self._fixed_point_digests: set[tuple[bool, bytes]] = set()
        self.endpoint_family_counts: dict[str, int] = {}
        self.fit_schedule_counts = dict(
            family_starts=0,
            branched_starts=0,
            a_evaluations=0,
            a_reuses_for_h=0,
            h_sweeps=0,
            tied_h_sweeps=0,
            commuting_tied_h_sweeps=0,
            stationary_tied_h_sweeps=0,
            cert_hits=0,
            cert_total=0,
        )

    @property
    def samples(self) -> int:
        return int(self.observed.shape[0])

    @property
    def sites(self) -> int:
        return int(self.observed.shape[1])

    @staticmethod
    def state_key(haplotypes) -> tuple:
        matrix = np.ascontiguousarray(haplotypes, dtype=np.int64)
        packed = _pack_state(matrix)
        return (int(matrix.shape[0]), int(matrix.shape[1]), packed.tobytes())

    @staticmethod
    def state_from_key(key) -> np.ndarray:
        k, length, packed = key
        return _unpack_state(np.frombuffer(packed, dtype=np.uint8), k, length)

    @property
    def cache_bytes(self) -> int:
        """Total estimated payload bytes across fits, assignments, and transitions LRU caches."""
        return int(self.assignments.nbytes + self.transitions.nbytes + self.fits.nbytes)

    def _evict_cache_bytes(self, primary: _TrackedOrderedDict) -> None:
        budget = max(0, int(WORKSPACE_CACHE_BYTES))
        if self.cache_bytes <= budget:
            return
        # Evict transient per-step assignment payloads first, then transitions, preserving compact
        # endpoint-deduplicated fits as long as possible.
        for cache in (self.assignments, self.transitions, self.fits):
            min_keep = 1 if cache is primary else 0
            while len(cache) > min_keep and self.cache_bytes > budget:
                cache.popitem(last=False)
        while primary and self.cache_bytes > budget:
            primary.popitem(last=False)

    def cached_assignment(self, key):
        record = self.assignments.get(key)
        if record is not None:
            self.assignments.move_to_end(key)
        return record

    def remember_assignment(self, key, record):
        size = _key_bytes(key) + _record_bytes(record)
        budget = max(0, int(WORKSPACE_CACHE_BYTES))
        if size > budget or TRANSITION_CACHE_ENTRIES <= 0:
            self.assignments.pop(key, None)
            return
        self.assignments.put(key, record, size)
        while len(self.assignments) > TRANSITION_CACHE_ENTRIES:
            self.assignments.popitem(last=False)
        self._evict_cache_bytes(self.assignments)

    def cached_transition(self, key, schedule_reverse=False):
        """One schedule's H transition; untied transitions share both slots."""
        schedules = self.transitions.get(key)
        if schedules is None:
            return None
        item = schedules[int(bool(schedule_reverse))]
        if item is None:
            return None
        assignment = self.assignments.get(key)
        if assignment is None:
            return None
        self.transitions.move_to_end(key)
        self.assignments.move_to_end(key)
        next_key, changes, effective_tie = item
        return (assignment, next_key, changes, effective_tie)

    def remember_transition(
        self, key, assignment, next_key, changes, schedule_reverse=False, usage_tie=False, commuting=False
    ):
        effective_tie = bool(usage_tie and not commuting)
        transition = (assignment, next_key, int(changes), effective_tie)
        compact = (next_key, int(changes), effective_tie)
        self.remember_assignment(key, assignment)
        existing = self.transitions.get(key)
        schedules = [None, None] if existing is None else list(existing)
        schedules[int(bool(schedule_reverse))] = compact
        if not effective_tie or changes == 0:
            schedules[:] = (compact, compact)
        size = _schedules_bytes(key, schedules)
        budget = max(0, int(WORKSPACE_CACHE_BYTES))
        if size > budget or TRANSITION_CACHE_ENTRIES <= 0:
            self.transitions.pop(key, None)
            return transition
        self.transitions.put(key, schedules, size)
        while len(self.transitions) > TRANSITION_CACHE_ENTRIES:
            self.transitions.popitem(last=False)
        self._evict_cache_bytes(self.transitions)
        return transition

    @staticmethod
    def fit_key(haplotypes, max_iterations, schedule_reverse=False) -> tuple:
        limit = int(max_iterations)
        if limit <= 0:
            return (limit,) + FixedKWorkspace.state_key(haplotypes)
        return (limit, bool(schedule_reverse)) + FixedKWorkspace.state_key(haplotypes)

    @staticmethod
    def fit_key_from_state(state_key: tuple, max_iterations: int, schedule_reverse: bool = False) -> tuple:
        limit = int(max_iterations)
        if limit <= 0:
            return (limit,) + state_key
        return (limit, bool(schedule_reverse)) + state_key

    def cached_fit(self, key):
        """A remembered fit tuple, with its panel stored bit-packed and endpoint arrays deduplicated."""
        stored = self.fits.get(key)
        if stored is not None:
            self.fits.move_to_end(key)
            packed, iterations, _usage_tie = stored
            payload = self.fits.endpoint_payload(packed)
            if payload is None:
                return None
            haplotypes = self.state_from_key(packed)
            haplotypes.setflags(write=False)
            if iterations < 0:
                return (haplotypes, *payload)
            return (
                haplotypes,
                payload[0],
                payload[1],
                payload[2],
                iterations,
                payload[3],
                payload[4],
                payload[5],
                payload[6],
            )
        if key and key[0] <= 0:
            s_key = key[1:]
            rec = self.cached_assignment(s_key)
            if rec is not None:
                haplotypes = self.state_from_key(s_key)
                haplotypes.setflags(write=False)
                return (haplotypes, rec[0], rec[1], rec[2], 0, rec[3], rec[4], rec[5], rec[6])
        return None

    def fit_encountered_usage_tie(self, key):
        stored = self.fits.get(key)
        return False if stored is None else bool(stored[2])

    def _canonical_packed(self, haplotypes, packed=None) -> tuple:
        rows = np.ascontiguousarray(haplotypes, dtype=np.int64)
        if rows.shape[0] <= 1:
            return self.state_key(rows) if packed is None else packed
        order = lexicographic_row_order(rows)
        if np.array_equal(order, np.arange(rows.shape[0])):
            return self.state_key(rows) if packed is None else packed
        return self.state_key(rows[order])

    @staticmethod
    def _fixed_point_digest(key: tuple) -> bytes:
        k_val, length_val, packed = key
        h = hashlib.blake2b(digest_size=20)
        h.update(int(k_val).to_bytes(8, "little", signed=False))
        h.update(int(length_val).to_bytes(8, "little", signed=False))
        h.update(packed)
        return h.digest()

    def _remember_fixed_point(self, entry: tuple) -> None:
        self.fixed_point_keys[entry] = None
        self.fixed_point_keys.move_to_end(entry)
        self._fixed_point_digests.add((bool(entry[0]), self._fixed_point_digest(entry[1])))
        while len(self.fixed_point_keys) > FIXED_POINT_CACHE_ENTRIES:
            self.fixed_point_keys.popitem(last=False)

    def certify_fixed_point(self, haplotypes, *, schedule_reverse: bool, packed=None) -> None:
        """Record a schedule-specific fixed-point certificate for both the ordered and canonical panel keys."""
        if packed is None:
            packed = self.state_key(haplotypes)
        canon_packed = self._canonical_packed(haplotypes, packed)
        rev_flag = bool(schedule_reverse)
        self._remember_fixed_point((rev_flag, packed))
        self._remember_fixed_point((rev_flag, canon_packed))

    def remember_fit(self, key, result, *, fixed_point, schedule_reverse=False, usage_tie=False, packed=None):
        if packed is None:
            packed = self.state_key(result[0])
        if key and key[0] <= 0 and len(result) == 9:
            # max_iterations <= 0 is A(start); cached_fit serves it directly from self.assignments without duplicating.
            if packed not in self.assignments:
                rec = (result[1], result[2], result[3], result[5], result[6], result[7], result[8])
                self.remember_assignment(packed, rec)
            return
        if len(result) == 9:
            payload = (result[1], result[2], result[3], result[5], result[6], result[7], result[8])
            iterations = int(result[4])
        else:
            payload = tuple(result[1:])
            iterations = -1
        key_size = _key_bytes(key) + 128
        payload_size = _endpoint_payload_bytes(packed, payload)
        need_size = key_size + (0 if packed in self.fits._endpoints else payload_size)
        budget = max(0, int(WORKSPACE_CACHE_BYTES))
        if need_size > budget or FIT_CACHE_ENTRIES <= 0:
            self.fits.pop(key, None)
        else:
            self.fits.put_fit(key, packed, payload, iterations, bool(usage_tie), key_size, payload_size)
            while len(self.fits) > FIT_CACHE_ENTRIES:
                self.fits.popitem(last=False)
            self._evict_cache_bytes(self.fits)
        if fixed_point:
            canon_packed = self._canonical_packed(result[0], packed)
            self._remember_fixed_point((bool(schedule_reverse), packed))
            self._remember_fixed_point((bool(schedule_reverse), canon_packed))
            transition = self.cached_transition(packed, schedule_reverse)
            if transition is not None and not transition[3]:
                self._remember_fixed_point((not bool(schedule_reverse), packed))
                self._remember_fixed_point((not bool(schedule_reverse), canon_packed))

    @staticmethod
    def fixed_point_key(haplotypes) -> tuple:
        return FixedKWorkspace.state_key(haplotypes)

    def certifies_fixed_point_key(self, key: tuple, schedule_reverse=None) -> bool:
        if schedule_reverse is not None:
            rev_flag = bool(schedule_reverse)
            entry = (rev_flag, key)
            if entry in self.fixed_point_keys:
                self.fixed_point_keys.move_to_end(entry)
                return True
            return (rev_flag, self._fixed_point_digest(key)) in self._fixed_point_digests
        fwd = (False, key)
        rev_entry = (True, key)
        if fwd in self.fixed_point_keys and rev_entry in self.fixed_point_keys:
            self.fixed_point_keys.move_to_end(fwd)
            self.fixed_point_keys.move_to_end(rev_entry)
            return True
        digest = self._fixed_point_digest(key)
        has_fwd = (fwd in self.fixed_point_keys) or ((False, digest) in self._fixed_point_digests)
        has_rev = (rev_entry in self.fixed_point_keys) or ((True, digest) in self._fixed_point_digests)
        if has_fwd and has_rev:
            if fwd in self.fixed_point_keys:
                self.fixed_point_keys.move_to_end(fwd)
            if rev_entry in self.fixed_point_keys:
                self.fixed_point_keys.move_to_end(rev_entry)
            return True
        return False

    def certifies_fixed_point(self, haplotypes, schedule_reverse=None) -> bool:
        return self.certifies_fixed_point_key(self.fixed_point_key(haplotypes), schedule_reverse)


__all__ = [
    "FixedKWorkspace",
    "PatternTables",
    "WORKSPACE_CACHE_BYTES",
    "search_bytes",
    "bin_layout",
    "state_switch_cost",
]
