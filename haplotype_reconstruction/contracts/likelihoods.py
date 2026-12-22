"""Lossless genotype-likelihood storage and explicit dense projections.

A coded sample has its own exact float64 triples keyed by int32 REF/ALT depth.
Widths are grouped so one wider sample never widens another sample's indices.
There is deliberately no implicit ndarray conversion: kernels gather their inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Protocol
import weakref

import numpy as np
from numba import prange

from ..core.kernels import kernel
from .roles import freeze_record_arrays, record_field

# A resident coded gather of at least this many sample-site cells runs as one parallel kernel; smaller
# ones keep the per-sample loop, whose cost is below a parallel region's start-up.
PARALLEL_GATHER_CELLS = 1 << 14


def readonly(array: np.ndarray, dtype: Any) -> np.ndarray:
    """A read-only, C-contiguous view of ``array`` as ``dtype`` (a copy only when the layout or dtype differs), so that
    a kernel sees one argument type whatever its caller's arrays."""
    view = np.ascontiguousarray(array, dtype=dtype).view()
    view.flags.writeable = False
    return view


@kernel(
    overloads=(
        "u8[1]:ro, i64[1]:ro, i64[1]:ro, f64[2]:ro, u8[2]:ro, u16[2]:ro, u32[2]:ro, f64[3]:ro, i64[1]:ro, "
        "i64[1]:ro, f64[3]"
    ),
    cache=True, parallel=True, nogil=True,
)
def _coded_rows(widths, rows, offsets, values, codes8, codes16, codes32, dense, samples, columns, out):
    """out[t, j] = the GL row of sample ``samples[t]`` at site ``columns[j]``: its dictionary row ``values[offsets[s] +
    code]`` for a coded sample (width 1, 2 or 4 bytes per code), its own row of ``dense`` otherwise. A copy, sample-
    parallel; the same values as the per-sample loop of gather_coded."""
    for target in prange(samples.shape[0]):
        sample = samples[target]
        width = widths[sample]
        row = rows[sample]
        base = offsets[sample]
        for index in range(columns.shape[0]):
            column = columns[index]
            if width == 0:
                for genotype in range(3):
                    out[target, index, genotype] = dense[row, column, genotype]
                continue
            if width == 1:
                code = np.int64(codes8[row, column])
            elif width == 2:
                code = np.int64(codes16[row, column])
            else:
                code = np.int64(codes32[row, column])
            for genotype in range(3):
                out[target, index, genotype] = values[base + code, genotype]


@kernel(
    overloads=(
        "u8[1]:ro, i64[1]:ro, i64[1]:ro, f64[2]:ro, u8[2]:ro, u16[2]:ro, u32[2]:ro, f64[3]:ro, i64[1]:ro, "
        "i64[1]:ro, f64[3]"
    ),
    cache=True, nogil=True,
)
def _coded_rows_serial(widths, rows, offsets, values, codes8, codes16, codes32, dense, samples, columns, out):
    """Serial compiled counterpart of ``_coded_rows`` for sub-threshold resident gathers (zero thread wakeup)."""
    for target in range(samples.shape[0]):
        sample = samples[target]
        width = widths[sample]
        row = rows[sample]
        base = offsets[sample]
        for index in range(columns.shape[0]):
            column = columns[index]
            if width == 0:
                out[target, index, 0] = dense[row, column, 0]
                out[target, index, 1] = dense[row, column, 1]
                out[target, index, 2] = dense[row, column, 2]
                continue
            if width == 1:
                code = np.int64(codes8[row, column])
            elif width == 2:
                code = np.int64(codes16[row, column])
            else:
                code = np.int64(codes32[row, column])
            out[target, index, 0] = values[base + code, 0]
            out[target, index, 1] = values[base + code, 1]
            out[target, index, 2] = values[base + code, 2]


@kernel(
    overloads=(
        "u8[1]:ro, i64[1]:ro, i64[1]:ro, i32[2]:ro, u8[2]:ro, u16[2]:ro, u32[2]:ro, b[2]:ro, i64[1]:ro, i64[1]:ro, "
        "b[2]"
    ),
    cache=True, parallel=True, nogil=True,
)
def _coded_flags(widths, rows, offsets, pairs, codes8, codes16, codes32, dense, samples, columns, out):
    """out[t, j] = sample ``samples[t]`` has a read at site ``columns[j]``: its dictionary pair (REF, ALT depth) by code
    is not (0, 0) for a coded sample, its own row of the dense mask otherwise. Sample-parallel; the same flags as the
    per-sample loop of observations.gather_pairs."""
    for target in prange(samples.shape[0]):
        sample = samples[target]
        width = widths[sample]
        row = rows[sample]
        base = offsets[sample]
        for index in range(columns.shape[0]):
            column = columns[index]
            if width == 0:
                out[target, index] = dense[row, column]
                continue
            if width == 1:
                code = np.int64(codes8[row, column])
            elif width == 2:
                code = np.int64(codes16[row, column])
            else:
                code = np.int64(codes32[row, column])
            out[target, index] = pairs[base + code, 0] != 0 or pairs[base + code, 1] != 0


@kernel(
    overloads=(
        "u8[1]:ro, i64[1]:ro, i64[1]:ro, i32[2]:ro, u8[2]:ro, u16[2]:ro, u32[2]:ro, b[2]:ro, i64[1]:ro, i64[1]:ro, "
        "b[2]"
    ),
    cache=True, nogil=True,
)
def _coded_flags_serial(widths, rows, offsets, pairs, codes8, codes16, codes32, dense, samples, columns, out):
    """Serial compiled counterpart of ``_coded_flags`` for sub-threshold resident gathers (F244)."""
    for target in range(samples.shape[0]):
        sample = samples[target]
        width = widths[sample]
        row = rows[sample]
        base = offsets[sample]
        for index in range(columns.shape[0]):
            column = columns[index]
            if width == 0:
                out[target, index] = dense[row, column]
                continue
            if width == 1:
                code = np.int64(codes8[row, column])
            elif width == 2:
                code = np.int64(codes16[row, column])
            else:
                code = np.int64(codes32[row, column])
            out[target, index] = pairs[base + code, 0] != 0 or pairs[base + code, 1] != 0


@kernel(
    overloads=(
        "u8[1]:ro, i64[1]:ro, i64[1]:ro, i32[2]:ro, u8[2]:ro, u16[2]:ro, u32[2]:ro, i32[3]:ro, i64[1]:ro, i64[1]:ro, "
        "i32[3]"
    ),
    cache=True, parallel=True, nogil=True,
)
def _coded_counts(widths, rows, offsets, pairs, codes8, codes16, codes32, dense, samples, columns, out):
    """Sample-parallel resident count gather matching ``observations.gather_pairs(..., 'counts', ...)`` (F244)."""
    for target in prange(samples.shape[0]):
        sample = samples[target]
        width = widths[sample]
        row = rows[sample]
        base = offsets[sample]
        for index in range(columns.shape[0]):
            column = columns[index]
            if width == 0:
                out[target, index, 0] = dense[row, column, 0]
                out[target, index, 1] = dense[row, column, 1]
                continue
            if width == 1:
                code = np.int64(codes8[row, column])
            elif width == 2:
                code = np.int64(codes16[row, column])
            else:
                code = np.int64(codes32[row, column])
            out[target, index, 0] = pairs[base + code, 0]
            out[target, index, 1] = pairs[base + code, 1]


@kernel(
    overloads=(
        "u8[1]:ro, i64[1]:ro, i64[1]:ro, i32[2]:ro, u8[2]:ro, u16[2]:ro, u32[2]:ro, i32[3]:ro, i64[1]:ro, i64[1]:ro, "
        "i32[3]"
    ),
    cache=True, nogil=True,
)
def _coded_counts_serial(widths, rows, offsets, pairs, codes8, codes16, codes32, dense, samples, columns, out):
    """Serial compiled counterpart of ``_coded_counts`` for sub-threshold resident gathers (F244)."""
    for target in range(samples.shape[0]):
        sample = samples[target]
        width = widths[sample]
        row = rows[sample]
        base = offsets[sample]
        for index in range(columns.shape[0]):
            column = columns[index]
            if width == 0:
                out[target, index, 0] = dense[row, column, 0]
                out[target, index, 1] = dense[row, column, 1]
                continue
            if width == 1:
                code = np.int64(codes8[row, column])
            elif width == 2:
                code = np.int64(codes16[row, column])
            else:
                code = np.int64(codes32[row, column])
            out[target, index, 0] = pairs[base + code, 0]
            out[target, index, 1] = pairs[base + code, 1]


@kernel(
    overloads="u8[1]:ro, i64[1]:ro, i64[1]:ro, u8[2], u16[2], u32[2], i64[1], i64[1]",
    cache=True, nogil=True,
)
def _compact_coded_slice(widths, rows, offsets, c8, c16, c32, new_offsets, global_idx):
    """Compact per-sample codebooks in place for all samples where ``count > n_sites`` (F243).

    Produces exact sorted-unique remapping matching ``np.unique(row, return_inverse=True)``
    without O(N) Python loops: O(n_sites + count) direct LUT for 1-byte codes and sorted-unique
    binary search for 2-/4-byte codes. Returns the total entries written into ``global_idx``.
    """
    n_samples = widths.shape[0]
    n_sites = c8.shape[1]
    if c16.shape[1] > n_sites:
        n_sites = c16.shape[1]
    if c32.shape[1] > n_sites:
        n_sites = c32.shape[1]
    seen8 = np.zeros(256, dtype=np.int32)
    remap8 = np.zeros(256, dtype=np.uint8)
    scratch = np.empty(n_sites, dtype=np.int64)
    uniq = np.empty(n_sites, dtype=np.int64)
    new_offsets[0] = 0
    cursor = np.int64(0)
    gen = np.int32(0)
    for sample in range(n_samples):
        width = widths[sample]
        if width == 0:
            new_offsets[sample + 1] = cursor
            continue
        first = offsets[sample]
        last = offsets[sample + 1]
        count = last - first
        if count <= n_sites:
            for k in range(count):
                global_idx[cursor + k] = first + k
            cursor += count
            new_offsets[sample + 1] = cursor
            continue
        row = rows[sample]
        if width == 1:
            gen += 1
            if gen == 0x7FFFFFFF:
                for k in range(256):
                    seen8[k] = 0
                gen = 1
            for j in range(n_sites):
                seen8[c8[row, j]] = gen
            u = 0
            cap = count if count < 256 else 256
            for code in range(cap):
                if seen8[code] == gen:
                    remap8[code] = np.uint8(u)
                    global_idx[cursor + u] = first + code
                    u += 1
            for j in range(n_sites):
                c8[row, j] = remap8[c8[row, j]]
            cursor += u
            new_offsets[sample + 1] = cursor
            continue
        if width == 2:
            for j in range(n_sites):
                scratch[j] = np.int64(c16[row, j])
        else:
            for j in range(n_sites):
                scratch[j] = np.int64(c32[row, j])
        scratch.sort()
        u = 0
        prev = np.int64(-1)
        for j in range(n_sites):
            val = scratch[j]
            if val != prev:
                uniq[u] = val
                global_idx[cursor + u] = first + val
                u += 1
                prev = val
        if width == 2:
            for j in range(n_sites):
                target = np.int64(c16[row, j])
                lo = 0
                hi = u
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if uniq[mid] < target:
                        lo = mid + 1
                    else:
                        hi = mid
                c16[row, j] = np.uint16(lo)
        else:
            for j in range(n_sites):
                target = np.int64(c32[row, j])
                lo = 0
                hi = u
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if uniq[mid] < target:
                        lo = mid + 1
                    else:
                        hi = mid
                c32[row, j] = np.uint32(lo)
        cursor += u
        new_offsets[sample + 1] = cursor
    return cursor


_WIDTH_ATTR = {1: "codes8", 2: "codes16", 4: "codes32"}

# Per-source weakref cache of compacted/sliced (offsets, pairs, codes8, codes16, codes32) keyed by
# (lo, hi). Used strictly by LikelihoodSlice.__reduce__ / PairArray.__reduce__ so sibling views over
# the same [lo, hi) inside one pickle stream share identical array objects (pickle memo deduplication)
# without retaining sliced arrays or remap indices after pickling finishes.
_SLICE_CACHE_LOCK = threading.RLock()
_SLICE_CACHE: dict[int, tuple[weakref.ref[Any], dict[tuple[int, int], tuple[Any, ...]]]] = {}


def _drop_slice_source(source_ref: weakref.ref[Any], source_id: int) -> None:
    with _SLICE_CACHE_LOCK:
        bucket = _SLICE_CACHE.get(source_id)
        if bucket is not None and bucket[0] is source_ref:
            _SLICE_CACHE.pop(source_id, None)


def _drop_slice_entry(key_ref: weakref.ref[Any], source_id: int, span: tuple[int, int]) -> None:
    with _SLICE_CACHE_LOCK:
        bucket = _SLICE_CACHE.get(source_id)
        if bucket is None:
            return
        spans = bucket[1]
        entry = spans.get(span)
        if entry is not None and entry[8] is key_ref:
            spans.pop(span, None)


def _set_readonly(array: Any) -> Any:
    if isinstance(array, np.ndarray) and array.flags.writeable:
        array.flags.writeable = False
    return array


def resident_coded(source: Any) -> bool:
    """Whether every table, code and dense array of a coded source is an in-memory ndarray."""
    names = ("values", "codes8", "codes16", "codes32", "dense")
    return all(isinstance(getattr(source, name, None), np.ndarray) for name in names)


def coded_arguments(source: Any, table: str) -> tuple[np.ndarray, ...]:
    """(widths, rows, offsets, ``table`` = values or pairs, codes8, codes16, codes32) of a resident coded source as
    the kernels' read-only arguments."""
    return (
        readonly(source.widths, np.uint8),
        readonly(source.rows, np.int64),
        readonly(source.offsets, np.int64),
        readonly(getattr(source, table), np.float64 if table == "values" else np.int32),
        readonly(source.codes8, np.uint8),
        readonly(source.codes16, np.uint16),
        readonly(source.codes32, np.uint32),
    )


@dataclass(frozen=True)
class CodedLikelihoods:
    """Mixed per-sample representation; dense rows remain float64 without quantisation.

    widths[N]: 0=dense, 1/2/4=bytes per code; rows[N] selects the corresponding
    dense/codes array. offsets[N+1] bounds each sample's pairs/values table.
    All fields are ordinary numeric arrays, including during worker transport.
    """

    sites: int = record_field("state")
    widths: np.ndarray = record_field("state")
    rows: np.ndarray = record_field("state")
    offsets: np.ndarray = record_field("state")
    pairs: np.ndarray = record_field("obs", units="reads")
    values: np.ndarray = record_field("evidence", units="probability")
    codes8: np.ndarray = record_field("state")
    codes16: np.ndarray = record_field("state")
    codes32: np.ndarray = record_field("state")
    dense: np.ndarray = record_field("evidence", units="probability")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    @property
    def shape(self) -> tuple[int, int, int]:
        return len(self.widths), self.sites, 3

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float64)

    @property
    def nbytes(self) -> int:
        return sum(value.nbytes for value in vars(self).values() if isinstance(value, np.ndarray))

    def gather(self, samples: slice, columns: Any) -> np.ndarray:
        return gather_coded(self, samples, columns)

    def materialise(self, out: np.ndarray | None = None) -> np.ndarray:
        return gather_coded(self, slice(None), slice(None), out=out)

    def _slice_code_parts(
        self, lo: int, hi: int, *, include_likelihoods: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray | None, np.ndarray]:
        """Slice code arrays to [lo, hi) and compact per-sample codebooks whenever (hi - lo) < U_s."""
        n_sites = hi - lo
        widths = self.widths
        rows = self.rows
        offsets = self.offsets
        n_samples = len(widths)
        c8 = np.ascontiguousarray(self.codes8[:, lo:hi])
        c16 = np.ascontiguousarray(self.codes16[:, lo:hi])
        c32 = np.ascontiguousarray(self.codes32[:, lo:hi])
        counts = offsets[1:] - offsets[:-1] if n_samples else np.empty(0, dtype=np.int64)
        needs_compact = (
            n_samples > 0
            and isinstance(self.pairs, np.ndarray)
            and (not include_likelihoods or isinstance(self.values, np.ndarray))
            and bool(np.any((widths > 0) & (counts > n_sites)))
        )
        if not needs_compact:
            values = self.values if include_likelihoods else np.empty((0, 3), dtype=np.float64)
            return (
                _set_readonly(offsets),
                _set_readonly(self.pairs),
                _set_readonly(c8),
                _set_readonly(c16),
                _set_readonly(c32),
                False,
                None,
                _set_readonly(values),
            )
        new_offsets = np.empty(n_samples + 1, dtype=np.int64)
        new_offsets[0] = 0
        if n_sites == 0:
            new_offsets.fill(0)
            new_pairs = np.empty((0, 2), dtype=self.pairs.dtype)
            global_idx = np.empty(0, dtype=np.int64)
            values = np.empty((0, 3), dtype=np.float64)
        else:
            if c8.size and (not c8.flags.writeable or np.shares_memory(c8, self.codes8)):
                c8 = c8.copy()
            elif not c8.flags.writeable:
                c8 = c8.copy()
            if c16.size and (not c16.flags.writeable or np.shares_memory(c16, self.codes16)):
                c16 = c16.copy()
            elif not c16.flags.writeable:
                c16 = c16.copy()
            if c32.size and (not c32.flags.writeable or np.shares_memory(c32, self.codes32)):
                c32 = c32.copy()
            elif not c32.flags.writeable:
                c32 = c32.copy()
            max_entries = int(np.sum(np.minimum(counts, n_sites)[widths > 0]))
            global_buf = np.empty(max_entries, dtype=np.int64)
            total_used = int(
                _compact_coded_slice(
                    readonly(widths, np.uint8),
                    readonly(rows, np.int64),
                    readonly(offsets, np.int64),
                    c8,
                    c16,
                    c32,
                    new_offsets,
                    global_buf,
                )
            )
            global_idx = global_buf[:total_used].copy() if total_used * 2 < max_entries else global_buf[:total_used]
            new_pairs = np.ascontiguousarray(self.pairs[global_idx])
            values = (
                np.ascontiguousarray(self.values[global_idx])
                if include_likelihoods
                else np.empty((0, 3), dtype=np.float64)
            )
        return (
            _set_readonly(new_offsets),
            _set_readonly(new_pairs),
            _set_readonly(c8),
            _set_readonly(c16),
            _set_readonly(c32),
            True,
            global_idx,
            _set_readonly(values),
        )

    def _slice_sites_shared(self, lo: int, hi: int, *, include_likelihoods: bool) -> CodedLikelihoods:
        """Return a sliced CodedLikelihoods, sharing identical live code/pair arrays via weakref during pickling."""
        dense = (
            np.ascontiguousarray(self.dense[:, lo:hi])
            if include_likelihoods
            else np.empty((0, 0, 3), dtype=np.float64)
        )
        source_id = id(self)
        span = (lo, hi)
        empty_values = None if include_likelihoods else np.empty((0, 3), dtype=np.float64)
        hit_o = hit_p = hit_c8 = hit_c16 = hit_c32 = None
        hit_val: Any = None
        hit_g_idx: np.ndarray | None = None
        hit_val_holder: list[weakref.ref[np.ndarray] | None] | None = None
        with _SLICE_CACHE_LOCK:
            bucket = _SLICE_CACHE.get(source_id)
            if bucket is not None and bucket[0]() is self:
                spans = bucket[1]
                entry = spans.get(span)
                if entry is not None:
                    o_ref, p_ref, c8_ref, c16_ref, c32_ref, compacted, g_holder, val_holder, _ = entry
                    o_arr = o_ref()
                    p_arr = p_ref()
                    c8_arr = c8_ref()
                    c16_arr = c16_ref()
                    c32_arr = c32_ref()
                    if (
                        o_arr is not None
                        and p_arr is not None
                        and c8_arr is not None
                        and c16_arr is not None
                        and c32_arr is not None
                    ):
                        if not include_likelihoods:
                            hit_o, hit_p, hit_c8, hit_c16, hit_c32 = o_arr, p_arr, c8_arr, c16_arr, c32_arr
                            hit_val = empty_values
                        elif not compacted:
                            hit_o, hit_p, hit_c8, hit_c16, hit_c32 = o_arr, p_arr, c8_arr, c16_arr, c32_arr
                            hit_val = self.values
                        else:
                            val_ref = val_holder[0] if val_holder is not None else None
                            val_arr = val_ref() if val_ref is not None else None
                            if val_arr is not None:
                                hit_o, hit_p, hit_c8, hit_c16, hit_c32 = o_arr, p_arr, c8_arr, c16_arr, c32_arr
                                hit_val = val_arr
                            elif (
                                isinstance(self.values, np.ndarray)
                                and g_holder is not None
                                and g_holder[0] is not None
                            ):
                                hit_g_idx = g_holder[0]
                                g_holder[0] = None
                                hit_val_holder = val_holder
                                hit_o, hit_p, hit_c8, hit_c16, hit_c32 = o_arr, p_arr, c8_arr, c16_arr, c32_arr
                    elif spans.get(span) is entry:
                        spans.pop(span, None)
        if hit_o is not None:
            if hit_g_idx is not None:
                values = _set_readonly(np.ascontiguousarray(self.values[hit_g_idx]))
                if hit_val_holder is not None:
                    new_val_ref = weakref.ref(values)
                    with _SLICE_CACHE_LOCK:
                        hit_val_holder[0] = new_val_ref
            else:
                values = hit_val
            return CodedLikelihoods(
                sites=hi - lo,
                widths=self.widths,
                rows=self.rows,
                offsets=hit_o,
                pairs=hit_p,
                values=values,
                codes8=hit_c8,
                codes16=hit_c16,
                codes32=hit_c32,
                dense=dense,
            )
        o_arr, p_arr, c8_arr, c16_arr, c32_arr, compacted, g_idx, values = self._slice_code_parts(
            lo, hi, include_likelihoods=include_likelihoods
        )
        # Anchor entry eviction to an array freshly allocated for this slice (new_offsets when compacted,
        # else c8_arr — note _slice_sites_shared is only invoked for strict subslices so c8_arr is a new object).
        anchor = o_arr if compacted else c8_arr
        if isinstance(p_arr, np.ndarray) and anchor is not (self.offsets if compacted else self.codes8):
            key_ref = weakref.ref(anchor, lambda ref, sid=source_id, sp=span: _drop_slice_entry(ref, sid, sp))
            g_holder = [g_idx] if (compacted and not include_likelihoods) else None
            val_holder = [weakref.ref(values)] if (compacted and include_likelihoods) else ([None] if compacted else None)
            entry = (
                weakref.ref(o_arr),
                weakref.ref(p_arr),
                weakref.ref(c8_arr),
                weakref.ref(c16_arr),
                weakref.ref(c32_arr),
                compacted,
                g_holder,
                val_holder,
                key_ref,
            )
            src_ref = weakref.ref(self, lambda ref, sid=source_id: _drop_slice_source(ref, sid))
            new_spans: dict[tuple[int, int], tuple[Any, ...]] = {span: entry}
            new_bucket = (src_ref, new_spans)
            with _SLICE_CACHE_LOCK:
                bucket = _SLICE_CACHE.get(source_id)
                if bucket is None or bucket[0]() is not self:
                    _SLICE_CACHE[source_id] = new_bucket
                else:
                    spans = bucket[1]
                    spans[span] = entry
        return CodedLikelihoods(
            sites=hi - lo,
            widths=self.widths,
            rows=self.rows,
            offsets=o_arr,
            pairs=p_arr,
            values=values,
            codes8=c8_arr,
            codes16=c16_arr,
            codes32=c32_arr,
            dense=dense,
        )

    def slice_sites(
        self, start: int | None, stop: int | None, *, include_likelihoods: bool = True
    ) -> CodedLikelihoods:
        """Return a self-contained CodedLikelihoods restricted to site interval [start, stop)."""
        lo, hi, _ = slice(start, stop).indices(self.sites)
        if hi < lo:
            hi = lo
        dense = (
            np.ascontiguousarray(self.dense[:, lo:hi])
            if include_likelihoods
            else np.empty((0, 0, 3), dtype=np.float64)
        )
        offsets, pairs, c8, c16, c32, _, _, values = self._slice_code_parts(
            lo, hi, include_likelihoods=include_likelihoods
        )
        return CodedLikelihoods(
            sites=hi - lo,
            widths=self.widths,
            rows=self.rows,
            offsets=offsets,
            pairs=pairs,
            values=values,
            codes8=c8,
            codes16=c16,
            codes32=c32,
            dense=dense,
        )


def _axis_indices(indices: Any, length: int, axis_name: str) -> np.ndarray:
    if isinstance(indices, slice):
        return np.arange(*indices.indices(length), dtype=np.int64)
    arr = np.asarray(indices)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or len(arr) != length:
            raise IndexError(
                f"boolean index did not match indexed array along {axis_name} axis; "
                f"size is {length} but size of corresponding boolean axis is {arr.shape}"
            )
        return np.flatnonzero(arr)
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(arr.dtype, np.integer):
        raise IndexError(f"arrays used as indices must be of integer or boolean type, got {arr.dtype}")
    idx = np.asarray(arr, dtype=np.int64)
    if idx.ndim == 0:
        idx = idx.reshape(1)
    elif idx.ndim != 1:
        raise IndexError(f"{axis_name} index must be 1D, got shape {idx.shape}")
    lo = int(idx.min())
    hi = int(idx.max())
    if lo < 0:
        idx = np.where(idx < 0, idx + length, idx)
        lo = int(idx.min())
        hi = int(idx.max())
    if lo < 0 or hi >= length:
        bad = lo if lo < 0 else hi
        raise IndexError(f"index {bad} is out of bounds for {axis_name} axis with size {length}")
    return idx


def _columns(columns: Any, length: int) -> np.ndarray:
    return _axis_indices(columns, length, "site")


def _prepare_window_columns(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Deduplicate and sort window columns once per gather when unsorted or containing duplicates."""
    if len(columns) > 1 and np.any(columns[1:] <= columns[:-1]):
        selected, inverse = np.unique(columns, return_inverse=True)
        return selected, inverse
    return columns, None


def _read_rows_prepared(
    array: Any, samples: slice, columns: np.ndarray, prepared: tuple[np.ndarray, np.ndarray | None] | None
) -> np.ndarray:
    if isinstance(array, np.ndarray):
        return array[samples][:, columns]
    if prepared is None:
        return _read_rows(array, samples, columns)
    selected, inverse = prepared
    block = array.gather(samples, selected)
    return block if inverse is None else block[:, inverse]


def _gather_row_runs(
    array: Any,
    entries: list[tuple[int, int, int]],
    columns: np.ndarray,
    prepared: tuple[np.ndarray, np.ndarray | None] | None,
) -> list[tuple[int, int, np.ndarray]]:
    """Gather ``(target, sample, row)`` items from ``array`` by contiguous ascending ``row`` runs."""
    if not entries:
        return []
    if len(entries) == 1:
        target, sample, row = entries[0]
        return [(target, sample, _read_rows_prepared(array, slice(row, row + 1), columns, prepared)[0])]
    ordered = sorted(entries, key=lambda item: item[2])
    out: list[tuple[int, int, np.ndarray]] = []
    n = len(ordered)
    i = 0
    while i < n:
        r0 = ordered[i][2]
        r_prev = r0
        j = i + 1
        while j < n:
            rj = ordered[j][2]
            if rj == r_prev or rj == r_prev + 1:
                r_prev = rj
                j += 1
            else:
                break
        block = _read_rows_prepared(array, slice(r0, r_prev + 1), columns, prepared)
        for target, sample, row in ordered[i:j]:
            out.append((target, sample, block[row - r0]))
        i = j
    return out


def _read_rows(array: Any, samples: slice, columns: np.ndarray) -> np.ndarray:
    if isinstance(array, np.ndarray):
        return array[samples][:, columns]
    if len(columns) > 1 and np.any(columns[1:] <= columns[:-1]):
        selected, inverse = np.unique(columns, return_inverse=True)
        return array.gather(samples, selected)[:, inverse]
    return array.gather(samples, columns)


class TableProjection(Protocol):
    """Checkpoint dictionaries read only the requested local rows."""

    def gather_rows(self, first: int, last: int, indices: np.ndarray) -> np.ndarray: ...


def table_rows(table: np.ndarray | TableProjection, first: int, last: int, indices: np.ndarray) -> np.ndarray:
    return table[first:last][indices] if isinstance(table, np.ndarray) else table.gather_rows(first, last, indices)


def gather_coded(source: Any, samples: Any, columns: Any, *, out: np.ndarray | None = None) -> np.ndarray:
    """Used by resident sources and evidence-owned checkpoint windows alike."""
    selected = _axis_indices(samples, source.shape[0], "sample")
    columns = _columns(columns, source.shape[1])
    shape = (len(selected), len(columns), 3)
    result = np.empty(shape, dtype=np.float64) if out is None else out
    if result.shape != shape or result.dtype != np.float64:
        raise ValueError("GL projection requires a matching float64 destination")
    if not len(selected) or not len(columns):
        return result
    if resident_coded(source) and result.flags.c_contiguous:
        fn = _coded_rows if len(selected) * len(columns) >= PARALLEL_GATHER_CELLS else _coded_rows_serial
        fn(
            *coded_arguments(source, "values"),
            readonly(source.dense, np.float64),
            readonly(selected, np.int64),
            readonly(columns, np.int64),
            result,
        )
        return result
    by_width: dict[int, list[tuple[int, int, int]]] = {}
    for target, sample in enumerate(selected.tolist()):
        width = int(source.widths[sample])
        row = int(source.rows[sample])
        by_width.setdefault(width, []).append((target, sample, row))
    prepared = None if resident_coded(source) else _prepare_window_columns(columns)
    dense_entries = by_width.get(0)
    if dense_entries:
        for target, _, row_vals in _gather_row_runs(source.dense, dense_entries, columns, prepared):
            result[target] = row_vals
    resident_values = isinstance(source.values, np.ndarray)
    pending: list[tuple[int, int, int, np.ndarray]] = []
    for width in (1, 2, 4):
        entries = by_width.get(width)
        if not entries:
            continue
        codes = getattr(source, _WIDTH_ATTR[width])
        for target, sample, indices in _gather_row_runs(codes, entries, columns, prepared):
            first = int(source.offsets[sample])
            last = int(source.offsets[sample + 1])
            if resident_values:
                result[target] = source.values[first:last][indices]
            else:
                pending.append((first, last, target, indices))
    if pending:
        pending.sort(key=lambda item: item[0])
        for idx, (first, last, target, indices) in enumerate(pending):
            result[target] = table_rows(source.values, first, last, indices)
            pending[idx] = (0, 0, 0, np.empty(0, dtype=np.uint8))
    return result


def gather_likelihoods(source: Any, columns: Any, samples: Any = slice(None)) -> np.ndarray:
    """The same ordered float64 projection for dense, coded and window sources."""
    if isinstance(source, np.ndarray):
        if (
            (isinstance(samples, slice) or isinstance(columns, slice))
            and not (isinstance(samples, (int, np.integer)) or (isinstance(samples, np.ndarray) and samples.ndim == 0))
            and not (isinstance(columns, (int, np.integer)) or (isinstance(columns, np.ndarray) and columns.ndim == 0))
        ):
            return np.ascontiguousarray(source[samples, columns], dtype=np.float64)
        s_idx = _axis_indices(samples, source.shape[0], "sample")
        c_idx = _columns(columns, source.shape[1])
        return np.ascontiguousarray(source[np.ix_(s_idx, c_idx)], dtype=np.float64)
    return source.gather(samples, columns)


class _ForwardedAttribute:
    """Non-data descriptor delegating a read-only attribute to ``self.source`` unless set on the instance."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        if instance is None:
            return self
        source = getattr(instance, "source", None)
        return None if source is None else getattr(source, self._name, None)


class LikelihoodView:
    """A borrowed view of a contig's genotype likelihoods that a science module transforms on every gather (the
    observation law's allele-loss channel, science.shared.observation.MissedLikelihoods): ``shape`` and
    ``gather(samples, columns)`` as a coded source, accepted wherever a CodedLikelihoods is."""

    shape: tuple[int, int, int]
    contamination_weights = _ForwardedAttribute("contamination_weights")

    def gather(self, samples: slice, columns: Any) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class FounderLikelihoods(LikelihoodView):
    """Founder-only projection, mixing each normalized triple with an uninformative observation.

    The sample's own likelihoods and its read counts remain available on the source.
    The same view can wrap corrected likelihoods during founder refit.
    """

    def __init__(self, source, weights):
        self.source = source
        self.weights = weights
        self.shape = source.shape
        self.dtype = np.dtype(np.float64)

    def gather(self, samples, columns):
        values = gather_likelihoods(self.source, columns, samples)
        selected = _axis_indices(samples, self.shape[0], "sample")
        w = self.weights[selected]
        partial = np.flatnonzero((w > 0.0) & (w < 1.0))
        if len(partial):
            # Dense slices can alias the evidence. Coded gathers own their buffer.
            if not isinstance(self.source, CodedLikelihoods):
                values = values.copy()
            for i in partial:
                values[i] *= w[i]
                values[i] += (1.0 - w[i]) / 3.0
        return values


def founder_likelihoods(source, weights):
    """Keep the zero-copy path for binary weights. The observation mask excludes zero-weight rows."""
    if weights is None or isinstance(source, FounderLikelihoods):
        return source
    if not np.any((weights > 0.0) & (weights < 1.0)):
        return source
    return FounderLikelihoods(source, weights)


def _restore_likelihood_slice(compact: CodedLikelihoods) -> LikelihoodSlice:
    return LikelihoodSlice(compact, 0, compact.sites)


@dataclass(frozen=True)
class LikelihoodSlice:
    """A cheap site interval, kept lazy when discovery declares all contig tasks.

    When pickled across worker boundaries (/dev/shm transport), slices a resident
    CodedLikelihoods down to [start, stop) so only the interval's codes/dense columns
    are serialised rather than the full contig.
    """

    source: CodedLikelihoods
    start: int
    stop: int

    def _bounds(self) -> tuple[int, int]:
        sites = self.source.shape[1]
        lo = max(0, min(sites, self.start))
        hi = max(lo, min(sites, self.stop))
        return lo, hi

    @property
    def shape(self) -> tuple[int, int, int]:
        lo, hi = self._bounds()
        return self.source.shape[0], hi - lo, 3

    @property
    def dtype(self) -> np.dtype:
        return self.source.dtype

    @property
    def nbytes(self) -> int:
        return 0  # borrowed source; no interval payload has been materialised

    @property
    def contamination_weights(self) -> np.ndarray | None:
        return getattr(self.source, "contamination_weights", None)

    def gather(self, samples: Any, columns: Any) -> np.ndarray:
        lo, hi = self._bounds()
        columns = _columns(columns, hi - lo)
        return self.source.gather(samples, lo + columns)

    def __reduce__(self):
        source = self.source
        lo, hi = self._bounds()
        while isinstance(source, LikelihoodSlice):
            base_lo, base_hi = source._bounds()
            lo = min(base_hi, base_lo + lo)
            hi = min(base_hi, base_lo + hi)
            source = source.source
        if isinstance(source, FounderLikelihoods):
            # Keep transport bounded to the requested discovery block.
            block = slice_likelihoods(source.source, lo, hi)
            return (LikelihoodSlice, (FounderLikelihoods(block, source.weights), 0, hi - lo))
        if isinstance(source, CodedLikelihoods) and (lo > 0 or hi < source.sites):
            return (_restore_likelihood_slice, (source._slice_sites_shared(lo, hi, include_likelihoods=True),))
        return (LikelihoodSlice, (source, lo, hi))


def slice_likelihoods(source: Any, start: int | None, stop: int | None) -> np.ndarray | LikelihoodSlice:
    if isinstance(source, np.ndarray):
        return source[:, start:stop]
    if isinstance(source, LikelihoodSlice):
        base_lo, base_hi = source._bounds()
        lo, hi, _ = slice(start, stop).indices(base_hi - base_lo)
        if hi < lo:
            hi = lo
        return LikelihoodSlice(source.source, base_lo + lo, base_lo + hi)
    lo, hi, _ = slice(start, stop).indices(source.shape[1])
    if hi < lo:
        hi = lo
    return LikelihoodSlice(source, lo, hi)


# Operational projection allowance, independent of evidence storage admission.
LIKELIHOOD_WORKSPACE_BYTES = 8 * 1024 * 1024


def likelihood_window_sites(source: CodedLikelihoods, maximum: int = 2048) -> int:
    """Bound GL/mask tiles and per-row lookup scratch by an 8 MiB workspace.

    Joint codebooks can save storage while exceeding GL-only dense bytes. Tile
    size therefore depends on the projection's dimensions, never storage savings.
    One site is always processed, even if its sample axis exceeds the allowance;
    this is a workspace target, not a cap on samples, sites or scientific work.
    """
    samples = source.shape[0]
    return max(1, min(maximum, LIKELIHOOD_WORKSPACE_BYTES // (25 * samples + 128)))
