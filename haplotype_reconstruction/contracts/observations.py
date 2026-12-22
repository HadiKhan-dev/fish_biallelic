"""Exact read counts and observation flags backed by the GL pair dictionary.

Only fallback rows own dense arrays. Views borrow the same GL codes/pairs; no
implicit ndarray conversion can accidentally expand a whole contig.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from .likelihoods import (
    PARALLEL_GATHER_CELLS,
    _WIDTH_ATTR,
    CodedLikelihoods,
    _axis_indices,
    _coded_counts,
    _coded_counts_serial,
    _coded_flags,
    _coded_flags_serial,
    _columns,
    _gather_row_runs,
    _prepare_window_columns,
    coded_arguments,
    readonly,
    resident_coded,
    table_rows,
)
from .roles import freeze_record_arrays, record_field

ObservationKind = Literal["counts", "observed"]


def gather_pairs(source: Any, dense: Any, kind: ObservationKind, samples: Any, columns: Any) -> np.ndarray:
    selected = _axis_indices(samples, len(source.widths), "sample")
    columns = _columns(columns, source.sites)
    shape = (len(selected), len(columns)) + ((2,) if kind == "counts" else ())
    result: np.ndarray = np.empty(shape, dtype=np.int32 if kind == "counts" else np.bool_)
    if not len(selected) or not len(columns):
        return result
    if (
        isinstance(dense, np.ndarray)
        and isinstance(source.pairs, np.ndarray)
        and resident_coded(source)
    ):
        parallel = len(selected) * len(columns) >= PARALLEL_GATHER_CELLS
        if kind == "observed":
            fn = _coded_flags if parallel else _coded_flags_serial
            fn(
                *coded_arguments(source, "pairs"),
                readonly(dense, np.bool_),
                readonly(selected, np.int64),
                readonly(columns, np.int64),
                result,
            )
            return result
        fn_cnt = _coded_counts if parallel else _coded_counts_serial
        fn_cnt(
            *coded_arguments(source, "pairs"),
            readonly(dense, np.int32),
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
    need_window_plan = not isinstance(dense, np.ndarray) or any(
        w in by_width and not isinstance(getattr(source, _WIDTH_ATTR[w]), np.ndarray) for w in (1, 2, 4)
    )
    prepared = _prepare_window_columns(columns) if need_window_plan else None
    # Batch per backing array (dense, codes8, codes16, codes32, then pairs in ascending offset order)
    # so windowed gathers never alternate across distinct ArrayReader buffer groups.
    dense_entries = by_width.get(0)
    if dense_entries:
        for target, _, row_vals in _gather_row_runs(dense, dense_entries, columns, prepared):
            result[target] = row_vals
    resident_pairs = isinstance(source.pairs, np.ndarray)
    pending: list[tuple[int, int, int, np.ndarray]] = []
    n_cols = len(columns)
    for width in (1, 2, 4):
        entries = by_width.get(width)
        if not entries:
            continue
        codes = getattr(source, _WIDTH_ATTR[width])
        for target, sample, indices in _gather_row_runs(codes, entries, columns, prepared):
            first = int(source.offsets[sample])
            last = int(source.offsets[sample + 1])
            if resident_pairs:
                if kind == "observed" and last - first <= n_cols:
                    table = source.pairs[first:last]
                    flags = (table[:, 0] != 0) | (table[:, 1] != 0)
                    result[target] = flags[indices]
                else:
                    pairs = source.pairs[first:last][indices]
                    result[target] = pairs if kind == "counts" else (pairs[:, 0] != 0) | (pairs[:, 1] != 0)
            else:
                pending.append((first, last, target, indices))
    if pending:
        pending.sort(key=lambda item: item[0])
        for idx, (first, last, target, indices) in enumerate(pending):
            pairs = table_rows(source.pairs, first, last, indices)
            result[target] = pairs if kind == "counts" else (pairs[:, 0] != 0) | (pairs[:, 1] != 0)
            pending[idx] = (0, 0, 0, np.empty(0, dtype=np.uint8))
    return result


def _restore_pair_array(
    compact: CodedLikelihoods,
    dense: np.ndarray,
    kind: ObservationKind,
    excluded: np.ndarray | None,
) -> PairArray:
    return PairArray(compact, dense, kind, excluded, 0, compact.sites)


@dataclass(frozen=True)
class PairArray:
    """Read-only logical counts or mask, with optional founder exclusions/site view.

    source borrows the GL dictionary/codes. dense owns only fallback sample rows;
    a mask view never retains fallback counts. Founder exclusions affect mask
    gathers only, without changing raw GL/counts or copying N by L flags.
    """

    source: CodedLikelihoods = record_field("evidence")
    dense: np.ndarray = record_field("obs")
    kind: ObservationKind = record_field("state")
    excluded: np.ndarray | None = record_field("state", default=None)
    start: int = record_field("state", default=0)
    stop: int | None = record_field("state", default=None)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def _bounds(self) -> tuple[int, int]:
        sites = self.source.sites
        lo = max(0, min(sites, self.start))
        hi = sites if self.stop is None else max(lo, min(sites, self.stop))
        return lo, hi

    @property
    def shape(self) -> tuple[int, ...]:
        lo, hi = self._bounds()
        return (len(self.source.widths), hi - lo) + ((2,) if self.kind == "counts" else ())

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.int32 if self.kind == "counts" else np.bool_)

    @property
    def nbytes(self) -> int:
        return self.dense.nbytes  # dictionary/codes are borrowed from likelihoods

    def __reduce__(self):
        if isinstance(self.source, CodedLikelihoods) and isinstance(self.dense, np.ndarray):
            lo, hi = self._bounds()
            if lo > 0 or hi < self.source.sites:
                compact = self.source._slice_sites_shared(lo, hi, include_likelihoods=False)
                compact_dense = np.ascontiguousarray(self.dense[:, lo:hi])
                return (_restore_pair_array, (compact, compact_dense, self.kind, self.excluded))
            return (PairArray, (self.source, self.dense, self.kind, self.excluded, lo, hi))
        return (PairArray, (self.source, self.dense, self.kind, self.excluded, self.start, self.stop))

    def gather(self, samples: Any, columns: Any) -> np.ndarray:
        lo, hi = self._bounds()
        columns = lo + _columns(columns, hi - lo)
        result = gather_pairs(self.source, self.dense, self.kind, samples, columns)
        if self.excluded is not None and self.kind == "observed":
            selected = _axis_indices(samples, self.shape[0], "sample")
            result[self.excluded[selected]] = False
        return result

    def __getitem__(self, selection: Any) -> np.ndarray:
        # Existing sample/site projections stay explicit dense kernel inputs.
        parts = selection if isinstance(selection, tuple) else (selection,)
        ndim = 3 if self.kind == "counts" else 2
        if len(parts) > ndim:
            raise IndexError(f"too many indices for array: array is {ndim}-dimensional, but {len(parts)} were indexed")
        samples = parts[0] if len(parts) >= 1 else slice(None)
        columns = parts[1] if len(parts) >= 2 else slice(None)
        tail = parts[2:]
        sample_scalar = isinstance(samples, (int, np.integer)) and not isinstance(samples, (bool, np.bool_))
        site_scalar = isinstance(columns, (int, np.integer)) and not isinstance(columns, (bool, np.bool_))
        if sample_scalar:
            sample = int(samples)
            if sample < 0:
                sample += self.shape[0]
            if not 0 <= sample < self.shape[0]:
                raise IndexError(sample)
            samples = slice(sample, sample + 1)
        if site_scalar:
            site = int(columns)
            if site < 0:
                site += self.shape[1]
            if not 0 <= site < self.shape[1]:
                raise IndexError(site)
            columns = np.asarray([site], dtype=np.int64)
        both_fancy = (
            not sample_scalar
            and not site_scalar
            and not isinstance(samples, slice)
            and not isinstance(columns, slice)
        )
        if both_fancy:
            s_idx = _axis_indices(samples, self.shape[0], "sample")
            c_idx = _columns(columns, self.shape[1])
            s_b, c_b = np.broadcast_arrays(s_idx, c_idx)
            tail_shape = (2,) if self.kind == "counts" else ()
            if s_b.size == 0:
                result = np.empty(s_b.shape + tail_shape, dtype=self.dtype)
            else:
                s_flat = s_b.ravel()
                c_flat = c_b.ravel()
                order = np.argsort(s_flat, kind="stable")
                s_sorted = s_flat[order]
                c_sorted = c_flat[order]
                cuts = np.flatnonzero(s_sorted[1:] != s_sorted[:-1]) + 1
                starts = np.r_[0, cuts]
                stops = np.r_[cuts, len(s_sorted)]
                out_flat = np.empty((len(s_sorted),) + tail_shape, dtype=self.dtype)
                for a, b in zip(starts.tolist(), stops.tolist(), strict=True):
                    sample = int(s_sorted[a])
                    out_flat[order[a:b]] = self.gather(slice(sample, sample + 1), c_sorted[a:b])[0]
                result = out_flat.reshape(s_b.shape + tail_shape)
        else:
            result = self.gather(samples, columns)
            if site_scalar:
                result = result[:, 0]
            if sample_scalar:
                result = result[0]
        if tail:
            result = result[(slice(None),) * (result.ndim - 1) + tail]
        return result

    def materialise(self) -> np.ndarray:
        return self.gather(slice(None), slice(None))

    def mean(self, axis: int) -> np.ndarray:
        if self.kind != "observed" or axis not in (0, 1):
            raise ValueError("only observation-mask axis means are supported")
        counts = observation_counts(self, axis)
        return counts / self.shape[axis]


def observation_counts(observed: Any, axis: int = 1, *, rows: tuple[int, int] | None = None) -> np.ndarray:
    """Exact int64 positive-depth counts without a whole-contig mask projection.

    ``rows`` (first, stop; axis 1 only) restricts totals to samples first..stop-1.
    Independent sample ranges can be read concurrently."""
    if axis not in (0, 1):
        raise ValueError(f"observation_counts axis must be 0 or 1, got {axis}")
    if rows is not None and axis != 1:
        raise ValueError("a sample range applies to per-sample totals (axis 1) only")
    if rows is None:
        first, stop = 0, observed.shape[0]
    else:
        first, stop, _ = slice(int(rows[0]), int(rows[1])).indices(observed.shape[0])
        if stop < first:
            stop = first
    if isinstance(observed, np.ndarray):
        subset = observed if rows is None else observed[first:stop]
        if subset.ndim == 3:
            if subset.size >= (1 << 20):
                if axis == 1:
                    return np.fromiter(
                        (int(np.count_nonzero((row[:, 0] != 0) | (row[:, 1] != 0))) for row in subset),
                        dtype=np.int64,
                        count=subset.shape[0],
                    )
                out = np.zeros(subset.shape[1], dtype=np.int64)
                for row in subset:
                    out += (row[:, 0] != 0) | (row[:, 1] != 0)
                return out
            subset = (subset[..., 0] != 0) | (subset[..., 1] != 0)
        return np.count_nonzero(subset, axis=axis)
    result = np.zeros(stop - first if axis == 1 else observed.shape[1], dtype=np.int64)
    if first == stop and axis == 1:
        return result
    if (
        isinstance(observed, PairArray)
        and observed.kind == "observed"  # Counts-kind arrays use the row-at-a-time route below.
        and isinstance(observed.dense, np.ndarray)
        and isinstance(observed.source.pairs, np.ndarray)
        and resident_coded(observed.source)
    ):
        # Gather all samples of a site window in one native call for exact integer counts.
        # Target at most 2^24 flags of scratch, allowing one site when N exceeds that target.
        window = max(1, min(65536, (1 << 24) // max(1, stop - first)))
        for left in range(0, observed.shape[1], window):
            right = min(observed.shape[1], left + window)
            block = observed.gather(slice(first, stop), np.arange(left, right, dtype=np.int64))
            if axis == 0:
                result[left:right] = np.count_nonzero(block, axis=0)
            else:
                result += np.count_nonzero(block, axis=1)
        return result
    # Count one contiguous sample row at a time. Checkpoint code arrays are
    # sample-major; cycling through every sample in each small site tile would
    # repeatedly evict/decompress the same large physical chunks.
    for sample in range(first, stop):
        for left in range(0, observed.shape[1], 65536):
            right = min(observed.shape[1], left + 65536)
            block = observed.gather(slice(sample, sample + 1), np.arange(left, right, dtype=np.int64))
            if block.ndim == 3:
                flags = (block[0, :, 0] != 0) | (block[0, :, 1] != 0)
            else:
                flags = block[0] if block.dtype == np.bool_ else (block[0] != 0)
            if axis == 0:
                result[left:right] += flags
            else:
                result[sample - first] += np.count_nonzero(flags)

    return result


def gather_observed(observed: Any, columns: Any, samples: Any = slice(None)) -> np.ndarray:
    if isinstance(observed, np.ndarray):
        if (
            (isinstance(samples, slice) or isinstance(columns, slice))
            and not (isinstance(samples, (int, np.integer)) or (isinstance(samples, np.ndarray) and samples.ndim == 0))
            and not (isinstance(columns, (int, np.integer)) or (isinstance(columns, np.ndarray) and columns.ndim == 0))
        ):
            return np.ascontiguousarray(observed[samples, columns], dtype=np.bool_)
        s_idx = _axis_indices(samples, observed.shape[0], "sample")
        c_idx = _columns(columns, observed.shape[1])
        return np.ascontiguousarray(observed[np.ix_(s_idx, c_idx)], dtype=np.bool_)
    return observed.gather(samples, columns)


def slice_observed(observed: Any, start: int | None, stop: int | None) -> Any:
    if isinstance(observed, np.ndarray):
        return observed[:, start:stop]
    base_lo, base_hi = observed._bounds() if isinstance(observed, PairArray) else (observed.start, observed.start + observed.shape[1])
    lo, hi, _ = slice(start, stop).indices(base_hi - base_lo)
    if hi < lo:
        hi = lo
    return replace(observed, start=base_lo + lo, stop=base_lo + hi)


def pair_views(likelihoods: CodedLikelihoods, counts: np.ndarray) -> tuple[PairArray, PairArray]:
    """Build only fallback count/mask rows; raw coded observations live in pairs."""
    fallback = np.ascontiguousarray(counts[likelihoods.widths == 0], dtype=np.int32)
    observed = (fallback[:, :, 0] != 0) | (fallback[:, :, 1] != 0)
    fallback.flags.writeable = observed.flags.writeable = False
    return PairArray(likelihoods, fallback, "counts"), PairArray(likelihoods, observed, "observed")


def dense_observed(observed: Any) -> np.ndarray:
    return observed if isinstance(observed, np.ndarray) else observed.materialise()
