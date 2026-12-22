"""Checked windows of C-contiguous numeric arrays in an existing codec payload.

Only metadata is decoded at open. A gather reads contiguous sample rows at selected columns (and all trailing
axes). Each needed chunk is decoded in full and sliced with NumPy: no library partial-range decoder is used.
The decoded-chunk cache is bounded, shared by the selected arrays, and discarded when the reader closes.
"""

from __future__ import annotations

import bisect
import zlib
from collections import OrderedDict

import numpy as np

from . import codec

# Default decoded-chunk budget per reader (one codec-sized chunk for a single opened array group);
# when a reader opens multiple distinct buffer groups, the default scales to the sum of each group's
# max raw chunk size (each clamped to codec._CHUNK_BYTES, across the top _MAX_CACHE_GROUPS groups) so
# alternating gathers across arrays do not thrash a single slot without inflating for small groups.
# During eviction under the default scaled budget, each group is also retained at most max(base, peak)
# so a single sweeping group cannot hoard another group's slot.
# One oversized chunk is allowed alone; compressed input is transient while decoding.
CACHE_BYTES = codec._CHUNK_BYTES
_MAX_CACHE_GROUPS = 8
# Coalesce nearby requested columns across small gaps without reading/allocating whole chromosome spans.
_COALESCE_GAP_BYTES = 4 << 10
_MAX_COALESCED_RUN_BYTES = 256 << 10


def _coalesce_column_runs(columns: np.ndarray, cell_bytes: int) -> list[tuple[int, int, int, int, np.ndarray | None]]:
    """Partition strictly increasing column indices into bounded read runs.

    Contiguous runs copy directly without scratch (``rel is None``). Small gaps up to
    ``_COALESCE_GAP_BYTES`` are coalesced up to ``_MAX_COALESCED_RUN_BYTES`` per non-contiguous
    run; larger gaps split into separate runs so sparse queries skip intervening chunks and avoid
    whole-chromosome scratch allocations.
    """
    n = len(columns)
    if n == 0:
        return []
    left, right = int(columns[0]), int(columns[-1]) + 1
    if right - left == n:
        return [(left, right, 0, n, None)]
    max_gap_cols = _COALESCE_GAP_BYTES // max(1, cell_bytes)
    max_span_cols = max(1, _MAX_COALESCED_RUN_BYTES // max(1, cell_bytes))
    diffs = np.diff(columns)
    splits = np.flatnonzero(diffs > max_gap_cols + 1) + 1
    boundaries = (0, *splits.tolist(), n)
    runs: list[tuple[int, int, int, int, np.ndarray | None]] = []
    for s0, s1 in zip(boundaries[:-1], boundaries[1:], strict=True):
        seg = columns[s0:s1]
        seg_left, seg_right = int(seg[0]), int(seg[-1]) + 1
        if seg_right - seg_left == s1 - s0:
            runs.append((seg_left, seg_right, s0, s1, None))
        elif seg_right - seg_left <= max_span_cols:
            runs.append((seg_left, seg_right, s0, s1, seg - seg_left))
        else:
            pos = s0
            while pos < s1:
                limit = int(columns[pos]) + max_span_cols
                nxt = pos + int(np.searchsorted(columns[pos:s1], limit, side="left"))
                nxt = min(s1, max(pos + 1, nxt))
                sub = columns[pos:nxt]
                sub_left, sub_right = int(sub[0]), int(sub[-1]) + 1
                rel = None if sub_right - sub_left == nxt - pos else (sub - sub_left)
                runs.append((sub_left, sub_right, pos, nxt, rel))
                pos = nxt
    return runs


class WindowArray:
    """One C-contiguous array's shape/dtype and bounded gathers over its first two axes.

    Returned arrays own their storage. The source reader must remain open throughout a gather.
    """

    def __init__(self, reader, shape, dtype, group, offset):
        self.reader, self.shape, self.dtype = reader, tuple(shape), np.dtype(dtype)
        self.group, self.offset = group, offset

    def __len__(self):
        return self.shape[0]

    def sample_tiles(self, samples, maximum):
        """Contiguous sample tiles whose full rows share one physical chunk.

        A row crossing a chunk boundary stands alone, so its site windows walk
        forward through chunks. This is an I/O traversal choice, not a sample cap.
        """
        first, stop, step = samples.indices(self.shape[0])
        if step != 1:
            raise ValueError("window reads require a contiguous sample slice")
        if first >= stop:
            return
        row_bytes = self.shape[1] * self.dtype.itemsize * int(np.prod(self.shape[2:], dtype=np.int64))
        if not row_bytes:
            yield slice(first, stop)
            return
        chunks, starts = self.reader.groups[self.group]
        while first < stop:
            begin = self.offset + first * row_bytes
            index = bisect.bisect_right(starts, begin) - 1
            end = starts[index] + chunks[index][0]
            rows = max(1, (end - begin) // row_bytes)
            last = min(stop, first + min(max(1, maximum), rows))
            yield slice(first, last)
            first = last

    def _sample_ranges(self, start: int, stop: int, row_bytes: int, col_byte_offset: int):
        """Yield contiguous ``range`` slices covering ``[start, stop)`` with already-cached chunks first.

        Visiting currently resident chunks before triggering evictions breaks LRU/Belady thrashing when repeated
        gathers sweep across a multi-chunk array larger than ``CACHE_BYTES``, while writing exact output rows.
        """
        n_rows = stop - start
        if n_rows <= 1 or self.group is None or row_bytes <= 0:
            yield range(start, stop)
            return
        cache = self.reader.cache
        if not cache or not self.reader._group_counts.get(self.group, 0):
            yield range(start, stop)
            return
        chunks, starts = self.reader.groups[self.group]
        if len(chunks) <= 1:
            yield range(start, stop)
            return
        if row_bytes < chunks[0][0]:
            hits: list[range] = []
            misses: list[range] = []
            for tile in self.sample_tiles(slice(start, stop), n_rows):
                t_start, t_stop = tile.start, tile.stop
                probe = self.offset + t_start * row_bytes + col_byte_offset
                chunk_idx = bisect.bisect_right(starts, probe) - 1
                (hits if (self.group, chunk_idx) in cache else misses).append(range(t_start, t_stop))
            yield from hits
            yield from misses
            return
        first_idx = bisect.bisect_right(starts, self.offset + start * row_bytes + col_byte_offset) - 1
        last_idx = bisect.bisect_right(starts, self.offset + (stop - 1) * row_bytes + col_byte_offset) - 1
        if (self.group, last_idx) in cache and (self.group, first_idx) not in cache:
            yield range(stop - 1, start - 1, -1)
            return
        yield range(start, stop)

    def _normalize_columns(self, columns) -> np.ndarray:
        if isinstance(columns, slice):
            return np.arange(*columns.indices(self.shape[1]), dtype=np.int64)
        raw_columns = np.asarray(columns)
        if raw_columns.ndim != 1:
            raise ValueError("window reads require a 1D column index array")
        if raw_columns.dtype == np.bool_:
            if len(raw_columns) != self.shape[1]:
                raise IndexError(
                    f"boolean column mask length {len(raw_columns)} does not match width {self.shape[1]}"
                )
            return np.flatnonzero(raw_columns).astype(np.int64, copy=False)
        if raw_columns.size == 0 and not isinstance(columns, np.ndarray):
            return np.empty(0, dtype=np.int64)
        if raw_columns.dtype.kind not in "iu":
            raise TypeError(f"window column indices must be integers or a boolean mask, not {raw_columns.dtype}")
        return raw_columns.astype(np.int64, copy=False)

    def gather(self, samples, columns):
        """Contiguous sample slice x column indices (any order, duplicates allowed) x all trailing axes, in C order."""
        if self.reader.closed:
            raise ValueError("window reader is closed")
        start, stop, step = samples.indices(self.shape[0])
        if step != 1:
            raise ValueError("window reads require a contiguous sample slice")
        n_rows = max(0, stop - start)
        width = self.shape[1]
        contiguous_left: int | None = None
        if isinstance(columns, slice) and columns.step in (None, 1):
            c_left, c_right, _ = columns.indices(width)
            n_cols = max(0, c_right - c_left)
            contiguous_left = c_left
        else:
            columns = self._normalize_columns(columns)
            n_cols = len(columns)
            if n_cols:
                if np.any(columns < 0):
                    columns = np.where(columns < 0, columns + width, columns)
                if np.any((columns < 0) | (columns >= width)):
                    raise IndexError("window column index out of bounds")
        result = np.empty((n_rows, n_cols, *self.shape[2:]), dtype=self.dtype)
        if not result.nbytes:
            return result
        cell_bytes = self.dtype.itemsize * int(np.prod(self.shape[2:], dtype=np.int64))
        row_bytes = width * cell_bytes
        if contiguous_left is None:
            strictly_increasing = n_cols <= 1 or bool(np.all(np.diff(columns) > 0))
            if strictly_increasing and int(columns[-1]) - int(columns[0]) + 1 == n_cols:
                contiguous_left = int(columns[0])
        else:
            strictly_increasing = True
        if contiguous_left is not None:
            left_bytes = contiguous_left * cell_bytes
            span_bytes = n_cols * cell_bytes
            for span in self._sample_ranges(start, stop, row_bytes, left_bytes):
                for sample in span:
                    begin = self.offset + sample * row_bytes + left_bytes
                    self.reader.read_range(
                        self.group, begin, begin + span_bytes, memoryview(result[sample - start]).cast("B")
                    )
            return result
        if strictly_increasing:
            ordered = columns
            inverse = None
            row_unique = None
        else:
            ordered, inverse = np.unique(columns, return_inverse=True)
            row_unique = np.empty((len(ordered), *self.shape[2:]), dtype=self.dtype)
        runs = _coalesce_column_runs(ordered, cell_bytes)
        max_scratch_cols = max((col_right - col_left for col_left, col_right, _, _, rel in runs if rel is not None), default=0)
        scratch = np.empty((max_scratch_cols, *self.shape[2:]), dtype=self.dtype) if max_scratch_cols else None
        first_col_bytes = runs[0][0] * cell_bytes
        for span in self._sample_ranges(start, stop, row_bytes, first_col_bytes):
            for sample in span:
                row = sample - start
                row_base = self.offset + sample * row_bytes
                dest = result[row] if row_unique is None else row_unique
                for col_left, col_right, out_lo, out_hi, rel in runs:
                    begin = row_base + col_left * cell_bytes
                    end_byte = row_base + col_right * cell_bytes
                    if rel is None:
                        self.reader.read_range(self.group, begin, end_byte, memoryview(dest[out_lo:out_hi]).cast("B"))
                    else:
                        buf = scratch[: col_right - col_left]
                        self.reader.read_range(self.group, begin, end_byte, memoryview(buf).cast("B"))
                        np.take(buf, rel, axis=0, out=dest[out_lo:out_hi])
                if row_unique is not None:
                    np.take(row_unique, inverse, axis=0, out=result[row])
        return result

    def gather_many(self, samples, column_groups) -> list[np.ndarray]:
        """Gather multiple column selections in a single chunk-amortized pass; each returned array owns its storage."""
        if self.reader.closed:
            raise ValueError("window reader is closed")
        groups = [self._normalize_columns(group) for group in column_groups]
        if not groups:
            return []
        if len(groups) == 1:
            return [self.gather(samples, groups[0])]
        combined = self.gather(samples, np.concatenate(groups))
        out: list[np.ndarray] = []
        pos = 0
        for group in groups:
            nxt = pos + len(group)
            part = np.ascontiguousarray(combined[:, pos:nxt])
            if not part.flags.owndata:
                part = part.copy()
            out.append(part)
            pos = nxt
        return out


class ArrayReader:
    """Arrays of a dict payload, read through one open handle (owned by CheckpointFile.open_arrays).

    The format is codec's existing checked chunks. A miss reads/checks and fully decodes one compressed chunk.
    The LRU is charged by decoded bytes, evicting before allocation; one oversized chunk may stand alone.
    The compressed input is transient. Decoding uses one Blosc thread; callers parallelise numerical work after
    gathering, without nested I/O teams.
    """

    def __init__(
        self,
        handle,
        start,
        end,
        metadata_offset,
        expected_buffers,
        keys,
        nthreads,
        context,
        *,
        path=(),
        check=None,
        cache_bytes: int | None = None,
    ):
        self.handle, self.context = handle, context
        self.closed = False
        self.groups, self.cache, self.cache_bytes = [], OrderedDict(), 0
        self._blob_cache: OrderedDict[tuple[int, int], bytes] = OrderedDict()
        self._blob_cache_bytes = 0
        self._cache_limit_override = None if cache_bytes is None else max(0, int(cache_bytes))
        self._group_counts: dict[int, int] = {}
        self._group_bytes: dict[int, int] = {}
        self._group_tick: dict[int, int] = {}
        self._last_key: tuple[int, int] | None = None
        self._switch_tick = 0
        handle.seek(start)
        locations = []
        for descriptors, offsets, total, n_chunks in codec._buffer_group_headers(
            handle, metadata_offset, expected_buffers
        ):
            chunks = codec._chunk_layout(handle, total, n_chunks, metadata_offset, "buffer group")
            raw_starts, position = [], 0
            for chunk in chunks:
                raw_starts.append(position)
                position += chunk[0]
            group = len(self.groups)
            self.groups.append((chunks, raw_starts))
            for _descriptor, offset in zip(descriptors, offsets, strict=False):
                locations.append((group, offset))
        with codec._open_metadata(handle, end, nthreads) as metadata:
            record = codec._unpickle(metadata, codec._PlaceholderBuffers(expected_buffers))
            if check is not None:
                check(record)
            payload = codec._select_path(record, path, context)
        self.arrays = {}
        for key in keys:
            array = payload[key]
            if isinstance(array, codec._PLACEHOLDER_TYPES):
                is_c = array.order == "C" or array.nbytes == 0 or sum(1 for d in array.shape if d > 1) <= 1
                if array.dtype.hasobject or array.ndim < 2 or not is_c:
                    raise TypeError(
                        f"{context}: window item {key!r} must be a C-contiguous numeric array with >=2 axes"
                    )
                group, offset = locations[array.index] if array.nbytes else (None, 0)
                self.arrays[key] = WindowArray(self, array.shape, array.dtype, group, offset)
            else:
                raise TypeError(f"{context}: window item {key!r} must be a C-contiguous numeric array with >=2 axes")
        selected_groups = {w.group for w in self.arrays.values() if w.group is not None}
        self._n_groups = len(selected_groups)
        self._group_peaks: dict[int, int] = {
            g: max((c[0] for c in self.groups[g][0]), default=0) for g in selected_groups
        }
        self._selected_group_peaks: tuple[int, ...] = tuple(
            sorted((p for p in self._group_peaks.values() if p > 0), reverse=True)
        )

    def _effective_cache_bytes(self) -> int:
        if self._cache_limit_override is not None:
            return self._cache_limit_override
        base = int(CACHE_BYTES)
        chunk_cap = int(codec._CHUNK_BYTES)
        if self._n_groups > 1 and chunk_cap > 0 and base >= chunk_cap:
            return max(base, sum(min(chunk_cap, p) for p in self._selected_group_peaks[:_MAX_CACHE_GROUPS]))
        return base

    def _evict_key(self, victim: tuple[int, int]) -> None:
        discarded = self.cache.pop(victim)
        vg = victim[0]
        rem = self._group_counts.get(vg, 0) - 1
        if rem <= 0:
            self._group_counts.pop(vg, None)
            self._group_bytes.pop(vg, None)
        else:
            self._group_counts[vg] = rem
            self._group_bytes[vg] = self._group_bytes.get(vg, 0) - discarded.nbytes
        self.cache_bytes -= discarded.nbytes
        del discarded

    def _blob_cache_limit(self, limit: int | None = None) -> int:
        cap = self._effective_cache_bytes() if limit is None else limit
        return min(256 << 20, cap // 2) if cap > 0 else 0

    def set_cache_bytes(self, cache_bytes: int | None) -> None:
        """Override (or restore, when ``None``) the decoded-chunk cache budget and evict excess entries."""
        self._cache_limit_override = None if cache_bytes is None else max(0, int(cache_bytes))
        limit = self._effective_cache_bytes()
        base = int(CACHE_BYTES)
        if self._cache_limit_override is None and limit > base:
            for grp in list(self._group_bytes):
                grp_limit = min(limit, max(base, self._group_peaks.get(grp, 0)))
                while self._group_counts.get(grp, 0) > 1 and self._group_bytes.get(grp, 0) > grp_limit:
                    self._evict_key(next(k for k in self.cache if k[0] == grp))
        while self.cache and self.cache_bytes > limit:
            self._evict_key(next(iter(self.cache)))
        blob_limit = self._blob_cache_limit(limit)
        while self._blob_cache and self._blob_cache_bytes > blob_limit:
            _k, evicted = self._blob_cache.popitem(last=False)
            self._blob_cache_bytes -= len(evicted)

    def __getitem__(self, key):
        return self.arrays[key]

    def close(self):
        self.closed = True
        self.cache.clear()
        self.cache_bytes = 0
        self._blob_cache.clear()
        self._blob_cache_bytes = 0
        self._group_counts.clear()
        self._group_bytes.clear()
        self._group_tick.clear()
        self._last_key = None
        self._switch_tick = 0

    def _get_verified_blob(self, group: int, index: int) -> bytes:
        """Return the CRC-verified compressed chunk bytes, caching in a bounded compressed-blob LRU."""
        key = (group, index)
        blob = self._blob_cache.get(key)
        if blob is not None:
            self._blob_cache.move_to_end(key)
            return blob
        _raw_size, compressed_size, checksum, payload_offset = self.groups[group][0][index]
        self.handle.seek(payload_offset)
        blob = codec._read_exact(self.handle, compressed_size, "window chunk")
        if zlib.crc32(blob) != checksum:
            raise ValueError(f"{self.context}: corrupt checkpoint: window chunk checksum mismatch")
        blob_limit = self._blob_cache_limit()
        if blob_limit and len(blob) <= blob_limit:
            while self._blob_cache and self._blob_cache_bytes + len(blob) > blob_limit:
                _k, evicted = self._blob_cache.popitem(last=False)
                self._blob_cache_bytes -= len(evicted)
            self._blob_cache[key] = blob
            self._blob_cache_bytes += len(blob)
        return blob

    def _read_partial(self, group: int, index: int, left: int, length: int, destination) -> None:
        """Read ``[left, left + length)`` directly from a verified compressed chunk without evicting cached chunks."""
        blob = self._get_verified_blob(group, index)
        codec._decompress_slice(blob, left, length, destination, "window chunk")

    def _chunk(self, group, index):
        """Return owned decoded bytes, using only the codec's full-chunk primitive."""
        key = (group, index)
        if key != self._last_key:
            self._switch_tick += 1
            self._last_key = key
        self._group_tick[group] = self._switch_tick
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        raw_size, compressed_size, checksum, payload_offset = self.groups[group][0][index]
        limit = self._effective_cache_bytes()
        base = int(CACHE_BYTES)
        if self._cache_limit_override is None and limit > base:
            group_limit = min(limit, max(base, self._group_peaks.get(group, 0)))
            while self._group_counts.get(group, 0) > 0 and self._group_bytes.get(group, 0) + raw_size > group_limit:
                self._evict_key(next(k for k in self.cache if k[0] == group))
        while self.cache and self.cache_bytes + raw_size > limit:
            victim = None
            if len(self._group_counts) > 1:
                protect_window = max(4, 2 * len(self._group_counts))
                for cand_key in self.cache:
                    cand_group = cand_key[0]
                    if (
                        cand_group == group
                        or self._group_counts.get(cand_group, 0) > 1
                        or self._switch_tick - self._group_tick.get(cand_group, 0) > protect_window
                    ):
                        victim = cand_key
                        break
            if victim is None:
                victim = next(iter(self.cache))
            self._evict_key(victim)
        self.handle.seek(payload_offset)
        blob = codec._read_exact(self.handle, compressed_size, "window chunk")
        if zlib.crc32(blob) != checksum:
            raise ValueError(f"{self.context}: corrupt checkpoint: window chunk checksum mismatch")
        raw = np.empty(raw_size, dtype=np.uint8)
        codec._decompress_into(blob, raw, 1, "window chunk", borrow=False)
        self.cache[key] = raw
        self.cache_bytes += raw.nbytes
        self._group_counts[group] = self._group_counts.get(group, 0) + 1
        self._group_bytes[group] = self._group_bytes.get(group, 0) + raw.nbytes
        return raw

    def read_range(self, group, start, stop, destination):
        chunks, starts = self.groups[group]
        offset = 0
        limit = self._effective_cache_bytes()
        can_slice = codec._has_decompress_slice()
        while start < stop:
            index = bisect.bisect_right(starts, start) - 1
            raw_size = chunks[index][0]
            end = min(stop, starts[index] + raw_size)
            left, right = start - starts[index], end - starts[index]
            length = end - start
            key = (group, index)
            if (
                key not in self.cache
                and can_slice
                and self.cache
                and self.cache_bytes + raw_size > limit
                and raw_size >= (16 << 20)
                and length * 4 < raw_size
            ):
                # Avoid evicting a large resident decoded chunk for a small partial slice of another chunk:
                # decompress only the touched Blosc2 blocks from the CRC-verified compressed chunk.
                self._read_partial(group, index, left, length, destination[offset : offset + length])
            else:
                raw = self._chunk(group, index)
                destination[offset : offset + length] = raw[left:right]
                del raw
            offset += length
            start = end


__all__ = ["WindowArray", "ArrayReader", "CACHE_BYTES"]
