"""Phase metrics of the released family phase against the simulated truth (evaluation only).

Per sample, a released phase set is a maximal run of the sample's sites inside one painting component that none of the
sample's released phase breaks separates (family phase's per-sample ``phase_breaks``: boundary i lies between sites
i and i + 1; sites outside every component belong to no set). Phase is scored only at the sample's scored sites:
correctly called true heterozygotes (both alleles called, called genotype equal to the true genotype, true genotype
heterozygous) that are released phased (inside a component, displayed phase not undetermined: frame_undetermined
bit 1 clear). A scored site's orientation is flipped when its first released allele differs from the first (maternal)
true allele.

- ``set_aligned_errors`` (sites): per set, the scored sites on its minority orientation (one strand alignment per set);
- ``switch_errors`` (events): orientation changes between consecutive scored sites of a set;
- ``long_switches`` (events): within a set, the orientation runs (maximal stretches of consecutive scored sites of one
  orientation) of at least LONG_SWITCH_MIN_RUN sites are kept in order, and each orientation change between
  consecutive kept runs is one long switch (a short opposite run between two long runs of one orientation is none);
- ``phase_sets``: sets holding at least one scored site; a set's span (bp) runs from its first to its last scored
  site, and the N50 is taken over these spans;
- ``genotype_errors``: called genotypes (both alleles called) that differ from the true genotype, at every site. They
  are reported separately and never enter the phase counts;
- ``phased_true_heterozygotes`` / ``correct_true_heterozygotes``: scored sites over correctly called true
  heterozygotes at every site (the phased share).
Released (truth-free) sets, what a reader of the exported phase sets sees: sets holding at least one called
heterozygote released phased, spanning first to last such site (``released_phase_sets``, their N50).

These definitions specify the released-phase evaluation metrics. Samples are scored one at a time;
every count is an integer, so results do not depend on the thread count.
"""

from __future__ import annotations

import numpy as np

from ..core.errors import InputError
from ..core.kernels import kernel
from ..core.positions import insertion_indices

# Long switches: both orientation runs around the change hold at least this many scored sites.
from .parameters import LONG_SWITCH_MIN_RUN
from .parameters import SITE_TILE as _PHASE_CHUNK

# Per-sample counts returned by released_phase_counts, in this column order.
SAMPLE_COLUMNS = (
    "called_genotypes",
    "genotype_errors",
    "correct_true_heterozygotes",
    "phased_true_heterozygotes",
    "phase_sets",
    "set_aligned_errors",
    "switch_errors",
    "long_switches",
    "released_phase_sets",
)


@kernel(overloads="i8[2]:?, i8[2]:?, i64[1], b[1]:?, b[1], i64[1]:?, i64, i64[1], i64[1]", cache=True, nogil=True)
def _sample_phase(calls, truth, set_ids, undetermined, absent, positions, minimum_run, spans, released_spans):
    """One sample's released-phase counts (module docstring).

    calls, truth int8 [L, 2]; set_ids int64 [L] (phase_set_ids: the sample's released set of each site, -1 outside
    components); undetermined bool [L] (displayed phase undetermined); absent bool [L] (structurally absent truth
    cells, excluded from scored genotype/phase counts while leaving truth-free released sets unmodified); positions
    int64 [L]; minimum_run int (long switches); spans, released_spans int64 [L] output buffers. Returns int64 [11]:
    the first 9 entries in SAMPLE_COLUMNS order, out[9] = called_alleles (non-absent), out[10] = absent_cells;
    the first ``phase_sets`` entries of ``spans`` and the first ``released_phase_sets`` of ``released_spans`` are written.
    """
    out = np.zeros(11, dtype=np.int64)
    # The open scored set: its id (-1: none), scored sites, flipped sites, first/last scored position, the previous
    # scored site's orientation, the current orientation run (orientation, length) and the last kept long run's
    # orientation (-1: none yet in this set).
    current = -1
    scored = flipped = 0
    first = last = 0
    previous = 0
    run_flip = run_length = 0
    kept = -1
    # The open released set: id (-1: none), first/last phased called heterozygote position.
    released = -1
    released_first = released_last = 0
    for site in range(calls.shape[0] + 1):
        end = site == calls.shape[0]
        a = b = x = y = 0
        set_id = -1
        site_absent = False
        if not end:
            a, b = calls[site, 0], calls[site, 1]
            x, y = truth[site, 0], truth[site, 1]
            set_id = set_ids[site]
            site_absent = bool(absent[site])
            if site_absent:
                out[10] += 1
            else:
                out[9] += (1 if a >= 0 else 0) + (1 if b >= 0 else 0)
        released_called = (not end) and a >= 0 and b >= 0
        called = released_called and (not site_absent)
        correct = called and a + b == x + y
        if called:
            out[0] += 1
            out[1] += int(not correct)
        released_phased = released_called and set_id >= 0 and a != b and not undetermined[site]
        if released >= 0 and (end or (released_phased and set_id != released)):
            released_spans[out[8]] = released_last - released_first
            out[8] += 1
            released = -1
        if released_phased:
            if released < 0:
                released = set_id
                released_first = positions[site]
            released_last = positions[site]
        score = correct and x != y
        if score:
            out[2] += 1
        score = score and released_phased
        if current >= 0 and (end or (score and set_id != current)):
            # Close the open set: its last run, then the set's counts and span.
            if run_length >= minimum_run:
                out[7] += int(kept >= 0 and kept != run_flip)
            out[4] += 1
            out[5] += min(flipped, scored - flipped)
            spans[out[4] - 1] = last - first
            current = -1
        if not score:
            continue
        flip = int(a != x)
        out[3] += 1
        if current < 0:
            current = set_id
            scored = flipped = 0
            first = positions[site]
            run_flip, run_length, kept = flip, 0, -1
        elif flip != previous:
            out[6] += 1
            if run_length >= minimum_run:
                out[7] += int(kept >= 0 and kept != run_flip)
                kept = run_flip
            run_flip, run_length = flip, 0
        run_length += 1
        scored += 1
        flipped += flip
        last = positions[site]
        previous = flip
    return out


@kernel(overloads="i8[2], i8[2], i64[1], b[1], b[1], i64[1], i64, i64[1]*4, b", cache=True, nogil=True)
def _sample_phase_chunk(
    calls, truth, set_ids, undetermined, absent, positions, minimum_run, state, out, spans, released_spans, is_final
):
    """Stream one bounded site chunk through the exact _sample_phase state machine.

    ``state`` int64 [12] carries (current, scored, flipped, first, last, previous, run_flip, run_length, kept,
    released, released_first, released_last) across chunks; ``out`` int64 [11] accumulates SAMPLE_COLUMNS counts
    plus out[9] = called_alleles (non-absent) and out[10] = absent_cells.
    Returns (spans_written, released_spans_written) into the caller's chunk-sized buffers.
    """
    current = state[0]
    scored = state[1]
    flipped = state[2]
    first = state[3]
    last = state[4]
    previous = state[5]
    run_flip = state[6]
    run_length = state[7]
    kept = state[8]
    released = state[9]
    released_first = state[10]
    released_last = state[11]
    n_spans = 0
    n_released = 0
    length = calls.shape[0]
    limit = length + 1 if is_final else length
    for site in range(limit):
        end = is_final and (site == length)
        a = b = x = y = 0
        set_id = -1
        site_absent = False
        if not end:
            a, b = calls[site, 0], calls[site, 1]
            x, y = truth[site, 0], truth[site, 1]
            set_id = set_ids[site]
            site_absent = bool(absent[site])
            if site_absent:
                out[10] += 1
            else:
                out[9] += (1 if a >= 0 else 0) + (1 if b >= 0 else 0)
        released_called = (not end) and a >= 0 and b >= 0
        called = released_called and (not site_absent)
        correct = called and a + b == x + y
        if called:
            out[0] += 1
            out[1] += int(not correct)
        released_phased = released_called and set_id >= 0 and a != b and not undetermined[site]
        if released >= 0 and (end or (released_phased and set_id != released)):
            released_spans[n_released] = released_last - released_first
            n_released += 1
            out[8] += 1
            released = -1
        if released_phased:
            if released < 0:
                released = set_id
                released_first = positions[site]
            released_last = positions[site]
        score = correct and x != y
        if score:
            out[2] += 1
        score = score and released_phased
        if current >= 0 and (end or (score and set_id != current)):
            if run_length >= minimum_run:
                out[7] += int(kept >= 0 and kept != run_flip)
            out[4] += 1
            out[5] += min(flipped, scored - flipped)
            spans[n_spans] = last - first
            n_spans += 1
            current = -1
        if not score:
            continue
        flip = int(a != x)
        out[3] += 1
        if current < 0:
            current = set_id
            scored = flipped = 0
            first = positions[site]
            run_flip, run_length, kept = flip, 0, -1
        elif flip != previous:
            out[6] += 1
            if run_length >= minimum_run:
                out[7] += int(kept >= 0 and kept != run_flip)
                kept = run_flip
            run_flip, run_length = flip, 0
        run_length += 1
        scored += 1
        flipped += flip
        last = positions[site]
        previous = flip
    state[0] = current
    state[1] = scored
    state[2] = flipped
    state[3] = first
    state[4] = last
    state[5] = previous
    state[6] = run_flip
    state[7] = run_length
    state[8] = kept
    state[9] = released
    state[10] = released_first
    state[11] = released_last
    return n_spans, n_released


def _phase_cuts(boundaries, sites):
    """Interior phase break positions. Released break lists are already ordered."""
    cuts = np.asarray(boundaries, dtype=np.int64) + 1
    cuts = cuts[(cuts > 0) & (cuts < sites)]
    if np.any(cuts[1:] < cuts[:-1]):
        cuts.sort()
    return cuts


def _fill_chunk_set_ids(
    components: np.ndarray,
    sorted_cuts: np.ndarray,
    left: int,
    right: int,
    offset: int,
    out: np.ndarray,
    cut_buf: np.ndarray,
) -> int:
    """Fill out[:right-left] with exact phase_set_ids[left:right] without allocating O(L) arrays."""
    m = right - left
    if m == 0:
        return offset
    comp = components[left:right]
    cut = cut_buf[:m]
    cut[0] = (left > 0) and (comp[0] != components[left - 1])
    if m > 1:
        np.not_equal(comp[1:], comp[:-1], out=cut[1:])
    if len(sorted_cuts):
        cut[sorted_cuts - left] = True
    dest = out[:m]
    np.cumsum(cut, dtype=np.int64, out=dest)
    if offset:
        dest += offset
    next_offset = int(dest[-1])
    dest[comp < 0] = -1
    return next_offset


def _prepare_absent_intervals(
    absent_intervals: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(starts, ends, carries)`` sorted once by ascending deletion start."""
    del_starts = np.asarray(absent_intervals[0], dtype=np.int64)
    del_ends = np.asarray(absent_intervals[1], dtype=np.int64)
    carries = np.asarray(absent_intervals[2], dtype=np.bool_)
    if len(del_starts) > 1 and not bool(np.all(del_starts[1:] >= del_starts[:-1])):
        del_order = np.argsort(del_starts, kind="stable")
        return del_starts[del_order], del_ends[del_order], carries[:, del_order]
    return del_starts, del_ends, carries


def _merge_sorted_intervals(starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coalesce start-sorted half-open intervals ``[starts[i], ends[i])`` into strictly disjoint positive runs."""
    n = len(starts)
    if n == 0:
        return starts, ends
    if bool(np.all(starts < ends)) and (n == 1 or bool(np.all(ends[:-1] < starts[1:]))):
        return starts, ends
    merged_s: list[int] = []
    merged_e: list[int] = []
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        if e <= s:
            continue
        if merged_s and s <= merged_e[-1]:
            if e > merged_e[-1]:
                merged_e[-1] = e
        else:
            merged_s.append(s)
            merged_e.append(e)
    return np.asarray(merged_s, dtype=np.int64), np.asarray(merged_e, dtype=np.int64)


def _fill_chunk_absent(
    absent: np.ndarray | None,
    absent_intervals: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    sample: int,
    sample_dels: np.ndarray | tuple[int, ...],
    left: int,
    right: int,
    buf: np.ndarray,
    *,
    merged_intervals: tuple[np.ndarray, np.ndarray] | None = None,
    cursor: list[int] | None = None,
) -> np.ndarray:
    """Return a writable bool[right-left] slice of structurally absent sites for ``sample``."""
    m = right - left
    dest = buf[:m]
    if absent is not None:
        dest[:] = absent[sample, left:right]
        return dest
    dest[:] = False
    if merged_intervals is not None:
        m_starts, m_ends = merged_intervals
        n_int = len(m_starts)
        if not n_int:
            return dest
        idx = cursor[0] if cursor is not None else int(np.searchsorted(m_ends, left, side="right"))
        while idx < n_int and int(m_ends[idx]) <= left:
            idx += 1
        j = idx
        while j < n_int:
            s = int(m_starts[j])
            if s >= right:
                break
            e = int(m_ends[j])
            a_lo = left if s < left else s
            a_hi = right if e > right else e
            if a_lo < a_hi:
                dest[a_lo - left : a_hi - left] = True
            j += 1
        if cursor is not None:
            cursor[0] = j - 1 if (j > idx and int(m_ends[j - 1]) > right) else j
        return dest
    if absent_intervals is not None and len(sample_dels):
        del_starts, del_ends, _ = absent_intervals
        for d in sample_dels:
            a_lo = max(left, int(del_starts[d]))
            a_hi = min(right, int(del_ends[d]))
            if a_lo < a_hi:
                dest[a_lo - left : a_hi - left] = True
    return dest


def released_phase_counts(
    calls,
    truth,
    components,
    undetermined,
    positions,
    phase_breaks=None,
    *,
    minimum_run=LONG_SWITCH_MIN_RUN,
    sample_order=None,
    undetermined_bit=None,
    absent=None,
    truth_columns=None,
    absent_intervals=None,
    return_allele_counts: bool = False,
    _chunk_size=_PHASE_CHUNK,
):
    """Per-sample released-phase counts of one chromosome (module docstring).

    ``calls`` int8 [N, L, 2] (released alleles, -1 unknown); ``truth`` int8 [N, L_t, 2] (maternal, paternal);
    ``components`` int [L] (-1 between components); ``undetermined`` bool [N, L] or None (none undetermined);
    ``positions`` int64 [L]; ``phase_breaks``: one array of released marker boundaries per sample (calls' order) or
    None; ``absent`` bool [N, L] (in truth sample order) or None (structurally absent truth cells excluded from
    scored counts while keeping released sets truth-free). Optional ``truth_columns`` indexes ``truth`` along site
    axis per chunk (avoiding a full copy after site QC); optional ``absent_intervals`` supplies sparse deletion
    intervals ``(starts, ends, carries_bool_N_D)`` to avoid materializing a dense ``[N, L]`` mask. Returns
    (counts int64 [N, len(SAMPLE_COLUMNS)], [per-sample scored-set spans], [per-sample released-set spans]); spans
    in bp. When ``return_allele_counts=True``, appends ``(called_alleles, absent_cells)`` totals across samples.
    """
    calls, truth = np.asarray(calls), np.asarray(truth)
    samples, sites, _ = calls.shape
    truth_cols = None if truth_columns is None else np.asarray(truth_columns, dtype=np.int64)
    if truth_cols is None:
        if truth.shape != calls.shape:
            raise InputError("released and true allele axes differ")
    elif truth.ndim != 3 or truth.shape[0] != samples or truth.shape[2] != 2 or len(truth_cols) != sites:
        raise InputError("released and true allele axes differ")
    if absent is not None:
        absent = np.asarray(absent, dtype=np.bool_)
        if absent.shape != (samples, sites):
            raise InputError("structurally absent mask axes differ from released alleles")
    positions = np.ascontiguousarray(positions, dtype=np.int64)
    components = np.asarray(components)
    counts = np.zeros((samples, len(SAMPLE_COLUMNS)), dtype=np.int64)
    spans, released_spans = [], []
    called_alleles = 0
    absent_cells = 0
    order = np.arange(samples) if sample_order is None else np.asarray(sample_order, dtype=np.int64)
    if order.shape != (samples,) or not np.array_equal(np.sort(order), np.arange(samples)):
        raise InputError("sample_order must permute the released sample axis")

    chunk_cap = max(1, min(sites, int(_chunk_size)))
    set_ids_buf = np.empty(chunk_cap, dtype=np.int64)
    cut_buf = np.empty(chunk_cap, dtype=np.bool_)
    # Up to chunk_cap + 1 sets can close in one chunk (1 carried from the prior chunk + chunk_cap new sets).
    spans_buf = np.empty(chunk_cap + 1, dtype=np.int64)
    released_buf = np.empty(chunk_cap + 1, dtype=np.int64)
    unknown_buf = np.empty(chunk_cap, dtype=np.bool_)
    absent_buf = np.empty(chunk_cap, dtype=np.bool_)
    min_run = int(minimum_run)
    sorted_dels = _prepare_absent_intervals(absent_intervals) if (absent is None and absent_intervals is not None) else None

    # Single-chunk path (sites <= _chunk_size): reuse fixed scratch buffers and invoke _sample_phase directly.
    if sites <= int(_chunk_size):
        no_undetermined = np.zeros(sites, dtype=np.bool_)
        no_absent = np.zeros(sites, dtype=np.bool_)
        truth_buf = np.empty((sites, 2), dtype=np.int8) if truth_cols is not None else None
        for sample in range(samples):
            source = int(order[sample])
            boundaries = () if phase_breaks is None else phase_breaks[source]
            cuts = _phase_cuts(boundaries, sites)
            _fill_chunk_set_ids(components, cuts, 0, sites, 0, set_ids_buf, cut_buf)
            if undetermined is None:
                unknown = no_undetermined
            elif undetermined_bit is not None:
                unknown_buf[:sites] = (np.asarray(undetermined[source]) & undetermined_bit) != 0
                unknown = unknown_buf[:sites]
            else:
                unknown = np.ascontiguousarray(undetermined[source], dtype=np.bool_)
            if absent is None and absent_intervals is None:
                sample_absent = no_absent
            else:
                sample_merged = None
                if sorted_dels is not None:
                    sample_dels = np.flatnonzero(sorted_dels[2][sample])
                    sample_merged = _merge_sorted_intervals(sorted_dels[0][sample_dels], sorted_dels[1][sample_dels])
                sample_absent = _fill_chunk_absent(
                    absent, None, sample, (), 0, sites, absent_buf, merged_intervals=sample_merged
                )
            if truth_cols is not None:
                assert truth_buf is not None
                np.take(truth[sample], truth_cols, axis=0, out=truth_buf)
                sample_truth = truth_buf
            else:
                sample_truth = np.ascontiguousarray(truth[sample], dtype=np.int8)
            result = _sample_phase(
                np.ascontiguousarray(calls[source], dtype=np.int8),
                sample_truth,
                set_ids_buf[:sites],
                unknown,
                sample_absent,
                positions,
                min_run,
                spans_buf,
                released_buf,
            )
            counts[sample] = result[:9]
            called_alleles += int(result[9])
            absent_cells += int(result[10])
            spans.append(spans_buf[: int(result[4])].copy())
            released_spans.append(released_buf[: int(result[8])].copy())
        if return_allele_counts:
            return counts, spans, released_spans, called_alleles, absent_cells
        return counts, spans, released_spans

    # Streamed multi-chunk path (sites > _chunk_size): O(_chunk_size) total working memory across all samples.
    calls_buf = np.empty((chunk_cap, 2), dtype=np.int8)
    truth_buf = np.empty((chunk_cap, 2), dtype=np.int8)
    pos_buf = np.empty(chunk_cap, dtype=np.int64)
    state = np.empty(12, dtype=np.int64)
    out = np.empty(11, dtype=np.int64)
    for sample in range(samples):
        source = int(order[sample])
        boundaries = () if phase_breaks is None else phase_breaks[source]
        cuts = _phase_cuts(boundaries, sites)
        edges = insertion_indices(cuts, np.arange(0, sites, chunk_cap, dtype=np.int64))
        sample_merged = None
        del_cursor: list[int] | None = None
        if sorted_dels is not None:
            sample_dels = np.flatnonzero(sorted_dels[2][sample])
            sample_merged = _merge_sorted_intervals(sorted_dels[0][sample_dels], sorted_dels[1][sample_dels])
            del_cursor = [0]
        state[:] = 0
        state[0] = -1  # current
        state[8] = -1  # kept
        state[9] = -1  # released
        out[:] = 0
        set_offset = 0
        sample_spans: list[np.ndarray] = []
        sample_released: list[np.ndarray] = []
        for chunk, left in enumerate(range(0, sites, chunk_cap)):
            right = min(sites, left + chunk_cap)
            m = right - left
            end_cut = int(edges[chunk + 1]) if chunk + 1 < len(edges) else len(cuts)
            set_offset = _fill_chunk_set_ids(
                components, cuts[edges[chunk]:end_cut], left, right, set_offset, set_ids_buf, cut_buf
            )
            calls_buf[:m] = calls[source, left:right]
            if truth_cols is not None:
                np.take(truth[sample], truth_cols[left:right], axis=0, out=truth_buf[:m])
            else:
                truth_buf[:m] = truth[sample, left:right]
            if undetermined is None:
                unknown_buf[:m] = False
            elif undetermined_bit is not None:
                unknown_buf[:m] = (np.asarray(undetermined[source, left:right]) & undetermined_bit) != 0
            else:
                unknown_buf[:m] = undetermined[source, left:right]
            _fill_chunk_absent(
                absent, None, sample, (), left, right, absent_buf, merged_intervals=sample_merged, cursor=del_cursor
            )
            pos_buf[:m] = positions[left:right]
            n_sp, n_rel = _sample_phase_chunk(
                calls_buf[:m],
                truth_buf[:m],
                set_ids_buf[:m],
                unknown_buf[:m],
                absent_buf[:m],
                pos_buf[:m],
                min_run,
                state,
                out,
                spans_buf,
                released_buf,
                right == sites,
            )
            if n_sp:
                sample_spans.append(spans_buf[:n_sp].copy())
            if n_rel:
                sample_released.append(released_buf[:n_rel].copy())
        counts[sample] = out[:9]
        called_alleles += int(out[9])
        absent_cells += int(out[10])
        spans.append(np.concatenate(sample_spans) if sample_spans else np.empty(0, dtype=np.int64))
        released_spans.append(np.concatenate(sample_released) if sample_released else np.empty(0, dtype=np.int64))
    if return_allele_counts:
        return counts, spans, released_spans, called_alleles, absent_cells
    return counts, spans, released_spans


def n50(lengths) -> int:
    """The N50 of a set of lengths (the length at which the longest ones reach half the total); 0 if empty."""
    values = np.array(lengths, dtype=np.int64, copy=True)
    remaining = (int(values.sum()) + 1) // 2
    if not remaining:
        return 0
    # Select by span weight. The two halves need only be separated by rank, and
    # each step discards half the entries regardless of their lengths or ties.
    while len(values) > 1:
        mid = len(values) // 2
        values.partition(mid)
        long_sum = int(values[mid:].sum())
        if long_sum >= remaining:
            values = values[mid:]
        else:
            remaining -= long_sum
            values = values[:mid]
    return int(values[0])
