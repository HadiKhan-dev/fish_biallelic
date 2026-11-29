"""Map-scale frame mixtures of painting's structured read operator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import prange, types
from numba.typed import List

from ...core.concurrency import live_threads, threaded_each
from ...core.kernels import kernel
from ..painting.api import TAPE, apply_bin
from .read_gaps import append_site, apply_gap, compose_gap, identity_gap

_F1 = types.float64[::1]
_F2 = types.float64[:, ::1]
_F3 = types.float64[:, :, ::1]
_F4 = types.float64[:, :, :, ::1]
_M5 = types.float32[:, :, :, :, ::1]
_D5 = types.float64[:, :, :, :, ::1]
_I1 = types.int64[::1]
_I2 = types.int64[:, ::1]
_I = types.int64
_F = types.float64
_B = types.boolean
_B1 = types.boolean[::1]
_SOURCE = types.Tuple((_M5, TAPE, _F2, _I1, _D5))
OPERATOR_INPUTS = types.Tuple((types.ListType(_SOURCE), _I2, _I2, _F2, _F3, _F4))
FULL_SIB_COLUMNS = (2, 3, 7, 8, 25)
FRAME_COLUMNS = 26
_CLIP = 300.0


@dataclass(frozen=True)
class FrameSource:
    """Painted bin actions. The tape is passed opaquely through painting's interface."""

    matrix: np.ndarray
    tape: tuple[np.ndarray, ...]
    exponent: np.ndarray
    permutation: np.ndarray

    def bin_inputs(self) -> tuple:
        # Checkpoint decoding gives read-only views. The painting action's native signatures use writable views.
        writable = lambda value: np.require(value, requirements=["C", "W", "A"])
        return (writable(self.matrix), tuple(writable(field) for field in self.tape),
                writable(self.exponent), writable(self.permutation))

    def native(self) -> tuple:
        # A typed list can share both compiled and matrix-free sources across one frame batch.
        matrix, tape, exponent, perm = self.bin_inputs()
        if matrix.dtype == np.float64:
            compact, compiled = np.empty((0, 0, 0, 0, 0), dtype=np.float32), matrix
        else:
            compact, compiled = matrix, np.empty((0, 0, 0, 0, 0), dtype=np.float64)
        return compact, tape, exponent, perm, compiled


@dataclass(frozen=True)
class FrameOperators:
    """Durable frame actions with component-local class coordinates.

    Index columns are source, sample, bin, and compact frame row. A negative source means
    a compact operator with an index in `compact`. The other arrays are only read by the
    structured actions. One source is shared by all of its frame requests.
    """

    sources: tuple[FrameSource, ...]
    index: np.ndarray
    labels: np.ndarray
    log_weight: np.ndarray
    gap: np.ndarray
    compact: np.ndarray

    def __getitem__(self, rows):
        return FrameOperators(self.sources, self.index[rows], self.labels[rows], self.log_weight[rows],
                              self.gap[rows], self.compact)

    def native(self):
        sources = List.empty_list(_SOURCE)
        for source in self.sources:
            sources.append(source.native())
        writable = lambda value: np.require(value, requirements=["C", "W", "A"])
        return (sources, writable(self.index), writable(self.labels), writable(self.log_weight),
                writable(self.gap), writable(self.compact))


def full_sib(emissions):
    """Select the four full-sib symbols and misfit for a compact frame."""
    if isinstance(emissions, FrameOperators):
        return emissions
    if emissions.shape[1] == len(FULL_SIB_COLUMNS):
        return emissions
    return np.take(emissions, FULL_SIB_COLUMNS, axis=1)


def _compact_operators(emissions):
    n = emissions.shape[0]
    index = np.full((n, 4), -1, dtype=np.int64)
    index[:, 3] = np.arange(n)
    return FrameOperators((), index, np.zeros((n, 4), dtype=np.int64), np.empty((n, 0)),
                          np.empty((n, 0, 0)), emissions)


def _join_compact(parts):
    """Copy large dense joins to disjoint output ranges with the live CPU allowance."""
    # Small per-family joins fit in a single copy. Keep jobs large enough that
    # thread-map setup is small beside reading and writing the matrix blocks.
    block_bytes = 16 << 20
    total_bytes = sum(part.nbytes for part in parts)
    workers = min(live_threads(), len(parts), total_bytes // block_bytes)
    if workers < 2:
        return np.ascontiguousarray(np.concatenate(parts), dtype=np.float64)

    offsets = np.r_[0, np.cumsum([len(part) for part in parts])]
    cuts = np.searchsorted(offsets, np.arange(1, workers) * (offsets[-1] // workers))
    cuts = np.unique(np.r_[0, cuts, len(parts)])
    result = np.empty((offsets[-1], *parts[0].shape[1:]), dtype=np.float64)

    def copy(bounds):
        lo, hi = bounds
        np.concatenate(parts[lo:hi], out=result[offsets[lo]:offsets[hi]])

    threaded_each(copy, zip(cuts[:-1], cuts[1:], strict=True))
    return result


def join_emissions(parts):
    """Join frames while keeping distinct local class axes and shared source tapes."""
    if (
        all(isinstance(part, np.ndarray) for part in parts)
        and len({part.shape[2] for part in parts}) == 1
        and len({part.shape[1] for part in parts}) == 1
    ):
        return _join_compact(parts)
    operators = [part if isinstance(part, FrameOperators) else _compact_operators(part) for part in parts]
    sources = []
    source_indices = {}
    index, labels, weights, gaps = [], [], [], []
    unique_compact: list[tuple[int, np.ndarray]] = []
    compact_indices: dict[int, int] = {}
    compact_rows = 0
    own_sizes = {part.gap.shape[1] for part in operators if part.gap.shape[1] > 0}
    if len(own_sizes) > 1:
        raise ValueError(f"cannot join FrameOperators with differing own class counts: {sorted(own_sizes)}")
    pairs = max(part.log_weight.shape[1] for part in operators)
    gap_shape = (
        max(part.gap.shape[1] for part in operators),
        max(part.gap.shape[2] for part in operators),
    )
    compact_width = max(part.compact.shape[2] for part in operators)
    for part in operators:
        rows = part.index.copy()
        active = rows[:, 0] >= 0
        if np.any(active):
            for i in np.unique(rows[active, 0]):
                source = part.sources[i]
                key = id(source)
                if key not in source_indices:
                    source_indices[key] = len(sources)
                    sources.append(source)
                rows[part.index[:, 0] == i, 0] = source_indices[key]
        if np.any(~active):
            key = id(part.compact)
            if key not in compact_indices:
                compact_indices[key] = compact_rows
                unique_compact.append((compact_rows, part.compact))
                compact_rows += len(part.compact)
            rows[~active, 3] += compact_indices[key]
        index.append(rows)
        labels.append(part.labels)
        weight = np.full((len(rows), pairs), -np.inf)
        weight[:, :part.log_weight.shape[1]] = part.log_weight
        weights.append(weight)
        gap = np.zeros((len(rows), *gap_shape))
        gap[:, :part.gap.shape[1], :part.gap.shape[2]] = part.gap
        gaps.append(gap)
    if not unique_compact:
        joined_compact = np.empty((0, FRAME_COLUMNS, 1, 1))
    else:
        compact_cols = (
            len(FULL_SIB_COLUMNS)
            if all(arr.shape[1] == len(FULL_SIB_COLUMNS) for _, arr in unique_compact)
            else FRAME_COLUMNS
        )
        if (
            len(unique_compact) == 1
            and unique_compact[0][1].shape[1] == compact_cols
            and unique_compact[0][1].shape[2] == compact_width
        ):
            joined_compact = unique_compact[0][1]
        else:
            joined_compact = np.zeros((compact_rows, compact_cols, compact_width, compact_width), dtype=np.float64)
            for offset, arr in unique_compact:
                side = arr.shape[2]
                stop = offset + len(arr)
                if arr.shape[1] == compact_cols:
                    joined_compact[offset:stop, :, :side, :side] = arr
                else:
                    joined_compact[offset:stop, FULL_SIB_COLUMNS, :side, :side] = arr
    return FrameOperators(tuple(sources), np.concatenate(index), np.concatenate(labels), np.concatenate(weights),
                          np.concatenate(gaps), joined_compact)


def native_inputs(emissions):
    if isinstance(emissions, FrameOperators):
        return np.empty((0, 0, 0, 0)), emissions.native()
    return emissions, None


@kernel(overloads=((_SOURCE, _I, _I, _I, _B, _F1, _F1, _F2, _B),),
        cache=True, inline="always", nogil=True)
def _apply_source_bin(source, sample, pair, block, swap, row, moved, work, backward):
    matrix, tape, exponent, perm, compiled = source
    if compiled.size:
        return apply_bin(compiled, tape, exponent, sample, pair, block, swap, perm, row, moved, work, backward)
    return apply_bin(matrix, tape, exponent, sample, pair, block, swap, perm, row, moved, work, backward)


@kernel(overloads=tuple((types.Tuple((matrix, TAPE, _F2, _I1)), _F3, _F3, _I1, _I1, _I2, _I2, _F2)
                        for matrix in (_M5, _D5)), cache=True, parallel=True, nogil=True)
def frame_weights(source, emission, correction, rows, bins, labels, pair_index, result):
    """Clip the scalar ratio and choose a common, model-independent frame gauge."""
    matrix, tape, exponent, perm = source
    states = pair_index.shape[0]
    for request in prange(len(rows)):
        sample, block = rows[request], bins[request]
        best = -np.inf
        for i in range(2):
            for j in range(2, 4):
                pair = pair_index[labels[request, i], labels[request, j]]
                best = max(best, emission[sample, pair, block])
        ones = np.ones(len(perm))
        moved = np.empty(len(perm))
        work = np.empty((4, len(perm)))
        top_fs = -np.inf
        for i in range(2):
            for j in range(2, 4):
                pair = pair_index[labels[request, i], labels[request, j]]
                scale = min(emission[sample, pair, block] - best, _CLIP) + correction[sample, pair, block]
                gauge = apply_bin(matrix, tape, exponent, sample, pair, block, False, perm, ones, moved, work, True)
                m = np.max(moved)
                if m > 0.0:
                    top_fs = max(top_fs, scale + gauge + math.log(m))
        top_all = -np.inf
        for first in range(states):
            for second in range(first, states):
                pair = pair_index[first, second]
                scale = min(emission[sample, pair, block] - best, _CLIP) + correction[sample, pair, block]
                gauge = apply_bin(matrix, tape, exponent, sample, pair, block, False, perm, ones, moved, work, True)
                m = np.max(moved)
                if m > 0.0:
                    log_m = math.log(m)
                    top_all = max(top_all, scale + gauge + log_m)
                    if np.isfinite(top_fs):
                        result[request, pair] = min(scale - top_fs, _CLIP - gauge - log_m)
                    else:
                        result[request, pair] = scale
                else:
                    result[request, pair] = -np.inf
        if not np.isfinite(top_fs) and np.isfinite(top_all):
            result[request] -= top_all


@kernel(overloads=((_F4, _F3, _F2, _F2, _F3, _F2, _I1, _I1, _I1, _F4, _F3),),
        cache=True, parallel=True, nogil=True)
def bin_gaps(transition, law, survival, absent, donor_weights, initial, rows, starts, stops, out, entering):
    """Emission-free gaps and prefix marginals on every bin, including empty bins."""
    for slot in prange(len(rows)):
        sample = rows[slot]
        weights = donor_weights[0 if len(donor_weights) == 1 else sample]
        product = np.empty_like(out[slot, 0])
        work = np.empty_like(product)
        entering[slot, 0] = initial[sample]
        for block in range(len(starts)):
            identity_gap(product)
            for site in range(starts[block], stops[block]):
                append_site(product, transition[site, sample], law[site, sample], survival[sample, site],
                            absent[sample, site], weights[site], work)
                product, work = work, product
            out[slot, block] = product
            apply_gap(product, entering[slot, block], entering[slot, block + 1], False)


@kernel(overloads=((_F4, _F3, _I1, _I1, _B1, _F3, _F2),), cache=True, parallel=True, nogil=True)
def frame_gaps(operators, entering, slot, bins, first, out, entry):
    """The skipped-bin products and entry law, both in physical homologue order."""
    for frame in prange(len(bins)):
        sample, stop = slot[frame], bins[frame]
        start = stop if first[frame] else bins[frame - 1] + 1
        entry[frame] = entering[sample, start]
        product = np.empty_like(out[frame])
        work = np.empty_like(product)
        identity_gap(product)
        for block in range(start, stop):
            compose_gap(product, operators[sample, block], work)
            product, work = work, product
        out[frame] = product


@kernel(overloads=((_SOURCE, _I, _I, _I, _I, _I, _F, _F1, _F1, _F1, _F2, _B),),
        cache=True, inline="always", nogil=True)
def _add(source, sample, block, first, second, states, log_weight, row, moved, total, scratch, backward):
    low, high = min(first, second), max(first, second)
    pair = low * states - low * (low + 1) // 2 + high
    lg = _apply_source_bin(source, sample, pair, block, first > second, row, moved, scratch, backward)
    scale = math.exp(log_weight + lg)
    for c in range(len(moved)):
        total[c] += scale * moved[c]


# frame_action is inlined with constant (misfit, backward) pairs, which reach this kernel as literal types.
@kernel(overloads=((OPERATOR_INPUTS, _I, _I, _I, _F, _F1, _F1, _F2, _F2, _B),) + tuple(
    (OPERATOR_INPUTS, _I, _I, types.literal(misfit), _F, _F1, _F1, _F2, _F2, types.literal(backward))
    for misfit, backward in ((25, False), (25, True), (4, False))),
        cache=True, nogil=True)
def _structured_action(inputs, frame, column, misfit, delta, row, out, vectors, scratch, backward):
    sources, index, labels, weight, gap, compact = inputs
    sid, sample, block, dense = index[frame]
    if sid < 0:
        if compact.shape[1] == 5:
            sym_col, err_col = column, 4
        else:
            sym_col = FULL_SIB_COLUMNS[column] if misfit == 4 else column
            err_col = 25
        width = compact.shape[2]
        for j in range(width):
            value = 0.0
            for i in range(width):
                if backward:
                    expected, error = compact[dense, sym_col, j, i], compact[dense, err_col, j, i]
                else:
                    expected, error = compact[dense, sym_col, i, j], compact[dense, err_col, i, j]
                mix = 0.0
                if delta < 1.0:
                    mix += (1.0 - delta) * expected
                if delta > 0.0:
                    mix += delta * error
                value += row[i] * mix
            out[j] = value
        out[width:] = 0.0
        return
    if misfit == 4:
        column = FULL_SIB_COLUMNS[column]
    source = sources[sid]
    width = len(source[3])
    if backward:
        vectors[0, :width] = row[:width]
    else:
        apply_gap(gap[frame], row[:width], vectors[0, :width], False)
    own = gap.shape[1] - 1
    states = width - own
    first_symbol, second_symbol = column // 5, column % 5
    outside = states - 4
    divisor = 1
    if first_symbol == 4:
        divisor *= outside
    if second_symbol == 4:
        divisor *= outside
    siblings = (1.0 - delta) / divisor if divisor else 0.0
    error = delta / (states * (states + 1) // 2)
    vectors[2, :width] = 0.0
    for first in range(states):
        first_match = (labels[frame, first_symbol] == first if first_symbol < 4 else
                       not np.any(labels[frame] == first))
        for second in range(states):
            second_match = (labels[frame, second_symbol] == second if second_symbol < 4 else
                            not np.any(labels[frame] == second))
            mass = error if first == second else 0.5 * error
            if first_match and second_match:
                mass += siblings
            if mass == 0.0:
                continue
            low, high = min(first, second), max(first, second)
            pair = low * states - low * (low + 1) // 2 + high
            _add(source, sample, block, first, second, states, weight[frame, pair] + math.log(mass),
                 vectors[0, :width], vectors[1, :width], vectors[2, :width], scratch[:, :width], backward)
    if backward:
        apply_gap(gap[frame], vectors[2, :width], out[:width], True)
    else:
        out[:width] = vectors[2, :width]
    out[width:] = 0.0


@kernel(overloads=((OPERATOR_INPUTS, _F4),), cache=True, parallel=True, nogil=True)
def cache_frames(inputs, out):
    """out[frame, n_cols, C, C]: every frame's symbol matrices and misfit matrix (n_cols=26 for full 25-state +
    misfit, or n_cols=5 for the 4 full-sib symbols (2, 3, 7, 8) + misfit). Loops unordered pairs (low <= high) on the
    standard basis and applies the frame gap once per output column, eliminating ~1.94x redundant bin walks while
    matching _structured_action and _one_row_at_a_time."""
    sources, index, labels, weight, gap, compact = inputs
    n_cols = out.shape[1]
    full_sib_only = n_cols == 5
    misfit_col = n_cols - 1
    col_map = np.full(25, -1, dtype=np.int64)
    if full_sib_only:
        col_map[2] = 0
        col_map[3] = 1
        col_map[7] = 2
        col_map[8] = 3
    else:
        for i in range(25):
            col_map[i] = i
    for frame in prange(len(index)):
        sid, sample, block, dense = index[frame]
        if sid < 0:
            side = compact.shape[2]
            if full_sib_only and compact.shape[1] == FRAME_COLUMNS:
                for m in range(5):
                    out[frame, m, :side, :side] = compact[dense, FULL_SIB_COLUMNS[m]]
            elif (not full_sib_only) and compact.shape[1] == 5:
                for m in range(5):
                    out[frame, FULL_SIB_COLUMNS[m], :side, :side] = compact[dense, m]
            else:
                out[frame, :, :side, :side] = compact[dense]
            continue
        source = sources[sid]
        perm = source[3]
        width = len(perm)
        inv_perm = np.empty(width, dtype=np.int64)
        for i in range(width):
            inv_perm[perm[i]] = i
        own = gap.shape[1] - 1
        states = width - own
        symbol = np.full(states, 4, dtype=np.int64)
        for h in range(4):
            if 0 <= labels[frame, h] < states:
                symbol[labels[frame, h]] = h
        outside = states - 4
        error = 2.0 / (states * (states + 1))
        basis = np.zeros(width)
        rows = np.empty((width, width))
        for c in range(width):
            basis[c] = 1.0
            apply_gap(gap[frame], basis, rows[c], False)
            basis[c] = 0.0
        moved = np.empty(width)
        work = np.empty((4, width))
        acc = np.zeros((n_cols, width, width))
        for low in range(states):
            for high in range(low, states):
                pair = low * states - low * (low + 1) // 2 + high
                c_lh = col_map[5 * symbol[low] + symbol[high]]
                divisor = 1.0
                if symbol[low] == 4:
                    divisor *= outside
                if symbol[high] == 4:
                    divisor *= outside
                is_off = low < high
                c_hl = col_map[5 * symbol[high] + symbol[low]] if is_off else -1
                mixture = error if not is_off else 0.5 * error
                w_pair = weight[frame, pair]
                for k in range(width):
                    basis[k] = 1.0
                    gauge = _apply_source_bin(source, sample, pair, block, False, basis, moved, work, False)
                    basis[k] = 0.0
                    scale = math.exp(w_pair + gauge)
                    pk = perm[k]
                    for j in range(width):
                        value = scale * moved[j]
                        if c_lh >= 0 and divisor > 0.0:
                            acc[c_lh, k, j] += value / divisor
                        acc[misfit_col, k, j] += mixture * value
                        if is_off:
                            pj = inv_perm[j]
                            if c_hl >= 0 and divisor > 0.0:
                                acc[c_hl, pk, pj] += value / divisor
                            acc[misfit_col, pk, pj] += mixture * value
        for m in range(n_cols):
            for c in range(width):
                for k in range(width):
                    g = rows[c, k]
                    if g == 0.0:
                        continue
                    for j in range(width):
                        out[frame, m, c, j] += g * acc[m, k, j]


# A joined frame set's dense matrices (cache_frames) are one allocation of 26 W^2 float64 per frame for guard passes
# (5 W^2 for full-sib fits), W the widest frame (5 own classes + the labels + BACKGROUND), made once per join
# (dense_join) and bounded against both live compact inputs and the new destination. A join above the budget keeps
# its structured actions (the same values, slower). Building costs O(W S^2) bin actions per frame once, against
# O(S^2) bin actions for each of the about 23,000 applications per frame in the fit and 2,300 per guard round: above
# O(K^3) per frame, but at K = 30 it measured 0.11 s per frame on one core (4.25 rc5 review), far below what the
# repeated structured actions cost. 4.24 built the same dense frames (at its narrower width); item 7 dropped them and
# the fit ran for hours. The budget bounds one live block: the guard frees each family's block before the next.
DENSE_FRAME_BYTES = 32 * 2**30


def dense_bytes(operators: FrameOperators, classes: int = 0, *, full_sib_only: bool = False) -> int:
    """Bytes of dense_operators(operators, classes, full_sib_only=full_sib_only)."""
    width = max([len(source.permutation) for source in operators.sources] + [int(operators.compact.shape[2]), classes])
    columns = len(FULL_SIB_COLUMNS) if full_sib_only else FRAME_COLUMNS
    return len(operators.index) * columns * width * width * 8


def _live_compact_bytes(parts) -> tuple[int, set[int]]:
    """Total bytes and object IDs of distinct compact arrays still live across ``parts``."""
    seen: dict[int, int] = {}
    for part in parts:
        if isinstance(part, np.ndarray):
            seen.setdefault(id(part), int(part.nbytes))
        elif isinstance(part, FrameOperators) and part.compact.size:
            seen.setdefault(id(part.compact), int(part.compact.nbytes))
    return sum(seen.values()), set(seen)


def dense_join(parts, *, full_sib_only: bool = False, budget: int | None = None) -> FrameOperators | np.ndarray:
    """join_emissions(parts), with structured frames built dense once (dense_operators) when the total live
    compact + dense footprint (live compact inputs + any newly allocated joined compact array + new destination)
    fits ``budget`` (default DENSE_FRAME_BYTES). Non-guard full-sib joins pass ``full_sib_only=True`` (5.2x smaller).
    Called from the consuming task's own thread, so the build uses its whole kernel team."""
    parts = list(parts)
    live_inputs, input_ids = _live_compact_bytes(parts)
    joined = join_emissions(parts)
    limit = DENSE_FRAME_BYTES if budget is None else max(0, int(budget))
    if isinstance(joined, FrameOperators) and len(joined.sources):
        joined_extra = (
            int(joined.compact.nbytes)
            if joined.compact.size and id(joined.compact) not in input_ids
            else 0
        )
        peak_bytes = live_inputs + joined_extra + dense_bytes(joined, full_sib_only=full_sib_only)
        if peak_bytes <= limit:
            return dense_operators(joined, full_sib_only=full_sib_only)
    return joined


def dense_operators(operators: FrameOperators, classes: int = 0, *, full_sib_only: bool = False) -> FrameOperators:
    """The frames as compact dense matrices built once (cache_frames), at width max(classes, the frames' widths)."""
    widths = [len(source.permutation) for source in operators.sources] + [int(operators.compact.shape[2]), classes]
    width = max(widths)
    columns = len(FULL_SIB_COLUMNS) if full_sib_only else FRAME_COLUMNS
    out = np.zeros((len(operators.index), columns, width, width))
    cache_frames(operators.native(), out)
    return _compact_operators(out)


@kernel(overloads=tuple((_F4, native, _I, _I, _I, _F, _F1, _F1, _F2, _F2, _B)
                        for native in (types.none, OPERATOR_INPUTS)), cache=True, inline="always", nogil=True)
def frame_action(emissions, operators, frame, column, misfit, delta, row, out, vectors, scratch, backward):
    """Apply a symbol mixture and its misfit term to one class vector."""
    if operators is not None:
        _structured_action(operators, frame, column, misfit, delta, row, out, vectors, scratch, backward)
    else:
        width = emissions.shape[2]
        for j in range(width):
            value = 0.0
            for i in range(width):
                if backward:
                    symbol = emissions[frame, column, j, i]
                    noise = emissions[frame, misfit, j, i]
                else:
                    symbol = emissions[frame, column, i, j]
                    noise = emissions[frame, misfit, i, j]
                mix = 0.0
                if delta < 1.0:
                    mix += (1.0 - delta) * symbol
                if delta > 0.0:
                    mix += delta * noise
                value += row[i] * mix
            out[j] = value
        out[width:] = 0.0
