"""Map-scale frame matrices: joins and the frame action."""

from __future__ import annotations

import numpy as np
from numba import types

from ...core.concurrency import live_threads, threaded_each
from ...core.kernels import kernel

_F1 = types.float64[::1]
_F4 = types.float64[:, :, :, ::1]
_I = types.int64
_F = types.float64
_B = types.boolean
FULL_SIB_COLUMNS = (2, 3, 7, 8, 25)
FRAME_COLUMNS = 26


def full_sib(emissions):
    """Select the four full-sib symbols and misfit of the frames."""
    if emissions.shape[1] == len(FULL_SIB_COLUMNS):
        return emissions
    return np.take(emissions, FULL_SIB_COLUMNS, axis=1)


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


def join_frames(parts):
    """float64[n, columns, C, C]: the frames of ``parts`` in order. Parts of a narrower class axis are embedded in the
    first classes of the widest (a bypassed row's single class is class zero), and full-sib parts among 26-column
    parts keep their columns."""
    parts = list(parts)
    if not parts:
        return np.empty((0, FRAME_COLUMNS, 1, 1))
    if len({part.shape[2] for part in parts}) == 1 and len({part.shape[1] for part in parts}) == 1:
        return _join_compact(parts)
    columns = len(FULL_SIB_COLUMNS) if all(part.shape[1] == len(FULL_SIB_COLUMNS) for part in parts) else FRAME_COLUMNS
    width = max(part.shape[2] for part in parts)
    offsets = np.r_[0, np.cumsum([len(part) for part in parts])]
    result = np.zeros((offsets[-1], columns, width, width))

    def copy(k):
        part, side = parts[k], parts[k].shape[2]
        target = result[offsets[k]:offsets[k + 1]]
        if part.shape[1] == columns:
            target[:, :, :side, :side] = part
        else:
            target[:, FULL_SIB_COLUMNS, :side, :side] = part

    threaded_each(copy, range(len(parts)))
    return result


@kernel(overloads=((_F4, _I, _I, _I, _F, _F1, _F1, _B),), cache=True, inline="always", nogil=True)
def frame_action(emissions, frame, column, misfit, delta, row, out, backward):
    """Apply a symbol mixture and its misfit term to one class vector."""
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
