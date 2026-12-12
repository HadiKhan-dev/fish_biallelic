"""Exact scores of all two-founder suffix exchanges from boundary messages.

The unchanged panel supplies a forward prefix F_b and a backward suffix G_b at every
block boundary b. G_b includes the switch into the suffix. Swapping founders a and c
only relabels suffix states, so the exchanged panel scores max_q F_b(q) + G_b(pi(q)),
where pi transposes a and c in the unordered state q.

Only 2K-2 states move under a transposition. Sorting the unchanged F+G terms once
per boundary finds the best fixed state after at most 2K-2 rejected terms, and all
moved terms take O(K). All exchanges therefore cost O(S bins K^2 + S blocks K^3)
and return O(S blocks K^2) values. Prefix and suffix sums use different addition
orders from a full forward scan; they represent the same objective in float64.

Owns: the exact splice score table.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj19.
Invariant: The table preserves the original splice state order; the selected move is rescored by the caller.
Hot compiled loops remain whole to preserve the recurrence and its arithmetic update order.
"""

from __future__ import annotations

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel

from ..pairs import splice_column
from .emissions import as_penalties
from .kernels import overloads_for
from .objective import _advance, _gather_states, _start, max_range, pair_lists, widest_block


def pair_column(founders: int, first: int, second: int) -> int:
    """Splice table column of a strict first < second pair."""
    return splice_column(first, second, founders)


@kernel(overloads=overloads_for(__name__, "_junction_scores"), cache=True, nogil=True)
def _junction_scores(prefix, suffix, first, second, index, output):
    """Score every founder transposition at one sample's boundary in O(K^3)."""
    founders = len(index)
    terms = prefix + suffix
    order = np.argsort(-terms)
    column = 0
    for a in range(founders):
        for b in range(a + 1, founders):
            best = -np.inf
            for position in range(len(order)):
                state = order[position]
                x, y = first[state], second[state]
                if (x != a and x != b and y != a and y != b) or (x == a and y == b):
                    best = terms[state]
                    break
            best = max(best, prefix[index[a, a]] + suffix[index[b, b]])
            best = max(best, prefix[index[b, b]] + suffix[index[a, a]])
            for other in range(founders):
                if other != a and other != b:
                    best = max(best, prefix[index[a, other]] + suffix[index[b, other]])
                    best = max(best, prefix[index[b, other]] + suffix[index[a, other]])
            output[column] = best
            column += 1


@kernel(overloads=overloads_for(__name__, "score_splices"), cache=True, parallel=True, nogil=True)
def score_splices(flat, block_start, block_haps, block_bins, block_offsets, rows, penalties, samples):
    """Per-sample score of every suffix exchange: (S, B-1, K(K-1)/2).

    Boundary index b-1 exchanges rows on blocks b..B-1; pair columns follow
    pair_column. ``penalties`` is float64[T] per-edge switch penalties
    (``penalties[t]`` for edge ``(t - 1) -> t``); ``block_offsets`` is int64[B]
    global first bin of each block. Rows retain their slots, including duplicates
    during seed refits. The caller performs the ordinary admissibility checks
    before using a move.
    """
    founders, blocks = rows.shape
    first, second = pair_lists(np.ones(founders, np.bool_))
    states = len(first)
    index = np.empty((founders, founders), np.int64)
    for state in range(states):
        index[first[state], second[state]] = state
        index[second[state], first[state]] = state
    output = np.empty((samples, max(0, blocks - 1), founders * (founders - 1) // 2))
    widest = widest_block(block_bins)
    for sample in prange(samples):
        # Per-thread boundary prefixes; suffixes need only one running state vector.
        prefixes = np.empty((max(0, blocks - 1), states))
        current = np.zeros(states)
        gathered = np.empty((widest, states))
        started = False
        best = 0.0
        for block in range(blocks - 1):
            haps, bins = block_haps[block], block_bins[block]
            base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
            _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
            t0 = block_offsets[block]
            for marker in range(bins):
                if started:
                    best = _advance(current, states, gathered, marker, best - penalties[t0 + marker])
                else:
                    best = _start(current, states, gathered, marker)
                    started = True
            prefixes[block] = current
        suffix = np.zeros(states)
        for block in range(blocks - 1, 0, -1):
            haps, bins = block_haps[block], block_bins[block]
            base = block_start[block] + sample * (haps * (haps + 1) // 2) * bins
            _gather_states(flat, base, haps, bins, rows, first, second, block, gathered)
            t0 = block_offsets[block]
            for marker in range(bins - 1, -1, -1):
                for state in range(states):
                    suffix[state] += gathered[marker, state]
                t = t0 + marker
                if t > 0:
                    switch = max_range(suffix, 0, states, -np.inf) - penalties[t]
                    for state in range(states):
                        suffix[state] = max(suffix[state], switch)
            _junction_scores(prefixes[block - 1], suffix, first, second, index, output[sample, block - 1])
    return output


def splice_scores(layout, rows, penalty):
    """All suffix-exchange scores for one panel; build lazily once per certification pass."""
    penalties = as_penalties(penalty, layout.total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    return score_splices(
        *layout.arrays(), offsets, np.ascontiguousarray(rows, np.int64), penalties, int(layout.samples)
    )


def workspace_bytes(samples: int, blocks: int, founders: int, widest: int, threads: int) -> int:
    """Retained sample scores plus per-thread boundary prefixes and state scratch."""
    states = founders * (founders + 1) // 2
    pairs = founders * (founders - 1) // 2
    active = min(samples, max(1, threads))
    return int(
        8
        * (
            samples * max(0, blocks - 1) * pairs
            + active * (max(0, blocks - 1) + widest + 6) * states
            + founders * founders
            + 2 * states
        )
    )


__all__ = ["pair_column", "score_splices", "splice_scores", "workspace_bytes"]
