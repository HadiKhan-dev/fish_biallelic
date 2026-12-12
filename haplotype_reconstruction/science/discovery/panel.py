"""Fixed-K solutions of a block and their one canonical form.

A *panel* is K distinct binary rows (founder haplotypes at the block's discovery sites). A
:class:`FixedKSolution` is a panel with each sample's unordered row pair (the unknown copy is
row index K), the per-sample cost and the binned switching-Viterbi NLL of its fit.

Canonical form: rows in lexicographic order of their 0/1 sequences (the order of the rows'
int8 bytes compared as unsigned bytes; equal rows keep their input order), assignments remapped
to that order with each pair sorted ascending. The canonical key is the rows' int8 bytes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, TypeVar

import numba
import numpy as np

from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter, class_sort, fixed_policy

from ...contracts.roles import record_field
from ...core.kernels import kernel
from .parameters import SET_COUNT_ROUNDING_FLOOR

if TYPE_CHECKING:
    from .fixed_k.workspace import FixedKWorkspace


def state_layout(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kind and endpoints of row-major known pairs, row-unknown states and the all-unknown state.

    Endpoints are int64; unused endpoints are -1 until state_membership maps them to K.
    """
    pair_i, pair_j = np.triu_indices(k)
    n_rr = len(pair_i)
    n_states = n_rr + k + 1
    kind = np.empty(n_states, dtype=np.int64)
    first = np.full(n_states, -1, dtype=np.int64)
    second = np.full(n_states, -1, dtype=np.int64)
    kind[:n_rr] = 0
    first[:n_rr] = pair_i
    second[:n_rr] = pair_j
    kind[n_rr : n_rr + k] = 1
    first[n_rr : n_rr + k] = np.arange(k)
    kind[-1] = 2
    return kind, first, second


@dataclass(frozen=True)
class BinAssignments:
    """Compact run-length-encoded per-bin A-step assignments and ties for one panel.

    For sample ``s``, segments ``seg in range(seg_offsets[s], seg_offsets[s + 1])`` partition
    HMM bins ``0 .. n_bins - 1`` into consecutive ranges ``[seg_bstart[seg], seg_bstop[seg])``,
    covering sites ``[bin_starts[seg_bstart[seg]], bin_stops[seg_bstop[seg] - 1])``.
    ``seg_a[seg] <= seg_b[seg]`` (``k`` = unknown copy) hold the winning-category ``band_meet``
    pair; ``seg_cat[seg]`` is the winning category in ``{0, 1, 2}``. When
    ``tie_offsets[seg + 1] > tie_offsets[seg]``, ``tie_states[tie_offsets[seg]:tie_offsets[seg + 1]]``
    lists all winning-category tied state indices of that segment in ascending order; an empty
    slice denotes a singleton state encoded directly by ``(seg_a[seg], seg_b[seg])``.
    ``unknown_float[s]`` is the observed-site-weighted unknown-copy count in ``[0, 2]`` (0.0 for
    uninformative samples).
    """

    k: int = record_field("state", dtype="int")
    n_samples: int = record_field("state", dtype="int")
    n_bins: int = record_field("state", dtype="int")
    bin_starts: np.ndarray = record_field("state", axes=("B",), dtype="int64")
    bin_stops: np.ndarray = record_field("state", axes=("B",), dtype="int64")
    seg_offsets: np.ndarray = record_field("state", axes=("N+1",), dtype="int32")
    seg_bstart: np.ndarray = record_field("state", axes=("E",), dtype="int32")
    seg_bstop: np.ndarray = record_field("state", axes=("E",), dtype="int32")
    seg_a: np.ndarray = record_field("state", axes=("E",), dtype="int16")
    seg_b: np.ndarray = record_field("state", axes=("E",), dtype="int16")
    seg_cat: np.ndarray = record_field("state", axes=("E",), dtype="int8")
    tie_offsets: np.ndarray = record_field("state", axes=("E+1",), dtype="int32")
    tie_states: np.ndarray = record_field("state", axes=("T",), dtype="int32")
    unknown_float: np.ndarray = record_field("state", axes=("N",), dtype="float64")


FitResult = tuple[object, ...]
_T = TypeVar("_T")

# NLL comparisons use the block's ``nll`` tie quantum (BlockQuanta.nll). Duplicates keep the first fit seen
# unless another is better by more than that quantum.


@dataclass(frozen=True)
class FixedKSolution:
    """A fitted fixed-K factorisation in canonical form (arrays read-only).

    haplotypes: int64[K, L] binary rows, canonical order.
    assignments: int64[N, 2] sorted row pairs, K = unknown copy or a copy absent from the meet of the tied states.
        This pair is a summary; tie_offsets/tie_states retain fractional evidence membership.
    per_sample_cost: float64[N] per-sample binned switching-Viterbi NLL.
    unknown_slots: int64[N] unknown copies of the sample's (tied) A-step states (0, 1, 2); without ties the unknown
        copies in its pair.
    iterations: coordinate-descent iterations the fit reported.
    nll: total NLL (sum of per_sample_cost, as the fitter reported it).
    fixed_point: the fitter proved haplotypes an A(H), H(A) fixed point in this workspace.
    key: canonical key (int8 bytes of the rows).
    quanta: the block's BlockQuanta the solution was fitted under (None for solutions built outside a
        workspace); orders of solutions use tie classes of kind ``nll`` with them (core.ties).
    """

    haplotypes: np.ndarray = record_field("state", axes=("K", "L"), dtype="int64")
    assignments: np.ndarray = record_field("state", axes=("N", "2"), dtype="int64")
    per_sample_cost: np.ndarray = record_field("state", axes=("N",), units="nats", dtype="float64")
    unknown_slots: np.ndarray = record_field("state", axes=("N",), units="copies", dtype="int64")
    iterations: int = record_field("state", units="iterations", dtype="int")
    nll: float = record_field("state", units="nats", dtype="float")
    fixed_point: bool = record_field("state", dtype="bool", compare=False)
    key: bytes = record_field("state", dtype="bytes", repr=False)
    quanta: BlockQuanta | None = record_field(
        "state", dtype="BlockQuanta|None", default=None, compare=False, repr=False
    )
    tie_offsets: np.ndarray | None = record_field(
        "state", axes=("N+1",), dtype="int64|None", default=None, compare=False, repr=False
    )
    tie_states: np.ndarray | None = record_field(
        "state", axes=("M",), dtype="int32|None", default=None, compare=False, repr=False
    )
    bin_assignments: BinAssignments | None = record_field(
        "state", dtype="BinAssignments|None", default=None, compare=False, repr=False
    )

    @property
    def k(self) -> int:
        return int(self.haplotypes.shape[0])

    @property
    def sites(self) -> int:
        return int(self.haplotypes.shape[1])

    def order(self) -> tuple[float, int, bytes]:
        """Exact (NLL, K, key). Tie-aware orders of several solutions use :func:`sort_solutions`
        (tie classes of kind ``nll``), not this tuple."""
        return (self.nll, self.k, self.key)


def _readonly(array):
    array.setflags(write=False)
    return array


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 2, "C", readonly=False),
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.types.Array(numba.int64, 2, "C", readonly=True),
        ),
    ),
    cache=True,
    nogil=True,
)
def _canonical_panel_kernel(haplotypes, assignments):
    """Stable insertion sort of the rows by their int8 bytes compared as unsigned values
    (NumPy's stable sort order of the rows' void keys) and the remapped, sorted assignments."""
    k = haplotypes.shape[0]
    n_sites = haplotypes.shape[1]
    byte_rows = np.empty((k, n_sites), dtype=np.int8)
    for row in range(k):
        for site in range(n_sites):
            byte_rows[row, site] = np.int8(haplotypes[row, site] & 0xFF)
    order = np.arange(k)
    for index in range(1, k):
        current = order[index]
        position = index
        while position > 0:
            previous = order[position - 1]
            less = False
            for site in range(n_sites):
                a = np.uint8(byte_rows[current, site])
                b = np.uint8(byte_rows[previous, site])
                if a != b:
                    less = a < b
                    break
            if not less:
                break
            order[position] = previous
            position -= 1
        order[position] = current
    inverse = np.empty(k, dtype=np.int64)
    for index in range(k):
        inverse[order[index]] = index
    canonical_assignments = np.empty((assignments.shape[0], 2), dtype=np.int64)
    for sample in range(assignments.shape[0]):
        first = assignments[sample, 0]
        second = assignments[sample, 1]
        first = inverse[first] if first < k else k
        second = inverse[second] if second < k else k
        if second < first:
            first, second = second, first
        canonical_assignments[sample, 0] = first
        canonical_assignments[sample, 1] = second
    canonical_haplotypes = np.empty((k, n_sites), dtype=np.int64)
    canonical_bytes = np.empty((k, n_sites), dtype=np.int8)
    for index in range(k):
        source = order[index]
        for site in range(n_sites):
            canonical_haplotypes[index, site] = haplotypes[source, site]
            canonical_bytes[index, site] = byte_rows[source, site]
    return canonical_haplotypes, canonical_assignments, canonical_bytes, inverse


@kernel(
    overloads=(
        (numba.types.Array(numba.boolean, 2, "C", readonly=False),),
        (numba.types.Array(numba.int64, 2, "C", readonly=False),),
        (numba.types.Array(numba.uint8, 2, "C", readonly=False),),
        (numba.types.Array(numba.int64, 2, "C", readonly=True),),
    ),
    cache=True,
    nogil=True,
)
def lexicographic_row_order(rows):
    """The stable lexicographic order of a panel's rows compared numerically, first site most significant: the
    permutation ``np.lexsort(rows.T[::-1])``, computed by one compiled insertion sort."""
    k = rows.shape[0]
    n_sites = rows.shape[1]
    order = np.arange(k)
    for index in range(1, k):
        current = order[index]
        position = index
        while position > 0:
            previous = order[position - 1]
            less = False
            for site in range(n_sites):
                a = rows[current, site]
                b = rows[previous, site]
                if a != b:
                    less = a < b
                    break
            if not less:
                break
            order[position] = previous
            position -= 1
        order[position] = current
    return order


@lru_cache(maxsize=64)
def _state_pairs(k):
    """Read-only state endpoints, shared by panels with the same founder count."""
    first, second = np.triu_indices(k)
    return (
        _readonly(np.concatenate((first, np.arange(k), [k]))),
        _readonly(np.concatenate((second, np.full(k + 1, k)))),
    )


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int64, 1, "C", readonly=readonly),
            numba.types.Array(numba.int32, 1, "C", readonly=readonly),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.int64,
        )
        for readonly in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _remap_tie_states(offsets, states, inverse, first, second, k):
    """Relabel tied states by the founder permutation; preserve sorted membership per sample."""
    n_pairs = k * (k + 1) // 2
    remapped = np.empty(len(states), dtype=np.int32)
    for index in range(len(states)):
        a, b = first[states[index]], second[states[index]]
        a = inverse[a] if a < k else k
        b = inverse[b] if b < k else k
        lo, hi = min(a, b), max(a, b)
        if hi < k:
            remapped[index] = lo * k - lo * (lo - 1) // 2 + hi - lo
        elif lo < k:
            remapped[index] = n_pairs + lo
        else:
            remapped[index] = n_pairs + k
    for sample in range(len(offsets) - 1):
        remapped[offsets[sample] : offsets[sample + 1]].sort()
    return remapped


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int16, 1, "C", readonly=ro),
            numba.types.Array(numba.int16, 1, "C", readonly=ro),
            numba.types.Array(numba.int32, 1, "C", readonly=ro),
            numba.types.Array(numba.int32, 1, "C", readonly=ro),
            numba.types.Array(numba.int64, 1, "C", readonly=inv_ro),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.int64,
        )
        for ro in (False, True)
        for inv_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _remap_bin_assignments_kernel(seg_a, seg_b, tie_offsets, tie_states, inverse, first, second, k):
    """Relabel RLE segment pairs and tied state indices by the canonical founder permutation."""
    n_segs = len(seg_a)
    new_a = np.empty(n_segs, dtype=np.int16)
    new_b = np.empty(n_segs, dtype=np.int16)
    for seg in range(n_segs):
        a = int(seg_a[seg])
        b = int(seg_b[seg])
        a = int(inverse[a]) if a < k else k
        b = int(inverse[b]) if b < k else k
        if b < a:
            a, b = b, a
        new_a[seg] = np.int16(a)
        new_b[seg] = np.int16(b)
    n_pairs = k * (k + 1) // 2
    n_ties = len(tie_states)
    new_ties = np.empty(n_ties, dtype=np.int32)
    for idx in range(n_ties):
        st = tie_states[idx]
        a = int(first[st])
        b = int(second[st])
        a = int(inverse[a]) if a < k else k
        b = int(inverse[b]) if b < k else k
        if b < a:
            a, b = b, a
        if b < k:
            new_ties[idx] = np.int32(a * k - a * (a - 1) // 2 + b - a)
        elif a < k:
            new_ties[idx] = np.int32(n_pairs + a)
        else:
            new_ties[idx] = np.int32(n_pairs + k)
    for seg in range(n_segs):
        t0 = tie_offsets[seg]
        t1 = tie_offsets[seg + 1]
        if t1 - t0 > 1:
            new_ties[t0:t1].sort()
    return new_a, new_b, new_ties


def remap_bin_assignments(rle: BinAssignments, inverse: np.ndarray) -> BinAssignments:
    """Remap ``rle`` founder labels through ``inverse[old] = new`` (canonical row order)."""
    k = rle.k
    state_first, state_second = _state_pairs(k)
    new_a, new_b, new_ties = _remap_bin_assignments_kernel(
        rle.seg_a, rle.seg_b, rle.tie_offsets, rle.tie_states, inverse, state_first, state_second, k
    )
    return BinAssignments(
        k=rle.k,
        n_samples=rle.n_samples,
        n_bins=rle.n_bins,
        bin_starts=rle.bin_starts,
        bin_stops=rle.bin_stops,
        seg_offsets=rle.seg_offsets,
        seg_bstart=rle.seg_bstart,
        seg_bstop=rle.seg_bstop,
        seg_a=_readonly(new_a),
        seg_b=_readonly(new_b),
        seg_cat=rle.seg_cat,
        tie_offsets=rle.tie_offsets,
        tie_states=_readonly(new_ties),
        unknown_float=rle.unknown_float,
    )


@kernel(
    overloads=tuple(
        (
            numba.types.Array(numba.int32, 1, "C", readonly=ro),
            numba.types.Array(numba.int32, 1, "C", readonly=ro),
            numba.types.Array(numba.int32, 1, "C", readonly=ro),
            numba.types.Array(numba.int16, 1, "C", readonly=ro),
            numba.types.Array(numba.int16, 1, "C", readonly=ro),
            numba.types.Array(numba.int8, 1, "C", readonly=ro),
            numba.types.Array(numba.int32, 1, "C", readonly=ro),
            numba.types.Array(numba.int32, 1, "C", readonly=ro),
            numba.types.Array(numba.int64, 1, "C", readonly=s_ro),
        )
        for ro in (False, True)
        for s_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _subset_bin_assignments_kernel(
    seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, seg_cat, tie_offsets, tie_states, samples
):
    m = len(samples)
    new_seg_off = np.zeros(m + 1, dtype=np.int32)
    total_segs = 0
    total_ties = 0
    for i in range(m):
        s = samples[i]
        s0 = seg_offsets[s]
        s1 = seg_offsets[s + 1]
        total_segs += s1 - s0
        new_seg_off[i + 1] = total_segs
        if s1 > s0:
            total_ties += tie_offsets[s1] - tie_offsets[s0]
    new_bstart = np.empty(total_segs, dtype=np.int32)
    new_bstop = np.empty(total_segs, dtype=np.int32)
    new_a = np.empty(total_segs, dtype=np.int16)
    new_b = np.empty(total_segs, dtype=np.int16)
    new_cat = np.empty(total_segs, dtype=np.int8)
    new_tie_off = np.zeros(total_segs + 1, dtype=np.int32)
    new_ties = np.empty(total_ties, dtype=np.int32)
    seg_pos = 0
    tie_pos = 0
    for i in range(m):
        s = samples[i]
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            new_bstart[seg_pos] = seg_bstart[seg]
            new_bstop[seg_pos] = seg_bstop[seg]
            new_a[seg_pos] = seg_a[seg]
            new_b[seg_pos] = seg_b[seg]
            new_cat[seg_pos] = seg_cat[seg]
            t0 = tie_offsets[seg]
            t1 = tie_offsets[seg + 1]
            for ti in range(t0, t1):
                new_ties[tie_pos] = tie_states[ti]
                tie_pos += 1
            seg_pos += 1
            new_tie_off[seg_pos] = tie_pos
    return new_seg_off, new_bstart, new_bstop, new_a, new_b, new_cat, new_tie_off, new_ties


def subset_bin_assignments(rle: BinAssignments, samples: np.ndarray) -> BinAssignments:
    """Restrict or permute ``rle`` along the sample axis by ``samples``."""
    idx = np.ascontiguousarray(samples, dtype=np.int64)
    (
        seg_off, seg_bs, seg_be, seg_a, seg_b, seg_cat, tie_off, tie_st
    ) = _subset_bin_assignments_kernel(
        rle.seg_offsets,
        rle.seg_bstart,
        rle.seg_bstop,
        rle.seg_a,
        rle.seg_b,
        rle.seg_cat,
        rle.tie_offsets,
        rle.tie_states,
        idx,
    )
    unk = np.ascontiguousarray(rle.unknown_float[idx], dtype=np.float64)
    return BinAssignments(
        k=rle.k,
        n_samples=len(idx),
        n_bins=rle.n_bins,
        bin_starts=rle.bin_starts,
        bin_stops=rle.bin_stops,
        seg_offsets=_readonly(seg_off),
        seg_bstart=_readonly(seg_bs),
        seg_bstop=_readonly(seg_be),
        seg_a=_readonly(seg_a),
        seg_b=_readonly(seg_b),
        seg_cat=_readonly(seg_cat),
        tie_offsets=_readonly(tie_off),
        tie_states=_readonly(tie_st),
        unknown_float=_readonly(unk),
    )


def canonical_solution(
    fit: FitResult, workspace: FixedKWorkspace | None, quanta: BlockQuanta | None = None
) -> FixedKSolution:
    """The canonical solution of a fit ``(H, A, per_sample_cost, unknown_slots, iterations, nll)``.

    ``fixed_point`` is set when ``workspace`` certifies the canonical rows (in that exact order)
    as a fixed point of its coordinate map; None means never certified. ``quanta``: the block's
    BlockQuanta (default: the workspace's when given).
    """
    if quanta is None and workspace is not None:
        quanta = workspace.quanta
    haplotypes, assignments, key_bytes, inverse = _canonical_panel_kernel(
        np.ascontiguousarray(fit[0], dtype=np.int64), np.ascontiguousarray(fit[1], dtype=np.int64)
    )
    offsets, states = (fit[6], fit[7]) if len(fit) > 6 else (None, None)
    if offsets is not None:
        k = len(haplotypes)
        state_first, state_second = _state_pairs(k)
        states = _readonly(_remap_tie_states(offsets, states, inverse, state_first, state_second, k))
    bin_rle = fit[8] if len(fit) > 8 else None
    if bin_rle is not None:
        bin_rle = remap_bin_assignments(bin_rle, inverse)
    certified = bool(workspace is not None and workspace.certifies_fixed_point(haplotypes))
    return FixedKSolution(
        haplotypes=_readonly(haplotypes),
        assignments=_readonly(assignments),
        per_sample_cost=fit[2],
        unknown_slots=fit[3],
        iterations=int(fit[4]),
        nll=float(fit[5]),
        fixed_point=certified,
        key=key_bytes.tobytes(),
        quanta=quanta,
        tie_offsets=offsets,
        tie_states=states,
        bin_assignments=bin_rle,
    )


def restricted(solution: FixedKSolution, samples: np.ndarray) -> FixedKSolution:
    """The same panel with only the ``samples`` rows of the sample arrays (nll re-summed)."""
    cost = solution.per_sample_cost[samples]
    offsets, states = subset_ties(solution, samples)
    bin_rle = None if solution.bin_assignments is None else subset_bin_assignments(solution.bin_assignments, samples)
    return FixedKSolution(
        haplotypes=solution.haplotypes,
        assignments=_readonly(solution.assignments[samples]),
        per_sample_cost=_readonly(cost),
        unknown_slots=_readonly(solution.unknown_slots[samples]),
        iterations=solution.iterations,
        nll=math.fsum(cost.tolist()),
        fixed_point=solution.fixed_point,
        key=solution.key,
        quanta=solution.quanta,
        tie_offsets=offsets,
        tie_states=states,
        bin_assignments=bin_rle,
    )


@kernel(overloads=((numba.types.Array(numba.uint8, 2, "C", readonly=False),),), cache=True, nogil=True)
def _compact_ties(mask):
    offsets = np.zeros(len(mask) + 1, dtype=np.int64)
    for sample in range(len(mask)):
        count = 0
        for state in range(mask.shape[1]):
            count += int(mask[sample, state] != 0)
        offsets[sample + 1] = offsets[sample] + (count if count > 1 else 0)
    states = np.empty(offsets[-1], dtype=np.int32)
    for sample in range(len(mask)):
        if offsets[sample + 1] == offsets[sample]:
            continue
        position = offsets[sample]
        for state in range(mask.shape[1]):
            if mask[sample, state]:
                states[position] = state
                position += 1
    return offsets, states


def compact_ties(mask: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Retain state IDs only for multi-state samples (singletons use the pair summary)."""
    offsets, states = _compact_ties(mask)
    if len(states) == 0:
        return None, None
    return _readonly(offsets), _readonly(states)


def subset_ties(solution: FixedKSolution, samples: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compact membership for a sample restriction or permutation."""
    if solution.tie_offsets is None:
        return None, None
    old = solution.tie_offsets
    assert solution.tie_states is not None  # compact_ties sets both or neither
    counts = np.diff(old)[samples]
    if not np.any(counts):
        return None, None
    offsets = np.zeros(len(samples) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    states = np.concatenate([solution.tie_states[old[s] : old[s + 1]] for s in samples])
    return _readonly(offsets), _readonly(states)


def solution_tie_mask(solution: FixedKSolution) -> np.ndarray:
    """Full winning-category membership, including singletons; fixtures without explicit membership use their assignment pair."""
    return assignment_tie_mask(solution.assignments, solution.k, solution.tie_offsets, solution.tie_states)


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.int64,
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.int64,
            numba.types.Omitted(None),
            numba.types.Omitted(None),
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.int64,
            numba.types.none,
            numba.types.none,
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.int64,
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.int64,
            numba.types.none,
            numba.types.none,
        ),
    ),
    cache=True,
    nogil=True,
)
def assignment_tie_mask(assignments, k, offsets=None, states=None):
    """Full state membership; explicit multi-state segments replace the singleton pair."""
    n_pairs = k * (k + 1) // 2
    mask = np.zeros((len(assignments), n_pairs + k + 1), dtype=np.uint8)
    for sample in range(len(assignments)):
        if offsets is not None and states is not None:
            if offsets[sample + 1] != offsets[sample]:
                for position in range(offsets[sample], offsets[sample + 1]):
                    mask[sample, states[position]] = 1
                continue
        a, b = assignments[sample, 0], assignments[sample, 1]
        if b < k:
            state = a * k - a * (a - 1) // 2 + b - a
        elif a < k:
            state = n_pairs + a
        else:
            state = n_pairs + k
        mask[sample, state] = 1
    return mask


def has_distinct_rows(solution: FixedKSolution) -> bool:
    """Whether the solution's K rows are pairwise distinct (a complete K panel)."""
    width = solution.sites
    key = solution.key
    if width == 0:
        return solution.k == 1
    return len({key[start : start + width] for start in range(0, len(key), width)}) == solution.k


def _nll_quantum(solutions, quanta):
    if quanta is not None:
        return quanta.nll
    for solution in solutions:
        if solution.quanta is not None:
            return solution.quanta.nll
    return BlockQuanta.floors().nll


def sort_solutions(
    solutions: Iterable[FixedKSolution],
    quanta: BlockQuanta | None = None,
    *,
    by_k: bool = True,
    counter: TieCounter | None = None,
    reverse: bool,
) -> list[FixedKSolution]:
    """Solutions in tie-class order of their NLLs (kind ``nll``; quanta: the block's, default the
    solutions' own), then smaller K, then the canonical key."""
    solutions = list(solutions)
    q = _nll_quantum(solutions, quanta)
    return class_sort(
        solutions,
        lambda s: s.nll,
        q,
        secondary=(lambda s: (s.k,)) if by_k else None,
        content=lambda s: s.key,
        counter=counter,
        kind="nll_order",
        reverse=fixed_policy("discovery.panel.order", q, reverse=reverse).reverse,
    )


def deduplicate(
    solutions: Iterable[FixedKSolution],
    beam_width: int | None = None,
    *,
    quanta: BlockQuanta | None = None,
    reverse: bool,
) -> tuple[FixedKSolution, ...]:
    """Distinct complete panels (by key), each with its lowest-NLL fit (a later fit replaces an
    earlier one only when better by more than the ``nll`` quantum), in tie-class order of NLL, then
    smaller K, then key (sort_solutions: the (nll, K, key) order with tie classes), optionally the
    first beam_width (the cut falls inside a class by K and key)."""
    solutions = [solution for solution in solutions if has_distinct_rows(solution)]
    q = _nll_quantum(solutions, quanta)
    q = fixed_policy("discovery.panel.dedup", q, reverse=reverse).quantum()
    unique: dict[bytes, FixedKSolution] = {}
    for solution in solutions:
        previous = unique.get(solution.key)
        if previous is None or solution.nll < previous.nll - q:
            unique[solution.key] = solution
    ordered = sort_solutions(unique.values(), quanta, reverse=reverse)
    return tuple(ordered if beam_width is None else ordered[:beam_width])


@kernel(
    overloads=(
        (
            numba.types.Array(numba.boolean, 2, "C", readonly=False),
            numba.int64,
            numba.types.Array(numba.uint8, 2, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _unknown_alleles_from_membership(observed, k, mask):
    """Exact Boolean carrier union, without per-founder fancy-index temporaries."""
    n, length = observed.shape
    carriers = np.zeros((k, n), dtype=np.bool_)
    state = 0
    for first in range(k):
        for second in range(first, k):
            for sample in range(n):
                if mask[sample, state]:
                    carriers[first, sample] = True
                    carriers[second, sample] = True
            state += 1
    for founder in range(k):
        for sample in range(n):
            if mask[sample, state + founder]:
                carriers[founder, sample] = True
    known = np.zeros((k, length), dtype=np.bool_)
    for founder in range(k):
        for sample in range(n):
            if carriers[founder, sample]:
                for site in range(length):
                    known[founder, site] |= observed[sample, site]
    return ~known


@kernel(
    overloads=tuple(
        (
            numba.int64,
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int16, 1, "C", readonly=True),
            numba.types.Array(numba.int16, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int32, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.int64, 1, "C", readonly=True),
            numba.types.Array(numba.boolean, 2, "C", readonly=o_ro),
        )
        for o_ro in (False, True)
    ),
    cache=True,
    nogil=True,
)
def _unknown_alleles_binned(
    k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b, tie_offsets, tie_states, first, second, observed
):
    n, length = observed.shape
    seen = np.zeros((k, length), dtype=np.bool_)
    if k == 0 or len(bin_starts) == 0:
        return ~seen
    for s in range(n):
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            lo = bin_starts[seg_bstart[seg]]
            hi = bin_stops[seg_bstop[seg] - 1]
            t0 = tie_offsets[seg]
            t1 = tie_offsets[seg + 1]
            if t1 == t0:
                a = int(seg_a[seg])
                b = int(seg_b[seg])
                if a < k and b < k and a != b:
                    for l in range(lo, hi):
                        if observed[s, l]:
                            seen[a, l] = True
                            seen[b, l] = True
                elif a < k:
                    for l in range(lo, hi):
                        if observed[s, l]:
                            seen[a, l] = True
            else:
                for ti in range(t0, t1):
                    st = tie_states[ti]
                    a = int(first[st])
                    b = int(second[st])
                    if a < k and b < k and a != b:
                        for l in range(lo, hi):
                            if observed[s, l]:
                                seen[a, l] = True
                                seen[b, l] = True
                    elif a < k:
                        for l in range(lo, hi):
                            if observed[s, l]:
                                seen[a, l] = True
    return ~seen


def unknown_alleles(
    assignments: np.ndarray,
    observed: np.ndarray,
    k: int,
    tie_mask: np.ndarray | None = None,
    *,
    bin_assignments: BinAssignments | None = None,
) -> np.ndarray:
    """bool[K, L]: True where no sample assigned to the founder (either copy; K = unknown copy) observes the site
    (exact integer counts): the founder's allele there is unknown. When ``bin_assignments`` is supplied, uses exact
    per-bin RLE carrier membership."""
    observed = np.ascontiguousarray(observed, dtype=np.bool_)
    if bin_assignments is not None:
        state_first, state_second = _state_pairs(int(k))
        return _unknown_alleles_binned(
            int(k),
            bin_assignments.bin_starts,
            bin_assignments.bin_stops,
            bin_assignments.seg_offsets,
            bin_assignments.seg_bstart,
            bin_assignments.seg_bstop,
            bin_assignments.seg_a,
            bin_assignments.seg_b,
            bin_assignments.tie_offsets,
            bin_assignments.tie_states,
            state_first,
            state_second,
            observed,
        )
    assignments = np.asarray(assignments, dtype=np.int64)
    if tie_mask is not None:
        return _unknown_alleles_from_membership(observed, k, tie_mask)
    known = np.zeros((k, observed.shape[1]), dtype=np.bool_)
    for copy in (0, 1):
        rows = assignments[:, copy]
        for founder in np.unique(rows[rows < k]):
            known[founder] |= observed[rows == founder].any(axis=0)
    return ~known


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.types.Array(numba.boolean, 2, "C", readonly=False),
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.types.Array(numba.boolean, 2, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def _known_content_bytes(haplotypes, unknown):
    k, length = haplotypes.shape
    masked = np.empty((k, length), dtype=np.uint8)
    for row in range(k):
        for site in range(length):
            masked[row, site] = np.uint8(255) if unknown[row, site] else np.uint8(haplotypes[row, site])
    # Unsigned byte order is the panel bytes order, including unknown (-1 -> 255).
    order = lexicographic_row_order(masked)
    result = np.empty(k * length + max(0, k - 1), dtype=np.uint8)
    position = 0
    for index in range(k):
        if index:
            result[position] = 124  # the b"|" row separator
            position += 1
        for site in range(length):
            result[position] = masked[order[index], site]
            position += 1
    return result


def known_content_key(haplotypes: np.ndarray, unknown: np.ndarray) -> bytes:
    """A panel's science: its rows with unknown alleles masked (-1), as a sorted multiset (bytes)."""
    haplotypes = np.asarray(haplotypes, dtype=np.int64)
    unknown = np.asarray(unknown, dtype=bool)
    return _known_content_bytes(haplotypes, unknown).tobytes() + b"#" + str(haplotypes.shape).encode()


def whole_class_cut(
    ordered: Sequence[_T],
    classes: Sequence[int],
    width: int,
    omissions: list[dict] | None = None,
    *,
    cause: str = "beam",
    scope: str = "NLL classes",
) -> tuple[list[_T], bool]:
    """Keep complete ranked classes until reaching ``width``, extending a straddling class
    through 2 x width. A larger straddling class after admitted classes is omitted whole. A leading
    class larger than 2 x width keeps its first 2 x width members in ``ordered`` (the tie
    convention's order inside the class, which TieSettings.reverse reverses) and records the rest
    as ``tie_class_at_budget``: the ranking cannot separate tied members, and admitting none would
    drop the best-ranked candidates altogether. Lower-ranked classes after the stopping boundary are
    ordinary truncations. Returns (kept, a straddling class was omitted or trimmed). At most
    2 x width items are kept, as before.
    """
    kept: list[_T] = []
    position = 0
    cut = False
    while position < len(ordered):
        stop = position + 1
        while stop < len(ordered) and classes[stop] == classes[position]:
            stop += 1
        if position and len(kept) >= width:
            break
        if len(kept) + stop - position > 2 * width:
            cut = True
            admitted = max(1, 2 * width) if not kept else 0
            kept.extend(ordered[position:position + admitted])
            if omissions is not None:
                omissions.append(
                    dict(
                        kind="tie_class_at_budget",
                        cause=cause + "_tie_class_at_budget",
                        count=stop - position - admitted,
                        scope=scope,
                        count_kind="exact",
                    )
                )
            position = stop
            break
        kept.extend(ordered[position:stop])
        position = stop
    if position < len(ordered) and omissions is not None:
        omissions.append(
            dict(
                kind="ranked_truncation",
                cause=cause + "_ranked_truncation",
                count=len(ordered) - position,
                scope=scope,
                count_kind="exact",
            )
        )
    return kept, cut


@kernel(
    overloads=(
        (numba.types.Array(numba.int64, 2, "C", readonly=False),),
        (numba.types.Array(numba.int64, 2, "C", readonly=True),),
    ),
    cache=True,
    nogil=True,
)
def _unique_binary_indices(rows):
    # packbits compares truth values. Preserve its equivalence classes and keep-first rule.
    binary = rows != 0
    order = lexicographic_row_order(binary)
    keep = np.empty(len(rows), dtype=np.int64)
    count = 0
    for position in range(len(order)):
        distinct = position == 0
        if position:
            for site in range(rows.shape[1]):
                if binary[order[position], site] != binary[order[position - 1], site]:
                    distinct = True
                    break
        if distinct:
            keep[count] = order[position]
            count += 1
    return keep[:count]


def unique_rows(matrix: np.ndarray) -> np.ndarray:
    """Distinct binary rows in lexicographic order (first occurrence kept), C-contiguous."""
    rows = np.asarray(matrix)
    if len(rows) <= 1:
        return np.array(rows, copy=True, order="C")
    return np.ascontiguousarray(rows[_unique_binary_indices(rows)])


def panel_key(haplotypes: np.ndarray) -> bytes:
    """Canonical key of a (not necessarily canonical) panel: its rows' int8 bytes in canonical
    order (equal to ``FixedKSolution.key`` of the same rows)."""
    matrix = np.asarray(haplotypes, dtype=np.int8)
    order = sorted(range(len(matrix)), key=lambda index: (matrix[index].tobytes(), index))
    return np.ascontiguousarray(matrix[order]).tobytes()


_LOG_TWO = math.log(2.0)


@lru_cache(maxsize=4096)
def log_haplotype_set_count(n_sites: int, k: int) -> float:
    """log C(2^L, K): the code length (nats) of an unordered set of K distinct binary rows of
    length L, as K stable log-ratio terms (no 2^L integer is formed). Memoised: a pure function of two
    integers, evaluated for every objective of a block search."""
    universe_log = n_sites * _LOG_TWO
    terms = [universe_log + math.log1p(-math.ldexp(float(index), -n_sites)) - math.log(index + 1) for index in range(k)]
    result = math.fsum(terms)
    if SET_COUNT_ROUNDING_FLOOR < result < 0.0:
        return 0.0
    return result


@kernel(
    overloads=(
        (
            numba.types.Array(numba.int64, 2, "C", readonly=False),
            numba.int64,
            numba.types.Array(numba.uint8, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
        ),
        (
            numba.types.Array(numba.int64, 2, "C", readonly=True),
            numba.int64,
            numba.types.Array(numba.uint8, 2, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
            numba.types.Array(numba.int64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    nogil=True,
)
def state_membership(assignments, k, tie_mask, state_kind, state_first, state_second):
    """Compact full membership and actual founder pairs (K denotes the unknown copy)."""
    n_samples = assignments.shape[0]
    n_states = state_kind.shape[0]
    first = np.empty(n_states, dtype=np.int64)
    second = np.empty(n_states, dtype=np.int64)
    lookup = np.full((k + 1, k + 1), -1, dtype=np.int64)
    for state in range(n_states):
        kind = state_kind[state]
        a = state_first[state] if kind < 2 else k
        b = state_second[state] if kind == 0 else k
        first[state], second[state] = a, b
        lookup[a, b] = state
    offsets = np.zeros(n_samples + 1, dtype=np.int64)
    with_ties = tie_mask.shape[0] == n_samples
    for sample in range(n_samples):
        size = 0
        if with_ties:
            for state in range(n_states):
                size += int(tie_mask[sample, state] != 0)
        offsets[sample + 1] = offsets[sample] + max(1, size)
    members = np.empty(offsets[-1], dtype=np.int64)
    for sample in range(n_samples):
        offset = offsets[sample]
        if with_ties:
            for state in range(n_states):
                if tie_mask[sample, state]:
                    members[offset] = state
                    offset += 1
        if offset == offsets[sample]:
            members[offset] = lookup[assignments[sample, 0], assignments[sample, 1]]
    return offsets, members, first, second


__all__ = [
    "BinAssignments",
    "FixedKSolution",
    "remap_bin_assignments",
    "subset_bin_assignments",
    "canonical_solution",
    "restricted",
    "compact_ties",
    "subset_ties",
    "solution_tie_mask",
    "assignment_tie_mask",
    "has_distinct_rows",
    "sort_solutions",
    "deduplicate",
    "unknown_alleles",
    "known_content_key",
    "whole_class_cut",
    "unique_rows",
    "panel_key",
    "log_haplotype_set_count",
    "lexicographic_row_order",
    "state_membership",
]
