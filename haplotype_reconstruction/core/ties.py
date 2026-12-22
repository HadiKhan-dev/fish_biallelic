"""Keep decisions stable under numerical noise through explicit, named tie policies.

Owns the six shared quanta, assembly quanta, leader-anchored tie classes, boundary
guards, content conventions and typed counters (EC30-34). Assembly path/linkage
orders belong to science.assembly.orders. Reversal, discovery keep settings and
census sinks are explicit arguments supplied by stages; this module performs no I/O.

Caller guide (EC30-34): name the decision and its original quantity,
units, direction and scale beside the call. State the exact discrete content key and
why equal keys are exchangeable. State each secondary preference separately: it is
science, not an arbitrary convention, and never reverses. Pass the same explicit
reverse setting through the whole decision. Record relevant boundary operands and
return typed diagnostics; only stage adapters turn them into payload dictionaries.
Do not use these classes for an incumbent-preference rule with a different mechanism.

Unless stated otherwise, public helpers do not mutate their inputs. Arrays returned
by TieClasses are newly allocated; the record is frozen but its arrays are owned by
the caller. Counters are mutable task-local accumulators; record() returns a frozen
snapshot. Inputs must have the documented shapes and exact, mutually comparable
keys: NumPy shape/conversion errors, IndexError for short keys, and TypeError for
incomparable keys propagate. There is no fallback that changes a decision on error.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from .kernels import kernel

# GL_NOISE is relative genotype-likelihood perturbation amplitude (dimensionless). NOISE_MARGIN is the
# dimensionless quantum-to-motion margin. NOISE_SCALE is the adopted power-of-two multiplier for relative
# scale coefficients without a recorded motion; it is 1024, not the exact ratio of calibration amplitudes.
GL_NOISE = 1e-6
NOISE_MARGIN = 16.0
NOISE_SCALE = 2.0**10


def noise_quantum(motion: float) -> float:
    """The smallest power of two at least NOISE_MARGIN times ``motion`` (a contrast's motion under GL_NOISE).

    No mutation. motion must be positive and finite; math domain/overflow errors propagate.
    """
    target = NOISE_MARGIN * float(motion)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("noise quantum requires a positive finite value")
    mantissa, exponent = math.frexp(target)
    return target if mantissa == 0.5 else math.ldexp(1.0, exponent)


# Contrast motions at relative GL noise 1e-6, in each kind's comparison units (nats except probability).
# The measured motions at 1e-9 noise are scaled by 1000, assuming linear motion with noise amplitude.
NOISE_MOTION: dict[str, float] = {
    "nll": 5.5e-5,
    "h_step": 1e-5,
    "improvement": 5.5e-5,
    "sample": 5e-6,
    "cell": 2e-6,
    "probability": 1e-6,
}
# (floor, relative factor of the scale) per decision kind; quantum = max(floor, factor x |scale|) (continuous in scale).
# Floors exceed each kind's motion by NOISE_MARGIN; relative factors use NOISE_SCALE where motion is unrecorded.
QUANTUM_KINDS: dict[str, tuple[float, float]] = {
    "nll": (noise_quantum(NOISE_MOTION["nll"]), 2.0**-30 * NOISE_SCALE),
    "h_step": (noise_quantum(NOISE_MOTION["h_step"]), 0.0),
    "improvement": (noise_quantum(NOISE_MOTION["improvement"]), 0.0),
    "sample": (noise_quantum(NOISE_MOTION["sample"]), 2.0**-36 * NOISE_SCALE),
    "cell": (noise_quantum(NOISE_MOTION["cell"]), 0.0),
    "probability": (noise_quantum(NOISE_MOTION["probability"]), 0.0),
}
# Retained for backward compatibility with downstream diagnostics/imports; leader-anchored balls cap span <= q.
WIDE_CLASS_QUANTA = 4.0
# A leader-anchored distance within this many noise motions of q is a boundary-guard event.
BOUNDARY_GUARD = 10.0


def tie_quantum(scale: float, kind: str) -> float:
    """The continuous tie quantum max(floor, factor x |scale|) of ``kind`` (see QUANTUM_KINDS).

    No mutation. Unknown kind raises KeyError; numeric conversion/domain errors propagate.
    """
    floor, factor = QUANTUM_KINDS[kind]
    scale_value = abs(float(scale))
    if not math.isfinite(scale_value):
        raise ValueError("tie quantum scale must be finite")
    return max(floor, factor * scale_value)


@dataclass(frozen=True)
class BlockQuanta:
    """The per-kind tie quanta of one decision scope (e.g. one discovery block); ``scale`` is its magnitude."""

    scale: float
    nll: float
    h_step: float
    improvement: float
    sample: float
    cell: float
    probability: float

    @classmethod
    def for_scale(cls, scale: float) -> BlockQuanta:
        """Build frozen quanta without mutation; float conversion/domain errors propagate."""
        scale = abs(float(scale))
        if not math.isfinite(scale):
            raise ValueError("block quanta scale must be finite")
        return cls(scale=scale, **{kind: tie_quantum(scale, kind) for kind in QUANTUM_KINDS})

    @classmethod
    def floors(cls) -> BlockQuanta:
        """Quanta without a scale (every kind at its floor)."""
        return cls.for_scale(0.0)


def block_scale(likelihood: np.ndarray, observed: np.ndarray, cohort: np.ndarray) -> float:
    """A discovery block's null NLL: every sample wholly unexplained, its observed cells under the cohort genotype
    law (sum_s sum_obs -log sum_g q_g GL), exactly rounded. Every panel's fit NLL is at most this plus the entry costs of the 2N unknown copies.

    Inputs float64[N,L,3] GL, bool[N,L] mask and float64[N,L,2] cohort homozygote shares (q0, q2) are unchanged.
    Returns nats; invalid shapes raise NumPy errors.
    """
    likelihood = np.asarray(likelihood, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    cohort = np.asarray(cohort, dtype=np.float64)
    if (
        likelihood.ndim == 3
        and observed.ndim == 2
        and cohort.ndim == 3
        and likelihood.shape == (observed.shape[0], observed.shape[1], 3)
        and cohort.shape == (observed.shape[0], observed.shape[1], 2)
    ):
        total, certified = _fused_block_scale(
            np.ascontiguousarray(likelihood),
            np.ascontiguousarray(observed),
            np.ascontiguousarray(cohort),
        )
        if certified:
            return float(total)
    q0, q2 = cohort[..., 0], cohort[..., 1]
    q1 = np.maximum(0.0, 1.0 - q0 - q2)
    # the fit's floors (science.discovery.fixed_k.workspace._observed_log_emissions): each genotype likelihood at
    # 1e-300, then the cell's mixture under the cohort genotype law
    floored = np.maximum(likelihood, 1e-300)
    mixture = q0 * floored[..., 0] + q1 * floored[..., 1] + q2 * floored[..., 2]
    maximum = np.maximum(mixture, 1e-300)
    # -log through scalar libm so the block scale, hence its quanta, is the same on every machine
    return math.fsum(-math.log(value) for value in maximum[observed].tolist())


@kernel(overloads="f64[3]:?, b[2]:?, f64[3]:?", cache=True, nogil=True)
def _fused_block_scale(likelihood, observed, cohort):
    """Certified TwoSum accumulation of block_scale over observed cells via scalar libm log."""
    n_samples = likelihood.shape[0]
    n_sites = likelihood.shape[1]
    running = 0.0
    errors = 0.0
    inexact = 0.0
    magnitude = 0.0
    for i in range(n_samples):
        for j in range(n_sites):
            if not observed[i, j]:
                continue
            q0 = cohort[i, j, 0]
            q2 = cohort[i, j, 1]
            q1 = 1.0 - q0 - q2
            if q1 < 0.0:
                q1 = 0.0
            g0 = likelihood[i, j, 0]
            if g0 < 1e-300:
                g0 = 1e-300
            g1 = likelihood[i, j, 1]
            if g1 < 1e-300:
                g1 = 1e-300
            g2 = likelihood[i, j, 2]
            if g2 < 1e-300:
                g2 = 1e-300
            mix = q0 * g0 + q1 * g1 + q2 * g2
            if mix < 1e-300:
                mix = 1e-300
            term = -math.log(mix)
            before = running
            total = before + term
            virtual = total - before
            err = (before - (total - virtual)) + (term - virtual)
            running = total
            low = errors
            low_total = low + err
            low_virtual = low_total - low
            inexact += abs((low - (low_total - low_virtual)) + (err - low_virtual))
            errors = low_total
            magnitude += abs(term)
    if magnitude == 0.0:
        return 0.0, True
    if magnitude <= 2.0**1000:
        rounded = running + errors
        if inexact == 0.0:
            if rounded != 0.0:
                return rounded, True
        elif abs(rounded) >= 2.0**-500:
            virtual = rounded - running
            residual = (running - (rounded - virtual)) + (errors - virtual)
            mantissa, exponent = math.frexp(abs(rounded))
            half_spacing = math.ldexp(1.0, exponent - (55 if mantissa == 0.5 else 54))
            bound = 2.0 * inexact
            if bound < 0.5 * half_spacing and half_spacing - abs(residual) > bound:
                return rounded, True
    return 0.0, False


@dataclass(frozen=True)
class TieClasses:
    """Leader-anchored tie classes of a value array (each class spans at most q).

    order: int64[n] element indices in decision order: (class, secondary, content).
    classes: int64[n] class index of each element (original indexing; 0 = the best class).
    spans: float64[C] max - min of each class (guaranteed <= quantum by construction).
    quantum: the q used.
    wide_classes: retained for compatibility (always 0 under leader-anchored balls).
    boundary_gaps: leader-anchored distances within the boundary guard of q, i.e. |gap - q| <= guard
        (boundary-guard events; empty when no motion is given).
    """

    order: np.ndarray
    classes: np.ndarray
    spans: np.ndarray
    quantum: float
    wide_classes: int = 0
    boundary_gaps: tuple = ()

    @property
    def wide(self) -> bool:
        """Report any wide class without mutation or additional validation."""
        return self.wide_classes > 0

    @property
    def tied_winner(self) -> bool:
        """The winner's class has more than one member (the decision was taken inside a tie)."""
        return bool(np.count_nonzero(self.classes == 0) > 1)

    @property
    def winner(self) -> int:
        """Return the winning original index; no mutation, IndexError for an empty decision."""
        return int(self.order[0])

    def members(self, class_index: int) -> np.ndarray:
        """Return new int64 member indices in decision order; unknown classes give an empty array."""
        return self.order[self.classes[self.order] == class_index]


def _exact_key(value):
    """A sort key for exact content data (bytes, str, ints, tuples of them, numpy integer arrays)."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuSU":
            raise TypeError("content keys must be exact discrete data, not floats")
        return (value.shape, np.ascontiguousarray(value).tobytes())
    if isinstance(value, (float, np.floating)):
        raise TypeError("content keys must be exact discrete data, not floats")
    if isinstance(value, tuple):
        return tuple(_exact_key(item) for item in value)
    return value


@kernel(overloads="f64[1]:?|f64[1]:A|f64[1]:A:ro, i64[1], f64*3, b", cache=True, nogil=True)
def _class_membership(x, exact_order, sign, quantum, guard, with_guard):
    """Partition sorted float64 values into leader-anchored balls (v - v_leader <= q) with boundary guards."""
    n = len(x)
    classes = np.empty(n, dtype=np.int64)
    spans = np.empty(n, dtype=np.float64)
    boundary = np.empty(max(0, n - 1), dtype=np.float64)
    current = -1
    boundary_count = 0
    previous = start_value = 0.0
    for position in range(n):
        i = exact_order[position]
        value = sign * x[i]
        if position and with_guard and value != start_value:
            gap = value - start_value
            if np.isfinite(gap) and abs(gap - quantum) <= guard:
                boundary[boundary_count] = gap
                boundary_count += 1
        if position == 0 or (value != start_value and not (value - start_value <= quantum)):
            if position:
                spans[current] = 0.0 if previous == start_value else previous - start_value
            current += 1
            start_value = value
        classes[i] = current
        previous = value
    if n:
        spans[current] = 0.0 if previous == start_value else previous - start_value
    return classes, spans[: current + 1], boundary[:boundary_count]


def tie_classes(
    values: Sequence[float] | np.ndarray,
    quantum: float,
    *,
    content: Sequence | None = None,
    secondary: Sequence | None = None,
    descending: bool = False,
    motion: float | None = None,
    reverse: bool = False,
) -> TieClasses:
    """Leader-anchored tie classes of ``values`` and the decision order.

    values: finite or infinite floats (NaN is refused). quantum: q > 0. content: one exact key per element (bytes,
    str, ints, tuples, integer arrays); None means the elements are exchangeable and their index order is used.
    secondary: optional exact keys applied after the class and before the content key (e.g. founder count).
    descending: larger values first (scores); the default puts smaller values first (NLLs, costs).
    motion: the measured noise motion of the compared quantity (e.g. NOISE_MOTION[kind]); enables the boundary guard.
    Sorting is by exact value (ties by content key); starting from each unassigned leader value v_leader, every
    subsequent value within v - v_leader <= q joins that class, so every class has span <= q by construction and no
    non-local width collapse can fire. Under reverse_conventions(reverse) the content key (or index) order inside a
    class is reversed; classes, values and secondary keys (stated preferences) are not.

        No inputs are mutated. Raises ValueError for NaN or nonpositive q, TypeError for floating content keys; key-
    length/index errors propagate.
    """
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    if np.isnan(x).any():
        raise ValueError("tie classes of NaN are undefined")
    if not math.isfinite(quantum) or quantum <= 0.0:
        raise ValueError("the tie quantum must be positive and finite")
    sign = -1.0 if descending else 1.0
    if content is None:
        exact_arr = np.argsort(-x if descending else x, kind="stable").astype(np.int64, copy=False)
        keys = None
    else:
        keys = [_exact_key(content[i]) for i in range(n)]
        xs = x.tolist()
        sx = [-v for v in xs] if descending else xs
        exact_order = sorted(range(n), key=lambda i: (sx[i], keys[i]))
        exact_arr = np.asarray(exact_order, dtype=np.int64)
    classes, spans_array, boundary = _class_membership(
        x,
        exact_arr,
        sign,
        float(quantum),
        0.0 if motion is None else BOUNDARY_GUARD * float(motion),
        motion is not None,
    )
    wide_classes = 0
    if len(spans_array) == n:
        if secondary is not None:
            for i in range(n):
                _exact_key(secondary[i])
        order = exact_arr
    else:
        rev_flag = reverse_conventions(reverse)
        if secondary is None:
            if keys is None:
                if rev_flag:
                    order = (n - 1 - np.argsort(classes[::-1], kind="stable")).astype(np.int64, copy=False)
                else:
                    order = np.argsort(classes, kind="stable").astype(np.int64, copy=False)
            else:
                cls_list = classes.tolist()
                if rev_flag:
                    # Stable C-level Timsort on (-class, key) reversed matches (class, _Descending(key))
                    # without allocating O(n) _Descending wrappers or invoking Python __lt__ O(n log n) times (F247).
                    order = np.asarray(
                        sorted(range(n), key=lambda i: (-cls_list[i], keys[i]), reverse=True),
                        dtype=np.int64,
                    )
                else:
                    order = np.asarray(
                        sorted(range(n), key=lambda i: (cls_list[i], keys[i])),
                        dtype=np.int64,
                    )
        else:
            second = [_exact_key(secondary[i]) for i in range(n)]
            cls_list = classes.tolist()
            if rev_flag:
                if keys is None:
                    idx = list(range(n - 1, -1, -1))
                else:
                    idx = sorted(range(n), key=keys.__getitem__, reverse=True)
                idx.sort(key=lambda i: (cls_list[i], second[i]))
                order = np.asarray(idx, dtype=np.int64)
            elif keys is None:
                order = np.asarray(
                    sorted(range(n), key=lambda i: (cls_list[i], second[i])),
                    dtype=np.int64,
                )
            else:
                order = np.asarray(
                    sorted(range(n), key=lambda i: (cls_list[i], second[i], keys[i])),
                    dtype=np.int64,
                )
    return TieClasses(
        order=order,
        classes=classes,
        spans=spans_array,
        quantum=float(quantum),
        wide_classes=wide_classes,
        boundary_gaps=tuple(boundary.tolist()),
    )


@dataclass(frozen=True)
class TieCount:
    """One kind's integer decision counts; no scientific input is retained or mutated."""

    kind: str = field(metadata={"role": "diagnostic", "axes": (), "units": "1", "dtype": "str"})
    decisions: int = field(default=0, metadata={"role": "diagnostic", "axes": (), "units": "1", "dtype": "int64"})
    inside_tie: int = field(default=0, metadata={"role": "diagnostic", "axes": (), "units": "1", "dtype": "int64"})
    wide: int = field(default=0, metadata={"role": "diagnostic", "axes": (), "units": "1", "dtype": "int64"})
    boundary: int = field(default=0, metadata={"role": "diagnostic", "axes": (), "units": "1", "dtype": "int64"})


@dataclass(frozen=True)
class TieCounts:
    """Immutable, kind-sorted snapshot for a stage's typed diagnostics."""

    entries: tuple[TieCount, ...] = field(
        metadata={"role": "diagnostic", "axes": ("kind",), "units": "1", "dtype": "record"}
    )


@dataclass(frozen=True)
class TieCensus:
    """Compared float values in original draw/decision order for one named decision."""

    kind: str = field(metadata={"role": "diagnostic", "axes": (), "units": "1", "dtype": "str"})
    key: str = field(metadata={"role": "diagnostic", "axes": (), "units": "1", "dtype": "str"})
    values: tuple[float, ...] = field(
        metadata={"role": "diagnostic", "axes": ("candidate",), "units": "policy kind", "dtype": "float64"}
    )


@dataclass(frozen=True)
class TieSettings:
    """Explicit run conventions and a task-local diagnostic sink, with no environment reads.

    Reverse and keep belong in derivation identities; the sink never does. Runtime
    constructs the settings; science only consumes them. ``keep`` applies to the
    named discovery conventions that callers may explicitly hold at default.
    """

    reverse: bool = False
    keep: tuple[str, ...] = ()
    census: Callable[[TieCensus], None] | None = None

    def reversed(self, name: str) -> bool:
        """Return a discovery convention's effective reversal without changing settings."""
        return rev(name, reverse=self.reverse, keep=self.keep)


class TieCounter:
    """Accumulate per-kind decisions, ties, wide classes and boundary gaps (EC30-34).

    Updates mutate only this accumulator; record() returns independent frozen values.
    Use SharedCounter for concurrent updates. Numeric conversion errors propagate.
    """

    def __init__(self):
        self._counts: dict[str, list[int]] = {}

    def add_counts(self, kind: str, decisions=0, inside_tie=0, wide=0, boundary=0) -> None:
        """Add integer counts to this accumulator; int conversion errors propagate."""
        d, i, w, b = int(decisions), int(inside_tie), int(wide), int(boundary)
        row = self._counts.get(kind)
        if row is None:
            self._counts[kind] = [d, i, w, b]
        else:
            row[0] += d
            row[1] += i
            row[2] += w
            row[3] += b

    def add(self, kind: str, ties: TieClasses, *, decided_inside: bool | None = None) -> None:
        """Mutate this counter by one decision; leave ties and its arrays unchanged."""
        self.add_counts(
            kind,
            1,
            int(ties.tied_winner if decided_inside is None else decided_inside),
            int(ties.wide_classes),
            len(ties.boundary_gaps),
        )

    def note(self, kind: str, *, inside_tie: bool = False, wide: int = 0, boundary: int = 0) -> None:
        """Mutate this counter by one threshold decision without a TieClasses value."""
        self.add_counts(kind, 1, int(bool(inside_tie)), int(wide), int(boundary))

    def merge(self, other: TieCounter) -> None:
        """Add another counter's snapshot to this counter; leave the other unchanged."""
        for entry in other.record().entries:
            self.add_counts(entry.kind, entry.decisions, entry.inside_tie, entry.wide, entry.boundary)

    def record(self) -> TieCounts:
        """Return a frozen kind-sorted snapshot; neither counter nor earlier snapshots change."""
        return TieCounts(tuple(TieCount(kind, *self._counts[kind]) for kind in sorted(self._counts)))

    def counts_state(self) -> dict[str, TieCount]:
        """A copy of the accumulated counts, in insertion order (a unit's progress snapshot, store.progress)."""
        return {kind: TieCount(kind, *row) for kind, row in self._counts.items()}

    def restore_counts(self, state: dict[str, TieCount]) -> None:
        """Replace the accumulated counts by a snapshot's (counts_state)."""
        self._counts = {
            kind: [entry.decisions, entry.inside_tie, entry.wide, entry.boundary] for kind, entry in state.items()
        }


def class_sort(
    items: Iterable,
    value: Callable,
    quantum: float,
    *,
    secondary: Callable | None = None,
    content: Callable | None = None,
    descending: bool = False,
    motion: float | None = None,
    counter: TieCounter | None = None,
    kind: str = "",
    reverse: bool = False,
) -> list:
    """``items`` in tie-class decision order (value classes, then class-internal secondary and content keys).

        Consumes items once, returns a new list, and increments counter when nonempty. Does not mutate items or
    their contents. Callback exceptions and tie_classes errors propagate.
    """
    items = list(items)
    if not items:
        return []
    ties = tie_classes(
        [value(item) for item in items],
        quantum,
        content=None if content is None else [content(item) for item in items],
        secondary=None if secondary is None else [secondary(item) for item in items],
        descending=descending,
        motion=motion,
        reverse=reverse,
    )
    if counter is not None:
        counter.add(kind or "unnamed", ties)
    return [items[i] for i in ties.order.tolist()]


def class_winner(
    items: Iterable,
    value: Callable,
    quantum: float,
    *,
    secondary: Callable | None = None,
    content: Callable | None = None,
    descending: bool = False,
    motion: float | None = None,
    counter: TieCounter | None = None,
    kind: str = "",
    reverse: bool = False,
):
    """The first item of :func:`class_sort`: the best leader-anchored class, anchored at the best value,
    cut by secondary and content keys.

        Returns None for empty items. Mutates a supplied counter through class_sort; all callback/classification
    errors propagate.
    """
    ordered = class_sort(
        items,
        value,
        quantum,
        secondary=secondary,
        content=content,
        descending=descending,
        motion=motion,
        counter=counter,
        kind=kind,
        reverse=reverse,
    )
    return ordered[0] if ordered else None


def improves(new: float, old: float, quantum: float, *, higher_is_better: bool = True) -> bool:
    """Whether ``new`` beats ``old`` by more than the quantum.

    No mutation or custom errors; operands and quantum use the original strict floating comparison.
    """
    return (new > old + quantum) if higher_is_better else (new < old - quantum)


def threshold_band(value: float, threshold: float, quantum: float) -> int:
    """-1 below the band [threshold - q, threshold + q], 0 inside, +1 above. For threshold rules that give values
    sitting exactly at a threshold a fixed conservative decision (use the band only where
    values can sit at the threshold mathematically).

    No mutation or custom errors; callers supply finite operands and the policy quantum.
    """
    if value < threshold - quantum:
        return -1
    if value > threshold + quantum:
        return 1
    return 0


def run_sample_order(sample_ids: Sequence[str], *, reverse: bool = False) -> np.ndarray:
    """int64[N] permutation putting a run's samples in canonical order (by name; names are unique and travel with the
    data, so the order does not depend on the input order). Applied once at the evidence entry.
    Reverse name order under reverse_conventions(reverse).

    Does not mutate names. Duplicate stringified names raise ValueError.
    """
    names = [str(name) for name in sample_ids]
    if len(set(names)) != len(names):
        raise ValueError("sample names must be unique for the canonical run order")
    return np.asarray(
        sorted(range(len(names)), key=lambda index: names[index], reverse=reverse_conventions(reverse)), dtype=np.int64
    )


def inverse_permutation(order: np.ndarray) -> np.ndarray:
    """The inverse of a permutation (inverse[order[i]] = i).

    Input int64[N] must be a permutation of range(N); it is unchanged. Out-of-range indices raise IndexError.
    """
    order = np.asarray(order, dtype=np.int64)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order), dtype=np.int64)
    return inverse


def census_enabled(sink: Callable[[TieCensus], None] | None = None) -> bool:
    """Whether an explicit diagnostic sink is collecting compared values.

    Does not call or mutate the sink; no custom errors are raised.
    """
    return sink is not None


def census(
    kind: str, key: str | None, values: Iterable[float], *, sink: Callable[[TieCensus], None] | None = None
) -> None:
    """Deliver the census record to the caller's sink; never open files.

        Consumes values only when sink and key are present. Inputs are unchanged; the sink may mutate its own
    collector. Float conversion and sink exceptions propagate. The stage adapter owns dictionary serialization.
    """
    if sink is not None and key is not None:
        sink(TieCensus(str(kind), str(key), tuple(float(value) for value in values)))


def reverse_conventions(reverse: bool = False) -> bool:
    """Return the explicit reversal hook; no process-global or environment state.

    No input mutation; returns bool(reverse), propagating a custom __bool__ error if supplied.
    """
    return bool(reverse)


def rev(name: str, *, reverse: bool = False, keep: Sequence[str] = ()) -> bool:
    """Reverse a discovery convention unless its name (or 'all') is explicitly kept.

    No mutation; keep is a sequence of exact policy names (or all), with no environment parsing.
    """
    return bool(reverse) and "all" not in keep and name not in keep


class _Descending:
    """A sort key that inverts the order of an exact key (conv_key under reversal)."""

    __slots__ = ("key",)

    def __init__(self, key):
        self.key = key

    def __lt__(self, other):
        return other.key < self.key

    def __gt__(self, other):
        return other.key > self.key

    def __le__(self, other):
        return other.key <= self.key

    def __ge__(self, other):
        return other.key >= self.key

    def __eq__(self, other):
        return isinstance(other, _Descending) and self.key == other.key

    def __hash__(self):
        return hash(self.key)

    def __repr__(self):
        return f"_Descending({self.key!r})"


def conv_key(key, *, reverse: bool = False):
    """An exact key in convention order: ``key`` itself, or a wrapper that sorts in reverse under the reversal. Use it
    only for the arbitrary (last) component of a sort key, never for values or stated preferences.

    No mutation. The wrapped discrete key must support comparison; comparison errors propagate.
    """
    return _Descending(key) if reverse_conventions(reverse) else key


def conv_argmax(values, *, reverse: bool = False) -> int:
    """np.argmax over the flattened values with exact ties going to the lowest index, or to the highest under the
    reversal.

    No mutation; NumPy errors for empty or invalid value arrays propagate.
    """
    a = np.ravel(np.asarray(values))
    if not reverse_conventions(reverse):
        return int(np.argmax(a))
    return int(len(a) - 1 - np.argmax(a[::-1]))


def conv_sorted(items: Iterable, key: Callable | None = None, *, reverse: bool = False) -> list:
    """sorted(items, key=key), or its exact reverse under the reversal (equal keys in reversed order too). For orders
    that are wholly conventions (e.g. a traversal by name or index); for (value, ..., content) orders use conv_key on
    the content component instead.

    Consumes items once, returns a new list; key/comparison exceptions propagate.
    """
    ordered = sorted(items, key=key)
    return ordered[::-1] if reverse_conventions(reverse) else ordered


ASSEMBLY_QUANTA: dict[str, tuple[float, float]] = {
    "refine_F": (2.0**-9, 2.0**-26),
    "join_ll": (2.0**-19, 2.0**-34),
    "join_ll_wide": (2.0**-19, 2.0**-30),
    "join_proxy": (2.0**-19, 2.0**-24),
    "beam": (2.0**-18, 2.0**-30),
    "count_margin": (2.0**-26, 0.0),
    "paint": (2.0**-30, 2.0**-30),
}
# Measured contrast motions: relative GL noise 1e-9, except refine_F at 1e-6. Pairs contain
# absolute motion and motion relative to the decision scale; max(absolute, relative x |scale|)
# enables the tie-class boundary guard.
ASSEMBLY_MOTION: dict[str, tuple[float, float]] = {
    "refine_F": (9e-5, 5e-10),
    "join_ll": (1.3e-7, 2.7e-12),
    "join_ll_wide": (1.3e-7, 5.7e-11),
    "join_proxy": (1.1e-7, 2.1e-9),
    "beam": (6.5e-8, 0.0),
    "count_margin": (1.3e-10, 0.0),
    "paint": (0.0, 0.0),
}


def quantum(kind: str, scale: float = 0.0) -> float:
    """The continuous tie quantum max(floor, factor x |scale|) of an assembly decision kind.

    No mutation; an unknown kind raises KeyError and numeric conversion errors propagate.
    Non-finite scales return the kind's floor.
    """
    floor, factor = ASSEMBLY_QUANTA[kind]
    scale_value = abs(float(scale))
    return max(floor, factor * scale_value) if math.isfinite(scale_value) else floor


def motion(kind: str, scale: float = 0.0) -> float | None:
    """The measured noise motion of a decision kind's compared differences at ``scale`` (boundary guard).

    No mutation; an unknown kind raises KeyError and numeric conversion errors propagate.
    """
    absolute, relative = ASSEMBLY_MOTION[kind]
    scale = abs(float(scale)) if math.isfinite(scale) else 0.0
    return max(absolute, relative * scale) or None


def relevant_boundaries(
    values,
    ties_value: TieClasses,
    quantum_value: float,
    motion_value: float | None,
    *,
    descending: bool,
    cut: int | None = None,
) -> int:
    """Boundary-guard events of one decision: the leader-anchored distances that decide it lying within
    BOUNDARY_GUARD noise motions of q -- for a winner the leader-to-next-leader distance after the best class plus
    member distances inside the best class, for a truncation that keeps ``cut`` items the distances entering, inside
    and leaving the class the cut falls in. Gaps elsewhere in the list do not decide the winner or truncation.

    Inputs are unchanged; values and classes must share one element axis. NumPy/index errors propagate.
    """
    if motion_value is None or len(ties_value.classes) < 2:
        return 0
    if cut is not None and (cut <= 0 or cut >= len(ties_value.order)):
        return 0
    signed = (-1.0 if descending else 1.0) * np.asarray(values, dtype=np.float64)
    classes = np.asarray(ties_value.classes)
    count = int(classes.max()) + 1
    low = np.full(count, np.inf)
    np.minimum.at(low, classes, signed)
    if cut is None:
        focus_class = 0
        targets: tuple[int, ...] = (0,)
    else:
        focus_class = int(classes[ties_value.order[cut - 1]])
        targets = (focus_class - 1, focus_class)
    guard = BOUNDARY_GUARD * float(motion_value)
    events = 0
    for c in targets:
        if 0 <= c < count - 1:
            gap = low[c + 1] - low[c]
            if np.isfinite(gap) and abs(gap - quantum_value) <= guard:
                events += 1
    members = signed[classes == focus_class]
    if len(members) >= 2:
        leader = low[focus_class]
        for value in members.tolist():
            if value != leader:
                gap = float(value - leader)
                if math.isfinite(gap) and abs(gap - quantum_value) <= guard:
                    events += 1
    return events


def add_decision(
    counter,
    kind: str,
    ties_value: TieClasses,
    values,
    quantum_value: float,
    motion_value: float | None,
    *,
    descending: bool,
    cut: int | None = None,
) -> None:
    """Count one tie-class decision with its decision-relevant boundary events (see relevant_boundaries): a
    winner is inside a tie when its class has more than one member, a truncation when the cut falls inside a
    class (members on both sides of it).

        Mutates only counter (or no-ops when None); classification inputs are unchanged. Shape/index errors from
    relevant_boundaries propagate.
    """
    if counter is None:
        return
    if cut is None:
        inside = ties_value.tied_winner
    else:
        order = ties_value.order
        inside = bool(0 < cut < len(order) and ties_value.classes[order[cut - 1]] == ties_value.classes[order[cut]])
    boundary = relevant_boundaries(values, ties_value, quantum_value, motion_value, descending=descending, cut=cut)
    counter.add_counts(kind, 1, int(inside), int(ties_value.wide_classes), boundary)


def count_vector_classes(
    counter: TieCounter | None, kind: str, wide: int, boundary: Sequence, decided_inside: bool
) -> None:
    """Add one vectorised tie-class decision (path_class_order) to a TieCounter.

    Mutates only counter. Count conversion errors propagate.
    """
    if counter is None:
        return
    counter.add_counts(kind, 1, int(bool(decided_inside)), int(wide), len(boundary))


def truncate(items: list, ties_value: TieClasses, limit: int, cap: int | None = None) -> list:
    """Keep up to ``limit`` items in deterministic tie-class decision order ``(class, secondary, content)``.

    Fixed-budget retention avoids both the all-or-nothing cut-class collapse at ``end == cap + 1`` and
    unbounded first-class retention at ``start == 0``. ``cap`` is accepted for signature compatibility and
    does not expand the budget beyond ``limit``. ``items`` are in the original indexing of ``ties_value``.

        Does not mutate items or tie arrays. Nonpositive limits return an empty list; index errors propagate.
    """
    del cap
    if limit <= 0:
        return []
    order = ties_value.order.tolist()
    return [items[i] for i in order[:limit]]


def census_key(*parts) -> str:
    """A census decision key from parts (joined with '/').

    No mutation; string conversion errors from parts propagate.
    """
    return "/".join(str(part) for part in parts)


class SharedCounter(TieCounter):
    """Protect each counter update and immutable snapshot across a task's threads."""

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()

    def add_counts(self, kind, decisions=0, inside_tie=0, wide=0, boundary=0):
        """Mutate this counter under its lock; conversion errors propagate to the caller."""
        with self._lock:
            super().add_counts(kind, decisions, inside_tie, wide, boundary)

    def merge(self, other: TieCounter) -> None:
        """Atomically fold another counter's snapshot into this counter without holding both locks."""
        entries = other.record().entries
        with self._lock:
            for entry in entries:
                super().add_counts(entry.kind, entry.decisions, entry.inside_tie, entry.wide, entry.boundary)

    def record(self) -> TieCounts:
        """Return a frozen snapshot under the update lock without mutating any counts."""
        with self._lock:
            return super().record()

    def counts_state(self) -> dict[str, TieCount]:
        with self._lock:
            return super().counts_state()

    def restore_counts(self, state: dict[str, TieCount]) -> None:
        with self._lock:
            super().restore_counts(state)


@dataclass(frozen=True)
class TiePolicy:
    """A named decision's quantum and arbitrary content convention, with no hidden state.

    Domain-specific content keys are supplied by the caller; secondary keys are priors
    and never reverse. Instances are immutable and can travel to process workers.
    """

    name: str
    kind: str
    reverse: bool = False
    fixed_quantum: float | None = None

    def quantum(self, scale: float = 0.0) -> float:
        """Return this decision's continuous quantum at its magnitude."""
        if self.fixed_quantum is not None:
            return self.fixed_quantum
        return quantum(self.kind, scale) if self.kind in ASSEMBLY_QUANTA else tie_quantum(scale, self.kind)

    def motion(self, scale: float = 0.0) -> float | None:
        """Return the declared noise motion used by the boundary guard."""
        if self.fixed_quantum is not None:
            return None
        return motion(self.kind, scale) if self.kind in ASSEMBLY_QUANTA else NOISE_MOTION[self.kind]

    def classes(
        self,
        values: Sequence[float] | np.ndarray,
        *,
        scale: float = 0.0,
        content: Sequence | None = None,
        secondary: Sequence | None = None,
        descending: bool = False,
    ) -> TieClasses:
        """Classify values with this policy; inputs are not mutated."""
        return tie_classes(
            values,
            self.quantum(scale),
            content=content,
            secondary=secondary,
            descending=descending,
            motion=self.motion(scale),
            reverse=self.reverse,
        )


# Semantic names are aliases of existing kinds, never new numerical tolerances.
_POLICY_KINDS = {
    "assembly.refine.accept": "refine_F",
    "assembly.join.panel": "join_ll",
    "assembly.join.wide": "join_ll_wide",
    "assembly.join.proxy": "join_proxy",
    "assembly.beam": "beam",
    "assembly.count.margin": "count_margin",
    "assembly.paint": "paint",
}


def policy(name: str, *, kind: str | None = None, reverse: bool = False) -> TiePolicy:
    """Bind a named decision to an existing kind; unknown kinds raise ValueError.

    The six shared names and seven assembly kinds work directly. A new semantic name
    requires an explicit kind, so a missing policy never silently picks a tolerance.

    No mutation. Unknown policy/kind raises ValueError; the caller documents content and secondary order.
    """
    selected = kind if kind is not None else _POLICY_KINDS.get(name, name)
    if selected not in QUANTUM_KINDS and selected not in ASSEMBLY_QUANTA:
        raise ValueError(f"unknown tie policy {name!r} (kind {selected!r})")
    return TiePolicy(name, selected, bool(reverse))


def fixed_policy(name: str, quantum: float, *, reverse: bool) -> TiePolicy:
    """Bind a named leader-anchored decision to its caller's fixed quantum.

    The owning parameters module documents the constant and provenance. This does
    not convert anchored bands or incumbent preferences into class rules. No input
    mutation; nonpositive or nonfinite quanta raise ValueError. No motion guard is
    inferred for a fixed quantum without a declared noise motion.
    """
    if not math.isfinite(quantum) or quantum <= 0:
        raise ValueError("a fixed tie quantum must be positive and finite")
    return TiePolicy(name, "fixed", bool(reverse), float(quantum))


__all__ = [
    "noise_quantum",
    "tie_quantum",
    "BlockQuanta",
    "block_scale",
    "TieClasses",
    "tie_classes",
    "TieCounter",
    "TieCount",
    "TieCounts",
    "TieCensus",
    "class_sort",
    "class_winner",
    "improves",
    "threshold_band",
    "run_sample_order",
    "inverse_permutation",
    "census_enabled",
    "census",
    "reverse_conventions",
    "rev",
    "conv_key",
    "conv_argmax",
    "conv_sorted",
    "quantum",
    "motion",
    "relevant_boundaries",
    "add_decision",
    "count_vector_classes",
    "truncate",
    "census_key",
    "SharedCounter",
    "TiePolicy",
    "TieSettings",
    "fixed_policy",
    "policy",
    "GL_NOISE",
    "NOISE_MARGIN",
    "NOISE_SCALE",
    "NOISE_MOTION",
    "QUANTUM_KINDS",
    "WIDE_CLASS_QUANTA",
    "BOUNDARY_GUARD",
    "ASSEMBLY_QUANTA",
    "ASSEMBLY_MOTION",
]
