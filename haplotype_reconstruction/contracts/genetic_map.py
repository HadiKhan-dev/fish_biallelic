"""Preserve one cumulative map and its forward/inverse coordinate conventions (EC27).

Owns ChromosomeGeneticMap and GeneticMapSet; no I/O, engine
or science imports. Inverse plateaus select the leftmost knot at equality and
start strictly higher coordinates after the plateau's right edge. Tails use the
same fallback slope in both directions; zero slope refuses unattainable values.
Map identity uses SHA-256 of the declared byte encoding.
Method: docs/genetic_maps.md. Derived _morgans and _digest are rebuilt
from copied positions_bp and map_cm and never stored.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.kernels import kernel
from ..core.positions import insertion_indices
from .roles import record_field

__all__ = [
    "ChromosomeGeneticMap",
    "GeneticMap",
    "GeneticMapSet",
    "DEFAULT_RATE_CM_PER_MB",
]
# Default constant recombination rate in cM/Mb.
DEFAULT_RATE_CM_PER_MB = 5.0
_MAP_FORMAT = "piecewise_linear_cm_v1"
_SORTED_INTERP_MIN_POS = 1024
_SORTED_INTERP_MIN_KNOTS = 64


@kernel(overloads="f64[1]:?, f64[1]:ro, f64[1]:ro, f64, i64, f64[1]", cache=True, nogil=True)
def _interp_sorted(positions, knots, morgans, rate, start_j, out):
    """Bit-identical two-pointer piecewise-linear interpolation with fallback tails for sorted 1-D positions."""
    n = positions.shape[0]
    last = knots.shape[0] - 1
    k_first = knots[0]
    m_first = morgans[0]
    k_last = knots[last]
    m_last = morgans[last]
    j = start_j
    for i in range(n):
        x = positions[i]
        if x < k_first:
            out[i] = m_first + (x - k_first) * rate
        elif x > k_last:
            out[i] = m_last + (x - k_last) * rate
        elif x == k_last:
            out[i] = m_last
        else:
            while j + 1 < last and knots[j + 1] <= x:
                j += 1
            k0 = knots[j]
            if x == k0:
                out[i] = morgans[j]
            else:
                slope = (morgans[j + 1] - morgans[j]) / (knots[j + 1] - k0)
                out[i] = slope * (x - k0) + morgans[j]


@dataclass(frozen=True, eq=False)
class ChromosomeGeneticMap:
    """One chromosome's map: knots (positions_bp float64[M] strictly increasing, map_cm float64[M]
    nondecreasing cumulative cM, M = 0 or M >= 2) and the fallback rate (cM/Mb) used without knots and beyond
    them."""

    contig: str = record_field("state")
    positions_bp: NDArray[np.float64] = record_field("state", units="bp", default=None)
    map_cm: NDArray[np.float64] = record_field("state", units="cM", default=None)
    default_rate_cm_per_mb: float = record_field("state", units="cM/Mb", default=DEFAULT_RATE_CM_PER_MB)
    _morgans: NDArray[np.float64] = record_field(
        "state",
        units="Morgans",
        stored=False,
        init=False,
        repr=False,
        compare=False,
    )
    _digest: str = record_field("state", stored=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "contig", str(self.contig))
        rate = float(self.default_rate_cm_per_mb)
        if not np.isfinite(rate) or rate < 0:
            raise ValueError("default_rate_cm_per_mb must be finite and nonnegative")
        set_(self, "default_rate_cm_per_mb", rate)
        if (self.positions_bp is None) != (self.map_cm is None):
            raise ValueError("positions_bp and map_cm must be supplied together")
        positions = np.array([] if self.positions_bp is None else self.positions_bp, dtype=np.float64)
        cm = np.array([] if self.map_cm is None else self.map_cm, dtype=np.float64)
        if positions.ndim != 1 or cm.shape != positions.shape:
            raise ValueError(f"{self.contig}: map positions and cumulative cM must be matching vectors")
        if len(positions):
            if len(positions) < 2:
                raise ValueError(f"{self.contig}: a supplied map needs at least two knots")
            if not np.all(np.isfinite(positions)) or np.any(positions < 0):
                raise ValueError(f"{self.contig}: physical positions must be finite and nonnegative")
            if np.any(np.diff(positions) <= 0):
                raise ValueError(f"{self.contig}: physical positions must be strictly increasing (no duplicates)")
            if not np.all(np.isfinite(cm)) or np.any(np.diff(cm) < 0):
                raise ValueError(f"{self.contig}: cumulative cM must be finite and nondecreasing")
        positions.flags.writeable = False
        cm.flags.writeable = False
        set_(self, "positions_bp", positions)
        set_(self, "map_cm", cm)
        morgans = cm / 100.0
        morgans.flags.writeable = False
        set_(self, "_morgans", morgans)
        digest = hashlib.sha256()
        digest.update(positions.astype("<f8").tobytes())
        digest.update(cm.astype("<f8").tobytes())
        set_(self, "_digest", digest.hexdigest())

    @property
    def has_map(self) -> bool:
        return bool(len(self.positions_bp))

    @property
    def fallback_rate_per_bp(self) -> float:
        """Morgans per bp of the fallback rate (5 cM/Mb = 5e-8)."""
        return self.default_rate_cm_per_mb / 1e8

    def cumulative_morgans(self, positions: ArrayLike) -> NDArray[np.float64] | np.float64:
        """Continuous genetic coordinates (Morgans), keeping the supplied cM origin.

        The fallback slope extends both tails continuously (the left extension can be negative if the first knot
        is labelled zero; distances stay nonnegative for ordered intervals). Scalar input gives scalar output.
        """
        positions = np.asarray(positions, dtype=np.float64)
        scalar = positions.ndim == 0
        if not self.has_map:
            result = positions * self.fallback_rate_per_bp
            return np.float64(result) if scalar else result
        knots, morgans = self.positions_bp, self._morgans
        rate = self.fallback_rate_per_bp
        if (
            not scalar
            and positions.ndim == 1
            and positions.shape[0] >= _SORTED_INTERP_MIN_POS
            and knots.shape[0] >= _SORTED_INTERP_MIN_KNOTS
            and positions.flags.c_contiguous
            and not np.isnan(positions[0])
            and bool(np.all(positions[1:] >= positions[:-1]))
        ):
            start_j = int(np.searchsorted(knots, positions[0], side="right")) - 1
            if start_j < 0:
                start_j = 0
            elif start_j > knots.shape[0] - 2:
                start_j = knots.shape[0] - 2
            result = np.empty(positions.shape[0], dtype=np.float64)
            _interp_sorted(positions, knots, morgans, rate, start_j, result)
            return result
        result = np.interp(positions, knots, morgans)
        result = np.where(positions < knots[0], morgans[0] + (positions - knots[0]) * rate, result)
        result = np.where(positions > knots[-1], morgans[-1] + (positions - knots[-1]) * rate, result)
        return np.float64(result) if scalar else result

    def interval_morgans(self, left: ArrayLike, right: ArrayLike) -> NDArray[np.float64] | np.float64:
        """Genetic length (Morgans) of ordered intervals [left, right]; endpoints broadcast."""
        left, right = np.broadcast_arrays(np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64))
        if np.any(right < left):
            raise ValueError("interval right endpoints must not precede left endpoints")
        scalar = left.ndim == 0
        if not self.has_map:
            result = (right - left) * self.fallback_rate_per_bp
            return np.float64(result) if scalar else result
        result = self.cumulative_morgans(right) - self.cumulative_morgans(left)
        return np.float64(result) if scalar else result

    def fallback_bp(self, left: ArrayLike, right: ArrayLike) -> NDArray[np.float64] | np.float64:
        """Physical length (bp) of ordered intervals [left, right] that the fallback rate measures: all of it without
        knots, else the parts before the first and after the last knot (a file's own distances are never rescaled)."""
        left, right = np.broadcast_arrays(np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64))
        if np.any(right < left):
            raise ValueError("interval right endpoints must not precede left endpoints")
        scalar = left.ndim == 0
        if not self.has_map:
            result = right - left
            return np.float64(result) if scalar else result
        first, last = self.positions_bp[0], self.positions_bp[-1]
        result = np.maximum(np.minimum(right, first) - left, 0.0) + np.maximum(right - np.maximum(left, last), 0.0)
        return np.float64(result) if scalar else result

    def with_fallback_rate(self, rate_cm_per_mb: float) -> "ChromosomeGeneticMap":
        """The same knots with another fallback rate (the rate of map-free contigs and of stretches beyond knots)."""
        rate = float(rate_cm_per_mb)
        if not np.isfinite(rate) or rate < 0:
            raise ValueError("default_rate_cm_per_mb must be finite and nonnegative")
        if rate == self.default_rate_cm_per_mb:
            return self
        clone = object.__new__(ChromosomeGeneticMap)
        set_ = object.__setattr__
        set_(clone, "contig", self.contig)
        set_(clone, "positions_bp", self.positions_bp)
        set_(clone, "map_cm", self.map_cm)
        set_(clone, "default_rate_cm_per_mb", rate)
        set_(clone, "_morgans", self._morgans)
        set_(clone, "_digest", self._digest)
        return clone

    def inverse_morgans(self, values: ArrayLike) -> NDArray[np.float64] | np.float64:
        """Physical positions of genetic coordinates (continuous-position simulation).

        A finite plateau returns its leftmost knot; coordinates strictly above it start after its right edge, so
        a continuous draw never lands in a zero-rate interval. With a zero fallback rate, coordinates outside the
        map's range cannot be inverted. A wholly constant map maps its only coordinate to zero (no map) or the
        first knot.
        """
        values = np.asarray(values, dtype=np.float64)
        scalar = values.ndim == 0
        rate = self.fallback_rate_per_bp
        if not self.has_map:
            if rate == 0:
                if np.any(values != 0):
                    raise ValueError("cannot invert unattainable coordinates with zero recombination rate")
                return np.float64(0.0) if scalar else np.zeros_like(values)
            result = values / rate
            return np.float64(result) if scalar else result
        knots, morgans = self.positions_bp, self._morgans
        low = values < morgans[0]
        high = values > morgans[-1]
        if rate == 0 and np.any(low | high):
            raise ValueError("cannot invert coordinates beyond map endpoints with zero fallback rate")
        right = insertion_indices(morgans, values) if values.ndim == 1 else np.searchsorted(morgans, values)
        right = np.clip(right, 0, len(morgans) - 1)
        left = np.maximum(right - 1, 0)
        span = morgans[right] - morgans[left]
        fraction = np.divide(values - morgans[left], span, out=np.zeros_like(values), where=span > 0)
        result = knots[left] + fraction * (knots[right] - knots[left])
        result = np.where(values == morgans[right], knots[right], result)
        if rate > 0:
            result = np.where(low, knots[0] + (values - morgans[0]) / rate, result)
            result = np.where(high, knots[-1] + (values - morgans[-1]) / rate, result)
        return np.float64(result) if scalar else result

    def identity(self) -> dict:
        """Small semantic identity (independent of the file it came from) for stage identities."""
        return dict(
            format=_MAP_FORMAT,
            contig=self.contig,
            default_rate_cm_per_mb=self.default_rate_cm_per_mb,
            knots=len(self.positions_bp),
            map_sha256=self._digest if self.has_map else None,
        )


@dataclass(frozen=True, eq=False)
class GeneticMapSet:
    """The run's genetic maps by exact chromosome name, with the fallback rate for the others."""

    maps: Mapping[str, ChromosomeGeneticMap] = record_field("state", default_factory=dict)
    default_rate_cm_per_mb: float = record_field("state", units="cM/Mb", default=DEFAULT_RATE_CM_PER_MB)

    def __post_init__(self) -> None:
        rate = ChromosomeGeneticMap("", default_rate_cm_per_mb=self.default_rate_cm_per_mb).default_rate_cm_per_mb
        object.__setattr__(self, "default_rate_cm_per_mb", rate)
        object.__setattr__(self, "maps", MappingProxyType(dict(self.maps)))

    def __reduce__(self) -> tuple[Any, ...]:
        return (GeneticMapSet, (dict(self.maps), self.default_rate_cm_per_mb))

    def with_fallback_rate(self, rate_cm_per_mb: float) -> "GeneticMapSet":
        """The same map files with another fallback rate, for map-free contigs and beyond every file's knots."""
        return GeneticMapSet({name: value.with_fallback_rate(rate_cm_per_mb) for name, value in self.maps.items()},
                             default_rate_cm_per_mb=rate_cm_per_mb)

    def for_contig(self, contig: str) -> ChromosomeGeneticMap:
        """The chromosome's map, or a map-free one with the fallback rate."""
        contig = str(contig)
        if contig in self.maps:
            return self.maps[contig]
        return ChromosomeGeneticMap(contig, default_rate_cm_per_mb=self.default_rate_cm_per_mb)

    def identity(self, contig: str | None = None) -> dict:
        if contig is not None:
            return self.for_contig(contig).identity()
        return dict(
            format=_MAP_FORMAT,
            default_rate_cm_per_mb=self.default_rate_cm_per_mb,
            chromosomes={name: self.maps[name].identity() for name in sorted(self.maps)},
        )


# Both public names identify the same constant-rate map type.
GeneticMap = ChromosomeGeneticMap
