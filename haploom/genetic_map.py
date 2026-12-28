"""Translate a supplied map and a fallback rate into adjacent genetic distances."""

import math
import warnings
from array import array
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal, DecimalException, InvalidOperation, Overflow, localcontext
from functools import cache
from numbers import Real
from operator import index
from pathlib import Path

import numpy as np

from ._arrays import marker_positions, marker_vector


@dataclass(frozen=True)
class MapIntervals:
    """Adjacent marker distances and the physical part supplied by the fallback."""

    intervals_morgans: np.ndarray
    fallback_bp: np.ndarray


@dataclass(frozen=True)
class _Curve:
    knots: np.ndarray
    increments: np.ndarray


def _scan(knots, increments, fallback, sites, distance, uncovered, start, stop):
    """Walk disjoint adjacent gaps, visiting each interior knot at most once."""
    k = np.searchsorted(knots, sites[start], side="right")
    for i in range(start, stop):
        left, right = sites[i], sites[i + 1]
        if left < 1 or right <= left:
            return False
        outside = 0
        if left < knots[0]:
            outside = min(right, knots[0]) - left
            left += outside
            if left == knots[0]:
                k = 1

        total, carry = 0.0, 0.0
        while left < right and k < len(knots):
            # Sum complete runs directly. Batches of 64 bound rounding in
            # each subtotal and avoid divisions on very sparse marker grids.
            if left == knots[k - 1] and k + 63 < len(knots) and knots[k + 63] <= right:
                piece = increments[k - 1:k + 63].sum()
                k += 64
                left = knots[k - 1]
            else:
                # Rounding the per-bp slope first can erase much of a small rise.
                end = min(right, knots[k])
                fraction = (end - left) / (knots[k] - knots[k - 1])
                piece = increments[k - 1] * fraction
                left = end
                if left == knots[k]:
                    k += 1
            # Compensate long runs of tiny rises in a single marker gap.
            adjusted = piece - carry
            updated = total + adjusted
            carry = (updated - total) - adjusted
            total = updated

        outside += right - left
        uncovered[i] = outside
        distance[i] = total + (outside / 1e8) * fallback
        if not math.isfinite(distance[i]):
            return False
    return True


@cache
def _kernels():
    from numba import njit
    from numba.extending import register_jitable

    register_jitable(_scan)

    @njit(cache=True, nogil=True)
    def serial_blocks(knots, increments, fallback, sites, distance, uncovered, team):
        n = len(distance)
        valid = True
        for block in range(team):
            j = np.int64(block)
            if not _scan(knots, increments, fallback, sites, distance, uncovered,
                         j * n // team, (j + 1) * n // team):
                valid = False
        return valid

    return njit(cache=True, nogil=True)(_scan), serial_blocks


def _integrate(curve, fallback, sites, threads):
    n = len(sites) - 1
    result = MapIntervals(np.empty(n), np.empty(n, dtype=np.int64))
    if not n:
        return result
    args = (curve.knots, curve.increments, fallback, sites, result.intervals_morgans, result.fallback_bp)
    # On 65,536 markers eight threads beat a full 76-core team, and
    # serial won on 256-marker streams. Only bound launch overhead here.
    team = min(threads, max(1, len(sites) // 8192))
    if len(sites) + len(curve.knots) <= 16:
        # Avoid loading a compiler for a handful of intervals in a short command.
        valid = _scan(*args, 0, n)
    elif team == 1:
        valid = _kernels()[0](*args, 0, n)
    else:
        from concurrent.futures import ThreadPoolExecutor

        scan = _kernels()[0]

        def chunk(block):
            return bool(scan(*args, block * n // team, (block + 1) * n // team))

        if not scan.signatures:
            valid = chunk(0)
            with ThreadPoolExecutor(max_workers=team - 1) as pool:
                futures = [pool.submit(chunk, block) for block in range(1, team)]
                for future in futures:
                    valid = future.result() and valid
        else:
            with ThreadPoolExecutor(max_workers=team - 1) as pool:
                futures = [pool.submit(chunk, block) for block in range(1, team)]
                valid = chunk(0)
                for future in futures:
                    valid = future.result() and valid
    if not valid:
        raise ValueError("expected strictly increasing positive marker bp and finite genetic intervals")
    return result


@dataclass(frozen=True)
class GeneticMap:
    """Read once with load_map. Contig names match exactly."""

    _curves: dict[str, _Curve]
    _fallback_cm_per_mb: float

    @property
    def storage_bytes(self):
        """Array data plus estimated per-curve overhead in a reader."""
        return sum(x.knots.nbytes + x.increments.nbytes + 2048 for x in self._curves.values())

    def require_overlap(self, contigs):
        """Require a supplied map to name at least one retained contig."""
        if self._curves and not any(name in self._curves for name in contigs):
            raise ValueError("no retained contig matches the supplied genetic map")

    def project(self, contig, positions_bp, *, threads=1) -> MapIntervals:
        """Distances in Morgans and fallback bp between consecutive markers.

        Markers are strictly increasing positive integer bp. One marker
        gives empty results. A missing contig uses the fallback throughout.
        threads bounds the team scanning a supplied map and defaults to one.
        """
        if not isinstance(contig, str) or not contig:
            raise ValueError("supply a nonempty contig name")
        try:
            threads = index(threads)
        except TypeError as exc:
            raise ValueError("threads must be a positive integer") from exc
        if threads < 1:
            raise ValueError("threads must be a positive integer")
        curve = self._curves.get(contig)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            if curve is not None:
                # Check order and interval range during the scan itself.
                sites = np.require(marker_vector(positions_bp), np.int64, ["C", "A", "W"])
                return _integrate(curve, self._fallback_cm_per_mb, sites, threads)
            bp = np.diff(marker_positions(positions_bp))
            result = MapIntervals((bp / 1e8) * self._fallback_cm_per_mb, bp)
        if not np.isfinite(result.intervals_morgans).all():
            raise ValueError("genetic interval outside binary64 range")
        return result


_SHAPEIT = {
    ("position", "combined_rate(cm/mb)", "genetic_map(cm)"),
    ("position", "rate(cm/mb)", "map(cm)"),
    ("physical_bp", "rate_cm/mb", "cumulative_cm"),
}


def _records(path, assigned):
    mode = None
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if mode is None:
                header = tuple(value.lower() for value in fields)
                if header == ("chromosome", "position_bp", "map_cm"):
                    mode = "combined"
                    continue
                if header in _SHAPEIT:
                    if assigned is None:
                        raise ValueError(f"{path}: assign the SHAPEIT file to a contig")
                    mode = "shapeit"
                    continue
                mode = "plink"
            try:
                if mode == "combined":
                    contig, bp, cm = fields
                elif mode == "shapeit":
                    bp, rate, cm = fields
                    contig = assigned
                    # The advisory rate still has to be nonnegative.
                    # A negative decimal can round to binary64 minus zero.
                    if not 0 <= float(rate) < math.inf or Decimal(rate) < 0:
                        raise ValueError("invalid local rate")
                else:
                    contig, _, cm, bp = fields
                if assigned is not None and assigned != contig:
                    raise ValueError(f"expected contig {assigned!r}, got {contig!r}")
                # Decimal silently drops even misplaced separators such as 1__2.
                # Validate their placement without rounding the coordinate.
                if "_" in cm:
                    float(cm)
                position, coordinate = int(bp), Decimal(cm)
                if not 0 <= position <= np.iinfo(np.int64).max or not coordinate.is_finite():
                    raise ValueError("expected nonnegative int64 bp and finite cumulative cM")
            except (ValueError, DecimalException) as exc:
                raise ValueError(f"{path}:{number}: invalid {mode} map row ({exc})") from exc
            yield contig, position, coordinate


def map_memory(source, contigs, *, generating=False):
    """Estimate retained knot buffers and peak setup bytes before parsing."""
    if not source:
        return 0, 0
    assigned = isinstance(source, dict)
    names = dict.fromkeys(contigs, 0)
    curves = len(source) if assigned else len(names)
    rows = 0
    for label, path in (source.items() if assigned else [(None, source)]):
        with Path(path).open(encoding="utf-8-sig") as stream:
            if assigned:
                count = sum(1 for _ in stream)
                rows += count
                if label in names:
                    names[label] = count
                continue
            # A combined map can cover additional scaffolds. Charge each
            # extra run without retaining an unbounded set of new names.
            previous = None
            for line in stream:
                fields = line.split(None, 1)
                if not fields or fields[0].startswith("#"):
                    continue
                rows += 1
                name = fields[0]
                if name in names:
                    names[name] += 1
                elif name != previous:
                    curves += 1
                previous = name
    # Two eight-byte arrays per curve, with growth room and curve metadata.
    # Allow a moving buffer during growth and one bounded validation slice.
    retained = 20 * rows + 2048 * curves
    # A generating plan also projects each chromosome once. Allow the
    # previous axis to coexist until its replacement is fully constructed.
    axis = 80 * (2 + max(names.values(), default=0)) if generating else 0
    return retained, retained + max(12 * rows, axis) + (2 << 20)


def _read_curves(path, assigned):
    positions, increments, previous = {}, {}, {}
    for contig, bp, cm in _records(path, assigned):
        if contig not in previous:
            positions[contig], increments[contig] = array("q"), array("d")
        else:
            if bp <= positions[contig][-1] or cm < previous[contig]:
                raise ValueError(f"{path}: {contig} needs strictly increasing bp and nondecreasing cM")
            # Subtract file decimals first. A large offset must not erase
            # a small positive distance or make a decreasing map appear flat.
            distance = float((cm - previous[contig]) / 100)
            if not math.isfinite(distance) or (distance == 0 and cm > previous[contig]):
                raise ValueError(f"{path}: {contig} distance outside binary64 range")
            increments[contig].append(distance)
        positions[contig].append(bp)
        previous[contig] = cm
    if not positions:
        raise ValueError(f"{path}: no map records")
    for contig, bp in positions.items():
        if len(bp) < 2:
            raise ValueError(f"{path}: {contig} needs at least two map knots")
        x = np.frombuffer(bp, dtype=np.int64)
        delta = np.frombuffer(increments[contig], dtype=np.float64)
        if not delta.any():
            warnings.warn(f"{path}: {contig} has a flat map. Keeping zero distance inside its knots.", stacklevel=3)
        # Every positive segment must support a one-bp projection.
        with np.errstate(under="ignore"):
            for i in range(0, len(delta), 65536):
                segment = delta[i:i + 65536]
                interior = segment * (1.0 / np.diff(x[i:i + len(segment) + 1]))
                if np.any((segment > 0) & (interior == 0)):
                    raise ValueError(f"{path}: {contig} rate below binary64 resolution")
        yield contig, _Curve(x, delta)


def fallback_rate(rate):
    """Convert a working rate to usable binary64 cM per Mb."""
    if not isinstance(rate, Real) or isinstance(rate, bool) or not 0 <= rate < math.inf:
        raise ValueError("fallback_cm_per_mb must be finite and nonnegative")
    try:
        fallback = float(rate)
    except OverflowError as exc:
        raise ValueError("fallback rate outside binary64 range") from exc
    if not math.isfinite(fallback):
        raise ValueError("fallback rate outside binary64 range")
    if rate > 0 and fallback * 1e-8 == 0:
        raise ValueError("fallback rate below binary64 resolution")
    return fallback


def load_map(source, *, fallback_cm_per_mb) -> GeneticMap:
    """Load a combined or PLINK file, a contig-to-path dict (also SHAPEIT), or None.

    File coordinates are cumulative cM. A finite nonnegative fallback in
    cM/Mb covers only absent chromosomes and uncovered tails. See
    docs/haploom.md for formats, examples and costs. Invalid data raise ValueError.
    """
    fallback = fallback_rate(fallback_cm_per_mb)
    curves = {}
    if source is not None:
        files = source.items() if isinstance(source, dict) else [(None, source)]
        for assigned, path in files:
            if isinstance(source, dict) and (not isinstance(assigned, str) or not assigned):
                raise ValueError("assign a nonempty contig name to each map file")
            try:
                # Isolate parsing flags and arithmetic from the caller. Decimal128
                # precision leaves guard digits before conversion to binary64.
                context = Context(prec=34, rounding=ROUND_HALF_EVEN, Emin=-6143, Emax=6144,
                                  traps=[InvalidOperation, Overflow])
                with localcontext(context):
                    curves.update(_read_curves(path, assigned))
            except (DecimalException, OSError, TypeError) as exc:
                raise ValueError(f"cannot read genetic map {path}: {exc}") from exc
    return GeneticMap(curves, fallback)
