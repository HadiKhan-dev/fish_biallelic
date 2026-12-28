"""A specified diploid cross on one contig. See docs/haploom.md for the full law."""

import json
from dataclasses import dataclass
from functools import cache
from hashlib import blake2b
from numbers import Integral, Real
from operator import index as integer_index

import numpy as np

from . import molecules
from ._arrays import check_entries, marker_positions, real_array
from .cohorts import _plan as _cohort_plan
from .stocks import meiosis as _meiosis


@dataclass(frozen=True)
class Observations:
    """Only these measurements and identifiers may cross into blind inference."""

    contig: str
    samples: tuple[str, ...]
    positions_bp: np.ndarray
    ad: np.ndarray


@dataclass(frozen=True)
class CrossTruth:
    """All generated individuals, with separate per-offspring meiosis records."""

    individuals: tuple[str, ...]
    parents: tuple[tuple[str, str], ...]
    observed_rows: np.ndarray
    alleles: np.ndarray
    origins: np.ndarray
    start_copy: np.ndarray
    crossovers_morgans: tuple[tuple[np.ndarray, np.ndarray], ...]
    intervals_morgans: np.ndarray


def _streams(experiment):
    """Private generator. Consume a stream before requesting the next one."""
    rng = np.random.Generator(np.random.Philox(key=0))
    initial = rng.bit_generator.state

    def reset(person, event):
        identity = json.dumps((*experiment, person, event), separators=(",", ":")).encode("ascii")
        key = blake2b(identity, digest_size=16).digest()
        # Restore the entire empty state, including the counter, buffered
        # words and any unused half of a word from the preceding draw.
        initial["state"]["key"] = np.frombuffer(key, dtype="<u8")
        rng.bit_generator.state = initial
        return rng

    return reset


def _child(i, parents, starts, offsets, events, grid, alleles, origins):
    """Merge both ordered event streams with the marker coordinates."""
    child = len(alleles) - len(parents) + i
    for slot in range(2):
        p = parents[i, slot]
        copy = int(starts[i, slot])
        cursor, end = offsets[2 * i + slot], offsets[2 * i + slot + 1]
        for j in range(len(grid)):
            # Include every hit at this marker. Two hits cancel and
            # the post-event copy continues through an entire plateau.
            while cursor < end and events[cursor] <= grid[j]:
                cursor += 1
                copy = 1 - copy
            alleles[child, j, slot] = alleles[p, j, copy]
            # Transmission copies an opaque founder label unchanged.
            # The same compiled signature serves every storage width.
            for byte in range(origins.shape[3]):
                origins[child, j, slot, byte] = origins[p, j, copy, byte]


def _serial(order, parents, starts, offsets, events, grid, alleles, origins):
    for i in order:
        _child(i, parents, starts, offsets, events, grid, alleles, origins)


def _chances(pair, error):
    out = np.empty(len(pair))
    for j in range(len(pair)):
        out[j] = error if pair[j, 0] == pair[j, 1] else 0.5
    return out


def _channels(pair, depth, draws, ad):
    # A draw counts discordant reads at either homozygote, ALT at a
    # heterozygote. Avoid subtracting a small error probability from one.
    for j in range(len(pair)):
        alt = depth[j] - draws[j] if pair[j, 0] == 1 and pair[j, 1] == 1 else draws[j]
        ad[j, 0], ad[j, 1] = depth[j] - alt, alt


@cache
def _kernels():
    from numba import njit
    from numba.extending import register_jitable

    register_jitable(_child)

    @njit(cache=True, nogil=True)
    def threaded(order, parents, starts, offsets, events, grid, alleles, origins):
        for j in range(len(order)):
            _child(order[j], parents, starts, offsets, events, grid, alleles, origins)

    return (njit(cache=True, nogil=True)(_serial), threaded,
            njit(cache=True, nogil=True)(_chances), njit(cache=True, nogil=True)(_channels))


def _markers(positions, intervals):
    bp = marker_positions(positions)
    check_entries(intervals)
    gaps = np.asarray(intervals)
    if gaps.shape != (len(bp) - 1,) or gaps.dtype.kind not in "iuf":
        raise ValueError("supply one numeric distance in Morgans per marker gap")
    gaps = real_array(gaps, "intervals").copy()
    if np.any(gaps < 0) or not np.isfinite(gaps).all():
        raise ValueError("distances must be finite and nonnegative")
    with np.errstate(over="ignore"):
        grid = np.concatenate(([0.0], gaps.cumsum()))
    if not np.isfinite(grid[-1]) or np.any((gaps > 0) & (grid[1:] == grid[:-1])):
        raise ValueError("map span or spacing is outside binary64 resolution")
    return bp, gaps, grid


def _name(value):
    if not isinstance(value, str) or not value:
        raise ValueError("use nonempty strings as identifiers")
    return value


def _rows(rows, table):
    if not isinstance(rows, (tuple, list)) or any(
        not isinstance(row, (tuple, list)) or len(row) != 3 for row in rows
    ):
        raise ValueError(f"{table} must be a list of triples")


def _pedigree(founders, offspring, observed):
    if not isinstance(founders, dict) or not founders:
        raise ValueError("supply a nonempty dictionary of founder pairs")
    _rows(offspring, "offspring")
    _rows(observed, "observed")
    if not observed:
        raise ValueError("observe at least one individual")
    index = {_name(person): i for i, person in enumerate(founders)}
    for child, first, second in offspring:
        if _name(child) in index:
            raise ValueError("individual IDs must be unique")
        if _name(first) not in index or _name(second) not in index or first == second:
            raise ValueError("each offspring needs two distinct earlier parents")
        index[child] = len(index)
    sampled = set()
    names = set()
    profiles = []
    for person, alias, depth in observed:
        if _name(person) not in index or person in sampled or _name(alias) in names:
            raise ValueError("sample known individuals once each with unique public IDs")
        profiles.append(molecules._profile(depth))
        sampled.add(person)
        names.add(alias)
    return index, profiles


def _project(parents, starts, offsets, events, grid, alleles, origins, threads, small):
    """A child reads only earlier rows. Parallelize independent siblings and cousins."""
    labels = origins.view(np.uint8).reshape(*origins.shape, origins.itemsize)
    args = parents, starts, offsets, events, grid, alleles, labels
    n = len(parents)
    if small or threads == 1 or n < 2:
        project = _serial if small else _kernels()[0]
        project(np.arange(n), *args)
        return

    depth = [0] * (len(alleles) - n)
    levels = []
    for child, (first, second) in enumerate(parents):
        level = max(depth[first], depth[second])
        depth.append(level + 1)
        if level == len(levels):
            levels.append([])
        levels[level].append(child)

    serial, threaded = _kernels()[:2]
    max_team = min(max(len(group) for group in levels), threads)
    if max_team == 1:
        for group in levels:
            serial(np.asarray(group, dtype=np.intp), *args)
        return

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max_team - 1) as pool:
        for group in levels:
            order = np.asarray(group, dtype=np.intp)
            m = len(order)
            team = min(m, threads)
            if team == 1:
                serial(order, *args)
                continue
            if not threaded.signatures:
                threaded(order[:m // team], *args)
                futures = [
                    pool.submit(threaded, order[j * m // team:(j + 1) * m // team], *args)
                    for j in range(1, team)
                ]
            else:
                futures = [
                    pool.submit(threaded, order[j * m // team:(j + 1) * m // team], *args)
                    for j in range(1, team)
                ]
                threaded(order[:m // team], *args)
            for future in futures:
                future.result()


def _inherit(founders, offspring, index, grid, experiment, threads, small):
    shape = (len(index), len(grid), 2)
    alleles = np.empty(shape, dtype=np.int8)
    # Labels 0 through 2F-1 and their signed differences fit the
    # smallest signed dtype whose minimum is at most -2F.
    origins = np.empty(shape, dtype=np.min_scalar_type(-2 * len(founders)))
    for row, pair in enumerate(founders.values()):
        check_entries(pair)
        panel = np.asarray(pair)
        if panel.shape != shape[1:] or panel.dtype.kind not in "iu" or np.any((panel < 0) | (panel > 1)):
            raise ValueError("supply two binary integer founder alleles per site")
        alleles[row] = panel
        origins[row] = (2 * row, 2 * row + 1)

    n = len(offspring)
    starts = np.empty((n, 2), dtype=np.int8)
    parents = np.empty((n, 2), dtype=np.intp)
    offsets = np.zeros(2 * n + 1, dtype=np.intp)
    events = []
    stream = _streams(experiment)
    for i, (child, first, second) in enumerate(offspring):
        parents[i] = index[first], index[second]
        pair = []
        for slot in range(2):
            starts[i, slot], arrivals = _meiosis(stream(child, slot), grid[-1])
            pair.append(arrivals)
            offset = 2 * i + slot
            offsets[offset + 1] = offsets[offset] + len(arrivals)
        events.append(tuple(pair))
    if n:
        packed = np.concatenate([x for pair in events for x in pair])
        _project(parents, starts, offsets, packed, grid, alleles, origins, threads, small)
    return alleles, origins, starts, tuple(events)


# Scalar depth uses three temporary vectors of at most 256 KiB each.
# Physical libraries share one current start partition per active lane.
_COUNT_SITES = (256 * 1024) // 8


def _counts(observed, profiles, rows, bp, alleles, error, experiment, threads, small):
    n, length = len(observed), alleles.shape[1]
    ad = np.empty((n, length, 2), dtype=np.int64)
    chances, channels = (_chances, _channels) if small else _kernels()[2:]
    sweep, release = molecules._sweep, molecules._channels
    if not small and any(isinstance(p, tuple) for p in profiles):
        sweep, release = molecules._kernels()
    team = 1 if small else min(n, threads)

    def group(lane):
        depths = _streams(experiment)
        reads = _streams(experiment)
        samples = range(n * lane // team, n * (lane + 1) // team)
        libraries = {}
        for i in samples:
            person = observed[i][0]
            mean = profiles[i]
            if isinstance(mean, tuple):
                ad[i].fill(0)
                for geometry, depth in mean:
                    if depth:
                        libraries.setdefault(geometry, []).append((i, depth))
                continue
            if not mean:
                ad[i].fill(0)
                continue
            # Each generator advances continuously through all its tiles.
            d_rng, a_rng = depths(person, "depth"), reads(person, "alleles")
            for first in range(0, length, _COUNT_SITES):
                part = slice(first, first + _COUNT_SITES)
                pair = alleles[rows[i], part]
                depth = d_rng.poisson(mean, size=len(pair))
                draws = a_rng.binomial(depth, chances(pair, error))
                channels(pair, depth, draws, ad[i, part])
                del depth, draws

        if not libraries:
            return
        # One start partition at a time, shared across samples in this lane.
        for geometry, members in libraries.items():
            fractions, indices = molecules._footprints(bp, *geometry)
            for i, depth in members:
                rng = depths(observed[i][0], ("molecules", *geometry))
                sweep(ad[i], molecules._starts(rng, depth, fractions), indices)
            del fractions, indices
        for i in samples:
            if isinstance(profiles[i], tuple):
                # Conditional on copy counts, different bases err independently.
                rng = reads(observed[i][0], "base errors")
                release(ad[i], alleles[rows[i]], rng.binomial(ad[i], error))

    if team == 1:
        group(0)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(team) as pool:
            list(pool.map(group, range(team)))
    return ad


def simulate_cross(
    *, seed, replicate, contig, positions_bp, intervals_morgans, founders, error_rate,
    offspring=None, observed=None, cohorts=None, threads=1,
) -> tuple[Observations, CrossTruth]:
    """Generate allele depths and separate truth for one contig of a cross.

    Supply private founder IDs mapped to binary [site, copy] alleles, then
    (child, first parent, second parent) rows in parent-before-child order.
    Each observed row is (private ID, sample ID, mean depth or list of libraries).
    Alternatively replace offspring and observed with a cohorts dictionary
    giving sizes, depths and optional backcross and observation fractions.
    Supply depth and read_bp per library, plus fragment_bp for paired ends. Positions are
    1-based bp and gaps in Morgans. See docs/haploom.md for axes and costs.
    threads bounds the active team, default one. Inputs are read only.
    Invalid designs raise ValueError.
    """
    if any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 for i in (seed, replicate)):
        raise ValueError("seed and replicate must be nonnegative integers")
    if not isinstance(error_rate, Real) or isinstance(error_rate, bool) or not 0 <= error_rate <= 1:
        raise ValueError("error_rate must be a probability")
    if (error_rate != 0 and not float(error_rate)) or (error_rate != 1 and float(error_rate) == 1):
        raise ValueError("error_rate rounds to an endpoint in binary64")
    experiment = int(seed), int(replicate), _name(contig)
    try:
        threads = integer_index(threads)
        if threads < 1:
            raise ValueError("threads must be positive")
        bp, gaps, grid = _markers(positions_bp, intervals_morgans)
        if cohorts is not None:
            plan = _cohort_plan(founders, cohorts, offspring, observed)
            # Family and observation selection are common to every chromosome.
            offspring, observed = plan.draw(founders, _streams(experiment[:2]))
        index, profiles = _pedigree(founders, offspring, observed)
        small = len(index) * len(grid) <= 24
        alleles, origins, starts, events = _inherit(founders, offspring, index, grid, experiment, threads, small)
        rows = np.array([index[person] for person, _, _ in observed], dtype=np.intp)
        ad = _counts(observed, profiles, rows, bp, alleles, float(error_rate), experiment, threads, small)
    except (TypeError, OverflowError) as exc:
        raise ValueError("expected numeric arrays and supported count and map ranges") from exc
    samples = tuple(alias for _, alias, _ in observed)
    parents = tuple((first, second) for _, first, second in offspring)
    return (Observations(contig, samples, bp, ad),
            CrossTruth(tuple(index), parents, rows, alleles, origins, starts, events, gaps))
