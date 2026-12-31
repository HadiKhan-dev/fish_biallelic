"""Diploid source templates and mutation-free stock descent before a cross."""

import csv
import math
from collections import Counter
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

from ._arrays import marker_positions


@dataclass(frozen=True)
class Template:
    """Private materialized panel. Consecutive source rows form a diploid."""

    positions_bp: np.ndarray
    alleles: np.ndarray
    haplotypes: tuple[str, ...]
    individuals: tuple[str, ...]
    populations: tuple[str, ...]


def _labels(table, copies):
    if not table.exists():
        return (), (), ()
    fields = ("haplotype", "individual", "population")
    with table.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, delimiter="\t")
        header = rows.fieldnames or ()
        if any(header.count(key) != 1 for key in fields):
            raise ValueError(f"{table} needs haplotype, individual and population columns")
        names = [tuple(row[key] for key in fields) for row in rows]
    if len(names) != copies or any(not all(row) for row in names):
        raise ValueError(f"{table} needs one complete row per source copy")
    haplotypes, individuals, populations = zip(*names, strict=True)
    if individuals[::2] != individuals[1::2]:
        raise ValueError(f"{table} must pair consecutive copies of the same individual")
    return haplotypes, individuals, populations


def _coding(data, path):
    fields = {"alleles", "allele_probabilities"}.intersection(data.files)
    if "positions" not in data.files or len(fields) != 1:
        raise ValueError(f"{path} needs positions and exactly one of alleles or allele_probabilities")
    return fields.pop()


def _header(stream):
    version = np.lib.format.read_magic(stream)
    reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    return reader(stream)


def _blocks(field, dtype, cells, terms=1):
    """Read at most 65,536 cells at a time, keeping interleaved mass pairs together."""
    for start in range(0, cells, 65536):
        count = terms * min(65536, cells - start)
        yield np.frombuffer(field.read(count * dtype.itemsize), dtype, count)


def _fixed(values, path, unknown):
    missing = values == -1
    if not ((values == 0) | (values == 1) | missing).all():
        raise ValueError(f"{path} alleles must be 0, 1 or -1")
    if unknown != "draw" and missing.any():
        raise ValueError(f"{path} contains -1 alleles, which require unknown=draw")
    return missing


def _masses(ref, alt, path):
    # Adding two valid masses can overflow. Normalizing can round unequal masses to a tie.
    if (not np.isfinite(ref).all() or not np.isfinite(alt).all() or np.any(ref < 0)
            or np.any(alt < 0) or np.any((ref == 0) & (alt == 0))):
        raise ValueError(f"{path} needs finite nonnegative masses with positive total per cell")


def template_extent(directory, contig, unknown):
    """Stream positions and validate every cell before admitting the dense array."""
    if unknown not in ("error", "refuse", "draw"):
        raise ValueError("unknown must be error or draw")
    directory = Path(directory)
    path = directory / f"{contig}.npz"
    with np.load(path, allow_pickle=False) as data:
        coding = _coding(data, path)
        with data.zip.open("positions.npy") as field:
            extent, _, position_type = _header(field)
            if len(extent) != 1 or not extent[0] or position_type.kind not in "iu":
                raise ValueError("expected a nonempty integer position vector")
            first = last = 0
            for positions in _blocks(field, position_type, extent[0]):
                bp = marker_positions(positions)
                if bp[0] <= last:
                    raise ValueError("expected increasing template positions")
                first = first or int(bp[0])
                last = int(bp[-1])
        with data.zip.open(coding + ".npy") as field:
            shape, fortran, dtype = _header(field)
            terms = 1 if coding == "alleles" else 2
            expected = extent if terms == 1 else (*extent, 2)
            if not shape or not shape[0] or shape[0] % 2 or shape[1:] != expected or dtype.kind not in "biuf":
                raise ValueError(f"{path} needs paired numeric {coding} rows of shape {expected}")
            cells = shape[0] * extent[0]
            if coding == "alleles":
                for values in _blocks(field, dtype, cells):
                    _fixed(values, path, unknown)
            elif not fortran:
                for values in _blocks(field, dtype, cells, 2):
                    _masses(values[::2], values[1::2], path)
            else:
                # Fortran order stores all REF masses before all ALT masses.
                # Advance a second decoder one plane in bounded steps, then
                # compare aligned cells without retaining the first plane.
                with data.zip.open(coding + ".npy") as second:
                    _header(second)
                    for _ in _blocks(second, dtype, cells):
                        pass
                    refs = _blocks(field, dtype, cells)
                    alts = _blocks(second, dtype, cells)
                    for ref, alt in zip(refs, alts, strict=True):
                        _masses(ref, alt, path)
    # Dense source plus masks, tie draws and resolved int8 calls.
    row_bytes = shape[0] * (terms * dtype.itemsize + 4)
    return shape[0], extent[0], first, last, row_bytes, _labels(directory / "haplotypes.tsv", shape[0])


def load_template(directory, contig, rng, *, unknown="error") -> Template:
    """Read one NPZ with increasing 1-based positions[L] and H paired copies.

    Resolve fixed alleles[H,L] or allele_probabilities[H,L,2] to int8 0/1.
    Larger mass wins. Exact ties and explicitly permitted -1 calls draw a
    fair bit from this contig's generator. Optional haplotypes.tsv names
    align with the H rows, otherwise all name tuples are empty. Invalid
    panels raise ValueError. Time and memory scale with H times L.
    """
    if unknown not in ("error", "refuse", "draw"):
        raise ValueError("unknown must be error or draw")
    directory = Path(directory)
    path = directory / f"{contig}.npz"
    with np.load(path, allow_pickle=False) as data:
        coding = _coding(data, path)
        bp = marker_positions(data["positions"])
        values = data[coding]

    shape = (len(bp),) if coding == "alleles" else (len(bp), 2)
    if values.shape[1:] != shape or not len(values) or len(values) % 2 or values.dtype.kind not in "biuf":
        raise ValueError(f"{path} needs a positive even number of numeric {coding} rows of shape {shape}")
    names = _labels(directory / "haplotypes.tsv", len(values))
    if coding == "alleles":
        missing = _fixed(values, path, unknown)
        alleles = values.astype(np.int8, order="C", copy=False)
        if missing.any():
            np.copyto(alleles, rng.integers(2, size=alleles.shape, dtype=np.int8), where=missing)
    else:
        ref, alt = values[..., 0], values[..., 1]
        _masses(ref, alt, path)
        # Fixed draw shape keeps every other cell stable when a tie changes.
        alleles = rng.integers(2, size=ref.shape, dtype=np.int8)
        alleles[ref > alt] = 0
        alleles[alt > ref] = 1
    return Template(bp, alleles, *names)


def meiosis(rng, span):
    """Uniform starting homologue and unit-rate Poisson arrivals in (0, span] Morgans."""
    if not math.isfinite(span) or span < 0:
        raise ValueError("expected a finite nonnegative genetic span")
    start = int(rng.integers(2))
    arrivals = []
    position = 0.0
    # Exponential spacings depend on the preceding arrival. Extending a
    # chromosome to the right preserves every arrival in the original span.
    while position < span:
        following = position + rng.exponential()
        if following > span:
            break
        if following <= position:
            raise ValueError("crossover spacing below map coordinate resolution")
        arrivals.append(following)
        position = following
    return start, np.asarray(arrivals, dtype=np.float64)


def draw_crossovers(axis, rng):
    """Project genetic arrivals to continuous physical bp on this chromosome."""
    initial, events = meiosis(rng, axis.length)
    return initial, axis.bp(events) if events.size else events


def inherit(pair, initial_copy, switches):
    """Splice two right-continuous paths at sorted reference-bp switches.

    A path is (float64 starts, int32 labels), both indexed by segment.
    Returned paths may share their input arrays, so treat paths as read-only.
    """
    if not len(switches):
        return pair[initial_copy]
    (a, x), (b, y) = pair
    starts = np.unique(np.concatenate((a, b, switches)))
    # At a coincident boundary, both switches and parental label changes
    # apply before reading the inherited label. A double switch cancels.
    owner = (initial_copy + np.searchsorted(switches, starts, side="right")) % 2
    labels = np.where(owner, y[b.searchsorted(starts, "right") - 1], x[a.searchsorted(starts, "right") - 1])
    keep = np.empty(len(starts), dtype=bool)
    keep[0] = True
    keep[1:] = labels[1:] != labels[:-1]
    return starts[keep], labels[keep]


def gamete(pair, axis, rng):
    """Transmit source-copy labels without mutation on the full chromosome."""
    return inherit(pair, *draw_crossovers(axis, rng))


@dataclass(frozen=True)
class _Stock:
    name: str
    population: str
    first_source: int
    founders: int
    parents: np.ndarray
    taken: np.ndarray


@dataclass(frozen=True)
class StockPlan:
    """Reuse this pedigree, selection and ordering unchanged across contigs."""

    populations: tuple[str, ...]
    order: tuple[str, ...]
    stocks: tuple[_Stock, ...]

    @property
    def records(self):
        """JSON-ready truth. Parents index the preceding generation, taken the last."""
        return tuple(dict(
            name=s.name, population=s.population, first_source=s.first_source,
            sizes=[s.founders] + [s.parents.shape[1]] * len(s.parents),
            parents=s.parents.reshape(-1, 2).tolist(), taken=s.taken.tolist(),
        ) for s in self.stocks)


def _dimensions(name, spec):
    if not isinstance(name, str) or not name or not isinstance(spec, dict):
        raise ValueError("expected named stock definitions")
    if set(spec) - {"population", "founders", "size", "generations"}:
        raise ValueError(f"unknown setting in stock {name}")
    population = spec.get("population", "")
    if not isinstance(population, str):
        raise ValueError(f"stock {name} requires a population name")
    founders, size, generations = spec.get("founders"), spec.get("size"), spec.get("generations", 0)
    for field, value, minimum in (("founders", founders, 2), ("size", size, 2), ("generations", generations, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"stock {name} needs integer {field} >= {minimum}")
    return population, int(founders), int(size), int(generations)


def plan_stocks(specs, order, rng) -> StockPlan:
    """Draw stock pedigrees once, before any contig-specific transmission.

    Stock declaration order sets consecutive pairs of source-copy IDs.
    Their population labels share one generation-zero clock even for
    stocks of different ages. The cross requests one diploid per name
    in order. Unknown names or insufficient final capacity raise ValueError.
    Work and storage are linear in source copies and stock individuals.
    """
    order = tuple(order)
    requests = Counter(order)
    if set(requests) - specs.keys() or (specs and not order):
        raise ValueError("cross founders must name configured stocks")
    definitions = {name: _dimensions(name, spec) for name, spec in specs.items()}
    copies = 0
    for name, (_, founders, size, generations) in definitions.items():
        copies += 2 * founders
        if max(copies, size) - 1 > np.iinfo(np.int32).max:
            raise ValueError("stock source-copy and parent indices must fit int32")
        available = size if generations else founders
        if requests[name] > available:
            raise ValueError(f"stock {name} requested {requests[name]} individuals, available {available}")

    populations, stocks = [], []
    for name, (population, founders, size, generations) in definitions.items():
        parents = np.empty((generations, size, 2), dtype=np.int32)
        previous = founders
        for generation in parents:
            first, second = generation.T
            first[:] = rng.integers(previous, size=size, dtype=np.int32)
            # Skip the first parent's index. Every ordered distinct pair
            # has probability 1 / (previous * (previous - 1)).
            second[:] = rng.integers(previous - 1, size=size, dtype=np.int32)
            second += second >= first
            previous = size
        taken = rng.choice(previous, size=requests[name], replace=False).astype(np.int32)
        stocks.append(_Stock(name, population, len(populations), founders, parents, taken))
        populations.extend([population] * (2 * founders))
    return StockPlan(tuple(populations), order, tuple(stocks))


def stock_paths(plan, axis, rng, *, transmit=None, progress=None):
    """Flatten selected diploids into a tuple of sparse paths in cross order.

    Pass a fresh contig generator. An optional structural transmit callback
    has the same contract as gamete. Each generation consumes the previous
    generation's paths, retaining two generations at most plus selected
    output. With B parental boundaries and switches, a splice takes O(B)
    space and O(B log B) work, independent of marker count and bp extent.
    """
    if transmit is None:
        transmit = gamete
    selected = {}
    for stock in plan.stocks:
        start = np.array([axis.first], dtype=np.float64)
        sources = np.arange(stock.first_source, stock.first_source + 2 * stock.founders, dtype=np.int32)
        previous = [((start, sources[i:i + 1]), (start, sources[i + 1:i + 2]))
                    for i in range(0, len(sources), 2)]
        for generation in stock.parents:
            # One 128-bit key per child and parental slot. Longer chromosomes
            # or extra unlinked-segment coins cannot shift other gametes.
            keys = rng.integers(2**64, size=(len(generation), 2, 2), dtype=np.uint64)
            current = []
            for parents, pair_keys in zip(generation, keys, strict=True):
                current.append(tuple(
                    transmit(previous[parent], axis, np.random.Generator(np.random.Philox(key=key)))
                    for parent, key in zip(parents, pair_keys, strict=True)
                ))
                if progress is not None:
                    progress()
            previous = current
        selected[stock.name] = iter([previous[i] for i in stock.taken])
    return tuple(path for name in plan.order for path in next(selected[name]))
