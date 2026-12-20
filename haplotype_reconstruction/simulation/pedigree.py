"""Founders, pedigree structure and meiosis of a known-pedigree simulation.

Random streams are keyed so that a configuration and seed give the same data at any worker count:

* founder haplotypes of contig c: ``default_rng(SeedSequence([seed, 2_000_000]).spawn(C)[c])``
  resolves exact probability ties of the templates (``materialise_founders``);
* ``master = default_rng(seed)``; the pedigree structure draws from a Mersenne Twister
  ``random.Random(master.integers(0, 2**31))`` (parent pairs, backcross choices);
* per cohort, ``master.integers(0, 2**63, size=(C, cohort size))`` gives one seed per contig and
  child, drawn before any scheduling; each gamete of that child on that contig then draws from
  ``default_rng(child seed)``: which parental homologue starts, the crossovers, the mutations.

Crossovers: without a generating map (or on a contig the map lacks), gaps between crossovers are
exponential with the per-bp rate, rounded up to whole bp; with a map, a Poisson number of
crossovers uniform in genetic distance. Ancestry segments (start, end, founder haplotype) follow
every crossover; mutations flip marker alleles independently at the per-site probability per
meiosis (Binomial count, uniform distinct site subset).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..contracts.genetic_map import ChromosomeGeneticMap
from ..contracts.roles import record_field
from ..core.errors import InputError
from ..core.positions import coordinate_order, radix_order
from ..core.random import child_seeds, stream, structure_stream
from .design import PedigreeRow, SimulationDesign
from .haplotypes import Mosaic, transmit
from .structure import ContigStructure, structured_transmit, sv_stream

# ---------------------------------------------------------------------------------------------
# Founders
# ---------------------------------------------------------------------------------------------


def materialise_founders(allele_probabilities, rng: np.random.Generator) -> list[np.ndarray]:
    """Concrete founder haplotypes (int8 0/1) from template probabilities float[H, L, 2].

    Each site takes its most probable allele; exact ties (including unknown (0.5, 0.5) cells) are
    resolved using a fixed-length vector drawn unconditionally per haplotype from ``rng``, so
    crossing an exact tie at one site never shifts the RNG stream for other sites or haplotypes.
    """
    result = []
    for haplotype in allele_probabilities:
        values = np.asarray(haplotype)
        if values.ndim != 2 or values.shape[1] != 2:
            raise InputError("founder template haplotypes must have shape (sites, 2)")
        if np.any(~np.isfinite(values)) or np.any(values < 0.0) or np.any(np.sum(values, axis=1) <= 0.0):
            raise InputError("founder template probabilities must be finite, nonnegative, with positive mass")
        alleles = np.argmax(values, axis=1).astype(np.int8)
        tie_breakers = rng.integers(0, 2, size=len(values), dtype=np.int8)
        tied = values[:, 0] == values[:, 1]
        if np.any(tied):
            alleles[tied] = tie_breakers[tied]
        result.append(alleles)
    return result


def pair_founders(haplotypes) -> list[list[np.ndarray]]:
    """Diploid founders from consecutive haplotypes (0, 1), (2, 3), ..."""
    if len(haplotypes) % 2:
        raise InputError("founder templates must hold an even number of haplotypes")
    return [[haplotypes[2 * i], haplotypes[2 * i + 1]] for i in range(len(haplotypes) // 2)]


# ---------------------------------------------------------------------------------------------
# Meiosis
# ---------------------------------------------------------------------------------------------


def _map_crossovers(site_locs, chromosome_map, rng):
    """A Poisson process uniform in integrated genetic coordinates over the contig's sites."""
    start, end = float(site_locs[0]), float(site_locs[-1])
    distance = float(chromosome_map.interval_morgans(start, end))
    if distance == 0:
        return np.empty(0, dtype=np.float64)
    count = int(rng.poisson(distance))
    genetic_start = float(chromosome_map.cumulative_morgans(start))
    coordinates = genetic_start + rng.uniform(0.0, distance, size=count)
    # Monotonicity lets one inverse-map pass serve all crossover draws, including plateaus.
    return np.asarray(chromosome_map.inverse_morgans(coordinates[coordinate_order(coordinates)]))


def _is_exact_int(value: Any) -> bool:
    if isinstance(value, (int, np.integer)):
        return True
    return isinstance(value, (float, np.floating)) and math.isfinite(value) and float(value).is_integer()


def _homogeneous_crossovers(start_phys: Any, end_phys: Any, rate: float, rng: np.random.Generator) -> list[float]:
    """Exponential whole-bp crossover gaps in [start_phys, end_phys], matching the terminal overshoot draw."""
    crossovers: list[float] = []
    if rate <= 0:
        return crossovers
    with np.errstate(divide="ignore", over="ignore"):
        scale = 1.0 / float(rate)
    if not math.isfinite(scale) or scale <= 0.0:
        return crossovers
    if _is_exact_int(start_phys) and _is_exact_int(end_phys):
        # Track integer coordinates exactly so bp >= 2**53 cannot stall on float64 rounding (bp + 1 == bp).
        cur_int = int(start_phys)
        end_int = int(end_phys)
        while cur_int <= end_int:
            draw = rng.exponential(scale)
            if not math.isfinite(draw):
                break
            step = math.ceil(draw)
            cur_int += step if step > 0 else 1
            if cur_int > end_int:
                break
            crossovers.append(float(cur_int))
        return crossovers
    cur_loc = float(start_phys)
    end_loc = float(end_phys)
    if not math.isfinite(cur_loc) or not math.isfinite(end_loc):
        raise InputError("crossover bounds must be finite")
    while cur_loc <= end_loc:
        new_loc = cur_loc + float(np.ceil(rng.exponential(scale)))
        if new_loc <= cur_loc:
            new_loc = math.nextafter(cur_loc, math.inf)
        if new_loc > end_loc:
            break
        crossovers.append(new_loc)
        cur_loc = new_loc
    return crossovers


def gamete(hap_pair, ancestry_pair, site_locs, *, recombination_rate, mutation_rate, rng, chromosome_map=None,
           structure: ContigStructure | None = None, coins=()):
    """One label-level gamete, its ancestry alias and unchanged float crossovers.

    The crossover random draws and stopping conditions are those of the released array
    meiosis (including the no-map terminal overshoot), and marker mutations are drawn
    directly per site as ``Binomial(len(site_locs), mutation_rate)`` distinct indices.
    ``ancestry_pair`` is retained as a task-interface alias of the parental mosaics.
    With ``structure`` (simulation/structure.py) the same draws are filtered and ordered by the parent's chromosome
    structure; the result then has a fourth member, the reference-axis switch points, and ``coins`` gives each unlinked
    segment's starting homologue.
    """
    using_map = chromosome_map is not None and chromosome_map.has_map
    start_phys = site_locs[0]
    end_phys = site_locs[-1]
    using_hap = rng.choice([0, 1])
    if not using_map and recombination_rate > 0:
        crossovers = _homogeneous_crossovers(start_phys, end_phys, recombination_rate, rng)
    else:
        events = _map_crossovers(site_locs, chromosome_map, rng) if using_map else np.empty(0, dtype=np.float64)
        crossovers = [float(event) for event in events]
    mutated = np.empty(0, dtype=np.int64)
    if mutation_rate > 0.0 and len(site_locs) > 0:
        n_mut = int(rng.binomial(len(site_locs), min(1.0, float(mutation_rate))))
        if n_mut > 0:
            chosen = rng.choice(len(site_locs), size=n_mut, replace=False).astype(np.int64, copy=False)
            mutated = chosen[radix_order(chosen.view(np.uint64))]
    events = np.asarray(crossovers, dtype=np.float64)
    if structure is not None:
        result, kept, switches = structured_transmit(
            hap_pair, using_hap, events, mutated, site_locs, structure, coins
        )
        return result, result, kept, switches
    result = transmit(hap_pair, using_hap, events, mutated, site_locs)
    return result, result, events


def _simulate_children(task, shared=None, budget=None):
    """Pool task: the children ``first..stop-1`` of one contig and cohort (one seed per child)."""
    (
        contig_index,
        first,
        parent_pairs,
        seeds,
        parents,
        site_locs,
        recombination_rate,
        mutation_rate,
        chromosome_map,
    ) = task[:9]
    structure = task[9] if len(task) > 9 else None
    children = []
    for (mother, father), seed in zip(parent_pairs, seeds, strict=False):
        rng = stream("simulation.child", seed=int(seed))
        extra: list[dict] = [{}, {}]
        if structure is not None:
            # Unlinked segments choose their homologue from a stream of their own: no released draw moves.
            coins = sv_stream("simulation.sv.gamete", int(seed), "cross").integers(
                0, 2, size=(2, len(structure.unlinked))
            )
            extra = [dict(structure=structure, coins=coins[slot]) for slot in (0, 1)]
        maternal = gamete(
            parents[mother],
            parents[mother],
            site_locs,
            recombination_rate=recombination_rate,
            mutation_rate=mutation_rate,
            rng=rng,
            chromosome_map=chromosome_map,
            **extra[0],
        )
        paternal = gamete(
            parents[father],
            parents[father],
            site_locs,
            recombination_rate=recombination_rate,
            mutation_rate=mutation_rate,
            rng=rng,
            chromosome_map=chromosome_map,
            **extra[1],
        )
        child = ([maternal[0], paternal[0]], [maternal[2], paternal[2]])
        if structure is not None:
            child += ([maternal[3], paternal[3]],)
        children.append(child)
    return contig_index, first, children


# ---------------------------------------------------------------------------------------------
# Pedigree
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PedigreeTable:
    """Individuals in generation order: sample names, cohort (1 = children of the founders) and
    the two parents (founders are ``Founder_<i>``); parent1 gave the first haplotype."""

    samples: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")
    cohorts: tuple[int, ...] = record_field("obs", axes=(), units="1", dtype="tuple[int, ...]")
    parent1: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")
    parent2: tuple[str, ...] = record_field("obs", axes=(), units="1", dtype="tuple[str, ...]")

    def take(self, rows) -> PedigreeTable:
        rows = [int(row) for row in rows]
        return PedigreeTable(
            *(tuple(column[row] for row in rows) for column in (self.samples, self.cohorts, self.parent1, self.parent2))
        )

    def record(self) -> dict:
        return dict(
            samples=list(self.samples),
            cohorts=list(self.cohorts),
            parent1=list(self.parent1),
            parent2=list(self.parent2),
        )

    @classmethod
    def from_record(cls, record) -> PedigreeTable:
        return cls(
            tuple(record["samples"]),
            tuple(int(c) for c in record["cohorts"]),
            tuple(record["parent1"]),
            tuple(record["parent2"]),
        )


@dataclass(frozen=True)
class SimulatedContig:
    """Generated Mosaic pairs in pedigree order.

    Gametes retain (child row, parent slot, parent name, float crossover positions).
    No individual stores an allele array here, including unobserved parents.
    """

    haplotypes: list = record_field("obs", axes=(), units="1", dtype="list")
    gametes: list = record_field("obs", axes=(), units="1", dtype="list")
    # With structure: {(child row, parent slot): reference-axis switch points (bp)}.
    switches: dict = record_field("obs", axes=(), units="1", dtype="dict", default_factory=dict)


class _TaskRunner:
    """Execute independent child batches and collect results in input order."""

    def __init__(self, runner: Callable[[Callable[..., Any], Sequence[Any]], Iterable[Any]] | None = None) -> None:
        self.runner = runner

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap_unordered(self, function, tasks):
        if self.runner is not None:
            return self.runner(function, tasks)
        return (function(task, None, None) for task in tasks)


def _children_per_task(n_children: int, n_contigs: int, processes: int) -> int:
    """Children per pool task: split each contig's cohort over approximately processes / contigs tasks."""
    per_contig = max(1, processes // max(1, min(n_contigs, processes)))
    return max(1, (n_children + per_contig - 1) // per_contig)


def _child_tasks(parent_pairs, seeds, haplotypes_by_contig, per_task, common_by_contig):
    """Pool tasks (_simulate_children) of every contig's children in batches of ``per_task``.

    A task carries only the parents its own children use, with their pairs renumbered,
    to bound coordinator serialisation by the batch's actual inputs.
    The children, their seeds and every draw are unchanged."""
    tasks = []
    for c, haplotypes in enumerate(haplotypes_by_contig):
        sites, recombination_rate, mutation_rate, chromosome_map = common_by_contig[c][:4]
        structure = common_by_contig[c][4] if len(common_by_contig[c]) > 4 else None
        for first in range(0, len(parent_pairs), per_task):
            pairs = parent_pairs[first : first + per_task]
            used = sorted({parent for pair in pairs for parent in pair})
            local = {parent: slot for slot, parent in enumerate(used)}
            tasks.append(
                (
                    c,
                    first,
                    [tuple(local[parent] for parent in pair) for pair in pairs],
                    seeds[c, first : first + per_task],
                    [haplotypes[parent] for parent in used],
                    sites,
                    recombination_rate,
                    mutation_rate,
                    chromosome_map,
                )
                + (() if structure is None else (structure,))
            )
    return tasks


def _common(sites_by_contig, recombination_rate, mutation_rate, chromosome_maps, structures):
    """Per-contig task constants; recombination_rate may be scalar or per-contig."""
    per_contig = isinstance(recombination_rate, Sequence)
    return [
        (
            sites_by_contig[c],
            recombination_rate[c] if per_contig else recombination_rate,
            mutation_rate,
            chromosome_maps[c],
        )
        + (() if structures is None or structures[c] is None else (structures[c],))
        for c in range(len(sites_by_contig))
    ]


def _random_pedigree_plan(
    n_contigs: int,
    n_founders: int,
    cohort_sizes: Sequence[int],
    *,
    seed: int,
    design: SimulationDesign,
) -> tuple[PedigreeTable, tuple[str, ...], tuple[tuple[Any, ...], ...]]:
    """Build the shared random-cohort pedigree structure and child-seed blocks once across all contigs."""
    master = stream("simulation.master", seed=seed)
    structure = structure_stream(master)
    founder_ids = tuple(f"Founder_{i}" for i in range(n_founders))
    parent_ids = list(founder_ids)
    samples, cohorts, parent1, parent2 = [], [], [], []
    # Backcrosses pair a generated individual with one of its actual parents.
    parents_of: dict[str, tuple[str, str]] = {}
    steps: list[tuple[Any, ...]] = []
    for cohort_index, n_children in enumerate(cohort_sizes):
        cohort_name = f"F{cohort_index + 1}"
        backcrossing = design.backcross_fraction > 0 and cohort_index + 1 >= design.backcross_start_cohort
        pool_ids = list(parent_ids)
        if backcrossing:
            pool_seen = set(pool_ids)
            for individual in parent_ids:
                for parent in parents_of[individual]:
                    if parent not in pool_seen:
                        pool_seen.add(parent)
                        pool_ids.append(parent)
        pool_index = {name: index for index, name in enumerate(pool_ids)}
        row0 = len(samples)
        parent_pairs, child_ids = [], []
        pair: tuple[int, ...]
        for i in range(n_children):
            if backcrossing and structure.random() < design.backcross_fraction:
                first_id = structure.choice(parent_ids)
                second_id = structure.choice(parents_of[first_id])
                pair = (pool_index[first_id], pool_index[second_id])
            else:
                pair = tuple(structure.sample(range(len(parent_ids)), 2))
                first_id, second_id = pool_ids[pair[0]], pool_ids[pair[1]]
            child_id = f"{cohort_name}_{i}"
            parents_of[child_id] = (first_id, second_id)
            child_ids.append(child_id)
            parent_pairs.append(pair)
            samples.append(child_id)
            cohorts.append(cohort_index + 1)
            parent1.append(first_id)
            parent2.append(second_id)
        seeds = child_seeds(master, n_contigs, n_children)
        seeds.setflags(write=False)
        steps.append((tuple(pool_ids), tuple(parent_pairs), tuple(child_ids), row0, backcrossing, seeds))
        parent_ids = child_ids
    return PedigreeTable(tuple(samples), tuple(cohorts), tuple(parent1), tuple(parent2)), founder_ids, tuple(steps)


def _simulate_random_contig(
    active: int,
    founders: Sequence[Sequence[Mosaic]],
    positions: NDArray[np.int64],
    founder_ids: tuple[str, ...],
    steps: Sequence[tuple[Any, ...]],
    *,
    recombination_rate: float,
    mutation_rate: float,
    chromosome_map: ChromosomeGeneticMap | None,
    keep_registry: bool,
    structure: ContigStructure | None = None,
) -> SimulatedContig:
    """Simulate a single contig ``active`` from a precomputed random-cohort pedigree plan."""
    parents = list(founders)
    hap_registry = dict(zip(founder_ids, parents, strict=False)) if keep_registry else None
    contig = SimulatedContig([], [])
    extra = () if structure is None else (structure,)
    for pool_ids, parent_pairs, child_ids, row0, backcrossing, seeds in steps:
        assert hap_registry is not None or not backcrossing
        pool_haplotypes = [hap_registry[name] for name in pool_ids] if (backcrossing and hap_registry is not None) else parents
        _, _, children = _simulate_children(
            (active, 0, parent_pairs, seeds[active], pool_haplotypes, positions, recombination_rate, mutation_rate, chromosome_map)
            + extra
        )
        for i, child in enumerate(children):
            haplotypes, events = child[:2]
            contig.haplotypes.append(haplotypes)
            for slot in (0, 1):
                contig.gametes.append((row0 + i, slot, pool_ids[parent_pairs[i][slot]], events[slot]))
                if len(child) > 2:
                    contig.switches[(row0 + i, slot)] = child[2][slot]
        child_haps = [child[0] for child in children]
        if hap_registry is not None:
            hap_registry.update(zip(child_ids, child_haps, strict=False))
        parents = child_haps
    return contig


def simulate_pedigree(
    founders_by_contig: Sequence[Sequence[Sequence[Mosaic]]],
    sites_by_contig: Sequence[NDArray[np.int64]],
    cohort_sizes: Sequence[int],
    *,
    seed: int,
    recombination_rate: float | Sequence[float],
    mutation_rate: float,
    chromosome_maps: Sequence[ChromosomeGeneticMap | None],
    design: SimulationDesign,
    budget: int = 1,
    runner: Callable[[Callable[..., Any], Sequence[Any]], Iterable[Any]] | None = None,
    structures: Sequence[ContigStructure | None] | None = None,
) -> tuple[PedigreeTable, list[SimulatedContig]]:
    """Simulate the cohorts on every contig with one shared pedigree structure.

    founders_by_contig[c]: list of founders [Mosaic, Mosaic]; sites_by_contig[c]: int64[L_c];
    chromosome_maps[c]: the contig's generating ChromosomeGeneticMap (None: the homogeneous rate).
    Returns (PedigreeTable of every generated individual, [SimulatedContig per contig]).
    """
    n_contigs = len(founders_by_contig)
    table, founder_ids, steps = _random_pedigree_plan(
        n_contigs, len(founders_by_contig[0]), cohort_sizes, seed=seed, design=design
    )
    # Founder mosaics already carry the source and cross-founder labels.
    parents_by_contig = [list(founders) for founders in founders_by_contig]
    contigs = [SimulatedContig([], []) for _ in range(n_contigs)]
    hap_registry = [dict(zip(founder_ids, parents, strict=False)) for parents in parents_by_contig]
    common = _common(sites_by_contig, recombination_rate, mutation_rate, chromosome_maps, structures)
    processes = int(budget)
    with _TaskRunner(runner) as pool:
        for pool_ids, parent_pairs, child_ids, row0, backcrossing, seeds in steps:
            n_children = len(parent_pairs)
            pool_haplotypes = (
                [[registry[name] for name in pool_ids] for registry in hap_registry]
                if backcrossing
                else parents_by_contig
            )
            per_task = _children_per_task(n_children, n_contigs, processes)
            tasks = _child_tasks(parent_pairs, seeds, pool_haplotypes, per_task, common)
            offspring: list[list[Any]] = [[None] * n_children for _ in range(n_contigs)]
            for contig_index, first, children in pool.imap_unordered(_simulate_children, tasks):
                offspring[contig_index][first : first + len(children)] = children
            for c in range(n_contigs):
                for i, child in enumerate(offspring[c]):
                    haplotypes, events = child[:2]
                    contigs[c].haplotypes.append(haplotypes)
                    for slot in (0, 1):
                        parent = pool_ids[parent_pairs[i][slot]]
                        contigs[c].gametes.append((row0 + i, slot, parent, events[slot]))
                        if len(child) > 2:
                            contigs[c].switches[(row0 + i, slot)] = child[2][slot]
            if design.backcross_fraction:
                for c in range(n_contigs):
                    hap_registry[c].update(zip(child_ids, (child[0] for child in offspring[c]), strict=False))
            parents_by_contig = [[child[0] for child in offspring[c]] for c in range(n_contigs)]
    return table, contigs


def _explicit_pedigree_plan(
    n_contigs: int,
    n_founders: int,
    rows: tuple[PedigreeRow, ...],
    *,
    seed: int,
) -> tuple[PedigreeTable, tuple[int, ...], tuple[tuple[Any, ...], ...]]:
    """Build the depth-ordered explicit pedigree plan and child-seed blocks once across all contigs."""
    founder_rows = [index for index, row in enumerate(rows) if not row.parent1]
    if len(founder_rows) != n_founders:
        raise InputError(
            f"the pedigree table has {len(founder_rows)} founders and the templates {n_founders}"
        )
    master = stream("simulation.master", seed=seed)
    depth: dict[str, int] = {}
    max_depth = 0
    for row in rows:
        d = 0 if not row.parent1 else 1 + max(depth[row.parent1], depth[row.parent2])
        depth[row.sample] = d
        if d > max_depth:
            max_depth = d
    levels: list[list[int]] = [[] for _ in range(max_depth + 1)]
    index_of: dict[str, int] = {}
    for index, row in enumerate(rows):
        index_of[row.sample] = index
        levels[depth[row.sample]].append(index)
    steps: list[tuple[Any, ...]] = []
    for level in range(1, max_depth + 1):
        members = levels[level]
        ancestors = sorted(
            {index_of[parent] for index in members for parent in (rows[index].parent1, rows[index].parent2)}
        )
        slot_of = {index: slot for slot, index in enumerate(ancestors)}
        parent_pairs = [
            (slot_of[index_of[rows[index].parent1]], slot_of[index_of[rows[index].parent2]]) for index in members
        ]
        seeds = child_seeds(master, n_contigs, len(members))
        seeds.setflags(write=False)
        steps.append((tuple(members), tuple(ancestors), tuple(parent_pairs), seeds))
    table = PedigreeTable(
        tuple(row.sample for row in rows),
        tuple(depth[row.sample] for row in rows),
        tuple(row.parent1 for row in rows),
        tuple(row.parent2 for row in rows),
    )
    return table, tuple(founder_rows), tuple(steps)


def _simulate_explicit_contig(
    active: int,
    founders: Sequence[Sequence[Mosaic]],
    positions: NDArray[np.int64],
    rows: tuple[PedigreeRow, ...],
    founder_rows: tuple[int, ...],
    steps: Sequence[tuple[Any, ...]],
    *,
    recombination_rate: float,
    mutation_rate: float,
    chromosome_map: ChromosomeGeneticMap | None,
    structure: ContigStructure | None = None,
) -> SimulatedContig:
    """Simulate a single contig ``active`` from a precomputed explicit pedigree plan."""
    contig = SimulatedContig([None] * len(rows), [])
    for founder, index in enumerate(founder_rows):
        contig.haplotypes[index] = list(founders[founder])
    extra = () if structure is None else (structure,)
    for members, ancestors, parent_pairs, seeds in steps:
        anc_haps = [contig.haplotypes[index] for index in ancestors]
        _, _, children = _simulate_children(
            (active, 0, parent_pairs, seeds[active], anc_haps, positions, recombination_rate, mutation_rate, chromosome_map)
            + extra
        )
        for position, child in enumerate(children):
            haplotypes, events = child[:2]
            index = members[position]
            contig.haplotypes[index] = haplotypes
            for slot, parent in ((0, rows[index].parent1), (1, rows[index].parent2)):
                contig.gametes.append((index, slot, parent, events[slot]))
                if len(child) > 2:
                    contig.switches[(index, slot)] = child[2][slot]
    contig.gametes.sort(key=lambda gamete: (gamete[0], gamete[1]))
    return contig


def simulate_explicit_pedigree(
    founders_by_contig: Sequence[Sequence[Sequence[Mosaic]]],
    sites_by_contig: Sequence[NDArray[np.int64]],
    rows: tuple[PedigreeRow, ...],
    *,
    seed: int,
    recombination_rate: float | Sequence[float],
    mutation_rate: float,
    chromosome_maps: Sequence[ChromosomeGeneticMap | None],
    budget: int = 1,
    runner: Callable[[Callable[..., Any], Sequence[Any]], Iterable[Any]] | None = None,
    structures: Sequence[ContigStructure | None] | None = None,
) -> tuple[PedigreeTable, list[SimulatedContig]]:
    """Simulate an explicit pedigree table (design.read_pedigree_table rows) on every contig.

    Founder rows take the template founders in table order (their numbers must agree). Children are simulated by
    depth (a founder has depth 0, a child one more than its deeper parent); each depth draws from the master stream
    as one cohort of the random design does: one seed per contig and child, drawn before any scheduling, and each
    gamete of that child on that contig from ``default_rng(child seed)``. Returns (PedigreeTable of every individual
    in table order, founders included with cohort 0 and empty parents, cohort = depth otherwise; [SimulatedContig]
    per contig in the same order; a founder's haplotypes are its template founder, and it has no gametes).
    """
    n_contigs = len(founders_by_contig)
    table, founder_rows, steps = _explicit_pedigree_plan(n_contigs, len(founders_by_contig[0]), rows, seed=seed)
    n = len(rows)
    contigs = [SimulatedContig([None] * n, []) for _ in range(n_contigs)]
    for founder, index in enumerate(founder_rows):
        for c in range(n_contigs):
            contigs[c].haplotypes[index] = list(founders_by_contig[c][founder])
    common = _common(sites_by_contig, recombination_rate, mutation_rate, chromosome_maps, structures)
    processes = int(budget)
    with _TaskRunner(runner) as pool:
        for members, ancestors, parent_pairs, seeds in steps:
            per_task = _children_per_task(len(members), n_contigs, processes)
            tasks = _child_tasks(
                parent_pairs,
                seeds,
                [[contigs[c].haplotypes[index] for index in ancestors] for c in range(n_contigs)],
                per_task,
                common,
            )
            offspring: list[list[Any]] = [[None] * len(members) for _ in range(n_contigs)]
            for contig_index, first, children in pool.imap_unordered(_simulate_children, tasks):
                offspring[contig_index][first : first + len(children)] = children
            for c in range(n_contigs):
                for position, child in enumerate(offspring[c]):
                    haplotypes, events = child[:2]
                    index = members[position]
                    contigs[c].haplotypes[index] = haplotypes
                    for slot, parent in ((0, rows[index].parent1), (1, rows[index].parent2)):
                        contigs[c].gametes.append((index, slot, parent, events[slot]))
                        if len(child) > 2:
                            contigs[c].switches[(index, slot)] = child[2][slot]
    for contig in contigs:
        contig.gametes.sort(key=lambda gamete: (gamete[0], gamete[1]))
    return table, contigs
