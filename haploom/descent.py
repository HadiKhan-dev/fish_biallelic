"""Propagate private source and founder mosaics on the physical chromosome."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache

import numpy as np

from .resources import LargerDraw
from .stocks import draw_crossovers, inherit


@dataclass
class Inheritance:
    """Row order is founders then all children. Two consecutive paths per person.

    Each sparse path owns its left boundary. Variants and mutations index
    the retained marker grid. Starts, physical events and copy switches
    have one row per gamete of a non-founder, in parent slot order.
    """

    sources: list
    founders: list
    flips: list
    starts: np.ndarray
    events: list
    switches: list


@dataclass
class Emitters:
    """Observed rows first, then any unsequenced donors used by the experiment.

    Biological alleles and optional primary presence and duplicated bases
    have shape (individual, site, copy). A duplicate base of -1 means absent.
    Collapsed copy numbers have shape (individual, collapsed region).
    """

    alleles: np.ndarray
    present: np.ndarray | None
    copies: np.ndarray | None
    collapsed: np.ndarray | None


def _flips(parent, start, switches, bp, spurious, rate, rng):
    """Keep only mutations on the transmitted track. Two hits cancel."""
    if not len(switches):
        previous = parent[start]
    else:
        retained = []
        for slot, indices in enumerate(parent):
            if len(indices):
                owner = start ^ (np.searchsorted(switches, bp[indices], side="right") & 1)
                retained.append(indices[owner == slot])
        previous = np.sort(np.concatenate(retained)) if retained else parent[0]

    # Independent Bernoulli hits on markers, irrespective of their bp spacing.
    # Drawing a count first avoids scanning a chromosome for very rare events.
    hits = rng.binomial(len(bp), rate)
    if not hits:
        return previous
    new = rng.choice(len(bp), hits, replace=False)
    new = new[~spurious[new]]
    return np.setxor1d(previous, new, assume_unique=True)


def descend(plan, panel, *, mutation_limit=None, progress=None):
    """Simulate the entire pedigree before constructing any observations."""
    axis, structure = panel.axis, panel.structure
    initial = np.array([float(axis.first)])
    empty = np.empty(0, np.int64)
    sources = list(panel.founders)
    founders = [(initial, np.array([i], np.int32)) for i in range(len(sources))]
    flips = [empty] * len(sources)
    starts = np.empty((len(plan.offspring), 2), np.int8)
    events, switches = [], []
    mutations = 0
    # Each next row can descend from earlier rows including hidden parents.
    # Sparse parent paths share the stationary segments on a nonrecombinant draw.
    for i, (child, _, _) in enumerate(plan.offspring):
        for slot, parent in enumerate(plan.parent_rows[i]):
            offset = 2 * parent
            pair = sources[offset:offset + 2]
            rng = plan.rng("meiosis", axis.contig, child, slot)
            if structure is None:
                start, cuts = draw_crossovers(axis, rng)
                turns = cuts
            else:
                start, cuts, turns = structure.transmission(pair, axis, rng)
            starts[i, slot] = start
            events.append(cuts)
            switches.append(turns)
            if len(turns):
                sources.append(inherit(pair, start, turns))
                founders.append(inherit(founders[offset:offset + 2], start, turns))
            else:
                sources.append(pair[start])
                founders.append(founders[offset + start])

            mutation = plan.mutation_rate
            if mutation or len(flips[offset]) or len(flips[offset + 1]):
                inherited = _flips(flips[offset:offset + 2], start, turns, panel.positions, panel.spurious,
                                   mutation, plan.rng("mutation", axis.contig, child, slot))
                mutations += len(inherited)
                if mutation_limit is not None and mutations > mutation_limit:
                    raise LargerDraw("inherited markers exceeded the reserved mutation workspace")
                flips.append(inherited)
            else:
                flips.append(empty)
        if progress is not None:
            progress()
    return Inheritance(sources, founders, flips, starts, events, switches)


def _project(output, column, bp, alleles, starts, labels, flips):
    """Copy each inherited segment then apply its transmitted mutations."""
    first = 0
    for segment in range(len(labels)):
        stop = np.searchsorted(bp, starts[segment + 1]) if segment + 1 < len(labels) else len(bp)
        for j in range(first, stop):
            output[j, column] = alleles[labels[segment], j]
        first = stop
    for i in flips:
        output[i, column] ^= 1


@cache
def _projector():
    from numba import njit

    return njit(cache=True, nogil=True)(_project)


def materialize_rows(panel, lineage, rows, *, lanes=1):
    """Gather whole diploid rows. A worker owns its output exclusively."""
    bp, structure = panel.positions, panel.structure
    alleles = np.empty((len(rows), len(bp), 2), np.int8)
    present = copies = collapsed = None
    if structure is not None and len(structure.variants):
        # Initialize common states once. Each path writes only affected sites.
        present = np.ones(alleles.shape, bool)
        copies = np.full_like(alleles, -1)
    if panel.collapsed is not None:
        collapsed = np.empty((len(rows), len(panel.collapsed.start)), np.int8)

    project = _projector()

    def fill(start, stop):
        for i in range(start, stop):
            person = rows[i]
            first = 2 * person
            pair = lineage.sources[first:first + 2]
            for slot, path in enumerate(pair):
                project(alleles[i], slot, bp, panel.alleles, *path, lineage.flips[first + slot])
                if present is not None:
                    structure.copies(path, bp, panel.alleles, panel.paralogs,
                                     out=(present[i, :, slot], copies[i, :, slot]))
            if collapsed is not None:
                collapsed[i] = panel.collapsed.copies(pair)

    # These are spare slots assigned to this producer by the node budget.
    # Each row has disjoint storage. No random draws occur in this phase.
    if lanes == 1:
        fill(0, len(rows))
    else:
        step = (len(rows) + lanes - 1) // lanes
        with ThreadPoolExecutor(lanes - 1) as team:
            remaining = [team.submit(fill, i, min(i + step, len(rows))) for i in range(step, len(rows), step)]
            fill(0, step)
            for job in remaining:
                job.result()
    return Emitters(alleles, present, copies, collapsed)
