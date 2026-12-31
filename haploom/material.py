"""Draw one chromosome's source alleles and the founders that carry them."""

from dataclasses import dataclass

import numpy as np

from .coordinates import Chromosome
from .genealogy import Genealogy
from .resources import LargerDraw
from .sites import draw_sites
from .stocks import load_template, stock_paths
from .structure import make_structure


@dataclass
class Material:
    """Private source copies in reference coding, prior to the experimental cross.

    Rows of alleles are stable source IDs, including any copy selected only
    at a duplication anchor. Each founder path uses these IDs at continuous
    right-owned bp boundaries. The last allele axis is the kept marker grid.
    """

    axis: Chromosome
    positions: np.ndarray
    alleles: np.ndarray
    reference_derived: np.ndarray
    founders: tuple
    dropped: np.ndarray
    spurious: np.ndarray
    structure: object
    paralogs: tuple | None
    collapsed: object
    psv: np.ndarray | None


def _ancestral_intervals(axis, paths, sources, against_reference, capacity=None):
    # The carried set can change inside a genetic plateau, even at the
    # last physical base. Preserve bp as the tie breaker on BOTH passes.
    boundaries = np.unique(np.concatenate([starts for starts, _ in paths]))
    boundaries = boundaries[boundaries <= axis.last]
    if capacity is not None and len(boundaries) > capacity:
        raise LargerDraw("more workspace needed for stock segments")
    present = np.zeros((len(boundaries), sources + 1), bool)
    rows = np.arange(len(boundaries))
    for starts, labels in paths:
        present[rows, labels[np.searchsorted(starts, boundaries, side="right") - 1]] = True
    present[:, -1] = against_reference
    return axis.morgans(boundaries), boundaries, present


def _generated(axis, plan, contig, options, rng, capacity, progress):
    source = plan.source
    populations = plan.populations
    trees = Genealogy(source["populations"], populations, source.get("reference_population"), axis.length)
    count = len(populations)

    def carriers(anchors, exclude_reference):
        # Replay exactly the site genealogy, with all leaves eligible. A
        # non-reference duplication or deletion cannot be on the reference stem.
        anchors = np.asarray(anchors)
        derived = trees.mutations(
            rng("trees"), np.array([0.]), np.array([float(axis.first)]), np.ones((1, count + 1), bool),
            axis.morgans(anchors), anchors, rng("anchor", exclude_reference).random(len(anchors)),
            exclude_reference=exclude_reference,
        )
        return (derived[:-1] ^ derived[-1]).astype(bool)

    structure = make_structure(axis, count, options, rng("layout"), carriers=carriers)
    paths = stock_paths(plan.stocks, axis, rng("descent"), progress=progress,
                        transmit=None if structure is None else structure.gamete)
    sites = plan.sites
    against = sites.get("variant_against", "cohort") == "reference"
    segments = _ancestral_intervals(axis, paths, count, against, capacity)
    intervals = trees.separating(rng("trees"), *segments, capacity=capacity)
    bp, spurious, dropped = draw_sites(axis, intervals, sites, rng("profile"), rng("sites"))
    del intervals
    # Draw mutations only at selected biological sites. False sites and
    # later collapsed-copy markers have no alternate allele on a primary copy.
    valid = bp[~spurious]
    derived = trees.mutations(rng("trees"), *segments, axis.morgans(valid), valid,
                              rng("branch").random(len(valid)))
    reference = np.zeros(len(bp), bool)
    reference[~spurious] = derived[-1]
    alleles = derived[:-1]
    np.bitwise_xor(alleles, derived[-1], out=alleles)
    if len(valid) != len(bp):
        padded = np.zeros((count, len(bp)), np.int8)
        padded[:, ~spurious] = alleles
        alleles = padded
    return Material(axis, bp, alleles, reference, paths, dropped, spurious, structure, None, None, None)


def _from_template(plan, contig, options, rng, progress):
    source = plan.source
    template = load_template(source["file"], contig, rng("template"), unknown=source.get("unknown", "error"))
    bp = template.positions_bp
    axis = Chromosome(plan.genetic_map, contig, int(bp[0]), int(bp[-1]))
    count = len(template.alleles)
    if count != len(plan.populations) or (template.populations and template.populations != plan.populations):
        raise ValueError("template source layout changed after preflight")
    structure = make_structure(axis, count, options, rng("layout"))
    if plan.stocks is None:
        start = np.array([float(axis.first)])
        paths = tuple((start, np.array([i], np.int32)) for i in range(count))
    else:
        paths = stock_paths(plan.stocks, axis, rng("descent"), progress=progress,
                            transmit=None if structure is None else structure.gamete)
    return Material(axis, bp, template.alleles, np.zeros(len(bp), bool), paths, np.empty(0, np.int64),
                    np.zeros(len(bp), bool), structure, None, None, None)


def materialize(plan, contig, *, capacity=None, progress=None):
    """Use independent streams for the map, tree, site and structural processes."""
    def rng(event, *args):
        return plan.rng("material", contig, event, *args)

    options = plan.structures[contig]
    if plan.source["kind"] == "file":
        result = _from_template(plan, contig, options, rng, progress)
    else:
        axis = Chromosome(plan.genetic_map, contig, 1, plan.lengths[contig])
        result = _generated(axis, plan, contig, options, rng, capacity, progress)
    structure = result.structure
    if structure is not None:
        result.paralogs = structure.paralog_sites(result.positions, rng("paralogs"))
        result.collapsed = structure.collapsed(result.axis, rng("collapsed"))
        if result.collapsed is not None:
            result.psv = result.collapsed.psv_sites(result.positions, rng("psv"))
            result.spurious |= result.psv
            result.alleles[:, result.psv] = 0
            result.reference_derived[result.psv] = False
    return result
