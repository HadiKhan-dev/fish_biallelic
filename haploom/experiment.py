"""Plan a shared synthetic family once, then generate chromosomes independently."""

import hashlib
import json
import secrets
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

from .cohorts import _Cohorts, _fraction
from .coordinates import Chromosome
from .descent import Inheritance, descend, materialize_rows
from .genealogy import Genealogy
from .genetic_map import load_map
from .libraries import preset
from .material import Material, materialize
from .molecules import _depth
from .pedigree import read_pedigree
from .readout import ReadDesign, ReadTruth, Sequencing
from .resources import LargerDraw
from .simulation import Observations, _streams
from .sites import listed_positions, site_design
from .stocks import _dimensions, plan_stocks, template_extent
from .structure import explicit_layout, split_structure


def _integer(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _fields(values, allowed, section):
    if not isinstance(values, dict) or values.keys() - set(allowed.split()):
        raise ValueError(f"invalid {section} settings, expected fields from {allowed}")


def _sources(source, sites, genome, contigs, specs, mapping, structures, selected):
    """Check deterministic site, source and structural inputs before family draws."""
    starts = dict.fromkeys(contigs, 1)
    template_bytes = {}
    spans = {}
    layout = ()
    lengths = {}
    markers = {}
    labels = (), ()
    kind = source.get("kind")
    if kind == "coalescent":
        _fields(source, "kind populations reference_population", "source")
        if not specs or "populations" not in source:
            raise ValueError("a coalescent source needs populations and stocks")
        _fields(sites, "count per_mb positions profile sigmas masked_fraction masked_mean_bp "
                "variant_against spurious_fraction", "sites")
        length = genome.get("length_bp")
        if isinstance(length, dict) and length.keys() != set(contigs):
            raise ValueError("length_bp must name exactly the requested contigs")
        for name in contigs:
            bp = _integer(length[name] if isinstance(length, dict) else length, "length_bp", minimum=1)
            lengths[name] = bp

    elif kind == "file":
        _fields(source, "kind file unknown", "source")
        if not source.get("file") or sites or genome:
            raise ValueError("a file source fixes positions and extent, supply source.file without genome or sites")
        specified = tuple(s["population"] for s in specs.values() for _ in range(2 * s["founders"]))
        for name in contigs:
            copies, markers[name], starts[name], lengths[name], template_bytes[name], names = template_extent(
                source["file"], name, source.get("unknown", "error"))
            ids = names[:2]
            populations = names[2] or specified or ("",) * copies
            if len(populations) != copies or (specified and populations != specified):
                raise ValueError("template rows must match generation-zero stock populations")
            if layout and (layout != populations or ids != labels):
                raise ValueError("all source templates must have the same copy order and populations")
            labels, layout = ids, populations
    else:
        raise ValueError("source.kind must be file or coalescent")
    # Stock origins are disjoint. In the first generation, the two
    # homologues come from distinct generation-zero parents. A later
    # generation in just one stock can instead have fixed at the marker.
    distinct = len(selected) > 1 or any(specs[k]["generations"] <= 1 for k in selected)
    copies = len(layout) or 2 * sum(s["founders"] for s in specs.values())
    for name in contigs:
        if lengths[name] > 2**53:
            raise ValueError("continuous chromosome paths need bp within the exact integer range of binary64")
        axis = Chromosome(mapping, name, starts[name], lengths[name])
        spans[name] = axis.length
        explicit_layout(structures[name], axis, copies)
        if kind == "coalescent":
            count, density, positions, _, _, _, _, fraction = site_design(axis, sites, distinct=distinct)
            if count is None:
                expected = len(positions) if positions is not None else density * lengths[name] / 1e6
                count = min(lengths[name], int(np.ceil(expected / (1 - fraction))))
            markers[name] = count
    extents = {name: lengths[name] - starts[name] + 1 for name in contigs}
    return layout, lengths, markers, labels, template_bytes, spans, extents


def _founder_order(table, specs, requests, copies):
    if table is not None:
        if requests:
            raise ValueError("the pedigree already supplies the founders")
        if not specs:
            if any(table.stocks) or 2 * len(table.founders) != copies:
                raise ValueError("pedigree founder rows and supplied templates disagree")
            return table.founders, ()
        default = next(iter(specs)) if len(specs) == 1 else ""
        return table.founders, tuple(name or default for name in table.stocks)
    if specs:
        if not requests or requests.keys() - specs.keys():
            raise ValueError("select founder counts from configured stocks")
        order = []
        for name, spec in specs.items():
            if name not in requests:
                continue
            requested = _integer(requests[name], "founders", minimum=1)
            if requested > spec["size" if spec.get("generations") else "founders"]:
                raise ValueError(f"insufficient final individuals in stock {name}")
            order.extend([name] * requested)
        count = len(order)
    else:
        if requests:
            raise ValueError("stock counts require configured stocks")
        order = []
        count = copies // 2
    if count < 2:
        raise ValueError("a random cross needs two or more founders")
    return tuple(f"Founder_{i}" for i in range(count)), tuple(order)


def _cohorts(options, depth):
    sizes = options.get("cohorts", (20, 100, 200))
    visible = options.get("observe_cohorts", ())
    selected = {_integer(i, "observe_cohorts", minimum=1) for i in visible}
    if len(selected) != len(visible) or any(i > len(sizes) for i in selected):
        raise ValueError("observe_cohorts must select unique generated cohorts")
    depths = [depth if not selected or i in selected else None for i in range(1, len(sizes) + 1)]
    return _Cohorts(sizes=sizes, depths=depths, observed_fraction=options.get("observed_fraction", 1),
                    backcross_start_cohort=options.get("backcross_start_cohort", 3),
                    backcross_fraction=options.get("backcross_fraction", 0))


class Experiment:
    """A private family shared by all contigs of one simulation replicate.

    Supply a simulation settings dictionary. Supply the ordered contigs
    separately for file templates or in genome.contigs for generated sites.
    Inputs are read only. The plan contains no observed genotypes. Only
    Observations from draw() should be passed to an analysis.
    """

    def __init__(self, options, *, contigs=None, replicate=0, realized_seed=None):
        _fields(options, "seed founders cohorts depth generating_rate_cm_per_mb generating_map "
                "backcross_fraction backcross_start_cohort observe_cohorts observed_fraction "
                "pedigree source genome sites stocks reads artefacts structure mutation_rate "
                "sample_libraries cohort_libraries", "simulation")
        self.replicate = _integer(replicate, "replicate")
        self.depth = _depth(options.get("depth", 5.0))
        # Per marker, per gamete. The default is the 4.58 generating probability.
        self.mutation_rate = _fraction(options.get("mutation_rate", 1e-10))
        genome = options.get("genome", {})
        _fields(genome, "contigs length_bp", "genome")
        names = genome.get("contigs", ()) if contigs is None else contigs
        if (not isinstance(names, (list, tuple)) or not names or
                any(not isinstance(x, str) or not x or Path(x).name != x for x in names)
                or len(set(names)) != len(names)):
            raise ValueError("supply unique nonempty contig names in order")
        self.contigs = tuple(names)
        if tuple(genome.get("contigs", names)) != self.contigs:
            raise ValueError("genome and experiment contigs must be in the same order")
        self.genetic_map = load_map(options.get("generating_map"),
                                    fallback_cm_per_mb=options.get("generating_rate_cm_per_mb", 5.0))
        self.genetic_map.require_overlap(names)
        self.source = options.get("source", {})
        self.sites = dict(options.get("sites", {}))
        if isinstance(self.sites.get("positions"), (str, Path)):
            self.sites["positions"] = listed_positions(self.sites["positions"])
        specs = {}
        for key, spec in options.get("stocks", {}).items():
            population, founders, size, generations = _dimensions(key, spec)
            specs[key] = dict(population=population, founders=founders, size=size, generations=generations)
        if 2 * sum(s["founders"] for s in specs.values()) > np.iinfo(np.int32).max:
            raise ValueError("generation-zero source IDs must fit in int32")
        self.options = options
        raw = dict(options.get("reads", {}))
        defaults = preset(raw.pop("preset", ""))
        self.qc = defaults["qc"]
        self.structures = split_structure(defaults["structure"] | options.get("structure", {}), names)
        table = read_pedigree(options["pedigree"]) if options.get("pedigree") else None
        requests = options.get("founders", {})
        # A stock selection is known before opening a panel. Without
        # stocks the template itself determines the number of founders.
        selection = _founder_order(table, specs, requests, 0) if specs else None
        selected = set(selection[1]) if selection else set()
        if selected - specs.keys():
            raise ValueError("cross founders must name configured stocks")
        layout, self.lengths, self.markers, self.labels, self.template_bytes, self.spans, self.extents = _sources(
            self.source, self.sites, genome, names, specs, self.genetic_map, self.structures, selected)
        self.founders, order = selection or _founder_order(table, specs, requests, len(layout))
        if table is not None:
            if (options.get("backcross_fraction", 0) or options.get("observe_cohorts")
                    or options.get("observed_fraction", 1) != 1):
                raise ValueError("the pedigree selects parents and observed rows")
        else:
            design = _cohorts(options, self.depth)

        self.requested_seed = options.get("seed", 400)
        if self.requested_seed in ("random", None):
            self.seed = secrets.randbits(128) if realized_seed is None else _integer(realized_seed, "seed")
        else:
            self.seed = _integer(self.requested_seed, "seed")
            if realized_seed is not None and self.seed != realized_seed:
                raise ValueError("realized and requested seeds differ")
        self.populations = layout or tuple(s["population"] for s in specs.values()
                                           for _ in range(2 * s["founders"]))
        if self.source["kind"] == "coalescent":
            Genealogy(self.source["populations"], self.populations, self.source.get("reference_population"), 0.)
        self.stocks = plan_stocks(specs, order, self.rng("stocks")) if specs else None

        panel = dict.fromkeys(self.founders)
        if table is None:
            children, observed = design.draw(panel, _streams((self.seed, self.replicate)))
        else:
            children = table.offspring
            observed = table.design(panel, self.depth)["observed"]
        self.offspring = tuple(children)
        self.individuals = (*self.founders, *(row[0] for row in children))
        self.index = {key: i for i, key in enumerate(self.individuals)}
        self.parent_rows = np.array([(self.index[a], self.index[b]) for _, a, b in children],
                                    dtype=np.intp).reshape(-1, 2)
        self.cohort = np.zeros(len(self.individuals), dtype=np.int32)
        for i, (a, b) in enumerate(self.parent_rows, len(self.founders)):
            self.cohort[i] = 1 + max(self.cohort[a], self.cohort[b])
        self.observed = tuple(row[0] for row in observed)
        self.observed_rows = np.array([self.index[x] for x in self.observed], dtype=np.intp)
        self.samples = tuple(row[1] for row in observed)
        self.generations = int(self.cohort.max(initial=0))
        self.stock_age = max((s["generations"] for s in specs.values()), default=0)
        self.stock_size = sum(s["size"] for s in specs.values() if s["generations"])
        self.reads = ReadDesign(self, defaults["reads"] | raw, defaults["artefacts"] | options.get("artefacts", {}))

    def rng(self, *key):
        """A fresh stream. Leave the contig out of genome-wide stream keys."""
        identity = json.dumps((self.seed, self.replicate, "experiment", key, "draw"), separators=(",", ":"))
        raw = hashlib.blake2b(identity.encode("ascii"), digest_size=16).digest()
        return np.random.Generator(np.random.Philox(key=int.from_bytes(raw, "little")))

    def inheritance(self, contig):
        """Return physical material and private descent, including hidden individuals."""
        panel = materialize(self, contig)
        return panel, descend(self, panel)

    def _prepare(self, contig, reservation, *, lanes=1, progress=None):
        from .drawing import _genealogy_limit, _mutation_limit, _reservation, _space

        spare = max(0, reservation - _reservation(self, contig)[0])
        capacity = _genealogy_limit(self, contig) + spare // (192 + len(self.populations))
        panel = materialize(self, contig, capacity=capacity, progress=progress)
        if progress is not None:
            progress()
        collapsed = len(panel.collapsed.start) if panel.collapsed is not None else 0
        size = _space(self, contig, len(panel.positions), collapsed=collapsed)[0]
        if size > reservation:
            raise LargerDraw(f"{contig} needs {size} bytes after marker sampling")

        limit = _mutation_limit(self, len(panel.positions)) + spare // 16
        lineage = descend(self, panel, mutation_limit=limit, progress=progress)
        data = materialize_rows(panel, lineage, self.reads.rows, lanes=lanes)
        reads = Sequencing(self, panel, data)
        n = len(self.samples)
        ad = np.empty((n, len(panel.positions), 2), np.int32)
        return _Prepared(Observations(contig, self.samples, panel.positions, ad), reads, panel, lineage)

    def draw(self, contig, *, cpus=1, memory_bytes=None, budget=None, timeout_s=600):
        """Draw one contig. For several contigs use drawing.draw_contigs with an emit callback."""
        from .drawing import draw_contigs

        received = []
        draw_contigs(self, emit=lambda name, obs, truth: received.append((obs, truth)), cpus=cpus,
                     contigs=(contig,), memory_bytes=memory_bytes, budget=budget, timeout_s=timeout_s)
        return received[0]


@dataclass
class SimulationTruth:
    """Private source, all transmissions and biological genotypes on observed rows."""

    panel: Material
    lineage: Inheritance
    alleles: np.ndarray
    present: np.ndarray | None
    reads: ReadTruth
    copies: np.ndarray | None
    collapsed: np.ndarray | None
    observation_id: bytes | None = None


def observation_id(observations):
    """Identify the complete ordered observations used in a direct analysis."""
    axes = (observations.contig, observations.samples, len(observations.positions_bp))
    digest = hashlib.sha256(json.dumps(axes).encode())
    digest.update(np.ascontiguousarray(observations.positions_bp, dtype="<i8"))
    counts = np.asarray(observations.ad)
    if (counts.dtype.kind not in "iu" or counts.shape != (len(axes[1]), axes[2], 2)
            or counts.size and (counts.min() < 0 or counts.max() > np.iinfo(np.int32).max)):
        raise ValueError("expected complete nonnegative int32-range REF and ALT counts")
    digest.update(np.ascontiguousarray(counts, dtype="<i4"))
    return digest.digest()


@dataclass
class _Prepared:
    observations: Observations
    reads: Sequencing
    panel: Material | None
    lineage: Inheritance | None

    @property
    def collapsed_count(self):
        return 0 if self.panel.collapsed is None else len(self.panel.collapsed.start)

    def finish(self, *, bind=True):
        # Reuse the biological inputs, before outlier replacement. Only
        # observed rows belong in truth, even with extra donor genotypes.
        data = self.reads.data
        n = len(self.observations.samples)
        truth = SimulationTruth(self.panel, self.lineage, data.alleles[:n],
                                None if data.present is None else data.present[:n], self.reads.truth,
                                None if data.copies is None else data.copies[:n],
                                None if data.collapsed is None else data.collapsed[:n],
                                observation_id(self.observations) if bind else None)
        return self.observations, truth
