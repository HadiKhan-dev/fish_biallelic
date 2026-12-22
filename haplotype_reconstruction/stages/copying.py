"""Choose the checkpoint records of a run up to a stage (``haplotypes copy``).

Every stored record belongs to one stage of the model graph. A copy up to a stage keeps the records of the chosen
contigs at or before that stage and, by following the graph's own dependencies, whatever those records were computed
from. Several products pool every analysed contig (the observation pilot, the painting calibration, the site
allele-loss, contamination and refit priors, the pedigree), so a copy of one contig also holds the other contigs'
records that such a product needs. A copy therefore never holds a record without its inputs, and the ordinary resume
checks continue from it.
"""

from __future__ import annotations

import functools
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..contracts.contigs import AnalysisContigs
from ..core.errors import InvariantError
from ..store.container import RecordInfo
from .analysis.records import (
    DEFINITION as _ANALYSIS_DEFINITION,
    is_shared_stage,
    split_physical_key as _logical,
)
from .catalog import COPY_STAGES, STAGES
from .graph import build_graph

__all__ = [
    "CopyPlan", "record_stage", "kept_nodes", "select", "unfinished",
    "reused_packages", "divided_packages", "is_shared_stage",
]

# The stage that owns each record key, by its longest listed path prefix. Records of initialisation (the run's
# bindings, simulated truth and reads, input digests) are in every copy. ``_CACHES`` are content-addressed
# intermediate records that selection's context assemblies and the final assembly share.
_OWNERS = {
    "layout": "init",
    "manifest": "init",
    "configuration": "init",
    "simulation": "init",
    "input": "init",
    "complete/init": "init",
    "evidence": "evidence",
    "observation": "observation",
    "observation/counts": "observation_counts",
    "observation/fits": "observation_fits",
    "relatedness": "relatedness",
    "discovery": "discovery",
    "complete/discovery": "discovery",
    "selection": "selection",
    "local_selection": "selection",
    "assembly": "assembly",
    "painting/calibration": "calibration",
    "painting": "painting",
    "identity/painting": "painting",
    "complete/painting": "painting",
    "founder_refit/miss_profile": "miss_profile",
    "painting/contamination_cells": "contamination_cells",
    "painting/contamination": "contamination",
    "founder_refit/miss_fit": "miss_fit",
    "founder_refit/histogram": "refit_histogram",
    "founder_refit/priors": "refit_priors",
    "founder_refit": "refit",
    "identity/founder_refit": "refit",
    "complete/founder_refit": "refit",
    "painting/refit_reference": "repaint",
    "complete/repaint": "repaint",
    "pedigree": "pedigree",
    "sites": "sites",
    "release": "release",
    "phase": "phase",
    "identity/phase": "phase",
    "complete/phase": "phase",
    "recombination": "recombination",
    "identity/recombination": "recombination",
    "configuration/recombination": "recombination",
    "complete/recombination": "recombination",
    "outputs/export": "export",
}
_CACHES = frozenset({"assembly/joins", "assembly/join_probes", "assembly/read_setup", "painting/read_detection"})
_LEVEL = {stage: level for level, (_, stages) in enumerate(COPY_STAGES) for stage in stages}
# The record whose presence shows a stage finished: (container, key), with {contig} filled in.
_FINISHED = {
    "evidence": ("contig", "evidence"),
    "relatedness": ("run", "relatedness/families"),
    "discovery": ("contig", "complete/discovery"),
    "selection": ("contig", "selection/selected/{contig}/l2"),
    "assembly": ("contig", "assembly/final"),
    "painting": ("contig", "complete/painting"),
    "refit": ("contig", "complete/repaint"),
    "pedigree": ("run", "pedigree"),
    "phase": ("contig", "complete/phase"),
    "recombination": ("contig", "complete/recombination"),
}


@dataclass(frozen=True)
class CopyPlan:
    """The records to copy from the run container and from each contig's container, in commit order."""

    run: tuple[RecordInfo, ...]
    contigs: dict[str, tuple[RecordInfo, ...]]
    stages: frozenset[str]


def _prefixes(key: str) -> Iterable[str]:
    while key:
        yield key
        key = key.rpartition("/")[0]


def record_stage(key: str) -> str | None:
    """The model stage that owns a logical record key; None for a cache shared by selection and assembly."""
    for prefix in _prefixes(key):
        if prefix in _CACHES:
            return None
        if prefix in _OWNERS:
            return _OWNERS[prefix]
    raise InvariantError(f"checkpoint record {key!r} belongs to no known stage; add it to stages.copying")


@functools.lru_cache(maxsize=64)
def _kept_nodes_cached(
    through: str,
    selected: tuple[str, ...],
    included: tuple[str, ...],
    excluded: tuple[str, ...],
    adopt_rate: bool,
) -> frozenset[tuple[str, str]]:
    analysis = AnalysisContigs((*included, *excluded), excluded)
    last = [name for name, _ in COPY_STAGES].index(through)
    graph = build_graph((*analysis.included, *analysis.excluded), analysis=analysis, adopt_rate=adopt_rate)

    def stage(key):
        return "selection" if key.stage == "assembly" and key.round else key.stage

    selected_set = frozenset(selected)
    targets = [
        node.key for node in graph.nodes
        if _LEVEL[stage(node.key)] <= last and (node.key.scope == "run" or node.key.scope in selected_set)
    ]
    kept = {(stage(key), key.scope) for key in graph.closure(targets)}
    # Site decisions and releases are output nodes outside the model graph; their inputs precede the phase.
    kept |= {
        (name, contig) for name in ("sites", "release") if _LEVEL[name] <= last
        for contig in analysis.included if contig in selected_set
    }
    return frozenset(kept)


def kept_nodes(
    through: str, selected: Collection[str], analysis: AnalysisContigs, *, adopt_rate: bool = False
) -> frozenset[tuple[str, str]]:
    """The (stage, contig or "run") pairs a copy of ``selected`` contigs up to ``through`` holds."""
    return _kept_nodes_cached(
        through,
        tuple(sorted(set(selected))),
        tuple(analysis.included),
        tuple(analysis.excluded),
        bool(adopt_rate),
    )


def _select(records: Sequence[RecordInfo], contig: str | None, kept: Mapping[str, frozenset[tuple[str, str]]]):
    """The records of one container that ``kept`` (by analysis namespace) holds, and their stages."""
    finished = {} if contig is None else {
        namespace: info.seq for info in records for namespace, key in (_logical(info.key),)
        if key == f"selection/selected/{contig}/l2"
    }
    # Precompute union and stage-presence sets once per container instead of per record (F225/F258).
    union_pairs = frozenset().union(*kept.values()) if kept else frozenset()
    if contig is None:
        stages_by_ns = {ns: frozenset(name for name, _ in pairs) for ns, pairs in kept.items()}
        union_stages = frozenset(name for name, _ in union_pairs)
    else:
        stages_by_ns = {}
        union_stages = frozenset()
    chosen, stages = [], set()
    for info in records:
        namespace, key = _logical(info.key)
        stage = record_stage(key)
        # Drop records and declarations of excluded-contig analyses filtered out of ``kept``.
        if namespace and namespace not in kept:
            continue
        if not namespace and key.startswith(_ANALYSIS_DEFINITION):
            if key.removeprefix(_ANALYSIS_DEFINITION) not in kept:
                continue
        if stage is None:
            # Content-addressed: one written before the contig's last selection served selection.
            if contig is None:
                ns_stages = stages_by_ns[namespace] if namespace else union_stages
                hold = "selection" in ns_stages
            else:
                pairs = kept[namespace] if namespace else union_pairs
                hold = ("assembly", contig) in pairs or (
                    ("selection", contig) in pairs and info.seq < finished.get(namespace, info.seq + 1)
                )
        elif stage == "init":
            hold = True
        elif contig is None:
            ns_stages = stages_by_ns[namespace] if namespace else union_stages
            hold = stage in ns_stages
        else:
            pairs = kept[namespace] if namespace else union_pairs
            hold = (stage, contig) in pairs or (stage, "run") in pairs
        if hold:
            chosen.append(info)
            stages.add("assembly" if stage is None else stage)
    return tuple(chosen), stages


def select(
    through: str,
    selected: Collection[str],
    analyses: Mapping[str, AnalysisContigs],
    run: Sequence[RecordInfo],
    contigs: Mapping[str, Sequence[RecordInfo]],
    *,
    adopt_rate: bool = False,
) -> CopyPlan:
    """Select the records of a copy; ``analyses`` maps each analysis namespace of the run ("" = all contigs)."""
    kept = {
        namespace: kept_nodes(through, selected, analysis, adopt_rate=adopt_rate)
        for namespace, analysis in analyses.items()
    }
    chosen, stages = _select(run, None, kept)
    by_contig = {}
    for contig, records in contigs.items():
        by_contig[contig], found = _select(records, contig, kept)
        stages |= found
    return CopyPlan(chosen, by_contig, frozenset(stages))


def unfinished(
    through: str,
    selected: Iterable[str],
    plan: CopyPlan,
    *,
    analysis: AnalysisContigs | None = None,
) -> dict[str, str]:
    """Per selected contig (or "run"), the first stage up to ``through`` that the source had not finished.

    Checks each stage in its own analysis namespace (``""`` for shared ``evidence`` and base analyses,
    ``analysis.namespace`` for an excluded-contig analysis) so records from another analysis namespace
    never mask an unfinished stage.
    """
    target_ns = "" if analysis is None or not analysis.excluded else analysis.namespace
    scoped_contigs = None if analysis is None or not analysis.excluded else frozenset(analysis.included)
    run = {_logical(info.key) for info in plan.run}
    held = {contig: {_logical(info.key) for info in plan.contigs.get(contig, ())} for contig in selected}
    missing: dict[str, str] = {}
    for name, _ in COPY_STAGES:
        if name in _FINISHED:
            container, key = _FINISHED[name]
            ns = "" if name == "evidence" else target_ns
            if container == "run" and (ns, key) not in run:
                missing.setdefault("run", name)
            for contig in held if container == "contig" else ():
                if name != "evidence" and scoped_contigs is not None and contig not in scoped_contigs:
                    continue
                if (ns, key.format(contig=contig)) not in held[contig]:
                    missing.setdefault(contig, name)
        if name == through:
            break
    return missing


def _packages(stages: Iterable[str]) -> frozenset[str]:
    """The stage packages (the names ``--reuse-records`` accepts) whose code binds the records of graph stages."""
    stages = set(stages)
    if "selection" in stages:
        stages.add("assembly")  # selection's context assemblies are assembly records
    return frozenset(STAGES[stage].tasks.split(".")[1] for stage in stages if stage in STAGES)


def reused_packages(plan: CopyPlan) -> frozenset[str]:
    """The stage packages whose records a copy holds."""
    return _packages(plan.stages)


def divided_packages(through: str) -> tuple[str, ...]:
    """Stage packages with records both up to ``through`` and after it.

    Reusing such a package's copied records under remembered sources also binds its later records to them."""
    last = [name for name, _ in COPY_STAGES].index(through)
    before, after = (
        _packages(stage for _, stages in part for stage in stages)
        for part in (COPY_STAGES[: last + 1], COPY_STAGES[last + 1 :])
    )
    return tuple(sorted(before & after))
