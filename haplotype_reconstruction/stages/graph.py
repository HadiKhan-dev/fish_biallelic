"""Declare the model dependencies and workflow cuts without scheduling science.

Execution barriers are policy in engine.scheduler. Relatedness consumes
all evidence, refit consumes painting, and only pedigree consumes relatedness, except that with
[genetic_map] rate_estimate = "adopt" every map consumer reads the working map relatedness decides.
Stage adapters supply concrete importable actions; this module owns no science.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

from ..core.errors import SettingsError
from ..contracts.contigs import AnalysisContigs
from .catalog import STAGES
from ..engine.graph import RecordKey, Task, TaskKey
from ..store.container import CheckpointFile

__all__ = [
    "Node",
    "RunGraph",
    "Cut",
    "build_graph",
    "workflow_cut",
    "bind_tasks",
    "preload_modules",
    "execution_options",
    "complete_cut",
]


@dataclass(frozen=True)
class Node:
    """A model node, its upstream nodes, and external content identities.

    External inputs name content, never filesystem paths or completion markers.
    ``code_roots`` are supplied by the owning stage when it binds an action.
    """

    key: TaskKey
    dependencies: tuple[TaskKey, ...] = ()
    content_inputs: tuple[str, ...] = ()
    code_roots: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self.key.stage + ("." + self.key.round if self.key.round else "")


@dataclass(frozen=True)
class RunGraph:
    """The bound contig order and model graph, independent of resource choices."""

    contigs: tuple[str, ...]
    nodes: tuple[Node, ...]
    analysis: AnalysisContigs | None = None

    @property
    def edges(self) -> tuple[tuple[TaskKey, TaskKey], ...]:
        return tuple((parent, node.key) for node in self.nodes for parent in node.dependencies)

    @cached_property
    def _by_key(self) -> dict[TaskKey, Node]:
        return {node.key: node for node in self.nodes}

    def node(self, key: TaskKey) -> Node:
        found = self._by_key.get(key)
        if found is None:
            raise SettingsError(f"unknown model node: {key}")
        return found

    def closure(self, targets: Sequence[TaskKey]) -> tuple[TaskKey, ...]:
        indexed = self._by_key
        seen: set[TaskKey] = set()
        todo = list(targets)
        while todo:
            key = todo.pop()
            if key in seen:
                continue
            if key not in indexed:
                raise SettingsError(f"unknown model node: {key}")
            seen.add(key)
            todo.extend(indexed[key].dependencies)
        return tuple(node.key for node in self.nodes if node.key in seen)


@dataclass(frozen=True)
class Cut:
    """Selected work and identity-checked prerequisites supplied by prior invocations.

    Serial order is a scheduling constraint, never an extra derivation edge.
    A max-contigs cut ends cleanly, including when zero new contigs are selected.
    """

    step: str
    nodes: tuple[TaskKey, ...]
    prerequisites: tuple[TaskKey, ...]
    serial_order: tuple[str, ...] = ()
    clean_stop: bool = False


def _key(stage: str, contig: str = "run", round_: str = "") -> TaskKey:
    return TaskKey(stage, "run" if contig == "run" else "contig", contig, round_)


def _barrier_key(name: str) -> TaskKey:
    """Run-scoped calibration barrier hub key (stage stays 'calibration' so STAGES/ANALYSIS_STAGES stay intact)."""
    return TaskKey("calibration", "barrier", "run", name)


def _expand_barrier_deps(graph: RunGraph, key: TaskKey) -> tuple[TaskKey, ...]:
    """Expand a barrier hub into its transitive non-barrier dependencies in deterministic order."""
    if key.unit != "barrier":
        return (key,)
    out: list[TaskKey] = []
    seen: set[TaskKey] = set()
    stack = list(reversed(graph.node(key).dependencies))
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur.unit == "barrier":
            stack.extend(reversed(graph.node(cur).dependencies))
        else:
            out.append(cur)
    return tuple(out)


def build_graph(
    contigs: Sequence[str],
    *,
    output_nodes: Sequence[Node] = (),
    analysis: AnalysisContigs | None = None,
    adopt_rate: bool = False,
    divisor_fit: TaskKey | None = None,
) -> RunGraph:
    """Carry ENG-03/05 as model edges; context assemblies share contig affinity.

    The initial selection has no context. L1 and L2 contexts consume the previous
    round. Final assembly consumes L2 and releases its founder-view workspace.
    Caller-supplied export/report nodes carry their own declared dependencies.
    With ``adopt_rate`` (rate_estimate = adopt) the working map is a relatedness product (rl20): each contig's
    discovery, the first map consumer of its chain, and its initial selection also consume relatedness. Without it
    no map consumer waits for relatedness.
    """
    order = tuple(contigs)
    if len(set(order)) != len(order) or "run" in order:
        raise SettingsError("contig identifiers must be unique and must not be 'run'")
    analysis = AnalysisContigs(order) if analysis is None else analysis
    init = _key("init")
    nodes = [Node(init, content_inputs=("resolved_configuration", "source_descriptor"))]
    for c in order:
        evidence = _key("evidence", c)
        nodes.append(Node(evidence, (init,), (f"payload:{c}", "EvidenceParameters")))
    # The run's observation pilot (the outlier rate) is pooled over the analysed contigs, like the painting
    # calibration; relatedness and every discovery read its product. Every contig's strict fits bind every analysed
    # contig's evidence (the pilot's block counts are shared out over the run's blocks).
    included_set = frozenset(analysis.included)
    piloted = tuple(c for c in order if c in included_set)
    evidence_keys = tuple(_key("evidence", e) for e in piloted)
    counts = _key("observation_counts")
    nodes.append(Node(counts, evidence_keys, ("maps",)))
    for c in piloted:
        # The pilot partitions blocks and prices switches between bins on the contig's configured map
        # (runs before relatedness) using the shared run-wide pilot block counts.
        nodes.append(Node(_key("observation_fits", c), (counts, _key("evidence", c)), ("maps",)))
    observation = _key("observation")
    nodes.append(Node(observation, tuple(_key("observation_fits", c) for c in piloted)))
    relatedness = _key("relatedness")
    nodes.append(Node(relatedness, tuple(_key("evidence", c) for c in order) + (observation,), ("maps",)))
    for c in order:
        ev, discovery = _key("evidence", c), _key("discovery", c)
        initial, l1, l2 = (_key("selection", c, r) for r in ("initial", "l1", "l2"))
        context1, context2 = (_key("assembly", c, r) for r in ("context.l1", "context.l2"))
        assembly, painting, refit = (_key(s, c) for s in ("assembly", "painting", "refit"))
        maps = (f"map:{c}",)
        nodes.extend(
            (
                # Discovery partitions blocks (H1/H2) and prices switches between bins (H3) on the working map:
                # it is the first working-map consumer of the contig's chain.
                Node(discovery, (ev, observation, relatedness) if adopt_rate else (ev, observation), maps),
                Node(initial, (discovery, ev, relatedness) if adopt_rate else (discovery, ev), maps),
                Node(context1, (initial, ev), maps),
                Node(l1, (discovery, initial, context1), maps),
                Node(context2, (l1, ev), maps),
                Node(l2, (discovery, l1, context2), maps),
                Node(assembly, (l2, ev), maps),
                Node(painting, (assembly, ev, _key("calibration")), maps),
                # 4.34: the contig's site allele-loss profile; the run's fit sets the refit's observation law
                Node(_key("miss_profile", c), (painting, ev)),
                # 4.21 A7 (N0run): the contig's gain histogram, then its moves under the run's class priors
                Node(_key("refit_histogram", c), (painting, ev, _key("miss_fit"))),
                Node(refit, (painting, ev, _key("refit_priors"), _key("miss_fit"), _key("contamination"))),
                # 4.22 QC A: the contig's contamination statistics; the repaint reads the run's decision
                Node(_key("contamination_cells", c), (painting, ev)),
                # 4.21 P (B1): the reference decode on the refit founders, read by the pedigree
                Node(_key("repaint", c), (refit, painting, ev, _key("calibration"), _key("contamination")), maps),
            )
        )
    # The run-level painting calibration is pooled over the analysed contigs (the reconstruction axis), like the
    # pedigree: an excluded contig contributes evidence to relatedness only. Three run-scoped barrier hubs replace
    # the 4 C^2 direct complete-bipartite edges with O(C) edges while preserving the exact partial order (ACT-60).
    calibrated = piloted
    assemblies = tuple(_key("assembly", c) for c in calibrated)
    setups = tuple(_key("calibration_read_setup", c) for c in calibrated)
    divisors = tuple(_key("calibration_divisor", c) for c in calibrated)
    assemblies_ready = _barrier_key("assemblies")
    setups_ready = _barrier_key("setups")
    divisors_ready = _barrier_key("divisors")
    nodes.append(Node(assemblies_ready, assemblies))
    for setup in setups:
        nodes.append(Node(setup, (assemblies_ready,)))
    nodes.append(Node(setups_ready, setups))
    observation_key = _key("observation")
    for c, divisor in zip(calibrated, divisors, strict=True):
        dependencies = (setups_ready, observation_key, _key("assembly", c))
        if divisor_fit is not None and divisor_fit.scope == c:
            nodes.append(Node(divisor_fit, dependencies))
        nodes.append(Node(divisor, dependencies))
    nodes.append(Node(divisors_ready, divisors))
    for c in calibrated:
        nodes.append(Node(_key("calibration_reference", c), (assemblies_ready, divisors_ready, observation_key)))
    calibration_inputs = (setups_ready,) + tuple(_key("calibration_reference", c) for c in calibrated)
    nodes.append(Node(_key("calibration_outlier"), calibration_inputs))
    nodes.append(Node(_key("calibration"), (_key("calibration_outlier"), divisors_ready)))
    # the run's site allele-loss fit pools every analysed contig's profile (4.34, science.refit.miss)
    nodes.append(Node(_key("miss_fit"), tuple(_key("miss_profile", c) for c in calibrated)))
    # the founder refit's class priors pool every analysed contig's gain histogram (ADVICE2 16.2, N0run frozen by G7')
    nodes.append(Node(_key("refit_priors"), tuple(_key("refit_histogram", c) for c in calibrated)))
    # the run's contamination decision pools every analysed contig's statistics (4.22 QC A)
    nodes.append(Node(_key("contamination"), tuple(_key("contamination_cells", c) for c in calibrated)))
    pedigree = _key("pedigree")
    nodes.append(
        Node(
            pedigree,
            (relatedness,) + tuple(_key("repaint", c) for c in analysis.included)
            + tuple(_key("evidence", c) for c in analysis.included),
            ("maps",),
        )
    )
    for c in analysis.included:
        phase = _key("phase", c)
        nodes.extend(
            (
                Node(
                    phase,
                    (pedigree, _key("painting", c), _key("refit", c), _key("evidence", c)),
                    (f"map:{c}", "pedigree_edges_content"),
                ),
                Node(_key("recombination", c), (phase, pedigree), (f"map:{c}", "pedigree_edges_content")),
            )
        )
    nodes.extend(output_nodes)
    indexed = {node.key: node for node in nodes}
    if len(indexed) != len(nodes):
        raise SettingsError("duplicate graph node")
    for node in nodes:
        for dep in node.dependencies:
            if dep not in indexed:
                raise SettingsError(f"{node.key}: undeclared graph dependency")
    graph = RunGraph(order, tuple(nodes), analysis)
    # Detect cycles even in user-supplied output nodes (Kahn's algorithm, O(T + E)).
    indegree = {n.key: len(n.dependencies) for n in nodes}
    dependents: dict[TaskKey, list[TaskKey]] = {n.key: [] for n in nodes}
    for n in nodes:
        for dep in n.dependencies:
            dependents[dep].append(n.key)
    ready = [key for key, deg in indegree.items() if deg == 0]
    visited = 0
    while ready:
        cur = ready.pop()
        visited += 1
        for nxt in dependents[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    if visited != len(nodes):
        raise SettingsError("model graph contains a cycle")
    return graph


def workflow_cut(
    graph: RunGraph,
    step: str = "run",
    *,
    contig: str | None = None,
    contigs: Sequence[str] | None = None,
    stop_after: str | None = None,
    serial: bool = False,
    max_contigs: int | None = None,
    painted: Sequence[str] = (),
    calibrated: bool = False,
    calibration_stage: str | None = None,
    divisor_fit: TaskKey | None = None,
) -> Cut:
    """Select model nodes; ``painted`` must come from expected record identities.

    A workflow step does not silently recompute its prerequisites. A run includes
    prerequisite closure and early relatedness/refits whose inputs are in the cut.
    """
    if contig is not None and contigs is not None:
        raise SettingsError("use contig or contigs, not both")
    wanted = set(graph.contigs if contigs is None else contigs)
    if contig is not None:
        wanted = {contig}
    graph_contigs_set = frozenset(graph.contigs)
    if wanted - graph_contigs_set:
        raise SettingsError(f"unknown contigs: {sorted(wanted - graph_contigs_set)}")
    requested = tuple(c for c in graph.contigs if c in wanted)
    requested_set = frozenset(requested)
    included_set = frozenset(graph.analysis.included) if graph.analysis is not None else frozenset()
    excluded_set = frozenset(graph.analysis.excluded) if graph.analysis is not None else frozenset()
    scatter = requested
    if step in {"run", "pedigree"} and graph.analysis is not None:
        # Run and pedigree cuts reconstruct only the included axis. Relatedness
        # still consumes evidence from every configured contig.
        scatter = tuple(c for c in requested if c in included_set)
    if stop_after is not None and (step != "run" or stop_after not in {"relatedness", "discovery", "painting"}):
        raise SettingsError(f"unsupported stop point: {stop_after}")
    if max_contigs is not None:
        if step != "run" or max_contigs < 0:
            raise SettingsError("max_contigs is a nonnegative run limit")
        if stop_after is not None and stop_after != "painting":
            raise SettingsError(
                f"max_contigs stops after painting; it cannot be combined with stop_after = {stop_after!r}"
            )
        painted_set = frozenset(painted)
        pending = [c for c in scatter if c not in painted_set]
        scatter = tuple(pending[:max_contigs])
        serial = True
        stop_after = "painting"
    scatter_set = frozenset(scatter)
    keys = graph._by_key.keys()
    calibration_round = step == "calibrate" and (calibration_stage is not None or contig is not None)
    if step == "run":
        if stop_after == "relatedness":
            targets = [_key("relatedness")]
        elif stop_after:
            targets = [_key(stop_after, c) for c in scatter]
        else:
            targets = [n.key for n in graph.nodes if n.key.scope == "run" or n.key.scope in scatter_set]
        if graph.analysis is not None and not (max_contigs is not None and not scatter):
            targets.extend(_key("evidence", c) for c in requested if c in excluded_set)
        selected = set(graph.closure(targets))
        # A restricted run never schedules scattered work outside its selection;
        # global gathers retain these as identity-checked prerequisites.
        # The painting calibration needs the final assembly of every analysed contig: a run that reaches painting
        # keeps that closure even when its own selection is narrower.
        barrier = set(graph.closure([_key("calibration")])) if _key("calibration") in selected else set()
        # Likewise the observation pilot needs every analysed contig's evidence and pilot.
        if _key("observation") in selected:
            barrier |= set(graph.closure([_key("observation")]))
        # Report collectors yield ephemeral results. Keep them with their run-level
        # writers, checking only their durable inputs on contigs outside the cut.
        selected = {
            k for k in selected
            if k.scope == "run" or k.scope in scatter_set or k.stage == "report"
            or (k.stage == "evidence" and k.scope in requested_set) or k in barrier
        }
        # early relatedness and refits whose inputs are in the cut, to a fixed point: a contig's refit needs the run's
        # priors, which need every analysed contig's histogram (4.21 A7)
        early = {"relatedness", "refit", "refit_histogram", "refit_priors", "contamination_cells", "contamination",
                 "repaint", "miss_profile", "miss_fit"}
        early_nodes = [
            node for node in graph.nodes
            if node.key.stage in early and node.key not in selected
            and (node.key.scope == "run" or node.key.scope in scatter_set)
        ]
        while early_nodes:
            added = {node.key for node in early_nodes if all(dep in selected for dep in node.dependencies)}
            if not added:
                break
            selected |= added
            early_nodes = [node for node in early_nodes if node.key not in added]
    elif calibration_round:
        stage = "calibration_" + (calibration_stage or "reference")
        if stage not in STAGES or step not in STAGES[stage].steps:
            raise SettingsError(f"unknown calibration stage: {calibration_stage}")
        if stage == "calibration_outlier":
            if contig is not None:
                raise SettingsError("calibration stage outlier is run-wide and does not accept --contig")
            target = _key(stage)
        else:
            if contig is None:
                raise SettingsError(f"calibration stage {calibration_stage} requires --contig")
            target = divisor_fit if divisor_fit is not None else _key(stage, contig)
            if target not in keys:
                raise SettingsError(f"{contig}: excluded from the final analysis")
        selected = {target}
    else:
        stages = {name for name, stage in STAGES.items() if step in stage.steps}
        if not stages:
            raise SettingsError(f"unknown workflow step: {step}")
        if step in {"evidence", "reconstruct", "phase"} and contig is None:
            raise SettingsError(f"{step} requires one contig")
        if step in {"phase", "recombination"} and graph.analysis is not None:
            if contig is not None or contigs is not None:
                excluded_requested = [c for c in requested if c in excluded_set]
                if excluded_requested:
                    raise SettingsError(f"{', '.join(excluded_requested)}: excluded from the final analysis")
            else:
                scatter = tuple(c for c in requested if c in included_set)
                scatter_set = frozenset(scatter)
        selected = {k for k in keys if k.stage in stages and (k.scope == "run" or k.scope in scatter_set)}
    excluded = graph.analysis is not None and contig in excluded_set
    if step == "reconstruct" and (not calibrated or excluded):
        selected = {k for k in selected
                    if k.stage not in {"painting", "refit", "refit_histogram", "contamination_cells", "repaint",
                                       "miss_profile"}}
    raw_prereqs = {p for s in selected for p in graph.node(s).dependencies} - selected
    prerequisites: set[TaskKey] = set()
    for p in raw_prereqs:
        if p.unit == "barrier":
            prerequisites.update(_expand_barrier_deps(graph, p))
        else:
            prerequisites.add(p)
    prerequisites -= selected
    if calibration_round:
        # Every calibration record's identity binds all final assemblies, even in rounds that read earlier fits.
        assemblies_ready = _barrier_key("assemblies")
        if assemblies_ready in keys:
            prerequisites.update(graph.node(assemblies_ready).dependencies)
        else:
            prerequisites.update(k for k in graph.closure(tuple(selected)) if k.stage == "assembly" and not k.round)
    return Cut(
        step,
        tuple(n.key for n in graph.nodes if n.key in selected),
        tuple(n.key for n in graph.nodes if n.key in prerequisites),
        scatter if serial else (),
        max_contigs is not None or stop_after is not None,
    )


# The calibration fits are independent across contigs and do not need a resident worker.
UNPINNED_STAGES = frozenset({
    "report", "recombination", "export", "calibration_read_setup", "calibration_reference",
    "calibration_divisor", "calibration_divisor_fit",
})

def bind_tasks(
    graph: RunGraph, cut: Cut, actions: Mapping[TaskKey, Task], *, completed: Mapping[TaskKey, Any] | None = None
) -> tuple[Task, ...]:
    """Bind stage actions, requiring checked upstream results for workflow cuts.

    ``completed`` is supplied by protocol resume.
    The scheduler receives it as ``initial_results``; no marker is consulted.
    """
    completed = {} if completed is None else completed
    missing = set(cut.prerequisites) - completed.keys()
    if missing:
        raise SettingsError(f"workflow prerequisites are not published: {sorted(missing)}")
    cut_node_set = frozenset(cut.nodes)
    tasks = []
    for key in cut.nodes:
        if key not in actions:
            raise SettingsError(f"no stage action for {key}")
        node, task = graph.node(key), actions[key]
        if task.key != key:
            raise SettingsError(f"stage action key {task.key} does not match logical graph key {key}")
        raw_deps: list[TaskKey] = []
        for dep in node.dependencies:
            if dep.unit == "barrier" and dep not in cut_node_set and dep not in completed:
                raw_deps.extend(_expand_barrier_deps(graph, dep))
            else:
                raw_deps.append(dep)
        dependencies = tuple(dict.fromkeys((*raw_deps, *task.depends_on)))
        # A contig's inference chain shares its pinned worker. Recombination, export and reports consume
        # published records and retain no chain state, so any free worker may run them.
        affinity = task.affinity
        if affinity is None and key.scope != "run" and key.stage not in UNPINNED_STAGES:
            affinity = key.scope
        tasks.append(replace(task, depends_on=dependencies, affinity=affinity))
    return tuple(tasks)


def preload_modules(tasks: Sequence[Task]) -> tuple[str, ...]:
    """Declare the actual supplied stage task modules for the runtime boundary."""
    return tuple(dict.fromkeys(task.function.__module__ for task in tasks))


def execution_options(
    graph: RunGraph,
    cut: Cut,
    *,
    contig_costs: Mapping[str, float] | None = None,
    phase_costs: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Translate ENG-03 early nodes and ENG-23 contig costs into executor policy.

    Chain costs are application-supplied size estimates, never measured pressure.
    Phase size estimates may be supplied separately. The observation pilot (it gates relatedness and every
    discovery), then early ready refits and the relatedness gather precede ordinary chain work. Ready recombination
    precedes export; both consume immutable phase products on any free worker.
    These priorities/leases add no model edge or scientific identity input.
    """
    from ..engine.lanes import ChainPlan

    costs = {c: 1.0 if contig_costs is None else float(contig_costs[c]) for c in graph.contigs}
    if any(value < 0 for value in costs.values()):
        raise SettingsError("contig planning costs must be nonnegative")
    scale = 1.0 + sum(costs.values())
    # Preserve the early-refit/relatedness/recombination priority classes while
    # ordering phase contigs by size within their own class.
    phase_priorities = costs
    if phase_costs is not None:
        phase_total = max(1.0, sum(phase_costs.values()))
        phase_priorities = {c: (scale - 1.0) * value / phase_total for c, value in phase_costs.items()}
    priorities = {
        key: (
            4 * scale
            if key.unit == "barrier" or key.stage in ("observation_counts", "observation_fits", "observation")
            else 3 * scale
            if key.stage in ("refit", "refit_histogram", "refit_priors", "contamination_cells", "contamination",
                             "repaint", "miss_profile", "miss_fit")
            else 2 * scale
            if key.stage == "relatedness"
            else scale
            if key.stage == "recombination"
            else phase_priorities.get(key.scope, 0.0)
            if key.stage == "phase"
            else costs.get(key.scope, 0.0)
        )
        for key in cut.nodes
    }
    chain_stages = {name for name, stage in STAGES.items() if "reconstruct" in stage.steps} - {
        "painting", "contamination_cells", "miss_profile"
    }
    by_scope: dict[str, list[TaskKey]] = {}
    for key in cut.nodes:
        if key.stage in chain_stages:
            by_scope.setdefault(key.scope, []).append(key)
    chains = tuple(
        ChainPlan(c, costs[c], tuple(by_scope[c]))
        for c in graph.contigs
        if c in by_scope
    )
    serial_order = cut.serial_order
    if serial_order:
        # Include barrier-pulled chain contigs after the selected serial contigs so they do not tie and interleave.
        serial_set = frozenset(serial_order)
        serial_order = serial_order + tuple(
            chain.affinity for chain in chains if chain.affinity not in serial_set
        )
    return dict(priorities=priorities, chains=chains, serial_order=serial_order)


def complete_cut(
    cut: Cut,
    containers: Mapping[str, CheckpointFile],
    outputs: Mapping[TaskKey, Mapping[RecordKey, str]],
    marker: Any,
    *,
    map_work: Any = None,
) -> bool:
    """Write a workflow marker last, only after checking every expected record.

    This also repairs a missing marker after process death without recomputation.
    Markers never enter the completion decision. Append-only records make the
    multi-container check stable while the final marker is atomically placed.
    ``map_work(function, items)`` (ordered results) checks independent contig containers concurrently,
    avoiding a serial tail of file reads and decodes. A mismatch propagates through the map.
    """
    from ..store.protocol import is_complete

    grouped: dict[str, dict[str, str]] = {}
    for task in cut.nodes:
        if task not in outputs or not outputs[task]:
            return False
        for key, identity in outputs[task].items():
            previous = grouped.setdefault(key.container, {}).get(key.key)
            if previous is not None and previous != identity:
                raise SettingsError(f"conflicting completion identities: {key}")
            grouped[key.container][key.key] = identity
    if not grouped:
        return False
    if map_work is None:
        for container, records in grouped.items():
            if not is_complete(containers[container], records):
                return False
    elif not all(map_work(lambda item: is_complete(containers[item[0]], item[1]), list(grouped.items()))):
        return False
    # Stage actions own complete/<step> in their permitted container. The cut
    # only writes its external marker after all checked publications exist.
    import os
    import tempfile
    from pathlib import Path

    from ..core.digest import json_digest

    path = Path(marker)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(json_digest(grouped) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return True


def stage_modules(task):
    """Return the implementation owners behind a task's stage."""
    if task.key.unit == "barrier":
        return ()
    spec = STAGES.get(task.key.stage)
    if spec is None:
        return None
    result = tuple("haplotype_reconstruction." + module for module in spec.owners)
    if task.key.stage == "assembly":
        from ..science.assembly.kernel_inventory import MODULES

        result += tuple(module.__name__ for module in MODULES)
    return result


def step_preloads(step: str) -> tuple[str, ...]:
    """The stage implementations of every stage of a workflow step, whether or not a cut selects their tasks.

    Compiled kernels share one host cache keyed by the full package tree (engine.kernels.package_cache_key),
    while preloading every stage of a step keeps one stable forkserver import closure across pre- and
    post-calibration invocations of that step."""
    modules: list[str] = []
    for name, spec in STAGES.items():
        if step in spec.steps:
            if spec.tasks:
                modules.append("haplotype_reconstruction." + spec.tasks)
            modules.extend("haplotype_reconstruction." + owner for owner in spec.owners)
            if name == "assembly":
                from ..science.assembly.kernel_inventory import MODULES

                modules.extend(module.__name__ for module in MODULES)
    return tuple(dict.fromkeys(modules))


def task_preloads(tasks: Sequence[Task]) -> tuple[str, ...]:
    """Name the stage implementations behind application wrappers before workers warm their kernels."""

    modules = list(preload_modules(tasks))
    for task in tasks:
        modules.extend(stage_modules(task) or ())
    return tuple(dict.fromkeys(modules))


def stage_kernel_modules(task: Task) -> tuple[str, ...]:
    """Numerical ownership within the stage's static closure, including dynamically expanded work."""
    if task.key.unit == "barrier":
        return ()
    from ..store.identity import code_dependency_identity

    spec = STAGES.get(task.key.stage)
    if spec is None:
        return ()
    roots = spec.kernel_roots
    if not roots:
        return ()
    # Tie kernels are the common numerical foundation; source identity still traverses the full task closure.
    numerical_roots = tuple("haplotype_reconstruction." + root for root in roots)
    modules = code_dependency_identity((*numerical_roots, "core.ties"), pinned=False).modules
    science = spec.kernels
    if task.key.stage == "selection" and task.key.round in {"initial", "l1", "l2"}:
        science = ("selection", "assembly.evidence", "shared.emissions", "shared.observation")
        if task.key.round != "initial":
            science += ("assembly.alleles",)
        else:
            modules = tuple(m for m in modules if m != "haplotype_reconstruction.science.selection.context_refit")
    if task.key.stage == "assembly" and task.key.round.startswith("context."):
        # CONTEXT returns after the join; only FINAL expands final refinement refinement.
        modules = tuple(m for m in modules if not m.startswith("haplotype_reconstruction.science.assembly.refinement."))
    prefixes = tuple(
        "haplotype_reconstruction." + name + "."
        for name in ("core", "contracts", *("science." + name for name in science))
    )
    return tuple(
        module
        for module in modules
        if (module + ".").startswith(prefixes)
        or module == "haplotype_reconstruction.science.evidence.likelihoods"
        or module in numerical_roots
    )


def _needs_kernel_warmup(task: Task) -> bool:
    """A checkpoint's presence is a warm-up hint. The stage still verifies its full derivation."""
    if task.key.unit == "barrier":
        return False
    from ..store.namespace import StoreLocation
    from ..store.store import CheckpointStore

    stage, scope, round_name = task.key.stage, task.key.scope, task.key.round
    if not task.args or not task.function.__module__.startswith("haplotype_reconstruction.stages."):
        return True
    root = task.args[0]
    if not isinstance(root, (str, Path, StoreLocation)):
        return True
    outputs = task.outputs
    if not outputs:
        # These expanding stages declare their dynamic writer in the expansion.
        if stage == "discovery":
            name = "complete/discovery"
        elif stage == "selection":
            name = f"selection/selected/{scope}/{round_name}"
        elif stage == "assembly":
            if round_name:
                ctx = round_name.removeprefix("context.")
                file = CheckpointStore(root).contig(scope)
                target = f"local_selection/{ctx}/assembly/{ctx}/join"
                if file.has(target):
                    return False
                if ctx == "l2":
                    l1_join = "local_selection/l2/assembly/l1/join"
                    if file.has(l1_join):
                        try:
                            stopped = file.get(l1_join, items=("stopped",), path=("payload",)).get("stopped")
                            if stopped is True:
                                return False
                        except (OSError, ValueError, KeyError, TypeError):
                            pass
                return True
            name = "assembly/final"
        elif stage == "pedigree":
            name = "pedigree"
        else:
            return True
        outputs = (RecordKey(scope, name),)
    store = CheckpointStore(root)
    return any(
        not (store.run if output.container == "run" else store.contig(output.container)).has(output.key)
        for output in outputs
    )


def with_kernel_tasks(
    tasks: tuple[Task, ...], scheduling: dict[str, Any], state: Any
) -> tuple[tuple[Task, ...], dict[str, Any]]:
    """Gate each scientific root on its own missing compiles, leaving unrelated work runnable.

    With pending work every missing kernel is warmed and each root gated on its own modules, as before: a stage's
    declared modules need not list every kernel it dispatches, and a plan narrowed to them compiled kernels late in
    a cold run (4.22). A graph whose every task finds its publication (a finishing or repeated run that only checks
    records) warms nothing: a present publication is a scheduling hint, the owning stage still performs its usual
    checks, and a cache miss on that path compiles lazily under the same locks.
    Compilation retains the earliest-consumer/learned-cost order.
    """
    from ..engine.kernels import compile_tasks, restrict_warmup

    if not state.missing:
        return tasks, scheduling
    # Report and export tasks render from published records; a report re-rendered by a finishing run compiles its
    # few kernels lazily. Whether work is pending is decided by the scientific stages.
    if any(_needs_kernel_warmup(task) for task in tasks if task.key.stage not in {"report", "export"}):
        kernel_cache: dict[tuple[str, str, str], tuple[str, ...]] = {}
        task_modules = {}
        for task in tasks:
            sig = (task.key.stage, task.key.unit, task.key.round)
            cached = kernel_cache.get(sig)
            if cached is None:
                cached = kernel_cache[sig] = stage_kernel_modules(task)
            task_modules[task.key] = cached
    else:
        restrict_warmup(state, set())
        task_modules = {}
    compiles: dict[tuple[str, str], list[Task]] = {}
    for task in compile_tasks(state):  # one per missing overload, grouped by function
        compiles.setdefault(task.args[0], []).append(task)
    if not compiles:
        return tasks, scheduling
    by_module: dict[str, list[tuple[str, str]]] = {}
    for name in compiles:
        by_module.setdefault(name[0], []).append(name)
    indexed = {task.key: task for task in tasks}
    levels: dict[TaskKey, int] = {}

    def level(key: TaskKey) -> int:  # the longest dependency path to ``key`` within this graph
        if key not in levels:
            levels[key] = 1 + max((level(d) for d in indexed[key].depends_on if d in indexed), default=-1)
        return levels[key]

    first_use: dict[tuple[str, str], int] = {}
    gated = []
    for task in tasks:
        dependencies = list(task.depends_on)
        for module in task_modules.get(task.key, ()):
            for name in by_module.get(module, ()):
                first_use[name] = min(first_use.get(name, level(task.key)), level(task.key))
                dependencies.extend(compile.key for compile in compiles[name])
        gated.append(replace(task, depends_on=tuple(dict.fromkeys(dependencies))))
    unused = 1 + max(levels.values(), default=0)
    order = sorted(
        compiles,
        key=lambda name: (
            first_use.get(name, unused),
            -state.seconds.get(name, 0.0),
            -len(state.missing[name]),
            name,
        ),
    )
    priorities = dict(scheduling.get("priorities") or {})
    floor = min(priorities.values(), default=0.0) - 1.0
    priorities.update({compile.key: floor - rank for rank, name in enumerate(order) for compile in compiles[name]})
    return (*gated, *(compile for name in order for compile in compiles[name])), dict(scheduling, priorities=priorities)


_PEDIGREE_CONTIG_STEPS = ("prepare",)
_PEDIGREE_RUN_STEPS = ("contamination", "refit-priors", "gather")


def pedigree_scatter_cut(graph, step, contig):
    """Add only the requested pedigree cut's nodes to the common workflow graph (orchestration: kept out of the
    pedigree stage modules so their code identity does not hold the graph, 4.20 closures)."""
    if step in _PEDIGREE_CONTIG_STEPS:
        if contig not in graph.analysis.included:
            raise SettingsError(f"pedigree --stage {step} requires --contig from the included analysis")
    elif step not in _PEDIGREE_RUN_STEPS:
        raise SettingsError(f"unknown pedigree stage: {step}")
    elif contig is not None:
        raise SettingsError(f"pedigree stage {step} is run-wide and does not accept --contig")

    if step == "prepare":
        refit = TaskKey("refit", "contig", contig)
        repaint = TaskKey("repaint", "contig", contig)
        prepared = TaskKey("pedigree", step, contig)
        deps: tuple[TaskKey, ...] = (repaint, TaskKey("evidence", "contig", contig))
        if TaskKey("relatedness", "run") in graph.node(TaskKey("discovery", "contig", contig)).dependencies:
            deps += (TaskKey("relatedness", "run"),)
        graph = replace(graph, nodes=(*graph.nodes, Node(prepared, deps)))
        selected = (refit, repaint, prepared)
    elif step == "refit-priors":
        # 4.34: the run's site allele-loss fit, then every analysed contig's gain histogram under it, then the priors
        included_set = frozenset(graph.analysis.included)
        histograms = tuple(TaskKey("refit_histogram", "contig", c) for c in graph.contigs
                           if c in included_set)
        selected = (TaskKey("miss_fit", "run"), *histograms, TaskKey("refit_priors", "run"))
    else:
        stage = "pedigree" if step == "gather" else step.replace("-", "_")
        selected = (TaskKey(stage, "run"),)
    prerequisites = {key for node in selected for key in graph.node(node).dependencies} - set(selected)
    return graph, Cut(
        "pedigree." + step, selected, tuple(node.key for node in graph.nodes if node.key in prerequisites)
    )
