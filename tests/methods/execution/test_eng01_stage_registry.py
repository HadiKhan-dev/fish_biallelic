"""eng-01: the stage registry and pipeline order are graph data.

Spec (docs/methods/execution.md#eng-01): stages, record dependencies and legal command cuts are graph data; registry
order is a naming convention, not execution order; unknown stage names are rejected before scheduling; the generic
graph engine contains no hard-coded scientific imports. Cost: O(C) graph nodes per fixed stage set.
"""

import pkgutil

import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.engine.graph import (
    RecordKey,
    ResourceRequest,
    ResultRef,
    Task,
    TaskKey,
    dependency_order,
)
from haplotype_reconstruction.stages.catalog import STAGES
from haplotype_reconstruction.stages.graph import build_graph, workflow_cut
from haplotype_reconstruction.store.identity import dependency_closure

pytestmark = pytest.mark.method_unit("eng-01")


def _noop(*args, **kwargs):
    return None


def _diamond():
    """a -> (b, c) -> d, declared in a scrambled order."""
    a, b, c, d = (TaskKey("s", name) for name in "abcd")
    return [
        Task(d, _noop, depends_on=(b, c)),
        Task(b, _noop, depends_on=(a,)),
        Task(a, _noop),
        Task(c, _noop, depends_on=(a,)),
    ]


def _is_topological(order, tasks):
    position = {key: i for i, key in enumerate(order)}
    return all(position[dep] < position[t.key] for t in tasks for dep in t.depends_on)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_order_is_a_function_of_dependencies_not_declaration_order(seed):
    import numpy as np

    tasks = _diamond()
    permuted = [tasks[i] for i in np.random.default_rng(seed).permutation(len(tasks))]
    reference = dependency_order(tasks)
    assert dependency_order(permuted) == reference
    assert _is_topological(reference, tasks)
    assert set(reference) == {t.key for t in tasks}


def test_registry_order_is_not_execution_order():
    # The graph orders model nodes by dependency only: declaring them in reverse gives the same execution order,
    # and the order differs from the catalogue's naming order wherever dependencies require it.
    graph = build_graph(["c1", "c2"])
    keys = [node.key for node in graph.nodes]
    tasks = [Task(node.key, _noop, depends_on=node.dependencies) for node in graph.nodes]
    order = dependency_order(tasks)
    assert dependency_order(list(reversed(tasks))) == order
    assert _is_topological(order, tasks)
    assert set(order) == set(keys)
    # Every graph stage is a catalogue stage (the registry names them), whatever their positions there.
    assert {key.stage for key in keys} <= set(STAGES)


def test_missing_dependency_is_refused():
    with pytest.raises(SettingsError, match="unknown dependencies"):
        dependency_order([Task(TaskKey("s", "a"), _noop, depends_on=(TaskKey("s", "ghost"),))])


def test_cycle_is_refused():
    a, b = TaskKey("s", "a"), TaskKey("s", "b")
    with pytest.raises(SettingsError, match="cycle"):
        dependency_order([Task(a, _noop, depends_on=(b,)), Task(b, _noop, depends_on=(a,))])


def test_duplicate_keys_and_duplicate_writers_are_refused():
    a = TaskKey("s", "a")
    with pytest.raises(SettingsError, match="unique"):
        dependency_order([Task(a, _noop), Task(a, _noop)])
    output = RecordKey("run", "product")
    with pytest.raises(SettingsError, match="multiple writers"):
        dependency_order([Task(a, _noop, outputs=(output,)), Task(TaskKey("s", "b"), _noop, outputs=(output,))])


def test_undeclared_result_reference_is_refused():
    a, b = TaskKey("s", "a"), TaskKey("s", "b")
    with pytest.raises(SettingsError, match="not declared dependencies"):
        dependency_order([Task(a, _noop), Task(b, _noop, args=(ResultRef(a),))])
    # Declared, the same reference is accepted, including inside nested containers.
    order = dependency_order([Task(a, _noop), Task(b, _noop, args=({"x": [ResultRef(a)]},), depends_on=(a,))])
    assert order == (a, b)


@pytest.mark.parametrize(
    "request_", [ResourceRequest(0, 1), ResourceRequest(2, 1), ResourceRequest(1, 1, width=0), ResourceRequest(cost=-1.0)]
)
def test_invalid_resource_declarations_are_refused(request_):
    with pytest.raises(SettingsError):
        dependency_order([Task(TaskKey("s", "a"), _noop, resources=request_)])


@pytest.mark.parametrize("step", ["discover", "assemble", "", "pedigrees"])
def test_unknown_workflow_step_is_refused_before_scheduling(step):
    with pytest.raises(SettingsError, match="unknown workflow step"):
        workflow_cut(build_graph(["c1"]), step)


def test_unknown_model_node_is_refused():
    graph = build_graph(["c1"])
    with pytest.raises(SettingsError, match="unknown model node"):
        graph.node(TaskKey("no_such_stage", "run"))
    with pytest.raises(SettingsError, match="unknown model node"):
        graph.closure([TaskKey("discovery", "contig", "c9")])


def test_graph_engine_imports_no_science():
    # The generic engine's static import closure reaches core and store only: no science, stage or interface code.
    import haplotype_reconstruction.engine as engine

    roots = ["haplotype_reconstruction.engine." + module.name for module in pkgutil.iter_modules(engine.__path__)]
    closure = dependency_closure(roots)
    leaked = [m for m in closure if m.split(".")[1:2] in (["science"], ["stages"], ["interface"], ["simulation"], ["evaluation"])]
    assert leaked == []
    assert "haplotype_reconstruction.engine.scheduler" in closure


def test_node_count_is_linear_in_contigs():
    # O(C) graph nodes per fixed stage set: equal increments per added contig (K-free, C up to 30 here).
    counts = {n: len(build_graph([f"c{i}" for i in range(n)]).nodes) for n in (1, 2, 3, 10, 30)}
    per_contig = counts[2] - counts[1]
    assert per_contig > 0
    assert all(counts[n] == counts[1] + (n - 1) * per_contig for n in counts)


@pytest.mark.parametrize("contigs", [["c1", "c1"], ["run"], ["c1", "run"]])
def test_contig_identifiers_must_be_unique_and_not_run(contigs):
    with pytest.raises(SettingsError, match="unique"):
        build_graph(contigs)
