"""eng-05: the per-contig reconstruction unit (contig_work).

Spec (docs/methods/execution.md#eng-05): one contig-affine founder evidence view is carried through selection
rounds, context assemblies and final assembly; final assembly consumes L2 and releases the view before painting,
whose own capability reads all-sample evidence; reports consume published results. At unit level this is the
graph's contig chain: its affinity, its round order and the stages outside it. (The release of the private
workspace itself is a property of a real run; see RESULT.md.)
"""

import pytest

from haplotype_reconstruction.engine.graph import Task, TaskKey
from haplotype_reconstruction.stages.graph import (
    UNPINNED_STAGES,
    bind_tasks,
    build_graph,
    execution_options,
    workflow_cut,
)

pytestmark = pytest.mark.method_unit("eng-05")

CONTIGS = ("c1", "c2")


def key(stage, contig="run", round_=""):
    return TaskKey(stage, "run" if contig == "run" else "contig", contig, round_)


def _noop(*args, **kwargs):
    return None


@pytest.fixture(scope="module")
def bound():
    graph = build_graph(CONTIGS)
    cut = workflow_cut(graph, "run")
    tasks = bind_tasks(graph, cut, {k: Task(k, _noop) for k in cut.nodes})
    return graph, cut, {t.key: t for t in tasks}


def test_contig_chain_rounds_are_ordered(bound):
    graph = bound[0]
    for c in CONTIGS:
        chain = [
            key("discovery", c),
            key("selection", c, "initial"),
            key("assembly", c, "context.l1"),
            key("selection", c, "l1"),
            key("assembly", c, "context.l2"),
            key("selection", c, "l2"),
            key("assembly", c),
            key("painting", c),
        ]
        for earlier, later in zip(chain, chain[1:], strict=False):
            assert earlier in graph.node(later).dependencies, (earlier, later)


def test_contig_tasks_share_their_contig_affinity(bound):
    tasks = bound[2]
    for task_key, task in tasks.items():
        if task_key.scope == "run":
            assert task.affinity is None, task_key
        elif task_key.stage in UNPINNED_STAGES:
            assert task.affinity is None, task_key  # published-record consumers run on any free worker
        else:
            assert task.affinity == task_key.scope, task_key


def test_reports_and_calibration_fits_are_not_pinned():
    assert {"report", "recombination", "export", "calibration_divisor"} <= UNPINNED_STAGES


def test_chain_plans_cover_the_reconstruction_view_and_exclude_painting(bound):
    graph, cut, _ = bound
    chains = {chain.affinity: chain for chain in execution_options(graph, cut)["chains"]}
    assert set(chains) == set(CONTIGS)
    for c, chain in chains.items():
        stages = {k.stage for k in chain.tasks}
        assert {"discovery", "selection", "assembly"} <= stages
        # Painting reads all-sample evidence through its own capability, after the view is released.
        assert not stages & {"painting", "refit", "refit_histogram", "contamination_cells"}
        assert {k.scope for k in chain.tasks} == {c}


def test_painting_reads_evidence_and_the_final_assembly(bound):
    graph = bound[0]
    for c in CONTIGS:
        dependencies = set(graph.node(key("painting", c)).dependencies)
        assert {key("assembly", c), key("evidence", c), key("calibration")} <= dependencies
        assert not {d for d in dependencies if d.stage == "selection"}
