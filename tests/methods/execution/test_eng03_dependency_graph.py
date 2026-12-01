"""eng-03: the driver executes only declared dependencies (the model graph and its global barriers).

Spec (docs/methods/execution.md#eng-03): relatedness waits for all evidence; reconstruction needs its own contig's
evidence; pedigree needs relatedness and all painting; phase needs pedigree, painting and refit; refit may start
immediately after painting; downstream phase and recombination never feed back into upstream models. Expansion /
gather and critical-path scheduling add no scientific barriers; a keyed gather keeps its order independently of
completion (checked on real pools in test_eng21_process_tasks).
"""

import pytest

from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.stages.graph import build_graph, execution_options, workflow_cut

pytestmark = pytest.mark.method_unit("eng-03")

CONTIGS = ("c1", "c2", "c3")


def key(stage, contig="run", round_=""):
    return TaskKey(stage, "run" if contig == "run" else "contig", contig, round_)


@pytest.fixture(scope="module")
def graph():
    return build_graph(CONTIGS)


def test_relatedness_waits_for_every_contigs_evidence(graph):
    closure = set(graph.closure([key("relatedness")]))
    assert {key("evidence", c) for c in CONTIGS} <= closure
    # ... and for nothing per-contig downstream of evidence.
    assert not {k for k in closure if k.stage in {"discovery", "selection", "assembly", "painting", "refit"}}


@pytest.mark.parametrize("contig", CONTIGS)
def test_reconstruction_chain_needs_its_own_evidence_not_relatedness(graph, contig):
    # Without rate adoption no map consumer waits for relatedness; the chain reads its own contig's evidence.
    for stage, round_ in (("discovery", ""), ("selection", "initial"), ("selection", "l2"), ("assembly", "")):
        node = graph.node(key(stage, contig, round_))
        direct_evidence = {d for d in node.dependencies if d.stage == "evidence"}
        assert direct_evidence <= {key("evidence", contig)}
        assert key("relatedness") not in graph.closure([node.key])


def test_rate_adoption_makes_discovery_and_the_initial_selection_read_relatedness():
    adopted = build_graph(CONTIGS, adopt_rate=True)
    for node in (key("discovery", "c1"), key("selection", "c1", "initial")):
        assert key("relatedness") in adopted.node(node).dependencies
        assert key("relatedness") not in build_graph(CONTIGS).node(node).dependencies


def test_pedigree_needs_relatedness_and_every_painting(graph):
    closure = set(graph.closure([key("pedigree")]))
    assert key("relatedness") in closure
    assert {key("painting", c) for c in CONTIGS} <= closure
    assert {key("refit", c) for c in CONTIGS} <= closure


@pytest.mark.parametrize("contig", CONTIGS)
def test_phase_needs_pedigree_painting_and_its_refit(graph, contig):
    direct = set(graph.node(key("phase", contig)).dependencies)
    assert {key("pedigree"), key("painting", contig), key("refit", contig), key("evidence", contig)} <= direct
    # A contig's phase reads no other contig's painting directly.
    assert not {d for d in direct if d.stage == "painting" and d.scope != contig}


@pytest.mark.parametrize("contig", CONTIGS)
def test_refit_starts_after_painting_without_pedigree_or_relatedness(graph, contig):
    node = graph.node(key("refit", contig))
    assert key("painting", contig) in node.dependencies
    closure = set(graph.closure([node.key]))
    assert key("pedigree") not in closure and key("relatedness") not in closure
    assert not {k for k in closure if k.stage in {"phase", "recombination"}}


def test_phase_and_recombination_never_feed_back(graph):
    downstream = {"phase", "recombination"}
    for node in graph.nodes:
        if node.key.stage in downstream:
            continue
        assert not {k for k in graph.closure([node.key]) if k.stage in downstream}, node.key


def test_excluded_contigs_feed_relatedness_only():
    from haplotype_reconstruction.contracts.contigs import AnalysisContigs

    graph = build_graph(CONTIGS, analysis=AnalysisContigs(CONTIGS, ("c2",)))
    assert key("evidence", "c2") in graph.node(key("relatedness")).dependencies
    assert key("phase", "c2") not in {n.key for n in graph.nodes}
    assert key("painting", "c2") not in graph.closure([key("pedigree")])


def test_scheduling_options_add_no_model_edges(graph):
    # Priorities and chain plans are scheduling policy: the cut's nodes and the graph's edges are unchanged, and
    # every chain task is a node of the cut.
    cut = workflow_cut(graph, "run")
    options = execution_options(graph, cut, contig_costs={"c1": 5.0, "c2": 1.0, "c3": 0.0})
    assert set(options["priorities"]) == set(cut.nodes)
    chain_tasks = {k for chain in options["chains"] for k in chain.tasks}
    assert chain_tasks <= set(cut.nodes)
    assert {chain.affinity for chain in options["chains"]} == set(CONTIGS)
    assert build_graph(CONTIGS).edges == graph.edges


def test_negative_planning_cost_is_refused(graph):
    from haplotype_reconstruction.core.errors import SettingsError

    cut = workflow_cut(graph, "run")
    with pytest.raises(SettingsError, match="nonnegative"):
        execution_options(graph, cut, contig_costs={"c1": -1.0, "c2": 1.0, "c3": 1.0})
