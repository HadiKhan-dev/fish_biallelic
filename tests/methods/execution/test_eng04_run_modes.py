"""eng-04: run, workflow steps, stop points, serial mode and contig limits are cuts of one graph.

Spec (docs/methods/execution.md#eng-04): serial visits contigs in bound order; a contig limit counts pending
contigs and stops cleanly (also when zero are selected); workflow scatter commands consume checked prerequisites
after init; explicit workflow steps define scatter and gather boundaries; serial mode changes concurrency only.
"""

import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.engine.graph import Task, TaskKey
from haplotype_reconstruction.stages.graph import bind_tasks, build_graph, workflow_cut

pytestmark = pytest.mark.method_unit("eng-04")

CONTIGS = ("c3", "c1", "c2")  # bound order deliberately not sorted


def key(stage, contig="run", round_=""):
    return TaskKey(stage, "run" if contig == "run" else "contig", contig, round_)


@pytest.fixture(scope="module")
def graph():
    return build_graph(CONTIGS)


def _stages(cut):
    return {k.stage for k in cut.nodes}


def test_full_run_selects_every_node(graph):
    cut = workflow_cut(graph, "run")
    assert set(cut.nodes) == {n.key for n in graph.nodes}
    assert cut.prerequisites == () and not cut.clean_stop and cut.serial_order == ()


def test_serial_changes_concurrency_only(graph):
    plain, serial = workflow_cut(graph, "run"), workflow_cut(graph, "run", serial=True)
    assert serial.nodes == plain.nodes and serial.prerequisites == plain.prerequisites
    assert serial.serial_order == CONTIGS  # bound order, not sorted


def test_stop_after_relatedness(graph):
    cut = workflow_cut(graph, "run", stop_after="relatedness")
    assert key("relatedness") in cut.nodes and cut.clean_stop
    assert {key("evidence", c) for c in CONTIGS} <= set(cut.nodes)
    assert not _stages(cut) & {"discovery", "selection", "assembly", "painting", "pedigree", "phase"}


def test_stop_after_discovery(graph):
    cut = workflow_cut(graph, "run", stop_after="discovery")
    assert {key("discovery", c) for c in CONTIGS} <= set(cut.nodes) and cut.clean_stop
    assert not _stages(cut) & {"selection", "assembly", "painting", "pedigree", "phase"}


def test_stop_after_painting_reaches_every_painting_and_no_pedigree(graph):
    cut = workflow_cut(graph, "run", stop_after="painting")
    assert {key("painting", c) for c in CONTIGS} <= set(cut.nodes)
    assert not _stages(cut) & {"pedigree", "phase", "recombination"}


@pytest.mark.parametrize("stop", ["assembly", "pedigree", "phase", "evidence"])
def test_unsupported_stop_point_is_refused(graph, stop):
    with pytest.raises(SettingsError, match="unsupported stop point"):
        workflow_cut(graph, "run", stop_after=stop)


@pytest.mark.parametrize(
    "painted,limit,expected",
    [((), 2, ("c3", "c1")), (("c3",), 2, ("c1", "c2")), (("c3", "c1", "c2"), 2, ()), ((), 0, ()), (("c1",), 5, ("c3", "c2"))],
)
def test_contig_limit_counts_pending_contigs_in_bound_order(graph, painted, limit, expected):
    cut = workflow_cut(graph, "run", max_contigs=limit, painted=painted)
    assert cut.clean_stop
    assert cut.serial_order == expected  # a limit implies serial, in bound order
    painted_scopes = {k.scope for k in cut.nodes if k.stage == "painting"}
    assert painted_scopes == set(expected)
    assert not _stages(cut) & {"pedigree", "phase"}


@pytest.mark.parametrize("step,limit", [("run", -1), ("reconstruct", 1)])
def test_contig_limit_is_a_nonnegative_run_option(graph, step, limit):
    with pytest.raises(SettingsError, match="max_contigs"):
        workflow_cut(graph, step, contig="c1", max_contigs=limit) if step != "run" else workflow_cut(
            graph, step, max_contigs=limit
        )


@pytest.mark.parametrize("step", ["evidence", "reconstruct", "phase"])
def test_scatter_steps_require_one_contig(graph, step):
    with pytest.raises(SettingsError, match="requires one contig"):
        workflow_cut(graph, step)


def test_unknown_contig_is_refused(graph):
    with pytest.raises(SettingsError, match="unknown contigs"):
        workflow_cut(graph, "evidence", contig="c9")


def test_refit_priors_step_fits_the_site_alt_loss_rates_before_every_histogram(graph):
    """4.34: the run's site ALT-loss fit, then every analysed contig's histogram under it, then the class priors."""
    from haplotype_reconstruction.stages.graph import pedigree_scatter_cut

    _, cut = pedigree_scatter_cut(graph, "refit-priors", None)
    assert cut.nodes == (key("miss_fit"), *(key("refit_histogram", c) for c in CONTIGS), key("refit_priors"))
    assert set(cut.prerequisites) >= {key("miss_profile", c) for c in CONTIGS}
    assert key("miss_fit") in graph.node(key("refit", CONTIGS[0])).dependencies


def test_scatter_step_selects_only_its_contig_and_lists_prerequisites(graph):
    cut = workflow_cut(graph, "reconstruct", contig="c1")
    assert {k.scope for k in cut.nodes} == {"c1"}
    # Before the run calibration a reconstruction stops at the final assembly; its prerequisites are the
    # identity-checked upstream products it consumes, never recomputed by the step.
    assert "painting" not in _stages(cut) and "assembly" in _stages(cut)
    assert key("evidence", "c1") in cut.prerequisites and key("observation") in cut.prerequisites
    calibrated = workflow_cut(graph, "reconstruct", contig="c1", calibrated=True)
    # after its painting the contig's site ALT-loss profile; the refit's histogram follows the run's ALT-loss fit, in
    # the run-wide pedigree step (4.34)
    assert {"painting", "miss_profile"} <= _stages(calibrated)
    assert "refit_histogram" not in _stages(calibrated)
    assert key("calibration") in calibrated.prerequisites


def test_gather_steps_are_run_scope(graph):
    relatedness = workflow_cut(graph, "relatedness")
    assert key("relatedness") in relatedness.nodes
    assert {key("evidence", c) for c in CONTIGS} <= set(relatedness.prerequisites)


def test_workflow_cut_consumes_published_prerequisites_only(graph):
    cut = workflow_cut(graph, "reconstruct", contig="c1")

    def action(task_key):
        return Task(task_key, _noop)

    actions = {k: action(k) for k in cut.nodes}
    with pytest.raises(SettingsError, match="prerequisites are not published"):
        bind_tasks(graph, cut, actions, completed={})
    completed = {k: object() for k in cut.prerequisites}
    tasks = bind_tasks(graph, cut, actions, completed=completed)
    assert {t.key for t in tasks} == set(cut.nodes)
    # Bound tasks carry the model dependencies of their node.
    for task in tasks:
        assert set(graph.node(task.key).dependencies) <= set(task.depends_on)


def test_a_missing_or_mismatched_stage_action_is_refused(graph):
    cut = workflow_cut(graph, "relatedness")
    completed = {k: object() for k in cut.prerequisites}
    with pytest.raises(SettingsError, match="no stage action"):
        bind_tasks(graph, cut, {}, completed=completed)
    wrong = {k: Task(TaskKey("other", "run"), _noop) for k in cut.nodes}
    with pytest.raises(SettingsError, match="does not match"):
        bind_tasks(graph, cut, wrong, completed=completed)


def _noop(*args, **kwargs):
    return None
