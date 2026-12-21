"""All six decision rows across reporting, phase and machine-readable evidence."""

from dataclasses import replace

import numpy as np
import pedigree_pd_builders as builders
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.outputs.reports.pedigree import render
from haplotype_reconstruction.science.pedigree import budget, budget_release
from haplotype_reconstruction.stages.pedigree import records
from haplotype_reconstruction.stages.phase.boundaries import validate_parent_edges
from tests.support.pedigree import identical_evidence


@pytest.mark.method_unit("pd24", "pd25", "pd27")
def test_exact_partial_unresolved_and_zero_are_distinct_at_the_phase_boundary():
    low, long = builders.published_budget(), builders.published_budget(20.0)
    assert low.edges.identity == long.edges.identity
    validate_parent_edges(low.edges)
    assert_array_equal(low.calls.state, [0, -1, 2, 1, -1])
    assert_array_equal(low.calls.parents, [[-1, -1], [-1, -1], [1, 0], [0, -1], [-1, -1]])
    assert_array_equal(low.edges.children, [2, 2, 3, 4])
    assert_array_equal(low.edges.parents, [1, 0, 0, 1])
    assert_array_equal(low.edges.observed_parent_minimum, [0, 0, 2, 1, 1])
    assert_array_equal(low.edges.observed_parent_maximum, [0, 2, 2, 1, 2])
    assert_array_equal(builders.published_budget(reverse=True).edges.parents, [0, 1, 0, 1])
    tables = render(low.views, low.sample_ids)
    assert tables["budget_assessment"].Assertion.tolist() == ["zero", "unresolved", "pair", "single", "partial"]
    assert tables["budget_assessment"].EstimatedError.isna().tolist() == [False, True, False, False, False]
    assert tables["partial_relationships"].loc[4, "Parent1"] == "b"
    assert not tables["partial_relationships"].loc[4, "ExactConfigurationResolved"]
    assert low.views.candidate_sets[0].configuration_candidates == ((),)
    assert low.views.candidate_sets[4].configuration_candidates == ()


@pytest.mark.method_unit("pd27")
def test_no_prepared_bins_abstain_and_fitted_model_contents_bind_the_derivation():
    from haplotype_reconstruction.stages.pedigree import model_data

    arrays = budget_release.collect([[], []], 4)
    result = budget.predict(*arrays, model=model_data.models(), curves=model_data.tables())
    assert_array_equal(result.kind, [-1] * 4)
    assert_array_equal(result.edges, np.full((4, 2), -1))
    assert result.risks.shape == (4, 4)
    assert result.second_set.shape == (4, 4) and not np.any(result.second_set)
    assert result.set_risk.shape == (4,)
    ids = ("a", "b", "x", "y")
    deps = records.PedigreeDependencies("all", (("c", "p"),), (("c", "e"),), records.fitted_assets())
    parameters = builders.fast_parameters()
    one = records.expected(parameters, ids, ("c",), (), deps)
    other = records.expected(parameters, ids, ("c",), (), replace(deps, fitted_assets="other fitted curves"))
    assert one != other


@pytest.mark.method_unit("pd18")
def test_competing_paths_withdraw_only_the_implicated_edges_and_dependent_answers():
    from haplotype_reconstruction.science.pedigree.budget.graph_release import GENERATION_SCALE, withhold

    # A weak pair at 0 supports the direction of singleton 1, which in turn excludes a reverse edge at 2.
    # A weak individual edge at 3 is the reverse-direction exclusion at 4. Pair 5 is corroborated.
    labels = np.array([0, 2, 1, 3, 1, 0, -1, 1], np.int32)
    n = len(labels)
    edges = np.array([[1, 3], [2, -1], [-1, -1], [4, -1], [-1, -1], [4, 7], [-1, -1], [-1, -1]], np.int32)
    proposals = np.where((labels == 0)[:, None], edges, -1).astype(np.int32)
    features = np.zeros((n, 100))
    features[5, 36] = 8.0
    risk = np.ones((n, 4))
    called = np.flatnonzero(labels >= 0)
    risk[called, labels[called]] = budget.RELEASE_ERROR / 4
    before = risk.copy()
    exposure = (0.0, 2.0 * GENERATION_SCALE, 0.0, np.zeros(n))

    withhold(features, proposals, np.zeros((n, 2)), labels, edges, risk, budget.RELEASE_ERROR, exposure)

    assert_array_equal(labels, [-1, -1, -1, -1, -1, 0, -1, 1])
    assert_array_equal(edges[:5], np.full((5, 2), -1))
    assert_array_equal(edges[5], [4, 7])
    assert np.all(risk >= before - 1e-10)  # The adjustment is subtractive, allowing only negligible arithmetic noise.
    assert risk[0, 0] > budget.RELEASE_ERROR and risk[3, 3] > budget.RELEASE_ERROR
    assert risk[1, 2] < budget.RELEASE_ERROR and risk[2, 1] < budget.RELEASE_ERROR


@pytest.mark.method_unit("pd18", "pd20", "pd25", "pd27")
def test_second_parent_set_roundtrip_keeps_count_uncertainty_and_only_one_edge(tmp_path):
    import csv
    import json

    from haplotype_reconstruction.evaluation.evaluate import parent_counts_of
    from haplotype_reconstruction.outputs.reports.pedigree import write_pedigree
    from haplotype_reconstruction.stages.framework import load_product, publish_product
    from haplotype_reconstruction.stages.pedigree.codec import PedigreeAdapter
    from haplotype_reconstruction.store.container import CheckpointFile

    # z has the supported parent b. Either a or x can supply its other observed parent.
    result = builders.published_budget(second=(2, 0))
    ordinary = builders.published_budget()
    path = tmp_path / "run.ckpt"
    publish_product(CheckpointFile(path, kind="run"), records.PRODUCT, "with-set", result, PedigreeAdapter())
    saved = load_product(CheckpointFile(path, kind="run"), records.PRODUCT, "with-set", PedigreeAdapter())
    assert saved is not None
    (group,) = saved.second_parent_sets
    assert (group.sample, group.anchor, group.candidates) == (4, 1, (0, 2))
    assert group.set_risk == pytest.approx(budget.RELEASE_ERROR / 2)
    validate_parent_edges(saved.edges)
    assert saved.edges.identity == ordinary.edges.identity
    assert_array_equal(parent_counts_of(saved.edges, tuple(reversed(saved.sample_ids))), [1, 1, 2, 0, 0])
    assert_array_equal(saved.edges.parents[saved.edges.children == 4], [1])
    assert (saved.edges.observed_parent_minimum[4], saved.edges.observed_parent_maximum[4]) == (2, 2)
    assert saved.calls.state[4] == saved.complete.state[4] == -1
    assert_array_equal(saved.calls.parents[4], [-1, -1])
    row = saved.views.candidate_sets[4]
    assert row.parent1_candidates == (1,) and row.parent2_candidates == (0, 2)
    assert row.configuration_candidates == ((1, 0), (1, 2))
    assert not row.exact_configuration_resolved and row.final_state_call
    part = saved.views.partial_relationships[4]
    assert part.parent_state == 2 and part.parent1_supported and not part.parent2_supported
    assert not part.exact_configuration_resolved and (part.parent1, part.parent2) == (1, -1)
    state = saved.views.parent_state_calls[4]
    assert state.selected_parent_state == 2 and state.final_state_call and state.released_state_call

    write_pedigree(tmp_path, saved, input_ids=tuple(reversed(saved.sample_ids)))

    def rows(name):
        with (tmp_path / "pedigree" / (name + ".csv")).open(newline="") as handle:
            return list(csv.DictReader(handle))

    members = rows("second_parent_sets")
    assert [(m["sample"], m["anchor"], m["candidate"]) for m in members] == [("z", "b", "a"), ("z", "b", "x")]
    assert all(m["set_size"] == "2" and float(m["set_risk"]) == pytest.approx(group.set_risk) for m in members)
    answer = rows("budget_assessment")[0]
    assert answer["sample"] == "z" and answer["assertion"] == "second_set"
    assert answer["set_size"] == "2" and float(answer["estimated_error"]) == pytest.approx(group.set_risk)
    assert float(answer["partial_risk"]) < float(answer["set_risk"])
    assert rows("relationships")[0]["parent_state"] == "unresolved"
    partial = rows("partial_relationships")[0]
    assert partial["parent1"] == "b" and not partial["parent2"]
    assert partial["observed_parent_count_minimum"] == "2" and partial["observed_parent_count_maximum"] == "2"
    configs = [
        json.loads(m["value"])
        for m in rows("cell_items")
        if m["sample"] == "z" and m["column"] == "configuration_candidates"
    ]
    assert configs == [["b", "a"], ["b", "x"]]


@pytest.mark.method_unit("pd18", "pd20")
def test_second_parent_candidates_must_be_individually_graph_compatible():
    from haplotype_reconstruction.science.pedigree.budget import parameters, second_set

    # Child 1 (anchor 0) is the parent of 2 and grandparent of 3. Neither descendant can enter 1's second-parent set.
    n, b = 7, 20
    ends = np.array([b], dtype=np.int64)
    raw = np.empty((n, b, 2), dtype=np.int16)
    raw[0, :] = [0, 1]  # anchor of 1 and parent of pair 6
    raw[1, :] = [0, 2]  # partial target needing allele 2
    raw[2, :] = [2, 3]  # child of 1 — matches allele 2, must be excluded as descendant!
    raw[3, :] = [2, 4]  # grandchild of 1 — matches allele 2, must be excluded as descendant!
    raw[4, :] = [2, 5]  # valid candidate 1
    raw[5, :] = [2, 6]  # valid candidate 2
    raw[6, :] = [0, 7]  # corroborated pair child of (0, 5) so pairs > 0
    d = np.zeros((n, n, 9), dtype=np.float64)
    d[:, :, parameters.D_KNOWN] = b
    np.fill_diagonal(d[:, :, parameters.D_KNOWN], 0)
    x = np.zeros((n, parameters.X_WIDTH))
    x[:, parameters.X_SINGLE_DONOR] = -1.0
    p_prop = np.full((n, 2), -1, dtype=np.int32)
    p_prop[6] = [0, 5]
    kind = np.array([1, 3, 3, 3, -1, -1, 0], dtype=np.int32)
    edges = np.array([[-1, -1], [0, -1], [1, -1], [2, -1], [-1, -1], [-1, -1], [0, 5]], dtype=np.int32)
    members, _ = second_set.propose(
        x, p_prop, d, b, raw, ends, identical_evidence(raw), kind, edges, (0.0, 0.0, 0.0, np.zeros(n)),
    )
    assert not members[1, 1] and not members[1, 2] and not members[1, 3]
    assert members[1, 4] and members[1, 5]
