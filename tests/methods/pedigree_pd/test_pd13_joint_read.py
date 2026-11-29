"""PD13: the joint read (local choices that form a DAG are the fit's pedigree; children on a cycle take their marginal
state and identity among the configurations the fit's consensus birth order allows, equal ranks in the run's index
convention, repeated until acyclic; restricted children are reported)."""

import math

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import M0, M1
from haplotype_reconstruction.science.pedigree import graph, selection

pytestmark = pytest.mark.method_unit("pd13")

N = 4


def _scores(alt, values):
    scores = np.full(len(alt.rows), -50.0)
    for c in range(N):
        scores[builders.row_of(alt, c)] = 0.0
    for (child, parents), value in values.items():
        scores[builders.row_of(alt, child, parents)] = value
    return scores


def _select(alt, scores, rank, reverse=False):
    parameters = builders.fast_parameters(reverse_conventions=reverse)
    return selection.select(builders.order_fit(scores, rank=rank), alt, parameters.selection.state_priors,
                            builders.neutral_orientation(N), parameters)


def test_acyclic_local_choices_are_the_pedigree():
    alt = builders.small_alternatives(N)
    scores = _scores(alt, {(2, (0, 1)): 20.0, (3, (2,)): 20.0})
    chosen = _select(alt, scores, rank=np.array([0.0, 1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(chosen.graph_row, chosen.local_row)
    assert not chosen.order_restricted.any() and not chosen.direction_resolved.any()


def test_a_two_cycle_is_restricted_to_the_consensus_order():
    """Children 0 and 1 each name the other (posterior near one half each way); the consensus order puts 2 first,
    then 0, then 1: child 1 keeps parent 0, child 0 takes its best configuration whose parents precede it (parent 2),
    and both are reported as restricted."""
    alt = builders.small_alternatives(N)
    scores = _scores(alt, {(0, (1,)): 12.0, (0, (2,)): 9.0, (1, (0,)): 12.0})
    rank = np.array([1.0, 2.0, 0.0, 3.0])
    chosen = _select(alt, scores, rank)
    assert chosen.local_row[0] == builders.row_of(alt, 0, (1,))
    assert chosen.local_row[1] == builders.row_of(alt, 1, (0,))
    assert chosen.graph_row[0] == builders.row_of(alt, 0, (2,))
    assert chosen.graph_row[1] == builders.row_of(alt, 1, (0,))
    assert chosen.order_restricted.tolist() == [True, True, False, False]
    # the joint read displaced child 0's local choice by a configuration naming a parent
    assert chosen.direction_resolved.tolist() == [True, False, False, False]
    assert graph.is_acyclic({c: int(r) for c, r in enumerate(chosen.graph_row) if r >= 0}, alt.rows, N)


def test_restriction_reselects_the_state_too():
    """With no allowed parent of the same state, the restricted child's marginal state falls back to M0."""
    alt = builders.small_alternatives(N)
    scores = _scores(alt, {(0, (1,)): 12.0, (1, (0,)): 12.0})
    chosen = _select(alt, scores, rank=np.array([1.0, 0.0, 2.0, 3.0]))  # 1 before 0
    assert alt.states[chosen.graph_row[0]] == M1 and chosen.graph_row[0] == builders.row_of(alt, 0, (1,))
    assert alt.states[chosen.graph_row[1]] == M0
    assert not chosen.direction_resolved.any()  # an M0 displacement is not a resolved direction


@pytest.mark.parametrize("reverse, allowed", [(False, "1<-0"), (True, "0<-1")])
def test_equal_ranks_follow_the_run_index_convention(reverse, allowed):
    alt = builders.small_alternatives(N)
    rows = alt.rows
    constrained = (rows[:, 1] >= 0) | (rows[:, 2] >= 0)
    ok = selection.order_consistent(rows, constrained, np.array([0.5, 0.5, 0.0, 1.0]), reverse=reverse)
    one_from_zero, zero_from_one = builders.row_of(alt, 1, (0,)), builders.row_of(alt, 0, (1,))
    assert ok[one_from_zero] == (allowed == "1<-0")
    assert ok[zero_from_one] == (allowed == "0<-1")
    assert ok[~constrained].all()  # M0 rows are always allowed


@pytest.mark.parametrize("seed", range(8))
def test_the_joint_read_is_always_acyclic(seed):
    """Random configuration posteriors and consensus orders: whatever cycles the local choices form, the joint read is
    a DAG, and every child it changed is on a cycle of the local choices."""
    rng = np.random.default_rng(1300 + seed)
    n = 6
    alt = builders.small_alternatives(n)
    scores = rng.normal(scale=6.0, size=len(alt.rows))
    rank = rng.permutation(n).astype(float)
    parameters = builders.fast_parameters()
    chosen = selection.select(builders.order_fit(scores, rank=rank), alt, parameters.selection.state_priors,
                              builders.neutral_orientation(n), parameters)
    graph_rows = {c: int(r) for c, r in enumerate(chosen.graph_row) if r >= 0}
    assert graph.is_acyclic(graph_rows, alt.rows, n)
    local_rows = {c: int(r) for c, r in enumerate(chosen.local_row) if r >= 0}
    on_cycle = graph.cycle_members(local_rows, alt.rows, n)
    changed = {c for c in range(n) if chosen.graph_row[c] != chosen.local_row[c]}
    assert changed <= set(np.flatnonzero(chosen.order_restricted).tolist())
    assert on_cycle <= set(np.flatnonzero(chosen.order_restricted).tolist())


def test_cycle_members_are_the_strongly_connected_children():
    rows = np.array([[0, 1, -1], [1, 2, -1], [2, 0, -1], [3, 0, -1], [4, -1, -1]])
    selected = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    assert graph.cycle_members(selected, rows, 5) == frozenset({0, 1, 2})
    assert not graph.is_acyclic(selected, rows, 5)
    assert graph.is_acyclic({3: 3, 4: 4}, rows, 5)
