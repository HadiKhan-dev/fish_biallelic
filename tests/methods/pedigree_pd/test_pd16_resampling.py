"""PD16: unit bootstrap and LOBO resampling (draw all unit bootstrap multiplicities from the named fixed stream, coalesce
lexicographically, schedule LOBO fits first then bootstrap fits by stable descending sparsity order, accumulate integer
counts with multiplicities so scheduling/batching/order cannot change support; missing results raise)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.random import bootstrap_multiplicities
from haplotype_reconstruction.science.pedigree import resampling, selection
from haplotype_reconstruction.stages.pedigree.execution import RESAMPLING_BATCH_WORK, fit_batches

pytestmark = pytest.mark.method_unit("pd16")


def test_plan_draws_coalesces_and_orders_loco_then_sparsity():
    h, replicates, seed = 8, 60, 20260725
    params = builders.fast_parameters(
        resampling=replace(builders.fast_parameters().resampling, bootstrap_replicates=replicates, bootstrap_seed=seed)
    )
    scores = builders.pedigree_scores(parents={2: (0, 1)}, n=4, units=h, unit_morgans=2.0, parameters=params)
    inputs = builders.fit_inputs(scores, params)

    planned = resampling.plan(inputs, params, cpus=1)
    expected_mult = bootstrap_multiplicities(h, replicates, seed)
    np.testing.assert_array_equal(planned.multiplicities, expected_mult)
    assert planned.multiplicities.shape == (replicates, h)
    np.testing.assert_array_equal(planned.multiplicities.sum(axis=1), np.full(replicates, float(h)))

    # First H tasks are LOBO in unit index order 0..H-1.
    loco_tasks = planned.tasks[:h]
    boot_tasks = planned.tasks[h:]
    assert all(task[0] for task in loco_tasks)
    assert [int(task[1][0, 0]) for task in loco_tasks] == list(range(h))
    assert all(int(task[2].sum()) == 1 for task in loco_tasks)

    # Remaining bootstrap vectors are the coalesced unique vectors in stable descending zero-count order.
    assert len(boot_tasks) >= 1 and all(not task[0] for task in boot_tasks)
    distinct, draws = np.unique(expected_mult, axis=0, return_counts=True)
    order = np.argsort(-np.count_nonzero(distinct == 0.0, axis=1), kind="stable")
    boot_weights = np.vstack([task[1] for task in boot_tasks])
    boot_draws = np.concatenate([task[2] for task in boot_tasks])
    np.testing.assert_array_equal(boot_weights, distinct[order])
    np.testing.assert_array_equal(boot_draws, draws[order])
    assert int(boot_draws.sum()) == replicates


def test_plan_with_single_unit_schedules_no_loco_tasks():
    params = builders.fast_parameters()
    scores = builders.pedigree_scores(parents={2: (0, 1)}, n=4, units=1, unit_morgans=14.0, parameters=params)
    inputs = builders.fit_inputs(scores, params)
    planned = resampling.plan(inputs, params, cpus=1)
    assert all(not task[0] for task in planned.tasks)
    assert sum(int(task[2].sum()) for task in planned.tasks) == params.resampling.bootstrap_replicates


def test_combine_is_invariant_to_task_order_and_task_splitting(rng):
    params = builders.fast_parameters(
        resampling=replace(builders.fast_parameters().resampling, bootstrap_replicates=25)
    )
    scores = builders.pedigree_scores(parents={2: (0, 1)}, n=4, units=6, unit_morgans=2.5, parameters=params)
    inputs = builders.fit_inputs(scores, params)
    planned = resampling.plan(inputs, params, cpus=1)

    forward_results = [resampling.evaluate_task(inputs, task) for task in planned.tasks]
    ref = resampling.combine(inputs, planned, forward_results)

    # Shuffled result order produces exact integer identity.
    perm = rng.permutation(len(forward_results))
    shuffled = resampling.combine(inputs, planned, [forward_results[i] for i in perm])
    for attr in ("local_configuration", "graph_configuration", "local_state"):
        np.testing.assert_array_equal(getattr(ref.bootstrap, attr), getattr(shuffled.bootstrap, attr))
        np.testing.assert_array_equal(getattr(ref.loco, attr), getattr(shuffled.loco, attr))
    np.testing.assert_array_equal(ref.bootstrap.local_parent.values, shuffled.bootstrap.local_parent.values)
    np.testing.assert_array_equal(ref.bootstrap.graph_parent.values, shuffled.bootstrap.graph_parent.values)
    np.testing.assert_array_equal(ref.loco.local_parent.values, shuffled.loco.local_parent.values)
    np.testing.assert_array_equal(ref.loco.graph_parent.values, shuffled.loco.graph_parent.values)
    assert ref.bootstrap.fits == shuffled.bootstrap.fits == 25
    assert ref.loco.fits == shuffled.loco.fits == 6

    # Splitting the coalesced bootstrap chunk into one-vector tasks yields identical integer counts.
    split_tasks = []
    for is_loco, weights, draws, cfg in planned.tasks:
        if is_loco or len(weights) == 1:
            split_tasks.append((is_loco, weights, draws, cfg))
        else:
            for i in range(len(weights)):
                split_tasks.append((False, np.ascontiguousarray(weights[i : i + 1]),
                                    np.ascontiguousarray(draws[i : i + 1]), cfg))
    split_plan = replace(planned, tasks=tuple(split_tasks))
    split_res = resampling.combine(inputs, split_plan, [resampling.evaluate_task(inputs, t) for t in split_tasks])
    np.testing.assert_array_equal(ref.bootstrap.local_configuration, split_res.bootstrap.local_configuration)
    np.testing.assert_array_equal(ref.bootstrap.local_state, split_res.bootstrap.local_state)
    np.testing.assert_array_equal(ref.bootstrap.local_parent.values, split_res.bootstrap.local_parent.values)


def test_combine_conservation_and_refusal_on_missing_results(family_decision, family_parameters):
    res = family_decision.resampling
    h = len(family_decision.scores.contigs)
    assert res.bootstrap.fits == family_parameters.resampling.bootstrap_replicates
    assert res.loco.fits == h
    for counts in (res.bootstrap, res.loco):
        assert np.all(counts.local_state.sum(axis=1) <= counts.fits)
        assert np.all(counts.local_configuration <= counts.fits)
        assert np.all(counts.graph_configuration <= counts.fits)
        assert np.all(counts.local_parent.values <= counts.fits)
        assert np.all(counts.graph_parent.values <= counts.fits)

    inputs = family_decision.inputs
    planned = resampling.plan(inputs, family_parameters, cpus=1)
    # Dropping one task result must raise InvariantError.
    one_result = resampling.evaluate_task(inputs, planned.tasks[0])
    with pytest.raises(InvariantError, match="planned tasks"):
        resampling.combine(inputs, planned, [one_result])


def test_lobo_omission_shortcut_matches_direct_zero_weight_fit():
    """LOBO subtracts the omitted unit from pre-computed totals: exposure mask, orientation and selections match
    a direct weighted refit with 0 on the omitted unit and 1 on all others."""
    params = builders.fast_parameters()
    h = 5
    scores = builders.pedigree_scores(parents={2: (0, 1)}, n=4, units=h, unit_morgans=3.0, parameters=params)
    # Vary unit scores slightly so omitting each unit changes totals nontrivially.
    scale = np.linspace(0.8, 1.2, h)[:, None]
    scores = builders.with_unit_values(scores, zero=scores.zero * scale, one=scores.one * scale, two=scores.two * scale)
    inputs = builders.fit_inputs(scores, params)

    for omitted in range(h):
        weights = np.ones(h, dtype=np.float64)
        weights[omitted] = 0.0
        gate_lobo = selection.testable(np.empty(0), inputs, params.exposure, omitted=omitted)
        gate_direct = selection.testable(weights, inputs, params.exposure)
        np.testing.assert_array_equal(gate_lobo, gate_direct)

        chosen_lobo, orient_lobo, _ = selection.fit(np.empty(0), inputs, params, omitted=omitted)
        chosen_direct, orient_direct, _ = selection.fit(weights, inputs, params)
        # Subtraction from full totals vs ordered_sum over H-1 units differs only at last-bit rounding.
        np.testing.assert_allclose(orient_lobo.order_probability, orient_direct.order_probability, rtol=1e-9, atol=1e-10)

        np.testing.assert_array_equal(chosen_lobo.local_state, chosen_direct.local_state)
        np.testing.assert_array_equal(chosen_lobo.local_row, chosen_direct.local_row)
        np.testing.assert_array_equal(chosen_lobo.graph_row, chosen_direct.graph_row)


@pytest.mark.parametrize("worker_count, alternatives", [(1, 200), (4, 500), (8, 50_000), (2, RESAMPLING_BATCH_WORK + 1)])
def test_fit_batches_preserve_task_order_and_respect_cost_ceiling(worker_count, alternatives):
    params = builders.fast_parameters()
    dummy_tasks = tuple(
        (i < 5, np.ones((1 if i < 5 else 2, 5), dtype=np.float64), np.ones(1 if i < 5 else 2, dtype=np.int64), params)
        for i in range(15)
    )
    planned = resampling.ResamplingPlan(np.ones((20, 5)), dummy_tasks, worker_count)
    batches = fit_batches(planned, alternatives)

    flattened = tuple(task for batch in batches for task in batch)
    assert flattened == dummy_tasks
    costs = [max(1, alternatives) * len(t[1]) for t in dummy_tasks]
    target = min(RESAMPLING_BATCH_WORK, max(1, (sum(costs) + worker_count * 2 - 1) // (worker_count * 2)))
    for batch in batches:
        batch_cost = sum(max(1, alternatives) * len(t[1]) for t in batch)
        if len(batch) > 1:
            assert batch_cost <= target
