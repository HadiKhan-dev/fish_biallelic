"""OU24: random-cohort pedigree, backcrosses and observation selection (docs/methods/simulation.md#ou24).

The structure comes from a Mersenne Twister seeded by the master stream's first draw; backcross-eligible cohorts
consume one probability draw per child; observation uses its own stream after the whole pedigree exists; contigs
share the structure and scheduling cannot change any data.
"""

import random

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.core.random import stream
from haplotype_reconstruction.simulation.design import SimulationDesign, observed_indices
from tests.methods.simulation._builders import plan

pytestmark = pytest.mark.method_unit("ou24")


def _reference_structure(seed, cohorts, founders, backcross_fraction=0.0, backcross_start=3):
    """The documented structure: MT seeded by master.integers(0, 2**31); per child, a backcross-eligible cohort draws
    random() < f (then a previous-cohort member and one of its actual parents, in that order), else two distinct
    previous-cohort members by sample(range(n), 2)."""
    structure = random.Random(int(np.random.default_rng(seed).integers(0, 2**31)))
    parent_ids = [f"Founder_{i}" for i in range(founders)]
    parents_of, rows = {}, []
    for index, size in enumerate(cohorts):
        eligible = backcross_fraction > 0 and index + 1 >= backcross_start
        children = []
        for i in range(size):
            if eligible and structure.random() < backcross_fraction:
                first = structure.choice(parent_ids)
                second = structure.choice(parents_of[first])
            else:
                a, b = structure.sample(range(len(parent_ids)), 2)
                first, second = parent_ids[a], parent_ids[b]
            child = f"F{index + 1}_{i}"
            parents_of[child] = (first, second)
            rows.append((child, index + 1, first, second))
            children.append(child)
        parent_ids = children
    return rows


def test_structure_follows_the_first_master_draw():
    result = plan(seed=314, cohorts=(5, 7, 6))
    table = result.generated
    observed = list(zip(table.samples, table.cohorts, table.parent1, table.parent2, strict=True))
    assert observed == _reference_structure(314, (5, 7, 6), founders=3)


def test_parents_come_from_the_previous_cohort_and_differ():
    table = plan(seed=5, cohorts=(6, 8, 10)).generated
    members = {0: {f"Founder_{i}" for i in range(3)}}
    for cohort in (1, 2, 3):
        members[cohort] = {s for s, c in zip(table.samples, table.cohorts, strict=True) if c == cohort}
    for sample, cohort, first, second in zip(table.samples, table.cohorts, table.parent1, table.parent2, strict=True):
        assert first != second
        assert {first, second} <= members[cohort - 1]


def test_backcrosses_pair_a_member_with_one_of_its_actual_parents():
    fraction = 0.4
    design = SimulationDesign(backcross_fraction=fraction, backcross_start_cohort=3)
    result = plan(seed=77, cohorts=(4, 6, 400), design=design)
    table = result.generated
    rows = list(zip(table.samples, table.cohorts, table.parent1, table.parent2, strict=True))
    assert rows == _reference_structure(77, (4, 6, 400), 3, backcross_fraction=fraction)
    parents = {s: (a, b) for s, _, a, b in rows}
    third = [(a, b) for _, c, a, b in rows if c == 3]
    backcross = np.array([a.startswith("F2_") and b in parents[a] for a, b in third])
    # 400 children: sd of the realised share ~0.025.
    assert backcross.mean() == pytest.approx(fraction, abs=0.1)
    # Before the start cohort nobody is a backcross.
    assert all(a.startswith("F1_") and b.startswith("F1_") for _, c, a, b in rows if c == 2)


def test_contigs_share_the_structure_and_scheduling_changes_nothing():
    # Two contigs: one pedigree, identical parents per gamete on both. A runner that executes the child batches in
    # reverse order, and another task grain (cores), give identical haplotypes and gametes.
    def reverse_runner(function, tasks):
        return [function(task) for task in reversed(list(tasks))]

    baseline = plan(seed=12, contigs=("a", "b"), cohorts=(4, 9))
    shuffled = plan(seed=12, contigs=("a", "b"), cohorts=(4, 9), runner=reverse_runner, cores=7)
    first, second = baseline.contigs
    assert first.crossovers.parent == second.crossovers.parent
    assert first.crossovers.child == second.crossovers.child
    assert baseline.generated == shuffled.generated
    for a, b in zip(baseline.contigs, shuffled.contigs, strict=True):
        np.testing.assert_array_equal(a.crossovers.positions, b.crossovers.positions)
        np.testing.assert_array_equal(a.crossovers.offsets, b.crossovers.offsets)
        for pair_a, pair_b in zip(a.offspring, b.offspring, strict=True):
            for x, y in zip(pair_a, pair_b, strict=True):
                np.testing.assert_array_equal(x.starts, y.starts)
                np.testing.assert_array_equal(x.source, y.source)
                np.testing.assert_array_equal(x.flips, y.flips)


def test_observation_uses_its_own_stream_and_restores_pedigree_order():
    design = SimulationDesign(observe_cohorts=(2, 3), observed_fraction=0.5)
    result = plan(seed=21, cohorts=(4, 10, 12), design=design)
    cohorts = np.asarray(result.generated.cohorts)
    candidates = np.flatnonzero(np.isin(cohorts, (2, 3)))
    rng = stream("simulation.observation", seed=21)
    expected = np.sort(rng.choice(candidates, size=int(len(candidates) * 0.5), replace=False))
    assert result.observed.samples == tuple(result.generated.samples[i] for i in expected)
    assert list(expected) == sorted(expected)
    # Observation is drawn after the pedigree: the generated pedigree is that of a fully observed design.
    assert result.generated == plan(seed=21, cohorts=(4, 10, 12)).generated


def test_observation_refusals():
    with pytest.raises(SettingsError):
        observed_indices([1, 1, 2, 2], SimulationDesign(observe_cohorts=(3,)), seed=1)
    with pytest.raises(SettingsError):
        observed_indices([1, 1, 2, 2, 2], SimulationDesign(observe_cohorts=(2,), observed_fraction=0.5), seed=1)
    with pytest.raises(SettingsError):
        SimulationDesign(backcross_start_cohort=1)
    with pytest.raises(SettingsError):
        SimulationDesign(observed_fraction=0.0)
    with pytest.raises(SettingsError):
        SimulationDesign(backcross_fraction=1.5)
