"""u12: batch join sequencing, reuse digests, linker -> beam -> search, canonical founder order and level output.

Spec (docs/methods/assembly.md#u12): join work is created only for multi-component batches with a usable cohort;
the reuse digest binds the complete evidence, prepared panels, map, parameters and alternative branches; the joined
founder rows are canonicalised (lexicographic prepared-row paths); pass-through components keep their content.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.assembly import JoinRecord
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.assembly.hierarchy.batch import run_batch
from haplotype_reconstruction.science.assembly.hierarchy.level import compose_level, plan_level
from haplotype_reconstruction.stages.assembly.records import join_code, join_derivation
from tests.methods.assembly_u._builders import (
    centred_scoring,
    identity_components,
    join_settings,
    join_task,
    prepared_chain,
)

pytestmark = pytest.mark.method_unit("u12")

SITES, SAMPLES = 6, 10


def chain(blocks, rng, rows=2):
    calls = [rng.integers(0, 2, size=(rows, SITES)).astype(np.int8) for _ in range(blocks)]
    for c in calls:
        c[1] = 1 - c[0]  # distinct rows in every block
    return prepared_chain(calls)


def test_join_work_only_for_multi_component_batches_with_a_cohort(rng):
    prepared = chain(5, rng)
    components = identity_components(prepared)
    neutral = rng.dirichlet([1, 1, 1], size=(SAMPLES, 5 * SITES)) * 3.0
    neutral[5:, 3 * SITES:4 * SITES] = 1.0  # samples 5-9 uninformative in component 3
    neutral[:5, 4 * SITES:5 * SITES] = 1.0  # samples 0-4 uninformative in component 4
    plan = plan_level(components, prepared, SimpleNamespace(neutral=neutral), join_settings(), batch_size=2,
                      min_informative=0)
    # five components in batches of sizes 2, 1, 2; the last batch has no sample informative in both components
    assert plan.partition.ranges == ((0, 2), (2, 3), (3, 5))
    assert [task.index for task in plan.tasks] == [0]
    task = plan.tasks[0]
    assert [(c.start, c.stop) for c in task.components] == [(0, 1), (1, 2)]
    assert task.prepared == prepared[0:2]
    assert task.samples.tolist() == list(range(SAMPLES))
    assert plan.partition.batch_samples[2].tolist() == []


def test_composed_level_keeps_pass_through_components(rng):
    prepared = chain(5, rng)
    components = identity_components(prepared)
    neutral = rng.dirichlet([1, 1, 1], size=(SAMPLES, 5 * SITES)) * 3.0
    plan = plan_level(components, prepared, SimpleNamespace(neutral=neutral), join_settings(), batch_size=2,
                      min_informative=0)
    assert [task.index for task in plan.tasks] == [0, 2]
    results = {
        0: JoinRecord(0, np.array([[0, 1], [1, 0]], np.int32), -12.5, None),
        2: JoinRecord(2, np.array([[0, 0], [1, 1], [1, 0]], np.int32), -3.0, None),
    }
    output = compose_level(plan, results, identities={0: "digest0", 2: "digest2"})
    assert [(c.start, c.stop) for c in output.components] == [(0, 2), (2, 3), (3, 5)]
    assert output.components[1] is plan.partition.components[2]  # the pass-through component, unchanged
    assert output.components[0].rows.tolist() == [[0, 1], [1, 0]]
    assert output.components[2].founders == 3
    assert output.plan == ((0, 2, "digest0"), (2, 3, None), (3, 5, "digest2"))
    assert output.log_likelihoods == (-12.5, -3.0)


def small_task(rng, blocks=3, settings=None):
    prepared = chain(blocks, rng)
    components = identity_components(prepared)
    scoring = centred_scoring(rng, SAMPLES, blocks * SITES)
    return join_task(components, prepared, np.arange(SAMPLES), settings), scoring


def test_joined_rows_are_canonical_and_the_join_is_deterministic(rng):
    task, scoring = small_task(rng)
    first = run_batch(task, scoring, None)
    second = run_batch(task, scoring, None)
    rows = first.rows.tolist()
    assert rows == sorted(rows)  # canonical founder order: lexicographic prepared-row paths
    assert first.rows.shape[1] == 3 and np.all((first.rows >= 0) & (first.rows < 2))
    assert np.isfinite(first.log_likelihood)
    # the same inputs give the same scientific record (exact: the same deterministic computation)
    assert second.rows.tolist() == rows and second.log_likelihood == first.log_likelihood
    assert second.minimum_switches == first.minimum_switches


@pytest.fixture(scope="module")
def code():
    return join_code()


def _identity(task, scoring, code, evidence="evidence-v1"):
    return join_derivation(task, scoring, evidence_identity=evidence, code=code).identity


def test_reuse_digest_binds_evidence_panels_settings_and_branches(rng, code):
    task, scoring = small_task(rng)
    base = _identity(task, scoring, code)
    assert _identity(task, scoring, code) == base
    assert _identity(task, scoring, code, evidence="evidence-v2") != base
    changed = scoring.copy()
    changed[0, 0, 0] += 0.25
    assert _identity(task, changed, code) != base
    released = task.prepared[1].released.copy()
    released[0, 0] = 1 - released[0, 0]
    other_panel = replace(task.prepared[1], released=released)
    assert _identity(replace(task, prepared=(task.prepared[0], other_panel, task.prepared[2])), scoring, code) != base
    assert _identity(replace(task, settings=join_settings(paths_per_endpoint=8)), scoring, code) != base
    mapped = join_settings(genetic_map=ChromosomeGeneticMap("synthetic", default_rate_cm_per_mb=2.0))
    assert _identity(replace(task, settings=mapped), scoring, code) != base
    branch = tuple(task.components)
    assert _identity(replace(task, branches=(branch, branch)), scoring, code) != base
    assert _identity(replace(task, samples=np.arange(SAMPLES - 1)), scoring, code) != base


def test_reuse_digest_is_independent_of_transport_offsets(rng, code):
    task, scoring = small_task(rng)
    base = _identity(task, scoring, code)
    # the same batch placed after 4 more contig sites and 3 more samples, with identical gathered data
    shift_sites, shift_samples = 4, 3
    prepared = tuple(replace(p, block=p.block + 7, site_start=p.site_start + shift_sites) for p in task.prepared)
    wide = np.ones((SAMPLES + shift_samples, scoring.shape[1] + shift_sites, 3), np.float32)
    wide[shift_samples:, shift_sites:] = scoring
    moved = replace(task, index=5, prepared=prepared, samples=np.arange(SAMPLES) + shift_samples)
    assert _identity(moved, wide, code) == base


def test_level_one_digest_ignores_the_horizon_controls(rng, code):
    task, scoring = small_task(rng, settings=join_settings(level_one=True))
    other = replace(task, settings=join_settings(level_one=True, gap_horizon_scale=9, recombination_tolerance=2.0))
    assert _identity(task, scoring, code) == _identity(other, scoring, code)
    task, scoring = small_task(rng, settings=join_settings(level_one=False))
    other = replace(task, settings=join_settings(level_one=False, gap_horizon_scale=9, recombination_tolerance=2.0))
    assert _identity(task, scoring, code) != _identity(other, scoring, code)
