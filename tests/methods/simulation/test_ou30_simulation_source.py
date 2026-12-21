"""OU30: simulation source — streams, identity, resume, scheduling and memory (docs/methods/simulation.md#ou30).

Named stream constructors and draw order, seed binding, task-order and sample-block invariance, parent compaction in
meiosis tasks, distinct generated vs analysed sample axes, SimulationSource identity/read/refusal/completed-resume
boundaries, and task ordering / memory-estimate reporting.

Note: live TaskSession execution inside SimulationSource.materialise (fresh multi-worker generation and mid-contig
truth-only crash resume) is excluded from unit workers because TaskSession enforces SVML/kernel-closure invariants;
those end-to-end orchestration checks belong in pipeline/shared-run tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError, InvariantError, SettingsError
from haplotype_reconstruction.core.random import child_seeds, read_seeds, realise_seed, stream
from haplotype_reconstruction.engine.graph import RecordKey
from haplotype_reconstruction.simulation.design import ReadModel, SimulationConfig, SimulationDesign, SourceSpec
from haplotype_reconstruction.simulation.parameters import (
    READS_BYTES_PER_CELL,
    READS_WORKER_BYTES,
    SOURCE_BYTES_PER_SITE,
)
from haplotype_reconstruction.simulation.pedigree import _child_tasks
from haplotype_reconstruction.simulation.reads import read_rows
from haplotype_reconstruction.simulation.source import contig_read_inputs, prepare_contig
from haplotype_reconstruction.simulation.truth import (
    COMPLETE,
    IN_PROGRESS,
    MANIFEST,
    READS,
    SCHEMA,
    TRUTH,
    SimulationManifest,
    truth_record,
)
from haplotype_reconstruction.stages.inputs.simulation import (
    SimulationSource,
    _generation_bytes,
    reads_tasks,
)
from haplotype_reconstruction.store.container import CheckpointMismatch
from haplotype_reconstruction.store.protocol import publish
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.simulation._builders import contig_products, plan, template

pytestmark = pytest.mark.method_unit("ou30")


def _write_file_templates(root, contigs=("c1", "c2"), *, sites=(80, 120), haplotypes=6, seed=10):
    root.mkdir(parents=True, exist_ok=True)
    templates = []
    for i, (contig, n_sites) in enumerate(zip(contigs, sites, strict=True)):
        tpl = template(seed + i, haplotypes=haplotypes, sites=n_sites)
        np.savez(root / f"{contig}.npz", positions=tpl.positions, alleles=tpl.alleles)
        templates.append(tpl)
    return templates


def _file_config(root, contigs=("c1", "c2"), *, seed: int | None = 17, cohorts=(4, 4), depth=3.0, design=None):
    return SimulationConfig(
        tuple(contigs),
        seed=seed,
        cohorts=tuple(cohorts),
        depth=depth,
        reads=ReadModel(),
        design=design or SimulationDesign(),
        source=SourceSpec(file=root),
    )


def _populate_store(store: CheckpointStore, source: SimulationSource, planned):
    """Publish TRUTH then READS for every contig, then mark MANIFEST complete (the OU30 publication order)."""
    for task in planned.contigs:
        identity = source.payload_identity(task.contig)
        _, _, reads, truth = contig_products(task)
        cfile = store.contig(task.contig)
        publish(cfile, TRUTH, identity, truth_record(truth))
        publish(
            cfile,
            READS,
            identity,
            dict(schema=SCHEMA, sample_ids=reads.sample_ids, positions=reads.positions, counts=reads.counts),
        )
    manifest = SimulationManifest(
        COMPLETE,
        source.config.seed,
        source.config.seed,
        source.contigs(),
        source.identity(),
        planned.observed.samples,
        planned.observed,
        planned.generated,
        populations=("",),
    )
    store.run.put(MANIFEST, manifest.record())
    return manifest


def test_realise_seed_and_named_stream_draw_order():
    # realise_seed leaves a supplied integer unchanged and draws a nonnegative 64-bit integer for None.
    assert realise_seed(42) == 42
    assert realise_seed(0) == 0
    drawn = realise_seed(None)
    assert isinstance(drawn, int) and 0 <= drawn < 2**64

    # read_seeds draws sequentially from simulation.reads; prefix contigs get identical seeds regardless of C.
    s3 = read_seeds(123, 3)
    s5 = read_seeds(123, 5)
    assert s5[:3] == s3
    rng = stream("simulation.reads", seed=123)
    expected = tuple(int(rng.integers(0, 2**63)) for _ in range(5))
    assert s5 == expected

    # Unknown stream names and missing seeds are refused.
    with pytest.raises(ValueError):
        stream("simulation.nonexistent", seed=1)
    with pytest.raises(ValueError):
        stream("simulation.master")
    with pytest.raises(ValueError):
        stream("simulation.structure", seed=1)


@pytest.mark.parametrize("seed", [0, 5, 101, 2**64 - 1, 2**160 + 7])
def test_read_master_is_distinct_from_explicit_pedigree_seed_blocks(seed):
    reads = read_seeds(seed, 4)
    assert reads == read_seeds(seed, 8)[:4]
    # The additive offset used to alias the first child block. A single-word
    # spawn key can also be reproduced in the high words of a wide integer.
    for offset in (0, 1_000_000, 1_000_000 << 128):
        master = stream("simulation.master", seed=seed + offset)
        assert tuple(child_seeds(master, 4, 1).ravel()) != reads


def test_task_order_and_cores_do_not_change_seeds_or_data():
    # Reversing meiosis batch execution order and varying cores produces bit-identical contigs, seeds and truth.
    base = plan(seed=31, contigs=("c1", "c2", "c3"), cohorts=(6, 8), cores=1)

    def reverse_runner(fn, tasks):
        # Execute tasks in reverse order and return results in reverse order (as imap_unordered may).
        return [fn(task) for task in reversed(list(tasks))]

    reordered = plan(seed=31, contigs=("c1", "c2", "c3"), cohorts=(6, 8), cores=4, runner=reverse_runner)
    assert reordered.generated == base.generated
    assert reordered.observed == base.observed
    expected_seeds = read_seeds(31, 3)
    for c, (a, b) in enumerate(zip(base.contigs, reordered.contigs, strict=True)):
        assert a.seed == b.seed == expected_seeds[c]
        _, _, reads_a, truth_a = contig_products(a)
        _, _, reads_b, truth_b = contig_products(b)
        np.testing.assert_array_equal(reads_a.counts, reads_b.counts)
        np.testing.assert_array_equal(truth_a.alleles, truth_b.alleles)
        np.testing.assert_array_equal(truth_a.crossovers.positions, truth_b.crossovers.positions)


def test_sample_block_splitting_matches_whole_contig_reads():
    # Each sample has an independent stream: arbitrary block partitions and execution order give identical counts.
    planned = plan(seed=55, contigs=("c1",), cohorts=(7,), reads=ReadModel(depth_cv=0.3, site_depth_cv=0.4))
    task = planned.contigs[0]
    inputs = contig_read_inputs(task)
    whole = read_rows(inputs, 0, len(task.sample_ids))

    # Split into uneven blocks executed in reverse order.
    split = np.empty_like(whole)
    for lo, hi in reversed([(0, 2), (2, 3), (3, 7)]):
        split[lo:hi] = read_rows(inputs, lo, hi)
    np.testing.assert_array_equal(split, whole)

    # Single-sample blocks also match.
    singles = np.concatenate([read_rows(inputs, i, i + 1) for i in range(len(task.sample_ids))], axis=0)
    np.testing.assert_array_equal(singles, whole)


def test_meiosis_tasks_carry_only_used_parents():
    # _child_tasks compacts each batch's parent list to only the parents referenced by its children.
    n_parents = 10
    haplotypes = [[f"hap_{p}"] for p in range(n_parents)]
    parent_pairs = [(1, 7), (7, 3), (2, 9)]  # batch 0 uses {1, 3, 7}; batch 1 uses {2, 9}
    seeds = np.arange(3, dtype=np.int64).reshape(1, 3)
    common = [(np.array([1, 100], np.int64), 1e-7, 1e-10, None)]

    tasks = _child_tasks(parent_pairs, seeds, [haplotypes], per_task=2, common_by_contig=common)
    assert len(tasks) == 2
    # Batch 0 carries only 3 parents (indices 1, 3, 7 remapped to 0, 1, 2).
    assert len(tasks[0][4]) == 3
    assert tasks[0][2] == [(0, 2), (2, 1)]
    assert tasks[0][4] == [["hap_1"], ["hap_3"], ["hap_7"]]
    # Batch 1 carries only 2 parents (indices 2, 9 remapped to 0, 1).
    assert len(tasks[1][4]) == 2
    assert tasks[1][2] == [(0, 1)]
    assert tasks[1][4] == [["hap_2"], ["hap_9"]]


def test_prepare_contig_matches_multi_contig_pedigree_independent_of_order():
    # prepare_contig replays the full seed schedule so generating contig 1 before contig 0 yields identical
    # per-contig tasks regardless of contig generation order.
    templates = [template(100), template(101)]
    maps = [ChromosomeGeneticMap(c, default_rate_cm_per_mb=50.0) for c in ("c1", "c2")]
    cfg = SimulationConfig(
        ("c1", "c2"), seed=73, cohorts=(4, 5), depth=2.0, reads=ReadModel(),
        design=SimulationDesign(observe_cohorts=(2,)),
        source=SourceSpec(file=Path("unused")),
    )
    forward = [prepare_contig(cfg, 73, idx, maps, None, (), (), templates[idx]) for idx in (0, 1)]
    reverse = {idx: prepare_contig(cfg, 73, idx, maps, None, (), (), templates[idx]) for idx in (1, 0)}
    for index in (1, 0):
        one = reverse[index]
        ref = forward[index]
        assert one.seed == ref.seed
        assert one.sample_ids == ref.sample_ids
        _, _, r1, t1 = contig_products(one)
        _, _, r2, t2 = contig_products(ref)
        np.testing.assert_array_equal(r1.counts, r2.counts)
        np.testing.assert_array_equal(t1.alleles, t2.alleles)
        np.testing.assert_array_equal(t1.crossovers.positions, t2.crossovers.positions)


def test_generated_and_analysed_sample_axes_remain_distinct():
    planned = plan(seed=14, contigs=("c1",), cohorts=(5, 6), design=SimulationDesign(observe_cohorts=(2,)))
    assert len(planned.generated.samples) == 11
    assert len(planned.observed.samples) == 6
    assert planned.contigs[0].sample_ids == planned.observed.samples
    assert set(planned.observed.samples).issubset(set(planned.generated.samples))


def test_source_identity_binds_content_not_path_and_requires_bound_seed(tmp_path):
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    _write_file_templates(dir_a, contigs=("c1", "c2"), seed=10)
    _write_file_templates(dir_b, contigs=("c1", "c2"), seed=10)

    # Seed=None refuses identity() before binding.
    unbound = SimulationSource(_file_config(dir_a, seed=None))
    with pytest.raises(SettingsError):
        unbound.identity()

    src_a = SimulationSource(_file_config(dir_a, seed=17))
    src_b = SimulationSource(_file_config(dir_b, seed=17))
    assert src_a.identity() == src_b.identity()
    assert src_a.payload_identity("c1") == src_b.payload_identity("c1")
    assert src_a.payload_identity("c1") != src_a.payload_identity("c2")

    # Different seed -> different identity.
    src_seed = SimulationSource(_file_config(dir_a, seed=18))
    assert src_seed.identity() != src_a.identity()

    # Changed template content -> different identity.
    dir_c = tmp_path / "dir_c"
    _write_file_templates(dir_c, contigs=("c1", "c2"), seed=99)
    assert SimulationSource(_file_config(dir_c, seed=17)).identity() != src_a.identity()

    # Unknown contig in payload_identity -> InputError.
    with pytest.raises(InputError):
        src_a.payload_identity("unknown")


def test_source_completed_resume_reads_and_refusal_paths(tmp_path):
    tpl_dir = tmp_path / "templates"
    templates = _write_file_templates(tpl_dir, contigs=("c1", "c2"), sites=(60, 80), seed=12)
    config = _file_config(tpl_dir, contigs=("c1", "c2"), seed=29, cohorts=(4, 4))
    source = SimulationSource(config)
    planned = plan(seed=29, contigs=("c1", "c2"), cohorts=(4, 4), templates=templates, depth=3.0)

    # Before materialisation, reading observations or sample_ids (for random cohort) is refused.
    with pytest.raises(SettingsError):
        source.sample_ids()
    with pytest.raises(SettingsError):
        source.reads("c1")
    with pytest.raises(SettingsError):
        source.site_alleles("c1", templates[0].positions[:5])

    # Unknown contigs in materialise -> InputError.
    store = CheckpointStore(tmp_path / "run_ok")
    assert not source.is_materialised(store)
    with pytest.raises(InputError):
        source.materialise(store, contigs=("missing",))

    # Populate completed store (TRUTH before READS, then COMPLETE manifest) and verify reuse without TaskSession.
    expected_manifest = _populate_store(store, source, planned)
    assert source.is_materialised(store)
    reused = source.materialise(store)
    assert reused == expected_manifest
    assert source.sample_ids() == planned.observed.samples

    # reads() returns only ContigReads (counts int32[N, L, 2]); site_alleles() returns A/C; allele_totals() sums int64.
    c1_reads = source.reads("c1")
    assert c1_reads.sample_ids == planned.observed.samples
    assert c1_reads.counts.dtype == np.int32
    sub_pos = c1_reads.positions[[0, 5, 10]]
    ref_a, alt_a, extra = source.site_alleles("c1", sub_pos)
    np.testing.assert_array_equal(ref_a, ["A", "A", "A"])
    np.testing.assert_array_equal(alt_a, ["C", "C", "C"])
    assert extra is None
    with pytest.raises(InputError):
        source.site_alleles("c1", np.array([999_999_999], np.int64))

    sub_samples = (c1_reads.sample_ids[2], c1_reads.sample_ids[0])
    ref_tot, alt_tot, flag = source.allele_totals("c1", sub_pos, sub_samples)
    expected_tot = c1_reads.counts[[2, 0]][:, [0, 5, 10]].sum(axis=0, dtype=np.int64)
    np.testing.assert_array_equal(ref_tot, expected_tot[:, 0])
    np.testing.assert_array_equal(alt_tot, expected_tot[:, 1])
    assert ref_tot.dtype == np.int64 and alt_tot.dtype == np.int64
    np.testing.assert_array_equal(flag, [1, 1, 1])
    with pytest.raises(InvariantError):
        source.allele_totals("c1", np.array([999_999_999], np.int64), sub_samples)

    # Incompatible configuration against an existing manifest raises SettingsError.
    other_source = SimulationSource(_file_config(tpl_dir, contigs=("c1", "c2"), seed=29, cohorts=(4, 4), depth=9.0))
    with pytest.raises(SettingsError):
        other_source.materialise(store)

    # Partial products (READS present without a manifest) are refused with SettingsError.
    partial_store = CheckpointStore(tmp_path / "run_partial")
    publish(
        partial_store.contig("c1"),
        READS,
        source.payload_identity("c1"),
        dict(schema=SCHEMA, sample_ids=c1_reads.sample_ids, positions=c1_reads.positions, counts=c1_reads.counts),
    )
    assert not source.is_materialised(partial_store)
    with pytest.raises(SettingsError):
        SimulationSource(config).materialise(partial_store)

    # IN_PROGRESS manifest is not considered materialised.
    inprog_store = CheckpointStore(tmp_path / "run_inprog")
    inprog_store.run.put(
        MANIFEST,
        SimulationManifest(IN_PROGRESS, 29, 29, ("c1", "c2"), source.identity()).record(),
    )
    assert not source.is_materialised(inprog_store)

    # Wrong-identity READS payload on a completed manifest raises CheckpointMismatch on reuse check.
    bad_store = CheckpointStore(tmp_path / "run_bad_id")
    bad_store.run.put(MANIFEST, expected_manifest.record())
    publish(bad_store.contig("c1"), READS, source.payload_identity("c1"),
            dict(schema=SCHEMA, sample_ids=c1_reads.sample_ids, positions=c1_reads.positions, counts=c1_reads.counts))
    publish(bad_store.contig("c2"), READS, "wrong-identity",
            dict(schema=SCHEMA, sample_ids=c1_reads.sample_ids, positions=c1_reads.positions, counts=c1_reads.counts))
    with pytest.raises(CheckpointMismatch):
        SimulationSource(config).materialise(bad_store)


def test_reads_tasks_orders_largest_first_and_reports_generation_bytes(tmp_path):
    # reads_tasks declares whole-contig tasks sorted by descending N * L (ties by contig index), with TRUTH & READS
    # outputs, contig affinity, and fixed worker allowance.
    tpl_dir = tmp_path / "tpl"
    templates = _write_file_templates(tpl_dir, contigs=("small", "large", "medium"), sites=(50, 200, 100), seed=3)
    planned = plan(seed=9, contigs=("small", "large", "medium"), cohorts=(4,), templates=templates)
    identities = {t.contig: f"id-{t.contig}" for t in planned.contigs}

    tasks = reads_tasks(str(tmp_path / "ckpt"), planned.contigs, identities, cores=2)
    assert [t.key.scope for t in tasks] == ["large", "medium", "small"]
    for t in tasks:
        assert t.affinity == t.key.scope
        assert t.outputs == (RecordKey(t.key.scope, TRUTH), RecordKey(t.key.scope, READS))
        assert t.resources.working_set_bytes == READS_WORKER_BYTES

    # _generation_bytes formula on file source.
    config = _file_config(tpl_dir, contigs=("small", "large", "medium"), seed=9, cohorts=(4,))
    got = _generation_bytes(config, "large", samples=10, sources=6)
    expected = READS_WORKER_BYTES + 200 * (READS_BYTES_PER_CELL * 10 + SOURCE_BYTES_PER_SITE * (6 + 1))
    assert got == expected
