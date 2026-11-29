"""Graph interruption, resource cleanup and restart with a checked observation record."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.source import ContigReads
from haplotype_reconstruction.simulation.truth import READS, SCHEMA
from haplotype_reconstruction.stages.inputs.simulation_records import check_reads, load_reads
from haplotype_reconstruction.store.container import CheckpointMismatch
from haplotype_reconstruction.store.protocol import publish
from haplotype_reconstruction.store.store import CheckpointStore
from tests.methods.execution._builders import fresh_python, result_of


def test_failed_graph_releases_admissions_and_the_same_cpu_can_continue(tmp_path):
    code = """
        import json
        from haplotype_reconstruction.core.errors import ResourceError
        from haplotype_reconstruction.engine import memory
        from haplotype_reconstruction.engine.graph import ResourceRequest, Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from tests.methods.execution._worker_tasks import echo, fail_with

        start(1)
        prior = memory.current_governor()
        governor = memory.MemoryGovernor.create(memory_limit=2**40)
        broken = TaskKey("fixture", "broken")
        follower = TaskKey("fixture", "follower")
        visited = []
        tasks = [
            Task(follower, echo, (17,), depends_on=(broken,)),
            Task(broken, fail_with, ("stopped before publishing",), resources=ResourceRequest(1, 1, 2**42)),
        ]
        try:
            try:
                run_graph(tasks, governor=governor, on_task=lambda task, reply: visited.append(task.key.unit))
            except (ValueError, RuntimeError) as error:
                assert "stopped before publishing" in str(error)
            else:
                raise AssertionError("failed task did not propagate")
            assert visited == [] and memory.current_governor() is prior
            assert governor.statistics()["waiting"] == 0
            try:
                run_graph([Task(follower, echo, (17,), resources=ResourceRequest(2, 2))], governor=governor)
            except ResourceError as error:
                assert "CPU minimum exceeds allocation" in str(error)
            else:
                raise AssertionError("excess CPU minimum was admitted")
            result = run_graph([Task(follower, echo, (17,))], governor=governor)
            print("RESULT " + json.dumps({"answer": result[follower], "waiting": governor.statistics()["waiting"]}))
        finally:
            governor.close()
    """
    assert result_of(fresh_python(code, tmp_path, timeout=12)) == {"answer": 17, "waiting": 0}


def test_simulation_reads_round_trip_with_source_axes_and_a_checked_identity(tmp_path):
    store = CheckpointStore(Path(tmp_path) / "checkpoints")
    store.bind_layout()
    file = store.contig("c1")
    positions = np.array([10, 40], dtype=np.int64)
    counts = np.array([[[1, 0], [2, 3]], [[0, 0], [1, 4]]], dtype=np.int32)
    reads = ContigReads("c1", ("z", "a"), positions, counts)
    product = dict(schema=SCHEMA, sample_ids=reads.sample_ids, positions=reads.positions, counts=reads.counts)
    publish(file, READS, "a" * 64, product)
    check_reads(file, "a" * 64)
    restored = load_reads(file, "a" * 64)
    assert tuple(restored["sample_ids"]) == ("z", "a")
    assert restored["positions"].dtype == np.int64 and restored["counts"].dtype == np.int32
    assert_array_equal(restored["positions"], positions)
    assert_array_equal(restored["counts"], counts)
    with pytest.raises(CheckpointMismatch):
        check_reads(file, "b" * 64)
