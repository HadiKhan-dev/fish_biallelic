"""Focused release regression checks for cache ownership, subset execution and export placement."""
from __future__ import annotations

import fcntl
from pathlib import Path
from types import SimpleNamespace

import pytest

from haplotype_reconstruction.engine import kernels
from haplotype_reconstruction.engine.graph import TaskKey
from haplotype_reconstruction.stages.graph import Node, build_graph, workflow_cut


def test_cache_prunes_only_owned_idle_keys(tmp_path, monkeypatch):
    active = kernels.cache_directory("1" * 24, base=tmp_path)
    root = active.parent
    foreign = root / ("2" * 24)
    foreign.mkdir()
    (foreign / "output").write_bytes(b"unrelated")
    (root / (foreign.name + ".lock")).touch()
    other = root / "unrelated"
    other.mkdir()
    (other / "keep").write_bytes(b"valuable")
    idle = root / ("3" * 24)
    idle.mkdir()
    (idle / kernels._CACHE_MARKER).touch()
    (idle / "old").write_bytes(b"unused")
    (active / "cache").write_bytes(b"in use")
    monkeypatch.setattr(kernels, "KERNEL_CACHE_BYTES", 1)
    kernels.cache_directory("4" * 24, base=tmp_path)
    assert (foreign / "output").read_bytes() == b"unrelated"
    assert (other / "keep").read_bytes() == b"valuable"
    assert not (root / "unrelated.lock").exists()
    assert not idle.exists()
    assert (active / "cache").read_bytes() == b"in use"


def test_subset_collectors_are_transient():
    collectors = tuple(TaskKey("report", "contig", c, "painting") for c in ("c1", "c2"))
    gather = TaskKey("report", "run", "run", "painting")
    nodes = [Node(k, (TaskKey("painting", "contig", k.scope),)) for k in collectors]
    graph = build_graph(("c1", "c2"), output_nodes=(*nodes, Node(gather, collectors)))
    cut = workflow_cut(graph, "run", contigs=("c1",))
    assert set(collectors) <= set(cut.nodes)
    assert all(k.stage != "report" for k in cut.prerequisites)
    assert TaskKey("painting", "contig", "c2") in cut.prerequisites
    assert gather not in workflow_cut(graph, "run", contigs=("c1",), stop_after="painting").nodes


def test_export_set_lock_covers_receipt_and_files(tmp_path, monkeypatch):
    from haplotype_reconstruction.stages.export import tasks
    from haplotype_reconstruction.store.store import CheckpointStore
    from haplotype_reconstruction.core.files import _placement_lock_path

    store = CheckpointStore(tmp_path)
    path = Path(store.contig("c1").path)
    path.parent.mkdir(exist_ok=True)
    lock = _placement_lock_path(Path(str(path) + ".export"))
    monkeypatch.setattr(tasks, "_open_run", lambda *a: (SimpleNamespace(), store))
    monkeypatch.setattr(tasks.records, "expected", lambda *a, **kwargs: "id")

    def check_lock(*args):
        with lock.open("rb") as handle, pytest.raises(BlockingIOError):
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return "id"

    monkeypatch.setattr(tasks, "_publish_contig", check_lock)
    assert tasks.run(str(tmp_path), str(tmp_path), "c1", True) == "id"
    with lock.open("rb") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_sidecar_memory_counts_uncompressed_arrays(tmp_path):
    import numpy as np

    from haplotype_reconstruction.results.truth import TruthSidecar

    path = tmp_path / "truth.npz"
    data = np.zeros(65536, dtype=np.int32)
    np.savez_compressed(path, a=data, b=data)
    sidecar = SimpleNamespace(root=tmp_path, _entries={"c1": {"file": path.name}})
    assert path.stat().st_size < data.nbytes
    assert TruthSidecar.decoded_bytes(sidecar, "c1") >= 2 * data.nbytes


@pytest.mark.parametrize("group_commit", (True, False))
def test_duplicate_syncs_after_interrupted_writer(tmp_path, monkeypatch, group_commit):
    from haplotype_reconstruction.store import container, protocol
    from haplotype_reconstruction.store.store import CheckpointStore

    file = CheckpointStore(tmp_path).contig("c1")
    monkeypatch.setattr(file, "_group_commit_enabled", group_commit)
    protocol.publish(file, "first", "first-id", {})
    real_sync = container._fsync
    calls = []

    def interrupted(fd):
        calls.append(fd)
        if len(calls) <= 2:
            raise OSError("sync interrupted")
        real_sync(fd)

    monkeypatch.setattr(container, "_fsync", interrupted)
    for _ in range(2):
        with pytest.raises(OSError, match="sync interrupted"):
            protocol.publish(file, "second", "second-id", {"data": 5})
    protocol.publish(file, "second", "second-id", {"data": 5})
    assert len(calls) == 3
    assert protocol.resume(file, "second", "second-id").payload["data"] == 5


@pytest.mark.parametrize("scoped", (True, False))
def test_selected_batch_snapshot(tmp_path, scoped):
    from haplotype_reconstruction.store.namespace import StoreLocation
    from haplotype_reconstruction.store.protocol import publish_many, resume
    from haplotype_reconstruction.store.store import CheckpointStore

    root = StoreLocation(str(tmp_path), "sub", (), {}, ("selection",)) if scoped else tmp_path
    file = CheckpointStore(root).contig("c1")
    publish_many(file, [(f"selection/{i}", str(i), {"index": i}) for i in range(256)])
    with file.batch(keys=("selection/8", "selection/23", "missing")) as reader:
        assert set(reader.records) == {"selection/8", "selection/23"}
        assert reader.info("selection/7") is None
        assert resume(file, "selection/23", "23", reader=reader).payload["index"] == 23


def test_queued_memory_survives_until_start(tmp_path, monkeypatch):
    from haplotype_reconstruction.engine import memory

    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "memory_pressure", lambda: (100, 1000, 900))
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    token = gov.request(label="delayed", queued=True, outer=True, working_set_bytes=200)
    try:
        assert token.poll()
        ledger = gov._ledger
        decay = memory._RESERVATION_DECAY_NS
        with ledger.locked():
            ledger.t_granted[token._slot] -= 2 * decay
            assert gov._active_reserved_bytes(memory.time.monotonic_ns()) == 200
        gov.start(token.id)
        with ledger.locked():
            started = int(ledger.t_granted[token._slot])
            assert gov._active_reserved_bytes(started + decay // 2) == 100
            assert gov._active_reserved_bytes(started + decay) == 0
    finally:
        token.release()
        gov.close()


def test_final_thread_slots_receive_growing_budget(tmp_path, monkeypatch):
    import threading
    import time

    from haplotype_reconstruction.engine import cpu, memory, threadmaps

    class Live(cpu.FixedBudget):
        live = True

    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "memory_pressure", lambda: (100, 1000, 900))
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    budget = Live(2)
    slots = cpu.ThreadSlots(2, budget)
    started = threading.Barrier(2, action=lambda: setattr(budget, "n", 4))
    finished = threading.Barrier(2)

    def execute(index, token):
        try:
            started.wait(timeout=1)
            deadline = time.monotonic() + 1
            while slots.limit < 4 and time.monotonic() < deadline:
                time.sleep(0.005)
            share = slots.allocation(index)
            finished.wait(timeout=1)
            return share
        finally:
            slots.finish(index)
            token.release()

    try:
        result = dict(threadmaps._drive_slots(slots, [0, 1], {}, lambda i: gov.request(queued=True), execute, gov))
        assert result == {0: 2, 1: 2}
    finally:
        gov.close()


def test_release_probe_sees_newly_published_records(tmp_path):
    from haplotype_reconstruction.stages.release.tasks import _release_bytes
    from haplotype_reconstruction.store.protocol import publish
    from haplotype_reconstruction.store.store import CheckpointStore

    file = CheckpointStore(tmp_path).contig("c1")
    assert _release_bytes(tmp_path, "c1") == 0
    publish(file, "evidence", "id", {"data": b"x" * 4096})
    assert _release_bytes(tmp_path, "c1") >= 4096


def test_preflight_reads_use_caller_budget_and_order():
    import threading
    from haplotype_reconstruction.interface.run import _check_contigs

    pair = threading.Barrier(2)

    def attempt(name):
        pair.wait(timeout=1)
        raise ValueError(name)

    with pytest.raises(ValueError, match="first"):
        _check_contigs(attempt, ("first", "second"), 2)


def test_memory_probe_waits_for_inputs_and_prices_pair_tables(tmp_path):
    from haplotype_reconstruction.engine.graph import Task, run_graph
    from haplotype_reconstruction.stages.relatedness.tasks import _ready_bytes
    from haplotype_reconstruction.store.protocol import publish
    from haplotype_reconstruction.store.store import CheckpointStore

    store = CheckpointStore(tmp_path)
    first = TaskKey("a", "run")
    last = TaskKey("b", "run")

    def initialise():
        for c in ("c1", "c2", "c3"):
            publish(store.contig(c), "evidence", "id", {"data": b"x" * 4096})

    def probe():
        return _ready_bytes(tmp_path, ("c1", "c2", "c3"), 2, 0)

    recorded = {}
    tasks = (Task(first, initialise), Task(last, int, depends_on=(first,), working_set_probe=probe))
    run_graph(tasks, cores=1, in_process=True, on_task=lambda t, r: recorded.update({t.key: t.resources}))
    assert recorded[last].working_set_bytes >= 8192
    assert _ready_bytes(tmp_path, (), 5000, 0) >= 48 * 5000**2


def test_worker_prefix_reuses_verified_bytes_and_rejects_corruption(tmp_path, monkeypatch):
    import os
    import numpy as np
    from haplotype_reconstruction.store import container
    from haplotype_reconstruction.store.protocol import publish, publish_many
    from haplotype_reconstruction.store.store import CheckpointStore

    scratch = tmp_path / "workers"
    scratch.mkdir()
    monkeypatch.setattr(container, "_PREFIX_DIRECTORY", str(scratch))
    file = CheckpointStore(tmp_path / "run").contig("c1")
    data = np.random.default_rng(448).bytes(1 << 20)
    publish(file, "initial", "init", {"data": data})
    original = container._crc32_range
    checked = []

    def count(window, offset, size, crc):
        checked.append(size)
        return original(window, offset, size, crc)

    monkeypatch.setattr(container, "_crc32_range", count)

    def fresh(key):
        container.forget_index(file.path)
        checked.clear()
        return file.info(key)

    initial = fresh("initial")
    assert sum(checked) >= len(data)
    assert fresh("initial") == initial and not checked
    publish_many(file, [("other", "b", {"data": data}), ("last", "c", {})])
    assert fresh("last") is not None and len(checked) == 1
    assert fresh("initial") == initial and not checked
    # Same inode and length, different contents. A fresh worker must notice this.
    with open(file.path, "r+b") as handle:
        byte = os.pread(handle.fileno(), 1, initial.payload_offset)
        os.pwrite(handle.fileno(), bytes([byte[0] ^ 1]), initial.payload_offset)
    with pytest.raises(ValueError, match="CRC mismatch"):
        fresh("initial")
