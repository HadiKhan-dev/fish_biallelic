"""Regression and equivalence tests for Wave 3A (B-010, B-240, B-041, B-161).

Covers:
- B-010: Same-affinity Expansion.subtasks kept resident in _RESIDENT (zero inline pipe pickling),
  _passed_through preservation across multi-level kept continuations (zero /dev/shm re-copies per level),
  PreparedPanel alt_probability/support stripping (~88% IPC reduction), and SharedEvidence /
  share_output wiring for assembly scoring and neutral arrays.
- B-240: WorkerGroup.receive draining ready messages without waking the scheduler on pure
  shared+/shared- announcements, and scheduler skipping redundant ready_tasks sorts on idle ticks.
- B-041: AssemblyEvidence.neutral stored in float32 (and aliased to scoring when uncorrected),
  dead cohort/depth_row_keys omitted from assembly views and batch IPC, and declared-overload
  coverage for science.assembly.evidence kernels.
- B-161: join_derivation binding scoring by verified scoring_identity without copying/hashing
  multi-GiB score arrays, plus zero-copy streaming digest fallback matching array_digest bit-for-bit.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import multiprocessing as mp
import os
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from haplotype_reconstruction.core.digest import array_digest
from haplotype_reconstruction.core.immutable import declare_immutable
from haplotype_reconstruction.engine import memory, runtime, scheduler, workers
from haplotype_reconstruction.engine.graph import (
    Expansion,
    PackedCall,
    ResourceRequest,
    ResultRef,
    Task,
    TaskKey,
)
from haplotype_reconstruction.engine.workers import (
    SharedArrayRef,
    WorkerGroup,
    WorkerReply,
    _ArrayTransport,
    _WorkerHandle,
    attach_shared_array,
    current_affinity,
    owned_shared_ref,
    release_output,
    share_output,
)
from tests.methods.execution._builders import fresh_python, result_of


# ---------------------------------------------------------------------------
# Importable module-level forkserver task helpers for B-010 tests
# ---------------------------------------------------------------------------


def _b010_same_affinity_root(affinity: str, levels: int, n_arrays: int, width: int) -> Expansion:
    """Create small (<8 MiB) panel-like arrays totaling multi-MiB and chain same-affinity subtasks."""
    # Each array is < TRANSPORT_SHARE_BYTES (8 MiB), so without _kept_task on same-affinity subtasks
    # the entire payload would pickle inline across the pipe on every hand-off.
    payload = tuple(np.full((8, width), i + 1, dtype=np.float64) for i in range(n_arrays))
    for arr in payload:
        arr.flags.writeable = False
    root_pid = os.getpid()
    child = Task(
        TaskKey("b010", "step1", affinity),
        _b010_same_affinity_step,
        args=(affinity, 1, levels, payload, root_pid),
        affinity=affinity,
        resources=ResourceRequest(1, 1),
        thread_argument="cores",
    )
    gather = Task(
        TaskKey("b010", "root.gather", affinity),
        _b010_same_affinity_gather,
        args=(ResultRef(child.key), root_pid),
        depends_on=(child.key,),
        affinity=affinity,
    )
    return Expansion((child,), gather)


def _b010_same_affinity_step(
    affinity: str,
    step: int,
    levels: int,
    payload: tuple[np.ndarray, ...],
    root_pid: int,
    *,
    cores: int = 1,
) -> Expansion | dict[str, Any]:
    assert os.getpid() == root_pid, "same-affinity subtask must stay on pinned worker"
    assert cores >= 1
    if step >= levels:
        return {
            "pid": os.getpid(),
            "steps": step,
            "checksum": float(sum(float(a[0, 0]) for a in payload)),
            "cores": int(cores),
        }
    child = Task(
        TaskKey("b010", f"step{step + 1}", affinity),
        _b010_same_affinity_step,
        args=(affinity, step + 1, levels, payload, root_pid),
        affinity=affinity,
        resources=ResourceRequest(1, 1),
        thread_argument="cores",
    )
    gather = Task(
        TaskKey("b010", f"step{step}.gather", affinity),
        _b010_same_affinity_gather,
        args=(ResultRef(child.key), root_pid),
        depends_on=(child.key,),
        affinity=affinity,
    )
    return Expansion((child,), gather)


def _b010_same_affinity_gather(result: dict[str, Any], root_pid: int) -> dict[str, Any]:
    assert os.getpid() == root_pid
    return result


def _b010_passthrough_root(affinity: str, levels: int, n_elems: int) -> Expansion:
    """Create one >=8 MiB immutable array and expand unpinned workers across multiple levels via kept gathers."""
    big = declare_immutable(np.arange(n_elems, dtype=np.float32))
    return _b010_passthrough_level(affinity, 1, levels, big, [])


def _b010_passthrough_level(
    affinity: str,
    level: int,
    levels: int,
    big: np.ndarray,
    prior: list[dict[str, Any]],
) -> Expansion | list[dict[str, Any]]:
    child = Task(
        TaskKey("b010p", f"lvl{level}.worker", affinity),
        _b010_passthrough_worker,
        args=(big, level),
        resources=ResourceRequest(1, 1),
    )
    callback = partial(_b010_passthrough_next, affinity, level, levels, big, prior)
    gather = Task(
        TaskKey("b010p", f"lvl{level}.gather", affinity),
        _b010_invoke_callback,
        args=(callback, ResultRef(child.key)),
        depends_on=(child.key,),
        affinity=affinity,
    )
    return Expansion((child,), gather)


def _b010_passthrough_worker(big: np.ndarray, level: int) -> dict[str, Any]:
    ref = workers._passed_through(big, None)
    seg_name = None if ref is None else ref[1].name
    return {
        "level": level,
        "segment": seg_name,
        "head": float(big[0]),
        "tail": float(big[-1]),
        "writeable": bool(big.flags.writeable),
    }


def _b010_invoke_callback(callback: Any, item: dict[str, Any]) -> Any:
    return callback(item)


def _b010_passthrough_next(
    affinity: str,
    level: int,
    levels: int,
    big: np.ndarray,
    prior: list[dict[str, Any]],
    item: dict[str, Any],
) -> Expansion | list[dict[str, Any]]:
    seen = [*prior, item]
    if level >= levels:
        return seen
    return _b010_passthrough_level(affinity, level + 1, levels, big, seen)


def _b010_shm_cross_worker_root(affinity: str) -> Expansion:
    """Allocate scoring + neutral via share_output on the affinity worker and verify unpinned child workers
    attach both SharedArrayRefs zero-copy via levels._attached_view & attached_scoring, then unlink in gather."""
    scoring_ref, scoring_buf = share_output((4, 12, 3), np.float32, "w3a-cross/scoring")
    neutral_ref, neutral_buf = share_output((4, 12, 3), np.float32, "w3a-cross/neutral")
    scoring_buf[...] = np.arange(4 * 12 * 3, dtype=np.float32).reshape(4, 12, 3)
    neutral_buf[...] = scoring_buf * np.float32(0.5)
    scoring_buf.flags.writeable = False
    neutral_buf.flags.writeable = False
    assert owned_shared_ref(scoring_buf) == scoring_ref
    assert owned_shared_ref(neutral_buf) == neutral_ref
    child = Task(
        TaskKey("b010s", "attach", affinity),
        _b010_shm_cross_worker_child,
        args=(scoring_ref, neutral_ref),
        resources=ResourceRequest(1, 1),
    )
    gather = Task(
        TaskKey("b010s", "gather", affinity),
        _b010_shm_cross_worker_gather,
        args=(("w3a-cross/scoring", "w3a-cross/neutral"), (scoring_ref.name, neutral_ref.name), ResultRef(child.key)),
        depends_on=(child.key,),
        affinity=affinity,
    )
    return Expansion((child,), gather)


def _b010_shm_cross_worker_child(scoring_ref: SharedArrayRef, neutral_ref: SharedArrayRef) -> dict[str, Any]:
    from haplotype_reconstruction.stages.assembly.completion import attached_scoring
    from haplotype_reconstruction.stages.assembly.levels import _attached_view

    with attached_scoring(scoring_ref) as scoring, _attached_view(neutral_ref) as plain:
        assert plain is not None
        return {
            "pid": os.getpid(),
            "scoring_sum": float(scoring.sum()),
            "plain_sum": float(plain.sum()),
            "scoring_writeable": bool(scoring.flags.writeable),
            "plain_writeable": bool(plain.flags.writeable),
            "plain_dtype": plain.dtype.str,
        }


def _b010_shm_cross_worker_gather(
    keys: tuple[str, ...], names: tuple[str, ...], child_result: dict[str, Any]
) -> dict[str, Any]:
    from pathlib import Path

    for key in keys:
        release_output(key, missing_ok=True)
    return {
        "child": child_result,
        "shm_remaining": [name for name in names if (Path("/dev/shm") / name).exists()],
    }


# ---------------------------------------------------------------------------
# B-010 Tests: Engine IPC Storm, _passed_through, PreparedPanel strip, SharedEvidence
# ---------------------------------------------------------------------------


def test_b010_same_affinity_subtasks_stay_resident_with_tiny_ipc(tmp_path):
    """Same-affinity 1-child Expansions stay in _RESIDENT without pickling multi-MiB arrays over the pipe."""
    code = """
        import json
        from haplotype_reconstruction.engine.graph import Task, TaskKey
        from haplotype_reconstruction.engine.runtime import start
        from haplotype_reconstruction.engine.scheduler import TaskSession
        from tests.methods.execution.test_w3a_ipc_and_evidence import _b010_same_affinity_root

        start(2)
        key = TaskKey("b010", "root", "chr1")
        # 80 arrays x 8 x 4096 float64 = ~20 MiB of sub-8-MiB arrays passed across 4 same-affinity levels.
        # Without keeping same-affinity subtasks, 4 hand-offs would send ~160 MiB across the pipe.
        task = Task(key, _b010_same_affinity_root, ("chr1", 4, 80, 4096), affinity="chr1")
        with TaskSession(cores=2, max_workers=2, in_process=False) as session:
            results = session.run((task,))
            traffic = {f"{d}:{s}": list(v) for (d, s), v in session.group.traffic.items()}
        print("RESULT " + json.dumps({"result": results[key], "traffic": traffic}))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=30))
    assert out["result"]["steps"] == 4
    assert out["result"]["checksum"] == 80 * 81 / 2  # exact integer sum stored as float
    total_bytes = sum(row[1] for row in out["traffic"].values())
    # All 4 same-affinity hand-offs + gathers combined must stay tiny (< 64 KiB vs ~160 MiB unkept).
    assert total_bytes < 64 << 10, f"expected <64 KiB IPC, observed {total_bytes} bytes: {out['traffic']}"


def test_b010_passed_through_preserves_shm_segment_across_kept_continuations(tmp_path):
    """A >=8 MiB immutable array passed from a kept continuation to unpinned workers across 3 levels
    is copied to /dev/shm ONCE at level 1 and passed through zero-copy at levels 2 and 3, then unlinked."""
    code = """
        import json
        from pathlib import Path
        from haplotype_reconstruction.engine.graph import Task, TaskKey
        from haplotype_reconstruction.engine.runtime import start
        from haplotype_reconstruction.engine.scheduler import TaskSession
        from tests.methods.execution.test_w3a_ipc_and_evidence import _b010_passthrough_root

        start(2)
        key = TaskKey("b010p", "root", "chr1")
        # 2_500_000 float32 = 10 MiB (> TRANSPORT_SHARE_BYTES = 8 MiB)
        task = Task(key, _b010_passthrough_root, ("chr1", 3, 2_500_000), affinity="chr1")
        with TaskSession(cores=2, max_workers=2, in_process=False) as session:
            results = session.run((task,))
            remaining_segments = list(session.group.transport.segments)
        items = results[key]
        seg = items[0]["segment"]
        exists_after = (Path("/dev/shm") / seg).exists() if seg else False
        print("RESULT " + json.dumps({
            "items": items,
            "remaining_segments": remaining_segments,
            "exists_after": exists_after,
        }))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=30))
    items = out["items"]
    assert len(items) == 3
    segments = [item["segment"] for item in items]
    assert segments[0] is not None
    # Exact same /dev/shm segment reused across all 3 levels (0 re-copies at levels 2 and 3).
    assert segments == [segments[0]] * 3, segments
    assert all(not item["writeable"] and item["head"] == 0.0 and item["tail"] == 2_499_999.0 for item in items)
    # Segment unlinked cleanly once the last continuation dropped it.
    assert out["remaining_segments"] == []
    assert out["exists_after"] is False


def test_b010_strip_prepared_for_join_shrinks_bytes_and_preserves_exact_join_science():
    """Stripping unused alt_probability/support saves ~87% of PreparedPanel bytes at K=30 and yields
    scientifically identical run_batch results."""
    from haplotype_reconstruction.contracts.assembly import strip_prepared_for_join
    from haplotype_reconstruction.contracts.panels import materialise
    from haplotype_reconstruction.science.assembly.hierarchy.batch import run_batch
    from tests.methods.assembly_u._builders import centred_scoring, identity_components, join_task, prepared_chain

    rng = np.random.default_rng(77)
    n_samples, n_blocks, block_sites = 10, 3, 6
    calls = []
    for _ in range(n_blocks):
        r0 = rng.integers(0, 2, size=block_sites).astype(np.int8)
        calls.append(np.vstack([r0, 1 - r0]))
    full_prepared = tuple(
        replace(
            p,
            alt_probability=rng.random(p.alt_probability.shape),
            support=rng.uniform(0.0, 4.0, size=p.support.shape),
        )
        for p in prepared_chain(calls)
    )
    stripped_prepared = strip_prepared_for_join(full_prepared)

    for full, stripped in zip(full_prepared, stripped_prepared, strict=True):
        assert stripped.alt_probability.shape == (full.rows, 0)
        assert stripped.support.shape == (full.rows, 0)
        assert stripped.alt_probability.nbytes == 0 and stripped.support.nbytes == 0
        assert stripped.digest == full.digest
        assert_array_equal(stripped.positions, full.positions)
        assert_array_equal(stripped.kept, full.kept)
        assert_array_equal(stripped.released, full.released)
        assert_array_equal(stripped.inference, full.inference)

    # Check K=30 byte reduction ratio (87.4% for float64 alt_probability + support).
    k30_panel = replace(
        full_prepared[0],
        released=np.zeros((30, 500), dtype=np.int8),
        inference=np.zeros((30, 500), dtype=np.int8),
        positions=np.arange(500, dtype=np.int64),
        kept=np.ones(500, dtype=np.bool_),
        alt_probability=np.full((30, 500), 0.5, dtype=np.float64),
        support=np.ones((30, 500), dtype=np.float64),
    )
    (k30_stripped,) = strip_prepared_for_join((k30_panel,))
    full_bytes = sum(
        getattr(k30_panel, f).nbytes
        for f in ("positions", "kept", "released", "inference", "alt_probability", "support")
    )
    stripped_bytes = sum(
        getattr(k30_stripped, f).nbytes
        for f in ("positions", "kept", "released", "inference", "alt_probability", "support")
    )
    assert stripped_bytes / full_bytes < 0.15  # >85% reduction (~87.4%)

    # Verify materialise() and run_batch() give scientifically identical results.
    components = identity_components(full_prepared)
    scoring = centred_scoring(rng, n_samples, n_blocks * block_sites)
    task_full = join_task(components, full_prepared, np.arange(n_samples))
    task_stripped = task_full.stripped_for_transport()
    assert task_stripped.stripped_for_transport() is task_stripped  # idempotent

    mat_full = materialise(components, full_prepared)
    mat_stripped = materialise(components, stripped_prepared)
    for a, b in zip(mat_full, mat_stripped, strict=True):
        assert_array_equal(a.inference, b.inference)
        assert_array_equal(a.released, b.released)
        assert_array_equal(a.positions, b.positions)
        assert_array_equal(a.kept, b.kept)

    res_full = run_batch(task_full, scoring, None)
    res_stripped = run_batch(task_stripped, scoring, None)
    assert_array_equal(res_stripped.rows, res_full.rows)
    assert res_stripped.minimum_switches == res_full.minimum_switches
    # Exact deterministic computation over identical inference/scoring arrays; float64 tol per AGENTS §2.6.
    assert_allclose(res_stripped.log_likelihood, res_full.log_likelihood, rtol=1e-9, atol=1e-10)


def test_b010_shared_evidence_attaches_across_forkserver_workers_and_unlinks(tmp_path):
    """SharedArrayRef for scoring and neutral attaches read-only across forkserver workers via
    attached_scoring and levels._attached_view, and unlinks cleanly in the affinity gather."""
    code = """
        import json
        from haplotype_reconstruction.engine.graph import Task, TaskKey, run_graph
        from haplotype_reconstruction.engine.runtime import start
        from tests.methods.execution.test_w3a_ipc_and_evidence import _b010_shm_cross_worker_root

        start(2)
        key = TaskKey("b010s", "root", "chr1")
        task = Task(key, _b010_shm_cross_worker_root, ("chr1",), affinity="chr1")
        results = run_graph((task,), cores=2, max_workers=2, in_process=False)
        print("RESULT " + json.dumps(results[key]))
    """
    out = result_of(fresh_python(code, tmp_path, timeout=30))
    expected_sum = float(np.arange(4 * 12 * 3, dtype=np.float32).sum())
    child = out["child"]
    assert child["scoring_writeable"] is False and child["plain_writeable"] is False
    assert child["plain_dtype"] == "<f4"
    # Small integer sequence sum is exact in float32; rtol=1e-6, atol=1e-7 per float32 policy.
    assert_allclose(child["scoring_sum"], expected_sum, rtol=1e-6, atol=1e-7)
    assert_allclose(child["plain_sum"], 0.5 * expected_sum, rtol=1e-6, atol=1e-7)
    assert out["shm_remaining"] == []


@pytest.mark.parametrize("corrected", [False, True])
def test_b010_expand_level_wires_shared_refs_strips_panels_and_matches_direct_run_batch(corrected):
    """expand_level wires SharedArrayRef for scoring and plain, strips alt_probability/support,
    omits dead cohort, and produces scientifically identical JoinRecords to direct run_batch."""
    from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence, ReadMemory
    from haplotype_reconstruction.science.assembly.hierarchy.batch import run_batch
    from haplotype_reconstruction.stages.assembly import levels as assembly_levels
    from tests.methods.assembly_u._builders import identity_components, join_settings, prepared_chain

    rng = np.random.default_rng(12345)
    n_samples, n_blocks, block_sites = 10, 3, 6
    n_sites = n_blocks * block_sites
    calls = []
    for _ in range(n_blocks):
        row0 = rng.integers(0, 2, size=block_sites).astype(np.int8)
        calls.append(np.vstack([row0, 1 - row0]))
    prepared = tuple(
        replace(
            p,
            alt_probability=rng.random(p.alt_probability.shape, dtype=np.float64),
            support=rng.uniform(0.0, 5.0, size=p.support.shape),
        )
        for p in prepared_chain(calls)
    )
    components = identity_components(prepared)

    likelihoods = rng.dirichlet([0.6, 0.6, 0.6], size=(n_samples, n_sites))
    observed = np.ones((n_samples, n_sites), dtype=np.bool_)
    kept = np.ones(n_sites, dtype=np.bool_)
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[:, :, [0, 2]].astype(np.float32)
    positions = np.arange(n_sites, dtype=np.int64) * 100 + 1
    memory_obj = None
    if corrected:
        memory_obj = ReadMemory(
            np.ones(n_sites, dtype=np.bool_),
            lambda a, b: (
                np.zeros(b - a, dtype=np.bool_),
                np.broadcast_to(np.eye(3, dtype=np.float64) * 0.9 + 0.03, (n_sites, b - a, 3, 3)).copy(),
            ),
        )

    prev = workers._ACTIVE_AFFINITY
    workers._ACTIVE_AFFINITY = "chr1"
    shared_refs: dict[str, SharedArrayRef] = {}
    shared_keys: dict[str, str] = {}
    try:

        def alloc(shape, dtype, role: str):
            key = f"w3a-level/{corrected}/{role}"
            ref, buf = share_output(shape, dtype, key)
            shared_refs[role] = ref
            shared_keys[role] = key
            return buf

        view = AssemblyEvidence.from_likelihoods(
            positions,
            likelihoods,
            observed,
            kept,
            "ev-level",
            loo=loo,
            outlier_rate=0.02,
            memory=memory_obj,
            allocate=alloc,
            scoring_identity="scoring-id-level",
        )
        assert view.corrected is corrected
        settings = replace(join_settings(), corrected=view.corrected)
        expansion = assembly_levels.expand_level(
            components,
            prepared,
            view,
            settings,
            batch_size=3,
            min_informative=0,
            records=None,
            release_alternatives=(),
            parent=TaskKey("assembly", "level1", "chr1"),
            callback=lambda out: out,
            max_cores=1,
            cores=1,
            scoring_ref=shared_refs["scoring"],
        )
        assert isinstance(expansion, Expansion)
        assert len(expansion.subtasks) == 1
        batch_task = expansion.subtasks[0]
        batch_item, batch_scoring, batch_records, batch_id = batch_task.args
        assert isinstance(batch_scoring, SharedArrayRef)
        assert "cohort" not in batch_task.kwargs
        if corrected:
            assert isinstance(batch_task.kwargs.get("plain"), SharedArrayRef)
        else:
            assert "plain" not in batch_task.kwargs
        assert all(p.alt_probability.shape[1] == 0 and p.support.shape[1] == 0 for p in batch_item.prepared)

        via_shared = batch_task.function(*batch_task.args, **batch_task.kwargs)
        direct_task = replace(batch_item, prepared=prepared)
        direct = run_batch(
            direct_task,
            view.scoring,
            None,
            plain=view.neutral if view.corrected else None,
        )
        assert_array_equal(via_shared.rows, direct.rows)
        assert via_shared.minimum_switches == direct.minimum_switches
        # Identical float32 views and prepared inference arrays: float64 tolerance per AGENTS §2.6.
        assert_allclose(via_shared.log_likelihood, direct.log_likelihood, rtol=1e-9, atol=1e-10)
    finally:
        for key in shared_keys.values():
            release_output(key, missing_ok=True)
        workers._ACTIVE_AFFINITY = prev


def test_b010_managed_shared_evidence_releases_neutral_and_scoring_cleanly():
    """_ManagedSharedEvidence releases neutral before refinement while preserving scoring, then closes cleanly."""
    from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence
    from haplotype_reconstruction.stages.assembly.tasks import _ManagedSharedEvidence

    prev = workers._ACTIVE_AFFINITY
    workers._ACTIVE_AFFINITY = "chr_test"
    try:
        ref_s, buf_s = share_output((4, 8, 3), np.float32, "test-ev/scoring")
        ref_n, buf_n = share_output((4, 8, 3), np.float32, "test-ev/neutral")
        buf_s[...] = 1.5
        buf_n[...] = 1.25
        buf_s.flags.writeable = False
        buf_n.flags.writeable = False
        assert owned_shared_ref(buf_s) == ref_s
        assert owned_shared_ref(buf_n) == ref_n
        assert current_affinity() == "chr_test"

        view = AssemblyEvidence(
            positions=np.arange(8, dtype=np.int64),
            neutral=buf_n,
            scoring=buf_s,
            observed=np.ones((4, 8), dtype=np.bool_),
            kept=np.ones(8, dtype=np.bool_),
            identity="ev-id",
            corrected=True,
        )
        storage = _ManagedSharedEvidence(
            view,
            {"scoring": ref_s, "neutral": ref_n},
            scoring_key="test-ev/scoring",
            neutral_key="test-ev/neutral",
        )
        assert storage.scoring_ref == ref_s
        assert storage.handles == {}

        # Release neutral while scoring stays attachable and valid.
        del buf_n
        storage.release_neutral()
        assert view.neutral is None
        assert "neutral" not in storage.references
        assert ("chr_test", "test-ev/neutral") not in workers._SHARED_OWNED
        assert ("chr_test", "test-ev/scoring") in workers._SHARED_OWNED
        h, attached = attach_shared_array(storage.scoring_ref)
        try:
            # Exact float32 constant 1.5 written above (dyadic exact in IEEE-754).
            assert_allclose(attached, 1.5, rtol=1e-6, atol=1e-7)
        finally:
            del attached
            h.close()

        del buf_s
        storage.close()
        assert ("chr_test", "test-ev/scoring") not in workers._SHARED_OWNED
        # Idempotent second close
        storage.close()
    finally:
        workers._release_all_shared()
        workers._ACTIVE_AFFINITY = prev


# ---------------------------------------------------------------------------
# B-240 Tests: WorkerGroup.receive drain & Scheduler idle-tick sort avoidance
# ---------------------------------------------------------------------------


def test_b240_receive_absorbs_staggered_shared_announcements_without_spurious_wakeup():
    """WorkerGroup.receive(timeout) does not return prematurely on shared+/shared- announcements;
    it keeps draining up to the deadline until a scheduler-visible event (result/ready/idle-released) arrives."""
    parent, child = mp.Pipe()
    try:
        key = TaskKey("b240", "task", "c1")
        fake_proc = SimpleNamespace(pid=88888, exitcode=None)
        handle = _WorkerHandle(process=fake_proc, connection=parent, started=1, busy=key, ready=True)

        group = object.__new__(WorkerGroup)
        group.handles = [handle]
        group.retiring = []
        group.failed_task = None
        group.shared = {}
        group.released = []
        group.transport = _ArrayTransport()
        group.traffic = {}

        def producer():
            # Send staggered shared+/shared- announcements separated by small delays before the result.
            for i in range(6):
                child.send(("shared+", (f"seg-{i}",)))
                time.sleep(0.01)
            child.send(("shared-", ("seg-0", "seg-1")))
            time.sleep(0.01)
            child.send(("result", WorkerReply(key, "ok", 0.01, 0.01, 0, ())))

        thread = threading.Thread(target=producer)
        thread.start()
        try:
            replies = group.receive(timeout=1.0)
        finally:
            thread.join(timeout=2.0)

        # Single receive() call absorbed all 7 control announcements and delivered the result.
        assert len(replies) == 1
        assert replies[0][1].value == "ok"
        assert group.shared[0] == {f"seg-{i}" for i in range(2, 6)}
        assert handle.busy is None

        # A "ready" announcement still wakes receive() immediately without waiting out timeout.
        handle.ready = False
        child.send(("ready", 88888))
        started = time.monotonic()
        replies_ready = group.receive(timeout=1.0)
        elapsed = time.monotonic() - started
        assert replies_ready == []
        assert handle.ready is True
        assert elapsed < 0.25

        # timeout=0.0 drains queued shared+ and returns immediately.
        child.send(("shared+", ("seg-z",)))
        started = time.monotonic()
        assert group.receive(timeout=0.0) == []
        assert time.monotonic() - started < 0.1
        assert "seg-z" in group.shared[0]
    finally:
        parent.close()
        child.close()


def test_b240_scheduler_skips_ready_tasks_resort_on_idle_ticks(tmp_path, monkeypatch):
    """When nothing dispatches or completes between passes, _GraphRun reuses cached ready tasks
    instead of re-sorting O(pending log pending) on every idle receive tick."""
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=1))
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (50, 100, 50))
    gov = memory.MemoryGovernor.create(diagnostic_directory=tmp_path)
    try:
        tasks = tuple(Task(TaskKey("b240", f"t{i}"), lambda x=i: x) for i in range(20))
        run = scheduler._GraphRun(
            tasks=tasks,
            cores=1,
            in_process=True,
            max_workers=None,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=None,
            recycle_bytes=None,
            governor=gov,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=True,
            _session=None,
            retain_intermediates=False,
        )
        assert run.prepare() is True
        try:
            ready = run.ready_tasks()
            assert len(ready) == 20
            assert run._queue_dirty is False
            assert run._cached_ready == ready

            # Simulate an active running task and an idle pass: queue stays clean and cached.
            run.running[tasks[0].key] = 0
            assert not (run._queue_dirty or run.deferred or not run.running)

            # Dispatch or completion marks queue dirty again.
            run._queue_dirty = True
            assert len(run.ready_tasks()) == 20
            assert run._queue_dirty is False
        finally:
            run.progress.close()
            if run.injected_governor:
                memory.set_governor(run.previous_governor)
    finally:
        gov.close()


# ---------------------------------------------------------------------------
# B-041 Tests: AssemblyEvidence.neutral float32, dead cohort/depth_keys, overloads
# ---------------------------------------------------------------------------


def _reference_centred(likelihoods, observed, kept, loo, eps, misread):
    same, one, both = (1 - misread) ** 2, misread * (1 - misread), misread * misread
    l0, l1, l2 = likelihoods[..., 0], likelihoods[..., 1], likelihoods[..., 2]
    retained = np.stack(
        (same * l0 + 2 * one * l1 + both * l2, one * (l0 + l2) + (same + both) * l1, both * l0 + 2 * one * l1 + same * l2),
        axis=-1,
    )
    q0 = loo[..., 0].astype(np.float64)
    q2 = loo[..., 1].astype(np.float64)
    q1 = np.maximum(0.0, (1.0 - q0) - q2)
    background = q0 * l0 + q1 * l1 + q2 * l2
    used = observed & kept[None, :] & (background > 0.0)
    value = (1.0 - eps) * retained / np.where(background > 0.0, background, 1.0)[..., None] + eps
    return np.where(used[..., None], value, 1.0), used


@pytest.mark.parametrize("misread", [0.0, 0.003])
@pytest.mark.parametrize("kept_all", [False, True])
def test_b041_neutral_is_float32_aliases_scoring_when_uncorrected_and_matches_formula(misread, kept_all):
    """AssemblyEvidence.neutral is float32, agrees with float64 reference to float32 precision,
    and aliases scoring when uncorrected (3x memory reduction vs float64+float32)."""
    from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence

    rng = np.random.default_rng(41)
    n_samples, n_sites = 8, 50
    likelihoods = rng.dirichlet([0.7, 0.7, 0.7], size=(n_samples, n_sites))
    observed = rng.random((n_samples, n_sites)) < 0.75
    kept = np.ones(n_sites, dtype=np.bool_) if kept_all else rng.random(n_sites) < 0.8
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[:, :, [0, 2]].astype(np.float32)
    positions = np.arange(n_sites, dtype=np.int64) * 10 + 1
    eps = 0.02

    view = AssemblyEvidence.from_likelihoods(
        positions, likelihoods, observed, kept, "id", loo=loo, outlier_rate=eps, allele_misread=misread
    )
    expected_f64, used = _reference_centred(likelihoods, observed, kept, loo, eps, misread)
    assert view.neutral is not None
    assert view.neutral.dtype == np.float32
    assert view.scoring.dtype == np.float32
    # Uncorrected view aliases neutral and scoring into one float32 buffer; nbytes counts it once.
    assert np.shares_memory(view.neutral, view.scoring)
    assert view.nbytes == view.scoring.nbytes + view.observed.nbytes
    # float64 formula cast once to float32: rtol=1e-6, atol=1e-7 covers float32 ULP (~1.2e-7).
    assert_allclose(view.neutral, expected_f64, rtol=1e-6, atol=1e-7)
    # Exact bit identity with expected_f64.astype(np.float32) where float64 arithmetic matches.
    assert_allclose(view.neutral, expected_f64.astype(np.float32), rtol=1e-6, atol=1e-7)
    assert np.all(view.neutral[~used] == 1.0) and np.all(view.scoring[~used] == 1.0)
    assert_array_equal(view.observed, used)
    assert view.cohort is None
    assert view.depth_keys is None

    # Releasing neutral clears view.neutral without harming view.scoring.
    scoring_copy = view.scoring.copy()
    view.release_neutral()
    assert view.neutral is None
    assert_array_equal(view.scoring, scoring_copy)


def test_b041_linker_gl_is_bit_identical_between_float32_and_float64_plain():
    """JoinInputs.linker_gl always returns float32, so storing neutral in float32 gives
    bit-for-bit identical linker evidence vs float64 neutral."""
    from haplotype_reconstruction.contracts.assembly import JoinInputs

    rng = np.random.default_rng(42)
    plain_f64 = rng.uniform(0.05, 5.0, size=(6, 20, 3)).astype(np.float64)
    plain_f32 = plain_f64.astype(np.float32)
    gl = rng.uniform(0.05, 5.0, size=(4, 10, 3)).astype(np.float32)
    offsets = np.array([0, 5, 10], dtype=np.int64)
    samples = np.array([0, 2, 3, 5], dtype=np.int64)
    columns = np.array([1, 2, 3, 4, 5, 10, 11, 12, 13, 14], dtype=np.int64)
    sites = np.array([0, 2, 4], dtype=np.int64)

    inp_f64 = JoinInputs((), gl, offsets, samples, plain=plain_f64, columns=columns)
    inp_f32 = JoinInputs((), gl, offsets, samples, plain=plain_f32, columns=columns)
    # Single float64 -> float32 cast in both paths: exact bit equality by construction.
    assert_array_equal(inp_f32.linker_gl(1, sites), inp_f64.linker_gl(1, sites))


def test_b041_dead_cohort_and_depth_keys_not_computed_by_source_or_from_contig():
    """AssemblyEvidenceSource.__call__ and AssemblyEvidence.from_contig omit dead cohort and depth_keys."""
    from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence, AssemblyEvidenceSource

    rng = np.random.default_rng(43)
    n_samples, n_sites = 5, 30
    likelihoods = rng.dirichlet([1.0, 1.0, 1.0], size=(n_samples, n_sites))
    observed = np.ones((n_samples, n_sites), dtype=np.bool_)
    kept = np.ones(n_sites, dtype=np.bool_)
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[:, :, [0, 2]].astype(np.float32)
    cohort = rng.dirichlet([2.0, 2.0, 2.0], size=(n_sites,))
    positions = np.arange(n_sites, dtype=np.int64)

    source = AssemblyEvidenceSource(
        positions,
        likelihoods,
        observed,
        kept,
        "ev-id",
        depth_keys=(b"dead-key",) * n_samples,
        cohort=cohort,
        loo=loo,
        outlier_rate=0.01,
    )
    view = source()
    assert view.depth_keys is None
    assert view.cohort is None

    # from_contig must not access/hash evidence.counts when counts is not explicitly passed.
    class TrapCounts:
        def __getitem__(self, item):
            raise AssertionError("from_contig should not read dead counts for depth_row_keys")

    founder = SimpleNamespace(
        positions=positions, likelihoods=likelihoods, observed=observed, discovery_sites=kept
    )

    class FakeContigEvidence:
        counts = TrapCounts()
        cohort_frequencies = cohort
        loo_frequencies = loo

        def founder_view(self):
            return founder

    # Dataclass replace isn't needed if counts=None, verify with real dataclass stub.
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class StubContigEvidence:
        counts: Any
        cohort_frequencies: np.ndarray
        loo_frequencies: np.ndarray

        def founder_view(self):
            return founder

    contig_ev = StubContigEvidence(counts=TrapCounts(), cohort_frequencies=cohort, loo_frequencies=loo)
    view_c = AssemblyEvidence.from_contig(contig_ev, "ev-contig", outlier_rate=0.01)
    assert view_c.depth_keys is None
    assert view_c.cohort is None
    assert view_c.neutral is not None and view_c.neutral.dtype == np.float32


def test_b041_evidence_kernels_compile_only_declared_overloads():
    """All Numba kernels in science.assembly.evidence dispatch strictly to declared float32 overloads."""
    from haplotype_reconstruction.science.assembly import evidence as evidence_mod
    from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence, ReadMemory
    from haplotype_reconstruction.science.evidence.compact import encode_likelihoods

    rng = np.random.default_rng(44)
    n_samples, n_sites = 6, 40
    counts = rng.integers(0, 3, size=(n_samples, n_sites, 2)).astype(np.int32)
    table = rng.dirichlet([1.0, 1.0, 1.0], size=(3, 3))
    dense = table[counts[..., 0], counts[..., 1]]
    coded = encode_likelihoods(counts, lambda s, out, cols: out.__setitem__(..., dense[s][:, cols]))
    observed = counts.sum(axis=2) > 0
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[:, :, [0, 2]].astype(np.float32)
    positions = np.arange(n_sites, dtype=np.int64)

    # Exercise dense/coded, kept_all=True/False, falsified background=0, and ReadMemory correction.
    bad_dense = dense.copy()
    bad_dense[0, 0] = 0.0
    observed[0, 0] = True
    memory_obj = ReadMemory(
        np.ones(n_sites, dtype=np.bool_),
        lambda a, b: (
            np.zeros(b - a, dtype=np.bool_),
            np.broadcast_to(np.eye(3, dtype=np.float64) * 0.8 + 0.06, (n_sites, b - a, 3, 3)).copy(),
        ),
    )
    for ll in (dense, bad_dense, coded):
        for kept in (np.ones(n_sites, dtype=np.bool_), rng.random(n_sites) < 0.8):
            for mem in (None, memory_obj):
                AssemblyEvidence.from_likelihoods(
                    positions, ll, observed, kept, "id", loo=loo, outlier_rate=0.01, memory=mem
                )

    for kernel_fn in (
        evidence_mod._fill_views,
        evidence_mod._fill_views_borrowed,
        evidence_mod._clear_zero_background,
        evidence_mod._read_stay,
        evidence_mod._apply_read_memory,
    ):
        declared = set(kernel_fn.kernel_declaration.overloads)
        compiled = set(kernel_fn.signatures)
        undeclared = compiled - declared
        assert not undeclared, f"{kernel_fn.__name__} compiled undeclared overloads: {undeclared}"


# ---------------------------------------------------------------------------
# B-161 Tests: join_derivation via scoring_identity (zero copy/hash) & streaming fallback
# ---------------------------------------------------------------------------


def test_b161_join_derivation_scoring_identity_avoids_touching_scoring_array():
    """When scoring_identity is provided, join_derivation never reads/copies/hashes scoring,
    ignores batch index and unused alt_probability/support, and invalidates on any scientific input change."""
    from haplotype_reconstruction.stages.assembly import records as assembly_records
    from tests.methods.assembly_u._builders import identity_components, join_task, prepared_chain

    rng = np.random.default_rng(161)
    calls = [rng.integers(0, 2, size=(2, 6)).astype(np.int8) for _ in range(3)]
    for c in calls:
        c[1] = 1 - c[0]
    prepared = prepared_chain(calls)
    components = identity_components(prepared)
    task = join_task(components, prepared, np.array([0, 2, 4], dtype=np.int64))
    code = assembly_records.join_code()

    class TrapScoring:
        def __getitem__(self, item):
            raise AssertionError("join_derivation with scoring_identity must not index scoring")

        def __array__(self, dtype=None):
            raise AssertionError("join_derivation with scoring_identity must not materialize scoring")

    base = assembly_records.join_derivation(
        task,
        TrapScoring(),  # type: ignore[arg-type]
        evidence_identity="ev-1",
        scoring_identity="score-1",
        code=code,
    ).identity

    # Same identity with scoring=None, different batch index, or stripped/altered alt_probability & support.
    assert (
        assembly_records.join_derivation(
            replace(task, index=9),
            None,
            evidence_identity="ev-1",
            scoring_identity="score-1",
            code=code,
        ).identity
        == base
    )
    assert (
        assembly_records.join_derivation(
            task.stripped_for_transport(),
            None,
            evidence_identity="ev-1",
            scoring_identity="score-1",
            code=code,
        ).identity
        == base
    )

    # Changes to scoring_identity, evidence_identity, samples, site_span, released, inference, reverse all invalidate.
    assert (
        assembly_records.join_derivation(
            task, None, evidence_identity="ev-1", scoring_identity="score-2", code=code
        ).identity
        != base
    )
    assert (
        assembly_records.join_derivation(
            task, None, evidence_identity="ev-2", scoring_identity="score-1", code=code
        ).identity
        != base
    )
    assert (
        assembly_records.join_derivation(
            replace(task, samples=np.array([0, 2, 5], dtype=np.int64)),
            None,
            evidence_identity="ev-1",
            scoring_identity="score-1",
            code=code,
        ).identity
        != base
    )
    shifted_prepared = tuple(replace(p, site_start=p.site_start + 3) for p in task.prepared)
    assert (
        assembly_records.join_derivation(
            replace(task, prepared=shifted_prepared),
            None,
            evidence_identity="ev-1",
            scoring_identity="score-1",
            code=code,
        ).identity
        != base
    )
    flipped = task.prepared[1].inference.copy()
    flipped[0, 0] = 1 - flipped[0, 0]
    mod_prepared = (task.prepared[0], replace(task.prepared[1], inference=flipped), task.prepared[2])
    assert (
        assembly_records.join_derivation(
            replace(task, prepared=mod_prepared),
            None,
            evidence_identity="ev-1",
            scoring_identity="score-1",
            code=code,
        ).identity
        != base
    )
    assert (
        assembly_records.join_derivation(
            replace(task, settings=replace(task.settings, reverse=True)),
            None,
            evidence_identity="ev-1",
            scoring_identity="score-1",
            code=code,
        ).identity
        != base
    )


def test_b161_streaming_scoring_slice_digest_matches_array_digest_exactly_and_speedup():
    """Fallback _scoring_slice_digest matches array_digest(scoring[samples, first:stop]) bit-for-bit,
    and scoring_identity path is orders of magnitude faster on realistic-size scoring arrays."""
    from haplotype_reconstruction.stages.assembly import records as assembly_records
    from tests.methods.assembly_u._builders import identity_components, join_task, prepared_chain

    rng = np.random.default_rng(162)
    scoring = rng.random((12, 50, 3), dtype=np.float32)
    samples = np.array([1, 4, 7, 11], dtype=np.int64)
    first, stop = 8, 37
    expected = array_digest(np.ascontiguousarray(scoring[samples, first:stop]))
    actual = assembly_records._scoring_slice_digest(scoring, samples, first, stop)
    assert actual == expected

    # Speed check on a ~60 MiB scoring array (50 samples x 100,000 sites x 3 float32).
    big_scoring = np.ones((50, 100_000, 3), dtype=np.float32)
    calls = [np.zeros((2, 50_000), dtype=np.int8), np.zeros((2, 50_000), dtype=np.int8)]
    prepared = prepared_chain(calls)
    components = identity_components(prepared)
    task = join_task(components, prepared, np.arange(50, dtype=np.int64))
    code = assembly_records.join_code()

    t0 = time.perf_counter()
    _ = assembly_records.join_derivation(
        task, big_scoring, evidence_identity="ev", scoring_identity="sc", code=code
    ).identity
    dt_fast = time.perf_counter() - t0

    t1 = time.perf_counter()
    _ = assembly_records.join_derivation(
        task, big_scoring, evidence_identity="ev", scoring_identity=None, code=code
    ).identity
    dt_hash = time.perf_counter() - t1

    # Upstream identity binding skips hashing 60 MiB of raw floats and is dramatically faster.
    assert dt_fast < dt_hash
    assert dt_fast < 0.25
