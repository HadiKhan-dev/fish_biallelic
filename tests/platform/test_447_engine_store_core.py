"""Regression and scaling tests for v4.47.0 engine/, store/, and core/ fixes.

Covers ACT-01 (T2-01/T2-02), ACT-19 (AUDIT-08 B6), ACT-23 (B1/B2), ACT-24 (B3),
ACT-25 (B4), ACT-51 (B5/B8/B9), ACT-59 (B7/L-34), T2-03, T2-05, T2-06, and T2-07.
"""

from __future__ import annotations

import dataclasses
import fcntl
import heapq
import logging
import math
import multiprocessing as mp
import os
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import numerics
from haplotype_reconstruction.engine import cpu, lanes, memory, runtime, scheduler, workers
from haplotype_reconstruction.engine.cooperation import Deferred
from haplotype_reconstruction.engine.graph import ResourceRequest, ResultRef, Task, TaskKey, resolve_results
from haplotype_reconstruction.store import codec, container, namespace, progress, slices, status_index
from haplotype_reconstruction.store import store as store_mod
from tests.methods.execution._worker_tasks import echo


def _patch_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cores: int = 4, pressure=(10, 1000, 990)) -> None:
    monkeypatch.setattr(scheduler, "configure_worker", lambda _cores: None)
    monkeypatch.setattr(scheduler, "current_settings", lambda: runtime.RunSettings(cores=cores))
    monkeypatch.setattr(scheduler, "affinity_cpus", lambda: cores)
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    if callable(pressure):
        monkeypatch.setattr(memory, "memory_pressure", pressure)
    else:
        monkeypatch.setattr(memory, "memory_pressure", lambda: pressure)


def _make_run(
    tasks: tuple[Task, ...],
    gov: memory.MemoryGovernor,
    *,
    cores: int = 4,
    in_process: bool = False,
    max_workers: int | None = 4,
    contig_lanes: int | None = None,
    chains: tuple[lanes.ChainPlan, ...] = (),
    priorities: dict[TaskKey, float] | None = None,
) -> scheduler._GraphRun:
    return scheduler._GraphRun(
        tasks=tasks,
        cores=cores,
        in_process=in_process,
        max_workers=max_workers,
        initial_results=None,
        priorities=priorities,
        serial_order=(),
        contig_lanes=contig_lanes,
        recycle_bytes=None,
        governor=gov,
        on_task=None,
        preload=(),
        chains=chains,
        dynamic=True,
        _session=None,
        retain_intermediates=False,
    )


def _make_group(cores: int, n_lanes: int, n_workers: int, chains: tuple[lanes.ChainPlan, ...] = ()):
    ctx = mp.get_context("fork")
    auth = lanes.LaneAuthority(ctx, cores=cores, lanes=n_lanes, processes=n_workers, chains=chains)
    handles = [workers._WorkerHandle(SimpleNamespace(pid=i + 1, exitcode=None), None, 1, ready=True) for i in range(n_workers)]
    sent: list[tuple[Any, ...]] = []
    group = SimpleNamespace(
        authority=auth,
        handles=handles,
        affinities={},
        free_worker=lambda aff, res=(), own=(): next(
            (i for i in (*own, *range(len(handles))) if i is not None and handles[i].idle and (aff is None or i not in group.affinities.values() or group.affinities.get(aff) == i)),
            None,
        ),
        pin=lambda aff, w: group.affinities.setdefault(aff, w) if aff is not None else None,
        claim=lambda w, k: setattr(handles[w], "busy", k),
        send=lambda w, action, tok, lane=0: sent.append((w, action.key, tok, lane)),
        release_idle=lambda: None,
        sent=sent,
    )
    return group, auth, handles


# ---------------------------------------------------------------------------
# ACT-01 (T2-01 P0 + T2-02 P1): store/container.py CRC retry & lock ordering
# ---------------------------------------------------------------------------


def test_act01_crc_retry_releases_index_lock_no_abba_deadlock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T2-01: reader hitting Format-2 CRC mismatch drops index.lock before LOCK_SH, avoiding AB-BA deadlock."""
    p = tmp_path / "abba.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1")
    info = cf.put("k1", {"payload": b"A" * 128})
    good_raw = p.read_bytes()
    bad_raw = bytearray(good_raw)
    bad_raw[info.payload_offset + info.stored_bytes // 2] ^= 0x01
    p.write_bytes(bytes(bad_raw))
    container.forget_index(p)

    idx = container._index(cf.path)
    writer_has_ex = threading.Event()
    reader_in_scan = threading.Event()
    real_scan = container._scan
    first_scan_done = threading.Event()

    def spy_scan(index, fd, size, path):
        if not first_scan_done.is_set():
            first_scan_done.set()
            reader_in_scan.set()
            assert writer_has_ex.wait(timeout=3.0)
        return real_scan(index, fd, size, path)

    monkeypatch.setattr(container, "_scan", spy_scan)

    # Writer holds LOCK_EX, waits until reader holds index.lock inside _scan, then blocks on index.lock,
    # repairs the payload (simulating a multi-RPC write finishing), and releases both locks.
    writer_err: list[BaseException] = []

    def writer() -> None:
        fd = os.open(p, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            writer_has_ex.set()
            assert reader_in_scan.wait(timeout=3.0)
            with idx.lock:
                os.pwrite(fd, good_raw, 0)
        except BaseException as exc:
            writer_err.append(exc)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    reader_out: list[Any] = []
    reader_err: list[BaseException] = []

    def reader() -> None:
        try:
            reader_out.append(cf.info("k1"))
        except BaseException as exc:
            reader_err.append(exc)

    tw = threading.Thread(target=writer)
    tr = threading.Thread(target=reader)
    tw.start()
    tr.start()
    tw.join(timeout=5.0)
    tr.join(timeout=5.0)
    assert not tw.is_alive() and not tr.is_alive(), "AB-BA deadlock between index.lock and LOCK_SH!"
    assert not writer_err and not reader_err
    assert reader_out and reader_out[0] is not None and reader_out[0].key == "k1"

    # Genuine persistent CRC corruption still raises ValueError and never deadlocks with a concurrent writer.
    p2 = tmp_path / "corrupt.ckpt"
    p2.write_bytes(bytes(bad_raw))
    cf2 = container.CheckpointFile(p2, kind="contig", name="c1")
    container.forget_index(p2)
    idx2 = container._index(cf2.path)
    monkeypatch.setattr(container, "_scan", real_scan)
    w2_has_ex = threading.Event()
    r2_in_scan = threading.Event()
    r2_once = threading.Event()

    def spy_scan2(index, fd, size, path):
        if not r2_once.is_set():
            r2_once.set()
            r2_in_scan.set()
            assert w2_has_ex.wait(timeout=3.0)
        return real_scan(index, fd, size, path)

    monkeypatch.setattr(container, "_scan", spy_scan2)

    def writer2() -> None:
        fd = os.open(p2, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            w2_has_ex.set()
            assert r2_in_scan.wait(timeout=3.0)
            with idx2.lock:
                pass
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    r2_err: list[BaseException] = []

    def reader2() -> None:
        try:
            cf2.keys()
        except BaseException as exc:
            r2_err.append(exc)

    tw2 = threading.Thread(target=writer2)
    tr2 = threading.Thread(target=reader2)
    tw2.start()
    tr2.start()
    tw2.join(timeout=5.0)
    tr2.join(timeout=5.0)
    assert not tw2.is_alive() and not tr2.is_alive()
    assert len(r2_err) == 1 and isinstance(r2_err[0], ValueError) and "record CRC mismatch" in str(r2_err[0])


def test_act01_refresh_reads_and_callers_use_safe_lock_sh_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T2-02: _refresh_reads retries once via LOCK_SH (re-running _data_end); LOCK_EX callers never retry."""
    p = tmp_path / "rr.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1")
    cf.put("k0", {"v": 0})
    size_k0 = p.stat().st_size
    info1 = cf.put("k1", {"v": b"B" * 256})
    good_raw = p.read_bytes()
    bad_raw = bytearray(good_raw)
    bad_raw[info1.payload_offset + 16] ^= 0x80
    p.write_bytes(bytes(bad_raw))
    container.forget_index(p)

    idx = container._index(cf.path)
    real_flock = fcntl.flock
    sh_calls: list[bool] = []

    # Simulate lagging st_size (stuck at size_k0) so _data_end must find k1 on both attempts.
    real_fstat = os.fstat
    target_ino = p.stat().st_ino

    def lagging_fstat(fd):
        st = real_fstat(fd)
        if st.st_ino == target_ino:
            return SimpleNamespace(
                st_dev=st.st_dev,
                st_ino=st.st_ino,
                st_size=size_k0,
                st_ctime_ns=st.st_ctime_ns,
                st_mtime_ns=st.st_mtime_ns,
            )
        return st

    def spy_flock_clean(fd, op):
        if op == fcntl.LOCK_SH:
            # Must NEVER hold index.lock while calling blocking LOCK_SH!
            sh_calls.append(idx.lock.locked())
            wfd = os.open(p, os.O_RDWR)
            try:
                os.pwrite(wfd, good_raw, 0)
            finally:
                os.close(wfd)
        return real_flock(fd, op)

    monkeypatch.setattr(fcntl, "flock", spy_flock_clean)
    monkeypatch.setattr(os, "fstat", lagging_fstat)
    cf._refresh_reads()
    monkeypatch.undo()
    assert sh_calls == [False], f"expected 1 LOCK_SH with index.lock unlocked, got {sh_calls}"
    assert "k1" in idx.records

    # LOCK_EX caller (_refresh with allow_lock_retry=False) must NOT call LOCK_SH on CRC mismatch.
    p.write_bytes(bytes(bad_raw))
    container.forget_index(p)
    sh_calls.clear()

    def count_sh(fd, op):
        if op == fcntl.LOCK_SH:
            sh_calls.append(True)
        return real_flock(fd, op)

    monkeypatch.setattr(fcntl, "flock", count_sh)
    fd = os.open(p, os.O_RDWR)
    try:
        idx_locked = container._index(cf.path)
        with idx_locked.lock, pytest.raises(ValueError, match="record CRC mismatch"):
            cf._refresh(idx_locked, fd, allow_lock_retry=False)
    finally:
        os.close(fd)
    assert sh_calls == []

    # NamespacedFile._lookup_many and status_index.save_index also release index.lock around LOCK_SH.
    for mode in ("ns", "status"):
        p.write_bytes(bytes(bad_raw))
        container.forget_index(p)
        sh_calls.clear()
        idx_cur = container._index(cf.path)

        def repair_sh(fd, op, _idx=idx_cur):
            if op == fcntl.LOCK_SH:
                sh_calls.append(_idx.lock.locked())
                wfd = os.open(p, os.O_RDWR)
                try:
                    os.pwrite(wfd, good_raw, 0)
                finally:
                    os.close(wfd)
            return real_flock(fd, op)

        monkeypatch.setattr(fcntl, "flock", repair_sh)
        if mode == "ns":
            loc = namespace.StoreLocation(str(tmp_path), "exp1", keys=("k1",), manifest_fields={})
            nf = namespace.NamespacedFile(p, kind="contig", name="c1", location=loc)
            res = nf._lookup_many(("k0",))
            assert res["k0"] is not None
        else:
            status_index.save_index(cf)
        assert sh_calls == [False], f"{mode}: LOCK_SH state {sh_calls}"


# ---------------------------------------------------------------------------
# ACT-19 (AUDIT-08 B6): store/slices.py multi-array LRU cache
# ---------------------------------------------------------------------------


def test_act19_slices_multi_array_lru_prevents_thrash_and_caps_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B6: alternating gathers across multiple open array groups do not thrash a 1-chunk cache; cap is enforced."""
    chunk = 4096
    monkeypatch.setattr(codec, "_CHUNK_BYTES", chunk)
    monkeypatch.setattr(codec, "_DIRECT_BUFFER_BYTES", 2048)
    monkeypatch.setattr(slices, "CACHE_BYTES", chunk)

    rng = np.random.default_rng(447)
    # 3 distinct multi-chunk groups: 16 rows x 512 int32 = 32768 bytes each (8 chunks of 4096 B).
    arrays = {name: rng.integers(0, 1000, size=(16, 512), dtype=np.int32) for name in ("a", "b", "c")}
    cf = container.CheckpointFile(tmp_path / "multi.ckpt", kind="contig", name="c1")
    cf.put("ev", arrays)

    misses = 0
    real_decomp = codec._decompress_into

    def count_decomp(*args, **kwargs):
        nonlocal misses
        misses += 1
        return real_decomp(*args, **kwargs)

    with cf.open_arrays("ev", ("a", "b", "c")) as reader:
        assert reader._n_groups == 3
        monkeypatch.setattr(codec, "_decompress_into", count_decomp)
        # Alternate 20 block gathers over rows 0..1 (1 chunk per array): 3 misses total, not 60!
        for blk in range(20):
            cols = slice(blk * 8, (blk + 1) * 8)
            for name in ("a", "b", "c"):
                got = reader[name].gather(slice(0, 2), cols)
                assert_array_equal(got, arrays[name][0:2, cols])  # exact: stored and read back
        assert misses == 3
        assert reader.cache_bytes <= 3 * chunk
    monkeypatch.setattr(codec, "_decompress_into", real_decomp)

    # 2 arrays of 2 chunks each (4 rows x 512 int32 = 8192 B): alternating full-row gathers preserve peer's 1 chunk;
    # under the default scaled budget, sweeping only 'a' must NOT hoard 'b''s slot beyond max(base, group_peak) = chunk
    # (ADV47-10-01), while explicit cache_bytes=2*chunk lets 'a' absorb both chunks once 'b' ages past protect_window.
    pair = {name: rng.integers(0, 100, size=(4, 512), dtype=np.int32) for name in ("a", "b")}
    cf2 = container.CheckpointFile(tmp_path / "pair.ckpt", kind="contig", name="c1")
    cf2.put("ev", pair)
    misses = 0
    with cf2.open_arrays("ev", ("a", "b")) as reader:
        monkeypatch.setattr(codec, "_decompress_into", count_decomp)
        for blk in range(4):
            cols = slice(blk * 4, (blk + 1) * 4)
            assert_array_equal(reader["a"].gather(slice(0, 4), cols), pair["a"][:, cols])
            assert_array_equal(reader["b"].gather(slice(0, 4), cols), pair["b"][:, cols])
        # First block loads 4 chunks; each subsequent block hits 1 of 2 chunks per array (2 misses/blk) -> 10 <= 12 (vs 16 naive).
        assert misses <= 10, f"expected peer-preserving eviction (<=10 misses), got {misses}"
        # Sweep only 'a' repeatedly: 'a' remains capped at 1 chunk (chunk bytes) and preserves 'b''s resident chunk.
        ga, gb = reader["a"].group, reader["b"].group
        for blk in range(10):
            cols = slice(blk * 4, (blk + 1) * 4)
            assert_array_equal(reader["a"].gather(slice(0, 4), cols), pair["a"][:, cols])
            assert reader._group_bytes.get(ga, 0) <= chunk
        assert reader._group_counts.get(gb, 0) == 1
    misses = 0
    with cf2.open_arrays("ev", ("a", "b"), cache_bytes=2 * chunk) as reader:
        monkeypatch.setattr(codec, "_decompress_into", count_decomp)
        assert_array_equal(reader["b"].gather(slice(0, 2), slice(0, 4)), pair["b"][0:2, 0:4])
        before_a = misses
        for blk in range(10):
            cols = slice(blk * 4, (blk + 1) * 4)
            assert_array_equal(reader["a"].gather(slice(0, 4), cols), pair["a"][:, cols])
        assert misses - before_a <= 5
        assert reader._group_counts.get(reader["a"].group, 0) == 2

    # Opening > _MAX_CACHE_GROUPS distinct arrays caps the scaled budget at _MAX_CACHE_GROUPS * CHUNK.
    many = {f"g{i}": rng.integers(0, 10, size=(4, 256), dtype=np.int32) for i in range(10)}
    cf3 = container.CheckpointFile(tmp_path / "many.ckpt", kind="contig", name="c1")
    cf3.put("ev", many)
    with cf3.open_arrays("ev", tuple(many)) as reader:
        assert reader._effective_cache_bytes() == slices._MAX_CACHE_GROUPS * chunk
        for name in many:
            reader[name].gather(slice(0, 1), slice(0, 4))
            assert reader.cache_bytes <= slices._MAX_CACHE_GROUPS * chunk


# ---------------------------------------------------------------------------
# ACT-25 (AUDIT-08 B4): core/numerics.py expansion_sum / ordered_sum
# ---------------------------------------------------------------------------


def test_act25_expansion_sum_nonfinite_linear_and_semantics() -> None:
    """B4: non-finite values and overflow stay O(M) and preserve NaN/±inf/-0.0 semantics."""
    assert math.isnan(numerics.expansion_sum(np.array([math.inf, math.nan])))
    assert math.isnan(numerics.expansion_sum(np.array([math.nan, math.inf])))
    assert math.isnan(numerics.expansion_sum(np.array([math.inf, -math.inf])))
    assert numerics.expansion_sum(np.array([-math.inf, 1.0, 2.0])) == -math.inf
    assert math.isnan(numerics.expansion_sum(np.array([1e308, 1e308, -math.inf])))
    assert numerics.expansion_sum(np.array([1e308, 1e308, 1.0])) == math.inf
    neg_zero = numerics.expansion_sum(np.array([-0.0]))
    assert neg_zero == 0.0 and math.copysign(1.0, neg_zero) == -1.0  # exact signed zero contract

    # ordered_sum along axis preserves math.fsum semantics for special values & exceptions.
    mat = np.array([[math.inf, math.nan, 1.0], [-math.inf, 2.0, 3.0], [math.inf, 2.0, 3.0]])
    out = numerics.ordered_sum(mat, axis=1)
    assert math.isnan(out[0]) and out[1] == -math.inf and out[2] == math.inf
    with pytest.raises(ValueError, match="-inf \\+ inf"):
        numerics.ordered_sum(np.array([[math.inf, -math.inf, 1.0]]), axis=1)
    with pytest.raises(OverflowError):
        numerics.ordered_sum(np.array([[1e308, 1e308, -1e308]]), axis=1)

    # Exact cancellation matches math.fsum.
    vec = np.array([1.0, 1e100, 1.0, -1e100], dtype=np.float64)
    # Well above float64 ULP drift, verifying full cancellation accuracy (AGENTS.md §2.6).
    assert_allclose(numerics.expansion_sum(vec), math.fsum(vec.tolist()), rtol=1e-9, atol=1e-10)

    # Scaling check: 50,000-element rows starting with -inf or NaN finish in linear time (not O(M^2)).
    m = 50_000
    row_inf = np.ones((2, m), dtype=np.float64)
    row_inf[0, 0] = -math.inf
    row_inf[1, 0] = math.nan
    t0 = time.perf_counter()
    res = numerics.ordered_sum(row_inf, axis=1)
    elapsed = time.perf_counter() - t0
    assert res[0] == -math.inf and math.isnan(res[1])
    assert elapsed < 2.0, f"non-finite ordered_sum (M={m}) took {elapsed:.3f}s (expected linear)"


# ---------------------------------------------------------------------------
# ACT-51 B9: store/codec.py unordered _ChunkPipeline
# ---------------------------------------------------------------------------


def test_act51_b9_chunk_pipeline_unordered_skips_entries_deque() -> None:
    """B9: unordered _ChunkPipeline never populates self.entries while retiring all chunks and honoring finish()."""
    done: list[int] = []
    pipe = codec._ChunkPipeline(nthreads=2, ordered=False)
    try:
        for i in range(60):
            pipe.add(lambda x, *, nthreads=1, borrow=False: x * 3, (i,), 16, done.append)
            assert len(pipe.entries) == 0
        pipe.finish()
        assert len(pipe.entries) == 0 and pipe.bytes == 0
    finally:
        pipe.close()
    assert sorted(done) == [i * 3 for i in range(60)]

    ordered_done: list[int] = []
    opipe = codec._ChunkPipeline(nthreads=2, ordered=True)
    try:
        for i in range(20):
            opipe.add(lambda x, *, nthreads=1, borrow=False: x, (i,), 16, ordered_done.append)
        opipe.finish()
    finally:
        opipe.close()
    assert ordered_done == list(range(20))


# ---------------------------------------------------------------------------
# ACT-51 B8: store/container.py per-container .gc/ subdir & unlink on error
# ---------------------------------------------------------------------------


def test_act51_b8_group_commit_subdir_layout_and_exception_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B8: GC staging lives under .<name>.gc/, CheckpointStore allows .run.ckpt.gc/, req_path unlinked on error."""
    st = store_mod.CheckpointStore(tmp_path / "run_root")
    st.bind_layout()
    rf = st.run
    rf.put("seed", {"v": 0})
    gc_dir = Path(rf.path).with_name(f".{os.path.basename(rf.path)}.gc")
    # Uncontended put never creates the .gc/ subdirectory.
    assert not gc_dir.exists()

    # CheckpointStore accepts .run.ckpt.gc/ as a valid store-owned subdirectory.
    gc_dir.mkdir()
    store_mod.CheckpointStore(st.root).check_layout()

    # Contended peer interrupted by an exception unlinks its req_path in finally:.
    cf = st.contig("c1")
    cf.put("seed", {"v": 0})
    c_gc_dir = Path(cf.path).with_name(f".{os.path.basename(cf.path)}.gc")
    # Plant a sibling .claim file in contigs/ and confirm scandir is scoped strictly to c_gc_dir.
    claim_stub = Path(cf.path).with_name(".c1.ckpt.stale.claim")
    claim_stub.write_bytes(b"")
    scanned_dirs: list[str] = []
    real_scandir = os.scandir

    def spy_scandir(path="."):
        scanned_dirs.append(os.fspath(path))
        return real_scandir(path)

    fd = os.open(cf.path, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    real_sleep = time.sleep

    def boom_sleep(_dt: float) -> None:
        raise KeyboardInterrupt("aborted")

    try:
        monkeypatch.setattr(time, "sleep", boom_sleep)
        with pytest.raises(KeyboardInterrupt, match="aborted"):
            cf.put("aborted_key", {"v": 1})
        monkeypatch.setattr(time, "sleep", real_sleep)
        assert c_gc_dir.is_dir()
        assert not [n for n in os.listdir(c_gc_dir) if n.endswith(".req.tmp") or n.endswith(".done.tmp")]
        assert not [n for n in os.listdir(Path(cf.path).parent) if ".gc." in n]

        monkeypatch.setattr(os, "scandir", spy_scandir)
        cf._execute_group_locked(fd, container._index(cf.path), (), False, sweep_peers=True)
        assert scanned_dirs == [str(c_gc_dir)]
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# ---------------------------------------------------------------------------
# ACT-59 (AUDIT-08 B7): store/progress.py 2-hex sharding & skip listdir
# ---------------------------------------------------------------------------


def test_act59_progress_sharding_and_clear_skips_listdir_when_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B7: progress paths shard under stem[:2]/; clear() skips os.listdir when neither written nor loaded."""
    ckpt = tmp_path / "c1.ckpt"
    up = progress.UnitProgress(ckpt, "blk/0", "id-1", interval=0.0)
    shard = os.path.dirname(up.state_path)
    base = os.path.basename(up.state_path)
    assert os.path.dirname(shard) == progress.progress_directory(ckpt)
    assert len(os.path.basename(shard)) == 2 and base.startswith(os.path.basename(shard))
    assert os.path.dirname(up.records_path) == shard

    # Even if the shard directory exists, untouched clear() does zero os.listdir calls.
    os.makedirs(shard, exist_ok=True)
    calls: list[str] = []
    real_listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda d: (calls.append(os.fspath(d)), real_listdir(d))[1])
    up.clear()
    assert calls == []

    # After take() (_loaded=True), clear() cleans orphan .tmp and removes empty shard dir.
    orphan = Path(up.state_path + ".node.1.2.abcd.tmp")
    orphan.write_bytes(b"half")
    assert up.take("x") is None
    up.clear()
    assert len(calls) == 1
    assert not orphan.exists()
    assert not os.path.exists(shard)


# ---------------------------------------------------------------------------
# T2-06: engine/graph.py resolve_results nested mutable isolation
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _MutBox:
    ref: Any
    items: list[Any]


@dataclasses.dataclass(frozen=True)
class _ImmBox:
    ref: Any
    tag: str


def test_t2_06_resolve_results_isolates_nested_mutables_and_memoizes_immutables() -> None:
    """T2-06: nested list/dict inside shared list/tuple/dict/changed dataclass are never aliased; DAG stays O(N)."""
    outer = [[1]]
    r1 = resolve_results((outer, outer), {})
    assert r1 == ([[1]], [[1]]) and r1[0] is not r1[1] and r1[0][0] is not r1[1][0] and r1[0][0] is not outer[0]

    tup = ([1],)
    r2 = resolve_results((tup, tup), {})
    assert r2 == (([1],), ([1],)) and r2[0][0] is not r2[1][0] and r2[0][0] is not tup[0]

    dct = {"a": [1]}
    r3 = resolve_results((dct, dct), {})
    assert r3 == ({"a": [1]}, {"a": [1]}) and r3[0]["a"] is not r3[1]["a"]

    k = TaskKey("s", "u", "c1")
    box = _MutBox(ResultRef(k), [{"x": 1}])
    r4 = resolve_results((box, box), {k: 7})
    assert r4[0] == _MutBox(7, [{"x": 1}]) and r4[0] is not r4[1]
    assert r4[0].items is not r4[1].items and r4[0].items[0] is not r4[1].items[0] and r4[0].items is not box.items

    # Unchanged dataclass stays untouched/memoized; resolved ResultRef payload is not cloned.
    unch = _MutBox(1, [2])
    ru = resolve_results((unch, unch), {})
    assert ru[0] is unch and ru[1] is unch
    leaf_list = [99]
    rl = resolve_results((ResultRef(k), ResultRef(k)), {k: leaf_list})
    assert rl[0] is leaf_list and rl[1] is leaf_list

    # Pure immutable diamond DAG of depth 40 stays linear and shares resolved immutable objects.
    node: Any = _ImmBox(ResultRef(k), "ok")
    for _ in range(40):
        node = (node, node)
    t0 = time.perf_counter()
    rd = resolve_results(node, {k: 42})
    assert time.perf_counter() - t0 < 0.05
    cur = rd
    for _ in range(40):
        assert cur[0] is cur[1]
        cur = cur[0]
    assert cur == _ImmBox(42, "ok")


# ---------------------------------------------------------------------------
# ACT-51 B5: engine/{cpu,lanes,scheduler}.py batched refresh & parity
# ---------------------------------------------------------------------------


def test_act51_b5_lanes_refresh_parity_reclaim_incremental_and_lend_idle_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B5: single-snapshot refresh() matches sequential _grow_locked; _reclaim_idle calls available() once; lend_idle batches."""
    ctx = mp.get_context("fork")
    rng = random.Random(44751)
    for trial in range(40):
        n_lanes = rng.randint(2, 6)
        budget = rng.randint(n_lanes, n_lanes * 4)
        prop = bool(trial % 2)
        chains = tuple(lanes.ChainPlan(f"c{i}", float(rng.randint(1, 20)), ()) for i in range(n_lanes)) if prop else ()
        a_new = lanes.LaneAuthority(ctx, cores=budget, lanes=n_lanes, processes=n_lanes, chains=chains)
        a_ref = lanes.LaneAuthority(ctx, cores=budget, lanes=n_lanes, processes=n_lanes, chains=chains)
        for i in range(n_lanes):
            owner = f"c{i}"
            a_new.owners[owner] = i
            a_ref.owners[owner] = i
            claim = rng.randint(0, max(1, budget // n_lanes))
            lent = rng.choice((-1, 0, 1)) if claim > 0 else rng.choice((-1, 0))
            fl = rng.randint(0, max(0, budget // n_lanes))
            want = rng.choice((0, rng.randint(1, budget)))
            claimed_cnt = rng.randint(0, claim)
            for a in (a_new, a_ref):
                a.state.claims[i] = claim
                a.state.held[i] = claimed_cnt
                a.state.lent[i] = lent
                a.state.floors[i] = fl
                a.state.wants[i] = want
                a.groups[i].claimed.get_obj().value = claimed_cnt
                a.groups[i].active.get_obj().value = 1 if claimed_cnt > 0 else 0
                if prop:
                    w = chains[i].weight
                    a.state.weights[i] = w if w >= a.state.threshold else 0.0

        a_new.refresh()
        for i in sorted(a_ref.owners.values()):
            grp = a_ref.groups[i]
            if a_ref.state.claims[i] <= 0 or (
                a_ref.state.lent[i] == 1 and a_ref._lane_idle(i) and int(a_ref.state.floors[i]) == 0
            ):
                continue
            with a_ref._try_lock(i):
                _, total = a_ref.seats[i]._grow_locked(cpu.read_counter(grp.claimed))
                grp._set_total_locked(total)
        assert list(a_new.state.claims) == list(a_ref.state.claims), f"trial {trial}"
        assert list(a_new.state.lent) == list(a_ref.state.lent), f"trial {trial}"
        assert [cpu.read_counter(g.total) for g in a_new.groups] == [cpu.read_counter(g.total) for g in a_ref.groups]

    # Single-snapshot steady-state refresh calls _compute_shares_locked once across all 8 lanes.
    a8 = lanes.LaneAuthority(ctx, cores=16, lanes=8, processes=8, chains=())
    for i in range(8):
        a8.acquire(f"c{i}", minimum=1)
    share_calls = 0
    orig_compute = cpu.LeaseState._compute_shares_locked

    def spy_compute(self, *args, **kwargs):
        nonlocal share_calls
        share_calls += 1
        return orig_compute(self, *args, **kwargs)

    monkeypatch.setattr(cpu.LeaseState, "_compute_shares_locked", spy_compute)
    a8.refresh()
    assert share_calls == 1

    # _reclaim_idle calls state.available() at most once and updates shortfall incrementally.
    avail_calls = 0
    orig_avail = cpu.LeaseState.available

    def spy_avail(self, idx):
        nonlocal avail_calls
        avail_calls += 1
        return orig_avail(self, idx)

    monkeypatch.setattr(cpu.LeaseState, "available", spy_avail)
    for i in range(8):
        a8.state.floors[i] = 0
        a8.state.claims[i] = 2
    a8._reclaim_idle(0, 7)
    assert avail_calls == 1
    assert a8.state.claims[1] == 0 and a8.state.claims[2] == 0 and a8.state.claims[3] == 1

    # lend_idle(..., refresh=False) defers refresh().
    ref_calls = 0
    orig_refresh = a8.refresh
    monkeypatch.setattr(a8, "refresh", lambda: (ref_calls_inc(), orig_refresh())[1])

    def ref_calls_inc():
        nonlocal ref_calls
        ref_calls += 1

    a8.lend_idle("c4", refresh=False)
    a8.lend_idle("c5", refresh=False)
    assert ref_calls == 0
    a8.lend_idle("c6", refresh=True)
    assert ref_calls == 1


# ---------------------------------------------------------------------------
# ACT-24 (AUDIT-08 B3): engine/{memory,workers,scheduler}.py
# ---------------------------------------------------------------------------


def test_act24_memory_slot_hint_watermarks_reserved_list_and_waiter_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B3: held carries _slot for O(1) start(); _T_HIGH/_W_HIGH shrink tightly; _RES_HEAD & _W_HEAD_SLOT stay exact."""
    live_box = [100]
    _patch_env(monkeypatch, tmp_path, cores=4, pressure=lambda: (live_box[0], 1000, 1000 - live_box[0]))
    coord = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    worker_gov = memory.MemoryGovernor.attach(coord.handle)
    try:
        # 1. AdmissionToken.held includes _slot; attached start() uses hint without calling np.flatnonzero.
        tok = coord.request(label="s.u", queued=True, outer=True)
        assert tok.poll(fresh=True)
        assert len(tok.held) == 3 and tok.held[2] == tok._slot
        flat_calls = 0
        real_fnz = np.flatnonzero

        def spy_fnz(*args, **kwargs):
            nonlocal flat_calls
            flat_calls += 1
            return real_fnz(*args, **kwargs)

        monkeypatch.setattr(memory.np, "flatnonzero", spy_fnz)
        worker_gov.start(tok.held[0], slot=tok.held[2])
        assert flat_calls == 0
        assert int(coord._ledger.t_state[tok._slot]) == memory.RUNNING
        assert len(worker_gov._slots) == 0
        tok.release()

        # Legacy 2-tuple / stale slot hint still succeeds via fallback.
        tok2 = coord.request(label="s.u", queued=True, outer=True)
        assert tok2.poll(fresh=True)
        worker_gov.start(tok2.id, slot=99999)
        assert flat_calls >= 1
        assert int(coord._ledger.t_state[tok2._slot]) == memory.RUNNING
        tok2.release()
        monkeypatch.setattr(memory.np, "flatnonzero", real_fnz)

        # 2. _T_HIGH and _W_HIGH shrink tightly back to 0 under randomized out-of-order alloc/free.
        ledger = coord._ledger
        rng = random.Random(44724)
        for table, high_i in (("tokens", memory._T_HIGH), ("waiters", memory._W_HIGH)):
            live_slots: list[int] = []
            ids = ledger.t_id if table == "tokens" else ledger.w_id
            with ledger.locked() as h:
                for step in range(400):
                    if live_slots and rng.random() < 0.48:
                        s = live_slots.pop(rng.randrange(len(live_slots)))
                        ledger._free_slot(table, s)
                    else:
                        s = ledger._alloc_slot(table)
                        assert ids[s] == 0
                        ids[s] = step + 100
                        live_slots.append(s)
                    want_hi = (max(live_slots) + 1) if live_slots else 0
                    assert int(h[high_i]) == want_hi
                for s in live_slots:
                    ledger._free_slot(table, s)
                assert int(h[high_i]) == 0

        # 3. _active_reserved_bytes tracks decaying reservations and unlinks/clears expired entries.
        r_tok = coord.request(label="s.r", queued=False, outer=True, working_set_bytes=200)
        assert r_tok.poll(fresh=True)
        with ledger.locked() as h:
            assert int(h[memory._ACTIVE_RESERVED]) == 1
            granted_ns = int(ledger.t_granted[r_tok._slot])
            assert coord._active_reserved_bytes(granted_ns) == 200
            half = coord._active_reserved_bytes(granted_ns + memory._RESERVATION_DECAY_NS // 2)
            assert 99 <= half <= 101
            ledger.t_state[r_tok._slot] = memory.SUSPENDED
            assert coord._active_reserved_bytes(granted_ns) == 0
            ledger.t_state[r_tok._slot] = memory.RUNNING
            assert coord._active_reserved_bytes(granted_ns + memory._RESERVATION_DECAY_NS + 1) == 0
            assert int(h[memory._ACTIVE_RESERVED]) == 0 and int(h[memory._RES_HEAD]) == 0
        r_tok.release()

        # 4. Cached _W_HEAD_SLOT matches (max depth, min id) across depth, stale, and refresh.
        live_box[0] = 950
        with ledger.locked() as h:
            h[memory._LIVE_BYTES] = 950
        w_lo = coord.request(label="s.w", depth=0, outer=True, working_set_bytes=0)
        w_hi = coord.request(label="s.w", depth=1, outer=True, working_set_bytes=0)
        blocker = coord.request(label="s.b", depth=0, outer=True, working_set_bytes=0)
        assert blocker.poll(fresh=True)  # forced (no active task)
        assert not w_lo.poll(fresh=True)
        assert int(ledger.h[memory._W_HEAD_SLOT]) == w_lo._waiter + 1
        assert not w_hi.poll(fresh=True)
        assert int(ledger.h[memory._W_HEAD_SLOT]) == w_hi._waiter + 1
        # Mark w_hi stale -> polling w_lo switches head to w_lo.
        with ledger.locked():
            ledger.w_polled[w_hi._waiter] = 0
        assert not w_lo.poll(fresh=True)
        assert int(ledger.h[memory._W_HEAD_SLOT]) == w_lo._waiter + 1
        # Refreshing w_hi puts it back at head.
        assert not w_hi.poll(fresh=True)
        assert int(ledger.h[memory._W_HEAD_SLOT]) == w_hi._waiter + 1
        w_hi.release()
        assert int(ledger.h[memory._W_HEAD_SLOT]) == 0
        w_lo.release()
        blocker.release()
        assert int(ledger.h[memory._W_HIGH]) == 0
    finally:
        worker_gov.close()
        coord.close()


# ---------------------------------------------------------------------------
# ACT-23 (B1/B2), ACT-24 (B3 scheduler), T2-03, T2-05, T2-07: engine/scheduler.py
# ---------------------------------------------------------------------------


def test_act23_b1_refresh_lanes_skips_heap_drain_when_floors_saturated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: refresh_lanes does 0 floor-loop pops when total_floors == cores and skips oversized min_cores buckets."""
    _patch_env(monkeypatch, tmp_path, cores=4)
    gov = memory.MemoryGovernor.create(memory_limit=10_000, diagnostic_directory=tmp_path)
    try:
        tasks = tuple(
            Task(TaskKey("discover", f"b:{i:04d}", "c0"), echo, (i,), resources=ResourceRequest(1, 1, cost=float(i)))
            for i in range(1500)
        )
        run = _make_run(tasks, gov, cores=2, max_workers=4, contig_lanes=1)
        assert run.prepare()
        group, auth, handles = _make_group(2, 1, 4)
        run.group = group
        for r_idx in (0, 1):
            k = tasks[r_idx].key
            tok = gov.request(label="discover.b", queued=True, outer=True)
            assert tok.poll(fresh=True)
            run._remove_pending(k)
            run.running[k] = r_idx
            run.requests[k] = tok
            handles[r_idx].busy = k
            lane = auth.acquire(run.owners[k], minimum=1)
            assert lane is not None
            run.assigned_lanes[k] = lane
        run.refresh_lanes()

        pops = 0
        orig_pop = heapq.heappop

        def spy_pop(h):
            nonlocal pops
            pops += 1
            return orig_pop(h)

        monkeypatch.setattr(scheduler.heapq, "heappop", spy_pop)
        run._lanes_dirty = True
        run.refresh_lanes()
        # With total_floors == cores == 2 and 1,498 ready tasks, floor reservation must not drain the bucket!
        assert pops < 10, f"expected O(1) pops on saturated refresh_lanes, got {pops}"

        # With total_floors == cores - 1 (2 of 3), a peer owner's bucket of min_cores=2 tasks (2 + 2 > 3) is skipped
        # in O(1) without draining (warm one refresh_lanes pass first so initial stale _kind_heaps entries are purged).
        monkeypatch.setattr(scheduler.heapq, "heappop", orig_pop)
        big_tasks = tuple(
            Task(TaskKey("discover", f"w:{i:04d}", "c1"), echo, (i,), affinity="c1", resources=ResourceRequest(2, 2, cost=float(i)))
            for i in range(500)
        )
        run_b = _make_run(big_tasks, gov, cores=3, max_workers=4, contig_lanes=2)
        assert run_b.prepare()
        gb, ab, hb = _make_group(3, 2, 4)
        run_b.group = gb
        k_r = TaskKey("discover", "r0", "c0")
        run_b.indexed[k_r] = Task(k_r, echo, (0,), affinity="c0", resources=ResourceRequest(2, 2))
        run_b.owners[k_r] = "c0"
        tr = gov.request(label="discover.r", outer=True)
        assert tr.poll(fresh=True)
        run_b.running[k_r] = 0
        run_b._set_request(k_r, tr)
        hb[0].busy = k_r
        run_b.assigned_lanes[k_r] = ab.acquire("c0", minimum=2)  # type: ignore[assignment]
        ab.acquire("c1", minimum=1)
        run_b.refresh_lanes()
        pops = 0
        monkeypatch.setattr(scheduler.heapq, "heappop", spy_pop)
        run_b._lanes_dirty = True
        run_b.refresh_lanes()
        assert pops < 10, f"expected O(1) pops skipping min_cores=2 bucket, got {pops}"
        tr.release()
        run_b.progress.close()
    finally:
        for tok in list(run.requests.values()):
            tok.release()
        run.progress.close()
        gov.close()


def test_act23_b2_and_b3_ws_skip_and_o1_waiters_below_soft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B2/B3: decreasing-ws tasks above soft headroom create O(1) waiters and skip buckets without draining."""
    _patch_env(monkeypatch, tmp_path, cores=4, pressure=(100, 1000, 900))  # soft = 900, headroom = 800
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    run2 = None
    try:
        # 400 uniform huge-ws tasks + 1 small-ws task in another log2 bin (ws=50 < 800).
        huge = [
            Task(TaskKey("discover", f"h:{i:04d}", "c0"), echo, (i,), resources=ResourceRequest(1, 1, 1200, cost=float(500 - i)))
            for i in range(400)
        ]
        small = Task(TaskKey("discover", "s:0", "c0"), echo, (0,), resources=ResourceRequest(1, 1, 50, cost=1.0))
        tasks = tuple([*huge, small])
        run = _make_run(tasks, gov, cores=4, max_workers=4, contig_lanes=1)
        assert run.prepare()
        group, auth, handles = _make_group(4, 1, 4)
        run.group = group
        k_run = TaskKey("discover", "run", "c0")
        t_run = Task(k_run, echo, (0,), resources=ResourceRequest(1, 1, 0))
        run.indexed[k_run] = t_run
        run.owners[k_run] = None
        tok_r = gov.request(label="discover.run", queued=False, outer=True, working_set_bytes=0)
        assert tok_r.poll(fresh=True)
        run.running[k_run] = 0
        run._set_request(k_run, tok_r)
        handles[0].busy = k_run
        run.assigned_lanes[k_run] = auth.acquire(None, minimum=1)  # type: ignore[assignment]

        pops = 0
        orig_pop = heapq.heappop

        def spy_pop(h):
            nonlocal pops
            pops += 1
            return orig_pop(h)

        run.refresh_lanes()
        monkeypatch.setattr(scheduler.heapq, "heappop", spy_pop)
        dispatched, _ = run.dispatch_pass()
        assert dispatched is True
        assert small.key in run.running
        assert len(run._memory_blocked) == 1
        assert int(gov._ledger.h[memory._WAITING]) == 1
        assert pops < 40, f"expected O(1) bucket skip across 400 huge-ws tasks, got {pops} pops"

        # Verify decreasing-ws sequence (950, 949, ..., 851) also creates only 1 waiter via _refused_headroom.
        dec_tasks = tuple(
            Task(TaskKey("d", f"t:{i:03d}", "c0"), echo, (i,), resources=ResourceRequest(1, 1, 950 - i, cost=float(200 - i)))
            for i in range(100)
        )
        run2 = _make_run(dec_tasks, gov, cores=4, max_workers=4, contig_lanes=1)
        assert run2.prepare()
        g2, a2, h2 = _make_group(4, 1, 4)
        run2.group = g2
        run2.indexed[k_run] = t_run
        run2.owners[k_run] = None
        run2.running[k_run] = 0
        run2._set_request(k_run, tok_r)
        h2[0].busy = k_run
        run2.assigned_lanes[k_run] = a2.acquire(None, minimum=1)  # type: ignore[assignment]
        monkeypatch.setattr(scheduler.heapq, "heappop", orig_pop)
        run2.refresh_lanes()
        dispatched2, _ = run2.dispatch_pass()
        assert not dispatched2
        assert len(run2._memory_blocked) == 1

        # All-blocked owner is skipped in O(1) inside _effective_lane_cap_fast.
        blk_tasks = tuple(
            Task(TaskKey("b", f"k:{i:03d}", "c1"), echo, (i,), affinity="c1", resources=ResourceRequest(1, 1, 0))
            for i in range(300)
        )
        run3 = _make_run(blk_tasks, gov, cores=4, max_workers=4, contig_lanes=None)
        assert run3.prepare()
        run3._sync_ready()
        run3._memory_blocked.update(t.key for t in blk_tasks)  # direct set mutation tests lazy resync
        run3._max_lanes = 4
        run3.lanes = 1
        pops = 0
        monkeypatch.setattr(scheduler.heapq, "heappop", spy_pop)
        cap = run3._effective_lane_cap_fast(set(), 0, 1000, False)
        assert cap == 1 and pops < 10, f"expected O(1) skip for all-blocked owner, got cap={cap} pops={pops}"
        run3.progress.close()
    finally:
        for r in (run, run2):
            if r is None:
                continue
            for tok in list(r.requests.values()):
                tok.release()
            r.progress.close()
        gov.close()



def test_t2_03_older_head_of_line_waiter_is_never_starved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T2-03: older waiter B (id < A.id) is never skipped behind unrequested A2, blocked A2, cross-pass gate, or count_arrivals."""
    _patch_env(monkeypatch, tmp_path, cores=4, pressure=(950, 1000, 50))
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        # Case 1 & 3: A (ws=100, cost=30), A2 (ws=0, cost=20), B (ws=0, cost=10, older waiter id).
        k_a = TaskKey("s", "a", "c0")
        k_a2 = TaskKey("s", "a2", "c0")
        k_b = TaskKey("s", "b", "c0")
        tasks = (
            Task(k_a, echo, (1,), resources=ResourceRequest(1, 1, 100, cost=30.0)),
            Task(k_a2, echo, (2,), resources=ResourceRequest(1, 1, 0, cost=20.0)),
            Task(k_b, echo, (3,), resources=ResourceRequest(1, 1, 0, cost=10.0)),
        )
        run = _make_run(tasks, gov, cores=4, max_workers=4, contig_lanes=1)
        assert run.prepare()
        group, auth, handles = _make_group(4, 1, 4)
        run.group = group
        k_r = TaskKey("s", "r", "c0")
        run.indexed[k_r] = Task(k_r, echo, (0,), resources=ResourceRequest(1, 1, 0))
        run.owners[k_r] = None
        tok_r = gov.request(label="s.r", queued=False, outer=True)
        assert tok_r.poll(fresh=True)
        run.running[k_r] = 0
        run.requests[k_r] = tok_r
        handles[0].busy = k_r
        run.assigned_lanes[k_r] = auth.acquire(None, minimum=1)  # type: ignore[assignment]

        # Ensure spacing interval elapsed so B fits (950 + 0 < 1000) when is_head=True, while A does not (950 + 100 >= 1000).
        with gov._ledger.locked() as h:
            h[memory._OUTER_START_NS] = 0
        # Register B first (older waiter id), while A is still unrequested.
        tok_b = gov.request(label="s.b", queued=True, outer=True, depth=0, working_set_bytes=0)
        with gov._ledger.locked() as h:
            h[memory._OUTER_START_NS] = time.monotonic_ns()  # temporarily refuse B so it gets queued with smaller id
        assert not tok_b.poll(fresh=True)
        run.requests[k_b] = tok_b  # direct mutation (also tests _sync_pending_waiters resync!)
        with gov._ledger.locked() as h:
            h[memory._OUTER_START_NS] = 0  # now B fits!

        run.refresh_lanes()
        dispatched, _ = run.dispatch_pass()
        assert dispatched is True
        assert k_b in run.running, "older head-of-line waiter B was starved behind A2!"
        assert run._memory_gate_blocked is True and run._memory_gate_tid > tok_b.id

        # Case 2 & 3 (cross-pass gate + blocked A2 ahead of older B2):
        # Move B2 (older id than gate) into requests while A2 is in _memory_blocked and gate is already active.
        tok_b.release()
        run.running.pop(k_b)
        handles[1].busy = None if handles[1].busy == k_b else handles[1].busy
        k_c = TaskKey("s", "c", "c0")
        t_c = Task(k_c, echo, (4,), resources=ResourceRequest(1, 1, 0, cost=5.0))
        run.indexed[k_c] = t_c
        run.owners[k_c] = None
        run.depths[k_c] = 0
        run._add_pending(k_c)
        run._register_task_deps(t_c)
        with gov._ledger.locked() as h:
            h[memory._OUTER_START_NS] = time.monotonic_ns()
        tok_c = gov.request(label="s.c", queued=True, outer=True, depth=0, working_set_bytes=0)
        assert not tok_c.poll(fresh=True)
        # Artificially place tok_c.id below A's id (simulating A2 blocked with larger id after cross-pass gate).
        tok_a = run.requests[k_a]
        assert tok_a.id < tok_c.id
        with gov._ledger.locked() as h:
            gov._ledger.w_id[tok_c._waiter] = tok_a.id - 1
            tok_c.id = tok_a.id - 1
            h[memory._W_HEAD_SLOT] = 0
            h[memory._OUTER_START_NS] = 0
        run.requests[k_c] = tok_c
        run._add_memory_blocked(k_a2)
        run._memory_gate_blocked = True
        run._memory_gate_depth = 0
        run._memory_gate_tid = tok_a.id
        run._memory_released_seen = gov._released()
        run._sync_ready()
        # count_arrivals must also see k_c as an eligible arrival behind A2!
        run.count_arrivals(None, [], {k_a, k_a2}, 1, {0: 1}, memory_refused={0: (0, tok_a.id)})
        assert k_c in run.expected
        dispatched2, _ = run.dispatch_pass()
        assert dispatched2 is True and k_c in run.running
    finally:
        for tok in list(run.requests.values()):
            tok.release()
        run.progress.close()
        gov.close()


def test_t2_05_deferred_pop_avoids_heap_rebuild_and_keeps_log_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """T2-05: popping due deferred keys avoids O(D) heapify on subsequent _sync_ready calls; log stays deduplicated."""
    _patch_env(monkeypatch, tmp_path, cores=2)
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    try:
        tasks = tuple(Task(TaskKey("s", f"u:{i}", "c0"), echo, (i,)) for i in range(200))
        run = _make_run(tasks, gov, cores=2, in_process=True)
        assert run.prepare()
        run._sync_ready()
        now = time.monotonic()
        for i, t in enumerate(tasks):
            run._untrack_ready(t.key)
            wake = now - 1.0 if i == 0 else now + 60.0
            run.deferred[t.key] = wake
            heapq.heappush(run._deferred_heap, (wake, t.key))

        heapify_calls = 0
        orig_heapify = heapq.heapify
        monkeypatch.setattr(scheduler.heapq, "heapify", lambda h: (heapify_calls_inc(), orig_heapify(h))[1])

        def heapify_calls_inc():
            nonlocal heapify_calls
            heapify_calls += 1

        run._sync_ready()
        assert tasks[0].key not in run.deferred and tasks[0].key in run._ready_in_heap
        for _ in range(20):
            run._sync_ready()
        assert heapify_calls == 0

        # Log dedup via _deferred_logged when the same task defers twice.
        k0 = tasks[0].key
        with caplog.at_level(logging.INFO):
            for _ in range(2):
                tok = gov.request(label="s.u", outer=True)
                assert tok.poll()
                run._remove_pending(k0)
                run._untrack_ready(k0)
                run.running[k0] = 0
                run._set_request(k0, tok)
                run.completed(0, workers.WorkerReply(k0, Deferred("claim busy"), 0.01, 0.0, 0, ()))
                run.deferred[k0] = 0.0
                run._deferred_heap.clear()
                run._sync_ready()
        assert sum("[cooperate] waiting: claim busy" in r.message for r in caplog.records) == 1
    finally:
        for tok in list(run.requests.values()):
            tok.release()
        run.progress.close()
        gov.close()


def test_t2_07_and_b5_dispatch_pass_marks_lanes_dirty_and_batches_lend_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T2-07 & B5: acquire/set_floor/lend_idle always mark _lanes_dirty=True; lend_idle batches authority.refresh()."""
    _patch_env(monkeypatch, tmp_path, cores=4, pressure=(950, 1000, 50))
    gov = memory.MemoryGovernor.create(memory_limit=1000, diagnostic_directory=tmp_path)
    run2 = None
    try:
        # 1. Cross-pass gate triggers lend_idle across 2 idle owners with empty refused & memory_blocked_changed=False.
        t_r = Task(TaskKey("s", "r", "c0"), echo, (0,), affinity="c0", resources=ResourceRequest(1, 1, 0))
        t_1 = Task(TaskKey("s", "u1", "c1"), echo, (1,), affinity="c1", resources=ResourceRequest(1, 1, 0))
        t_2 = Task(TaskKey("s", "u2", "c2"), echo, (2,), affinity="c2", resources=ResourceRequest(1, 1, 0))
        run = _make_run((t_r, t_1, t_2), gov, cores=4, max_workers=4, contig_lanes=3)
        assert run.prepare()
        group, auth, handles = _make_group(4, 3, 4)
        run.group = group
        tok_r = gov.request(label="s.r", outer=True)
        assert tok_r.poll(fresh=True)
        run._remove_pending(t_r.key)
        run.running[t_r.key] = 0
        run._set_request(t_r.key, tok_r)
        handles[0].busy = t_r.key
        run.assigned_lanes[t_r.key] = auth.acquire("c0", minimum=1)  # type: ignore[assignment]
        auth.acquire("c1", minimum=1)
        auth.acquire("c2", minimum=1)
        run._sync_ready()
        run._memory_gate_blocked = True
        run._memory_gate_depth = 0
        run._memory_gate_tid = tok_r.id
        run._memory_released_seen = gov._released()
        run._lanes_dirty = False

        ref_calls = 0
        orig_refresh = auth.refresh
        monkeypatch.setattr(auth, "refresh", lambda: (ref_inc(), orig_refresh())[1])

        def ref_inc():
            nonlocal ref_calls
            ref_calls += 1

        dispatched, _ = run.dispatch_pass()
        assert not dispatched
        assert run._lanes_dirty is True
        assert ref_calls == 1, f"expected 1 batched refresh() for 2 lend_idle calls, got {ref_calls}"
        monkeypatch.setattr(auth, "refresh", orig_refresh)

        # Release run's tokens before constructing run2 so gov allows run2's probe to reach authority.acquire().
        for tok in list(run.requests.values()):
            tok.release()
        run.requests.clear()
        run._requests_tracked = 0

        # 2. acquire() returning None after registering a new owner still marks _lanes_dirty=True.
        t_3 = Task(TaskKey("s", "u3", "c3"), echo, (3,), affinity="c3", resources=ResourceRequest(2, 2, 0))
        run2 = _make_run((t_3,), gov, cores=4, max_workers=4, contig_lanes=2)
        assert run2.prepare()
        g2, a2, _h2 = _make_group(4, 2, 4)
        run2.group = g2
        run2._sync_ready()
        run2._lanes_dirty = False
        orig_acq = a2.acquire

        def reg_then_none(owner, *, minimum=1):
            with a2._try_lock():
                a2._register(owner)
            return None

        monkeypatch.setattr(a2, "acquire", reg_then_none)
        dispatched2, _ = run2.dispatch_pass()
        assert not dispatched2 and "c3" in a2.owners and run2._lanes_dirty is True

        # 3. acquire() succeeding then rejected by load > lane_total (set_floor) marks _lanes_dirty=True.
        monkeypatch.setattr(a2, "acquire", orig_acq)
        lane3 = a2.acquire("c3", minimum=2)
        assert lane3 is not None
        a2.state.claims[lane3] = 2
        a2.groups[lane3].total.get_obj().value = 2
        a2.groups[lane3].reserved.value = 1  # effective_reserved = min(1, 2 // 2) = 1 -> load = 0 + 1 + 2 = 3 > 2
        run2._lanes_dirty = False
        monkeypatch.setattr(run2, "_can_acquire_lane", lambda *a, **kw: True)
        dispatched3, _ = run2.dispatch_pass()
        assert not dispatched3 and run2._lanes_dirty is True
    finally:
        for r in (run, run2):
            if r is None:
                continue
            for tok in list(r.requests.values()):
                tok.release()
            r.progress.close()
        gov.close()


# ---------------------------------------------------------------------------
# ADV47-10-01: peak-chunk multi-group budget, per-group cap, cache_bytes forwarding, working_set_bytes
# ---------------------------------------------------------------------------


def test_adv47_10_01_slices_peak_budget_no_hoarding_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.stages.observation import tasks as observation_tasks
    from haplotype_reconstruction.stages.painting import repaint
    from haplotype_reconstruction.stages.painting import tasks as painting_tasks
    from haplotype_reconstruction.store import protocol

    chunk = 4096
    monkeypatch.setattr(codec, "_CHUNK_BYTES", chunk)
    monkeypatch.setattr(codec, "_DIRECT_BUFFER_BYTES", 128)
    monkeypatch.setattr(slices, "CACHE_BYTES", chunk)

    rng = np.random.default_rng(4471001)
    # 2 large multi-chunk groups (8 chunks of 4096 B each) + 6 small single-chunk groups (256 B each).
    payload: dict[str, np.ndarray] = {
        "big0": rng.integers(0, 100, size=(16, 512), dtype=np.int32),
        "big1": rng.integers(0, 100, size=(16, 512), dtype=np.int32),
    }
    for i in range(6):
        payload[f"small{i}"] = rng.integers(0, 100, size=(4, 16), dtype=np.int32)
    cf = container.CheckpointFile(tmp_path / "mixed.ckpt", kind="contig", name="c1")
    cf.put("ev", payload)

    with cf.open_arrays("ev", tuple(payload)) as reader:
        assert reader._n_groups == 8
        assert reader._selected_group_peaks == (chunk, chunk, 256, 256, 256, 256, 256, 256)
        assert reader._effective_cache_bytes() == 2 * chunk + 6 * 256
        # Touch big1 (1 chunk) and all small groups, then sweep all 8 chunks of big0:
        # big0 must never retain > chunk bytes (cannot hoard big1's or small groups' slots).
        g0 = reader["big0"].group
        assert_array_equal(reader["big1"].gather(slice(0, 1), slice(0, 4)), payload["big1"][0:1, 0:4])
        for i in range(6):
            assert_array_equal(reader[f"small{i}"].gather(slice(0, 1), slice(0, 4)), payload[f"small{i}"][0:1, 0:4])
        for row in range(16):
            assert_array_equal(reader["big0"].gather(slice(row, row + 1), slice(0, 4)), payload["big0"][row : row + 1, 0:4])
            assert reader._group_bytes.get(g0, 0) <= chunk
        assert reader._group_bytes.get(g0, 0) == chunk
        assert reader._group_counts.get(reader["big1"].group, 0) == 1
        # set_cache_bytes shrinks and evicts immediately.
        reader.set_cache_bytes(chunk)
        assert reader._effective_cache_bytes() == chunk
        assert reader.cache_bytes <= chunk

    # protocol.open_windows forwards cache_bytes to ArrayReader.
    ev_id = "e" * 64
    protocol.publish(cf, "pub_ev", ev_id, payload)
    with protocol.open_windows(cf, "pub_ev", ev_id, ("big0", "big1"), cache_bytes=chunk) as wins:
        assert wins is not None
        rdr = wins["big0"].reader
        assert rdr._effective_cache_bytes() == chunk
        assert_array_equal(wins["big0"].gather(slice(0, 1), slice(0, 4)), payload["big0"][0:1, 0:4])
        assert_array_equal(wins["big1"].gather(slice(0, 1), slice(0, 4)), payload["big1"][0:1, 0:4])
        assert rdr.cache_bytes <= chunk

    # _pilot_blocks_from_windows clamps its multi-group ArrayReader to slices.CACHE_BYTES (sequential scan).
    ev_file = container.CheckpointFile(tmp_path / "obs_ev.ckpt", kind="contig", name="c1")
    n_s, n_l = 4, 512
    ev_payload = {
        "schema": evidence_records.SCHEMA,
        "contig": "c1",
        "gl_encoding": "dense",
        "sample_ids": tuple(f"s{i}" for i in range(n_s)),
        "payload_identity": "p" * 64,
        "search_alleles_reversed": False,
        "positions": np.arange(n_l, dtype=np.int64),
        "discovery_sites": np.ones(n_l, dtype=np.bool_),
        "founder_excluded": np.zeros(n_s, dtype=np.bool_),
        "site_information": np.ones(n_l, dtype=np.float64),
        "likelihoods": rng.uniform(0.1, 0.9, size=(n_s, n_l, 3)).astype(np.float64),
        "observed": np.ones((n_s, n_l), dtype=np.bool_),
        "counts": np.zeros((n_s, n_l, 2), dtype=np.int32),
        "loo_frequencies": np.full((n_s, n_l, 2), 0.5, dtype=np.float32),
    }
    protocol.publish(ev_file, evidence_records.EVIDENCE, ev_id, ev_payload)
    seen_limits: list[int] = []
    orig_chunk = slices.ArrayReader._chunk

    def spy_chunk(self, group, index):
        seen_limits.append(self._effective_cache_bytes())
        return orig_chunk(self, group, index)

    monkeypatch.setattr(slices.ArrayReader, "_chunk", spy_chunk)
    blocks = observation_tasks._pilot_blocks_from_windows(
        ev_file,
        ev_id,
        tuple(f"s{i}" for i in range(n_s)),
        ev_payload["positions"],
        ev_payload["discovery_sites"],
        ev_payload["founder_excluded"],
        False,
        np.array([[0, 16]], dtype=np.int64),
        np.array([0], dtype=np.int64),
    )
    assert len(blocks) == 1
    assert seen_limits and all(lim == chunk for lim in seen_limits)

    # Task working_set_bytes accounts for the active cache ceiling (clamped to decoded_bytes when evidence exists).
    monkeypatch.setattr(slices, "CACHE_BYTES", 1 << 30)
    assert observation_tasks._PILOT_EXPAND_BYTES == (256 << 20) + (1 << 30)
    empty_root = tmp_path / "empty_run"
    empty_root.mkdir()
    ctx_empty = SimpleNamespace(root=str(empty_root), resolved=None, maps=None, ties=None, cores=4, manifest=None)
    assert observation_tasks.task(TaskKey("observation_fits", "contig", "c1"), ctx_empty).resources.working_set_bytes == (
        (256 << 20) + (1 << 30)
    )
    assert painting_tasks.task(TaskKey("painting", "contig", "c1"), ctx_empty).resources.working_set_bytes == 7 * (1 << 30)
    # The reference decode reserves both an evidence cache and panel storage.
    projection_bytes = repaint.task(TaskKey("repaint", "contig", "c1"), ctx_empty).resources.working_set_bytes
    assert projection_bytes == 7 * (1 << 30) + (64 << 20)
    # With a small on-disk evidence record, working_set_bytes shrinks to decoded_bytes.
    st_root = tmp_path / "small_run"
    st_cf = store_mod.CheckpointStore(st_root).contig("c1")
    protocol.publish(st_cf, evidence_records.EVIDENCE, ev_id, ev_payload)
    dec = int(st_cf.info(evidence_records.EVIDENCE).decoded_bytes)
    ctx_small = SimpleNamespace(root=str(st_root), resolved=None, maps=None, ties=None, cores=4, manifest=None)
    assert observation_tasks.task(TaskKey("observation_fits", "contig", "c1"), ctx_small).resources.working_set_bytes == (
        (256 << 20) + dec
    )
    assert painting_tasks.task(TaskKey("painting", "contig", "c1"), ctx_small).resources.working_set_bytes == dec
    assert repaint.task(TaskKey("repaint", "contig", "c1"), ctx_small).resources.working_set_bytes == dec + (64 << 20)
    # Resumed painting/repaint reports 0 working_set_bytes.
    assert painting_tasks.evidence_cache_working_set_bytes(ctx_small, "c1", existing=True) == 0


# ---------------------------------------------------------------------------
# ADV47-10-02: _Ledger._alloc_slot / _free_slot / _admit guards
# ---------------------------------------------------------------------------


def test_adv47_10_02_ledger_free_list_and_admit_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_env(monkeypatch, tmp_path, cores=2, pressure=(10, 1000, 990))
    gov = memory.MemoryGovernor.create(memory_limit=1000)
    try:
        ledger = gov._ledger
        with ledger.locked() as h:
            cap = len(ledger.t_id)
            s0 = ledger._alloc_slot("tokens")
            s1 = ledger._alloc_slot("tokens")
            ledger.t_id[s0], ledger.t_label[s0], ledger.t_pid[s0], ledger.t_started[s0] = 11, 2, 1234, 5678
            ledger.t_id[s1], ledger.t_label[s1], ledger.t_pid[s1], ledger.t_started[s1] = 22, 3, 2345, 6789

            # 1. Corrupt head pointing to live slot s0: must not clear s0 or follow s0's label.
            h[memory._T_FREE_HEAD] = s0 + 1
            s2 = ledger._alloc_slot("tokens")
            assert s2 != s0 and int(h[memory._T_FREE_HEAD]) == 0
            assert (int(ledger.t_id[s0]), int(ledger.t_label[s0]), int(ledger.t_pid[s0]), int(ledger.t_started[s0])) == (
                11,
                2,
                1234,
                5678,
            )
            assert int(ledger.t_pid[s1]) == 2345
            ledger.t_id[s2] = 33

            # 2. Corrupt head pointing to an unmarked empty slot: clears head without mutating fields.
            ledger.t_label[s2] = 0
            ledger.t_id[s2] = 0
            ledger.t_pid[s2] = 999
            ledger.t_started[s2] = 42  # != _FREE_MARK
            h[memory._T_FREE_HEAD] = s2 + 1
            s3 = ledger._alloc_slot("tokens")
            assert int(h[memory._T_FREE_HEAD]) == 0
            assert int(ledger.t_pid[s2]) == 999 and int(ledger.t_started[s2]) == 42
            ledger.t_id[s3] = 44

            # 3. Free s0 (< high - 1), then double-free s0: no self-cycle.
            ledger._free_slot("tokens", s0)
            assert int(h[memory._T_FREE_HEAD]) == s0 + 1
            assert int(ledger.t_label[s0]) == 0
            ledger._free_slot("tokens", s0)
            assert int(h[memory._T_FREE_HEAD]) == s0 + 1
            assert int(ledger.t_label[s0]) == 0

            # 4. Out-of-bounds nxt and live-pointing nxt on a genuinely free slot s0.
            ledger.t_label[s0] = cap + 99
            got = ledger._alloc_slot("tokens")
            assert got == s0 and int(h[memory._T_FREE_HEAD]) == 0
            ledger.t_id[s0] = 55
            ledger._free_slot("tokens", s0)
            ledger.t_label[s0] = s1 + 1  # points to live s1
            got2 = ledger._alloc_slot("tokens")
            assert got2 == s0 and int(h[memory._T_FREE_HEAD]) == 0
            assert int(ledger.t_pid[s1]) == 2345
            ledger.t_id[s0] = 66

            # 5. Trimming high watermark with out-of-bounds prev_i / next_i does not crash or touch live slots.
            ledger.t_id[s2] = 77
            ledger._free_slot("tokens", s2)
            ledger.t_pid[s2] = cap + 50
            ledger.t_label[s2] = -7
            ledger._free_slot("tokens", s3)
            assert int(h[memory._T_HIGH]) == s1 + 1
            assert int(ledger.t_pid[s0]) == 0 and int(ledger.t_pid[s1]) == 2345

            # 6. _admit guards request._waiter against stale/reused waiter slot.
            other_w = ledger._alloc_slot("waiters")
            my_pid, my_started = memory._identity()
            ledger.w_id[other_w] = 99999
            ledger.w_pid[other_w] = my_pid
            ledger.w_started[other_w] = my_started
            ledger.w_polled[other_w] = time.monotonic_ns()
            h[memory._WAITING] = 1
        tok = gov.request(label="s.admit", outer=False)
        tok._waiter = other_w
        tok.id = 88888
        assert tok.poll(fresh=True)
        with ledger.locked() as h:
            assert int(ledger.w_id[other_w]) == 99999
            assert int(h[memory._WAITING]) == 1
        tok.release()
    finally:
        gov.close()


# ---------------------------------------------------------------------------
# ADV47-10-03: _MAGIC bump and early check before locked()/_refresh()
# ---------------------------------------------------------------------------


def test_adv47_10_03_ledger_magic_bump_and_early_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert memory._MAGIC == 20338011472743741
    assert memory._MAGIC.to_bytes(8, "big") == b"\x00HAPMEM="
    stale = tmp_path / "old.ledger"
    header = np.zeros(memory._HEADER_SLOTS, dtype="<i8")
    header[memory._MAGIC_AT] = 20338011472743740  # v4.46.0 magic
    # Bogus layout offsets that would fail if _refresh() ran before magic validation.
    header[memory._LAYOUT_SLOTS] = (999999, 999999, 999999, 1 << 40, 1 << 40, 1 << 40)
    stale.write_bytes(header.tobytes())

    locked_called = False
    orig_locked = memory._Ledger.locked

    def spy_locked(self):
        nonlocal locked_called
        locked_called = True
        return orig_locked(self)

    monkeypatch.setattr(memory._Ledger, "locked", spy_locked)
    with pytest.raises(RuntimeError, match="not a memory ledger of this package version"):
        memory.MemoryGovernor.attach(str(stale))
    assert not locked_called


# ---------------------------------------------------------------------------
# ADV47-10-04: _memory_released_seen captured before token.poll(fresh=True)
# ---------------------------------------------------------------------------


def test_adv47_10_04_scheduler_captures_released_before_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_env(monkeypatch, tmp_path, cores=2, pressure=(950, 1000, 50))
    gov = memory.MemoryGovernor.create(memory_limit=1000)
    run = None
    try:
        k_run = TaskKey("s", "r", "c0")
        t_wait = Task(TaskKey("s", "w", "c0"), echo, (1,), resources=ResourceRequest(1, 1, 100))
        run = _make_run((t_wait,), gov, cores=2, max_workers=2)
        assert run.prepare()
        group, _auth, handles = _make_group(2, 1, 2)
        run.group = group
        tok_r = gov.request(label="s.r", outer=True)
        assert tok_r.poll(fresh=True)
        run.indexed[k_run] = Task(k_run, echo, (0,), resources=ResourceRequest(1, 1, 0))
        run.owners[k_run] = None
        run.running[k_run] = 0
        run._set_request(k_run, tok_r)
        handles[0].busy = k_run
        run._sync_ready()

        # Simulate a concurrent release incrementing _released() while token.poll returns False.
        before = gov._released()
        orig_poll = memory.AdmissionToken.poll

        def poll_with_concurrent_release(self, *, fresh: bool = False) -> bool:
            ok = orig_poll(self, fresh=fresh)
            assert not ok
            self._refused_headroom = 0
            with gov._ledger.locked() as h:
                h[memory._RELEASED] += 1
            return False

        monkeypatch.setattr(memory.AdmissionToken, "poll", poll_with_concurrent_release)
        dispatched, _ = run.dispatch_pass()
        assert not dispatched
        assert run._memory_gate_blocked is True
        assert gov._released() == before + 1
        assert run._memory_released_seen == before
    finally:
        if run is not None:
            for tok in list(run.requests.values()):
                tok.release()
            run.progress.close()
        gov.close()


# ---------------------------------------------------------------------------
# ADV47-10-05: CheckpointFile._create retries FileNotFoundError up to 6 attempts
# ---------------------------------------------------------------------------


def test_adv47_10_05_container_create_retries_five_fnf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shard = tmp_path / "ab"
    target = shard / "unit.ckpt"
    orig_open = os.open
    failures = {"left": 5}

    def flaky_open(path, flags, mode=0o777, *args, **kwargs):
        if str(path).startswith(str(shard)) and failures["left"] > 0:
            failures["left"] -= 1
            if shard.exists():
                shard.rmdir()
            raise FileNotFoundError(str(path))
        return orig_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(container.os, "open", flaky_open)
    cf = container.CheckpointFile(target, kind="contig", name="ab")
    cf._create()
    assert target.exists() and failures["left"] == 0

    # 6 consecutive FileNotFoundError failures propagate.
    shard2 = tmp_path / "cd"
    target2 = shard2 / "unit.ckpt"
    failures2 = {"left": 6}

    def always_fail_open(path, flags, mode=0o777, *args, **kwargs):
        if str(path).startswith(str(shard2)) and failures2["left"] > 0:
            failures2["left"] -= 1
            if shard2.exists():
                shard2.rmdir()
            raise FileNotFoundError(str(path))
        return orig_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(container.os, "open", always_fail_open)
    cf2 = container.CheckpointFile(target2, kind="contig", name="cd")
    with pytest.raises(FileNotFoundError):
        cf2._create()
    assert failures2["left"] == 0


# ---------------------------------------------------------------------------
# ADV47-10-06: _ordered_rows_digest bounds-checks row_order on empty arrays
# ---------------------------------------------------------------------------


def test_adv47_10_06_ordered_rows_digest_empty_bounds() -> None:
    from haplotype_reconstruction.core.digest import array_digest
    from haplotype_reconstruction.store.protocol import _ordered_rows_digest

    empty_rows = np.empty((0, 5, 2), dtype=np.int32)
    empty_cols = np.empty((2, 0, 2), dtype=np.int32)
    non_empty = np.arange(20, dtype=np.int32).reshape(2, 5, 2)

    with pytest.raises(IndexError):
        _ordered_rows_digest(empty_rows, [0])
    with pytest.raises(IndexError):
        _ordered_rows_digest(empty_cols, [99])
    with pytest.raises(IndexError):
        _ordered_rows_digest(empty_cols, [-3])

    assert _ordered_rows_digest(empty_cols, [1, -1]) == array_digest(empty_cols[[1, -1]])
    assert _ordered_rows_digest(empty_rows, []) == array_digest(empty_rows[np.empty(0, dtype=np.int64)])
    assert _ordered_rows_digest(non_empty, []) == array_digest(non_empty[np.empty(0, dtype=np.int64)])
