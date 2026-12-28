"""Concurrent supplied-panel writers, observed through the public readers."""

import fcntl
import multiprocessing as mp
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import sleep

import numpy as np
import pytest

from haploom import checkpoints, execution, locking
from haploom.ancestry import paint
from haploom.checkpoints import paint_to_directory, painting_status, read_painting
from haploom.resources import NodeBudget


def _panel():
    logs = np.array([[0, -2, -4], [-3, 0, -1], [-7, -8, 0], [0, 0, 0], [-1, -6, 0], [0, -7, -8]])
    return dict(panel=[[0], [1]], intervals_morgans=[], weights=[1, 2], rate_per_morgan=2,
                log_likelihoods=logs[:, None, :], sites=[0])


def _save(directory, batch, **options):
    limits = dict(cpus=1, batch_size=batch, workspace_bytes=4096, timeout_s=10, cooperative=True)
    return paint_to_directory({"c": _panel()}, directory, **(limits | options))


def _check(directory, name="c"):
    expected = paint(**_panel())
    offset = 0
    for first, batch in read_painting(directory, name):
        assert first == offset
        offset += len(batch.log_likelihood)
        for field, full in vars(expected).items():
            values, target = getattr(batch, field), full[first:offset]
            # Permit reduction-order noise well below a meaningful posterior shift.
            np.testing.assert_allclose(values, target, rtol=1e-9, atol=1e-10)
            if field == "genotype_probability":
                np.testing.assert_array_equal(values.argmax(-1), target.argmax(-1))
    assert offset == 6


def _hold_second_batch(directory, control):
    """An independent invocation exits at a calculation boundary in the loss case."""
    solve = execution._solve

    def pause(inputs, first, stop):
        if first == 2:
            control.send((first, stop))
            assert control.poll(15)
            if control.recv() == "exit":
                os._exit(23)  # Deliberately skip Python cleanup in this fixture child only.
        return solve(inputs, first, stop)

    execution._solve = pause
    control.send(_save(directory, 2))


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="two concurrent process grants")
@pytest.mark.parametrize("lost", [False, True])
def test_live_claim_yields_other_work_then_recovers_on_process_exit(tmp_path, monkeypatch, lost):
    # Each process uses a one-CPU grant. The joining invocation encounters
    # an existing prefix and a live claim in the middle of its next batch.
    context = mp.get_context("forkserver")
    control, endpoint = context.Pipe()
    process = context.Process(target=_hold_second_batch, args=(tmp_path, endpoint))
    process.start()
    endpoint.close()
    finished = Event()
    publish = checkpoints._publish
    rows = 0

    def record(*args):
        nonlocal rows
        publish(*args)
        rows += sum(len(batch.log_likelihood) for _, batch in args[-1])
        if rows == 8:
            finished.set()

    monkeypatch.setattr(checkpoints, "_publish", record)
    budget = NodeBudget(1, 8192, resident_bytes=4096)
    try:
        assert control.poll(10) and control.recv() == (2, 4)
        with ThreadPoolExecutor(1) as caller:
            peer = caller.submit(paint_to_directory, {"c": _panel(), "other": _panel()}, tmp_path,
                                 cpus=1, workspace_bytes=2048, batch_size=3, timeout_s=10,
                                 cooperative=True, budget=budget)
            try:
                assert finished.wait(5)
                assert not peer.done()
                np.testing.assert_array_equal(painting_status(tmp_path, "c"), [1, 1, 0, 0, 1, 1])
                assert painting_status(tmp_path, "other").all()
                assert [i for i, _ in read_painting(tmp_path, "c", partial=True)] == [0, 4, 5]
                with pytest.raises(ValueError, match="incomplete"):
                    list(read_painting(tmp_path, "c"))
                with pytest.raises(BlockingIOError):
                    _save(tmp_path, 1, cooperative=False)
                # One shared slot. The waiting peer must lend it and the
                # new caller must still respect the other process's claim.
                with pytest.raises(TimeoutError, match="cooperative"):
                    _save(tmp_path, 1, budget=budget, timeout_s=.1)
                assert not painting_status(tmp_path, "c")[2:4].any()
            finally:
                control.send("exit" if lost else "finish")
            assert peer.result(timeout=5) == {"c": 4 if lost else 2, "other": 6}
        if not lost:
            assert control.poll(5) and control.recv() == {"c": 4}
    finally:
        control.close()
        process.join(timeout=5)
    assert process.exitcode == (23 if lost else 0)
    assert budget.snapshot().cpus == budget.snapshot().active_bytes == 0
    _check(tmp_path)
    _check(tmp_path, "other")
    assert _save(tmp_path, 6, cooperative=False, workspace_bytes=1) == {"c": 0}


def test_older_narrow_plan_recognizes_interior_rows_of_wider_publications(tmp_path, monkeypatch):
    # Freeze after planning and before admission. A peer can publish with
    # a different grant while the original call has no CPU or byte claim.
    entered, release = Event(), Event()
    budget = NodeBudget(1, 8192, resident_bytes=4096)
    reads, calculated = [], []
    verify, solve = checkpoints._verify, execution._solve

    def pause():
        entered.set()
        assert release.wait(5)
        return 4096

    def watch(file, layout, runs):
        reads.extend((first, stop) for first, stop, _ in runs)
        verify(file, layout, runs)

    def count(inputs, first, stop):
        calculated.append((first, stop))
        return solve(inputs, first, stop)

    monkeypatch.setattr(checkpoints, "_verify", watch)
    monkeypatch.setattr(execution, "_solve", count)
    with ThreadPoolExecutor(1) as caller:
        narrow = caller.submit(_save, tmp_path, 1, budget=budget, available_bytes=pause)
        try:
            assert entered.wait(5)
            assert _save(tmp_path, 4, budget=budget) == {"c": 6}
        finally:
            release.set()
        assert narrow.result(timeout=5) == {"c": 0}
    assert calculated == reads == [(0, 4), (4, 6)]
    assert set(tmp_path.iterdir()) == {checkpoints._path(tmp_path, "c"), tmp_path / locking._LOCK}
    _check(tmp_path)


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="two concurrent thread grants")
def test_slow_conflicting_locks_cannot_keep_inline_writer_retrying_forever(tmp_path, monkeypatch):
    # A scan of all six blocked rows lasts more than one retry interval.
    # There will always be another retry due when the scan finishes.
    entered, release = Event(), Event()
    solve, lock = execution._solve, fcntl.fcntl
    budget = NodeBudget(2, 8192, resident_bytes=4096)

    def hold(inputs, first, stop):
        entered.set()
        assert release.wait(2)
        return solve(inputs, first, stop)

    def delayed(fd, command, *args):
        if command == fcntl.F_OFD_GETLK:
            sleep(.03)
        return lock(fd, command, *args)

    monkeypatch.setattr(execution, "_solve", hold)
    monkeypatch.setattr(fcntl, "fcntl", delayed)
    with ThreadPoolExecutor(1) as caller:
        owner = caller.submit(_save, tmp_path, 6, budget=budget)
        try:
            assert entered.wait(2)
            with pytest.raises(TimeoutError, match="cooperative"):
                _save(tmp_path, 1, budget=budget, timeout_s=.1)
            assert not painting_status(tmp_path, "c").any()
        finally:
            release.set()
        assert owner.result(timeout=2) == {"c": 6}
    _check(tmp_path)


@pytest.mark.parametrize("after, published", [(1, 0), (2, 4)])
def test_recover_around_durable_marker_with_a_smaller_grant(tmp_path, monkeypatch, after, published):
    sync = os.fdatasync
    calls = 0

    def interrupt(fd):
        nonlocal calls
        sync(fd)
        calls += 1
        if calls == after:
            raise OSError("interrupted publication")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fdatasync", interrupt)
        with pytest.raises(OSError, match="interrupted publication"):
            _save(tmp_path, 4)
    np.testing.assert_array_equal(painting_status(tmp_path, "c"), np.arange(6) < published)
    assert _save(tmp_path, 1, workspace_bytes=512) == {"c": 6 - published}
    _check(tmp_path)


def test_mismatched_or_corrupt_product_is_not_recomputed(tmp_path):
    assert _save(tmp_path, 3) == {"c": 6}
    other = _panel() | {"weights": [2, 1]}
    with pytest.raises(ValueError, match="changed inputs"):
        paint_to_directory({"c": other}, tmp_path, cpus=1, workspace_bytes=2048,
                           batch_size=2, cooperative=True, timeout_s=5)
    [path] = tmp_path.glob("*.paint")
    with path.open("r+b") as file:
        file.seek(-1, os.SEEK_END)
        value = file.read(1)[0]
        file.seek(-1, os.SEEK_END)
        file.write(bytes([value ^ 1]))
    with pytest.raises(ValueError, match="damaged ancestry batch"):
        _save(tmp_path, 1)
    with pytest.raises(ValueError, match="damaged ancestry batch"):
        list(read_painting(tmp_path, "c"))


@pytest.mark.parametrize("cooperative", [False, True])
def test_regular_claim_survives_sync_and_range_cleanup(tmp_path, monkeypatch, cooperative):
    marker = tmp_path / locking._LOCK
    sync, close = os.fsync, checkpoints._Claims.close
    stages = []

    def held(stage):
        stages.append(stage)
        with marker.open("r+b") as peer:
            with pytest.raises(BlockingIOError):
                fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if cooperative:
                fcntl.flock(peer, fcntl.LOCK_SH | fcntl.LOCK_NB)
            else:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(peer, fcntl.LOCK_SH | fcntl.LOCK_NB)

    def synced(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode) and info.st_ino == tmp_path.stat().st_ino:
            held("directory")
        sync(fd)

    def stop(*args):
        held("publish")
        raise InterruptedError("stop with pending samples")

    def drain(claims):
        assert claims.held
        held("ranges")
        close(claims)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", synced)
        patch.setattr(checkpoints, "_publish", stop)
        patch.setattr(checkpoints._Claims, "close", drain)
        with pytest.raises(InterruptedError, match="pending samples"):
            _save(tmp_path, 2, cooperative=cooperative)
    assert stages == ["directory", "publish"] + (["ranges"] if cooperative else [])
    assert not painting_status(tmp_path, "c").any()
    previous = marker.stat()
    assert stat.S_ISREG(previous.st_mode) and previous.st_size == 0
    # The gate and any OFD claims must both have been released.
    with marker.open("r+b") as peer:
        fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            _save(tmp_path, 1, cooperative=cooperative)
    assert _save(tmp_path, 1, timeout_s=1) == {"c": 6}
    assert marker.stat().st_ino == previous.st_ino
    _check(tmp_path)
