"""The memory sampler cannot hold the admission lock while walking a process tree."""

from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from haplotype_reconstruction.engine import memory


@pytest.fixture
def ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, "_directory", lambda: tmp_path)
    monkeypatch.setattr(memory, "_SEGMENT_DIRECTORY", tmp_path / "segments")
    monkeypatch.setattr(memory, "memory_pressure", lambda: (20, 100, 80))
    owner = memory.MemoryGovernor.create(100, diagnostic_directory=tmp_path)
    owner._sample_stop.set()
    owner._sampler.join(timeout=2)
    worker = memory.MemoryGovernor.attach(owner.handle)
    try:
        with owner._ledger.locked() as h:
            h[memory._SAMPLE_NS] = 0
        yield owner, worker
    finally:
        worker.close()
        owner.close()


def test_pressure_scan_allows_overlapping_admission_and_release(ledger, monkeypatch):
    owner, worker = ledger
    scanning = threading.Event()
    finish = threading.Event()
    calls = []

    def measure():
        calls.append(1)
        scanning.set()
        assert finish.wait(5)
        return 70, 100, 15

    def use_memory():
        request = worker.request(outer=True, working_set_bytes=10)
        assert request.poll()
        assert worker.pressure_sample() == (20, 100)
        request.release()
        return worker._released()

    monkeypatch.setattr(memory, "memory_pressure", measure)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sample = pool.submit(owner._sample_pressure)
        try:
            assert scanning.wait(2)
            assert pool.submit(use_memory).result(timeout=2) == 1
        finally:
            finish.set()
        sample.result(timeout=2)
    assert len(calls) == 1
    assert worker.pressure_sample() == (85, 100)
    assert owner.statistics()["peak_live_use_bytes"] == 85


def test_pressure_scan_failure_allows_immediate_retry(ledger, monkeypatch):
    owner, worker = ledger

    def fail():
        raise OSError("unreadable process tree")

    monkeypatch.setattr(memory, "memory_pressure", fail)
    with pytest.raises(OSError):
        worker._sample_pressure()
    monkeypatch.setattr(memory, "memory_pressure", lambda: None)
    owner._sample_pressure()
    assert owner.pressure_sample() == (20, 100)
    assert owner.statistics()["sample_ns"] == 0
    monkeypatch.setattr(memory, "memory_pressure", lambda: (60, 100, 40))
    worker._sample_pressure()
    assert owner.pressure_sample() == (60, 100)
    assert worker.statistics()["sample_ns"] > 0
