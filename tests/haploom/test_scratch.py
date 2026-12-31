"""The application grant includes the existing interpreter, plus transient worker scratch."""

import errno
import os

import numpy as np
import pytest

from haploom import draw_workers, drawing, resources
from haploom.experiment import Experiment
from haploom.resources import NodeBudget, _workload

MIB = 1 << 20


def test_visible_resident_runtime_is_only_charged_once(monkeypatch):
    # Existing process has already touched 256 MiB. Of the 384 MiB
    # runtime estimate, 128 MiB is still to come. Another 128 MiB fits.
    monkeypatch.setattr(resources, "_tree_bytes", lambda: 256 * MIB)
    monkeypatch.setattr(resources, "_process_bytes", lambda pid: 256 * MIB)
    node = NodeBudget.application(1, "512MiB")
    with _workload(node, 1, node.capacity, 1) as caller:
        assert not caller.take(128 * MIB + 1)
        assert caller.take(128 * MIB)
        caller.release(128 * MIB)
    assert node.snapshot().reserved_bytes == 384 * MIB


def test_automatic_transfer_uses_a_volume_with_space_without_overriding_an_explicit_path(tmp_path, monkeypatch):
    from types import SimpleNamespace

    empty = tmp_path/"empty"
    empty.mkdir()
    auto = NodeBudget(2, 2 << 30, resident_bytes=0)
    auto.scratch = empty
    chosen = NodeBudget(2, 2 << 30, resident_bytes=0, scratch=empty)
    monkeypatch.setattr(resources, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(resources.shutil, "disk_usage", lambda p: SimpleNamespace(free=0 if p == empty else 3*MIB))
    with auto.mapped_files(reserve=MIB, maximum=4*MIB) as grant:
        path, amount = grant
        assert path.parent == tmp_path and amount == 3*MIB
    assert not path.exists()
    with chosen.mapped_files(reserve=MIB) as grant:
        assert grant is None


def test_configured_space_error_before_materialization(tmp_path):
    with pytest.raises(ValueError, match="scratch"):
        NodeBudget.application(1, "2GiB", scratch=tmp_path / "missing")


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="real mapped process")
def test_budget_supplies_directory_and_threads_can_avoid_mapping(tmp_path, monkeypatch):
    options = dict(seed=691, cohorts=[32, 96], founders=dict(base=3),
                   genome=dict(contigs=["x"], length_bp=500_000), sites=dict(count=7200),
                   source=dict(kind="coalescent", populations=dict(lake=dict(size=100.))),
                   stocks=dict(base=dict(population="lake", founders=3, size=3, generations=0)))
    budget = NodeBudget.application(2, "2GiB", scratch=tmp_path)
    created = []
    original = resources.TemporaryDirectory

    def capture(*args, **kwargs):
        created.append(kwargs["dir"])
        return original(*args, **kwargs)

    monkeypatch.setattr(resources, "TemporaryDirectory", capture)
    plan = Experiment(options)
    before = set(tmp_path.iterdir())
    observed, truth = plan.draw("x", cpus=2, budget=budget, timeout_s=30)
    assert created == [tmp_path] and set(tmp_path.iterdir()) == before
    # The unavailable scratch branch uses the same streams and a bounded
    # shared-memory thread calculation instead of starting mapping workers.
    from types import SimpleNamespace

    monkeypatch.setattr(resources.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    replay, check = plan.draw("x", cpus=2, budget=budget, timeout_s=30)
    assert created == [tmp_path]
    np.testing.assert_array_equal(observed.ad, replay.ad)
    np.testing.assert_array_equal(truth.alleles, check.alleles)
    assert budget.snapshot().cpus == 0


def test_application_credits_only_unloaded_parent_growth_and_explicit_reserves_stay_fixed(monkeypatch):
    parent = 128 * MIB
    monkeypatch.setattr(resources, "_tree_bytes", lambda: parent)
    monkeypatch.setattr(resources, "_process_bytes", lambda pid: parent)
    auto = NodeBudget.application(1, "512MiB")
    explicit = NodeBudget(1, 512 * MIB, resident_bytes=384 * MIB,
                          pending_bytes=256 * MIB, monitor_processes=True)
    with _workload(auto, 1, auto.capacity, 1) as caller:
        assert caller.reserve(64 * MIB)
        parent += 64 * MIB
        auto._next_sample = 0
        # A parked product cannot fill the runtime reserve.
        assert auto._measure() == 64 * MIB
        caller.retired(64 * MIB)
        auto._next_sample = 0
        # The same footprint with no products belongs to the application.
        assert auto._measure() == 128 * MIB
        assert explicit._measure() == 64 * MIB
        parent -= 64 * MIB
        auto._next_sample = 0
        assert auto._measure() == 128 * MIB


def test_allocated_transfer_without_mapping_still_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "_tree_bytes", lambda: 64 * MIB)
    node = NodeBudget(1, 80 * MIB, resident_bytes=64 * MIB, pending_bytes=0, monitor_processes=True)
    transfers = tmp_path / "job"
    transfers.mkdir()
    with (transfers / "packet").open("xb") as file:
        os.posix_fallocate(file.fileno(), 0, 12 * MIB)
    with _workload(node, 1, node.capacity, 1) as client:
        with node.mapped_files(transfers):
            assert not client.take(8 * MIB)
            assert node.scratch_bytes >= 12 * MIB
            assert node.process_bytes == 64 * MIB
        assert node.scratch_bytes == 0
        assert client.take(8 * MIB)
        client.release(8 * MIB)
        with client.setup(workspace=4 * MIB):
            assert node.snapshot().active_bytes == 4 * MIB
    assert node.snapshot().reserved_bytes == node.resident_bytes


def test_insufficient_mapped_scratch_reports_path_and_bytes(tmp_path, monkeypatch):
    plan = Experiment(dict(seed=691, cohorts=[4], founders=dict(base=3),
                           genome=dict(contigs=["x"], length_bp=5000), sites=dict(count=20),
                           source=dict(kind="coalescent", populations=dict(lake=dict(size=100.))),
                           stocks=dict(base=dict(population="lake", founders=3, size=3, generations=0))))
    monkeypatch.setattr(draw_workers, "_plan", plan, raising=False)
    monkeypatch.setattr(draw_workers, "_progress", {"x": None}, raising=False)

    def exhausted(fd, start, size):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "posix_fallocate", exhausted)
    path = tmp_path / "packet"
    with pytest.raises(OSError, match=r"cannot reserve [1-9]\d* bytes for mapped scratch") as error:
        draw_workers.prepare(path, "x", 512 * MIB, 1)
    assert error.value.errno == errno.ENOSPC and error.value.filename == path

def test_simulator_and_other_transfers_share_pending_scratch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    plan = Experiment(dict(seed=400, cohorts=[20, 30, 30], founders=dict(base=3),
                           genome=dict(contigs=["x"], length_bp=4000000), sites=dict(count=25000),
                           source=dict(kind="coalescent", populations=dict(lake=dict(size=500.))),
                           stocks=dict(base=dict(population="lake", founders=3, size=3, generations=0))))
    budget = NodeBudget(2, 2 << 30, resident_bytes=0, scratch=tmp_path)
    needed = 2*drawing._reservation(plan, "x")[0]
    monkeypatch.setattr(resources.shutil, "disk_usage", lambda path: SimpleNamespace(free=needed*3//2))
    parked = tmp_path/"peer"
    parked.mkdir()
    calls = []

    def record(client, plan, todo, team, emit, directory, parts, counters):
        # No bytes written yet. A concurrent borrower must see this
        # team's pending writes as well as any files already on disk.
        with budget.mapped_files(parked, reserve=needed) as fits:
            calls.append(bool(fits))

    monkeypatch.setattr(drawing, "_schedule", record)

    def offer():
        with _workload(budget, 2, budget.capacity, 30) as client:
            return drawing._distributed(plan, ["x"], client, None, None, None)

    with budget.mapped_files(parked, reserve=needed) as fits:
        assert fits and not offer()
    assert not calls
    assert offer() and calls == [False]
    assert not budget._transfers and not budget.snapshot().reserved_bytes
