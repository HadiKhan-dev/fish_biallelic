"""The price of a job includes permanent ancestors, never all possible peers."""

import os
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest

from haploom import local_stage, quality, quality_stage, records, resources, staging
from haploom.resources import NodeBudget, _workload

_MIB = 1 << 20


@pytest.mark.parametrize("slack", [-1, 0, 1])
def test_discovery_prices_the_retained_parent_once(slack):
    size = _MIB + 1024 + 256*1000
    shared = 981_321_984
    workspace, _ = local_stage._space(2500, 96)
    total = size + shared + workspace + slack
    budget = NodeBudget(2, total, resident_bytes=0)
    with _workload(budget, 2, total, .2) as owner:
        with owner.setup(workspace=size, retain=size):
            pass
        with _workload(budget, 2, total, .2, group=owner) as team:
            assert team.limit == total - size
            with _workload(budget, 2, total, .2, group=team) as child:
                def attempt():
                    with local_stage._jobs(child, shared, 2500, 96):
                        assert budget.snapshot().reserved_bytes == total - slack
                if slack < 0:
                    with pytest.raises(MemoryError):
                        attempt()
                else:
                    attempt()
    assert budget.snapshot().reserved_bytes == budget.snapshot().cpus == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="simultaneous plan loads")
@pytest.mark.parametrize("room", [1, 2, 3, 4])
def test_concurrent_parent_inputs_keep_one_complete_block_feasible(room):
    # Both initial plan loads finish together. With 1.5 plans of space
    # left over a caller must give back its plan before trying again.
    fixed, shared = 1_305_600, 981_321_984
    work = shared + local_stage._space(2500, 96)[0]
    budget = NodeBudget(2, work + room*fixed//2, resident_bytes=0)
    meet = Barrier(2, timeout=2.)

    def run(_):
        first = True
        def prepare(handles):
            nonlocal first
            if first:
                first = False
                meet.wait()
            return "ready", fixed, work

        with _workload(budget, 2, budget.capacity, 1.) as owner, owner.prepared(fixed, prepare) as plan:
            with _workload(budget, 2, budget.capacity, 1., group=owner) as child:
                with local_stage._jobs(child, shared, 2500, 96):
                    assert budget.snapshot().reserved_bytes <= budget.capacity
                    return plan

    with ThreadPoolExecutor(2) as team:
        jobs = [team.submit(run, i) for i in range(2)]
        for job in jobs:
            if room < 2:
                with pytest.raises(MemoryError):
                    job.result(timeout=4.)
            else:
                assert job.result(timeout=4.) == "ready"
    assert budget.snapshot().reserved_bytes == budget.snapshot().cpus == 0


def test_team_reprices_after_a_transient_job_returns(monkeypatch):
    node = NodeBudget(2, 100, resident_bytes=0)
    reached = Event()

    def offer():
        with _workload(node, 2, 100, 2.) as team:
            reserve = team.reserve_pool

            def observe(*args):
                ok = reserve(*args)
                if not ok:
                    reached.set()
                return ok

            monkeypatch.setattr(team, "reserve_pool", observe)
            with team.pool_capacity(2, 10, 20, extra=20, descriptors=(8, 2)) as count:
                assert team.parked == team.starting == 10*count
            if count:
                team.retire_pool(count*10)
            assert not team.short and not team.waiting
            return count

    with _workload(node, 2, 100, 2., independent=True) as peer, ThreadPoolExecutor(1) as pool:
        with peer.setup(workspace=10):
            assert peer.take(60)
            pending = pool.submit(offer)
            try:
                assert reached.wait(1)
                assert node.snapshot().reserved_bytes == 70
            finally:
                peer.release(60)
            assert pending.result(timeout=2) == 2
        # Never wait behind an enclosing call or fixed inputs.
        with peer.setup(workspace=70):
            assert pool.submit(offer).result(timeout=1) == 0
        assert peer.take(70)
        assert offer() == 0
        peer.release(70)
        # A reused reader releases no static space when it finishes.
        assert peer.take(70)
        peer.release(70, keep=True)
        assert peer.take(40, reuse=True)
        assert pool.submit(offer).result(timeout=1) == 0
        peer.release(40, reused=True)
        peer.retired(70)
    assert node.snapshot().reserved_bytes == 0


def test_optional_pool_never_waits_for_a_delivery():
    # The callback releases its inputs only after this new call returns.
    node = NodeBudget(2, 100, resident_bytes=0)
    with _workload(node, 2, 100, 2.) as owner, ThreadPoolExecutor(1) as peer:
        assert owner.take(60)

        def called():
            with _workload(node, 1, 100, 2.) as child:
                with child.pool_capacity(2, 10, 20, extra=20, descriptors=(8, 2)) as count:
                    assert count == 0
                with child.setup(workspace=35):
                    assert node.snapshot().reserved_bytes == 95

        peer.submit(called).result(timeout=1)
        owner.release(60)


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 3, reason="three simultaneous workers")
@pytest.mark.parametrize("room,slots", [(59, 0), (60, 2), (89, 2), (90, 3)])
def test_pool_charges_each_ready_batch_before_choosing_width(room, slots):
    node = NodeBudget(3, 100, resident_bytes=0, available_bytes=lambda: room)
    with _workload(node, 3, 100, 2) as team:
        # Limit the offer using both the task grant and the per-job cost.
        with team.pool_capacity(3, 10, 20, extra=20, descriptors=(8, 2)) as width:
            assert width == slots
            assert node.snapshot().reserved_bytes == 10*width
        if width:
            team.retire_pool(width*10)
        assert not team.waiting and not team.short


def test_failure_does_not_park_an_unbuilt_product():
    budget = NodeBudget(2, 4*_MIB, resident_bytes=0)
    with _workload(budget, 2, budget.capacity, .3) as owner:
        with pytest.raises(ValueError, match="failed read"), owner.setup(2, workspace=3*_MIB, retain=_MIB):
            raise ValueError("failed read")
        assert not owner.held and not owner.parked and not owner.cpus
        with owner.setup(workspace=budget.capacity):
            assert budget.snapshot().reserved_bytes == budget.capacity


def test_partial_reader_startup_failure_releases_interpreters_and_handles(monkeypatch):
    node = NodeBudget(2, 64*_MIB, resident_bytes=0)
    created = []
    def build(*args, **kw):
        if created:
            raise OSError("reader constructor failed")
        created.append(ThreadPoolExecutor(1))
        return created[0]

    monkeypatch.setattr(staging, "ProcessPoolExecutor", build)
    monkeypatch.setattr(staging, "variant_tasks", lambda *a, **k: ())
    monkeypatch.setattr(staging, "prepare", lambda *a, **k: dict(directory=None))
    with _workload(node, 2, node.capacity, .3) as client:
        with pytest.raises(OSError, match="reader constructor"), ExitStack() as stack:
            staging._readers(stack, client, None, SimpleNamespace(_curves={}), 1, 1, 2, (_MIB, 1, 1, _MIB))
        assert created[0]._shutdown
        assert client.starting == client.parked == client.held == 0


def test_unlimited_descriptor_grant_registers_writers(monkeypatch):
    budget = NodeBudget(2, 32*_MIB, resident_bytes=0)
    monkeypatch.setattr(resources.resource, "getrlimit", lambda key: (resources.resource.RLIM_INFINITY,)*2)
    with _workload(budget, 2, budget.capacity, 1) as owner:
        writers = {}
        with owner.file_capacity(writers=writers) as remaining:
            assert min(2, remaining//10) == 2 and owner.writers is writers


@pytest.mark.parametrize("memory", [550, 900])
def test_optional_qc_workers_leave_room_for_largest_saved_assessment(memory, monkeypatch):
    node = NodeBudget(2, memory*_MIB, resident_bytes=0)
    sizes = {"fresh1": 70_000, "fresh2": 70_000, "saved": 1_000_000}
    rows = {key: {"sites": length} for key, length in sizes.items()}
    state = dict(contigs=tuple(rows), samples=range(100),
                 bounds=dict(fresh1=10_000_000, fresh2=10_000_000, saved=100_000_000))
    monkeypatch.setattr(quality_stage, "_locations", lambda home, state, name, *args: (name,))
    monkeypatch.setattr(quality_stage, "_measurements", lambda *args: None)
    monkeypatch.setattr(records, "observation_plan", lambda name: (32768, 100, sizes[name], 0))
    with _workload(node, 1, node.capacity, 1, cancelled=Future()) as owner:
        with quality_stage._team(owner, 2, ["fresh1", "fresh2"], rows, None, state,
                                 quality.switches({}), "", None, ((), None)) as (team, width, _):
            assert width == 2
            assert isinstance(team, ThreadPoolExecutor) == (memory == 550)
            with _workload(node, 2, node.capacity, .2, group=owner) as child:
                quality_stage._reserve(child, "saved", 100, state["bounds"]["saved"])
                assert node.snapshot().reserved_bytes < node.capacity
    assert node.snapshot().reserved_bytes == node.snapshot().cpus == 0


@pytest.mark.parametrize("markers", [0, 1, 4])
def test_sparse_10000_sample_qc_fits_two_gib_without_a_dense_graph(markers):
    cap = 2 << 30
    fixed, transient, _ = quality.workspace(10000, markers, 1000, cap, quality.switches({}), 0)
    assert fixed + transient < cap


def test_precision_resizes_for_actual_pairs_then_returns_every_loan():
    # Bounded, nearly complete technical overlap with distinct profiles.
    rng = np.random.default_rng(21666)
    n, m = 16, 128
    probe = np.repeat(rng.poisson(3., (1, m, 2)), n, axis=0).astype(np.int32)
    probe[np.arange(n), np.arange(n), 1] += 1
    node = NodeBudget(2, 64*_MIB, resident_bytes=0)
    with _workload(node, 2, node.capacity, 5) as client, ThreadPoolExecutor(2) as team:
        dense = quality._precision(probe, np.arange(m), None, team, client)
        assert dense.supported_pairs == n*(n-1)//2
        assert np.all((dense.weight > 0.) & (dense.weight < .2))
        assert node.snapshot().reserved_bytes == node.snapshot().cpus == 0
        independent = quality._precision(probe[:, :1], np.arange(1), None, team, client)
        assert independent.supported_pairs == 0
        assert node.snapshot().reserved_bytes == node.snapshot().cpus == 0
