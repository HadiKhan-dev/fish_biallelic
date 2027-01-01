"""Joint admission for a tiny cross and a supplied painting panel in one process."""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Event

import numpy as np
import pytest

from haploom import checkpoints, execution, resources
from haploom.ancestry import paint
from haploom.checkpoints import paint_to_directory, painting_status, read_painting
from haploom.execution import paint_chromosomes
from haploom.replicates import run_replicates
from haploom.resources import NodeBudget
from haploom.simulation import simulate_cross

_RESIDENT = 512 << 20  # Shared interpreter, inputs, conversions and retained results.
_WORKER = 1 << 20  # Increment for one inline draw. Neither tiny case needs JIT.
_CPUS = min(2, len(os.sched_getaffinity(0)))
_CROSS = dict(
    seed=23, contig="a", positions_bp=[1, 2], intervals_morgans=[.25],
    founders={"p": [[0, 1], [0, 1]], "q": [[1, 0], [0, 1]]},
    offspring=[("c", "p", "q")], observed=[("c", "sample", 5)], error_rate=.01,
)
_PANEL = dict(panel=[[0, 0], [1, 1]], intervals_morgans=[.25], weights=[1, 3], rate_per_morgan=2,
              log_likelihoods=[[[0, -np.inf, -np.inf], [-1, 0, -3]], [[-3, -1, 0], [-10, -7, 0]]], sites=[1])
_TINY = dict(panel=[[1]], intervals_morgans=[], weights=[1], rate_per_morgan=1, log_likelihoods=[[[0, 0, 0]]])
_PAINT = dict(cpus=1, workspace_bytes=4096, batch_size=2, timeout_s=2)


def _observe(obs):
    return tuple(obs.ad.flat)


def _score(counts, truth):
    return counts, tuple(truth.origins.flat)


def _simulate(budget, emit, ids=(17,), *, cpus=1, timeout_s=2):
    return run_replicates(_CROSS, ids, analyze=_observe, score=_score, emit=emit,
                          cpus=cpus, worker_bytes=_WORKER, memory_bytes=2 * _WORKER, timeout_s=timeout_s, budget=budget)


def _idle(budget):
    state = budget.snapshot()
    assert (state.cpus, state.reserved_bytes, state.active_bytes) == (0, _RESIDENT, 0)


def _check_paint(result, data):
    expected = paint(**data)
    for field, reference in vars(expected).items():
        values = getattr(result, field)
        assert values.shape == reference.shape
        # Allow rounding well below a meaningful change in marginal probability.
        np.testing.assert_allclose(values, reference, rtol=1e-9, atol=1e-10)
        if field != "log_likelihood":
            np.testing.assert_array_equal(values > 0, reference > 0)
            np.testing.assert_array_equal(values >= .99, reference >= .99)
    np.testing.assert_array_equal(result.genotype_probability.argmax(-1), expected.genotype_probability.argmax(-1))


@contextmanager
def _during_delivery(budget, *, cpus=1):
    """Hold one CPU and one draw through emit while the other caller requests work."""
    entered, release = Event(), Event()
    rows = []

    def hold(replicate, summary):
        rows.append((replicate, summary))
        entered.set()
        assert release.wait(4)

    with ThreadPoolExecutor(1) as caller:
        run = caller.submit(_simulate, budget, hold, cpus=cpus)
        try:
            assert entered.wait(2)
            state = budget.snapshot()
            assert (state.cpus, state.reserved_bytes, state.active_bytes) == (1, _RESIDENT + _WORKER, _WORKER)
            yield release
        finally:
            release.set()
            assert run.result(timeout=2) == 1
    obs, truth = simulate_cross(**_CROSS, replicate=17)
    assert rows == [(17, _score(_observe(obs), truth))]  # Integer counts and origins.
    _idle(budget)


@pytest.mark.skipif(_CPUS < 2, reason="simultaneous deliveries require two CPUs")
@pytest.mark.parametrize("space,headroom", [(160, _WORKER), (_WORKER, 160)])
def test_other_caller_can_use_a_smaller_batch_then_reclaimed_memory(space, headroom):
    # The tiny batch needs 145 bytes. The large result alone needs 192.
    cap = _RESIDENT + _WORKER + space
    budget = NodeBudget(2, cap, resident_bytes=_RESIDENT, available_bytes=lambda: _WORKER + headroom)
    data = {"large": _PANEL, "tiny": _TINY}
    seen = []

    def check(name, first, result):
        state = budget.snapshot()
        assert state.reserved_bytes <= cap
        assert state.active_bytes <= state.headroom_bytes <= _WORKER + headroom
        if not seen:
            assert name == "tiny" and state.cpus == 2
            assert state.active_bytes > _WORKER and state.reserved_bytes > _RESIDENT + _WORKER
            release.set()
        else:
            assert state.cpus == 1 and 0 < state.active_bytes < _WORKER
        seen.append((name, first, result))

    with _during_delivery(budget) as release:
        assert paint_chromosomes(data, emit=check, budget=budget, **_PAINT) == 3
    assert [(name, first) for name, first, _ in seen] == [("tiny", 0), ("large", 0)]
    for name, _, result in seen:
        _check_paint(result, data[name])


def _unexpected(*args):
    pytest.fail("unexpected delivery")


@pytest.mark.parametrize("cpus,painters,room,live", [
    (1, 1, 2 * _WORKER, False), (2, 1, _WORKER, False), (3, 2, _WORKER, False), (3, 2, _WORKER, True),
])
def test_waiting_draw_gets_the_grant_before_painting_refills(monkeypatch, cpus, painters, room, live):
    if cpus > len(os.sched_getaffinity(0)):
        pytest.skip("this handoff requires more CPUs than the current affinity")
    # With a spare CPU the draw still needs every paint batch to return its bytes.
    budget = NodeBudget(cpus, _RESIDENT + room, resident_bytes=_RESIDENT)
    if live:
        # The operating system already sees occupied pages. Only a full
        # drain can restore the measured space the waiting draw needs.
        monkeypatch.setattr(resources, "_headroom", lambda limits: _RESIDENT + room - budget.snapshot().active_bytes)
    logs = _PANEL["log_likelihoods"]
    data = _PANEL | dict(log_likelihoods=logs + logs[:painters - 1])
    charge = execution._workspace(execution._inputs(**data), 1)
    entered, queued = Event(), Event()
    order = []
    wait = resources._Client.wait

    def notice_wait(client, deadline):
        queued.set()
        return wait(client, deadline)

    def painted(name, first, result):
        order.append((name, budget.snapshot().active_bytes))
        if len(order) == 1:
            entered.set()
            assert queued.wait(2)  # Hold the first result until the draw is waiting.

    def drawn(replicate, summary):
        order.append((replicate, budget.snapshot().active_bytes))

    monkeypatch.setattr(resources._Client, "wait", notice_wait)
    with ThreadPoolExecutor(1) as caller:
        job = caller.submit(paint_chromosomes, {"a": data}, emit=painted, budget=budget,
                            **(_PAINT | dict(cpus=painters, batch_size=1)))
        assert entered.wait(2)
        assert _simulate(budget, drawn) == 1
        assert job.result(timeout=2) == painters + 1
    draining = [("a", n * charge) for n in range(painters, 0, -1)]
    assert order == [*draining, (17, _WORKER), ("a", charge)]
    _idle(budget)


def test_one_sample_can_proceed_when_two_do_not_fit():
    logs = _PANEL["log_likelihoods"] + [[[0, -2, -1], [-1, 0, -3]]]
    covered = []
    # Two tracts take 354 bytes of scratch plus 96 bytes of output per sample.
    budget = NodeBudget(1, _RESIDENT + _WORKER, resident_bytes=_RESIDENT,
                        available_bytes=lambda: 4096 if covered else 512)

    def receive(name, first, result):
        size = len(result.log_likelihood)
        assert name == "c" and 1 <= size <= 2
        if not covered:
            assert size == 1 and budget.snapshot().active_bytes <= 512
        covered.extend(range(first, first + size))
        _check_paint(result, _PANEL | dict(log_likelihoods=logs[first:first + size]))

    data = {"c": _PANEL | dict(log_likelihoods=logs)}
    assert paint_chromosomes(data, emit=receive, budget=budget, **(_PAINT | dict(timeout_s=.2))) == 3
    assert sorted(covered) == [0, 1, 2]
    _idle(budget)


def test_preparation_waits_for_headroom_and_borrows_extra_cpus_only_for_verification(tmp_path, monkeypatch):
    visits = []
    pause_after = None

    def available():
        return 0 if len(visits) == pause_after else 4096

    budget = NodeBudget(_CPUS, _RESIDENT + _WORKER, resident_bytes=_RESIDENT, available_bytes=available)
    limits = _PAINT | dict(cpus=_CPUS, budget=budget)
    data = {"a": _PANEL, "b": _TINY}
    assert paint_to_directory(data, tmp_path, **limits) == {"a": 2, "b": 1}
    inputs, verify = execution._inputs, checkpoints._verify

    def convert(**options):
        visits.append(("convert", budget.snapshot().cpus))
        return inputs(**options)

    def check(*args):
        visits.append(("verify", budget.snapshot().cpus))
        return verify(*args)

    monkeypatch.setattr(execution, "_inputs", convert)
    monkeypatch.setattr(checkpoints, "_verify", check)
    # Lose headroom first before conversion, then just before verification.
    for pause_after in (0, len(data)):
        with pytest.raises(TimeoutError):
            paint_to_directory(data, tmp_path, **(limits | dict(timeout_s=.01)))
        assert visits == [("convert", 1)] * pause_after
        _idle(budget)
    visits.clear()
    pause_after = None
    assert paint_to_directory(data, tmp_path, **limits) == {"a": 0, "b": 0}
    assert visits == [("convert", 1)] * 2 + [("verify", _CPUS)] * 2
    _idle(budget)


def test_single_cpu_limits_even_verification_of_completed_checkpoints(tmp_path):
    budget = NodeBudget(1, _RESIDENT + 2 * _WORKER, resident_bytes=_RESIDENT)
    data = {"c": _PANEL}
    assert paint_to_directory(data, tmp_path, budget=budget, **_PAINT) == {"c": 2}
    brief = _PAINT | dict(cpus=_CPUS, timeout_s=.01)
    with _during_delivery(budget, cpus=_CPUS):
        with pytest.raises(TimeoutError):
            paint_chromosomes(data, emit=_unexpected, budget=budget, **brief)
        with pytest.raises(TimeoutError):
            paint_to_directory(data, tmp_path, budget=budget, **brief)
    assert paint_to_directory(data, tmp_path, budget=budget, **_PAINT) == {"c": 0}
    np.testing.assert_array_equal(painting_status(tmp_path, "c"), [True, True])
    [(first, result)] = read_painting(tmp_path, "c")
    assert first == 0
    _check_paint(result, _PANEL)
    _idle(budget)


def test_failed_source_worker_and_consumer_leave_the_shared_grant_reusable():
    budget = NodeBudget(_CPUS, _RESIDENT + _WORKER, resident_bytes=_RESIDENT)
    limits = _PAINT | dict(cpus=_CPUS, budget=budget)

    def ids():
        yield 17
        raise OSError("ID stream failed")

    def fail(*args):
        raise OSError("consumer failed")

    rows = {}
    with pytest.raises(OSError, match="ID stream"):
        _simulate(budget, rows.__setitem__, ids())
    assert list(rows) == [17]
    _idle(budget)
    impossible = _TINY | dict(log_likelihoods=[[[0, -np.inf, -np.inf]]])
    with pytest.raises(ValueError, match="impossible"):
        paint_chromosomes({"c": impossible}, emit=_unexpected, **limits)
    _idle(budget)
    with pytest.raises(OSError, match="consumer"):
        paint_chromosomes({"c": _PANEL}, emit=fail, **limits)
    _idle(budget)
    retry = {}
    assert _simulate(budget, retry.__setitem__) == 1
    assert retry == rows  # Integer counts and origins.
    _idle(budget)


@pytest.mark.parametrize("room,available,error", [(1, _WORKER, MemoryError), (_WORKER, 0, TimeoutError)])
def test_static_oversize_and_temporary_pressure_have_distinct_failures(room, available, error):
    budget = NodeBudget(1, _RESIDENT + room, resident_bytes=_RESIDENT, available_bytes=lambda: available)
    with pytest.raises(error):
        paint_chromosomes({"c": _PANEL}, emit=_unexpected, budget=budget, **(_PAINT | dict(timeout_s=.01)))
    _idle(budget)
    with pytest.raises(error):
        _simulate(budget, _unexpected, timeout_s=.01)
    _idle(budget)


@pytest.mark.parametrize("override", [dict(cpus=0), dict(cpus=len(os.sched_getaffinity(0)) + 1),
                                      dict(memory_bytes=0), dict(resident_bytes=-1)])
def test_invalid_node_grants(override):
    with pytest.raises(ValueError):
        NodeBudget(**(dict(cpus=1, memory_bytes=_WORKER, resident_bytes=0) | override))


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="four slots for a widening team")
@pytest.mark.parametrize("request_bytes", [41, 50])
def test_parked_chromosome_can_widen_while_peer_cannot_fit_after_readers_drain(request_bytes):
    node = NodeBudget(4, 100, resident_bytes=0)
    with resources._workload(node, 4, 100, 1) as owner, resources._workload(node, 4, 100, 1) as peer:
        assert owner.take(60)
        owner.release(60, keep=True)
        assert not peer.take(request_bytes)
        assert owner.take(5, reuse=True)
        for _ in range(3):
            assert owner.take(5)
        assert node.snapshot().reserved_bytes == 75
        owner.release(5, reused=True)
        for _ in range(3):
            owner.release(5)
        owner.retired(60)
        assert peer.take(request_bytes)
        peer.release(request_bytes)
        assert node.snapshot().reserved_bytes == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="concurrent calls")
def test_lazy_pool_reserves_only_memory_while_a_peer_uses_all_cpus():
    node = NodeBudget(2, 100, resident_bytes=0)
    with resources._workload(node, 2, 100, 1) as owner, resources._workload(node, 2, 100, 1) as peer:
        with peer.setup(2, workspace=30):
            assert not owner.reserve_pool(2, 20, 31)
            assert owner.reserve_pool(2, 20, 30)
            snap = node.snapshot()
            assert snap.cpus == 2 and snap.reserved_bytes == 70
            assert not owner.take(1)
        assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 40
        assert owner.take(60)
        owner.release(60)
        owner.worker_ready(1)
        owner.worker_ready(2)
        owner.retired(40)
    assert node.snapshot().reserved_bytes == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="concurrent calls")
def test_lazy_worker_startup_uses_live_headroom_until_its_reply():
    node = NodeBudget(2, 200, resident_bytes=0, available_bytes=lambda: 100)
    with resources._workload(node, 2, 200, 1) as owner, resources._workload(node, 2, 200, 1) as peer:
        with peer.setup(2, workspace=30):
            assert not owner.reserve_pool(2, 20, 31)
            assert owner.reserve_pool(2, 20, 30)
        assert not owner.take(61)
        owner.worker_ready(1)
        assert owner.starting == 20 and owner.take(61)
        owner.release(61)
        owner.worker_ready(2)
        owner.retired(40)
    assert node.snapshot().reserved_bytes == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="concurrent calls")
def test_earlier_feasible_peer_precedes_a_lazy_team_on_a_busy_node():
    node = NodeBudget(2, 100, resident_bytes=0)
    with (resources._workload(node, 2, 100, 1) as holder,
          resources._workload(node, 2, 100, 1) as peer,
          resources._workload(node, 2, 100, 1) as owner):
        with holder.setup(2, workspace=30):
            assert not peer.take(50)
            assert not owner.reserve_pool(2, 20, 10)
            assert owner.waiting and not owner.short
        assert peer.take(50)
        assert owner.reserve_pool(2, 20, 10)
        assert node.snapshot().cpus == 1 and node.snapshot().reserved_bytes == 90
        peer.release(50)
        owner.worker_ready(1)
        owner.worker_ready(2)
        owner.retired(40)
    assert node.snapshot().reserved_bytes == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="concurrent calls")
def test_index_reserve_checks_workspace_and_preserves_fairness_for_feasible_waiter():
    node = NodeBudget(2, 100, resident_bytes=0)
    with resources._workload(node, 2, 100, 1) as owner, resources._workload(node, 2, 100, 1) as peer:
        assert not owner.reserve(60, workspace=41)
        assert node.snapshot().reserved_bytes == 0
        assert owner.reserve(60, workspace=40)
        assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 60
        assert owner.take(20)
        assert not peer.take(30)
        assert not owner.take(5)  # This peer fits once the active batch returns.
        owner.release(20)
        assert peer.take(30)
        peer.release(30)
        owner.retired(60)
        assert node.snapshot().reserved_bytes == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="partial four-slot grant")
def test_fixed_team_relinquishes_failed_extra_request_before_first_worker_parks():
    node = NodeBudget(4, 100, resident_bytes=0)
    with resources._workload(node, 4, 100, 1) as team, resources._workload(node, 4, 100, 1) as peer:
        assert peer.take() and peer.take()
        assert team.take(20) and team.take(20)
        assert not team.take(20)
        team.clear_request()
        team.release(20, keep=True)
        assert peer.take()
        assert node.snapshot().cpus == 4 and node.snapshot().reserved_bytes == 40
        team.release(20, keep=True)
        team.retired(40)
        for _ in range(3):
            peer.release(0)


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="expand a team within a four-core grant")
def test_uniform_expansion_uses_one_fresh_measurement_and_returns_every_byte():
    samples = []
    free = 8*_WORKER

    def available():
        samples.append(free)
        return free

    node = NodeBudget(4, 8*_WORKER, resident_bytes=0, available_bytes=available)
    with resources._workload(node, 4, node.capacity, 2) as client, client.setup(workspace=_WORKER):
        for extra, slots in ((3, 4), (1, 2), (0, 1), (2, 3)):
            free = (extra+1)*_WORKER
            samples.clear()
            with pytest.raises(InterruptedError):
                with client.expand(4, _WORKER) as size:
                    assert size == slots
                    assert samples == [free]
                    usage = node.snapshot()
                    assert usage.cpus == size
                    assert usage.reserved_bytes == usage.active_bytes == size*_WORKER
                    raise InterruptedError
            assert (client.cpus, client.held, client.active) == (1, _WORKER, _WORKER)
    assert node.snapshot().cpus == node.snapshot().reserved_bytes == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="two teams require a four-core grant")
def test_waiting_peer_precedes_a_multi_slot_expansion():
    node = NodeBudget(4, 8*_WORKER, resident_bytes=0)
    with (resources._workload(node, 4, node.capacity, 2) as first, first.setup(),
          resources._workload(node, 4, node.capacity, 2) as second, second.setup()):
        with first.expand(3, _WORKER) as n:
            assert n == 3 and second.take(_WORKER) is None
        with first.expand(4, _WORKER) as n:
            assert n == 1 and node.snapshot().cpus == 2
        with second.expand(4, _WORKER) as n:
            assert n == 3 and node.snapshot().active_bytes == 2*_WORKER
    assert node.snapshot().cpus == node.snapshot().reserved_bytes == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="three spare CPUs and an active peer")
def test_smaller_team_can_only_catch_up_to_a_peer_with_an_earlier_turn():
    node = NodeBudget(4, 8*_WORKER, resident_bytes=0)
    with (resources._workload(node, 4, node.capacity, 2) as batch,
          resources._workload(node, 4, node.capacity, 2) as peer, peer.setup(workspace=_WORKER)):
        assert batch.take(_WORKER, width=3) == 3
        assert peer.take(_WORKER) is None and peer.waiting
        batch.release(3*_WORKER, slots=3)
        # Three CPUs are free, but taking any more than one would pass
        # the earlier request. Verify a new loan before that peer clears.
        assert batch.take(_WORKER, width=3) == 1
        assert node.snapshot().cpus == 2 and peer.take(_WORKER)
        peer.release(_WORKER)
        batch.release(_WORKER)
    assert node.snapshot().cpus == node.snapshot().reserved_bytes == 0


@pytest.mark.parametrize("progress", [False, True])
def test_qc_waiter_uses_peer_progress_only_during_admission(monkeypatch, progress):
    from haploom import quality_stage

    now = 0.
    monkeypatch.setattr(resources, "monotonic", lambda: now)
    monkeypatch.setattr(quality_stage, "monotonic", lambda: now)
    monkeypatch.setattr(quality_stage.records, "observation_plan", lambda ad: (5, 100, 1000, 0))
    monkeypatch.setattr(quality_stage.qc, "workspace", lambda *args: (20, 15, 65))
    monkeypatch.setattr(quality_stage.qc, "resident", lambda *args: 20)
    node = NodeBudget(1, 100, resident_bytes=0)
    with resources._workload(node, 1, 100, 1) as owner, resources._workload(node, 1, 100, 1) as peer:
        assert owner.reserve(50, workspace=10)

        def advance(delay):
            nonlocal now
            now += .4
            if now > 1.5:
                owner.retired(50)
            elif progress:
                node.record_progress()

        monkeypatch.setattr(node._change, "wait", advance)
        if progress:
            assert quality_stage._reserve(peer, None, 100, 1000) == (5, 5)
            peer.retired(25)
        else:
            with pytest.raises(TimeoutError, match="insufficient CPU or memory"):
                quality_stage._reserve(peer, None, 100, 1000)
            owner.retired(50)
    assert node.snapshot().reserved_bytes == 0


def test_sparse_admission_scales_with_deep_input_cells():
    from haploom import quality

    n, m = 320, 220_000
    node = NodeBudget(1, 16 << 30, resident_bytes=0)
    settings = quality.switches({})
    size, unit, low = quality.workspace(n, m, 16_000_000, node.capacity, settings, 0)
    _, _, high = quality.workspace(n, m, 16_000_000, node.capacity, settings, n*m)
    # The graph and histogram are successive peaks. Compare two
    # histograms larger than the graph to isolate the deep-cell cost.
    _, _, half = quality.workspace(n, m, 16_000_000, node.capacity, settings, n*m//2)
    assert high-half == 256*n*m//2
    assert low <= half and low < node.capacity < high
    with resources._workload(node, 1, node.capacity, 1) as a, resources._workload(
            node, 1, node.capacity, 1) as b:
        assert a.reserve(size, unit, peak=low)
        assert not b.reserve(size, unit, peak=high)
        assert b.reserve(size, unit, peak=low)
        a.retired(size)
        b.retired(size)
    assert node.snapshot().reserved_bytes == 0

@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="shared chromosome waves")
def test_chromosome_teams_rebalance_on_release_and_memory_pressure():
    unit = 16 << 20
    available = 8 * unit
    node = NodeBudget(4, available, resident_bytes=0, available_bytes=lambda: available)
    with (resources._workload(node, 1, node.capacity, 5) as owner,
          resources._workload(node, 4, node.capacity, 5, group=owner) as long):
        with resources._workload(node, 4, node.capacity, 5, group=owner) as short:
            # A queued request for an infeasible reservation cannot use
            # a CPU. An admitted fit receives half of the next wave.
            assert not short.reserve(9*unit)
            with long.setup(4, workspace=unit, extra_slot_bytes=unit) as all_slots:
                assert all_slots == 4
            assert short.reserve(unit)
            with (long.setup(4, workspace=unit, extra_slot_bytes=unit) as a,
                  short.setup(4, workspace=unit, extra_slot_bytes=unit) as b):
                assert (a, b) == (2, 2)
                assert node.snapshot().reserved_bytes == 5*unit
                with long.expand(4, 0) as helpers:
                    assert helpers == 1
            short.retired(unit)
        available = 2*unit
        with long.setup(4, workspace=unit, extra_slot_bytes=unit) as slots:
            assert slots == 2
        available = 8*unit
        with long.setup(4, workspace=unit, extra_slot_bytes=unit) as slots:
            assert slots == 4
    assert not node.snapshot().reserved_bytes and not node.snapshot().cpus


def test_peak_change_cannot_block_an_already_admitted_result():
    node = NodeBudget(2, 100, resident_bytes=0)
    with (resources._workload(node, 2, 100, 1.) as active,
          resources._workload(node, 2, 100, 1.) as first,
          resources._workload(node, 2, 100, 1.) as later):
        assert active.take(50)
        assert not first.reserve(40, 20, peak=20)
        assert not later.reserve(10, 20, peak=60)
        active.release(50)
        assert first.reserve(40, 20, peak=20)
        assert not later.reserve(10, 20, peak=60)
        assert first.take(20)
        first.release(20)
        first.retired(40)
        assert later.reserve(10, 20, peak=60)
        later.retired(10)


def test_blocked_peak_preserves_turn_and_does_not_wake_an_identical_waiter(monkeypatch):
    node = NodeBudget(2, 100, resident_bytes=0)
    with (resources._workload(node, 2, 100, 1.) as owner,
          resources._workload(node, 2, 100, 1.) as later):
        with resources._workload(node, 2, 100, 1.) as busy:
            assert busy.take(50)
            assert not owner.reserve(40, 20, peak=20)
            assert not later.reserve(10, 50, peak=60)
            busy.release(50)
        assert owner.reserve(40, 20, peak=20)
        # The other client's current footprint of 60 could fit but
        # parking its index would strand its required 60-byte peak.
        assert owner.take(20)
        owner.release(20)
        wakeups = []
        monkeypatch.setattr(node._change, "notify_all", lambda: wakeups.append(True))
        turn = later.turn
        for _ in range(2):
            assert not later.reserve(10, 50, peak=60)
        assert later.turn == turn and not wakeups
        owner.retired(40)
        assert later.reserve(10, 50, peak=60)
        later.retired(10)


def test_continuing_and_sampled_bytes_do_not_return_twice(monkeypatch):
    # A continuing 40-byte workspace and a 50-byte queued task cannot
    # both fit when live availability falls from 100 to 70.
    free = 100
    monkeypatch.setattr(resources, "_headroom", lambda _: free)
    node = NodeBudget(3, 200, resident_bytes=0)
    with (resources._workload(node, 3, 200, 1.) as a, a.setup(workspace=40),
          resources._workload(node, 3, 200, 1.) as b,
          resources._workload(node, 3, 200, 1.) as c):
        assert b.reserve(20)
        free = 70
        assert not c.take(50)
        assert not a.has_waiter()
        assert b.take(10)
        b.release(10)
        with a.expand(2, 10) as slots:
            assert slots == 2
        b.retired(20)
    resident, free = 0, 100
    monkeypatch.setattr(resources, "_tree_bytes", lambda: resident)
    node = NodeBudget(2, 100, resident_bytes=0, monitor_processes=True)
    with (resources._workload(node, 2, 100, 1.) as a,
          resources._workload(node, 2, 100, 1.) as b,
          resources._workload(node, 2, 100, 1.) as c):
        assert a.take(20)
        resident, free = 20, 5
        # With the sampled batch already credited, a drain can only
        # restore 25. The small job already fits.
        assert a.fits_after_drain(25)
        assert not c.reserve(10, 20, peak=20)
        assert b.reserve(5)
        a.release(20)
        b.retired(5)


def test_returning_memory_goes_to_waiter_before_a_later_loan():
    node = NodeBudget(4, 100, resident_bytes=0)
    with (resources._workload(node, 4, 100, 1.) as a, a.setup(workspace=10),
          resources._workload(node, 4, 100, 1.) as b, b.setup(workspace=10),
          resources._workload(node, 4, 100, 1.) as c):
        assert c.take(75)
        assert not a.take(90)
        assert not b.take(10)
        c.release(75)
        with a.expand(2, 10) as slots:
            assert slots == 1
        assert b.take(10)
        b.release(10)


def test_peak_only_pressure_requests_retirement_of_parked_workers():
    node = NodeBudget(2, 100, resident_bytes=0)
    with (resources._workload(node, 2, 100, 1.) as pool,
          resources._workload(node, 2, 100, 1.) as fit):
        assert pool.reserve_pool(1, 40, 10)
        pool.worker_ready(1)
        assert not fit.reserve(10, 20, peak=60)
        assert pool.should_retire()
        pool.retired(40)
        assert fit.reserve(10, 20, peak=60)
        fit.retired(10)


def test_queue_under_new_pressure_can_drain_the_admitted_fit(monkeypatch):
    free = 100
    monkeypatch.setattr(resources, "_headroom", lambda _: free)
    node = NodeBudget(2, 100, resident_bytes=0)
    with (resources._workload(node, 2, 100, 1.) as owner,
          resources._workload(node, 2, 100, 1.) as first,
          resources._workload(node, 2, 100, 1.) as next_fit):
        assert owner.reserve(40, 20, peak=20)
        free = 25
        assert not first.reserve(10, 20, peak=20)
        # Only this smaller queued request fits the current headroom.
        assert next_fit.reserve(5, 10, peak=10)
        assert owner.take(20)
        owner.release(20)
        owner.retired(40)
        next_fit.retired(5)
        free = 100
        assert first.reserve(10, 20, peak=20)
        first.retired(10)


def test_loan_queues_behind_an_equal_peer_and_restores_the_producer():
    node = NodeBudget(3, 100, resident_bytes=0)
    with (resources._workload(node, 3, 100, 1.) as a, a.setup(workspace=10),
          resources._workload(node, 3, 100, 1.) as b, b.setup(workspace=10)):
        with resources._workload(node, 1, 100, 1.) as c, c.setup(workspace=10):
            assert not a.take(90)
            assert not b.take(10)
        turn = a.turn
        with a.expand(2, 10) as slots:
            assert slots == 1
        assert a.turn == turn and a.waiting
        assert b.take(10)
        b.release(10)


def test_fixed_workspace_and_starting_workers_are_unavailable_to_a_queued_client():
    node = NodeBudget(2, 200, resident_bytes=0, available_bytes=lambda: 100)
    with (resources._workload(node, 2, 200, 1.) as owner,
          resources._workload(node, 2, 200, 1.) as peer):
        with owner.setup(workspace=60):
            assert not peer.take(50)
            assert not owner.has_waiter()
            assert owner.reserve_pool(2, 10, 0)
            owner.worker_ready(1)
            owner.worker_ready(2)
            owner.retired(20)
        peer.clear_request()
        assert owner.reserve_pool(2, 20, 30)
        assert not peer.take(65)
        assert owner.take(25) and owner.take(25)
        owner.release(50, slots=2)
        owner.worker_ready(3)
        owner.worker_ready(4)
        assert peer.take(65)
        peer.release(65)
        owner.retired(40)


def test_quality_thread_failure_reaches_a_peer_before_shutdown(monkeypatch):
    from concurrent.futures import Future
    from haploom import quality

    node = NodeBudget(2, 100, resident_bytes=0)
    cancelled, started, stop = Future(), Event(), Event()
    monkeypatch.setattr(resources, "_SHUTDOWN_S", .01)

    def read(i):
        if i:
            assert started.wait(2.)
            raise OSError("chromosome B")
        started.set()
        stop.wait(3.)

    with (resources._workload(node, 2, 100, 2., cancelled=cancelled) as owner,
          resources._workload(node, 2, 100, 2., cancelled=cancelled) as peer,
          ThreadPoolExecutor(2) as pool):
        try:
            with pytest.raises(OSError, match="chromosome B") as caught:
                quality._map_bounded(pool, read, range(2), 2, owner)
            with pytest.raises(OSError, match="chromosome B") as forwarded:
                peer.take(10)
            assert forwarded.value is caught.value
        finally:
            stop.set()


def test_link_publication_observes_memory_returned_since_last_sample(monkeypatch):
    resident = 0
    monkeypatch.setattr(resources, "_tree_bytes", lambda: resident)
    node = NodeBudget(2, 100, resident_bytes=0, monitor_processes=True)
    with (resources._workload(node, 2, 100, 1.) as owner, owner.setup(workspace=40),
          resources._workload(node, 1, 100, 1.) as lane):
        assert lane.take(40)
        resident = 80
        assert owner.fits_after_drain(20)
        lane.release(40)
        resident = 40
        owner.extend_result(30)
        assert node.process_bytes == 40 and owner.held == 70
        owner.retired(30)
    assert not node.snapshot().reserved_bytes


def test_loan_recall_uses_live_headroom_and_the_parked_owner():
    node = NodeBudget(4, 100, resident_bytes=0, available_bytes=lambda: 60)
    with (resources._workload(node, 4, 100, 1.) as helpers,
          resources._workload(node, 4, 100, 1.) as owner,
          resources._workload(node, 1, 100, 1.) as peer, owner.setup(workspace=20)):
        assert helpers.borrow_idle(10, 2) == 2
        assert not peer.take(30) and helpers.has_waiter()
        helpers.release(20, slots=2)
        assert peer.take(30)
        peer.release(30)
        # This request cannot run until the current owner retires.
        assert not peer.take(45)
        assert not helpers.has_waiter()
        assert helpers.borrow_idle(10, 3) == 3
        # A repeated failed CPU request still carries the byte demand.
        assert not peer.take(45)
        assert not helpers.has_waiter()
        helpers.release(30, slots=3)


def test_nested_probe_preserves_the_producers_queued_turn():
    node = NodeBudget(4, 100, resident_bytes=0)
    with resources._workload(node, 3, 100, 1.) as client, client.setup(2):
        assert not client.take(120)
        turn = client.turn
        with client.expand(3, 1):
            assert client.cpus == client.maximum
            assert client.turn == turn and client.short
        client.clear_request()
        assert client.cpus == 2


def test_link_reservations_wait_for_transient_pressure_and_reject_impossible_size():
    from time import sleep
    node = NodeBudget(2, 100, resident_bytes=0)
    with (resources._workload(node, 2, 100, 1.) as owner, owner.setup(workspace=45),
          resources._workload(node, 1, 100, 1.) as peer, ThreadPoolExecutor(1) as pool):
        assert peer.take(20)
        def finish():
            sleep(.05)
            peer.release(20)
        done = pool.submit(finish)
        owner.extend_result(48)
        done.result(timeout=1.)
        assert owner.held == 93
        with pytest.raises(MemoryError):
            owner.extend_result(8)
        owner.retired(48)
    assert node.snapshot().reserved_bytes == 0


@pytest.mark.parametrize("failure", [False, True])
def test_cached_ordered_replies_cannot_mask_a_stalled_or_failed_peer(failure, monkeypatch):
    from concurrent.futures import Future

    now = [0.]
    monkeypatch.setattr(resources, "monotonic", lambda: now[0])

    class Submit:
        def submit(self, *args):
            return Future()

    node = NodeBudget(3, 100, resident_bytes=0)
    with resources._workload(node, 3, 100, 1.) as client:
        q = resources._Replies(client, timed=True)
        a, b, c = [q.submit(Submit(), int, 0) for _ in range(3)]
        b.set_result(2)
        a.set_result(1)
        assert q.result(a) == 1
        if failure:
            c.set_exception(ValueError("late"))
        else:
            now[0] += 1.1
        with pytest.raises(ValueError if failure else TimeoutError):
            q.result(b)
        c.cancel()


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("hint", [0, 2, 30])
def test_ordered_work_uses_actual_grants_and_returns_unused_slots(owned, hint, monkeypatch):
    # The hint predicts the next lease. It must neither limit the job
    # stream nor leak the unused part of a grant at the end of the stream.
    pool_size, size = 4, 1 << 20
    node = NodeBudget(pool_size, 3*size, resident_bytes=0)
    requests = []

    class Items:
        current = 0

        def __iter__(self):
            return self

        def __length_hint__(self):
            return hint

        def __next__(self):
            if self.current >= 5:
                raise StopIteration
            self.current += 1
            return self.current

    with (resources._workload(node, pool_size, node.capacity, 5.) as client,
          ThreadPoolExecutor(pool_size) as team,
          client.setup(workspace=size) if owned else nullcontext()):
        before = node.snapshot()
        take = client.take

        def record(*args, **kwargs):
            result = take(*args, **kwargs)
            if result:
                requests.append(int(result))
            assert client.held == client.cpus*size <= 3*size
            return result

        monkeypatch.setattr(client, "take", record)
        owner = size if owned else None
        work = resources._ordered(team, client, lambda i: i*i, Items(), size, owner_bytes=owner)
        assert list(work) == [1, 4, 9, 16, 25]
        assert client.cpus == before.cpus and client.held == before.reserved_bytes
        if hint >= 2:
            assert max(requests) >= 2
        else:
            assert max(requests) == 1
    assert node.snapshot().reserved_bytes == node.snapshot().cpus == 0


@pytest.mark.parametrize("trouble", ["early", "producer", "worker"])
def test_ordered_partial_wave_releases_on_interruption(trouble):
    size = 1 << 20
    node = NodeBudget(4, 4*size, resident_bytes=0)

    class Items:
        def __init__(self):
            self.jobs = iter(range(5))

        def __iter__(self):
            return self

        def __length_hint__(self):
            return 5

        def __next__(self):
            x = next(self.jobs)
            if trouble == "producer" and x == 2:
                raise ValueError("producer")
            return x

    def calculate(x):
        if trouble == "worker" and x == 1:
            raise ValueError("worker")
        return x

    with resources._workload(node, 4, node.capacity, 5.) as client, ThreadPoolExecutor(4) as team:
        results = resources._ordered(team, client, calculate, Items(), size)
        if trouble == "early":
            assert next(results) == 0
            results.close()
        else:
            with pytest.raises(ValueError, match=trouble):
                list(results)
        assert client.held == client.cpus == 0
        assert node.snapshot().reserved_bytes == node.snapshot().cpus == 0


def test_admitted_result_can_grow_while_another_client_queues():
    node = NodeBudget(1, 64 << 20, resident_bytes=0)
    with (resources._workload(node, 1, node.capacity, 1.) as owner,
          resources._workload(node, 1, node.capacity, 1.) as peer):
        with owner.setup():
            assert not peer.take()
            assert owner.reserve(48)
            assert not owner.reserve(node.capacity)
            owner.retired(48)
        assert peer.take()
        peer.release(0)
    assert node.snapshot().reserved_bytes == 0


def test_only_the_remaining_grant_can_be_lent_to_nested_helpers():
    node = NodeBudget(4, 64 << 20, resident_bytes=0)
    with resources._workload(node, 2, node.capacity, 1.) as client, client.setup():
        with client.expand(2, 1) as outer, client.expand(4, 1) as inner:
            assert (outer, inner, client.cpus) == (2, 1, 2)
        assert client.cpus == 1
