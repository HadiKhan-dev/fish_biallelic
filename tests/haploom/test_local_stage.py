"""The public pilot and selected local dictionaries share one experiment."""

import csv
import json
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock, get_ident
from time import monotonic

import numpy as np
import pytest

from haploom import api, family_stage, local_stage, local_store, runs
from haploom.resources import NodeBudget, _workload

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs/examples/observed.toml"
BIN = ROOT / "bin/haploom"


def test_correlated_loss_reserves_a_prefix_per_concurrent_helper():
    # At large N and modest marker width, a per-library prefix can
    # exceed both the copying sweep and the phase pair reservations.
    n, width = 10000, 96
    _, scratch = local_stage._space(n, width, 4)
    assert scratch >= 4*n*(width+1) + 3*8*n


def test_optional_workers_leave_a_turn_and_room_for_the_next_block():
    from contextlib import ExitStack
    from dataclasses import replace
    from functools import partial
    from operator import call

    n, width = 132, 64
    nbytes = (local_stage._retained(4 << 20, n, 2*width, 32)
              + 2*local_stage._space(n, width, 32)[0]+2*local_stage._INTERPRETER+(1 << 20))
    node = NodeBudget(2, nbytes, resident_bytes=0)

    def enter(stack, rows):
        plan = local_stage._retained(4 << 20, n, 2*width, rows)
        size = plan + local_stage._space(n, width, rows)[0]
        return plan, stack.enter_context(local_stage._operators(node, 60, None, n, [width]*64, size, rows=rows))

    with _workload(node, 2, node.capacity, .5) as client:
        with ExitStack() as stack:
            with _workload(node, 2, node.capacity, .5) as peer, peer.setup(2):
                # A busy peer can delay the first fit. The memory
                # reservation for lazy workers needs no extra CPU.
                plan, execute = enter(stack, 32)
                assert execute is not call
                assert node.snapshot().cpus == 2
            with local_stage._jobs(client, plan, n, width):
                # Exercise a real child, including transfer, startup charge,
                # ordered sample batches and the width-growth reply.
                local = local_stage.local
                seen = np.ones((n, 8), bool)
                dosage = (np.arange(n) % 3)[:, None, None]
                gl = np.broadcast_to(np.where(dosage == np.arange(3), 0., -10.), (n, 8, 3))
                block = local.LocalBlock(gl, np.broadcast_to([.25, .5, .25], gl.shape),
                                         seen, np.zeros(7), row_room=32)
                starts = np.repeat(np.arange(2, dtype=np.int8)[:, None], 8, axis=1)
                release = partial(local._release, swapped=None, outlier=.001, mass=.01, starts=(starts,))
                expected = release(block)
                actual = execute(release, block)
                np.testing.assert_array_equal(actual.calls, expected.calls)
                # Continuous probabilities can differ in reduction order.
                np.testing.assert_allclose(actual.alt_probability, expected.alt_probability,
                                           rtol=1.e-8, atol=1.e-9)
                team = execute.args[1]
                assert sum(team.progress) > 0 and team.starting < 2*local_stage._INTERPRETER
                with pytest.raises(local.LargerPanel) as raised:
                    execute(release, replace(block, row_room=1))
                assert raised.value.args[0] > 1 and len(team.slots) == 2
                assert node.snapshot().cpus == 1

        def attempt(*, rows):
            with ExitStack() as stack:
                plan, execute = enter(stack, rows)
                with local_stage._jobs(client, plan, n, width, rows):
                    if rows.rows == 32:
                        assert execute is not call
                        raise local_stage.local.LargerPanel(33)
                    assert rows.rows == 64 and execute is call

        local_stage._sized(attempt)
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


def test_contig_admission_preserves_the_memory_of_the_admitted_workers():
    # A chromosome replaces one active block, not every block in its queue.
    block = local_stage._space(116, 360)[0]
    archive = 5*block
    for lanes in (1, 2):
        size = 2*(block + local_stage._INTERPRETER) + lanes*archive
        node = NodeBudget(2, size, resident_bytes=0)
        with local_stage._operators(node, 5, None, 116, [360]*80, archive+block) as execute:
            _, team = execute.args
            assert len(team.slots) == 2 and team.lanes == lanes
        assert node.snapshot().reserved_bytes == 0


def test_process_budget_counts_wide_blocks_and_lends_idle_sample_lanes():
    from operator import call

    # Exercise the actual pool builder within the test's two CPU slots.
    size = local_stage._space(116, 360)[0]
    node = NodeBudget(2, 2*(size + local_stage._INTERPRETER) + (1 << 20), resident_bytes=0)
    for count in (1, 2, 8, 80):
        with local_stage._operators(node, 5, None, 116, [360]*count, size) as execute:
            if count < 80:
                assert execute is call
            else:
                _, team = execute.args
                assert len(team.slots) == 2
        assert node.snapshot().reserved_bytes == 0


def test_pilot_growth_drains_the_process_pool_without_failure_shutdown(monkeypatch):
    from haploom.local import LargerPanel

    # Raise from the same two nested contexts as a completed pilot block
    # asking for more rows. The next fit must inherit a healthy grant.
    node = NodeBudget(2, 2 << 30, resident_bytes=0)
    width = 64
    classes = local_stage.ProcessPoolExecutor
    killed = []
    original = classes.kill_workers

    def fail(self):
        killed.append(True)
        original(self)

    monkeypatch.setattr(classes, "kill_workers", fail)
    with _workload(node, 2, node.capacity, 10) as client:
        with pytest.raises(LargerPanel):
            with local_stage._operators(node, 10, None, 320, [width]*32, 128 << 20) as run:
                assert len(run.args[1].slots) == 2
                with local_stage._jobs(client, 1 << 20, 320, width):
                    raise LargerPanel(33)
        assert client.take(32 << 20)
        client.release(32 << 20)
    assert not killed
    assert node.snapshot().reserved_bytes == 0


def test_room_for_local_blocks_follows_grant_and_widens_on_demand():
    # Use the same widths in the busy and idle plans. A live count above
    # either initial price must still reach the normal search.
    low = local_stage._BLOCK_ROOM
    wide = local_stage.local.PanelRoom.limits(32)
    peak = local_stage._INTERPRETER + local_stage._space(320, 600, wide)[0]
    for cap, first in [(8*peak-1, low), (8*peak, wide)]:
        steps = []

        def fit(*, rows):
            actual = local_stage._block_room(rows, 320, [500, 600]*6, 8, cap, lambda _: 0)
            steps.append(actual)
            if actual.rows < 20:
                raise local_stage.local.LargerPanel(20)
            return actual

        assert local_stage._sized(fit, initial=low) == wide
        assert steps == ([first, wide] if first == low else [wide])
        assert steps[0].archive == steps[-1].archive
    # A sparse tail only pays for the three remaining blocks.
    assert local_stage._block_room(low, 320, [600]*3, 128, 3*peak, lambda _: 0) == wide


def test_optional_room_preserves_space_for_the_resident_chromosome():
    # Three workers alone fit the larger offer at 1 GB. Its 100k-site
    # archive would make even one block unaffordable. A larger grant
    # must not strand a chromosome which fits on the smaller grant.
    n = 100
    plan = local_stage._Plan(8 << 20, 0, (None,)*1000, (100,)*1000, ())

    def shared(rows):
        return local_stage._footprint(plan, n, rows, 0)

    for cap in (980_000_000, 1_000_000_000, 2_000_000_000):
        room = local_stage._block_room(local_stage._BLOCK_ROOM, n, plan.widths, 3, cap, shared)
        work = local_stage._space(n, 100, room)[0]
        assert shared(room) + work <= cap
        assert room.rows == (16 if cap < 2_000_000_000 else 32)


def test_empty_selection_still_needs_owner_space():
    n = 2500
    first = local_stage._BLOCK_ROOM
    room = 40_000_000
    offered = local_stage._block_room(first, n, (), 3, room, lambda _: 0)
    assert offered == first
    assert local_stage._space(n, 0, offered)[0] < room < local_stage._space(n, 0, 32)[0]


def test_retaining_more_candidates_does_not_expand_diploid_scratch():
    local = local_stage.local
    first, second = [], []

    def attempt(*, rows):
        first.append(local_stage._space(320, 64, rows))
        second.append(local_stage._retained(0, 320, 640, rows))
        if len(first) == 1:
            # A pilot archive of many small hypotheses exceeds 32
            # storage units, yet no candidate needs that many rows.
            raise local.LargerPanel(0, archive=43)
        assert rows.archive >= 43 and rows.rows == 32
        return rows

    room = local_stage._sized(attempt)
    assert len(first) == 2 and first[1][1] == first[0][1]
    assert second[1] > second[0]
    assert first[1][0] < local_stage._space(320, 64, 64)[0]
    combined = local.PanelRoom(35, 0).merged(local.PanelRoom(0, room.archive))
    assert combined.rows == 35 and combined.archive == room.archive


def test_short_queues_need_both_startup_work_and_contention():
    # Planning needs no actual pool. Probe the two original short
    # feedback jobs and the heavy queues which used just five CPUs.
    assert local_stage._processes(4, 64, [96, 96]) == 0
    assert local_stage._processes(128, 64, [256, 256]) == 0
    for count in (3, 6, 11):
        assert local_stage._processes(128, 2500, [64]*count) == count
    assert local_stage._processes(128, 320, [64]*6) == 6


@pytest.mark.parametrize("sites,workspace", [(np.int64(4), 0), (360, np.int64(512 << 20))])
def test_progress_counters_follow_the_admitted_pool_size(sites, workspace):
    # A small projected marker count or the remaining RAM can set the
    # limit. Both bounds come from arrays in the discovery pilot.
    size = local_stage._space(116, sites)[0]
    # The compulsory workspace covers the first block. Give a third
    # block RAM in the cell-limited case and only two in the RAM limit.
    admitted = 2 if workspace else 3
    node = NodeBudget(4, int(workspace+admitted*(size+local_stage._INTERPRETER)+(1 << 20)), resident_bytes=0)
    with local_stage._operators(node, 5, None, 116, [sites]*32, workspace+size) as execute:
        _, team = execute.args
        assert len(team.progress) == len(team.slots) == 2
    assert node.snapshot().reserved_bytes == 0


@pytest.mark.parametrize("batches", [1, 2])
@pytest.mark.parametrize("peer_busy", [False, True])
def test_running_child_borrows_from_a_finished_peer_and_returns_its_scratch(monkeypatch, peer_busy, batches):
    # Exercise the actual dispatch, wait loop and sample slices with both
    # sides in the test process so the handover can be synchronized.
    from contextlib import nullcontext
    from haploom.local import LocalBlock

    # Even a single sample vector can have several independent pairs.
    n, sites = batches * local_stage._BATCH, 128
    work, scratch = local_stage._space(n, sites)
    node = NodeBudget(2, 2 << 30, resident_bytes=0)
    ready, resume = Event(), Event()
    tile = np.zeros((n, sites, 3))
    data = LocalBlock(tile, tile, np.ones((n, sites), bool), np.zeros(sites-1))

    def fit(block):
        ready.set()
        assert resume.wait(3)
        until = monotonic() + 3
        while monotonic() < until:
            owners = {}
            active = []

            def compute(i):
                owners[i] = get_ident()
                active.append(node.snapshot())
                Event().wait(.002)

            # A job wider than one vector can grow while in flight.
            block.map_work(compute, range(16))
            assert sorted(owners) == list(range(16))
            if len(set(owners.values())) > 1:
                return max(active, key=lambda state: state.cpus)
            Event().wait(.002)
        raise AssertionError("no sample helper after the other block returned")

    with (_workload(node, 2, node.capacity, 5) as team, _workload(node, 2, node.capacity, 5) as owner,
          _workload(node, 2, node.capacity, 5) as peer, ThreadPoolExecutor(1) as main,
          ThreadPoolExecutor(1) as worker):
        assert team.reserve_pool(1, local_stage._INTERPRETER, work)
        team.rows = 32
        team.slots, team.progress, team.helpers = [0], [0], [0]
        team.guard = Lock()
        monkeypatch.setattr(local_stage, "_guard", team.guard, raising=False)
        monkeypatch.setattr(local_stage, "_progress", team.progress, raising=False)
        monkeypatch.setattr(local_stage, "_helpers", team.helpers, raising=False)
        team.widths = [0]
        monkeypatch.setattr(local_stage, "_demand", team.widths, raising=False)
        with owner.setup(workspace=work):
            base = node.snapshot().reserved_bytes
            with peer.setup() if peer_busy else nullcontext():
                future = main.submit(local_stage._submit, worker, team, fit, data, block=True)
                assert ready.wait(3)
                # An idle lane at dispatch used to strand the calculation
                # in the caller while the admitted child sat unused.
                assert not team.slots
                if peer_busy:
                    assert not team.borrow_idle(scratch)
            resume.set()
            used = future.result(timeout=5)
            assert (used.cpus, used.reserved_bytes) == (2, base+scratch)
            assert (node.snapshot().cpus, node.snapshot().reserved_bytes) == (1, base)
        team.retired(local_stage._INTERPRETER)
    assert node.snapshot().cpus == node.snapshot().reserved_bytes == 0


def test_simultaneous_blocks_share_lanes_then_join_before_giving_them_back():
    from haploom.local import LocalBlock

    # Two block owners plus two helpers. Each block has two sample
    # vectors even though the reservation permits many founder pairs.
    n, width = 2*local_stage._BATCH, 40
    data = np.zeros((n, width, 3))
    block = LocalBlock(data, data, np.ones((n, width), bool), np.zeros(width-1))
    work, scratch = local_stage._space(n, width)
    node = NodeBudget(4, 2 << 30, resident_bytes=0)
    ready = [Event(), Event()]
    proceed = Event()

    def fit(data, index):
        ready[index].set()
        assert proceed.wait(3)
        return index

    with (_workload(node, 4, node.capacity, 5) as team, _workload(node, 4, node.capacity, 5) as owner,
          ThreadPoolExecutor(2) as main, ThreadPoolExecutor(2) as worker):
        team.rows = 32
        team.guard = Lock()
        team.slots, team.progress, team.helpers, team.widths = [0, 1], [0, 0], [0, 0], [0, 0]
        assert team.reserve_pool(2, local_stage._INTERPRETER, 2*work)
        with owner.setup(workspace=work):
            assert owner.take(work)
            base = node.snapshot().reserved_bytes
            replies = []
            try:
                for i in range(2):
                    replies.append(main.submit(local_stage._submit, worker, team, fit, block, i, block=True))
                    assert ready[i].wait(3)
                assert team.helpers == [1, 1]
                assert node.snapshot().reserved_bytes == base + 2*scratch
            finally:
                proceed.set()
            assert [reply.result(timeout=3) for reply in replies] == [0, 1]
            assert node.snapshot().reserved_bytes == base
            owner.release(work)
        team.retired(2*local_stage._INTERPRETER)
    assert not node.snapshot().reserved_bytes


def test_pair_loan_ends_before_the_next_sample_sweep(monkeypatch):
    # A completed phase wave has no reason to retain a larger grant.
    helpers = [3]
    monkeypatch.setattr(local_stage, "_guard", Lock(), raising=False)
    demand = [0]
    monkeypatch.setattr(local_stage, "_helpers", helpers, raising=False)
    monkeypatch.setattr(local_stage, "_progress", [0], raising=False)
    monkeypatch.setattr(local_stage, "_demand", demand, raising=False)
    visits = []
    with ThreadPoolExecutor(3) as pool:
        local_stage._samples(None, pool, 0, visits.append, range(12), slot=0, batches=2)
    assert sorted(visits) == list(range(12))
    assert demand == [1] and helpers == [0]


@pytest.mark.parametrize("give", [False, True])
def test_returned_helpers_survive_a_late_loan_reply(monkeypatch, give):
    """Finish the worker's last wave while the parent is pricing a larger loan."""
    from haploom.local import LocalBlock

    n, sites = local_stage._BATCH, 16
    data = np.zeros((n, sites, 3))
    block = LocalBlock(data, data, np.ones((n, sites), bool), np.zeros(sites-1))
    node = NodeBudget(4, 2 << 30, resident_bytes=0)
    ready, proceed, done, finish = [Event() for _ in range(4)]

    def fit(view):
        def visit(i):
            if i == 0:
                ready.set()
                assert proceed.wait(3)
        view.map_work(visit, range(7))
        done.set()
        assert finish.wait(3)

    with (_workload(node, 4, node.capacity, 5.) as team,
          _workload(node, 4, node.capacity, 5.) as owner,
          owner.setup(), ThreadPoolExecutor(1) as worker):
        team.rows = 32
        team.slots, team.helpers, team.widths, team.progress = [0], [0], [0], [0]
        team.guard = Lock()
        for name, target in (("_helpers", team.helpers), ("_demand", team.widths),
                             ("_progress", team.progress), ("_guard", team.guard)):
            monkeypatch.setattr(local_stage, name, target, raising=False)
        assert team.reserve_pool(1, local_stage._INTERPRETER, 0)
        base = node.snapshot().reserved_bytes
        acquire = team.borrow_idle
        calls = 0

        def borrow(amount, count):
            nonlocal calls
            if not count:
                return 0
            calls += 1
            acquired = acquire(amount, 1) if calls == 1 or give else 0
            if calls == 2:
                proceed.set()
                assert done.wait(3)
            return acquired

        def observe(future, *, progress):
            try:
                assert ready.wait(3)
                progress()
                assert team.helpers[0] == 1
                progress()
                assert calls == 2 and team.widths[0] == 0
                progress()
                # The block's owner is still live, doing serial work.
                # Its returned helpers must already be free for a peer.
                assert team.helpers[0] == 0
                assert node.snapshot().cpus == 1
                assert node.snapshot().reserved_bytes == base
            finally:
                proceed.set()
                finish.set()
            return future.result(timeout=3)

        monkeypatch.setattr(team, "result", observe)
        monkeypatch.setattr(team, "borrow_idle", borrow)
        local_stage._submit(worker, team, fit, block, block=True)
        team.retire_pool(local_stage._INTERPRETER)
    assert node.snapshot().cpus == node.snapshot().reserved_bytes == 0


def test_remote_helpers_return_only_after_the_current_batch(monkeypatch):
    """Four real workers. The other caller needs a slot mid-fit."""
    from threading import Barrier
    from haploom.local import LocalBlock

    n, sites = 4 * local_stage._BATCH, 50
    data = np.zeros((n, sites, 3))
    b = LocalBlock(data, data, np.ones((n, sites), bool), np.zeros(sites-1))
    work, scratch = local_stage._space(n, sites)
    node = NodeBudget(4, 2 << 30, resident_bytes=0)
    occupied, end, acquired = Event(), Event(), Event()
    all_busy = Barrier(4, action=occupied.set)

    def tiny(_):
        pass

    def hold(_):
        all_busy.wait(timeout=2.)
        assert end.wait(2.)

    def fit(block):
        until = monotonic() + 4.
        while team.helpers[0] < 3 and monotonic() < until:
            block.map_work(tiny, range(4))
            end.wait(.002)
        assert team.helpers[0] == 3
        block.map_work(hold, range(4))
        while not acquired.wait(.002) and monotonic() < until:
            block.map_work(tiny, range(4))
        assert acquired.is_set()

    with (_workload(node, 4, node.capacity, 5) as team, _workload(node, 4, node.capacity, 5) as owner,
          _workload(node, 1, node.capacity, 5) as peer, ThreadPoolExecutor(1) as main,
          ThreadPoolExecutor(1) as worker):
        team.rows = 32
        team.slots, team.progress, team.helpers = [0], [0], [0]
        team.guard = Lock()
        monkeypatch.setattr(local_stage, "_guard", team.guard, raising=False)
        monkeypatch.setattr(local_stage, "_progress", team.progress, raising=False)
        monkeypatch.setattr(local_stage, "_helpers", team.helpers, raising=False)
        team.widths = [0]
        monkeypatch.setattr(local_stage, "_demand", team.widths, raising=False)
        assert team.reserve_pool(1, local_stage._INTERPRETER, work)
        with owner.setup(workspace=work):
            base = node.snapshot().reserved_bytes
            future = main.submit(local_stage._submit, worker, team, fit, b, block=True)
            try:
                assert occupied.wait(3.)
                assert not peer.take()
                limit = monotonic() + 1.
                while team.helpers[0] > 0 and monotonic() < limit:
                    end.wait(.002)
                assert team.helpers[0] < 0
                assert not peer.take()
                assert node.snapshot().reserved_bytes == base + 3*scratch
            finally:
                end.set()
            with peer.setup():
                assert not future.done()
                acquired.set()
                future.result(timeout=3.)
                assert node.snapshot().reserved_bytes == base
                assert node.snapshot().cpus == 2
        team.retired(local_stage._INTERPRETER)
    assert node.snapshot().cpus == node.snapshot().reserved_bytes == 0


def test_sample_help_never_queues_behind_an_existing_memory_limit():
    node = NodeBudget(2, 8 << 20, resident_bytes=0)
    with _workload(node, 2, node.capacity, 1) as owner, owner.setup(workspace=6 << 20):
        assert not owner.borrow_idle(3 << 20)
        assert not owner.waiting and node.snapshot().cpus == 1
        assert owner.borrow_idle(2 << 20)
        assert node.snapshot().reserved_bytes == node.capacity
        owner.release(2 << 20)
    assert node.snapshot().cpus == node.snapshot().reserved_bytes == 0


def test_growth_reply_releases_the_startup_charge():

    node = NodeBudget(2, 1 << 30, resident_bytes=0)
    def fit(count):
        if count > 32:
            raise local_stage.local.LargerPanel(count)
        return count

    # Isolate the receipt and the budget in one interpreter. The process
    # replay also checks a 33-row fit and the competing chromosome.
    with _workload(node, 2, node.capacity, 2) as team, ThreadPoolExecutor(1) as worker:
        assert team.reserve_pool(1, local_stage._INTERPRETER, 0)
        team.slots = [0]
        with pytest.raises(local_stage.local.LargerPanel, match="33"):
            local_stage._submit(worker, team, fit, 33)
        assert team.starting == 0
        assert local_stage._submit(worker, team, fit, 32) == 32
        assert team.starting == 0
        team.retired(local_stage._INTERPRETER)


@pytest.mark.parametrize("slots", [1, 2])
def test_widest_pending_block_can_start_early_without_reordering_the_prefix(slots):
    node = NodeBudget(slots, 1 << 30, resident_bytes=0)
    active = Event()
    order = []
    def fit(i):
        if i == 6:
            active.set()
        if slots == 2:
            assert active.wait(2)
        order.append(i)
        return i

    # Resume at position three, with a wider completed block present.
    widths = (224, 48, 42, 40, 63, 60, 111, 36)
    with _workload(node, slots, node.capacity, 4) as client:
        with local_stage._jobs(client, 0, 24, 111) as (blocks, _):
            output = list(blocks(fit, range(3, 8), width=widths.__getitem__))
    assert output == list(range(3, 8))
    if slots == 1:
        assert order == output
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


@pytest.mark.parametrize("rows", [32, 48])
def test_uneven_blocks_borrow_exact_width_and_return_each_grant(rows):
    # A long owner and two real N320 widths fit two slots only if the
    # scheduler charges the waiting block's width at the current row room.
    widths = (800, 243, 493)
    sizes = [local_stage._space(320, width, rows)[0] for width in widths]
    base = sizes[0] + (4 << 20)
    node = NodeBudget(2, base + sizes[2], resident_bytes=0)
    finished = Event()
    borrowed = []

    def fit(i):
        if i == 0:
            assert finished.wait(3)
        else:
            usage = node.snapshot()
            borrowed.append((i, usage.cpus, usage.active_bytes, usage.reserved_bytes))
            if i == 1:
                finished.set()
        return i

    with _workload(node, 2, node.capacity, 5) as client:
        with local_stage._jobs(client, 4 << 20, 320, widths[0], rows) as (blocks, _):
            assert list(blocks(fit, range(3), width=widths.__getitem__)) == [0, 1, 2]
            assert borrowed == [(i, 2, base + sizes[i], base + sizes[i]) for i in (2, 1)]
            assert node.snapshot().cpus == 1 and node.snapshot().reserved_bytes == base
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


def test_extra_blocks_share_interpreters_and_leave_slots_for_sample_work():
    # 44 four-site fits with three sample vectors buy two interpreters.
    # One chromosome owner and these two additional fits should leave
    # one of the four CPUs available for the ongoing sample calculation.
    node = NodeBudget(4, 2 << 30, resident_bytes=0)
    room = local_stage._space(96, 4, 16)[0]
    lock = Lock()
    ready, resume = Event(), Event()
    entered = []

    with (_workload(node, 4, node.capacity, 5) as client,
          local_stage._operators(node, 5, None, 96, [4]*44, room, rows=16, owner=client) as execute,
          local_stage._jobs(client, 0, 96, 4, 16) as (blocks, _)):
        team = execute.args[1]
        assert len(team.slots) == 2

        def run(i):
            if i:
                with lock:
                    entered.append(i)
                    if len(entered) == 2:
                        ready.set()
                assert resume.wait(3)
            else:
                try:
                    assert ready.wait(3)
                    assert node.snapshot().cpus == 3
                    with client.expand(4, 1024) as lanes:
                        assert lanes == 2
                finally:
                    resume.set()
            return i

        assert list(blocks(run, range(44), execute=execute)) == list(range(44))
        # Another chromosome can hold every extra slot. Progress never
        # depends on a worker whose grant belongs to the other owner.
        with team.extra_blocks, team.extra_blocks:
            assert list(blocks(lambda _: node.snapshot().cpus, range(4), execute=execute)) == [1]*4
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


@pytest.mark.parametrize("stop", ["error", "close", "room"])
def test_extra_block_capacity_returns_after_partial_work(stop):
    node = NodeBudget(4, 2 << 30, resident_bytes=0)
    room = local_stage._space(96, 4, 16)[0]
    with (_workload(node, 4, node.capacity, 5) as client,
          local_stage._operators(node, 5, None, 96, [4]*44, room, rows=16, owner=client) as execute,
          local_stage._jobs(client, 0, 96, 4, 16) as (blocks, _)):
        capacity = execute.args[1].extra_blocks

        def run(i):
            if i == 1 and stop == "error":
                raise ValueError("failed block")
            return i

        def work():
            return blocks(run, range(8), execute=execute)

        if stop == "error":
            with pytest.raises(ValueError, match="failed block"):
                list(work())
        elif stop == "close":
            steps = work()
            assert next(steps) == 0
            steps.close()
        else:
            # An actual RAM refusal after the attempt to borrow.
            with _workload(node, 4, room, 5) as other, local_stage._jobs(other, 0, 96, 4, 16) as (limited, _):
                assert list(limited(run, range(4), execute=execute)) == list(range(4))
        assert capacity.acquire(False) and capacity.acquire(False)
        assert not capacity.acquire(False)
        capacity.release()
        capacity.release()
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


def test_single_slot_pilot_reports_progress_on_owner_waves_and_each_commit():
    node = NodeBudget(1, 1 << 30, resident_bytes=0)
    with _workload(node, 1, node.capacity, 10) as client:
        done, signals = [], []
        with local_stage._jobs(client, 0, 8, 10) as (blocks, _):
            client.pulse = lambda: signals.append(len(done))
            def fit(i):
                local_stage._advance()
                return 2*i
            list(blocks(fit, range(3), commit=done.append))
            client.pulse = None
        assert done == [(0, 0), (1, 2), (2, 4)]
        assert signals == [0, 1, 1, 2, 2, 3]


def test_panel_growth_keeps_the_deadline_of_a_progressing_sibling():
    from haploom.local import LargerPanel

    node = NodeBudget(2, 1 << 30, resident_bytes=0)
    started = Event()
    finished = []
    with _workload(node, 2, node.capacity, .4, cancelled=Future()) as client:
        def compute(index):
            if index == 0:
                assert started.wait(2)
                raise LargerPanel(37)
            started.set()
            # Longer than one timeout, but each wave renews this block.
            for step in range(6):
                Event().wait(.1)
                local_stage._advance()
            return index

        with pytest.raises(LargerPanel, match="37"):
            with local_stage._jobs(client, 0, 8, 10) as (blocks, _):
                list(blocks(compute, range(2), commit=finished.append))
        assert finished == [(1, 1)]
        client.check()
    assert not node.snapshot().reserved_bytes


def test_sibling_reports_the_original_failure_during_checkpoint_drain():
    node = NodeBudget(3, 1 << 30, resident_bytes=0)
    error = Future()
    busy, stopped = Event(), Event()

    def write_failure(_):
        assert busy.wait(3)
        raise OSError("simulated quota error in first chromosome")

    def fit(i):
        if i:
            busy.set()
            assert stopped.wait(4)
        return i

    def first():
        with _workload(node, 2, node.capacity, 6., cancelled=error) as client:
            with local_stage._jobs(client, 0, 8, 10) as (blocks, _):
                list(blocks(fit, range(2), commit=write_failure))

    with _workload(node, 1, node.capacity, 6., cancelled=error) as peer, ThreadPoolExecutor(1) as team:
        owner = team.submit(first)
        try:
            assert isinstance(error.exception(timeout=4), OSError)
            assert not owner.done()
            with pytest.raises(OSError, match="simulated quota error"):
                peer.check()
        finally:
            stopped.set()
        with pytest.raises(OSError, match="simulated quota error"):
            owner.result(timeout=4)
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


def test_failed_late_block_stops_refill_while_first_block_is_busy():
    node = NodeBudget(2, 1 << 30, resident_bytes=0)
    failed, extra = Event(), Event()
    started = []

    def fit(i):
        started.append(i)
        if i == 3:
            failed.set()
            raise OSError("late read")
        if i == 0:
            assert failed.wait(2)
            extra.wait(.15)
        else:
            extra.set()

    with _workload(node, 2, node.capacity, 4) as client:
        with local_stage._jobs(client, 0, 32, 32) as (blocks, _):
            with pytest.raises(OSError, match="late read"):
                list(blocks(fit, range(4), width=lambda i: 10+i))
    assert sorted(started) == [0, 3]
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


@pytest.mark.parametrize("failure", ["block", "sample", "growth"])
def test_interrupted_work_keeps_the_grant_until_siblings_finish(failure):
    node = NodeBudget(2, 1 << 30, resident_bytes=0)
    active, done, returned = Event(), Event(), Event()
    growth = failure == "growth"

    def work(i):
        if i == 0:
            assert active.wait(2)
            if growth:
                raise local_stage.local.LargerPanel(33)
            raise InterruptedError("stop local fit")
        # Hold a real borrowed slot over the interruption, with a
        # bounded overlap even if the owner waits correctly.
        active.set()
        returned.wait(.1)
        done.set()
        if growth:
            raise local_stage.local.LargerPanel(48)

    with _workload(node, 2, node.capacity, 4) as client:
        with local_stage._jobs(client, 0, 32, 20) as (blocks, samples):
            error = local_stage.local.LargerPanel if growth else InterruptedError
            with pytest.raises(error, match="48" if growth else "stop local fit"):
                if failure == "sample":
                    samples(work, range(2))
                else:
                    list(blocks(work, range(2), width=lambda i: 10+i))
            finished = done.is_set()
            returned.set()
            assert finished and node.snapshot().cpus == 1
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


def _stamps(folder):
    # Replacement and original can share an mtime on the same filesystem.
    return {p.relative_to(folder): runs._stamp(p) for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("phase", ["initial", "selected"])
@pytest.mark.parametrize("growth", [False, True])
def test_resume_keeps_a_later_finished_block_across_replanning_or_interruption(tmp_path, phase, growth):
    from functools import partial
    from haploom import local

    path, key = tmp_path/"chromosome", ("same observations", "same map")
    spans = ((0, 4), (4, 8), (8, 14))
    widths = [end-start for start, end in spans]

    def load(i):
        at = np.arange(*spans[i])
        dose = (np.arange(8)[:, None] + at) % 3
        gl = np.log(np.where(dose[..., None] == np.arange(3), 1., .02))
        q = np.broadcast_to([.25, .5, .25], gl.shape)
        block = local.LocalBlock(gl, q, np.ones_like(dose, bool), np.zeros(len(at)-1))
        return at, local._projected(block, dose+3, 10*at, None, None)

    expected = local._contig(spans, load, .01, None, map)
    later, saved = Event(), Event()
    attempts = []
    interrupt = local.LargerPanel if growth else InterruptedError

    def run(cpus, first):
        node = NodeBudget(cpus, 1 << 30, resident_bytes=0)
        with (_workload(node, cpus, node.capacity, 10, cancelled=Future()) as client,
              local_stage._jobs(client, 2 << 20, 8, 6) as (blocks, _),
              local_store.panel_progress(path, key, spans) as stream):
            target = getattr(stream, phase)
            if first:
                store = getattr(stream, "append_"+phase)

                def commit(entry):
                    store(entry)
                    if entry[0] == 2:
                        saved.set()

                setattr(stream, "append_"+phase, commit)
            else:
                assert 2 in target and 0 not in target

            def fetch(i):
                stage = "initial" if len(stream.initial) < len(spans) else "selected"
                if stage == phase:
                    attempts.append((first, i))
                    if first and i == 0:
                        # During growth force a sibling to be in flight.
                        # During interruption require its durable commit.
                        assert (later if growth else saved).wait(6)
                        raise interrupt(33)
                    if i == 2:
                        later.set()
                return load(i)

            jobs = partial(blocks, width=widths.__getitem__)
            result = local._contig(spans, fetch, .01, None, jobs, stream)
            stream.finish(result)
        assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0

    with pytest.raises(interrupt):
        run(2, True)
    run(1, False)
    assert (False, 0) in attempts and (False, 2) not in attempts
    actual = local_store.read_panels(path, key)
    for a, b in zip(actual.blocks, expected.blocks, strict=True):
        np.testing.assert_array_equal(a.indices, b.indices)
        for left, right in ((a.initial, b.initial), (a.selected, b.selected)):
            np.testing.assert_array_equal(left.calls, right.calls)
            # Smaller than meaningful prediction changes after fitting.
            np.testing.assert_allclose(left.marginal_alt(), right.marginal_alt(), rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("target, count", [(None, 4), (.1, 10), (.25, 4)])
def test_frozen_block_target_reaches_pilot_panels_and_chromosome(tmp_path, target, count):
    from haploom.observations import read_inference, write_observations
    from haploom.simulation import Observations

    names = tuple(f"s{i}" for i in range(12))
    bp = np.arange(1, 1001)*200
    ad = np.zeros((len(names), len(bp), 2), np.int32)
    ad[:6, :, 0] = 12
    ad[6:, :, 1] = 12
    write_observations(tmp_path/"study.bcf", names, {"a": 200000}, [Observations("a", names, bp, ad)])
    cfg = tmp_path/"study.toml"
    text = ('[input]\nkind="vcf"\nvcf="study.bcf"\n[quality]\n'
            'site_filter="off"\nsample_filter="off"\nread_calibration=false\n'
            '[genetic_map]\nrate_cm_per_mb=5.0\nrate_estimate="ignore"\n')
    cfg.write_text(text + ("" if target is None else f"[discovery]\ntarget_cm={target}\n"))
    root = tmp_path/"run"
    node = NodeBudget.application(2, "3GiB")
    first = runs.run(cfg, output=root, stop_after="discovery", budget=node)
    frozen = read_inference(runs._location(root)/"input")["discovery"]["target_cm"]
    assert frozen == first["discovery"]["a"]["target_cm"] == (target or .25)  # stored setting
    with family_stage.families(root, budget=node) as family:
        assert len(family.pilot["blocks"]["a"]) == count
    assert first["discovery"]["a"]["blocks"] == count
    again = runs.run(root, stop_after="discovery", budget=node)["discovery"]["a"]
    assert again["reused"]
    for row in (first["discovery"]["a"], again):
        # A uniform 200 bp grid at 5 cM/Mb has 0.001 cM per gap.
        # The reported length excludes both exterior half-gaps.
        np.testing.assert_allclose([row["mean_span_cm"], row["max_span_cm"]],
                                   (1000/count-1)*.001, rtol=1e-8, atol=1e-10)
    cfg.write_text(text + f"[discovery]\ntarget_cm={.25 if target == .1 else .1}\n")
    with pytest.raises(ValueError, match="discovery.target_cm changed"):
        runs.run(cfg, output=root, stop_after="discovery", budget=node)

    runs.assembly(root, feedback_rounds=1, budget=node)
    with api.open_results(root, budget=node).assembly("a") as result:
        # Each transfer bin carries its source block ID. A wider block
        # can span several bins without becoming several L1 children.
        assigned = np.full(len(bp), -1)
        for part in result.components:
            widths = np.diff(np.r_[part.starts, len(part.indices)])
            assigned[part.indices] = np.repeat(part.blocks, widths)
        np.testing.assert_array_equal(assigned, np.repeat(np.arange(count), len(bp)//count))


def test_one_included_pilot_all_configured_family_and_explicit_discovery(tmp_path):
    root = tmp_path / "run"
    node = NodeBudget.application(4, "2GiB")
    first = runs.run(SOURCE, output=root, stop_after="discovery", exclude=["chr1"], budget=node)
    assert first["stage"] == "discovery" and first["state"] == "complete"
    assert list(first["discovery"]) == ["chr2"]
    assert first["relatedness"]["pilot_source"] == "discovery"
    pilot = first["relatedness"]
    assert pilot["pilot_estimated"] == (pilot["pilot_informative"] > 0)
    with family_stage.families(root, budget=node) as family:
        assert family.contigs == ("chr2", "chr1")
        assert list(family.pilot["blocks"]) == ["chr2"]
        assert family.pilot["rate"] == first["relatedness"]["pilot_outlier"]  # saved scalar
    with local_stage.panels(root, "chr2", budget=node) as local:
        assert len(local.blocks) == 1
        assert local.blocks[0].stop == first["quality"]["chr2"]["kept"]
    before = runs.status(root)
    assert before["discovery"]["chr2"]["tables_current"]
    status = subprocess.run([BIN, "status", root], capture_output=True, text=True, check=True, timeout=60)
    assert status.stdout.splitlines()[0] == f"Run {before['state']} (stage discovery)"
    assert before["discovery"]["chr1"]["state"] == "missing"
    view = api.open_results(root, budget=node)
    assert view.product_identity("discovery", "chr1") is None
    assert view.product_identity("discovery", "chr2") == before["discovery"]["chr2"]["key"]
    prior_ties = _stamps(root / "ties")
    call = subprocess.run([BIN, "discovery", root, "--contigs", "chr1", "--cores", "1",
                           "--memory-limit", "2GiB"], check=True, capture_output=True, timeout=60)
    assert list(json.loads(call.stdout)) == ["chr1"]
    assert runs.status(root)["included"] == ["chr2"]
    assert _stamps(root / "ties") == prior_ties
    for stage in ("evidence", "quality", "discovery"):
        keys = [view.product_identity(stage, c) for c in ("chr1", "chr2")]
        assert all(keys) and keys[0] != keys[1]
    with pytest.raises(ValueError, match="pilot"):
        runs.run(root, exclude=[], budget=node, stop_after="discovery")
    assert runs.status(root)["included"] == ["chr2"]
    assert node.snapshot().cpus == 0


def test_tie_views_share_one_budgeted_snapshot_and_follow_selection(tmp_path, monkeypatch):
    root, target = tmp_path / "run", tmp_path / "reports"
    node = NodeBudget.application(2, "2GiB")
    collect = runs._tie_rows
    snapshots = []

    def checked(*args):
        usage = node.snapshot()
        assert usage.cpus == 1 and usage.active_bytes > 0
        snapshots.append(usage)
        return collect(*args)

    monkeypatch.setattr(runs, "_tie_rows", checked)
    full = runs.run(SOURCE, output=root, stop_after="discovery", budget=node)
    assert len(snapshots) == 1
    direct = root / "ties"
    selected = Path(full["output"]) / "ties"
    assert (direct / "summary.json").read_bytes() == (selected / "summary.json").read_bytes()
    stamps = _stamps(direct)
    runs.run(root, stop_after="quality", budget=node)
    assert _stamps(direct) == stamps

    # A damaged published input must not silently reduce the denominator.
    table = Path(full["discovery"]["chr2"]["output"]) / "blocks.tsv"
    with table.open("a") as f:
        f.write("truncated row\n")
    with pytest.raises(ValueError, match="stale discovery tables"):
        runs.run(root, stop_after="quality", budget=node)
    assert _stamps(direct) == stamps
    runs.run(root, stop_after="discovery", budget=node)

    report = runs.report(root, target, budget=node)
    stages = json.loads((target / "ties/summary.json").read_text())["stages"]
    for fit, stage in (("initial", "discovery"), ("selected", "selection")):
        # These aggregates use the same stored block values in the same order.
        assert stages[stage] == report["discovery_ambiguity"][fit]
    omitted = Path(report["discovery"]["chr2"]["output"])
    (omitted / "notes.txt").write_text("keep this annotation")
    prior = _stamps(omitted)
    narrowed = runs.report(root, target, budget=node, stage="discovery", contigs=["chr1"])
    active = json.loads((target / "output_selection.json").read_text())
    assert list(active["discovery"]) == ["chr1"] and list(active["quality"]) == ["chr2", "chr1"]
    assert _stamps(omitted) == prior
    stages = json.loads((target / "ties/summary.json").read_text())["stages"]
    assert stages["selection"] == narrowed["discovery_ambiguity"]["selected"]
    assert stages["quality"] == json.loads((direct / "summary.json").read_text())["stages"]["quality"]
    with (target / "ties/decisions.tsv").open() as stream:
        rows = list(csv.DictReader(stream, dialect="excel-tab"))
    assert [r["contig"] for r in rows if r["scope"] == "contig" and r["stage"] == "discovery"] == ["chr1"]
    runs.report(root, target, budget=node, stage="discovery")
    assert _stamps(omitted) == prior
    assert node.snapshot().cpus == 0


def test_selective_copy_repair_and_resume_on_one_slot(tmp_path):
    root = tmp_path / "joint"
    node = NodeBudget.application(3, "2GiB")
    first = api.run(SOURCE, output=root, stop_after="discovery", cores=3, memory_limit="2GiB")
    assert list(first["discovery"]) == ["chr2", "chr1"]
    snap = _stamps(root)
    copy = tmp_path / "copy"
    receipt = runs.copy_run(root, copy, contigs=["chr1"], budget=node)
    assert receipt["through"] == "discovery" and receipt["discovery"] == ["chr1"]
    assert receipt["assessed"] == ["chr2", "chr1"] and receipt["relatedness"]
    assert snap == _stamps(root)
    root.rename(tmp_path/"offline")
    before = _stamps(copy / "checkpoints")
    out = tmp_path / "report"
    report = runs.report(copy, out, budget=node)
    assert list(report["discovery"]) == ["chr1"]
    summary = json.loads((Path(report["discovery"]["chr1"]["output"])/"summary.json").read_text())
    # One selected chromosome. The aggregate reads those same saved scores.
    assert report["discovery_ambiguity"] == summary["ambiguity"]
    folder = Path(report["discovery"]["chr1"]["output"])
    expect = (folder/"alleles.tsv").read_bytes()
    (folder/"alleles.tsv").write_text("incomplete")
    intact = _stamps(folder)
    runs.report(copy, out, stage="discovery", contigs=["chr1"], budget=node)
    # Both renders use unchanged stored arrays.
    assert (folder/"alleles.tsv").read_bytes() == expect
    # The writer pulses its own lock during a long render. Compare
    # every product and check the lock inode separately from its mtime.
    lock = folder / runs._LOCK
    assert runs._stamp(lock)[:3] == intact[Path(runs._LOCK)][:3]
    assert {p.name for p, t in _stamps(folder).items()
            if p.name != runs._LOCK and t != intact[p]} == {"alleles.tsv", "tables.json"}
    assert before == _stamps(copy/"checkpoints")
    restored = runs.run(copy, stop_after="discovery", cores=1, memory_limit="2GiB")
    assert restored["relatedness"]["reused"]
    assert restored["discovery"]["chr1"]["reused"] and not restored["discovery"]["chr2"]["reused"]
    for name in restored["discovery"]:
        assert runs.status(copy)["discovery"][name]["tables_current"]
        same = Path(restored["discovery"][name]["output"])/"alleles.tsv"
        old = tmp_path/"offline"/"discovery"/Path(first["discovery"][name]["output"]).name/"alleles.tsv"
        with same.open() as current, old.open() as original:
            for now, prior in zip(csv.DictReader(current, dialect="excel-tab"),
                                  csv.DictReader(original, dialect="excel-tab"), strict=True):
                # Allow reduction drift far below the scale of a scientific change.
                for field in ("conditional_alt", "calibrated_conditional_alt", "marginal_alt",
                              "calibrated_marginal_alt", "carrier_mass", "orientation_probability"):
                    assert float(now.pop(field)) == pytest.approx(float(prior.pop(field)), rel=1.e-8, abs=1.e-9)
                assert now == prior


@pytest.mark.parametrize("cut", ["append_initial", "append_selected", "finish"])
def test_interrupted_chromosome_and_active_prefix_resume(tmp_path, monkeypatch, cut):
    root = tmp_path / "interrupted"
    mirror = tmp_path / "mirror"
    node = NodeBudget.application(3, "2GiB")
    prior = {"append_initial": (0, 0), "append_selected": (1, 0), "finish": (1, 1)}[cut]

    def interrupt(progress, item):
        # Real file in progress under the writer claim. A second reader
        # must see exactly the prefix preceding this unpublished unit.
        status = runs.status(root)["discovery"]["chr2"]
        assert status["state"] == "partial"
        assert api.open_results(root).product_identity("discovery", "chr2") is None
        assert (status["initial"], status["selected"]) == prior
        runs.copy_run(root, mirror, contigs=["chr2"], budget=node)
        raise InterruptedError("before commit")

    with monkeypatch.context() as patch:
        patch.setattr(local_store._Progress, cut, interrupt)
        with pytest.raises(InterruptedError, match="before commit"):
            runs.run(SOURCE, output=root, stop_after="discovery", budget=node, contigs=["chr2"])
    assert node.snapshot().cpus == 0
    assert runs.status(root)["family_checkpoint"]
    sizes = []
    for folder, slots in ((root, 2), (mirror, 1)):
        status = runs.status(folder)["discovery"]["chr2"]
        sizes.append(status["bytes"])
        assert status["state"] == "partial"
        resumed = runs.run(folder, stop_after="discovery", contigs=["chr2"],
                           cores=slots, memory_limit="2GiB")
        assert resumed["relatedness"]["reused"]
        result = resumed["discovery"]["chr2"]
        assert not result["reused"]
        assert (result["initial_reused"], result["selected_reused"]) == prior
        assert runs.status(folder)["discovery"]["chr2"]["state"] == "complete"
    assert sizes[0] == sizes[1]
    with local_stage.panels(root, "chr2", budget=node) as first:
        with local_stage.panels(mirror, "chr2", budget=node) as second:
            for a, b in zip(first.blocks, second.blocks, strict=True):
                np.testing.assert_array_equal(a.indices, b.indices)
                if a.selected is None:
                    assert b.selected is None
                else:
                    np.testing.assert_array_equal(a.selected.calls, b.selected.calls)
                    # Allow rounding by the blocked likelihood reductions.
                    np.testing.assert_allclose(a.selected.calibrated_alt_probability,
                                               b.selected.calibrated_alt_probability,
                                               rtol=1.e-8, atol=1.e-9)


def test_pilot_interruption_reuses_committed_units_without_changing_axes(tmp_path, monkeypatch):
    root, target = tmp_path/"run", tmp_path/"prefix"
    node = NodeBudget.application(4, "2GiB")
    commit = local_store._Pilot.append
    evaluated = []

    def interrupt(writer, part):
        if writer.scores:
            status = runs.status(root)
            assert not status["family_checkpoint"]
            assert status["relatedness"]["pilot"]["completed"] == 1
            receipt = runs.copy_run(root, target, through="relatedness", contigs=["chr1"], budget=node)
            assert receipt["pilot_blocks"] == 1 and receipt["assessed"] == ["chr2", "chr1"]
            raise InterruptedError("before second pilot block")
        commit(writer, part)

    with monkeypatch.context() as patch:
        patch.setattr(local_store._Pilot, "append", interrupt)
        with pytest.raises(InterruptedError, match="before second pilot"):
            runs.run(SOURCE, output=root, stop_after="relatedness", budget=node)
    assert node.snapshot().cpus == 0
    with pytest.raises(ValueError, match="pilot"):
        runs.run(root, stop_after="relatedness", exclude=["chr1"], budget=node)
    with pytest.raises(ValueError, match="pilot"):
        runs.run(root, stop_after="relatedness", outlier_rate=.02, budget=node)

    def observe(writer, part):
        evaluated.append(len(writer.scores))
        commit(writer, part)

    with monkeypatch.context() as patch:
        patch.setattr(local_store._Pilot, "append", observe)
        second = runs.run(target, stop_after="relatedness", cores=1, memory_limit="2GiB")
    assert evaluated == [1]
    assert runs.status(target)["relatedness"]["pilot"]["state"] == "complete"
    direct = runs.run(SOURCE, output=tmp_path/"uninterrupted", stop_after="relatedness", budget=node)
    # Rates agree to a precision smaller than the grid interpolation error.
    assert second["relatedness"]["pilot_outlier"] == pytest.approx(
        direct["relatedness"]["pilot_outlier"], rel=1.e-8, abs=1.e-9)
    with family_stage.families(target, budget=node) as a:
        with family_stage.families(tmp_path/"uninterrupted", budget=node) as b:
            np.testing.assert_array_equal(a.family_of,b.family_of)
            np.testing.assert_array_equal(a.parents,b.parents)
            assert a.pilot["blocks"] == b.pilot["blocks"]


@pytest.mark.parametrize("contig", ["mapped", "free"])
def test_rate_change_only_reprojects_uncovered_intervals(tmp_path, monkeypatch, contig):
    from types import SimpleNamespace
    from haploom.genetic_map import load_map

    knots = tmp_path/"map.tsv"
    knots.write_text("chromosome position_bp map_cm\nmapped 1 0\nmapped 1000001 2\n")
    working = load_map(knots, fallback_cm_per_mb=3.)
    # First gap lies inside the supplied map on one contig. The second
    # always uses the fallback, which changed from one to three cM/Mb.
    bp = np.array([1, 1000001, 2000001])
    prior = load_map(knots, fallback_cm_per_mb=1.).project(contig, bp)
    for n in range(4):
        extent = max(n-1, 0)
        qc = SimpleNamespace(contig=contig, positions_bp=bp, kept=np.arange(n),
                             intervals_morgans=prior.intervals_morgans[:extent],
                             fallback_bp=prior.fallback_bp[:extent])
        monkeypatch.setattr(local_stage, "read_assessment", lambda *args: qc)
        _, gaps = local_stage._evidence((None, None, "id", tmp_path), working)
        expected = [.02 if contig == "mapped" else .03, .03][:extent]
        # Much smaller than a physical map interval, above reduction drift.
        np.testing.assert_allclose(gaps, expected, rtol=1.e-9, atol=1.e-10)


def test_mixed_map_preprices_the_unchanged_wide_pilot_only(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from haploom import local_store

    names = ("mapped", "free")
    knots = tmp_path/"map.tsv"
    knots.write_text("chromosome position_bp map_cm\nmapped 1 0\nmapped 10001 0.05\n")
    settings = {"input": {"contigs": names}, "genetic_map": {"file": str(knots), "rate_cm_per_mb": 5.}}
    original = runs._map(settings)
    state = dict(samples=range(100), bounds=dict.fromkeys(names, 10001))
    at = np.arange(6)
    bp = at*1000+1
    files, assessments = {}, {}
    path, binding = tmp_path/"pilot", ("test", None, "both")
    jobs = [(c, 0) for c in names]
    with local_store.pilot_progress(path, binding, jobs) as stream:
        for c, rows in zip(names, (20, 30), strict=True):
            axis = original.project(c, bp)
            assessments[c] = SimpleNamespace(
                kept=at, positions_bp=bp, contig=c, discovery=np.ones(len(bp), bool),
                intervals_morgans=axis.intervals_morgans, fallback_bp=axis.fallback_bp,
                information=np.ones(len(bp)))
            files[c] = tmp_path/c, c, c, tmp_path
            words = np.arange(rows, dtype=np.int8)[:, None] >> np.arange(len(bp), dtype=np.int8) & 1
            stream.append(((c, 0), (None, (c, at, axis.intervals_morgans, ((words,),)))))

    monkeypatch.setattr(local_stage, "read_assessment", lambda path, key: assessments[key])
    monkeypatch.setattr(local_stage.records, "index_plan", lambda path: (0, 100, len(bp)))

    def price(plans, previous, room):
        assert previous.required is not None and previous.required.rows == 20
        return local_stage._BLOCK_ROOM.merged(previous.required), 1

    node = NodeBudget(2, 1 << 30, resident_bytes=0)
    with _workload(node, 2, node.capacity, 10) as client, local_stage._plans(
            client, state, files, .25, price, settings=settings, rate=3.,
            pilot=(path, binding)) as (plans, working, read, room):
        assert room.rows == 20
        for c in names:
            _, gaps = local_stage._evidence(files[c], working)
            saved = read(c, at, SimpleNamespace(rows=room, gaps=gaps))
            assert (saved is not None) == (c == "mapped")
    assert node.snapshot().reserved_bytes == 0


def test_managed_fold_reuse_follows_actual_map_and_training_revision(tmp_path, monkeypatch):
    """Changing one pilot worker's reservation never restricts discovery on its peer."""
    from dataclasses import replace

    from haploom import local
    from haploom.observations import write_observations
    from haploom.simulation import Observations

    names = tuple(f"sample{j}" for j in range(20))
    counts = np.zeros((20, 32, 2), np.int32)
    counts[:10, :, 0] = np.arange(4, 14)[:, None]
    counts[10:, :, 1] = np.arange(8, 18)[:, None]
    positions = np.arange(1, 33)*1000
    rows = [Observations(c, names, positions+i, counts) for i, c in enumerate(("a", "b"))]
    write_observations(tmp_path/"source.bcf", names, {"a": 40000, "b": 40000}, rows)
    cfg = tmp_path/"source.toml"
    cfg.write_text('[input]\nkind="vcf"\nvcf="source.bcf"\n[quality]\nsite_filter="off"\n'
                   'sample_filter="off"\nread_calibration=false\n'
                   '[genetic_map]\nrate_cm_per_mb=5.0\nrate_estimate="ignore"\n')
    node = NodeBudget.application(1, "2GiB")
    root = tmp_path/"full"
    pilot_block = local_stage._pilot_block
    attempts = []

    def need_more(data):
        attempts.append((int(data.bp[0]), data.block.row_room))
        if data.bp[0] == 1000 and data.block.row_room < 64:
            raise local.LargerPanel(64)
        return pilot_block(data)

    with monkeypatch.context() as patch:
        patch.setattr(local_stage, "_pilot_block", need_more)
        baseline = runs.run(cfg, output=root, budget=node, stop_after="relatedness")
    assert (1000, 64) in attempts and (1001, 64) in attempts
    for folder, cut in (("changed", "relatedness"), ("adopted", "relatedness"), ("supplied", "quality")):
        runs.copy_run(root, tmp_path/folder, through=cut, budget=node)

    fits, requests = [], []
    train = local._Validation.nominations
    original = local._discover

    def observe(validation):
        fits.append(int(validation.data.bp[0]))
        return train(validation)

    def inspect(data, outlier, previous):
        requests.append((data.block.row_room, previous is not None))
        return original(data, outlier, previous)

    monkeypatch.setattr(local._Validation, "nominations", observe)
    monkeypatch.setattr(local, "_discover", inspect)
    runs.run(root, budget=node, stop_after="discovery")
    assert not fits and requests == [(32, True), (32, True)]
    outlier = baseline["relatedness"]["pilot_outlier"]
    supplied = tmp_path/"supplied"
    runs.run(supplied, budget=node, stop_after="discovery", outlier_rate=outlier)
    assert sorted(fits) == [1000, 1001]
    for c in ("a", "b"):
        # The open reader owns the only CPU until its context closes.
        with local_stage.panels(root, c, budget=node, timeout_s=10) as cached:
            first, = cached.blocks
            calls, alt = first.selected.calls.copy(), first.selected.marginal_alt()
        with local_stage.panels(supplied, c, budget=node, timeout_s=10) as fresh:
            other, = fresh.blocks
            np.testing.assert_array_equal(calls, other.selected.calls)
            # Independent reductions should agree well inside scientific precision.
            np.testing.assert_allclose(alt, other.selected.marginal_alt(), rtol=1e-8, atol=1e-9)

    fits.clear()
    with monkeypatch.context() as patch:
        patch.setattr(family_stage, "_revision", lambda: "revised-training-code")
        with pytest.warns(UserWarning, match="relatedness"):
            runs.run(tmp_path/"changed", budget=node, stop_after="discovery", reuse_records=["relatedness"])
    assert sorted(fits) == [1000, 1001]

    # Change only the working rate. The boundaries stay put and both
    # discovery and assembly must see the amended projected distances.
    fits.clear()
    product = tmp_path/"adopted"
    working, evidence = local_stage._working_map, local_stage._evidence
    spans = []

    def adopt(rate, settings):
        return working(3., settings)

    def capture(row, current):
        assessment, gaps = evidence(row, current)
        spans.append((assessment.contig, gaps))
        return assessment, gaps

    monkeypatch.setattr(local_stage, "_working_map", adopt)
    monkeypatch.setattr(local_stage, "_evidence", capture)
    runs.run(product, budget=node, stop_after="discovery")
    assert sorted(fits) == [1000, 1001]
    split = len(spans)
    runs.assembly(product, feedback_rounds=0, budget=node)
    for phase in (spans[:split], spans[split:]):
        assert {c for c, _ in phase} == {"a", "b"}
        for _, gaps in phase:
            # Independent cM/Mb to Morgan conversion for these 1 kb gaps.
            np.testing.assert_allclose(gaps, np.full(31, 3e-5), rtol=1e-9, atol=1e-10)

def test_report_work_uses_the_callers_grant_when_all_interpreters_are_busy():
    # Holding a still-valid fit must not put a short formatting operation
    # behind that fit. The waiting thread already owns its own CPU slot.
    node = NodeBudget(2, 2 << 30, resident_bytes=0)
    caller = get_ident()
    parked = Event()
    with (_workload(node, 2, node.capacity, .4) as team,
          ThreadPoolExecutor(1) as worker):
        assert team.reserve_pool(1, local_stage._INTERPRETER, 0)
        team.slots = []
        waiting = worker.submit(parked.wait, 2.)
        try:
            assert local_stage._submit(worker, team, get_ident) == caller
        finally:
            parked.set()
        assert waiting.result(timeout=2)
        team.slots.append(0)
        assert local_stage._submit(worker, team, get_ident) != caller
        assert len(team.slots) == 1
        team.retired(local_stage._INTERPRETER)


def test_touched_tie_inputs_remain_valid_without_refitting(tmp_path, monkeypatch):
    root = tmp_path/"job"
    node = NodeBudget.application(2, "2GiB")
    first = runs.run(SOURCE, output=root, stop_after="discovery", budget=node)
    family, = root.glob("results/*/relatedness/summary.json")
    block = Path(first["discovery"]["chr1"]["output"])/"blocks.tsv"
    expected = (root/"ties/summary.json").read_bytes()
    for path in (family, block):
        path.touch()
        runs.run(root, stop_after="quality", budget=node)
        assert (root/"ties/summary.json").read_bytes() == expected
    # Coarse file timestamps can repeat across a same-size edit. Recreate
    # that storage behavior even on hosts with subsecond timestamps.
    raw = family.read_bytes()
    recorded = runs._read(family.parent/"tables.json")["files"][family.name]
    stamp = runs._stamp
    family.write_bytes(b"!" + raw[1:])
    with monkeypatch.context() as scope:
        scope.setattr(runs, "_stamp", lambda path: recorded if path == family else stamp(path))
        with pytest.raises(ValueError, match="stale relatedness tables"):
            runs.run(root, stop_after="quality", budget=node)
    runs.run(root, stop_after="relatedness", budget=node)
    assert family.read_bytes() == raw


def test_a_known_archive_width_supplies_the_first_admission():
    from haploom.local import PanelRoom
    first = []

    def inspect(*, rows):
        first.append(rows)
        return rows

    result = local_stage._sized(inspect, required=PanelRoom(20, 50))
    assert first == [PanelRoom(32, 50)] and result == first[0]
