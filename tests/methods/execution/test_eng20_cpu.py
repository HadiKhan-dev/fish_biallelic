"""eng-20: CPU budget tree and the fair-share rule.

Spec (docs/methods/execution.md#eng-20, engine/cpu.py, engine/threadmaps.py): allocate claimed teams
within one total core budget; open the startup gate under its declared worker/admission conditions,
split contenders fairly and distribute remainders by the prescribed rules; rebalance at task-owned
boundaries without oversubscription; preserve declared minimum claims through give-backs while capped
phases run fewer threads; allow contig leases to borrow free cores and lend while waiting; ensure
ALL_CORES reaches the full allocation and kernels release the GIL (nogil).
"""

from __future__ import annotations

import multiprocessing as mp
import pickle
import threading
from concurrent.futures import CancelledError

import pytest

from haplotype_reconstruction.engine.cpu import (
    CpuBudget,
    FixedBudget,
    LaneLease,
    LeaseState,
    PoolCounters,
    PoolSeat,
    PoolShareBudget,
    SlotBudget,
    TaskBudget,
    ThreadSlots,
    _spread,
    _water_fill,
    fair_claim,
    fair_share,
    floor_shares,
    set_pool_seat,
)
from haplotype_reconstruction.engine.graph import ALL_CORES
from tests.methods.execution._builders import fresh_python, policy_environment, result_of

pytestmark = pytest.mark.method_unit("eng-20")


@pytest.mark.parametrize("total", [1, 2, 5, 7, 16, 31])
@pytest.mark.parametrize("contenders", [1, 2, 3, 4, 8, 16])
def test_fair_share_conservation_and_remainder_rank_order(total, contenders):
    shares = [fair_share(total, contenders, rank) for rank in range(contenders)]
    assert all(s >= 1 for s in shares)
    if total >= contenders:
        assert sum(shares) == total
        # Remainders go strictly to the lowest ranks; shares are non-increasing and differ by at most 1.
        assert shares == sorted(shares, reverse=True)
        assert max(shares) - min(shares) <= 1
        rem = total % contenders
        q = total // contenders
        assert shares == [q + (1 if r < rem else 0) for r in range(contenders)]
    else:
        assert shares == [1] * contenders


def test_fair_claim_enforces_free_cap_give_back_and_child_hold():
    # Growth never exceeds free CPUs (no oversubscription).
    assert fair_claim(16, 2, 0, mine=2, free=5) == (5, 5)
    assert fair_claim(16, 2, 0, mine=2, free=10) == (8, 8)
    # give_back=False (non-owning helper thread) never shrinks current claim.
    assert fair_claim(16, 4, 3, mine=8, free=8, give_back=False) == (8, 8)
    # give_back=True shrinks to fair share when a peer contends.
    assert fair_claim(16, 4, 3, mine=8, free=8, give_back=True) == (4, 4)
    # Child hold keeps running descendants' CPUs reserved while returning smaller allowance.
    allocated, reserved = fair_claim(16, 4, 3, mine=8, free=8, give_back=True, hold=6)
    assert allocated == 4 and reserved == 6
    # Cap limits want and gives back excess on owning thread.
    assert fair_claim(16, 1, 0, mine=8, free=16, cap=3, give_back=True) == (3, 3)


def test_floor_shares_and_water_fill_conservation_and_ties():
    # Equal/zero weights reduce to fair_share.
    assert floor_shares(10, [0.0, 0.0, 0.0], 0.0) == [4, 3, 3]
    # Straggler weight exceeding equal share keeps proportional floor; peers split the rest equally.
    shares = floor_shares(16, [80.0, 10.0, 10.0], 100.0)
    # spare = 16 - 3 = 13; floor for 80/100 is 1 + int(13 * 0.8) = 11; remaining 5 split as [3, 2].
    assert shares == [11, 3, 2]
    assert sum(shares) == 16 and all(s >= 1 for s in shares)

    # _spread distributes remainders by largest fractional part, ties to lower index.
    assert _spread(5, [1.0, 1.0, 1.0]) == [2, 2, 1]
    assert _spread(5, [3.0, 1.0]) == [4, 1]

    # _water_fill caps lanes whose positive demand is below base share and redistributes to open lanes.
    assert _water_fill([6, 6, 4], [2, 0, 0]) == [2, 8, 6]
    # All demands below base share: every lane gets its demand.
    assert _water_fill([6, 6], [2, 3]) == [2, 3]


def test_fixed_budget_and_slot_budget_pickling():
    with pytest.raises(ValueError):
        FixedBudget(0)
    fixed = CpuBudget.fixed(4)
    assert fixed.threads() == 4
    assert pickle.loads(pickle.dumps(fixed)).threads() == 4

    slots = ThreadSlots(3, fixed)
    assert slots.publish() == 4
    assert slots.admit(0) is True
    assert slots.admit(1) is True
    slot_budget = SlotBudget(slots, 0)
    # Pickling a live budget captures its current value as FixedBudget.
    unpickled = pickle.loads(pickle.dumps(slot_budget))
    assert isinstance(unpickled, FixedBudget) and unpickled.threads() == 2


def test_thread_slots_admission_fair_split_hold_and_cancellation():
    slots = ThreadSlots(4, FixedBudget(7))
    assert slots.publish() == 7
    assert slots.admit(0) is True
    assert slots.admit(1) is True
    slots.start(0)
    # Two admitted slots on 7 cores: slot 0 gets 4, slot 1 gets 3.
    assert slots.allocation(0) == 4
    assert slots.claims[0] == 4
    # A waiting peer increases contender count to 3 -> slot 0 fair share drops to 3.
    slots.waiting = 1
    assert slots.allocation(0, hold=4) == 3
    # Running children's hold preserves reservation at 4 until children finish.
    assert slots.claims[0] == 4
    assert slots.allocation(0, hold=0) == 3
    assert slots.claims[0] == 3
    slots.finish(1)
    slots.waiting = 0
    assert slots.allocation(0) == 7
    slots.stopped.set()
    with pytest.raises(CancelledError):
        slots.allocation(0)


def test_pool_counters_gate_fair_share_borrowing_and_non_owning_thread():
    ctx = mp.get_context("fork")
    counters = PoolCounters(ctx, total=8, processes=2)
    counters.start_batch(tasks=2, processes=2)
    assert counters.startup_target.value == 2
    assert counters.startup_ready.value == 0

    seat_a = PoolSeat(counters)
    seat_b = PoolSeat(counters)

    # First task begins; second is still arriving -> gate stays closed, no borrowing beyond fair share.
    counters.dispatch_contender()
    seat_a.begin_task(minimum=1)
    assert counters.startup_ready.value == 0
    assert seat_a.share() == 4
    assert counters.claimed.value == 4

    # Second task begins -> startup gate opens, both hold fair share 4 (total 8, no oversubscription).
    seat_b.begin_task(minimum=1, dispatched=True)
    assert counters.startup_ready.value == 1
    assert seat_b.share() == 4
    assert counters.claimed.value == 8

    # A helper thread querying seat_a (give_back=False) cannot shrink seat_a's claim.
    helper_result = []

    def helper():
        assert not seat_a.owns_team()
        helper_result.append(seat_a.share(max_threads=2, give_back=False))

    t = threading.Thread(target=helper)
    t.start()
    t.join()
    assert helper_result == [4] and seat_a.claimed == 4

    # When seat_b finishes, seat_a rebalances at its next boundary and borrows all 8 cores.
    seat_b.end_task()
    assert seat_a.share() == 8
    assert counters.claimed.value == 8

    # set_total shrink does not revoke claim mid-kernel; applied only at next owning boundary.
    counters.set_total(5)
    assert seat_a.claimed == 8
    assert seat_a.share() == 5
    assert counters.claimed.value == 5
    seat_a.end_task()
    assert counters.claimed.value == 0


def test_lane_lease_borrow_and_return_respects_held_floor():
    ctx = mp.get_context("fork")
    state = LeaseState(ctx, workers=2, budget=12)
    lane0 = LaneLease(state, 0)
    lane1 = LaneLease(state, 1)

    # Solo lane0 borrows all 12 CPUs.
    assert lane0.grow(starting=True) == (0, 12)
    assert state.claims[0] == 12 and state.free() == 0

    # Lane1 becomes active (needs its fair share 6): lane0 returns excess down to its share 6,
    # while held=10 keeps the 4 in-flight CPUs reserved in free() until lane0's tasks drop them.
    state.lent[1] = -1  # acquiring
    assert lane0.grow(floor=10) == (12, 6)
    assert state.claims[0] == 6 and state.held[0] == 10
    assert state.free() == 2  # only 12 - max(6, 10) = 2 truly free until held falls
    # Once lane0's tasks finish down to 6, lane1 receives its full share 6.
    assert lane0.grow(floor=6) == (6, 6)
    assert lane1.grow(starting=True) == (0, 6)
    assert state.claims[0] == 6 and state.claims[1] == 6 and state.free() == 0


def test_task_budget_all_cores_and_minimum_preservation_in_capped_phase(tmp_path):
    code = """
        import json, multiprocessing as mp
        import numba
        from haplotype_reconstruction.engine.cpu import (
            FixedBudget,
            PoolCounters,
            PoolSeat,
            PoolShareBudget,
            TaskBudget,
            budget_context,
            set_pool_seat,
            thread_team,
        )
        from haplotype_reconstruction.engine.graph import ALL_CORES

        ctx = mp.get_context("fork")
        counters = PoolCounters(ctx, total=6, processes=2)
        counters.start_batch(tasks=2, processes=2)
        seat = PoolSeat(counters)
        set_pool_seat(seat)
        seat.begin_task(minimum=4)

        tb = TaskBudget(PoolShareBudget(), minimum=4, maximum=ALL_CORES)
        with budget_context(tb):
            # Initial uncapped claim gets at least minimum 4 (and up to 6 when alone after gate).
            counters.open_gate()
            wide = tb.threads()
            # Capped phase below minimum runs 2 threads but keeps minimum 4 reserved in seat.claimed.
            with thread_team(cap=2) as capped:
                claimed_during_cap = seat.claimed
                numba_during_cap = numba.get_num_threads()
            after_cap = numba.get_num_threads()
            # Uncapped boundary grows back to full budget without fixed cap.
            regrown = tb.threads()

        seat.end_task()
        set_pool_seat(None)
        print("RESULT " + json.dumps({
            "all_cores_wide": ALL_CORES >= 1024 and TaskBudget(FixedBudget(6), 1, ALL_CORES).threads() == 6,
            "wide": wide,
            "capped": capped,
            "claimed_during_cap": claimed_during_cap,
            "numba_during_cap": numba_during_cap,
            "after_cap": after_cap,
            "regrown": regrown,
        }))
    """
    env = policy_environment(tmp_path, threads=6)
    out = result_of(fresh_python(code, tmp_path, env=env, timeout=60))
    assert out["all_cores_wide"] is True
    assert out["wide"] == 6
    assert out["capped"] == 2
    assert out["numba_during_cap"] == 2
    assert out["claimed_during_cap"] == 4  # minimum reservation kept through give-back
    assert out["after_cap"] <= out["claimed_during_cap"]  # restore cannot exceed held ceiling
    assert out["regrown"] == 6


def test_thread_map_and_concurrent_preserve_order_isolation_and_error_propagation(tmp_path):
    code = """
        import json, time
        import numba
        from haplotype_reconstruction.engine.cpu import FixedBudget, idle_lane_cpus, thread_budget
        from haplotype_reconstruction.engine.runtime import start

        start(1)
        budget = FixedBudget(4)

        # thread_map: preserves input order despite reverse delays, enforces 1 thread & no idle loans per item.
        def item_fn(x):
            time.sleep(0.01 * (5 - x))
            return (x * x, numba.get_num_threads(), thread_budget().threads(), idle_lane_cpus())

        mapped = budget.thread_map(item_fn, [0, 1, 2, 3, 4, 5], label="map-test")

        # thread_map propagates exceptions cleanly.
        try:
            budget.thread_map(lambda x: 1 // x, [1, 0, 2], label="map-err")
            map_err = "none"
        except ZeroDivisionError:
            map_err = "ZeroDivisionError"

        # concurrent: executes all functions under SlotBudget and yields (index, value).
        seen = dict(budget.concurrent([lambda b, k=i: (k, b.threads()) for i in range(4)], label="conc-test"))

        print("RESULT " + json.dumps({
            "mapped": mapped,
            "map_err": map_err,
            "seen": {str(k): list(v) for k, v in seen.items()},
        }))
    """
    env = policy_environment(tmp_path, threads=4)
    out = result_of(fresh_python(code, tmp_path, env=env, timeout=60))
    assert out["mapped"] == [[i * i, 1, 1, 0] for i in range(6)]
    assert out["map_err"] == "ZeroDivisionError"
    assert sorted(int(k) for k in out["seen"]) == [0, 1, 2, 3]
    assert all(1 <= v[1] <= 4 for v in out["seen"].values())


def test_core_and_engine_kernels_declare_nogil():
    import haplotype_reconstruction.core.numerics
    import haplotype_reconstruction.core.ties
    import haplotype_reconstruction.engine.workers
    from haplotype_reconstruction.core.kernels import declarations

    checked = [
        d
        for d in declarations()
        if d.module
        in (
            "haplotype_reconstruction.core.numerics",
            "haplotype_reconstruction.core.ties",
            "haplotype_reconstruction.engine.workers",
        )
    ]
    assert len(checked) >= 5
    missing_nogil = [f"{d.module}.{d.function}" for d in checked if not d.dispatcher.targetoptions.get("nogil", False)]
    assert missing_nogil == []


def test_one_thread_map_preserves_caller_task_budget_and_numba_team(tmp_path):
    """one_thread_map with few items must not leave the calling task's Numba team throttled at 1."""
    code = """
        import json
        import numba
        from haplotype_reconstruction.engine.cpu import FixedBudget, TaskBudget, budget_context
        from haplotype_reconstruction.engine.threadmaps import one_thread_map

        tb = TaskBudget(FixedBudget(4), minimum=1, maximum=4)
        with budget_context(tb):
            tb.claim()
            before = int(numba.get_num_threads())
            out = one_thread_map(tb, lambda x: x + 1, [10, 20], "small-map")
            after = int(numba.get_num_threads())
        print("RESULT " + json.dumps({"before": before, "after": after, "out": out}))
    """
    env = policy_environment(tmp_path, threads=4)
    out = result_of(fresh_python(code, tmp_path, env=env, timeout=60))
    assert out["out"] == [11, 21]
    assert out["before"] == 4
    assert out["after"] == 4
