"""Execute nested children and ordered one-thread maps within CPU and memory claims."""

from __future__ import annotations

import logging
import threading
from collections import deque
from concurrent.futures import CancelledError, Future
from typing import Any, TypedDict

from .cpu import (
    CPU_POLL_SECONDS,
    CpuBudget,
    FixedBudget,
    SlotBudget,
    ThreadSlots,
    _no_idle_loans,
    _threading_layer_is_workqueue,
    budget_context,
    capped_threads,
    executing_task,
    task_owner,
    thread_budget,
    thread_team,
)
from .memory import adopted, depth_below, held_context, memory_governor

_LOG = logging.getLogger(__name__)


def completed_tasks(budget: CpuBudget, functions, label):
    owner = task_owner()
    governor = memory_governor()
    depth = depth_below(held_context())

    def reserve(index):
        return governor.request(label=label, depth=depth, queued=True)

    if _threading_layer_is_workqueue() or len(functions) <= 1 or (not budget.live and budget.threads() <= 1):
        for index, function in enumerate(functions):
            request = reserve(index)
            request.wait()
            governor.start(request.id)
            try:
                with adopted(request.held), budget_context(budget), thread_team(budget.threads()):
                    value = function(budget)
            finally:
                request.release()
            yield (index, value)
        return
    slots = ThreadSlots(len(functions), budget)

    def execute(index, request):
        slots.start(index)
        governor.start(request.id)
        completed = False
        try:
            own = SlotBudget(slots, index)
            with executing_task(owner), adopted(request.held), budget_context(own), thread_team(own.threads()):
                value = functions[index](own)
            completed = True
            return value
        finally:
            # On fail-fast unwind, descendants may still be in native calls.
            # Keep their CPU token until worker-process termination and reaping.
            if completed:
                slots.finish(index)
            request.release()

    queued = deque(range(len(functions)))
    running: dict[Future[Any], int] = {}
    yield from _drive_slots(slots, queued, running, reserve, execute, governor)


def _drive_slots(slots, queued, running, reserve, execute, governor):
    """Start daemon threads only for admitted slots; propagate failure before cleanup.

    Python cannot interrupt another thread's native call. On failure the worker
    sends the exception immediately and its coordinator terminates the process.
    Daemon threads avoid an executor's unconditional interpreter-exit join.
    """
    pending = None
    pending_released = 0
    if not isinstance(queued, deque):
        queued = deque(queued)
    done_queue: deque[Future[Any]] = deque()
    limit: int | None = None
    need_publish = True
    last_waiting: int | None = None

    def _on_done(fut: Future[Any]) -> None:
        done_queue.append(fut)
        slots.event.set()

    def perform(future, index, request):
        if not future.set_running_or_notify_cancel():
            slots.finish(index)
            request.release()
            return
        try:
            future.set_result(execute(index, request))
        except BaseException as error:
            future.set_exception(error)

    try:
        while queued or running:
            slots.event.clear()
            if limit is None or need_publish:
                limit = slots.publish()
                need_publish = False
            starting = []
            if last_waiting != 0:
                slots.set_waiting(0)
                last_waiting = 0
            while queued and len(running) + len(starting) < limit:
                head = queued[0]
                if not slots.admit(head):
                    break
                if pending is None:
                    pending = reserve(head)
                if not pending.poll():
                    pending_released = governor._released()
                    if running or starting:
                        slots.finish(head)
                        break
                    pending.wait()
                starting.append((queued.popleft(), pending))
                pending = None
            waiting_now = min(len(queued), max(0, limit - len(running) - len(starting))) if queued else 0
            if waiting_now != last_waiting:
                slots.set_waiting(waiting_now)
                last_waiting = waiting_now
            for index, request in starting:
                future: Future[Any] = Future()
                running[future] = index
                future.add_done_callback(_on_done)
                threading.Thread(target=perform, args=(future, index, request), daemon=True).start()
            if not done_queue:
                with governor.suspended():
                    while not done_queue:
                        slots.event.clear()
                        can_admit = (
                            queued
                            and pending is None
                            and len(running) < limit
                            and slots.total_claimed < limit
                            and len(slots.owners) < slots.workers
                        )
                        if done_queue or can_admit or (pending is not None and governor._released() != pending_released):
                            break
                        timeout = min(CPU_POLL_SECONDS, 0.025) if (queued and slots.budget.live) else CPU_POLL_SECONDS
                        woke = slots.event.wait(timeout=timeout)
                        if done_queue:
                            break
                        if not queued and running and slots.budget.live and not woke:
                            # Long final children can widen at native boundaries as peers return CPUs.
                            limit = slots.publish()
                        if queued:
                            if slots.budget.live:
                                new_limit = slots.publish()
                                if new_limit != limit:
                                    old_limit = limit
                                    limit = new_limit
                                    waiting_now = min(len(queued), max(0, limit - len(running)))
                                    if waiting_now != last_waiting:
                                        slots.set_waiting(waiting_now)
                                        last_waiting = waiting_now
                                    if new_limit > old_limit:
                                        break
                            if pending is not None and (governor._released() != pending_released or not woke):
                                break
                            if len(running) < limit and slots.total_claimed < limit and len(slots.owners) < slots.workers:
                                break
            else:
                need_publish = bool(slots.budget.live)
            while done_queue:
                future = done_queue.popleft()
                if future in running:
                    need_publish = bool(slots.budget.live)
                    yield (running.pop(future), future.result())
    except BaseException:
        slots.stopped.set()
        if pending is not None:
            pending.release()
        for future in running:
            future.cancel()
        raise


class _ThreadMapState(TypedDict):
    taken: int
    finished: int
    workers: int
    allowed: int
    error: BaseException | None


def _restore_budget(budget: CpuBudget) -> None:
    if thread_budget() is budget:
        try:
            budget.threads()
        except CancelledError:
            pass


def one_thread_map(budget: CpuBudget, function, items, label):
    if not items:
        return []
    owner = task_owner()
    if len(items) == 1:
        if budget.live:
            capped_threads(budget, 1)
        try:
            with (
                executing_task(owner),
                thread_team(1),
                budget_context(FixedBudget(1)),
                _no_idle_loans(),
            ):
                return [function(items[0])]
        finally:
            _restore_budget(budget)
    results = [None] * len(items)
    state: _ThreadMapState = dict(taken=0, finished=0, workers=0, allowed=1, error=None)
    changed = threading.Condition()
    governor = memory_governor()
    caller = held_context()
    depth, parent = (depth_below(caller), caller[0] if caller else 0)

    def work():
        presence = None
        retired = False
        try:
            presence = governor.presence(label, depth, parent=parent)
            with (
                executing_task(owner),
                thread_team(1),
                budget_context(FixedBudget(1)),
                adopted(presence.held),
                _no_idle_loans(),
            ):
                while True:
                    with changed:
                        if (
                            state["error"] is not None
                            or state["taken"] == len(items)
                            or state["workers"] > state["allowed"]
                        ):
                            state["workers"] -= 1
                            retired = True
                            changed.notify()
                            return
                        index = state["taken"]
                        state["taken"] += 1
                    try:
                        results[index] = function(items[index])
                    except BaseException as error:
                        with changed:
                            if state["error"] is None:
                                state["error"] = error
                    with changed:
                        state["finished"] += 1
                        changed.notify()
        except BaseException as error:
            with changed:
                if state["error"] is None:
                    state["error"] = error
                if not retired:
                    state["workers"] -= 1
                    retired = True
                changed.notify_all()
        finally:
            if presence is not None:
                presence.release(record=False)

    started = []
    with governor.suspended(), changed:
        try:
            while state["finished"] < len(items) and state["error"] is None:
                # changed also guards worker starts/retirement: H cannot grow
                # between this snapshot, the upstream release and publication.
                remaining = max(1, len(items) - state["finished"])
                state["allowed"] = capped_threads(budget, remaining, hold=state["workers"])
                # Size workers for all unfinished items, including running calls, so queued work
                # can start when the live share grows while a long call is still running.
                while state["workers"] < min(state["allowed"], remaining):
                    if len(started) > max(state["workers"], 1):
                        started = [t for t in started if t.is_alive()]
                    thread = threading.Thread(target=work, daemon=True)
                    thread.start()
                    state["workers"] += 1
                    started.append(thread)
                changed.wait(CPU_POLL_SECONDS)
        except BaseException as error:
            if state["error"] is None:
                state["error"] = error
    if state["error"] is None:
        for worker in started:
            worker.join()
        _restore_budget(budget)
    if state["error"] is not None:
        raise state["error"]
    return results
