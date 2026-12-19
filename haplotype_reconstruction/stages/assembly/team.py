"""Supply an explicit CPU team to refinement without exposing engine policy to science.

Owns scoped Numba masks and parallel template/child execution using daemon threads and
fair CPU shares capped by NUMBA_NUM_THREADS (A17-06 / A17-16). Must not change result
order, read conventions, set process environment, or make scientific admission decisions.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextlib import contextmanager
from typing import Any, TypeVar, cast

import numba

from haplotype_reconstruction.core.kernels import enable_caches
from haplotype_reconstruction.science.assembly.refinement.capabilities import RefinementExecution
from haplotype_reconstruction.science.assembly.refinement.work_limit import WindowWorkLimit

from ...engine.cpu import fair_claim

__all__ = ["RefinementTeam"]

_T = TypeVar("_T")
_R = TypeVar("_R")

SHARE_POLL_SECONDS = 0.2

_NUMBA_LOCK = threading.RLock()
_FANOUT_DEPTH = 0
_FANOUT_SAVED = 1


def _numba_cap() -> int:
    return max(1, int(cast(Any, numba.config).NUMBA_NUM_THREADS))


class _FanoutPin:
    """Ref-counted process-global Numba=1 pin held across worker fanout until every worker exits."""

    __slots__ = ("_refs", "_closed")

    def __init__(self) -> None:
        global _FANOUT_DEPTH, _FANOUT_SAVED
        with _NUMBA_LOCK:
            self._refs = 1
            self._closed = False
            if _FANOUT_DEPTH == 0:
                _FANOUT_SAVED = int(numba.get_num_threads())
            _FANOUT_DEPTH += 1
            numba.set_num_threads(1)

    def acquire(self) -> None:
        with _NUMBA_LOCK:
            self._refs += 1

    def release(self) -> None:
        global _FANOUT_DEPTH
        with _NUMBA_LOCK:
            if self._closed:
                return
            self._refs -= 1
            if self._refs == 0:
                self._closed = True
                _FANOUT_DEPTH -= 1
                if _FANOUT_DEPTH == 0:
                    numba.set_num_threads(max(1, min(_FANOUT_SAVED, _numba_cap())))


class RefinementTeam:
    """The enclosing task's CPU share; parallel templates use one kernel thread each."""

    budget: Any = None
    live = False
    _held: Callable[[], int] | None = None
    sample_work = 0

    def __init__(self, cores: int, budget: Any | None = None) -> None:
        enable_caches()
        self.declared = max(1, int(cores))
        self.budget = budget
        self.live = bool(getattr(budget, "live", True)) if budget is not None else False

    @property
    def cores(self) -> int:
        if self.budget is None:
            return self.declared
        return max(1, int(self.budget.allowance(self.holding())))

    def holding(self) -> int:
        return 0 if self._held is None else self._held()

    @contextmanager
    def _holding(self, held: Callable[[], int]) -> Iterator[None]:
        previous = self._held
        self._held = held if previous is None else (lambda: previous() + held())
        try:
            yield
        finally:
            self._held = previous

    def threads(self) -> int:
        return self.cores

    @contextmanager
    def scope(self, cores: int | None = None) -> Iterator[None]:
        limit = _numba_cap()
        target = self.cores if cores is None else int(cores)
        with _NUMBA_LOCK:
            if _FANOUT_DEPTH > 0:
                pinned = True
                previous = 1
            else:
                pinned = False
                previous = int(numba.get_num_threads())
                numba.set_num_threads(max(1, min(target, limit)))
        try:
            yield
        finally:
            if not pinned:
                live_cap = self.cores if self.live else previous
                with _NUMBA_LOCK:
                    if _FANOUT_DEPTH == 0:
                        restore = min(previous, live_cap) if self.live else previous
                        numba.set_num_threads(max(1, min(restore, limit)))

    def map(self, function: Callable[[_T], _R], items: list[_T]) -> list[_R]:
        """Run independent templates in supplied order and return results in that order."""
        if not items:
            return []
        outcomes: list[Any] = [None] * len(items)
        # A window budget stop is an ordinary, recoverable search outcome. Keep
        # its deterministic first-index semantics. Other errors abort this worker.
        failed: dict[int, WindowWorkLimit] = {}
        limit = _numba_cap()
        if len(items) <= 1 or limit <= 1 or self.cores <= 1:
            pin = _FanoutPin()
            try:
                for index, item in enumerate(items):
                    try:
                        outcomes[index] = function(item)
                    except WindowWorkLimit as error:
                        failed[index] = error
            finally:
                pin.release()
        else:
            pending = list(enumerate(items))
            pending.reverse()
            running: dict[Future[Any], int] = {}
            threads: list[threading.Thread] = []
            fatal: list[BaseException] = []
            pin = _FanoutPin()

            def launch(fut: Future[Any], item: _T) -> None:
                try:
                    fut.set_result(function(item))
                except BaseException as error:
                    if not isinstance(error, WindowWorkLimit):
                        fatal.append(error)
                    fut.set_exception(error)
                finally:
                    pin.release()

            try:
                with self._holding(lambda: len(running)):
                    while pending or running:
                        allowed = max(1, min(self.cores, limit))
                        while pending and len(running) < allowed and not fatal:
                            index, item = pending.pop()
                            fut: Future[Any] = Future()
                            running[fut] = index
                            pin.acquire()
                            thread = threading.Thread(target=launch, args=(fut, item), daemon=True)
                            try:
                                thread.start()
                            except BaseException:
                                pin.release()
                                running.pop(fut, None)
                                raise
                            threads.append(thread)
                        if fatal:
                            raise fatal[0]
                        done, _ = wait(tuple(running), timeout=SHARE_POLL_SECONDS, return_when=FIRST_COMPLETED)
                        for fut in done:
                            index = running.pop(fut)
                            try:
                                outcomes[index] = fut.result()
                            except WindowWorkLimit as error:
                                failed[index] = error
            finally:
                if not fatal:
                    for thread in threads:
                        thread.join()
                pin.release()
        if failed:
            raise failed[min(failed)]
        return outcomes

    def thread_map(
        self,
        function: Callable[[_T], _R],
        items: Iterable[_T],
        *,
        label: str = "",
    ) -> list[_R]:
        return self.map(function, list(items))

    def concurrent(
        self,
        functions: Sequence[Callable[[RefinementExecution], _R]],
        *,
        label: str = "",
        caps: Sequence[int] | None = None,
    ) -> Iterator[tuple[int, _R]]:
        """Run ordered child tasks on live fair shares capped by NUMBA_NUM_THREADS, cancelling unstarted on exit."""
        functions = list(functions)
        if not functions:
            return
        limit = _numba_cap()
        if len(functions) == 1 or limit <= 1 or self.cores <= 1:
            for index, function in enumerate(functions):
                with self.scope():
                    value = function(self)
                yield index, value
            return

        shares = _Shares(min(self.cores, limit), caps)
        fatal: list[BaseException] = []
        threads: list[threading.Thread] = []
        pin = _FanoutPin()

        def run(index: int, function: Callable[[RefinementExecution], _R], fut: Future[Any]) -> None:
            finished = False
            try:
                if not fut.set_running_or_notify_cancel():
                    shares.finish(index)
                    finished = True
                    return
                shares.start(index)
                try:
                    child = _ChildTeam(shares, index)
                    child.sample_work = self.sample_work
                    with child.scope():
                        value = function(child)
                except BaseException as error:
                    if not isinstance(error, WindowWorkLimit):
                        fatal.append(error)
                    shares.finish(index)
                    finished = True
                    fut.set_exception(error)
                else:
                    shares.finish(index)
                    finished = True
                    fut.set_result((index, value))
            finally:
                if not finished:
                    shares.finish(index)
                pin.release()

        pending = list(enumerate(functions))
        pending.reverse()
        futures: dict[int, Future[Any]] = {}
        active: set[Future[Any]] = set()

        def admit() -> None:
            if fatal:
                raise fatal[0]
            with shares.lock:
                shares.limit = max(1, min(self.cores, limit))
            starting = []
            while pending and shares.reserve(pending[-1][0]):
                starting.append(pending.pop())
            for pos, (index, fn) in enumerate(starting):
                if fatal:
                    for idx_rest, _ in starting[pos:]:
                        shares.finish(idx_rest)
                    raise fatal[0]
                fut: Future[Any] = Future()
                futures[index] = fut
                active.add(fut)
                pin.acquire()
                thread = threading.Thread(target=run, args=(index, fn, fut), daemon=True)
                try:
                    thread.start()
                except BaseException as error:
                    pin.release()
                    fatal.append(error)
                    shares.finish(index)
                    futures.pop(index, None)
                    active.discard(fut)
                    for idx_rest, _ in starting[pos + 1 :]:
                        shares.finish(idx_rest)
                    pending.clear()
                    raise
                threads.append(thread)

        with self._holding(shares.held):
            try:
                for index in range(len(functions)):
                    admit()
                    while not (index in futures and futures[index].done()):
                        if active:
                            done_now, _ = wait(active, timeout=SHARE_POLL_SECONDS, return_when=FIRST_COMPLETED)
                            if done_now:
                                active.difference_update(done_now)
                        admit()
                    finished_fut = futures.pop(index)
                    active.discard(finished_fut)
                    if fatal:
                        raise fatal[0]
                    yield finished_fut.result()
            finally:
                pending.clear()
                with shares.lock:
                    shares.waiting = 0
                for idx, fut in list(futures.items()):
                    if fut.cancel():
                        shares.finish(idx)
                        futures.pop(idx, None)
                # A recoverable stop must finish its live calls before retry.
                # On a fatal error the supervisor reaps this worker. Waiting
                # here would hide a later child's failure behind a stalled one.
                remaining = {f for f in futures.values() if not f.done()}
                while remaining and not fatal:
                    _, remaining = wait(remaining, timeout=SHARE_POLL_SECONDS)
                if not fatal:
                    for thread in threads:
                        thread.join()
                pin.release()
                if fatal:
                    raise fatal[0]


class _Shares:
    """Live fair shares of one team among its running concurrent children."""

    def __init__(self, limit: int, caps: Sequence[int] | None = None) -> None:
        self.limit = max(1, int(limit))
        self.caps = None if caps is None else [max(1, int(cap)) for cap in caps]
        self.claims: dict[int, int] = {}
        self.waiting = 0
        self.lock = threading.RLock()

    def held(self) -> int:
        with self.lock:
            return sum(self.claims.values())

    def reserve(self, index: int) -> bool:
        with self.lock:
            cores = max(1, int(self.limit))
            if self.claims and sum(self.claims.values()) >= cores:
                self.waiting = 1
                return False
            self.claims[index] = 1
            self.waiting = 0
            return True

    def start(self, index: int) -> None:
        with self.lock:
            self.claims.setdefault(index, 1)

    def finish(self, index: int) -> None:
        with self.lock:
            self.claims.pop(index, None)

    def allocation(self, index: int, hold: int = 0) -> int:
        with self.lock:
            cores = max(1, int(self.limit))
            count = max(1, len(self.claims)) + self.waiting
            rank = sum(other < index for other in self.claims)
            mine = self.claims.get(index, 1)
            free = cores - sum(value for other, value in self.claims.items() if other != index)
            cap = None if self.caps is None else self.caps[index]
            claim, self.claims[index] = fair_claim(cores, count, rank, mine, free, cap=cap, hold=hold)
            return claim


class _ChildTeam(RefinementTeam):
    """A concurrent child's team: its CPU count is its live share, re-read at every boundary."""

    live = True

    def __init__(self, shares: _Shares, index: int) -> None:
        enable_caches()
        self._shares = shares
        self._index = index

    @property
    def cores(self) -> int:
        return self._shares.allocation(self._index, self.holding())

    @contextmanager
    def scope(self, cores: int | None = None) -> Iterator[None]:
        # Concurrent children run under the parent fanout's Numba pin; never mutate
        # process-global Numba threads from a worker or re-call self.cores on teardown.
        del cores
        yield
