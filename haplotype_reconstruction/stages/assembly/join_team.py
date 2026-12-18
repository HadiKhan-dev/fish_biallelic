"""Lend a join's CPUs to independent refits, then restore logical result order.

The engine owns every child share. A sample kernel uses its useful sample width;
that width does not limit the number of independent refits the task can execute.
"""

from collections.abc import Callable, Iterable, Sequence
from time import monotonic
from typing import TypeVar, cast

from haplotype_reconstruction.engine.cpu import claim_threads, current_budget, thread_team

_T = TypeVar("_T")
_R = TypeVar("_R")
# Seconds between live share reads in one sequential batch. Short tasks need no thread handoff, and long batches
# can still expand when other workers release their CPUs. A new batch always reads the share immediately.
_RECHECK_SECONDS = 0.05


def task_cpu_ceiling(default: int) -> int:
    """Preserve the enclosing task's declared maximum across stage expansion.

    The ``cores`` argument injected into a running graph action is its initial
    share. It must not become the permanent ceiling of every later assembly
    child. Standalone callers keep their explicitly supplied maximum.
    """
    return max(int(default), int(getattr(current_budget(), "maximum", default)))


class JoinTeam:
    """The current engine child authority, capped only at a kernel boundary."""

    def __init__(self, sample_width: int) -> None:
        self.sample_width = max(1, int(sample_width))

    def threads(self) -> int:
        # Refit children consult their own authority. A captured parent budget
        # could claim their siblings' CPUs at a nested kernel boundary.
        return claim_threads(max_threads=self.sample_width)

    def _ordered(self, function: Callable[[_T], _R], items: Sequence[_T], label: str) -> list[_R]:
        """Run on this thread while it holds one CPU, then lend any wider share to the remaining children."""
        budget = current_budget()
        results: list[_R | None] = [None] * len(items)
        done = 0
        # The sample kernel width can be one even when several children may run. Read the full allowance.
        if len(items) > 1 and budget.threads() <= 1:
            with thread_team(1):
                next_read = monotonic() + _RECHECK_SECONDS
                for i, item in enumerate(items):
                    if monotonic() >= next_read:
                        if budget.threads() > 1:
                            break
                        next_read = monotonic() + _RECHECK_SECONDS
                    results[i] = function(item)
                    done += 1
            if done == len(items):
                return cast(list[_R], results)

        def run(item: _T) -> _R:
            with thread_team(cap=self.sample_width):
                return function(item)

        for index, result in budget.concurrent(
            [lambda child, item=item: run(item) for item in items[done:]], label=label
        ):
            results[done + index] = result
        return cast(list[_R], results)

    def thread_map(self, function: Callable[[_T], _R], items: Iterable[_T]) -> list[_R]:
        return self._ordered(function, list(items), "assembly join refits")

    def run_tasks(self, tasks: Sequence[Callable[[_T], _R]], workspace: _T) -> tuple[_R, ...]:
        """Run linker tasks on the available team and return results in submission order."""
        if len(tasks) <= 1:
            return tuple(task(workspace) for task in tasks)
        return tuple(self._ordered(lambda task: task(workspace), tasks, "assembly linker"))
