"""Lend a join's CPUs to independent refits, then restore logical result order.

The engine owns every child share. A sample kernel uses its useful sample width;
that width does not limit the number of independent refits the task can execute.
"""

from collections.abc import Callable, Iterable, Sequence
from typing import TypeVar, cast

from haplotype_reconstruction.engine.cpu import claim_threads, current_budget, thread_team

_T = TypeVar("_T")
_R = TypeVar("_R")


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

    def thread_map(self, function: Callable[[_T], _R], items: Iterable[_T]) -> list[_R]:
        items = list(items)
        results: list[_R | None] = [None] * len(items)

        def run(item: _T) -> _R:
            with thread_team(cap=self.sample_width):
                return function(item)

        for index, result in current_budget().concurrent(
            [lambda child, item=item: run(item) for item in items], label="assembly join refits"
        ):
            results[index] = result
        return cast(list[_R], results)

    def run_tasks(self, tasks: Sequence[Callable[[_T], _R]], workspace: _T) -> tuple[_R, ...]:
        """Run linker tasks concurrently on child thread teams and return results in submission order."""
        items = tuple(tasks)
        if len(items) <= 1:
            return tuple(task(workspace) for task in items)
        results: list[_R | None] = [None] * len(items)

        def run(task: Callable[[_T], _R]) -> _R:
            with thread_team(cap=self.sample_width):
                return task(workspace)

        for index, result in current_budget().concurrent(
            [lambda child, task=task: run(task) for task in items], label="assembly linker"
        ):
            results[index] = result
        return tuple(cast(list[_R], results))
