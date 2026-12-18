"""u12. Join work remains ordered as its live CPU share grows."""

import pytest

from haplotype_reconstruction.engine.cpu import FixedBudget, budget_context
from haplotype_reconstruction.stages.assembly import join_team

pytestmark = pytest.mark.method_unit("u12")


class _RecordingBudget(FixedBudget):
    def __init__(self, threads):
        super().__init__(threads)
        self.batches = []

    def concurrent(self, functions, *, label):
        self.batches.append((label, len(functions)))
        for i in reversed(range(len(functions))):
            yield i, functions[i](self)


def test_single_cpu_join_does_not_send_serial_work_to_child_threads():
    team = join_team.JoinTeam(sample_width=8)
    budget = _RecordingBudget(1)
    with budget_context(budget):
        assert team.run_tasks((lambda w: w + 1, lambda w: w + 2), 3) == (4, 5)
        assert team.thread_map(lambda x: (x, team.threads()), range(3)) == [(0, 1), (1, 1), (2, 1)]
    assert not budget.batches


def test_remaining_join_work_can_widen_even_with_single_sample_kernels(monkeypatch):
    # Control elapsed time at the boundary so the first task sees one CPU and the rest see two.
    now = [0.0]
    monkeypatch.setattr(join_team, "monotonic", lambda: now[0])
    team = join_team.JoinTeam(sample_width=1)
    budget = _RecordingBudget(1)

    def give_cpu_back(x):
        budget.n = 2
        now[0] += join_team._RECHECK_SECONDS
        return x

    with budget_context(budget):
        assert team.thread_map(give_cpu_back, range(4)) == [0, 1, 2, 3]
        assert team.run_tasks((lambda w: w + 1, lambda w: w + 2), 10) == (11, 12)
    assert budget.batches == [("assembly join refits", 3), ("assembly linker", 2)]
