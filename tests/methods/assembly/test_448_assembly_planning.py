"""Planning, identity and worker failure cases on assembly's ordinary entry points."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.refinement.work_limit import WindowWorkLimit
from haplotype_reconstruction.stages.assembly import completion, final, team
from haplotype_reconstruction.stages.assembly.join_records import local_scoring_identity


def test_two_l1_streams_keep_refined_order(monkeypatch):
    outer = [SimpleNamespace(start=i, stop=i + 6) for i in range(0, 60, 6)]
    l1 = [
        SimpleNamespace(start=i, stop=i + 2, rows=np.array([[f, f]], np.int32))
        for f in [1, 0] for i in range(0, 60, 2)
    ]

    def no_bisect(*args):
        pytest.fail("ordered contexts must use a cursor")

    monkeypatch.setattr(final, "bisect_right", no_bisect)
    for spans, paths in final.macro_contexts(outer, l1):
        assert spans == [(0, 2), (2, 4), (4, 6)]
        for rows in paths:
            np.testing.assert_array_equal(rows, [[1, 1], [0, 0]])


def test_identity_ignores_uninformative_boundaries():
    samples = np.array([2, 0])
    objective = np.array([True, False, True, True])
    neutral = np.ones((3, 4, 3), np.float32)
    neutral[0, 2, 0] = 2
    neutral[2, 1, 0] = 2
    scoring = neutral.copy()

    def digest():
        return local_scoring_identity("scope", objective, scoring, neutral, samples, 0, 4)

    base = digest()
    scoring[2] = 0
    scoring[0, 0] = 0
    assert digest() == base
    scoring[0, 2] = 0
    assert digest() != base


def test_unexpected_map_failure_stops_admission():
    started = []

    def fail(i):
        started.append(i)
        raise RuntimeError("template failed")

    with pytest.raises(RuntimeError, match="template failed"):
        team.RefinementTeam(1).map(fail, list(range(10)))
    assert started == [0]


@pytest.mark.parametrize("ordered", [False, True])
def test_fatal_child_is_visible_before_a_stalled_sibling(monkeypatch, ordered):
    # Real Python threads on one CPU. Each child is capped to one Numba thread.
    monkeypatch.setattr(team, "_numba_cap", lambda: 2)
    ready, release, stopped = (threading.Event() for _ in range(3))
    started = []

    def work(i):
        started.append(i)
        if i == 0:
            ready.set()
            release.wait(timeout=1)
            stopped.set()
        if i == 1:
            assert ready.wait(timeout=1)
            raise RuntimeError("child failed")

    workers = team.RefinementTeam(2)
    try:
        with pytest.raises(RuntimeError, match="child failed"):
            if ordered:
                list(workers.concurrent([lambda _, i=i: work(i) for i in range(12)], caps=[1] * 12))
            else:
                workers.map(work, list(range(12)))
        assert not stopped.is_set()
        assert sorted(started) == [0, 1]
    finally:
        release.set()
        assert stopped.wait(timeout=1)


def test_window_work_stop_preserves_ordinal_outcomes():
    seen = []

    def stop(i):
        seen.append(i)
        raise WindowWorkLimit(f"limit {i}")

    with pytest.raises(WindowWorkLimit, match="limit 0"):
        team.RefinementTeam(1).map(stop, [0, 1])
    assert seen == [0, 1]


@pytest.mark.method_unit("refinement:rs07")
@pytest.mark.parametrize("companions", [True, False])
@pytest.mark.parametrize("fatal", [True, False])
def test_speculative_recovery_cannot_hide_a_fatal_sibling(monkeypatch, companions, fatal):
    from haplotype_reconstruction.science.assembly.refinement import count

    monkeypatch.setattr(team, "_numba_cap", lambda: 2)
    ready, aborted, finished = (threading.Event() for _ in range(3))
    budget = team.RefinementTeam(2)

    def stop(child):
        assert ready.wait(timeout=1)
        raise WindowWorkLimit("first stop")

    def sibling(child):
        ready.set()
        assert aborted.wait(timeout=1)
        finished.set()
        if fatal:
            raise RuntimeError("fatal sibling")
        raise WindowWorkLimit("stop after abort")

    engine = SimpleNamespace(
        windows=SimpleNamespace(work=SimpleNamespace(abort=aborted.set)),
        bind_fits=lambda total, fits: tuple(range(total)),
        converge=lambda start, label, child, ordinal: sibling(child),
    )
    with pytest.raises(RuntimeError if fatal else WindowWorkLimit, match="fatal sibling" if fatal else "first stop"):
        if companions:
            count._fit_many(engine, [np.zeros((2, 1), np.int64)], ["fit"], budget, companions=[stop])
        else:
            count._concurrently(budget, [stop, sibling], True, engine)
    assert finished.is_set() and engine.speculative


def test_shared_scoring_view_is_live_for_unwinding_native_child(monkeypatch):
    from haplotype_reconstruction.engine.workers import close_shared_memory, empty_shared_array

    owner, ref, source = empty_shared_array((2, 3, 3), np.float32)
    source.fill(7)
    closed = []

    def close(handles):
        closed.extend(handles)
        close_shared_memory(handles)

    monkeypatch.setattr(completion, "close_shared_memory", close)
    try:
        with pytest.raises(RuntimeError):
            with completion.attached_scoring(ref) as evidence:
                child_slice = evidence[:, 1:]
                raise RuntimeError("worker failed")
        del evidence
        assert not closed
        np.testing.assert_array_equal(child_slice, source[:, 1:])
        del child_slice
        assert len(closed) == 1
    finally:
        close_shared_memory((owner,), unlink=True)
