"""Reproducing fixtures for concurrent native draws and restart across filesystems."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from haploom.experiment import Experiment
from haploom.genetic_map import load_map
from haploom.resources import NodeBudget
from haploom.simulator import VerifiedSimulation, simulate_to_directory
from haploom.variants import read_variants

_MIB = 1 << 20


def _options():
    return dict(seed=691, cohorts=[32, 96], founders=dict(base=3),
                genome=dict(contigs=["x"], length_bp=500_000), sites=dict(count=7200),
                source=dict(kind="coalescent", populations=dict(lake=dict(size=100.))),
                stocks=dict(base=dict(population="lake", founders=3, size=3, generations=0)))


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 3, reason="two callers with separate CPU slots")
def test_older_memory_request_allows_parked_chromosome_to_drain():
    # A larger allocation can admit both calls without forcing a handoff.
    # At 440 MiB A can finish using its held reservation. B needs A to
    # finish before the new chromosome can be prepared.
    plan = Experiment(_options())
    reserve = 512 * _MIB
    budget = NodeBudget(3, reserve + 440 * _MIB, resident_bytes=reserve)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(plan.draw, "x", cpus=2, timeout_s=6, budget=budget)
        end = time.monotonic() + 6
        while time.monotonic() < end and not future.done():
            usage = budget.snapshot()
            if 36 * _MIB < usage.active_bytes < 60 * _MIB and usage.reserved_bytes >= reserve + 430 * _MIB:
                break
            time.sleep(.001)
        else:
            pytest.fail("first preparation not observed")
        other, _ = plan.draw("x", cpus=1, timeout_s=7, budget=budget)
        first, _ = future.result(timeout=9)
    np.testing.assert_array_equal(first.ad, other.ad)
    assert budget.snapshot().reserved_bytes == reserve


class _DelayedPreparation(Experiment):
    def _prepare(self, name, size, **options):
        # Bounded stand-in for a blocking template read on shared storage.
        time.sleep(3)
        self.finished.touch()
        return super()._prepare(name, size, **options)


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="process dispatch")
def test_worker_deadline_releases_the_team_before_late_delivery(tmp_path):
    plan = _DelayedPreparation(_options())
    plan.finished = tmp_path / "late"
    budget = NodeBudget(2, 1400 * _MIB, resident_bytes=512 * _MIB)
    with pytest.raises(TimeoutError):
        plan.draw("x", cpus=2, budget=budget, timeout_s=.2)
    assert not plan.finished.exists()
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 512 * _MIB
    draw, _ = Experiment(_options()).draw("x", cpus=2, budget=budget, timeout_s=15)
    assert draw.ad.shape == (128, 7200, 2)


def test_recognize_relocated_inputs_on_resume_and_reuse(tmp_path):
    root, moved, target = (tmp_path / d for d in ("material", "moved", "draw"))
    (root / "panels").mkdir(parents=True)
    alleles = np.array([[0, 0], [1, 1]] * 2, np.int8)
    for name, bp in (("a", [2, 4]), ("b", [3, 7])):
        np.savez(root / "panels" / (name + ".npz"), positions=bp, alleles=alleles)
    (root / "sim.toml").write_text('[input]\ncontigs=["a","b"]\n[simulation]\ncohorts=[4]\n'
                                  '[simulation.source]\nkind="file"\nfile="panels"\n')

    def interrupt(_):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        simulate_to_directory(root / "sim.toml", target, progress=interrupt)
    root.rename(moved)
    seen = []
    simulate_to_directory(moved / "sim.toml", target, resume=True, progress=seen.append)
    assert seen == ["b"]

    # Reuse must check the moved panels against the original manifest.
    copy = simulate_to_directory(moved / "sim.toml", tmp_path / "copy", reuse=target)
    a, b = read_variants(copy / "observations.bcf", genetic_map=load_map(None, fallback_cm_per_mb=0))
    assert (a.contig, b.contig) == ("a", "b")
    with VerifiedSimulation(target) as before, VerifiedSimulation(copy) as after:
        assert before.manifest["files"] == after.manifest["files"]
        assert after._reader is None
        # Seek in both directions through one indexed handle.
        handle = None
        for block in (b, a, b):
            bound = after.truth_for(block)
            np.testing.assert_array_equal(bound["positions_bp"], block.positions_bp)
            np.testing.assert_array_equal(bound["alleles"], before.truth(block.contig)["alleles"])
            if handle is None:
                handle = after._reader
                assert handle is not None
            assert after._reader is handle
    assert after._reader is None

    # A present but changed panel cannot fall back to the recorded digest.
    np.savez(moved / "panels/a.npz", positions=[2, 4], alleles=1 - alleles)
    with pytest.raises(ValueError, match="input changed"):
        simulate_to_directory(moved / "sim.toml", tmp_path / "changed", reuse=target)


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="thread dispatch")
def test_unresponsive_thread_holds_the_budget_until_the_caller_discards_it():
    class Hold(Experiment):
        def _prepare(self, name, size, **options):
            started.set()
            assert release.wait(3)
            return super()._prepare(name, size, **options)

    started, release = Event(), Event()
    plan = Hold(_options() | dict(cohorts=[4], sites=dict(count=30)))
    node = NodeBudget(2, 700 * _MIB, resident_bytes=512 * _MIB)
    try:
        with pytest.raises(TimeoutError, match="still active"):
            plan.draw("x", cpus=2, timeout_s=.2, budget=node)
        assert started.is_set()
    finally:
        release.set()
    with pytest.raises(RuntimeError, match="discard"):
        plan.draw("x", cpus=1, budget=node)


@pytest.mark.parametrize("cpus", [1, 2])
def test_stock_descent_renews_only_the_preparing_chromosome(cpus, monkeypatch):
    from haploom import stocks

    design = _options() | dict(cohorts=[8], sites=dict(count=24))
    design["stocks"]["base"].update(size=5, generations=2)
    plan = Experiment(design)
    reference = plan.draw("x", cpus=cpus)[0]
    original = stocks.gamete

    def slow(*args, **kwargs):
        time.sleep(.03)
        return original(*args, **kwargs)

    monkeypatch.setattr(stocks, "gamete", slow)
    # Twenty completed gametes span more than two timeout windows.
    observed, _ = plan.draw("x", cpus=cpus, timeout_s=.25)
    np.testing.assert_array_equal(observed.ad, reference.ad)
