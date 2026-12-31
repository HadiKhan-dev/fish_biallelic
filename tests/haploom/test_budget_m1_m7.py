"""M1-M7 NodeBudget scheduler, longest-first ordering, shared pools, deferral, and eviction tests."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from time import monotonic, sleep

import numpy as np
import pytest

from haploom import (
    drawing,
    local_stage,
    open_results,
    quality,
    quality_stage,
    records,
    runs,
    staging,
)
from haploom.experiment import Experiment
from haploom.genetic_map import load_map
from haploom.invocations import invocation
from haploom.observations import write_observations
from haploom.quality_store import read_assessment
from haploom.resources import NodeBudget, _workload
from haploom.simulation import Observations
from haploom.simulator import VerifiedSimulation, simulate_to_directory

BASE = Path(__file__).resolve().parents[2]
SIMULATOR = BASE / "docs/examples/simulator.toml"
MIB = 1 << 20


def _read_events(note) -> list[dict]:
    lines = note.file.read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, lines) if row["kind"] == "event"]


def _uneven_vcf_study(
    root: Path,
    contig_sites: dict[str, int],
    *,
    n_samples: int = 8,
    seed: int = 701,
) -> Path:
    """Create a synthetic public BCF + inference.toml with strictly uneven contig site counts."""
    rng = np.random.default_rng(seed)
    samples = tuple(f"s{i:02d}" for i in range(n_samples))
    lengths: dict[str, int] = {}
    observed: list[Observations] = []
    # Construct two clean founder haplotypes per contig so QC + discovery + assembly are well-posed.
    for name, n_sites in contig_sites.items():
        bp = np.arange(1, n_sites + 1, dtype=np.int64) * 2000
        lengths[name] = int(bp[-1] + 5000) if n_sites else 1000
        haps = rng.integers(0, 2, size=(4, n_sites), dtype=np.int8)
        ad = np.zeros((n_samples, n_sites, 2), dtype=np.int32)
        for i in range(n_samples):
            h0 = i % 4
            h1 = (i + 1) % 4
            dosage = haps[h0] + haps[h1]
            depth = rng.integers(6, 12, size=n_sites)
            p_alt = np.where(dosage == 0, 0.01, np.where(dosage == 2, 0.99, 0.5))
            alt = rng.binomial(depth, p_alt).astype(np.int32)
            ad[i, :, 0] = (depth - alt).astype(np.int32)
            ad[i, :, 1] = alt
        observed.append(Observations(name, samples, bp, ad))

    source = root / "source"
    source.mkdir(parents=True, exist_ok=True)
    bcf, _ = write_observations(source / "observations.bcf", samples, lengths, observed)
    cfg = source / "study.toml"
    cfg.write_text(
        f'[input]\nkind = "vcf"\nvcf = {json.dumps(str(bcf))}\n'
        f'contigs = {json.dumps(list(contig_sites))}\n'
        f'[genetic_map]\nrate_cm_per_mb = 5.0\n'
        f'[quality]\nsite_filter = "off"\nsample_filter = "off"\nread_calibration = false\n'
        f'[assembly]\nfeedback_rounds = 0\n',
        encoding="utf-8",
    )
    return cfg


def _small_sim_config(
    dst: Path,
    *,
    contigs: list[str],
    lengths: dict[str, int],
    per_mb: int = 800,
    cohorts: list[int] = (4, 4, 4),
    seed: int = 411,
) -> Path:
    # Keep the intended uneven lengths in the simulator's TOML inline table.
    genome = ", ".join(f"{json.dumps(name)} = {lengths[name]}" for name in contigs)
    text = (
        SIMULATOR.read_text(encoding="utf-8")
        .replace('contigs = ["x", "y"]', f"contigs = {json.dumps(contigs)}")
        .replace("length_bp = 1000000", f"length_bp = {{{genome}}}")
        .replace("count = 1000", f"per_mb = {per_mb}")
        .replace("[20, 30, 30]", json.dumps(list(cohorts)))
        .replace("seed = 400", f"seed = {seed}")
    )
    text = text.rstrip() + "\n\n[assembly]\nfeedback_rounds = 0\n"
    dst.write_text(text, encoding="utf-8")
    return dst


def _sample_budget(budget: NodeBudget, stop: Event, stats: dict) -> None:
    while not stop.is_set():
        snap = budget.snapshot()
        threads = threading.active_count()
        stats["samples"] += 1
        stats["peak_cpus"] = max(stats["peak_cpus"], snap.cpus)
        stats["peak_reserved"] = max(stats["peak_reserved"], snap.reserved_bytes)
        stats["peak_active"] = max(stats["peak_active"], snap.active_bytes)
        stats["peak_threads"] = max(stats["peak_threads"], threads)
        if snap.cpus > budget.cpus:
            stats["cpu_violations"].append(snap.cpus)
        if snap.reserved_bytes > budget.memory_bytes:
            stats["mem_violations"].append(snap.reserved_bytes)
        sleep(0.001)


def test_drawing_longest_first_schedule_preserves_configured_order(tmp_path: Path) -> None:
    lengths = {"tiny": 5_000, "small": 15_000, "medium": 40_000, "huge": 120_000}
    options = dict(
        seed=571,
        cohorts=[4, 4],
        genome=dict(contigs=list(lengths), length_bp=lengths),
        generating_rate_cm_per_mb=100,
        sites=dict(per_mb=1000),
        source=dict(kind="coalescent", populations=dict(base=dict(size=15))),
        stocks=dict(stock=dict(population="base", founders=4, size=4, generations=1)),
        founders=dict(stock=3),
    )
    plan = Experiment(options, replicate=1)
    assert plan.markers["huge"] > plan.markers["medium"] > plan.markers["small"] > plan.markers["tiny"]

    budget = NodeBudget(2, 512 * MIB, resident_bytes=0)
    delivered_serial: list[str] = []
    assert drawing.draw_contigs(
        plan, emit=lambda name, obs, truth: delivered_serial.append(name), cpus=1, budget=budget, timeout_s=60,
    ) == 4
    assert delivered_serial == ["huge", "medium", "small", "tiny"]
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0

    # Parallel schedule starts longest contig first too.
    started_parallel: list[str] = []
    orig_prepare = plan._prepare

    def track_prepare(name, size, **options):
        started_parallel.append(name)
        return orig_prepare(name, size, **options)

    plan._prepare = track_prepare
    delivered_par: list[str] = []
    assert drawing.draw_contigs(
        plan, emit=lambda name, obs, truth: delivered_par.append(name), cpus=2, budget=budget, timeout_s=60,
    ) == 4
    assert started_parallel[0] == "huge"
    assert set(delivered_par) == set(lengths)
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0

    # Published simulation package still preserves configured contig order in manifest and BCF.
    sim_cfg = dict(
        input=dict(kind="simulation", contigs=list(lengths)),
        genetic_map=dict(rate_cm_per_mb=5.0),
        simulation=options,
    )
    pkg = simulate_to_directory(sim_cfg, tmp_path / "pkg", cpus=2, budget=budget, timeout_s=60)
    with VerifiedSimulation(pkg) as verified:
        assert verified.manifest["contigs"] == list(lengths)
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0


def test_staging_longest_first_and_fresh_before_saved_preserves_output_order(tmp_path: Path) -> None:
    rng = np.random.default_rng(703)
    samples = ("S0", "S1", "S2")
    lengths = {"c_short": 10_000, "c_mid": 100_000, "c_long": 500_000, "c_med2": 250_000}
    counts = {"c_short": 8, "c_mid": 20, "c_long": 50, "c_med2": 30}
    observed = [
        Observations(
            name,
            samples,
            np.linspace(100, lengths[name] - 100, counts[name], dtype=np.int64),
            rng.integers(1, 10, size=(len(samples), counts[name], 2), dtype=np.int32),
        )
        for name in lengths
    ]
    source = tmp_path / "observations.bcf"
    write_observations(source, samples, lengths, observed)
    genetic_map = load_map(None, fallback_cm_per_mb=5.0)
    products = {name: (tmp_path / f"{name}.ad", name) for name in lengths}
    budget = NodeBudget(2, 512 * MIB, resident_bytes=0)

    order_all: list[str] = []
    written = staging.materialize(
        source, genetic_map, products, lengths, samples, budget,
        progress=lambda name, sites, done: order_all.append(name) if done else None,
        lanes=1, timeout_s=30,
    )
    assert order_all == ["c_long", "c_med2", "c_mid", "c_short"]
    assert list(written) == list(lengths)
    assert written == counts
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0

    # Delete two shorter contigs and verify fresh contigs run before already-saved contigs.
    (tmp_path / "c_short.ad").unlink()
    (tmp_path / "c_mid.ad").unlink()
    order_mixed: list[str] = []
    written_mixed = staging.materialize(
        source, genetic_map, products, lengths, samples, budget,
        progress=lambda name, sites, done: order_mixed.append(name) if done else None,
        lanes=1, timeout_s=30,
    )
    assert order_mixed[:2] == ["c_mid", "c_short"]
    assert order_mixed[2:] == ["c_long", "c_med2"]
    assert list(written_mixed) == ["c_short", "c_mid"]
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0


def test_local_stage_sorts_all_fresh_contigs_longest_first_before_saved(tmp_path: Path) -> None:
    # Strictly uneven site counts in non-monotonic order: c0 < c2 < c1 < c3.
    contig_sites = {"c0": 18, "c1": 42, "c2": 28, "c3": 60}
    cfg = _uneven_vcf_study(tmp_path, contig_sites, n_samples=8, seed=709)
    root = tmp_path / "run"
    budget = NodeBudget(2, 1024 * MIB, resident_bytes=0)
    runs.run(cfg, output=root, stop_after="relatedness", outlier_rate=0.001, budget=budget)

    home = runs._location(root)
    state = runs._state(home)
    with invocation(root, "discovery", budget) as note:
        panels, _ = local_stage._publish(
            home, state, list(contig_sites), root / "discovery", budget=budget, timeout_s=60, note=note, lanes=1,
        )
    events = _read_events(note)
    assert [e["contig"] for e in events] == ["c3", "c1", "c2", "c0"]
    assert list(panels) == ["c0", "c1", "c2", "c3"]
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0

    # Remove checkpoints for c0, c1, c2 while keeping c3 saved; verify ALL fresh run descending before saved c3.
    for c in ("c0", "c1", "c2"):
        p = local_stage._path(home, state, c) / "panels"
        if p.exists():
            p.unlink()
    with invocation(root, "discovery", budget) as note2:
        panels2, _ = local_stage._publish(
            home, state, list(contig_sites), root / "discovery", budget=budget, timeout_s=60, note=note2, lanes=1,
        )
    events2 = _read_events(note2)
    assert [e["contig"] for e in events2] == ["c1", "c2", "c0", "c3"]
    assert [e["state"] for e in events2] == ["complete", "complete", "complete", "reused"]
    assert list(panels2) == ["c0", "c1", "c2", "c3"]
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="requires 4 CPUs for pool multiplication check")
def test_quality_and_local_stage_bound_thread_pools_to_o_c_plus_p(tmp_path: Path, monkeypatch) -> None:
    contig_sites = {"c0": 40, "c1": 52, "c2": 36, "c3": 64}
    cfg = _uneven_vcf_study(tmp_path, contig_sites, n_samples=12, seed=719)
    root = tmp_path / "study"
    budget = NodeBudget(4, 1536 * MIB, resident_bytes=0)
    runs.run(cfg, output=root, stop_after="evidence", budget=budget)

    # Track ThreadPoolExecutor instantiations inside quality_stage and quality.
    q_pools: list[int] = []
    orig_tpe = ThreadPoolExecutor

    class CountingPool(orig_tpe):
        def __init__(self, max_workers=None, *args, **kwargs):
            q_pools.append(int(max_workers or 1))
            super().__init__(max_workers, *args, **kwargs)

    monkeypatch.setattr(quality_stage, "ThreadPoolExecutor", CountingPool)
    monkeypatch.setattr(quality, "ThreadPoolExecutor", CountingPool)

    base_threads = threading.active_count()
    stop = Event()
    stats = dict(samples=0, peak_cpus=0, peak_reserved=0, peak_active=0, peak_threads=base_threads,
                 cpu_violations=[], mem_violations=[])
    monitor = threading.Thread(target=_sample_budget, args=(budget, stop, stats), daemon=True)
    monitor.start()
    try:
        q_res = quality_stage.quality(root, budget=budget, lanes=4, timeout_s=60)
    finally:
        stop.set()
        monitor.join(timeout=5)
    assert list(q_res["contigs"]) == list(contig_sites)
    # Exactly 1 shared inner worker pool + 1 outer contig pool (NOT 1 + C inner pools!).
    assert len(q_pools) == 2, f"expected 2 shared pools in quality_stage, got {q_pools}"
    assert stats["peak_threads"] - base_threads < 4 * 4  # strictly below C * P
    assert not stats["cpu_violations"] and not stats["mem_violations"]
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0

    # Verify direct quality.analyze(..., pool=None) still works identically.
    monkeypatch.setattr(quality, "ThreadPoolExecutor", orig_tpe)
    home = runs._location(root)
    state = runs._state(home)
    _, q_opts, q_code = quality_stage._settings(home, state)
    ad, source, identity, folder = quality_stage._locations(home, state, "c0", q_opts, q_code)
    stored = read_assessment(folder / "assessment", identity)
    with _workload(budget, 2, budget.capacity, 30) as client, records.observation_reader(ad, source) as reader:
        direct = quality.analyze(reader, client, q_opts, lambda pos, sam: (None, None, None))
    np.testing.assert_array_equal(direct.kept, stored.kept)
    np.testing.assert_allclose(direct.frequencies, stored.frequencies, rtol=1e-9, atol=1e-10)
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0

    # Now check local_stage thread-pool sharing across 4 contigs x 4 CPUs.
    runs.run(root, stop_after="relatedness", outlier_rate=0.001, budget=budget)
    l_pools: list[int] = []

    class LocalCountingPool(orig_tpe):
        def __init__(self, max_workers=None, *args, **kwargs):
            l_pools.append(int(max_workers or 1))
            super().__init__(max_workers, *args, **kwargs)

    monkeypatch.setattr(local_stage, "ThreadPoolExecutor", LocalCountingPool)
    base_threads = threading.active_count()
    stop2 = Event()
    stats2 = dict(samples=0, peak_cpus=0, peak_reserved=0, peak_active=0, peak_threads=base_threads,
                  cpu_violations=[], mem_violations=[])
    monitor2 = threading.Thread(target=_sample_budget, args=(budget, stop2, stats2), daemon=True)
    monitor2.start()
    try:
        disc = runs.run(root, stop_after="discovery", budget=budget, lanes=4, timeout_s=60)
    finally:
        stop2.set()
        monitor2.join(timeout=5)
    assert list(disc["discovery"]) == list(contig_sites)
    # 1 pool in _plans + 1 shared sample_pool + 1 shared block_pool + 1 outer contig pool = 4
    # (constant O(1) pools independent of C, vs 2 + 2*C = 10 pools before!).
    assert len(l_pools) <= 4, f"expected <= 4 pools in local_stage, got {l_pools}"
    assert stats2["peak_threads"] - base_threads < 2 * 4 * 4  # strictly below 2 * C * P
    assert not stats2["cpu_violations"] and not stats2["mem_violations"]
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="requires 2 CPUs")
def test_local_stage_cores2_multiblock_multisample_no_deadlock(tmp_path: Path) -> None:
    """Multi-block, multi-sample discovery on cores=2 never self-deadlocks across block/sample pools."""
    from haploom.local_copy import _BATCH

    # More than one sample batch and multiple blocks force nested allocation.
    cfg = _uneven_vcf_study(tmp_path / "c2", {"a": 120, "b": 140}, n_samples=_BATCH+8, seed=723)
    root = tmp_path / "cores2_study"
    budget = NodeBudget(2, 1024 * MIB, resident_bytes=0)
    runs.run(cfg, output=root, stop_after="relatedness", outlier_rate=0.001, budget=budget)
    disc = runs.run(root, stop_after="discovery", budget=budget, lanes=2, timeout_s=60)
    assert list(disc["discovery"]) == ["a", "b"]
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0


def test_local_stage_cooperative_busy_contig_deferral_and_timeout(tmp_path: Path) -> None:
    contig_sites = {"c0": 16, "c1": 24, "c2": 48}
    cfg = _uneven_vcf_study(tmp_path, contig_sites, n_samples=6, seed=727)
    solo_root = tmp_path / "solo"
    coop_root = tmp_path / "coop"
    budget = NodeBudget(2, 1024 * MIB, resident_bytes=0)

    runs.run(cfg, output=solo_root, stop_after="discovery", outlier_rate=0.001, budget=budget)
    runs.run(cfg, output=coop_root, stop_after="relatedness", outlier_rate=0.001, budget=budget)

    home = runs._location(coop_root)
    state = runs._state(home)
    # Lock the longest contig (c2) so local_stage hits BlockingIOError on its very first pick.
    c2_lock_dir = local_stage._path(home, state, "c2")
    c2_lock_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(1) as caller:
        with runs._exclusive(c2_lock_dir, 5):
            fut = caller.submit(
                runs.run, coop_root, stop_after="discovery", budget=budget, lanes=1, timeout_s=30,
            )
            # Both unclaimed contigs (c1, c0) MUST complete while c2 is still locked!
            deadline = monotonic() + 20.0
            while monotonic() < deadline:
                st = runs.status(coop_root)["discovery"]
                if st["c0"]["state"] == "complete" and st["c1"]["state"] == "complete":
                    break
                assert not fut.done(), f"discovery ended prematurely while c2 was locked: {fut.exception()}"
                sleep(0.02)
            else:
                pytest.fail("unclaimed contigs c0 and c1 did not complete while c2 was locked")
            assert runs.status(coop_root)["discovery"]["c2"]["state"] == "missing"
            assert not fut.done()
        # Release c2 lock by exiting `with runs._exclusive(...)` -> wait for deferred c2 to finish!
        coop = fut.result(timeout=30)

    assert list(coop["discovery"]) == ["c0", "c1", "c2"]
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0
    for c in contig_sites:
        with local_stage.panels(solo_root, c, budget=budget) as a, local_stage.panels(coop_root, c, budget=budget) as b:
            assert len(a.blocks) == len(b.blocks)
            for ba, bb in zip(a.blocks, b.blocks, strict=True):
                np.testing.assert_array_equal(ba.indices, bb.indices)
                if ba.selected is None:
                    assert bb.selected is None
                else:
                    np.testing.assert_array_equal(ba.selected.calls, bb.selected.calls)
                    np.testing.assert_allclose(
                        ba.selected.calibrated_alt_probability,
                        bb.selected.calibrated_alt_probability,
                        rtol=1e-9,
                        atol=1e-10,
                    )

    # Bounded timeout when live writer never releases lock (never takes over live lock!).
    stuck_root = tmp_path / "stuck"
    runs.run(cfg, output=stuck_root, stop_after="relatedness", outlier_rate=0.001, budget=budget)
    s_home = runs._location(stuck_root)
    s_state = runs._state(s_home)
    lock_dir = local_stage._path(s_home, s_state, "c2")
    lock_dir.mkdir(parents=True, exist_ok=True)
    with runs._exclusive(lock_dir, 5):
        t0 = monotonic()
        with pytest.raises(TimeoutError, match="another writer still owns"):
            runs.run(stuck_root, stop_after="discovery", contigs=["c2"], budget=budget, lanes=1, timeout_s=0.25)
        elapsed = monotonic() - t0
    assert 0.20 <= elapsed < 5.0
    assert runs.status(stuck_root)["discovery"]["c2"]["state"] == "missing"
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0


def test_node_budget_evictor_and_progress_watchdog() -> None:
    # 1. Reloadable cache eviction triggered cleanly under memory pressure.
    cache = {"bytes": 64 * MIB}
    budget = NodeBudget(
        2, 128 * MIB, resident_bytes=0, available_bytes=lambda: 96 * MIB - cache["bytes"],
    )
    with _workload(budget, 2, budget.capacity, 2.0) as client:
        assert not client.take(64 * MIB)
        assert budget.eviction_calls == 0 and budget.evicted_bytes == 0

        def evict() -> int:
            freed = cache["bytes"]
            cache["bytes"] = 0
            return freed

        token = budget.register_evictor(evict)
        assert client.take(64 * MIB)
        assert cache["bytes"] == 0
        assert budget.eviction_calls == 1 and budget.evicted_bytes == 64 * MIB
        client.release(64 * MIB)

        # Unregistering restores zero-eviction behavior cleanly.
        budget.unregister_evictor(token)
        budget.unregister_evictor(token)  # idempotent
        cache["bytes"] = 64 * MIB
        assert not client.take(64 * MIB)
        assert budget.eviction_calls == 1
    assert budget.snapshot().cpus == 0 and budget.snapshot().reserved_bytes == 0

    # 2a. Stall watchdog catches a genuinely stalled sleeping holder promptly.
    stalled_budget = NodeBudget(1, 64 * MIB, resident_bytes=0, stall_timeout_s=0.15)
    held, release = Event(), Event()

    def sleeping_holder():
        with _workload(stalled_budget, 1, stalled_budget.capacity, 5.0) as c, c.setup():
            held.set()
            release.wait(5.0)

    with ThreadPoolExecutor(1) as pool:
        holder_fut = pool.submit(sleeping_holder)
        try:
            assert held.wait(2.0)
            t0 = monotonic()
            with _workload(stalled_budget, 1, stalled_budget.capacity, 5.0) as waiter:
                with pytest.raises(TimeoutError, match="stalled"):
                    with waiter.setup():
                        pass
            assert monotonic() - t0 < 1.5
        finally:
            release.set()
            holder_fut.result(timeout=5.0)
    assert stalled_budget.snapshot().cpus == 0

    # 2b. Explicit progress heartbeat prevents false stall timeout.
    hb_budget = NodeBudget(1, 64 * MIB, resident_bytes=0, stall_timeout_s=0.15)
    started = Event()

    def heartbeat_holder():
        with _workload(hb_budget, 1, hb_budget.capacity, 5.0) as c, c.setup():
            started.set()
            for _ in range(8):
                sleep(0.05)
                hb_budget.record_progress()

    with ThreadPoolExecutor(1) as pool:
        holder_fut = pool.submit(heartbeat_holder)
        assert started.wait(2.0)
        with _workload(hb_budget, 1, hb_budget.capacity, 5.0) as waiter, waiter.setup():
            count, _ = hb_budget.progress_snapshot()
            assert count >= 8
        holder_fut.result(timeout=5.0)
    assert hb_budget.snapshot().cpus == 0

    # 2c. Active worker CPU ticks prevent false stall timeout even without explicit heartbeat calls.
    cpu_budget = NodeBudget(1, 64 * MIB, resident_bytes=0, stall_timeout_s=0.15)
    busy_started = Event()

    def cpu_holder():
        with _workload(cpu_budget, 1, cpu_budget.capacity, 5.0) as c, c.setup():
            busy_started.set()
            end = monotonic() + 0.40
            acc = np.arange(4096, dtype=np.float64)
            while monotonic() < end:
                acc = np.sin(acc) + 0.5

    with ThreadPoolExecutor(1) as pool:
        holder_fut = pool.submit(cpu_holder)
        assert busy_started.wait(2.0)
        with _workload(cpu_budget, 1, cpu_budget.capacity, 5.0) as waiter, waiter.setup():
            pass
        holder_fut.result(timeout=5.0)
    assert cpu_budget.snapshot().cpus == 0


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="requires 4 CPUs for live M1-M7 sharing test")
def test_live_concurrent_m1_m4_m6_m7_shared_node_budget(tmp_path: Path) -> None:
    """Simultaneous M1 + M4 + M6 + M7 sharing ONE NodeBudget under generous, tight, and handoff regimes."""
    contigs = ["c0", "c1", "c2"]
    lengths = {"c0": 120_000, "c1": 240_000, "c2": 180_000}
    sim_cfg = _small_sim_config(tmp_path / "sim.toml", contigs=contigs, lengths=lengths, per_mb=200, seed=733)

    # Prepare one frozen simulation package and pre-staged workspaces for M4, M6, M7 solo & concurrent runs.
    prep_budget = NodeBudget(4, 2048 * MIB, resident_bytes=0)
    frozen_pkg = simulate_to_directory(sim_cfg, tmp_path / "frozen_pkg", cpus=2, budget=prep_budget, timeout_s=120)

    # M1 Experiment plan for concurrent draw_contigs.
    from haploom.scenario import read_scenario

    plan = Experiment(read_scenario(sim_cfg)["simulation"], contigs=contigs, replicate=2)
    assert plan.lengths == lengths

    def prepare_roots(prefix: str) -> tuple[Path, Path, Path]:
        r_m4 = tmp_path / f"{prefix}_m4"
        r_m6 = tmp_path / f"{prefix}_m6"
        r_m7 = tmp_path / f"{prefix}_m7"
        runs.run(frozen_pkg, output=r_m4, stop_after="evidence", budget=prep_budget)
        runs.run(frozen_pkg, output=r_m6, stop_after="relatedness", outlier_rate=0.001, budget=prep_budget)
        runs.run(frozen_pkg, output=r_m7, stop_after="discovery", outlier_rate=0.001, budget=prep_budget)
        return r_m4, r_m6, r_m7

    # 1. Isolated solo reference outputs for exact scientific parity checks.
    solo_m4_root, solo_m6_root, solo_m7_root = prepare_roots("solo")
    solo_m1: dict[str, tuple] = {}
    drawing.draw_contigs(plan, emit=lambda n, o, t: solo_m1.__setitem__(n, (o, t)), cpus=2, budget=prep_budget)
    solo_m4 = quality_stage.quality(solo_m4_root, budget=prep_budget)
    runs.run(solo_m6_root, stop_after="discovery", budget=prep_budget)
    runs.run(solo_m7_root, stop_after="assembly", feedback_rounds=0, budget=prep_budget)

    def assert_parity(
        m1_out: dict, m4_root: Path, m4_out: dict, m6_root: Path, m6_out: dict, m7_root: Path, m7_out: dict,
    ) -> None:
        assert set(m1_out) == set(contigs)
        for c in contigs:
            np.testing.assert_array_equal(m1_out[c][0].ad, solo_m1[c][0].ad)
            np.testing.assert_array_equal(m1_out[c][1].alleles, solo_m1[c][1].alleles)

        assert list(m4_out["contigs"]) == contigs
        for c in contigs:
            assert m4_out["contigs"][c]["kept"] == solo_m4["contigs"][c]["kept"]
            assert m4_out["contigs"][c]["discovery"] == solo_m4["contigs"][c]["discovery"]
            with quality_stage.assessment(m4_root, c, budget=prep_budget) as (fa, _), \
                 quality_stage.assessment(solo_m4_root, c, budget=prep_budget) as (fb, _):
                np.testing.assert_array_equal(fa.kept, fb.kept)
                np.testing.assert_allclose(fa.frequencies, fb.frequencies, rtol=1e-9, atol=1e-10)

        assert list(m6_out["discovery"]) == contigs
        for c in contigs:
            with local_stage.panels(m6_root, c, budget=prep_budget) as pa, \
                 local_stage.panels(solo_m6_root, c, budget=prep_budget) as pb:
                assert len(pa.blocks) == len(pb.blocks)
                for ba, bb in zip(pa.blocks, pb.blocks, strict=True):
                    np.testing.assert_array_equal(ba.indices, bb.indices)
                    if ba.selected is None:
                        assert bb.selected is None
                    else:
                        np.testing.assert_array_equal(ba.selected.calls, bb.selected.calls)
                        np.testing.assert_allclose(
                            ba.selected.calibrated_alt_probability,
                            bb.selected.calibrated_alt_probability,
                            rtol=1e-9,
                            atol=1e-10,
                        )

        assert list(m7_out["assembly"]) == contigs
        live = open_results(m7_root, budget=prep_budget)
        reference = open_results(solo_m7_root, budget=prep_budget)
        for c in contigs:
            with live.assembly(c) as ra, reference.assembly(c) as rb:
                receipt = m7_out["assembly"][c]
                assert receipt["components"] == len(ra.components) == len(rb.components)
                assert receipt["segments"] == len(ra.segments) == len(rb.segments)
                for ca, cb in zip(ra.components, rb.components, strict=True):
                    for field in ("indices", "blocks", "starts", "paths", "calls", "withheld"):
                        np.testing.assert_array_equal(getattr(ca, field), getattr(cb, field))
                    assert ca.breaks == cb.breaks and ca.identity_flags == cb.identity_flags
                    assert ca.verified == cb.verified
                    # The probabilities live on the component axis, including
                    # every released segment. Allow harmless reduction drift.
                    for field in ("alt_probability", "frequency"):
                        np.testing.assert_allclose(getattr(ca, field), getattr(cb, field),
                                                   rtol=1e-9, atol=1e-10, equal_nan=False)
                for sa, sb in zip(ra.segments, rb.segments, strict=True):
                    assert sa.component == sb.component
                    np.testing.assert_array_equal(sa.indices, sb.indices)
                    np.testing.assert_array_equal(sa.calls, sb.calls)

    # 2. Simultaneous M1 + M4 + M6 + M7 under ONE generous shared NodeBudget(4, 2 GiB).
    gen_m4_root, gen_m6_root, gen_m7_root = prepare_roots("gen")
    shared_gen = NodeBudget(4, 2048 * MIB, resident_bytes=0)
    gen_m1: dict[str, tuple] = {}
    start_barrier = Barrier(4, timeout=30)

    def run_m1(b: NodeBudget, dest: dict, *, cpus: int = 4) -> int:
        start_barrier.wait()
        return drawing.draw_contigs(plan, emit=lambda n, o, t: dest.__setitem__(n, (o, t)),
                                    cpus=cpus, budget=b, timeout_s=120)

    def run_m4(b: NodeBudget, r: Path) -> dict:
        start_barrier.wait()
        return quality_stage.quality(r, budget=b, timeout_s=120)

    def run_m6(b: NodeBudget, r: Path) -> dict:
        start_barrier.wait()
        return runs.run(r, stop_after="discovery", budget=b, timeout_s=120)

    def run_m7(b: NodeBudget, r: Path) -> dict:
        start_barrier.wait()
        return runs.run(r, stop_after="assembly", feedback_rounds=0, budget=b, timeout_s=120)

    base_threads = threading.active_count()
    stop_mon = Event()
    stats = dict(samples=0, peak_cpus=0, peak_reserved=0, peak_active=0, peak_threads=base_threads,
                 cpu_violations=[], mem_violations=[])
    mon = threading.Thread(target=_sample_budget, args=(shared_gen, stop_mon, stats), daemon=True)
    mon.start()
    try:
        with ThreadPoolExecutor(4, thread_name_prefix="m1m7-gen") as callers:
            f1 = callers.submit(run_m1, shared_gen, gen_m1)
            f4 = callers.submit(run_m4, shared_gen, gen_m4_root)
            f6 = callers.submit(run_m6, shared_gen, gen_m6_root)
            f7 = callers.submit(run_m7, shared_gen, gen_m7_root)
            assert f1.result(timeout=180) == len(contigs)
            out4 = f4.result(timeout=180)
            out6 = f6.result(timeout=180)
            out7 = f7.result(timeout=180)
    finally:
        stop_mon.set()
        mon.join(timeout=5)

    assert not stats["cpu_violations"], f"CPU cap exceeded: {stats['cpu_violations']}"
    assert not stats["mem_violations"], f"RAM cap exceeded: {stats['mem_violations']}"
    assert 1 <= stats["peak_cpus"] <= shared_gen.cpus
    assert stats["peak_reserved"] <= shared_gen.memory_bytes
    assert stats["peak_threads"] - base_threads < 4 * len(contigs) * shared_gen.cpus  # bounded, no O(C*P) blowup
    final_gen = shared_gen.snapshot()
    assert (final_gen.cpus, final_gen.reserved_bytes, final_gen.active_bytes, shared_gen.scratch_bytes) == (0, 0, 0, 0)
    assert_parity(gen_m1, gen_m4_root, out4, gen_m6_root, out6, gen_m7_root, out7)

    # 3. Tight CPU + memory pressure backoff with reloadable cache evictor (NodeBudget(2, ...)).
    tight_m4_root, tight_m6_root, tight_m7_root = prepare_roots("tight")
    cache_state = {"bytes": 96 * MIB}
    shared_tight = NodeBudget(
        2, 1024 * MIB, resident_bytes=0,
        available_bytes=lambda: 512 * MIB - cache_state["bytes"],
    )

    def tight_evictor() -> int:
        freed = cache_state["bytes"]
        cache_state["bytes"] = 0
        return freed

    shared_tight.register_evictor(tight_evictor)
    tight_m1: dict[str, tuple] = {}
    start_barrier = Barrier(4, timeout=30)

    stop_tight = Event()
    stats_tight = dict(samples=0, peak_cpus=0, peak_reserved=0, peak_active=0,
                       peak_threads=threading.active_count(), cpu_violations=[], mem_violations=[])
    mon_tight = threading.Thread(target=_sample_budget, args=(shared_tight, stop_tight, stats_tight), daemon=True)
    mon_tight.start()
    try:
        with ThreadPoolExecutor(4, thread_name_prefix="m1m7-tight") as callers:
            f1 = callers.submit(run_m1, shared_tight, tight_m1, cpus=2)
            f4 = callers.submit(run_m4, shared_tight, tight_m4_root)
            f6 = callers.submit(run_m6, shared_tight, tight_m6_root)
            f7 = callers.submit(run_m7, shared_tight, tight_m7_root)
            assert f1.result(timeout=180) == len(contigs)
            t4 = f4.result(timeout=180)
            t6 = f6.result(timeout=180)
            t7 = f7.result(timeout=180)
    finally:
        stop_tight.set()
        mon_tight.join(timeout=5)

    assert not stats_tight["cpu_violations"] and not stats_tight["mem_violations"]
    assert stats_tight["peak_cpus"] <= 2
    assert stats_tight["peak_reserved"] <= shared_tight.memory_bytes
    final_tight = shared_tight.snapshot()
    assert (
        final_tight.cpus, final_tight.reserved_bytes, final_tight.active_bytes, shared_tight.scratch_bytes,
    ) == (0, 0, 0, 0)
    assert_parity(tight_m1, tight_m4_root, t4, tight_m6_root, t6, tight_m7_root, t7)

    # 4. Live CPU handoff in BOTH finish orders on a 4-CPU shared NodeBudget.
    # Order A: M1 holds cores, M7 starts concurrently on remaining cores, M1 finishes first & releases cores to M7!
    handoff_a = NodeBudget(4, 2048 * MIB, resident_bytes=0)
    m7_a_root = tmp_path / "handoff_a_m7"
    runs.run(frozen_pkg, output=m7_a_root, stop_after="discovery", outlier_rate=0.001, budget=prep_budget)
    m1_holding, m1_release = Event(), Event()
    finish_order_a: list[str] = []

    def m1_emit_gated(name, obs, truth):
        if not m1_holding.is_set():
            m1_holding.set()
            assert m1_release.wait(30.0)

    def run_m1_a():
        drawing.draw_contigs(plan, emit=m1_emit_gated, contigs=["c0"], cpus=2, budget=handoff_a, timeout_s=60)
        finish_order_a.append("m1")

    def run_m7_a():
        res = runs.run(m7_a_root, stop_after="assembly", feedback_rounds=0, budget=handoff_a, timeout_s=120)
        finish_order_a.append("m7")
        return res

    with ThreadPoolExecutor(2) as callers:
        fa = callers.submit(run_m1_a)
        assert m1_holding.wait(15.0)
        assert handoff_a.snapshot().cpus >= 1
        fb = callers.submit(run_m7_a)
        sleep(0.02)
        m1_release.set()
        fa.result(timeout=60)
        res_a = fb.result(timeout=120)
    assert list(res_a["assembly"]) == contigs
    assert finish_order_a == ["m1", "m7"]
    final_a = handoff_a.snapshot()
    assert (final_a.cpus, final_a.reserved_bytes, final_a.active_bytes, handoff_a.scratch_bytes) == (0, 0, 0, 0)

    # Order B: M7 finishes FIRST while M1 is gated on remaining cores -> M7 releases cores to M1 + M4!
    handoff_b = NodeBudget(4, 2048 * MIB, resident_bytes=0)
    m4_b_root = tmp_path / "handoff_b_m4"
    m7_b_root = tmp_path / "handoff_b_m7"
    runs.run(frozen_pkg, output=m4_b_root, stop_after="evidence", budget=prep_budget)
    runs.run(frozen_pkg, output=m7_b_root, stop_after="discovery", outlier_rate=0.001, budget=prep_budget)
    m1_b_ready, m7_b_done = Event(), Event()
    finish_order_b: list[str] = []

    def m1_emit_after_m7(name, obs, truth):
        if not m1_b_ready.is_set():
            m1_b_ready.set()
            assert m7_b_done.wait(60.0)

    def run_m7_b():
        res = runs.run(
            m7_b_root, stop_after="assembly", contigs=["c0"], feedback_rounds=0, budget=handoff_b, timeout_s=120,
        )
        finish_order_b.append("m7")
        m7_b_done.set()
        return res

    def run_m1_b():
        # Cap at 2 CPUs while gated inside emit so M7 always has 2 free cores to finish first.
        n_drawn = drawing.draw_contigs(plan, emit=m1_emit_after_m7, cpus=2, budget=handoff_b, timeout_s=120)
        finish_order_b.append("m1")
        return n_drawn

    with ThreadPoolExecutor(3) as callers:
        f_m1 = callers.submit(run_m1_b)
        assert m1_b_ready.wait(15.0)
        f_m7 = callers.submit(run_m7_b)
        f_m4 = callers.submit(quality_stage.quality, m4_b_root, budget=handoff_b, timeout_s=120)
        res_b = f_m7.result(timeout=120)
        assert f_m1.result(timeout=120) == len(contigs)
        out_m4_b = f_m4.result(timeout=120)
    assert list(res_b["assembly"]) == ["c0"]
    assert list(out_m4_b["contigs"]) == contigs
    assert finish_order_b == ["m7", "m1"]
    final_b = handoff_b.snapshot()
    assert (final_b.cpus, final_b.reserved_bytes, final_b.active_bytes, handoff_b.scratch_bytes) == (0, 0, 0, 0)
