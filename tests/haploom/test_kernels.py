"""Production signatures, cold compilation, sharing and interrupted-cache recovery."""

import fcntl
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from haploom import kernels
from haploom.resources import NodeBudget


def _budget(width=2):
    return NodeBudget(min(width, len(os.sched_getaffinity(0))), 9 << 30, resident_bytes=512 << 20)


def _fresh(directory, *names, width=2, **environment):
    # An already resident dispatcher is not evidence of a worker cache hit.
    command = """
import json, sys
from haploom.bootstrap import configure
configure()
from haploom.kernels import prepare
from haploom.resources import NodeBudget
node = NodeBudget(int(sys.argv[1]), 2 << 30, resident_bytes=512 << 20)
print(json.dumps(prepare(sys.argv[2:], node)))
"""
    process = subprocess.run(
        [sys.executable, "-c", command, str(_budget(width).cpus), *names],
        env=os.environ | dict(NUMBA_CACHE_DIR=str(directory)) | environment,
        capture_output=True, text=True, timeout=90,
    )
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)


def _fork_layout():
    from haploom import variants

    kernel = variants._normalize
    return "haploom._forkserver" in sys.modules, len(kernel.signatures), sum(kernel.stats.cache_misses.values())


def test_shared_worker_startup_does_not_require_an_available_cache(tmp_path):
    # Use a new interpreter per forkserver. A formatting-only worker
    # must start even when it cannot share an existing native object.
    command = """
import json, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from haploom.bootstrap import configure
configure()
from tests.haploom.test_kernels import _fork_layout
with ProcessPoolExecutor(1, mp_context=mp.get_context('forkserver')) as pool:
    print(json.dumps(pool.submit(_fork_layout).result(timeout=25)))
"""

    def probe():
        out = subprocess.run([sys.executable, "-c", command], capture_output=True, check=True, text=True,
                             timeout=40, env=os.environ | dict(NUMBA_CACHE_DIR=str(tmp_path)))
        return json.loads(out.stdout)

    folder = Path(_fresh(tmp_path, "variants", width=1)["directory"])
    assert probe() == [True, 1, 0]
    with (folder / ".in-use").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        assert probe() == [True, 0, 0]
    broken = next(folder.glob("*/variants.*.nbc"))
    broken.write_bytes(b"")
    assert probe() == [True, 0, 0]
    assert broken.stat().st_size == 0
    assert _fresh(tmp_path, "variants", width=1)["compiled"] == 1


def test_manifest_and_real_worker_cache_under_changed_grant(tmp_path):
    first = _fresh(tmp_path, "variants", "project", "variants")
    assert first["compiled"] == 2 and first["hits"] == 0
    assert first["cpu_s"] > 0 and first["wall_s"] > 0
    if _budget().cpus > 1:
        assert first["workers"] == 2
    selected, times = kernels.requests_from_manifest(first | {"numba_version": "other-version"})
    assert set(selected) == set(times) == {"variants", "project"}
    assert all(seconds > 0 for seconds in times.values())
    with pytest.raises(ValueError, match="format"):
        kernels.requests_from_manifest(first | {"format": 2})
    with pytest.raises(ValueError, match="incompatible"):
        kernels.requests_from_manifest(first | {"overloads": [first["overloads"][0] | {"signature": "()"}]})
    files = {p: p.stat().st_mtime_ns for p in Path(first["directory"]).glob("*/*.nb[ic]")}
    assert len(files) == 4
    second = _fresh(tmp_path, "variants", "project", width=1)
    assert second["key"] == first["key"]
    assert second["compiled"] == second["workers"] == 0 and second["hits"] == 2
    assert files == {p: p.stat().st_mtime_ns for p in files}

    # A partial object and then a partial index both leave its peer reusable.
    for suffix in ("nbc", "nbi"):
        broken = next(p for p in files if p.name.startswith("variants.") and p.suffix == "." + suffix)
        broken.write_bytes(b"")
        repaired = _fresh(tmp_path, "variants", "project")
        assert [r["task"] for r in repaired["overloads"] if r["compiled"]] == ["variants"]
        assert broken.stat().st_size > 0
    assert _fresh(tmp_path, "variants", "project")["hits"] == 2


def test_changed_target_has_an_independent_cache(tmp_path, monkeypatch):
    native = _fresh(tmp_path, "variants")
    other = _fresh(tmp_path, "variants", NUMBA_CPU_NAME="generic", NUMBA_CPU_FEATURES="")
    if native["target"] == other["target"]:
        pytest.skip("this host is already using the generic target")
    assert other["compiled"] == 1 and native["key"] != other["key"]
    assert _fresh(tmp_path, "variants")["hits"] == 1

    # Only our own temporary cache is used. Preserve active or unrelated generations.
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    foreign = tmp_path / "haploom" / ("e" * 64)
    foreign.mkdir()
    with (Path(other["directory"]) / ".in-use").open("rb") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        assert other["key"] not in kernels.prune_cache()
        assert Path(other["directory"]).is_dir()
    assert other["key"] in kernels.prune_cache()
    assert foreign.is_dir()


def test_report_worker_cold_build_and_reuse(tmp_path):
    first = _fresh(tmp_path, "observation-report")
    assert first["compiled"] == 1 and first["hits"] == 0
    second = _fresh(tmp_path, "observation-report", width=1)
    assert second["key"] == first["key"]
    assert second["hits"] == 1 and second["compiled"] == 0
    assert second["overloads"][0]["module"] == "haploom.observation_report"


def test_competing_builders_share_one_publication(tmp_path):
    # A standalone process compiles just one signature directly with one slot.
    if _budget().cpus < 2:
        pytest.skip("needs two independent interpreters")
    with ThreadPoolExecutor(2) as team:
        calls = [team.submit(_fresh, tmp_path, "variants") for _ in range(2)]
        results = [f.result(timeout=95) for f in calls]
    assert sorted(row["compiled"] for row in results) == [0, 1]
    assert results[0]["directory"] == results[1]["directory"]


def test_complete_resume_and_invalid_work_spend_no_grant(tmp_path, monkeypatch):
    directory = tmp_path / "unused"
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(directory))
    node = _budget()
    assert kernels.prepare((), node)["overloads"] == []
    with pytest.raises(ValueError, match="unknown kernel"):
        kernels.prepare(("not-a-task",), node)
    assert not directory.exists()
    assert node.snapshot().cpus == 0
    assert node.snapshot().reserved_bytes == node.resident_bytes


def test_native_consumers_cover_declared_layouts_without_first_use_misses(tmp_path):
    from haploom import (
        ancestry,
        descent,
        extra_reads,
        genealogy,
        genetic_map,
        long_reads,
        paired_reads,
        sites,
        variants,
    )
    from haploom.experiment import Experiment

    design = dict(
        seed=570, cohorts=[5, 8], genome=dict(contigs=["x"], length_bp=100_000),
        sites=dict(count=200, profile="cascade", spurious_fraction=.1),
        source=dict(kind="coalescent", populations=dict(base=dict(size=15))),
        stocks=dict(stock=dict(population="base", founders=4, size=4, generations=0)),
        founders=dict(stock=3), structure=dict(enabled=True, collapsed_fraction=.2, collapsed_mean_bp=500.),
        reads=dict(read_length_bp=150, exogenous_read_share=.1, exogenous_window_fraction=.8),
        cohort_libraries={2: [dict(depth=4, read_length_bp=0, long_read_mean_bp=1000.,
                                   foreign_read_share=.1, reference_bias=.05, reference_bias_window_bp=100)]},
    )
    plan = Experiment(design)
    assert not kernels.simulation_tasks(plan, [])
    node = _budget(13)
    names = (*kernels.simulation_tasks(plan), "painting", "variants", "map")
    report = kernels.prepare(names, node)
    count = len(names)
    assert report["hits"] + report["compiled"] == count
    replay = kernels.prepare((), node, cpus=1, manifest=json.loads(json.dumps(report)))
    assert replay["hits"] == count and replay["compiled"] == 0
    declared = {row["task"]: row["signature"] for row in replay["overloads"]}
    dispatchers = dict(
        trees=genealogy._kernel(), project=descent._projector(), mask=sites._kernels()[0], race=sites._kernels()[1],
        locations=sites._kernels()[2], overlay=sites._kernels()[3],
        paired=paired_reads._kernel(), long=long_reads._kernel(),
        prefix=long_reads._prefix_kernel(), external=extra_reads._kernels()[0], collapsed=extra_reads._kernels()[1],
        variants=variants._normalize, map=genetic_map._kernel(), painting=ancestry._kernel())
    assert declared.keys() == dispatchers.keys()
    before = {key: sum(d.stats.cache_misses.values()) for key, d in dispatchers.items()}
    obs, truth = plan.draw("x", cpus=1, budget=node)
    assert truth.alleles.shape == obs.ad.shape
    path, curve = tmp_path / "test.bcf", tmp_path / "test.map"
    curve.write_text("x a 0 1\nx b 1 100000\n")
    variants.write_variants(path, obs)
    working = genetic_map.load_map(curve, fallback_cm_per_mb=0.)
    block, = variants.read_variants(path, genetic_map=working)
    np.testing.assert_array_equal(obs.ad, block.ad)
    panel = np.tile(np.array([[0], [1]]), (1, len(block.positions_bp)))
    log_likelihoods = np.zeros((*block.ad.shape[:2], 3))
    painted = ancestry.paint(panel, block.intervals_morgans, log_likelihoods, [1, 1], 1.)
    # Normalization under flat observations allows rounding noise in the recursion.
    np.testing.assert_allclose(painted.log_likelihood, 0., atol=1e-9, rtol=1e-9)
    for key, kernel in dispatchers.items():
        assert declared[key] in map(str, kernel.signatures)
        assert sum(kernel.stats.cache_misses.values()) == before[key], key
    assert not node.snapshot().cpus


def _indexed_worker_check():
    from haploom import staging, variants

    _, [(packet, dropped, through)] = staging._fetch("chr1", 1, 1000)
    assert through == 1000
    kernel = variants._text_ad
    return (packet.sites, dropped, sum(kernel.stats.cache_hits.values()), sum(kernel.stats.cache_misses.values()),
            tuple(map(str, kernel.signatures)))


def test_indexed_text_layout_is_ready_before_decoder_use(tmp_path, monkeypatch):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from pysam import bcftools, tabix_compress

    from haploom import staging, variants
    from haploom.genetic_map import load_map
    from haploom.resources import _workers, _workload

    source = Path(__file__).resolve().parents[2] / "docs/examples/observed.vcf"
    path = str(tmp_path / "observed.vcf.gz")
    tabix_compress(str(source), path)
    bcftools.index("--csi", path)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "fresh"))
    tasks = kernels.variant_tasks(path)
    assert tasks == ["variants", "variants-text"]
    assert kernels.variant_tasks(mapped=True) == ["variants", "map"]
    report = kernels.prepare(tasks, _budget(2))
    dispatcher = variants._text_ad
    before = sum(dispatcher.stats.cache_misses.values())
    counts = [block.ad for block in variants.read_variants(path, genetic_map=load_map(None, fallback_cm_per_mb=5),
                                                            indexed=True)]
    assert sum(block.shape[1] for block in counts) == 6
    # On cold preparation the forkserver workers own the first build.
    # The calling interpreter may have no resident signature until use.
    assert sum(dispatcher.stats.cache_misses.values()) == before
    signature = next(row["signature"] for row in report["overloads"] if row["task"] == "variants-text")
    assert signature in map(str, dispatcher.signatures)
    node = _budget(1)
    args = (path, load_map(None, fallback_cm_per_mb=5), 64, 0, os.sched_getaffinity(0), tasks, report["directory"])
    with _workload(node, 1, node.capacity, 30) as client, client.setup():
        pool = ProcessPoolExecutor(1, mp_context=mp.get_context("forkserver"),
                                   initializer=staging._start, initargs=args)
        with _workers(client, pool):
            n, dropped, hits, misses, layouts = pool.submit(_indexed_worker_check).result(timeout=25)
    assert n == 4 and dropped == (1, 1, 2)
    assert hits and not misses and signature in layouts


def test_blocked_kernel_does_not_prevent_publication_or_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    node = _budget()
    # The scratch allowance cannot hold a second interpreter. The caller
    # has already reserved its own Python, Numba and LLVM runtime.
    ready = kernels.prepare("variants", node, memory_bytes=4096)
    directory = Path(ready["directory"])
    lock = next(directory.glob("*/variants.*.nbi.lock"))
    with lock.open("r+b") as claimed:
        fcntl.flock(claimed, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError, match="variants"):
            kernels.prepare(("variants", "project"), node, memory_bytes=4096, timeout_s=.1)
        other = kernels.prepare("project", node)
        assert other["hits"] == 1
    assert kernels.prepare(("project", "variants"), node)["hits"] == 2
    assert not node.snapshot().cpus
    assert node.snapshot().reserved_bytes == node.resident_bytes


def test_finishing_a_cold_compile_rechecks_a_peers_cache_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    node = _budget(1)
    ready = kernels.prepare("variants", node)
    lock = next(Path(ready["directory"]).glob("*/variants.*.nbi.lock"))
    build, clock = kernels._build, kernels.monotonic
    with lock.open("r+b") as claimed:
        fcntl.flock(claimed, fcntl.LOCK_EX)

        def compile_in_parallel(*args):
            # The peer finishes while this caller is compiling its own
            # task. Charge the elapsed build time without a real delay.
            for row in build(*args):
                assert row["task"] == "project"
                fcntl.flock(claimed, fcntl.LOCK_UN)
                monkeypatch.setattr(kernels, "monotonic", lambda: clock()+30.)
                yield row

        monkeypatch.setattr(kernels, "_build", compile_in_parallel)
        report = kernels.prepare(("variants", "project"), node, timeout_s=10)
    assert report["hits"] == report["compiled"] == 1
    assert not node.snapshot().cpus


def test_threaded_layouts_accept_actual_inputs_without_compiling(tmp_path):
    from haploom import ancestry, genetic_map, scoring

    node = _budget(6)
    if node.cpus < 2:
        pytest.skip("needs two CPUs for the explicit threaded calls")
    # Independent calls use Python worker threads and the same GIL-free
    # kernels, including when the Numba internal team has one member.
    tasks = ("painting", "scoring", "map")
    report = kernels.prepare(tasks, node)
    assert report["hits"] + report["compiled"] == len(tasks)
    functions = (ancestry._kernel(), scoring._kernel(), genetic_map._kernel())
    before = [sum(f.stats.cache_misses.values()) for f in functions]
    curve = tmp_path / "curve.map"
    curve.write_text("x a 0 1\nx b 1 100000\n")
    working = genetic_map.load_map(curve, fallback_cm_per_mb=0.)
    panel = np.array([[0] * 24, [1] * 24])
    data = np.log(np.broadcast_to([.7, .2, .1], (3, 24, 3)))
    truth = np.tile(np.array([0, 1]), (3, 24, 1))
    outputs = []
    for threads in (2, 1):
        gaps = working.project("x", np.arange(1, 16385), threads=threads).intervals_morgans
        result = ancestry.paint(panel, gaps[:23], data, [1, 2], 1., threads=threads)
        scores = scoring.score_diploids(truth, truth, result.genotype_probability,
                                        np.ones((3, 24), bool), np.zeros((3, 23), bool), threads=threads)
        assert scores.called_genotypes == 72 and scores.genotype_errors == scores.switches == 0
        outputs.append((gaps, result.genotype_probability, scores.genotype_brier_sum))
    # Well below any reportable change in probability, including three summed scores.
    for left, right in zip(*outputs, strict=True):
        np.testing.assert_allclose(left, right, atol=1e-10, rtol=1e-9)
    assert [sum(f.stats.cache_misses.values()) for f in functions] == before


def _control():
    return dict(
        seed=400, contig="x", positions_bp=list(range(1, 10)), intervals_morgans=[.01] * 8, error_rate=.01,
        founders={"A": [[0, 1]] * 9, "B": [[1, 0]] * 9}, offspring=[("C", "A", "B")],
        observed=[("C", "child", 5), ("A", "parent", [dict(read_bp=2, fragment_bp=6, depth=4)])])


def _trace_worker(obs):
    from haploom import descent, long_reads, molecules, simulation

    # Inspect actual calls inside each fresh process, including any unexpected
    # dispatch in the unprepared default cache.
    functions = dict(zip(("inheritance", "chances", "channels",
                          "molecule-sweep", "molecule-channels", "project", "long"),
                         (*simulation._kernels(), *molecules._kernels(), descent._projector(),
                          long_reads._kernel()), strict=True))
    used = {}
    for name, function in functions.items():
        if function.signatures:
            stats = function.stats
            used[name] = Path(stats.cache_path).parent, sum(stats.cache_hits.values()), sum(stats.cache_misses.values())
    return os.getpid(), used, obs.ad


def _retain_result(result, truth):
    return *result, truth.alleles


@pytest.mark.parametrize("native", [False, True], ids=["explicit", "resampled"])
def test_replicate_workers_hit_the_prepared_layouts(tmp_path, monkeypatch, native):
    from haploom.experiment import Experiment
    from haploom.replicates import run_replicates
    from haploom.simulation import simulate_cross

    node = _budget()
    if node.cpus < 2:
        pytest.skip("need two forkserver workers")
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    if native:
        np.savez(tmp_path / "x.npz", positions=np.arange(1, 10),
                 alleles=np.tile(np.array([[0], [1], [1], [0]], np.int8), (1, 9)))
        options = dict(seed=400, cohorts=[3, 3], observed_fraction=.5, source=dict(kind="file", file=tmp_path),
                       cohort_libraries={1: [dict(depth=3, long_read_mean_bp=1000.)]})
        # ID 2 observes only cohort 2. Both ID 0 and ID 1 also need cohort 1.
        design = Experiment(options, contigs=("x",), replicate=2)
        assert kernels.simulation_tasks(design) == ("project",)
        expected = {"project", "long"}
        assert set(kernels.simulation_tasks(design, replicates=True)) == expected
    else:
        design = _control()
        expected = {"inheritance", "chances", "channels", "molecule-sweep", "molecule-channels"}
        assert set(kernels.control_tasks(design)) == expected
    # Force interpreter reuse as well as a cold launch of both workers.
    ids = [0, 1, 0, 1]
    rows = []
    total = run_replicates(design, ids, analyze=_trace_worker, score=_retain_result,
                           emit=lambda i, result: rows.append((i, result)), cpus=2, budget=node,
                           memory_bytes=1 << 30, worker_bytes=384 << 20, timeout_s=60)
    assert total == len(rows) == len(ids)
    assert sorted(i for i, _ in rows) == sorted(ids)
    directory = tmp_path / "haploom" / kernels._identity()["key"]
    workers = set()
    for i, result in rows:
        pid, used, ad, alleles = result["x"] if native else result
        workers.add(pid)
        assert used.keys() == expected
        assert all(path == directory and hits and not misses for path, hits, misses in used.values())
        if native:
            obs, truth = Experiment(options, contigs=("x",), replicate=i).draw("x")
        else:
            obs, truth = simulate_cross(**design, replicate=i)
        np.testing.assert_array_equal(obs.ad, ad)
        np.testing.assert_array_equal(truth.alleles, alleles)
    assert len(workers) == 2 and os.getpid() not in workers
    assert node.snapshot().reserved_bytes == node.resident_bytes and not node.snapshot().cpus


def test_control_tasks_match_small_zero_cohort_and_threaded_paths():
    import numba

    from haploom import molecules, simulation

    design = _control()
    assert not kernels.control_tasks(design | dict(positions_bp=[1, 2], intervals_morgans=[0.]))
    assert kernels.control_tasks(design | dict(observed=[("C", "child", 0)])) == ("inheritance",)
    cohorts = {k: v for k, v in design.items() if k not in ("observed", "offspring")}
    cohorts["cohorts"] = dict(sizes=[3, 4], depths=[None, [dict(read_bp=10, depth=2)]])
    assert set(kernels.control_tasks(cohorts)) == {
        "inheritance", "molecule-sweep", "molecule-channels"}
    node = _budget(6)
    if node.cpus < 2 or numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("needs two numerical threads for the explicit threaded calls")
    design["offspring"].extend([("D", "A", "B"), ("E", "C", "D")])
    tasks = kernels.control_tasks(design)
    assert tasks.count("inheritance") == 1
    kernels.prepare(tasks, node)
    functions = (*simulation._kernels(), *molecules._kernels())
    before = [sum(d.stats.cache_misses.values()) for d in functions]
    solo, original = simulation.simulate_cross(**design, replicate=5, threads=1)
    parallel, replay = simulation.simulate_cross(**design, replicate=5, threads=2)
    np.testing.assert_array_equal(solo.ad, parallel.ad)
    np.testing.assert_array_equal(original.alleles, replay.alleles)
    np.testing.assert_array_equal(original.origins, replay.origins)
    assert all(d.signatures for d in functions)
    assert [sum(d.stats.cache_misses.values()) for d in functions] == before


def test_standalone_signatures_cover_serial_and_parallel_inputs():
    from importlib import import_module

    import numba

    from haploom import continuity, parents

    transmission = import_module("haploom.transmission")
    node = _budget(6)
    if node.cpus < 2 or numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("needs two numerical threads for the explicit threaded calls")
    names = ("parents", "transmission", "continuity")
    kernels.prepare(names, node)
    functions = (parents._kernel(), transmission._kernel(), continuity._kernel())
    before = [sum(d.stats.cache_misses.values()) for d in functions]
    results = []
    for threads in (1, 2):
        parent = parents.parent_support([[0., -1.], [-1., -2.]], np.ones((20, 2)), [1, 2], [1, 2, 1], 0,
                                        threads=threads)
        inheritance = transmission.transmission([[[0] * 9, [1] * 9]], [.01] * 8,
                                                np.ones((2, 9, 2)), [1], threads=threads)
        scores = continuity.path_log_likelihood([np.zeros((4, 2, 2))] * 2, [[0, 0], [1, 1]], [.1], threads=threads)
        results.append((parent.presence_probability, inheritance.change_probability, scores))
    # Rounding far smaller than a probability decision or a log score change.
    for solo, team in zip(*results, strict=True):
        np.testing.assert_allclose(solo, team, rtol=1e-9, atol=1e-10)
    assert all(d.signatures for d in functions)
    assert [sum(d.stats.cache_misses.values()) for d in functions] == before


@pytest.mark.parametrize("occupied", [2, 3])
def test_compiler_returns_unused_slots_and_retries_parallelism(tmp_path, monkeypatch, occupied):
    from haploom.resources import _workload

    node = _budget(4)
    if node.cpus < 4:
        pytest.skip("four CPU handoff fixture")
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    names = ("variants", "project", "channels")
    directory = tmp_path / "haploom" / kernels._identity()["key"]
    dispatchers = kernels._bind(directory, names)
    with (_workload(node, 4, node.capacity, 60) as peer,
          _workload(node, 4, node.capacity, 60) as compiler):
        for _ in range(occupied):
            assert peer.take()
        builds = kernels._build(names, dispatchers, directory, compiler)
        first = next(builds)
        assert not compiler.waiting and compiler.demand is None
        if occupied == 3:
            assert first["pid"] == os.getpid()
            peer.release(0)
        else:
            assert compiler.cpus == 2 and first["pid"] != os.getpid()
        tail = list(builds)
        assert len(tail) == 2 and all(row["pid"] != os.getpid() for row in tail)
        assert not compiler.cpus and not compiler.held
        assert peer.take()
        for _ in range(3):
            peer.release(0)
    assert not node.snapshot().cpus
