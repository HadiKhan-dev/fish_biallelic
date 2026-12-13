#!/usr/bin/env python3
"""Run the test suite on this node over every CPU of the affinity.

    python tests/run_suite.py [--fast] [--cores N] [pytest arguments]

1. Warm the per-host shared Numba kernel cache in parallel across all cores (`tests/support/kernel_cache.py`), so xdist
   workers load compiled machine code from disk instead of recompiling.
2. Build any missing shared simulated runs for this code version (`tests/support/runs.py`), concurrently by relative
   cost. Complete runs are reused, so an unchanged tree skips this step.
3. Run pytest with one xdist worker per core, each with one thread (OMP, BLAS and Numba set to 1; SVML off), recording
   per-test wall and CPU times and printing wall, CPU, core use and slowest tests.

The default runs the whole suite. --fast selects methods, platform, docs and traceability without building simulations.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAST_PATHS = ("tests/methods", "tests/platform", "tests/docs", "tests/test_traceability.py")
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))


def _build_one(name, cores, code, cancel=None):
    from support import runs

    started = time.time()
    try:
        path = runs.build(name, cores, code) if cancel is None else runs.build(name, cores, code, cancel=cancel)
    except BaseException as exc:
        if cancel is not None and not isinstance(exc, runs.BuildCancelled):
            cancel.cancel()
        raise
    return name, cores, started, time.time(), str(path)


def _build_batches(todo, cores, designs):
    """Partition the designs into feasible batches and distribute spare CPUs by build cost."""
    minimum = {name: 2 if designs[name].steps == "cores2" else 1 for name in todo}
    if max(minimum.values(), default=1) > cores:
        raise ValueError("The equivalence design that runs at two cores needs a grant of at least two cores.")
    remaining = sorted(todo, key=lambda name: -designs[name].cost)
    while remaining:
        batch, used = {}, 0
        for name in remaining:
            need = minimum[name]
            if used + need <= cores:
                batch[name] = need
                used += need
        remaining = [name for name in remaining if name not in batch]
        weighted = [name for name in batch if designs[name].steps != "cores2"]
        if weighted:
            extras = cores - used
            total = sum(designs[name].cost for name in weighted)
            shares = {name: extras * designs[name].cost / total for name in weighted}
            for name, share in shares.items():
                batch[name] += int(share)
            spare = cores - sum(batch.values())
            for name in sorted(weighted, key=lambda name: -(shares[name] % 1))[:spare]:
                batch[name] += 1
        yield batch


def build_runs(cores, names=None):
    """Build absent simulations within the granted CPU budget."""
    from support import designs, runs

    code = runs.code_digest()
    names = list(designs.DESIGNS) if names is None else list(names)
    todo = [name for name in names if not (runs.location(name, code) / "BUILT.json").exists()]
    rows = []
    if not todo:
        print(f"[suite] shared runs: all {len(names)} present for this code", flush=True)
        return rows
    print(f"[suite] building {len(todo)} shared runs on {cores} cores: {', '.join(todo)}", flush=True)
    for batch in _build_batches(todo, cores, designs.DESIGNS):
        errors = []
        cancelled = []
        scope = runs.CancelScope()
        # Each orchestration thread waits on one CLI subprocess, which owns its declared numerical team.
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            futures = {pool.submit(_build_one, name, share, code, scope): name for name, share in batch.items()}
            try:
                for future in as_completed(futures):
                    name = futures[future]
                    try:
                        built_name, share, begin, end, path = future.result()
                        rows.append((built_name, share, begin, end, path))
                        print(f"[suite] built {built_name} ({end - begin:.0f} s on {share} cores)", flush=True)
                    except CancelledError:
                        cancelled.append(name)
                        print(f"[suite] BUILD CANCELLED {name} (not started)", flush=True)
                    except runs.BuildCancelled as error:
                        cancelled.append(name)
                        print(f"[suite] BUILD CANCELLED {name}: {error}", flush=True)
                    except Exception as error:
                        errors.append(f"{name}: {error}")
                        print(f"[suite] BUILD FAILED {errors[-1]}", flush=True)
                        scope.cancel()
                        for pending in futures:
                            pending.cancel()
            except BaseException:
                scope.cancel()
                for pending in futures:
                    pending.cancel()
                raise
        if errors:
            raise SystemExit("shared run builds failed:\n" + "\n".join(errors))
        if cancelled:
            raise SystemExit("shared run builds cancelled:\n" + "\n".join(cancelled))
    start = min(row[2] for row in rows)
    for name, share, begin, end, path in rows:
        print(f"[suite]   {name:16s} {share:4d} cores  {begin - start:7.1f} -> {end - start:7.1f} s", flush=True)
    timeline = Path(rows[0][4]).parent / f"timeline-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.json"
    timeline.write_text(json.dumps([dict(name=r[0], cores=r[1], start=r[2], end=r[3], path=r[4]) for r in rows],
                                   indent=1))
    return rows


def _test_paths(arguments):
    """Recognize paths in the suite, including absolute paths and pytest node IDs."""
    for argument in arguments:
        if argument.startswith("-"):
            continue
        path = (ROOT / argument.split("::", 1)[0]).resolve()
        if path.is_relative_to(ROOT / "tests"):
            yield path.relative_to(ROOT / "tests")


def main(argv):
    parser = argparse.ArgumentParser(description="Run the test suite in parallel. Other arguments go to pytest.")
    affinity = len(os.sched_getaffinity(0))
    parser.add_argument("--cores", type=int, default=int(os.environ.get("NODEQ_CORES") or affinity))
    parser.add_argument("--fast", action="store_true",
                        help="run methods, platform, docs and traceability without building shared runs")
    parser.add_argument("--no-build", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--no-warm", action="store_true")
    parser.add_argument("--warm-only", action="store_true")
    parser.add_argument("--timing-dir", default=None)
    options, pytest_args = parser.parse_known_args(argv)
    paths = tuple(_test_paths(pytest_args))
    if not 1 <= options.cores <= affinity:
        parser.error(f"--cores must be between 1 and the CPU affinity ({affinity})")
    if options.warm_only and (options.no_warm or options.build_only):
        parser.error("--warm-only requires warm-up and cannot be combined with --build-only")
    if options.fast and (options.build_only or options.warm_only):
        parser.error("--fast runs tests and cannot be combined with --build-only or --warm-only")
    if options.fast and paths:
        parser.error("--fast selects the fast test paths. Use -k to filter them or pass test paths without --fast.")

    from support import kernel_cache, timing

    kernel_cache.apply_numerical_env()
    t_all = time.perf_counter()

    cache_dir = None
    if not options.no_warm:
        cache_dir, stats = kernel_cache.prepare(options.cores)
        print(
            f"[suite] kernel cache: {stats['cached']}/{stats['declared']} cached, "
            f"{stats['compiled']} compiled in {stats['seconds']:.1f} s "
            f"[{stats['cache_dir']}]",
            flush=True,
        )
    else:
        cache_dir = kernel_cache.cache_dir_for_host()

    if options.warm_only:
        return 0

    # Build only when the selection can include pipeline tests: no explicit paths (the whole suite) or a path under
    # tests/pipeline. A run of tests/methods/<page> never builds.
    wants_runs = not paths or any(not path.parts or path.parts[0] == "pipeline" for path in paths)
    collect_only = any(flag in pytest_args for flag in ("--collect-only", "--collectonly", "--co"))
    if options.build_only or (wants_runs and not options.fast and not options.no_build and not collect_only):
        build_runs(options.cores)
    if options.build_only:
        return 0

    keep_timing = options.timing_dir is not None
    timing_root = Path(options.timing_dir).resolve() if keep_timing else None
    if timing_root is not None:
        timing_root.mkdir(parents=True, exist_ok=True)
    timing_dir = Path(tempfile.mkdtemp(prefix="hr-suite-timing-", dir=timing_root))

    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT / "tests"), str(ROOT))),
               PYTHONDONTWRITEBYTECODE="1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[name] = "1"
    env["NUMBA_DISABLE_INTEL_SVML"] = "1"
    env["NUMBA_THREADING_LAYER"] = "omp"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    env["HR_SUITE_KERNEL_CACHE"] = str(cache_dir)
    env["NUMBA_CACHE_DIR"] = str(cache_dir)
    env["HR_SUITE_TIMING_DIR"] = str(timing_dir)

    selection = [*FAST_PATHS, *pytest_args] if options.fast else (pytest_args or ["tests"])
    command = [
        sys.executable, "-P", "-m", "pytest",
        "-c", str(ROOT / "tests/pytest.ini"),
        "--rootdir", str(ROOT),
        "-p", "support.timing",
        "-n", str(options.cores),
        *selection,
    ]
    t_pytest = time.perf_counter()
    code = subprocess.call(command, cwd=ROOT, env=env)
    pytest_wall = time.perf_counter() - t_pytest

    try:
        summary = timing.summarize(timing_dir, options.cores, pytest_wall)
        if keep_timing:
            (timing_dir / "summary.json").write_text(json.dumps(summary, indent=1))
            print(f"[suite] timing receipt: {timing_dir / 'summary.json'}", flush=True)
        print(
            f"[suite] pytest: {summary['tests']} tests in {pytest_wall:.1f} s on {options.cores} cores "
            f"(worker CPU {summary['worker_cpu_seconds']:.1f} s, test CPU {summary['test_cpu_seconds']:.1f} s, "
            f"core use {summary['core_use']:.2f}, >2s: {summary['over_2s']}, total {time.perf_counter() - t_all:.1f} s)",
            flush=True,
        )
        if summary["slowest"]:
            print("[suite] slowest tests:", flush=True)
            for nodeid, w, c in summary["slowest"][:10]:
                print(f"[suite]   {w:6.2f}s (cpu {c:5.2f}s)  {nodeid}", flush=True)
    finally:
        if not keep_timing:
            shutil.rmtree(timing_dir, ignore_errors=True)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
