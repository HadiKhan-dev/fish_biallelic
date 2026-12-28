"""Public run ceilings, numerical policy and pressure on real Linux processes."""

import os
import select
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from time import monotonic

import pytest

from haploom import resources
from haploom.resources import NodeBudget, parse_memory, resolve_cpus, resolve_memory

_MIB = 1 << 20


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("private", [True, False])
def test_visible_quotas_and_caps(tmp_path, monkeypatch, legacy, private):
    # A fractional parent binds even with an unlimited step. A private
    # namespace omits the host prefix from /proc/self/cgroup.
    root = tmp_path / "mounted subtree"
    job = root / "job"
    step = job / "step"
    step.mkdir(parents=True)
    mount = str(root).replace(" ", r"\040")
    member = "/job/step" if private else "/team/job/step"
    if legacy:
        group = f"5:cpuacct,cpu,memory:{member}"
        fs = "cgroup cgroup rw,cpuacct,cpu,memory"
        (job / "cpu.cfs_quota_us").write_text("125001")
        (job / "cpu.cfs_period_us").write_text("25000")
        (step / "cpu.cfs_quota_us").write_text("-1")
        (step / "cpu.cfs_period_us").write_text("25000")
        cap = "memory.limit_in_bytes"
    else:
        group = f"0::{member}"
        fs = "cgroup2 cgroup2 rw"
        (job / "cpu.max").write_text("125001 25000")
        (step / "cpu.max").write_text("max 100000")
        cap = "memory.max"
    (job / cap).write_text(str(128 * _MIB))
    (step / cap).write_text(str(96 * _MIB))
    (step / "cgroup.procs").write_text(str(os.getpid()))
    mounts = f"1 2 0:1 /team {mount} rw - {fs}"
    read = Path.read_text

    def proc(path, *args, **kwargs):
        if str(path) == "/proc/self/cgroup":
            return group
        if str(path) == "/proc/self/mountinfo":
            return mounts
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", proc)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(10)))
    assert resolve_cpus() == resolve_cpus("auto") == 6
    assert resolve_cpus(10) == 10  # Explicit inside affinity may be throttled.
    assert resolve_memory() == resolve_memory("1 GiB") == 96 * _MIB
    assert resolve_memory("2.5MB") == 5 * _MIB // 2
    assert resolve_memory(3 * _MIB) == 3 * _MIB
    (job / cap).write_text(str(64 * _MIB))
    assert resolve_memory("auto") == 64 * _MIB
    if private:
        (step / "cgroup.procs").write_text("0")
        assert resolve_cpus() == 10  # Unrelated private subtree.
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {19})
    assert resolve_cpus() == resolve_cpus(1) == 1
    with pytest.raises(ValueError, match="affinity"):
        resolve_cpus(2)


def test_no_visible_cgroup_uses_allocation_then_physical_ceiling(monkeypatch):
    read = Path.read_text

    def proc(path, *args, **kwargs):
        if str(path) == "/proc/self/cgroup":
            raise FileNotFoundError
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", proc)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "128")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "8")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "7")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    assert resolve_cpus() == 2
    assert resolve_memory() == 128 * _MIB
    monkeypatch.delenv("SLURM_MEM_PER_NODE")
    assert resolve_memory() == 56 * _MIB
    monkeypatch.delenv("SLURM_CPUS_ON_NODE")
    assert resolve_memory() == 24 * _MIB
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert resolve_memory() == 16 * _MIB
    monkeypatch.delenv("SLURM_MEM_PER_CPU")
    assert resolve_memory() == os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def test_parse_binary_sizes_without_rounding_up():
    assert parse_memory(" 1.1 KiB ") == 1126
    assert parse_memory("3k") == 3072
    assert parse_memory("1.125tB") == 9 << 37
    assert parse_memory("9007199254740993 B") == 9007199254740993
    for invalid in (True, 0, -1, "1.1KB/s", "0.1B", "1e3", 1.5):
        with pytest.raises(ValueError):
            resolve_memory(invalid)
        with pytest.raises(ValueError):
            resolve_cpus(invalid)


def test_live_child_pressure_blocks_admission_then_drains():
    # Lower than the ambient cgroup limit. A subprocess holds touched
    # private pages until stdin closes. The operating system owns cleanup.
    baseline = resources._tree_bytes()
    budget = NodeBudget(1, baseline + 32 * _MIB, resident_bytes=baseline + 4 * _MIB,
                        pending_bytes=4 * _MIB, monitor_processes=True)
    script = """
        import select, sys
        pages = bytearray(24 << 20)
        print("ready", flush=True)
        select.select([sys.stdin], [], [], 10)
    """
    with resources._workload(budget, 1, budget.capacity, 5) as client:
        child = subprocess.Popen([sys.executable, "-c", dedent(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            assert select.select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline() == b"ready\n"
            assert not client.take(16 * _MIB)
            assert budget.process_bytes > baseline + 18 * _MIB
            assert budget.snapshot().cpus == 0
        finally:
            child.stdin.close()
            child.stdout.close()
            assert child.wait(timeout=5) == 0
        deadline = monotonic() + client.timeout
        while not client.take(16 * _MIB):
            client.wait(deadline)
        client.release(16 * _MIB)
    assert budget.monitor_samples >= 2
    assert budget.snapshot().reserved_bytes == budget.resident_bytes


def test_single_thread_policy_inherited_by_a_forkserver_worker():
    code = """
        import multiprocessing as mp
        import os, sys
        from concurrent.futures import ProcessPoolExecutor
        from haploom.bootstrap import configure

        assert "numba" not in sys.modules and "numpy" not in sys.modules
        settings = configure()
        assert settings["OMP_WAIT_POLICY"] == "PASSIVE"
        assert all(os.environ[key] == "1" for key in
                   ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"))
        import numba, numpy
        from threadpoolctl import threadpool_info
        assert all(lib["num_threads"] == 1 for lib in threadpool_info())
        assert configure() == settings
        mp.set_forkserver_preload(["numpy", "numba"])
        with ProcessPoolExecutor(1, mp_context=mp.get_context("forkserver")) as pool:
            assert pool.submit(configure).result(timeout=15) == settings
            assert pool.submit(numba.get_num_threads).result(timeout=15) == 1
    """
    env = dict(os.environ, OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", NUMBA_NUM_THREADS="3")
    subprocess.run([sys.executable, "-c", dedent(code)], env=env, check=True, timeout=40)


def test_incompatible_numba_preload_rejected():
    code = """
        import numba
        from haploom.bootstrap import configure
        try:
            configure()
        except ValueError as error:
            assert "omp" in str(error)
        else:
            raise AssertionError("accepted preloaded workqueue")
    """
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMBA_NUM_THREADS="1", NUMBA_DISABLE_INTEL_SVML="1", NUMBA_THREADING_LAYER="workqueue")
    subprocess.run([sys.executable, "-c", dedent(code)], env=env, check=True, timeout=20)
