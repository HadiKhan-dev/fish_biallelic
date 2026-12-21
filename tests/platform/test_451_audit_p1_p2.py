"""Regression tests for the v4.51 Fresh-Eyes Codebase Audit items P1-01..P1-16 and P2-01..P2-09."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, astuple, dataclass, fields, replace
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from haplotype_reconstruction.contracts import pair_sharing as pair_sharing_mod
from haplotype_reconstruction.contracts import payload as payload_mod
from haplotype_reconstruction.contracts.contigs import AnalysisContigs
from haplotype_reconstruction.contracts.painting import (
    ComponentPainting,
    PaintingBins,
    PaintingStates,
    PaintingTransitions,
    TrackStatus,
)
from haplotype_reconstruction.contracts.pedigree import ParentEligibility
from haplotype_reconstruction.contracts.roles import freeze_record_arrays, freeze_value, record_field
from haplotype_reconstruction.core import numerics, positions as positions_mod
from haplotype_reconstruction.core.errors import InvariantError, SettingsError
from haplotype_reconstruction.engine import memory as memory_mod
from haplotype_reconstruction.engine import records as records_mod
from haplotype_reconstruction.engine import runtime as runtime_mod
from haplotype_reconstruction.engine import workers as workers_mod
from haplotype_reconstruction.interface import api, copy_run, reuse
from haplotype_reconstruction.interface import run as interface_run
from haplotype_reconstruction.interface.settings.load import load_settings, write_settings
from haplotype_reconstruction.outputs.export import formatting as formatting_mod
from haplotype_reconstruction.outputs.reports import painting as painting_report_mod
from haplotype_reconstruction.results import read_sharing as read_sharing_mod
from haplotype_reconstruction.results.paths import RunPaths
from haplotype_reconstruction.stages import configure, copying as stage_copying
from haplotype_reconstruction.stages.analysis import output_directory
from haplotype_reconstruction.stages.inputs import simulation as sim_inputs_mod
from haplotype_reconstruction.store import copying as store_copying, slices
from haplotype_reconstruction.store.container import CheckpointFile, RecordInfo
from haplotype_reconstruction.store.store import CheckpointStore

if TYPE_CHECKING:
    from haplotype_reconstruction.contracts.panels import FounderPanel


# ---------------------------------------------------------------------------
# P1-04: engine/runtime.py memory_pressure mountinfo, cgroupns=private & SLURM_MEM_PER_CPU
# ---------------------------------------------------------------------------


def test_p1_04_memory_pressure_uses_mountinfo_subtree_and_cgroupns_private(tmp_path, monkeypatch):
    # 1. Subtree cgroup v2 mount (root != "/") resolved via mountinfo.
    mnt = tmp_path / "cg2_mount"
    job_dir = mnt / "job_42"
    step_dir = job_dir / "step_0"
    step_dir.mkdir(parents=True)
    (job_dir / "memory.max").write_text(str(8 << 30))
    (job_dir / "memory.current").write_text(str(3 << 30))
    (job_dir / "memory.stat").write_text("inactive_file 1073741824\n")
    (step_dir / "memory.max").write_text("max\n")
    (step_dir / "memory.current").write_text(str(1 << 30))

    real_read_text = Path.read_text

    def fake_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        s = str(self)
        if s == "/proc/meminfo":
            return f"MemTotal: {64 << 20} kB\nMemAvailable: {32 << 20} kB\n"
        if s == "/proc/self/cgroup":
            return "0::/slurm/uid_1000/job_42/step_0\n"
        if s == "/proc/self/mountinfo":
            return f"31 20 0:28 /slurm/uid_1000 {mnt} rw,nosuid - cgroup2 cgroup2 rw\n"
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    got = runtime_mod.memory_pressure()
    assert got == (2 << 30, 8 << 30, 6 << 30)

    # 2. Private cgroup namespace (CLONE_NEWCGROUP): /proc/self/cgroup reports "/" while mountinfo has subtree root.
    ns_mnt = tmp_path / "cg2_private"
    ns_mnt.mkdir()
    (ns_mnt / "cgroup.procs").write_text(f"{os.getpid()}\n")
    (ns_mnt / "memory.max").write_text(str(4 << 30))
    (ns_mnt / "memory.current").write_text(str(1 << 30))

    def fake_read_text_private(self: Path, *args: Any, **kwargs: Any) -> str:
        s = str(self)
        if s == "/proc/meminfo":
            return f"MemTotal: {64 << 20} kB\nMemAvailable: {32 << 20} kB\n"
        if s == "/proc/self/cgroup":
            return "0::/\n"
        if s == "/proc/self/mountinfo":
            return f"31 20 0:28 /host/subtree {ns_mnt} rw - cgroup2 cgroup2 rw\n"
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text_private)
    got_priv = runtime_mod.memory_pressure()
    assert got_priv == (1 << 30, 4 << 30, 3 << 30)


def test_p1_04_memory_pressure_honors_slurm_mem_per_cpu(monkeypatch):
    real_read_text = Path.read_text

    def fake_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        s = str(self)
        if s == "/proc/meminfo":
            return f"MemTotal: {256 << 20} kB\nMemAvailable: {200 << 20} kB\n"
        if s == "/proc/self/cgroup":
            raise OSError("unavailable")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    monkeypatch.setattr(runtime_mod, "_process_tree_rss_bytes", lambda root=None: 512 << 20)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "0")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "2048")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "4")
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    got = runtime_mod.memory_pressure()
    # 2048 MiB * 4 CPUs = 8 GiB; used = 512 MiB; available = 7.5 GiB.
    assert got == (512 << 20, 8 << 30, (8 << 30) - (512 << 20))

    # Fallback to affinity_cpus when SLURM_CPUS_* unset.
    monkeypatch.delenv("SLURM_MEM_PER_NODE", raising=False)
    monkeypatch.delenv("SLURM_CPUS_ON_NODE", raising=False)
    monkeypatch.setattr(runtime_mod, "affinity_cpus", lambda: 3)
    got_aff = runtime_mod.memory_pressure()
    assert got_aff == (512 << 20, 6 << 30, (6 << 30) - (512 << 20))


# ---------------------------------------------------------------------------
# P1-02: contracts/pair_sharing.py single-pass parallel kernel parity
# ---------------------------------------------------------------------------


def _reference_pair_lengths(status: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n_samples, _, n_bins = labels.shape
    out = np.zeros((n_samples * (n_samples - 1) // 2, 6), dtype=np.float64)
    cat = np.maximum(pair_sharing_mod.TRACK_CATEGORY[status[:, 0]], pair_sharing_mod.TRACK_CATEGORY[status[:, 1]])
    low = np.minimum(labels[:, 0], labels[:, 1])
    high = np.maximum(labels[:, 0], labels[:, 1])
    p = 0
    for i in range(n_samples - 1):
        for j in range(i + 1, n_samples):
            for b in range(n_bins):
                pc = max(int(cat[i, b]), int(cat[j, b]))
                if pc == 0:
                    s = int(low[i, b] == low[j, b]) + int(high[i, b] == high[j, b])
                    c = int(high[i, b] == low[j, b]) + int(low[i, b] == high[j, b])
                    out[p, max(s, c)] += float(weights[b])
                else:
                    out[p, 2 + pc] += float(weights[b])
            p += 1
    return out


@pytest.mark.parametrize("budget", [64, 512, 1 << 20])
def test_p1_02_component_pair_lengths_kernel_matches_reference(monkeypatch, budget: int):
    rng = np.random.default_rng(45102)
    n_samples, n_bins = 15, 73
    status = rng.integers(0, len(TrackStatus), size=(n_samples, 2, n_bins), dtype=np.uint8)
    labels = rng.integers(0, 6, size=(n_samples, 2, n_bins), dtype=np.int32)
    weights = rng.uniform(0.001, 0.05, size=n_bins).astype(np.float64)
    expected = _reference_pair_lengths(status, labels, weights)

    monkeypatch.setattr(pair_sharing_mod, "_PAIR_WORKSPACE_BYTES", budget)
    comp = SimpleNamespace(status=status, labels=labels)
    got = np.zeros_like(expected)
    pair_sharing_mod.component_pair_lengths(comp, weights, got)  # type: ignore[arg-type]
    # Summation over bins is mathematically identical; allow 1e-10 for floating-point accumulation order.
    assert_allclose(got, expected, rtol=1e-10, atol=1e-10)

    # Non-C-contiguous (Fortran-order) output buffer also accumulates accurately.
    got_f = np.asfortranarray(np.full_like(expected, 1.25))
    pair_sharing_mod.component_pair_lengths(comp, weights, got_f)  # type: ignore[arg-type]
    assert_allclose(got_f, expected + 1.25, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# P2-01 & P2-02: config.toml persistence in rerun_recombination, _initialise,
# _load_recorded_settings, and copy_run._write_settings
# ---------------------------------------------------------------------------


def test_p2_01_rerun_recombination_preserves_exclude_contigs_and_checkpoints(tmp_path, monkeypatch):
    from haplotype_reconstruction.core.digest import jsonable
    from haplotype_reconstruction.engine import graph as eng_graph
    from haplotype_reconstruction.store.protocol import NumericalPolicy

    out = tmp_path / "run_out"
    store = CheckpointStore(out / "checkpoints")
    # checkpoints intentionally omitted (None) in base_settings!
    base_settings = api.load_settings(
        cwd=tmp_path,
        input={"vcf": str(tmp_path / "reads.vcf.gz"), "contigs": ["c1", "c2"]},
        run={"output": str(out)},
        execution={"cores": 4},
    )
    assert base_settings.run.checkpoints is None
    resolved_base = configure.resolve(base_settings, sample_ids=("a", "b", "c"))
    manifest = resolved_base.manifest()
    manifest["source"] = {
        "kind": "vcf",
        "reference_vcf": str(tmp_path / "reads.vcf.gz"),
        "input_sample_ids": ["a", "b", "c"],
    }
    manifest["ties"] = {"reverse": False, "keep": []}
    manifest["numerical_policy"] = jsonable(NumericalPolicy.current())
    store.bind_run_manifest(manifest)
    write_settings(base_settings, out / "config.toml")

    bp = tmp_path / "bp.tsv"
    bp.write_text("chrom\tstart\tend\treason\nc1\t10\t20\treversed_segment\n")
    excl_analysis = AnalysisContigs(("c1", "c2"), ("c2",))
    excl_dir = output_directory(out, excl_analysis)
    excl_dir.mkdir(parents=True, exist_ok=True)
    excl_settings = api.load_settings(
        out / "config.toml",
        options={
            "run": {"exclude_contigs": ["c2"], "checkpoints": str(store.root)},
            "recombination": {"order_breakpoints": str(bp)},
            "execution": {"cores": 1},
        },
    )
    resolved_excl = configure.resolve(
        excl_settings, sample_ids=("a", "b", "c"), bound_seeds=manifest["realised_seeds"], analysis=excl_analysis
    )
    prepared = interface_run.PreparedRun(
        excl_settings,
        RunPaths(out, out / "checkpoints", out / "logs"),
        1,
        None,
        resolved_excl.parameters,
        configure.genetic_maps(excl_settings),
        manifest,
        excl_analysis,
    )
    monkeypatch.setattr(interface_run, "_recorded_run", lambda s, d, recombination=False: (prepared, resolved_excl))
    monkeypatch.setattr(interface_run, "_check_recombination_bindings", lambda st, res: None)
    monkeypatch.setattr(interface_run, "_output_actions", lambda p, r, **kw: {})
    monkeypatch.setattr(interface_run, "_prerequisites", lambda p, r, c: {k: "a" * 64 for k in c.prerequisites})
    monkeypatch.setattr(
        interface_run, "_model_actions", lambda p, r, c, **kw: {k: eng_graph.Task(k, lambda: "b" * 64) for k in c.nodes}
    )
    monkeypatch.setattr(interface_run, "_start_runtime", lambda *a, **kw: None)
    monkeypatch.setattr(interface_run, "_complete_workflow", lambda *a, **kw: None)
    monkeypatch.setattr(runtime_mod, "kernel_run", lambda **kw: nullcontext())
    monkeypatch.setattr(records_mod, "run_log", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(
        records_mod, "record_run", lambda *a, **kw: nullcontext(SimpleNamespace(task_finished=lambda *_: None))
    )
    monkeypatch.setattr(eng_graph, "run_graph", lambda *a, **kw: {})
    monkeypatch.setattr(reuse, "record", lambda *a, **kw: None)

    interface_run.rerun_recombination(excl_settings, out)
    scoped = load_settings(excl_dir / "config.toml", check_files=False)
    assert scoped.run.exclude_contigs == ("c2",)
    assert scoped.run.checkpoints is None
    assert scoped.run.output == out
    assert scoped.recombination.order_breakpoints == bp.resolve()


def _write_indexed_vcf(path: Path, body: str) -> Path:
    raw = path.with_suffix("") if path.suffix == ".gz" else path
    raw.write_text(body)
    bin_dir = Path(sys.executable).parent
    subprocess.run([str(bin_dir / "bgzip"), "-f", str(raw)], check=True)
    gz = raw.with_name(raw.name + ".gz")
    subprocess.run([str(bin_dir / "tabix"), "-p", "vcf", str(gz)], check=True)
    return gz


def test_p2_02_transient_execution_flags_stripped_on_init_load_and_copy(tmp_path, monkeypatch):
    vcf = _write_indexed_vcf(
        tmp_path / "tiny.vcf",
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=c1,length=1000>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\ts2\n"
        "c1\t100\t.\tA\tG\t.\tPASS\t.\tGT:AD\t0/0:10,0\t0/1:5,5\t1/1:0,10\n"
        "c1\t200\t.\tC\tT\t.\tPASS\t.\tGT:AD\t0/1:5,5\t1/1:0,10\t0/0:10,0\n",
    )
    run_dir = tmp_path / "run_init"
    ext_scratch = tmp_path / "external_scratch"
    cfg = tmp_path / "init.toml"
    cfg.write_text(
        'version = 4\npreset = "generic"\n'
        f'[input]\nvcf = "{vcf}"\ncontigs = ["c1"]\nsource_populations = 2\n'
        f'[run]\noutput = "{run_dir}"\nstop_after = "painting"\n'
        f'[execution]\ncores = 1\nscratch = "{ext_scratch}"\nmemory_limit = "4G"\n'
        'max_contigs = 1\nserial = true\ncontig_lanes = 1\nreuse_records = ["none"]\n'
    )
    settings = load_settings(cfg, cwd=tmp_path)
    interface_run.execute(settings, command="init", in_process=True)

    # 1. _initialise strips all transient invocation flags from OUTPUT/config.toml.
    persisted = load_settings(run_dir / "config.toml", check_files=False)
    assert persisted.run.stop_after == ""
    assert persisted.execution.cores == "auto"
    assert persisted.execution.scratch is None
    assert persisted.execution.memory_limit == "auto"
    assert persisted.execution.max_contigs == 0
    assert persisted.execution.serial is False
    assert persisted.execution.contig_lanes == "auto"
    assert persisted.execution.reuse_records == ()

    # 2. _load_recorded_settings resets contig_lanes and stop_after even on legacy config.toml.
    poisoned = replace(
        persisted,
        run=replace(persisted.run, stop_after="painting"),
        execution=replace(
            persisted.execution,
            cores=8,
            scratch=ext_scratch,
            memory_limit="16G",
            max_contigs=1,
            serial=True,
            contig_lanes=2,
            reuse_records=("all",),
        ),
    )
    write_settings(poisoned, run_dir / "config.toml")
    monkeypatch.setattr(runtime_mod, "configure_worker", lambda n: None)
    reloaded = interface_run._load_recorded_settings(run_dir, cores=None)
    assert reloaded.run.stop_after == ""
    assert reloaded.execution.contig_lanes == "auto"
    assert reloaded.execution.cores == "auto"
    assert reloaded.execution.scratch is None
    assert reloaded.execution.memory_limit == "auto"
    assert reloaded.execution.max_contigs == 0
    assert reloaded.execution.serial is False
    assert reloaded.execution.reuse_records == ()

    # 3. copy_run._write_settings strips transient flags (including external scratch & cores).
    dst = tmp_path / "copied_run"
    staging = tmp_path / ".copied_run.copying"
    staging.mkdir()
    copy_run._write_settings(run_dir, dst, staging, ("c1",), ("c1",))
    copied = load_settings(staging / "config.toml", check_files=False)
    assert copied.run.output == dst
    assert copied.run.stop_after == ""
    assert copied.execution.cores == "auto"
    assert copied.execution.scratch is None
    assert copied.execution.memory_limit == "auto"
    assert copied.execution.max_contigs == 0
    assert copied.execution.serial is False
    assert copied.execution.contig_lanes == "auto"
    assert copied.execution.reuse_records == ()


# ---------------------------------------------------------------------------
# P1-01: contracts/pedigree.py lazy ParentEligibility survives generic dataclass walkers
# ---------------------------------------------------------------------------


def test_p1_01_parent_eligibility_lazy_under_dataclass_walkers():
    ids = tuple(f"s{i}" for i in range(16))
    elig = ParentEligibility.unrestricted(ids)
    assert object.__getattribute__(elig, "parents") is None
    assert object.__getattribute__(elig, "_parents") is None

    # Generic dataclass walkers inspect fields(elig) and must NOT trigger O(N^2) allocation.
    freeze_record_arrays(elig)
    _ = [getattr(elig, f.name) for f in fields(elig)]
    _ = asdict(elig)
    _ = astuple(elig)
    _ = repr(elig)
    cloned = replace(elig)
    assert object.__getattribute__(elig, "parents") is None
    assert object.__getattribute__(elig, "_parents") is None
    assert object.__getattribute__(cloned, "parents") is None

    # Explicit access materialises the read-only N x N mask.
    mat = elig.parents
    assert mat.shape == (16, 16) and not mat.flags.writeable
    assert_array_equal(mat, ~np.eye(16, dtype=np.bool_))

    # Dense construction works both positionally and by keyword.
    mask = ~np.eye(4, dtype=np.bool_)
    mask[0, 1] = False
    c = np.ones(4, dtype=np.bool_)
    d_pos = ParentEligibility(("a", "b", "c", "d"), c, mask)
    d_kw = ParentEligibility(sample_ids=("a", "b", "c", "d"), children=c, parents=mask)
    assert_array_equal(d_pos.parents, mask)
    assert_array_equal(d_kw.parents, mask)
    assert not d_pos.parents.flags.writeable


# ---------------------------------------------------------------------------
# P1-05: core/positions.py coordinate_order for float32/float16 and uint64 >= 2^63
# ---------------------------------------------------------------------------


def test_p1_05_coordinate_order_float32_float16_and_high_uint64():
    rng = np.random.default_rng(45105)
    n = 1500  # >= 1024 radix threshold

    # float32 with fractional values and +/-0.0 ties
    f32 = rng.uniform(-10.0, 10.0, size=n).astype(np.float32)
    f32[:10] = np.array([0.0, -0.0, 0.25, 0.5, 0.75, -0.25, -0.5, -0.75, 0.0, -0.0], dtype=np.float32)
    assert_array_equal(positions_mod.coordinate_order(f32), np.argsort(f32, kind="stable"))

    # float16 with fractional values
    f16 = rng.uniform(-5.0, 5.0, size=n).astype(np.float16)
    assert_array_equal(positions_mod.coordinate_order(f16), np.argsort(f16, kind="stable"))

    # uint64 crossing 2^63 boundary
    u64 = rng.integers(0, 1000, size=n, dtype=np.uint64)
    u64[::3] += np.uint64(1 << 63)
    u64[0] = np.uint64((1 << 64) - 1)
    u64[1] = np.uint64(1 << 63)
    u64[2] = np.uint64((1 << 63) - 1)
    u64[3] = np.uint64(0)
    assert_array_equal(positions_mod.coordinate_order(u64), np.argsort(u64, kind="stable"))


# ---------------------------------------------------------------------------
# P1-06: engine/records.py thread-local capture_diagnostics
# ---------------------------------------------------------------------------


def test_p1_06_capture_diagnostics_is_thread_isolated():
    n_threads = 6
    barrier = threading.Barrier(n_threads)
    captured: dict[int, list[str]] = {}
    errors: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            with records_mod.capture_diagnostics() as msgs:
                barrier.wait(timeout=5.0)
                for k in range(25):
                    records_mod.record_diagnostic(f"t{tid}:m{k}")
                with records_mod.capture_diagnostics() as inner:
                    records_mod.record_diagnostic(f"t{tid}:inner")
                assert inner == [f"t{tid}:inner"]
                records_mod.record_diagnostic(f"t{tid}:after")
                barrier.wait(timeout=5.0)
            captured[tid] = msgs
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors
    for tid in range(n_threads):
        expected = [f"t{tid}:m{k}" for k in range(25)] + [f"t{tid}:after"]
        assert captured[tid] == expected


# ---------------------------------------------------------------------------
# P1-07: engine/memory.py concurrent _Ledger.close() vs header readers
# ---------------------------------------------------------------------------


def test_p1_07_memory_governor_header_reads_survive_concurrent_close(tmp_path):
    gov = memory_mod.MemoryGovernor.create(1 << 30, diagnostic_directory=tmp_path)
    stop = threading.Event()
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            while not stop.is_set():
                _ = gov.limit
                _ = gov.describe()
                _ = gov._released()
                _ = gov.recovery_requested()
                _ = gov.under_pressure()
                _ = gov.pressure_sample()
                gov._sample_pressure()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.03)
    gov.close()
    time.sleep(0.02)
    stop.set()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors
    assert gov.limit == (1 << 30)
    assert "(closed)" in gov.describe()
    assert gov.pressure_sample() == (0, 1 << 30)
    assert gov.under_pressure() is False
    assert gov.recovery_requested() is False


# ---------------------------------------------------------------------------
# P1-08: store/slices.py ArrayReader accepts codec._PlaceholderArray
# ---------------------------------------------------------------------------


class _NdarrayCheckWrapper:
    """Custom object whose __setstate__ checks isinstance(..., np.ndarray), triggering _PlaceholderArray fallback."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = arr

    def __getstate__(self) -> dict[str, Any]:
        return {"arr": self.arr}

    def __setstate__(self, state: dict[str, Any]) -> None:
        if not isinstance(state["arr"], np.ndarray):
            raise TypeError("requires ndarray during unpickle")
        self.arr = state["arr"]


def test_p1_08_array_reader_accepts_placeholder_array(tmp_path):
    store_file = CheckpointFile(tmp_path / "c1.hrc", kind="contig", name="c1")
    arr = np.arange(24, dtype=np.int32).reshape(4, 6)
    payload = {"wrapped": _NdarrayCheckWrapper(arr), "mat": arr}
    store_file.put("rec", payload)
    info = store_file._records()["rec"]
    with open(store_file.path, "rb") as handle:
        reader = slices.ArrayReader(
            handle,
            info.payload_offset,
            info.payload_offset + info.stored_bytes,
            info.payload_offset + info.metadata_offset,
            info.n_buffers,
            ("mat",),
            1,
            "test",
        )
        win = reader.arrays["mat"]
        assert win.shape == (4, 6) and win.dtype == np.int32
        assert_array_equal(win.gather(slice(1, 3), slice(2, 5)), arr[1:3, 2:5])


# ---------------------------------------------------------------------------
# P1-09: contracts/roles.py freeze_value preserves _FrozenDict
# ---------------------------------------------------------------------------


def test_p1_09_freeze_value_preserves_frozen_dict_immutability():
    writable = np.arange(5, dtype=np.int64)
    assert writable.flags.writeable
    fd = payload_mod._FrozenDict({"arr": writable, "nested": payload_mod._FrozenDict({"x": writable})})
    frozen = freeze_value(fd)
    assert isinstance(frozen, payload_mod._FrozenDict)
    assert isinstance(frozen["nested"], payload_mod._FrozenDict)
    assert not frozen["arr"].flags.writeable
    assert not frozen["nested"]["x"].flags.writeable
    with pytest.raises(TypeError, match="immutable"):
        frozen["other"] = 1


# ---------------------------------------------------------------------------
# P2-03: interface/settings/load.py _validate_structure tandem dup & omitted target
# ---------------------------------------------------------------------------


def test_p2_03_validate_structure_tandem_dup_touching_deletion_and_omitted_target(tmp_path):
    # Valid tandem duplication [100, 200) with target=200 immediately before deletion [200, 300).
    base_hdr = (
        'version = 4\n[input]\nkind = "simulation"\ncontigs = ["c1"]\n'
        '[simulation.source]\nkind = "file"\nfile = "panels"\n'
        "[simulation.structure]\nenabled = true\n"
    )
    ok_toml = tmp_path / "tandem_ok.toml"
    ok_toml.write_text(
        base_hdr
        + '[[simulation.structure.variants]]\nkind = "duplication"\ncontig = "c1"\nstart = 100\nend = 200\ntarget = 200\n'
        + '[[simulation.structure.variants]]\nkind = "deletion"\ncontig = "c1"\nstart = 200\nend = 300\n'
    )
    loaded = load_settings(ok_toml, cwd=tmp_path, check_files=False)
    assert loaded.simulation.structure.variants[0][:5] == ("duplication", "c1", 100, 200, 200)

    # Dispersed duplication whose copy target lies strictly inside the deletion is still rejected.
    bad_inside = tmp_path / "dup_inside_del.toml"
    bad_inside.write_text(
        base_hdr
        + '[[simulation.structure.variants]]\nkind = "duplication"\ncontig = "c1"\nstart = 100\nend = 200\ntarget = 250\n'
        + '[[simulation.structure.variants]]\nkind = "deletion"\ncontig = "c1"\nstart = 200\nend = 300\n'
    )
    with pytest.raises(SettingsError, match="copy cannot lie inside a deletion"):
        load_settings(bad_inside, cwd=tmp_path, check_files=False)

    # Omitted target on duplication or moved is rejected instead of silently defaulting to 0.
    for kind in ("duplication", "moved"):
        omitted = tmp_path / f"omit_{kind}.toml"
        omitted.write_text(
            base_hdr
            + f'[[simulation.structure.variants]]\nkind = "{kind}"\ncontig = "c1"\nstart = 100\nend = 200\n'
        )
        with pytest.raises(SettingsError, match="requires target"):
            load_settings(omitted, cwd=tmp_path, check_files=False)


# ---------------------------------------------------------------------------
# P2-05: stages/inputs/simulation.py stat-keyed SHA-256 and template preflight caches
# ---------------------------------------------------------------------------


def test_simulation_input_same_tick_edit(tmp_path, monkeypatch):
    # Model a shared filesystem that reports a single timestamp for both writes.
    blob = tmp_path / "input.bin"
    blob.write_bytes(b"first")
    stamp = blob.stat()
    with monkeypatch.context() as patch:
        real_stat = Path.stat
        patch.setattr(Path, "stat", lambda self, **kw: stamp if self == blob else real_stat(self, **kw))
        patch.setattr(sim_inputs_mod.time, "time_ns", lambda: stamp.st_mtime_ns + 500_000_000)
        before = sim_inputs_mod._file_sha256(blob)
        blob.write_bytes(b"other")
        after = sim_inputs_mod._file_sha256(blob)
    assert before != after


def test_p2_05_file_sha256_and_template_preflight_caching(tmp_path, monkeypatch):
    sim_inputs_mod._FILE_SHA256_CACHE.clear()
    sim_inputs_mod._TEMPLATE_SUMMARY_CACHE.clear()

    # 1. _file_sha256 caches by stat (once past the two-second racy-mtime window) and invalidates when file changes.
    sample_file = tmp_path / "blob.bin"
    sample_file.write_bytes(b"first-payload")
    old_ns = time.time_ns() - 3_000_000_000
    os.utime(sample_file, ns=(old_ns, old_ns))
    hash_calls = 0
    real_digest = sim_inputs_mod.hashlib.file_digest

    def spy_digest(handle, algo):
        nonlocal hash_calls
        hash_calls += 1
        return real_digest(handle, algo)

    monkeypatch.setattr(sim_inputs_mod.hashlib, "file_digest", spy_digest)
    d1 = sim_inputs_mod._file_sha256(sample_file)
    d2 = sim_inputs_mod._file_sha256(sample_file)
    assert d1 == d2 and hash_calls == 1
    sample_file.write_bytes(b"second-payload-longer")
    d3 = sim_inputs_mod._file_sha256(sample_file)
    assert d3 != d1 and hash_calls == 2

    # 2. _preflight caches lightweight template summaries across SimulationSource constructions.
    panel_dir = tmp_path / "panels"
    panel_dir.mkdir()
    npz_path = panel_dir / "c1.npz"
    np.savez(
        npz_path,
        positions=np.array([100, 200, 300], dtype=np.int64),
        alleles=np.array([[0, 1, 0], [1, 0, 1], [0, 0, 1], [1, 1, 0]], dtype=np.int8),
    )
    os.utime(npz_path, ns=(old_ns, old_ns))
    settings = api.load_settings(
        cwd=tmp_path,
        input={"kind": "simulation", "contigs": ["c1"]},
        simulation={"source": {"kind": "file", "file": str(panel_dir)}},
    )
    sim_cfg = configure.simulation(settings)
    read_calls = 0
    real_read = sim_inputs_mod._read_template

    def spy_read(cfg, contig):
        nonlocal read_calls
        read_calls += 1
        return real_read(cfg, contig)

    monkeypatch.setattr(sim_inputs_mod, "_read_template", spy_read)
    _ = sim_inputs_mod.SimulationSource(sim_cfg)
    _ = sim_inputs_mod.SimulationSource(sim_cfg)
    _ = sim_inputs_mod._generation_bytes(sim_cfg, "c1", 10, 4)
    assert read_calls == 1


# ---------------------------------------------------------------------------
# P1-03 & P1-14: contracts/painting.py published_view guards & site_labels 1:1 int32 fast path
# ---------------------------------------------------------------------------


def _make_comp_painting(
    *,
    published_status: np.ndarray | None = None,
    published_member_ids: np.ndarray | None = None,
    paths: np.ndarray | None = None,
) -> ComponentPainting:
    n, b = 2, 3
    states = PaintingStates(
        site_indices=np.array([0, 1, 2], dtype=np.int64),
        positions=np.array([10, 20, 30], dtype=np.int64),
        named_alleles=np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int8),
        classes=((0,), (1,)),
        background_frequency=np.array([0.5, 0.5, 0.5], dtype=np.float64),
    )
    bins = PaintingBins(
        starts=np.array([0, 1, 2], dtype=np.int64),
        stops=np.array([1, 2, 3], dtype=np.int64),
        centers=np.array([10.0, 20.0, 30.0], dtype=np.float64),
        edges=np.array([10, 20, 30, 40], dtype=np.int64),
        window_index=np.array([0, 0, 0], dtype=np.int64),
    )
    transitions = PaintingTransitions(
        n_states=3,
        reset=np.array([0.01, 0.01], dtype=np.float64),
        destination=np.array([0.45, 0.45, 0.1], dtype=np.float64),
    )
    return ComponentPainting(
        states=states,
        bins=bins,
        transitions=transitions,
        local_keys=np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2]], dtype=np.int32),
        eligible=np.ones(n, dtype=np.bool_),
        labels=np.arange(n * 2 * b, dtype=np.int32).reshape(n, 2, b),
        classes=np.zeros((n, 2, b), dtype=np.int32),
        status=np.full((n, 2, b), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8),
        direct=np.ones((n, 2, b), dtype=np.bool_),
        member_ids=np.zeros((n, 2, b), dtype=np.int32),
        member_sets=((), (0,), (1,)),
        switch_counts=np.zeros(n, dtype=np.int64),
        published_status=published_status,
        published_member_ids=published_member_ids,
        paths=paths,
    )


def test_p1_03_and_p1_14_painting_published_view_guards_and_site_labels():
    # P1-03: mismatched shape and negative state index raise InvariantError.
    bad_shape = _make_comp_painting(
        published_status=np.zeros((2, 2, 2), dtype=np.uint8),
        published_member_ids=np.zeros((2, 2, 3), dtype=np.int32),
    )
    with pytest.raises(InvariantError, match="published_status shape"):
        bad_shape.published_view()

    pub_local = np.full((2, 2, 3), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8)
    pub_local[0, 1, 2] = int(TrackStatus.LOCAL_ALLELE_EQUIVALENCE)
    bad_state = _make_comp_painting(
        published_status=pub_local,
        published_member_ids=np.zeros((2, 2, 3), dtype=np.int32),
        paths=np.full((2, 2, 3), -1, dtype=np.int8),
    )
    with pytest.raises(InvariantError, match="out-of-range decoded state"):
        bad_state.published_view()

    # P1-14: 1:1 int32 bins fast-cast directly to int16 copy.
    comp = _make_comp_painting()
    got = comp.site_labels(np.array([10, 20, 30], dtype=np.int64), copy=False)
    assert got.dtype == np.int16 and got.flags.writeable
    assert_array_equal(got, comp.labels.astype(np.int16))


# ---------------------------------------------------------------------------
# P1-10: engine/workers.py _drain_shared_closes BufferError deferral
# ---------------------------------------------------------------------------


def test_p1_10_drain_shared_closes_defers_buffer_error(monkeypatch):
    events: list[str] = []

    class _FlakyHandle:
        def __init__(self, name: str, fail_once: bool) -> None:
            self.name = name
            self.fail_once = fail_once

        def close(self) -> None:
            if self.fail_once:
                self.fail_once = False
                events.append(f"defer:{self.name}")
                raise BufferError("exported pointers exist")
            events.append(f"close:{self.name}")

    h1 = _FlakyHandle("h1", fail_once=True)
    h2 = _FlakyHandle("h2", fail_once=False)
    monkeypatch.setattr(workers_mod, "_SHARED_READY_CLOSE", deque([h1, h2]))

    # First drain defers h1 without aborting h2.
    workers_mod._drain_shared_closes()
    assert events == ["defer:h1", "close:h2"]
    assert list(workers_mod._SHARED_READY_CLOSE) == [h1]

    # Second drain closes h1 cleanly.
    workers_mod._drain_shared_closes()
    assert events == ["defer:h1", "close:h2", "close:h1"]
    assert not workers_mod._SHARED_READY_CLOSE


# ---------------------------------------------------------------------------
# P1-11: store/copying.py empty records with absent source
# ---------------------------------------------------------------------------


def test_p1_11_copy_records_empty_absent_source_succeeds(tmp_path):
    absent = CheckpointFile(tmp_path / "missing.hrc", kind="contig", name="c1")
    assert not absent.exists()
    dst = tmp_path / "copied.hrc"
    store_copying.copy_records(absent, (), dst)
    assert dst.is_file()
    copied = CheckpointFile(dst, kind="contig", name="c1")
    assert store_copying.verified_records(copied) == ()


# ---------------------------------------------------------------------------
# P1-12: store/container.py concurrent writer & reader lock discipline
# ---------------------------------------------------------------------------


def test_p1_12_container_concurrent_writes_and_reads_under_index_lock(tmp_path):
    cf = CheckpointFile(tmp_path / "concurrent.hrc", kind="contig", name="c1")
    cf.put("seed", {"v": 0})
    errors: list[BaseException] = []

    def writer(wid: int) -> None:
        try:
            for k in range(15):
                cf.put_once(f"w{wid}/k{k}", {"w": wid, "k": k})
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(40):
                _ = cf.keys()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(3)] + [
        threading.Thread(target=reader) for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
    assert not errors
    assert len(cf.keys()) == 1 + 3 * 15


# ---------------------------------------------------------------------------
# P1-13: core/numerics.py F-order middle-axis zero-copy reshape
# ---------------------------------------------------------------------------


def test_p1_13_axis_sum_f_order_middle_axis_is_f_contiguous_and_accurate():
    rng = np.random.default_rng(45113)
    arr = np.asfortranarray(rng.normal(size=(5, 7, 4, 3)))
    assert arr.flags.f_contiguous
    for axis in (1, 2):
        got = numerics.ordered_sum(arr, axis=axis)
        expected = arr.sum(axis=axis, dtype=np.float64)
        assert got.flags.f_contiguous
        # Compensated vs standard float64 sum agrees within 1e-10.
        assert_allclose(got, expected, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# P1-15: contracts/payload.py _to_payload_spec preserves int_keys under TYPE_CHECKING NameError
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RecordWithTypeCheckingField:
    schema: int = record_field("obs", default=1)
    int_map: dict[int, str] = record_field("state", default_factory=dict)
    derived_ref: FounderPanel | None = record_field("state", default=None, stored=False)


def test_p1_15_to_payload_spec_keeps_int_keys_when_derived_field_has_type_checking_hint():
    rec = _RecordWithTypeCheckingField(schema=1, int_map={3: "three", 7: "seven"})
    encoded = payload_mod.to_payload(rec)
    assert encoded == {"schema": 1, "int_map": {"3": "three", "7": "seven"}}


# ---------------------------------------------------------------------------
# P2-06: results/read_sharing.py project() guards n == 0
# ---------------------------------------------------------------------------


def test_p2_06_read_sharing_project_returns_none_when_no_active_samples():
    sharing = SimpleNamespace(
        edges=np.array([0, 100, 200], dtype=np.int64),
        pairs=np.array([10.0, 10.0], dtype=np.float64),
        excess=np.array([0.1, 0.2], dtype=np.float64),
        jackknife=SimpleNamespace(
            bins=np.array([0, 1], dtype=np.int64),
            active=np.array([False, False, False], dtype=np.bool_),
            centered=np.zeros((3, 2), dtype=np.float64),
        ),
    )
    assert read_sharing_mod.project(sharing, parameters=None) is None


# ---------------------------------------------------------------------------
# P2-07: stages/copying.py unfinished() preserves analysis namespaces
# ---------------------------------------------------------------------------


def _fake_info(key: str, seq: int) -> RecordInfo:
    return RecordInfo(key, seq, 0, 0, 0, 0.0, "00" * 16, 0, 0, 0)


def test_p2_07_copying_unfinished_does_not_confuse_analysis_namespaces():
    analysis = AnalysisContigs(("c1", "c2"), ("c2",))
    ns = analysis.namespace
    scoped = f"analysis/{ns}/"
    # Only the excluded analysis finished relatedness/painting; base analysis "" did NOT.
    plan = stage_copying.CopyPlan(
        run=(_fake_info(scoped + "relatedness/families", 1),),
        contigs={
            "c1": (_fake_info("evidence", 1), _fake_info(scoped + "complete/painting", 2)),
            "c2": (_fake_info("evidence", 1),),
        },
        stages=frozenset({"evidence", "relatedness", "painting"}),
    )
    # Base analysis ("") must NOT treat scoped records as finished.
    base_missing = stage_copying.unfinished("painting", ["c1", "c2"], plan)
    assert base_missing["run"] == "relatedness"
    assert base_missing["c1"] == "discovery"
    assert base_missing["c2"] == "discovery"

    # Active excluded analysis checks (ns, key) for included contigs and ("", "evidence") for evidence.
    scoped_missing = stage_copying.unfinished("painting", ["c1", "c2"], plan, analysis=analysis)
    assert "run" not in scoped_missing
    assert scoped_missing == {"c1": "discovery"}  # c2 is excluded from scoped stages; c1 lacks discovery/selection/assembly


# ---------------------------------------------------------------------------
# P2-08: outputs/reports/painting.py empty component positions guard
# ---------------------------------------------------------------------------


def test_p2_08_painting_reports_handle_empty_component_positions():
    empty_panel = SimpleNamespace(
        positions=np.empty(0, dtype=np.int64),
        released=np.empty((2, 0), dtype=np.int8),
        break_before=None,
        break_after=None,
        count_call=None,
    )
    empty_comp = SimpleNamespace(
        panel=empty_panel,
        bins=SimpleNamespace(n_bins=0, edges=np.empty(0, dtype=np.int64)),
        states=SimpleNamespace(positions=np.empty(0, dtype=np.int64), n_states=0, anchored=()),
        transitions=SimpleNamespace(switch_rate=0.0, error_share=0.0, error_rate=0.0, site_correlation=0.0),
        eligible=np.array([True, True], dtype=np.bool_),
        member_ids=np.empty((2, 2, 0), dtype=np.int32),
        member_sets=((),),
        chunks=lambda s: [],
    )
    painting = SimpleNamespace(
        sample_ids=("s0", "s1"),
        components=(empty_comp,),
        label_continuity=(),
        robustness_epsilon=0.0,
        emission_divisor=1.0,
        path_divisor=1.0,
    )
    summaries, windows, search_rows = painting_report_mod.founder_support_tables(
        painting, np.array([100, 200], dtype=np.int64), np.ones((2, 2), dtype=np.bool_), []
    )
    assert len(summaries) == 2 and summaries[0]["FirstVariant1Based"] is None and summaries[0]["LastVariant1Based"] is None
    assert windows == [] and search_rows == []

    count_rows = painting_report_mod.founder_count_table(painting, [], [])
    assert len(count_rows) == 1 and count_rows[0]["FirstVariant1Based"] is None and count_rows[0]["LastVariant1Based"] is None

    assert painting_report_mod.painting_model_rows(painting) == []


# ---------------------------------------------------------------------------
# P2-09: outputs/export/formatting.py int64 positions >= 10^18 without overflow
# ---------------------------------------------------------------------------


def test_p2_09_sample_vcf_chunk_formats_int64_positions_ge_1e18():
    positions = np.array([1, 10**18 - 1, 10**18, (1 << 63) - 1], dtype=np.int64)
    n_rows = len(positions)
    contig_bytes = np.frombuffer(b"c1", dtype=np.uint8).copy()
    ref_bytes = np.full(n_rows, ord("A"), dtype=np.uint8)
    alt_bytes = np.full(n_rows, ord("G"), dtype=np.uint8)
    filter_ids = np.zeros(n_rows, dtype=np.uint8)
    filt_flat = np.frombuffer(b"PASS", dtype=np.uint8).copy()
    filt_offsets = np.array([0, 4], dtype=np.int64)
    kept = np.zeros(n_rows, dtype=np.bool_)
    calls_t = np.empty((0, 1, 2), dtype=np.int8)
    components = np.empty(0, dtype=np.int32)
    kept_positions = np.empty(0, dtype=np.int64)
    und_t = np.empty((1, 1), dtype=np.int8)
    sample_rows = np.array([0], dtype=np.int64)
    starts_flat = np.empty(0, dtype=np.int64)
    starts_offsets = np.array([0, 0], dtype=np.int64)
    ps_ptr = np.array([0], dtype=np.int64)
    ps_buf = np.zeros((1, 12), dtype=np.uint8)
    ps_len = np.array([-1], dtype=np.int32)
    out = np.empty(n_rows * 128, dtype=np.uint8)
    line_ends = np.empty(n_rows, dtype=np.int64)

    written = formatting_mod.sample_vcf_chunk(
        contig_bytes,
        positions,
        ref_bytes,
        alt_bytes,
        filter_ids,
        filt_flat,
        filt_offsets,
        kept,
        np.int64(0),
        calls_t,
        components,
        kept_positions,
        False,
        und_t,
        np.int8(0),
        False,
        True,
        sample_rows,
        starts_flat,
        starts_offsets,
        ps_ptr,
        ps_buf,
        ps_len,
        out,
        line_ends,
    )
    lines = bytes(out[:written]).decode("ascii").splitlines()
    assert [line.split("\t")[1] for line in lines] == [
        "1",
        "999999999999999999",
        "1000000000000000000",
        "9223372036854775807",
    ]


# ---------------------------------------------------------------------------
# P1-16: core/random.py 128-bit sample-ID hash entropy for sample-keyed streams
# ---------------------------------------------------------------------------


def test_p1_16_sample_keyed_stream_uses_128bit_hash(monkeypatch):
    import hashlib
    from haplotype_reconstruction.core import random as core_random

    # Force two distinct keys whose SHA-256 digests match in the first 4 bytes (old 32-bit collision)
    # but differ in bytes 4..15; 128-bit seeding must produce distinct RNG streams.
    fake_digests = {
        b"sample_A": b"\x11\x22\x33\x44" + b"\x01" * 12 + b"\x00" * 16,
        b"sample_B": b"\x11\x22\x33\x44" + b"\x02" * 12 + b"\x00" * 16,
    }

    class _FakeHash:
        def __init__(self, data: bytes):
            self._data = data

        def digest(self) -> bytes:
            return fake_digests[self._data]

    for stream_name in core_random._SAMPLE_KEYED_SALTS:
        monkeypatch.setattr(hashlib, "sha256", _FakeHash)
        a = core_random.stream(stream_name, seed=7, key="sample_A").integers(0, 1 << 62, size=4)
        b = core_random.stream(stream_name, seed=7, key="sample_B").integers(0, 1 << 62, size=4)
        a_again = core_random.stream(stream_name, seed=7, key="sample_A").integers(0, 1 << 62, size=4)
        assert_array_equal(a, a_again)  # exact by construction: deterministic seeded stream
        assert not np.array_equal(a, b)
    monkeypatch.undo()
    # Unmocked sanity check: distinct real IDs produce distinct 128-bit entropy tuples.
    g1 = core_random.stream("simulation.library_error", seed=42, key="S0001")
    g2 = core_random.stream("simulation.library_error", seed=42, key="S0002")
    assert g1.bit_generator.seed_seq.entropy != g2.bit_generator.seed_seq.entropy
    assert len(g1.bit_generator.seed_seq.entropy) == 6  # [seed, salt, w0, w1, w2, w3]


def test_review_w2_platform_regressions():
    import numba
    from haplotype_reconstruction.stages.assembly import team as team_mod

    # 1. A recoverable nested scope and a failing map must restore the caller's real mask.
    cap = team_mod._numba_cap()
    saved_before = int(numba.get_num_threads())
    team = team_mod.RefinementTeam(min(2, cap))
    with team.scope():
        before = numba.get_num_threads()
        with team.scope(1):
            assert numba.get_num_threads() == 1
        assert numba.get_num_threads() == before
        def fail(_):
            assert numba.get_num_threads() == 1
            raise ValueError("worker failed")
        with pytest.raises(ValueError, match="worker failed"):
            team.map(fail, [0, 1])
        assert numba.get_num_threads() == before
    assert numba.get_num_threads() == saved_before

    # 2. ParentEligibility summary respects restricted children on unrestricted parents and replace(..., parents=None).
    samples = ("a", "b", "c", "d")
    u = ParentEligibility.unrestricted(samples)
    subset = replace(u, children=np.array([True, False, True, False], dtype=np.bool_))
    assert object.__getattribute__(subset, "_parents") is None
    assert subset.summary().eligible_child_count == 2
    assert subset.summary().minimum_parent_candidates_per_target == 3
    empty_c = replace(u, children=np.zeros(4, dtype=np.bool_))
    assert empty_c.summary().eligible_child_count == 0
    assert empty_c.summary().minimum_parent_candidates_per_target == 0
    assert empty_c.summary().maximum_parent_pairs_per_target == 0

    custom_mask = np.zeros((4, 4), dtype=np.bool_)
    custom_mask[0, 1] = True
    restricted = ParentEligibility(samples, np.ones(4, dtype=np.bool_), custom_mask)
    reset_u = replace(restricted, parents=None)
    assert object.__getattribute__(reset_u, "_parents") is None
    assert reset_u.pair_allowed(0, 2, 3)

    # 3. _MissingAnyNamespace tolerates subscripted / qualified / unioned TYPE_CHECKING annotations.
    @dataclass(frozen=True)
    class _SubscriptedContract:
        x: UnresolvedGeneric[int] | mod.UnresolvedAttr = None  # noqa: F821
        m: dict[int, str] = None  # type: ignore[assignment]

    hints = payload_mod._stored_field_hints(_SubscriptedContract, {"x", "m"})
    assert hints["x"] is Any
    assert payload_mod._is_int_key_mapping(hints["m"])

    # 4. published_view rejects malformed local_keys shape with InvariantError.
    bad = _make_comp_painting(
        published_status=np.full((2, 2, 3), int(TrackStatus.LOCAL_ALLELE_EQUIVALENCE), dtype=np.uint8),
        published_member_ids=np.zeros((2, 2, 3), dtype=np.int32),
        paths=np.zeros((2, 2, 3), dtype=np.int32),
    )
    bad_lk = replace(bad, local_keys=np.zeros((2, 3), dtype=np.int32))
    with pytest.raises(InvariantError, match="local_keys shape"):
        bad_lk.published_view()
