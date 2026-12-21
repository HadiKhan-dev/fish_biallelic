"""Wave 3B tests: parallel Linker EM (B-011), symmetric edge_log_counts (B-162),
FounderGate zero-copy/parallelism/memory (B-039), incremental exchange Windows (B-040),
and tail_exchange workspace elimination & bypassed-sample skip (B-160).

All five items are strictly Behav (scientifically identical results and discrete decisions).
"""

from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
import threading
from pathlib import Path

import numba
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinInputs, JoinTask
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import TieCensus
from haplotype_reconstruction.engine.cpu import FixedBudget, budget_context
from haplotype_reconstruction.science.assembly.count_rule import founder_gate as fg_mod
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import (
    FounderGate,
    mosaic_evidence_components,
    working_bytes,
)
from haplotype_reconstruction.science.assembly.hierarchy import batch as batch_mod
from haplotype_reconstruction.science.assembly.linker import em as linker_em
from haplotype_reconstruction.science.assembly.linker import kernels as linker_kernels
from haplotype_reconstruction.science.assembly.linker.em import LinkerWorkspace, fit_transitions
from haplotype_reconstruction.science.assembly.linker.kernels import edge_log_counts
from haplotype_reconstruction.science.assembly.parameters import LinkerParameters
from haplotype_reconstruction.science.assembly.refinement.component_workspace import (
    frozen,
    map_hazards,
)
from haplotype_reconstruction.stages.assembly import exchange as exchange_stage
from haplotype_reconstruction.stages.assembly.join_team import JoinTeam
from tests.methods.assembly_aj._builders import design
from tests.methods.assembly_aj.test_aj01_aj04_join_objective import component as make_component_panel
from tests.methods.assembly_aj.test_aj37_founder_gate import (
    FLOOR,
    MAP,
    block_panel,
    genotype_evidence,
    posterior,
    reference_mosaic_evidence,
)
from tests.methods.refinement import _builders as RB
from tests.methods.refinement.test_site_exchange import _component as site_exchange_component

# Float comparison tolerances per AGENTS.md §2.6: well above float64 ULP/FMA/SIMD drift
# (~1e-13) and far below any meaningful log-likelihood or decision scale (~1e-3 nats).
RTOL = 1e-9
ATOL = 1e-10
# Float32 comparison tolerances per AGENTS.md §2.6: well above float32 ULP/FMA/SIMD drift
# (~1e-7) and far below switch-cost or decision scale (~1e-3 nats).
F32_RTOL = 1e-6
F32_ATOL = 1e-7
ROOT = Path(__file__).resolve().parents[3]


def _assert_f32_costs_close(got: np.ndarray, ref: np.ndarray) -> None:
    """Compare computed float32 switch-cost arrays: exact inf sentinel masks, float32 ULP tolerance on finite values."""
    assert_array_equal(np.isinf(got), np.isinf(ref))
    assert_array_equal(np.isposinf(got), np.isposinf(ref))
    finite = np.isfinite(ref)
    assert_array_equal(np.isfinite(got), finite)
    # Computed float32 switch costs may differ by last-bit/FMA/SIMD rounding (AGENTS.md §2.6).
    assert_allclose(got[finite], ref[finite], rtol=F32_RTOL, atol=F32_ATOL)


# ---------------------------------------------------------------------------
# B-011: Parallel Linker EM (JoinTeam.run_tasks + batch + linker.em)
# ---------------------------------------------------------------------------


def _linker_fixture(seed: int = 3011, blocks: int = 6, sites: int = 24, samples: int = 40, founders: int = 4):
    rng = np.random.default_rng(seed)
    haps = rng.integers(0, 2, size=(founders, blocks * sites), dtype=np.int8)
    comp_blocks = []
    for b in range(blocks):
        h = haps[:, b * sites : (b + 1) * sites].copy()
        if b == 1:
            h[0, 3] = -1  # exercise predictive 7-class emissions alongside 3-class blocks
        pos = np.arange(sites, dtype=np.int64) * 500 + b * 20_000 + 100
        comp_blocks.append(make_component_panel(h, pos, start=b))
    gl = np.zeros((samples, blocks * sites, 3), dtype=np.float32)
    for s in range(samples):
        a, c = rng.integers(0, founders, size=2)
        dos = np.maximum(haps[a], 0) + np.maximum(haps[c], 0)
        gl[s] = 0.15
        gl[s, np.arange(blocks * sites), dos] = 0.70
    gl = (3.0 * (0.99 * gl + 0.01 / 3.0)).astype(np.float32)
    offsets = np.arange(0, (blocks + 1) * sites, sites, dtype=np.int64)
    inputs = JoinInputs(tuple(comp_blocks), gl, offsets, np.arange(samples, dtype=np.int64))
    gm = ChromosomeGeneticMap("w3b_linker", default_rate_cm_per_mb=5.0)
    return inputs, gm


@pytest.mark.parametrize(("requested", "effective"), [(1e-3, 1e-6), (1e-7, 1e-7), (0.0, 0.0)])
def test_linker_census_uses_effective_tolerance(requested, effective):
    inputs, gm = _linker_fixture(blocks=3)
    observations = []
    results = fit_transitions(
        inputs, gm, max_gap=None, config=LinkerParameters(max_sites=24, min_change=requested),
        workspace=LinkerWorkspace(census=observations.append), label="stop",
    )
    assert len(observations) == 2
    for event, fit in zip(observations, results.diagnostics, strict=True):
        assert event.key == f"stop/g{fit.gap}"
        assert_allclose(fit.tolerance, effective, rtol=RTOL, atol=ATOL)
        assert_allclose(event.values[-1], fit.undamped_residual - effective, rtol=RTOL, atol=ATOL)
        assert (event.values[-1] <= 0) == fit.converged


def test_b011_parallel_linker_em_matches_serial_and_wires_run_tasks():
    """Parallel Linker EM via JoinTeam.run_tasks matches serial execution across multi-gap and single-gap
    fits, invokes run_tasks for scans/gaps/chains/edges, and emits census records in exact gap order."""
    inputs, gm = _linker_fixture()
    cfg = LinkerParameters(max_sites=24, max_iterations=12)

    serial_census: list[TieCensus] = []
    serial = fit_transitions(
        inputs, gm, max_gap=None, config=cfg, workspace=LinkerWorkspace(census=serial_census.append), label="b011"
    )

    team = JoinTeam(sample_width=2)
    run_calls: list[int] = []

    def tracking_run_tasks(tasks, child_ws):
        run_calls.append(len(tasks))
        return team.run_tasks(tasks, child_ws)

    parallel_census: list[TieCensus] = []
    par_ws = LinkerWorkspace(
        map_tasks=team.thread_map,
        run_tasks=tracking_run_tasks,
        lane_threads=team.threads,
        census=parallel_census.append,
    )
    with budget_context(FixedBudget(4)):
        parallel = fit_transitions(inputs, gm, max_gap=None, config=cfg, workspace=par_ws, label="b011")

    # run_tasks was invoked for BlockScans (6), gap fits (5), forward/backward chains, and M-step edges.
    assert 6 in run_calls and 5 in run_calls and len(run_calls) > 10
    assert [d.gap for d in parallel.diagnostics] == [d.gap for d in serial.diagnostics]
    assert [d.iterations for d in parallel.diagnostics] == [d.iterations for d in serial.diagnostics]
    assert [d.converged for d in parallel.diagnostics] == [d.converged for d in serial.diagnostics]
    assert [d.cap_hit for d in parallel.diagnostics] == [d.cap_hit for d in serial.diagnostics]
    for d_par, d_ser in zip(parallel.diagnostics, serial.diagnostics, strict=True):
        # Tolerates float64 summation/FMA drift well below convergence tolerance (1e-4).
        assert_allclose(d_par.undamped_residual, d_ser.undamped_residual, rtol=RTOL, atol=ATOL)
    for g_par, g_ser in zip(parallel.log_forward, serial.log_forward, strict=True):
        for t_par, t_ser in zip(g_par, g_ser, strict=True):
            assert_allclose(t_par, t_ser, rtol=RTOL, atol=ATOL)
    # Census records are emitted deterministically in ascending gap order (g1 .. g5).
    assert [c.key for c in parallel_census] == [c.key for c in serial_census]
    for c_par, c_ser in zip(parallel_census, serial_census, strict=True):
        assert_allclose(c_par.values, c_ser.values, rtol=RTOL, atol=ATOL)

    # Single-gap (max_gap=1) path also matches serial identically (exercises 2-chain _messages + parallel _m_step).
    ser_g1 = fit_transitions(inputs, gm, max_gap=1, config=cfg)
    with budget_context(FixedBudget(4)):
        par_g1 = fit_transitions(inputs, gm, max_gap=1, config=cfg, workspace=par_ws)
    for t_par, t_ser in zip(par_g1.log_forward[0], ser_g1.log_forward[0], strict=True):
        assert_allclose(t_par, t_ser, rtol=RTOL, atol=ATOL)


def test_b011_run_batch_wires_join_team_run_tasks_and_matches_serial(monkeypatch):
    """batch._search wires LinkerWorkspace.run_tasks to JoinTeam.run_tasks and matches budget=None."""
    task, evidence, _ = design(3012, blocks=5, founders=4, samples=40, recomb=0.2)
    serial = batch_mod.run_batch(task, evidence, None)

    invocations = []
    orig_run_tasks = JoinTeam.run_tasks

    def spy_run_tasks(self, tasks, workspace):
        invocations.append(len(tasks))
        return orig_run_tasks(self, tasks, workspace)

    monkeypatch.setattr(JoinTeam, "run_tasks", spy_run_tasks)
    with budget_context(FixedBudget(4)):
        parallel = batch_mod.run_batch(task, evidence, JoinTeam(sample_width=2))

    assert invocations and any(n > 1 for n in invocations)
    assert_array_equal(parallel.rows, serial.rows)
    assert parallel.minimum_switches == serial.minimum_switches
    # Exact same panel; log_likelihood agrees well above ULP drift and far below decision scale.
    assert_allclose(parallel.log_likelihood, serial.log_likelihood, rtol=RTOL, atol=ATOL)


def test_b011_fallback_budget_without_run_tasks_avoids_nested_thread_map_reentry():
    """Fallback CpuBudget without .run_tasks strips run_tasks and lane_threads on the inner workspace
    inside run_linker_tasks so nested budget.thread_map re-entry never occurs."""
    task, evidence, _ = design(3012, blocks=5, founders=4, samples=40, recomb=0.2)
    serial = batch_mod.run_batch(task, evidence, None)

    class NonReentrantBudget(FixedBudget):
        def __init__(self, n: int):
            super().__init__(n)
            self._lock = threading.Lock()
            self._active = 0
            self.calls = 0
            self.max_depth = 0

        def thread_map(self, function, items, *, label: str = "thread map") -> list:
            with self._lock:
                self._active += 1
                self.calls += 1
                if self._active > self.max_depth:
                    self.max_depth = self._active
                assert self._active == 1, f"Nested thread_map re-entry detected (depth={self._active})"
            try:
                return super().thread_map(function, items, label=label)
            finally:
                with self._lock:
                    self._active -= 1

    fallback = NonReentrantBudget(4)
    assert not hasattr(fallback, "run_tasks")
    with budget_context(fallback):
        got = batch_mod.run_batch(task, evidence, fallback)

    assert fallback.calls > 0
    assert fallback.max_depth == 1
    assert_array_equal(got.rows, serial.rows)
    assert got.minimum_switches == serial.minimum_switches
    assert_allclose(got.log_likelihood, serial.log_likelihood, rtol=RTOL, atol=ATOL)


def test_b011_real_multithread_omp_linker_em_matches_single_thread(tmp_path):
    """Subprocess test with real 4-thread Numba OpenMP confirms thread safety and equivalence."""
    env = {
        "PYTHONPATH": str(ROOT),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "4",
        "NUMBA_DISABLE_INTEL_SVML": "1",
        "NUMBA_THREADING_LAYER": "omp",
        "OMP_WAIT_POLICY": "PASSIVE",
    }
    cache_dir = os.environ.get("HR_SUITE_KERNEL_CACHE") or os.environ.get("NUMBA_CACHE_DIR")
    if cache_dir:
        env["NUMBA_CACHE_DIR"] = cache_dir

    script = r"""
import numba
import numpy as np
from haplotype_reconstruction.engine.cpu import FixedBudget, budget_context
from haplotype_reconstruction.science.assembly.linker.em import LinkerWorkspace, fit_transitions
from haplotype_reconstruction.science.assembly.parameters import LinkerParameters
from haplotype_reconstruction.stages.assembly.join_team import JoinTeam
from tests.methods.assembly_aj.test_w3b_linker_gate_exchange_perf import _linker_fixture

assert numba.get_num_threads() == 4
inputs, gm = _linker_fixture(seed=3013, blocks=5, sites=20, samples=40, founders=4)
cfg = LinkerParameters(max_sites=20, max_iterations=10)

with budget_context(FixedBudget(1)):
    numba.set_num_threads(1)
    ser = fit_transitions(inputs, gm, max_gap=None, config=cfg)

team = JoinTeam(sample_width=2)
ws = LinkerWorkspace(map_tasks=team.thread_map, run_tasks=team.run_tasks, lane_threads=team.threads)
with budget_context(FixedBudget(4)):
    numba.set_num_threads(4)
    par = fit_transitions(inputs, gm, max_gap=None, config=cfg, workspace=ws)

assert [d.iterations for d in par.diagnostics] == [d.iterations for d in ser.diagnostics]
for g_p, g_s in zip(par.log_forward, ser.log_forward, strict=True):
    for t_p, t_s in zip(g_p, g_s, strict=True):
        np.testing.assert_allclose(t_p, t_s, rtol=1e-9, atol=1e-10)
"""
    res = subprocess.run([sys.executable, "-P", "-c", script], cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stdout + res.stderr


# ---------------------------------------------------------------------------
# B-162: edge_log_counts symmetry halving of O(K^3) matmuls
# ---------------------------------------------------------------------------


def _brute_edge_log_counts(a_mats: np.ndarray, b_mats: np.ndarray, t_mat: np.ndarray) -> np.ndarray:
    """Reference O(S K_l^2 K_r^2) posterior edge counts in probability domain (handles asymmetric A, B)."""
    # joint[s, a, b, c, d] = A[s, a, b] * B[s, c, d] * T[a, c] * T[b, d]
    w1 = np.einsum("sab,bc,sdc->sad", a_mats, t_mat, b_mats)  # A T B^T
    w2 = np.einsum("sba,bc,scd->sad", a_mats, t_mat, b_mats)  # A^T T B
    z = np.einsum("ac,sac->s", t_mat, w1)
    per_sample = (t_mat[None, :, :] * (w1 + w2)) / z[:, None, None]
    total = per_sample.sum(axis=0)
    with np.errstate(divide="ignore"):
        return np.log(total)


@pytest.mark.parametrize("shape", [(2, 2), (5, 7), (16, 16), (30, 30), (32, 34)])
@pytest.mark.parametrize("sym_mode", ["both", "left_only", "right_only", "neither"])
def test_b162_edge_log_counts_symmetry_matches_reference_prob_and_log_paths(shape, sym_mode):
    """Symmetric fast path (both, left_only, right_only) and general path agree with exact contractions
    across K < 32 (loop path), K >= 32 (BLAS path), rectangular shapes, and log-domain fallback."""
    rng = np.random.default_rng(3162 + shape[0] * 100 + shape[1] + len(sym_mode))
    left, right = shape
    samples = 4
    a_raw = rng.uniform(0.05, 1.0, size=(samples, left, left))
    b_raw = rng.uniform(0.05, 1.0, size=(samples, right, right))
    if sym_mode in ("both", "left_only"):
        a_raw = 0.5 * (a_raw + np.swapaxes(a_raw, 1, 2))
    if sym_mode in ("both", "right_only"):
        b_raw = 0.5 * (b_raw + np.swapaxes(b_raw, 1, 2))
    t_mat = rng.uniform(0.05, 1.0, size=(left, right))
    t_mat /= t_mat.sum(axis=1, keepdims=True)

    s_log = np.ascontiguousarray(np.log(a_raw).reshape(samples, left * left))
    r_log = np.ascontiguousarray(np.log(b_raw).reshape(samples, right * right))
    t_log = np.ascontiguousarray(np.log(t_mat))

    # 1. Probability-scaled path (both loop < 32 and BLAS >= 32).
    got_prob = edge_log_counts(s_log, r_log, t_log)
    ref_prob = _brute_edge_log_counts(a_raw, b_raw, t_mat)
    # Different reduction order (einsum vs loop/DGEMM); tolerance well above ULP drift, far below EM tolerance.
    assert_allclose(got_prob, ref_prob, rtol=RTOL, atol=ATOL)

    # 2. Log-domain fallback path (zero transition forces -inf in log_t -> _log_sample_counts).
    if left <= 16:
        t_sparse = t_mat.copy()
        t_sparse[0, 0] = 0.0
        t_sparse /= t_sparse.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore"):
            t_sparse_log = np.ascontiguousarray(np.log(t_sparse))
        got_log = edge_log_counts(s_log, r_log, t_sparse_log)
        ref_log = _brute_edge_log_counts(a_raw, b_raw, t_sparse)
        assert_array_equal(np.isneginf(got_log), np.isneginf(ref_log))
        finite = np.isfinite(ref_log)
        assert_allclose(got_log[finite], ref_log[finite], rtol=RTOL, atol=ATOL)


def test_b162_linker_kernels_compile_only_declared_overloads():
    undeclared = []
    for decl in declarations():
        if decl.module != linker_kernels.__name__:
            continue
        assert decl.cache is True
        extra = set(decl.dispatcher.signatures) - set(decl.overloads)
        if extra:
            undeclared.append((decl.function, [str(s) for s in extra]))
    assert not undeclared, f"linker.kernels undeclared overloads: {undeclared}"


# ---------------------------------------------------------------------------
# B-039: FounderGate zero-copy gl, compact null accumulation, strip_size & core scaling
# ---------------------------------------------------------------------------


def test_b039_founder_gate_zero_copy_on_strided_join_slice():
    """Hierarchy batch passes a zero-copy C-contiguous view of scoring to FounderGate when inputs.gl is a
    strided site sub-slice of contiguous samples, yielding identical gate statistics without copying."""
    task, sub_ev, _ = design(3039, blocks=4, founders=4, samples=24, recomb=0.2)
    span = sub_ev.shape[1]
    pad_left, pad_right = 15, 25
    full_scoring = np.ones((30, pad_left + span + pad_right, 3), dtype=np.float32)
    full_scoring[3:27, pad_left : pad_left + span] = sub_ev
    full_scoring[:, 0, 1] = 100.0  # sentinel outside this join
    shifted_prepared = tuple(
        dataclasses.replace(p, site_start=int(p.site_start) + pad_left) for p in task.prepared
    )
    shifted_task = dataclasses.replace(
        task,
        prepared=shifted_prepared,
        samples=np.arange(3, 27, dtype=np.int64),
    )
    inputs = batch_mod.join_inputs(shifted_task, full_scoring)
    # Verify inputs.gl really is a strided non-contiguous view of full_scoring.
    assert not inputs.gl.flags.c_contiguous
    assert np.shares_memory(inputs.gl, full_scoring)

    gate_ev, gate_cols = batch_mod._founder_gate_evidence(shifted_task, full_scoring, inputs)
    assert gate_ev.flags.c_contiguous and gate_ev.dtype == np.float32
    assert gate_ev.shape[0] == len(shifted_task.samples)
    assert np.shares_memory(gate_ev, full_scoring)

    gate_zero_copy = FounderGate(shifted_prepared, shifted_task.settings.genetic_map, gate_ev, gate_cols)
    assert np.shares_memory(gate_zero_copy.evidence, full_scoring)
    gate_copied = FounderGate(
        shifted_prepared,
        shifted_task.settings.genetic_map,
        np.ascontiguousarray(inputs.gl, dtype=np.float32),
        np.arange(inputs.gl.shape[1], dtype=np.int64),
    )
    rows = np.column_stack([np.arange(4, dtype=np.int64)] * 4)
    # A gapped view has the same sites in a strided set of physical columns.
    gapped = np.full((24, 2 * span, 3), 200.0, dtype=np.float32)
    gapped[:, ::2] = sub_ev
    gate_gapped = FounderGate(shifted_prepared, shifted_task.settings.genetic_map, gapped, np.arange(0, 2 * span, 2))
    for gate in (gate_zero_copy, gate_gapped):
        # Both select the same stored fp32 maximum. Padding cannot change the bound.
        assert gate._evidence_max() == gate_copied._evidence_max()
        assert gate._evidence_max() < 100.0
        assert set(gate.prescreen_panel(rows, 7.0)) == set(gate_copied.prescreen_panel(rows, 7.0))
    # Exact same evidence values read via zero-copy columns vs copied slice.
    assert_allclose(gate_zero_copy.panel_evidence(rows), gate_copied.panel_evidence(rows), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("unk_mode", ["none", "alt_only", "both_shared_and_distinct"])
@pytest.mark.parametrize("exclude", [True, False])
def test_b039_compact_mosaic_evidence_matches_reference_and_multi_strip(unk_mode, exclude, monkeypatch):
    """Compact allele-indexed + sparse-unknown mosaic_evidence_components matches reference_mosaic_evidence
    across all unknown-allele regimes, T == 1, T > 1, duplicate tested indices, and forced multi-strip runs."""
    rng = np.random.default_rng(30390 + len(unk_mode) + int(exclude))
    rows, length, samples = 5, 45, 10
    coded = rng.integers(0, 2, size=(rows, length)).astype(np.int16)
    alt = coded.copy() if exclude else rng.integers(0, 2, size=(rows - 1, length)).astype(np.int16)
    if unk_mode == "alt_only" and not exclude:
        alt[0, [5, 12, 27]] = -2
        alt[2, [12, 33]] = -4
    elif unk_mode == "both_shared_and_distinct":
        coded[0, [4, 15, 30]] = -2
        coded[1, [4, 15]] = -3
        coded[2, [15]] = -2  # shares latent owner -2 with row 0 at site 15 (pair code 6 vs 5)
        if exclude:
            alt = coded.copy()
        else:
            alt[0, [4, 15, 22]] = -2
            alt[1, [15, 30]] = -5
    kept = np.ones(length, dtype=np.bool_)
    kept[[2, 19]] = False
    partial = kept & (np.any(coded < 0, axis=0) | np.any(alt < 0, axis=0))
    hazards = rng.exponential(2e-3, length)
    hazards[0] = 0.0
    evidence = rng.random((samples, length, 3)).astype(np.float32)
    evidence[rng.random((samples, length)) < 0.15] = 1.0
    cols = np.arange(length, dtype=np.int64)

    for tested in (np.array([0], np.int64), np.arange(rows, dtype=np.int64), np.array([1, 1, 3], np.int64)):
        got_g, got_sw = mosaic_evidence_components(
            evidence, cols, kept, partial, hazards, coded, tested, alt, exclude, FLOOR, 4
        )
        ref_g, ref_sw = reference_mosaic_evidence(evidence, kept, partial, hazards, coded, tested, alt, exclude)
        assert_allclose(got_g, ref_g, rtol=RTOL, atol=ATOL)
        assert_allclose(got_sw, ref_sw, rtol=RTOL, atol=ATOL)
        # Worker-count invariance (1 vs 76).
        g1, sw1 = mosaic_evidence_components(
            evidence, cols, kept, partial, hazards, coded, tested, alt, exclude, FLOOR, 1
        )
        g76, sw76 = mosaic_evidence_components(
            evidence, cols, kept, partial, hazards, coded, tested, alt, exclude, FLOOR, 76
        )
        assert_allclose(g76, g1, rtol=RTOL, atol=ATOL)
        assert_allclose(sw76, sw1, rtol=RTOL, atol=ATOL)


def test_b039_adaptive_checkpoint_dense_wgs_batch_and_strip_sizing():
    """Verify checkpoint stride, all-called strip capacity and working storage under the FB gate."""
    assert working_bytes(1_000_000, 31, 76) < (2 << 30)
    # Compare compact strip_size against legacy 1-row/strip bottleneck on 300k and 1M all-called panels.
    panel_300k = block_panel(np.full((31, 300_000), 0.9))
    gate_300k = FounderGate([panel_300k], MAP, np.ones((2, 300_000, 3), dtype=np.float32))
    assert gate_300k.strip_size(np.arange(31)[:, None]) == fg_mod._ACCUM_BUDGET_BYTES // (32 * 300_000 + 8)

    # Exercise adaptive chk_step > 256 (L = 70_000 -> isqrt = 264) across worker counts 1 vs 4.
    rng = np.random.default_rng(30391)
    length = 70_000
    coded = rng.integers(0, 2, size=(3, length), dtype=np.int16)
    kept = np.ones(length, dtype=np.bool_)
    partial = np.zeros(length, dtype=np.bool_)
    hazards = np.full(length, 1e-5, dtype=np.float64)
    hazards[0] = 0.0
    ev = rng.uniform(0.1, 1.0, size=(4, length, 3)).astype(np.float32)
    cols = np.arange(length, dtype=np.int64)
    tested = np.arange(3, dtype=np.int64)
    g1, sw1 = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, tested, coded, True, FLOOR, 1)
    g4, sw4 = mosaic_evidence_components(ev, cols, kept, partial, hazards, coded, tested, coded, True, FLOOR, 4)
    assert_allclose(g4, g1, rtol=RTOL, atol=ATOL)
    assert_allclose(sw4, sw1, rtol=RTOL, atol=ATOL)

    # Check declared overloads on founder_gate module.
    for decl in declarations():
        if decl.module != fg_mod.__name__:
            continue
        assert decl.cache is True
        if decl.overloads:
            assert set(decl.dispatcher.signatures) <= set(decl.overloads)


# ---------------------------------------------------------------------------
# B-040: Incremental base_partial / base_windows & block-leaf caching in exchange
# ---------------------------------------------------------------------------


def test_b040_update_windows_reuses_resident_logs_and_matches_fresh_windows():
    """_update_windows preserves resident logs and switch-cost arrays (zero full rebuild) while producing
    identical window values for reused, newly-added, and removed partial sites."""
    sim = site_exchange_component(93)
    ev = frozen(sim.evidence, np.float32)
    kept = np.concatenate([np.asarray(p.kept, np.bool_) & np.any(p.inference >= 0, axis=0) for p in sim.panels])
    hazards = map_hazards(sim.positions, sim.genetic_map, 2.0, 1e-15)

    p0 = np.zeros(len(kept), dtype=np.bool_)
    p0[[10, 50, 120]] = True
    base = exchange_stage._windows(ev, kept, p0, hazards)
    _ = base.view(4, False)  # populate resident _logs and _costs[(4, False)]
    old_logs = base._logs[0]
    old_costs = base._costs[(4, False)][7]

    # Add new partial sites (and drop one) -> incremental update must share old_logs and old_costs!
    p1 = np.zeros(len(kept), dtype=np.bool_)
    p1[[10, 75, 120, 200]] = True
    updated = exchange_stage._update_windows(base, ev, kept, p0, p1, hazards)
    fresh = exchange_stage._windows(ev, kept, p1, hazards)
    _ = fresh.view(4, False)

    assert updated._logs[0] is old_logs
    assert updated._costs[(4, False)][7] is old_costs
    assert_array_equal(updated._logs[2], fresh._logs[2])
    # Reused and newly-filled partial columns match fresh _fill_logs identically.
    assert_allclose(updated._logs[1], fresh._logs[1], rtol=RTOL, atol=ATOL)
    _assert_f32_costs_close(updated._costs[(4, False)][7], fresh._costs[(4, False)][7])


def test_b040_exchange_component_incremental_builder_avoids_windows_and_leaf_rebuilds(monkeypatch):
    """During multi-cut site_exchange_pass + polish, _ExchangeBuilder builds Windows once (reusing it for
    all site trials AND polish) and recomputes coded_leaf only for changed blocks, matching fresh builds."""
    sim = site_exchange_component(93, 147)
    settings = RB.settings(sim)
    team = RB.team(min(2, numba.config.NUMBA_NUM_THREADS))

    windows_calls = []
    orig_windows = exchange_stage._windows

    def spy_windows(*args, **kwargs):
        windows_calls.append(len(args[0]))
        return orig_windows(*args, **kwargs)

    leaf_calls = []
    orig_leaf = exchange_stage.coded_leaf

    def spy_leaf(panel, identity=None):
        leaf_calls.append(int(panel.block))
        return orig_leaf(panel, identity)

    monkeypatch.setattr(exchange_stage, "_windows", spy_windows)
    monkeypatch.setattr(exchange_stage, "coded_leaf", spy_leaf)

    comps, record, _ = exchange_stage.exchange_components(
        (sim.component,), sim.panels, sim.evidence, (None,), settings, (), team
    )
    report = record["report"]["components"][0]
    assert report["commitments"] == 2
    # Exactly ONE Windows built for the entire component (reused across all trials AND polish!).
    assert len(windows_calls) == 1
    # Initial builder caches 6 blocks; each interior site trial touches only 1 changed block (not all 6).
    scored_trials = sum(
        r["scored"] for p in report["passes"] for r in p["site_exchange"]["rounds"]
    )
    assert scored_trials >= 2
    # 6 initial + 1 per scored trial + 1 per commit (<= 2) + 6 in ComponentWorkspace polish.
    # Without incremental caching, 6 * (rounds + scored_trials) would be much larger.
    assert len(leaf_calls) <= 6 + scored_trials + 6 + 6
    called = np.concatenate([p.inference[comps[0].rows[:, b]] for b, p in enumerate(exchange_stage.apply_exchange(sim.panels, record))], axis=1)
    assert_array_equal(called, sim.founders_true)
