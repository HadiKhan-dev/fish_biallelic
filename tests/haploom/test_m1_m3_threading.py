"""Verify M1-M3 modules avoid Numba parallel=True/prange/set_num_threads and support threads>1 under bootstrap."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
M1_M3_MODULES = (
    "genetic_map",
    "ancestry",
    "continuity",
    "parents",
    "scoring",
    "simulation",
    "transmission",
)


@pytest.mark.parametrize("module_name", M1_M3_MODULES)
def test_m1_m3_modules_forbid_numba_parallel_and_set_num_threads(module_name: str) -> None:
    """AST-assert zero parallel=True, zero prange, and zero set_num_threads across M1-M3 modules."""
    source_path = ROOT / "haploom" / f"{module_name}.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))

    forbidden_names = {"prange", "set_num_threads"}
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in forbidden_names:
                    violations.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.Name) and node.id in forbidden_names:
            violations.append(f"line {node.lineno}: name {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
            violations.append(f"line {node.lineno}: attribute .{node.attr}")
        elif isinstance(node, ast.keyword) and node.arg == "parallel":
            if isinstance(node.value, ast.Constant) and node.value.value is True:
                violations.append(f"line {node.lineno}: parallel=True")
            else:
                violations.append(f"line {node.lineno}: parallel keyword argument")

    assert not violations, f"{source_path.name} contains forbidden Numba parallel constructs: {violations}"


_SUBPROCESS_CHECK = r"""
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from haploom.bootstrap import configure

configure()
assert os.environ["NUMBA_NUM_THREADS"] == "1"

import numba
import numpy as np

assert numba.config.NUMBA_NUM_THREADS == 1
assert numba.get_num_threads() == 1

from haploom import ancestry, continuity, genetic_map, parents, scoring, simulation
from importlib import import_module

transmission_mod = import_module("haploom.transmission")

TOL = dict(rtol=1e-9, atol=1e-10)
tmp_dir = Path(sys.argv[1])


def check_genetic_map():
    map_path = tmp_dir / "curve.map"
    knots = np.arange(1, 2001) * 50
    cm = np.linspace(0.0, 20.0, len(knots))
    lines = [f"chr1 k{i} {c:.8f} {bp}\n" for i, (c, bp) in enumerate(zip(cm, knots, strict=True))]
    map_path.write_text("".join(lines), encoding="utf-8")
    gmap = genetic_map.load_map(map_path, fallback_cm_per_mb=1.25)
    # 40,000 sites => team = min(4, 40000 // 8192) = 4
    sites = np.arange(10, 10 + 40_000 * 3, 3, dtype=np.int64)
    cold_team = gmap.project("chr1", sites, threads=4)
    solo = gmap.project("chr1", sites, threads=1)
    warm_team = gmap.project("chr1", sites, threads=4)
    for team in (cold_team, warm_team):
        np.testing.assert_array_equal(team.fallback_bp, solo.fallback_bp)
        np.testing.assert_allclose(team.intervals_morgans, solo.intervals_morgans, **TOL)
    bad = sites.copy()
    bad[30_000] = bad[29_999]
    try:
        gmap.project("chr1", bad, threads=4)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unsorted marker bp at threads=4")


def check_ancestry():
    rng = np.random.default_rng(701)
    length, k, n = 64, 4, 12
    panel = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    gaps = np.full(length - 1, 0.01, dtype=np.float64)
    gaps[::5] = 0.0
    log_gl = -rng.exponential(1.5, size=(n, length, 3))
    weights = np.array([1.0, 2.0, 3.0, 1.5], dtype=np.float64)
    sites = np.array([0, 7, 19, 31, length - 1], dtype=np.int64)
    cold_team = ancestry.paint(panel, gaps, log_gl, weights, 1.2, sites=sites, threads=4)
    solo = ancestry.paint(panel, gaps, log_gl, weights, 1.2, sites=sites, threads=1)
    warm_team = ancestry.paint(panel, gaps, log_gl, weights, 1.2, sites=sites, threads=4)
    for team in (cold_team, warm_team):
        np.testing.assert_allclose(team.log_likelihood, solo.log_likelihood, **TOL)
        np.testing.assert_allclose(team.genotype_probability, solo.genotype_probability, **TOL)
        np.testing.assert_allclose(team.redraw_probability, solo.redraw_probability, **TOL)
        np.testing.assert_allclose(team.pair_probability, solo.pair_probability, **TOL)
    impossible = log_gl.copy()
    impossible[-1, 5, :] = -math.inf
    try:
        ancestry.paint(panel, gaps, impossible, weights, 1.2, sites=sites, threads=4)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for impossible evidence at threads=4")


def check_continuity():
    rng = np.random.default_rng(702)
    n, width, r = 16, 19, 4
    blocks = []
    for _ in range(width):
        raw = -rng.exponential(1.0, size=(n, r, r))
        blocks.append(0.5 * (raw + np.swapaxes(raw, 1, 2)))
    paths_a = np.tile(np.array([[0], [1], [2]], dtype=np.int64), (1, width))
    paths_b = np.tile(np.array([[0], [2], [3]], dtype=np.int64), (1, width))
    reset = np.full(width - 1, 0.15, dtype=np.float64)
    cold_ll = continuity.path_log_likelihood(blocks, paths_a, reset, threads=4)
    cold_cmp = continuity.compare_paths(blocks, [paths_a, paths_b], reset, [1.0, 1.0], threads=4)
    solo_ll = continuity.path_log_likelihood(blocks, paths_a, reset, threads=1)
    solo_cmp = continuity.compare_paths(blocks, [paths_a, paths_b], reset, [1.0, 1.0], threads=1)
    warm_ll = continuity.path_log_likelihood(blocks, paths_a, reset, threads=4)
    warm_cmp = continuity.compare_paths(blocks, [paths_a, paths_b], reset, [1.0, 1.0], threads=4)
    for team_ll, team_cmp in ((cold_ll, cold_cmp), (warm_ll, warm_cmp)):
        np.testing.assert_allclose(team_ll, solo_ll, **TOL)
        np.testing.assert_allclose(team_cmp.panel_probability, solo_cmp.panel_probability, **TOL)
        np.testing.assert_allclose(team_cmp.panel_log_likelihood, solo_cmp.panel_log_likelihood, **TOL)
    bad_blocks = [b.copy() for b in blocks]
    bad_blocks[-1][-1, 1, 1] = math.nan
    try:
        continuity.path_log_likelihood(bad_blocks, paths_a, reset, threads=4)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for NaN evidence at threads=4")


def check_parents():
    rng = np.random.default_rng(703)
    for m, k in ((64, 8), (80, 1)):
        raw = -rng.exponential(2.0, size=(k, k))
        evidence = 0.5 * (raw + raw.T)
        gametes = rng.uniform(0.01, 2.0, size=(m, k))
        population = rng.uniform(0.1, 1.0, size=k)
        prior = np.array([0.2, 0.3, 0.5], dtype=np.float64)
        cold_team = parents.parent_support(evidence, gametes, population, prior, anchor=3, threads=4)
        solo = parents.parent_support(evidence, gametes, population, prior, anchor=3, threads=1)
        warm_team = parents.parent_support(evidence, gametes, population, prior, anchor=3, threads=4)
        for team in (cold_team, warm_team):
            np.testing.assert_allclose(team.count_probability, solo.count_probability, **TOL)
            np.testing.assert_allclose(team.single_probability, solo.single_probability, **TOL)
            np.testing.assert_allclose(team.presence_probability, solo.presence_probability, **TOL)
            np.testing.assert_allclose(team.pair_probability, solo.pair_probability, **TOL)


def check_scoring():
    rng = np.random.default_rng(704)
    n, length = 24, 40
    truth = rng.integers(0, 2, size=(n, length, 2), dtype=np.int8)
    calls = truth.copy()
    calls[:, 10:15, :] = calls[:, 10:15, ::-1]
    calls[::3, 5, :] = -1
    weights = rng.uniform(0.05, 1.0, size=(n, length, 3))
    phased = rng.integers(0, 2, size=(n, length)).astype(bool)
    breaks = np.zeros((n, length - 1), dtype=bool)
    breaks[:, 19] = True
    cold_team = scoring.score_diploids(truth, calls, weights, phased, breaks, threads=4)
    solo = scoring.score_diploids(truth, calls, weights, phased, breaks, threads=1)
    warm_team = scoring.score_diploids(truth, calls, weights, phased, breaks, threads=4)
    for team in (cold_team, warm_team):
        for field in (
            "genotypes", "called_genotypes", "missing_genotypes", "genotype_errors",
            "truth_hets", "correct_hets", "phased_hets", "scored_sets", "phase_site_errors",
            "truth_pairs", "covered_pairs", "pair_switches", "comparisons", "switches",
        ):
            assert getattr(team, field) == getattr(solo, field), field
        np.testing.assert_allclose(team.genotype_brier_sum, solo.genotype_brier_sum, **TOL)
    bad_weights = weights.copy()
    bad_weights[-1, -1, 0] = math.inf
    try:
        scoring.score_diploids(truth, calls, bad_weights, phased, breaks, threads=4)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for infinite weight at threads=4")


def check_simulation():
    rng = np.random.default_rng(705)
    length = 128
    founders = {f"F{i}": rng.integers(0, 2, size=(length, 2), dtype=np.int8) for i in range(4)}
    f1 = [(f"A{i}", f"F{i % 2}", f"F{2 + (i % 2)}") for i in range(6)]
    f2 = [(f"B{i}", f"A{i}", f"A{(i + 1) % 6}") for i in range(5)]
    offspring = f1 + f2
    observed = [
        ("A0", "s0", 4.0),
        ("A1", "s1", 6.0),
        ("B0", "s2", [dict(read_bp=10, fragment_bp=30, depth=3.0)]),
        ("B1", "s3", 5.0),
        ("B2", "s4", 3.0),
        ("B3", "s5", 2.0),
    ]
    design = dict(
        seed=705, replicate=2, contig="chr1",
        positions_bp=np.arange(1, length + 1, dtype=np.int64) * 10,
        intervals_morgans=np.full(length - 1, 0.01, dtype=np.float64),
        founders=founders, offspring=offspring, observed=observed, error_rate=0.02,
    )
    cold_obs, cold_truth = simulation.simulate_cross(**design, threads=4)
    solo_obs, solo_truth = simulation.simulate_cross(**design, threads=1)
    warm_obs, warm_truth = simulation.simulate_cross(**design, threads=4)
    for team_obs, team_truth in ((cold_obs, cold_truth), (warm_obs, warm_truth)):
        np.testing.assert_array_equal(team_obs.ad, solo_obs.ad)
        np.testing.assert_array_equal(team_truth.alleles, solo_truth.alleles)
        np.testing.assert_array_equal(team_truth.origins, solo_truth.origins)
        np.testing.assert_array_equal(team_truth.start_copy, solo_truth.start_copy)


def check_transmission():
    rng = np.random.default_rng(706)
    length = 16
    gaps = np.full(length - 1, 0.02, dtype=np.float64)
    # Exercise all 3 tiling regimes: G >= team, H >= team & G < team, H < team & G < team
    for h_count, g_count in ((2, 12), (6, 2), (2, 3)):
        panels = rng.integers(0, 2, size=(h_count, 2, length), dtype=np.int8)
        likes = rng.uniform(0.05, 1.0, size=(g_count, length, 2))
        prior = np.ones(h_count, dtype=np.float64)
        cold_team = transmission_mod.transmission(panels, gaps, likes, prior, threads=4)
        solo = transmission_mod.transmission(panels, gaps, likes, prior, threads=1)
        warm_team = transmission_mod.transmission(panels, gaps, likes, prior, threads=4)
        for team in (cold_team, warm_team):
            np.testing.assert_allclose(team.panel_probability, solo.panel_probability, **TOL)
            np.testing.assert_allclose(team.panel_log_likelihood, solo.panel_log_likelihood, **TOL)
            np.testing.assert_allclose(team.change_probability, solo.change_probability, **TOL)
            for row_t, row_s in zip(team.conditional_change, solo.conditional_change, strict=True):
                np.testing.assert_allclose(row_t, row_s, **TOL)
    bad_likes = rng.uniform(0.1, 1.0, size=(12, length, 2))
    bad_likes[-1, -1, 1] = math.nan
    try:
        transmission_mod.transmission(
            rng.integers(0, 2, size=(2, 2, length), dtype=np.int8), gaps, bad_likes, [1.0, 1.0], threads=4,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for NaN likelihood at threads=4")


# Sequential checks (cold + warm) for all 7 modules
checks = (
    check_genetic_map,
    check_ancestry,
    check_continuity,
    check_parents,
    check_scoring,
    check_simulation,
    check_transmission,
)
for fn in checks:
    fn()

# Concurrent cross-module invocation under NUMBA_NUM_THREADS=1 (NodeBudget contention scenario)
with ThreadPoolExecutor(max_workers=4) as pool:
    futs = [pool.submit(fn) for fn in checks]
    for fut in futs:
        fut.result()

assert numba.get_num_threads() == 1
print("ALL_SEVEN_PASSED")
"""


def test_m1_m3_threads_4_after_bootstrap_configure_matches_serial(tmp_path: Path) -> None:
    """Every M1-M3 module must run cleanly at threads=4 after bootstrap.configure() sets NUMBA_NUM_THREADS=1."""
    env = os.environ.copy()
    # Ensure a clean start so bootstrap.configure() succeeds in the child interpreter.
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "BLOSC_NTHREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        env[key] = "1"
    env["NUMBA_THREADING_LAYER"] = "omp"
    env["NUMBA_DISABLE_INTEL_SVML"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_CHECK, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "ALL_SEVEN_PASSED" in proc.stdout
