"""Regression tests for v4.47.0 science/{pedigree,phase,recombination}/ fixes (I47-05).

Covers:
- ACT-17 (B-L1, T2-35): bounded two-sided half-mass step cap ``_MAX_HALF_MASS_STEPS`` in
  ``switch_refine._resolve_orient_distances`` (linear scaling on adversarial witnesses, mirror symmetry,
  exact sparse-distance jumps, fallback to nearest single-sided bin or 0.5).
- ACT-28 (B-N1, B-N2, T2-38): exact 8-pass LSD radix argsort ``directional._radix_argsort_f64`` and
  in-place introselect median ``directional._median_introselect_inplace`` / ``_bfprt_select_inplace``.
- ACT-37 (B-N3): ``phase.model.LabelModel.__init__`` precomputed ``release_order`` + reusable mask on deep DAGs.
- ACT-54 (B-L2, B-L3): 4-pass LSD radix sort in ``preprocessing.occupancy`` (sparse ``width > 256``) and
  ``heapq`` sweep-line component filter in ``site_error.fit_site_error`` when ``not comp_disjoint``.
- T2-36: ``recombination.junctions._best_pairing_scores`` rejects negative/bool ``max_pairing_loci`` and
  returns empty pairings for ``max_pairing_loci < 2``.
- T2-37: ``pedigree.budget.scan.observed`` ``X_SINGLE_IN_BEST_PAIR`` when ``best[c] == 2.0`` and Phase-3
  found a partner, plus ``int64`` widening of ``lb_res``.
- AUDIT-07 §3.2: explicit ``kind="mergesort"`` on sparse sorts in ``cluster.signatures`` and
  ``preprocessing.boundaries``.
- LINEAR-RAM wins: ``uint8`` ``odd`` in ``recombination/junctions.py`` and exact checkpointed chunking of
  ``post_g`` / lazy ``z_gp`` in ``gauge_fb.py`` / ``switch_refine.py`` / ``release.py``.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import math
from pathlib import Path
import re
import time
from types import SimpleNamespace

from numba import njit
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.phase import PhaseRates
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.science.pedigree.budget import cluster, directional, parameters as ped_params, preprocessing, scan
from haplotype_reconstruction.science.pedigree.kernels import budget as ped_budget_kernels
from haplotype_reconstruction.science.phase import (
    gauge_fb,
    model as phase_model,
    release as phase_release,
    release_kernels as rkernels,
    site_error,
    switch_refine,
)
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.phase.transitions import NEG
from haplotype_reconstruction.science.recombination import junctions
from haplotype_reconstruction.science.recombination.parameters import JunctionParameters

install_signature_guard()

# Tolerances well above float64 rounding/reduction ULP drift (~1e-15) and far below decision thresholds (AGENTS.md §2.6).
RTOL = 1e-9
ATOL = 1e-10
REPO_ROOT = Path(__file__).resolve().parents[3]


@njit
def _wrap_radix_argsort_f64(keys):
    return directional._radix_argsort_f64(keys)


@njit
def _wrap_median_introselect(arr):
    return directional._median_introselect_inplace(arr)


@njit
def _wrap_bfprt_select(arr, lo, hi, k):
    directional._bfprt_select_inplace(arr, lo, hi, k)
    return arr[k]


@njit
def _wrap_radix_sort_u32(keys):
    n = keys.shape[0]
    scratch = np.empty(n, np.int64)
    counts = np.empty(256, np.int64)
    preprocessing._radix_sort_u32_inplace(keys, scratch, counts, n)
    return keys


def _musser_killer(n: int) -> np.ndarray:
    """Anti-median-of-3 permutation forcing Theta(n^2) on unprotected median-of-3 quicksort/quickselect."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    k = n // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(k):
        out[2 * i] = float(i + 1)
        out[2 * i + 1] = float(i + k + 1)
    if n & 1:
        out[n - 1] = float(k + 1)
    # Place largest at mid/end pattern mimicking Musser's alternating adversary.
    out[::2] = np.arange(1, len(out[::2]) + 1, dtype=np.float64)
    out[1::2] = np.arange(len(out[::2]) + 1, n + 1, dtype=np.float64)
    return out


# --------------------------------------------------------------------------- ACT-28: radix argsort & introselect


def test_act28_radix_argsort_f64_exact_vs_mergesort():
    rng = np.random.default_rng(44701)
    special = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            np.inf,
            -np.inf,
            np.nan,
            -np.nan,
            np.finfo(np.float64).smallest_subnormal,
            -np.finfo(np.float64).smallest_subnormal,
            np.finfo(np.float64).max,
            -np.finfo(np.float64).max,
            0.0,
            -0.0,
            np.nan,
            np.uint64(0x7FF8000000000007).view(np.float64),
            np.uint64(0xFFF8000000000003).view(np.float64),
            -1e-300,
            1e-300,
            -0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    assert_array_equal(_wrap_radix_argsort_f64(special), np.argsort(special, kind="mergesort"))
    assert_array_equal(_wrap_radix_argsort_f64(special[::-1].copy()), np.argsort(special[::-1], kind="mergesort"))

    # Pad special with ties past _RADIX_ARGSORT_THRESHOLD so the 8-pass radix loop exercises all edge values.
    padded = np.concatenate([special, special, np.zeros(20), -np.zeros(20), np.full(15, -3.5), np.full(15, np.nan)])
    assert_array_equal(_wrap_radix_argsort_f64(padded), np.argsort(padded, kind="mergesort"))

    for n in (0, 1, 2, 3, 15, 31, 32, 33, 64, 255, 256, 257, 1000):
        arr = rng.normal(0.0, 10.0, size=n).astype(np.float64)
        assert_array_equal(_wrap_radix_argsort_f64(arr), np.argsort(arr, kind="mergesort"))
        # Heavy ties + signed zeros
        tied = rng.choice(np.array([-2.0, -0.0, 0.0, 0.0, 1.5, np.inf, -np.inf, np.nan]), size=n)
        assert_array_equal(_wrap_radix_argsort_f64(tied), np.argsort(tied, kind="mergesort"))
        # All-equal (exercises skip-pass fast path)
        eq = np.full(n, -42.25, dtype=np.float64)
        assert_array_equal(_wrap_radix_argsort_f64(eq), np.argsort(eq, kind="mergesort"))
        # Reverse-sorted single-byte differences
        rev = np.arange(n, 0, -1, dtype=np.float64) * 1e-6 - 0.5
        assert_array_equal(_wrap_radix_argsort_f64(rev), np.argsort(rev, kind="mergesort"))

    killer = _musser_killer(20_000)
    t0 = time.perf_counter()
    got_k = _wrap_radix_argsort_f64(killer)
    assert time.perf_counter() - t0 < 2.0
    assert_array_equal(got_k, np.argsort(killer, kind="mergesort"))


def test_act28_introselect_median_and_bfprt():
    rng = np.random.default_rng(44702)
    assert math.isnan(float(_wrap_median_introselect(np.empty(0, dtype=np.float64))))
    for bad in (
        np.array([np.nan]),
        np.array([1.0, np.nan, 2.0]),
        np.array([np.nan, 0.0, -0.0, 5.0]),
    ):
        assert math.isnan(float(_wrap_median_introselect(bad.copy())))

    for n in (1, 2, 3, 4, 5, 6, 15, 16, 17, 31, 32, 33, 64, 100, 101, 500, 501):
        for arr in (
            rng.normal(0.0, 5.0, size=n).astype(np.float64),
            np.full(n, 7.25, dtype=np.float64),
            rng.choice(np.array([-1.0, 1.0]), size=n),
            np.arange(n, dtype=np.float64),
            np.arange(n, 0, -1, dtype=np.float64),
            np.concatenate([np.arange(n // 2), np.arange(n - n // 2, 0, -1)]).astype(np.float64),  # organ-pipe
            rng.choice(np.array([-0.0, 0.0, -1e-12, 1e-12]), size=n),
        ):
            ref = float(np.median(arr))
            got = float(_wrap_median_introselect(arr.copy()))
            # Exact match for odd order statistic; RTOL/ATOL guards only float64 averaging on even lengths.
            assert_allclose(got, ref, rtol=RTOL, atol=ATOL)

    # Infinite values
    assert _wrap_median_introselect(np.array([-np.inf, 1.0, np.inf])) == 1.0
    assert math.isinf(float(_wrap_median_introselect(np.array([np.inf, np.inf]))))
    assert math.isnan(float(_wrap_median_introselect(np.array([-np.inf, np.inf]))))

    # Direct BFPRT verification across slices and arbitrary k, checking partition invariant.
    for n in (1, 2, 5, 16, 17, 25, 63, 128, 257):
        base = rng.normal(0.0, 3.0, size=n + 6).astype(np.float64)
        base[3 : n + 3] = rng.choice(np.concatenate([base[3 : n + 3], np.zeros(5), np.full(5, 1.25)]), size=n)
        for k_rel in (0, n // 2, n - 1, int(rng.integers(0, n))):
            work = base.copy()
            got = float(_wrap_bfprt_select(work, 3, 3 + n, 3 + k_rel))
            ref_sorted = np.sort(base[3 : 3 + n])
            # Exact: selection returns an unmodified input element equal to ref_sorted[k_rel].
            assert got == float(ref_sorted[k_rel])
            sub = work[3 : 3 + n]
            assert np.all(sub[:k_rel] <= sub[k_rel])
            assert np.all(sub[k_rel + 1 :] >= sub[k_rel])
            assert_array_equal(work[:3], base[:3])
            assert_array_equal(work[3 + n :], base[3 + n :])

    # Adversarial median-of-3 killer and fast runtime.
    for n in (20_000, 20_001):
        killer = _musser_killer(n)
        ref = float(np.median(killer))
        t0 = time.perf_counter()
        got = float(_wrap_median_introselect(killer.copy()))
        assert time.perf_counter() - t0 < 2.0
        assert_allclose(got, ref, rtol=RTOL, atol=ATOL)


def test_act28_absence_core_smoke():
    rng = np.random.default_rng(44703)
    n, b = 12, 30
    raw = rng.integers(0, 4, size=(n, b, 2), dtype=np.int16)
    ends = np.array([15, b], dtype=np.int64)
    d = np.zeros((n, n, 8), dtype=np.int32)
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j, ped_params.D_KNOWN] = b
                d[i, j, ped_params.D_INCOMPATIBLE] = int(rng.integers(1, 8))
    edges = np.full((n, 2), -1, dtype=np.int32)
    trees = np.zeros((2, 3, 4), dtype=np.float64)
    trees[:, :, 0] = -1.0  # leaf nodes returning 0.0
    trees[:, 0, 1] = 0.1
    er = directional.error_rates(raw, ends)
    out = directional._absence_core(d, raw, ends, edges, 0.0, trees, er)
    assert out.shape == (n,)
    assert np.all(np.isfinite(out))


# --------------------------------------------------------------------------- ACT-54 (B-L2) & §3.2 sparse sorts


def test_act54_b_l2_sparse_radix_sort_and_mergesort_paths():
    rng = np.random.default_rng(44704)
    for n in (0, 1, 2, 17, 255, 256, 257, 1500):
        arr = rng.integers(0, 0x80000000, size=n, dtype=np.int64)
        if n >= 4:
            arr[0] = 0
            arr[1] = 0x7FFF7FFF
            arr[2] = 0xFFFFFFFF
            arr[3] = 0x7FFF7FFF
        assert_array_equal(_wrap_radix_sort_u32(arr.copy()), np.sort(arr))
        eq = np.full(n, (300 << 16) | 400, dtype=np.int64)
        assert_array_equal(_wrap_radix_sort_u32(eq.copy()), eq)

    # Sparse occupancy (width > 256, B_c = 400 > _RADIX_SORT_THRESHOLD = 256) incl. int16 max, ties, and -1.
    n_s, b_c = 5, 400
    raw = rng.integers(250, 320, size=(n_s, b_c, 2), dtype=np.int16)
    raw[0, :350, 0] = 32767
    raw[0, :350, 1] = 299
    raw[1, :350, 0] = 299
    raw[1, :350, 1] = 32767
    raw[2, :, :] = -1
    raw[3, :200] = (300, 301)
    raw[3, 200:] = (302, 303)  # exact mode tie
    ends = np.array([b_c], dtype=np.int64)
    flat_got, reuse_got = preprocessing.occupancy(raw, ends)

    # Pure-Python reference (D09-08: exact distributional allele-sharing overlap)
    used = np.zeros(n_s)
    dev = np.zeros(n_s)
    dists: list[dict[tuple[int, int], float]] = []
    for i in range(n_s):
        cnts: dict[tuple[int, int], int] = {}
        tot = 0
        for j in range(b_c):
            u, v = int(raw[i, j, 0]), int(raw[i, j, 1])
            if min(u, v) < 0:
                continue
            key = (min(u, v), max(u, v))
            cnts[key] = cnts.get(key, 0) + 1
            tot += 1
        used[i] = tot
        if tot == 0:
            dists.append({})
            continue
        hi = max(cnts.values())
        dev[i] = tot - hi
        dists.append({k: c / tot for k, c in cnts.items()})
    flat_ref = used / b_c * np.exp(-25.0 * dev / np.maximum(used, 1.0))
    tog = np.zeros((n_s, n_s))
    avail = np.zeros((n_s, n_s))
    for i in range(n_s):
        if not dists[i]:
            continue
        for j in range(i + 1):
            if not dists[j]:
                continue
            avail[i, j] += b_c
            if i == j:
                ov = sum(p for (u, v), p in dists[i].items() if u == v)
            else:
                ov = sum(
                    pi * pj
                    for (a, b0), pi in dists[i].items()
                    for (p, q), pj in dists[j].items()
                    if a in (p, q) or b0 in (p, q)
                )
            tog[i, j] += b_c * ov
    reuse_ref = np.zeros(n_s)
    for i in range(n_s):
        for j in range(i + 1):
            w = flat_ref[i] if i == j else flat_ref[i] * flat_ref[j]
            val = w * (tog[i, j] / max(avail[i, j], 1.0)) ** 4
            reuse_ref[i] = max(reuse_ref[i], val)
            if j < i:
                reuse_ref[j] = max(reuse_ref[j], val)
    assert_allclose(flat_got, flat_ref, rtol=RTOL, atol=ATOL)
    assert_allclose(reuse_got, reuse_ref, rtol=RTOL, atol=ATOL)

    # Sparse boundaries & cluster.signatures (width > 256)
    z_sp = np.where(raw < 0, np.int16(-1), (raw % 7).astype(np.int16))
    z_sp[:, 1] = (raw[:, 1] % 7).astype(np.int16)
    keep, lens = preprocessing.boundaries(z_sp[:, :10].copy(), raw[:, :10].copy(), np.array([10], dtype=np.int64))
    assert bool(keep[0]) and int(lens[0]) == int(keep.sum())
    bad_z = z_sp[:, :4].copy()
    bad_r = raw[:, :4].copy()
    bad_r[0, 0] = (300, 301)
    bad_r[1, 0] = (300, 302)
    bad_z[0, 0] = (1, 2)
    bad_z[1, 0] = (3, 4)
    with pytest.raises(ValueError, match="per-bin function"):
        preprocessing.boundaries(bad_z, bad_r, np.array([4], dtype=np.int64))

    sigs_out = cluster.signatures(raw[:, :20].copy())
    assert sigs_out.shape[0] == n_s and np.all(np.isfinite(sigs_out))

    # Zero bare .sort() or argsort() without kind= across cluster/preprocessing/directional.
    for rel in (
        "haplotype_reconstruction/science/pedigree/budget/cluster.py",
        "haplotype_reconstruction/science/pedigree/budget/preprocessing.py",
        "haplotype_reconstruction/science/pedigree/budget/directional.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("sort", "argsort"):
                    kw_names = {kw.arg for kw in node.keywords}
                    assert "kind" in kw_names, f"{rel}:{node.lineno} bare {node.func.attr}() without kind="


# --------------------------------------------------------------------------- T2-37: scan.py


def test_t2_37_scan_single_in_best_pair_and_int64_lb_res():
    n, b = 6, 20
    pair = np.full((n, 2), -1, dtype=np.int32)
    d = np.zeros((n, n, 8), dtype=np.int32)
    # Disjoint (child, donor) pairs so each child c has a single positive-score candidate j.
    for c, j in ((0, 1), (2, 3), (4, 5)):
        d[c, j, ped_params.D_KNOWN] = 20
        d[c, j, ped_params.D_INCOMPATIBLE] = 0
        d[c, j, ped_params.D_LONGEST_TRACT] = 20
        d[c, j, ped_params.D_EXPOSED] = 20
        d[j, c, ped_params.D_KNOWN] = 20
        d[j, c, ped_params.D_INCOMPATIBLE] = 5
    best = np.array([2.0, 2.0, 2.0, 2.0, 0.4, 2.0], dtype=np.float64)
    second = np.array([2.0, 2.0, 2.0, 2.0, 0.8, 2.0], dtype=np.float64)
    containing = np.full((n, n), 2.0, dtype=np.float64)
    containing[0, 1] = 0.25  # Phase 3 found valid partner while best[0] == 2.0 -> 1.0
    containing[2, 3] = 2.0   # No valid partner found -> must stay 0.0
    containing[4, 5] = 0.5   # > best[4] = 0.4 -> must stay 0.0
    err = np.zeros(n, dtype=np.float64)
    cov = np.ones(n, dtype=np.float64)
    x = scan.observed(pair, d, best, second, containing, err, cov, b, 1)
    assert int(x[0, ped_params.X_SINGLE_DONOR]) == 1
    assert x[0, ped_params.X_SINGLE_IN_BEST_PAIR] == 1.0  # exact: 0/1 indicator
    assert int(x[2, ped_params.X_SINGLE_DONOR]) == 3
    assert x[2, ped_params.X_SINGLE_IN_BEST_PAIR] == 0.0  # exact: 0/1 indicator
    assert int(x[4, ped_params.X_SINGLE_DONOR]) == 5
    # D09-10: smooth exponential decay exp(-100 * (containing - best)) across the best-pair tie boundary.
    assert_allclose(x[4, ped_params.X_SINGLE_IN_BEST_PAIR], math.exp(-100.0 * (0.5 - 0.4)), rtol=RTOL, atol=ATOL)

    # Confirm lb_res subtraction at scan.py widens all three operands to np.int64 (no int32 wrap at > 2^30).
    scan_src = (REPO_ROOT / "haplotype_reconstruction/science/pedigree/budget/scan.py").read_text(encoding="utf-8")
    assert "lb_res = np.int64(lb_m) - np.int64(a_tr[t]) - np.int64(lq_tr)" in scan_src
    lb_m = np.int32(0)
    a_tr = np.int32(1_500_000_000)
    lq_tr = np.int32(1_500_000_000)
    widened = np.int64(lb_m) - np.int64(a_tr) - np.int64(lq_tr)
    assert widened == np.int64(-3_000_000_000) and widened < 0


# --------------------------------------------------------------------------- ACT-37: model.py deep DAG


@pytest.mark.parametrize("reverse", [False, True])
def test_act37_label_model_deep_dag_desc_and_reads(reverse: bool):
    rng = np.random.default_rng(44705)
    for kind in ("chain", "inbred"):
        n_samp, b_bins, s_cnt = 120, 4, 3
        par = np.full((n_samp, 2), -1, dtype=np.int64)
        if kind == "chain":
            for i in range(1, n_samp):
                par[i, 0] = i - 1
        else:
            for i in range(2, n_samp):
                par[i, 0] = int(rng.integers(max(0, i - 4), i))
                if rng.random() < 0.7:
                    par[i, 1] = int(rng.integers(max(0, i - 6), i))
        e_arr = np.zeros((n_samp, s_cnt, s_cnt, b_bins), dtype=np.float64)
        rates = PhaseRates(np.full(b_bins - 1, 0.05), np.full(b_bins - 1, 1e-3), np.full(b_bins - 1, 1e-6), np.full(b_bins - 1, 0.5))
        cfg = PhaseParameters(set_posterior=0.99, phase_posterior=0.99)
        mdl = phase_model.LabelModel(e_arr, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg, reverse=reverse)

        children = [[] for _ in range(n_samp)]
        for c in range(n_samp):
            for k in (0, 1):
                if par[c, k] >= 0:
                    children[int(par[c, k])].append(2 * c + k)
        depth = phase_model.pedigree_depths(par)
        for i in range(n_samp):
            seen, stack = set(), [i]
            while stack:
                u = stack.pop()
                for t in children[u]:
                    c = t // 2
                    if c not in seen:
                        seen.add(c)
                        stack.append(c)
            ref_desc = np.asarray(sorted(seen, key=lambda x: mdl.rank[x]), dtype=np.int64)
            ref_rel = np.asarray(sorted(seen, key=lambda x: (depth[x], x)), dtype=np.int64)
            rows = np.concatenate(([i], ref_desc)).astype(np.int64)
            linked = np.concatenate((rows, par[rows].ravel()))
            ref_reads = np.unique(linked[linked >= 0])
            assert mdl.desc[i].dtype == np.int64
            assert mdl.release_desc[i].dtype == np.int64
            assert mdl.reads[i].dtype == np.int64
            assert_array_equal(mdl.desc[i], ref_desc)
            assert_array_equal(mdl.release_desc[i], ref_rel)
            assert_array_equal(mdl.reads[i], ref_reads)
            if i == 0 and kind == "chain":
                assert len(seen) * len(seen).bit_length() >= n_samp
                assert mdl.desc[i] is not mdl.release_desc[i]


# --------------------------------------------------------------------------- ACT-54 (B-L3): site_error sweep-line


def test_act54_b_l3_site_error_overlapping_sweepline(monkeypatch):
    rng = np.random.default_rng(44706)
    n_samp = 3

    def _comp(ppos, val):
        p = np.asarray(ppos, dtype=np.int64)
        edges = np.array([p[0], p[-1] + 1], dtype=np.float64)
        return SimpleNamespace(
            bins=SimpleNamespace(n_bins=1, edges=edges),
            panel=SimpleNamespace(positions=p, released=np.full((2, len(p)), val, dtype=np.int8)),
            states=SimpleNamespace(n_states=2, classes=((0,), (1,))),
            pair_states=np.zeros((n_samp, 1, 1, 2), dtype=np.int64),
            pair_masses=np.full((n_samp, 1, 1), 0.9, dtype=np.float64),
            eligible=np.ones(n_samp, dtype=bool),
        )

    # 300 disjoint components + 1 nested overlap + 1 endpoint-sharing pair + out-of-order components.
    comps = [_comp([1000 * c + 10, 1000 * c + 20], c % 2) for c in range(300)]
    # Insert overlapping component (index 300 > 5) overwriting component 5's bp 5010 & spanning through comp 7.
    comps.append(_comp([5010, 5020, 6010, 7010], 0))
    # Insert earlier-starting overlap (index 301) touching comp 200 at endpoint 200020.
    comps.append(_comp([200020, 200030], 1))
    # Insert a component completely before all blocks and one completely between blocks.
    comps.append(_comp([1, 2], 1))
    painting = SimpleNamespace(
        sample_ids=tuple(f"s{i}" for i in range(n_samp)),
        components=comps,
        robustness_epsilon=0.01,
        allele_misread=0.0,
    )
    positions = np.array(sorted({1000 * c + 10 for c in range(300)} | {5020, 200020, 200030, 500000}), dtype=np.int64)
    n_sites = len(positions)
    counts = rng.integers(0, 6, size=(n_samp, n_sites, 2), dtype=np.int64)
    cohort = np.full((n_samp, n_sites, 2), 0.25, dtype=np.float64)
    eligible = np.ones(n_samp, dtype=bool)
    read_model = SimpleNamespace(
        error_and_heterozygote=lambda: (np.full(n_samp, 0.01), np.full(n_samp, 0.5)),
        heterozygote_inverse_concentration=0.0,
    )
    params = PhaseParameters()
    miss_list = [0.05 if i % 7 == 0 else 0.0 for i in range(n_sites)]

    orig_project = site_error._project
    seen_lens: list[int] = []

    def _spy_project(pnt, pos_blk, *, components=None):
        assert components is not None, "overlapping sweep-line must pass filtered components, not None"
        seen_lens.append(len(components))
        got_w, got_e = orig_project(pnt, pos_blk, components=components)
        ref_w, ref_e = orig_project(pnt, pos_blk, components=None)
        # Exact: identical component order and overwrite semantics.
        assert got_e == ref_e
        assert_array_equal(got_w, ref_w)
        return got_w, got_e

    monkeypatch.setattr(site_error, "SITE_ERROR_BATCH", 8)
    monkeypatch.setattr(site_error, "_project", _spy_project)
    fit = site_error.fit_site_error(painting, positions, counts, cohort, eligible, read_model, params, map, miss=miss_list)
    assert len(seen_lens) == math.ceil(n_sites / 8)
    assert max(seen_lens) <= 10  # far below len(comps) == 303
    assert fit.direction.shape == (n_sites,)

    # Empty positions edge case.
    empty_fit = site_error.fit_site_error(
        painting, np.empty(0, dtype=np.int64), np.empty((n_samp, 0, 2), dtype=np.int64),
        np.empty((n_samp, 0, 2), dtype=np.float64), eligible, read_model, params, map,
    )
    assert empty_fit.direction.shape == (0,)


# --------------------------------------------------------------------------- ACT-17: switch_refine half-mass cap


def test_act17_orient_half_mass_cap_mirror_and_linear_scaling():
    assert switch_refine._MAX_HALF_MASS_STEPS == 256

    # 1. Sparse match at d = 2,000 across empty bins still resolves smoothly without underflow (D10-17).
    b_sp = 5000
    posts_sp = np.zeros((b_sp, 3, 3), dtype=np.float64)
    posts_sp[:, 1, 2] = 1.0
    posts_sp[2500 - 2000, 0, 1] = 6e-13
    posts_sp[2500 + 2000, 0, 1] = 6e-13
    z_sp = np.zeros((1, 3, 3), dtype=np.float64)
    z_sp[0, 0, 1] = z_sp[0, 1, 0] = 0.5
    out_sp = switch_refine.orient_zone_slice_from_posts(z_sp, posts_sp, np.array([2500], dtype=np.int64), ())
    prior = switch_refine._ORIENT_PRIOR_MASS
    exp_sp = (6e-13 + 0.5 * prior) / (6e-13 + prior)
    assert_allclose(out_sp[0, 0, 1], exp_sp, rtol=RTOL, atol=ATOL)

    # 2. Symmetric unequal-mass bins at d = 5 combine smoothly with conjugate prior mass (D10-17).
    posts_t = np.zeros((20, 3, 3), dtype=np.float64)
    posts_t[:, 1, 2] = 1.0
    m1, m2 = 9.9e-13, 4.995e-13
    posts_t[5, 0, 1] = m1
    posts_t[15, 0, 1] = m2
    out_t = switch_refine.orient_zone_slice_from_posts(z_sp, posts_t, np.array([10], dtype=np.int64), ())
    w1, w2 = m1 * (m1 / (m1 + prior)), m2 * (m2 / (m2 + prior))
    p1, p2 = (m1 + 0.5 * prior) / (m1 + prior), (m2 + 0.5 * prior) / (m2 + prior)
    assert_allclose(out_t[0, 0, 1], (w1 * p1 + w2 * p2) / (w1 + w2), rtol=RTOL, atol=ATOL)

    # 3. D10-17 continuous pooling eliminates the 256-bin cap truncation: nearest populated bins dominate smoothly.
    cap = switch_refine._MAX_HALF_MASS_STEPS
    b_cap = 2 * (cap + 120) + 1
    mid = b_cap // 2
    posts_c = np.zeros((b_cap, 3, 3), dtype=np.float64)
    posts_c[:, 1, 2] = 1.0
    posts_c[0, 0, 1] = 0.99e-12
    for d in range(1, cap + 20):
        posts_c[mid - d, 0, 1] = 0.55e-12
        posts_c[mid + d, 0, 1] = 0.44e-12
    posts_c[mid - (cap + 40), 0, 1] = 0.6e-12
    posts_c[mid + (cap + 40), 0, 1] = 0.6e-12
    out_c = switch_refine.orient_zone_slice_from_posts(z_sp, posts_c, np.array([mid], dtype=np.int64), ())
    m_l, m_r = 0.55e-12, 0.44e-12
    wl, wr = m_l * (m_l / (m_l + prior)), m_r * (m_r / (m_r + prior))
    pl, pr = (m_l + 0.5 * prior) / (m_l + prior), (m_r + 0.5 * prior) / (m_r + prior)
    exp_d1 = (wl * pl + wr * pr) / (wl + wr)
    assert_allclose(out_c[0, 0, 1], exp_d1, rtol=RTOL, atol=ATOL)
    # Adding a distant opposing bin at d = cap + 80 does not discontinuously override the nearer d = 1 evidence.
    posts_c[mid + (cap + 80), 1, 0] = 2e-12
    out_fb = switch_refine.orient_zone_slice_from_posts(z_sp, posts_c, np.array([mid], dtype=np.int64), ())
    assert_allclose(out_fb[0, 0, 1], exp_d1, rtol=RTOL, atol=ATOL)

    # 4. Strict mirror symmetry on T2-ADV F1 adversarial witness where the step cap fires.
    b_m = 900
    pm = np.zeros((b_m, 3, 3), dtype=np.float64)
    pm[:, 1, 2] = 1.0
    pm[: b_m // 2, 0, 1] = 0.35e-12
    pm[: b_m // 2, 1, 0] = 0.20e-12
    pm[b_m // 2 :, 0, 1] = 0.14e-12
    pm[b_m // 2 :, 1, 0] = 0.30e-12
    pm[b_m - 1, 0, 1] = 0.99e-12
    zm = np.zeros((b_m, 3, 3), dtype=np.float64)
    zm[:, 0, 1] = 0.3
    zm[:, 1, 0] = 0.7
    sbm = np.arange(b_m, dtype=np.int64)
    fwd = switch_refine.orient_zone_slice_from_posts(zm, pm, sbm, ())
    rev = switch_refine.orient_zone_slice_from_posts(zm[::-1].copy(), pm[::-1].copy(), sbm, ())
    assert_array_equal(rev, fwd[::-1])

    # 5. Linear runtime smoke on large T2-ADV F1 witness (B = 8,000).
    b_big = 8000
    pb = np.zeros((b_big, 3, 3), dtype=np.float64)
    pb[:, 1, 2] = 1.0
    pb[: b_big // 2, 0, 1] = 0.55e-12
    pb[b_big // 2 :, 0, 1] = 0.44e-12
    pb[b_big - 1, 0, 1] = 0.99e-12
    zb = np.zeros((b_big, 3, 3), dtype=np.float64)
    zb[:, 0, 1] = zb[:, 1, 0] = 0.5
    t0 = time.perf_counter()
    switch_refine.orient_zone_slice_from_posts(zb, pb, np.arange(b_big, dtype=np.int64), ())
    assert time.perf_counter() - t0 < 2.0


# --------------------------------------------------------------------------- T2-36 & uint8 odd: recombination


def test_t2_36_and_uint8_odd_in_junctions(monkeypatch):
    dec = np.ones((4, 6), dtype=np.bool_)
    odd_u8 = np.array(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 1],
            [1, 0, 1, 0, 1, 0],
        ],
        dtype=np.uint8,
    )
    loci = [dict(decidable=dec[i], odd=odd_u8[i]) for i in range(4)]
    po = np.array([0, 6], dtype=np.int64)
    pe = np.arange(6, dtype=np.int64)
    mixed = np.ones(4, dtype=np.int64)

    for bad in (-1, -5, True, False, np.bool_(True), np.int64(-2)):
        with pytest.raises(ValueError, match="max_pairing_loci"):
            junctions._best_pairing_scores(dec, loci, po, pe, mixed, max_pairing_loci=bad)
        with pytest.raises(ValueError, match="max_pairing_loci"):
            junctions._best_pairing_scores(dec[:0], [], po, pe, np.empty(0, dtype=np.int64), max_pairing_loci=bad)

    for tiny in (0, 1):
        bj, bs = junctions._best_pairing_scores(dec, loci, po, pe, mixed, max_pairing_loci=tiny)
        assert_array_equal(bj, np.full(4, -1, dtype=np.int64))
        assert_array_equal(bs, np.zeros(4, dtype=np.float64))  # exact: early-return zeros

    bj_ok, bs_ok = junctions._best_pairing_scores(dec, loci, po, pe, mixed, max_pairing_loci=4)
    assert np.any(bj_ok >= 0) and np.all(bs_ok >= 0.0)

    # Verify detect_junctions stores odd as uint8 (and toggles ^= 1 cleanly for double crossover on one edge).
    seen_loci: list = []
    orig_best = junctions._best_pairing_scores

    def _spy_best(dec_all, loc_list, *args, **kwargs):
        seen_loci.extend(loc_list)
        return orig_best(dec_all, loc_list, *args, **kwargs)

    monkeypatch.setattr(junctions, "_best_pairing_scores", _spy_best)
    # 2 parents x 2 children = 4 edges; both loci span both parents (minimum_parents=2).
    # Locus 0: edge 0 has 2 crossovers (even -> 0), edges 1 & 2 have 1 (odd -> 1), edge 3 has 0 -> [0, 1, 1, 0].
    # Locus 1: edges 0, 2, 3 have 1 crossover -> [1, 0, 1, 1].
    crossovers = np.array(
        [
            [100.0, 200.0, 0.0],
            [110.0, 210.0, 0.0],
            [500_000.0, 500_100.0, 0.0],
            [105.0, 205.0, 0.0],
            [105.0, 205.0, 0.0],
            [500_000.0, 500_100.0, 0.0],
            [500_000.0, 500_100.0, 0.0],
        ],
        dtype=np.float64,
    )
    crossover_offsets = np.array([0, 3, 4, 6, 7], dtype=np.int64)
    callable_spans = np.array(
        [[0.0, 1_000_000.0, 0.0]] * 4,
        dtype=np.float64,
    )
    callable_offsets = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    parents = np.array([0, 0, 1, 1], dtype=np.int64)
    children = np.array([2, 3, 4, 5], dtype=np.int64)
    names = ("p0", "p1", "c0", "c1", "c2", "c3")
    gmap = ChromosomeGeneticMap(
        contig="chr1",
        positions_bp=np.array([0.0, 1_000_000.0], dtype=np.float64),
        map_cm=np.array([0.0, 100.0], dtype=np.float64),
    )
    reported = crossovers[:, :2].astype(np.int64)
    res = junctions.detect_junctions(
        "chr1",
        names,
        parents,
        children,
        crossovers,
        crossover_offsets,
        reported,
        callable_spans,
        callable_offsets,
        JunctionParameters(minimum_parents=2),
        gmap,
    )
    assert len(res) == 2 and len(seen_loci) == 2
    for loc in seen_loci:
        assert loc["odd"].dtype == np.uint8
        assert set(np.unique(loc["odd"]).tolist()) <= {0, 1}
    assert_array_equal(seen_loci[0]["odd"], np.array([0, 1, 1, 0], dtype=np.uint8))
    assert_array_equal(seen_loci[1]["odd"], np.array([1, 0, 1, 1], dtype=np.uint8))


# --------------------------------------------------------------------------- LINEAR-RAM 8b: chunked zone FB


@pytest.mark.parametrize("W,G,kind0,kind1,force_log,collapse,chunk_w", [
    (1, 1, 0, 0, False, False, 1),
    (19, 1, 0, 0, False, True, 7),
    (19, 2, 1, 0, False, False, 6),
    (19, 2, 1, 1, False, True, 5),
    (19, 2, 1, 1, True, False, 5),
    (24, 2, 0, 1, False, False, 8),
    (25, 2, 0, 0, False, True, 8),
    (12, 2, 1, 0, False, False, 1),
    (12, 1, 0, 1, False, True, 20),
])
def test_linear_ram_chunked_zone_fb_matches_unchunked(
    W: int, G: int, kind0: int, kind1: int, force_log: bool, collapse: bool, chunk_w: int
):
    rng = np.random.default_rng(44710 + 31 * W + 7 * G + 3 * kind0 + kind1 + chunk_w)
    S = 3
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    p0_h0 = rng.dirichlet(np.ones(S), size=W) if kind0 == 1 else switch_refine._EMPTY_F2_W
    p0_h1 = rng.dirichlet(np.ones(S), size=W) if kind0 == 1 else switch_refine._EMPTY_F2_W
    p1_h0 = rng.dirichlet(np.ones(S), size=W) if kind1 == 1 else switch_refine._EMPTY_F2_W
    p1_h1 = rng.dirichlet(np.ones(S), size=W) if kind1 == 1 else switch_refine._EMPTY_F2_W
    alleles = np.ascontiguousarray(rng.integers(-1, 2, size=(S, W), dtype=np.int8))
    flips = rng.uniform(0.0, 0.03, size=(S, W))
    own_state = np.full((2, W), -1, dtype=np.int64)
    own_flip = np.zeros((2, W), dtype=np.float64)
    gl = np.ascontiguousarray(rng.uniform(0.02, 1.0, size=(W, 3)).astype(np.float32))
    cohort = rng.dirichlet([2.0, 2.0, 2.0], size=W)
    temper = rng.uniform(1.0, 2.5, size=W)
    init_g = rng.normal(0.0, 1.0, size=(n0, n1, G))
    end_g = rng.normal(0.0, 1.0, size=(n0, n1, G))
    r_site = np.full(max(0, W - 1), 0.0 if force_log else 0.004, dtype=np.float64)
    rho_site = np.full(max(0, W - 1), 0.0 if force_log else 0.015, dtype=np.float64)
    d_site = np.full(max(0, W - 1), 0.004, dtype=np.float64)
    ldest = np.log(np.array([0.5, 0.3, 0.2], dtype=np.float64))
    if G == 2:
        n_b = 4
        child_em = rng.normal(-0.5, 0.4, size=(n_b, n0, n1, 2))
        sb_local = np.ascontiguousarray(np.arange(W, dtype=np.int64) % n_b)
        tg_site = np.full((max(0, W - 1), 2, 2), NEG, dtype=np.float64)
        if W > 1:
            tg_site[:, 0, 0] = 0.0
            tg_site[:, 1, 1] = 0.0
            tg_site[W // 2 - 1] = np.array([[-0.1, -1.8], [-1.8, -0.1]])
    else:
        child_em, sb_local, tg_site = switch_refine._EMPTY_F4_W, switch_refine._EMPTY_I1_W, switch_refine._EMPTY_F3_W
    yld = gauge_fb.YieldData(
        switch_refine._EMPTY_I32_RO, switch_refine._EMPTY_F2, switch_refine._EMPTY_I32_2_RO,
        0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    ref, _ = gauge_fb.site_zone_fb_gauge(
        gauge_fb.GaugeGrid(kind0, kind1, init_g, end_g, child_em, sb_local, tg_site),
        gauge_fb.ParentZone(p0_h0, p0_h1, p1_h0, p1_h1),
        gauge_fb.SiteEvidence(alleles, flips, own_state, own_flip, gl, cohort, temper),
        gauge_fb.GaugeParams(r_site, rho_site, d_site, 0.2, 0.0025, ldest, 0.005, 0.01),
        yld,
        collapse,
    )

    def _bundle(i0: int, i1: int, e0: int, e1: int, ig: np.ndarray, eg: np.ndarray):
        return (
            gauge_fb.GaugeGrid(
                kind0, kind1, ig, eg, child_em,
                np.ascontiguousarray(sb_local[i0:i1]) if sb_local.shape[0] else switch_refine._EMPTY_I1_W,
                np.ascontiguousarray(tg_site[e0:e1]) if tg_site.shape[0] and e1 > e0 else switch_refine._EMPTY_F3_W,
            ),
            gauge_fb.ParentZone(
                np.ascontiguousarray(p0_h0[i0:i1]) if kind0 == 1 else switch_refine._EMPTY_F2_W,
                np.ascontiguousarray(p0_h1[i0:i1]) if kind0 == 1 else switch_refine._EMPTY_F2_W,
                np.ascontiguousarray(p1_h0[i0:i1]) if kind1 == 1 else switch_refine._EMPTY_F2_W,
                np.ascontiguousarray(p1_h1[i0:i1]) if kind1 == 1 else switch_refine._EMPTY_F2_W,
            ),
            gauge_fb.SiteEvidence(
                np.ascontiguousarray(alleles[:, i0:i1]),
                np.ascontiguousarray(flips[:, i0:i1]),
                np.ascontiguousarray(own_state[:, i0:i1]),
                np.ascontiguousarray(own_flip[:, i0:i1]),
                np.ascontiguousarray(gl[i0:i1]),
                np.ascontiguousarray(cohort[i0:i1]),
                np.ascontiguousarray(temper[i0:i1]),
            ),
            gauge_fb.GaugeParams(
                np.ascontiguousarray(r_site[e0:e1]),
                np.ascontiguousarray(rho_site[e0:e1]),
                np.ascontiguousarray(d_site[e0:e1]),
                0.2, 0.0025, ldest, 0.005, 0.01,
            ),
            yld,
        )

    n_chk = (W + chunk_w - 1) // chunk_w
    ca = [init_g]
    for c in range(n_chk - 1):
        i0 = c * chunk_w
        ca.append(gauge_fb.site_zone_fb_fwd_chunk(*_bundle(i0, i0 + chunk_w, i0, i0 + chunk_w, ca[-1], end_g)))
    cb: list[np.ndarray | None] = [None] * n_chk
    cb[n_chk - 1] = end_g
    for c in range(n_chk - 1, 0, -1):
        i0 = c * chunk_w
        i1 = min(W, i0 + chunk_w)
        assert cb[c] is not None
        cb[c - 1] = gauge_fb.site_zone_fb_bwd_chunk(*_bundle(i0, i1, i0 - 1, i1 - 1, init_g, cb[c]))
    got = np.empty_like(ref)
    for c in range(n_chk):
        i0 = c * chunk_w
        i1 = min(W, i0 + chunk_w)
        assert cb[c] is not None
        pc, _ = gauge_fb.site_zone_fb_gauge(*_bundle(i0, i1, i0, i1 - 1, ca[c], cb[c]), collapse)
        got[i0:i1] = pc
    # Chunked checkpoint renormalization cancels out up to float64 rounding (~1e-14).
    assert_allclose(got, ref, rtol=RTOL, atol=ATOL)


def test_linear_ram_refine_and_release_chunked_parity(monkeypatch):
    rng = np.random.default_rng(44711)
    B, spb, S = 6, 5, 3
    L = B * spb
    par = np.array([[-1, -1], [-1, -1], [0, 1], [2, -1]], dtype=np.int64)
    E = rng.normal(-2.0, 0.8, size=(4, S, S, B))
    d_m = 0.01
    r_m = float(0.5 * (-np.expm1(-2.0 * d_m)))
    rates = PhaseRates(np.full(B - 1, r_m), np.full(B - 1, r_m), np.full(B - 1, 1e-5), np.full(B - 1, 0.02))
    cfg = PhaseParameters(set_posterior=0.95, phase_posterior=0.95)
    mdl = phase_model.LabelModel(E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    mdl.X[0, 0] = [0, 0, 1, 1, 0, 0]
    mdl.X[0, 1] = [1, 1, 2, 2, 1, 1]
    mdl.X[1, 0] = [0, 0, 0, 0, 0, 0]
    mdl.X[1, 1] = [2, 2, 2, 2, 2, 2]
    mdl.V[2, 0] = [0, 0, 0, 1, 1, 1]
    mdl.V[2, 1] = [0, 1, 1, 1, 0, 0]
    mdl.V[3, 0] = [0, 0, 1, 1, 0, 0]
    mdl.X[3, 1] = [1, 1, 0, 0, 2, 2]
    mdl.propagate(mdl.desc[0])

    sb = np.repeat(np.arange(B, dtype=np.int64), spb)
    alleles = np.ascontiguousarray(rng.integers(0, 2, size=(S, L), dtype=np.int8))
    gl = np.ascontiguousarray(rng.uniform(0.05, 1.0, size=(L, 3)).astype(np.float32))
    coh = np.full((L, 3), 1.0 / 3.0, dtype=np.float64)
    flips = (rng.uniform(0.0, 0.02, size=(S, L)), np.full((2, L), -1, dtype=np.int64), np.zeros((2, L)))
    base_ref = switch_refine.SwitchRefineContext(
        site_pos=np.arange(1, L + 1, dtype=np.int64) * 5000,
        site_cum_morgans=np.linspace(0.0, (B - 1) * d_m, L),
        bin_distance_morgans=np.full(B - 1, d_m),
        protected=(),
        bin_first=np.arange(0, L, spb, dtype=np.int64),
        bin_last=np.arange(spb, L + 1, spb, dtype=np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=True,
    )

    pstates_ref = [None] * 4
    for idx in (0, 1, 2, 3):
        t = phase_release.release_tables(mdl, idx)
        a, b = rkernels.chain_messages(t.emissions, t.transition0, t.transition1, t.gauge_transition)
        pb_m = rkernels.posterior_bins(a, b)
        gp_m = phase_release.label_pair_posterior(pb_m, t.labels0, t.labels1, S)
        p_arg = (
            pstates_ref[int(par[idx, 0])] if par[idx, 0] >= 0 else None,
            pstates_ref[int(par[idx, 1])] if par[idx, 1] >= 0 else None,
        )
        ref_i = replace(base_ref, parent_states=p_arg, return_parent_state=(idx < 3))
        prop_ref, z_ref, ps_ref = switch_refine.refine_sample_posteriors(
            mdl, idx, t, a, b, pb_m, gp_m, flips, sb, alleles, gl, coh, 1e-4, 0.01, ref_i, zone_chunk_sites=10_000,
        )
        pstates_ref[idx] = ps_ref
        # Compare chunked eager, chunked lazy (mid-bin chunk_w = 7), and return_zones=False.
        prop_ce, z_ce, ps_ce = switch_refine.refine_sample_posteriors(
            mdl, idx, t, a, b, pb_m, gp_m, flips, sb, alleles, gl, coh, 1e-4, 0.01, ref_i,
            lazy_zones=False, zone_chunk_sites=7,
        )
        prop_cl, z_cl, ps_cl = switch_refine.refine_sample_posteriors(
            mdl, idx, t, a, b, pb_m, gp_m, flips, sb, alleles, gl, coh, 1e-4, 0.01, ref_i,
            lazy_zones=True, zone_chunk_sites=7,
        )
        _, z_no, ps_no = switch_refine.refine_sample_posteriors(
            mdl, idx, t, a, b, pb_m, gp_m, flips, sb, alleles, gl, coh, 1e-4, 0.01, ref_i,
            return_zones=False, zone_chunk_sites=7,
        )
        assert z_no == []
        assert_allclose(prop_ce, prop_ref, rtol=RTOL, atol=ATOL)
        assert_allclose(prop_cl, prop_ref, rtol=RTOL, atol=ATOL)
        assert len(z_ce) == len(z_ref) == len(z_cl)
        for (lo_r, hi_r, zr), (lo_e, hi_e, ze), (lo_l, hi_l, zl) in zip(z_ref, z_ce, z_cl, strict=True):
            assert (lo_r, hi_r) == (lo_e, hi_e) == (lo_l, hi_l)
            assert isinstance(ze, np.ndarray)
            if hi_r - lo_r > 7:
                assert isinstance(zl, switch_refine._ChunkedZonePosterior)
            assert_allclose(ze, zr, rtol=RTOL, atol=ATOL)
            assert_allclose(zl[:], zr, rtol=RTOL, atol=ATOL)
            # Misaligned slice crossing chunk boundaries matches eager slice.
            if hi_r - lo_r >= 10:
                assert_allclose(zl[3:10], zr[3:10], rtol=RTOL, atol=ATOL)
        if z_ref:
            c_ref = switch_refine.build_zone_orient_cache(z_ref, gp_m, sb, (3,))
            c_cl = switch_refine.build_zone_orient_cache(z_cl, gp_m, sb, (3,))
            assert_array_equal(c_cl.q_bins, c_ref.q_bins)
            assert_array_equal(c_cl.q_dist, c_ref.q_dist)
        if idx < 3:
            assert ps_ref is not None and ps_ce is not None and ps_cl is not None and ps_no is not None
            for ps_alt in (ps_ce, ps_cl, ps_no):
                assert_allclose(ps_alt.bin_hom0, ps_ref.bin_hom0, rtol=RTOL, atol=ATOL)
                assert_allclose(ps_alt.bin_hom1, ps_ref.bin_hom1, rtol=RTOL, atol=ATOL)
                assert set(ps_alt.site_hom.keys()) == set(ps_ref.site_hom.keys())
                for bk in ps_ref.site_hom:
                    assert_allclose(ps_alt.site_hom[bk][0], ps_ref.site_hom[bk][0], rtol=RTOL, atol=ATOL)
                    assert_allclose(ps_alt.site_hom[bk][1], ps_ref.site_hom[bk][1], rtol=RTOL, atol=ATOL)

    # End-to-end release_sample_with_refine (lazy_zones=True) and compute_parent_state_only (return_zones=False)
    # under small chunk size + small RELEASE_WINDOW crossing chunk boundaries.
    ctx = phase_release.ReleaseInputs(
        config=cfg,
        site_bin=sb,
        site_alleles=alleles,
        site_gl=gl,
        site_cohort=coh,
        break_bins=(3,),
        tie_bins=(),
        allele_evidence=np.zeros((S, L), dtype=np.float64),
        flips=flips[0],
        logit_prior=0.0,
        robust_epsilon=1e-4,
        excluded=False,
        windowed=False,
        scores=True,
        chain=True,
        allele_misread=0.01,
    )
    rel_ref = [None] * 4
    ps_rel_ref = [None] * 4
    monkeypatch.setattr(phase_release, "RELEASE_WINDOW", 11)
    for idx in (0, 1, 2, 3):
        p_arg = (
            ps_rel_ref[int(par[idx, 0])] if par[idx, 0] >= 0 else None,
            ps_rel_ref[int(par[idx, 1])] if par[idx, 1] >= 0 else None,
        )
        ref_i = replace(base_ref, parent_states=p_arg, return_parent_state=(idx < 3))
        monkeypatch.setattr(switch_refine, "_ZONE_CHUNK_SITES", 10_000)
        sr_e, ps_e = phase_release.release_sample_with_refine(mdl, idx, ctx, refine=ref_i)
        monkeypatch.setattr(switch_refine, "_ZONE_CHUNK_SITES", 7)
        sr_c, ps_c = phase_release.release_sample_with_refine(mdl, idx, ctx, refine=ref_i)
        rel_ref[idx] = sr_e
        ps_rel_ref[idx] = ps_e
        assert_array_equal(sr_c.calls, sr_e.calls)
        assert_array_equal(sr_c.undetermined, sr_e.undetermined)
        assert sr_c.set_breaks == sr_e.set_breaks
        assert sr_c.scores is not None and sr_e.scores is not None
        assert_allclose(sr_c.scores, sr_e.scores, rtol=1e-6, atol=1e-6)  # float32 scores
        if idx < 3:
            ps_only = phase_release.compute_parent_state_only(mdl, idx, ctx, ref_i)
            assert ps_e is not None and ps_c is not None
            for pa in (ps_c, ps_only):
                assert_allclose(pa.bin_hom0, ps_e.bin_hom0, rtol=RTOL, atol=ATOL)
                assert_allclose(pa.bin_hom1, ps_e.bin_hom1, rtol=RTOL, atol=ATOL)
                assert set(pa.site_hom.keys()) == set(ps_e.site_hom.keys())
                for bk in ps_e.site_hom:
                    assert_allclose(pa.site_hom[bk][0], ps_e.site_hom[bk][0], rtol=RTOL, atol=ATOL)
                    assert_allclose(pa.site_hom[bk][1], ps_e.site_hom[bk][1], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- Overload & repo invariant hygiene


def test_447_overloads_and_repo_invariants():
    assert len(ped_budget_kernels.OVERLOADS) == 57
    checked_mods = {
        directional.__name__,
        preprocessing.__name__,
        cluster.__name__,
        scan.__name__,
        junctions.__name__,
        gauge_fb.__name__,
        switch_refine.__name__,
    }
    for decl in declarations():
        if decl.module not in checked_mods:
            continue
        assert decl.cache is True, f"{decl.module}.{decl.function} missing cache=True"
        assert len(decl.overloads) == len(set(decl.overloads)), f"dup overloads in {decl.module}.{decl.function}"
        extra = set(decl.dispatcher.signatures) - set(decl.overloads)
        assert not extra, f"undeclared compiled signature(s) in {decl.module}.{decl.function}: {extra}"

    bic_re = re.compile(r"\bbic\b", re.IGNORECASE)
    for rel in (
        "haplotype_reconstruction/science/pedigree/budget/cluster.py",
        "haplotype_reconstruction/science/pedigree/budget/directional.py",
        "haplotype_reconstruction/science/pedigree/budget/preprocessing.py",
        "haplotype_reconstruction/science/pedigree/budget/scan.py",
        "haplotype_reconstruction/science/phase/gauge_fb.py",
        "haplotype_reconstruction/science/phase/model.py",
        "haplotype_reconstruction/science/phase/release.py",
        "haplotype_reconstruction/science/phase/site_error.py",
        "haplotype_reconstruction/science/phase/switch_refine.py",
        "haplotype_reconstruction/science/recombination/junctions.py",
    ):
        p = REPO_ROOT / rel
        src = p.read_text(encoding="utf-8")
        assert "types.Array(" not in src, f"{rel} contains types.Array("
        assert bic_re.search(src) is None, f"{rel} contains forbidden token"
        assert (p.stat().st_mode & 0o777) != 0o600, f"{rel} has 0600 permissions"
