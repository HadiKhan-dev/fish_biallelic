"""Regression tests for v4.46 recombination and pedigree complexity fixes (L5, L18, N13, N5, N14).

Covers:
- L5 & N13 (recombination/junctions.py): online O(J) pairing RAM, exact minority-parity inverted index
  with complement-flip/missingness threshold lists (incl. n=5 disjoint-minority, n=7 missingness-shifted,
  and n=4 50/50 tie cases), 0/1 parity-flip and mirror invariance, reverse tie-breaking, bounded direct-mapped
  (n, m) cache at d_max=2,500, and the adversarial top-J cap (no-op for J <= 512 or sparse J within budget).
- L18 (recombination/junctions.py): split_at_breakpoints, in_reversed_segment, _decidable_matrix fallback,
  and _nearest_breakpoints exact parity and linear/log-linear RAM/time scaling.
- N5 (pedigree/budget/): int64 run_off in scan/directional/second_set, selective cs_none = -1 reset in
  graph_release._assessment_core, and _DENSE_WIDTH_LIMIT=256 sparse fallback in directional.error_rates and
  directional._absence_core.
- N14 (pedigree/): account_for_noise O(N), graph_release.loops iterative Tarjan SCC O(N),
  budget_release._unrestricted_eligibility_summary at N=50,000 without N x N mask,
  second_set._score_target O(N) top-3 scan, and scan.observed X_PAIR_REPEAT O(N log N) sort.
"""

from __future__ import annotations

import ast
import inspect
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.pedigree import ParentEligibility
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.kernels import declarations, install_signature_guard
from haplotype_reconstruction.core.ties import conv_argmax
from haplotype_reconstruction.science.pedigree import budget_release
from haplotype_reconstruction.science.pedigree.budget import (
    cluster,
    directional,
    graph_release,
    parameters,
    preprocessing,
    scan,
    second_set,
)
from haplotype_reconstruction.science.pedigree.kernels import budget as ped_budget_kernels
from haplotype_reconstruction.science.recombination import junctions
from haplotype_reconstruction.science.recombination.parameters import JunctionParameters
from haplotype_reconstruction.stages.pedigree import model_data

install_signature_guard()

# Tolerances well above float64 summation/logaddexp ULP drift (~1e-15) and far below any decision threshold (1e-12).
RTOL, ATOL = 1e-9, 1e-10
REPO_ROOT = Path(__file__).resolve().parents[3]


def _ref_continuous_mix_max(counts, grid):
    """Independent SciPy Brent continuous max of mixture log-likelihood over [grid[0], grid[-1]] (D10-35)."""
    from scipy.optimize import minimize_scalar

    sums = junctions.mixture_terms(counts, grid).sum(1)
    best = float(sums.max())
    n_g = len(grid)
    if n_g <= 1:
        return best
    arr = np.asarray(counts, dtype=np.float64).reshape(-1, 2)

    def _neg_obj(p: float) -> float:
        return -float(junctions.mixture_terms(arr, np.array([p], dtype=np.float64)).sum())

    for g in range(n_g):
        sg = float(sums[g])
        if (g > 0 and sg < float(sums[g - 1])) or (g < n_g - 1 and sg < float(sums[g + 1])):
            continue
        lo = float(grid[0 if g == 0 else g - 1])
        hi = float(grid[n_g - 1 if g == n_g - 1 else g + 1])
        opt = minimize_scalar(_neg_obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13})
        val = -float(opt.fun)
        if val > best:
            best = val
    return best


def _ref_pairing_scores(loci, parents):
    """Pure-NumPy/SciPy O(J^2) continuous reference matching D10-35 pairing log-LR definition."""
    n_loci = len(loci)
    scores = np.full((n_loci, n_loci), -np.inf, dtype=np.float64)
    if n_loci < 2 or len(parents) == 0:
        return scores
    dec = np.asarray([loc["decidable"] for loc in loci], dtype=bool)
    odd = np.asarray([loc["odd"] for loc in loci], dtype=np.int64)
    pe = np.argsort(parents, kind="stable")
    po = np.r_[0, np.cumsum(np.unique(parents, return_counts=True)[1])]
    for i in range(n_loci):
        for j in range(i + 1, n_loci):
            kh_l, kt_l, kd_l, n_l = [], [], [], []
            for p in range(len(po) - 1):
                es = pe[po[p] : po[p + 1]]
                both = dec[i, es] & dec[j, es]
                nv = int(both.sum())
                if nv:
                    oi = odd[i, es][both]
                    oj = odd[j, es][both]
                    kh_l.append(int(oi.sum()))
                    kt_l.append(int(oj.sum()))
                    kd_l.append(int((oi != oj).sum()))
                    n_l.append(nv)
            if not n_l:
                continue
            paired = _ref_continuous_mix_max(np.stack([kd_l, n_l], axis=1), junctions.DISCORDANCE_GRID)
            ind = max(
                _ref_continuous_mix_max(np.stack([kh_l, n_l], axis=1), junctions.SWITCH_GRID),
                _ref_continuous_mix_max(np.stack([kt_l, n_l], axis=1), junctions.SWITCH_GRID),
            )
            scores[i, j] = scores[j, i] = paired - ind
    return scores


def _parent_csr(parents):
    pe = np.ascontiguousarray(np.argsort(parents, kind="stable"), dtype=np.int64)
    _, counts = np.unique(parents, return_counts=True)
    po = np.ascontiguousarray(np.r_[0, np.cumsum(counts)], dtype=np.int64)
    return po, pe


def _mixed_counts(dec, odd, po, pe):
    out = np.zeros(dec.shape[0], dtype=np.int64)
    for i in range(dec.shape[0]):
        for p in range(len(po) - 1):
            es = pe[po[p] : po[p + 1]]
            d = dec[i, es]
            nv = int(d.sum())
            kv = int(odd[i, es][d].sum())
            if 0 < kv < nv:
                out[i] += 1
    return out


def test_l5_pairing_exact_parity_and_invariances():
    """L5 exact parity vs dense reference (J <= 80), adversarial edge cases, 0/1 flip & mirror invariance."""
    rng = np.random.default_rng(44601)
    configs = [
        (40, [5], 0.5, 0.0),
        (50, [4, 6], 0.5, 0.0),
        (60, [2, 3, 5, 7], 0.4, 0.3),
        (50, [1, 1, 2, 10], 0.35, 0.25),
        (80, [64, 65, 1], 0.12, 0.15),
        (50, [130], 0.05, 0.1),
        (40, [8, 8, 8, 8], 0.5, 0.5),
    ]
    for ci, (n_loci, p_sizes, p_odd, p_miss) in enumerate(configs):
        parents = np.repeat(np.arange(len(p_sizes)), p_sizes).astype(np.int64)
        dec = rng.random((n_loci, len(parents))) >= p_miss
        odd = (rng.random((n_loci, len(parents))) < p_odd).astype(np.int64)
        odd[0, :] = 0
        odd[1, :] = 1
        odd[2], dec[2] = odd[3].copy(), dec[3].copy()
        odd[4], dec[4] = 1 - odd[5], dec[5].copy()
        loci = [dict(decidable=dec[i], odd=odd[i]) for i in range(n_loci)]
        po, pe = _parent_csr(parents)
        mixed = _mixed_counts(dec, odd, po, pe)

        s_ref = _ref_pairing_scores(loci, parents)
        s_full = junctions._pairing_log_lr(loci, parents, positive_only=False)
        s_pos = junctions._pairing_log_lr(loci, parents, positive_only=True)
        assert_array_equal(np.isinf(s_ref), np.isinf(s_full))
        fin = np.isfinite(s_ref)
        if np.any(fin):
            assert_allclose(s_full[fin], s_ref[fin], rtol=RTOL, atol=ATOL, err_msg=f"cfg {ci}")
        pos_m = s_full > 0.0
        assert_allclose(s_pos[pos_m], s_full[pos_m], rtol=RTOL, atol=ATOL)
        assert np.all(s_pos[~pos_m] <= 0.0)

        for rev in (False, True):
            bj, bs = junctions._best_pairing_scores(dec, loci, po, pe, mixed, reverse=rev, max_pairing_loci=None)
            bj_def, bs_def = junctions._best_pairing_scores(dec, loci, po, pe, mixed, reverse=rev)
            assert_array_equal(bj_def, bj)
            assert_allclose(bs_def, bs, rtol=RTOL, atol=ATOL)
            for i in range(n_loci):
                rj = conv_argmax(s_full[i], reverse=rev)
                rs = float(s_full[i, rj])
                if rs > 1e-12:
                    assert int(bj[i]) == rj
                    assert_allclose(float(bs[i]), rs, rtol=RTOL, atol=ATOL)
                else:
                    assert float(bs[i]) <= 1e-12

        # 0/1 parity-flip invariance (flip random subset of parents independently per locus).
        odd_flip = odd.copy()
        for i in range(n_loci):
            for p in range(len(po) - 1):
                if rng.random() < 0.5:
                    es = pe[po[p] : po[p + 1]]
                    odd_flip[i, es] = 1 - odd_flip[i, es]
        loci_f = [dict(decidable=dec[i], odd=odd_flip[i]) for i in range(n_loci)]
        for rev in (False, True):
            bj0, bs0 = junctions._best_pairing_scores(dec, loci, po, pe, mixed, reverse=rev)
            bj1, bs1 = junctions._best_pairing_scores(dec, loci_f, po, pe, mixed, reverse=rev)
            assert_array_equal(bj0, bj1)
            assert_allclose(bs0, bs1, rtol=RTOL, atol=ATOL)

    # Counterexamples where global minority sets are disjoint yet pairing_log_lr > 0:
    # (a) n=5 [1,1,0,0,0] vs [0,0,1,1,0] (m_disc=1 < m_here=m_there=2 via complement);
    # (b) n=7 missingness shifts global majority on the other side;
    # (c) n=4 exact 50/50 complementary tie [1,1,0,0] vs [0,0,1,1].
    for dec_a, odd_a in (
        (np.ones((2, 5), bool), np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], np.int64)),
        (np.array([[1, 1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1, 1]], bool), np.array([[0, 0, 0, 1, 1, 0, 0], [0, 0, 0, 1, 1, 1, 1]], np.int64)),
        (np.ones((2, 4), bool), np.array([[1, 1, 0, 0], [0, 0, 1, 1]], np.int64)),
    ):
        parents = np.zeros(dec_a.shape[1], np.int64)
        loci = [dict(decidable=dec_a[0], odd=odd_a[0]), dict(decidable=dec_a[1], odd=odd_a[1])]
        po, pe = _parent_csr(parents)
        sf = junctions._pairing_log_lr(loci, parents)
        assert float(sf[0, 1]) > 0.1
        bj, bs = junctions._best_pairing_scores(dec_a, loci, po, pe, [1, 1], max_pairing_loci=None)
        assert_array_equal(bj, [1, 0])
        assert_allclose(bs, [sf[0, 1], sf[0, 1]], rtol=RTOL, atol=ATOL)

    # Mirror invariance through detect_junctions (incl. exact pairing ties & equidistant breakpoints).
    names = ("p0", "p1", *[f"c{i}" for i in range(12)])
    parents = np.repeat([0, 1], 6).astype(np.int64)
    children = np.arange(2, 14, dtype=np.int64)
    mirror_c = 100_000
    # 3 identical-parity loci at 10k, 50k, 90k -> symmetric ties under mirror + reverse flip.
    centers = (10_000, 50_000, 90_000)
    co_rows, rep_rows, co_off = [], [], [0]
    co_m, rep_m, off_m = [], [], [0]
    for e in range(12):
        for c0 in centers:
            if e % 6 < 3:
                co_rows.append([float(c0 - 50), float(c0 + 50), 0.99, 0.99, 0.0])
                rep_rows.append([c0 - 100, c0 + 100])
                co_m.append([float(mirror_c - (c0 + 50)), float(mirror_c - (c0 - 50)), 0.99, 0.99, 0.0])
                rep_m.append([mirror_c - (c0 + 100), mirror_c - (c0 - 100)])
        co_off.append(len(co_rows))
        off_m.append(len(co_m))
    spans = np.tile([0.0, float(mirror_c), 0.0], (12, 1))
    s_off = np.arange(13, dtype=np.int64)
    bps_f = (np.array([[9_700, 9_800], [10_200, 10_300]], np.int64), np.zeros((0, 2), np.int64), ("a", "b"))
    bps_m = (
        np.array([[mirror_c - 10_300, mirror_c - 10_200], [mirror_c - 9_800, mirror_c - 9_700]], np.int64),
        np.zeros((0, 2), np.int64),
        ("b", "a"),
    )
    gmap = ChromosomeGeneticMap("chr1")
    cfg = JunctionParameters(minimum_parents=2, flag_log_likelihood_ratio=2.0)
    res_f = junctions.detect_junctions(
        "chr1", names, parents, children, np.asarray(co_rows), np.asarray(co_off), np.asarray(rep_rows), spans, s_off, cfg, gmap, bps_f, reverse=False
    )
    res_m = junctions.detect_junctions(
        "chr1", names, parents, children, np.asarray(co_m), np.asarray(off_m), np.asarray(rep_m), spans, s_off, cfg, gmap, bps_m, reverse=True
    )
    assert len(res_f) == 3 and len(res_m) == 3
    for i in range(3):
        lf, lm = res_f[i], res_m[2 - i]
        assert_allclose(lf.pairing_log_lr, lm.pairing_log_lr, rtol=RTOL, atol=ATOL)
        assert_allclose(lf.breakpoint_distance_bp, lm.breakpoint_distance_bp, rtol=RTOL, atol=ATOL)
        pf_idx = int(lf.paired_locus.split(":")[1])
        pm_idx = int(lm.paired_locus.split(":")[1])
        assert pm_idx == 2 - pf_idx

    # Approx cap: zero change on J=256 (dense) and sparse J=700; triggers cleanly on adversarial J=700 with cap=64,
    # keeping mirror and 0/1-flip invariance.
    j_small = 256
    dec_s = np.ones((j_small, 8), bool)
    odd_s = np.zeros((j_small, 8), np.int64)
    odd_s[:, :4] = 1
    loci_s = [dict(decidable=dec_s[i], odd=odd_s[i]) for i in range(j_small)]
    po_s, pe_s = np.array([0, 8], np.int64), np.arange(8, dtype=np.int64)
    bj_ex, bs_ex = junctions._best_pairing_scores(dec_s, loci_s, po_s, pe_s, np.ones(j_small, np.int64), max_pairing_loci=None)
    bj_cp, bs_cp = junctions._best_pairing_scores(dec_s, loci_s, po_s, pe_s, np.ones(j_small, np.int64))
    assert_array_equal(bj_cp, bj_ex)
    assert_allclose(bs_cp, bs_ex, rtol=RTOL, atol=ATOL)

    # Adversarial cap mirror & 0/1-flip invariance (cap=64 on J=120 all-identical 50/50 loci).
    j_adv = 120
    dec_a = np.ones((j_adv, 8), bool)
    odd_a = np.zeros((j_adv, 8), np.int64)
    odd_a[:, :4] = 1
    loci_a = [dict(decidable=dec_a[i], odd=odd_a[i]) for i in range(j_adv)]
    loci_af = [dict(decidable=dec_a[i], odd=1 - odd_a[i]) for i in range(j_adv)]
    mix_a = rng.integers(0, 10, size=j_adv).astype(np.float64)
    bj_a0, _ = junctions._best_pairing_scores(dec_a, loci_a, po_s, pe_s, np.ones(j_adv, np.int64), reverse=False, mixing_scores=mix_a, max_pairing_loci=64)
    bj_a1, _ = junctions._best_pairing_scores(dec_a, loci_af, po_s, pe_s, np.ones(j_adv, np.int64), reverse=False, mixing_scores=mix_a, max_pairing_loci=64)
    assert_array_equal(bj_a0, bj_a1)
    assert int(np.count_nonzero(bj_a0 >= 0)) == 64
    bj_am, _ = junctions._best_pairing_scores(dec_a[::-1], loci_a[::-1], po_s, pe_s, np.ones(j_adv, np.int64), reverse=True, mixing_scores=mix_a[::-1], max_pairing_loci=64)
    for i in range(j_adv):
        if bj_a0[i] < 0:
            assert bj_am[j_adv - 1 - i] < 0
        else:
            assert int(bj_am[j_adv - 1 - i]) == j_adv - 1 - int(bj_a0[i])


def test_l5_pairing_linear_ram_at_j2000():
    """L5 _best_pairing_scores allocates O(J) pairing RAM (far below 8 * J^2 = 32 MiB at J=2,000)."""
    # Warm up compiled kernels (including >=2 distinct patterns for _pairing_best_sparse) before tracing allocations.
    w_dec = np.ones((2, 8), bool)
    w_odd = np.array([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0, 0]], np.int64)
    w_loci = [dict(decidable=w_dec[i], odd=w_odd[i]) for i in range(2)]
    junctions._best_pairing_scores(w_dec, w_loci, np.array([0, 8], np.int64), np.arange(8, dtype=np.int64), [1, 1])

    rng = np.random.default_rng(44602)
    j_n, e_n = 2000, 16
    dec = np.ones((j_n, e_n), bool)
    odd = np.zeros((j_n, e_n), np.int64)
    odd[:, :4] = 1
    odd[:, 8:12] = 1
    loci = [dict(decidable=dec[i], odd=odd[i]) for i in range(j_n)]
    po = np.array([0, 8, 16], np.int64)
    pe = np.arange(e_n, dtype=np.int64)
    mix = rng.uniform(0.0, 20.0, size=j_n)
    tracemalloc.start()
    bj, bs = junctions._best_pairing_scores(dec, loci, po, pe, np.full(j_n, 2, np.int64), mixing_scores=mix)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert bj.shape == (j_n,) and bs.shape == (j_n,)
    # v4.53.0 D10-34: default exact deduplicated branch-and-bound pairs all 2,000 loci in O(J) RAM.
    assert int(np.count_nonzero(bj >= 0)) == j_n
    # Old float64[2000, 2000] was 32 MiB; O(J) pairing + cache uses < 12 MiB.
    assert peak < 12 * 1024 * 1024, f"peak RAM {peak / (1024 * 1024):.2f} MiB exceeds 12 MiB"
    bj_cap, _ = junctions._best_pairing_scores(
        dec, loci, po, pe, np.full(j_n, 2, np.int64), mixing_scores=mix, max_pairing_loci=junctions._MAX_PAIRING_LOCI
    )
    assert int(np.count_nonzero(bj_cap >= 0)) == junctions._MAX_PAIRING_LOCI

    # Sparse J=2,000 within candidate budget stays 100% exact (no cap) and uses O(J * E) RAM (<< 32 MiB).
    e_sp = 400
    dec_sp = np.ones((j_n, e_sp), bool)
    odd_sp = np.zeros((j_n, e_sp), np.int64)
    for i in range(j_n):
        odd_sp[i, i % e_sp] = 1
    loci_sp = [dict(decidable=dec_sp[i], odd=odd_sp[i]) for i in range(j_n)]
    po_sp = np.arange(0, e_sp + 1, 20, dtype=np.int64)
    pe_sp = np.arange(e_sp, dtype=np.int64)
    tracemalloc.start()
    bj_sp, bs_sp = junctions._best_pairing_scores(dec_sp, loci_sp, po_sp, pe_sp, np.ones(j_n, np.int64))
    _, peak_sp = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert int(bj_sp[0]) == 400 and float(bs_sp[0]) > 0.0
    assert int(bj_sp[1999]) == 399 and float(bs_sp[1999]) > 0.0
    assert peak_sp < 16 * 1024 * 1024, f"sparse peak RAM {peak_sp / (1024 * 1024):.2f} MiB exceeds 16 MiB"


def test_n13_large_dmax_sparse_cache():
    """N13: d_max = 2,500 uses bounded sparse (n, m) cache (no 11.7 GiB dense count_n/terms table)."""
    d_max = 2500
    # Warm up kernels.
    w_loci = [dict(decidable=np.ones(4, bool), odd=np.array([1, 1, 0, 0], np.int64))] * 2
    junctions._pairing_log_lr(w_loci, np.zeros(4, np.int64), positive_only=True)

    dec = np.ones((2, d_max), bool)
    odd = np.zeros((2, d_max), np.int64)
    odd[:, :1250] = 1
    odd[1, 0] = 0
    loci = [dict(decidable=dec[0], odd=odd[0]), dict(decidable=dec[1], odd=odd[1])]
    parents = np.zeros(d_max, np.int64)
    ref = _ref_pairing_scores(loci, parents)
    tracemalloc.start()
    got = junctions._pairing_log_lr(loci, parents, positive_only=True)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert_allclose(got[0, 1], ref[0, 1], rtol=RTOL, atol=ATOL)
    assert peak < 16 * 1024 * 1024, f"N13 peak RAM {peak / (1024 * 1024):.2f} MiB exceeds 16 MiB"


def test_l18_breakpoints_reversed_decidable_nearest_parity():
    """L18: exact parity for all 4 recombination/junctions.py interval helpers plus large-input RAM guard."""
    rng = np.random.default_rng(44603)
    for trial in range(40):
        n_pos = int(rng.integers(0, 70))
        pos = np.sort(rng.integers(0, 200, size=n_pos, dtype=np.int64))
        if trial % 5 == 0:
            rng.shuffle(pos)
        comp = rng.integers(-1, 3, size=n_pos, dtype=np.int32)
        nbp = int(rng.integers(0, 15))
        nrev = int(rng.integers(0, 10))
        ord_bp = rng.integers(-10, 210, size=(nbp, 2), dtype=np.int64)
        if trial % 4 != 0:
            ord_bp = np.sort(ord_bp, axis=1)
        rev_bp = np.sort(rng.integers(-10, 210, size=(nrev, 2), dtype=np.int64), axis=1)
        bps = (ord_bp, rev_bp, ("bp",) * (nbp + nrev))
        if trial % 3 == 0:
            be = [np.array([10, 20, 35], np.int64), np.empty(0, np.int64), np.array([35, 60, 100], np.int64), np.array([120], np.int64)]
            rng.shuffle(be)
        elif trial % 3 == 1:
            be = [np.array([10, 50, 90], np.int64), np.array([40, 120], np.int64)]
        else:
            be = []
        ivs = junctions.breakpoint_intervals(bps)
        exc = np.zeros(n_pos, dtype=bool)
        cuts = []
        for s0, e0 in ivs:
            lo, hi = int(s0), int(e0) + 1
            for edges in be:
                if len(edges) == 0:
                    continue
                if edges[0] < hi and edges[-1] > lo:
                    f = max(int(np.searchsorted(edges, lo, side="right")) - 1, 0)
                    la = min(int(np.searchsorted(edges, hi, side="left")), len(edges) - 1)
                    lo, hi = min(lo, int(edges[f])), max(hi, int(edges[la]))
            exc |= (pos >= lo) & (pos < hi)
            cuts.append(hi)
        ctr = np.searchsorted(np.sort(np.asarray(cuts, np.int64)), pos, side="right")
        inc = comp >= 0
        idx = np.flatnonzero(inc & ~exc)
        rseg = np.full(n_pos, -1, np.int32)
        if len(idx):
            key = comp[idx].astype(np.int64) * (len(cuts) + 1) + ctr[idx]
            ns = np.empty(len(idx), bool)
            ns[0] = True
            ns[1:] = key[1:] != key[:-1]
            rorig = comp[idx[ns]].astype(np.int32)
            rseg[idx] = np.cumsum(ns, dtype=np.int32) - 1
        else:
            rorig = np.zeros(0, np.int32)
        gseg, gorig, gmasked = junctions.split_at_breakpoints(pos, comp, bps, be)
        assert_array_equal(gseg, rseg)
        assert_array_equal(gorig, rorig)
        assert gmasked == int(np.sum(exc & inc))

        # in_reversed_segment
        nco = int(rng.integers(0, 40))
        co = rng.uniform(-20, 220, size=(nco, 2))
        if nco > 3:
            co[0, 0] = np.nan
            co[1, 1] = np.nan
            co[2, 0] = -np.inf
            co[3, 1] = np.inf
        r_in = (
            np.any((rev_bp[:, 0][None, :] <= co[:, 0][:, None]) & (co[:, 1][:, None] <= rev_bp[:, 1][None, :]), axis=1)
            if nrev
            else np.zeros(nco, bool)
        )
        assert_array_equal(junctions.in_reversed_segment(co, bps), r_in)

        # _decidable_matrix (unsorted, overlapping, touching, NaN)
        nl, ne = int(rng.integers(0, 30)), int(rng.integers(0, 5))
        fs = rng.uniform(0, 100, size=nl)
        ls = fs + rng.uniform(-5, 30, size=nl)
        if nl > 2 and trial % 7 == 0:
            fs[0], ls[1] = np.nan, np.nan
        sp_list, offs = [], [0]
        for _ in range(ne):
            ms = int(rng.integers(0, 20))
            s = rng.uniform(-10, 110, size=(ms, 3))
            if ms > 0 and trial % 2 == 0:
                s[:, 1] = s[:, 0] + rng.uniform(0, 40, size=ms)
            if ms > 1 and trial % 6 == 0:
                s[0, 0] = np.nan
            sp_list.append(s)
            offs.append(offs[-1] + ms)
        sp_arr = np.vstack(sp_list) if sp_list else np.empty((0, 3))
        off_arr = np.asarray(offs, np.int64)
        r_dec = np.zeros((nl, ne), bool)
        for e in range(ne):
            for j in range(nl):
                for sp in range(off_arr[e], off_arr[e + 1]):
                    if sp_arr[sp, 0] <= fs[j] and sp_arr[sp, 1] >= ls[j]:
                        r_dec[j, e] = True
                        break
        args = [fs.copy(), ls.copy(), sp_arr.copy(), off_arr.copy()]
        for a in args:
            a.flags.writeable = False
        assert_array_equal(junctions._decidable_matrix(*args), r_dec)

        # _nearest_breakpoints (exact tie-breaking for reverse=False/True)
        pts = np.sort(rng.integers(0, 200, size=nl * 2))
        loci_nb = [
            dict(left=int(pts[2 * k]), right=int(pts[2 * k + 1]))
            for k in range(nl)
            if k == 0 or pts[2 * k] > pts[2 * k - 1]
        ]
        for rev in (False, True):
            got_nb = junctions._nearest_breakpoints(loci_nb, ivs, rev)
            for lc, (gn, gd) in zip(loci_nb, got_nb, strict=True):
                rn, rd = "", float("nan")
                for s0, e0 in ivs:
                    gap = float(max(int(s0) - lc["right"], lc["left"] - int(e0), 0))
                    if (not gap > rd) if rev else (not gap >= rd):
                        rn, rd = f"{s0}-{e0}", gap
                assert gn == rn
                assert (math.isnan(gd) and math.isnan(rd)) or gd == rd

    # Large in_reversed_segment avoids n_co * N_rev bool broadcast (200 MB at 20k x 10k).
    co_big = np.column_stack([np.arange(0, 20_000, dtype=np.float64), np.arange(5, 20_005, dtype=np.float64)])
    rev_big = np.column_stack([np.arange(0, 20_000, 2, dtype=np.int64), np.arange(5, 20_005, 2, dtype=np.int64)])
    bps_big = (np.zeros((0, 2), np.int64), rev_big, ())
    tracemalloc.start()
    mask_big = junctions.in_reversed_segment(co_big, bps_big)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert mask_big.shape == (20_000,) and bool(np.all(mask_big[::2])) and not bool(np.any(mask_big[1::2]))
    assert peak < 16 * 1024 * 1024


def test_n5_run_off_int64_and_directional_sparse_cap():
    """N5: int64 run_off in scan/directional/second_set and _DENSE_WIDTH_LIMIT=256 sparse fallback in directional."""
    rng = np.random.default_rng(44604)
    r_small = rng.integers(-1, 5, size=(6, 20, 2), dtype=np.int16)
    ends_s = np.array([10, 20], dtype=np.int64)
    run_off = second_set._build_raw_rle(r_small, ends_s)[0]
    assert run_off.dtype == np.int64

    # Verify every run_off = np.zeros(...) in scan/directional/second_set uses np.int64 (none int32).
    for rel in (
        "haplotype_reconstruction/science/pedigree/budget/scan.py",
        "haplotype_reconstruction/science/pedigree/budget/directional.py",
        "haplotype_reconstruction/science/pedigree/budget/second_set.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        found = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "run_off" and isinstance(node.value, ast.Call):
                    found += 1
                    assert len(node.value.args) >= 2 and isinstance(node.value.args[1], ast.Attribute)
                    assert node.value.args[1].attr == "int64", f"{rel} still uses {node.value.args[1].attr}"
        assert found == 1, f"{rel} expected 1 run_off allocation, found {found}"

    # directional.error_rates & _absence_core relabel invariance across K <= 256 and K > 256 (up to 32767).
    n, b = 10, 300
    r_base = rng.integers(-1, 5, size=(n, b, 2), dtype=np.int16)
    ends = np.array([120, 300], dtype=np.int64)
    st0 = scan.scan(r_base, r_base, ends)
    er0 = directional.error_rates(r_base, ends)
    edges = np.full((n, 2), -1, dtype=np.int32)
    b2, t2 = model_data.models()[3][2], model_data.models()[3][3]
    abs0 = directional._absence_core(st0[1], r_base, ends, edges, b2, t2, er0)
    for lmap in (
        np.array([0, 1, 2, 100, 255], dtype=np.int16),
        np.array([0, 1, 2, 100, 256], dtype=np.int16),
        np.array([0, 7, 257, 15000, 32767], dtype=np.int16),
    ):
        r_hi = np.where(r_base >= 0, lmap[np.maximum(r_base, 0)], np.int16(-1))
        st1 = scan.scan(r_hi, r_hi, ends)
        er1 = directional.error_rates(r_hi, ends)
        abs1 = directional._absence_core(st1[1], r_hi, ends, edges, b2, t2, er1)
        assert_allclose(er1, er0, rtol=RTOL, atol=ATOL)
        assert_allclose(abs1, abs0, rtol=RTOL, atol=ATOL)

    # Large B=4000, K=32768 must NOT allocate 4 * B * K = 512 MiB in error_rates.
    r_wide = np.full((6, 4000, 2), -1, dtype=np.int16)
    r_wide[0, :, 0] = 0
    r_wide[0, :, 1] = 32767
    r_wide[1, ::2, :] = 32767
    ends_w = np.array([4000], dtype=np.int64)
    tracemalloc.start()
    er_w = directional.error_rates(r_wide, ends_w)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert er_w.shape == (6, 5)
    assert_allclose(er_w[0, parameters.ER_PRIVATE], 1.5, rtol=RTOL, atol=ATOL)
    assert peak < 16 * 1024 * 1024


def test_n5_graph_release_selective_cs_none_reset(monkeypatch):
    """N5: graph_release._assessment_core resets cs_none = -1 only for affected KIND_PARTIAL parents."""
    src = inspect.getsource(graph_release._assessment_core.py_func)
    assert "np.full(n, -1" not in src

    curves = model_data.tables()
    model = model_data.models()
    rng = np.random.default_rng(44605)
    n, b = 12, 30
    raw = rng.integers(0, 6, size=(n, b, 2), dtype=np.int16)
    # Give sample 2 parents (1, 3) compatible, sample 1 partial parent 0, sample 5 partial parent 4.
    raw[1, :, 0] = raw[0, :, 0]
    raw[2, :, 0] = raw[1, :, 0]
    raw[2, :, 1] = raw[3, :, 0]
    raw[5, :, 0] = raw[4, :, 0]
    ends = np.array([b], dtype=np.int64)
    flat, reuse = preprocessing.occupancy(raw, ends)
    st = scan.scan(raw, raw, ends)
    er = directional.error_rates(raw, ends)
    x = scan.observed(*st[:7], b, 1, np.ascontiguousarray(er[:, parameters.ER_COVERAGE]))
    donor = x[:, parameters.X_SINGLE_DONOR].astype(int)
    co = np.column_stack([a[np.arange(n), donor] for a in st[7:]]) / b
    co[donor < 0] = 0.0
    sig = cluster.signatures(raw)
    lp = graph_release.paths(x, st[0])
    # Force sample 1 and sample 5 to be KIND_PARTIAL (with different children) and sample 2 to be KIND_PAIR -> (1, 3)
    # that withhold withdraws via high unexplained exposure; sample 5 is unaffected.
    co_mod = co.copy()
    co_mod[1, 0] = 10.0
    co_mod[5, 0] = 10.0
    p_arr = np.full((n, 2), -1, dtype=np.int32)
    p_arr[2] = [1, 3]
    x_mod = x.copy()
    x_mod[1, parameters.X_SINGLE_DONOR] = 0.0
    x_mod[1, parameters.X_SINGLE_SCORE] = 1.0
    x_mod[1, parameters.X_SINGLE_RUNNER] = 0.1
    x_mod[5, parameters.X_SINGLE_DONOR] = 4.0
    x_mod[5, parameters.X_SINGLE_SCORE] = 1.0
    x_mod[5, parameters.X_SINGLE_RUNNER] = 0.1
    co_mod[1, 1] = 1.0
    co_mod[5, 1] = 1.0
    exp_high = (0.0, graph_release.GENERATION_SCALE * 3.0, 0.0, np.zeros(n, dtype=np.float64))

    seen_cs: list[np.ndarray] = []
    seen_args: list[tuple] = []
    orig_ls = graph_release._linkscore_core

    def _spy_ls(*args):
        # _linkscore_core(..., has_tr, cached_spread, p_edge) (D09-03 appended p_edge after cached_spread).
        seen_cs.append(np.asarray(args[-2]).copy())
        seen_args.append(args)
        return orig_ls(*args)

    def _fake_assemble(x_, p_, d_, h_, b_, f_, r_, co_, raw_, ends_, kind_, edges_, scores_, risk_, *rest):
        kind_[:] = parameters.KIND_UNRESOLVED
        edges_[:] = -1
        risk_[:] = 1.0
        kind_[1] = parameters.KIND_PARTIAL
        edges_[1, 0] = 0
        risk_[1, parameters.KIND_PARTIAL] = 1e-4
        kind_[5] = parameters.KIND_PARTIAL
        edges_[5, 0] = 4
        risk_[5, parameters.KIND_PARTIAL] = 1e-4
        kind_[2] = parameters.KIND_PAIR
        edges_[2] = [1, 3]
        risk_[2, parameters.KIND_PAIR] = 5e-4
        return np.zeros(n), np.zeros(n), np.zeros(n)

    monkeypatch.setattr(graph_release, "_linkscore_core", _spy_ls)
    monkeypatch.setattr(graph_release, "_assemble_core", _fake_assemble)
    res = graph_release._assessment_core.py_func(
        x_mod, p_arr, st[1], 1, b, flat, reuse, co_mod, raw, ends, curves, model, lp, er, sig, exp_high
    )
    assert len(seen_cs) == 1
    cs_used = seen_cs[0]
    assert float(cs_used[1]) == -1.0, "affected KIND_PARTIAL parent 1 must reset cs_none to -1"
    assert float(cs_used[5]) >= 0.0, "unaffected KIND_PARTIAL parent 5 must NOT reset cs_none to -1"
    assert np.all(np.delete(cs_used, 1) >= 0.0)

    # Confirm updated score/link for affected sample 1 matches full uncached cs_none = -1 identically.
    ls_args = list(seen_args[0])
    ls_args[-2] = np.full(n, -1.0, dtype=np.float64)
    ls_args[-3] = np.zeros(n, dtype=np.bool_)
    ref_link = orig_ls(*ls_args)
    assert_allclose(res[2][1, parameters.KIND_PARTIAL], ref_link[1], rtol=RTOL, atol=ATOL)
    assert_allclose(res[6][2][1], ref_link[1], rtol=RTOL, atol=ATOL)


def test_n14_pedigree_linear_and_nlogn_fixes():
    """N14: account_for_noise, loops, eligibility summary (N=50k), second_set top-3, scan.observed X_PAIR_REPEAT."""
    rng = np.random.default_rng(44606)

    # 1. preprocessing.account_for_noise
    for trial in range(20):
        nn = int(rng.integers(1, 50))
        x = rng.uniform(0, 0.01, size=(nn, parameters.X_WIDTH))
        scores = rng.uniform(0, 1.0, size=(nn, 4))
        if trial == 0:
            scores[0, 2] = -1e200
        kind = rng.integers(-1, 4, size=nn, dtype=np.int32)
        if trial == 1:
            kind[:] = parameters.KIND_UNRESOLVED
        edges = np.full((nn, 2), -1, dtype=np.int32)
        n_sing = int(np.count_nonzero(kind == parameters.KIND_SINGLE))
        if n_sing:
            edges[kind == parameters.KIND_SINGLE, 0] = rng.integers(-1, nn, size=n_sing, dtype=np.int32)
        risks = rng.uniform(0, 0.05, size=(nn, 4))
        kg, eg, rg = kind.copy(), edges.copy(), risks.copy()
        preprocessing.account_for_noise(x, scores, kg, eg, rg, 0.005)
        kr, er, rr = kind.copy(), edges.copy(), risks.copy()
        denom = max(1, nn - 1)
        for i in range(nn):
            if kr[i] != parameters.KIND_SINGLE:
                continue
            sup = 0.0
            for j in range(nn):
                if j != i:
                    v = (float(scores[j, 2]) / preprocessing.SINGLETON_SUPPORT_SCALE) ** 3 if scores[j, 2] > -1e100 else float("-inf")
                    sup += min(1.0, v)
            sup /= denom
            peer = float(x[i, parameters.X_PANEL_ERROR]) / preprocessing.PEER_ERROR_SCALE
            exp_v = sup / parameters.PANEL_MASS_SCALE
            extra = preprocessing.NOISE_WEIGHT * peer**2 / (1.0 + exp_v**2) + preprocessing.NAME_CONFLICT_WEIGHT * float(x[i, parameters.X_SINGLE_ERROR])
            rr[i, parameters.KIND_SINGLE] = min(1.0, float(rr[i, parameters.KIND_SINGLE]) * math.exp(min(40.0, extra)))
            if rr[i, parameters.KIND_SINGLE] > 0.005:
                p0 = int(er[i, 0])
                er[i, 0] = -1
                kr[i] = parameters.KIND_UNRESOLVED
                if p0 >= 0 and kr[p0] == parameters.KIND_ZERO:
                    kr[p0] = parameters.KIND_UNRESOLVED
        assert_array_equal(kg, kr)
        assert_array_equal(eg, er)
        assert_allclose(rg, rr, rtol=RTOL, atol=ATOL)

    # 2. graph_release.loops (iterative Tarjan SCC)
    for _ in range(100):
        nn = int(rng.integers(0, 40))
        edges = rng.integers(-2, max(1, nn), size=(nn, 2), dtype=np.int32) if nn else np.empty((0, 2), dtype=np.int32)
        edges[edges < 0] = -1
        ref = np.zeros(nn, bool)
        for r in range(nn):
            seen = {r}
            st = [r]
            while st and not ref[r]:
                c = st.pop()
                for k in (0, 1):
                    p = int(edges[c, k])
                    if p < 0:
                        continue
                    if p == r:
                        ref[r] = True
                    if p not in seen:
                        seen.add(p)
                        st.append(p)
        assert_array_equal(graph_release.loops(edges), ref)

    # 3. budget_release._unrestricted_eligibility_summary (exact + N=50,000 zero N x N alloc)
    for nn in (0, 1, 2, 3, 5, 17):
        ids = [f"s{i}" for i in range(nn)]
        assert budget_release._unrestricted_eligibility_summary(ids) == ParentEligibility.unrestricted(ids).summary()
    with pytest.raises(InputError, match="unique"):
        budget_release._unrestricted_eligibility_summary(["a", "a"])
    big_ids = [f"s{i}" for i in range(50_000)]
    tracemalloc.start()
    summary = budget_release._unrestricted_eligibility_summary(big_ids)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert summary.sample_count == 50_000
    assert summary.eligible_child_count == 50_000
    assert summary.candidate_parent_sample_count == 50_000
    assert summary.minimum_parent_candidates_per_target == 49_999
    assert summary.maximum_parent_candidates_per_target == 49_999
    assert summary.minimum_parent_pairs_per_target == 49_999 * 49_998 // 2
    assert summary.maximum_parent_pairs_per_target == 49_999 * 49_998 // 2
    # ~np.eye(50_000, bool) would allocate ~2.5 GB; direct summary uses a few MiB for the ID set/tuple.
    assert peak < 20 * 1024 * 1024

    # 4. second_set._score_target O(N) top-3 scan (incl. ties and miss > cov)
    nn = 12
    d = np.full((nn, nn, 8), 0, dtype=np.int32)
    d[:, :, parameters.D_KNOWN] = 100
    d[:, :, parameters.D_INCOMPATIBLE] = 1
    children = np.ones(nn, dtype=np.float64)
    child_off = np.zeros(nn + 1, dtype=np.int32)
    child_idx = np.empty(0, dtype=np.int32)
    depth = np.zeros(nn, dtype=np.float64)
    child_w_empty = np.empty(0, dtype=np.float64)
    for miss_vals in (
        np.array([0, 0, 1, 1, 1, 5, 5, 9, 12, 20, 30, 40], dtype=np.int64),
        np.array([0, 0, 500, 400, 300, 600, 700, 800, 900, 1000, 1100, 1200], dtype=np.int64),
    ):
        cov = np.full(nn, 100, dtype=np.int64)
        off = np.zeros(nn, dtype=np.int64)
        wcov = np.full(nn, 10, dtype=np.int64)
        members = np.zeros((nn, nn), dtype=np.bool_)
        scale = np.zeros(nn, dtype=np.float64)
        second_set._score_target(
            0, np.int32(1), d, 100, 2, children, child_off, child_idx, depth,
            0.5, 0.0, 0.0, 0.0, 0.0, members, scale, cov, miss_vals, off, wcov, child_w_empty,
        )
        rank = np.full(nn, 2.0)
        rank[2:] = (miss_vals[2:] + 0.5) / (cov[2:] + 1.0)
        s_ord = np.sort(rank)
        exp_mem = np.zeros(nn, bool)
        for j in range(2, nn):
            if rank[j] <= s_ord[1] or rank[j] <= s_ord[0]:
                exp_mem[j] = True
        assert_array_equal(members[0], exp_mem)

    # 5. scan.observed X_PAIR_REPEAT (duplicates, distinct orderings, -1 pairs)
    for _ in range(20):
        nn = int(rng.integers(3, 50))
        bb = 30
        pair = rng.integers(-1, min(nn, 5), size=(nn, 2), dtype=np.int32)
        pair[pair[:, 0] < 0, 1] = -1
        pair[pair[:, 1] < 0, 0] = -1
        d_mat = rng.integers(0, bb, size=(nn, nn, 8), dtype=np.int32)
        best = rng.uniform(0, 0.2, size=nn)
        second = best + rng.uniform(0, 0.2, size=nn)
        containing = rng.uniform(0, 0.5, size=(nn, nn))
        err = rng.uniform(0, 0.1, size=nn)
        cov = rng.uniform(0.1, 1.0, size=nn)
        x = scan.observed(pair, d_mat, best, second, containing, err, cov, bb, 2)
        mass = np.where(pair[:, 0] >= 0, np.exp(-40 * err) * (-np.expm1(-30 * (second - best))), 0.0)
        ref_rep = np.zeros(nn)
        for c in range(nn):
            if pair[c, 0] < 0:
                continue
            for i in range(nn):
                if i != c and pair[i, 0] == pair[c, 0] and pair[i, 1] == pair[c, 1]:
                    ref_rep[c] += mass[i] ** 2
        assert_allclose(x[:, parameters.X_PAIR_REPEAT], ref_rep, rtol=RTOL, atol=ATOL)


def test_overloads_clean_for_recombination_and_pedigree():
    """Zero undeclared or stale kernel overloads across recombination/ and pedigree/."""
    for mod_prefix in ("haplotype_reconstruction.science.recombination.", "haplotype_reconstruction.science.pedigree."):
        for decl in declarations():
            if decl.module.startswith(mod_prefix) and decl.overloads:
                undeclared = set(decl.dispatcher.signatures) - set(decl.overloads)
                assert not undeclared, f"{decl.module}.{decl.function} undeclared: {undeclared}"
    j_funcs = {
        decl.function
        for decl in declarations()
        if decl.module == "haplotype_reconstruction.science.recombination.junctions" and decl.overloads
    }
    assert set(junctions._OVERLOADS.keys()) == j_funcs
    assert len(ped_budget_kernels.OVERLOADS) == 57
