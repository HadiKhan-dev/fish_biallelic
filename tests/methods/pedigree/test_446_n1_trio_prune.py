"""Regression tests for v4.46 N1 trio-scan candidate pruning in ``science.pedigree.budget.scan``.

Covers:
- Parameter & Numba overload hygiene: ``TRIO_SCAN_CANDIDATE_CAP == 128`` (plain ``int``,
  ``BudgetConstants`` field inventory), ``scan.scan``
  declares ``omit(128)|i64`` with zero duplicates or undeclared compiles under
  ``install_signature_guard()``, and all ``overloads=()`` inline helpers emit zero standalone signatures.
- Parity with exhaustive scanning whenever ``N - 1 <= candidate_cap``
  (including ``N = 0, 1, 2, 129`` at default 128) and when ``<= candidate_cap`` peers have ``d_known > 0``.
- Edge cases: ``candidate_cap in (-5, 0, 1, 2, 3)``, ``bins == 0``, word boundaries
  ``bins in (1, 63, 64, 65, 130)``, empty component spans, exact ``best == second`` ties,
  canonical ``pair[c, 0] > pair[c, 1]`` ordering, and A26-04 silent-sample preservation.
- ``_select_candidates`` dual-list heap parity against a pure-Python reference (including exact ties,
  ``d_known == 0``, extreme orientation scores where ``exp`` overflows/underflows, and intact cutoff groups).
- Exact Phase-3 tiled anchor refinement (using the shared profile):
  equivalent ``containing``, ``residual``, and ``callable_bins`` on all ``<= 2 N`` reverse-pair
  entries ``(p, c), (q, c)`` and all ``<= N`` unique single-donor entries ``(c, donor[c])``,
  multi-tile focal (``deg > _ANCHOR_TILE = 64``), adversarial low-coverage & 0-overlap comparators
  outside ``cand[c]``, reverse/single-donor deduplication, and full ``budget.predict`` parity.
- Prolific-F1 trap (150 zero-error F2 offspring + 2 true G0 parents, including 90%-masked parent)
  and sub-cubic ``O(N^2)`` empirical scaling + structural bound checks.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import time
from pathlib import Path

import numpy as np
import pytest
from numba import njit
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations, install_signature_guard, sigs
from haplotype_reconstruction.science.pedigree import budget
from haplotype_reconstruction.science.pedigree.budget import parameters, scan
from haplotype_reconstruction.science.pedigree.budget.parameters import (
    D_DONOR_CHANGES,
    D_FORCED_EXCHANGES,
    D_INCOMPATIBLE,
    D_KNOWN,
    D_LONGEST_TRACT,
    TRIO_SCAN_CANDIDATE_CAP,
    X_PAIR_REVERSE,
    X_SINGLE_DONOR,
    X_SINGLE_IN_BEST_PAIR,
)
from haplotype_reconstruction.science.pedigree.budget.preprocessing import reduced
from haplotype_reconstruction.science.pedigree.kernels import budget as ped_budget_kernels
from haplotype_reconstruction.stages.pedigree import model_data
from tests.support.pedigree import identical_evidence

install_signature_guard()

REPO_ROOT = Path(__file__).resolve().parents[3]
# Tolerance well above float64 ULP drift (~1e-15) and far below any decision threshold.
RTOL, ATOL = 1e-9, 1e-10


def _ref_select_candidates(dyad: np.ndarray, c: int, bins: int, cap: int) -> np.ndarray:
    if cap <= 0:
        return np.empty(0, dtype=np.int32)
    n = dyad.shape[0]
    b_safe = max(1, bins)
    k1 = cap // 2
    scored = []
    for j in range(n):
        if j == c:
            continue
        v = int(dyad[c, j, D_KNOWN])
        if v == 0:
            continue
        u = (int(dyad[j, c, D_DONOR_CHANGES]) - int(dyad[c, j, D_DONOR_CHANGES])) / 2.0
        w = float(int(dyad[c, j, D_FORCED_EXCHANGES]) - int(dyad[j, c, D_FORCED_EXCHANGES]))
        z = -0.5 * u - 0.5 * w
        neg_lo = (z + math.log1p(math.exp(-z))) if z > 0.0 else math.log1p(math.exp(z))
        rate = (int(dyad[c, j, D_INCOMPATIBLE]) + 0.5) / (v + 1.0)
        tract = int(dyad[c, j, D_LONGEST_TRACT]) / v
        log_sc = -32.0 * rate - 32.0 * tract - neg_lo + math.log(v / b_safe)
        scored.append((j, log_sc, rate, tract, neg_lo, v))
    def whole_groups(rows, key, quota):
        ranked = sorted(rows, key=key)
        return {t[0] for t in ranked[:quota] if len(ranked) <= quota or key(t) < key(ranked[quota])}

    l1 = whole_groups(scored, lambda t: -t[1], k1)
    rem = [t for t in scored if t[0] not in l1]
    l2 = whole_groups(rem, lambda t: (t[2], t[3], t[4], -t[5]), cap - len(l1))
    return np.array(sorted(l1 | l2), dtype=np.int32)


def _assert_anchors_exact(st_pr, st_ex, bins: int, n_contigs: int = 1) -> None:
    pair_pr, dyad_pr, best_pr, second_pr, con_pr, mis_pr, ov_pr, res_pr, cal_pr = st_pr
    _, dyad_ex, _, _, con_ex, _, _, res_ex, cal_ex = st_ex
    assert_allclose(dyad_pr, dyad_ex, rtol=RTOL, atol=ATOL)
    x_pr = scan.observed(pair_pr, dyad_pr, best_pr, second_pr, con_pr, mis_pr, ov_pr, bins, n_contigs)
    x_ref = scan.observed(pair_pr, dyad_pr, best_pr, second_pr, con_ex, mis_pr, ov_pr, bins, n_contigs)
    n = pair_pr.shape[0]
    for c in range(n):
        p, q = int(pair_pr[c, 0]), int(pair_pr[c, 1])
        if p >= 0:
            assert p > q >= 0 and p != c and q != c
            for par in (p, q):
                assert_allclose(con_pr[par, c], con_ex[par, c], rtol=RTOL, atol=ATOL)
                assert_allclose(res_pr[par, c], res_ex[par, c], rtol=RTOL, atol=ATOL)
                assert_allclose(cal_pr[par, c], cal_ex[par, c], rtol=RTOL, atol=ATOL)
        d = int(x_pr[c, X_SINGLE_DONOR])
        if d >= 0:
            assert_allclose(con_pr[c, d], con_ex[c, d], rtol=RTOL, atol=ATOL)
            assert_allclose(res_pr[c, d], res_ex[c, d], rtol=RTOL, atol=ATOL)
            assert_allclose(cal_pr[c, d], cal_ex[c, d], rtol=RTOL, atol=ATOL)
    assert_allclose(x_pr[:, X_PAIR_REVERSE], x_ref[:, X_PAIR_REVERSE], rtol=RTOL, atol=ATOL)
    assert_allclose(x_pr[:, X_SINGLE_IN_BEST_PAIR], x_ref[:, X_SINGLE_IN_BEST_PAIR], rtol=RTOL, atol=ATOL)


def _meiosis(rng: np.random.Generator, raw: np.ndarray, parent: int, ends: np.ndarray, rate: float = 2.0) -> np.ndarray:
    b = raw.shape[1]
    gam = np.empty(b, dtype=np.int16)
    lo = 0
    for hi in ends:
        hi_i = int(hi)
        phase = int(rng.integers(0, 2))
        n_co = int(rng.poisson(rate))
        cuts = sorted(rng.integers(lo + 1, hi_i, size=n_co).tolist()) if n_co and hi_i - lo > 1 else []
        cur = lo
        for cut in cuts:
            gam[cur:cut] = raw[parent, cur:cut, phase]
            phase ^= 1
            cur = cut
        gam[cur:hi_i] = raw[parent, cur:hi_i, phase]
        lo = hi_i
    return gam


def test_parameter_and_overload_hygiene():
    assert TRIO_SCAN_CANDIDATE_CAP == 128
    assert type(TRIO_SCAN_CANDIDATE_CAP) is int
    # The exhaustive scan cap is independent of the 22 transmission checks and risk settings.
    assert len(dataclasses.fields(parameters.BudgetConstants)) == 37
    assert {k for k in ped_budget_kernels.OVERLOADS if k.startswith("scan.")} == {
        "scan.direction_conflicts", "scan.metrics", "scan.observed", "scan.popcount", "scan.scan", "scan.whole_score",
    }

    scan_sigs = set(ped_budget_kernels.OVERLOADS["scan.scan"])
    assert len(scan_sigs) == len(ped_budget_kernels.OVERLOADS["scan.scan"])
    schema = f"(i64[1]*2, f64[1]*2), i16[3], i64[1], omit({TRIO_SCAN_CANDIDATE_CAP})|i64, omit(None)|i64[2]"
    assert set(sigs(schema)) <= scan_sigs

    for rel in (
        "haplotype_reconstruction/science/pedigree/budget/scan.py",
        "haplotype_reconstruction/science/pedigree/budget/parameters.py",
        "haplotype_reconstruction/science/pedigree/kernels/budget.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "types.Array(" not in src

    # Exercise both 3-arg (omitted default) and 4-arg (exact & pruned) dispatches.
    rng = np.random.default_rng(44610)
    arr = rng.integers(-1, 5, size=(12, 20, 2), dtype=np.int16)
    ends = np.array([20], dtype=np.int64)
    scan.scan(identical_evidence(arr), arr, ends)
    scan.scan(identical_evidence(arr), arr, ends, 12)
    scan.scan(identical_evidence(arr), arr, ends, 4)

    for decl in declarations():
        if decl.module != scan.__name__:
            continue
        assert decl.cache is True, f"{decl.function} missing cache=True"
        assert len(decl.overloads) == len(set(decl.overloads))
        extra = {tuple(sig) for sig in decl.dispatcher.signatures} - set(decl.overloads)
        assert not extra, f"{decl.function} compiled undeclared overloads: {extra}"


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 10, 20, 129])
def test_exact_bit_identity_when_n_minus_1_le_cap(n: int):
    rng = np.random.default_rng(44620 + n)
    b = 18 if n > 20 else 70
    local = rng.integers(-1, 6, size=(n, b, 2), dtype=np.int16)
    raw = np.where(local < 0, np.int16(-1), (local * 2 + rng.integers(0, 2, size=local.shape)).astype(np.int16))
    ends = np.array([b // 2, b], dtype=np.int64) if b >= 2 else np.array([b], dtype=np.int64)
    ref = scan.scan(identical_evidence(raw, local), raw, ends, max(n + 5, TRIO_SCAN_CANDIDATE_CAP + 10))
    got_def = scan.scan(identical_evidence(raw, local), raw, ends)
    got_edge = scan.scan(identical_evidence(raw, local), raw, ends, max(0, n - 1))
    assert_array_equal(ref[0], got_def[0])
    assert_array_equal(ref[0], got_edge[0])
    for a, b_, c_ in zip(ref[1:], got_def[1:], got_edge[1:], strict=True):
        assert_allclose(b_, a, rtol=RTOL, atol=ATOL)
        assert_allclose(c_, a, rtol=RTOL, atol=ATOL)


def test_exact_when_observed_peers_within_cap_and_edge_cases():
    rng = np.random.default_rng(44630)
    # 1. N = 30, cap = 10 (N - 1 = 29 > 10), only 10 samples observed -> every focal has <= 9 obs peers -> exact.
    raw = np.full((30, 80, 2), -1, dtype=np.int16)
    raw[:10] = rng.integers(-1, 6, size=(10, 80, 2), dtype=np.int16)
    ends = np.array([0, 40, 40, 80], dtype=np.int64)  # includes empty component spans
    ref = scan.scan(identical_evidence(raw), raw, ends, 30)
    got = scan.scan(identical_evidence(raw), raw, ends, 10)
    assert_array_equal(ref[0], got[0])
    for a, b_ in zip(ref[1:], got[1:], strict=True):
        assert_allclose(b_, a, rtol=RTOL, atol=ATOL)  # all observed peers fit inside cap

    # 2. Small / non-positive candidate_cap values.
    small = rng.integers(0, 6, size=(12, 40, 2), dtype=np.int16)
    ends_s = np.array([40], dtype=np.int64)
    ref_s = scan.scan(identical_evidence(small), small, ends_s, 12)
    for cap in (-5, 0, 1, 2, 3):
        st = scan.scan(identical_evidence(small), small, ends_s, cap)
        _assert_anchors_exact(st, ref_s, 40)
        if cap <= 2:
            assert np.all(st[0] == -1)

    # 3. bins == 0 under pruned branch.
    empty = np.empty((10, 0, 2), dtype=np.int16)
    empty_ends = np.empty(0, dtype=np.int64)
    ref_e = scan.scan(identical_evidence(empty), empty, empty_ends, 10)
    got_e = scan.scan(identical_evidence(empty), empty, empty_ends, 3)
    assert_array_equal(ref_e[0], got_e[0])
    for a, b_ in zip(ref_e[1:], got_e[1:], strict=True):
        assert_allclose(b_, a, rtol=RTOL, atol=ATOL)  # zero-bin inputs

    # 4. Word boundaries (1, 63, 64, 65, 130) with missingness + A26-04 silent sample.
    for b in (1, 63, 64, 65, 130):
        loc = rng.integers(-1, 5, size=(18, b, 2), dtype=np.int16)
        loc[17] = -1  # all-missing sample must not zero callable_bins/residual
        raw_b = loc.copy()
        en = np.array([b], dtype=np.int64)
        ref_b = scan.scan(identical_evidence(raw_b, loc), raw_b, en, 18)
        got_b = scan.scan(identical_evidence(raw_b, loc), raw_b, en, 6)
        _assert_anchors_exact(got_b, ref_b, b)
        assert np.all(got_b[7][17] == 0) and np.all(got_b[8][17] == 0)

    # 5. Exact best == second tie resets pair[c] to (-1, -1) under pruning.
    tied = np.zeros((14, 64, 2), dtype=np.int16)
    tied[0, :, 0] = 0
    tied[0, :, 1] = 1
    for j in range(1, 5):
        tied[j, :, 0] = 0
        tied[j, :, 1] = 1
    tied[5:] = rng.integers(2, 9, size=(9, 64, 2), dtype=np.int16)
    st_t = scan.scan(identical_evidence(tied), tied, np.array([64], dtype=np.int64), 6)
    assert st_t[0][0].tolist() == [-1, -1]
    assert st_t[5][0] == 0.0 and st_t[6][0] == 0.0  # exact: tie reset


def test_select_candidates_matches_reference_with_ties_and_extreme_orientation():
    rng = np.random.default_rng(44640)
    n, bins = 40, 1000
    dyad = np.zeros((n, n, 8), dtype=np.int32)
    dyad[:, :, D_KNOWN] = rng.integers(0, 1001, size=(n, n), dtype=np.int32)
    dyad[:, :, D_INCOMPATIBLE] = rng.integers(0, np.maximum(1, dyad[:, :, D_KNOWN]), dtype=np.int32)
    dyad[:, :, D_LONGEST_TRACT] = rng.integers(0, np.maximum(1, dyad[:, :, D_INCOMPATIBLE] + 1), dtype=np.int32)
    dyad[:, :, D_DONOR_CHANGES] = rng.integers(0, 5000, size=(n, n), dtype=np.int32)
    dyad[:, :, D_FORCED_EXCHANGES] = rng.integers(0, 5000, size=(n, n), dtype=np.int32)
    for i in range(n):
        dyad[i, i, :] = 0
    # Inject exact ties on samples 5..8 for focal 0, and a silent sample 9.
    for j in (6, 7, 8):
        dyad[0, j] = dyad[0, 5]
        dyad[j, 0] = dyad[5, 0]
    dyad[0, 9, D_KNOWN] = 0
    # Inject extreme orientation z = +-4000 (where exp overflows/underflows) on samples 10, 11.
    dyad[0, 10, D_KNOWN] = dyad[0, 11, D_KNOWN] = 800
    dyad[0, 10, D_INCOMPATIBLE] = dyad[0, 11, D_INCOMPATIBLE] = 0
    dyad[10, 0, D_DONOR_CHANGES] = 16000
    dyad[0, 10, D_DONOR_CHANGES] = 0
    dyad[11, 0, D_DONOR_CHANGES] = 0
    dyad[0, 11, D_DONOR_CHANGES] = 16000

    @njit
    def _call_select(d, c_i, n_i, b_i, cap_i):
        return scan._select_candidates(d, c_i, n_i, b_i, cap_i)

    for c in (0, 5, 19, 39):
        for cap in (0, 1, 2, 3, 5, 12, 25, n):
            got, m_c, _ = _call_select(dyad, c, n, bins, cap)
            ref = _ref_select_candidates(dyad, c, bins, cap)
            assert m_c == len(ref)
            assert_array_equal(got, ref)  # exact: deterministic integer sample indices
            if m_c > 1:
                assert np.all(np.diff(got) > 0)
            assert c not in set(got.tolist())
            assert all(int(dyad[c, int(j), D_KNOWN]) > 0 for j in got)

    # Also test when fewer than cap // 2 peers are observed (early-exit branch).
    dyad_sparse = np.zeros((20, 20, 8), dtype=np.int32)
    for j in (3, 17, 7):
        dyad_sparse[0, j, D_KNOWN] = 50
    got_sp, m_sp, _ = _call_select(dyad_sparse, 0, 20, 100, 12)
    assert m_sp == 3
    assert_array_equal(got_sp, np.array([3, 7, 17], dtype=np.int32))


def test_phase3_anchor_refinement_adversarial_lowcov_and_multitile():
    rng = np.random.default_rng(44650)

    # 1. Randomized mixed panels with missingness across forced caps.
    for seed in (1, 2, 3):
        r = np.random.default_rng(44650 + seed)
        n, b = 36, 150
        raw = r.integers(0, 12, size=(n, b, 2), dtype=np.int16)
        raw[r.random((n, b)) < 0.20] = -1
        # Make several realistic parent-offspring pairs so reverse pairs and single donors both fire.
        for c in range(6, 20):
            p, q = int(r.integers(0, 6)), int(r.integers(0, 6))
            if p == q:
                q = (p + 1) % 6
            raw[c, :, 0] = raw[p, :, 0]
            raw[c, :, 1] = raw[q, :, 1]
        ends = np.array([50, 100, 150], dtype=np.int64)
        ref = scan.scan(identical_evidence(raw), raw, ends, n)
        for cap in (4, 6, 10, 16):
            st = scan.scan(identical_evidence(raw), raw, ends, cap)
            _assert_anchors_exact(st, ref, b, 3)

    # 2. Adversarial low-coverage comparator q_low outside cand[0] + silent q_zero + disjoint q_disj.
    n, b = 30, 128
    raw = np.full((n, b, 2), -1, dtype=np.int16)
    # Focal 0 = (0, 1), donor 1 = (0, 2) (only 1 allele shared, intact -> unique strong single donor).
    raw[0, :, 0] = 0
    raw[0, :, 1] = 1
    raw[1, :, 0] = 0
    raw[1, :, 1] = 2
    # Fill samples 2..20 as noisy high-coverage relatives that outrank q_low in cand[0].
    for j in range(2, 21):
        raw[j, :, 0] = 0
        raw[j, :, 1] = 3
        raw[j, : 2 + j, 0] = 9  # slight incompatibility so 1 remains unique best single donor
    # Make focal 0 missing on bins 100..127 so q_disj (observed only on 100..127) has 0 joint overlap.
    raw[0, 100:] = -1
    # q_low = 25: observed only on 3 bins (10..12), completely incompatible on those 3 bins -> drops callable_bins to 3!
    raw[25, 10:13, :] = 15
    # q_zero = 26: completely missing (must be ignored).
    # q_disj = 27: observed only where focal 0 is missing (must be ignored).
    raw[27, 100:, :] = 15
    # Remaining 21..24, 28..29: moderately noisy full-coverage.
    for j in (21, 22, 23, 24, 28, 29):
        raw[j, :100, :] = 0
        raw[j, :40, :] = 14
    ends = np.array([b], dtype=np.int64)
    ref = scan.scan(identical_evidence(raw), raw, ends, n)
    st = scan.scan(identical_evidence(raw), raw, ends, 6)
    _assert_anchors_exact(st, ref, b)
    x_st = scan.observed(*st[:7], b, 1)
    d0 = int(x_st[0, X_SINGLE_DONOR])
    assert d0 == 1
    assert int(st[8][0, d0]) == 3

    # 3. Multi-tile focal: parent 0 has 110 children across 10 mates (> _ANCHOR_TILE = 64) under cap = 8.
    n_mt, b_mt = 130, 128
    ends_mt = np.array([b_mt], dtype=np.int64)
    raw_mt = np.empty((n_mt, b_mt, 2), dtype=np.int16)
    for p in range(11):
        raw_mt[p, :, 0] = 2 * p
        raw_mt[p, :, 1] = 2 * p + 1
    for i in range(110):
        mate = 1 + (i % 10)
        raw_mt[11 + i, :, 0] = _meiosis(rng, raw_mt, 0, ends_mt, rate=2.0)
        raw_mt[11 + i, :, 1] = _meiosis(rng, raw_mt, mate, ends_mt, rate=2.0)
    for i in range(121, n_mt):
        raw_mt[i, :, 0] = 30 + i
        raw_mt[i, :, 1] = 31 + i
    raw_mt[rng.random((n_mt, b_mt)) < 0.05] = -1
    ref_mt = scan.scan(identical_evidence(raw_mt), raw_mt, ends_mt, n_mt)
    st_mt = scan.scan(identical_evidence(raw_mt), raw_mt, ends_mt, 8)
    # Confirm parent 0 actually exceeds _ANCHOR_TILE reverse-pair anchors.
    deg0 = int(np.sum((st_mt[0][:, 0] == 0) | (st_mt[0][:, 1] == 0)))
    assert deg0 > scan._ANCHOR_TILE
    _assert_anchors_exact(st_mt, ref_mt, b_mt)


def test_prolific_f1_trap_and_low_coverage_parent(monkeypatch):
    """F1 with 2 true G0 parents + 150 zero-error F2 offspring retains both G0 parents under pruning."""
    rng = np.random.default_rng(44660)
    n_total, n_f2, b = 200, 150, 400
    sizes = np.array([100, 100, 100, 100], dtype=np.int64)
    ends = np.cumsum(sizes, dtype=np.int64)
    raw = np.empty((n_total, b, 2), dtype=np.int16)
    for idx in (0, 1, 3, 4):
        raw[idx, :, 0] = 2 * idx
        raw[idx, :, 1] = 2 * idx + 1
    # F1 = 2 from (0, 1); mate = 5 from (3, 4)
    raw[2, :, 0] = _meiosis(rng, raw, 0, ends, rate=2.0)
    raw[2, :, 1] = _meiosis(rng, raw, 1, ends, rate=2.0)
    raw[5, :, 0] = _meiosis(rng, raw, 3, ends, rate=2.0)
    raw[5, :, 1] = _meiosis(rng, raw, 4, ends, rate=2.0)
    for i in range(n_f2):
        raw[6 + i, :, 0] = _meiosis(rng, raw, 2, ends, rate=2.0)
        raw[6 + i, :, 1] = _meiosis(rng, raw, 5, ends, rate=2.0)
    for idx in range(6 + n_f2, n_total):
        raw[idx, :, 0] = int(rng.integers(12, 28))
        raw[idx, :, 1] = int(rng.integers(12, 28))
    # Mask 90% of true parent 0's bins (low coverage) + 5% global missingness.
    raw[0, rng.random(b) < 0.90] = -1
    raw[rng.random((n_total, b)) < 0.05] = -1
    local = raw.copy()

    st_ex = scan.scan(identical_evidence(raw, local), raw, ends, n_total)
    for cap in (32, TRIO_SCAN_CANDIDATE_CAP):
        st_pr = scan.scan(identical_evidence(raw, local), raw, ends, cap)
        assert st_pr[0][2].tolist() == [1, 0]
        assert st_pr[0][5].tolist() == [4, 3]
        assert_array_equal(st_pr[0][6 : 6 + n_f2], st_ex[0][6 : 6 + n_f2])
        _assert_anchors_exact(st_pr, st_ex, b, 4)

    # Full budget.predict parity with exact vs default cap=128 (N=200 > 129, pruned path exercised end-to-end).
    curves = model_data.tables()
    model = model_data.models()
    cl_pr = budget.predict(raw, sizes, 4, identical_evidence(raw), curves=curves, model=model)
    order = rng.permutation(n_total)
    cl_perm = budget.predict(raw[order], sizes, 4, identical_evidence(raw[order]), curves=curves, model=model)
    assert_array_equal(cl_perm.kind, cl_pr.kind[order])
    remapped = np.where(cl_perm.edges < 0, -1, order[cl_perm.edges])
    assert_array_equal(np.sort(remapped, axis=1), np.sort(cl_pr.edges[order], axis=1))
    assert_array_equal(cl_perm.search_counts, cl_pr.search_counts[order])
    assert_allclose(cl_perm.risks, cl_pr.risks[order], rtol=RTOL, atol=ATOL)
    monkeypatch.setattr(
        budget, "_scan_panel", lambda ev, ra, en, cap, counts: scan.scan(ev, ra, en, ra.shape[0], counts)
    )
    cl_ex = budget.predict(raw, sizes, 4, identical_evidence(raw), curves=curves, model=model)
    assert_array_equal(cl_pr.kind, cl_ex.kind)
    assert_array_equal(cl_pr.edges, cl_ex.edges)
    assert_array_equal(cl_pr.second_set, cl_ex.second_set)
    # Also confirm reduced() + forced cap=4 matches exact on a smaller panel's anchor entries.
    loc_r, raw_r, sz_r = reduced(local[:30], raw[:30], sizes)
    en_r = np.cumsum(sz_r, dtype=np.int64)
    evidence = identical_evidence(raw_r, loc_r)
    _assert_anchors_exact(scan.scan(evidence, raw_r, en_r, 4), scan.scan(evidence, raw_r, en_r, 30), loc_r.shape[1], 4)


def test_subcubic_scaling_and_structural_bounds():
    # Guard parallel decomposition. The timing below separately probes panel scaling.
    src = (REPO_ROOT / "haplotype_reconstruction/science/pedigree/budget/scan.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="scan.py")
    assert "if n - 1 <= cap:" in src
    scan_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "scan")
    # Four parallel loops over ordered dyads, pair proposals, single donors and anchor tiles.
    pranges = [
        node
        for node in ast.walk(scan_fn)
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and isinstance(node.iter.func, ast.Name)
        and node.iter.func.id == "prange"
    ]
    assert len(pranges) == 4

    # Empirical scaling on N=250 vs N=500 with cap=64, B=512 (ratio ~3-4x, well below O(N^3)'s 8x).
    rng = np.random.default_rng(44670)
    b = 512
    ends = np.array([256, 512], dtype=np.int64)
    times = {}
    for n in (250, 500):
        arr = np.repeat(rng.integers(0, 12, size=(n, 16, 2), dtype=np.int16), b // 16, axis=1)
        arr = np.ascontiguousarray(arr)
        evidence = identical_evidence(arr)
        scan.scan(evidence, arr, ends, 64)  # warm
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            scan.scan(evidence, arr, ends, 64)
            samples.append(time.perf_counter() - t0)
        times[n] = float(np.median(samples))
    assert times[500] / max(times[250], 1e-6) < 6.5, f"unexpected super-quadratic scaling: {times}"
