"""Release 4.46.0 regression tests for exact O(K^3) site_posterior fixes A-1 and A-2.

A-1 replaces the O(K^2) guarded positive scan per (i, j) flip in ``_flip_gains_core`` with an exact
zero-subtraction O(m^2) 6-region prefix/suffix table (``_build_pos_flip_tables``), paired with an O(1)
capped sparse fast path (``_SPARSE_POS_LIMIT``) and O(1) dense probe (``_DENSE_TABLE_HITS``).
A-2 reuses the 6-region table in ``_ball_weights_core`` for flip sizes <= 2, folds fixed non-core
bits (``_fold_positive_core``) for flip sizes >= 3 and ``_core_cube_core``, and evaluates all 2**c
core assignments in O(2**c) with zero subtraction (``_positive_quadratic_values``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly.alleles import gap_refit, site_posterior as sp
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE

pytestmark = pytest.mark.method_unit("u09")

# Standard float tolerance well above ULP / summation-order drift and well below meaningful likelihood scale.
_FTOL = dict(rtol=1e-9, atol=1e-10)
_TINY = float(sp.TINY_LIKELIHOOD)
_LOG_TINY = math.log(_TINY)


def _brute_pos(c0_s: float, u_s: np.ndarray, p_s: np.ndarray, b: np.ndarray) -> float:
    m = len(b)
    terms = [float(c0_s)]
    for i in range(m):
        bi = int(b[i])
        terms.append(float(u_s[i, bi]))
        for j in range(i + 1, m):
            terms.append(float(p_s[i, j, bi + int(b[j])]))
    return math.fsum(terms)


def _brute_flip_gains(couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, base, field):
    n, m = field.shape
    single = np.empty(m, dtype=np.float64)
    pair = np.zeros((m, m), dtype=np.float64)
    saddle = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        s_i = 1.0 - 2.0 * int(b[i])
        single[i] = s_i * float(prior[i])
        for j in range(i + 1, m):
            pair[i, j] = s_i * float(prior[i]) + (1.0 - 2.0 * int(b[j])) * float(prior[j])
    guard_scale = float(sp.POLYNOMIAL_CANCELLATION)
    for s in range(n):
        if not use[s]:
            continue
        ref = float(base[s])
        log_ref = math.log(max(ref, _TINY))
        use_g = bool(guarded and sample_guarded[s])
        guard = guard_scale * float(scales[s]) if use_g else -1.0
        b_arr = np.array(b, dtype=np.int64, copy=True)
        log_s = np.empty(m, dtype=np.float64)
        for i in range(m):
            s_i = 1.0 - 2.0 * int(b_arr[i])
            val = ref + s_i * float(field[s, i])
            if use_g and val < guard:
                b_arr[i] = 1 - b_arr[i]
                val = _brute_pos(c0[s], u_pos[s], p_pos[s], b_arr)
                b_arr[i] = 1 - b_arr[i]
            ls = math.log(max(val, _TINY))
            log_s[i] = ls
            single[i] += ls - log_ref
        for i in range(m):
            s_i = 1.0 - 2.0 * int(b_arr[i])
            rf = ref + s_i * float(field[s, i])
            for j in range(i + 1, m):
                s_j = 1.0 - 2.0 * int(b_arr[j])
                val = rf + s_j * float(field[s, j]) + s_i * s_j * float(couplings[s, i, j])
                if use_g and val < guard:
                    b_arr[i] = 1 - b_arr[i]
                    b_arr[j] = 1 - b_arr[j]
                    val = _brute_pos(c0[s], u_pos[s], p_pos[s], b_arr)
                    b_arr[j] = 1 - b_arr[j]
                    b_arr[i] = 1 - b_arr[i]
                l11 = math.log(max(val, _TINY))
                pair[i, j] += l11 - log_ref
                saddle[i, j] += float(sp._saddle_weight(log_ref, log_s[i], log_s[j], l11))
    return single, pair, saddle


def _brute_core_cube(c0, u_pos, p_pos, use, b, core):
    n = len(use)
    c = len(core)
    count = 1 << c
    ll = np.zeros(count, dtype=np.float64)
    for s in range(n):
        if not use[s]:
            continue
        b_tmp = np.array(b, dtype=np.int64, copy=True)
        for code in range(count):
            for t in range(c):
                b_tmp[int(core[t])] = (code >> t) & 1
            ll[code] += math.log(max(_brute_pos(c0[s], u_pos[s], p_pos[s], b_tmp), _TINY))
    return ll


def _brute_ball_weights(couplings, c0, u_pos, p_pos, scales, use, sample_guarded, guarded, prior, b, core, flips, sizes, base, field):
    n = len(use)
    count = len(sizes)
    ll = np.zeros(count, dtype=np.float64)
    lp = np.zeros(count, dtype=np.float64)
    for cfg in range(count):
        lp[cfg] = sum((1.0 - 2.0 * int(b[int(core[int(flips[cfg, a])])])) * float(prior[int(core[int(flips[cfg, a])])]) for a in range(int(sizes[cfg])))
    guard_scale = float(sp.POLYNOMIAL_CANCELLATION)
    for s in range(n):
        if not use[s]:
            continue
        ref = float(base[s])
        log_ref = math.log(max(ref, _TINY))
        use_g = bool(guarded and sample_guarded[s])
        guard = guard_scale * float(scales[s]) if use_g else -1.0
        b_arr = np.array(b, dtype=np.int64, copy=True)
        for cfg in range(1, count):
            sz = int(sizes[cfg])
            val = ref
            for a in range(sz):
                ci = int(core[int(flips[cfg, a])])
                si = 1.0 - 2.0 * int(b_arr[ci])
                val += si * float(field[s, ci])
                for d in range(a):
                    cj = int(core[int(flips[cfg, d])])
                    val += si * (1.0 - 2.0 * int(b_arr[cj])) * float(couplings[s, ci, cj])
            if use_g and val < guard:
                for a in range(sz):
                    ci = int(core[int(flips[cfg, a])])
                    b_arr[ci] = 1 - b_arr[ci]
                val = _brute_pos(c0[s], u_pos[s], p_pos[s], b_arr)
                for a in range(sz):
                    ci = int(core[int(flips[cfg, a])])
                    b_arr[ci] = 1 - b_arr[ci]
            ll[cfg] += math.log(max(val, _TINY)) - log_ref
    return ll, lp


def _make_site_inputs(rng: np.random.Generator, n: int, k: int, mode: str = "mixed"):
    weights = rng.dirichlet(np.ones((k + 1) * (k + 1)), size=n).reshape(n, k + 1, k + 1)
    weights = 0.5 * (weights + np.swapaxes(weights, 1, 2))
    cohort = rng.uniform(0.05, 0.45, size=(n, 2))
    obs = np.ones(n, dtype=np.bool_)
    gl = np.empty((n, 3), dtype=np.float64)
    for s in range(n):
        if s == 0 and k >= 2:
            # Dominant pair (0, 1) with 1e-12 dense redraw floor so ~99% of flips from b=ones hit < guard.
            weights[s] = rng.uniform(0.2, 1.8, size=(k + 1, k + 1))
            weights[s] = 0.5 * (weights[s] + weights[s].T)
            weights[s, k, :] = 0.0
            weights[s, :, k] = 0.0
            weights[s] *= 1e-12 / weights[s].sum()
            weights[s, 0, 1] += 0.5 * (1.0 - 1e-12)
            weights[s, 1, 0] += 0.5 * (1.0 - 1e-12)
            gl[s] = [1.0, 1e-22, 0.0]
            continue
        if mode == "sparse" and s < n // 2:
            weights[s].fill(0.0)
            a, b_idx = int(s % k), int((s + 1) % k)
            weights[s, a, b_idx] = 0.7
            weights[s, b_idx, a] = 0.2
            weights[s, a, a] = 0.1
            gl[s] = [1.0, 0.0, 0.0] if s % 2 == 0 else [0.0, 1e-22, 1.0]
        elif mode == "all_guarded":
            patterns = (
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1e-18, 0.0],
                [0.0, 1e-25, 1.0],
                [0.5, 0.5, 0.0],
            )
            gl[s] = patterns[s % len(patterns)]
        else:
            r = s % 6
            if r == 0:
                gl[s] = [1.0, 0.0, 0.0]
            elif r == 1:
                gl[s] = [1.0, 1e-20, 0.0]
            elif r == 2:
                gl[s] = [0.0, 1.0, 1e-30]
            elif r == 3:
                gl[s] = [0.5, 0.5, 0.0]
            elif r == 4:
                gl[s] = [0.2, 0.5, 0.3]  # unguarded
            else:
                # Tiny subnormal / zero / unobserved variety
                weights[s].fill(0.0)
                if k >= 2:
                    weights[s, 0, 1] = 1.0
                else:
                    weights[s, 0, 0] = 1.0
                gl[s] = [1.0, 1e-320, 0.0] if (s // 6) % 2 == 0 else [0.0, 0.0, 1.0]
    return gl, obs, weights, cohort


def _build_quads(gl, obs, weights, cohort, half_band=float(sp.SITE_HALF_BAND)):
    consts, unaries, couplings, use, sg, _, _, _, _ = sp._feedback_quadratics_and_guard(gl, obs, weights, cohort, half_band)
    c0, u_pos, p_pos, scales = sp._feedback_positive_terms_masked(gl, obs, weights, cohort, sg)
    return consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg


def _permute_pos(u_s: np.ndarray, p_s: np.ndarray, perm: np.ndarray):
    m = len(perm)
    u_p = u_s[perm].copy()
    p_p = np.zeros_like(p_s)
    for i in range(m):
        for j in range(i + 1, m):
            pi, pj = int(perm[i]), int(perm[j])
            lo, hi = (pi, pj) if pi < pj else (pj, pi)
            p_p[i, j] = p_s[lo, hi]
    return u_p, p_p


@pytest.mark.parametrize("m", [0, 1, 2, 3, 4, 5, 11, 19, 30, 44])
@pytest.mark.parametrize("b_dtype", [np.int8, np.int64])
def test_build_pos_flip_tables_exact_and_ignores_lower_triangle(m: int, b_dtype):
    rng = np.random.default_rng(446100 + m)
    c0_s = float(rng.uniform(0.0, 2.0))
    u_s = rng.uniform(0.0, 1.0, size=(m, 2))
    p_s = np.full((m, m, 3), np.nan, dtype=np.float64)  # poison diagonal and lower triangle
    for i in range(m):
        for j in range(i + 1, m):
            p_s[i, j] = rng.uniform(0.0, 1.0, size=3)
    b = rng.integers(0, 2, size=m, dtype=b_dtype)

    q_single = np.empty(m, dtype=np.float64)
    q_pair = np.zeros((m, m), dtype=np.float64)
    m_mat = np.empty((m, m), dtype=np.float64)
    tmp = np.empty((m, m), dtype=np.float64)
    w1 = np.empty((4, m), dtype=np.float64)
    q_base = sp._build_pos_flip_tables(c0_s, u_s, p_s, b, q_single, q_pair, m_mat, tmp, w1)

    b_ref = b.astype(np.int64).copy()
    assert_allclose(q_base, _brute_pos(c0_s, u_s, p_s, b_ref), **_FTOL)
    for i in range(m):
        b_ref[i] = 1 - b_ref[i]
        assert_allclose(q_single[i], _brute_pos(c0_s, u_s, p_s, b_ref), **_FTOL)
        for j in range(i + 1, m):
            b_ref[j] = 1 - b_ref[j]
            assert_allclose(q_pair[i, j], _brute_pos(c0_s, u_s, p_s, b_ref), **_FTOL)
            b_ref[j] = 1 - b_ref[j]
        b_ref[i] = 1 - b_ref[i]

    # Exact 0/1-swap bit-identity holds by construction (identical summands in identical addition order).
    q_single_sw = np.empty(m, dtype=np.float64)
    q_pair_sw = np.zeros((m, m), dtype=np.float64)
    q_base_sw = sp._build_pos_flip_tables(
        c0_s, np.ascontiguousarray(u_s[:, ::-1]), np.ascontiguousarray(p_s[:, :, ::-1]),
        (1 - b).astype(b_dtype), q_single_sw, q_pair_sw, m_mat, tmp, w1,
    )
    assert q_base_sw == q_base
    assert_array_equal(q_single_sw, q_single)
    assert_array_equal(q_pair_sw, q_pair)


def test_build_pos_flip_tables_zero_cancellation_and_permutation_invariance():
    rng = np.random.default_rng(446201)
    m = 16
    b = rng.integers(0, 2, size=m, dtype=np.int64)
    # Fix i=3, j=10 to identical bits so flipping both shifts dosage 0 -> 2 (eliminating the 1.0 terms).
    i_f, j_f = 3, 10
    b[i_f] = 0
    b[j_f] = 0
    u_s = np.zeros((m, 2), dtype=np.float64)
    p_s = np.zeros((m, m, 3), dtype=np.float64)
    # Huge 1.0 terms ONLY at unflipped (i_f, j_f); tiny 1e-250 / exact 0.0 across all six disjoint regions.
    u_s[i_f, 0] = 1.0
    u_s[j_f, 0] = 1.0
    p_s[i_f, j_f, 0] = 1.0
    p_s[i_f, 5, b[5]] = 1.0
    p_s[j_f, 12, b[12]] = 1.0
    tiny_u = 1e-250
    tiny_p = 3e-250
    u_s[1, b[1]] = tiny_u          # A
    u_s[6, b[6]] = tiny_u          # B
    u_s[13, b[13]] = tiny_u        # C
    p_s[0, 2, b[0] + b[2]] = tiny_p    # T_pre (A, A)
    p_s[5, 8, b[5] + b[8]] = tiny_p    # T_mid (B, B)
    p_s[12, 15, b[12] + b[15]] = tiny_p  # T_suf (C, C)
    p_s[1, 6, b[1] + b[6]] = tiny_p    # R_pm (A, B)
    p_s[2, 14, b[2] + b[14]] = tiny_p  # R_ps (A, C)
    p_s[7, 13, b[7] + b[13]] = tiny_p  # R_ms (B, C)
    p_s[i_f, 4, 1 + b[4]] = tiny_u     # flipped-incident i_f
    p_s[6, j_f, b[6] + 1] = tiny_u     # flipped-incident j_f

    q_s = np.empty(m)
    q_p = np.zeros((m, m))
    w1 = np.empty((4, m))
    mm = np.empty((m, m))
    tm = np.empty((m, m))
    sp._build_pos_flip_tables(0.0, u_s, p_s, b, q_s, q_p, mm, tm, w1)

    b_flip = b.copy()
    b_flip[i_f] = 1
    b_flip[j_f] = 1
    expected_tiny = _brute_pos(0.0, u_s, p_s, b_flip)
    # Compare ratio against 1.0 so the 1e-250 scale is verified without subtracting away tiny magnitude.
    assert 0.0 < expected_tiny < 1e-240
    assert_allclose(q_p[i_f, j_f] / expected_tiny, 1.0, **_FTOL)

    # Row permutation preserves the 1e-250 sum without cancellation.
    perm = rng.permutation(m)
    inv = np.argsort(perm)
    u_p, p_p = _permute_pos(u_s, p_s, perm)
    q_s2 = np.empty(m)
    q_p2 = np.zeros((m, m))
    sp._build_pos_flip_tables(0.0, u_p, p_p, b[perm], q_s2, q_p2, mm, tm, w1)
    a, c = sorted((int(inv[i_f]), int(inv[j_f])))
    assert_allclose(q_p2[a, c] / expected_tiny, 1.0, **_FTOL)

    # When all surviving terms are identically 0.0, sum must be exact 0.0 (by construction: sum of zeros).
    u_zero = np.zeros((m, 2), dtype=np.float64)
    p_zero = np.zeros((m, m, 3), dtype=np.float64)
    u_zero[i_f, 0] = 1.0
    u_zero[j_f, 0] = 1.0
    p_zero[i_f, j_f, 0] = 1.0
    p_zero[i_f, 5, b[5]] = 1.0
    sp._build_pos_flip_tables(0.0, u_zero, p_zero, b, q_s, q_p, mm, tm, w1)
    assert q_p[i_f, j_f] == 0.0


def test_collect_pos_sparse_cap_boundaries():
    m = 6
    cap = int(sp._SPARSE_POS_LIMIT)
    nz_u = np.empty(cap, dtype=np.int64)
    nz_a = np.empty(cap, dtype=np.int64)
    nz_b = np.empty(cap, dtype=np.int64)
    for count in (0, 1, cap - 1, cap, cap + 1):
        u_s = np.zeros((m, 2), dtype=np.float64)
        p_s = np.zeros((m, m, 3), dtype=np.float64)
        placed = 0
        for i in range(m):
            if placed < count:
                u_s[i, 0] = 0.5
                placed += 1
            for j in range(i + 1, m):
                if placed < count:
                    p_s[i, j, 1] = 0.25
                    placed += 1
        nu, np_cnt = sp._collect_pos_sparse(u_s, p_s, nz_u, nz_a, nz_b)
        if count <= cap:
            assert int(nu) + int(np_cnt) == count
        else:
            assert (int(nu), int(np_cnt)) == (-1, -1)


@pytest.mark.parametrize("m,c,unsorted", [(1, 0, False), (5, 3, False), (12, 6, True), (30, 10, True), (10, 10, False)])
@pytest.mark.parametrize("b_dtype", [np.int8, np.int64])
def test_fold_and_positive_quadratic_values_exact(m: int, c: int, unsorted: bool, b_dtype):
    rng = np.random.default_rng(446300 + m * 17 + c)
    c0_s = float(rng.uniform(0.0, 1.0))
    u_s = rng.uniform(0.0, 1.0, size=(m, 2))
    p_s = np.zeros((m, m, 3), dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            p_s[i, j] = rng.uniform(0.0, 1.0, size=3)
    b = rng.integers(0, 2, size=m, dtype=b_dtype)
    core = rng.choice(m, size=c, replace=False).astype(np.int64)
    if not unsorted:
        core.sort()
    inside = np.zeros(m, dtype=np.bool_)
    inside[core] = True

    u_r = np.empty((c, 2), dtype=np.float64)
    p_r = np.zeros((c, c, 3), dtype=np.float64)
    c0_r = sp._fold_positive_core(c0_s, u_s, p_s, b, core, inside, u_r, p_r)
    count = 1 << c
    res = np.empty(count, dtype=np.float64)
    half = max(1, count >> 1)
    sp._positive_quadratic_values(c0_r, u_r, p_r, res, np.empty(half), np.empty(half))

    b_ref = b.astype(np.int64).copy()
    for code in range(count):
        for t in range(c):
            b_ref[int(core[t])] = (code >> t) & 1
        assert_allclose(res[code], _brute_pos(c0_s, u_s, p_s, b_ref), **_FTOL)


@pytest.mark.parametrize("k", [1, 2, 3, 5, 11, 19, 30])
@pytest.mark.parametrize("b_dtype", [np.int8, np.int64])
def test_flip_gains_core_matches_brute_force(k: int, b_dtype):
    rng = np.random.default_rng(446400 + k)
    n = 14
    gl, obs, weights, cohort = _make_site_inputs(rng, n, k, mode="mixed")
    obs[n - 1] = False
    consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg = _build_quads(gl, obs, weights, cohort)
    # Include a sample with exact-zero likelihood on all-1s (Dirichlet weights on dosage 0 only).
    if k >= 2:
        w0 = rng.dirichlet(np.ones(k * (k - 1) // 2))
        gl0 = np.array([[1.0, 0.0, 0.0]])
        wt0 = np.zeros((1, k + 1, k + 1))
        pos = 0
        for i in range(k):
            for j in range(i + 1, k):
                wt0[0, i, j] = w0[pos]
                pos += 1
        c_, u_, cp_, c0_, up_, pp_, sc_, us_, sg_ = _build_quads(gl0, np.array([True]), wt0, np.array([[0.25, 0.25]]))
        consts[0], unaries[0], couplings[0] = c_[0], u_[0], cp_[0]
        c0[0], u_pos[0], p_pos[0], scales[0], use[0], sg[0] = c0_[0], up_[0], pp_[0], sc_[0], us_[0], sg_[0]

    b = rng.integers(0, 2, size=k, dtype=b_dtype)
    if k >= 2:
        b[:] = 1
    b_orig = b.copy()
    prior = rng.normal(0.0, 0.4, size=k)
    base = np.zeros(n)
    field = np.zeros((n, k))
    sp._local_fields_core(consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True), b, base, field)

    single = np.empty(k)
    pair = np.zeros((k, k))
    saddle = np.zeros((k, k))
    sp._flip_gains_core(couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True), prior, b, base, field, single, pair, saddle)
    assert_array_equal(b, b_orig)

    ref_s, ref_p, ref_sd = _brute_flip_gains(couplings, c0, u_pos, p_pos, scales, use, sg, True, prior, b, base, field)
    assert_allclose(single, ref_s, **_FTOL)
    assert_allclose(pair, ref_p, **_FTOL)
    assert_allclose(saddle, ref_sd, **_FTOL)

    # Also test sparse-only, single-dense-hit, and dominant-pair 100%-dense-guarded (pos_mode 1, 2, 3).
    if k >= 4:
        gl_s, obs_s, w_s, coh_s = _make_site_inputs(rng, 4, k, mode="sparse")
        # Sample 2: dense with [0.5, 0.5, 0.0] centered on (0, 1) -> only flipping (0, 1) together hits guard (1 hit).
        w_s[2] = 1e-15
        w_s[2, 0, 1] = 1.0
        gl_s[2] = [0.5, 0.5, 0.0]
        # Sample 3: dominant pair (0, 1) with 1e-12 dense redraw mass -> ~99% flips from ones hit guard (pos_mode 3).
        w_s[3] = rng.uniform(0.2, 1.8, size=(k + 1, k + 1))
        w_s[3] = 0.5 * (w_s[3] + w_s[3].T)
        w_s[3, k, :] = 0.0
        w_s[3, :, k] = 0.0
        w_s[3] *= 1e-12 / w_s[3].sum()
        w_s[3, 0, 1] += 0.5 * (1.0 - 1e-12)
        w_s[3, 1, 0] += 0.5 * (1.0 - 1e-12)
        gl_s[3] = [1.0, 1e-20, 0.0]
        cs, us, cps, c0s, ups, pps, scs, uses, sgs = _build_quads(gl_s, obs_s, w_s, coh_s)
        for b_test in (np.zeros(k, dtype=b_dtype), np.ones(k, dtype=b_dtype)):
            bs, fs = np.zeros(4), np.zeros((4, k))
            sp._local_fields_core(cs, us, cps, c0s, ups, pps, scs, uses, sgs, np.bool_(True), b_test, bs, fs)
            s_g, p_g, sd_g = np.empty(k), np.zeros((k, k)), np.zeros((k, k))
            sp._flip_gains_core(cps, c0s, ups, pps, scs, uses, sgs, np.bool_(True), prior, b_test, bs, fs, s_g, p_g, sd_g)
            rs, rp, rsd = _brute_flip_gains(cps, c0s, ups, pps, scs, uses, sgs, True, prior, b_test, bs, fs)
            assert_allclose(s_g, rs, **_FTOL)
            assert_allclose(p_g, rp, **_FTOL)
            assert_allclose(sd_g, rsd, **_FTOL)


def test_core_cube_guarded_matches_brute_force_and_flushes_cancellation():
    rng = np.random.default_rng(446501)
    n, m, c = 10, 30, 10
    gl, obs, weights, cohort = _make_site_inputs(rng, n, m, mode="all_guarded")
    obs[3] = False
    # Exact zero on all-1s at sample 0.
    weights[0].fill(0.0)
    weights[0, :m, :m] = rng.dirichlet(np.ones(m * m)).reshape(m, m)
    gl[0] = [1.0, 0.0, 0.0]
    consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg = _build_quads(gl, obs, weights, cohort)
    b = np.ones(m, dtype=np.int64)
    core = rng.choice(m, size=c, replace=False).astype(np.int64)  # intentionally unsorted

    got = sp._core_cube_core(consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True), b, core)
    ref = _brute_core_cube(c0, u_pos, p_pos, use, b, core)
    assert_allclose(got, ref, **_FTOL)

    # Single-sample exact zero check at code = (1 << c) - 1 (all core bits = 1).
    one = np.array([True])
    got0 = sp._core_cube_guarded(consts[:1], unaries[:1], couplings[:1], c0[:1], u_pos[:1], p_pos[:1], scales[:1], one, b, core)
    assert_allclose(got0[-1], _LOG_TINY, **_FTOL)

    # Edge case c = 0.
    got_empty = sp._core_cube_guarded(consts, unaries, couplings, c0, u_pos, p_pos, scales, use, b, np.empty(0, dtype=np.int64))
    assert_allclose(got_empty[0], _brute_core_cube(c0, u_pos, p_pos, use, b, np.empty(0, dtype=np.int64))[0], **_FTOL)


@pytest.mark.parametrize(
    "m,c,radius,b_dtype,f_dtype",
    [
        (12, 8, 3, np.int64, np.int8),
        (12, 8, 3, np.int8, np.int8),
        (30, 12, 3, np.int64, np.int8),  # c < m with sz == 3 folding
        (30, 12, 3, np.int8, np.int8),
        (30, 20, 2, np.int64, np.int8),  # A-2 19 <= K <= 44 regime
        (30, 30, 2, np.int64, np.int64),  # i64 flips/sizes overload
        (44, 44, 2, np.int64, np.int8),
        (14, 12, 4, np.int64, np.int8),  # sz == 4 folding
    ],
)
def test_ball_weights_core_matches_brute_force(m: int, c: int, radius: int, b_dtype, f_dtype):
    rng = np.random.default_rng(446600 + m * 31 + c * 7 + radius)
    n = 6
    gl, obs, weights, cohort = _make_site_inputs(rng, n, m, mode="mixed")
    consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg = _build_quads(gl, obs, weights, cohort)
    b = rng.integers(0, 2, size=m, dtype=b_dtype)
    if radius <= 2 or (m == 30 and c == 12):
        b[:] = 1  # forces sample 0 (dominant pair (0,1), 1e-12 floor, gl=[1,1e-22,0]) to hit < guard on ~99% configs
    b_orig = b.copy()
    core = rng.choice(m, size=c, replace=False).astype(np.int64)
    if radius <= 2 and c < m:
        core.sort()
    prior = rng.normal(0.0, 0.3, size=m)
    flips_raw, sizes_raw = sp._ball_flips(c, radius)
    flips = flips_raw.astype(f_dtype, copy=True)
    sizes = sizes_raw.astype(f_dtype, copy=True)
    base = np.zeros(n)
    field = np.zeros((n, m))
    sp._local_fields_core(consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True), b, base, field)

    ll = np.empty(len(sizes))
    lp = np.empty(len(sizes))
    sp._ball_weights_core(couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True), prior, b, core, flips, sizes, base, field, ll, lp)
    assert_array_equal(b, b_orig)

    ref_ll, ref_lp = _brute_ball_weights(couplings, c0, u_pos, p_pos, scales, use, sg, True, prior, b, core, flips, sizes, base, field)
    assert_allclose(ll, ref_ll, **_FTOL)
    assert_allclose(lp, ref_lp, **_FTOL)


def test_ball_weights_core_handles_unsorted_pairs_and_sz0_configs():
    rng = np.random.default_rng(446701)
    n, m = 3, 12
    gl, obs, weights, cohort = _make_site_inputs(rng, n, m, mode="all_guarded")
    consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg = _build_quads(gl, obs, weights, cohort)
    b = np.ones(m, dtype=np.int64)
    core = np.array([10, 2, 7, 1, 9, 4, 0, 5], dtype=np.int64)  # unsorted
    prior = rng.normal(0.0, 0.2, size=m)
    # Mix sz=0 at config > 0, sz=1, reverse-ordered sz=2, and sz=3 after >= 4 hits, padded with -1.
    rows = [
        ([-1, -1, -1], 0),
        ([-1, -1, -1], 0),
        ([0, -1, -1], 1),
        ([3, -1, -1], 1),
        ([5, 1, -1], 2),
        ([7, 0, -1], 2),
        ([2, 6, -1], 2),
        ([4, 2, -1], 2),
        ([6, 1, 3], 3),
        ([0, 7, 4], 3),
        ([-1, -1, -1], 0),
    ]
    flips = np.array([r[0] for r in rows], dtype=np.int8)
    sizes = np.array([r[1] for r in rows], dtype=np.int8)
    base, field = np.zeros(n), np.zeros((n, m))
    sp._local_fields_core(consts, unaries, couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True), b, base, field)
    ll, lp = np.empty(len(sizes)), np.empty(len(sizes))
    sp._ball_weights_core(couplings, c0, u_pos, p_pos, scales, use, sg, np.bool_(True), prior, b, core, flips, sizes, base, field, ll, lp)
    ref_ll, ref_lp = _brute_ball_weights(couplings, c0, u_pos, p_pos, scales, use, sg, True, prior, b, core, flips, sizes, base, field)
    assert_allclose(ll, ref_ll, **_FTOL)
    assert_allclose(lp, ref_lp, **_FTOL)


@pytest.mark.parametrize("k", [2, 8, 10, 11, 12, 18, 20, 30])
def test_site_release_marginals_swap_perm_and_degenerate_gl_invariance(k: int):
    rng = np.random.default_rng(446800 + k)
    n = max(12, 2 * k)
    truth = rng.integers(0, 2, size=k, dtype=np.int64)
    weights = np.full((n, k + 1, k + 1), 1e-4 / ((k + 1) ** 2), dtype=np.float64)
    gl = np.empty((n, 3), dtype=np.float64)
    obs = np.ones(n, dtype=np.bool_)
    cohort = rng.uniform(0.1, 0.4, size=(n, 2))
    for s in range(n):
        a = s % k
        b_idx = (a + 1 + (s // k)) % k
        weights[s, a, b_idx] += 0.99
        weights[s] /= weights[s].sum()
        d = int(truth[a] + truth[b_idx])
        gl[s] = [1e-18, 1e-18, 1e-18]
        gl[s, d] = 1.0
        if s % 3 == 0:
            gl[s, 2 - d] = 0.0
    # Inject degenerate GLs: exact zero sum, -inf GL, subnormal GL, unobserved sample.
    gl[0] = [0.0, 0.0, 0.0]
    gl[1] = [-np.inf, 1.0, 0.0]
    obs[2] = False
    gl[3] = [1.0, 1e-320, 0.0]
    cfg = sp.settings()

    q, cnt, mass, shell, info, bnd, inside = sp.site_release_marginals(gl, obs, weights, cohort, cfg)
    assert np.all(np.isfinite(q)) and np.all((q >= 0.0) & (q <= 1.0))

    # 0/1 swap invariance (GL reversal + cohort q0 <-> q2).
    q_sw, cnt_sw, mass_sw, shell_sw, info_sw, bnd_sw, inside_sw = sp.site_release_marginals(
        np.ascontiguousarray(gl[:, ::-1]), obs, weights, np.ascontiguousarray(cohort[:, ::-1]), cfg
    )
    assert_array_equal(info_sw[[sp.INFO_METHOD, sp.INFO_MULTIMODAL]], info[[sp.INFO_METHOD, sp.INFO_MULTIMODAL]])
    assert_allclose(q_sw, 1.0 - q, **_FTOL)
    assert_allclose(shell_sw, shell, **_FTOL)
    assert_allclose(cnt_sw, cnt, **_FTOL)
    assert_allclose(mass_sw, mass, **_FTOL)
    assert_allclose(bnd_sw, bnd, **_FTOL)
    assert inside_sw == inside

    # Row-permutation invariance on well-separated site.
    perm = np.append(rng.permutation(k), k)
    inv = np.argsort(perm[:k])
    w_p = np.ascontiguousarray(weights[:, perm, :][:, :, perm])
    q_p, _, _, shell_p, info_p, _, _ = sp.site_release_marginals(gl, obs, w_p, cohort, cfg)
    assert_array_equal(info_p[[sp.INFO_METHOD, sp.INFO_MULTIMODAL]], info[[sp.INFO_METHOD, sp.INFO_MULTIMODAL]])
    assert_allclose(q_p[inv], q, **_FTOL)
    assert_allclose(shell_p[inv], shell, **_FTOL)


def test_site_release_marginals_all_unobserved_and_gap_refit_chromosome_mirror():
    k, n = 12, 8
    gl = np.zeros((n, 3), dtype=np.float64)
    obs = np.zeros(n, dtype=np.bool_)
    w = np.full((n, k + 1, k + 1), 1.0 / ((k + 1) ** 2), dtype=np.float64)
    coh = np.full((n, 2), 0.25, dtype=np.float64)
    q, cnt, mass, shell, info, bnd, inside = sp.site_release_marginals(gl, obs, w, coh, sp.settings())
    assert_allclose(q, 0.5, **_FTOL)
    assert_array_equal(cnt, np.zeros(k))
    assert_array_equal(mass, np.zeros(k))
    assert_array_equal(shell, np.zeros(k))
    assert bnd == 0.0 and inside == 0

    # Chromosome-mirror invariance with guarded GLs and uncalled (-1) alleles at K = 12.
    rng = np.random.default_rng(446901)
    k_g, n_g, blocks, spb = 12, 36, 4, 6
    length = blocks * spb
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    sm = np.arange(length, dtype=np.float64) * 0.001
    iv = np.full(blocks - 1, spb * 0.001, dtype=np.float64)
    h_inf = rng.integers(0, 2, size=(k_g, length), dtype=np.int8)
    h_inf[1, :spb] = h_inf[0, :spb]
    h_inf[2, 5] = -1  # uncalled allele
    h_inf[3, 14] = -1
    h_rel = h_inf.copy()
    mult = gap_refit.local_row_multiplicity(h_inf, starts, stops)
    gl_c = np.zeros((n_g, length, 3), dtype=np.float64)
    for s in range(n_g):
        a, b_idx = s % k_g, (s + 1) % k_g
        ha = np.where(h_inf[a] < 0, 0, h_inf[a])
        hb = np.where(h_inf[b_idx] < 0, 1, h_inf[b_idx])
        d = ha + hb
        gl_c[s, :, :] = 0.0
        gl_c[s, np.arange(length), d] = 1.0
        gl_c[s, :, 1] += 1e-18
    obs_c = np.ones((n_g, length), dtype=np.bool_)
    obs_c[0, 3] = False
    coh_c = np.full((n_g, length, 2), 0.25, dtype=np.float64)
    params = GapRefitParameters()

    r1 = gap_refit.gap_refit_component(h_inf, h_rel, mult, gl_c, obs_c, coh_c, starts, stops, iv, float(COPYING_RATE), 0.01, params, site_morgans=sm)
    sm_rev = sm[-1] - sm[::-1]
    r2 = gap_refit.gap_refit_component(
        np.ascontiguousarray(h_inf[:, ::-1]), np.ascontiguousarray(h_rel[:, ::-1]),
        np.ascontiguousarray(mult[:, ::-1]), np.ascontiguousarray(gl_c[:, ::-1]),
        np.ascontiguousarray(obs_c[:, ::-1]), np.ascontiguousarray(coh_c[:, ::-1]),
        starts, stops, np.ascontiguousarray(iv[::-1]), float(COPYING_RATE), 0.01, params, site_morgans=np.ascontiguousarray(sm_rev),
    )
    assert_array_equal(r2.unmasked[:, ::-1], r1.unmasked)
    assert_array_equal(r2.calls[:, ::-1], r1.calls)
    assert_allclose(r2.posterior_alt[:, ::-1], r1.posterior_alt, **_FTOL)


def test_site_posterior_bounds_and_overloads_one_to_one():
    cfg = sp.settings()
    assert int(cfg[sp.SETTING_EXACT_BITS]) == sp.MAX_EXACT_BITS == 10
    for c in range(19, 45):
        assert int(sp.ball_radius(c, cfg)) == 2
    for c in (45, 60, 100, 1024):
        assert int(sp.ball_radius(c, cfg)) == 1

    # Verify every declared overload on site_posterior compiles cleanly with 0 duplicates and 0 undeclared.
    exact_checked = {
        "_collect_pos_sparse",
        "_build_pos_flip_tables",
        "_fold_positive_core",
        "_positive_quadratic_values",
        "_flip_gains_core",
        "_core_cube_core",
        "_ball_weights_core",
    }
    seen = set()
    for decl in declarations():
        if decl.module != sp.__name__:
            continue
        assert decl.cache is True, f"{decl.function} missing cache=True"
        assert len(decl.overloads) == len(set(decl.overloads)), f"duplicate overloads on {decl.function}"
        if decl.function in exact_checked:
            seen.add(decl.function)
            for sig in decl.overloads:
                decl.dispatcher.compile(sig)
            assert set(decl.dispatcher.signatures) == set(decl.overloads), (
                f"{decl.function} signature mismatch: {set(decl.dispatcher.signatures) ^ set(decl.overloads)}"
            )
        else:
            extra = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not extra, f"undeclared overloads on {decl.function}: {extra}"
    assert seen == exact_checked


@pytest.mark.parametrize("mode", ["mixed", "sparse", "all_guarded"])
def test_disjoint_component_cubes_reuse_fields_and_match_positive_enumeration(mode):
    """Check shared fixed terms across disjoint components including exact zeros and inactive bits."""
    k, n = 30, 12
    rng = np.random.default_rng(45203)
    gl, obs, w, cohort = _make_site_inputs(rng, n, k, mode)
    obs[2] = False
    consts, unaries, couplings, _, _, _, _, use, sg = _build_quads(gl, obs, w, cohort)
    c0, u_pos, e_norm, scales = sp._feedback_positive_terms_factorized(gl, obs, w, cohort, sg)
    c_all, u_all, p_all, _ = sp._feedback_positive_terms_masked(gl, obs, w, cohort, use)
    group = np.arange(k, dtype=np.int64) % 8
    group[-2:] = -1
    b = rng.integers(0, 2, k)
    b[:2] = 1
    base, field = np.zeros(n), np.zeros((n, k))
    sp._local_fields_impl(
        consts, unaries, couplings, c0, u_pos, np.empty((0, 0, 0, 0)), scales, use, sg, np.bool_(True),
        b, base, field, w, e_norm,
    )
    fixed = np.full((n, 8), -1.0)
    for g in range(8):
        core = np.flatnonzero(group == g)[::-1].copy()
        got = sp._component_cube(base, field, couplings, use, b, core, group, c0, u_pos, w, e_norm, scales, sg, fixed)
        expected = _brute_core_cube(c_all, u_all, p_all, use, b, core)
        assert_allclose(got, expected, **_FTOL)
    # The dominant pair in sample zero forces the positive-sum fallback.
    assert (fixed[0] >= 0.0).all()
