"""Release 4.46.0 regression tests for A38-K01 shared science.shared.viterbi12 kernels."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.shared import calibration as cal
from haplotype_reconstruction.science.shared.viterbi12 import (
    category_bounds,
    decode_state,
    encode_state,
    meet_pairs,
    viterbi_12_fb_inplace,
)

# Max-plus DP sums O(B) float64 terms; 1e-10 is far above ULP drift and far below decision quanta (2^-13).
TOL = dict(rtol=1e-10, atol=1e-10)


def _pair_idx(k: int) -> tuple[np.ndarray, np.ndarray]:
    first, second = np.triu_indices(k)
    return np.ascontiguousarray(first, dtype=np.int64), np.ascontiguousarray(second, dtype=np.int64)


def _endpoints(st: int, first: np.ndarray, second: np.ndarray, k: int) -> tuple[int, int]:
    n_pairs = len(first)
    if st < n_pairs:
        return int(first[st]), int(second[st])
    if st < n_pairs + k:
        return st - n_pairs, k
    return k, k


def _multiset_distance(p: tuple[int, int], q: tuple[int, int]) -> int:
    if p == q:
        return 0
    if p[0] == q[0] or p[0] == q[1] or p[1] == q[0] or p[1] == q[1]:
        return 1
    return 2


def _brute_force_fb(em: np.ndarray, first: np.ndarray, second: np.ndarray, penalties: np.ndarray, entry: float, k: int):
    n_bins, n_states = em.shape
    add_pen = max(entry, 0.0)
    drop_pen = max(-entry, 0.0)
    eps = [_endpoints(st, first, second, k) for st in range(n_states)]
    unk = [(a == k) + (b == k) for a, b in eps]
    trans = np.zeros((n_states, n_states), dtype=np.float64)
    dist = np.zeros((n_states, n_states), dtype=np.float64)
    for i in range(n_states):
        for j in range(n_states):
            dist[i, j] = _multiset_distance(eps[i], eps[j])
            du = unk[j] - unk[i]
            trans[i, j] = add_pen * max(0, du) + drop_pen * max(0, -du)
    alpha = np.empty((n_bins, n_states), dtype=np.float64)
    beta = np.zeros((n_bins, n_states), dtype=np.float64)
    for st in range(n_states):
        alpha[0, st] = em[0, st] - unk[st] * add_pen - (2 - unk[st]) * drop_pen
    for b in range(1, n_bins):
        cost = dist * penalties[b - 1] + trans
        alpha[b] = em[b] + np.max(alpha[b - 1][:, None] - cost, axis=0)
    for b in range(n_bins - 2, -1, -1):
        cost = dist * penalties[b] + trans
        beta[b] = np.max((beta[b + 1] + em[b + 1])[None, :] - cost, axis=1)
    return alpha, beta, float(np.max(alpha[-1]))


def _run_fb(em: np.ndarray, first: np.ndarray, second: np.ndarray, penalties: np.ndarray, entry: float, k: int):
    n_bins, n_states = em.shape
    ka = max(1, k)
    a = np.empty((n_bins, n_states), dtype=np.float64)
    b = np.empty((n_bins, n_states), dtype=np.float64)
    v = viterbi_12_fb_inplace(
        em, first, second, penalties, float(entry), int(k), a, b,
        np.empty(ka), np.empty(ka), np.empty(n_states), np.empty(ka), np.empty(ka),
    )
    return a, b, float(v)


def test_reexports_and_state_codec_roundtrip():
    assert fk_assign._viterbi_12_fb_inplace is viterbi_12_fb_inplace
    assert fk_assign.meet_pairs is meet_pairs
    assert cal._cal_meet_pairs is meet_pairs
    for k in (0, 1, 2, 5, 30):
        first, second = _pair_idx(k)
        n_pairs = len(first)
        seen = []
        for cat in range(3):
            lo, hi = category_bounds(cat, n_pairs, k)
            seen.extend(range(lo, hi))
        assert seen == list(range(n_pairs + k + 1))
        for st in range(n_pairs + k + 1):
            a, b = decode_state(st, first, second, n_pairs, k)
            assert 0 <= a <= b <= k
            assert encode_state(a, b, n_pairs, k) == st


def test_meet_pairs_algebraic_laws():
    k = 4
    pairs = [(i, j) for i in range(k + 1) for j in range(i, k + 1)]
    for p in pairs:
        assert meet_pairs(p[0], p[1], p[0], p[1], k) == p
        assert meet_pairs(p[0], p[1], k, k, k) == (k, k)
        for q in pairs:
            assert meet_pairs(p[0], p[1], q[0], q[1], k) == meet_pairs(q[0], q[1], p[0], p[1], k)
            for r in pairs:
                pq = meet_pairs(p[0], p[1], q[0], q[1], k)
                qr = meet_pairs(q[0], q[1], r[0], r[1], k)
                assert meet_pairs(pq[0], pq[1], r[0], r[1], k) == meet_pairs(p[0], p[1], qr[0], qr[1], k)


@pytest.mark.parametrize("k", [0, 1, 2, 4])
@pytest.mark.parametrize("n_bins", [1, 5])
@pytest.mark.parametrize("entry", [-6.5, -0.5, 0.0, 3.25])
def test_viterbi_12_matches_brute_force_and_cal_wrapper(k: int, n_bins: int, entry: float):
    rng = np.random.default_rng(44601 + k * 97 + n_bins * 13 + int(round((entry + 10) * 10)))
    first, second = _pair_idx(k)
    n_states = len(first) + k + 1
    em = rng.uniform(-9.0, 0.0, size=(n_bins, n_states))
    pens = rng.uniform(0.0, 6.0, size=n_bins - 1)
    if n_bins > 2:
        pens[0] = 0.0
    a, b, v = _run_fb(em, first, second, pens, entry, k)
    ref_a, ref_b, ref_v = _brute_force_fb(em, first, second, pens, entry, k)
    assert_allclose(v, ref_v, **TOL)
    assert_allclose(a, ref_a, **TOL)
    assert_allclose(b, ref_b, **TOL)

    # Compatibility wrapper (n_states, n_bins) layout in calibration.py agrees identically.
    ka = max(1, k)
    em_sb = np.ascontiguousarray(em.T)
    a_sb = np.empty_like(em_sb)
    b_sb = np.empty_like(em_sb)
    v_sb = cal._cal_viterbi_12_fb(
        em_sb, first, second, pens, float(entry), int(k), a_sb, b_sb,
        np.empty(ka), np.empty(ka), np.empty(n_states), np.empty(ka), np.empty(ka),
    )
    assert_allclose(v_sb, v, **TOL)
    assert_allclose(a_sb.T, a, **TOL)
    assert_allclose(b_sb.T, b, **TOL)


@pytest.mark.parametrize("k", [1, 6, 30])
@pytest.mark.parametrize("entry", [-4.0, 0.0, 5.5])
def test_viterbi_12_mirror_and_founder_permutation_symmetry(k: int, entry: float):
    rng = np.random.default_rng(44619 + k * 31 + int(entry * 10))
    first, second = fk_assign.pair_indices(k)  # read-only overload path
    n_pairs = len(first)
    n_states = n_pairs + k + 1
    n_bins = 6
    em = rng.uniform(-12.0, -0.2, size=(n_bins, n_states))
    pens = rng.uniform(0.0, 8.0, size=n_bins - 1)
    pens_ro = pens.copy()
    pens_ro.setflags(write=False)

    a, b, v = _run_fb(em, first, second, pens_ro, entry, k)
    marg = a + b
    assert_allclose(np.max(marg, axis=1), np.full(n_bins, v), **TOL)

    # Bin-reversal (mirror) symmetry.
    a_r, b_r, v_r = _run_fb(np.ascontiguousarray(em[::-1]), first, second, np.ascontiguousarray(pens[::-1]), entry, k)
    assert_allclose(v_r, v, **TOL)
    assert_allclose((a_r + b_r)[::-1], marg, **TOL)

    # Founder-label permutation symmetry (with swapped/sorted pair indices).
    perm = rng.permutation(k)
    inv_state = np.empty(n_states, dtype=np.int64)
    for st in range(n_states):
        x, y = _endpoints(st, first, second, k)
        px = int(perm[x]) if x < k else k
        py = int(perm[y]) if y < k else k
        if py < px:
            px, py = py, px
        inv_state[st] = encode_state(px, py, n_pairs, k)
    em_p = np.empty_like(em)
    em_p[:, inv_state] = em
    a_p, b_p, v_p = _run_fb(em_p, first, second, pens, entry, k)
    assert_allclose(v_p, v, **TOL)
    assert_allclose((a_p + b_p)[:, inv_state], marg, **TOL)


def test_calibration_unit_stride_mirror_and_allele_swap_symmetry():
    rng = np.random.default_rng(44633)
    n, length, k = 16, 48, 5
    gl = rng.uniform(0.02, 0.96, size=(n, length, 3))
    obs = rng.random((n, length)) > 0.1
    coh = np.broadcast_to(np.array([0.3, 0.4, 0.3], dtype=np.float64), (n, length, 3)).copy()
    alt_p = rng.choice([0.02, 0.5, 0.98], size=(k, length), p=[0.45, 0.1, 0.45])
    alt_p[:, 0] = 0.98  # ensure all rows informative
    morgans = np.linspace(0.0, 0.002, length)  # spans multiple 0.025 cM bins

    t_fwd = cal.block_terms(gl, obs, coh, alt_p, unknown_mass=0.05, cell_tie=2.0**-16, morgans=morgans)
    t_rev = cal.block_terms(
        gl[:, ::-1], obs[:, ::-1], coh[:, ::-1], alt_p[:, ::-1],
        unknown_mass=0.05, cell_tie=2.0**-16, morgans=(morgans[-1] - morgans)[::-1],
    )
    assert_allclose(t_fwd.heldout, t_rev.heldout, **TOL)
    assert_allclose(t_fwd.site_llr, t_rev.site_llr[::-1], **TOL)

    # REF/ALT swap symmetry (note cohort stores homozygote shares (q0, q2) in slots (0, 1)).
    coh_sw = np.stack([coh[..., 1], coh[..., 0], coh[..., 2]], axis=-1)
    logl = np.log(gl)
    logl_sw = logl[..., ::-1].copy()
    rows, _ = cal.map_rows(alt_p)
    rows_sw = np.where(rows >= 0, 1 - rows, -1)
    f1, s1, p1, c1 = cal.assign_states(logl, coh, rows, 3.0, morgans=morgans)
    f2, s2, p2, c2 = cal.assign_states(logl_sw, coh_sw, rows_sw, 3.0, morgans=morgans)
    assert_array_equal(f1, f2)
    assert_array_equal(s1, s2)
    assert_allclose(p1, p2, **TOL)
    assert_allclose(c1, c2, **TOL)


def test_viterbi12_overloads_declared_and_cached():
    mod = "haplotype_reconstruction.science.shared.viterbi12"
    decls = [d for d in declarations() if d.module == mod]
    assert decls
    for d in decls:
        assert d.cache is True, f"{d.function} missing cache=True"
        assert len(d.overloads) == len(set(d.overloads))
        declared = set(d.overloads)
        assert set(d.dispatcher.signatures) <= declared, f"undeclared in {d.function}: {set(d.dispatcher.signatures) - declared}"
