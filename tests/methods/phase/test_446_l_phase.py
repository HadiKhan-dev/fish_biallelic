"""Regression, exact parity, invariance, and scaling tests for v4.46 science/phase linearity fixes.

Covers L1 (pairing_pass), L2 (orient_zone_slice_from_posts), L6 (_AnchorIndex), L7 (framed-piece tie filter),
L9 (padded_switch_zone), L11 (interior_release_epsilon), L13 (site_error._project / fit_site_error),
L19 (_piece_orientation & zone overlap scan), L20 (protected-interval index & orientation heapsort median),
N2 & N10 (junctions.withheld_joins & junction_candidates), N14 (pedigree_depths & parent eviction),
and I1 (diagnostics.phase_set_count).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.phase import PhaseMap, PhaseRates
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.phase import (
    diagnostics,
    inputs as phase_inputs,
    junctions,
    model as phase_model,
    release as phase_release,
    release_kernels,
    site_error,
    switch_refine,
)
from haplotype_reconstruction.science.phase.component import PhaseWorkspace, phase_component
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from tests.methods.phase import _fp_builders as fb


# ---------------------------------------------------------------------------
# L1: pairing_pass exact fwd/bwd DP stitch parity
# ---------------------------------------------------------------------------
def _naive_pairing_pass(model: phase_model.LabelModel, keep: bool = True):
    """Exact pre-L1 brute-force pairing_pass for parity verification."""
    margin = max(model.pairing_odds, model.config.gain_quantum)
    records, kept = [], []
    for p, j in model.pairing_candidates():
        gain, rows, X0, V0, changed = model._pairing_move(p, j)
        if not len(changed):
            continue
        rec = (p, j, float(gain))
        records.append(rec)
        if keep and gain > margin:
            kept.append(rec)
        else:
            model._restore(rows, X0, V0, changed)
    return len(kept), records, kept


def _clone_model(E, par, rates, config, X, V, reverse=False):
    m = phase_model.LabelModel(
        E.copy(), par.copy(), rates.reset, rates.theta_m, rates.alpha, rates.beta,
        config, reverse=reverse, destination=rates.destination,
    )
    m.X[...] = X
    m.V[...] = V
    return m


def _build_pairing_case(rng, par, S, B, *, dtype=np.float64, zero_dest=False, set_post=0.99, reverse=False):
    N = len(par)
    par_arr = np.asarray(par, dtype=np.int64)
    E = fb.symmetric_emissions(rng, N, S, B, scale=4.0)
    if zero_dest:
        dest = rng.dirichlet(np.ones(S))
        dest[-1] = 0.0
        dest /= dest.sum()
    else:
        dest = rng.dirichlet(np.ones(S) * 2.0)
    if dtype == np.float32:
        E = E.astype(np.float32)
        E[0, 0, 0, 0] = np.float32(-1e30)
    rates = PhaseRates(
        rng.uniform(0.01, 0.15, B - 1),
        rng.uniform(0.0002, 0.08, B - 1),
        rng.uniform(1e-4, 0.01, B - 1),
        rng.uniform(0.1, 0.5, B - 1),
        dest,
    )
    cfg = PhaseParameters(set_posterior=set_post, phase_posterior=min(set_post, 0.99))
    m = phase_model.LabelModel(
        E, par_arr, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg, reverse=reverse, destination=dest
    )
    m.initialise()
    m.sweeps()
    # Inject several double-switches on every unlinked parent with children.
    for p in range(N):
        if np.all(par_arr[p] < 0) and len(m.child_tracks[p]):
            step = max(2, B // 8)
            for j in range(step, B, step):
                a0, a1 = int(m.X[p, 0, j - 1]), int(m.X[p, 1, j - 1])
                b0 = (a0 + 1) % max(1, S - 1 if zero_dest else S)
                b1 = (a1 + 2) % max(1, S - 1 if zero_dest else S)
                m.X[p, 0, j:] = b0
                m.X[p, 1, j:] = b1
                if j + 1 < B and j % (2 * step) == 0:
                    m.X[p, :, j:] = m.X[p, ::-1, j:].copy()
            m.propagate(m.desc[p])
            for c in m.children_of(p):
                kinds = m.kinds(c)
                m.apply(c, *m.block(c, kinds)[:3], kinds)
    return E, par_arr, rates, cfg, m.X.copy(), m.V.copy()


@pytest.mark.parametrize(
    "par,zero_dest,dtype,reverse",
    [
        ([[-1, -1], [0, -1]], False, np.float64, False),  # (1, 0), G=1
        ([[-1, -1], [-1, 0]], False, np.float64, True),  # (0, 1), G=1, rev
        ([[-1, -1], [-1, -1], [0, 1]], False, np.float64, False),  # (1, 1) two parents
        ([[-1, -1], [0, 0]], False, np.float64, False),  # (1, 1) selfing
        ([[-1, -1], [0, -1], [1, -1]], False, np.float64, False),  # 3-gen G=2
        ([[-1, -1], [0, -1], [1, -1]], True, np.float32, True),  # 3-gen, zero dest, f32
        ([[-1, -1], [0, -1], [0, -1], [1, 2]], False, np.float64, False),  # inbred shared grandchild
        ([[-1, -1], [-1, -1], [0, -1], [1, -1]], False, np.float64, False),  # two independent parents
    ],
)
@pytest.mark.parametrize("keep", [True, False])
def test_l1_pairing_pass_matches_naive_reference(par, zero_dest, dtype, reverse, keep):
    rng = np.random.default_rng(101 + len(par) * 7 + int(zero_dest) + int(reverse) + int(keep))
    S = 5
    B = 28
    E, par_arr, rates, cfg, X0, V0 = _build_pairing_case(
        rng, par, S, B, dtype=dtype, zero_dest=zero_dest, set_post=0.95, reverse=reverse
    )
    ref = _clone_model(E, par_arr, rates, cfg, X0, V0, reverse=reverse)
    got = _clone_model(E, par_arr, rates, cfg, X0, V0, reverse=reverse)
    ref_k, ref_rec, ref_moves = _naive_pairing_pass(ref, keep=keep)
    got_k = got.pairing_pass(keep=keep)
    assert got_k == ref_k
    assert_array_equal(got.X, ref.X)
    assert_array_equal(got.V, ref.V)
    assert [(p, j) for p, j, _ in got.pairings] == [(p, j) for p, j, _ in ref_rec]
    if ref_rec:
        # Both compute the exact Viterbi gain; tolerance allows only sub-1e-6 tie/rounding drift.
        assert_allclose(
            [g for _, _, g in got.pairings], [g for _, _, g in ref_rec], rtol=1e-9, atol=1e-6
        )
    assert [(p, j) for p, j, _ in got.pairing_moves] == [(p, j) for p, j, _ in ref_moves]
    if not keep:
        assert_array_equal(got.X, X0)
        assert_array_equal(got.V, V0)


def test_l1_pairing_pass_parent_swap_transition_homozygous_tail_and_concurrent():
    rng = np.random.default_rng(202)
    S, B = 5, 24
    par = np.array([[-1, -1], [-1, -1], [0, -1], [1, -1]], dtype=np.int64)
    E = fb.symmetric_emissions(rng, 4, S, B, scale=3.0)
    rates = fb.random_rates(rng, B)
    cfg = PhaseParameters(set_posterior=0.99, phase_posterior=0.99)
    X0 = np.zeros((4, 2, B), dtype=np.int64)
    V0 = np.full((4, 2, B), -1, dtype=np.int8)
    V0[2, 0] = 0
    V0[3, 0] = 0
    # Parent 0: (0,1)->(1,0)->(2,3)->(3,4) (transition-changing double switches) then homozygous suffix (0,0)->(2,2)->(4,4)
    p0_seq = [(0, 1)] * 3 + [(1, 0)] * 3 + [(2, 3)] * 3 + [(3, 4)] * 3 + [(0, 0)] * 4 + [(2, 2)] * 4 + [(4, 4)] * 4
    for b, (a, c) in enumerate(p0_seq):
        X0[0, 0, b], X0[0, 1, b] = a, c
    # Parent 1: identical structure shifted
    for b in range(B):
        X0[1, 0, b] = (b // 4) % S
        X0[1, 1, b] = ((b // 4) + 1) % S
    ref = _clone_model(E, par, rates, cfg, X0, V0)
    got = _clone_model(E, par, rates, cfg, X0, V0)
    rk, rrec, _ = _naive_pairing_pass(ref, keep=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        got.map_work = lambda fn, items: list(pool.map(fn, items))
        try:
            gk = got.pairing_pass(keep=True)
        finally:
            got.map_work = None
    assert gk == rk
    assert_array_equal(got.X, ref.X)
    assert_array_equal(got.V, ref.V)
    assert [(p, j) for p, j, _ in got.pairings] == [(p, j) for p, j, _ in rrec]
    assert_allclose([g for _, _, g in got.pairings], [g for _, _, g in rrec], rtol=1e-9, atol=1e-6)


def test_l1_pairing_pass_homologue_swap_invariance_and_large_b_rejected():
    # Swapping parent homologues 0 <-> 1 globally leaves pairing_pass(keep=False) gains invariant.
    rng = np.random.default_rng(303)
    E, par, rates, cfg, X0, V0 = _build_pairing_case(rng, [[-1, -1], [0, -1], [0, -1]], 5, 30, set_post=0.99)
    m1 = _clone_model(E, par, rates, cfg, X0, V0)
    X_sw, V_sw = X0.copy(), V0.copy()
    X_sw[0] = X0[0, ::-1]
    for c in (1, 2):
        mask = V_sw[c, 0] < 2
        V_sw[c, 0, mask] ^= 1
    m2 = _clone_model(E, par, rates, cfg, X_sw, V_sw)
    m1.pairing_pass(keep=False)
    m2.pairing_pass(keep=False)
    assert [(p, j) for p, j, _ in m1.pairings] == [(p, j) for p, j, _ in m2.pairings]
    assert_allclose([g for _, _, g in m1.pairings], [g for _, _, g in m2.pairings], rtol=1e-9, atol=1e-9)

    # Large-B smoke test: B = 4,000 with C_p = 3,999 double-switch candidates (all rejected).
    B = 4000
    S = 5
    E_big = np.full((2, S, S, B), -12.0, dtype=np.float64)
    p0 = (np.arange(B) * 2) % 4
    p1 = (np.arange(B) * 2 + 1) % 4
    b_i = np.arange(B)
    E_big[0, p0, p1, b_i] = 0.0
    E_big[0, p1, p0, b_i] = 0.0
    E_big[1, p0, 4, b_i] = 0.0
    E_big[1, 4, p0, b_i] = 0.0
    rates_big = PhaseRates(np.full(B - 1, 0.05), np.full(B - 1, 1e-4), np.full(B - 1, 1e-6), np.full(B - 1, 0.3))
    cfg_big = PhaseParameters(set_posterior=0.999, phase_posterior=0.99)
    m_big = phase_model.LabelModel(
        E_big, np.array([[-1, -1], [0, -1]]), rates_big.reset, rates_big.theta_m,
        rates_big.alpha, rates_big.beta, cfg_big,
    )
    m_big.X[0, 0] = p0
    m_big.X[0, 1] = p1
    m_big.V[1, 0] = 0
    m_big.X[1, 0] = p0
    m_big.X[1, 1] = 4
    assert len(m_big.pairing_candidates()) == B - 1
    assert m_big.pairing_pass(keep=True) == 0
    assert len(m_big.pairings) == B - 1
    assert all(g < -m_big.pairing_odds for _, _, g in m_big.pairings)


# ---------------------------------------------------------------------------
# L2: orient_zone_slice_from_posts & build_zone_orient_cache
# ---------------------------------------------------------------------------
def _naive_orient_zone(z_gp_slice, posts, site_bin_slice, set_breaks):
    """Direct O(B^2 S^2) reference for segment-bounded exponential-decay orientation pooling (D10-17)."""
    import math

    B, S, _ = posts.shape
    w = z_gp_slice.shape[0]
    if w == 0:
        return np.zeros((0, S, S), dtype=np.float64)
    log_gamma = switch_refine._ORIENT_LOG_GAMMA
    prior = switch_refine._ORIENT_PRIOR_MASS
    idx = np.arange(S)
    breaks = tuple(sorted({int(c) for c in set_breaks if 0 < c < B}))
    bounds = (0, *breaks, B)
    out = np.zeros((w, S, S), dtype=np.float64)
    i = 0
    while i < w:
        b = int(site_bin_slice[i])
        j = i + 1
        while j < w and int(site_bin_slice[j]) == b:
            j += 1
        if posts[b].sum() > 0.0:
            chunk = z_gp_slice[i:j]
            w_sym = chunk + chunk.transpose(0, 2, 1)
            seg_lo, seg_hi = 0, B
            for lb, rb in zip(bounds[:-1], bounds[1:], strict=True):
                if lb <= b < rb:
                    seg_lo, seg_hi = lb, rb
                    break
            ratio = np.full((S, S), 0.5, dtype=np.float64)
            for u in range(S):
                for v in range(u + 1, S):
                    logs = []
                    p_uvs = []
                    for k in range(seg_lo, seg_hi):
                        m_uv = float(posts[k, u, v])
                        m_vu = float(posts[k, v, u])
                        m_s = m_uv + m_vu
                        if m_s > 0.0:
                            inv_d = 1.0 / (m_s + prior)
                            p_uvs.append((m_uv + 0.5 * prior) * inv_d)
                            logs.append(math.log(m_s) + math.log(m_s * inv_d) + abs(k - b) * log_gamma)
                    if logs:
                        m_log = max(logs)
                        wts = [math.exp(lg - m_log) for lg in logs]
                        r_uv = sum(wt * pv for wt, pv in zip(wts, p_uvs, strict=True)) / sum(wts)
                        ratio[u, v] = r_uv
                        ratio[v, u] = 1.0 - r_uv
            part = w_sym * ratio[None, :, :]
            part[:, idx, idx] = chunk[:, idx, idx]
            out[i:j] = part
        i = j
    return out


def test_l2_orient_zone_exact_parity_subthreshold_and_mirror():
    rng = np.random.default_rng(404)
    B, S = 40, 6
    posts = np.zeros((B, S, S), dtype=np.float64)
    for b in range(B):
        if b in (7, 8, 25):
            continue  # unanchored (sum == 0)
        posts[b, 0, 1] = 0.7
        posts[b, 1, 0] = 0.3
        # Sparse random pairs including d=1, d>1, ties, and sub-threshold tail mass.
        for u in range(S):
            for v in range(u + 1, S):
                r = rng.random()
                if r < 0.08:
                    tot = rng.uniform(1e-6, 0.2)
                    frac = rng.uniform(0.05, 0.95)
                    posts[b, u, v] = tot * frac
                    posts[b, v, u] = tot * (1.0 - frac)
                elif r < 0.14:
                    posts[b, u, v] = 3e-13
                    posts[b, v, u] = 1e-13
    # Explicit simultaneous sub-threshold resolution: 9e-13 + 2e-13 = 1.1e-12 > 1e-12 at d = 4 around b = 15.
    posts[:, 2, 3] = 0.0
    posts[:, 3, 2] = 0.0
    posts[11, 2, 3], posts[11, 3, 2] = 6e-13, 3e-13
    posts[19, 2, 3], posts[19, 3, 2] = 0.5e-13, 1.5e-13
    posts[22, 2, 3], posts[22, 3, 2] = 0.4, 0.1
    # Unsorted breaks with duplicates and out-of-range values.
    breaks = (24, -1, 10, 40, 10, 30, 0)
    sb = np.repeat(np.arange(B, dtype=np.int64), 2)
    z_gp = rng.uniform(0.0, 1.0, size=(len(sb), S, S))
    z_gp *= (rng.random(z_gp.shape) < 0.4)
    z_gp[:, 2, 3] = 1e-300  # strictly > 0.0 uncarried mass

    ref = _naive_orient_zone(z_gp, posts, sb, breaks)
    got = switch_refine.orient_zone_slice_from_posts(z_gp, posts, sb, breaks)
    # Log-rescaled two-pass pooling vs direct segment sum; tolerance well above float64 reduction order.
    assert_allclose(got, ref, rtol=1e-9, atol=1e-10)

    # Precomputed cache split across disjoint windows & zones matches identically.
    zones = [(0, 26, z_gp[:26]), (30, 58, z_gp[30:58]), (60, len(sb), z_gp[60:])]
    cache = switch_refine.build_zone_orient_cache(zones, posts, sb, breaks)
    for lo, hi, zg in zones:
        got_c = switch_refine.orient_zone_slice_from_posts(zg, posts, sb[lo:hi], breaks, _cache=cache)
        assert_allclose(got_c, ref[lo:hi], rtol=1e-9, atol=1e-10)

    # Unsorted site_bin_slice in standalone call matches identically.
    perm_s = rng.permutation(len(sb))
    assert_allclose(
        switch_refine.orient_zone_slice_from_posts(z_gp[perm_s], posts, sb[perm_s], breaks),
        _naive_orient_zone(z_gp[perm_s], posts, sb[perm_s], breaks),
        rtol=1e-9,
        atol=1e-10,
    )

    # Mirror symmetry.
    clean_breaks = (10, 24, 30)
    mir_breaks = tuple(B - c for c in reversed(clean_breaks))
    fwd = switch_refine.orient_zone_slice_from_posts(z_gp, posts, sb, clean_breaks)
    rev = switch_refine.orient_zone_slice_from_posts(z_gp[::-1].copy(), posts[::-1].copy(), (B - 1 - sb[::-1]).copy(), mir_breaks)
    assert_allclose(rev, fwd[::-1], rtol=1e-9, atol=1e-10)

    # Label-permutation (incl. 0/1 swap) invariance.
    lp = np.array([1, 0, 4, 2, 5, 3])
    got_lp = switch_refine.orient_zone_slice_from_posts(z_gp[:, lp][:, :, lp], posts[:, lp][:, :, lp], sb, clean_breaks)
    assert_allclose(got_lp, fwd[:, lp][:, :, lp], rtol=1e-9, atol=1e-10)


def test_l2_orient_zone_large_b_linear_smoke():
    B, S = 20_000, 6
    posts = np.zeros((B, S, S), dtype=np.float64)
    posts[:, 0, 1] = 0.8
    posts[:, 1, 0] = 0.2
    posts[0, 2, 3] = 0.9
    posts[0, 3, 2] = 0.1
    sb = np.arange(B, dtype=np.int64)
    z_gp = np.zeros((B, S, S), dtype=np.float64)
    z_gp[:, 0, 1] = 0.5
    z_gp[:, 2, 3] = 1e-20  # uncarried in bins 1..B-1, resolved at b=0
    out = switch_refine.orient_zone_slice_from_posts(z_gp, posts, sb, ())
    # Sub-1e-9 relative tolerance above float64 rounding on scaled 1e-20 tail mass.
    assert_allclose(out[:, 2, 3], 1e-20 * 0.9, rtol=1e-9, atol=0.0)
    assert_allclose(out[:, 3, 2], 1e-20 * 0.1, rtol=1e-9, atol=0.0)


# ---------------------------------------------------------------------------
# L6: _AnchorIndex exact parity & large-B smoke
# ---------------------------------------------------------------------------
def _naive_best_anchor(cands, het_conf, n_het, pair_dom, lo, hi, rev):
    """Reference for continuous composite anchor scoring (D10-18)."""
    c_lo = int(np.searchsorted(cands, lo, side="left"))
    c_hi = int(np.searchsorted(cands, hi, side="left"))
    if c_lo >= c_hi:
        return -1
    mid2 = lo + hi - 1
    return int(
        max(
            (int(b) for b in cands[c_lo:c_hi]),
            key=lambda b: (
                phase_release._anchor_score(float(het_conf[b]), float(n_het[b]), float(pair_dom[b])),
                -abs(2 * b - mid2),
                b if rev else -b,
            ),
        )
    )


def test_l6_anchor_index_exact_parity_and_large_b():
    rng = np.random.default_rng(606)
    B = 80
    het_conf = rng.choice([0.9900001, 0.9900004, 0.995, 1.0, 0.5], size=B)
    n_het = rng.integers(0, 4, size=B)
    pair_dom = rng.choice([0.8, 0.9, 0.95], size=B)
    cands = np.flatnonzero(het_conf >= 0.99)
    idx = phase_release._AnchorIndex(cands, het_conf, n_het, pair_dom)
    for lo in range(B):
        for hi in range(lo, B + 1):
            for rev in (False, True):
                assert idx.best(lo, hi, rev) == _naive_best_anchor(cands, het_conf, n_het, pair_dom, lo, hi, rev)
    # Empty candidate array.
    empty_idx = phase_release._AnchorIndex(np.empty(0, dtype=np.int64), het_conf, n_het, pair_dom)
    assert empty_idx.best(0, B, False) == -1
    # Mirror symmetry: reversing bins and flipping rev yields B - 1 - anchor.
    cands_r = (B - 1 - cands)[::-1].copy()
    idx_r = phase_release._AnchorIndex(cands_r, het_conf[::-1], n_het[::-1], pair_dom[::-1])
    for lo, hi in ((0, B), (5, 42), (10, 61), (17, 18)):
        a_f = idx.best(lo, hi, False)
        a_r = idx_r.best(B - hi, B - lo, True)
        assert a_r == (-1 if a_f < 0 else B - 1 - a_f)
    # Large-B smoke (20,000 unbalanced queries).
    B_big = 20_000
    hc = np.ones(B_big, dtype=np.float64)
    nh = np.ones(B_big, dtype=np.int64)
    pd = np.ones(B_big, dtype=np.float64)
    cb = np.arange(B_big, dtype=np.int64)
    idx_big = phase_release._AnchorIndex(cb, hc, nh, pd)
    for k in range(1, B_big + 1):
        assert idx_big.best(0, k, False) == (k - 1) // 2


# ---------------------------------------------------------------------------
# L7: framed-piece tie filter
# ---------------------------------------------------------------------------
def test_l7_framed_tie_filter_parity_and_large_b():
    rng = np.random.default_rng(707)
    B = 200
    orient = np.where(rng.random(B) < 0.7, rng.uniform(0.6, 1.0, B), np.nan)
    pieces = [(0, 40), (40, 95), (100, 140), (140, 200)]
    ties = tuple(int(x) for x in rng.integers(0, B, size=80))  # unsorted with duplicates
    cuts = sorted(set(ties) - {5, 17, 120})
    piece_breaks = {40, 95, 100, 140, 25}
    cut_set = set(cuts)
    tau_s = 0.8
    ref: set[int] = set()
    for p_lo, p_hi in pieces:
        pt = tuple(int(c) for c in ties if p_lo < int(c) < p_hi and int(c) in cut_set and int(c) not in piece_breaks)
        if pt:
            for c_rel in phase_release._bridged_ties(tuple(c - p_lo for c in pt), orient[p_lo:p_hi], tau_s):
                ref.add(p_lo + c_rel)
    got = phase_release._bridged_framed_ties(pieces, orient, ties, cut_set, piece_breaks, tau_s)
    assert got == ref

    # Large-B smoke via production _bridged_framed_ties (B = 20,000, M_parts = 10,000, K_ties = 10,000).
    B_big = 20_000
    orient_big = np.full(B_big, 0.99, dtype=np.float64)
    pieces_big = [(2 * i, 2 * i + 2) for i in range(B_big // 2)]
    ties_big = tuple(2 * i + 1 for i in range(B_big // 2))
    cuts_big = set(ties_big)
    got_big = phase_release._bridged_framed_ties(pieces_big, orient_big, ties_big, cuts_big, set(), 0.9)
    assert len(got_big) == B_big // 2


# ---------------------------------------------------------------------------
# L9: padded_switch_zone
# ---------------------------------------------------------------------------
def _naive_padded_switch_zone(sw_edges, n_bins, dm, counts, *, min_bins=2, min_morgans=0.005, min_sites=64, max_sites=256):
    in_zone = np.zeros(n_bins, dtype=np.bool_)
    if len(sw_edges) == 0 or n_bins <= 0 or min_bins <= 0:
        return in_zone
    use_geom = dm is not None and counts is not None and len(dm) == max(0, n_bins - 1) and len(counts) == n_bins
    m_target = max(0.0, float(min_morgans) - max(1e-11, float(min_morgans) * 1e-9))
    for e_raw in sw_edges:
        e = int(e_raw)
        if not use_geom:
            in_zone[max(0, e - min_bins) : min(n_bins, e + min_bins)] = True
            continue
        if 0 < e <= n_bins:
            l = max(0, e - min_bins)
            span_m = 0.5 * float(dm[e - 1]) if e < n_bins else 0.0
            for k in range(e - 2, l - 1, -1):
                span_m += float(dm[k])
            sites = sum(int(counts[k]) for k in range(l, e))
            while l > 0:
                if (span_m >= m_target and sites >= min_sites) or sites >= max_sites:
                    break
                l -= 1
                span_m += float(dm[l])
                sites += int(counts[l])
            in_zone[l:e] = True
        if 0 <= e < n_bins:
            r = min(n_bins - 1, e + min_bins - 1)
            span_m = 0.5 * float(dm[e - 1]) if e > 0 else 0.0
            for k in range(e, r):
                span_m += float(dm[k])
            sites = sum(int(counts[k]) for k in range(e, r + 1))
            while r + 1 < n_bins:
                if (span_m >= m_target and sites >= min_sites) or sites >= max_sites:
                    break
                r += 1
                span_m += float(dm[r - 1])
                sites += int(counts[r])
            in_zone[e : r + 1] = True
    return in_zone


def test_l9_padded_switch_zone_parity_and_large_b():
    rng = np.random.default_rng(909)
    for n_bins in (0, 1, 2, 15, 60):
        dm = np.where(rng.random(max(0, n_bins - 1)) < 0.3, 0.0, rng.uniform(0.0, 0.004, max(0, n_bins - 1)))
        counts = np.where(rng.random(n_bins) < 0.4, 0, rng.integers(1, 25, n_bins))
        edges = np.array([-2, 0, 1, max(0, n_bins // 3), max(0, n_bins - 1), n_bins, n_bins + 2, 1], dtype=np.int64)
        for min_bins, min_m, min_s, max_s in ((1, 0.0, 0, 10), (2, 0.005, 20, 50), (3, 0.01, 0, 100), (2, 0.02, 40, 40)):
            ref = _naive_padded_switch_zone(edges, n_bins, dm, counts, min_bins=min_bins, min_morgans=min_m, min_sites=min_s, max_sites=max_s)
            got = switch_refine.padded_switch_zone(edges, n_bins, dm, counts, min_bins=min_bins, min_morgans=min_m, min_sites=min_s, max_sites=max_s)
            assert_array_equal(got, ref)
        # No-geom path.
        assert_array_equal(
            switch_refine.padded_switch_zone(edges, n_bins, None, None, min_bins=2),
            _naive_padded_switch_zone(edges, n_bins, None, None, min_bins=2),
        )
        # Mirror symmetry.
        in_e = np.array([e for e in (1, n_bins // 3, n_bins - 1) if 0 < e < n_bins], dtype=np.int64)
        if len(in_e):
            zf = switch_refine.padded_switch_zone(in_e, n_bins, dm, counts, min_bins=2, min_morgans=0.005, min_sites=20, max_sites=50)
            zr = switch_refine.padded_switch_zone((n_bins - in_e)[::-1], n_bins, dm[::-1], counts[::-1], min_bins=2, min_morgans=0.005, min_sites=20, max_sites=50)
            assert_array_equal(zr, zf[::-1])

    # Large-B empty-bin smoke test (B = 20,000, counts = 0, E_sw = 10,000).
    B_big = 20_000
    got_big = switch_refine.padded_switch_zone(
        np.arange(1, B_big, 2, dtype=np.int64), B_big, np.zeros(B_big - 1), np.zeros(B_big, dtype=np.int64)
    )
    assert got_big.all()


# ---------------------------------------------------------------------------
# L11: interior_release_epsilon span slicing
# ---------------------------------------------------------------------------
def test_l11_interior_release_epsilon_sliced_parity_and_multicomp():
    rng = np.random.default_rng(1111)
    N, L = 6, 2000
    offsets = np.zeros(N + 1, dtype=np.int64)
    coeffs_l, marks_l = [], []
    for n in range(N):
        ms = np.sort(rng.choice(L, size=int(rng.integers(200, 500)), replace=False)).astype(np.int32)
        cs = np.where(
            (rng.random(len(ms)) < 0.04)[:, None],
            np.array([[0.01, 0.02, 0.01, 0.40]]),
            np.array([[0.92, -0.4, 0.05, 0.30]]),
        )
        marks_l.append(ms)
        coeffs_l.append(cs)
        offsets[n + 1] = offsets[n] + len(ms)
    cal = switch_refine.CalibrationReference(np.vstack(coeffs_l), offsets, np.concatenate(marks_l))
    for abs_lo, span in ((0, 120), (350, 250), (1800, 200), (1995, 5), (2000, 10)):
        n_bins = 10
        obs_bins = np.where(rng.random(span) < 0.1, -1, np.arange(span) % n_bins).astype(np.int64)
        interior = rng.random((N, n_bins)) < 0.8
        got = switch_refine.interior_release_epsilon(cal, abs_lo, obs_bins, interior, 0.005, 0.15, min_cells=10)
        # Slice cal_ref directly to build a standalone reference tape.
        sub_c, sub_m, sub_o = [], [], [0]
        for n in range(N):
            o0, o1 = int(offsets[n]), int(offsets[n + 1])
            keep = (cal.markers[o0:o1] >= abs_lo) & (cal.markers[o0:o1] < abs_lo + span)
            sub_c.append(cal.coefficients[o0:o1][keep])
            sub_m.append((cal.markers[o0:o1][keep] - abs_lo).astype(np.int32))
            sub_o.append(sub_o[-1] + int(keep.sum()))
        sub_cal = switch_refine.CalibrationReference(
            np.vstack(sub_c) if sub_o[-1] else np.empty((0, 4)),
            np.asarray(sub_o, dtype=np.int64),
            np.concatenate(sub_m) if sub_o[-1] else np.empty(0, dtype=np.int32),
        )
        ref = switch_refine.interior_release_epsilon(sub_cal, 0, obs_bins, interior, 0.005, 0.15, min_cells=10)
        # Same interior cells and brentq root; tolerance well above rounding.
        assert_allclose(got, ref, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# L13: site_error._project & fit_site_error component filtering
# ---------------------------------------------------------------------------
def _naive_project(painting, positions):
    weights = np.zeros((len(painting.sample_ids), len(positions), 3))
    for comp in painting.components:
        if not comp.bins.n_bins:
            continue
        panel = comp.panel
        left = np.searchsorted(panel.positions, positions[0], side="left")
        right = np.searchsorted(panel.positions, positions[-1], side="right")
        _, sites, columns = np.intersect1d(positions, panel.positions[left:right], assume_unique=True, return_indices=True)
        if not len(sites):
            continue
        bins = np.searchsorted(comp.bins.edges, positions[sites], side="right") - 1
        inside = (bins >= 0) & (bins < comp.bins.n_bins)
        bins, sites, columns = bins[inside], sites[inside], columns[inside] + left
        sa = phase_inputs._state_alleles(comp.states, panel.released[:, columns], comp.states.n_states)
        pairs = np.asarray(comp.pair_states[:, bins], dtype=np.int64)
        masses = np.where(np.asarray(comp.eligible, dtype=bool)[:, None, None], np.asarray(comp.pair_masses[:, bins], dtype=np.float64), 0.0)
        site = np.arange(len(sites))[None, :, None]
        f, s = sa[pairs[..., 0], site], sa[pairs[..., 1], site]
        dosage = np.where((f >= 0) & (s >= 0), f + s, -1)
        for v in range(3):
            weights[:, sites, v] = np.where(dosage == v, masses, 0.0).sum(axis=2)
    return weights, float(painting.robustness_epsilon)


def test_l13_project_parity_disjoint_and_overlapping():
    rng = np.random.default_rng(1313)
    N = 4

    def _comp(ppos, n_bins=3, val=None):
        edges = np.linspace(ppos[0], ppos[-1] + 1, n_bins + 1) if len(ppos) else np.array([0.0])
        rel = rng.integers(0, 2, size=(2, len(ppos)), dtype=np.int8) if val is None else np.full((2, len(ppos)), val, dtype=np.int8)
        return SimpleNamespace(
            bins=SimpleNamespace(n_bins=n_bins if len(ppos) else 0, edges=edges),
            panel=SimpleNamespace(positions=np.asarray(ppos, dtype=np.int64), released=rel),
            states=SimpleNamespace(n_states=2, classes=((0,), (1,))),
            pair_states=rng.integers(0, 2, size=(N, max(1, n_bins), 2, 2), dtype=np.int64),
            pair_masses=rng.uniform(0.0, 0.5, size=(N, max(1, n_bins), 2)),
            eligible=np.ones(N, dtype=bool),
        )

    # Disjoint components including empty and wide-gap-spanning brackets where left == right.
    comps = [_comp([]), _comp([10, 20, 30]), _comp([100, 500]), _comp(list(range(600, 700, 2)))]
    painting = SimpleNamespace(sample_ids=tuple(f"s{i}" for i in range(N)), components=comps, robustness_epsilon=0.01)
    for pos in (np.array([15, 20, 25, 200, 300, 602, 610]), np.array([200, 250, 300]), np.array([1000])):
        gw, ge = site_error._project(painting, pos)
        rw, re = _naive_project(painting, pos)
        assert ge == re
        assert_array_equal(gw, rw)
    # Empty positions.
    gw, _ = site_error._project(painting, np.empty(0, dtype=np.int64))
    assert gw.shape == (N, 0, 3)

    # Overlapping components preserve overwrite order.
    ov = SimpleNamespace(
        sample_ids=painting.sample_ids,
        components=[_comp([10, 20, 30], val=0), _comp([20, 30, 40], val=1)],
        robustness_epsilon=0.02,
    )
    pos = np.array([10, 20, 30, 40])
    assert_array_equal(site_error._project(ov, pos)[0], _naive_project(ov, pos)[0])


# ---------------------------------------------------------------------------
# L19: _piece_orientation slice sizing
# ---------------------------------------------------------------------------
def test_l19_piece_orientation_slices_to_window_bins(monkeypatch):
    B_piece, S = 500, 4
    lp = np.zeros((B_piece, S, S), dtype=np.float64)
    lp[:, 0, 1] = 0.99
    lp[:, 1, 0] = 0.01
    site_bin = np.array([10, 10, 11, 11, 450, 450, 451, 451], dtype=np.int64)
    m = len(site_bin)
    alleles = np.zeros((S, m), dtype=np.int8)
    alleles[1, :] = 1
    gl = np.tile(np.array([0.01, 1.0, 0.01], dtype=np.float32), (m, 1))
    flips = (np.full((S, m), 0.001), np.full((2, m), -1, dtype=np.int64), np.zeros((2, m)))
    ref = phase_release._piece_orientation(lp, site_bin, alleles, gl, flips, 0.9, 0, B_piece, windowed=False)

    seen_B: list[int] = []
    orig = phase_release.bin_orientation

    def spy(ordered, sb, tau_g, B_arg):
        seen_B.append(int(B_arg))
        return orig(ordered, sb, tau_g, B_arg)

    monkeypatch.setattr(phase_release, "bin_orientation", spy)
    monkeypatch.setattr(phase_release, "RELEASE_WINDOW", 2)
    got = phase_release._piece_orientation(lp, site_bin, alleles, gl, flips, 0.9, 0, B_piece, windowed=True)
    assert_array_equal(got, ref)
    assert seen_B == [1, 1, 1, 1]


def test_l19_release_sample_zone_bisect_windowed_parity(monkeypatch):
    rng = np.random.default_rng(1920)
    inputs, _ = fb.component(rng, K=3, bins=16, sites_per_bin=3, pedigree=((-1, -1), (0, -1)))
    ws = PhaseWorkspace(windowed=False)
    ref = phase_component(inputs, PhaseParameters(), ws)
    monkeypatch.setattr(phase_release, "RELEASE_WINDOW", 6)
    got = phase_component(inputs, PhaseParameters(), PhaseWorkspace(windowed=True))
    for s in range(2):
        for n in range(2):
            assert_array_equal(got.result.releases[s][n].calls, ref.result.releases[s][n].calls)
            assert_array_equal(got.result.releases[s][n].undetermined, ref.result.releases[s][n].undetermined)
            assert got.result.releases[s][n].set_breaks == ref.result.releases[s][n].set_breaks


# ---------------------------------------------------------------------------
# L20: protected-interval index & orientation worst-case O(n log n) median
# ---------------------------------------------------------------------------
def test_l20_protected_intervals_parity_and_large_p():
    rng = np.random.default_rng(2020)
    coords = np.sort(rng.integers(0, 1000, size=120)).astype(np.float64)
    dm = rng.uniform(0.0, 0.02, size=len(coords) - 1)
    cum_m = np.r_[0.0, np.cumsum(dm)]
    prot_list = [
        (100, 100), (200, 260), (240, 300), (300, 320), (50, 40), (900, 950),
        *((int(a), int(a + rng.integers(0, 25))) for a in rng.integers(0, 980, size=30)),
    ]
    rng.shuffle(prot_list)
    prot = tuple(prot_list)
    # Naive _site_recomb_vector
    from haplotype_reconstruction.science.shared.recombination import haldane_fraction

    ref_r = np.clip(haldane_fraction(np.diff(cum_m)), 1e-12, 0.5)
    for s, e in prot:
        ref_r[(coords[1:] >= s) & (coords[:-1] <= e)] = 0.5
    pidx = phase_inputs.index_protected(prot)
    assert_array_equal(switch_refine._site_recomb_vector(coords, cum_m, prot), ref_r)
    assert_array_equal(switch_refine._site_recomb_vector(coords, cum_m, prot, pidx), ref_r)
    dm_diff = np.diff(cum_m)
    for i in range(len(coords) - 1):
        # Exact match on the same diff(cum_m) input; tolerance above 1-ULP float rounding.
        assert_allclose(switch_refine._interval_recomb(coords[i], coords[i + 1], dm_diff[i], prot, pidx), ref_r[i], rtol=1e-9, atol=1e-10)

    # edge_rates parity via PhaseMap.
    inputs, _ = fb.component(rng, K=2, bins=len(coords), sites_per_bin=1)
    painted = dataclasses.replace(inputs.painting, bins=dataclasses.replace(inputs.painting.bins, centers=coords))
    got_er = phase_inputs.edge_rates(painted, PhaseMap(dm, prot), PhaseParameters())
    assert_array_equal(got_er.theta_m == 0.5, ref_r == 0.5)
    assert_allclose(got_er.theta_m, ref_r, rtol=1e-9, atol=1e-10)

    # Large P_prot = 10,000, B = 20,000 smoke test.
    starts = rng.integers(0, 1_000_000, size=10_000)
    prot_big = tuple((int(s), int(s + 50)) for s in starts)
    c_big = np.arange(20_000, dtype=np.float64) * 50.0
    pidx_big = phase_inputs.index_protected(prot_big)
    out_r = np.zeros(len(c_big) - 1, dtype=np.float64)
    phase_inputs.apply_protected_edges(out_r, c_big, pidx_big)
    assert np.any(out_r == 0.5)


def test_l20_orientation_median_parity_nan_swap_and_killer():
    rng = np.random.default_rng(2021)
    for n in (1, 2, 3, 4, 5, 16, 17, 101):
        vals = rng.uniform(0.5, 1.0, size=n)
        ordered = np.zeros((4, n), dtype=np.float64)
        ordered[1] = vals
        ordered[2] = 1.0 - vals
        sb = np.zeros(n, dtype=np.int64)
        got = release_kernels.orientation(ordered, sb, 0.9, 1)[0]
        # Exact median; tolerance well above float64 rounding on 0.5*(a+b).
        assert_allclose(got, float(np.median(vals)), rtol=1e-9, atol=1e-10)
        # 0/1 swap invariance (swapping P01 <-> P10).
        ordered_sw = ordered.copy()
        ordered_sw[1], ordered_sw[2] = ordered[2].copy(), ordered[1].copy()
        assert release_kernels.orientation(ordered_sw, sb, 0.9, 1)[0] == got
    # NaN propagation in _median_inplace.
    arr_nan = np.array([0.8, np.nan, 0.9, 0.7], dtype=np.float64)
    assert np.isnan(release_kernels._median_inplace(arr_nan, 4))
    # Large single-bin median smoke (anti-median-of-3 pattern, n = 10,000).
    n_k = 10_000
    k = n_k // 2
    killer = np.empty(n_k, dtype=np.float64)
    killer[:k] = np.where(np.arange(k) % 2 == 0, np.arange(k) + 1, k + np.arange(k) + 1)
    killer[k:] = np.arange(1, k + 1) * 2
    killer = 0.5 + 0.5 * (killer / killer.max())
    ordered_k = np.zeros((4, n_k), dtype=np.float64)
    ordered_k[1] = killer
    ordered_k[2] = 1.0 - killer
    got_k = release_kernels.orientation(ordered_k, np.zeros(n_k, dtype=np.int64), 0.9, 1)[0]
    assert_allclose(got_k, float(np.median(killer)), rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# N2 & N10: junctions.junction_candidates & withheld_joins
# ---------------------------------------------------------------------------
def _naive_withheld_joins(model, candidates):
    X, V, par = model.X, model.V, model.par
    out: dict[int, set[int]] = {}
    for _, j, a, b in candidates:
        pair = {a, b}
        for n in range(model.N):
            if {int(X[n, 0, j - 1]), int(X[n, 1, j - 1])} != pair or {int(X[n, 0, j]), int(X[n, 1, j])} != pair:
                continue
            pinned = False
            for k in range(2):
                p, h = int(par[n, k]), int(V[n, k, j])
                if p >= 0 and h < 2 and int(V[n, k, j - 1]) == h and junctions.homologue_pinned(model, p, h, j, a, b):
                    pinned = True
                    break
            if not pinned:
                out.setdefault(n, set()).add(int(j))
    return {n: sorted(v) for n, v in out.items()}


def test_n2_n10_junctions_exact_parity_and_scale():
    rng = np.random.default_rng(210)
    N, S, B = 24, 6, 15
    par = np.full((N, 2), -1, dtype=np.int64)
    for c in range(4, N):
        par[c, 0] = c % 4
        if c >= 8:
            par[c, 1] = (c + 1) % 4
    X = rng.integers(0, S, size=(N, 2, B), dtype=np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    for c in range(4, N):
        for k in range(2):
            if par[c, k] >= 0:
                V[c, k] = rng.choice([0, 1, 2], size=B, p=[0.45, 0.45, 0.10])
    # Force two linked meiosis switch bursts on the same edge j=7 with distinct label pairs.
    j = 7
    X[0, :, :j] = [[0], [1]]
    X[0, :, j:] = [[0], [1]]
    X[1, :, :j] = [[2], [3]]
    X[1, :, j:] = [[2], [3]]
    for c in range(4, 24, 4):
        V[c, 0, :j], V[c, 0, j:] = 0, 1
        X[c, 0, :j], X[c, 0, j:] = 0, 1
    for c in range(5, 24, 4):
        V[c, 0, :j], V[c, 0, j:] = 0, 1
        X[c, 0, :j], X[c, 0, j:] = 2, 3
    E = fb.symmetric_emissions(rng, N, S, B, scale=10.0)
    dm = np.full(B - 1, 1e-4)
    inp = junctions.JunctionInputs(X, V, E, par, PhaseParameters(), dm, np.arange(B, dtype=np.float64) * 1000.0, np.full(B, 20, dtype=np.int64))
    cands = junctions.junction_candidates(inp)
    assert any(cj == j and (a, b) == (0, 1) for _, cj, a, b in cands)
    assert any(cj == j and (a, b) == (2, 3) for _, cj, a, b in cands)
    # Also include duplicate, reversed-label, and homozygous (a==b) candidates in withheld_joins.
    extra = cands + [(5, j, 1, 0), (3, j, 0, 0), (4, 3, 2, 1)]
    assert junctions.withheld_joins(inp, extra) == _naive_withheld_joins(inp, extra)

    # Large-N smoke with many active pairs per edge (N = 200, S = 31, B = 40).
    Nb, Sb, Bb = 200, 31, 40
    Xb = rng.integers(0, Sb, size=(Nb, 2, Bb), dtype=np.int64)
    Vb = np.full((Nb, 2, Bb), -1, dtype=np.int8)
    parb = np.full((Nb, 2), -1, dtype=np.int64)
    cands_b = [(5, eb, a, a + 1) for eb in range(1, Bb, 4) for a in range(0, Sb - 1, 2)]
    Eb = np.zeros((Nb, Sb, Sb, Bb), dtype=np.float32)
    inpb = junctions.JunctionInputs(Xb, Vb, Eb, parb, PhaseParameters(), np.full(Bb - 1, 1e-4), np.arange(Bb, dtype=np.float64) * 100.0, np.full(Bb, 5, dtype=np.int64))
    res_b = junctions.withheld_joins(inpb, cands_b)
    assert isinstance(res_b, dict)


# ---------------------------------------------------------------------------
# N14 & I1: pedigree_depths, parent eviction, phase_set_count
# ---------------------------------------------------------------------------
def test_n14_pedigree_depths_exact_cycles_and_large_chain():
    assert_array_equal(phase_model.pedigree_depths(np.empty((0, 2), dtype=np.int64)), np.empty(0, dtype=np.int64))
    assert_array_equal(phase_model.pedigree_depths(np.array([[-1, -1]])), np.array([0]))
    # Selfing & DAG.
    par = np.array([[-1, -1], [0, 0], [0, 1], [-1, 2], [3, 1]], dtype=np.int64)
    assert_array_equal(phase_model.pedigree_depths(par), np.array([0, 1, 2, 3, 4]))
    # Cycles.
    for cyc in ([[0, -1]], [[1, -1], [0, -1]], [[1, -1], [2, -1], [0, -1]]):
        with pytest.raises(InvariantError):
            phase_model.pedigree_depths(np.asarray(cyc, dtype=np.int64))
    # Deep chain N = 20,000 + row permutation invariance.
    N = 20_000
    rng = np.random.default_rng(1414)
    perm = rng.permutation(N)
    chain = np.full((N, 2), -1, dtype=np.int64)
    chain[1:, 0] = np.arange(N - 1)
    inv = np.empty(N, dtype=np.int64)
    inv[perm] = np.arange(N)
    chain_p = np.where(chain[perm] >= 0, inv[np.maximum(chain[perm], 0)], -1)
    assert_array_equal(phase_model.pedigree_depths(chain_p), perm)


def test_n14_component_parent_eviction_deep_chain():
    rng = np.random.default_rng(1415)
    ped = ((-1, -1), (0, -1), (1, -1), (2, -1), (3, -1), (4, -1), (0, 4))
    inputs, _ = fb.component(rng, K=3, bins=6, sites_per_bin=4, pedigree=ped)
    state = phase_component(inputs, PhaseParameters(), PhaseWorkspace())
    assert len(state.result.releases[0]) == len(ped)


def test_i1_phase_set_count_parity_and_large_l():
    rng = np.random.default_rng(1010)
    N, L = 12, 200
    phased = rng.random((N, L)) < 0.25
    phased[0] = False
    phased[1] = False
    phased[1, 77] = True
    comp_ids = np.repeat(np.array([-1, 0, 0, -1, 1, 2, 2, -1, 3, 3]), L // 10)
    breaks = [
        [],
        [77],
        [10, 5, 10, -5, L + 3, 0, L - 1],
        np.array([15, 30, 15, 60], dtype=np.int64),
        *(rng.integers(-2, L + 2, size=int(rng.integers(0, 40))).tolist() for _ in range(N - 4)),
    ]
    edge = np.zeros(L, dtype=bool)
    edge[1:] = comp_ids[1:] != comp_ids[:-1]
    ref = 0
    for s, sb in enumerate(breaks):
        sites = phased[s] & (comp_ids >= 0)
        if not sites.any():
            continue
        cut = edge.copy()
        starts = np.asarray(sorted(set(int(x) for x in sb)), dtype=np.int64) + 1
        cut[starts[(starts > 0) & (starts < L)]] = True
        ref += len(np.unique(np.cumsum(cut)[sites]))
    assert diagnostics.phase_set_count(phased, comp_ids, breaks) == ref


def test_l1_near_threshold_exact_and_phase_kernel_overloads():
    # Candidate with gain within 1e-10 of pairing_odds triggers exact _pairing_move verification.
    S, B, J = 5, 10, 5
    E = np.full((2, S, S, B), -12.0, dtype=np.float64)
    for b in range(B):
        a, c = (b % 2) * 0, 1
        E[0, a, c, b] = E[0, c, a, b] = 0.0
    p0 = [0, 0, 0, 2, 2, 0, 0, 0, 2, 2]
    p1 = [1, 1, 1, 3, 3, 1, 1, 1, 3, 3]
    for b in range(B):
        E[0, p0[b], p1[b], b] = E[0, p1[b], p0[b], b] = 0.0
        E[1, p0[b], 4, b] = E[1, 4, p0[b], b] = 0.0
    post = 0.99
    odds = math.log(post / (1.0 - post))
    theta_edge = 1.0 / (1.0 + math.exp(odds - 1e-10))
    theta_m = np.full(B - 1, 1e-3)
    theta_m[J - 1] = theta_edge
    rates = PhaseRates(np.full(B - 1, 0.05), theta_m, np.full(B - 1, 1e-6), np.full(B - 1, 0.3))
    cfg = PhaseParameters(set_posterior=post, phase_posterior=post)
    m_got = fb.label_model(E, [[-1, -1], [0, -1]], rates, cfg)
    m_got.X[0, 0] = p0[:J] + p1[J:]
    m_got.X[0, 1] = p1[:J] + p0[J:]
    m_got.X[1, 1] = 4
    kinds = m_got.kinds(1)
    m_got.apply(1, *m_got.block(1, kinds)[:3], kinds)
    m_ref = _clone_model(E, np.array([[-1, -1], [0, -1]]), rates, cfg, m_got.X, m_got.V)
    rk, rrec, _ = _naive_pairing_pass(m_ref, keep=True)
    gk = m_got.pairing_pass(keep=True)
    assert gk == rk
    assert_array_equal(m_got.X, m_ref.X)
    assert m_got.ambiguous_pairings() == [(p, j) for p, j, g in rrec if not (g <= -odds)]


def test_l1_approx_dense_accepts_and_inbred_tail_monotone():
    # B = 2,000 with 499 wrong double-switches (K_acc = Theta(B) >> _PAIRING_EXACT_ACCEPT_CAP).
    # Keep V in {0, 1} strictly cheaper than V = 2 via beta = 0.999 and alpha = 1e-12.
    B, S = 2000, 5
    E = np.full((2, S, S, B), -50.0, dtype=np.float64)
    seg = np.arange(B) // 4  # 500 segments of length 4
    true0 = (seg % 2) * 2
    true1 = true0 + 1
    b_i = np.arange(B)
    E[0, true0, true1, b_i] = 0.0
    E[0, true1, true0, b_i] = 0.0
    E[1, true0, 4, b_i] = 0.0
    E[1, 4, true0, b_i] = 0.0
    rates = PhaseRates(np.full(B - 1, 0.05), np.full(B - 1, 1e-4), np.full(B - 1, 1e-12), np.full(B - 1, 0.999))
    cfg = PhaseParameters(set_posterior=0.999, phase_posterior=0.99)
    m = phase_model.LabelModel(
        E, np.array([[-1, -1], [0, -1]]), rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg
    )
    # Wrongly swap odd segments so every segment boundary (499 edges) is an improving double-switch.
    wrong = (seg % 2) == 1
    m.X[0, 0] = np.where(wrong, true1, true0)
    m.X[0, 1] = np.where(wrong, true0, true1)
    m.V[1, 0] = wrong.astype(np.int8)
    m.X[1, 0] = true0
    m.X[1, 1] = 4
    assert len(m.pairing_candidates()) == 499
    j_before = m.objective()
    kept = m.pairing_pass(keep=True)
    j_after = m.objective()
    assert kept == 499
    assert_array_equal(m.X[0, 0], true0)
    assert_array_equal(m.X[0, 1], true1)
    assert_array_equal(m.V[1, 0], np.zeros(B, dtype=np.int8))
    # Exact sum of accepted local move gains matches global objective increase (tolerance above float64 rounding).
    assert_allclose(j_after - j_before, sum(g for _, _, g in m.pairing_moves), rtol=1e-9, atol=1e-8)

    # Inbred shared-descendant parent with > _PAIRING_INBRED_EXACT_CAP candidates stays strictly monotone and fixes all.
    # Make children's own emissions stronger than the grandchild's so sequential block_viterbi fixes c1 before c2.
    Bi = 240
    E_in = np.full((4, S, S, Bi), -100.0, dtype=np.float64)
    E_in[3] = -20.0
    seg_i = np.arange(Bi) // 4  # 60 segments -> 59 wrong boundaries
    t0 = (seg_i % 2) * 2
    t1 = t0 + 1
    bi = np.arange(Bi)
    E_in[0, t0, t1, bi] = E_in[0, t1, t0, bi] = 0.0
    E_in[1, t0, 4, bi] = E_in[1, 4, t0, bi] = 0.0
    E_in[2, t1, 4, bi] = E_in[2, 4, t1, bi] = 0.0
    E_in[3, t0, t1, bi] = E_in[3, t1, t0, bi] = 0.0
    r_in = PhaseRates(np.full(Bi - 1, 0.05), np.full(Bi - 1, 1e-4), np.full(Bi - 1, 1e-12), np.full(Bi - 1, 0.999))
    mi = phase_model.LabelModel(
        E_in, np.array([[-1, -1], [0, -1], [0, -1], [1, 2]]), r_in.reset, r_in.theta_m, r_in.alpha, r_in.beta, cfg
    )
    wi = (seg_i % 2) == 1
    mi.X[0, 0] = np.where(wi, t1, t0)
    mi.X[0, 1] = np.where(wi, t0, t1)
    mi.V[1, 0] = wi.astype(np.int8)
    mi.V[2, 0] = (~wi).astype(np.int8)
    mi.V[3, 0] = 0
    mi.V[3, 1] = 0
    mi.X[1, 1] = 4
    mi.X[2, 1] = 4
    mi.propagate(mi.desc[0])
    jb = mi.objective()
    ki = mi.pairing_pass(keep=True)
    ja = mi.objective()
    assert ki == 59
    assert_allclose(ja - jb, sum(g for _, _, g in mi.pairing_moves), rtol=1e-9, atol=1e-8)
