"""Focused regression tests for v4.46 ADV_DOWN adversarial review findings #1-#9."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import time

import numba as nb
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.phase import PhaseRates
from haplotype_reconstruction.science.painting import emissions, hmm_core, label_continuity
from haplotype_reconstruction.science.phase import kernels as phase_kernels, model as phase_model, switch_refine
from haplotype_reconstruction.science.phase.parameters import IMPOSSIBLE_LOG_WEIGHT, PhaseParameters
from haplotype_reconstruction.science.recombination import junctions as recomb_junctions
from tests.methods.painting import _builders as pb
from tests.methods.phase.test_446_l_phase import _naive_orient_zone, _naive_pairing_pass

RTOL = 1e-9
ATOL = 1e-10


def _simple_model(n_children: int, B: int, S: int = 4, *, set_post: float = 0.99, tie_quantum: float = 1e-9):
    N = 1 + n_children
    E = np.full((N, S, S, B), -20.0, dtype=np.float64)
    seg = np.arange(B) // 2
    x0 = (seg % 2) * 2
    x1 = x0 + 1
    bi = np.arange(B)
    E[0, x0, x1, bi] = 0.0
    E[0, x1, x0, bi] = 0.0
    for c in range(1, N):
        E[c, x0, x1, bi] = 0.0
        E[c, x1, x0, bi] = 0.0
    par = np.array([[-1, -1]] + [[0, -1]] * n_children, dtype=np.int64)
    rates = PhaseRates(
        np.full(B - 1, 0.05),
        np.full(B - 1, 1e-3),
        np.full(B - 1, 1e-6),
        np.full(B - 1, 0.5),
    )
    cfg = PhaseParameters(set_posterior=set_post, phase_posterior=min(set_post, 0.99), tie_quantum=tie_quantum)
    m = phase_model.LabelModel(E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    m.X[0, 0] = x0
    m.X[0, 1] = x1
    for c in range(1, N):
        m.V[c, 0] = 0
        m.X[c, 0] = x0
        m.X[c, 1] = x1
    return m


# --------------------------------------------------------------------------- #1 switch_refine


def test_adv_down_1_orient_half_mass_no_truncation_and_parity():
    # Exact ADV_DOWN.md repro: 65 single-sided half-mass bins before d=70 symmetric match.
    B, S = 200, 3
    posts = np.zeros((B, S, S), dtype=np.float64)
    posts[:, 1, 2] = 0.5
    posts[:, 2, 1] = 0.5
    for d in range(1, 66):
        posts[100 - d, 0, 1] = 6e-13
    posts[30, 0, 1] = 6e-13
    posts[170, 0, 1] = 6e-13
    z_gp = np.zeros((1, S, S), dtype=np.float64)
    z_gp[0, 0, 1] = 0.5
    z_gp[0, 1, 0] = 0.5
    sb = np.array([100], dtype=np.int64)
    got = switch_refine.orient_zone_slice_from_posts(z_gp, posts, sb, ())
    # D10-17 smooth pooling with prior 1e-12: nearest d=1 bin (m=6e-13) gives (6e-13 + 0.5e-12)/(6e-13 + 1e-12) = 11/16.
    expected_p = (6e-13 + 0.5 * switch_refine._ORIENT_PRIOR_MASS) / (6e-13 + switch_refine._ORIENT_PRIOR_MASS)
    assert_allclose(got[0, 0, 1], expected_p, rtol=RTOL, atol=ATOL)
    assert_allclose(got[0, 1, 0], 1.0 - expected_p, rtol=RTOL, atol=ATOL)

    # Mirror: right-sided half-mass run of 65 bins before d=70 match, verifying exact mirror symmetry.
    posts_m = posts[::-1].copy()
    sb_m = np.array([B - 1 - 100], dtype=np.int64)
    got_m = switch_refine.orient_zone_slice_from_posts(z_gp, posts_m, sb_m, ())
    assert_allclose(got_m[0, 0, 1], expected_p, rtol=RTOL, atol=ATOL)
    assert_allclose(got_m[0, 1, 0], 1.0 - expected_p, rtol=RTOL, atol=ATOL)

    # Randomized parity vs naive reference across half-mass, exact 5e-13, zero, sub-threshold, strong bins & breaks.
    rng = np.random.default_rng(446101)
    for trial in range(10):
        bt, st = 180, 4
        pt = np.zeros((bt, st, st), dtype=np.float64)
        pt[:, 2, 3] = 1.0
        for u, v in ((0, 1), (0, 2)):
            kind = rng.choice(5, size=bt, p=[0.45, 0.2, 0.15, 0.15, 0.05])
            for k in range(bt):
                if kind[k] == 1:
                    val = 5e-13
                elif kind[k] == 2:
                    val = float(rng.uniform(4.991e-13, 1e-12))
                elif kind[k] == 3:
                    val = float(rng.uniform(1e-14, 4.99e-13))
                elif kind[k] == 4:
                    val = float(rng.uniform(1.01e-12, 0.2))
                else:
                    continue
                frac = float(rng.uniform(0.0, 1.0))
                pt[k, u, v] = val * frac
                pt[k, v, u] = val * (1.0 - frac)
        br = tuple(int(x) for x in sorted(rng.choice(np.arange(1, bt), size=3, replace=False)))
        sbt = np.arange(bt, dtype=np.int64)
        zt = rng.uniform(0.0, 1.0, size=(bt, st, st))
        ref = _naive_orient_zone(zt, pt, sbt, br)
        out = switch_refine.orient_zone_slice_from_posts(zt, pt, sbt, br)
        # Same selected distances and identical arithmetic; guard only float64 rounding.
        assert_allclose(out, ref, rtol=RTOL, atol=ATOL), f"mismatch on trial {trial}"

    # Large one-sided half-mass run: exact (all stay 0.5) and fast via complement-skip jumps.
    b_big = 20_000
    p_big = np.zeros((b_big, 3, 3), dtype=np.float64)
    p_big[:, 1, 2] = 1.0
    p_big[: b_big // 2, 0, 1] = 6e-13
    z_big = np.zeros((b_big // 2, 3, 3), dtype=np.float64)
    z_big[:, 0, 1] = 0.5
    z_big[:, 1, 0] = 0.5
    sb_big = np.arange(b_big // 2, b_big, dtype=np.int64)
    t0 = time.perf_counter()
    o_big = switch_refine.orient_zone_slice_from_posts(z_big, p_big, sb_big, ())
    assert time.perf_counter() - t0 < 2.0
    # D10-17: segment-bounded log-rescaled pooling propagates smoothly from the nearest populated bin without truncation.
    assert_allclose(o_big[:, 0, 1], expected_p, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #2 & #3 model.py


def test_adv_down_2_tol_scales_with_children_and_charges_rejected_above_band(monkeypatch):
    # C = 20, B = 200, tie_quantum = 1e-6 -> old tol = 8e-4, new tol = 3.2e-2.
    m = _simple_model(n_children=20, B=200, tie_quantum=1e-6)
    odds = m.pairing_odds
    cands = [j for _, j in m.pairing_candidates()]
    target_j = cands[5]
    # Place gain_est at -odds + 2e-3 (strictly outside old 8e-4 tol, strictly inside new 3.2e-2 tol).
    def fake_child_scores(c, kinds, parents, swap0, swap1, rem_arr, *args):
        if c == 1:
            dp_arr = np.array([m._parent_swap_delta(0, int(j), None, 1e100)[0] for j in rem_arr])
            d = -50.0 - dp_arr
            d[rem_arr == target_j] = (-odds + 2e-3) - dp_arr[rem_arr == target_j]
            return d, np.ones(len(rem_arr), dtype=np.bool_)
        return np.zeros(len(rem_arr), dtype=np.float64), np.ones(len(rem_arr), dtype=np.bool_)

    exact_calls: list[int] = []
    def fake_move(p, j):
        exact_calls.append(int(j))
        rows = m.affected[p]
        return -odds - 1.0, rows, m.X[rows].copy(), m.V[rows].copy(), np.array([0], dtype=np.int64)

    monkeypatch.setattr(phase_kernels, "pairing_child_scores", fake_child_scores)
    monkeypatch.setattr(m, "_pairing_move", fake_move)
    m.pairing_pass(keep=False)
    assert exact_calls == [target_j]
    assert (0, target_j) not in m.ambiguous_pairings()

    # Rejected exact re-solves entered via keep=True and gain_est > margin + tol must be charged against rechecks.
    m2 = _simple_model(n_children=1, B=100)
    calls2: list[int] = []
    def fake_high(c, kinds, parents, swap0, swap1, rem_arr, *args):
        return np.full(len(rem_arr), 100.0, dtype=np.float64), np.ones(len(rem_arr), dtype=np.bool_)

    def fake_reject(p, j):
        calls2.append(int(j))
        rows = m2.affected[p]
        return -100.0, rows, m2.X[rows].copy(), m2.V[rows].copy(), np.array([0], dtype=np.int64)

    monkeypatch.setattr(phase_kernels, "pairing_child_scores", fake_high)
    monkeypatch.setattr(m2, "_pairing_move", fake_reject)
    kept = m2.pairing_pass(keep=True)
    assert kept == 0
    assert len(calls2) == phase_model._PAIRING_EXACT_RECHECK_CAP
    n_cands = len(m2.pairing_candidates())
    assert len(m2.pairings) == n_cands
    # All candidates beyond the recheck cap are conservatively marked ambiguous (not dropped).
    amb = set(m2.ambiguous_pairings())
    for p, j in m2.pairing_candidates()[phase_model._PAIRING_EXACT_RECHECK_CAP :]:
        assert (p, j) in amb


def test_adv_down_3_conservative_ambiguity_and_tail_handling(monkeypatch):
    # (a) When rechecks hit cap on keep=False, in-band candidate slightly below -odds is marked ambiguous (0.0),
    # while a clearly rejected neighbor stays confident.
    m = _simple_model(n_children=1, B=80)
    cands = [j for _, j in m.pairing_candidates()]
    odds = m.pairing_odds
    tol = max(1e-6, 8.0 * m.config.tie_quantum * m.B)
    cap = phase_model._PAIRING_EXACT_RECHECK_CAP

    def fake_band(c, kinds, parents, swap0, swap1, rem_arr, *args):
        dp_arr = np.array([m._parent_swap_delta(0, int(j), None, 1e100)[0] for j in rem_arr])
        d = np.full(len(rem_arr), -50.0) - dp_arr
        ok = np.ones(len(rem_arr), dtype=np.bool_)
        # First `cap` candidates consume the recheck budget; next is in-band slightly below -odds; next is invalid.
        d[:cap] = (-odds - 0.5 * tol) - dp_arr[:cap]
        d[cap] = (-odds - 0.5 * tol) - dp_arr[cap]
        ok[cap + 1] = False
        return d, ok

    def fake_exact_neg(p, j):
        rows = m.affected[p]
        return -50.0, rows, m.X[rows].copy(), m.V[rows].copy(), np.array([0], dtype=np.int64)

    monkeypatch.setattr(phase_kernels, "pairing_child_scores", fake_band)
    monkeypatch.setattr(m, "_pairing_move", fake_exact_neg)
    m.pairing_pass(keep=False)
    rec = {j: g for _, j, g in m.pairings}
    amb = {j for _, j in m.ambiguous_pairings()}
    assert cands[cap] in amb and rec[cands[cap]] == 0.0  # exact: conservative sentinel
    assert cands[cap + 1] in amb and rec[cands[cap + 1]] == 0.0
    assert cands[cap + 2] not in amb and rec[cands[cap + 2]] < -odds

    # (b) Inbred (non-disjoint) parent past _PAIRING_INBRED_EXACT_CAP: rejected het edge & non-finite edge stay
    # conservatively ambiguous, and trailing homozygous edges j > last_het are NOT skipped.
    B, S = 100, 4
    E = np.full((4, S, S, B), -20.0, dtype=np.float64)
    x0 = np.zeros(B, dtype=np.int64)
    x1 = np.zeros(B, dtype=np.int64)
    # 38 het alternating segments (37 double-switches, bins 0..75), then homozygous segments (bins 76..99).
    for b in range(76):
        s = (b // 2) % 2
        x0[b], x1[b] = 2 * s, 2 * s + 1
    for b in range(76, B):
        s = (b // 2) % 2
        x0[b] = x1[b] = s  # homozygous double-switches at 76, 78, ..., 98
    bi = np.arange(B)
    for n in range(4):
        E[n, x0, x1, bi] = 0.0
        E[n, x1, x0, bi] = 0.0
    # Inject sentinel asymmetry at bin 70 so het edges <= 70 past cap are non-finite in _pairing_flip_tail.
    E[0, x1[70], x0[70], 70] = IMPOSSIBLE_LOG_WEIGHT
    par = np.array([[-1, -1], [0, -1], [0, -1], [1, 2]], dtype=np.int64)
    rates = PhaseRates(np.full(B - 1, 0.05), np.full(B - 1, 1e-3), np.full(B - 1, 1e-6), np.full(B - 1, 0.5))
    cfg = PhaseParameters(set_posterior=0.99, phase_posterior=0.99)
    mi = phase_model.LabelModel(E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    mi.X[0, 0], mi.X[0, 1] = x0, x1
    mi.V[1, 0] = mi.V[2, 0] = mi.V[3, 0] = mi.V[3, 1] = 0
    mi.X[1, 1] = mi.X[2, 1] = x1
    mi.propagate(mi.desc[0])
    # Make child 1 unsettled so homozygous tail _pairing_move produces len(changed) > 0.
    orig_move = mi._pairing_move
    def fake_inbred_move(p, j):
        if j > 75:
            rows = mi.affected[p]
            return 1.0, rows, mi.X[rows].copy(), mi.V[rows].copy(), np.array([1], dtype=np.int64)
        return orig_move(p, j)

    monkeypatch.setattr(mi, "_pairing_move", fake_inbred_move)
    mi.pairing_pass(keep=False)
    in_cands = [j for _, j in mi.pairing_candidates()]
    in_rec = {j: g for _, j, g in mi.pairings}
    in_amb = {j for _, j in mi.ambiguous_pairings()}
    assert set(in_rec.keys()) == set(in_cands)
    # A forced child flip can demonstrate an improvement, but a negative
    # forced score alone cannot certify a loss when descendants overlap.
    for j in (68, 70, 72, 74):
        assert j in in_amb
    # Trailing homozygous edges (> 75) are recorded instead of silently skipped.
    for j in range(76, B, 2):
        assert j in in_rec and in_rec[j] == 1.0  # exact: returned by fake_inbred_move

    # (c) Homozygous tail hitting _PAIRING_EXACT_ACCEPT_CAP still records all remaining tail edges.
    mt = _simple_model(n_children=1, B=40)
    for b in range(40):
        mt.X[0, 0, b] = mt.X[0, 1, b] = (b // 2) % 2
    t_cands = [j for _, j in mt.pairing_candidates()]
    assert len(t_cands) > phase_model._PAIRING_EXACT_ACCEPT_CAP
    t_calls = 0
    def fake_tail_move(p, j):
        nonlocal t_calls
        t_calls += 1
        rows = mt.affected[p]
        return 10.0, rows, mt.X[rows].copy(), mt.V[rows].copy(), np.array([1], dtype=np.int64)

    monkeypatch.setattr(mt, "_pairing_move", fake_tail_move)
    kept_t = mt.pairing_pass(keep=True)
    assert kept_t == phase_model._PAIRING_EXACT_ACCEPT_CAP
    assert t_calls == phase_model._PAIRING_EXACT_ACCEPT_CAP + 1
    assert [j for _, j, _ in mt.pairings] == t_cands


# --------------------------------------------------------------------------- #4 sentinel cancellation


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_adv_down_4_parent_suffix_em_diff_no_sentinel_cancellation(dtype):
    B, S = 12, 4
    sent = np.float32(-1e30) if dtype == np.float32 else IMPOSSIBLE_LOG_WEIGHT
    E = np.full((2, S, S, B), -10.0, dtype=dtype)
    seg = np.arange(B) // 2
    x0 = (seg % 2) * 2
    x1 = x0 + 1
    bi = np.arange(B)
    E[0, x0, x1, bi] = 0.0
    E[0, x1, x0, bi] = 0.0
    E[1, x0, x1, bi] = 0.0
    E[1, x1, x0, bi] = 0.0
    # Finite asymmetry at bin 4, opposing sentinels at bins 6 and 8 (previously cancelled to 0.0 for j <= 6).
    E[0, x1[4], x0[4], 4] = 5.0
    E[0, x0[6], x1[6], 6] = sent
    E[0, x1[8], x0[8], 8] = sent
    rates = PhaseRates(np.full(B - 1, 0.05), np.full(B - 1, 1e-3), np.full(B - 1, 1e-6), np.full(B - 1, 0.5))
    cfg = PhaseParameters(set_posterior=0.99, phase_posterior=0.99)
    m = phase_model.LabelModel(E, np.array([[-1, -1], [0, -1]]), rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    m.X[0, 0], m.X[0, 1] = x0, x1
    m.V[1, 0], m.X[1, 0], m.X[1, 1] = 0, x0, x1

    suf = m._parent_suffix_em_diff(0, 1.0e100)
    assert suf is not None
    assert np.all(np.isnan(suf[:9]))
    assert np.all(np.isfinite(suf[9:]))
    for j in (2, 4, 6, 8):
        _, ok = m._parent_swap_delta(0, j, suf, 1.0e100)
        assert not ok
    _, ok10 = m._parent_swap_delta(0, 10, suf, 1.0e100)
    assert ok10

    # End-to-end pairing_pass matches naive exact reference (forces _pairing_move where sentinel present).
    m_ref = phase_model.LabelModel(
        E.copy(), np.array([[-1, -1], [0, -1]]), rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg
    )
    m_ref.X[...] = m.X
    m_ref.V[...] = m.V
    rk, rrec, _ = _naive_pairing_pass(m_ref, keep=False)
    gk = m.pairing_pass(keep=False)
    assert gk == rk
    assert [(p, j) for p, j, _ in m.pairings] == [(p, j) for p, j, _ in rrec]
    assert_allclose([g for _, _, g in m.pairings], [g for _, _, g in rrec], rtol=RTOL, atol=1e-6)


# --------------------------------------------------------------------------- #5 pairing_child_scores


@pytest.mark.parametrize("bad_cands", [[0], [0, 2], [-1, 2], [1, 8], [2, 2], [4, 2]])
def test_adv_down_5_pairing_child_scores_rejects_invalid_cands(bad_cands):
    m = _simple_model(n_children=1, B=8)
    kinds = m.kinds(1)
    cur = m._current(1, kinds)
    c_arr = np.asarray(bad_cands, dtype=np.int64)
    deltas, valid = phase_kernels.pairing_child_scores(
        1, kinds, m.parents(1), True, False, c_arr, m.E, m.X, m.V, m.par, m.desc[1], m.child_tracks[1],
        m._mark(), m.S, m.lstay, m.lmove, m.mstay, m.mmove, m.ain, m.astay, m.bout,
        m.init_copy, m.init_bottom, m.ldest, cur[0], cur[1], m.bstay,
    )
    assert_array_equal(valid, np.zeros(len(bad_cands), dtype=np.bool_))
    assert_array_equal(deltas, np.zeros(len(bad_cands), dtype=np.float64))  # exact: initialized zeros


# --------------------------------------------------------------------------- #6 junctions._estimate_candidate_pairs


def test_adv_down_6_estimate_candidate_pairs_no_ordered_or_self_overcount():
    rng = np.random.default_rng(446106)
    for _ in range(40):
        n_active = int(rng.integers(5, 25))
        n_parents = int(rng.integers(1, 4))
        parent_sizes = rng.integers(4, 20, size=n_parents, dtype=np.int64)
        lm_p_l, lm_r_l, lm_t_l = [], [], []
        pm_off = [0]
        by_r_loci_l, by_r_val_l, by_t_loci_l, by_t_val_l = [], [], [], []
        exact_thresh = 0
        for p in range(n_parents):
            dp = int(parent_sizes[p])
            loci = np.flatnonzero(rng.random(n_active) < 0.7).astype(np.int64)
            r_vals = rng.integers(1, dp + 1, size=len(loci), dtype=np.int64)
            t_vals = np.minimum(dp, r_vals + rng.integers(1, dp + 1, size=len(loci), dtype=np.int64))
            for i in range(len(loci)):
                lm_p_l.append(p)
                lm_r_l.append(int(r_vals[i]))
                lm_t_l.append(int(t_vals[i]))
            for i in range(len(loci)):
                for j in range(i + 1, len(loci)):
                    if r_vals[j] + t_vals[i] > dp or r_vals[i] + t_vals[j] > dp:
                        exact_thresh += 1
            or_r = np.argsort(-r_vals, kind="mergesort")
            or_t = np.argsort(-t_vals, kind="mergesort")
            by_r_loci_l.extend(loci[or_r].tolist())
            by_r_val_l.extend(r_vals[or_r].tolist())
            by_t_loci_l.extend(loci[or_t].tolist())
            by_t_val_l.extend(t_vals[or_t].tolist())
            pm_off.append(pm_off[-1] + len(loci))
        edge_off = np.zeros(1, dtype=np.int64)
        args = (
            edge_off,
            np.asarray(lm_p_l, dtype=np.int64),
            np.asarray(lm_r_l, dtype=np.int64),
            np.asarray(lm_t_l, dtype=np.int64),
            np.asarray(pm_off, dtype=np.int64),
            np.asarray(by_r_loci_l, dtype=np.int64),
            np.asarray(by_r_val_l, dtype=np.int64),
            np.asarray(by_t_loci_l, dtype=np.int64),
            np.asarray(by_t_val_l, dtype=np.int64),
            parent_sizes,
            n_active,
        )
        assert recomb_junctions._estimate_candidate_pairs(*args, exact_thresh) <= exact_thresh
        if exact_thresh > 0:
            assert recomb_junctions._estimate_candidate_pairs(*args, exact_thresh - 1) > exact_thresh - 1

    # 2 parents of size 10, 5 loci per parent (m=10 > max_pairing_loci=8, budget=28), each locus decidable on
    # 2 disjoint edges (1 odd, 1 even -> r=9, t=10, r+t=19>10, unique minority edge -> deg=1, base=0).
    # Exact unique threshold pairs = 2 * C(5, 2) = 20 <= 28; old ordered+self sum = 2 * 25 = 50 > 28.
    m_l = 10
    dec = np.zeros((m_l, 20), dtype=np.bool_)
    odd = np.zeros((m_l, 20), dtype=np.uint8)
    for i in range(m_l):
        dec[i, 2 * i : 2 * i + 2] = True
        odd[i, 2 * i] = 1
    po = np.array([0, 10, 20], dtype=np.int64)
    pe = np.arange(20, dtype=np.int64)
    pw_off = np.array([0, 1, 2], dtype=np.int64)
    p_sizes = np.array([10, 10], dtype=np.int64)
    idx_data = recomb_junctions._build_pairing_index(
        *recomb_junctions._pack_parent_bits(dec, odd, po, pe, pw_off), pw_off, p_sizes
    )
    est_args = (
        idx_data[2], idx_data[5], idx_data[6], idx_data[7], idx_data[8],
        idx_data[9], idx_data[10], idx_data[11], idx_data[12], p_sizes, m_l,
    )
    assert recomb_junctions._estimate_candidate_pairs(*est_args, 28) <= 28
    assert recomb_junctions._estimate_candidate_pairs(*est_args, 20) <= 20
    assert recomb_junctions._estimate_candidate_pairs(*est_args, 19) > 19


# --------------------------------------------------------------------------- #7 SharedEmissions._digest


def test_adv_down_7_shared_emissions_ro_digest_total_lru_cap():
    se = emissions.SharedEmissions(partial(lambda *a, **kw: None), max_bytes=160)
    arrs = []
    for i in range(5):
        a = np.full(10, float(i), dtype=np.float64)  # 80 bytes each
        a.flags.writeable = False
        arrs.append(a)
    sig0 = se._digest("part0", arrs[0])
    sig1 = se._digest("part1", arrs[1])
    assert set(se._ro_digest) == {"part0", "part1"} and se._ro_digest_bytes == 160
    # Touch part0 so part1 becomes LRU and gets evicted by part2.
    assert se._digest("part0", arrs[0]) == sig0
    se._digest("part2", arrs[2])
    assert set(se._ro_digest) == {"part0", "part2"} and se._ro_digest_bytes == 160
    # Re-digesting evicted part1 recomputes same digest and evicts part0.
    assert se._digest("part1", arrs[1]) == sig1
    assert set(se._ro_digest) == {"part2", "part1"}
    # Replacing part1 with an oversized array (240 bytes) drops part1 and keeps total <= 160.
    big = np.zeros(30, dtype=np.float64)
    big.flags.writeable = False
    se._digest("part1", big)
    assert set(se._ro_digest) == {"part2"} and se._ro_digest_bytes == 80
    assert sum(a.nbytes for a, _ in se._ro_digest.values()) == se._ro_digest_bytes <= 160

    # max_bytes=0 caches nothing, even 0-byte read-only arrays.
    se0 = emissions.SharedEmissions(partial(lambda *a, **kw: None), max_bytes=0)
    empty = np.empty(0, dtype=np.float64)
    empty.flags.writeable = False
    se0._digest("alt", empty)
    assert len(se0._ro_digest) == 0 and se0._ro_digest_bytes == 0


# --------------------------------------------------------------------------- #8 label_continuity move budget


def _planted_two_exchange(cuts: tuple[int, ...], n_sites: int = 80, n_samples: int = 8):
    rng = np.random.default_rng(44601)
    alleles = rng.integers(0, 2, size=(2, n_sites), dtype=np.int8)
    alleles[1] = 1 - alleles[0]
    scrambled = alleles.copy()
    for cut in cuts:
        scrambled[:2, cut:] = scrambled[1::-1, cut:]
    carrier = np.arange(n_samples) % 2
    dosage = 2 * alleles[carrier]
    gl = np.full((*dosage.shape, 3), 0.0005, dtype=np.float64)
    np.put_along_axis(gl, dosage[..., None], 0.999, axis=2)
    obs = np.ones_like(dosage, dtype=bool)
    obs[:2, 45:] = False
    panel = pb.make_panel(
        scrambled,
        positions=100_000 * np.arange(1, n_sites + 1, dtype=np.int64),
        offsets=(0, *(sorted(cuts) if cuts else (25, 55))),
    )
    params = pb.config(
        max_bin_morgans=1.0,
        max_bin_sites=5,
        reference_window_morgans=1.0,
        reference_window_max_bp=10_000_000,
        reference_window_max_sites=10,
        reference_window_min_sites=1,
        reference_window_merge_max_morgans=2.0,
    )
    n_bins = label_continuity.build_bins(100_000 * np.arange(1, n_sites + 1), pb.genetic_map(), params).n_bins
    model = pb.chain_model(np.full(n_bins - 1, 0.08), 0.001, 0.5, 3, rate=4.0)
    return panel, pb.evidence(gl, obs, pb.flat_cohort(*dosage.shape)), params, model


def test_adv_down_8_relabel_move_budget_only_when_extra_candidate_exists():
    panel, src, params, model = _planted_two_exchange((25, 55))

    def run(p, s, pr, m, max_moves, sink=None):
        return label_continuity.relabel_component(
            p, s.likelihoods, s.observed, np.arange(80),
            replace(pr, label_continuity_max_moves=max_moves), pb.genetic_map(),
            model=m, robustness_epsilon=0.001, site_correlation=0.0, batch_samples=4, reverse=False,
            census_sink=sink, emission_builder=pb.builder(s.loo_frequencies), emission_cache_bytes=1 << 20,
        )[1]

    def has_note(out):
        return any(e.kind == "painting.relabel_move_budget" for e in out.tie_events.entries)

    census = []
    out1 = run(panel, src, params, model, 1, sink=census.append)
    assert len(out1.moves) == 1 and has_note(out1) and len(census) == 1

    out2 = run(panel, src, params, model, 2)
    assert len(out2.moves) == 2 and not has_note(out2)

    out0 = run(panel, src, params, model, 0)
    assert len(out0.moves) == 0 and has_note(out0)

    clean_panel, clean_src, clean_params, clean_model = _planted_two_exchange(())
    out_clean0 = run(clean_panel, clean_src, clean_params, clean_model, 0)
    assert len(out_clean0.moves) == 0 and not has_note(out_clean0)


# --------------------------------------------------------------------------- #9 check_read_sym_sample


@nb.njit
def _call_check_read_sym(read, read_init, perm, diag_u, sample, n_bins, n_classes):
    return hmm_core.check_read_sym_sample(read, read_init, perm, diag_u, sample, n_bins, n_classes)


def test_adv_down_9_check_read_sym_sample_rejects_nan():
    read = np.full((1, 1, 1, 2, 2), 0.5, dtype=np.float64)
    read_init = np.array([[0.5, 0.5]], dtype=np.float64)
    perm = np.array([1, 0], dtype=np.int64)
    diag_u = np.array([0], dtype=np.int64)
    assert bool(_call_check_read_sym(read, read_init, perm, diag_u, 0, 1, 2))
    for coords in (((0, 1),), ((1, 0),), ((0, 1), (1, 0)), ((0, 0),)):
        r = read.copy()
        for ci, cj in coords:
            r[0, 0, 0, ci, cj] = np.nan
        assert not bool(_call_check_read_sym(r, read_init, perm, diag_u, 0, 1, 2))
        assert not bool(hmm_core.check_read_sym_sample.py_func(r, read_init, perm, diag_u, 0, 1, 2))
