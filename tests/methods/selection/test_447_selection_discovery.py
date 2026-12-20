"""Release 4.47.0 regression tests for science/{discovery,selection}/ fixes.

Covers ACT-02, ACT-04, ACT-08, ACT-18, ACT-31, ACT-32, ACT-33, and T2-41..T2-47.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from contextlib import nullcontext
from dataclasses import replace
import inspect
import time
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.optimize import linear_sum_assignment

import selection_ls_builders as B
from haplotype_reconstruction.contracts.selection import BankSummary, PathFit, SearchOutcome
from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter, fixed_policy, tie_classes
from haplotype_reconstruction.science.discovery import blocks as disc_blocks
from haplotype_reconstruction.science.discovery import panel as disc_panel
from haplotype_reconstruction.science.discovery import search as disc_search
from haplotype_reconstruction.science.discovery import shadows as disc_shadows
from haplotype_reconstruction.science.discovery.api import search_bytes
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.marginal import PanelScore, ScoreWorkspace
from haplotype_reconstruction.science.discovery.parameters import (
    BlockPartitionParameters,
    DiscoveryParameters,
    FixedKModelParameters,
    SearchParameters,
)
from haplotype_reconstruction.science.selection import bank, fit, objective, rounds, search
from haplotype_reconstruction.science.selection.parameters import (
    BANK_MAX_ROWS_FLOOR,
    BANK_MAX_SOURCES,
    BANK_TIE_SET_CAP,
    BATCH_SNAPS_MAX_CALLS,
    BATCH_SNAPS_MAX_STEPS,
    BATCH_TRIAL_MAX_STEPS,
    DECISION_MOTION,
    LANE_WIDTH,
    RELEASE_SAMPLE_BATCH,
    SEARCH_MAX_STARTS,
    TASK_WORKSPACE_BASE_BYTES,
    CandidateBankParameters,
    PathSearchParameters,
    SelectionParameters,
    search_peak_founders,
)
from haplotype_reconstruction.science.shared.copying_model import workspace_bytes

pytestmark = pytest.mark.method_unit(
    "discovery:di08", "discovery:di23", "ls04", "ls05", "ls07", "ls09", "ls11", "ls14", "ls17", "ls18", "ls19", "ls23", "ls24"
)


def _fit_stub(panel: np.ndarray, freq: np.ndarray | None = None, score: float = 0.0, *, converged: bool = True) -> PathFit:
    p = np.ascontiguousarray(panel, dtype=np.int64)
    q = np.full(len(p), 1.0 / len(p), dtype=np.float64) if freq is None else np.asarray(freq, dtype=np.float64)
    return PathFit(
        panel=p,
        frequencies=q,
        allele_probability=np.where(p == 1, 0.95, 0.05),
        occupancy=np.ones(p.shape, dtype=np.float64),
        log_likelihood=float(score),
        objective=float(score),
        converged=converged,
        termination="conditional_fixed_point" if converged else "update_backstop",
    )


def _outcome_stub(panel: np.ndarray, score: float = 0.0, *, input_key: str = "", work=(), converged: bool = True) -> SearchOutcome:
    f = _fit_stub(panel, score=score, converged=converged)
    return SearchOutcome(
        fit=f,
        selection_objective=float(score),
        trace=(),
        search_start="start",
        round_backstop=False,
        context_founders=None,
        free_rows=len(f.panel),
        input_key=input_key,
        work=tuple(work),
    )


def _sol_stub(rows: np.ndarray, n: int, nll: float, ws=None) -> disc_panel.FixedKSolution:
    return disc_panel.canonical_solution(
        (
            np.ascontiguousarray(rows, dtype=np.int64),
            np.zeros((n, 2), dtype=np.int64),
            np.zeros(n, dtype=np.float64),
            np.zeros(n, dtype=np.int64),
            1,
            float(nll),
        ),
        ws,
        BlockQuanta.floors() if ws is None else ws.quanta,
    )


# ---------------------------------------------------------------------------
# ACT-02: Dijkstra settled guard + scaled MATCHING_SLACK + bounded backtrack
# ---------------------------------------------------------------------------
def test_act02_matching_dijkstra_settled_guard_and_scaled_slack():
    src_costs = inspect.getsource(objective._matching_costs)
    src_sens = inspect.getsource(objective._matching_sensitivities)
    assert "not done[v]" in src_costs and "hops > n" in src_costs
    assert "not settled[v]" in src_sens and "hops > n" in src_sens

    rng = np.random.default_rng(44702)
    # Near-tied large-magnitude (~7,000 to 1e6 nats) costs where ulp >> 1e-12 across K=30 augmentations.
    for scale in (7000.0, 1e6):
        base = np.full((30, 30), scale, dtype=np.float64)
        base += rng.integers(-4, 5, size=(30, 30)) * np.spacing(scale)
        base += rng.choice([0.0, 1e-3, 1.0], size=(30, 30), p=[0.6, 0.25, 0.15])
        base[0, 5] = np.inf
        totals_c, asgn_c = objective._matching_costs(base)
        totals_s, drop_d, add_rho, add_sigma = objective._matching_sensitivities(base)
        assert len(totals_c) == 31
        assert len(totals_s) == 31
        assert drop_d.shape == (31, 30) and add_rho.shape == (31, 30) and add_sigma.shape == (30,)
        # _matching_costs and _matching_sensitivities follow identical relaxations; rtol/atol well above ULP drift.
        assert_allclose(totals_c, totals_s, rtol=1e-9, atol=1e-10)
        r_idx, c_idx = linear_sum_assignment(np.where(np.isfinite(base), base, 1e30))
        ref_full = float(base[r_idx, c_idx].sum())
        assert_allclose(totals_c[-1], ref_full, rtol=1e-9, atol=1e-7)
        for m in range(31):
            matched = asgn_c[m][asgn_c[m] >= 0]
            assert len(matched) == m and len(set(matched.tolist())) == m

    # Verify sensitivities agree with direct matching_costs at 6,814-nat scale (L_b=800 ceiling).
    cost = np.full((8, 7), 6814.0, dtype=np.float64) + rng.uniform(0.0, 5.0, size=(8, 7))
    totals, drop_d, add_rho, add_sigma = objective._matching_sensitivities(cost)
    extra = np.full(8, 6814.0, dtype=np.float64) + rng.uniform(0.0, 5.0, size=8)
    for j in range(7):
        sub_t, _ = objective._matching_costs(np.delete(cost, j, axis=1))
        for m in range(7):
            # Scaled ULP drift across up to 7 potential updates at ~6,814 nats stays far below 1e-8 relative.
            assert_allclose(totals[m] + drop_d[m, j], sub_t[m], rtol=1e-9, atol=1e-7)
    aug_t, _ = objective._matching_costs(np.column_stack([cost, extra]))
    for m in range(1, 8):
        pred = totals[m] + min(0.0, float(np.min(add_rho[m] + extra)))
        assert_allclose(pred, aug_t[m], rtol=1e-9, atol=1e-7)
    assert_allclose(totals[7] + float(np.min(add_sigma + extra)), aug_t[8], rtol=1e-9, atol=1e-7)


# ---------------------------------------------------------------------------
# ACT-04: _batch_trial add cap, static round_backstop, block_task_bytes
# ---------------------------------------------------------------------------
def test_act04_batch_add_cap_static_round_backstop_and_block_task_bytes(monkeypatch):
    tol = 2.0**-10
    rng = np.random.default_rng(44704)
    # 1. _batch_trial add preserves whole tie classes and caps k + len(subset) <= k_peak_cap (68 at K=30).
    all_rows = B.distinct_rows(rng, 270, 20)
    k0 = 30
    fit30 = _fit_stub(all_rows[:k0])
    assert search_peak_founders(k0) == 68
    entries = []
    # Class 0: 20 rows (fits in max_add=38); Class 1: 20 rows (20+20=40 > 38, dropped whole); Class 2: 200 rows.
    for i in range(20):
        entries.append((100.0 - 0.1 * i * tol, all_rows[k0 + i]))
    for i in range(20, 40):
        entries.append((50.0, all_rows[k0 + i]))
    for i in range(40, 240):
        entries.append((10.0, all_rows[k0 + i]))
    seen_ks: list[int] = []
    capped_events = [0]

    def _fake_fit(p: np.ndarray, q: np.ndarray) -> PathFit:
        seen_ks.append(len(p))
        return _fit_stub(p, q, score=float(len(p)))

    got = search._batch_trial(
        fit30,
        "add",
        entries,
        base_obj=0.0,
        target_obj=1000.0,
        tolerance=tol,
        fit_panel=_fake_fit,
        objective=lambda tr: tr.objective,
        seen_starts=set(),
        start_rank=0,
        winner_reverse=False,
        on_add_cap=lambda: capped_events.__setitem__(0, capped_events[0] + 1),
    )
    assert got is not None
    assert seen_ks == [50]  # 30 + 20; never 270 and never splits class 1
    assert capped_events[0] == 1

    # Single all-tied add class larger than max_add is NOT split; returns None without calling fit_panel.
    seen_ks.clear()
    capped_events[0] = 0
    fit4 = _fit_stub(all_rows[:4])
    tied_15 = [(10.0, all_rows[4 + i]) for i in range(15)]
    got_none = search._batch_trial(
        fit4,
        "add",
        tied_15,
        base_obj=0.0,
        target_obj=50.0,
        tolerance=tol,
        fit_panel=_fake_fit,
        objective=lambda tr: tr.objective,
        seen_starts=set(),
        start_rank=0,
        winner_reverse=False,
        k_peak_cap=16,
        on_add_cap=lambda: capped_events.__setitem__(0, capped_events[0] + 1),
    )
    assert got_none is None and seen_ks == [] and capped_events[0] == 1

    # 2. search_panel enforces max_founders on both single-step and batch add, and bounds round_backstop by base_k.
    pool16 = B.distinct_rows(rng, 16, 12)
    start2 = pool16[:2]
    gl = np.full((6, 12, 3), 1.0 / 3.0)
    obs = np.ones((6, 12), dtype=bool)
    prep = B.prepared(gl, obs, np.full(11, 0.001))
    fitted_sizes: list[int] = []

    def _fake_fit_fixed(panel, freq, *_a, **_kw):
        pc, qc = fit.canonical(panel, freq)
        fitted_sizes.append(len(pc))
        return _fit_stub(pc, qc, score=10.0 * len(pc))

    monkeypatch.setattr(search, "fit_fixed", _fake_fit_fixed)
    monkeypatch.setattr(search, "fit_posteriors", lambda p, *_a, **_kw: (np.where(p == 1, 0.95, 0.05), np.ones(p.shape)))
    monkeypatch.setattr(search, "log_likelihood", lambda p, *_a, **_kw: 10.0 * len(p))
    monkeypatch.setattr(search, "coded_regularizer", lambda *_a, **_kw: 0.0)
    monkeypatch.setattr(search, "selection_objective", lambda tr, *_a, **_kw: tr.objective)
    # Custom round_backstop: base=1 + per_founder*ceil(log2(k)) -> 3 at k=2, 5 at k=4, 7 at k=6.
    scfg = PathSearchParameters(round_backstop_base=1, round_backstop_per_founder=2)
    ties = TieCounter()
    out = search.search_panel(start2, pool16, prep, scfg, ties=ties, reverse=False, max_founders=6)
    assert max(fitted_sizes) <= 6
    assert len(out.trace) <= scfg.round_backstop(2)  # bounded against starting k=2 (<= 3), not inflated at k=6
    # Starting at k=6 with max_founders=6 skips single-step add proposals and records add_k_backstop + overflow.
    fitted_sizes.clear()
    ties_cap = TieCounter()
    out_cap = search.search_panel(pool16[:6], pool16, prep, scfg, ties=ties_cap, reverse=False, max_founders=6)
    assert max(fitted_sizes) <= 6
    assert dict(out_cap.work).get("add_k_backstop", 0) >= 1
    assert any(e.kind == "ls.search.add.overflow" and e.inside_tie >= 1 for e in ties_cap.record().entries)

    # Verify round_backstop hits at base_k=2 (3 rounds) even when fit grows to k=10 in round 1.
    scfg2 = PathSearchParameters(round_backstop_base=0, round_backstop_per_founder=2)
    assert scfg2.round_backstop(2) == 2 and scfg2.round_backstop(10) == 8
    round_calls = [0]

    def _growing_proposals(cur_fit, *_a, **_kw):
        round_calls[0] += 1
        r = round_calls[0]
        if r == 1:
            # Grow to k=10 via a drop/merge? No, add row from pool16 and let fit return a slightly higher score.
            yield ("add", np.vstack([cur_fit.panel, pool16[10:11]]), np.full(len(cur_fit.panel) + 1, 1.0 / (len(cur_fit.panel) + 1)), None)
        else:
            yield ("add", np.vstack([cur_fit.panel, pool16[10 + r : 11 + r]]), np.full(len(cur_fit.panel) + 1, 1.0 / (len(cur_fit.panel) + 1)), None)

    monkeypatch.setattr(search, "proposals", _growing_proposals)
    # Even when fit_fixed returns a 10-row panel (round_backstop(10)=8), static base_k=2 stops at 2 rounds!
    def _inflate_fit(panel, freq, *_a, **_kw):
        pc, qc = fit.canonical(panel, freq)
        if len(pc) == 2 and round_calls[0] == 0:
            return _fit_stub(pc, qc, score=1.0)
        return _fit_stub(pool16[:10], score=100.0 + round_calls[0])

    monkeypatch.setattr(search, "fit_fixed", _inflate_fit)
    out_rb = search.search_panel(start2, pool16, prep, scfg2, reverse=False)
    assert out_rb.round_backstop is True
    assert len(out_rb.trace) == 2

    # 3. block_task_bytes aligns peak with search_peak_founders and forwards threads to search_bytes.
    samples, sites = 512, 200
    lane_t = -(-samples // LANE_WIDTH)
    prop = np.zeros((30, sites), dtype=np.int8)
    task = rounds.BlockTask(
        index=0,
        block=0,
        site_start=0,
        positions=np.arange(sites, dtype=np.int64),
        kept=np.ones(sites, dtype=bool),
        columns=np.arange(sites, dtype=np.int64),
        intervals=np.full(sites - 1, 1e-4, dtype=np.float64),
        latent=np.zeros((10, sites), dtype=np.int64),
        proposals=(prop,),
        founders=None,
        incumbent=None,
        incumbent_release=None,
        memo=None,
        keep_memo=False,
    )
    peak = search_peak_founders(30)
    assert peak == 68
    expected = (
        TASK_WORKSPACE_BASE_BYTES
        + 232 * samples * sites
        + workspace_bytes(sites, peak, threads=lane_t)
        + (4 * RELEASE_SAMPLE_BATCH + 1) * 8 * (peak + 1) * sites
        + search_bytes(samples, sites, peak, threads=lane_t)
    )
    assert rounds.block_task_bytes(task, samples) == expected
    assert rounds.block_task_bytes(task, samples, threads=16) > rounds.block_task_bytes(task, samples, threads=2)
    # Without proposals, threads still scales trajectories and matches formula.
    task_no_prop = replace(task, proposals=())
    peak_np = search_peak_founders(10)
    expected_np = (
        TASK_WORKSPACE_BASE_BYTES
        + 232 * samples * sites
        + workspace_bytes(sites, peak_np, threads=lane_t)
        + (4 * RELEASE_SAMPLE_BATCH + 1) * 8 * (peak_np + 1) * sites
    )
    assert rounds.block_task_bytes(task_no_prop, samples) == expected_np


# ---------------------------------------------------------------------------
# ACT-08: Stamp-array tie-state remapping (strict O(K^2), no quicksort)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("readonly", [False, True])
def test_act08_remap_tie_states_stamp_sort_parity(readonly: bool):
    src1 = inspect.getsource(disc_panel._remap_tie_states)
    src2 = inspect.getsource(disc_panel._remap_bin_assignments_kernel)
    assert ".sort()" not in src1 and ".sort()" not in src2
    assert "stamp" in src1 and "stamp" in src2

    rng = np.random.default_rng(44708)
    for k in (1, 2, 5, 16, 30):
        n_states = (k + 1) * (k + 2) // 2
        first, second = disc_panel._state_pairs(k)
        perm = rng.permutation(k).astype(np.int64)
        inverse = np.empty(k, dtype=np.int64)
        inverse[perm] = np.arange(k, dtype=np.int64)

        slices = []
        for m in (0, 1, 2, 15, 16, 17, min(64, n_states), n_states):
            if m <= n_states:
                arr = rng.choice(n_states, size=m, replace=False).astype(np.int32)
                slices.append(arr)
        # Reversed full range (classic bad order) plus duplicate fallback slice.
        slices.append(np.arange(n_states - 1, -1, -1, dtype=np.int32))
        if n_states >= 20:
            dup = np.concatenate([np.arange(18, dtype=np.int32), np.array([3, 3, 7], dtype=np.int32)])
            slices.append(dup)

        offsets = np.zeros(len(slices) + 1, dtype=np.int64)
        for i, sl in enumerate(slices):
            offsets[i + 1] = offsets[i] + len(sl)
        states = np.concatenate(slices) if offsets[-1] else np.empty(0, dtype=np.int32)
        seg_a = np.zeros(len(slices), dtype=np.int16)
        seg_b = np.full(len(slices), min(1, k), dtype=np.int16)

        if readonly:
            for a in (offsets, states, seg_a, seg_b):
                a.setflags(write=False)

        got = disc_panel._remap_tie_states(offsets, states, inverse, first, second, k)
        _, _, got_bin = disc_panel._remap_bin_assignments_kernel(seg_a, seg_b, offsets, states, inverse, first, second, k)

        # Reference mapping + np.sort per slice.
        n_pairs = k * (k + 1) // 2
        ref = np.empty_like(states)
        for idx, st in enumerate(states.tolist()):
            a, b = int(first[st]), int(second[st])
            a = int(inverse[a]) if a < k else k
            b = int(inverse[b]) if b < k else k
            lo, hi = (a, b) if a <= b else (b, a)
            ref[idx] = lo * k - lo * (lo - 1) // 2 + hi - lo if hi < k else (n_pairs + lo if lo < k else n_pairs + k)
        for i in range(len(slices)):
            ref[offsets[i] : offsets[i + 1]] = np.sort(ref[offsets[i] : offsets[i + 1]])

        assert_array_equal(got, ref)
        assert_array_equal(got_bin, ref)


# ---------------------------------------------------------------------------
# ACT-18: _split_soft_deserts parity, mirror symmetry & cascade scaling
# ---------------------------------------------------------------------------
def _ref_partition_soft_only(m: np.ndarray, info: np.ndarray, m_min: int, d_soft: float, info_gate: float) -> np.ndarray:
    n = len(m)
    pref = np.concatenate([[0.0], np.cumsum(info)])
    pref_rev = np.concatenate([[0.0], np.cumsum(info[::-1])])
    eps_m = disc_blocks._COORD_ULP_SNAP * max(1.0, float(m[-1] - m[0]))
    eps_i = disc_blocks._BOUNDARY_ULP_SNAP * max(1.0, 0.5 * float(pref[n] + pref_rev[n]))
    info_thresh = info_gate - eps_i

    def seg_info(lo: int, hi: int) -> float:
        return 0.5 * (float(pref[hi] - pref[lo]) + float(pref_rev[n - lo] - pref_rev[n - hi]))

    def valid_cuts(lo: int, hi: int, cuts: list[int]) -> bool:
        prev = lo
        for c in cuts:
            if c - prev < m_min or seg_info(prev, c) < info_thresh:
                return False
            prev = c
        return hi - prev >= m_min and seg_info(prev, hi) >= info_thresh

    gaps = np.diff(m)
    hit = np.flatnonzero(gaps > d_soft + eps_m)
    raw_cuts = (hit + 1).tolist()
    cut_gaps = (m[hit + 1] - m[hit]).tolist()

    out: list[tuple[int, int]] = []
    stack = [(0, n)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo < 2 * m_min:
            out.append((lo, hi))
            continue
        rem = [
            i
            for i in range(bisect_left(raw_cuts, lo + m_min), bisect_right(raw_cuts, hi - m_min))
            if seg_info(lo, raw_cuts[i]) >= info_thresh and seg_info(raw_cuts[i], hi) >= info_thresh
        ]
        chosen = None
        while rem:
            tg = max(cut_gaps[i] for i in rem)
            tier_i = [i for i in rem if cut_gaps[i] == tg or (tg - cut_gaps[i]) <= eps_m]
            tier = [raw_cuts[i] for i in tier_i]
            if valid_cuts(lo, hi, tier):
                chosen = tier
                break
            r = len(tier)
            if r >= 2 and valid_cuts(lo, hi, [tier[0], tier[-1]]):
                chosen = [tier[0], tier[-1]]
                break
            if r % 2 == 1 and valid_cuts(lo, hi, [tier[r // 2]]):
                chosen = [tier[r // 2]]
                break
            tset = set(tier_i)
            rem = [i for i in rem if i not in tset]
        if chosen is None:
            out.append((lo, hi))
        else:
            pts = [lo, *chosen, hi]
            for a, b in reversed(list(zip(pts[:-1], pts[1:], strict=True))):
                stack.append((a, b))
    return np.asarray(out, dtype=np.int64)


def test_act18_split_soft_deserts_exact_parity_mirror_and_adversarial_cascade():
    rng = np.random.default_rng(44718)
    m_min = 4
    d_soft = 0.005
    for trial in range(400):
        n = int(rng.integers(16, 90))
        # Build gaps with dense eps_m-scale ties and chaining to exercise failed-tier masking & straddling.
        base_g = np.full(n - 1, 1e-6, dtype=np.float64)
        n_soft = int(rng.integers(2, min(28, n // 2)))
        pos_s = rng.choice(n - 1, size=n_soft, replace=False)
        approx_span = max(1.0, n_soft * 0.01)
        eps_est = disc_blocks._COORD_ULP_SNAP * approx_span
        levels = 0.01 - np.arange(0, 12) * float(rng.choice([0.6, 0.9, 1.0, 1.5])) * eps_est
        base_g[pos_s] = rng.choice(levels, size=n_soft)
        # Keep total span >= 1.0 so eps_m matches scale cleanly.
        m = np.concatenate([[0.0], np.cumsum(base_g)])
        info = rng.choice([0.0, 0.5, 2.0, 6.0], size=n, p=[0.2, 0.3, 0.3, 0.2])
        info_gate = float(rng.choice([0.0, 3.0, 8.0]))
        cfg = BlockPartitionParameters(
            min_sites=m_min,
            max_sites=n * 4,
            max_total_site_factor=4,
            target_morgans=1e9,
            hard_desert_morgans=1e9,
            soft_desert_morgans=d_soft,
            min_information_nats=info_gate / 0.5 if info_gate > 0 else 0.0,
            soft_desert_info_fraction=0.5,
        )
        pos = np.arange(n, dtype=np.int64)
        disc = np.ones(n, dtype=bool)
        got = disc_blocks.partition_blocks(pos, m, info, disc, cfg)
        ref = _ref_partition_soft_only(m, info, m_min, d_soft, info_gate)
        assert_array_equal(got, ref, err_msg=f"parity mismatch on trial {trial}")

        # Exact chromosome-mirror symmetry.
        m_mir = np.ascontiguousarray(m[-1] - m[::-1], dtype=np.float64)
        got_mir = disc_blocks.partition_blocks(pos, m_mir, info[::-1].copy(), disc, cfg)
        expected_mir = np.ascontiguousarray(n - got[::-1, ::-1], dtype=np.int64)
        # Note: gaps in m_mir may differ by <= 1 ULP; partition_blocks must match mirror of reference on m_mir,
        # and when m is strictly symmetric (exact dyadic) match mirror directly.
        ref_mir = _ref_partition_soft_only(m_mir, info[::-1].copy(), m_min, d_soft, info_gate)
        assert_array_equal(got_mir, ref_mir, err_msg=f"mirror ref mismatch on trial {trial}")
        if trial < 20:
            assert got_mir.shape[1] == 2 and expected_mir[0, 0] == 0

    # Strict palindromic mirror check with exact symmetry (exact dyadic floats).
    half_g = np.array([0.0, 0.0, 0.0, 0.0, 0.03125, 0.0, 0.03125, 0.0, 0.0, 0.0, 0.0, 0.015625, 0.0, 0.0], dtype=np.float64)
    pal_g = np.concatenate([half_g, [0.0078125], half_g[::-1]])
    m_pal = np.concatenate([[0.0], np.cumsum(pal_g)])
    n_pal = len(m_pal)
    info_pal = np.ones(n_pal, dtype=np.float64)
    cfg_pal = BlockPartitionParameters(
        min_sites=4, max_sites=n_pal * 4, max_total_site_factor=4, target_morgans=1e9,
        hard_desert_morgans=1e9, soft_desert_morgans=0.004, min_information_nats=0.0,
    )
    got_pal = disc_blocks.partition_blocks(np.arange(n_pal, dtype=np.int64), m_pal, info_pal, np.ones(n_pal, dtype=bool), cfg_pal)
    got_pal_mir = disc_blocks.partition_blocks(np.arange(n_pal, dtype=np.int64), m_pal[-1] - m_pal[::-1], info_pal, np.ones(n_pal, dtype=bool), cfg_pal)
    assert_array_equal(got_pal_mir, n_pal - got_pal[::-1, ::-1])

    # AUD04-07 2-cut right-sibling cascade and 4-cut preserved-top cascade (exact parity + fast).
    m_pairs = 200
    stride = 10
    n_adv = (m_pairs + 1) * stride + 8
    g_adv = np.full(n_adv - 1, 1e-6, dtype=np.float64)
    g0 = 0.02
    eps_adv = disc_blocks._COORD_ULP_SNAP * max(1.0, m_pairs * 0.05)
    for idx in range(m_pairs):
        c_pos = (idx + 1) * stride
        gk = g0 - 1.5 * idx * eps_adv
        g_adv[c_pos - 5] = gk - 0.9 * eps_adv  # a_k (raw_cut = c_pos - 4)
        g_adv[c_pos - 3] = gk                  # b_k (raw_cut = c_pos - 2, straddles v_hi of [prev, c_pos))
        g_adv[c_pos - 1] = g0 - (2.0 * m_pairs + idx + 5) * eps_adv  # c_k
    m_adv = np.concatenate([[0.0], np.cumsum(g_adv)])
    info_adv = np.ones(n_adv, dtype=np.float64)
    cfg_adv = BlockPartitionParameters(
        min_sites=4, max_sites=n_adv * 4, max_total_site_factor=4, target_morgans=1e9,
        hard_desert_morgans=1e9, soft_desert_morgans=0.005, min_information_nats=0.0,
    )
    t0 = time.perf_counter()
    got_adv = disc_blocks.partition_blocks(np.arange(n_adv, dtype=np.int64), m_adv, info_adv, np.ones(n_adv, dtype=bool), cfg_adv)
    dt = time.perf_counter() - t0
    ref_adv = _ref_partition_soft_only(m_adv, info_adv, 4, 0.005, 0.0)
    assert_array_equal(got_adv, ref_adv)
    assert dt < 1.0, f"2-cut cascade unexpectedly slow: {dt:.3f}s"

    # 4-cut preserved-top cascade: P_k = {a_k, b_k, d_k, e_k} straddling v_lo of [c_k, L).
    m4 = 150
    stride4 = 14
    n4 = (m4 + 2) * stride4
    g4 = np.full(n4 - 1, 1e-6, dtype=np.float64)
    eps4 = disc_blocks._COORD_ULP_SNAP * max(1.0, m4 * 0.1)
    for idx in range(m4):
        c_pos = (idx + 1) * stride4
        gk = 0.02 - 1.5 * idx * eps4
        g4[c_pos - 1] = 0.02 - (2.0 * m4 + idx + 5) * eps4
        # raw_cuts: c_pos + 3 (< c_pos + 4), c_pos + 4, c_pos + 5, c_pos + 6 (span 3 < 4).
        g4[c_pos + 2] = gk
        g4[c_pos + 3] = gk
        g4[c_pos + 4] = gk
        g4[c_pos + 5] = gk - 0.9 * eps4
    m_arr4 = np.concatenate([[0.0], np.cumsum(g4)])
    info4 = np.ones(n4, dtype=np.float64)
    cfg4 = BlockPartitionParameters(
        min_sites=4, max_sites=n4 * 4, max_total_site_factor=4, target_morgans=1e9,
        hard_desert_morgans=1e9, soft_desert_morgans=0.005, min_information_nats=0.0,
    )
    t0 = time.perf_counter()
    got4 = disc_blocks.partition_blocks(np.arange(n4, dtype=np.int64), m_arr4, info4, np.ones(n4, dtype=bool), cfg4)
    dt4 = time.perf_counter() - t0
    ref4 = _ref_partition_soft_only(m_arr4, info4, 4, 0.005, 0.0)
    assert_array_equal(got4, ref4)
    assert dt4 < 1.0, f"4-cut cascade unexpectedly slow: {dt4:.3f}s"


# ---------------------------------------------------------------------------
# ACT-31: _batch_trial & _batch_snaps step caps
# ---------------------------------------------------------------------------
def test_act31_batch_trial_and_batch_snaps_step_caps():
    tol = 2.0**-10
    rng = np.random.default_rng(44731)
    panel = B.distinct_rows(rng, 66, 16)
    f0 = _fit_stub(panel)
    entries = [(100.0 - float(i), i) for i in range(64)]  # 64 distinct non-tied drops
    calls = [0]

    def _fake_fit(p, q):
        calls[0] += 1
        return _fit_stub(p, q, score=-1.0)

    got = search._batch_trial(f0, "drop", entries, 0.0, 10.0, tol, _fake_fit, lambda tr: tr.objective, set(), 0, False)
    assert got is None
    assert calls[0] == BATCH_TRIAL_MAX_STEPS == 4

    calls[0] = 0
    assert search._batch_trial(f0, "drop", entries, 0.0, 10.0, tol, _fake_fit, lambda tr: tr.objective, set(), 0, False, max_steps=2) is None
    assert calls[0] == 2

    # _batch_snaps caps selection calls to BATCH_SNAPS_MAX_STEPS per call.
    p1 = np.zeros((1, 64), dtype=np.int64)
    q1 = np.array([1.0], dtype=np.float64)
    props = [(100.0 - float(s), 0, s) for s in range(64)]
    ws = SimpleNamespace(state=lambda *_a, **_kw: {"log_likelihood": 0.0})
    sel_calls = [0]

    def _bad_sel(*_a):
        sel_calls[0] += 1
        return -10.0

    counter = [0]
    assert fit._batch_snaps(p1, q1, props, 100.0, 0.0, tol, ws, _bad_sel, calls=counter) is None
    assert sel_calls[0] == BATCH_SNAPS_MAX_STEPS == 4
    assert counter[0] == BATCH_SNAPS_MAX_STEPS

    # _context_snaps caps total _batch_snaps selection calls across all outer iterations to BATCH_SNAPS_MAX_CALLS.
    n_sites = 48
    p_ctx = np.zeros((1, n_sites), dtype=np.int64)
    ctx = objective.ContextFounders(np.ones((1, n_sites), dtype=np.int64))
    batch_sel_calls = [0]

    class _SnapWS:
        def state(self, trial, _freq, level):
            from haplotype_reconstruction.science.shared.copying_model import EXACT
            if level == EXACT:
                # Distinct positive gains across sites so every iteration has many untied proposals.
                return {"data_conditional_flip_gains": np.arange(n_sites, 0, -1, dtype=np.float64)[None, :]}
            return {"log_likelihood": float(trial.sum())}

    def _sel(trial, _freq, _ll):
        # Single-bit flips gain +2 (accepted); multi-bit batch snaps gain +0 (rejected, forcing halving).
        diff = int(trial.sum())
        return float(diff) * 2.0

    # Track calls originating from _batch_snaps via a thin spy on _batch_snaps.
    orig_bs = fit._batch_snaps

    def _spy_bs(p, f, pr, top, val, t, w, s, *, max_trials=BATCH_SNAPS_MAX_STEPS, calls=None):
        def _reject_sel(*_a):
            batch_sel_calls[0] += 1
            return val  # rise 0 < top -> reject every batch trial

        return orig_bs(p, f, pr, top, val, t, w, _reject_sel, max_trials=max_trials, calls=calls)

    old_bs = fit._batch_snaps
    old_rf = fit.refit_frequencies
    fit._batch_snaps = _spy_bs
    fit.refit_frequencies = lambda p, f, s, *_a, **_kw: (f, s, _sel(p, f, s), 0)
    try:
        fit._context_snaps(
            p_ctx, np.array([1.0]), 0.0, _SnapWS(), ctx, _sel,
            PathSearchParameters(update_backstop_base=64, update_backstop_per_founder=0, update_backstop_per_site=0),
            reverse=False,
        )
    finally:
        fit._batch_snaps = old_bs
        fit.refit_frequencies = old_rf
    assert batch_sel_calls[0] == BATCH_SNAPS_MAX_CALLS


# ---------------------------------------------------------------------------
# ACT-32: double_removal_merges exact parity & TieCounter stats
# ---------------------------------------------------------------------------
def _ref_double_removal_merges(panel, merges, bounds, tolerance, ties, *, reverse):
    if len(panel) < 2 or not merges:
        return set()
    panel = np.asarray(panel)
    consensus = np.asarray([o[2] for _, _, o in merges], dtype=np.int64)
    pairs = np.asarray([o[:2] for _, _, o in merges], dtype=np.int64)
    order = {(int(i), int(j)): m for m, (i, j) in enumerate(pairs)}
    rows = search._binary_hamming_distances(panel, panel)
    np.fill_diagonal(rows, np.iinfo(np.int64).max)
    distance = search._binary_hamming_distances(consensus, panel)

    def rep(members):
        members = sorted(set(members))
        if len(members) == 1:
            return members[0]
        content = [(merges[m][0].tobytes(), merges[m][1].tobytes()) for m in members]
        cls = tie_classes(
            [bounds[m] for m in members],
            tolerance,
            content=content,
            descending=True,
            motion=DECISION_MOTION,
            reverse=fixed_policy("selection.search.merge_representative", tolerance, reverse=reverse).reverse,
        )
        if ties is not None:
            ties.add("ls.rank.merge_representative", cls)
        return members[int(cls.order[0])]

    chosen = set()
    for k in range(len(panel)):
        nearest = [order[(min(k, int(n)), max(k, int(n)))] for n in np.flatnonzero(rows[k] == rows[k].min()) if (min(k, int(n)), max(k, int(n))) in order]
        if nearest:
            chosen.add(rep(nearest))
        valid = (pairs[:, 0] != k) & (pairs[:, 1] != k)
        if valid.any():
            minimum = distance[valid, k].min()
            chosen.add(rep(np.flatnonzero(valid & (distance[:, k] == minimum)).tolist()))
    return chosen


def test_act32_double_removal_merges_exact_parity_and_tie_counter():
    rng = np.random.default_rng(44732)
    tol = 2.0**-10
    for trial in range(120):
        k = int(rng.integers(2, 10))
        length = int(rng.integers(4, 14))
        if trial % 4 == 0 and k <= length:
            # Symmetric one-hot panel where all merges (i, j) have identical consensus all-zeros.
            panel = np.eye(k, length, dtype=np.int64)
            freq = np.full(k, 1.0 / k, dtype=np.float64)
        else:
            panel = fit.canonical(B.distinct_rows(rng, k, length))[0]
            k = len(panel)
            if k < 2:
                continue
            freq = rng.choice([0.1, 0.2, 0.3], size=k).astype(np.float64)
            freq /= freq.sum()
        merges = []
        for i in range(k):
            for j in range(i + 1, k):
                cons = np.minimum(panel[i], panel[j]) if trial % 4 == 0 else ((panel[i] + panel[j]) // 2)
                mp = np.vstack([np.delete(panel, (i, j), axis=0), cons[None, :]])
                mf = np.concatenate([np.delete(freq, (i, j)), [freq[i] + freq[j]]])
                mp_c, mf_c = fit.canonical(mp, mf)
                merges.append((mp_c, mf_c, (i, j, cons)))
        mode = trial % 5
        if mode == 0:
            bounds = np.full(len(merges), -5.0) + rng.choice([0.0, 0.5 * tol, tol, 2.0 * tol], size=len(merges))
        elif mode == 1:
            # Wide chain spanning > WIDE_CLASS_QUANTA * tol.
            bounds = -np.arange(len(merges), dtype=np.float64) * (0.8 * tol)
            rng.shuffle(bounds)
        elif mode == 2:
            # Non-finite values mixed with finite ties.
            bounds = rng.choice([-np.inf, -10.0, -10.0 - 0.5 * tol, 0.0, np.inf], size=len(merges))
        elif mode == 3:
            # Exact boundary-guard gaps near tol.
            bounds = np.full(len(merges), 0.0) - rng.integers(0, 6, size=len(merges)) * tol
        else:
            bounds = rng.normal(0.0, 5.0 * tol, size=len(merges))
        for rev in (False, True):
            t_got, t_ref = TieCounter(), TieCounter()
            got = search.double_removal_merges(panel, merges, bounds, tol, t_got, reverse=rev)
            ref = _ref_double_removal_merges(panel, merges, bounds, tol, t_ref, reverse=rev)
            assert got == ref, f"mismatch trial={trial} rev={rev}"
            assert t_got.record() == t_ref.record(), f"TieCounter mismatch trial={trial} rev={rev}"
            assert search.double_removal_merges(panel, merges, bounds, tol, None, reverse=rev) == ref

    # NaN in a multi-member group raises ValueError even when ties is None.
    p3 = np.eye(3, 4, dtype=np.int64)
    m3 = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        c = np.zeros(4, dtype=np.int64)
        mp, mf = fit.canonical(np.vstack([np.delete(p3, (i, j), axis=0), c[None, :]]), np.array([1.0 / 3.0, 2.0 / 3.0]))
        m3.append((mp, mf, (i, j, c)))
    with pytest.raises(ValueError, match="NaN"):
        search.double_removal_merges(p3, m3, np.array([1.0, 0.0, np.nan]), tol, None, reverse=False)
    with pytest.raises(ValueError, match="positive"):
        search.double_removal_merges(p3, m3, np.array([1.0, 0.0, 0.0]), 0.0, None, reverse=False)


# ---------------------------------------------------------------------------
# ACT-33 & T2-45: fit_panels dense rank bottom-up DAG & omissions
# ---------------------------------------------------------------------------
def test_act33_and_t245_fit_panels_ranked_dag_and_omissions(monkeypatch):
    n, length = 4, 24
    gl = np.full((n, length, 3), 1.0 / 3.0)
    obs = np.ones((n, length), dtype=bool)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=1e-4)

    # Diamond DAG where root_lo (K=4) is ALSO a collapse target of root_hi (K=5); root_lo's initial key must NOT
    # leak into root_hi's family because root_lo collapses further rather than ending as a leaf.
    base = np.eye(6, length, dtype=np.int64)
    leaf_a = np.ascontiguousarray(base[:2])
    leaf_b = np.ascontiguousarray(base[1:3])
    mid_k4 = np.ascontiguousarray(base[:4])
    root_k5_a = np.ascontiguousarray(base[:5])
    root_k5_b = np.ascontiguousarray(np.vstack([base[:4], base[5:6]]))
    z_f = np.zeros(n, dtype=np.float64)
    z_i = np.zeros(n, dtype=np.int64)

    def _fit_rec(mat, nll=1.0):
        # Distinct assignments array per record so fit_panels' per-k id(fit[1]) canon_cache treats them distinctly.
        return (mat.copy(), np.zeros((n, 2), dtype=np.int64), z_f, z_i, 1, float(nll))

    def _fake_families(_ws, group, _it, with_initial=False):
        out = []
        for mat in group:
            init = _fit_rec(mat, 10.0)
            k = len(mat)
            if k == 5:
                dup = np.vstack([mid_k4, mid_k4[0:1]])
                fam = (_fit_rec(dup, 5.0),)
            elif k == 4:
                d1 = np.vstack([leaf_a, leaf_a[0:1], leaf_a[0:1]])
                d2 = np.vstack([leaf_b, leaf_b[0:1], leaf_b[0:1]])
                fam = (_fit_rec(d1, 3.0), _fit_rec(d2, 3.0))
            else:
                fam = (_fit_rec(mat, 1.0),)
            out.append((init, fam) if with_initial else fam)
        return out

    monkeypatch.setattr(fk_fit, "fit_families", _fake_families)
    om: list[dict] = []
    _sync, _refit, families = fk_fit.fit_panels(ws, [root_k5_a, root_k5_b, mid_k4], 5, with_families=True, omissions=om)
    assert om == []
    ka = disc_panel.panel_key(root_k5_a)
    kb = disc_panel.panel_key(root_k5_b)
    km = disc_panel.panel_key(mid_k4)
    la = disc_panel.panel_key(leaf_a)
    lb = disc_panel.panel_key(leaf_b)
    assert families[0] == tuple(sorted({ka, la, lb}))
    assert families[1] == tuple(sorted({kb, la, lb}))
    assert families[2] == tuple(sorted({km, la, lb}))
    assert km not in families[0]

    # T2-45: depth omission.
    rng = np.random.default_rng(44745)
    chain_rows = B.distinct_rows(rng, 10, length)
    monkeypatch.setattr(fk_fit, "FIT_PANELS_MIN_COLLAPSE_DEPTH", 1)
    monkeypatch.setattr(fk_fit, "FIT_PANELS_COLLAPSE_BASE", 64)

    def _chain_families(_ws, group, _it, with_initial=False):
        out = []
        for mat in group:
            init = _fit_rec(mat, 1.0)
            if len(mat) > 1:
                dup = np.vstack([mat[:-1], mat[0:1]])
                fam = (_fit_rec(dup, 1.0),)
            else:
                fam = (_fit_rec(mat, 1.0),)
            out.append((init, fam) if with_initial else fam)
        return out

    monkeypatch.setattr(fk_fit, "fit_families", _chain_families)
    # K=2 -> max_collapse_depth = max(1, 2) = 2; wait K=5 -> bit_length=3, chain drops 1/step so depth 3 drops K=1.
    om_depth: list[dict] = []
    fk_fit.fit_panels(ws, [chain_rows[:5]], 5, omissions=om_depth)
    assert any(o["kind"] == "backstop" and o["cause"] == "fit_panels_collapse_depth" and o["count"] == 1 for o in om_depth)

    # T2-45: symmetric_orbit_cap trim + ranked truncation + budget exhaustion omissions.
    monkeypatch.setattr(fk_fit, "FIT_PANELS_MIN_COLLAPSE_DEPTH", 4)
    monkeypatch.setattr(fk_fit, "FIT_PANELS_COLLAPSE_BASE", 2)
    monkeypatch.setattr(fk_fit, "FIT_PANELS_COLLAPSE_FACTOR", 1)
    targets = [B.distinct_rows(rng, 3, length) for _ in range(5)]

    def _wide_families(_ws, group, _it, with_initial=False):
        out = []
        for mat in group:
            init = _fit_rec(mat, 10.0)
            if len(mat) == 4:
                # 3 tied targets at nll=1.0 (orbit cap trims to <= 2) + 2 strictly worse targets at nll=50.0.
                fam = tuple(
                    _fit_rec(np.vstack([t, t[0:1]]), 1.0 if i < 3 else 50.0)
                    for i, t in enumerate(targets)
                )
            else:
                # Each admitted K=3 collapses once more to K=2, hitting remaining <= 0 budget.
                fam = (_fit_rec(np.vstack([mat[:2], mat[0:1]]), 0.5),)
            out.append((init, fam) if with_initial else fam)
        return out

    monkeypatch.setattr(fk_fit, "fit_families", _wide_families)
    om_cap: list[dict] = []
    fk_fit.fit_panels(ws, [chain_rows[:4]], 5, omissions=om_cap)
    causes = {o["cause"] for o in om_cap}
    assert "fit_panels_collapse_ranked_truncation" in causes
    ranked_om = [o for o in om_cap if o["cause"] == "fit_panels_collapse_ranked_truncation"][0]
    assert ranked_om["count"] == 2
    assert "fit_panels_collapse_tie_class_at_budget" in causes or "fit_panels_collapse_budget" in causes


# ---------------------------------------------------------------------------
# T2-41: budget_bound propagation & no next_block_key stamp when truncated
# ---------------------------------------------------------------------------
def test_t241_budget_bound_and_next_block_key_on_truncation(monkeypatch):
    rng = np.random.default_rng(44741)
    length = 12
    orig = B.distinct_rows(rng, 2, length)
    gl = np.full((10, length, 3), 1.0 / 3.0)
    obs = np.ones((10, length), dtype=bool)

    def _install_fast_bank(mp):
        def _fake_fit(_ws, starts, _it, with_families=True, omissions=None):
            sols = [_sol_stub(st, 10, float(len(st))) for st in starts]
            return sols, [], [(s.key,) for s in sols]

        mp.setattr(bank, "fit_panels", _fake_fit)
        mp.setattr(bank, "score_solutions", lambda _ws, sols, _act: [SimpleNamespace(solution=s, log_score=-float(s.k)) for s in sols])
        mp.setattr(bank, "deduplicate", lambda sols, reverse=False: list({s.key: s for s in sols}.values()))
        mp.setattr(bank, "release_alleles", lambda *_a, **_kw: (None, None, np.full((len(_a[1]), length), -1, dtype=np.int8)))
        mp.setattr(bank, "solution_tie_mask", lambda s: np.zeros((s.k, length), dtype=bool))

    _install_fast_bank(monkeypatch)

    # 1. complete_proposals hits bank_cap with 0 completion/alt overflow -> emits ls.bank.rows.overflow & budget_bound=True.
    many_rows = B.distinct_rows(rng, BANK_MAX_ROWS_FLOOR + 15, length)
    props_rows = tuple(many_rows[i : i + 1] for i in range(len(many_rows)))
    ties_r = TieCounter()
    _s, _st, sum_r = bank._bank_search(
        gl, obs, orig, props_rows, DiscoveryParameters(), CandidateBankParameters(round_backstop_base=-10),
        ties=ties_r, reverse=False, bin_reset=1e-4, intervals=np.full(length - 1, 0.001), unknown_mass=0.01,
    )
    assert sum_r.budget_bound is True
    by_kind = {e.kind: e for e in ties_r.record().entries}
    assert by_kind["ls.bank.rows.overflow"].inside_tie >= 1
    assert by_kind["ls.bank.completion.overflow"].inside_tie == 0

    # 2. complete_proposals hits alt_cap (tied donor completions) -> budget_bound=True & ls.bank.completion.overflow.
    monkeypatch.setattr(bank, "BANK_COMPLETION_ROW_FACTOR", 1)  # alt_cap = 2 for k0=2
    prop_tied = np.array(
        [
            [-1, -1, -1, 0, 0, 0],
            [-1, -1, -1, 1, 0, 0],
            [-1, -1, -1, 0, 1, 0],
        ],
        dtype=np.int64,
    )
    orig_t2 = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=np.int64)
    ties_a = TieCounter()
    _s, _st, sum_a = bank._bank_search(
        gl[:, :6, :], obs[:, :6], orig_t2, (prop_tied,), DiscoveryParameters(),
        CandidateBankParameters(round_backstop_base=-10, completion_variant_cap=64),
        ties=ties_a, reverse=False, bin_reset=1e-4, intervals=np.full(5, 0.001), unknown_mass=0.01,
    )
    assert sum_a.budget_bound is True
    by_kind_a = {e.kind: e for e in ties_a.record().entries}
    assert by_kind_a["ls.bank.completion.overflow"].inside_tie >= 1
    monkeypatch.setattr(bank, "BANK_COMPLETION_ROW_FACTOR", 4)

    # 3. candidate_bank with len(alternatives) > BANK_TIE_SET_CAP sets summary.budget_bound=True even when _bank_search didn't.
    alts = tuple(B.distinct_rows(rng, 2, length) for _ in range(BANK_TIE_SET_CAP + 3))
    fake_sum = BankSummary(bank_rows=2, fitted_starts=1, scored=1, selected_k=2, rounds=0, budget_bound=False)
    monkeypatch.setattr(
        bank, "_bank_search",
        lambda *_a, **_kw: ((SimpleNamespace(haplotypes=orig),), ((orig.astype(np.int8), orig),), fake_sum),
    )
    ties_alt = TieCounter()
    _, _, out_sum = bank.candidate_bank(
        gl, obs, orig, (orig,), DiscoveryParameters(), CandidateBankParameters(),
        alternatives=alts, ties=ties_alt, reverse=False, bin_reset=1e-4, unknown_mass=0.01,
    )
    assert out_sum is not None and out_sum.budget_bound is True
    assert any(e.kind == "ls.bank.alternatives.overflow" and e.inside_tie >= 1 for e in ties_alt.record().entries)

    # 4. select_block with proposal_panels=() and truncated alternatives does NOT stamp next_block_key.
    alt_pool = bank._unique_binary_rows(B.distinct_rows(rng, 40, length))
    alts_10 = tuple(alt_pool[i * 4 : (i + 1) * 4] for i in range(10))  # 40 distinct rows > bank_cap=32 for k_ref=2
    # Pick lexicographically smallest rows from alt_pool so grown is guaranteed subset of the 32-row kept bank.
    grown = fit.canonical(np.vstack([orig, alt_pool[:3]]))[0]
    inc = _outcome_stub(orig, score=-100.0)
    task = rounds.BlockTask(
        index=0,
        block=0,
        site_start=0,
        positions=np.arange(length, dtype=np.int64),
        kept=np.ones(length, dtype=bool),
        columns=np.arange(length, dtype=np.int64),
        intervals=np.full(length - 1, 0.001, dtype=np.float64),
        latent=orig,
        proposals=(),
        founders=orig.astype(np.int8),
        incumbent=inc,
        incumbent_release=None,
        memo=None,
        keep_memo=False,
        alternatives=alts_10,
    )
    monkeypatch.setattr(rounds, "_searched_starts", lambda *_a, **_kw: [orig])
    monkeypatch.setattr(rounds, "search_panel", lambda *_a, **_kw: _outcome_stub(grown, score=10.0, converged=True))
    monkeypatch.setattr(rounds, "selection_objective", lambda f, *_a, **_kw: f.objective)
    res = rounds.select_block(task, gl, obs, (SelectionParameters(), DiscoveryParameters(), 2.0, 0.01), reverse=False)
    assert res.summary.bank is None
    assert rounds._extract_block_key(res.outcome.input_key) is None
    # Control: without truncation (only alts_10[:2], 8 rows <= 32), next_block_key IS stamped.
    res_ok = rounds.select_block(
        replace(task, alternatives=alts_10[:2]),
        gl,
        obs,
        (SelectionParameters(), DiscoveryParameters(), 2.0, 0.01),
        reverse=False,
    )
    assert res_ok.summary.bank is None
    assert rounds._extract_block_key(res_ok.outcome.input_key) is not None


# ---------------------------------------------------------------------------
# T2-42: _cap_bank_sources preserves ascending len(p) under reverse
# ---------------------------------------------------------------------------
def test_t242_bank_sources_cap_preserves_ascending_k_under_reverse():
    rng = np.random.default_rng(44742)
    head = np.array([[0, 0, 0, 0, 0, 0]], dtype=np.int64)
    seen2: set[bytes] = set()
    k2: list[np.ndarray] = []
    while len(k2) < 100:
        p = fit.canonical(rng.integers(0, 2, size=(2, 6), dtype=np.int64))[0]
        if len(p) == 2 and p.tobytes() not in seen2:
            seen2.add(p.tobytes())
            k2.append(p)
    seen3: set[bytes] = set()
    k3: list[np.ndarray] = []
    while len(k3) < 100:
        p = fit.canonical(rng.integers(0, 2, size=(3, 6), dtype=np.int64))[0]
        if len(p) == 3 and p.tobytes() not in seen3:
            seen3.add(p.tobytes())
            k3.append(p)
    sources = (head, *k3, *k2)  # deliberately interleaved/unsorted
    fwd, cap_f = bank._cap_bank_sources(sources, BANK_MAX_SOURCES, reverse=False)
    rev, cap_r = bank._cap_bank_sources(sources, BANK_MAX_SOURCES, reverse=True)
    assert cap_f is True and cap_r is True
    assert len(fwd) == BANK_MAX_SOURCES == 128 and len(rev) == BANK_MAX_SOURCES == 128
    assert_array_equal(fwd[0], head)
    assert_array_equal(rev[0], head)
    assert sum(len(p) == 2 for p in fwd[1:]) == 100 and sum(len(p) == 3 for p in fwd[1:]) == 27
    assert sum(len(p) == 2 for p in rev[1:]) == 100 and sum(len(p) == 3 for p in rev[1:]) == 27

    # Exact smallest-27 vs largest-27 K=3 content-byte slices inside the straddling K=3 bucket.
    k3_sorted = sorted(bank._unique_binary_rows(p).astype(np.int8).tobytes() for p in k3)
    fwd_k3 = sorted(bank._unique_binary_rows(p).astype(np.int8).tobytes() for p in fwd[1:] if len(p) == 3)
    rev_k3 = sorted(bank._unique_binary_rows(p).astype(np.int8).tobytes() for p in rev[1:] if len(p) == 3)
    assert fwd_k3 == k3_sorted[:27]
    assert rev_k3 == k3_sorted[-27:]

    # 0/1-swap preserves {K=2: 100, K=3: 27} and on a K=1 straddling bucket pairs exactly with reverse=True.
    sources_sw = tuple(fit.canonical(1 - p)[0] for p in sources)
    sw_fwd, _ = bank._cap_bank_sources(sources_sw, BANK_MAX_SOURCES, reverse=False)
    assert sum(len(p) == 2 for p in sw_fwd[1:]) == 100 and sum(len(p) == 3 for p in sw_fwd[1:]) == 27
    k1 = [np.array([[(i >> b) & 1 for b in range(5, -1, -1)]], dtype=np.int64) for i in range(40)]
    s1 = (head, *k1)
    r1_rev, c1_r = bank._cap_bank_sources(s1, 16, reverse=True)
    r1_sw, c1_s = bank._cap_bank_sources(tuple(1 - p for p in s1), 16, reverse=False)
    assert c1_r is True and c1_s is True
    assert {(1 - p).astype(np.int8).tobytes() for p in r1_rev[1:]} == {p.astype(np.int8).tobytes() for p in r1_sw[1:]}


# ---------------------------------------------------------------------------
# T2-43: _block_round_input_key bumped to selection-block-v2 with caps/backstop
# ---------------------------------------------------------------------------
def test_t243_block_round_input_key_v2_binds_caps_and_backstop(monkeypatch):
    assert "selection-block-v2" in inspect.getsource(rounds._block_round_input_key)
    panel = np.array([[0, 0, 1, 1], [1, 1, 0, 0]], dtype=np.int64)
    gl = np.full((4, 4, 3), 1.0 / 3.0)
    obs = np.ones((4, 4), dtype=bool)
    prep = B.prepared(gl, obs, np.full(3, 0.001))
    inc_fit = _fit_stub(panel)
    task = rounds.BlockTask(
        index=0, block=0, site_start=0, positions=np.arange(4, dtype=np.int64),
        kept=np.ones(4, dtype=bool), columns=np.arange(4, dtype=np.int64),
        intervals=np.full(3, 0.001, dtype=np.float64), latent=panel, proposals=(),
        founders=None, incumbent=None, incumbent_release=None, memo=None, keep_memo=False,
    )
    settings = (SelectionParameters(), DiscoveryParameters(), 2.0, 0.01)
    base_key = rounds._block_round_input_key(task, prep, settings, None, inc_fit, None, False)

    for attr, val in (
        ("BATCH_START_ROUND", 3),
        ("SEARCH_INPUT_KEY_VERSION", "selection-search-v99"),
        ("BANK_MAX_SOURCES", 64),
        ("BATCH_TRIAL_MAX_STEPS", 8),
        ("BATCH_SNAPS_MAX_CALLS", 16),
        ("BANK_FIT_K_FACTOR", 3),
        ("MERGE_EXACT_CODES_PER_ROUND", 64),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(rounds, attr, val)
            assert rounds._block_round_input_key(task, prep, settings, None, inc_fit, None, False) != base_key

    # Formula change on round_backstop with identical dataclass field values invalidates the key.
    with monkeypatch.context() as mp:
        mp.setattr(PathSearchParameters, "round_backstop", lambda self, k: self.round_backstop_base + self.round_backstop_per_founder * int(k))
        assert rounds._block_round_input_key(task, prep, settings, None, inc_fit, None, False) != base_key


# ---------------------------------------------------------------------------
# T2-46: seen_scored_keys prevents LRU eviction recharge
# ---------------------------------------------------------------------------
def test_t246_seen_scored_keys_prevents_lru_eviction_recharge(monkeypatch):
    rng = np.random.default_rng(44746)
    n, length = 4, 10
    gl = np.full((n, length, 3), 1.0 / 3.0)
    obs = np.ones((n, length), dtype=bool)
    cfg = DiscoveryParameters(search=SearchParameters(exact_score_backstop_base=2, exact_score_backstop_per_founder=0))
    state = disc_search.SearchState(gl, obs, cfg, bin_reset=1e-4, reverse=False)
    # Force immediate eviction after 1 entry.
    state.score_cache = disc_search._BoundedLRUCache(1, 1 << 20, disc_search._panel_score_bytes)

    rows = B.distinct_rows(rng, 4, length)
    sol_a = _sol_stub(rows[:1], n, 5.0, state.workspace)
    sol_b = _sol_stub(rows[1:2], n, 4.0, state.workspace)
    score_calls: list[bytes] = []

    def _fake_score(_sws, novel, _act):
        out = []
        for s in novel:
            score_calls.append(s.key)
            out.append(PanelScore(s, -10.0, 0.0, 0.0, -10.0))
        return out

    monkeypatch.setattr(disc_search, "score_solutions", _fake_score)
    state.archive.beams[1] = [sol_a]
    state.archive.beam_classes[1] = [0]
    state.refresh(1)
    assert state.exact_scores == 1

    # Score B (evicts A from 1-entry LRU).
    state.archive.beams[1] = [sol_b]
    state.archive.beam_classes[1] = [0]
    state.refresh(1)
    assert state.exact_scores == 2 and sol_a.key not in state.score_cache

    # Re-request A (evicted, cache miss, but already in seen_scored_keys): recomputed without charging or omitting!
    state.archive.beams[1] = [sol_a]
    state.archive.beam_classes[1] = [0]
    state.refresh(1)
    assert state.exact_scores == 2
    assert state.omissions == []
    assert score_calls == [sol_a.key, sol_b.key, sol_a.key]

    # Snapshot/restore preserves seen_scored_keys (and legacy snapshot without it seeds from score_cache).
    snap = state.snapshot()
    state2 = disc_search.SearchState(gl, obs, cfg, bin_reset=1e-4, reverse=False)
    state2.restore(snap)
    assert state2.seen_scored_keys == state.seen_scored_keys
    assert state2.seen_scored_keys is not state.seen_scored_keys

    snap["state"].pop("seen_scored_keys")
    state3 = disc_search.SearchState(gl, obs, cfg, bin_reset=1e-4, reverse=False)
    state3.restore(snap)
    assert state3.seen_scored_keys == {disc_shadows._score_key_digest(k) for k in state.score_cache}

    # merge_dropout_shadows: evicted panel already in seen_scored_keys is not re-charged against exact_added/budget.
    sws = ScoreWorkspace(gl, obs, np.full(length - 1, 1e-4), 0.01)
    parent = _sol_stub(rows[:2], n, 5.0, state.workspace)
    child_0 = _sol_stub(rows[0:1], n, 3.0, state.workspace)
    child_1 = _sol_stub(rows[1:2], n, 3.0, state.workspace)
    sc_parent = PanelScore(parent, -20.0, 0.0, 0.0, -20.0)
    tiny_cache = disc_search._BoundedLRUCache(1, 1 << 20, disc_search._panel_score_bytes)
    seen = {disc_shadows._score_key_digest(child_0.key), disc_shadows._score_key_digest(child_1.key)}
    monkeypatch.setattr(disc_shadows, "shadow_drop_candidates", lambda h, *_a, **_kw: (0, 1) if len(h) == 2 else ())
    monkeypatch.setattr(disc_shadows, "fit_panels", lambda _ws, _st, _it, omissions=None: ((), (child_0, child_1)))
    monkeypatch.setattr(disc_shadows, "score_solutions", lambda _sws, novel, _act: [PanelScore(s, -5.0, 0.0, 0.0, -5.0) for s in novel])
    om_sh: list[dict] = []
    _merged, added_exact, _, changed = disc_shadows.merge_dropout_shadows(
        (sc_parent,), likelihood=gl, observed=obs, active=np.ones(n, dtype=bool),
        workspace=state.workspace, score_workspace=sws, score_cache=tiny_cache,
        max_iterations=3, quantum=state.quanta.nll, content=lambda s: s.key,
        reverse=False, exact_budget=1, omissions=om_sh, seen_scored_keys=seen,
    )
    assert changed is True and added_exact == 0 and om_sh == []


# ---------------------------------------------------------------------------
# T2-47: Legacy checkpoint searched trim uses reverse_conventions + overflow
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rev", [False, True])
def test_t247_legacy_checkpoint_searched_trim_reverse_and_overflow(monkeypatch, rev: bool):
    rng = np.random.default_rng(44747)
    length = 8
    starts = B.distinct_rows(rng, 20, length)
    searched = [starts[i : i + 1] for i in range(20)]
    done_outcomes = [_outcome_stub(searched[i], score=-float(i)) for i in range(4)]
    gl = np.full((4, length, 3), 1.0 / 3.0)
    obs = np.ones((4, length), dtype=bool)
    task = rounds.BlockTask(
        index=0, block=0, site_start=0, positions=np.arange(length, dtype=np.int64),
        kept=np.ones(length, dtype=bool), columns=np.arange(length, dtype=np.int64),
        intervals=np.full(length - 1, 0.001, dtype=np.float64), latent=searched[0], proposals=(),
        founders=None, incumbent=None, incumbent_release=None, memo=None, keep_memo=False,
    )
    frame_data = dict(
        ties=TieCounter(),
        starts=searched,
        bank=starts,
        bank_summary=None,
        memo=search.LikelihoodMemo(),
        searched=list(searched),
        outcomes=tuple(done_outcomes),
    )

    class _StubProgress:
        def take(self, name: str):
            return frame_data if name == "block" else None

        def frame(self, _name: str, _state):
            return nullcontext()

        def boundary(self, _name: str, _state) -> bool:
            return False

    ran_keys: list[bytes] = []

    def _spy_search(st, *_a, **_kw):
        ran_keys.append(st.tobytes())
        return _outcome_stub(st, score=-10.0)

    monkeypatch.setattr(rounds, "search_panel", _spy_search)
    res = rounds.select_block(
        task, gl, obs, (SelectionParameters(), DiscoveryParameters(), 2.0, 0.01),
        reverse=rev, progress=_StubProgress(),
    )
    room = SEARCH_MAX_STARTS - len(done_outcomes)  # 12
    expected_tail = searched[4:][-room:] if rev else searched[4:][:room]
    assert ran_keys == [s.tobytes() for s in expected_tail]
    entries = {e.kind: e for e in res.summary.tie_events.entries}
    assert entries["ls.start.set.overflow"].inside_tie == 1

    # When done_count >= SEARCH_MAX_STARTS: overflow noted iff len(searched) > done_count.
    for done_n, expect_ov in ((18, True), (20, False)):
        frame_done = dict(
            ties=TieCounter(),
            starts=searched,
            bank=starts,
            bank_summary=None,
            memo=search.LikelihoodMemo(),
            searched=list(searched),
            outcomes=tuple(_outcome_stub(searched[i], score=-float(i)) for i in range(done_n)),
        )

        class _Prog:
            def take(self, name: str, _d=frame_done):
                return _d if name == "block" else None

            def frame(self, _name: str, _state):
                return nullcontext()

            def boundary(self, _name: str, _state) -> bool:
                return False

        ran_keys.clear()
        r_d = rounds.select_block(
            task, gl, obs, (SelectionParameters(), DiscoveryParameters(), 2.0, 0.01),
            reverse=rev, progress=_Prog(),
        )
        assert ran_keys == []
        has_ov = any(e.kind == "ls.start.set.overflow" and e.inside_tie > 0 for e in r_d.summary.tie_events.entries)
        assert has_ov is expect_ov


# ---------------------------------------------------------------------------
# ADV47-06-01..06: adversarial review regression tests
# ---------------------------------------------------------------------------
def test_adv47_06_01_split_soft_deserts_propagates_check_gap():
    length = 1000
    positions = np.arange(length, dtype=np.int64)
    e = disc_blocks._COORD_ULP_SNAP
    base = 0.05
    m = np.zeros(length, dtype=np.float64)
    for idx, step in (
        (50, base - 10.0 * e),
        (99, base + 12.0 * e),
        (100, base + 12.0 * e),
        (751, base + 8.5 * e),
        (752, base + 8.5 * e),
        (800, base + 9.2 * e),
        (801, base + 10.0 * e),
        (850, base - 10.0 * e),
    ):
        m[idx:] += step
    info = np.ones(length, dtype=np.float64)
    disc = np.ones(length, dtype=bool)
    cfg = BlockPartitionParameters(
        target_morgans=10.0,
        min_sites=50,
        max_sites=10000,
        min_information_nats=0.0,
        soft_desert_morgans=0.01,
        hard_desert_morgans=1.0,
        soft_desert_info_fraction=0.0,
        tail_merge_span_factor=0.0,
    )
    got = disc_blocks.partition_blocks(positions, m, info, disc, cfg)
    expected = [(0, 50), (50, 100), (100, 752), (752, 850), (850, 1000)]
    assert [tuple(int(v) for v in row) for row in got] == expected
    ref = _ref_partition_soft_only(m, info, 50, 0.01, 0.0)
    assert_array_equal(got, ref)
    # Mirror-reversed coordinates also match the exact reference.
    m_mir = np.ascontiguousarray(m[-1] - m[::-1], dtype=np.float64)
    assert_array_equal(
        disc_blocks.partition_blocks(positions, m_mir, info, disc, cfg),
        _ref_partition_soft_only(m_mir, info, 50, 0.01, 0.0),
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_adv47_06_02_bank_search_trimmed_fallback_preserves_release(monkeypatch, reverse: bool):
    n, length = 6, 10
    p0 = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
    p1 = np.array([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]], dtype=np.int64)
    e0 = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.int64)
    e_new = np.array([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=np.int64)
    gl = np.full((n, length, 3), 1.0 / 3.0)
    obs = np.ones((n, length), dtype=bool)

    def _run_with_cache(cache_bytes: int):
        seen_trim_marker: list[bytes] = []

        def _make_sol(rows: np.ndarray, nll: float, tag: int) -> disc_panel.FixedKSolution:
            asgn = np.full((n, 2), tag, dtype=np.int64)
            return disc_panel.canonical_solution(
                (np.ascontiguousarray(rows, dtype=np.int64), asgn, np.zeros(n), np.zeros(n, dtype=np.int64), 1, nll),
                None,
                BlockQuanta.floors(),
            )

        sol_e0 = _make_sol(e0, 1.0, 0)
        sol_p1 = _make_sol(p1, 5.0, 1)
        sol_new = _make_sol(e_new, 10.0, 0)
        k_p0 = disc_panel.panel_key(p0)

        def _fake_fit(_ws, starts, _it, with_families=True, omissions=None):
            sync, fams = [], []
            for st in starts:
                if disc_panel.panel_key(st) == k_p0:
                    sync.extend((sol_e0, sol_p1))
                    fams.append((sol_e0.key, sol_p1.key))
                else:
                    sync.append(sol_new)
                    fams.append((sol_new.key,))
            return sync, [], fams

        def _fake_tie_mask(sol):
            assert hasattr(sol, "assignments")
            seen_trim_marker.append(sol.key)
            return np.full((sol.k, length), bool(sol.assignments[0, 0] == 1), dtype=bool)

        def _fake_release(_ll, haps, asgn, *_a, **_kw):
            fill = 1 if int(asgn[0, 0]) == 1 else 0
            return None, None, np.full(haps.shape, fill, dtype=np.int8)

        with monkeypatch.context() as mp:
            mp.setattr(bank, "_FULL_SOLUTION_CACHE_BYTES", cache_bytes)
            mp.setattr(bank, "fit_panels", _fake_fit)
            mp.setattr(
                bank,
                "score_solutions",
                lambda _ws, sols, _act: [SimpleNamespace(solution=s, log_score=-float(s.nll)) for s in sols],
            )
            mp.setattr(bank, "deduplicate", lambda sols, reverse=False: list({s.key: s for s in sols}.values()))
            mp.setattr(bank, "solution_tie_mask", _fake_tie_mask)
            mp.setattr(bank, "release_alleles", _fake_release)
            return bank._bank_search(
                gl,
                obs,
                p0,
                (p1,),
                DiscoveryParameters(),
                CandidateBankParameters(score_backstop_base=2, score_backstop_per_founder=0, round_backstop_base=-10),
                reverse=reverse,
                bin_reset=1e-4,
                intervals=np.full(length - 1, 0.001),
                unknown_mass=0.01,
            )

    ref_sel, ref_starts, ref_sum = _run_with_cache(1 << 30)
    got_sel, got_starts, got_sum = _run_with_cache(0)
    assert got_sum == ref_sum
    assert [s.key for s in got_sel] == [s.key for s in ref_sel]
    assert len(got_starts) == len(ref_starts) == 2
    for (gc, glat), (rc, rlat) in zip(got_starts, ref_starts, strict=True):
        assert_array_equal(gc, rc)
        assert_array_equal(glat, rlat)


def test_adv47_06_03_matching_sensitivities_nonfinite_and_negative_guard():
    for bad in (-np.inf, np.nan):
        c1 = np.array([[1.0, 10.0], [10.0, bad]], dtype=np.float64)
        c1_ref = np.array([[1.0, 10.0], [10.0, np.inf]], dtype=np.float64)
        g1 = objective._matching_sensitivities(c1)
        r1 = objective._matching_sensitivities(c1_ref)
        for arr_g, arr_r in zip(g1, r1, strict=True):
            assert_allclose(arr_g, arr_r, rtol=1e-9, atol=1e-10)
        assert_allclose(g1[1][1, 0], 9.0, rtol=1e-9, atol=1e-10)

        c2 = np.array([[1.0], [bad]], dtype=np.float64)
        c2_ref = np.array([[1.0], [np.inf]], dtype=np.float64)
        g2 = objective._matching_sensitivities(c2)
        r2 = objective._matching_sensitivities(c2_ref)
        for arr_g, arr_r in zip(g2, r2, strict=True):
            assert_allclose(arr_g, arr_r, rtol=1e-9, atol=1e-10)
        assert np.isposinf(g2[3][0]) and g2[3][1] == 0.0

    # Tiny negative rounding is permitted and clamped; genuinely negative finite costs are rejected.
    tiny = np.array([[0.0, -1e-12]], dtype=np.float64)
    assert_allclose(objective._matching_costs(tiny)[0], [0.0, 0.0], rtol=1e-9, atol=1e-10)
    neg = np.array([[-1.0, -10.0], [-1.0, -1.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="non-negative"):
        objective._matching_costs(neg)
    with pytest.raises(ValueError, match="non-negative"):
        objective._matching_sensitivities(neg)


def test_adv47_06_04_05_06_reads_read_loss_and_cap_add_inf_ties(monkeypatch):
    from haplotype_reconstruction.science.shared import read_loss, reads

    # ADV47-06-04: negative row indices in _correlation_curves must not collapse to slice(-k, 0).
    rng = np.random.default_rng(44764)
    depth = rng.integers(0, 12, size=(5, 40), dtype=np.int32)
    pos = np.arange(40, dtype=np.int64) * 50
    lags = (50, 150)
    for neg_rows, pos_rows in (([-1], [4]), ([-2, -1], [3, 4]), ([-3, -2], [2, 3])):
        got = reads._correlation_curves(depth, pos, lags, rows=np.array(neg_rows))
        ref = reads._correlation_curves(depth, pos, lags, rows=np.array(pos_rows))
        assert got.shape == ref.shape
        assert_allclose(got, ref, rtol=1e-9, atol=1e-10, equal_nan=True)

    # ADV47-06-05: _anchored_shape counts all 3 concurrent gap-length buffers in _shape_row.
    d_rl = rng.poisson(6.0, size=(6, 120)).astype(np.float64)
    gaps = np.full(119, 10.0, dtype=np.float64)
    gaps[50:] = 100.0
    edges = np.array([0.0, 50.0, 500.0])
    grid = np.array([20.0, 80.0, 200.0])
    bins = len(edges) - 1
    n_unique = len(np.unique(gaps))
    per_row = (bins + n_unique + 3 * len(gaps) + 1) * 8
    max_batch = [0]

    def _track_map(fn, items):
        seq = list(items)
        max_batch[0] = max(max_batch[0], len(seq))
        return [fn(x) for x in seq]

    with monkeypatch.context() as mp:
        mp.setattr(read_loss, "_SHAPE_SCRATCH_BYTES", 2 * per_row - 1)
        got_rl = read_loss._anchored_shape(d_rl, range(6), gaps, edges, grid, 0.1, _track_map)
    ref_rl = read_loss._anchored_shape(d_rl, range(6), gaps, edges, grid, 0.1, map)
    assert max_batch[0] == 1
    assert got_rl is not None and ref_rl is not None
    assert_allclose(got_rl, ref_rl, rtol=1e-9, atol=1e-10)

    # ADV47-06-06: _cap_add_batch_entries keeps exact +inf and -inf tie classes intact.
    assert search._cap_add_batch_entries([(np.inf, "a"), (np.inf, "b"), (np.inf, "c")], 2, 1e-3) == []
    assert search._cap_add_batch_entries([(np.inf, "a"), (np.inf, "b"), (1.0, "c")], 2, 1e-3) == [
        (np.inf, "a"),
        (np.inf, "b"),
    ]
    assert search._cap_add_batch_entries([(-np.inf, "a"), (-np.inf, "b"), (-np.inf, "c")], 2, 1e-3) == []
    assert search._cap_add_batch_entries(
        [(1.0, "a"), (1.0, "b"), (-np.inf, "c"), (-np.inf, "d"), (-np.inf, "e")], 4, 1e-3
    ) == [(1.0, "a"), (1.0, "b")]
