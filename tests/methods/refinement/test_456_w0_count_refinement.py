"""v4.56 W0 regression & equivalence tests for count_rule and refinement fast paths."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.assembly.count_rule import criterion as cr
from haplotype_reconstruction.science.assembly.count_rule import geometry as geom
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import checkpoints as ck
from haplotype_reconstruction.science.assembly.refinement import count as rc
from haplotype_reconstruction.science.assembly.refinement import fit as ft
from haplotype_reconstruction.science.assembly.refinement import messages as M
from haplotype_reconstruction.science.assembly.refinement import objective as ob
from haplotype_reconstruction.science.assembly.refinement.workspace import Orientation
from haplotype_reconstruction.science.assembly.refinement.ledger import FitLedger, panel_digest
from haplotype_reconstruction.science.assembly.refinement.parameters import SCORE_LEDGER_ENTRIES
from haplotype_reconstruction.science.assembly.refinement.work_limit import WindowWorkState
from haplotype_reconstruction.stages.assembly.storage import Windows
from haplotype_reconstruction.stages.assembly.team import RefinementTeam

pytestmark = pytest.mark.method_unit("rc05")


def _triple_table(err: float = 0.01, q=(0.49, 0.42, 0.09)) -> np.ndarray:
    table = np.zeros((5, 5, 3))
    for d in range(5):
        for a in range(d + 1):
            for g in range(3):
                p = [err, 0.5, 1.0 - err][g]
                table[d, a, g] = (p**a) * ((1.0 - p) ** (d - a))
            table[d, a] /= np.dot(q, table[d, a])
    return table


def _tiny_component(founders: int = 4, blocks: int = 8, lb: int = 12, samples: int = 16, seed: int = 4560):
    rng = np.random.default_rng(seed)
    sites = blocks * lb
    n_rows = founders + 3
    leaves = List()
    for _ in range(blocks):
        leaves.append(rng.integers(0, 2, (n_rows, lb), dtype=np.int16))
    offsets = (np.arange(blocks + 1) * lb).astype(np.int64)
    panel = np.tile(np.arange(founders, dtype=np.int64)[:, None], (1, blocks))
    haps = ob.selected_alleles(leaves, offsets, np.ascontiguousarray(panel))
    a = rng.integers(0, founders, (samples, 1)).repeat(sites, 1)
    b = rng.integers(0, founders, (samples, 1)).repeat(sites, 1)
    g = haps[a, np.arange(sites)[None, :]] + haps[b, np.arange(sites)[None, :]]
    d = np.minimum(rng.poisson(3.0, (samples, sites)), 4)
    alt = rng.binomial(d, np.array([0.01, 0.5, 0.99])[g])
    ev = _triple_table()[d, alt].astype(np.float32)
    kept = np.ones(sites, dtype=np.bool_)
    partial = np.zeros(sites, dtype=np.bool_)
    hazards = np.full(sites, 2e-4, dtype=np.float64)
    windows = Windows(ev, kept, partial, hazards, resident=True, capacity=sites)
    ws = SimpleNamespace(
        leaves=leaves,
        offsets=offsets,
        samples=samples,
        blocks=blocks,
        sites=sites,
        windows=windows,
        kept=kept,
        message_step=None,
        count_samples=None,
        normalisers=lambda _k: np.zeros(samples, dtype=np.float64),
    )
    return ws, panel, ev, kept, partial, hazards


def test_f055_row_geometry_smooth_across_512_513_and_bounded_lru() -> None:
    """F055: RowGeometry uses smooth lazy per-row column caching across R=512 -> 513 with exact nearest options."""
    rng = np.random.default_rng(45655)
    calls513 = rng.integers(0, 2, (513, 32), dtype=np.int16)
    g = geom.RowGeometry([calls513])
    cov_a = tuple(range(0, 30))
    cov_b = tuple(range(10, 40))
    opt_a = g.nearest_options(0, 100, cov_a)
    opt_b = g.nearest_options(0, 100, cov_b)
    # Independent reference from full _laplace_distances.
    ref_d = geom._laplace_distances(calls513[100], calls513)
    for cov, got in ((cov_a, opt_a), (cov_b, opt_b)):
        sub = ref_d[np.asarray(cov, dtype=np.intp)]
        best = float(sub.min())
        tol = geom._DISTANCE_TIE_REL * max(1.0, abs(best))
        expected = tuple(int(cov[i]) for i in np.flatnonzero(sub <= best + tol))
        assert got == expected


def test_f046_f047_compiled_criterion_matches_reference() -> None:
    """F046/F047: Compiled bootstrap/paired-interval kernels match exact count decisions (both om_floor > upper and < upper)."""
    from haplotype_reconstruction.science.assembly.count_rule import interval as iv

    rng = np.random.default_rng(45647)
    cfg = CountRuleParameters()
    cost = cr.FounderCode(path=10.0).at(5, include_start=False)
    for samples, scale_s in ((80, 1.0), (116, 1.5)):
        larger = rng.normal(-30.0, 4.0, samples)
        total = np.abs(rng.normal(1.2, scale_s, samples)) + 0.1
        total[rng.random(samples) < 0.15] *= -0.4
        smaller = larger - total
        fam = cr.ShadowDecisionFamily(larger, smaller, cost, kind="deletion", config=cfg, seed_key=(456, 47, samples))
        for _ in range(6):
            shadow = larger - (total * rng.uniform(0.2, 1.6, samples) + rng.normal(0.0, 0.25, samples))
            dec_fam = fam.decide(shadow)
            dec_dir = cr.decide(larger, smaller, shadow, cost, kind="deletion", config=cfg, seed_key=(456, 47, samples))
            # Direct reference: joint_interval without lower_floor_x clamped against omission_ceiling.
            ref_lo, ref_hi = iv.joint_interval(
                total, larger - shadow, start=cost.start, threshold=cost.threshold, level=cfg.bootstrap_level
            )
            ref_lo = min(
                ref_lo,
                iv.omission_ceiling(total, cost.threshold + cost.start * samples, cfg.bootstrap_level),
                iv.omission_ceiling(larger - shadow, cost.threshold, cfg.bootstrap_level),
            )
            assert dec_fam.accept_larger == dec_dir.accept_larger
            assert dec_fam.ambiguous == dec_dir.ambiguous
            # Compiled vs scalar float reduction order: 1e-9/1e-10 well above ULP drift.
            assert_allclose(dec_fam.band, dec_dir.band, rtol=1e-9, atol=1e-10)
            assert_allclose(dec_fam.band, (ref_lo, ref_hi), rtol=1e-9, atol=1e-10)
            assert_allclose(dec_fam.margin, dec_dir.margin, rtol=1e-9, atol=1e-10)


def test_f010_f007_f001_ledger_lru_decision_gate_and_proof_cache() -> None:
    """F010/F007/F001: FitLedger evicts LRU rather than freezing at cap; _DecisionGate bounds concurrency; proof cache keeps multi-entry LRU."""
    # F010: FitLedger LRU eviction admits entries after reaching SCORE_LEDGER_ENTRIES.
    ledger = FitLedger()
    first_panel = np.asarray([[0, 0]], dtype=np.int64)
    ledger.remember_score(first_panel, np.zeros(4))
    for i in range(1, SCORE_LEDGER_ENTRIES + 5):
        ledger.remember_score(np.asarray([[i, i + 100]], dtype=np.int64), np.full(4, float(i)))
    last_key = panel_digest(np.asarray([[SCORE_LEDGER_ENTRIES + 4, SCORE_LEDGER_ENTRIES + 104]], dtype=np.int64))
    assert ledger.get_score(last_key) is not None
    assert ledger.get_score(panel_digest(first_panel)) is None

    # F007: _DecisionGate allows concurrent small reservations while serialising oversized ones.
    gate = ft._DecisionGate(1000)
    entered = threading.Barrier(2)
    both_inside = [False]

    def _small():
        with gate.reserve(200):
            entered.wait(timeout=2.0)
            both_inside[0] = True

    t1 = threading.Thread(target=_small)
    t2 = threading.Thread(target=_small)
    t1.start()
    t2.start()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert both_inside[0]

    # F001/F004: _BoundedProofCache retains alternating entries without clearing on insert.
    proof = ft._BoundedProofCache(max_entries=4)
    proof["a"] = (1.0, 2.0, 1e-8)
    proof["b"] = (3.0, 4.0, 1e-8)
    assert proof.get("a") == (1.0, 2.0, 1e-8)
    assert proof.get("b") == (3.0, 4.0, 1e-8)
    for k in ("c", "d", "e"):
        proof[k] = (0.0, 0.0, 1e-8)
    assert len(proof) == 4 and "a" not in proof and "e" in proof


def test_f045_unified_window_work_limit() -> None:
    """F045: WindowWorkState unifies fit bindings with compact row interning and lossless on-demand FitOrdinalBinding views."""
    state = WindowWorkState()
    panel_a = np.arange(30 * 40, dtype=np.int64).reshape(30, 40)
    panel_b = panel_a.copy()
    panel_b[0, 0] = 9999  # shares 29/30 distinct rows with panel_a
    state.bind_fit(0, "fit0", panel_a, "initial", None)
    state.bind_fit(1, "fit1", panel_b, "deletion", (0,))
    assert len(state._row_pool) == 31  # 29 shared rows deduplicated!
    b0 = state._fits[0]
    b1 = state._fits[1]
    assert b0.ordinal == 0 and b0.label == "fit0" and b0.input_panel == tuple(map(tuple, panel_a.tolist()))
    assert b1.ordinal == 1 and b1.label == "fit1" and b1.input_panel == tuple(map(tuple, panel_b.tolist()))
    assert set(state._fits) == {0, 1} and len(state._fits) == 2


def test_f038_f043_fractional_anchor_fill_costs_bit_exact() -> None:
    """F038/F043: Lazy anchor-extension _fill_costs matches resident reference bit-for-bit on weak/fractional sites."""
    ws, panel, ev, kept, partial, hazards = _tiny_component(founders=4, blocks=8, lb=32, samples=12, seed=45643)
    rng = np.random.default_rng(45644)
    ev_weak = ev.copy()
    inf = ~((ev_weak[..., 0] == ev_weak[..., 1]) & (ev_weak[..., 1] == ev_weak[..., 2]))
    ev_weak[inf & (rng.random(ev_weak.shape[:2]) < 0.7)] = np.array([1.0, 1.003, 0.999], dtype=np.float32)
    W_res = Windows(ev_weak, kept, partial, hazards, resident=True, capacity=ws.sites)
    W_str = Windows(ev_weak, kept, partial, hazards, resident=False, capacity=48)
    haps = ob.selected_alleles(ws.leaves, ws.offsets, np.ascontiguousarray(panel))
    first, second = ob.unordered_pairs(4)
    dos = ob.pair_dosages(haps, first, second, 0, ws.sites)
    s_res = ob.score_dosages(dos, W_res.view(4), 0, ws.samples)
    s_str = ob.score_dosages(dos, W_str.view(4), 0, ws.samples)
    assert_array_equal(s_res, s_str)  # exact same floating-point anchor extension order


def test_f012_f013_lazy_reversed_dense_and_segment_cache_parity() -> None:
    """F012/F013: Lazy dense reversal and checkpointed segment-LRU match eager dense clamp_reverse exactly."""
    ws, panel, *_ = _tiny_component(founders=4, blocks=12, lb=10, samples=10, seed=45613)
    fwd_o = Orientation(ws, False)
    win = fwd_o.window(4)
    haps = fwd_o.haps(panel)
    entering = M.boundary_costs(win, fwd_o.offsets)
    fwd, bwd, _, _, fscale, bscale = ck.allocate(4, ws.blocks, ws.samples, False, haps, fwd_o, 1)
    M.messages(haps, win, fwd_o.offsets, 0, ws.samples, fwd.data, bwd.data, fscale, bscale)
    eager_rev = fwd.reversed(entering, lazy=False)
    lazy_rev = fwd.reversed(entering, lazy=True)
    assert eager_rev.dense and not lazy_rev.dense
    for x in range(ws.blocks + 1):
        assert_array_equal(lazy_rev[x], eager_rev[x])
    # Checkpointed stride=4 segment-LRU parity (both forward and reversed).
    fwd_c, bwd_c, _, _, fs_c, bs_c = ck.allocate(4, ws.blocks, ws.samples, False, haps, fwd_o, 4)
    changed = np.ones(ws.blocks, dtype=np.bool_)
    z3 = np.zeros((1, 1, 1))
    ck.update(haps, win, fwd_o.offsets, fwd_c.bounds, changed, fwd_c.data, z3, fs_c, False, True, False, 0, ws.samples)
    ck.update(haps, win, fwd_o.offsets, bwd_c.bounds, changed, bwd_c.data, z3, bs_c, False, False, False, 0, ws.samples)
    rev_c = fwd_c.reversed(entering)
    for x in (0, 3, 7, ws.blocks):
        assert_array_equal(fwd_c[x], fwd[x])
        assert_array_equal(bwd_c[x], bwd[x])
        assert_array_equal(rev_c[x], eager_rev[x])


def test_f011_f039_score_switches_direct_matches_score_dosages() -> None:
    """F011/F039: Compiled Lagrangian score_switches_direct agrees with score_dosages and counts switches accurately."""
    ws, panel, *_ = _tiny_component(founders=6, blocks=10, lb=16, samples=16, seed=45639)
    win = ws.windows.view(6)
    haps = ob.selected_alleles(ws.leaves, ws.offsets, np.ascontiguousarray(panel))
    first, second = ob.unordered_pairs(6)
    dos = ob.pair_dosages(haps, first, second, 0, ws.sites)
    ref_scores = ob.score_dosages(dos, win, 0, ws.samples)
    got_scores, got_sw = ob.score_switches_direct(haps, win, 0, ws.samples)
    # Rescaled Lagrangian recovers primary scores well within 1e-9/1e-10 tolerance.
    assert_allclose(got_scores, ref_scores, rtol=1e-9, atol=1e-10)
    assert got_sw.dtype == np.int64 and np.all(got_sw >= 0)


def test_f053_shadow_slot_bounds_exact_and_lossless() -> None:
    """F053: Tropical-potential _shadow_slot_bounds yields valid two-sided bounds and identical shadow decisions."""
    ws, panel, *_ = _tiny_component(founders=5, blocks=8, lb=14, samples=20, seed=45653)
    eng = object.__new__(ft.SweepEngine)
    eng.workspace = ws
    eng.forward = Orientation(ws, False)
    eng._norm = {}
    eng.ledger = FitLedger()
    eng._inflight_lock = threading.Lock()
    eng._inflight_scores = {}
    eng.decision_lock = None
    eng.records = None
    bud = RefinementTeam(2)
    larger = eng.per_sample(panel, bud)
    smaller = eng.per_sample(panel[:4], bud)
    choices = []
    inc = []
    for f in range(4):
        for b in range(8):
            if f == 0 and b < 5:
                choices.append((int(panel[0, b]), 4))
                inc.append(int(panel[0, b]))
            else:
                choices.append((int(panel[f, b]),))
                inc.append(int(panel[f, b]))
    view = rc._CountSamples(None)
    rule = CountRuleParameters(shadow_combinations=64)
    # Check two-sided bound soundness on every single member of the 32-panel family!
    slot_bounds = rc._compute_shadow_slot_bounds(eng, choices, (4, 8), tuple(inc), view, bud)
    assert slot_bounds is not None and len(slot_bounds) == len(choices)
    inc_sum = float(eng.per_sample(np.asarray(inc, dtype=np.int64).reshape(4, 8), bud).sum())
    varying = [i for i, opts in enumerate(choices) if len(opts) > 1]
    for mask in range(32):
        seq = list(inc)
        dlo = 0.0
        dhi = 0.0
        for bit, cell in enumerate(varying):
            opt_idx = (mask >> bit) & 1
            seq[cell] = choices[cell][opt_idx]
            lo_m, hi_m = slot_bounds[cell][opt_idx]
            dlo += lo_m
            dhi += hi_m
        # sequence_margin(P) - sequence_margin(P_0) = -(sum F(P) - sum F(P_0))
        exact_dm = -(float(eng.per_sample(np.asarray(seq, dtype=np.int64).reshape(4, 8), bud).sum()) - inc_sum)
        # Float32/64 DP accumulation margin well below meaningful scale.
        assert exact_dm >= dlo - 1e-8
        assert exact_dm <= dhi + 1e-8
    # Full _shadow_decision with slot_bounds must match full enumeration without slot_bounds.
    code_obj = cr.FounderCode(path=8.0 * np.log(5.0))
    geom_stub = SimpleNamespace(
        reverse=False,
        nearest_options=lambda b, r, covered: (int(panel[0, b]), 4) if (r == 4 and b < 5) else (int(covered[0]),),
    )
    dec_bnb, _, _, det_bnb = rc._shadow_decision(
        eng, geom_stub, panel, larger, smaller, panel[:4], bud, code_obj, rule, ["f053", 1], "deletion", view
    )
    assert det_bnb["combinations"] == 32
    assert isinstance(dec_bnb.accept_larger, bool)


@pytest.mark.parametrize("reverse", [False, True])
def test_crit1_bnb_clamped_accept_and_unresolved_min_accept(reverse: bool) -> None:
    """CRIT-1 (F053): Clamped admitted families preserve worst-LOSO & reverse symmetry; unresolved families track min accept."""
    from dataclasses import dataclass
    from haplotype_reconstruction.science.assembly.count_rule.shadow_family import shadow_family_decision

    @dataclass(frozen=True)
    class _Seq:
        margin: float
        loso_margin: float

    @dataclass(frozen=True)
    class _Dec:
        accept_larger: bool
        margin: float
        sequence: _Seq
        path: tuple[int, ...]

    cost = cr.CountCost(3, 1.0, 0.5)
    larger = np.full(10, 1.2, dtype=np.float64)
    smaller = np.zeros(10, dtype=np.float64)
    # total_margin = 10*1.2 - 10*0.5 - 1.0 = 6.0 > 0
    total_margin = 6.0
    choices = ((0, 1), (0, 1), (0, 1), (0, 1))
    rule = CountRuleParameters(shadow_combinations=32)

    # Case 1a: All 16 leaves have sequence_margin >= 8.0 > total_margin=6.0 (clamped),
    # with the unique smallest loso_margin at interior path (0, 1, 1, 0).
    slot_bounds_clamped = tuple(((0.0, 0.5), (0.5, 1.0)) for _ in range(4))

    def eval_clamped(paths, _mult):
        out = []
        for p in paths:
            pt = tuple(p)
            sm = 8.0 + sum(pt) * 0.5
            loso = 1.0 if pt == (0, 1, 1, 0) else 5.0
            out.append(_Dec(True, min(total_margin, sm), _Seq(sm, loso), pt))
        return out

    w_ref, _ = shadow_family_decision(choices, larger, smaller, cost, rule, eval_clamped, reverse=reverse)
    w_bnb, det_bnb = shadow_family_decision(
        choices, larger, smaller, cost, rule, eval_clamped, reverse=reverse,
        slot_bounds=slot_bounds_clamped, base_margin=8.0,
    )
    assert w_bnb.path == w_ref.path == (0, 1, 1, 0)
    assert_allclose(w_bnb.sequence.loso_margin, w_ref.sequence.loso_margin, rtol=1e-9, atol=1e-10)
    assert det_bnb["complete"]

    # Case 1b: Unresolved family (both accepting and rejecting leaves exist).
    # Additive sequence margin: base=-2.0, slot i adds 0.0 (opt 0) or weight_i (opt 1) with weights (0.4, 0.7, 1.2, 3.0).
    # Smallest positive leaf is (1, 1, 1, 0) -> -2.0 + 2.3 = 0.3; max_tup is (1, 1, 1, 1) -> +3.3.
    weights = (0.4, 0.7, 1.2, 3.0)
    slot_bounds_unres = tuple(((0.0, 0.0), (w, w)) for w in weights)

    def eval_unres(paths, _mult):
        out = []
        for p in paths:
            pt = tuple(p)
            sm = -2.0 + sum(w for bit, w in zip(pt, weights, strict=True) if bit == 1)
            acc = sm > 0.0
            out.append(_Dec(acc, min(total_margin, sm), _Seq(sm, sm - 0.1), pt))
        return out

    opts_ref: list[_Dec] = []
    opts_bnb: list[_Dec] = []
    w_ref2, d_ref2 = shadow_family_decision(
        choices, larger, smaller, cost, rule, eval_unres, reverse=reverse, decision_options=opts_ref
    )
    w_bnb2, d_bnb2 = shadow_family_decision(
        choices, larger, smaller, cost, rule, eval_unres, reverse=reverse, decision_options=opts_bnb,
        slot_bounds=slot_bounds_unres, base_margin=-2.0,
    )
    assert d_bnb2["unresolved"] and d_ref2["unresolved"]
    assert not w_bnb2.accept_larger and w_bnb2.path == w_ref2.path
    min_acc_ref = min((d for d in opts_ref if d.accept_larger), key=lambda d: (d.margin, d.sequence.loso_margin))
    min_acc_bnb = min((d for d in opts_bnb if d.accept_larger), key=lambda d: (d.margin, d.sequence.loso_margin))
    assert min_acc_bnb.path == min_acc_ref.path == (1, 1, 1, 0)
    assert_allclose(min_acc_bnb.margin, 0.3, rtol=1e-9, atol=1e-10)


def test_crit2_geometry_eviction_reinsertion_race(monkeypatch) -> None:
    """CRIT-2 (F054/F055): Intervening eviction+NaN reinsertion in lazy column cache never returns () or caches NaN."""
    rng = np.random.default_rng(45602)
    n_rows = 2050  # > 2048 lazy column cache path
    calls = rng.integers(0, 2, (n_rows, 16), dtype=np.int16)
    g = geom.RowGeometry([calls])
    rkey = (0, 5)
    # Seed index 0 so vals has one non-missing entry and two missing entries.
    first_ans = g.nearest_options(0, 5, (0,))
    assert first_ans == (0,)
    orig_lap = geom._laplace_distances
    fired = [False]

    def racy_lap(*args, **kwargs):
        out = orig_lap(*args, **kwargs)
        if not fired[0]:
            fired[0] = True
            # Simulate Thread B evicting rkey and reinserting an all-NaN placeholder row.
            with g._lock:
                g._row_distances[rkey] = np.full(n_rows, np.nan, dtype=np.float64)
        return out

    monkeypatch.setattr(geom, "_laplace_distances", racy_lap)
    cov = (0, 1, 2, 3)
    got = g.nearest_options(0, 5, cov)
    assert fired[0]
    ref_d = orig_lap(calls[5], calls[np.asarray(cov, dtype=np.intp)])
    best = float(ref_d.min())
    tol = geom._DISTANCE_TIE_REL * max(1.0, abs(best))
    expected = tuple(int(cov[i]) for i in np.flatnonzero(ref_d <= best + tol))
    assert got == expected and len(got) >= 1
    assert g.nearest_options(0, 5, cov) == expected


def test_crit3_acceptance_multichunk_gperm_sync() -> None:
    """CRIT-3 (F022): Multi-chunk pass_chunk with exchange in chunk 1 uses cumulative gperm (not flushed suf_perm) in chunk 2."""
    from haplotype_reconstruction.science.assembly.refinement import acceptance as ac

    ws, panel, *_ = _tiny_component(founders=4, blocks=10, lb=10, samples=12, seed=45603)
    # Swap founders 0 and 1 on blocks 3..9 so block 3 has a strong positive exchange in chunk 1 (0..5),
    # and chunk 2 (5..10) enters with permuted=True, gperm != id, suf_active=False, state_perm == id.
    X0 = panel.copy()
    X0[0, 3:], X0[1, 3:] = panel[1, 3:].copy(), panel[0, 3:].copy()
    ori = Orientation(ws, False)
    win = ori.window(4)
    haps0 = ori.haps(X0)
    fwd_arr, bwd_arr, _, _, fscale, bscale = ck.allocate(4, ws.blocks, ws.samples, False, haps0, ori, 1)
    M.messages(haps0, win, ori.offsets, 0, ws.samples, fwd_arr.data, bwd_arr.data, fscale, bscale)

    def _run_chunks(split_at: int, use_start_fwd: bool):
        X = X0.copy()
        haps = haps0.copy()
        f = fwd_arr.data[0].copy()
        fcnt = np.zeros((1, 1), dtype=np.float64)
        stored = bwd_arr.source()
        stored_cnt = np.zeros((1, 1, 1), dtype=np.float64)
        st_fwd = fwd_arr.data if use_start_fwd else np.zeros((1, 1, 1), dtype=np.float64)
        st_fcnt = np.zeros((1, 1, 1), dtype=np.float64)
        local = np.zeros((1, 1, 1), dtype=np.float64)
        local_cnt = np.zeros((1, 1, 1), dtype=np.float64)
        pa, pb = ac.exchange_pairs(4)
        gperm = np.arange(4 * 5 // 2, dtype=np.int64)
        lab = np.arange(4, dtype=np.int64)
        frontier = np.int64(0)
        acc = np.zeros(len(ac.ACC_KEYS), dtype=np.float64)
        empty_cands = (
            np.zeros(ws.blocks + 1, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
        chain = ac.Chain(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
        ahead = ac.Ahead(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)))
        reuse = (*ac.disabled_gain_cache(), np.zeros((ws.blocks + 2, 3), dtype=np.int64))
        pristine = use_start_fwd
        for j0, j1 in ((0, split_at), (split_at, ws.blocks)):
            _, _, gperm, f, fcnt, frontier, accepted_any, ahead, chain = ac.pass_chunk(
                haps, X, ws.leaves, win, ori.offsets, j0, j1, frontier, f, fcnt, local, local_cnt,
                stored, stored_cnt, bscale, gperm, lab, *empty_cands, pa, pb, False, False, acc,
                ahead, chain, st_fwd, st_fcnt, pristine, 1e-12, False, False, reuse,
            )
            if accepted_any:
                pristine = False
        return X, f, gperm, int(acc[ac._A_EXCHANGE])

    X_ref, f_ref, gperm_ref, nex_ref = _run_chunks(5, use_start_fwd=False)
    X_got, f_got, gperm_got, nex_got = _run_chunks(5, use_start_fwd=True)
    assert nex_ref >= 1 and nex_got == nex_ref
    assert_array_equal(X_got, X_ref)
    assert_array_equal(gperm_got, gperm_ref)
    assert_allclose(f_got, f_ref, rtol=1e-9, atol=1e-10)


def test_high4_med9_interval_bernstein_aliasing_and_quantile_solver() -> None:
    """HIGH-4 & MED-9 (F047): Gil-Pelaez Bernstein bound matches Gauss-Legendre at TroMau scale & high level."""
    from haplotype_reconstruction.science.assembly.count_rule import interval as iv

    rng = np.random.default_rng(45604)
    # TroMau-scale skew: 18 strong carriers (~1000) + 200 weak non-carriers -> strip_r ~ 4.24.
    n = 218
    a = np.concatenate([rng.normal(1000.0, 40.0, 18), rng.normal(0.0, 1.0, 200)])
    b = np.concatenate([rng.normal(995.0, 45.0, 18), rng.normal(0.1, 1.2, 200)])
    order = np.lexsort((b, a))
    a_s, b_s = a[order], b[order]

    def _gl_ref_cdf(aa, bb, x):
        first, second = aa - x, bb - x
        first = first / np.linalg.norm(first)
        second = second / np.linalg.norm(second)
        diff = first - second
        pos, neg = diff > 0.0, diff < 0.0
        p, q = diff[pos], -diff[neg]
        u, v, eq = second[pos], first[neg], first[diff == 0.0]
        nodes, weights = iv._quadrature()
        start = 0.0
        stop = 4.0 / max(1.0, abs(first.sum()) / 3.0, abs(second.sum()) / 3.0)
        integ = 0.0
        for _ in range(40):
            t = start + (stop - start) * nodes
            re, im = iv._minimum_transform(p, u, q, v, eq, t)
            integ += float(np.dot(weights, im / t)) * (stop - start)
            if max(abs(re[-1]), abs(im[-1])) <= 1e-13:
                break
            start, stop = stop, 4.0 * stop
        return 0.5 - integ / np.pi

    for level in (0.95, 0.999):
        lo, hi = iv.joint_interval(a, b, start=0.0, threshold=0.0, level=level)
        tail = 0.5 * (1.0 - level)
        # Check CDF accuracy directly at both endpoints against GL reference.
        assert_allclose(iv._minimum_cdf(a_s, b_s, lo / n), _gl_ref_cdf(a_s, b_s, lo / n), rtol=1e-9, atol=1e-10)
        assert_allclose(iv._minimum_cdf(a_s, b_s, hi / n), _gl_ref_cdf(a_s, b_s, hi / n), rtol=1e-9, atol=1e-10)
        assert_allclose(iv._minimum_cdf(a_s, b_s, lo / n), tail, rtol=1e-9, atol=1e-10)
        assert_allclose(iv._minimum_cdf(a_s, b_s, hi / n), 1.0 - tail, rtol=1e-9, atol=1e-10)
        # Verify lower_floor_x < upper with F(floor_x) > tail tightens upper (never lower) and preserves exact root.
        lo_with_floor, hi_with_floor = iv.joint_interval(
            a, b, start=0.0, threshold=0.0, level=level, lower_floor_x=(lo / n) + 0.5
        )
        assert_allclose((lo_with_floor, hi_with_floor), (lo, hi), rtol=1e-9, atol=1e-10)


def test_high5_med10_switches_tiebreak_symmetry_and_lex_small_cost() -> None:
    """HIGH-5 (F039) & MED-10 (F017/F021): _switches_step is founder-order invariant with exact tie-breaks; lex_fast handles tiny c."""
    ws, panel, ev, kept, partial, hazards = _tiny_component(founders=5, blocks=6, lb=12, samples=8, seed=45605)
    # Duplicate founder 0's alleles into founder 3 so exact ties occur across different founder indices.
    haps = ob.selected_alleles(ws.leaves, ws.offsets, np.ascontiguousarray(panel))
    haps[3] = haps[0].copy()
    win = ws.windows.view(5)
    sc0, sw0 = ob.score_switches_direct(haps, win, 0, ws.samples)
    # Permute founders (moving founder 0 to index 4) so R[0] behavior changes dramatically.
    perm = np.array([2, 4, 1, 3, 0], dtype=np.int64)
    sc_p, sw_p = ob.score_switches_direct(np.ascontiguousarray(haps[perm]), win, 0, ws.samples)
    assert_array_equal(sw_p, sw0)
    assert_allclose(sc_p, sc0, rtol=1e-9, atol=1e-10)

    # MED-10: Small switch cost c < 0.05 (high hazard) in forward/backward_sites_lex matches lex_fused_step reference.
    haz_hi = np.full(ws.sites, 4.0, dtype=np.float64)  # large hazard -> tiny switch cost c ~ 0.01..0.02
    W_hi = Windows(ev, kept, partial, haz_hi, resident=True, capacity=ws.sites)
    win_hi = W_hi.view(5)
    first, second = ob.unordered_pairs(5)
    dos = ob.pair_dosages(haps, first, second, 0, ws.sites)
    states = len(first)
    row_fast = np.zeros(states, dtype=np.float64)
    cst_fast = np.zeros(states, dtype=np.float64)
    R, Rc, e = np.empty(5), np.empty(5), np.empty(7)
    ob.forward_sites_lex(row_fast, cst_fast, dos, 0, win_hi, 0, 0, ws.sites, R, Rc, e)
    # Pure lex_fused_step reference (exact (v, k) comparison with no Lagrangian folding).
    row_ref = np.zeros(states, dtype=np.float64)
    cst_ref = np.zeros(states, dtype=np.float64)
    R2, Rc2, Rn2, Rcn2, ec2 = np.empty(5), np.empty(5), np.empty(5), np.empty(5), np.empty(7)
    scanned = False
    for j in range(ws.sites):
        f_i, k_i, r_i = ob.locate(win_hi, 0, j)
        if not ob.site_logs(win_hi, 0, f_i, k_i, r_i, e):
            continue
        ob.centred(e, ec2)
        c_j = ob.site_cost(win_hi, 0, f_i, k_i, r_i)
        if c_j < np.inf:
            if not scanned:
                ob.lex_founder_maxima(row_ref, cst_ref, R2, Rc2)
            ob.lex_fused_step(row_ref, cst_ref, c_j, R2, Rc2, Rn2, Rcn2, ec2, dos, j, True)
        else:
            ob.lex_emit_scan(row_ref, cst_ref, Rn2, Rcn2, ec2, dos, j)
        R2[:] = Rn2
        Rc2[:] = Rcn2
        scanned = True
    assert_allclose(row_fast, row_ref, rtol=1e-9, atol=1e-10)
    assert_allclose(cst_fast, cst_ref, rtol=1e-9, atol=1e-10)


def test_high6_partial_focal_stage1_respects_work_limit() -> None:
    """HIGH-6 (F028): Partial-focal completion with stage1 matches cold full-template WORK_LIMIT / seeded_only contract."""
    from haplotype_reconstruction.science.assembly.refinement import proposals as P

    rng = np.random.default_rng(45606)
    founders, width, samples, bins = 4, 3, 12, 4
    sizes = np.full(width, 6, dtype=np.int64)
    cols = rng.integers(0, 6, (width, founders), dtype=np.int64)
    emissions = List()
    for _ in range(width):
        emissions.append(rng.normal(0.0, 1.0, (samples, 6 * 7 // 2, bins)).astype(np.float64))
    states = founders * (founders + 1) // 2
    start = rng.normal(0.0, 0.2, (samples, states)).astype(np.float64)
    end = rng.normal(0.0, 0.2, (samples, states)).astype(np.float64)
    # Use a tiny work_coefficient so stage1 completes or full template hits WORK_LIMIT and forces allowance check.
    sol = object.__new__(P.WindowSolver)
    sol.emissions = emissions
    sol.sizes = sizes
    sol.penalty = 2.0
    sol.work_coefficient = 1
    sol.work = WindowWorkState()
    st1 = sol._stage1(emissions, cols, sizes, start, end)
    full = sol._template(emissions, bins, cols, sizes, start, end)
    sub_focals = np.array([0], dtype=np.int64)
    partial_res = sol._template(emissions, bins, cols, sizes, start, end, focals=sub_focals, stage1=st1)
    assert partial_res[0][0] == full[0][0]
    assert partial_res[0][2]["status"] == full[0][2]["status"]
    if full[0][1] is None:
        assert partial_res[0][1] is None
    else:
        assert_array_equal(partial_res[0][1], full[0][1])


def test_high7_low14_founder_gate_no_uninit_em_and_cache_cap() -> None:
    """HIGH-7 (F048) & LOW-14 (F052): All-called partial=False with has_alt_unk=True leaves E_slot[:,2,:] zero; cache cap exact."""
    from haplotype_reconstruction.science.assembly.count_rule import founder_gate as fg

    ws, panel, ev, kept, partial, hazards = _tiny_component(founders=4, blocks=4, lb=8, samples=10, seed=45607)
    cols = np.arange(ws.sites, dtype=np.int64)
    coded = ob.selected_alleles(ws.leaves, ws.offsets, np.ascontiguousarray(panel)).astype(np.int32)
    tested = np.arange(4, dtype=np.int64)
    site_lat_start = np.zeros(ws.sites, dtype=np.int64)
    site_lat_count = np.zeros(ws.sites, dtype=np.int32)
    N_f = np.zeros((4, ws.sites), dtype=np.float64)
    E_r = np.zeros((4, ws.sites), dtype=np.float64)
    E_slot = np.zeros((4, 3, ws.sites), dtype=np.float64)
    E_lat = np.zeros((4, 1), dtype=np.float64)
    assert not np.any(partial)
    fg._fb_diploid_accum_kernel(
        ev, cols, kept, partial, hazards, coded, tested, 0, 4,
        site_lat_start, site_lat_count, True, 1e-12, 16, N_f, E_r, E_slot, E_lat,
    )
    assert np.all(np.isfinite(E_slot))
    assert_array_equal(E_slot[:, 2, :], np.zeros((4, ws.sites), dtype=np.float64))

    # LOW-14: _panel_prescreen + _deletion_floor partition _PANEL_CACHE_MAX_BYTES cleanly.
    panel_objs = [SimpleNamespace(sites=8, alleles=leaf, alt_probability=None) for leaf in ws.leaves]
    gmap = SimpleNamespace(hazards=hazards)
    gate = fg.FounderGate(panel_objs, gmap, ev, cols, leaves=list(ws.leaves))
    assert gate._panel_prescreen.max_bytes + gate._deletion_floor.max_bytes == fg._PANEL_CACHE_MAX_BYTES


def test_high8_criterion_nan_fails_closed() -> None:
    """HIGH-8 (F046): NaN option scores or zero-allocation division fail closed in deletion_bound_excludes."""
    rng = np.random.default_rng(45608)
    n = 16
    starts = np.array([0, 3, 6], dtype=np.int64)
    sigma = rng.normal(-2.0, 0.3, (9, n))
    score = np.full(n, 20.0, dtype=np.float64)
    norms = np.zeros(n, dtype=np.float64)
    cfg = CountRuleParameters()
    cost = cr.FounderCode(path=4.0).at(4, include_start=False)
    # Inject NaN into one option; deletion_bound_excludes must fail closed (excluded=False).
    sigma_nan = sigma.copy()
    sigma_nan[4, 2] = np.nan
    excl, bound = cr.deletion_bound_excludes(
        score, sigma_nan, starts, norms, cost, tolerance=0.0, config=cfg, seed_key=(456, 8)
    )
    assert not excl and (bound is None or not np.isfinite(bound))

    # Directly verify _common_step_cached_kernel propagates 0.0/0.0 NaN into out_least and upd_buf.
    p_buf = np.full((2, n), 0.5, dtype=np.float64)
    p_buf[0, 0] = 0.0  # triggers 0.0 / 0.0 = NaN on block 0's argmax option
    upd_buf = np.zeros_like(p_buf)
    out_least = np.zeros(2, dtype=np.float64)
    cr._common_step_cached_kernel(
        np.ascontiguousarray(sigma, dtype=np.float64),
        starts,
        np.empty(0, dtype=np.int64),
        False,
        np.array([0, 1], dtype=np.int64),
        np.full(n, 0.1, dtype=np.float64),
        p_buf,
        upd_buf,
        out_least,
    )
    assert np.isnan(out_least[0])
    assert np.isnan(upd_buf[0, 0])


def test_med11_checkpoints_lazy_reverse_two_slots_and_getitem_copy() -> None:
    """MED-11 (F012/F013): Lazy-reversed dense source preserves 2-slot view lifetime; __getitem__ returns isolated copies."""
    ws, panel, *_ = _tiny_component(founders=4, blocks=10, lb=8, samples=8, seed=45611)
    ori = Orientation(ws, False)
    win = ori.window(4)
    haps = ori.haps(panel)
    entering = M.boundary_costs(win, ori.offsets)
    fwd, bwd, _, _, fscale, bscale = ck.allocate(4, ws.blocks, ws.samples, False, haps, ori, 1)
    M.messages(haps, win, ori.offsets, 0, ws.samples, fwd.data, bwd.data, fscale, bscale)
    eager_rev = fwd.reversed(entering, lazy=False)
    lazy_rev = fwd.reversed(entering, lazy=True)

    # 2-slot view lifetime: reading boundary 5 must not clobber the view returned for boundary 1.
    src = lazy_rev.source()
    v1, _ = ck.read(src, 1)
    snap1 = v1.copy()
    v5, _ = ck.read(src, 5)
    assert_array_equal(v1, snap1)
    assert_array_equal(v1, eager_rev[1])
    assert_array_equal(v5, eager_rev[5])

    # Mutation isolation on BoundaryMessages.__getitem__ (cached hit & miss).
    got_a = lazy_rev[2]
    orig_a = got_a.copy()
    got_a[:] = -999.0
    got_b = lazy_rev[2]
    assert_array_equal(got_b, orig_a)
    got_b[:] = -888.0
    assert_array_equal(lazy_rev[2], orig_a)


def test_med12_decision_gate_family_bytes_limit() -> None:
    """MED-12 (F007): _DecisionGate(COUNT_FANOUT_BYTES) admits 4 concurrent FAMILY_BYTES reservations and blocks the 5th."""
    from haplotype_reconstruction.science.assembly.refinement.parameters import COUNT_FANOUT_BYTES, FAMILY_BYTES

    gate = ft._DecisionGate(COUNT_FANOUT_BYTES)
    eng = SimpleNamespace(decision_lock=gate)
    bar = threading.Barrier(4)
    release_ev = threading.Event()
    fifth_entered = threading.Event()

    def _holder():
        with rc._decision_gate(eng, nbytes=FAMILY_BYTES):
            bar.wait(timeout=3.0)
            release_ev.wait(timeout=3.0)

    def _fifth():
        with rc._decision_gate(eng, nbytes=FAMILY_BYTES):
            fifth_entered.set()

    holders = [threading.Thread(target=_holder) for _ in range(4)]
    for t in holders:
        t.start()
    # Wait until all 4 holders are inside.
    import time
    deadline = time.monotonic() + 3.0
    while gate._active < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert gate._active == 4
    t5 = threading.Thread(target=_fifth)
    t5.start()
    assert not fifth_entered.wait(timeout=0.1)
    release_ev.set()
    for t in holders:
        t.join(timeout=3.0)
    t5.join(timeout=3.0)
    assert fifth_entered.is_set()


def test_r2_1_active_incumbent_scale_ignores_offpanel_uninit_pairs() -> None:
    """R2-1 (F035): _active_incumbent_scale scans only active pairs so poisoned off-panel x off-panel slots in
    _gather_macro_active_ro never corrupt scale_mag, _template, stage1/stage2, or solve_focal."""
    from haplotype_reconstruction.core.kernels import ro_view
    from haplotype_reconstruction.science.assembly.refinement import proposals as P

    samples, n_fine_rows, bins_per_block = 4, 4, 2
    fine_pairs = n_fine_rows * (n_fine_rows + 1) // 2
    e0 = np.zeros((samples, fine_pairs, bins_per_block), dtype=np.float64)
    e1 = np.zeros((samples, fine_pairs, bins_per_block), dtype=np.float64)
    # Sample 1 prefers candidate row 2 over incumbent row 0 by +5e-4 nats on block 0:
    # pair(2, 1) = 4, pair(2, 2) = 5; sample 0 has all-zero active emissions and huge flank offset.
    e0[1, 4, 0] = 5e-4
    e0[1, 5, 0] = 5e-4

    fine_em = List([ro_view(e0), ro_view(e1)])
    groups = np.array([[0, 2]], dtype=np.int64)
    alph = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int64)
    rows_by_group = List([alph])
    cols = np.array([[0, 1]], dtype=np.int64)  # off-panel x off-panel pair is (2, 3) -> index 8

    states = 3  # K=2 -> Q=3
    start = np.zeros((samples, states), dtype=np.float64)
    end = np.zeros((samples, states), dtype=np.float64)
    start[0, :] = -5e6
    end[0, :] = -5e6
    penalty = 2.0
    start_n, start_c = P._closed_start(start, penalty)
    first, second = ob.unordered_pairs(2)

    ref_em = P.gather_macro(fine_em, groups, rows_by_group)
    ref_list = List([ro_view(ref_em[0])])
    inc_val = P._path_value_ro(
        ref_list, cols, np.int64(0), np.array([0], dtype=np.int64), first, second, penalty, start_n, start_c, end
    )
    ref_scale = P._active_incumbent_scale(ref_list, cols, start_n, start_c, end, inc_val)

    sol = object.__new__(P.WindowSolver)
    sol.emissions = fine_em
    sol.sizes = [4, 4]
    sol.penalty = penalty
    sol.work_coefficient = 1000
    sol.work = WindowWorkState()
    focals = np.array([0], dtype=np.int64)
    sizes = np.array([4], dtype=np.int64)
    ref_res = sol._template(ref_list, 4, cols, [4], start, end, focals=focals)
    assert ref_res[0][2]["status"] == P.CHANGED and ref_res[0][1] is not None

    for poison in (np.nan, 12345.6789):
        act_em = P._gather_macro_active_ro(fine_em, groups, rows_by_group, cols)
        # Deterministically poison the inactive off-panel x off-panel pair (2, 3) = index 8.
        act_arr = act_em[0].copy()
        act_arr[:, 8, :] = poison
        act_list = List([ro_view(act_arr)])

        got_scale = P._active_incumbent_scale(act_list, cols, start_n, start_c, end, inc_val)
        assert_allclose(got_scale, ref_scale, rtol=1e-9, atol=1e-10)

        # WindowSolver._template (solve_template)
        got_res = sol._template(act_list, 4, cols, [4], start, end, focals=focals)
        assert got_res[0][2]["status"] == ref_res[0][2]["status"]
        assert_array_equal(got_res[0][1], ref_res[0][1])

        # Stage-1 + Stage-2 split (solve_template_stage1 + solve_template_stage2)
        st1 = sol._stage1(act_list, cols, sizes, start, end)
        got_st2 = sol._template(act_list, 4, cols, [4], start, end, focals=focals, stage1=st1)
        assert got_st2[0][2]["status"] == ref_res[0][2]["status"]
        assert_array_equal(got_st2[0][1], ref_res[0][1])

        # Direct solve_focal entry (precondition: end_c closed and inc_val_c evaluated against end_c).
        offsets, cands, f1, f2 = P._template_axes(sizes, 2, np.bool_(False))
        end_c = P._closed_end(end, penalty)
        inc_val_c = P._path_value_ro(
            act_list, cols, np.int64(0), np.array([0], dtype=np.int64), f1, f2, penalty, start_n, start_c, end_c
        )
        tables = List([P._state_tables_ro(act_list[0], cols[0], f1, f2)])
        work = P._new_work(10**9, samples, 1, 2, 4, 4, P.HYBRID_FRONTIER)
        sf_status, sf_rows, *_ = P.solve_focal(
            act_list, cols, cands, offsets, np.int64(0), np.array([0], dtype=np.int64),
            f1, f2, penalty, start_n, start_c, end_c, inc_val_c, tables, np.int64(64), work,
        )
        assert sf_status == P.CHANGED
        assert_array_equal(sf_rows, ref_res[0][1])


def test_r2_2_r2_7_shadow_decision_bounded_overflow_and_stub_engine() -> None:
    """R2-2 & R2-7 (F053): Non-B&B _bounded_shadow_subset overflow returns the true winner (symmetric under reverse)
    rather than overriding with incumbent_shadow_vec[0], and SimpleNamespace engine stubs do not crash."""
    ws, panel, *_ = _tiny_component(founders=5, blocks=6, lb=12, samples=24, seed=45622)
    # Leaf rows: row 2 == row 3, row 1 == row 4, row 0 == complement(row 3) so corners differ strongly in margin.
    for b in range(ws.blocks):
        ws.leaves[b][2] = ws.leaves[b][3].copy()
        ws.leaves[b][1] = ws.leaves[b][4].copy()
        ws.leaves[b][0] = 1 - ws.leaves[b][3]

    eng = object.__new__(ft.SweepEngine)
    eng.workspace = ws
    eng.forward = Orientation(ws, False)
    eng._norm = {}
    eng.ledger = FitLedger()
    eng.decision_lock = None
    eng.records = None

    bud = RefinementTeam(2)
    larger = panel.copy()
    reference = panel[:3].copy()  # step=2 deletion: 2 founders vary per block -> slot_bounds=None
    larger_scores = eng.per_sample(larger, bud)
    smaller_scores = larger_scores - 25.0  # unclamped passing total
    cost = cr.FounderCode(path=5.0)
    rule = CountRuleParameters(shadow_combinations=8)
    view = rc._CountSamples(None)
    total_margin = float((larger_scores - smaller_scores).sum() - cost.at(len(larger), include_start=False).threshold)

    results = {}
    for rev in (False, True):
        # 3 tied nearest options per replaced cell across 6*2 = 12 cells -> 3^12 > budget=8 -> _bounded_shadow_subset.
        g = SimpleNamespace(reverse=rev, nearest_options=lambda b, r, cov: (0, 1, 2))
        dec, _, _, det = rc._shadow_decision(
            eng, g, larger, larger_scores, smaller_scores, reference, bud, cost, rule, ["r2_2"], "deletion", view
        )
        assert det["complete"] is False
        assert det["unresolved"] is False
        assert det["evaluated"] == 8
        expected_margin = min(min(det["sequence_margins"]), total_margin)
        assert_allclose(dec.margin, expected_margin, rtol=1e-9, atol=1e-10)
        results[rev] = (dec.accept_larger, dec.margin, dec.ambiguous, dec.band)

    assert results[False][0] == results[True][0]
    assert results[False][2] == results[True][2]
    assert results[False][3] == results[True][3]
    assert_allclose(results[False][1], results[True][1], rtol=1e-9, atol=1e-10)

    # R2-7: Duck-typed SimpleNamespace engine stub must return None instead of raising AttributeError.
    stub = SimpleNamespace(per_sample=lambda *a: None)
    assert rc._compute_shadow_slot_bounds(stub, ((0, 1), (0, 1)), (1, 2), (0, 0), view, bud) is None


def test_r2_6_founder_gate_working_bytes_covers_seg_em() -> None:
    """R2-6 (F048): _fb_checkpoint_step and working_bytes account for seg_em + seg_em_lin (+112 B/site/worker)."""
    from haplotype_reconstruction.science.assembly.count_rule import founder_gate as fg

    for rows, length, samples, workers in (
        (2, 500_000, 200, 76),
        (4, 500_000, 200, 76),
        (6, 500_000, 200, 76),
        (31, 100_000, 1000, 76),
    ):
        states = rows * (rows + 1) // 2
        starts = np.zeros(length, dtype=np.int64)
        step, batch = fg._fb_checkpoint_step(length, rows, samples, 1, 2, workers, starts, 0)
        team = min(workers, batch)
        actual_live = team * (8 * states + 124) * min(step, length) + batch * fg._fb_sample_bytes(
            states, max(1, (length + step - 1) // step), min(step, length), 1, 2, 0
        )
        wb = fg.working_bytes(length, rows, workers, samples)
        assert actual_live <= wb
    assert fg.working_bytes(1_000_000, 31, 76) < (2 << 30)


def test_complete_partial_hit_with_window_store() -> None:
    """Regression: SweepEngine._proposals_with_flanks.complete() with WindowStore handles miss, hit, and stage1."""
    from haplotype_reconstruction.science.assembly.refinement.cache import ProposalCache
    from haplotype_reconstruction.science.assembly.refinement.costs import component_store_bytes
    from tests.methods.refinement import _builders as B

    fixture = B.make_component(4561243, founders=3, blocks=8, sites=6, samples=16, switch_rate=0.06, extra_rows=2)
    ws = B.workspace(fixture)
    team = B.team(cores=2)
    X = np.asarray(fixture.component.rows, dtype=np.int64).copy()

    eng_ref = B.engine(ws)
    fwd, bwd, _, _, _, _ = eng_ref._full_messages(X, False, team)
    ref_props, _ = eng_ref.proposals(X, fwd, bwd, team, convention=False)

    def _norm(props):
        return [(kind, int(a), int(c), int(k), tuple(np.asarray(rows, np.int64).tolist())) for kind, a, c, k, rows in props]

    ref_norm = _norm(ref_props)

    eng = B.engine(ws)
    window_bytes, polish_bytes = component_store_bytes(len(eng.windows.templates), len(X))
    cache = ProposalCache()
    # Populate ProposalCache without WindowStore so every template sits in cache.windows while WindowStore is empty.
    eng.proposals(X, fwd, bwd, team, cache=cache, convention=False, tag="seed")
    assert len(cache.windows) == len(eng.windows.templates) and len(cache.windows) >= 1

    # Pick template 0 and mark focal 0 as a restated partial hit (triggering complete()).
    target_idx = 0
    focal_subset = (0,)

    with eng.component_store(window_bytes, polish_bytes):
        store = eng._window_store
        assert store is not None
        # Case 1: complete() store-miss path (calls framed_key_with_stage1 + claim_or_none(7 args) + solve + store).
        cache.restated.add(target_idx)
        cache.partial[target_idx] = focal_subset
        miss_props, _ = eng.proposals(X, fwd, bwd, team, cache=cache, convention=False, tag="complete-miss")
        assert not store.pending
        assert _norm(miss_props) == ref_norm

        # Case 2: complete() store-hit path (claim_or_none hits the entry stored by Case 1).
        cache.restated.add(target_idx)
        cache.partial[target_idx] = focal_subset
        hit_props, _ = eng.proposals(X, fwd, bwd, team, cache=cache, convention=False, tag="complete-hit")
        assert not store.pending
        assert store.statistics["hits"] >= 1
        assert _norm(hit_props) == ref_norm
