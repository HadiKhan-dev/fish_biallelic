"""v4.53.0 Tier-3A continuity & soundness tests for count_rule and refinement (G3B: D06-25, D06-41, D07-01/05/07/18)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import beta as scipy_beta

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.science.assembly.count_rule.interval import (
    analytic_dirichlet_cdf,
    analytic_dirichlet_interval,
    chernoff_polytope_lower_bound,
)
from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import count, proposals
from haplotype_reconstruction.science.assembly.refinement.component_workspace import (
    ComponentWorkspace,
    surrogate_block_bins,
)
from haplotype_reconstruction.stages.assembly.storage import Windows
from tests.methods.refinement import _builders as B

RTOL = 1e-9
ATOL = 1e-10


def test_d06_25_d06_41_dirichlet_cdf_accuracy_continuity_invariance_and_polytope_soundness():
    """D06-25 & D06-41: exact analytic Dirichlet interval & Chernoff polytope bound have zero seed/layout/tie jumps."""
    # Exact analytical verification against closed-form Beta CDF on skewed & balanced cohorts (including 1e-24 tail).
    for k_pos, n_tot, rhs in [(1, 601, 2.0), (2, 602, 2.0), (16, 64, 10.0), (16, 64, 250.0)]:
        vals = np.array([36.0] * k_pos + [0.0] * (n_tot - k_pos), dtype=np.float64)
        got = analytic_dirichlet_cdf(vals, rhs)
        exact = float(scipy_beta.cdf(rhs / (n_tot * 36.0), k_pos, n_tot - k_pos))
        assert_allclose(got, exact, rtol=1e-8, atol=1e-14)

    # Strict permutation invariance, seed_key / stream_key invariance, and continuity across ties.
    rng = np.random.default_rng(4530625)
    s = 24
    larger = np.round(rng.normal(0.0, 2.0, s), 2)
    larger[1] = larger[0]  # deliberate exact tie
    smaller = larger - rng.uniform(0.5, 2.5, s)
    shadow = larger - rng.uniform(0.3, 2.0, s)
    cost = criterion.CountCost(4, 3.0, 0.1)
    cfg = CountRuleParameters(bootstrap_level=0.95)
    base = criterion.decide(larger, smaller, shadow, cost, kind="deletion", config=cfg, seed_key=["k1", 1])

    # Completely different seed_key / RowGeometry stream_key produces identical band & ambiguity.
    g1 = RowGeometry([rng.integers(0, 2, (3, 10)).astype(np.int8)])
    g2 = RowGeometry([rng.integers(0, 2, (3, 11)).astype(np.int8)])
    assert g1.stream_key() != g2.stream_key()
    alt_key = criterion.decide(larger, smaller, shadow, cost, kind="deletion", config=cfg, seed_key=[g2.stream_key(), 99])
    assert_allclose(alt_key.band, base.band, rtol=RTOL, atol=ATOL)
    assert alt_key.ambiguous == base.ambiguous

    # Permutation invariance and tiny perturbation continuity across the tie.
    perm = rng.permutation(s)
    permed = criterion.decide(
        larger[perm], smaller[perm], shadow[perm], cost, kind="deletion", config=cfg, seed_key="perm"
    )
    assert_allclose(permed.band, base.band, rtol=RTOL, atol=ATOL)
    nudged = larger.copy()
    nudged[0] += 1e-6
    nudged_dec = criterion.decide(nudged, smaller, shadow, cost, kind="deletion", config=cfg, seed_key="nudge")
    assert max(abs(a - b) for a, b in zip(nudged_dec.band, base.band, strict=True)) < 1e-4

    # Chernoff polytope lower bound soundness: strictly <= true quantile for all feasible points (including corner & mixed).
    low = np.zeros(32, dtype=np.float64)
    high = np.linspace(10.0, 50.0, 32, dtype=np.float64)
    whole = 240.0
    bound = chernoff_polytope_lower_bound(low, high, whole, offset=15.0, level=0.95)
    assert bound is not None and bound > 0.0
    # Verify against 20 feasible vertices / interior vectors in P = {low <= u <= high, sum u >= whole}.
    for _ in range(20):
        w = rng.uniform(0.0, 1.0, 32)
        u = low + (high - low) * w
        if u.sum() < whole:
            scale = (whole - low.sum()) / max(float((u - low).sum()), 1e-12)
            u = np.minimum(high, low + (u - low) * scale)
            if u.sum() < whole:
                continue
        lo_u, _ = analytic_dirichlet_interval(u, offset=15.0, level=0.95)
        assert lo_u >= bound - 1e-8


def test_d07_01_exact_remainder_no_shift_quantization_cliff_and_phase1_seeded_fallback():
    """D07-01: _debit_core tracks exact remainders across shift=0 -> shift=1 (zero 2^shift inflation),
    and phase >= 1 WORK_LIMIT falls back cleanly to seeded search instead of discarding the template."""
    # 1. Exact remainder tracking across the 2**60 shift boundary: identical debits spend identical raw work.
    b_lo = 1 << 60        # shift = 0
    b_hi = (1 << 60) + 1  # shift = 1 (quantum = 2)
    w_lo = proposals._new_work(b_lo, 4, 4, 3, 3, 1, 64)
    w_hi = proposals._new_work(b_hi, 4, 4, 3, 3, 1, 64)
    assert int(w_lo[20]) == 0 and int(w_hi[20]) >= 1
    for _ in range(100):
        proposals._debit_core(w_lo, np.int64(2), np.int64(3), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1))
        proposals._debit_core(w_hi, np.int64(2), np.int64(3), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1))
    rec_lo = proposals._work_receipt(w_lo, b_lo)
    rec_hi = proposals._work_receipt(w_hi, b_hi)
    assert rec_lo["work_used"] == 300
    assert rec_hi["work_used"] == 300  # zero 2^shift ceiling inflation!

    # Exact budget exhaustion test with shift > 0: 10 debits of 1 fit in budget 10 even with quantum=1024!
    w_exact = np.zeros(proposals.WINDOW_USED_REM + 1, dtype=np.int64)
    w_exact[0] = 0
    w_exact[20] = 10
    w_exact[proposals.WINDOW_REM] = 10
    for _ in range(10):
        proposals._debit_core(w_exact, np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1))
    assert proposals._work_receipt(w_exact, 10)["work_used"] == 10
    proposals._debit_core(w_exact, np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1), np.int64(1))
    assert w_exact[2] == proposals.WORK_LIMIT
    with pytest.raises(RuntimeError, match="window work limit"):
        proposals._check_work(w_exact)

    # 2. Phase >= 1 WORK_LIMIT falls back per-window to seeded search without discarding the template.
    syn = B.make_component(4530701, founders=3, blocks=4, sites=3, samples=6, extra_rows=1)
    ws = B.workspace(syn)
    eng = B.engine(ws, polish=False)
    X = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, _, _, _, _ = eng._full_messages(X, False, B.team(1))
    em = [ws.emissions[b] for b in range(4)]
    cols = np.ascontiguousarray(X.T, np.int64)
    sizes = np.asarray([len(ws.leaves[b]) for b in range(4)], np.int64)

    # Exercise genuine exhaustion and a mixed window, including cache
    # completion of a single founder with the full template still present.
    from haplotype_reconstruction.science.assembly.refinement import cache, work_limit

    exact = eng.windows._template(em, 1, cols, sizes, fwd[0], bwd[4])
    assert work_limit.WindowWorkState.account(exact[0][2]).work_reserve_focals == 0
    # At 1300 a single row exceeds its fair share but the joint fit
    # succeeds. Its verified result must stand even in a cache refill.
    eng.windows.work_coefficient = 1300
    complete = eng.windows._template(em, 1, cols, sizes, fwd[0], bwd[4])
    assert not any(item[2]["seeded_reserve"] for item in complete)
    assert not eng.windows._template(em, 1, cols, sizes, fwd[0], bwd[4], focals=[2])[0][2]["seeded_reserve"]
    for coefficient, expected in ((200, [True] * 3), (835, [False, True, True])):
        eng.windows.work_coefficient = coefficient
        out = eng.windows._template(em, 1, cols, sizes, fwd[0], bwd[4])
        assert [entry[2]["seeded_reserve"] for entry in out] == expected
        diag = out[0][2]
        receipt = work_limit.WindowWorkState.account(diag)
        assert receipt.work_reserve_focals == sum(expected)
        assert 0 < receipt.work_reserve_used <= receipt.work_reserve_budget
        assert 0 < receipt.work_abandoned_budget <= receipt.work_budget
        assert work_limit.WindowWorkState._totals([(diag, None)]).window_work_units == (
            receipt.work_used + receipt.work_abandoned_budget + receipt.work_reserve_used
        )
        for (k, rows, info), (ref, wanted, ref_info) in zip(out, exact, strict=True):
            assert k == ref and info["status"] == ref_info["status"] and not info["work_limit"]
            assert_array_equal(rows, wanted)
            solo = eng.windows._template(em, 1, cols, sizes, fwd[0], bwd[4], focals=[k])[0]
            assert_array_equal(solo[1], rows)
            for name in ("seeded_reserve", "fallback", "certified", "status", "seeded_tie"):
                assert info[name] == solo[2][name]
        full = [("fine", 0, 4, *row) for row in out]
        moved = cache._reindex_result(full, [2, 0, 1])
        assert [entry[5]["seeded_reserve"] for entry in moved] == [expected[i] for i in (2, 0, 1)]
        assert moved[0][5]["work_reserve_used"] == receipt.work_reserve_used


def test_d07_05_smooth_span_scale_and_dual_scale_half_integer_overlap():
    """D07-05: refinement_windows uses smooth mirror-exact span scaling and overlaps adjacent widths at half-integers."""
    gm = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=5.0)  # 1 cM = 200 kb

    def make_panels(block_cm: float, n_blocks: int = 24):
        span_bp = int(round(block_cm * 200_000))
        out = []
        for b in range(n_blocks):
            lo = b * max(1, span_bp)
            pos = np.array([lo, lo + span_bp], dtype=np.int64)
            haps = np.zeros((2, 2), dtype=np.int8)
            out.append(PreparedPanel(b, 2 * b, pos, np.ones(2, bool), haps, haps, haps.astype(float), np.ones((2, 2))))
        return tuple(out)

    # Straddling the half-integer cliff target/m = 7.5 (0.015 / 7.5 = 0.0020 M = 0.20 cM):
    # Both sides emit the EXACT SAME dual-scale palindromic template set (union of w=7 and w=8)!
    rw_lo = proposals.refinement_windows(make_panels(0.2005), None, gm)  # ratio ~ 7.48
    rw_hi = proposals.refinement_windows(make_panels(0.1995), None, gm)  # ratio ~ 7.52
    assert rw_lo.fine_window == 7 and rw_hi.fine_window == 8
    t_lo = proposals.window_templates(24, None, windows=rw_lo)
    t_hi = proposals.window_templates(24, None, windows=rw_hi)
    assert t_lo == t_hi
    # Exact mirror palindrome under reversal
    fine_spans = [(a, c) for k, a, c in t_lo if k == "fine"]
    assert fine_spans == sorted((24 - c, 24 - a) for a, c in fine_spans)


def test_d07_07_surrogate_bins_center_anchored_and_penalty_continuous_across_split():
    """D07-07: surrogate_block_bins has zero jump across 0.50/0.75 cM and ComponentWorkspace.penalty is continuous
    across the 0.25 cM sub-bin split threshold."""
    gm = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=5.0)
    # Continuous interior boundary motion across 0.50 cM and 0.75 cM (no global re-bucketing cliff).
    pos_74 = np.round(np.linspace(0, 148_000, 60)).astype(np.int64)  # 0.74 cM
    pos_76 = np.round(np.linspace(0, 152_000, 60)).astype(np.int64)  # 0.76 cM
    sb_74, m_74, c_74 = surrogate_block_bins(pos_74, gm)
    sb_76, m_76, c_76 = surrogate_block_bins(pos_76, gm)
    assert m_74 == m_76 == 3
    assert max(abs(float(a) - float(b)) for a, b in zip(np.diff(c_74), np.diff(c_76), strict=True)) < 5e-4

    # ComponentWorkspace.penalty varies continuously as blocks cross 0.25 cM (50 kb at 5 cM/Mb),
    # even though bin_counts jumps from [1, 1, 1, 1] to [3, 3, 3, 3]!
    rng = np.random.default_rng(4530707)
    dosage = rng.integers(0, 3, size=(6, 48), dtype=np.int64)
    ev = B.centred_evidence(dosage, rng, error=0.02)

    def _build_ws(span_bp: int) -> ComponentWorkspace:
        panels = []
        for b in range(4):
            lo = b * (span_bp + 2000)
            pos = np.round(np.linspace(lo, lo + span_bp, 12)).astype(np.int64)
            haps = np.array([[0, 1] * 6, [1, 0] * 6], dtype=np.int8)
            panels.append(PreparedPanel(b, b * 12, pos, np.ones(12, bool), haps, haps, haps.astype(float), np.ones((2, 12))))
        return ComponentWorkspace(
            tuple(panels),
            ev,
            genetic_map=gm,
            windows_factory=lambda e, k, p, h: Windows(e, k, p, h, resident=True, capacity=48),
        )

    ws_lo = _build_ws(49_900)  # 0.2495 cM -> 1 bin/block
    ws_hi = _build_ws(50_100)  # 0.2505 cM -> 3 bins/block
    assert_array_equal(ws_lo.bin_counts, [1, 1, 1, 1])
    assert_array_equal(ws_hi.bin_counts, [3, 3, 3, 3])
    assert abs(ws_hi.penalty - ws_lo.penalty) < 1e-2  # smooth! (previously jumped dramatically)
    assert math.isfinite(ws_lo.penalty) and math.isfinite(ws_hi.penalty)


def test_d07_18_replayed_non_merged_root_validates_count_optimality(monkeypatch):
    """D07-18: a non-merged replayed root validates count optimality (can delete to smaller K) instead of
    blindly inheriting the nominal pass's K."""
    from tests.methods.refinement.test_446_k3_refinement import _StubEngine, _disable_option_bounds, _make_panels

    n = 16
    _disable_option_bounds(monkeypatch, n)
    geom = RowGeometry.from_panels(_make_panels(3, 4, seed=4530718))
    code = criterion.founder_code([4, 4, 4])
    # Nominal start (K=3) converges to panel_A (K=3, optimal at K=3).
    # Alternative incoming start (K=3) replays 0 deletions to distinct panel_B (K=3), where panel_B has a
    # redundant row whose deletion to K=2 strictly beats panel_B!
    panel_a = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.int64)
    panel_b = np.array([[0, 0, 0], [1, 1, 1], [3, 3, 3]], dtype=np.int64)
    panel_b_k2 = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64)
    cost3 = code.at(3, include_start=False).threshold

    def score(panel):
        p = set(map(tuple, panel))
        if len(panel) == 3 and (2, 2, 2) in p:
            return np.full(n, (2000.0 + 3.0 * cost3) / n)
        if len(panel) == 3 and (3, 3, 3) in p:
            return np.full(n, 2000.0 / n)  # row (3,3,3) contributes 0 over K=2 -> must delete to K=2!
        if len(panel) == 2 and p == {(0, 0, 0), (1, 1, 1)}:
            return np.full(n, 2000.0 / n)
        return np.full(n, 100.0 / n)

    engine = _StubEngine(score, samples=n, blocks=3, rows_per_block=4)
    res = count.count_pass(
        engine,
        geom,
        panel_a,
        code,
        CountRuleParameters(),
        B.team(),
        ["d07_18"],
        alternative_starts=(panel_b,),
        record_hidden_failures=False,
    )
    # Validating panel_b's replayed terminal discovers the count-optimal K=2 panel instead of leaving panel_b at K=3!
    assert len(res.rows) == 2
    assert set(map(tuple, res.rows)) == set(map(tuple, panel_b_k2))


def test_scaled_chunk_receipt_removes_the_exact_shared_debits():
    budget = 1 << 72
    chunks = []
    for k in range(3):
        w = proposals._new_work(budget, 4, 4, 3, 3, 1, 64)
        for phase, amount in ((0, 8080), (13, 234), (3, 1700 + k)):
            proposals._debit_core(w, phase, amount, 1, 1, 1, 1, 1)
        w[proposals.WINDOW_SHARED:proposals.WINDOW_SHARED + 2] = w[4], w[17]
        chunks.append(w)
    merged = proposals._merge_work_chunks(chunks)
    report = proposals._work_receipt(merged, budget)
    assert report["work_used"] == 8080 + 234 + 3 * 1701
    assert report["work_used"] == sum(report["phase_work"])
