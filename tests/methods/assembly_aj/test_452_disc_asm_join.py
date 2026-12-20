"""v4.52.0 Discontinuity Smoothing (W2C-AsmJoin): boundary continuity & known-truth tests for all 18 D06 items.

Covers:
- Tier-1: D06-04 (alternatives), D06-06 (shadow_family), D06-09 (beam constant), D06-11 (minimum_switches),
  D06-13 (proposals truncation + W1A boundaries), D06-18 (seed settle lossless B&B), D06-19 (deletion all founders),
  D06-30 (shadow_decision coherent ambiguity), D06-44/45 (sparse tolerance 1e-12).
- Tier-2: D06-01/02/03/05 (FB FounderGate + prescreen + gate_outcome band), D06-10 (beam GapHorizon C^1 weights),
  D06-15 (smooth trap screening), D06-27 (RowGeometry Laplace expected distance), D06-36 (Boltzmann FB posterior
  proposals and boundary_vote_matrix).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.science.assembly.count_rule import criterion, founder_gate, geometry, shadow_family
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join import (
    alternatives,
    beam,
    certify,
    count_step,
    emissions,
    objective,
    proposals,
)
from haplotype_reconstruction.science.assembly.linker.em import Transitions

FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)
FLOOR = 1e-15


def _sim_gl(haplotypes, labels, depth, rng, error=0.01, dropout_sites=None, dropout_founder=None):
    labels = np.asarray(labels)
    a0 = haplotypes[labels[:, 0]].copy()
    a1 = haplotypes[labels[:, 1]].copy()
    if dropout_sites is not None and dropout_founder is not None:
        mask = np.asarray(dropout_sites, dtype=bool)
        for s in range(len(labels)):
            if labels[s, 0] == dropout_founder and labels[s, 1] != dropout_founder:
                a0[s, mask] = a1[s, mask]
            elif labels[s, 1] == dropout_founder and labels[s, 0] != dropout_founder:
                a1[s, mask] = a0[s, mask]
    dosage = a0 + a1
    reads = rng.poisson(depth, dosage.shape)
    fraction = np.where(dosage == 0, error, np.where(dosage == 2, 1.0 - error, 0.5))
    alt = rng.binomial(reads, fraction)
    levels = np.array([error, 0.5, 1.0 - error])
    lik = (levels[None, None, :] ** alt[..., None]) * ((1.0 - levels[None, None, :]) ** (reads - alt)[..., None])
    lik = 3.0 * lik / lik.sum(axis=2, keepdims=True)
    return lik.astype(np.float32)


def _layout_from_blocks(blocks):
    samples = int(blocks[0].shape[0])
    founders = [int((math.isqrt(8 * blk.shape[1] + 1) - 1) // 2) for blk in blocks]
    bins = [int(blk.shape[2]) for blk in blocks]
    lay = emissions.EmissionLayout(samples, founders, bins)
    for b, blk in enumerate(blocks):
        lay.block(b)[:] = blk
    return lay


def _mock_layout(rng, samples=10, block_haps=(3, 3, 3), block_bins=(3, 3, 3)):
    blocks = []
    for h, b in zip(block_haps, block_bins, strict=True):
        n_pairs = h * (h + 1) // 2
        blocks.append(rng.normal(0.0, 1.5, size=(samples, n_pairs, b)).astype(np.float64))
    return _layout_from_blocks(blocks)


def _comp(positions, start=0):
    pos = np.asarray(positions, dtype=np.int64)
    n = len(pos)
    zeros = np.zeros((1, n), dtype=np.int8)
    return ComponentPanel(
        index=start,
        start=start,
        stop=start + 1,
        positions=pos,
        released=zeros,
        inference=zeros,
        kept=np.ones(n, dtype=np.bool_),
        alt_probability=np.full((1, n), 0.5, dtype=np.float64),
        support=np.ones((1, n), dtype=np.float64),
        atomic_offsets=np.array([0], dtype=np.int64),
        atomic_site_starts=np.array([0], dtype=np.int64),
        rows=np.zeros((1, 1), dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# D06-04: run_bounded_replays smooth budget usage (no 4 -> 1 collapse)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj29")
def test_d06_04_bounded_replays_runs_up_to_budget_without_aborting_to_one():
    A, B, C, D, E = (((0, 0),), ((1, 1),), ((2, 2),), ((3, 3),), ((4, 4),))

    def five_branch_tree(plan):
        first = plan.choose("start", "s", [A, B, C, D, E], A)
        return (first,)

    res_fit = alternatives.run_bounded_replays(five_branch_tree, max_branches=4)
    assert len(res_fit.branches) == 4
    assert res_fit.attempted == 4
    assert not res_fit.complete
    assert {f["status"] for f in res_fit.unresolved_families} == {"unresolved_replay_budget"}
    # Compare with a 4-branch tree at max_branches=4: runs 4 branches in both cases (smooth across 4 <-> 5).
    res_four = alternatives.run_bounded_replays(
        lambda plan: (plan.choose("start", "s", [A, B, C, D], A),), max_branches=4
    )
    assert len(res_four.branches) == 4 and res_four.complete


# ---------------------------------------------------------------------------
# D06-06: shadow_family_decision smooth bounded subset on overflow
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj33")
@pytest.mark.parametrize("reverse", [False, True])
def test_d06_06_shadow_family_overflow_evaluates_symmetric_bounded_subset(reverse):
    @dataclass(frozen=True)
    class _Seq:
        margin: float
        loso_margin: float

    @dataclass(frozen=True)
    class _Dec:
        accept_larger: bool
        margin: float
        sequence: _Seq
        path: tuple

    choices = ((0, 1, 2), (0, 1, 2))  # 9 combinations
    cost = criterion.CountCost(3, 1.0, 0.5)
    larger = np.full(20, 2.0)
    smaller = np.zeros(20)
    seen = []

    def evaluate(paths, multiple):
        plist = [tuple(p) for p in paths]
        seen.append((plist, multiple))
        # Make opposite corner (2, 2) reject so overflow evaluation catches rejecting shadows.
        return [
            _Dec(False, -0.5, _Seq(-0.5, -0.5), p) if p == (2, 2) else _Dec(True, 1.0, _Seq(1.0, 1.0), p)
            for p in plist
        ]

    dec, details = shadow_family.shadow_family_decision(
        choices, larger, smaller, cost, CountRuleParameters(shadow_combinations=8), evaluate, reverse=reverse
    )
    # Evaluates 8 of 9 shadows (NOT collapsing to 1!), passes multiple=False, catches rejecting corner.
    assert details["evaluated"] == 8
    assert details["count_unverified"] and not details["complete"]
    assert details["unresolved"] and not dec.accept_larger
    assert seen[0][1] is False
    # Exact same subset evaluated under reverse=False and reverse=True.
    other_seen = []
    shadow_family.shadow_family_decision(
        choices,
        larger,
        smaller,
        cost,
        CountRuleParameters(shadow_combinations=8),
        lambda paths, mult: other_seen.append([tuple(p) for p in paths])
        or [_Dec(True, 1.0, _Seq(1.0, 1.0), tuple(p)) for p in paths],
        reverse=not reverse,
    )
    assert seen[0][0] == other_seen[0]


# ---------------------------------------------------------------------------
# D06-09 & D06-10: beam constant-family tolerance & C^1 GapHorizon weights
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj10")
def test_d06_09_constant_family_ignores_ulp_rounding_noise():
    base = np.full((3, 3), -math.log(3.0), dtype=np.float64)
    noisy = base.copy()
    noisy[0, 1] += 2e-16
    noisy[2, 0] -= 2e-16
    tr_exact = Transitions(np.array([3, 3, 3]), ((base, base),))
    tr_noisy = Transitions(np.array([3, 3, 3]), ((noisy, noisy.T),))
    fam_exact = beam.endpoint_beam(tr_exact, quota=2)
    fam_noisy = beam.endpoint_beam(tr_noisy, quota=2)
    assert isinstance(fam_exact, beam.CartesianBeamFamily)
    assert isinstance(fam_noisy, beam.CartesianBeamFamily)
    assert_allclose(fam_noisy.score, fam_exact.score, **FLOAT_TOL)
    # Real transition preference above beam quantum leaves CartesianBeamFamily and runs explicit beam.
    real_diff = base.copy()
    real_diff[0, 0] += 1e-4
    tr_real = Transitions(np.array([3, 3, 3]), ((real_diff, base),))
    assert not isinstance(beam.endpoint_beam(tr_real, quota=2), beam.CartesianBeamFamily)


@pytest.mark.method_unit("aj08")
def test_d06_10_beam_gap_horizon_weights_are_c1_continuous_across_integers():
    blocks = tuple(_comp([b * 200_000, b * 200_000 + 100_000], start=b) for b in range(6))
    gm = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    rng = np.random.default_rng(1010)
    # Build transitions across all 5 gaps
    log_fwd = tuple(
        tuple(np.log(rng.dirichlet([2.0, 2.0, 2.0], size=3)) for _ in range(6 - g)) for g in range(1, 6)
    )
    tr = Transitions(np.full(6, 3, dtype=np.int64), log_fwd)
    # Mean expected changes per component = 0.005 Morgans * COPYING_RATE(2.0) = 0.01
    for target_h in (1.0, 2.0, 3.0):
        tol_lo = (target_h - 1e-4) * 0.01
        tol_hi = (target_h + 1e-4) * 0.01
        g_lo = beam.max_gap(blocks, gm, tol_lo)
        g_hi = beam.max_gap(blocks, gm, tol_hi)
        assert isinstance(g_lo, beam.GapHorizon) and isinstance(g_hi, beam.GapHorizon)
        w_lo = np.asarray(beam._edge_weights(beam._lookup(tr), g_lo), dtype=np.float64)
        w_hi = np.asarray(beam._edge_weights(beam._lookup(tr), g_hi), dtype=np.float64)
        assert np.max(np.abs(w_hi - w_lo)) < 5e-4
        # Path linkage scores are continuous across the integer horizon boundary.
        p = (0, 1, 2, 0, 1, 2)
        s_lo = beam.path_linkage(tr, max_gap=g_lo)(p)
        s_hi = beam.path_linkage(tr, max_gap=g_hi)(p)
        assert abs(s_hi - s_lo) < 1e-3


# ---------------------------------------------------------------------------
# D06-11: minimum_switches ULP stability
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj02")
def test_d06_11_minimum_switches_immune_to_ulp_noise_at_exact_tie():
    # Two paths: path 0 stays at (0,0) with 0 switches; switching (0,0)->(1,1) pays penalty=2.0.
    # Make emissions tie to exact 0.0 difference, then perturb by +/- 1e-14 (above 1 ULP, far below quantum).
    em0 = np.zeros((1, 3, 2), dtype=np.float64)  # K=2 -> pairs (0,0)=0, (0,1)=1, (1,1)=2
    em0[0, 0, :] = [5.0, 5.0]  # (0,0)->(0,0) total = 10.0, 0 switches
    em0[0, 2, :] = [0.0, 9.0]  # (0,0)->(1,1) total = 5 + 9 - 2*2 = 10.0, 2 switches!
    em0[0, 1, :] = [0.0, 0.0]
    rows = np.array([[0], [1]], dtype=np.int64)
    pen = emissions.as_penalties(2.0, 2)
    for delta in (-1e-13, -1e-15, 0.0, 1e-15, 1e-13):
        em = em0.copy()
        em[0, 2, 1] += delta
        lay = _layout_from_blocks([em])
        sw = objective.minimum_switches(*lay.arrays(), rows, pen, 1)
        assert int(sw[0]) == 0
    # Genuine improvement (above eps) still switches cleanly.
    em_win = em0.copy()
    em_win[0, 2, 1] += 1e-3
    lay_win = _layout_from_blocks([em_win])
    assert int(objective.minimum_switches(*lay_win.arrays(), rows, pen, 1)[0]) == 2


# ---------------------------------------------------------------------------
# D06-13: truncate_tier1_order smooth bounded retention & W1A boundary parity
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj15")
def test_d06_13_truncate_tier1_never_collapses_to_zero_and_is_reverse_invariant():
    quota = 16
    for n_tied in (32, 33, 64, 500):
        scores = np.full(n_tied, 5.0, dtype=np.float64)
        edits = np.column_stack([np.zeros(n_tied, dtype=np.int64), np.arange(n_tied, dtype=np.int64)])
        se = proposals.ScoredEdits(scores, edits, "replace")
        fwd = se.ranked(quota, reverse=False)
        rev = se.ranked(quota, reverse=True)
        assert quota <= len(fwd) <= 2 * quota
        assert {e[1] for e in fwd} == {e[1] for e in rev}
    # Cut class starting at first=5 with 40 tied members: retains 5 + symmetric 26..27 = 31..32 (never drops to 5!)
    scores = np.concatenate([np.array([10.0, 9.0, 8.0, 7.0, 6.0]), np.full(40, 2.0)])
    edits = np.column_stack([np.zeros(45, dtype=np.int64), np.arange(45, dtype=np.int64)])
    se = proposals.ScoredEdits(scores, edits, "replace")
    fwd = se.ranked(quota, reverse=False)
    rev = se.ranked(quota, reverse=True)
    assert len(fwd) >= 31 and len(fwd) <= 32
    assert {e[1] for e in fwd} == {e[1] for e in rev}
    assert {e[1][2] for e in fwd[:5]} == {0, 1, 2, 3, 4}


# ---------------------------------------------------------------------------
# D06-15, D06-18, D06-19, D06-30, D06-44, D06-45: certify & count_step
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj17")
def test_d06_44_45_sparse_tolerance_tightened_to_1e_12():
    assert certify._SPARSE_SCORE_RELATIVE <= 1e-12
    assert count_step._SPARSE_SCORE_RELATIVE <= 1e-12
    rng = np.random.default_rng(4445)
    lay = _mock_layout(rng, samples=8, block_haps=(3, 3), block_bins=(2, 2))
    rows = np.array([[0, 0], [1, 1]], dtype=np.int64)
    pen = emissions.as_penalties(1.5, lay.total_bins)
    pf = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    removal = pf.removal_scores()
    trial = np.array([[0, 0], [2, 2]], dtype=np.int64)
    sparse_vals, _ = pf.replacement_scores(1, trial[1], trial, removal)
    exact_vals = objective.panel_scores(lay, trial, pen)
    # Allow for floating-point reduction order below the scale of a call.
    assert_allclose(sparse_vals, exact_vals, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("aj23")
def test_d06_15_smooth_trap_activation_continuous_across_limit():
    # Pure mosaic path (0, 1) over panel [(0, 0), (1, 1), (2, 2)] with exact gain swept across limit!
    # Construct 1 sample where adding (0, 1) gains G nats over [(0,0), (1,1), (2,2)].
    def run_at_gain(g_val, limit=10.0):
        # 2 blocks, 3 haps each, 1 bin each, huge penalty so (0, 1) cannot be mimicked without switching
        b0 = np.full((1, 6, 1), -50.0, dtype=np.float64)
        b1 = np.full((1, 6, 1), -50.0, dtype=np.float64)
        # (0, 0) in b0 is pair 0, (1, 1) in b1 is pair 2; make panel [(0,0),(1,1),(2,2)] score 0.0 via (0,0)
        b0[0, emissions.pair_index(0, 0), 0] = 0.0
        b1[0, emissions.pair_index(0, 0), 0] = 0.0
        # Make (0,1) homozygote score g_val: b0=(0,0)=0, b1=(1,1)=g_val (penalty=100 so switching (0,0)->(1,1) costs 200!)
        b1[0, emissions.pair_index(1, 1), 0] = g_val
        lay = _layout_from_blocks([b0, b1])
        panel = [(0, 0), (1, 1), (2, 2)]
        pen = emissions.as_penalties(100.0, 2)
        pf = certify.PanelForwards(lay, np.asarray(panel, np.int64), pen, 2)
        base = objective.panel_scores(lay, np.asarray(panel, np.int64), pen)
        cost = criterion.CountCost(4, limit, 0.0)
        geom = geometry.RowGeometry([np.eye(3, dtype=np.int8), np.eye(3, dtype=np.int8)])
        cs = count_step.CountStep(
            layout=lay,
            penalty=pen,
            code=criterion.FounderCode(limit),
            samples=1,
            geometry=geom,
            config=CountRuleParameters(),
            score=lambda p: objective.panel_scores(lay, np.asarray(p, np.int64), pen),
        )
        outside = [(0, 1)]
        totals = np.array([g_val], dtype=np.float64)
        confirmed = cs._trap_confirmed(panel, outside, np.array([0], np.int64), totals, pf, base, cost)
        return confirmed, cs._last_trap_seeds

    # Well below soft_limit (0.75 * 10 = 7.5): not activated
    c_low, seeds_low = run_at_gain(5.0)
    assert not c_low and seeds_low is None
    # Inside ramp (8.0 -> u = 0.2 -> ceil(0.2 * 3) = 1 prioritized seed among overlapping founders {0, 1})
    c_mid, seeds_mid = run_at_gain(8.0)
    assert c_mid and seeds_mid is not None and len(seeds_mid) == 1 and seeds_mid[0] in (0, 1)
    # Right below limit (10.0 - 1e-4) vs right above limit (10.0 + 1e-4): IDENTICAL full-panel activation!
    c_bm, seeds_bm = run_at_gain(10.0 - 1e-4)
    c_bp, seeds_bp = run_at_gain(10.0 + 1e-4)
    assert c_bm is True and c_bp is True
    assert seeds_bm is None and seeds_bp is None  # None means all K seeds run!


@pytest.mark.method_unit("aj23")
def test_d06_18_run_seed_births_lossless_settle_keeps_post_settle_winner_beyond_old_cap(monkeypatch):
    """8 distinct seed endpoints where endpoint #7 has lower pre-settle LL (due to a pure row) but highest
    post-settle LL: lossless bound-driven settling finds endpoint #7 instead of capping at 6."""

    class _FakeCounter:
        _last_trap_seeds = None

        def settle(self, panel, scores, key=None):
            # Endpoints 0..6 lose 20 nats when settled; endpoint 7 keeps its full score (highest post-settle LL!)
            tag = panel[-1][0]
            if tag == 7:
                return panel, scores.copy(), dict(removed_pure=0, decided=None), True
            dropped = scores - 20.0
            return panel[:-1], dropped, dict(removed_pure=1, decided=None), True

        def growth_test(self, scores, base, size, inc):
            return criterion._test(scores - base, criterion.CountCost(size, 1.0, 0.0), True)

    class _FakeSearch:
        def __init__(self):
            self.selected = [(i, 0) for i in range(8)]
            self.baseline_scores = np.array([10.0], dtype=np.float64)
            self.likelihood = 10.0
            self.count_steps = 1
            self.count = dict(seed_refits=0)
            self.events = []
            self.counter = _FakeCounter()
            self.tie_settings = ties.TieSettings()
            self.seed_families = {}
            self.candidates = []

        def concurrent(self, fn, items):
            return [fn(it) for it in items]

        def panel_link(self, panel):
            return 0.0

        def class_winner(self, kind, items, value, content, **_kw):
            return max(items, key=value)

    search = _FakeSearch()
    # 8 distinct refits: endpoints 0..6 have pre-settle LL = 30..24, endpoint 7 has pre-settle LL = 23 (8th!),
    # yet after settle endpoints 0..6 drop to 10..4 while endpoint 7 stays at 23 -> true post-settle winner!
    fake_refits = [
        (search.selected + [(i, 1)], np.array([30.0 - i], dtype=np.float64), 30.0 - i, [dict(accepted="replace")])
        for i in range(8)
    ]
    monkeypatch.setattr(count_step, "refit_seeds", lambda s, chosen, cache: fake_refits)
    best, cands = count_step._run_seed_births(search)
    assert best is not None
    assert_allclose(best[0], 23.0, **FLOAT_TOL)
    assert best[1][-1] == (7, 1)
    assert all(not ev["settle"].get("skipped_settle_cap", False) for ev in search.events if ev["stage"] == "count_seed")


@pytest.mark.method_unit("aj21")
def test_d06_19_deletion_tests_all_founders_across_tie_seam():
    """Founder 0 has slightly higher V(P\\0) and PASSES; founder 1 fails the founder gate -> deletion() deletes 1."""
    rng = np.random.default_rng(1919)
    lay = _mock_layout(rng, samples=12, block_haps=(3, 3), block_bins=(2, 2))
    panel = [(0, 0), (1, 1), (2, 2)]
    pen = emissions.as_penalties(1.0, lay.total_bins)
    pf = certify.PanelForwards(lay, np.asarray(panel, np.int64), pen, lay.total_bins)
    base = objective.panel_scores(lay, np.asarray(panel, np.int64), pen)
    # Give every founder huge positive margin via zero cost, then let founder gate reject ONLY the 2nd ordered founder.
    totals = objective.column_sums(np.ascontiguousarray(pf.removal_scores()))
    ordered = np.argsort(-totals)
    second_founder = int(ordered[1])
    geom = geometry.RowGeometry([np.eye(3, dtype=np.int8), np.eye(3, dtype=np.int8)])
    cs = count_step.CountStep(
        layout=lay,
        penalty=pen,
        code=criterion.FounderCode(-1000.0),
        samples=12,
        geometry=geom,
        config=CountRuleParameters(),
        score=lambda p: objective.panel_scores(lay, np.asarray(p, np.int64), pen),
        admits=lambda p, focal, kind, thr: focal != second_founder,
    )
    out = cs.deletion(panel, pf, base)
    assert out is not None
    record, rest, _ = out
    assert record["deleted"] is True and record["founder"] == second_founder and rest is not None


@pytest.mark.method_unit("aj21")
def test_d06_30_and_d06_01_shadow_decision_coherent_ambiguity_and_gate_band():
    """Across margin = -eps <-> +eps under a clear gate rejection, ambiguous stays False (no inverted cliff).
    Across G_free = thr - eps <-> thr + eps inside the gate uncertainty band, ambiguous stays True symmetrically."""
    code = criterion.FounderCode(5.0 + math.log(3.0 * 2.0 / 4.0))
    cost = code.at(3)
    assert_allclose(cost.threshold, 5.0, **FLOAT_TOL)
    cfg = CountRuleParameters(bootstrap_resamples=200)
    geom = geometry.RowGeometry([np.eye(3, dtype=np.int8)])
    # Construct sample score differences with high variance so bootstrap band straddles 0 on both sides of margin=0.
    # Remember: total margin = sum(d) - S*start - threshold, sequence margin = sum(d) - threshold;
    # here larger - smaller == larger - shadow == diff, so min(m_d, m_q) = m_d = sum(diff) - S*start - threshold.
    target_sum = cost.threshold + 20 * cost.start
    base_diff = np.array([4.0, -4.0] * 10, dtype=np.float64) + target_sum / 20.0
    smaller = np.zeros(20, dtype=np.float64)
    panel = [(0,), (1,), (2,)]
    rest = [(0,), (1,)]

    class _StubGate:
        def __init__(self, g_val):
            self.g_val = g_val

        def __call__(self, p, f, k, thr):
            return self.g_val > thr

        def gate_outcome(self, p, f, k, thr):
            band = founder_gate._gate_uncertainty_band(thr)
            return self.g_val > thr, self.g_val - thr, band

    def make_cs(gate):
        return count_step.CountStep(
            layout=_layout_from_blocks([np.zeros((20, 6, 1))]),
            penalty=0.0,
            code=code,
            samples=20,
            geometry=geom,
            config=cfg,
            score=lambda _p: smaller.copy(),
            admits=gate,
        )

    # 1. Clear gate rejection (G = 0.0 << C_K = 5.0, band = 1.0): ambiguous == False on BOTH sides of margin = 0!
    cs_rej = make_cs(_StubGate(0.0))
    d_neg, _, _ = cs_rej.shadow_decision(panel, rest, 2, base_diff - 0.01, smaller, "deletion", None)
    d_pos, _, _ = cs_rej.shadow_decision(panel, rest, 2, base_diff + 0.01, smaller, "deletion", None)
    r_neg = d_neg.resolve(cfg)
    r_pos = d_pos.resolve(cfg)
    assert not r_neg.accept_larger and not r_pos.accept_larger
    assert r_neg.ambiguous is False and r_pos.ambiguous is False

    # 2. Borderline near-threshold gate outcome (G = 5.0 - 0.05 vs 5.0 + 0.05, band = 1.0):
    #    ambiguous == True symmetrically on BOTH sides of G_free == threshold!
    cs_bm = make_cs(_StubGate(4.95))
    cs_bp = make_cs(_StubGate(5.05))
    strong = np.full(20, (target_sum + 40.0) / 20.0, dtype=np.float64)  # unambiguously passing path-code test
    r_bm = cs_bm.shadow_decision(panel, rest, 2, strong, smaller, "deletion", None)[0].resolve(cfg)
    r_bp = cs_bp.shadow_decision(panel, rest, 2, strong, smaller, "deletion", None)[0].resolve(cfg)
    assert not r_bm.accept_larger and r_bm.ambiguous is True
    assert r_bp.accept_larger and r_bp.ambiguous is True


# ---------------------------------------------------------------------------
# D06-01/02/03/05: FB FounderGate continuity, 4-way symmetry, truth & prescreen
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj37")
def test_d06_02_03_05_founder_gate_smooth_across_diploid_flip_and_4way_invariant():
    # Sharp diploid tie flip: sample flips between (0, 1) and (0, 2) where row 2 has 5 private sites.
    sites = 30
    coded = np.zeros((3, sites), dtype=np.int16)
    coded[1, :] = 1
    coded[1, 5:10] = 0
    coded[2, 5:10] = 1
    coded[2, 20:] = 1
    ev_base = np.full((8, sites, 3), 0.1, dtype=np.float32)
    ev_base[:, 0:5, 1] = 2.8
    ev_base[:, 5:10, 1] = 2.8
    ev_base[:, 10:15, 0] = 2.8
    ev_base[:, 15:20, 1] = 2.8
    ev_base[:, 20:, 1] = 2.8
    cols = np.arange(sites, dtype=np.int64)
    kept = np.ones(sites, dtype=np.bool_)
    part = np.zeros(sites, dtype=np.bool_)
    haz = np.full(sites, 1e-6, dtype=np.float64)
    haz[0] = 0.0
    tested = np.array([2], dtype=np.int64)

    ev_m = ev_base.copy()
    ev_m[:, 0, 1] = np.float32(2.8 + 1e-4)
    ev_p = ev_base.copy()
    ev_p[:, 0, 1] = np.float32(2.8 - 1e-4)
    g_m, _ = founder_gate.mosaic_evidence_components(ev_m, cols, kept, part, haz, coded, tested, coded, True, FLOOR, 2)
    g_p, _ = founder_gate.mosaic_evidence_components(ev_p, cols, kept, part, haz, coded, tested, coded, True, FLOOR, 2)
    # Formerly a 77.24-nat Viterbi cliff; smooth FB changes by < 0.05 nats across +/- 1e-4.
    assert abs(float(g_p[0]) - float(g_m[0])) < 0.05

    # 4-way invariance (REF/ALT swap, chromosome mirror, founder perm, negative latent relabel)
    rng = np.random.default_rng(777)
    coded4 = rng.integers(0, 2, size=(5, 60)).astype(np.int16)
    coded4[1, 10:15] = -2
    coded4[3, 10:15] = -2
    coded4[4, 20:25] = -5
    ev4 = rng.uniform(0.1, 2.5, size=(10, 60, 3)).astype(np.float32)
    haz4 = np.concatenate([[0.0], rng.uniform(1e-5, 5e-4, 59)])
    kept4 = np.ones(60, dtype=np.bool_)
    part4 = np.any(coded4 < 0, axis=0)
    cols4 = np.arange(60, dtype=np.int64)
    t4 = np.arange(5, dtype=np.int64)
    g0, sw0 = founder_gate.mosaic_evidence_components(ev4, cols4, kept4, part4, haz4, coded4, t4, coded4, True, FLOOR, 2)
    # REF/ALT
    c_ra = np.where(coded4 >= 0, 1 - coded4, coded4).astype(np.int16)
    g_ra, sw_ra = founder_gate.mosaic_evidence_components(
        np.ascontiguousarray(ev4[:, :, ::-1]), cols4, kept4, part4, haz4, c_ra, t4, c_ra, True, FLOOR, 2
    )
    assert_allclose(g_ra, g0, **FLOAT_TOL)
    assert_allclose(sw_ra, sw0, **FLOAT_TOL)
    # Mirror
    haz4_rev = np.concatenate([[0.0], haz4[1:][::-1]])
    c_mir = np.ascontiguousarray(coded4[:, ::-1])
    g_mir, sw_mir = founder_gate.mosaic_evidence_components(
        np.ascontiguousarray(ev4[:, ::-1, :]), cols4, kept4, np.ascontiguousarray(part4[::-1]), haz4_rev, c_mir, t4, c_mir, True, FLOOR, 2
    )
    assert_allclose(g_mir, g0, **FLOAT_TOL)
    assert_allclose(sw_mir, sw0, **FLOAT_TOL)
    # Row permutation
    perm = np.array([3, 1, 4, 0, 2], dtype=np.int64)
    inv_p = np.argsort(perm)
    c_p = np.ascontiguousarray(coded4[perm])
    g_p, sw_p = founder_gate.mosaic_evidence_components(ev4, cols4, kept4, part4, haz4, c_p, inv_p, c_p, True, FLOOR, 2)
    assert_allclose(g_p, g0, **FLOAT_TOL)
    assert_allclose(sw_p, sw0, **FLOAT_TOL)
    # Negative latent relabelling
    c_lat = np.where(coded4 == -2, -99, np.where(coded4 == -5, -17, coded4)).astype(np.int16)
    g_lat, sw_lat = founder_gate.mosaic_evidence_components(ev4, cols4, kept4, part4, haz4, c_lat, t4, c_lat, True, FLOOR, 2)
    assert_allclose(g_lat, g0, **FLOAT_TOL)
    assert_allclose(sw_lat, sw0, **FLOAT_TOL)


@pytest.mark.method_unit("aj37")
def test_d06_01_02_03_05_founder_gate_known_truth_and_prescreen_soundness():
    """Known truth at K=4 and K=30: 0 false admissions (1sw, 2sw, deletion shadow), 0 true-founder drops,
    and lossless U_seq,FB >= G_free prescreen soundness."""
    for K in (4, 30):
        rng = np.random.default_rng(5000 + K)
        sites, carriers = 300, 15
        samples = max(48, 2 * K + 10)
        base = rng.integers(0, 2, size=(K, sites)).astype(np.int8)
        cols = np.arange(sites, dtype=np.int64)
        kept = np.ones(sites, dtype=np.bool_)
        part = np.zeros(sites, dtype=np.bool_)
        haz = np.full(sites, 2e-5, dtype=np.float64)
        haz[0] = 0.0
        kept_idx = np.arange(sites, dtype=np.int32)
        step_c = founder_gate._precompute_step_c_kernel(kept_idx, haz, FLOOR, K)

        d_extra = base[0].copy()
        diff01 = np.flatnonzero(base[0] != base[1])[:30]
        d_extra[diff01] = base[1, diff01]
        d_mask = np.zeros(sites, dtype=bool)
        d_mask[diff01] = True

        for name, extra, dm in (
            ("founder", rng.integers(0, 2, size=sites).astype(np.int8), None),
            ("1sw_rec", np.concatenate([base[0, :150], base[1, 150:]]), None),
            ("2sw_rec", np.concatenate([base[0, :100], base[1, 100:200], base[2, 200:]]), None),
            ("del_shadow", d_extra, d_mask),
        ):
            haps = np.vstack([base, extra])
            labels = rng.integers(0, K, size=(samples, 2))
            if dm is not None:
                labels[:carriers, 0] = 0
                labels[:carriers, 1] = 1
                ev = _sim_gl(base, labels, 4.0, rng, dropout_sites=dm, dropout_founder=0)
            else:
                labels[:carriers, 0] = K
                labels[:carriers, 1] = 2
                ev = _sim_gl(haps, labels, 4.0, rng)
            coded = haps.astype(np.int16)
            g, sw = founder_gate.mosaic_evidence_components(
                ev, cols, kept, part, haz, coded, np.array([K], np.int64), coded, True, FLOOR, 2
            )
            pruned, u_bound = founder_gate._fb_seq_prescreen_kernel(
                ev, cols, part, kept_idx, step_c, coded, K, coded, True,
                float(founder_gate._FB_1D_BETA), float(ev.max()), float(founder_gate._FB_PRESCREEN_EPS_CUT), 15.0,
            )
            if name == "founder":
                assert g[0] > 100.0
                assert not pruned
            else:
                assert g[0] <= 1.0
                if name in ("1sw_rec", "2sw_rec"):
                    assert pruned and u_bound <= 15.0
                    assert sw[0] > 5.0
                if pruned:
                    assert u_bound + 1e-6 >= g[0]

    # working_bytes remains monotonic and bounded (< 2 GiB) at L=1M, K=31, w=76.
    wb_small = founder_gate.working_bytes(10_000, 8, 4, 40)
    wb_big = founder_gate.working_bytes(1_000_000, 31, 76, 200)
    assert wb_small < wb_big < (2 << 30)


# ---------------------------------------------------------------------------
# D06-27: RowGeometry smooth Laplace-regularised expected allele distance
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj32")
def test_d06_27_row_geometry_laplace_distance_continuous_and_symmetric():
    # 1. Zero overlap yields smooth 0.5 (not n_sites + 1), ranking 99/100 match ahead of 1/1 match ahead of 0/0 ahead of 1/1 mismatch.
    n = 100
    target = np.zeros(n, dtype=np.int8)
    c_99_100 = np.zeros(n, dtype=np.int8)
    c_99_100[0] = 1  # 1 mismatch out of 100 -> (1.5 / 101) = 0.01485
    c_1_1_ok = np.full(n, -1, dtype=np.int8)
    c_1_1_ok[0] = 0  # 0 mismatches out of 1 -> (0.5 / 2) = 0.25
    c_0_0 = np.full(n, -1, dtype=np.int8)  # 0 overlap -> (0.5 / 1) = 0.5
    c_1_1_bad = np.full(n, -1, dtype=np.int8)
    c_1_1_bad[0] = 1  # 1 mismatch out of 1 -> (1.5 / 2) = 0.75
    calls = np.vstack([target, c_99_100, c_1_1_ok, c_0_0, c_1_1_bad])
    g = geometry.RowGeometry([calls])
    assert g.nearest_options(0, 0, (1, 2, 3, 4)) == (1,)
    assert g.nearest_options(0, 0, (2, 3, 4)) == (2,)
    assert g.nearest_options(0, 0, (3, 4)) == (3,)

    # 2. Soft alt_probabilities break integer Hamming ties smoothly and preserve REF/ALT & mirror symmetry.
    hard = np.array([[0, 0, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1]], dtype=np.int8)
    probs = np.array([[0.05, 0.10, 0.95, 0.90], [0.05, 0.55, 0.95, 0.90], [0.05, 0.98, 0.95, 0.90]], dtype=np.float64)
    g_soft = geometry.RowGeometry([hard], alt_probabilities=[probs])
    assert g_soft.nearest_options(0, 0, (1, 2)) == (1,)
    # REF/ALT swap and mirror preserve exact distances
    d_orig = geometry._laplace_distances(hard[0], hard[1:], probs[0], probs[1:])
    d_swap = geometry._laplace_distances(1 - hard[0], 1 - hard[1:], 1.0 - probs[0], 1.0 - probs[1:])
    d_mir = geometry._laplace_distances(hard[0, ::-1], hard[1:, ::-1], probs[0, ::-1], probs[1:, ::-1])
    assert_allclose(d_swap, d_orig, **FLOAT_TOL)
    assert_allclose(d_mir, d_orig, **FLOAT_TOL)


# ---------------------------------------------------------------------------
# D06-36: Boltzmann FB posterior painting, conditional_fields, fixed_paint_delta, boundary_vote_matrix
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj15")
def test_d06_36_boltzmann_posterior_proposals_and_boundary_votes_smooth_and_consistent():
    rng = np.random.default_rng(3636)
    lay = _mock_layout(rng, samples=12, block_haps=(4, 4, 4), block_bins=(3, 3, 3))
    rows = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.int64)
    pen = emissions.as_penalties(1.2, lay.total_bins)
    fwd, rev, differs = objective.painting_both(lay, rows, pen, 32, lambda: 2)
    assert differs is False and fwd is rev
    assert fwd.ndim == 3 and fwd.dtype == np.float32
    assert_allclose(fwd.sum(axis=2), 1.0, rtol=1e-5, atol=1e-5)

    # 1. Exact algebraic identity: 2-cycle splice delta from conditional_fields == fixed_paint_delta!
    b = 1
    em_b = lay.block(b)
    sl = np.ascontiguousarray(fwd[:, lay.offsets[b] : lay.offsets[b + 1], :])
    unary, pair = proposals.conditional_fields(em_b, sl, rows[:, b], 3, 4)
    old_b = rows[:, b]
    new_b = old_b[np.array([1, 0, 2], dtype=np.int64)]
    delta_fpd = proposals.fixed_paint_delta(em_b, sl, old_b, new_b, 3)
    delta_cf = unary[0, old_b[1]] + unary[1, old_b[0]] + pair[0, 1]
    assert_allclose(delta_cf, delta_fpd, **FLOAT_TOL)

    # 2. Thread-count invariance (1 vs 2 threads)
    prev_t = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        u1, p1 = proposals.conditional_fields(em_b, sl, rows[:, b], 3, 4)
        numba.set_num_threads(min(2, prev_t))
        u2, p2 = proposals.conditional_fields(em_b, sl, rows[:, b], 3, 4)
    finally:
        numba.set_num_threads(prev_t)
    assert_allclose(u1, u2, **FLOAT_TOL)
    assert_allclose(p1, p2, **FLOAT_TOL)

    # Reassemble one-sample tiles and check the full distribution.
    pieces = list(objective.posterior_tiles(lay, rows, pen, 1e-9, lambda: 1))
    assert len(pieces) == 12
    assert_allclose(np.concatenate([post for _, post in pieces]), fwd, **FLOAT_TOL)

    # 4. boundary_vote_matrix: zero spurious cross-switches on tied staying samples & total votes == 2 * S!
    tied_post = np.zeros((4, 2, 10), dtype=np.float32)  # K=4 -> Q=10; (0,1)=1, (2,3)=8
    tied_post[:, :, 1] = 0.5
    tied_post[:, :, 8] = 0.5
    votes = proposals.boundary_vote_matrix(tied_post, 1, 4)
    assert_allclose(votes, np.diag([2.0, 2.0, 2.0, 2.0]), **FLOAT_TOL)
    votes_real = proposals.boundary_vote_matrix(fwd, int(lay.offsets[1]), 3)
    assert_allclose(votes_real.sum(), 2.0 * 12, rtol=1e-5, atol=1e-5)

    # 5. Smoothness across emission tie (no jump at eps = -1e-4 vs +1e-4)
    em_tie = np.zeros((4, 3, 2), dtype=np.float64)
    em_tie[:, 0, :] = 1.0
    em_tie[:, 2, :] = 1.0
    r2 = np.array([[0], [1]], dtype=np.int64)
    p2_pen = emissions.as_penalties(1.0, 2)
    em_m = em_tie.copy()
    em_m[:, 0, 0] += 1e-4
    em_p = em_tie.copy()
    em_p[:, 2, 0] += 1e-4
    post_m, _, _ = objective.painting_both(_layout_from_blocks([em_m]), r2, p2_pen, 8, lambda: 1)
    post_p, _, _ = objective.painting_both(_layout_from_blocks([em_p]), r2, p2_pen, 8, lambda: 1)
    u_m, _ = proposals.conditional_fields(em_m, post_m, r2[:, 0], 2, 2)
    u_p, _ = proposals.conditional_fields(em_p, post_p, r2[:, 0], 2, 2)
    assert np.max(np.abs(u_p - u_m)) < 1e-3


# ---------------------------------------------------------------------------
# Rev452-Upstream regression tests: B2, M7, m3, m5b
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj15")
def test_b2_boundary_vote_matrix_posterior_exact_k3_parity_and_mirror_symmetry():
    """B2: O(S * K^3) _boundary_vote_matrix_posterior matches naive O(S * K^4) oracle within floating-point tolerance and is mirror-symmetric."""
    def _naive_votes(sample_paths, boundary_bin, k):
        first_arr, second_arr = objective.pair_lists(np.ones(k, np.bool_))
        n_states = len(first_arr)
        votes = np.zeros((k, k), dtype=np.float64)
        for s in range(sample_paths.shape[0]):
            p1 = sample_paths[s, boundary_bin - 1].astype(np.float64)
            p2 = sample_paths[s, boundary_bin].astype(np.float64)
            st = np.minimum(p1, p2)
            for q in range(n_states):
                if st[q] > 0.0:
                    votes[first_arr[q], first_arr[q]] += st[q]
                    votes[second_arr[q], second_arr[q]] += st[q]
            d1 = p1 - st
            d2 = p2 - st
            rem1, rem2 = float(d1.sum()), float(d2.sum())
            if rem1 > 1e-12 and rem2 > 1e-12:
                inv_rem = 1.0 / (0.5 * (rem1 + rem2))
                for q1 in range(n_states):
                    if d1[q1] <= 0.0:
                        continue
                    a1, b1 = int(first_arr[q1]), int(second_arr[q1])
                    for q2 in range(n_states):
                        if d2[q2] <= 0.0:
                            continue
                        a2, b2 = int(first_arr[q2]), int(second_arr[q2])
                        w = d1[q1] * d2[q2] * inv_rem
                        direct = (a1 == a2) + (b1 == b2)
                        crossed = (a1 == b2) + (b1 == a2)
                        if direct > crossed or a1 == b1 or a2 == b2:
                            votes[a1, a2] += w
                            votes[b1, b2] += w
                        elif crossed > direct:
                            votes[a1, b2] += w
                            votes[b1, a2] += w
                        else:
                            hw = 0.5 * w
                            votes[a1, a2] += hw
                            votes[b1, b2] += hw
                            votes[a1, b2] += hw
                            votes[b1, a2] += hw
        return votes

    rng = np.random.default_rng(45202)
    for k in (4, 10):
        q_n = k * (k + 1) // 2
        raw = rng.dirichlet(np.full(q_n, 0.3), size=(12, 2)).astype(np.float32)
        # Deliberately scale bin 0 vs bin 1 differently on sample 0 (mimicking unequal tapered mass) to test rem symmetry!
        raw[0, 0] *= np.float32(0.85)
        raw[0, 1] *= np.float32(0.93)
        # Tiny remainder below old 1e-7 cutoff on sample 1 to confirm no asymmetric 1e-7 drop!
        raw[1, 0] = 0.0
        raw[1, 1] = 0.0
        raw[1, 0, 1] = np.float32(1.0 - 5e-8)
        raw[1, 0, 2] = np.float32(5e-8)
        raw[1, 1, 1] = np.float32(1.0 - 5e-8)
        raw[1, 1, 3] = np.float32(5e-8)

        got = proposals.boundary_vote_matrix(raw, 1, k)
        ref = _naive_votes(raw, 1, k)
        # Allow for floating-point reduction order below the scale of a call.
        assert_allclose(got, ref, rtol=1e-9, atol=1e-10)
        # Exact mirror transpose symmetry: reversing bin 0 <-> bin 1 transposes the vote matrix!
        got_rev = proposals.boundary_vote_matrix(np.ascontiguousarray(raw[:, ::-1, :]), 1, k)
        # Allow for floating-point reduction order below the scale of a call.
        assert_allclose(got_rev, got.T, rtol=1e-9, atol=1e-10)

    # K = 30 scalability & exact mirror symmetry smoke test.
    k30 = 30
    q30 = k30 * (k30 + 1) // 2
    p30 = rng.dirichlet(np.full(q30, 0.1), size=(16, 2)).astype(np.float32)
    v30 = proposals.boundary_vote_matrix(p30, 1, k30)
    v30_rev = proposals.boundary_vote_matrix(np.ascontiguousarray(p30[:, ::-1, :]), 1, k30)
    # Allow for floating-point reduction order below the scale of a call.
    assert_allclose(v30_rev, v30.T, rtol=1e-9, atol=1e-10)
    assert_allclose(v30.sum(), 2.0 * 16, rtol=1e-5, atol=1e-5)


@pytest.mark.method_unit("aj15")
def test_m7_tiling_preserves_tied_state_evidence_votes_and_move_scores(monkeypatch):
    """All ten distinct-row ties contribute regardless of the working memory threshold."""
    k = 5
    q = k * (k + 1) // 2
    samples = 7
    rows = np.column_stack([np.zeros(k, np.int64), np.arange(k)])
    first = np.broadcast_to(np.array([0.0, -2.0, -4.0])[None, :, None], (samples, 3, 1)).copy()
    layout = _layout_from_blocks([first, np.zeros((samples, q, 1))])
    penalties = emissions.as_penalties(2.0, 2)
    for capacity in (1, 2, samples):
        monkeypatch.setattr(objective, "_POSTERIOR_TILE_BYTES", capacity * q * 2 * 4)
        for perm in (np.arange(k), np.arange(k)[::-1]):
            order = rows[perm]
            old = order[:, 0]
            new = old.copy()
            new[0] = 1
            vote = delta = 0.0
            seen = 0
            for take, post in objective.posterior_tiles(layout, order, penalties, 32, lambda: 1):
                assert len(post) <= capacity
                seen += len(post)
                assert_allclose(post.sum(axis=2), 1.0, rtol=1e-6, atol=1e-7)
                vote += proposals.boundary_vote_matrix(post, 1, k).sum()
                delta += proposals.fixed_paint_delta(first[take], post[:, :1], old, new, k)
            assert seen == samples
            # Two strands and 2/K expected copies of the changed founder per sample.
            assert_allclose([vote, delta], [2 * samples, -4 * samples / k], rtol=1e-6, atol=1e-7)


@pytest.mark.method_unit("aj33")
def test_m3_bounded_shadow_subset_chromosome_mirror_and_reverse_symmetry():
    """m3: _bounded_shadow_subset is strictly invariant under both chromosome mirror and reverse across budgets,
    and runs in O(budget * len(choices)) on wide domains (n_var = 30,000, budget = 2048)."""
    import time

    for choices in (
        ((0, 1, 2), (0, 1, 2), (0, 1, 2)),
        ((0, 1), (0, 1, 2), (0, 1, 2, 3), (0, 1)),
        ((0, 1, 2), (0,), (0, 1), (0, 1, 2, 3)),
        # Sparse path (n_var = 70 > 64) with heterogeneous option lengths.
        tuple((0, 1, 2) if i % 3 == 0 else (0, 1) for i in range(70)),
    ):
        choices_m = choices[::-1]
        for budget in (2, 3, 5, 6, 7, 8, 11, 16, 25):
            first_c = tuple(o[0] for o in choices)
            last_c = tuple(o[-1] for o in choices)
            sub_f = shadow_family._bounded_shadow_subset(choices, first_c, budget, reverse=False)
            sub_r = shadow_family._bounded_shadow_subset(choices, last_c, budget, reverse=True)
            assert len(sub_f) <= budget
            assert sub_f == sub_r
            sub_mf = shadow_family._bounded_shadow_subset(choices_m, first_c[::-1], budget, reverse=False)
            sub_mr = shadow_family._bounded_shadow_subset(choices_m, last_c[::-1], budget, reverse=True)
            assert sub_mf == sub_mr
            assert {p[::-1] for p in sub_f} == set(sub_mf)

    # Wide domain scalability check (30,000 varying slots x 29 options, budget = 2048): must complete well under 1.0s!
    wide_choices = (tuple(range(29)),) * 30_000
    t0 = time.perf_counter()
    sub_wide = shadow_family._bounded_shadow_subset(wide_choices, (0,) * 30_000, 2048, reverse=False)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"_bounded_shadow_subset took {elapsed:.3f}s on 30,000 slots"
    assert len(sub_wide) == 2048


@pytest.mark.method_unit("aj32")
def test_m5b_row_geometry_from_panels_ignores_placeholder_half_alt_probability():
    """m5b: RowGeometry.from_panels guards against placeholder all-0.5 alt_probability arrays."""
    calls = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]], dtype=np.int8)
    placeholder_panel = ComponentPanel(
        index=0,
        start=0,
        stop=1,
        positions=np.arange(4, dtype=np.int64) * 100,
        released=calls,
        inference=calls,
        kept=np.ones(4, dtype=np.bool_),
        alt_probability=np.full((3, 4), 0.5, dtype=np.float64),
        support=np.ones((3, 4), dtype=np.float64),
        atomic_offsets=np.array([0], dtype=np.int64),
        atomic_site_starts=np.array([0], dtype=np.int64),
        rows=np.arange(3, dtype=np.int32)[:, None],
    )
    geom = geometry.RowGeometry.from_panels([placeholder_panel])
    assert geom.alt_probabilities[0] is None
    # Row 1 (1 mismatch) must strictly beat row 2 (4 mismatches) as nearest to row 0 (not tied at 0.5!).
    assert geom.nearest_options(0, 0, (1, 2)) == (1,)


# ---------------------------------------------------------------------------
# GAP G1: Independent uncheckpointed dense FB reference for FounderGate
# ---------------------------------------------------------------------------


def _dense_diploid_fb_reference(
    evidence,
    columns,
    kept,
    partial,
    hazards,
    coded,
    tested,
    site_lat_start,
    site_lat_count,
    has_alt_unk,
    floor,
):
    """Uncheckpointed textbook dense (K^2 x K^2) Kronecker Li-Stephens FB reference for _fb_diploid_accum_kernel."""
    from haplotype_reconstruction.science.assembly.refinement.objective import pair_code7
    from haplotype_reconstruction.science.assembly.site_viterbi import site_emissions
    from haplotype_reconstruction.science.shared.emissions import centred_likelihoods

    samples = evidence.shape[0]
    k, length = coded.shape
    ts = len(tested)
    n_channels = 3 if has_alt_unk else 2
    total_lat = int(site_lat_start[-1] + site_lat_count[-1]) if length > 0 else 0
    N_f = np.zeros((ts, length), dtype=np.float64)
    E_r = np.zeros((ts, length), dtype=np.float64)
    E_slot = np.zeros((ts, n_channels, length), dtype=np.float64)
    E_lat = np.zeros((ts, max(1, total_lat)), dtype=np.float64)
    k2 = k * k
    eye_k = np.eye(k, dtype=np.float64)
    ones_k = np.ones((k, k), dtype=np.float64)

    for s in range(samples):
        act_f: list[int] = []
        act_rho: list[float] = []
        mass = 0.0
        for f in range(length):
            if act_f:
                mass += float(hazards[f])
            if not kept[f]:
                continue
            col = int(columns[f])
            ok, _, _, _ = centred_likelihoods(
                float(evidence[s, col, 0]), float(evidence[s, col, 1]), float(evidence[s, col, 2])
            )
            if not ok:
                continue
            if not act_f:
                act_rho.append(0.0)
            else:
                rho = -math.expm1(-mass) if mass > 0.0 else 0.0
                act_rho.append(min(1.0, max(float(floor), rho)))
            act_f.append(f)
            mass = 0.0
        n_act = len(act_f)
        if n_act == 0:
            continue

        em_all = np.zeros((n_act, 7), dtype=np.float64)
        emit_lin = np.zeros((n_act, k2), dtype=np.float64)
        for t, f in enumerate(act_f):
            col = int(columns[f])
            em = np.zeros(7, dtype=np.float64)
            site_emissions(
                float(evidence[s, col, 0]),
                float(evidence[s, col, 1]),
                float(evidence[s, col, 2]),
                bool(partial[f]),
                em,
            )
            em_all[t] = em
            n_cls = 7 if partial[f] else 3
            em_lin = np.exp(em[:n_cls] - np.max(em[:n_cls]))
            mat = np.empty((k, k), dtype=np.float64)
            for a in range(k):
                ha = int(coded[a, f])
                for b in range(k):
                    mat[a, b] = em_lin[pair_code7(ha, int(coded[b, f]))]
            emit_lin[t] = mat.ravel()

        # Uncheckpointed dense forward pass on full ordered K^2 state space.
        alpha = np.empty((n_act, k2), dtype=np.float64)
        a0 = emit_lin[0]
        s0 = float(a0.sum())
        alpha[0] = (a0 / s0) if s0 > 1e-300 else np.full(k2, 1.0 / k2)
        t_mats = [None]
        for t in range(1, n_act):
            rho = act_rho[t]
            t1 = (1.0 - rho) * eye_k + (rho / k) * ones_k
            td = np.kron(t1, t1)
            t_mats.append(td)
            at = (alpha[t - 1] @ td) * emit_lin[t]
            st = float(at.sum())
            alpha[t] = (at / st) if st > 1e-300 else np.full(k2, 1.0 / k2)

        # Uncheckpointed dense backward pass on full ordered K^2 state space.
        beta = np.empty((n_act, k2), dtype=np.float64)
        beta[n_act - 1] = np.full(k2, 1.0 / k2)
        for t in range(n_act - 2, -1, -1):
            bt = t_mats[t + 1] @ (beta[t + 1] * emit_lin[t + 1])
            sb = float(bt.sum())
            beta[t] = (bt / sb) if sb > 1e-300 else np.full(k2, 1.0 / k2)

        # Accumulate posterior responsibilities directly from exact ordered-pair gamma[a, b].
        for t, f in enumerate(act_f):
            g_raw = alpha[t] * beta[t]
            tot = float(g_raw.sum())
            if tot <= 1e-300:
                continue
            gamma = (g_raw / tot).reshape(k, k)
            em = em_all[t]
            cnt_lat = int(site_lat_count[f])
            lat_base = int(site_lat_start[f])
            for ti in range(ts):
                r = int(tested[ti])
                ra = int(coded[r, f])
                for p in range(k):
                    dbl = p == r
                    g_w = float(gamma[r, r]) if dbl else float(gamma[r, p] + gamma[p, r])
                    if g_w == 0.0:
                        continue
                    pa = int(coded[p, f])
                    er = float(em[pair_code7(ra, pa)])
                    if ra in (0, 1):
                        opp = 1 - ra
                        ea_opp = float(em[2 if opp == 1 else 0] if dbl else em[pair_code7(opp, pa)])
                        s0_v, s1_v = (er, ea_opp) if ((not dbl) and pa == ra) else (ea_opp, ea_opp)
                    else:
                        s0_v = float(em[0] if dbl else em[pair_code7(0, pa)])
                        s1_v = float(em[2] if dbl else em[pair_code7(1, pa)])
                    N_f[ti, f] += g_w
                    E_r[ti, f] += g_w * er
                    E_slot[ti, 0, f] += g_w * s0_v
                    E_slot[ti, 1, f] += g_w * s1_v
                    if has_alt_unk:
                        if dbl:
                            en_u = float(em[6])
                        elif pa >= 0:
                            en_u = float(em[3 + pa])
                        else:
                            en_u = float(em[5])
                            idx_lat = -2 - pa
                            if cnt_lat > 0 and 0 <= idx_lat < cnt_lat:
                                E_lat[ti, lat_base + idx_lat] += g_w * float(em[6] - em[5])
                        E_slot[ti, 2, f] += g_w * en_u

    # Group A site_max finalisation.
    for ti in range(ts):
        r = int(tested[ti])
        for f in range(length):
            if N_f[ti, f] > 0.0:
                ra = int(coded[r, f])
                if ra in (0, 1):
                    best_opp = max(E_slot[ti, 0, f], E_slot[ti, 1, f])
                    if ra == 0:
                        E_slot[ti, 0, f] = E_r[ti, f]
                        E_slot[ti, 1, f] = best_opp
                    else:
                        E_slot[ti, 0, f] = best_opp
                        E_slot[ti, 1, f] = E_r[ti, f]
    return N_f, E_r, E_slot, E_lat


def _dense_1d_fb_reference(
    E_r,
    E_slot,
    E_lat,
    site_lat_start,
    site_lat_count,
    N_f,
    coded,
    alternative,
    ti,
    r,
    exclude,
    kept_idx,
    kept_step_c,
    n0,
    beta_inv_t,
    mode_seq,
):
    """Uncheckpointed textbook dense (K_a x K_a) tempered 1-D copying FB reference for _fb_1d_one_row."""
    n_seq = len(kept_idx)
    xs = [x for x in range(alternative.shape[0]) if not (exclude and x == r)]
    ka = len(xs)
    if n_seq == 0 or ka == 0:
        return 0.0, 0.0
    nf_seq = np.array([float(N_f[ti, int(f)]) for f in kept_idx], dtype=np.float64)
    tot_n = float(nf_seq.sum())
    if tot_n <= 0.0:
        return 0.0, 0.0
    cum_left = np.cumsum(nf_seq)

    def _e_null(f_i: int, xa: int) -> float:
        if xa >= 0:
            return float(E_slot[ti, xa, f_i])
        val = float(E_slot[ti, 2, f_i])
        cnt = int(site_lat_count[f_i])
        if cnt > 0:
            idx_l = -2 - xa
            if 0 <= idx_l < cnt:
                val += float(E_lat[ti, int(site_lat_start[f_i]) + idx_l])
        return val

    emit = np.empty((n_seq, ka), dtype=np.float64)
    en_mat = np.empty((n_seq, ka), dtype=np.float64)
    for idx in range(n_seq):
        f_i = int(kept_idx[idx])
        nf = nf_seq[idx]
        er = float(E_r[ti, f_i])
        ra = int(coded[r, f_i])
        ll = np.empty(ka, dtype=np.float64)
        for k_i, x in enumerate(xs):
            xa = int(alternative[x, f_i])
            en = _e_null(f_i, xa)
            en_mat[idx, k_i] = en
            if mode_seq:
                if xa == ra:
                    ll[k_i] = 0.0
                elif ra < 0 or xa < 0:
                    ll[k_i] = -founder_gate._SEQ_UNKNOWN_PENALTY
                else:
                    ll[k_i] = -founder_gate._SEQ_MISMATCH_PENALTY
            else:
                ll[k_i] = ((en - er) / (nf + n0)) if nf > 0.0 else 0.0
        scaled = beta_inv_t * ll
        emit[idx] = np.exp(scaled - np.max(scaled))

    eye_a = np.eye(ka, dtype=np.float64)
    ones_a = np.ones((ka, ka), dtype=np.float64)
    off_diag = ones_a - eye_a
    t_mats = [None]
    alpha = np.empty((n_seq, ka), dtype=np.float64)
    alpha[0] = emit[0] / float(emit[0].sum())
    for idx in range(1, n_seq):
        sc = beta_inv_t * float(kept_step_c[idx])
        q = 0.0 if (not math.isfinite(sc) or sc > 680.0) else math.exp(-sc)
        tm = eye_a + q * off_diag
        t_mats.append(tm)
        at = (alpha[idx - 1] @ tm) * emit[idx]
        s_at = float(at.sum())
        alpha[idx] = (at / s_at) if s_at > 1e-300 else np.full(ka, 1.0 / ka)

    beta = np.empty((n_seq, ka), dtype=np.float64)
    beta[n_seq - 1] = np.full(ka, 1.0 / ka)
    for idx in range(n_seq - 2, -1, -1):
        bt = t_mats[idx + 1] @ (beta[idx + 1] * emit[idx + 1])
        s_bt = float(bt.sum())
        beta[idx] = (bt / s_bt) if s_bt > 1e-300 else np.full(ka, 1.0 / ka)

    total_g = 0.0
    total_sw = 0.0
    for idx in range(n_seq):
        f_i = int(kept_idx[idx])
        if nf_seq[idx] > 0.0:
            post = alpha[idx] * beta[idx]
            eta = post / float(post.sum())
            total_g += float(np.dot(eta, float(E_r[ti, f_i]) - en_mat[idx]))
        if idx > 0:
            xi = (alpha[idx - 1][:, None] * t_mats[idx]) * (emit[idx] * beta[idx])[None, :]
            denom = float(xi.sum())
            if denom > 1e-300:
                p_sw = float((xi * off_diag).sum()) / denom
                nl = float(cum_left[idx - 1])
                nr = tot_n - nl
                cov_w = (-math.expm1(-nl)) * (-math.expm1(-nr))
                total_sw += cov_w * p_sw * float(kept_step_c[idx])
    return total_g, total_sw


@pytest.mark.method_unit("aj37")
def test_gap_g1_founder_gate_checkpointed_fb_matches_independent_dense_reference():
    """GAP G1: Checkpointed Numba diploid FB (_fb_diploid_accum_kernel) and 1-D copying FB (G_data, G_seq, G_free, sw1)
    match an independent uncheckpointed dense matrix FB reference to rtol=1e-9, atol=1e-10 across 3+ checkpoint
    segments on multi-block, multi-sample, recombinant, dropout, partial-latent, and true-founder fixtures."""
    rng = np.random.default_rng(45261)
    # Length 600 (> 2 * CHECKPOINT_STEP=256) forces 3 checkpoint segments in both diploid and 1-D FB!
    length = 600
    k = 4

    # Construct 4 founder haplotypes:
    # - rows 0, 1, 2: distinct true founders
    # - row 3: 1-switch recombinant mosaic copying row 0 on [0, 300) and row 1 on [300, 600),
    #   with two blocks of partial/shared-latent negative codes and unkept gaps spanning checkpoint boundaries.
    haps = rng.integers(0, 2, size=(k, length), dtype=np.int16)
    haps[3, :300] = haps[0, :300]
    haps[3, 300:] = haps[1, 300:]

    # Multi-block structure with unkept site gaps straddling checkpoint boundaries (250..262, 508..516).
    kept = np.ones(length, dtype=np.bool_)
    kept[120:132] = False
    kept[250:262] = False
    kept[390:398] = False
    kept[508:516] = False

    # Partial/uncalled sites with both unique and shared negative latent codes across rows.
    partial = np.zeros(length, dtype=np.bool_)
    coded = haps.copy()
    for f in (40, 41, 255, 270, 271, 450, 520, 521):
        partial[f] = True
        coded[0, f] = -7  # shared latent between row 0 and row 2
        coded[2, f] = -7
        coded[1, f] = -3  # unique latent
        if f < 300:
            coded[3, f] = -7  # matches row 0 latent before breakpoint
        else:
            coded[3, f] = -3  # matches row 1 latent after breakpoint

    # Simulate diverse multi-sample cohort: homozygotes, Group-A dropout hets, normal hets, recombinant carriers.
    labels = np.array(
        [
            [0, 1],
            [0, 2],
            [1, 2],
            [2, 2],  # homozygous true founder 2
            [2, 0],  # het carrier of founder 2 (triggers Group A dropout sites where row 2 == row 0)
            [3, 0],  # carrier of recombinant 3 + partner 0
            [3, 1],  # carrier of recombinant 3 + partner 1
            [3, 2],  # carrier of recombinant 3 + partner 2
            [3, 3],  # homozygous recombinant 3
            [1, 1],
        ],
        dtype=np.int64,
    )
    sim_haps = np.where(coded < 0, rng.integers(0, 2, size=coded.shape), coded)
    evidence = _sim_gl(sim_haps, labels, depth=4.5, rng=rng, error=0.02)
    # Inject uninformative uniform GL cells so per-sample active-site lists differ across samples and segments.
    evidence[0, 10:25, :] = 1.0
    evidence[4, 240:280, :] = 1.0
    evidence[7, 500:540, :] = 1.0

    # Non-uniform genetic-map hazards with block jumps.
    hazards = rng.uniform(1e-4, 5e-3, size=length).astype(np.float64)
    hazards[0] = 0.0
    hazards[132] = 0.05
    hazards[300] = 0.08
    hazards[516] = 0.04
    columns = np.arange(length, dtype=np.int64)
    tested = np.arange(k, dtype=np.int64)
    floor = 1e-12

    # 1. Direct kernel parity: canonicalize latents, then compare _fb_diploid_accum_kernel + _fb_finalize_site_max_kernel
    #    and _fb_1d_strip_kernel directly against the uncheckpointed dense Kronecker/1-D FB references!
    for exclude in (True, False):
        coded_c = coded.copy()
        if exclude:
            alt_c = coded_c
        else:
            # Explicit smaller panel A = rows {0, 1} (so row 2 is a true distinct founder while row 3 is a recombinant).
            alt_c = coded[:2].copy()
        lat_start, lat_count, total_lat, has_alt_unk = founder_gate._canonicalize_latents_kernel(
            coded_c, alt_c, kept, exclude
        )
        n_ch = 3 if has_alt_unk else 2
        lat_alloc = max(1, int(total_lat))
        N_got = np.zeros((k, length), dtype=np.float64)
        Er_got = np.zeros((k, length), dtype=np.float64)
        Eslot_got = np.zeros((k, n_ch, length), dtype=np.float64)
        Elat_got = np.zeros((k, lat_alloc), dtype=np.float64)

        founder_gate._fb_diploid_accum_kernel(
            evidence,
            columns,
            kept,
            partial,
            hazards,
            coded_c,
            tested,
            0,
            k,
            lat_start,
            lat_count,
            bool(has_alt_unk),
            floor,
            3,  # force multiple sample batches (batch_cap=3 < samples=10)
            N_got,
            Er_got,
            Eslot_got,
            Elat_got,
        )
        founder_gate._fb_finalize_site_max_kernel(coded_c, tested, 0, N_got, Er_got, Eslot_got)

        N_ref, Er_ref, Eslot_ref, Elat_ref = _dense_diploid_fb_reference(
            evidence,
            columns,
            kept,
            partial,
            hazards,
            coded_c,
            tested,
            lat_start,
            lat_count,
            bool(has_alt_unk),
            floor,
        )
        assert_allclose(N_got, N_ref, **FLOAT_TOL)
        assert_allclose(Er_got, Er_ref, **FLOAT_TOL)
        assert_allclose(Eslot_got[:, :2, :], Eslot_ref[:, :2, :], **FLOAT_TOL)
        if has_alt_unk:
            # Channel 2 (uncalled alternative allele) is only populated & read at partial[f] == True sites.
            assert_allclose(Eslot_got[:, 2, partial], Eslot_ref[:, 2, partial], **FLOAT_TOL)
        assert_allclose(Elat_got, Elat_ref, **FLOAT_TOL)

        kept_idx = np.ascontiguousarray(np.flatnonzero(kept), dtype=np.int32)
        ka = (alt_c.shape[0] - 1) if exclude else alt_c.shape[0]
        step_c = founder_gate._precompute_step_c_kernel(kept_idx, hazards, floor, ka)
        g_got = np.zeros(k, dtype=np.float64)
        sw_got = np.zeros(k, dtype=np.float64)
        founder_gate._fb_1d_strip_kernel(
            Er_got,
            Eslot_got,
            Elat_got,
            lat_start,
            lat_count,
            N_got,
            coded_c,
            alt_c,
            kept_idx,
            step_c,
            tested,
            0,
            exclude,
            float(founder_gate._FB_N0),
            float(founder_gate._FB_1D_BETA),
            float(founder_gate._FB_SW_TAU),
            g_got,
            sw_got,
        )
        g_ref = np.zeros(k, dtype=np.float64)
        sw_ref = np.zeros(k, dtype=np.float64)
        for ti in range(k):
            gd_got, swd_got = founder_gate._fb_1d_one_row.py_func(
                Er_got, Eslot_got, Elat_got, lat_start, lat_count, N_got, coded_c, alt_c,
                ti, ti, exclude, kept_idx, step_c, float(founder_gate._FB_N0), float(founder_gate._FB_1D_BETA), False,
            )
            gs_got, sws_got = founder_gate._fb_1d_one_row.py_func(
                Er_got, Eslot_got, Elat_got, lat_start, lat_count, N_got, coded_c, alt_c,
                ti, ti, exclude, kept_idx, step_c, float(founder_gate._FB_N0), float(founder_gate._FB_1D_BETA), True,
            )
            gd_ref, swd_ref = _dense_1d_fb_reference(
                Er_ref, Eslot_ref, Elat_ref, lat_start, lat_count, N_ref, coded_c, alt_c,
                ti, ti, exclude, kept_idx, step_c, float(founder_gate._FB_N0), float(founder_gate._FB_1D_BETA), False,
            )
            gs_ref, sws_ref = _dense_1d_fb_reference(
                Er_ref, Eslot_ref, Elat_ref, lat_start, lat_count, N_ref, coded_c, alt_c,
                ti, ti, exclude, kept_idx, step_c, float(founder_gate._FB_N0), float(founder_gate._FB_1D_BETA), True,
            )
            assert_allclose(gd_got, gd_ref, **FLOAT_TOL)
            assert_allclose(swd_got, swd_ref, **FLOAT_TOL)
            assert_allclose(gs_got, gs_ref, **FLOAT_TOL)
            assert_allclose(sws_got, sws_ref, **FLOAT_TOL)
            g_ref[ti] = min(gd_ref, gs_ref)
            diff = ((gd_ref - gs_ref) + founder_gate._FB_SW_TIE_EPS * (swd_ref - sws_ref)) / founder_gate._FB_SW_TAU
            w_seq = 1.0 if diff > 40.0 else (0.0 if diff < -40.0 else 1.0 / (1.0 + math.exp(-diff)))
            sw_ref[ti] = (1.0 - w_seq) * swd_ref + w_seq * sws_ref
        assert_allclose(g_got, g_ref, **FLOAT_TOL)
        assert_allclose(sw_got, sw_ref, **FLOAT_TOL)

        # 2. End-to-end mosaic_evidence_components parity against dense reference + scientific separation:
        #    true founder 2 has large positive G_free while 1-switch recombinant row 3 has near-zero G_free!
        g_e2e, sw_e2e = founder_gate.mosaic_evidence_components(
            evidence, columns, kept, partial, hazards, coded, tested, coded if exclude else coded[:2], exclude, floor, 2
        )
        assert_allclose(g_e2e, g_ref, **FLOAT_TOL)
        assert_allclose(sw_e2e, sw_ref, **FLOAT_TOL)
        assert g_e2e[2] > 20.0, f"true founder 2 must have strong positive G_free, got {g_e2e[2]}"
        assert g_e2e[3] < 2.0, f"1-switch recombinant row 3 must have near-zero G_free, got {g_e2e[3]}"
        assert sw_e2e[3] > 0.0, f"1-switch recombinant row 3 must pay positive switch cost sw1, got {sw_e2e[3]}"


@pytest.mark.method_unit("aj21", "aj23")
def test_f1_k30_settle_cap_lossless_growth_prune_and_skip_single_exclusions(monkeypatch):
    """F1: O(log K) settle endpoint cap (20 at K = 30), lossless (K+1)-novel-row growth_test pre-pruning,
    and wanted=all-False in settle() skipping unused single_exclusions keep worst-case <= O(N * T * K^3 * log K)."""
    import threading
    from types import SimpleNamespace

    from haplotype_reconstruction.science.assembly.join import search as join_search

    # 1. Exact O(log K) cap formula: floor 6, 4 * ceil(log2(K)) -> 20 at K = 30, 24 at K = 64.
    assert count_step._settle_endpoint_cap(2) == 6
    assert count_step._settle_endpoint_cap(8) == 12
    assert count_step._settle_endpoint_cap(30) == 20
    assert count_step._settle_endpoint_cap(64) == 24

    # 2. K = 30 failed-trap worst case (best_surviving_ll stays None): cap == 20 settles, tail emits skipped_settle_cap!
    k = 30
    selected = [(i, i) for i in range(k)]
    fake_refits = [
        (selected + [(100 + i, 100 + i)], np.array([200.0 - i, 0.0], dtype=np.float64), 200.0 - i, [])
        for i in range(k)
    ]
    settled_ids: list[int] = []

    def _fake_settle_fail(panel, scores, key=None):
        settled_ids.append(int(key.split("seed")[1]))
        return list(panel), scores.copy(), dict(removed_pure=0, decided=None), False

    s_trap = SimpleNamespace(
        selected=selected,
        likelihood=0.0,
        baseline_scores=np.zeros(2, dtype=np.float64),
        count_steps=1,
        count={"seed_refits": 0},
        events=[],
        tie_lock=threading.Lock(),
        seed_families={},
        tie_settings=ties.TieSettings(),
        counter=SimpleNamespace(settle=_fake_settle_fail),
        concurrent=lambda fn, items: [fn(it) for it in items],
        class_winner=lambda _k, cands, *_a, **_kw: cands[0],
        panel_link=lambda _p: 0.0,
    )
    monkeypatch.setattr(count_step, "refit_seeds", lambda *_a: fake_refits)
    best_t, cands_t = count_step._run_seed_births(s_trap)
    assert best_t is None and cands_t == []
    assert settled_ids == list(range(20))
    skipped = [ev for ev in s_trap.events if ev["stage"] == "count_seed" and ev["settle"].get("skipped_settle_cap")]
    assert [ev["seed"] for ev in skipped] == list(range(20, 30))
    # Confirm search.py:396 _saw_count_cap stays live on skipped_settle_cap!
    assert join_search._saw_count_cap(s_trap.events, 0, 0.0) is True

    # 2b. Cut tie-class expansion at K = 30: top 18 distinct + 5 tied at cut rank (18..22) + 7 lower -> 23 settle
    # (whole cut tie class <= 2 * 20 = 40), invariant to reverse=False/True; giant 50-way tie caps at 2 * cap!
    tie_lls = [200.0 - i for i in range(18)] + [150.0] * 5 + [100.0 - i for i in range(7)]
    fake_refits_tie = [
        (selected + [(100 + i, 100 + i)], np.array([tie_lls[i], 0.0], dtype=np.float64), tie_lls[i], [])
        for i in range(k)
    ]
    monkeypatch.setattr(count_step, "refit_seeds", lambda *_a: fake_refits_tie)
    cut_runs = []
    for rev in (False, True):
        got_ids: list[int] = []
        s_cut = SimpleNamespace(
            selected=selected,
            likelihood=0.0,
            baseline_scores=np.zeros(2, dtype=np.float64),
            count_steps=1,
            count={"seed_refits": 0},
            events=[],
            tie_lock=threading.Lock(),
            seed_families={},
            tie_settings=ties.TieSettings(reverse=rev),
            counter=SimpleNamespace(
                settle=lambda p, sc, key=None, _out=got_ids: (
                    _out.append(int(key.split("seed")[1]))
                    or (list(p), sc.copy(), dict(removed_pure=0, decided=None), False)
                )
            ),
            concurrent=lambda fn, items: [fn(it) for it in items],
            class_winner=lambda _k, cands, *_a, **_kw: cands[0],
            panel_link=lambda _p: 0.0,
        )
        count_step._run_seed_births(s_cut)
        cut_runs.append(set(got_ids))
    assert cut_runs[0] == set(range(23)) and cut_runs[0] == cut_runs[1]

    # 3. Real CountStep.settle(): wanted=all-False skips single_exclusions (slots == 0) AND lossless growth_test
    # pre-prunes doomed (K+1)-novel-row endpoints before settle() while still settling endpoints with pure rows.
    rng = np.random.default_rng(452011)
    lay = _mock_layout(rng, samples=8, block_haps=(5, 5), block_bins=(2, 2))
    pen = emissions.as_penalties(1.0, lay.total_bins)
    base_sel = [(0, 0), (1, 1), (2, 2)]
    base_sc = objective.panel_scores(lay, np.asarray(base_sel, dtype=np.int64), pen)
    base_ll = float(base_sc.sum())
    geom = geometry.RowGeometry([np.eye(5, dtype=np.int8), np.eye(5, dtype=np.int8)])
    cs = count_step.CountStep(
        layout=lay,
        penalty=pen,
        code=criterion.FounderCode(500.0),  # huge threshold so modest +5 nat growth fails growth_test!
        samples=8,
        geometry=geom,
        config=CountRuleParameters(),
        score=lambda p: objective.panel_scores(lay, np.asarray(p, dtype=np.int64), pen),
    )

    # Track single_exclusions slot count inside cs.settle()!
    se_slots: list[int] = []
    orig_se = certify.single_exclusions

    def _spy_se(*args):
        se_slots.append(int(args[-1]))
        return orig_se(*args)

    monkeypatch.setattr(certify, "single_exclusions", _spy_se)
    novel_p = base_sel + [(3, 3)]
    novel_sc = objective.panel_scores(lay, np.asarray(novel_p, dtype=np.int64), pen)
    cs.settle(novel_p, novel_sc, key="f1_se_check")
    assert se_slots and all(sl == 0 for sl in se_slots)

    # Now run _run_seed_births with 2 endpoints:
    # - seed 0: (K+1) ALL-NOVEL rows failing growth_test -> losslessly pre-pruned (0 settle calls!).
    # - seed 1: (K+1) with a pure mosaic row (0, 1) -> NOT pre-pruned, routed to settle()!
    pure_p = base_sel + [(0, 1)]
    hi_sc = base_sc + 5.0 / len(base_sc)  # +5 nats > base_ll, but << 500 nat growth threshold!
    monkeypatch.setattr(
        count_step,
        "refit_seeds",
        lambda *_a: [
            (novel_p, hi_sc.copy(), float(hi_sc.sum()), []),
            (pure_p, hi_sc.copy(), float(hi_sc.sum()), []),
        ],
    )
    called_panels: list[list[tuple[int, int]]] = []
    orig_settle = count_step.CountStep.settle

    def _spy_settle(self, panel, scores, key=None, *, panel_forwards=None):
        called_panels.append(list(panel))
        return orig_settle(self, panel, scores, key=key, panel_forwards=panel_forwards)

    monkeypatch.setattr(count_step.CountStep, "settle", _spy_settle)
    s_prune = SimpleNamespace(
        selected=base_sel,
        likelihood=base_ll,
        baseline_scores=base_sc.copy(),
        count_steps=1,
        count={"seed_refits": 0},
        events=[],
        tie_lock=threading.Lock(),
        seed_families={},
        tie_settings=ties.TieSettings(),
        counter=cs,
        concurrent=lambda fn, items: [fn(it) for it in items],
        class_winner=lambda _k, cands, *_a, **_kw: cands[0],
        panel_link=lambda _p: 0.0,
    )
    count_step._run_seed_births(s_prune)
    assert len(called_panels) == 1 and called_panels[0] == pure_p
    ev0 = next(ev for ev in s_prune.events if ev["stage"] == "count_seed" and ev["seed"] == 0)
    assert ev0["settle"].get("pruned_by_growth_bound") is True
    assert ev0["settle"].get("skipped_settle_cap", False) is False


@pytest.mark.method_unit("aj37")
def test_f5_dead_founder_gate_viterbi_relicts_removed():
    """F5: all 15 dead Viterbi/RLE functions and dead _pi_cache are removed from founder_gate."""
    dead_symbols = (
        "_accum_strip_chunk",
        "_accum_strip_impl",
        "_accum_strip_rle_chunk",
        "_accum_strip_rle_impl",
        "_finalize_site_max_kernel",
        "_viterbi_data_pass_1d",
        "_viterbi_data_strip_row",
        "_viterbi_data_strip_kernel",
        "_viterbi_seq_pass_1d",
        "_viterbi_seq_strip_row",
        "_viterbi_seq_strip_kernel",
        "_accum_carrier_site_max",
        "_accum_strip_kernel",
        "_rle_find_run",
        "_accum_strip_rle_kernel",
        "_PI_RLE_BUDGET_BYTES",
        "_PI_CACHE_MAX_ENTRIES",
    )
    for sym in dead_symbols:
        assert not hasattr(founder_gate, sym), f"dead relict {sym} still present in founder_gate"


@pytest.mark.method_unit("aj37")
def test_batch_budget_counts_the_densest_latent_segment(monkeypatch):
    k, n, step = 5, 7, founder_gate.CHECKPOINT_STEP
    length = 2 * step + 7
    rng = np.random.default_rng(452)
    coded = rng.integers(0, 2, size=(k, length), dtype=np.int16)
    coded[1:, step : 2 * step] = -np.arange(2, k + 1, dtype=np.int16)[:, None]
    partial = np.any(coded < 0, axis=0)
    args = (
        rng.uniform(0.1, 2.0, (n, length, 3)).astype(np.float32), np.arange(length), np.ones(length, bool),
        partial, np.full(length, 1e-4), coded, np.arange(k), coded, True, 1e-10, 4,
    )
    baseline = founder_gate.mosaic_evidence_components(*args)
    original = founder_gate._fb_diploid_accum_kernel
    batches = []

    def capture(*values):
        batches.append(values[13])
        return original(*values)

    # Three segment checkpoints, two int32 offsets and a double per segment,
    # beta, five dense channels and four separate shared IDs per latent site.
    states = k * (k + 1) // 2
    live = 8 * (3 * (states + 2) + states + k * step * (5 + k - 1))
    monkeypatch.setattr(founder_gate, "_BATCH_BUF_BUDGET", 2 * live + 64)
    monkeypatch.setattr(founder_gate, "_fb_diploid_accum_kernel", capture)
    batched = founder_gate.mosaic_evidence_components(*args)
    assert batches and set(batches) == {2}
    # Changing the reduction group size can change floating-point rounding.
    assert_allclose(batched, baseline, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("aj21")
@pytest.mark.parametrize("copies", [(4, 5, 6, 7), (7, 5, 6, 4)])
def test_every_retained_founder_reports_incomplete_shadow_search(copies):
    """Only the fourth row has 3**7 shadows, beyond the default budget of 2048."""
    k, blocks = 4, 7
    calls = np.eye(k, dtype=np.int8)
    calls[-1] = 0
    panel = [(i,) * blocks for i in range(k)]
    carriers = np.repeat(np.arange(k), copies)
    layout = emissions.EmissionLayout(len(carriers), [k] * blocks, [1] * blocks)
    for j in range(blocks):
        for x in range(k):
            for y in range(x, k):
                mismatch = (calls[x] + calls[y]) != 2 * calls[carriers]
                layout.block(j)[:, emissions.pair_index(x, y), 0] = -3.0 * np.count_nonzero(mismatch, axis=1)
    pen = emissions.as_penalties(1.0, layout.total_bins)
    forwards = certify.PanelForwards(layout, np.asarray(panel, np.int64), pen, layout.total_bins)
    families = []

    def score(paths):
        return objective.panel_scores(layout, np.asarray(paths, np.int64), pen)

    step = count_step.CountStep(
        layout=layout, penalty=pen, code=criterion.founder_code([k] * blocks), samples=len(carriers),
        geometry=geometry.RowGeometry([calls] * blocks), config=CountRuleParameters(), score=score,
        record_count_family=families.append,
    )
    record, rest, _ = step.deletion(panel, forwards, score(panel), key="control")
    assert rest is None and record["count_unverified"]
    assert len(families) == 1 and families[0]["count_unverified"]
    assert families[0]["domain_size"] == 3**7
    expected = "control/margin" if record["founder"] == 3 else "control/f3/margin"
    assert families[0]["source_decision"] == expected
