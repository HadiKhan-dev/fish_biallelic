"""v4.52.0 Discontinuity Smoothing: boundary-continuity, symmetry, and known-truth tests for discovery.

Covers all 14 discovery discontinuity IDs:
  Tier-1: D04-04, D04-11, D04-19, D04-21, D04-41, D04-57, D04-59, D04-60
  Tier-2: D04-05, D04-13, D04-18, D04-36, D04-47, D04-49
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

import _discovery_builders as B
from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter, tie_classes
from haplotype_reconstruction.science.discovery import (
    marginal,
    panel,
    presentation,
    release,
    residual_births,
    search,
    shadows,
)
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.fixed_k.workspace import (
    FIXED_POINT_CACHE_ENTRIES,
    bin_layout,
)
from haplotype_reconstruction.science.discovery.parameters import (
    DiscoveryParameters,
    FixedKModelParameters,
    ReleaseRuleParameters,
    ResidualBirthParameters,
)

# ---------------------------------------------------------------------------
# D04-04: Leader-anchored winning score bands (no 4q -> 0 snap)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di23")
def test_d04_04_winning_scores_leader_anchored_no_wide_snap():
    """Chained scores spanning > 4q must stay leader-anchored without collapsing to exact equality."""
    q = BlockQuanta.floors().nll
    rows = [np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1]], dtype=np.int64) for i in range(12)]
    asg = np.zeros((2, 2), dtype=np.int64)
    scores = []
    # Space 12 panels at 0.5 * q steps (total span 5.5 * q > 4 * q):
    # panels 0, 1, 2 lie within 1.0 * q of leader 0.0 and must remain in the winning band.
    for i, h in enumerate(rows):
        sol = panel.FixedKSolution(h, asg, np.zeros(2), np.zeros(2, dtype=np.int64), 0, 1.0, False, panel.panel_key(h))
        val = -10.0 - 0.5 * i * q
        scores.append(marginal.PanelScore(sol, val, 0.0, 0.0, val))
    winners, classes = shadows._winning_scores(scores, q, lambda s: s.key, reverse=False)
    assert classes.wide_classes == 0
    # Tolerance covers only the 1.0 * q leader band -> panels 0, 1, 2 win (not snapped down to 1!).
    assert len(winners) == 3
    assert {w.solution.key for w in winners} == {scores[0].solution.key, scores[1].solution.key, scores[2].solution.key}


# ---------------------------------------------------------------------------
# D04-05: Smooth dropout-shadow penalty & known-truth recovery
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di23")
def test_d04_05_dropout_shadow_penalty_smooth_across_zero_and_truth():
    """dropout_shadow_penalty varies continuously across S(r|x)=0, is 0/1-swap & perm invariant,
    and strips a true deletion shadow while keeping a genuine founder."""
    # Construct 2 founders differing at 2 sites, 1 heterozygous carrier with controllable S(r|x).
    # Founder 0 = [0, 0, 0, 0], Founder 1 = [1, 1, 0, 0], partner = Founder 0.
    # For sample 0 assigned to (1, 0): at differing sites 0, 1, hr=1 != hp=0 -> het_over_hom!
    # Varying log(GL[1]/GL[0]) sweeps S(1 | 0) smoothly from -0.5 through 0.0 to +1.5.
    h = np.array([[0, 0, 0, 0], [1, 1, 0, 0]], dtype=np.int64)
    asg = np.array([[0, 1], [0, 0]], dtype=np.int64)
    active = np.array([True, True])
    obs = np.ones((2, 4), dtype=bool)

    s_grid = np.linspace(-0.4, 1.4, 37)
    penalties = []
    for s_target in s_grid:
        gl = np.full((2, 4, 3), 1e-4, dtype=np.float64)
        # Sample 1: strong hom REF confirming founder 0 cleanly (high S(0|1) >> tau).
        gl[1, :, 0] = 0.9998
        # Sample 0 at site 0: het_over_hom delta = s_target; site 1: equal (delta = 0).
        p_het = 1.0 / (1.0 + math.exp(-s_target))
        p_hom = 1.0 - p_het
        gl[0, 0] = [p_hom, p_het, 1e-6]
        gl[0, 1] = [0.499, 0.499, 0.002]
        gl[0, 2:] = [0.998, 0.001, 0.001]
        gl /= gl.sum(axis=2, keepdims=True)
        ll = np.log(gl)
        pen, _ = shadows.dropout_shadow_penalty(h, asg, active, ll, obs, tau=shadows.SHADOW_SOFT_MARGIN)
        penalties.append(pen)

    pen_arr = np.asarray(penalties)
    # Monotone non-increasing as non-dropout evidence S increases, with exact 0 at S >= tau and 1 at S <= 0.
    assert np.all(np.diff(pen_arr) <= 1e-9)
    assert_allclose(pen_arr[0], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(pen_arr[-1], 0.0, rtol=1e-9, atol=1e-10)
    # Continuity check: maximum adjacent step across the 0.05-nat grid is strictly small (no 0->1 cliff!).
    assert float(np.max(np.abs(np.diff(pen_arr)))) < 0.12

    # 0/1 swap & row-permutation invariance at an interior transition point (S = 0.4).
    gl = np.full((2, 4, 3), 1e-4, dtype=np.float64)
    gl[1, :, 0] = 0.9998
    p_het = 1.0 / (1.0 + math.exp(-0.4))
    gl[0, 0] = [1.0 - p_het, p_het, 1e-6]
    gl[0, 1] = [0.499, 0.499, 0.002]
    gl[0, 2:] = [0.998, 0.001, 0.001]
    gl /= gl.sum(axis=2, keepdims=True)
    ll = np.log(gl)
    p_fwd, _ = shadows.dropout_shadow_penalty(h, asg, active, ll, obs)
    p_swap, _ = shadows.dropout_shadow_penalty(1 - h, asg, active, ll[:, :, ::-1], obs)
    p_perm, _ = shadows.dropout_shadow_penalty(h[::-1], np.sort(1 - asg, axis=1), active, ll, obs)
    # Tolerance above float log-sum reassociation drift, well below nats scale.
    assert_allclose(p_fwd, p_swap, rtol=1e-9, atol=1e-10)
    assert_allclose(p_fwd, p_perm, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# D04-11: Continuous death_drop_costs across certification boundary
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di18")
def test_d04_11_death_drop_costs_continuous_across_certification_boundary():
    """Sweeping bin-switch gain across the certification threshold min_pen must have zero 0.5*min_pen jump."""
    # Two 10-site bins, K=3 founders: row 0 is mosaic [0..0 | 1..1], rows 1=[0..0], 2=[1..1].
    # Vary sample 0's GL confidence at bin 1 so (bin_sum[0] - min_pen) - const_best[0] crosses 0 smoothly.
    rows = np.array(
        [
            [0] * 10 + [1] * 10,
            [0] * 20,
            [1] * 20,
        ],
        dtype=np.int64,
    )
    obs = np.ones((1, 20), dtype=bool)
    gaps = np.zeros(19, dtype=np.float64)
    gaps[9] = 0.005

    costs = []
    # Sweep confidence p on bin 1 across [0.55, 0.94], where certified[0] flips smoothly at p ~ 0.82.
    for p in np.linspace(0.55, 0.94, 40):
        gl = np.full((1, 20, 3), (1.0 - p) / 2.0, dtype=np.float64)
        gl[0, :10, 0] = 0.99
        gl[0, :10, 1:] = 0.005
        gl[0, 10:, 2] = p
        ws = fk_fit.prepare_workspace(
            gl, obs, FixedKModelParameters(), bin_reset=0.005, intervals=gaps, unknown_copy_mass=0.01
        )
        assert ws.n_bins == 2
        got = fk_assign.death_drop_costs(ws, rows)
        costs.append(float(got[0]))

    # v4.53.0 D04-15: death_drop_costs equals exact switching Viterbi assign(ws, rows[1:])[1],
    # which is strictly continuous everywhere across the certification seam (zero jump at min_pen).
    exact_ref = []
    for p in np.linspace(0.55, 0.94, 40):
        gl = np.full((1, 20, 3), (1.0 - p) / 2.0, dtype=np.float64)
        gl[0, :10, 0] = 0.99
        gl[0, :10, 1:] = 0.005
        gl[0, 10:, 2] = p
        ws = fk_fit.prepare_workspace(
            gl, obs, FixedKModelParameters(), bin_reset=0.005, intervals=gaps, unknown_copy_mass=0.01
        )
        _, c_ref, _ = fk_assign.assign(ws, rows[1:])
        exact_ref.append(float(c_ref.sum()))
    assert_allclose(costs, exact_ref, rtol=1e-9, atol=1e-10)
    diffs = np.abs(np.diff(costs))
    assert float(np.max(diffs)) < 2.0
    assert float(np.max(np.abs(np.diff(diffs)))) < 0.35


# ---------------------------------------------------------------------------
# D04-13: Smooth carrier observation weight and set code
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di10")
def test_d04_13_smooth_set_code_continuous_and_swap_invariant():
    """carrier_observation_weight & smooth_set_code interpolate smoothly over [0, 1] without binary cliffs."""
    rng = np.random.default_rng(45213)
    h = np.array([[0, 0, 1, 1, 0, 1], [1, 1, 0, 0, 1, 0]], dtype=np.int64)
    sf = np.array([0.2, 0.35, 0.5, 0.65, 0.8, 0.25], dtype=np.float64)
    # Sweep site 0's carrier observation weight continuously from 0.0 to 1.2.
    w_grid = np.linspace(0.0, 1.2, 25)
    codes = []
    for w0 in w_grid:
        weights = np.ones_like(h, dtype=np.float64)
        weights[0, 0] = w0
        codes.append(marginal.smooth_set_code(h, sf, weights))
    # Continuous with bounded step; matches full set code (obs_weight=None) at w >= 1.0.
    assert float(np.max(np.abs(np.diff(codes)))) < 0.25
    full_code = marginal.smooth_set_code(h, sf, None)
    # Tolerance above float log accumulation drift, well below nats scale.
    assert_allclose(codes[-1], full_code, rtol=1e-9, atol=1e-10)
    # Strict 0/1 allele swap invariance.
    w_rand = rng.uniform(0.0, 1.5, size=h.shape)
    c_fwd = marginal.smooth_set_code(h, sf, w_rand)
    c_swap = marginal.smooth_set_code(1 - h, 1.0 - sf, w_rand)
    assert_allclose(c_fwd, c_swap, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# D04-18 & D04-47: Smooth residual births (weights, partners, overlap, ranking)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di16", "di17")
def test_d04_18_and_d04_47_residual_births_smooth_and_truth():
    """Residual birth weights, partner routes, Hamming overlap shrinkage, and soft_candidates are smooth
    and recover a true novel founder cleanly."""
    # 1. Partner routes: 8 -> 9 -> 14 tied partners stays smoothly capped at 8 (no 9 -> 0 cliff!).
    for m in (6, 8, 9, 14):
        sub = np.array([0], dtype=np.int64)
        mem = np.zeros((1, max(m, 14)), dtype=np.uint8)
        mem[0, :m] = 1
        routes = residual_births._partner_routes(sub, mem)
        assert len(routes) == min(m, residual_births.MAX_TIED_PARTNER_ROUTES)

    # 2. Hamming overlap shrinkage: n_joint crossing minimum_joint (ceil(0.10*L) = 10 for L=100) has no jump to 1.0!
    length = 100
    a = np.zeros(length, dtype=np.int8)
    dists = []
    for n_joint in range(5, 16):
        b_cur = np.full(length, -1, dtype=np.int8)
        b_cur[:n_joint] = 0  # exact agreement on all shared sites!
        dmat = residual_births._hamming_distances(np.vstack([a, b_cur]), 10)
        dists.append(float(dmat[0, 1]))
    # Smoothly monotone non-increasing to 0.0 at n_joint == 10, zero cliff between 9 and 10!
    assert np.all(np.diff(dists) <= 1e-9)
    assert dists[5] == 0.0  # n_joint == 10 == minimum_joint
    assert dists[4] < 0.20  # n_joint == 9 smoothly near 0, NOT jumped to 1.0!

    # 3. Known-truth residual birth recovery on a 3-founder block initialized with 2 founders.
    f_truth = np.array(
        [
            [0] * 24,
            [1] * 12 + [0] * 12,
            [0] * 12 + [1] * 12,
        ],
        dtype=np.int64,
    )
    sim = B.simulate_block(45218, n=36, length=24, k=3, depth=8.0, founders=f_truth)
    inp = residual_births.ResidualInputs(sim.likelihoods, sim.observed)
    cands = residual_births.soft_candidates(f_truth[:2], inp, ResidualBirthParameters(), limit=6)
    assert len(cands) >= 1
    # At least one proposed soft-probability candidate closely matches missing founder 2!
    best_match = max(
        float(np.mean((row >= 0.5).astype(np.int64) == f_truth[2]))
        for row in cands
    )
    assert best_match >= 0.90


# ---------------------------------------------------------------------------
# D04-19: Bounded archive science keys (no permanent heavy_science_skipped latch)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di20")
def test_d04_19_archive_never_latches_and_is_symmetric():
    """archive_unknown_alleles handles heavy ties in bounded time without latching heavy_science_skipped."""
    rng = np.random.default_rng(45219)
    k, n, length = 8, 6, 16
    h = B.distinct_rows(rng, k, length)
    n_pairs = k * (k + 1) // 2
    mask = np.zeros((n, n_pairs + k + 1), dtype=np.uint8)
    mask[:, :n_pairs] = 1
    asg = np.full((n, 2), k, dtype=np.int64)
    rle = panel.whole_block_bin_assignments(k, length, asg, mask)
    obs = rng.random((n, length)) < 0.85

    sol_fwd = panel.canonical_solution((h, asg, np.zeros(n), np.zeros(n, dtype=np.int64), 0, 10.0, None, None, rle), None)
    sol_sw = panel.canonical_solution((1 - h, asg, np.zeros(n), np.zeros(n, dtype=np.int64), 0, 10.0, None, None, rle), None)
    unk_fwd = panel.archive_unknown_alleles(sol_fwd.assignments, obs, k, bin_assignments=sol_fwd.bin_assignments)
    unk_sw = panel.archive_unknown_alleles(sol_sw.assignments, obs, k, bin_assignments=sol_sw.bin_assignments)
    # 0/1 swap equivariance: the unmasked-row set of unknown positions matches under row alignment.
    assert int(unk_fwd.sum()) == int(unk_sw.sum())

    archive = search._Archive(4, BlockQuanta.floors(), lambda s: s.key, TieCounter(), observed=obs)
    archive.add([sol_fwd])
    assert archive.heavy_science_skipped is False
    assert archive.omissions == []


# ---------------------------------------------------------------------------
# D04-21: Order-invariant averaging across tied winning alternatives
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di28")
def test_d04_21_materialise_averages_calibration_across_tied_alternatives():
    """unknown_copies & unknown_mass average smoothly across (solution, *alternatives), independent of order."""
    gl = np.broadcast_to([0.998, 0.001, 0.001], (4, 3, 3)).copy()
    obs = np.ones((4, 3), dtype=bool)
    summary = search.SearchSummary(
        k_values=np.array([1], np.int16), k_log_scores=np.array([-4.0]), natural_k_ceiling=4,
        expansions=1, data_starts=1, exact_scores=3, exact_score_cache_hits=0, residual_calls=0, residual_rows=0,
        limits=(), heuristic_gauge_cuts=False, stop_reason="generated_neighbourhood_local_optimum", certified=True,
        ambiguous=True, tied_alternatives=2,
    )

    def _sol(pat, n_unk):
        h = np.asarray([pat], dtype=np.int64)
        pairs = np.zeros((4, 2), dtype=np.int64)
        for i in range(n_unk):
            pairs[i, 1] = 1
        return panel.FixedKSolution(h, pairs, np.ones(4), pairs.sum(axis=1), 0, 4.0, False, panel.panel_key(h))

    s0, s1, s2 = _sol([0, 0, 0], 0), _sol([0, 0, 1], 1), _sol([1, 1, 1], 2)
    b_a = release.materialise(0, 0, np.arange(1, 4), np.ones(3, bool), gl, obs, search.BlockSearch(s0, summary, (s1, s2)), DiscoveryParameters())
    b_b = release.materialise(0, 0, np.arange(1, 4), np.ones(3, bool), gl, obs, search.BlockSearch(s2, summary, (s0, s1)), DiscoveryParameters())
    # Exact arithmetic mean of (0, 1, 2) = 1.0, identical regardless of winning-alternative order.
    assert_allclose(b_a.unknown_copies, 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(b_a.unknown_copies, b_b.unknown_copies, rtol=1e-9, atol=1e-10)
    assert_allclose(b_a.unknown_mass, b_b.unknown_mass, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# D04-36: Smooth soft-band responsibilities & unknown_float
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di04")
def test_d04_36_soft_unknown_copies_and_responsibilities_smooth():
    """unknown_float and soft_band_responsibilities vary smoothly with zero jump at 6 nats or tie band."""
    # Category-minima gap swept continuously from 0 to 13 nats (crossing both 6.0 and 12.0!).
    vals_u = []
    for delta in np.linspace(0.0, 13.0, 66):
        # K=2 -> 3 pair states (0,1,2), 2 one-unk states (3,4), 1 two-unk state (5).
        # Known pair best = 0.0, one-unknown best = delta, two-unknown = 20.0.
        row = np.array([0.0, 20.0, 20.0, delta, 20.0, 20.0], dtype=np.float64)
        vals_u.append(float(fk_assign._soft_unknown_copies(row, 3, 2)))
    u_arr = np.asarray(vals_u)
    assert np.all(np.diff(u_arr) <= 1e-9)
    assert_allclose(u_arr[0], 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(u_arr[-1], 0.0, rtol=1e-9, atol=1e-10)
    assert float(np.max(np.abs(np.diff(u_arr)))) < 0.08

    # soft_band_responsibilities sums to 1 and tapers smoothly to 0 across [0.5*soft_band, soft_band].
    first_idx, second_idx = fk_assign.pair_indices(2)
    state_cost = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
    resp, exp_unk, f_copies = fk_assign.soft_band_responsibilities(state_cost, first_idx, second_idx, 3, 2, 2.0)
    assert_allclose(resp.sum(), 1.0, rtol=1e-9, atol=1e-10)
    assert np.all(np.diff(resp) <= 1e-9)
    assert resp[4] == 0.0 and resp[5] == 0.0 and resp[3] > 0.0
    assert 0.0 <= float(exp_unk) <= 2.0
    assert_allclose(float(f_copies.sum()) + float(exp_unk), 2.0, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# D04-41: Uniform bin_layout across snps_per_bin boundary (no 8 -> 9 jump)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di03")
def test_d04_41_bin_layout_no_jump_at_snps_per_bin():
    """bin_layout keeps uniform width across n_sites = snps_per_bin -> snps_per_bin + 1."""
    for spb in (4, 8, 10):
        w_le, b_le = bin_layout(spb, spb)
        w_gt, b_gt = bin_layout(spb + 1, spb)
        assert w_le == spb and w_gt == spb
        assert b_le == 1 and b_gt == 2


# ---------------------------------------------------------------------------
# D04-49: Smooth discovery release cell weighting & Sinkhorn row alignment
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di26", "di27")
def test_d04_49_release_smooth_cell_weight_and_soft_align():
    """soft_align_tied_rows is smooth and symmetric; release_alleles probabilities taper continuously
    across cell_tie without a sharp binary cliff."""
    # 1. Sinkhorn soft_align_tied_rows: smooth across exact symmetry and equivariant to permutation/swap.
    a = np.array([[0, 0, 1, 1], [1, 1, 0, 0]], dtype=np.int64)
    b_eq = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.int64)  # equidistant (Hamming 2 from both!)
    p_eq = release.soft_align_tied_rows(a, b_eq)
    assert_allclose(p_eq, np.full((2, 2), 0.5), rtol=1e-9, atol=1e-10)
    p_id = release.soft_align_tied_rows(a, a[::-1])
    assert p_id[0, 1] > 0.95 and p_id[1, 0] > 0.95
    assert_allclose(release.soft_align_tied_rows(1 - a, 1 - a[::-1]), p_id, rtol=1e-9, atol=1e-10)

    # 2. Continuous probability taper in release_alleles across the cell_tie band.
    h = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64)
    asg = np.array([[0, 0], [1, 1], [0, 0], [1, 1]], dtype=np.int64)
    obs = np.ones((4, 3), dtype=bool)
    rule = ReleaseRuleParameters(min_supporters=1, min_call_probability=0.5)
    quanta = BlockQuanta.floors()
    # Sweep sample 0's site-0 genotype likelihood across a tiny difference so (0,0) vs (1,1)
    # crosses cell_tie smoothly: probability must move continuously without a sudden step.
    probs = []
    for delta in np.linspace(0.0, 4.0 * quanta.cell, 25):
        gl = np.full((4, 3, 3), 1e-4, dtype=np.float64)
        gl[:, :, 0] = np.array([[0.5], [0.001], [0.99], [0.001]])
        gl[:, :, 2] = np.array([[0.5], [0.99], [0.001], [0.99]])
        # Slightly shift sample 0 at site 0.
        gl[0, 0, 0] = 0.5 * math.exp(delta)
        gl[0, 0, 2] = 0.5
        gl /= gl.sum(axis=2, keepdims=True)
        rle = panel.whole_block_bin_assignments(2, 3, asg, np.array([[1, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=np.uint8))
        p_mat, _, _ = release.release_alleles(gl, h, asg, obs, None, rule, quanta, bin_assignments=rle)
        probs.append(float(p_mat[0, 0]))
    assert float(np.max(np.abs(np.diff(probs)))) < 0.05


# ---------------------------------------------------------------------------
# D04-57: Presentation unoriented uses HALF_BAND consistently with exchanged
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di29")
def test_d04_57_presentation_unoriented_uses_half_band():
    """A rounding-level lean (|lean| <= HALF_BAND) must be classified unoriented, not oriented."""
    # Site 0: tiny lean eps = 1e-10 < HALF_BAND -> stays unoriented (previously oriented because != 0.0!).
    # Site 1: decisive lean > HALF_BAND -> oriented.
    eps = 1e-10
    gl = np.array(
        [
            [[0.5 - eps, 0.0, 0.5 + eps], [0.1, 0.1, 0.8]],
            [[0.5 + eps, 0.0, 0.5 - eps], [0.1, 0.1, 0.8]],
        ],
        dtype=np.float64,
    )
    obs = np.ones((2, 2), dtype=bool)
    pres = presentation.block_presentation(gl, obs, supplied_exchange=False)
    assert bool(pres.unoriented[0]) is True
    assert bool(pres.unoriented[1]) is False


# ---------------------------------------------------------------------------
# D04-59: Fixed-point certificates survive LRU eviction
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di08")
def test_d04_59_fixed_point_certificate_survives_lru_eviction(monkeypatch):
    """Fixed-point status remains known even after fixed_point_keys LRU evicts past capacity."""
    gl = np.full((3, 6, 3), 1.0 / 3.0, dtype=np.float64)
    obs = np.ones((3, 6), dtype=bool)
    ws = fk_fit.prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=B.BIN_RESET)
    monkeypatch.setattr("haplotype_reconstruction.science.discovery.fixed_k.workspace.FIXED_POINT_CACHE_ENTRIES", 4)
    h0 = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int64)
    k0 = ws.fixed_point_key(h0)
    ws.certify_fixed_point(h0, schedule_reverse=False)
    ws.certify_fixed_point(h0, schedule_reverse=True)
    # Insert 8 more distinct panels to evict k0 from the bounded LRU dictionary.
    rng = np.random.default_rng(45259)
    for _ in range(8):
        hi = B.distinct_rows(rng, 2, 6)
        ws.certify_fixed_point(hi, schedule_reverse=False)
        ws.certify_fixed_point(hi, schedule_reverse=True)
    assert (False, k0) not in ws.fixed_point_keys
    # Compact digest retains the certificate despite LRU eviction!
    assert ws.certifies_fixed_point_key(k0) is True
    assert FIXED_POINT_CACHE_ENTRIES >= 4


# ---------------------------------------------------------------------------
# D04-60: Order-independent deduplicate (no arrival-order hysteresis)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("di09")
def test_d04_60_deduplicate_order_independent_within_quantum():
    """deduplicate selects the strict minimum NLL regardless of input order even when |dNLL| < quantum."""
    q = BlockQuanta.floors().nll
    rows = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64)
    asg = np.zeros((2, 2), dtype=np.int64)
    s_hi = panel.FixedKSolution(rows, asg, np.zeros(2), np.zeros(2, dtype=np.int64), 1, 10.0, False, panel.panel_key(rows))
    s_lo = panel.FixedKSolution(rows, asg, np.zeros(2), np.zeros(2, dtype=np.int64), 1, 10.0 - 0.25 * q, False, panel.panel_key(rows))
    out_ab = panel.deduplicate([s_hi, s_lo], reverse=False)
    out_ba = panel.deduplicate([s_lo, s_hi], reverse=False)
    assert out_ab[0] is s_lo and out_ba[0] is s_lo
    # Sanity check: tie_classes remains leader-anchored.
    tc = tie_classes([10.0, 10.0 - 0.25 * q], q)
    assert tc.wide_classes == 0


@pytest.mark.method_unit("di04")
@pytest.mark.parametrize("chunk", [1, 2])
@pytest.mark.parametrize("penalty", [1.0, 8.0, 16.0])
def test_assignment_shortcut_preserves_the_unknown_mass_of_switching_paths(chunk, penalty):
    """A path outside the hard tie can still carry substantial unknown mass."""
    k, n, length = 2, 12, 10
    hap = np.array([[0] * length, [1] * length], dtype=np.int64)
    gl = np.tile([0.99, 0.009, 0.001], (n, length, 1))
    obs = np.ones((n, length), bool)
    ws = fk_fit.prepare_workspace(
        gl, obs, FixedKModelParameters(pattern_chunk_sites=chunk),
        bin_reset=B.reset_for(penalty, k), unknown_copy_mass=1 / 3,
    )
    _, cost, slots, _, rle = fk_assign.assign(ws, hap, with_bins=True, with_ties=True)
    emitted = B.site_log_emissions(gl, obs, hap)
    by_bin = np.stack([
        emitted[..., lo:hi].sum(axis=2) for lo, hi in zip(rle.bin_starts, rle.bin_stops, strict=True)
    ], axis=-1)
    marg, best = B.switching_viterbi_fb(by_bin, ws.switch_cost(k), ws.unknown_entry(k))
    peaks = np.stack([marg[:, :3].max(1), marg[:, 3:5].max(1), marg[:, 5]], axis=-1)
    delta = peaks.max(axis=2, keepdims=True) - peaks
    t = np.clip((delta - 6) / 6, 0.0, 1.0)
    prob = np.exp(-delta) * (1.0 - t * t * (3.0 - 2.0 * t))
    expected = np.average((prob @ np.arange(3)) / prob.sum(axis=2), weights=rle.bin_stops - rle.bin_starts, axis=1)
    # Dense max-marginals and chunked emissions sum in different orders.
    assert_allclose(rle.unknown_float, expected, rtol=1e-9, atol=1e-10)
    assert_allclose(cost, best, rtol=1e-9, atol=1e-10)
    assert not np.any(slots)
    if penalty == 1.0:
        assert np.all(expected > 0.05)
        assert ws.fit_schedule_counts["cert_hits"] == 0
    if penalty == 16.0:
        assert ws.fit_schedule_counts["cert_hits"] == n
