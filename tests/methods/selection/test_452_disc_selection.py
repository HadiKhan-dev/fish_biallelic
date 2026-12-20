"""v4.52.0 Discontinuity Smoothing: boundary-continuity, symmetry, and known-truth tests for selection.

Covers all 13 selection discontinuity IDs:
  Tier-1: D04-07, D04-23, D04-24, D04-27, D04-30, D04-32, D04-33, D04-61
  Tier-2: D04-25, D04-26, D04-28, D04-29, D04-53
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import selection_ls_builders as B
from haplotype_reconstruction.core.ties import tie_classes
from haplotype_reconstruction.science.selection import (
    bank,
    context_refit,
    fit,
    objective,
    release,
    rounds,
    search,
)
from haplotype_reconstruction.science.selection.parameters import (
    CandidateBankParameters,
    ContextRefitParameters,
    PathSearchParameters,
    SelectionParameters,
)

# ---------------------------------------------------------------------------
# D04-07: tied_cut never collapses cap -> 0
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls10")
def test_d04_07_tied_cut_smooth_across_cap_no_zero_collapse():
    """Adding one more tied proposal past cap retains cap proposals instead of collapsing 16 -> 0."""
    q = 2.0**-10
    takes = []
    overflows = []
    for m in (14, 15, 16, 17, 20):
        classes = tie_classes([5.0] * m, q, descending=True)
        take, ov = search.tied_cut(classes, limit=8, cap=16)
        takes.append(take)
        overflows.append(ov)
    assert takes == [14, 15, 16, 16, 16]
    assert overflows == [False, False, False, True, True]


# ---------------------------------------------------------------------------
# D04-23: nested_tie_set leader-anchored and score-ordered truncation
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls18")
def test_d04_23_nested_tie_set_leader_anchored_and_score_ordered():
    """nested_tie_set stays leader-anchored (no 4q -> 0 snap) and keeps best scores under cap."""
    q = 2.0**-10
    # 12 items spaced by 0.5*q (span 5.5*q > 4*q): top 3 lie within q of leader 0.0.
    items = [
        SimpleNamespace(score=0.5 * i * q, solution=SimpleNamespace(k=1, key=f"k{i:02d}".encode()))
        for i in range(12)
    ]
    got = bank.nested_tie_set(
        items,
        ((lambda x: x.score, q, 0.0),),
        reverse=False,
    )
    assert len(got) == 3
    assert [x.solution.key for x in got] == [b"k00", b"k01", b"k02"]

    # When cap=2 binds inside the leader band, best-scored items (k00, k01) are retained even if key order differs.
    items_rev_key = [
        SimpleNamespace(score=0.0, solution=SimpleNamespace(k=1, key=b"zzz")),
        SimpleNamespace(score=0.3 * q, solution=SimpleNamespace(k=1, key=b"mmm")),
        SimpleNamespace(score=0.9 * q, solution=SimpleNamespace(k=1, key=b"aaa")),
    ]
    capped = bank.nested_tie_set(
        items_rev_key,
        ((lambda x: x.score, q, 0.0),),
        cap=2,
        reverse=False,
    )
    assert len(capped) == 2
    assert {x.solution.key for x in capped} == {b"zzz", b"mmm"}


# ---------------------------------------------------------------------------
# D04-24: complete_proposals & _cap_bank_rows smooth across caps
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls17", "ls18")
def test_d04_24_complete_proposals_retains_top_completions_and_frequency_cap():
    """complete_proposals retains variant_cap completions instead of collapsing options -> [],
    and _cap_bank_rows prioritizes higher-frequency novel rows."""
    orig = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int64)
    # 3 partial rows each equidistant from both orig rows -> 2^3 = 8 combinations.
    prop = np.array([[0, 1, -1, -1], [1, 0, -1, -1], [-1, -1, 0, 1]], dtype=np.int64)
    src_8, _, _, ov_8 = bank.complete_proposals(orig, (prop,), variant_cap=8)
    src_7, _, _, ov_7 = bank.complete_proposals(orig, (prop,), variant_cap=7)
    assert ov_8 == 0 and len(src_8) == 1 + 8
    # Smooth 8 -> 7 transition (previously collapsed 8 -> 0!).
    assert ov_7 == 1 and len(src_7) == 1 + 7
    assert all(len(s) == 3 for s in src_7[1:])

    # _cap_bank_rows ranks novel rows by frequency across extra panels descending.
    common_row = np.array([[1, 0, 1, 0]], dtype=np.int64)
    rare_a = np.array([[0, 0, 0, 1]], dtype=np.int64)  # smaller lexicographic key than common_row!
    rare_b = np.array([[0, 0, 1, 0]], dtype=np.int64)
    extra = [common_row, common_row, common_row, rare_a, rare_b]
    capped, was_capped = bank._cap_bank_rows([orig], extra, cap=3, length=4, reverse=False)
    assert was_capped is True and len(capped) == 3
    assert common_row[0].tolist() in capped.tolist()


# ---------------------------------------------------------------------------
# D04-25: Smooth context_refit single-carrier dominance & multimodal compatibility
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls27", "ls28")
def test_d04_25_context_refit_smooth_carrier_dominance_and_no_multimodal_cliff():
    """_dominant_single_carrier_subbin returns continuous dominance weights w_car without float-tie
    cliffs, and _refit_sites produces continuous marginals without whole-site multimodal abstention."""
    # Sweep runner-up carrier responsibility r from 0.0 to 1.0 across both max_m and w_top - w_second ramps!
    ws = []
    unmasked_blk = np.array([True, False], dtype=bool)
    for r in np.linspace(0.0, 1.0, 101):
        cav_sb = np.zeros((3, 3, 3), dtype=np.float64)
        cav_sb[0, 0, 1] = 0.5
        cav_sb[0, 1, 0] = 0.5  # sample 0 carries (0, 1) with total weight 1.0
        cav_sb[1, 0, 1] = 0.5 * r
        cav_sb[1, 1, 0] = 0.5 * r  # sample 1 carries (0, 1) with total weight r
        cav_sb[1, 1, 1] = 1.0 - r
        cav_sb[2, 1, 1] = 1.0
        w_s = np.array([1.0, float(r), 0.0], dtype=np.float64)
        _s_top, _partners, _pw, w_car = context_refit._dominant_single_carrier_subbin(
            w_s, cav_sb, 0, 2, unmasked_blk, min_m=0.5, max_m=2.5, top_w=0.5
        )
        ws.append(float(w_car))
    w_arr = np.asarray(ws)
    assert np.all(np.diff(w_arr) <= 1e-9)
    assert_allclose(w_arr[0], 1.0, rtol=1e-9, atol=1e-10)
    assert w_arr[-1] == 0.0
    # Smooth C^1 ramp across w_top - w_second in [0, 0.10] with no sudden 1 -> 0 cliff at exact float equality!
    assert float(np.max(np.abs(np.diff(w_arr)))) < 0.20


# ---------------------------------------------------------------------------
# D04-26: Trajectory selection apples-to-apples frequency refit
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls06")
def test_d04_26_trajectory_selection_consistent_with_converged_endpoint():
    """fit_fixed compares trajectory snapshots apples-to-apples and never regresses onto an identical panel."""
    rng = np.random.default_rng(45226)
    founders = B.distinct_rows(rng, 3, 16)
    d = B.simulate_block(rng, founders=founders, copies=rng.integers(0, 3, (16, 2)), depth=4.0)
    prep = B.prepared(d["gl"], d["observed"], B.intervals(rng, 16))
    ctx = objective.ContextFounders(founders, site_frequency=prep.site_frequency)
    sel_fn = lambda p, f, ll: float(ll) - ctx.claims(p)[2]
    start = founders.copy()
    start[0, 0] ^= 1
    out = fit.fit_fixed(start, None, prep, PathSearchParameters(), selection=sel_fn, with_posteriors=False)
    assert out.converged
    # The returned panel achieves at least the selection objective of the fitted start.
    s_init = fit.fit_fixed(start, None, prep, PathSearchParameters(update_backstop_base=0, update_backstop_per_founder=0, update_backstop_per_site=0), with_posteriors=False)
    assert sel_fn(out.panel, out.frequencies, out.objective) >= sel_fn(s_init.panel, s_init.frequencies, s_init.objective) - 1e-9


# ---------------------------------------------------------------------------
# D04-27: simultaneous flip and exact single comparisons across a large tie
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls05", "ls06")
def test_d04_27_tied_move_simultaneous_flip_above_cap():
    """All nine tied founders and their simultaneous flip compete on the same objective."""
    panel = np.eye(10, 12, dtype=np.int64)
    freq = np.full(10, 0.1)
    # 9 tied moves: each flips site 11 on rows 0..8.
    moves = [(i, np.array([11], dtype=np.intp)) for i in range(9)]
    calls = [0]

    class _ImprovingSimultaneousWS:
        class prepared:
            site_frequency = np.full(12, 0.5)

        def state(self, trial, _f, _lvl):
            calls[0] += 1
            # Simultaneous flip of all 9 rows at site 11 improves log-likelihood by +5 nats.
            gain = 5.0 if int(trial[:9, 11].sum()) == 9 else 0.0
            return {"log_likelihood": -10.0 + gain}

    base_obj = -10.0 + fit.regularizer(panel, freq, site_frequency=np.full(12, 0.5))
    res = fit._tied_move(panel, freq, moves, _ImprovingSimultaneousWS(), base_obj)
    assert res is not None
    assert calls[0] == 10  # nine founder moves and their joint alternative
    assert int(res[2][:9, 11].sum()) == 9

    class _SingleWinner(_ImprovingSimultaneousWS):
        def state(self, trial, _f, _lvl):
            gain = 2.0 if trial[8, 11] and int(trial[:9, 11].sum()) == 1 else 0.0
            return {"log_likelihood": -10.0 + gain}

    single = fit._tied_move(panel, freq, moves, _SingleWinner(), base_obj)
    assert single is not None and single[0] == 8


# ---------------------------------------------------------------------------
# D04-28: ContextFounders retains multiplicity (no Hamming 1 -> 0 tens-of-nats jump)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls04")
def test_d04_28_context_founders_retains_multiplicity_smooth_across_hamming_1_to_0():
    """Two context founders converging from Hamming distance 1 to 0 change code length smoothly,
    not by an abrupt ~L*log(2) jump."""
    length = 40
    f0 = np.zeros(length, dtype=np.int64)
    f1_d1 = f0.copy()
    f1_d1[0] = 1
    f1_d0 = f0.copy()
    # Panel has two closely related haplotypes: exact f0 and 1-edit neighbour.
    p = np.vstack([f0, f1_d1])

    ctx_d1 = objective.ContextFounders(np.vstack([f0, f1_d1]))
    ctx_d0 = objective.ContextFounders(np.vstack([f0, f1_d0]))
    assert len(ctx_d1) == 2 and len(ctx_d0) == 2
    c_d1 = ctx_d1.claims(p)[2]
    c_d0 = ctx_d0.claims(p)[2]
    # Code increases by a single 1-edit ball (~log(41) = 3.71 nats), NOT ~40*log(2) = 27.7 nats!
    jump = c_d0 - c_d1
    assert 0.0 < jump < 5.0
    assert_allclose(jump, objective.edit_ball_code(length, 1), rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# D04-29 & D04-53: Soft Sinkhorn claimer weights & smooth witness release
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls04", "ls21", "ls22")
def test_d04_53_and_d04_29_soft_claimer_weights_and_smooth_witness_release():
    """soft_claimer_weights varies smoothly across matching ties with exact symmetry,
    and context_witness_weight produces continuous additive effective support."""
    # Two founders, two panel rows: perturb cost of matching (0->0, 1->1) vs (0->1, 1->0) continuously.
    f0 = np.array([0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    f1 = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    ctx = objective.ContextFounders(np.vstack([f0, f1]))
    # Symmetric panel: row 0 = [0,0,1,1,0,0,0,0] (dist 2 from both!), row 1 = [1,1,0,0,0,0,0,0] (dist 2 from both!).
    sym_panel = np.array([[0, 0, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
    w_sym = ctx.soft_claimer_weights(sym_panel)
    # Exact symmetry at tie (no 1e-9 slack winner-take-all!).
    assert_allclose(w_sym[0, 0], w_sym[1, 0], rtol=1e-9, atol=1e-10)
    assert_allclose(w_sym[0, 1], w_sym[1, 1], rtol=1e-9, atol=1e-10)

    # 0/1 allele swap & row permutation equivariance.
    ctx_sw = objective.ContextFounders(1 - np.vstack([f0, f1]))
    w_sw = ctx_sw.soft_claimer_weights(1 - sym_panel)
    assert_allclose(w_sw, w_sym, rtol=1e-9, atol=1e-10)

    # Smooth continuous change of soft_claimer_weights as a single cost entry varies continuously.
    # Test via partial Sinkhorn monotonicity when Hamming distance changes smoothly via edit_cost scaling:
    # founder 0 matches panel[0] at dist 0, founder 1 at dist 1 -> founder 0 strongly dominates.
    asym_panel = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
    w_asym = ctx.soft_claimer_weights(asym_panel)
    assert w_asym[0, 0] > w_asym[1, 0]

    # context_witness_weight: continuous in [0, 1], matches witness union for exact match.
    wit = np.array([[True, False, True, True, True, True, True, True],
                    [False, True, True, True, True, True, True, True]], dtype=bool)
    w_mat = release.context_witness_weight(sym_panel, ctx, wit)
    assert w_mat.shape == sym_panel.shape
    assert np.all((w_mat >= 0.0) & (w_mat <= 1.0))
    # Site 0 witnessed by founder 0 (matches panel[0, 0]==0); site 1 witnessed by founder 1 (matches panel[1, 1]==1).
    assert_allclose(w_mat[0, 0], w_mat[1, 1], rtol=1e-9, atol=1e-10)
    assert w_mat[0, 1] == 0.0
    assert 0.25 < w_mat[0, 0] < 0.75


# ---------------------------------------------------------------------------
# D04-30: Smooth consensus probability taper across [tol, 2*tol]
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls19", "ls20")
def test_d04_30_smooth_consensus_probability_taper():
    """_smooth_alternative_weight tapers C^1 smoothly from 1 to 0 over [tol, 2*tol] with zero step at tol."""
    tol = 2.0**-10
    deltas = np.linspace(0.0, 2.5 * tol, 51)
    weights = np.array([rounds._smooth_alternative_weight(float(d), tol) for d in deltas])
    assert_allclose(weights[0], 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(weights[-1], 0.0, rtol=1e-9, atol=1e-10)
    assert np.all(np.diff(weights) <= 1e-12)
    # Zero discontinuity across delta == tol and delta == 2*tol!
    assert float(np.max(np.abs(np.diff(weights)))) < 0.08


# ---------------------------------------------------------------------------
# D04-32: Conservative merge_upper_bound prevents unsolved-merge bonus
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls09", "ls11")
def test_d04_32_merge_upper_bound_is_valid_conservative_bound():
    """ContextScreen.merge_upper_bound >= exact post-merge description code for every merge (i, j) -> replacement,
    preventing unsolved merges from gaining an optimistic bonus over exact-coded merges."""
    rng = np.random.default_rng(45232)
    length = 16
    founders = B.distinct_rows(rng, 5, length)
    panel = B.distinct_rows(rng, 6, length)
    ctx = objective.ContextFounders(founders)
    screen = objective.ContextScreen(panel, ctx)
    for i in range(len(panel)):
        for j in range(i + 1, len(panel)):
            for rep in (panel[i], panel[j], rng.integers(0, 2, size=length, dtype=np.int64)):
                rows_arr = rep[None, :]
                batch_rc, *_ = screen.merge_batch(rows_arr, np.array([i], dtype=np.int64), np.array([j], dtype=np.int64))
                new_code = float(objective.row_code(rows_arr, ctx.site_frequency)[0])
                code_sum = float(screen.row_code_sum - screen.row_codes[i] - screen.row_codes[j] + new_code)
                ub = screen.merge_upper_bound(i, j, batch_rc[0], code_sum)
                merged = np.vstack([np.delete(panel, [i, j], axis=0), rows_arr])
                exact = ctx.claims(merged)[2]
                # Upper bound on code cost must never be strictly less than exact code (beyond rounding)!
                assert ub >= exact - 1e-9


# ---------------------------------------------------------------------------
# D04-33: winning_members leader-anchored (no 4q -> 0 snap)
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls12")
def test_d04_33_winning_members_leader_anchored():
    """winning_members keeps all proposals within the leader-anchored band without 4q -> 0 snap."""
    tol = 2.0**-10
    # 12 proposals spaced at 0.5*tol (span 5.5*tol > 4*tol): leader 0.0 admits proposals 0, 1, 2.
    scores = [-0.5 * i * tol for i in range(12)]
    keys = [f"m{i:02d}".encode() for i in range(12)]
    classes = tie_classes(scores, tol, content=keys, descending=True)
    winners = search.winning_members(classes, scores)
    assert list(winners) == [0, 1, 2]


# ---------------------------------------------------------------------------
# D04-61: Laplace pseudo-support in _combine_duplicates & supermajority consensus
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls26", "ls27")
def test_d04_61_combine_duplicates_no_zero_cliff_and_consensus_supermajority():
    """_combine_duplicates varies smoothly down to zero support (no 0/0 jump), and _consensus_rows
    uses >= 2/3 supermajority agreement."""
    q_dup = np.array([[0.9, 0.2], [0.7, 0.4]], dtype=np.float64)
    # Sweep support smoothly toward 0: combined q must converge cleanly to arithmetic mean (0.8, 0.3) without jump!
    inv2 = np.array([0, 0], dtype=np.int64)
    vals = []
    for scale in (1.0, 1e-2, 1e-5, 1e-8, 1e-10, 0.0):
        sup = np.array([[scale, scale], [scale, scale]], dtype=np.float64)
        q_c, _ = context_refit._combine_duplicates(q_dup, sup, inv2, 1)
        vals.append(q_c[0])
    for q_c in vals:
        assert_allclose(q_c, [0.8, 0.3], rtol=1e-9, atol=1e-10)
    # Verify continuity when one copy has tiny nonzero support eps and the other has 0.
    q_eps, _ = context_refit._combine_duplicates(q_dup, np.array([[1e-9, 0.0], [0.0, 0.0]]), inv2, 1)
    assert 0.8 < q_eps[0, 0] < 0.9

    # _consensus_rows: 2/3 agrees -> called; 1/2 disagrees -> -1.
    rows_3 = np.array([[1, 0, 1], [1, 0, 0], [1, 1, 0]], dtype=np.int8)
    cons = context_refit._consensus_rows(rows_3, np.array([0, 0, 0], dtype=np.int64), 1)
    assert_array_equal(cons[0], [1, 0, 0])  # site 0: 3/3=1, site 1: 2/3=0, site 2: 2/3=0
    rows_4 = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], dtype=np.int8)
    assert_array_equal(context_refit._consensus_rows(rows_4, np.array([0, 0, 0, 0], dtype=np.int64), 1)[0], [-1, -1])
    assert isinstance(ContextRefitParameters(), ContextRefitParameters)
    assert isinstance(CandidateBankParameters(), CandidateBankParameters)
    assert isinstance(SelectionParameters(), SelectionParameters)


# ---------------------------------------------------------------------------
# Rev452-Upstream regression tests: M1a, M1b, m2
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("ls04", "ls21", "ls22")
def test_m1a_context_witness_weight_ceiling_normalization_rescues_zero_direct_support():
    """M1a: normalizing against max(P_exact(0, row_code, tau), sum P) lets exact matches rescue at
    direct_sup == 0 across all block lengths while withholding 50/50 disagreeing tied claimers."""
    from haplotype_reconstruction.contracts.selection import PathFit, PathRelease
    from haplotype_reconstruction.science.selection.parameters import PathReleaseParameters

    # 1. Exact 1-on-1 matches achieve w_wit == 1.0 and multi-founder exact matches achieve full credit == 1.0
    # across block lengths L = 8, 20, 40 (no 80/81 Sinkhorn cap disabling zero-direct-support rescue!).
    for length in (8, 20, 40):
        f1 = np.zeros((1, length), dtype=np.int64)
        ctx1 = objective.ContextFounders(f1)
        wit1 = np.ones((1, length), dtype=bool)
        w1 = release.context_witness_weight(f1, ctx1, wit1)
        assert_allclose(w1, 1.0, rtol=1e-9, atol=1e-10)

        rng = np.random.default_rng(45201 + length)
        f4 = B.distinct_rows(rng, 4, length)
        ctx4 = objective.ContextFounders(f4)
        wit4 = np.ones((4, length), dtype=bool)
        w4 = release.context_witness_weight(f4, ctx4, wit4)
        assert float(w4.min()) >= 0.95
        assert_allclose(release._witness_rescue_credit(w4), 1.0, rtol=1e-9, atol=1e-10)

        # Direct support == 0 must rescue cleanly via release_with_witness!
        base = PathRelease(
            calls=np.full((4, length), -1, dtype=np.int8),
            probability=np.full((4, length), 0.999, dtype=np.float64),
            supporters=np.zeros((4, length), dtype=np.int64),
            unknown_copy_fraction=0.0,
            has_depth=np.ones(2, dtype=bool),
            unknown_slots=np.zeros(2, dtype=np.int8),
            unknown_mass=0.0,
            direct_support=np.zeros((4, length), dtype=np.float64),
        )
        fit_obj = PathFit(
            panel=f4,
            frequencies=np.full(4, 0.25),
            allele_probability=np.where(f4 == 1, 0.999, 0.001),
            occupancy=np.ones((4, length)),
            log_likelihood=0.0,
            objective=0.0,
            converged=True,
            termination="conditional_fixed_point",
        )
        rescued = release.release_with_witness(
            fit_obj, base, PathReleaseParameters(min_supporters=2), context=ctx4, witness=wit4
        )
        assert rescued.context_cells == 4 * length
        assert_array_equal(rescued.calls, f4.astype(np.int8))

    # 2. Genuine 50/50 competing tie on disagreeing sites gives exact 0.5 weight (0 rescue credit)
    # and does NOT rescue even with direct_sup == 1, whereas agreeing tied sites give 1.0 and DO rescue.
    cf_founders = np.array([[0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=np.int64)
    cf_witness = np.array([[True, False, True, False, False, False], [False, True, True, False, False, False]], dtype=bool)
    panel1 = np.array([[0, 0, 0, 0, 0, 0]], dtype=np.int64)
    ctx_tie = objective.ContextFounders(cf_founders)
    w_tie = release.context_witness_weight(panel1, ctx_tie, cf_witness)
    assert_allclose(w_tie[0, :3], [0.5, 0.5, 1.0], rtol=1e-9, atol=1e-10)
    assert_allclose(release._witness_rescue_credit(w_tie[0, :3]), [0.0, 0.0, 1.0], rtol=1e-9, atol=1e-10)
    base_tie = PathRelease(
        calls=np.full((1, 6), -1, dtype=np.int8),
        probability=np.full((1, 6), 0.999, dtype=np.float64),
        supporters=np.ones((1, 6), dtype=np.int64),
        unknown_copy_fraction=0.0,
        has_depth=np.ones(2, dtype=bool),
        unknown_slots=np.zeros(2, dtype=np.int8),
        unknown_mass=0.0,
        direct_support=np.ones((1, 6), dtype=np.float64),
    )
    fit_tie = PathFit(
        panel=panel1,
        frequencies=np.array([1.0]),
        allele_probability=np.full((1, 6), 0.001),
        occupancy=np.ones((1, 6)),
        log_likelihood=0.0,
        objective=0.0,
        converged=True,
        termination="conditional_fixed_point",
    )
    resc_tie = release.release_with_witness(
        fit_tie, base_tie, PathReleaseParameters(min_supporters=2), context=ctx_tie, witness=cf_witness
    )
    assert_array_equal(resc_tie.calls[0], [-1, -1, 0, -1, -1, -1])


@pytest.mark.method_unit("ls21", "ls22")
def test_m1b_release_with_witness_uses_direct_support_matching_release():
    """M1b: PathRelease carries direct_support so release_with_witness matches release() identically."""
    from haplotype_reconstruction.contracts.payload import from_payload, to_payload
    from haplotype_reconstruction.contracts.selection import PathFit, PathRelease
    from haplotype_reconstruction.science.selection.parameters import PathReleaseParameters

    # Partial witness (d=1 vs d=2 -> w_wit ~ 0.806, w_credit ~ 0.758 at sites 0 & 2) so direct_support
    # strictly changes rescue outcome compared to integer supporters alone!
    panel = np.array([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=np.int64)
    ctx_f = np.array([[0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.int64)
    ctx = objective.ContextFounders(ctx_f)
    wit = np.ones((2, 8), dtype=bool)
    gl = np.full((3, 8, 3), 1e-4, dtype=np.float64)
    gl[:, :, 0] = 0.9998
    gl[:, 1, :] = [1e-4, 1e-4, 0.9998]
    gl[1, 0, :] = [0.46, 0.08, 0.46]
    prep = B.prepared(gl, np.ones((3, 8), dtype=bool), np.full(7, 1e-4))
    fit_obj = PathFit(
        panel=panel,
        frequencies=np.array([1.0]),
        allele_probability=np.where(panel == 1, 0.999, 0.001),
        occupancy=np.ones((1, 8)),
        log_likelihood=0.0,
        objective=0.0,
        converged=True,
        termination="conditional_fixed_point",
    )
    cfg = PathReleaseParameters(min_supporters=5, min_call_probability=0.5)
    direct = release.release(fit_obj, prep, cfg)
    assert direct.direct_support is not None
    # Verify PathRelease serialization roundtrip preserves direct_support.
    direct_rt = from_payload(PathRelease, to_payload(direct))
    assert direct_rt.direct_support is not None
    assert_allclose(direct_rt.direct_support, direct.direct_support, rtol=1e-9, atol=1e-10)

    # Confirm exact equivalence between release() and release_with_witness() across direct and roundtripped releases.
    ref = release.release(fit_obj, prep, cfg, context=ctx, witness=wit)
    got = release.release_with_witness(fit_obj, direct, cfg, context=ctx, witness=wit)
    got_rt = release.release_with_witness(fit_obj, direct_rt, cfg, context=ctx, witness=wit)
    assert_array_equal(got.calls, ref.calls)
    assert got.context_cells == ref.context_cells
    assert_array_equal(got_rt.calls, ref.calls)
    assert got_rt.context_cells == ref.context_cells

    # Direct synthetic probe where supporters=1, direct_support=1.8, min_supporters=5, w_credit~0.758 at site 0:
    # without direct_support: 1 + 0.758*5 = 4.79 < 5 (missed!); with direct_support: 1.8 + 0.758*5 = 5.59 >= 5 (rescued!).
    synth_no_mass = PathRelease(
        calls=np.full((1, 8), -1, dtype=np.int8),
        probability=np.full((1, 8), 0.999, dtype=np.float64),
        supporters=np.ones((1, 8), dtype=np.int64),
        unknown_copy_fraction=0.0,
        has_depth=np.ones(2, dtype=bool),
        unknown_slots=np.zeros(2, dtype=np.int8),
        unknown_mass=0.0,
        direct_support=None,
    )
    synth_with_mass = PathRelease(
        calls=np.full((1, 8), -1, dtype=np.int8),
        probability=np.full((1, 8), 0.999, dtype=np.float64),
        supporters=np.ones((1, 8), dtype=np.int64),
        unknown_copy_fraction=0.0,
        has_depth=np.ones(2, dtype=bool),
        unknown_slots=np.zeros(2, dtype=np.int8),
        unknown_mass=0.0,
        direct_support=np.full((1, 8), 1.8, dtype=np.float64),
    )
    resc_no_mass = release.release_with_witness(fit_obj, synth_no_mass, cfg, context=ctx, witness=wit)
    resc_with_mass = release.release_with_witness(fit_obj, synth_with_mass, cfg, context=ctx, witness=wit)
    assert resc_no_mass.calls[0, 0] == -1
    assert resc_with_mass.calls[0, 0] == 0


@pytest.mark.method_unit("ls19", "ls20")
def test_m2_blend_near_alternatives_does_not_call_release(monkeypatch):
    """m2: _blend_near_alternatives_probability never calls dead release() while blending runner-up probabilities."""
    from haplotype_reconstruction.contracts.panels import LocalPanel
    from haplotype_reconstruction.contracts.selection import PathFit, SearchOutcome

    def _boom(*_a, **_kw):
        raise AssertionError("dead release() must not be invoked by _blend_near_alternatives_probability")

    monkeypatch.setattr(rounds, "release", _boom)

    win_p = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int64)
    alt_p = np.array([[0, 0, 0, 1], [1, 1, 1, 1]], dtype=np.int64)
    win_prob = np.array([[0.01, 0.01, 0.01, 0.01], [0.99, 0.99, 0.99, 0.99]], dtype=np.float64)
    alt_prob = np.array([[0.01, 0.01, 0.01, 0.99], [0.99, 0.99, 0.99, 0.99]], dtype=np.float64)

    def _out(p, pr, obj):
        return SearchOutcome(
            fit=PathFit(p, np.array([0.5, 0.5]), pr, np.ones_like(pr), obj, obj, True, "conditional_fixed_point"),
            selection_objective=obj,
            trace=(),
            search_start="start",
            round_backstop=False,
            context_founders=None,
            free_rows=2,
            input_key="k",
            work=(),
        )

    tol = 1e-3
    win_out = _out(win_p, win_prob, -10.0)
    alt_out = _out(alt_p, alt_prob, -10.0 - 1.5 * tol)  # w = 0.5 inside (tol, 2*tol)
    panel = LocalPanel(
        block=0,
        site_start=0,
        positions=np.arange(4, dtype=np.int64) * 100,
        kept=np.ones(4, dtype=bool),
        calls=win_p.astype(np.int8),
        alt_probability=win_prob.copy(),
        support=np.full((2, 4), 5.0),
        has_depth=np.ones(2, dtype=bool),
        unknown_slots=np.zeros(2, dtype=np.int8),
        unknown_mass=0.0,
    )
    blended = rounds._blend_near_alternatives_probability(panel, win_out, [(alt_out, 1.5 * tol)], tol)
    # Row 0 site 3 disagreed with alt_p -> p_cons = 0.5 -> blended = 0.5*0.01 + 0.5*0.5 = 0.255!
    assert_allclose(blended.alt_probability[0, 3], 0.255, rtol=1e-9, atol=1e-10)
    assert_allclose(blended.alt_probability[0, 0], 0.01, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("ls04", "ls21", "ls22")
def test_f2_damped_newton_partial_sinkhorn_long_blocks_and_closed_form_ceiling():
    """F2: damped-Newton partial-Sinkhorn converges cleanly on L = 100..800 blocks without stalling at
    [0.5, 0.5], giving P = [~1.0, ~0.0] and full context-witness rescue; closed-form _exact_match_ceiling
    matches the exact 1x1 partial-Sinkhorn fixed point across negative and huge log_k."""
    from haplotype_reconstruction.contracts.selection import PathFit, PathRelease
    from haplotype_reconstruction.science.selection.parameters import PathReleaseParameters

    # 1. Realistic long blocks L = 100, 200, 400, 800: exact match + 10%-divergent extra context founder.
    # Previously 80-iter alternating Sinkhorn stalled at P = [0.5, 0.5] -> w_wit = 0.5 -> 0 rescue credit!
    for length in (100, 200, 400, 800):
        f_exact = np.zeros(length, dtype=np.int64)
        f_div = f_exact.copy()
        f_div[: length // 10] = 1
        founders = np.vstack([f_exact, f_div])
        panel = f_exact[None, :]
        ctx = objective.ContextFounders(founders)

        p_mat = ctx.soft_claimer_weights(panel, temperature=0.5)
        assert p_mat.shape == (2, 1)
        assert_allclose(p_mat[0, 0], 1.0, rtol=1e-9, atol=1e-10)
        assert float(p_mat[1, 0]) < 1e-10

        # Exact founder-permutation, REF/ALT swap, and chromosome-mirror invariance.
        p_perm = objective.ContextFounders(founders[::-1]).soft_claimer_weights(panel, temperature=0.5)
        assert_allclose(p_perm[::-1], p_mat, rtol=1e-9, atol=1e-10)
        p_swap = objective.ContextFounders(1 - founders).soft_claimer_weights(1 - panel, temperature=0.5)
        assert_allclose(p_swap, p_mat, rtol=1e-9, atol=1e-10)
        p_mir = objective.ContextFounders(founders[:, ::-1]).soft_claimer_weights(panel[:, ::-1], temperature=0.5)
        assert_allclose(p_mir, p_mat, rtol=1e-9, atol=1e-10)

        # Full context-witness rescue at direct_sup == 0 even on the 10% sites where f_div disagrees!
        wit = np.ones((2, length), dtype=bool)
        w_wit = release.context_witness_weight(panel, ctx, wit)
        assert_allclose(w_wit, 1.0, rtol=1e-9, atol=1e-10)
        assert_allclose(release._witness_rescue_credit(w_wit), 1.0, rtol=1e-9, atol=1e-10)
        base = PathRelease(
            calls=np.full((1, length), -1, dtype=np.int8),
            probability=np.full((1, length), 0.999, dtype=np.float64),
            supporters=np.zeros((1, length), dtype=np.int64),
            unknown_copy_fraction=0.0,
            has_depth=np.ones(2, dtype=bool),
            unknown_slots=np.zeros(2, dtype=np.int8),
            unknown_mass=0.0,
            direct_support=np.zeros((1, length), dtype=np.float64),
        )
        fit_obj = PathFit(
            panel=panel,
            frequencies=np.array([1.0]),
            allele_probability=np.full((1, length), 0.001),
            occupancy=np.ones((1, length)),
            log_likelihood=0.0,
            objective=0.0,
            converged=True,
            termination="conditional_fixed_point",
        )
        rescued = release.release_with_witness(
            fit_obj, base, PathReleaseParameters(min_supporters=2), context=ctx, witness=wit
        )
        assert rescued.context_cells == length
        assert_array_equal(rescued.calls, panel.astype(np.int8))

    # 2. Edge cases: F == 0, K == 0, all -inf, and closed-form _exact_match_ceiling parity.
    assert objective._partial_sinkhorn_newton(np.zeros((0, 3))).shape == (0, 3)
    assert objective._partial_sinkhorn_newton(np.zeros((3, 0))).shape == (3, 0)
    assert_array_equal(objective._partial_sinkhorn_newton(np.full((2, 2), -np.inf)), np.zeros((2, 2)))
    rc = np.array([-200.0, -20.0, -1.0, 0.0, 1.0, 20.0, 600.0, 4000.0])
    ceils = release._exact_match_ceiling(rc, temperature=0.5)
    assert np.all(np.isfinite(ceils)) and np.all((ceils >= 0.0) & (ceils <= 1.0))
    for val, c_got in zip(rc, ceils, strict=True):
        c_ref = float(objective._partial_sinkhorn_newton(np.array([[val / 0.5]]))[0, 0])
        assert_allclose(c_got, c_ref, rtol=1e-9, atol=1e-10)
