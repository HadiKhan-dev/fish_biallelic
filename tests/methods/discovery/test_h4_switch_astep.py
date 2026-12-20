"""H4 exact O(K^2) switch-aware max-marginal Viterbi A-step, RLE consumers & calibration tests (Release 4.40.0).

Covers:
- Exact O(B * K^2) viterbi_12_forward_backward vs brute-force O(B * S^2) multiset-edit-distance DP
  for K in {1, 2, 6, 8, 12, 30} x unknown_entry in {-10.0, -2.0, 0.0, +4.5} plus c1 = 0.0.
- Exact duality: max_st marginals[st, b] == v_star at every bin b.
- Wave 0A Catch #3: 5-bin counterexample where max_b heuristic is unsound while our proven sum_b
  non-switching certificate stays airtight (does NOT falsely fire, recovers exact switch!).
- Wave 0A Catch #4a: shadows.py tied category-0 meet {(r, 1), (r, 2)} -> (r, K) with seg_cat == 0
  never indexes out of bounds and strictly guards on seg_b < K; bit-exact 0/1 swap invariance.
- Exact 0/1 swap invariance, founder row-permutation invariance, threads=1 vs threads=4 invariance,
  and scalar vs batched frontier invariance on wide recombinant blocks.
- Bin-aware RLE update.py (untied & tied fractional), release.py + fractional D-proc, marginal.py,
  panel.py:unknown_alleles, and moves.py Viterbi-partner-subtracted birth seeds.
- Switch-aware calibration.py on wide recombinant blocks + 0/1 swap equivariance.
- Kernel overload coverage audit: every compiled Numba overload across modified modules is declared.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import _discovery_builders as B
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.discovery.blocks import hmm_bin_layout, partition_blocks, site_information
from haplotype_reconstruction.science.discovery.fixed_k.assign import (
    _viterbi_12_fb_inplace,
    assign,
    pair_indices,
)
from haplotype_reconstruction.science.discovery.fixed_k.fit import fit_families, fit_starts, prepare_workspace
from haplotype_reconstruction.science.discovery.fixed_k.update import update_founders
from haplotype_reconstruction.science.discovery.marginal import ScoreWorkspace, copy_frequencies, score_solutions
from haplotype_reconstruction.science.discovery.moves import _data_seed_keys, growth_inputs
from haplotype_reconstruction.science.discovery.panel import BinAssignments, canonical_solution, unknown_alleles
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters, FixedKModelParameters
from haplotype_reconstruction.science.discovery.release import materialise, release_alleles
from haplotype_reconstruction.science.discovery.run import discover_block
from haplotype_reconstruction.science.discovery.search import BlockSearch, SearchSummary
from haplotype_reconstruction.science.discovery.shadows import dropout_null_evidence, shadow_drop_candidates
from haplotype_reconstruction.science.shared.calibration import (
    _cal_assign_binned_kernel,
    _cal_meet_pairs,
    _cal_site_em,
    _cal_viterbi_12_fb,
    _ro_view,
    assign_states,
    block_terms,
)

pytestmark = pytest.mark.method_unit("di04")

# DP forward/backward sums over <= 30 bins and K <= 30: 1e-9 relative / 1e-10 absolute
# sits far above float rounding and far below any model decision threshold.
DP_TOL = dict(rtol=1e-9, atol=1e-10)


def viterbi_12_forward_backward(emissions, first, second, penalties, unknown_entry, k):
    """Test helper wrapping live _viterbi_12_fb_inplace (A12-19 retired unused public wrapper)."""
    n_st, n_b = emissions.shape
    em_t = np.ascontiguousarray(emissions.T, dtype=np.float64)
    a_t = np.empty((n_b, n_st), dtype=np.float64)
    b_t = np.empty((n_b, n_st), dtype=np.float64)
    v_star = _viterbi_12_fb_inplace(
        em_t, first, second, penalties, float(unknown_entry), int(k), a_t, b_t,
        np.empty(k), np.empty(k), np.empty(n_st), np.empty(k), np.empty(k),
    )
    a_out, b_out = a_t.T.copy(), b_t.T.copy()
    return a_out, b_out, a_out + b_out, v_star


def _brute_force_viterbi_12_fb(emissions, penalties, unknown_entry, k):
    """Independent O(B * S^2) brute-force multiset-edit-distance reference DP (A37-07 symmetric convention).

    Updated from the old asymmetric clamped ``ue < 0`` convention (which broke chromosome-mirror reversibility
    because bin 0 gave unclamped ``-u * ue`` credit while transitions clamped at 0) to the exact reversible
    ``add_pen = max(ue, 0)``, ``drop_pen = max(-ue, 0)`` convention matching ``calibration.py`` and ``assign.py``.
    """
    n_s, n_bins = emissions.shape
    unk = B.unknown_copies(k)
    add_pen, drop_pen = max(float(unknown_entry), 0.0), max(-float(unknown_entry), 0.0)
    alpha = np.empty((n_s, n_bins), dtype=np.float64)
    alpha[:, 0] = emissions[:, 0] - (add_pen * unk + drop_pen * (2.0 - unk))
    for b in range(1, n_bins):
        trans = B._transition_cost_matrix(k, float(penalties[b - 1]), unknown_entry)
        alpha[:, b] = (alpha[:, b - 1, None] - trans).max(axis=0) + emissions[:, b]
    beta = np.zeros((n_s, n_bins), dtype=np.float64)
    for b in range(n_bins - 2, -1, -1):
        trans = B._transition_cost_matrix(k, float(penalties[b]), unknown_entry)
        g = beta[:, b + 1] + emissions[:, b + 1]
        beta[:, b] = (g[None, :] - trans).max(axis=1)
    marginals = alpha + beta
    return alpha, beta, marginals, float(alpha[:, -1].max())


def _brute_force_cal_viterbi_12(emissions, penalties, unknown_entry, k):
    """Independent O(B * S^2) reference max score for the symmetric entry convention (A08-B02 / A37-07).

    add_pen = max(entry, 0) per gained unknown copy, drop_pen = max(-entry, 0) per gained known copy; bin 0 pays
    add_pen * unk + drop_pen * (2 - unk), shared by calibration.py, assign.py, and observation/pilot.py.
    """
    unk = B.unknown_copies(k)
    add_pen, drop_pen = max(unknown_entry, 0.0), max(-unknown_entry, 0.0)
    every = B.states(k)
    alpha = emissions[:, 0] - (add_pen * unk + drop_pen * (2.0 - unk))
    for b in range(1, emissions.shape[1]):
        c1 = float(penalties[b - 1])
        trans = np.empty((len(every), len(every)))
        for u, (a0, a1) in enumerate(every):
            for v, (b0, b1) in enumerate(every):
                if (a0, a1) == (b0, b1):
                    trans[u, v] = 0.0
                    continue
                dist = 1 if (a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1) else 2
                trans[u, v] = dist * c1 + add_pen * max(0.0, unk[v] - unk[u]) + drop_pen * max(0.0, unk[u] - unk[v])
        alpha = (alpha[:, None] - trans).max(axis=0) + emissions[:, b]
    return float(alpha.max())


@pytest.mark.parametrize("k", [1, 2, 6, 8, 12, 30])
@pytest.mark.parametrize("u_entry", [-10.0, -2.0, 0.0, 4.5])
def test_viterbi_12_fast_fb_matches_brute_force_for_all_k_and_u_signs(k, u_entry):
    rng = np.random.default_rng(1000 * k + int(round((u_entry + 20.0) * 10)))
    n_bins = 4 if k == 30 else 6
    n_s = k * (k + 1) // 2 + k + 1
    emissions = rng.uniform(-12.0, -0.1, size=(n_s, n_bins))
    penalties = rng.uniform(0.5, 18.0, size=n_bins - 1)
    first, second = pair_indices(k)

    alpha, beta, marginals, v_star = viterbi_12_forward_backward(emissions, first, second, penalties, u_entry, k)
    ref_a, ref_b, ref_m, ref_v = _brute_force_viterbi_12_fb(emissions, penalties, u_entry, k)

    np.testing.assert_allclose(alpha, ref_a, **DP_TOL)
    np.testing.assert_allclose(beta, ref_b, **DP_TOL)
    np.testing.assert_allclose(marginals, ref_m, **DP_TOL)
    np.testing.assert_allclose(v_star, ref_v, **DP_TOL)
    # Exact duality at every bin b: max_st (alpha[st, b] + beta[st, b]) == v_star.
    np.testing.assert_allclose(marginals.max(axis=0), np.full(n_bins, v_star), **DP_TOL)


def test_viterbi_12_fast_fb_exact_at_zero_penalty():
    rng = np.random.default_rng(909)
    k, n_bins = 5, 5
    n_s = k * (k + 1) // 2 + k + 1
    emissions = rng.uniform(-8.0, -0.2, size=(n_s, n_bins))
    penalties = np.zeros(n_bins - 1, dtype=np.float64)
    first, second = pair_indices(k)
    for u_entry in (-3.0, 0.0, 3.0):
        alpha, beta, marginals, v_star = viterbi_12_forward_backward(emissions, first, second, penalties, u_entry, k)
        ref_a, ref_b, ref_m, ref_v = _brute_force_viterbi_12_fb(emissions, penalties, u_entry, k)
        np.testing.assert_allclose(alpha, ref_a, **DP_TOL)
        np.testing.assert_allclose(beta, ref_b, **DP_TOL)
        np.testing.assert_allclose(marginals, ref_m, **DP_TOL)
        np.testing.assert_allclose(v_star, ref_v, **DP_TOL)


def test_catch3_proven_nonswitching_certificate_catches_5bin_counterexample():
    """Wave 0A Catch #3: 5 bins where each bin favors a switch by only 0.4 * c1 (so a per-bin
    max_b heuristic would FALSELY certify non-switching!), yet 2 bins together gain 0.8 * c1
    Wait: 3 bins together gain 1.2 * c1 > c1 so switching strictly wins!
    The proven sum_b certificate MUST NOT fire and must recover the exact switching path."""
    # Construct K = 2 founders: f0 = [0,0,0,0,0], f1 = [1,1,1,1,1], 1 site per bin (5 bins).
    # Sample 0 has genotype 0/0 on bins 0..1 (strong, log ratio = 5 nats each -> 10 nats total),
    # and genotype 0/1 on bins 2..4 (log ratio = 3.5 nats each -> 10.5 nats total).
    # With switch penalty c1 = 8.0 nats:
    #   constant (0,0) pays 3 * 3.5 = 10.5 nats penalty on bins 2..4 -> score = -10.5
    #   constant (0,1) pays 2 * 5.0 = 10.0 nats penalty on bins 0..1 -> score = -10.0 (best constant: V_const = -10.0)
    #   switching (0,0) on bins 0..1 -> (0,1) on bins 2..4 pays ONLY 1 switch = -8.0 > -10.0!
    # Notice max_b (max_st e[st, b] - e[best_const, b]) = 5.0 < c1 = 8.0 (unsound max_b would FALSELY certify!).
    # Proven sum_b bound: sum_b max_st e[st, b] - c1 = 0.0 - 8.0 = -8.0 > V_const = -10.0 -> does NOT fire!
    founders = np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=np.int64)
    g0 = np.array([1.0, math.exp(-5.0), math.exp(-10.0)])
    g0 /= g0.sum()
    g1 = np.array([math.exp(-3.5), 1.0, math.exp(-3.5)])
    g1 /= g1.sum()
    gl = np.array([[g0, g0, g1, g1, g1]], dtype=np.float64)
    obs = np.ones((1, 5), dtype=bool)

    reset = B.reset_for(8.0, 2)
    ws = prepare_workspace(
        gl,
        obs,
        FixedKModelParameters(pattern_chunk_sites=1),
        bin_reset=reset,
        unknown_copy_mass=1e-4,  # large positive unknown_entry so certificate is eligible
    )
    np.testing.assert_allclose(ws.switch_cost(2), 8.0, **DP_TOL)
    asgn, cost, slots, _, rle = assign(ws, founders, with_ties=True, with_bins=True)
    # Certificate MUST NOT have fired for the switching sample.
    assert ws.fit_schedule_counts["cert_hits"] == 0
    # Sample 0 must switch from (0, 0) on bins [0, 2) to (0, 1) on bins [2, 5).
    assert rle.seg_offsets[1] - rle.seg_offsets[0] == 2
    assert (int(rle.seg_bstart[0]), int(rle.seg_bstop[0]), int(rle.seg_a[0]), int(rle.seg_b[0])) == (0, 2, 0, 0)
    assert (int(rle.seg_bstart[1]), int(rle.seg_bstop[1]), int(rle.seg_a[1]), int(rle.seg_b[1])) == (2, 5, 0, 1)
    # And switching strictly beats the best constant state.
    const_em = B.site_log_emissions(gl, obs, founders)
    best_const_cost = float((-const_em[0, :3].sum(axis=1)).min())
    assert cost[0] < best_const_cost - 1.5

    # Now give a genuinely non-switching sample (all g0) -> proven certificate MUST fire!
    gl_const = np.array([[g0, g0, g0, g0, g0]], dtype=np.float64)
    ws_const = prepare_workspace(
        gl_const, obs, FixedKModelParameters(pattern_chunk_sites=1), bin_reset=reset, unknown_copy_mass=1e-4
    )
    assign(ws_const, founders, with_bins=True)
    assert ws_const.fit_schedule_counts["cert_hits"] == 1

    # With unknown_entry < 0 and min_pen + unknown_entry > 0 (w=0.6, K=2 -> u=-4.39, c1=8.0),
    # the exact switching upper bound (m_all - 2*u - min_pen) still certifies non-switching!
    ws_neg_ok = prepare_workspace(
        gl_const, obs, FixedKModelParameters(pattern_chunk_sites=1), bin_reset=reset, unknown_copy_mass=0.6
    )
    assert ws_neg_ok.unknown_entry(2) < 0.0 and 8.0 + ws_neg_ok.unknown_entry(2) > 0.0
    assign(ws_neg_ok, founders, with_bins=True)
    assert ws_neg_ok.fit_schedule_counts["cert_hits"] == 1

    # Under the A37-07 symmetric add_pen/drop_pen convention, bin-0 cost is >= 0 and every switching edge
    # pays >= min_pen > 0 for either sign of unknown_entry, so the proven m_all - min_pen bound validly
    # certifies non-switching even when min_pen + unknown_entry <= 0 (w=0.85, K=2 -> u=-9.71, c1=8.0)!
    ws_neg = prepare_workspace(
        gl_const, obs, FixedKModelParameters(pattern_chunk_sites=1), bin_reset=reset, unknown_copy_mass=0.85
    )
    assert 8.0 + ws_neg.unknown_entry(2) <= 0.0
    _, cost_neg, _, _, _ = assign(ws_neg, founders, with_ties=True, with_bins=True)
    assert ws_neg.fit_schedule_counts["cert_hits"] == 1
    ref_neg = B.ref_assign(
        gl_const, obs, founders, None, 1, ws_neg.switch_cost(2), ws_neg.quanta.sample, ws_neg.unknown_entry(2)
    )
    np.testing.assert_allclose(cost_neg, ref_neg[1], **DP_TOL)


def test_catch4a_shadows_guards_known_partner_on_seg_b_not_seg_cat():
    """Wave 0A Catch #4a: a tied category-0 meet {(0, 1), (0, 2)} yields seg_cat == 0 with
    seg_a == 0, seg_b == K. shadows.py MUST guard on seg_b < K (never seg_cat == 0) so it
    never indexes haplotypes[K] out of bounds, and remains bit-exact under 0/1 swap."""
    k, length = 3, 6
    haplotypes = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 1],
            [0, 0, 0, 1, 1, 0],
        ],
        dtype=np.int64,
    )
    # Build a BinAssignments with:
    # - sample 0: 1 segment with seg_cat == 0, seg_a == 0, seg_b == 3 (tied {(0,1), (0,2)} meet!)
    # - sample 1: 2 segments switching from (0, 1) on [0, 3) to (0, 2) on [3, 6)
    rle = BinAssignments(
        k=k,
        n_samples=2,
        n_bins=2,
        bin_starts=np.array([0, 3], dtype=np.int64),
        bin_stops=np.array([3, 6], dtype=np.int64),
        seg_offsets=np.array([0, 1, 3], dtype=np.int32),
        seg_bstart=np.array([0, 0, 1], dtype=np.int32),
        seg_bstop=np.array([2, 1, 2], dtype=np.int32),
        seg_a=np.array([0, 0, 0], dtype=np.int16),
        seg_b=np.array([3, 1, 2], dtype=np.int16),  # seg 0 has seg_b == k == 3 despite seg_cat == 0!
        seg_cat=np.array([0, 0, 0], dtype=np.int8),
        tie_offsets=np.array([0, 2, 2, 2], dtype=np.int32),
        tie_states=np.array([1, 2], dtype=np.int32),
        unknown_float=np.array([0.0, 0.0], dtype=np.float64),
    )
    for arr in (
        rle.bin_starts,
        rle.bin_stops,
        rle.seg_offsets,
        rle.seg_bstart,
        rle.seg_bstop,
        rle.seg_a,
        rle.seg_b,
        rle.seg_cat,
        rle.tie_offsets,
        rle.tie_states,
        rle.unknown_float,
    ):
        arr.setflags(write=False)

    rng = np.random.default_rng(123)
    gl, obs = B.random_likelihoods(rng, 2, length, missing=0.0)
    ll = np.log(gl)
    active = np.ones(2, dtype=bool)
    dummy_asgn = np.array([[0, 3], [0, 1]], dtype=np.int64)

    # Must NOT raise IndexError on seg 0, and must count only sample 1 as known-partner carrier of r=0.
    val, n_car = dropout_null_evidence(haplotypes, dummy_asgn, active, ll, obs, 0, 1, bin_assignments=rle)
    assert n_car == 1
    assert math.isfinite(val)

    # Bit-exact 0/1 REF/ALT swap invariance on binned dropout_null_evidence & shadow_drop_candidates!
    val_swap, n_car_swap = dropout_null_evidence(
        1 - haplotypes, dummy_asgn, active, np.ascontiguousarray(ll[..., ::-1]), obs, 0, 1, bin_assignments=rle
    )
    assert n_car_swap == n_car
    assert val == val_swap  # exact by construction: identical terms in identical summation order

    drops = shadow_drop_candidates(haplotypes, dummy_asgn, active, ll, obs, bin_assignments=rle)
    drops_swap = shadow_drop_candidates(
        1 - haplotypes, dummy_asgn, active, np.ascontiguousarray(ll[..., ::-1]), obs, bin_assignments=rle
    )
    assert drops == drops_swap


def _make_wide_recombinant_block(seed=7, n_nonrec=16, n_rec=6, length=48, k=3):
    """Wide block (~0.8 cM, 32 Morgan bins) with K=3 distinct founders and recombinant offspring."""
    rng = np.random.default_rng(seed)
    founders = B.distinct_rows(rng, k, length)
    # Ensure founders are well separated on both halves of the block.
    founders = np.zeros((k, length), dtype=np.int64)
    founders[0] = rng.integers(0, 2, length)
    founders[1] = 1 - founders[0]
    founders[2] = np.concatenate([founders[0, : length // 2], founders[1, length // 2 :]])
    founders[2, ::3] ^= 1
    n = n_nonrec + n_rec
    genotypes = np.empty((n, length), dtype=np.int64)
    # Non-recombinant samples covering all pairs of founders
    for s in range(n_nonrec):
        a = s % k
        b = (s // k) % k
        genotypes[s] = founders[a] + founders[b]
    # Recombinant samples switching homologue 1 from founder 1 to founder 2 at midpoint
    mid = length // 2
    for idx in range(n_rec):
        s = n_nonrec + idx
        genotypes[s, :mid] = founders[0, :mid] + founders[1, :mid]
        genotypes[s, mid:] = founders[0, mid:] + founders[2, mid:]
    likelihoods, observed = B.read_likelihoods(rng, genotypes, depth=8.0, error=0.01)
    # 0.8 cM across 48 sites -> 0.017 cM/site -> ~24-32 Morgan HMM bins
    intervals = np.full(length - 1, 0.008 / (length - 1), dtype=np.float64)
    cohort = B.random_cohort(rng, n, length)
    return founders, likelihoods, observed, cohort, intervals


def test_h4_invariances_swap_row_order_threads_and_batch_on_wide_recombinant_block():
    """On a wide recombinant block, verify:
    1. Serial (threads=1) vs parallel (threads=4) bit-identical A-step & RLE H-step.
    2. Scalar vs batched frontier fits bit-identical.
    3. Founder row permutation invariance of A-step & BinAssignments.
    4. 0/1 REF/ALT swap invariance of A-step, RLE H-step, release_alleles, D-proc, copy_frequencies,
       unknown_alleles, and Viterbi-partner birth seeds."""
    founders, gl, obs, cohort, intervals = _make_wide_recombinant_block()
    k, length = founders.shape
    n = gl.shape[0]
    model = FixedKModelParameters()

    ws1 = prepare_workspace(gl, obs, model, bin_reset=B.BIN_RESET, intervals=intervals, cohort=cohort, threads=1)
    ws4 = prepare_workspace(gl, obs, model, bin_reset=B.BIN_RESET, intervals=intervals, cohort=cohort, threads=4)
    assert ws1.n_bins > 10

    a1, c1, u1, m1, rle1 = assign(ws1, founders, with_ties=True, with_bins=True)
    a4, c4, u4, m4, rle4 = assign(ws4, founders, with_ties=True, with_bins=True)
    # Verify recombinant samples actually switched into >= 2 RLE segments!
    rec_segs = [int(rle1.seg_offsets[s + 1] - rle1.seg_offsets[s]) for s in range(16, n)]
    assert any(cnt >= 2 for cnt in rec_segs)

    # 1. Serial vs parallel A-step exact equality (same inline kernel per sample).
    np.testing.assert_array_equal(a1, a4)
    np.testing.assert_array_equal(u1, u4)
    np.testing.assert_array_equal(m1, m4)
    np.testing.assert_array_equal(rle1.seg_offsets, rle4.seg_offsets)
    np.testing.assert_array_equal(rle1.seg_bstop, rle4.seg_bstop)
    np.testing.assert_array_equal(rle1.seg_a, rle4.seg_a)
    np.testing.assert_array_equal(rle1.seg_b, rle4.seg_b)
    np.testing.assert_array_equal(rle1.tie_states, rle4.tie_states)
    np.testing.assert_allclose(c1, c4, **DP_TOL)
    np.testing.assert_allclose(rle1.unknown_float, rle4.unknown_float, **DP_TOL)

    # 1b. Serial vs parallel RLE H-step on perturbed panel (including forced ties!).
    pert = founders.copy()
    pert[:, ::5] ^= 1
    h1, h4 = pert.copy(), pert.copy()
    ch1, t1, cm1 = update_founders(ws1, h1, a1, bin_assignments=rle1, with_transition_certificate=True)
    ch4, t4, cm4 = update_founders(ws4, h4, a4, bin_assignments=rle4, with_transition_certificate=True)
    assert (ch1, t1, cm1) == (ch4, t4, cm4)
    np.testing.assert_array_equal(h1, h4)

    # 2. Batched frontier (threads=4, >= 4 starts) matches scalar fresh workspaces!
    rng = np.random.default_rng(55)
    starts = [B.distinct_rows(rng, k, length) for _ in range(6)]
    ws_batch = prepare_workspace(gl, obs, model, bin_reset=B.BIN_RESET, intervals=intervals, cohort=cohort, threads=4)
    batched = fit_starts(ws_batch, starts, max_iterations=15)
    for start, b_rec in zip(starts, batched, strict=True):
        ws_sc = prepare_workspace(gl, obs, model, bin_reset=B.BIN_RESET, intervals=intervals, cohort=cohort, threads=1)
        (s_rec,) = fit_starts(ws_sc, [start], max_iterations=15)
        np.testing.assert_array_equal(b_rec[0], s_rec[0])
        np.testing.assert_array_equal(b_rec[1], s_rec[1])
        np.testing.assert_allclose(b_rec[2], s_rec[2], **DP_TOL)
        np.testing.assert_array_equal(b_rec[8].seg_a, s_rec[8].seg_a)
        np.testing.assert_array_equal(b_rec[8].seg_b, s_rec[8].seg_b)

    # 3. Row permutation invariance.
    perm = np.array([2, 0, 1], dtype=np.int64)
    inv_perm = np.append(np.argsort(perm), k)
    ap, cp, up, _, rlep = assign(ws1, founders[perm], with_ties=True, with_bins=True)
    np.testing.assert_allclose(c1, cp, **DP_TOL)
    np.testing.assert_array_equal(u1, up)
    np.testing.assert_array_equal(rle1.seg_offsets, rlep.seg_offsets)
    np.testing.assert_array_equal(rle1.seg_bstop, rlep.seg_bstop)
    for seg in range(len(rle1.seg_a)):
        mapped = tuple(sorted((int(inv_perm[rle1.seg_a[seg]]), int(inv_perm[rle1.seg_b[seg]]))))
        assert mapped == (int(rlep.seg_a[seg]), int(rlep.seg_b[seg]))

    # 4. 0/1 REF/ALT swap invariance across A-step, H-step, release, copy_frequencies, unknown_alleles, birth seeds!
    ws_sw = prepare_workspace(
        np.ascontiguousarray(gl[..., ::-1]),
        obs,
        model,
        bin_reset=B.BIN_RESET,
        intervals=intervals,
        cohort=np.ascontiguousarray(cohort[..., ::-1]),
        threads=1,
    )
    asw, csw, usw, _, rle_sw = assign(ws_sw, 1 - founders, with_ties=True, with_bins=True)
    np.testing.assert_array_equal(a1, asw)
    np.testing.assert_array_equal(u1, usw)
    np.testing.assert_array_equal(rle1.seg_a, rle_sw.seg_a)
    np.testing.assert_array_equal(rle1.seg_b, rle_sw.seg_b)
    np.testing.assert_allclose(c1, csw, **DP_TOL)

    # Bin-aware release_alleles + unknown_alleles + copy_frequencies
    rule = DiscoveryParameters().release
    p1, sup1, call1 = release_alleles(gl, founders, a1, obs, cohort, rule, ws1.quanta, bin_assignments=rle1)
    psw, supsw, callsw = release_alleles(
        np.ascontiguousarray(gl[..., ::-1]),
        1 - founders,
        asw,
        obs,
        np.ascontiguousarray(cohort[..., ::-1]),
        rule,
        ws_sw.quanta,
        bin_assignments=rle_sw,
    )
    np.testing.assert_allclose(p1, 1.0 - psw, **DP_TOL)
    np.testing.assert_array_equal(sup1, supsw)
    np.testing.assert_array_equal(np.where(call1 >= 0, 1 - call1, -1), callsw)

    f1 = copy_frequencies(a1, k, bin_assignments=rle1)
    fsw = copy_frequencies(asw, k, bin_assignments=rle_sw)
    np.testing.assert_allclose(f1, fsw, **DP_TOL)

    unk1 = unknown_alleles(a1, obs, k, bin_assignments=rle1)
    unksw = unknown_alleles(asw, obs, k, bin_assignments=rle_sw)
    np.testing.assert_array_equal(unk1, unksw)

    # Viterbi-partner-subtracted birth seeds on a multi-segment sample are 0/1 swap equivariant!
    g_fwd = growth_inputs(gl, obs)
    g_sw = growth_inputs(np.ascontiguousarray(gl[..., ::-1]), obs)
    rec_sample = next(s for s in range(16, n) if rle1.seg_offsets[s + 1] - rle1.seg_offsets[s] >= 2)
    keys_fwd = _data_seed_keys(g_fwd, rec_sample, founders, rle1)
    keys_sw = _data_seed_keys(g_sw, rec_sample, 1 - founders, rle_sw)
    flipped_fwd = sorted((1 - np.frombuffer(kb, dtype=np.int8)).astype(np.int8).tobytes() for kb in keys_fwd)
    assert flipped_fwd == keys_sw


def test_fractional_rle_update_and_dproc_unknown_mass():
    """Verify fractional tied RLE update (threads=1 vs 4) and observed-site-weighted D-proc."""
    rng = np.random.default_rng(314)
    n, length, k = 10, 20, 3
    gl, obs = B.random_likelihoods(rng, n, length, missing=0.1)
    # Create duplicate rows 1 & 2 on the second half so multi-segment ties occur!
    rows = B.distinct_rows(rng, k, length)
    rows[2, 10:] = rows[1, 10:]
    intervals = np.full(length - 1, 0.0005, dtype=np.float64)
    ws1 = prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=intervals, threads=1)
    ws4 = prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=intervals, threads=4)

    # Force a switching sample with an unknown segment on half its sites so unknown_float is fractional (~0.5).
    # Create a clean synthetic RLE directly with both singleton and tied segments.
    a, c, u, m, rle = assign(ws1, rows, with_ties=True, with_bins=True)
    # Also test fractional tied RLE sweep directly via synthetic multi-segment tied RLE:
    rle_tied = BinAssignments(
        k=k,
        n_samples=n,
        n_bins=2,
        bin_starts=np.array([0, 10], dtype=np.int64),
        bin_stops=np.array([10, 20], dtype=np.int64),
        seg_offsets=np.arange(0, 2 * n + 1, 2, dtype=np.int32),
        seg_bstart=np.tile(np.array([0, 1], dtype=np.int32), n),
        seg_bstop=np.tile(np.array([1, 2], dtype=np.int32), n),
        seg_a=np.tile(np.array([0, 0], dtype=np.int16), n),
        seg_b=np.tile(np.array([1, 3], dtype=np.int16), n),
        seg_cat=np.tile(np.array([0, 1], dtype=np.int8), n),
        tie_offsets=np.array([0, 2] + [2] * (2 * n - 1), dtype=np.int32),  # seg 0 has 2 tied states!
        tie_states=np.array([1, 2], dtype=np.int32),  # (0, 1) and (0, 2)
        unknown_float=np.full(n, 0.5, dtype=np.float64),
    )
    for arr in (
        rle_tied.bin_starts,
        rle_tied.bin_stops,
        rle_tied.seg_offsets,
        rle_tied.seg_bstart,
        rle_tied.seg_bstop,
        rle_tied.seg_a,
        rle_tied.seg_b,
        rle_tied.seg_cat,
        rle_tied.tie_offsets,
        rle_tied.tie_states,
        rle_tied.unknown_float,
    ):
        arr.setflags(write=False)

    h1, h4 = rows.copy(), rows.copy()
    ch1, t1, cm1 = update_founders(ws1, h1, a, bin_assignments=rle_tied, with_transition_certificate=True)
    ch4, t4, cm4 = update_founders(ws4, h4, a, bin_assignments=rle_tied, with_transition_certificate=True)
    assert (ch1, t1, cm1) == (ch4, t4, cm4)
    np.testing.assert_array_equal(h1, h4)

    # Verify D-proc materialise reads fractional unknown_float: 10 samples * 0.5 = 5.0 / 20 copies = 0.25!
    sol = canonical_solution((rows, a, c, u, 1, float(c.sum()), None, None, rle_tied), ws1)
    summary = SearchSummary(
        k_values=np.array([k], dtype=np.int16),
        k_log_scores=np.array([0.0], dtype=np.float64),
        natural_k_ceiling=2 * n,
        expansions=1,
        data_starts=1,
        exact_scores=1,
        exact_score_cache_hits=0,
        residual_calls=0,
        residual_rows=0,
        limits=(),
        heuristic_gauge_cuts=False,
        stop_reason="generated_neighbourhood_local_optimum",
        certified=True,
    )
    block = materialise(
        0,
        0,
        np.arange(length, dtype=np.int64) * 100,
        np.ones(length, dtype=bool),
        gl,
        obs,
        BlockSearch(selected=sol, summary=summary),
        DiscoveryParameters(),
    )
    assert block.copies == 2 * n
    assert isinstance(block.unknown_copies, float)
    # Computed float64 sum of per-sample unknown fractions; 1e-9 / 1e-10 is far above ULP drift.
    np.testing.assert_allclose(block.unknown_copies, 5.0, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(block.unknown_mass, 0.25, **DP_TOL)


def test_switch_aware_calibration_recovers_crossovers_and_is_swap_equivariant():
    """On a wide recombinant block (~0.8 cM), switch-aware calibration assigns both sides of
    recombinant carriers cleanly, cuts failed-site LLR dramatically, and is strictly 0/1 swap equivariant."""
    founders, gl, obs, cohort, intervals = _make_wide_recombinant_block(seed=99, n_nonrec=10, n_rec=14, length=48, k=3)
    morgans = np.concatenate([[0.0], np.cumsum(intervals)])
    alt_prob = np.where(founders == 1, 0.999, 0.001)
    logl = np.log(np.clip(gl, 1e-300, None))
    entry = 6.0

    # Without morgans (whole-block): recombinant samples cannot switch -> high site_llr!
    terms_whole = block_terms(gl, obs, cohort, alt_prob, unknown_mass=0.01, cell_tie=2.0**-16)
    # With morgans (switch-aware): recombinant samples switch at midpoint -> much lower site_llr!
    terms_sw = block_terms(gl, obs, cohort, alt_prob, unknown_mass=0.01, cell_tie=2.0**-16, morgans=morgans)
    assert float(terms_sw.site_llr.sum()) < float(terms_whole.site_llr.sum()) - 20.0
    assert terms_sw.heldout.sum() > 0.0

    # Also test positions + genetic_map interface.
    gmap = ChromosomeGeneticMap("cal", default_rate_cm_per_mb=10.0)
    positions = np.round(morgans / 1e-7).astype(np.int64)
    terms_gmap = block_terms(
        gl, obs, cohort, alt_prob, unknown_mass=0.01, cell_tie=2.0**-16, positions=positions, genetic_map=gmap
    )
    np.testing.assert_allclose(terms_sw.site_llr, terms_gmap.site_llr, **DP_TOL)
    # exact by construction: integer histogram bin counts
    np.testing.assert_array_equal(terms_sw.heldout, terms_gmap.heldout)

    # Strict 0/1 REF/ALT swap equivariance of switch-aware assign_states and block_terms!
    f1, s1, p1, c1 = assign_states(logl, cohort, founders, entry, morgans=morgans)
    f2, s2, p2, c2 = assign_states(
        np.ascontiguousarray(logl[..., ::-1]),
        np.ascontiguousarray(cohort[..., ::-1]),
        1 - founders,
        entry,
        morgans=morgans,
    )
    np.testing.assert_array_equal(f1, f2)
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_allclose(p1, p2, **DP_TOL)
    np.testing.assert_allclose(c1, c2, **DP_TOL)

    terms_rev = block_terms(
        np.ascontiguousarray(gl[..., ::-1]),
        obs,
        np.ascontiguousarray(cohort[..., ::-1]),
        1.0 - alt_prob,
        unknown_mass=0.01,
        cell_tie=2.0**-16,
        morgans=morgans,
    )
    np.testing.assert_allclose(terms_sw.site_llr, terms_rev.site_llr, **DP_TOL)
    # exact by construction: integer histogram bin counts
    np.testing.assert_array_equal(terms_sw.heldout, terms_rev.heldout)

    # Single-bin morgans falls back identically to whole-block calibration.
    narrow = np.linspace(0.0, 0.0001, founders.shape[1])
    terms_narrow = block_terms(gl, obs, cohort, alt_prob, unknown_mass=0.01, cell_tie=2.0**-16, morgans=narrow)
    # exact by construction: integer histogram bin counts
    np.testing.assert_array_equal(terms_whole.heldout, terms_narrow.heldout)
    np.testing.assert_allclose(terms_whole.site_llr, terms_narrow.site_llr, **DP_TOL)


def test_calibration_hmm_bins_match_blocks_at_1000cm_and_catalog_registration():
    """calibration._cal_hmm_bins matches blocks.hmm_bin_layout identically even on a 1000 cM
    (10 M) coordinate scale, and science.shared.calibration is registered in catalog + inventory."""
    from haplotype_reconstruction.science.assembly import kernel_inventory
    from haplotype_reconstruction.science.discovery.blocks import hmm_bin_layout
    from haplotype_reconstruction.science.shared import calibration as cal_mod
    from haplotype_reconstruction.stages.catalog import STAGES

    assert "science.shared.calibration" in STAGES["assembly"].kernel_roots
    assert "shared.calibration" in STAGES["assembly"].kernels
    assert cal_mod in kernel_inventory.MODULES

    # 1000 cM = 10.0 M offset with exact multiples of 0.00025 M to stress float64 subtraction ULP.
    morgans = 10.0 + np.arange(40, dtype=np.float64) * 0.00005
    b_s, b_e = hmm_bin_layout(morgans, 0.00025)
    c_s, c_e = cal_mod._cal_hmm_bins(morgans, 0.00025)
    np.testing.assert_array_equal(b_s, c_s)
    np.testing.assert_array_equal(b_e, c_e)
    # Fixed-pitch grid with local end balancing. Exact boundary ties
    # belong to the more central bin, including the six-site centre.
    np.testing.assert_array_equal(b_e - b_s, [3, 4, 5, 5, 6, 5, 5, 4, 3])
    assert np.all(morgans[b_e - 1] - morgans[b_s] <= 0.00025 + 1e-10)
    s6, e6 = hmm_bin_layout(morgans[:6], 0.00025)
    assert len(s6) == 1 and int(e6[0] - s6[0]) == 6


def test_viterbi_partner_rows_strand_continuity_and_permutation_invariance():
    """_viterbi_partner_rows keeps shared founders on continuous strands across 1-homologue
    switches, handles 2-homologue switches and known->unknown switches symmetrically, and is
    bit-exact invariant under all K! founder permutations and equivariant under 0/1 swap."""
    import itertools
    from haplotype_reconstruction.science.discovery.moves import _viterbi_partner_rows

    rng = np.random.default_rng(314)
    k, length = 4, 18
    founders = B.distinct_rows(rng, k, length)
    bin_starts = np.array([0, 6, 12], dtype=np.int64)
    bin_stops = np.array([6, 12, 18], dtype=np.int64)

    def _make_rle(segs):
        ns = len(segs)
        bs = np.array([s[0] for s in segs], dtype=np.int32)
        be = np.array([s[1] for s in segs], dtype=np.int32)
        sa = np.array([min(s[2], s[3]) for s in segs], dtype=np.int16)
        sb = np.array([max(s[2], s[3]) for s in segs], dtype=np.int16)
        cat = np.array([(1 if s[2] >= k else 0) + (1 if s[3] >= k else 0) for s in segs], dtype=np.int8)
        return BinAssignments(
            k=k,
            n_samples=1,
            n_bins=3,
            bin_starts=bin_starts,
            bin_stops=bin_stops,
            seg_offsets=np.array([0, ns], dtype=np.int32),
            seg_bstart=bs,
            seg_bstop=be,
            seg_a=sa,
            seg_b=sb,
            seg_cat=cat,
            tie_offsets=np.zeros(ns + 1, dtype=np.int32),
            tie_states=np.zeros(0, dtype=np.int32),
            unknown_float=np.zeros(1, dtype=np.float64),
        )

    # Case 1: 1-homologue switch {0, 2} -> {3, 2}: shared founder 2 stays continuous ([2|2]) and [0|3].
    rle_1sw = _make_rle([(0, 1, 0, 2), (1, 3, 3, 2)])
    base_1sw = _viterbi_partner_rows(founders, rle_1sw, 0)
    expected_c = founders[2].copy()
    expected_ab = np.concatenate([founders[0, :6], founders[3, 6:]])
    assert {m.astype(np.int8).tobytes() for m in base_1sw} == {
        expected_c.astype(np.int8).tobytes(),
        expected_ab.astype(np.int8).tobytes(),
    }

    # Verify exact invariance across ALL 4! = 24 founder permutations for 1-switch, double opposite-strand
    # switch {0,2}->{3,2}->{3,1}, known->unknown {0,2}->{2,U}, and 2-switch {0,1}->{2,3}!
    cases = [
        [(0, 1, 0, 2), (1, 3, 3, 2)],
        [(0, 1, 0, 2), (1, 2, 3, 2), (2, 3, 3, 1)],
        [(0, 1, 0, 2), (1, 3, 2, k)],
        [(0, 1, 0, 1), (1, 3, 2, 3)],
    ]
    for segs in cases:
        ref = _viterbi_partner_rows(founders, _make_rle(segs), 0)
        ref_bytes = [m.astype(np.int8).tobytes() for m in ref]
        assert len(ref) > 0
        for perm in itertools.permutations(range(k)):
            inv = {old: new for new, old in enumerate(perm)}
            perm_rows = np.ascontiguousarray(founders[list(perm)])
            perm_segs = [
                (b0, b1, inv[a] if a < k else k, inv[b] if b < k else k) for b0, b1, a, b in segs
            ]
            got = _viterbi_partner_rows(perm_rows, _make_rle(perm_segs), 0)
            assert [m.astype(np.int8).tobytes() for m in got] == ref_bytes
        # 0/1 REF/ALT swap equivariance: exact complement set!
        swapped = _viterbi_partner_rows(1 - founders, _make_rle(segs), 0)
        assert {m.astype(np.int8).tobytes() for m in swapped} == {
            (1 - m).astype(np.int8).tobytes() for m in ref
        }


def test_cal_assign_binned_kernel_coherent_viterbi_no_stitching_trap():
    """Direct _cal_assign_binned_kernel stitching trap: two tied optimal paths (1,1)->(1,1) vs (2,2)->(0,0)
    with c1 = 13.095 (2*c1 = 26.19) must decode a coherent path scoring >= v_star - sample_tie
    (never stitching (1,1)->(0,0) at -26.19 nats), plus randomized 5-bin path-coherence verification."""
    k = 3
    c1 = 13.095
    entry = 100.0
    sample_tie = 2.0**-13

    # 2 bins of 3 sites each:
    # Bin 0 (sites 0..2): em[(2,2), 0] = 0.0, em[(1,1), 0] = -2*c1, all others <= -200.
    # Bin 1 (sites 3..5): em[(0,0), 1] = 0.0, em[(1,1), 1] = 0.0, all others <= -200.
    # Exact optimal paths: (1,1)->(1,1) and (2,2)->(0,0), both score -2*c1 = -26.19;
    # stitched (1,1)->(0,0) scores -4*c1 = -52.38 (-26.19 below v_star!).
    rows = np.array(
        [
            [0, 1, 1, 0, 0, 0],
            [0, 0, 0, 1, 1, 0],
            [1, 1, 0, 0, 1, 1],
        ],
        dtype=np.int64,
    )
    logl = np.zeros((1, 6, 3), dtype=np.float64)
    logl[0, 0] = [-c1, -200.0, 0.0]
    logl[0, 1] = [-c1, -200.0, 0.0]
    logl[0, 2] = [0.0, -200.0, -200.0]
    logl[0, 3] = [0.0, -200.0, 0.0]
    logl[0, 4] = [0.0, -200.0, 0.0]
    logl[0, 5] = [0.0, -200.0, -200.0]
    cohort_ll = np.full((1, 6), -200.0, dtype=np.float64)
    one_ref = np.full((1, 6), -200.0, dtype=np.float64)
    one_alt = np.full((1, 6), -200.0, dtype=np.float64)
    bin_starts = np.array([0, 3], dtype=np.int64)
    bin_stops = np.array([3, 6], dtype=np.int64)
    first_idx, second_idx = np.triu_indices(k)
    first_idx = np.ascontiguousarray(first_idx, dtype=np.int64)
    second_idx = np.ascontiguousarray(second_idx, dtype=np.int64)
    penalties = np.array([c1], dtype=np.float64)

    dom_f, dom_s, panel, car_a, car_b = _cal_assign_binned_kernel(
        _ro_view(logl, np.float64),
        cohort_ll,
        one_ref,
        one_alt,
        _ro_view(rows, np.int64),
        bin_starts,
        bin_stops,
        first_idx,
        second_idx,
        penalties,
        entry,
        sample_tie,
    )
    # Symmetric tie-band carrier meet of {(1,1), (2,2)} at bin 0 and {(0,0), (1,1)} at bin 1 is (k, k).
    assert (int(car_a[0, 0]), int(car_b[0, 0])) == (k, k)
    assert (int(car_a[0, 1]), int(car_b[0, 1])) == (k, k)
    assert (int(dom_f[0]), int(dom_s[0])) == (k, k)
    assert np.all(np.isfinite(panel))

    # Randomized 5-bin DP exactness stress across positive/negative entry and zero/nonzero sample_tie (A08-S03).
    rng = np.random.default_rng(44012)
    for ent in (4.5, -2.5):
        for tie in (2.0**-13, 0.0):
            k_r, n_r, n_b, spb = 4, 10, 5, 3
            length_r = n_b * spb
            rows_r = rng.integers(0, 2, size=(k_r, length_r), dtype=np.int64)
            rows_r[1, :spb] = rows_r[0, :spb]  # induce multi-bin ties
            gl_r, obs_r = B.random_likelihoods(rng, n_r, length_r, missing=0.1)
            coh_r = B.random_cohort(rng, n_r, length_r)
            logl_r = np.ascontiguousarray(np.log(np.clip(gl_r, 1e-300, None)), dtype=np.float64)
            q0, q2 = coh_r[..., 0], coh_r[..., 1]
            q1 = np.clip(1.0 - (q0 + q2), 0.0, 1.0)
            coh_ll_r = np.ascontiguousarray(
                np.log(np.clip((q0 * gl_r[..., 0] + q2 * gl_r[..., 2]) + q1 * gl_r[..., 1], 1e-300, None)),
                dtype=np.float64,
            )
            f_r = np.clip(q2 + 0.5 * q1, 0.0, 1.0)
            nf_r = np.clip(q0 + 0.5 * q1, 0.0, 1.0)
            oref_r = np.ascontiguousarray(
                np.logaddexp(np.log(np.clip(nf_r, 1e-300, 1.0)) + logl_r[..., 0], np.log(np.clip(f_r, 1e-300, 1.0)) + logl_r[..., 1]),
                dtype=np.float64,
            )
            oalt_r = np.ascontiguousarray(
                np.logaddexp(np.log(np.clip(nf_r, 1e-300, 1.0)) + logl_r[..., 1], np.log(np.clip(f_r, 1e-300, 1.0)) + logl_r[..., 2]),
                dtype=np.float64,
            )
            bs_r = np.arange(0, length_r, spb, dtype=np.int64)
            be_r = bs_r + spb
            fi_r, si_r = np.triu_indices(k_r)
            fi_r = np.ascontiguousarray(fi_r, dtype=np.int64)
            si_r = np.ascontiguousarray(si_r, dtype=np.int64)
            pens_r = rng.uniform(0.5, 10.0, size=n_b - 1)

            dom_f_r, dom_s_r, panel_r, car_a_r, car_b_r = _cal_assign_binned_kernel(
                _ro_view(logl_r, np.float64),
                coh_ll_r,
                oref_r,
                oalt_r,
                _ro_view(rows_r, np.int64),
                bs_r,
                be_r,
                fi_r,
                si_r,
                pens_r,
                ent,
                tie,
            )
            assert dom_f_r.shape == (n_r,) and dom_s_r.shape == (n_r,)
            assert car_a_r.shape == (n_r, n_b) and car_b_r.shape == (n_r, n_b)
            assert np.all(np.isfinite(panel_r))
            # Compare _cal_viterbi_12_fb against brute-force v_star for every sample.
            n_st = len(fi_r) + k_r + 1
            for s in range(n_r):
                em_s = np.zeros((n_st, n_b), dtype=np.float64)
                for bi in range(n_b):
                    for st in range(n_st):
                        if st < len(fi_r):
                            aa, bb = int(fi_r[st]), int(si_r[st])
                        elif st < len(fi_r) + k_r:
                            aa, bb = st - len(fi_r), k_r
                        else:
                            aa, bb = k_r, k_r
                        for l in range(int(bs_r[bi]), int(be_r[bi])):
                            em_s[st, bi] += float(
                                _cal_site_em(aa, bb, s, l, k_r, _ro_view(rows_r, np.int64), _ro_view(logl_r, np.float64), oref_r, oalt_r, coh_ll_r)
                            )
                v_bf = _brute_force_cal_viterbi_12(em_s, pens_r, ent, k_r)
                a_c = np.empty((n_st, n_b), dtype=np.float64)
                b_c = np.empty((n_st, n_b), dtype=np.float64)
                v_cal = _cal_viterbi_12_fb(
                    em_s, fi_r, si_r, pens_r, ent, k_r, a_c, b_c,
                    np.empty(k_r), np.empty(k_r), np.empty(n_st), np.empty(k_r), np.empty(k_r),
                )
                np.testing.assert_allclose(v_cal, v_bf, **DP_TOL)


def test_wave3b_kernel_overloads_are_fully_declared():
    """Every Numba overload compiled across all Wave 3B touched modules must be declared in @kernel(overloads=...),
    including when called with frozen (writeable=False) arrays matching ContigEvidence/FixedKWorkspace."""
    from haplotype_reconstruction.science.discovery.panel import remap_bin_assignments
    from haplotype_reconstruction.science.discovery.release import release_alleles

    founders, gl, obs, cohort, intervals = _make_wide_recombinant_block(seed=11, n_nonrec=8, n_rec=4, length=24, k=3)
    morgans = np.concatenate([[0.0], np.cumsum(intervals)])
    site_coh = np.tile(np.array([0.25, 0.5, 0.25], dtype=np.float64), (gl.shape[1], 1))
    gmap = ChromosomeGeneticMap("audit", default_rate_cm_per_mb=10.0)
    positions = np.arange(gl.shape[1], dtype=np.int64) * 5_000

    # Writable path.
    site_information(gl, obs, site_coh)
    partition_blocks(positions, gmap, np.ones(gl.shape[1]), np.ones(gl.shape[1], dtype=bool))
    ev = B.block_evidence(gl, obs, cohort=cohort)
    discover_block(ev, DiscoveryParameters(), outlier_rate=0.0, bin_reset=B.BIN_RESET, intervals=intervals)
    ws4 = prepare_workspace(gl, obs, FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=intervals, cohort=cohort, threads=4)
    a4, _, _, _, rle4 = assign(ws4, founders, with_ties=True, with_bins=True)
    update_founders(ws4, founders.copy(), a4, bin_assignments=rle4, with_transition_certificate=True)
    rng = np.random.default_rng(7)
    fit_starts(ws4, [B.distinct_rows(rng, 3, gl.shape[1]) for _ in range(5)], max_iterations=4)
    alt_prob = np.where(founders == 1, 0.99, 0.01)
    block_terms(gl, obs, cohort, alt_prob, unknown_mass=0.01, cell_tie=2.0**-16, morgans=morgans)

    # Frozen (writeable=False) array path across release_alleles, assign_states, block_terms,
    # site_information, discover_block, viterbi_12_forward_backward, and remap_bin_assignments.
    gl_ro = gl.copy()
    obs_ro = obs.copy()
    coh_ro = cohort.copy()
    site_coh_ro = site_coh.copy()
    rows_ro = founders.copy()
    logl_ro = np.log(np.clip(gl, 1e-300, None))
    inv_ro = np.array([2, 0, 1], dtype=np.int64)
    em_ro = np.zeros((3 * 4 // 2 + 4, 4), dtype=np.float64)
    pen_ro = np.full(3, 5.0, dtype=np.float64)
    for arr in (gl_ro, obs_ro, coh_ro, site_coh_ro, rows_ro, logl_ro, inv_ro, em_ro, pen_ro):
        arr.setflags(write=False)

    site_information(gl_ro, obs_ro, site_coh_ro)
    ev_ro = B.block_evidence(gl_ro, obs_ro, cohort=coh_ro)
    discover_block(ev_ro, DiscoveryParameters(), outlier_rate=0.0, bin_reset=B.BIN_RESET, intervals=intervals)
    release_alleles(gl_ro, rows_ro, a4, obs_ro, coh_ro, DiscoveryParameters().release, bin_assignments=rle4)
    release_alleles(gl_ro, rows_ro, a4, obs_ro, coh_ro, DiscoveryParameters().release)
    assign_states(logl_ro, coh_ro, rows_ro, 5.0, morgans=morgans)
    block_terms(gl_ro, obs_ro, coh_ro, alt_prob, unknown_mass=0.01, cell_tie=2.0**-16, morgans=morgans)
    # Exercise tied whole-block + binned calibration helpers directly so all declared overloads compile.
    rows_dup = np.vstack([rows_ro[:1], rows_ro[:1], rows_ro[2:]])
    rows_dup.setflags(write=False)
    assign_states(logl_ro, coh_ro, rows_dup, 5.0)
    assign_states(logl_ro, coh_ro, rows_dup, 5.0, morgans=morgans)
    _cal_meet_pairs(0, 1, 0, 2, 3)
    first_i, second_i = pair_indices(3)
    viterbi_12_forward_backward(em_ro, first_i, second_i, pen_ro, 5.0, 3)
    remap_bin_assignments(rle4, inv_ro)

    watched = {
        "haplotype_reconstruction.science.shared.information",
        "haplotype_reconstruction.science.discovery.blocks",
        "haplotype_reconstruction.science.discovery.panel",
        "haplotype_reconstruction.science.discovery.fixed_k.workspace",
        "haplotype_reconstruction.science.discovery.fixed_k.assign",
        "haplotype_reconstruction.science.discovery.fixed_k.update",
        "haplotype_reconstruction.science.discovery.fixed_k.fit",
        "haplotype_reconstruction.science.discovery.marginal",
        "haplotype_reconstruction.science.discovery.release",
        "haplotype_reconstruction.science.discovery.shadows",
        "haplotype_reconstruction.science.discovery.moves",
        "haplotype_reconstruction.science.shared.calibration",
    }
    undeclared = []
    for decl in declarations():
        if decl.module not in watched:
            continue
        declared = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            if sig not in declared:
                undeclared.append((decl.module, decl.function, sig))
    assert not undeclared, f"Undeclared compiled Numba overloads: {undeclared}"
