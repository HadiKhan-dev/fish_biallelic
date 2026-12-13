"""Wave 1D1 numerical & concurrency safety regressions for selection and assembly.

Covers B-044, B-046, B-053, B-057, B-149, B-158, B-159, B-166, B-167, B-170, B-171, B-178, B-179.
"""

from __future__ import annotations

import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.errors import InvariantError, SettingsError
from haplotype_reconstruction.science.assembly.alleles import cavity, site_posterior as sp
from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.evidence import AssemblyEvidence
from haplotype_reconstruction.science.assembly.hierarchy.batches import symmetric_ranges
from haplotype_reconstruction.science.assembly.join import count_step
from haplotype_reconstruction.science.assembly.parameters import AssemblyParameters, LinkerParameters
from haplotype_reconstruction.science.assembly.refinement import count as ref_count
from haplotype_reconstruction.science.assembly.refinement.acceptance import TOL
from haplotype_reconstruction.science.assembly.refinement.polish_cache import (
    PolishShare,
    PolishStores,
    SharedGains,
    digest,
)
from haplotype_reconstruction.science.evidence.compact import encode_likelihoods
from haplotype_reconstruction.science.selection import context_refit, search as sel_search
from haplotype_reconstruction.stages.assembly.team import RefinementTeam



# ---------------------------------------------------------------------------
# B-149: selection/search.py merge_bounds memo key includes canonical merges
# ---------------------------------------------------------------------------


def test_b149_merge_bounds_key_distinguishes_consensus_flip_and_length_change():
    panel = np.array([[0, 0, 1, 1], [0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.int64)
    freq = np.array([0.4, 0.35, 0.25], dtype=np.float64)
    c01_a = np.array([0, 0, 0, 1], dtype=np.int64)
    c01_b = np.array([0, 1, 0, 1], dtype=np.int64)  # 1-ULP consensus flip at site 1
    p_a = np.array([[0, 0, 0, 1], [1, 1, 0, 0]], dtype=np.int64)
    p_b = np.array([[0, 1, 0, 1], [1, 1, 0, 0]], dtype=np.int64)
    q = np.array([0.75, 0.25], dtype=np.float64)

    merges_a = [(p_a, q, (0, 1, c01_a)), (p_b, q, (0, 2, c01_b))]
    merges_b = [(p_b, q, (0, 1, c01_b)), (p_b, q, (0, 2, c01_b))]
    merges_short = [(p_a, q, (0, 1, c01_a))]

    key_a = sel_search._merge_bounds_key(panel, freq, merges_a)
    key_a_again = sel_search._merge_bounds_key(panel.copy(), freq.copy(), merges_a)
    key_b = sel_search._merge_bounds_key(panel, freq, merges_b)
    key_short = sel_search._merge_bounds_key(panel, freq, merges_short)

    assert isinstance(key_a, bytes) and len(key_a) == 20
    assert key_a == key_a_again
    assert key_a != key_b
    assert key_a != key_short
    assert key_b != key_short


def test_b149_search_panel_does_not_crash_when_1ulp_posterior_flips_merge_count(monkeypatch):
    from haplotype_reconstruction.science.selection.parameters import PathSearchParameters
    from tests.methods.selection import _builders as SB

    rng = np.random.default_rng(149)
    sim = SB.simulate_block(rng, n=12, length=12, k=3)
    prepared = SB.prepared(sim["gl"], sim["observed"], SB.intervals(rng, 12))
    cfg = PathSearchParameters()
    start = sim["founders"].copy()
    bank = np.vstack([start, 1 - start])

    memo = sel_search.LikelihoodMemo()
    first = sel_search.search_panel(start, bank, prepared, cfg, memo=memo, reverse=False)
    assert first.fit.panel.shape[1] == 12

    orig_proposals = sel_search.proposals

    def flipped_proposals(fit, b, ties=None, census_key=None, *, reverse, census_sink=None):
        emitted_merge = False
        for item in orig_proposals(fit, b, ties, census_key, reverse=reverse, census_sink=census_sink):
            if item[0] == "merge":
                if not emitted_merge:
                    emitted_merge = True
                    continue  # drop one merge (simulating 1-ULP consensus deduplication flip)
            yield item

    monkeypatch.setattr(sel_search, "proposals", flipped_proposals)
    # Without B-149, memo.bounds hit on (fit.panel, fit.frequencies) returned old len(bounds) != len(merges)
    # and crashed zip(bounds, merges, strict=True).
    second = sel_search.search_panel(start, bank, prepared, cfg, memo=memo, reverse=False)
    assert second.fit.panel.shape[1] == 12


# ---------------------------------------------------------------------------
# B-044: site_posterior.py K > 10 polynomial-cancellation guard
# ---------------------------------------------------------------------------


def _exact_feedback_brute(gl, weights, cohort):
    n, s, _ = weights.shape
    k = s - 1
    codes = (np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1
    log_joint = np.zeros(1 << k, dtype=np.float64)
    for sample in range(n):
        e = gl[sample] / gl[sample].sum()
        w = weights[sample]
        q0, q2 = float(cohort[sample, 0]), float(cohort[sample, 1])
        q1 = max(0.0, 1.0 - q0 - q2)
        q_bg = q2 + 0.5 * q1
        val = np.full(1 << k, w[k, k] * (q0 * e[0] + q1 * e[1] + q2 * e[2]), dtype=np.float64)
        for i in range(k):
            bi = codes[:, i]
            mass_bg = w[i, k] + w[k, i]
            val += mass_bg * ((1.0 - q_bg) * e[bi] + q_bg * e[bi + 1])
            val += w[i, i] * e[2 * bi]
            for j in range(i + 1, k):
                val += (w[i, j] + w[j, i]) * e[bi + codes[:, j]]
        log_joint += np.log(np.maximum(val, sp.TINY_LIKELIHOOD))
    p = np.exp(log_joint - log_joint.max())
    p /= p.sum()
    return p @ codes, log_joint


def test_b044_site_release_marginals_k12_zero_and_tiny_likelihoods_no_cancellation():
    rng = np.random.default_rng(4401)
    k = 12
    truth = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1], dtype=np.int64)
    # Build samples with near-zero / exact-zero likelihoods and multi-pair weights that cancel in Q_n(b).
    n_hom = k * 3
    n_mix = 8
    n = n_hom + n_mix
    gl = np.zeros((n, 3), dtype=np.float64)
    weights = np.zeros((n, k + 1, k + 1), dtype=np.float64)
    cohort = np.full((n, 2), 0.25, dtype=np.float64)

    idx = 0
    for f in range(k):
        for _ in range(3):
            # Strong homozygous carrier of founder f, tiny non-zero/zero alt likelihoods
            weights[idx, f, f] = 1.0 - 1e-3
            other = (f + 1) % k
            weights[idx, f, other] = 5e-4
            weights[idx, other, other] = 5e-4
            d = int(2 * truth[f])
            gl[idx] = [1e-18, 1e-18, 1e-18]
            gl[idx, d] = 1.0
            if idx % 2 == 0:
                gl[idx, 2 - d] = 0.0
            idx += 1

    # Add multi-pair samples with exact [1.0, 0.0, 0.0] where many Dirichlet pairs cancel at all-1s!
    for m in range(n_mix):
        s_idx = n_hom + m
        w_vec = rng.dirichlet(np.ones(k * k)).reshape(k, k)
        weights[s_idx, :k, :k] = w_vec
        # Zero likelihood on dosage 1 and 2 (classic catastrophic cancellation trigger in Q_poly)
        gl[s_idx] = [1.0, 0.0, 0.0] if m % 2 == 0 else [1.0, 1e-18, 0.0]

    q, _, _, _, info, _, _ = sp.site_release_marginals(
        gl, np.ones(n, dtype=np.bool_), weights, cohort, sp.settings()
    )
    ref_q, _ = _exact_feedback_brute(gl, weights, cohort)
    assert info[sp.INFO_METHOD] in (sp.METHOD_CORE_CUBE, sp.METHOD_CORE_BALL)
    assert_allclose(q, ref_q, rtol=1e-9, atol=1e-6)


def test_b044_guarded_kernels_flush_roundoff_cancellation_noise_and_handle_large_core():
    # Exact Q(1,1,...,1) = 0 with Dirichlet weights summing to 1.0 previously produced +2.2e-16
    # -> log = -36.1 instead of log(1e-300) = -690.8 (655-nat error!).
    rng = np.random.default_rng(4402)
    m = 12
    w = rng.dirichlet(np.ones(m * (m - 1) // 2))
    c = float(w.sum())
    u = np.zeros(m, dtype=np.float64)
    v = np.zeros((m, m), dtype=np.float64)
    p_pos = np.zeros((1, m, m, 3), dtype=np.float64)
    pos = 0
    for i in range(m):
        for j in range(i + 1, m):
            wij = float(w[pos])
            pos += 1
            u[i] -= wij
            u[j] -= wij
            v[i, j] += wij
            v[j, i] += wij
            p_pos[0, i, j, 0] = wij
    constants = np.array([c], dtype=np.float64)
    unaries = u[None, :]
    couplings = v[None, :, :]
    c0 = np.zeros(1, dtype=np.float64)
    u_pos = np.zeros((1, m, 2), dtype=np.float64)
    scales = np.array([c], dtype=np.float64)
    use = np.array([True], dtype=np.bool_)
    b = np.ones(m, dtype=np.int64)
    base = np.zeros(1, dtype=np.float64)
    field = np.zeros((1, m), dtype=np.float64)

    sp._local_fields_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, base, field)
    assert base[0] == 0.0  # exact non-negative fallback returns 0.0, never +2.2e-16!

    # _core_cube_guarded on a 3-bit core at all-1s must match log(_TINY), never -36 nats!
    core = np.array([0, 1, 2], dtype=np.int64)
    ll = sp._core_cube_guarded(constants, unaries, couplings, c0, u_pos, p_pos, scales, use, b, core)
    assert_allclose(ll[-1], np.log(sp.TINY_LIKELIHOOD), rtol=1e-9, atol=1e-10)

    # Large-core (core > 10 -> METHOD_CORE_BALL) guarded feedback path with K = 14 founders:
    # ambiguous weak evidence keeps >10 founders in the uncertain core while zero/tiny likelihoods
    # trigger the guarded BP + guarded ascent + guarded Hamming ball path.
    k_big = 14
    n_big = 10
    gl_big = np.zeros((n_big, 3), dtype=np.float64)
    weights_big = np.zeros((n_big, k_big + 1, k_big + 1), dtype=np.float64)
    cohort_big = np.full((n_big, 2), 0.25, dtype=np.float64)
    for s_idx in range(n_big):
        w_vec = rng.dirichlet(np.ones(k_big * k_big)).reshape(k_big, k_big)
        weights_big[s_idx, :k_big, :k_big] = w_vec
        gl_big[s_idx] = [1.0, 1e-18, 0.0] if s_idx % 2 == 0 else [0.0, 1e-18, 1.0]
    q_big, _, _, _, info_big, _, _ = sp.site_release_marginals(
        gl_big, np.ones(n_big, dtype=np.bool_), weights_big, cohort_big, sp.settings()
    )
    assert info_big[sp.INFO_METHOD] == sp.METHOD_CORE_BALL
    assert info_big[sp.INFO_CORE] > sp.MAX_EXACT_BITS
    assert np.all(np.isfinite(q_big))
    assert np.all((q_big >= 0.0) & (q_big <= 1.0))


def test_b044_completion_site_k12_tiny_likelihood_matches_exact():
    k = 12
    pairs = np.asarray([(a, b) for a in range(k) for b in range(a, k)], dtype=np.int64)
    pair_idx = {tuple(p): s for s, p in enumerate(pairs.tolist())}
    truth = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=np.int64)

    rows_ev = []
    rows_w = []
    # 10 certain founders + 2 uncertain founders with tiny/zero likelihoods
    for f in range(10):
        for _ in range(3):
            w = np.zeros(len(pairs), dtype=np.float64)
            w[pair_idx[(f, f)]] = 0.99
            w[pair_idx[(min(f, 10), max(f, 10))]] = 0.01
            e = np.array([1e-20, 1e-20, 1e-20], dtype=np.float64)
            e[int(2 * truth[f])] = 1.0
            rows_ev.append(e)
            rows_w.append(w)
    # One sample putting weight on (10, 11) with [1.0, 1e-18, 0.0] (e1 = 1e-18 lost in f1 - f0!)
    w = np.zeros(len(pairs), dtype=np.float64)
    w[pair_idx[(10, 11)]] = 1.0
    rows_ev.append(np.array([1.0, 1e-18, 0.0], dtype=np.float64))
    rows_w.append(w)

    evidence = np.ascontiguousarray(rows_ev, dtype=np.float64)
    weights = np.ascontiguousarray(rows_w, dtype=np.float64)
    use = np.ones(len(evidence), dtype=np.bool_)
    fixed = np.zeros(k, dtype=np.int8)
    unknown = np.arange(k, dtype=np.int64)
    prior = np.zeros(k, dtype=np.float64)

    b, core, _, _, ll, info, sens = sp.completion_site(
        evidence, use, weights, pairs, fixed, unknown, prior, 1e-3, sp.settings()
    )
    assert b[:10].tolist() == truth[:10].tolist()
    # Exact log-likelihood at (b_10=1, b_11=0) vs (b_10=1, b_11=1) must see log(1e-18) vs log(1e-300), ~649 nats!
    assert info[sp.INFO_METHOD] == sp.METHOD_CORE_CUBE
    p = np.exp(ll - ll.max())
    p /= p.sum()
    q = b.astype(np.float64)
    for t, f in enumerate(core):
        q[f] = p[((np.arange(len(p)) >> t) & 1) == 1].sum()
    # At (10, 11) with [1.0, 1e-18, 0.0]: (0, 0) has likelihood 1.0 >> 1e-18 >> 0, so both 10 & 11 must be 0!
    assert q[10] < 1e-6 and q[11] < 1e-6
    assert sens[10, -1] and sens[11, -1]


# ---------------------------------------------------------------------------
# B-046 & B-171: cavity._carrier_weights_lanes underflow & s<=1, workspace bytes
# ---------------------------------------------------------------------------


def _reference_cavity_log(log_em, intervals_morgans, rate, background_mass, count_band):
    """Exact log-space reference forward-backward HMM matching cavity._carrier_weights_lanes."""
    n, bins, s, _ = log_em.shape
    pi = np.ones(1, dtype=np.float64) if s == 1 else np.full(s, (1.0 - background_mass) / (s - 1))
    if s > 1:
        pi[-1] = background_mass
    log_pi = np.where(pi > 0.0, np.log(np.where(pi > 0.0, pi, 1.0)), -np.inf)
    out = np.empty_like(log_em)
    slots = np.empty((n, bins), dtype=np.int8)
    for sample in range(n):
        pred = np.empty((bins, s, s), dtype=np.float64)
        lx = log_pi[:, None] + log_pi[None, :]
        for b in range(bins):
            if b:
                lx = cavity._redraw_forward_log(lx, log_pi, float(rate * intervals_morgans[b - 1]))
            pred[b] = lx
            le = log_em[sample, b]
            lx = lx + le
            m = np.max(lx)
            lx = lx - (m + np.log(np.sum(np.exp(lx - m)))) if np.isfinite(m) else log_pi[:, None] + log_pi[None, :]
        lb = np.zeros((s, s), dtype=np.float64)
        for b in range(bins - 1, -1, -1):
            lw = pred[b] + lb
            mw = np.max(lw)
            out[sample, b] = np.exp(lw - (mw + np.log(np.sum(np.exp(lw - mw)))))
            lp = lw + log_em[sample, b]
            mp = np.max(lp)
            post = np.exp(lp - (mp + np.log(np.sum(np.exp(lp - mp)))))
            best = float(np.max(post))
            floor = best - count_band * best
            bg = np.array([[(i == s - 1) + (j == s - 1) for j in range(s)] for i in range(s)], dtype=np.int8)
            slots[sample, b] = int(np.min(bg[post >= floor]))
            if b:
                lb = cavity._redraw_backward_log(lb + log_em[sample, b], log_pi, float(rate * intervals_morgans[b - 1]))
                mb = np.max(lb)
                lb = lb - (mb + np.log(np.sum(np.exp(lb - mb))))
    return out, slots


def test_b046_carrier_weights_underflow_on_reachable_state_falls_back_to_logspace():
    # Unreachable background state (background_mass = 0.0) has max emission 0.0, while reachable
    # founder states have emissions -690 and -750: previously linear pass kept ok=True because
    # total > _MIN_NORMAL while exp(-750) silently underflowed to 0.0 and inverted the posterior!
    log_em = np.full((1, 3, 3, 3), -800.0, dtype=np.float64)
    # Bins 0 and 2 strongly prefer (1, 1) over (0, 0) by 80 nats
    log_em[0, 0, 1, 1] = 0.0
    log_em[0, 0, 0, 0] = -80.0
    log_em[0, 2, 1, 1] = 0.0
    log_em[0, 2, 0, 0] = -80.0
    # Bin 1: unreachable background (2, 2) = 0.0; reachable (0, 0) = -690; reachable (1, 1) = -750
    log_em[0, 1, 2, 2] = 0.0
    log_em[0, 1, 0, 0] = -690.0
    log_em[0, 1, 1, 1] = -750.0

    intervals = np.array([0.01, 0.01], dtype=np.float64)
    ref_w, ref_slots = _reference_cavity_log(log_em.copy(), intervals, 2.0, 0.0, 0.01)

    got_w = log_em.copy()
    got_slots = cavity._carrier_weights_lanes(got_w, intervals, 2.0, 0.0, 0.01, 1)
    assert_allclose(got_w, ref_w, rtol=1e-9, atol=1e-10)
    assert_array_equal(got_slots, ref_slots)


def test_b046_realistic_wgs_minus800_wrong_pairs_stay_on_linear_fast_path(monkeypatch):
    # Realistic WGS emissions: true pair at 0.0, wrong pairs at -800.0 nats.
    # Must match exact log-space AND stay on the fast linear path (never falling back to _redraw_forward_log!).
    n, bins, s = 2, 5, 6
    log_em = np.full((n, bins, s, s), -800.0, dtype=np.float64)
    log_em[0, :, 1, 2] = 0.0
    log_em[0, :, 2, 1] = 0.0
    log_em[1, :, 0, 0] = 0.0
    log_em[1, 2:, 0, 3] = 0.0
    intervals = np.full(bins - 1, 0.01, dtype=np.float64)

    ref_w, ref_slots = _reference_cavity_log(log_em.copy(), intervals, 2.0, 0.01, 0.01)
    got_w = log_em.copy()
    got_slots = cavity._carrier_weights_lanes(got_w, intervals, 2.0, 0.01, 0.01, 1)
    assert_allclose(got_w, ref_w, rtol=1e-9, atol=1e-10)
    assert_array_equal(got_slots, ref_slots)

    # Verify the pure-Python body stays strictly on the linear fast path without invoking log-space fallback.
    def fail_log_fallback(*_args, **_kwargs):
        raise AssertionError("realistic -800-nat WGS emissions unexpectedly fell back to log-space!")

    monkeypatch.setattr(cavity, "_redraw_forward_log", fail_log_fallback)
    py_w = log_em.copy()
    py_slots = cavity._carrier_weights_lanes.py_func(py_w, intervals, 2.0, 0.01, 0.01, 1)
    assert_allclose(py_w, ref_w, rtol=1e-9, atol=1e-10)
    assert_array_equal(py_slots, ref_slots)


def test_b046_carrier_weights_s_le_1_does_not_divide_by_zero():
    # s = 1 (0 founders + 1 background state) previously crashed with ZeroDivisionError on s - 1 == 0.
    w1 = np.zeros((2, 3, 1, 1), dtype=np.float64)
    intervals = np.array([0.01, 0.01], dtype=np.float64)
    slots1 = cavity._carrier_weights_lanes(w1, intervals, 2.0, 0.01, 0.01, 1)
    assert_allclose(w1, 1.0, rtol=1e-9, atol=1e-10)
    assert_array_equal(slots1, np.full((2, 3), 2, dtype=np.int8))

    w0 = np.zeros((2, 3, 0, 0), dtype=np.float64)
    slots0 = cavity._carrier_weights_lanes(w0, intervals, 2.0, 0.01, 0.01, 1)
    assert slots0.shape == (2, 3)
    assert_array_equal(slots0, np.zeros((2, 3), dtype=np.int8))


def test_b171_cavity_workspace_bytes_includes_cohort_law_and_b_sub():
    n, l_sites, b_blocks, b_sub, k, threads = 50, 4000, 10, 40, 8, 2
    s = k + 1
    active = min(n, max(1, threads))
    expected_without_cohort = (
        n * l_sites * (3 * 8 + 1)
        + 2 * 8 * n * b_sub * s * s
        + 8 * n * b_sub * (s + 1)
        + 8 * b_sub * s * s * active
        + 3 * 8 * k * l_sites
    )
    got_sub = cavity.cavity_workspace_bytes(n, l_sites, b_sub, k, threads)
    assert got_sub == expected_without_cohort + 16 * n * l_sites
    assert context_refit.refit_task_bytes(n, l_sites, b_blocks, k, threads, cavity_bins=b_sub) == got_sub
    assert context_refit.refit_task_bytes(n, l_sites, b_sub, k, threads) == got_sub
    assert got_sub > context_refit.refit_task_bytes(n, l_sites, b_blocks, k, threads)


# ---------------------------------------------------------------------------
# B-158: criterion._joint_bootstrap canonical lexsort sample-order invariance
# ---------------------------------------------------------------------------


def test_b158_count_decision_and_shadow_family_are_sample_order_invariant():
    rng = np.random.default_rng(158)
    s = 40
    # Construct near-boundary case including exact ties in larger AND ties in (larger, total) broken by sequence!
    total_d = rng.normal(0.05, 0.8, size=s)
    total_d[:6] = 0.25
    seq_q = rng.normal(0.05, 0.8, size=s)
    larger = rng.normal(0.0, 2.0, size=s)
    larger[:4] = 1.5  # exact ties in primary key (larger), with [:4] also tied in total -> broken by sequence!
    smaller = larger - total_d
    shadow = larger - seq_q
    cost = criterion.CountCost(3, 1.0, 0.02)
    cfg = CountRuleParameters(bootstrap_resamples=300, bootstrap_level=0.9)
    key = ("b158", "perm-test")

    base = criterion.decide(larger, smaller, shadow, cost, kind="deletion", config=cfg, seed_key=key)
    fam_base = criterion.ShadowDecisionFamily(larger, smaller, cost, kind="deletion", config=cfg, seed_key=key).decide(
        shadow
    )
    assert_allclose(fam_base.band, base.band, rtol=1e-9, atol=1e-10)
    assert fam_base.ambiguous == base.ambiguous

    for _ in range(10):
        perm = rng.permutation(s)
        permuted = criterion.decide(
            larger[perm], smaller[perm], shadow[perm], cost, kind="deletion", config=cfg, seed_key=key
        )
        fam_perm = criterion.ShadowDecisionFamily(
            larger[perm], smaller[perm], cost, kind="deletion", config=cfg, seed_key=key
        ).decide(shadow[perm])
        assert_allclose(permuted.band, base.band, rtol=1e-9, atol=1e-10)
        assert permuted.ambiguous == base.ambiguous
        assert permuted.accept_larger == base.accept_larger
        assert_allclose(fam_perm.band, base.band, rtol=1e-9, atol=1e-10)
        assert fam_perm.ambiguous == base.ambiguous


def test_b158_deletion_bound_excludes_coupling_permutation_invariance_and_larger_tie_fallback():
    rng = np.random.default_rng(1582)
    s = 8
    options = (2, 3, 2)
    starts = np.r_[0, np.cumsum(options)[:-1]].astype(np.int64)
    sigma = rng.normal(0.0, 1.0, size=(sum(options), s))
    norm = rng.normal(0.0, 0.5, size=s)
    best_per_block = np.stack(
        [sigma[s0 : s0 + o][np.argmax(sigma[s0 : s0 + o].sum(axis=1))] for s0, o in zip(starts, options)]
    )
    score = best_per_block.sum(axis=0) + norm + 5.0 * rng.uniform(0.5, 1.5, size=s)
    cost = criterion.CountCost(3, 1.0, 0.1)
    cfg = CountRuleParameters(bootstrap_resamples=300, bootstrap_level=0.9)
    key = ["b158", "bound-coupling"]

    excluded, bound = criterion.deletion_bound_excludes(
        score, sigma, starts, norm, cost, tolerance=1e-9, config=cfg, seed_key=key
    )
    assert excluded and bound is not None and bound > 0.0

    # Sample-order invariance of deletion_bound_excludes AND exact replicate-wise coupling with decide()
    for _ in range(5):
        perm = rng.permutation(s)
        ex_p, bd_p = criterion.deletion_bound_excludes(
            score[perm], sigma[:, perm], starts, norm[perm], cost, tolerance=1e-9, config=cfg, seed_key=key
        )
        assert ex_p == excluded
        assert_allclose(bd_p, bound, rtol=1e-9, atol=1e-10)

    # Check replicate-wise proof bound against decide() for candidate worst-case panels
    cand0 = sigma[starts[0]] + sigma[starts[1]] + sigma[starts[2]] + norm
    cand1 = sigma[starts[0] + 1] + sigma[starts[1] + 2] + sigma[starts[2] + 1] + norm
    dec = criterion.decide(score, cand0, cand1, cost, kind="deletion", config=cfg, seed_key=key)
    assert dec.accept_larger and not dec.ambiguous
    assert dec.band[0] >= bound - 1e-9

    # Exact tie in primary key `larger` (`score`): deletion_bound_excludes without sample_keys declines (False, None),
    # while distinct candidate-independent sample_keys restores exact coupling and permutation invariance!
    tied_score = score.copy()
    tied_score[1] = tied_score[0]
    assert criterion.deletion_bound_excludes(
        tied_score, sigma, starts, norm, cost, tolerance=1e-9, config=cfg, seed_key=key
    ) == (False, None)
    sample_keys = np.array([f"sample-{i:03d}".encode() for i in range(s)], dtype="S16")
    ex_k, bd_k = criterion.deletion_bound_excludes(
        tied_score, sigma, starts, norm, cost, tolerance=1e-9, config=cfg, seed_key=key, sample_keys=sample_keys
    )
    assert ex_k and bd_k is not None and bd_k > 0.0
    perm_k = rng.permutation(s)
    ex_kp, bd_kp = criterion.deletion_bound_excludes(
        tied_score[perm_k],
        sigma[:, perm_k],
        starts,
        norm[perm_k],
        cost,
        tolerance=1e-9,
        config=cfg,
        seed_key=key,
        sample_keys=sample_keys[perm_k],
    )
    assert ex_kp == ex_k
    assert_allclose(bd_kp, bd_k, rtol=1e-9, atol=1e-10)
    dec_k = criterion.decide(
        tied_score, cand0, cand1, cost, kind="deletion", config=cfg, seed_key=key, sample_keys=sample_keys
    )
    assert dec_k.accept_larger and not dec_k.ambiguous and dec_k.band[0] >= bd_k - 1e-9
    # Colliding sample_keys on non-identical tied samples must still safely decline
    bad_keys = sample_keys.copy()
    bad_keys[1] = bad_keys[0]
    assert criterion.deletion_bound_excludes(
        tied_score, sigma, starts, norm, cost, tolerance=1e-9, config=cfg, seed_key=key, sample_keys=bad_keys
    ) == (False, None)
    # Non-finite score must also decline safely
    nan_score = score.copy()
    nan_score[0] = np.nan
    assert criterion.deletion_bound_excludes(
        nan_score, sigma, starts, norm, cost, tolerance=1e-9, config=cfg, seed_key=key
    ) == (False, None)


# ---------------------------------------------------------------------------
# B-159: symmetric_ranges deadlock on odd segments >= 3 & parameter validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("length", [3, 5, 7, 9, 11])
def test_b159_symmetric_ranges_no_deadlock_on_odd_segments_at_batch_size_2(length):
    # Repeatedly reducing an unbroken odd segment with batch_size=2 must strictly reduce every step down to 1.
    current = length
    steps = 0
    while current > 1:
        ranges = symmetric_ranges([False] * current, batch_size=2)
        sizes = [stop - start for start, stop in ranges]
        assert sizes == sizes[::-1]  # mirror-symmetric palindrome
        assert sum(sizes) == current
        assert len(ranges) < current, f"deadlock at length={current}: ranges={ranges}"
        current = len(ranges)
        steps += 1
        assert steps <= length
    assert current == 1


def test_b159_parameter_validation_on_assembly_and_linker():
    with pytest.raises(ValueError, match="batch_size"):
        symmetric_ranges([False, False], batch_size=1)
    with pytest.raises(SettingsError, match="batch_size"):
        AssemblyParameters(batch_size=2)
    with pytest.raises(SettingsError, match="minimum_levels"):
        AssemblyParameters(minimum_levels=0)
    with pytest.raises(SettingsError, match="min_boundary_informative_samples"):
        AssemblyParameters(min_boundary_informative_samples=-1)
    with pytest.raises(SettingsError, match="recombination_tolerance"):
        AssemblyParameters(recombination_tolerance=-0.1)
    with pytest.raises(SettingsError, match="read_classes"):
        AssemblyParameters(read_classes=2)

    with pytest.raises(SettingsError, match="max_sites"):
        LinkerParameters(max_sites=0)
    with pytest.raises(SettingsError, match="endpoint_anchors"):
        LinkerParameters(endpoint_anchors=-1)
    with pytest.raises(SettingsError, match="coldspot_cap"):
        LinkerParameters(coldspot_cap=-1)
    with pytest.raises(SettingsError, match="max_iterations"):
        LinkerParameters(max_iterations=0)
    with pytest.raises(SettingsError, match="error_fraction"):
        LinkerParameters(error_fraction=1.0)
    with pytest.raises(SettingsError, match="error_tract_bp"):
        LinkerParameters(error_tract_bp=0.0)
    with pytest.raises(SettingsError, match="min_log_probability"):
        LinkerParameters(min_log_probability=1.0)
    with pytest.raises(SettingsError, match="pseudo_count"):
        LinkerParameters(pseudo_count=-0.1)
    with pytest.raises(SettingsError, match="uniform_mix"):
        LinkerParameters(uniform_mix=1.5)
    with pytest.raises(SettingsError, match="min_change"):
        LinkerParameters(min_change=-1e-4)
    with pytest.raises(SettingsError, match="learning_rate_decay"):
        LinkerParameters(learning_rate_decay=0.0)
    with pytest.raises(SettingsError, match="minimum_learning_rate"):
        LinkerParameters(minimum_learning_rate=0.0)


# ---------------------------------------------------------------------------
# B-166: RefinementTeam.concurrent cancels unstarted pending children on error/break
# ---------------------------------------------------------------------------


def test_b166_refinement_team_concurrent_cancels_pending_on_error_and_early_exit():
    # With cores=1, at most 1 child is admitted at a time; children 1..5 remain pending when child 0 fails.
    team = RefinementTeam(cores=1)
    started = []

    def fail_first(_child):
        started.append(0)
        raise RuntimeError("boom")

    def make_later(i):
        def _fn(_child):
            started.append(i)
            return i

        return _fn

    with pytest.raises(RuntimeError, match="boom"):
        list(team.concurrent([fail_first, *(make_later(i) for i in range(1, 6))]))
    assert started == [0]

    # Early break by consumer must also cancel unstarted pending children!
    started_early = []

    def make_ok(i):
        def _fn(_child):
            started_early.append(i)
            return i

        return _fn

    gen = team.concurrent([make_ok(i) for i in range(6)])
    first_idx, first_val = next(gen)
    gen.close()
    assert (first_idx, first_val) == (0, 0)
    assert started_early == [0]


# ---------------------------------------------------------------------------
# B-167: AssemblyEvidence.from_likelihoods preserves background>0 mask when borrow=True
# ---------------------------------------------------------------------------


def test_b167_evidence_borrow_preserves_zero_background_falsification_mask():
    rng = np.random.default_rng(167)
    n, l_sites = 5, 16
    positions = np.arange(l_sites, dtype=np.int64) * 10 + 100
    likelihoods = rng.dirichlet([0.8, 0.8, 0.8], size=(n, l_sites))
    observed = np.ones((n, l_sites), dtype=np.bool_)
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n, l_sites))[:, :, [0, 2]].astype(np.float32)

    # Normal borrow=True (all background > 0): zero-copy borrowed read-only view sharing memory with observed.
    kept_all = np.ones(l_sites, dtype=np.bool_)
    clean = AssemblyEvidence.from_likelihoods(
        positions, likelihoods, observed, kept_all, "clean", cohort=None, loo=loo, outlier_rate=0.01
    )
    assert np.shares_memory(clean.observed, observed)
    assert not clean.observed.flags.writeable
    assert observed.flags.writeable

    # Introduce zero-background cells (l = [0, 0, 0] and q=(1,0,0) with l=(0,0,1))
    bad_ll = likelihoods.copy()
    bad_ll[1, 3] = [0.0, 0.0, 0.0]
    bad_loo = loo.copy()
    bad_ll[2, 5] = [0.0, 0.0, 1.0]
    bad_loo[2, 5] = [1.0, 0.0]  # q0=1, q1=0, q2=0 -> background = 0.0!

    # Compare borrow=True (all sites kept) vs borrow=False (extra unkept site at end)
    view_borrow = AssemblyEvidence.from_likelihoods(
        positions, bad_ll, observed, kept_all, "b-true", cohort=None, loo=bad_loo, outlier_rate=0.01
    )
    pad_ll = np.concatenate([bad_ll, np.ones((n, 1, 3))], axis=1)
    pad_obs = np.concatenate([observed, np.ones((n, 1), dtype=np.bool_)], axis=1)
    pad_loo = np.concatenate([bad_loo, np.full((n, 1, 2), 0.25, dtype=np.float32)], axis=1)
    pad_kept = np.r_[kept_all, False]
    pad_pos = np.r_[positions, positions[-1] + 10]
    view_noborrow = AssemblyEvidence.from_likelihoods(
        pad_pos, pad_ll, pad_obs, pad_kept, "b-false", cohort=None, loo=pad_loo, outlier_rate=0.01
    )
    assert_array_equal(view_borrow.observed, view_noborrow.observed[:, :-1])
    assert not view_borrow.observed[1, 3]
    assert not view_borrow.observed[2, 5]
    assert observed[1, 3] and observed[2, 5]  # caller's array never mutated!
    assert not view_borrow.observed.flags.writeable

    # Also test CodedLikelihoods path with borrow=True and zero-background cell!
    counts = np.ones((n, l_sites, 2), dtype=np.int32)
    counts[1, 3] = [0, 0]

    def fill(samples, out, columns):
        out[...] = bad_ll[samples][:, columns]

    coded = encode_likelihoods(counts, fill)
    view_coded = AssemblyEvidence.from_likelihoods(
        positions, coded, observed, kept_all, "coded", cohort=None, loo=bad_loo, outlier_rate=0.01
    )
    assert_array_equal(view_coded.observed, view_borrow.observed)
    assert_allclose(view_coded.neutral, view_borrow.neutral, rtol=1e-9, atol=1e-10)

    # Fortran-ordered `observed` must preserve exact results and C-contiguous bool dispatch (no undeclared overloads).
    obs_f = np.asfortranarray(observed)
    view_coded_f = AssemblyEvidence.from_likelihoods(
        positions, coded, obs_f, kept_all, "coded-f", cohort=None, loo=bad_loo, outlier_rate=0.01
    )
    assert view_coded_f.observed.flags.c_contiguous
    assert_array_equal(view_coded_f.observed, view_borrow.observed)
    assert_allclose(view_coded_f.neutral, view_borrow.neutral, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# B-170: synchronized concurrent refit_scores and deterministic merge
# ---------------------------------------------------------------------------


def test_b170_refit_seeds_layered_refit_scores_deterministic_under_concurrency():
    # Verify _LayeredRefitScores isolates concurrent seed writes and merges deterministically in active order.
    class _StubForwards:
        def birth_values(self, *_args, **_kwargs):
            return None

    class _StubSearch:
        def __init__(self):
            self.selected = [(0, 0), (1, 1), (2, 2)]
            self.baseline_scores = np.array([1.0, 1.0], dtype=np.float64)
            self.likelihood = 2.0
            self.candidates = [(0, 0), (1, 1), (2, 2), (0, 1)]
            self.count_steps = 1
            self.sweep_backstop = 2
            self.block_offsets = np.array([0, 1, 2], dtype=np.int64)
            self.tie_lock = threading.Lock()
            self.birth_sets = 1
            self.forwards_kept = 3

        def panel_forwards(self, _panel):
            return _StubForwards()

        def rows(self, paths):
            return np.asarray(paths, dtype=np.int64)

        def claim(self):
            return None

        def certify(self, panel, _cands, _off, _struct, _cap, *, panel_ll, slots, refit_scores, key):
            seed_id = int(key.split("seed")[1].split("/")[0])
            # Deliberately reverse sleep order so higher seed finishes first if unsynchronized!
            time.sleep(0.01 * (2 - seed_id))
            shared_key = ("common_panel", (0, 1))
            if refit_scores.get(shared_key) is None:
                refit_scores[shared_key] = (float(seed_id), (float(seed_id), np.array([float(seed_id)])))
            return None, dict(accepted=None, survivors=1, exact_scores=1, accepted_likelihood_change=None)

        def concurrent(self, fn, items):
            with ThreadPoolExecutor(max_workers=len(items)) as pool:
                futs = [pool.submit(fn, item) for item in items]
                return [f.result() for f in futs]

    search = _StubSearch()
    merged = {}
    count_step.refit_seeds(search, [0, 1, 2], merged)
    # Seed 0 is first in active order, so deterministic active-order merge ALWAYS selects seed 0's entry
    # regardless of seed 2 finishing first!
    assert merged[("common_panel", (0, 1))][0] == 0.0


# ---------------------------------------------------------------------------
# B-053: near-TOL polish/long_repair/bridge rescore rounding safely skipped
# ---------------------------------------------------------------------------


def test_b053_near_tol_rescore_rounding_safely_skips_escape_long_and_bridge(monkeypatch):
    from haplotype_reconstruction.science.assembly.refinement import fit as ref_fit
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
    from tests.methods.refinement import _builders as RB

    fixture = RB.make_component(seed=53, founders=2, blocks=4, sites=6, samples=8)
    ws = RB.workspace(fixture)
    engine = ref_fit.SweepEngine(ws, None, RefinementParameters(polish=True))
    budget = RB.team(1)
    X = np.ascontiguousarray(fixture.component.rows, dtype=np.int64)
    scores0 = engine.per_sample(X, budget)
    F0 = float(scores0.sum())

    # 1. beam_escape: accept_pass reports predicted = TOL + 1e-10 (within exactness tol),
    #    full rescore returns actual = TOL - 1e-10 <= TOL -> must skip cleanly instead of raising InvariantError!
    fake_acc = {
        "fine": 1,
        "coarse": 0,
        "exchange": 0,
        "fine_gain": TOL + 1e-10,
        "coarse_gain": 0.0,
        "exchange_gain": 0.0,
        "guard_rejected": 0,
        "round_cap": 0,
        "exchange_cap": 0,
        "content_rounds": 0,
        "stale_evaluated": 0,
        "guard_shared_tests": 0,
        "guard_traced_blocks": 0,
        "guard_relaxed": 0,
        "guard_shared_switches": 0.0,
        "lex_items": 0,
        "evaluated": 1,
        "false_positive": 0,
        "exchange_tie": 0,
        "content_tie": 0,
        "tie_wide": 0,
    }
    monkeypatch.setattr(
        engine.beam,
        "generate",
        lambda *_a, **_kw: (
            [("fine", 0, 2, 0, X[0, :2].copy())],
            dict(windows=1, certified=1, beam_cut=0, beam_binding=0, box_max_gap=0.0),
        ),
    )
    monkeypatch.setattr(ref_fit, "accept_pass", lambda *_a, **_kw: (fake_acc, None, None))
    # Return scores summing to F0 + TOL - 1e-10 (within exactness tol of predicted = TOL + 1e-10, but <= TOL)
    near_tol_scores = scores0.copy()
    near_tol_scores[0] += TOL - 1e-10
    monkeypatch.setattr(engine, "per_sample", lambda *_a, **_kw: near_tol_scores)

    Y, sc, gain, rec, _fine = engine.beam_escape(X, F0, budget, False)
    assert Y is None and sc is None and gain == 0.0
    assert rec["accepted"] == 0 and rec["rescore_rejected"] == 1

    # 2. long_repair: same near-TOL rescore rounding -> safely skipped!
    #    Craft an offer that differs from X[0, :2] so long_repair reaches accept_pass.
    alt_row = X[0, :2].copy()
    alt_row[0] = 1 - alt_row[0]
    monkeypatch.setattr(
        engine.beam,
        "generate",
        lambda *_a, **_kw: (
            [("fine", 0, 2, 0, alt_row)],
            dict(windows=1, certified=1, beam_cut=0, beam_binding=0, box_max_gap=0.0),
        ),
    )
    monkeypatch.setattr(
        ref_fit.gains_kernels,
        "candidate_gains",
        lambda _h, _l, _w, _o, _f, _b, focal, *_a, **_kw: np.full(
            (len(focal), ws.samples), (TOL + 1e-10) / ws.samples, dtype=np.float64
        ),
    )
    Y_l, sc_l, gain_l, rec_l = engine.long_repair(X, F0, budget, False)
    assert Y_l is None and sc_l is None and gain_l == 0.0
    assert rec_l["accepted"] == 0 and rec_l["rescore_rejected"] == 1

    # 3. Genuine exactness mismatch (> bound) and NaN in actual MUST still raise InvariantError!
    bad_scores = scores0.copy()
    bad_scores[0] -= 5.0
    monkeypatch.setattr(engine, "per_sample", lambda *_a, **_kw: bad_scores)
    with pytest.raises(InvariantError, match="do not match"):
        engine.beam_escape(X, F0, budget, False)

    nan_scores = scores0.copy()
    nan_scores[0] = np.nan
    monkeypatch.setattr(engine, "per_sample", lambda *_a, **_kw: nan_scores)
    with pytest.raises(InvariantError, match="do not match"):
        engine.beam_escape(X, F0, budget, False)
    with pytest.raises(InvariantError, match="do not match"):
        engine.long_repair(X, F0, budget, False)


def test_b053_bridge_near_tol_rescore_rounding_safely_skips(monkeypatch):
    from haplotype_reconstruction.science.assembly.refinement import fit as ref_fit
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
    from tests.methods.refinement import _builders as RB

    fixture = RB.make_component(seed=54, founders=2, blocks=4, sites=6, samples=8)
    ws = RB.workspace(fixture)
    engine = ref_fit.SweepEngine(ws, None, RefinementParameters(polish=True))
    budget = RB.team(1)
    X = np.ascontiguousarray(fixture.component.rows, dtype=np.int64)
    # First converge ordinary sweep so polish hits the fixed-point bridge path cleanly.
    X = engine.converge(X, "b053_init", budget, polish=False).rows

    orig_per_sample = engine.per_sample
    bridge_panel = X.copy()
    bridge_panel[0, 0] = 1 - bridge_panel[0, 0]
    called_bridge = []

    def fake_beam_escape(cur_X, cur_F, b, rev, stores=None):
        rec = dict(offers=1, windows=1, beam_cut=0, beam_binding=0, accepted=0)
        return None, None, 0.0, rec, [(0, 2, 0, bridge_panel[0, :2].copy())]

    def fake_long_repair(cur_X, cur_F, b, rev, stores=None):
        rec = dict(offers=0, windows=1, beam_cut=0, beam_binding=0, candidates=0, repaired=0, accepted=0)
        return None, None, 0.0, rec

    def fake_bridge(cur_X, fine_props, b, convention=None, stores=None):
        called_bridge.append(True)
        return bridge_panel.copy(), TOL + 1e-10, dict(precursors=1, evaluated=1)

    def patched_per_sample(panel, b):
        if np.array_equal(panel, bridge_panel):
            out = orig_per_sample(X, b).copy()
            out[0] += TOL - 1e-10
            return out
        return orig_per_sample(panel, b)

    monkeypatch.setattr(engine, "beam_escape", fake_beam_escape)
    monkeypatch.setattr(engine, "long_repair", fake_long_repair)
    monkeypatch.setattr(engine, "bridge", fake_bridge)
    monkeypatch.setattr(engine, "per_sample", patched_per_sample)
    ordinal = engine.bind_fits(1, [("b053", X, "polish")])[0]
    engine.windows.work.begin_fit(ordinal)
    try:
        X_out, rec_out = engine._search(X, "b053", "fwd", budget, polish=True, ordinal=ordinal)
    finally:
        engine.windows.work.end_fit(ordinal)
    assert called_bridge
    assert rec_out["converged"]
    assert_array_equal(X_out, X)
    last_bridge = rec_out["history"][-1]["proposals"]["bridge"]
    assert last_bridge["rescore_rejected"] == 1


# ---------------------------------------------------------------------------
# B-057: PolishShare / SharedGains concurrency & budget enforcement
# ---------------------------------------------------------------------------


def test_b057_polish_share_no_split_brain_no_orphan_no_double_charge_and_budget_cap():
    # 1. Concurrent gain_table calls must return ONE shared SharedGains instance (no split-brain).
    share = PolishShare(1 << 20)
    key = digest("gains-race", 0, 8)
    barrier = threading.Barrier(8)
    tables = []

    def worker():
        stores = PolishStores()
        stores.share = share
        barrier.wait()
        tables.append(stores.gain_table((0, 8), key))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(tables) == 8
    assert all(t is tables[0] for t in tables)
    assert isinstance(tables[0], SharedGains)

    # 2. Concurrent writes of identical keys must NOT double-charge share.used!
    used_before = share.used
    n_keys = 50
    keys_to_write = [(i % 4, bytes([i]) * 16) for i in range(n_keys)]
    write_barrier = threading.Barrier(6)

    def writer():
        write_barrier.wait()
        for k_item in keys_to_write:
            tables[0][k_item] = 1.25
            _ = tables[0].get(k_item)

    w_threads = [threading.Thread(target=writer) for _ in range(6)]
    for t in w_threads:
        t.start()
    for t in w_threads:
        t.join()

    # Exact byte growth for writing each distinct key ONCE:
    single_share = PolishShare(1 << 20)
    single_table = single_share.get_or_create_gains(key)
    single_before = single_share.used
    for k_item in keys_to_write:
        single_table[k_item] = 1.25
    assert share.used - used_before == single_share.used - single_before

    # 3. Single-entry budget bypass & orphan charging: growing one SharedGains past share.limit must evict it,
    #    keeping share.used <= share.limit and peak_entry_bytes <= share.limit, and writes on the evicted
    #    table must NEVER charge a newly installed replacement entry sharing the same token!
    small_limit = 900
    small = PolishShare(small_limit)
    evicted_table = small.get_or_create_gains(key)
    for i in range(30):
        evicted_table[(i, b"x" * 64)] = float(i)
        assert 0 <= small.used <= small_limit
        assert small.statistics["peak_entry_bytes"] <= small_limit
    assert ("gains", key) not in small.entries
    assert small.statistics["evictions"] >= 1

    # Re-create a fresh table under the same key; writing to the evicted orphan must NOT charge the new entry!
    replacement = small.get_or_create_gains(key)
    assert replacement is not evicted_table
    used_replacement = small.used
    evicted_table[(999, b"orphan" * 16)] = 42.0
    assert small.used == used_replacement


# ---------------------------------------------------------------------------
# B-178 & B-179: deferred_refits isolation & _SteppedReplay.discard safety
# ---------------------------------------------------------------------------


def test_b178_deferred_refits_does_not_pollute_counter_census_ledger_or_fits():
    from tests.methods.refinement import test_count_replays as tcr

    # Use a 3-founder component where deletion round r0 is skipped by the bound (copies=20),
    # then trigger _terminal_family / best_f restoration so deferred_refits(3) runs!
    fixture = tcr.count_fixture(copies=20)
    engine, geometry, rows, budget = tcr.count_inputs(fixture)
    counter = ties.SharedCounter()
    census_events: list = []
    engine.counter = counter
    engine.census = census_events.append
    engine.census_prefix = "b178"

    # Run baseline count pass (bound skips r0, no restoration -> deferred_refits does not run).
    rule = CountRuleParameters(bootstrap_resamples=100)
    fc = tcr.code(fixture)
    res_plain = ref_count._count_pass_point(
        engine, geometry, rows, fc, rule, budget, ("b178", 1), counter=counter, census_prefix="b178"
    )
    assert len(res_plain.decisions) == 1 and res_plain.decisions[0].skipped_by_bound
    plain_fits_len = len(res_plain.fits)
    plain_requests = list(engine.ledger.requests)
    plain_invocations = dict(engine.ledger.invocations)
    plain_count_families = dict(engine.ledger.count_families)
    plain_counter = dict(counter.counts_state())
    plain_census_len = len(census_events)
    plain_fit_order = list(engine._fit_order)
    plain_work_fits = dict(engine.windows.work._fits)
    plain_work_planned = set(engine.windows.work._planned)
    plain_work_receipts = dict(engine.windows.work._receipts)

    # Now build a fresh engine where _terminal_family returns an alternate equal-F 3-founder panel,
    # forcing deferred_refits(len(X)) to run!
    engine2, geometry2, rows2, budget2 = tcr.count_inputs(fixture)
    counter2 = ties.SharedCounter()
    census_events2: list = []
    engine2.counter = counter2
    engine2.census = census_events2.append
    engine2.census_prefix = "b178"

    alt_rows = rows2.copy()
    alt_rows[0, 0] = 1  # different 3-founder panel to trigger the restoration branch

    orig_tf = ref_count._terminal_family

    def forced_terminal_family(eng, cand_fits, final, scores, b):
        return replace(final, rows=alt_rows), scores, ()

    ref_count._terminal_family = forced_terminal_family
    try:
        res_restored = ref_count._count_pass_point(
            engine2, geometry2, rows2, fc, rule, budget2, ("b178", 1), counter=counter2, census_prefix="b178"
        )
    finally:
        ref_count._terminal_family = orig_tf

    # deferred_refits(3) ran and populated best_at[2] for _restored_comparisons:
    assert res_restored.best_f_replacement is not None
    assert res_restored.best_f_replacement.deletion_vs_best_smaller is not None
    assert res_restored.best_f_replacement.deletion_vs_best_smaller["founders"] == 2
    # And ZERO pollution of fits, counter, census, ledger, _fit_order, or windows.work!
    assert len(res_restored.fits) == plain_fits_len
    assert list(engine2.ledger.requests) == plain_requests
    assert dict(engine2.ledger.invocations) == plain_invocations
    assert dict(engine2.ledger.count_families) == plain_count_families
    assert dict(counter2.counts_state()) == plain_counter
    assert len(census_events2) == plain_census_len
    assert list(engine2._fit_order) == plain_fit_order
    assert dict(engine2.windows.work._fits) == plain_work_fits
    assert set(engine2.windows.work._planned) == plain_work_planned
    assert dict(engine2.windows.work._receipts) == plain_work_receipts


def test_b179_stepped_replay_discard_never_evicts_concurrent_different_k_root_tokens():
    from haplotype_reconstruction.science.assembly import orders as tie_rules
    from tests.methods.refinement import test_count_replays as tcr

    fixture = tcr.count_fixture(redundant=True, copies=5)
    engine, _geometry, rows, budget = tcr.count_inputs(fixture)

    # Simulate a concurrent different-K root (e.g., K=2 root) that computed & published its own token
    # into the shared engine.ledger.fits while a held _SteppedReplay is active.
    other_root = engine.branch({}, input_key=("other_k", 2))
    other_panel = rows[:2].copy()
    other_fit = other_root.converge(other_panel, "r0.del0", budget)
    other_token = ("r0.del0", tie_rules.panel_key(other_panel))
    assert other_token in engine.ledger.fits

    # Create a held _SteppedReplay for a same-K alternative root.
    replay_worker = engine.branch({}, input_key=("replay", "alt"))
    path = ref_count._DeletionPath()
    replay = ref_count._SteppedReplay(replay_worker, rows, path, hold=True)

    # 1. Held replay hits other_token from shared ledger (records it in replay_worker.ledger.requests)
    hit = replay_worker.converge(other_panel, "r0.del0", budget)
    assert_array_equal(hit.rows, other_fit.rows)
    assert other_token in replay_worker.ledger.requests

    # 2. Held replay also computes its own unique fit token (must stay private while held!)
    replay_only_panel = rows.copy()
    replay_only_token = ("start", tie_rules.panel_key(replay_only_panel))
    _ = replay_worker.converge(replay_only_panel, "start", budget)
    assert replay_only_token not in engine.ledger.fits  # isolated while held!

    # 3. Discard the held replay with nominal_requests=[] (does NOT contain other_token!).
    replay.discard(nominal_requests=[])

    # Concurrent different-K root's token MUST remain in shared engine.ledger.fits!
    assert other_token in engine.ledger.fits
    # Replay-only token MUST NOT pollute shared engine.ledger.fits!
    assert replay_only_token not in engine.ledger.fits

    # 4. Also verify confirm() flushes held replay fits cleanly into shared engine.ledger.fits!
    replay_worker2 = engine.branch({}, input_key=("replay", "alt2"))
    replay2 = ref_count._SteppedReplay(replay_worker2, rows, path, hold=True)
    _ = replay_worker2.converge(replay_only_panel, "start", budget)
    assert replay_only_token not in engine.ledger.fits
    replay2.confirm()
    assert replay_only_token in engine.ledger.fits


# ---------------------------------------------------------------------------
# Declared Numba overloads audit across site_posterior, cavity, and evidence
# ---------------------------------------------------------------------------


def test_w1d1_declared_numba_overloads_cover_all_compiled_signatures():
    from haplotype_reconstruction.core.kernels import declarations
    from haplotype_reconstruction.science.assembly import evidence as ev_mod

    target_modules = {sp.__name__, cavity.__name__, ev_mod.__name__}
    audited = 0
    undeclared = []
    for decl in declarations():
        if decl.module not in target_modules:
            continue
        audited += 1
        declared_sigs = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            if sig not in declared_sigs:
                undeclared.append((decl.module, decl.function, sig))
    assert audited > 0
    assert not undeclared, f"undeclared Numba signatures compiled at runtime: {undeclared}"
