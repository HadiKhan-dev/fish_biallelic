"""Regression tests for v4.51.0 Fresh-Eyes Audit items P3-01, P3-02, and P3-08 in science/shared/yield_loss.py."""

from __future__ import annotations

import math

import numpy as np
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.shared import observation, yield_loss

# AGENTS.md §2.6: tolerances well above float64 ULP/last-bit drift and far below any meaningful log-likelihood scale.
RTOL, ATOL = 1e-9, 1e-10


def test_p3_01_betabinom_log_pq_smooth_across_1e_12_and_subnormal_inv():
    """P3-01: no discontinuity at inv = 1e-12 on deep near-hemizygous sites; finite and smooth down to subnormals."""
    # Deep near-hemizygous sites where dp^2 * inv / min(p, q) is O(1..100) at inv = 1e-12.
    for alt, ref, p in ((50_000, 50_000, 1e-3), (100_000, 100_000, 1e-4), (50_000, 50_000, 1e-5)):
        q = 1.0 - p
        lo = float(yield_loss.betabinom_log_pq(alt, ref, p, q, 0.9999e-12, 0.0, 0.0))
        at = float(yield_loss.betabinom_log_pq(alt, ref, p, q, 1.0e-12, 0.0, 0.0))
        hi = float(yield_loss.betabinom_log_pq(alt, ref, p, q, 1.0001e-12, 0.0, 0.0))
        # Smooth across 1e-12 (previously jumped by 1.25 to 124.8 nats).
        assert abs(hi - at) < 0.02
        assert abs(at - lo) < 0.02
        assert abs((hi - at) - (at - lo)) < 1e-3

    # Exact parity with observation.count_log_likelihoods across tiny inv (below former 1e-12 cutoff).
    for inv in (1e-14, 5e-13, 1e-12, 2e-12):
        got = float(yield_loss.betabinom_log_pq(5_000, 5_000, 0.005, 0.995, inv, 0.0, 0.0))
        ref_ll = float(
            observation.count_log_likelihoods(
                np.array([[5_000]], dtype=np.int64),
                np.array([[5_000]], dtype=np.int64),
                np.array([0.005]),
                np.array([0.005]),
                inv,
            )[0, 0, 1]
        )
        assert_allclose(got, ref_ll, rtol=RTOL, atol=ATOL)

    # Zero underflow/NaN all the way down to subnormals, converging to exact Binomial at inv = 0.0.
    alt, ref, p, q = 50_000, 50_000, 1e-3, 1.0 - 1e-3
    binom = alt * math.log(p) + ref * math.log(q)
    assert float(yield_loss.betabinom_log_pq(alt, ref, p, q, 0.0, 0.0, 0.0)) == binom  # exact by construction
    for inv in (1e-30, 1e-100, 1e-200, 1e-300, 1e-315, 5e-324):
        val = float(yield_loss.betabinom_log_pq(alt, ref, p, q, inv, 0.0, 0.0))
        assert math.isfinite(val)
        assert_allclose(val, binom, rtol=RTOL, atol=ATOL)

    # ordered_yield_het_logs is also smooth across inv_eff = 1e-12 at deep near-hemizygous sites.
    e_n = 1e-3
    inv = 0.05
    dp = 100_000
    conc = 1.0 / inv
    bb_d = math.lgamma(conc) - math.lgamma(dp + conc)
    # h_mix * inv == 1e-12 at rx = 5e-12, ry = 1.0 (since h_mix ~ 4 * rx).
    l10_lo, _ = yield_loss.ordered_yield_het_logs(50_000, 50_000, e_n, 1.0 - e_n, 0.5, 0.5, inv, conc, bb_d, 4.99e-12, 1.0)
    l10_hi, _ = yield_loss.ordered_yield_het_logs(50_000, 50_000, e_n, 1.0 - e_n, 0.5, 0.5, inv, conc, bb_d, 5.01e-12, 1.0)
    assert abs(l10_hi - l10_lo) < 0.02


def test_p3_02_ordered_yield_mixed_logs_uses_intact_g_eq_for_background():
    """P3-02: outlier background bg uses intact equal-yield g_eq (not 0.5*(g01+g10)), matching gauge_fb/transmission."""
    ref, alt = 20, 0
    e_n = 0.01
    one_me = 1.0 - e_n
    b_alt, b_ref = 0.5, 0.5
    inv = 0.0
    l00 = alt * math.log(e_n) + ref * math.log1p(-e_n)
    l11 = ref * math.log(e_n) + alt * math.log1p(-e_n)
    q0, q2 = 0.01, 0.01  # q1 = 0.98
    eps = 0.01
    misread = 0.0
    rx, ry = 0.0, 1.0  # hemizygous deletion on founder x

    lg00, lg01, lg10, lg11 = yield_loss.ordered_yield_mixed_logs(
        ref, alt, e_n, b_alt, b_ref, inv, 0.0, l00, l11, 0.0, rx, ry, 0.0, 0.0, q0, q2, eps, misread, 1.0,
    )

    # Independent reference on common log-likelihood scale (matches transmission_passages.py:196 & gauge_fb.py:393).
    l10, l01 = yield_loss.ordered_yield_het_logs(alt, ref, e_n, one_me, b_alt, b_ref, inv, 0.0, 0.0, rx, ry)
    p_eq = b_alt * one_me + b_ref * e_n
    q_eq = b_ref * one_me + b_alt * e_n
    l_eq = yield_loss.betabinom_log_pq(alt, ref, p_eq, q_eq, inv, 0.0, 0.0)
    top = max(l00, l11, l10, l01, l_eq)
    g00, g11, g10, g01, g_eq = (math.exp(x - top) for x in (l00, l11, l10, l01, l_eq))
    bg_exact = q0 * g00 + q2 * g11 + (1.0 - q0 - q2) * g_eq
    ref_odds_00_01 = math.log((1.0 - eps) * g00 + eps * bg_exact) - math.log((1.0 - eps) * g01 + eps * bg_exact)
    assert_allclose(lg00 - lg01, ref_odds_00_01, rtol=RTOL, atol=ATOL)
    # Previously bg was inflated ~50x (~3.9 nats), shrinking lg00 - lg01 by ~3.9 nats.
    bg_buggy = q0 * g00 + q2 * g11 + (1.0 - q0 - q2) * 0.5 * (g01 + g10)
    buggy_odds = math.log((1.0 - eps) * g00 + eps * bg_buggy) - math.log((1.0 - eps) * g01 + eps * bg_buggy)
    assert (lg00 - lg01) - buggy_odds > 3.5

    # Exact continuity at rx == ry with unordered GL mixture (including nonzero inv and site_miss m0/m2).
    inv2 = 0.05
    conc2 = 1.0 / inv2
    bb_d2 = math.lgamma(conc2) - math.lgamma(20 + conc2)
    l_eq2 = yield_loss.betabinom_log_pq(8, 12, 0.45 * one_me + 0.55 * e_n, 0.55 * one_me + 0.45 * e_n, inv2, conc2, bb_d2)
    l00_2 = 8 * math.log(e_n) + 12 * math.log1p(-e_n)
    l11_2 = 12 * math.log(e_n) + 8 * math.log1p(-e_n)
    m0, m2 = 0.12, 0.0
    lg_eq = yield_loss.ordered_yield_mixed_logs(
        12, 8, e_n, 0.45, 0.55, inv2, conc2, l00_2, l11_2, bb_d2, 0.6, 0.6, m0, m2, 0.2, 0.3, 0.02, 0.005, 0.85,
    )
    top2 = max(l00_2, l11_2, l_eq2)
    u0, u1, u2 = math.exp(l00_2 - top2), math.exp(l_eq2 - top2), math.exp(l11_2 - top2)
    z2 = u0 + u1 + u2
    u0, u1, u2 = u0 / z2, u1 / z2, u2 / z2
    u1 = (1.0 - m0) * u1 + m0 * u0
    bg2 = 0.2 * u0 + 0.5 * u1 + 0.3 * u2
    t0, t1, t2 = observation.misread_unordered(u0, u1, u2, 0.005)
    exp_u = [math.log(0.85 * ((1.0 - 0.02) * t + 0.02 * bg2) + 0.15 * bg2) for t in (t0, t1, t1, t2)]
    assert_allclose(lg_eq, exp_u, rtol=RTOL, atol=ATOL)

    # Exact 0/1 REF/ALT swap and (rx <-> ry) equivariance with nonzero inv, misread, m0/m2, pair_mass.
    fwd = yield_loss.ordered_yield_mixed_logs(
        12, 8, e_n, 0.45, 0.55, inv2, conc2, l00_2, l11_2, bb_d2, 0.15, 0.9, 0.1, 0.0, 0.2, 0.3, 0.02, 0.005, 0.85,
    )
    sw_allele = yield_loss.ordered_yield_mixed_logs(
        8, 12, e_n, 0.55, 0.45, inv2, conc2, l11_2, l00_2, bb_d2, 0.15, 0.9, 0.0, 0.1, 0.3, 0.2, 0.02, 0.005, 0.85,
    )
    assert_allclose(sw_allele, (fwd[3], fwd[2], fwd[1], fwd[0]), rtol=RTOL, atol=ATOL)
    sw_rho = yield_loss.ordered_yield_mixed_logs(
        12, 8, e_n, 0.45, 0.55, inv2, conc2, l00_2, l11_2, bb_d2, 0.9, 0.15, 0.1, 0.0, 0.2, 0.3, 0.02, 0.005, 0.85,
    )
    assert_allclose(sw_rho, (fwd[0], fwd[2], fwd[1], fwd[3]), rtol=RTOL, atol=ATOL)


def test_p3_08_ordered_yield_het_logs_continuous_at_homozygous_deletion():
    """P3-08: rx == ry == 0.0 preserves Beta-Binomial overdispersion continuity with rx == ry > 0."""
    alt, ref = 10, 10
    e_n = 0.01
    one_me = 1.0 - e_n
    b_alt, b_ref = 0.46, 0.54
    inv = 0.05
    conc = 1.0 / inv
    bb_d = math.lgamma(conc) - math.lgamma(alt + ref + conc)

    l_pos = yield_loss.ordered_yield_het_logs(alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_d, 1e-10, 1e-10)
    l_tiny = yield_loss.ordered_yield_het_logs(alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_d, 1e-35, 1e-35)
    l_zero = yield_loss.ordered_yield_het_logs(alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_d, 0.0, 0.0)
    p_eq = b_alt * one_me + b_ref * e_n
    q_eq = b_ref * one_me + b_alt * e_n
    l_bb = float(yield_loss.betabinom_log_pq(alt, ref, p_eq, q_eq, inv, conc, bb_d))

    assert_allclose(l_zero, (l_bb, l_bb), rtol=RTOL, atol=ATOL)
    assert_allclose(l_zero, l_pos, rtol=RTOL, atol=ATOL)
    assert_allclose(l_zero, l_tiny, rtol=RTOL, atol=ATOL)

    # Hemizygous boundary (rx == 0, ry > 0) still collapses to exact Binomial homozygotes.
    l00 = alt * math.log(e_n) + ref * math.log1p(-e_n)
    l11 = ref * math.log(e_n) + alt * math.log1p(-e_n)
    l10_hemi, l01_hemi = yield_loss.ordered_yield_het_logs(alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_d, 0.0, 1.0)
    assert_allclose(l10_hemi, l00, rtol=RTOL, atol=ATOL)
    assert_allclose(l01_hemi, l11, rtol=RTOL, atol=ATOL)
