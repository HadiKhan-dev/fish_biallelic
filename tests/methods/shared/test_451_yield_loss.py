"""Regression tests for v4.51.0 science/shared/yield_loss.py fixes (BH01-02)."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext

import numpy as np
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.shared import observation, yield_loss

# AGENTS 2.6: well above float64 ULP/last-bit drift and far below any meaningful log-likelihood scale.
RTOL, ATOL = 1e-9, 1e-10


def _decimal_betabinom_log(alt: int, ref: int, p: float, q: float, inv: float) -> float:
    """High-precision rising-product oracle for log BB(alt; alt+ref, p/inv, q/inv) - log C(dp, alt)."""
    getcontext().prec = 50
    dp_p, dp_q, dp_inv = Decimal(str(p)), Decimal(str(q)), Decimal(str(inv))
    one = Decimal(1)
    acc = Decimal(0)
    for j in range(alt):
        acc += (dp_p + j * dp_inv).ln()
    for j in range(ref):
        acc += (dp_q + j * dp_inv).ln()
    for j in range(alt + ref):
        acc -= (one + j * dp_inv).ln()
    return float(acc)


def test_bh01_02_betabinom_log_pq_deep_small_inv_matches_observation_and_oracle():
    """BH01-02: betabinom_log_pq stays cancellation-free for dp > 2048 and 1e-12 < inv < 1e-5."""
    # Exact reproducer from BH01-02: dp = 2500 > 2048 at inv = 2e-12 (previously ~1.19e-3 nats error).
    alt, ref = 1200, 1300
    p, q, inv = 0.5, 0.5, 2e-12
    got = float(yield_loss.betabinom_log_pq(alt, ref, p, q, inv, 1.0 / inv, 0.0))
    oracle = _decimal_betabinom_log(alt, ref, p, q, inv)
    obs_ll = float(
        observation.count_log_likelihoods(
            np.array([[ref]], dtype=np.int64),
            np.array([[alt]], dtype=np.int64),
            np.array([0.01]),
            np.array([p]),
            inv,
        )[0, 0, 1]
    )
    assert_allclose(got, oracle, rtol=RTOL, atol=ATOL)
    assert_allclose(got, obs_ll, rtol=RTOL, atol=ATOL)

    # Sweep small inv across the former dp=2048 boundary and up to dp=100_000 (O(1) time).
    for inv_v in (1.01e-12, 2e-12, 1e-9, 1e-7, 1e-6, 9.9e-6):
        conc = 1.0 / inv_v
        for a, r, pv in ((1200, 1300, 0.5), (1200, 1300, 0.01), (50_000, 50_000, 0.5)):
            qv = 1.0 - pv
            val = float(yield_loss.betabinom_log_pq(a, r, pv, qv, inv_v, conc, 0.0))
            obs = float(
                observation.count_log_likelihoods(
                    np.array([[r]], dtype=np.int64),
                    np.array([[a]], dtype=np.int64),
                    np.array([0.01]),
                    np.array([pv]),
                    inv_v,
                )[0, 0, 1]
            )
            assert math.isfinite(val)
            assert_allclose(val, obs, rtol=RTOL, atol=ATOL)

    # Exact swap symmetry under (alt <-> ref, p <-> q) and zero-depth identity.
    for inv_v in (0.0, 2e-12, 1e-6, 0.05):
        conc = 1.0 / inv_v if inv_v >= 1e-5 else 0.0
        bb_d = (math.lgamma(conc) - math.lgamma(2500 + conc)) if inv_v >= 1e-5 else 0.0
        fwd = float(yield_loss.betabinom_log_pq(1200, 1300, 0.37, 0.63, inv_v, conc, bb_d))
        rev = float(yield_loss.betabinom_log_pq(1300, 1200, 0.63, 0.37, inv_v, conc, bb_d))
        assert_allclose(fwd, rev, rtol=RTOL, atol=ATOL)
        assert float(yield_loss.betabinom_log_pq(0, 0, 0.37, 0.63, inv_v, conc, 0.0)) == 0.0  # exact by construction


def test_bh01_02_ordered_yield_het_logs_and_gl_hoisted_continuity_at_deep_hemizygous_sites():
    """Hemizygous deletion rx -> 0 at dp = 2500 stays smooth and exact across inv_eff -> _INV_TOL."""
    ref, alt = 1300, 1200
    dp = ref + alt
    e_n = 0.01
    one_me = 1.0 - e_n
    b_alt, b_ref = 0.5, 0.5
    inv = 0.05
    conc = 1.0 / inv
    bb_d = math.lgamma(conc) - math.lgamma(dp + conc)
    l00 = alt * math.log(e_n) + ref * math.log1p(-e_n)
    l11 = ref * math.log(e_n) + alt * math.log1p(-e_n)

    # Exact hemizygous boundary: rx = 0, ry = 1 => l10 == l00 and l01 == l11; g10 == g00 and g01 == g11.
    l10_0, l01_0 = yield_loss.ordered_yield_het_logs(alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_d, 0.0, 1.0)
    assert_allclose(l10_0, l00, rtol=RTOL, atol=ATOL)
    assert_allclose(l01_0, l11, rtol=RTOL, atol=ATOL)
    g00, g01, g10, g11 = yield_loss.ordered_yield_gl_hoisted(
        ref, alt, e_n, b_alt, b_ref, inv, conc, l00, l11, bb_d, 0.0, 1.0, 0.0, 0.0
    )
    assert_allclose(g01, g11, rtol=RTOL, atol=ATOL)
    assert_allclose(g10, g00, rtol=RTOL, atol=ATOL)

    # Tiny rx such that inv_eff = h_mix * inv ~ 2e-12 stays accurate against high-precision oracle (no lgamma jump).
    rx = 1e-11
    ry = 1.0
    h_mix = (4.0 * rx * ry) / ((rx + ry) ** 2)
    inv_eff = h_mix * inv
    assert 1e-12 < inv_eff < 1e-10
    l10_tiny, l01_tiny = yield_loss.ordered_yield_het_logs(
        alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_d, rx, ry
    )
    w10 = (rx * b_alt) / (rx * b_alt + ry * b_ref)
    v10 = (ry * b_ref) / (rx * b_alt + ry * b_ref)
    p10 = w10 * one_me + v10 * e_n
    q10 = v10 * one_me + w10 * e_n
    assert_allclose(l10_tiny, _decimal_betabinom_log(alt, ref, p10, q10, inv_eff), rtol=RTOL, atol=ATOL)
    # Swap symmetry: swapping (rx, ry) swaps (l10, l01).
    l10_sw, l01_sw = yield_loss.ordered_yield_het_logs(
        alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_d, ry, rx
    )
    assert_allclose(l10_sw, l01_tiny, rtol=RTOL, atol=ATOL)
    assert_allclose(l01_sw, l10_tiny, rtol=RTOL, atol=ATOL)
