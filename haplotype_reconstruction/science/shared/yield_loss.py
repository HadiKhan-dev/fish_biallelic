"""Ordered per-founder read-yield likelihood kernels and sparse state-yield helpers (FR10).

When a founder haplotype has depressed local read yield rho_f < 1 relative to intact founders
(for example from a hemizygous deletion or haplotype-local alignment bias), reads from a
heterozygous carrier of ordered founder pair (x, y) no longer arrive with balanced 1:1
haplotype representation:

    (x = ALT, y = REF):  w_10 = (rho_x * b_alt) / (rho_x * b_alt + rho_y * b_ref)
    (x = REF, y = ALT):  w_01 = (rho_y * b_alt) / (rho_y * b_alt + rho_x * b_ref)

where (b_alt, b_ref) is the sample's pre-error library allele balance inverted from its deployed
read model (error e_n, heterozygote ALT mean h_n = e_n + (1 - 2 e_n) b_alt). At equal yields
rho_x == rho_y, w_10 = w_01 = b_alt and the ordered heterozygote probabilities equal h_n
identically, maintaining continuity with the standard unordered genotype likelihoods.

All kernels omit the common binomial coefficient log C(ref + alt, alt) (which cancels
identically across g00, g01, g10, g11 upon normalization), hoist per-sample log error and
per-(sample, site) homozygote / Beta-Binomial depth terms, and are strictly equivariant under
swapping REF and ALT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import prange
from numpy.typing import NDArray

from ...core.kernels import bounded_team, kernel
from .cohort import gather_laws
from .observation import misread_ordered, misread_unordered
from .parameters import YIELD_DIFF_TOLERANCE, YIELD_LOG_FLOOR

__all__ = [
    "StateYieldTable",
    "PhaseYieldContext",
    "library_allele_balance",
    "sample_read_scalars",
    "betabinom_log_pq",
    "ordered_yield_het_logs",
    "ordered_yield_gl_hoisted",
    "ordered_yield_mixed_logs",
    "build_state_yield_table",
    "patch_allele_evidence_yield",
    "sample_yield_carrier_terms",
    "patch_site_posteriors_yield",
]

_PROB_FLOOR = 1e-12
_DENOM_FLOOR = 1e-30
_INV_TOL = 1e-12
_BB_LGAMMA_INV_MIN = 1e-5


def _frozen(array: np.ndarray, dtype) -> np.ndarray:
    arr = np.ascontiguousarray(array, dtype=dtype)
    if not arr.flags.writeable:
        return arr
    view = arr.view()
    view.flags.writeable = False
    return view


_EMPTY_F64 = _frozen(np.zeros(0, dtype=np.float64), np.float64)


@kernel(overloads="f64, f64", cache=True, inline="always", nogil=True)
def library_allele_balance(error, het):
    """Invert pre-error library allele balance (b_alt, b_ref) from (error, het) with exact 0/1 swap symmetry.

    Under REF <-> ALT swap (het -> 1 - het, error unchanged), (b_alt, b_ref) swaps to (b_ref, b_alt).
    """
    span = 1.0 - 2.0 * error
    if span <= _PROB_FLOOR:
        return 0.5, 0.5
    b_alt = (het - error) / span
    b_ref = ((1.0 - het) - error) / span
    if b_alt <= 0.0:
        return 0.0, 1.0
    if b_ref <= 0.0:
        return 1.0, 0.0
    return b_alt, b_ref


@kernel(overloads="i64, f64", cache=True, inline="always", nogil=True)
def _stirling_rising_excess(n, z):
    """Exact O(1) evaluation of ``sum_{j=0}^{n-1} log(1 + j / z)`` for ``z >= 50`` without cancellation.

    Uses the strictly positive ``s = w / (2 + w)`` series for ``w = n / z <= 0.5`` (truncation error < 5e-16)
    and factored Stirling Bernoulli B2/B4/B6 differences (truncation error <= 1 / (1680 * z^7) < 8e-16 at z >= 50).
    """
    if n <= 1:
        return 0.0
    fn = float(n)
    w = fn / z
    if w <= 0.5:
        s = w / (2.0 + w)
        s2 = s * s
        poly = s2 * (
            1.0 / 3.0 + s2 * (
                1.0 / 5.0 + s2 * (
                    1.0 / 7.0 + s2 * (
                        1.0 / 9.0 + s2 * (
                            1.0 / 11.0 + s2 * (
                                1.0 / 13.0 + s2 * (
                                    1.0 / 15.0 + s2 * (
                                        1.0 / 17.0 + s2 * (
                                            1.0 / 19.0 + s2 / 21.0
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
        part_a = (fn - 1.0) * s + (fn + (fn - 1.0) * s) * poly
    else:
        part_a = (z + fn - 0.5) * math.log1p(w) - fn
    u = 1.0 / z
    v = 1.0 / (z + fn)
    d = -fn * u * v
    u2 = u * u
    v2 = v * v
    uv = u * v
    t1 = d / 12.0
    t3 = -d * (v2 + uv + u2) / 360.0
    t5 = d * (v2 * v2 + v2 * uv + uv * uv + u2 * uv + u2 * u2) / 1260.0
    return part_a + t1 + t3 + t5


@kernel(overloads="i64, f64, f64", cache=True, inline="always", nogil=True)
def _rising_log_sum(n, x, inv):
    """Cancellation-free O(1) evaluation of ``sum_{j=0}^{n-1} log(x + j * inv)`` for ``x > 0, inv > 0``."""
    if n <= 0:
        return 0.0
    z = x / inv
    if z >= 50.0:
        return n * math.log(x) + _stirling_rising_excess(n, z)
    return n * math.log(inv) + (math.lgamma(z + n) - math.lgamma(z))


@kernel(overloads="i64, i64, f64*5", cache=True, inline="always", nogil=True)
def betabinom_log_pq(alt, ref, p, q, inv, conc, bb_depth):
    """Log Beta-Binomial(alt; alt+ref, p*conc, q*conc) or Binomial(alt; alt+ref, p) without log C(dp, alt).

    ``conc = 1.0 / inv`` and ``bb_depth = lgamma(conc) - lgamma(alt + ref + conc)`` are hoisted per
    (sample, site) for ``inv >= _BB_LGAMMA_INV_MIN``. Strictly symmetric under ``(alt <-> ref, p <-> q)``.
    """
    if p < _PROB_FLOOR:
        p = _PROB_FLOOR
        q = 1.0 - _PROB_FLOOR
    elif q < _PROB_FLOOR:
        q = _PROB_FLOOR
        p = 1.0 - _PROB_FLOOR
    dp = alt + ref
    if dp <= 0:
        return 0.0
    if not (inv > 0.0):
        return (0.0 if alt == 0 else alt * math.log(p)) + (0.0 if ref == 0 else ref * math.log(q))
    # Avoid lgamma(conc) catastrophic cancellation when conc is large (small inv_eff near hemizygous deletion),
    # staying O(1) across arbitrarily deep sites (matches observation.py's 1e-5 switchover) with no discontinuity
    # at small positive inv (P3-01).
    if inv < _BB_LGAMMA_INV_MIN:
        return (_rising_log_sum(alt, p, inv) + _rising_log_sum(ref, q, inv)) - _rising_log_sum(dp, 1.0, inv)
    a = p * conc
    b = q * conc
    # When inv >= _BB_LGAMMA_INV_MIN (1e-5), conc <= 1e5, so for k <= 24 the rising product
    # a*(a+1)*...*(a+k-1) lies in [a, (1e5+24)^24 < 1.1e120], strictly free of under/overflow
    # and avoiding 2 math.lgamma calls per term.
    if alt == 0:
        ta = 0.0
    elif alt <= 24:
        prod = a
        for j in range(1, alt):
            prod *= a + j
        ta = math.log(prod)
    else:
        ta = math.lgamma(alt + a) - math.lgamma(a)
    if ref == 0:
        tb = 0.0
    elif ref <= 24:
        prod = b
        for j in range(1, ref):
            prod *= b + j
        tb = math.log(prod)
    else:
        tb = math.lgamma(ref + b) - math.lgamma(b)
    return ta + tb + bb_depth


@kernel(overloads="f64*7, f64[1]", cache=True, inline="always", nogil=True)
def _fill_pair_params(rx, ry, e_n, one_me, b_alt, b_ref, inv, out):
    """Precompute site-independent ordered-yield Beta-Binomial constants for one unequal pair ``(rx, ry)``.

    Layout of ``out[14]``:
      0..3:  p10, q10, p01, q01 (clamped to [_PROB_FLOOR, 1 - _PROB_FLOOR])
      4:     inv_eff (0 = binomial, < _BB_LGAMMA_INV_MIN = rising-log, >= _BB_LGAMMA_INV_MIN = lgamma)
      5:     conc_eff (1 / inv_eff if lgamma mode else 0)
      6:     lgamma(conc_eff) if lgamma mode else log(p10)
      7:     lgamma(a10) if lgamma mode else log(q10)
      8:     lgamma(b10) if lgamma mode else log(p01)
      9:     lgamma(a01) if lgamma mode else log(q01)
      10:    lgamma(b01) if lgamma mode else 0
      11..14: a10, b10, a01, b01 (only used in lgamma mode)
    """
    r_max = rx if rx >= ry else ry
    if r_max > 0.0:
        sx = rx / r_max
        sy = ry / r_max
        ax10 = sx * b_alt
        ry10 = sy * b_ref
        den10 = ax10 + ry10
        if den10 > 0.0:
            w10 = ax10 / den10
            v10 = ry10 / den10
        else:
            w10 = b_alt
            v10 = b_ref
        ay01 = sy * b_alt
        rx01 = sx * b_ref
        den01 = ay01 + rx01
        if den01 > 0.0:
            w01 = ay01 / den01
            v01 = rx01 / den01
        else:
            w01 = b_alt
            v01 = b_ref
    else:
        sx = 1.0
        sy = 1.0
        w10 = b_alt
        v10 = b_ref
        w01 = b_alt
        v01 = b_ref
    p10 = w10 * one_me + v10 * e_n
    q10 = v10 * one_me + w10 * e_n
    p01 = w01 * one_me + v01 * e_n
    q01 = v01 * one_me + w01 * e_n
    if p10 < _PROB_FLOOR:
        p10, q10 = _PROB_FLOOR, 1.0 - _PROB_FLOOR
    elif q10 < _PROB_FLOOR:
        q10, p10 = _PROB_FLOOR, 1.0 - _PROB_FLOOR
    if p01 < _PROB_FLOOR:
        p01, q01 = _PROB_FLOOR, 1.0 - _PROB_FLOOR
    elif q01 < _PROB_FLOOR:
        q01, p01 = _PROB_FLOOR, 1.0 - _PROB_FLOOR
    if inv > 0.0:
        if sx == sy:
            inv_eff = inv
        else:
            s_sum = sx + sy
            inv_eff = ((4.0 * sx * sy) / (s_sum * s_sum)) * inv
    else:
        inv_eff = 0.0
    out[0] = p10
    out[1] = q10
    out[2] = p01
    out[3] = q01
    out[4] = inv_eff
    if inv_eff >= _BB_LGAMMA_INV_MIN:
        conc_eff = 1.0 / inv_eff
        a10 = p10 * conc_eff
        b10 = q10 * conc_eff
        a01 = p01 * conc_eff
        b01 = q01 * conc_eff
        out[5] = conc_eff
        out[6] = math.lgamma(conc_eff)
        out[7] = math.lgamma(a10)
        out[8] = math.lgamma(b10)
        out[9] = math.lgamma(a01)
        out[10] = math.lgamma(b01)
        out[11] = a10
        out[12] = b10
        out[13] = a01
        out[14] = b01
    else:
        out[5] = 0.0
        out[6] = math.log(p10)
        out[7] = math.log(q10)
        out[8] = math.log(p01)
        out[9] = math.log(q01)
        out[10] = 0.0
        out[11] = 0.0
        out[12] = 0.0
        out[13] = 0.0
        out[14] = 0.0


@kernel(overloads="i64*2, f64*2, f64[1]", cache=True, inline="always", nogil=True)
def _ordered_yield_gl_from_params(ref, alt, l00, l11, params):
    """Unmixed normalized (g00, g01, g10, g11) from pre-hoisted ``params[15]`` (zero per-site lgamma(a)/lgamma(b))."""
    dp = ref + alt
    if dp <= 0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    inv_eff = params[4]
    if not (inv_eff > 0.0):
        l10 = (0.0 if alt == 0 else alt * params[6]) + (0.0 if ref == 0 else ref * params[7])
        l01 = (0.0 if alt == 0 else alt * params[8]) + (0.0 if ref == 0 else ref * params[9])
    elif inv_eff < _BB_LGAMMA_INV_MIN:
        rd = _rising_log_sum(dp, 1.0, inv_eff)
        l10 = (_rising_log_sum(alt, params[0], inv_eff) + _rising_log_sum(ref, params[1], inv_eff)) - rd
        l01 = (_rising_log_sum(alt, params[2], inv_eff) + _rising_log_sum(ref, params[3], inv_eff)) - rd
    else:
        conc_eff = params[5]
        if dp <= 24:
            prod = conc_eff
            for j in range(1, dp):
                prod *= conc_eff + j
            bb_eff = -math.log(prod)
        else:
            bb_eff = params[6] - math.lgamma(dp + conc_eff)
        a10, b10, a01, b01 = params[11], params[12], params[13], params[14]
        if alt == 0:
            t_a10 = 0.0
            t_a01 = 0.0
        elif alt <= 24:
            p1 = a10
            p2 = a01
            for j in range(1, alt):
                p1 *= a10 + j
                p2 *= a01 + j
            t_a10 = math.log(p1)
            t_a01 = math.log(p2)
        else:
            t_a10 = math.lgamma(alt + a10) - params[7]
            t_a01 = math.lgamma(alt + a01) - params[9]
        if ref == 0:
            t_b10 = 0.0
            t_b01 = 0.0
        elif ref <= 24:
            p1 = b10
            p2 = b01
            for j in range(1, ref):
                p1 *= b10 + j
                p2 *= b01 + j
            t_b10 = math.log(p1)
            t_b01 = math.log(p2)
        else:
            t_b10 = math.lgamma(ref + b10) - params[8]
            t_b01 = math.lgamma(ref + b01) - params[10]
        l10 = t_a10 + t_b10 + bb_eff
        l01 = t_a01 + t_b01 + bb_eff
    top = l00 if l00 >= l11 else l11
    if l10 > top:
        top = l10
    if l01 > top:
        top = l01
    g00 = math.exp(l00 - top)
    g11 = math.exp(l11 - top)
    g10 = math.exp(l10 - top)
    g01 = math.exp(l01 - top)
    norm = (g00 + g11) + 0.5 * (g01 + g10)
    if norm <= 0.0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    inv_norm = 1.0 / norm
    return g00 * inv_norm, g01 * inv_norm, g10 * inv_norm, g11 * inv_norm


@kernel(overloads="i64, i64, f64*9", cache=True, inline="always", nogil=True)
def ordered_yield_het_logs(alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_depth, rx, ry):
    """Ordered heterozygous log-likelihoods ``(l10, l01)`` for founder yields ``(rx, ry)`` with ``h_mix`` scaling.

    ``l10`` is ``(x=ALT, y=REF)`` and ``l01`` is ``(x=REF, y=ALT)``. Scales Beta-Binomial inverse concentration
    by ``h_mix = 4 * rx * ry / (rx + ry)^2`` (1 at equal yields ``rx == ry`` including ``rx == ry == 0``; 0 at
    hemizygous deletion ``rx == 0`` or ``ry == 0`` with unequal yields, so ``l10 == l00`` and ``l01 == l11``
    exactly at ``rx == 0, ry > 0``). Strictly equivariant under ``(rx <-> ry)`` and ``(alt <-> ref, b_alt <-> b_ref)``.
    Callers must pass hoisted ``conc = 1.0 / inv`` and ``bb_depth = lgamma(conc) - lgamma(dp + conc)`` whenever
    ``inv >= _BB_LGAMMA_INV_MIN`` (reused directly when ``rx == ry``; ignored when ``inv < _BB_LGAMMA_INV_MIN``).
    """
    dp = alt + ref
    if dp <= 0:
        return 0.0, 0.0
    # Normalize (rx, ry) by max(rx, ry) so ratios and h_mix stay scale-invariant and continuous down to 1e-300
    # with no _DENOM_FLOOR discontinuity at small equal/unequal yields (D03-65).
    r_max = rx if rx >= ry else ry
    if r_max > 0.0:
        sx = rx / r_max
        sy = ry / r_max
        ax10 = sx * b_alt
        ry10 = sy * b_ref
        den10 = ax10 + ry10
        if den10 > 0.0:
            w10 = ax10 / den10
            v10 = ry10 / den10
        else:
            w10 = b_alt
            v10 = b_ref
        ay01 = sy * b_alt
        rx01 = sx * b_ref
        den01 = ay01 + rx01
        if den01 > 0.0:
            w01 = ay01 / den01
            v01 = rx01 / den01
        else:
            w01 = b_alt
            v01 = b_ref
    else:
        sx = 1.0
        sy = 1.0
        w10 = b_alt
        v10 = b_ref
        w01 = b_alt
        v01 = b_ref
    p10 = w10 * one_me + v10 * e_n
    q10 = v10 * one_me + w10 * e_n
    p01 = w01 * one_me + v01 * e_n
    q01 = v01 * one_me + w01 * e_n

    if inv > 0.0:
        if sx == sy:
            inv_eff = inv
            conc_eff = conc
            bb_eff = bb_depth
        else:
            s_sum = sx + sy
            h_mix = (4.0 * sx * sy) / (s_sum * s_sum)
            inv_eff = h_mix * inv
            if inv_eff >= _BB_LGAMMA_INV_MIN:
                conc_eff = 1.0 / inv_eff
                if dp <= 24:
                    prod = conc_eff
                    for j in range(1, dp):
                        prod *= conc_eff + j
                    bb_eff = -math.log(prod)
                else:
                    bb_eff = math.lgamma(conc_eff) - math.lgamma(dp + conc_eff)
            else:
                conc_eff = 0.0
                bb_eff = 0.0
    else:
        inv_eff = 0.0
        conc_eff = 0.0
        bb_eff = 0.0

    l10 = betabinom_log_pq(alt, ref, p10, q10, inv_eff, conc_eff, bb_eff)
    if sx == sy:
        l01 = l10
    else:
        l01 = betabinom_log_pq(alt, ref, p01, q01, inv_eff, conc_eff, bb_eff)
    return l10, l01


@kernel(overloads="i64, i64, f64*12", cache=True, inline="always", nogil=True)
def ordered_yield_gl_hoisted(ref, alt, e_n, b_alt, b_ref, inv, conc, l00, l11, bb_depth, rx, ry, m0, m2):
    """Normalized 4-state ordered likelihoods (g00, g01, g10, g11) for carrier pair (x, y) using hoisted scalars.

    States (u, v) = (allele on x, allele on y): 00 = hom-REF, 01 = (x=REF, y=ALT), 10 = (x=ALT, y=REF),
    11 = hom-ALT. Normalized on the unordered scale g00 + 0.5*(g01 + g10) + g11 = 1, then mixed with
    optional directional allele-loss rates (m0: ALT loss, m2: REF loss). Strictly 0/1-swap equivariant:
    ``(ref <-> alt, b_alt <-> b_ref, l00 <-> l11, m0 <-> m2)`` swaps ``(g00 <-> g11, g01 <-> g10)``.

    Heterozygote Beta-Binomial overdispersion scales by the haplotype-mixing variance factor
    ``4 * u * (1 - u) = 4 * rx * ry / (rx + ry)^2`` (1 at equal yields ``rx == ry`` for exact continuity
    with standard unordered GLs, and 0 at hemizygous deletion ``rx == 0`` or ``ry == 0`` so ``g10 == g11``
    and ``g01 == g00`` exactly).
    """
    dp = ref + alt
    if dp <= 0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0

    one_me = 1.0 - e_n
    l10, l01 = ordered_yield_het_logs(alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_depth, rx, ry)

    top = l00 if l00 >= l11 else l11
    if l10 > top:
        top = l10
    if l01 > top:
        top = l01
    g00 = math.exp(l00 - top)
    g11 = math.exp(l11 - top)
    g10 = math.exp(l10 - top)
    g01 = math.exp(l01 - top)
    norm = (g00 + g11) + 0.5 * (g01 + g10)
    if norm <= 0.0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    inv_norm = 1.0 / norm
    g00 *= inv_norm
    g11 *= inv_norm
    g10 *= inv_norm
    g01 *= inv_norm

    if m0 > 0.0 or m2 > 0.0:
        keep_m = 1.0 - (m0 + m2)
        loss_term = m0 * g00 + m2 * g11
        g10 = keep_m * g10 + loss_term
        g01 = keep_m * g01 + loss_term
    return g00, g01, g10, g11


@kernel(overloads="i64, i64, f64*17", cache=True, inline="always", nogil=True)
def ordered_yield_mixed_logs(
    ref, alt, e_n, b_alt, b_ref, inv, conc, l00, l11, bb_depth, rx, ry, m0, m2, q0, q2, eps, allele_misread, pair_mass
):
    """Mixed observation log-likelihoods (lg00, lg01, lg10, lg11) under the ordered read-yield channel.

    Applies ordered allele misread ``K_d`` (science.shared.observation.misread_ordered), outlier redraw
    ``eps`` against the latent cohort law ``(q0, q1, q2)`` using the intact equal-yield heterozygote
    likelihood ``g_eq`` on the shared log-likelihood scale (P3-02, matching ``transmission_passages`` and
    ``gauge_fb``), and carrier pair mass ``pair_mass`` (1.0 in phase allele evidence; held-out pair mass w
    in founder refit).
    """
    dp = ref + alt
    if dp <= 0:
        g00 = g01 = g10 = g11 = g_eq = 1.0 / 3.0
    else:
        one_me = 1.0 - e_n
        l10, l01 = ordered_yield_het_logs(alt, ref, e_n, one_me, b_alt, b_ref, inv, conc, bb_depth, rx, ry)
        if rx == ry:
            l_eq = l10
        else:
            p_eq = b_alt * one_me + b_ref * e_n
            q_eq = b_ref * one_me + b_alt * e_n
            l_eq = betabinom_log_pq(alt, ref, p_eq, q_eq, inv, conc, bb_depth)
        top = l00 if l00 >= l11 else l11
        if l10 > top:
            top = l10
        if l01 > top:
            top = l01
        if l_eq > top:
            top = l_eq
        g00 = math.exp(l00 - top)
        g11 = math.exp(l11 - top)
        g10 = math.exp(l10 - top)
        g01 = math.exp(l01 - top)
        g_eq = math.exp(l_eq - top)
        het_scale = 0.5 * (g01 + g10)
        if g_eq > het_scale:
            het_scale = g_eq
        norm = (g00 + g11) + het_scale
        if norm <= 0.0:
            g00 = g01 = g10 = g11 = g_eq = 1.0 / 3.0
        else:
            inv_norm = 1.0 / norm
            g00 *= inv_norm
            g11 *= inv_norm
            g10 *= inv_norm
            g01 *= inv_norm
            g_eq *= inv_norm
            if m0 > 0.0 or m2 > 0.0:
                keep_m = 1.0 - (m0 + m2)
                loss_term = m0 * g00 + m2 * g11
                g10 = keep_m * g10 + loss_term
                g01 = keep_m * g01 + loss_term
                g_eq = keep_m * g_eq + loss_term
    q1 = 1.0 - (q0 + q2)
    if q1 < 0.0:
        q1 = 0.0
    bg = (q0 * g00 + q2 * g11) + q1 * g_eq
    c00, c01, c10, c11 = misread_ordered(g00, g01, g10, g11, allele_misread)
    keep = 1.0 - eps
    wb = (1.0 - pair_mass) * bg
    p00 = pair_mass * (keep * c00 + eps * bg) + wb
    p01 = pair_mass * (keep * c01 + eps * bg) + wb
    p10 = pair_mass * (keep * c10 + eps * bg) + wb
    p11 = pair_mass * (keep * c11 + eps * bg) + wb
    return (
        math.log(p00 if p00 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR),
        math.log(p01 if p01 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR),
        math.log(p10 if p10 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR),
        math.log(p11 if p11 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR),
    )


@dataclass(frozen=True)
class StateYieldTable:
    """Sparse mapping from component release sites to painting-state relative read yields.

    site_slot: int32[m] index into state_rho's second axis for yield-active release sites, or -1 on
        inactive sites (memory O(m) regardless of K).
    active_cols: int64[A_m] ascending release-site indices where site_slot >= 0.
    state_rho: float64[S, A_m] loss-clamped relative read yields in [YIELD_RHO_FLOOR, 1.0] for every
        painting state at the A_m active release sites (BACKGROUND state stays 1.0).
    """

    site_slot: NDArray[np.int32]
    active_cols: NDArray[np.int64]
    state_rho: NDArray[np.float64]

    def __post_init__(self) -> None:
        for name in ("site_slot", "active_cols", "state_rho"):
            arr = np.ascontiguousarray(getattr(self, name))
            view = arr.view()
            view.flags.writeable = False
            object.__setattr__(self, name, view)

    @property
    def n_active(self) -> int:
        return int(len(self.active_cols))


@dataclass(frozen=True)
class PhaseYieldContext:
    """Compact per-component sparse read-yield bundle for family phase (strictly O(N * A_m) memory).

    table: StateYieldTable mapping component release sites 0..m-1 to active slots 0..A_m-1 and state yields.
    counts_active: int32[N, A_m, 2] raw (REF, ALT) read counts gathered ONLY at table.active_cols.
    error: float64[N] per-sample base error rates from the deployed read model.
    het: float64[N] per-sample heterozygote ALT read means from the deployed read model.
    inverse: float shared Beta-Binomial inverse concentration from the deployed read model.
    corrected: float64[N] QC-A correction mass. Only the remaining fraction uses raw ordered yield.
    """

    table: StateYieldTable
    counts_active: NDArray[np.int32]
    error: NDArray[np.float64]
    het: NDArray[np.float64]
    inverse: float
    corrected: NDArray[np.float64]

    def __post_init__(self) -> None:
        for name, dtype in (
            ("counts_active", np.int32),
            ("error", np.float64),
            ("het", np.float64),
            ("corrected", np.float64),
        ):
            arr = np.ascontiguousarray(getattr(self, name), dtype=dtype)
            view = arr.view()
            view.flags.writeable = False
            object.__setattr__(self, name, view)


def build_state_yield_table(
    yield_sites: np.ndarray | None,
    yield_rho: np.ndarray | None,
    panel_columns: np.ndarray,
    state_classes: tuple[tuple[int, ...], ...],
    n_states: int,
    *,
    exclude_cols: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
) -> StateYieldTable | None:
    """Project sparse component-panel founder yields onto a component's release sites and painting states.

    ``yield_sites`` int64[A] ascending component-panel column indices; ``yield_rho`` float64[K, A]
    loss-clamped founder yields; ``panel_columns`` int64[m] panel column index of each release site;
    ``state_classes`` tuple of founder-row tuples for the named painting states; ``n_states`` total states S.
    Optional ``exclude_cols`` (int64 release-site indices) and ``exclude_mask`` (bool[m]) drop sites handled
    by an alternative site-level observation model (such as family phase ``site_error``) so models are never
    mixed. Returns None when no release site remains yield-active (zero cost on clean contigs or legacy records).
    """
    if yield_sites is None or yield_rho is None or len(yield_sites) == 0:
        return None
    panel_cols = np.asarray(panel_columns, dtype=np.int64)
    m = len(panel_cols)
    if m == 0 or n_states <= 0:
        return None
    y_sites = np.asarray(yield_sites, dtype=np.int64)
    y_rho = np.asarray(yield_rho, dtype=np.float64)
    pos = np.searchsorted(y_sites, panel_cols)
    matched = pos < len(y_sites)
    matched[matched] = y_sites[pos[matched]] == panel_cols[matched]
    if exclude_mask is not None:
        ex_mask = np.asarray(exclude_mask, dtype=np.bool_)
        if ex_mask.shape != (m,):
            raise ValueError(f"exclude_mask shape {ex_mask.shape} does not match release sites ({m},)")
        matched &= ~ex_mask
    if exclude_cols is not None and len(exclude_cols):
        ex_cols = np.asarray(exclude_cols, dtype=np.int64)
        valid_ex = ex_cols[(ex_cols >= 0) & (ex_cols < m)]
        matched[valid_ex] = False
    active_cols = np.flatnonzero(matched).astype(np.int64)
    if len(active_cols) == 0:
        return None

    site_slot = np.full(m, -1, dtype=np.int32)
    site_slot[active_cols] = np.arange(len(active_cols), dtype=np.int32)
    rho_sub = y_rho[:, pos[active_cols]]
    n_founders = y_rho.shape[0]
    state_rho = np.ones((int(n_states), len(active_cols)), dtype=np.float64)
    for st_i, members in enumerate(state_classes):
        if st_i >= n_states:
            break
        valid = [int(r) for r in members if 0 <= int(r) < n_founders]
        if len(valid) == 1:
            state_rho[st_i] = rho_sub[valid[0]]
        elif len(valid) > 1:
            state_rho[st_i] = rho_sub[valid].mean(axis=0)
    return StateYieldTable(site_slot=site_slot, active_cols=active_cols, state_rho=state_rho)


def sample_read_scalars(error: np.ndarray, het: np.ndarray):
    """Precompute frozen per-sample read scalars (err, log_e, log_1me, b_alt, b_ref) for hoisted yield kernels."""
    err = np.clip(np.asarray(error, dtype=np.float64), _PROB_FLOOR, 1.0 - _PROB_FLOOR)
    het_a = np.asarray(het, dtype=np.float64)
    log_e = np.log(err)
    log_1me = np.log1p(-err)
    span = 1.0 - 2.0 * err
    safe = span > _PROB_FLOOR
    b_alt = np.where(safe, (het_a - err) / np.where(safe, span, 1.0), 0.5)
    b_ref = np.where(safe, ((1.0 - het_a) - err) / np.where(safe, span, 1.0), 0.5)
    low = b_alt <= 0.0
    high = b_ref <= 0.0
    b_alt = np.where(low, 0.0, np.where(high, 1.0, b_alt))
    b_ref = np.where(low, 1.0, np.where(high, 0.0, b_ref))
    return (
        _frozen(err, np.float64),
        _frozen(log_e, np.float64),
        _frozen(log_1me, np.float64),
        _frozen(b_alt, np.float64),
        _frozen(b_ref, np.float64),
    )


@kernel(
    overloads=(
        "f64[2], i64[2]:ro, i64[2]:ro, i64[1]:ro, i8[2]:ro, f32[3]:ro|f64[3]:ro, i32[3]:ro, f64[3]:ro, f64[1]:ro, "
        "f64[1]:ro, i64[1]:ro, f64[2]:ro, f64[1]:ro*5, f64, f64[1]:ro, f64[1]:ro, f64, f64"
    ),
    cache=True, parallel=True, nogil=True,
)
def _patch_allele_evidence_yield(
    evidence,
    X0,
    X1,
    site_bin,
    alleles,
    site_gl,
    counts_active,
    cohort_active,
    founder_weights,
    corrected,
    active_cols,
    state_rho,
    err,
    log_e,
    log_1me,
    b_alt,
    b_ref,
    inverse,
    m0_active,
    m2_active,
    eps,
    allele_misread,
):
    """Recompute evidence[:, s] for each active column s = active_cols[idx] under the ordered read-yield channel.

    Takes sparse ``counts_active`` int32[N, A_m, 2] and ``cohort_active`` float64[N, A_m, 2] so callers never
    materialise full [N, m, 2] arrays. Parallel over active columns with fixed 0..N-1 sample summation order.
    """
    n_samples = X0.shape[0]
    n_states = alleles.shape[0]
    n_active = active_cols.shape[0]
    keep = 1.0 - eps
    use_lgamma = inverse >= _BB_LGAMMA_INV_MIN
    conc = 1.0 / inverse if use_lgamma else 0.0
    lgamma_conc = math.lgamma(conc) if use_lgamma else 0.0

    for idx in prange(n_active):
        s = active_cols[idx]
        b = site_bin[s]
        m0s = m0_active[idx]
        m2s = m2_active[idx]
        for x in range(n_states):
            evidence[x, s] = 0.0
        for n in range(n_samples):
            if founder_weights[n] <= 0.0:
                continue
            l0 = X0[n, b]
            l1 = X1[n, b]
            if l0 < 0 or l0 >= n_states or l1 < 0 or l1 >= n_states:
                continue
            a0 = alleles[l0, s]
            a1 = alleles[l1, s]
            same = l0 == l1
            v0 = (a0 >= 0) and (same or (a1 >= 0))
            v1 = (a1 >= 0) and (a0 >= 0) and (not same)
            if not v0 and not v1:
                continue
            q0 = cohort_active[n, idx, 0]
            q2 = cohort_active[n, idx, 1]
            rx = state_rho[l0, idx]
            ry = state_rho[l1, idx]
            diff = abs(rx - ry)
            need_ord = (corrected[n] < 1.0) and (diff > YIELD_DIFF_TOLERANCE)
            ord_w = 0.0
            if need_ord:
                if diff >= 10.0 * YIELD_DIFF_TOLERANCE:
                    ord_w = 1.0
                else:
                    u_w = (diff - YIELD_DIFF_TOLERANCE) / (9.0 * YIELD_DIFF_TOLERANCE)
                    ord_w = u_w * u_w * (3.0 - 2.0 * u_w)
            ord_w *= 1.0 - corrected[n]
            if ord_w > 0.0:
                ref = np.int64(counts_active[n, idx, 0])
                alt = np.int64(counts_active[n, idx, 1])
                dp = ref + alt
                l00 = alt * log_e[n] + ref * log_1me[n]
                l11 = ref * log_e[n] + alt * log_1me[n]
                bb_depth = (lgamma_conc - math.lgamma(dp + conc)) if (use_lgamma and dp > 0) else 0.0
                lg00, lg01, lg10, lg11 = ordered_yield_mixed_logs(
                    ref, alt, err[n], b_alt[n], b_ref[n], inverse, conc, l00, l11, bb_depth,
                    rx, ry, m0s, m2s, q0, q2, eps, allele_misread, 1.0,
                )
                e0_ord = (lg11 - lg01) if a1 >= 1 else (lg10 - lg00)
                e1_ord = (lg11 - lg10) if a0 >= 1 else (lg01 - lg00)
            else:
                e0_ord = 0.0
                e1_ord = 0.0
            if ord_w < 1.0:
                g0 = float(site_gl[n, s, 0])
                g1 = float(site_gl[n, s, 1])
                g2 = float(site_gl[n, s, 2])
                q1 = 1.0 - (q0 + q2)
                if q1 < 0.0:
                    q1 = 0.0
                bg = (q0 * g0 + q2 * g2) + q1 * g1
                t0, t1, t2 = misread_unordered(g0, g1, g2, allele_misread)
                p0 = keep * t0 + eps * bg
                p1 = keep * t1 + eps * bg
                p2 = keep * t2 + eps * bg
                lg0 = math.log(p0 if p0 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
                lg1 = math.log(p1 if p1 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
                lg2 = math.log(p2 if p2 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
                upper = lg2 - lg1
                lower = lg1 - lg0
                e0_un = (lg2 - lg0) if same else (upper if a1 >= 1 else lower)
                e1_un = upper if a0 >= 1 else lower
                if ord_w > 0.0:
                    e0 = (1.0 - ord_w) * e0_un + ord_w * e0_ord
                    e1 = (1.0 - ord_w) * e1_un + ord_w * e1_ord
                else:
                    e0 = e0_un
                    e1 = e1_un
            else:
                e0 = e0_ord
                e1 = e1_ord
            if v0:
                evidence[l0, s] += founder_weights[n] * e0
            if v1:
                evidence[l1, s] += founder_weights[n] * e1


def _gather_counts_active(counts, active_cols: np.ndarray, m: int, count_columns: np.ndarray | None) -> np.ndarray:
    cols = active_cols if count_columns is None else np.asarray(count_columns, dtype=np.int64)[active_cols]
    if hasattr(counts, "gather"):
        return np.asarray(counts.gather(slice(None), cols), dtype=np.int32)
    arr = np.asarray(counts, dtype=np.int32)
    if count_columns is None and arr.shape[1] == len(active_cols) and len(active_cols) != m:
        return arr
    return arr[:, cols]


def _gather_cohort_active(cohort_laws, active_cols: np.ndarray, m: int, cohort_columns: np.ndarray | None) -> np.ndarray:
    cols = active_cols if cohort_columns is None else np.asarray(cohort_columns, dtype=np.int64)[active_cols]
    if isinstance(cohort_laws, np.ndarray):
        if cohort_columns is None and cohort_laws.shape[1] == len(active_cols) and len(active_cols) != m:
            out = np.asarray(cohort_laws, dtype=np.float64)
        else:
            out = np.asarray(cohort_laws[:, cols], dtype=np.float64)
    else:
        out = np.asarray(gather_laws(cohort_laws, cols), dtype=np.float64)
    if out.shape[2] == 3:
        out = out[..., (0, 2)]
    return out


def patch_allele_evidence_yield(
    evidence: np.ndarray,
    X: np.ndarray,
    site_bin: np.ndarray,
    alleles: np.ndarray,
    site_gl: np.ndarray,
    counts,
    cohort_laws,
    excluded: np.ndarray,
    corrected: np.ndarray,
    yield_table: StateYieldTable | None,
    error: np.ndarray,
    het: np.ndarray,
    inverse: float,
    eps: float,
    *,
    allele_misread: float = 0.0,
    site_miss: np.ndarray | None = None,
    count_columns: np.ndarray | None = None,
    cohort_columns: np.ndarray | None = None,
    founder_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Patch carrier evidence ``evidence`` float64[S, m] in place on yield-active sites (for Pass 2 phase).

    Inactive sites remain bit-identical to standard allele_evidence. ``counts`` may be a dense int32[N, m, 2],
    a pre-gathered int32[N, A_m, 2], or a lazy ``PairArray``; ``cohort_laws`` may be a dense float64[N, m, 2],
    a pre-gathered float64[N, A_m, 2], or a lazy ``CohortColumns`` / ``PaintingCohort``. Only the sparse
    ``yield_table.active_cols`` columns are gathered (using optional ``count_columns`` / ``cohort_columns`` maps
    when the source uses contig-wide column indices).
    """
    if yield_table is None or yield_table.n_active == 0 or evidence.shape[1] == 0:
        return evidence
    m = evidence.shape[1]
    active_cols = yield_table.active_cols
    counts_active = _gather_counts_active(counts, active_cols, m, count_columns)
    cohort_active = _gather_cohort_active(cohort_laws, active_cols, m, cohort_columns)
    if site_miss is not None:
        sm = np.asarray(site_miss, dtype=np.float64)[active_cols]
        m0_active = _frozen(np.maximum(sm, 0.0), np.float64)
        m2_active = _frozen(np.maximum(-sm, 0.0), np.float64)
    else:
        zeros = _frozen(np.zeros(len(active_cols), dtype=np.float64), np.float64)
        m0_active = zeros
        m2_active = zeros
    err_f, log_e, log_1me, b_alt, b_ref = sample_read_scalars(error, het)
    gl_dtype = np.float32 if np.asarray(site_gl).dtype == np.float32 else np.float64
    with bounded_team(len(active_cols)):
        _patch_allele_evidence_yield(
            evidence,
            _frozen(X[:, 0, :], np.int64),
            _frozen(X[:, 1, :], np.int64),
            _frozen(site_bin, np.int64),
            _frozen(alleles, np.int8),
            _frozen(site_gl, gl_dtype),
            _frozen(counts_active, np.int32),
            _frozen(cohort_active, np.float64),
            _frozen(np.where(excluded, 0.0, 1.0 if founder_weights is None else founder_weights), np.float64),
            _frozen(corrected, np.float64),
            _frozen(active_cols, np.int64),
            _frozen(yield_table.state_rho, np.float64),
            err_f,
            log_e,
            log_1me,
            b_alt,
            b_ref,
            float(inverse),
            m0_active,
            m2_active,
            float(eps),
            float(allele_misread),
        )
    return evidence


@kernel(
    overloads=(
        "f64[1], f64[1], i64[1]:ro, i64[1]:ro, i8[2]:ro, i32[2]:ro, f64[2]:ro, i32[1]:ro, f64[2]:ro, f64*7, "
        "f64[1]:ro, f64[1]:ro, f64, f64"
    ),
    cache=True, nogil=True,
)
def _sample_yield_carrier_terms(
    e0,
    e1,
    labels0,
    labels1,
    alleles,
    counts_active,
    cohort,
    site_slot,
    state_rho,
    err_n,
    log_e_n,
    log_1me_n,
    b_alt_n,
    b_ref_n,
    inverse,
    clean_weight,
    m0_win,
    m2_win,
    eps,
    allele_misread,
):
    """Overwrite one sample's own carrier terms (e0[i], e1[i]) on window sites with site_slot[i] >= 0 and |rx - ry| > tol.

    Indexes sparse ``counts_active`` int32[A_m, 2] by ``slot = site_slot[i]`` and window-local ``m0_win``/``m2_win``
    (empty length-0 arrays when no site_miss is supplied, else length ``width`` indexed by ``i``) so windowed callers
    never allocate O(N * m) or O(A_m) buffers per call.
    """
    n_states = alleles.shape[0]
    width = site_slot.shape[0]
    has_miss = m0_win.shape[0] > 0
    use_lgamma = inverse >= _BB_LGAMMA_INV_MIN
    conc = 1.0 / inverse if use_lgamma else 0.0
    lgamma_conc = math.lgamma(conc) if use_lgamma else 0.0

    for i in range(width):
        slot = site_slot[i]
        if slot < 0:
            continue
        l0 = labels0[i]
        l1 = labels1[i]
        if l0 < 0 or l0 >= n_states or l1 < 0 or l1 >= n_states:
            continue
        rx = state_rho[l0, slot]
        ry = state_rho[l1, slot]
        diff = abs(rx - ry)
        if diff <= YIELD_DIFF_TOLERANCE:
            continue
        if diff >= 10.0 * YIELD_DIFF_TOLERANCE:
            ord_w = 1.0
        else:
            u_w = (diff - YIELD_DIFF_TOLERANCE) / (9.0 * YIELD_DIFF_TOLERANCE)
            ord_w = u_w * u_w * (3.0 - 2.0 * u_w)
        ord_w *= clean_weight
        a0 = alleles[l0, i]
        a1 = alleles[l1, i]
        same = l0 == l1
        if a0 < 0 or (not same and a1 < 0):
            continue
        ref = np.int64(counts_active[slot, 0])
        alt = np.int64(counts_active[slot, 1])
        dp = ref + alt
        l00 = alt * log_e_n + ref * log_1me_n
        l11 = ref * log_e_n + alt * log_1me_n
        bb_depth = (lgamma_conc - math.lgamma(dp + conc)) if (use_lgamma and dp > 0) else 0.0
        m0s = m0_win[i] if has_miss else 0.0
        m2s = m2_win[i] if has_miss else 0.0
        lg00, lg01, lg10, lg11 = ordered_yield_mixed_logs(
            ref, alt, err_n, b_alt_n, b_ref_n, inverse, conc, l00, l11, bb_depth,
            rx, ry, m0s, m2s, cohort[i, 0], cohort[i, 2],
            eps, allele_misread, 1.0,
        )
        e0_ord = (lg11 - lg01) if a1 >= 1 else (lg10 - lg00)
        e1_ord = (lg11 - lg10) if a0 >= 1 else (lg01 - lg00)
        if ord_w >= 1.0:
            e0[i] = e0_ord
            e1[i] = e1_ord
        else:
            e0[i] = (1.0 - ord_w) * e0[i] + ord_w * e0_ord
            e1[i] = (1.0 - ord_w) * e1[i] + ord_w * e1_ord


def _active_miss_vectors(
    site_miss: np.ndarray | None,
    site_miss_active: np.ndarray | None,
    slot_a: np.ndarray,
    n_active: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return read-only window-local (m0, m2) miss-rate vectors, or shared empty float64[0] when both inputs are None."""
    if site_miss is not None and site_miss_active is not None:
        raise ValueError("pass at most one of site_miss (window-length) or site_miss_active (active-length)")
    if site_miss is None and site_miss_active is None:
        return _EMPTY_F64, _EMPTY_F64
    width = len(slot_a)
    if site_miss_active is not None:
        sm_act = np.asarray(site_miss_active, dtype=np.float64)
        if sm_act.shape != (n_active,):
            raise ValueError(f"site_miss_active shape {sm_act.shape} does not match ({n_active},)")
        m0 = np.zeros(width, dtype=np.float64)
        m2 = np.zeros(width, dtype=np.float64)
        act = slot_a >= 0
        vals = sm_act[slot_a[act]]
        m0[act] = np.maximum(vals, 0.0)
        m2[act] = np.maximum(-vals, 0.0)
        return _frozen(m0, np.float64), _frozen(m2, np.float64)
    sm = np.asarray(site_miss, dtype=np.float64)
    if sm.shape != (width,):
        raise ValueError(f"site_miss shape {sm.shape} does not match window ({width},)")
    return _frozen(np.maximum(sm, 0.0), np.float64), _frozen(np.maximum(-sm, 0.0), np.float64)


def sample_yield_carrier_terms(
    e0: np.ndarray,
    e1: np.ndarray,
    labels: np.ndarray,
    alleles: np.ndarray,
    counts_active: np.ndarray,
    cohort: np.ndarray,
    site_slot: np.ndarray | None,
    state_rho: np.ndarray | None,
    error: float,
    het: float,
    inverse: float,
    eps: float,
    *,
    allele_misread: float = 0.0,
    site_miss: np.ndarray | None = None,
    site_miss_active: np.ndarray | None = None,
    corrected: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Patch one sample's own-term vectors (e0, e1) in place on yield-active sites of a window (own_terms).

    ``site_slot`` is the window slice ``yield_table.site_slot[left:right]``; ``state_rho`` [S, A_m] and
    ``counts_active`` [A_m, 2] are unsliced sparse active-site arrays indexed by ``slot = site_slot[i]``;
    ``labels`` [2, w], ``alleles`` [S, w], ``cohort`` [w, 3], and optional ``site_miss`` [w] are window-sliced
    (or pass unsliced ``site_miss_active`` [A_m] instead of ``site_miss``). Returns immediately with zero work
    when ``corrected`` reaches one or no site in the window has ``site_slot >= 0``.
    """
    if corrected >= 1.0 or site_slot is None or state_rho is None or len(e0) == 0:
        return e0, e1
    slot_a = np.asarray(site_slot, dtype=np.int32)
    if not np.any(slot_a >= 0):
        return e0, e1
    n_active = int(state_rho.shape[1])
    cnt_a = np.asarray(counts_active, dtype=np.int32)
    if cnt_a.shape != (n_active, 2):
        raise ValueError(f"counts_active shape {cnt_a.shape} does not match ({n_active}, 2)")
    m0_act, m2_act = _active_miss_vectors(site_miss, site_miss_active, slot_a, n_active)
    err_c = min(max(float(error), _PROB_FLOOR), 1.0 - _PROB_FLOOR)
    log_e_n = math.log(err_c)
    log_1me_n = math.log1p(-err_c)
    b_alt_n, b_ref_n = library_allele_balance(err_c, float(het))
    _sample_yield_carrier_terms(
        e0,
        e1,
        _frozen(labels[0], np.int64),
        _frozen(labels[1], np.int64),
        _frozen(alleles, np.int8),
        _frozen(cnt_a, np.int32),
        _frozen(cohort, np.float64),
        _frozen(slot_a, np.int32),
        _frozen(state_rho, np.float64),
        err_c,
        log_e_n,
        log_1me_n,
        float(b_alt_n),
        float(b_ref_n),
        float(inverse),
        1.0 - float(corrected),
        m0_act,
        m2_act,
        float(eps),
        float(allele_misread),
    )
    return e0, e1


@kernel(
    overloads=(
        "f64[2], f64[3]:ro, i64[1]:ro, i8[2]:ro, f32[2]:ro|f64[2]:ro, f64[2]:ro, f64, f64[2]:ro, i64[2]:ro, "
        "f64[2]:ro, f64, i32[1]:ro, f64[2]:ro, i32[2]:ro, f64*7, f64[1]:ro, f64[1]:ro"
    ),
    cache=True, nogil=True,
)
def _patch_site_posteriors_yield(
    out,
    post,
    local_bin,
    alleles,
    gl,
    cohort,
    epsilon,
    flips,
    own_state,
    own_flip,
    allele_misread,
    site_slot,
    state_rho,
    counts_active,
    err_n,
    log_e_n,
    log_1me_n,
    b_alt_n,
    b_ref_n,
    inverse,
    clean_weight,
    m0_win,
    m2_win,
):
    """Overwrite ONLY yield-active sites (site_slot[i] >= 0) in out[4, w] with exact ordered-yield posteriors.

    Indexes sparse ``counts_active`` int32[A_m, 2] by ``slot = site_slot[i]`` and window-local ``m0_win``/``m2_win``
    (empty length-0 arrays when no site_miss is supplied, else length ``width`` indexed by ``i``) so windowed callers
    never allocate O(N * m) or O(A_m) buffers per call. Hoists per-sample log errors and per-(sample, site)
    homozygote / Beta-Binomial depth constants, and deduplicates distinct (rho_x, rho_y) pairs with exact (x, y) <-> (y, x)
    swap symmetry. Inactive sites remain bit-identical to release_kernels.site_posteriors.
    """
    n_states = post.shape[1]
    width = local_bin.shape[0]
    has_miss = m0_win.shape[0] > 0
    e_hom = 1.0 - math.sqrt(1.0 - epsilon)
    a_stay = 1.0 - e_hom
    a_stay2 = a_stay * a_stay
    d = allele_misread

    flip = np.empty(n_states, dtype=np.float64)
    uniq_rho = np.empty(n_states, dtype=np.float64)
    rho_id = np.empty(n_states, dtype=np.int32)
    cache_stamp = np.full((n_states, n_states), -1, dtype=np.int32)
    cache_gl = np.empty((n_states, n_states, 4), dtype=np.float64)
    pair_params = np.empty((n_states, n_states, 15), dtype=np.float64)
    pair_stamp = np.full((n_states, n_states), -1, dtype=np.int32)
    run_sites = np.empty(width, dtype=np.int32)
    run_keys = np.empty(width, dtype=np.int64)
    one_me = 1.0 - err_n
    run_id = np.int32(0)
    ra_stamp = np.int32(0)

    # Process active sites in maximal contiguous runs sharing identical state_rho[:, slot],
    # sorting each multi-site run by (ref, alt) so repeated (ref, alt) count pairs reuse cache_gl
    # and per-(ux, uy) Beta-Binomial constants with zero redundant lgamma calls (exact bit-for-bit).
    pos = 0
    while pos < width:
        slot0 = site_slot[pos]
        if slot0 < 0:
            pos += 1
            continue
        run_len = 0
        run_sites[run_len] = np.int32(pos)
        r0 = np.int64(counts_active[slot0, 0])
        a0 = np.int64(counts_active[slot0, 1])
        run_keys[run_len] = (r0 << np.int64(32)) | a0
        run_len += 1
        nxt = pos + 1
        while nxt < width:
            sn = site_slot[nxt]
            if sn < 0:
                nxt += 1
                continue
            same_rho = True
            for x in range(n_states):
                if state_rho[x, sn] != state_rho[x, slot0]:
                    same_rho = False
                    break
            if not same_rho:
                break
            run_sites[run_len] = np.int32(nxt)
            rn = np.int64(counts_active[sn, 0])
            an = np.int64(counts_active[sn, 1])
            run_keys[run_len] = (rn << np.int64(32)) | an
            run_len += 1
            nxt += 1
        pos = nxt

        # Collect distinct rho values once for the entire constant-rho run.
        n_uniq = 0
        for x in range(n_states):
            rx = state_rho[x, slot0]
            found = -1
            for u in range(n_uniq):
                if uniq_rho[u] == rx:
                    found = u
                    break
            if found < 0:
                found = n_uniq
                uniq_rho[n_uniq] = rx
                n_uniq += 1
            rho_id[x] = found
        if n_uniq <= 1:
            continue

        run_id += np.int32(1)
        if run_len > 1:
            order = np.argsort(run_keys[:run_len], kind="mergesort")
        else:
            order = np.zeros(1, dtype=np.int64)
        prev_key = np.int64(-1)

        for kk in range(run_len):
            ord_idx = order[kk]
            i = int(run_sites[ord_idx])
            key_i = run_keys[ord_idx]
            if key_i != prev_key:
                ra_stamp += np.int32(1)
                prev_key = key_i
            slot = site_slot[i]
            b = local_bin[i]
            out[0, i] = 0.0
            out[1, i] = 0.0
            out[2, i] = 0.0
            out[3, i] = 0.0
            g0 = float(gl[i, 0])
            g1 = float(gl[i, 1])
            g2 = float(gl[i, 2])
            q1 = cohort[i, 1]
            q2 = cohort[i, 2]
            pi1 = q2 + 0.5 * q1
            pi0 = 1.0 - pi1
            ref = np.int64(counts_active[slot, 0])
            alt = np.int64(counts_active[slot, 1])
            l00 = alt * log_e_n + ref * log_1me_n
            l11 = ref * log_e_n + alt * log_1me_n
            m0s = m0_win[i] if has_miss else 0.0
            m2s = m2_win[i] if has_miss else 0.0

            for x in range(n_states):
                flip[x] = flips[x, i]
            for t in range(2):
                st = own_state[t, i]
                if st >= 0:
                    flip[st] = own_flip[t, i]

            t0, t1, t2 = misread_unordered(g0, g1, g2, d)

            for x in range(n_states):
                ax = alleles[x, i]
                if ax < 0:
                    continue
                dx = flip[x]
                f1x = dx if ax == 0 else (1.0 - dx)
                f0x = 1.0 - f1x
                h00 = a_stay * f0x + e_hom * pi0
                h01 = a_stay * f1x + e_hom * pi1
                ux = rho_id[x]
                rx = uniq_rho[ux]
                for y in range(n_states):
                    ay = alleles[y, i]
                    if ay < 0:
                        continue
                    p = post[b, x, y]
                    if p <= 0.0:
                        continue
                    dy = flip[y]
                    f1y = dy if ay == 0 else (1.0 - dy)
                    f0y = 1.0 - f1y
                    h10 = a_stay * f0y + e_hom * pi0
                    h11 = a_stay * f1y + e_hom * pi1
                    uy = rho_id[y]
                    ry = uniq_rho[uy]
                    diff = abs(rx - ry)
                    if ux != uy and diff > YIELD_DIFF_TOLERANCE:
                        if cache_stamp[ux, uy] != ra_stamp:
                            if pair_stamp[ux, uy] != run_id:
                                _fill_pair_params(rx, ry, err_n, one_me, b_alt_n, b_ref_n, inverse, pair_params[ux, uy])
                                pair_stamp[ux, uy] = run_id
                                _fill_pair_params(ry, rx, err_n, one_me, b_alt_n, b_ref_n, inverse, pair_params[uy, ux])
                                pair_stamp[uy, ux] = run_id
                            g00, g01, g10, g11 = _ordered_yield_gl_from_params(ref, alt, l00, l11, pair_params[ux, uy])
                            cache_gl[ux, uy, 0] = g00
                            cache_gl[ux, uy, 1] = g01
                            cache_gl[ux, uy, 2] = g10
                            cache_gl[ux, uy, 3] = g11
                            cache_stamp[ux, uy] = ra_stamp
                            cache_gl[uy, ux, 0] = g00
                            cache_gl[uy, ux, 1] = g10
                            cache_gl[uy, ux, 2] = g01
                            cache_gl[uy, ux, 3] = g11
                            cache_stamp[uy, ux] = ra_stamp
                        else:
                            g00 = cache_gl[ux, uy, 0]
                            g01 = cache_gl[ux, uy, 1]
                            g10 = cache_gl[ux, uy, 2]
                            g11 = cache_gl[ux, uy, 3]
                        if m0s > 0.0 or m2s > 0.0:
                            keep_m = 1.0 - (m0s + m2s)
                            loss_term = m0s * g00 + m2s * g11
                            g10 = keep_m * g10 + loss_term
                            g01 = keep_m * g01 + loss_term
                        ord_w = clean_weight
                        if diff < 10.0 * YIELD_DIFF_TOLERANCE:
                            u_w = (diff - YIELD_DIFF_TOLERANCE) / (9.0 * YIELD_DIFF_TOLERANCE)
                            ord_w *= u_w * u_w * (3.0 - 2.0 * u_w)
                        if ord_w < 1.0:
                            g00 = (1.0 - ord_w) * g0 + ord_w * g00
                            g01 = (1.0 - ord_w) * g1 + ord_w * g01
                            g10 = (1.0 - ord_w) * g1 + ord_w * g10
                            g11 = (1.0 - ord_w) * g2 + ord_w * g11
                        if d == 0.0:
                            w00 = h00 * h10 * g00
                            w01 = h00 * h11 * g01
                            w10 = h01 * h10 * g10
                            w11 = h01 * h11 * g11
                        else:
                            c00, c01, c10, c11 = misread_ordered(g00, g01, g10, g11, d)
                            l00_p = a_stay2 * f0x * f0y
                            l01_p = a_stay2 * f0x * f1y
                            l10_p = a_stay2 * f1x * f0y
                            l11_p = a_stay2 * f1x * f1y
                            w00 = l00_p * c00 + (h00 * h10 - l00_p) * g00
                            w01 = l01_p * c01 + (h00 * h11 - l01_p) * g01
                            w10 = l10_p * c10 + (h01 * h10 - l10_p) * g10
                            w11 = l11_p * c11 + (h01 * h11 - l11_p) * g11
                    else:
                        if d == 0.0:
                            w00 = h00 * h10 * g0
                            w01 = h00 * h11 * g1
                            w10 = h01 * h10 * g1
                            w11 = h01 * h11 * g2
                        else:
                            l00_p = a_stay2 * f0x * f0y
                            l01_p = a_stay2 * f0x * f1y
                            l10_p = a_stay2 * f1x * f0y
                            l11_p = a_stay2 * f1x * f1y
                            w00 = l00_p * t0 + (h00 * h10 - l00_p) * g0
                            w01 = l01_p * t1 + (h00 * h11 - l01_p) * g1
                            w10 = l10_p * t1 + (h01 * h10 - l10_p) * g1
                            w11 = l11_p * t2 + (h01 * h11 - l11_p) * g2
                    z = (w00 + w11) + (w01 + w10)
                    if z <= 0.0:
                        continue
                    scale = p / z
                    out[0, i] += scale * w00
                    out[1, i] += scale * w01
                    out[2, i] += scale * w10
                    out[3, i] += scale * w11


def patch_site_posteriors_yield(
    out: np.ndarray,
    post: np.ndarray,
    local_bin: np.ndarray,
    alleles: np.ndarray,
    gl: np.ndarray,
    cohort: np.ndarray,
    epsilon: float,
    flips: tuple[np.ndarray, np.ndarray, np.ndarray],
    allele_misread: float,
    site_slot: np.ndarray | None,
    state_rho: np.ndarray | None,
    counts_active: np.ndarray,
    error: float,
    het: float,
    inverse: float,
    *,
    site_miss: np.ndarray | None = None,
    site_miss_active: np.ndarray | None = None,
    corrected: float = 0.0,
) -> np.ndarray:
    """Patch site posteriors ``out`` float64[4, w] in place on yield-active sites (release & switch zones).

    ``site_slot`` is the window slice ``yield_table.site_slot[left:right]``; ``state_rho`` [S, A_m] and
    ``counts_active`` [A_m, 2] are unsliced sparse active-site arrays indexed by ``slot = site_slot[i]``;
    optional ``site_miss`` [w] is window-sliced (or pass unsliced ``site_miss_active`` [A_m] instead of
    ``site_miss``). Returns ``out`` immediately with zero work when ``corrected`` reaches one or no site in the
    window has ``site_slot >= 0``.
    """
    if corrected >= 1.0 or site_slot is None or state_rho is None or len(local_bin) == 0:
        return out
    slot_a = np.asarray(site_slot, dtype=np.int32)
    if not np.any(slot_a >= 0):
        return out
    n_active = int(state_rho.shape[1])
    cnt_a = np.asarray(counts_active, dtype=np.int32)
    if cnt_a.shape != (n_active, 2):
        raise ValueError(f"counts_active shape {cnt_a.shape} does not match ({n_active}, 2)")
    m0_act, m2_act = _active_miss_vectors(site_miss, site_miss_active, slot_a, n_active)
    err_c = min(max(float(error), _PROB_FLOOR), 1.0 - _PROB_FLOOR)
    log_e_n = math.log(err_c)
    log_1me_n = math.log1p(-err_c)
    b_alt_n, b_ref_n = library_allele_balance(err_c, float(het))
    gl_dtype = np.float32 if np.asarray(gl).dtype == np.float32 else np.float64
    _patch_site_posteriors_yield(
        out,
        _frozen(post, np.float64),
        _frozen(local_bin, np.int64),
        _frozen(alleles, np.int8),
        _frozen(gl, gl_dtype),
        _frozen(cohort, np.float64),
        float(epsilon),
        _frozen(flips[0], np.float64),
        _frozen(flips[1], np.int64),
        _frozen(flips[2], np.float64),
        float(allele_misread),
        _frozen(slot_a, np.int32),
        _frozen(state_rho, np.float64),
        _frozen(cnt_a, np.int32),
        err_c,
        log_e_n,
        log_1me_n,
        float(b_alt_n),
        float(b_ref_n),
        float(inverse),
        1.0 - float(corrected),
        m0_act,
        m2_act,
    )
    return out
