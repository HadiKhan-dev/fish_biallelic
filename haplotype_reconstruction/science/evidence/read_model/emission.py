"""One emission family for the observed allele depths of every read model.

Per sample s, a cell with depth d and a ALT reads (r = d - a REF reads) has three genotype
kernels (the binomial coefficient C(d, a) is common to all three and omitted):

    g = 0 (REF/REF): binomial(a; e)
    g = 1 (REF/ALT): beta-binomial(a; mean q, inverse concentration k)
    g = 2 (ALT/ALT): binomial(a; 1 - e)

with e = expit(error logit), balance = expit(balance logit), q = e + (1 - 2e) balance (so
e < q < 1 - e) and k = 1 / kappa the heterozygote dispersion (0 = binomial heterozygotes). Integer
depths let every term be a rising product, log B(m/c + a, (1-m)/c + r) / B(m/c, (1-m)/c) =
sum_{j<a} log(m + j c) + sum_{j<r} log(1 - m + j c) - sum_{j<d} log(1 + j c); the eight cumulative
sums of :func:`prefix` give these terms and their derivatives, exactly at the binomial limit c = 0
(no log-gamma cancellation; the homozygote kernels are that limit). The models of ``fit.py`` are
special cases: shared or per-sample binomial (k = 0) and sample beta-binomial heterozygotes
(k > 0).

Kernels write one row per sample (or per cell); callers reduce them in sample order, so every
result is independent of the thread count. No fast-math.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.numerics import log_add

from .parameters import POSITIVE_WEIGHT_FLOOR


@kernel(overloads="f64", cache=True, inline="always", nogil=True)
def _expit_scalar(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


@kernel(overloads="f64", cache=True, inline="always", nogil=True)
def _log_expit_scalar(x):
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


@kernel(overloads="f64, f64, lit(0)|i64", cache=True, nogil=True)
def prefix(mean, inverse_concentration, maximum_depth):
    """Cumulative sums over j < n (n = 0..maximum_depth) of a beta-binomial component.

    Rows: log(m + j c), log(1 - m + j c), log1p(j c), 1/(m + j c), 1/(1 - m + j c),
    j/(m + j c), j/(1 - m + j c), j/(1 + j c); m = mean, c = inverse concentration.
    """
    out = np.zeros((8, maximum_depth + 1))
    for j in range(maximum_depth):
        shift = j * inverse_concentration
        first, second, total = mean + shift, 1.0 - mean + shift, 1.0 + shift
        out[0, j + 1] = out[0, j] + math.log(first)
        out[1, j + 1] = out[1, j] + math.log(second)
        out[2, j + 1] = out[2, j] + math.log1p(shift)
        out[3, j + 1] = out[3, j] + 1.0 / first
        out[4, j + 1] = out[4, j] + 1.0 / second
        out[5, j + 1] = out[5, j] + j / first
        out[6, j + 1] = out[6, j] + j / second
        out[7, j + 1] = out[7, j] + j / total
    return out


@kernel(
    overloads=(
        "f64[1], f64, f64[1]:A, i64[1], i64[1], f64[1]:A, f64[1]:A",
        "f64[1], f64, f64[1]:A, i64[1], i64[1], f64[1]:A:ro, f64[1]:A:ro",
        "f64[1], f64, f64[1]:A|f64[1], i64[1], i64[1], f64[1], f64[1]",
    ),
    cache=True, nogil=True,
)
def sample_objective(local, het_inverse, counts, depth, alt, mean, variance):
    """Penalised log likelihood of one sample's histogram and its gradient.

    local: (error logit, balance logit, mixing logit 0, mixing logit 1); the genotype-mixture
    logits are relative to genotype 2. het_inverse = 1/kappa (0: binomial heterozygotes).
    counts: histogram over the (depth, alt) cells. mean, variance: normal prior on the two logits
    (variance 0 = none). Gradient order: error logit, balance logit, mixing 0, mixing 1, log kappa.
    """
    e = 1.0 / (1.0 + math.exp(-local[0]))
    balance = 1.0 / (1.0 + math.exp(-local[1]))
    q = e + (1.0 - 2.0 * e) * balance
    normaliser = log_add(log_add(local[2], 0.0), local[3])
    log_mix0, log_mix1, log_mix2 = local[2] - normaliser, local[3] - normaliser, -normaliser
    maximum_depth = 0
    for cell in range(len(counts)):
        if counts[cell] != 0.0 and depth[cell] > maximum_depth:
            maximum_depth = int(depth[cell])
    het = prefix(q, het_inverse, maximum_depth)
    hom = prefix(e, 0.0, maximum_depth)
    gradient = np.zeros(5)
    value, weight, mass0, mass1 = 0.0, 0.0, 0.0, 0.0
    for cell in range(len(counts)):
        count = counts[cell]
        if count == 0.0:
            continue
        d, a = int(depth[cell]), int(alt[cell])
        r = d - a
        l0 = hom[0, a] + hom[1, r] - hom[2, d] + log_mix0
        l1 = het[0, a] + het[1, r] - het[2, d] + log_mix1
        l2 = hom[0, r] + hom[1, a] - hom[2, d] + log_mix2
        z = log_add(log_add(l0, l2), l1)
        r0, r1, r2 = count * math.exp(l0 - z), count * math.exp(l1 - z), count * math.exp(l2 - z)
        value += count * z
        weight += count
        mass0 += r0
        mass1 += r1
        de0 = hom[3, a] - hom[4, r]
        de2 = hom[3, r] - hom[4, a]
        dq = het[3, a] - het[4, r]
        gradient[0] += (r0 * de0 + r2 * de2 + r1 * dq * (1.0 - 2.0 * balance)) * e * (1.0 - e)
        gradient[1] += r1 * dq * (1.0 - 2.0 * e) * balance * (1.0 - balance)
        gradient[4] -= r1 * het_inverse * (het[5, a] + het[6, r] - het[7, d])
    gradient[2] = mass0 - weight * math.exp(log_mix0)
    gradient[3] = mass1 - weight * math.exp(log_mix1)
    for j in range(2):
        if variance[j] > 0.0:
            delta = local[j] - mean[j]
            value -= delta * delta / (2.0 * variance[j])
            gradient[j] -= delta / variance[j]
    return value, gradient


@kernel(
    overloads=(
        "f64[2], f64, f64[2]:A, i64[1], i64[1], f64[1]:A, f64[1]:A",
        "f64[2], f64, f64[2]:A|f64[2], i64[1], i64[1], f64[1], f64[1]",
    ),
    cache=True, nogil=True,
)
def samples_objective_serial(local, het_inverse, hist, depth, alt, mean, variance):
    """sample_objective for every sample (rows), on the calling thread (no Numba team)."""
    values = np.empty(len(hist))
    gradients = np.empty((len(hist), 5))
    for sample in range(len(hist)):
        values[sample], gradients[sample] = sample_objective(
            local[sample], het_inverse, hist[sample], depth, alt, mean, variance
        )
    return values, gradients


@kernel(
    overloads=(
        "f64[2], f64, f64[2]|f64[2]:F, i64[1], i64[1], f64[1], f64[1]",
        "f64[2], f64, f64[2]:F, i64[1], i64[1], f64[1]:A:ro, f64[1]:A:ro",
    ),
    cache=True, nogil=True, parallel=True,
)
def samples_objective_parallel(local, het_inverse, hist, depth, alt, mean, variance):
    """sample_objective for every sample (rows), samples in parallel on the current Numba team."""
    values = np.empty(len(hist))
    gradients = np.empty((len(hist), 5))
    for sample in prange(len(hist)):
        values[sample], gradients[sample] = sample_objective(
            local[sample], het_inverse, hist[sample], depth, alt, mean, variance
        )
    return values, gradients


@kernel(overloads="f64[2], i64[1], i64[1], f64, f64, f64[2]", cache=True, nogil=True, parallel=True)
def em_statistics(hist, depth, alt, error, heterozygote, mixture):
    """E-step of the shared binomial model: per-sample log likelihood, genotype mass and moments.

    Moments: wrong-allele reads and depth in homozygotes, ALT reads and depth in heterozygotes
    (the error and heterozygote-fraction numerators/denominators of the M-step). Sample-wise
    outputs keep the pooled reduction deterministic.
    """
    n_samples = len(hist)
    n_cells = len(depth)
    values = np.zeros(n_samples)
    mass = np.zeros((n_samples, 3))
    moments = np.zeros((n_samples, 4))
    lp0 = math.log(error)
    lq0 = math.log1p(-error)
    lp1 = math.log(heterozygote)
    lq1 = math.log1p(-heterozygote)
    lp2 = lq0
    lq2 = lp0
    # Precompute shared per-cell log-likelihoods once across all samples.
    b0 = np.empty(n_cells, np.float64)
    b1 = np.empty(n_cells, np.float64)
    b2 = np.empty(n_cells, np.float64)
    for cell in range(n_cells):
        d = depth[cell]
        a = alt[cell]
        r = d - a
        b0[cell] = a * lp0 + r * lq0
        b1[cell] = a * lp1 + r * lq1
        b2[cell] = a * lp2 + r * lq2
    for sample in prange(n_samples):
        m0 = mixture[sample, 0]
        m1 = mixture[sample, 1]
        m2 = mixture[sample, 2]
        lm0 = math.log(m0 if m0 > POSITIVE_WEIGHT_FLOOR else POSITIVE_WEIGHT_FLOOR)
        lm1 = math.log(m1 if m1 > POSITIVE_WEIGHT_FLOOR else POSITIVE_WEIGHT_FLOOR)
        lm2 = math.log(m2 if m2 > POSITIVE_WEIGHT_FLOOR else POSITIVE_WEIGHT_FLOOR)
        val = 0.0
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        mom0 = 0.0
        mom1 = 0.0
        mom2 = 0.0
        mom3 = 0.0
        for cell in range(n_cells):
            count = hist[sample, cell]
            if count == 0.0:
                continue
            d = depth[cell]
            a = alt[cell]
            l0 = b0[cell] + lm0
            l1 = b1[cell] + lm1
            l2 = b2[cell] + lm2
            # REF/ALT-symmetric max & sum order: hom pair (0, 2) reduced before het (1).
            top = l0 if l0 >= l2 else l2
            if l1 > top:
                top = l1
            u0 = 0.0 if l0 - top < -746.0 else math.exp(l0 - top)
            u2 = 0.0 if l2 - top < -746.0 else math.exp(l2 - top)
            u1 = 0.0 if l1 - top < -746.0 else math.exp(l1 - top)
            den = (u0 + u2) + u1
            z = top + math.log(den)
            scale = count / den
            r0 = u0 * scale
            r1 = u1 * scale
            r2 = u2 * scale
            val += count * z
            s0 += r0
            s1 += r1
            s2 += r2
            mom0 += r0 * a + r2 * (d - a)
            mom1 += (r0 + r2) * d
            mom2 += r1 * a
            mom3 += r1 * d
        values[sample] = val
        mass[sample, 0] = s0
        mass[sample, 1] = s1
        mass[sample, 2] = s2
        moments[sample, 0] = mom0
        moments[sample, 1] = mom1
        moments[sample, 2] = mom2
        moments[sample, 3] = mom3
    return values, mass, moments


@kernel(overloads="f64[1], f64[2]|f64[2]:F, i64[1], i64[1]", cache=True, nogil=True, parallel=True)
def shared_binomial_objective_sym(vector_sym, hist, depth, alt):
    """Shared-binomial (het_inverse=0) log-likelihood and gradient in REF/ALT-symmetric coordinates.

    Precomputes shared per-cell log-likelihoods and score derivatives once across all samples, avoiding
    per-sample prefix table allocations during shared L-BFGS-B refinement.
    """
    n_samples = len(hist)
    n_cells = len(depth)
    e = _expit_scalar(vector_sym[0])
    one_minus_e = _expit_scalar(-vector_sym[0])
    balance = _expit_scalar(vector_sym[1])
    one_minus_balance = _expit_scalar(-vector_sym[1])
    q = e * one_minus_balance + one_minus_e * balance
    one_minus_q = 1.0 - q
    le = -np.inf if e == 0.0 else math.log(e)
    l1e = -np.inf if one_minus_e == 0.0 else math.log(one_minus_e)
    lq = -np.inf if q == 0.0 else math.log(q)
    l1q = -np.inf if one_minus_q == 0.0 else math.log(one_minus_q)
    inv_e = 1.0 / e
    inv_1e = 1.0 / one_minus_e
    inv_q = 1.0 / q
    inv_1q = 1.0 / one_minus_q
    bal_diff = one_minus_balance - balance
    e_deriv = e * one_minus_e
    b_deriv = (one_minus_e - e) * balance * one_minus_balance

    b0 = np.empty(n_cells, np.float64)
    b1 = np.empty(n_cells, np.float64)
    b2 = np.empty(n_cells, np.float64)
    de0_arr = np.empty(n_cells, np.float64)
    de2_arr = np.empty(n_cells, np.float64)
    dq_arr = np.empty(n_cells, np.float64)
    for cell in range(n_cells):
        d = depth[cell]
        a = alt[cell]
        r = d - a
        b0[cell] = (0.0 if a == 0 else a * le) + (0.0 if r == 0 else r * l1e)
        b1[cell] = (0.0 if a == 0 else a * lq) + (0.0 if r == 0 else r * l1q)
        b2[cell] = (0.0 if r == 0 else r * le) + (0.0 if a == 0 else a * l1e)
        de0_arr[cell] = a * inv_e - r * inv_1e
        de2_arr[cell] = r * inv_e - a * inv_1e
        dq_arr[cell] = a * inv_q - r * inv_1q

    values = np.empty(n_samples, np.float64)
    g_shared = np.empty((n_samples, 2), np.float64)
    g_mix = np.empty((n_samples, 2), np.float64)
    for sample in prange(n_samples):
        u_het = vector_sym[2 + 2 * sample]
        u_skew = vector_sym[3 + 2 * sample]
        log_p1 = _log_expit_scalar(u_het)
        log_phom = _log_expit_scalar(-u_het)
        log_mix0 = log_phom + _log_expit_scalar(u_skew)
        log_mix1 = log_p1
        log_mix2 = log_phom + _log_expit_scalar(-u_skew)
        val = 0.0
        g0 = 0.0
        g1 = 0.0
        mass0 = 0.0
        mass1 = 0.0
        mass2 = 0.0
        for cell in range(n_cells):
            count = hist[sample, cell]
            if count == 0.0:
                continue
            l0 = b0[cell] + log_mix0
            l1 = b1[cell] + log_mix1
            l2 = b2[cell] + log_mix2
            top = l0 if l0 >= l2 else l2
            if l1 > top:
                top = l1
            u0 = 0.0 if l0 - top < -746.0 else math.exp(l0 - top)
            u2 = 0.0 if l2 - top < -746.0 else math.exp(l2 - top)
            u1 = 0.0 if l1 - top < -746.0 else math.exp(l1 - top)
            den = (u0 + u2) + u1
            z = top + math.log(den)
            scale = count / den
            r0 = u0 * scale
            r1 = u1 * scale
            r2 = u2 * scale
            val += count * z
            mass0 += r0
            mass1 += r1
            mass2 += r2
            g0 += ((r0 * de0_arr[cell] + r2 * de2_arr[cell]) + r1 * dq_arr[cell] * bal_diff) * e_deriv
            g1 += r1 * dq_arr[cell] * b_deriv
        p1 = _expit_scalar(u_het)
        p_hom = _expit_scalar(-u_het)
        s0 = _expit_scalar(u_skew)
        s2 = _expit_scalar(-u_skew)
        values[sample] = val
        g_shared[sample, 0] = g0
        g_shared[sample, 1] = g1
        g_mix[sample, 0] = mass1 * p_hom - (mass0 + mass2) * p1
        g_mix[sample, 1] = mass0 * s2 - mass2 * s0
    return values, g_shared, g_mix


@kernel(overloads="f64[1], f64[2]|f64[2]:F, i64[1], i64[1]", cache=True, nogil=True, parallel=True)
def shared_binomial_hessian_sym(vector_sym, hist, depth, alt):
    """Exact log-likelihood, gradient and arrowhead Hessian blocks in REF/ALT-symmetric coordinates.

    Returns ``(values[N], g_shared[N, 2], g_mix[N, 2], h_tt[N, 2, 2], h_ts[N, 2, 2], h_ss[N, 2, 2])``
    for the log-likelihood (caller negates and divides by ``scale`` for the minimisation objective).
    """
    n_samples = len(hist)
    n_cells = len(depth)
    e = _expit_scalar(vector_sym[0])
    one_minus_e = _expit_scalar(-vector_sym[0])
    balance = _expit_scalar(vector_sym[1])
    one_minus_balance = _expit_scalar(-vector_sym[1])
    q = e * one_minus_balance + one_minus_e * balance
    one_minus_q = e * balance + one_minus_e * one_minus_balance
    le = -np.inf if e == 0.0 else math.log(e)
    l1e = -np.inf if one_minus_e == 0.0 else math.log(one_minus_e)
    lq = -np.inf if q == 0.0 else math.log(q)
    l1q = -np.inf if one_minus_q == 0.0 else math.log(one_minus_q)
    inv_q = 1.0 / q
    inv_1q = 1.0 / one_minus_q
    inv_q2 = inv_q * inv_q
    inv_1q2 = inv_1q * inv_1q
    e1 = e * one_minus_e
    e2 = e1 * (one_minus_e - e)
    b1 = balance * one_minus_balance
    b2 = b1 * (one_minus_balance - balance)
    bal_diff = one_minus_balance - balance
    err_diff = one_minus_e - e
    dq_dx0 = bal_diff * e1
    dq_dx1 = err_diff * b1
    d2q_dx00 = bal_diff * e2
    d2q_dx01 = -2.0 * e1 * b1
    d2q_dx11 = err_diff * b2

    b0 = np.empty(n_cells, np.float64)
    b1_arr = np.empty(n_cells, np.float64)
    b2_arr = np.empty(n_cells, np.float64)
    ae0_arr = np.empty(n_cells, np.float64)
    ae2_arr = np.empty(n_cells, np.float64)
    ae1_arr = np.empty(n_cells, np.float64)
    ab1_arr = np.empty(n_cells, np.float64)
    a02_ee = np.empty(n_cells, np.float64)
    a1_ee = np.empty(n_cells, np.float64)
    a1_eb = np.empty(n_cells, np.float64)
    a1_bb = np.empty(n_cells, np.float64)
    for cell in range(n_cells):
        d = depth[cell]
        a = alt[cell]
        r = d - a
        b0[cell] = (0.0 if a == 0 else a * le) + (0.0 if r == 0 else r * l1e)
        b1_arr[cell] = (0.0 if a == 0 else a * lq) + (0.0 if r == 0 else r * l1q)
        b2_arr[cell] = (0.0 if r == 0 else r * le) + (0.0 if a == 0 else a * l1e)
        ae0_arr[cell] = a - d * e
        ae2_arr[cell] = r - d * e
        a02_ee[cell] = -d * e1
        f1_q = a * inv_q - r * inv_1q
        f2_q = -(a * inv_q2 + r * inv_1q2)
        ae1_arr[cell] = f1_q * dq_dx0
        ab1_arr[cell] = f1_q * dq_dx1
        a1_ee[cell] = f2_q * (dq_dx0 * dq_dx0) + f1_q * d2q_dx00
        a1_eb[cell] = f2_q * (dq_dx0 * dq_dx1) + f1_q * d2q_dx01
        a1_bb[cell] = f2_q * (dq_dx1 * dq_dx1) + f1_q * d2q_dx11

    values = np.empty(n_samples, np.float64)
    g_shared = np.empty((n_samples, 2), np.float64)
    g_mix = np.empty((n_samples, 2), np.float64)
    h_tt = np.empty((n_samples, 2, 2), np.float64)
    h_ts = np.empty((n_samples, 2, 2), np.float64)
    h_ss = np.empty((n_samples, 2, 2), np.float64)
    for sample in prange(n_samples):
        u_het = vector_sym[2 + 2 * sample]
        u_skew = vector_sym[3 + 2 * sample]
        log_p1 = _log_expit_scalar(u_het)
        log_phom = _log_expit_scalar(-u_het)
        log_mix0 = log_phom + _log_expit_scalar(u_skew)
        log_mix1 = log_p1
        log_mix2 = log_phom + _log_expit_scalar(-u_skew)
        p_het = _expit_scalar(u_het)
        p_hom = _expit_scalar(-u_het)
        s0 = _expit_scalar(u_skew)
        s2 = _expit_scalar(-u_skew)
        p_het_hom = p_het * p_hom
        s02 = s0 * s2
        val = 0.0
        g0 = 0.0
        g1 = 0.0
        mass0 = 0.0
        mass1 = 0.0
        mass2 = 0.0
        hee = 0.0
        heb = 0.0
        hbb = 0.0
        heu = 0.0
        hev = 0.0
        hbu = 0.0
        hbv = 0.0
        huu = 0.0
        huv = 0.0
        hvv = 0.0
        for cell in range(n_cells):
            count = hist[sample, cell]
            if count == 0.0:
                continue
            l0 = b0[cell] + log_mix0
            l1 = b1_arr[cell] + log_mix1
            l2 = b2_arr[cell] + log_mix2
            top = l0 if l0 >= l2 else l2
            if l1 > top:
                top = l1
            u0 = 0.0 if l0 - top < -746.0 else math.exp(l0 - top)
            u2 = 0.0 if l2 - top < -746.0 else math.exp(l2 - top)
            u1 = 0.0 if l1 - top < -746.0 else math.exp(l1 - top)
            den = (u0 + u2) + u1
            z = top + math.log(den)
            inv_den = 1.0 / den
            p0 = u0 * inv_den
            p1 = u1 * inv_den
            p2 = u2 * inv_den
            p02 = p0 + p2
            r0 = count * p0
            r1 = count * p1
            r2 = count * p2
            val += count * z
            mass0 += r0
            mass1 += r1
            mass2 += r2
            ae0 = ae0_arr[cell]
            ae1 = ae1_arr[cell]
            ae2 = ae2_arr[cell]
            ab1 = ab1_arr[cell]
            bar_e = (p0 * ae0 + p2 * ae2) + p1 * ae1
            bar_b = p1 * ab1
            bar_v = p0 * s2 - p2 * s0
            g0 += count * bar_e
            g1 += count * bar_b
            de0 = ae0 - bar_e
            de1 = ae1 - bar_e
            de2 = ae2 - bar_e
            p1_comp = 1.0 - p1
            hee += count * ((p02 * a02_ee[cell] + p1 * a1_ee[cell]) + ((p0 * de0 * de0 + p2 * de2 * de2) + p1 * de1 * de1))
            heb += count * (p1 * (a1_eb[cell] + de1 * ab1))
            hbb += count * (p1 * (a1_bb[cell] + p1_comp * ab1 * ab1))
            heu += count * (p1 * de1)
            hev += count * ((p0 * ae0 * s2 - p2 * ae2 * s0) - bar_e * bar_v)
            hbu += count * (p1 * p1_comp * ab1)
            hbv += count * (-bar_b * bar_v)
            huu += count * (p1 * p1_comp - p_het_hom)
            huv += count * (-p1 * bar_v)
            hvv += count * (((p0 * s2 * s2 + p2 * s0 * s0) - bar_v * bar_v) - p02 * s02)
        values[sample] = val
        g_shared[sample, 0] = g0
        g_shared[sample, 1] = g1
        g_mix[sample, 0] = mass1 * p_hom - (mass0 + mass2) * p_het
        g_mix[sample, 1] = mass0 * s2 - mass2 * s0
        h_tt[sample, 0, 0] = hee
        h_tt[sample, 0, 1] = heb
        h_tt[sample, 1, 0] = heb
        h_tt[sample, 1, 1] = hbb
        h_ts[sample, 0, 0] = heu
        h_ts[sample, 0, 1] = hev
        h_ts[sample, 1, 0] = hbu
        h_ts[sample, 1, 1] = hbv
        h_ss[sample, 0, 0] = huu
        h_ss[sample, 0, 1] = huv
        h_ss[sample, 1, 0] = huv
        h_ss[sample, 1, 1] = hvv
    return values, g_shared, g_mix, h_tt, h_ts, h_ss


@kernel(overloads="f64[2], f64[2], i64*3", cache=True, inline="always", nogil=True)
def cell_probabilities(hom, het, alt, ref, depth):
    """Normalised P(reads | g), g = 0, 1, 2, of one cell with ``alt`` + ``ref`` = ``depth`` > 0 reads from the
    homozygote and heterozygote prefix tables: the three beta-binomial kernels with the maximum shifted out,
    exponentiated and divided by their sum."""
    l0 = hom[0, alt] + hom[1, ref] - hom[2, depth]
    l1 = het[0, alt] + het[1, ref] - het[2, depth]
    l2 = hom[0, ref] + hom[1, alt] - hom[2, depth]
    high = max(l0, l1, l2)
    p0, p1, p2 = math.exp(l0 - high), math.exp(l1 - high), math.exp(l2 - high)
    total = p0 + p1 + p2
    return p0 / total, p1 / total, p2 / total


@kernel(overloads="f64[1], f64, f64[1]:A|f64[1], i64[1], i64[1], f64[1], f64[1]", cache=True, nogil=True)
def sample_objective_sym(local, het_inverse, counts, depth, alt, mean, variance):
    """Penalised log likelihood of one sample in REF/ALT-symmetric mixture coordinates.

    local: (error_logit, balance_logit, u_het, u_skew) where p1 = expit(u_het),
    p0 = (1 - p1) * expit(u_skew), p2 = (1 - p1) * expit(-u_skew). Under REF <-> ALT swap,
    (balance_logit, u_skew) -> (-balance_logit, -u_skew) with identical box faces and
    cancellation-free exact gradients.
    """
    e = _expit_scalar(local[0])
    one_minus_e = _expit_scalar(-local[0])
    balance = _expit_scalar(local[1])
    one_minus_balance = _expit_scalar(-local[1])
    q = e * one_minus_balance + one_minus_e * balance
    u_het = local[2]
    u_skew = local[3]
    log_p1 = _log_expit_scalar(u_het)
    log_phom = _log_expit_scalar(-u_het)
    log_mix0 = log_phom + _log_expit_scalar(u_skew)
    log_mix1 = log_p1
    log_mix2 = log_phom + _log_expit_scalar(-u_skew)
    maximum_depth = 0
    for cell in range(len(counts)):
        if counts[cell] != 0.0 and depth[cell] > maximum_depth:
            maximum_depth = int(depth[cell])
    het = prefix(q, het_inverse, maximum_depth)
    hom = prefix(e, 0.0, maximum_depth)
    gradient = np.zeros(5)
    value, mass0, mass1, mass2 = 0.0, 0.0, 0.0, 0.0
    bal_diff = one_minus_balance - balance
    e_deriv = e * one_minus_e
    b_deriv = (one_minus_e - e) * balance * one_minus_balance
    for cell in range(len(counts)):
        count = counts[cell]
        if count == 0.0:
            continue
        d, a = int(depth[cell]), int(alt[cell])
        r = d - a
        l0 = hom[0, a] + hom[1, r] - hom[2, d] + log_mix0
        l1 = het[0, a] + het[1, r] - het[2, d] + log_mix1
        l2 = hom[0, r] + hom[1, a] - hom[2, d] + log_mix2
        z = log_add(log_add(l0, l2), l1)
        r0 = count * math.exp(l0 - z)
        r1 = count * math.exp(l1 - z)
        r2 = count * math.exp(l2 - z)
        value += count * z
        mass0 += r0
        mass1 += r1
        mass2 += r2
        de0 = hom[3, a] - hom[4, r]
        de2 = hom[3, r] - hom[4, a]
        dq = het[3, a] - het[4, r]
        gradient[0] += ((r0 * de0 + r2 * de2) + r1 * dq * bal_diff) * e_deriv
        gradient[1] += r1 * dq * b_deriv
        gradient[4] -= r1 * het_inverse * (het[5, a] + het[6, r] - het[7, d])
    p1 = _expit_scalar(u_het)
    p_hom = _expit_scalar(-u_het)
    s0 = _expit_scalar(u_skew)
    s2 = _expit_scalar(-u_skew)
    gradient[2] = mass1 * p_hom - (mass0 + mass2) * p1
    gradient[3] = mass0 * s2 - mass2 * s0
    for j in range(2):
        if variance[j] > 0.0:
            delta = local[j] - mean[j]
            value -= delta * delta / (2.0 * variance[j])
            gradient[j] -= delta / variance[j]
    return value, gradient


@kernel(overloads="f64[2], f64, f64[2]|f64[2]:F, i64[1], i64[1], f64[1], f64[1]", cache=True, nogil=True)
def samples_objective_sym_serial(local, het_inverse, hist, depth, alt, mean, variance):
    """sample_objective_sym for every sample on the calling thread."""
    values = np.empty(len(hist))
    gradients = np.empty((len(hist), 5))
    for sample in range(len(hist)):
        values[sample], gradients[sample] = sample_objective_sym(
            local[sample], het_inverse, hist[sample], depth, alt, mean, variance
        )
    return values, gradients


@kernel(overloads="f64[2], f64, f64[2]|f64[2]:F, i64[1], i64[1], f64[1], f64[1]", cache=True, nogil=True, parallel=True)
def samples_objective_sym_parallel(local, het_inverse, hist, depth, alt, mean, variance):
    """sample_objective_sym for every sample in parallel on the current Numba team."""
    values = np.empty(len(hist))
    gradients = np.empty((len(hist), 5))
    for sample in prange(len(hist)):
        values[sample], gradients[sample] = sample_objective_sym(
            local[sample], het_inverse, hist[sample], depth, alt, mean, variance
        )
    return values, gradients


__all__ = [
    "prefix",
    "sample_objective",
    "samples_objective_serial",
    "samples_objective_parallel",
    "sample_objective_sym",
    "samples_objective_sym_serial",
    "samples_objective_sym_parallel",
    "em_statistics",
    "shared_binomial_objective_sym",
    "shared_binomial_hessian_sym",
    "cell_probabilities",
]
