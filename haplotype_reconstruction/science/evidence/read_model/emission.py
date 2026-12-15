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
    values = np.zeros(len(hist))
    mass = np.zeros((len(hist), 3))
    moments = np.zeros((len(hist), 4))
    probability = np.array([error, heterozygote, 1.0 - error])
    log_probability = np.log(probability)
    log_complement = np.log1p(-probability)
    for sample in prange(len(hist)):
        log_mixture = np.log(np.maximum(mixture[sample], POSITIVE_WEIGHT_FLOOR))
        for cell in range(len(depth)):
            count = hist[sample, cell]
            if count == 0.0:
                continue
            d, a = depth[cell], alt[cell]
            l0 = a * log_probability[0] + (d - a) * log_complement[0] + log_mixture[0]
            l1 = a * log_probability[1] + (d - a) * log_complement[1] + log_mixture[1]
            l2 = a * log_probability[2] + (d - a) * log_complement[2] + log_mixture[2]
            z = log_add(log_add(l0, l2), l1)
            r0 = count * math.exp(l0 - z)
            r1 = count * math.exp(l1 - z)
            r2 = count * math.exp(l2 - z)
            values[sample] += count * z
            mass[sample, 0] += r0
            mass[sample, 1] += r1
            mass[sample, 2] += r2
            moments[sample, 0] += r0 * a + r2 * (d - a)
            moments[sample, 1] += (r0 + r2) * d
            moments[sample, 2] += r1 * a
            moments[sample, 3] += r1 * d
    return values, mass, moments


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
    "cell_probabilities",
]
