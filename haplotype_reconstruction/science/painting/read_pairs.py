"""Per-site read-state terms of ordered allele pairs, for a consumer that walks sites with its own states.

The painting compiles the read state into bin matrices over founder-label pairs. A consumer outside the painting
that follows a sample's two homologues site by site (assembly's tail exchange, stages.assembly.tail_exchange) needs
the same model in site form: for every active site of a sample, the log likelihood of its read counts given the
ordered alleles of the two homologues and the read class, the class operator from the sample's previous active site
and the class law at its first one.

Site term. With L(g) the genotype likelihoods, B the cohort likelihood at the sample's leave-one-out frequencies,
eps the outlier rate, w(config | code) the law of the ordered allele configuration 00, 01, 10, 11 given the pair's
allele code and kappa(config, class) the class's count likelihood normalised by the site's class law
(read_factor.own_count_ratios),

    term(code, class) = log{ [ (1 - eps) sum_config w(config | code) L(config) kappa(config, class) + eps B ] / B }.

Averaged over the site's class law it is the centred mixture term log[(1 - eps) P(code) / B + eps] that assembly
scores without a floor (science.shared.emissions); a sample that bypasses the read state has that term in class 0.
It is never floored: the class ratio is defined against the unfloored mixture, and flooring one of the two would
reward a contradicted pair under a one-homologue class.

Codes: 3 * first + second with 0, 1 the called alleles and 2 an uncalled allele (one half each), and code 9 for two
copies of one uncalled allele (the layout of the painting's compact site factors, read_operator, without its fourth
code for BACKGROUND). The first allele is homologue 1's, the homologue
the read classes are oriented to (reads.split_class_map)."""

from __future__ import annotations

import math

import numpy as np
from numba import prange, types

from ...core.kernels import kernel
from ..shared.observation import misread_ordered
from ..shared.parameters import UNKNOWN_ALLELE_PRIOR
from .read_factor import configuration_weights, own_count_ratios

__all__ = ["ORDERED_CODES", "ordered_pair_terms"]

ORDERED_CODES = 10
"""Nine ordered pairs of (allele 0, allele 1, uncalled) and one repeated uncalled allele."""

_IMPOSSIBLE = -700.0  # the term of a pair with no likelihood when the outlier rate is zero (exp underflows to 0)

_B1 = types.boolean[::1]
_B2 = types.boolean[:, ::1]
_F = types.float64
_F2 = types.float64[:, ::1]
_F3 = types.float64[:, :, ::1]
_F4 = types.float64[:, :, :, ::1]
_S3 = types.float32[:, :, ::1]


@kernel(
    overloads=tuple((_B2, _B1, _F4, _F3, _F4, g, _S3, _F, _F, _F4, _F4, _F2, _F3) for g in (_S3, _F3)),
    cache=True, parallel=True, nogil=True,
)
def ordered_pair_terms(active, bypass, operators, laws, likelihoods, gl, loo, epsilon, misread, terms, edges, initial,
                       site_laws):
    """Fill terms float64[n, L, 10, C], edges float64[n, L, C, C], initial float64[n, C] and site_laws float64[n, L, C]
    for a sample batch.

    active bool[n, L]: the consumer's sites of each sample; bypass bool[n], operators float64[L, n, C, C], laws
    float64[L, n, C] and likelihoods float64[n, L, 4, C]: ReadEmissionBuilder.site_parts of the batch at the L
    sites; gl [n, L, 3] and loo float32[n, L, 2]: the genotype likelihoods and the leave-one-out frequencies of
    dosages 0 and 2; epsilon: the outlier rate of the consumer's mixture; misread: the allele-misread rate.

    terms: the module's site term at active sites (0 elsewhere; class 0 only for a bypassed sample). edges[s, l]:
    the log class operator from sample s's previous active site to site l (the product of the per-gap operators
    over the sites it skips), unset at its first active site, where initial[s] holds the log class law.
    site_laws[s, l]: the class law at active site l (the chain's marginal there: the operator a consumer uses to
    take the read memory out, drawing the class afresh at every site, without changing any site's class law)."""
    samples, sites = active.shape
    classes = laws.shape[2]
    for sample in prange(samples):
        single = bypass[sample]
        ratios = np.empty((4, classes))
        carry = np.eye(classes)
        product = np.empty((classes, classes))
        previous = False
        for site in range(sites):
            if not single and previous:
                for first in range(classes):
                    for second in range(classes):
                        value = 0.0
                        for middle in range(classes):
                            value += carry[first, middle] * operators[site, sample, middle, second]
                        product[first, second] = value
                carry, product = product, carry
            if not active[sample, site]:
                continue
            if not single:
                if previous:
                    for first in range(classes):
                        for second in range(classes):
                            value = carry[first, second]
                            edges[sample, site, first, second] = math.log(value) if value > 0.0 else -np.inf
                else:
                    for c in range(classes):
                        value = laws[site, sample, c]
                        initial[sample, c] = math.log(value) if value > 0.0 else -np.inf
                    previous = True
                for first in range(classes):
                    for second in range(classes):
                        carry[first, second] = 1.0 if first == second else 0.0
                for c in range(classes):
                    site_laws[sample, site, c] = laws[site, sample, c]
                own_count_ratios(likelihoods, laws, sample, site, ratios)
            g0, g1, g2 = np.float64(gl[sample, site, 0]), np.float64(gl[sample, site, 1]), np.float64(gl[sample, site, 2])
            q0, q2 = np.float64(loo[sample, site, 0]), np.float64(loo[sample, site, 1])
            if q0 < 0.0:
                q0 = 0.0
            if q2 < 0.0:
                q2 = 0.0
            q1 = (1.0 - q0) - q2
            if q1 < 0.0:
                q1 = 0.0
            q_sum = q0 + q1 + q2
            if not q_sum > 0.0:
                continue
            if q_sum != 1.0:
                q0 /= q_sum
                q1 /= q_sum
                q2 /= q_sum
            cohort = q0 * g0 + q1 * g1 + q2 * g2
            if not cohort > 0.0:
                continue
            for code in range(ORDERED_CODES):
                if code == 9:
                    w00, w01, w10, w11 = configuration_weights(UNKNOWN_ALLELE_PRIOR, UNKNOWN_ALLELE_PRIOR, True)
                else:
                    first, second = code // 3, code % 3
                    w00, w01, w10, w11 = configuration_weights(
                        UNKNOWN_ALLELE_PRIOR if first == 2 else float(first),
                        UNKNOWN_ALLELE_PRIOR if second == 2 else float(second),
                        False,
                    )
                w00, w01, w10, w11 = misread_ordered(w00, w01, w10, w11, misread)
                if single:
                    pair = w00 * g0 + (w01 + w10) * g1 + w11 * g2
                    value = ((1.0 - epsilon) * pair + epsilon * cohort) / cohort
                    terms[sample, site, code, 0] = math.log(value) if value > 0.0 else _IMPOSSIBLE
                    continue
                for c in range(classes):
                    pair = (w00 * g0 * ratios[0, c] + w01 * g1 * ratios[1, c] + w10 * g1 * ratios[2, c]
                            + w11 * g2 * ratios[3, c])
                    value = ((1.0 - epsilon) * pair + epsilon * cohort) / cohort
                    terms[sample, site, code, c] = math.log(value) if value > 0.0 else _IMPOSSIBLE
