"""The observation model shared by every stage (4.21): allele misreads and cohort genotype redraws.

A sample's normalised genotype likelihoods L(g) at a site, under a stage's genotype law p(g) (a founder pair, a
transmission, an unknown-allele class), have the log likelihood

    e = log[ (1 - eps) P + eps B ],    P = sum_g p(g) (K_d L)(g),    B = sum_g q(g) L(g)

with q the site's leave-one-out cohort genotype frequencies for the scored sample (science.shared.cohort)
and eps the run's genotype outlier rate. K_d flips each of the two alleles independently with probability d
before applying the raw genotype likelihood. With probability eps the genotype comes from the cohort and the reads
follow the raw likelihood directly. A discordant site therefore costs at most -log(eps B), and needs no floor.

The likelihood before taking the log is linear in p. Every consumer can score its own genotype law against
the mixed likelihoods

    L'(g) = (1 - eps) (K_d L)(g) + eps B,    sum_g p(g) L'(g) = (1 - eps) P + eps B for every law p (sum_g p(g) = 1),

on the same scale as L (never renormalised): mix_likelihoods. Calculate the cohort likelihood B from the raw L.

The centred score c = e - log B = log[(1 - eps) P / B + eps] >= log eps is the log Bayes factor of the stage's law
(with redraws) against a random member of the cohort. It does not depend on the scale of L, is 0 for an uninformative
cell, and is what sums over different cell sets compare (centred_log_likelihood).

Two rates, one definition (the rate of cohort-law redraws that maximises the likelihood of the observed cells under the
current model, the model's own unexplained class kept out of it): ``outlier_rate_blocks``, estimated by the run's
observation pilot under discovery's block model and read by every stage before the calibration barrier, and
``outlier_rate``, estimated by the calibration under the final copying model and read from the painting on.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange, types

from ...core.kernels import kernel

__all__ = ["observation_log_likelihood", "centred_log_likelihood", "cohort_background",
           "background_likelihoods", "mix_likelihoods", "refined_maximum"]

_F = types.float64


@kernel(overloads=((_F, _F, _F),), cache=True, inline="always", nogil=True)
def observation_log_likelihood(model_probability, background, epsilon):
    """e = log[(1 - eps) P + eps B]: the log likelihood of a sample's genotype likelihoods at a site under a model
    probability P = sum_g p(g) (K_d L)(g), with cohort likelihood B = sum_g q(g) L(g) (module docstring)."""
    return math.log((1.0 - epsilon) * model_probability + epsilon * background)


@kernel(overloads=((_F, _F),), cache=True, inline="always", nogil=True)
def centred_log_likelihood(mixed_probability, background):
    """c = log(P' / B) with P' = sum_g p(g) L'(g) under the mixed likelihoods (= (1 - eps) P + eps B): the centred
    score of the module docstring, at least log eps."""
    return math.log(mixed_probability / background)


@kernel(overloads=((_F, _F, _F, _F, _F, _F),), cache=True, inline="always", nogil=True)
def cohort_background(l0, l1, l2, q0, q1, q2):
    """B = sum_g q(g) L(g): the likelihood of a sample's genotype likelihoods (l0, l1, l2) under the site's cohort
    genotype frequencies (q0, q1, q2)."""
    return q0 * l0 + q1 * l1 + q2 * l2


@kernel(overloads=((_F, _F, _F, _F),), cache=True, inline="always", nogil=True)
def misread_unordered(l0, l1, l2, d):
    """Project the raw likelihood onto true dosage by independently flipping each allele."""
    if d == 0.0:
        return l0, l1, l2
    same = (1.0 - d) * (1.0 - d)
    one = d * (1.0 - d)
    both = d * d
    return (same * l0 + (2.0 * one) * l1 + both * l2,
            one * (l0 + l2) + (same + both) * l1,
            both * l0 + (2.0 * one) * l1 + same * l2)


@kernel(overloads=((_F, _F, _F, _F, _F),), cache=True, inline="always", nogil=True)
def misread_ordered(v00, v01, v10, v11, d):
    """Apply kron(F, F) in 00, 01, 10, 11 order to values or configuration weights."""
    if d == 0.0:
        return v00, v01, v10, v11
    same = (1.0 - d) * (1.0 - d)
    one = d * (1.0 - d)
    both = d * d
    homo = one * (v00 + v11)
    hetero = one * (v01 + v10)
    return (same * v00 + hetero + both * v11,
            same * v01 + homo + both * v10,
            both * v01 + homo + same * v10,
            both * v00 + hetero + same * v11)


@kernel(overloads=((_F, _F, _F, _F, _F, _F, _F, _F, _F, _F),), cache=True, inline="always", nogil=True)
def ordered_class_likelihoods(g0, g1, g2, k00, k01, k10, k11, background, epsilon, d):
    """Likelihoods of the four true configurations for one class, including the raw redraw."""
    keep = 1.0 - epsilon
    redraw = epsilon * background
    if d == 0.0:
        return (keep * g0 * k00 + redraw, keep * g1 * k01 + redraw,
                keep * g1 * k10 + redraw, keep * g2 * k11 + redraw)
    v00, v01, v10, v11 = misread_ordered(g0 * k00, g1 * k01, g1 * k10, g2 * k11, d)
    return (keep * v00 + redraw, keep * v01 + redraw, keep * v10 + redraw, keep * v11 + redraw)


def misread_matrix(d: float) -> np.ndarray:
    """True-by-read dosage channel for vectorized marginalization."""
    same, one, both = (1.0 - d)**2, d * (1.0 - d), d * d
    return np.array(((same, 2.0 * one, both), (one, same + both, one), (both, 2.0 * one, same)))


def background_likelihoods(likelihoods: np.ndarray, homozygotes: np.ndarray) -> np.ndarray:
    """Project per-cell dosage laws onto raw likelihoods, on the scale of the supplied GLs."""
    q0, q2 = np.moveaxis(np.asarray(homozygotes, dtype=np.float64), -1, 0)
    l0, l1, l2 = np.moveaxis(likelihoods, -1, 0)
    q1 = np.maximum(0.0, (1.0 - q0) - q2)
    return q0 * l0 + q1 * l1 + q2 * l2


def _mix_signatures():
    out = []
    for readonly_l in (False, True):
        for readonly_q in (False, True):
            out.append((
                types.Array(_F, 3, "C", readonly=readonly_l),
                types.Array(_F, 2, "C", readonly=readonly_q),
                _F,
                _F,
                types.Array(_F, 3, "C"),
            ))
    return tuple(out)


@kernel(overloads=_mix_signatures(), cache=True, parallel=True, nogil=True)
def _mix_into(likelihoods, background, epsilon, allele_misread, out):
    """Mix K_d L and the raw background likelihood, in parallel over samples."""
    n_samples, n_sites, _ = likelihoods.shape
    keep = 1.0 - epsilon
    for n in prange(n_samples):
        for s in range(n_sites):
            l0 = likelihoods[n, s, 0]
            l1 = likelihoods[n, s, 1]
            l2 = likelihoods[n, s, 2]
            redraw = epsilon * background[n, s]
            l0, l1, l2 = misread_unordered(l0, l1, l2, allele_misread)
            out[n, s, 0] = keep * l0 + redraw
            out[n, s, 1] = keep * l1 + redraw
            out[n, s, 2] = keep * l2 + redraw


def mix_likelihoods(
    likelihoods: np.ndarray, background: np.ndarray, epsilon: float, allele_misread: float = 0.0,
) -> np.ndarray:
    """Mix raw GLs float64[N, L, 3] with their leave-one-out background B float64[N, L]."""
    likelihoods = np.ascontiguousarray(likelihoods, dtype=np.float64)
    background = np.ascontiguousarray(background, dtype=np.float64)
    if background.shape != likelihoods.shape[:2]:
        raise ValueError(f"background {background.shape} does not match likelihoods {likelihoods.shape}")
    if not 0.0 <= float(epsilon) < 1.0:
        raise ValueError(f"an outlier rate is in [0, 1): {epsilon}")
    out = np.empty(likelihoods.shape, dtype=np.float64)
    _mix_into(likelihoods, background, float(epsilon), float(allele_misread), out)
    return out


def refined_maximum(grid: np.ndarray, total: np.ndarray, best: int) -> float:
    """The rate maximising the pooled one-rate log likelihood, refined between the grid maximum's neighbours (ADVICE2
    14.1 item 12): the vertex in theta = log e of the parabola through the three grid points around the maximum,
    clipped to the neighbours' bracket. The function is smooth and concave in e near its maximum, so the vertex is its
    second-order refinement; a golden-section search would need the cells, which the pilot does not keep. At a grid
    bound the grid value stands (the consumer flags it)."""
    grid = np.asarray(grid, dtype=np.float64)
    total = np.asarray(total, dtype=np.float64)
    if best <= 0 or best >= len(grid) - 1:
        return float(grid[best])
    theta = np.log(grid[best - 1 : best + 2])
    f = total[best - 1 : best + 2]
    h1, h2 = theta[1] - theta[0], theta[2] - theta[1]
    slope = (h1 * h1 * f[2] - h2 * h2 * f[0] + (h2 * h2 - h1 * h1) * f[1]) / (h1 * h2 * (h1 + h2))
    curvature = 2.0 * ((f[2] - f[1]) / h2 - (f[1] - f[0]) / h1) / (h1 + h2)
    if not curvature < 0.0:
        return float(grid[best])
    vertex = theta[1] - slope / curvature
    return float(np.exp(min(max(vertex, theta[0]), theta[2])))


def hom_log_likelihood(minor, major, error):
    return minor * np.log(error) + major * np.log1p(-error)


def count_log_likelihoods(ref, alt, error, balance, inverse):
    """Native genotype likelihoods in log space, omitting the shared binomial coefficient."""
    ref, alt = np.asarray(ref, dtype=np.int64), np.asarray(alt, dtype=np.int64)
    error, balance = error[:, None], balance[:, None]
    if inverse:
        # The evidence model's rising products, accumulated at integer read depths.
        depth = ref + alt
        shifts = np.arange(depth.max()) * inverse

        def prefix(mean):
            return np.pad(np.cumsum(np.log(mean + shifts), axis=1), ((0, 0), (1, 0)))

        rows = np.arange(len(error))[:, None]
        heterozygote = (
            prefix(balance)[rows, alt] + prefix(1 - balance)[rows, ref]
            - np.r_[0.0, np.cumsum(np.log1p(shifts))][depth]
        )
    else:
        heterozygote = hom_log_likelihood(alt, ref, balance)
    return np.stack(
        (hom_log_likelihood(alt, ref, error), heterozygote, hom_log_likelihood(ref, alt, error)),
        axis=-1,
    )
