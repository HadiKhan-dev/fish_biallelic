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

The allele-loss (miss) channel (4.34). At a site j with allele-loss rate m = m_j a variant cell's evidence of one
allele is lost and its retained reads look like the other homozygote, conditional on the retained depth (a missed
heterozygote of the simulator's reference blocks, or a joint call set's lost alignments). The loss runs in either
direction, the same law with the allele labels exchanged (the pipeline is equivariant under swapping REF and ALT), and
a site's rate carries its direction as a sign: m > 0 is ALT loss, m < 0 REF loss at the rate |m|. The raw likelihoods
become, with f = HOMOZYGOTE_MISS_FACTOR = 0,

    ALT loss (m > 0):  L_m(0) = L(0),  L_m(1) = (1 - m) L(1) + m L(0),  L_m(2) = (1 - m f) L(2) + m f L(0)
    REF loss (m < 0):  L_m(2) = L(2),  L_m(1) = (1 - |m|) L(1) + |m| L(2),  L_m(0) = (1 - |m| f) L(0) + |m| f L(2)

and the law above applies to L_m: L'(g) = (1 - eps) (K_d L_m)(g) + eps B_m with B_m = sum_g q(g) L_m(g), q the
LATENT cohort law (the painting's predicted dosages, never an evidence law that has already seen the loss). So the
miss acts on the read dosage after the misread channel, and in both branches. m = 0 leaves every value unchanged. One
implementation: from the founder refit on every stage reads the contig's likelihoods through MissedLikelihoods (gather
-> L_m), so every scalar, centred, mixed, background, transmission and release route sees L_m; read-class routes,
whose class factor kappa_g(c) multiplies L(g), split the miss branch out before K_d: (1 - m) L(1) kappa_1(c) +
m L(0) kappa_0(c) under ALT loss (miss_class_ratios: a missed cell's retained reads are the set of the surviving
allele, whose class factors are those of its homozygote: dosage 0 under ALT loss, dosage 2 under REF loss). Stages
before the refit (discovery, selection, assembly, calibration, the first painting) keep m = 0: before founders exist a
miss is not identifiable (an ordinary site of another dosage law gives the same data), science/refit/miss.py
estimates m_j after the painting.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange, types

from ...contracts.likelihoods import LikelihoodView, gather_likelihoods
from ...core.kernels import bounded_team, kernel
from .parameters import HOMOZYGOTE_MISS_FACTOR

__all__ = ["observation_log_likelihood", "centred_log_likelihood", "cohort_background",
           "background_likelihoods", "mix_likelihoods", "refined_maximum", "miss_unordered", "miss_class_ratios",
           "miss_likelihoods", "MissedLikelihoods", "missed_view", "miss_rates", "coded_source"]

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
def miss_unordered(l0, l1, l2, rate, homozygote_factor):
    """L_m of the module docstring: the raw likelihoods of a cell through the allele-loss channel at the site's signed
    rate ``rate`` (m > 0 ALT loss, m < 0 REF loss at |m|) and homozygote factor f. Returns the inputs unchanged at
    m = 0."""
    if rate == 0.0:
        return l0, l1, l2
    if rate > 0.0:
        lost = rate * homozygote_factor
        return l0, (1.0 - rate) * l1 + rate * l0, (1.0 - lost) * l2 + lost * l0
    m = -rate
    lost = m * homozygote_factor
    return (1.0 - lost) * l0 + lost * l2, (1.0 - m) * l1 + m * l2, l2


_RATIOS = types.Array(_F, 2, "C")


@kernel(overloads=((_RATIOS, _F, _F, _F, _F, _F),), cache=True, inline="always", nogil=True)
def miss_class_ratios(ratios, g0, g1, g2, rate, homozygote_factor):
    """The read-class factors ``ratios`` [4, C] (ordered configurations 00, 01, 10, 11 by class, each with
    sum_c pi(c) kappa(c) = 1) of a cell whose likelihoods (g0, g1, g2) are already L_m (miss_unordered), in place.
    Under ALT loss (rate m > 0) a configuration's term is L_m(g) kappa'_g(c) = (1 - m_g) L(g) kappa_g(c) +
    m_g L(0) kappa_00(c), with m_g = m at a heterozygote and m f at the hom-ALT cell, i.e. kappa'_g = kappa_g +
    s_g (kappa_00 - kappa_g) with the miss branch's share s_g = m_g L(0) / L_m(g) (L(0) = L_m(0) = g0): a missed cell's
    retained reads are REF-only, whose class factors are those of dosage 0. Under REF loss (rate -m < 0) the same with
    the labels exchanged: the surviving reads are ALT-only (class factors of dosage 2, kappa_11), the lost branch's
    share s_g = m_g L(2) / L_m(g) at the heterozygotes and (m f) at the hom-REF cell. Each kappa' keeps
    sum_c pi(c) kappa'(c) = 1. Nothing changes at m = 0."""
    if rate == 0.0:
        return
    m = rate if rate > 0.0 else -rate
    lost = m * homozygote_factor
    if rate > 0.0:
        survivor, het_source, hom_index, hom_value = 0, g0, 3, g2
    else:
        survivor, het_source, hom_index, hom_value = 3, g2, 0, g0
    het = m * het_source / g1 if g1 > 0.0 else 0.0
    hom = lost * het_source / hom_value if (hom_value > 0.0 and lost > 0.0) else 0.0
    for c in range(ratios.shape[1]):
        kept = ratios[survivor, c]
        ratios[1, c] += het * (kept - ratios[1, c])
        ratios[2, c] += het * (kept - ratios[2, c])
        if hom > 0.0:
            ratios[hom_index, c] += hom * (kept - ratios[hom_index, c])


def miss_likelihoods(likelihoods: np.ndarray, rates, homozygote_factor: float = HOMOZYGOTE_MISS_FACTOR) -> np.ndarray:
    """L_m of float64[..., L, 3] likelihoods at per-site signed allele-loss ``rates`` float64[L] (m > 0 ALT loss,
    m < 0 REF loss at |m|; broadcast over the leading axes): a new float64 array, or the input itself when every rate
    is 0 (m = 0 changes nothing)."""
    rates = np.asarray(rates, dtype=np.float64)
    if not np.any(rates != 0.0):
        return likelihoods
    out = np.array(likelihoods, dtype=np.float64, copy=True)
    alt, ref = np.maximum(rates, 0.0), np.maximum(-rates, 0.0)
    l0, l2 = out[..., 0].copy(), out[..., 2].copy()
    out[..., 1] = (1.0 - alt - ref) * out[..., 1] + alt * l0 + ref * l2
    if homozygote_factor != 0.0:
        out[..., 2] = (1.0 - alt * homozygote_factor) * l2 + alt * homozygote_factor * l0
        out[..., 0] = (1.0 - ref * homozygote_factor) * l0 + ref * homozygote_factor * l2
    return out


class MissedLikelihoods(LikelihoodView):
    """A contig's genotype likelihoods seen through the allele-loss channel: every gather returns L_m (module
    docstring) at the contig's per-site signed rates ``rates`` float64[L] (the evidence site axis). Borrows ``source``
    (a dense array or a coded/window source) and keeps its resident-copy and sample-tile capabilities."""

    dtype = np.dtype(np.float64)

    def __init__(self, source, rates: np.ndarray, homozygote_factor: float = HOMOZYGOTE_MISS_FACTOR) -> None:
        self.source = source
        self.rates = np.ascontiguousarray(rates, dtype=np.float64)
        self.homozygote_factor = float(homozygote_factor)
        self.shape = tuple(source.shape)
        if self.rates.shape != (self.shape[1],):
            raise ValueError(f"miss rates {self.rates.shape} do not match the likelihoods' sites {self.shape}")

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def nbytes(self) -> int:
        return int(getattr(self.source, "nbytes", 0))

    def gather(self, samples: slice, columns) -> np.ndarray:
        values = gather_likelihoods(self.source, columns, samples)
        return miss_likelihoods(values, self.rates[columns], self.homozygote_factor)

    def sample_tiles(self, samples, maximum):
        return self.source.sample_tiles(samples, maximum)

    @property
    def resident_bytes(self):
        return self.source.resident_bytes  # AttributeError when the source has no resident copies

    @property
    def resident_columns(self):
        copy = self.source.resident_columns  # AttributeError when the source has no resident copies

        def resident(columns, samples=slice(None)):
            columns = np.asarray(columns, dtype=np.int64)
            return MissedLikelihoods(copy(columns, samples), self.rates[columns], self.homozygote_factor)

        return resident


def missed_view(likelihoods, rates: np.ndarray | None, homozygote_factor: float = HOMOZYGOTE_MISS_FACTOR):
    """``likelihoods`` seen through the allele-loss channel at per-site signed ``rates`` (None or every rate 0: the
    source itself, so m = 0 leaves every consumer's input the same object)."""
    if rates is None or not np.any(np.asarray(rates) != 0.0):
        return likelihoods
    return MissedLikelihoods(likelihoods, rates, homozygote_factor)


def miss_rates(likelihoods, columns) -> tuple[np.ndarray, float]:
    """(float64[len(columns)] the signed allele-loss rates of a likelihood source at ``columns``, f): zeros for a source
    seen without the channel. Read-class routes use them to split the miss branch (miss_class_ratios)."""
    if isinstance(likelihoods, MissedLikelihoods):
        return np.ascontiguousarray(likelihoods.rates[columns], dtype=np.float64), likelihoods.homozygote_factor
    count = len(range(*columns.indices(likelihoods.shape[1]))) if isinstance(columns, slice) else len(columns)
    return np.zeros(count, dtype=np.float64), float(HOMOZYGOTE_MISS_FACTOR)


def coded_source(likelihoods):
    """The coded source under a channel view (an observation copy borrows its codes, never the view)."""
    return likelihoods.source if isinstance(likelihoods, MissedLikelihoods) else likelihoods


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


# Sites per work item of the parallel cohort-likelihood projection (dimension-only scheduling: no effect on any value).
BACKGROUND_BLOCK_SITES = 4096


def _background_signatures():
    out = []
    for readonly_l in (False, True):
        for law in (types.float32, _F):
            for readonly_q in (False, True):
                out.append((types.Array(_F, 3, "C", readonly=readonly_l), types.Array(law, 3, "C", readonly=readonly_q),
                            types.Array(_F, 2, "C")))
    return tuple(out)


@kernel(overloads=_background_signatures(), cache=True, parallel=True, nogil=True)
def _background_into(likelihoods, homozygotes, out):
    """background_likelihoods of a sample x site block, in parallel over samples and site blocks: per cell the same
    float64 products and sums in the same order as the NumPy form (_background_reference)."""
    samples, sites = out.shape
    blocks = (sites + BACKGROUND_BLOCK_SITES - 1) // BACKGROUND_BLOCK_SITES
    for task in prange(samples * blocks):
        n, block = task // blocks, task % blocks
        for s in range(block * BACKGROUND_BLOCK_SITES, min(sites, (block + 1) * BACKGROUND_BLOCK_SITES)):
            q0 = np.float64(homozygotes[n, s, 0])
            q2 = np.float64(homozygotes[n, s, 1])
            q1 = (1.0 - q0) - q2
            if q1 < 0.0:
                q1 = 0.0
            out[n, s] = q0 * likelihoods[n, s, 0] + q1 * likelihoods[n, s, 1] + q2 * likelihoods[n, s, 2]


def _background_reference(likelihoods: np.ndarray, homozygotes: np.ndarray) -> np.ndarray:
    """background_likelihoods in NumPy, for any broadcastable shapes (the reference form of _background_into)."""
    q0, q2 = np.moveaxis(np.asarray(homozygotes, dtype=np.float64), -1, 0)
    l0, l1, l2 = np.moveaxis(likelihoods, -1, 0)
    q1 = np.maximum(0.0, (1.0 - q0) - q2)
    return q0 * l0 + q1 * l1 + q2 * l2


def background_likelihoods(likelihoods: np.ndarray, homozygotes: np.ndarray) -> np.ndarray:
    """Project per-cell dosage laws onto raw likelihoods, on the scale of the supplied GLs. A sample x site block
    (C-contiguous float64 likelihoods [n, L, 3] and float32 or float64 laws [n, L, 2]) is projected in parallel on the
    calling thread's Numba team (_background_into, the same values); any other shape takes the NumPy form."""
    if (
        isinstance(likelihoods, np.ndarray) and isinstance(homozygotes, np.ndarray)
        and likelihoods.ndim == 3 and homozygotes.ndim == 3 and likelihoods.shape[2] == 3 and homozygotes.shape[2] == 2
        and likelihoods.shape[:2] == homozygotes.shape[:2] and likelihoods.dtype == np.float64
        and homozygotes.dtype in (np.float32, np.float64)
        and likelihoods.flags.c_contiguous and homozygotes.flags.c_contiguous
    ):
        out = np.empty(likelihoods.shape[:2])
        with bounded_team(likelihoods.shape[0] * -(-likelihoods.shape[1] // BACKGROUND_BLOCK_SITES)):
            _background_into(likelihoods, homozygotes, out)
        return out
    return _background_reference(likelihoods, homozygotes)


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
