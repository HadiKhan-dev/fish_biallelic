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
from numba import prange
from scipy.special import gammaln

from ...contracts.likelihoods import LikelihoodView, gather_likelihoods
from ...core.kernels import bounded_team, kernel
from .parameters import HOMOZYGOTE_MISS_FACTOR

__all__ = ["observation_log_likelihood", "centred_log_likelihood", "cohort_background",
           "background_likelihoods", "mix_likelihoods", "refined_maximum", "miss_unordered", "miss_class_ratios",
           "miss_likelihoods", "apply_site_overrides", "MissedLikelihoods", "missed_view", "miss_rates",
           "coded_source"]


@kernel(overloads="f64*3", cache=True, inline="always", nogil=True)
def observation_log_likelihood(model_probability, background, epsilon):
    """e = log[(1 - eps) P + eps B]: the log likelihood of a sample's genotype likelihoods at a site under a model
    probability P = sum_g p(g) (K_d L)(g), with cohort likelihood B = sum_g q(g) L(g) (module docstring)."""
    return math.log((1.0 - epsilon) * model_probability + epsilon * background)


@kernel(overloads="f64, f64", cache=True, inline="always", nogil=True)
def centred_log_likelihood(mixed_probability, background):
    """c = log(P' / B) with P' = sum_g p(g) L'(g) under the mixed likelihoods (= (1 - eps) P + eps B): the centred
    score of the module docstring, at least log eps."""
    if background <= 0.0:
        if mixed_probability <= 0.0:
            return 0.0
        return math.inf
    if mixed_probability <= 0.0:
        return -math.inf
    return math.log(mixed_probability / background)


@kernel(overloads="f64*6", cache=True, inline="always", nogil=True)
def cohort_background(l0, l1, l2, q0, q1, q2):
    """B = sum_g q(g) L(g): the likelihood of a sample's genotype likelihoods (l0, l1, l2) under the site's cohort
    genotype frequencies (q0, q1, q2)."""
    return q0 * l0 + q1 * l1 + q2 * l2


@kernel(overloads="f64*4", cache=True, inline="always", nogil=True)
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


@kernel(overloads="f64*5", cache=True, inline="always", nogil=True)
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


@kernel(overloads="f64[2], f64*5", cache=True, inline="always", nogil=True)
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
    het = min(1.0, m * het_source / g1) if g1 > 0.0 else 0.0
    hom = min(1.0, lost * het_source / hom_value) if (hom_value > 0.0 and lost > 0.0) else 0.0
    om_het = 1.0 - het
    om_hom = 1.0 - hom
    for c in range(ratios.shape[1]):
        kept = ratios[survivor, c]
        ratios[1, c] = om_het * ratios[1, c] + het * kept
        ratios[2, c] = om_het * ratios[2, c] + het * kept
        if hom > 0.0:
            ratios[hom_index, c] = om_hom * ratios[hom_index, c] + hom * kept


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


def _column_indices(columns, length: int) -> np.ndarray:
    if isinstance(columns, slice):
        return np.arange(*columns.indices(length), dtype=np.int64)
    columns = np.asarray(columns)
    if columns.dtype == np.bool_:
        return np.flatnonzero(columns)
    indices = np.asarray(columns, dtype=np.int64)
    return np.where(indices < 0, indices + length, indices)


def _take_override_gl(override_gl: np.ndarray, samples, sel: np.ndarray) -> np.ndarray:
    """Gather ``override_gl[samples][:, sel]`` as 3-D ``[n, k, 3]`` without materializing all columns or rows."""
    if isinstance(samples, slice):
        return override_gl[samples, sel]
    rows = np.asarray(samples)
    if rows.dtype == np.bool_:
        rows = np.flatnonzero(rows)
    elif rows.ndim == 0:
        rows = np.asarray([int(rows)], dtype=np.int64)
    else:
        rows = np.asarray(rows, dtype=np.int64)
    return override_gl[rows[:, None], sel[None, :]]


def _apply_override_patch(out: np.ndarray, hits: np.ndarray, patch: np.ndarray, has_nan: bool | None) -> np.ndarray:
    if out.ndim == 2:
        if patch.ndim == 3 and patch.shape[0] == 1:
            patch = patch[0]
        use_mask = bool(np.isnan(patch).any()) if has_nan is None else has_nan
        if use_mask:
            out[hits] = np.where(np.isfinite(patch).all(axis=-1, keepdims=True), patch, out[hits])
        else:
            out[hits] = patch
        return out
    if patch.ndim == 2:
        patch = patch[None, :, :]
    use_mask = bool(np.isnan(patch).any()) if has_nan is None else has_nan
    if use_mask:
        out[:, hits] = np.where(np.isfinite(patch).all(axis=-1, keepdims=True), patch, out[:, hits])
    else:
        out[:, hits] = patch
    return out


def apply_site_overrides(
    values: np.ndarray,
    columns,
    length: int,
    override_sites: np.ndarray | None,
    override_gl: np.ndarray | None,
    *,
    samples=slice(None),
    has_nan: bool | None = None,
) -> np.ndarray:
    """Replace gathered likelihoods ``values`` [n, m, 3] (or single-sample [m, 3]) at any column present in
    ascending ``override_sites`` int64[M] from ``override_gl`` float64[N, M, 3] (cells whose override is NaN keep
    ``values``). Returns ``values`` itself when no column matches."""
    if override_sites is None or override_gl is None or not len(override_sites) or values.ndim < 2 or not values.shape[-2]:
        return values
    if isinstance(columns, slice):
        start, stop, step = columns.indices(length)
        if step == 1:
            if start >= stop:
                return values
            lo = int(np.searchsorted(override_sites, start, side="left"))
            hi = int(np.searchsorted(override_sites, stop, side="left"))
            if lo >= hi:
                return values
            out = np.array(values, dtype=np.float64, copy=True)
            hits = override_sites[lo:hi] - start
            patch = override_gl[samples, lo:hi]
            return _apply_override_patch(out, hits, patch, has_nan)
    cols = _column_indices(columns, length)
    if not len(cols):
        return values
    pos = np.searchsorted(override_sites, cols)
    matched = pos < len(override_sites)
    matched[matched] = override_sites[pos[matched]] == cols[matched]
    if not np.any(matched):
        return values
    out = np.array(values, dtype=np.float64, copy=True)
    hits = np.flatnonzero(matched)
    patch = _take_override_gl(override_gl, samples, pos[hits])
    return _apply_override_patch(out, hits, patch, has_nan)


class MissedLikelihoods(LikelihoodView):
    """A contig's genotype likelihoods seen through the allele-loss channel and optional sparse site-class overrides:
    every gather replaces any matching gated conversion/misfit columns from ``override_gl`` (preserving ``source`` on
    NaN rows such as QC-A contamination-corrected libraries) and then applies L_m (module docstring) at the contig's
    per-site signed rates ``rates`` float64[L] (the evidence site axis). Borrows ``source`` (a dense array or a
    coded/window source) and keeps its resident-copy and sample-tile capabilities."""

    dtype = np.dtype(np.float64)

    def __init__(
        self,
        source,
        rates: np.ndarray | None,
        homozygote_factor: float = HOMOZYGOTE_MISS_FACTOR,
        *,
        override_sites: np.ndarray | None = None,
        override_gl: np.ndarray | None = None,
    ) -> None:
        self.source = source
        self.shape = tuple(source.shape)
        self.rates = (
            np.zeros(self.shape[1], dtype=np.float64)
            if rates is None
            else np.ascontiguousarray(rates, dtype=np.float64)
        )
        self.homozygote_factor = float(homozygote_factor)
        if self.rates.shape != (self.shape[1],):
            raise ValueError(f"miss rates {self.rates.shape} do not match the likelihoods' sites {self.shape}")
        if override_sites is not None and len(override_sites):
            if override_gl is None:
                raise ValueError("override_sites requires override_gl")
            sites = np.ascontiguousarray(override_sites, dtype=np.int64)
            gl = np.ascontiguousarray(override_gl, dtype=np.float64)
            if sites.ndim != 1:
                raise ValueError(f"override_sites must be 1-D, got {sites.shape}")
            if len(sites) > 1 and np.any(sites[1:] <= sites[:-1]):
                raise ValueError("override_sites must be strictly ascending")
            if sites[0] < 0 or sites[-1] >= self.shape[1]:
                raise ValueError(f"override_sites out of range for {self.shape[1]} sites")
            if gl.shape != (self.shape[0], len(sites), 3):
                raise ValueError(f"override_gl {gl.shape} does not match ({self.shape[0]}, {len(sites)}, 3)")
            self.override_sites: np.ndarray | None = sites
            self.override_gl: np.ndarray | None = gl
            self._has_nan_override = bool(np.isnan(gl).any())
        else:
            self.override_sites = None
            self.override_gl = None
            self._has_nan_override = False

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def nbytes(self) -> int:
        return int(getattr(self.source, "nbytes", 0)) + (0 if self.override_gl is None else int(self.override_gl.nbytes))

    def gather(self, samples: slice, columns) -> np.ndarray:
        values = gather_likelihoods(self.source, columns, samples)
        values = apply_site_overrides(
            values, columns, self.shape[1], self.override_sites, self.override_gl,
            samples=samples, has_nan=self._has_nan_override,
        )
        return miss_likelihoods(values, self.rates[columns], self.homozygote_factor)

    def sample_tiles(self, samples, maximum):
        return self.source.sample_tiles(samples, maximum)

    @property
    def resident_bytes(self):
        source_bytes = self.source.resident_bytes  # AttributeError when the source has no resident copies
        if self.override_sites is None:
            return source_bytes

        def estimate(n_columns: int, samples: slice = slice(None)) -> int:
            n_rows = len(range(*samples.indices(self.shape[0])))
            return int(source_bytes(n_columns, samples)) + n_rows * min(int(n_columns), len(self.override_sites)) * 24

        return estimate

    @property
    def resident_columns(self):
        copy = self.source.resident_columns  # AttributeError when the source has no resident copies

        def resident(columns, samples=slice(None)):
            columns = _column_indices(columns, self.shape[1])
            sub_sites = None
            sub_gl = None
            if self.override_sites is not None and len(columns):
                pos = np.searchsorted(self.override_sites, columns)
                matched = pos < len(self.override_sites)
                matched[matched] = self.override_sites[pos[matched]] == columns[matched]
                if np.any(matched):
                    sub_sites = np.flatnonzero(matched).astype(np.int64)
                    sub_gl = np.ascontiguousarray(
                        _take_override_gl(self.override_gl, samples, pos[sub_sites]), dtype=np.float64
                    )
            return MissedLikelihoods(
                copy(columns, samples),
                self.rates[columns],
                self.homozygote_factor,
                override_sites=sub_sites,
                override_gl=sub_gl,
            )

        return resident


def missed_view(
    likelihoods,
    rates: np.ndarray | None,
    homozygote_factor: float = HOMOZYGOTE_MISS_FACTOR,
    *,
    override_sites: np.ndarray | None = None,
    override_gl: np.ndarray | None = None,
):
    """``likelihoods`` seen through the allele-loss channel at per-site signed ``rates`` and optional sparse site-class
    overrides (None and every rate 0 and no override sites: the source itself, so clean contigs leave every consumer's
    input the same object)."""
    has_rates = rates is not None and bool(np.any(np.asarray(rates) != 0.0))
    has_overrides = override_sites is not None and len(override_sites) > 0
    if not has_rates and not has_overrides:
        return likelihoods
    return MissedLikelihoods(
        likelihoods,
        rates if has_rates else None,
        homozygote_factor,
        override_sites=override_sites if has_overrides else None,
        override_gl=override_gl if has_overrides else None,
    )


def miss_rates(likelihoods, columns) -> tuple[np.ndarray, float]:
    """(float64[len(columns)] the signed allele-loss rates of a likelihood source at ``columns``, f): zeros for a source
    seen without the channel. Read-class routes use them to split the miss branch (miss_class_ratios)."""
    if isinstance(likelihoods, MissedLikelihoods):
        return np.ascontiguousarray(likelihoods.rates[columns], dtype=np.float64), likelihoods.homozygote_factor
    if isinstance(columns, slice):
        count = len(range(*columns.indices(likelihoods.shape[1])))
    else:
        col_arr = np.asarray(columns)
        count = int(np.count_nonzero(col_arr)) if col_arr.dtype == np.bool_ else len(col_arr)
    return np.zeros(count, dtype=np.float64), float(HOMOZYGOTE_MISS_FACTOR)


def coded_source(likelihoods):
    """The coded source under a channel view (an observation copy borrows its codes, never the view)."""
    while isinstance(likelihoods, LikelihoodView) and hasattr(likelihoods, "source"):
        likelihoods = likelihoods.source
    return likelihoods


@kernel(overloads="f64*5", cache=True, inline="always", nogil=True)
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


def misread_matrix(d: float) -> np.ndarray:
    """True-by-read dosage channel for vectorized marginalization."""
    same, one, both = (1.0 - d)**2, d * (1.0 - d), d * d
    return np.array(((same, 2.0 * one, both), (one, same + both, one), (both, 2.0 * one, same)))


# Sites per work item of the parallel cohort-likelihood projection (dimension-only scheduling: no effect on any value).
BACKGROUND_BLOCK_SITES = 4096


@kernel(overloads="f64[3]:?, f32[3]:?|f64[3]|f64[3]:ro, f64[2]", cache=True, parallel=True, nogil=True)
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
            q1 = 1.0 - (q0 + q2)
            if q1 < 0.0:
                q1 = 0.0
            out[n, s] = (q0 * likelihoods[n, s, 0] + q2 * likelihoods[n, s, 2]) + q1 * likelihoods[n, s, 1]


def _background_reference(likelihoods: np.ndarray, homozygotes: np.ndarray) -> np.ndarray:
    """background_likelihoods in NumPy, for any broadcastable shapes (the reference form of _background_into)."""
    q0, q2 = np.moveaxis(np.asarray(homozygotes, dtype=np.float64), -1, 0)
    l0, l1, l2 = np.moveaxis(likelihoods, -1, 0)
    q1 = np.maximum(0.0, 1.0 - (q0 + q2))
    return (q0 * l0 + q2 * l2) + q1 * l1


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


@kernel(overloads="f64[3]:?, f64[2]:?, f64, f64, f64[3]", cache=True, parallel=True, nogil=True)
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
    with bounded_team(max(1, int(likelihoods.shape[0]))):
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
    minor = np.asarray(minor)
    major = np.asarray(major)
    error = np.asarray(error, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        minor_term = np.where(minor == 0, 0.0, minor * np.log(error))
        major_term = np.where(major == 0, 0.0, major * np.log1p(-error))
    return minor_term + major_term


def _rising_log_sum_vec(n: np.ndarray, x: np.ndarray | float, inv: float) -> np.ndarray:
    """Vectorized cancellation-free O(1) evaluation of ``sum_{j=0}^{n-1} log(x + j * inv)`` for ``x > 0, inv > 0``.

    Matches ``science.shared.yield_loss._rising_log_sum`` (Stirling Bernoulli B2/B4/B6 + positive ``s = w / (2 + w)``
    series for ``z = x / inv >= 50``, ``gammaln`` difference for ``z < 50``) without importing ``yield_loss``
    (which imports ``observation`` at module load).
    """
    fn = np.asarray(n, dtype=np.float64)
    x_arr = np.broadcast_to(np.asarray(x, dtype=np.float64), fn.shape)
    out = np.zeros(fn.shape, dtype=np.float64)
    pos = fn > 0.0
    if not np.any(pos):
        return out
    fn_p = fn[pos]
    x_p = x_arr[pos]
    z = x_p / inv
    large = z >= 50.0
    res = np.empty_like(fn_p)
    if np.any(large):
        fn_l = fn_p[large]
        x_l = x_p[large]
        z_l = z[large]
        excess = np.zeros_like(fn_l)
        gt1 = fn_l > 1.0
        if np.any(gt1):
            fg = fn_l[gt1]
            zg = z_l[gt1]
            w = fg / zg
            small_w = w <= 0.5
            part_a = np.empty_like(fg)
            if np.any(small_w):
                fsw = fg[small_w]
                s = w[small_w] / (2.0 + w[small_w])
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
                part_a[small_w] = (fsw - 1.0) * s + (fsw + (fsw - 1.0) * s) * poly
            if not np.all(small_w):
                flw = fg[~small_w]
                zlw = zg[~small_w]
                part_a[~small_w] = (zlw + flw - 0.5) * np.log1p(w[~small_w]) - flw
            u = 1.0 / zg
            v = 1.0 / (zg + fg)
            d = -fg * u * v
            u2 = u * u
            v2 = v * v
            uv = u * v
            t1 = d / 12.0
            t3 = -d * (v2 + uv + u2) / 360.0
            t5 = d * (v2 * v2 + v2 * uv + uv * uv + u2 * uv + u2 * u2) / 1260.0
            excess[gt1] = part_a + t1 + t3 + t5
        res[large] = fn_l * np.log(x_l) + excess
    if not np.all(large):
        fn_s = fn_p[~large]
        z_s = z[~large]
        res[~large] = fn_s * math.log(inv) + (gammaln(z_s + fn_s) - gammaln(z_s))
    out[pos] = res
    return out


def _betabinom_rising_log_likelihoods(ref: np.ndarray, alt: np.ndarray, balance_c: np.ndarray, inv: float) -> np.ndarray:
    """Cancellation-free O(1) rising-product beta-binomial log likelihood for 0 < inv < 1e-5."""
    depth = ref + alt
    degenerate = (balance_c <= 0.0) | (balance_c >= 1.0)
    safe_bal = np.where(degenerate, 0.5, balance_c)
    out = (
        _rising_log_sum_vec(alt, safe_bal, inv)
        + _rising_log_sum_vec(ref, 1.0 - safe_bal, inv)
        - _rising_log_sum_vec(depth, 1.0, inv)
    )
    if np.any(degenerate):
        out = np.where(degenerate, hom_log_likelihood(alt, ref, balance_c), out)
    return out


def count_log_likelihoods(ref, alt, error, balance, inverse):
    """Native genotype likelihoods in log space, omitting the shared binomial coefficient."""
    ref, alt = np.asarray(ref, dtype=np.int64), np.asarray(alt, dtype=np.int64)
    error_c = np.asarray(error, dtype=np.float64)[:, None]
    balance_c = np.asarray(balance, dtype=np.float64)[:, None]
    inv = float(inverse)
    if inv > 0.0:
        degenerate = (balance_c <= 0.0) | (balance_c >= 1.0)
        if inv >= 1e-5:
            conc = 1.0 / inv
            safe_bal = np.where(degenerate, 0.5, balance_c)
            a = safe_bal * conc
            b = (1.0 - safe_bal) * conc
            depth = ref + alt
            heterozygote = (
                (gammaln(alt + a) - gammaln(a))
                + (gammaln(ref + b) - gammaln(b))
                + (gammaln(conc) - gammaln(depth + conc))
            )
            if degenerate.any():
                heterozygote = np.where(degenerate, hom_log_likelihood(alt, ref, balance_c), heterozygote)
        else:
            depth = ref + alt
            max_d = int(depth.max()) if depth.size else 0
            if max_d == 0 or inv * max_d < 1e-15:
                heterozygote = hom_log_likelihood(alt, ref, balance_c)
            else:
                heterozygote = _betabinom_rising_log_likelihoods(ref, alt, balance_c, inv)
    else:
        heterozygote = hom_log_likelihood(alt, ref, balance_c)
    return np.stack(
        (hom_log_likelihood(alt, ref, error_c), heterozygote, hom_log_likelihood(ref, alt, error_c)),
        axis=-1,
    )
