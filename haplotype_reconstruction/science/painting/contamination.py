"""Per-library contamination: its read fraction alpha, the sequenced donor it comes from, and contamination-aware
genotype likelihoods (4.22 QC A).

A contaminated library's reads at a site are a mixture of its own genotype g and foreign DNA:

    P(k ALT of d reads | g, alpha) = Bin(k; d, (1 - alpha) theta(g) + alpha q),

theta(g) = (e, h, 1 - e) the library's own read model (evidence: homozygote error e, heterozygote ALT mean h), and q
the foreign ALT probability at the site. Two foreign laws:

- population: q = the other libraries' mean ALT read fraction at the site (leave one out). A plug-in for an unknown
  source; exact for many donors, only partial for one unsequenced donor (QC A2: 9 of 26 lost edges recovered);
- donor: q = phi(g_D) = (e_D, 1/2, 1 - e_D) for the painted genotype g_D of one sequenced library D. A heavily
  contaminated library usually carries one other individual's DNA; when that individual is sequenced the donor law
  is the right one (QC A2: every lost edge recovered), and the population plug-in is harmful (it loses clean edges).

The own genotype g is the library's painted genotype (its founder mosaic). In a cross, genotypes follow the founder
mosaic, not Hardy-Weinberg proportions at the cohort frequency: an HWE own-genotype prior absorbed its misfit as
alpha and hid contamination by relatives (QC section 4). Painted genotypes agree with the truth at ~99.8 % of sites
even in a 30 %-contaminated library, so painting does not absorb the contamination it is measured against.

The painted genotype is read from the label pair posterior, not from a released label (4.36): at a site, the genotype
law is the mass of the top faithful pairs (ComponentPainting.pair_masses) whose two states are classes called there,
by ALT dosage (painted_genotype_laws). The rest of the mass (the remainder of the top pairs: other faithful pairs and
every panel-error state; pairs naming BACKGROUND, an unanchored class or a class uncalled at the site) names no
genotype, so the site counts with weight W = the named mass (a soft abstention). Given the named pairs, the population
law's likelihood of a site is the mixture over their genotypes, sum_g w_g Bin(k; d, p_g), raised to the power W. A
site whose named mass sits on one dosage keeps additive cells, weighted by W; a site split between dosages is kept
as itself (soft sites) and enters as its mixture, the marginal likelihood maximised by EM over the soft sites'
genotypes (fit_population). The donor law and the same-homozygote residual read the genotype laws' expected cells
(the products of the two laws), a plug-in: exact where both laws sit on one dosage.

Estimation uses additive sufficient statistics, so pooling contigs is a sum and each likelihood evaluation is O(cells):
population cells (g, q bin) with q binned at a resolution far below any alpha of interest, plus the soft sites;
donor cells (g, g_D).
alpha and the own error e are both continuous (4.50): in (u, alpha), u = (1 - alpha) e, every cell's ALT probability is
affine, so the cells log likelihood is concave on a convex set. The fit uses nested bracketed Newton
(_solve_cells). The same solve serves the population law, its alpha = 0 reference, the donor ranking and the donor law.
Up to 4.49 e was profiled on 14 fixed points and alpha absorbed the own error between them and above their top.
Flagging compares the alpha excess to the cohort's empirical spread. When the cohort spread is degenerate (MAD == 0:
more than half of the cohort at one value, with the continuous fit usually exactly 0) the spread says nothing about
the size of a real excess, so the flag reads the library's own likelihood instead: the excess reaches the alpha
floor and the fit favours contamination over alpha = 0 by the z floor squared, both in the mixture (statistic) and
against the reference that fits a constant ALT fraction per painted genotype to absorb constant read bias
(zero_alpha_support).

Method: docs/methods/painting.md#contamination
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from numba import prange

from ...core.concurrency import live_threads
from ...core.errors import InvariantError
from ...core.kernels import bounded_team, kernel
from ...core.positions import insertion_indices
from .grouping import integer_groups
from ..shared.alleles import complement_calls
from ..shared.observation import mix_likelihoods
from .parameters import (
    CONTAMINATION_ALPHA_BOUNDS as ALPHA_BOUNDS,
)
from .parameters import (
    CONTAMINATION_EM_STEPS as _EM_STEPS,
)
from .parameters import (
    CONTAMINATION_EM_TOLERANCE as _EM_TOLERANCE,
)
from .parameters import (
    CONTAMINATION_ERROR_BOUNDS as ERROR_BOUNDS,
)
from .parameters import (
    CONTAMINATION_ERROR_SCAN_POINTS as _ERROR_SCAN_POINTS,
)
from .parameters import (
    CONTAMINATION_NORMAL_MAD_SCALE as _NORMAL_MAD_SCALE,
)
from .parameters import (
    CONTAMINATION_PROBABILITY_FLOOR as _PROBABILITY_FLOOR,
)
from .parameters import (
    CONTAMINATION_Q_BINS as Q_BINS,
)
from .parameters import (
    CONTAMINATION_SOLVER_RESOLUTION as _SOLVER_RESOLUTION,
)
from .parameters import (
    CONTAMINATION_SOLVER_STEPS as _SOLVER_STEPS,
)

# Symmetric bin centres b / (Q_BINS - 1) in [0, 1], with 0.5 at exact centre bin 128 under 0/1 REF/ALT swap.
Q_CENTRES = np.arange(Q_BINS, dtype=np.float64) / (Q_BINS - 1)
# Continuous scale floor for robust_z MAD ramp (alpha units, below all real non-zero-MAD cohorts; D08-01).
_ROBUST_Z_MAD_FLOOR = 1e-4
# Max donor candidates retained for posterior model averaging per flagged library (D08-03).
_DONOR_BMA_MAX_CANDIDATES = 4
_DONOR_BMA_STAT_WINDOW = 30.0


def _smoothstep(val: float) -> float:
    """Monotone C^1 cubic smoothstep clamped to [0, 1]."""
    s = min(max(float(val), 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def _smoothstep_array(val: np.ndarray) -> np.ndarray:
    """Vectorized C^1 cubic smoothstep clamped to [0, 1]."""
    s = np.clip(np.asarray(val, dtype=np.float64), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def q_bin(q) -> np.ndarray:
    """Map foreign ALT probabilities q in [0, 1] to symmetric bin indices in [0, Q_BINS - 1]."""
    return np.clip(np.rint(np.asarray(q, dtype=np.float64) * (Q_BINS - 1)).astype(np.int64), 0, Q_BINS - 1)


@dataclass(frozen=True)
class AlphaFit:
    """Fit of one library under one foreign law: alpha_hat and its own error e_hat, the log likelihood there and the
    best log likelihood at alpha = 0 over the same own-error domain. Population fits also record support over a
    reference with a constant ALT fraction fitted per genotype."""

    alpha: float
    error: float
    log_likelihood: float
    log_likelihood_null: float
    zero_alpha_support: float = 0.0

    @property
    def statistic(self) -> float:
        """Likelihood-ratio statistic 2 (l(alpha_hat) - l(0)), >= 0."""
        return max(0.0, 2.0 * (self.log_likelihood - self.log_likelihood_null))


def own_probabilities(error: float, heterozygote: float) -> np.ndarray:
    """theta(g), g = 0, 1, 2: the ALT read probability of the library's own reads."""
    return np.array([error, heterozygote, 1.0 - error], dtype=np.float64)


def donor_probabilities(error: float) -> np.ndarray:
    """phi(g_D): the ALT read probability of a donor's reads (its own error, an even heterozygote)."""
    return np.array([error, 0.5, 1.0 - error], dtype=np.float64)


def cohort_sums(alt: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per site: the sum of the libraries' ALT read fractions and the number of libraries with reads (int [N, L])."""
    n_samples, n_sites = depth.shape
    fraction_sum = np.zeros(n_sites, dtype=np.float64)
    observed_count = np.zeros(n_sites, dtype=np.int64)
    # Chunk samples to avoid allocating a full float64[N, L] fraction temporary (~800 MiB at N=300, L=330k).
    chunk = 16
    for lo in range(0, n_samples, chunk):
        hi = min(n_samples, lo + chunk)
        d = depth[lo:hi]
        obs = d > 0
        frac = np.divide(alt[lo:hi], d, out=np.zeros(d.shape, dtype=np.float64), where=obs)
        fraction_sum += frac.sum(axis=0)
        observed_count += obs.sum(axis=0)
    return fraction_sum, observed_count


def leave_one_out_frequency(alt_i, depth_i, fraction_sum, observed_count) -> np.ndarray:
    """q at every site for library i: the other libraries' mean ALT read fraction (nan where none has reads)."""
    own = np.divide(alt_i, depth_i, out=np.zeros(len(alt_i), dtype=np.float64), where=depth_i > 0)
    others = observed_count - (depth_i > 0)
    out = np.divide(fraction_sum - own, others, out=np.full(len(alt_i), np.nan), where=others > 0)
    return np.clip(out, 0.0, 1.0, out=out)


@dataclass(frozen=True)
class SoftSites:
    """Library sites whose painted genotype law is split between dosages (painted_genotype_laws), kept one by one for
    the population law's mixture: q bin int64[M], ALT and total read counts [M] (integer-valued, any numeric dtype),
    and the law [M, 3] (float32 or float64; its sum is the site's weight W, computed in float64)."""

    bins: np.ndarray
    alt: np.ndarray
    depth: np.ndarray
    law: np.ndarray

    @staticmethod
    def empty() -> SoftSites:
        return SoftSites(np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros((0, 3)))

    @staticmethod
    def concatenate(parts) -> SoftSites:
        parts = [part for part in parts if len(part.bins)]
        if not parts:
            return SoftSites.empty()
        return SoftSites(*(np.concatenate([getattr(part, name) for part in parts])
                           for name in ("bins", "alt", "depth", "law")))

    @cached_property
    def _reads(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The sites' distinct (q bin, ALT, depth) read cells: the bin, ALT and depth of each distinct cell [U] and
        each site's cell [M]. A site's binomial terms depend on it only through its read cell, so every evaluation
        computes them once per cell (U is far below M at low depth)."""
        if not len(self.bins):
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.int64),
            )
        bins = np.asarray(self.bins, dtype=np.int64)
        alt = np.asarray(self.alt, dtype=np.int64)
        depth = np.asarray(self.depth, dtype=np.int64)
        span = int(depth.max()) + 1
        max_bin = int(bins.max())
        # A39-09: guard signed int64 composite packing against overflow when depth >= ~1.9e8.
        if (
            span > 0
            and int(bins.min()) >= 0
            and int(alt.min()) >= 0
            and int(depth.min()) >= 0
            and (max_bin + 1) * span * span < (1 << 62)
        ):
            keys = (bins * span + alt) * span + depth
            first, site = integer_groups(keys)
            cells = keys[first]
            return (
                cells // (span * span),
                ((cells // span) % span).astype(np.float64),
                (cells % span).astype(np.float64),
                site.ravel(),
            )
        first, site = integer_groups(bins, alt, depth)
        return bins[first], alt[first].astype(np.float64), depth[first].astype(np.float64), site

    @cached_property
    def _law(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """The law by genotype [3, M], the sites' named mass W [M], W summed per read cell [U] and sum W log W."""
        law = np.ascontiguousarray(self.law.T, dtype=np.float64)
        weight = law[0] + law[1] + law[2]
        site = self._reads[3]
        # A39-10: guard zero-weight rows against 0 * log(0) = NaN.
        pos = weight > 0.0
        wlw = float(np.dot(weight[pos], np.log(weight[pos]))) if np.any(pos) else 0.0
        return law, weight, np.bincount(site, weights=weight, minlength=len(self._reads[0])), wlw

    def posterior(self, p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Under the ALT probability p [3, Q_BINS] of each painted genotype and q bin: the sites' marginal log
        likelihood, sum over sites of W log sum_g (law_g / W) p_g^k (1 - p_g)^(d - k) (the binomial coefficient is
        common to every genotype and alpha, so dropped as in the cells), and their reads split over the genotypes by
        the posterior responsibility law_g f_g / sum_h law_h f_h, times W, as (ALT, REF) [3, Q_BINS] cells (the E-step
        of fit_population)."""
        alt_cells = np.zeros((3, Q_BINS))
        ref_cells = np.zeros((3, Q_BINS))
        if not len(self.bins):
            return 0.0, alt_cells, ref_cells
        bins, alt, depth, _ = self._reads
        ref = depth - alt
        log_f = [alt * np.log(p[g, bins]) + ref * np.log1p(-p[g, bins]) for g in range(3)]  # per read cell
        value, shares = self._mixture(log_f, shares=True)  # W r_g summed per read cell [3, U]
        for g in range(3):
            alt_cells[g] = np.bincount(bins, weights=shares[g] * alt, minlength=Q_BINS)
            ref_cells[g] = np.bincount(bins, weights=shares[g] * ref, minlength=Q_BINS)
        return value, alt_cells, ref_cells

    def log_likelihood(self, p: np.ndarray) -> float:
        """The marginal log likelihood of posterior()."""
        return self.posterior(p)[0]

    @cached_property
    def _null_reads(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Distinct (ALT, depth) read cells collapsed across q bins for alpha = 0 evaluations (F098)."""
        if not len(self.bins):
            empty_f = np.zeros(0, dtype=np.float64)
            return empty_f, empty_f, np.zeros(0, dtype=np.int64), empty_f
        _, alt_c, depth_c, site_c = self._reads
        alt_i = alt_c.astype(np.int64)
        depth_i = depth_c.astype(np.int64)
        span = int(depth_i.max()) + 1 if len(depth_i) else 1
        if span > 0 and span * span < (1 << 62):
            keys = alt_i * span + depth_i
            first, cell_map = integer_groups(keys)
            u_alt = alt_c[first]
            u_depth = depth_c[first]
        else:
            first, cell_map = integer_groups(alt_i, depth_i)
            u_alt = alt_c[first]
            u_depth = depth_c[first]
        site_null = np.ascontiguousarray(cell_map[site_c], dtype=np.int64)
        _, weight, _, _ = self._law
        cell_w = np.bincount(site_null, weights=weight, minlength=len(u_alt))
        return u_alt, u_depth, site_null, cell_w

    def null_log_likelihood(self, theta: np.ndarray) -> float:
        """The marginal log likelihood at alpha = 0, where each genotype's ALT probability theta [3] is common to every
        q bin (no per-bin lookups, no expected cells)."""
        if not len(self.bins):
            return 0.0
        alt, depth, site_null, cell_w = self._null_reads
        ref = depth - alt
        log_f = [alt * np.log(theta[g]) + ref * np.log1p(-theta[g]) for g in range(3)]
        return self._mixture(log_f, site_override=site_null, cell_weight_override=cell_w)[0]

    def null_posterior(self, theta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Marginal log likelihood and total (ALT, REF) [3] expected reads at alpha = 0 (common theta across q bins)."""
        if not len(self.bins):
            return 0.0, np.zeros(3), np.zeros(3)
        alt, depth, site_null, cell_w = self._null_reads
        ref = depth - alt
        log_f = [alt * np.log(theta[g]) + ref * np.log1p(-theta[g]) for g in range(3)]
        value, shares = self._mixture(log_f, shares=True, site_override=site_null, cell_weight_override=cell_w)
        return value, shares @ alt, shares @ ref

    def null_ll_derivs(self, err_v: float, theta: np.ndarray) -> tuple[float, float, float]:
        """Exact (ll, d(ll)/d(log e), d^2(ll)/d(log e)^2) at alpha = 0 in one pass over soft sites (F098)."""
        if not len(self.bins):
            return 0.0, 0.0, 0.0
        alt, depth, site_null, cell_w = self._null_reads
        ref = depth - alt
        law, weight, _, weight_log_weight = self._law
        t0, t1, t2 = float(theta[0]), float(theta[1]), float(theta[2])
        l0 = alt * math.log(t0) + ref * math.log1p(-t0)
        l1 = alt * math.log(t1) + ref * math.log1p(-t1)
        l2 = alt * math.log(t2) + ref * math.log1p(-t2)
        log_f = np.ascontiguousarray(np.stack((l0, l1, l2)), dtype=np.float64)
        top = np.maximum(np.maximum(l0, l1), l2)
        scaled = np.exp(log_f - top)
        d0 = err_v if _PROBABILITY_FLOOR < err_v < 1.0 - _PROBABILITY_FLOOR else 0.0
        # First and second derivatives of log f_g wrt log(e) per unique (alt, depth) cell:
        df1 = np.zeros((3, len(alt)), dtype=np.float64)
        df2 = np.zeros((3, len(alt)), dtype=np.float64)
        if d0 > 0.0:
            g0_1 = d0 * (alt / t0 - ref / (1.0 - t0))
            g0_2 = g0_1 - (d0 * d0) * (alt / (t0 * t0) + ref / ((1.0 - t0) ** 2))
            g2_1 = -d0 * (alt / t2 - ref / (1.0 - t2))
            g2_2 = g2_1 - (d0 * d0) * (alt / (t2 * t2) + ref / ((1.0 - t2) ** 2))
            df1[0] = g0_1
            df2[0] = g0_2
            df1[2] = g2_1
            df2[2] = g2_2
        with bounded_team(max(1, len(site_null) // 8192)):
            fused, d1_s, d2_s = _mixture_derivs_kernel(log_f, top, scaled, df1, df2, site_null, law, weight)
        val = fused - weight_log_weight + float(np.dot(top, cell_w))
        return val, float(d1_s), float(d2_s)

    def pop_ll_derivs_2d(self, alpha: float, err_v: float, heterozygote: float) -> tuple[float, np.ndarray, np.ndarray]:
        """Exact (ll, grad[2], hess[2,2]) of SoftSites marginal LL wrt (alpha, log e) in one parallel pass (F098)."""
        if not len(self.bins):
            return 0.0, np.zeros(2, dtype=np.float64), np.zeros((2, 2), dtype=np.float64)
        bins, alt, depth, site = self._reads
        ref = depth - alt
        law, weight, cell_w, weight_log_weight = self._law
        n_u = len(bins)
        q_u = Q_CENTRES[bins]
        theta = own_probabilities(err_v, heterozygote)
        slope = (1.0, 0.0, -1.0)
        log_f = np.empty((3, n_u), dtype=np.float64)
        df1 = np.zeros((2, 3, n_u), dtype=np.float64)
        df2 = np.zeros((3, 3, n_u), dtype=np.float64)
        own_w = 1.0 - alpha
        for g in range(3):
            raw_p = own_w * float(theta[g]) + alpha * q_u
            p_g = np.clip(raw_p, _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_FLOOR)
            log_f[g] = alt * np.log(p_g) + ref * np.log1p(-p_g)
            active = (raw_p > _PROBABILITY_FLOOR) & (raw_p < 1.0 - _PROBABILITY_FLOOR)
            if np.any(active):
                pa = p_g[active]
                ompa = 1.0 - pa
                ka = alt[active]
                ra = ref[active]
                lp = ka / pa - ra / ompa
                lpp = -(ka / (pa * pa) + ra / (ompa * ompa))
                dp_da = q_u[active] - float(theta[g])
                df1[0, g, active] = lp * dp_da
                df2[0, g, active] = lpp * dp_da * dp_da
                sg = slope[g]
                if sg != 0.0:
                    dp_du = own_w * sg * err_v
                    d2p_dadu = -sg * err_v
                    df1[1, g, active] = lp * dp_du
                    df2[1, g, active] = lpp * dp_da * dp_du + lp * d2p_dadu
                    df2[2, g, active] = lpp * dp_du * dp_du + lp * dp_du
        top = np.maximum(np.maximum(log_f[0], log_f[1]), log_f[2])
        scaled = np.exp(log_f - top)
        with bounded_team(max(1, len(site) // 8192)):
            ll_s, ga, ge, haa, hae, hee = _mixture_2d_derivs_kernel(log_f, top, scaled, df1, df2, site, law, weight)
        val = ll_s - weight_log_weight + float(np.dot(top, cell_w))
        return val, np.array([ga, ge], dtype=np.float64), np.array([[haa, hae], [hae, hee]], dtype=np.float64)

    def null_ll_derivs_3d(self, p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Exact (ll, grad[3], hess[3,3]) of SoftSites alpha=0 LL wrt logit(p[0..2]) in one parallel pass (F098)."""
        if not len(self.bins):
            return 0.0, np.zeros(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)
        alt, depth, site_null, cell_w = self._null_reads
        ref = depth - alt
        law, weight, _, weight_log_weight = self._law
        n_u = len(alt)
        log_f = np.empty((3, n_u), dtype=np.float64)
        df1 = np.zeros((3, n_u), dtype=np.float64)
        df2 = np.zeros((3, n_u), dtype=np.float64)
        for g in range(3):
            pg = float(p[g])
            log_f[g] = alt * math.log(pg) + ref * math.log1p(-pg)
            df1[g] = alt - depth * pg
            df2[g] = -depth * (pg * (1.0 - pg))
        top = np.maximum(np.maximum(log_f[0], log_f[1]), log_f[2])
        scaled = np.exp(log_f - top)
        with bounded_team(max(1, len(site_null) // 8192)):
            ll_s, grad, hess = _mixture_3d_derivs_kernel(log_f, top, scaled, df1, df2, site_null, law, weight)
        val = ll_s - weight_log_weight + float(np.dot(top, cell_w))
        return val, grad, hess

    def null_grid_log_likelihoods(self, thetas: np.ndarray) -> np.ndarray:
        """Evaluate ``null_log_likelihood`` across ``G`` error grid points in one cache-tiled pass over soft sites."""
        n_g = len(thetas)
        if not len(self.bins) or n_g == 0:
            return np.zeros(n_g, dtype=np.float64)
        alt, depth, site_null, cell_w = self._null_reads
        ref = depth - alt
        law, weight, _, weight_log_weight = self._law
        n_u = len(alt)
        log_f = np.empty((n_g, 3, n_u), dtype=np.float64)
        top = np.empty((n_g, n_u), dtype=np.float64)
        scaled = np.empty((n_g, 3, n_u), dtype=np.float64)
        for g_i in range(n_g):
            th = thetas[g_i]
            l0 = alt * math.log(th[0]) + ref * math.log1p(-th[0])
            l1 = alt * math.log(th[1]) + ref * math.log1p(-th[1])
            l2 = alt * math.log(th[2]) + ref * math.log1p(-th[2])
            t_g = np.maximum(np.maximum(l0, l1), l2)
            log_f[g_i, 0] = l0
            log_f[g_i, 1] = l1
            log_f[g_i, 2] = l2
            top[g_i] = t_g
            scaled[g_i, 0] = np.exp(l0 - t_g)
            scaled[g_i, 1] = np.exp(l1 - t_g)
            scaled[g_i, 2] = np.exp(l2 - t_g)
        with bounded_team(max(1, len(site_null) // 8192)):
            vals = _mixture_grid_kernel(log_f, top, scaled, site_null, law, weight)
        return vals - weight_log_weight + (top @ cell_w)

    def _mixture(
        self, log_f, *, shares: bool = False, site_override=None, cell_weight_override=None,
    ) -> tuple[float, np.ndarray | None]:
        """sum over sites of W log sum_g (law_g / W) f_g from log f_g [3][U] per read cell, and with ``shares`` the
        sites' W r_g summed per read cell [3, U]. The terms are scaled by the cell's largest f_g; a site whose named
        genotypes' terms all underflow against an unnamed genotype's is scaled by its own largest named term instead
        (the same value). The value is sum W log(total) - sum W log W + sum over cells of the cell's scale times its
        summed W (the last two fixed or per cell); the site terms are one fused pass of _mixture_kernel."""
        site = self._reads[3] if site_override is None else site_override
        law, weight, cell_weight_default, weight_log_weight = self._law
        cell_weight = cell_weight_default if cell_weight_override is None else cell_weight_override
        log_f = np.ascontiguousarray(np.stack(log_f), dtype=np.float64)
        top = np.maximum(np.maximum(log_f[0], log_f[1]), log_f[2])
        scaled = np.exp(log_f - top)
        cells = np.zeros((3, len(top) if shares else 0))
        empty_total = np.empty(0, dtype=np.float64)
        fused = _mixture_kernel(log_f, top, scaled, site, law, weight, cells, empty_total)
        value = fused - weight_log_weight + float(np.dot(top, cell_weight))
        return value, cells if shares else None


def population_cells(alt_i, depth_i, law_i, q) -> tuple[np.ndarray, np.ndarray, SoftSites]:
    """Sufficient statistics of library i's reads at sites with painted genotype mass and a q: (ALT, REF) [3, Q_BINS]
    of the sites whose law sits on one dosage, each weighted by its mass W, and the sites split between dosages
    (SoftSites). ``law_i`` float [L, 3] (painted_genotype_laws)."""
    law_i = np.asarray(law_i)
    # dosages with mass, column by column (numpy's reductions over a length-3 axis are slow); W > 0 iff one has mass
    dosages = (law_i[:, 0] > 0).view(np.int8) + (law_i[:, 1] > 0).view(np.int8) + (law_i[:, 2] > 0).view(np.int8)
    use = (depth_i > 0) & np.isfinite(q)
    single = np.flatnonzero(use & (dosages == 1))
    split = np.flatnonzero(use & (dosages > 1))
    law = law_i[single].astype(np.float64)
    w = law[:, 0] + law[:, 1] + law[:, 2]
    g = (law[:, 1] > 0) + 2 * (law[:, 2] > 0).astype(np.int64)  # the one dosage with mass
    cell = g * Q_BINS + q_bin(q[single])
    k = alt_i[single].astype(np.float64)
    d = depth_i[single].astype(np.float64)
    alt_cells = np.bincount(cell, weights=w * k, minlength=3 * Q_BINS).reshape(3, Q_BINS)
    ref_cells = np.bincount(cell, weights=w * (d - k), minlength=3 * Q_BINS).reshape(3, Q_BINS)
    soft = SoftSites(q_bin(q[split]), alt_i[split].astype(np.float64),
                     depth_i[split].astype(np.float64), law_i[split].astype(np.float64))
    return alt_cells, ref_cells, soft


def _concave_maximum(derivatives, lower: np.ndarray, upper: np.ndarray, start: np.ndarray | None, floor: float, *,
                     geometric: bool = False):
    """The maximiser on [lower, upper] of a concave function of one variable, for a batch of problems in lockstep, from
    ``derivatives(x) -> (first, second)`` [B]: the lower bound where the function does not rise there, the upper bound
    where it still rises there, else the root of the first derivative by Newton steps inside a bracket that every
    evaluation shrinks. A step that leaves the bracket, or is not at most half the previous one, is replaced by the
    bracket's midpoint (``geometric``: its geometric mean, for a positive variable spanning orders of magnitude), so
    the solve ends at any curvature. It stops when a step is below CONTAMINATION_SOLVER_RESOLUTION x max(|x|, floor).
    ``start``: a first point inside the bracket (None: one Newton step from the lower bound). A problem without
    information (first derivative zero everywhere) ends at the lower bound: ties go to the smaller value."""

    def newton_from(x, first, second):  # outside every bracket where the curvature is not negative
        return x - np.divide(first, second, out=np.full(first.shape, -np.inf), where=second < 0.0)

    def middle(low, high):
        return np.sqrt(low * high) if geometric else 0.5 * (low + high)

    first_low, second_low = derivatives(lower)
    at_low = ~(first_low > 0.0)
    at_high = ~at_low & ~(derivatives(upper)[0] < 0.0)
    active = ~(at_low | at_high)
    low, high = lower.copy(), upper.copy()
    if start is None:
        start = newton_from(lower, first_low, second_low)
    inside = (start > low) & (start < high)
    x = np.where(at_low, lower, np.where(at_high, upper, np.where(inside, start, middle(low, high))))
    previous = high - low
    for _ in range(_SOLVER_STEPS):
        if not active.any():
            break
        first, second = derivatives(x)
        low = np.where(active & (first > 0.0), x, low)
        high = np.where(active & (first < 0.0), x, high)
        newton = newton_from(x, first, second)
        accepted = (newton > low) & (newton < high) & (np.abs(newton - x) <= 0.5 * previous)
        proposal = np.where(accepted, newton, middle(low, high))
        move = np.abs(proposal - x)
        resolution = _SOLVER_RESOLUTION * np.maximum(np.abs(x), floor)
        done = (first == 0.0) | (move <= resolution) | (high - low <= resolution)
        x = np.where(active & (first != 0.0), proposal, x)
        previous = np.where(active, move, previous)
        active = active & ~done
    return x


def _solve_cells(alt: np.ndarray, ref: np.ndarray, slope: np.ndarray, base: np.ndarray, foreign: np.ndarray):
    """The maximum over alpha in ALPHA_BOUNDS and the own error e in ERROR_BOUNDS of the cells log likelihood

        sum over cells c of A_c log p_c + R_c log(1 - p_c),   p_c = (1 - alpha) (slope_c e + base_c) + alpha foreign_c,

    for a batch of B problems in lockstep: alt, ref float64 [B, M]; slope, base [M] (homozygous REF cells (1, 0),
    heterozygous (0, h), homozygous ALT (-1, 1), so slope_c e + base_c = theta_e(g)); foreign [B, M] or [M]. Returns
    (alpha, e, log likelihood, e at alpha = 0, log likelihood at alpha = 0), each [B].

    In (u, alpha), u = (1 - alpha) e, every p_c is affine, so the log likelihood is concave on the convex set the
    bounds cut out. Where the cells identify both parameters the optimum is unique. Use two one-dimensional concave
    solves (_concave_maximum): inside, e for a fixed alpha (p_c is affine in e); outside, alpha on the profile
    max over e, which is concave (a partial maximum of a concave function over a convex set) with first derivative the
    partial derivative in alpha at the inner optimum (envelope) and second derivative the Schur complement where e is
    inside its bounds. At alpha = 0 the own error is the homozygous cells' minor-read fraction, clipped to the bounds.
    Ties go to the smallest alpha, then the smallest e. An alpha that does not raise
    the log likelihood above its alpha = 0 value is reported as 0."""
    n_problems = alt.shape[0]
    error_low, error_top = (float(bound) for bound in ERROR_BOUNDS)
    alpha_low, alpha_top = (float(bound) for bound in ALPHA_BOUNDS)
    keep = ((alt > 0.0) | (ref > 0.0)).any(axis=0)
    zeros = np.zeros(n_problems)
    if not keep.any():
        floor = np.full(n_problems, error_low)
        return zeros, floor, zeros.copy(), floor.copy(), zeros.copy()
    a, r, s, t = alt[:, keep], ref[:, keep], slope[keep], base[keep]
    f = np.broadcast_to(foreign, alt.shape)[:, keep]
    homozygous = s != 0.0
    a_h, r_h, s_h, t_h, f_h = a[:, homozygous], r[:, homozygous], s[homozygous], t[homozygous], f[:, homozygous]
    low = np.full(n_problems, error_low)
    top = np.full(n_problems, error_top)

    def log_likelihood(alpha: np.ndarray, error: np.ndarray) -> np.ndarray:
        p = (1.0 - alpha)[:, None] * (s * error[:, None] + t) + alpha[:, None] * f
        return (a * np.log(p)).sum(axis=1) + (r * np.log1p(-p)).sum(axis=1)

    def own_error(alpha: np.ndarray, start: np.ndarray) -> np.ndarray:
        """argmax over e at fixed alpha [B]: only the homozygous cells depend on e (slope +-1)."""
        own = 1.0 - alpha

        def derivatives(error: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            p = own[:, None] * (s_h * error[:, None] + t_h) + alpha[:, None] * f_h
            first = a_h / p - r_h / (1.0 - p)
            second = a_h / (p * p) + r_h / ((1.0 - p) * (1.0 - p))
            return own * (first @ s_h), -(own * own) * second.sum(axis=1)

        return _concave_maximum(derivatives, low, top, start, error_low, geometric=True)

    # alpha = 0: the own error in closed form (the binomial maximum over the homozygous cells)
    minor = a_h @ (s_h > 0.0) + r_h @ (s_h < 0.0)
    reads = a_h.sum(axis=1) + r_h.sum(axis=1)
    null_error = np.clip(np.divide(minor, reads, out=low.copy(), where=reads > 0.0), error_low, error_top)
    null = log_likelihood(zeros, null_error)
    warm = [null_error]

    def profile_derivatives(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        error = warm[0] = own_error(alpha, warm[0])
        shift = f - (s * error[:, None] + t)  # dp / d alpha
        p = f - (1.0 - alpha)[:, None] * shift
        first = a / p - r / (1.0 - p)
        second = -(a / (p * p) + r / ((1.0 - p) * (1.0 - p)))
        own = 1.0 - alpha
        d_alpha = (first * shift).sum(axis=1)
        d_alpha_alpha = (second * shift * shift).sum(axis=1)
        d_error_error = own * own * (second @ (s * s))
        d_error_alpha = own * ((second * shift) @ s) - first @ s
        inside = (error > low) & (error < top) & (d_error_error < 0.0)
        schur = d_error_alpha * d_error_alpha / np.where(inside, d_error_error, -1.0)
        return d_alpha, np.where(inside, d_alpha_alpha - schur, d_alpha_alpha)

    alpha = _concave_maximum(
        profile_derivatives, np.full(n_problems, alpha_low), np.full(n_problems, alpha_top), None, 1.0
    )
    error = own_error(alpha, warm[0])

    # Smooth ridge transition when observed heterozygotes are uninformative and all observed homozygotes have
    # nearly identical foreign mismatch probability q: continuously blends into the minimum-alpha ridge point
    # over q_max - q in [0, 1e-10] instead of switching discontinuously at float64 eps (D08-32).
    if homozygous.any():
        occupied = (a_h > 0.0) | (r_h > 0.0)
        mismatch = (f_h - t_h) * s_h
        q = np.min(mismatch, axis=1, where=occupied, initial=1.0)
        q_max = np.max(mismatch, axis=1, where=occupied, initial=0.0)
        rounding = np.finfo(np.float64).eps
        het_info = ((s == 0.0) & (np.abs(f - t) > rounding) & ((a > 0.0) | (r > 0.0))).any(axis=1)
        ridge_band = 1e-10
        span = np.maximum(q_max - q, 0.0)
        w_ridge = np.where((reads > 0.0) & ~het_info, _smoothstep_array((ridge_band - span) / ridge_band), 0.0)
        active_ridge = w_ridge > 0.0
        if active_ridge.any():
            rate = minor[active_ridge] / reads[active_ridge]
            e_r = null_error[active_ridge]
            shift = q[active_ridge] - e_r
            share = np.divide(rate - e_r, shift, out=np.zeros_like(e_r), where=shift != 0.0)
            a_ridge = np.clip(share, alpha_low, alpha_top)
            wr = w_ridge[active_ridge]
            alpha[active_ridge] = (1.0 - wr) * alpha[active_ridge] + wr * a_ridge
            error[active_ridge] = (1.0 - wr) * error[active_ridge] + wr * e_r
    value = log_likelihood(alpha, error)
    # Keep continuous positive alpha down to 0 without the 1e-12 deadzone snap (D08-01, D08-32).
    found = (alpha > 0.0) & (value > null)
    return (
        np.where(found, alpha, 0.0),
        np.where(found, error, null_error),
        np.where(found, value, null),
        null_error,
        null,
    )


def _genotype_cells(heterozygote: float, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(slope, base) [3 width] of theta_e(g) = slope e + base over (g, x) cells flattened g-major: (1, 0), (0, h),
    (-1, 1). h is kept inside the probability floor so that a heterozygous cell's logarithms stay finite."""
    h = min(max(float(heterozygote), _PROBABILITY_FLOOR), 1.0 - _PROBABILITY_FLOOR)
    return np.repeat([1.0, 0.0, -1.0], width), np.repeat([0.0, h, 1.0], width)


def _profile(alt_cells, ref_cells, heterozygote: float, foreign: np.ndarray) -> AlphaFit:
    """The joint maximum over alpha and the own error of a cells log likelihood, sum over cells (g, x) of
    A log p + R log(1 - p) with p = (1 - alpha) theta_e(g) + alpha foreign(x) (foreign: the q-bin centres or the donor's
    phi), and its maximum at alpha = 0 (_solve_cells)."""
    foreign = np.asarray(foreign, dtype=np.float64)
    slope, base = _genotype_cells(heterozygote, len(foreign))
    alpha, error, value, _, null = _solve_cells(
        np.ascontiguousarray(alt_cells, dtype=np.float64).reshape(1, -1),
        np.ascontiguousarray(ref_cells, dtype=np.float64).reshape(1, -1),
        slope, base, np.tile(foreign, 3),
    )
    return AlphaFit(alpha=float(alpha[0]), error=float(error[0]), log_likelihood=float(value[0]),
                    log_likelihood_null=float(null[0]))


def _marginal_null(alt_cells, ref_cells, heterozygote: float, soft: SoftSites) -> tuple[float, float]:
    """(own error, log likelihood) at the maximum over the own error of the marginal likelihood at alpha = 0, where
    each genotype's ALT probability is common to every q bin: the cells' binomial terms plus the soft sites' mixture
    (exact: no latent maximisation). The mixture need not be concave in e, so the maximum is taken by a log-spaced
    scan of ERROR_BOUNDS followed by bounded Brent refinement between the best point's neighbours (the pattern of
    fidelity.rate_update); the scanned point is kept when the refinement does not beat it."""
    from scipy.optimize import minimize_scalar

    cells_alt, cells_ref = alt_cells.sum(axis=1), ref_cells.sum(axis=1)

    def value(log_error: float) -> float:
        theta = np.clip(own_probabilities(math.exp(log_error), heterozygote), _PROBABILITY_FLOOR,
                        1.0 - _PROBABILITY_FLOOR)
        return float((cells_alt * np.log(theta) + cells_ref * np.log1p(-theta)).sum()) + soft.null_log_likelihood(theta)

    grid = np.linspace(math.log(ERROR_BOUNDS[0]), math.log(ERROR_BOUNDS[1]), _ERROR_SCAN_POINTS)
    if len(soft.bins):
        thetas = np.stack(
            [
                np.clip(own_probabilities(math.exp(float(x)), heterozygote), _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_FLOOR)
                for x in grid
            ],
            axis=0,
        )
        cell_terms = (cells_alt[None, :] * np.log(thetas) + cells_ref[None, :] * np.log1p(-thetas)).sum(axis=1)
        soft_terms = soft.null_grid_log_likelihoods(thetas)
        values = [float(cell_terms[i] + soft_terms[i]) for i in range(len(grid))]
    else:
        values = [value(float(x)) for x in grid]
    n_grid = len(grid)
    # Refine top-2 local maxima on the log-error scan (plus overall argmax & bounds) to prevent bimodal
    # bracket-switch jumps (D08-32).
    local_max = [
        i for i in range(n_grid)
        if (i == 0 or values[i] >= values[i - 1]) and (i == n_grid - 1 or values[i] >= values[i + 1])
    ]
    best = int(np.argmax(values))  # ties: the first (smallest) error
    if best not in local_max:
        local_max.append(best)
    local_max.sort(key=lambda idx: (-values[idx], idx))
    found, found_value = float(grid[best]), values[best]
    seen_brackets: set[tuple[int, int]] = set()
    def value_and_deriv(log_error: float) -> tuple[float, float, float]:
        err_v = math.exp(log_error)
        theta = np.clip(own_probabilities(err_v, heterozygote), _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_FLOOR)
        c_val = float((cells_alt * np.log(theta) + cells_ref * np.log1p(-theta)).sum())
        if not len(soft.bins):
            # Derivative wrt log(e): d theta_0 / d log(e) = e, d theta_2 / d log(e) = -e (when unclamped).
            d0 = err_v if _PROBABILITY_FLOOR < err_v < 1.0 - _PROBABILITY_FLOOR else 0.0
            t0, t2 = float(theta[0]), float(theta[2])
            g1 = d0 * (float(cells_alt[0]) / t0 - float(cells_ref[0]) / (1.0 - t0)
                       - float(cells_alt[2]) / t2 + float(cells_ref[2]) / (1.0 - t2))
            g2 = g1 - d0 * d0 * (float(cells_alt[0]) / (t0 * t0) + float(cells_ref[0]) / ((1.0 - t0) ** 2)
                                 + float(cells_alt[2]) / (t2 * t2) + float(cells_ref[2]) / ((1.0 - t2) ** 2))
            return c_val, g1, g2
        # Soft-site exact log-likelihood, 1st and 2nd derivative wrt log(e) in one pass.
        s_val, s_g1, s_g2 = soft.null_ll_derivs(err_v, theta)
        d0 = err_v if _PROBABILITY_FLOOR < err_v < 1.0 - _PROBABILITY_FLOOR else 0.0
        t0, t2 = float(theta[0]), float(theta[2])
        c_g1 = d0 * (float(cells_alt[0]) / t0 - float(cells_ref[0]) / (1.0 - t0)
                     - float(cells_alt[2]) / t2 + float(cells_ref[2]) / (1.0 - t2))
        c_g2 = c_g1 - d0 * d0 * (float(cells_alt[0]) / (t0 * t0) + float(cells_ref[0]) / ((1.0 - t0) ** 2)
                                 + float(cells_alt[2]) / (t2 * t2) + float(cells_ref[2]) / ((1.0 - t2) ** 2))
        return c_val + s_val, c_g1 + s_g1, c_g2 + s_g2

    for peak in local_max[:2]:
        lo_i, hi_i = max(0, peak - 1), min(n_grid - 1, peak + 1)
        if (lo_i, hi_i) in seen_brackets:
            continue
        seen_brackets.add((lo_i, hi_i))
        low, high = float(grid[lo_i]), float(grid[hi_i])
        # Safeguarded 1D Newton with exact derivatives in log(e); falls back to Brent only if non-smooth/stalled.
        x_cur = float(grid[peak])
        v_cur, g1, g2 = value_and_deriv(x_cur)
        best_x, best_v = x_cur, v_cur
        lo_b, hi_b = low, high
        newton_ok = False
        for _ in range(12):
            if g1 > 0.0 and x_cur > lo_b:
                lo_b = x_cur
            elif g1 < 0.0 and x_cur < hi_b:
                hi_b = x_cur
            if g2 < 0.0 and (abs(g1) <= 1e-8 or 0.5 * (g1 * g1) / (-g2) <= _EM_TOLERANCE * (1.0 + abs(v_cur))):
                newton_ok = True
                break
            if g2 == 0.0 and abs(g1) <= 1e-10:
                newton_ok = True
                break
            if g2 < 0.0:
                step = -g1 / g2
                x_nxt = x_cur + step
                if lo_b < x_nxt < hi_b:
                    v_nxt, g1_nxt, g2_nxt = value_and_deriv(x_nxt)
                    if v_nxt >= v_cur:
                        if v_nxt > best_v:
                            best_x, best_v = x_nxt, v_nxt
                        if abs(x_nxt - x_cur) <= _SOLVER_RESOLUTION and g2_nxt <= 0.0:
                            newton_ok = True
                            break
                        x_cur, v_cur, g1, g2 = x_nxt, v_nxt, g1_nxt, g2_nxt
                        continue
            break
        if not newton_ok and hi_b - lo_b > _SOLVER_RESOLUTION:
            refined = float(minimize_scalar(lambda x: -value(x), bounds=(lo_b, hi_b), method="bounded",
                                            options={"xatol": _SOLVER_RESOLUTION}).x)
            refined_value = value(refined)
            if refined_value > best_v:
                best_x, best_v = refined, refined_value
        if best_v > found_value:
            found, found_value = best_x, best_v
    return float(min(ERROR_BOUNDS[1], max(ERROR_BOUNDS[0], math.exp(found)))), found_value


def fit_population(alt_cells, ref_cells, heterozygote: float, soft: SoftSites | None = None, *,
                   support_from: float = 0.0) -> AlphaFit:
    """alpha and the own error under the population law from (g, q-bin) cells and the soft sites (their genotype
    mixture); q at the bin centre; the heterozygote ALT mean h from the evidence read model.

    With soft sites the marginal likelihood (cells plus each soft site's mixture over its painted genotype law) is
    maximised by EM over the soft sites' genotypes: the E-step splits each soft site's reads over g by its posterior
    responsibility at the current fit (SoftSites.posterior), the M-step is the cells fit (_profile: alpha and the own
    error both continuous) on the cells plus those expected reads. It starts from the cells' own fit. EM never lowers
    the marginal likelihood; it stops at the first step that gains less than CONTAMINATION_EM_TOLERANCE x (1 + its
    magnitude), CONTAMINATION_EM_STEPS bounding the loop. The fit then reports the marginal log likelihood and its
    maximum at alpha = 0 over the same own-error domain (_marginal_null).

    zero_alpha_support is computed for alpha >= support_from and is 0 below: population_flags reads it only for an
    excess of at least its alpha floor, so a caller passing that floor skips the reference where no decision reads
    it."""
    centres = Q_CENTRES
    soft = SoftSites.empty() if soft is None else soft
    alt_cells = np.asarray(alt_cells, dtype=np.float64)
    ref_cells = np.asarray(ref_cells, dtype=np.float64)

    def probabilities(alpha: float, error: float) -> np.ndarray:
        theta = own_probabilities(error, heterozygote)[:, None]
        return np.clip((1.0 - alpha) * theta + alpha * centres[None, :], _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_FLOOR)

    def converged(gain: float, value: float) -> bool:
        return not gain > _EM_TOLERANCE * (1.0 + abs(value))

    fit = _profile(alt_cells, ref_cells, heterozygote, centres)
    expected_alt = expected_ref = np.zeros((3, Q_BINS))
    if len(soft.bins):

        def marginal(alpha: float, error: float) -> tuple[float, np.ndarray, np.ndarray]:
            p = probabilities(alpha, error)
            value, soft_alt, soft_ref = soft.posterior(p)
            return float((alt_cells * np.log(p) + ref_cells * np.log1p(-p)).sum()) + value, soft_alt, soft_ref

        def marginal_2d(alpha: float, log_err: float) -> tuple[float, np.ndarray, np.ndarray]:
            err_v = min(err_hi, max(err_lo, math.exp(log_err)))
            p = probabilities(alpha, err_v)
            val_c = float((alt_cells * np.log(p) + ref_cells * np.log1p(-p)).sum())
            val_s, g_s, h_s = soft.pop_ll_derivs_2d(alpha, err_v, heterozygote)
            # Hard-cell derivatives wrt (alpha, log e)
            theta = own_probabilities(err_v, heterozygote)
            slope = (1.0, 0.0, -1.0)
            own_w = 1.0 - alpha
            g_c = np.zeros(2, dtype=np.float64)
            h_c = np.zeros((2, 2), dtype=np.float64)
            for g in range(3):
                ac_g, rc_g = alt_cells[g], ref_cells[g]
                raw_p = own_w * float(theta[g]) + alpha * centres
                act = ((ac_g > 0.0) | (rc_g > 0.0)) & (raw_p > _PROBABILITY_FLOOR) & (raw_p < 1.0 - _PROBABILITY_FLOOR)
                if not np.any(act):
                    continue
                pa = p[g, act]
                ompa = 1.0 - pa
                ka, ra = ac_g[act], rc_g[act]
                lp = ka / pa - ra / ompa
                lpp = -(ka / (pa * pa) + ra / (ompa * ompa))
                dp_da = centres[act] - float(theta[g])
                g_c[0] += float(np.dot(lp, dp_da))
                h_c[0, 0] += float(np.dot(lpp, dp_da * dp_da))
                sg = slope[g]
                if sg != 0.0:
                    dp_du = own_w * sg * err_v
                    d2p_dadu = -sg * err_v
                    g_c[1] += float(lp.sum()) * dp_du
                    h_c[0, 1] += float(np.dot(lpp, dp_da)) * dp_du + float(lp.sum()) * d2p_dadu
                    h_c[1, 1] += float(lpp.sum()) * (dp_du * dp_du) + float(lp.sum()) * dp_du
            h_c[1, 0] = h_c[0, 1]
            return val_c + val_s, g_c + g_s, h_c + h_s

        alpha_lo, alpha_hi = float(ALPHA_BOUNDS[0]), float(ALPHA_BOUNDS[1])
        err_lo, err_hi = float(ERROR_BOUNDS[0]), float(ERROR_BOUNDS[1])
        log_err_lo, log_err_hi = math.log(err_lo), math.log(err_hi)
        # One initial EM pass to obtain a strong warm start and verify initial responsibilities.
        value, expected_alt, expected_ref = marginal(fit.alpha, fit.error)
        step0 = _profile(alt_cells + expected_alt, ref_cells + expected_ref, heterozygote, centres)
        v0, a0_e, r0_e = marginal(step0.alpha, step0.error)
        em_steps = 1
        gain0 = v0 - value
        if gain0 > 0.0:
            fit, value, expected_alt, expected_ref = step0, v0, a0_e, r0_e
        # Safeguarded 2D projected Newton on (alpha, log e) using exact Louis-identity Hessian (F098):
        # strictly monotone via backtracking and falls back to safeguarded SQUAREM/EM if stalled.
        if not converged(gain0, value):
            cur_a = min(alpha_hi, max(alpha_lo, float(fit.alpha)))
            cur_le = min(log_err_hi, max(log_err_lo, math.log(min(err_hi, max(err_lo, float(fit.error))))))
            cur_v, cur_g, cur_h = marginal_2d(cur_a, cur_le)
            if cur_v > value:
                value = cur_v
                fit = AlphaFit(alpha=cur_a, error=min(err_hi, max(err_lo, math.exp(cur_le))),
                               log_likelihood=cur_v, log_likelihood_null=fit.log_likelihood_null)
            newton_converged = False
            for _ in range(18):
                # Active box constraints for maximization.
                free = [
                    not ((cur_a <= alpha_lo and cur_g[0] <= 0.0) or (cur_a >= alpha_hi and cur_g[0] >= 0.0)),
                    not ((cur_le <= log_err_lo and cur_g[1] <= 0.0) or (cur_le >= log_err_hi and cur_g[1] >= 0.0)),
                ]
                pg_norm = max(abs(cur_g[0]) if free[0] else 0.0, abs(cur_g[1]) if free[1] else 0.0)
                if pg_norm <= 1e-8:
                    newton_converged = True
                    break
                # Compute damped Newton ascent direction on free coordinates.
                step = np.zeros(2, dtype=np.float64)
                unshifted_spd = False
                if free[0] and free[1]:
                    h00, h01, h11 = float(cur_h[0, 0]), float(cur_h[0, 1]), float(cur_h[1, 1])
                    # Negative Hessian M = -H should be SPD; shift diagonal if needed.
                    m00, m01, m11 = -h00, -h01, -h11
                    tr = m00 + m11
                    det = m00 * m11 - m01 * m01
                    if m00 <= 0.0 or m11 <= 0.0 or det <= 1e-18 * max(1.0, tr * tr):
                        disc = math.sqrt(max(0.0, (m00 - m11) ** 2 + 4.0 * m01 * m01))
                        lam_min = 0.5 * (tr - disc)
                        shift_d = max(1e-6, -lam_min + 1e-4 * max(1.0, abs(tr)))
                        m00 += shift_d
                        m11 += shift_d
                        det = m00 * m11 - m01 * m01
                    else:
                        unshifted_spd = True
                    step[0] = (m11 * cur_g[0] - m01 * cur_g[1]) / det
                    step[1] = (-m01 * cur_g[0] + m00 * cur_g[1]) / det
                elif free[0]:
                    if cur_h[0, 0] < -1e-12:
                        unshifted_spd = True
                        denom = -float(cur_h[0, 0])
                    else:
                        denom = max(1.0, abs(float(cur_g[0])))
                    step[0] = float(cur_g[0]) / denom
                elif free[1]:
                    if cur_h[1, 1] < -1e-12:
                        unshifted_spd = True
                        denom = -float(cur_h[1, 1])
                    else:
                        denom = max(1.0, abs(float(cur_g[1])))
                    step[1] = float(cur_g[1]) / denom
                # Scale-invariant Newton decrement check (nats) on unshifted SPD Hessian before step capping.
                g_dot_s = (float(cur_g[0]) * float(step[0]) if free[0] else 0.0) + (
                    float(cur_g[1]) * float(step[1]) if free[1] else 0.0
                )
                if unshifted_spd and 0.5 * g_dot_s <= _EM_TOLERANCE * (1.0 + abs(cur_v)):
                    newton_converged = True
                    break
                # Cap extreme single-step jumps in log(e) or alpha.
                scale_s = max(abs(step[0]) / 0.25, abs(step[1]) / 2.0, 1.0)
                step /= scale_s
                if float(np.dot(cur_g, step)) <= 0.0:
                    break
                moved = False
                for frac in (1.0, 0.5, 0.25, 0.125, 0.03125):
                    na = min(alpha_hi, max(alpha_lo, cur_a + frac * step[0]))
                    nle = min(log_err_hi, max(log_err_lo, cur_le + frac * step[1]))
                    if na == cur_a and nle == cur_le:
                        continue
                    nv, ng, nh = marginal_2d(na, nle)
                    if nv >= cur_v:
                        gain_n = nv - cur_v
                        cur_a, cur_le, cur_v, cur_g, cur_h = na, nle, nv, ng, nh
                        moved = True
                        if (
                            unshifted_spd
                            and gain_n >= 0.0
                            and converged(gain_n, cur_v)
                            and max(abs(frac * step[0]), abs(frac * step[1])) <= 1e-9
                        ):
                            newton_converged = True
                        break
                if newton_converged or not moved:
                    break
            new_e = min(err_hi, max(err_lo, math.exp(cur_le)))
            if cur_v >= value:
                value = cur_v
                fit = AlphaFit(alpha=cur_a, error=new_e, log_likelihood=cur_v, log_likelihood_null=fit.log_likelihood_null)
            # Refresh expected responsibilities only if needed (EM fallback or zero_alpha_support warm start).
            if not newton_converged:
                value, expected_alt, expected_ref = marginal(fit.alpha, fit.error)
                while em_steps < _EM_STEPS:
                    x0_a, x0_le = fit.alpha, math.log(min(err_hi, max(err_lo, fit.error)))
                    step1 = _profile(alt_cells + expected_alt, ref_cells + expected_ref, heterozygote, centres)
                    v1, a1, r1 = marginal(step1.alpha, step1.error)
                    em_steps += 1
                    gain1 = v1 - value
                    if gain1 > 0.0:
                        fit, value, expected_alt, expected_ref = step1, v1, a1, r1
                    if converged(gain1, value) or em_steps >= _EM_STEPS:
                        break
                    x1_a, x1_le = step1.alpha, math.log(min(err_hi, max(err_lo, step1.error)))
                    step2 = _profile(alt_cells + expected_alt, ref_cells + expected_ref, heterozygote, centres)
                    x2_a, x2_le = step2.alpha, math.log(min(err_hi, max(err_lo, step2.error)))
                    ra, rle = x1_a - x0_a, x1_le - x0_le
                    va, vle = (x2_a - x1_a) - ra, (x2_le - x1_le) - rle
                    r_norm2 = ra * ra + rle * rle
                    v_norm2 = va * va + vle * vle
                    accepted_sq = False
                    if v_norm2 > 1e-30 and r_norm2 > 1e-30:
                        s_step = max(-64.0, -math.sqrt(r_norm2 / v_norm2))
                        if s_step < -1.05:
                            xa = min(alpha_hi, max(alpha_lo, x0_a - 2.0 * s_step * ra + s_step * s_step * va))
                            xle = min(log_err_hi, max(log_err_lo, x0_le - 2.0 * s_step * rle + s_step * s_step * vle))
                            xe = min(err_hi, max(err_lo, math.exp(xle)))
                            vs, as_, rs_ = marginal(xa, xe)
                            if vs > value:
                                step_s = _profile(alt_cells + as_, ref_cells + rs_, heterozygote, centres)
                                v_fin, a_fin, r_fin = marginal(step_s.alpha, step_s.error)
                                em_steps += 1
                                if v_fin >= vs:
                                    gain_s = v_fin - value
                                    fit, value, expected_alt, expected_ref = step_s, v_fin, a_fin, r_fin
                                    accepted_sq = True
                                    if converged(gain_s, value):
                                        break
                                else:
                                    gain_s = vs - value
                                    fit = AlphaFit(alpha=xa, error=xe, log_likelihood=vs, log_likelihood_null=fit.log_likelihood_null)
                                    value, expected_alt, expected_ref = vs, as_, rs_
                                    accepted_sq = True
                                    if converged(gain_s, value):
                                        break
                    if not accepted_sq:
                        v2, a2, r2 = marginal(step2.alpha, step2.error)
                        em_steps += 1
                        gain2 = v2 - value
                        if gain2 > 0.0:
                            fit, value, expected_alt, expected_ref = step2, v2, a2, r2
                        if converged(gain2, value):
                            break
        null_error, null = _marginal_null(alt_cells, ref_cells, heterozygote, soft)
        if fit.alpha == 0.0 and value > null:  # EM ended at alpha = 0 above the scan's maximum: the same reference
            null_error, null = fit.error, value
        if not value > null:  # no alpha > 0 beats the best alpha = 0 fit, which is then the maximum
            return AlphaFit(alpha=0.0, error=null_error, log_likelihood=null, log_likelihood_null=null)
        fit = AlphaFit(alpha=fit.alpha, error=fit.error, log_likelihood=value, log_likelihood_null=null)
    if fit.alpha == 0.0 or fit.alpha < support_from:
        return fit

    # At alpha = 0, fit a constant ALT fraction for each painted genotype.
    # This reference can explain own-error and balance shifts unconnected to q. With soft sites the fractions are
    # maximised in logit space by exact 3D safeguarded Newton (falling back to EM if needed; F098).
    cells_alt, cells_ref = alt_cells.sum(axis=1), ref_cells.sum(axis=1)
    cells_dep = cells_alt + cells_ref

    def _m_p(soft_alt_totals, soft_ref_totals) -> np.ndarray:
        alt = cells_alt + soft_alt_totals
        depth = alt + cells_ref + soft_ref_totals
        return np.clip(np.divide(alt, depth, out=np.full(3, 0.5), where=depth > 0), _PROBABILITY_FLOOR,
                       1.0 - _PROBABILITY_FLOOR)

    def reference_at_p(p: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        value, next_alt, next_ref = soft.null_posterior(p)
        return float((cells_alt * np.log(p) + cells_ref * np.log1p(-p)).sum()) + value, next_alt, next_ref

    if not len(soft.bins):
        p_ref = _m_p(np.zeros(3), np.zeros(3))
        reference = float((cells_alt * np.log(p_ref) + cells_ref * np.log1p(-p_ref)).sum())
    else:
        # Warm start from the fitted alpha=0 genotype probabilities (no extra soft.posterior pass needed).
        z_lo = math.log(_PROBABILITY_FLOOR / (1.0 - _PROBABILITY_FLOOR))
        z_hi = -z_lo

        def _p_from_z(zv: np.ndarray) -> np.ndarray:
            out_p = np.empty(3, dtype=np.float64)
            for j in range(3):
                zj = float(zv[j])
                if zj >= 0.0:
                    pj = 1.0 / (1.0 + math.exp(-zj))
                else:
                    ez = math.exp(zj)
                    pj = ez / (1.0 + ez)
                out_p[j] = min(1.0 - _PROBABILITY_FLOOR, max(_PROBABILITY_FLOOR, pj))
            return out_p

        def _ref_3d(zv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
            pv = _p_from_z(zv)
            val_c = float((cells_alt * np.log(pv) + cells_ref * np.log1p(-pv)).sum())
            val_s, gs, hs = soft.null_ll_derivs_3d(pv)
            g_tot = gs.copy()
            h_tot = hs.copy()
            for j in range(3):
                g_tot[j] += float(cells_alt[j] - cells_dep[j] * pv[j])
                h_tot[j, j] -= float(cells_dep[j] * pv[j] * (1.0 - pv[j]))
            return val_c + val_s, g_tot, h_tot, pv

        p_init = np.clip(own_probabilities(fit.error, heterozygote), _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_FLOOR)
        z_cur = np.clip(np.log(p_init / (1.0 - p_init)), z_lo, z_hi)
        reference, g3, h3, p_ref = _ref_3d(z_cur)
        ref_newton_ok = False
        for _ in range(20):
            free_idx = [
                j for j in range(3)
                if not ((z_cur[j] <= z_lo + 1e-12 and g3[j] <= 0.0) or (z_cur[j] >= z_hi - 1e-12 and g3[j] >= 0.0))
            ]
            if not free_idx:
                ref_newton_ok = True
                break
            pg3 = max(abs(float(g3[j])) for j in free_idx)
            if pg3 <= 1e-8:
                ref_newton_ok = True
                break
            gf = g3[free_idx]
            mf = -h3[np.ix_(free_idx, free_idx)]
            # Ensure negative Hessian M is SPD via eigenvalue shift (3x3 symmetric).
            eigvals = np.linalg.eigvalsh(mf)
            lam_min = float(eigvals[0])
            unshifted_spd = True
            if lam_min <= 1e-10 * max(1.0, float(eigvals[-1])):
                unshifted_spd = False
                mf = mf + (max(1e-6, -lam_min + 1e-4 * max(1.0, float(abs(eigvals[-1]))))) * np.eye(len(free_idx))
            try:
                sf = np.linalg.solve(mf, gf)
            except np.linalg.LinAlgError:
                break
            if unshifted_spd and 0.5 * float(np.dot(gf, sf)) <= _EM_TOLERANCE * (1.0 + abs(reference)):
                ref_newton_ok = True
                break
            step3 = np.zeros(3, dtype=np.float64)
            for idx_k, j in enumerate(free_idx):
                step3[j] = float(sf[idx_k])
            max_s = float(np.max(np.abs(step3)))
            if max_s > 4.0:
                step3 *= 4.0 / max_s
            if float(np.dot(g3, step3)) <= 0.0:
                break
            moved = False
            for frac in (1.0, 0.5, 0.25, 0.125, 0.03125):
                zn = np.clip(z_cur + frac * step3, z_lo, z_hi)
                if np.array_equal(zn, z_cur):
                    continue
                nv, ng, nh, npv = _ref_3d(zn)
                if nv >= reference:
                    gain3 = nv - reference
                    z_cur, reference, g3, h3, p_ref = zn, nv, ng, nh, npv
                    moved = True
                    if (
                        unshifted_spd
                        and gain3 >= 0.0
                        and converged(gain3, reference)
                        and float(np.max(np.abs(frac * step3))) <= 1e-8
                    ):
                        ref_newton_ok = True
                    break
            if ref_newton_ok or not moved:
                break
        if not ref_newton_ok:
            reference, soft_alt, soft_ref = reference_at_p(p_ref)
            ref_steps = 0
            while ref_steps < _EM_STEPS:
                p0 = p_ref
                p1 = _m_p(soft_alt, soft_ref)
                v1, a1, r1 = reference_at_p(p1)
                ref_steps += 1
                gain1 = v1 - reference
                if gain1 > 0.0:
                    p_ref, reference, soft_alt, soft_ref = p1, v1, a1, r1
                if converged(gain1, reference) or ref_steps >= _EM_STEPS:
                    break
                p2 = _m_p(soft_alt, soft_ref)
                r_vec = p1 - p0
                v_vec = (p2 - p1) - r_vec
                rn2 = float(np.dot(r_vec, r_vec))
                vn2 = float(np.dot(v_vec, v_vec))
                accepted_sq = False
                if vn2 > 1e-30 and rn2 > 1e-30:
                    s_step = max(-64.0, -math.sqrt(rn2 / vn2))
                    if s_step < -1.05:
                        p_sq = np.clip(p0 - 2.0 * s_step * r_vec + s_step * s_step * v_vec,
                                       _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_FLOOR)
                        vs, as_, rs_ = reference_at_p(p_sq)
                        if vs > reference:
                            p_fin = _m_p(as_, rs_)
                            v_fin, a_fin, r_fin = reference_at_p(p_fin)
                            ref_steps += 1
                            if v_fin >= vs:
                                gain_s = v_fin - reference
                                p_ref, reference, soft_alt, soft_ref = p_fin, v_fin, a_fin, r_fin
                                accepted_sq = True
                                if converged(gain_s, reference):
                                    break
                            else:
                                gain_s = vs - reference
                                p_ref, reference, soft_alt, soft_ref = p_sq, vs, as_, rs_
                                accepted_sq = True
                                if converged(gain_s, reference):
                                    break
                if not accepted_sq:
                    v2, a2, r2 = reference_at_p(p2)
                    ref_steps += 1
                    gain2 = v2 - reference
                    if gain2 > 0.0:
                        p_ref, reference, soft_alt, soft_ref = p2, v2, a2, r2
                    if converged(gain2, reference):
                        break
    null = max(fit.log_likelihood_null, reference)
    return replace(fit, zero_alpha_support=max(0.0, 2.0 * (fit.log_likelihood - null)))


def fit_donor(alt_cells, ref_cells, heterozygote: float, donor_error: float) -> AlphaFit:
    """alpha and the own error under one donor's law from (g, g_D) cells."""
    return _profile(alt_cells, ref_cells, heterozygote, donor_probabilities(donor_error))


def same_homozygote_fraction(alt_cells, ref_cells) -> float:
    """Minor-read fraction at sites where the library and the donor are painted homozygous for the same allele, from
    (g_i, g_D) cells: a true donor adds no foreign minor reads there, a stand-in for an unsequenced source does."""
    minor = alt_cells[0, 0] + ref_cells[2, 2]
    total = alt_cells[0, 0] + ref_cells[0, 0] + alt_cells[2, 2] + ref_cells[2, 2]
    return float(minor / total) if total > 0 else float("nan")


def donor_statistics(alt_cells, ref_cells, heterozygote: float, donor_errors) -> np.ndarray:
    """The donor-law likelihood-ratio statistic of every candidate at once (the scan's ranking): alt_cells, ref_cells
    [J, 3, 3]; donor_errors [J]. Each candidate's statistic is that of its own fit_donor (the same solve, alpha and the
    own error continuous), all candidates in lockstep: the scan is O(J) array work, not J Python fits."""
    alt_cells = np.asarray(alt_cells, dtype=np.float64)
    ref_cells = np.asarray(ref_cells, dtype=np.float64)
    errors = np.asarray(donor_errors, dtype=np.float64)
    n_candidates = len(errors)
    if not n_candidates:
        return np.zeros(0)
    phi = np.stack((errors, np.full_like(errors, 0.5), 1.0 - errors), axis=1)  # [J, g_D]
    slope, base = _genotype_cells(heterozygote, 3)
    _, _, value, _, null = _solve_cells(
        alt_cells.reshape(n_candidates, 9), ref_cells.reshape(n_candidates, 9), slope, base, np.tile(phi, (1, 3)),
    )
    return np.maximum(0.0, 2.0 * (value - null))


def robust_z(statistics: np.ndarray) -> np.ndarray:
    """Smooth cohort robust z score: equals ``(x - median) / (1.4826 * MAD)`` when ``MAD >= _ROBUST_Z_MAD_FLOOR``
    and tapers C^1-smoothly to 0 as ``MAD -> 0`` so a single library crossing ``alpha = 1e-12`` never explodes
    ``z`` from ``0`` to ``~1e9`` (D08-01)."""
    x = np.asarray(statistics, dtype=np.float64)
    if x.size == 0:
        return np.zeros_like(x)
    centre = float(np.median(x))
    deviation = np.abs(x - centre)
    mad = float(np.median(deviation))
    if not mad > 0.0:
        return np.zeros_like(x)
    w_mad = _smoothstep(mad / _ROBUST_Z_MAD_FLOOR)
    return w_mad * (x - centre) / (_NORMAL_MAD_SCALE * mad)


def contamination_weights(
    population, *, alpha_floor: float, z_floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(alpha, z, weight)`` where ``weight`` in ``[0, 1]`` is a C^1-continuous contamination weight
    without any ``mad == 0`` branch switch (D08-01, D08-02).

    Combines the excess floor and cohort-spread requirement into one continuous effective floor
    ``eff_floor = max(alpha_floor, z_floor * 1.4826 * mad)`` and ALWAYS enforces ``zero_alpha_support`` alongside
    the mixture LRT statistic so constant genotype read bias is never flagged regardless of cohort MAD.
    Ramps smoothly from 0 at each floor to 1 at ``1.125 * floor`` (e.g. ``[16, 18]`` in LRT/support and
    ``[0.008, 0.009]`` in alpha excess), preserving exact ``0.0`` on clean cohorts and exact ``1.0`` on clearly
    contaminated libraries (including real-scale low-depth contaminated libraries near the support floor).
    """
    if not population:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    alpha = np.array([fit.alpha for fit in population], dtype=np.float64)
    stat = np.array([fit.statistic for fit in population], dtype=np.float64)
    supp = np.array([fit.zero_alpha_support for fit in population], dtype=np.float64)
    centre = float(np.median(alpha))
    mad = float(np.median(np.abs(alpha - centre)))
    z = robust_z(alpha)
    eff_floor = max(float(alpha_floor), float(z_floor) * _NORMAL_MAD_SCALE * mad)
    stat_floor = float(z_floor) ** 2
    w_alpha = _smoothstep_array((alpha - centre - eff_floor) / max(0.125 * eff_floor, 1e-9))
    w_stat = _smoothstep_array((stat - stat_floor) / max(0.125 * stat_floor, 1.0))
    w_supp = _smoothstep_array((supp - stat_floor) / max(0.125 * stat_floor, 1.0))
    weight = w_alpha * w_stat * w_supp
    return alpha, z, weight


def population_flags(population, *, alpha_floor: float, z_floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the fitted shares, cohort robust z scores and active flags (``weight > 0``) used for correction."""
    alpha, z, weight = contamination_weights(population, alpha_floor=alpha_floor, z_floor=z_floor)
    return alpha, z, weight > 0.0


def donor_frequency(law_d, donor_error: float, donor_likelihoods, leave_one_out, background, *,
                    epsilon: float, allele_misread: float) -> np.ndarray:
    """Donor ALT-read probabilities in a common allele coding.

    phi averaged over the donor's painted genotype law (painted_genotype_laws, float [L, 3], mass W <= 1); the
    unnamed mass 1 - W averages phi under the donor genotype posterior, formed from a Hardy-Weinberg prior at the
    leave-one-out allele frequency and the shared observation likelihood of the donor's raw GL. The redraw uses the
    scored donor's leave-one-out background likelihood.
    """
    phi = donor_probabilities(donor_error)
    law_d = np.asarray(law_d, dtype=np.float64)
    weight = np.clip(law_d.sum(axis=1), 0.0, 1.0)
    out = law_d @ phi
    unnamed = weight < 1.0
    if unnamed.any():
        qq = np.clip(np.nan_to_num(leave_one_out[unnamed], nan=0.5), 0.0, 1.0)
        prior = np.stack(((1.0 - qq) ** 2, 2.0 * qq * (1.0 - qq), qq**2), axis=1)
        mixed = mix_likelihoods(donor_likelihoods[None, unnamed], background[None, unnamed], epsilon, allele_misread)[0]
        posterior = mixed * prior
        total = posterior.sum(axis=1, keepdims=True)
        posterior = np.divide(posterior, total, out=prior.copy(), where=total > 0.0)
        out[unnamed] += (1.0 - weight[unnamed]) * (posterior @ phi)
    return out


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Continuous weighted median of finite ``values`` under non-negative ``weights`` (D08-02).

    Uses continuous linear interpolation along the cumulative weight CDF so smoothly varying one sample's
    weight from 1 to 0 shifts the cohort baseline continuously with zero jump.
    """
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    use = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(use):
        return 0.0
    v = v[use]
    w = w[use]
    order = np.argsort(v, kind="stable")
    v = v[order]
    w = w[order]
    total = float(np.sum(w))
    if not (total > 0.0):
        return 0.0
    if len(v) == 1:
        return float(v[0])
    # Midpoint cumulative weights (piecewise-linear CDF passing through exact unweighted median for equal weights).
    cum = np.cumsum(w) - 0.5 * w
    half = 0.5 * total
    if half <= cum[0]:
        return float(v[0])
    if half >= cum[-1]:
        return float(v[-1])
    hi = int(np.searchsorted(cum, half, side="left"))
    lo = hi - 1
    denom = float(cum[hi] - cum[lo])
    if denom <= 0.0:
        return 0.5 * float(v[lo] + v[hi])
    frac = (half - float(cum[lo])) / denom
    return float(v[lo] + frac * (v[hi] - v[lo]))


def corrected_log_likelihoods(alt_i, depth_i, error: float, heterozygote: float, alpha: float, q) -> np.ndarray:
    """Unnormalized per-site contamination binomial log-likelihoods [L, 3] (omitting common log C(d, k))."""
    k = np.asarray(alt_i, dtype=np.float64)[:, None]
    d = np.asarray(depth_i, dtype=np.float64)[:, None]
    theta = own_probabilities(error, heterozygote)[None, :]
    qq = np.nan_to_num(np.asarray(q, dtype=np.float64), nan=0.5)[:, None]
    p = np.clip((1.0 - alpha) * theta + alpha * qq, _PROBABILITY_FLOOR, 1.0 - _PROBABILITY_FLOOR)
    log_value = k * np.log(p) + (d - k) * np.log1p(-p)
    log_value[d[:, 0] == 0] = 0.0
    return log_value


def corrected_likelihoods(alt_i, depth_i, error: float, heterozygote: float, alpha: float, q) -> np.ndarray:
    """Normalised raw genotype likelihoods [L, 3] of library i under the contamination model (binomial own reads; the
    evidence read model's heterozygote overdispersion is not carried, a stated simplification for corrected libraries
    only); 1/3 each at sites without reads; q missing (no other library observed) = 1/2."""
    d = np.asarray(depth_i, dtype=np.float64)
    log_value = corrected_log_likelihoods(alt_i, d, error, heterozygote, alpha, q)
    log_value = log_value - log_value.max(axis=1, keepdims=True)
    value = np.exp(log_value)
    value /= value.sum(axis=1, keepdims=True)
    value[d == 0] = 1.0 / 3.0
    return value


def bma_corrected_likelihoods(alt_i, depth_i, heterozygote: float, components) -> np.ndarray:
    """Exact Bayesian model-averaged normalised GLs [L, 3] over ``components = [(weight, alpha, error, q), ...]`` (D08-03).

    Computes ``L_BMA(g) = sum_m w_m * P_m(k | d, g)`` in log-sum-exp space (all models share the same ``log C(d, k)``
    binomial constant per site) and normalizes per site to sum 1 (1/3 at depth 0).
    """
    active = [(float(w), float(a), float(e), q) for w, a, e, q in components if float(w) > 0.0]
    d = np.asarray(depth_i, dtype=np.float64)
    if not active:
        return np.full((len(d), 3), 1.0 / 3.0, dtype=np.float64)
    if len(active) == 1:
        _, a, e, q = active[0]
        return corrected_likelihoods(alt_i, d, e, heterozygote, a, q)
    w_total = sum(item[0] for item in active)
    acc = None
    for w, a, e, q in active:
        term = math.log(w / w_total) + corrected_log_likelihoods(alt_i, d, e, heterozygote, a, q)
        acc = term if acc is None else np.logaddexp(acc, term)
    assert acc is not None
    acc -= acc.max(axis=1, keepdims=True)
    value = np.exp(acc)
    value /= value.sum(axis=1, keepdims=True)
    value[d == 0] = 1.0 / 3.0
    return value


# Target working-set cap for streamed painted-genotype-law and donor-cell tiles (dimension-only).
_CONTAM_CHUNK_BYTES = 256 << 20


def _normalize_row_selection(rows, n_samples: int) -> tuple[slice | np.ndarray, int]:
    """Normalize ``rows`` once (safe for single-pass iterators) into a slice or int64 index array plus length."""
    if rows is None:
        return slice(0, n_samples), n_samples
    if isinstance(rows, slice):
        start, stop, step = rows.indices(n_samples)
        if step == 1:
            return slice(start, stop), max(0, stop - start)
        arr = np.arange(start, stop, step, dtype=np.int64)
        return arr, len(arr)
    if isinstance(rows, range) and rows.step == 1 and 0 <= rows.start <= rows.stop <= n_samples:
        return slice(rows.start, rows.stop), rows.stop - rows.start
    arr = np.asarray([int(r) for r in rows], dtype=np.int64)
    count = len(arr)
    if count and int(arr[0]) >= 0 and int(arr[-1]) < n_samples:
        first = int(arr[0])
        if count == 1 or bool(np.array_equal(arr, np.arange(first, first + count, dtype=np.int64))):
            return slice(first, first + count), count
    return arr, count


class PaintedLawIndex:
    """Pre-indexed component state/bin maps for streaming ``painted_genotype_laws`` over sample/site tiles.

    Holds only ``O(K L)`` state-allele arrays and references to each component's existing ``pair_states`` /
    ``pair_masses`` (no full ``[N, L, 3]`` allocation and no whole-cohort pair copy when slicing a subset of rows).
    """

    def __init__(self, painting, positions: np.ndarray, *, search_alleles_reversed: bool = False) -> None:
        pos = np.asarray(positions, dtype=np.int64)
        self.n_samples = len(painting.sample_ids)
        self.n_sites = len(pos)
        entries = []
        # Map the complete ordered stream once. Contiguous tiles below look up only their own
        # sites, even for a contig split into many disjoint components.
        self._owner = np.full(self.n_sites, -1, dtype=np.int32)
        self._slot = np.empty(self.n_sites, dtype=np.int64)
        if self.n_sites > 0 and painting.components:
            positions_by_component = [
                np.asarray(c.states.positions, dtype=np.int64) for c in painting.components if c.bins.n_bins
            ]
            if positions_by_component:
                all_columns = insertion_indices(pos, np.concatenate(positions_by_component))
            cursor = 0
            for component in painting.components:
                bins, states = component.bins, component.states
                if bins.n_bins == 0:
                    continue
                if component.pair_masses is None or component.pair_states is None:
                    raise InvariantError(
                        "the contamination screen reads the painting's pair masses (painting schema >= 3)"
                    )
                site_positions = np.asarray(states.positions, dtype=np.int64)
                if not len(site_positions):
                    continue
                columns = all_columns[cursor:cursor + len(site_positions)]
                cursor += len(site_positions)
                hit = (columns < self.n_sites) & (pos[np.minimum(columns, self.n_sites - 1)] == site_positions)
                hit_idx = np.flatnonzero(hit)
                if not len(hit_idx):
                    continue
                hit_cols = np.ascontiguousarray(columns[hit_idx], dtype=np.int64)
                site_bin = np.repeat(
                    np.arange(bins.n_bins, dtype=np.int64), np.asarray(bins.stops) - np.asarray(bins.starts)
                )[hit_idx]
                if len(hit_cols) > 1 and bool(np.any(hit_cols[1:] < hit_cols[:-1])):
                    order = np.argsort(hit_cols, kind="stable")
                    hit_idx = hit_idx[order]
                    hit_cols = np.ascontiguousarray(hit_cols[order], dtype=np.int64)
                    site_bin = site_bin[order]
                named = np.asarray(states.named_alleles)
                if len(hit_idx) == named.shape[1] and bool(np.array_equal(hit_idx, np.arange(named.shape[1]))):
                    named_hit = named
                else:
                    named_hit = named[:, hit_idx]
                if search_alleles_reversed:
                    named_hit = complement_calls(named_hit)
                n_classes = named_hit.shape[0]
                # every state's allele per site: classes their call (-1 uncalled), BACKGROUND and unanchored -1
                state_alleles = np.full((n_classes + 1, named_hit.shape[1]), -1, dtype=np.int8)
                state_alleles[:n_classes] = named_hit
                self._owner[hit_cols] = len(entries)
                self._slot[hit_cols] = np.arange(len(hit_cols))
                entries.append((
                    hit_cols,
                    np.ascontiguousarray(site_bin, dtype=np.int64),
                    state_alleles,
                    np.asarray(component.pair_states),
                    np.asarray(component.pair_masses),
                    getattr(component, "eligible", None),
                ))
        self._components = tuple(entries)

    def slice(
        self, rows=None, start: int = 0, stop: int | None = None, *, out: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute ``float32[len(rows), stop - start, 3]`` matching ``painted_genotype_laws[rows, start:stop]``."""
        c0 = max(0, int(start))
        c1 = self.n_sites if stop is None else min(self.n_sites, int(stop))
        width = max(0, c1 - c0)
        row_sel, n_rows = _normalize_row_selection(rows, self.n_samples)
        if out is None:
            result = np.zeros((n_rows, width, 3), dtype=np.float32)
        else:
            out.fill(np.float32(0.0))
            result = out
        if n_rows == 0 or width == 0 or not self._components:
            return result
        local_rows = np.arange(n_rows, dtype=np.int64)
        hits = np.flatnonzero(self._owner[c0:c1] >= 0) + c0
        if not len(hits):
            return result
        owner = self._owner[hits]
        cuts = np.r_[0, np.flatnonzero(owner[1:] != owner[:-1]) + 1, len(hits)]
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            hit_cols, site_bin, state_alleles, pair_states, pair_masses, eligible = self._components[owner[lo]]
            k0, k1 = int(self._slot[hits[lo]]), int(self._slot[hits[hi - 1]]) + 1
            loc_cols = np.require(
                hit_cols[k0:k1] if c0 == 0 else (hit_cols[k0:k1] - c0), dtype=np.int64, requirements=("C", "W")
            )
            sb_sub = site_bin[k0:k1]
            b_lo = int(sb_sub.min())
            b_hi = int(sb_sub.max()) + 1
            if b_hi - b_lo <= len(sb_sub) or b_hi - b_lo <= 64:
                bin_sel: slice | np.ndarray = slice(b_lo, b_hi)
                loc_sb = np.require(sb_sub if b_lo == 0 else (sb_sub - b_lo), dtype=np.int64, requirements=("C", "W"))
            else:
                first, inv = integer_groups(sb_sub)
                bin_sel = sb_sub[first]
                loc_sb = np.require(inv, dtype=np.int64, requirements=("C", "W"))
            sa_sub = np.require(state_alleles[:, k0:k1], dtype=np.int8, requirements=("C", "W"))
            if isinstance(row_sel, slice) or isinstance(bin_sel, slice):
                ps_sub = pair_states[row_sel, bin_sel]
                pm_sub = pair_masses[row_sel, bin_sel]
            else:
                ix = np.ix_(row_sel, bin_sel)
                ps_sub = pair_states[ix]
                pm_sub = pair_masses[ix]
            ps = np.require(ps_sub, dtype=np.uint8, requirements=("C", "W"))
            pm = np.require(pm_sub, dtype=np.float32, requirements=("C", "W"))
            if eligible is not None and not np.all(eligible[row_sel]):
                # The stored posterior includes the prior-only rows. Leave their mass unnamed.
                pm = pm.copy()
                pm[~eligible[row_sel]] = 0.0
            with bounded_team(n_rows):
                _genotype_law_kernel(sa_sub, loc_sb, ps, pm, local_rows, loc_cols, result)
        return result


def painted_genotype_laws(
    painting, positions: np.ndarray, rows=None, *, search_alleles_reversed: bool = False
) -> np.ndarray:
    """float32 [N, L, 3] (or [len(rows), L, 3] for the given sample rows): each sample's painted genotype law at the
    given evidence positions in the requested coding, from the label pair posterior. Entry g is the mass of the top
    faithful unordered pairs (ComponentPainting.pair_states / pair_masses, decreasing, PAIR_MASS_TOP of them) whose two
    states are classes called at the site with ALT dosage g. Pairs naming BACKGROUND, an unanchored class or a class
    uncalled at the site, and the remainder 1 - sum(pair_masses) (other faithful pairs, every panel-error state), name
    no genotype: the sum over g is the site's named mass W <= 1. An entry below the float32 resolution of W (W + entry
    == W) is not resolved by the product and is zero. Zero at sites outside the painting and for samples without pair
    masses (ineligible)."""
    pos = np.asarray(positions, dtype=np.int64)
    row_sel, n_rows = _normalize_row_selection(rows, len(painting.sample_ids))
    if len(pos) == 0 or n_rows == 0:
        return np.zeros((n_rows, len(pos), 3), dtype=np.float32)
    return PaintedLawIndex(painting, pos, search_alleles_reversed=search_alleles_reversed).slice(row_sel)


@kernel(overloads="i8[2], i64[1], u8[4], f32[3], i64[1]*2, f32[3]", cache=True, parallel=True, nogil=True)
def _genotype_law_kernel(state_alleles, site_bin, pair_states, pair_masses, rows, columns, out):
    """painted_genotype_laws for one component: accumulates in float64 per dosage and preserves all positive
    dosage masses in float32 without float32 ULP zeroing (D08-10). Parallel over samples; each writes its own rows."""
    n_states = state_alleles.shape[0]
    n_pairs = pair_masses.shape[2]
    for slot in prange(rows.shape[0]):
        row = rows[slot]
        for s in range(site_bin.shape[0]):
            column = columns[s]
            if column < 0:
                continue
            b = site_bin[s]
            law0 = 0.0
            law1 = 0.0
            law2 = 0.0
            for p in range(n_pairs):
                first, second = pair_states[row, b, p, 0], pair_states[row, b, p, 1]
                if first >= n_states or second >= n_states:
                    continue
                a, c = state_alleles[first, s], state_alleles[second, s]
                if a < 0 or c < 0:
                    continue
                m = np.float64(pair_masses[row, b, p])
                dosage = a + c
                if dosage == 0:
                    law0 += m
                elif dosage == 1:
                    law1 += m
                else:
                    law2 += m
            out[slot, column, 0] = np.float32(law0)
            out[slot, column, 1] = np.float32(law1)
            out[slot, column, 2] = np.float32(law2)


_TINY = float(np.finfo(np.float64).tiny)


@kernel(overloads="f64[2], f64[1], f64[2], i64[1], f64[2], f64[1], f64[2], f64[1]", cache=True, nogil=True)
def _mixture_kernel(log_f, top, scaled, site, law, weight, cells, total):
    """SoftSites._mixture's site terms in one pass: total[s] = sum_g law[g, s] scaled[g, c], c = site[s] (scaled [3, U]
    = f_g over the read cell's largest f, top [U] its log). When ``total`` is empty (len 0), fuses
    ``weight[s] * math.log(here)`` directly into the returned sum (eliminating O(M) buffer allocation and second pass).
    When ``total`` is non-empty, populates ``total[s]`` and returns ``shift`` (legacy caller compatibility)."""
    accumulate = cells.shape[1] > 0
    fused_log = total.shape[0] == 0
    shift = 0.0
    for s in range(site.shape[0]):
        ws = weight[s]
        if ws <= 0.0:
            # A39-10: zero-weight row contributes 0 to value, shift, and cell shares (avoid 0/0 and 0*log(0)).
            if not fused_log:
                total[s] = 1.0
            continue
        c = site[s]
        l0 = law[0, s]
        l1 = law[1, s]
        l2 = law[2, s]
        t0 = l0 * scaled[0, c]
        t1 = l1 * scaled[1, c]
        t2 = l2 * scaled[2, c]
        here = t0 + t1 + t2
        if here < _TINY:
            own = -np.inf
            if l0 > 0.0 and log_f[0, c] > own:
                own = log_f[0, c]
            if l1 > 0.0 and log_f[1, c] > own:
                own = log_f[1, c]
            if l2 > 0.0 and log_f[2, c] > own:
                own = log_f[2, c]
            t0 = l0 * math.exp(min(log_f[0, c] - own, 0.0)) if l0 > 0.0 else 0.0
            t1 = l1 * math.exp(min(log_f[1, c] - own, 0.0)) if l1 > 0.0 else 0.0
            t2 = l2 * math.exp(min(log_f[2, c] - own, 0.0)) if l2 > 0.0 else 0.0
            here = t0 + t1 + t2
            shift += ws * (own - top[c])
        if fused_log:
            shift += ws * math.log(here)
        else:
            total[s] = here
        if accumulate and here > 0.0:
            scale = ws / here
            cells[0, c] += t0 * scale
            cells[1, c] += t1 * scale
            cells[2, c] += t2 * scale
    return shift


@kernel(overloads="f64[2], f64[1], f64[2]*3, i64[1], f64[2], f64[1]", cache=True, parallel=True, nogil=True)
def _mixture_derivs_kernel(log_f, top, scaled, df1, df2, site, law, weight):
    """Exact fused SoftSites null log-likelihood plus 1st and 2nd derivatives wrt log(e) (deterministic chunks; F098)."""
    n_sites = site.shape[0]
    chunk = np.int64(8192)
    n_chunks = (n_sites + chunk - 1) // chunk if n_sites > 0 else 0
    out_c = np.zeros((n_chunks, 3), dtype=np.float64)
    for ch in prange(n_chunks):
        s0 = ch * chunk
        s1 = s0 + chunk
        if s1 > n_sites:
            s1 = n_sites
        ll_acc = 0.0
        g1_acc = 0.0
        g2_acc = 0.0
        for s in range(s0, s1):
            ws = weight[s]
            if ws <= 0.0:
                continue
            c = site[s]
            l0 = law[0, s]
            l1 = law[1, s]
            l2 = law[2, s]
            t0 = l0 * scaled[0, c]
            t1 = l1 * scaled[1, c]
            t2 = l2 * scaled[2, c]
            here = t0 + t1 + t2
            if here < _TINY:
                own = -np.inf
                if l0 > 0.0 and log_f[0, c] > own:
                    own = log_f[0, c]
                if l1 > 0.0 and log_f[1, c] > own:
                    own = log_f[1, c]
                if l2 > 0.0 and log_f[2, c] > own:
                    own = log_f[2, c]
                t0 = l0 * math.exp(min(log_f[0, c] - own, 0.0)) if l0 > 0.0 else 0.0
                t1 = l1 * math.exp(min(log_f[1, c] - own, 0.0)) if l1 > 0.0 else 0.0
                t2 = l2 * math.exp(min(log_f[2, c] - own, 0.0)) if l2 > 0.0 else 0.0
                here = t0 + t1 + t2
                ll_acc += ws * ((own - top[c]) + math.log(here))
            else:
                ll_acc += ws * math.log(here)
            if here > 0.0:
                inv = 1.0 / here
                r0 = t0 * inv
                r2 = t2 * inv
                a0 = df1[0, c]
                a2 = df1[2, c]
                b0 = df2[0, c]
                b2 = df2[2, c]
                mu = r0 * a0 + r2 * a2
                sec = r0 * (b0 + a0 * a0) + r2 * (b2 + a2 * a2) - mu * mu
                g1_acc += ws * mu
                g2_acc += ws * sec
        out_c[ch, 0] = ll_acc
        out_c[ch, 1] = g1_acc
        out_c[ch, 2] = g2_acc
    ll_t = 0.0
    g1_t = 0.0
    g2_t = 0.0
    for ch in range(n_chunks):
        ll_t += out_c[ch, 0]
        g1_t += out_c[ch, 1]
        g2_t += out_c[ch, 2]
    return ll_t, g1_t, g2_t


@kernel(overloads="f64[2], f64[1], f64[2], f64[3]*2, i64[1], f64[2], f64[1]", cache=True, parallel=True, nogil=True)
def _mixture_2d_derivs_kernel(log_f, top, scaled, df1, df2, site, law, weight):
    """Exact fused SoftSites marginal LL, gradient and 2x2 Hessian wrt (alpha, log e) (deterministic chunks; F098)."""
    n_sites = site.shape[0]
    chunk = np.int64(8192)
    n_chunks = (n_sites + chunk - 1) // chunk if n_sites > 0 else 0
    out_c = np.zeros((n_chunks, 6), dtype=np.float64)
    for ch in prange(n_chunks):
        s0 = ch * chunk
        s1 = s0 + chunk
        if s1 > n_sites:
            s1 = n_sites
        ll_acc = 0.0
        ga_acc = 0.0
        ge_acc = 0.0
        haa_acc = 0.0
        hae_acc = 0.0
        hee_acc = 0.0
        for s in range(s0, s1):
            ws = weight[s]
            if ws <= 0.0:
                continue
            c = site[s]
            l0 = law[0, s]
            l1 = law[1, s]
            l2 = law[2, s]
            t0 = l0 * scaled[0, c]
            t1 = l1 * scaled[1, c]
            t2 = l2 * scaled[2, c]
            here = t0 + t1 + t2
            if here < _TINY:
                own = -np.inf
                if l0 > 0.0 and log_f[0, c] > own:
                    own = log_f[0, c]
                if l1 > 0.0 and log_f[1, c] > own:
                    own = log_f[1, c]
                if l2 > 0.0 and log_f[2, c] > own:
                    own = log_f[2, c]
                t0 = l0 * math.exp(min(log_f[0, c] - own, 0.0)) if l0 > 0.0 else 0.0
                t1 = l1 * math.exp(min(log_f[1, c] - own, 0.0)) if l1 > 0.0 else 0.0
                t2 = l2 * math.exp(min(log_f[2, c] - own, 0.0)) if l2 > 0.0 else 0.0
                here = t0 + t1 + t2
                ll_acc += ws * ((own - top[c]) + math.log(here))
            else:
                ll_acc += ws * math.log(here)
            if here > 0.0:
                inv = 1.0 / here
                r0 = t0 * inv
                r1 = t1 * inv
                r2 = t2 * inv
                a0 = df1[0, 0, c]
                a1 = df1[0, 1, c]
                a2 = df1[0, 2, c]
                e0 = df1[1, 0, c]
                e2 = df1[1, 2, c]
                ga = r0 * a0 + r1 * a1 + r2 * a2
                ge = r0 * e0 + r2 * e2
                haa = (
                    r0 * (df2[0, 0, c] + a0 * a0)
                    + r1 * (df2[0, 1, c] + a1 * a1)
                    + r2 * (df2[0, 2, c] + a2 * a2)
                    - ga * ga
                )
                hae = (
                    r0 * (df2[1, 0, c] + a0 * e0)
                    + r2 * (df2[1, 2, c] + a2 * e2)
                    - ga * ge
                )
                hee = (
                    r0 * (df2[2, 0, c] + e0 * e0)
                    + r2 * (df2[2, 2, c] + e2 * e2)
                    - ge * ge
                )
                ga_acc += ws * ga
                ge_acc += ws * ge
                haa_acc += ws * haa
                hae_acc += ws * hae
                hee_acc += ws * hee
        out_c[ch, 0] = ll_acc
        out_c[ch, 1] = ga_acc
        out_c[ch, 2] = ge_acc
        out_c[ch, 3] = haa_acc
        out_c[ch, 4] = hae_acc
        out_c[ch, 5] = hee_acc
    r0_t = r1_t = r2_t = r3_t = r4_t = r5_t = 0.0
    for ch in range(n_chunks):
        r0_t += out_c[ch, 0]
        r1_t += out_c[ch, 1]
        r2_t += out_c[ch, 2]
        r3_t += out_c[ch, 3]
        r4_t += out_c[ch, 4]
        r5_t += out_c[ch, 5]
    return r0_t, r1_t, r2_t, r3_t, r4_t, r5_t


@kernel(overloads="f64[2], f64[1], f64[2]*3, i64[1], f64[2], f64[1]", cache=True, parallel=True, nogil=True)
def _mixture_3d_derivs_kernel(log_f, top, scaled, df1, df2, site, law, weight):
    """Exact fused SoftSites alpha=0 LL, gradient[3] and Hessian[3,3] wrt logit(p[0..2]) (deterministic chunks; F098)."""
    n_sites = site.shape[0]
    chunk = np.int64(8192)
    n_chunks = (n_sites + chunk - 1) // chunk if n_sites > 0 else 0
    out_c = np.zeros((n_chunks, 10), dtype=np.float64)
    for ch in prange(n_chunks):
        s0 = ch * chunk
        s1 = s0 + chunk
        if s1 > n_sites:
            s1 = n_sites
        ll_acc = 0.0
        g0_acc = g1_acc = g2_acc = 0.0
        h00_acc = h11_acc = h22_acc = 0.0
        h01_acc = h02_acc = h12_acc = 0.0
        for s in range(s0, s1):
            ws = weight[s]
            if ws <= 0.0:
                continue
            c = site[s]
            l0 = law[0, s]
            l1 = law[1, s]
            l2 = law[2, s]
            t0 = l0 * scaled[0, c]
            t1 = l1 * scaled[1, c]
            t2 = l2 * scaled[2, c]
            here = t0 + t1 + t2
            if here < _TINY:
                own = -np.inf
                if l0 > 0.0 and log_f[0, c] > own:
                    own = log_f[0, c]
                if l1 > 0.0 and log_f[1, c] > own:
                    own = log_f[1, c]
                if l2 > 0.0 and log_f[2, c] > own:
                    own = log_f[2, c]
                t0 = l0 * math.exp(min(log_f[0, c] - own, 0.0)) if l0 > 0.0 else 0.0
                t1 = l1 * math.exp(min(log_f[1, c] - own, 0.0)) if l1 > 0.0 else 0.0
                t2 = l2 * math.exp(min(log_f[2, c] - own, 0.0)) if l2 > 0.0 else 0.0
                here = t0 + t1 + t2
                ll_acc += ws * ((own - top[c]) + math.log(here))
            else:
                ll_acc += ws * math.log(here)
            if here > 0.0:
                inv = 1.0 / here
                r0 = t0 * inv
                r1 = t1 * inv
                r2 = t2 * inv
                a0 = df1[0, c]
                a1 = df1[1, c]
                a2 = df1[2, c]
                g0 = r0 * a0
                g1 = r1 * a1
                g2 = r2 * a2
                g0_acc += ws * g0
                g1_acc += ws * g1
                g2_acc += ws * g2
                h00_acc += ws * (r0 * df2[0, c] + r0 * (1.0 - r0) * a0 * a0)
                h11_acc += ws * (r1 * df2[1, c] + r1 * (1.0 - r1) * a1 * a1)
                h22_acc += ws * (r2 * df2[2, c] + r2 * (1.0 - r2) * a2 * a2)
                h01_acc -= ws * g0 * g1
                h02_acc -= ws * g0 * g2
                h12_acc -= ws * g1 * g2
        out_c[ch, 0] = ll_acc
        out_c[ch, 1] = g0_acc
        out_c[ch, 2] = g1_acc
        out_c[ch, 3] = g2_acc
        out_c[ch, 4] = h00_acc
        out_c[ch, 5] = h11_acc
        out_c[ch, 6] = h22_acc
        out_c[ch, 7] = h01_acc
        out_c[ch, 8] = h02_acc
        out_c[ch, 9] = h12_acc
    ll_t = 0.0
    grad = np.zeros(3, dtype=np.float64)
    hess = np.zeros((3, 3), dtype=np.float64)
    for ch in range(n_chunks):
        ll_t += out_c[ch, 0]
        grad[0] += out_c[ch, 1]
        grad[1] += out_c[ch, 2]
        grad[2] += out_c[ch, 3]
        hess[0, 0] += out_c[ch, 4]
        hess[1, 1] += out_c[ch, 5]
        hess[2, 2] += out_c[ch, 6]
        hess[0, 1] += out_c[ch, 7]
        hess[0, 2] += out_c[ch, 8]
        hess[1, 2] += out_c[ch, 9]
    hess[1, 0] = hess[0, 1]
    hess[2, 0] = hess[0, 2]
    hess[2, 1] = hess[1, 2]
    return ll_t, grad, hess


@kernel(overloads="f64[3], f64[2], f64[3], i64[1], f64[2], f64[1]", cache=True, parallel=True, nogil=True)
def _mixture_grid_kernel(log_f, top, scaled, site, law, weight):
    """Evaluate SoftSites null log-likelihood across G error grid points in deterministic parallel L1 tiles (F098)."""
    n_g = log_f.shape[0]
    n_sites = site.shape[0]
    out = np.zeros(n_g, dtype=np.float64)
    tile = np.int64(2048)
    n_tiles = (n_sites + tile - 1) // tile if n_sites > 0 else 0
    if n_tiles == 0 or n_g == 0:
        return out
    part = np.zeros((n_tiles, n_g), dtype=np.float64)
    for ti in prange(n_tiles):
        s0 = ti * tile
        s1 = s0 + tile
        if s1 > n_sites:
            s1 = n_sites
        for g_i in range(n_g):
            acc = 0.0
            for s in range(s0, s1):
                ws = weight[s]
                if ws <= 0.0:
                    continue
                c = site[s]
                l0 = law[0, s]
                l1 = law[1, s]
                l2 = law[2, s]
                here = l0 * scaled[g_i, 0, c] + l1 * scaled[g_i, 1, c] + l2 * scaled[g_i, 2, c]
                if here < _TINY:
                    own = -np.inf
                    if l0 > 0.0 and log_f[g_i, 0, c] > own:
                        own = log_f[g_i, 0, c]
                    if l1 > 0.0 and log_f[g_i, 1, c] > own:
                        own = log_f[g_i, 1, c]
                    if l2 > 0.0 and log_f[g_i, 2, c] > own:
                        own = log_f[g_i, 2, c]
                    t0 = l0 * math.exp(min(log_f[g_i, 0, c] - own, 0.0)) if l0 > 0.0 else 0.0
                    t1 = l1 * math.exp(min(log_f[g_i, 1, c] - own, 0.0)) if l1 > 0.0 else 0.0
                    t2 = l2 * math.exp(min(log_f[g_i, 2, c] - own, 0.0)) if l2 > 0.0 else 0.0
                    here = t0 + t1 + t2
                    acc += ws * ((own - top[g_i, c]) + math.log(here))
                else:
                    acc += ws * math.log(here)
            part[ti, g_i] = acc
    for ti in range(n_tiles):
        for g_i in range(n_g):
            out[g_i] += part[ti, g_i]
    return out


def _is_dense_laws(laws) -> bool:
    """True when ``laws`` is a compact 3D ``[N, L, 3]`` array (as returned by ``painted_genotype_laws``)."""
    return isinstance(laws, np.ndarray) and laws.ndim == 3 and laws.shape[2] == 3


def donor_cell_block(
    alt_rows,
    depth_rows,
    row_laws,
    donor_laws,
    *,
    chunk_bytes: int | None = None,
    map_work=None,
    donor_block: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Donor sufficient statistics ``[F, D, 3, 3]`` between ``row_laws`` ``[F, L, 3]`` and ``donor_laws`` ``[D, L, 3]``.

    Packs all 6 ``(alt/ref, g=0..2)`` weighted flag rows into one ``(6 * F, S_tile)`` matrix and contracts all
    3 donor dosage channels ``(3 * D_blk, S_tile)`` in a single BLAS GEMM per donor block so each donor tile is
    widened and streamed once instead of 6 separate skinny GEMMs (F099), staying within ``chunk_bytes``.
    """
    row_arr = np.asarray(row_laws)
    donor_arr = np.asarray(donor_laws)
    n_rows = int(row_arr.shape[0])
    n_donors = int(donor_arr.shape[0])
    n_sites = int(row_arr.shape[1]) if row_arr.ndim >= 2 else 0
    alt_cells = np.zeros((n_rows, n_donors, 3, 3), dtype=np.float64)
    ref_cells = np.zeros_like(alt_cells)
    if n_rows == 0 or n_donors == 0 or n_sites == 0:
        return alt_cells, ref_cells
    budget = max(1, int(_CONTAM_CHUNK_BYTES if chunk_bytes is None else chunk_bytes))
    n_threads = live_threads() if map_work is not None else 1
    d_width = max(1, min(max(1, int(donor_block)), -(-n_donors // max(1, n_threads))))
    d_blocks = [(d0, min(n_donors, d0 + d_width)) for d0 in range(0, n_donors, d_width)]
    # W_pack: 48 * n_rows bytes/site; f_alt + f_ref: 16 * n_rows; concurrent donor_pack tiles: 24 * d_width * n_threads.
    active_d = min(n_donors, d_width * max(1, n_threads))
    budget_step = max(1, budget // max(1, 64 * n_rows + 24 * active_d))
    # Cap L3-friendly site tile so donor_pack (24 * d_width * site_step) stays warm (~6 MiB at d_width=64).
    l3_step = max(512, (6 << 20) // max(1, 24 * d_width))
    site_step = min(budget_step, l3_step)
    for s0 in range(0, n_sites, site_step):
        s1 = min(n_sites, s0 + site_step)
        s_len = s1 - s0
        f_alt = np.asarray(alt_rows[:, s0:s1], dtype=np.float64)
        f_ref = np.asarray(depth_rows[:, s0:s1], dtype=np.float64) - f_alt
        w_pack = np.empty((6 * n_rows, s_len), dtype=np.float64)
        for g in range(3):
            mask = row_arr[:, s0:s1, g]
            np.multiply(f_alt, mask, out=w_pack[2 * g * n_rows : (2 * g + 1) * n_rows])
            np.multiply(f_ref, mask, out=w_pack[(2 * g + 1) * n_rows : (2 * g + 2) * n_rows])
        del f_alt, f_ref
        donor_sub = donor_arr[:, s0:s1]
        if map_work is not None and len(d_blocks) > 1:
            def _contract(bounds, w_pack=w_pack, donor_sub=donor_sub, s_len=s_len):
                lo, hi = bounds
                d_len = hi - lo
                d_pack = np.ascontiguousarray(donor_sub[lo:hi].transpose(0, 2, 1), dtype=np.float64).reshape(
                    3 * d_len, s_len
                )
                return lo, hi, w_pack @ d_pack.T

            for lo, hi, prod in map_work(_contract, d_blocks):
                d_len = hi - lo
                view = prod.reshape(3, 2, n_rows, d_len, 3)
                alt_cells[:, lo:hi] += view[:, 0].transpose(1, 2, 0, 3)
                ref_cells[:, lo:hi] += view[:, 1].transpose(1, 2, 0, 3)
        else:
            for lo, hi in d_blocks:
                d_len = hi - lo
                d_pack = np.ascontiguousarray(donor_sub[lo:hi].transpose(0, 2, 1), dtype=np.float64).reshape(
                    3 * d_len, s_len
                )
                prod = w_pack @ d_pack.T
                view = prod.reshape(3, 2, n_rows, d_len, 3)
                alt_cells[:, lo:hi] += view[:, 0].transpose(1, 2, 0, 3)
                ref_cells[:, lo:hi] += view[:, 1].transpose(1, 2, 0, 3)
    return alt_cells, ref_cells


def donor_cell_rows(
    alt, depth, laws, lo: int, hi: int, *, chunk_bytes: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Donor sufficient statistics of libraries lo..hi-1 against every donor D: expected ALT and REF read sums
    [hi - lo, N, 3, 3] in (g_i, g_D) cells, each site weighted by the product of the two painted genotype laws.
    Accepts either a compact ``[N, L, 3]`` array (widened in bounded tiles via ``donor_cell_block``) or a 3-tuple of
    ``float64[N, L]`` arrays from ``law_components``."""
    if _is_dense_laws(laws):
        return donor_cell_block(alt[lo:hi], depth[lo:hi], laws[lo:hi], laws, chunk_bytes=chunk_bytes)
    rows_alt = np.asarray(alt[lo:hi], dtype=np.float64)
    rows_ref = np.asarray(depth[lo:hi], dtype=np.float64) - rows_alt
    alt_cells = np.empty((hi - lo, laws[0].shape[0], 3, 3))
    ref_cells = np.empty_like(alt_cells)
    for g in range(3):
        mask = laws[g][lo:hi]
        weighted_alt, weighted_ref = rows_alt * mask, rows_ref * mask
        for h in range(3):
            alt_cells[:, :, g, h] = weighted_alt @ laws[h].T
            ref_cells[:, :, g, h] = weighted_ref @ laws[h].T
    return alt_cells, ref_cells


def law_component_sums(laws) -> np.ndarray:
    """float64 [L, 3] column sums across all samples (for O(N L) pooled donor cells). Accepts either a compact
    ``[N, L, 3]`` array (avoiding ``law_components`` materialization) or a 3-tuple of ``[N, L]`` arrays."""
    if _is_dense_laws(laws):
        return np.ascontiguousarray(np.stack([laws[:, :, g].sum(axis=0, dtype=np.float64) for g in range(3)], axis=1))
    return np.ascontiguousarray(np.stack([c.sum(axis=0, dtype=np.float64) for c in laws], axis=1))


def pooled_donor_cell_rows(
    alt, depth, laws, law_sums: np.ndarray, lo: int, hi: int, *, chunk_bytes: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Donor sufficient statistics of libraries lo..hi-1 summed over every donor D: [hi - lo, 3, 3] exact match to
    ``donor_cell_rows(...).sum(axis=1)`` in O((hi - lo) L) using linearity against precomputed ``law_sums`` [L, 3].
    Accepts either a compact ``[N, L, 3]`` array or a 3-tuple of ``[N, L]`` arrays."""
    if _is_dense_laws(laws):
        n_rows = hi - lo
        n_sites = int(laws.shape[1])
        pooled_alt = np.zeros((n_rows, 3, 3), dtype=np.float64)
        pooled_ref = np.zeros_like(pooled_alt)
        if n_rows == 0 or n_sites == 0:
            return pooled_alt, pooled_ref
        budget = max(1, int(_CONTAM_CHUNK_BYTES if chunk_bytes is None else chunk_bytes))
        site_step = max(1, budget // max(1, 32 * n_rows + 24))
        for s0 in range(0, n_sites, site_step):
            s1 = min(n_sites, s0 + site_step)
            rows_alt = np.asarray(alt[lo:hi, s0:s1], dtype=np.float64)
            rows_ref = np.asarray(depth[lo:hi, s0:s1], dtype=np.float64) - rows_alt
            sums_sub = law_sums[s0:s1]
            for g in range(3):
                mask = np.asarray(laws[lo:hi, s0:s1, g], dtype=np.float64)
                pooled_alt[:, g, :] += (rows_alt * mask) @ sums_sub
                pooled_ref[:, g, :] += (rows_ref * mask) @ sums_sub
        return pooled_alt, pooled_ref
    rows_alt = np.asarray(alt[lo:hi], dtype=np.float64)
    rows_ref = np.asarray(depth[lo:hi], dtype=np.float64) - rows_alt
    pooled_alt = np.empty((hi - lo, 3, 3), dtype=np.float64)
    pooled_ref = np.empty_like(pooled_alt)
    for g in range(3):
        mask = laws[g][lo:hi]
        pooled_alt[:, g, :] = (rows_alt * mask) @ law_sums
        pooled_ref[:, g, :] = (rows_ref * mask) @ law_sums
    return pooled_alt, pooled_ref


def donor_cell_rows_for(
    alt_rows, depth_rows, laws, rows, *, chunk_bytes: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Donor sufficient statistics [len(rows), N, 3, 3] for selected library indices ``rows`` whose ALT and depth
    counts are supplied in ``alt_rows`` and ``depth_rows`` [len(rows), L]: O(len(rows) N L) (exact).
    Accepts either a compact ``[N, L, 3]`` array or a 3-tuple of ``[N, L]`` arrays."""
    idx = np.asarray(rows, dtype=np.int64)
    if _is_dense_laws(laws):
        return donor_cell_block(alt_rows, depth_rows, laws[idx], laws, chunk_bytes=chunk_bytes)
    r_alt = np.asarray(alt_rows, dtype=np.float64)
    r_ref = np.asarray(depth_rows, dtype=np.float64) - r_alt
    alt_cells = np.empty((len(idx), laws[0].shape[0], 3, 3), dtype=np.float64)
    ref_cells = np.empty_like(alt_cells)
    for g in range(3):
        mask = laws[g][idx]
        weighted_alt, weighted_ref = r_alt * mask, r_ref * mask
        for h in range(3):
            alt_cells[:, :, g, h] = weighted_alt @ laws[h].T
            ref_cells[:, :, g, h] = weighted_ref @ laws[h].T
    return alt_cells, ref_cells


def law_components(laws) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """float64 [N, L] law component g = 0, 1, 2 of painted_genotype_laws. Prefer passing ``float32[N, L, 3]``
    directly (or slicing via ``PaintedLawIndex``) into ``law_component_sums``, ``pooled_donor_cell_rows``,
    ``donor_cell_rows``, ``donor_cell_rows_for``, or ``donor_cell_block`` to avoid allocating ``24 N L`` bytes."""
    laws = np.asarray(laws)
    return tuple(np.ascontiguousarray(laws[..., g], dtype=np.float64) for g in range(3))


@dataclass(frozen=True)
class LibraryContamination:
    """Run-wide decision for every library (axis N): alpha (population law) and its own error, the robust z of alpha,
    flagged (corrected downstream), donor (sample index, -1 = no sequenced donor named) with its alpha, error and
    statistic and residual (highest statistic candidate if none named, nan residual if unscanned), contamination weight
    ``flag_weight`` in ``[0, 1]`` (D08-02), and per-library posterior donor model-averaging weights ``donor_weights``
    (tuple of ``(donor_idx, weight, donor_alpha, donor_error)`` tuples; remaining ``1 - sum(weight)`` goes to the
    population plug-in law; D08-03)."""

    alpha: np.ndarray
    error: np.ndarray
    statistic: np.ndarray
    z: np.ndarray
    flagged: np.ndarray
    donor: np.ndarray
    donor_alpha: np.ndarray
    donor_error: np.ndarray
    donor_statistic: np.ndarray
    residual: np.ndarray
    flag_weight: np.ndarray | None = None
    donor_weights: tuple[tuple[tuple[int, float, float, float], ...], ...] | None = None


    @property
    def correction_alpha(self) -> np.ndarray:
        """Mean foreign fraction in the donor and population mixture, before GL attenuation."""
        mean = self.alpha.copy()
        for i, row in enumerate(self.donor_weights or ()):
            if row:
                mean[i] += math.fsum(w * (a - self.alpha[i]) for _, w, a, _ in row)
        return mean


def _donor_acceptance(fit: AlphaFit, same: float, *, centre: float, alpha_floor: float, z_floor: float,
                      donor_residual: float, baseline: float) -> tuple[float, float]:
    """Return ``(residual, acceptance_weight in [0, 1])`` for one candidate donor (C^1 smoothstep; D08-03)."""
    if not (fit.alpha > 0.0 and np.isfinite(same)):
        return float("nan"), 0.0
    res = float((same - baseline) / fit.alpha)
    w_a = _smoothstep((fit.alpha - centre - alpha_floor) / max(0.5 * alpha_floor, 1e-9))
    stat_floor = float(z_floor) ** 2
    w_s = _smoothstep((fit.statistic - stat_floor) / max(0.5 * stat_floor, 1.0))
    # Smoothly taper acceptance from 1 at 0.75 * donor_residual to 0 at donor_residual (0.030..0.040):
    # true donors sit <= 0.022 (full weight 1.0) while stand-ins sit >= 0.079 (exact weight 0.0).
    w_r = _smoothstep((donor_residual - res) / max(0.25 * donor_residual, 1e-6))
    return res, float(w_a * w_s * w_r)


def decide(population, donors, *, alpha_floor: float, z_floor: float, donor_residual: float,
           baseline: float) -> LibraryContamination:
    """Compute continuous contamination weights and posterior donor model averaging across candidates (D08-01..03).

    ``donors[i]`` may be None, a single ``(donor_idx, AlphaFit, same_hom_fraction)`` tuple, or a sequence of
    such candidate tuples for posterior donor model averaging.
    """
    n = len(population)
    alpha, z, flag_weight = contamination_weights(population, alpha_floor=alpha_floor, z_floor=z_floor)
    flagged = flag_weight > 0.0
    centre = float(np.median(alpha)) if alpha.size else 0.0
    donor = np.full(n, -1, dtype=np.int64)
    donor_alpha = np.zeros(n)
    donor_error = np.zeros(n)
    donor_statistic = np.zeros(n)
    residual = np.full(n, np.nan)
    donor_weights_list: list[tuple[tuple[int, float, float, float], ...]] = [() for _ in range(n)]
    for i in np.flatnonzero(flagged):
        entry = donors[i]
        if entry is None:
            continue
        # Accept either a single (j, fit, same) triple or a sequence of candidate triples.
        if (
            isinstance(entry, tuple)
            and len(entry) == 3
            and isinstance(entry[1], AlphaFit)
        ):
            candidates = [entry]
        else:
            candidates = [c for c in entry if c is not None]
        if not candidates:
            continue
        # If no named donor survives, retain the strongest rejected candidate for diagnostics.
        lead_j, lead_fit, lead_same = max(candidates, key=lambda item: float(item[1].statistic))
        donor_statistic[i] = lead_fit.statistic
        lead_res, _ = _donor_acceptance(
            lead_fit, lead_same, centre=centre, alpha_floor=alpha_floor, z_floor=z_floor,
            donor_residual=donor_residual, baseline=baseline,
        )
        residual[i] = lead_res
        # Posterior BMA across validated candidate donors (D08-03 / M4):
        # num_j = post_u[j] * acc_j; W_donor = sum(num_j * acc_j) / sum(num_j); w_j = W_donor * (num_j / sum(num_j)).
        # Computed in log-space over accepted (acc_j > 0) candidates so rejected stand-ins (acc == 0) never dilute
        # a validated donor or clamp its relative log-posterior, while staying continuous everywhere in acc_j.
        accepted_terms: list[tuple[int, AlphaFit, float, float]] = []
        for j, fit_j, same_j in candidates:
            _, acc_j = _donor_acceptance(
                fit_j, same_j, centre=centre, alpha_floor=alpha_floor, z_floor=z_floor,
                donor_residual=donor_residual, baseline=baseline,
            )
            if acc_j > 0.0 and np.isfinite(float(fit_j.statistic)):
                accepted_terms.append((int(j), fit_j, float(acc_j), 0.5 * float(fit_j.statistic) + math.log(acc_j)))
        weighted_cands: list[tuple[int, float, float, float]] = []
        if accepted_terms:
            max_log_num = max(item[3] for item in accepted_terms)
            nums = [math.exp(item[3] - max_log_num) for item in accepted_terms]
            denom = sum(nums)
            if denom > 0.0:
                w_donor = sum(num_k * item[2] for num_k, item in zip(nums, accepted_terms, strict=True)) / denom
                for num_k, (j, fit_j, _, _) in zip(nums, accepted_terms, strict=True):
                    w_j = w_donor * (num_k / denom)
                    if w_j > 0.0:
                        weighted_cands.append((j, float(w_j), float(fit_j.alpha), float(fit_j.error)))
        donor_weights_list[i] = tuple(weighted_cands)
        if weighted_cands:
            best_j, _, best_a, best_e = max(weighted_cands, key=lambda item: item[1])
            donor[i], donor_alpha[i], donor_error[i] = best_j, best_a, best_e
            # A rejected alternative can have a higher likelihood-ratio statistic.
            # Report the same donor for the name, statistic and residual.
            if best_j != lead_j:
                _, selected, same = next(item for item in candidates if item[0] == best_j)
                donor_statistic[i] = selected.statistic
                residual[i] = (same - baseline) / best_a
    return LibraryContamination(
        alpha=alpha, error=np.array([f.error for f in population]),
        statistic=np.array([f.statistic for f in population]), z=z, flagged=flagged, donor=donor,
        donor_alpha=donor_alpha, donor_error=donor_error, donor_statistic=donor_statistic, residual=residual,
        flag_weight=flag_weight, donor_weights=tuple(donor_weights_list),
    )

__all__ = [
    "ALPHA_BOUNDS",
    "AlphaFit",
    "ERROR_BOUNDS",
    "LibraryContamination",
    "PaintedLawIndex",
    "Q_BINS",
    "Q_CENTRES",
    "SoftSites",
    "bma_corrected_likelihoods",
    "cohort_sums",
    "contamination_weights",
    "corrected_likelihoods",
    "corrected_log_likelihoods",
    "decide",
    "donor_cell_block",
    "donor_cell_rows",
    "donor_cell_rows_for",
    "donor_frequency",
    "donor_probabilities",
    "donor_statistics",
    "fit_donor",
    "fit_population",
    "law_component_sums",
    "law_components",
    "leave_one_out_frequency",
    "own_probabilities",
    "painted_genotype_laws",
    "pooled_donor_cell_rows",
    "population_cells",
    "population_flags",
    "q_bin",
    "robust_z",
    "same_homozygote_fraction",
    "weighted_median",
]
