"""Self-calibrated site-quality filter on one contig's biallelic SNPs.

Each contig is calibrated on its own distributions, from allele depths only: no sample labels,
benchmark, pedigree or simulation truth. A site is removed when any applied rule fires:

  r1  total depth outside the clean core of total depth (both tails);
  r2  per-sample depth heterogeneity, the dispersion index of sample depths about the site's own
      depth factor, above its clean core;
  r3  wrong-allele reads in samples classified homozygous: a negative-binomial artefact class is
      more likely than the Poisson clean core;
  r4  heterozygote allele balance: of two beta-binomial classes (each including its binomial
      limit), the minority artefact class is more likely than the majority clean class;
  r5  (informativeness, switchable) fewer than two expected carriers of a non-major genotype
      (among samples the per-sample contamination QC does not flag).

Rule r0 (not a biallelic SNP) is the loader's: such records never reach this filter. A clean
core is the histogram mode with Gaussian-equivalent left/right widths from its half-maximum
crossings; its window is where the core's local posterior (Efron's empirical-null local fdr) is
at least ``core_posterior_level``. A mixture whose artefact class does not separate from its
clean core flags nothing. Genotypes are classified under a fixed read model
(``classification_error``, ``classification_heterozygote_alt``).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numba import prange
from scipy import special
from scipy.optimize import minimize

from haplotype_reconstruction.contracts.evidence import (
    BalanceMixture,
    BalanceStart,
    DepthCore,
    ErrorMixture,
    ErrorMSteps,
    HeterogeneityCore,
    SampleQualityDecision,
    SiteQualityDecision,
    SiteQualityFit,
)
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.concurrency import ThreadSource, thread_count
from haplotype_reconstruction.core.kernels import bounded_team, kernel

from ..read_sharing import ReadSharing, read_sharing
from ..read_sharing_tail import apply_tail
from . import sample_quality
from .parameters import (
    BALANCE_BACKTRACK_TRIALS,
    BALANCE_FIT_OPTIONS,
    BALANCE_POLISH_DIFFERENCE_STEP,
    BALANCE_POLISH_ITERATIONS,
    BALANCE_POLISH_RELATIVE_STOP,
    BALANCE_RESTART_LIMIT,
    BALANCE_RESTART_OPTIONS,
    BALANCE_SERIES_RADIUS,
    BALANCE_START_LOGIT_BOUND,
    BALANCE_STARTS,
    CLEAN_RATE_RELATIVE_STEP,
    DEPTH_MEAN_FLOOR,
    ERROR_BACKTRACK_TRIALS,
    ERROR_INITIAL_CLEAN_WEIGHT,
    ERROR_INITIAL_RATE_CEILING,
    ERROR_INITIAL_RATE_FLOOR,
    ERROR_INITIAL_RATE_RATIO,
    ERROR_MIXTURE_RELATIVE_STOP,
    ERROR_MIXTURE_SHAPE_CEILING,
    ERROR_MIXTURE_SHAPE_FLOOR,
    ERROR_MIXTURE_WEIGHT_FLOOR,
    HISTOGRAM_WIDTH_FLOOR,
    POSITIVE_WEIGHT_FLOOR,
    POSTERIOR_LOG_ODDS_BOUND,
    SITE_EM_FREQUENCY_FLOOR,
    SITE_EM_INITIAL_LOG_LIKELIHOOD,
    SITE_EM_LOG_GAIN_TOLERANCE,
    SampleQualityParameters,
    SiteQualityParameters,
)
from .parameters import (
    SITE_BALANCE_BOUNDS as _BALANCE_BOUNDS,
)
from .parameters import (
    SITE_BALANCE_GRADIENT as _BALANCE_GRADIENT,
)
from .parameters import (
    SITE_BALANCE_STIRLING as _BALANCE_STIRLING,
)
from .parameters import (
    SITE_BALANCE_T_SCALE as _BALANCE_T_SCALE,
)
from .parameters import (
    SITE_CLEAN_RATE_BOUNDS as _CLEAN_RATE_BOUNDS,
)
from .parameters import (
    SITE_ERROR_LOWER as _ERROR_LOWER,
)
from .parameters import (
    SITE_ERROR_UPPER as _ERROR_UPPER,
)
from .parameters import (
    SITE_HISTOGRAM_RANGE_PERCENTILES as _HISTOGRAM_RANGE_PERCENTILES,
)
from .parameters import (
    SITE_LEAKAGE_SLOPE_FLOOR as _LEAKAGE_SLOPE_FLOOR,
)
from .parameters import (
    SITE_M_STEP_CHUNKS as _M_STEP_CHUNKS,
)
from .parameters import (
    SITE_M_STEP_GRADIENT as _M_STEP_GRADIENT,
)
from .parameters import (
    SITE_M_STEP_ITERATIONS as _M_STEP_ITERATIONS,
)
from .parameters import (
    SITE_M_STEP_NOISE as _M_STEP_NOISE,
)
from .parameters import (
    SITE_M_STEP_ROUNDING as _M_STEP_ROUNDING,
)
from .parameters import (
    SITE_M_STEP_STEP as _M_STEP_STEP,
)
from .parameters import (
    SITE_MAXIMUM_TILE_SITES as _MAXIMUM_TILE_SITES,
)
from .parameters import (
    SITE_MIXTURE_ITERATIONS as _MIXTURE_ITERATIONS,
)
from .parameters import (
    SITE_POLYGAMMA_SHIFT as _POLYGAMMA_SHIFT,
)
from .parameters import (
    SITE_SITE_EM_ITERATIONS as _SITE_EM_ITERATIONS,
)
from .parameters import (
    SITE_SITE_TILE_CELLS as _SITE_TILE_CELLS,
)
from .parameters import (
    SITE_WALK_MAXIMUM_BINS as _WALK_MAXIMUM_BINS,
)

RULES = ("r1", "r2", "r3", "r4", "r5")
QUALITY_RULES = RULES[:4]


@kernel(overloads="f64[1], f64[1], f64, f64, i64, f64[1], f64[2], f64[1]", cache=True, nogil=True)
def _site_genotype_fit_into(a, n, eps, h, iters, f, ll, maximum):
    """EM over one site's free genotype frequencies using caller-hoisted scratch buffers (zero per-site allocs)."""
    S = len(n)
    le, l1e = (math.log(eps), math.log(1.0 - eps))
    lh, l1h = (math.log(h), math.log(1.0 - h))
    for s in range(S):
        ll0 = a[s] * le + (n[s] - a[s]) * l1e
        ll1 = a[s] * lh + (n[s] - a[s]) * l1h
        ll2 = a[s] * l1e + (n[s] - a[s]) * le
        m = max(ll0, ll1, ll2)
        maximum[s] = m
        ll[s, 0] = math.exp(ll0 - m)
        ll[s, 1] = math.exp(ll1 - m)
        ll[s, 2] = math.exp(ll2 - m)
    f[0] = f[1] = f[2] = 1.0 / 3.0
    old = SITE_EM_INITIAL_LOG_LIKELIHOOD
    wrong = 0.0
    homn = 0.0
    heta = 0.0
    hetn = 0.0
    for it in range(iters):
        value = 0.0
        c0 = c1 = c2 = 0.0
        wrong = 0.0
        homn = 0.0
        heta = 0.0
        hetn = 0.0
        for s in range(S):
            if n[s] == 0:
                continue
            m = maximum[s]
            p0 = f[0] * ll[s, 0]
            p1 = f[1] * ll[s, 1]
            p2 = f[2] * ll[s, 2]
            t = p0 + p1 + p2
            value += m + math.log(t)
            p0 /= t
            p1 /= t
            p2 /= t
            c0 += p0
            c1 += p1
            c2 += p2
            wrong += p0 * a[s] + p2 * (n[s] - a[s])
            homn += (p0 + p2) * n[s]
            heta += p1 * a[s]
            hetn += p1 * n[s]
        tot = c0 + c1 + c2
        f[0] = max(c0 / tot, SITE_EM_FREQUENCY_FLOOR)
        f[1] = max(c1 / tot, SITE_EM_FREQUENCY_FLOOR)
        f[2] = max(c2 / tot, SITE_EM_FREQUENCY_FLOOR)
        z = f[0] + f[1] + f[2]
        f[0] /= z
        f[1] /= z
        f[2] /= z
        if it > 3 and value - old < SITE_EM_LOG_GAIN_TOLERANCE:
            break
        old = value
    return (wrong, homn, heta, hetn)


@kernel(overloads="f64[1], f64[1], f64, f64, f64[2], f64[1], f64[1]", cache=True, nogil=True)
def _leakage_terms_into(n, f, eps, h, binomial, leak, slope):
    """Evaluate site leakage terms into caller-hoisted ``leak`` (pre-filled < 0 up to dmax) and ``slope`` buffers."""
    S = len(n)
    le, l1e = (math.log(eps), math.log(1.0 - eps))
    lh, l1h = (math.log(h), math.log(1.0 - h))
    lf0, lf1, lf2 = (math.log(f[0]), math.log(f[1]), math.log(f[2]))
    b_len = len(binomial)
    lam = 0.0
    kap = 0.0
    for s in range(S):
        d = int(n[s])
        if d == 0:
            continue
        if leak[d] < 0.0:
            het = 0.0
            w0 = w1 = wd1 = wd = 0.0
            lgd = math.lgamma(d + 1.0)
            for a in range(d + 1):
                l0 = lf0 + a * le + (d - a) * l1e
                l1 = lf1 + a * lh + (d - a) * l1h
                l2 = lf2 + a * l1e + (d - a) * le
                m = max(l0, l1, l2)
                e0 = math.exp(l0 - m)
                e1 = math.exp(l1 - m)
                e2 = math.exp(l2 - m)
                w = (e0 * a + e2 * (d - a)) / (e0 + e1 + e2)
                probability = (
                    binomial[d, a]
                    if d < b_len
                    else math.exp(lgd - math.lgamma(a + 1.0) - math.lgamma(d - a + 1.0) + a * lh + (d - a) * l1h)
                )
                het += probability * w
                if a == 0:
                    w0 = w
                if a == 1:
                    w1 = w
                if a == d - 1:
                    wd1 = w
                if a == d:
                    wd = w
            leak[d] = f[1] * het + f[0] * w0 + f[2] * wd
            slope[d] = d * (f[0] * (w1 - w0) + f[2] * (wd1 - wd))
        lam += leak[d]
        kap += slope[d]
    return (lam, kap)


@kernel(overloads="f64", cache=True, nogil=True)
def _depth_binomial(h):
    """Read-model terms shared by every site's leakage calculation. Deeper cells use direct evaluation of the read-model terms."""
    width = 129
    out = np.zeros((width, width))
    lh, l1h = (math.log(h), math.log(1.0 - h))
    for d in range(width):
        lgd = math.lgamma(d + 1.0)
        for a in range(d + 1):
            out[d, a] = math.exp(lgd - math.lgamma(a + 1.0) - math.lgamma(d - a + 1.0) + a * lh + (d - a) * l1h)
    return out


@kernel(overloads="f64, f64, i64", cache=True, nogil=True)
def _build_ll_tables(eps, h, cap):
    """Precompute normalised per-cell genotype likelihoods and max log-likelihood for 0 <= ref, alt <= cap."""
    le, l1e = (math.log(eps), math.log(1.0 - eps))
    lh, l1h = (math.log(h), math.log(1.0 - h))
    ll0 = np.empty((cap + 1, cap + 1), np.float64)
    ll1 = np.empty((cap + 1, cap + 1), np.float64)
    ll2 = np.empty((cap + 1, cap + 1), np.float64)
    mx = np.empty((cap + 1, cap + 1), np.float64)
    for r in range(cap + 1):
        for a in range(cap + 1):
            v0 = a * le + r * l1e
            v1 = a * lh + r * l1h
            v2 = a * l1e + r * le
            m = max(v0, v1, v2)
            mx[r, a] = m
            ll0[r, a] = math.exp(v0 - m)
            ll1[r, a] = math.exp(v1 - m)
            ll2[r, a] = math.exp(v2 - m)
    return (ll0, ll1, ll2, mx)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _leak_w(a, d, lf0, lf1, lf2, le, l1e, lh, l1h):
    """Exact single-point expected misclassified-read weight w(a) at depth d."""
    r = d - a
    l0 = lf0 + (0.0 if a == 0 else a * le) + (0.0 if r == 0 else r * l1e)
    l1 = lf1 + (0.0 if a == 0 else a * lh) + (0.0 if r == 0 else r * l1h)
    l2 = lf2 + (0.0 if a == 0 else a * l1e) + (0.0 if r == 0 else r * le)
    if l0 >= l1 and l0 >= l2:
        d1 = l1 - l0
        d2 = l2 - l0
        e0 = 1.0
        e1 = 0.0 if d1 < -746.0 else math.exp(d1)
        e2 = 0.0 if d2 < -746.0 else math.exp(d2)
    elif l1 >= l2:
        d0 = l0 - l1
        d2 = l2 - l1
        e0 = 0.0 if d0 < -746.0 else math.exp(d0)
        e1 = 1.0
        e2 = 0.0 if d2 < -746.0 else math.exp(d2)
    else:
        d0 = l0 - l2
        d1 = l1 - l2
        e0 = 0.0 if d0 < -746.0 else math.exp(d0)
        e1 = 0.0 if d1 < -746.0 else math.exp(d1)
        e2 = 1.0
    return (e0 * a + e2 * r) / (e0 + e1 + e2)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _log_leak_t0(a, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h):
    """Log of the strictly concave hom-REF leakage summand Bin(a; d, h) * a * P(g=0|a,d) on a in [1, d]."""
    r = d - a
    l0 = lf0 + (0.0 if a == 0 else a * le) + (0.0 if r == 0 else r * l1e)
    l1 = lf1 + (0.0 if a == 0 else a * lh) + (0.0 if r == 0 else r * l1h)
    l2 = lf2 + (0.0 if a == 0 else a * l1e) + (0.0 if r == 0 else r * le)
    m = max(l0, l1, l2)
    log_den = m + math.log(math.exp(l0 - m) + math.exp(l1 - m) + math.exp(l2 - m))
    log_bin = (
        lgd - math.lgamma(a + 1.0) - math.lgamma(r + 1.0)
        + (0.0 if a == 0 else a * lh) + (0.0 if r == 0 else r * l1h)
    )
    return log_bin + math.log(float(a)) + (l0 - log_den)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _log_leak_t2(a, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h):
    """Log of the strictly concave hom-ALT leakage summand Bin(a; d, h) * (d-a) * P(g=2|a,d) on a in [0, d-1]."""
    r = d - a
    l0 = lf0 + (0.0 if a == 0 else a * le) + (0.0 if r == 0 else r * l1e)
    l1 = lf1 + (0.0 if a == 0 else a * lh) + (0.0 if r == 0 else r * l1h)
    l2 = lf2 + (0.0 if a == 0 else a * l1e) + (0.0 if r == 0 else r * le)
    m = max(l0, l1, l2)
    log_den = m + math.log(math.exp(l0 - m) + math.exp(l1 - m) + math.exp(l2 - m))
    log_bin = (
        lgd - math.lgamma(a + 1.0) - math.lgamma(r + 1.0)
        + (0.0 if a == 0 else a * lh) + (0.0 if r == 0 else r * l1h)
    )
    return log_bin + math.log(float(r)) + (l2 - log_den)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _lgamma_cached(n, lg_tbl):
    if n < len(lg_tbl):
        return lg_tbl[n]
    return math.lgamma(n + 1.0)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _log_leak_t0_tbl(a, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl):
    """Log of the strictly concave hom-REF leakage summand Bin(a; d, h) * a * P(g=0|a,d) on a in [1, d]."""
    r = d - a
    l0 = lf0 + (0.0 if a == 0 else a * le) + (0.0 if r == 0 else r * l1e)
    l1 = lf1 + (0.0 if a == 0 else a * lh) + (0.0 if r == 0 else r * l1h)
    l2 = lf2 + (0.0 if a == 0 else a * l1e) + (0.0 if r == 0 else r * le)
    if l0 >= l1 and l0 >= l2:
        d1 = l1 - l0
        d2 = l2 - l0
        e_extra = (0.0 if d1 < -45.0 else math.exp(d1)) + (0.0 if d2 < -45.0 else math.exp(d2))
        log_p0 = -math.log1p(e_extra)
    elif l1 >= l2:
        d0 = l0 - l1
        d2 = l2 - l1
        e_extra = (0.0 if d0 < -45.0 else math.exp(d0)) + (0.0 if d2 < -45.0 else math.exp(d2))
        log_p0 = d0 - math.log1p(e_extra)
    else:
        d0 = l0 - l2
        d1 = l1 - l2
        e_extra = (0.0 if d0 < -45.0 else math.exp(d0)) + (0.0 if d1 < -45.0 else math.exp(d1))
        log_p0 = d0 - math.log1p(e_extra)
    log_bin = (
        lgd - _lgamma_cached(a, lg_tbl) - _lgamma_cached(r, lg_tbl)
        + (0.0 if a == 0 else a * lh) + (0.0 if r == 0 else r * l1h)
    )
    return log_bin + math.log(float(a)) + log_p0


@kernel(overloads="i64, f64, i64, f64*9", cache=True, nogil=True)
def _sum_t0_from_peak(peak_a, peak_v, d, lf0, lf1, lf2, le, l1e, lh, l1h, ratio_h, ratio_e):
    """Exact multiplicative outward sum of t0(a) around peak_a with zero exp/log calls inside the linear walk."""
    if peak_v <= -700.0:
        return 0.0
    # Cutoff exp(-45) ~= 2.8625e-20 relative to peak (identical to peak - 45.0).
    rel_cut = 2.8625185805493937e-20
    r_p = d - peak_a
    l0_p = lf0 + peak_a * le + (0.0 if r_p == 0 else r_p * l1e)
    l1_p = lf1 + peak_a * lh + (0.0 if r_p == 0 else r_p * l1h)
    l2_p = lf2 + peak_a * l1e + (0.0 if r_p == 0 else r_p * le)
    dl0 = le - l1e
    dl1 = lh - l1h
    dl2 = l1e - le
    inv_peak_a = 1.0 / float(peak_a)
    acc_rel = 1.0
    # Left walk (a = peak_a - 1 down to 1): track ratios multiplicatively without exp().
    d10_p = l1_p - l0_p
    d20_p = l2_p - l0_p
    m0_p = 0.0
    if d10_p > m0_p:
        m0_p = d10_p
    if d20_p > m0_p:
        m0_p = d20_p
    den0_p = (
        (0.0 if -m0_p < -45.0 else math.exp(-m0_p))
        + (0.0 if d10_p - m0_p < -45.0 else math.exp(d10_p - m0_p))
        + (0.0 if d20_p - m0_p < -45.0 else math.exp(d20_p - m0_p))
    )
    inv_rh = 1.0 / ratio_h
    dd10 = dl1 - dl0
    dd20 = dl2 - dl0
    d10 = d10_p
    d20 = d20_p
    bin_rel = 1.0
    a = peak_a
    log_bin_rel = 0.0
    use_log = m0_p > 50.0 or dd10 < 0.0 or dd20 < 0.0
    if not use_log:
        scale0_p = den0_p * math.exp(m0_p) * inv_peak_a
        e10 = 0.0 if d10_p < -45.0 else math.exp(d10_p)
        e20 = 0.0 if d20_p < -45.0 else math.exp(d20_p)
        step_e10 = math.exp(-dd10)
        step_e20 = math.exp(-dd20)
    else:
        scale0_p = 0.0
        e10 = 0.0
        e20 = 0.0
        step_e10 = 0.0
        step_e20 = 0.0
    while a > 1:
        step_f = (float(a) / float(d - a + 1)) * inv_rh
        a -= 1
        d10 -= dd10
        d20 -= dd20
        if not use_log:
            prev_bin = bin_rel
            bin_rel *= step_f
            e10 *= step_e10
            e20 *= step_e20
            if bin_rel > 1e100 or bin_rel < 1e-100:
                log_bin_rel = math.log(prev_bin)
                use_log = True
            else:
                val_rel = bin_rel * float(a) * (scale0_p / (1.0 + e10 + e20))
                if val_rel < rel_cut:
                    break
                acc_rel += val_rel
                continue
        if use_log:
            log_bin_rel += math.log(step_f)
            m0 = 0.0
            if d10 > m0:
                m0 = d10
            if d20 > m0:
                m0 = d20
            den0 = math.exp(-m0) + math.exp(d10 - m0) + math.exp(d20 - m0)
            lv_rel = log_bin_rel + math.log(float(a) * inv_peak_a) + (m0_p - m0) + math.log(den0_p / den0)
            if lv_rel < -45.0:
                break
            acc_rel += math.exp(lv_rel)
    # Right walk (a = peak_a + 1 up to d): track ratios multiplicatively without exp().
    d01_p = l0_p - l1_p
    d21_p = l2_p - l1_p
    m1_p = 0.0
    if d01_p > m1_p:
        m1_p = d01_p
    if d21_p > m1_p:
        m1_p = d21_p
    den1_p = (
        (0.0 if -m1_p < -45.0 else math.exp(-m1_p))
        + (0.0 if d01_p - m1_p < -45.0 else math.exp(d01_p - m1_p))
        + (0.0 if d21_p - m1_p < -45.0 else math.exp(d21_p - m1_p))
    )
    dd01 = dl0 - dl1
    dd21 = dl2 - dl1
    d01 = d01_p
    d21 = d21_p
    bin_rel = 1.0
    a = peak_a
    log_bin_rel = 0.0
    use_log = m1_p > 50.0 or dd01 > 0.0
    if not use_log:
        scale1_p = den1_p * math.exp(m1_p) * inv_peak_a
        e01 = 0.0 if d01_p < -45.0 else math.exp(d01_p)
        step_e01 = math.exp(dd01)
    else:
        scale1_p = 0.0
        e01 = 0.0
        step_e01 = 0.0
    while a < d:
        step_f = (float(d - a) / float(a + 1)) * ratio_e
        a += 1
        d01 += dd01
        d21 += dd21
        if not use_log:
            prev_bin = bin_rel
            bin_rel *= step_f
            e01 *= step_e01
            if bin_rel > 1e100 or bin_rel < 1e-100 or d21 > 690.0:
                log_bin_rel = math.log(prev_bin)
                use_log = True
            else:
                e21 = 0.0 if d21 < -45.0 else math.exp(d21)
                val_rel = bin_rel * float(a) * (scale1_p / (1.0 + e01 + e21))
                if val_rel < rel_cut:
                    break
                acc_rel += val_rel
                continue
        if use_log:
            log_bin_rel += math.log(step_f)
            m1 = 0.0
            if d01 > m1:
                m1 = d01
            if d21 > m1:
                m1 = d21
            den1 = math.exp(-m1) + math.exp(d01 - m1) + math.exp(d21 - m1)
            lv_rel = log_bin_rel + math.log(float(a) * inv_peak_a) + (m1_p - m1) + math.log(den1_p / den1)
            if lv_rel < -45.0:
                break
            acc_rel += math.exp(lv_rel)
    return math.exp(peak_v) * acc_rel


@kernel(overloads="i64, f64*11, f64[1], f64", cache=True, nogil=True)
def _deep_het_leakage_core(d, lf0, lf1, lf2, le, l1e, lh, l1h, ratio_h, ratio_e, log_b0, log_b2, lg_tbl, ub_cut):
    """O(1)-initialised exact deep-site heterozygote leakage expectation with exact Bhattacharyya pruning and
    multiplicative outward walks. When ``ub_cut`` is finite, any summand whose proven global upper bound
    ``f1 * sum_a t(a) <= exp(ub_cut)`` is skipped without peak search or walk."""
    w0 = _leak_w(0, d, lf0, lf1, lf2, le, l1e, lh, l1h)
    w1 = _leak_w(1, d, lf0, lf1, lf2, le, l1e, lh, l1h)
    wd1 = _leak_w(d - 1, d, lf0, lf1, lf2, le, l1e, lh, l1h)
    wd = _leak_w(d, d, lf0, lf1, lf2, le, l1e, lh, l1h)
    het = 0.0
    # Exact closed-form Bhattacharyya upper bounds via u/(u+v) <= 0.5*sqrt(u/v):
    # f1 * sum t0(a) <= 0.5*sqrt(f0*f1)*d*sqrt(h*eps)*(sqrt(h*eps)+sqrt((1-h)*(1-eps)))^(d-1).
    log_half_d = math.log(0.5 * float(d))
    ub0 = 0.5 * (lf0 + lf1) + log_half_d + 0.5 * (lh + le) + float(d - 1) * log_b0
    ub2 = 0.5 * (lf2 + lf1) + log_half_d + 0.5 * (l1h + le) + float(d - 1) * log_b2
    if ub0 < ub_cut and ub2 < ub_cut:
        return 0.0, w0, w1, wd1, wd
    lgd = _lgamma_cached(d, lg_tbl)
    if ub0 >= ub_cut:
        # Term 0 on [1, d] (strictly concave in a): analytic crossover guess + local climb / bracketed binary search.
        slope01 = (le - l1e) - (lh - l1h)
        if abs(slope01) > 1e-12:
            g0 = int(round(-((lf0 - lf1) + float(d) * (l1e - l1h)) / slope01))
        else:
            g0 = d >> 1
        if g0 < 1:
            g0 = 1
        elif g0 > d:
            g0 = d
        v0 = _log_leak_t0_tbl(g0, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl)
        lo = np.int64(1)
        hi = d
        peak_a = np.int64(g0)
        peak_v = v0
        found = False
        if g0 < d:
            vr = _log_leak_t0_tbl(g0 + 1, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl)
            if vr > v0:
                cur_a = g0 + 1
                cur_v = vr
                for _ in range(4):
                    if cur_a >= d:
                        peak_a, peak_v, found = np.int64(cur_a), cur_v, True
                        break
                    nxt_v = _log_leak_t0_tbl(cur_a + 1, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl)
                    if nxt_v <= cur_v:
                        peak_a, peak_v, found = np.int64(cur_a), cur_v, True
                        break
                    cur_a += 1
                    cur_v = nxt_v
                if not found:
                    lo = np.int64(cur_a)
            elif g0 > 1:
                vl = _log_leak_t0_tbl(g0 - 1, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl)
                if vl > v0:
                    cur_a = g0 - 1
                    cur_v = vl
                    for _ in range(4):
                        if cur_a <= 1:
                            peak_a, peak_v, found = np.int64(cur_a), cur_v, True
                            break
                        nxt_v = _log_leak_t0_tbl(cur_a - 1, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl)
                        if nxt_v <= cur_v:
                            peak_a, peak_v, found = np.int64(cur_a), cur_v, True
                            break
                        cur_a -= 1
                        cur_v = nxt_v
                    if not found:
                        hi = np.int64(cur_a)
                else:
                    found = True
            else:
                found = True
        elif g0 > 1:
            vl = _log_leak_t0_tbl(g0 - 1, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl)
            if vl > v0:
                hi = np.int64(g0 - 1)
            else:
                found = True
        else:
            found = True
        if not found:
            while lo < hi:
                mid = (lo + hi) >> 1
                if _log_leak_t0_tbl(mid, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl) < _log_leak_t0_tbl(
                    mid + 1, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl
                ):
                    lo = mid + 1
                else:
                    hi = mid
            peak_a = lo
            peak_v = _log_leak_t0_tbl(peak_a, d, lgd, lf0, lf1, lf2, le, l1e, lh, l1h, lg_tbl)
        if lf1 + peak_v + math.log(float(d)) >= ub_cut:
            het += _sum_t0_from_peak(peak_a, peak_v, d, lf0, lf1, lf2, le, l1e, lh, l1h, ratio_h, ratio_e)

    if ub2 >= ub_cut:
        # Term 2 on [0, d - 1] is the exact REF<->ALT mirror of Term 0 with (f0<->f2, h<->1-h, r=d-a in [1, d]).
        slope21 = (le - l1e) - (l1h - lh)
        if abs(slope21) > 1e-12:
            g2 = int(round(-((lf2 - lf1) + float(d) * (l1e - lh)) / slope21))
        else:
            g2 = d >> 1
        if g2 < 1:
            g2 = 1
        elif g2 > d:
            g2 = d
        v2 = _log_leak_t0_tbl(g2, d, lgd, lf2, lf1, lf0, le, l1e, l1h, lh, lg_tbl)
        lo = np.int64(1)
        hi = d
        peak_r = np.int64(g2)
        peak_v2 = v2
        found = False
        if g2 < d:
            vr = _log_leak_t0_tbl(g2 + 1, d, lgd, lf2, lf1, lf0, le, l1e, l1h, lh, lg_tbl)
            if vr > v2:
                cur_r = g2 + 1
                cur_v = vr
                for _ in range(4):
                    if cur_r >= d:
                        peak_r, peak_v2, found = np.int64(cur_r), cur_v, True
                        break
                    nxt_v = _log_leak_t0_tbl(cur_r + 1, d, lgd, lf2, lf1, lf0, le, l1e, l1h, lh, lg_tbl)
                    if nxt_v <= cur_v:
                        peak_r, peak_v2, found = np.int64(cur_r), cur_v, True
                        break
                    cur_r += 1
                    cur_v = nxt_v
                if not found:
                    lo = np.int64(cur_r)
            elif g2 > 1:
                vl = _log_leak_t0_tbl(g2 - 1, d, lgd, lf2, lf1, lf0, le, l1e, l1h, lh, lg_tbl)
                if vl > v2:
                    cur_r = g2 - 1
                    cur_v = vl
                    for _ in range(4):
                        if cur_r <= 1:
                            peak_r, peak_v2, found = np.int64(cur_r), cur_v, True
                            break
                        nxt_v = _log_leak_t0_tbl(cur_r - 1, d, lgd, lf2, lf1, lf0, le, l1e, l1h, lh, lg_tbl)
                        if nxt_v <= cur_v:
                            peak_r, peak_v2, found = np.int64(cur_r), cur_v, True
                            break
                        cur_r -= 1
                        cur_v = nxt_v
                    if not found:
                        hi = np.int64(cur_r)
                else:
                    found = True
            else:
                found = True
        elif g2 > 1:
            vl = _log_leak_t0_tbl(g2 - 1, d, lgd, lf2, lf1, lf0, le, l1e, l1h, lh, lg_tbl)
            if vl > v2:
                hi = np.int64(g2 - 1)
            else:
                found = True
        else:
            found = True
        if not found:
            while lo < hi:
                mid = (lo + hi) >> 1
                if _log_leak_t0_tbl(mid, d, lgd, lf2, lf1, lf0, le, l1e, l1h, lh, lg_tbl) < _log_leak_t0_tbl(
                    mid + 1, d, lgd, lf2, lf1, lf0, le, l1e, l1h, lh, lg_tbl
                ):
                    lo = mid + 1
                else:
                    hi = mid
            peak_r = lo
            peak_v2 = _log_leak_t0_tbl(peak_r, d, lgd, lf2, lf1, lf0, le, l1e, l1h, lh, lg_tbl)
        if lf1 + peak_v2 + math.log(float(d)) >= ub_cut:
            het += _sum_t0_from_peak(peak_r, peak_v2, d, lf2, lf1, lf0, le, l1e, l1h, lh, 1.0 / ratio_h, ratio_e)
    return het, w0, w1, wd1, wd


@kernel(overloads="i64, f64*7", cache=True, nogil=True, inline="always")
def _deep_het_leakage(d, lf0, lf1, lf2, le, l1e, lh, l1h):
    """O(log d) exact deep-site (d > 64) heterozygote leakage expectation via log-concave unimodal peak search."""
    empty_lg = np.empty(0, np.float64)
    h_v = math.exp(lh)
    e_v = math.exp(le)
    ratio_h = math.exp(lh - l1h)
    ratio_e = math.exp(le - l1e)
    log_b0 = math.log(math.sqrt(h_v * e_v) + math.sqrt((1.0 - h_v) * (1.0 - e_v)))
    log_b2 = math.log(math.sqrt((1.0 - h_v) * e_v) + math.sqrt(h_v * (1.0 - e_v)))
    return _deep_het_leakage_core(d, lf0, lf1, lf2, le, l1e, lh, l1h, ratio_h, ratio_e, log_b0, log_b2, empty_lg, -700.0)


@kernel(
    overloads="i32[3]:?, i64[1], f64, f64, i64*3, f64[2], f64[1]*4, i32[1], f64[1], f64[1], f64[2], b, b, f64[1]",
    cache=True, nogil=True,
)
def _genotype_counts_into(
    counts,
    samples,
    eps,
    h,
    iters,
    start,
    stop,
    frequencies,
    wrong,
    homn,
    heta,
    hetn,
    covered,
    leak,
    slope,
    binomial,
    alleles_reversed,
    compute_leakage,
    total_depth,
):
    S = len(samples)
    if start >= stop or S == 0:
        return
    alt_index = 0 if alleles_reversed else 1
    ref_index = 1 - alt_index
    write_depth = len(total_depth) == len(covered)
    le, l1e = (math.log(eps), math.log(1.0 - eps))
    lh, l1h = (math.log(h), math.log(1.0 - h))
    ratio_h = h / (1.0 - h)
    ratio_e = eps / (1.0 - eps)
    log_b0 = math.log(math.sqrt(h * eps) + math.sqrt((1.0 - h) * (1.0 - eps)))
    log_b2 = math.log(math.sqrt((1.0 - h) * eps) + math.sqrt(h * (1.0 - eps)))
    cap = np.int64(64)
    t_ll0, t_ll1, t_ll2, t_mx = _build_ll_tables(eps, h, cap)
    lg_cap = np.int64(4096)
    if compute_leakage:
        lg_tbl = np.empty(lg_cap + 1, np.float64)
        lg_tbl[0] = 0.0
        for d_i in range(1, lg_cap + 1):
            lg_tbl[d_i] = lg_tbl[d_i - 1] + math.log(float(d_i))
    else:
        lg_tbl = np.empty(0, np.float64)

    gmax = 16
    gsize = gmax + 1
    grid_cnt = np.zeros((gsize, gsize), np.int32)
    used_r = np.empty(gsize * gsize, np.int32)
    used_a = np.empty(gsize * gsize, np.int32)

    u_a = np.empty(S, np.float64)
    u_n = np.empty(S, np.float64)
    u_w = np.empty(S, np.float64)
    u_l0 = np.empty(S, np.float64)
    u_l1 = np.empty(S, np.float64)
    u_l2 = np.empty(S, np.float64)
    u_mx = np.empty(S, np.float64)

    d_cap = 256
    depth_cnt = np.zeros(d_cap + 1, np.int32)
    used_d = np.empty(S, np.int64)
    over_d = np.empty(S, np.int64)
    over_cnt = np.empty(S, np.int32)

    tile = 256
    tile_r = np.empty((tile, S), np.int32)
    tile_a = np.empty((tile, S), np.int32)

    for t0 in range(start, stop, tile):
        t1 = stop if t0 + tile > stop else t0 + tile
        tw = t1 - t0
        for k in range(S):
            sample = samples[k]
            for j in range(tw):
                tile_r[j, k] = counts[sample, t0 + j, ref_index]
                tile_a[j, k] = counts[sample, t0 + j, alt_index]
        for j in range(tw):
            i = t0 + j
            c = 0
            dsum = 0.0
            n_grid = 0
            n_uniq = 0
            n_d = 0
            n_over = 0
            for k in range(S):
                r_v = tile_r[j, k]
                a_v = tile_a[j, k]
                d_v = np.int64(r_v) + np.int64(a_v)
                if d_v <= 0:
                    continue
                c += 1
                dsum += float(d_v)
                if compute_leakage:
                    if d_v <= d_cap:
                        if depth_cnt[d_v] == 0:
                            used_d[n_d] = d_v
                            n_d += 1
                        depth_cnt[d_v] += 1
                    else:
                        over_d[n_over] = d_v
                        n_over += 1
                if r_v >= 0 and a_v >= 0 and r_v <= gmax and a_v <= gmax:
                    if grid_cnt[r_v, a_v] == 0:
                        used_r[n_grid] = r_v
                        used_a[n_grid] = a_v
                        n_grid += 1
                    grid_cnt[r_v, a_v] += 1
                else:
                    u_a[n_uniq] = float(a_v)
                    u_n[n_uniq] = float(d_v)
                    u_w[n_uniq] = 1.0
                    if r_v >= 0 and a_v >= 0 and r_v <= cap and a_v <= cap:
                        u_mx[n_uniq] = t_mx[r_v, a_v]
                        u_l0[n_uniq] = t_ll0[r_v, a_v]
                        u_l1[n_uniq] = t_ll1[r_v, a_v]
                        u_l2[n_uniq] = t_ll2[r_v, a_v]
                    else:
                        fa = float(a_v)
                        fr = float(r_v)
                        v0 = fa * le + fr * l1e
                        v1 = fa * lh + fr * l1h
                        v2 = fa * l1e + fr * le
                        m = max(v0, v1, v2)
                        u_mx[n_uniq] = m
                        u_l0[n_uniq] = math.exp(v0 - m)
                        u_l1[n_uniq] = math.exp(v1 - m)
                        u_l2[n_uniq] = math.exp(v2 - m)
                    n_uniq += 1
            if write_depth:
                total_depth[i] = dsum
            covered[i] = c
            if c == 0:
                frequencies[i, 0] = 1.0
                continue
            for g in range(n_grid):
                r_v = used_r[g]
                a_v = used_a[g]
                cnt_g = grid_cnt[r_v, a_v]
                grid_cnt[r_v, a_v] = 0
                u_a[n_uniq] = float(a_v)
                u_n[n_uniq] = float(r_v + a_v)
                u_w[n_uniq] = float(cnt_g)
                u_mx[n_uniq] = t_mx[r_v, a_v]
                u_l0[n_uniq] = t_ll0[r_v, a_v]
                u_l1[n_uniq] = t_ll1[r_v, a_v]
                u_l2[n_uniq] = t_ll2[r_v, a_v]
                n_uniq += 1
            f0 = f1 = f2 = 1.0 / 3.0
            old = SITE_EM_INITIAL_LOG_LIKELIHOOD
            w_acc = 0.0
            hn_acc = 0.0
            ha_acc = 0.0
            hh_acc = 0.0
            for it in range(iters):
                value = 0.0
                c0 = c1 = c2 = 0.0
                w_acc = 0.0
                hn_acc = 0.0
                ha_acc = 0.0
                hh_acc = 0.0
                for u in range(n_uniq):
                    wt = u_w[u]
                    p0 = f0 * u_l0[u]
                    p1 = f1 * u_l1[u]
                    p2 = f2 * u_l2[u]
                    t = p0 + p1 + p2
                    value += wt * (u_mx[u] + math.log(t))
                    inv_t = wt / t
                    p0 *= inv_t
                    p1 *= inv_t
                    p2 *= inv_t
                    c0 += p0
                    c1 += p1
                    c2 += p2
                    a_s = u_a[u]
                    n_s = u_n[u]
                    w_acc += p0 * a_s + p2 * (n_s - a_s)
                    hn_acc += (p0 + p2) * n_s
                    ha_acc += p1 * a_s
                    hh_acc += p1 * n_s
                inv_tot = 1.0 / (c0 + c1 + c2)
                f0 = max(c0 * inv_tot, SITE_EM_FREQUENCY_FLOOR)
                f1 = max(c1 * inv_tot, SITE_EM_FREQUENCY_FLOOR)
                f2 = max(c2 * inv_tot, SITE_EM_FREQUENCY_FLOOR)
                inv_z = 1.0 / (f0 + f1 + f2)
                f0 *= inv_z
                f1 *= inv_z
                f2 *= inv_z
                if it > 3 and value - old < SITE_EM_LOG_GAIN_TOLERANCE:
                    break
                old = value
            frequencies[i, 0] = f0
            frequencies[i, 1] = f1
            frequencies[i, 2] = f2
            if compute_leakage:
                wrong[i] = w_acc
                homn[i] = hn_acc
                heta[i] = ha_acc
                hetn[i] = hh_acc
                lam = 0.0
                kap = 0.0
                lf0, lf1, lf2 = (math.log(f0), math.log(f1), math.log(f2))
                for u in range(n_d):
                    d = used_d[u]
                    dc = float(depth_cnt[d])
                    depth_cnt[d] = 0
                    het = 0.0
                    w0 = w1 = wd1 = wd = 0.0
                    if d <= cap:
                        for a_idx in range(d + 1):
                            r_idx = d - a_idx
                            e0 = f0 * t_ll0[r_idx, a_idx]
                            e1 = f1 * t_ll1[r_idx, a_idx]
                            e2 = f2 * t_ll2[r_idx, a_idx]
                            w = (e0 * a_idx + e2 * r_idx) / (e0 + e1 + e2)
                            het += binomial[d, a_idx] * w
                            if a_idx == 0:
                                w0 = w
                            if a_idx == 1:
                                w1 = w
                            if a_idx == d - 1:
                                wd1 = w
                            if a_idx == d:
                                wd = w
                    else:
                        het, w0, w1, wd1, wd = _deep_het_leakage_core(
                            d, lf0, lf1, lf2, le, l1e, lh, l1h, ratio_h, ratio_e, log_b0, log_b2, lg_tbl, -55.0
                        )
                    lam += dc * (f1 * het + f0 * w0 + f2 * wd)
                    kap += dc * d * (f0 * (w1 - w0) + f2 * (wd1 - wd))
                if n_over > 1:
                    over_d[:n_over].sort(kind="mergesort")
                    u_over = 0
                    cur_d = over_d[0]
                    cur_c = np.int32(1)
                    for o in range(1, n_over):
                        if over_d[o] == cur_d:
                            cur_c += np.int32(1)
                        else:
                            over_d[u_over] = cur_d
                            over_cnt[u_over] = cur_c
                            u_over += 1
                            cur_d = over_d[o]
                            cur_c = np.int32(1)
                    over_d[u_over] = cur_d
                    over_cnt[u_over] = cur_c
                    n_over = u_over + 1
                elif n_over == 1:
                    over_cnt[0] = np.int32(1)
                for o in range(n_over):
                    d = over_d[o]
                    dc = float(over_cnt[o])
                    het, w0, w1, wd1, wd = _deep_het_leakage_core(
                        d, lf0, lf1, lf2, le, l1e, lh, l1h, ratio_h, ratio_e, log_b0, log_b2, lg_tbl, -55.0
                    )
                    lam += dc * (f1 * het + f0 * w0 + f2 * wd)
                    kap += dc * d * (f0 * (w1 - w0) + f2 * (wd1 - wd))
                leak[i] = lam
                slope[i] = kap


@kernel(overloads="i32[3]:?, b[1]", cache=True, parallel=True, nogil=True)
def _reference_depth_sum(counts, reference):
    """Per-sample depth sums over reference sites directly from int32[S, L, 2] counts (zero tile allocs)."""
    n_samples, n_sites = counts.shape[:2]
    out = np.zeros(n_samples, dtype=np.float64)
    for s in prange(n_samples):
        acc = 0.0
        for i in range(n_sites):
            if reference[i]:
                acc += np.float64(np.int64(counts[s, i, 0]) + np.int64(counts[s, i, 1]))
        out[s] = acc
    return out


@kernel(overloads="i32[3]:?, f64[1], f64[1], f64, f64", cache=True, parallel=True, nogil=True)
def _site_dispersion_index(counts, total_depth, mean_depth, mean_sum, floor):
    """Per-site depth heterogeneity index X[i] directly from int32[S, L, 2] counts in L1-tiled site blocks."""
    n_samples, n_sites = counts.shape[:2]
    out = np.empty(n_sites, dtype=np.float64)
    tile_size = 1024
    n_tiles = (n_sites + tile_size - 1) // tile_size
    inv_df = 1.0 / np.float64(n_samples - 1)
    for tile in prange(n_tiles):
        lo = tile * tile_size
        hi = min(n_sites, lo + tile_size)
        width = hi - lo
        acc = np.zeros(width, dtype=np.float64)
        for s in range(n_samples):
            ms = mean_depth[s]
            for j in range(width):
                i = lo + j
                d = np.float64(np.int64(counts[s, i, 0]) + np.int64(counts[s, i, 1]))
                exp_d = (total_depth[i] / mean_sum) * ms
                diff = d - exp_d
                denom = exp_d if exp_d > floor else floor
                acc[j] += (diff * diff) / denom
        for j in range(width):
            out[lo + j] = acc[j] * inv_df
    return out


@kernel(overloads="i32[3]:?, i64[1]", cache=True, parallel=True, nogil=True)
def _passing_depths(counts, keep_indices):
    """Build C-contiguous int32[S, len(keep_indices)] depths directly on passing sites (plus int32 overflow mask)."""
    n_samples = counts.shape[0]
    m = len(keep_indices)
    out = np.empty((n_samples, m), dtype=np.int32)
    overflow = np.zeros(n_samples, dtype=np.uint8)
    for s in prange(n_samples):
        ov = np.uint8(0)
        for j in range(m):
            i = keep_indices[j]
            d = np.int64(counts[s, i, 0]) + np.int64(counts[s, i, 1])
            if d > 2147483647 or d < 0:
                ov = np.uint8(1)
            else:
                out[s, j] = np.int32(d)
        overflow[s] = ov
    return out, overflow


@kernel(overloads="i32[3]:?", cache=True, parallel=True, nogil=True)
def _all_depths(counts):
    """Build C-contiguous int32[S, L] depths directly from int32[S, L, 2] counts in parallel (plus overflow mask)."""
    n_samples, n_sites = counts.shape[:2]
    out = np.empty((n_samples, n_sites), dtype=np.int32)
    overflow = np.zeros(n_samples, dtype=np.uint8)
    for s in prange(n_samples):
        ov = np.uint8(0)
        for i in range(n_sites):
            d = np.int64(counts[s, i, 0]) + np.int64(counts[s, i, 1])
            if d > 2147483647 or d < 0:
                ov = np.uint8(1)
            else:
                out[s, i] = np.int32(d)
        overflow[s] = ov
    return out, overflow


def _genotype_expectations_counts(
    counts,
    samples,
    eps,
    h,
    iters,
    team: ThreadSource = 1,
    *,
    map_work=map,
    alleles_reversed: bool = False,
    compute_leakage: bool = True,
    total_depth: np.ndarray | None = None,
):
    """Direct-count chunks with disjoint output slices, evaluated by the caller's ordered map."""
    counts = np.ascontiguousarray(counts, dtype=np.int32)
    samples = np.ascontiguousarray(samples, dtype=np.int64)
    L = counts.shape[1]
    empty = np.empty(0, dtype=np.float64)
    if compute_leakage:
        values = (
            np.zeros((L, 3)),
            np.zeros(L),
            np.zeros(L),
            np.zeros(L),
            np.zeros(L),
            np.zeros(L, np.int32),
            np.zeros(L),
            np.zeros(L),
        )
    else:
        values = (
            np.zeros((L, 3)),
            empty,
            empty,
            empty,
            empty,
            np.zeros(L, np.int32),
            empty,
            empty,
        )
    depth_out = empty if total_depth is None else total_depth
    if L == 0:
        return values
    capacity = _tile_sites(counts.shape[0])
    tasks = min(capacity, 4 * thread_count(team))
    span = max(1, (L + tasks - 1) // tasks)
    chunks = [(start, min(start + span, L)) for start in range(0, L, span)]
    chunks.sort(key=lambda bounds: bounds[1] - bounds[0], reverse=True)
    binomial = _depth_binomial(h) if compute_leakage else np.empty((0, 0), dtype=np.float64)
    rev_flag = bool(alleles_reversed)
    leak_flag = bool(compute_leakage)
    _genotype_counts_into(counts, samples, eps, h, iters, 0, 0, *values, binomial, rev_flag, leak_flag, depth_out)

    def work(bounds):
        _genotype_counts_into(counts, samples, eps, h, iters, *bounds, *values, binomial, rev_flag, leak_flag, depth_out)

    list(map_work(work, chunks))
    return values


# Sparse integer histogram RAM budget in _peak_core: keep_idx + counts + smooth + centres = 32 B/bin (AUDIT-05:155).
_PEAK_CORE_SPARSE_MAX_BINS = (128 << 20) // 32


def _merge_half_open_intervals(starts: np.ndarray, stops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint sorted half-open intervals [m_starts[i], m_stops[i]) covering all [starts, stops)."""
    nonempty = stops > starts
    starts = starts[nonempty]
    stops = stops[nonempty]
    if len(starts) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    order = np.argsort(starts, kind="stable")
    starts = starts[order]
    stops = stops[order]
    cum_max = np.maximum.accumulate(stops)
    is_new = np.empty(len(starts), dtype=np.bool_)
    is_new[0] = True
    is_new[1:] = starts[1:] > cum_max[:-1]
    starts_idx = np.flatnonzero(is_new)
    ends_idx = np.empty_like(starts_idx)
    ends_idx[:-1] = starts_idx[1:] - 1
    ends_idx[-1] = len(starts) - 1
    return starts[starts_idx], cum_max[ends_idx]


def _expand_intervals(m_starts: np.ndarray, m_stops: np.ndarray, total: int, chunk_bins: int = 1 << 20) -> np.ndarray:
    """Materialize sorted unique indices from disjoint merged half-open intervals with bounded scratch."""
    out = np.empty(total, dtype=np.int64)
    lengths = m_stops - m_starts
    n_iv = len(lengths)
    pos = 0
    i = 0
    while i < n_iv:
        if int(lengths[i]) >= chunk_bins:
            s = int(m_starts[i])
            e = int(m_stops[i])
            while s < e:
                s1 = min(s + chunk_bins, e)
                ln = s1 - s
                out[pos : pos + ln] = np.arange(s, s1, dtype=np.int64)
                pos += ln
                s = s1
            i += 1
            continue
        j = i
        seg = 0
        while j < n_iv and seg + int(lengths[j]) <= chunk_bins:
            seg += int(lengths[j])
            j += 1
        lens = lengths[i:j]
        cum = np.empty(j - i, dtype=np.int64)
        cum[0] = 0
        if j - i > 1:
            np.cumsum(lens[:-1], out=cum[1:])
        out[pos : pos + seg] = np.arange(seg, dtype=np.int64) + np.repeat(m_starts[i:j] - cum, lens)
        pos += seg
        i = j
    return out


def _boxcar_runs(
    uniq: np.ndarray, ucnt: np.ndarray, nb: int, smooth: int, start: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact piecewise-constant runs [r_lo, r_hi) covering [0, nb) with integer boxcar sum ``r_num``."""
    if len(uniq) == 0:
        return np.array([0], dtype=np.int64), np.array([nb], dtype=np.int64), np.array([0], dtype=np.int64)
    ucnt_i = np.asarray(ucnt, dtype=np.int64)
    ev_pos = np.concatenate((np.maximum(0, uniq - start), np.minimum(nb, uniq + (smooth - start))))
    ev_delta = np.concatenate((ucnt_i, -ucnt_i))
    inside = ev_pos < nb
    ev_pos = ev_pos[inside]
    ev_delta = ev_delta[inside]
    u_pos, inv = np.unique(ev_pos, return_inverse=True)
    deltas = np.zeros(len(u_pos), dtype=np.int64)
    np.add.at(deltas, inv, ev_delta)
    vals = np.cumsum(deltas)
    if u_pos[0] > 0:
        u_pos = np.concatenate((np.array([0], dtype=np.int64), u_pos))
        vals = np.concatenate((np.array([0], dtype=np.int64), vals))
    keep = np.empty(len(vals), dtype=np.bool_)
    keep[0] = True
    keep[1:] = vals[1:] != vals[:-1]
    r_lo = u_pos[keep]
    r_num = vals[keep]
    r_hi = np.empty_like(r_lo)
    r_hi[:-1] = r_lo[1:]
    r_hi[-1] = nb
    return r_lo, r_hi, r_num


def _smoothstep(val: float) -> float:
    """Monotone C^1 cubic smoothstep clamped to [0, 1]."""
    s = min(max(float(val), 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def _smoothstep_arr(val: np.ndarray) -> np.ndarray:
    """Vectorised monotone C^1 cubic smoothstep clamped to [0, 1]."""
    s = np.clip(val, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


_CONT_PEAK_BINS = 128


@kernel(overloads="i32[3]:?|i32[3]:A:?, i64[1], f64[1], f64, f64, i64, b", cache=True, parallel=True, nogil=True)
def _weighted_r5_expected_carriers_kernel(counts, active, w_act, eps, h, iters, alleles_reversed):
    """Tiled parallel site EM returning ``covered_w * (1 - F.max(1))`` with O(N * tile) scratch (B1 / D03-01)."""
    n_act = len(active)
    n_sites = counts.shape[1]
    out = np.zeros(n_sites, dtype=np.float64)
    if n_act == 0 or n_sites == 0:
        return out
    ref_idx = 1 if alleles_reversed else 0
    alt_idx = 0 if alleles_reversed else 1
    le = math.log(eps)
    l1e = math.log1p(-eps)
    lh = math.log(h)
    l1h = math.log1p(-h)
    cap = np.int64(64)
    t_ll0, t_ll1, t_ll2, _ = _build_ll_tables(eps, h, cap)
    tile_size = np.int64(256)
    if n_act > 256:
        tile_size = np.int64(65536 // n_act)
        if tile_size < 1:
            tile_size = np.int64(1)
    n_tiles = (n_sites + tile_size - 1) // tile_size
    for tile in prange(n_tiles):
        lo = tile * tile_size
        hi = n_sites if lo + tile_size > n_sites else lo + tile_size
        tw = hi - lo
        tile_r = np.empty((tw, n_act), np.int32)
        tile_a = np.empty((tw, n_act), np.int32)
        for k in range(n_act):
            s = active[k]
            for j in range(tw):
                tile_r[j, k] = counts[s, lo + j, ref_idx]
                tile_a[j, k] = counts[s, lo + j, alt_idx]
        l0 = np.empty(n_act, np.float64)
        l1 = np.empty(n_act, np.float64)
        l2 = np.empty(n_act, np.float64)
        w_obs = np.empty(n_act, np.float64)
        for j in range(tw):
            cov_w = 0.0
            n_obs = 0
            for k in range(n_act):
                rv = tile_r[j, k]
                av = tile_a[j, k]
                if np.int64(rv) + np.int64(av) <= 0:
                    continue
                wk = w_act[k]
                cov_w += wk
                w_obs[n_obs] = wk
                if 0 <= rv <= cap and 0 <= av <= cap:
                    l0[n_obs] = t_ll0[rv, av]
                    l1[n_obs] = t_ll1[rv, av]
                    l2[n_obs] = t_ll2[rv, av]
                else:
                    fr = float(rv)
                    fa = float(av)
                    v0 = fa * le + fr * l1e
                    v1 = fa * lh + fr * l1h
                    v2 = fa * l1e + fr * le
                    mx = v0 if v0 >= v1 else v1
                    if v2 > mx:
                        mx = v2
                    l0[n_obs] = math.exp(v0 - mx)
                    l1[n_obs] = math.exp(v1 - mx)
                    l2[n_obs] = math.exp(v2 - mx)
                n_obs += 1
            if cov_w <= 0.0:
                out[lo + j] = 0.0
                continue
            f0 = 1.0 / 3.0
            f1 = 1.0 / 3.0
            f2 = 1.0 / 3.0
            old = SITE_EM_INITIAL_LOG_LIKELIHOOD
            for it in range(iters):
                value = 0.0
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                for u in range(n_obs):
                    p0 = f0 * l0[u]
                    p1 = f1 * l1[u]
                    p2 = f2 * l2[u]
                    tot = p0 + p1 + p2
                    if tot < POSITIVE_WEIGHT_FLOOR:
                        tot = POSITIVE_WEIGHT_FLOOR
                    wk = w_obs[u]
                    value += wk * math.log(tot)
                    inv_t = wk / tot
                    s0 += p0 * inv_t
                    s1 += p1 * inv_t
                    s2 += p2 * inv_t
                inv_tot = 1.0 / (s0 + s1 + s2)
                f0 = s0 * inv_tot
                if f0 < SITE_EM_FREQUENCY_FLOOR:
                    f0 = SITE_EM_FREQUENCY_FLOOR
                f1 = s1 * inv_tot
                if f1 < SITE_EM_FREQUENCY_FLOOR:
                    f1 = SITE_EM_FREQUENCY_FLOOR
                f2 = s2 * inv_tot
                if f2 < SITE_EM_FREQUENCY_FLOOR:
                    f2 = SITE_EM_FREQUENCY_FLOOR
                inv_z = 1.0 / (f0 + f1 + f2)
                f0 *= inv_z
                f1 *= inv_z
                f2 *= inv_z
                if it > 3 and value - old < SITE_EM_LOG_GAIN_TOLERANCE:
                    break
                old = value
            f_max = f0 if f0 >= f1 else f1
            if f2 > f_max:
                f_max = f2
            out[lo + j] = cov_w * (1.0 - f_max)
    return out


def _weighted_r5_expected_carriers(
    counts: np.ndarray,
    sample_weights: np.ndarray,
    eps: float,
    h: float,
    iters: int,
    *,
    alleles_reversed: bool = False,
) -> np.ndarray:
    """Weighted site EM returning continuous expected minor-allele carriers ``covered_w * (1 - F.max(1))`` (D03-01).

    Reduces identically to ``_genotype_expectations_counts`` when ``sample_weights`` is 0/1, and transitions
    C^1-continuously as any sample's clean weight ``1 - p_contam`` moves across (0, 1). Streams over site tiles
    in native code so peak working RAM is O(N * tile) with O(L) output only."""
    w = np.asarray(sample_weights, dtype=np.float64)
    active = np.ascontiguousarray(np.flatnonzero(w > 0.0), dtype=np.int64)
    L = counts.shape[1]
    if len(active) == 0 or L == 0:
        return np.zeros(L, dtype=np.float64)
    w_act = np.ascontiguousarray(w[active], dtype=np.float64)
    counts_arr = (
        counts if (isinstance(counts, np.ndarray) and counts.dtype == np.int32) else np.ascontiguousarray(counts, dtype=np.int32)
    )
    tile_size = 256 if len(active) <= 256 else max(1, 65536 // len(active))
    n_tiles = max(1, (L + tile_size - 1) // tile_size)
    with bounded_team(n_tiles):
        return _weighted_r5_expected_carriers_kernel(
            counts_arr, active, w_act, float(eps), float(h), np.int64(iters), np.bool_(alleles_reversed)
        )


def _smooth_histogram(counts, kernel):
    """Zero-padded convolution at the input bin centres, even when the kernel spans more bins."""
    start = (len(kernel) - 1) // 2
    return np.convolve(counts, kernel, mode="full")[start : start + len(counts)]


def _peak_core(x, smooth, integer=False, *, reverse=False):
    """Mode and left/right Gaussian-equivalent sds from the half-maximum crossings of a smoothed histogram over the
    core percentile range; the observed values are kept for the window walk's extension beyond that range."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo, hi = np.percentile(x, _HISTOGRAM_RANGE_PERCENTILES)
    q25, q75 = np.percentile(x, [25, 75])
    width = 2 * (q75 - q25) / len(x) ** (1 / 3)
    if integer:
        width = max(1.0, float(np.round(width)))
        lo = np.floor(lo) - 0.5
        nb = int(np.ceil((hi - lo) / width))
        hi = lo + nb * width
        kernel = np.ones(smooth) / smooth
    else:
        # Fixed grid count + linear (CIC) splatting + continuous-bandwidth Gaussian kernel eliminates
        # Freedman-Diaconis bin-count and discrete-bin-jump discontinuities on continuous metrics (D03-19).
        nb = _CONT_PEAK_BINS
        if hi <= lo or hi - lo <= nb * np.spacing(max(abs(lo), abs(hi), 1.0)):
            mode = float(0.5 * (lo + hi))
            centres = np.array([mode], dtype=float)
            counts = np.array([len(x)], dtype=float)
            kernel = np.ones(smooth) / smooth
            return dict(
                mode=mode,
                sd_left=0.0,
                sd_right=0.0,
                peak_density=1.0,
                tied_mode=False,
                core_weight=0.0,
                bins=1,
                centres=centres,
                smooth=counts.astype(float),
                counts=counts,
                kernel=kernel,
                values=x,
                n=len(x),
                width=1.0,
            )
        bin_width = float((hi - lo) / nb)
        centres = lo + (np.arange(nb, dtype=float) + 0.5) * bin_width
        in_core = x[(x >= lo) & (x <= hi)]
        counts = np.zeros(nb, dtype=float)
        if len(in_core):
            u = (in_core - (lo + 0.5 * bin_width)) / bin_width
            idx0 = np.floor(u).astype(np.int64)
            frac = u - idx0
            c0 = np.clip(idx0, 0, nb - 1)
            c1 = np.clip(idx0 + 1, 0, nb - 1)
            np.add.at(counts, c0, 1.0 - frac)
            np.add.at(counts, c1, frac)
        if smooth > 1:
            # Continuous Silverman Gaussian KDE bandwidth scaled by sqrt(smooth / 5) removes Freedman-Diaconis
            # bin-count jumps while staying well-calibrated from n = 1,000 to n = 200,000+ (D03-19).
            iqr_sd = max((q75 - q25) / 1.3489795003921634, HISTOGRAM_WIDTH_FLOOR)
            sigma_x = max(1.35 * iqr_sd * (len(x) ** (-0.2)) * math.sqrt(smooth / 5.0), bin_width)
            sigma_b = sigma_x / bin_width
            radius = min(max(int(math.ceil(3.0 * sigma_b)), 1), nb - 1)
            grid_k = np.arange(-radius, radius + 1, dtype=float)
            kernel = np.exp(-0.5 * (grid_k / sigma_b) ** 2)
            kernel /= float(kernel.sum())
        else:
            kernel = np.ones(1, dtype=float)
        smoothed = _smooth_histogram(counts, kernel)
    if integer and nb > _WALK_MAXIMUM_BINS and (nb > (1 << 50) or smooth > 1024):
        # Beyond float64 unit-spacing / extreme smoothing kernels, widen integer bins to stay finite in RAM.
        width = max(width, float(np.ceil((hi - lo) / _WALK_MAXIMUM_BINS)))
        nb = int(np.ceil((hi - lo) / width))
        hi = lo + nb * width
    if integer and nb > _WALK_MAXIMUM_BINS:
        # Exact sparse histogram over occupied bins, their smoothing support (+ 1 zero neighbour for
        # half-maximum interpolation), and both core endpoints (for _walk_beyond). Merge sorted intervals
        # directly in O(U log U) instead of broadcasting uniq + offsets in O(U * smooth) (AUDIT-05:155).
        start = (smooth - 1) // 2
        in_core = x[(x >= lo) & (x <= hi)]
        idx = np.clip(np.floor((in_core - lo) / width).astype(np.int64), 0, nb - 1)
        uniq, ucnt = np.unique(idx, return_counts=True)
        iv_lo = [np.array([0, max(0, nb - smooth)], dtype=np.int64)]
        iv_hi = [np.array([min(smooth, nb), nb], dtype=np.int64)]
        if len(uniq):
            iv_lo.append(np.maximum(0, uniq - (start + 1)))
            iv_hi.append(np.minimum(nb, uniq + (smooth - start + 1)))
        m_starts, m_stops = _merge_half_open_intervals(np.concatenate(iv_lo), np.concatenate(iv_hi))
        total_keep = int((m_stops - m_starts).sum())
        bin_width = float(width)
        if total_keep > _PEAK_CORE_SPARSE_MAX_BINS:
            # Disjoint intervals exceed the 128 MiB dense-sparse cap: evaluate mode, half-maximum
            # crossings, and _bounds exactly on the <= 2*U piecewise-constant boxcar runs.
            r_lo, r_hi, r_num = _boxcar_runs(uniq, ucnt, nb, smooth, start)
            max_num = int(r_num.max())
            top = max_num / float(smooth)
            max_runs = np.flatnonzero(r_num == max_num)
            if ties.reverse_conventions(reverse):
                p_run = int(max_runs[-1])
                p_bin = int(r_hi[p_run] - 1)
            else:
                p_run = int(max_runs[0])
                p_bin = int(r_lo[p_run])
            tied_mode = bool((nb > 1) if max_num == 0 else int((r_hi[max_runs] - r_lo[max_runs]).sum()) > 1)
            mode = float(lo + (p_bin + 0.5) * bin_width)
            if smooth > 1 and not tied_mode and 0 < p_bin < nb - 1:
                # Look up immediate neighbour bins across runs (identical to dense/sparse parabolic vertex).
                y_l = (int(r_num[p_run - 1]) if p_bin == int(r_lo[p_run]) else max_num) / float(smooth)
                y_r = (int(r_num[p_run + 1]) if p_bin == int(r_hi[p_run]) - 1 else max_num) / float(smooth)
                denom_p = y_l - 2.0 * top + y_r
                if denom_p < -1e-12 and top > y_l and top > y_r:
                    delta_p = min(max(0.5 * (y_l - y_r) / denom_p, -0.5), 0.5)
                    mode = float(mode + delta_p * bin_width)
            half = top / 2.0
            t = p_run
            while t > 0 and (r_num[t] / float(smooth)) > half:
                t -= 1
            si = r_num[t] / float(smooth)
            if si > half:
                left = lo + 0.5 * bin_width
            elif t == p_run:
                left = mode
            else:
                sj = r_num[t + 1] / float(smooth)
                ci = lo + (int(r_hi[t]) - 1 + 0.5) * bin_width
                cj = lo + (int(r_hi[t]) + 0.5) * bin_width
                left = ci if sj == si else cj + (half - sj) * (ci - cj) / (si - sj)
            t = p_run
            while t + 1 < len(r_num) and (r_num[t] / float(smooth)) > half:
                t += 1
            si = r_num[t] / float(smooth)
            if si > half:
                right = lo + (nb - 1 + 0.5) * bin_width
            elif t == p_run:
                right = mode
            else:
                sj = r_num[t - 1] / float(smooth)
                ci = lo + (int(r_lo[t]) + 0.5) * bin_width
                cj = lo + (int(r_lo[t]) - 1 + 0.5) * bin_width
                right = ci if sj == si else cj + (half - sj) * (ci - cj) / (si - sj)
            f = np.sqrt(2 * np.log(2))
            density = top / (len(x) * bin_width)
            sd_left, sd_right = (max(0.0, (mode - left) / f), max(0.0, (right - mode) / f))
            # Retain only the two core-edge strips (<= 2 * smooth bins) required by _walk_beyond.
            e_starts, e_stops = _merge_half_open_intervals(iv_lo[0], iv_hi[0])
            edge_idx = _expand_intervals(e_starts, e_stops, int((e_stops - e_starts).sum()))
            edge_counts = np.zeros(len(edge_idx), dtype=int)
            if len(uniq):
                e_pos = np.searchsorted(edge_idx, uniq)
                hit = (e_pos < len(edge_idx)) & (edge_idx[np.minimum(e_pos, len(edge_idx) - 1)] == uniq)
                edge_counts[e_pos[hit]] = ucnt[hit]
                pref = np.concatenate(([0], np.cumsum(ucnt)))
                r_pos = np.searchsorted(uniq, edge_idx + start, side="right")
                l_pos = np.searchsorted(uniq, edge_idx - (smooth - 1 - start), side="left")
                edge_smooth = (pref[r_pos] - pref[l_pos]) / float(smooth)
            else:
                edge_smooth = np.zeros(len(edge_idx), dtype=float)
            return dict(
                mode=mode,
                sd_left=float(sd_left),
                sd_right=float(sd_right),
                peak_density=float(density),
                tied_mode=tied_mode,
                core_weight=float(density * np.sqrt(2 * np.pi) * 0.5 * (sd_left + sd_right)),
                bins=nb,
                centres=lo + (edge_idx + 0.5) * bin_width,
                smooth=edge_smooth,
                counts=edge_counts,
                kernel=kernel,
                values=x,
                n=len(x),
                width=bin_width,
                _runs=(r_lo, r_hi, r_num, float(lo), nb, p_bin, p_run),
            )
        keep_idx = _expand_intervals(m_starts, m_stops, total_keep)
        counts = np.zeros(len(keep_idx), dtype=int)
        if len(uniq):
            counts[np.searchsorted(keep_idx, uniq)] = ucnt
            pref = np.concatenate(([0], np.cumsum(ucnt)))
            r_pos = np.searchsorted(uniq, keep_idx + start, side="right")
            l_pos = np.searchsorted(uniq, keep_idx - (smooth - 1 - start), side="left")
            smoothed = (pref[r_pos] - pref[l_pos]) / float(smooth)
        else:
            smoothed = np.zeros(len(keep_idx), dtype=float)
        centres = lo + (keep_idx + 0.5) * width
    elif integer:
        counts, edges = np.histogram(x, bins=nb, range=(lo, hi))
        centres = 0.5 * (edges[1:] + edges[:-1])
        smoothed = _smooth_histogram(counts, kernel)
        bin_width = float(edges[1] - edges[0])
    p = ties.conv_argmax(smoothed, reverse=reverse)
    top = smoothed[p]
    tied_mode = bool((nb > 1) if top == 0.0 else (np.count_nonzero(smoothed == top) > 1))
    mode = float(centres[p])
    if smooth > 1 and not tied_mode and 0 < p < len(smoothed) - 1:
        # Sub-bin parabolic vertex refinement eliminates discrete bin-centre mode jumps (D03-19).
        if (not integer) or (abs((centres[p] - centres[p - 1]) - bin_width) < 1e-6 * bin_width and abs((centres[p + 1] - centres[p]) - bin_width) < 1e-6 * bin_width):
            y_l, y_c, y_r = float(smoothed[p - 1]), float(top), float(smoothed[p + 1])
            denom_p = y_l - 2.0 * y_c + y_r
            if denom_p < -1e-12 and y_c > y_l and y_c > y_r:
                delta_p = min(max(0.5 * (y_l - y_r) / denom_p, -0.5), 0.5)
                mode = float(centres[p] + delta_p * bin_width)

    def cross(direction):
        i = p
        while 0 <= i + direction < len(smoothed) and smoothed[i] > top / 2:
            i += direction
        j = i - direction
        if not 0 <= j < len(smoothed) or smoothed[i] > top / 2 or smoothed[j] == smoothed[i]:
            return centres[i]
        return centres[j] + (top / 2 - smoothed[j]) * (centres[i] - centres[j]) / (smoothed[i] - smoothed[j])

    left, right = (cross(-1), cross(+1))
    f = np.sqrt(2 * np.log(2))
    density = top / (len(x) * bin_width)
    sd_left, sd_right = (max(0.0, (mode - left) / f), max(0.0, (right - mode) / f))
    return dict(
        mode=mode,
        sd_left=float(sd_left),
        sd_right=float(sd_right),
        peak_density=float(density),
        tied_mode=tied_mode,
        core_weight=float(density * np.sqrt(2 * np.pi) * 0.5 * (sd_left + sd_right)),
        bins=nb,
        centres=centres,
        smooth=smoothed,
        counts=counts,
        kernel=kernel,
        values=x,
        n=len(x),
        width=bin_width,
    )


def _core_posterior(core, c, smooth):
    """The core's local posterior (Gaussian null from the half-maximum widths / smoothed density) at bin centres c."""
    density = smooth / (core["n"] * core["width"])
    sd = np.where(c < core["mode"], core["sd_left"], core["sd_right"])
    z = np.divide(c - core["mode"], sd, out=np.where(c == core["mode"], 0.0, np.inf), where=sd > 0)
    null = core["peak_density"] * np.exp(-0.5 * z**2)
    return np.where(density > 0, np.clip(null / np.maximum(density, POSITIVE_WEIGHT_FLOOR), 0, 1), 1.0)


def _interp_crossing(c_in: float, p_in: float, c_out: float, p_out: float, level: float) -> float:
    """Continuous linearly interpolated level crossing between bracketing bin centres (D03-20)."""
    denom = p_in - p_out
    if denom <= 1e-30:
        return 0.5 * (c_in + c_out)
    t = min(max((p_in - level) / denom, 0.0), 1.0)
    return float(c_in + t * (c_out - c_in))


def _walk_beyond(core, level, direction, *, edge_centre: float | None = None, edge_post: float | None = None):
    """Continue the window walk past the core histogram's edge on bins of the same width aligned with it, over the
    observed values beyond the edge (smoothing continues across the edge). Returns the linearly interpolated bound,
    or +-inf when the walk reaches the most extreme observed value (D03-20)."""
    width, centres, x = core["width"], core["centres"], core["values"]
    edge = centres[-1] + 0.5 * width if direction > 0 else centres[0] - 0.5 * width
    tail = x[x > edge] if direction > 0 else x[x < edge]
    if tail.size == 0:
        return direction * np.inf
    reach = float(tail.max() - edge) if direction > 0 else float(edge - tail.min())
    n_bins = int(np.ceil(reach / width))
    capped = n_bins > _WALK_MAXIMUM_BINS
    n_bins = max(min(n_bins, _WALK_MAXIMUM_BINS), 1)
    span = (edge, edge + n_bins * width) if direction > 0 else (edge - n_bins * width, edge)
    counts, _ = np.histogram(tail, bins=n_bins, range=span)
    if direction < 0:
        counts = counts[::-1]  # outward order
    kernel = core["kernel"]
    inner = core["counts"][-len(kernel) :] if direction > 0 else core["counts"][: len(kernel)][::-1]
    joined = np.concatenate([inner, counts]).astype(float)
    smooth = _smooth_histogram(joined, kernel)[len(inner) :]
    outward = edge + direction * (np.arange(n_bins) + 0.5) * width
    posterior = _core_posterior(core, outward, smooth)
    below = np.flatnonzero(posterior < level)
    if below.size:
        idx = int(below[0])
        if idx == 0:
            c_in = float(centres[-1] if direction > 0 else centres[0]) if edge_centre is None else float(edge_centre)
            p_in = (
                float(_core_posterior(core, c_in, float(core["smooth"][-1 if direction > 0 else 0])))
                if edge_post is None
                else float(edge_post)
            )
            return _interp_crossing(c_in, p_in, float(outward[0]), float(posterior[0]), level)
        return _interp_crossing(float(outward[idx - 1]), float(posterior[idx - 1]), float(outward[idx]), float(posterior[idx]), level)
    return float(edge + direction * n_bins * width) if capped else direction * np.inf


def _bounds(core, level):
    """Window around the mode inside which the core's local posterior is >= level, with linearly interpolated
    level crossings between bracketing bin centres for continuity (D03-20)."""
    if core["sd_left"] == 0.0 and core["sd_right"] == 0.0:
        return (-np.inf, np.inf)
    runs = core.get("_runs")
    if runs is not None:
        r_lo, r_hi, r_num, lo_edge, nb, p_bin, p_run = runs
        width = float(core["width"])
        smooth_f = float(len(core["kernel"]))

        def _post_at(bin_idx: int, s_val: float) -> float:
            return float(_core_posterior(core, lo_edge + (bin_idx + 0.5) * width, s_val))

        def _s_at(bin_idx: int) -> float:
            r_idx = int(np.searchsorted(r_hi, bin_idx, side="right"))
            return int(r_num[r_idx]) / smooth_f

        left_stop = 0
        reached_left = True
        for t in range(p_run, -1, -1):
            hi_b = min(int(r_hi[t]) - 1, p_bin - 1)
            lo_b = int(r_lo[t])
            if lo_b > hi_b:
                continue
            s_val = int(r_num[t]) / smooth_f
            if _post_at(lo_b, s_val) >= level:
                continue
            a, b = lo_b, hi_b
            while a < b:
                mid = (a + b + 1) // 2
                if _post_at(mid, s_val) < level:
                    a = mid
                else:
                    b = mid - 1
            left_stop = a + 1
            reached_left = False
            break
        right_stop = nb - 1
        reached_right = True
        for t in range(p_run, len(r_num)):
            lo_b = max(int(r_lo[t]), p_bin + 1)
            hi_b = int(r_hi[t]) - 1
            if lo_b > hi_b:
                continue
            s_val = int(r_num[t]) / smooth_f
            if _post_at(hi_b, s_val) >= level:
                continue
            a, b = lo_b, hi_b
            while a < b:
                mid = (a + b) // 2
                if _post_at(mid, s_val) < level:
                    b = mid
                else:
                    a = mid + 1
            right_stop = a - 1
            reached_right = False
            break
        if reached_left:
            lo_out = _walk_beyond(
                core, level, -1, edge_centre=lo_edge + 0.5 * width, edge_post=_post_at(0, _s_at(0))
            )
        else:
            c_in = lo_edge + (left_stop + 0.5) * width
            c_out = lo_edge + (left_stop - 1 + 0.5) * width
            lo_out = _interp_crossing(c_in, _post_at(left_stop, _s_at(left_stop)), c_out, _post_at(left_stop - 1, _s_at(left_stop - 1)), level)
        if reached_right:
            hi_out = _walk_beyond(
                core, level, +1, edge_centre=lo_edge + (nb - 1 + 0.5) * width, edge_post=_post_at(nb - 1, _s_at(nb - 1))
            )
        else:
            c_in = lo_edge + (right_stop + 0.5) * width
            c_out = lo_edge + (right_stop + 1 + 0.5) * width
            hi_out = _interp_crossing(c_in, _post_at(right_stop, _s_at(right_stop)), c_out, _post_at(right_stop + 1, _s_at(right_stop + 1)), level)
        return (float(lo_out), float(hi_out))
    c = core["centres"]
    posterior = _core_posterior(core, c, core["smooth"])
    p = int(np.argmin(np.abs(c - core["mode"])))
    i = p
    while i > 0 and posterior[i - 1] >= level:
        i -= 1
    j = p
    while j < len(c) - 1 and posterior[j + 1] >= level:
        j += 1
    if i == 0:
        lo = _walk_beyond(core, level, -1, edge_centre=float(c[0]), edge_post=float(posterior[0]))
    else:
        lo = _interp_crossing(float(c[i]), float(posterior[i]), float(c[i - 1]), float(posterior[i - 1]), level)
    if j == len(c) - 1:
        hi = _walk_beyond(core, level, +1, edge_centre=float(c[-1]), edge_post=float(posterior[-1]))
    else:
        hi = _interp_crossing(float(c[j]), float(posterior[j]), float(c[j + 1]), float(posterior[j + 1]), level)
    return (float(lo), float(hi))


def _core_record(core):
    return {key: core[key] for key in ("mode", "sd_left", "sd_right", "core_weight")}


def _log_poisson_pmf(W, mu, log_w_factorial):
    return W * np.log(np.maximum(mu, POSITIVE_WEIGHT_FLOOR)) - mu - log_w_factorial


def _posterior_clean(log_clean, log_artefact):
    return 1 / (1 + np.exp(np.clip(log_artefact - log_clean, -POSTERIOR_LOG_ODDS_BOUND, POSTERIOR_LOG_ODDS_BOUND)))


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _nb_log1pmx_q_and_deriv(r):
    """q(r) = (log(1 + r) - r) / r^2 and dq/dr without cancellation near r = 0."""
    if abs(r) < 0.05:
        q = -0.5 + r * (
            1.0 / 3.0
            + r
            * (
                -0.25
                + r
                * (
                    0.2
                    + r
                    * (
                        -1.0 / 6.0
                        + r
                        * (
                            1.0 / 7.0
                            + r
                            * (
                                -0.125
                                + r * (1.0 / 9.0 + r * (-0.1 + r * (1.0 / 11.0 - r / 12.0)))
                            )
                        )
                    )
                )
            )
        )
        qp = 1.0 / 3.0 + r * (
            -0.5
            + r
            * (
                0.6
                + r
                * (
                    -2.0 / 3.0
                    + r
                    * (
                        5.0 / 7.0
                        + r
                        * (
                            -0.75
                            + r
                            * (
                                7.0 / 9.0
                                + r * (-0.8 + r * (9.0 / 11.0 - r * (10.0 / 12.0)))
                            )
                        )
                    )
                )
            )
        )
        return q, qp
    q = (math.log1p(r) - r) / (r * r)
    qp = (-1.0 / (1.0 + r) - 2.0 * q) / r
    return q, qp


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _nb_gamma_remainder_2(t, y):
    """J(t, y) = log Gamma(1/t + y) - log Gamma(1/t) + y log t, dJ/dt, and d^2J/dt^2 for 0 < t <= 0.125."""
    if y == 0.0:
        return 0.0, 0.0, 0.0
    r = y * t
    lr = math.log1p(r)
    q, qp = _nb_log1pmx_q_and_deriv(r)
    inv_1pr = 1.0 / (1.0 + r)
    y2 = y * y
    val = (y - 0.5) * lr + y2 * t * q
    d1 = -0.5 * y * inv_1pr - y2 * q
    d2 = 0.5 * y2 * inv_1pr * inv_1pr - y2 * y * qp
    t2 = t * t
    p_m = t
    p_m1 = 1.0
    p_m2 = 0.0
    for i in range(len(_BALANCE_STIRLING)):
        m = 2 * i + 1
        c = _BALANCE_STIRLING[i]
        em = math.expm1(-m * lr)
        em1 = math.expm1(-(m + 1) * lr)
        val += c * p_m * em
        d1 += m * c * p_m1 * em1
        term2 = -(m + 1) * y * p_m1 * (1.0 + em1) * inv_1pr
        if i > 0:
            term2 += (m - 1) * p_m2 * em1
        d2 += c * m * term2
        p_m2 = p_m
        p_m1 *= t2
        p_m *= t2
    return val, d1, d2


@kernel(overloads="f64[1]*4, f64*3", cache=True, parallel=True, nogil=True)
def _negative_binomial_values(W, lam, kap, lw, rate, shape, gamma_shape):
    result = np.empty(len(W))
    if shape >= 8.0:
        t = 1.0 / shape
        for i in prange(len(W)):
            x = W[i]
            mu = lam[i] + kap[i] * rate
            rm = mu * t
            lrm = math.log1p(rm)
            qm, _ = _nb_log1pmx_q_and_deriv(rm)
            j_val, _, _ = _nb_gamma_remainder_2(t, x)
            x_log_mu = 0.0 if x == 0.0 else x * math.log(mu)
            result[i] = x_log_mu - mu + j_val - x * lrm - mu * mu * t * qm - lw[i]
        return result
    for i in prange(len(W)):
        mu = lam[i] + kap[i] * rate
        result[i] = (
            math.lgamma(W[i] + shape)
            - gamma_shape
            - lw[i]
            + shape * math.log(shape / (shape + mu))
            + W[i] * math.log(mu / (shape + mu))
        )
    return result


@kernel(overloads="f64", cache=True, nogil=True)
def _digamma(x):
    out = 0.0
    while x < _POLYGAMMA_SHIFT:
        out -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    z = inv * inv
    return (
        out
        + math.log(x)
        - 0.5 * inv
        - z
        * (
            1 / 12
            - z
            * (
                1 / 120
                - z * (1 / 252 - z * (1 / 240 - z * (1 / 132 - z * (691 / 32760 - z * (1 / 12 - z * 3617 / 8160)))))
            )
        )
    )


@kernel(overloads="f64", cache=True, nogil=True)
def _trigamma(x):
    out = 0.0
    while x < _POLYGAMMA_SHIFT:
        out += 1.0 / (x * x)
        x += 1.0
    inv = 1.0 / x
    z = inv * inv
    return (
        out
        + inv
        + 0.5 * z
        + inv * z * (1 / 6 - z * (1 / 30 - z * (1 / 42 - z * (1 / 30 - z * (5 / 66 - z * (691 / 2730 - z * 7 / 6))))))
    )


@kernel(overloads="f64[1]*4, f64, f64", cache=True, parallel=True, nogil=True)
def _negative_binomial_terms(W, lam, kap, w, rate, k):
    """Weighted sums over fixed site chunks of log NegBin(W | mean lam + kap rate, shape k) (without log W!) and its
    first and second derivatives in (log rate, log k): rows of (value, gx, gy, hxx, hyy, hxy). The mean's derivative
    in log rate is g = kap rate (= the mean when lam = 0). Uses the exact cancellation-free Stirling remainder in
    t = 1 / k for k >= 8 so high-shape Newton steps remain accurate to machine precision."""
    n = len(W)
    out = np.zeros((_M_STEP_CHUNKS, 6))
    if k >= 8.0:
        t = 1.0 / k
        t2 = t * t
        for chunk in prange(_M_STEP_CHUNKS):
            s0 = s1 = s2 = s3 = s4 = s5 = 0.0
            for i in range(chunk * n // _M_STEP_CHUNKS, (chunk + 1) * n // _M_STEP_CHUNKS):
                wi = w[i]
                if wi == 0.0:
                    continue
                x = W[i]
                g = kap[i] * rate
                mu = lam[i] + g
                rm = mu * t
                inv_1pr = 1.0 / (1.0 + rm)
                lrm = math.log1p(rm)
                qm, qpm = _nb_log1pmx_q_and_deriv(rm)
                j0, j1, j2 = _nb_gamma_remainder_2(t, x)
                x_log_mu = 0.0 if x == 0.0 else x * math.log(mu)
                mu2 = mu * mu
                f0 = x_log_mu - mu + j0 - x * lrm - mu2 * t * qm
                df_dt = j1 - x * mu * inv_1pr + mu2 * (qm + inv_1pr)
                d2f_dt2 = j2 + x * mu2 * inv_1pr * inv_1pr + mu2 * mu * (qpm - inv_1pr * inv_1pr)
                d_mu = (x - mu) * inv_1pr / mu
                d2_mu = -x / mu2 + (x * t + 1.0) * t * inv_1pr * inv_1pr
                s0 += wi * f0
                s1 += wi * d_mu * g
                s2 += wi * (-t * df_dt)
                s3 += wi * (d2_mu * g * g + d_mu * g)
                s4 += wi * (t2 * d2f_dt2 + t * df_dt)
                s5 += wi * ((x - mu) * inv_1pr * inv_1pr * g * t)
            out[chunk, 0], out[chunk, 1], out[chunk, 2] = (s0, s1, s2)
            out[chunk, 3], out[chunk, 4], out[chunk, 5] = (s3, s4, s5)
        return out
    log_k, digamma_k, trigamma_k, lgamma_k = (math.log(k), _digamma(k), _trigamma(k), math.lgamma(k))
    for chunk in prange(_M_STEP_CHUNKS):
        s0 = s1 = s2 = s3 = s4 = s5 = 0.0
        for i in range(chunk * n // _M_STEP_CHUNKS, (chunk + 1) * n // _M_STEP_CHUNKS):
            if w[i] == 0.0:
                continue
            x, g = (W[i], kap[i] * rate)
            mu = lam[i] + g
            km = k + mu
            log_km = math.log(km)
            d_mu = x / mu - (x + k) / km
            d_k = _digamma(x + k) - digamma_k + log_k + 1.0 - log_km - (x + k) / km
            s0 += w[i] * (math.lgamma(x + k) - lgamma_k + k * (log_k - log_km) + x * (math.log(mu) - log_km))
            s1 += w[i] * d_mu * g
            s2 += w[i] * d_k * k
            s3 += w[i] * ((-x / (mu * mu) + (x + k) / (km * km)) * g * g + d_mu * g)
            s4 += w[i] * ((_trigamma(x + k) - trigamma_k + 1.0 / k - 1.0 / km - (mu - x) / (km * km)) * k * k + d_k * k)
            s5 += w[i] * (x - mu) / (km * km) * g * k
        out[chunk, 0], out[chunk, 1], out[chunk, 2] = (s0, s1, s2)
        out[chunk, 3], out[chunk, 4], out[chunk, 5] = (s3, s4, s5)
    return out


def _chunk_totals(rows):
    total = np.zeros(rows.shape[1])
    for row in rows:
        total += row
    return total


def _negative_binomial_objective(q, W, lam, kap, w):
    """Weighted artefact log likelihood of r3 at q = (log eps1, log k), its gradient and Hessian."""
    with bounded_team(_M_STEP_CHUNKS):
        terms = _negative_binomial_terms(W, lam, kap, w, math.exp(q[0]), math.exp(q[1]))
    total = _chunk_totals(terms)
    return (total[0], total[1:3], np.array([[total[3], total[5]], [total[5], total[4]]]))


def _newton_maximum(objective, start, lower, upper, scale):
    """Projected Newton ascent of ``objective`` in the box [lower, upper]. A coordinate at a bound whose gradient points
    outward is held (the Karush-Kuhn-Tucker condition there); the others take a Newton step where their Hessian is
    negative definite, else a scaled gradient step, halved until the objective does not decrease beyond rounding.

    Returns (q, status, gradient): status ``stationary`` (the certificate above), ``precision`` (the step tolerance
    is met but the gradient certificate is not), ``line_search`` (no ascent along the step) or ``iterations`` (the
    cap); gradient is the infinity norm of the free coordinates' gradient divided by ``scale`` (the artefact class's
    posterior weight) at q.
    """

    def projected_gradient(q, gradient):
        free = ~((q <= lower) & (gradient < 0) | (q >= upper) & (gradient > 0))
        return (free, float(np.abs(gradient[free]).max()) / scale if free.any() else 0.0)

    q = np.clip(np.asarray(start, float), lower, upper)
    value, gradient, hessian = objective(q)
    status = "iterations"
    for _ in range(_M_STEP_ITERATIONS + 1):
        free, projected = projected_gradient(q, gradient)
        step = np.zeros(len(q))
        newton = False
        if free.any():
            block = hessian[np.ix_(free, free)]
            eigs = np.linalg.eigvalsh(block)
            if eigs.max() < 0:
                step[free] = -np.linalg.solve(block, gradient[free])
                newton = True
            else:
                # Diagonally-scaled spectral modified Newton handles strongly anisotropic indefinite blocks
                # (e.g. convex high-shape log-k tails alongside stiff log-rate curvature) without crawling at 1/|H_00|.
                sc = np.sqrt(np.maximum(np.abs(np.diag(block)), 1e-8))
                scaled_h = block / np.outer(sc, sc)
                vals, vecs = np.linalg.eigh(scaled_h)
                neg_vals = np.where(vals < -1e-2, vals, -np.maximum(np.abs(vals), 1e-2))
                raw = -(vecs @ ((vecs.T @ (gradient[free] / sc)) / neg_vals)) / sc
                max_raw = float(np.max(np.abs(raw)))
                if max_raw > 2.0:
                    raw = raw * (2.0 / max_raw)
                step[free] = raw
        if not free.any() or projected <= _M_STEP_GRADIENT or (
            newton and np.all(np.abs(step) <= _M_STEP_STEP * np.maximum(1.0, np.abs(q)))
        ):
            status = "stationary" if projected <= _M_STEP_GRADIENT else "precision"
            break
        if _ == _M_STEP_ITERATIONS:
            break
        allowance = _M_STEP_ROUNDING * max(1.0, abs(value))
        alpha, accepted = (1.0, False)
        for _halving in range(ERROR_BACKTRACK_TRIALS):
            candidate = np.clip(q + alpha * step, lower, upper)
            candidate_value, candidate_gradient, candidate_hessian = objective(candidate)
            if not np.isfinite(candidate_value):
                alpha *= 0.5
                continue
            if candidate_value >= value - allowance or (
                newton
                and candidate_value >= value - _M_STEP_NOISE * max(1.0, abs(value))
                and (projected_gradient(candidate, candidate_gradient)[1] < projected)
            ):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            status = "line_search"
            break
        q, value, gradient, hessian = (candidate, candidate_value, candidate_gradient, candidate_hessian)
    return (q, status, projected)


def _tally(statuses, status, gradient):
    """Count an M-step's outcome; keep the largest returned gradient over all of the fit's M-steps, whatever their
    status."""
    statuses[status] = statuses.get(status, 0) + 1
    statuses["worst_gradient"] = max(statuses.get("worst_gradient", 0.0), gradient)


def _clean_rate(W, lam, kap, wc, start):
    """the clean core's rate e0 in [_CLEAN_RATE_BOUNDS] maximising
    sum wc (W log(lam + kap e) - kap e), concave in e (its gradient decreases). A boundary is returned when the
    gradient does not change sign inside; otherwise Newton steps from ``start`` (clipped into the bracket) keep a
    bracket of the root and fall back to bisection when a step leaves it. With lam = 0 the root is the closed form
    sum wc W / sum wc kap (clipped)."""
    low, high = _CLEAN_RATE_BOUNDS
    if not np.any(lam > 0.0):
        return float(np.clip((wc * W).sum() / (wc * kap).sum(), low, high))

    def gradient_and_curvature(e):
        mu = lam + kap * e
        return (float(np.sum(wc * (W * kap / mu - kap))), float(np.sum(wc * W * kap * kap / (mu * mu))))

    if gradient_and_curvature(low)[0] <= 0.0:
        return low
    if gradient_and_curvature(high)[0] >= 0.0:
        return high
    e = min(max(float(start), low), high)
    for _ in range(_MIXTURE_ITERATIONS):
        gradient, curvature = gradient_and_curvature(e)
        if gradient > 0.0:
            low = e
        else:
            high = e
        new = e + gradient / curvature if curvature > 0.0 else 0.5 * (low + high)
        if not low < new < high:
            new = 0.5 * (low + high)
        if abs(new - e) <= CLEAN_RATE_RELATIVE_STEP * e:
            return new
        e = new
    return e


def _error_mixture(W, lam, kap):
    """Clean: W ~ Poisson(lam + kap eps0). Artefact: W ~ NegBin(mean lam + kap eps1, shape k). Returns parameters
    and P(clean). lam and kap describe the clean-site expectation of W from _leakage_terms."""
    pi = ERROR_INITIAL_CLEAN_WEIGHT
    e0 = float(
        np.clip(np.median(np.maximum(W - lam, 0.0) / kap) / 2, ERROR_INITIAL_RATE_FLOOR, ERROR_INITIAL_RATE_CEILING)
    )
    e1 = ERROR_INITIAL_RATE_RATIO * e0
    k = 1.0
    lw = special.gammaln(W + 1)
    m_steps = {}

    def artefact(rate, shape):
        with bounded_team(max(1, len(W))):
            return _negative_binomial_values(W, lam, kap, lw, rate, shape, special.gammaln(shape))

    def posterior():
        return _posterior_clean(np.log(pi) + _log_poisson_pmf(W, lam + kap * e0, lw), np.log1p(-pi) + artefact(e1, k))

    wc = posterior()
    for _iteration in range(_MIXTURE_ITERATIONS):
        pi2 = float(np.clip(wc.mean(), ERROR_MIXTURE_WEIGHT_FLOOR, 1 - ERROR_MIXTURE_WEIGHT_FLOOR))
        e02 = _clean_rate(W, lam, kap, wc, e0)
        wa = 1 - wc
        if wa.sum() > ERROR_MIXTURE_WEIGHT_FLOOR:
            weight = float(wa.sum())
            q, status, gradient = _newton_maximum(
                lambda q, wa=wa: _negative_binomial_objective(q, W, lam, kap, wa),
                [np.log(e1), np.log(k)],
                _ERROR_LOWER,
                _ERROR_UPPER,
                weight,
            )
            _tally(m_steps, status, gradient)
            e12, k2 = (
                float(np.exp(q[0])),
                float(np.clip(np.exp(q[1]), ERROR_MIXTURE_SHAPE_FLOOR, ERROR_MIXTURE_SHAPE_CEILING)),
            )
        else:
            e12, k2 = (e1, k)
        pi, e0, e1, k = (pi2, e02, e12, k2)
        # Include the new negative-binomial shape in the actual site probabilities.
        previous, wc = wc, posterior()
        if np.max(np.abs(wc - previous), initial=0.0) < ERROR_MIXTURE_RELATIVE_STOP:
            break
    clean = float((wc * (lam + kap * e0)).sum())
    return (
        dict(
            pi_clean=pi,
            eps0=e0,
            eps1=e1,
            shape=k,
            iterations=_iteration + 1,
            m_steps=m_steps,
            heterozygote_leakage=float(lam.sum() / max(W.sum(), POSITIVE_WEIGHT_FLOOR)),
            clean_leakage=float((wc * lam).sum() / clean) if clean > 0 else 0.0,
        ),
        wc,
    )


@kernel(overloads="f64", cache=True, nogil=True)
def _balance_log1pmx_over_square(r):
    """(log(1 + r) - r) / r^2; near zero its Horner series through r^8."""
    if abs(r) < BALANCE_SERIES_RADIUS:
        return -0.5 + r * (
            1 / 3 + r * (-0.25 + r * (0.2 + r * (-1 / 6 + r * (1 / 7 + r * (-0.125 + r * (1 / 9 - r * 0.1))))))
        )
    return (math.log1p(r) - r) / (r * r)


@kernel(overloads="f64, f64", cache=True, nogil=True)
def _balance_gamma_ratio_remainder(t, y):
    """J(t, y) = log Gamma(1/t + y) - log Gamma(1/t) + y log t and dJ/dt; J(0, y) = 0 with the exact limiting
    derivative y (y - 1) / 2 (the binomial boundary)."""
    if t == 0.0:
        return (0.0, 0.5 * y * (y - 1.0))
    if t > 0.125:
        x = 1.0 / t
        value = math.lgamma(x + y) - math.lgamma(x) + y * math.log(t)
        derivative = (_digamma(x) - _digamma(x + y) + y * t) / (t * t)
        return (value, derivative)
    r = y * t
    lr = math.log1p(r)
    q = _balance_log1pmx_over_square(r)
    value = (y - 0.5) * lr + y * y * t * q
    derivative = -0.5 * y / (1.0 + r) - y * y * q
    power = t
    for i in range(len(_BALANCE_STIRLING)):
        k = 2 * i + 1
        coefficient = _BALANCE_STIRLING[i]
        value += coefficient * power * math.expm1(-k * lr)
        derivative += k * coefficient * (power / t) * math.expm1(-(k + 1) * lr)
        power *= t * t
    return (value, derivative)


@kernel(overloads="f64*4", cache=True, nogil=True)
def _balance_beta_kernel(a, h, m, t):
    """A component's log likelihood of (A, H) = (a, h) relative to Binomial(h, 1/2), and its derivatives in m and t."""
    b = h - a
    q = 1.0 - m
    ja, da = _balance_gamma_ratio_remainder(t / m, a)
    jb, db = _balance_gamma_ratio_remainder(t / q, b)
    jh, dh = _balance_gamma_ratio_remainder(t, h)
    value = a * math.log(2 * m) + b * math.log(2 * q) + ja + jb - jh
    dm = a / m - b / q - t * da / (m * m) + t * db / (q * q)
    dt = da / m + db / q - dh
    return (value, dm, dt)


@kernel(overloads="f64[1], f64[1], f64*5", cache=True, parallel=True, nogil=True)
def _balance_mixture_terms(a, h, pi, m0, t0, m1, t1):
    """Per site: the mixture log likelihood (relative to Binomial(h, 1/2)) and its derivatives in the five
    coordinates (logit pi, logit m0, log1p(t0 / scale), logit m1, log1p(t1 / scale))."""
    out = np.empty((len(a), 6), np.float64)
    lpi = math.log(pi)
    lq = math.log1p(-pi)
    for i in prange(len(a)):
        v0, d0, e0 = _balance_beta_kernel(a[i], h[i], m0, t0)
        v1, d1, e1 = _balance_beta_kernel(a[i], h[i], m1, t1)
        x = lpi + v0
        y = lq + v1
        z = max(x, y)
        u = math.exp(x - z)
        v = math.exp(y - z)
        den = u + v
        w = u / den
        out[i, 0] = z + math.log(den)
        out[i, 1] = w - pi
        out[i, 2] = w * d0 * m0 * (1 - m0)
        out[i, 3] = w * e0 * (_BALANCE_T_SCALE + t0)
        out[i, 4] = (1 - w) * d1 * m1 * (1 - m1)
        out[i, 5] = (1 - w) * e1 * (_BALANCE_T_SCALE + t1)
    return out


@kernel(overloads="f64[1], f64[1], f64*5", cache=True, parallel=True, nogil=True)
def _balance_posterior(a, h, pi, m0, t0, m1, t1):
    """Per site: the posterior probability of the first component."""
    out = np.empty(len(a))
    for i in prange(len(a)):
        v0, _, _ = _balance_beta_kernel(a[i], h[i], m0, t0)
        v1, _, _ = _balance_beta_kernel(a[i], h[i], m1, t1)
        difference = math.log1p(-pi) + v1 - math.log(pi) - v0
        out[i] = 1.0 / (1.0 + math.exp(min(max(difference, -700.0), 700.0)))
    return out


def _balance_encode(pi, m0, t0, m1, t1):
    return np.array(
        [
            math.log(pi / (1 - pi)),
            math.log(m0 / (1 - m0)),
            math.log1p(t0 / _BALANCE_T_SCALE),
            math.log(m1 / (1 - m1)),
            math.log1p(t1 / _BALANCE_T_SCALE),
        ]
    )


def _balance_decode(p):
    return (
        1 / (1 + math.exp(-p[0])),
        1 / (1 + math.exp(-p[1])),
        _BALANCE_T_SCALE * math.expm1(p[2]),
        1 / (1 + math.exp(-p[3])),
        _BALANCE_T_SCALE * math.expm1(p[4]),
    )


def _balance_objective(p, a, h):
    """Minus the mean per-site mixture log likelihood at coordinates p, and its gradient."""
    with bounded_team(max(1, len(a))):
        totals = _balance_mixture_terms(a, h, *_balance_decode(p)).sum(axis=0) / len(a)
    return (-totals[0], -totals[1:])


def _balance_projected_gradient(p, g):
    out = np.array(g, copy=True)
    for i, (low, high) in enumerate(_BALANCE_BOUNDS):
        if p[i] <= low and g[i] > 0 or (p[i] >= high and g[i] < 0):
            out[i] = 0.0
    return out


def _balance_polish(p, a, h):
    """At most eight positive-curvature Newton steps on the score (finite-difference Hessian of the analytic
    gradient), active bounds held, each step accepted only when it reduces the projected gradient. Near the optimum
    the objective's improvements, of order score^2, fall below floating-point resolution, so solving the score avoids
    a false stop on rounded likelihood changes."""
    p = np.array(p, copy=True)
    value, g = _balance_objective(p, a, h)
    iterations = 0
    smallest_eigenvalue = None
    for _ in range(BALANCE_POLISH_ITERATIONS):
        pg = _balance_projected_gradient(p, g)
        if np.max(np.abs(pg)) < BALANCE_POLISH_RELATIVE_STOP:
            break
        free = np.array(
            [
                i
                for i, (low, high) in enumerate(_BALANCE_BOUNDS)
                if not (p[i] <= low and g[i] >= 0 or (p[i] >= high and g[i] <= 0))
            ]
        )
        if not len(free):
            break
        hessian = np.empty((len(free), len(free)))
        for j, index in enumerate(free):
            step = BALANCE_POLISH_DIFFERENCE_STEP * max(1.0, abs(p[index]))
            low, high = _BALANCE_BOUNDS[index]
            left = p.copy()
            right = p.copy()
            left[index] = max(low, p[index] - step)
            right[index] = min(high, p[index] + step)
            hessian[:, j] = (_balance_objective(right, a, h)[1][free] - _balance_objective(left, a, h)[1][free]) / (
                right[index] - left[index]
            )
        hessian = (hessian + hessian.T) * 0.5
        eigenvalues = np.linalg.eigvalsh(hessian)
        smallest_eigenvalue = float(eigenvalues[0])
        if eigenvalues[0] <= 0:
            break
        delta = np.linalg.solve(hessian, -g[free])
        alpha = 1.0
        for j, index in enumerate(free):
            low, high = _BALANCE_BOUNDS[index]
            if delta[j] < 0:
                alpha = min(alpha, (low - p[index]) / delta[j])
            if delta[j] > 0:
                alpha = min(alpha, (high - p[index]) / delta[j])
        accepted = False
        for _backtrack in range(BALANCE_BACKTRACK_TRIALS):
            candidate = p.copy()
            candidate[free] += alpha * delta
            for index in free:
                candidate[index] = min(max(candidate[index], _BALANCE_BOUNDS[index][0]), _BALANCE_BOUNDS[index][1])
            candidate_value, candidate_g = _balance_objective(candidate, a, h)
            if np.linalg.norm(_balance_projected_gradient(candidate, candidate_g)) < np.linalg.norm(pg):
                p, value, g = (candidate, candidate_value, candidate_g)
                accepted = True
                iterations += 1
                break
            alpha *= 0.5
        if not accepted:
            break
    return (p, float(value), g, iterations, smallest_eigenvalue)


def _balance_fit(A, H):
    """The two-component fit from fixed starts. Each start's parameters (pi, m0, t0, m1, t1) are labelled by weight:
    the majority component first (pi >= 1/2; at exactly equal weights, the smaller (latent variance, mean, t) first).
    Returns the best start's record (the highest likelihood among certified starts, else among all; exact ties by the
    parameters, then the start), all starts' records, whether any start is certified, and each site's posterior of
    the first component in input order."""
    a = np.asarray(A, float)
    h = np.asarray(H, float)
    if len(a) == 0 or not np.all((h >= 1) & (a >= 0) & (a <= h)):
        raise ValueError("expected H >= 1 and 0 <= A <= H")
    order = np.lexsort((a, h))
    aa = np.ascontiguousarray(a[order])
    hh = np.ascontiguousarray(h[order])
    mean = float(aa.sum() / hh.sum())
    low, high = (1 / (1 + math.exp(BALANCE_START_LOGIT_BOUND)), 1 / (1 + math.exp(-BALANCE_START_LOGIT_BOUND)))
    starts = sorted(
        set(
            (
                (float(pi), float(np.clip(m0, low, high)), float(t0), float(np.clip(m1, low, high)), float(t1))
                for pi, m0, t0, m1, t1 in (
                    (pi, mean + offset0, t0, mean + offset1, t1) for pi, offset0, t0, offset1, t1 in BALANCE_STARTS
                )
            )
        )
    )
    results = []
    for start in starts:
        r = minimize(
            _balance_objective,
            _balance_encode(*start),
            args=(aa, hh),
            jac=True,
            method="L-BFGS-B",
            bounds=_BALANCE_BOUNDS,
            options=BALANCE_FIT_OPTIONS,
        )
        value, g = _balance_objective(r.x, aa, hh)
        projected = float(np.max(np.abs(_balance_projected_gradient(r.x, g))))
        retries = 0
        while projected > _BALANCE_GRADIENT and retries < BALANCE_RESTART_LIMIT:
            r = minimize(
                _balance_objective,
                r.x,
                args=(aa, hh),
                jac=True,
                method="L-BFGS-B",
                bounds=_BALANCE_BOUNDS,
                options=BALANCE_RESTART_OPTIONS,
            )
            value, g = _balance_objective(r.x, aa, hh)
            projected = float(np.max(np.abs(_balance_projected_gradient(r.x, g))))
            retries += 1
        polished, value, g, polish_iterations, curvature = _balance_polish(r.x, aa, hh)
        projected = float(np.max(np.abs(_balance_projected_gradient(polished, g))))
        pi, m0, t0, m1, t1 = _balance_decode(polished)
        if pi < 0.5 or (
            pi == 0.5 and (m0 * (1 - m0) * t0 / (1 + t0), m0, t0) > (m1 * (1 - m1) * t1 / (1 + t1), m1, t1)
        ):
            pi, m0, t0, m1, t1 = (1 - pi, m1, t1, m0, t0)
        results.append(
            dict(
                start=list(start),
                parameters=[pi, m0, t0, m1, t1],
                objective=float(value),
                projected_gradient=projected,
                converged=bool(projected <= _BALANCE_GRADIENT),
                optimizer_success=bool(r.success),
                message=str(r.message),
                iterations=int(r.nit),
                retries=retries,
                polish_iterations=polish_iterations,
                minimum_curvature=curvature,
            )
        )
    # Smooth soft-penalty start selection avoids jumping to a worse local optimum across projected_gradient == 1e-8 (D03-05).
    def _start_key(result):
        pg = float(result["projected_gradient"])
        pen = 0.0 if pg <= _BALANCE_GRADIENT else 1e-3 * (math.log10(pg / _BALANCE_GRADIENT) ** 2)
        return (result["objective"] + pen, tuple(result["parameters"]), tuple(result["start"]))

    certified = [result for result in results if result["converged"]]
    best = min(results, key=_start_key)
    with bounded_team(max(1, len(a))):
        posterior = _balance_posterior(a, h, *best["parameters"])
    return (best, results, bool(certified), posterior)


def _balance_mixture(A, H, separation):
    """r4's fit and smooth gate on its domain (expected heterozygote ALT reads A and depth H, H >= 1).

    Replaces binary cliffs across separation, unresolved class labelling, certification gradient, and pi == 0.5
    with smooth C^1 activation weights applied to the returned effective clean posterior (D03-05)."""
    best, starts, certified, clean = _balance_fit(A, H)
    pi, m0, t0, m1, t1 = best["parameters"]
    clean_sd = math.sqrt(m0 * (1 - m0) * t0 / (1 + t0))
    artefact_sd = math.sqrt(m1 * (1 - m1) * t1 / (1 + t1))
    binomial_sd = math.sqrt(m0 * (1 - m0) / float(np.median(H)))
    scale = max(clean_sd, binomial_sd)
    record = dict(
        model="two-beta-binomial",
        pi_clean=pi,
        h0=m0,
        clean_inverse_concentration=t0,
        clean_sd=clean_sd,
        artefact_mean=m1,
        artefact_inverse_concentration=t1,
        artefact_sd=artefact_sd,
        binomial_sd_at_median_reads=binomial_sd,
        separation_scale=scale,
        objective=best["objective"],
        projected_gradient=best["projected_gradient"],
        starts=starts,
    )
    for component, inverse in (("clean", t0), ("artefact", t1)):
        record[component + "_binomial"] = inverse == 0.0
        record[component + "_concentration"] = None if inverse == 0.0 else 1.0 / inverse
    safe_scale = max(scale, POSITIVE_WEIGHT_FLOOR)
    z_lab = (abs(m0 - 0.5) - abs(m1 - 0.5)) / safe_scale
    sep_ratio = max(artefact_sd, abs(m1 - m0)) / safe_scale
    pg = float(best["projected_gradient"])
    cert_w = _smoothstep((math.log10(_BALANCE_GRADIENT * 10.0) - math.log10(max(pg, 1e-30))) / 1.0)
    w_lab_ok = _smoothstep((separation - z_lab) / max(0.25 * separation, 1e-12))
    w_sep = _smoothstep((sep_ratio - separation) / max(0.25 * separation, 1e-12))
    w_maj = _smoothstep((pi - 0.5) / 0.05)
    w_r4 = w_sep * w_lab_ok * w_maj * cert_w
    eff_clean = 1.0 - w_r4 * (1.0 - clean)
    if z_lab >= separation:
        record.update(
            applied=False,
            reason=(
                "unresolved class labelling: the majority mean is farther from 1/2 than the minority mean "
                "by at least the minimum artefact separation times the scale"
            ),
        )
    elif cert_w > 0.0:
        record["applied"] = bool(w_r4 > 0.0)
    else:
        record.update(applied=False, reason="no start of the balance fit reached its stationarity certificate")
    return (record, eff_clean)


def _tile_sites(n_samples):
    """Bound dense working arrays by cells as well as sites (large cohorts use shorter tiles)."""
    return max(1, min(_MAXIMUM_TILE_SITES, _SITE_TILE_CELLS // max(1, n_samples)))


def _quality_flags(
    n_sites, n_samples, config, *, team, map_work=map, counts=None, reverse=False, alleles_reversed=False, w_cal=1.0
):
    """Evaluate site-filter rules with O(sites) summaries and direct int32 count scans."""
    L, S = (n_sites, n_samples)
    counts_c = np.ascontiguousarray(counts, dtype=np.int32)
    D = np.empty(L, dtype=np.float64)
    F, W, N, A, H, covered, LK, SL = _genotype_expectations_counts(
        counts_c,
        np.arange(S),
        config.classification_error,
        config.classification_heterozygote_alt,
        _SITE_EM_ITERATIONS,
        team=team,
        map_work=map_work,
        alleles_reversed=alleles_reversed,
        compute_leakage=True,
        total_depth=D,
    )
    parameters = dict(records=int(L), samples=int(S), snp=int(L))
    counter = ties.TieCounter()
    eff_core_level = float(config.core_posterior_level) * float(w_cal)
    core = _peak_core(D, config.histogram_smoothing_bins, integer=True, reverse=reverse)
    counter.note("ev.depth.mode", inside_tie=core["tied_mode"])
    lo, hi = _bounds(core, eff_core_level)
    r1 = (D < lo) | (D > hi)
    parameters["depth"] = dict(_core_record(core), low=lo, high=hi, poisson_sd=float(np.sqrt(core["mode"])))
    reference = np.require(~r1, dtype=np.bool_, requirements=("C", "W"))
    ref_count = int(reference.sum())
    with bounded_team(max(1, S)):
        depth_sum = _reference_depth_sum(counts_c, reference)
    mean_depth = np.require(depth_sum / ref_count if ref_count > 0 else np.full(S, np.nan), dtype=np.float64, requirements=("C", "W"))
    mean_sum = float(mean_depth.sum())
    if S <= 1 or not (mean_sum > 0.0 and np.isfinite(mean_sum)):
        X = np.full(L, np.nan, dtype=np.float64)
    else:
        with bounded_team(max(1, (L + 1023) // 1024)):
            X = _site_dispersion_index(counts_c, D, mean_depth, mean_sum, float(DEPTH_MEAN_FLOOR))
    dispersed = reference & (X > 0)
    if dispersed.any():
        core = _peak_core(np.log(X[dispersed]), config.histogram_smoothing_bins, reverse=reverse)
        counter.note("ev.heterogeneity.mode", inside_tie=core["tied_mode"])
        _, high = _bounds(core, eff_core_level)
        r2 = X > np.exp(high)
        parameters["heterogeneity"] = dict(
            mode=float(np.exp(core["mode"])),
            sd_log_left=core["sd_left"],
            sd_log_right=core["sd_right"],
            high=float(np.exp(high)),
            core_weight=core["core_weight"],
        )
    else:
        r2 = np.zeros(L, bool)
        parameters["heterogeneity"] = dict(applied=False, reason="no reference site with depth heterogeneity")
    base = ~r1 & ~r2
    separation = config.minimum_artefact_separation
    m3 = base & (N >= 1) & (SL > _LEAKAGE_SLOPE_FLOOR * N)
    r3 = np.zeros(L, bool)
    r4 = np.zeros(L, bool)
    if m3.any():
        error, clean = _error_mixture(W[m3], LK[m3], SL[m3])
        ratio = error["eps1"] / max(error["eps0"], POSITIVE_WEIGHT_FLOOR)
        error["applied"] = bool(error["eps1"] >= separation * error["eps0"])
        # Smooth separation ramp across [separation, 1.25 * separation] + exposure ramps (D03-04, D03-21).
        w_sep = _smoothstep((ratio - separation) / max(0.25 * separation, 1e-12))
        if w_sep > 0.0 and w_cal > 0.0:
            w_n = _smoothstep_arr(N[m3] - 1.0)
            w_sl = _smoothstep_arr((SL[m3] / N[m3] - _LEAKAGE_SLOPE_FLOOR) / (9.0 * _LEAKAGE_SLOPE_FLOOR))
            eff_clean = 1.0 - (float(w_cal) * w_sep * w_n * w_sl) * (1.0 - clean)
            r3[np.where(m3)[0][eff_clean < config.clean_posterior_level]] = True
    else:
        error = dict(
            applied=False,
            reason="no site with expected homozygote reads >= 1 and a leakage slope above 1e-9 of them",
        )
    m4 = base & ~r3 & (H >= 1)
    if m4.any():
        balance, clean = _balance_mixture(A[m4], H[m4], separation)
        if balance["applied"] and w_cal > 0.0:
            w_h = _smoothstep_arr(H[m4] - 1.0)
            eff_clean = 1.0 - (float(w_cal) * w_h) * (1.0 - clean)
            r4[np.where(m4)[0][eff_clean < config.clean_posterior_level]] = True
    else:
        balance = dict(
            applied=False,
            reason="no site with expected heterozygote reads >= 1",
            h0=float(config.classification_heterozygote_alt),
            h0_source="classification balance",
        )
    parameters["error"] = error
    parameters["balance"] = balance
    parameters["tie_events"] = {
        row.kind: dict(decisions=row.decisions, inside_tie=row.inside_tie, wide=row.wide, boundary=row.boundary)
        for row in counter.record().entries
    }
    r5 = covered * (1 - F.max(1)) < (float(config.minimum_expected_carriers) * float(w_cal))
    return (dict(r1=r1, r2=r2, r3=r3, r4=r4, r5=r5), parameters)


def _reflect_balance_parameters(start):
    weight, clean, clean_dispersion, artefact, artefact_dispersion = start
    return (weight, 1.0 - clean, clean_dispersion, 1.0 - artefact, artefact_dispersion)


def _fitted_quality(values, *, reflect_balance=False) -> SiteQualityFit:
    """Bind the transient fitted dictionaries to typed boundary records."""
    error = dict(values["error"])
    if "m_steps" in error:
        error["m_steps"] = ErrorMSteps(**error["m_steps"])
    balance = dict(values["balance"])
    starts = tuple(
        BalanceStart(**{**row, "start": tuple(row["start"]), "parameters": tuple(row["parameters"])})
        for row in balance.get("starts", ())
    )
    if reflect_balance:
        balance["h0"] = 1.0 - balance["h0"]
        if balance.get("artefact_mean") is not None:
            balance["artefact_mean"] = 1.0 - balance["artefact_mean"]
        starts = tuple(
            replace(
                row,
                start=_reflect_balance_parameters(row.start),
                parameters=_reflect_balance_parameters(row.parameters),
            )
            for row in starts
        )
    balance["starts"] = starts
    return SiteQualityFit(
        records=values["records"],
        samples=values["samples"],
        snp=values["snp"],
        depth=DepthCore(**values["depth"]),
        heterogeneity=HeterogeneityCore(**values["heterogeneity"]),
        error=ErrorMixture(**error),
        balance=BalanceMixture(**balance),
        tie_events=ties.TieCounts(
            tuple(ties.TieCount(kind, **counts) for kind, counts in values["tie_events"].items())
        ),
    )


def _sharing(counts, positions, passing, contig) -> ReadSharing:
    """Fit the published curve and its QC working tail on the final r1–r4 evidence axis."""
    counts_c = np.ascontiguousarray(counts, dtype=np.int32)
    positions = np.asarray(positions, dtype=np.int64)
    if passing is not None and not passing.all():
        keep_indices = np.require(np.flatnonzero(passing), dtype=np.int64, requirements=("C", "W"))
        with bounded_team(max(1, counts_c.shape[0])):
            depth, overflow = _passing_depths(counts_c, keep_indices)
        if overflow.any():
            depth = np.ascontiguousarray(counts_c[:, keep_indices, :].sum(axis=2, dtype=np.int64))
        positions = positions[keep_indices]
    else:
        with bounded_team(max(1, counts_c.shape[0])):
            depth, overflow = _all_depths(counts_c)
        if overflow.any():
            depth = np.ascontiguousarray(counts_c.sum(axis=2, dtype=np.int64))
    return apply_tail(read_sharing(depth, positions, contig), depth, positions)


def filter_sites(
    positions,
    counts,
    config: SiteQualityParameters,
    sample_config: SampleQualityParameters,
    *,
    team: ThreadSource,
    map_work=map,
    reverse: bool = False,
    contig: str = "",
    search_alleles_reversed: bool = False,
) -> tuple[SiteQualityDecision, SampleQualityDecision | None, ReadSharing]:
    """Decide the site filter (and, with it, the contamination QC) on one contig's SNPs; with them the contig's
    read-sharing curve, measured on the r1-r4-passing SNPs that the sample QC reads (all SNPs when the filter does not
    apply): artefact sites (collapsed repeats, depth outliers) carry depth covariance that is not read sharing.

    positions int64[L], counts int32[N, L, 2] of the analysed samples. With an enabled
    ``sample_config``, the per-sample QC is decided on this contig's r1-r4-passing SNPs with r4's
    clean heterozygote balance (its interval when r4 records an unresolved fit) and r3's clean error rate, and r5
    counts carriers among unflagged samples only.
    """
    n_sites = len(positions)
    if not config.enabled:
        return SiteQualityDecision(
            enabled=False, applied=False, reason="site filter off", kept=np.ones(n_sites, bool)
        ), None, _sharing(counts, positions, None, contig)
    if n_sites < config.minimum_calibration_sites:
        return SiteQualityDecision(
            enabled=True,
            applied=False,
            kept=np.ones(n_sites, bool),
            reason=f"fewer than {config.minimum_calibration_sites} biallelic SNPs",
        ), None, _sharing(counts, positions, None, contig)
    # Smooth C^1 calibration ramp across [minimum_calibration_sites, 1.2 * minimum_calibration_sites] eliminates
    # the all-at-once 999 -> 1000 whole-contig cliff while staying exact 1.0 for >= 1200 SNPs (D03-03).
    w_cal = _smoothstep(
        (n_sites - (config.minimum_calibration_sites - 1)) / max(0.2 * config.minimum_calibration_sites, 1.0)
    )
    # Fit the r3/r4 inputs and sample QC in one coding so the same physical read totals,
    # mixture starts and arithmetic order determine flags, ties and reported carriers after a swap.
    # Keep ``counts`` C-contiguous for the Numba kernels (read index 0 vs 1 via alleles_reversed).
    if search_alleles_reversed:
        config = replace(config, classification_heterozygote_alt=1.0 - config.classification_heterozygote_alt)
    flags, parameters = _quality_flags(
        n_sites,
        counts.shape[0],
        config,
        team=team,
        map_work=map_work,
        counts=counts,
        reverse=reverse,
        alleles_reversed=search_alleles_reversed,
        w_cal=w_cal,
    )
    samples = None
    passing = ~np.any([flags[rule] for rule in QUALITY_RULES], axis=0)
    sharing = _sharing(counts, positions, passing, contig)
    if sample_config.enabled:
        interval, why = sample_quality.balance_support(
            parameters["balance"],
            artefact_separation=config.minimum_artefact_separation,
        )
        qc_counts = counts[..., ::-1] if search_alleles_reversed else counts
        samples = sample_quality.assess_counts(
            qc_counts,
            positions,
            passing,
            parameters["balance"]["h0"],
            parameters["error"].get("eps0", config.classification_error),
            sample_config,
            balance_interval=interval,
            balance_reason=why,
            read_sharing=sharing,
            chunk_sites=_tile_sites(counts.shape[0]),
            reverse=reverse,
        )
        if w_cal < 1.0 and samples.applied and samples.significance_threshold is not None:
            att_lrt = samples.lrt * float(w_cal)
            att_flag = np.isfinite(att_lrt) & (att_lrt >= samples.significance_threshold)
            samples = replace(samples, lrt=att_lrt, flagged=att_flag)
        # Smooth sample-contamination weighting for r5 recount eliminates the hard cliff at lrt == threshold (D03-01).
        p_contam = (
            sample_quality.contamination_posterior(samples.lrt, samples.significance_threshold)
            if samples.applied and samples.significance_threshold is not None
            else np.zeros(counts.shape[0], dtype=np.float64)
        )
        w_clean = 1.0 - p_contam
        if np.any(w_clean < 1.0):
            eff_min_carriers = float(config.minimum_expected_carriers) * float(w_cal)
            if np.all((w_clean == 0.0) | (w_clean == 1.0)):
                F, _, _, _, _, covered, _, _ = _genotype_expectations_counts(
                    counts,
                    np.flatnonzero(w_clean > 0.0),
                    config.classification_error,
                    config.classification_heterozygote_alt,
                    _SITE_EM_ITERATIONS,
                    team=team,
                    map_work=map_work,
                    alleles_reversed=search_alleles_reversed,
                    compute_leakage=False,
                )
                flags["r5"] = covered * (1 - F.max(1)) < eff_min_carriers
            else:
                expected_carriers = _weighted_r5_expected_carriers(
                    counts,
                    w_clean,
                    config.classification_error,
                    config.classification_heterozygote_alt,
                    _SITE_EM_ITERATIONS,
                    alleles_reversed=search_alleles_reversed,
                )
                flags["r5"] = expected_carriers < eff_min_carriers
    if search_alleles_reversed and samples is not None:
        samples = sample_quality.reflect_alt_balance(samples)
    applied = RULES if config.drop_uninformative_sites else QUALITY_RULES
    remove = np.zeros(n_sites, bool)
    for rule in applied:
        remove |= flags[rule]
    only = {
        rule: int((flags[rule] & ~np.any([flags[other] for other in applied if other != rule], axis=0)).sum())
        for rule in applied
    }
    bits = np.zeros(n_sites, np.uint8)
    for rule in RULES:
        bits |= flags[rule].astype(np.uint8) << int(rule[1:])
    return SiteQualityDecision(
        enabled=True,
        applied=True,
        reason=None,
        kept=~remove,
        rule_bits=bits,
        applied_rules=tuple(applied),
        flagged={rule: int(flags[rule].sum()) for rule in RULES},
        removed_only_by=only,
        parameters=_fitted_quality(parameters, reflect_balance=search_alleles_reversed),
        r5_excluded_samples=0 if samples is None else int(np.count_nonzero(w_clean == 0.0)),
    ), samples, sharing


__all__ = ["SiteQualityDecision", "filter_sites"]
