"""Fits of the nested read models on training histograms (folds 0 and 1).

Candidates, from simplest (the order is the tie rule of the selection):

* ``binomial``: one shared binomial model, error e and heterozygote ALT fraction q, fitted by
  EM from several ordered starts (per-sample genotype mixtures are nuisances);
* ``sample_binomial``: per-sample logit-error and logit-balance effects pooled by an
  empirical-Bayes normal measurement-error approximation (diagonal Laplace: each sample's
  uncertainty from the observed profile Hessian of its own likelihood; hyperparameters from
  training data only), binomial genotype kernels;
* ``sample_joint``: those effects and their cohort means refitted jointly with one shared
  heterozygote concentration kappa (beta-binomial heterozygotes, binomial homozygotes).
  The between-sample variances remain fixed at the pooled estimates.

Genotype mixtures are fitting nuisances only: they are never returned as genotype priors.
The joint fit reports its bounded L-BFGS-B status without a Newton polish. Pooled sample
fits report their own polish status. Shared-binomial starts must pass refinement before the
endpoint-equivalence and training-likelihood policy is applied. Homozygotes are
binomial in every candidate; only heterozygotes have an overdispersion parameter.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any, cast

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import expit, logit

from haplotype_reconstruction.contracts.evidence import (
    FixedFitDetails,
    JointFitDetails,
    PooledFitDetails,
    ReadModelFit,
    SharedDistance,
    SharedFitDetails,
    SharedFitDiagnostics,
    SharedStart,
    StationaryStart,
)

from haplotype_reconstruction.core.kernels import bounded_team

from .emission import (
    em_statistics,
    samples_objective_parallel,
    samples_objective_serial,
    samples_objective_sym_parallel,
    samples_objective_sym_serial,
    shared_binomial_hessian_sym,
    shared_binomial_objective_sym,
)
from .parameters import (
    EM_DECREASE_PER_OBSERVATION,
    HYPERFIT_VARIANCE_CEILING_FACTOR,
    POLISH_BACKTRACK_TRIALS,
    POLISH_STAGNATION_RATIO,
    POSITIVE_WEIGHT_FLOOR,
    PROFILE_BRACKET_GROWTH,
    PROFILE_BRACKET_INITIAL_WIDTH,
    PROFILE_BRACKET_TRIALS,
    PROFILE_ROOT_EPS_FACTOR,
    PROFILE_ROOT_ITERATIONS,
    PROFILE_ROOT_XTOL,
    ReadModelParameters,
)
from .parameters import (
    FIT_BALANCE_LOGIT_BOUNDS as _BALANCE_LOGIT_BOUNDS,
)
from .parameters import (
    FIT_EM_START_BAND_PER_OBSERVATION as _EM_START_BAND_PER_OBSERVATION,
)
from .parameters import (
    FIT_ERROR_LOGIT_BOUNDS as _ERROR_LOGIT_BOUNDS,
)
from .parameters import (
    FIT_HESSIAN_EIGENVALUE_FLOOR as _HESSIAN_EIGENVALUE_FLOOR,
)
from .parameters import (
    FIT_HESSIAN_STEP as _HESSIAN_STEP,
)
from .parameters import (
    FIT_HYPERFIT_MINIMUM_SAMPLES as _HYPERFIT_MINIMUM_SAMPLES,
)
from .parameters import (
    FIT_JOINT_FIT_OPTIONS as _JOINT_FIT_OPTIONS,
)
from .parameters import (
    FIT_LIKELIHOOD_TIE_NATS as _LIKELIHOOD_TIE_NATS,
)
from .parameters import (
    FIT_LOG_CONCENTRATION_BOUNDS as _LOG_CONCENTRATION_BOUNDS,
)
from .parameters import (
    FIT_MIXING_BOUNDS as _MIXING_BOUNDS,
)
from .parameters import (
    FIT_POLISH_CURVATURE_FLOOR as _POLISH_CURVATURE_FLOOR,
)
from .parameters import (
    FIT_POLISH_DECREASE as _POLISH_DECREASE,
)
from .parameters import (
    FIT_POLISH_ITERATIONS as _POLISH_ITERATIONS,
)
from .parameters import (
    FIT_POLISH_STAGNATION as _POLISH_STAGNATION,
)
from .parameters import (
    FIT_POLISH_STEP as _POLISH_STEP,
)
from .parameters import (
    FIT_POLISH_TOLERANCE as _POLISH_TOLERANCE,
)
from .parameters import (
    FIT_SAMPLE_FIT_OPTIONS as _SAMPLE_FIT_OPTIONS,
)

# Model names in candidate order (simplest first).
BINOMIAL = "binomial"
SAMPLE_BINOMIAL = "sample_binomial"
SAMPLE_JOINT = "sample_joint"

# Newton polish uses central differences of the analytic gradient and backtracking to locate stationary fits
# independently of the L-BFGS-B path. Flat directions stop when small steps cease shrinking; the numerical
# bounds, stopping scales and likelihood tie rules are described with their constants in
# read_model/parameters.py.


def fixed_model(error: float, n_samples: int) -> ReadModelFit:
    """The fallback model: binomial, error ``error`` and heterozygote ALT fraction 1/2 for all."""
    return ReadModelFit(
        name="fixed",
        error_logit=np.full(n_samples, logit(error)),
        balance_logit=np.zeros(n_samples),
        log_concentration=None,
        mixing=np.zeros((n_samples, 2)),
        success=True,
        details=FixedFitDetails(error=float(error)),
    )


# ---------------------------------------------------------------------------------------------
# Objective of the sample models (normalised negative log likelihood and its gradient)
# ---------------------------------------------------------------------------------------------


def _softplus(x):
    """Overflow-safe log(1 + exp(x))."""
    arr = np.asarray(x, dtype=np.float64)
    return np.where(arr >= 0.0, arr + np.log1p(np.exp(-arr)), np.log1p(np.exp(arr)))


def _sym_to_mixing(u_het, u_skew):
    """Convert symmetric (u_het, u_skew) -> ALT/ALT-referenced (m0, m1)."""
    return np.asarray(u_skew, dtype=np.float64), np.asarray(u_het, dtype=np.float64) + _softplus(u_skew)


def _mixing_to_sym(m0, m1):
    """Convert ALT/ALT-referenced (m0, m1) -> REF/ALT-symmetric (u_het, u_skew)."""
    return np.asarray(m1, dtype=np.float64) - _softplus(m0), np.asarray(m0, dtype=np.float64)


def _mixture_to_sym(mixture):
    """Convert genotype probabilities (N, 3) -> REF/ALT-symmetric (u_het, u_skew) (N, 2)."""
    probs = np.maximum(np.asarray(mixture, dtype=np.float64), POSITIVE_WEIGHT_FLOOR)
    hom_mass = np.maximum(probs[:, 0] + probs[:, 2], POSITIVE_WEIGHT_FLOOR)
    u_het = np.log(probs[:, 1]) - np.log(hom_mass)
    u_skew = np.log(probs[:, 0]) - np.log(probs[:, 2])
    return np.column_stack((u_het, u_skew))


def _sym_vector_to_mixing_vector(vector_sym: np.ndarray) -> np.ndarray:
    """Convert shared vector [e_logit, b_logit, u_het_0, u_skew_0, ...] -> [e_logit, b_logit, m0_0, m1_0, ...]."""
    out = np.asarray(vector_sym, dtype=np.float64).copy()
    if len(out) > 2:
        u = out[2:].reshape(-1, 2)
        m0, m1 = _sym_to_mixing(u[:, 0], u[:, 1])
        out[2:] = np.column_stack((m0, m1)).ravel()
    return out


def _objective(local, het_inverse, hist, depth, alt, mean, variance):
    """(-sum of sample values / scale, -gradients / scale); gradients (n, 5) as sample_objective."""
    local_c = _writable_contiguous(local, np.float64)
    hist_a = (
        hist
        if isinstance(hist, np.ndarray)
        and hist.dtype == np.float64
        and (hist.flags.c_contiguous or hist.flags.f_contiguous)
        and hist.flags.writeable
        else np.array(hist, dtype=np.float64, order="C", copy=True)
    )
    depth_c = _writable_contiguous(depth, np.int64)
    alt_c = _writable_contiguous(alt, np.int64)
    mean_c = _writable_contiguous(mean, np.float64)
    var_c = _writable_contiguous(variance, np.float64)
    kernel = samples_objective_serial if len(hist_a) == 1 else samples_objective_parallel
    values, gradients = kernel(local_c, het_inverse, hist_a, depth_c, alt_c, mean_c, var_c)
    scale = max(1.0, float(hist_a.sum()))
    return -float(values.sum()) / scale, -gradients / scale


def _writable_contiguous(arr, dtype) -> np.ndarray:
    """Return a writeable C-contiguous ndarray of ``dtype``, copying only when needed."""
    out = np.ascontiguousarray(arr, dtype=dtype)
    return out if out.flags.writeable else np.array(out, dtype=dtype, order="C", copy=True)


def _objective_sym(local_sym, het_inverse, hist, depth, alt, mean, variance):
    """(-sum of sample values / scale, -gradients / scale) in symmetric (e, b, u_het, u_skew) coordinates."""
    local_c = _writable_contiguous(local_sym, np.float64)
    hist_a = (
        hist
        if isinstance(hist, np.ndarray)
        and hist.dtype == np.float64
        and (hist.flags.c_contiguous or hist.flags.f_contiguous)
        and hist.flags.writeable
        else np.array(hist, dtype=np.float64, order="C", copy=True)
    )
    depth_c = _writable_contiguous(depth, np.int64)
    alt_c = _writable_contiguous(alt, np.int64)
    mean_c = _writable_contiguous(mean, np.float64)
    var_c = _writable_contiguous(variance, np.float64)
    kernel = samples_objective_sym_serial if len(hist_a) == 1 else samples_objective_sym_parallel
    values, gradients = kernel(local_c, float(het_inverse), hist_a, depth_c, alt_c, mean_c, var_c)
    scale = max(1.0, float(hist_a.sum()))
    return -float(values.sum()) / scale, -gradients / scale


def joint_objective(vector, hist, depth, alt, mean, variance):
    """Per-sample (logit e, logit balance, mixing 0, mixing 1) and one shared log kappa."""
    local = vector[:-1].reshape(len(hist), 4)
    value, gradients = _objective(local, np.exp(-vector[-1]), hist, depth, alt, mean, variance)
    return value, np.r_[gradients[:, :4].ravel(), gradients[:, 4].sum()]


def log_predictive(fit: ReadModelFit, depth, alt) -> np.ndarray:
    """float64[N, C]: each sample's log predictive likelihood of the cells (depth[c], alt[c]), depth >= 1, under a
    fit (its training mixture nuisances, no prior): the per-cell terms that ``score`` sums."""
    from .emission import prefix

    depth, alt = np.asarray(depth, np.int64), np.asarray(alt, np.int64)
    error, heterozygote = fit.error_and_heterozygote()
    inverse = fit.heterozygote_inverse_concentration
    deepest = int(depth.max()) if len(depth) else 0
    reference = depth - alt
    out = np.empty((fit.n_samples, len(depth)))
    for sample in range(fit.n_samples):
        hom, het = prefix(error[sample], 0.0, deepest), prefix(heterozygote[sample], inverse, deepest)
        m0, m1 = fit.mixing[sample]
        if isinstance(fit.details, SharedFitDetails):
            if fit.details.boundary == "heterozygote":
                out[sample] = het[0, alt] + het[1, reference] - het[2, depth]
                continue
            if fit.details.boundary == "homozygote":
                m1 = -np.inf
        normaliser = np.logaddexp(np.logaddexp(m0, m1), 0.0)
        l0 = hom[0, alt] + hom[1, reference] - hom[2, depth] + m0 - normaliser
        l1 = het[0, alt] + het[1, reference] - het[2, depth] + m1 - normaliser
        l2 = hom[0, reference] + hom[1, alt] - hom[2, depth] - normaliser
        out[sample] = np.logaddexp(np.logaddexp(l0, l1), l2)
    return out


# Newton polish locates stationary fits independently of the initial optimizer path.


def _held(x, gradient, lower, upper):
    """Coordinates that do not move: fixed (lower == upper) or at a bound with the gradient pushing outward."""
    span = np.maximum(0.0, upper - lower)
    lo_tol = np.minimum(1e-12 * np.maximum(1.0, np.abs(lower)), 0.25 * span)
    hi_tol = np.minimum(1e-12 * np.maximum(1.0, np.abs(upper)), 0.25 * span)
    return (lower == upper) | ((x <= lower + lo_tol) & (gradient > 0)) | ((x >= upper - hi_tol) & (gradient < 0))


def _polish_step(evaluate, x, f, gradient, step, free, lower, upper):
    """Apply a Newton step on the ``free`` coordinates (clipped to the bounds); rejects non-descent directions
    (predicted <= 0) and uphill steps (halving up to POLISH_BACKTRACK_TRIALS times). Returns (x, f, gradient, moved)
    or None when no acceptable step exists."""
    predicted = -0.5 * float(gradient[free] @ step)
    if not (np.isfinite(predicted) and predicted > 0.0):
        return None
    allowance = _POLISH_DECREASE * max(1.0, abs(f))
    alpha = 1.0
    for _ in range(POLISH_BACKTRACK_TRIALS):
        candidate = x.copy()
        candidate[free] = np.clip(x[free] + alpha * step, lower[free], upper[free])
        value, slope = evaluate(candidate)
        if not np.isfinite(value):
            alpha /= 2.0
            continue
        if value <= f or (predicted <= allowance and value <= f + allowance):
            moved = float(np.max(np.abs(candidate - x) / np.maximum(1.0, np.abs(x)), initial=0.0))
            return candidate, value, slope, moved
        alpha /= 2.0
    return None


def _polish(evaluate, x, lower, upper):
    """Newton polish of a small fit: minimise evaluate(x) -> (f, gradient) from ``x`` (near the optimum), holding
    fixed and bound-active coordinates. Returns (x, iterations, converged); a Hessian that is not positive definite
    or a failed step keeps the last point (converged False)."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    x = np.clip(np.asarray(x, float).copy(), lower, upper)
    f, gradient = evaluate(x)
    previous = np.inf
    for iteration in range(1, _POLISH_ITERATIONS + 1):
        free = np.flatnonzero(~_held(x, gradient, lower, upper))
        if not len(free):
            return x, iteration - 1, True
        hessian = np.empty((len(free), len(free)))
        for column, j in enumerate(free):
            h = _POLISH_STEP * max(1.0, abs(x[j]))
            up, down = x.copy(), x.copy()
            up[j] += h
            down[j] -= h
            hessian[:, column] = (evaluate(up)[1][free] - evaluate(down)[1][free]) / (2.0 * h)
        hessian = (hessian + hessian.T) / 2.0
        try:
            factor = cho_factor(hessian)
        except (LinAlgError, ValueError):
            # A coordinate without curvature (e.g. the balance of a sample with no heterozygote mass) does not move
            # the objective: hold it and polish the others.
            diagonal = np.diag(hessian)
            kept = diagonal > _POLISH_CURVATURE_FLOOR * max(float(diagonal.max(initial=0.0)), 0.0)
            if kept.all() or not kept.any():
                return x, iteration - 1, False
            free, hessian = free[kept], hessian[np.ix_(kept, kept)]
            try:
                factor = cho_factor(hessian)
            except (LinAlgError, ValueError):
                return x, iteration - 1, False
        if not np.any(gradient[free]):
            return x, iteration - 1, True
        step = -cho_solve(factor, gradient[free])
        if not np.any(step):
            return x, iteration - 1, True
        result = _polish_step(evaluate, x, f, gradient, step, free, lower, upper)
        if result is None:
            return x, iteration - 1, False
        x, f, gradient, moved = result
        if moved <= _POLISH_TOLERANCE or (moved <= _POLISH_STAGNATION and moved > previous / POLISH_STAGNATION_RATIO):
            return x, iteration, True
        previous = moved
    return x, _POLISH_ITERATIONS, False


# ---------------------------------------------------------------------------------------------
# Shared binomial model (EM + L-BFGS-B refinement)
# ---------------------------------------------------------------------------------------------

# Relative shared-logit agreement scale distinguishing the same optimum from competing local modes
# after standard L-BFGS-B convergence (nuisance mixture logits are not compared because flat
# missing-genotype ridges do not affect downstream likelihoods).
_SHARED_ENDPOINT_TOLERANCE = 1e-2
_SHARED_FIT_OPTIONS = dict(maxiter=1200, ftol=1e-12, gtol=1e-8, maxcor=20)


def _em_decode_sym(theta: np.ndarray, n: int):
    """Decode REF/ALT-symmetric coordinates (logit e, logit bal, u_het, u_skew) -> (error, het, mixture[N, 3])."""
    e = float(expit(theta[0]))
    bal = float(expit(theta[1]))
    het = e * (1.0 - bal) + (1.0 - e) * bal
    u = theta[2:].reshape(n, 2)
    p1 = expit(u[:, 0])
    phom = expit(-u[:, 0])
    p0 = phom * expit(u[:, 1])
    p2 = phom * expit(-u[:, 1])
    mix = np.column_stack((p0, p1, p2))
    return e, het, mix


def _em_encode_sym(error: float, heterozygote: float, mixture: np.ndarray) -> np.ndarray:
    """Encode (error, heterozygote, mixture) into REF/ALT-symmetric coordinates."""
    bal = (heterozygote - error) / (1.0 - 2.0 * error)
    u_sym = _mixture_to_sym(mixture)
    return np.r_[float(logit(error)), float(logit(bal)), u_sym.ravel()]


def _em(hist, depth, alt, initial, config: ReadModelParameters, *, handoff: bool = True):
    """Monotone-safeguarded SQUAREM for P(ALT count | depth, sample) with ordered components e < q < 1 - e.

    Uses REF/ALT-symmetric logit coordinates so SQUAREM step lengths are exactly swap-invariant, and verifies
    strict log-likelihood monotonicity before accepting any extrapolated iterate (falling back to plain EM
    otherwise). When ``handoff=True`` (used by ``fit_shared``), hands off to quadratic arrowhead Newton
    refinement once EM enters the slow linear-crawl regime after its initial rapid descent.
    """
    hist_c = _writable_contiguous(hist, np.float64)
    depth_c = _writable_contiguous(depth, np.int64)
    alt_c = _writable_contiguous(alt, np.int64)
    n = len(hist_c)
    error, heterozygote = float(initial[0]), float(initial[1])
    mixture = np.full((n, 3), 1 / 3.0)
    sample_weight = hist_c.sum(axis=1)
    scale = max(1.0, float(sample_weight.sum()))
    tol = config.em_tolerance_per_observation * scale
    handoff_tol = 1e-4 * scale
    dec_tol = EM_DECREASE_PER_OBSERVATION * scale
    old = -np.inf
    last_gain = None
    value = -np.inf
    max_iters = int(config.em_maximum_iterations)
    used_iters = 0

    def _m_step(mass, moments):
        mix_n = np.divide(
            mass, sample_weight[:, None], out=np.full_like(mass, 1 / 3.0), where=sample_weight[:, None] > 0
        )
        totals = moments.sum(axis=0)
        het_n = float(totals[2] / totals[3]) if totals[3] > POSITIVE_WEIGHT_FLOOR else 0.5
        err_n = (
            float(totals[0] / totals[1])
            if totals[1] > POSITIVE_WEIGHT_FLOOR
            else min(float(config.fixed_error), 0.5 * min(het_n, 1.0 - het_n))
        )
        if not (0.0 < err_n < het_n < 1.0 - err_n < 1.0):
            raise ValueError("EM left the ordered-component domain")
        return err_n, het_n, mix_n

    # Track cached (values, mass, moments) when SQUAREM pre-evaluates the accepted point.
    cached = None
    while used_iters < max_iters:
        # Step 1: plain EM from current state (x0 -> x1).
        if cached is not None:
            values, mass, moments = cached
            cached = None
        else:
            values, mass, moments = em_statistics(hist_c, depth_c, alt_c, error, heterozygote, mixture)
        value = float(values.sum())
        if not np.isfinite(value) or value < old - dec_tol:
            raise RuntimeError("read-model EM likelihood decreased or became non-finite")
        if used_iters > 0:
            last_gain = value - old
            if last_gain <= tol or (handoff and used_iters >= 24 and last_gain <= handoff_tol):
                used_iters += 1
                break
        old = value
        e0, h0, mix0 = error, heterozygote, mixture
        error, heterozygote, mixture = _m_step(mass, moments)
        used_iters += 1
        if used_iters >= max_iters:
            break

        # Step 2: second plain EM step (x1 -> x2) to form SQUAREM secant direction.
        values2, mass2, moments2 = em_statistics(hist_c, depth_c, alt_c, error, heterozygote, mixture)
        value2 = float(values2.sum())
        if not np.isfinite(value2) or value2 < old - dec_tol:
            raise RuntimeError("read-model EM likelihood decreased or became non-finite")
        last_gain = value2 - old
        value = value2
        if last_gain <= tol or (handoff and used_iters >= 24 and last_gain <= handoff_tol):
            used_iters += 1
            break
        old = value2
        e1, h1, mix1 = error, heterozygote, mixture
        e2, h2, mix2 = _m_step(mass2, moments2)
        used_iters += 1
        error, heterozygote, mixture = e2, h2, mix2
        if used_iters >= max_iters:
            break

        # Safeguarded SQUAREM step in symmetric logit coordinates with backtracking halving.
        x0 = _em_encode_sym(e0, h0, mix0)
        x1 = _em_encode_sym(e1, h1, mix1)
        x2 = _em_encode_sym(e2, h2, mix2)
        r = x1 - x0
        v = (x2 - x1) - r
        r2 = float(np.dot(r, r))
        v2 = float(np.dot(v, v))
        if v2 > 1e-30 and r2 > 0.0:
            alpha = -min(50.0, max(1.0, float(np.sqrt(r2 / v2))))
            for _bt in range(3):
                if alpha >= -1.0:
                    break
                x_try = np.clip(x0 - 2.0 * alpha * r + (alpha * alpha) * v, -30.0, 30.0)
                e_try, h_try, mix_try = _em_decode_sym(x_try, n)
                if 0.0 < e_try < h_try < 1.0 - e_try < 1.0:
                    val_try_arr, mass_try, mom_try = em_statistics(hist_c, depth_c, alt_c, e_try, h_try, mix_try)
                    val_try = float(val_try_arr.sum())
                    if np.isfinite(val_try) and val_try >= value2 - dec_tol:
                        try:
                            e_next, h_next, mix_next = _m_step(mass_try, mom_try)
                        except ValueError:
                            pass
                        else:
                            val_st_arr, mass_st, mom_st = em_statistics(
                                hist_c, depth_c, alt_c, e_next, h_next, mix_next
                            )
                            val_st = float(val_st_arr.sum())
                            if np.isfinite(val_st) and val_st > value2:
                                error, heterozygote, mixture = e_next, h_next, mix_next
                                cached = (val_st_arr, mass_st, mom_st)
                                break
                alpha = 0.5 * (alpha - 1.0)
    return dict(
        error=error,
        heterozygote_alt=heterozygote,
        mixture=mixture,
        log_likelihood=value,
        iterations=used_iters,
        last_gain=last_gain,
    )


def shared_objective(vector, hist, depth, alt):
    """Shared binomial error/balance and per-sample nuisance mixture logits."""
    local = np.empty((len(hist), 4))
    local[:, :2] = vector[:2]
    local[:, 2:] = vector[2:].reshape(len(hist), 2)
    value, gradients = _objective(local, 0.0, hist, depth, alt, np.zeros(2), np.zeros(2))
    return value, np.r_[gradients[:, :2].sum(axis=0), gradients[:, 2:4].ravel()]


def _shared_objective_sym(vector_sym, hist, depth, alt):
    """Shared binomial error/balance and per-sample symmetric (u_het, u_skew) logits."""
    vec_c = _writable_contiguous(vector_sym, np.float64)
    hist_a = (
        hist
        if isinstance(hist, np.ndarray)
        and hist.dtype == np.float64
        and (hist.flags.c_contiguous or hist.flags.f_contiguous)
        and hist.flags.writeable
        else np.array(hist, dtype=np.float64, order="C", copy=True)
    )
    depth_c = _writable_contiguous(depth, np.int64)
    alt_c = _writable_contiguous(alt, np.int64)
    with bounded_team(len(hist_a)):
        values, g_shared, g_mix = shared_binomial_objective_sym(vec_c, hist_a, depth_c, alt_c)
    scale = max(1.0, float(hist_a.sum()))
    return -float(values.sum()) / scale, -np.r_[g_shared.sum(axis=0), g_mix.ravel()] / scale


def _shared_em_sym_vector(endpoint):
    error, heterozygote = endpoint["error"], endpoint["heterozygote_alt"]
    u_sym = _mixture_to_sym(endpoint["mixture"])
    return np.r_[
        logit(error),
        logit((heterozygote - error) / (1 - 2 * error)),
        u_sym.ravel(),
    ]


def _shared_em_vector(endpoint):
    return _sym_vector_to_mixing_vector(_shared_em_sym_vector(endpoint))


def _shared_hessian_sym(vector_sym, hist, depth, alt):
    """Minimisation objective, gradient and arrowhead Hessian blocks in symmetric coordinates."""
    vec_c = _writable_contiguous(vector_sym, np.float64)
    hist_a = (
        hist
        if isinstance(hist, np.ndarray)
        and hist.dtype == np.float64
        and (hist.flags.c_contiguous or hist.flags.f_contiguous)
        and hist.flags.writeable
        else np.array(hist, dtype=np.float64, order="C", copy=True)
    )
    depth_c = _writable_contiguous(depth, np.int64)
    alt_c = _writable_contiguous(alt, np.int64)
    with bounded_team(len(hist_a)):
        values, g_shared, g_mix, h_tt, h_ts, h_ss = shared_binomial_hessian_sym(vec_c, hist_a, depth_c, alt_c)
    inv_scale = -1.0 / max(1.0, float(hist_a.sum()))
    return (
        float(values.sum()) * inv_scale,
        g_shared.sum(axis=0) * inv_scale,
        g_mix * inv_scale,
        h_tt.sum(axis=0) * inv_scale,
        h_ts * inv_scale,
        h_ss * inv_scale,
    )


def _solve_arrowhead_step(g_t, g_s, h_tt, h_ts, h_ss, free_t, free_s, lam):
    """Exact O(N) damped active-set Schur-complement Newton step for 2 shared + N x 2 sample blocks."""
    n = len(g_s)
    # Mask held coordinates of each sample's 2x2 block (exact REF/ALT symmetry preserved).
    f0 = free_s[:, 0]
    f1 = free_s[:, 1]
    a = np.where(f0, h_ss[:, 0, 0], 1.0)
    b = np.where(f1, h_ss[:, 1, 1], 1.0)
    c = np.where(f0 & f1, h_ss[:, 0, 1], 0.0)
    tr = a + b
    diff = a - b
    lam_min = 0.5 * (tr - np.sqrt(diff * diff + 4.0 * c * c))
    shift = np.maximum(0.0, -lam_min) + lam
    a_d = np.where(f0, a + shift, 1.0)
    b_d = np.where(f1, b + shift, 1.0)
    inv_det = 1.0 / np.maximum(a_d * b_d - c * c, 1e-300)
    ai00 = b_d * inv_det
    ai11 = a_d * inv_det
    ai01 = -c * inv_det

    gs0 = np.where(f0, g_s[:, 0], 0.0)
    gs1 = np.where(f1, g_s[:, 1], 0.0)
    # H_ts with held sample columns zeroed: shape (N, 2, 2).
    m00 = np.where(f0, h_ts[:, 0, 0], 0.0)
    m01 = np.where(f1, h_ts[:, 0, 1], 0.0)
    m10 = np.where(f0, h_ts[:, 1, 0], 0.0)
    m11 = np.where(f1, h_ts[:, 1, 1], 0.0)

    # K = H_ts @ A^{-1}, shape (N, 2, 2).
    k00 = m00 * ai00 + m01 * ai01
    k01 = m00 * ai01 + m01 * ai11
    k10 = m10 * ai00 + m11 * ai01
    k11 = m10 * ai01 + m11 * ai11

    # Schur complement S = H_tt - sum_s K_s H_ts_s^T, rhs_t = -g_t + sum_s K_s g_s.
    s00 = float(h_tt[0, 0]) - float(np.sum(k00 * m00 + k01 * m01))
    s01 = float(h_tt[0, 1]) - float(np.sum(k00 * m10 + k01 * m11))
    s11 = float(h_tt[1, 1]) - float(np.sum(k10 * m10 + k11 * m11))
    rt0 = -float(g_t[0]) + float(np.sum(k00 * gs0 + k01 * gs1))
    rt1 = -float(g_t[1]) + float(np.sum(k10 * gs0 + k11 * gs1))

    if not free_t[0]:
        s00, s01, rt0 = 1.0, 0.0, 0.0
    if not free_t[1]:
        s11, s01, rt1 = 1.0, 0.0, 0.0
    t_min = 0.5 * ((s00 + s11) - np.hypot(s00 - s11, 2.0 * s01))
    t_shift = max(0.0, -float(t_min)) + lam
    if free_t[0]:
        s00 += t_shift
    if free_t[1]:
        s11 += t_shift
    det_s = s00 * s11 - s01 * s01
    if not (np.isfinite(det_s) and det_s > 0.0):
        return None
    dt0 = (s11 * rt0 - s01 * rt1) / det_s if free_t[0] else 0.0
    dt1 = (s00 * rt1 - s01 * rt0) / det_s if free_t[1] else 0.0

    # Back-substitute: d_s = -A^{-1} (g_s + H_ts^T d_t).
    rs0 = gs0 + m00 * dt0 + m10 * dt1
    rs1 = gs1 + m01 * dt0 + m11 * dt1
    ds0 = np.where(f0, -(ai00 * rs0 + ai01 * rs1), 0.0)
    ds1 = np.where(f1, -(ai01 * rs0 + ai11 * rs1), 0.0)
    step = np.empty(2 + 2 * n, dtype=np.float64)
    step[0] = dt0
    step[1] = dt1
    step[2::2] = ds0
    step[3::2] = ds1
    return step


def _refine_shared(vector_sym, hist, depth, alt):
    """Refine a shared-binomial EM endpoint in symmetric (u_het, u_skew) box coordinates.

    Runs an O(N) REF/ALT-symmetric damped arrowhead Schur-complement Newton phase when the EM endpoint is
    not yet stationary (eliminating 1000-iteration L-BFGS-B stalls on flat/singular mixture ridges such as
    all-heterozygote cohorts), followed by L-BFGS-B KKT polish to the standard tolerance.
    """
    n = len(hist)
    bounds = [_ERROR_LOGIT_BOUNDS, _BALANCE_LOGIT_BOUNDS] + [_MIXING_BOUNDS] * (2 * n)
    lower, upper = np.asarray(bounds, float).T
    start = np.clip(np.asarray(vector_sym, float), lower, upper)
    init_value, init_grad = _shared_objective_sym(start, hist, depth, alt)
    x = start
    cur_val = init_value
    newton_it = 0
    pg_init = float(np.max(np.abs(x - np.clip(x - init_grad, lower, upper)), initial=0.0))
    if np.isfinite(cur_val) and pg_init > _SHARED_FIT_OPTIONS["gtol"] and n > 0:
        lam = 1e-6
        val, g_t, g_s, h_tt, h_ts, h_ss = _shared_hessian_sym(x, hist, depth, alt)
        if np.isfinite(val):
            for _ in range(80):
                grad = np.r_[g_t, g_s.ravel()]
                pg = float(np.max(np.abs(x - np.clip(x - grad, lower, upper)), initial=0.0))
                if pg <= 1e-10:
                    break
                held = _held(x, grad, lower, upper)
                free_t = ~held[:2]
                free_s = (~held[2:]).reshape(n, 2)
                if not (free_t.any() or free_s.any()):
                    break
                accepted = False
                for _retry in range(7):
                    step = _solve_arrowhead_step(g_t, g_s, h_tt, h_ts, h_ss, free_t, free_s, lam)
                    if step is None or not np.all(np.isfinite(step)):
                        lam = min(1e6, lam * 10.0)
                        continue
                    s_inf = float(np.max(np.abs(step)))
                    if s_inf <= 1e-14:
                        break
                    if s_inf > 8.0:
                        step = step * (8.0 / s_inf)
                    alpha = 1.0
                    for _bt in range(6):
                        cand = np.clip(x + alpha * step, lower, upper)
                        if np.array_equal(cand, x):
                            alpha *= 0.5
                            continue
                        c_val, _ = _shared_objective_sym(cand, hist, depth, alt)
                        if np.isfinite(c_val) and c_val < cur_val:
                            x = cand
                            gain = cur_val - c_val
                            cur_val = c_val
                            newton_it += 1
                            lam = max(1e-12, lam * 0.25)
                            accepted = True
                            break
                        alpha *= 0.5
                    if accepted:
                        break
                    lam = min(1e6, lam * 10.0)
                if not accepted:
                    break
                if gain <= 1e-14 * max(1.0, abs(cur_val)):
                    break
                val, g_t, g_s, h_tt, h_ts, h_ss = _shared_hessian_sym(x, hist, depth, alt)
                if not np.isfinite(val):
                    break

    opt = minimize(
        _shared_objective_sym,
        x,
        args=(hist, depth, alt),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=_SHARED_FIT_OPTIONS,
    )
    point = start
    best_val = init_value
    if np.isfinite(cur_val) and cur_val < best_val:
        point = x
        best_val = cur_val
    opt_val = float(opt.fun) if np.isfinite(opt.fun) else np.inf
    if opt_val <= best_val and np.isfinite(opt_val):
        point = np.clip(np.asarray(opt.x, float), lower, upper)
        best_val = opt_val
    converged = bool(opt.success)
    termination = "lbfgsb" if converged else str(opt.message)
    return point, int(newton_it + opt.nit), converged, termination


def _fit_pure_het_shared(hist, depth, alt, config: ReadModelParameters):
    """Exact 1-component heterozygote-only boundary fit (p0 = p2 = 0, p1 = 1) with error anchored to fixed_error."""
    w_d = float((hist * depth[None, :]).sum())
    w_a = float((hist * alt[None, :]).sum())
    if w_d <= 0.0:
        return -np.inf, 0.5, None
    q_het = float(np.clip(w_a / w_d, 1e-12, 1.0 - 1e-12))
    e_lo, e_hi = float(expit(_ERROR_LOGIT_BOUNDS[0])), float(expit(_ERROR_LOGIT_BOUNDS[1]))
    e_anchor = float(np.clip(min(float(config.fixed_error), 0.5 * min(q_het, 1.0 - q_het)), e_lo, e_hi))
    bal = float(np.clip((q_het - e_anchor) / max(1.0 - 2.0 * e_anchor, 1e-12), 1e-12, 1.0 - 1e-12))
    e_logit = float(np.clip(logit(e_anchor), *_ERROR_LOGIT_BOUNDS))
    b_logit = float(np.clip(logit(bal), *_BALANCE_LOGIT_BOUNDS))
    n = len(hist)
    u = np.column_stack((np.full(n, np.inf, dtype=np.float64), np.zeros(n, dtype=np.float64)))
    vec_sym = np.r_[e_logit, b_logit, u.ravel()]
    val, _ = _shared_objective_sym(vec_sym, hist, depth, alt)
    ll = -val * max(1.0, float(hist.sum()))
    return ll, q_het, vec_sym


def _fit_pure_hom_shared(hist, depth, alt, config: ReadModelParameters):
    """Exact REF/ALT-symmetric 2-component pure-homozygote fit (p1 = 0, balance_logit = 0)."""
    n = len(hist)
    sw = hist.sum(axis=1)
    if float(sw.sum()) <= 0.0:
        return -np.inf, 0.5, None
    ref = depth - alt
    e_lo, e_hi = float(expit(_ERROR_LOGIT_BOUNDS[0])), float(expit(_ERROR_LOGIT_BOUNDS[1]))
    e = float(np.clip(config.fixed_error, e_lo, min(0.25, e_hi)))
    p0 = np.full(n, 0.5, dtype=np.float64)
    for _ in range(400):
        le = float(np.log(e))
        l1e = float(np.log1p(-e))
        l0 = alt[None, :] * le + ref[None, :] * l1e + np.log(np.maximum(p0, POSITIVE_WEIGHT_FLOOR))[:, None]
        l2 = ref[None, :] * le + alt[None, :] * l1e + np.log(np.maximum(1.0 - p0, POSITIVE_WEIGHT_FLOOR))[:, None]
        hi = np.maximum(l0, l2)
        z = hi + np.log(np.exp(l0 - hi) + np.exp(l2 - hi))
        r0 = hist * np.exp(l0 - z)
        r2 = hist * np.exp(l2 - z)
        p0 = np.divide(r0.sum(axis=1), sw, out=np.full(n, 0.5), where=sw > 0)
        num = float((r0 * alt[None, :] + r2 * ref[None, :]).sum())
        den = float(((r0 + r2) * depth[None, :]).sum())
        e_new = float(np.clip(num / max(den, POSITIVE_WEIGHT_FLOOR), e_lo, e_hi))
        if abs(e_new - e) <= 1e-12:
            e = e_new
            break
        e = e_new
    u_skew_init = np.where(
        sw > 0,
        np.log(np.maximum(p0, POSITIVE_WEIGHT_FLOOR)) - np.log(np.maximum(1.0 - p0, POSITIVE_WEIGHT_FLOOR)),
        0.0,
    )
    u_skew_init = np.clip(u_skew_init, *_MIXING_BOUNDS)
    bounds = [_ERROR_LOGIT_BOUNDS] + [_MIXING_BOUNDS] * n
    start = np.r_[float(np.clip(logit(e), *_ERROR_LOGIT_BOUNDS)), u_skew_init]

    def hom_obj(x):
        local = np.empty((n, 4), dtype=np.float64)
        local[:, 0] = x[0]
        local[:, 1] = 0.0
        local[:, 2] = -np.inf
        local[:, 3] = x[1:]
        val, grad = _objective_sym(local, 0.0, hist, depth, alt, np.zeros(2), np.zeros(2))
        return val, np.r_[grad[:, 0].sum(), grad[:, 3]]

    init_val, _ = hom_obj(start)
    opt = minimize(hom_obj, start, jac=True, method="L-BFGS-B", bounds=bounds, options=_SHARED_FIT_OPTIONS)
    lo, hi = np.asarray(bounds, float).T
    pt = np.clip(np.asarray(opt.x, float), lo, hi)
    if not np.isfinite(opt.fun) or opt.fun > init_val:
        pt = start
    u = np.column_stack((np.full(n, -np.inf, dtype=np.float64), pt[1:]))
    vec_sym = np.r_[pt[0], 0.0, u.ravel()]
    val, _ = _shared_objective_sym(vec_sym, hist, depth, alt)
    ll = -val * max(1.0, float(hist.sum()))
    return ll, float(expit(pt[0])), vec_sym


def _shared_diagnostics(record):
    """Retain start and failure diagnostics for the scientific fallback decision."""
    if record is None:
        return None
    starts = []
    for row in record["starts"]:
        values = dict(row)
        for name in ("initial", "em_vector", "vector"):
            if name in values:
                values[name] = tuple(values[name])
        starts.append(SharedStart(**values))
    successful = tuple(record.get("successful_start_indices", ()))
    winner = record.get("best_successful_start")
    return SharedFitDiagnostics(
        starts=tuple(starts),
        pairwise_distances=tuple(
            SharedDistance(successful[r["first"]], successful[r["second"]], r["shared"], r["nuisance"])
            for r in record["pairwise_distances"]
        ),
        reason=record.get("reason"),
        successful_start_indices=successful,
        best_successful_start=None if winner is None else successful[winner],
        likelihood_tie_nats=record.get("likelihood_tie_nats"),
    )


class SharedStationarityError(RuntimeError):
    """No resolved shared fit; calibration records diagnostics and uses the fixed model."""

    def __init__(self, reason, diagnostics):
        super().__init__(reason)
        self.diagnostics = _shared_diagnostics(diagnostics)


def _select_boundary_fit(hist, depth, alt, config: ReadModelParameters):
    """Evaluate exact nested single-class boundary fits (pure-hom and pure-het) and choose by exact log-likelihood."""
    options: list[tuple[float, np.ndarray, str]] = []
    ll_hom, e_hom, vec_hom_sym = _fit_pure_hom_shared(hist, depth, alt, config)
    if vec_hom_sym is not None and e_hom < 0.25:
        options.append((ll_hom, vec_hom_sym, "shared-binomial pure-homozygote fit"))
    ll_het, q_het, vec_het_sym = _fit_pure_het_shared(hist, depth, alt, config)
    if vec_het_sym is not None and 0.25 <= q_het <= 0.75:
        options.append((ll_het, vec_het_sym, "shared-binomial pure-heterozygote fit (error anchored to fixed_error)"))
    if not options:
        return None
    return max(options, key=lambda item: item[0])


def _boundary_read_model_fit(
    boundary_ll: float,
    boundary_sym: np.ndarray,
    boundary_msg: str,
    *,
    n: int,
    undo: np.ndarray,
    candidates: list[dict[str, Any]],
    failed: list[str],
    start_records: list[dict[str, Any]],
) -> ReadModelFit:
    """Wrap an exact single-class boundary fit in a ``ReadModelFit`` with start diagnostics."""
    # Score the exact boundary. Only the downstream interior optimiser needs finite starts.
    boundary = "heterozygote" if boundary_sym[2] > 0 else "homozygote"
    start = boundary_sym.copy()
    start[2::2] = np.clip(start[2::2], *_MIXING_BOUNDS)
    vector = _sym_vector_to_mixing_vector(start)
    diagnostics = [
        dict(
            train_log_likelihood=c["log_likelihood"],
            em_iterations=c["endpoint"]["iterations"],
            polish_iterations=c["polish_steps"],
            polish_converged=c["polish_converged"],
            polish_termination=c["polish_termination"],
            gradient_max=c["gradient_max"],
        )
        for c in candidates
    ]
    return ReadModelFit(
        name=BINOMIAL,
        error_logit=np.full(n, vector[0]),
        balance_logit=np.full(n, vector[1]),
        log_concentration=None,
        mixing=vector[2:].reshape(n, 2)[undo].copy(),
        success=True,
        details=SharedFitDetails(
            fit_diagnostics=_shared_diagnostics(
                dict(
                    starts=start_records,
                    pairwise_distances=[],
                    successful_start_indices=[i for i, row in enumerate(start_records) if "failure" not in row],
                    best_successful_start=None,
                    likelihood_tie_nats=_LIKELIHOOD_TIE_NATS,
                    reason=None,
                )
            ),
            message=boundary_msg,
            boundary=boundary,
            iterations=0,
            failed_starts=tuple(failed),
            train_log_likelihood=boundary_ll,
            starts_in_band=max(1, len(candidates)),
            stationary_relative_distance=0.0,
            stationary_shared_relative_distance=0.0,
            stationary_nuisance_relative_distance=0.0,
            stationary_shared_resolution=_SHARED_ENDPOINT_TOLERANCE,
            stationary_nuisance_resolution=_SHARED_ENDPOINT_TOLERANCE,
            stationary_representative="nested_boundary",
            stationary_sample_order="training_histogram_content",
            stationary_starts=tuple(StationaryStart(**row) for row in diagnostics),
        ),
    )


def _combine_shared_optima(
    candidates: list[dict[str, Any]],
    vectors_sym: np.ndarray,
    distinct: np.ndarray,
) -> tuple[np.ndarray, float, int, bool]:
    """Deduplicate indistinguishable converged optima and apply unconditional Boltzmann BMA (M6 / D03-07).

    Clusters starts with ``not distinct[i, j]`` around the highest-LL canonical representative (eliminating
    duplicate-start multiplicity bias), then Boltzmann-averages across distinct representatives without a
    discontinuous ``if unresolved:`` cutoff at ``_LIKELIHOOD_TIE_NATS``.
    """
    ranked = sorted(
        range(len(candidates)),
        key=lambda i: (
            -float(candidates[i]["log_likelihood"]),
            float(candidates[i]["vector_sym"][0]),
            abs(float(candidates[i]["vector_sym"][1])),
            tuple(float(v) for v in candidates[i]["vector_sym"][2::2]),
            tuple(abs(float(v)) for v in candidates[i]["vector_sym"][3::2]),
            tuple(float(v) for v in candidates[i]["vector_sym"]),
        ),
    )
    best_index = ranked[0]
    best = candidates[best_index]
    unresolved = bool(distinct.any()) and not all(
        float(best["log_likelihood"]) - float(candidate["log_likelihood"]) > _LIKELIHOOD_TIE_NATS
        for i, candidate in enumerate(candidates)
        if distinct[best_index, i]
    )
    # Greedy leader deduplication in descending-LL canonical order: every pair of kept reps satisfies distinct[r1, r2].
    reps: list[int] = []
    for i in ranked:
        if all(bool(distinct[i, r]) for r in reps):
            reps.append(i)
    if len(reps) == 1:
        return best["vector_sym"].copy(), float(best["log_likelihood"]), best_index, unresolved
    rep_lls = np.array([float(candidates[r]["log_likelihood"]) for r in reps], dtype=np.float64)
    shifted = rep_lls - float(rep_lls.max())
    bma_w = np.exp(np.clip(shifted, -700.0, 0.0))
    bma_w /= float(bma_w.sum())
    best_vec_sym = np.tensordot(bma_w, vectors_sym[reps], axes=(0, 0))
    best_ll = float(bma_w @ rep_lls)
    return best_vec_sym, best_ll, best_index, unresolved


def fit_shared(hist, depth, alt, config: ReadModelParameters) -> ReadModelFit:
    """Polish starts, combine distinct optima and shrink weak fits toward a nested model.

    The best likelihood and a reproducible symmetric key pick each representative.
    A failed polish excludes that start. Only the absence of both an interior and
    an eligible boundary fit requires the caller's fallback.
    """
    # Fix only the floating-point evaluation order, using training data content.
    # Equal histogram rows contribute identical terms; no sample label or incoming row position chooses a numerical endpoint.
    order = np.asarray(sorted(range(len(hist)), key=lambda i: hist[i].tobytes()), dtype=np.int64)
    undo = np.argsort(order)
    hist = _writable_contiguous(hist[order], np.float64)
    depth = _writable_contiguous(depth, np.int64)
    alt = _writable_contiguous(alt, np.int64)
    candidates, failed, start_records = [], [], []
    for initial in config.em_starts:
        start: dict[str, Any] = dict(initial=list(initial))
        start_records.append(start)
        try:
            endpoint = _em(hist, depth, alt, initial, config)
        except (ValueError, RuntimeError) as error:
            failed.append(str(error))
            start.update(failure=str(error), phase="em")
            continue
        try:
            initial_sym = _shared_em_sym_vector(endpoint)
            initial_vector = _sym_vector_to_mixing_vector(initial_sym)
            start.update(em_vector=initial_vector.tolist(), em_log_likelihood=endpoint["log_likelihood"])
            vector_sym, steps, converged, termination = _refine_shared(initial_sym, hist, depth, alt)
            value, gradient = _shared_objective_sym(vector_sym, hist, depth, alt)
            vector = _sym_vector_to_mixing_vector(vector_sym)
        except (ValueError, RuntimeError, LinAlgError) as error:
            failed.append(str(error))
            start.update(failure=str(error), phase="polish", em_iterations=endpoint["iterations"])
            continue
        candidate = dict(
            vector=vector,
            vector_sym=vector_sym,
            endpoint=endpoint,
            polish_steps=steps,
            polish_converged=converged,
            polish_termination=termination,
            gradient_max=float(np.max(np.abs(gradient), initial=0.0)),
            log_likelihood=-value * max(1.0, float(hist.sum())),
        )
        start.update(
            vector=vector.tolist(),
            train_log_likelihood=candidate["log_likelihood"],
            em_iterations=endpoint["iterations"],
            polish_iterations=steps,
            polish_converged=converged,
            polish_termination=termination,
        )
        if not converged:
            reason = f"Shared-binomial L-BFGS-B refinement did not converge: {termination}"
            failed.append(reason)
            start.update(failure=reason, phase="polish")
            continue
        candidates.append(candidate)

    n = len(hist)
    total_obs = float(hist.sum())
    active_cells = hist.sum(axis=0) > 0
    max_depth = int(depth[active_cells].max()) if active_cells.any() else 0
    can_boundary = total_obs > 0.0 and max_depth >= 2

    if not candidates:
        if can_boundary:
            boundary = _select_boundary_fit(hist, depth, alt, config)
            if boundary is not None:
                return _boundary_read_model_fit(
                    *boundary,
                    n=n,
                    undo=undo,
                    candidates=candidates,
                    failed=failed,
                    start_records=start_records,
                )
        reason = f"No shared-binomial EM fit converged: {failed}"
        raise SharedStationarityError(
            reason, dict(reason="no_shared_start_converged", starts=start_records, pairwise_distances=[])
        )
    vectors = np.asarray([c["vector"] for c in candidates])
    vectors_sym = np.asarray([c["vector_sym"] for c in candidates])
    sample_weights = hist.sum(axis=1)
    total_weight = max(1.0, float(sample_weights.sum()))
    het_shares = np.array(
        [float((sample_weights * expit(v_sym[2:].reshape(n, 2)[:, 0])).sum() / total_weight) for v_sym in vectors_sym],
        dtype=np.float64,
    )
    hom_shares = 1.0 - het_shares
    # Distinguish genuinely competing shared-model optima using error_logit relative distance
    # and physical heterozygote ALT probability q = e + (1 - 2e) * expit(balance_logit), gating
    # each coordinate on non-negligible posterior mass for its identifying genotype class.
    shared_distance = nuisance_distance = 0.0
    distances = []
    distinct = np.zeros((len(vectors), len(vectors)), dtype=bool)
    e_probs = expit(vectors[:, 0])
    q_probs = e_probs + (1.0 - 2.0 * e_probs) * expit(vectors[:, 1])
    for i in range(len(vectors)):
        for j in range(i):
            scale = np.maximum(1.0, np.maximum(np.abs(vectors_sym[i]), np.abs(vectors_sym[j])))
            difference = np.abs(vectors_sym[i] - vectors_sym[j]) / scale
            err_diff = float(difference[0])
            q_diff = float(abs(q_probs[i] - q_probs[j]))
            err_active = (hom_shares[i] >= 1e-3) or (hom_shares[j] >= 1e-3)
            q_active = (het_shares[i] >= 1e-3) or (het_shares[j] >= 1e-3)
            shared = max(err_diff if err_active else 0.0, q_diff if q_active else 0.0)
            nuisance = float(np.max(difference[2:], initial=0.0))
            shared_distance = max(shared_distance, shared)
            nuisance_distance = max(nuisance_distance, nuisance)
            distinct[i, j] = distinct[j, i] = (err_active and err_diff > _SHARED_ENDPOINT_TOLERANCE) or (
                q_active and q_diff > 5e-3
            )
            distances.append(dict(first=i, second=j, shared=shared, nuisance=nuisance))
    # Largest training likelihood, then swap-invariant symmetric parameter key before deterministic fallback.
    # Start order, duplicates, convention reversal and held-out data have no vote.
    best_vec_sym, _, best_index, unresolved = _combine_shared_optima(candidates, vectors_sym, distinct)
    best = candidates[best_index]
    # Compare the actual fitted logits to the nested model on the same histogram.
    # Averaging endpoint log likelihoods can conceal a poor fit between modes.
    def training_ll(point):
        value, _ = _shared_objective_sym(point, hist, depth, alt)
        return -float(value) * max(1.0, total_obs)

    fitted_ll = training_ll(best_vec_sym)
    # Smooth C^1 transition between the 3-component interior fit and exact single-class boundary fit (D03-07):
    # - When deeply interior (het_share >= 0.02, hom_share >= 0.02, e <= 0.35, sep >= 0.08) or lr_gap >= 14 nats,
    #   boundary weight w == 0.0 (exact 3-component fit).
    # - When deeply at a single-class boundary (het_share <= 2e-3, hom_share <= 2e-3, e >= 0.45, or sep <= 0.03)
    #   and lr_gap <= 6 nats (centered on the original 10-nat budget), w == 1.0 (exact _boundary_read_model_fit).
    # - In between, smoothly blends parameters in symmetric logit coordinates with zero cliff.
    def _smoothstep(val: float) -> float:
        s = min(max(val, 0.0), 1.0)
        return s * s * (3.0 - 2.0 * s)

    e_best = float(expit(best_vec_sym[0]))
    q_best = e_best + (1.0 - 2.0 * e_best) * float(expit(best_vec_sym[1]))
    het_best = float((sample_weights * expit(best_vec_sym[2:].reshape(n, 2)[:, 0])).sum() / total_weight)
    hom_best = 1.0 - het_best
    sep_best = min(q_best - e_best, 1.0 - e_best - q_best)

    s_het = _smoothstep((0.02 - het_best) / (0.02 - 2e-3))
    s_hom = _smoothstep((0.02 - hom_best) / (0.02 - 2e-3))
    s_err = _smoothstep((e_best - 0.35) / (0.45 - 0.35))
    s_col = _smoothstep((0.08 - sep_best) / (0.08 - 0.03))
    p_bdry = 1.0 - (1.0 - s_het) * (1.0 - s_hom) * (1.0 - s_err) * (1.0 - s_col)

    if can_boundary and p_bdry > 0.0:
        boundary = _select_boundary_fit(hist, depth, alt, config)
        if boundary is not None:
            lr_gap = fitted_ll - float(boundary[0])
            w_lr = _smoothstep((14.0 - lr_gap) / 8.0)
            w_bdry = p_bdry * w_lr
            if w_bdry >= 1.0 - 1e-12:
                return _boundary_read_model_fit(
                    *boundary,
                    n=n,
                    undo=undo,
                    candidates=candidates,
                    failed=failed,
                    start_records=start_records,
                )
            if w_bdry > 0.0:
                b_sym = boundary[1].copy()
                b_sym[2::2] = np.clip(b_sym[2::2], *_MIXING_BOUNDS)
                b_sym[3::2] = np.clip(b_sym[3::2], *_MIXING_BOUNDS)
                best_vec_sym = (1.0 - w_bdry) * best_vec_sym + w_bdry * b_sym
                fitted_ll = training_ll(best_vec_sym)
    warning = None
    diagnostics_policy = None
    if failed or distinct.any():
        warning = "shared_start_failed" if failed else None
        diagnostics_policy = dict(
            starts=start_records,
            pairwise_distances=distances,
            successful_start_indices=[i for i, row in enumerate(start_records) if "failure" not in row],
            best_successful_start=best_index,
            likelihood_tie_nats=_LIKELIHOOD_TIE_NATS,
        )
        if distinct.any():
            if unresolved:
                warning = "shared_endpoints_bma" + ("; shared_start_failed" if failed else "")
            else:
                warning = "shared_endpoints_resolved" + ("; shared_start_failed" if failed else "")
        diagnostics_policy["reason"] = warning
    vector = _sym_vector_to_mixing_vector(best_vec_sym)
    n = len(hist)
    top = max(c["log_likelihood"] for c in candidates)
    band = _EM_START_BAND_PER_OBSERVATION * max(1.0, float(hist.sum()))
    diagnostics = [
        dict(
            train_log_likelihood=c["log_likelihood"],
            em_iterations=c["endpoint"]["iterations"],
            polish_iterations=c["polish_steps"],
            polish_converged=c["polish_converged"],
            polish_termination=c["polish_termination"],
            gradient_max=c["gradient_max"],
        )
        for c in candidates
    ]
    return ReadModelFit(
        name=BINOMIAL,
        error_logit=np.full(n, vector[0]),
        balance_logit=np.full(n, vector[1]),
        log_concentration=None,
        mixing=vector[2:].reshape(n, 2)[undo].copy(),
        success=True,
        details=SharedFitDetails(
            fit_diagnostics=_shared_diagnostics(
                dict(
                    starts=start_records,
                    pairwise_distances=distances,
                    successful_start_indices=[i for i, row in enumerate(start_records) if "failure" not in row],
                    best_successful_start=best_index,
                    likelihood_tie_nats=_LIKELIHOOD_TIE_NATS,
                    reason=warning,
                )
            ),
            message="shared-binomial EM with stationary polish",
            iterations=best["endpoint"]["iterations"],
            failed_starts=tuple(failed),
            train_log_likelihood=fitted_ll,
            starts_in_band=sum(c["log_likelihood"] >= top - band for c in candidates),
            stationary_relative_distance=max(shared_distance, nuisance_distance),
            stationary_shared_relative_distance=shared_distance,
            stationary_nuisance_relative_distance=nuisance_distance,
            stationary_shared_resolution=_SHARED_ENDPOINT_TOLERANCE,
            stationary_nuisance_resolution=_SHARED_ENDPOINT_TOLERANCE,
            stationary_representative="likelihood_weighted_distinct_modes_with_boundary_shrinkage",
            stationary_sample_order="training_histogram_content",
            stationary_starts=tuple(StationaryStart(**row) for row in diagnostics),
            **(
                {}
                if warning is None
                else dict(shared_fit_warning=warning, shared_fit_diagnostics=_shared_diagnostics(diagnostics_policy))
            ),
        ),
    )


# ---------------------------------------------------------------------------------------------
# Pooled sample effects (empirical Bayes) and the joint concentration
# ---------------------------------------------------------------------------------------------


def _profile_effect_variances(vector, histogram, depth, alt, bounds, *, sym_vector=None):
    """float64[2]: observed profile Fisher variances of (logit e, logit balance) at a fitted sample vector;
    ``inf`` marks an effect the sample does not identify.

    Evaluates the genotype-mixture nuisances in REF/ALT-symmetric coordinates ``(u_het, u_skew)``
    (``u_het = logit(p1)``, ``u_skew = logit(p0 / (p0 + p2))``) on symmetric bounds so REF <-> ALT
    exchange maps ``(balance_logit, u_skew) -> (-balance_logit, -u_skew)`` with identical active
    bounds, identical zero modes, and identical profile Hessians. The nuisances are profiled out by
    the Moore-Penrose Schur complement ``I = H_tt - H_te H_ee^+ H_et``. Only nuisance coordinates
    held at a bound (``_held``) are fixed; the effects are never boundary-held, so a clean library at
    the lower error bound keeps its finite large variance instead of being censored out of
    ``_normal_hyperfit``. A nuisance zero mode (an absent genotype class: inbred p1 = 0, backcross
    p0 = 0 or p2 = 0, or 100%-het p0 = p2 = 0) is excluded from the pseudo-inverse with a zero-mode
    tolerance scaled by the largest nuisance eigenvalue; a nuisance eigenvalue below minus that
    tolerance (a saddle) rejects both effects. Each effect is gated on its own curvature and profile
    information (> _HESSIAN_EIGENVALUE_FLOOR), and the kept effects' profile information is inverted
    when its smallest eigenvalue exceeds the floor. On an interior stationary fit with a positive-
    definite 4x4 Hessian this equals the diagonal of the full inverse in either parameterization.
    """
    variances = np.full(2, np.inf)
    n_obs = float(histogram.sum())
    if n_obs == 0.0:
        return variances
    zeros = np.zeros(2)
    if sym_vector is None:
        u_het, u_skew = _mixing_to_sym(vector[2], vector[3])
        sym = np.array([vector[0], vector[1], float(u_het), float(u_skew)], dtype=np.float64)
    else:
        sym = np.asarray(sym_vector, dtype=np.float64).copy()
    sym_bounds = [bounds[0], bounds[1], _MIXING_BOUNDS, _MIXING_BOUNDS]
    lower_bounds = np.array([bound[0] for bound in sym_bounds], dtype=np.float64)
    upper_bounds = np.array([bound[1] for bound in sym_bounds], dtype=np.float64)
    span = np.maximum(0.0, upper_bounds - lower_bounds)
    lo_tol = np.minimum(1e-12 * np.maximum(1.0, np.abs(lower_bounds)), 0.25 * span)
    hi_tol = np.minimum(1e-12 * np.maximum(1.0, np.abs(upper_bounds)), 0.25 * span)
    sym = np.where(np.abs(sym - lower_bounds) <= lo_tol, lower_bounds, sym)
    sym = np.where(np.abs(sym - upper_bounds) <= hi_tol, upper_bounds, sym)
    gradient = _objective_sym(sym[None], 0.0, histogram, depth, alt, zeros, zeros)[1][0, :4]
    held = _held(sym, gradient, lower_bounds, upper_bounds)
    nuisances = [j for j in (2, 3) if not held[j]]
    indices = np.array([0, 1, *nuisances], dtype=np.int64)
    hessian = np.empty((len(indices), len(indices)))
    for column, j in enumerate(indices):
        upper, lower = sym.copy(), sym.copy()
        upper[j] += _HESSIAN_STEP
        lower[j] -= _HESSIAN_STEP
        gu = _objective_sym(upper[None], 0.0, histogram, depth, alt, zeros, zeros)[1][0, :4]
        gl = _objective_sym(lower[None], 0.0, histogram, depth, alt, zeros, zeros)[1][0, :4]
        hessian[:, column] = (gu[indices] - gl[indices]) / (2 * _HESSIAN_STEP) * n_obs
    hessian = (hessian + hessian.T) / 2
    information = hessian[:2, :2].copy()
    if nuisances:
        rest = list(range(2, len(indices)))
        eigenvalues, eigenvectors = np.linalg.eigh(hessian[np.ix_(rest, rest)])
        tolerance = _HESSIAN_EIGENVALUE_FLOOR * max(1.0, float(eigenvalues.max()))
        if float(eigenvalues.min()) < -tolerance:
            return variances
        # Smooth Tikhonov-damped Moore-Penrose Schur complement: matches 1/lam to O((tol/lam)^2) when
        # well-conditioned and vanishes continuously as lam -> 0+ without a step at tolerance (D03-23).
        pos_lam = np.maximum(eigenvalues, 0.0)
        inv_lam = np.divide(pos_lam, pos_lam * pos_lam + tolerance * tolerance)
        projection = hessian[np.ix_([0, 1], rest)] @ eigenvectors
        information = information - (projection * inv_lam) @ projection.T
        information = (information + information.T) / 2
    # Individual 2x2 smooth Schur marginal Fisher informations with continuous floor subtraction:
    # precision 1/var = max(0, I_marg - floor) is C^0 continuous through 0 (var -> +inf smoothly as I_marg -> floor+),
    # and a vanishing curvature in one effect (e.g. balance in RILs) never kills the other effect's variance.
    tol = float(_HESSIAN_EIGENVALUE_FLOOR)
    a = float(information[0, 0])
    b = float(information[1, 1])
    c = float(information[0, 1])
    if a > tol:
        b_pos = max(b, 0.0)
        i0_eff = a - (c * c) * (b_pos / (b_pos * b_pos + tol * tol))
        prec0 = i0_eff - tol
        if prec0 > 0.0:
            variances[0] = 1.0 / prec0
    if b > tol:
        a_pos = max(a, 0.0)
        i1_eff = b - (c * c) * (a_pos / (a_pos * a_pos + tol * tol))
        prec1 = i1_eff - tol
        if prec1 > 0.0:
            variances[1] = 1.0 / prec1
    return variances


def _fit_sample(task, depth, alt, shared: ReadModelFit, prior=None):
    """One sample's binomial fit from the shared model; returns (vector, variances, success, polished).

    Internal optimization and Hessian profiling run in REF/ALT-symmetric mixture coordinates
    ``(logit e, logit balance, u_het, u_skew)`` on symmetric bounds, converting the fitted mixture
    back to ``(mixing 0, mixing 1)`` relative to genotype 2 for ``ReadModelFit``. Without a prior,
    the variances of the two logits come from the observed profile Hessian; with a prior (mean,
    variance), effects of zero prior variance stay at the prior mean.
    """
    index, counts = task
    vector_in = np.array(
        (shared.error_logit[index], shared.balance_logit[index], shared.mixing[index, 0], shared.mixing[index, 1]),
        dtype=np.float64,
    )
    if counts.sum() == 0:
        # With no training reads the normal prior is the entire objective: use its mode,
        # including exactly pooled (zero-variance) effects.
        if prior is not None:
            vector_in[:2] = prior[0]
        return vector_in, np.full(2, np.inf), True, True
    u_het0, u_skew0 = _mixing_to_sym(vector_in[2], vector_in[3])
    sym = np.array(
        [
            float(np.clip(vector_in[0], *_ERROR_LOGIT_BOUNDS)),
            float(np.clip(vector_in[1], *_BALANCE_LOGIT_BOUNDS)),
            float(np.clip(u_het0, *_MIXING_BOUNDS)),
            float(np.clip(u_skew0, *_MIXING_BOUNDS)),
        ],
        dtype=np.float64,
    )
    free = np.ones(len(sym), bool)
    mean, variance = (np.zeros(2), np.zeros(2)) if prior is None else prior
    if prior is not None:
        sym[:2] = prior[0]
        free[:2] = prior[1] > 0
    bounds = [_ERROR_LOGIT_BOUNDS, _BALANCE_LOGIT_BOUNDS, _MIXING_BOUNDS, _MIXING_BOUNDS]
    histogram = counts[None]

    def reduced(x):
        current = sym.copy()
        current[free] = x
        value, gradients = _objective_sym(current[None], 0.0, histogram, depth, alt, mean, variance)
        return value, gradients[0, :4][free]

    active_bounds = [bound for bound, active in zip(bounds, free, strict=False) if active]

    def _solve_from(init_sym):
        fitted = minimize(
            reduced, init_sym[free], jac=True, method="L-BFGS-B", bounds=active_bounds, options=_SAMPLE_FIT_OPTIONS
        )
        # Newton polish to the stationary point makes the result independent of L-BFGS-B's path.
        polished, _, polish_converged = _polish(
            reduced, fitted.x, [bound[0] for bound in active_bounds], [bound[1] for bound in active_bounds]
        )
        val, _ = reduced(polished)
        return polished, float(val), bool(fitted.success), bool(polish_converged)

    def _to_mixing_vec(sym_vec):
        m0, m1 = _sym_to_mixing(sym_vec[2], sym_vec[3])
        return np.array([sym_vec[0], sym_vec[1], float(m0), float(m1)], dtype=np.float64)

    polished, best_val, fit_ok, polish_converged = _solve_from(sym)
    sym[free] = polished
    vector = _to_mixing_vec(sym)
    # The genotype-mixture uncertainty is profiled out of each logit's variance (M-B07).
    variances = (
        _profile_effect_variances(vector, histogram, depth, alt, bounds, sym_vector=sym)
        if prior is None
        else np.full(2, np.inf)
    )
    # Try the same symmetric interior start whenever the floor changes the
    # mixture. Curvature near zero is a poor trigger for changing optimizer
    # basins. Keep the likelihood and class separation guards for inbred samples.
    if prior is None:
        p1 = float(expit(sym[2]))
        p_hom = float(expit(-sym[2]))
        s0 = float(expit(sym[3]))
        s2 = float(expit(-sym[3]))
        probs3 = np.array([p_hom * s0, p1, p_hom * s2], dtype=np.float64)
        if float(probs3.min()) < 1e-3:
            alt_sym = sym.copy()
            floored = np.maximum(probs3, 1e-3)
            floored /= float(floored.sum())
            u_alt = _mixture_to_sym(floored[None])[0]
            alt_sym[2] = float(np.clip(u_alt[0], *_MIXING_BOUNDS))
            alt_sym[3] = float(np.clip(u_alt[1], *_MIXING_BOUNDS))
            alt_pol, alt_val, alt_ok, alt_conv = _solve_from(alt_sym)
            if alt_val < best_val - 1e-12:
                cand_sym = sym.copy()
                cand_sym[free] = alt_pol
                e_alt = float(expit(cand_sym[0]))
                q_alt = e_alt + (1.0 - 2.0 * e_alt) * float(expit(cand_sym[1]))
                non_collapsed = e_alt < 0.45 and min(q_alt - e_alt, 1.0 - e_alt - q_alt) >= 0.05
                cand_vec = _to_mixing_vec(cand_sym)
                cand_var = _profile_effect_variances(cand_vec, histogram, depth, alt, bounds, sym_vector=cand_sym)
                if non_collapsed and (np.isfinite(cand_var[0]) or not np.isfinite(variances[0])):
                    sym = cand_sym
                    vector = cand_vec
                    fit_ok, polish_converged = alt_ok, alt_conv
                    variances = cand_var
    return vector, variances, fit_ok, polish_converged


def _normal_hyperfit(values, variances, fallback):
    """Normal measurement-error hyperparameters (mean, tau) by profile likelihood with smooth effective-count
    regularization across the minimum-sample boundary and exact boundary root at tau = 0 (D03-24)."""
    valid = np.isfinite(variances) & (variances > 0) & np.isfinite(values)
    n_valid = int(valid.sum())
    if n_valid < 2:
        return float(fallback), 0.0
    y, v = values[valid], variances[valid]
    # Continuous effective sample count: weight 1.0 for well-identified variances (v <= 1e2), smoothly C^1-tapering
    # in log10(v) to 0.0 by v = 1e6 so a sample whose curvature approaches the floor smoothly leaves the hyperfit
    # rather than jumping valid.sum() from 3 to 2.
    log_v = np.log10(np.maximum(v, 1.0))
    s_v = np.clip((6.0 - log_v) / 4.0, 0.0, 1.0)
    n_eff = float(np.sum(s_v * s_v * (3.0 - 2.0 * s_v)))
    s_n = min(max(n_eff - float(_HYPERFIT_MINIMUM_SAMPLES - 1), 0.0), 1.0)
    alpha = s_n * s_n * (3.0 - 2.0 * s_n)
    if alpha <= 0.0:
        return float(fallback), 0.0

    def profile(tau):
        weights = 1 / (v + tau)
        mu = np.sum(weights * y) / weights.sum()
        return 0.5 * np.sum(np.log(v + tau) + (y - mu) ** 2 / (v + tau)), mu

    def slope(tau):
        """d profile / d tau at the profiled mean (envelope theorem)."""
        weights = 1 / (v + tau)
        mu = np.sum(weights * y) / weights.sum()
        return 0.5 * float(np.sum(weights - (y - mu) ** 2 * weights**2))

    ceiling = max(1.0, HYPERFIT_VARIANCE_CEILING_FACTOR * float(np.var(y)))
    optimum = minimize_scalar(lambda t: profile(t)[0], bounds=(0.0, ceiling), method="bounded")
    tau = _profile_root(slope, float(optimum.x), ceiling)
    # Exact boundary comparison (zero arbitrary snap band): tau = 0 iff profile(0) <= profile(tau)
    # or the root collapsed to 0 with nonnegative boundary derivative, keeping tau C^0 continuous at 0.
    p0, mu0 = profile(0.0)
    pt, mut = profile(tau)
    if p0 <= pt:
        mu_mle, tau_mle = float(mu0), 0.0
    else:
        mu_mle, tau_mle = float(mut), float(tau)
    if alpha >= 1.0:
        return mu_mle, tau_mle
    return float((1.0 - alpha) * float(fallback) + alpha * mu_mle), float(alpha * tau_mle)


def _profile_root(slope, start, ceiling):
    """The stationary point of the hyperfit profile near Brent's bounded minimum ``start`` (xatol 1e-5): the root of
    its derivative, bracketed around ``start`` and solved to rounding precision, so tau does not depend
    on Brent's path; ``start`` when no sign change brackets it (a minimum at a bound)."""
    if slope(ceiling) < 0.0:
        return float(ceiling)
    width = PROFILE_BRACKET_INITIAL_WIDTH * max(1.0, start)
    for _ in range(PROFILE_BRACKET_TRIALS):
        low, high = max(0.0, start - width), min(ceiling, start + width)
        below, above = slope(low), slope(high)
        if below <= 0.0 <= above:
            if below == 0.0:
                return float(low)
            if above == 0.0:
                return float(high)
            return float(
                brentq(
                    slope,
                    low,
                    high,
                    xtol=PROFILE_ROOT_XTOL,
                    rtol=PROFILE_ROOT_EPS_FACTOR * np.finfo(float).eps,
                    maxiter=PROFILE_ROOT_ITERATIONS,
                )
            )
        if low == 0.0 and high == ceiling:
            break
        width *= PROFILE_BRACKET_GROWTH
    return float(start)


def _sample_fits(worker, tasks, map_work):
    """Finish recoverable fits before raising the first numerical failure in sample order.

    Calibration continues with simpler candidates after these errors. No sample
    work may outlive that fallback, even when the supplied map aborts on errors.
    """

    def attempt(task):
        try:
            return worker(task)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            return error

    results = list(map_work(attempt, tasks))
    for result in results:
        if isinstance(result, Exception):
            raise result
    return results


def fit_pooled_samples(hist, depth, alt, shared: ReadModelFit, *, map_work=map) -> ReadModelFit:
    """Per-sample binomial effects shrunk by the empirical-Bayes prior (one sample per thread)."""
    tasks = list(enumerate(hist))
    worker = partial(_fit_sample, depth=depth, alt=alt, shared=shared)
    preliminary = _sample_fits(worker, tasks, map_work)
    estimates = np.asarray([x[0] for x in preliminary])
    variances = np.asarray([x[1] for x in preliminary])
    shared_local = shared.local()
    hyper = [_normal_hyperfit(estimates[:, j], variances[:, j], shared_local[0, j]) for j in range(2)]
    mean, variance = np.asarray(hyper).T
    worker = partial(worker, prior=(mean, variance))
    final = _sample_fits(worker, tasks, map_work)
    fitted = np.asarray([x[0] for x in final])
    return ReadModelFit(
        name=SAMPLE_BINOMIAL,
        error_logit=fitted[:, 0],
        balance_logit=fitted[:, 1],
        log_concentration=None,
        mixing=fitted[:, 2:],
        success=all(x[2] for x in final),
        details=PooledFitDetails(
            sample_fit_failures=sum(not x[2] for x in final),
            polish_failures=sum(not x[3] for x in (*preliminary, *final)),
            identifiable_sample_effects=tuple(np.isfinite(variances).sum(axis=0).tolist()),
            hyper_mean=mean,
            hyper_variance=variance,
            approximation="diagonal Laplace empirical Bayes",
        ),
    )


def _joint_locals(vector, n, varying):
    """Unpack [mean logits (2), log kappa, varying logits by effect, mixture logits by sample]."""
    local = np.empty((n, 4))
    local[:, :2] = vector[:2]
    stop = 3 + len(varying) * n
    local[:, varying] = vector[3:stop].reshape(len(varying), n).T
    local[:, 2:] = vector[stop:].reshape(n, 2)
    return local


def _joint_objective_sym(vector, hist, depth, alt, variance, varying, scale):
    """Penalised mean negative log likelihood and gradient, with re-estimated cohort means."""
    n = len(hist)
    local = _joint_locals(vector, n, varying)
    value, gradients = _objective_sym(local, float(np.exp(-vector[2])), hist, depth, alt, vector[:2], variance)
    result = np.empty_like(vector)
    # A zero-variance effect has one coordinate shared by all samples. For a varying effect the
    # cohort mean occurs only in the quadratic penalty, whose derivative opposes the local one.
    for j in range(2):
        if variance[j] > 0.0:
            result[j] = -(local[:, j] - vector[j]).sum() / (variance[j] * scale)
        else:
            result[j] = gradients[:, j].sum()
    result[2] = gradients[:, 4].sum()
    stop = 3 + len(varying) * n
    result[3:stop] = gradients[:, varying].T.ravel()
    result[stop:] = gradients[:, 2:4].ravel()
    return value, result


def fit_joint(hist, depth, alt, pooled: ReadModelFit, config: ReadModelParameters) -> ReadModelFit:
    """Fit error, balance and one shared heterozygote concentration on the training histograms.

    The pooled binomial fit provides the starting values and fixed variances of the two sample
    effects. A point mass still allows the common level to move under the beta-binomial likelihood.
    Positive variances penalise sample deviations from the re-estimated means. Uses the caller's
    Numba team for the per-sample likelihoods and derivatives.
    """
    n = len(hist)
    details = cast(PooledFitDetails, pooled.details)
    variance = np.asarray(details.hyper_variance)
    varying = np.flatnonzero(variance > 0.0)
    pooled_local = pooled.local()
    u_het, u_skew = _mixing_to_sym(pooled_local[:, 2], pooled_local[:, 3])
    mixing_init = np.clip(np.column_stack((u_het, u_skew)), *_MIXING_BOUNDS)
    initial = np.r_[
        details.hyper_mean, np.log(config.initial_heterozygote_concentration),
        pooled_local[:, varying].T.ravel(), mixing_init.ravel(),
    ]
    effects = (_ERROR_LOGIT_BOUNDS, _BALANCE_LOGIT_BOUNDS)
    bounds = [*effects, _LOG_CONCENTRATION_BOUNDS]
    for j in varying:
        bounds.extend([effects[j]] * n)
    bounds.extend([_MIXING_BOUNDS] * (2 * n))
    scale = max(1.0, float(np.asarray(hist).sum()))
    result = minimize(
        _joint_objective_sym,
        initial,
        args=(hist, depth, alt, variance, varying, scale),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=_JOINT_FIT_OPTIONS,
    )
    vector = np.asarray(result.x, dtype=np.float64)
    local_sym = _joint_locals(vector, n, varying)
    m0, m1 = _sym_to_mixing(local_sym[:, 2], local_sym[:, 3])
    return ReadModelFit(
        name=SAMPLE_JOINT,
        error_logit=local_sym[:, 0],
        balance_logit=local_sym[:, 1],
        log_concentration=float(vector[2]),
        mixing=np.column_stack((m0, m1)),
        success=bool(result.success),
        details=JointFitDetails(
            message=str(result.message),
            iterations=int(result.nit),
            hyper_mean=vector[:2].copy(),
            hyper_variance=variance,
            polish_steps=0,
            polish_converged=None,
            polish_shift=0.0,
        ),
    )


def _reflect_mixing(mixing: np.ndarray) -> np.ndarray:
    """Reflect genotype-mixture logits (relative to genotype 2) under REF <-> ALT exchange."""
    values = np.asarray(mixing, dtype=np.float64)
    return np.stack((-values[..., 0], values[..., 1] - values[..., 0]), axis=-1)


def _reflect_shared_vector(vector: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    """Reflect a shared-fit vector [logit(e), logit(balance), m0_0, m1_0, ...] under REF <-> ALT."""
    arr = np.asarray(vector, dtype=np.float64).copy()
    arr[1] = -arr[1]
    if len(arr) > 2:
        arr[2:] = _reflect_mixing(arr[2:].reshape(-1, 2)).ravel()
    return tuple(arr.tolist())


def reflect_shared_diagnostics(diagnostics: SharedFitDiagnostics) -> SharedFitDiagnostics:
    """Express shared-fit start diagnostics in the opposite allele coding."""
    starts = tuple(
        replace(
            start,
            initial=(float(start.initial[0]), 1.0 - float(start.initial[1]))
            if len(start.initial) == 2
            else start.initial,
            em_vector=None if start.em_vector is None else _reflect_shared_vector(start.em_vector),
            vector=None if start.vector is None else _reflect_shared_vector(start.vector),
        )
        for start in diagnostics.starts
    )
    return replace(diagnostics, starts=starts)


def reflect_fit(fit: ReadModelFit) -> ReadModelFit:
    """Express a fitted read model in the opposite allele coding (REF <-> ALT).

    Homozygote error and heterozygote concentration are invariant; heterozygote balance reflects as
    b -> 1 - b (``balance_logit`` -> ``-balance_logit``), genotype-mixture logits relative to ALT/ALT
    transform as (m0, m1) -> (-m0, m1 - m0), and pooled/joint ``hyper_mean[1]`` negates.
    """
    details = fit.details
    if isinstance(details, SharedFitDetails):
        details = replace(
            details,
            fit_diagnostics=reflect_shared_diagnostics(details.fit_diagnostics),
            shared_fit_diagnostics=(
                None
                if details.shared_fit_diagnostics is None
                else reflect_shared_diagnostics(details.shared_fit_diagnostics)
            ),
        )
    elif isinstance(details, (PooledFitDetails, JointFitDetails)):
        hyper_mean = np.array([details.hyper_mean[0], -details.hyper_mean[1]], dtype=np.float64)
        details = replace(details, hyper_mean=hyper_mean)
    return replace(
        fit,
        balance_logit=-np.asarray(fit.balance_logit, dtype=np.float64),
        mixing=_reflect_mixing(fit.mixing),
        details=details,
    )


__all__ = [
    "ReadModelFit",
    "fixed_model",
    "joint_objective",
    "log_predictive",
    "reflect_fit",
    "reflect_shared_diagnostics",
    "shared_objective",
    "SharedStationarityError",
    "fit_shared",
    "fit_pooled_samples",
    "fit_joint",
]
