"""Capped empirical-Bayes per-copy uncertainty conditional on fitted carriers and panel.

The release gives each homologue a flip probability d_x relative to its selected panel allele. It removes the
sample's direct own likelihood term while holding the fitted carriers, panel and empirical prior fixed. This is
not a cross-fitted refit and does not integrate over carrier or panel selection: the sample's reads can still
influence those fitted quantities. The selected allele also determines which disagreement probability is capped.

- Carriers: the samples whose solved MAP label pair contains x and whose partner has a known allele (or is x),
  excluding founder-QC-excluded samples. Unobserved samples have flat likelihoods and add nothing.
- Each carrier adds l(g1) - l(g0), with l(g) = log((1 - eps) (K_d L)(g) + eps B) and raw cohort B = q . L,
  conditioning on the selected partner allele. For (x, x), the evidence compares genotypes 2 and 0 once. E(x, j)
  sums those terms.
- The released sample's direct term is removed from its own MAP labels; other labels contain no direct term from
  it. This subtraction does not remove its indirect influence on the same-data carrier/panel selection.
- The empirical prior is the chromosome's allele-1 share among called refit row-by-site cells, clipped to
  ``prior_bounds`` (default [0.01, 0.99]). It uses no truth or sample metadata and is not a prior estimated
  independently of the fitted panel.
- p = sigmoid(logit pi + E - own). Disagreement is p for a selected REF allele and 1 - p for selected ALT;
  d_x is that disagreement capped at 1/2 and set to zero below FLIP_NEGLIGIBLE. The cap depends on the selected allele.
- The site model flips the two copies independently per homologue, including (x, x). It is not exact integration
  over one shared latent allele.

Validation of min(p, 1-p) on mapped single-row labels does not establish calibration of the released capped
disagreement with the selected allele. Pooled and unmapped labels are unvalidated. Correlated carrier identity errors
remain a failure mode; well-carried classes were 3-9 times overconfident on four validation designs. Downstream
genotype-score calibration does not establish calibration of these allele uncertainties.

Evidence costs O(N m) per component and solve (chunked temporaries); a sample's own terms cost O(m).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..shared.cohort import gather_laws
from ..shared.observation import background_likelihoods, misread_matrix
from ..shared.parameters import YIELD_LOG_FLOOR
from ..shared.yield_loss import PhaseYieldContext, patch_allele_evidence_yield, sample_yield_carrier_terms
from .parameters import EVIDENCE_CHUNK, FLIP_CEILING, FLIP_NEGLIGIBLE, LOGIT_LIMIT, PRIOR_BOUNDS


def allele_prior(ones: int, called: int, prior_bounds: tuple[float, float] = PRIOR_BOUNDS) -> float:
    """Empirical allele logit from exact contig-wide counts; mutate nothing (FP14)."""
    if (
        not isinstance(prior_bounds, Sequence)
        or isinstance(prior_bounds, (str, bytes))
        or len(prior_bounds) != 2
        or any(
            isinstance(bound, (bool, np.bool_))
            or not isinstance(bound, (int, float, np.integer, np.floating))
            for bound in prior_bounds
        )
    ):
        raise ValueError(f"prior_bounds must be two finite probabilities 0 < low < high < 1, got {prior_bounds!r}")
    lo, hi = float(prior_bounds[0]), float(prior_bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi < 1.0):
        raise ValueError(f"prior_bounds must be two finite probabilities 0 < low < high < 1, got {prior_bounds!r}")
    share = ones / called if called else 0.5
    share = min(max(share, lo), hi)
    return float(np.log(share / (1.0 - share)))


def _robust_log(gl, cohort, eps, allele_misread=0.0):
    """log of the mixed likelihoods (1 - eps) K_d L + eps B, B = q . L (science.shared.observation); gl [..., L, 3],
    cohort [L, 3]."""
    gl = np.asarray(gl, dtype=np.float64)
    flat = ~(np.all(np.isfinite(gl), axis=-1) & (gl.max(axis=-1) > 0.0))
    if flat.any():
        gl = np.where(flat[..., None], 1.0, gl)
    background = background_likelihoods(gl, cohort)
    if allele_misread != 0.0:
        gl = gl @ misread_matrix(allele_misread).T
    return np.log(np.maximum((1.0 - eps) * gl + eps * background[..., None], YIELD_LOG_FLOOR))


def _terms(lab0, lab1, alleles_0, alleles_1, lg):
    """Carrier terms of label pairs (lab0, lab1) with alleles (alleles_0, alleles_1) and robust log likelihoods lg
    [..., 3]: (e0, valid0, e1, valid1), the evidence for allele 1 of each homologue's label (a (x, x) pair counts
    once, on homologue 0)."""
    same = lab0 == lab1
    # The genotype columns of an allele a in {-1, 0, 1} clipped to {0, 1}: lg[..., a] and lg[..., a + 1], selected
    # directly (the same values as an index gather).
    # The step from a's column to the next is lg[..., 2] - lg[..., 1] when a is ALT, else lg[..., 1] - lg[..., 0]
    # (the same subtraction of the same operands as gathering both columns first).
    zero, one, two = lg[..., 0], lg[..., 1], lg[..., 2]
    upper, lower = two - one, one - zero
    e0 = np.where(same, two - zero, np.where(alleles_1 >= 1, upper, lower))
    valid0 = (alleles_0 >= 0) & (same | (alleles_1 >= 0))
    e1 = np.where(alleles_0 >= 1, upper, lower)
    valid1 = (alleles_1 >= 0) & (alleles_0 >= 0) & ~same
    return e0, valid0, e1, valid1


def allele_evidence(
    X: np.ndarray,
    site_bin: np.ndarray,
    alleles: np.ndarray,
    site_gl: np.ndarray,
    excluded: np.ndarray,
    eps: float,
    cohort,
    *,
    map_work=None,
    allele_misread: float = 0.0,
    yield_ctx: PhaseYieldContext | None = None,
    founder_weights: np.ndarray | None = None,
) -> np.ndarray:
    """float64 [S, m]: E(x, j), the summed carrier evidence for allele 1 of every state at the component's released
    sites. X int64 [N, 2, B] (the solve's MAP labels), site_bin int64 [m], alleles int8 [S, m], site_gl float32
    [N, m, 3], excluded bool [N] (kept out of the founder evidence), eps the run's outlier rate and cohort compact
    [N, m, 2] laws, or a source that projects them on demand.

    Each EVIDENCE_CHUNK of sites sums carrier terms in kernels.evidence_terms, in homologue-then-sample order.
    The kernel releases the GIL; ``map_work(function, items)`` (ordered, optional) runs disjoint fixed chunks
    concurrently. When ``yield_ctx`` is supplied, yield-active columns are recomputed in place under the sparse
    ordered read-yield channel (FR10), leaving inactive columns bit-identical."""
    from .kernels import evidence_terms

    S, m = alleles.shape
    out = np.zeros((S, m))
    keep = ~np.asarray(excluded, dtype=bool)
    rows = np.flatnonzero(keep)
    if not len(rows) or not m:
        return out
    X0, X1 = np.ascontiguousarray(X[rows, 0]), np.ascontiguousarray(X[rows, 1])

    def chunk(lo: int) -> None:
        hi = min(m, lo + EVIDENCE_CHUNK)
        bins = site_bin[lo:hi]
        columns = np.arange(lo, hi)
        lg = _robust_log(site_gl[rows, lo:hi], gather_laws(cohort, columns, rows), eps, allele_misread)
        if founder_weights is not None:
            # Each carrier supplies its clean fraction of the robust log ratio.
            lg *= founder_weights[rows, None, None]
        part = np.zeros((S, hi - lo))
        evidence_terms(
            np.ascontiguousarray(X0[:, bins]),
            np.ascontiguousarray(X1[:, bins]),
            np.ascontiguousarray(alleles[:, lo:hi]),
            np.ascontiguousarray(lg),
            part,
        )
        out[:, lo:hi] = part

    starts = list(range(0, m, EVIDENCE_CHUNK))
    if map_work is None or len(starts) == 1:
        for lo in starts:
            chunk(lo)
    else:
        map_work(chunk, starts)
    if yield_ctx is not None and yield_ctx.table.n_active > 0:
        patch_allele_evidence_yield(
            out,
            X,
            site_bin,
            alleles,
            site_gl,
            yield_ctx.counts_active,
            cohort,
            excluded,
            yield_ctx.corrected,
            yield_ctx.table,
            yield_ctx.error,
            yield_ctx.het,
            yield_ctx.inverse,
            eps,
            allele_misread=allele_misread,
            founder_weights=founder_weights,
        )
    return out


def flip_probabilities(evidence: np.ndarray, alleles: np.ndarray, logit_prior: float) -> np.ndarray:
    """float64 [S, m]: capped empirical-Bayes per-copy disagreement with the selected allele [S, m] (-1: 0).
    Evidence [S, m] may have the sample's direct term removed; carrier/panel selection stays conditioned upon."""
    ev = np.where(np.isfinite(evidence), evidence, 0.0)
    p_one = 1.0 / (1.0 + np.exp(-np.clip(logit_prior + ev, -LOGIT_LIMIT, LOGIT_LIMIT)))
    flips = np.where(alleles == 1, 1.0 - p_one, p_one)
    flips = np.minimum(flips, FLIP_CEILING)
    flips[(flips < FLIP_NEGLIGIBLE) | (alleles < 0)] = 0.0
    value = np.ascontiguousarray(flips)
    return value


def own_terms(
    labels: np.ndarray,
    alleles: np.ndarray,
    gl: np.ndarray,
    eps: float,
    excluded: bool,
    evidence: np.ndarray,
    logit_prior: float,
    cohort: np.ndarray,
    allele_misread: float = 0.0,
    *,
    yield_ctx: PhaseYieldContext | None = None,
    sample: int = -1,
    site_slot: np.ndarray | None = None,
    founder_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """One sample's own pair at the released sites: (own_state int64 [2, m] (-1: none), own_flip float64 [2, m]),
    the labels of its MAP pair (labels int64 [2, m]) whose evidence holds its reads, and their flip probabilities with
    its direct term removed, conditional on the fitted carriers and panel. A founder-excluded sample has none. ``gl``
    [m, 3] is its site likelihood,
    ``eps`` the run's outlier rate, ``evidence`` [S, m] the solve's E, ``cohort`` [m, 3] the sites' cohort genotype
    frequencies. When ``yield_ctx`` and window ``site_slot`` are supplied for a non-corrected sample, yield-active
    sites compute the sample's ordered-yield own terms so subtraction cancels ``patch_allele_evidence_yield`` exactly."""
    m = labels.shape[1]
    state = np.full((2, m), -1, dtype=np.int64)
    flip = np.zeros((2, m))
    if excluded or not m:
        return state, flip
    cols = np.arange(m)
    a0 = alleles[labels[0], cols]
    a1 = alleles[labels[1], cols]
    e0, v0, e1, v1 = _terms(labels[0], labels[1], a0, a1, _robust_log(gl, cohort[..., ::2], eps, allele_misread))
    if (
        yield_ctx is not None
        and sample >= 0
        and site_slot is not None
        and yield_ctx.corrected[sample] < 1.0
    ):
        sample_yield_carrier_terms(
            e0,
            e1,
            labels,
            alleles,
            yield_ctx.counts_active[sample],
            cohort,
            site_slot,
            yield_ctx.table.state_rho,
            float(yield_ctx.error[sample]),
            float(yield_ctx.het[sample]),
            yield_ctx.inverse,
            eps,
            allele_misread=allele_misread,
            corrected=float(yield_ctx.corrected[sample]),
        )
    for t, (lab, a, e, valid) in enumerate(((labels[0], a0, e0, v0), (labels[1], a1, e1, v1))):
        if not valid.any():
            continue
        state[t, valid] = lab[valid]
        rest = evidence[lab[valid], cols[valid]] - founder_weight * e[valid]
        flip[t, valid] = flip_probabilities(rest[None, :], a[valid][None, :].astype(np.int8), logit_prior)[0]
    return state, flip


__all__ = ["allele_prior", "allele_evidence", "flip_probabilities", "own_terms"]
