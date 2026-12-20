"""Held-out read-model calibration of one contig and the application of the selected model.

Every kept site enters per-sample histograms of (depth, ALT count) cells with depth 1..``maximum_fit_depth``,
with the top quarter tapering to zero by the first excluded depth. The training and held-out folds
follow H|T|T|H windows measured inwards from both ends. Short contigs use equal quarters.
Reporting distinguishes raw observations from the weighted exposure in the scores. The nested
candidates of ``fit.py`` are fitted on the training folds. Each more complex candidate in turn replaces the currently
accepted one when its held-out log-likelihood gain over it is positive (the held-out gain is an unbiased estimate of
the predictive difference; a model choice, not a release, so the error budget of a released call does not apply). The
standard error of the gain over the held-out stretches with admitted cells (the outer windows of each four-window cycle,
or the two outer held-out quarters on short contigs; sites linked through ancestry or sharing reads are not
independent observations) is reported as a diagnostic. A fit that fails with an error cannot displace the
shared model; successful simpler candidates remain eligible after a more complex fit raises.
Optimiser convergence flags are diagnostics and decide nothing. The selected fit is applied to every
cell of the contig without genotype-mixture priors. When calibration is disabled, the training or held-out folds are
empty, the shared model cannot be fitted or it has no finite held-out score, the fixed binomial model applies
(``ReadModelParameters.fixed_error``).
No truth, pedigree or founder panel enters fitting.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numba import prange

from haplotype_reconstruction.contracts.evidence import (
    ReadModelComparison,
    ReadModelDecision,
    ReadModelFit,
    SharedFitDetails,
)
from haplotype_reconstruction.core.kernels import bounded_team, kernel
from haplotype_reconstruction.core.ties import TieCount, TieCounts

from . import fit as fits
from .parameters import (
    CALIBRATION_SELECTION_TIE_Z as _SELECTION_TIE_Z,
)
from .parameters import ReadModelParameters

def _fold_assignment(positions, config: ReadModelParameters) -> tuple[np.ndarray, np.ndarray]:
    """(training_mask bool[L], held_stretch int64[L]) for one contig's kept sites (D03-22).

    Measures fixed physical windows of width ``w = min(fold_window_bp, span / 4)`` symmetrically inward
    from both contig ends (``edge = min(pos - p_lo, p_hi - pos)``) in repeating ``H | T | T | H`` cycles
    (``j = floor(edge / w)``, training when ``j % 4 in (1, 2)``). On short contigs (``span < 4 * window``),
    this reduces identically to outer held quarters / central training half; on longer contigs, window width
    stays fixed at ``fold_window_bp`` so crossing ``(4k + 2) * window`` never flips ~50% of contig sites
    between folds. Falls back to outer-quarter / rank-quarter splits only if an interior gap leaves either
    fold empty. Exact under chromosome mirroring (``p -> P - p``), coordinate translation, and ``0/1``
    REF/ALT exchange across all contig lengths (A09-09).
    """
    pos = np.asarray(positions, dtype=np.int64)
    n = len(pos)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)
    p_lo = int(pos.min())
    p_hi = int(pos.max())
    span = p_hi - p_lo
    if span <= 0:
        return np.ones(n, dtype=bool), np.full(n, -1, dtype=np.int64)
    window = max(1, int(config.fold_window_bp))
    x = pos - p_lo
    y = p_hi - pos
    edge = np.minimum(x, y)
    modes = ("fixed", "quarter") if span >= 4 * window else ("quarter",)
    for mode in modes:
        if mode == "quarter":
            j = (edge >= (span + 3) // 4).astype(np.int64)
            j_mid = 1
        else:
            j = (edge // window).astype(np.int64)
            j_mid = (span // 2) // window
        training = (j % 4 == 1) | (j % 4 == 2)
        if training.any() and (~training).any():
            block_from_edge = (j + 1) // 4
            mid_held = (j_mid % 4 == 0) or (j_mid % 4 == 3)
            if mid_held:
                max_blk = (j_mid + 1) // 4
                stretch_id = np.where(x <= y, block_from_edge, 2 * max_blk - block_from_edge)
            else:
                max_held_blk = int(block_from_edge[~training].max())
                stretch_id = np.where(x <= y, block_from_edge, 2 * max_held_blk + 1 - block_from_edge)
            stretch = np.where(training, -1, stretch_id).astype(np.int64, copy=False)
            return training, stretch
    if n >= 3:
        order = np.argsort(pos, kind="mergesort")
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n, dtype=np.int64)
        span_r = n - 1
        held_left = 4 * rank < span_r
        held_right = 4 * (span_r - rank) < span_r
        fallback_train = ~(held_left | held_right)
        if fallback_train.any() and (held_left | held_right).any():
            stretch = np.where(held_left, 0, np.where(held_right, 1, -1)).astype(np.int64, copy=False)
            return fallback_train, stretch
    return np.ones(n, dtype=bool), np.full(n, -1, dtype=np.int64)


@kernel(overloads="i64, i64", inline="always", cache=True, nogil=True)
def _depth_weight(d, max_depth):
    """C1 smoothstep depth weight over the top quarter of [1, max_depth] (D03-43).

    Returns 1.0 on [1, taper_lo] (1..36 at default max_depth=48), smoothly tapers to 0.0 at max_depth + 1
    (eliminating the 1.0 -> 0.0 cliff at depth 48 -> 49), and returns 0.0 for d <= 0 or d > max_depth.
    """
    if d <= 0 or d > max_depth:
        return 0.0
    taper_lo = max_depth - (max_depth // 4) if max_depth >= 4 else max_depth
    if d <= taper_lo:
        return 1.0
    s = float(max_depth + 1 - d) / float(max_depth + 1 - taper_lo)
    return s * s * (3.0 - 2.0 * s)


@kernel(overloads="i32[3]:?, b[1], i64, i64, f64[3], i64[2], i64[1]", cache=True, parallel=True, nogil=True)
def _histograms_kernel(counts, training_sites, max_depth, alt_index, result, used_out, high_out):
    """Single-pass per-sample training/held-out (depth, ALT) histogram accumulation without full-contig temps."""
    n_samples, n_sites = counts.shape[:2]
    width = max_depth + 1
    for s in prange(n_samples):
        high = np.int64(0)
        for l in range(n_sites):
            r = counts[s, l, 0]
            a_raw = counts[s, l, 1]
            d = np.int64(r) + np.int64(a_raw)
            if d > 0:
                if d <= max_depth:
                    a = np.int64(r) if alt_index == 0 else np.int64(a_raw)
                    fold = 0 if training_sites[l] else 1
                    used_out[s, fold] += 1
                    result[fold, s, d * width + a] += _depth_weight(d, max_depth)
                else:
                    high += 1
        high_out[s] = high


@kernel(overloads="i32[3]:?, i64[1]*3, f64[3], i64, i64, f64[3], f64[2]", cache=True, parallel=True, nogil=True)
def _block_scores_kernel(counts, held, block, lookup, tables, max_depth, alt_index, out_sample, exp_sample):
    """Single-pass per-sample held-out stretch log-likelihood scoring with deterministic per-sample accumulation."""
    n_samples = counts.shape[0]
    n_held = held.shape[0]
    n_models = tables.shape[0]
    width = max_depth + 1
    for s in prange(n_samples):
        for h_idx in range(n_held):
            site = held[h_idx]
            r = counts[s, site, 0]
            a_raw = counts[s, site, 1]
            d = np.int64(r) + np.int64(a_raw)
            if 0 < d <= max_depth:
                a = np.int64(r) if alt_index == 0 else np.int64(a_raw)
                b = block[h_idx]
                c = lookup[d * width + a]
                w = _depth_weight(d, max_depth)
                exp_sample[s, b] += w
                for m in range(n_models):
                    out_sample[s, b, m] += w * tables[m, s, c]


def histograms(counts, positions, config: ReadModelParameters, *, alt_index: int = 1):
    """Per-sample histograms over the observed (depth, ALT) cells of every kept site, built in parallel over samples.

    Returns (training float64[N, C], held-out float64[N, C], depth int64[C], alt int64[C],
    raw fold counts, high_depth_excluded). The two histograms carry depth
    weights. Counts track admitted observations before weighting, for phase
    and reporting. C includes occupied cells at depths 1..maximum_fit_depth.
    """
    counts_c = np.ascontiguousarray(counts, dtype=np.int32)
    width = int(config.maximum_fit_depth) + 1
    training_sites, _ = _fold_assignment(positions, config)
    training_sites = np.ascontiguousarray(training_sites, dtype=np.bool_)
    n_samples = len(counts_c)
    result = np.zeros((2, n_samples, width * width), np.float64)
    used_out = np.zeros((n_samples, 2), np.int64)
    high_out = np.zeros(n_samples, np.int64)
    if n_samples and counts_c.shape[1]:
        with bounded_team(n_samples):
            _histograms_kernel(
                counts_c, training_sites, np.int64(config.maximum_fit_depth), np.int64(alt_index),
                result, used_out, high_out,
            )
    used = tuple(map(int, used_out.sum(axis=0)))
    high = int(high_out.sum())
    d, a = np.divmod(np.arange(width * width), width)
    valid = (d > 0) & (a <= d) & (result.sum(axis=(0, 1)) > 0)
    return result[0][:, valid], result[1][:, valid], d[valid], a[valid], used, high


def block_scores(counts, positions, config: ReadModelParameters, depth, alt, models, *, alt_index: int = 1):
    """(float64[B, len(models)], float64[B]): held-out log likelihood of each held-out stretch (outer windows of one
    four-window cycle, or the two outer held-out quarters on short contigs) under each model, and the stretch's
    depth-weighted held-out cells (its exposure; 0 for a stretch whose sites have no admitted cell); rows in position order."""
    counts_c = np.ascontiguousarray(counts, dtype=np.int32)
    training_sites, stretch = _fold_assignment(positions, config)
    held = np.ascontiguousarray(np.flatnonzero(~training_sites), dtype=np.int64)
    if not len(held):
        return np.zeros((0, len(models))), np.zeros(0, np.float64)
    _, block = np.unique(stretch[held], return_inverse=True)
    block = np.ascontiguousarray(block, dtype=np.int64)
    blocks = int(block.max(axis=0)) + 1
    width = int(config.maximum_fit_depth) + 1
    lookup = np.full(width * width, -1, np.int64)
    lookup[np.asarray(depth, dtype=np.int64) * width + np.asarray(alt, dtype=np.int64)] = np.arange(len(depth), dtype=np.int64)
    n_samples = len(counts_c)
    n_models = len(models)
    if n_models:
        tables = np.ascontiguousarray(
            np.stack([fits.log_predictive(model, depth, alt) for model in models], axis=0),
            dtype=np.float64,
        )
    else:
        tables = np.zeros((0, n_samples, len(depth)), dtype=np.float64)
    out_sample = np.zeros((n_samples, blocks, n_models), dtype=np.float64)
    exp_sample = np.zeros((n_samples, blocks), dtype=np.float64)
    if n_samples:
        with bounded_team(n_samples):
            _block_scores_kernel(
                counts_c, held, block, lookup, tables, np.int64(config.maximum_fit_depth), np.int64(alt_index),
                out_sample, exp_sample,
            )
    return out_sample.sum(axis=0), exp_sample.sum(axis=0)


def calibrate(
    counts: np.ndarray,
    positions: np.ndarray,
    config: ReadModelParameters,
    *,
    map_work=map,
    search_alleles_reversed: bool = False,
) -> tuple[ReadModelFit | None, ReadModelDecision]:
    """Fit and select the contig's read model. Returns (ReadModelFit | None, ReadModelDecision).

    When ``search_alleles_reversed`` is True, calibration fits and held-out scoring run in the contig's
    canonical coding (``counts[..., ::-1]``) so global REF/ALT exchange yields identical optimization paths,
    identifiability, and polish outcomes; fitted ALT-oriented parameters are then reflected back to the input
    coding. Kernels run on the caller's Numba team; independent sample fits use its ordered ``map_work``.
    """
    if not config.enabled:
        return None, ReadModelDecision(
            applied=False,
            selected=None,
            fallback_reason="calibration disabled",
            fold_observations=(),
            observations_used=0,
            high_depth_excluded=0,
        )
    alt_index = 0 if search_alleles_reversed else 1
    training, heldout, depth, alt, folds, high = histograms(counts, positions, config, alt_index=alt_index)
    report: dict[str, object] = dict(
        fold_observations=folds, observations_used=sum(folds), high_depth_excluded=high
    )
    if training.sum() == 0 or heldout.sum() == 0:
        return None, ReadModelDecision(
            applied=False,
            selected=None,
            fallback_reason="the training and held-out folds need calibration observations",
            **report,
        )
    try:
        shared = fits.fit_shared(training, depth, alt, config)
    except fits.SharedStationarityError as error:
        diagnostics = (
            fits.reflect_shared_diagnostics(error.diagnostics)
            if search_alleles_reversed and error.diagnostics is not None
            else error.diagnostics
        )
        return None, ReadModelDecision(
            applied=False,
            selected=None,
            fallback_reason=str(error),
            shared_fit_warning=None if diagnostics is None else diagnostics.reason,
            shared_fit_diagnostics=diagnostics,
            **report,
        )
    except (ValueError, RuntimeError) as error:
        return None, ReadModelDecision(
            applied=False, selected=None, fallback_reason=str(error), shared_fit_warning=str(error), **report
        )
    warning = shared.details.shared_fit_warning if isinstance(shared.details, SharedFitDetails) else None
    if warning is not None and isinstance(shared.details, SharedFitDetails):
        diagnostics = shared.details.shared_fit_diagnostics
        report.update(shared_fit_warning=warning, shared_fit_diagnostics=diagnostics)
    candidates = {fits.BINOMIAL: shared}
    complex_failure = None
    try:
        pooled = fits.fit_pooled_samples(training, depth, alt, shared, map_work=map_work)
        candidates[fits.SAMPLE_BINOMIAL] = pooled
        joint = fits.fit_joint(training, depth, alt, pooled, config)
        candidates[fits.SAMPLE_JOINT] = joint
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        complex_failure = str(error)
    blocks, exposure = block_scores(
        counts, positions, config, depth, alt, list(candidates.values()), alt_index=alt_index
    )
    scores = {name: (float(blocks[:, column].sum()), None) for column, name in enumerate(candidates)}
    selected, comparisons = select(blocks, list(candidates), config, exposure)
    if selected is not None and len(candidates) > 1:
        candidates = _bma_blend_selected(candidates, scores, selected)
    near = sum(abs(step["z"]) < _SELECTION_TIE_Z for step in comparisons if np.isfinite(step["z"]))
    tie_events = {
        "ev.read_model.select.band": dict(decisions=len(comparisons), inside_tie=int(near), wide=0, boundary=0)
    }
    if search_alleles_reversed:
        candidates = {name: fits.reflect_fit(fit) for name, fit in candidates.items()}
        if report.get("shared_fit_diagnostics") is not None:
            report["shared_fit_diagnostics"] = fits.reflect_shared_diagnostics(report["shared_fit_diagnostics"])
    common = dict(
        candidates=candidates,
        scores=scores,
        complex_fit_failure=complex_failure,
        tie_events=TieCounts(tuple(TieCount(kind, **values) for kind, values in tie_events.items())),
        comparisons=tuple(ReadModelComparison(**step) for step in comparisons),
        **report,
    )
    if selected is None:
        return None, ReadModelDecision(
            applied=False, selected=None, fallback_reason="no finite predictive fit", **common
        )
    return candidates[selected], ReadModelDecision(applied=True, selected=selected, fallback_reason=None, **common)


def _bma_blend_selected(
    candidates: dict[str, ReadModelFit],
    scores: dict[str, tuple[float, float | None]],
    selected: str,
) -> dict[str, ReadModelFit]:
    """Pseudo-BMA smooth model averaging of finite nested candidates on held-out predictive log-likelihood (D03-06).

    Computes exact Boltzmann weights ``w_m = exp(S_m - max S) / sum_k exp(S_k - max S)`` across finite candidates:
    when one model wins decisively (> 25 nats), ``w_selected == 1`` to < 1e-11 (unchanged); near ``gain == 0``
    the deployed ``(error_logit, balance_logit, heterozygote_inverse_concentration, mixing)`` transitions smoothly
    (C^infinity) without a discontinuity across the binomial / sample_binomial / sample_joint boundaries.
    """
    finite_names = [name for name in candidates if np.isfinite(scores[name][0])]
    if len(finite_names) <= 1 or selected not in finite_names:
        return candidates
    vals = np.array([float(scores[name][0]) for name in finite_names], dtype=np.float64)
    shifted = vals - float(vals.max())
    weights = np.exp(np.clip(shifted, -700.0, 0.0))
    weights /= float(weights.sum())
    sel_idx = finite_names.index(selected)
    if 1.0 - float(weights[sel_idx]) <= 1e-12:
        return candidates
    base = candidates[selected]
    e_logit = np.zeros_like(base.error_logit, dtype=np.float64)
    b_logit = np.zeros_like(base.balance_logit, dtype=np.float64)
    u_het = np.zeros(base.n_samples, dtype=np.float64)
    u_skew = np.zeros(base.n_samples, dtype=np.float64)
    inv_conc = 0.0
    for w, name in zip(weights, finite_names, strict=True):
        wf = float(w)
        if wf <= 0.0:
            continue
        model = candidates[name]
        e_logit += wf * np.asarray(model.error_logit, dtype=np.float64)
        b_logit += wf * np.asarray(model.balance_logit, dtype=np.float64)
        inv_conc += wf * float(model.heterozygote_inverse_concentration)
        uh, us = fits._mixing_to_sym(model.mixing[:, 0], model.mixing[:, 1])
        u_het += wf * np.asarray(uh, dtype=np.float64)
        u_skew += wf * np.asarray(us, dtype=np.float64)
    m0, m1 = fits._sym_to_mixing(u_het, u_skew)
    mixing = np.column_stack((m0, m1))
    log_conc = None if inv_conc <= 1e-16 else float(-np.log(inv_conc))
    blended = replace(
        base,
        error_logit=e_logit,
        balance_logit=b_logit,
        log_concentration=log_conc,
        mixing=mixing,
    )
    out = dict(candidates)
    out[selected] = blended
    return out


def _step(gains, config: ReadModelParameters):
    """(gain, SE, z, accepted) of one comparison over the stretches with admitted cells."""
    count = len(gains)
    gain = float(gains.sum())
    error = float(np.sqrt(count * gains.var(ddof=1))) if count > 1 else float("nan")
    if error > 0.0:
        z = gain / error
    elif error == 0.0:
        z = float("inf") if gain > 0.0 else (float("-inf") if gain < 0.0 else 0.0)
    else:
        z = float("nan")
    return gain, error, z, bool(count > 0 and gain > 0)


def select(blocks, names, config: ReadModelParameters, exposure=None):
    """(selected name, comparison steps) from per-stretch held-out scores ``blocks`` [B, len(names)] of the nested
    candidates ``names`` (simplest first) and the stretches' admitted cells ``exposure`` (stretches without any are
    left out). Each more complex candidate in turn is compared with the currently accepted one and replaces it when its
    total held-out gain G > 0 (a rejected candidate does not stop the later comparisons). Each step records
    SE = sqrt(B var(stretch gains)) over its B stretches and z = G / SE, an exposure-centred SE, sqrt(B/(B-1) sum((d_b - n_b g)^2)) with g = G / sum n_b, and how many of the
    leave-one-stretch-out decisions differ (sensitivity diagnostics; they decide nothing). None when the simplest
    candidate has no finite held-out score."""
    exposure = np.ones(len(blocks), np.int64) if exposure is None else np.asarray(exposure)
    used = exposure > 0
    blocks, exposure = blocks[used], exposure[used]
    totals = blocks.sum(axis=0)
    if not len(names) or not len(blocks) or not np.isfinite(totals[0]):
        return None, []
    current, steps = 0, []
    for nxt in range(1, len(names)):
        if not np.isfinite(totals[nxt]):
            continue
        gains = blocks[:, nxt] - blocks[:, current]
        gain, error, z, accepted = _step(gains, config)
        count = len(gains)
        if count > 1:
            per_cell = gain / float(exposure.sum())
            centred = float(np.sqrt(count / (count - 1) * np.sum((gains - exposure * per_cell) ** 2)))
        else:
            centred = float("nan")
        if count <= 1:
            flips = int(accepted) if count == 1 else 0
        else:
            loo = gain - gains
            abs_sum = float(np.abs(gains).sum())
            near = np.flatnonzero(np.abs(loo) <= 1e-12 * abs_sum) if abs_sum > 0.0 else np.empty(0, np.int64)
            if len(near):
                if len(near) <= 64:
                    for b in near.tolist():
                        loo[b] = float(np.delete(gains, b).sum())
                else:
                    prefix = np.concatenate(([0.0], np.cumsum(gains[:-1])))
                    suffix = np.concatenate((np.cumsum(gains[:0:-1])[::-1], [0.0]))
                    loo[near] = prefix[near] + suffix[near]
            flips = int(np.count_nonzero((loo > 0.0) != accepted))
        steps.append(
            dict(
                candidate=names[nxt],
                against=names[current],
                gain=gain,
                standard_error=error,
                blocks=count,
                z=z,
                accepted=accepted,
                exposure=float(exposure.sum()),
                largest_block_share=float(exposure.max() / exposure.sum()) if count else 0.0,
                exposure_centred_error=centred,
                leave_one_out_flips=int(flips),
            )
        )
        if accepted:
            current = nxt
    return names[current], steps


__all__ = ["ReadModelDecision", "histograms", "block_scores", "calibrate", "select"]
