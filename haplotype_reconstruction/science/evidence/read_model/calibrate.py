"""Held-out read-model calibration of one contig and the application of the selected model.

Every kept site enters per-sample histograms of (depth, ALT count) cells with depth 1..``maximum_fit_depth``,
split into four physical folds by ``fold_window_bp`` windows: folds 0/1 train, folds 2/3 are held out. When those
fixed physical cycles place every site on one side (contigs shorter than two fold windows, e.g. ``< 2 Mb`` at the
1 Mb default), the contig's physical span is split symmetrically into outer held-out quarters and inner training
quarters (``H | T | T | H``: two physically separated held-out stretches of equal span and one central training half,
invariant under chromosome mirroring and ``0/1`` REF/ALT exchange; if an interior physical gap leaves that middle
half empty across at least three sites, the same palindromic quarter rule applies to site order rank). The nested
candidates of ``fit.py`` are fitted on the training folds. Each more complex candidate in turn replaces the currently
accepted one when its held-out log-likelihood gain over it is positive (the held-out gain is an unbiased estimate of
the predictive difference; a model choice, not a release, so the error budget of a released call does not apply). The
standard error of the gain over the held-out stretches with admitted cells (the folds 2/3 of each four-window cycle,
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

import numpy as np
from numba import prange, types

from haplotype_reconstruction.contracts.evidence import (
    ReadModelComparison,
    ReadModelDecision,
    ReadModelFit,
    SharedFitDetails,
)
from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.ties import TieCount, TieCounts

from . import fit as fits
from .parameters import (
    CALIBRATION_SELECTION_TIE_Z as _SELECTION_TIE_Z,
)
from .parameters import (
    CALIBRATION_TRAIN_FOLDS as _TRAIN_FOLDS,
)
from .parameters import ReadModelParameters

def _fold_assignment(positions, config: ReadModelParameters) -> tuple[np.ndarray, np.ndarray]:
    """(training_mask bool[L], held_stretch int64[L]) for one contig's kept sites.

    Uses fixed four-window physical cycles ``(pos // fold_window_bp) % 4 < 2`` whenever both training and
    held-out halves are non-empty. When standard cycles place every site on one side (e.g. a ``< 2 Mb`` contig
    under the 1 Mb default), splits the contig's physical span ``[p_lo, p_hi]`` into palindromic quarters
    ``H | T | T | H``: outer quarters ``4 * (pos - p_lo) < span`` (stretch 0) and ``4 * (p_hi - pos) < span``
    (stretch 1) are held out, and the central half trains. If an interior gap leaves the middle half empty over a
    positive span with at least 3 sites, applies the same palindromic quarter rule to site-order rank. Both
    fallback splits are exact under chromosome mirroring (``p -> P - p``) and ``0/1`` REF/ALT exchange.
    """
    pos = np.asarray(positions, dtype=np.int64)
    n = len(pos)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)
    window = int(config.fold_window_bp)
    training = (pos // window) % 4 < _TRAIN_FOLDS
    if training.any() and (~training).any():
        stretch = np.where(training, -1, pos // (4 * window)).astype(np.int64, copy=False)
        return training, stretch
    p_lo = int(pos.min())
    p_hi = int(pos.max())
    span = p_hi - p_lo
    if span <= 0:
        return training, np.where(training, -1, 0).astype(np.int64, copy=False)
    held_left = 4 * (pos - p_lo) < span
    held_right = 4 * (p_hi - pos) < span
    fallback_train = ~(held_left | held_right)
    if fallback_train.any() and (held_left | held_right).any():
        stretch = np.where(held_left, 0, np.where(held_right, 1, -1)).astype(np.int64, copy=False)
        return fallback_train, stretch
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
    return training, np.where(training, -1, 0).astype(np.int64, copy=False)


def histograms(counts, positions, config: ReadModelParameters):
    """Per-sample histograms over the observed (depth, ALT) cells of every kept site, built one sample at a time.

    Returns (training float64[N, C], held-out float64[N, C], depth int64[C], alt int64[C],
    observations_used, high_depth_excluded); C = cells with depth 1..maximum_fit_depth seen anywhere.
    """
    width = config.maximum_fit_depth + 1
    training_sites, _ = _fold_assignment(positions, config)
    result = np.zeros((2, len(counts), width * width), np.float64)
    used = high = 0
    for sample in range(len(counts)):
        depth = counts[sample].sum(axis=1, dtype=np.int64)
        admitted = (depth > 0) & (depth <= config.maximum_fit_depth)
        used += int(admitted.sum())
        high += int((depth > config.maximum_fit_depth).sum())
        key = depth * width + counts[sample, :, 1]
        result[0, sample] = np.bincount(key[admitted & training_sites], minlength=width * width)
        result[1, sample] = np.bincount(key[admitted & ~training_sites], minlength=width * width)
    d, a = np.divmod(np.arange(width * width), width)
    valid = (d > 0) & (a <= d) & (result.sum(axis=(0, 1)) > 0)
    return result[0][:, valid], result[1][:, valid], d[valid], a[valid], used, high


def block_scores(counts, positions, config: ReadModelParameters, depth, alt, models):
    """(float64[B, len(models)], int64[B]): held-out log likelihood of each held-out stretch (folds 2/3 of one
    four-window cycle, or the two outer held-out quarters on short contigs) under each model, and the stretch's
    admitted held-out cells (its exposure; 0 for a stretch whose sites have no admitted cell); rows in position order.
    Built one sample at a time from per-cell tables."""
    training_sites, stretch = _fold_assignment(positions, config)
    held = np.flatnonzero(~training_sites)
    if not len(held):
        return np.zeros((0, len(models))), np.zeros(0, np.int64)
    _, block = np.unique(stretch[held], return_inverse=True)
    blocks = int(block.max(axis=0)) + 1
    width = config.maximum_fit_depth + 1
    lookup = np.full(width * width, -1, np.int64)
    lookup[np.asarray(depth) * width + np.asarray(alt)] = np.arange(len(depth))
    tables = [fits.log_predictive(model, depth, alt) for model in models]
    out = np.zeros((blocks, len(models)))
    exposure = np.zeros(blocks, np.int64)
    for sample in range(len(counts)):
        sample_depth = counts[sample, held].sum(axis=1, dtype=np.int64)
        admitted = (sample_depth > 0) & (sample_depth <= config.maximum_fit_depth)
        cell = lookup[sample_depth[admitted] * width + counts[sample, held, 1][admitted]]
        exposure += np.bincount(block[admitted], minlength=blocks)
        for column, table in enumerate(tables):
            out[:, column] += np.bincount(block[admitted], weights=table[sample, cell], minlength=blocks)
    return out, exposure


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
    if search_alleles_reversed:
        counts = counts[..., ::-1]
    training, heldout, depth, alt, used, high = histograms(counts, positions, config)
    report: dict[str, object] = dict(
        fold_observations=(int(training.sum()), int(heldout.sum())), observations_used=used, high_depth_excluded=high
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
    blocks, exposure = block_scores(counts, positions, config, depth, alt, list(candidates.values()))
    scores = {name: (float(blocks[:, column].sum()), None) for column, name in enumerate(candidates)}
    selected, comparisons = select(blocks, list(candidates), config, exposure)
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


def _step(gains, config: ReadModelParameters):
    """(gain, SE, z, accepted) of one comparison over the stretches with admitted cells."""
    count = len(gains)
    gain = float(gains.sum())
    error = float(np.sqrt(count * gains.var(ddof=1))) if count > 1 else float("nan")
    z = gain / error if error > 0 else (float("inf") if gain > 0 else 0.0)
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
    if not len(names) or not np.isfinite(totals[0]):
        return None, []
    current, steps = 0, []
    for nxt in range(1, len(names)):
        if not np.isfinite(totals[nxt]):
            continue
        gains = blocks[:, nxt] - blocks[:, current]
        gain, error, z, accepted = _step(gains, config)
        count = len(gains)
        if count > 1:
            per_cell = gain / max(1, int(exposure.sum()))
            centred = float(np.sqrt(count / (count - 1) * np.sum((gains - exposure * per_cell) ** 2)))
        else:
            centred = float("nan")
        flips = sum(_step(np.delete(gains, b), config)[3] != accepted for b in range(count))
        steps.append(
            dict(
                candidate=names[nxt],
                against=names[current],
                gain=gain,
                standard_error=error,
                blocks=count,
                z=z,
                accepted=accepted,
                exposure=int(exposure.sum()),
                largest_block_share=float(exposure.max() / exposure.sum()) if count else 0.0,
                exposure_centred_error=centred,
                leave_one_out_flips=int(flips),
            )
        )
        if accepted:
            current = nxt
    return names[current], steps


@kernel(overloads=((types.Array(types.int32, 3, "C", readonly=True),),), cache=True, parallel=True, nogil=True)
def maximum_depth(counts):
    n, length = counts.shape[:2]
    per_sample = np.zeros(n, np.int64)
    for sample in prange(n):
        deepest = 0
        for site in range(length):
            depth = counts[sample, site, 0] + counts[sample, site, 1]
            if depth > deepest:
                deepest = depth
        per_sample[sample] = deepest
    return per_sample.max() if n else 0


__all__ = ["ReadModelDecision", "histograms", "block_scores", "calibrate", "select", "maximum_depth"]
