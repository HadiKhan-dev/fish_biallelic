"""Completed-window bounds on the chromosome-averaged Mendelian exclusion e-value.

One FINISHED window/bet contributes P/(chromosomes * windows * bets) to
that average. Unfinished products never justify stopping; uncertified rows
finish the exact sum in its fixed reduction order. This is not a
maximum-window model.

Method: docs/methods/pedigree.md#full-marker-mendelian-exclusion-of-m0-and-m1-counts
"""

from __future__ import annotations

from collections.abc import Callable

import numba
import numpy as np
from numba import prange

from ...contracts.pedigree import ExclusionEvidence
from ...core.errors import InputError
from ...core.kernels import kernel
from . import exclusion
from .exclusion_parameters import ExclusionParameters
from .kernels.exclusion import OVERLOADS

MODEL = "completed-window-observation-exclusion-v4"  # 4.22 A11: cells mixed against the cohort law


def observation_words(observed):
    packed = np.packbits(observed, axis=1, bitorder="little")
    words = np.zeros((len(observed), (packed.shape[1] + 7) // 8), np.uint64)
    words.view(np.uint8)[:, : packed.shape[1]] = packed
    return words


@kernel(overloads=OVERLOADS["exclusion_bound._popcount"], cache=True, inline="always", nogil=True)
def _popcount(value):
    value -= (value >> np.uint64(1)) & np.uint64(0x5555555555555555)
    value = (value & np.uint64(0x3333333333333333)) + ((value >> np.uint64(2)) & np.uint64(0x3333333333333333))
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((value * np.uint64(0x0101010101010101)) >> np.uint64(56))


@kernel(overloads=OVERLOADS["exclusion_bound._observed_counts"], cache=True, parallel=True, nogil=True)
def _observed_counts(words, rows):
    result = np.zeros(len(rows), np.int64)
    for row in prange(len(rows)):
        a, b = rows[row]
        count = 0
        for word in range(words.shape[1]):
            count += _popcount(words[a, word] & words[b, word])
        result[row] = count
    return result


@kernel(overloads=OVERLOADS["exclusion_bound._completed_windows"], cache=True, parallel=True, nogil=True)
def _completed_windows(
    gl,
    observed,
    background,
    prediction_columns,
    predictions,
    prediction_sums,
    rates,
    rate_ranges,
    rows,
    starts,
    stops,
    start_index,
    original_window,
    bets,
    log_denominator,
    log_chromosomes,
    threshold,
    certifiable,
    allele_misread=0.0,
):
    """Window/bet log products of each dyad (rows [R, 2]) under the observation model: every site's ratio from the
    two samples' likelihoods gl [N, S, 3] mixed against cohort [S, 3] at their own rates [N] (exclusion._ratio).
    The ratio depends on the site's cohort law, so there is no cache over repeated likelihood patterns; dyads are
    independent and run in parallel."""
    lower = np.full(len(rows), -np.inf)
    visited = np.zeros(len(rows), np.int64)
    is_certificate = np.zeros(len(rows), np.bool_)
    eps = np.finfo(np.float64).eps
    for row in prange(len(rows)):
        a, b = rows[row]
        ea = rates[a]
        eb = rates[b]
        prefix = np.zeros(len(bets))
        absolute = np.zeros(len(bets))
        saved = np.empty((len(starts), len(bets)))
        completed = np.empty((len(bets), len(stops)))
        first = 0
        last = 0
        certified = False
        can_certify = certifiable[row]
        use_ranges = can_certify and len(rate_ranges) > 0
        if use_ranges:
            lo_a, hi_a = rate_ranges[a]
            lo_b, hi_b = rate_ranges[b]
        else:
            lo_a, hi_a, lo_b, hi_b = ea, ea, eb, eb
        for site in range(gl.shape[1] + 1):
            while first < len(starts) and starts[first] == site:
                saved[first] = prefix
                first += 1
            while last < len(stops) and stops[last] == site:
                for h in range(len(bets)):
                    value = prefix[h] - saved[start_index[last], h]
                    completed[h, original_window[last]] = value
                    if not can_certify:
                        continue
                    # Conservative allowance for prefix summation, subtraction,
                    # logarithms and the fixed positive-term reduction.
                    guard = (
                        64
                        * eps
                        * (site + len(stops) * len(bets) + 1)
                        * (absolute[h] + abs(value) + abs(log_denominator) + abs(log_chromosomes) + abs(threshold) + 1)
                    )
                    candidate = value - log_denominator - guard
                    if candidate - log_chromosomes - guard >= threshold:
                        lower[row] = candidate
                        certified = True
                        break
                last += 1
                if certified:
                    break
            if certified or site == gl.shape[1]:
                visited[row] = site
                break
            if not observed[a, site] or not observed[b, site]:
                continue
            bx, by = background[a, site], background[b, site]
            if len(prediction_columns):
                column = prediction_columns[site]
                if column >= 0:
                    own0 = np.float64(predictions[a, column, 0]) + predictions[b, column, 0]
                    own2 = np.float64(predictions[a, column, 1]) + predictions[b, column, 1]
                    q0 = (prediction_sums[column, 0] - own0) / (len(gl) - 2)
                    q2 = (prediction_sums[column, 1] - own2) / (len(gl) - 2)
                    q1 = max(0.0, (1.0 - q0) - q2)
                    bx = q0 * gl[a, site, 0] + q1 * gl[a, site, 1] + q2 * gl[a, site, 2]
                    by = q0 * gl[b, site, 0] + q1 * gl[b, site, 1] + q2 * gl[b, site, 2]
            x0, x1, x2 = gl[a, site]
            y0, y1, y2 = gl[b, site]
            if use_ranges:
                ratio = exclusion._range_ratio(x0, x1, x2, y0, y1, y2, bx, by, lo_a, hi_a, lo_b, hi_b, allele_misread)
            else:
                ratio = exclusion._ratio(x0, x1, x2, y0, y1, y2, bx, by, ea, eb, allele_misread)
            for h in range(len(bets)):
                value = exclusion._log_bet(ratio, bets[h])
                prefix[h] += value
                if can_certify:
                    absolute[h] += abs(value)
        is_certificate[row] = certified
        if not certified:
            # Every window has completed. Reduce in the declared bet/window
            # order, reproducing the reference float64 value without a rescan.
            combined = -np.inf
            for h in range(len(bets)):
                for window in range(len(stops)):
                    combined = np.logaddexp(combined, completed[h, window])
            lower[row] = combined - log_denominator
    return lower, visited, is_certificate


def _reciprocal_rows(dyads: np.ndarray, certifiable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First request row for each unordered dyad and flag, and the index restoring each directed row."""
    a, b = dyads.T
    # A swap preserves the numerator, the set of compatible products maximized in the denominator, and the
    # jointly observed mask. Keep the flag in the key for callers that supply per-row certification eligibility.
    keys = np.column_stack((np.minimum(a, b), np.maximum(a, b), certifiable))
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    # Preserve first occurrence order so batches still group neighbouring candidates.
    order = np.argsort(first)
    return first[order], np.argsort(order)[inverse.ravel()]


def score_contig(
    contig: str,
    likelihoods: np.ndarray,
    observed: np.ndarray,
    positions: np.ndarray,
    dyads: np.ndarray,
    config: ExclusionParameters,
    log_weight: float,
    sample_count: int,
    claim_threads: Callable[[], int | None] = lambda: None,
    *,
    background: np.ndarray,
    sample_rates: np.ndarray,
    sample_rate_profile: tuple[tuple[float, float], ...] = (),
    allele_misread: float = 0.0,
    certifiable: np.ndarray | None = None,
    painting_predictions: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[ExclusionEvidence, dict[str, int | float]]:
    """Bounded scorer with exact fallback; a certificate proves log w_k + log E_k >= threshold (``log_weight`` =
    log w_k, the contig's fixed weight in the genome e-value, DESIGN_417 D9).

    4.22 A11 (owner, 18 Nov; lab422/r4a): every site is scored under the observation model (exclusion._ratio), each
    cell mixed against the site's cohort genotype frequencies ``cohort`` [S, 3] at its sample's own outlier rate
    ``sample_rates`` [N] (the painting calibration's per-sample point estimates), with no replacement term and no
    floor. Painting predictions, where available and with at least three
    libraries, exclude both dyad members using the site sum. The evidence
    fallback excludes just the scored library. The per-site null assumptions
    are stated in exclusion._ratio; product calibration also requires a
    suitable conditional bound across sites. Eligibility is supplied by the
    caller for the numerical threshold-crossing certificate. Eligible rows
    use the sitewise lower envelope over both calibration rate ranges."""
    if not (np.isfinite(log_weight) and log_weight <= 0.0) or sample_count < 1:
        raise InputError("a finite log weight <= 0 and a positive sample count are required")
    rates = np.ascontiguousarray(sample_rates, dtype=np.float64)
    if rates.ndim != 1 or rates.shape[0] != likelihoods.shape[0]:
        raise InputError("per-sample outlier rates must cover every sample of the likelihoods")
    if not np.all((rates >= 0.0) & (rates < 1.0)):
        raise InputError("per-sample outlier rates are probabilities in [0, 1)")
    background = np.require(background, dtype=np.float64, requirements=("C", "W"))
    if background.shape != likelihoods.shape[:2]:
        raise InputError("exclusion background likelihoods must cover every evidence cell")
    if painting_predictions is None:
        columns = np.empty(0, dtype=np.int64)
        predictions = np.empty((0, 0, 2), dtype=np.float32)
        sums = np.empty((0, 2), dtype=np.float64)
    else:
        columns, predictions, sums = painting_predictions
    rates = rates.copy()
    ranges = np.array(sample_rate_profile, dtype=np.float64).reshape(-1, 2)
    if len(ranges) and (len(ranges) != len(rates) or
                        not np.all((0 <= ranges[:, 0]) & (ranges[:, 0] <= rates) &
                                   (rates <= ranges[:, 1]) & (ranges[:, 1] < 1))):
        raise InputError("exclusion rate ranges must contain each fitted rate and lie in [0, 1)")
    certifiable = (np.ones(len(dyads), dtype=np.bool_) if certifiable is None
                   else np.array(certifiable, dtype=np.bool_, order="C"))
    first, restore = _reciprocal_rows(dyads, certifiable)
    rows = np.array(dyads[first], dtype=np.int64, order="C")
    eligibility = certifiable[first]

    threshold = exclusion.log_threshold(sample_count, config.alpha)
    spans = exclusion.physical_windows(positions, config.window_widths_bp)
    starts = np.unique(spans[:, 0])
    order = np.argsort(spans[:, 1], kind="stable")
    stops = spans[order, 1]
    start_index = np.searchsorted(starts, spans[order, 0])
    bets = np.asarray(config.bet_sizes, dtype=np.float64)
    log_denominator = np.log(len(spans) * len(bets))
    lower = np.empty(len(rows))
    visited = np.empty(len(rows), np.int64)
    certified = np.empty(len(rows), np.bool_)
    claim_threads()
    words = observation_words(observed)
    jointly_observed = _observed_counts(words, rows)
    del words
    for start in range(0, len(rows), exclusion.DYAD_BATCH):
        claim_threads()
        stop = min(start + exclusion.DYAD_BATCH, len(rows))
        # Deal the batch's dyads round-robin over the team's contiguous prange blocks: neighbouring dyads (one child's
        # candidates) cost alike, and certificates make costs very unequal. Dyads are independent, so the values
        # do not depend on the dealing (scatter back by the same permutation).
        team = max(1, numba.get_num_threads())
        dealt = np.concatenate([np.arange(start + k, stop, team) for k in range(min(team, stop - start))])
        lower[dealt], visited[dealt], certified[dealt] = _completed_windows(
            likelihoods,
            observed,
            background,
            columns,
            predictions,
            sums,
            rates,
            ranges,
            rows[dealt],
            starts,
            stops,
            start_index,
            order,
            bets,
            log_denominator,
            -float(log_weight),
            threshold,
            eligibility[dealt],
            float(allele_misread),
        )
    upper = np.where(certified, np.inf, lower)
    work = dict(
        requested_dyads=len(dyads),
        dyads=len(rows),
        certified=int(certified.sum()),
        exact_fallback=int((~certified).sum()),
        certificate_visited_sites=int(visited.sum()),
        full_dyad_sites=int(len(rows) * len(positions)),
        packed_words=int(len(rows) * ((len(positions) + 63) // 64)),
        final_log_weight=float(log_weight),
        threshold=threshold,
    )
    return ExclusionEvidence(contig, dyads, lower[restore], jointly_observed[restore], len(positions), upper[restore],
                             log_weight=float(log_weight), certifiable=certifiable), work
