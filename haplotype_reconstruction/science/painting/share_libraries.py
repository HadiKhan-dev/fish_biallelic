"""Empirical-Bayes foreign-read shares from the contig-pooled sample profiles."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .share_estimator import candidates, refine_profile

# The rev 3 spike-and-lognormal prior grid. Probabilities below the first P9 knot use its linear bracket.
_LOG_SHARE_LOW = np.log(1e-7)
_LOG_POINTS = 241
_LOG_SD_GRID = np.geomspace(0.02, 4.0, 40)
_SPIKE_GRID = np.array((0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9))


def _interpolate(profiles, share, grid, *, evaluated_shares=None):
    """Interpolate between evaluated knots without creating new likelihood extrema."""
    knots = np.asarray(candidates(grid) if evaluated_shares is None else evaluated_shares)
    first = grid[1]

    def axis(values):
        values = np.asarray(values, dtype=np.float64)
        # Linear in the first bracket, logarithmic at larger shares. Keep
        # the zero knot and every independently scored midpoint.
        return np.minimum(values / first, 1.0) + np.log(np.maximum(values / first, 1.0))

    return PchipInterpolator(axis(knots), profiles, axis=0)(axis(share))


def _prior(log_likelihood, shares, map_work):
    """Return posterior medians and the fitted prior, using only supported uncensored rows."""
    axis = np.log(shares)
    top = np.maximum(log_likelihood.max(axis=0), 0.0)
    likelihood = np.exp(log_likelihood.T - top[:, None])
    zero = np.exp(-top)
    displacement = axis[None, :] - axis[:, None]
    weights = np.gradient(axis)

    def fit_width(sigma):
        prior = np.exp(-0.5 * (displacement / sigma) ** 2) * weights
        prior /= prior.sum(axis=1, keepdims=True)
        slab = likelihood @ prior.T
        marginal = _SPIKE_GRID[:, None, None] * zero[None, :, None]
        marginal = marginal + (1.0 - _SPIKE_GRID[:, None, None]) * slab[None, :, :]
        score = np.log(np.maximum(marginal, 1e-300)).sum(axis=1)
        spike_index, centre = np.unravel_index(score.argmax(), score.shape)
        return float(score[spike_index, centre]), int(centre), int(spike_index), float(sigma), prior[centre]

    fits = map_work(fit_width, _LOG_SD_GRID)
    _, centre, spike_index, sigma, prior = max(fits, key=lambda fit: (fit[0], -fit[1], -fit[3], -fit[2]))
    spike = _SPIKE_GRID[spike_index]
    atom = spike * zero
    posterior = (1.0 - spike) * likelihood * prior
    cumulative = np.cumsum(posterior, axis=1) + atom[:, None]
    half = 0.5 * cumulative[:, -1]
    median_index = np.argmax(cumulative >= half[:, None], axis=1)
    medians = np.where(atom >= half, 0.0, shares[median_index])
    return medians, dict(log_mean=float(axis[centre]), log_sd=sigma, probability_zero=float(spike))


def eligible_pool(grid, knots, profiles, *, sample_windows=None, map_work=map):
    """Classify library profiles and maximise their uncensored operational pool."""
    supported = np.ptp(profiles, axis=0) > 0.0
    if sample_windows is not None:
        supported &= np.asarray(sample_windows) > 0
    mle = np.zeros(len(supported))

    def maximise(sample):
        return refine_profile(grid, knots, profiles[:, sample])[1]

    mle[supported] = list(map_work(maximise, np.flatnonzero(supported)))
    censored = supported & (mle == grid[-1])
    fitted = supported & ~censored
    pooled = profiles[:, fitted].sum(axis=1)
    operational = refine_profile(grid, knots, pooled)[1]
    return supported, censored, mle, operational


def library_profiles(profile, sample_windows, *, map_work=map):
    """Report library fits in sample order and fit the EB prior on the eligible rows."""
    grid = profile["grid"]
    profiles = np.asarray(profile["samples"])
    supported, censored, mle, operational = eligible_pool(
        grid, profile["shares"], profiles, sample_windows=sample_windows, map_work=map_work,
    )
    fitted = supported & ~censored
    medians = np.zeros(len(supported))
    gain = np.zeros(len(supported))
    prior = None
    if np.any(fitted):
        axis = np.geomspace(np.exp(_LOG_SHARE_LOW), grid[-1], _LOG_POINTS)
        medians[fitted], prior = _prior(_interpolate(profiles[:, fitted], axis, grid), axis, map_work)

        def score(sample):
            return float(_interpolate(profiles[:, sample:sample + 1], [medians[sample]], grid)[0, 0])

        gain[fitted] = list(map_work(score, np.flatnonzero(fitted)))
    libraries = tuple(
        dict(supported=bool(supported[i]), censored=bool(censored[i]), windows=int(sample_windows[i]),
             mle=float(mle[i]) if fitted[i] else None,
             lower_bound=float(grid[-1]) if censored[i] else None,
             estimate=float(medians[i]) if fitted[i] else None,
             log_likelihood_gain=float(gain[i]) if fitted[i] else None,
             operational_share=operational if fitted[i] else 0.0)
        for i in range(len(supported))
    )
    return dict(libraries=libraries, empirical_bayes_prior=prior, operational_share=operational)


def bracket_mask(peaks, n_samples, grid):
    """Request the adjacent P9 brackets for the last full and delete-contig peaks."""
    size = 2 * len(grid) - 1
    mask = np.zeros((size, n_samples), dtype=bool)
    mask[0] = True
    for fit in peaks:
        pooled, *individual = fit
        mask[max(0, 2 * pooled - 2):2 * pooled + 3] = True
        for sample, peak in enumerate(individual):
            mask[max(0, 2 * peak - 2):2 * peak + 3, sample] = True
    return mask


def bracket_gather(shards, profile, mask, *, map_work=map):
    """Refine certified library and pooled brackets, including the jackknife deletes."""
    grid, knots = tuple(profile["grid"]), tuple(profile["shares"])
    total = np.asarray(profile["samples"])
    support = np.asarray([shard["sample_windows"] for shard in shards])
    all_support = support.sum(axis=0) > 0
    requested = np.zeros_like(mask)
    grid_indices = np.arange(0, len(knots), 2)

    def peak(values, available):
        tested = grid_indices[available[::2]]
        index = tested[values[tested].argmax()] // 2
        lo, hi = max(0, index - 1), min(index + 1, len(grid) - 1)
        span = slice(2 * lo, 2 * hi + 1)
        needed = np.zeros_like(available)
        needed[span] = True
        # Expand around the best tested knot if an adjacent coarse knot is
        # missing. A strict local peak still leaves remote modes possible.
        # Certify it against every coarse knot used by the full-grid refiner.
        if available[span][::2].all():
            needed[::2] = True
            neighbours = grid_indices[lo:hi + 1]
            if np.count_nonzero(values[neighbours] == values[2 * index]) > 1:
                needed[:] = True
        if np.any(needed & ~available):
            return 0.0, int(index), needed
        return refine_profile(grid[lo:hi + 1], knots[span], values[span])[1], int(index), None

    def maximise(item):
        values, supported = item
        mle = np.zeros(len(supported))
        library_peaks = np.zeros(len(supported), dtype=int)
        fitted = np.zeros(len(supported), dtype=bool)
        missing = np.zeros_like(mask)
        for sample in np.flatnonzero(supported):
            available = mask[:, sample]
            column = values[:, sample]
            if not np.ptp(column[available]) > 0.0:
                missing[:, sample] = ~available
                continue
            estimate, index, needs = peak(column, available)
            if needs is not None:
                missing[needs, sample] = ~available[needs]
            mle[sample] = estimate
            library_peaks[sample] = index
            fitted[sample] = estimate != grid[-1]
        if missing.any():
            return 0.0, mle, library_peaks, missing
        pooled = values[:, fitted].sum(axis=1)
        available = mask[:, fitted].all(axis=1)
        estimate, index, needs = peak(pooled, available)
        if needs is not None:
            missing[needs] = ~mask[needs] & fitted
        return estimate, mle, np.r_[index, library_peaks], missing

    inputs = [(total, all_support)]
    for shard, windows in zip(shards, support, strict=True):
        if shard["supported"]:
            inputs.append((total - np.asarray(shard["rows"]), support.sum(axis=0) > windows))
        else:
            inputs.append((total, all_support))

    results = list(map_work(maximise, inputs))
    for _, _, _, missing in results:
        requested |= missing
    estimate, libraries, _, _ = results[0]
    if requested.any():
        return None, None, None, requested
    leave = np.asarray([np.r_[est, mle] for est, mle, _, _ in results[1:]])
    se = (np.sqrt((len(leave) - 1) * np.mean((leave - leave.mean(axis=0)) ** 2, axis=0))
          if len(leave) > 1 else np.zeros(len(libraries) + 1))
    return (estimate, tuple(map(float, libraries))), se, [p for _, _, p, _ in results], requested
