"""Held-path count estimate of the short-read foreign-read share.

A called read of a held named homozygote is wrong with probability

    p = (1 - f) (e0 + s) + f q

for the library's foreign-read share f and own error e0, the site's directional error s, and the probability q that a
foreign read shows the other allele (the painting's donor law through the allele misread channel). Each cell of the
count table is one (library, site) with its read counts, q and the weights of its held homozygotes and of the
outlier redraw (share_site_error.count_cells builds the table once, at share zero and the evidence own errors).

On that fixed table the fit alternates two steps until they agree, libraries first: every library's (e0, f) by
maximum likelihood, and every contig's directional site mixture (share_site_error.fit_mixture). The fitted own errors
and site rates then enter the P9 score of every library (score_shares), which gives the run's shares; the count
shares and their pooled value are reported beside them.
"""

from dataclasses import dataclass
from math import exp, inf, log, log1p, sqrt

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize, minimize_scalar

from ...core.kernels import kernel
from . import share_estimator, share_site_error
from .share_estimator import _B1, _F, _F1, _I1

# Cells per work chunk of the pooled likelihood (dimension-only: chunk sums are added per contig).
_POOL_CHUNK = 1 << 16
# Shares at which the pooled likelihood is tabulated per contig for the delete-one-contig jackknife.
_POOL_GRID = np.r_[0.0, np.geomspace(1e-7, share_estimator.SHARE_GRID[-1], 56)]
# Optimiser units of (own error, share): both of order one near their usual values.
_SCALES = np.array([0.001, 0.01])


@njit(inline="always")
def _log_ratio(right, wrong, anchor, risk):
    out = 0.0
    if right > 0.0:
        out += right * (log1p(-risk) - log1p(-anchor))
    if wrong > 0.0:
        out += wrong * (log(risk) - log(anchor))
    return out


@njit(inline="always")
def _log_sum3(a, b, c):
    top = max(a, max(b, c))
    if top == -inf:
        return -inf
    return top + log(exp(a - top) + exp(b - top) + exp(c - top))


@njit(inline="always")
def _cell(log_other, log_ref, log_alt, ref, alt, anchor, ref_risk, alt_risk):
    """Log likelihood of one cell and the posterior masses of its held REF and ALT homozygotes."""
    ref_term = log_ref + _log_ratio(ref, alt, anchor, ref_risk) if log_ref > -inf else -inf
    alt_term = log_alt + _log_ratio(alt, ref, anchor, alt_risk) if log_alt > -inf else -inf
    total = _log_sum3(log_other, ref_term, alt_term)
    ref_mass = exp(ref_term - total) if ref_term > -inf else 0.0
    alt_mass = exp(alt_term - total) if alt_term > -inf else 0.0
    return total, ref_mass, alt_mass


@kernel(overloads=((_I1, _I1, _F1, _F1, _F1, _F1, _F1, _F1, _F1, _I1, _F1, _F1, _B1, _F1),),
        parallel=True, nogil=True, cache=True)
def site_factors(order, bounds, log_other, log_ref, log_alt, ref, alt, donor, anchor, sample, error, share, train,
                 rates):
    """Per site of one contig: log Bayes factors [site, direction, rate] of a directional error at each grid rate
    against none, summed over the training libraries' cells; and whether any training cell covers the site.

    ``order[bounds[s]:bounds[s + 1]]`` lists the cells of site s. Direction 0 raises the wrong-read risk of held REF
    homozygotes (REF to ALT), direction 1 that of held ALT homozygotes."""
    n_sites, n_rates = len(bounds) - 1, len(rates)
    out = np.zeros((n_sites, 2, n_rates))
    used = np.zeros(n_sites, dtype=np.bool_)
    for s in prange(n_sites):
        for k in range(bounds[s], bounds[s + 1]):
            t = order[k]
            n = sample[t]
            if not train[n]:
                continue
            e, f, a, q = error[n], share[n], anchor[t], donor[t]
            base_ref = (1.0 - f) * e + f * q
            base_alt = (1.0 - f) * e + f * (1.0 - q)
            spike_ref = log_ref[t] + _log_ratio(ref[t], alt[t], a, base_ref) if log_ref[t] > -inf else -inf
            spike_alt = log_alt[t] + _log_ratio(alt[t], ref[t], a, base_alt) if log_alt[t] > -inf else -inf
            spike = _log_sum3(log_other[t], spike_ref, spike_alt)
            for i in range(n_rates):
                shift = (1.0 - f) * rates[i]
                ref_i = log_ref[t] + _log_ratio(ref[t], alt[t], a, base_ref + shift) if log_ref[t] > -inf else -inf
                alt_i = log_alt[t] + _log_ratio(alt[t], ref[t], a, base_alt + shift) if log_alt[t] > -inf else -inf
                out[s, 0, i] += _log_sum3(log_other[t], spike_alt, ref_i) - spike
                out[s, 1, i] += _log_sum3(log_other[t], spike_ref, alt_i) - spike
            used[s] = True
    return out, used


@kernel(overloads=((_I1, _I1, _F1, _F1, _F1, _F1, _F1, _F1, _F1, _F1, _F1, _F, _F),), nogil=True, cache=True)
def count_score(starts, stops, log_other, log_ref, log_alt, ref, alt, donor, anchor, ref_rate, alt_rate, error,
                share):
    """One library's count log likelihood over its cells on every contig (``starts[c]:stops[c]``), its derivatives in
    the own error and the share, and its own-read exposure (posterior held-homozygote reads times 1 - share)."""
    value = d_error = d_share = exposure = 0.0
    for c in range(len(starts)):
        for t in range(starts[c], stops[c]):
            own_ref, own_alt = error + ref_rate[t], error + alt_rate[t]
            ref_risk = (1.0 - share) * own_ref + share * donor[t]
            alt_risk = (1.0 - share) * own_alt + share * (1.0 - donor[t])
            total, ref_mass, alt_mass = _cell(log_other[t], log_ref[t], log_alt[t], ref[t], alt[t], anchor[t],
                                              ref_risk, alt_risk)
            value += total
            score_ref = ref_mass * (alt[t] / ref_risk - ref[t] / (1.0 - ref_risk))
            score_alt = alt_mass * (ref[t] / alt_risk - alt[t] / (1.0 - alt_risk))
            d_error += (1.0 - share) * (score_ref + score_alt)
            d_share += score_ref * (donor[t] - own_ref) + score_alt * (1.0 - donor[t] - own_alt)
            exposure += (ref_mass + alt_mass) * (ref[t] + alt[t]) * (1.0 - share)
    return value, d_error, d_share, exposure


@kernel(overloads=((_I1, _F1, _F1, _F1, _F1, _F1, _F1, _F1, _F1, _F1, _I1, _F1, _B1, _F),),
        parallel=True, nogil=True, cache=True)
def pooled_scores(chunks, log_other, log_ref, log_alt, ref, alt, donor, anchor, ref_rate, alt_rate, sample, error,
                  train, share):
    """Count log likelihood of the training libraries at one common share, their own errors held, summed within each
    chunk of cells ``chunks[k]:chunks[k + 1]``."""
    out = np.zeros(len(chunks) - 1)
    for k in prange(len(out)):
        total = 0.0
        for t in range(chunks[k], chunks[k + 1]):
            n = sample[t]
            if not train[n]:
                continue
            e = error[n]
            value, _, _ = _cell(log_other[t], log_ref[t], log_alt[t], ref[t], alt[t], anchor[t],
                                (1.0 - share) * (e + ref_rate[t]) + share * donor[t],
                                (1.0 - share) * (e + alt_rate[t]) + share * (1.0 - donor[t]))
            total += value
        out[k] = total
    return out


@dataclass(frozen=True)
class CountTable:
    """The run's count cells, contig-major and sample-major within a contig.

    Cell arrays have one entry per cell: the log weights of the outlier redraw and of the held REF and ALT
    homozygotes (normalised per cell; -inf for an absent term), the REF and ALT read counts, the foreign ALT
    probability, the library's evidence own error (the anchor of the weights), the sample and the site's index on its
    contig. ``offsets[c, n]:offsets[c, n + 1]`` are sample n's cells on contig c.
    """

    log_other: np.ndarray
    log_ref: np.ndarray
    log_alt: np.ndarray
    ref: np.ndarray
    alt: np.ndarray
    donor: np.ndarray
    anchor: np.ndarray
    sample: np.ndarray
    site: np.ndarray
    offsets: np.ndarray
    sites: tuple
    groups: tuple

    @property
    def cells(self):
        return np.diff(self.offsets, axis=1).sum(axis=0)


def table(contigs, n_samples):
    """Assemble the run's CountTable from ``(blocks, anchors, n_sites)`` per contig: ``blocks[n]`` is sample n's
    [cells, 7] array (redraw, REF and ALT weights, REF and ALT reads, foreign ALT probability, site index),
    ``anchors[n]`` its evidence own error on the contig."""
    sizes = np.array([[len(blocks[n]) if n in blocks else 0 for n in range(n_samples)] for blocks, _, _ in contigs],
                     dtype=np.int64).reshape(len(contigs), n_samples)
    offsets = np.zeros((len(contigs), n_samples + 1), dtype=np.int64)
    base = 0
    for c in range(len(contigs)):
        offsets[c, 0] = base
        offsets[c, 1:] = base + np.cumsum(sizes[c])
        base = int(offsets[c, -1])
    values = np.empty((base, 6))
    site = np.empty(base, dtype=np.int64)
    sample = np.empty(base, dtype=np.int64)
    anchor = np.empty(base)
    for c, (blocks, anchors, _) in enumerate(contigs):
        for n, block in blocks.items():
            first, stop = offsets[c, n], offsets[c, n + 1]
            values[first:stop] = block[:, :6]
            site[first:stop] = block[:, 6]
            sample[first:stop] = n
            anchor[first:stop] = anchors[n]
    groups = []
    for c, (_, _, n_sites) in enumerate(contigs):
        first, stop = offsets[c, 0], offsets[c, -1]
        # Stable order by site keeps each site's cells in sample order, so a site's sum has one evaluation order.
        order = np.argsort(site[first:stop], kind="stable") + first
        bounds = np.r_[0, np.cumsum(np.bincount(site[first:stop], minlength=n_sites))].astype(np.int64)
        groups.append((order, bounds))
    with np.errstate(divide="ignore"):
        logs = np.log(values[:, :3])
    return CountTable(
        np.ascontiguousarray(logs[:, 0]), np.ascontiguousarray(logs[:, 1]), np.ascontiguousarray(logs[:, 2]),
        np.ascontiguousarray(values[:, 3]), np.ascontiguousarray(values[:, 4]), np.ascontiguousarray(values[:, 5]),
        anchor, sample, site, offsets, tuple(int(n_sites) for _, _, n_sites in contigs), tuple(groups),
    )


def _library(cells, n, ref_rate, alt_rate, error, share, bounds, second_start):
    """Maximum of one library's count likelihood in (own error, share) inside its box, from the entering values and,
    on the first pass, from a second start on the other side of 0.6 % share at low error."""
    starts = np.ascontiguousarray(cells.offsets[:, n])
    stops = np.ascontiguousarray(cells.offsets[:, n + 1])

    def score(error, share):
        return count_score(starts, stops, cells.log_other, cells.log_ref, cells.log_alt, cells.ref, cells.alt,
                           cells.donor, cells.anchor, ref_rate, alt_rate, float(error), float(share))

    def objective(values):
        value, d_error, d_share, _ = score(*(values * _SCALES))
        return -value, -np.array([d_error, d_share]) * _SCALES

    lower, upper = np.asarray(bounds).T
    candidates = [np.array([error, share]) / _SCALES]
    if second_start:
        candidates.append(np.array([2e-5, 0.012 if share < 0.006 else 0.0]) / _SCALES)
    fits = sorted((minimize(objective, np.clip(start, lower, upper), method="L-BFGS-B", jac=True, bounds=bounds,
                            options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 120}) for start in candidates),
                  key=lambda fit: fit.fun)
    best = fits[0]
    error, share = (float(v) for v in best.x * _SCALES)
    value, _, _, exposure = score(error, share)
    return dict(own_error=error, count_share=share, own_read_exposure=float(exposure),
                at_floor=bool(best.x[0] == lower[0]), iterations=int(sum(fit.nit for fit in fits)),
                log_likelihood_gain=float(value - score(error, 0.0)[0]))


def _vertex(grid, values):
    """Share at the maximum of ``values`` on ``grid``, refined by the parabola through its neighbours."""
    k = int(np.argmax(values))
    if k == 0 or k == len(grid) - 1:
        return float(grid[k])
    x, y = grid[k - 1:k + 2], values[k - 1:k + 2]
    denominator = (x[0] - x[1]) * (x[0] - x[2]) * (x[1] - x[2])
    a = (x[2] * (y[1] - y[0]) + x[1] * (y[0] - y[2]) + x[0] * (y[2] - y[1])) / denominator
    b = (x[2] ** 2 * (y[0] - y[1]) + x[1] ** 2 * (y[2] - y[0]) + x[0] ** 2 * (y[1] - y[2])) / denominator
    return float(np.clip(-b / (2 * a), x[0], x[2])) if a < 0 else float(grid[k])


def _pooled(cells, ref_rate, alt_rate, error, train):
    """The common share maximising the training libraries' count likelihood with their own errors held, and its
    delete-one-contig jackknife standard error (0 with one contig)."""
    chunks, owner = [], []
    for c in range(len(cells.sites)):
        first, stop = int(cells.offsets[c, 0]), int(cells.offsets[c, -1])
        edges = list(range(first, stop, _POOL_CHUNK))
        chunks.extend(edges)
        owner.extend([c] * len(edges))
    chunks = np.asarray(chunks + [int(cells.offsets[-1, -1])], dtype=np.int64)
    owner = np.asarray(owner, dtype=np.int64)

    def by_contig(share):
        values = pooled_scores(chunks, cells.log_other, cells.log_ref, cells.log_alt, cells.ref, cells.alt,
                               cells.donor, cells.anchor, ref_rate, alt_rate, cells.sample, error, train, float(share))
        return np.bincount(owner, weights=values, minlength=len(cells.sites))

    profile = np.array([by_contig(share) for share in _POOL_GRID])
    total = profile.sum(axis=1)
    k = int(np.argmax(total))
    low, high = _POOL_GRID[max(k - 1, 0)], _POOL_GRID[min(k + 1, len(_POOL_GRID) - 1)]
    refined = minimize_scalar(lambda share: -by_contig(share).sum(), bounds=(low, high), method="bounded",
                              options={"xatol": 1e-10})
    estimate = float(refined.x) if -refined.fun > total[k] else float(_POOL_GRID[k])
    contigs = len(cells.sites)
    if contigs < 2:
        return estimate, 0.0
    deleted = np.array([_vertex(_POOL_GRID, total - profile[:, c]) for c in range(contigs)])
    return estimate, float(sqrt((contigs - 1) / contigs * np.sum((deleted - deleted.mean()) ** 2)))


def fit(cells, config, *, map_work=map):
    """Alternate the libraries' count fits and the contigs' site mixtures on the fixed table, then pool.

    A pass refits every library with cells from its entering values (the first from share zero and its evidence own
    error, with no site rates), marks the libraries at the grid ceiling as censored (they leave the site fit's
    training set and the pool), and refits every contig's site mixture at the new own errors and shares. The fit has settled when at
    most 1 % of the selected (site, direction) entries changed in a pass and no library entered or left the training
    set; it stops then, or after ``share_count_passes``. The fit supplies the own errors and site rates of the P9
    score (score_shares), which sets the run's shares; its own shares and their pooled value are reported.
    """
    n_samples = cells.offsets.shape[1] - 1
    have = cells.cells > 0
    rates = np.ascontiguousarray(config.share_site_error_rates, dtype=np.float64)
    top = share_estimator.SHARE_GRID[-1]
    bounds = [(config.share_site_error_e0_floor / _SCALES[0], config.share_site_error_e0_ceiling / _SCALES[0]),
              (0.0, top / _SCALES[1])]
    ref_rate, alt_rate = np.zeros(len(cells.ref)), np.zeros(len(cells.ref))
    weights = np.bincount(cells.sample, minlength=n_samples)
    error = np.where(have, np.bincount(cells.sample, weights=cells.anchor, minlength=n_samples) / np.maximum(weights, 1),
                     np.nan)
    share = np.zeros(n_samples)
    train = have.copy()
    contigs = range(len(cells.sites))

    def sites():
        # One parallel kernel call per contig; the contig mixtures then run side by side.
        factors = [site_factors(*cells.groups[c], cells.log_other, cells.log_ref, cells.log_alt, cells.ref, cells.alt,
                                cells.donor, cells.anchor, cells.sample, np.nan_to_num(error), share, train, rates)
                   for c in contigs]

        def one(c):
            values, used = factors[c]
            columns = np.flatnonzero(used)
            fitted = share_site_error.fit_mixture([(columns, values[used])], cells.sites[c], config)
            first, stop = cells.offsets[c, 0], cells.offsets[c, -1]
            site = cells.site[first:stop]
            ref_rate[first:stop] = np.where(fitted.direction[site] == 0, fitted.rate[site], 0.0)
            alt_rate[first:stop] = np.where(fitted.direction[site] == 1, fitted.rate[site], 0.0)
            return fitted

        return list(map_work(one, contigs))

    def selection(fits):
        return [set(zip(np.flatnonzero(f.rate > 0).tolist(), f.direction[f.rate > 0].tolist())) for f in fits]

    # The first pass fits the libraries with no site rates, as the shares of an uncorrected fit, and the site
    # mixtures then enter at those shares: a site fit at share zero would absorb a contaminated library's foreign
    # reads as site errors before any share could claim them.
    fits = ()
    selected = [set() for _ in contigs]
    libraries = np.flatnonzero(have)
    counts, history, settled, trained = {}, [], False, train
    for number in range(1, config.share_count_passes + 1):
        results = list(map_work(
            lambda n: _library(cells, int(n), ref_rate, alt_rate, error[n], share[n], bounds, number == 1), libraries,
        ))
        counts = dict(zip(libraries.tolist(), results, strict=True))
        previous = share.copy()
        for n, result in counts.items():
            error[n], share[n] = result["own_error"], result["count_share"]
        train = have & (share < top)
        fits = sites()
        now = selection(fits)
        changed = sum(len(a ^ b) for a, b in zip(selected, now, strict=True))
        before = sum(len(a) for a in selected)
        selected = now
        moved = np.abs(share - previous)[have]
        history.append(dict(number=number, largest_share_change=float(moved.max(initial=0.0)),
                            selected_sites=sum(len(a) for a in now), selection_changed=changed,
                            censored=int((have & ~train).sum())))
        settled = bool(changed <= 0.01 * max(before, 1) and np.array_equal(train, trained))
        trained = train
        if settled:
            break
    if train.any():
        pooled, pooled_se = _pooled(cells, ref_rate, alt_rate, np.nan_to_num(error), train)
    else:
        pooled, pooled_se = 0.0, 0.0
    return dict(pooled=pooled, pooled_se=pooled_se, passes=len(history), settled=settled, history=tuple(history),
                have=have, censored=have & ~train, counts=counts, sites=tuple(fits), cells=cells.cells)


def contig_cells(panels, evidence, config, genetic_map, *, epsilon, emission_builder, batch_samples, eligible,
                 scored_bins, map_work=map):
    """One contig's count cells (share_site_error.count_cells), the positions of their sites, and every library's
    evidence own error."""
    cells, positions = share_site_error.count_cells(
        panels, evidence, config, genetic_map, emission_builder, epsilon=epsilon, eligible=eligible,
        batch_samples=batch_samples, scored_bins=scored_bins, map_work=map_work,
    )
    return cells, positions, np.asarray(emission_builder.error_rate, dtype=np.float64)


def score_shares(panels, evidence, config, genetic_map, *, epsilon, emission_builder, batch_samples, scored_bins,
                 errors, site_payload, map_work=map):
    """One contig's P9 profile of every library over the share grid, on the windows of its scored runs, at the count
    fit's own errors (NaN: the evidence own error) and the contig's fitted site rates (None: no site fit)."""
    direction, rate = share_site_error.dense_rates(emission_builder.positions, site_payload)
    return share_estimator.score_contig(
        panels, evidence, config, genetic_map, epsilon=epsilon, emission_builder=emission_builder,
        batch_samples=batch_samples, map_windows=map_work, site_direction=direction, site_rate=rate,
        short_errors=errors, scored_bins=scored_bins, run_placed=True,
    )
