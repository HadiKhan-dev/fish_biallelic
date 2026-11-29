"""Independent foreign draws in the short-read P9 cell and held-path count fit."""
from math import exp, log, log1p

import numpy as np
from numba import njit, prange, types

from ...core.kernels import kernel
from ..shared.observation import misread_ordered
from .read_factor import configuration_weights
from .share_estimator import _B1, _B2, _F, _F1, _F2, _F3, _F4, _I, _I1, _pair_weights, _rescale, _switch

_I2 = types.int64[:, ::1]
_I3 = types.int64[:, :, ::1]
_SCORE_ARGS = (_F2, _F3, _B2, _F4, _F4, _F3, _F2, _F1, _F1)
_SCORE_TAIL = (_F, _I, _I, _F2, _F, _F2, _I3, _F1, _I1, _F1)
_STEP_ARGS = (_F3, _F3, _F2, _F, _F1, _F2)
_CENTER_ARGS = (_F3, _F3, _F3, _F3, _F3, _F1, _F1, _F3, _I, _I)
_BLANK_FLAGS = (types.literal(False), types.literal(True))


@kernel(overloads=((_F, _F, _F, _F),), cache=True, inline="always", nogil=True)
def wrong_probability(error, site_error, share, foreign_wrong):
    return (1.0 - share) * (error + site_error) + share * foreign_wrong


@njit(inline="always")
def log_count_ratio(right, wrong, anchor, risk):
    out = 0.0
    if right > 0:
        out += right * (log1p(-risk) - log1p(-anchor))
    if wrong > 0:
        out += wrong * (log(risk) - log(anchor))
    return out


@njit(inline="always")
def scaled(value, shift):
    return exp(log(value) + shift) if value > 0.0 else 0.0


@njit(inline="always")
def _logsumexp3(a, b, c):
    m = a
    if b > m:
        m = b
    if c > m:
        m = c
    if not np.isfinite(m):
        return -np.inf
    total = 0.0
    if a > -np.inf:
        total += exp(a - m)
    if b > -np.inf:
        total += exp(b - m)
    if c > -np.inf:
        total += exp(c - m)
    return m + log(total)


@kernel(overloads=((_F2, _B1, _F3, _F2, _F1, _F),), nogil=True, cache=True)
def count_tables(gl, seen, own, laws, raw_redraw, epsilon):
    """The evidence GL scale, retained own-class factors and separate raw redraw."""
    tables = np.zeros(own.shape)
    classes = own.shape[-1]
    for t in range(len(gl)):
        if not seen[t]:
            continue
        for config in range(4):
            genotype = (config + 1) // 2
            kept = (1.0 - epsilon) * gl[t, genotype]
            norm = 0.0
            for c in range(classes):
                norm += own[t, config, c] * laws[t, c]
            for c in range(classes):
                tables[t, config, c] = kept * (own[t, config, c] / norm if norm > 0.0 else 1.0)
    return tables, epsilon * raw_redraw


@njit(inline="always")
def two_shifts(ref, alt, anchor, error, share, donor, direction, rate):
    ref_risk = wrong_probability(error, rate if direction == 0 else 0.0, share, donor)
    alt_risk = wrong_probability(error, rate if direction == 1 else 0.0, share, 1.0 - donor)
    return log_count_ratio(ref, alt, anchor, ref_risk), log_count_ratio(alt, ref, anchor, alt_risk)


@kernel(overloads=(_SCORE_ARGS + (_F1,) + _SCORE_TAIL, _SCORE_ARGS + (_F2,) + _SCORE_TAIL),
        nogil=True, parallel=True, cache=True)
def score_window(alleles, gl, seen, own, transition, laws, raw_redraw, anchors, redraw,
                 shares, epsilon, lo, hi, scores, misread, foreign_alt, counts, errors, directions, rates):
    """Original P9 conditional window score on own states, with independent donor draws."""
    labels, sites = alleles.shape
    pairs = labels * labels
    classes = own.shape[-1]
    weights = np.empty((sites, 4, pairs))
    _pair_weights(alleles, weights, misread)
    for sample in prange(len(seen)):
        tables, raw = count_tables(gl[sample], seen[sample], own[sample], laws[sample], raw_redraw[sample], epsilon)
        state = np.empty((classes, 1, pairs))
        scratch = np.empty_like(state)
        sums = np.empty(labels)
        right = np.empty_like(state)
        left = np.empty_like(state)
        factors = np.empty((sites, classes, pairs))
        site_shift = np.zeros(sites)
        for index in range(len(shares)):
            share = shares[index] if shares.ndim == 1 else shares[index, sample]
            if np.isnan(share):
                scores[index, sample] = scores[0, sample]
                continue
            for t in range(sites):
                if not seen[sample, t]:
                    factors[t, :, :] = 1.0
                    site_shift[t] = 0.0
                    continue
                ref, alt = counts[sample, t]
                ref_shift, alt_shift = two_shifts(ref, alt, anchors[sample], errors[sample], share,
                                                  foreign_alt[sample, t], directions[t], rates[t])
                max_log = log(raw[t]) if raw[t] > 0.0 else -np.inf
                for c in range(classes):
                    if tables[t, 1, c] > 0.0:
                        v = log(tables[t, 1, c])
                        if v > max_log:
                            max_log = v
                    if tables[t, 2, c] > 0.0:
                        v = log(tables[t, 2, c])
                        if v > max_log:
                            max_log = v
                    if tables[t, 0, c] > 0.0:
                        v = log(tables[t, 0, c]) + ref_shift
                        if v > max_log:
                            max_log = v
                    if tables[t, 3, c] > 0.0:
                        v = log(tables[t, 3, c]) + alt_shift
                        if v > max_log:
                            max_log = v
                if not np.isfinite(max_log):
                    factors[t, :, :] = 0.0
                    site_shift[t] = 0.0
                    continue
                site_shift[t] = max_log
                raw_s = scaled(raw[t], -max_log)
                for c in range(classes):
                    t1 = scaled(tables[t, 1, c], -max_log)
                    t2 = scaled(tables[t, 2, c], -max_log)
                    ref_term = scaled(tables[t, 0, c], ref_shift - max_log)
                    alt_term = scaled(tables[t, 3, c], alt_shift - max_log)
                    for p in range(pairs):
                        factors[t, c, p] = (raw_s + weights[t, 1, p] * t1
                                             + weights[t, 2, p] * t2
                                             + weights[t, 0, p] * ref_term + weights[t, 3, p] * alt_term)
            for c in range(classes):
                state[c, 0, :] = laws[sample, 0, c] / pairs
            supported = True
            for t in range(lo):
                total = forward_step(state, scratch, transition[sample, t], redraw[t], sums, factors[t], False)
                if not total > 0.0:
                    supported = False
                    break
            left[:] = state
            state[:] = 1.0
            for t in range(sites - 1, hi - 1, -1):
                total = backward_step(state, scratch, transition[sample, t], redraw[t], sums, factors[t])
                if not total > 0.0:
                    supported = False
                    break
            right[:] = state
            scores[index, sample] = -np.inf
            if supported:
                numerator = center_score(left, right, state, scratch, transition[sample], redraw, sums,
                                         factors, lo, hi, False)
                denominator = center_score(left, right, state, scratch, transition[sample], redraw, sums,
                                           factors, lo, hi, True)
                if np.isfinite(numerator) and np.isfinite(denominator):
                    center_shift = 0.0
                    for t in range(lo, hi):
                        center_shift += site_shift[t]
                    scores[index, sample] = numerator + center_shift - denominator


@kernel(overloads=tuple(_STEP_ARGS + (flag,) for flag in _BLANK_FLAGS), nogil=True, cache=True)
def forward_step(state, scratch, transition, redraw, sums, factor, blank):
    if redraw > 0.0:
        _switch(state, redraw, 1, sums)
    classes, _, pairs = state.shape
    total = 0.0
    for c in range(classes):
        scratch[c, 0, :] = 0.0
        for source in range(classes):
            coefficient = transition[source, c]
            for p in range(pairs):
                scratch[c, 0, p] += coefficient * state[source, 0, p]
        for p in range(pairs):
            if not blank:
                scratch[c, 0, p] *= factor[c, p]
            total += scratch[c, 0, p]
    if total > 0.0:
        state[:] = scratch
        _rescale(state, total, 1)
    return total


@kernel(overloads=(_STEP_ARGS,), nogil=True, cache=True)
def backward_step(state, scratch, transition, redraw, sums, factor):
    classes, _, pairs = state.shape
    scratch[:] = 0.0
    for c in range(classes):
        for dest in range(classes):
            coefficient = transition[c, dest]
            for p in range(pairs):
                scratch[c, 0, p] += coefficient * state[dest, 0, p] * factor[dest, p]
    state[:] = scratch
    if redraw > 0.0:
        _switch(state, redraw, 1, sums)
    total = state.sum()
    if total > 0.0:
        _rescale(state, total, 1)
    return total


@kernel(overloads=tuple(_CENTER_ARGS + (flag,) for flag in _BLANK_FLAGS), nogil=True, cache=True)
def center_score(left, right, state, scratch, transition, redraw, sums, factors, lo, hi, blank):
    state[:] = left
    value = 0.0
    for t in range(lo, hi):
        total = forward_step(state, scratch, transition[t], redraw[t], sums, factors[t], blank)
        if not total > 0.0:
            return -np.inf
        value += log(total)
    close = (state * right).sum()
    return value + log(close) if close > 0.0 else -np.inf


@njit(inline="always")
def _count_cell(constant, ref_term, alt_term, ref, alt, foreign_alt, anchor, error, share, train, rates,
                bayes, cavity):
    """Write normalized count coefficients and directional likelihood ratios."""
    normalizer = constant + ref_term + alt_term
    if normalizer > 0.0 and ref + alt > 0:
        cavity[0] = constant / normalizer
        cavity[1] = ref_term / normalizer
        cavity[2] = alt_term / normalizer
        cavity[3] = ref
        cavity[4] = alt
        cavity[5] = foreign_alt
        if train:
            log_const = log(constant) if constant > 0.0 else -np.inf
            log_ref_base = log(ref_term) if ref_term > 0.0 else -np.inf
            log_alt_base = log(alt_term) if alt_term > 0.0 else -np.inf
            ref_risk = wrong_probability(error, 0.0, share, foreign_alt)
            alt_risk = wrong_probability(error, 0.0, share, 1.0 - foreign_alt)
            log_spike_ref = log_ref_base + log_count_ratio(ref, alt, anchor, ref_risk) if ref_term > 0.0 else -np.inf
            log_spike_alt = log_alt_base + log_count_ratio(alt, ref, anchor, alt_risk) if alt_term > 0.0 else -np.inf
            spike = _logsumexp3(log_const, log_spike_ref, log_spike_alt)
            for i in range(len(rates)):
                ref_risk = wrong_probability(error, rates[i], share, foreign_alt)
                alt_risk = wrong_probability(error, rates[i], share, 1.0 - foreign_alt)
                log_ref_i = log_ref_base + log_count_ratio(ref, alt, anchor, ref_risk) if ref_term > 0.0 else -np.inf
                log_alt_i = log_alt_base + log_count_ratio(alt, ref, anchor, alt_risk) if alt_term > 0.0 else -np.inf
                bayes[0, i] = _logsumexp3(log_const, log_spike_alt, log_ref_i) - spike
                bayes[1, i] = _logsumexp3(log_const, log_spike_ref, log_alt_i) - spike
        return True
    return False


@kernel(overloads=((_F2, _B1, _F1, _F, _F, _F, _F1, _I2, _F, types.int8[::1], _F1, types.boolean),),
        nogil=True, cache=True)
def homozygous_cells(gl, seen, raw_redraw, anchor, share, epsilon, foreign_alt, counts, error, called, rates, train):
    """Exact held-path cavity for a named homozygote with zero allele misread.

    Every attainable covering class gives the same binomial count law. The
    GL-normalized ratio is one, so the class cavity multiplies the retained
    likelihood and raw redraw by the same factor and cancels.
    """
    sites = len(gl)
    bayes = np.zeros((sites, 2, len(rates)))
    cavity = np.zeros((sites, 6))
    observed = np.zeros(sites, dtype=np.bool_)
    for t in range(sites):
        if not seen[t] or called[t] < 0:
            continue
        ref, alt = counts[t]
        ref_term = (1.0 - epsilon) * gl[t, 0] if called[t] == 0 else 0.0
        alt_term = (1.0 - epsilon) * gl[t, 2] if called[t] == 1 else 0.0
        observed[t] = _count_cell(epsilon * raw_redraw[t], ref_term, alt_term, ref, alt, foreign_alt[t],
                                  anchor, error, share, train, rates, bayes[t], cavity[t])
    return bayes, cavity, observed


@kernel(overloads=((_F2, _F2, _B1, _F3, _F3, _F2, _F1, _F, _F, _F, _F1, _I2, _F, _I1, _F1, _I2,
                          _B1, _F1, _I, _I, _F, types.boolean),), nogil=True, cache=True)
def held_window(alleles, gl, seen, own, transition, laws, raw_redraw, anchor, share, epsilon,
                foreign_alt, counts, error, directions, previous, path, usable, rates, lo, hi, misread, train):
    """Directional Bayes factors and reusable count terms conditional on the held own pair."""
    sites, _, classes = own.shape
    tables, raw = count_tables(gl, seen, own, laws, raw_redraw, epsilon)
    terms = np.empty((sites, classes, 3))
    factors = np.ones((sites, classes))
    for t in range(sites):
        if not seen[t]:
            continue
        x, y = path[t]
        w00, w01, w10, w11 = configuration_weights(
            alleles[x, t], alleles[y, t], x == y and x < len(alleles) - 1)
        weights = misread_ordered(w00, w01, w10, w11, misread)
        ref, alt = counts[t]
        ref_shift, alt_shift = two_shifts(ref, alt, anchor, error, share, foreign_alt[t],
                                          directions[t], previous[t])
        max_log = -np.inf
        for c in range(classes):
            t0 = raw[t] + weights[1] * tables[t, 1, c] + weights[2] * tables[t, 2, c]
            t1 = weights[0] * tables[t, 0, c]
            t2 = weights[3] * tables[t, 3, c]
            terms[t, c, 0] = t0
            terms[t, c, 1] = t1
            terms[t, c, 2] = t2
            if t0 > 0.0:
                v = log(t0)
                if v > max_log:
                    max_log = v
            if t1 > 0.0:
                v = log(t1) + ref_shift
                if v > max_log:
                    max_log = v
            if t2 > 0.0:
                v = log(t2) + alt_shift
                if v > max_log:
                    max_log = v
        if not np.isfinite(max_log):
            factors[t, :] = 0.0
        else:
            for c in range(classes):
                factors[t, c] = (scaled(terms[t, c, 0], -max_log)
                                  + scaled(terms[t, c, 1], ref_shift - max_log)
                                  + scaled(terms[t, c, 2], alt_shift - max_log))

    bayes = np.zeros((hi - lo, 2, len(rates)))
    cavity = np.zeros((hi - lo, 6))
    observed = np.zeros(hi - lo, dtype=np.bool_)
    forward = np.empty((hi - lo, classes))
    state = laws[0].copy()
    for t in range(hi):
        predicted = state @ transition[t]
        if t >= lo:
            forward[t - lo] = predicted
        state = predicted * factors[t]
        total = state.sum()
        if not total > 0.0:
            return bayes, cavity, observed
        state /= total
    state[:] = 1.0
    for t in range(sites - 1, lo - 1, -1):
        if t < hi and seen[t] and usable[t]:
            mass = forward[t - lo] * state
            constant = mass @ terms[t, :, 0].copy()
            ref_term = mass @ terms[t, :, 1].copy()
            alt_term = mass @ terms[t, :, 2].copy()
            ref, alt = counts[t]
            observed[t - lo] = _count_cell(
                constant, ref_term, alt_term, ref, alt, foreign_alt[t], anchor, error, share, train, rates,
                bayes[t - lo], cavity[t - lo],
            )
        state = transition[t] @ (state * factors[t])
        total = state.sum()
        if total > 0.0:
            state /= total
    return bayes, cavity, observed


def donor_alt(alleles, weights, misread, n_samples):
    """The native donor label draw marginalized to one observed ALT probability."""
    alt = np.einsum("slk,kl->sl", weights, alleles)
    observed = misread + (1.0 - 2.0 * misread) * alt
    # The window kernels take a writable contiguous array. Even a one-row
    # broadcast can be contiguous while retaining NumPy's read-only flag.
    return np.broadcast_to(observed, (n_samples, alleles.shape[1])).copy()
