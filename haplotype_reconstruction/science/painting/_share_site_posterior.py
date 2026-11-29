"""Site-rate likelihoods conditional on a fixed P9 own-label path."""

import numpy as np
from numba import types

from ...core.kernels import kernel
from ..shared.observation import misread_ordered
from .read_factor import configuration_weights
from .share_estimator import _B1, _F, _F1, _F2, _F3, _I, _I1, _site_tables


_I2 = types.int64[:, ::1]


@kernel(overloads=((_F2, _F2, _F1, _F, _F, _F, _F2, _F2),),
        cache=True, inline="always", nogil=True)
def _predict(state, transition, donor_weights, survival, absent, depth_occupied, moved, predicted):
    """Transport the own classes and apply the P9 foreign survival and arrival step."""
    classes, active = state.shape
    for c in range(classes):
        for f in range(active):
            mass = 0.0
            for source in range(classes):
                mass += transition[source, c] * state[source, f]
            moved[c, f] = mass
        renewal = moved[c, 0]
        for f in range(1, active):
            renewal += (1.0 - survival) * moved[c, f]
        predicted[c, 0] = absent * renewal
        for f in range(1, active):
            predicted[c, f] = survival * moved[c, f] + depth_occupied * donor_weights[f - 1] * renewal


@kernel(overloads=((_F2, _F2, _F2, _F1, _F, _F, _F2),), cache=True, inline="always", nogil=True)
def _backstep(message, factor, transition, donor_weights, survival, absent, moved):
    """The adjoint of prediction and emission on the held own-label path."""
    classes, active = message.shape
    for c in range(classes):
        renewal = absent * message[c, 0] * factor[c, 0]
        for f in range(1, active):
            renewal += (1.0 - absent) * donor_weights[f - 1] * message[c, f] * factor[c, f]
        moved[c, 0] = renewal
        for f in range(1, active):
            moved[c, f] = (1.0 - survival) * renewal + survival * message[c, f] * factor[c, f]
    total = 0.0
    for c in range(classes):
        for f in range(active):
            mass = 0.0
            for dest in range(classes):
                mass += transition[c, dest] * moved[dest, f]
            message[c, f] = mass
            total += mass
    if total > 0.0:
        message /= total


@kernel(overloads=((_F2, _F1, _F1, _I, _I, _F, _F1, _I, _F3, _F3, _F3),),
        cache=True, inline="always", nogil=True)
def _split(coeff, scalar, weights, first, second, loss, donor, background, own, removed_ref, removed_alt):
    """Separate full and removed retained-homozygote counts for any P9 state."""
    classes, active, _ = own.shape
    for c in range(classes):
        for f in range(active):
            # A named donor matching either own label uses the own factor.
            ind = f > 0 and (f - 1 == background or (f - 1 != first and f - 1 != second))
            replace_read = 1.0 - loss if ind else 0.0
            q = donor[f - 1] if ind else 0.0
            for d in range(2):
                w = weights[3 * d]
                own[c, f, d] = w * (scalar[1 + d] + (1.0 - replace_read) * coeff[2 + d, c])
                removed_ref[c, f, d] = w * replace_read * (1.0 - q) * coeff[4 + 2 * d, c]
                removed_alt[c, f, d] = w * replace_read * q * coeff[5 + 2 * d, c]


@kernel(overloads=((_F2, _F2, _F3, _F3, _F3, _F3, _F2, _F1, _B1, _F1, _F, _F, _F, _F, _F, _F2,
                    _I2, _B1, _I2, _I1, _F2, _F1, _I, _I, _F),), cache=True, nogil=True)
def window_bayes(alleles, gl, raw_own, raw_ref, raw_alt, transition, laws, raw_redraw, seen, survival,
                 error, covering, share, loss, epsilon, donor_weights, path, usable, counts, direction,
                 shifts, rates, lo, hi, misread):
    """Compare spike and candidate rates with P9 flank-conditioned state weights.

    The held own path removes switches from the conditional state law. The left
    flank supplies the joint own-depth and foreign state. The right flank closes
    the target with a fresh foreign occupancy, as in P9. At each target the
    state weights exclude the site's count factor so it can be changed exactly.
    Return log ratios, expected independent foreign wrong reads in the current
    model by direction, and the supported homozygous cells.
    """
    labels, sites = alleles.shape
    classes = raw_own.shape[2]
    depth = 2.0 * share * covering
    absence = np.exp(-depth)
    active = 1 if depth == 0.0 else labels + 1
    coefficients = np.empty((sites, 8, classes))
    scalars = np.empty((sites, 3))
    donor = np.empty((sites, labels))
    _site_tables(raw_own, raw_ref, raw_alt, laws, gl, raw_redraw, seen, alleles, error, epsilon,
                 misread, coefficients, scalars, donor, np.empty(0, dtype=np.int64), np.empty((0, 3)))
    weights = np.empty((sites, 4))
    terms = np.empty((classes, active, 2))
    removed_ref = np.empty_like(terms)
    removed_alt = np.empty_like(terms)
    factors = np.ones((sites, classes, active))
    absent = np.exp(-depth * (1.0 - survival))
    for t in range(sites):
        if not seen[t]:
            continue
        x, y = path[t]
        w00, w01, w10, w11 = configuration_weights(alleles[x, t], alleles[y, t], x == y and x < labels - 1)
        weights[t] = misread_ordered(w00, w01, w10, w11, misread)
        _split(coefficients[t], scalars[t], weights[t], x, y, loss, donor[t], labels - 1,
               terms, removed_ref, removed_alt)
        for c in range(classes):
            shared = (scalars[t, 0] + weights[t, 1] * coefficients[t, 0, c]
                      + weights[t, 2] * coefficients[t, 1, c])
            for f in range(active):
                factors[t, c, f] = shared
                for d in range(2):
                    full_scale = ref_scale = alt_scale = 1.0
                    if len(direction) and direction[t] == d:
                        full, ref, alt = shifts[t]
                        full_scale, ref_scale, alt_scale = np.exp(full), np.exp(full - ref), np.exp(full - alt)
                    shared_count = (full_scale * terms[c, f, d] + ref_scale * removed_ref[c, f, d]
                                    + alt_scale * removed_alt[c, f, d])
                    factors[t, c, f] += shared_count

    bayes = np.zeros((hi - lo, 2, len(rates)))
    expected_wrong = np.zeros((hi - lo, 2))
    observed = np.zeros(hi - lo, dtype=np.bool_)
    state = np.empty((classes, active))
    moved = np.empty_like(state)
    predicted = np.empty_like(state)
    forward = np.empty((hi - lo, classes, active))
    for c in range(classes):
        state[c, 0] = absence * laws[0, c]
        for f in range(1, active):
            state[c, f] = (1.0 - absence) * laws[0, c] * donor_weights[0, f - 1]
    for t in range(hi):
        _predict(state, transition[t], donor_weights[t], survival[t], absent[t], 1.0 - absent[t],
                 moved, predicted)
        if t >= lo:
            forward[t - lo] = predicted
        state[:, :] = predicted * factors[t]
        total = state.sum()
        if total <= 0.0:
            return bayes, expected_wrong, observed
        state /= total

    state[:, :] = 1.0
    for t in range(sites - 1, hi - 1, -1):
        _backstep(state, factors[t], transition[t], donor_weights[t], survival[t], absent[t], moved)
    if hi < sites:
        for c in range(classes):
            right = absence * state[c, 0]
            for f in range(1, active):
                right += (1.0 - absence) * donor_weights[hi, f - 1] * state[c, f]
            state[c, :] = right

    for t in range(hi - 1, lo - 1, -1):
        if seen[t] and usable[t]:
            x, y = path[t]
            _split(coefficients[t], scalars[t], weights[t], x, y, loss, donor[t], labels - 1,
                   terms, removed_ref, removed_alt)
            constant = 0.0
            base = np.zeros((2, 3))
            current = 0.0
            for c in range(classes):
                shared = (scalars[t, 0] + weights[t, 1] * coefficients[t, 0, c]
                          + weights[t, 2] * coefficients[t, 1, c])
                for f in range(active):
                    mass = forward[t - lo, c, f] * state[c, f]
                    constant += mass * shared
                    current += mass * factors[t, c, f]
                    for d in range(2):
                        base[d, 0] += mass * terms[c, f, d]
                        base[d, 1] += mass * removed_ref[c, f, d]
                        base[d, 2] += mass * removed_alt[c, f, d]
            spike = constant + base.sum()
            if spike > 0.0 and current > 0.0:
                observed[t - lo] = True
                for d in range(2):
                    wrong = 2 - d
                    adjustment = 0.0
                    if len(direction) and direction[t] == d:
                        adjustment = shifts[t, 0] - shifts[t, wrong]
                    expected_wrong[t - lo, d] = base[d, wrong] * np.exp(adjustment) / current
                    other = constant + base[1 - d].sum()
                    for i in range(len(rates)):
                        minor = np.log(error + rates[i]) - np.log(error)
                        major = np.log1p(-error - rates[i]) - np.log1p(-error)
                        ref, alt = (major, minor) if d == 0 else (minor, major)
                        full = counts[t, 0] * ref + counts[t, 1] * alt
                        value = (other + base[d, 0] * np.exp(full) + base[d, 1] * np.exp(full - ref)
                                 + base[d, 2] * np.exp(full - alt))
                        bayes[t - lo, d, i] = np.log(value) - np.log(spike)
        _backstep(state, factors[t], transition[t], donor_weights[t], survival[t], absent[t], moved)
    return bayes, expected_wrong, observed
