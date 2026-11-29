"""Block-sampled P9 profile for the run-wide foreign-read fraction.

Each sampled reference window is scored under the painting's own copy chain: an ordered label pair whose tracks
jump at the painting's starting rate (painting.transitions, PaintingParameters.initial_switch_rate), conditioned on
``PaintingParameters.share_flank_windows`` reference windows of flank on each side scored at the same share, with
foreign occupancy carried from the left flank and renewed at the right edge (docs/methods/painting.md,
"Estimating the foreign-read share").
"""

from dataclasses import replace
from math import fsum, sqrt
from threading import Lock

import numpy as np
from numba import prange, types

from ...core.digest import array_digest
from ...core.kernels import bounded_team, kernel
from ..shared import reads
from ..shared.cohort import gather_laws
from ..shared.observation import background_likelihoods, misread_ordered
from .emissions import gather_sites
from .parameters import READ_TABLE_CACHE_BYTES
from .read_factor import configuration_weights
from .run import decoding_grid
from .transitions import switch_probabilities

SHARE_GRID = (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
# Most scored reference windows per contig.
SHARE_WINDOWS_PER_CONTIG = 48
# Consecutive reference bins per scored run of a sampled panel. The count cells of a run share their span tables, and
# every scored window lies in a run with its flanks, so its sites carry the fitted site rates. Longer runs cost less
# per bin; shorter ones spread the sample more evenly along the contig.
COUNT_RUN_BINS = 16
# Most scored windows per scored run. The window tables are the P9 score's main cost, so this bounds it: two windows
# per run of 16 bins give the 22-contig TroMau cross 220 windows in the run.
SHARE_WINDOWS_PER_RUN = 2
# The chr1 and chr8 TroMau probes each retained about 1.04 GiB for 116 samples.
# Larger contigs can build their own window parts on demand below this resident limit.
_SHORT_PARTS_BYTES = 2 << 30

_F1 = types.float64[::1]
_F2 = types.float64[:, ::1]
_F3 = types.float64[:, :, ::1]
_F4 = types.float64[:, :, :, ::1]
_B1 = types.boolean[::1]
_B2 = types.boolean[:, ::1]
_I1 = types.int64[::1]
_I = types.int64
_F = types.float64


def _midpoint(low, high):
    return sqrt(low * high) if low else high / 2


def candidates(grid=SHARE_GRID):
    """Grid knots plus one scatterable interior evaluation per bracket."""
    return tuple(sorted((*grid, *(_midpoint(lo, hi) for lo, hi in zip(grid[:-1], grid[1:], strict=True)))))


def refine_profile(grid, shares, profile):
    """Golden-section maximum of the pooled local quadratic through the sampled bracket.

    Use log share away from zero, and linear share on the interval touching zero.
    All evaluations of the read likelihood are independently scatterable. The
    enclosing grid knots and an evaluated midpoint supply each quadratic.
    """
    values = dict(zip(shares, profile, strict=True))
    index = max(range(len(grid)), key=lambda i: (values[grid[i]], -grid[i]))
    peak = grid[index]
    best = (values[peak], -peak)
    ratio = (sqrt(5.0) - 1.0) / 2.0
    for i in range(max(0, index - 1), min(index + 1, len(grid) - 1)):
        low, high = grid[i:i + 2]
        middle = _midpoint(low, high)
        # The midpoint is 1/2 on the scaled search axis.
        left, mid, right = values[low], values[middle], values[high]

        slope = 4 * mid - 3 * left - right
        curvature = 2 * left - 4 * mid + 2 * right

        def score(x, base=left, linear=slope, quadratic=curvature):
            return base + x * (linear + x * quadratic)

        a, b = 0.0, 1.0
        for _ in range(24):
            c, d = b - ratio * (b - a), a + ratio * (b - a)
            if score(c) < score(d):
                a = c
            else:
                b = d
        x = (a + b) / 2.0
        share = low * (high / low) ** x if low else high * x
        best = max(best, (score(x), -share), (mid, -middle))
    return peak, -best[1]


def pool_profiles(rows, n_samples, grid=SHARE_GRID):
    """Sum the contig shards by their fixed sample axis before selecting the share."""
    shares = candidates(grid)
    totals = tuple(
        tuple(fsum(row[i][s] for row in rows) for s in range(n_samples))
        for i in range(len(shares))
    )
    pooled = tuple(fsum(row) for row in totals)
    peak, estimate = refine_profile(grid, shares, pooled)
    return dict(estimate=estimate, grid_peak=peak, grid=grid, shares=shares, pooled=pooled, samples=totals)


@kernel(overloads=((_F3, _F3, _F3, _F2, _F2, _F1, _B1, _F2, _F, _F, _F, _F3, _F2, _F2, _I1, _F2),),
        cache=True, inline="always", nogil=True)
def _site_tables(own, ref_removed, alt_removed, laws, genotypes, redraw_likelihood, observed, alleles, error,
                 epsilon, allele_misread, coefficients, scalars, donor, direction, shifts):
    """The label-pair-independent parts of one sample's P9 factors at each site.

    A pair's factor is linear in its four configuration weights (w00, w01, w10, w11). coefficients[t, j, c]: j = 0
    and 1 multiply w01 and w10 in the heterozygous term shared by every state; j = 2 and 3 multiply w00 and w11 in
    the retained own count ratio; j = 4, 5 (w00) and 6, 7 (w11) are the GL-anchored count ratios with one REF or
    one ALT read removed, which a foreign read replaces in homozygous configurations. scalars[t] = (the outlier
    term, the w00 and w11 weights of a homozygous configuration whose own count mean is zero). donor[t, k]: the
    probability that a foreign base from label k reads ALT, with the sample's base error. Unobserved sites keep no
    coefficients (their factors are one)."""
    sites, _, classes = own.shape
    labels = alleles.shape[0]
    means = np.zeros(4)
    for t in range(sites):
        for k in range(labels):
            alt = allele_misread + (1.0 - 2.0 * allele_misread) * alleles[k, t]
            donor[t, k] = error + (1.0 - 2.0 * error) * alt
        if not observed[t]:
            continue
        g0, g1, g2 = genotypes[t]
        kept = 1.0 - epsilon
        scalars[t, 0] = epsilon * redraw_likelihood[t]
        means[:] = 0.0
        for g in range(4):
            for c in range(classes):
                means[g] += own[t, g, c] * laws[t, c]
        scalars[t, 1] = kept * g0 if means[0] <= 0.0 else 0.0
        scalars[t, 2] = kept * g2 if means[3] <= 0.0 else 0.0
        for c in range(classes):
            coefficients[t, 0, c] = kept * g1 * (own[t, 1, c] / means[1] if means[1] > 0.0 else 1.0)
            coefficients[t, 1, c] = kept * g1 * (own[t, 2, c] / means[2] if means[2] > 0.0 else 1.0)
            for j in range(2):
                g = 3 * j
                likelihood = g2 if j else g0
                if means[g] > 0.0:
                    relative = kept * likelihood / means[g]
                    coefficients[t, 2 + j, c] = relative * own[t, g, c]
                    coefficients[t, 4 + 2 * j, c] = relative * ref_removed[t, g, c]
                    coefficients[t, 5 + 2 * j, c] = relative * alt_removed[t, g, c]
                else:
                    coefficients[t, 2 + j, c] = 0.0
                    coefficients[t, 4 + 2 * j, c] = 0.0
                    coefficients[t, 5 + 2 * j, c] = 0.0
        j = direction[t] if len(direction) else -1
        if j >= 0:
            # For a homozygous configuration the ratio of corrected to base count
            # probability is constant across supported read classes. The full-count
            # normalizer removes that ratio for the one-read-removed terms, leaving
            # their respective remaining counts' ratios as the net adjustment.
            full, ref, alt = shifts[t]
            scalar = scalars[t, j + 1]
            if scalar > 0.0:
                scalars[t, j + 1] = np.exp(np.log(scalar) + full)
            for c in range(classes):
                for index, shift in ((2 + j, full), (4 + 2 * j, full - ref), (5 + 2 * j, full - alt)):
                    coefficient = coefficients[t, index, c]
                    if coefficient > 0.0:
                        coefficients[t, index, c] = np.exp(np.log(coefficient) + shift)


@kernel(overloads=((_F2, _F3, _F),), cache=True, inline="always", nogil=True)
def _pair_weights(alleles, weights, allele_misread=0.0):
    """weights[t, j, p]: the configuration weights (w00, w01, w10, w11) of the ordered label pair p = x L + y at
    site t (a repeated named label shares its draw; BACKGROUND draws independently)."""
    labels, sites = alleles.shape
    for t in range(sites):
        for x in range(labels):
            for y in range(labels):
                w00, w01, w10, w11 = configuration_weights(alleles[x, t], alleles[y, t], x == y and x < labels - 1)
                p = x * labels + y
                w00, w01, w10, w11 = misread_ordered(w00, w01, w10, w11, allele_misread)
                weights[t, 0, p] = w00
                weights[t, 1, p] = w01
                weights[t, 2, p] = w10
                weights[t, 3, p] = w11


@kernel(overloads=((_F3, _B1, _F3, _F2, _I, _F, _F2, _F2, _F2),), cache=True, inline="always", nogil=True)
def _pair_factors(weights, observed, coefficients, scalars, t, loss, own, base, slope):
    """Site t's P9 factors of every ordered label pair p: own[c, p] with the own reads alone, base[c, p] + q slope[c, p]
    with an independent foreign read whose base reads ALT with probability q. Unobserved sites have unit factors."""
    classes, pairs = own.shape
    if not observed[t]:
        for c in range(classes):
            for p in range(pairs):
                own[c, p] = 1.0
                base[c, p] = 1.0
                slope[c, p] = 0.0
        return
    s0, u0, u3 = scalars[t, 0], scalars[t, 1], scalars[t, 2]
    for c in range(classes):
        c0, c1, c2, c3 = coefficients[t, 0, c], coefficients[t, 1, c], coefficients[t, 2, c], coefficients[t, 3, c]
        r0, a0, r3, a3 = coefficients[t, 4, c], coefficients[t, 5, c], coefficients[t, 6, c], coefficients[t, 7, c]
        for p in range(pairs):
            w00, w01, w10, w11 = weights[t, 0, p], weights[t, 1, p], weights[t, 2, p], weights[t, 3, p]
            shared = s0 + w01 * c0 + w10 * c1
            retained = w00 * c2 + w11 * c3
            with_ref = w00 * r0 + w11 * r3
            with_alt = w00 * a0 + w11 * a3
            own[c, p] = shared + retained + (w00 * u0 + w11 * u3)
            base[c, p] = shared + loss * retained + (1.0 - loss) * with_ref + (w00 * u0 + w11 * u3)
            slope[c, p] = (1.0 - loss) * (with_alt - with_ref)


@kernel(overloads=((_F3, _F, _I, _F1),), cache=True, inline="always", nogil=True)
def _switch(state, redraw, active, sums):
    """Each track of every ordered label pair re-draws its label uniformly with probability ``redraw``: the
    painting's jump law (painting.transitions). It is symmetric, so the backward messages use it unchanged."""
    classes, _, pairs = state.shape
    labels = sums.shape[0]
    keep = 1.0 - redraw
    spread = redraw / labels
    for c in range(classes):
        for f in range(active):
            row = state[c, f]
            # the first track: one sum over its labels for each second-track label
            for y in range(labels):
                sums[y] = 0.0
            for x in range(labels):
                for y in range(labels):
                    sums[y] += row[x * labels + y]
            for x in range(labels):
                for y in range(labels):
                    row[x * labels + y] = keep * row[x * labels + y] + spread * sums[y]
            # the second track
            for x in range(labels):
                total = 0.0
                for y in range(labels):
                    total += row[x * labels + y]
                for y in range(labels):
                    row[x * labels + y] = keep * row[x * labels + y] + spread * total


@kernel(overloads=((_F3, _F, _I, _F1),), cache=True, inline="always", nogil=True)
def _switch_pairs(state, redraw, active, sums):
    """_switch's law in one read and one write pass per row; sums[2 labels] is scratch. With keep k = 1 - redraw and
    spread s = redraw / labels, the first track gives k r[x, y] + s S[y] (S: the row's sums over the first label) and
    the second track then k (k r[x, y] + s S[y]) + s T[x] with T[x] = k R[x] + s G (R: sums over the second label,
    G: the row's mass): _switch's two passes with their terms regrouped, equal up to rounding."""
    classes, _, pairs = state.shape
    labels = sums.shape[0] // 2
    keep = 1.0 - redraw
    spread = redraw / labels
    retained = keep * keep
    mixed = keep * spread
    for c in range(classes):
        for f in range(active):
            row = state[c, f]
            for y in range(labels):
                sums[y] = 0.0
            for x in range(labels):
                start = x * labels
                mass = 0.0
                for y in range(labels):
                    value = row[start + y]
                    sums[y] += value
                    mass += value
                sums[labels + x] = mass
            total = 0.0
            for y in range(labels):
                total += sums[y]
            for y in range(labels):
                sums[y] = mixed * sums[y]
            for x in range(labels):
                start = x * labels
                arrival = spread * (keep * sums[labels + x] + spread * total)
                for y in range(labels):
                    row[start + y] = retained * row[start + y] + (sums[y] + arrival)


@kernel(overloads=((_F3, _F3, _F2, _F, _F, _I, _F2, _F2, _F2, _F1, _F1, _F1, _I, _I1, _I1, _F1),),
        cache=True, inline="always", nogil=True)
def _advance(state, moved, transition, phi, depth, active, own, base, slope, donor, donor_weights, totals, labels,
             first, second, carried):
    """One site of the share's row action on every ordered label pair: own transport, foreign survival, renewal and
    arrival, then the pair's P9 factors. Returns the total mass. first[p] and second[p] are pair p's copy labels;
    totals[pairs] and carried[pairs] are scratch."""
    classes, width, pairs = state.shape
    absent = np.exp(-depth * (1.0 - phi))
    # Own transport over the flattened (foreign column, pair) axis; each entry sums the classes in order.
    span = active * pairs
    flat_state = state.reshape((classes, width * pairs))
    flat_moved = moved.reshape((classes, width * pairs))
    for c in range(classes):
        target = flat_moved[c]
        weight = transition[0, c]
        source = flat_state[0]
        for j in range(span):
            target[j] = weight * source[j]
        for previous in range(1, classes):
            weight = transition[previous, c]
            source = flat_state[previous]
            for j in range(span):
                target[j] += weight * source[j]
    for p in range(pairs):
        totals[p] = 0.0
    named = labels - 1
    for c in range(classes):
        # the own mass of each pair without a surviving foreign read: the foreign columns summed in order
        for p in range(pairs):
            carried[p] = 0.0
        for f in range(1, active):
            column = moved[c, f]
            for p in range(pairs):
                carried[p] += column[p]
        own_moved = moved[c, 0]
        for p in range(pairs):
            carried[p] = own_moved[p] + (1.0 - phi) * carried[p]
        own_row, base_row, slope_row = own[c], base[c], slope[c]
        for f in range(1, active):
            k = f - 1
            q = donor[k]
            arrival = (1.0 - absent) * donor_weights[k]
            column = state[c, f]
            source = moved[c, f]
            if k < named:
                # A foreign read from a named copy label of the pair is one of the copy's own reads.
                for p in range(pairs):
                    factor = own_row[p] if first[p] == k or second[p] == k else base_row[p] + q * slope_row[p]
                    value = (phi * source[p] + arrival * carried[p]) * factor
                    column[p] = value
                    totals[p] += value
            else:
                for p in range(pairs):
                    value = (phi * source[p] + arrival * carried[p]) * (base_row[p] + q * slope_row[p])
                    column[p] = value
                    totals[p] += value
        column = state[c, 0]
        for p in range(pairs):
            value = absent * carried[p] * own_row[p]
            column[p] = value
            totals[p] += value
    total = 0.0
    for p in range(pairs):
        total += totals[p]
    return total


@kernel(overloads=((_F3, _F3, _F2, _F, _F, _I, _F2, _F2, _F2, _F1, _F1, _F1, _I, _I1, _I1),),
        cache=True, inline="always", nogil=True)
def _retreat(message, mixed, transition, phi, depth, active, own, base, slope, donor, donor_weights, stay, labels,
             first, second):
    """The column action (adjoint) of one site's operator on every ordered label pair, before the site's switch.
    first[p] and second[p] are pair p's copy labels; stay[pairs] is scratch."""
    classes, width, pairs = message.shape
    absent = np.exp(-depth * (1.0 - phi))
    named = labels - 1
    for c in range(classes):
        for p in range(pairs):
            stay[p] = 0.0
        own_row, base_row, slope_row = own[c], base[c], slope[c]
        for f in range(1, active):
            k = f - 1
            q = donor[k]
            arrival = (1.0 - absent) * donor_weights[k]
            column = mixed[c, f]
            source = message[c, f]
            if k < named:
                for p in range(pairs):
                    factor = own_row[p] if first[p] == k or second[p] == k else base_row[p] + q * slope_row[p]
                    value = factor * source[p]
                    column[p] = value
                    stay[p] += arrival * value
            else:
                for p in range(pairs):
                    value = (base_row[p] + q * slope_row[p]) * source[p]
                    column[p] = value
                    stay[p] += arrival * value
        own_message, own_mixed = message[c, 0], mixed[c, 0]
        for p in range(pairs):
            stay[p] += absent * own_row[p] * own_message[p]
            own_mixed[p] = stay[p]
        for f in range(1, active):
            column = mixed[c, f]
            for p in range(pairs):
                column[p] = (1.0 - phi) * stay[p] + phi * column[p]
    span = active * pairs
    flat_message = message.reshape((classes, width * pairs))
    flat_mixed = mixed.reshape((classes, width * pairs))
    for previous in range(classes):
        target = flat_message[previous]
        weight = transition[previous, 0]
        source = flat_mixed[0]
        for j in range(span):
            target[j] = weight * source[j]
        for c in range(1, classes):
            weight = transition[previous, c]
            source = flat_mixed[c]
            for j in range(span):
                target[j] += weight * source[j]


@kernel(overloads=((_F3, _F, _I),), cache=True, inline="always", nogil=True)
def _rescale(state, total, active):
    """Divide the first ``active`` columns of every pair's state by ``total``."""
    inverse = 1.0 / total
    classes, _, pairs = state.shape
    for c in range(classes):
        for f in range(active):
            for p in range(pairs):
                state[c, f, p] *= inverse


@kernel(overloads=((_F2, _F3, _B2, _F4, _F4, _F4, _F4, _F3, _F2, _F1, _F1, _F1, _F1, _F1, _F, _F, _I, _I, _F2, _F, _F3, _I1, _F3),
                   (_F2, _F3, _B2, _F4, _F4, _F4, _F4, _F3, _F2, _F1, _F1, _F1, _F1, _F2, _F, _F, _I, _I, _F2, _F, _F3, _I1, _F3)),
        cache=True, parallel=True, nogil=True)
def _score_window(alleles, gl, observed, own, ref_removed, alt_removed, transition, laws, redraw_likelihood, error,
                  survival, redraw, covering, shares, loss, epsilon, lo, hi, scores, allele_misread, donor_weights, direction, shifts):
    """Score the observations on [lo, hi) relative to the same window with unit emissions.

    The left flank supplies the complete forward state. The right flank supplies a backward message averaged
    over fresh foreign occupancy, which still conditions the copy pair and own class. Each site's donor law
    applies to arrivals at that site. A surviving foreign read keeps its label at a bin boundary."""
    labels, sites = alleles.shape
    classes = own.shape[-1]
    width = labels + 1
    pairs = labels * labels
    weights = np.empty((sites, 4, pairs))
    _pair_weights(alleles, weights, allele_misread)
    first = np.arange(pairs) // labels
    second = np.arange(pairs) % labels
    for s in prange(len(observed)):
        sample_weights = donor_weights[0 if len(donor_weights) == 1 else np.int64(s)]
        coefficients = np.empty((sites, 8, classes))
        scalars = np.empty((sites, 3))
        donor = np.empty((sites, labels))
        _site_tables(own[s], ref_removed[s], alt_removed[s], laws[s], gl[s], redraw_likelihood[s], observed[s], alleles,
                     error[s], epsilon, allele_misread, coefficients, scalars, donor, direction, shifts[s])
        state = np.empty((classes, width, pairs))
        scratch = np.empty((classes, width, pairs))
        own_factor = np.empty((classes, pairs))
        base = np.empty((classes, pairs))
        slope = np.empty((classes, pairs))
        vector = np.empty(pairs)
        carried = np.empty(pairs)
        sums = np.empty(2 * labels)
        left = np.empty((classes, width, pairs))
        right = np.empty((classes, pairs))
        initial = laws[s, 0]
        seen = observed[s]
        for i in range(len(shares)):
            share = shares[i] if shares.ndim == 1 else shares[i, s]
            if np.isnan(share):
                scores[i, s] = scores[0, s]
                continue
            depth = 2.0 * share * covering[s]
            active = 1 if depth == 0.0 else width
            absence = np.exp(-depth)
            supported = True
            for c in range(classes):
                for p in range(pairs):
                    state[c, 0, p] = initial[c] * absence / pairs
                    for f in range(1, active):
                        state[c, f, p] = initial[c] * (1.0 - absence) * sample_weights[0, f - 1] / pairs
            for t in range(lo):
                if t > 0 and redraw[t] > 0.0:
                    _switch_pairs(state, redraw[t], active, sums)
                _pair_factors(weights, seen, coefficients, scalars, t, loss, own_factor, base, slope)
                total = _advance(state, scratch, transition[s, t], survival[t], depth, active, own_factor, base,
                                 slope, donor[t], sample_weights[t], vector, labels, first, second, carried)
                if not total > 0.0:
                    supported = False
                    break
                _rescale(state, total, active)
            for c in range(classes):
                for f in range(active):
                    left[c, f] = state[c, f]
            if supported and hi < sites:
                for c in range(classes):
                    for f in range(active):
                        for p in range(pairs):
                            state[c, f, p] = 1.0
                for t in range(sites - 1, hi - 1, -1):
                    _pair_factors(weights, seen, coefficients, scalars, t, loss, own_factor, base, slope)
                    _retreat(state, scratch, transition[s, t], survival[t], depth, active, own_factor, base, slope,
                             donor[t], sample_weights[t], vector, labels, first, second)
                    if redraw[t] > 0.0:
                        _switch_pairs(state, redraw[t], active, sums)
                    # Any positive normalizer cancels between the window and blank closes: sum over the
                    # pairs last, as the forward step does.
                    for p in range(pairs):
                        vector[p] = 0.0
                    for c in range(classes):
                        for f in range(active):
                            row = state[c, f]
                            for p in range(pairs):
                                vector[p] += row[p]
                    total = 0.0
                    for p in range(pairs):
                        total += vector[p]
                    if not total > 0.0:
                        supported = False
                        break
                    _rescale(state, total, active)
                for c in range(classes):
                    for p in range(pairs):
                        mass = absence * state[c, 0, p]
                        for f in range(1, active):
                            mass += (1.0 - absence) * sample_weights[hi, f - 1] * state[c, f, p]
                        right[c, p] = mass
            elif supported:
                for c in range(classes):
                    for p in range(pairs):
                        right[c, p] = 1.0
            if not supported:
                scores[i, s] = -np.inf
                continue
            numerator = 0.0
            for c in range(classes):
                for f in range(active):
                    state[c, f] = left[c, f]
            for t in range(lo, hi):
                if t > 0 and redraw[t] > 0.0:
                    _switch_pairs(state, redraw[t], active, sums)
                _pair_factors(weights, seen, coefficients, scalars, t, loss, own_factor, base, slope)
                total = _advance(state, scratch, transition[s, t], survival[t], depth, active, own_factor, base,
                                 slope, donor[t], sample_weights[t], vector, labels, first, second, carried)
                if not total > 0.0:
                    supported = False
                    break
                numerator += np.log(total)
                _rescale(state, total, active)
            close = 0.0
            if supported:
                for c in range(classes):
                    for p in range(pairs):
                        mass = 0.0
                        for f in range(active):
                            mass += state[c, f, p]
                        close += mass * right[c, p]
            if not close > 0.0:
                scores[i, s] = -np.inf
                continue
            numerator += np.log(close)
            # The blank chain starts from the same carried state. Its foreign transition is stochastic,
            # independent of the copy and own-class steps, and invisible to the renewed right message.
            # Summing over foreign occupancy before those steps gives the exact blank likelihood.
            denominator = 0.0
            for c in range(classes):
                for p in range(pairs):
                    mass = 0.0
                    for f in range(active):
                        mass += left[c, f, p]
                    state[c, 0, p] = mass
            for t in range(lo, hi):
                if t > 0 and redraw[t] > 0.0:
                    _switch_pairs(state, redraw[t], 1, sums)
                for c in range(classes):
                    for p in range(pairs):
                        scratch[c, 0, p] = 0.0
                    for previous in range(classes):
                        weight = transition[s, t, previous, c]
                        for p in range(pairs):
                            scratch[c, 0, p] += weight * state[previous, 0, p]
                for p in range(pairs):
                    vector[p] = 0.0
                for c in range(classes):
                    for p in range(pairs):
                        state[c, 0, p] = scratch[c, 0, p]
                        vector[p] += scratch[c, 0, p]
                total = 0.0
                for p in range(pairs):
                    total += vector[p]
                if not total > 0.0:
                    supported = False
                    break
                denominator += np.log(total)
                _rescale(state, total, 1)
            close = 0.0
            if supported:
                for c in range(classes):
                    for p in range(pairs):
                        close += state[c, 0, p] * right[c, p]
            if not close > 0.0:
                scores[i, s] = -np.inf
                continue
            scores[i, s] = numerator - (denominator + np.log(close))


def _parts(builder, rows, sites, survival, cache, cache_bytes, cache_lock, *, independent=False):
    """The fitted read model's own transfers and original-depth count likelihoods."""
    pilot_width = builder._offset_widths[builder.library[rows[0]]]
    adaptive = pilot_width > builder.parameters.offsets
    parameters = replace(builder.parameters, offsets=pilot_width) if adaptive else builder.parameters
    first, last = int(sites[0]), int(sites[-1]) + 1
    counts = np.asarray(builder.counts[rows, first:last], dtype=np.int64)
    depth = counts.sum(axis=2)
    gaps = np.diff(builder.positions[first:last], prepend=builder.positions[first]).astype(np.float64)
    covering = builder.covering[rows]
    tables = reads.build_tables(gaps, survival, covering, reads.table_depth(depth, builder.minor, parameters),
                                builder.minor, parameters, cache=cache, cache_bytes=cache_bytes, cache_lock=cache_lock)
    if adaptive:
        posterior, operators, covering_depth = reads.adaptive_offset_operators(
            depth, covering, survival.loss, tables, builder.parameters,
        )
    else:
        posterior, operators, covering_depth = reads.offset_operators_fast(depth, covering, survival.loss, tables)
    local_sites = np.ascontiguousarray(sites - first)
    kept = np.zeros(last - first, dtype=bool)
    kept[local_sites] = True
    transition = operators if kept.all() else reads.compose_operators_fast(operators, kept)
    laws = reads.site_laws_fast(posterior, covering_depth, local_sites, tables)
    ref, alt = counts[:, kept, 0], counts[:, kept, 1]
    posterior = posterior[kept]
    error = builder.error_rate[rows]
    own = reads.class_likelihoods_fast(ref, alt, error, posterior, tables)
    if independent:
        return transition, laws, own, None, None
    # Keep the original covering class. For either homozygote, the count
    # likelihood after removing a REF (ALT) is the original likelihood times
    # the observed REF (ALT) fraction divided by its base-call probability.
    called = np.maximum(ref + alt, 1)
    ref_removed = np.zeros_like(own)
    alt_removed = np.zeros_like(own)
    ref_probability = np.column_stack((1.0 - error, error))[:, None, :]
    alt_probability = np.column_stack((error, 1.0 - error))[:, None, :]
    ref_removed[:, :, ::3] = own[:, :, ::3] * ((ref / called)[..., None] / ref_probability)[..., None]
    alt_removed[:, :, ::3] = own[:, :, ::3] * ((alt / called)[..., None] / alt_probability)[..., None]
    return transition, laws, own, ref_removed, alt_removed


def scored_runs(n_bins, scored_bins):
    """Half-open runs of consecutive reference bins that the share fit scores on a panel of ``n_bins`` bins: the whole
    panel when ``scored_bins`` is None or covers it, otherwise about ``scored_bins`` bins as evenly spaced,
    non-overlapping runs of COUNT_RUN_BINS bins from the first bin to the last (a single run sits at the middle)."""
    if scored_bins is None or n_bins <= scored_bins:
        return [(0, n_bins)] if n_bins else []
    length = max(1, min(COUNT_RUN_BINS, scored_bins))
    if scored_bins < 2 * length:
        # One run: at the panel's middle, not at an end.
        first = (n_bins - length) // 2
        return [(first, first + length)]
    starts = np.unique(np.linspace(0, n_bins - length, scored_bins // length).round().astype(np.int64))
    return [(int(first), int(first) + length) for first in starts]


def panel_runs(bin_counts, scored_bins):
    """scored_runs of each panel of a contig, its ``scored_bins`` shared among them in proportion to their bins."""
    total = sum(bin_counts)
    return [scored_runs(n, None if scored_bins is None else max(1, -(-scored_bins * n // total))) if n else []
            for n in bin_counts]


def _run_targets(bin_counts, scored_bins, width, flank):
    """Contig bin indices (panels concatenated) of the scored windows: in every scored run, windows of ``width`` bins
    placed side by side with their flanks, from the run's first bin; a run too short for one flanked window gets one
    window at its middle; a run of a sampled panel keeps at most SHARE_WINDOWS_PER_RUN of them, the first and the
    last included. At most SHARE_WINDOWS_PER_CONTIG per contig, evenly thinned."""
    targets, offset = [], 0
    for n_bins, runs in zip(bin_counts, panel_runs(bin_counts, scored_bins), strict=True):
        for first, stop in runs:
            placed = list(range(first + flank, stop - flank - width + 1, width + 2 * flank))
            if not placed and stop > first:
                placed = [max(first, (first + stop - width) // 2)]
            if scored_bins is not None and len(runs) > 1 and len(placed) > SHARE_WINDOWS_PER_RUN:
                # A sampled panel: thin each run evenly, first and last placements kept apart.
                placed = [placed[i * (len(placed) - 1) // (SHARE_WINDOWS_PER_RUN - 1)]
                          for i in range(SHARE_WINDOWS_PER_RUN)]
            targets.extend(offset + b for b in placed)
        offset += n_bins
    size = min(len(targets), SHARE_WINDOWS_PER_CONTIG)
    return [targets[(2 * i + 1) * len(targets) // (2 * size)] for i in range(size)]


def _windows(panels, config, width=1, starts=None, scored_bins=None, run_placed=False):
    """The sampled reference windows, each with up to ``config.share_flank_windows`` reference windows of the same
    panel on each side: (contig columns of the extended window, its label ALT probabilities with BACKGROUND's as
    the last row, (window start, window stop) within it). ``run_placed`` puts the windows in the contig's scored
    runs (_run_targets); otherwise they are evenly spaced over the contig."""
    reference = replace(config, snps_per_bin=config.reference_snps_per_bin)
    flank = int(config.share_flank_windows)
    grids = [(panel, *decoding_grid(panel, reference)) for panel in panels]
    count = sum(bins.n_bins for _, _, bins in grids)
    if run_placed:
        sampled = iter(_run_targets([bins.n_bins for _, _, bins in grids], scored_bins, width, flank))
    else:
        size = min(count, SHARE_WINDOWS_PER_CONTIG if starts is None else starts)
        sampled = iter((2 * i + 1) * count // (2 * size) for i in range(size))
    target = next(sampled, None)
    offset = 0
    for panel, states, bins in grids:
        if target is None:
            break
        if target - offset >= bins.n_bins:
            offset += bins.n_bins
            continue
        alleles = states.alt_probability()
        columns = np.asarray(panel.site_indices())[states.site_indices]
        while target is not None and target - offset < bins.n_bins:
            b = target - offset
            end = min(bins.n_bins - 1, b + width - 1)
            start, stop = int(bins.starts[b]), int(bins.stops[end])
            if start < stop:
                first = int(bins.starts[max(0, b - flank)])
                last = int(bins.stops[min(bins.n_bins - 1, end + flank)])
                yield (columns[first:last],
                       np.ascontiguousarray(np.vstack((alleles[:, first:last],
                                                       states.background_frequency[first:last]))),
                       (start - first, stop - first))
            target = next(sampled, None)
        offset += bins.n_bins


def _redraw(positions, genetic_map, rate, labels):
    """float64[L]: the probability that one track re-draws its label uniformly over the ``labels`` labels across
    each site gap (index 0: none). The painting's jump law moves a track to one of the other S - 1 labels with
    probability theta (painting.transitions.switch_probabilities); a uniform re-draw over all S labels with
    probability theta S / (S - 1) is the same law."""
    redraw = np.zeros(len(positions))
    if labels > 1 and len(positions) > 1:
        positions = np.asarray(positions, dtype=np.float64)
        morgans = genetic_map.interval_morgans(positions[:-1], positions[1:])
        redraw[1:] = switch_probabilities(morgans, rate, labels) * labels / (labels - 1.0)
    return redraw


def short_read_rows(builder):
    """The phase 1 survival-law regime on the contig's sample axis."""
    library_short = np.array([law.carry_bp is None for law in builder.survivals], dtype=bool)
    return library_short[builder.library]


def _own_error_shifts(builder, rows, sites, direction, rates):
    """Log ratios for the full count and for one REF or ALT observation."""
    if rates is None:
        return np.empty(0, dtype=np.int64), np.empty((len(rows), 0, 3))
    direction = direction[sites]
    affected = (direction >= 0) & (rates[sites] > 0)
    if not affected.any():
        return np.empty(0, dtype=np.int64), np.empty((len(rows), 0, 3))
    chosen = sites[affected]
    ref, alt = np.asarray(builder.counts[rows[:, None], chosen]).transpose(2, 0, 1)
    error = builder.error_rate[rows, None]
    adjusted = error + rates[chosen]
    minor = np.log(adjusted) - np.log(error)
    major = np.log1p(-adjusted) - np.log1p(-error)
    ref_shift = np.where(direction[affected] == 0, major, minor)
    alt_shift = np.where(direction[affected] == 0, minor, major)
    shifts = np.zeros((len(rows), len(sites), 3))
    shifts[:, affected, 0] = ref * ref_shift + alt * alt_shift
    shifts[:, affected, 1] = ref_shift
    shifts[:, affected, 2] = alt_shift
    return np.where(affected, direction, -1), shifts


def score_contig(panels, evidence, config, genetic_map, *, epsilon, emission_builder, batch_samples,
                 map_windows=map, starts=None, site_direction=None, site_rate=None, baseline=None,
                 gather=gather_sites, profile_shares=None, short_errors=None, retain_parts=None,
                 scored_bins=None, run_placed=False):
    """Per-sample log-likelihood differences from share zero on sampled held-out windows, each conditioned on its
    flanks. A sparse per-sample request uses the full candidate axis with unrequested cells marked NaN,
    with a zero-share reference for every requested sample. ``run_placed`` scores the windows of the contig's
    scored runs (``scored_bins``), where the count fit's site rates are defined."""
    from . import _share_short_reads

    builder = emission_builder
    samples = evidence.observed.shape[0]
    shares = np.asarray(candidates() if profile_shares is None else profile_shares)
    requested_rows = np.ones(samples, dtype=bool) if shares.ndim == 1 else np.isfinite(shares[0])
    result = np.zeros((len(shares), samples))
    supported = np.zeros(samples, dtype=np.int64)
    widths = {k: config.share_long_read_windows if law.carry_bp is not None else 1
              for k, law in enumerate(builder.survivals)}
    short = short_read_rows(builder)
    if baseline is not None:
        # Keep phase 1 rows for the long regime even when both regimes use one window.
        if not short.any() or (short_errors is None and (site_rate is None or not site_rate.any())):
            return baseline
        result[:, ~short] = np.asarray(baseline["rows"])[:, ~short]
        supported[~short] = np.asarray(baseline["sample_windows"])[~short]
    errors = (None if short_errors is None or not short.any() else
              np.where(np.isfinite(short_errors), short_errors, builder.error_rate))
    material = tuple((window, width) for width in ((1,) if baseline is not None else sorted(set(widths.values())))
                     for window in _windows(panels, config, width, starts, scored_bins, run_placed))
    if retain_parts is not None and errors is not None:
        classes = 2 * builder.minor + 3
        cells = int(short.sum()) * sum(len(window[0]) for window, _ in material)
        # Per cell the transition, class law and four anchored genotype terms are float64.
        if cells * classes * (classes + 5) * 8 > _SHORT_PARTS_BYTES:
            retain_parts = None
    columns = (np.unique(np.concatenate([window[0] for window, _ in material]))
               if material else np.empty(0, dtype=int))
    # The checkpoint codec reads full underlying chunks. Gather each column once
    # so the window loop can reuse the same decoded sample rows.
    values, flags = gather(evidence.likelihoods, evidence.observed, columns, slice(0, samples))
    # The window threads share one table cache under a lock (reads.build_tables), so a table built for one window is
    # reused by the others; the cache stays within the shard's table allowance.
    cache, cache_lock, cache_bytes = {}, Lock(), READ_TABLE_CACHE_BYTES

    def batches(item):
        (sites, alleles, _), _ = item
        size = builder.batch_samples(sites, len(alleles), 1, False, batch_samples)
        return tuple((item, first, min(first + size, samples)) for first in range(0, samples, size))

    # One work item per (window, sample batch). The engine's thread map grows into the CPUs other tasks free, but
    # only for queued items: with whole windows (48 per contig) the contig with the most work kept its first team
    # while the others' CPUs idled (4.25 phase 2 profile: node core use 0.46 with every task at 0.8-0.87). Each
    # sample's window terms are still added in window order, and no other item adds to its column.
    work = tuple(part for item in material for part in batches(item))

    def score(part):
        ((sites, alleles, (lo, hi)), width), first, stop = part
        values_at_batch = np.zeros((len(shares), stop - first))
        supported_at_batch = np.zeros(stop - first, dtype=supported.dtype)
        lookup = np.searchsorted(columns, sites)
        gaps = np.diff(builder.positions[sites], prepend=builder.positions[sites[0]]).astype(np.float64)
        redraw = _redraw(builder.positions[sites], genetic_map, config.initial_switch_rate, len(alleles))
        window_id = array_digest(sites) if retain_parts is not None else None
        selection = slice(first, stop)
        rows = np.arange(selection.start, selection.stop)
        gl, observed = values[selection][:, lookup], flags[selection][:, lookup]
        # A sample needs a called site inside the scored window. Its read state includes the flanks,
        # so bypass is decided on the whole extended window.
        has_observations = observed[:, lo:hi].any(axis=1)
        for library in np.unique(builder.library[rows]):
            law = builder.survivals[library]
            if widths[library] != width or (baseline is not None and law.carry_bp is not None):
                continue
            independent = errors is not None and law.carry_bp is None
            resident = independent and retain_parts is not None
            observed_rows = has_observations if resident else has_observations & requested_rows[selection]
            local = np.flatnonzero((builder.library[rows] == library) & observed_rows)
            if not len(local):
                continue
            selected = rows[local]
            use = ~builder._bypassed(selected, int(sites[0]), int(sites[-1]) + 1)
            local, selected = local[use], selected[use]
            active = requested_rows[selected]
            if not active.any():
                continue

            def load_parts(chosen=selected):
                return _parts(builder, chosen, sites, law, cache, cache_bytes, cache_lock,
                              independent=independent)

            if resident:
                key = f"{window_id}/{array_digest(selected)}"
                cached = retain_parts(key, load_parts)
                if cached is not None:
                    transition, pi, own, ref_removed, alt_removed = cached
                    if not active.all():
                        local, selected = local[active], selected[active]
                        transition, pi, own = transition[:, active], pi[:, active], own[active]
                else:
                    local, selected = local[active], selected[active]
                    transition, pi, own, ref_removed, alt_removed = load_parts(selected)
            else:
                transition, pi, own, ref_removed, alt_removed = load_parts()
            scored = np.empty((len(shares), len(selected)))
            gl_rows = np.ascontiguousarray(gl[local], dtype=np.float64)
            seen = np.ascontiguousarray(observed[local])
            transitions = np.ascontiguousarray(transition.transpose(1, 0, 2, 3))
            laws = np.ascontiguousarray(pi.transpose(1, 0, 2))
            redraw_likelihood = background_likelihoods(gl_rows, gather_laws(builder.cohort, sites, selected))
            donor_weights = builder.site_donor_weights(sites, alleles, selected)
            evaluated = shares if shares.ndim == 1 else np.ascontiguousarray(shares[:, selected])
            with bounded_team(len(selected)):
                if independent:
                    directions = np.full(len(sites), -1, dtype=np.int64) if site_rate is None else site_direction[sites]
                    rates = np.zeros(len(sites)) if site_rate is None else site_rate[sites]
                    counts = np.asarray(builder.counts[selected[:, None], sites], dtype=np.int64)
                    donor = _share_short_reads.donor_alt(alleles, donor_weights, builder.allele_misread, len(selected))
                    _share_short_reads.score_window(
                        alleles, gl_rows, seen, own, transitions, laws, redraw_likelihood,
                        builder.error_rate[selected], redraw, evaluated, float(epsilon), lo, hi, scored,
                        builder.allele_misread, donor, counts, errors[selected], directions, rates,
                    )
                else:
                    survival = law.survival(gaps)
                    survival[0] = 1.0
                    direction, shifts = _own_error_shifts(
                        builder, selected, sites, site_direction, site_rate if law.carry_bp is None else None,
                    )
                    _score_window(
                        alleles, gl_rows, seen, own, ref_removed, alt_removed, transitions, laws, redraw_likelihood,
                        builder.error_rate[selected], survival, redraw, builder.covering[selected],
                        evaluated, float(law.loss), float(epsilon), lo, hi, scored, builder.allele_misread,
                        donor_weights, direction, shifts,
                    )
            # The outlier branch makes finite likelihoods typical, but unsupported
            # pairs can have zero likelihood at every share and contain no comparison.
            valid = np.isfinite(scored).all(axis=0)
            supported_at_batch[selected[valid] - first] = 1
            values_at_batch[:, selected[valid] - first] = scored[:, valid] - scored[0, valid]
        return first, stop, values_at_batch, supported_at_batch

    for first, stop, rows, count in map_windows(score, work):
        result[:, first:stop] += rows
        supported[first:stop] += count
    return dict(rows=tuple(tuple(float(v) for v in row) for row in result),
                windows=len(material) if baseline is None else baseline["windows"],
                supported=int(supported.sum()), sample_windows=tuple(map(int, supported)),
                library_window_widths=tuple(widths.values()), short_read_support=bool(supported[short].any()),
                short_read_samples=tuple(bool(v) for v in short),
                rescored_windows=len(material))
