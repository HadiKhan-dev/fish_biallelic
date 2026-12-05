"""Held-out carrier weights of the founder refit (FR08, 4.34).

A carrier cell (sample n painted with both tracks named at panel site j) enters the refit table with the
weight w = the painting's posterior mass of the carrier's released class pair at the site's bin WITH THE SITE'S OWN
EVIDENCE REMOVED, and is scored as

    (1 - delta) P' + delta B,    delta = 1 - w,

P' the refit's mixed likelihoods (science.shared.observation) and B the cohort likelihood: a wrong label explains the
cell by a cohort draw. The carrier set (the released labels) is unchanged; only its cells' weights are.

Held out exactly, without another decode: the painting's emission of a bin is a product of per-site factors, each
site's (floored) probability under the state pair raised to 1 / D, D = 1 + (n - 1) r the bin's design effect at the
release chain's strength (PaintingTransitions.site_correlation; n informative sites of the reference window). The bin
posterior therefore factors as gamma_b(s) = gamma_b^-j(s) e_j(s) / Z, and

    gamma_b^-j(pair) = [gamma_b(pair) / e_j(pair)] / sum_s gamma_b(s) / e_j(s),

holding the chain, its model and the design effects fixed. The product keeps the PAIR_MASS_TOP largest faithful pair
masses per bin (ComponentPainting.pair_masses) and their remainder r = 1 - sum: the stored pairs are divided by their
own factors, the remainder by the factor of the unexplained-copy pair (BACKGROUND, BACKGROUND), the cohort ALT
frequency's prediction (the remainder is mostly panel-error states, which emit as BACKGROUND, and rare pairs). The
held-out mass is exact when the stored pairs carry the whole posterior; the remainder's factor is the one
approximation on the genotype-likelihood route.

On the read-state route (PaintingParameters.read_classes > 1) the chain emits from read classes, and the
genotype-likelihood factor is not the site's factor there: w is the full-data stored mass. Explicit single-site cavity
decodes of read-state designs moved the released pair's mass by at most about 7e-5 on average (one selected site
hardly moves its bin's pair posterior), so the full-data mass equals the held-out mass to that accuracy, while the
genotype-likelihood division predicted larger shifts of mostly the wrong sign (docs/methods/refit.md#fr08).

A carrier site the painting does not read (a panel site outside the selected sites, or unobserved) keeps the full-data
mass. A released pair outside the stored pairs has weight 0.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange, types

from ...contracts.painting import state_alt_probabilities
from ...core.kernels import kernel
from ..painting.parameters import INFORMATIVE_SPREAD
from ..shared.cohort import gather_laws
from ..shared.observation import misread_unordered

__all__ = ["design_effects", "painting_mixed", "held_out_pair_masses", "released_pairs", "carrier_weights"]

def _ro(dtype, ndim):
    return types.Array(dtype, ndim, "C", readonly=True, aligned=True)


# Every kernel input is a read-only C-contiguous view (_frozen): frozen painting records (states, bins, the stored
# pairs) and freshly computed arrays then share one declared layout, so the warm-up compiles the signature the refit
# calls (4.34 review B #1).
_OVERLOADS = {
    "_site_log_factor": (
        (_ro(types.float64, 3), types.int64, types.int64, types.float64, types.float64, types.boolean, types.float64,
         types.float64),
    ),
    "_painting_mixed": (
        (_ro(types.float64, 3), _ro(types.int64, 1), _ro(types.float64, 3), _ro(types.boolean, 2), types.float64,
         types.float64, _ro(types.int64, 1)),
    ),
    "_held_out_kernel": (
        (_ro(types.float64, 3), _ro(types.boolean, 2), _ro(types.float64, 2), _ro(types.float64, 1),
         _ro(types.int64, 1), _ro(types.float64, 2), _ro(types.uint8, 4), _ro(types.float32, 3),
         _ro(types.int64, 3), types.float64),
    ),
    "_released_masses": (
        (_ro(types.uint8, 4), _ro(types.float32, 3), _ro(types.int64, 3)),
    ),
}


def _frozen(array, dtype):
    """A read-only C-contiguous view of ``array`` as ``dtype`` (a copy only when the layout or dtype differs)."""
    view = np.ascontiguousarray(array, dtype=dtype).view()
    view.flags.writeable = False
    return view


@kernel(overloads=_OVERLOADS["_site_log_factor"], cache=True, inline="always", nogil=True)
def _site_log_factor(mixed, sample, site, first_q, second_q, shared, floor_probability, divisor):
    """log e_j of a state pair with ALT probabilities ``first_q``, ``second_q`` (``shared``: two copies of one class,
    one latent allele): the site's floored probability under the pair divided by the bin's design effect
    (painting.emissions._pair_bin_score; its uniform offset cancels between pairs)."""
    if shared:
        p0 = 1.0 - first_q
        p1 = 0.0
        p2 = first_q
    else:
        p0 = (1.0 - first_q) * (1.0 - second_q)
        p2 = first_q * second_q
        p1 = 1.0 - p0 - p2
    probability = mixed[sample, site, 0] * p0 + mixed[sample, site, 1] * p1 + mixed[sample, site, 2] * p2
    if probability < floor_probability:
        probability = floor_probability
    return math.log(probability) / divisor


@kernel(overloads=_OVERLOADS["_held_out_kernel"], cache=True, parallel=True, nogil=True)
def _held_out_kernel(mixed, observed, alt, background, site_bin, divisor, pair_states, pair_masses, released,
                     floor_probability):
    """float64[N, L_s]: per sample and selected site, the held-out mass of the released class pair ``released``
    int64 [N, B, 2] (-1: none, weight 1) of the site's bin (module docstring). ``alt`` [S, L_s] holds every state's
    ALT probability (BACKGROUND last). Parallel over samples."""
    n_samples, n_sites, _ = mixed.shape
    n_classes = alt.shape[0] - 1
    top = pair_masses.shape[2]
    out = np.ones((n_samples, n_sites))
    for sample in prange(n_samples):
        for site in range(n_sites):
            b = site_bin[site]
            a0 = released[sample, b, 0]
            a1 = released[sample, b, 1]
            if a0 < 0 or a1 < 0:
                continue
            first = min(a0, a1)
            second = max(a0, a1)
            stored = 0.0
            mass_released = 0.0
            for slot in range(top):
                mass = np.float64(pair_masses[sample, b, slot])
                stored += mass
                if pair_states[sample, b, slot, 0] == first and pair_states[sample, b, slot, 1] == second:
                    mass_released += mass
            remainder = max(0.0, 1.0 - stored)
            if mass_released <= 0.0:
                out[sample, site] = 0.0
                continue
            if not observed[sample, site]:
                # nothing to hold out: the stored full-data mass, as at the sites the painting does not read
                out[sample, site] = mass_released
                continue
            d = divisor[sample, b]
            own = _site_log_factor(mixed, sample, site, alt[first, site], alt[second, site],
                                   first == second and first < n_classes, floor_probability, d)
            total = 0.0
            for slot in range(top):
                mass = np.float64(pair_masses[sample, b, slot])
                if mass <= 0.0:
                    continue
                s0 = np.int64(pair_states[sample, b, slot, 0])
                s1 = np.int64(pair_states[sample, b, slot, 1])
                factor = _site_log_factor(mixed, sample, site, alt[s0, site], alt[s1, site],
                                          s0 == s1 and s0 < n_classes, floor_probability, d)
                total += mass * math.exp(own - factor)
            if remainder > 0.0:
                factor = _site_log_factor(mixed, sample, site, background[site], background[site], False,
                                          floor_probability, d)
                total += remainder * math.exp(own - factor)
            out[sample, site] = min(1.0, mass_released / total)
    return out


@kernel(overloads=_OVERLOADS["_painting_mixed"], cache=True, parallel=True, nogil=True)
def _painting_mixed(gl, selected, laws, observed, epsilon, allele_misread, bin_starts):
    """(mixed float64 [N, L_s, 3], informative counts int64 [N, B]): the painting's mixed likelihoods at the selected
    sites (``selected`` int64 [L_s] columns of ``gl`` float64 [N, L, 3] and ``observed`` bool [N, L]; ``laws``
    float64 [N, L_s, 2] the redraw law's homozygote probabilities), as background_likelihoods and mix_likelihoods
    give them, and each bin's informative observed sites (mixed spread above INFORMATIVE_SPREAD). Parallel over
    samples."""
    n_samples = gl.shape[0]
    n_sites = selected.shape[0]
    n_bins = bin_starts.shape[0]
    mixed = np.empty((n_samples, n_sites, 3))
    counts = np.zeros((n_samples, n_bins), dtype=np.int64)
    keep = 1.0 - epsilon
    for n in prange(n_samples):
        b = 0
        for s in range(n_sites):
            while b + 1 < n_bins and s >= bin_starts[b + 1]:
                b += 1
            j = selected[s]
            l0 = gl[n, j, 0]
            l1 = gl[n, j, 1]
            l2 = gl[n, j, 2]
            q0 = laws[n, s, 0]
            q2 = laws[n, s, 1]
            q1 = max(0.0, (1.0 - q0) - q2)
            redraw = epsilon * (q0 * l0 + q1 * l1 + q2 * l2)
            m0, m1, m2 = misread_unordered(l0, l1, l2, allele_misread)
            m0 = keep * m0 + redraw
            m1 = keep * m1 + redraw
            m2 = keep * m2 + redraw
            mixed[n, s, 0] = m0
            mixed[n, s, 1] = m1
            mixed[n, s, 2] = m2
            if observed[n, j] and max(m0, m1, m2) - min(m0, m1, m2) > INFORMATIVE_SPREAD:
                counts[n, b] += 1
    return mixed, counts


def painting_mixed(gl, selected, laws, observed, epsilon, allele_misread, bin_starts):
    """_painting_mixed on read-only views of its inputs (the declared layout)."""
    return _painting_mixed(_frozen(gl, np.float64), _frozen(selected, np.int64), _frozen(laws, np.float64),
                           _frozen(observed, np.bool_), float(epsilon), float(allele_misread),
                           _frozen(bin_starts, np.int64))


def _divisors(counts, correlation, bins_per_reference_window):
    """float64[N, B]: 1 + (n - 1) r with n each bin's reference-window total of the informative counts [N, B]."""
    group = int(bins_per_reference_window)
    window = np.add.reduceat(counts, np.arange(0, counts.shape[1], group), axis=1)
    counts = np.repeat(window, group, axis=1)[:, : counts.shape[1]]
    return 1.0 + np.maximum(counts - 1, 0) * float(correlation)


def design_effects(mixed, observed, bin_starts, correlation, bins_per_reference_window):
    """float64[N, B]: 1 + (n - 1) r per sample and bin, n the informative selected sites (observed, mixed-likelihood
    spread above INFORMATIVE_SPREAD) of the bin's reference window (painting.emissions.design_effect)."""
    spread = mixed.max(axis=2) - mixed.min(axis=2)
    informative = np.asarray(observed, dtype=bool) & (spread > INFORMATIVE_SPREAD)
    counts = np.add.reduceat(informative.astype(np.int64), np.asarray(bin_starts, dtype=np.int64), axis=1)
    return _divisors(counts, correlation, bins_per_reference_window)


def held_out_pair_masses(component, pair_states, pair_masses, mixed, observed, released, *, emission_log_floor,
                         bins_per_reference_window, divisor=None):
    """float64[n, L_s]: the held-out mass of ``released`` int64 [n, B, 2] (each sample's released class pair per
    bin; -1 none) at every selected site of ``component`` (its states, bins and release-chain strength
    ``transitions.site_correlation``), from the stored pairs ``pair_states`` uint8 [n, B, P, 2] and ``pair_masses``
    float32 [n, B, P] of the same n samples and the painting's mixed likelihoods ``mixed`` float64 [n, L_s, 3] with
    observation flags ``observed`` bool [n, L_s] at the selected sites (module docstring); ``divisor`` float64
    [n, B]: the design effects when the caller has them (design_effects)."""
    states, bins = component.states, component.bins
    site_bin = np.repeat(np.arange(bins.n_bins, dtype=np.int64), np.asarray(bins.stops) - np.asarray(bins.starts))
    mixed = np.ascontiguousarray(mixed, dtype=np.float64)
    if divisor is None:
        divisor = design_effects(mixed, observed, bins.starts, component.transitions.site_correlation,
                                 bins_per_reference_window)
    alt = np.vstack((state_alt_probabilities(states.named_alleles), np.asarray(states.background_frequency)[None, :]))
    return _held_out_kernel(
        _frozen(mixed, np.float64),
        _frozen(observed, np.bool_),
        _frozen(alt, np.float64),
        _frozen(states.background_frequency, np.float64),
        _frozen(site_bin, np.int64),
        _frozen(divisor, np.float64),
        _frozen(pair_states, np.uint8),
        _frozen(pair_masses, np.float32),
        _frozen(released, np.int64),
        float(math.exp(emission_log_floor)),
    )


def released_pairs(component):
    """int64[N, B, 2]: each sample's released class pair per bin where both tracks are named (the refit's carriers),
    else -1."""
    labels = np.asarray(component.labels)
    named = (labels[:, 0, :] >= 0) & (labels[:, 1, :] >= 0)
    classes = np.transpose(np.asarray(component.classes, dtype=np.int64), (0, 2, 1))
    return np.where(named[:, :, None], classes, -1)


def carrier_weights(painting, component, panel, gl, observed, sites, emission_cohort):
    """float64[N, L]: the held-out weight w of every sample's released class pair at each panel site of ``component``
    (1 where the sample does not have both tracks named there; the full-data mass on the read-state route; module
    docstring). ``gl`` float64 [N, L, 3]: the raw
    genotype likelihoods at the panel sites; ``observed`` bool [N, L] every sample's observation flags there (the
    painting reads every sample); ``sites`` int64 [L] the panel sites' evidence columns; ``emission_cohort`` the
    redraw law of the painting's emissions (the calibration's reference law)."""
    from ...core.errors import InvariantError
    from .parameters import WEIGHT_BLOCK_BYTES

    n_samples = len(component.eligible)
    weights = np.ones((n_samples, len(sites)))
    bins = component.bins
    if bins.n_bins == 0:
        return weights
    if component.pair_masses is None or component.pair_states is None:
        raise InvariantError("the refit's held-out carrier weights need the painting's pair masses")
    released = released_pairs(component)
    positions = np.asarray(panel.positions, dtype=np.int64)
    site_bin = np.searchsorted(bins.edges, positions, side="right") - 1
    inside = np.flatnonzero((site_bin >= 0) & (site_bin < bins.n_bins))
    inside_bin = site_bin[inside]
    selected = np.asarray(component.states.site_indices, dtype=np.int64)
    columns = np.asarray(sites, dtype=np.int64)[selected]
    # Panel sites the painting never reads keep the full-data mass of their bin's released pair (stored float32 and
    # uint8, read in place: _released_masses).
    full = _full_masses(component, released)
    gl_route = painting.parameters.read_classes == 1
    group = painting.parameters.reference_snps_per_bin // painting.parameters.snps_per_bin
    # Sample blocks bound every temporary of the weights: per sample the panel-site row of the full mass (8 L bytes)
    # and, on the genotype-likelihood route, the mixed likelihoods, redraw laws, held-out masses and observation flags
    # at the selected sites (24 + 16 + 8 + 1 bytes each).
    per_sample = 8 * len(sites) + (49 * len(selected) if gl_route else 0)
    block = max(1, int(WEIGHT_BLOCK_BYTES // max(1, per_sample)))
    starts = np.asarray(bins.starts, dtype=np.int64)
    for start in range(0, n_samples, block):
        stop = min(n_samples, start + block)
        if len(inside) == len(sites):
            # mode "clip" writes into out without the buffer mode "raise" makes (the indices are bins of the component)
            np.take(full[start:stop], inside_bin, axis=1, out=weights[start:stop], mode="clip")
        else:
            weights[start:stop, inside] = full[start:stop][:, inside_bin]
        if not gl_route:
            # Read-state route: the full-data mass (module docstring).
            continue
        laws = gather_laws(emission_cohort, columns, slice(start, stop))
        mixed, counts = painting_mixed(gl[start:stop], selected, laws, observed[start:stop],
                                       painting.robustness_epsilon, painting.allele_misread, starts)
        del laws
        weights[start:stop, selected] = held_out_pair_masses(
            component, component.pair_states[start:stop], component.pair_masses[start:stop], mixed,
            np.asarray(observed[start:stop])[:, selected], released[start:stop],
            emission_log_floor=painting.parameters.emission_log_floor, bins_per_reference_window=group,
            divisor=_divisors(counts, component.transitions.site_correlation, group),
        )
        del mixed, counts
    return weights


@kernel(overloads=_OVERLOADS["_released_masses"], cache=True, parallel=True, nogil=True)
def _released_masses(pair_states, pair_masses, released):
    """float64[N, B]: the stored mass of each sample's released class pair per bin (1 where none is released), read
    from the stored uint8 pairs and float32 masses in place. Parallel over samples."""
    n_samples, n_bins, top, _ = pair_states.shape
    out = np.ones((n_samples, n_bins))
    for sample in prange(n_samples):
        for b in range(n_bins):
            a0 = released[sample, b, 0]
            a1 = released[sample, b, 1]
            if a0 < 0 or a1 < 0:
                continue
            first = min(a0, a1)
            second = max(a0, a1)
            mass = 0.0
            for slot in range(top):
                if pair_states[sample, b, slot, 0] == first and pair_states[sample, b, slot, 1] == second:
                    mass += np.float64(pair_masses[sample, b, slot])
            out[sample, b] = mass
    return out


def _full_masses(component, released):
    """float64[N, B]: the stored mass of each sample's released class pair per bin (1 where none is released)."""
    return _released_masses(_frozen(component.pair_states, np.uint8), _frozen(component.pair_masses, np.float32),
                            _frozen(released, np.int64))
