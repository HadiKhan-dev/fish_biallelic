"""Posterior carrier masses of the founder refit (FR08, 4.34; posterior carriers, 4.36).

The refit's carriers are the painting's decoded pair path (ComponentPainting.paths) wherever both tracks are singleton
anchored classes, with no release gate (carrier_pairs). A carrier cell (sample n at panel site j) enters the refit
table with the weight w = the painting's posterior mass of the carrier's class pair at the site's bin WITH THE SITE'S
OWN EVIDENCE REMOVED, and is scored as

    (1 - delta) P' + delta B,    delta = 1 - w,

P' the refit's mixed likelihoods (science.shared.observation) and B the cohort likelihood: a wrong label explains the
cell by a cohort draw. Every count the refit makes (carrier classes, supporters) counts the cell by the carrier's mass
of the ROW it counts for: the summed (held-out) mass of the stored pairs that contain the row's class, whatever the
partner (a sample carries a row with every pair that names it). The remainder 1 - sum of the stored masses carries no
row and no pair: it is mostly the panel-error states, which emit as BACKGROUND, and rare pairs, so in the likelihood
it is part of the cohort draw B and in the counts it counts as no carrier.

Held out exactly, without another decode: the painting's emission of a bin is a product of per-site factors, each
site's (floored) probability under the state pair raised to 1 / D, D = 1 + (n - 1) r the bin's design effect at the
release chain's strength (PaintingTransitions.site_correlation; n informative sites of the reference window). The bin
posterior therefore factors as gamma_b(s) = gamma_b^-j(s) e_j(s) / Z, and

    gamma_b^-j(pair) = [gamma_b(pair) / e_j(pair)] / sum_s gamma_b(s) / e_j(s),

holding the chain, its model and the design effects fixed (a row's held-out mass sums the held-out masses of the
stored pairs that contain it). The product keeps the PAIR_MASS_TOP largest faithful pair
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
mass. A carrier pair outside the stored pairs has weight 0 (its rows keep the masses of the stored pairs naming them).
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from ...contracts.painting import state_alt_probabilities
from ...core.kernels import kernel, overload_table
from ..painting.parameters import INFORMATIVE_SPREAD
from ..shared.cohort import gather_laws
from ..shared.observation import misread_unordered

__all__ = ["design_effects", "painting_mixed", "held_out_pair_masses", "held_out_masses", "carrier_pairs",
           "carrier_labels", "carrier_masses"]

# Every kernel input is a read-only C-contiguous view (_frozen): frozen painting records (states, bins, the stored
# pairs) and freshly computed arrays then share one declared layout, so the warm-up compiles the signature the refit
# calls (4.34 review B #1).
_OVERLOADS = overload_table(
    {
        "_site_log_factor": "f64[3]:ro, i64*2, f64*2, b, f64*2",
        "_painting_mixed": "f64[3]:ro, i64[1]:ro, f64[3]:ro, b[2]:ro, f64*2, i64[1]:ro",
        "_held_out_kernel": (
            "f64[3]:ro, b[2]:ro, f64[2]:ro, f64[1]:ro, i64[1]:ro, "
            "f64[2]:ro, u8[4]:ro, f32[3]:ro, i64[3]:ro, f64"
        ),
        "_carrier_bin_masses": "u8[4]:ro, f32[3]:ro, i64[3]:ro",
    }
)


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
    if probability <= 0.0:
        return -744.4400719213812 / divisor  # log(5e-324): finite fallback when floor_probability underflows to 0.0
    return math.log(probability) / divisor


@kernel(overloads=_OVERLOADS["_held_out_kernel"], cache=True, parallel=True, nogil=True)
def _held_out_kernel(mixed, observed, alt, background, site_bin, divisor, pair_states, pair_masses, released,
                     floor_probability):
    """float64[N, L_s, 3]: per sample and selected site, the held-out masses of the carrier class pair ``released``
    int64 [N, B, 2] (track order; -1: none, masses 1) of the site's bin: [0] of the pair, [1] of track 0's class
    and [2] of track 1's class (each summed over the stored pairs that contain it; module docstring). ``alt``
    [S, L_s] holds every state's ALT probability (BACKGROUND last). Parallel over samples."""
    n_samples, n_sites, _ = mixed.shape
    n_classes = alt.shape[0] - 1
    top = pair_masses.shape[2]
    out = np.ones((n_samples, n_sites, 3))
    for sample in prange(n_samples):
        log_w = np.empty(top, dtype=np.float64)
        for site in range(n_sites):
            b = site_bin[site]
            if b < 0:
                continue
            a0 = released[sample, b, 0]
            a1 = released[sample, b, 1]
            if a0 < 0 or a1 < 0:
                continue
            first = min(a0, a1)
            second = max(a0, a1)
            stored = 0.0
            for slot in range(top):
                stored += np.float64(pair_masses[sample, b, slot])
            remainder = max(0.0, 1.0 - stored)
            # Without the focal site's factor each stored pair keeps its mass (an unobserved site: the full-data
            # masses, as at the sites the painting does not read); with it, its mass over its own factor.
            held = observed[sample, site]
            if not held:
                pair = 0.0
                row0 = 0.0
                row1 = 0.0
                for slot in range(top):
                    mass = np.float64(pair_masses[sample, b, slot])
                    if mass <= 0.0:
                        continue
                    s0 = np.int64(pair_states[sample, b, slot, 0])
                    s1 = np.int64(pair_states[sample, b, slot, 1])
                    if s0 == first and s1 == second:
                        pair += mass
                    if s0 == a0 or s1 == a0:
                        row0 += mass
                    if s0 == a1 or s1 == a1:
                        row1 += mass
                out[sample, site, 0] = min(1.0, pair)
                out[sample, site, 1] = min(1.0, row0)
                out[sample, site, 2] = min(1.0, row1)
                continue
            # P8-08: accumulate held-out weights in log space shifted by per-site peak so extreme
            # emission_log_floor (< -709) never overflows exp(own - factor) to inf / NaN.
            d = divisor[sample, b]
            peak = -np.inf
            for slot in range(top):
                mass = np.float64(pair_masses[sample, b, slot])
                if mass <= 0.0:
                    log_w[slot] = -np.inf
                    continue
                s0 = np.int64(pair_states[sample, b, slot, 0])
                s1 = np.int64(pair_states[sample, b, slot, 1])
                factor = _site_log_factor(mixed, sample, site, alt[s0, site], alt[s1, site],
                                          s0 == s1 and s0 < n_classes, floor_probability, d)
                lw = math.log(mass) - factor
                log_w[slot] = lw
                if lw > peak:
                    peak = lw
            lw_rem = -np.inf
            if remainder > 0.0:
                factor_bg = _site_log_factor(mixed, sample, site, background[site], background[site], False,
                                             floor_probability, d)
                lw_rem = math.log(remainder) - factor_bg
                if lw_rem > peak:
                    peak = lw_rem
            if not math.isfinite(peak):
                out[sample, site, 0] = 0.0
                out[sample, site, 1] = 0.0
                out[sample, site, 2] = 0.0
                continue
            total = 0.0
            pair = 0.0
            row0 = 0.0
            row1 = 0.0
            for slot in range(top):
                lw = log_w[slot]
                if not math.isfinite(lw):
                    continue
                s0 = np.int64(pair_states[sample, b, slot, 0])
                s1 = np.int64(pair_states[sample, b, slot, 1])
                term = math.exp(lw - peak)
                total += term
                if s0 == first and s1 == second:
                    pair += term
                if s0 == a0 or s1 == a0:
                    row0 += term
                if s0 == a1 or s1 == a1:
                    row1 += term
            if math.isfinite(lw_rem):
                total += math.exp(lw_rem - peak)
            if total <= 0.0:
                out[sample, site, 0] = 0.0
                out[sample, site, 1] = 0.0
                out[sample, site, 2] = 0.0
                continue
            out[sample, site, 0] = min(1.0, pair / total)
            out[sample, site, 1] = min(1.0, row0 / total)
            out[sample, site, 2] = min(1.0, row1 / total)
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


def _divisors(counts, correlation, window_index):
    """float64[N, B]: 1 + (n - 1) r with n each bin's reference-window total of the informative counts [N, B]
    grouped by ``window_index`` int64[B]."""
    n_bins = counts.shape[1]
    if n_bins == 0:
        return np.ones((counts.shape[0], 0), dtype=np.float64)
    w_idx = np.asarray(window_index, dtype=np.int64)
    if w_idx.ndim != 1 or len(w_idx) != n_bins:
        raise ValueError(f"window_index must have shape ({n_bins},); got {w_idx.shape}")
    if n_bins > 1 and np.any(w_idx[1:] < w_idx[:-1]):
        raise ValueError("window_index must be non-decreasing")
    w_starts = np.r_[0, np.flatnonzero(w_idx[1:] != w_idx[:-1]) + 1]
    window = np.add.reduceat(counts, w_starts, axis=1)
    lengths = np.diff(np.r_[w_starts, n_bins])
    local_w = np.repeat(np.arange(len(w_starts), dtype=np.int64), lengths)
    return 1.0 + np.maximum(window[:, local_w] - 1, 0) * float(correlation)


def _bin_informative_counts(
    informative: np.ndarray,
    bin_starts: np.ndarray,
    bin_stops: np.ndarray | None = None,
) -> np.ndarray:
    """int64[N, B]: exact informative-site counts per bin via prefix sums (handles empty bins and gaps)."""
    starts = np.asarray(bin_starts, dtype=np.int64)
    n_samples, n_sites = informative.shape
    if len(starts) == 0:
        return np.zeros((n_samples, 0), dtype=np.int64)
    if bin_stops is None:
        stops = np.empty_like(starts)
        if len(starts) > 1:
            stops[:-1] = starts[1:]
        stops[-1] = n_sites
    else:
        stops = np.maximum(np.asarray(bin_stops, dtype=np.int64), starts)
    csum = np.zeros((n_samples, n_sites + 1), dtype=np.int64)
    np.cumsum(informative, axis=1, dtype=np.int64, out=csum[:, 1:])
    return csum[:, stops] - csum[:, starts]


def design_effects(mixed, observed, bin_starts, correlation, window_index, *, bin_stops=None):
    """float64[N, B]: 1 + (n - 1) r per sample and bin, n the informative selected sites (observed, mixed-likelihood
    spread above INFORMATIVE_SPREAD) of the bin's reference window (``window_index`` int64[B];
    painting.emissions.design_effect)."""
    starts = np.asarray(bin_starts, dtype=np.int64)
    if len(starts) == 0:
        return np.ones((mixed.shape[0], 0), dtype=np.float64)
    spread = mixed.max(axis=2) - mixed.min(axis=2)
    informative = np.asarray(observed, dtype=bool) & (spread > INFORMATIVE_SPREAD)
    counts = _bin_informative_counts(informative, starts, bin_stops)
    return _divisors(counts, correlation, window_index)


def held_out_pair_masses(component, pair_states, pair_masses, mixed, observed, released, *, emission_log_floor,
                         divisor=None):
    """float64[n, L_s]: the held-out mass of the pair ``released`` (held_out_masses' first plane)."""
    return held_out_masses(component, pair_states, pair_masses, mixed, observed, released,
                           emission_log_floor=emission_log_floor, divisor=divisor)[:, :, 0]


def held_out_masses(component, pair_states, pair_masses, mixed, observed, released, *, emission_log_floor,
                    divisor=None):
    """float64[n, L_s, 3]: the held-out masses of ``released`` int64 [n, B, 2] (each sample's carrier class pair per
    bin in track order; -1 none): of the pair and of each track's class (_held_out_kernel), at every selected site of
    ``component`` (its states, bins and release-chain strength
    ``transitions.site_correlation``), from the stored pairs ``pair_states`` uint8 [n, B, P, 2] and ``pair_masses``
    float32 [n, B, P] of the same n samples and the painting's mixed likelihoods ``mixed`` float64 [n, L_s, 3] with
    observation flags ``observed`` bool [n, L_s] at the selected sites (module docstring); ``divisor`` float64
    [n, B]: the design effects when the caller has them (design_effects)."""
    states, bins = component.states, component.bins
    starts = np.asarray(bins.starts, dtype=np.int64)
    stops = np.asarray(bins.stops, dtype=np.int64)
    mixed = np.ascontiguousarray(mixed, dtype=np.float64)
    n_sel = int(mixed.shape[1])
    if (
        bins.n_bins > 0
        and int(starts[0]) == 0
        and int(stops[-1]) == n_sel
        and bool(np.all(stops >= starts))
        and (bins.n_bins == 1 or bool(np.array_equal(starts[1:], stops[:-1])))
    ):
        site_bin = np.repeat(np.arange(bins.n_bins, dtype=np.int64), stops - starts)
    else:
        site_bin = np.full(n_sel, -1, dtype=np.int64)
        for b in range(bins.n_bins):
            lo = max(0, int(starts[b]))
            hi = min(n_sel, int(stops[b]))
            if hi > lo:
                site_bin[lo:hi] = b
    if divisor is None:
        divisor = design_effects(mixed, observed, starts, component.transitions.site_correlation,
                                 bins.window_index, bin_stops=stops)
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


def carrier_pairs(component):
    """int64[N, B, 2]: each sample's carrier class pair per bin in track order, the decoded pair path
    (ComponentPainting.paths) where both tracks are singleton anchored classes and the sample is eligible, else -1:
    the refit's carriers, read with their posterior masses and no release gate (module docstring)."""
    if component.paths is None:
        from ...core.errors import InvariantError

        raise InvariantError("the refit's posterior carriers need the painting's decoded pair path")
    states = component.states
    anchored = np.asarray(states.anchored, dtype=bool)
    singleton = np.zeros(states.n_states, dtype=bool)
    singleton[:-1] = anchored & np.asarray([len(members) == 1 for members in states.classes], dtype=bool)
    paths = np.asarray(component.paths, dtype=np.int64)
    named = (paths >= 0) & singleton[np.maximum(paths, 0)] & np.asarray(component.eligible, dtype=bool)[:, None, None]
    both = named[:, 0, :] & named[:, 1, :]
    return np.where(both[:, :, None], np.transpose(paths, (0, 2, 1)), -1)


def carrier_labels(component, positions):
    """int16[N, 2, L]: the founder rows of the carrier pairs (carrier_pairs) at bp ``positions`` (sorted); -1 outside
    the bins and where a sample has no carrier pair (the carrier set of the refit and of the site allele-loss
    estimator)."""
    positions = np.asarray(positions, dtype=np.int64)
    n_samples = len(component.eligible)
    result = np.full((n_samples, 2, len(positions)), -1, dtype=np.int16)
    bins = component.bins
    if bins.n_bins == 0:
        return result
    pairs = carrier_pairs(component)
    rows = np.full(component.states.n_states, -1, dtype=np.int64)
    for state, members in enumerate(component.states.classes):
        if len(members) == 1:
            rows[state] = members[0]
    labels = np.where(pairs >= 0, rows[np.maximum(pairs, 0)], -1)
    site_bin = np.searchsorted(bins.edges, positions, side="right") - 1
    inside = (site_bin >= 0) & (site_bin < bins.n_bins)
    result[:, :, inside] = np.transpose(labels[:, site_bin[inside], :], (0, 2, 1))
    return result


def carrier_masses(painting, component, panel, gl, observed, sites, emission_cohort):
    """float64[N, L, 3]: the posterior masses of every sample's carrier pair (carrier_pairs) at each panel site of
    ``component``: [0] of the pair (held out at the painted sites on the genotype-likelihood route, the weight w of
    the cell's mixture), [1] and [2] of track 0's and track 1's class (the masses the refit's counts read); 1 where
    the sample has no carrier pair; the full-data masses on the read-state route (module docstring). ``gl``
    float64 [N, L, 3]: the raw genotype likelihoods at the panel sites; ``observed`` bool [N, L] every sample's
    observation flags there (the painting reads every sample); ``sites`` int64 [L] the panel sites' evidence columns;
    ``emission_cohort`` the redraw law of the painting's emissions (the calibration's reference law)."""
    from ...core.errors import InvariantError
    from .parameters import WEIGHT_BLOCK_BYTES

    n_samples = len(component.eligible)
    masses = np.ones((n_samples, len(sites), 3))
    bins = component.bins
    if bins.n_bins == 0:
        return masses
    if component.pair_masses is None or component.pair_states is None:
        raise InvariantError("the refit's posterior carrier masses need the painting's pair masses")
    carriers = carrier_pairs(component)
    positions = np.asarray(panel.positions, dtype=np.int64)
    site_bin = np.searchsorted(bins.edges, positions, side="right") - 1
    inside = np.flatnonzero((site_bin >= 0) & (site_bin < bins.n_bins))
    inside_bin = site_bin[inside]
    selected = np.asarray(component.states.site_indices, dtype=np.int64)
    columns = np.asarray(sites, dtype=np.int64)[selected]
    gl_route = painting.parameters.read_classes == 1
    # Sample blocks bound every temporary of the masses: per sample the bin row of the full masses and the panel-site
    # row of the masses (24 (B + L) bytes) and, on the genotype-likelihood route, the mixed likelihoods, redraw laws,
    # held-out masses and observation flags at the selected sites (24 + 16 + 24 + 1 bytes each).
    per_sample = 24 * (bins.n_bins + len(sites)) + (65 * len(selected) if gl_route else 0)
    block = max(1, int(WEIGHT_BLOCK_BYTES // max(1, per_sample)))
    starts = np.asarray(bins.starts, dtype=np.int64)
    stops = np.asarray(bins.stops, dtype=np.int64)
    contiguous_bins = (
        int(starts[0]) == 0
        and int(stops[-1]) == len(selected)
        and bool(np.all(stops >= starts))
        and (bins.n_bins == 1 or bool(np.array_equal(starts[1:], stops[:-1])))
    )
    for start in range(0, n_samples, block):
        stop = min(n_samples, start + block)
        # Panel sites the painting never reads keep the full-data masses of their bin's carrier pair (stored float32
        # and uint8, read in place: _carrier_bin_masses).
        full = _carrier_bin_masses(_frozen(component.pair_states[start:stop], np.uint8),
                                   _frozen(component.pair_masses[start:stop], np.float32),
                                   _frozen(carriers[start:stop], np.int64))
        masses[start:stop, inside, :] = full[:, inside_bin, :]
        del full
        if not gl_route:
            # Read-state route: the full-data masses (module docstring).
            continue
        laws = gather_laws(emission_cohort, columns, slice(start, stop))
        mixed, counts = painting_mixed(gl[start:stop], selected, laws, observed[start:stop],
                                       painting.robustness_epsilon, painting.allele_misread, starts)
        del laws
        obs_sel = np.asarray(observed[start:stop])[:, selected]
        div = (
            _divisors(counts, component.transitions.site_correlation, bins.window_index)
            if contiguous_bins
            else design_effects(mixed, obs_sel, starts, component.transitions.site_correlation,
                                bins.window_index, bin_stops=stops)
        )
        masses[start:stop, selected, :] = held_out_masses(
            component, component.pair_states[start:stop], component.pair_masses[start:stop], mixed,
            obs_sel, carriers[start:stop],
            emission_log_floor=painting.parameters.emission_log_floor,
            divisor=div,
        )
        del mixed, counts, div
    return masses


@kernel(overloads=_OVERLOADS["_carrier_bin_masses"], cache=True, parallel=True, nogil=True)
def _carrier_bin_masses(pair_states, pair_masses, carriers):
    """float64[N, B, 3]: the stored masses of each sample's carrier class pair per bin (track order): [0] of the pair,
    [1] and [2] of each track's class summed over the stored pairs that contain it (1 where the sample has no carrier
    pair), read from the stored uint8 pairs and float32 masses in place. Parallel over samples."""
    n_samples, n_bins, top, _ = pair_states.shape
    out = np.ones((n_samples, n_bins, 3))
    for sample in prange(n_samples):
        for b in range(n_bins):
            a0 = carriers[sample, b, 0]
            a1 = carriers[sample, b, 1]
            if a0 < 0 or a1 < 0:
                continue
            first = min(a0, a1)
            second = max(a0, a1)
            pair = 0.0
            row0 = 0.0
            row1 = 0.0
            for slot in range(top):
                mass = np.float64(pair_masses[sample, b, slot])
                s0 = np.int64(pair_states[sample, b, slot, 0])
                s1 = np.int64(pair_states[sample, b, slot, 1])
                if s0 == first and s1 == second:
                    pair += mass
                if s0 == a0 or s1 == a0:
                    row0 += mass
                if s0 == a1 or s1 == a1:
                    row1 += mass
            out[sample, b, 0] = min(1.0, pair)
            out[sample, b, 1] = min(1.0, row0)
            out[sample, b, 2] = min(1.0, row1)
    return out
