"""Label-free read transitions shared by the child and map chains."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import types

from ...core.kernels import kernel
from ..painting.api import donor_arrival_weights, donor_ratio

_F1 = types.float64[::1]
_F2 = types.float64[:, ::1]
_F3 = types.float64[:, :, ::1]
_F = types.float64
_I = types.int64


@dataclass(frozen=True)
class ForeignReads:
    """Selected-site library inputs for the foreign class. Depth is its Poisson mean."""

    counts: np.ndarray
    error: np.ndarray
    loss: np.ndarray
    survival: np.ndarray
    absent: np.ndarray
    depth: np.ndarray

    def site_weights(self, sites):
        """float64[1, sites, 1]: the one foreign entry's arrival weight."""
        return donor_arrival_weights(sites)


def foreign_reads(builder, sites, samples):
    """Use the painting builder's sample/library inputs on the same selected-site grid, with its foreign depth and
    donor-ratio counts (both zero for QC A's corrected rows, ReadEmissionBuilder.foreign_depth and foreign_counts)."""
    if not builder.foreign_read_share:
        return None
    positions = builder.positions[sites]
    gaps = np.diff(positions, prepend=positions[0]).astype(np.float64)
    libraries = builder.library[samples]
    survival = np.empty((len(libraries), len(sites)))
    loss = np.empty(len(libraries))
    for library in np.unique(libraries):
        use = libraries == library
        model = builder.survivals[library]
        survival[use] = model.survival(gaps)
        loss[use] = model.loss
    survival[:, 0] = 1.0
    depth = builder.foreign_depth(samples)
    return ForeignReads(
        builder.foreign_counts(samples, sites),
        np.ascontiguousarray(builder.error_rate[samples]),
        loss, survival, np.exp(-depth[:, None] * (1.0 - survival)), depth,
    )


@kernel(overloads=((_F2, _F1, _F2, _I, _F3, _F1, _F1, _I, _F2, _F),), cache=True, inline="always", nogil=True)
def configuration_ratios(likelihood, law, alt, site, counts, error, loss, sample, out, allele_misread=0.0):
    """Own count ratios normalized by the own law, followed by the GL-anchored donor ratios."""
    own = len(law)
    for config in range(4):
        mean = 0.0
        for c in range(own):
            mean += law[c] * likelihood[config, c]
        for c in range(own):
            out[config, c] = likelihood[config, c] / mean if mean > 0.0 else 1.0
    if out.shape[1] > own:
        ref, alternate = counts[sample, site]
        depth = ref + alternate
        e, delta = error[sample], loss[sample]
        for config in range(4):
            expected = e if config == 0 else (1.0 - e if config == 3 else 0.5)
            # The one foreign entry: an unlabelled foreign read's allele follows the cohort frequency (BACKGROUND,
            # the last allele row); its fractional allele mixes the independent REF and ALT ratios linearly.
            ratio_ref = donor_ratio(config, 0, alternate, depth, e, delta, expected, allele_misread)
            ratio_alt = donor_ratio(config, 1, alternate, depth, e, delta, expected, allele_misread)
            q = alt[len(alt) - 1, site]
            out[config, own] = q * ratio_alt + (1.0 - q) * ratio_ref


@kernel(overloads=((_F2, _F1, _F, _F, _F1, _F1, _F1),), cache=True, inline="always", nogil=True)
def site_row(transition, law, survival, absent, weights, row, out):
    """One selected-site edge with no emission."""
    own = len(law)
    foreign_mass = 0.0
    arrival = 0.0
    if len(row) > own:
        own_mass = 0.0
        for c in range(own):
            own_mass += row[c]
        for c in range(own, len(row)):
            foreign_mass += row[c]
        arrival = (1.0 - absent) * (own_mass + (1.0 - survival) * foreign_mass)
    restart = (1.0 - survival) * absent * foreign_mass
    for j in range(own):
        value = 0.0
        for i in range(own):
            value += row[i] * transition[i, j]
        out[j] = absent * value + restart * law[j]
    for j in range(own, len(row)):
        out[j] = survival * row[j] + arrival * weights[j - own]


@kernel(overloads=((_F2, _F1, _F, _F, _F1, _F1, _F1),), cache=True, inline="always", nogil=True)
def site_adjoint(transition, law, survival, absent, weights, column, out):
    """Adjoint of one selected-site edge with no emission."""
    own = len(law)
    arrival = 0.0
    restart = 0.0
    if len(column) > own:
        for c in range(own, len(column)):
            arrival += weights[c - own] * column[c]
        arrival *= 1.0 - absent
        for c in range(own):
            restart += law[c] * column[c]
        restart = (1.0 - survival) * (absent * restart + arrival)
    for i in range(own):
        value = 0.0
        for j in range(own):
            value += transition[i, j] * column[j]
        out[i] = absent * value + arrival
    for i in range(own, len(column)):
        out[i] = survival * column[i] + restart


@kernel(overloads=((_F2,),), cache=True, inline="always", nogil=True)
def identity_gap(gap):
    """The final row is shared by all foreign sources. The last column holds same-label persistence."""
    own = gap.shape[0] - 1
    gap[:] = 0.0
    for i in range(own):
        gap[i, i] = 1.0
    gap[own, gap.shape[1] - 1] = 1.0


@kernel(overloads=((_F2, _F2, _F1, _F, _F, _F1, _F2),), cache=True, inline="always", nogil=True)
def append_site(gap, transition, law, survival, absent, weights, out):
    """Compose one site with a gap whose arrivals can vary by destination label."""
    own = len(law)
    width = gap.shape[1] - 1
    persist = gap[own, width]
    restart = (1.0 - survival) * absent
    for i in range(own + 1):
        mass = 0.0
        for k in range(own):
            mass += gap[i, k]
        foreign = persist if i == own else 0.0
        for j in range(own, width):
            foreign += gap[i, j]
        for j in range(own):
            value = 0.0
            for k in range(own):
                value += gap[i, k] * transition[k, j]
            out[i, j] = absent * value + foreign * restart * law[j]
        arrival = (1.0 - absent) * (mass + foreign * (1.0 - survival))
        for j in range(own, width):
            out[i, j] = survival * gap[i, j] + arrival * weights[j - own]
        out[i, width] = persist * survival if i == own else 0.0


@kernel(overloads=((_F2, _F2, _F2),), cache=True, inline="always", nogil=True)
def compose_gap(first, second, out):
    """Compose two gaps in site order; persistence carries the first gap's donor labels."""
    own = first.shape[0] - 1
    width = first.shape[1] - 1
    first_persist, second_persist = first[own, width], second[own, width]
    for i in range(own + 1):
        foreign = first_persist if i == own else 0.0
        for j in range(own, width):
            foreign += first[i, j]
        for j in range(width):
            value = 0.0
            for k in range(own):
                value += first[i, k] * second[k, j]
            out[i, j] = value + foreign * second[own, j]
            if j >= own:
                out[i, j] += first[i, j] * second_persist
        out[i, width] = first_persist * second_persist if i == own else 0.0


@kernel(overloads=tuple((gap, _F1, _F1, types.boolean) for gap in (_F2, types.float32[:, ::1])),
        cache=True, inline="always", nogil=True)
def apply_gap(gap, vector, out, backward):
    """Apply a compressed gap to a row or its adjoint to a column."""
    own = gap.shape[0] - 1
    width = len(vector)
    persist = np.float64(gap[own, width])
    if backward:
        shared = 0.0
        for j in range(width):
            shared += np.float64(gap[own, j]) * vector[j]
        for i in range(own):
            value = 0.0
            for j in range(width):
                value += np.float64(gap[i, j]) * vector[j]
            out[i] = value
        for j in range(own, width):
            out[j] = persist * vector[j] + shared
    else:
        foreign = 0.0
        for j in range(own, width):
            foreign += vector[j]
        for j in range(width):
            value = foreign * np.float64(gap[own, j])
            for i in range(own):
                value += vector[i] * np.float64(gap[i, j])
            if j >= own:
                value += persist * vector[j]
            out[j] = value
