"""Posterior-expected exposure of candidate parent edges and parent pairs (exposure gate input).

From the exact per-bin source marginals (unordered founder pairs of each sample), an edge child-parent
is "matched" in a bin with the expected probability that the child's pair shares an anchored founder
with the parent's, and "exposed" with the probability that the bin can test it (a match, or both
pairs fully anchored and disjoint). A panel pair (child, parent, parent) is likewise explained when
one parent can supply each child founder. Evidence-free samples contribute nothing; unanchored
named trajectories and BACKGROUND are never identity evidence.

Every quantity is a function of the unordered pair masses (S (S + 1) / 2 per sample and bin), which
replace the ordered marginals once the projection is built (half their size). The joint presence
features are formed inside the edge and pair loops to avoid additional persistent
N x B x S (S + 1) / 2 arrays. Three such float64 arrays would occupy about 7.6 GB at N = 320,
K = 30. Cost O((E + T) B S^2 / 2).

Method: docs/methods/pedigree.md#exposure-and-junction-counts
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numba import prange

from ...core.kernels import kernel
from .kernels.decision import OVERLOADS
from .numerical_parameters import SELECTOR_SWITCH_FLOOR

# Default nominal genetic span (0.20 cM = 0.002 M, matching H12 reference_window_morgans) of one exposure bin.
NOMINAL_EXPOSURE_BIN_MORGANS = 0.002
_ZERO_SWITCH_THRESHOLD = SELECTOR_SWITCH_FLOOR * (1.0 + 1e-9)


def _validate_nominal_morgans(nominal_morgans: float) -> float:
    nom = float(nominal_morgans)
    if not np.isfinite(nom) or nom <= 0.0:
        raise ValueError(f"nominal_morgans must be finite and positive; got {nominal_morgans!r}")
    return nom


def bin_morgan_weights(
    selector_switch_probability: np.ndarray,
    nominal_morgans: float = NOMINAL_EXPOSURE_BIN_MORGANS,
    *,
    switch_clip: float = 0.499999,
    fallback_uniform: bool = True,
) -> np.ndarray:
    """float64[B]: Morgan-weighted nominal bin weights of one component from its ``B - 1`` meiotic switch probabilities.

    Each bin receives its trapezoidal genetic span divided by ``nominal_morgans``: endpoint bins take half their single
    adjacent edge distance (``0.5 * d[0]`` and ``0.5 * d[-1]``), and interior bins take ``0.5 * (d[b - 1] + d[b])``.
    For every ``B >= 2``, ``weights.sum() == sum(d) / nominal_morgans`` identically under bin refinement. Edges at or
    below the zero-recombination floor ``SELECTOR_SWITCH_FLOOR`` contribute ``0.0`` Morgans so a ``ΔM = 0`` coldspot
    cannot hijack exposure. Strictly mirror-symmetric under chromosome reversal. When total genetic length is zero
    (``B == 1`` or all ``ΔM == 0``), returns equal unit weights if ``fallback_uniform`` is True, else zeros so a
    genome-wide caller can apply the uniform fallback only when every informative component has zero unfloored span.
    """
    nom = _validate_nominal_morgans(nominal_morgans)
    switch = np.asarray(selector_switch_probability, dtype=np.float64)
    n_bins = len(switch) + 1
    if n_bins == 1:
        return np.ones(1, dtype=np.float64) if fallback_uniform else np.zeros(1, dtype=np.float64)
    effective = np.where(switch <= _ZERO_SWITCH_THRESHOLD, 0.0, np.minimum(switch, float(switch_clip)))
    distances = -0.5 * np.log1p(-2.0 * effective)
    weights = np.empty(n_bins, dtype=np.float64)
    weights[0] = 0.5 * distances[0]
    weights[-1] = 0.5 * distances[-1]
    if n_bins > 2:
        weights[1:-1] = 0.5 * (distances[:-1] + distances[1:])
    if float(weights.sum()) <= 0.0:
        return np.ones(n_bins, dtype=np.float64) if fallback_uniform else np.zeros(n_bins, dtype=np.float64)
    return np.ascontiguousarray(weights / nom, dtype=np.float64)


def genome_has_positive_exposure(
    selectors: Iterable[np.ndarray],
    nominal_morgans: float = NOMINAL_EXPOSURE_BIN_MORGANS,
    *,
    switch_clip: float = 0.499999,
) -> bool:
    """True when at least one informative component has positive unfloored Morgan exposure.

    Uses ``bin_morgan_weights(..., fallback_uniform=False)`` across all components so the genome-wide fallback
    decision matches per-contig ``SELECTOR_SWITCH_FLOOR`` masking and is unaffected by floor residuals in
    ``MaterialAxis.morgans``.
    """
    nom = _validate_nominal_morgans(nominal_morgans)
    return any(
        float(bin_morgan_weights(sel, nom, switch_clip=switch_clip, fallback_uniform=False).sum()) > 0.0
        for sel in selectors
    )


@kernel(overloads=OVERLOADS["exposure._unit"], cache=True, inline="always", nogil=True)
def _unit(value):
    return min(1.0, max(0.0, value))


@kernel(overloads=OVERLOADS["exposure._presence"], cache=True, parallel=True, nogil=True)
def _presence(masses, feature_of, state_anchored, pair_anchored, available):
    """both [N, B]: mass of fully anchored distinct pairs; any / full presence [N, B, S]: mass of
    pairs containing an anchored founder (with any partner / with an anchored partner), minus the
    homozygous pair. ``feature_of`` [S, S] maps an unordered pair to its feature."""
    n_samples, n_bins, n_features = masses.shape
    n_states = state_anchored.shape[0]
    both = np.zeros((n_samples, n_bins), dtype=np.float64)
    any_presence = np.zeros((n_samples, n_bins, n_states), dtype=np.float64)
    full_presence = np.zeros((n_samples, n_bins, n_states), dtype=np.float64)
    for sample in prange(n_samples):
        if not available[sample]:
            continue
        for block in range(n_bins):
            for first in range(n_states):
                any_mass = 0.0
                full_mass = 0.0
                for other in range(n_states):
                    # p[first, other] + p[other, first], exactly (the diagonal pair twice).
                    pair = masses[sample, block, feature_of[first, other]]
                    ordered_mass = pair + pair if other == first else pair
                    any_mass += ordered_mass
                    full_mass += ordered_mass * state_anchored[other]
                diagonal_mass = masses[sample, block, feature_of[first, first]]
                anchored_first = state_anchored[first]
                any_presence[sample, block, first] = anchored_first * (any_mass - diagonal_mass)
                full_presence[sample, block, first] = anchored_first * (full_mass - diagonal_mass)
            for feature in range(n_features):
                both[sample, block] += masses[sample, block, feature] * pair_anchored[feature]
    return both, any_presence, full_presence


@kernel(overloads=OVERLOADS["exposure._edges"], cache=True, parallel=True, nogil=True)
def _edges(
    masses,
    pair_first,
    pair_second,
    pair_has_anchor,
    pair_anchored,
    available,
    diagonal_required,
    edge_first,
    edge_second,
    both,
    any_presence,
    full_presence,
    bin_weights,
):
    """Symmetric matched and exposed Morgan-weighted bins [N, N] of the requested edges (diagonal: self coverage)."""
    n_samples, n_bins = both.shape
    n_features = len(pair_first)
    matched = np.zeros((n_samples, n_samples), dtype=np.float64)
    exposed = np.zeros((n_samples, n_samples), dtype=np.float64)
    for child in prange(n_samples):
        if available[child] and diagonal_required[child]:
            diagonal = 0.0
            for block in range(n_bins):
                weight = bin_weights[block]
                if weight == 0.0:
                    continue
                present = 0.0
                for feature in range(n_features):
                    present += masses[child, block, feature] * pair_has_anchor[feature]
                diagonal += weight * _unit(present)
            matched[child, child] = diagonal
            exposed[child, child] = diagonal
    # One equal-sized parallel task per requested upper-triangle edge (no triangular tail).
    for edge in prange(len(edge_first)):
        child = edge_first[edge]
        parent = edge_second[edge]
        edge_match = 0.0
        edge_exposure = 0.0
        for block in range(n_bins):
            weight = bin_weights[block]
            if weight == 0.0:
                continue
            block_match = 0.0
            full_nonmatch = 0.0
            for feature in range(n_features):
                first = pair_first[feature]
                second = pair_second[feature]
                child_mass = masses[child, block, feature]
                # Joint presence of the parent: its presence of a homozygous pair, else the anchored
                # pair mass (equal to base's 0/1-weighted sum of the two).
                if first == second:
                    joint_any = any_presence[parent, block, first]
                    joint_full = full_presence[parent, block, first]
                else:
                    joint_any = masses[parent, block, feature] * pair_anchored[feature]
                    joint_full = joint_any
                match_probability = any_presence[parent, block, first] + any_presence[parent, block, second] - joint_any
                full_nonmatch_probability = pair_anchored[feature] * (
                    both[parent, block]
                    - full_presence[parent, block, first]
                    - full_presence[parent, block, second]
                    + joint_full
                )
                block_match += child_mass * match_probability
                full_nonmatch += child_mass * full_nonmatch_probability
            block_match = _unit(block_match)
            edge_match += weight * block_match
            # A disjoint probability mass: inclusion-exclusion can cancel to a tiny negative value,
            # so keep its nonnegative bound and exposure never rounds below the match.
            block_exposure = _unit(block_match + max(0.0, full_nonmatch))
            edge_exposure += weight * block_exposure
        matched[child, parent] = edge_match
        matched[parent, child] = edge_match
        exposed[child, parent] = edge_exposure
        exposed[parent, child] = edge_exposure
    return matched, exposed


@kernel(overloads=OVERLOADS["exposure._pairs"], cache=True, parallel=True, nogil=True)
def _pairs(
    masses,
    pair_first,
    pair_second,
    pair_anchored,
    available,
    trios,
    both,
    any_presence,
    full_presence,
    bin_weights,
):
    """Explained and exposed Morgan-weighted bins [T] of the panel rows (as ``_edges``)."""
    n_bins = both.shape[1]
    n_features = len(pair_first)
    explained = np.zeros(len(trios), dtype=np.float64)
    exposed = np.zeros(len(trios), dtype=np.float64)
    for row in prange(len(trios)):
        child = int(trios[row, 0])
        parent1 = int(trios[row, 1])
        parent2 = int(trios[row, 2])
        if not available[child] or not available[parent1] or not available[parent2]:
            continue
        for block in range(n_bins):
            weight = bin_weights[block]
            if weight == 0.0:
                continue
            block_explained = 0.0
            full_nonexplained = 0.0
            for feature in range(n_features):
                first = pair_first[feature]
                second = pair_second[feature]
                child_mass = masses[child, block, feature]
                if first == second:
                    joint_any1 = any_presence[parent1, block, first]
                    joint_any2 = any_presence[parent2, block, first]
                    joint_full1 = full_presence[parent1, block, first]
                    joint_full2 = full_presence[parent2, block, first]
                else:
                    joint_any1 = masses[parent1, block, feature] * pair_anchored[feature]
                    joint_any2 = masses[parent2, block, feature] * pair_anchored[feature]
                    joint_full1 = joint_any1
                    joint_full2 = joint_any2
                assignment = (
                    any_presence[parent1, block, first] * any_presence[parent2, block, second]
                    + any_presence[parent1, block, second] * any_presence[parent2, block, first]
                    - joint_any1 * joint_any2
                )
                block_explained += child_mass * assignment
                full_assignment = (
                    full_presence[parent1, block, first] * full_presence[parent2, block, second]
                    + full_presence[parent1, block, second] * full_presence[parent2, block, first]
                    - joint_full1 * joint_full2
                )
                full_nonexplained += (
                    child_mass
                    * pair_anchored[feature]
                    * (both[parent1, block] * both[parent2, block] - full_assignment)
                )
            block_explained = _unit(block_explained)
            explained[row] += weight * block_explained
            block_exposure = _unit(block_explained + max(0.0, full_nonexplained))
            exposed[row] += weight * block_exposure
    return explained, exposed


def expected_structure(
    masses: np.ndarray,
    anchored_states: np.ndarray,
    required_edges: np.ndarray,
    trios: np.ndarray,
    available: np.ndarray,
    claim_threads=lambda: None,
    *,
    bin_weights: np.ndarray | None = None,
):
    """(edge matched [N, N], edge exposed [N, N], pair explained [T], pair exposed [T]) in posterior-expected
    weighted painting bins: weighted sums over the bins of ``masses``, so the values of a bin range add over its
    pieces. ``bin_weights`` float64 [B] gives each bin's Morgan weight (default: equal unit weights 1.0 per bin).

    ``masses`` float64 [N, B, S (S + 1) / 2] unordered pair masses (``pair_masses``);
    ``required_edges`` bool [N, N] symmetric (edges to evaluate; the diagonal requests self
    coverage); ``available`` bool [N] gates evidence-free samples to zero.
    """
    n_bins = masses.shape[1]
    if bin_weights is None:
        weights = np.ones(n_bins, dtype=np.float64)
    else:
        weights = np.array(bin_weights, dtype=np.float64, order="C", copy=True)
        if weights.shape != (n_bins,):
            raise ValueError(f"exposure bin_weights shape {weights.shape} differs from bin count {n_bins}")
    n_states = anchored_states.shape[0]
    pair_first, pair_second = np.triu_indices(n_states)
    feature_of = np.empty((n_states, n_states), dtype=np.int64)
    feature_of[pair_first, pair_second] = np.arange(len(pair_first))
    feature_of[pair_second, pair_first] = np.arange(len(pair_first))
    pair_first = np.ascontiguousarray(pair_first, dtype=np.int64)
    pair_second = np.ascontiguousarray(pair_second, dtype=np.int64)
    state_anchored = np.ascontiguousarray(anchored_states, dtype=np.float64)
    pair_anchored = np.ascontiguousarray(state_anchored[pair_first] * state_anchored[pair_second])
    pair_has_anchor = np.ascontiguousarray(np.maximum(state_anchored[pair_first], state_anchored[pair_second]))
    edge_first, edge_second = np.nonzero(np.triu(required_edges & available[:, None] & available[None, :], k=1))
    claim_threads()
    both, any_presence, full_presence = _presence(masses, feature_of, state_anchored, pair_anchored, available)
    claim_threads()
    matched, exposed = _edges(
        masses,
        pair_first,
        pair_second,
        pair_has_anchor,
        pair_anchored,
        available,
        np.ascontiguousarray(np.diag(required_edges)),
        np.ascontiguousarray(edge_first, dtype=np.int64),
        np.ascontiguousarray(edge_second, dtype=np.int64),
        both,
        any_presence,
        full_presence,
        weights,
    )
    claim_threads()
    explained, pair_exposed = _pairs(
        masses,
        pair_first,
        pair_second,
        pair_anchored,
        available,
        np.ascontiguousarray(trios),
        both,
        any_presence,
        full_presence,
        weights,
    )
    return matched, exposed, explained, pair_exposed
