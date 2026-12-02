"""Hidden states and bins of one component's painting HMM.

A component's founder rows are pooled into trajectory classes: rows whose
inference calls (-1 / 0 / 1) agree at every selected site cannot be told apart
by any sample and form one class. The HMM state of one homologue (track) is a
class or BACKGROUND, a haplotype the panel does not represent, whose allele at
each site is drawn from the Beta(1, 1) posterior mean of the class alleles
there. A sample's state is an ordered pair of track states.

Selected sites are the component's kept sites where at least one row is called:
a site without any founder call carries no ancestry evidence (q = 0.5 diagonal
versus off-diagonal structure must not create evidence from no observation).
Bins are runs of about ``snps_per_bin`` consecutive selected sites.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numba import prange, types

from ...contracts.painting import PaintingBins, PaintingStates
from ...core.kernels import kernel

# Sites per gather of the cohort law in with_cohort (bounds its N x sites x 2 temporary).
COHORT_CHUNK_SITES = 65536


def background_alt_frequency(named_alleles: np.ndarray) -> np.ndarray:
    """BACKGROUND's ALT probability per site: (1 + ALT calls) / (2 + calls).

    ``named_alleles`` int8[C, L] holds -1 / 0 / 1; the result is the Beta(1, 1)
    posterior mean of the called class alleles at each site.
    """
    called = named_alleles >= 0
    alt_calls = np.sum(named_alleles == 1, axis=0)
    calls = np.sum(called, axis=0)
    return (1.0 + alt_calls) / (2.0 + calls)


def with_cohort(panels, loo_frequencies):
    """The component panels with their sites' cohort ALT allele frequency attached (ComponentPanel.cohort_alt): the
    mean over samples of q2 + q1 / 2 of the contig's leave-one-out cohort homozygote shares ``loo_frequencies``
    float[N, L, 2], at each panel's contig sites. A panel that already carries it is returned unchanged; None
    leaves the panels as they are."""
    if loo_frequencies is None:
        return tuple(panels)
    out = []
    for panel in panels:
        if panel.cohort_alt is None:
            columns = panel.site_indices()
            frequency = np.empty(len(columns), dtype=np.float64)
            for start in range(0, len(columns), COHORT_CHUNK_SITES):  # bounded temporaries (N x chunk x 2)
                part = np.asarray(loo_frequencies[:, columns[start : start + COHORT_CHUNK_SITES]], dtype=np.float64)
                q0, q2 = part[..., 0], part[..., 1]
                frequency[start : start + COHORT_CHUNK_SITES] = np.mean(
                    q2 + 0.5 * np.maximum(0.0, 1.0 - q0 - q2), axis=0
                )
            panel = replace(panel, cohort_alt=frequency)
        out.append(panel)
    return tuple(out)


def build_states(
    positions: np.ndarray, inference: np.ndarray, kept: np.ndarray, cohort_alt: np.ndarray | None = None
) -> PaintingStates:
    """Trajectory classes of a component's inference calls at its selected sites.

    ``positions`` int64[L], ``inference`` int8[K, L] (-1 / 0 / 1, the pre-fill
    snapshot) and ``kept`` bool[L] of one component panel. Rows with identical
    calls at every selected site share a class. ``cohort_alt`` float64[L] (ComponentPanel.cohort_alt) is BACKGROUND's
    law, the sites' cohort ALT allele frequency; None = the frequency of the panel's own calls.
    """
    called = inference >= 0
    site_indices = np.flatnonzero(kept & np.any(called, axis=0)).astype(np.int64)
    selected = np.ascontiguousarray(inference[:, site_indices], dtype=np.int8)
    classes: list[list[int]] = []
    seen: dict[bytes, int] = {}
    for row in range(selected.shape[0]):
        signature = selected[row].tobytes()
        index = seen.get(signature)
        if index is None:
            seen[signature] = len(classes)
            classes.append([row])
        else:
            classes[index].append(row)
    representatives = np.asarray([members[0] for members in classes], dtype=np.int64)
    named_alleles = np.ascontiguousarray(selected[representatives]).reshape(len(classes), len(site_indices))
    return PaintingStates(
        site_indices=site_indices,
        positions=np.ascontiguousarray(np.asarray(positions, dtype=np.int64)[site_indices]),
        named_alleles=named_alleles,
        classes=tuple(tuple(members) for members in classes),
        background_frequency=(
            background_alt_frequency(named_alleles)
            if cohort_alt is None
            else np.ascontiguousarray(np.asarray(cohort_alt, dtype=np.float64)[site_indices])
        ),
    )


def build_bins(positions: np.ndarray, snps_per_bin: int, reference_snps_per_bin: int) -> PaintingBins:
    """Split the selected sites into reference windows, and every window into bins.

    Reference windows are max(1, L // reference_snps_per_bin) near-equal consecutive runs of the L selected sites;
    each window is split into reference_snps_per_bin // snps_per_bin near-equal consecutive bins (a component with
    fewer than reference_snps_per_bin sites is one window of max(1, L // snps_per_bin) bins). So consecutive groups
    of reference_snps_per_bin // snps_per_bin bins are exactly the reference windows, and the bins of a painting at
    snps_per_bin = reference_snps_per_bin are those windows. The reference size is explicit at every caller.
    """
    positions = np.asarray(positions, dtype=np.int64)
    n_sites = len(positions)
    if n_sites == 0:
        empty = np.zeros(0, dtype=np.int64)
        return PaintingBins(empty, empty.copy(), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64))
    reference = int(reference_snps_per_bin)
    group = reference // int(snps_per_bin)
    n_windows = max(1, n_sites // reference)
    # np.array_split sizes: the first (n mod k) parts hold one extra site.
    base, extra = divmod(n_sites, n_windows)
    window_sizes = np.full(n_windows, base, dtype=np.int64)
    window_sizes[:extra] += 1
    per_window = group if n_sites >= reference else max(1, n_sites // int(snps_per_bin))
    sizes = np.empty(n_windows * per_window, dtype=np.int64)
    for w in range(n_windows):
        base, extra = divmod(int(window_sizes[w]), per_window)
        part = sizes[w * per_window : (w + 1) * per_window]
        part[:] = base
        part[:extra] += 1
    n_bins = len(sizes)
    stops = np.cumsum(sizes)
    starts = stops - sizes
    # Exact integer sums (far below 2**53) divided by the counts: equal to np.mean per bin.
    sums = np.add.reduceat(positions.astype(np.float64), starts)
    centers = sums / sizes
    edges = np.empty(n_bins + 1, dtype=np.int64)
    edges[0] = positions[0]
    edges[1:-1] = (positions[stops[:-1] - 1] + positions[starts[1:]] + 1) // 2
    edges[-1] = positions[-1] + 1
    return PaintingBins(starts.astype(np.int64), stops.astype(np.int64), centers, edges)

# Supported layouts for typed stage routes.
_OVERLOADS = {
    "_local_allele_keys_kernel": (
        (
            types.Array(types.int8, 2, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
        (
            types.Array(types.int8, 2, "C", readonly=True, aligned=True),
            types.Array(types.int64, 1, "C", readonly=True, aligned=True),
            types.Array(types.int64, 1, "C", readonly=True, aligned=True),
        ),
    ),
}


@kernel(overloads=_OVERLOADS["_local_allele_keys_kernel"], cache=True, parallel=True, nogil=True)
def _local_allele_keys_kernel(named_alleles, bin_starts, bin_stops):
    n_classes, n_sites = named_alleles.shape
    n_bins = len(bin_starts)
    keys = np.empty((n_bins, n_classes + 1), dtype=np.int32)
    anchored = np.zeros(n_classes, dtype=np.bool_)
    for class_index in range(n_classes):
        for site in range(n_sites):
            if named_alleles[class_index, site] >= 0:
                anchored[class_index] = True
                break
    for bin_index in prange(n_bins):
        start = bin_starts[bin_index]
        stop = bin_stops[bin_index]
        poolable = np.zeros(n_classes, dtype=np.bool_)
        for class_index in range(n_classes):
            if anchored[class_index]:
                for site in range(start, stop):
                    if named_alleles[class_index, site] >= 0:
                        poolable[class_index] = True
                        break
        # Partition refinement: a new group is the first-seen pair of
        # (previous group, allele + 1), so groups are exact {-1,0,1} vectors.
        group = np.zeros(n_classes, dtype=np.int64)
        table = np.empty(3 * n_classes, dtype=np.int64)
        for site in range(start, stop):
            table[:] = -1
            next_group = 0
            for class_index in range(n_classes):
                if not poolable[class_index]:
                    continue
                slot = group[class_index] * 3 + named_alleles[class_index, site] + 1
                if table[slot] < 0:
                    table[slot] = next_group
                    next_group += 1
                group[class_index] = table[slot]
        smallest = np.full(n_classes + 1, -1, dtype=np.int64)
        for class_index in range(n_classes):
            if poolable[class_index] and smallest[group[class_index]] < 0:
                smallest[group[class_index]] = class_index
        for class_index in range(n_classes):
            if not anchored[class_index]:
                keys[bin_index, class_index] = n_classes
            elif poolable[class_index]:
                keys[bin_index, class_index] = smallest[group[class_index]]
            else:
                keys[bin_index, class_index] = class_index
        keys[bin_index, n_classes] = n_classes
    return keys


def local_allele_keys(named_alleles: np.ndarray, bins: PaintingBins) -> np.ndarray:
    """Per-bin allele-equivalence keys of the states, int32[B, C + 1].

    A class is poolable in a bin if it is anchored (called at some selected
    site of the component) and called at one of the bin's sites. Poolable
    classes with identical -1/0/1 vectors over the bin share the key of their
    smallest class; other anchored classes key to themselves; unanchored
    classes and BACKGROUND key to the public UNKNOWN index C. Two classes are
    indistinguishable in a bin iff they share a key below C. Exact partition
    refinement, O(C) per site.
    """
    return _local_allele_keys_kernel(
        np.ascontiguousarray(named_alleles, dtype=np.int8),
        np.ascontiguousarray(bins.starts, dtype=np.int64),
        np.ascontiguousarray(bins.stops, dtype=np.int64),
    )


def multi_member_local_states(local_keys: np.ndarray) -> np.ndarray:
    """bool[B, S]: the state's local allele class pools at least two HMM classes in the bin."""
    n_bins, n_states = local_keys.shape
    n_classes = n_states - 1
    rows = np.broadcast_to(np.arange(n_bins)[:, None], (n_bins, n_classes))
    pooled = local_keys[:, :n_classes] < n_classes
    sizes = np.zeros((n_bins, n_states), dtype=np.int64)
    np.add.at(sizes, (rows[pooled], local_keys[:, :n_classes][pooled]), 1)
    result = np.zeros((n_bins, n_states), dtype=np.bool_)
    result[:, :n_classes] = pooled & (
        np.take_along_axis(sizes, np.minimum(local_keys[:, :n_classes], n_classes).astype(np.intp), axis=1) >= 2
    )
    return result
