"""Bin-local IBS class pooling for painted founder trajectories.

Founder trajectory numbers are not biological identities: in each bin, trajectory classes with the
same selected-marker alleles are pooled into one local class, so splitting one IBS haplotype into
duplicate numbers cannot manufacture distinct ancestors. Unknown painted labels stay -1.

Method: docs/methods/pedigree.md#material-units
"""

from __future__ import annotations

import numpy as np
from numba import prange

from ...core.kernels import kernel
from .kernels.decision import OVERLOADS

__all__ = ["local_classes", "_local_classes", "_pooled_labels"]


@kernel(overloads=OVERLOADS["junctions._local_classes"], cache=True, parallel=True, nogil=True)
def _local_classes(named_alleles, bin_start, bin_stop):
    """int16 [B, C]: first-occurrence local IBS class of each trajectory class in each bin."""
    n_classes = named_alleles.shape[0]
    n_bins = len(bin_start)
    mapping = np.empty((n_bins, n_classes), dtype=np.int16)
    for block in prange(n_bins):
        n_local = 0
        start = bin_start[block]
        stop = bin_stop[block]
        called = np.zeros(n_classes, dtype=np.bool_)
        for state in range(n_classes):
            for site in range(start, stop):
                if named_alleles[state, site] >= 0:
                    called[state] = True
                    break
        for state in range(n_classes):
            local = -1
            if called[state]:
                for previous in range(state):
                    if not called[previous]:
                        continue
                    equivalent = True
                    for site in range(start, stop):
                        if named_alleles[state, site] != named_alleles[previous, site]:
                            equivalent = False
                            break
                    if equivalent:
                        local = int(mapping[block, previous])
                        break
            if local < 0:
                local = n_local
                n_local += 1
            mapping[block, state] = local
    return mapping


def local_classes(named_alleles: np.ndarray, bin_start: np.ndarray, bin_stop: np.ndarray) -> np.ndarray:
    """int16 [B, C]: each trajectory class's bin-local class (first occurrence among the classes with the same
    selected-marker alleles in the bin), with ``named_alleles`` int8 [C, M] and bins as marker index ranges."""
    return _local_classes(
        np.ascontiguousarray(named_alleles, dtype=np.int8),
        np.require(bin_start, np.int64, ("C", "W")),
        np.require(bin_stop, np.int64, ("C", "W")),
    )


@kernel(overloads=OVERLOADS["junctions._pooled_labels"], cache=True, parallel=True, nogil=True)
def _pooled_labels(labels, mapping):
    """int16 [N, B, 2]: map trajectory labels to bin-local IBS classes, preserving unknown (-1)."""
    n_samples, n_bins, _ = labels.shape
    pooled = np.full_like(labels, -1, dtype=np.int16)
    for flat in prange(n_samples * n_bins):
        sample = flat // n_bins
        block = flat - sample * n_bins
        for track in range(2):
            label = int(labels[sample, block, track])
            if 0 <= label < mapping.shape[1]:
                pooled[sample, block, track] = mapping[block, label]
    return pooled
