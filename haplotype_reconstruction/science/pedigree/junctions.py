"""Pairwise graded founder evidence on the local allele panel of each bin.

Draw each jointly called polymorphic SNP independently with probability p.
For s jointly called SNPs and d differences, Q = 1 - (1-p)**s is the chance
of comparing anything and U = 1 - (1-p)**d the chance of seeing a difference.
Q - U supports agreement. Uncalled or monomorphic sites supply neither kind
of evidence, even on the diagonal. Raw labels only index the local tables.
"""

from __future__ import annotations

import numpy as np
from numba import prange

from ...core.errors import InputError
from ...core.kernels import kernel
from .kernels.decision import OVERLOADS
from .parameters import SNP_RETENTION


@kernel(overloads=OVERLOADS["junctions._local_evidence"], cache=True, parallel=True, nogil=True)
def _local_evidence(named_alleles, ends):
    bins = len(ends)
    width = named_alleles.shape[0]
    conflict = np.empty((bins, width, width), dtype=np.float64)
    support = np.empty_like(conflict)
    for k in prange(bins):
        start = 0 if k == 0 else ends[k - 1]
        stop = ends[k]
        varying = np.empty(stop - start, dtype=np.bool_)
        for site in range(start, stop):
            ref = alt = False
            for row in range(width):
                allele = named_alleles[row, site]
                ref |= allele == 0
                alt |= allele == 1
            varying[site - start] = ref and alt
        for a in range(width):
            for b in range(a, width):
                shared = different = 0
                for site in range(start, stop):
                    x, y = named_alleles[a, site], named_alleles[b, site]
                    if varying[site - start] and x >= 0 and y >= 0:
                        shared += 1
                        different += x != y
                u = 1.0 - (1.0 - SNP_RETENTION) ** different
                q = 1.0 - (1.0 - SNP_RETENTION) ** shared
                conflict[k, a, b] = conflict[k, b, a] = u
                support[k, a, b] = support[k, b, a] = q
    return conflict, support


def local_evidence(named_alleles: np.ndarray, bin_sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Conflict and informative mass, both float64 [bins, classes, classes] in component order."""
    sizes = np.asarray(bin_sizes, dtype=np.int64)
    ends = np.cumsum(sizes)
    if sizes.ndim != 1 or np.any(sizes < 0) or (ends[-1] if len(ends) else 0) != named_alleles.shape[1]:
        raise InputError("pedigree bin sizes do not partition the selected founder alleles")
    return _local_evidence(np.ascontiguousarray(named_alleles, dtype=np.int8), ends)
