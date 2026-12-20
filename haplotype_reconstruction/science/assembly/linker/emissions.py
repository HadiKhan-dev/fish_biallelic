"""The linker's observation model: the pair-class table of a block and its log emissions.

Founder pairs use prepared.assembly_pair_code. Two copies of one latent
allele share it. Scores use prepared.assembly_likelihood on the centred view of the evidence (the run's outlier mixture against
the cohort law divided by the cohort likelihood; science.shared.emissions): a class's log emission is the log Bayes
factor c against a random member of the cohort, at least log eps, with no floor. Storage is O(N L + L K^2) (a code per site and ordered pair, a log
likelihood per sample, site and code), never an N L K^2 floating-point tensor.


Owns the linker emissions boundary (AJ05). Must not read files, clocks or
environment, allocate execution resources or publish diagnostics.
Method: docs/methods/assembly.md#linker.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel
from ..prepared import assembly_pair_code, assembly_likelihood


@kernel(overloads="i8[2], i32[2]", cache=True, parallel=True, nogil=True)
def pair_codes(alleles: np.ndarray, source_rows: np.ndarray) -> np.ndarray:
    """uint8[L, K * K] code of every ordered founder pair (a, b) at column a * K + b of each site.

    alleles: int8[K, L] graded founder alleles (-1 = unknown). source_rows: int[K, L] the latent row each
    founder copies at each site (equal rows share an unknown allele).
    """
    founders, sites = alleles.shape
    result = np.empty((sites, founders * founders), np.uint8)
    for site in prange(sites):
        for first in range(founders):
            for second in range(founders):
                result[site, first * founders + second] = assembly_pair_code(
                    alleles[first, site], alleles[second, site], source_rows[first, site] == source_rows[second, site]
                )
    return result


@kernel(overloads="f32[3], i64", cache=True, parallel=True, nogil=True)
def log_emissions(likelihoods: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """float32[S, L, codes] log emission of every sample, site and pair class (the linker's observation model).

    likelihoods: float32[S, L, 3] centred likelihoods of the batch's informative samples (the scoring view: exactly 1
        where a sample is unobserved; never renormalised). A class's emission is log P~ with P~ its predictive
        likelihood: the run's outlier rate keeps incompatible observations finite (at least log eps) while preserving
        their evidence. codes: 3 for complete binary data, 7 with unknowns, 52 with graded cells.
    """
    samples, sites, _ = likelihoods.shape
    result = np.empty((samples, sites, codes), np.float32)
    for sample in prange(samples):
        for site in range(sites):
            p0, p1, p2 = likelihoods[sample, site]
            for code in range(codes):
                result[sample, site, code] = math.log(assembly_likelihood(p0, p1, p2, code))
    return result


__all__ = ["pair_codes", "log_emissions"]
