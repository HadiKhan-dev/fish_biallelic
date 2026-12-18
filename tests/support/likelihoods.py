"""Small coded likelihood fixtures for tests that supply their own genotype probabilities."""

import numpy as np

from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods


def coded_likelihoods(counts, dense):
    """Encode small test dictionaries directly, with a byte per site and no storage-policy fallback."""
    samples, sites = counts.shape[:2]
    codes = np.empty((samples, sites), np.uint8)
    pairs, values, offsets = [], [], [0]
    for i, row in enumerate(counts):
        unique, first, inverse = np.unique(row, axis=0, return_index=True, return_inverse=True)
        assert len(unique) <= 256
        triples = dense[i, first]
        # Exact by construction. A repeated depth pair must reference a copy of the same input triple.
        assert np.array_equal(triples[inverse], dense[i])
        pairs.append(unique)
        values.append(triples)
        offsets.append(offsets[-1] + len(unique))
        codes[i] = inverse
    return CodedLikelihoods(
        sites=sites, widths=np.ones(samples, np.uint8), rows=np.arange(samples, dtype=np.int64),
        offsets=np.asarray(offsets, np.int64), pairs=np.concatenate(pairs), values=np.concatenate(values),
        codes8=codes, codes16=np.empty((0, sites), np.uint16), codes32=np.empty((0, sites), np.uint32),
        dense=np.empty((0, sites, 3), np.float64),
    )
