"""Read-sharing profiles resolve distinct sequencing libraries."""

import numpy as np
import pytest

from haplotype_reconstruction.science.evidence.read_sharing import read_sharing
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared.reads import library_groups


@pytest.mark.parametrize("long_library", [True, False])
def test_library_split_needs_distinct_read_carry(long_library):
    rng = np.random.default_rng(452)
    n, blocks, block_sites = 10, 70, 16
    positions = np.arange(1, blocks * block_sites + 1) * 10
    short = rng.poisson(7.0, size=(n, len(positions)))
    if long_library:
        # The same molecules contribute to 16 consecutive sites. The other
        # library has comparable depth and independent molecules at each site.
        covered = np.repeat(rng.poisson(6.0, size=(n, blocks)), block_sites, axis=1)
        second = covered + rng.poisson(1.0, size=covered.shape)
    else:
        # A difference in total depth with the same no-sharing law cannot
        # justify a separate library, even if a two-means candidate splits it.
        second = rng.poisson(14.0, size=short.shape)
    parameters = ReadStateParameters(
        library_lags_bp=(10, 30, 60, 50000), library_seed_lag_bp=50000, library_gaps_bp=(10.0, 40.0, 80.0),
        library_minimum_samples=5, library_levels=1, minimum_sharing_bins=3,
    )
    depths = np.concatenate((short, second))
    library, laws, reports, strengths = library_groups(depths, positions, "chr1", parameters, read_sharing, 4.0)
    if long_library:
        assert len(laws) == 2
        assert len(set(library[:n])) == len(set(library[n:])) == 1
        assert library[0] != library[-1]
        assert laws[library[0]].status == "none"
        assert laws[library[-1]].status == "fitted"
        assert laws[library[-1]].survival(40) > 0.35
        assert reports[0]["accepted"]
        assert len(strengths) == 2 and all(value is not None for value in strengths)
    else:
        assert library.tolist() == [0] * len(depths)
        assert laws == strengths == [None]
        assert all(not report["accepted"] for report in reports)
