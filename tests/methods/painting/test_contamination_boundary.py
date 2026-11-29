"""A zero-median cohort still needs read support to correct a large fitted share."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import contamination as model
from haplotype_reconstruction.science.painting.parameters import (
    CONTAMINATION_ALPHA_FLOOR,
    CONTAMINATION_DONOR_RESIDUAL,
    CONTAMINATION_Z_FLOOR,
)


def _fit(genotype, columns, alt_count, depth):
    alt = np.zeros((3, model.Q_BINS))
    ref = np.zeros_like(alt)
    alt[genotype, columns] = alt_count
    ref[genotype, columns] = depth - alt_count
    return model.fit_population(alt, ref, heterozygote=0.5)


def _decide(clean, candidate):
    return model.decide(
        [clean] * 11 + [candidate],
        [None] * 12,
        alpha_floor=CONTAMINATION_ALPHA_FLOOR,
        z_floor=CONTAMINATION_Z_FLOOR,
        donor_residual=CONTAMINATION_DONOR_RESIDUAL,
        baseline=0.0,
    )


@pytest.mark.parametrize(("share", "flag"), [(0.02, False), (0.25, True)])
def test_large_contamination_with_zero_cohort_median(share, flag):
    columns = np.array([50, 200])
    depth = 20_000
    q = (columns + 0.5) / model.Q_BINS
    error = model.ERROR_GRID[9]
    clean = _fit(0, columns, np.zeros_like(q), depth)
    candidate = _fit(0, columns, np.rint(depth * ((1 - share) * error + share * q)), depth)

    result = _decide(clean, candidate)
    assert result.z[-1] < CONTAMINATION_Z_FLOOR
    np.testing.assert_array_equal(result.flagged, [False] * 11 + [flag])


@pytest.mark.parametrize(("genotype", "reference", "probability"), [(0, 0.0, 0.009), (0, 0.0, 0.025), (1, 0.5, 0.47)])
def test_constant_genotype_read_bias_is_not_contamination(genotype, reference, probability):
    columns = np.array([10, 11])
    depth = 25_000
    clean = _fit(genotype, columns, np.full(len(columns), round(reference * depth)), depth)
    biased = _fit(genotype, columns, np.full(len(columns), round(probability * depth)), depth)

    # These margins ensure the original grid and severity alone would flag the library.
    assert biased.alpha > 0.05
    assert biased.statistic > CONTAMINATION_Z_FLOOR**2
    assert not _decide(clean, biased).flagged.any()
