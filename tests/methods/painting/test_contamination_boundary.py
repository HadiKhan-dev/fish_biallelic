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


@pytest.mark.parametrize(("share", "flag"), [(0.004, False), (0.02, True), (0.25, True)])
def test_contamination_with_zero_cohort_median(share, flag):
    """A cohort whose clean libraries all fit exactly 0 has no spread (MAD 0, z 0): the library's own likelihood
    decides at the alpha floor (4.50; up to 4.49 an excess of 4.7 % was demanded, so a 2 % mixture went unflagged)."""
    columns = np.array([50, 200])
    depth = 20_000
    q = model.Q_CENTRES[columns]
    error = 0.002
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

    if genotype == 1:
        # The heterozygote mean comes from the read model, so the fit can express this bias only as alpha: these
        # margins ensure that severity alone would flag the library, and the per-genotype reference refuses it.
        assert biased.alpha > 0.05
        assert biased.statistic > CONTAMINATION_Z_FLOOR**2
    else:
        # A homozygote's constant minor-read fraction is own error at any level since 4.50 (no grid, no 2 % top):
        # the fit itself reports no foreign reads. Exact zeros by construction (the solver's tie rule returns 0.0).
        assert biased.alpha == 0.0
        assert biased.statistic == 0.0
    assert not _decide(clean, biased).flagged.any()
