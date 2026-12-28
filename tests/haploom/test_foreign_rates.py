"""Uniform donor choice and shared coverage at low foreign-read fractions."""

import numpy as np
import pytest

from haploom.libraries import ReadModel
from haploom.long_reads import long_reads
from haploom.paired_reads import paired_reads


@pytest.mark.parametrize("bleed", [0., .001, .0025])
@pytest.mark.parametrize("paired", [True, False], ids=["paired", "long"])
def test_deleted_recipient_retains_donor_identity_and_mapping_across_the_molecule(bleed, paired):
    # Each pair lies beyond the reach of molecules from any other pair.
    groups, depth = 4096, 600
    bp = (1 + 900 * np.arange(groups)[:, None] + [0, 200]).ravel()
    # Of three sequenced rows, recipient 1 is deleted on both copies.
    # Donor 0 is REF/REF, donor 2 is ALT/absent. Row 3 is unsequenced.
    alleles = np.zeros((4, len(bp), 2), np.int8)
    alleles[2:] = 1
    present = np.ones_like(alleles, bool)
    present[1] = False
    present[2, :, 1] = False
    common = dict(own=alleles[1], alleles=alleles, present=present, row=1, n=3, donor=-1, share=0.)
    rng = np.random.Generator(np.random.Philox(214))
    settings = dict(foreign_read_share=bleed, reference_bias=-np.log(.75))
    if paired:
        model = ReadModel(**settings, read_length_bp=100, fragment_mean_bp=300, fragment_sd_bp=0)
        counts = paired_reads(bp, depth, np.ones(len(bp)), model, rng, **common, duplicate=0., error_rate=0.)
        # Of 200 starts covering marker one, exactly 100 put marker two
        # on the opposite mate. Each mate has its own alignment draw.
        overlap, called = 100 / 200, 1.
    else:
        model = ReadModel(**settings, long_read_mean_bp=600, long_read_length_sigma=0,
                          read_quality_mean=20, read_quality_sd=0, substitution_share=0,
                          reference_bias_window_bp=100)
        counts = long_reads(bp, depth, np.ones(len(bp)), model, rng, **common,
                            context_allele=np.full(len(bp), -1, np.int8), context_strength=np.zeros(len(bp)))
        # For 600 bp reads, 400 of 600 starts also cover marker two.
        # Q20 without substitutions gives independent deletion risk .005.
        overlap, called = 400 / 600, .995

    if not bleed:
        assert not counts.any()
        return
    # Choose donor and copy once. A lone ALT in a mate or bias window
    # survives mapping with probability .75. REF never incurs this loss.
    opportunity = depth * bleed * np.array([.5, .25])
    keep = called * np.array([1., .75])
    mean = opportunity * keep
    shared = np.diag(overlap * opportunity * keep**2)
    left, right = counts[::2], counts[1::2]
    # Independent Poisson starts give Poisson marginals and a bivariate
    # Poisson common component. For centered counts X and Y with covariance c,
    # Var(XY) = Var(X) Var(Y) + c² + c. Allow six SE over independent groups.
    for side in (left, right):
        assert np.all(np.abs(side.mean(axis=0) - mean) < 6 * np.sqrt(mean / groups))
    measured = (left - mean).T @ (right - mean) / groups
    variance = np.outer(mean, mean) + shared**2 + shared
    assert np.all(np.abs(measured - shared) < 6 * np.sqrt(variance / groups))
