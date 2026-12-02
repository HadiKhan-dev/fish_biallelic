"""Synthetic call-set reporting and injected read-allele disturbances."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.simulation.artefacts import (
    ArtefactModel,
    ArtefactRegion,
    apply_artefacts,
    draw_site_artefacts,
    draw_stretches,
    miss_probabilities,
    reference_blocks,
)
from haplotype_reconstruction.simulation.injection import inject, ordered_law


def test_missed_cells_share_minimum_within_depth_band_and_uncalled_runs_only():
    counts = np.array([[5, 5], [2, 5], [1, 8], [8, 0], [10, 2], [0, 0], [0, 0], [4, 3]], dtype=np.int32)
    missed = np.array([1, 1, 0, 1, 1, 1, 1, 1], dtype=bool)
    reported = reference_blocks(counts, missed, 2.0)
    # Bands are powers of three: depths seven and ten straddle nine, while eight and twelve also straddle nine.
    assert_array_equal(reported, [[10, 0], [7, 0], [1, 8], [8, 0], [12, 0], [0, 0], [0, 0], [7, 0]])
    wide_band = reference_blocks(counts, missed, 20.0)
    assert_array_equal(wide_band, [[7, 0], [7, 0], [1, 8], [8, 0], [8, 0], [0, 0], [0, 0], [7, 0]])
    assert_array_equal(reference_blocks(counts, missed, 1e-4), reported)
    assert_array_equal(counts[2], [1, 8])


def test_geometric_lengths_and_regional_miss_terms_have_half_open_boundaries():
    model = ArtefactModel(
        hard_sites=1.0,
        hard_miss=0.25,
        stretch_cover=0.5,
        stretch_sites=1.0,
        stretch_miss=0.5,
        miss=0.25,
        systematic_sites=1.0,
        systematic_lo=0.125,
        systematic_hi=0.125,
        regions=(("a", 2, 5, 2.0), ArtefactRegion("b", 1, 9, 4.0)),
    )
    sites = draw_site_artefacts(np.arange(1, 7, dtype=np.int64), 8, "a", model)
    assert_array_equal(sites.hard, np.ones(6, dtype=bool))
    assert_array_equal(sites.systematic_site, np.ones(6, dtype=bool))
    assert_array_equal(sites.region_factor, [1, 2, 2, 2, 1, 1])  # supplied integer factors copied exactly
    stretch = draw_stretches(6, model, np.random.default_rng(41))
    assert_array_equal(stretch, [False, True, False, True, False, True])
    assert_array_equal(draw_stretches(6, replace(model, stretch_cover=0), np.random.default_rng(41)), np.zeros(6))
    result = miss_probabilities(sites.hard, stretch, sites.region_factor, model, 0.5)
    # Different product orders can differ by rounding; every component is a dyadic probability.
    assert_allclose(result, [0.34375, 1.0, 0.625, 1.0, 0.34375, 0.671875], atol=1e-10, rtol=0)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (dict(regions=(("a", 1, 10, 2), ("a", 9, 20, 0))), "must not overlap"),
        (dict(systematic_lo=0.5, systematic_hi=0.25), "must not exceed"),
        (dict(stretch_cover=0.9, stretch_sites=1.0), "geometric gap mean"),
        (dict(block_band=0), "block_band"),
        (dict(balance_dispersion=1), "balance_dispersion"),
    ],
)
def test_artefact_model_rejects_unusable_user_settings(changes, expected):
    with pytest.raises(SettingsError, match=expected):
        ArtefactModel(**changes)


def test_systematic_conversion_precedes_reference_block_reporting_and_preserves_reference_cells():
    counts = np.array([[[3, 1], [4, 2], [2, 4], [3, 2], [0, 3], [4, 0]]], dtype=np.int32)
    dosage = np.array([[0, 1, 1, 2, 1, 1]], dtype=np.int8)
    positions = np.arange(1, 7, dtype=np.int64)
    model = ArtefactModel(
        enabled=True,
        hard_sites=0,
        stretch_cover=0,
        miss=1,
        hom_alt_miss_factor=0,
        miss_sample_cv=0,
        balance_dispersion=0,
        systematic_sites=1,
        systematic_lo=1,
        systematic_hi=1,
        block_band=5,
    )
    kwargs = dict(heterozygote_alt_probability=0.5)
    observed = apply_artefacts(dosage, counts, positions, 2, "a", ("x",), model, **kwargs)
    assert_array_equal(observed.missed, [[False, True, True, False, True, True]])
    assert_array_equal(observed.systematic_site, np.ones(6, dtype=bool))
    assert_array_equal(observed.counts, [[[0, 4], [6, 0], [6, 0], [0, 5], [3, 0], [3, 0]]])
    assert not observed.counts.flags.writeable
    unchanged = apply_artefacts(dosage, counts, positions, 2, "a", ("x",), replace(model, enabled=False), **kwargs)
    assert_array_equal(unchanged.counts, counts)
    assert unchanged.missed is None and unchanged.systematic_site is None


def test_balance_and_library_specific_errors_keep_depth_and_follow_sample_identity():
    samples, length = 3, 96
    names = ("library z", "library a", "library b")
    positions = np.arange(1, length + 1, dtype=np.int64)
    dosage = np.ones((samples, length), dtype=np.int8)
    dosage[:, ::4] = 0
    counts = np.broadcast_to(np.array([27, 5], dtype=np.int32), (samples, length, 2)).copy()
    factor = np.array([1.0, 0.0, 1.6])
    model = ArtefactModel.preset()
    model = replace(
        model,
        hard_sites=0,
        hard_miss=0,
        stretch_cover=0.1,
        stretch_sites=5,
        stretch_miss=0,
        miss=0,
        miss_sample_cv=0.25,
        balance_dispersion=0.15,
        systematic_sites=1,
        systematic_lo=0.25,
        systematic_hi=0.25,
    )
    full = apply_artefacts(
        dosage, counts, positions, 8, "a", names, model, heterozygote_alt_probability=0.6, library_factor=factor
    )
    order = np.array([2, 0])
    part = apply_artefacts(
        dosage[order],
        counts[order],
        positions,
        8,
        "a",
        tuple(names[i] for i in order),
        model,
        heterozygote_alt_probability=0.6,
        library_factor=factor[order],
    )
    assert_array_equal(full.counts[order], part.counts)
    assert_array_equal(full.counts.sum(axis=2), counts.sum(axis=2))
    assert_array_equal(full.counts[1, ::4], counts[1, ::4])
    assert int(full.counts[0, ::4, 1].sum()) > int(counts[0, ::4, 1].sum()) + 75
    assert np.count_nonzero(full.counts[1, 1::4, 1] != counts[1, 1::4, 1]) >= 15
    assert not full.missed.any()


def test_stretch_pattern_replaces_runs_of_one_homologue_from_the_cohort_allele_law():
    # Unexplained stretches (model audit section D): each homologue independently, geometric runs of mean
    # STRETCH_SITES, alleles inside drawn from the cohort ALT frequency; everything outside the mask is untouched.
    from haplotype_reconstruction.simulation.injection import STRETCH_SITES

    n, sites, rate = 60, 40_000, 0.02
    names = tuple(f"sample_{i}" for i in range(n))
    rng = np.random.default_rng(11)
    frequency = np.repeat([0.1, 0.5, 0.9, 0.0], sites // 4)
    h0 = (rng.random((n, sites)) < frequency).astype(np.int8)
    h1 = (rng.random((n, sites)) < frequency).astype(np.int8)
    a, b, marked = inject(h0, h1, rate, "stretch", 5, names)
    assert_array_equal(a[~marked], h0[~marked])
    assert_array_equal(b[~marked], h1[~marked])
    # A share of about `rate` of each homologue lies in a stretch (2.4 million cells per homologue; runs of 200
    # sites make the count far noisier than a binomial: 240 expected runs, relative SD about 9 %).
    assert 1.5 * rate < marked.mean() < 2.5 * rate
    lengths = []
    for row in marked:
        boundaries = np.flatnonzero(np.diff(np.r_[False, row, False]))
        lengths.extend(stop - start for start, stop in zip(boundaries[::2], boundaries[1::2], strict=True) if stop < sites)
    assert 0.75 * STRETCH_SITES < np.mean(lengths) < 1.4 * STRETCH_SITES
    # Inside the mask a monomorphic site stays monomorphic (the draw follows the cohort frequency, here exactly 0)...
    monomorphic = slice(3 * sites // 4, sites)
    assert not a[:, monomorphic].any() and not b[:, monomorphic].any()
    # ... and a polymorphic site's replaced alleles follow its frequency, not the homologue they replace: among
    # marked cells of the 0.1-frequency quarter the ALT share of the two homologues together stays near 0.1.
    low = slice(0, sites // 4)
    share = (a[:, low][marked[:, low]].mean() + b[:, low][marked[:, low]].mean()) / 2.0
    assert 0.07 < share < 0.13
    # Deterministic in the seed and sample order; a zero rate draws nothing.
    again = inject(h0, h1, rate, "stretch", 5, names)
    assert_array_equal(again[0], a)
    assert_array_equal(again[2], marked)
    assert not inject(h0, h1, 0.0, "stretch", 5, names)[2].any()


@pytest.mark.parametrize("pattern", ["uniform", "heterogeneous", "clustered", "misspecified"])
def test_outlier_patterns_preserve_unmarked_haplotypes_and_make_supported_replacements(pattern):
    n, sites = 80, 420
    names = tuple(f"sample_{i}" for i in range(n))
    h0 = np.zeros((n, sites), dtype=np.int8)
    h1 = np.zeros_like(h0)
    h0[n // 2 :, sites // 2 :] = 1
    h1[3 * n // 4 :, sites // 2 :] = 1
    expected = np.broadcast_to([0.5, 0.625, 0.75, 1.0], (sites // 2, 4))
    # The first half is monomorphic; the other half contains exact quarter and half cohort shares.
    assert_allclose(ordered_law(h0, h1)[sites // 2 :], expected, atol=1e-10, rtol=0)
    a, b, marked = inject(h0, h1, 0.14, pattern, 21, names)
    assert_array_equal(a[~marked], h0[~marked])
    assert_array_equal(b[~marked], h1[~marked])
    unilateral = a[:, : sites // 2] + b[:, : sites // 2]
    if pattern == "misspecified":
        # Roughly half of marked sites are forced heterozygous; 2350 marked cells give a 1% binomial SD.
        forced = unilateral[marked[:, : sites // 2]]
        assert 0.44 < forced.mean() < 0.56
        assert np.max(forced) == 1
    else:
        assert not unilateral.any()
    if pattern == "clustered":
        for row in marked:
            boundaries = np.flatnonzero(np.diff(np.r_[False, row, False]))
            assert all(
                stop - start >= 5 for start, stop in zip(boundaries[::2], boundaries[1::2], strict=True) if stop < sites
            )
    elif pattern == "heterogeneous":
        rates = marked.mean(axis=1)
        assert np.count_nonzero(rates > 0.53) >= 3 and np.count_nonzero(rates < 0.18) >= 55
    else:
        assert 0.12 < marked.mean() < 0.16
    assert_array_equal(inject(h0, h1, 0.0, pattern, 21, names)[0], h0)
