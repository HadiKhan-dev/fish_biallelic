"""Check additional emitting sources against independent conditional moments."""

from math import log

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haploom.extra_reads import bleed_totals, prepare
from haploom.libraries import ReadModel
from haploom.structure import Collapsed


def _segments(start, size):
    return Collapsed(start, start + size, np.ones((2, len(start)), bool), 0.0)


def _sample(model, bp, *, n=1, copies=None, collapsed=None, counts=None, psv=None, ancestral=None,
            foreign=None, depth=20., target=None, regional=None, donor=-1, share=0., duplicate=0.,
            exogenous=0., seed=8):
    baseline = np.ones(len(bp))
    totals = bleed_totals(n, copies, counts) if model.foreign_read_share else None
    process = prepare(bp, model, n, copies, collapsed, counts, psv, foreign,
                      ancestral=np.zeros(len(bp), np.int8) if ancestral is None else ancestral,
                      totals=totals)
    ad = np.full((len(bp), 2), 3, np.int64)
    process.add(ad, row=0, depth=depth, target=baseline if target is None else target,
                regional=baseline if regional is None else regional, donor=donor, share=share,
                duplicate=duplicate, error_rate=model.error_rate, exogenous=exogenous,
                rng=np.random.Generator(np.random.Philox(seed)))
    return ad - 3


def test_both_clipped_laws_and_shared_pcr_molecule():
    """Also exercise both compiled signatures on their production axes."""
    model = ReadModel(read_length_bp=60, fragment_mean_bp=100, fragment_sd_bp=0, error_rate=0.25,
                      duplicate_rate=0.5, exogenous_read_share=0.2, exogenous_window_fraction=0.5,
                      exogenous_window_bp=250)
    groups = 2000
    start = np.arange(1, groups + 1) * 500
    bp = (start[:, None] + [15, 16, 100, 260, 261]).ravel()
    external = np.tile(np.array([-1, -1, -1, 1, 0], np.int8), groups)
    psv = np.tile([False, True, False, False, False], groups)
    ad = _sample(model, bp, depth=10., target=np.zeros(len(bp)), collapsed=_segments(start, 100),
                 counts=np.full((1, groups), 2, np.int8), psv=psv, foreign=external,
                 duplicate=0.5, exogenous=0.2).reshape(groups, 5, 2)
    # Only the indicated fixed bases. The third marker is at the exclusive
    # collapsed endpoint and outside the conserved window.
    assert not ad[:, [0, 2, 4], 1].any() and not ad[:, [1, 2, 3], 0].any()
    coverage = ad.sum(axis=2)
    for i, expected in ((0, 20), (3, 10)):
        # Unique rates 10 or 5, multiplied by X = 1 + Pois(1). E[X²]=5.
        # Marginal s.e. <= 0.16 across groups. Overlap is sequenced once.
        assert abs(coverage[:, i].mean() - expected) < 1.1
        assert 1.9 < coverage[:, i].var() / expected < 3.2
        # Adjacent markers share 99/100 possible starts and every clone.
        assert np.mean((coverage[:, i] - coverage[:, i + 1]) ** 2) < 3


@pytest.mark.parametrize("geometry", [
    dict(read_length_bp=70, fragment_mean_bp=160),
    dict(long_read_mean_bp=700, substitution_share=0),
])
def test_ordinary_copies_follow_dropout_dispersion_bleed_and_hidden_donor(geometry):
    model = ReadModel(error_rate=0., foreign_read_share=0.4, **geometry)
    bp = np.arange(1, 12_001)
    target = np.repeat([0., 0.5, 2.], 4000)
    # Sequenced rows have one REF, two ALT and zero copies. The hidden
    # donor has one of each. It cannot contribute to uniform bleed.
    copies = np.full((4, len(bp), 2), -1, np.int8)
    copies[0, :, 0] = 0
    copies[1] = 1
    copies[3] = [0, 1]
    mixture = _sample(model, bp, n=3, copies=copies, target=target, donor=3, share=0.25)
    assert not mixture[:4000].any()
    # REF dosage .75*.6 + .25, ALT dosage .75*.4*2/2 + .25.
    # s.e. <= sqrt(14/4000) < .060 for either group.
    for part, expected in ((mixture[4000:8000], [3.5, 2.75]), (mixture[8000:], [14, 11])):
        assert np.max(np.abs(part.mean(axis=0) - expected)) < 0.4
    substituted = _sample(model, bp, n=3, copies=copies, donor=3, share=1.)
    assert np.max(np.abs(substituted.mean(axis=0) - [10, 10])) < 0.25


def test_duplication_errors_inherited_then_redrawn_on_pcr_copies():
    model = ReadModel(read_length_bp=100, duplicate_rate=0.5, error_rate=0.2)
    bp = np.arange(1, 20_001)
    copies = np.broadcast_to(np.array([0, -1], np.int8), (1, len(bp), 2))
    ad = _sample(model, bp, copies=copies, duplicate=0.5)
    # 8 REF and 2 ALT parents on average. Expected additional ALT reads
    # = 8*.2 + 2*.8. Cross-covariance from the common parent counts is
    # 10 * 1.8 * .2. Sampling s.e. < .05 for means and .2 for covariance.
    assert np.max(np.abs(ad.mean(axis=0) - [14.8, 5.2])) < 0.3
    assert abs(np.cov(ad.T)[0, 1] - 3.6) < 1.2


def test_long_duplication_uses_mean_other_allele_rate():
    model = ReadModel(long_read_mean_bp=800, read_quality_mean=10., read_quality_sd=0.,
                      substitution_share=0.6, error_rate=0.4)
    bp = np.arange(1, 6001)
    copies = np.broadcast_to(np.array([0, -1], np.int8), (1, len(bp), 2))
    result = _sample(model, bp, copies=copies)
    # Ten reads per copy, each substitutes to the other allele at .1*.6/3.
    # Sampling s.e. about .006. The short-library error setting is ignored.
    assert abs(result[:, 1].mean() - 0.2) < 0.04


def test_collapsed_paired_mapping_tests_both_mates_before_rescuing_overlap():
    model = ReadModel(read_length_bp=100, fragment_mean_bp=100, fragment_sd_bp=0,
                      reference_bias=log(2), error_rate=0.3, foreign_read_share=0.4)
    bp = np.arange(1, 4001) * 300
    # No recipient copies. One other sequenced individual and the hidden
    # donor each have two. The complete overlap is retained with probability
    # 1 - .5². Each site is an independent one-base collapsed segment.
    counts = np.zeros((3, len(bp)), np.int8)
    counts[1:] = 2
    ad = _sample(model, bp, n=2, collapsed=_segments(bp, 1), counts=counts,
                 psv=np.ones(len(bp), bool), donor=2, share=0.5, regional=np.full(len(bp), 0.5))
    assert not ad[:, 0].any()
    # 20 * (.5 + .5*.4) * .5 * .75 = 5.25. Mean s.e. about .036.
    assert abs(ad[:, 1].mean() - 5.25) < 0.25


def test_long_mapping_proxy_counts_psv_and_ancestral_alt_in_inclusive_radius():
    model = ReadModel(long_read_mean_bp=500, long_read_length_sigma=0,
                      reference_bias=log(2), reference_bias_window_bp=10)
    groups = 2000
    bp = (np.arange(1, groups + 1)[:, None] * 1000 + [0, 10, 20]).ravel()
    # Each linked segment spans all three markers, so the two ALTs
    # influence nearby hits inside the same physical copy.
    counts = np.zeros((2, groups), np.int8)
    counts[1] = 2
    ad = _sample(model, bp, collapsed=_segments(bp[::3], 21), counts=counts, donor=1, share=0.5,
                 psv=np.tile([True, False, False], groups),
                 ancestral=np.tile(np.array([0, 1, 0], np.int8), groups)).reshape(groups, 3, 2)
    assert not ad[:, :2, 0].any() and not ad[:, 2, 1].any()
    # k=2,2,1 gives retention 1/4,1/4,1/2 at mean 10. Mean s.e. <= .05.
    assert np.max(np.abs(ad.mean(axis=0).sum(axis=1) - [2.5, 2.5, 5])) < 0.35


@pytest.mark.parametrize("geometry", [
    {}, dict(read_length_bp=120, fragment_mean_bp=190, fragment_sd_bp=20),
    dict(long_read_mean_bp=800, long_read_length_sigma=0.35),
])
def test_exogenous_target_includes_site_retention_and_is_keyed_to_physical_windows(geometry):
    model = ReadModel(exogenous_read_share=0.2, exogenous_window_fraction=0.25, exogenous_window_bp=500,
                      site_loss_fraction=0.4, site_loss_fine_fraction=0.5, site_loss_fine_window_bp=50,
                      error_rate=0.25, **geometry)
    groups = 1500
    bp = (np.arange(1, groups + 1)[:, None] * 2000 + [15, 499, 500, 1999]).ravel()
    bases = np.tile(np.array([0, 1, -1, -1], np.int8), groups)
    ad = _sample(model, bp, foreign=bases, exogenous=0.2).reshape(groups, 4, 2)
    assert not ad[:, 2:].any() and not ad[:, 0, 1].any() and not ad[:, 1, 0].any()
    # Conditional intensity 20 * (.8 * .75) * (.2/.8) / .25 = 12.
    # Marginal s.e. sqrt(12/1500) < .09 at both ends of a window.
    assert np.max(np.abs(ad.mean(axis=0).sum(axis=1)[:2] - 12)) < 0.65
    keep = np.arange(len(bp)) % 8 < 4
    subset = _sample(model, bp[keep], foreign=bases[keep], exogenous=0.2)
    assert_array_equal(subset, ad.reshape(-1, 2)[keep])
    assert not _sample(model, bp, foreign=bases, exogenous=0.).any()


def test_deep_exogenous_windows_cross_tile_boundaries_without_redrawing_neighbours():
    model = ReadModel(long_read_mean_bp=500, long_read_length_sigma=0, exogenous_read_share=0.2,
                      exogenous_window_fraction=0.5, exogenous_window_bp=1000)
    bp = np.array([1001, 1999, 1_000_000_001, 1_000_000_999])
    bases = np.array([0, 0, 1, 1], np.int8)
    ad = _sample(model, bp, foreign=bases, exogenous=0.2, depth=50_000.)
    # About 75,000 fragments per window, crossing 64K tiles. Depth s.e.
    # at each marker sqrt(25,000) < 160. No array over the intervening gap.
    assert np.max(np.abs(ad.sum(axis=1) - 25_000)) < 1200
    assert_array_equal(_sample(model, bp[2:], foreign=bases[2:], exogenous=0.2, depth=50_000.), ad[2:])


@pytest.mark.parametrize("neighbour", [0, 2])
def test_collapsed_bias_stops_at_an_independent_segment(neighbour):
    model = ReadModel(long_read_mean_bp=500, long_read_length_sigma=0,
                      reference_bias=log(2), reference_bias_window_bp=10)
    bp = np.array([100, 110])
    ad = _sample(model, bp, depth=50_000, collapsed=_segments(bp, 1),
                 counts=np.array([[2, neighbour]], np.int8), psv=np.array([False, True]))
    # A molecule from the first segment never encounters the neighbouring
    # PSV, even if the sample carries copies of both segments.
    assert abs(ad[0, 0] - 50_000) < 6 * np.sqrt(50_000) and not ad[0, 1]
    assert abs(ad[1, 1] - 12_500 * neighbour) < 6 * np.sqrt(25_000) and not ad[1, 0]
