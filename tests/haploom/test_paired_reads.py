"""Primary paired-read generation against physical footprints and count laws."""

from itertools import product

import numpy as np
import pytest

from haploom.libraries import ReadModel
from haploom.paired_reads import fragment_law, fragment_length, mapped_bounds, mate_bounds, paired_reads


def _model(read=60, insert=200, sd=0, **options):
    return ReadModel(read_length_bp=read, fragment_mean_bp=insert, fragment_sd_bp=sd, **options)


def _sample(bp, model, depth, *, target=None, own=None, alleles=None, present=None, n=1, row=0,
            donor=-1, share=0, duplicate=0, error=0, seed=879, rng=None):
    bp = np.asarray(bp, dtype=np.int64)
    if target is None:
        target = np.ones(len(bp))
    if alleles is None:
        alleles = np.zeros((1, len(bp), 2), dtype=np.int8)
    if own is None:
        own = alleles[row]
    if rng is None:
        rng = np.random.Generator(np.random.Philox(seed))
    return paired_reads(bp, depth, target, model, rng, own=own, alleles=alleles, present=present, row=row, n=n,
                        donor=donor, share=share, duplicate=duplicate, error_rate=error)


@pytest.mark.parametrize("length,read", [(50, 70), (60, 36), (70, 35), (100, 20)])
def test_every_mate_survival_combination_has_exact_disjoint_footprints(length, read):
    # Clip both mates to an interior interval, as required by copy reads.
    bp = np.arange(2, 120)
    start, first, end = 7, 8, 100
    x = bp - start
    inside = (np.arange(len(bp)) >= first) & (np.arange(len(bp)) < end) & (x >= 0) & (x < length)
    left, right = inside & (x < read), inside & (x >= length - read)
    bounds = mate_bounds(bp, first, end, start, length, read)
    for keep1, keep2 in product([False, True], repeat=2):
        # One ALT gives each mate a loss probability of 1/2.
        i, j, k, stop = mapped_bounds(*bounds, 1, 1, np.log(2), 2, .75 if keep1 else .25, .75 if keep2 else .25)
        expected = np.flatnonzero((left & keep1) | (right & keep2))
        np.testing.assert_array_equal(np.r_[i:j, k:stop], expected)


def test_rounded_insert_support_and_unique_coverage_calibration():
    from scipy.special import ndtr

    low, high, covered = fragment_law(_model(read=75, insert=110, sd=70))
    assert (low, high) == (50, 531)
    # E[min(F,150)] by the integer survival sum. Each of the 100 terms
    # incurs at most half one midpoint-quantile step, plus rounding.
    expected = 50 + ndtr((110 - (np.arange(51, 151) - 0.5)) / 70).sum()
    assert abs(covered - expected) < 0.000501
    rng = np.random.default_rng(22)
    assert fragment_length(rng, 49.0, 0, low, high) == 50
    assert fragment_length(rng, 50.5, 0, low, high) == 50
    assert fragment_length(rng, 51.5, 0, low, high) == 52


def test_shared_intensity_follows_both_physical_mates_and_nested_thinning():
    # For a 200 bp fragment with 60 bp mates the starts covering site
    # zero correspond to offsets {0..59, 140..199}. A second site 20,
    # 70 or 140 bp away shares 80, 0 or 60 of these 120 starts.
    motifs = 20_000
    bp = (1 + 500 * np.arange(motifs)[:, None] + [0, 20, 70, 140]).ravel()
    target = np.tile([1., 0.5, 5., 1.], motifs)
    own = np.tile(np.array([[0, 1], [0, 1], [0, 1], [1, 0]], np.int8), (motifs, 1))
    counts = _sample(bp, _model(), 4, own=own, target=target, error=0.2).reshape(motifs, 4, 2)
    total = counts.sum(axis=2)
    excess = counts[:, :, 1] - counts[:, :, 0]
    # Independent motifs give maximum mean SE .032 and covariance SE
    # about .064. The high target in the uncovered gap cannot reduce
    # sharing. A base flip multiplies the signed expectation by 1-2e
    # independently at both ends. Depth covariance is unchanged.
    np.testing.assert_allclose(total.mean(axis=0), [4, 2, 20, 4], atol=.17, rtol=1e-9)
    np.testing.assert_allclose(np.cov(total.T)[0, 1:], [4 / 3, 0, 2], atol=.31, rtol=1e-9)
    signed = (1-2*.2)**2 * np.array([4 / 3, 0, -2])
    np.testing.assert_allclose(np.cov(excess.T)[0, 1:], signed, atol=.31, rtol=1e-9)


@pytest.mark.parametrize("error", [0., .02, .2])
def test_singleton_adjacent_heterozygotes_on_the_same_fragment(error):
    # Adjacent sites share 118 of 120 starts. At unit depth, conditioning
    # on one read per site leaves either one common or two private draws.
    bp = (1 + 500 * np.arange(40_000)[:, None] + [0, 1]).ravel()
    own = np.tile(np.array([0, 1], np.int8), (len(bp), 1))
    counts = _sample(bp, _model(), 1., own=own, error=error).reshape(-1, 2, 2)
    alt = counts[(counts.sum(2) == 1).all(1), :, 1]
    overlap = 118 / 120
    shared = overlap / (overlap + (1 - overlap)**2)
    expected = shared * (2 * error * (1 - error)) + (1 - shared) / 2
    # Independent motifs. Allow six binomial SEs plus one event.
    assert len(alt) > 10_000
    se = np.sqrt(expected * (1 - expected) / len(alt))
    observed = np.mean(alt[:, 0] != alt[:, 1])
    assert abs(observed - expected) <= 6 * se + 1 / len(alt)


def test_full_replacement_by_hidden_donor_and_rescue_of_lost_first_mate():
    bp = 1 + 1000 * np.arange(4000)
    alleles = np.zeros((3, len(bp), 2), np.int8)
    alleles[2] = 1
    present = np.ones_like(alleles, dtype=bool)
    present[0] = False
    model = _model(read=150, insert=200, reference_bias=0.5, foreign_read_share=0.9)
    counts = _sample(bp, model, 40, alleles=alleles, present=present, n=2, donor=2, share=1)
    assert not counts[:, 0].any()
    # Half the 200 possible starts cover this site twice, so absence
    # requires *both* alignments to fail. Relative SE below .003.
    loss = 1 - np.exp(-0.5)
    expected = 1 - (loss + loss**2) / 2
    assert counts[:, 1].mean() / 40 == pytest.approx(expected, abs=.015)


def test_bias_counts_only_present_alt_on_the_emitting_homologue():
    bp = (1 + 1000 * np.arange(6000)[:, None] + [0, 1]).ravel()
    alleles = np.ones((2, len(bp), 2), np.int8)
    present = np.ones_like(alleles, dtype=bool)
    model = _model(reference_bias=.2, reference_bias_power=2)
    args = dict(alleles=alleles, n=2, donor=1, share=1, present=present)
    intact = _sample(bp, model, 16, **args)
    present[1, 1::2] = False
    deleted = _sample(bp, model, 16, **args)
    alleles[1, 1::2] = 0
    np.testing.assert_array_equal(_sample(bp, model, 16, **args), deleted)
    assert not deleted[1::2].any()
    # 59 of 60 starts also see the neighboring ALT before deletion.
    # Each estimate uses 96000 expected unthinned fragments, SE < .004.
    expected = (59 * np.exp(-.8) + np.exp(-.2)) / 60
    assert intact[::2, 1].mean() / 16 == pytest.approx(expected, abs=.02)
    assert deleted[::2, 1].mean() / 16 == pytest.approx(np.exp(-.2), abs=.02)


def test_donor_categories_and_own_misread_are_separate():
    bp = 1 + 1000 * np.arange(12_000)
    alleles = np.zeros((4, len(bp), 2), np.int8)
    alleles[1:] = 1
    own = np.zeros((len(bp), 2), np.int8)
    # Sequenced recipient 1 emits misread REF, random other 0 emits REF,
    # random other 2 emits ALT and the hidden designated donor 3 emits ALT.
    counts = _sample(bp, _model(foreign_read_share=0.4), 15, row=1, n=3, alleles=alleles,
                     own=own, donor=3, share=.25)
    expected = .25 + .75 * .4 / 2
    # SE below .0012. Applying uniform replacement last would give .35.
    assert counts[:, 1].sum() / counts.sum() == pytest.approx(expected, abs=.007)


@pytest.mark.parametrize("fraction", [0., .001, .0025])
def test_small_uniform_bleed_survives_a_recipient_deletion(fraction):
    bp = 1 + 1000 * np.arange(2400)
    pair = np.ones((2, len(bp), 2), np.int8)
    present = np.ones_like(pair, dtype=bool)
    present[1] = False
    counts = _sample(bp, _model(foreign_read_share=fraction), 100, n=2, row=1, alleles=pair, present=present)
    expected = 100 * len(bp) * fraction
    assert not counts[:, 0].any()
    # Zero is deterministic. At nonzero bleed the retained depth is Poisson.
    assert abs(counts.sum() - expected) <= 5 * np.sqrt(expected)


def test_pcr_copies_share_parent_hits_and_errors_then_acquire_their_own():
    motifs = 16_000
    bp = (1 + 700 * np.arange(motifs)[:, None] + [0, 140]).ravel()
    rate, error, depth = .4, .12, 6
    counts = _sample(bp, _model(), depth, duplicate=rate, error=error)
    totals = counts.sum(axis=1).reshape(motifs, 2)
    mean_copies = rate / (1 - rate)
    # Multiplicity W=1+Poisson(d/(1-d)). Half the hits have both sites.
    # Compound Poisson covariance is the shared rate times E[W²].
    expected = depth * .5 * ((1 + mean_copies)**2 + mean_copies)
    # With independent motifs SEs are about .036, .20 and .0015.
    assert totals[:, 0].mean() == pytest.approx(depth / (1 - rate), abs=.2)
    assert np.cov(totals.T)[0, 1] == pytest.approx(expected, abs=1.1)
    expected_alt = (1 - rate) * error + rate * 2 * error * (1 - error)
    assert counts[:, 1].sum() / counts.sum() == pytest.approx(expected_alt, abs=.01)


def test_hemizygous_error_and_variable_inserts_preserve_depth():
    bp = 1 + 2000 * np.arange(8000)
    alleles = np.zeros((1, len(bp), 2), np.int8)
    alleles[:, :, 1] = 1
    present = alleles == 0
    counts = _sample(bp, _model(read=75, insert=110, sd=70), 18, alleles=alleles, present=present, error=.1)
    # Each occupied copy gets half of the calibrated depth. About 72000
    # independent retained molecules give ALT share SE around .0012.
    assert counts.sum() / len(bp) == pytest.approx(9, abs=.19)
    assert counts[:, 1].sum() / counts.sum() == pytest.approx(.1, abs=.008)


@pytest.mark.parametrize("bias", [0, .2])
def test_replaced_genotypes_do_not_shift_draws_for_unrelated_fragments(bias):
    bp = 1 + 35 * np.arange(3000)
    model = _model(read=150, insert=220, sd=20, reference_bias=bias, foreign_read_share=.2)
    alleles = np.random.default_rng(17).integers(0, 2, (3, len(bp), 2), dtype=np.int8)
    target = np.linspace(.5, 1.5, len(bp))
    target[1900:1920] = 0
    present = np.ones_like(alleles, dtype=bool)
    present[:, 900:950, 1] = False

    def draw():
        rng = np.random.Generator(np.random.Philox(25))
        counts = _sample(bp, model, 25, target=target, alleles=alleles, present=present, n=2,
                         donor=2, share=.35, duplicate=.3, error=.04, rng=rng)
        return counts, rng.integers(0, 2**50, size=5)

    before, stream = draw()
    alleles[:, 1200:1210, 0] ^= 1
    after, following = draw()
    np.testing.assert_array_equal(stream, following)
    margin = 341 if bias else 0
    unaffected = (bp < bp[1200] - margin) | (bp > bp[1209] + margin)
    np.testing.assert_array_equal(before[unaffected], after[unaffected])
    if not bias:
        np.testing.assert_array_equal(before.sum(axis=1), after.sum(axis=1))
    assert not after[1900:1920].any() and np.any(before != after)


def test_sparse_large_coordinate_range_and_deep_coverage():
    bp = [1, 10**11, 2**63 - 1]
    ad = _sample(bp, _model(), 100_000, target=np.array([1., 0., 2.]))
    assert ad.shape == (3, 2) and ad.dtype == np.int64 and not ad[:, 1].any()
    assert not ad[1].any()
    # The nonzero targets each have at least 100k expected hits.
    np.testing.assert_allclose(ad[[0, 2], 0], [100_000, 200_000], rtol=.02, atol=1e-10)
    assert not _sample(bp, _model(), 0).any()
    assert _sample([], _model(), 10).shape == (0, 2)


@pytest.mark.parametrize("generator", [np.random.Philox, np.random.PCG64])
@pytest.mark.parametrize("width", [51, 2**31 + 1, 2**32 - 1, 2**32, 2**32 + 1])
def test_integer_draws_match_generator_through_rejections_and_buffered_words(generator, width):
    from haploom.paired_reads import _fragments, _kernel

    # Two start windows of width W and 1. For W=2**31+1 almost half
    # the uint32 words are rejected. Wider windows use the full generator.
    # Fixed lengths isolate start, side and uniformly chosen donor draws.
    bp = np.array([11, 12], np.int64)
    alleles = np.array([[[0, 1], [1, 0]], [[1, 1], [1, 1]], [[0, 0], [0, 0]]], np.int8)
    exact, compiled = (np.random.Generator(generator(932)) for _ in range(2))
    length = width - 1
    args = (alleles[0], alleles, np.empty((0, 0, 0), bool), 0, 3, -1, 0., .4,
            0., 0., length, float(length), 0., 50, width, float(length), 0., 1.)
    expected = _fragments(bp, 256., np.ones(2), exact, *args)
    actual = _kernel()(bp, 256., np.ones(2), compiled, *args)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(compiled.integers(2**32, size=11, dtype=np.uint32),
                                  exact.integers(2**32, size=11, dtype=np.uint32))
