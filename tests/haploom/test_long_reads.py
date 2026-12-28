"""Primary long-read checks from Poisson splitting and independent error laws."""

from dataclasses import replace
from math import erf, exp, log, sqrt

import numpy as np
import pytest

from haploom.libraries import ReadModel
from haploom.long_reads import (
    _foreign_alt,
    bias_bounds,
    bias_prefix,
    length,
    long_reads,
    mean_error,
    mean_other_allele_rate,
)

FIXED = ReadModel(long_read_mean_bp=600, long_read_length_sigma=0, read_quality_mean=50,
                  read_quality_sd=0, substitution_share=0)
SURVIVAL = 1 - 0.5e-5  # Deletion loss at Q50 with no substitutions.


def _draw(model, bp, depth, *, own=None, alleles=None, present=None, row=0, n=1, donor=-1, share=0.0,
          target=None, extending=None, seed=717, **extra):
    bp = np.asarray(bp, np.int64)
    if alleles is None:
        alleles = np.zeros((1, len(bp), 2), np.int8)
    if own is None:
        own = alleles[row]
    if target is None:
        target = np.ones(len(bp))
    if extending is None:
        extending = np.full(len(bp), -1, np.int8)
    return long_reads(bp, depth, np.asarray(target, float), model, np.random.Generator(np.random.Philox(seed)),
                      own=own, alleles=alleles, present=present, row=row, n=n, donor=donor, share=share,
                      context_allele=extending, context_strength=np.ones(len(bp)), **extra)


def _poisson_check(actual, expected, *, multiplicity=1):
    # A single molecule contributes zero or one hit at a site, or at most
    # two if split into two independently aligned pieces. Six standard
    # deviations plus one count tolerate sampling noise at all tested depths.
    assert np.all(np.abs(actual - expected) <= 1 + 6 * np.sqrt(multiplicity * np.asarray(expected)))


def _clipped_moment(mean, sd, low, high, exponent):
    """E exp(exponent * clipped Normal) by completing the square."""
    def cdf(x):
        return (1 + erf(x / sqrt(2))) / 2

    a, b = (low - mean) / sd, (high - mean) / sd
    q = exponent * sd
    inner = exp(exponent * mean + q**2 / 2) * (cdf(b - q) - cdf(a - q))
    return cdf(a) * exp(exponent * low) + inner + (1 - cdf(b)) * exp(exponent * high)


def test_calibrated_clipped_length_and_phred_against_continuous_integrals():
    model = ReadModel(long_read_mean_bp=30_000., long_read_length_sigma=0.9, read_quality_mean=17., read_quality_sd=7.)
    mu, sd, minimum, maximum, covered = length(model)
    expected_mu = log(30_000.) - 0.9**2 / 2
    # These moment parameters should agree well inside a bp or a Phred unit.
    np.testing.assert_allclose([mu, sd], [expected_mu, 0.9], rtol=1e-9, atol=1e-10)
    assert minimum == 500 and maximum == int(np.ceil(exp(expected_mu + 4 * 0.9))) + 1
    integral = _clipped_moment(mu, sd, log(minimum), log(maximum), 1)
    # Monotone midpoint quadrature has error at most range/(2*n).
    # Rounding read lengths to integer bp contributes up to a further 0.5.
    assert abs(integral - covered) < 0.5 + (maximum - minimum) / 200_000
    e = _clipped_moment(17, 7, 5, 50, -log(10) / 10)
    assert abs(e - mean_error(model)) < 10**-0.5 / 200_000
    assert abs(e * model.substitution_share / 3 - mean_other_allele_rate(model)) < 1e-6


def test_site_rates_thinning_loss_substitution_pull_and_saturated_context():
    model = replace(FIXED, read_quality_mean=10, substitution_share=0.6, reference_pull=0.35,
                    context_sites=1, context_factor=100, context_convert=0.3)
    target = np.array([1, 1.5, 0.25, 0.75, 1, 0])
    own = np.repeat(np.array([0, 1, 0, 1, 1, 0], np.int8)[:, None], 2, axis=1)
    kwargs = dict(own=own, target=target, extending=np.array([-1, -1, 0, 1, 0, 0], np.int8))
    depth = 50_000
    data = _draw(model, np.arange(1, 7), depth, **kwargs)
    retained = (1 - 0.1 * 0.4 / 2) * (1 - 2 * 0.1 * 0.6 / 3)
    flip = 0.1 * 0.6 / 3
    alt_stays = (1 - flip) * (1 - 0.35)
    expected = np.array([[1 - flip, flip], [1 - alt_stays, alt_stays], [0, 0.3], [0.3, 0],
                         [1 - alt_stays, alt_stays], [0, 0]])
    _poisson_check(data, depth * target[:, None] * retained * expected)
    assert data[2, 0] == data[3, 1] == 0 and not data[5].any()
    # Only the per-read quality law applies here.
    changed = _draw(replace(model, error_rate=0.31, library_error_sigma=1), np.arange(1, 7), depth, **kwargs)
    np.testing.assert_array_equal(data, changed)


def _covariance(x, y, a, b, shared):
    # For a pair of Poisson counts with common component of mean shared,
    # Var[(X-a)(Y-b)] = ab + shared^2 + shared. Groups are independent.
    observed = np.mean((x - a) * (y - b))
    assert abs(observed - shared) < 6 * sqrt((a * b + shared**2 + shared) / len(x))


def test_long_molecule_uses_one_copy_and_one_thinning_mark_over_dense_and_sparse_sites():
    model = replace(FIXED, long_read_mean_bp=100_000)
    groups, depth = 4096, 6
    bp = 1 + np.arange(groups)[:, None] * 400_008 + [0, 100, 75_000]
    own = np.tile(np.array([0, 1], np.int8), (bp.size, 1))
    target = np.tile([0.6, 0.4, 1.0], groups)
    counts = _draw(model, bp.ravel(), depth, own=own, target=target).reshape(groups, 3, 2)
    # A shared mark survives at both markers with their minimum retention.
    mean = depth * SURVIVAL * np.array([0.6, 0.4, 1]) / 2
    for j, distance in [(1, 100), (2, 75_000)]:
        shared = min(mean[0], mean[j]) * SURVIVAL * (1 - distance / 100_000)
        _covariance(counts[:, 0, 1], counts[:, j, 1], mean[0], mean[j], shared)
        _covariance(counts[:, 0, 0], counts[:, j, 1], mean[0], mean[j], 0)


def test_lognormal_length_tail_links_sites_farther_apart_than_the_mean():
    model = replace(FIXED, long_read_mean_bp=1000, long_read_length_sigma=0.9)
    groups, depth, gap = 4096, 6, 1300
    mu, sd, low, high, covered = length(model)
    bp = 1 + np.arange(groups)[:, None] * (3 * high) + [0, gap]
    counts = _draw(model, bp.ravel(), depth).reshape(groups, 2, 2)
    # Shared starts span (F-gap)+ bases. Subtract two independently
    # integrated clipped moments. Integer rounding changes either by
    # less than 0.5 bp, below 0.006 reads here against a sampling SE > 0.09.
    total = _clipped_moment(mu, sd, log(low), log(high), 1)
    clipped = _clipped_moment(mu, sd, log(low), log(gap), 1)
    shared = depth * SURVIVAL**2 * (total - clipped) / covered
    _covariance(counts[:, 0, 0], counts[:, 1, 0], depth * SURVIVAL, depth * SURVIVAL, shared)


def test_quality_is_drawn_per_read_and_clusters_error_at_adjacent_sites():
    model = replace(FIXED, read_quality_mean=23, read_quality_sd=23, reference_pull=0.24)
    groups, depth = 4096, 8
    bp = 1 + np.arange(groups)[:, None] * 4000 + [0, 1]
    counts = _draw(model, bp.ravel(), depth, own=np.ones((bp.size, 2), np.int8)).reshape(groups, 2, 2)
    # Numerically integrate the marginal and second moment over a fresh
    # normal grid. A redraw per base would instead give the mean squared.
    z = np.linspace(-8, 8, 40001)
    weights = np.exp(-z**2 / 2)
    e = 10 ** (-np.clip(23 + 23 * z, 5, 50) / 10)
    p = (1 - e / 2) * np.minimum(1, 0.24 * e / np.average(e, weights=weights))
    mean = depth * np.average(p, weights=weights)
    common = depth * (599 / 600) * np.average(p**2, weights=weights)
    _covariance(counts[:, 0, 0], counts[:, 1, 0], mean, mean, common)


@pytest.mark.parametrize("bleed", [0.00075, 0.0025])
def test_bleed_uses_only_other_sequenced_rows_and_their_own_present_copies(bleed):
    model = replace(FIXED, foreign_read_share=bleed)
    alleles = np.zeros((4, 1, 2), np.int8)
    alleles[2:] = 1
    present = np.ones_like(alleles, bool)
    present[1], present[2, 0, 0] = False, False
    draws = dict(alleles=alleles, present=present, row=1, n=3)
    depth = 800_000
    leakage = _draw(model, [1], depth, **draws)
    # At a recipient deletion, donor 0 contributes both REF copies and
    # donor 2 a single ALT. An extra hidden ALT donor is ineligible.
    _poisson_check(leakage, depth * SURVIVAL * bleed * np.array([[0.5, 0.25]]))
    replacement = _draw(model, [1], depth, donor=3, share=1, **draws)
    assert not replacement[0, 0]
    _poisson_check(replacement[0, 1], depth * SURVIVAL)


def test_bias_prefix_includes_both_edges_and_omits_absent_alt_in_wide_windows():
    rng = np.random.default_rng(41)
    alleles = rng.integers(0, 2, size=(3, 290, 2), dtype=np.int8)
    present = rng.random(alleles.shape) < 0.7
    positions = np.arange(1, 291, dtype=np.int64) * 10
    prefix = bias_prefix(alleles, present)
    bounds = bias_bounds(positions, 1150)
    for site in (0, 55, 120, 170, 289):
        include = np.abs(positions - positions[site]) <= 1150
        expected = np.sum(alleles[:, include] * present[:, include], axis=1)
        first, end = bounds[site]
        actual = [[_foreign_alt(alleles, present, prefix, i, h, first, end) for h in (0, 1)] for i in range(3)]
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("source", ["own", "bleed", "hidden"])
def test_bias_acts_on_emitting_homologue_including_misread_and_excluding_deletion(source):
    model = replace(FIXED, reference_bias=log(2) / 4, reference_bias_window_bp=100,
                    reference_bias_power=2, foreign_read_share=0.9 if source == "bleed" else 0)
    alleles = np.zeros((3, 4, 2), np.int8)
    alleles[1:] = 1
    own = np.ones((4, 2), np.int8)
    present = np.ones_like(alleles, bool)
    present[:, 2] = False
    if source != "own":
        present[0] = False
    depth = 50_000
    kwargs = dict(own=own, alleles=alleles, present=present, n=2, bias_prefix=bias_prefix(alleles, present))
    if source == "hidden":
        kwargs.update(donor=2, share=1)
    observed = _draw(model, [1, 101, 201, 301], depth, **kwargs)
    # The first two sites are exactly within radius. The third ALT is
    # deleted, leaving only the focal ALT in the fourth site's window.
    expected = np.array([0.5, 0.5, 0, 2**-0.25]) * (0.9 if source == "bleed" else 1)
    _poisson_check(observed[:, 1], expected * depth * SURVIVAL)
    assert not observed[:, 0].any() and not observed[2].any()


@pytest.mark.parametrize("minimum, mis", [(0, 0), (500, 0), (500, 1), (700, 1)])
def test_joined_pieces_clip_or_misplace_shorter_sequence_from_same_donor(minimum, mis):
    model = replace(FIXED, chimera_share=0.8, chimera_min_segment_bp=minimum, chimera_mismap_share=mis)
    alleles = np.zeros((2, 2, 2), np.int8)
    alleles[1, 1] = 1
    depth = 70_000
    data = _draw(model, [1, 2], depth, alleles=alleles, donor=1, share=1,
                 target=[1.0, 0.0], envelope_target=np.ones(2))
    # Exact rounded-junction distribution, with a minimum of one bp in
    # the first piece. A misplaced base sees the donor's ALT half the time.
    a = np.maximum(np.arange(601), 1)
    b = 600 - a
    weight = np.ones(len(a))
    weight[[0, -1]] = 0.5
    if mis and minimum <= 600:
        covered = 1
        moved = np.where(np.minimum(a, b) < minimum, np.minimum(a, b), 0)
        alt = np.average(moved / 1200, weights=weight)
    else:
        covered = np.average((a * (a >= minimum) + b * (b >= minimum)) / 600, weights=weight)
        alt = 0
    rates = np.array([0.2 + 0.8 * (covered - alt), 0.8 * alt])
    _poisson_check(data[0], depth * SURVIVAL * rates, multiplicity=2)
    assert not data[1].any()
    if not alt:
        assert not data[0, 1]


def test_sparse_gaps_keep_chimeras_with_only_an_active_partner():
    model = replace(FIXED, chimera_share=0.9, chimera_min_segment_bp=0)
    depth = 20_000
    observed = _draw(model, [1, 10**12], depth)
    _poisson_check(observed[:, 0], depth * SURVIVAL, multiplicity=2)
    assert not observed[:, 1].any()
    assert _draw(model, [], depth).shape == (0, 2)
    assert not _draw(model, [1], 0).any()


@pytest.mark.parametrize("sequenced", [True, False])
def test_misplaced_piece_cannot_copy_an_absent_donor_base(sequenced):
    model = replace(FIXED, chimera_share=.8, chimera_min_segment_bp=500, chimera_mismap_share=1.)
    alleles = np.zeros((2, 2, 2), np.int8)
    alleles[1, 1] = 1
    present = np.ones_like(alleles, bool)
    present[1, 1] = False
    data = _draw(model, [1, 2], 70_000, alleles=alleles, present=present, donor=1, share=1,
                 n=2 if sequenced else 1, target=[1., 0.], envelope_target=np.ones(2))
    # The donor's only present marker is REF. Substitution is disabled.
    assert not data[:, 1].any()
    _poisson_check(data[0, 0], 70_000 * SURVIVAL, multiplicity=2)
