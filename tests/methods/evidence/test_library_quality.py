"""Per-library quality checks on counts with planted supports."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import binom, chi2

from haplotype_reconstruction.science.evidence.quality import sample_quality as quality
from haplotype_reconstruction.science.evidence.quality.parameters import SampleQualityParameters


def _curve(edges, phi):
    return SimpleNamespace(applied_tail=None, range_bp=edges[-1], consumer_curve=lambda: (edges, phi, edges[-1]))


@pytest.mark.method_unit("ec12")
def test_carrier_and_fragment_weights_include_eligible_neighbours_across_tiles():
    positions = np.array([1, 10, 50, 100, 200])
    depth = np.full((5, 3), 20, dtype=np.int64)
    depth[-1, 2] = 0
    alt = np.array([[0, 0, 0], [5, 0, 0], [5, 5, 0], [0, 0, 0], [0, 0, 0]])
    e, level = 0.01, 0.02
    edges, phi = np.array([0, 30, 100]), np.array([0.5, 0.25])
    collected = quality._Collector(3, e, level, 0.5, _curve(edges, phi), np.array([50]))
    collected.add(alt[:3], depth[:3], positions[:3])
    collected.add(alt[3:], depth[3:], positions[3:])
    (sample, region, orientation, d, k, weight), _, _ = collected.finish()
    # Direct binomial tails and a tiny pairwise distance matrix provide the reference.
    carriers = (depth > 0) & (binom.sf(alt - 1, depth, e) <= level)
    eligible = (depth > 0) & ((carriers.sum(axis=1)[:, None] - carriers) == 0)
    assert_array_equal(collected.eligible, [4, 3, 2])
    site, row = np.nonzero(eligible)
    distances = np.abs(positions[site, None] - positions[site][None, :])
    same_library = (row[:, None] == row[None, :]) & (distances > 0)
    other = np.select([distances < 30, distances < 100], phi, default=0.0)
    expected_weight = 1 / (1 + (same_library * other).sum(axis=1))
    expected = {}
    for i, s, w in zip(site, row, expected_weight, strict=True):
        key = (s, int(positions[i] >= 50), 1, depth[i, s], alt[i, s])
        expected[key] = expected.get(key, 0.0) + w
    assert list(zip(sample, region, orientation, d, k, strict=True)) == sorted(expected)
    # Composite weights are fractions summed in histogram and site order respectively.
    assert_allclose(weight, [expected[key] for key in sorted(expected)], rtol=0, atol=1e-10)


@pytest.fixture
def planted_quality():
    rng = np.random.default_rng(538)
    samples, sites, depth = 6, 880, 50
    positions = np.arange(sites) * 1000 + 1
    alt = rng.binomial(depth, 0.01, (samples, sites))
    excess = rng.random(sites) < 0.42
    alt[0, excess] = rng.binomial(depth, 0.12, excess.sum())
    alt[1, :sites // 4] = rng.integers(0, depth + 1, sites // 4)
    counts = np.stack((depth - alt, alt), axis=-1).astype(np.int32)
    params = SampleQualityParameters(minimum_samples=samples, artefact_regions=4)
    return counts, positions, params


def _assess(counts, positions, params, *, error=0.01, interval=(0.45, 0.54)):
    return quality.assess_counts(
        counts, positions, np.ones(len(positions), dtype=bool), 0.5, error, params,
        read_sharing=_curve(np.array([0]), np.array([])), balance_interval=interval,
    )


@pytest.mark.method_unit("ec13")
def test_regional_mixture_assigns_local_artefact_and_separates_planted_foreign_like_counts(planted_quality):
    counts, positions, params = planted_quality
    result = _assess(counts, positions, params)
    assert result.applied, result.reason
    assert result.artefact_regions == 4
    lower = max(params.minimum_foreign_fraction / 2, 2 * 0.01)
    upper = params.heterozygote_floor_ratio * min(0.45, 1 - 0.54) / 2
    # These endpoints are scalar products and divisions of the supplied constants.
    assert_allclose([result.minimum_fraction, result.fraction_ceiling], [lower, upper], rtol=0, atol=1e-10)
    assert result.artefact_peak[1] > result.artefact_share[1] + 0.2
    # The geometric amplitude grid and finite observations limit how closely 0.12 can be recovered.
    assert_allclose(result.foreign_fraction[0], 0.12, atol=0.04, rtol=0)
    assert result.foreign_share[0] > 0.1


@pytest.mark.method_unit("ec14")
def test_quality_flags_use_the_working_threshold_and_report_undefined_zero_weight_amplitudes(planted_quality):
    counts, positions, params = planted_quality
    result = _assess(counts, positions, params)
    fractions = quality._grids(0.01, (0.45, 0.54), params)[0][2]
    threshold = chi2.isf(2 * params.carrier_tail_level / (len(fractions) * len(counts)), 1)
    assert_allclose(result.significance_threshold, threshold, rtol=0, atol=1e-10)  # independent scalar chi-square call
    assert_array_equal(result.flagged, result.lrt >= threshold)
    assert result.lrt[0] > threshold + 10
    assert result.lrt[1] < threshold - 1
    assert np.all(result.lrt >= 0)
    assert np.isnan(result.foreign_fraction[result.foreign_share == 0]).all()
    assert np.isfinite(result.detection_limit_divergent).all()
    guarded = _assess(counts[:1], positions, params)
    assert not guarded.applied and "samples with observed cells" in guarded.reason
    assert_array_equal(guarded.flagged, [False])
    unseparated = _assess(counts, positions, params, error=0.09, interval=(0.38, 0.58))
    assert not unseparated.applied and "detection floor" in unseparated.reason


@pytest.mark.method_unit("ec15")
def test_inherited_segment_counts_complete_pair_region_by_read_sharing_events():
    positions = np.array([100, 115, 150, 300, 1_290, 1_310])
    depth = np.full((6, 4), 40, dtype=np.int64)
    alt = np.zeros_like(depth)
    alt[:, :2] = np.column_stack(([20, 20, 4, 20, 20, 20], [19, 19, 5, 19, 19, 19]))
    selected = quality._Collector(4, 0.01, 0.01, 0.5, _curve(np.array([0]), np.array([])), np.array([]))
    selected.add(alt, depth, positions)
    _, cells, _ = selected.finish()
    config = replace(SampleQualityParameters(), segment_gap_bp=600, segment_minimum_events=2)
    segment, = quality._segments(4, cells, np.array([False, True, False, False]), config, reach_bp=30)
    assert (segment.sample, segment.partner, segment.start, segment.end, segment.cells) == (0, 1, 100, 300, 4)
    assert segment.events == 2.0  # one pair of cells weighs 1/2 each plus one independent event
    # Read fractions include the low-amplitude pair cell at position 150.
    assert_allclose([segment.minor_read_fraction, segment.partner_minor_read_fraction], [64 / 160, 62 / 160],
                    atol=1e-10, rtol=0)


@pytest.mark.method_unit("ec13")
def test_alternative_fit_reaches_the_fraction_maximum_whatever_the_sample_order():
    # C02: the warm-started alternative chain could stop at the all-foreign vertex (class weights near zero), below
    # the fraction's maximum; a permutation of the libraries moves the site filter's eps0 at the 2e-12 level, which
    # then moved library 3's statistic by 3.4 and its fraction from 0.124 to 0.108.
    from tests.methods.evidence._builders import contaminated_cohort
    from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
    from haplotype_reconstruction.science.evidence.quality.site_quality import filter_sites

    positions, counts, _ = contaminated_cohort()
    parameters = EvidenceParameters()
    order = np.random.default_rng(1).permutation(counts.shape[0])
    fits = []
    for rows in (np.arange(counts.shape[0]), order):
        _, samples, _ = filter_sites(positions, np.ascontiguousarray(counts[rows]), parameters.site_quality,
                                     parameters.sample_quality, team=1)
        library = int(np.flatnonzero(rows == 3)[0])
        fits.append((samples.lrt[library], samples.foreign_fraction[library]))
    # Two converged EM fits from eps0 values 2e-12 apart: well above rounding, far below a meaningful nat.
    assert_allclose(fits[0][0], fits[1][0], rtol=1e-6, atol=0)
    # The same grid point (the next best is 1 nat lower); the grid's lower end is 2 eps0, so its values move with eps0.
    assert_allclose(fits[0][1], fits[1][1], rtol=1e-9, atol=0)
    # Palindromic _region_bounds (A37-09) gives mirror-invariant maximum 1007.987 (vs 1008.247/1007.966 pre-fix
    # forward/reverse); still >3 nats above the C02 trapped all-foreign vertex (~1004.8).
    assert fits[0][0] > 1007.5


@pytest.mark.method_unit("ec12")
@pytest.mark.parametrize("reflected", [False, True])
def test_soft_carrier_split_contributes_to_tie_count_in_both_collection_modes(monkeypatch, reflected):
    # Nine reads of each allele. Both orientations have >2 threshold carriers,
    # but the three depth-five samples are soft ALT carriers, leaving a split cell.
    counts = np.zeros((20, 2, 2), dtype=np.int32)
    counts[:3, 0] = [3, 2]
    counts[3, 0] = [0, 3]
    counts[:, 1, 0] = 10
    if reflected:
        counts = counts[..., ::-1].copy()
    outputs = []
    for limit in (1000, 0):
        monkeypatch.setattr(quality, "_SAMPLE_STRIP_TRIGGER", limit)
        outputs.append(quality.assess_counts(
            counts, np.array([1, 10]), np.ones(2, bool), 0.5, 0.01, SampleQualityParameters(),
            read_sharing=_curve(np.array([0, 500]), np.array([0.1])), balance_interval=(0.45, 0.54),
        ))
    assert outputs[0].tie_events == outputs[1].tie_events
    assert outputs[0].tie_events.entries[0].inside_tie == 1
    assert_array_equal(outputs[0].flagged, outputs[1].flagged)


@pytest.mark.method_unit("ec14")
def test_foreign_fraction_refinement_does_not_add_an_untested_likelihood(planted_quality, monkeypatch):
    counts, positions, params = planted_quality
    # Put the planted amplitude in the interior of the grid.
    rng = np.random.default_rng(45414)
    alt = rng.binomial(50, np.where(rng.random(len(positions)) < 0.45, 0.074, 0.01))
    counts[0] = np.stack((50 - alt, alt), axis=1)
    fits = {}
    original = quality._fit

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        fits["null"], fits["alt"] = result[:2]
        fits["grid"] = args[4]
        return result

    monkeypatch.setattr(quality, "_fit", capture)
    result = _assess(counts, positions, params)
    assert np.min(np.abs(fits["grid"] - result.foreign_fraction[0])) > 1e-6
    # The sample and separation weights are both one for this design. The
    # tolerance covers reductions in nats, far below one unit of the statistic.
    expected = 2.0 * np.maximum(0.0, fits["alt"].max(axis=1) - fits["null"])
    assert_allclose(result.lrt, expected, rtol=1e-9, atol=1e-9)
    assert_array_equal(result.flagged, expected >= result.significance_threshold)
