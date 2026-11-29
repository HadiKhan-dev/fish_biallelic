"""EC10 (r5 informativeness, recounted among unflagged samples) and EC11 (site-filter applicability, rule
combination, rule bits and the record, fitted in the contig's canonical REF/ALT coding and reported in the input
coding)."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.evidence.quality.parameters import (
    SampleQualityParameters,
    SiteQualityParameters,
)
from haplotype_reconstruction.science.evidence.quality.site_quality import RULES, filter_sites
from tests.methods.evidence._builders import contaminated_cohort, rule, simulate_counts

OFF = SampleQualityParameters(enabled=False)


def _carrier_sites(rng, n_samples=20, n_sites=1200, planted=((1, 40), (3, 40))):
    """Clean deep reads (no errors) with planted sites carried by exactly k heterozygous libraries (10 of 20 reads
    ALT) and REF-homozygous elsewhere (0 of 20)."""
    positions, counts, _ = simulate_counts(rng, n_samples, n_sites, depth=20, error=0.0)
    sites = rng.choice(n_sites, size=sum(m for _, m in planted), replace=False)
    groups = {}
    start = 0
    for k, m in planted:
        chosen = np.sort(sites[start:start + m])
        start += m
        groups[k] = chosen
        for site in chosen:
            counts[:, site] = (20, 0)
            counts[rng.choice(n_samples, size=k, replace=False), site] = (10, 10)
    return positions, counts, groups


@pytest.mark.method_unit("ec10")
def test_r5_rejects_strictly_fewer_expected_carriers_than_the_threshold(rng):
    positions, counts, groups = _carrier_sites(rng)
    site, _, _ = filter_sites(positions, counts, SiteQualityParameters(), OFF, team=1)
    r5 = rule(site.rule_bits, "r5")
    assert r5[groups[1]].all()  # one expected carrier < 2
    assert not r5[groups[3]].any()  # three expected carriers
    assert not site.kept[groups[1]].any()  # drop_uninformative_sites (default) removes them


@pytest.mark.method_unit("ec10", "ec11")
def test_drop_uninformative_setting_decides_whether_r5_removes(rng):
    positions, counts, groups = _carrier_sites(rng)
    site, _, _ = filter_sites(positions, counts, SiteQualityParameters(drop_uninformative_sites=False), OFF, team=1)
    r5 = rule(site.rule_bits, "r5")
    assert r5[groups[1]].all()  # the bit is still recorded
    assert site.applied_rules == ("r1", "r2", "r3", "r4")
    assert "r5" not in site.removed_only_by
    other = np.any([rule(site.rule_bits, name) for name in ("r1", "r2", "r3", "r4")], axis=0)
    assert_array_equal(site.kept, ~other)


def _recount_cohort():
    """The contaminated cohort (library 3 carries 10 % foreign reads) with 60 planted sites carried by library 3 and
    two other libraries (5 of 10 reads ALT) and REF-homozygous elsewhere."""
    positions, counts, monomorphic = contaminated_cohort()
    rng = np.random.default_rng(99)
    planted = np.sort(rng.choice(np.flatnonzero(monomorphic), size=60, replace=False))
    for site in planted:
        counts[:, site] = (10, 0)
        others = rng.choice(np.r_[0:3, 4:counts.shape[0]], size=2, replace=False)
        counts[np.r_[3, others], site] = (5, 5)
    return positions, counts, planted


@pytest.fixture(scope="module")
def recount():
    positions, counts, planted = _recount_cohort()
    config = SiteQualityParameters(minimum_expected_carriers=2.5)
    with_qc = filter_sites(positions, counts, config, SampleQualityParameters(), team=1)
    without = filter_sites(positions, counts, config, OFF, team=1)
    return planted, with_qc, without


@pytest.mark.method_unit("ec10")
def test_r5_is_recounted_among_unflagged_samples_only(recount):
    """Three carriers including the flagged library: 3 >= 2.5 among all samples, 2 < 2.5 among the unflagged."""
    planted, (site, samples, _), (site_off, _, _) = recount
    assert samples.applied and list(np.flatnonzero(samples.flagged)) == [3]
    assert site.r5_excluded_samples == 1
    assert not rule(site_off.rule_bits, "r5")[planted].any()
    assert rule(site.rule_bits, "r5")[planted].all()


@pytest.mark.method_unit("ec10", "ec11")
def test_r1_to_r4_are_not_recalibrated_by_the_recount(recount):
    _, (site, _, _), (site_off, _, _) = recount
    for name in ("r1", "r2", "r3", "r4"):
        assert_array_equal(rule(site.rule_bits, name), rule(site_off.rule_bits, name))
    assert site.parameters.depth == site_off.parameters.depth


@pytest.mark.method_unit("ec11")
def test_disabled_filter_retains_every_site_and_records_why(rng):
    positions, counts, _ = simulate_counts(rng, 10, 1200)
    site, samples, sharing = filter_sites(positions, counts, SiteQualityParameters(enabled=False),
                                          SampleQualityParameters(), team=1)
    assert site.kept.all() and not site.applied and site.reason == "site filter off"
    assert samples is None
    assert sharing.sites == 1200  # read sharing is then measured on all SNPs


@pytest.mark.method_unit("ec11")
def test_inapplicable_calibration_retains_every_site_and_records_why(rng):
    positions, counts, _ = simulate_counts(rng, 10, 999)
    site, samples, _ = filter_sites(positions, counts, SiteQualityParameters(), SampleQualityParameters(), team=1)
    assert site.kept.all() and site.enabled and not site.applied
    assert site.reason == "fewer than 1000 biallelic SNPs"
    assert samples is None


@pytest.mark.method_unit("ec11")
def test_rule_bits_combination_and_counts(planted):
    _, _, _, site = planted
    bits = {name: rule(site.rule_bits, name) for name in RULES}
    assert site.applied_rules == RULES
    assert_array_equal(site.kept, ~np.any([bits[name] for name in RULES], axis=0))
    assert site.flagged == {name: int(bits[name].sum()) for name in RULES}
    for name in RULES:
        others = np.any([bits[o] for o in RULES if o != name], axis=0)
        assert site.removed_only_by[name] == int((bits[name] & ~others).sum())
    assert not (np.asarray(site.rule_bits) & 1).any()  # bit 0 is unused (r0 is the loader's)


@pytest.mark.method_unit("ec11")
def test_fits_use_the_canonical_coding_and_report_in_the_input_coding(rng):
    """The same physical data in the two codings give the same decisions; fitted ALT quantities are reported in the
    coding of the input (h0 and the sample-QC balance reflect)."""
    positions, counts, _ = simulate_counts(rng, 24, 1500, depth=12, balance=0.46)
    direct = filter_sites(positions, counts, SiteQualityParameters(), SampleQualityParameters(), team=1)
    swapped = filter_sites(positions, np.ascontiguousarray(counts[..., ::-1]), SiteQualityParameters(),
                           SampleQualityParameters(), team=1, search_alleles_reversed=True)
    assert_array_equal(direct[0].kept, swapped[0].kept)
    assert_array_equal(direct[0].rule_bits, swapped[0].rule_bits)
    assert_allclose(swapped[0].parameters.balance.h0, 1.0 - direct[0].parameters.balance.h0, rtol=0, atol=1e-10)
    assert_allclose(direct[0].parameters.error.eps0, swapped[0].parameters.error.eps0, rtol=1e-9)
    assert_allclose(swapped[1].heterozygote_balance, 1.0 - direct[1].heterozygote_balance, rtol=0, atol=1e-10)
    lo, hi = direct[1].balance_interval
    assert_allclose(swapped[1].balance_interval, (1.0 - hi, 1.0 - lo), rtol=0, atol=1e-10)
    assert_array_equal(direct[1].flagged, swapped[1].flagged)
