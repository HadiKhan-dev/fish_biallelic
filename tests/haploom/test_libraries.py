"""Independent laws for sample, region, site and call-set generating factors."""

import json
from dataclasses import replace
from hashlib import blake2b
from math import exp

import numpy as np
import pytest

from haploom.libraries import ReadModel, libraries, preset, shared


def _rng(*key):
    seed = blake2b(json.dumps(key).encode(), digest_size=16).digest()
    return np.random.default_rng(int.from_bytes(seed, "little"))


def _close(actual, expected):
    # Check replay well below the scale of any depth effect while allowing
    # ordinary roundoff in independent products, powers and reductions.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def test_presets_supply_coherent_read_callset_structure_and_qc_options():
    # All exact comparisons here are supplied constants, never estimates.
    assert not any(preset("").values())
    short = preset("short_read_cohort")
    long = preset("long_read_cohort")
    assert short["artefacts"] == long["artefacts"] == {"balance_dispersion": 0.}
    assert not any(p[k] for p in (short, long) for k in ("structure", "qc"))
    a, b = ReadModel(**short["reads"]), ReadModel(**long["reads"])
    assert (a.read_length_bp, a.error_rate, a.depth_cv, a.site_depth_window_bp) == (150, 0.0035, 0.21, 4500)
    assert (a.site_loss_fraction, a.site_loss_fine_fraction, a.region_depth_cv) == (0.42, 0.1, 0.27)
    assert (b.long_read_mean_bp, b.read_quality_mean, b.context_factor, b.foreign_read_share) == (3000, 22, 20, 0.01)
    assert (b.site_depth_cv, b.region_depth_window_bp, b.reference_pull) == (0.15, 12000, 0.007)
    first, second = preset("realistic"), preset("realistic_long_reads")
    assert first["qc"] == second["qc"] == dict(site_filter="on", sample_filter="on")
    assert first["structure"] == dict(enabled=True, collapsed_fraction=0.055, collapsed_mean_bp=5000,
                                      collapsed_psv_share=0.02, collapsed_carrier_frequency=0.8)
    assert second["structure"] == {"enabled": True}
    assert first["artefacts"]["miss"] == 0.0024 and second["artefacts"]["miss"] == 0.00144
    assert first["reads"]["error_rate"] == 2e-5
    assert ReadModel(**second["reads"]) == replace(b, site_depth_cv=0.05, site_depth_window_bp=1000,
                                                   site_loss_fraction=0.30, site_loss_fine_fraction=0.15,
                                                   site_loss_fine_window_bp=300)
    first["reads"].update(error_rate=0, site_loss_fraction=0)
    clean = ReadModel(**first["reads"])
    assert clean.error_rate == clean.site_loss_fraction == 0
    assert preset("realistic")["reads"]["site_loss_fraction"] == 0.3
    with pytest.raises(ValueError, match="preset"):
        preset("unrecognized")


@pytest.mark.parametrize("options", [
    dict(error_rate=-0.1), dict(error_rate=0.5), dict(read_length_bp=True), dict(read_length_bp=150.25),
    dict(depth_cv=np.nan), dict(context_factor=np.inf), dict(count_dispersion=-0.1),
    dict(site_loss_fraction=1), dict(dropout_fraction=1), dict(site_loss_fine_fraction=0.1),
    dict(region_depth_cv=0.2), dict(read_length_bp=100, fragment_mean_bp=0),
    dict(long_read_mean_bp=499), dict(read_length_bp=150, long_read_mean_bp=1000),
    dict(heterozygote_alt_probability=0), dict(long_read_mean_bp=3000, heterozygote_alt_probability=0.51),
    dict(read_length_bp=150, reference_bias_window_bp=10), dict(long_read_mean_bp=1000, reference_bias=0.1),
    dict(reference_bias=0.2), dict(reference_bias_power=0), dict(foreign_read_share=0.01),
    dict(uncalled_base_probability=1.2), dict(long_read_mean_bp=500, uncalled_base_probability=0.01),
    dict(read_quality_mean=3), dict(read_length_bp=150, chimera_share=0.02),
    dict(library_error_sigma=3.1), dict(duplicate_rate=0.2), dict(read_length_bp=150, duplicate_rate=0.9),
    dict(exogenous_read_share=0.5), dict(exogenous_read_share=0.01, exogenous_window_fraction=0),
    dict(injected_outlier_rate=0.2, injected_outlier_pattern="heterogeneous"), dict(allele_misread=0.5),
    dict(contamination_samples=["A"], contamination_shares=[0]),
    dict(contamination_samples=["A", "B"], contamination_shares=[0.1]),
    dict(contamination_samples=["A", "A"], contamination_shares=[0.1, 0.2]),
    dict(contamination_samples=["A"], contamination_shares=[1], contamination_donors=["A"]),
    dict(contamination_samples=["A"], contamination_shares=[1], contamination_share=0.1),
])
def test_invalid_designs(options):
    with pytest.raises(ValueError):
        ReadModel(**options)


def test_single_donor_may_be_hidden_and_explicit_shares_override_random_selection():
    model = ReadModel(contamination_samples=["seq"], contamination_shares=[1.], contamination_donors=["absent"])
    assert model.contamination_samples == ("seq",)
    factors = libraries(model, ("seq",), ("hidden", "absent"), _rng)
    np.testing.assert_array_equal(factors.donor, [2])
    np.testing.assert_array_equal(factors.share, [1.])  # Explicit input, copied unchanged.
    with pytest.raises(ValueError, match="absent"):
        libraries(model, ("seq",), (), _rng)
    with pytest.raises(ValueError, match="seq"):
        libraries(model, ("other",), ("seq", "absent"), _rng)
    random = replace(model, contamination_donors=())
    with pytest.raises(ValueError, match="two"):
        libraries(random, ("seq",), ("absent",), _rng)
    # The donor needs to exist before the stochastic recipient draw.
    for fraction in (1., .01):
        with pytest.raises(ValueError, match="two"):
            libraries(ReadModel(contamination_share=.2, contamination_sample_fraction=fraction),
                      ("seq",), ("absent",), _rng)
    none = libraries(ReadModel(contamination_share=.2, contamination_sample_fraction=0.),
                     ("seq",), (), _rng)
    assert none.donor.tolist() == [-1]
    two = libraries(random, ("seq", "other"), ("absent",), _rng)
    np.testing.assert_array_equal(two.donor, [1, -1])


def test_reordering_never_changes_the_donor_or_genome_wide_factors():
    names = ("x10", "y", "x1", "z", "x", "ö", "x2")
    order = np.array([5, 1, 6, 3, 4, 0, 2])
    moved = tuple(names[i] for i in order)
    model = ReadModel(depth_cv=0.4, library_error_sigma=0.3, contamination_share=0.6,
                      read_length_bp=120, duplicate_rate=0.2, exogenous_read_share=0.1)
    a = libraries(model, names, ("hidden",), _rng)
    b = libraries(model, moved, ("hidden",), _rng)
    assert np.all((a.donor >= 0) & (a.donor < len(names)) & (a.donor != np.arange(len(names))))
    np.testing.assert_array_equal(order[b.donor], a.donor[order])
    for field in ("depth_factor", "error_factor", "share", "duplicate", "exogenous"):
        _close(getattr(b, field), getattr(a, field)[order])


def test_normalized_depth_error_susceptibility_and_clipped_exponential_laws():
    n = 10_000
    model = ReadModel(depth_cv=0.3, library_error_sigma=0.4, read_length_bp=150, duplicate_rate=0.45,
                      contamination_share=0.5, contamination_sample_fraction=0.6,
                      exogenous_read_share=0.3, exogenous_sample_fraction=0.75)
    effects = libraries(model, tuple(map(str, range(n))), (), _rng)
    _close(effects.depth_factor.mean(), 1)
    # Depth SD has standard error below .004 and the log-error mean and SD
    # below .005. Its mean shift is -sigma**2/2 without sample normalization.
    assert abs(effects.depth_factor.std() - 0.3) < 0.025
    log_error = np.log(effects.error_factor)
    assert abs(log_error.mean() + 0.08) < 0.025
    assert abs(log_error.std() - 0.4) < 0.025
    np.testing.assert_array_equal(effects.donor >= 0, effects.share > 0)
    # Integrate P(X>t) up to the clipping bound. Standard errors for the
    # mean and affected fraction are each <= 0.005 for these bounded laws.
    for values, probability, scale, cap in (
        (effects.share, 0.6, 0.5, 1), (effects.duplicate, 1, 0.45, 0.9), (effects.exogenous, 0.75, 0.3, 0.45),
    ):
        assert np.all((values >= 0) & (values <= cap))
        assert abs((values > 0).mean() - probability) < 0.03
        assert abs(values.mean() - probability * scale * (1 - exp(-cap / scale))) < 0.03


def test_occupying_an_empty_window_leaves_existing_windows_and_bases_unchanged():
    model = ReadModel(long_read_mean_bp=3000, site_depth_window_bp=1000, site_depth_cv=0.4,
                      site_loss_fraction=0.3, site_loss_fine_fraction=0.2, site_loss_fine_window_bp=200,
                      region_depth_cv=0.35, region_depth_window_bp=1000, context_sites=0.4,
                      exogenous_read_share=0.08, exogenous_window_bp=1000, exogenous_window_fraction=0.5)
    # A previously empty window near the left edge and a very long physical gap.
    bp = np.r_[999, 1000, 1199, 1999, 2000, 3000 + 119 * np.arange(900), 10**12]
    keep = bp // 1000 != 1
    a = shared(model, bp, "c", _rng)
    b = shared(model, bp[keep], "c", _rng)
    _close(a.site[keep], b.site)
    _close(a.regional("P")[keep], b.regional("P"))
    _close(a.context_strength[keep], b.context_strength)
    np.testing.assert_array_equal(a.context_allele[keep], b.context_allele)
    np.testing.assert_array_equal(a.exogenous[keep], b.exogenous)
    # 1000 and 1199 share even the fine window. The 1 kb region also
    # includes 1999, with independent factors on either side and across IDs.
    _close(a.site[1], a.site[2])
    regional = a.regional("P") / a.site
    _close(regional[1:4], regional[1])
    assert not np.allclose(regional[[0, 4]], regional[1])
    assert not np.allclose(a.regional("P"), a.regional("Q"))
    assert not np.allclose(a.site, shared(model, bp, "other", _rng).site)


def test_log_normal_site_and_sample_windows_and_two_independent_losses():
    bp = 7 + np.arange(80_000, dtype=np.int64) * 1000
    model = ReadModel(site_depth_window_bp=500, site_depth_cv=0.4,
                      region_depth_window_bp=1000, region_depth_cv=0.25)
    panel = shared(model, bp, "c", _rng)
    # Independent lognormal windows. Even for CV=.4 the standard errors of
    # mean and SD are under .002. Sample and site factors must decorrelate.
    region = panel.regional("S") / panel.site
    for values, cv in ((panel.site, 0.4), (region, 0.25)):
        assert abs(values.mean() - 1) < 0.012
        assert abs(values.std() - cv) < 0.012
    assert abs(np.corrcoef(panel.site, region)[0, 1]) < 0.025
    model = ReadModel(site_loss_fraction=0.4, site_loss_fine_window_bp=300, site_loss_fine_fraction=0.2)
    both = shared(model, bp, "c", _rng).site
    coarse = shared(replace(model, site_loss_fine_fraction=0), bp, "c", _rng).site
    fine = shared(replace(model, site_loss_fraction=0), bp, "c", _rng).site
    _close(both, coarse * fine)
    # The means and affected proportions have SE <= .0018 over 80k windows.
    assert abs((coarse < 1).mean() - 0.4) < 0.011
    assert abs((fine < 1).mean() - 0.2) < 0.011
    assert abs(both.mean() - 0.8 * 0.9) < 0.011


def test_shared_context_and_fixed_external_alleles_inside_conserved_windows():
    model = ReadModel(long_read_mean_bp=500, context_sites=0.35, exogenous_read_share=0.1,
                      exogenous_window_fraction=0.4, exogenous_window_bp=4, exogenous_alt_probability=0.2)
    factors = shared(model, np.arange(4, 80_004), "c", _rng)
    assert factors.context_allele.dtype == factors.exogenous.dtype == np.int8
    assert factors.context_strength.dtype == np.float64
    mapped = factors.exogenous >= 0
    context = factors.context_allele >= 0
    assert (mapped.reshape(-1, 4).sum(axis=1) % 4 == 0).all()
    # At least 20k independent windows or sites per comparison, standard
    # error at most .0036 including the exponential strength over 80k sites.
    assert abs(mapped.mean() - 0.4) < 0.022
    assert abs(factors.exogenous[mapped].mean() - 0.2) < 0.02
    assert abs(context.mean() - 0.35) < 0.015
    assert abs(factors.context_allele[context].mean() - 0.5) < 0.02
    assert abs(factors.context_strength.mean() - 1) < 0.022


def test_drop_tract_compensation_and_chimeric_envelope_use_identical_regional_draws():
    model = ReadModel(region_depth_cv=0.1, region_depth_window_bp=17, site_depth_cv=0.2,
                      count_dispersion=0.25, dropout_fraction=0.29)
    factors = shared(model, np.arange(1, 101), "c", _rng)
    target, before = factors.target("P", _rng("counts"), with_envelope=True)
    _close(target, factors.target("P", _rng("counts")))
    ref = factors.regional("P") * _rng("counts").gamma(4, 0.25, size=100) * (100 / 71)
    _close(before, ref)
    missing = np.flatnonzero(target == 0)  # The tract is explicitly zeroed.
    np.testing.assert_array_equal(missing, missing[0] + np.arange(29))
    ref[missing] = 0
    _close(target, ref)
    other = shared(replace(model, count_dispersion=0), np.arange(1, 101), "c", _rng)
    np.testing.assert_array_equal(np.flatnonzero(other.target("P", _rng("other")) == 0), missing)


def test_gamma_poisson_variance_and_no_dispersion_without_an_effect():
    factors = shared(ReadModel(count_dispersion=0.25), np.arange(1, 80_001), "c", _rng)
    intensity = factors.target("P", _rng("gamma"))
    depth = _rng("reads").poisson(3 * intensity)
    # Independent Gamma(4,.25) intensities. The mixed-Poisson mean has
    # SE .0081 and its variance estimate SE about .034.
    assert abs(depth.mean() - 3) < 0.05
    assert abs(depth.var() - (3 + 0.25 * 3**2)) < 0.21
    g = _rng("no effect")
    clean = shared(ReadModel(), [1, 2], "c", _rng)
    _close(clean.target("P", g), [1, 1])
    assert g.bit_generator.state == _rng("no effect").bit_generator.state
    assert (clean.context_allele == -1).all() and (clean.exogenous == -1).all()


@pytest.mark.parametrize("bp", [[], [723]])
def test_empty_or_one_marker_contig(bp):
    model = ReadModel(**preset("realistic_long_reads")["reads"], exogenous_read_share=0.2,
                      dropout_fraction=0.999, count_dispersion=0.2)
    factors = shared(model, bp, "one", _rng)
    for values in (factors.site, factors.context_allele, factors.context_strength, factors.exogenous,
                   factors.regional("P"), factors.target("P", _rng("gamma"))):
        assert values.shape == (len(bp),)
    assert np.all(factors.target("P", _rng("gamma")) > 0)
