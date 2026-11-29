"""Known read-count laws for the training and fallback boundaries."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import betabinom, binom

from haplotype_reconstruction.science.evidence.read_model import calibrate as calibration
from haplotype_reconstruction.science.evidence.read_model import fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from tests.methods.evidence import _builders as eb


def _histogram(*, concentration=None):
    depth = np.repeat([20, 31, 44], [21, 32, 45])
    alt = np.concatenate([np.arange(size + 1) for size in (20, 31, 44)])
    error, mean = 0.014, 0.48
    kernels = np.stack((
        binom.pmf(alt, depth, error),
        binom.pmf(alt, depth, mean) if concentration is None
        else betabinom.pmf(alt, depth, mean * concentration, (1 - mean) * concentration),
        binom.pmf(alt, depth, 1 - error),
    ))
    proportions = np.array([
        [0.50, 0.30, 0.20], [0.22, 0.45, 0.33], [0.31, 0.49, 0.20],
        [0.20, 0.35, 0.45], [0.37, 0.31, 0.32], [0.35, 0.44, 0.21],
    ])
    # Integer histograms nearest to the known expected observation counts, with different nuisance mixtures.
    # Fortran-contiguous to match calibrate.histograms() column slicing and declared cached kernel overloads.
    hist = np.asfortranarray(np.rint(4_000 * proportions @ kernels))
    return hist, depth, alt


@pytest.mark.method_unit("ec18")
def test_shared_model_polishes_all_starts_and_restores_training_sample_order():
    hist, depth, alt = _histogram()
    config = ReadModelParameters()
    fit_model = fit.fit_shared(hist, depth, alt, config)
    details = fit_model.details
    assert len(details.fit_diagnostics.starts) == len(config.em_starts)
    assert details.starts_in_band >= 1
    for start in details.fit_diagnostics.starts:
        if start.polish_converged:
            assert start.train_log_likelihood >= start.em_log_likelihood - 1e-7
    # Rounded binomial histogram counts impose finite resolution on the recovered probabilities.
    error, mean = fit_model.error_and_heterozygote()
    assert_allclose(error, 0.014, rtol=0, atol=0.001)
    assert_allclose(mean, 0.48, rtol=0, atol=0.003)
    assert np.max(np.ptp(fit_model.mixing, axis=0)) > 0.5
    permutation = np.array([5, 0, 4, 1, 3, 2])
    permuted = fit.fit_shared(hist[permutation], depth, alt, config)
    # Content sorting gives the same reduction order. Allow harmless floating arithmetic in the stored logits.
    assert_allclose(permuted.local(), fit_model.local()[permutation], rtol=0, atol=1e-10)


@pytest.mark.method_unit("ec19")
def test_pooled_hyperfit_uses_measurement_error_and_handles_a_boundary_or_missing_curvature():
    def moments(values, variance, shared=0.25):
        return fit._normal_hyperfit(np.array(values, float), np.array(variance, float), shared)

    observations = np.array([-3.0, -1.0, 1.0, 3.0]) + 0.5
    mean, variance = moments(observations, [0.5] * 4)
    # With equal measurement variance the profile has the exact moment solution.
    assert_allclose([mean, variance], [observations.mean(), observations.var() - 0.5], rtol=0, atol=1e-10)
    assert moments([0.25, 0.25, 0.25], [1, 1, 1]) == (0.25, 0.0)  # exact binary point mass
    assert moments([100, 200, 0, 0], [1, 1, np.inf, np.nan]) == (0.25, 0.0)  # supplied fallback


@pytest.mark.method_unit("ec20")
def test_joint_read_model_recovers_heterozygote_overdispersion_and_improves_the_objective():
    hist, depth, alt = _histogram(concentration=16.0)
    config = ReadModelParameters()
    pooled = fit.fit_pooled_samples(hist, depth, alt, fit.fit_shared(hist, depth, alt, config))
    joint = fit.fit_joint(hist, depth, alt, pooled, config)
    mean, variance = pooled.details.hyper_mean, pooled.details.hyper_variance
    initial = np.r_[pooled.local().ravel(), np.log(config.initial_heterozygote_concentration)]
    final = np.r_[joint.local().ravel(), joint.log_concentration]
    initial_value, _ = fit.joint_objective(initial, hist, depth, alt, mean, variance)
    final_value, _ = fit.joint_objective(final, hist, depth, alt, mean, variance)
    assert final_value < initial_value - 0.001
    # Integer histogram rounding and the pooled prior can shift the concentration optimum modestly.
    assert_allclose(np.exp(joint.log_concentration), 16.0, rtol=0, atol=2.0)


@pytest.mark.method_unit("ec22")
def test_calibration_retains_the_fixed_model_for_disabled_or_empty_folds():
    positions = np.arange(1, 15, dtype=np.int64)
    counts = np.full((3, len(positions), 2), 2, dtype=np.int32)
    config = ReadModelParameters(fold_window_bp=20)
    model, result = calibration.calibrate(counts, positions, replace(config, enabled=False))
    assert model is None and result.fallback_reason == "calibration disabled"
    model, result = calibration.calibrate(counts, positions, config)
    assert model is None and not result.applied
    assert result.fold_observations == (3 * len(positions), 0)
    assert "training and held-out folds" in result.fallback_reason


@pytest.mark.method_unit("ec22")
@pytest.mark.parametrize("failure", ["fit_shared", "fit_pooled_samples", "fit_joint"])
def test_calibration_retains_usable_candidates_when_a_more_complex_fit_fails(monkeypatch, failure):
    rng = np.random.default_rng(312)
    positions, counts, _ = eb.simulate_counts(rng, 6, 1_800, depth=15, error=0.014, balance=0.48)
    config = ReadModelParameters(fold_window_bp=20_000)

    def nonfinite_fit(*args, **kwargs):
        raise RuntimeError("non-finite objective in training fit")

    monkeypatch.setattr(fit, failure, nonfinite_fit)
    model, result = calibration.calibrate(counts, positions, config)
    if failure == "fit_shared":
        assert model is None
        assert result.fallback_reason == "non-finite objective in training fit"
    else:
        assert result.applied and model is result.candidates[result.selected]
        assert result.complex_fit_failure == "non-finite objective in training fit"
        expected = {fit.BINOMIAL, fit.SAMPLE_BINOMIAL} if failure == "fit_joint" else {fit.BINOMIAL}
        assert set(result.candidates) == expected
