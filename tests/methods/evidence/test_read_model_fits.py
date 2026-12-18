"""Known read-count laws for the training and fallback boundaries."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import betabinom, binom, poisson

from haplotype_reconstruction.contracts.evidence import JointFitDetails, PooledFitDetails, SharedFitDetails
from haplotype_reconstruction.contracts.likelihoods import gather_likelihoods
from haplotype_reconstruction.contracts.source import ContigReads
from haplotype_reconstruction.science.evidence.parameters import EvidenceParameters
from haplotype_reconstruction.science.evidence.quality.parameters import (
    SampleQualityParameters,
    SiteQualityParameters,
)
from haplotype_reconstruction.science.evidence.read_model import calibrate as calibration
from haplotype_reconstruction.science.evidence.read_model import fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters
from haplotype_reconstruction.science.evidence.run import prepare_contig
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
    final_value, _ = fit.joint_objective(final, hist, depth, alt, joint.details.hyper_mean, variance)
    assert final_value < initial_value - 0.001
    # Integer histogram rounding and the pooled prior can shift the concentration optimum modestly.
    assert_allclose(np.exp(joint.log_concentration), 16.0, rtol=0, atol=2.0)


@pytest.mark.method_unit("ec20")
def test_joint_read_model_reestimates_shared_error_and_balance_at_low_depth():
    """At low depth a binomial fit can absorb heterozygote dispersion into homozygote error."""
    depth = np.repeat(np.arange(1, 11), np.arange(2, 12))
    alt = np.concatenate([np.arange(d + 1) for d in range(1, 11)])
    error, mean, kappa = 0.01, 0.47, 30.0
    kernels = np.stack((
        binom.pmf(alt, depth, error),
        betabinom.pmf(alt, depth, mean * kappa, (1 - mean) * kappa),
        binom.pmf(alt, depth, 1 - error),
    ))
    law = (np.array([4, 3, 4]) / 11) @ kernels
    counts = np.rint(250_000 * poisson.pmf(depth, 2.5) * law)
    hist = np.asfortranarray(np.tile(counts, (4, 1)))
    config = ReadModelParameters()
    pooled = fit.fit_pooled_samples(hist, depth, alt, fit.fit_shared(hist, depth, alt, config))
    # Identical sample histograms give zero between-sample variance for both effects.
    assert not np.any(pooled.details.hyper_variance)
    assert pooled.error_and_heterozygote()[0].min() > error + 0.002
    joint = fit.fit_joint(hist, depth, alt, pooled, config)
    fitted_error, fitted_mean = joint.error_and_heterozygote()
    # Histogram rounding shifts the attainable joint fit by about 0.00006 in error and 0.53 in kappa.
    assert_allclose(fitted_error, error, rtol=1e-6, atol=0.0002)
    assert_allclose(fitted_mean, mean, rtol=1e-6, atol=0.0002)
    assert_allclose(np.exp(joint.log_concentration), kappa, rtol=0.05, atol=1e-6)
    assert_allclose(joint.details.hyper_mean, joint.local()[0, :2], rtol=1e-8, atol=1e-9)


@pytest.mark.method_unit("ec20")
@pytest.mark.parametrize("variance", [(0.0, 0.0), (0.2, 0.0), (0.0, 0.01), (0.2, 0.01)])
def test_joint_read_model_gradients_include_shared_levels_and_local_shrinkage(variance):
    hist, depth, alt = _histogram(concentration=16.0)
    variance = np.asarray(variance)
    varying = np.flatnonzero(variance > 0)
    mean = np.array([-4.3, -0.08])
    effects = mean[varying, None] + np.linspace(-0.06, 0.08, len(hist))
    vector = np.r_[mean, np.log(18.0), effects.ravel(), np.linspace(-0.4, 0.4, 2 * len(hist))]

    def objective(x):
        return fit._joint_objective_sym(x, hist, depth, alt, variance, varying, float(hist.sum()))

    _, gradient = objective(vector)
    # Centre away from the penalty minimum to exercise the derivative with respect to the mean.
    steps = 1e-5 * np.eye(len(vector))
    numerical = np.array([(objective(vector + h)[0] - objective(vector - h)[0]) / 2e-5 for h in steps])
    # Allow for central-difference cancellation on the scale of the mean log likelihood.
    assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-8)


@pytest.mark.method_unit("ec22")
def test_calibration_retains_the_fixed_model_for_disabled_or_empty_folds():
    positions = np.arange(1, 15, dtype=np.int64)
    counts = np.full((3, len(positions), 2), 2, dtype=np.int32)
    config = ReadModelParameters(fold_window_bp=20)
    model, result = calibration.calibrate(counts, positions, replace(config, enabled=False))
    assert model is None and result.fallback_reason == "calibration disabled"

    # Zero-span contig (all sites at one coordinate) cannot be separated into train and held-out folds.
    zero_span = np.full(len(positions), 10, dtype=np.int64)
    model, result = calibration.calibrate(counts, zero_span, config)
    assert model is None and not result.applied
    assert result.fold_observations == (3 * len(positions), 0)
    assert "training and held-out folds" in result.fallback_reason

    # Multi-window contig where held-out sites carry zero admitted observations also invokes the empty-fold fallback.
    wide_positions = np.arange(1, 61, dtype=np.int64)
    wide_counts = np.zeros((3, len(wide_positions), 2), dtype=np.int32)
    train_sites, _ = calibration._fold_assignment(wide_positions, config)
    wide_counts[:, train_sites, :] = 2
    model, result = calibration.calibrate(wide_counts, wide_positions, config)
    assert model is None and not result.applied
    assert result.fold_observations == (3 * int(train_sites.sum()), 0)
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


# Continuous parameter comparisons use rtol >= 1e-9, atol >= 1e-10 (AGENTS 2.6),
# well above float rounding/involution drift and far below any fitted parameter scale.
_EQ_RTOL = 1e-9
_EQ_ATOL = 1e-10


def _assert_fit_mirrored(orig: fit.ReadModelFit, swapped: fit.ReadModelFit) -> None:
    assert orig.name == swapped.name
    assert orig.success == swapped.success
    assert_allclose(swapped.error_logit, orig.error_logit, rtol=_EQ_RTOL, atol=_EQ_ATOL)
    assert_allclose(swapped.balance_logit, -orig.balance_logit, rtol=_EQ_RTOL, atol=_EQ_ATOL)
    orig_err, orig_het = orig.error_and_heterozygote()
    swap_err, swap_het = swapped.error_and_heterozygote()
    assert_allclose(swap_err, orig_err, rtol=_EQ_RTOL, atol=_EQ_ATOL)
    assert_allclose(swap_het, 1.0 - orig_het, rtol=_EQ_RTOL, atol=_EQ_ATOL)
    if orig.log_concentration is None:
        assert swapped.log_concentration is None
    else:
        assert swapped.log_concentration is not None
        assert_allclose(swapped.log_concentration, orig.log_concentration, rtol=_EQ_RTOL, atol=_EQ_ATOL)
    expected_mixing = np.column_stack((-orig.mixing[:, 0], orig.mixing[:, 1] - orig.mixing[:, 0]))
    assert_allclose(swapped.mixing, expected_mixing, rtol=_EQ_RTOL, atol=_EQ_ATOL)
    if isinstance(orig.details, SharedFitDetails):
        assert isinstance(swapped.details, SharedFitDetails)
        for s_orig, s_swap in zip(orig.details.fit_diagnostics.starts, swapped.details.fit_diagnostics.starts, strict=True):
            assert s_orig.failure == s_swap.failure
            assert s_orig.polish_converged == s_swap.polish_converged
            assert s_orig.polish_iterations == s_swap.polish_iterations
            if s_orig.vector is not None:
                v_orig = np.asarray(s_orig.vector, float)
                v_swap = np.asarray(s_swap.vector, float)
                assert_allclose(v_swap[0], v_orig[0], rtol=_EQ_RTOL, atol=_EQ_ATOL)
                assert_allclose(v_swap[1], -v_orig[1], rtol=_EQ_RTOL, atol=_EQ_ATOL)
    elif isinstance(orig.details, PooledFitDetails):
        assert isinstance(swapped.details, PooledFitDetails)
        assert orig.details.sample_fit_failures == swapped.details.sample_fit_failures
        assert orig.details.polish_failures == swapped.details.polish_failures
        assert orig.details.identifiable_sample_effects == swapped.details.identifiable_sample_effects
        assert_allclose(swapped.details.hyper_mean[0], orig.details.hyper_mean[0], rtol=_EQ_RTOL, atol=_EQ_ATOL)
        assert_allclose(swapped.details.hyper_mean[1], -orig.details.hyper_mean[1], rtol=_EQ_RTOL, atol=_EQ_ATOL)
        assert_allclose(swapped.details.hyper_variance, orig.details.hyper_variance, rtol=_EQ_RTOL, atol=_EQ_ATOL)
    elif isinstance(orig.details, JointFitDetails):
        assert isinstance(swapped.details, JointFitDetails)
        assert orig.details.polish_steps == swapped.details.polish_steps
        assert orig.details.polish_converged == swapped.details.polish_converged
        assert_allclose(swapped.details.hyper_mean[0], orig.details.hyper_mean[0], rtol=_EQ_RTOL, atol=_EQ_ATOL)
        assert_allclose(swapped.details.hyper_mean[1], -orig.details.hyper_mean[1], rtol=_EQ_RTOL, atol=_EQ_ATOL)
        assert_allclose(swapped.details.hyper_variance, orig.details.hyper_variance, rtol=_EQ_RTOL, atol=_EQ_ATOL)


@pytest.mark.method_unit("ec17", "ec18", "ec19", "ec20", "ec21")
def test_calibration_and_prepare_contig_mirror_under_ref_alt_swap(rng):
    """Calibration fits in the contig's canonical frame and reflects fitted parameters to input coding."""
    n_samples, n_sites = 12, 600
    positions = np.cumsum(rng.integers(100, 1000, size=n_sites)).astype(np.int64)
    freqs = rng.uniform(0.15, 0.85, size=n_sites)
    genotypes = rng.binomial(2, freqs[None, :], size=(n_samples, n_sites)).astype(np.int8)
    total = rng.poisson(10.0, size=(n_samples, n_sites))
    sample_error = np.linspace(0.005, 0.03, n_samples)[:, None]
    sample_balance = np.linspace(0.41, 0.47, n_samples)[:, None]
    p_alt = np.where(genotypes == 0, sample_error, np.where(genotypes == 2, 1.0 - sample_error, sample_balance))
    # Overdisperse heterozygotes via a latent Beta draw so sample_joint improves on sample_binomial.
    het = genotypes == 1
    if het.any():
        kappa = 15.0
        het_p = rng.beta(sample_balance * kappa, (1.0 - sample_balance) * kappa, size=(n_samples, n_sites))
        p_alt = np.where(het, het_p, p_alt)
    alt_reads = rng.binomial(total, p_alt)
    counts = np.stack((total - alt_reads, alt_reads), axis=2).astype(np.int32)
    swapped_counts = np.ascontiguousarray(counts[..., ::-1])

    rm_config = ReadModelParameters(fold_window_bp=20_000)
    model_orig, dec_orig = calibration.calibrate(counts, positions, rm_config, search_alleles_reversed=False)
    model_swap, dec_swap = calibration.calibrate(swapped_counts, positions, rm_config, search_alleles_reversed=True)
    assert model_orig is not None and model_swap is not None
    assert dec_orig.applied and dec_swap.applied
    assert dec_orig.selected == dec_swap.selected == fit.SAMPLE_JOINT
    assert dec_orig.fold_observations == dec_swap.fold_observations
    assert dec_orig.observations_used == dec_swap.observations_used
    assert set(dec_orig.candidates) == set(dec_swap.candidates) == {
        fit.BINOMIAL, fit.SAMPLE_BINOMIAL, fit.SAMPLE_JOINT,
    }
    for name in dec_orig.candidates:
        _assert_fit_mirrored(dec_orig.candidates[name], dec_swap.candidates[name])
    _, _, depth, alt, _, _ = calibration.histograms(counts, positions, rm_config)
    for name in dec_orig.candidates:
        ll_orig = fit.log_predictive(dec_orig.candidates[name], depth, alt)
        ll_swap = fit.log_predictive(dec_swap.candidates[name], depth, depth - alt)
        assert_allclose(ll_swap, ll_orig, rtol=_EQ_RTOL, atol=_EQ_ATOL)

    sample_ids = tuple(f"s{i:02d}" for i in range(n_samples))
    ev_config = EvidenceParameters(
        read_model=rm_config,
        site_quality=SiteQualityParameters(enabled=False),
        sample_quality=SampleQualityParameters(enabled=False),
    )
    prep_orig = prepare_contig(ContigReads("c1", sample_ids, positions, counts), ev_config, search_alleles_reversed=False)
    prep_swap = prepare_contig(
        ContigReads("c1", sample_ids, positions, swapped_counts), ev_config, search_alleles_reversed=True
    )
    assert prep_orig.decisions.read_model.selected == prep_swap.decisions.read_model.selected
    gl_orig = gather_likelihoods(prep_orig.evidence.likelihoods, slice(None))
    gl_swap = gather_likelihoods(prep_swap.evidence.likelihoods, slice(None))
    assert_allclose(gl_swap, gl_orig[..., ::-1], rtol=_EQ_RTOL, atol=_EQ_ATOL)
    assert_allclose(prep_swap.evidence.cohort_frequencies, prep_orig.evidence.cohort_frequencies[..., ::-1],
                    rtol=_EQ_RTOL, atol=_EQ_ATOL)
    # Leave-one-out frequencies are stored in float32.
    assert_allclose(prep_swap.evidence.loo_frequencies, prep_orig.evidence.loo_frequencies[..., ::-1],
                    rtol=1e-5, atol=1e-6)


@pytest.mark.method_unit("ec19", "ec20")
def test_boundary_polish_and_indefinite_hessian_remain_equivariant():
    """A sample lacking hom-ALT sits on the mixing bound with weak curvature: raw coding flips polish_failures,
    while canonical-frame calibration keeps identifiability, polish outcomes and mirrored fits exact."""
    rng = np.random.default_rng(1)
    positions, counts, _ = eb.simulate_counts(rng, n_samples=8, n_sites=300, depth=6.0, error=0.01, balance=0.45)
    g0 = rng.binomial(2, 0.15, size=300)
    g0[g0 == 2] = 1
    d0 = rng.poisson(4.0, size=300)
    a0 = rng.binomial(d0, np.choose(g0, (0.005, 0.45, 0.995)))
    counts[0, :, 1] = a0
    counts[0, :, 0] = d0 - a0
    swapped = np.ascontiguousarray(counts[..., ::-1])
    config = ReadModelParameters(fold_window_bp=10_000)

    _, dec_orig = calibration.calibrate(counts, positions, config, search_alleles_reversed=False)
    _, dec_raw_swap = calibration.calibrate(swapped, positions, config, search_alleles_reversed=False)
    _, dec_canon_swap = calibration.calibrate(swapped, positions, config, search_alleles_reversed=True)

    # 4.45 symmetric (u_het, u_skew) mixture parameterization + M-B07 profile-Hessian gate:
    # boundary samples lacking hom-ALT or hom-REF now polish cleanly and stay identifiable in
    # either raw coding (eliminating the 4.44 p2-referenced box asymmetry).
    raw_orig_pooled = dec_orig.candidates[fit.SAMPLE_BINOMIAL].details
    raw_swap_pooled = dec_raw_swap.candidates[fit.SAMPLE_BINOMIAL].details
    assert raw_orig_pooled.polish_failures == raw_swap_pooled.polish_failures == 0
    assert raw_orig_pooled.identifiable_sample_effects == (counts.shape[0], counts.shape[0])
    assert raw_swap_pooled.identifiable_sample_effects == (counts.shape[0], counts.shape[0])
    assert_allclose(raw_swap_pooled.hyper_mean, raw_orig_pooled.hyper_mean * [1.0, -1.0], rtol=_EQ_RTOL, atol=1e-6)
    assert_allclose(raw_swap_pooled.hyper_variance, raw_orig_pooled.hyper_variance, rtol=_EQ_RTOL, atol=1e-6)

    assert dec_orig.selected == dec_canon_swap.selected
    for name in dec_orig.candidates:
        _assert_fit_mirrored(dec_orig.candidates[name], dec_canon_swap.candidates[name])

    # Boundary-mixing reflection preserves predictive likelihoods without clipping m1 - m0.
    boundary = fit.ReadModelFit(
        name=fit.SAMPLE_BINOMIAL,
        error_logit=np.array([-4.5]),
        balance_logit=np.array([-0.2]),
        log_concentration=None,
        mixing=np.array([[-25.0, 25.0]]),
        success=True,
        details=PooledFitDetails(
            sample_fit_failures=0, polish_failures=0,
            hyper_mean=np.array([-4.5, -0.2]), hyper_variance=np.array([0.1, 0.1]),
            identifiable_sample_effects=(1, 1), approximation="diagonal Laplace empirical Bayes",
        ),
    )
    reflected = fit.reflect_fit(boundary)
    assert_allclose(reflected.mixing, [[25.0, 50.0]], rtol=_EQ_RTOL, atol=_EQ_ATOL)
    depth = np.array([10, 10, 10], np.int64)
    alt = np.array([0, 5, 10], np.int64)
    assert_allclose(fit.log_predictive(reflected, depth, depth - alt), fit.log_predictive(boundary, depth, alt),
                    rtol=_EQ_RTOL, atol=_EQ_ATOL)
    roundtrip = fit.reflect_fit(reflected)
    assert_allclose(roundtrip.balance_logit, boundary.balance_logit, rtol=_EQ_RTOL, atol=_EQ_ATOL)
    assert_allclose(roundtrip.mixing, boundary.mixing, rtol=_EQ_RTOL, atol=_EQ_ATOL)


@pytest.mark.method_unit("ec17", "ec18")
def test_shared_stationarity_error_diagnostics_mirror_under_ref_alt_swap(monkeypatch):
    positions = np.arange(1, 21, dtype=np.int64) * 10_000
    counts = np.full((3, len(positions), 2), 4, dtype=np.int32)
    config = ReadModelParameters(fold_window_bp=10_000)
    raw = dict(
        reason="shared_endpoints_unresolved",
        starts=[
            dict(
                initial=(0.01, 0.35),
                em_vector=[-4.6, -0.3, -1.0, 0.5],
                vector=[-4.5, -0.25, -1.2, 0.4],
                polish_converged=True,
                polish_iterations=2,
            )
        ],
        pairwise_distances=[],
        successful_start_indices=(0,),
        best_successful_start=0,
        likelihood_tie_nats=1.0,
    )
    monkeypatch.setattr(fit, "fit_shared", lambda *args, **kwargs: (_ for _ in ()).throw(fit.SharedStationarityError("unresolved", raw)))
    model, decision = calibration.calibrate(counts, positions, config, search_alleles_reversed=True)
    assert model is None and not decision.applied
    assert decision.shared_fit_warning == "shared_endpoints_unresolved"
    start = decision.shared_fit_diagnostics.starts[0]
    assert_allclose(start.initial, (0.01, 0.65), rtol=_EQ_RTOL, atol=_EQ_ATOL)
    assert_allclose(start.em_vector, (-4.6, 0.3, 1.0, 1.5), rtol=_EQ_RTOL, atol=_EQ_ATOL)
    assert_allclose(start.vector, (-4.5, 0.25, 1.2, 1.6), rtol=_EQ_RTOL, atol=_EQ_ATOL)
