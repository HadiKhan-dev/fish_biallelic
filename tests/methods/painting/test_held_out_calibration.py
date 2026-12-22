"""Predicting a held-out window uses only the other evidence in the window."""

from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.painting import observation_fit
from haplotype_reconstruction.science.painting.calibration import divisor_scores, divisor_unit, reference_fold
from tests.methods.painting import _builders as builders


def test_changing_held_out_values_cannot_change_their_predicted_genotype_laws():
    case = builders.simulated_component(620, n_samples=4, n_sites=24, n_founders=2, depth=7.0)
    parameters = builders.config(
        max_bin_morgans=0.01, max_bin_sites=4, reference_window_morgans=0.02, reference_window_max_bp=500_000,
        reference_window_max_sites=8, reference_window_min_sites=1, calibration_folds=2,
        calibration_fold_max_bp=60_000, calibration_fold_min_bp=60_000, calibration_fold_min_sites=1,
        calibration_fold_max_morgans=1.0,
    )
    options = dict(fold=1, folds=2, batch_samples=4, reverse=False, divisor=2.0,
                   emission_builder=builders.builder(case.cohort), copy_mass=builders.COPY_MASS)

    def laws_for(likelihoods):
        data = builders.evidence(likelihoods, case.observed, case.cohort)
        return reference_fold((case.panel,), data, parameters, builders.genetic_map(), 0.01, **options)[:2]

    columns, original = laws_for(case.likelihoods)
    assert len(columns) == 12 and original.shape == (4, 12, 2)
    assert np.all(original >= 0) and np.all(original.sum(axis=2) <= 1 + 1e-7)
    changed = case.likelihoods.copy()
    changed[:, columns] = np.array([0.998, 0.001, 0.001])
    after_columns, after = laws_for(changed)
    assert_array_equal(columns, after_columns)
    assert_allclose(original, after, atol=1e-7)  # float32 law publication


def test_reference_fold_refreshes_team_on_cached_passes_without_changing_predictions():
    case = builders.simulated_component(620, n_samples=7, n_sites=24, n_founders=2, depth=7.0)
    cfg = builders.config(
        max_bin_morgans=0.01, max_bin_sites=4, reference_window_morgans=0.02, reference_window_max_bp=500_000,
        reference_window_max_sites=8, reference_window_min_sites=1, calibration_folds=2,
        calibration_fold_max_bp=60_000, calibration_fold_min_bp=60_000, calibration_fold_min_sites=1,
        calibration_fold_max_morgans=1.0,
    )
    inputs = ((case.panel,), builders.evidence(case.likelihoods, case.observed, case.cohort), cfg, builders.genetic_map())
    options = dict(fold=1, folds=2, reverse=False, divisor=2.0, copy_mass=builders.COPY_MASS)
    sites, laws = reference_fold(
        *inputs, 0.01, batch_samples=1, emission_builder=builders.builder(case.cohort), **options
    )
    widths = []
    build = Mock(wraps=builders.builder(case.cohort))
    actual_sites, actual_laws = reference_fold(
        *inputs, 0.01, batch_samples=7, emission_builder=build, batch_limit=lambda states, bins, n: min(3, n),
        before_batch=widths.append, **options,
    )
    assert widths[:3] == [3, 3, 1]
    assert len(widths) > build.call_count > 0
    assert_array_equal(sites, actual_sites)
    # Allow float32 rounding in the published law when the samples are grouped differently.
    assert_allclose(laws, actual_laws, atol=1e-7)


@pytest.mark.parametrize("fold", [0, 1])
def test_single_divisor_replay_and_shared_fold_score_the_same_observed_cells(fold):
    case = builders.simulated_component(609, n_samples=4, n_sites=16, n_founders=2, depth=6.0)
    parameters = builders.config(
        max_bin_morgans=0.01, max_bin_sites=4, reference_window_morgans=0.02, reference_window_max_bp=500_000,
        reference_window_max_sites=8, reference_window_min_sites=1, calibration_folds=2, divisor_grid=(1.0, 2.0),
    )
    data = builders.evidence(case.likelihoods, case.observed, case.cohort)
    options = dict(batch_samples=4, reverse=False, emission_builder=builders.builder(case.cohort),
                   copy_mass=builders.COPY_MASS)
    inputs = ((case.panel,), data, parameters, builders.genetic_map(), 0.01)
    scores = divisor_scores(*inputs, folds=(fold,), **options)
    assert [(divisor, idx) for divisor, idx, *_ in scores] == [(1.0, fold), (2.0, fold)]
    for divisor, _, predictive, count, path in scores:
        point_predictive, point_count, point_path = divisor_unit(*inputs, fold, divisor, **options)
        assert count == point_count and 0 < count <= 4 * 8
        # Same held-out sums calculated through two ordinary scheduling routes.
        assert_allclose([predictive, path], [point_predictive, point_path], atol=1e-10)


def test_observation_fit_accepts_newton_at_the_fit_tolerance(monkeypatch):
    # One sample with a reference-homozygote retained law and an alternate-homozygote redraw law.
    # Hard genotype observations of all three types give an interior optimum for both rates.
    laws = np.array([[1.0, -2.0, 1.0, 0.0], [0.0, 2.0, -2.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    coefficients = np.repeat(laws, (123, 2, 16), axis=0)
    n_cells = len(coefficients)
    cells = observation_fit.Cells(coefficients, np.array([0, n_cells]), np.arange(n_cells, dtype=np.int32))
    minimize = Mock(wraps=observation_fit.minimize)
    monkeypatch.setattr(observation_fit, "minimize", minimize)

    def legacy_start(cells, start, observed):
        # Reproduce the old strict start gate while keeping fit's convergence classification.
        with monkeypatch.context() as patch:
            patch.setattr(observation_fit, "RATE_SCORE_TOLERANCE", np.nextafter(1e-10, 0.0))
            return observation_fit._fit_start(cells, start, observed)

    reference = observation_fit.fit(cells, 0.01, start_fit=legacy_start)
    assert minimize.call_count == 1
    minimize.reset_mock()

    fitted = observation_fit.fit(cells, 0.01)
    assert minimize.call_count == 0
    start = fitted["starts"][1]
    assert start["lbfgs_message"] == "Projected Newton converged"
    assert start["rate_converged"] is True
    assert 1e-10 < start["projected_score_per_cell"] < observation_fit.RATE_SCORE_TOLERANCE

    # The rates are interior, so a 1e-9 relative tolerance covers solver rounding with no absolute allowance.
    assert_allclose(
        [fitted["epsilon"], *fitted["sample_rates"], fitted["allele_misread"]],
        [reference["epsilon"], *reference["sample_rates"], reference["allele_misread"]],
        rtol=1e-9, atol=0,
    )


def test_observation_fit_searches_when_sample_curvature_is_flat(monkeypatch):
    # The misread rate reaches its strict upper bound, where the retained and redraw laws agree.
    # The sample direction is flat even though the projected score and shared-rate checks pass.
    coefficients = np.array([[0.0, 2 / 3, 0.0, 1 / 3]])
    cells = observation_fit.Cells(coefficients, np.array([0, 1]), np.array([0], dtype=np.int32))
    minimize = Mock(wraps=observation_fit.minimize)
    monkeypatch.setattr(observation_fit, "minimize", minimize)

    observation_fit._fit_start(cells, 0.01, np.array([True]))

    assert minimize.call_count == 1
