"""Predicting a held-out window uses only the other evidence in the window."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.painting.calibration import divisor_scores, divisor_unit, reference_fold
from tests.methods.painting import _builders as builders


def test_changing_held_out_values_cannot_change_their_predicted_genotype_laws():
    case = builders.simulated_component(620, n_samples=4, n_sites=24, n_founders=2, depth=7.0)
    parameters = builders.config(snps_per_bin=4, reference_snps_per_bin=8, calibration_folds=2)
    options = dict(fold=1, folds=2, batch_samples=4, reverse=False, divisor=2.0,
                   emission_builder=builders.builder(case.cohort))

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


@pytest.mark.parametrize("fold", [0, 1])
def test_single_divisor_replay_and_shared_fold_score_the_same_observed_cells(fold):
    case = builders.simulated_component(609, n_samples=4, n_sites=16, n_founders=2, depth=6.0)
    parameters = builders.config(
        snps_per_bin=4, reference_snps_per_bin=8, calibration_folds=2, divisor_grid=(1.0, 2.0),
    )
    data = builders.evidence(case.likelihoods, case.observed, case.cohort)
    options = dict(batch_samples=4, reverse=False, emission_builder=builders.builder(case.cohort))
    inputs = ((case.panel,), data, parameters, builders.genetic_map(), 0.01)
    scores = divisor_scores(*inputs, folds=(fold,), **options)
    assert [(divisor, idx) for divisor, idx, *_ in scores] == [(1.0, fold), (2.0, fold)]
    for divisor, _, predictive, count, path in scores:
        point_predictive, point_count, point_path = divisor_unit(*inputs, fold, divisor, **options)
        assert count == point_count and 0 < count <= 4 * 8
        # Same held-out sums calculated through two ordinary scheduling routes.
        assert_allclose([predictive, path], [point_predictive, point_path], atol=1e-10)
