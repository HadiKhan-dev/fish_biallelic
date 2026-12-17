"""Neutral gains contribute no discordance score. Count the cells that actually entered inference."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.refit import RefitMoveSource
from haplotype_reconstruction.science.refit.refit import start_gain_histogram, class_priors
from haplotype_reconstruction.science.refit.run import refit_chromosome, summary
from haplotype_reconstruction.science.refit.parameters import RefitParameters

pytestmark = pytest.mark.method_unit("fr07", "fr10")


def test_zeros_give_lower_bound_and_leave_opposite_gain_mixture_unchanged():
    size = 8192
    calls = np.zeros((30, size), np.int8)
    labels = np.zeros((2, size), np.int16)
    gl = np.full((2, size, 3), .4)
    gl[..., 1] = .2
    hist = start_gain_histogram(calls, labels, labels, gl, np.ones(labels.shape, bool), np.arange(size))
    fit = class_priors(hist)
    assert fit.cells[1] == size and fit.positive[1] == 0
    np.testing.assert_allclose(fit.coefficient[1], fit.floor, rtol=1e-9, atol=1e-10)
    gl[:, :3000, 0] = .8
    gl[:, 3000:5000, 2] = .8
    hist = start_gain_histogram(calls, labels, labels, gl, np.ones(labels.shape, bool), np.arange(size))
    fit = class_priors(hist)
    without = hist.copy()
    without[:, hist.shape[1] // 2] = 0
    assert fit.positive[1] == 2000
    np.testing.assert_allclose(fit.coefficient[1], class_priors(without).coefficient[1], rtol=1e-9, atol=1e-10)


def test_dropout_is_not_yield_loss():
    from tests.methods.refit.test_inference_alignment import _fixture

    painting, ev, model, _ = _fixture(73, deletion=True, dropout=True)
    fit = refit_chromosome(painting, ev, RefitParameters(), read_model=model)
    component = fit.components[0]
    source = component.move_source
    assert np.count_nonzero(source == RefitMoveSource.ARTEFACT_WITHHELD) >= 5
    result = summary(fit)
    assert result.yield_changed_alleles == np.count_nonzero(
        (source == RefitMoveSource.YIELD_ONLY) | (source == RefitMoveSource.PRIMARY_OVERRIDDEN_BY_YIELD)
    )
    assert result.changed_inference_alleles == np.count_nonzero(
        component.inference != painting.components[0].panel.inference
    )
