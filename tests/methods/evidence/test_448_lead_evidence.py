"""Read-support, mixture-stopping and inherited-event regressions."""
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.science.evidence.quality import sample_quality as sq, site_quality
from haplotype_reconstruction.science.evidence.read_model import fit
from haplotype_reconstruction.science.evidence.read_model.parameters import ReadModelParameters


@pytest.mark.parametrize("het", [True, False])
def test_boundary_has_exact_genotype_support(het):
    depth = np.array([48, 48], np.int64)
    alt = np.array([0, 48], np.int64)
    hist = np.ones((1, 2))
    solve = fit._fit_pure_het_shared if het else fit._fit_pure_hom_shared
    score, _, params = solve(hist, depth, alt, ReadModelParameters(fixed_error=0.02))
    model = fit._boundary_read_model_fit(
        score, params, "boundary", n=1, undo=np.array([0]), candidates=[], failed=[], start_records=[]
    )
    e, q = model.error_and_heterozygote()
    # Symmetric histogram. Binomial coefficients for the two extremes are one.
    likelihood = 0.5**48 if het else (e[0]**48 + (1 - e[0])**48) / 2
    assert np.all(np.isfinite(model.mixing))
    np.testing.assert_allclose(q, 0.5, rtol=1e-9, atol=1e-9)
    # Allow prefix accumulation versus direct powers, far below the 10-nat selection budget.
    np.testing.assert_allclose(score, 2 * np.log(likelihood), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(fit.log_predictive(model, depth, alt), np.log(likelihood), rtol=1e-9, atol=1e-9)


def test_start_indices_follow_failed_attempt():
    diag = fit._shared_diagnostics(dict(
        starts=[dict(initial=[0], failure="failed"), dict(initial=[1]), dict(initial=[2])],
        successful_start_indices=[1, 2], best_successful_start=0,
        pairwise_distances=[dict(first=1, second=0, shared=0.1, nuisance=0.2)],
    ))
    assert diag.best_successful_start == 1
    distance, = diag.pairwise_distances
    assert (distance.first, distance.second) == (2, 1)


def test_inherited_minimum_counts_whole_groups_in_either_direction():
    positions = np.array([0, 100, 200, 201, 202, 203, 204, 205, 206]) + 1
    m = len(positions)
    k, d = np.full(m, 10), np.full(m, 20)
    config = SimpleNamespace(segment_minimum_events=3, segment_gap_bp=500)
    for pos in (positions, 300 - positions[::-1]):
        cells = (k, d, np.full(m, 0.5), pos, np.zeros(m, int), np.ones(m, int), k, d)
        segment, = sq._segments(2, cells, np.array([False, False]), config, 20)
        assert segment.events == 3  # whole integer count by construction


def test_error_mixture_checks_last_posterior_change(monkeypatch):
    saved = []
    original = site_quality._posterior_clean

    def track(*args):
        posterior = original(*args)
        saved.append(posterior)
        return posterior

    monkeypatch.setattr(site_quality, "_posterior_clean", track)
    rng = np.random.default_rng(448)
    w = rng.poisson(np.repeat([0.5, 4.0, 15.0], [200, 60, 30])).astype(float)
    details, _ = site_quality._error_mixture(w, np.full(len(w), 0.2), np.full(len(w), 50.0))
    assert len(saved) == details["iterations"] + 1
    assert np.max(np.abs(saved[-1] - saved[-2])) < site_quality.ERROR_MIXTURE_RELATIVE_STOP
