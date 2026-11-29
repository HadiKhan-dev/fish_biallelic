"""PR08: copying-model estimator (fixed EM updates of rho, a, b; M-step searches; log-grid rounding; batches)."""

import math

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.painting import fidelity
from haplotype_reconstruction.science.painting.parameters import (
    EM_DECREASE_NATS,
    EM_DECREASE_RELATIVE,
    ENTRY_BOUNDS,
    EXIT_BOUNDS,
    RATE_BOUNDS,
)
from haplotype_reconstruction.science.painting.run import component_model
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr08")

CONFIG = B.config(snps_per_bin=10, reference_snps_per_bin=20)


def _fit(case, **options):
    return component_model(
        case.panel, case.likelihoods, case.observed, case.evidence_sites, CONFIG, B.genetic_map(),
        robustness_epsilon=0.01, site_correlation=0.1, emission_builder=B.builder(case.cohort), **options,
    )


@pytest.fixture(scope="module")
def case():
    return B.simulated_component(21, n_founders=3, n_samples=8, n_sites=120, depth=3.0, switches=1)


def test_em_log_likelihood_never_falls_and_estimates_sit_on_the_grid(case):
    model = _fit(case, batch_samples=8, final_likelihood=True)
    trajectory = np.asarray(model.trajectory)
    assert len(trajectory) == CONFIG.estimation_iterations  # a fixed number of updates, not a convergence test
    values = list(trajectory[:, 3]) + [model.fitted_log_likelihood]
    for before, after in zip(values, values[1:]):
        assert after >= before - (EM_DECREASE_RELATIVE * abs(before) + EM_DECREASE_NATS)
    step = CONFIG.estimate_grid
    for value, (low, high) in ((model.rate, RATE_BOUNDS), (model.entry, ENTRY_BOUNDS), (model.exit, EXIT_BOUNDS)):
        assert low <= value <= high
        if low < value < high:
            # Rounded to the named natural-log grid (1e-9 in grid units is rounding, not a grid step).
            assert abs(math.log(value) / step - round(math.log(value) / step)) < 1e-9
    # The last trajectory entry is the unrounded final update; the model rounds it.
    np.testing.assert_allclose(math.log(model.rate), math.log(trajectory[-1, 0]), atol=step / 2 + 1e-12)
    # The final pass's per-bin terms add up to its log-likelihood (bins summed over samples).
    np.testing.assert_allclose(model.fitted_bin_log_likelihood.sum(), model.fitted_log_likelihood,
                               rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(model.fitted_sample_log_likelihood.sum(), model.fitted_log_likelihood,
                               rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("batch_samples, cache", [(1, True), (3, False), (8, False)])
def test_batches_and_cache_do_not_change_the_fit(case, batch_samples, cache):
    reference = _fit(case, batch_samples=8, cache_emissions=True)
    model = _fit(case, batch_samples=batch_samples, cache_emissions=cache)
    # Reductions follow sample order whatever the batches; the rounded estimates are discrete grid points.
    assert (model.rate, model.entry, model.exit) == (reference.rate, reference.entry, reference.exit)
    np.testing.assert_allclose(np.asarray(model.trajectory), np.asarray(reference.trajectory), rtol=1e-9,
                               atol=1e-9)


def test_rate_update_maximises_the_rate_objective(rng):
    morgans = rng.uniform(0.0, 0.05, size=30)
    morgans[[2, 9]] = 0.0
    changes = rng.uniform(0.0, 1.5, size=30)
    tracks, n_labels = 12.0, 5
    found = fidelity.rate_update(changes, tracks, morgans, n_labels)
    grid = np.exp(np.linspace(math.log(RATE_BOUNDS[0]), math.log(RATE_BOUNDS[1]), 4001))
    best = max(fidelity.rate_objective(rate, changes, tracks, morgans, n_labels) for rate in grid)
    # A golden-section refinement of a fine scan: within 1e-6 nats of a denser scan's maximum.
    assert fidelity.rate_objective(found, changes, tracks, morgans, n_labels) >= best - 1e-6
    assert RATE_BOUNDS[0] <= found <= RATE_BOUNDS[1]


def test_rate_update_keeps_a_better_previous_value_and_handles_no_information():
    morgans = np.array([0.01, 0.02, 0.03])
    changes = np.array([0.5, 0.2, 0.9])
    found = fidelity.rate_update(changes, 10.0, morgans, 4)
    worse = found * 5.0
    assert fidelity.rate_update(changes, 10.0, morgans, 4, previous=worse) == pytest.approx(found, rel=1e-6)
    # No expected change, no positive edge or a single label: no information about rho.
    assert fidelity.rate_update(np.zeros(3), 10.0, morgans, 4) == RATE_BOUNDS[0]
    assert fidelity.rate_update(changes, 10.0, np.zeros(3), 4, previous=2.5) == 2.5
    assert fidelity.rate_update(changes, 10.0, morgans, 1, previous=3.0) == 3.0


@pytest.mark.parametrize("counts", [(3.0, 400.0, 2.0, 9.0, 0.5, 30.0), (0.2, 900.0, 0.1, 0.4, 0.01, 20.0)])
def test_fidelity_update_maximises_its_objective(counts):
    previous = (0.01, 0.3)
    a, b = fidelity.fidelity_update(counts, previous)
    assert ENTRY_BOUNDS[0] <= a <= ENTRY_BOUNDS[1] and EXIT_BOUNDS[0] <= b <= EXIT_BOUNDS[1]
    value = fidelity.fidelity_objective(a, b, counts)
    assert value >= fidelity.fidelity_objective(*previous, counts)
    grid_a = np.exp(np.linspace(math.log(ENTRY_BOUNDS[0]), math.log(ENTRY_BOUNDS[1]), 300))
    grid_b = np.exp(np.linspace(math.log(EXIT_BOUNDS[0]), math.log(EXIT_BOUNDS[1]), 300))
    best = max(fidelity.fidelity_objective(x, y, counts) for x in grid_a for y in grid_b)
    # Bounded quasi-Newton from two starts: at least as good as a 300 x 300 log grid, up to 1e-6 nats.
    assert value >= best - 1e-6


def test_fidelity_objective_is_the_documented_expression():
    s, kf, e, ke, ie, if_ = 2.0, 50.0, 1.5, 4.0, 0.3, 7.0
    a, b = 0.04, 0.25
    expected = (s * math.log(a) + kf * math.log(1 - a) + e * math.log(b) + ke * math.log(1 - b)
                + ie * math.log(a / (a + b)) + if_ * math.log(b / (a + b)))
    np.testing.assert_allclose(fidelity.fidelity_objective(a, b, (s, kf, e, ke, ie, if_)), expected, rtol=1e-9)


def test_corrupted_e_step_is_refused():
    fidelity.check_em_log_likelihoods([-1000.0, -999.0, -999.0])
    # A fall within rounding (relative 1e-9 plus 1e-6 nats) is accepted ...
    fidelity.check_em_log_likelihoods([-1.0e6, -1.0e6 - 0.5 * (1e-9 * 1.0e6 + 1e-6)])
    # ... a larger fall, or a non-finite value, means a numerically corrupted E-step.
    with pytest.raises(InvariantError):
        fidelity.check_em_log_likelihoods([-1.0e6, -1.0e6 - 2.0 * (1e-9 * 1.0e6 + 1e-6)])
    with pytest.raises(InvariantError):
        fidelity.check_em_log_likelihoods([-10.0, float("nan")])
    with pytest.raises(InvariantError):
        fidelity.check_em_log_likelihoods([float("-inf")])


def test_component_without_anchored_class_reports_no_error_runs():
    rng = np.random.default_rng(3)
    n_samples, n_sites = 4, 60
    gl, observed = B.likelihoods_from_dosage(rng, rng.integers(0, 3, size=(n_samples, n_sites)), 3.0)
    cohort = B.flat_cohort(n_samples, n_sites)
    no_call = B.make_panel(np.full((2, n_sites), -1, dtype=np.int8), positions=np.arange(1, n_sites + 1) * 10_000)
    # A panel with no call at all has no selected site and no bins: no model.
    assert component_model(no_call, gl, observed, np.arange(n_sites), CONFIG, B.genetic_map(),
                           robustness_epsilon=0.0, site_correlation=0.0, emission_builder=B.builder(cohort)) is None
    # Labels without an error state (an unanchored class and BACKGROUND): a and b are unused and reported at the
    # no-run ends of their ranges (entry at its lower bound, exit at its upper bound), up to the log-grid rounding.
    raw = rng.normal(size=(n_samples, 4, 6))
    raw = 0.5 * (raw + raw.reshape(n_samples, 2, 2, 6).swapaxes(1, 2).reshape(raw.shape))  # symmetric pairs
    model = fidelity.estimate_chain(
        lambda: iter([(raw, np.ones(n_samples, bool))]),
        np.zeros(2, dtype=np.int64), np.full(5, 0.01), CONFIG, site_correlation=0.0,
    )
    half_step = CONFIG.estimate_grid / 2 + 1e-12
    assert abs(math.log(model.entry) - math.log(ENTRY_BOUNDS[0])) <= half_step
    assert abs(math.log(model.exit) - math.log(EXIT_BOUNDS[1])) <= half_step
    assert all(entry == (ENTRY_BOUNDS[0], EXIT_BOUNDS[1]) for entry in
               [(row[1], row[2]) for row in model.trajectory])
