"""PR08: copying-model estimator (fixed MAP-EM updates of the reset rate r, the panel-error chain's share and rate per
bp, and per-component BACKGROUND destination mass w; M-step searches; log-grid rounding; batches)."""

import math

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.painting import fidelity
from haplotype_reconstruction.science.painting.parameters import (
    EM_DECREASE_NATS,
    EM_DECREASE_RELATIVE,
    ERROR_RATE_BOUNDS,
    MASS_BOUNDS,
    RATE_BOUNDS,
    SHARE_BOUNDS,
)
from haplotype_reconstruction.science.painting.transitions import destination_law
from haplotype_reconstruction.science.painting.run import component_model
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr08")

CONFIG = B.config(
    max_bin_morgans=0.005, max_bin_sites=10, reference_window_morgans=0.01, reference_window_max_sites=20,
    reference_window_min_sites=1,
)


def _fit(case, **options):
    return component_model(
        case.panel, case.likelihoods, case.observed, case.evidence_sites, CONFIG, B.genetic_map(),
        robustness_epsilon=0.01, site_correlation=0.1, emission_builder=B.builder(case.cohort), copy_mass=B.COPY_MASS,
        **options,
    )


@pytest.fixture(scope="module")
def case():
    return B.simulated_component(21, n_founders=3, n_samples=8, n_sites=120, depth=3.0, switches=1)


def test_em_log_likelihood_never_falls_and_estimates_sit_on_the_grid(case):
    model = _fit(case, batch_samples=8, final_likelihood=True)
    trajectory = np.asarray(model.trajectory)
    assert len(trajectory) == CONFIG.estimation_iterations  # a fixed number of updates, not a convergence test
    fitted_map = model.fitted_log_likelihood + fidelity._mass_log_prior(model.mass, len(model.destination) - 1)
    values = list(trajectory[:, 3]) + [fitted_map]
    for before, after in zip(values, values[1:]):
        assert after >= before - (EM_DECREASE_RELATIVE * abs(before) + EM_DECREASE_NATS)
    for value, (low, high) in ((model.rate, RATE_BOUNDS), (model.share, SHARE_BOUNDS),
                               (model.error_rate, ERROR_RATE_BOUNDS), (model.mass, MASS_BOUNDS)):
        assert low <= value <= high
    # v4.52.0 D08-11: estimate_chain returns continuous clipped float64 parameters without log-grid snapping.
    np.testing.assert_allclose(model.rate, np.clip(trajectory[-1, 0], *RATE_BOUNDS), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(model.share, np.clip(trajectory[-1, 1], *SHARE_BOUNDS), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(model.error_rate, np.clip(trajectory[-1, 2], *ERROR_RATE_BOUNDS), rtol=1e-9, atol=1e-10)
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
    assert (model.rate, model.share, model.error_rate, model.mass) == (
        reference.rate, reference.share, reference.error_rate, reference.mass
    )
    np.testing.assert_allclose(np.asarray(model.trajectory), np.asarray(reference.trajectory), rtol=1e-9,
                               atol=1e-9)


def test_rate_update_maximises_the_rate_objective(rng):
    morgans = rng.uniform(0.0, 0.05, size=30)
    morgans[[2, 9]] = 0.0
    changes = rng.uniform(0.0, 1.5, size=30)
    background_stays = rng.uniform(0.0, 0.5, size=30)
    tracks, law = 12.0, destination_law(5, B.COPY_MASS)
    found = fidelity.rate_update(changes, background_stays, tracks, morgans, law)
    grid = np.exp(np.linspace(math.log(RATE_BOUNDS[0]), math.log(RATE_BOUNDS[1]), 4001))
    best = max(fidelity.rate_objective(rate, changes, background_stays, tracks, morgans, law) for rate in grid)
    # A golden-section refinement of a fine scan: within 1e-6 nats of a denser scan's maximum.
    assert fidelity.rate_objective(found, changes, background_stays, tracks, morgans, law) >= best - 1e-6
    assert RATE_BOUNDS[0] <= found <= RATE_BOUNDS[1]


def test_rate_update_keeps_a_better_previous_value_and_handles_no_information():
    morgans = np.array([0.01, 0.02, 0.03])
    changes = np.array([0.5, 0.2, 0.9])
    stays = np.array([0.1, 0.1, 0.2])
    law = destination_law(4, B.COPY_MASS)
    found = fidelity.rate_update(changes, stays, 10.0, morgans, law)
    worse = found * 5.0
    assert fidelity.rate_update(changes, stays, 10.0, morgans, law, previous=worse) == pytest.approx(found, rel=1e-6)
    # No expected change over positive edges: the objective falls with r, the lower bound (Sol R3 #7), whatever the
    # previous value. No positive edge or a single label: no information about r, the previous value is kept.
    assert fidelity.rate_update(np.zeros(3), stays, 10.0, morgans, law) == RATE_BOUNDS[0]
    assert fidelity.rate_update(np.zeros(3), stays, 10.0, morgans, law, previous=50.0) == RATE_BOUNDS[0]
    assert (fidelity.rate_objective(RATE_BOUNDS[0], np.zeros(3), stays, 10.0, morgans, law)
            > fidelity.rate_objective(50.0, np.zeros(3), stays, 10.0, morgans, law))
    assert fidelity.rate_update(changes, stays, 10.0, np.zeros(3), law, previous=2.5) == 2.5
    assert fidelity.rate_update(changes, stays, 10.0, morgans, destination_law(1, B.COPY_MASS), previous=3.0) == 3.0


def _complete_counts(rng, share, rate, edge_bp, tracks=4000):
    """Complete-data counts of the panel-error chain: ``tracks`` independent stationary two-state chains over the
    edges (entry share x rate, exit (1 - share) x rate per bp): per edge the run starts, kept faithful, run ends and
    kept error transitions, and the first bin's draws (error, faithful)."""
    z = -np.expm1(-rate * edge_bp)
    state = rng.random(tracks) < share
    ie, if_ = float(state.sum()), float((~state).sum())
    s, kf, e, ke = (np.zeros(len(edge_bp)) for _ in range(4))
    for edge, zz in enumerate(z):
        u = rng.random(tracks)
        start = ~state & (u < share * zz)
        end = state & (u < (1 - share) * zz)
        s[edge], e[edge] = start.sum(), end.sum()
        kf[edge] = (~state & ~start).sum()
        ke[edge] = (state & ~end).sum()
        state = (state & ~end) | start
    return (s, kf, e, ke, ie, if_)


@pytest.mark.parametrize("share, length_bp", [(0.001, 20_000.0), (0.01, 25_000.0), (0.05, 5_000.0)])
def test_fidelity_update_recovers_a_known_share_and_run_length(share, length_bp):
    """The estimator's criterion against truth (AGENTS 2.6): complete-data counts of a known tract process over
    edges of random lengths give back its share and mean run length."""
    rng = np.random.default_rng(int(share * 1e5))
    rate = 1.0 / (length_bp * (1 - share))  # the exit rate (1 - share) x rate is one run per length_bp
    edge_bp = rng.uniform(500.0, 8000.0, size=400)
    counts = _complete_counts(rng, share, rate, edge_bp, tracks=4000 if share > 0.005 else 20000)
    found_share, found_rate = fidelity.fidelity_update(counts, edge_bp, (0.2, 1e-3))
    # sampling error of a few hundred runs: a fifth of the share, a third of the length
    assert abs(math.log(found_share / share)) < 0.2
    assert abs(math.log((1 / ((1 - found_share) * found_rate)) / length_bp)) < 0.35


@pytest.mark.parametrize("seed", [0, 1])
def test_fidelity_update_maximises_its_objective(seed):
    rng = np.random.default_rng(seed)
    edge_bp = rng.uniform(100.0, 5000.0, size=12)
    counts = (rng.uniform(0, 2, 12), rng.uniform(50, 400, 12), rng.uniform(0, 2, 12), rng.uniform(0, 10, 12),
              float(rng.uniform(0, 1)), float(rng.uniform(5, 30)))
    previous = (0.01, 1e-4)
    share, rate = fidelity.fidelity_update(counts, edge_bp, previous)
    assert SHARE_BOUNDS[0] <= share <= SHARE_BOUNDS[1] and ERROR_RATE_BOUNDS[0] <= rate <= ERROR_RATE_BOUNDS[1]
    value = fidelity.fidelity_objective(share, rate, counts, edge_bp)
    assert value >= fidelity.fidelity_objective(*previous, counts, edge_bp)
    grid_s = np.exp(np.linspace(math.log(SHARE_BOUNDS[0]), math.log(SHARE_BOUNDS[1]), 200))
    grid_r = np.exp(np.linspace(math.log(ERROR_RATE_BOUNDS[0]), math.log(ERROR_RATE_BOUNDS[1]), 200))
    best = max(fidelity.fidelity_objective(x, y, counts, edge_bp) for x in grid_s for y in grid_r)
    # Bounded quasi-Newton from two starts: at least as good as a 200 x 200 log grid, up to 1e-6 nats.
    assert value >= best - 1e-6


def test_fidelity_objective_is_the_documented_expression():
    edge_bp = np.array([1000.0, 3000.0])
    s, kf, e, ke = np.array([2.0, 1.0]), np.array([50.0, 40.0]), np.array([1.5, 0.5]), np.array([4.0, 3.0])
    ie, if_ = 0.3, 7.0
    share, rate = 0.04, 2e-4
    z = 1 - np.exp(-rate * edge_bp)
    a, b = share * z, (1 - share) * z
    expected = (np.sum(s * np.log(a) + kf * np.log(1 - a) + e * np.log(b) + ke * np.log(1 - b))
                + ie * math.log(share) + if_ * math.log(1 - share))
    np.testing.assert_allclose(fidelity.fidelity_objective(share, rate, (s, kf, e, ke, ie, if_), edge_bp), expected,
                               rtol=1e-9)
    # every edge's transition keeps the stationary share (a / (a + b) = share); rtol=1e-9 well above ULP drift
    table = fidelity.fidelity_table(edge_bp, share, rate)
    np.testing.assert_allclose(table[:, 0, 1] / (table[:, 0, 1] + table[:, 1, 0]), share, rtol=1e-9, atol=1e-10)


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
                           robustness_epsilon=0.0, site_correlation=0.0, emission_builder=B.builder(cohort),
                           copy_mass=B.COPY_MASS) is None
    # Labels without an error state (an unanchored class and BACKGROUND): the chain is unused and reported at the
    # no-run ends of its ranges (share at its lower bound, rate at its upper bound), up to the log-grid rounding.
    raw = rng.normal(size=(n_samples, 4, 6))
    raw = 0.5 * (raw + raw.reshape(n_samples, 2, 2, 6).swapaxes(1, 2).reshape(raw.shape))  # symmetric pairs
    model = fidelity.estimate_chain(
        lambda: iter([(raw, np.ones(n_samples, bool))]),
        np.zeros(2, dtype=np.int64), np.full(5, 0.01), CONFIG, site_correlation=0.0, edge_bp=np.full(5, 5000.0),
        mass=B.COPY_MASS,
    )
    half_step = CONFIG.estimate_grid / 2 + 1e-12
    assert abs(math.log(model.share) - math.log(SHARE_BOUNDS[0])) <= half_step
    assert abs(math.log(model.error_rate) - math.log(ERROR_RATE_BOUNDS[1])) <= half_step
    assert all(entry == (SHARE_BOUNDS[0], ERROR_RATE_BOUNDS[1]) for entry in
               [(row[1], row[2]) for row in model.trajectory])


def test_fidelity_update_leaves_a_saturated_rate():
    """Sol R3 #5: on a 1 Mb edge at the shared start z rounds to one and the objective is flat in the rate there; the
    update must still reach the low-rate optimum of long, rare error runs."""
    edge_bp = np.array([1e6])
    counts = (np.zeros(1), np.array([9900.0]), np.zeros(1), np.array([100.0]), 100.0, 9900.0)
    start = fidelity.tract_start()
    share, rate = fidelity.fidelity_update(counts, edge_bp, start)
    value = fidelity.fidelity_objective(share, rate, counts, edge_bp)
    assert value >= fidelity.fidelity_objective(0.01, 1e-8, counts, edge_bp) - 1e-6
    assert value > fidelity.fidelity_objective(*start, counts, edge_bp) + 100.0


def test_fidelity_update_analytic_gradient_and_flat_valley_stability():
    """Analytic gradient matches central finite differences and prevents ULP-level count perturbations
    from jumping off the M-step optimum on flat log(error_rate) valleys."""
    rng = np.random.default_rng(2026)
    edge_bp = rng.uniform(500.0, 50_000.0, size=24)
    counts = (
        rng.uniform(0.0, 0.3, 24),
        rng.uniform(80.0, 400.0, 24),
        rng.uniform(0.0, 0.3, 24),
        rng.uniform(0.0, 2.0, 24),
        0.15,
        12.0,
    )
    h = 1e-6
    for share, rate in ((1e-4, 1e-6), (1e-3, 4e-5), (0.05, 1e-3), (0.2, 5e-2)):
        x = np.array([math.log(share), math.log(rate)], dtype=np.float64)
        nval, grad = fidelity._fidelity_neg_value_and_grad(x, counts, edge_bp)
        # Value matches -fidelity_objective well above ULP rounding.
        np.testing.assert_allclose(nval, -fidelity.fidelity_objective(share, rate, counts, edge_bp), rtol=1e-9, atol=1e-10)
        fd = np.empty(2, dtype=np.float64)
        for j in range(2):
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            fd[j] = (
                -fidelity.fidelity_objective(math.exp(xp[0]), math.exp(xp[1]), counts, edge_bp)
                + fidelity.fidelity_objective(math.exp(xm[0]), math.exp(xm[1]), counts, edge_bp)
            ) / (2.0 * h)
        # Central finite-difference accuracy with step 1e-6 on smooth log-likelihood.
        np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-7)

    # Flat-valley stability: 1e-12 relative perturbation of counts (mirroring float64 REF/ALT swap drift)
    # must converge to the same (share, rate) optimum well within 1e-6 relative error (finite-diff L-BFGS-B
    # previously jumped by ~2% across starts on flat valleys).
    flat_edge_bp = np.full(60, 12_000.0, dtype=np.float64)
    flat_counts = (
        np.full(60, 0.08, dtype=np.float64),
        np.full(60, 200.0, dtype=np.float64),
        np.full(60, 0.08, dtype=np.float64),
        np.full(60, 0.16, dtype=np.float64),
        0.10,
        10.0,
    )
    perturbed = tuple(
        arr * (1.0 + 1e-12 * np.cos(np.arange(len(arr), dtype=np.float64))) if isinstance(arr, np.ndarray) else arr * (1.0 + 1e-12)
        for arr in flat_counts
    )
    s0, r0 = fidelity.fidelity_update(flat_counts, flat_edge_bp, fidelity.tract_start())
    s1, r1 = fidelity.fidelity_update(perturbed, flat_edge_bp, fidelity.tract_start())
    # Tight analytic convergence makes 1e-12 count drift perturb the optimum by << 1e-6 relative.
    np.testing.assert_allclose([s0, r0], [s1, r1], rtol=1e-6, atol=1e-12)
