"""PD06 (direction half): robust unit orientation log odds, the unit painting-failure probability, the coin
mixture of a fit (L_eff), the pair-failure direction correction, the optional window cap, the run's own estimate of
rho and eta, and the exactness of leave-one-unit-out and bootstrap reweighting."""

import math
from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import Orientation
from haplotype_reconstruction.science.pedigree import order, orientation
from haplotype_reconstruction.science.pedigree.decision_parameters import DirectionParameters
from haplotype_reconstruction.science.pedigree.order_parameters import OrderParameters
from haplotype_reconstruction.science.pedigree.relationship_parameters import RelationshipParameters

pytestmark = pytest.mark.method_unit("pd06")

REL = RelationshipParameters()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def robust(d, pi):
    """v = log[pi sigmoid(d) + (1 - pi)/2] - log[pi sigmoid(-d) + (1 - pi)/2]."""
    return np.log(pi * sigmoid(d) + (1 - pi) / 2) - np.log(pi * sigmoid(-d) + (1 - pi) / 2)


def test_unit_failure_probability_closed_form():
    lam, mu = REL.failure_region_rate, 1.0 / REL.failure_region_length
    lengths = np.array([0.0, 0.5, 1.0, 2.5])
    expected = 1 - mu / (lam + mu) * np.exp(-lam * lengths)
    np.testing.assert_allclose(orientation.unit_failure(lengths, lam, REL.failure_region_length), expected, rtol=1e-9)
    # the documented 1-Morgan value
    assert round(float(orientation.unit_failure(np.array([1.0]), lam, REL.failure_region_length)[0]), 4) == 0.1817


def _evidence(log_likelihood, *, units=None, reliability=1.0, coin_share=0.0, pair_failure=0.02, callable_bins=None,
              total_bins=None, window=None, window_cap=float("inf")):
    """Junction evidence of three samples with every ordered dyad (row-major) and the given [H, 6] likelihoods."""
    h = log_likelihood.shape[0]
    dyads = np.array([(c, p) for c in range(3) for p in range(3) if c != p])
    total = np.full(h, 100.0) if total_bins is None else total_bins
    callable_ = np.full((h, 3), 180.0) if callable_bins is None else callable_bins
    morgans = np.ones(h) if units is None else units
    failure = orientation.unit_failure(morgans, REL.failure_region_rate, REL.failure_region_length)
    return dyads, orientation.junction_evidence(np.zeros((h, 3)), callable_, total, failure, dyads, log_likelihood,
                                                window=window, window_cap=window_cap, reliability=reliability,
                                                coin_share=coin_share, pair_failure=pair_failure)


def _column(dyads, child, parent):
    return int(np.flatnonzero((dyads[:, 0] == child) & (dyads[:, 1] == parent))[0])


@pytest.mark.parametrize("rho", [1.0, 0.76, 0.5])
def test_unit_log_odds_follow_the_robust_formula(rho):
    rng = np.random.default_rng(65)
    h = 8
    ll = rng.normal(scale=4.0, size=(h, 6))
    morgans = rng.uniform(0.5, 1.5, size=h)
    dyads, ev = _evidence(ll, units=morgans, reliability=rho)
    # the unordered pairs: (larger index, smaller index) in row-major order, log odds of pair_parent -> pair_child
    assert ev.pair_child.tolist() == [1, 2, 2] and ev.pair_parent.tolist() == [0, 0, 1]
    pi = (1 - orientation.unit_failure(morgans, REL.failure_region_rate, REL.failure_region_length)) * rho
    for u, (c, p) in enumerate(zip(ev.pair_child, ev.pair_parent, strict=True)):
        d = ll[:, _column(dyads, c, p)] - ll[:, _column(dyads, p, c)]
        # two logs of sums of order-one terms: 1e-12 is far above rounding
        np.testing.assert_allclose(ev.pair_log_odds[:, u], robust(d, pi), rtol=0, atol=1e-10)
        assert ev.compared[:, u].all()


@pytest.mark.parametrize("rho, cap", [(1.0, 2.30), (0.76, 1.46), (0.5, 0.87)])
def test_one_morgan_unit_caps(rho, cap):
    """A decisive contrast is capped at ln((1 + pi)/(1 - pi)): 2.30 nats at rho = 1, 1.46 at 0.76, 0.87 at 1/2 (the
    run's shared painting-failure process: 0.2 per Morgan, 0.0025 Morgan)."""
    ll = np.zeros((1, 6))
    ll[0, 2] = 1e3  # dyad (1, 0): sample 0 -> sample 1 forward
    dyads, ev = _evidence(ll, reliability=rho)
    eps = orientation.unit_failure(np.array([1.0]), REL.failure_region_rate, REL.failure_region_length)[0]
    pi = (1 - eps) * rho
    np.testing.assert_allclose(ev.pair_log_odds[0, 0], math.log((1 + pi) / (1 - pi)), rtol=1e-9)
    # the documented two-decimal values
    assert abs(float(ev.pair_log_odds[0, 0]) - cap) < 0.01


def test_impossible_or_equal_directions_and_uncallable_units_contribute_nothing():
    ll = np.zeros((4, 6))
    ll[0, :] = -np.inf  # unit 0: both directions impossible
    # unit 1: equal (zeros); unit 2: one direction impossible; unit 3: sample 2 uncallable
    ll[2, 2] = -np.inf
    ll[3, :] = np.arange(6.0)
    callable_bins = np.full((4, 3), 180.0)
    callable_bins[3, 2] = 0.0
    dyads, ev = _evidence(ll, callable_bins=callable_bins)
    assert not ev.compared[0].any() and np.all(ev.pair_log_odds[0] == 0.0)
    assert not ev.compared[1].any() and np.all(ev.pair_log_odds[1] == 0.0)
    # dyad (1, 0) impossible: the reverse (0 -> 1) is favoured at the cap
    assert ev.compared[2, 0] and ev.pair_log_odds[2, 0] < -2.3
    assert ev.compared[3].tolist() == [True, False, False]


def test_fit_sums_unit_log_odds_with_multiplicities_and_is_antisymmetric():
    rng = np.random.default_rng(66)
    ll = rng.normal(scale=3.0, size=(6, 6))
    _, ev = _evidence(ll)
    weights = np.array([2.0, 0.0, 1.0, 3.0, 1.0, 0.0])
    fitted = orientation.fit(ev, weights)
    for u, (c, p) in enumerate(zip(ev.pair_child, ev.pair_parent, strict=True)):
        expected = float(np.sum(weights * ev.pair_log_odds[:, u]))
        np.testing.assert_allclose(fitted.log_odds[c, p], expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(fitted.log_odds[p, c], -expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", range(4))
def test_effective_log_odds_make_the_correction_the_pair_law_ratio(seed):
    """ln 2 + ln((1 - e) sigmoid(L_eff) + e/2) = log[P(D | forward) / P_ref(D)], with
    P(D | forward) = (1 - e - eta) Pf + (e/2)(Pf + Pr) + eta 2^-n and P_ref the mean of the two orientations."""
    rng = np.random.default_rng(670 + seed)
    n = int(rng.integers(1, 12))
    v = rng.normal(scale=2.0, size=n)
    e, eta = float(rng.uniform(0.005, 0.1)), float(rng.uniform(0.01, 0.8))
    big_l = v.sum()
    g = np.sum(np.log(np.cosh(v / 2)))
    l_eff = float(orientation.effective_log_odds(np.array([big_l]), np.array([g]), eta, e)[0])
    pf, pr, coin = np.prod(sigmoid(v)), np.prod(sigmoid(-v)), 2.0 ** -n
    forward = (1 - e - eta) * pf + e / 2 * (pf + pr) + eta * coin
    reverse = (1 - e - eta) * pr + e / 2 * (pf + pr) + eta * coin
    correction = math.log(2) + math.log((1 - e) * sigmoid(l_eff) + e / 2)
    # a dozen products and logs of order-one numbers: 1e-10 nats
    np.testing.assert_allclose(correction, math.log(forward / ((forward + reverse) / 2)), rtol=0, atol=1e-10)


def test_zero_coin_share_returns_the_plain_sum():
    values = np.array([3.0, -1.5, 0.0])
    np.testing.assert_array_equal(orientation.effective_log_odds(values, np.ones(3), 0.0, 0.02), values)


def test_coin_votes_do_not_accumulate_but_informative_votes_do():
    """A symmetric relative's random-sign units leave L_eff near zero however many units, while |L| wanders like
    sqrt(n); an informative pair's L_eff grows with its units."""
    rng = np.random.default_rng(68)
    cap = 2.30
    coin_eff, coin_sum = [], []
    for n in (50, 200, 800):
        v = cap * rng.choice([-1.0, 1.0], size=n)
        big_l, g = v.sum(), np.sum(np.log(np.cosh(v / 2)))
        coin_sum.append(abs(big_l))
        coin_eff.append(abs(float(orientation.effective_log_odds(np.array([big_l]), np.array([g]), 0.2, 0.02)[0])))
    assert max(coin_eff) < 1e-6 < min(coin_sum)
    informative = []
    for n in (2, 5, 10, 20):
        v = np.full(n, cap)
        informative.append(float(orientation.effective_log_odds(np.array([v.sum()]),
                                                                np.array([np.sum(np.log(np.cosh(v / 2)))]), 0.2,
                                                                0.02)[0]))
    assert np.all(np.diff(informative) > 0) and informative[0] > 0


def test_direction_correction_is_bounded_by_the_pair_failure():
    """The family-term correction ln 2 + ln((1 - e) sigmoid(L) + e/2) lies within [ln e, ln(2 - e)], so a
    forward-reverse difference is at most ln((2 - e)/e) = 4.60 nats at e = 0.02; exposure-untestable rows (identity
    -inf) receive no direction term."""
    e = DirectionParameters().pair_failure_probability
    n = 3
    log_odds = np.zeros((n, n))
    log_odds[1, 0], log_odds[0, 1] = 1e3, -1e3  # 0 -> 1 decisively
    fit = Orientation(np.full((n, n), 0.5), log_odds, np.zeros(n), np.ones(n))
    rows = np.array([[0, -1, -1], [0, 1, -1], [0, 2, -1], [1, -1, -1], [1, 0, -1], [1, 2, -1],
                     [2, -1, -1], [2, 0, -1], [2, 1, -1]])
    states = (rows[:, 1] >= 0).astype(np.int8)
    scores = np.zeros(len(rows))
    identity = scores.copy()
    identity[5] = -np.inf  # (child 1, parent 2) untestable
    trace = {}
    order.adjust(scores, identity, rows, states, np.tile([1, 2, 1], (n, 1)), fit, DirectionParameters(),
                 OrderParameters(burn_in_sweeps=1, full_sweeps=5), 1, trace, seed=1, sample_order=np.arange(n))
    direction = trace["direction"]
    np.testing.assert_allclose(direction[4], math.log(2 - e), rtol=1e-9)  # 0 -> 1, the decisive orientation
    np.testing.assert_allclose(direction[1], math.log(e), rtol=1e-9)  # 1 -> 0 against it
    assert direction[4] - direction[1] == pytest.approx(math.log((2 - e) / e), rel=1e-9)
    assert round(math.log((2 - e) / e), 2) == 4.60
    assert direction[5] == 0.0 and direction[0] == 0.0  # untestable and M0 rows: no term
    np.testing.assert_allclose(direction[2], math.log(2) + math.log((1 - e) * 0.5 + e / 2), rtol=1e-9)  # L = 0: 0


def test_structural_prior():
    e = 0.02
    s = np.array([-3.0, 0.0, 2.0, np.nan])
    expected = (1 - e) * sigmoid(s[:3]) + e / 2
    np.testing.assert_allclose(orientation.structural_prior(s, e)[:3], expected, rtol=1e-9)
    assert orientation.structural_prior(s, e)[3] == 0.5


def _reference_direction_model(contrasts, compared, failure, forward):
    """The documented posterior means on midpoint grids (40 x 100), written with explicit loops over pairs."""
    rho_grid = (np.arange(40) + 0.5) / 40
    eta_grid = (np.arange(100) + 0.5) / 100
    keep = compared.any(axis=0)
    log_post = np.zeros((40, 100))
    for i, rho in enumerate(rho_grid):
        for j, eta in enumerate(eta_grid):
            total = 0.0
            for p in np.flatnonzero(keep):
                units = np.flatnonzero(compared[:, p])
                pi = (1 - failure[units]) * rho
                s = sigmoid(contrasts[units, p])
                pf = np.prod(pi * s + (1 - pi) / 2)
                pr = np.prod(pi * (1 - s) + (1 - pi) / 2)
                w = forward[p]
                total += math.log((1 - eta) * (w * pf + (1 - w) * pr) + eta * 2.0 ** -len(units))
            log_post[i, j] = total
    post = np.exp(log_post - log_post.max())
    post /= post.sum()
    return float(post.sum(axis=1) @ rho_grid), float(post.sum(axis=0) @ eta_grid)


def test_direction_model_matches_the_documented_grid_posterior():
    rng = np.random.default_rng(69)
    h, pairs = 6, 7
    contrasts = rng.normal(scale=3.0, size=(h, pairs))
    compared = rng.random((h, pairs)) < 0.8
    compared[:, 3] = False  # a pair without evidence is not a reference pair
    failure = orientation.unit_failure(rng.uniform(0.6, 1.4, h), REL.failure_region_rate, REL.failure_region_length)
    forward = rng.uniform(0.05, 0.95, pairs)
    rho, eta, n_pairs, n_units = orientation.direction_model(contrasts, compared, failure, forward)
    ref_rho, ref_eta = _reference_direction_model(contrasts, compared, failure, forward)
    # 4,000 grid cells of sums of a few logs: 1e-9 is far below the grid resolution
    np.testing.assert_allclose([rho, eta], [ref_rho, ref_eta], rtol=0, atol=1e-9)
    assert n_pairs == pairs - 1 and n_units == int(compared.sum())
    # label free: the pair order does not matter
    perm = rng.permutation(pairs)
    again = orientation.direction_model(contrasts[:, perm], compared[:, perm], failure, forward[perm])
    np.testing.assert_allclose(again[:2], [rho, eta], rtol=0, atol=1e-10)


def test_without_reference_pairs_the_posterior_is_the_prior():
    assert orientation.direction_model(np.zeros((3, 0)), np.zeros((3, 0), bool), np.zeros(3), np.zeros(0)) == (
        0.5, 0.5, 0, 0)
    assert orientation.direction_model(np.ones((3, 2)), np.zeros((3, 2), bool), np.zeros(3), np.ones(2)) == (
        0.5, 0.5, 0, 0)


@pytest.mark.parametrize("n", [3, 8, 20])
def test_clearly_informative_pairs_leave_eta_near_one_over_n_plus_two(n):
    """n pairs of known orientation whose every unit votes right decisively: the coin share's posterior is about
    Beta(1, n + 1), mean 1/(n + 2)."""
    h = 25
    failure = orientation.unit_failure(np.ones(h), REL.failure_region_rate, REL.failure_region_length)
    _, eta, pairs, _ = orientation.direction_model(np.full((h, n), 30.0), np.ones((h, n), bool), failure, np.ones(n))
    assert pairs == n
    # grid resolution 0.01 and the coin term's tiny likelihood: 0.01
    assert abs(eta - 1 / (n + 2)) < 0.01


def test_direction_model_recovers_a_simulated_reliability():
    """Known-orientation pairs whose decisive units come from the transmitting meiosis with rho = 0.7: the estimate
    lies within a few standard errors (about 0.035) of the truth."""
    rng = np.random.default_rng(70)
    h, pairs, rho_true = 12, 60, 0.7
    failure = orientation.unit_failure(np.ones(h), REL.failure_region_rate, REL.failure_region_length)
    pi = (1 - failure)[:, None] * rho_true
    magnitude = 6.0
    right = rng.random((h, pairs)) < pi * sigmoid(magnitude) + (1 - pi) / 2
    contrasts = np.where(right, magnitude, -magnitude)
    rho, eta, _, _ = orientation.direction_model(contrasts, np.ones((h, pairs), bool), failure, np.ones(pairs))
    assert abs(rho - rho_true) < 0.12
    assert eta < 0.1


def test_window_cap_groups_units_by_working_morgans_and_caps_each_window():
    morgans = np.array([0.4, 0.7, 0.5, 1.2, 0.3])
    window = orientation.direction_windows(morgans, 1.0)
    assert window.tolist() == [0, 0, 1, 1, 2]  # unit starts 0, 0.4, 1.1, 1.6, 2.8
    assert orientation.direction_windows(morgans, 0.0) is None  # the cap is off by default
    ll = np.zeros((5, 6))
    ll[:, 2] = 50.0  # every unit decisive for 0 -> 1
    cap = math.log(39.0)
    _, plain = _evidence(ll, units=morgans)
    _, capped = _evidence(ll, units=morgans, window=window, window_cap=cap)
    weights = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    values = plain.pair_log_odds[:, 0] * weights
    expected = sum(min(cap, values[window == w].sum()) for w in range(3))
    np.testing.assert_allclose(orientation.fit(capped, weights).log_odds[1, 0], expected, rtol=1e-9)
    np.testing.assert_allclose(orientation.fit(plain, weights).log_odds[1, 0], values.sum(), rtol=1e-9)


@pytest.mark.parametrize("omitted", [0, 6, 13])
def test_leave_one_unit_out_orientation_equals_the_zero_weight_fit(family_decision, omitted):
    """L and G are unit sums, so the LOBO shortcut (totals minus the unit) equals the refit, coin mixture included."""
    inputs = family_decision.inputs
    assert inputs.junctions.coin_share > 0.0
    weights = np.ones(len(inputs.junctions.total_bins))
    weights[omitted] = 0.0
    full = orientation.fit(inputs.junctions, weights)
    short = orientation.fit_omitting(inputs.junctions, inputs.omission_totals, omitted)
    # totals minus one unit against a direct sum of 13 terms: 1e-9 nats
    np.testing.assert_allclose(short.log_odds, full.log_odds, rtol=0, atol=1e-9)


def test_the_run_estimates_rho_and_eta_from_its_linked_pairs(family_decision):
    """The family's six parent-offspring pairs are the reference pairs (14 units each, every unit decisive the true
    way): rho near one and eta near 1/(6 + 2)."""
    junctions = family_decision.inputs.junctions
    assert junctions.reference_pairs == 6
    assert junctions.reference_units == 6 * 14
    assert junctions.reliability > 0.9
    assert abs(junctions.coin_share - 1 / 8) < 0.01


def test_the_run_estimate_reads_no_sample_name(family_decision, family_parameters):
    renamed = builders.pedigree_scores(parameters=family_parameters, sample_ids=("zeta", "b9", "m", "q2", "a", "k"))
    inputs = builders.fit_inputs(renamed, family_parameters)
    reference = family_decision.inputs.junctions
    assert inputs.junctions.reference_pairs == reference.reference_pairs
    # the structural prior saturates for these pairs; only its Monte Carlo realisation could move the estimate
    np.testing.assert_allclose([inputs.junctions.reliability, inputs.junctions.coin_share],
                               [reference.reliability, reference.coin_share], rtol=0, atol=0.01)


def test_bootstrap_multiplicities_reweight_the_same_unit_values(family_decision):
    """A bootstrap fit is the same unit evidence with multiplicities: drawing a unit twice doubles its share."""
    inputs = family_decision.inputs
    h = len(inputs.junctions.total_bins)
    weights = np.ones(h)
    doubled = weights.copy()
    doubled[3] = 2.0
    plain = replace(inputs.junctions, coin_share=0.0, pair_log_cosh=None)
    a, b = orientation.fit(plain, weights), orientation.fit(plain, doubled)
    u = 0
    c, p = plain.pair_child[u], plain.pair_parent[u]
    np.testing.assert_allclose(b.log_odds[c, p] - a.log_odds[c, p], plain.pair_log_odds[3, u], rtol=0, atol=1e-10)
