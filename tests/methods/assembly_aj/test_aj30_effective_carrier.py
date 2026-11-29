"""AJ30: effective-carrier criterion and founder cost (the shared count rule).

The rule compares a larger and a smaller panel through per-sample score differences d: n_eff is the participation
ratio of the positive part, m = sum d / c - n_eff / (2S), the leave-one-sample-out margin m' removes the first
largest d (S unchanged), and a vector passes iff m > 0 and m' > 0 (strict). decide() keeps the larger panel only
when both the total gain and its sequence part pass. Expected values here are computed from those formulas.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.parameters import (
    REFERENCE_SITES,
    TOP_SAMPLES,
    CountRuleParameters,
)

pytestmark = pytest.mark.method_unit("aj30")

# Continuous margins are sums of a few dozen doubles: 1e-12 relative is far above last-bit drift and far below any
# margin a decision depends on (decision fixtures below sit at least 0.05 c away from zero).
RTOL = 1e-9
CONFIG = CountRuleParameters(bootstrap_resamples=200)


def reference_neff(d):
    positive = np.maximum(np.asarray(d, float), 0.0)
    total = positive.sum()
    return 0.0 if total == 0.0 else total**2 / (positive**2).sum()


def reference_margin(d, cost, samples):
    return float(np.sum(d)) / cost - reference_neff(d) / (2.0 * samples)


def reference_passes(d, cost):
    d = np.asarray(d, float)
    samples = len(d)
    top = int(np.argmax(d))  # first maximum
    rest = np.delete(d, top)
    return reference_margin(d, cost, samples) > 0 and reference_margin(rest, cost, samples) > 0


@pytest.mark.parametrize("sites, samples, scale", [((200, 200), 10, 1.0), ((50, 150, 400), 37, 0.5), ((7,), 1, 2.5)])
def test_founder_cost_closed_form(sites, samples, scale):
    expected = scale * (np.mean(sites) / REFERENCE_SITES) * samples * len(sites)
    assert_allclose(criterion.founder_cost(sites, samples, scale), expected, rtol=RTOL)


def test_per_carrier_charge_does_not_depend_on_sample_count():
    charges = [criterion.founder_cost([120, 80], s, 0.5) / (2.0 * s) for s in (3, 30, 300)]
    assert_allclose(charges, charges[0], rtol=RTOL)


@pytest.mark.parametrize("seed", range(6))
def test_effective_carriers_is_the_participation_ratio_of_positive_parts(seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(0.0, 3.0, size=25)
    assert_allclose(criterion.effective_carriers(d), reference_neff(d), rtol=RTOL)
    # Symmetric under relabelling samples; invariant to positive rescaling; negative parts do not count.
    assert_allclose(criterion.effective_carriers(rng.permutation(d)), reference_neff(d), rtol=RTOL)
    assert_allclose(criterion.effective_carriers(7.5 * d), reference_neff(d), rtol=RTOL)
    assert_allclose(criterion.effective_carriers(np.where(d > 0, d, -100.0)), reference_neff(d), rtol=RTOL)


def test_effective_carrier_limits():
    assert criterion.effective_carriers(np.full(9, 2.0)) == 9.0  # equal positive differences: exactly S (integer)
    assert criterion.effective_carriers([5.0, 0.0, -1.0]) == 1.0  # one carrier
    assert criterion.effective_carriers([-1.0, 0.0, -3.0]) == 0.0  # no positive difference


def test_margin_equals_bic_when_every_sample_carries_equally():
    # n_eff = S makes m = L - 1/2 (the BIC margin), whatever S.
    for samples in (2, 11, 50):
        d = np.full(samples, 0.3)
        cost = 1.7
        assert_allclose(criterion.margin(d, cost, samples), d.sum() / cost - 0.5, rtol=RTOL)


@pytest.mark.parametrize("seed", range(8))
def test_margin_and_passes_agree_with_reference(seed):
    rng = np.random.default_rng(100 + seed)
    samples = int(rng.integers(3, 40))
    d = rng.normal(0.4, 1.0, size=samples) * rng.integers(0, 2, size=samples)
    cost = float(rng.uniform(0.5, 5.0))
    assert_allclose(criterion.margin(d, cost, samples), reference_margin(d, cost, samples), rtol=RTOL, atol=1e-10)
    assert criterion.passes(d, cost, samples) == reference_passes(d, cost)


def test_zero_margins_do_not_pass():
    # c = 4, d = (1, 1): m = 2/4 - 2/4 = 0 and m' = 1/4 - 1/4 = 0 exactly (binary fractions): equality is not support.
    assert criterion.margin([1.0, 1.0], 4.0, 2) == 0.0
    assert not criterion.passes([1.0, 1.0], 4.0, 2)
    assert criterion.passes([1.25, 1.25], 4.0, 2)


def test_one_large_carrier_cannot_replace_independent_support():
    # One sample with a huge gain: m > 0 but its removal leaves nothing (m' < 0), so the vector fails.
    samples, cost = 20, 2.0
    d = np.zeros(samples)
    d[7] = 1000.0
    assert criterion.margin(d, cost, samples) > 100.0
    assert not criterion.passes(d, cost, samples)
    # The same total spread over many carriers passes.
    assert criterion.passes(np.full(samples, 50.0), cost, samples)


def test_leave_one_out_removes_the_first_maximum():
    d = np.array([0.5, 3.0, -1.0, 3.0, 2.0])
    decision = criterion.decide(d, np.zeros(5), np.zeros(5), 1.0, kind="addition", config=CONFIG, seed_key="k")
    assert decision.total.loso_sample == 1  # tied maxima at 1 and 3: the first in input order
    assert_allclose(decision.total.loso_margin, reference_margin(np.delete(d, 1), 1.0, 5), rtol=RTOL)
    assert decision.total.positive_samples == 4
    assert decision.total.top_samples == (1, 3, 4, 0, 2)[:TOP_SAMPLES]


def test_total_and_sequence_are_separate_requirements():
    samples, cost = 12, 1.0
    larger = np.full(samples, 1.0)
    smaller = np.zeros(samples)  # total gain d = 1 per sample: passes
    shadow_far = np.zeros(samples)  # sequence q = d: passes
    shadow_near = np.full(samples, 0.99)  # sequence q = 0.01 per sample: m_q = 0.12 - 0.5 < 0
    kept = criterion.decide(larger, smaller, shadow_far, cost, kind="deletion", config=CONFIG, seed_key=1)
    rejected = criterion.decide(larger, smaller, shadow_near, cost, kind="deletion", config=CONFIG, seed_key=1)
    assert kept.total.passes and kept.sequence.passes and kept.accept_larger
    assert rejected.total.passes and not rejected.sequence.passes and not rejected.accept_larger
    assert_allclose(rejected.margin, min(rejected.total.margin, rejected.sequence.margin), rtol=RTOL)
    assert_allclose(rejected.sequence.margin, 12 * 0.01 / cost - 0.5, rtol=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_point_decision_is_symmetric_under_sample_relabelling(seed):
    rng = np.random.default_rng(200 + seed)
    samples = 30
    larger = rng.normal(0, 1, samples)
    smaller = larger - rng.normal(0.3, 0.6, samples)
    shadow = larger - rng.normal(0.2, 0.6, samples)
    order = rng.permutation(samples)
    a = criterion.decide(larger, smaller, shadow, 2.0, kind="addition", config=CONFIG, seed_key=seed)
    b = criterion.decide(larger[order], smaller[order], shadow[order], 2.0, kind="addition", config=CONFIG, seed_key=seed)
    assert a.accept_larger == b.accept_larger
    assert_allclose([a.margin, a.total.n_eff, a.sequence.n_eff], [b.margin, b.total.n_eff, b.sequence.n_eff], rtol=1e-10)
    assert order[b.total.loso_sample] == a.total.loso_sample


def test_decision_record_reports_the_rule():
    decision = criterion.decide(np.ones(4), np.zeros(4), np.zeros(4), 3.0, kind="addition", config=CONFIG, seed_key=0)
    record = decision.record()
    assert record["criterion"] == "effective_carrier+sequence"
    assert record["kind"] == "addition" and record["samples"] == 4
    assert_allclose(record["threshold_per_carrier"], 3.0 / 8.0, rtol=RTOL)
