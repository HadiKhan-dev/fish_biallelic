"""AJ30: the founder path code (the shared count rule).

The rule compares a larger panel (K founders) and a smaller one (K - 1) through per-sample score differences d. A
founder is a path through the span's prepared rows: its code is sum_b log R_b; the panel is an unordered set
(log K!), K has prior 1 / (K (K + 1)) and each sample's two chromosome copies start independently, uniform over the K
founders (P_start = 1 / K^2). So the larger panel wins iff sum_s (d_s - t_K) > C_K, with t_K = 2 log(K / (K - 1)) when the objective
starts free (``include_start=True``, the join) and t_K = 0 when the objective's normaliser already carries the start
prior (``include_start=False``, founder refinement), and C_K = sum_b log R_b - log(K (K - 1) / (K + 1)); the sequence
part q pays C_K alone; the leave-one-sample-out margin (first largest d removed with its start term) is a diagnostic.
Expected values here come from those definitions.
"""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.parameters import TOP_SAMPLES, CountRuleParameters

pytestmark = pytest.mark.method_unit("aj30")

# Continuous margins are sums of a few dozen doubles and logs: 1e-9 relative is far above last-bit drift and far below
# any margin a decision depends on (decision fixtures below sit at least 0.25 nats away from zero).
RTOL = 1e-9
CONFIG = CountRuleParameters(bootstrap_resamples=200)


def reference_score(per_sample, founders, path_code):
    """The two-part code score of a panel: sum_s [F_s + log P_start(K)] + log P(X | K) + log P(K)."""
    k = founders
    start = -2.0 * math.log(k)
    panel = math.lgamma(k + 1) - k * path_code
    prior = -math.log(k * (k + 1))
    return float(np.sum(per_sample)) + len(per_sample) * start + panel + prior


def reference_margin(d, founders, path_code, start=True):
    k = founders
    threshold = path_code - math.log(k * (k - 1) / (k + 1))
    charge = len(d) * 2.0 * math.log(k / (k - 1)) if start else 0.0
    return float(np.sum(d)) - charge - threshold


@pytest.mark.parametrize("rows", [(6, 6, 6), (1, 4, 9, 2), (30,) * 12])
def test_founder_code_is_the_sum_of_log_row_counts(rows):
    assert_allclose(criterion.founder_code(rows).path, float(np.log(rows).sum()), rtol=RTOL)
    # A block offering at most one row codes nothing.
    assert criterion.founder_code([1, 1, 0]).path == 0.0


@pytest.mark.parametrize("founders", [2, 3, 7, 30])
def test_count_cost_terms(founders):
    cost = criterion.FounderCode(12.5).at(founders)
    assert cost.founders == founders
    assert_allclose(cost.threshold, 12.5 - math.log(founders * (founders - 1) / (founders + 1)), rtol=RTOL)
    # The join's start charge is the ratio of the one start prior both stages use, P_start(K) = 1 / K^2 (refinement
    # carries it as -2 log K per sample inside its scores).
    assert_allclose(cost.start, 2.0 * math.log(founders) - 2.0 * math.log(founders - 1), rtol=RTOL)


@pytest.mark.parametrize("founders", [2, 3, 7, 30])
def test_count_cost_without_start_prior_for_refinement(founders):
    # Refinement passes include_start=False because F_s already carries the start prior via map_normalisers.
    with_start = criterion.FounderCode(12.5).at(founders, include_start=True)
    no_start = criterion.FounderCode(12.5).at(founders, include_start=False)
    assert no_start.founders == founders
    # Exact: threshold depends only on path code and K; start is 0.0 by construction.
    assert no_start.threshold == with_start.threshold
    assert no_start.start == 0.0
    d = np.array([3.0, 4.0, 5.0])
    assert_allclose(criterion.margin(d, no_start, True), float(np.sum(d)) - no_start.threshold, rtol=RTOL)
    assert_allclose(criterion.margin(d, no_start, True), criterion.margin(d, no_start, False), rtol=RTOL)


def test_count_cost_needs_two_founders():
    with pytest.raises(ValueError):
        criterion.FounderCode(3.0).at(1)


@pytest.mark.parametrize("seed", range(6))
def test_margin_is_the_two_part_code_difference(seed):
    # margin(d) = score(X+) - score(X-) for the full code score, at any K up to 30.
    rng = np.random.default_rng(seed)
    samples = int(rng.integers(2, 60))
    founders = int(rng.integers(2, 31))
    path = float(rng.uniform(0.0, 80.0))
    smaller = rng.normal(-50.0, 5.0, samples)
    larger = smaller + rng.normal(1.0, 2.0, samples)
    expected = reference_score(larger, founders, path) - reference_score(smaller, founders - 1, path)
    cost = criterion.FounderCode(path).at(founders)
    assert_allclose(criterion.margin(larger - smaller, cost, True), expected, rtol=RTOL, atol=1e-9)


def test_terms_shrink_with_k_and_stay_finite_to_thirty():
    code = criterion.FounderCode(40.0)
    thresholds = [code.at(k).threshold for k in range(2, 31)]
    starts = [code.at(k).start for k in range(2, 31)]
    assert np.all(np.isfinite(thresholds)) and np.all(np.isfinite(starts))
    assert np.all(np.diff(thresholds) < 0) and np.all(np.diff(starts) < 0) and min(starts) > 0


@pytest.mark.parametrize("seed", range(8))
def test_margin_and_passes_agree_with_reference(seed):
    rng = np.random.default_rng(100 + seed)
    samples = int(rng.integers(3, 40))
    founders = int(rng.integers(2, 12))
    path = float(rng.uniform(0.0, 30.0))
    d = rng.normal(1.5, 2.0, size=samples) * rng.integers(0, 2, size=samples)
    cost = criterion.FounderCode(path).at(founders)
    for start in (True, False):
        expected = reference_margin(d, founders, path, start)
        assert_allclose(criterion.margin(d, cost, start), expected, rtol=RTOL, atol=1e-9)
        assert criterion.passes(d, cost, start) == (expected > 0)


def test_zero_margins_do_not_pass():
    # C = 1, t = 1/2 (binary fractions): d = (1, 1) gives m = 2 - 1 - 1 = 0 exactly: equality is not support.
    cost = criterion.CountCost(3, 1.0, 0.5)
    assert criterion.margin([1.0, 1.0], cost, True) == 0.0
    assert not criterion.passes([1.0, 1.0], cost, True)
    assert criterion.passes([1.25, 1.25], cost, True)
    assert criterion.margin([1.0, 1.0], cost, False) == 1.0  # the sequence part carries no start terms


def test_one_large_carrier_passes_the_point_test_and_is_flagged_ambiguous():
    # One sample with a huge gain pays the code (no sample-count requirement), but its leave-one-sample-out margin is
    # negative and resampling drops that sample in about (1 - 1/20)^20 = 36 % of replicates: the band straddles zero.
    samples = 20
    cost = criterion.FounderCode(10.0).at(4)
    d = np.zeros(samples)
    d[7] = 1000.0
    decision = criterion.decide(d, np.zeros(samples), np.zeros(samples), cost, kind="addition", config=CONFIG,
                                seed_key="one")
    assert decision.accept_larger and decision.total.loso_margin < 0.0
    assert decision.ambiguous and decision.band[0] < 0.0 < decision.band[1]
    # The same total spread over ten carriers is decided without ambiguity.
    many = np.zeros(samples)
    many[:10] = 100.0
    spread = criterion.decide(many, np.zeros(samples), np.zeros(samples), cost, kind="addition", config=CONFIG,
                              seed_key="many")
    assert spread.accept_larger and not spread.ambiguous


def test_a_few_carrier_founder_pays_a_code_that_does_not_grow_with_sites():
    # Six carriers of 30 nats each among 60 samples over nine blocks of six rows: kept whatever the span's site count
    # (the code reads row counts only); a small gain spread over every sample does not pay the start terms.
    code = criterion.founder_code([6] * 9)
    cost = code.at(6)
    carriers = np.zeros(60)
    carriers[:6] = 30.0
    assert criterion.passes(carriers, cost, True) and criterion.passes(carriers, cost, False)
    assert not criterion.passes(np.full(60, 0.3), cost, True)  # 18 nats in all: below C_6 + 60 t_6


def test_leave_one_out_removes_the_first_maximum():
    d = np.array([0.5, 3.0, -1.0, 3.0, 2.0])
    cost = criterion.CountCost(2, 0.25, 0.125)
    decision = criterion.decide(d, np.zeros(5), np.zeros(5), cost, kind="addition", config=CONFIG, seed_key="k")
    assert decision.total.loso_sample == 1  # tied maxima at 1 and 3: the first in input order
    assert_allclose(decision.total.loso_margin, float(np.delete(d, 1).sum()) - 4 * 0.125 - 0.25, rtol=RTOL)
    assert decision.total.positive_samples == 4
    assert decision.total.top_samples == (1, 3, 4, 0, 2)[:TOP_SAMPLES]


def test_total_and_sequence_are_separate_requirements():
    samples = 12
    cost = criterion.CountCost(3, 2.0, 0.25)
    larger = np.full(samples, 1.0)
    smaller = np.zeros(samples)  # total gain d = 1 per sample: m_d = 12 - 3 - 2 = 7
    shadow_far = np.zeros(samples)  # sequence q = d: m_q = 12 - 2 = 10
    shadow_near = np.full(samples, 0.875)  # sequence q = 0.125 per sample: m_q = 1.5 - 2 < 0
    kept = criterion.decide(larger, smaller, shadow_far, cost, kind="deletion", config=CONFIG, seed_key=1)
    rejected = criterion.decide(larger, smaller, shadow_near, cost, kind="deletion", config=CONFIG, seed_key=1)
    assert kept.total.passes and kept.sequence.passes and kept.accept_larger
    assert rejected.total.passes and not rejected.sequence.passes and not rejected.accept_larger
    assert_allclose(rejected.margin, min(rejected.total.margin, rejected.sequence.margin), rtol=RTOL)
    assert_allclose(rejected.sequence.margin, 12 * 0.125 - 2.0, rtol=RTOL)
    # The sequence part carries no start terms (K founders on both sides of q).
    assert_allclose(kept.sequence.margin - kept.total.margin, samples * cost.start, rtol=RTOL)


@pytest.mark.parametrize("seed", range(4))
def test_point_decision_is_symmetric_under_sample_relabelling(seed):
    rng = np.random.default_rng(200 + seed)
    samples = 30
    larger = rng.normal(0, 1, samples)
    smaller = larger - rng.normal(0.8, 0.6, samples)
    shadow = larger - rng.normal(0.6, 0.6, samples)
    order = rng.permutation(samples)
    cost = criterion.FounderCode(4.0).at(5)
    a = criterion.decide(larger, smaller, shadow, cost, kind="addition", config=CONFIG, seed_key=seed)
    b = criterion.decide(
        larger[order], smaller[order], shadow[order], cost, kind="addition", config=CONFIG, seed_key=seed
    )
    assert a.accept_larger == b.accept_larger
    assert_allclose([a.margin, a.total.loso_margin, a.sequence.loso_margin],
                    [b.margin, b.total.loso_margin, b.sequence.loso_margin], rtol=RTOL, atol=1e-9)
    assert order[b.total.loso_sample] == a.total.loso_sample


def test_decision_record_reports_the_rule():
    cost = criterion.FounderCode(3.0).at(4)
    decision = criterion.decide(np.ones(4), np.zeros(4), np.zeros(4), cost, kind="addition", config=CONFIG, seed_key=0)
    record = decision.record()
    assert record["criterion"] == "path_code+sequence"
    assert record["kind"] == "addition" and record["samples"] == 4 and record["founders"] == 4
    assert_allclose([record["threshold"], record["start"]], [cost.threshold, cost.start], rtol=RTOL)
