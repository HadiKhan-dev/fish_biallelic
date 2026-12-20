"""AJ31: shared Dirichlet weights, diagnostic keys, shadow families and lazy resolution.

The same sample weights apply to total and sequence. A call is ambiguous iff the band
contains zero strictly inside. The point decision never depends on the band.
"""

import hashlib
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.interval import joint_interval
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join.count_step import PendingDecision

pytestmark = pytest.mark.method_unit("aj31")

CONFIG = CountRuleParameters(bootstrap_level=0.9)
# Percentiles of float64 margins calculated by quadrature: 1e-10 absolute (margins are O(1-100) nats) is far above
# summation-order drift and far below any band edge a test depends on.
ATOL = 1e-10
# Code terms of a decision (C, t in nats); CountCost is the criterion's own record, built directly here.
COST = criterion.CountCost(3, 1.5, 0.05)
OTHER = criterion.CountCost(4, 1.0, 0.02)


def reference_seed(key):
    text = json.dumps(key, sort_keys=True, default=str)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def scores(seed, samples=40, gain=0.15, sequence=0.1):
    rng = np.random.default_rng(seed)
    larger = rng.normal(0.0, 1.0, samples)
    smaller = larger - rng.normal(gain, 0.5, samples)
    shadow = larger - rng.normal(sequence, 0.5, samples)
    return larger, smaller, shadow


@pytest.mark.parametrize("samples", [2, 3, 7, 40, 116])
def test_joint_percentiles_against_simplex_volume(samples):
    # Different carriers support the two margins. P(min(w0,w1) > t) is the remaining
    # simplex volume (1 - 2t/S) ** (S-1). Charges cancel except for the constant offset.
    larger = -np.arange(samples, dtype=np.float64)
    d = np.full(samples, COST.start)
    q = np.zeros(samples)
    d[0] += 3.0
    q[1] = 3.0
    key = ["join_count", "addition", [[0, 1], [1, 2]], samples]
    decision = criterion.decide(larger, larger-d, larger-q, COST, kind="addition", config=CONFIG, seed_key=key)
    tail = (1 - CONFIG.bootstrap_level) * 0.5
    expected = -1.5 * samples * np.expm1(np.log1p(-np.array([tail, 1-tail])) / (samples-1)) - COST.threshold
    assert decision.seed == reference_seed(key)
    raw = joint_interval(d, q, start=COST.start, threshold=COST.threshold, level=CONFIG.bootstrap_level)
    assert_allclose(raw, expected, atol=ATOL, rtol=1e-9)
    # Ordinary resampling can miss the sole carrier completely.
    expected[0] = -COST.threshold
    assert_allclose(decision.band, expected, atol=ATOL, rtol=1e-9)
    assert decision.ambiguous == (expected[0] < 0.0 < expected[1])


def test_opposing_carriers_can_make_a_point_keep_ambiguous():
    larger = np.array([-100.0, -99.0])
    cost = criterion.founder_code([2, 2]).at(2, include_start=False)
    d = np.array([0.48, 1.48]) * cost.threshold
    args = dict(kind="deletion", config=CountRuleParameters(), seed_key="opposed")
    family = criterion.ShadowDecisionFamily(larger, larger-d, cost, **args)
    ordinary = criterion.decide(larger, larger-d, larger-d[::-1], cost, **args)
    # min(U - 0.04, 1.96 - U) is uniform on [-0.04, 0.96] for U uniform on [0, 2].
    raw = joint_interval(d, d[::-1], start=0., threshold=cost.threshold, level=0.95)
    assert_allclose(raw, cost.threshold * np.array([-0.015, 0.935]), atol=ATOL, rtol=1e-9)
    for result in (ordinary, family.decide(larger-d[::-1])):
        assert_allclose(result.band, cost.threshold * np.array([-0.04, 0.935]), atol=ATOL, rtol=1e-9)
        assert result.ambiguous and result.accept_larger


def test_two_different_panel_options_need_a_joint_skip_bound():
    cost = criterion.CountCost(2, 1., 0.)
    # Each marginal lower endpoint is 0.01, but the joint lower endpoint is -0.015.
    gains = np.array([[0.48, 1.48], [1.48, 0.48]])
    skipped, bound = criterion.deletion_bound_excludes(
        np.zeros(2), -gains, np.array([0]), np.zeros(2), cost, tolerance=1e-9,
        config=CountRuleParameters(), seed_key="opposed",
    )
    assert not skipped
    assert bound is None or bound <= 0.


def test_same_key_gives_the_same_band_and_another_key_another_stream():
    larger, smaller, shadow = scores(11)
    first = criterion.decide(larger, smaller, shadow, OTHER, kind="deletion", config=CONFIG, seed_key=("a", 1))
    again = criterion.decide(larger, smaller, shadow, OTHER, kind="deletion", config=CONFIG, seed_key=("a", 1))
    other = criterion.decide(larger, smaller, shadow, OTHER, kind="deletion", config=CONFIG, seed_key=("a", 2))
    # Identical inputs: equal by construction; v4.53.0 D06-25/D06-41 decouples band from seed_key hashes
    # while preserving deterministic seed diagnostic metadata.
    assert first.band == again.band and first.seed == again.seed
    assert other.seed != first.seed
    assert_allclose(other.band, first.band, rtol=1e-9, atol=ATOL)
    # The point decision does not depend on the stream.
    assert (other.accept_larger, other.margin) == (first.accept_larger, first.margin)


def test_ambiguity_is_strict_interior():
    # A clearly supported addition: every resample keeps a positive margin, so the band excludes zero.
    samples = 30
    larger = np.full(samples, 5.0)
    decision = criterion.decide(larger, np.zeros(samples), np.zeros(samples), OTHER, kind="addition", config=CONFIG,
                                seed_key=0)
    assert decision.band[0] > 0.0 and not decision.ambiguous
    # A balanced null gain (+1 in half the samples, -1 in the rest): resampled sums spread over about +-6 nats around
    # zero against a centre of -(C + S t) = -1.8, so the band straddles zero.
    d = np.where(np.arange(40) % 2 == 0, 1.0, -1.0)
    near = criterion.decide(d, np.zeros(40), np.zeros(40), OTHER, kind="addition", config=CONFIG, seed_key=0)
    assert near.band[0] < 0.0 < near.band[1] and near.ambiguous


@pytest.mark.parametrize("seed", range(3))
def test_shadow_family_shares_draws_and_reuses_identical_vectors(seed):
    larger, smaller, _ = scores(20 + seed)
    rng = np.random.default_rng(seed)
    shadows = [larger - rng.normal(0.1, 0.5, len(larger)) for _ in range(3)]
    key = ("join_count", "deletion", seed)
    family = criterion.ShadowDecisionFamily(larger, smaller, COST, kind="deletion", config=CONFIG, seed_key=key)
    for shadow in shadows:
        shared = family.decide(shadow)
        alone = criterion.decide(larger, smaller, shadow, COST, kind="deletion", config=CONFIG, seed_key=key)
        assert shared.accept_larger == alone.accept_larger and shared.seed == alone.seed
        assert_allclose(shared.band, alone.band, atol=ATOL, rtol=0)
        assert_allclose(shared.margin, alone.margin, rtol=1e-9)
    # An identical shadow vector reuses the decision object; a copy with equal values is identical too.
    assert family.decide(shadows[0]) is family.decide(np.array(shadows[0], copy=True))


def test_pending_decision_resolves_to_the_reference_decision_lazily():
    larger, smaller, shadow = scores(5)
    stream = ("span", 2)
    total = criterion._test(larger - smaller, OTHER, True)
    sequence = criterion._test(larger - shadow, OTHER, False)
    pending = PendingDecision(
        "addition",
        bool(total.passes and sequence.passes),
        min(total.margin, sequence.margin),
        total,
        sequence,
        OTHER,
        (larger, smaller, shadow, stream, None),
    )
    reference = criterion.decide(larger, smaller, shadow, OTHER, kind="addition", config=CONFIG,
                                 seed_key=("join_count", "addition", *stream))
    resolved = pending.resolve(CONFIG)
    assert resolved == reference  # same inputs and the same keyed stream: equal by construction
    assert pending.resolve(CONFIG) is resolved  # resolved once; later reads see the same record
    withheld = pending.withheld()
    assert not withheld.accept_larger
    assert withheld.resolve(CONFIG).band == resolved.band  # withholding never changes the band


def test_span_key_ignores_direction_coordinates_and_allele_labels():
    rng = np.random.default_rng(4)
    calls = [rng.integers(-1, 2, size=(k, sites)).astype(np.int8) for k, sites in ((3, 7), (4, 5), (2, 9))]
    key = RowGeometry(calls).stream_key()
    assert RowGeometry([block[:, ::-1] for block in calls[::-1]]).stream_key() == key  # read from the other end
    swapped = [np.where(block < 0, block, 1 - block) for block in calls]
    assert RowGeometry(swapped).stream_key() == key
    assert RowGeometry([block[::-1] for block in calls]).stream_key() == key  # row order follows allele content
    # Another span's layout gives another stream.
    assert RowGeometry(calls[:2]).stream_key() != key
    assert RowGeometry([calls[1], calls[0], calls[2]]).stream_key() != key


@pytest.mark.parametrize("seed", range(3))
def test_mirrored_span_draws_the_same_band(seed):
    larger, smaller, shadow = scores(40 + seed)
    rng = np.random.default_rng(seed)
    calls = [rng.integers(-1, 2, size=(3, 6)).astype(np.int8) for _ in range(4)]
    keys = [RowGeometry(calls).stream_key(), RowGeometry([block[:, ::-1] for block in calls[::-1]]).stream_key()]
    bands = [
        criterion.decide(larger, smaller, shadow, COST, kind="deletion", config=CONFIG,
                         seed_key=[key, 4, 3, "L2", "deletion"]).band
        for key in keys
    ]
    assert bands[0] == bands[1]  # one key, one stream: equal by construction
