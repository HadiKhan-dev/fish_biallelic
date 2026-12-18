"""AJ31: bootstrap ambiguity band (seed key, draws, shadow family, lazy resolution).

The band is the central bootstrap_level percentile interval of min(m_d, m_q) over bootstrap_resamples resamples
of the individuals. The stream is keyed by the decision's JSON content key (SHA-256, first 8 bytes little endian,
NumPy default_rng); one draw matrix is shared by the total and sequence tests and by every shadow of a family.
A call is ambiguous iff the band holds zero strictly inside. The point decision never depends on the band.
"""

import hashlib
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join.count_step import PendingDecision

pytestmark = pytest.mark.method_unit("aj31")

CONFIG = CountRuleParameters(bootstrap_resamples=400, bootstrap_level=0.9)
# Percentiles of float64 margins built from the same draws: 1e-10 absolute (margins are O(1-100) nats) is far above
# summation-order drift and far below any band edge a test depends on.
ATOL = 1e-10
# Code terms of a decision (C, t in nats); CountCost is the criterion's own record, built directly here.
COST = criterion.CountCost(3, 1.5, 0.05)
OTHER = criterion.CountCost(4, 1.0, 0.02)


def reference_seed(key):
    text = json.dumps(key, sort_keys=True, default=str)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def reference_band(larger, smaller, shadow, cost, key, resamples, level):
    samples = len(larger)
    d = larger - smaller
    q = larger - shadow
    order = np.lexsort((q, d, larger))
    index = np.random.default_rng(reference_seed(key)).integers(0, samples, size=(resamples, samples))
    values = []
    for differences, start in ((d[order], cost.start), (q[order], 0.0)):
        draws = differences[index]
        values.append(draws.sum(axis=1) - samples * start - cost.threshold)
    combined = np.minimum(*values)
    tail = (1.0 - level) / 2.0
    return tuple(np.quantile(combined, [tail, 1.0 - tail]))


def scores(seed, samples=40, gain=0.15, sequence=0.1):
    rng = np.random.default_rng(seed)
    larger = rng.normal(0.0, 1.0, samples)
    smaller = larger - rng.normal(gain, 0.5, samples)
    shadow = larger - rng.normal(sequence, 0.5, samples)
    return larger, smaller, shadow


@pytest.mark.parametrize("seed", range(5))
def test_band_follows_the_keyed_stream_and_percentiles(seed):
    larger, smaller, shadow = scores(seed)
    key = ["join_count", "addition", [[0, 1], [1, 2]], seed]
    decision = criterion.decide(larger, smaller, shadow, COST, kind="addition", config=CONFIG, seed_key=key)
    assert decision.seed == reference_seed(key)
    assert_allclose(decision.band, reference_band(larger, smaller, shadow, COST, key, 400, 0.9), atol=ATOL, rtol=0)
    assert decision.ambiguous == (decision.band[0] < 0.0 < decision.band[1])


def test_same_key_gives_the_same_band_and_another_key_another_stream():
    larger, smaller, shadow = scores(11)
    first = criterion.decide(larger, smaller, shadow, OTHER, kind="deletion", config=CONFIG, seed_key=("a", 1))
    again = criterion.decide(larger, smaller, shadow, OTHER, kind="deletion", config=CONFIG, seed_key=("a", 1))
    other = criterion.decide(larger, smaller, shadow, OTHER, kind="deletion", config=CONFIG, seed_key=("a", 2))
    # Identical inputs and stream: the same float operations, equal by construction.
    assert first.band == again.band and first.seed == again.seed
    assert other.seed != first.seed and other.band != first.band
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
