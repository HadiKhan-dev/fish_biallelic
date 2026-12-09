"""AJ34: count-rule bound tests used by founder refinement (deletion_bound_excludes).

Optimistic K-1 scores bound every smaller panel Y per sample: F_s(Y) <= sum_b sigma_s(b, o_b(Y)) + n_s for one
option o_b per block, common to all samples. The bound may skip a deletion round only when it proves, for every
such Y and every shadow, that the point decision keeps the larger panel (strict m > 0, nats) and that the
bootstrap band's lower edge is positive. These tests enumerate every option choice on tiny instances and check the
proof against the exact criterion (count_rule.criterion.decide), with the worst-case scores the bound allows.
"""

import itertools

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.count_rule import criterion
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters

pytestmark = pytest.mark.method_unit("aj34")

CONFIG = CountRuleParameters(bootstrap_resamples=300)
# Code terms of a deletion (C = 1, t = 0.1 nats); CountCost is the criterion's own record, built directly here.
COST = criterion.CountCost(3, 1.0, 0.1)


def instance(seed, gap, samples=6, options=(2, 3, 2)):
    rng = np.random.default_rng(seed)
    starts = np.r_[0, np.cumsum(options)[:-1]].astype(np.int64)
    sigma = rng.normal(0.0, 1.0, size=(sum(options), samples))
    normalisers = rng.normal(0.0, 0.5, size=samples)
    # F_s(X_K): the option choice with the best sample total, plus ``gap`` nats per sample on average.
    per_block_best = np.stack(
        [sigma[s0 : s0 + o][np.argmax(sigma[s0 : s0 + o].sum(axis=1))] for s0, o in zip(starts, options)]
    )
    score = per_block_best.sum(axis=0) + normalisers + gap * rng.uniform(0.5, 1.5, size=samples)
    return score, sigma, starts, normalisers, options


def worst_case_scores(sigma, starts, normalisers, options):
    """F_s(Y) at the bound for every option choice (one per block)."""
    for choice in itertools.product(*(range(o) for o in options)):
        yield sum(sigma[s0 + c] for s0, c in zip(starts, choice)) + normalisers


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("gap", [0.5, 2.0, 6.0])
def test_an_excluding_bound_is_a_proof_for_every_smaller_panel(seed, gap):
    score, sigma, starts, normalisers, options = instance(seed, gap)
    cost = COST
    key = ["refine", seed, "deletion"]
    excluded, band_bound = criterion.deletion_bound_excludes(
        score, sigma, starts, normalisers, cost, tolerance=1e-9, config=CONFIG, seed_key=key
    )
    candidates = list(worst_case_scores(sigma, starts, normalisers, options))
    if not excluded:
        return  # unresolved: the round runs the exact criterion (nothing is claimed)
    assert band_bound is not None and band_bound > 0.0
    for smaller in candidates:
        for shadow in candidates:
            decision = criterion.decide(score, smaller, shadow, cost, kind="deletion", config=CONFIG, seed_key=key)
            assert decision.accept_larger
            # The replicate-wise bound is below the band's lower percentile (0.0 slack is not needed: 1e-9).
            assert decision.band[0] >= band_bound - 1e-9 and not decision.ambiguous


def test_large_gaps_are_excluded_and_negative_gaps_never_are():
    for seed in range(4):
        score, sigma, starts, normalisers, _ = instance(seed, 50.0)
        assert criterion.deletion_bound_excludes(score, sigma, starts, normalisers, COST, tolerance=1e-9,
                                                 config=CONFIG, seed_key=seed)[0]
        score, sigma, starts, normalisers, _ = instance(seed, -0.5)
        assert criterion.deletion_bound_excludes(score, sigma, starts, normalisers, COST, tolerance=1e-9,
                                                 config=CONFIG, seed_key=seed) == (False, None)


def test_point_bound_is_strict():
    # One block with one option, S = 2, C = 1, t = 1/2: sum F - U(1) = 2 = S t + C, so the point bound is 0 exactly.
    sigma = np.zeros((1, 2))
    edge = criterion.CountCost(3, 1.0, 0.5)
    result = criterion.deletion_bound_excludes(np.array([1.0, 1.0]), sigma, np.array([0]), np.zeros(2), edge,
                                               tolerance=0.0, config=CONFIG, seed_key=0)
    assert result == (False, None)


def test_tolerance_must_be_exceeded():
    score, sigma, starts, normalisers, _ = instance(3, 6.0)
    excluded, band_bound = criterion.deletion_bound_excludes(score, sigma, starts, normalisers, COST, tolerance=1e-9,
                                                             config=CONFIG, seed_key=1)
    assert excluded
    # The same instance with a tolerance (in nats) above the proven band margin is not skipped.
    excluded_wide, _ = criterion.deletion_bound_excludes(score, sigma, starts, normalisers, COST,
                                                         tolerance=band_bound * 1.01, config=CONFIG, seed_key=1)
    assert not excluded_wide


@pytest.mark.parametrize("seed", range(3))
def test_block_chunking_does_not_change_the_bound(seed, monkeypatch):
    score, sigma, starts, normalisers, _ = instance(seed, 4.0, samples=9, options=(3, 2, 4, 2, 3))
    whole = criterion.deletion_bound_excludes(score, sigma, starts, normalisers, COST, tolerance=1e-9,
                                              config=CONFIG, seed_key=seed)
    # Chunks of a few entries split every weighted block total into separate passes (memory-only setting).
    monkeypatch.setattr(criterion, "_CHUNK_ENTRIES", 8)
    chunked = criterion.deletion_bound_excludes(score, sigma, starts, normalisers, COST, tolerance=1e-9,
                                                config=CONFIG, seed_key=seed)
    assert whole[0] == chunked[0]
    if whole[1] is not None:
        # Same terms summed block chunk by block chunk: 1e-12 relative covers the reassociation.
        np.testing.assert_allclose(chunked[1], whole[1], rtol=1e-9)
