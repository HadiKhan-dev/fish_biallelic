"""FP08: parents' pairing joint moves at double label changes: eligible unlinked parents with children, the suffix
swap with children re-solved, keep only a strict gain above max(pairing odds, gain quantum), restore rejected moves,
final-state ambiguity, and pairing odds computed from the posterior parameter. Also FP25: the pairing-keep predicate."""

from __future__ import annotations

import math

import numpy as np
import pytest

from haplotype_reconstruction.contracts.phase import PhaseRates
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from tests.methods.phase import _fp_builders as fb

pytestmark = pytest.mark.method_unit("fp08", "fp25")

S, B, J = 5, 6, 3  # labels, bins, the bin edge (between bins 2 and 3) where the parent changes both labels
TRUE_A = [0, 0, 0, 2, 2, 2]  # the parent homologue the child copies, without a crossover
TRUE_B = [1, 1, 1, 3, 3, 3]
CHILD_OTHER = 4  # the child's free homologue: a label the parent never carries, so it cannot absorb the swap


def _scenario(theta_m_at_junction, set_posterior=0.999):
    """Parent 0 (unlinked) and child 1 (slot 0 copies the parent, slot 1 free). The parent's own unordered emissions
    cannot tell its two pairings at edge J apart; the child's labels can. The parent starts in the wrong pairing, so
    the child copies across it with a crossover at edge J."""
    E = np.full((2, S, S, B), -12.0)
    for b in range(B):
        a, c = TRUE_A[b], TRUE_B[b]
        E[0, a, c, b] = E[0, c, a, b] = 0.0  # the parent's pair, either order
        E[1, TRUE_A[b], CHILD_OTHER, b] = E[1, CHILD_OTHER, TRUE_A[b], b] = 0.0
    theta_m = np.full(B - 1, 1e-3)
    theta_m[J - 1] = theta_m_at_junction
    # not-a-copy entry is made rare (alpha 1e-6) so that the child answers the wrong pairing with a crossover
    rates = PhaseRates(np.full(B - 1, 0.05), theta_m, np.full(B - 1, 1e-6), np.full(B - 1, 0.3))
    # The initial not-a-copy mass is the fixture's own (stationary odds 0.2 x 0.0025 = 5e-4), so the margins below do
    # not move with the run's default failure process.
    # A set posterior below the default phase posterior needs a phase posterior no stricter than it (settings rule).
    config = PhaseParameters(set_posterior=set_posterior, phase_posterior=min(set_posterior, PhaseParameters().phase_posterior),
                             failure_rate=0.2, failure_length=0.0025)
    model = fb.label_model(E, [[-1, -1], [0, -1]], rates, config)
    wrong_a = TRUE_A[:J] + TRUE_B[J:]
    wrong_b = TRUE_B[:J] + TRUE_A[J:]
    model.X[0, 0], model.X[0, 1] = wrong_a, wrong_b
    model.X[1, 1] = CHILD_OTHER
    kinds = model.kinds(1)
    model.apply(1, *model.block(1, kinds)[:3], kinds)  # the child's best response: a crossover at edge J
    assert model.V[1, 0].tolist() == [0] * J + [1] * (B - J)
    return model, fb.Reference(E, [[-1, -1], [0, -1]], rates, config)


def test_pairing_odds_are_the_set_posterior_log_odds_not_a_rounded_literal():
    for posterior in (0.99, 0.999, 0.9999):
        model, _ = _scenario(0.01, set_posterior=posterior)
        assert model.pairing_odds == pytest.approx(math.log(posterior / (1 - posterior)), rel=1e-9)


def test_candidates_are_unlinked_parents_with_children_at_double_label_changes():
    model, _ = _scenario(0.01)
    assert model.pairing_candidates() == [(0, J)]
    # a parent with a released parent of its own is not eligible, nor a sample without children
    rng = np.random.default_rng(0)
    par = [[-1, -1], [0, -1], [1, -1], [-1, -1]]
    other = fb.label_model(fb.symmetric_emissions(rng, 4, S, B), par, fb.random_rates(rng, B))
    for n in (1, 3):
        other.X[n, 0], other.X[n, 1] = TRUE_A, TRUE_B
    other.V[1, 0] = 2  # sample 1 not a copy, so its labels stay as set
    other.V[2, 0] = 0
    other.X[0, 0], other.X[0, 1] = [0] * B, [1] * B  # no double change
    assert other.pairing_candidates() == []


@pytest.mark.parametrize("theta, kept", [(1e-4, True), (0.005, False)])
def test_a_move_is_kept_only_for_a_gain_strictly_above_the_pairing_odds(theta, kept):
    """The swap removes the child's crossover at edge J: the gain is log((1 - theta) / theta), 9.2 nats for theta 1e-4
    (kept against the 6.9-nat odds of set_posterior 0.999) and 5.3 nats for theta 0.005 (rejected)."""
    model, reference = _scenario(theta)
    X0, V0 = model.X.copy(), model.V.copy()
    before = reference.objective(X0, V0)
    assert model.pairing_pass() == int(kept)
    assert len(model.pairings) == 1
    p, j, gain = model.pairings[0]
    assert (p, j) == (0, J)
    np.testing.assert_allclose(gain, math.log((1 - theta) / theta), rtol=0, atol=1e-9)
    if kept:
        assert model.pairing_moves == [(0, J, gain)]
        assert model.X[0, 0].tolist() == TRUE_A and model.X[0, 1].tolist() == TRUE_B
        assert model.V[1, 0].tolist() == [0] * B  # the child no longer needs the crossover
        np.testing.assert_allclose(reference.objective(model.X, model.V) - before, gain, rtol=0, atol=1e-9)
    else:
        assert model.pairing_moves == []
        np.testing.assert_array_equal(model.X, X0)  # a rejected move is restored exactly
        np.testing.assert_array_equal(model.V, V0)
        assert model.ambiguous_pairings() == [(0, J)]  # its alternative is within the odds: not decided by the data


@pytest.mark.parametrize("posterior, kept", [(0.999, False), (0.99, True)])
def test_the_keep_threshold_follows_the_configured_set_posterior(posterior, kept):
    """The same 5.3-nat gain is kept against log(99) = 4.6 nats and rejected against log(999) = 6.9 nats."""
    model, _ = _scenario(0.005, set_posterior=posterior)
    assert model.pairing_pass() == int(kept)


def test_keep_false_measures_ambiguity_without_an_update():
    model, _ = _scenario(1e-4)
    X0, V0 = model.X.copy(), model.V.copy()
    assert model.pairing_pass(keep=False) == 0
    np.testing.assert_array_equal(model.X, X0)
    np.testing.assert_array_equal(model.V, V0)
    assert [(p, j) for p, j, _ in model.pairings] == [(0, J)]
    assert model.pairings[0][2] > model.pairing_odds  # measured, recorded, but not applied


def test_ambiguity_uses_the_final_state_and_a_strongly_worse_alternative_is_not_ambiguous():
    """After the kept move the alternative pairing (back to the wrong one) is 9.2 nats worse: a second pass records a
    negative gain below -odds, so the pairing is decided."""
    model, _ = _scenario(1e-4)
    model.pairing_pass()
    assert model.pairing_pass() == 0
    (p, j, gain), = model.pairings
    assert gain < -model.pairing_odds
    assert model.ambiguous_pairings() == []


def test_a_swap_that_changes_nothing_is_not_a_competing_pairing():
    """A parent homozygous on both sides of its double change ((0, 0) -> (2, 2)): the swapped suffix is the same
    configuration, so no pairing is recorded."""
    model, _ = _scenario(0.01)
    model.X[0, 0] = model.X[0, 1] = [0, 0, 0, 2, 2, 2]
    model.propagate(model.desc[0])
    kinds = model.kinds(1)
    model.apply(1, *model.block(1, kinds)[:3], kinds)  # the child's best response to the homozygous parent
    assert model.pairing_candidates() == [(0, J)]
    assert model.pairing_pass() == 0
    assert model.pairings == []
