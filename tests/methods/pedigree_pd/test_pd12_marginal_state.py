"""PD12: marginal state, then identity (state evidence = log mean of the state's configuration posteriors with the full
eligible multiplicity as denominator, plus the configured state prior; first a unique finite state, then a unique
finite identity within it; separate unresolved-state and unresolved-identity reasons)."""

import math

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import M0, M1, M2
from haplotype_reconstruction.science.pedigree import selection

pytestmark = pytest.mark.method_unit("pd12")

N = 4
UNIFORM = (1 / 3, 1 / 3, 1 / 3)


def _select(alternatives, scores, identity=None, priors=UNIFORM, parameters=None):
    fit = builders.order_fit(scores, identity, rank=np.arange(N, dtype=float))
    return selection.select(fit, alternatives, priors, builders.neutral_orientation(N),
                            parameters or builders.fast_parameters())


def _logsumexp(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return -np.inf
    top = finite.max()
    return top + math.log(np.exp(finite - top).sum())


def test_state_evidence_is_the_log_mean_over_the_full_universe(rng):
    alt = builders.small_alternatives(N)
    scores = rng.normal(scale=2.0, size=len(alt.rows))
    chosen = _select(alt, scores, priors=(0.5, 0.3, 0.2))
    for child in range(N):
        rows = alt.child_rows[child]
        for state in (M0, M1, M2):
            in_state = rows[alt.states[rows] == state]
            expected = _logsumexp(scores[in_state]) - math.log(alt.full_counts[child, state])
            # one logsumexp of < 4 terms: 1e-12
            np.testing.assert_allclose(chosen.state_log_evidence[child, state], expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(chosen.state_scores[child],
                                   chosen.state_log_evidence[child] + np.log([0.5, 0.3, 0.2]), rtol=0, atol=1e-10)
        support = np.exp(chosen.state_scores[child] - chosen.state_scores[child].max())
        np.testing.assert_allclose(chosen.state_support[child], support / support.sum(), rtol=0, atol=1e-10)


def test_state_first_then_identity_within_it():
    """Child 0: the best single row is an M1 row, but M2 has more total evidence: the state is M2 and the identity
    is M2's best row, not the overall best row."""
    alt = builders.small_alternatives(N)
    scores = np.full(len(alt.rows), -50.0)
    for c in range(N):
        scores[builders.row_of(alt, c)] = 0.0  # M0 rows
    scores[builders.row_of(alt, 0, (1,))] = 5.0
    for pair, value in (((1, 2), 4.8), ((1, 3), 4.7), ((2, 3), 4.6)):
        scores[builders.row_of(alt, 0, pair)] = value
    chosen = _select(alt, scores)
    assert chosen.local_state[0] == M2
    assert chosen.local_row[0] == builders.row_of(alt, 0, (1, 2))
    # decision scores: state score + identity score - the state's best identity score
    m2 = alt.child_rows[0][alt.states[alt.child_rows[0]] == M2]
    np.testing.assert_allclose(chosen.decision_scores[m2], chosen.state_scores[0, M2] + scores[m2] - 4.8, rtol=0,
                               atol=1e-10)
    for c in (1, 2, 3):
        assert chosen.local_state[c] == M0 and chosen.local_row[c] == builders.row_of(alt, c)
        assert chosen.unresolved_reason[c] is None


def test_configured_priors_can_move_a_close_state():
    """M1 leads M0 by 0.3 nats of evidence: uniform priors pick M1, priors (0.5, 0.3, 0.2) (log ratio 0.51) M0."""
    alt = builders.small_alternatives(N)
    scores = np.full(len(alt.rows), -50.0)
    for c in range(N):
        scores[builders.row_of(alt, c)] = 0.0
    # M1 evidence of child 0 = log(e^x / 3) = 0.3 with one live row
    scores[builders.row_of(alt, 0, (2,))] = 0.3 + math.log(3)
    assert _select(alt, scores).local_state[0] == M1
    assert _select(alt, scores, priors=(0.5, 0.3, 0.2)).local_state[0] == M0


def test_unresolved_state_and_unresolved_identity_keep_separate_reasons():
    alt = builders.small_alternatives(N)
    scores = np.full(len(alt.rows), -50.0)
    for c in range(N):
        scores[builders.row_of(alt, c)] = 0.0
    # child 1: M0 and M1 evidence exactly tied (one live M1 row at log 3)
    scores[builders.row_of(alt, 1, (0,))] = math.log(3)
    # child 2: M1 decisive, two M1 identities exactly tied
    scores[builders.row_of(alt, 2, (0,))] = 10.0
    scores[builders.row_of(alt, 2, (3,))] = 10.0
    # the exact log(3) - log(3) tie is within the winner tolerance
    chosen = _select(alt, scores)
    assert chosen.local_state[1] == -1 and chosen.local_row[1] == -1
    assert chosen.unresolved_reason[1] == "no_unique_marginal_parent_state"
    assert np.isnan(chosen.identity_margin[1])
    assert chosen.local_state[2] == M1 and chosen.local_row[2] == -1
    assert chosen.unresolved_reason[2] == "parent_state_resolved_identity_unresolved"
    assert chosen.identity_margin[2] == 0.0


def test_untestable_rows_count_in_the_state_but_cannot_be_named():
    """An exposure-untestable row (identity -inf) carries M0's likelihood into its state's mean but is never the
    chosen identity."""
    alt = builders.small_alternatives(N)
    scores = np.full(len(alt.rows), -50.0)
    for c in range(N):
        scores[builders.row_of(alt, c)] = 0.0
    best = builders.row_of(alt, 0, (1,))
    second = builders.row_of(alt, 0, (2,))
    scores[best], scores[second] = 9.0, 8.0
    identity = scores.copy()
    identity[best] = -np.inf
    chosen = _select(alt, scores, identity)
    assert chosen.local_state[0] == M1
    assert chosen.local_row[0] == second
    expected = _logsumexp([9.0, 8.0, -50.0]) - math.log(3)
    np.testing.assert_allclose(chosen.state_log_evidence[0, M1], expected, rtol=0, atol=1e-10)


def test_a_bounded_panel_divides_by_the_full_pair_count():
    """The M2 identity prior denominator is the full C(N - 1, 2) even when the panel holds one pair: the state
    evidence is a lower bound, never inflated by the screen."""
    trios = builders.full_panel(N)
    keep = np.r_[True, trios[1:, 0] != trios[:-1, 0]]
    alt = builders.small_alternatives(N, panel=trios[keep])
    scores = np.zeros(len(alt.rows))
    chosen = _select(alt, scores)
    np.testing.assert_allclose(chosen.state_log_evidence[:, M2], -math.log(3), rtol=0, atol=1e-10)
    np.testing.assert_allclose(chosen.state_log_evidence[:, M1], 0.0, rtol=0, atol=1e-10)
