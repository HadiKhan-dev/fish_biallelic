"""PD08: the birth-order layer (uniform prior over total orders, rows admissible when their named parents precede
the child, exact Gibbs sampling with Rao-Blackwellised row posteriors, consensus order, pair order counts and the
release orientation log odds; keyed PCG64 streams; guards)."""

import hashlib
import itertools
import math

import numpy as np
import pytest

from haplotype_reconstruction.contracts.pedigree import Orientation
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.pedigree import order
from haplotype_reconstruction.science.pedigree.decision_parameters import DirectionParameters
from haplotype_reconstruction.science.pedigree.order_parameters import OrderParameters

pytestmark = pytest.mark.method_unit("pd08")

PARAMETERS = OrderParameters()


def exact(rows, ell, constrained, n):
    """Exact posterior by enumeration of all n! orders: P(pi) proportional to prod_c Z_c(pi); returns the row
    posteriors, P(a before b) [a, b] and each sample's mean position."""
    rows = np.asarray(rows)
    w = np.exp(ell - np.max(ell[np.isfinite(ell)]))
    child = rows[:, 0]
    probabilities = np.zeros(len(rows))
    before = np.zeros((n, n))
    position = np.zeros(n)
    total = 0.0
    for perm in itertools.permutations(range(n)):
        pos = np.empty(n, dtype=int)
        pos[list(perm)] = np.arange(n)
        allowed = np.ones(len(rows), dtype=bool)
        for slot in (1, 2):
            named = rows[:, slot] >= 0
            allowed[named] &= pos[rows[named, slot]] < pos[child[named]]
        allowed |= ~constrained
        z = np.bincount(child, weights=w * allowed, minlength=n)
        weight = float(np.prod(z))
        if weight == 0.0:
            continue
        probabilities += weight * w * allowed / z[child]
        before += weight * (pos[:, None] < pos[None, :])
        position += weight * pos
        total += weight
    return probabilities / total, before / total, position / total


def chain(rows, ell, constrained, n, *, kept=4000, burn=50, seed=1, parameters=PARAMETERS):
    rows = np.asarray(rows, dtype=np.int64)
    starts = np.searchsorted(rows[:, 0], np.arange(n + 1)).astype(np.int64)
    draws = order.chain_draws(np.random.default_rng(seed), np.arange(n), burn + kept)
    return order.run_chain(rows, starts, np.asarray(ell, float), np.asarray(constrained, bool), n, draws, burn,
                           parameters, True)


def random_problem(rng, n):
    rows = []
    for c in range(n):
        rows.append((c, -1, -1))
        rows.extend((c, p, -1) for p in range(n) if p != c)
        others = [p for p in range(n) if p != c]
        for a, b in itertools.combinations(others, 2):
            if rng.random() < 0.5:
                rows.append((c, a, b))
    rows = np.array(rows)
    ell = rng.normal(scale=1.5, size=len(rows))
    constrained = (rows[:, 1] >= 0) | (rows[:, 2] >= 0)
    return rows, ell, constrained


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n", [3, 4, 5])
def test_chain_matches_exact_enumeration_over_all_orders(n, seed):
    rows, ell, constrained = random_problem(np.random.default_rng(800 + 10 * n + seed), n)
    p_exact, before_exact, position_exact = exact(rows, ell, constrained, n)
    probability, before, position_sum, kept, diagnostics = chain(rows, ell, constrained, n, seed=seed)
    assert kept == diagnostics.kept_sweeps == 4000
    # Monte Carlo error with 4000 kept sweeps and integrated autocorrelation of a few sweeps: about 0.01 at
    # p = 1/2 for orders and far less for the Rao-Blackwellised rows; 0.04 is a 4-sigma band
    np.testing.assert_allclose(probability, p_exact, rtol=0, atol=0.03)
    np.testing.assert_allclose(before / kept, before_exact, rtol=0, atol=0.04)
    np.testing.assert_allclose(position_sum / kept, position_exact, rtol=0, atol=0.08)
    # Rao-Blackwellised row probabilities of each child sum to one in every sweep: exact up to rounding
    np.testing.assert_allclose(np.bincount(rows[:, 0], weights=probability, minlength=n), 1.0, rtol=0, atol=1e-10)


def _prior_problem(extra_rows, n, target):
    """Equal weights on ``target``'s rows; every other listed row (forced structure) with an M0 alternative at
    -60 nats, so the forced rows hold in practically every order."""
    rows, ell = [], []
    listed = {}
    for row in extra_rows:
        listed.setdefault(row[0], []).append(row)
    for c in range(n):
        rows.append((c, -1, -1))
        ell.append(0.0 if c == target or c not in listed else -60.0)
        for row in listed.get(c, []):
            rows.append(row)
            ell.append(0.0)
    rows = np.array(rows)
    return rows, np.array(ell), (rows[:, 1] >= 0) | (rows[:, 2] >= 0)


@pytest.mark.parametrize(
    "structure, target, ratio",
    [
        # among unconstrained samples: one named parent 1/2, two named parents 1/3 of the M0 row's prior weight
        ([(3, 0, -1)], 3, 1 / 2),
        ([(3, 0, 1)], 3, 1 / 3),
        # F2 child of two sibs whose parents are a founder pair: 1/5; F3 child: 1/7
        ([(2, 0, 1), (3, 0, 1), (4, 2, 3)], 4, 1 / 5),
        ([(2, 0, 1), (3, 0, 1), (4, 2, 3), (5, 2, 3), (6, 4, 5)], 6, 1 / 7),
        # a single-parent chain 0 -> 1 -> 2 -> x: 1/(L + 1) with L = 3
        ([(1, 0, -1), (2, 1, -1), (3, 2, -1)], 3, 1 / 4),
    ],
)
def test_birth_order_prior_favours_shallow_pedigrees(structure, target, ratio):
    n = 1 + max(max(r) for r in structure)
    rows, ell, constrained = _prior_problem(structure, n, target)
    named = np.flatnonzero((rows[:, 0] == target) & constrained)
    m0 = np.flatnonzero((rows[:, 0] == target) & ~constrained)
    if n <= 6:
        p_exact, _, _ = exact(rows, ell, constrained, n)
        np.testing.assert_allclose(p_exact[named] / p_exact[m0], ratio, rtol=1e-6)  # e^-60 terms only
    probability, *_ = chain(rows, ell, constrained, n, kept=3000)
    # P(named row) = ratio / (1 + ratio); Rao-Blackwellised, 3000 sweeps: 0.02
    np.testing.assert_allclose(probability[named], ratio / (1 + ratio), rtol=0, atol=0.02)


def test_a_full_sib_named_as_a_parent_costs_log_two():
    """Founders 0, 1; child 2 of (0, 1); sample 3's two-parent rows (0, 1) and (2, 1) weigh the same: the sib row
    has half the consistent orders."""
    rows = np.array([(0, -1, -1), (1, -1, -1), (2, -1, -1), (2, 0, 1), (3, -1, -1), (3, 0, 1), (3, 1, 2)])
    ell = np.array([0.0, 0.0, -60.0, 0.0, -60.0, 0.0, 0.0])
    constrained = rows[:, 1] >= 0
    p_exact, _, _ = exact(rows, ell, constrained, 4)
    np.testing.assert_allclose(math.log(p_exact[5] / p_exact[6]), math.log(2.0), rtol=1e-9)
    probability, *_ = chain(rows, ell, constrained, 4)
    np.testing.assert_allclose(probability[[5, 6]], [2 / 3, 1 / 3], rtol=0, atol=0.02)


def test_named_parent_order_bounds_the_row_posterior():
    """P(p before c) >= P(X_c names p) in every sweep, hence for the kept averages (exact up to rounding)."""
    rows, ell, constrained = random_problem(np.random.default_rng(81), 5)
    probability, before, _, kept, _ = chain(rows, ell, constrained, 5, kept=500)
    for c in range(5):
        for p in range(5):
            if p == c:
                continue
            names = (rows[:, 0] == c) & ((rows[:, 1] == p) | (rows[:, 2] == p))
            assert probability[names].sum() <= before[p, c] / kept + 1e-10


def test_orientation_log_odds_are_smoothed_counts_bounded_by_the_kept_sweeps():
    """log P(p before c) - log P(c before p) with counts smoothed by half: a parent that always precedes its child
    reads log(2000.5 / 0.5) = 8.29 nats with the default 2000 kept sweeps."""
    n = 3
    rows = np.array([(0, -1, -1), (0, 1, -1), (0, 2, -1), (1, -1, -1), (1, 0, -1), (1, 2, -1),
                     (2, -1, -1), (2, 0, -1), (2, 1, -1)])
    states = (rows[:, 1] >= 0).astype(np.int8)
    scores = np.full(len(rows), -500.0)
    scores[[0, 3, 6]] = 0.0
    scores[4] = 400.0  # 1 is a child of 0, decisively
    fit = Orientation(np.full((n, n), 0.5), np.zeros((n, n)), np.zeros(n), np.ones(n))
    trace = {}
    out = order.adjust(scores, scores.copy(), rows, states, np.tile([1, 2, 1], (n, 1)), fit, DirectionParameters(),
                       PARAMETERS, 7, trace, seed=3, sample_order=np.arange(n))
    assert trace["birth_order_sweeps"] == PARAMETERS.full_sweeps == 2000
    odds = trace["orientation_log_odds"]
    assert odds[1, 0] == pytest.approx(math.log(2000.5 / 0.5), rel=1e-9)
    assert round(float(odds[1, 0]), 2) == 8.29
    np.testing.assert_allclose(odds, -odds.T, rtol=0, atol=1e-10)
    assert out.rank[0] < out.rank[1]  # consensus order: the parent first


def test_adjust_returns_log_posterior_plus_log_multiplicity():
    """Configuration scores are log P_hat(X_c = r) + log m_r, the chain run on w_r = exp(score + direction - log m_r)
    (identity -inf rows: their state score, always allowed)."""
    rng = np.random.default_rng(82)
    n = 4
    rows, ell, constrained = random_problem(rng, n)
    states = np.where(rows[:, 2] >= 0, 2, np.where(rows[:, 1] >= 0, 1, 0)).astype(np.int8)
    full = np.tile([1, n - 1, (n - 1) * (n - 2) // 2], (n, 1))
    state_scores = rng.normal(size=len(rows))
    identity = state_scores.copy()
    identity[rng.random(len(rows)) < 0.2] = -np.inf
    identity[states == 0] = state_scores[states == 0]
    log_odds = rng.normal(size=(n, n))
    log_odds = log_odds - log_odds.T
    fit = Orientation(np.full((n, n), 0.5), log_odds, np.zeros(n), np.ones(n))
    parameters = OrderParameters(burn_in_sweeps=10, resample_sweeps=200)
    key, seed = 99, 5
    out = order.adjust(state_scores, identity, rows, states, full, fit, DirectionParameters(), parameters, key,
                       seed=seed, sample_order=np.arange(n))
    # independent composition of the documented weights
    e = DirectionParameters().pair_failure_probability
    eligible = np.isfinite(identity)
    term = np.zeros(len(rows))
    for slot in (1, 2):
        named = (rows[:, slot] >= 0) & eligible
        lo = log_odds[rows[named, 0], rows[named, slot]]
        term[named] += math.log(2) + np.log((1 - e) / (1 + np.exp(-lo)) + e / 2)
    log_m = np.log(full[rows[:, 0], states])
    weights = np.where(eligible, identity + term, state_scores) - log_m
    starts = np.searchsorted(rows[:, 0], np.arange(n + 1)).astype(np.int64)
    draws = order.chain_draws(order.order_stream(key, seed), np.arange(n), 210)
    probability, *_ = order.run_chain(rows, starts, weights, eligible & constrained, n, draws, 10, parameters, False)
    # the same chain on weights equal to 1e-12 relative: identical decisions, scores within 1e-9
    np.testing.assert_allclose(out.state_scores, np.log(probability) + log_m, rtol=0, atol=1e-9)
    assert np.all(out.identity_scores[~eligible] == -np.inf)


def test_fit_keys_and_streams():
    weights = np.array([1.0, 0.0, 2.0])
    expected = int.from_bytes(hashlib.sha256(weights.astype("<f8").tobytes() + np.int64(-1).astype("<i8").tobytes())
                              .digest()[:8], "little")
    assert order.fit_key(weights) == expected
    assert order.fit_key(np.empty(0), 3) != order.fit_key(np.empty(0), 4)
    assert order.fit_key(weights) != order.fit_key(weights, 0)
    stream = order.order_stream(expected, 20260725)
    reference = np.random.default_rng(np.random.SeedSequence([20260725, 8_000_000, expected]))
    np.testing.assert_array_equal(stream.random(5), reference.random(5))


def test_column_order_does_not_change_the_realisation():
    """Draws are made over the samples in sorted-identifier order: relabelling the columns (with sample_order)
    gives the same draws per sample, and the chain the same row posteriors."""
    n = 5
    rows, ell, constrained = random_problem(np.random.default_rng(83), n)
    sigma = np.array([3, 0, 4, 1, 2])  # new index of old sample i
    initial, visits, uniforms = order.chain_draws(np.random.default_rng(9), np.arange(n), 30)
    initial2, visits2, uniforms2 = order.chain_draws(np.random.default_rng(9), sigma, 30)
    np.testing.assert_array_equal(initial2, sigma[initial])
    np.testing.assert_array_equal(visits2, sigma[visits])
    np.testing.assert_array_equal(uniforms2, uniforms)
    # the relabelled problem, rows regrouped by new child index (each child's rows keep their order)
    new_rows = np.where(rows >= 0, sigma[np.maximum(rows, 0)], -1)
    regroup = np.argsort(new_rows[:, 0], kind="stable")
    starts = np.searchsorted(rows[:, 0], np.arange(n + 1)).astype(np.int64)
    a = order.run_chain(rows, starts, ell, constrained, n, (initial, visits, uniforms), 5, PARAMETERS, False)[0]
    starts2 = np.searchsorted(new_rows[regroup, 0], np.arange(n + 1)).astype(np.int64)
    b = order.run_chain(new_rows[regroup], starts2, ell[regroup], constrained[regroup], n,
                        (initial2, visits2, uniforms2), 5, PARAMETERS, False)[0]
    np.testing.assert_allclose(b, a[regroup], rtol=0, atol=1e-10)


def test_every_child_needs_an_always_allowed_row():
    rows = np.array([(0, -1, -1), (1, 0, -1), (2, -1, -1)])
    with pytest.raises(InvariantError, match="always-allowed"):
        chain(rows, np.zeros(3), rows[:, 1] >= 0, 3, kept=5)


def test_rows_must_be_grouped_by_child():
    rows = np.array([(1, -1, -1), (0, -1, -1), (2, -1, -1)])
    with pytest.raises(InvariantError, match="grouped by child"):
        chain(rows, np.zeros(3), np.zeros(3, bool), 3, kept=5)


def test_a_row_far_above_the_reference_raises_it():
    """A row more than max_weight_span above the child's best always-allowed row raises the reference (counted); the
    sampled posterior still puts the row's weight where it belongs."""
    rows = np.array([(0, -1, -1), (1, -1, -1), (1, 0, -1), (2, -1, -1)])
    ell = np.array([0.0, 0.0, PARAMETERS.max_weight_span + 100.0, 0.0])
    probability, _, _, _, diagnostics = chain(rows, ell, rows[:, 1] >= 0, 3, kept=200)
    assert diagnostics.raised_references == 1
    assert probability[2] > 0.999


@pytest.mark.parametrize("wide", (False, True))
@pytest.mark.parametrize("seed,n", [(0, 4), (1, 5), (2, 6), (0, 7)])
def test_moves_follow_exact_conditionals(seed, n, wide):
    """Every Gibbs reinsertion draws from the exact conditional prod_c Z_c(pi), including wide-span (>600 nat)
    regimes where children's references are raised (BUG-11)."""
    rng = np.random.default_rng(seed)
    rows_l, ell_l, con_l = [], [], []
    for c in range(n):
        others = [x for x in range(n) if x != c]
        cand = sorted(rng.choice(others, size=min(len(others), int(rng.integers(2, n))), replace=False).tolist())
        rows_l.append((c, -1, -1)); ell_l.append(0.0); con_l.append(False)
        for p in cand:
            rows_l.append((c, p, -1)); ell_l.append(float(rng.normal(0, 2))); con_l.append(True)
        for i_idx in range(len(cand)):
            for j_idx in range(i_idx + 1, len(cand)):
                rows_l.append((c, cand[i_idx], cand[j_idx]))
                ell_l.append(-np.inf if rng.random() < 0.15 else float(rng.normal(0, 2)))
                con_l.append(True)
        if len(cand) >= 2 and (wide or rng.random() < 0.5):
            a, b = sorted(rng.choice(cand, size=2, replace=False).tolist())
            rows_l.append((c, a, b))
            ell_l.append(float(rng.uniform(20, 45)) * (40.0 if wide else 1.0))
            con_l.append(True)
    rows = np.array(rows_l, dtype=np.int64)
    ell = np.array(ell_l, dtype=np.float64)
    constrained = np.array(con_l, dtype=np.bool_)
    starts = np.searchsorted(rows[:, 0], np.arange(n + 1)).astype(np.int64)
    v, grp_ptr, grp_child, grp_start, ent_v, ent_other, raised, no_free, child_raised = order._index(
        rows, starts, ell, constrained, n, PARAMETERS.max_weight_span
    )
    assert (raised > 0) if wide else (raised == 0 and no_free == 0)
    rng_m = np.random.default_rng(100 + seed)
    initial = rng_m.permutation(n).astype(np.int64)
    visits = np.array([rng_m.permutation(n) for _ in range(3)], dtype=np.int64)
    uniforms = rng_m.random((3, n))
    _, _, _, kept, _, final = order._chain(
        rows, starts, constrained, v, ell, child_raised, grp_ptr, grp_child, grp_start,
        ent_v, ent_other, initial, visits, uniforms, 3, 1e-3, False,
    )
    assert kept == 0
    current = initial.tolist()
    margins = []
    for t in range(3):
        for k in range(n):
            s = int(visits[t, k])
            reduced = [x for x in current if x != s]
            logs = []
            for j in range(n):
                trial = np.empty(n, dtype=np.int64)
                trial[reduced[:j] + [s] + reduced[j:]] = np.arange(n)
                lz = np.full(n, -np.inf)
                for r, (c, a, b) in enumerate(rows.tolist()):
                    if constrained[r] and ((a >= 0 and trial[a] >= trial[c]) or (b >= 0 and trial[b] >= trial[c])):
                        continue
                    lz[c] = np.logaddexp(lz[c], ell[r])
                logs.append(float(lz.sum()))
            p = np.exp(np.array(logs) - max(logs))
            cdf = np.cumsum(p / p.sum())
            j = int(np.searchsorted(cdf, uniforms[t, k], side="right"))
            margins.append(float(np.min(np.abs(cdf - uniforms[t, k]))))
            current = reduced[:j] + [s] + reduced[j:]
    assert min(margins) > 1e-9
    assert final.tolist() == current
