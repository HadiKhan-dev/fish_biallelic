"""LS09: proposal screening, exact scores, merge EM lower bounds and double-removal representatives
(docs/methods/selection.md#ls09).

Spec: merges are screened by EM lower bounds on their log likelihood (Jensen under a drop panel's posterior); per row
the nearest-row merge and the double-removal merge nearest it are scored exactly through class representatives (at
most 2K); with a context, a merge whose rows can claim their own minimum-cost founders has an exact code (the
independent-minima certificate), the others an optimistic value from the sorted row-minima lower bound of the
description length; at most MERGE_EXACT_CODES_PER_ROUND = 128 exact codes per round, the allowance and ranking
convention belonging to the search identity.
"""

import math

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.fit import fit_fixed
from haplotype_reconstruction.science.selection.objective import ContextFounders, ContextScreen
from haplotype_reconstruction.science.selection.parameters import MERGE_EXACT_CODES_PER_ROUND, PathSearchParameters
from haplotype_reconstruction.science.shared.copying_model import log_likelihood
from haplotype_reconstruction.science.selection.search import (
    double_removal_merges,
    merge_bounds,
    proposals,
    search_input_key,
)

pytestmark = pytest.mark.method_unit("ls09")

CONFIG = PathSearchParameters()


def _fitted(seed, k=4, n=30, length=14, depth=3.0):
    rng = np.random.default_rng(500 + seed)
    d = B.simulate_block(rng, n=n, length=length, k=k, depth=depth)
    prepared = B.prepared(d["gl"], d["observed"], B.intervals(rng, length))
    fit = fit_fixed(d["founders"], None, prepared, CONFIG)
    drops, merges = {}, []
    for kind, panel, frequency, origin in proposals(fit, np.empty((0, length), np.int64), reverse=False):
        if kind == "drop":
            drops[origin] = (panel, frequency)
        elif kind == "merge":
            merges.append((panel, frequency, origin))
    return fit, prepared, drops, merges


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_merge_bounds_never_exceed_the_exact_log_likelihood(seed):
    fit, prepared, drops, merges = _fitted(seed)
    bounds, passes = merge_bounds(fit.panel, drops, merges, prepared)
    assert len(bounds) == len(merges) and 0 < passes <= len(fit.panel)
    exact = np.array([log_likelihood(p, q, prepared) for p, q, _ in merges])
    # Jensen's bound holds exactly in arithmetic; 1e-8 nats absorbs rounding of O(100)-nat sums.
    assert np.all(np.asarray(bounds) <= exact + 1e-8)


@pytest.mark.parametrize("seed", [0, 1])
def test_double_removal_representatives(seed):
    fit, prepared, drops, merges = _fitted(seed)
    bounds, _ = merge_bounds(fit.panel, drops, merges, prepared)
    chosen = double_removal_merges(fit.panel, merges, bounds, CONFIG.decision_tolerance, reverse=False)
    k = len(fit.panel)
    assert 0 < len(chosen) <= 2 * k
    rows = (fit.panel[:, None, :] != fit.panel[None, :, :]).sum(axis=2)
    np.fill_diagonal(rows, 10**9)
    pairs = [tuple(origin[:2]) for _p, _q, origin in merges]
    for row in range(k):
        nearest = {tuple(sorted((row, int(n)))) for n in np.flatnonzero(rows[row] == rows[row].min())}
        nearest &= set(pairs)
        if nearest:
            assert any(pairs[m] in nearest for m in chosen)  # each row's nearest-merge class is represented


def _context_case(seed):
    rng = np.random.default_rng(600 + seed)
    k, length = int(rng.integers(3, 6)), int(rng.integers(6, 10))
    panel = B.distinct_rows(rng, k, length)
    founders = panel[rng.integers(0, k, size=int(rng.integers(2, 6)))].copy()
    founders[rng.random(founders.shape) < 0.2] ^= 1
    founders[rng.random(founders.shape) < 0.15] = -1
    return panel, founders, rng


def _description_length(founders, panel):
    """(description, free rows, description): a context description is the whole code (claims and free rows)."""
    _c, free, code = ContextFounders(founders).claims(panel)
    return code, free, code


@pytest.mark.parametrize("seed", range(6))
def test_merge_screen_certificates_lower_bounds_and_exact_codes(seed):
    panel, founders, rng = _context_case(seed)
    k = len(panel)
    screen = ContextScreen(panel, ContextFounders(founders))
    first, second, rows = [], [], []
    for i in range(k):
        for j in range(i + 1, k):
            first.append(i)
            second.append(j)
            rows.append(np.where(rng.random(panel.shape[1]) < 0.5, panel[i], panel[j]))
    rows = np.array(rows)
    _cost, certified, free, code, lower, solve = screen.merge_batch(rows, np.array(first), np.array(second))
    exact_free, exact_code = solve(np.arange(len(first)))
    for m in range(len(first)):
        merged = np.vstack([np.delete(panel, [first[m], second[m]], axis=0), rows[m]])
        total, want_free, want_code = _description_length(founders, merged)
        # Exact codes agree with a fresh shortest description (rounding of summation order only).
        assert exact_free[m] == want_free
        np.testing.assert_allclose(exact_code[m], want_code, rtol=1e-9, atol=1e-9)
        if certified[m]:
            assert free[m] == want_free
            np.testing.assert_allclose(code[m], want_code, rtol=1e-9, atol=1e-9)
        # The optimistic value never charges more than the exact description length.
        assert lower[m] <= total + 1e-9
    for i in range(k):
        for j in range(i + 1, k):
            total, _f, _c = _description_length(founders, np.delete(panel, [i, j], axis=0))
            assert screen.pair_drop_minima_lower(i, j) <= total + 1e-9


def test_exact_code_allowance_is_part_of_the_search_identity():
    assert MERGE_EXACT_CODES_PER_ROUND == 128  # the declared allowance
    rng = np.random.default_rng(7)
    d = B.simulate_block(rng, n=8, length=6, k=2)
    prepared = B.prepared(d["gl"], d["observed"], B.intervals(rng, 6))
    plain = search_input_key(d["founders"], d["founders"], prepared, CONFIG, None, False)
    reversed_ = search_input_key(d["founders"], d["founders"], prepared, CONFIG, None, True)
    assert plain != reversed_  # the ranking convention changes which codes are requested when the allowance binds


def test_merge_routes_use_the_fresh_descriptions_tie_band():
    """The tie band of a description is scaled on the whole description (claims, free rows' own codes, ordering
    term) on every route. Incumbent rows 010 and 100 merge to 000; founder 100 claims 000 at one edit (log V(3, 1) =
    log 4 nats), against 3 x -log(1 - f) = log 4 - 1.2e-9 nats as a free row: a tie inside the band, which the fresh
    route gives to the claim (no free row); the certified and exact merge routes must agree (before the fix both
    left the row free)."""
    f = np.full(3, 1 - math.exp(-(math.log(4) - 1.2e-9) / 3))
    context = ContextFounders(np.array([[1, 0, 0]]), site_frequency=f)
    screen = ContextScreen(np.array([[0, 1, 0], [1, 0, 0]]), context)
    _cost, certified, free, code, _lower, solve = screen.merge_batch(np.array([[0, 0, 0]]), np.array([0]), np.array([1]))
    exact_free, exact_code = solve(np.array([0]))
    _claimed, fresh_free, fresh_code = context.claims(np.array([[0, 0, 0]]))
    assert fresh_free == 0
    assert bool(certified[0]) and int(free[0]) == 0 and int(exact_free[0]) == 0  # exact: counts
    # one matching of the same terms: 1e-9 relative is far above rounding
    np.testing.assert_allclose([code[0], exact_code[0]], [fresh_code, fresh_code], rtol=1e-9)
    np.testing.assert_allclose(fresh_code, math.log(4.0), rtol=1e-9)


def test_context_code_requires_interior_site_frequencies():
    with pytest.raises(ValueError):
        ContextFounders(np.array([[1]]), site_frequency=np.array([0.0]))
