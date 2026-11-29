"""LS03: the regularised selection objective J (dictionary code, K prior, frequency shrinkage).

Spec (docs/methods/selection.md#ls03 and objective.py): J = log likelihood + regularizer with
regularizer = -log C(2^L, free) - claimed_code - log K - log(K + 1) + (1/K) sum_a log(K f_a); at fixed count without
context the dictionary term is constant; different counts or claimable context rows are compared by the full
selection objective, a likelihood gain alone being insufficient.
"""

import math

import numpy as np
import pytest

import selection_ls_builders as B
from haplotype_reconstruction.science.selection.fit import fit_fixed
from haplotype_reconstruction.science.selection.objective import (
    ContextFounders,
    coded_regularizer,
    regularizer,
    selection_objective,
)
from haplotype_reconstruction.science.selection.parameters import PathSearchParameters
from haplotype_reconstruction.science.selection.search import search_panel

pytestmark = pytest.mark.method_unit("ls03")


def _formula(k, length, frequencies, free=None, claimed=0.0):
    free = k if free is None else free
    return (
        -B.log_set_count(length, free)
        - claimed
        - math.log(k)
        - math.log(k + 1)
        + sum(math.log(k * f) for f in frequencies) / k
    )


@pytest.mark.parametrize("seed", range(4))
def test_regularizer_matches_the_documented_formula(seed):
    rng = np.random.default_rng(seed)
    k, length = int(rng.integers(1, 6)), int(rng.integers(3, 12))
    panel = B.distinct_rows(rng, k, length)
    f = rng.dirichlet(np.ones(k))
    # Sums of a few logs of O(10): 1e-12 relative is far above rounding, far below any meaningful nats.
    np.testing.assert_allclose(regularizer(panel, f), _formula(k, length, f), rtol=1e-9)
    free, claimed = int(rng.integers(0, k + 1)), float(rng.uniform(0, 5))
    np.testing.assert_allclose(regularizer(panel, f, free, claimed), _formula(k, length, f, free, claimed), rtol=1e-9)


def test_fixed_count_dictionary_term_is_constant_and_shrinkage_centred_at_uniform():
    rng = np.random.default_rng(1)
    k, length = 4, 10
    a, b = B.distinct_rows(rng, k, length), B.distinct_rows(rng, k, length)
    assert not np.array_equal(a, b)
    f = rng.dirichlet(np.ones(k))
    # Without context the regularizer reads only K, L and f: equal for any two panels of one shape.
    assert regularizer(a, f) == regularizer(b, f)  # the same arithmetic on the same numbers (exact)
    assert coded_regularizer(a, f, None) == regularizer(a, f)
    uniform = np.full(k, 1.0 / k)
    shrinkage = regularizer(a, f) - regularizer(a, uniform)
    assert shrinkage < 0.0  # Jensen: (1/K) sum log(K f) <= 0, with equality only at uniform
    np.testing.assert_allclose(
        regularizer(a, uniform), -B.log_set_count(length, k) - math.log(k) - math.log(k + 1), rtol=1e-9
    )


def test_selection_objective_uses_the_context_code():
    rng = np.random.default_rng(2)
    d = B.simulate_block(rng, n=16, length=10, k=2, depth=4.0)
    prepared = B.prepared(d["gl"], d["observed"], B.intervals(rng, 10))
    fit = fit_fixed(d["founders"], None, prepared, PathSearchParameters())
    assert selection_objective(fit, None) == fit.objective  # the fit's own objective without context (same float)
    # A context founder equal to one panel row claims it: that row is coded by reference (edit code 0), not free.
    context = ContextFounders(fit.panel[:1].copy())
    _claimed, free, code = context.claims(fit.panel)
    assert (free, code) == (1, 0.0)
    expected = fit.log_likelihood + regularizer(fit.panel, fit.frequencies, 1, 0.0)
    np.testing.assert_allclose(selection_objective(fit, context), expected, rtol=1e-9)
    assert selection_objective(fit, context) > fit.objective  # one dictionary row fewer to pay


def test_a_likelihood_gain_alone_does_not_add_a_founder():
    """Data from two common founders plus a third carried by a single homologue at low depth. Adding the third row
    raises the fitted log likelihood, but by less than its dictionary code, so the regularised search keeps K = 2."""
    rng = np.random.default_rng(3)
    length = 24
    founders = B.distinct_rows(rng, 3, length)
    copies = rng.integers(0, 2, size=(30, 2))
    copies[0, 1] = 2  # the only carrier of founder 2
    d = B.simulate_block(rng, founders=founders, copies=copies, depth=1.5)
    common = founders[:2]
    prepared = B.prepared(d["gl"], d["observed"], B.intervals(rng, length))
    config = PathSearchParameters()
    two = fit_fixed(common, None, prepared, config)
    three = fit_fixed(founders, None, prepared, config)
    assert three.log_likelihood > two.log_likelihood + 0.5  # a real likelihood gain...
    assert three.objective < two.objective - 1.0  # ...that the dictionary code outweighs
    outcome = search_panel(common, founders, prepared, config, reverse=False)
    assert len(outcome.fit.panel) == 2
