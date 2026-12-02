"""LS03: the regularised selection objective J (description code, K prior, frequency shrinkage).

Spec (docs/methods/selection.md#ls03 and objective.py): J = log likelihood + regularizer with
regularizer = -description - log K - log(K + 1) + (1/K) sum_a log(K f_a); without context the description is the code
of the panel's rows as an unordered set of haplotypes drawn from the cohort (their alleles under the block's cohort
ALT frequencies, minus log K!); different counts or claimable context rows are compared by the full selection
objective, a likelihood gain alone being insufficient.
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


def _formula(k, frequencies, description):
    return -description - math.log(k) - math.log(k + 1) + sum(math.log(k * f) for f in frequencies) / k


@pytest.mark.parametrize("seed", range(4))
def test_regularizer_matches_the_documented_formula(seed):
    rng = np.random.default_rng(seed)
    k, length = int(rng.integers(1, 6)), int(rng.integers(3, 12))
    panel = B.distinct_rows(rng, k, length)
    f = rng.dirichlet(np.ones(k))
    # Sums of a few logs of O(10): 1e-9 relative is far above rounding, far below any meaningful nats.
    fair = k * length * math.log(2.0) - math.lgamma(k + 1.0)  # every allele a fair coin, the set unordered
    np.testing.assert_allclose(regularizer(panel, f), _formula(k, f, fair), rtol=1e-9)
    site_frequency = rng.uniform(0.05, 0.95, length)
    np.testing.assert_allclose(
        regularizer(panel, f, site_frequency=site_frequency), _formula(k, f, B.set_code(panel, site_frequency)), rtol=1e-9
    )
    description = float(rng.uniform(0, 50))  # a context description is taken as given
    np.testing.assert_allclose(regularizer(panel, f, description), _formula(k, f, description), rtol=1e-9)


def test_description_reads_the_cohort_law_and_shrinkage_is_centred_at_uniform():
    rng = np.random.default_rng(1)
    k, length = 4, 10
    a, b = B.distinct_rows(rng, k, length), B.distinct_rows(rng, k, length)
    assert not np.array_equal(a, b)
    f = rng.dirichlet(np.ones(k))
    # Under the fair allele law every row costs L log 2: two panels of one shape have one description.
    np.testing.assert_allclose(regularizer(a, f), regularizer(b, f), rtol=1e-9)
    assert coded_regularizer(a, f, None) == regularizer(a, f)  # the same call (exact)
    uniform = np.full(k, 1.0 / k)
    shrinkage = regularizer(a, f) - regularizer(a, uniform)
    assert shrinkage < 0.0  # Jensen: (1/K) sum log(K f) <= 0, with equality only at uniform
    np.testing.assert_allclose(regularizer(a, uniform), -B.set_code(a) - math.log(k) - math.log(k + 1), rtol=1e-9)
    # Under a cohort law a row of common alleles is cheaper than a row of rare ones, by the summed log odds.
    site_frequency = np.full(length, 0.9)
    common, rare = np.ones((1, length), dtype=np.int64), np.zeros((1, length), dtype=np.int64)
    one = np.ones(1)
    difference = regularizer(common, one, site_frequency=site_frequency) - regularizer(rare, one, site_frequency=site_frequency)
    np.testing.assert_allclose(difference, length * math.log(0.9 / 0.1), rtol=1e-9)
    np.testing.assert_allclose(
        coded_regularizer(a, f, None, site_frequency), regularizer(a, f, site_frequency=site_frequency), rtol=1e-9
    )


def test_selection_objective_uses_the_context_code():
    rng = np.random.default_rng(2)
    d = B.simulate_block(rng, n=16, length=10, k=2, depth=4.0)
    prepared = B.prepared(d["gl"], d["observed"], B.intervals(rng, 10))
    fit = fit_fixed(d["founders"], None, prepared, PathSearchParameters())
    assert selection_objective(fit, None) == fit.objective  # the fit's own objective without context (same float)
    # A context founder equal to one panel row claims it: that row is coded by reference (edit code 0); the other
    # row is free and pays its own code (10 fair alleles, one free row: no ordering term).
    context = ContextFounders(fit.panel[:1].copy())
    _claimed, free, description = context.claims(fit.panel)
    assert free == 1
    np.testing.assert_allclose(description, 10 * math.log(2.0), rtol=1e-9)
    expected = fit.log_likelihood + regularizer(fit.panel, fit.frequencies, description)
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
