"""rl14: two bounded searches from one agglomerated start, each stopped at no change or its sweep cap; the second
(content-order) search is kept only when it clears the first's objective by more than the tolerance; convergence
and the search margin are reported."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import search
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl14")

TOLERANCE = FamilyParameters().gain_tolerance
PEDIGREE = [None] * 4 + [(0, 1), (2, 3), (2, 3), (4, 5), (4, 5), (4, 6), None, (5, 10), (5, 10)]


def _terms(seed, m=200):
    rng = np.random.default_rng(seed)
    _, gl, observed, p = B.simulate(PEDIGREE, m, rng, error=0.05, missing=0.2)
    return B.terms(gl, observed, p)


@pytest.mark.parametrize("seed", [71, 72, 73, 74])
def test_kept_search_and_margin_follow_the_tolerance_rule(seed):
    C, logpi, logpost = _terms(seed)
    fitted = search.fit(C, logpi, logpost, ((0, 200),), max_sweeps=30)
    assert fitted.search in ("best_improvement", "content_order")
    if fitted.search == "content_order":
        assert fitted.search_margin > TOLERANCE
    else:
        assert fitted.search_margin >= -TOLERANCE
    assert 1 <= fitted.sweeps <= 30
    # the reported objective is the kept partition's (reference sum of its family terms)
    np.testing.assert_allclose(fitted.loglik, B.objective(C, logpi, logpost, fitted), rtol=1e-9)


def test_sweep_cap_bounds_each_search_and_is_reported(rng):
    C, logpi, logpost = _terms(75)
    free = search.fit(C, logpi, logpost, ((0, 200),), max_sweeps=30)
    assert free.converged and free.sweeps >= 2  # this design needs more than one sweep
    capped = search.fit(C, logpi, logpost, ((0, 200),), max_sweeps=1)
    assert capped.sweeps == 1 and not capped.converged


def test_fit_is_deterministic():
    C, logpi, logpost = _terms(76)
    a = search.fit(C, logpi, logpost, ((0, 100), (100, 200)), max_sweeps=30)
    b = search.fit(C.copy(), logpi.copy(), logpost.copy(), ((0, 100), (100, 200)), max_sweeps=30)
    assert B.family_members(a) == B.family_members(b) and B.slots_by_family(a) == B.slots_by_family(b)
    assert (a.search, a.sweeps, a.converged) == (b.search, b.sweeps, b.converged)
    np.testing.assert_allclose(a.loglik, b.loglik, rtol=1e-9)  # same inputs, same arithmetic


def test_read_only_inputs_are_accepted_and_left_unchanged():
    C, logpi, logpost = _terms(77)
    copies = [a.copy() for a in (C, logpi, logpost)]
    for a in (C, logpi, logpost):
        a.flags.writeable = False
    fitted = search.fit(C, logpi, logpost, ((0, 200),), max_sweeps=30)
    assert len(fitted.members) >= 1
    for a, b in zip((C, logpi, logpost), copies):
        np.testing.assert_array_equal(a, b)  # unchanged copies: exact
