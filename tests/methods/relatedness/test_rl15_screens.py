"""rl15: float32 gain screens with declared error bounds promote every near-best or undecided comparison to the exact
family score: the screen changes work, never the candidate universe or the acceptance cut-off."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import search
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.partition import _Partition
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl15")

# A screening allowance far beyond any gain: every screened comparison is undecided and evaluated exactly.
EXACT = FamilyParameters(screen_margin=1e12)


def _design(seed, sequenced):
    rng = np.random.default_rng(seed)
    if sequenced:
        pedigree = [None, None] + [(0, 1)] * 4 + [None, None] + [(6, 7)] * 3 + [None, (2, 11), (2, 11), (3, 11)]
        _, gl, observed, p = B.simulate(pedigree, 150, rng, error=0.1, missing=0.3)
    else:
        rows = [(12, 13)] * 4 + [(12, 14)] * 4 + [(15, 16)] * 4
        _, gl, observed, p = B.sibships(rows, 150, rng, error=0.1, missing=0.3)
    return B.terms(gl, observed, p)


@pytest.mark.parametrize("sequenced", [False, True])
@pytest.mark.parametrize("seed", [81, 82, 83])
def test_screened_fit_takes_the_decisions_of_the_exact_fit(seed, sequenced):
    C, logpi, logpost = _design(seed, sequenced)
    ranges = ((0, 75), (75, 150))
    screened = search.fit(C, logpi, logpost, ranges, max_sweeps=30)
    exact = search.fit(C, logpi, logpost, ranges, max_sweeps=30, parameters=EXACT)
    assert B.family_members(screened) == B.family_members(exact)
    assert B.slots_by_family(screened) == B.slots_by_family(exact)
    assert screened.search == exact.search and screened.sweeps == exact.sweeps
    np.testing.assert_array_equal(screened.half_sib, exact.half_sib)  # integer family pairs
    # support shares are sums of unit weights over exact decisions; gains are the same exact values
    np.testing.assert_allclose(screened.member_support, exact.member_support, rtol=0, atol=1e-10)
    np.testing.assert_allclose(screened.half_sib_gain, exact.half_sib_gain, rtol=1e-9)
    np.testing.assert_allclose(screened.loglik, exact.loglik, rtol=1e-9)


@pytest.mark.parametrize("seed", [84, 85])
def test_join_screen_estimates_lie_within_their_declared_error_bound(seed):
    C, logpi, logpost = _design(seed, True)
    part = _Partition(C, logpi, logpost)
    rng = np.random.default_rng(seed)
    order = rng.permutation(part.N)
    for chunk in np.array_split(order, 5):
        part.new_family([int(c) for c in chunk])
    live = part.live()
    part.slots[live[0]] = (int(part.members[live[1]][0]), -1)
    part.ll[live[0]] = part.score(live[0])
    part.sync_estimates(live)
    families = np.repeat(live, part.N)
    samples = np.tile(part.everyone, len(live))
    part.sync_pairs(families, samples)
    estimate = part.estimate[families, samples]
    exact = part.join[families, samples]
    bound = part.join_error(families, samples, estimate)
    assert np.all(np.abs(estimate - exact) <= bound)
