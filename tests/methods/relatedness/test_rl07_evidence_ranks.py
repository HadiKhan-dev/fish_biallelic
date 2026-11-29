"""rl07: evidence ranks (dense lexicographic ranks of complete child-evidence vectors, the earliest differing value
deciding), content keys and the declared gain-tie rules, so that results follow the data, not sample names or
input order."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness.keys import _evidence_ranks, _ranked, _top
from haplotype_reconstruction.science.relatedness.search import fit
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl07")


def _reference_ranks(C):
    """Dense ranks of the rows of C [N, ...] in lexicographic (row-major) order of their exact values."""
    rows = [tuple(row) for row in C.reshape(len(C), -1).tolist()]
    distinct = sorted(set(rows))
    return [distinct.index(row) for row in rows]


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_ranks_are_dense_lexicographic_over_the_complete_vector(seed):
    rng = np.random.default_rng(seed)
    # few distinct values, so prefixes collide and equal vectors occur
    C = rng.choice([-2.0, -1.0, 0.0], size=(12, 40, 9))
    C[5] = C[2]
    C[7] = C[2]
    C[9, :39] = C[1, :39]  # equal up to the last site
    assert _evidence_ranks(C).tolist() == _reference_ranks(C)


def test_earliest_difference_decides_beyond_one_comparison_chunk():
    C = np.zeros((3, 40, 9))  # 360 values per vector: beyond one 256-value chunk
    flat = C.reshape(3, -1)
    flat[2, 300] = 1.0
    assert _evidence_ranks(C).tolist() == [0, 0, 1]
    flat[0, 290] = 0.25  # The earlier value decides even though the later difference is larger.
    assert _evidence_ranks(C).tolist() == [2, 0, 1]
    flat[0, 290] = -0.25
    assert _evidence_ranks(C).tolist() == [0, 1, 2]


def test_top_takes_the_largest_key_within_the_tolerance_band():
    tolerance = 1e-6
    bound = 1.0 - tolerance
    gains = np.array([1.0, bound, bound - tolerance / 2, np.nan])
    # The constructed lower bound is inclusive. The third gain is outside the band by half its width.
    assert _top(gains, [0, 1, 2, 3], tolerance) == 1
    assert _top(gains, [5, 1, 9, 9], tolerance) == 0


def test_ranked_bands_are_anchored_at_each_run_head_and_do_not_chain():
    tolerance = 1e-6
    offers = [(0.0, 0), (-0.75 * tolerance, 2), (-1.5 * tolerance, 3)]
    # 0 and -0.75 tol tie (ordered by key, larger first); -1.5 tol is beyond the band anchored at 0
    assert _ranked(offers, key=lambda offer: offer[1], tolerance=tolerance) == [offers[1], offers[0], offers[2]]


def _design(rng):
    # a sequenced trio core (samples 0, 1 parents of 2-4), two latent sibships and two unrelated samples
    pedigree = [None, None, (0, 1), (0, 1), (0, 1)]
    pedigree += [None] * 4 + [(5, 6)] * 4 + [(7, 8)] * 4 + [None, None]
    genotypes, gl, observed, p = B.simulate(pedigree, 250, rng, missing=0.15)
    keep = [i for i in range(len(pedigree)) if i not in (5, 6, 7, 8)]  # parents 5-8 not sequenced
    return gl[keep], observed[keep], p


@pytest.mark.parametrize("seed", [11, 12])
def test_fit_is_equivariant_under_relabelling_the_samples(seed):
    rng = np.random.default_rng(seed)
    gl, observed, p = _design(rng)
    C, logpi, logpost = B.terms(gl, observed, p)
    n = len(C)
    base = fit(C, logpi, logpost, ((0, 120), (120, 250)), max_sweeps=30)
    perm = rng.permutation(n)  # new sample j is old sample perm[j]
    moved = fit(C[perm], logpi, logpost[perm], ((0, 120), (120, 250)), max_sweeps=30)
    back = {frozenset(int(perm[i]) for i in members) for members in moved.members}
    assert back == B.family_members(base)
    slots = {
        frozenset(int(perm[i]) for i in members): frozenset(int(perm[s]) for s in moved.parents[f] if s >= 0)
        for f, members in enumerate(moved.members)
    }
    assert slots == B.slots_by_family(base)
    # support shares are weighted counts of exact decisions (sums of unit weights): equal up to rounding
    np.testing.assert_allclose(moved.member_support, base.member_support[perm], rtol=0, atol=1e-10)
    np.testing.assert_allclose(moved.loglik, base.loglik, rtol=1e-9)
    assert moved.search == base.search
