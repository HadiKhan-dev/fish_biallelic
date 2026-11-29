"""rl09: agglomeration of latent full-sib families: from one-member families, repeatedly merge the pair with the
largest full-sib gain, offered only when strictly positive and strictly above the half-sib link alternative."""

import itertools

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import search
from haplotype_reconstruction.science.relatedness.partition import _Partition
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl09")


def _reference_agglomeration(C, logpi):
    """Greedy agglomeration written from the documentation, with exact reference gains. Returns the partition and
    the smallest margin between the chosen gain and the runner-up at any step (a near tie would need the key rule)."""
    families = [[c] for c in range(len(C))]

    def ll(members):
        return B.family_loglik(C[members].sum(axis=0), logpi, logpi)

    margin = np.inf
    while True:
        offers = []
        for a, b in itertools.combinations(range(len(families)), 2):
            fa, fb = families[a], families[b]
            base = ll(fa) + ll(fb)
            full = ll(fa + fb) - base
            half = B.half_sib_loglik(C[fa].sum(axis=0), C[fb].sum(axis=0), logpi) - base
            if full > 0 and full > half:
                offers.append((full, a, b))
        if not offers:
            return {frozenset(f) for f in families}, margin
        offers.sort(reverse=True)
        if len(offers) > 1:
            margin = min(margin, offers[0][0] - offers[1][0])
        _, a, b = offers[0]
        families[a] = families[a] + families[b]
        del families[b]


@pytest.mark.parametrize("seed", [21, 22, 23, 24])
def test_agglomeration_agrees_with_the_greedy_reference(seed):
    rng = np.random.default_rng(seed)
    # weakly informative sibships (few sites, noisy calls) so that merges compete
    _, gl, observed, p = B.sibships([(9, 10)] * 3 + [(11, 12)] * 3 + [(13, 14)] * 3, 25, rng, error=0.3, missing=0.2)
    C, logpi, logpost = B.terms(gl, observed, p)
    want, margin = _reference_agglomeration(C, logpi)
    assert margin > 1e-4  # no near tie: the key rule does not decide this case
    part = _Partition(C, logpi, logpost)
    search._agglomerate(part)
    got = {frozenset(part.members[f]) for f in part.live()}
    assert got == want
    assert (part.slots[part.live()] == -1).all()  # agglomeration builds latent families only


def test_uninformative_cohort_stays_in_one_member_families():
    # All-neutral child terms: every full-sib gain is exactly 0 (log of probability sums equal to 1), which is not
    # strictly positive, so no merge is offered; no slot clears the log N penalty either.
    n, m = 6, 20
    C = np.zeros((n, m, 9))
    logpi = np.log(B.hardy_weinberg(np.full(m, 0.3)))
    logpost = np.broadcast_to(logpi, (n, m, 3)).copy()
    fitted = search.fit(C, logpi, logpost, ((0, m),), max_sweeps=30)
    assert B.family_members(fitted) == {frozenset([i]) for i in range(n)}
    assert (fitted.parents == -1).all()
    assert fitted.half_sib.shape == (0, 2)


@pytest.mark.parametrize("seed", [31, 32])
def test_informative_latent_sibships_are_recovered(seed):
    rng = np.random.default_rng(seed)
    _, gl, observed, p = B.sibships(B.TWO_SIBSHIPS, 300, rng, missing=0.1)
    C, logpi, logpost = B.terms(gl, observed, p)
    fitted = search.fit(C, logpi, logpost, ((0, 300),), max_sweeps=30)
    assert B.family_members(fitted) == {frozenset(range(5)), frozenset(range(5, 10))}
    assert (fitted.parents == -1).all()
