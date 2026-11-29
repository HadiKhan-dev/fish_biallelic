"""rl18 (accretion): final half-sib links. Pairs of entirely latent families are enumerated after the retained fit
and links strictly above the log sample-count threshold are reported with their gains; the same pair need not win a
full-sib comparison; links are reported also for fits stopped by a sweep budget."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import search
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl18")


def _half_sibs(seed, m=300):
    # children 0-3 of (u, v) and 4-7 of (u, w), with u, v, w not sequenced; 8-9 an unrelated sibship
    rng = np.random.default_rng(seed)
    _, gl, observed, p = B.sibships([(10, 11)] * 4 + [(10, 12)] * 4 + [(13, 14)] * 2, m, rng, missing=0.1)
    return B.terms(gl, observed, p)


def _reference_links(C, logpi, fitted):
    penalty = np.log(len(C))
    latent = [f for f in range(len(fitted.members)) if (fitted.parents[f] < 0).all()]
    out = {}
    for i, f in enumerate(latent):
        for g in latent[i + 1:]:
            SF, SG = C[fitted.members[f]].sum(axis=0), C[fitted.members[g]].sum(axis=0)
            gain = (B.half_sib_loglik(SF, SG, logpi) - B.family_loglik(SF, logpi, logpi)
                    - B.family_loglik(SG, logpi, logpi))
            out[(f, g)] = gain
    return {pair: gain for pair, gain in out.items() if gain > penalty}, out


@pytest.mark.parametrize("seed", [111, 112, 113])
def test_half_sib_families_are_linked_not_merged(seed):
    C, logpi, logpost = _half_sibs(seed)
    fitted = search.fit(C, logpi, logpost, ((0, 300),), max_sweeps=30)
    assert {frozenset(range(4)), frozenset(range(4, 8))} <= B.family_members(fitted)
    linked = {frozenset(map(int, fitted.members[f])) | frozenset(map(int, fitted.members[g]))
              for f, g in fitted.half_sib}
    assert frozenset(range(8)) in linked
    assert len(fitted.half_sib) == len(fitted.half_sib_gain)


@pytest.mark.parametrize("seed", [111, 114])
def test_links_and_gains_agree_with_the_reference(seed):
    C, logpi, logpost = _half_sibs(seed)
    fitted = search.fit(C, logpi, logpost, ((0, 300),), max_sweeps=30)
    want, every = _reference_links(C, logpi, fitted)
    got = {(int(f), int(g)): float(x) for (f, g), x in zip(fitted.half_sib, fitted.half_sib_gain)}
    assert set(got) == set(want)
    for pair in got:
        # the same three family terms summed in another order: 1e-9 relative
        np.testing.assert_allclose(got[pair], want[pair], rtol=1e-9)
    penalty = np.log(len(C))
    assert all(abs(x - penalty) > 1e-6 for x in every.values())  # no pair sits at the threshold
    assert all(x > penalty for x in got.values())


def test_families_with_a_sequenced_slot_are_never_linked():
    rng = np.random.default_rng(115)
    pedigree = [None, None, (0, 1), (0, 1), (0, 1), None, (0, 5), (0, 5), (0, 5)]
    _, gl, observed, p = B.simulate(pedigree, 300, rng)
    C, logpi, logpost = B.terms(gl, observed, p)
    fitted = search.fit(C, logpi, logpost, ((0, 300),), max_sweeps=30)
    for f, g in fitted.half_sib:
        assert (fitted.parents[f] < 0).all() and (fitted.parents[g] < 0).all()


def test_links_are_reported_after_a_budget_stopped_fit():
    C, logpi, logpost = _half_sibs(116)
    capped = search.fit(C, logpi, logpost, ((0, 300),), max_sweeps=1)
    want, _ = _reference_links(C, logpi, capped)
    got = {(int(f), int(g)) for f, g in capped.half_sib}
    assert got == set(want)
