"""rl17: member support and parent-slot support. On each nonempty support unit a member's stay likelihood is
compared with every other family (except those it is a slot sample of) and a new one-member family; each named slot
with its latent replacement. Strict wins (beyond the tolerance) are weighted by the unit's working Morgans and
divided by the total: Morgan-weighted shares. Latent-slot support is missing (NaN); a latent one-member family is
exactly its member alone, a tie, so it scores 0."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import search
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl17")

TOLERANCE = FamilyParameters().gain_tolerance


def _reference_support(C, logpi, logpost, fitted, ranges, weights):
    families = [list(map(int, m)) for m in fitted.members]
    slots = [tuple(int(s) for s in fitted.parents[f]) for f in range(len(families))]
    family_of = {c: f for f, m in enumerate(families) for c in m}
    n = len(C)
    hits, parent_hits, total = np.zeros(n), np.zeros((len(families), 2)), 0.0

    def ll(members, pair, lo, hi):
        S = C[members, lo:hi].sum(axis=0)
        u, v = pair
        return B.family_loglik(S, (logpi if u < 0 else logpost[u])[lo:hi], (logpi if v < 0 else logpost[v])[lo:hi])

    def blocked_families(sample):
        """Families descending from ``sample`` through parent-slot edges (matching Partition.blocked_for / support.py)."""
        reached = {sample}
        blocked = set()
        queue = [sample]
        while queue:
            u = queue.pop()
            for g, pair in enumerate(slots):
                if g not in blocked and u in pair:
                    blocked.add(g)
                    for child in families[g]:
                        if child not in reached:
                            reached.add(child)
                            queue.append(child)
        return blocked

    blocked_by_sample = [blocked_families(c) for c in range(n)]

    for (lo, hi), w in zip(ranges, weights):
        if hi <= lo:
            continue
        total += w
        llk = [ll(m, s, lo, hi) for m, s in zip(families, slots)]
        for c in range(n):
            f = family_of[c]
            rest = [x for x in families[f] if x != c]
            stay = llk[f] - (ll(rest, slots[f], lo, hi) if rest else 0.0)
            elsewhere = ll([c], (-1, -1), lo, hi)
            for g, members in enumerate(families):
                if g != f and g not in blocked_by_sample[c]:
                    elsewhere = max(elsewhere, ll(members + [c], slots[g], lo, hi) - llk[g])
            hits[c] += w * (stay > elsewhere + TOLERANCE)
        for f, (u, v) in enumerate(slots):
            for k, latent in ((0, (-1, v)), (1, (u, -1))):
                if slots[f][k] >= 0:
                    parent_hits[f, k] += w * (llk[f] > ll(families[f], latent, lo, hi) + TOLERANCE)
    parent = np.where(fitted.parents >= 0, parent_hits / total, np.nan)
    return hits / total, parent


def _fit(seed, ranges, weights):
    rng = np.random.default_rng(seed)
    pedigree = [None, None] + [(0, 1)] * 4 + [None, None] + [(6, 7)] * 3 + [None, (2, 11), (2, 11), None]
    _, gl, observed, p = B.simulate(pedigree, 160, rng, error=0.05, missing=0.4)
    keep = [i for i in range(len(pedigree)) if i not in (6, 7)]
    C, logpi, logpost = B.terms(gl[keep], observed[keep], p)
    return C, logpi, logpost, search.fit(C, logpi, logpost, ranges, weights, max_sweeps=30)


@pytest.mark.parametrize("seed", [101, 102, 103])
def test_support_shares_agree_with_the_documented_comparison(seed):
    ranges = ((0, 20), (20, 60), (60, 70), (70, 160))
    weights = (0.25, 1.0, 0.1, 2.0)
    C, logpi, logpost, fitted = _fit(seed, ranges, weights)
    member, parent = _reference_support(C, logpi, logpost, fitted, ranges, weights)
    # shares are sums of the given weights over exact decisions, divided once: equal up to rounding
    np.testing.assert_allclose(fitted.member_support, member, rtol=0, atol=1e-10)
    np.testing.assert_allclose(fitted.parent_support, parent, rtol=0, atol=1e-10, equal_nan=True)
    assert (fitted.parents >= 0).any()  # the case has parent slots to support


def test_shares_are_morgan_weighted_and_latent_slots_are_missing():
    ranges = ((0, 40), (40, 80), (80, 120), (120, 160))
    C, logpi, logpost, equal = _fit(104, ranges, None)
    possible = {0.0, 0.25, 0.5, 0.75, 1.0}  # equal weights: counts of four units over four
    assert set(np.round(equal.member_support, 12)) <= possible
    weighted = search.fit(C, logpi, logpost, ranges, (1.0, 2.0, 3.0, 4.0), max_sweeps=30)
    allowed = {round(sum(w for w, b in zip((1, 2, 3, 4), bits) if b) / 10, 12)
               for bits in np.ndindex(2, 2, 2, 2)}
    assert set(np.round(weighted.member_support, 12)) <= allowed
    assert np.isnan(weighted.parent_support[weighted.parents < 0]).all()
    named = weighted.parent_support[weighted.parents >= 0]
    assert np.all((named >= 0) & (named <= 1))


def test_a_latent_one_member_family_scores_zero():
    # an unrelated sample alone: its stay likelihood is exactly its alone likelihood, a tie, never a win
    rng = np.random.default_rng(105)
    _, gl, observed, p = B.sibships([(6, 7)] * 5 + [(8, 9)], 200, rng)
    C, logpi, logpost = B.terms(gl, observed, p)
    fitted = search.fit(C, logpi, logpost, ((0, 100), (100, 200)), max_sweeps=30)
    lone = [int(m[0]) for f, m in enumerate(fitted.members) if len(m) == 1 and (fitted.parents[f] < 0).all()]
    assert 5 in lone
    assert fitted.member_support[5] == 0.0  # no unit is counted (a sum of no weights)
    in_family = [i for i in range(5)]
    assert np.all(fitted.member_support[in_family] > 0.5)
