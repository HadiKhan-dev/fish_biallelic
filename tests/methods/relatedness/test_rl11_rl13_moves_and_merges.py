"""rl11 (best-improvement single-sample moves), rl12 (content-order moves) and rl13 (one merge per sweep).

A search stops when a sweep changes nothing, so a converged fit admits no single-sample move (to another valid
family or a new one-member family) and no compatible merge that gains more than the tolerance; at most one merge
is accepted per sweep, and a merge's gain must exceed the tolerance strictly.
"""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import search
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.partition import _Partition
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl11", "rl12", "rl13")

TOLERANCE = FamilyParameters().gain_tolerance
# Reference gains are recomputed independently; allow summation-order drift well below the 1e-6 nat tolerance.
SLACK = 1e-7


def _fitted(seed, design):
    rng = np.random.default_rng(seed)
    if design == "latent":
        rows = [(12, 13)] * 4 + [(12, 14)] * 4 + [(15, 16)] * 4
        _, gl, observed, p = B.sibships(rows, 60, rng, error=0.15, missing=0.3)
    else:
        pedigree = [None, None] + [(0, 1)] * 3 + [None, None] + [(5, 6)] * 4 + [None, (2, 11), (2, 11)]
        _, gl, observed, p = B.simulate(pedigree, 60, rng, error=0.15, missing=0.3)
    C, logpi, logpost = B.terms(gl, observed, p)
    fitted = search.fit(C, logpi, logpost, ((0, 60),), max_sweeps=30)
    return C, logpi, logpost, fitted


def _ll(C, logpi, logpost, members, slots):
    u, v = slots
    S = C[list(members)].sum(axis=0)
    return B.family_loglik(S, logpi if u < 0 else logpost[u], logpi if v < 0 else logpost[v])


@pytest.mark.parametrize("design", ["latent", "sequenced"])
@pytest.mark.parametrize("seed", [61, 62, 63])
def test_converged_fit_admits_no_improving_move(seed, design):
    C, logpi, logpost, fitted = _fitted(seed, design)
    assert fitted.converged
    families = [list(map(int, m)) for m in fitted.members]
    slots = [tuple(int(s) for s in fitted.parents[f]) for f in range(len(families))]
    current = [_ll(C, logpi, logpost, m, s) for m, s in zip(families, slots)]
    family_of = {c: f for f, m in enumerate(families) for c in m}
    for c in range(len(C)):
        f = family_of[c]
        rest = families[f][:]
        rest.remove(c)
        leave = (_ll(C, logpi, logpost, rest, slots[f]) if rest else 0.0) - current[f]
        alone = _ll(C, logpi, logpost, [c], (-1, -1))
        assert leave + alone <= TOLERANCE + SLACK, (c, "alone")
        for g, members in enumerate(families):
            named = {s for s in slots[g] if s >= 0}
            # not its own family, nor one it is a slot sample of, nor one whose slot samples descend from it
            if g == f or c in named or any(c in B.ancestors(fitted, s) | {s} for s in named):
                continue
            join = _ll(C, logpi, logpost, members + [c], slots[g]) - current[g]
            assert leave + join <= TOLERANCE + SLACK, (c, g)


@pytest.mark.parametrize("design", ["latent", "sequenced"])
@pytest.mark.parametrize("seed", [61, 62, 63])
def test_converged_fit_admits_no_improving_latent_merge(seed, design):
    C, logpi, logpost, fitted = _fitted(seed, design)
    latent = [list(map(int, fitted.members[f])) for f in range(len(fitted.members)) if (fitted.parents[f] < 0).all()]
    for a in range(len(latent)):
        for b in range(a + 1, len(latent)):
            fa, fb = latent[a], latent[b]
            base = _ll(C, logpi, logpost, fa, (-1, -1)) + _ll(C, logpi, logpost, fb, (-1, -1))
            full = _ll(C, logpi, logpost, fa + fb, (-1, -1)) - base
            half = B.half_sib_loglik(C[fa].sum(axis=0), C[fb].sum(axis=0), logpi) - base
            # a merge is offered when its full-sib gain exceeds the tolerance and beats the half-sib link
            assert not (full > TOLERANCE + SLACK and full > half + SLACK), (fa, fb, full, half)


def test_one_merge_per_sweep(rng):
    # four latent sibships split in halves: several merges have large gains, one call merges one pair
    _, gl, observed, p = B.sibships([(8, 9)] * 4 + [(10, 11)] * 4, 300, rng)
    C, logpi, logpost = B.terms(gl, observed, p)
    part = _Partition(C, logpi, logpost)
    for members in ([0, 1], [2, 3], [4, 5], [6, 7]):
        part.new_family(members)
    assert search._merge_one(part) == 1
    assert len(part.live()) == 3
    merged = [sorted(part.members[f]) for f in part.live() if len(part.members[f]) == 4]
    assert merged in ([[0, 1, 2, 3]], [[4, 5, 6, 7]])
    assert search._merge_one(part) == 1 and len(part.live()) == 2
    assert search._merge_one(part) == 0  # the two true sibships do not merge


def test_a_merge_gain_of_zero_is_not_accepted():
    # all-neutral terms: every merge gain is exactly 0, not strictly above the tolerance
    m = 10
    C = np.zeros((4, m, 9))
    logpi = np.log(B.hardy_weinberg(np.full(m, 0.4)))
    part = _Partition(C, logpi, np.broadcast_to(logpi, (4, m, 3)).copy())
    part.singletons()
    assert search._merge_one(part) == 0
    assert len(part.live()) == 4
