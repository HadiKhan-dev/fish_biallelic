"""rl12: leaving with one kept parent slot. A member of a family with at least two members and a sequenced slot may
leave for a new one-member family whose first slot keeps one of the source family's sequenced samples and whose
second slot is latent; gain leave_gain(c) + loglik({c}; u, latent), applied only strictly above log N, rescored on
the current partition; no new ancestry; the second slot is offered only by ordinary assignment in the next sweep.

The fixture is the three-quarter-sib trap: children 7, 8 of (4, 5) and 9 of (4, 6), where 5 and 6 are full sibs,
start in one family with slots (4, 5); no single-sample move can free sample 9 because its other parent is not a
slot of any family it could join.
"""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import search
from haplotype_reconstruction.science.relatedness.partition import _Partition
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl12")

PEDIGREE = [None] * 4 + [(0, 1), (2, 3), (2, 3), (4, 5), (4, 5), (4, 6)]


def _trapped(seed):
    rng = np.random.default_rng(seed)
    _, gl, observed, p = B.simulate(PEDIGREE, 400, rng, p=0.35, error=0.01)
    C, logpi, logpost = B.terms(gl, observed, p)
    part = _Partition(C, logpi, logpost)
    for members, slots in [([7, 8, 9], [4, 5]), ([4], [0, 1]), ([5, 6], [2, 3])]:
        f = part.new_family(members)
        part.slots[f] = slots
        part.ll[f] = part.score(f)
    for q in range(4):
        part.new_family([q])
    return part


def _offers(part):
    """Every documented kept-slot offer (gain, member, kept sample) on the current partition."""
    out = []
    for f in part.live():
        if len(part.members[f]) >= 2 and (part.slots[f] >= 0).any():
            for c in part.members[f]:
                for u in part.slots[f]:
                    if u >= 0:
                        out.append((float(part.leave_gain(c) + part.singleton_slot_loglik(c, int(u))), int(c), int(u)))
    return out


@pytest.mark.parametrize("seed", [4153, 7])
def test_leave_with_kept_slot_frees_the_trapped_child(seed):
    part = _trapped(seed)
    penalty = float(np.log(part.N))
    before = part.total()
    gain, member, kept = max(_offers(part))
    assert (member, kept) == (9, 4) and gain > penalty
    assert search._split_moves(part, penalty) == 1
    # the objective rises by the documented gain: 1e-9 nats covers rescoring the same family sums
    np.testing.assert_allclose(part.total() - before, gain, rtol=0, atol=1e-9)
    assert sorted(part.members[part.of[7]]) == [7, 8] and part.slots[part.of[7]].tolist() == [4, 5]
    assert part.members[part.of[9]] == [9] and part.slots[part.of[9]].tolist() == [4, -1]
    assert part.acyclic()
    # the second slot is left latent by the move and filled by ordinary assignment in the next sweep
    search._assign_parents(part, penalty)
    assert set(part.slots[part.of[9]].tolist()) == {4, 6}


def test_singleton_slot_likelihood_is_the_documented_one_member_family():
    part = _trapped(4153)
    for c, u in [(9, 4), (7, 5), (8, 4)]:
        want = B.family_loglik(part.C[c], part.logpost[u], part.logpi)
        np.testing.assert_allclose(part.singleton_slot_loglik(c, u), want, rtol=1e-9, atol=1e-9)


def test_a_gain_equal_to_the_penalty_is_not_applied():
    part = _trapped(4153)
    best = max(_offers(part))[0]
    assert search._split_moves(part, best) == 0  # strictly above the penalty only
    assert part.members[part.of[9]] != [9]
