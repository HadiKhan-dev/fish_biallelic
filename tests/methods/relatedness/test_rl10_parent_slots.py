"""rl10: parent-slot assignment: one assignment per open family per sweep (its first free slot), offers ranked by
gain and content, applied only above the log sample-count penalty, each sample used once per sweep, and the
sequenced-parent graph kept acyclic. For a one-member family the two directions of a parent-offspring pair tie and
the tie goes to content (the larger evidence rank), not to biology or input order."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness import search
from haplotype_reconstruction.science.relatedness.partition import _Partition
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl10")


def _trio_partition(rng, m=300):
    # samples 0, 1: sequenced parents; 2-5: their children
    _, gl, observed, p = B.simulate([None, None] + [(0, 1)] * 4, m, rng, missing=0.1)
    C, logpi, logpost = B.terms(gl, observed, p)
    part = _Partition(C, logpi, logpost)
    children = part.new_family([2, 3, 4, 5])
    part.new_family([0])
    part.new_family([1])
    return part, children


def test_one_assignment_per_family_first_free_slot_each_sample_once(rng):
    part, children = _trio_partition(rng)
    before = part.slots.copy()
    changed = search._assign_parents(part, float(np.log(part.N)))
    added = [(f, k) for f in part.live() for k in (0, 1) if before[f, k] == -1 and part.slots[f, k] >= 0]
    assert changed == len(added) >= 1
    assert len({f for f, _ in added}) == len(added)  # at most one new slot per family
    assigned = [int(part.slots[f, k]) for f, k in added]
    assert len(set(assigned)) == len(assigned)  # each sample fills at most one slot per sweep
    assert all(k == 0 for _, k in added)  # the first free slot
    assert int(part.slots[children, 0]) in (0, 1) and int(part.slots[children, 1]) == -1
    assert part.acyclic()


def test_no_assignment_at_or_below_the_penalty(rng):
    part, _ = _trio_partition(rng)
    assert search._assign_parents(part, 1e12) == 0
    assert (part.slots == -1).all()


def _ancestor_free(fitted):
    return all(x not in B.ancestors(fitted, x) for x in range(len(fitted.member_support)))


@pytest.mark.parametrize("seed", [41, 42, 43])
def test_fitted_slot_graph_is_acyclic_and_slots_are_not_members(seed):
    rng = np.random.default_rng(seed)
    pedigree = [None, None, (0, 1), (0, 1), (0, 1), None, (2, 5), (2, 5), (2, 5), None, (3, 9), (3, 9)]
    _, gl, observed, p = B.simulate(pedigree, 200, rng, missing=0.2)
    C, logpi, logpost = B.terms(gl, observed, p)
    fitted = search.fit(C, logpi, logpost, ((0, 200),), max_sweeps=30)
    assert _ancestor_free(fitted)
    for f, members in enumerate(fitted.members):
        slots = [int(s) for s in fitted.parents[f] if s >= 0]
        assert not set(slots) & set(int(i) for i in members)
        assert len(set(slots)) == len(slots)


@pytest.mark.parametrize("seed", [51, 52, 53, 54])
def test_parent_offspring_direction_follows_content(seed):
    rng = np.random.default_rng(seed)
    _, gl, observed, p = B.simulate([None, None, (0, 1)], 300, rng)
    keep = [0, 2]  # a sequenced parent and its child; the other parent is not sequenced
    C, logpi, logpost = B.terms(gl[keep], observed[keep], p)
    fitted = search.fit(C, logpi, logpost, ((0, 300),), max_sweeps=30)
    # two one-member families; exactly one names the other sample in a slot (the reverse would be a cycle)
    assert B.family_members(fitted) == {frozenset([0]), frozenset([1])}
    named = [(int(fitted.members[f][0]), int(s)) for f in range(2) for s in fitted.parents[f] if s >= 0]
    assert len(named) == 1
    from haplotype_reconstruction.science.relatedness.keys import _evidence_ranks

    ranks = _evidence_ranks(C)
    member, slot = named[0]
    assert ranks[slot] > ranks[member]  # the tied directions go to the larger evidence rank
