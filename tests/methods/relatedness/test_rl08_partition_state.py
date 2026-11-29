"""rl08: partition state: members in declared evidence-rank order, shared singleton sums copied before mutation,
join / leave / merge applied with the arithmetic that predicts them, snapshot and restore of complete family state."""

import numpy as np
import pytest

from haplotype_reconstruction.science.relatedness.partition import _Partition
from tests.methods.relatedness import _builders as B

pytestmark = pytest.mark.method_unit("rl08")


def _partition(rng, n=8, m=60):
    _, gl, observed, p = B.sibships([(8, 9)] * 4 + [(10, 11)] * 4, m, rng, missing=0.1)
    C, logpi, logpost = B.terms(gl, observed, p)
    return _Partition(C, logpi, logpost), C.copy()


def _check_sums_and_scores(part):
    for f in part.live():
        members = part.members[f]
        # member sums against an independent sum; O(10) nat terms, a few members: 1e-12 covers reassociation
        np.testing.assert_allclose(part.S[f], part.C[members].sum(axis=0), rtol=1e-9, atol=1e-10)
        u, v = part.slots[f]
        want = B.family_loglik(part.C[members].sum(axis=0), part.law(u), part.law(v))
        np.testing.assert_allclose(part.ll[f], want, rtol=1e-9, atol=1e-9)
        ranks = [int(part.evidence_rank[c]) for c in members]
        assert ranks == sorted(ranks, reverse=True)  # declared member order: decreasing evidence rank


def test_singletons_borrow_their_rows_and_mutation_copies_them(rng):
    part, original = _partition(rng)
    part.singletons()
    a, b = int(part.content_order[0]), int(part.content_order[1])
    part.move(b, int(part.of[a]))  # in-place update of a family whose sum was a's own row
    part.move(a, -1)
    # the caller's child terms are unchanged copies: exact
    np.testing.assert_array_equal(part.C, original)
    _check_sums_and_scores(part)


def test_join_and_leave_predictions_equal_the_realised_changes(rng):
    part, _ = _partition(rng)
    part.singletons()
    f = int(part.of[0])
    for c in (1, 2, 3):
        part.move(c, f)
    g = int(part.of[4])
    part.sync_pairs(np.array([g]), np.array([0]))
    predicted_join = part.join[g, 0]
    predicted_leave = part.leave_gain(0)
    before_f, before_g = part.ll[f], part.ll[g]
    part.move(0, g)
    # the same family expression evaluated before and after the move: below the 1e-6 nat decision tolerance
    np.testing.assert_allclose(part.ll[g] - before_g, predicted_join, rtol=0, atol=1e-9)
    np.testing.assert_allclose(part.ll[f] - before_f, predicted_leave, rtol=0, atol=1e-9)
    _check_sums_and_scores(part)


def test_merge_scores_the_union_with_the_given_slots(rng):
    part, _ = _partition(rng)
    f = part.new_family([0, 1, 2])
    g = part.new_family([3, 4])
    part.new_family([5])
    part.merge(f, g, np.array([5, -1]))
    assert sorted(part.members[f]) == [0, 1, 2, 3, 4] and not part.members[g]
    assert part.slots[f].tolist() == [5, -1]
    _check_sums_and_scores(part)


def test_snapshot_and_restore_recover_the_complete_state(rng):
    part, _ = _partition(rng)
    part.singletons()
    for c in (1, 2, 3):
        part.move(c, int(part.of[0]))
    state = part.snapshot(keep=True)
    members = [sorted(m) for m in part.members]
    slots, of, total = part.slots.copy(), part.of.copy(), part.total()
    part.move(5, int(part.of[0]))
    part.merge(int(part.of[6]), int(part.of[7]), np.array([-1, -1]))
    part.slots[int(part.of[4])] = (2, -1)
    part.restore(state)
    assert [sorted(m) for m in part.members] == members
    np.testing.assert_array_equal(part.slots, slots)
    np.testing.assert_array_equal(part.of, of)
    np.testing.assert_allclose(part.total(), total, rtol=1e-9)
    _check_sums_and_scores(part)
