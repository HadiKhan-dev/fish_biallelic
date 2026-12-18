"""The exact tiny-family reference of the linked-child release.

``_exact_family.ExactFamily`` is the reference the switch-zone posteriors are measured against: every family member's
labels and sources summed jointly, each sample's reads counted once. These tests pin the reference itself: it equals
the explicit sum over every joint path, and it has the symmetry that makes a child's source a frame-dependent
quantity.
"""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose
import pytest

from tests.methods.phase import _exact_family as ef

ONE_PARENT_ONE_CHILD = [[-1, -1], [0, -1]]
ONE_PARENT_TWO_CHILDREN = [[-1, -1], [0, -1], [0, -1]]
TWO_PARENTS_ONE_CHILD = [[-1, -1], [-1, -1], [0, 1]]


def _draw(seed, par, S, W, depth=3.0, d_morgans=0.1, copy_rate=1.0):
    rng = np.random.default_rng(seed)
    return ef.draw_family(rng, par, S, W, np.full(len(par), depth), d_morgans, copy_rate)


@pytest.mark.parametrize(
    ("par", "S", "W", "seed"),
    [
        (ONE_PARENT_ONE_CHILD, 2, 3, 11),
        (ONE_PARENT_ONE_CHILD, 3, 3, 12),
        (ONE_PARENT_TWO_CHILDREN, 2, 2, 13),
        (TWO_PARENTS_ONE_CHILD, 2, 2, 14),
    ],
)
def test_exact_family_equals_the_sum_over_every_joint_path(par, S, W, seed):
    fam = _draw(seed, par, S, W)
    exact = ef.ExactFamily(fam)
    for c in range(fam.N):
        for t in range(W):
            pair, states = exact.loso(c, t)
            brute_pair, brute_states = ef.brute_force_loso(fam, c, t)
            # Two summation orders of one finite sum of positive terms (messages against explicit path weights):
            # they differ by accumulated rounding only, far below 1e-9 of a probability.
            assert_allclose(pair, brute_pair, rtol=1e-9, atol=1e-10)
            assert_allclose(states, brute_states, rtol=1e-9, atol=1e-10)
            assert_allclose(pair.sum(), 1.0, rtol=1e-9, atol=1e-10)


def test_exact_family_slot_laws_are_probability_laws():
    fam = _draw(21, ONE_PARENT_ONE_CHILD, 3, 4, d_morgans=[0.02, 0.1, 0.3])
    laws = ef.slot_matrices(fam)
    # Rows of a transition matrix and an initial law sum to one up to rounding of a handful of additions.
    assert_allclose(laws["free"].sum(axis=2), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(laws["linked"].sum(axis=2), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(laws["init_free"].sum(), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(laws["init_linked"].sum(), 1.0, rtol=1e-9, atol=1e-10)


def test_exact_source_of_a_child_has_no_frame_without_a_pin():
    """Exchanging an unlinked parent's homologues together with its children's sources leaves the joint unchanged:
    the parent's exact pair posterior is symmetric and each child's two copy states are equally probable, whatever the
    reads. A pin on the parent's ordered pair at one site fixes the frame and the sources separate."""
    fam = _draw(31, ONE_PARENT_TWO_CHILDREN, 2, 4, depth=6.0)
    exact = ef.ExactFamily(fam)
    for t in range(fam.W):
        parent_pair, _ = exact.posterior(0, t, own_site=True)
        # Mirror-image configurations carry equal weight; the two sums pair them in a different order.
        assert_allclose(parent_pair, parent_pair.T, rtol=1e-9, atol=1e-10)
        for c in (1, 2):
            _, states = exact.loso(c, t)
            assert_allclose(states[0], states[1], rtol=1e-9, atol=1e-10)
    mask = np.zeros((2, 2))
    mask[0, 1] = 1.0
    pinned = ef.ExactFamily(fam, pins=((0, 0, mask),))
    pair, _ = pinned.posterior(0, 0, own_site=True)
    # The finite sum over all supported paths can accumulate rounding although the pin excludes every other pair.
    assert_allclose(pair, mask, rtol=1e-9, atol=1e-10)
