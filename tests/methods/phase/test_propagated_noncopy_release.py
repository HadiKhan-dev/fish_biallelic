"""Noncopy support propagates through pedigree chains and affects only local phase."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.phase import AgreedRelease
from haplotype_reconstruction.science.phase.agreement import high_noncopy, withhold_local_phase


def test_support_requires_both_solves_and_reaches_a_grandchild_on_the_matching_track():
    model = SimpleNamespace(N=3, B=5, order=(0, 1, 2), par=np.array([[-1, -1], [0, -1], [1, -1]]))
    normal = [SimpleNamespace(chain=np.zeros((2, 2, 5), dtype=float)) for _ in range(3)]
    mirror = [SimpleNamespace(chain=np.zeros((2, 2, 5), dtype=float)) for _ in range(3)]
    for view, bins in ((normal, slice(1, 4)), (mirror, slice(2, 5))):
        view[1].chain[0, 0] = 0.99
        view[1].chain[0, 0, bins] = 0.13
        view[2].chain[0, 0] = 0.99
        # This bin copies the unaffected parent track, despite noncopy support on the other track.
        view[2].chain[0, :, 3] = [0.0, 0.99]
    report = high_noncopy((model, model), (normal, mirror), 0.70)
    assert_array_equal(report, [[False] * 5, [False, False, True, True, False], [False, False, True, False, False]])


@pytest.mark.parametrize("break_inside", [False, True])
def test_bounded_opposite_phase_is_withheld_only_within_one_supported_frame(break_inside):
    bins = np.repeat(np.arange(6), 2)
    out = np.repeat([[0, 1]], len(bins), axis=0).astype(np.int8)
    out[4:6] = [1, 0]
    calls = out.copy()
    agreed = AgreedRelease(calls, np.zeros(len(bins), dtype=bool), np.array([0]),
                           np.ones((2, len(bins)), dtype=np.float32))
    # The painting's track 0 carries allele 0 everywhere: the order is reversed (1) where the call starts with 1.
    parity = (calls[:, 0] != 0).astype(np.int8)
    high = np.array([False, False, True, True, False, False])
    cuts = np.array([4], dtype=np.int64) if break_inside else np.empty(0, dtype=np.int64)
    withhold_local_phase(agreed, high, bins, cuts, lambda value: parity)
    mask = (not break_inside) & (bins == 2)
    assert_array_equal(agreed.undetermined, mask)
    assert_array_equal(agreed.calls, out)
    assert_array_equal(agreed.scores[0], np.ones(len(bins)))  # genotype score is unchanged
    assert_array_equal(agreed.scores[1], np.where(mask, -1.0, 1.0))


def _parity_painting(decoded, pairs, masses, alleles, member_ids=None, member_sets=((), (0,), (1,), (2,))):
    """One sample, one bin per site: decoded path [2, L], stored pairs [L, P, 2] / masses [L, P], panel alleles of
    three singleton states A, B, C (rows 0-2) at L sites."""
    L = len(alleles[0])
    states = SimpleNamespace(classes=((0,), (1,), (2,)), n_states=4)
    return SimpleNamespace(
        states=states, paths=np.asarray(decoded, dtype=np.int8)[None],
        pair_states=np.asarray(pairs, dtype=np.uint8)[None], pair_masses=np.asarray(masses, dtype=np.float32)[None],
        panel_inference=np.asarray(alleles, dtype=np.int8),
        member_ids=np.zeros((1, 2, L), np.int32) if member_ids is None else np.asarray(member_ids, np.int32)[None],
        member_sets=member_sets,
    )


def test_paint_parity_takes_the_order_of_the_posterior_majority():
    """The painting's allele order at a phased heterozygote is read from its label posterior: each stored pair is
    placed on the decoded tracks by the order that keeps more of the decoded pair, and the site takes the order with a
    strict majority of the whole mass. A pair that shares no state with the decoded pair, or keeps as much of it
    either way, is unplaced; incomparable pairs (equal or unknown alleles) and the remainder count against both."""
    from haplotype_reconstruction.science.phase.inputs import _state_alleles
    from haplotype_reconstruction.science.phase.painting_inputs import paint_parity

    A, B, C = 0, 1, 2
    alleles = [[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 1, 1]]  # rows A, B, C at five sites
    decoded = [[A, A, A, A, B], [B, B, B, B, A]]
    pairs = [
        [(A, B), (A, C)],   # 0.6 (A,B) -> A on track 0; 0.3 (A,C) -> A on track 0: order 0 with 0.9
        [(A, B), (A, C)],   # site 1: C carries allele 0 like A, so (A,C) is incomparable: 0.4 only -> none
        [(A, B), (B, C)],   # (B,C) keeps B on track 1, C goes to track 0 (allele 0): order 0 with 0.95
        [(A, B), (C, C)],   # (C,C) shares no state: unplaced; 0.45 alone -> none
        [(A, B), (A, C)],   # decoded (B,A): (A,B) placed as B|A -> track 0 allele 1 -> order 1 with 0.7
    ]
    masses = [[0.6, 0.3], [0.4, 0.5], [0.4, 0.55], [0.45, 0.5], [0.7, 0.1]]
    painting = _parity_painting(decoded, pairs, masses, alleles)
    calls = np.repeat([[0, 1]], 5, axis=0).astype(np.int8)
    states = _state_alleles(painting.states, painting.panel_inference, 4)
    got = paint_parity(painting, 0, calls, np.zeros(5, bool), np.arange(5), np.arange(5), states)
    assert got.tolist() == [0, -1, 0, -1, 1]
    # an unphased or homozygous call has no order
    calls[0] = (1, 1)
    undetermined = np.array([False, False, True, False, False])
    got = paint_parity(painting, 0, calls, undetermined, np.arange(5), np.arange(5), states)
    assert got.tolist() == [-1, -1, -1, -1, 1]


def test_paint_parity_without_pair_masses_reads_the_released_singletons():
    """A product without the label posterior keeps the released singleton tracks (hand-built inputs)."""
    from haplotype_reconstruction.science.phase.painting_inputs import paint_parity

    alleles = [[0, 0], [1, 1], [1, 0]]
    painting = _parity_painting([[0, 0], [1, 1]], [[(0, 1)]] * 2, [[1.0]] * 2, alleles,
                                member_ids=[[1, 1], [2, 0]])
    painting.paths = None
    calls = np.array([[1, 0], [0, 1]], dtype=np.int8)
    got = paint_parity(painting, 0, calls, np.zeros(2, bool), np.arange(2), np.arange(2), None)
    assert got.tolist() == [1, -1]  # site 1: track 1 released no singleton
