"""FP11: painting tie boundaries.

Compares direct vs swapped continuation across consecutive painting chunks by the lexicographic pair
(label_changes, allele_visible_changes). Everything except strictly better direct continuation is a tie boundary.
Maps to the next site's bin and retains only internal bins of samples with NO linked parent (even one parent
disables this free-sample rule)."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.contracts.phase import (
    PhaseBins,
    PhasePainting,
    PhaseStates,
    PhaseTransitions,
)
from haplotype_reconstruction.science.phase.painting_inputs import tie_boundaries, tie_break_bins

pytestmark = pytest.mark.method_unit("fp11")


def _painting(member_ids, member_sets, *, local_keys=None, eligible=None, n_classes=4, bins_bp=(100, 200, 300, 400)):
    """Build a minimal PhasePainting with arbitrary per-bin member_ids [N, 2, B] and local_keys [B, S]."""
    member_ids = np.asarray(member_ids, dtype=np.int32)
    N, _, B = member_ids.shape
    S = n_classes + 1
    edges = np.asarray(bins_bp, dtype=np.int64)
    assert len(edges) == B + 1
    positions = np.arange(edges[0], edges[-1], 10, dtype=np.int64)
    starts = np.searchsorted(positions, edges[:-1])
    stops = np.searchsorted(positions, edges[1:])
    centers = (edges[:-1] + edges[1:]) / 2.0
    if local_keys is None:
        local_keys = np.tile(np.arange(S, dtype=np.int32), (B, 1))
    if eligible is None:
        eligible = np.ones(N, dtype=bool)
    states = PhaseStates(
        positions,
        np.zeros((n_classes, len(positions)), dtype=np.int8),
        tuple((r,) for r in range(n_classes)),
        np.full(len(positions), 0.5),
        S,
    )
    return (
        PhasePainting(
            states,
            PhaseBins(starts, stops, centers, edges),
            PhaseTransitions(np.full(max(0, B - 1), 1e-15), np.full(S, 1.0 / S), 0.0),
            np.asarray(local_keys, dtype=np.int32),
            np.asarray(eligible, dtype=bool),
            member_ids.copy(),
            member_ids.copy(),
            np.zeros((N, 2, B), dtype=np.uint8),
            member_ids,
            tuple(member_sets),
            None,
            0.005,
            -50.0,
            np.arange(B, dtype=np.int64),
            sample_ids=tuple(f"s{i}" for i in range(N)),
            panel_inference=np.zeros((n_classes, len(positions)), dtype=np.int8),
        ),
        positions,
    )


def test_lexicographic_direct_vs_swapped_continuation_cases():
    """Verify exact (label_changes, allele_visible_changes) tie rule across chunk transitions."""
    # member_sets: 0=(), 1=(0,), 2=(1,), 3=(2,), 4=(3,), 5=(0, 2)
    msets = ((), (0,), (1,), (2,), (3,), (0, 2))
    # 5 samples, 2 bins [100, 200) and [200, 300), chunk boundary at 200 bp (site index 10 -> boundary 9).
    mids = np.array(
        [
            # s0: (0, 1) -> (0, 2): direct (1, 1) < crossed (2, 2) -> NOT a tie
            [[1, 1], [2, 3]],
            # s1: (0, 1) -> (2, 3): direct (2, 2) == crossed (2, 2) -> TIE
            [[1, 3], [2, 4]],
            # s2: (0, 1) -> (1, 0): direct (2, 2) > crossed (0, 0) -> TIE (direct not strictly better)
            [[1, 2], [2, 1]],
            # s3: (0, 1) -> (2, 3) with local allele equivalence between class 0 and class 2 (same local key in bin 1)
            # -> direct (2, 1) < crossed (2, 2) -> NOT a tie (allele-visible tiebreak saves direct!)
            [[1, 3], [2, 4]],
            # s4: (0, 1) -> ((0,2), ()): track 0 intersects -> direct (1, 1) < crossed (2, 2) -> NOT a tie
            [[1, 5], [2, 0]],
        ],
        dtype=np.int32,
    )
    # Give s3 its own painting with shared local_key between class 0 and class 2 at bin 1.
    p_plain, pos = _painting(mids[[0, 1, 2, 4]], msets, bins_bp=(100, 200, 300))
    got_plain = tie_boundaries((p_plain,), pos, range(4))
    boundary_idx = int(np.searchsorted(pos, 200, side="left")) - 1
    assert got_plain[0].tolist() == []  # s0: direct (1, 1) < crossed (2, 2)
    assert got_plain[1].tolist() == [boundary_idx]  # s1: direct (2, 2) == crossed (2, 2)
    assert got_plain[2].tolist() == [boundary_idx]  # s2: direct (2, 2) > crossed (0, 0)
    assert got_plain[3].tolist() == []  # s4: intersecting member set (0,) & (0, 2)

    # Allele-visible tiebreak via shared local key < n_classes breaks label-change tie for direct.
    lk = np.array([[0, 1, 2, 3, 4], [0, 1, 0, 3, 4]], dtype=np.int32)  # class 2 shares key 0 with class 0 in bin 1
    p_eq, pos_eq = _painting(mids[3:4], msets, local_keys=lk, bins_bp=(100, 200, 300))
    assert tie_boundaries((p_eq,), pos_eq, range(1))[0].tolist() == []

    # If the shared key is >= n_classes (BACKGROUND), it does NOT count as allele-visible continuity -> TIE.
    lk_bg = np.array([[0, 1, 2, 3, 4], [4, 1, 4, 3, 4]], dtype=np.int32)
    p_bg, pos_bg = _painting(mids[3:4], msets, local_keys=lk_bg, bins_bp=(100, 200, 300))
    assert tie_boundaries((p_bg,), pos_bg, range(1))[0].tolist() == [boundary_idx]


def test_unknown_pair_tie_and_ineligible_or_empty_painting():
    """() -> () is (0, 0) on both direct and crossed -> tie; ineligible sample and empty painting emit no ties."""
    msets = ((), (0,), (1,))
    # s0: ((), (0,)) -> ((), (1,)) => direct: (0,0)+(1,1)=(1,1), crossed: (1,1)+(1,1)=(2,2) -> NOT a tie
    # s1: ((0,), ()) -> ((), (1,)) => direct: (1,1)+(1,1)=(2,2), crossed: (1,1)+(0,0)=(1,1) -> TIE
    # s2: ineligible with double switch -> NO tie
    mids = np.array(
        [
            [[0, 0], [1, 2]],
            [[1, 0], [0, 2]],
            [[1, 2], [2, 1]],
        ],
        dtype=np.int32,
    )
    p, pos = _painting(mids, msets, eligible=[True, True, False], bins_bp=(100, 200, 300))
    got = tie_boundaries((p,), pos, range(3))
    boundary_idx = int(np.searchsorted(pos, 200, side="left")) - 1
    assert got[0].tolist() == []
    assert got[1].tolist() == [boundary_idx]
    assert got[2].tolist() == []

    # Empty painting (edges length <= 1) is ignored cleanly.
    empty = PhasePainting(
        PhaseStates(np.empty(0, dtype=np.int64), np.empty((1, 0), dtype=np.int8), ((0,),), np.empty(0), 2),
        PhaseBins(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0), np.array([100], dtype=np.int64)),
        PhaseTransitions(np.empty(0), np.full(2, 0.5), 0.0),
        np.empty((0, 2), dtype=np.int32),
        np.array([True]),
        np.empty((1, 2, 0), dtype=np.int32),
        np.empty((1, 2, 0), dtype=np.int32),
        np.empty((1, 2, 0), dtype=np.uint8),
        np.empty((1, 2, 0), dtype=np.int32),
        ((),),
        None,
        0.005,
        -50.0,
        np.empty(0, dtype=np.int64),
        sample_ids=("s0",),
        panel_inference=np.empty((1, 0), dtype=np.int8),
    )
    assert tie_boundaries((empty,), pos, range(1))[0].tolist() == []


def test_tie_break_bins_retains_internal_bins_only_for_unlinked_samples():
    """A sample with one released parent (slot 0 or slot 1) does NOT receive the free-sample tie rule;
    boundary maps to positions[index + 1]'s bin and drops non-internal bins (0 or >= n_bins)."""
    msets = ((), (0,), (1,), (2,), (3,))
    # 3 samples all having the same double switch at bin 1 (200 bp) and bin 2 (300 bp).
    row = [[1, 3, 1], [2, 4, 2]]
    mids = np.array([row, row, row], dtype=np.int32)
    p, pos = _painting(mids, msets, bins_bp=(100, 200, 300, 400))
    # s0: unlinked (-1, -1); s1: one parent on slot 0 (0, -1); s2: one parent on slot 1 (-1, 0).
    parents = np.array([[-1, -1], [0, -1], [-1, 0]], dtype=np.int64)
    got = tie_break_bins((p,), pos, parents, p.bins.edges)
    assert got == ({1, 2}, set(), set())

    # Boundary whose next site lands in bin 0 (not internal) is filtered out.
    forced_boundaries = {0: np.array([0], dtype=np.int64), 1: np.empty(0, dtype=np.int64), 2: np.empty(0, dtype=np.int64)}
    got_noninternal = tie_break_bins((p,), pos, parents, p.bins.edges, boundaries=forced_boundaries)
    assert got_noninternal == (set(), set(), set())


# ------------------------------------------------------------------------------------ guarded abstention gaps (4.34)
# Three one-site bins at 10, 20, 30 bp; four singleton classes A-D (class k = row k, member id k + 1) and BACKGROUND.
_A, _B, _C, _D = 0, 1, 2, 3
_NAMED, _LOW = 2, 1


def _gap_painting(classes, status, decoded):
    """PhasePainting of one sample: released classes [2, 3] (-1 abstained), statuses [2, 3] and the decoded path."""
    classes = np.asarray(classes, dtype=np.int32)
    status = np.asarray(status, dtype=np.uint8)
    members = np.where(classes >= 0, classes + 1, 0).astype(np.int32)
    positions = np.array([10, 20, 30], dtype=np.int64)
    states = PhaseStates(positions, np.zeros((4, 3), dtype=np.int8), tuple((r,) for r in range(4)), np.full(3, 0.5), 5)
    painting = PhasePainting(
        states,
        PhaseBins(np.arange(3), np.arange(1, 4), np.array([10.0, 20.0, 30.0]), np.array([10, 20, 30, 40])),
        PhaseTransitions(np.full(2, 1e-15), np.full(5, 0.2), 0.0),
        np.tile(np.arange(5, dtype=np.int32), (3, 1)),
        np.array([True]),
        classes[None].copy(),
        classes[None].copy(),
        status[None],
        members[None],
        ((), (0,), (1,), (2,), (3,)),
        None,
        0.005,
        -50.0,
        np.arange(3, dtype=np.int64),
        sample_ids=("s0",),
        panel_inference=np.zeros((4, 3), dtype=np.int8),
        paths=np.asarray(decoded, dtype=np.int8)[None],
    )
    return painting, positions


_GAP = ((2, 1, 2), (2, 1, 2))
_GUARD_CASES = [
    # name, released classes, statuses, decoded path, the two solves' homologue paths, ties without / with the guard
    ("abstained gap (A,B)|.|(A,B), both solves direct (review fixture)", ((_A, -1, _A), (_B, -1, _B)), _GAP,
     ((_A, _A, _A), (_B, _B, _B)), [((_A, _A, _A), (_B, _B, _B))] * 2, [0, 1], []),
    ("gap (A,B)|.|(A,B), one solve swaps across it (unresolved orientation)", ((_A, -1, _A), (_B, -1, _B)), _GAP,
     ((_A, _A, _A), (_B, _B, _B)), [((_A, _A, _A), (_B, _B, _B)), ((_A, _A, _B), (_B, _B, _A))], [0, 1], [0, 1]),
    ("gap (A,B)|.|(A,B), both solves swap (the data disagree with the flank continuation)",
     ((_A, -1, _A), (_B, -1, _B)), _GAP, ((_A, _A, _A), (_B, _B, _B)), [((_A, _A, _B), (_B, _B, _A))] * 2,
     [0, 1], [0, 1]),
    ("gap with indistinguishable copies (A,A)|.|(A,A)", ((_A, -1, _A), (_A, -1, _A)), _GAP,
     ((_A, _A, _A), (_A, _A, _A)), [((_A, _A, _A), (_A, _A, _A))] * 2, [0, 1], [0, 1]),
    ("gap with no informative continuation (A,B)|.|(C,D)", ((_A, -1, _C), (_B, -1, _D)), _GAP,
     ((_A, _A, _C), (_B, _B, _D)), [((_A, _A, _C), (_B, _B, _D))] * 2, [0, 1], [0, 1]),
    ("gap (A,B)|.|(A,C), shared anchor, solves direct", ((_A, -1, _A), (_B, -1, _C)), _GAP,
     ((_A, _A, _A), (_B, _B, _C)), [((_A, _A, _A), (_B, _B, _C))] * 2, [0, 1], []),
    ("gap at the component start .|(A,B)|(A,B)", ((-1, _A, _A), (-1, _B, _B)), ((1, 2, 2), (1, 2, 2)),
     ((_A, _A, _A), (_B, _B, _B)), [((_A, _A, _A), (_B, _B, _B))] * 2, [0], [0]),
    ("shared-label switch (A,B)->(A,C), no gap (review fixture)", ((_A, _A, _A), (_B, _C, _C)), ((2, 2, 2),) * 2,
     ((_A, _A, _A), (_B, _C, _C)), [((_A, _A, _A), (_B, _C, _C))] * 2, [], []),
    ("disjoint switch (A,B)->(C,D), no gap (review fixture)", ((_A, _C, _C), (_B, _D, _D)), ((2, 2, 2),) * 2,
     ((_A, _C, _C), (_B, _D, _D)), [((_A, _C, _C), (_B, _D, _D))] * 2, [0], [0]),
]


@pytest.mark.parametrize("case", _GUARD_CASES, ids=[case[0] for case in _GUARD_CASES])
def test_guarded_abstention_gaps_read_the_decoded_classes_only_where_both_solves_support_the_flanks(case):
    """A LOW_POSTERIOR_ABSTENTION gap is scanned with the decoded classes only when both flanks are released and
    distinguishable, the flank-to-flank ordered continuation is strict and both solves continue the flank rows in
    that orientation; every other gap, and every boundary outside gaps, keeps today's tie (the review's fixtures and
    the lab434m post_d2_fixtures table)."""
    _, classes, status, decoded, solves, plain, guarded = case
    painting, positions = _gap_painting(classes, status, decoded)
    X = tuple(np.asarray(path, dtype=np.int64)[None] for path in solves)
    assert tie_boundaries((painting,), positions, range(1))[0].tolist() == plain
    assert tie_boundaries((painting,), positions, range(1), solves=X)[0].tolist() == guarded


def test_guarded_gaps_need_the_decoded_path_one_component_and_both_solves():
    """Without the painting's decoded path (a hand-built input) the scan is today's; several components cannot share
    one component's solves; anything but exactly the two solves (default and mirror) of the component's shape is
    refused, so an omitted mirror cannot let one solve fill a gap alone (4.34 review B #2)."""
    from dataclasses import replace

    from haplotype_reconstruction.core.errors import InvariantError
    from haplotype_reconstruction.science.phase.painting_inputs import guarded_gaps

    painting, positions = _gap_painting(((_A, -1, _A), (_B, -1, _B)), _GAP, ((_A, _A, _A), (_B, _B, _B)))
    direct = np.asarray(((_A, _A, _A), (_B, _B, _B)), dtype=np.int64)[None]
    plain = replace(painting, paths=None)
    assert tie_boundaries((plain,), positions, range(1), solves=(direct, direct))[0].tolist() == [0, 1]
    with pytest.raises(InvariantError, match="one painted component"):
        tie_boundaries((painting, painting), positions, range(1), solves=(direct, direct))
    for solves in ((), (direct,), (direct, direct, direct), (direct, direct[:, :, :2])):
        with pytest.raises(InvariantError):
            tie_boundaries((painting,), positions, range(1), solves=solves)
        with pytest.raises(InvariantError):
            guarded_gaps(painting, 0, solves)
    assert guarded_gaps(painting, 0, (direct, direct)).tolist() == [False, True, False]
