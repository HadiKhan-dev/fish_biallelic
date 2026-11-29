"""The map-scale guard distinguishes invalid family frames from true transmission switches."""

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree.map_scale_frames import Frames, GuardResult, target_guard
from haplotype_reconstruction.science.pedigree.map_scale_operators import full_sib
from haplotype_reconstruction.science.pedigree.map_scale_parameters import MapScaleParameters


@pytest.mark.parametrize("nonfamily_segment", [False, True])
def test_target_guard_removes_a_planted_nonfamily_segment_but_keeps_true_switches(nonfamily_segment):
    count = 120
    positions = np.arange(count, dtype=np.float64) * 1_200_000
    frames = Frames()
    emitted = []
    for row in range(3):
        # State pairs are indexed by first*5+second. The parental labels are
        # 0/1 and 2/3. Label 4 lies outside the inferred family.
        first = (np.arange(count) // (11 + row)) % 2
        second = 2 + (np.arange(count) // (15 + row)) % 2
        if row == 2 and nonfamily_segment:
            first[25:105] = 4
        scores = np.full((count, 26, 1, 1), 0.003)
        scores[np.arange(count), first * 5 + second, 0, 0] = 0.95
        scores[:, 25, 0, 0] = 0.02
        emitted.append(scores)
        frames.contig.append(0)
        frames.family.append(12)
        frames.target.append(row)
        frames.positions.append(positions.copy())
        frames.emissions.append(full_sib(scores))
        frames.entry.append(np.ones((count, 1)))
    p = MapScaleParameters(
        coarse_rate_grid_spec=(1.0, 14.0, 11), misfit_weights=(0.0, 0.03),
        target_entry_rates=(0.0, 0.05, 0.12), target_exit_rates=(0.02, 0.2),
    )
    prev = GuardResult({12: {0, 1, 2}}, (), (), (), {row: (2, 2) for row in range(3)})
    result = target_guard(frames, emitted, prev, 1, p)
    assert result.pair_tests == prev.pair_tests
    assert prev.active == {12: {0, 1, 2}}
    if nonfamily_segment:
        assert result.excluded_target == (2,)
        assert result.active == {12: {0, 1}}
        iteration, family, target, gain, share = result.target_log[0]
        assert (iteration, family, target) == (1, 12, 2)
        assert gain > 2 * p.guard_nats and share > 0.5
    else:
        assert result.active == prev.active and result.target_log == ()


def test_tracked_sequenced_parents_supply_all_four_labels_to_the_pair_guard():
    from haplotype_reconstruction.science.pedigree.map_scale_frames import ComponentInput, Families, pair_guard

    rng = np.random.default_rng(581)
    bins = 280
    rate, spacing = 4.0, 2_000_000
    switch = (1 - np.exp(-2 * rate * spacing * 1e-8)) / 2
    components = []
    for contig in range(2):
        # Both actual siblings switch between each parent's true homologues.
        flipping = rng.random((2, 2, bins)) < switch
        labels = (np.cumsum(flipping, axis=2) % 2 + np.array([0, 2])[None, :, None]).astype(np.int32)
        parents = np.broadcast_to(np.array([[0, 1], [2, 3]], dtype=np.int32)[:, :, None], (2, 2, bins))
        complete = np.ascontiguousarray(np.concatenate((labels, parents)))
        absent = np.full_like(complete, -1)
        centers = np.arange(1, bins + 1, dtype=np.float64) * spacing
        components.append(ComponentInput(contig, centers, complete, complete, complete, absent, absent, None, 5))
    p = MapScaleParameters(coarse_rate_grid_spec=(1.0, 14.0, 17))
    # Pair lengths are gathered independently, then reduced in configured component order.
    result = pair_guard(
        components, Families({7: (0, 1)}, {7: (2, 3)}), p, map_work=lambda f, items: list(map(f, items))
    )
    assert result.active == {7: {0, 1}} and result.excluded_pair == ()
    assert result.pair_tests == {0: (1, 1), 1: (1, 1)}


def test_pair_guard_with_missing_parental_labels_abstains():
    from haplotype_reconstruction.science.pedigree.map_scale_frames import ComponentInput, Families, pair_guard

    bins = 10
    calls = np.zeros((2, 2, bins), dtype=np.int32)
    absent = np.full_like(calls, -1)
    unit = ComponentInput(0, np.arange(bins, dtype=np.float64), calls, calls, calls, absent, absent, None, 2)
    result = pair_guard([unit], Families({0: (0, 1)}, {0: ()}), MapScaleParameters())
    assert result.excluded_pair == (0, 1)
    assert result.pair_tests == {0: (0, 0), 1: (0, 0)}
