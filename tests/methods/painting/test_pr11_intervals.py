"""PR11: switch intervals, combined candidate masks of both conventions, canonical track order, mask width."""

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.science.painting import hmm
from haplotype_reconstruction.science.painting.parameters import MAXIMUM_MASK_STATES
from haplotype_reconstruction.science.painting.run import decoding_grid
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr11")


def _bit(*states):
    return int(sum(1 << s for s in states))


def _layout(n_bins=8, per_bin=3):
    starts = np.arange(n_bins, dtype=np.int64) * per_bin
    return starts, starts + per_bin


def _two_classes_identical_on(bins, n_bins=8, per_bin=3):
    """Classes 0 and 1 (and a third class 2) whose calls agree exactly on ``bins`` and differ elsewhere."""
    n_sites = n_bins * per_bin
    named = np.zeros((3, n_sites), dtype=np.int8)
    named[1] = 1
    named[2] = np.tile([0, 1, 1], n_bins)
    for b in bins:
        named[1, b * per_bin : (b + 1) * per_bin] = named[0, b * per_bin : (b + 1) * per_bin]
    return named


def test_switch_interval_spans_the_indistinguishable_run():
    named = _two_classes_identical_on([2, 3, 4, 5])
    starts, stops = _layout()
    observed = np.ones((1, 24), dtype=bool)
    # Track 0 switches 0 -> 1 after bin 3; track 1 copies BACKGROUND (state 3).
    paths = np.array([[[0, 0, 0, 0, 1, 1, 1, 1], [3] * 8]], dtype=np.int32)
    masks = hmm.switch_interval_masks(paths, named, observed, starts, stops, 3)
    expected = [_bit(0)] * 2 + [_bit(0, 1)] * 4 + [_bit(1)] * 2
    np.testing.assert_array_equal(masks[0, 0], expected)
    np.testing.assert_array_equal(masks[0, 1], [_bit(3)] * 8)


def test_unobserved_sites_cannot_place_a_switch_but_each_segment_keeps_a_bin():
    named = _two_classes_identical_on([2, 3, 4, 5])
    starts, stops = _layout()
    observed = np.ones((1, 24), dtype=bool)
    observed[0, 0:6] = False  # bins 0 and 1 unobserved: the data cannot tell 0 from 1 there either
    paths = np.array([[[0, 0, 0, 0, 1, 1, 1, 1], [3] * 8]], dtype=np.int32)
    masks = hmm.switch_interval_masks(paths, named, observed, starts, stops, 3)
    # The run reaches bin 1, but bin 0 keeps the earlier label: an interval never removes a switch.
    expected = [_bit(0)] + [_bit(0, 1)] * 5 + [_bit(1)] * 2
    np.testing.assert_array_equal(masks[0, 0], expected)


def test_intervals_stop_at_neighbouring_switches():
    named = np.zeros((3, 24), dtype=np.int8)  # classes 0, 1, 2 identical everywhere
    starts, stops = _layout()
    observed = np.ones((1, 24), dtype=bool)
    paths = np.array([[[0, 0, 1, 1, 1, 2, 2, 2], [3] * 8]], dtype=np.int32)
    masks = hmm.switch_interval_masks(paths, named, observed, starts, stops, 3)
    # Switch 0 -> 1 after bin 1 can sit anywhere up to bin 3 (bin 0 keeps 0, bin 4 keeps 1); 1 -> 2 after bin 4
    # anywhere from bin 3 on (bin 2 keeps 1, bin 7, the last, keeps 2). Bin 3 lies in both runs.
    np.testing.assert_array_equal(
        masks[0, 0],
        [_bit(0), _bit(0, 1), _bit(0, 1), _bit(0, 1, 2), _bit(1, 2), _bit(1, 2), _bit(1, 2), _bit(2)],
    )


def test_one_shared_latent_allele_distinguishes_uncalled_classes():
    # Classes 0 and 1 are uncalled throughout; track 1 copies class 0. Two tracks of one class share one latent
    # allele (no heterozygote), so (0, 0) and (1, 0) have different genotype laws at every observed site.
    named = np.full((3, 24), -1, dtype=np.int8)
    named[2] = 0
    starts, stops = _layout()
    observed = np.ones((1, 24), dtype=bool)
    paths = np.array([[[0, 0, 0, 0, 1, 1, 1, 1], [0] * 8]], dtype=np.int32)
    masks = hmm.switch_interval_masks(paths, named, observed, starts, stops, 3)
    np.testing.assert_array_equal(masks[0, 0], [_bit(0)] * 4 + [_bit(1)] * 4)
    # With the partner on BACKGROUND, both pairs have independent latent alleles: the switch cannot be placed.
    paths[0, 1] = 3
    masks = hmm.switch_interval_masks(paths, named, observed, starts, stops, 3)
    np.testing.assert_array_equal(masks[0, 0], [_bit(0)] + [_bit(0, 1)] * 6 + [_bit(1)])


def test_combined_masks_choose_the_smaller_cover():
    primary = np.array([[[_bit(0)], [_bit(1)]]], dtype=np.int64)
    swapped = np.array([[[_bit(1)], [_bit(0)]]], dtype=np.int64)
    # A pure track exchange of the other convention costs nothing.
    np.testing.assert_array_equal(hmm.combine_candidate_masks(primary, swapped), primary)
    interval = np.array([[[_bit(0, 2)], [_bit(1)]]], dtype=np.int64)
    np.testing.assert_array_equal(hmm.combine_candidate_masks(primary, interval), interval)
    # Equally small, different covers: both tracks get every candidate.
    other = np.array([[[_bit(2)], [_bit(3)]]], dtype=np.int64)
    everything = _bit(0, 1, 2, 3)
    np.testing.assert_array_equal(hmm.combine_candidate_masks(primary, other), [[[everything], [everything]]])


@pytest.mark.parametrize("seed", range(3))
def test_combined_masks_do_not_depend_on_which_convention_is_primary(seed):
    rng = np.random.default_rng(seed)
    first = (1 << rng.integers(0, 5, size=(5, 2, 20))) | (rng.random((5, 2, 20)) < 0.2) * (1 << 5)
    second = (1 << rng.integers(0, 5, size=(5, 2, 20)))
    one = hmm.combine_candidate_masks(first.astype(np.int64), second.astype(np.int64))
    two = hmm.combine_candidate_masks(second.astype(np.int64), first.astype(np.int64))
    np.testing.assert_array_equal(np.sort(one, axis=1), np.sort(two, axis=1))


@pytest.mark.parametrize("seed", range(4))
def test_canonical_order_is_a_function_of_unordered_masks(seed):
    rng = np.random.default_rng(seed)
    n_classes = 4
    masks = (1 << rng.integers(0, n_classes + 1, size=(6, 2, 25))).astype(np.int64)
    masks[rng.random((6, 2, 25)) < 0.15] |= 1 << 2
    keys = np.tile(np.arange(n_classes + 1, dtype=np.int32), (25, 1))
    keys[rng.random(25) < 0.3, 3] = 1
    exchange = rng.random((6, 25)) < 0.5
    flipped = masks.copy()
    hmm.apply_track_order(exchange, flipped)
    canonical = masks.copy()
    hmm.apply_track_order(hmm.canonical_track_order(masks, keys, n_classes), canonical)
    other = flipped.copy()
    hmm.apply_track_order(hmm.canonical_track_order(flipped, keys, n_classes), other)
    np.testing.assert_array_equal(canonical, other)
    # The last bin puts the smaller mask on track 0.
    assert np.all(canonical[:, 0, -1] <= canonical[:, 1, -1])
    np.testing.assert_array_equal(np.sort(canonical, axis=1), np.sort(masks, axis=1))


def test_mask_width_is_enforced_at_the_decode_boundary():
    rng = np.random.default_rng(0)
    config = B.config(snps_per_bin=10, reference_snps_per_bin=20)
    for n_rows, refused in ((MAXIMUM_MASK_STATES - 1, False), (MAXIMUM_MASK_STATES, True)):
        inference = rng.integers(0, 2, size=(n_rows, 40)).astype(np.int8)
        panel = B.make_panel(inference)
        if refused:  # S = rows + BACKGROUND = 64 > 63 bits
            with pytest.raises(InvariantError):
                decoding_grid(panel, config)
        else:
            states, _ = decoding_grid(panel, config)
            assert states.n_states == MAXIMUM_MASK_STATES
