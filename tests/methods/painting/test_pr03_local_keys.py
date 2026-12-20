"""PR03: local allele-equivalence keys and multi-member states."""

import numpy as np
import pytest

from haplotype_reconstruction.contracts.painting import PaintingBins
from haplotype_reconstruction.science.painting.states import (
    build_bins,
    build_states,
    local_allele_keys,
    multi_member_local_states,
)
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr03")


def _site_bins(positions, fine, reference):
    params = B.config(max_bin_sites=fine, reference_window_max_sites=reference, reference_window_min_sites=1)
    return build_bins(positions, B.genetic_map(), params)


def _reference_keys(named, starts, stops):
    n_classes = named.shape[0]
    anchored = np.any(named >= 0, axis=1)
    keys = np.empty((len(starts), n_classes + 1), dtype=np.int64)
    for b, (start, stop) in enumerate(zip(starts, stops)):
        block = named[:, start:stop]
        for c in range(n_classes):
            if not anchored[c]:
                keys[b, c] = n_classes
            elif not np.any(block[c] >= 0):
                keys[b, c] = c  # anchored but uncalled in the bin: its own key, never pooled
            else:
                peers = [
                    d for d in range(n_classes)
                    if anchored[d] and np.any(block[d] >= 0) and np.array_equal(block[d], block[c])
                ]
                keys[b, c] = min(peers)
        keys[b, n_classes] = n_classes
    return keys


def _named(rng, n_classes, n_sites):
    """Class calls with locally repeated stretches (shared haplotype pieces) and missing calls."""
    named = rng.integers(0, 2, size=(n_classes, n_sites)).astype(np.int8)
    for _ in range(n_classes):
        a, b = rng.integers(0, n_classes, size=2)
        start = rng.integers(0, n_sites - 10)
        named[b, start : start + 10] = named[a, start : start + 10]
    named[rng.random(named.shape) < 0.2] = -1
    named[0, 10:20] = -1  # uncalled through a whole bin
    if n_classes > 3:
        named[1, 10:20] = -1  # a second class uncalled there: still not pooled with class 0
        named[n_classes - 1] = -1  # unanchored
    return named


@pytest.mark.parametrize("n_classes", [2, 8, 30])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_keys_match_reference(n_classes, seed):
    rng = np.random.default_rng(seed)
    named = _named(rng, n_classes, 60)
    bins = _site_bins(np.arange(60, dtype=np.int64) * 10 + 1, 10, 20)
    keys = local_allele_keys(named, bins)
    np.testing.assert_array_equal(keys, _reference_keys(named, bins.starts, bins.stops))
    # Two classes are indistinguishable in a bin iff they share a key below C.
    multi = multi_member_local_states(keys)
    for b in range(bins.n_bins):
        for c in range(n_classes):
            pooled = keys[b, c] < n_classes and np.count_nonzero(keys[b, :n_classes] == keys[b, c]) >= 2
            assert multi[b, c] == pooled
        assert not multi[b, n_classes]  # BACKGROUND is never a multi-member state


def test_local_equality_is_per_bin():
    # Classes 0 and 1 agree on bin 0 only; class 2 is uncalled in bin 0 (not pooled), and class 3 is unanchored.
    named = np.array(
        [
            [0, 1, 1, 0, 1, 1],
            [0, 1, 1, 1, 0, 0],
            [-1, -1, -1, 1, 0, 0],
            [-1, -1, -1, -1, -1, -1],
        ],
        dtype=np.int8,
    )
    # v4.53.0 D08-15: construct explicit [0, 3), [3, 6) bins directly (decoupled from center-anchored build_bins).
    bins = PaintingBins(
        starts=np.array([0, 3], dtype=np.int64),
        stops=np.array([3, 6], dtype=np.int64),
        centers=np.array([2.0, 5.0], dtype=np.float64),
        edges=np.array([1, 4, 7], dtype=np.int64),
        window_index=np.zeros(2, dtype=np.int64),
    )
    keys = local_allele_keys(named, bins)
    np.testing.assert_array_equal(keys[0], [0, 0, 2, 4, 4])
    np.testing.assert_array_equal(keys[1], [0, 1, 1, 4, 4])
    multi = multi_member_local_states(keys)
    np.testing.assert_array_equal(multi[0], [True, True, False, False, False])
    np.testing.assert_array_equal(multi[1], [False, True, True, False, False])


def test_uncalled_vectors_are_not_pooled():
    # Two anchored classes both uncalled throughout bin 1 have equal (-1) vectors there but no local evidence:
    # each keeps its own key.
    named = np.array([[0, 1, -1, -1], [1, 1, -1, -1], [0, 0, 1, 1]], dtype=np.int8)
    # v4.53.0 D08-15: explicit [0, 2), [2, 4) bins directly test per-bin uncalled-key handling.
    bins = PaintingBins(
        starts=np.array([0, 2], dtype=np.int64),
        stops=np.array([2, 4], dtype=np.int64),
        centers=np.array([1.5, 3.5], dtype=np.float64),
        edges=np.array([1, 3, 5], dtype=np.int64),
        window_index=np.zeros(2, dtype=np.int64),
    )
    keys = local_allele_keys(named, bins)
    np.testing.assert_array_equal(keys[1], [0, 1, 2, 3])


def test_states_from_a_panel_feed_the_keys(rng):
    # Rows that are identical over the whole component are one class (PR01); local keys only pool classes.
    inference = rng.integers(0, 2, size=(5, 40)).astype(np.int8)
    inference[3] = inference[1]
    states = build_states(np.arange(40) + 1, inference, np.ones(40, dtype=bool))
    bins = _site_bins(states.positions, 10, 20)
    keys = local_allele_keys(states.named_alleles, bins)
    assert keys.shape == (bins.n_bins, states.n_states)
    np.testing.assert_array_equal(keys, _reference_keys(states.named_alleles, bins.starts, bins.stops))
