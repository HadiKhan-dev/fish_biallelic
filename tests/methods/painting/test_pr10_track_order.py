"""PR10: parsimonious track order of decoded paths and painted switch counts (pure track swaps are gauge)."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import fidelity, hmm

pytestmark = pytest.mark.method_unit("pr10")


def _visible(previous, current, bin_index, keys, n_classes):
    """A track change is allele-visible unless both labels share a local key below C in bin b - 1 or b."""
    if previous == current:
        return 0
    if previous >= n_classes or current >= n_classes:
        return 1
    for shared in (bin_index - 1, bin_index):
        if keys[shared, previous] < n_classes and keys[shared, previous] == keys[shared, current]:
            return 0
    return 1


def _reference_order(paths, keys, n_classes):
    """Left to right: keep the running orientation unless the two orientations change equally many tracks and the
    exchanged one has strictly fewer allele-visible changes (then the whole suffix is exchanged)."""
    result = paths.copy()
    for sample in range(paths.shape[0]):
        swapped = False
        for b in range(1, paths.shape[2]):
            fb, sb = result[sample, 0, b - 1], result[sample, 1, b - 1]
            first, second = paths[sample, 0, b], paths[sample, 1, b]
            if swapped:
                first, second = second, first
            direct = int(fb != first) + int(sb != second)
            crossed = int(fb != second) + int(sb != first)
            if direct == crossed:
                dv = _visible(fb, first, b, keys, n_classes) + _visible(sb, second, b, keys, n_classes)
                cv = _visible(fb, second, b, keys, n_classes) + _visible(sb, first, b, keys, n_classes)
                if cv < dv:
                    swapped = not swapped
                    first, second = second, first
            result[sample, 0, b], result[sample, 1, b] = first, second
    return result


def _minimum_changes(paths):
    a, b = paths[:, 0, :-1], paths[:, 1, :-1]
    c, d = paths[:, 0, 1:], paths[:, 1, 1:]
    return np.minimum((a != c).astype(int) + (b != d), (a != d).astype(int) + (b != c)).sum(axis=1)


def _random_case(rng, n_samples=6, n_bins=30, n_classes=4):
    paths = rng.integers(0, n_classes + 1, size=(n_samples, 2, n_bins)).astype(np.int32)
    # Long runs with occasional single-track changes and pure exchanges.
    for sample in range(n_samples):
        for b in range(1, n_bins):
            roll = rng.random()
            if roll < 0.7:
                paths[sample, :, b] = paths[sample, :, b - 1]
            elif roll < 0.8:
                paths[sample, :, b] = paths[sample, ::-1, b - 1]
    keys = np.tile(np.arange(n_classes + 1, dtype=np.int32), (n_bins, 1))
    pooled = rng.random(n_bins) < 0.4
    keys[pooled, 1] = 0  # classes 0 and 1 locally identical in some bins
    keys[:, n_classes] = n_classes
    return paths, keys


@pytest.mark.parametrize("seed", range(4))
def test_minimum_switch_counts_ignore_pure_swaps(seed):
    rng = np.random.default_rng(seed)
    paths, _ = _random_case(rng)
    np.testing.assert_array_equal(hmm.minimum_switch_counts(paths), _minimum_changes(paths))


def test_a_pure_track_exchange_is_not_a_switch():
    paths = np.array([[[0, 1, 1, 0], [1, 0, 0, 1]]], dtype=np.int32)
    np.testing.assert_array_equal(hmm.minimum_switch_counts(paths), [0])
    one = np.array([[[0, 0, 2], [1, 1, 1]]], dtype=np.int32)
    np.testing.assert_array_equal(hmm.minimum_switch_counts(one), [1])
    np.testing.assert_array_equal(hmm.minimum_switch_counts(one[:, :, :1]), [0])


@pytest.mark.parametrize("seed", range(4))
def test_parsimonious_order_matches_reference_and_keeps_unordered_pairs(seed):
    rng = np.random.default_rng(seed + 10)
    paths, keys = _random_case(rng)
    ordered = hmm.parsimonious_track_order(paths, keys, 4)
    np.testing.assert_array_equal(ordered, _reference_order(paths, keys, 4))
    np.testing.assert_array_equal(np.sort(ordered, axis=1), np.sort(paths, axis=1))
    np.testing.assert_array_equal(hmm.minimum_switch_counts(ordered), hmm.minimum_switch_counts(paths))


def test_tied_orientations_prefer_fewer_visible_changes():
    # Both tracks change at the edge (a tie in track changes); class 0 and class 3 are locally identical in bin 1,
    # so the order that carries 0 into 3 changes fewer visible alleles and the suffix is exchanged.
    n_classes = 4
    keys = np.tile(np.arange(n_classes + 1, dtype=np.int32), (3, 1))
    keys[1, 3] = 0
    paths = np.array([[[0, 2, 2], [1, 3, 3]]], dtype=np.int32)
    ordered = hmm.parsimonious_track_order(paths, keys, n_classes)
    np.testing.assert_array_equal(ordered[0], [[0, 3, 3], [1, 2, 2]])
    # Without the local identity the tie keeps the decoded order.
    plain = hmm.parsimonious_track_order(paths, np.tile(np.arange(5, dtype=np.int32), (3, 1)), n_classes)
    np.testing.assert_array_equal(plain, paths)


def test_painted_switches_take_the_fewer_of_both_conventions(rng):
    capable = np.array([1, 0, 1, 0])
    raw = rng.normal(0.0, 3.0, size=(4, 16, 10))
    raw = 0.5 * (raw + raw.reshape(4, 4, 4, 10).swapaxes(1, 2).reshape(raw.shape))
    model = fidelity.ChainModel(rate=1.0, entry=0.03, exit=0.3, site_correlation=0.0,
                                theta=rng.uniform(0.05, 0.3, size=9))
    eligible = np.array([True, True, False, True])
    counts = fidelity.painted_switches(raw, model, capable, eligible)
    expected = np.minimum(
        hmm.minimum_switch_counts(fidelity.label_paths(raw, model, capable, reverse=False)),
        hmm.minimum_switch_counts(fidelity.label_paths(raw, model, capable, reverse=True)),
    )
    expected[~eligible] = 0
    np.testing.assert_array_equal(counts, expected)
