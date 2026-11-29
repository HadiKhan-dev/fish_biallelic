"""PR01: state alphabet (selected sites, trajectory classes, BACKGROUND law, anchoring, public ids)."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting.states import background_alt_frequency, build_states

pytestmark = pytest.mark.method_unit("pr01")


def _random_inference(rng, n_founders, n_sites):
    """int8[K, L] calls with duplicated rows, missing calls, an all-missing row and an all-missing column."""
    distinct = max(1, n_founders // 2)
    base = rng.integers(0, 2, size=(distinct, n_sites)).astype(np.int8)
    rows = base[rng.integers(0, distinct, size=n_founders)]
    rows[rng.random(rows.shape) < 0.15] = -1
    rows[:, 3] = -1  # a site no row calls
    if n_founders > 2:
        rows[n_founders - 1] = -1  # a row without any call (unanchored)
    return rows


def _reference(inference, kept):
    """Classes of rows identical at the selected sites (kept, called by some row), in first-appearance order."""
    selected = kept & np.any(inference >= 0, axis=0)
    signatures, classes = [], []
    for row, values in enumerate(inference[:, selected]):
        key = values.tobytes()
        if key in signatures:
            classes[signatures.index(key)].append(row)
        else:
            signatures.append(key)
            classes.append([row])
    return np.flatnonzero(selected), tuple(tuple(members) for members in classes)


@pytest.mark.parametrize("n_founders", [2, 8, 30])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_classes_match_reference_partition(n_founders, seed):
    rng = np.random.default_rng(seed)
    n_sites = 40
    inference = _random_inference(rng, n_founders, n_sites)
    kept = rng.random(n_sites) < 0.8
    positions = np.arange(n_sites, dtype=np.int64) * 100 + 7
    states = build_states(positions, inference, kept)
    sites, classes = _reference(inference, kept)
    np.testing.assert_array_equal(states.site_indices, sites)
    np.testing.assert_array_equal(states.positions, positions[sites])
    assert states.classes == classes
    # No two classes share a call vector; each class's allele vector is its rows' (all identical) calls.
    assert len({row.tobytes() for row in states.named_alleles}) == states.n_classes
    for index, members in enumerate(classes):
        np.testing.assert_array_equal(states.named_alleles[index], inference[members[0], sites])
    assert states.n_states == states.n_classes + 1


def test_unselected_sites_do_not_split_classes():
    inference = np.array(
        [
            [0, 1, 0, 1],
            [0, 1, 1, 1],  # differs from row 0 only at site 2, which is not kept
            [0, 1, -1, -1],  # uncalled at the kept site 3: a different trajectory (-1 is its own value)
        ],
        dtype=np.int8,
    )
    kept = np.array([True, True, False, True])
    states = build_states(np.arange(4) + 1, inference, kept)
    np.testing.assert_array_equal(states.site_indices, [0, 1, 3])
    assert states.classes == ((0, 1), (2,))


def test_background_law_is_beta_posterior_mean_over_classes():
    # Two identical rows form one class: the background law counts classes, not rows.
    inference = np.array([[1, 1, -1, 0], [1, 1, -1, 0], [0, 1, -1, 1], [-1, 1, 1, 1]], dtype=np.int8)
    states = build_states(np.arange(4) + 1, inference, np.ones(4, dtype=bool))
    assert states.classes == ((0, 1), (2,), (3,))
    named = states.named_alleles
    calls = np.sum(named >= 0, axis=0)
    alt = np.sum(named == 1, axis=0)
    # Exact: small integers divided once.
    expected = (1.0 + alt) / (2.0 + calls)
    np.testing.assert_array_equal(states.background_frequency, expected)
    np.testing.assert_array_equal(background_alt_frequency(named), expected)
    # Class ALT probabilities: the call where called, else the background frequency (no clipping).
    alt_probability = states.alt_probability()
    np.testing.assert_array_equal(alt_probability[named >= 0], named[named >= 0].astype(float))
    np.testing.assert_array_equal(
        alt_probability[named < 0], np.broadcast_to(expected, named.shape)[named < 0]
    )


def test_anchoring_and_public_ids():
    inference = np.array([[0, 1, 0], [-1, -1, -1], [1, 1, 0], [0, 1, 0]], dtype=np.int8)
    states = build_states(np.arange(3) + 1, inference, np.ones(3, dtype=bool))
    assert states.classes == ((0, 3), (1,), (2,))
    np.testing.assert_array_equal(states.anchored, [True, False, True])
    # Anchored classes keep their index; unanchored classes and BACKGROUND map to the public UNKNOWN index C.
    np.testing.assert_array_equal(states.public_state_ids(), [0, 3, 2, 3])


@pytest.mark.parametrize("seed", [3, 4])
def test_class_ids_are_local_first_appearance_indices(seed):
    rng = np.random.default_rng(seed)
    inference = _random_inference(rng, 8, 30)
    kept = np.ones(30, dtype=bool)
    states = build_states(np.arange(30) + 1, inference, kept)
    order = rng.permutation(8)
    permuted = build_states(np.arange(30) + 1, inference[order], kept)
    # The same partition of founder rows (as sets of call vectors) under any row order ...
    as_sets = {frozenset(order[list(members)].tolist()) for members in permuted.classes}
    assert as_sets == {frozenset(members) for members in states.classes}
    # ... numbered by first appearance in the given row order: class indices are not founder identities.
    firsts = [members[0] for members in permuted.classes]
    assert firsts == sorted(firsts)
    for members in permuted.classes:
        assert list(members) == sorted(members)
