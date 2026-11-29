"""u03: the content-keyed two-fold split of completion.

Spec (docs/methods/assembly.md#u03): hash the fold seed with each sample's observation-mask content and depth key,
group equal keys, visit groups in byte order and give each whole group to the lighter fold (equal load and inactive
groups to fold zero). No random draw or sample label chooses a fold.
"""

import hashlib

import numpy as np
import pytest

from haplotype_reconstruction.science.assembly.completion.crossfit import content_fold_plan

pytestmark = pytest.mark.method_unit("u03")


def reference_folds(observed, seed, depth_keys=None):
    """The documented split, written independently: seeded SHA256 keys, byte order, greedy lighter fold."""
    prefix = int(seed).to_bytes(8, "little", signed=True)
    groups = {}
    for sample, row in enumerate(observed):
        primary = hashlib.sha256(prefix + np.packbits(row).tobytes()).digest()
        secondary = b"" if depth_keys is None else hashlib.sha256(prefix + depth_keys[sample]).digest()
        groups.setdefault((primary, secondary), []).append(sample)
    folds = np.zeros(len(observed), np.int8)
    load = [0, 0]
    for key in sorted(groups):
        members = groups[key]
        weight = sum(bool(observed[m].any()) for m in members)
        fold = 0 if weight == 0 or load[0] <= load[1] else 1
        folds[members] = fold
        load[fold] += weight
    return folds, tuple(load)


def _observed(rng, n=24, sites=12, patterns=6):
    """Rows drawn from a few patterns (so several samples share content), one all-unobserved pattern."""
    base = rng.random((patterns, sites)) < 0.5
    base[0] = False
    return base[rng.integers(0, patterns, n)]


@pytest.mark.parametrize("seed", [1729, 0, -5])
@pytest.mark.parametrize("with_depths", [False, True])
def test_split_matches_the_documented_rule(rng, seed, with_depths):
    observed = _observed(rng)
    depth_keys = None
    if with_depths:
        depth_keys = tuple(bytes([int(v)]) for v in rng.integers(0, 3, len(observed)))
    plan = content_fold_plan(observed, seed, depth_keys)
    folds, load = reference_folds(observed, seed, depth_keys)
    assert plan.folds.tolist() == folds.tolist()
    assert plan.informative_sizes == load
    assert plan.key_source == ("observed_total_depth" if with_depths else "observed_only")
    assert sum(plan.group_sizes) == len(observed)


def test_equal_content_shares_a_fold_and_inactive_samples_go_to_fold_zero(rng):
    observed = _observed(rng)
    plan = content_fold_plan(observed, 1729)
    for pattern in np.unique(observed, axis=0):
        members = np.all(observed == pattern, axis=1)
        assert len(set(plan.folds[members].tolist())) == 1
    assert np.all(plan.folds[~observed.any(axis=1)] == 0)
    # inactive samples carry no balancing weight
    assert sum(plan.informative_sizes) == int(np.count_nonzero(observed.any(axis=1)))


def test_folds_follow_content_not_sample_order(rng):
    observed = _observed(rng)
    keys = tuple(bytes([int(v)]) for v in rng.integers(0, 4, len(observed)))
    plan = content_fold_plan(observed, 1729, keys)
    order = rng.permutation(len(observed))
    permuted = content_fold_plan(observed[order], 1729, tuple(keys[i] for i in order))
    assert permuted.folds.tolist() == plan.folds[order].tolist()
    assert permuted.informative_sizes == plan.informative_sizes


def test_equal_load_goes_to_fold_zero():
    # two distinct active patterns of one sample each: the first visited group goes to fold 0 (0 <= 0), the second
    # to fold 1 (1 > 0), whichever pattern hashes first
    observed = np.array([[True, False], [False, True]])
    plan = content_fold_plan(observed, 1729)
    assert sorted(plan.folds.tolist()) == [0, 1]
    assert plan.informative_sizes == (1, 1)


def test_depth_keys_split_equal_observation_patterns():
    observed = np.ones((4, 3), bool)
    same = content_fold_plan(observed, 1729)
    assert same.folds.tolist() == [0, 0, 0, 0] and same.group_sizes == (4,)
    split = content_fold_plan(observed, 1729, (b"a", b"a", b"b", b"b"))
    assert split.group_sizes == (2, 2)
    assert split.folds[0] == split.folds[1] and split.folds[2] == split.folds[3] and split.folds[0] != split.folds[2]


def test_fewer_than_two_samples_is_refused():
    with pytest.raises(ValueError):
        content_fold_plan(np.ones((1, 4), bool), 1729)
