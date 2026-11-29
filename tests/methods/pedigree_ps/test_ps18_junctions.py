"""ps18: minimum painted junction counts and callable bins.

Trajectory classes with identical selected-marker alleles in a bin are pooled (first occurrence), whole-component
trajectories are deduplicated, and the minimum number of trajectory changes over unordered trajectory pairs compatible
with the painted labels is returned (unknown labels permit every compatible trajectory), with the count of known
labels on both tracks as callable bins. The reference enumerates every path in the test."""

import itertools

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import junctions

pytestmark = pytest.mark.method_unit("ps18")


def _local(named, starts, stops):
    """[B, C] first-occurrence local class of each trajectory class per bin."""
    out = np.empty((len(starts), len(named)), dtype=int)
    for b, (a, z) in enumerate(zip(starts, stops)):
        seen = []
        for c in range(len(named)):
            word = tuple(named[c, a:z])
            if word not in seen:
                seen.append(word)
            out[b, c] = seen.index(word)
    return out


def reference(state_classes, named, sizes):
    stops = np.cumsum(sizes)
    starts = stops - sizes
    local = _local(named, starts, stops)
    trajectories = sorted({tuple(local[:, c]) for c in range(len(named))})
    pairs = [(a, b) for a in range(len(trajectories)) for b in range(a, len(trajectories))]
    counts, callable_bins = [], []
    for labels in state_classes:
        pooled = [[local[b, x] if x >= 0 else -1 for x in labels[b]] for b in range(len(sizes))]

        def compatible(pair, b):
            got = sorted(trajectories[t][b] for t in pair)
            known = [x for x in pooled[b] if x >= 0]
            if len(known) == 2:
                return got == sorted(known)
            return len(known) == 0 or known[0] in got

        def change(p, q):
            return min((p[0] != q[0]) + (p[1] != q[1]), (p[0] != q[1]) + (p[1] != q[0]))

        cost = {p: 0 for p in pairs if compatible(p, 0)}
        for b in range(1, len(sizes)):
            cost = {q: min(c + change(p, q) for p, c in cost.items()) for q in pairs if compatible(q, b)}
        counts.append(min(cost.values()) if cost else None)
        callable_bins.append(int(np.sum(labels >= 0)))
    return counts, callable_bins


@pytest.mark.parametrize("seed", range(6))
def test_minimum_switches_match_enumeration(seed):
    rng = np.random.default_rng(seed)
    classes, bins, per_bin, n = 4, 6, 2, 8
    sizes = np.full(bins, per_bin)
    named = rng.integers(0, 2, size=(classes, bins * per_bin)).astype(np.int8)
    named[1] = named[0]  # a duplicate trajectory class
    named[2, :4] = named[3, :4]  # locally identical in the first two bins only
    # paths of true founder pairs with a few changes, then some labels hidden
    labels = np.empty((n, bins, 2), dtype=np.int16)
    for s in range(n):
        pair = rng.integers(0, classes, size=2)
        for b in range(bins):
            if rng.uniform() < 0.25:
                pair[rng.integers(0, 2)] = rng.integers(0, classes)
            labels[s, b] = pair if rng.uniform() < 0.5 else pair[::-1]
    labels[rng.uniform(size=labels.shape) < 0.2] = -1
    got_counts, got_callable = junctions.junction_counts(labels, named, sizes)
    counts, callable_bins = reference(labels, named, sizes)
    assert got_counts.tolist() == counts
    assert got_callable.tolist() == callable_bins


def test_duplicate_trajectory_numbers_manufacture_no_switch():
    """Painted labels that move between two classes with identical alleles cost nothing."""
    named = np.array([[0, 1, 1, 0, 1, 0], [0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 0, 1]], dtype=np.int8)
    sizes = np.array([2, 2, 2])
    labels = np.array([[[0, 2], [1, 2], [0, 2]]], dtype=np.int16)
    counts, callable_bins = junctions.junction_counts(labels, named, sizes)
    assert counts.tolist() == [0] and callable_bins.tolist() == [6]


def test_unknown_labels_permit_every_trajectory():
    """A gap of unknown labels between (A, B) and (A, C) costs exactly one switch; an all-unknown sample costs none
    and has no callable bins."""
    # Two markers per bin keep C distinguishable from B at the right anchor.
    named = np.array([[0, 0] * 4, [1, 1] * 4, [0, 1] * 4], dtype=np.int8)
    sizes = np.array([2, 2, 2, 2])
    labels = np.array([[[0, 1], [-1, -1], [-1, -1], [0, 2]], [[-1, -1]] * 4], dtype=np.int16)
    counts, callable_bins = junctions.junction_counts(labels, named, sizes)
    assert counts.tolist() == [1, 0] and callable_bins.tolist() == [4, 0]


def test_relabelling_classes_and_swapping_tracks_change_nothing():
    rng = np.random.default_rng(9)
    named = rng.integers(0, 2, size=(5, 12)).astype(np.int8)
    sizes = np.full(4, 3)
    labels = rng.integers(-1, 5, size=(6, 4, 2)).astype(np.int16)
    base = junctions.junction_counts(labels, named, sizes)
    perm = np.array([3, 0, 4, 1, 2])  # new class k is old class perm[k]
    inverse = np.argsort(perm)
    moved = np.where(labels >= 0, inverse[np.maximum(labels, 0)], -1).astype(np.int16)
    for got in (junctions.junction_counts(moved, named[perm], sizes),
                junctions.junction_counts(np.ascontiguousarray(labels[..., ::-1]), named, sizes)):
        assert got[0].tolist() == base[0].tolist() and got[1].tolist() == base[1].tolist()


@pytest.mark.parametrize("classes", [2, 8, 30])
def test_cost_is_polynomial_in_the_number_of_founders(classes):
    """K up to 30: the count still matches enumeration on short components (the update is quadratic, not quartic)."""
    rng = np.random.default_rng(classes)
    sizes = np.full(3, 4)
    named = rng.integers(0, 2, size=(classes, 12)).astype(np.int8)
    labels = rng.integers(-1, classes, size=(2, 3, 2)).astype(np.int16)
    got = junctions.junction_counts(labels, named, sizes)
    counts, callable_bins = reference(labels, named, sizes)
    assert got[0].tolist() == counts and got[1].tolist() == callable_bins
