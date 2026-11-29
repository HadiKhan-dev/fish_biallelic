"""ps19: minimum-switch schedules and the joint transmission likelihood's component reset.

Each sample's schedule is a minimum-switch unordered trajectory pair per bin, traced in canonical allele-content
order: the first minimum path in pair order, the last under the explicit reversal convention. The schedule, its local
homologue classes, the known-label mask and T come from one trace; its switch counts equal the minimum junction count
(ps18). The joint transmission likelihood (defined in pd06) resets its four-state phase law at every component."""

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import junctions, transmission

pytestmark = pytest.mark.method_unit("ps19")


def _random(seed, classes=5, bins=6, per_bin=2, n=7):
    rng = np.random.default_rng(seed)
    named = rng.integers(0, 2, size=(classes, bins * per_bin)).astype(np.int8)
    labels = rng.integers(-1, classes, size=(n, bins, 2)).astype(np.int16)
    return labels, named, np.full(bins, per_bin)


def _changes(pairs):
    straight = np.count_nonzero(pairs[:, :-1] != pairs[:, 1:], axis=2)
    crossed = np.count_nonzero(pairs[:, :-1] != pairs[:, 1:, ::-1], axis=2)
    return np.minimum(straight, crossed)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("reverse", [False, True])
def test_schedule_is_a_minimum_switch_path_consistent_with_the_labels(seed, reverse):
    labels, named, sizes = _random(seed)
    schedule = junctions.schedules(labels, named, sizes, reverse=reverse)
    counts, callable_bins = junctions.junction_counts(labels, named, sizes)
    assert schedule.counts.tolist() == counts.tolist()
    assert schedule.callable_bins.tolist() == callable_bins.tolist()
    assert _changes(schedule.pairs).sum(axis=1).tolist() == counts.tolist()
    bins = np.arange(len(sizes))
    traj = schedule.trajectory_classes
    assert schedule.n_trajectories == len(traj) == len({tuple(row) for row in traj})
    np.testing.assert_array_equal(schedule.classes, np.stack([traj[schedule.pairs[..., h], bins] for h in range(2)],
                                                             axis=2))
    np.testing.assert_array_equal(schedule.known, np.all(labels >= 0, axis=2))
    # every scheduled pair carries each known painted label's local class
    canonical = sorted(range(len(named)), key=lambda row: tuple(named[row]))
    stops = np.cumsum(sizes)
    starts = stops - sizes
    for s, b in zip(*np.nonzero(np.any(labels >= 0, axis=2))):
        local = {}
        for c in canonical:
            local.setdefault(named[c, starts[b]:stops[b]].tobytes(), len(local))
        known = [local[named[x, starts[b]:stops[b]].tobytes()] for x in labels[s, b] if x >= 0]
        got = sorted(schedule.classes[s, b].tolist())
        if len(known) == 2:
            assert got == sorted(known)
        else:
            assert known[0] in got


def test_reversal_moves_a_junction_between_equally_parsimonious_placements():
    """(A, B) then two unknown bins then (A, C): one switch, placed at the last boundary by one convention and the
    first by the other."""
    named = np.array([[0, 0] * 5, [1, 1] * 5, [0, 1] * 5], dtype=np.int8)  # C differs locally from A and B
    sizes = np.full(5, 2, np.int64)
    labels = np.array([[[0, 1], [0, 1], [-1, -1], [-1, -1], [0, 2]]], dtype=np.int16)
    where = []
    for reverse in (False, True):
        schedule = junctions.schedules(labels, named, sizes, reverse=reverse)
        changes = _changes(schedule.pairs)[0]
        assert changes.sum() == 1
        where.append(int(np.flatnonzero(changes)[0]))
    assert sorted(where) == [1, 3]


def test_class_numbering_and_track_order_do_not_change_the_schedule():
    labels, named, sizes = _random(11)
    base = junctions.schedules(labels, named, sizes, reverse=False)
    perm = np.array([2, 4, 0, 3, 1])
    inverse = np.argsort(perm)
    moved = np.where(labels >= 0, inverse[np.maximum(labels, 0)], -1).astype(np.int16)
    for other in (junctions.schedules(moved, named[perm], sizes, reverse=False),
                  junctions.schedules(np.ascontiguousarray(labels[..., ::-1]), named, sizes, reverse=False)):
        np.testing.assert_array_equal(other.pairs, base.pairs)
        np.testing.assert_array_equal(other.classes, base.classes)


def test_ref_alt_exchange_keeps_the_trajectory_order():
    """With the contig's search alleles reversed, the canonical order is that of the complemented calls, so
    complementing every call gives the same schedule (junction placements do not depend on the REF/ALT coding)."""
    labels, named, sizes = _random(12)
    base = junctions.schedules(labels, named, sizes, reverse=False)
    flipped = junctions.schedules(labels, (1 - named).astype(np.int8), sizes, reverse=False,
                                  search_alleles_reversed=True)
    np.testing.assert_array_equal(flipped.pairs, base.pairs)


def test_transmission_resets_at_each_component():
    """The joint log likelihood of two components is the sum of the components scored alone, and the per-block sums
    of one component add to its total."""
    rng = np.random.default_rng(13)
    parts, thetas = [], []
    for seed in (14, 15):
        labels, named, sizes = _random(seed, n=4)
        parts.append(junctions.schedules(labels, named, sizes, reverse=False))
        thetas.append(rng.uniform(0.01, 0.2, size=len(sizes) - 1))
    dyads = np.array([(c, p) for c in range(4) for p in range(4) if c != p], dtype=np.int64)
    both = transmission.log_likelihood(dyads, parts, thetas, 0.01)
    alone = [transmission.log_likelihood(dyads, [part], [theta], 0.01) for part, theta in zip(parts, thetas)]
    # sums of the same log terms in another grouping: 1e-10 nats is far above rounding
    np.testing.assert_allclose(both, alone[0] + alone[1], rtol=0, atol=1e-10)
    part, theta = parts[0], thetas[0]
    block_of_bin = np.array([0, 0, 1, 1, 1, 2], dtype=np.int64)
    blocks = transmission.blocks(dyads, np.ascontiguousarray(part.pairs), np.ascontiguousarray(part.classes),
                                 np.ascontiguousarray(part.known), np.ascontiguousarray(theta), part.n_trajectories,
                                 0.01, transmission.homologue_errors(part), block_of_bin, 3)
    np.testing.assert_allclose(blocks.sum(axis=1), alone[0], rtol=0, atol=1e-10)
