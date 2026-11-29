"""PD06 (likelihood half): the joint transmission likelihood of an ordered dyad's four scheduled homologues
(four states (h, s) uniform at a component start; selector stay/switch 1 - theta / theta bounded by the switch floor
and 1/2; copy emission 1 - m or m with m = min(1/2, max(floor, v_c + v_p)), 1 at an unknown label; the three
unexplained homologues as founder mosaics with change probability theta / (T - 1) along minimum-switch alignments,
tied alignments averaged; components add)."""

import math

import numpy as np
import pytest

from haplotype_reconstruction.science.pedigree import transmission
from haplotype_reconstruction.science.pedigree.junctions import ComponentSchedule

pytestmark = pytest.mark.method_unit("pd06")

FLOOR = 0.01  # DirectionParameters.mismatch_probability, the allowance floor
SWITCH_FLOOR = 1e-12  # transmission_switch_floor


def schedule(pairs, table, known=None, errors=None):
    """A ComponentSchedule from trajectory indices pairs [N, B, 2] and a trajectory class table [T, B]."""
    pairs = np.asarray(pairs, dtype=np.int64)
    table = np.asarray(table, dtype=np.int64)
    n, b, _ = pairs.shape
    classes = table[pairs, np.arange(b)[None, :, None]]
    known = np.ones((n, b), dtype=bool) if known is None else np.asarray(known, dtype=bool)
    return ComponentSchedule(pairs, classes, known, int(table.shape[0]), np.zeros(n, np.int64),
                             np.zeros(n, np.int64), trajectory_classes=table,
                             homologue_error=None if errors is None else np.asarray(errors, dtype=np.float64))


def reference(child, parent, part, theta, floor=FLOOR):
    """Independent path sum: enumerate every initial state and every (child alignment, parent alignment, selector
    step) sequence of the documented model, multiply the path weights, add."""
    pairs, classes, known = part.pairs, part.classes, part.known
    errors = np.zeros(classes.shape) if part.homologue_error is None else part.homologue_error
    bins = pairs.shape[1]
    alternative = 1.0 / max(1, part.n_trajectories - 1)

    def emission(b, h, s):
        if not (known[child, b] and known[parent, b]):
            return 1.0
        m = min(0.5, max(floor, errors[child, b, h] + errors[parent, b, s]))
        return 1.0 - m if classes[child, b, h] == classes[parent, b, s] else m

    def alignments(sample, b):
        left, right = pairs[sample, b], pairs[sample, b + 1]
        costs = (int(left[0] != right[0]) + int(left[1] != right[1]), int(left[0] != right[1]) + int(left[1] != right[0]))
        best = min(costs)
        return [x for x in (0, 1) if costs[x] == best], best

    def walk(b, h, s, weight):
        if b == bins - 1:
            return weight
        th = min(0.5, max(SWITCH_FLOOR, theta[b]))
        child_options, _ = alignments(child, b)
        parent_options, parent_changes = alignments(parent, b)
        mosaic = (th * alternative) ** parent_changes * (1.0 - th) ** (2 - parent_changes)
        total = 0.0
        for cx in child_options:
            h2 = h ^ cx
            changed = pairs[child, b, 1 - h] != pairs[child, b + 1, 1 - h2]
            cw = (th * alternative if changed else 1.0 - th) / len(child_options)
            for px in parent_options:
                for switch in (0, 1):
                    s2 = (s ^ switch) ^ px
                    w = cw * (th if switch else 1.0 - th) / len(parent_options)
                    total += walk(b + 1, h2, s2, weight * mosaic * w * emission(b + 1, h2, s2))
        return total

    return math.log(sum(walk(0, h, s, 0.25 * emission(0, h, s)) for h in (0, 1) for s in (0, 1)))


def random_component(rng, n=3, bins=5, trajectories=4, classes=3, errors=True, unknown=0.15):
    table = rng.integers(0, classes, size=(trajectories, bins))
    # mostly persistent trajectories with occasional switches, so alignments and ties both occur
    pairs = np.empty((n, bins, 2), dtype=np.int64)
    pairs[:, 0] = rng.integers(0, trajectories, size=(n, 2))
    for b in range(1, bins):
        switch = rng.random((n, 2)) < 0.3
        pairs[:, b] = np.where(switch, rng.integers(0, trajectories, size=(n, 2)), pairs[:, b - 1])
    known = rng.random((n, bins)) > unknown
    err = rng.uniform(0.0, 0.3, size=(n, bins, 2)) if errors else None
    theta = rng.uniform(0.0, 0.3, size=bins - 1)
    return schedule(pairs, table, known, err), theta


@pytest.mark.parametrize("seed", range(6))
def test_agrees_with_an_independent_path_sum(seed):
    rng = np.random.default_rng(600 + seed)
    part, theta = random_component(rng, errors=seed % 2 == 0)
    dyads = np.array([[0, 1], [1, 0], [2, 0], [0, 2]])
    got = transmission.log_likelihood(dyads, [part], [theta], FLOOR)
    expected = [reference(int(c), int(p), part, theta) for c, p in dyads]
    # forward recursion with per-bin rescaling against a plain path sum of < 20 terms per bin: 1e-10 nats
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)


def test_independent_components_add():
    rng = np.random.default_rng(61)
    (a, ta), (b, tb) = random_component(rng), random_component(rng, bins=4)
    dyads = np.array([[0, 1], [2, 1]])
    joint = transmission.log_likelihood(dyads, [a, b], [ta, tb], FLOOR)
    separate = transmission.log_likelihood(dyads, [a], [ta], FLOOR) + transmission.log_likelihood(dyads, [b], [tb], FLOOR)
    np.testing.assert_allclose(joint, separate, rtol=0, atol=1e-10)  # the same per-component sums


def test_single_bin_closed_form():
    """One bin, child classes (x, y), parent classes (x, z): (1/4)[(1 - m) + 3m] = (1 + 2m) / 4."""
    table = np.array([[0], [1], [2]])
    part = schedule([[[0, 1]], [[0, 2]]], table)
    value = transmission.log_likelihood(np.array([[0, 1]]), [part], [np.empty(0)], FLOOR)[0]
    np.testing.assert_allclose(value, math.log((1 + 2 * FLOOR) / 4), rtol=1e-9)


def test_label_errors_raise_the_allowance():
    """m = min(1/2, max(floor, v_c + v_p)): allowances 0.1 + 0.15 give m = 0.25 on the matching pair, the floor
    when the errors are tiny, and 1/2 when they sum above it."""
    table = np.array([[0], [1], [2]])
    for vc, vp, m in ((0.1, 0.15, 0.25), (0.001, 0.002, FLOOR), (0.4, 0.3, 0.5)):
        errors = np.full((2, 1, 2), 0.0)
        errors[0, 0, 0], errors[1, 0, 0] = vc, vp
        part = schedule([[[0, 1]], [[0, 2]]], table, errors=errors)
        value = transmission.log_likelihood(np.array([[0, 1]]), [part], [np.empty(0)], FLOOR)[0]
        # only (h, s) = (0, 0) compares equal classes; the three others use the floor (their errors are 0)
        others = sum(min(0.5, max(FLOOR, e)) for e in (vc + 0.0, 0.0 + vp, 0.0))
        np.testing.assert_allclose(value, math.log(0.25 * ((1 - m) + others)), rtol=1e-9)


@pytest.mark.parametrize("trajectories", [1, 4])
def test_unknown_labels_give_only_the_mosaic_and_selector_terms(trajectories):
    """With every label unknown the copy emission is 1, the selector sums to one, and an unswitching schedule leaves
    the three mosaic homologues: log L = 3 sum log(1 - theta)."""
    bins = 6
    table = np.zeros((trajectories, bins), dtype=np.int64)
    pairs = np.zeros((2, bins, 2), dtype=np.int64)
    if trajectories > 1:
        pairs[0, :, 1] = 1
        pairs[1] = [2, 3]
    part = schedule(pairs, table, known=np.zeros((2, bins), bool))
    theta = np.array([0.01, 0.2, 0.05, 0.3, 0.1])
    value = transmission.log_likelihood(np.array([[0, 1], [1, 0]]), [part], [theta], FLOOR)
    np.testing.assert_allclose(value, 3 * np.log1p(-theta).sum(), rtol=1e-9)


def test_selector_probability_is_bounded_by_the_floor_and_one_half():
    rng = np.random.default_rng(62)
    part, theta = random_component(rng, bins=3)
    dyads = np.array([[0, 1]])
    low = transmission.log_likelihood(dyads, [part], [np.array([0.0, 0.2])], FLOOR)
    floor = transmission.log_likelihood(dyads, [part], [np.array([SWITCH_FLOOR, 0.2])], FLOOR)
    high = transmission.log_likelihood(dyads, [part], [np.array([0.7, 0.2])], FLOOR)
    half = transmission.log_likelihood(dyads, [part], [np.array([0.5, 0.2])], FLOOR)
    np.testing.assert_array_equal(low, floor)  # the same clipped value enters: exact
    np.testing.assert_array_equal(high, half)


@pytest.mark.parametrize("seed", range(3))
def test_homologue_order_and_trajectory_labels_do_not_matter(seed):
    rng = np.random.default_rng(630 + seed)
    part, theta = random_component(rng)
    dyads = np.array([[0, 1], [1, 2], [2, 0]])
    base = transmission.log_likelihood(dyads, [part], [theta], FLOOR)
    # swap the two scheduled homologues of every sample (labels, classes and allowances together)
    swapped = schedule(part.pairs[:, :, ::-1], part.trajectory_classes, part.known,
                       None if part.homologue_error is None else part.homologue_error[:, :, ::-1])
    np.testing.assert_allclose(transmission.log_likelihood(dyads, [swapped], [theta], FLOOR), base, rtol=0, atol=1e-10)
    # renumber the trajectories (their classes move with them)
    perm = rng.permutation(part.n_trajectories)
    table = np.empty_like(part.trajectory_classes)
    table[perm] = part.trajectory_classes
    relabelled = schedule(perm[part.pairs], table, part.known, part.homologue_error)
    np.testing.assert_allclose(transmission.log_likelihood(dyads, [relabelled], [theta], FLOOR), base, rtol=0,
                               atol=1e-10)


def _trio_schedule(crossover: bool):
    """Parent p (sample 1) carries trajectories A, B; child c (sample 0) carries the transmitted copy (A, or A then B
    with a crossover at the middle) and an untransmitted C. Classes: A 0, B 1, C 2 at every bin."""
    bins = 10
    table = np.array([[0] * bins, [1] * bins, [2] * bins])
    pairs = np.zeros((2, bins, 2), dtype=np.int64)
    pairs[1] = [0, 1]
    pairs[0, :, 1] = 2
    if crossover:
        pairs[0, bins // 2:, 0] = 1
    return schedule(pairs, table), np.full(bins - 1, 0.05)


def test_a_crossover_in_the_transmitted_homologue_orients_the_dyad():
    part, theta = _trio_schedule(crossover=True)
    forward, reverse = transmission.log_likelihood(np.array([[0, 1], [1, 0]]), [part], [theta], FLOOR)
    # the reverse direction pays a mismatch (log 0.01 = -4.6) at each of the five bins after the crossover
    assert forward - reverse > 10.0


def test_an_unrecombined_transmitted_homologue_is_near_neutral():
    """Forward and reverse explain the same mosaics: a fraction of a nat at most (identifiability limit)."""
    part, theta = _trio_schedule(crossover=False)
    forward, reverse = transmission.log_likelihood(np.array([[0, 1], [1, 0]]), [part], [theta], FLOOR)
    assert abs(forward - reverse) < 1.0


def test_cost_does_not_depend_on_the_founder_count():
    """Four states whatever T: the same schedule under T = 2, 8 and 30 labels gives the documented closed form of an
    unswitching, unknown-label component, (its change probability theta / (T - 1) never enters)."""
    bins = 4
    for t in (2, 8, 30):
        table = np.zeros((t, bins), dtype=np.int64)
        pairs = np.zeros((2, bins, 2), dtype=np.int64)
        pairs[0, :, 1] = 1
        pairs[1] = [t - 2, t - 1]
        part = schedule(pairs, table, known=np.zeros((2, bins), bool))
        theta = np.full(bins - 1, 0.1)
        value = transmission.log_likelihood(np.array([[0, 1]]), [part], [theta], FLOOR)[0]
        np.testing.assert_allclose(value, 3 * (bins - 1) * math.log(0.9), rtol=1e-9)
