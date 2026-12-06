"""PD06 (likelihood half): the joint transmission likelihood of an ordered dyad's four scheduled homologues
(four states (h, s) uniform at a component start; selector stay/switch 1 - theta / theta bounded by the switch floor
and 1/2; copy emission 1 - m or m with m = min(1/2, max(floor, v_c + v_p)), 1 at an unknown label; the three
unexplained homologues as founder mosaics with change probability theta / (T - 1) along minimum-switch alignments,
tied alignments averaged; components add). The sum over the four-state paths is exact: a child homologue that lags
the other by more than the float64 range and leads later is never dropped (4.35)."""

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
    # log-space forward recursion against a plain path sum of < 20 terms per bin: 1e-10 nats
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


# ---------------------------------------------------------------------------------------------- exact sum (4.35)
def _recursion(child, parent, part, theta, floor=FLOOR, scaled=False):
    """The documented model by a plain four-state recursion in Python: (cumulative log mass after each bin
    float64 [B], the smallest relative state mass met). ``scaled=False`` keeps every state's log mass (log-sum-exp:
    nothing can be lost); ``scaled=True`` is the arithmetic of releases up to 4.34 (the four masses rescaled together
    at every bin), valid only while no state underflows."""
    pairs, classes, known = part.pairs, part.classes, part.known
    errors = np.zeros(classes.shape) if part.homologue_error is None else part.homologue_error
    bins = pairs.shape[1]
    alternative = 1.0 / max(1, part.n_trajectories - 1)

    def log_emission(b, h, s):
        if not (known[child, b] and known[parent, b]):
            return 0.0
        m = min(0.5, max(floor, errors[child, b, h] + errors[parent, b, s]))
        return math.log(1.0 - m if classes[child, b, h] == classes[parent, b, s] else m)

    def alignments(sample, b):
        left, right = pairs[sample, b], pairs[sample, b + 1]
        costs = (int(left[0] != right[0]) + int(left[1] != right[1]), int(left[0] != right[1]) + int(left[1] != right[0]))
        return [x for x in (0, 1) if costs[x] == min(costs)], min(costs)

    log_mass = np.array([[math.log(0.25) + log_emission(0, h, s) for s in (0, 1)] for h in (0, 1)])
    offset = 0.0  # mosaic terms of the parent, and the scale removed so far when ``scaled``
    cumulative = np.empty(bins)
    smallest = 0.0
    for b in range(bins):
        if b:
            th = min(0.5, max(SWITCH_FLOOR, theta[b - 1]))
            child_options, _ = alignments(child, b - 1)
            parent_options, parent_changes = alignments(parent, b - 1)
            offset += parent_changes * math.log(th * alternative) + (2 - parent_changes) * math.log(1.0 - th)
            new = np.full((2, 2), -np.inf)
            for cx in child_options:
                for h in (0, 1):
                    h2 = h ^ cx
                    changed = pairs[child, b - 1, 1 - h] != pairs[child, b, 1 - h2]
                    cw = math.log((th * alternative if changed else 1.0 - th) / len(child_options))
                    for px in parent_options:
                        for s in (0, 1):
                            for switch in (0, 1):
                                s2 = (s ^ switch) ^ px
                                value = (log_mass[h, s] + cw + math.log((th if switch else 1.0 - th) / len(parent_options))
                                         + log_emission(b, h2, s2))
                                new[h2, s2] = np.logaddexp(new[h2, s2], value)
            log_mass = new
        total = np.logaddexp.reduce(log_mass.ravel())
        smallest = min(smallest, float(log_mass.min() - total))
        if scaled:
            # the 4.34 arithmetic: probabilities normalised to sum one; a state below the smallest float64 becomes 0
            mass = np.exp(log_mass - total)
            with np.errstate(divide="ignore"):
                log_mass = np.log(mass)
            offset += total
            total = 0.0
        cumulative[b] = offset + total
    return cumulative, smallest


def _two_chain_component(first=220, second=440, theta=0.002):
    """Child (sample 0) carries trajectories 0 and 1 at every bin, the parent (sample 1) trajectories 2 and 3: no
    alignment is ever ambiguous, so the child's two homologues never exchange mass. Trajectory 2 carries trajectory
    1's class over the first ``first`` bins and trajectory 0's class over the following ``second`` bins; trajectory 3
    matches nothing. Copying child homologue 1 explains the first stretch without a mismatch and pays one at every
    later bin; copying homologue 0 pays at every bin of the first stretch and at none later, and is the better
    explanation of the whole component when ``second`` > ``first``."""
    bins = first + second
    table = np.zeros((4, bins), dtype=np.int64)
    table[1] = 1
    table[3] = 5
    table[2, :first] = 1
    pairs = np.zeros((2, bins, 2), dtype=np.int64)
    pairs[0] = [0, 1]
    pairs[1] = [2, 3]
    return schedule(pairs, table), np.full(bins - 1, theta)


def test_a_child_homologue_that_lags_beyond_the_float_range_and_leads_later_is_kept():
    """The regression fixture of the 4.35 fix (lab435 D5; v_d3p2 chr18 F2_c3 | F1_6 in miniature): at the end of the
    first stretch the homologue that explains the whole component is more than 745 nats (the smallest float64) behind
    the other. A pass that rescales the four masses together drops it and returns the other homologue's total, about
    a thousand nats too low and below the probability of a single path of the model."""
    first, second, theta = 220, 440, 0.002
    part, thetas = _two_chain_component(first, second, theta)
    dyads = np.array([[0, 1]])
    cumulative, smallest = _recursion(0, 1, part, thetas)
    assert smallest < -745.0  # the fixture does what it is for: a state beyond the float64 range that later leads
    got = transmission.log_likelihood(dyads, [part], [thetas], FLOOR)[0]
    # the same sum by a plain log-space recursion: totals of about -1e3 nats, rounding of about 1e-11
    np.testing.assert_allclose(got, cumulative[-1], rtol=1e-9, atol=1e-9)
    # one path of the model: child homologue 0 copied from parental trajectory 2 throughout (start 1/4; at every
    # boundary the selector stays, the child's other homologue and the parent's two mosaics do not change)
    one_path = (math.log(0.25) + first * math.log(FLOOR) + second * math.log(1.0 - FLOOR)
                + 4 * (first + second - 1) * math.log(1.0 - theta))
    assert got >= one_path  # a sum over paths is never below one of its paths
    # the jointly rescaled arithmetic of 4.34 loses that homologue: about (second - first) mismatches too low
    lost = _recursion(0, 1, part, thetas, scaled=True)[0][-1]
    assert lost < one_path - 500.0
    # the blocks are the growth of the log total mass over their bins
    block_of_bin = np.repeat(np.arange(3), (first + second) // 3).astype(np.int64)
    blocks = transmission.blocks(dyads, np.ascontiguousarray(part.pairs), np.ascontiguousarray(part.classes),
                                 np.ascontiguousarray(part.known), np.ascontiguousarray(thetas), part.n_trajectories,
                                 FLOOR, transmission.homologue_errors(part), block_of_bin, 3)[0]
    ends = np.flatnonzero(np.diff(np.append(block_of_bin, 3)))
    expected = np.diff(np.concatenate(([0.0], cumulative[ends])))
    # differences of cumulative sums of about 1e3 nats: 1e-8 nats is far above their rounding
    np.testing.assert_allclose(blocks, expected, rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(blocks.sum(), got, rtol=1e-9, atol=1e-8)


@pytest.mark.parametrize("seed", range(4))
def test_equals_the_rescaled_pass_where_no_state_is_lost(seed):
    """Where every state stays inside the float64 range the exact sum and the 4.34 arithmetic are the same number."""
    rng = np.random.default_rng(640 + seed)
    part, theta = random_component(rng, n=3, bins=60, errors=seed % 2 == 0)
    dyads = np.array([[0, 1], [1, 0], [2, 1], [0, 2]])
    got = transmission.log_likelihood(dyads, [part], [theta], FLOOR)
    for value, (c, p) in zip(got, dyads):
        rescaled, smallest = _recursion(int(c), int(p), part, theta, scaled=True)
        assert smallest > -300.0  # nothing near the float64 range in this fixture
        exact, _ = _recursion(int(c), int(p), part, theta)
        # sixty bins of sums of a few terms: 1e-9 nats is far above rounding
        np.testing.assert_allclose(value, rescaled[-1], rtol=0, atol=1e-9)
        np.testing.assert_allclose(value, exact[-1], rtol=0, atol=1e-9)


def _tie_component(first, second, theta=0.002):
    """``_two_chain_component`` with an ambiguous child alignment between the two stretches: the child (sample 0)
    carries trajectories 0 and 1 over the first ``first`` bins and 4 and 5 afterwards, so both of its homologues
    change at that boundary, the straight and the crossed alignments tie and its two homologue chains mix there.
    Before it the chain of homologue 1 leads (trajectory 1 carries the parental trajectory 2's class, trajectory 0
    does not); after it the chain of homologue 0 leads (trajectory 4 carries trajectory 2's class, trajectory 5 does
    not), fed through the tie by the chain that led before."""
    bins = first + second
    table = np.zeros((6, bins), dtype=np.int64)
    table[1] = 1
    table[2, :first] = 1
    table[2, first:] = 7
    table[3] = 5
    table[4] = 7
    table[5] = 9
    pairs = np.zeros((2, bins, 2), dtype=np.int64)
    pairs[0, :first] = [0, 1]
    pairs[0, first:] = [4, 5]
    pairs[1] = [2, 3]
    return schedule(pairs, table), np.full(bins - 1, theta)


@pytest.mark.parametrize("first", [20, 220])
def test_the_two_chains_mix_exactly_at_an_ambiguous_alignment(first):
    """The kernel keeps one scale per child homologue and brings the two to a common scale only where they mix. At
    the tie the lagging chain is 92 nats behind (``first`` = 20: both contribute) or 1,011 nats behind (220: beyond
    the float64 range, so it contributes nothing and takes the leading chain's mass); the sum equals the plain
    log-space recursion in both cases."""
    second = 300
    part, thetas = _tie_component(first, second)
    dyads = np.array([[0, 1], [1, 0]])
    exact = [_recursion(int(c), int(p), part, thetas) for c, p in dyads]
    if first == 220:
        assert exact[0][1] < -745.0  # a state beyond the float64 range before the tie
    got = transmission.log_likelihood(dyads, [part], [thetas], FLOOR)
    # totals of a few hundred nats from sums of a few terms per bin: 1e-9 relative is far above rounding
    np.testing.assert_allclose(got, [e[0][-1] for e in exact], rtol=1e-9, atol=1e-9)
    block_of_bin = np.minimum(np.arange(first + second) * 3 // (first + second), 2).astype(np.int64)
    blocks = transmission.blocks(dyads, np.ascontiguousarray(part.pairs), np.ascontiguousarray(part.classes),
                                 np.ascontiguousarray(part.known), np.ascontiguousarray(thetas), part.n_trajectories,
                                 FLOOR, transmission.homologue_errors(part), block_of_bin, 3)
    ends = np.flatnonzero(np.diff(np.append(block_of_bin, 3)))
    for row, (cumulative, _) in zip(blocks, exact):
        # differences of cumulative sums of up to 1e3 nats: 1e-8 nats is far above their rounding
        np.testing.assert_allclose(row, np.diff(np.concatenate(([0.0], cumulative[ends]))), rtol=1e-9, atol=1e-8)


@pytest.mark.parametrize("seed", range(4))
def test_long_random_components_equal_the_log_space_recursion(seed):
    """Random schedules with frequent ties, unknown bins and label errors, at a small allowance floor (large gaps
    between the two chains): totals and blocks equal the plain log-space recursion."""
    rng = np.random.default_rng(660 + seed)
    part, theta = random_component(rng, n=3, bins=240, errors=seed % 2 == 0)
    theta = np.maximum(theta * 0.05, 1e-4)
    dyads = np.array([[0, 1], [1, 0], [2, 1], [0, 2]])
    floor = 1e-6
    got = transmission.log_likelihood(dyads, [part], [theta], floor)
    block_of_bin = np.minimum(np.arange(240) * 4 // 240, 3).astype(np.int64)
    blocks = transmission.blocks(dyads, np.ascontiguousarray(part.pairs), np.ascontiguousarray(part.classes),
                                 np.ascontiguousarray(part.known), np.ascontiguousarray(theta), part.n_trajectories,
                                 floor, transmission.homologue_errors(part), block_of_bin, 4)
    ends = np.flatnonzero(np.diff(np.append(block_of_bin, 4)))
    for value, row, (c, p) in zip(got, blocks, dyads):
        cumulative, _ = _recursion(int(c), int(p), part, theta, floor=floor)
        # sums of up to a few thousand nats: 1e-9 relative is far above rounding
        np.testing.assert_allclose(value, cumulative[-1], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(row, np.diff(np.concatenate(([0.0], cumulative[ends]))), rtol=1e-9, atol=1e-8)
