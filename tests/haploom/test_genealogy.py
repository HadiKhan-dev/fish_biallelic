"""Independent coalescent, reattachment, branch and interval checks."""

import numpy as np
import pytest

from haploom.genealogy import Genealogy

POPS = {
    "lake": {"size": 5, "parent": "old", "split_generations": 20},
    "river": {"size": 8, "parent": "base", "split_generations": 30},
    "base": {"size": 20},
    "old": {"size": 10, "parent": "base", "split_generations": 20},
}


@pytest.mark.parametrize("bit_generator", [np.random.PCG64, np.random.Philox])
def test_two_copies_wait_for_last_split_and_orient_to_first_named_population(bit_generator):
    def stream():
        return np.random.Generator(bit_generator(39))

    source = Genealogy(POPS, ("river",), None, 0.0)
    args = [0], [6], np.ones((1, 2), bool)
    m, bp, weight = source.separating(stream(), *args)
    # Neither lineage can coalesce until age 30. Thereafter the first
    # unit exponential is scaled by 2 Ne and both branches have that age.
    expected = 30 + 40 * stream().exponential()
    # Rounding much smaller than a generation or a physical coordinate.
    np.testing.assert_allclose([m, bp, weight], [[0], [6], [2 * expected]], rtol=1e-9, atol=1e-10)
    # Repeated, unsorted structural anchors on a completely flat map.
    sites = [0] * 4, [21, 6, 11, 21], [1.0, 0.0, 0.74, 0.26]
    raw = source.mutations(stream(), *args, *sites)
    assert raw.dtype == np.int8
    np.testing.assert_array_equal(raw, [[0, 1, 0, 1], [1, 0, 1, 0]])
    np.testing.assert_array_equal(raw[0] ^ raw[-1], np.ones(4, int))
    copy = source.mutations(stream(), *args, *sites, exclude_reference=True)
    np.testing.assert_array_equal(copy, [[1] * 4, [0] * 4])


@pytest.mark.parametrize("split", [0, 200])
def test_two_leaf_smc_prime_cut_clock_and_conditional_regraft_law(split):
    child, root = 10, 100
    pops = {p: {"size": child, "parent": "root", "split_generations": split} for p in ("a", "b")}
    pops["root"] = {"size": root}
    g = Genealogy(pops, ("a",), "b", 40)
    x, bp, lengths = g.separating(np.random.default_rng(801), [0], [1], [[True, True]])
    assert len(x) > 5000 and np.all(np.diff(x) > 0) and np.isneginf(bp[1:]).all()
    assert (lengths > 2 * split).all()
    waits = np.diff(x) * lengths[:-1]
    # Conditional on the old tree, each completed event has its own Exp(1)
    # clock. Six standard errors allow for the censored final interval.
    assert abs(waits.mean() - 1) < 6 / np.sqrt(len(waits))

    # Given height h, cut time is uniform in [0,h]. Below the split the
    # detached lineage can hit only itself. Integrating survival over that
    # part gives a. Above the split, survival through both available branches
    # to h gives a taller tree. A prior hit chooses self or sibling equally.
    h = lengths[:-1] / 2
    a = -2 * child * np.expm1(-split / (2 * child))
    survival = np.exp(-(h - split) / root)
    b = root * (1 - survival)
    up = (a * survival + b) / h
    down = (a * (1 - survival) + h - split - b) / (2 * h)
    delta = np.diff(lengths)
    # A self-return preserves the tree. The tolerance is minute on the
    # scale of generations. Compare event frequencies to conditional means,
    # allowing six times the largest Bernoulli standard error.
    for events, expected in ((delta > 1e-8, up), (delta < -1e-8, down),
                             (np.abs(delta) <= 1e-8, 1 - up - down)):
        assert abs(events.mean() - expected.mean()) < 3 / np.sqrt(len(events))


@pytest.mark.parametrize("exclude", [False, True])
def test_three_leaf_pair_distances_recover_each_mutation_probability(exclude):
    g = Genealogy(POPS, ("lake", "river"), "lake", 0.8)
    all_rows = np.ones((1, 3), bool)
    seed = 728
    rng = np.random.default_rng(seed)
    x, _, lengths = g.separating(rng, [0], [1], all_rows)
    pairs = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], bool)
    # Distances are twice the pair MRCA times. The closest pair is a
    # cherry, and the other two times must be the same root height.
    times = np.stack([g.separating(np.random.default_rng(seed), [0], [1], row[None, :])[2]
                      for row in pairs], axis=1) / 2
    early, late, height = np.sort(times, axis=1).T
    assert len(x) > 10 and np.all(height > 30)
    # Linear identities allow far more than rounding at these tree heights.
    np.testing.assert_allclose(late, height, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(lengths, early + 2 * height, rtol=1e-9, atol=1e-10)

    # Encode each possible clade as a bitmask. Each terminal edge of the
    # cherry has length early and the remaining terminal edge has height.
    cherry = np.array([3, 5, 6])[np.argmin(times, axis=1)]
    expected = np.zeros((len(x), 8))
    expected[:, [1, 2, 4]] = early[:, None]
    expected[np.arange(len(x)), 7 - cherry] = height
    expected[np.arange(len(x)), cherry] = height - early
    if exclude:
        expected[:, 4:] = 0
    expected /= expected.sum(axis=1, keepdims=True)
    # A grid of uniform midpoints at each cut itself checks which tree
    # owns the site. The caller, independently, supplied every branch draw.
    n = 256
    uniforms = np.tile((np.arange(n) + 0.5) / n, len(x))
    row = np.repeat(np.arange(len(x)), n)
    replay = np.random.default_rng(seed)
    states = g.mutations(replay, [0], [1], all_rows, x[row], row + 1, uniforms, exclude_reference=exclude)
    assert np.isin(states, [0, 1]).all()
    clade = np.array([1, 2, 4]) @ states
    assert (expected[row, clade] > 0).all()
    observed = np.bincount(8 * row + clade, minlength=len(x) * 8).reshape(-1, 8) / n
    # The rounding at either end of an interval contributes at most half a cell.
    np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1 / n)
    np.testing.assert_array_equal(rng.bit_generator.random_raw(8), replay.bit_generator.random_raw(8))


def test_physical_carries_on_a_plateau_at_a_cut_and_at_the_terminal_coordinate():
    g = Genealogy(POPS, ("lake", "river"), "base", 1.0)
    seed = 43
    rows = np.array([[1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 0, 0]], bool)
    trees, _, _ = g.separating(np.random.default_rng(seed), [0], [1], rows[:1])
    cut = trees[1]
    segments = [0, 0, cut, cut, 1], [1, 50, 100, 110, 200], rows
    m, bp, weights = g.separating(np.random.default_rng(seed), *segments)
    assert len(m) == len(trees) + 4
    # The genetic change precedes the new physical segments at that coordinate.
    np.testing.assert_allclose(m[:5], [0, 0, cut, cut, cut], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(bp[:5], [1, 50, -np.inf, 100, 110], rtol=1e-9, atol=1e-10)
    # Two singleton segments bracket a tied cut and the terminal singleton
    # has zero mass at its own point. Positive masses are far above rounding.
    np.testing.assert_array_equal(np.flatnonzero(weights < 1e-9), [1, 2, len(weights) - 1])
    raw = g.mutations(np.random.default_rng(seed), *segments, [0, cut, cut, 1], [49, 100, 110, 199],
                      [0.25, 0.9, 0.1, 0.75])
    np.testing.assert_array_equal((raw.T * rows[[0, 2, 3, 3]]).sum(axis=1), [1] * 4)
    for x, position in [(0, 50), (cut, 99), (1, 200)]:
        with pytest.raises(ValueError, match="zero separating"):
            g.mutations(np.random.default_rng(seed), *segments, [x], [position], [0.5])


@pytest.mark.parametrize("copies", [30, 120])
def test_source_count_and_marker_count_are_distinct_from_physical_span(copies):
    g = Genealogy(POPS, ("lake", "river") * (copies // 2), "old", 0.15)
    rng = np.random.default_rng(507)
    carried = rng.random((1, copies + 1)) < 0.5
    segment = [0], [1], carried
    bp = np.arange(1, 2_000_000_000, 1_000_000)
    sites = np.linspace(0, 0.15, len(bp))
    uniforms = rng.random(len(bp))
    state = g.mutations(np.random.default_rng(8), *segment, sites, bp, uniforms)
    assert state.shape == (copies + 1, len(bp)) and state.dtype == np.int8
    assert np.ptp(state[carried[0]], axis=0).all()
    order = rng.permutation(len(bp))
    again = g.mutations(np.random.default_rng(8), *segment, sites[order], bp[order], uniforms[order])
    np.testing.assert_array_equal(again, state[:, order])


@pytest.mark.parametrize("change, reason", [
    ({"lake": {"size": 1}}, "one root"),
    ({"lake": {"size": 1, "parent": "ghost", "split_generations": 3}}, "unknown"),
    ({"old": {"size": 1, "parent": "lake", "split_generations": 20}}, "cycle"),
    ({"old": {"size": 1, "parent": "base", "split_generations": 3}}, "child split"),
    ({"old": {"size": 1, "parent": "base"}}, "split_generations"),
    ({"base": {"size": 1, "split_generations": 20}}, "root"),
    ({"base": {"size": 0}}, "positive"),
    ({"base": {"size": np.inf}}, "finite"),
])
def test_population_tree_validation(change, reason):
    with pytest.raises(ValueError, match=reason):
        Genealogy(POPS | change, ("lake",), "base", 0)


def test_unknown_copies_and_invalid_segment_or_site_axes():
    with pytest.raises(ValueError, match="reference"):
        Genealogy(POPS, ("lake",), "missing", 0)
    g = Genealogy(POPS, ("lake",), "base", 1)
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError, match="segment starts"):
        g.separating(rng, [0, 1], [2, 2], np.ones((2, 2), bool))
    with pytest.raises(ValueError, match="carried"):
        g.separating(rng, [0], [1], np.ones((1, 1), bool))
    with pytest.raises(ValueError, match="uniforms"):
        g.mutations(rng, [0], [1], [[True, True]], [0], [1], [np.nan])
    assert g.mutations(rng, [0], [1], [[True, True]], [], [], []).shape == (2, 0)
