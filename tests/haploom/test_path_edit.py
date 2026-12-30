"""Score every possible single-row edit against fresh chromosome fits at fixed p."""

from dataclasses import replace

import numpy as np
import pytest

from haploom.path_edit import changes
from haploom.path_search import Grid, Panel
from haploom.path_sum import score


def _check(actual, expected):
    # Full scores sum many more normalizers than a one-bin contraction.
    # The tolerance covers roundoff but is well below decision margins.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _fixture(deep, linked=False):
    rng = np.random.default_rng(7581)
    rows = np.array([2, 4, 1, 3])
    offsets = np.r_[0, np.cumsum((rows + 1)**2)]
    matrices = []
    for r in rows:
        t = rng.normal(size=(7, r+1, r+1))
        matrices.append((t+t.swapaxes(1, 2)).reshape(7, -1))
    pair = np.hstack(matrices)
    if deep:
        pair[:, :offsets[2]] *= 1000
    pair[-1] = 0  # Whole sample missing.
    grid = Grid(pair, offsets, rows, np.array([0., .03, 1.]), np.array([[0, 2], [2, 4]]),
                np.arange(4), 0. if deep else .13,
                np.repeat(pair[..., None], 2, axis=2) - np.log(2.))
    if linked:
        # Incoming roles need not be equiprobable. Exercise both terms
        # of a non-symmetric transfer and repeated global aliases.
        grid.transfer[:-1] += rng.normal(size=grid.transfer[:-1].shape)
    paths = np.array([[0, 0, 1], [1, 0, 1], [0, 0, 0], [1, 2, 0]])
    frequency = np.array([.18, .51, .31])
    baseline = score(*grid.args(paths, frequency))
    panel = Panel(paths, frequency, baseline.sum(), baseline, True, 1)
    return grid, panel


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("linked", [False, True])
def test_every_replacement_including_repeated_dropped_and_unexplained_partners(deep, linked):
    grid, panel = _fixture(deep, linked)
    messages = grid.messages(panel, flanks=True)
    gain = changes(grid, panel, messages=messages)
    assert gain.shape == (4, 3, 4)
    for b, k in enumerate(grid.rows):
        assert np.isneginf(gain[b, :, k:]).all()
        for i in range(3):
            for v in range(k):
                proposal = panel.paths.copy()
                proposal[b, i] = v
                value = score(*grid.args(proposal, panel.frequency))
                _check(gain[b, i, v], (value - panel.log_likelihood).sum())
    # Rejected proposals must leave the outside messages usable.
    _check(changes(grid, panel, messages=messages), gain)
    _check(changes(grid, panel), gain)
    _check(messages.log_likelihood, panel.log_likelihood)


def test_replacing_the_only_named_path_preserves_a_tiny_untouched_mass():
    # The unknown pair alone can explain a replacement. Cross the safe
    # scaling bound and then the edge of the ordinary exponential range.
    loss = np.array([20., 320., 360., 850.])
    data = np.full((len(loss), 9, 2), -3000.)
    data[:, 0, 0] = 0.
    data[:, 8, 0] = -loss
    data[:, 8, 1] = -loss - 2.
    grid = Grid(np.zeros((len(loss), 9)), np.array([0, 9]), np.array([2]), np.empty(0),
                np.array([[0, 1]]), np.array([0]), .01, data)
    paths, p = np.array([[0]]), np.array([1.])
    baseline = score(*grid.args(paths, p))
    panel = Panel(paths, p, baseline.sum(), baseline, True, 1)
    expected = score(*grid.args(1-paths, p)) - baseline
    _check(changes(grid, panel)[0, 0, 1], expected.sum())
    _check(changes(grid, replace(panel, paths=1-paths))[0, 0, 0], -expected.sum())


def test_plateau_scale_belongs_to_observations_across_widths(monkeypatch):
    from haploom import path_sum

    grid, panel = _fixture(False, linked=True)
    bound = path_sum._log_floor
    seen = []

    def record(*args):
        seen.append(len(args[0]))
        return bound(*args)

    monkeypatch.setattr(path_sum, "_log_floor", record)
    smaller = replace(panel, paths=panel.paths[:, :2], frequency=np.array([.3, .7]))
    for trial in (panel, smaller, panel):
        msg = grid.messages(trial, flanks=True)
        _check(msg.log_likelihood, score(*grid.args(trial.paths, trial.frequency)))
    # Only the uncompressed grid has a zero gap. Every independent
    # full score above computes its own short bound after compaction.
    assert len(seen) == 4
    deeper = replace(grid, transfer=10.*grid.transfer)
    before = len(seen)
    new = deeper.messages(smaller, flanks=True)
    assert len(seen) == before+1
    _check(new.log_likelihood, score(*deeper.args(smaller.paths, smaller.frequency)))


def test_committing_one_change_invalidates_the_old_flanks():
    grid, panel = _fixture(False)
    first = changes(grid, panel)
    b, i, v = np.unravel_index(np.argmax(first), first.shape)
    assert first[b, i, v] > .1
    paths = panel.paths.copy()
    paths[b, i] = v
    # Only the test collects these tiny iterators, to replay bins in reverse.
    reverse = replace(grid, map_work=lambda work, jobs: map(work, reversed(tuple(jobs))))
    moved = replace(panel, paths=paths)
    after = changes(reverse, moved)
    _check(after[b, i, panel.paths[b, i]], -first[b, i, v])
    _check(after, changes(grid, moved))
    other = 1 if b == 0 else 0
    modified = paths.copy()
    candidate = (paths[other, 0] + 1) % grid.rows[other]
    modified[other, 0] = candidate
    expected = score(*grid.args(modified, panel.frequency)) - score(*grid.args(paths, panel.frequency))
    _check(after[other, 0, candidate], expected.sum())
    with pytest.raises(ValueError, match="flanks"):
        changes(grid, panel, messages=grid.messages(panel))


@pytest.mark.parametrize("bins", [1, 2])
def test_seed_reaches_the_prepared_edit_kernel(bins):
    from numba import typeof
    from haploom import kernels, path_search

    # A broadcast over a single bin can be contiguous while still
    # read-only. Both shapes must enter the same prepared specialization.
    rows = np.full(bins, 2)
    pair = np.zeros((2, bins*9))
    grid = Grid(pair, np.arange(bins+1)*9, rows, np.full(bins-1, .02),
                np.array([[0, bins]]), np.arange(bins), .1,
                np.repeat(pair[..., None], 2, axis=2) - np.log(2.))
    paths = path_search.seed(grid)
    np.testing.assert_array_equal(paths, np.tile([0, 1], (bins, 1)))
    panel = path_search.fit(grid, paths)
    expected = kernels._requirements()["path-edits"][-1]
    assert typeof(paths) == expected[4]
    _check(changes(grid, panel), 0.)
