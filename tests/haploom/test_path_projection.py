"""Independent ordered-history checks of the coherent smaller panel proposal."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from haploom.path_projection import _pivots, _terms, _trace, project
from haploom.path_search import Grid
from haploom.path_sum import score


def _read_only(x):
    result = np.ascontiguousarray(x).view()
    result.flags.writeable = False
    return result


def _close(actual, expected):
    # Log reductions differ in order even over the tiny four-copy table.
    # Allow accumulated rounding well below a meaningful likelihood gain.
    np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-9, equal_nan=False)


@pytest.mark.parametrize("background, reset, scale", [
    (0., 0., 4000.), (.1, .03, 1.), (.3, 1., 2.),
    # A vanishing unexplained weight and a high-contrast ordinary
    # observation. Both calculations must retain the rare trajectories.
    (1.e-90, .03, 1100.), (.1, 0., 4000.),
])
def test_two_bin_omissions_against_ordered_pairs(background, reset, scale):
    # A local alias can have several chromosome occupants. The background
    # is last even when the two bins have different numbers of local rows.
    x = np.cos(np.arange(27).reshape(3, 3, 3))
    y = np.sin(np.arange(75).reshape(3, 5, 5))
    a = (x + x.swapaxes(1,2) - 2.) * scale
    b = (y + y.swapaxes(1,2) - 2.) * scale
    a[:, -1, -1] = b[:, -1, -1] = 0.
    labels = _read_only(np.array([[0, 0, 1, 1, 2], [2, 1, 3, 0, 4]]))
    samples, k = len(a), labels.shape[1]-1
    first = np.full(k-1, (1.-background)/(k-1))
    pi = np.r_[first, background]
    with np.errstate(divide="ignore"):
        lp = np.log(pi)
        prior = _read_only(np.log(np.r_[pi[0], pi]))
        transition = np.log((1.-reset)*np.eye(k) + reset*pi)
    observations = _read_only(np.hstack((a.reshape(samples,-1), b.reshape(samples,-1))))
    offsets = _read_only(np.array([0, 9, 34]))
    args = observations, offsets, labels, prior
    start = _terms(0, samples, 0, 0, 0., True, *args)
    cross = _terms(0, samples, 0, 1, reset, False, *args)
    locked = _terms(0, samples, 0, 1, reset, True, *args)
    _close(locked.diagonal(), cross.diagonal())
    for i,j in product(range(k), repeat=2):
        old = np.flatnonzero(np.arange(k+1) != i)
        new = np.where(old == j, i, old)
        left = labels[0, old]
        right = labels[1, new]
        before = a[:, left[:,None], left] + lp[:,None] + lp
        after = b[:, right[:,None], right]
        # Enumerate both copies before and after the cut. This includes
        # double changes, redraws retaining the same slot and plateaus.
        joint = (before[...,None,None] + transition[None,:,None,:,None]
                 + transition[None,None,:,None,:] + after[:,None,None])
        first_log = logsumexp(before, axis=(1,2)).sum()
        pair_log = logsumexp(joint, axis=(1,2,3,4)).sum()
        _close(start[i,i], first_log)
        _close(cross[i,j], pair_log-first_log)


def test_omission_chain_against_all_block_assignments():
    # Four observed blocks. The first and last each cover two bins, and
    # an intervening blank block carries the previous representative.
    labels = np.array([0, 0, 1, 3, 4, 4])
    t = np.arange(54).reshape(6, 3, 3)
    scores = np.sin(2.7*t) + np.cos(.1*t)
    options = np.array(list(product(range(3), repeat=4)))
    paths = options[:, [0,0,1,2,3,3]]
    rows = scores[0, paths[:,0], paths[:,0]]
    rows += scores[np.arange(1,6), paths[:,:-1], paths[:,1:]].sum(axis=1)
    assert np.diff(np.sort(rows)[-2:])[0] > 1.e-6
    expected = options[rows.argmax(), [0,1,1,2,3]]
    np.testing.assert_array_equal(_trace(scores, labels, 5), expected)


def test_omission_ties_use_the_shared_nomination_tolerance():
    from haploom.path_search import _SCORE_TOLERANCE

    # The cut and final slot each have a near-tie. The selected prefix
    # carries its own score. A resolved difference keeps its advantage.
    factors = np.zeros((2, 2, 2))
    factors[0, 1, 1] = factors[1, :, 1] = .25*_SCORE_TOLERANCE
    np.testing.assert_array_equal(_trace(factors, np.arange(2), 2), [0, 0])
    np.testing.assert_array_equal(_trace(8*factors, np.arange(2), 2), [1, 1])


def _example(paths, reset, empty=()):
    bins = len(paths)
    n = 3
    m = n+1
    # Each sample strongly supports one distinct homozygote.
    wrong = np.arange(m)[None, :] != np.arange(n)[:,None]
    gl = -12.*(wrong.astype(float)[:, :, None] + wrong[:,None,:])
    packed = np.repeat(gl[:,None], bins, axis=1)
    packed[:,empty] = 0.
    grid = Grid(packed.reshape(n,-1), np.arange(bins+1)*m*m, np.full(bins,n),
                np.asarray(reset), np.column_stack((np.arange(bins), np.arange(1,bins+1))),
                np.arange(bins), .005,
                np.repeat(packed.reshape(n,-1)[..., None], 2, axis=2) - np.log(2.))
    return grid, SimpleNamespace(paths=paths)


@pytest.mark.parametrize("rate", [0., .17])
def test_restore_private_content_split_across_slots(rate):
    paths = np.array([[1,0,1,2],[0,2,1,2],[0,1,0,2],[0,1,2,1]])
    original = paths.copy()
    grid, panel = _example(paths, np.full(3, rate))
    smaller, augmented = project(grid, panel)
    np.testing.assert_array_equal(panel.paths, original)
    np.testing.assert_array_equal(augmented[:, :-1], smaller)
    np.testing.assert_array_equal(np.sort(augmented, axis=1), np.sort(original, axis=1))
    np.testing.assert_array_equal(np.sort(smaller, axis=1), np.tile(np.arange(3), (4,1)))
    assert not np.diff(smaller, axis=0).any()

    # The final chromosome comparison covers all observations in order.
    def full(candidate):
        return score(*grid.args(candidate, np.full(3, 1/3))).sum()

    for j in range(4):
        assert full(smaller) > full(np.delete(paths, j, axis=1)) + 1.

    padded = np.insert(paths[:,[3,0,1,2]], 2, paths[1,[3,0,1,2]], axis=0)
    half = 1.-np.sqrt(1.-rate)
    moved = project(*_example(padded, [rate, half, half, rate], [2]))[0]
    np.testing.assert_array_equal(moved[[0,1,3,4]][:,np.argsort(moved[0])],
                                  smaller[:,np.argsort(smaller[0])])
    blank, representative = project(*_example(paths, np.full(3,rate), slice(None)))
    np.testing.assert_array_equal(representative, paths)
    np.testing.assert_array_equal(blank, paths[:,:-1])


def test_tied_omission_evidence_does_not_create_a_pivot():
    # Either end of either interval can be suppressed. The last bin
    # uniquely needs slot two omitted. Propagate that same omission
    # through both preceding ties without favoring slot zero.
    blocks = np.arange(3)
    factors = np.zeros((3, 3, 3))
    factors[-1, :, 2] = 1.
    factors[1, 1, 0] = 1.e-9
    np.testing.assert_array_equal(_trace(factors, blocks, 3), [2, 2, 2])
    # A supported change still wins by its score.
    factors[1, 1, 0] = .1
    np.testing.assert_array_equal(_trace(factors, blocks, 3), [1, 0, 2])


def test_single_change_nominations_match_enumerated_paths():
    # The second dictionary is blank. There is no pivot between two
    # bins of the same dictionary, even when its edge has a high score.
    blocks = np.array([0, 0, 2, 3, 4, 4])
    terms = np.random.default_rng(1723).normal(size=(len(blocks), 4, 4))
    terms[1, 0, 1] = 50.
    expected = {}
    for i, j in product(range(4), repeat=2):
        if i == j:
            continue
        options = []
        for c in np.unique(blocks)[1:]:
            absent = np.where(blocks < c, i, j)
            v = terms[0, i, i] + terms[np.arange(1, len(blocks)), absent[:-1], absent[1:]].sum()
            options.append((v, c))
        expected[i, j] = max(options)
    ranked = _pivots(terms, blocks, 4)
    assert [(i, j) for i, j, _, _ in ranked] == sorted(expected, key=expected.get, reverse=True)[:4]
    for i, j, cut, value in ranked:
        score, change = expected[i, j]
        assert cut == change
        _close(value, score)

    # A class too large for the complete fit allowance cannot be
    # resolved by row order or an insignificant perturbation.
    tied = np.zeros_like(terms)
    tied[2, 0, 1] = 1.e-9
    assert not _pivots(tied, blocks, 4)
    assert not _pivots(terms[:2], blocks[:2], 4)


@pytest.mark.parametrize("reverse", [True, False])
def test_pivot_rejoins_the_observed_arms_before_losing_a_row(reverse):
    from haploom import path_resolution, path_search

    # Two names each carry a different end of row 2. All three
    # homozygotes distinguish all names in every bin.
    paths = np.array([[0, 1, 2, 1], [0, 1, 2, 1], [0, 1, 0, 2], [0, 1, 0, 2]])
    if reverse:
        paths = paths[::-1, [1, 3, 2, 0]]
    grid, seed = _example(paths, np.full(3, .002))
    fitted = path_search.fit(grid, seed.paths)
    result = path_resolution._reduce(grid, fitted)
    truth = np.tile(np.arange(3), (4, 1))
    assert path_search._signature(result.paths) == path_search._signature(truth)
    np.testing.assert_array_equal(seed.paths, fitted.paths)


@pytest.mark.parametrize("reverse", [False, True])
def test_late_reduction_needs_a_stronger_whole_fit(reverse):
    from haploom import path_resolution, path_search

    # The four-row result lacks the third homozygote. The five-row
    # proposal retains both of its arms on different words. Reopening
    # must actually recover all three, independent of row order.
    raw = np.array([[0, 1, 2, 1, 2], [0, 1, 2, 1, 0], [0, 1, 0, 2, 1],
                    [0, 1, 0, 2, 0], [0, 1, 0, 2, 0]])
    broken = np.array([[0, 1, 0, 1], [0, 1, 1, 0], [0, 1, 1, 0],
                       [0, 1, 0, 1], [0, 1, 0, 1]])
    rate = np.array([.01, .001, .02, .003])
    if reverse:
        raw, broken, rate = raw[::-1, ::-1], broken[::-1, ::-1], rate[::-1]
    g, _ = _example(raw, rate)
    start = path_search.fit(g, broken)
    large = path_search.fit(g, raw)
    truth = path_search.fit(g, np.tile(np.arange(3), (5, 1)))
    history = []
    recovered = path_resolution.narrower(g, start, history, [large, large])
    assert recovered is not None
    assert path_search._signature(recovered.paths) == path_search._signature(truth.paths)
    assert history[-1]["gain"] > 1.
    # A correct arrangement already covers all three. No earlier
    # proposal can justify removing a real sequence here.
    assert path_resolution.narrower(g, truth, [], [large, start]) is None
