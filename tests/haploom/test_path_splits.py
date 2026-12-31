"""Direct ordered-pair sums and full-word enumeration for count proposals."""

from scipy.special import logit
from itertools import combinations, product
from unittest.mock import patch

import numpy as np
import pytest
from scipy.special import logsumexp

from haploom import chromosome, path_data, path_split
from haploom import path_search as search
from haploom.local import LocalResult
from haploom.path_cycle import _classes
from haploom.path_search import Grid, Panel, _path_prior
from haploom.path_split import _eligible, split_moves


def test_two_disjoint_joins_keep_their_common_transmission_and_whole_ties():
    # Six distinct transmissions. Joining disjoint pairs gives two
    # five-path panels with only two common complete words.
    transmitted = np.vstack((np.arange(6), np.arange(6)))

    def join(i, j):
        paths = np.delete(transmitted, [i, j], axis=1)
        return np.column_stack((paths, [i, j]))

    def fitted(paths, score):
        return Panel(paths, np.full(5, .2), score, np.array([score]), True, 1)

    incumbent = fitted(join(0, 1), 10.)
    near = fitted(join(2, 3), 9.)
    distant = np.vstack((np.arange(5), np.roll(np.arange(5), 2)))
    tied = fitted(distant[:, ::-1], 9.+1.e-9)
    unrelated = fitted(distant[::-1], 2.)
    for order in ((near, tied, unrelated), (unrelated, tied, near)):
        rows = {search._signature(p.paths): p for p in order}
        history = []
        got = search._nearby(incumbent, rows, history)
        assert {id(p) for p in got} == {id(near), id(tied)}
        assert search.omissions(history) == 1


def _trial(paths, edit):
    b, i, j, h, _ = edit
    x = np.column_stack((paths, paths[:, i]))
    x[b:, i], x[:b, -1] = paths[b:, j], paths[:b, h]
    return x


@pytest.mark.parametrize("order", ["C","F"])
def test_native_labels_have_one_prepared_layout_after_reordering(order):
    from numba import typeof
    from haploom import kernels

    # Column selection and deduplication can return a column-major view.
    paths = np.array([[0, 1, 2], [2, 1, 0]], order=order)
    masses = np.array([.16, .54, .30])
    grid, moves = _scan(paths, masses, _terms(2), .09, .07)
    labels = grid.args(paths, masses)[2]
    assert typeof(labels) == kernels._requirements()["path-split"][-1][2]
    np.testing.assert_array_equal(labels[:, :-1], paths)
    np.testing.assert_array_equal(labels[:, -1], grid.rows)
    assert moves.ranked


def test_all_three_word_panels_on_four_binary_bins():
    for words in combinations(product(range(2), repeat=4), 3):
        paths = np.array(words).T
        prefix = _classes(paths)
        suffix = _classes(paths[::-1])[::-1]
        seen = set()
        for b in range(1, 4):
            choices = set()
            for i, j, h in product(range(3), repeat=3):
                new = {words[i][:b]+words[j][b:], words[h][:b]+words[i][b:]}
                result = frozenset(set(words)-{words[i]} | new)
                if len(result) == 4:
                    choices.add(result)
            left, right, fresh = _eligible(prefix, suffix, b, paths[b-1])
            assert len(choices) == (left & right).sum() + left.sum(1) @ right.sum(0)
            assert fresh == len(choices-seen)
            seen |= choices


def _scan(paths, weights, terms, reset, mass):
    bins, n, m = terms.shape[:3]
    ids = np.arange(bins)
    packed = np.hstack([x.reshape(n, -1, 2) for x in terms])
    grid = Grid(np.logaddexp.reduce(packed, axis=-1), np.arange(bins+1)*m*m, np.full(bins, m-1),
                np.full(bins-1, reset), np.column_stack((ids, ids+1)), ids, mass, packed)
    panel = Panel(paths, weights, 0., np.zeros(n), True, 1)
    messages = grid.messages(panel, flanks=True)
    return grid, split_moves(grid, panel, messages=messages)


def _terms(bins):
    t = np.arange(bins*7*4*4*2).reshape(bins, 7, 4, 4, 2)
    return np.cos(t*.15) + .8*np.sin(t*1.77)


@pytest.mark.parametrize("reset,mass,scale,repeats", [(.09, .07, 1., 1), (0., 0., 2000., 1),
                                                       (.09, .07, 1., 1200)])
def test_two_bins_against_every_ordered_pair_and_every_splice(reset, mass, scale, repeats):
    paths = np.tile(np.arange(3), (2, 1))
    weights = np.array([.16, .54, .30])
    # 8,400 people cross a sample slice at one cut. Compare to a single
    # sum over everyone, charging the extra path and its prior only once.
    terms = scale*np.tile(_terms(2), (1, repeats, 1, 1, 1))
    grid, scan = _scan(paths, weights, terms, reset, mass)
    p = np.r_[weights*(1.-mass), mass]
    retain = np.sqrt(1.-reset)
    with np.errstate(divide="ignore"):
        step = np.log(retain*np.eye(4) + (1.-retain)*p)

    def condition(pair):
        # Explicit transition tensor on this tiny case. Sum both old labels.
        lifted = pair[:, None, None] + step[None, :, None, :, None] + step[None, None, :, None, :]
        return logsumexp(lifted, axis=(-1, -2))

    left = condition(np.logaddexp(terms[0, ..., 0], terms[0, ..., 1].swapaxes(1, 2)))
    right = condition(np.logaddexp.reduce(terms[1], axis=-1))

    def direct(x):
        k = x.shape[1]
        a, d = np.column_stack((x, [3, 3]))
        with np.errstate(divide="ignore"):
            prior = np.log(p if k == 3 else np.r_[np.full(k, (1.-mass)/k), mass])
        pair = left[:, a[:, None], a] + right[:, d[:, None], d]
        return logsumexp(pair + prior[:, None] + prior, axis=(1, 2)).sum() + _path_prior(grid, x)

    original = direct(paths)
    expected = {}
    for i, j, h in product(range(3), repeat=3):
        if h == i:
            continue
        key = i, j, h
        expected[key] = direct(_trial(paths, (1, *key, 0.))) - original
    assert len(scan.ranked) + scan.omitted == len(expected) == 18
    leader = max(expected, key=expected.get)
    assert scan.ranked[0][1:4] == leader
    for _, i, j, h, gain in scan.ranked:
        # Full enumeration, different reduction order. Below the nomination tolerance.
        np.testing.assert_allclose(gain, expected[i, j, h], rtol=1.e-9, atol=1.e-9, equal_nan=False)


    # Every one-ended alternative retains its focal frequency, including
    # both appearances in a pair with itself. Compare the candidate
    # ordering and gains with the full diploid law in both directions.
    replacements = {}
    for i, j, side in product(range(3), range(3), (0, 1)):
        if i != j:
            y = paths.copy()
            y[side, i] = paths[side, j]
            replacements[i, j, side] = direct(y) - original
    leaders = sorted((gain for gain in replacements.values() if gain > 1.e-7), reverse=True)
    assert len(scan.endpoints) + scan.ends_omitted == len(leaders)
    assert len(scan.endpoints) == min(3, len(leaders))
    for (cut, i, j, side, gain), top in zip(scan.endpoints, leaders):
        assert cut == 1
        np.testing.assert_allclose([gain, top], replacements[i, j, side], rtol=1.e-9, atol=1.e-9)


def test_shared_tract_reflection_permutation_and_relabeling():
    paths = np.array([[0, 1, 2], [1, 1, 2], [0, 0, 0], [0, 0, 0], [2, 0, 1], [2, 1, 2]])
    weights = np.array([.13, .66, .21])
    terms = _terms(len(paths))
    _, base = _scan(paths, weights, terms, .03, .02)
    order = [2, 0, 1]
    renamed = (2-paths[::-1, order]).copy()
    reflected = terms[::-1, :, [2, 1, 0, 3]][:, :, :, [2, 1, 0, 3]].copy()
    reflected[..., 1] = reflected[..., 1].swapaxes(2, 3)
    _, other = _scan(renamed, weights[order], reflected, .03, .02)
    forward = [frozenset(map(tuple, _trial(paths, edit).T)) for edit in base.ranked]
    reverse = [frozenset(map(tuple, (2-_trial(renamed, edit)[::-1]).T)) for edit in other.ranked]
    assert forward and len(set(forward)) == len(forward)
    assert forward == reverse and base.omitted == other.omitted


def test_no_arbitrary_truncation_of_numerical_ties_or_unlinked_cuts():
    paths = np.tile(np.arange(3), (2, 1))
    freq = np.full(3, 1./3)
    # A nonzero perturbation far inside the 1e-7 nat tie band.
    terms = 1.e-10 * _terms(2)
    _, tied = _scan(paths, freq, terms, .02, .06)
    assert not tied.ranked and tied.omitted == 18
    assert tied.affected == ((0, 1), (1, 1), (2, 1))
    assert sum(n for _, _, n in tied.tied[0]["groups"]) == 18
    _, disconnected = _scan(paths, freq, terms, 1., .06)
    assert not disconnected.ranked and disconnected.omitted == 18


def _endpoint_case(target, repeats, *, work=map):
    target = np.array(target)
    k = int(target.max()) + 1
    source = np.repeat(np.eye(k, dtype=np.int8), 3, axis=1)
    n = source.shape[1]
    calls = np.hstack([source[t] for t in target.T])
    people = np.repeat(np.arange(len(target)), repeats)
    dosage = 2 * calls[people]
    gl = np.where(dosage[..., None] == np.arange(3), 0., -7.)
    seen = np.ones_like(dosage, bool)
    sites = np.arange(calls.shape[1])
    data = path_data.prepare_data(gl, np.broadcast_to([.3, .4, .3], gl.shape), seen,
                                  sites+1, depth=12*seen, outlier=.001)
    blocks = []
    for start in sites[::n]:
        selected = chromosome._Selected(source, logit(source.astype(float)), logit(np.ones_like(source, float)),
                                        np.broadcast_to(np.arange(k)[:, None], source.shape), np.zeros(n))
        blocks.append(LocalResult(start, start+n, start+np.arange(n), None, selected))
    m = np.repeat(np.arange(target.shape[1]) * .01, n)
    g = search.prepare(data, blocks, m, .005, work)
    initial = search.fit(g, np.tile(np.arange(k), (target.shape[1], 1)))
    return g, blocks, data, np.diff(m), initial


def test_repeated_split_preserves_each_rival_after_an_accepted_reattachment():
    target = [(0, 1), (1, 1), (2, 2), (3, 3)]
    args = _endpoint_case(target, [14, 13, 12, 11])
    history, rivals = [], []
    from haploom import path_resolution

    original = path_resolution._restore
    repairs = {}

    def trace(grid, candidate, *rest):
        key = search._signature(candidate.paths)
        assert key not in repairs
        before = fits.call_count
        result = original(grid, candidate, *rest)
        repairs[key] = fits.call_count-before
        return result

    with (patch.object(path_split, "split_moves", wraps=path_split.split_moves) as scans,
          patch.object(path_resolution, "_restore", trace),
          patch.object(search, "fit", wraps=search.fit) as fits):
        winner = search._extend(*args, history, rivals, None)
    assert sorted(map(tuple, winner.paths.T)) == target
    # The second round reconsiders two of the same four splits.
    # Four original endpoint fits and four distinct split fits. Restoring
    # a leader now explores additional arrangements in both splice families.
    assert scans.call_count == 2 and fits.call_count-sum(repairs.values()) == 8
    assert len(repairs) == 2
    assert len(rivals) == len({id(r) for r in rivals}) == 10
    assert sum(e["operation"] == "split" for e in history) == 6
    for r in rivals[-2:]:
        reference = search.fit(args[0], r.paths)
        assert reference.sweeps == r.sweeps and reference.converged == r.converged
        # Refits share an iterative stopping tolerance and may round differently.
        np.testing.assert_allclose(reference.score, r.score, rtol=1.e-9, atol=1.e-9)
        np.testing.assert_allclose(reference.frequency, r.frequency, rtol=1.e-9, atol=1.e-9)


def test_smaller_budget_cannot_select_half_of_a_tied_pair():
    # The two labels coincide in every transfer, giving two equally
    # good single-ended and two equally good two-ended nominations.
    raw = np.random.default_rng(1).normal(size=(7, 3, 4, 4, 2))
    raw[:, :, 0] = raw[:, :, 1]
    raw[:, :, :, 0] = raw[:, :, :, 1]
    packed = raw.reshape(7, -1, 2)
    grid = search.Grid(np.logaddexp.reduce(packed, axis=-1), np.arange(4)*16, np.full(3, 3),
                       np.full(2, .03), np.array([(0, 1), (1, 2), (2, 3)]), np.arange(3), .02, packed)
    panel = search.Panel(np.tile(np.arange(3), (3, 1)), np.full(3, 1./3), 0., np.zeros(7), True, 1)
    scan = path_split.split_moves(grid, panel, messages=grid.messages(panel, flanks=True), next_limit=1)
    child = scan.narrower
    assert len(scan.ranked) == len(scan.endpoints) == 2
    assert not child.ranked and not child.endpoints and child.affected
    assert child.omitted == scan.omitted+2 and child.ends_omitted == scan.ends_omitted+2
