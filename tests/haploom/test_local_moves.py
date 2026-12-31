"""Exact checks on the missing-word and coupled change proposals."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haploom.local import LocalBlock
from haploom.local_copy import _endpoint
from haploom.local_search import (
    _children, _constant_pairs, _mate_terms, _pair_edits, _shared_residuals, search_panel,
)


def test_split_can_move_both_children_and_scores_a_repeated_label_only_once():
    # The incumbent alternates between its two real children. Six
    # single-copy and six double-copy libraries give equal child shares.
    # The middle double-copy class can only be explained by a joint AB.
    parent = np.tile(np.array([0, 1], np.int8), 8)
    n = 12
    single = (np.arange(n) < 6).astype(float)
    double = 1.-single
    odds = np.zeros((n, len(parent)))
    odds[:3] = -8.
    odds[3:6] = 8.
    dosage = np.repeat(np.arange(3), 2)
    values = np.where(dosage[:, None] == np.arange(3), 0., -8.)
    het, alt = np.zeros_like(odds), np.zeros_like(odds)
    het[6:] = (values[:, 1]-values[:, 0])[:, None]
    alt[6:] = (values[:, 2]-values[:, 0])[:, None]
    both = np.log((1. + 2.*np.exp(het) + np.exp(alt))/4.)
    a, b, gain = _children(parent, single, double, odds, het, alt, both)
    assert_array_equal(a, np.zeros_like(parent))
    assert_array_equal(b, np.ones_like(parent))
    # Enumerate both assignments for a single and all four ordered
    # assignments for a double. The balanced evidence fixes p at half.
    assignments = (a, b)
    direct = 0.
    for i in range(6):
        direct += np.log(np.mean([np.exp(odds[i] @ (x-parent)) for x in assignments]))
        row = values[i]
        direct += np.log(np.mean([
            np.exp((row[x+y]-row[2*parent]).sum()) for x in assignments for y in assignments
        ]))
    # Different summation orders are immaterial on this scale.
    assert_allclose(gain, direct, rtol=1e-8, atol=1e-9)


def test_split_profiles_the_share_even_if_the_first_bit_does_not_change():
    from scipy.optimize import minimize_scalar

    # Four of the 64 single-copy carriers have a second sequence.
    # A quarter cannot see the pivot. Equal weights hide the other ALT
    # sites until the share moves, even though the first update is stable.
    odds = np.full((64, 4), -8.)
    odds[-4:] = 8.
    odds[np.arange(64), np.arange(64) % 4] = 0.
    empty = np.zeros_like(odds)
    x, y, gain = _children(np.zeros(4, np.int8), np.ones(64), np.zeros(64), odds, empty, empty, empty)
    assert_array_equal(x, np.zeros(4, int))
    assert_array_equal(y, np.ones(4, int))

    def raw(p):
        return np.logaddexp(np.log1p(-p), np.log(p)+odds.sum(axis=1)).sum()

    def target(p):
        return -raw(p)-.5*np.log(p*(1.-p))

    fit = minimize_scalar(target, bounds=(0., 1.), method="bounded", options={"xatol": 1e-9})
    assert fit.success and .06 < fit.x < .08
    # The EM stopping tolerance is on the share. Even a few parts
    # per million in the nomination score are immaterial to this case.
    assert_allclose(gain, raw(fit.x), rtol=1e-6, atol=1e-6)


def test_pair_weights_and_available_likelihood_gain_include_the_unknown_mate():
    from haploom.local_search import _responsibilities

    h = np.array([[0], [1]], np.int8)
    table = np.array([[[0., -1., -3., -.4, -.9, 0., -.75]]])
    # Explicit sum over ordered pairs. The final row and column
    # represent the unknown mate, including two unknown copies.
    p = np.array([.48, .32, .20])
    joint = np.outer(p, p) * np.exp([[0., -1., -.4], [-1., -3., -.9], [-.4, -.9, -.75]])
    (_, pair, log_fit), = _responsibilities(table, h, np.array([.6, .4]), .2)
    # Comfortable rounding tolerance far below a disputed log-odds margin.
    assert_allclose(pair[0], joint/joint.sum(), rtol=1e-8, atol=1e-9)
    assert_allclose(-log_fit[0], np.log(1./joint.sum()), rtol=1e-8, atol=1e-9)


def test_split_projection_counts_each_mate_order_and_the_diagonal_once(monkeypatch):
    from haploom import local_search as search

    panel = np.array([[0], [1]], np.int8)
    table = np.array([[[0., -1., -3., -.4, -.9, 0., -.75]]])
    # Two named rows and an unknown. Row 0 has .5 probability of
    # being present once and .2 of being used on both homologues.
    joint = np.array([[[.2, .15, .1], [.15, .1, .05], [.1, .05, .1]]])
    saved = []

    def inspect(row, single, double, odds, het, alt, both):
        saved.append((single.copy(), double.copy(), odds.copy()))
        return row, row, 0.

    monkeypatch.setattr(search, "_children", inspect)
    monkeypatch.setattr(search, "_responsibilities",
                        lambda *a: iter([(slice(None), joint.copy(), np.zeros(1))]))
    lead = SimpleNamespace(panel=panel, frequency=np.array([.5, .5]))
    prior = SimpleNamespace(log_mass=lambda rows: np.zeros(len(rows)))
    list(search._split_panels(search._split_evidence(table), lead, .15, prior, lambda *x: None, growth=True))
    assert len(saved) == 2
    # A known ALT mate gives contrast -2, a REF mate -1, unknown -.5.
    for values, expected in zip(saved, ((.5, .2, -1.4), (.4, .1, -.875)), strict=True):
        assert_allclose([x.item() for x in values], expected, rtol=1e-8, atol=1e-9)


def test_pair_changes_maximize_each_one_or_two_bit_move():
    rng = np.random.default_rng(620404)
    k, width = 6, 11
    original = rng.integers(2, size=(k, width), dtype=np.int8)
    field = rng.normal(size=(k, width))
    raw = rng.normal(size=(k, k, width))
    terms = raw + raw.swapaxes(0, 1)
    # At the first marker neither change improves the score on its own.
    original[:, 0] = 0
    field[:, 0] = -2.
    terms[:, :, 0] = 0.
    terms[0, 1, 0] = terms[1, 0, 0] = 3.
    result = original.copy()
    assert _pair_edits(result, field, terms)
    for t, bits in enumerate(original.T):
        def score(x):
            return field[:, t] @ x + x @ terms[:, :, t] @ x

        options = [bits.copy()]
        for count in (1, 2):
            for subset in combinations(range(k), count):
                x = bits.copy()
                x[list(subset)] ^= 1
                options.append(x)
        assert_array_equal(result[:, t], max(options, key=score))
    assert_array_equal(result[:, 0], [1, 1, 0, 0, 0, 0])


def test_partner_table_includes_ordered_pairs_repeated_labels_and_the_unnamed_row():
    rng = np.random.default_rng(62713)
    n, k, width = 9, 5, 8
    gl = rng.normal(size=(n, width, 7))
    h = rng.integers(2, size=(k, width), dtype=np.int8)
    lp = np.log(rng.dirichlet(np.ones(k+1)))
    delta, off = _mate_terms(gl, h, lp)
    got = _constant_pairs(gl, h, lp, delta, off)
    for i in range(k+1):
        for j in range(k+1):
            if max(i, j) < k:
                d = h[i]+h[j]
            elif min(i, j) < k:
                d = 3+h[min(i, j)]
            else:
                d = np.full(width, 6)
            expected = lp[i]+lp[j]+gl[:, np.arange(width), d].sum(axis=1)
            # Matrix products may reorder sums well below the score tie band.
            assert_allclose(got[:, i, j], expected, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("different_partners", (False, True))
def test_partial_carriers_propose_one_word_and_partner_evidence_decides(different_partners):
    # Each library with a copy of the missing word sees only one flank.
    # Several independent carriers share enough of the middle to link them.
    n, width = 16, 48
    panel = np.repeat(np.array([[0], [1]], np.int8), width, axis=1)
    absent = np.tile(np.array([1, 0, 1, 0], np.int8), width//4)
    dosage = np.zeros((n, width), np.int8)
    dosage[6:12] = 2
    dosage[12:] = absent
    if different_partners:
        dosage[13::2] += 1
    seen = np.ones_like(dosage, bool)
    seen[12::2, 36:] = False
    seen[13::2, :12] = False
    gl = np.where(dosage[:, :, None] == np.arange(3), 0., -10.)
    gl[~seen] = 0.
    bg = np.broadcast_to([.25, .5, .25], gl.shape).copy()
    block = LocalBlock(gl, bg, seen, np.full(width-1, .0025/(width-1)))
    score, _ = _endpoint(block, panel, .01)
    named = SimpleNamespace(panel=panel, frequency=np.array([.5, .5]))
    rows = _shared_residuals(block.copying[0], named, np.zeros(width), score, lambda *_: None)
    assert absent.tobytes() in rows
    fit = search_panel(block, max_founders=4, starts=(panel,), mass=.01)
    target = {r.tobytes() for r in (*panel, absent)}
    proposal, = [c for c in fit.candidates if {r.tobytes() for r in c.panel} == target]
    original, = [c for c in fit.candidates if np.array_equal(c.panel, panel)]
    assert proposal.intact > original.intact + 50.
    if different_partners:
        assert proposal.separation > 100. and fit.candidates[0] is proposal
    else:
        # One REF partner leaves one loss direction almost neutral.
        # In that direction, the alternating shared sites rule out
        # physical loss of the whole span. Technical and narrow loss
        # keep 3/4 of the weight. The other direction has witnesses.
        assert abs(proposal.separation - np.log(8./3.)) < .01
        assert proposal.distinguishable and fit.candidates[0] is proposal
