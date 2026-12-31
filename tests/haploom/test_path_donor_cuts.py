"""Whole-block proposals preserve marker uncertainty, geometry and observation mass."""
from tests.haploom.bit_fixtures import ProbabilityRows
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from haploom import chromosome, local, path_data, path_search, path_sum


def _panel(p, *, keep=1., shared=False, failure=0.):
    return ProbabilityRows(alt_probability=p, row_orientation=np.full(p.shape, keep),
                           orientation_groups=np.broadcast_to(np.arange(len(p))[:, None], p.shape)*(not shared),
                           failure_probability=np.full(p.shape[1], failure),
                           has_depth=np.ones(2, bool), calls=np.full(p.shape, -1, np.int8))


def _switch(n, cut):
    p = np.zeros((3, n))
    p[1] = 1.
    p[2, cut:] = 1.
    return p


def _block(selected):
    n = selected.alt_probability.shape[1]
    return local.LocalResult(0, n, np.arange(n), None, selected)


@pytest.mark.parametrize("error", [0., .02])
def test_proposal_uses_whole_flanks_and_shared_uncertainty(error):
    p = error + (1.-2.*error)*_switch(48, 19)
    # The ordinary map partition around the breakpoint is too short
    # to support a change on its own. All three leaders are uncertain.
    gap = np.full(47, .00008)
    ordinary = np.array([0, 17, 22, 48])

    def cuts(row):
        return path_data.donor_cuts(gap, ordinary, row, path_search._SCORE_TOLERANCE)

    for alt in (p, 1.-p, p[[1, 2, 0]]):
        np.testing.assert_array_equal(cuts(_panel(alt, keep=.5, shared=True, failure=.04)),
                                      [0, 17, 19, 22, 48])
        np.testing.assert_array_equal(cuts(_panel(alt, keep=.5)), ordinary)
    np.testing.assert_array_equal(cuts(_panel(p[:, ::-1])), [0, 17, 22, 29, 48])
    np.testing.assert_array_equal(cuts(_panel(p[:2])), ordinary)
    np.testing.assert_array_equal(cuts(_panel(np.full_like(p, .5))), ordinary)


def test_same_uncertainty_in_donor_and_unrelated_prediction():
    # Each of the three potential donors is one predictive draw and a
    # fair pseudo-observation supplies the fourth. A simultaneous flip
    # of all four sequences preserves their agreement under both laws.
    p = _switch(20, 16)[[0, 1, 0, 2]]
    for keep in (1., .5):
        block = _block(_panel(p, keep=keep, shared=True))
        cuts, = path_search.partition(np.arange(20)*.00001, [block], map)
        np.testing.assert_array_equal(cuts, [0, 20])


def test_only_positive_gaps_can_resolve_a_median_tie():
    p = _switch(33, 16)
    p[2, 16] = .5
    b = _block(_panel(p))
    for x, expected in ((np.arange(33)*.00004, [0, 16, 17, 33]),
                        (np.zeros(33), [0, 33]),
                        (np.where(np.arange(33) < 17, 0., .001), [0, 17, 33])):
        cuts, = path_search.partition(x, [b], map)
        np.testing.assert_array_equal(cuts, expected)


@pytest.mark.parametrize(("spacing", "ordinary"), [
    (.00002, [0]),       # Entire block fits within one 0.1 cM bin.
    (.00004, [0, 24]),   # The old fixture now spans two ordinary bins.
])
def test_tied_pilot_reselection_and_capacity_share_one_partition(spacing, ordinary):
    n = 48
    p = _switch(n, 19)
    panel = _panel(p[:2])
    def evidence(a):
        row = _panel(a)
        return row.bit_log_odds, row.orientation_log_odds, row.orientation_groups
    panel.tied_evidence = evidence(p[:2]), evidence(p)
    b = _block(panel)
    panels = SimpleNamespace(blocks=(b,))
    x = np.arange(n)*spacing
    gaps = np.diff(x)
    mapping = chromosome.partition(panels, gaps)
    starts = sorted([*ordinary, 19])
    np.testing.assert_array_equal(mapping[0], [*starts, n])
    panel.tied_evidence = panel.tied_evidence[::-1]
    np.testing.assert_array_equal(chromosome.partition(panels, gaps)[0], mapping[0])
    reserved = chromosome.workspace(panels, 2, n, gaps, partitioning=mapping)
    assert reserved == chromosome.workspace(panels, 2, n, gaps)
    current = replace(b, selected=_panel(p[:2]))
    compact = chromosome.workspace(SimpleNamespace(blocks=(current,)), 2, n, gaps)
    assert reserved[0] > compact[0]
    gl = np.zeros((2, n, 3))
    gl[:, ::2] = np.log([.7, .2, .1])
    gl[:, 1::2] = np.log([.1, .7, .2])
    seen = np.ones(gl.shape[:2], bool)
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape),
                                  seen, np.arange(1, n+1), depth=2*seen, outlier=.003,
                                  heterozygote_skew=np.full(seen.shape, .2))
    pilot, outside = chromosome._exterior(data, [b], [0], x, .01, map, (mapping[0],))
    np.testing.assert_array_equal(pilot, [[0, len(starts)]])
    assert outside.shape[1] == len(starts)
    fine = path_search.prepare(data, [current], x, .01, map, (mapping[0],))
    coarse = path_search.prepare(data, [current], x, .01, map)
    np.testing.assert_array_equal(fine.starts, starts)
    np.testing.assert_array_equal(coarse.starts, ordinary)
    # A new cut with no redraw is just a factorization of the original
    # signed transfer. Allow roundoff far below a read or a score tie.
    fine = replace(fine, reset=np.zeros_like(fine.reset))
    coarse = replace(coarse, reset=np.zeros_like(coarse.reset))
    p = np.array([.3, .7])
    def score(grid):
        paths = np.broadcast_to([0, 1], (len(grid.starts), 2))
        return path_sum.score(*grid.args(paths, p))
    np.testing.assert_allclose(score(coarse), score(fine), rtol=1e-9, atol=1e-9)
