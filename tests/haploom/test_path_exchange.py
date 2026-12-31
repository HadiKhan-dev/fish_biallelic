"""REC39. A change in the partner of a rare row can imitate an allele error."""

from scipy.special import logit
from tests.haploom.bit_fixtures import ProbabilityRows
from dataclasses import replace
from itertools import combinations_with_replacement
from types import SimpleNamespace

import numpy as np
import pytest

from haploom import chromosome, local, local_release, local_search, path_data, path_refit, path_revision, path_search, path_sum
from haploom.dosages import cohort


WIDTH = 16
MASS = .005
RATE = .002


def _words(*bits):
    return np.array([list(s*2) for s in bits], np.int8)


def _locked(mode, *, anchors=False):
    # Sites 16..47 lack X in the local dictionary. U+V and W+X have
    # identical dosage at every disputed marker. The homozygous carriers
    # and the mixed pairs with O identify U, W and O separately.
    u, w, x, other = _words("00110011", "01100011", "10010101", "01011010")
    v = w+x-u
    assert np.isin(v, (0, 1)).all() and np.any(v != x)
    middle = np.stack((u, v, w, other))
    assert not (middle == x).all(axis=1).any()
    flank = _words("00110110", "11100001", "01011010", "10001101")
    proposed = np.hstack((flank, middle, middle[:, ::-1], flank[:, ::-1]))
    repaired = proposed.copy()
    repaired[1, WIDTH:3*WIDTH] = np.r_[x, x[::-1]]
    np.testing.assert_array_equal((proposed[0]+proposed[1])[WIDTH:3*WIDTH],
                                  (repaired[2]+repaired[1])[WIDTH:3*WIDTH])
    background = list(combinations_with_replacement((0, 2, 3), 2))*4
    dosage = proposed[background, :].sum(axis=1)
    carriers = np.tile(proposed[0]+proposed[1], (5, 1))
    if mode == "both":
        carriers[:] = repaired[2]+repaired[1]
    elif mode == "one":
        carriers[0] = repaired[2]+repaired[1]
    elif mode == "shared":
        # A common change W to U on just one side. Repeated transmission
        # must not force all five recipients to be independent switches.
        carriers[:, :WIDTH] = (proposed[2]+proposed[1])[:WIDTH]
    else:
        assert mode == "none"
    if anchors:
        # Independent carriers identify the rare sequence on both
        # sides without contributing a single target observation.
        tags = proposed[[(0, 1), (1, 3), (1, 1)]*3, :].sum(axis=1)
        tags[:, WIDTH:3*WIDTH] = -1
        dosage = np.vstack((dosage, tags))
    return proposed, repaired, np.vstack((dosage, carriers))


def _interior(mode, single=False):
    block = _words("01001101", "10110010", "00111001", "11101000")
    target = slice(0, WIDTH) if single else slice(WIDTH, 2*WIDTH)
    truth = block if single else np.hstack((block[:, ::-1], block, block[[2, 3, 1, 0]]))
    proposed = truth.copy()
    cut = target.start + 6
    last = {"clean": cut, "site": cut+1, "return": cut+5, "suffix": target.stop}[mode]
    proposed[:2, cut:last] = truth[1::-1, cut:last]
    pairs = list(combinations_with_replacement(range(4), 2))*4
    return proposed, truth, truth[pairs, :].sum(axis=1)


def _inputs(proposed, dosage):
    seen = dosage >= 0
    depth = 16*seen
    ad = np.where(seen, 8*dosage, 0)
    p = np.array([.005, .5, .995])
    gl = ad[..., None]*np.log(p)+(depth-ad)[..., None]*np.log1p(-p)
    _, bg = cohort(gl, seen, leave_one_out=True)
    bp = 1000 + 1500*np.arange(dosage.shape[1])
    gaps = np.zeros(len(bp)-1)
    gaps[WIDTH-1::WIDTH] = .004
    blocks = []
    for start in range(0, len(bp), WIDTH):
        sites = np.arange(start, start+WIDTH)
        h = proposed[:, sites]
        alt = .001+.998*h
        selected = ProbabilityRows(calls=h, alt_probability=alt, calibrated_alt_probability=alt.copy(),
                                   row_orientation=np.ones_like(h, float), failure_probability=np.zeros(WIDTH),
                                   orientation_groups=np.broadcast_to(np.arange(len(h))[:, None], h.shape),
                                   has_depth=seen[:, sites].any(axis=1))
        blocks.append(local.LocalResult(start, start+WIDTH, sites, None, selected))
    panels = local.ContigPanels(tuple(blocks), 0., 0, MASS, local_release.fit_calibration([]))
    return gl, bg, seen, bp, gaps, panels, depth


def _fit(proposed, dosage, rounds=0, *, graded=False):
    gl, bg, seen, bp, gaps, panels, depth = _inputs(proposed, dosage)
    if graded:
        # Force only the local candidate. Estimate its directional
        # uncertainty, orientation, support and calls from the reads.
        blocks = []
        for block in panels.blocks:
            at = block.indices
            raw = local.LocalBlock(gl[:,at], bg[:,at], seen[:,at], gaps[at[:-1]])
            mixed = local._mixed(raw, RATE)
            choices = local_search._Search(mixed, MASS, len(proposed), None)
            choices.evaluate(proposed[:,at], "local")
            release = local_release.release(mixed, choices.finish("given"), MASS)
            blocks.append(replace(block, initial=release, selected=release))
        panels = replace(panels, blocks=tuple(blocks))
    fitted = chromosome.assemble(gl, bg, seen, bp, gaps, panels, depth=depth,
                                outlier=RATE, feedback_rounds=rounds)
    component, = fitted.components
    np.testing.assert_array_equal(np.hstack([s.calls for s in fitted.segments]), component.calls)
    np.testing.assert_array_equal(component.origin == 0, component.calls < 0)
    return component, panels


def _score(h, dosage):
    """Full ordered-pair log likelihood for four fixed candidate paths."""
    gl, bg, seen, bp, gaps, panels, depth = _inputs(h, dosage)
    data = path_data.prepare_data(gl, bg, seen, bp, depth=depth, outlier=RATE)
    grid = path_search.prepare(data, panels.blocks, np.r_[0., gaps.cumsum()], MASS, map)
    ids = np.tile(np.arange(len(h)), (len(grid.starts), 1))
    return path_sum.score(*grid.args(ids, np.full(len(h), 1./len(h))))


@pytest.mark.parametrize("mode", ["both", "none", "one", "shared"])
@pytest.mark.parametrize("anchors, rounds", [(False, 0), (True, 0), (True, 1)])
def test_only_a_supported_return_repairs_the_missing_split(mode, anchors, rounds):
    old, repair, dosage = _locked(mode, anchors=anchors)
    gain = _score(repair, dosage)-_score(old, dosage)
    if mode == "both":
        # Five carriers support the missing X sequence. Even removing
        # the strongest cannot reverse the contrast.
        assert gain.sum()-gain.max() > 40
    elif mode == "shared":
        # A single switch can sit on either edge of the same tract.
        # With external carriers the empirical backgrounds differ very
        # slightly, far below the two-sided contrast.
        assert abs(gain.sum()) < .001
    else:
        assert gain.sum() < -30
    result, _ = _fit(old, dosage, rounds, graded=True)
    truth = repair if mode == "both" else old
    # The rare path is the one that cannot be found among common U,W,O.
    assert len(result.calls) == 4
    common = (result.calls[:,None] == truth[[0,2,3]]).all(axis=2)
    np.testing.assert_array_equal(common.sum(axis=0), [1,1,1])
    row, = np.flatnonzero(~common.any(axis=1))
    calls = result.calls[row]
    if mode == "shared":
        # Ambiguous phase may be withheld. The confidently supported
        # exterior must not be rewritten to explain away a shared switch.
        assert np.all((calls == truth[1]) | ((calls < 0) & (old[1] != repair[1])))
    else:
        np.testing.assert_array_equal(calls, truth[1])
    if not rounds and mode == "both":
        assert np.all(result.origin[row, old[1] != repair[1]] & chromosome.REPLACED)
        event, = [e for e in result.history if e["operation"] == "revision"]
        assert event["spans"] == ((1, 3),) and event["gains"]["tract"] > 50.
        # The two starts converge at four owners. Check the actual 5→4
        # decision and the reverse challenge, before revising any bits.
        parent, = [e for e in result.history if e["operation"] == "parent search"]
        assert parent["proposed"] == 5
        drop, = [e for e in parent["edits"] if e["operation"] == "count" and e["accepted"]]
        assert drop["count"] == 4 and drop["total_gain"] > 40
        assert drop["count_margin"] < -.1 and drop["novelty"] > 6
        growth = [e for e in result.history if e["operation"] == "split" and "count_margin" in e]
        assert growth and all(e["count"] == 5 and not e["accepted"] for e in growth)
        assert all(e["total_gain"] > 10 and e["count_margin"] < -.9 for e in growth)
        # A shared emitted history remains supported without a fifth owner.
        origin, = [e for e in result.history if e["operation"] == "origin"]
        assert origin["count"] == 4 and origin["gain"] > 40 and not origin["changed"]


@pytest.mark.parametrize("mode", ["clean", "site", "return", "suffix"])
@pytest.mark.parametrize("single, rounds", [(False, 0), (False, 1), (True, 1)])
def test_exchange_keeps_clean_rows_and_repairs_only_the_supported_interval(mode, single, rounds):
    old, truth, dosage = _interior(mode, single)
    if mode != "clean":
        gain = _score(truth, dosage)-_score(old, dosage)
        assert gain.sum()-gain.max() > 100.
    result, _ = _fit(old, dosage, rounds, graded=True)
    assert sorted(map(tuple, result.calls)) == sorted(map(tuple, truth))
    assert not result.breaks and not result.withheld.any()


@pytest.mark.parametrize("reverse", [False, True])
def test_two_locked_returns_are_erased_in_one_partition(reverse):
    # Each adjacent pair of damaged blocks can confirm its own inversion.
    # One-site or one-block changes leave the other member in the flank.
    public = np.tile(np.repeat(np.eye(4, dtype=np.int8), WIDTH//4, axis=1), 11)
    truth = public.copy()
    for a,b in ((2, 4), (7, 9)):
        truth[:2, a*WIDTH:b*WIDTH] = public[1::-1, a*WIDTH:b*WIDTH]
    pairs = list(combinations_with_replacement(range(4), 2))*4
    dosage = truth[pairs, :].sum(axis=1)
    if reverse:
        public, truth, dosage = public[:,::-1], truth[:,::-1], dosage[::-1,::-1]
    gl, bg, seen, bp, gaps, panels, depth = _inputs(public, dosage)
    data = path_data.prepare_data(gl, bg, seen, bp, depth=depth, outlier=RATE)
    grid = path_search.prepare(data, panels.blocks, np.r_[0., gaps.cumsum()], MASS, map)
    panel = path_search.fit(grid, np.tile(np.arange(4), (len(grid.rows), 1)))
    revision, record, best = path_refit.challenge(data, panels.blocks, grid, panel)
    calls, _, _, origin, _ = chromosome._projection(panels.blocks, grid, panel.paths, revision)
    assert record["spans"] == ((2, 4), (7, 9))
    np.testing.assert_array_equal(calls, truth)
    np.testing.assert_array_equal((origin & chromosome.REPLACED) != 0, truth != public)
    assert best.score > panel.score


def test_rejected_end_replacement_cannot_veto_independent_fill():
    old, _, dosage = _locked("shared")
    gl, bg, seen, bp, gaps, panels, depth = _inputs(old, dosage)
    # A different, common chromosome has an unresolved local marker.
    # Its conditional sign is already correct. Filling that marker does
    # not require accepting the terminal edits to the rare chromosome.
    row, col = 3, 7
    release = panels.blocks[1].selected
    release.calls[row,col] = -1
    release.alt_probability[row,col] = .5
    release.calibrated_alt_probability[row,col] = .5
    result = chromosome.assemble(gl, bg, seen, bp, gaps, panels, depth=depth, outlier=RATE, feedback_rounds=0)
    fit, = result.components
    assert sorted(map(tuple, fit.calls)) == sorted(map(tuple, old))
    label, = np.flatnonzero((fit.calls == old[row]).all(axis=1))
    assert fit.origin[label, WIDTH+col] == chromosome.REFIT | chromosome.FILLED
    assert not np.any(fit.origin & chromosome.REPLACED)
    event, = [e for e in fit.history if e["operation"] == "revision"]
    assert event["gains"]["block"] < -10.
    assert set(event["winners"]) == {"source", "block fills"}
    assert release.calls[row,col] == -1


@pytest.mark.parametrize("block, condition", [(0, "neutral"), (3, "opposed"), (3, "redraw")])
def test_winning_tract_scores_exterior_fills_and_preserves_missing_evidence(block, condition):
    old, truth, dosage = _locked("both")
    gl, bg, seen, bp, gaps, panels, depth = _inputs(old, dosage)
    # A common row is missing one exterior call. Its evidence ranges
    # from a neutral bit to the wrong conditional direction or a certain
    # redraw. With four rows that caps new confidence at .875.
    row, col = 3, 7
    pos = block*WIDTH+col
    release = panels.blocks[block].selected
    release.calls[row,col] = -1
    release.alt_probability[row,col] = .8-.6*truth[row,pos] if condition == "opposed" else .5
    if condition == "redraw":
        release.failure_probability[col] = 1.
        truth[row,pos] = -1
    release.calibrated_alt_probability = local_release._calibrated(release.alt_probability,
                                                                  release.failure_probability)
    result = chromosome.assemble(gl, bg, seen, bp, gaps, panels, depth=depth, outlier=RATE, feedback_rounds=0)
    fit, = result.components
    assert sorted(map(tuple, fit.calls)) == sorted(map(tuple, truth))
    label, = np.flatnonzero((fit.calls == truth[row]).all(axis=1))
    event, = [e for e in fit.history if e["operation"] == "revision"]
    assert event["winners"] == ["tract"]
    assert event["gains"]["tract"] > 50.
    if condition == "redraw":
        assert fit.origin[label,pos] == 0 and fit.withheld[label,pos] != 0
    else:
        assert fit.origin[label,pos] == chromosome.REFIT | chromosome.FILLED
        assert event["gains"]["tract"] > event["gains"]["tract fills"] + 40.
        if condition == "opposed":
            assert event["gains"]["tract fills"] > 1.


@pytest.mark.parametrize("failure", [0., .12])
def test_filling_one_label_cannot_split_a_different_unchanged_label(failure):
    left = np.array([[0]*4, [1]*4, [0,1,0,1]], np.int8)
    truth = np.column_stack((left, [0,1,1], left))
    pairs = np.repeat(list(combinations_with_replacement(range(3), 2)), 8, axis=0)
    dose = truth[pairs].sum(axis=1)
    gl = np.log(np.where(dose[...,None] == np.arange(3), 1., .002))
    seen = np.ones(dose.shape, bool)
    data = path_data.prepare_data(gl, np.broadcast_to([.25,.5,.25], gl.shape), seen,
                                  np.arange(9), depth=seen*16, outlier=RATE)

    def block(start, calls, p, phi=0.):
        labels = np.broadcast_to(np.arange(len(calls))[:,None], p.shape)
        selected = chromosome._Selected(calls, logit(p), logit(np.ones_like(p)), labels, np.full(p.shape[1], phi))
        stop = start + p.shape[1]
        return local.LocalResult(start, stop, np.arange(start, stop), None, selected)

    blocks = [block(0, left, .001+.998*left),
              block(4, np.array([[0],[-1]], np.int8), np.array([[.03],[.65]]), failure),
              block(5, left, .001+.998*left)]
    pos = np.repeat([0.,.001,.002], [4,1,4])
    grid = path_search.prepare(data, blocks, pos, MASS, map)
    panel = path_search.fit(grid, np.array([[0,1,2], [0,0,1], [0,1,2]]))
    proposal = path_refit.feedback(data, blocks, grid, panel)
    np.testing.assert_array_equal(proposal.calls[:,4], [0,1,1])
    np.testing.assert_array_equal(proposal.split[:,4], [True,True,False])
    source, _ = chromosome._content(blocks, grid, panel.paths)
    fills = (source < 0) & (proposal.calls >= 0)
    scratch = np.empty((len(gl), 3, 4, 4, 2))
    # The fill already has the same direction (.65). The full proposal
    # splits the other label. The fill alone must score as the source.
    edits = path_revision._edits(blocks, grid, panel, proposal, fills)
    view = path_revision._compose(data, blocks, grid, panel, edits, scratch)
    trial = path_search.fit(view, panel.paths)
    np.testing.assert_allclose(trial.log_likelihood, panel.log_likelihood, rtol=1e-8, atol=1e-8)
    _, event, _ = path_revision.compare(data, blocks, grid, panel, proposal, None, None)
    assert abs(event["gains"]["block fills"]) < 1e-8
    assert event["gains"]["block"] > 10.


@pytest.mark.parametrize("orientation", [.5, .83, 1.])
def test_split_score_matches_a_new_graded_table_at_the_original_source_prior(orientation):
    h = np.tile(_words("00110110", "11001001"), (1,3))
    pairs = np.repeat([[0,0], [1,1], [0,1]], 8, axis=0)
    gl, bg, seen, bp, gaps, panels, depth = _inputs(h, h[pairs].sum(axis=1))
    data = path_data.prepare_data(gl, bg, seen, bp, depth=depth, outlier=RATE)
    pos = np.r_[0., gaps.cumsum()]
    target = panels.blocks[1]
    failure = np.tile([0., .08, .04, .16], 4)
    p = .06+.88*h[0,target.indices]

    def build(alt):
        item = chromosome._Selected(np.full(alt.shape, -1, np.int8), logit(alt),
                                    logit(np.full_like(alt, orientation)), np.zeros(alt.shape, int), failure)
        blocks = (panels.blocks[0], replace(target, selected=item), panels.blocks[2])
        return blocks, path_search.prepare(data, blocks, pos, MASS, map)

    blocks, grid = build(p[None, :])
    labels = np.array([[0,1], [0,0], [0,1]])
    panel = path_search.fit(grid, labels)
    mask = np.zeros(h.shape, bool)
    mask[:,target.indices] = True
    proposal = SimpleNamespace(calls=np.where(mask, h, -1), split=mask)
    original = grid.transfer.copy()
    scratch = np.empty((len(gl), len(labels), 3, 3, 2))
    edits = path_revision._edits(blocks, grid, panel, proposal, mask)
    view = path_revision._compose(data, blocks, grid, panel, edits, scratch)
    revised = path_search.fit(view, panel.paths)

    # Rebuild every site on two explicit names. The two revised alleles
    # still share one sign. Only the original single label is charged.
    _, expanded = build(np.vstack((p, 1.-p)))
    ids = np.tile(np.arange(2), (3,1))
    direct = path_search.fit(expanded, ids)
    corrected = direct.score-path_search._path_prior(expanded, ids)+path_search._path_prior(grid, labels)
    # The two alias representations may sum in a different order.
    np.testing.assert_allclose(revised.score, corrected, rtol=1.e-8, atol=1.e-8)
    np.testing.assert_allclose(revised.log_likelihood, direct.log_likelihood, rtol=1.e-8, atol=1.e-8)
    np.testing.assert_array_equal(grid.transfer, original)  # unchanged borrowed input
