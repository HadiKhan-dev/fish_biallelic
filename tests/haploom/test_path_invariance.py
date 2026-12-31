"""Chromosome identifiability under changes of presentation and missing phase."""

import csv
from dataclasses import replace
from itertools import combinations_with_replacement
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from haploom import chromosome, local, local_release, local_search, path_store, records, runs
from haploom.dosages import cohort
from haploom.resources import NodeBudget


WIDTH = 8
MASS = .01
OUTLIER = .002
LEFT = np.array([[0, 1, 0, 0, 1, 1, 1, 0],
                 [1, 0, 0, 1, 1, 0, 0, 1],
                 [0, 0, 1, 1, 0, 0, 1, 1]], np.int8)
MIDDLE = np.array([[0, 0, 1, 1, 0, 0, 1, 1],
                   [1, 1, 0, 0, 1, 1, 0, 0],
                   [0, 1, 0, 1, 0, 1, 0, 1]], np.int8)
RIGHT = LEFT[[1, 2, 0], ::-1]


def _close(x, y):
    # Different summation orders and iterative frequency fits. Well below
    # meaningful differences in predictive probabilities and support.
    np.testing.assert_allclose(x, y, rtol=1.e-8, atol=1.e-8, equal_nan=False)


def test_ref_alt_assignment_cannot_order_tied_physical_starts():
    from haploom import path_data
    from haploom.emissions import emissions

    # The two halves are each informative, but no read reaches both.
    # Unconditioned ordering used to change a diagonal log weight by 23 nats.
    first = [[8, 0]]*3 + [[0, 0]]*3
    half = np.array([first, first[::-1]]*3, np.int32)
    ad = np.concatenate([half, half[:, :, ::-1]])
    bp = np.arange(1, 7)*1000
    gaps = np.zeros(5)

    def coupled(flipped):
        data = ad.copy()
        data[:, flipped] = data[:, flipped, ::-1]
        depth = data.sum(2)
        skew = np.empty(depth.shape)
        gl, observed = emissions(data, independent=True, skew_out=skew)
        _, bg = cohort(gl, observed, leave_one_out=True)
        opts = dict(depth=depth, heterozygote_skew=skew, outlier=.001, swapped=flipped)
        panel = local.discover(gl, bg, observed, gaps, np.ones(6, bool), np.ones(6), bp=bp, **opts)
        block, = panel.blocks
        assert block.selected.tied > 1
        view = path_data.prepare_data(gl, bg, observed, bp, gaps=gaps, **opts)
        cuts = chromosome.partition(panel, gaps)[0]
        updated, events = chromosome._condition(view, [block], [0], np.zeros(6), panel.mass, map, [cuts])
        assert events and events[0]["tied"] > 1
        scores = path_data.block_scores(view, updated[0].selected, block.indices, cuts)
        log_mass = path_data.marginal_scores(scores)
        diag = np.diagonal(log_mass[:, 0], axis1=1, axis2=2)[:, :-1]
        seeds = chromosome._incumbents(block.selected, flipped)
        return np.sort(diag, axis=1), [chromosome._words(row, flipped) for row in seeds]

    reference, order = coupled(np.zeros(6, bool))
    for change in (np.arange(6) < 3, np.arange(6) % 2 == 0):
        diagonal, seeds = coupled(change)
        assert seeds == order
        # Well below a meaningful likelihood difference for these short blocks.
        np.testing.assert_allclose(diagonal, reference, rtol=1e-8, atol=1e-8)


def _relabel(candidate, shift):
    order = np.roll(np.arange(len(candidate.panel)), shift)
    # Ambiguous losses are assigned at release, after this relabelling.
    assert candidate.loss_ambiguous is None
    return replace(candidate, panel=candidate.panel[order], frequency=candidate.frequency[order])


def _cross(kind):
    if kind == "bridge":
        # Only AB is observed on both sides. Every bridging dosage is
        # unchanged by a phase swap, although each side has AA and BB.
        h = np.hstack((LEFT[:2], RIGHT[:2]))
        pairs = np.repeat([[0, 0], [1, 1], [0, 1]], [10, 10, 8], axis=0)
        depth = np.full((len(pairs), h.shape[1]), 10)
        depth[:20:2, :WIDTH] = depth[1:20:2, WIDTH:] = 0
    else:
        if kind in ("common", "unlinked"):
            # All three distinct founders have exactly the same four
            # central words. Their right flanks are cyclically permuted.
            shared = np.tile(MIDDLE[:1], (len(LEFT), 4))
            h = np.hstack((np.tile(LEFT, 3), shared, np.tile(RIGHT, 3)))
        else:
            h = np.hstack((LEFT, MIDDLE, RIGHT))
        pairs = np.repeat(list(combinations_with_replacement(range(3), 2)), 8, axis=0)
        depth = np.full((len(pairs), h.shape[1]), 10)
        if kind == "unlinked":
            depth[::2, -3*WIDTH:] = 0
            depth[1::2, :3*WIDTH] = 0
        elif kind == "identified":
            # Unequal coverage including sporadic dropouts.
            i, j = np.indices(depth.shape)
            depth[:] = 2*((i + 3*j) % 7)
        elif kind in ("neutral", "anchored"):
            # AA, AB, AC, BB and BC each split equally by half. No
            # carrier of A or B connects the halves within this block.
            # CC anchors the third row in both competing explanations.
            depth[:40:2, WIDTH:WIDTH+4] = depth[1:40:2, WIDTH+4:2*WIDTH] = 0
            if kind == "neutral":
                h[1, :WIDTH] = h[0, :WIDTH]
                h[1, 2*WIDTH:] = h[0, 2*WIDTH:]
    return h, pairs, depth


def _fit(kind, change="", *, exchange=False, rounds=0, failure=0.):
    h, pairs, depth = _cross(kind)
    width = h.shape[1]
    bp = 100 + np.cumsum(170 + np.arange(width) % 13)
    gaps = np.zeros(width-1)
    gaps[WIDTH-1::WIDTH] = np.resize([.003, .006], width//WIDTH-1)
    if change in ("samples", "combined"):
        sample = np.roll(np.arange(len(depth))[::-1], 5)
        pairs, depth = pairs[sample], depth[sample]
    if change in ("reverse", "combined"):
        bp = bp[0]+bp[-1]-bp[::-1]
        h, depth, gaps = h[:, ::-1], depth[:, ::-1], gaps[::-1]
    if change in ("alleles", "combined"):
        h = h ^ (np.arange(width) % 3 == 1)

    # Deterministic allele depths, balanced at heterozygous sites.
    # Recompute the recipient-excluded background after every recoding.
    p = np.array([.005, .5, .995])
    ad = depth * h[pairs].sum(axis=1) // 2
    gl = ad[..., None]*np.log(p) + (depth-ad)[..., None]*np.log1p(-p)
    seen = depth > 0
    _, background = cohort(gl, seen, leave_one_out=True)
    calibration = replace(local_release.fit_calibration([]), failure_rate=failure)
    blocks = []
    for b, sites in enumerate(np.split(np.arange(width), width//WIDTH)):
        candidate = h[:, sites]
        if kind in ("common", "unlinked"):
            candidate = np.unique(candidate, axis=0)
        block = local.LocalBlock(gl[:, sites], background[:, sites], seen[:, sites], gaps[sites[:-1]])
        block = local._mixed(block, OUTLIER)
        # Supply only the competing local dictionaries. Score them, fit
        # frequencies and release with the actual local model. No paths,
        # global counts or carrier labels are supplied to the assembler.
        search = local_search._Search(block, MASS, len(h), None)
        search.evaluate(candidate, "local")
        tied = kind in ("neutral", "anchored") and b == 1
        if tied:
            other = candidate.copy()
            other[:2, 4:] = candidate[1::-1, 4:]
            search.evaluate(other, "other phase")
        fit = search.finish("fixed local proposals")
        assert fit.tied == 1 + int(tied)
        leaders = fit.candidates
        if exchange:
            leaders = leaders[:fit.tied][::-1] + leaders[fit.tied:]
        if change in ("rows", "combined"):
            leaders = tuple(_relabel(c, 1+b+i) for i, c in enumerate(leaders))
        raw = local_release.release(block, replace(fit, candidates=leaders), MASS)
        if tied:
            assert len(raw.tied_evidence) == 2
            assert np.count_nonzero(raw.calls < 0) == 2*WIDTH
        terms = (local_release.CalibrationTerms(np.zeros(WIDTH), 0),) if tied and failure else ()
        selected = local_release.calibrate(raw, terms, calibration)
        blocks.append(local.LocalResult(sites[0], sites[-1]+1, sites, raw, selected))
    panels = local.ContigPanels(tuple(blocks), sum(b.selected.unknown_copies for b in blocks),
                                sum(b.selected.copies for b in blocks), MASS, calibration)
    with records._team(2 if change == "combined" else 1) as work:
        result = chromosome.assemble(gl, background, seen, bp, gaps, panels, depth=depth,
                                     outlier=OUTLIER, feedback_rounds=rounds, map_work=work)
    component, = result.components
    np.testing.assert_array_equal(component.indices, np.arange(width))
    assert tuple(s.indices[0] for s in result.segments[1:]) == component.breaks
    np.testing.assert_array_equal(np.hstack([s.indices for s in result.segments]), component.indices)
    np.testing.assert_array_equal(np.hstack([s.calls for s in result.segments]), component.calls)
    np.testing.assert_array_equal(component.withheld != 0, component.calls < 0)
    np.testing.assert_array_equal(component.origin != 0, component.calls >= 0)
    return h, component, blocks


@pytest.mark.parametrize("skew", [False, True])
@pytest.mark.parametrize("change", ["", "samples", "combined"])
def test_ordered_prefix_requires_distinct_admissions(monkeypatch, skew, change):
    # Three whole words, two outer names and a shared middle. In the
    # balanced cross the second and third words are exchangeable. A
    # unique full roster does not identify either narrower subset.
    a, b = LEFT[:2]
    middle = np.tile(MIDDLE[0], 2)
    h = np.stack([np.r_[a, middle, a], np.r_[a, middle, b], np.r_[b, middle, a]])
    pairs = np.repeat(list(combinations_with_replacement(range(3), 2)), 8, axis=0)
    if skew:
        pairs = np.vstack((pairs, np.tile([1, 1], (4, 1))))
    depth = np.full((len(pairs), h.shape[1]), 10)
    monkeypatch.setitem(globals(), "_cross", lambda kind: (h, pairs, depth))
    _, component, _ = _fit("common", change)
    parent, = [r for r in component.history if r["operation"] == "parent search"]
    assert parent["proposed"] == 3
    assert any(e["operation"] == "count" and e["accepted"] and e["count"] == 2 for e in parent["edits"])

    def offered(events):
        return any(e.get("prefix", False) for e in events)

    assert not offered(component.history)
    assert offered(parent["edits"]) == skew


@pytest.mark.parametrize("linked", [True, False])
def test_three_founders_across_four_identical_middle_blocks(linked):
    truth, fit, blocks = _fit("common" if linked else "unlinked", "combined", rounds=2)
    assert [len(b.selected.calls) for b in blocks] == [3]*3 + [1]*4 + [3]*3
    if linked:
        _order(fit.calls, truth)
        assert not fit.breaks and not fit.identity_flags
    else:
        # A common center cannot convey phase without a spanning observation.
        assert fit.breaks and fit.history[-1]["unresolved"]
        for flank in (slice(0, 3*WIDTH), slice(-3*WIDTH, None)):
            _order(fit.calls[:, flank], truth[:, flank])


def _order(calls, truth):
    """Match each full chromosome once, never independently by marker."""
    match = (calls[:, None] == truth).all(axis=-1)
    assert match.shape == (len(truth), len(truth)), calls
    assert np.all(match.sum(axis=0) == 1), calls
    return match.argmax(axis=0)


@pytest.mark.parametrize("change", ["samples", "rows", "reverse", "alleles", "combined"])
def test_identifiable_chromosome_keeps_one_global_correspondence(change):
    base, original, _ = _fit("identified")
    truth, fit, blocks = _fit("identified", change)
    ref = _order(original.calls, base)
    order = _order(fit.calls, truth)
    assert not fit.breaks and not fit.identity_flags and not fit.withheld.any()
    restored = np.hstack([blocks[b].selected.calls[fit.paths[order, t]] for t, b in enumerate(fit.blocks)])
    np.testing.assert_array_equal(restored, truth)
    # The level summaries precede the full fits. Compare the first
    # actual full-span hypothesis and the final issued arrangement.
    def initial(result):
        return next(r["score"] for r in result.history if r["operation"] == "initial")
    _close(initial(fit), initial(original))
    _close(fit.frequency[order], original.frequency[ref])
    alt = fit.alt_probability[order]
    if change in ("alleles", "combined"):
        alt = np.where(np.arange(alt.shape[1]) % 3 == 1, 1.-alt, alt)
    if change in ("reverse", "combined"):
        alt = alt[:, ::-1]
    _close(alt, original.alt_probability[ref])


@pytest.mark.parametrize("change", ["", "samples", "rows", "reverse", "alleles", "combined"])
def test_heterozygous_bridge_preserves_local_content_but_cannot_link(change):
    truth, fit, _ = _fit("bridge", change)
    assert fit.breaks == (WIDTH,) and fit.identity_flags == ((0, WIDTH), (1, WIDTH))
    assert fit.history[-1]["unresolved"]
    events = next(row for row in fit.history if row["operation"] == "identity")
    ties = [x for x in events["intervals"] if x["kind"] == "tie"]
    assert [(x["first"], x["last"], x["cut"]) for x in ties] == [(WIDTH, WIDTH, WIDTH)]
    for sites in (slice(None, WIDTH), slice(WIDTH, None)):
        _order(fit.calls[:, sites], truth[:, sites])


@pytest.mark.parametrize("kind", ["anchored", "neutral"])
@pytest.mark.parametrize("rounds, failure", [(0, 0.), (0, .14), (1, 0.)])
def test_tied_leader_order_cannot_supply_missing_phase(kind, rounds, failure):
    fits = [_fit(kind, exchange=swap, rounds=rounds, failure=failure) for swap in (False, True)]
    focus = slice(WIDTH, 2*WIDTH)
    aligned = []
    for h, result, _ in fits:
        assert not result.breaks
        # At each half of the plateau there are three distinct observed
        # homozygous strings. Exchanging two second halves changes their
        # phase but can never justify eliminating a founder.
        assert len(result.paths) == 3, result.calls
        if kind == "anchored":
            rows = _order(result.calls, h)
            if rounds == 0:
                assert np.all(result.origin[rows[:2], focus] & chromosome.FILLED)
            # Healthy reads and independent anchors give decisive odds.
            # Only one of the three named rows may be redrawn.
            alt = result.alt_probability[rows, focus]
            confidence = np.where(h[:, focus], alt, 1.-alt)
            assert confidence.min() > .96 and confidence.max() <= 1.-failure/(2*len(h)) + 1.e-8
        else:
            # The two equal exterior histories have no phase witness.
            # Keep the common third path and both exterior tracts.
            expected = h.copy()
            expected[:2, focus] = -1
            rows = np.argsort((result.calls[:, :WIDTH] == h[0, :WIDTH]).all(axis=1))
            np.testing.assert_array_equal(result.calls[rows], expected[[2, 0, 1]])
            _close(result.alt_probability[rows[1:], focus], .5)
        aligned.append((result.calls[rows], result.withheld[rows], result.alt_probability[rows]))
    for a, b in zip(*aligned, strict=True):
        if a.dtype.kind == "f":
            _close(a, b)
        else:
            np.testing.assert_array_equal(a, b)


def test_consensus_redraw_uses_the_selected_count_across_ties():
    # Two strongly identified common rows and one abstaining alternative.
    # Fix the leader set independently of how search scores their counts.
    dosage = 2*np.repeat(MIDDLE[:2], 5, axis=0)
    gl = np.log(np.where(dosage[...,None] == np.arange(3), 1., .002))
    q = np.broadcast_to([.25,.5,.25], gl.shape)
    block = local.LocalBlock(gl, q, np.ones_like(dosage, bool), np.zeros(WIDTH-1))
    search = local_search._Search(block, MASS, 3, None)
    search.offer((MIDDLE[:2], MIDDLE))
    fit = search.finish("fixed proposals")
    # Later replacement proposals are outside the two-panel tie under test.
    leaders = tuple(sorted((c for c in fit.candidates if c.origin == "supplied"), key=lambda c: len(c.panel)))
    assert [len(c.panel) for c in leaders] == [2, 3]
    release = local_release.release(block, replace(fit, candidates=leaders, tied=2), MASS)
    terms = (local_release.CalibrationTerms(np.zeros(WIDTH), 0),)
    selected = local_release.calibrate(release, terms, local_release.Calibration(.6, 0, 0))
    raw = release.marginal_alt()
    assert np.max(abs(raw-.5)) > .4
    calls, p, witness = chromosome._consensus(selected, 1)
    for i, row in enumerate(leaders[1].panel):
        shared = np.flatnonzero(np.all(leaders[0].panel == row, axis=1))
        if len(shared):
            _close(p[i], .8*raw[shared[0]] + .1)
        else:
            _close(p[i], .5)
            assert np.all(calls[i] == -1) and not witness[i].any()


def test_cli_evaluation_reads_only_the_requested_assembly(tmp_path):
    # Same small native simulation as test_evaluation. Fit discovery once
    # for both chromosomes and advance only y before automatic selection.
    repo = Path(__file__).resolve().parents[2]
    config = tmp_path/"source.toml"
    config.write_text((repo/"docs/examples/simulator.toml").read_text().replace("count = 1000", "count = 24")
                      .replace("[20, 30, 30]", "[4, 4, 4]"))
    root = tmp_path/"fit"
    node = NodeBudget.application(2, "2GiB")
    runs.run(config, output=root, stop_after="discovery", budget=node)
    runs.assembly(root, contigs=["y"], feedback_rounds=0, budget=node)

    def evaluate(stage, *, code=0):
        output = tmp_path/stage
        result = subprocess.run([repo/"bin/haploom", "evaluate", root, "--stages", stage, "--output", output,
                                 "--cores", "1", "--memory-limit", "2GiB"],
                                cwd=repo, capture_output=True, text=True, timeout=90)
        assert result.returncode == code, result.stderr
        if code:
            assert not output.exists()
            return result.stderr
        return json.loads(result.stdout)

    available = evaluate("available")
    assert available["contigs"] == ["x", "y"]
    assert available["stages"] == ["selected", "assembly"]
    assert available["stages_by_contig"] == {"x": ["selected"], "y": ["assembly"]}
    assert "x" in available["skipped"]["assembly"]
    assert available["totals"]["selected"]["markers"] == 24
    assert available["totals"]["assembly"]["markers"] == 24
    with (tmp_path/"available"/"founders.csv").open() as table:
        assert [(r["contig"], r["stage"]) for r in csv.DictReader(table)] == [
            ("x", "selected"), ("y", "assembly")]
    all_present = evaluate("all")
    assert all_present["stages_by_contig"] == {
        "x": ["initial", "selected"], "y": ["initial", "selected", "assembly"]}
    assert all_present["totals"]["initial"]["markers"] == 48
    assert all_present["totals"]["selected"]["markers"] == 48
    assert all_present["totals"]["assembly"]["markers"] == 24
    assert "unfinished assembly on x" in evaluate("assembly", code=2)
    runs.assembly(root, contigs=["x"], budget=node)
    home = runs._location(root)
    part = path_store.path(home, runs._state(home), "x")
    # Damage the final committed index in this disposable test product.
    with part.open("r+b") as file:
        file.seek(-1, 2)
        byte = file.read(1)[0]
        file.seek(-1, 2)
        file.write(bytes([byte ^ 1]))
    stamp = runs._stamp(part)
    selected = evaluate("selected")
    assert selected["contigs"] == available["contigs"] and selected["stages"] == ["selected"]
    assert selected["totals"]["selected"]["markers"] == 48
    assert "damaged checkpoint" in evaluate("assembly", code=2)
    assert runs._stamp(part) == stamp


@pytest.mark.parametrize("kind", ["anchored", "neutral"])
def test_tied_leader_feedback_and_checkpoint_keep_the_scored_rows(tmp_path, monkeypatch, kind):
    # Exercise the actual feedback search under all axis changes. A
    # restart without both tied inputs can silently lose the ambiguity.
    seeded = []
    release = local._release

    def fit(*args, **kwargs):
        seeds = kwargs["starts"]
        # Only the middle block has the two disjoint sets of readers.
        # Every block now also receives its original discovery starts.
        if not args[0].observed.all():
            seeded.append({tuple(sorted(map(tuple, panel))) for panel in seeds[1:]})
        return release(*args, **kwargs)

    monkeypatch.setattr(local, "_release", fit)
    h, component, blocks = _fit(kind, "combined", exchange=True, rounds=2, failure=.14)
    target = blocks[1].selected
    leaders = {tuple(sorted(map(tuple, c.panel))) for c in target.search.candidates[:target.tied]}
    assert len(leaders) == 2
    assert seeded and all(leaders <= seeds for seeds in seeded)
    with path_store.writing(tmp_path/"island", "leaders") as writer:
        writer.append(component)
        writer.finish(chromosome.release((component,)))
    saved, = path_store.read(tmp_path/"island", "leaders").components
    focus = slice(WIDTH, 2*WIDTH)
    rows = next(r for r in saved.reselections if r.block == 1)
    assert tuple(sorted(map(tuple, rows.latent))) in leaders
    fit = rows.release
    assert fit.tied == len(fit.tied_evidence) == 2
    assert {tuple(sorted(map(tuple, c.panel))) for c in fit.search.candidates[:fit.tied]} == leaders
    np.testing.assert_array_equal(fit.search.candidates[rows.leader].panel[rows.order], rows.latent)
    _close(fit.tied_evidence[rows.leader][0][rows.order], rows.bit_log_odds)
    np.testing.assert_array_equal(fit.has_depth, target.has_depth)
    np.testing.assert_array_equal(fit.unknown_slots[~fit.has_depth], 2)
    assert fit.copies == 2*int(fit.has_depth.sum())
    assert saved.history[-1]["unresolved"] and saved.history[-1]["omissions"] >= 1
    records = [r for r in saved.history if r["operation"] == "leader" and r["block"] == 1]
    assert records and all(r["tied"] == (2 if kind == "neutral" else 1) for r in records)
    assert not saved.verified and len(saved.paths) == 3
    np.testing.assert_array_equal(saved.origin, component.origin)
    disputed = rows.calls < 0
    assert disputed.sum() == 2*WIDTH
    _close(rows.consensus_alt_probability[disputed], .5)
    # Preservation of the two conditional phase hypotheses must not
    # turn their calibrated dosages into missing information.
    assert np.min(abs(rows.calibrated_alt_probability[disputed]-.5)) > .4
    if kind == "anchored":
        order = _order(saved.calls, h)
        assert np.all(saved.origin[order[:2], focus] & chromosome.FILLED)
    else:
        h[:2, focus] = -1
        assert sorted(saved.calls.tolist()) == sorted(h.tolist())
        _close(saved.alt_probability[saved.calls < 0], .5)
