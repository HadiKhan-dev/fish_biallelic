"""Recover the actual local row hypotheses used by chromosome assembly."""

from scipy.special import logit
import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from haploom import chromosome, local, path_data, path_report, path_search, path_store, path_sum


def _close(actual, expected):
    # Independent projections allow changes in reduction order, well
    # below the precision used for biological support.
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, equal_nan=False)


def _rows(calls):
    calls = np.asarray(calls, np.int8)
    alt = np.where(calls < 0, .5, np.where(calls == 1, .999, .001))
    return chromosome._Selected(calls, logit(alt), logit(np.ones_like(alt)),
                                np.broadcast_to(np.arange(len(calls))[:, None], calls.shape),
                                np.zeros(calls.shape[1]))


def _observations(alleles, missing=None, length=.002):
    # Four carriers homozygous for each known sequence. These are
    # deterministic 12x observations and no parent labels are supplied.
    alt = 12*np.repeat(alleles, 4, axis=0)
    p = np.array([.01, .5, .99])
    gl = alt[..., None]*np.log(p) + (12-alt[..., None])*np.log1p(-p)
    seen = np.ones(alt.shape, bool)
    if missing is not None:
        seen[:, missing] = False
    q = np.broadcast_to([.25, .5, .25], gl.shape)
    return path_data.prepare_data(gl, q, seen, 1+100*np.arange(alt.shape[1]),
                                  depth=12*seen, outlier=0.,
                                  gaps=np.diff(np.linspace(0., length, alt.shape[1])))


def _save(tmp_path, fitted):
    target = tmp_path/"assembled"
    with path_store.writing(target, "trial") as stream:
        stream.append(fitted)
        stream.finish(chromosome.release((fitted,)))
    return path_store.read(target, "trial").components[0]


def test_a_wholly_unreported_owner_cannot_be_resolved(tmp_path):
    # One isolated dictionary, so no exterior evidence is available to
    # fill an unissued bit. Missing part of a row is different from losing
    # its entire identity. Reopened reports must follow the released calls.
    for known in (0, 1, 6):
        words = np.zeros((1, 6), np.int8)
        data = _observations(words)
        words[:, known:] = -1
        block = local.LocalResult(0, 6, np.arange(6), None, _rows(words))
        component = chromosome._assemble(data, [block], [0], np.zeros(6), .01, map, 0)
        path = tmp_path/str(known)
        path.mkdir()
        saved = _save(path, component)
        assert np.count_nonzero(saved.calls >= 0) == known
        decision = saved.history[-1]
        assert decision["unissued_rows"] == ([] if known else [0])
        assert bool(decision["unresolved"]) == (known == 0)
        path_report.write_tables(path/"report", [("c", chromosome.release((saved,)))])
        with (path/"report"/"assembly_counts.tsv").open() as stream:
            row, = csv.DictReader(stream, dialect="excel-tab")
        assert int(row["unresolved"]) == (known == 0)
        assert int(row["verified"]) == int(saved.verified)
        _close(float(row["score"]), decision["score"])


def test_residual_founder_absent_from_both_feedback_starts():
    # Both the earlier local leader and the flanks miss the third
    # sequence. With no carriers of it, the two-row panel should stand.
    pair = np.array([[0]*10, [1]*10], np.int8)
    missing = np.array([0, 1]*5, np.int8)
    for alleles in (pair, np.vstack((pair, missing))):
        data = _observations(alleles)
        block = data.block(np.arange(10), map, None)
        result = local._release(block, None, 0., .01, starts=(pair, pair[::-1]), feedback=True)
        leader = result.search.candidates[0]
        assert set(map(tuple, leader.panel)) == set(map(tuple, alleles))
        assert any(set(map(tuple, c.panel)) == set(map(tuple, pair))
                   for c in result.search.candidates)


def test_real_reselection_resolves_the_winner_and_every_rival(tmp_path, monkeypatch):
    width = 6
    pair = np.array([[0]*width, [1]*width], np.int8)
    flank = np.vstack((pair, [1, 0, 1, 0, 1, 0]))
    target = np.vstack((pair, [0, 1, 0, 1, 0, 1]))
    data = _observations(np.hstack((flank, target, flank)))
    # Three blocks with different original row orders and a missing
    # dictionary entry. One omitted source block keeps IDs noncontiguous.
    source = np.array([0, 2, 3])
    originals = [pair[::-1], np.zeros_like(pair), pair]
    blocks = [local.LocalResult(i*width, (i+1)*width, i*width+np.arange(width), None, _rows(rows))
              for i, rows in enumerate(originals)]
    panels = SimpleNamespace(blocks=(blocks[0], None, blocks[1], blocks[2]))
    morgans = np.linspace(0., .002, 3*width)
    prepare = path_search.prepare
    observed = []

    def record(data, current, *args):
        grid = prepare(data, current, *args)
        observed.append((current, grid))
        return grid

    monkeypatch.setattr(path_search, "prepare", record)
    fitted = chromosome._assemble(data, blocks, source, morgans, .1, map, 1)
    assert len(observed) == 2
    last, grid = observed[-1]
    reloaded = _save(tmp_path, fitted)
    rows = reloaded.local_rows(panels)
    assert list(rows) == source.tolist()
    assert len(rows[2].calls) == 3 and len(blocks[1].selected.calls) == 2
    assert any(np.all(row == target[2]) for row in rows[2].calls)
    np.testing.assert_array_equal(rows[2].original, [-1, -1, -1])  # duplicated zero, absent one and novel
    for pos, block in enumerate(source):
        stored = rows[block]
        active = last[pos].selected
        # The actual feedback fit is authoritative. Original discovery
        # rows here lack a founder and cannot supply these diagnostics.
        revised = stored.release
        np.testing.assert_array_equal(stored.calls, active.calls)
        for field in ("supporters", "unseen", "agreement", "witness", "has_depth", "unknown_slots"):
            np.testing.assert_array_equal(getattr(revised, field), getattr(active, field))
        _close(revised.carrier_mass, active.carrier_mass)
        _close(revised.unknown_copies, active.unknown_copies)
        assert revised.copies == active.copies
        assert revised.search.stop == active.search.stop
        assert revised.search.omitted == active.search.omitted
        assert revised.search.evaluations == active.search.evaluations
        _close(revised.search.by_count, active.search.by_count)
        _close([revised.margin, revised.count_margin], [active.margin, active.count_margin])
        assert len(revised.search.candidates) == len(active.search.candidates)
        np.testing.assert_array_equal(revised.search.candidates[stored.leader].panel[stored.order], stored.latent)
        np.testing.assert_array_equal(stored.orientation_groups, active.orientation_groups)
        _close(stored.row_orientation, active.row_orientation)
        _close(stored.alt_probability, active.alt_probability)
        _close(stored.calibrated_alt_probability, active.calibrated_alt_probability)
        _close(stored.failure_probability, active.failure_probability)
        if pos != 1:
            assert sorted(stored.original) == [-1, 0, 1]
            for row, old in enumerate(stored.original):
                if old >= 0:
                    np.testing.assert_array_equal(stored.latent[row], originals[pos][old])
    rebuilt = [replace(b, selected=rows[index]) for b, index in zip(blocks, source, strict=True)]
    recovered = prepare(data, rebuilt, morgans, .1, map)
    _close(recovered.pair, grid.pair)
    _close(recovered.transfer, grid.transfer)
    assert reloaded.alternatives
    for fresh, saved in zip((fitted, *fitted.alternatives), (reloaded, *reloaded.alternatives), strict=True):
        np.testing.assert_array_equal(saved.paths, fresh.paths)
        for b, label in enumerate(reloaded.blocks):
            assert np.all((saved.paths[:, b] >= 0) & (saved.paths[:, b] < len(rows[label].calls)))
        _close(saved.frequency, fresh.frequency)
        expected = path_sum.score(*grid.args(fresh.paths.T, fresh.frequency))
        again = path_sum.score(*recovered.args(saved.paths.T, saved.frequency))
        _close(again, expected)
    np.testing.assert_array_equal(fitted.origin, reloaded.origin)
    np.testing.assert_array_equal(reloaded.origin == 0, reloaded.calls < 0)
    assert not np.any(reloaded.origin & chromosome.EXTERNAL)

    folder = tmp_path/"reports"
    path_report.write_tables(folder, [("x", chromosome.release((reloaded,)))])
    doc = json.loads((folder/"assembly_summary.json").read_text())
    support, = [r for r in reloaded.history if r["operation"] == "private support"]
    assert len(support["row_contrasts"]) == len(reloaded.paths)
    with (folder/"assembly_counts.tsv").open(newline="") as stream:
        counts, = csv.DictReader(stream, dialect="excel-tab")
    _close(float(counts["private_margin_nats"]), support["private_margin"])
    assert int(counts["private_conflicts"]) == len(support["opposed_rows"])
    with (folder/"assembly_reselections.tsv").open(newline="") as stream:
        listed = list(csv.DictReader(stream, dialect="excel-tab"))
    assert len(listed) == sum(len(row.calls) for row in reloaded.reselections)
    with np.load(folder/doc["contigs"][0]["archive"], allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["component_0_origin"], reloaded.origin)
        np.testing.assert_array_equal(archive["component_0_reselected_blocks"], source)
        for block in rows:
            prefix = f"component_0_block_{block}_"
            np.testing.assert_array_equal(archive[prefix+"original"], rows[block].original)
            np.testing.assert_array_equal(archive[prefix+"calls"], rows[block].calls)
            _close(archive[prefix+"calibrated_alt_probability"], rows[block].calibrated_alt_probability)
            fit = rows[block].release
            np.testing.assert_array_equal(archive[prefix+"selection_supporters"], fit.supporters)
            np.testing.assert_array_equal(archive[prefix+"selection_unknown_slots"], fit.unknown_slots)
            _close(archive[prefix+"selection_carrier_mass"], fit.carrier_mass)
            _close(archive[prefix+"selection_by_count"], fit.search.by_count)
            assert archive[prefix+"selection_tied"].item() == fit.tied
            candidate = int(archive[prefix+"leader"])
            panel = archive[prefix+f"selection_candidate_{candidate}_panel"]
            np.testing.assert_array_equal(panel[archive[prefix+"candidate_rows"]], rows[block].latent)


def test_soft_only_refresh_is_scored_but_roundoff_keeps_the_original_rows(tmp_path):
    bits = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], np.int8)
    data = _observations(bits, length=0.)
    local_input = local.LocalBlock(data.log_ratio, data.background, data.observed, np.zeros(3))
    raw = local._release(local_input, None, 0., .01)
    assert len(raw.calls) == 2

    def fit(odds):
        old = replace(raw, bit_log_odds=odds)
        block = local.LocalResult(0, 4, np.arange(4), None, old)
        result = chromosome._assemble(data, [block], [0], np.zeros(4), .01, map, 2)
        return old, result

    old, changed = fit(logit(.2+.6*raw.alt_probability))
    active, = changed.reselections
    np.testing.assert_array_equal(active.calls, old.calls)
    np.testing.assert_array_equal(active.original, [0, 1])
    assert np.max(abs(old.calibrated_alt_probability-active.calibrated_alt_probability)) > .1
    assert [event["changed"] for event in changed.history if event["operation"] == "selection"] == [1, 0]
    # Feedback proposes from each current dictionary. Count and link
    # comparisons run once, after the final selection has converged.
    assert [e["proposed_count"] for e in changed.history if e["operation"] == "selection"] == [2, 2]
    assert sum(e["operation"] == "initial" for e in changed.history) == 1
    np.testing.assert_array_equal(changed.origin, np.where(changed.calls < 0, 0, chromosome.LOCAL))

    # A tiny additive probability can be a large change in likelihood
    # for a deep opposing observation. Test rounding in the actual
    # evidence coordinates and retain the material tail as a separate case.
    tail = .5 + (1.-1.e-13)*(raw.alt_probability-.5)
    _, changed_tail = fit(logit(tail))
    assert len(changed_tail.reselections) == 1
    old, steady = fit(raw.bit_log_odds + 1.e-13)
    assert not steady.reselections
    assert sum(e["operation"] == "initial" for e in steady.history) == 1
    assert [event["changed"] for event in steady.history if event["operation"] == "selection"] == [0]
    original = SimpleNamespace(blocks=[SimpleNamespace(selected=old)])
    resolved = _save(tmp_path, steady).local_rows(original)[0]
    assert resolved.release is old
    assert np.shares_memory(resolved.calls, old.calls)
    assert np.shares_memory(resolved.bit_log_odds, old.bit_log_odds)
    _close(resolved.calibrated_alt_probability, old.calibrated_alt_probability)
    np.testing.assert_array_equal(resolved.original, [0, 1])


def test_origin_distinguishes_split_replacement_fill_and_withholding(tmp_path, monkeypatch):
    # Independent opposite flanks identify two sequences. One local row
    # has a mixture of existing calls and a hole. One site has no depth.
    width = 6
    pair = np.array([[0]*width, [1]*width], np.int8)
    data = _observations(np.tile(pair, (1, 3)), missing=width+2)
    middle = _rows([[0, -1, -1, 0, 0, 0]])
    blocks = [local.LocalResult(i*width, (i+1)*width, i*width+np.arange(width), None, rows)
              for i, rows in enumerate((_rows(pair), middle, _rows(pair)))]

    def propose(grid, *args):
        paths = np.array([[0, 1], [0, 0], [0, 1]])
        panel = path_search.fit(grid, paths)
        return panel, [path_search._record(panel, "initial", True)], []

    # Fix only the proposed links. Use the actual outside messages,
    # posterior, support, conflict checks and release masks.
    monkeypatch.setattr(path_search, "reconstruct", propose)
    result = chromosome._assemble(data, blocks, [0, 1, 2], np.linspace(0., .002, 18), .01, map, 0)
    stored = _save(tmp_path, result)
    assert not stored.reselections
    joint = chromosome.REFIT | chromosome.SPLIT
    expected = [[joint | chromosome.LOCAL, joint | chromosome.FILLED, 0],
                [joint | chromosome.REPLACED, joint | chromosome.FILLED, 0]]
    np.testing.assert_array_equal(stored.origin[:, width:width+3], expected)
    np.testing.assert_array_equal(stored.calls[:, width:width+3], [[0, 0, -1], [1, 1, -1]])


def test_distinct_peer_evidence_on_different_row_axes():
    # Use different dimensions and a pair of opposing bin assignments.
    # These are one-copy posteriors divided by sqrt(prior). Neither
    # sample indices nor the two dictionaries supply row correspondences.
    a = np.array([[.9, .1], [.1, .9], [.5, .5], [.8, .2], [.6, .4]])
    b = np.array([[.8, .1, .1], [.1, .7, .2], [.1, .2, .7], [.6, .1, .3], [.4, .3, .3]])
    x = np.stack([a, a[::-1]], axis=1) / np.sqrt([.55, .45])
    y = np.stack([b, b[:, ::-1]], axis=1) / np.sqrt([.4, .3, .3])
    expected = []
    for t in range(2):
        outside, inside = [], []
        for i in range(len(x)):
            for j in range(i):
                outside.append(x[i, t] @ x[j, t])
                inside.append(y[i, t] @ y[j, t])
        expected.append(np.average(inside, weights=outside)/np.mean(inside))
    _close(chromosome._compatibility(x, y), np.mean(expected))
    _close(chromosome._compatibility(x[::-1], y[::-1]), np.mean(expected))
    _close(chromosome._compatibility(x[:1], y[:1]), 1.)  # no distinct peer
    _close(chromosome._compatibility(np.ones_like(x), y), 1.)  # no outside contrast


def test_no_consensus_or_witness_for_rows_absent_in_another_leader():
    # Test the projection law alone. Two complete words correspond,
    # while a third label under one count has no cardinal counterpart.
    h = np.array([[1, 0], [0, 0]], np.int8)
    wider = np.vstack((h[1], [1, 1], h[0])).astype(np.int8)
    p = .01 + .98*h
    search = SimpleNamespace(candidates=(SimpleNamespace(panel=h), SimpleNamespace(panel=wider)))
    release = SimpleNamespace(tied=2, search=search, calls=h, marginal_alt=lambda *, calibrated: p,
                              failure_probability=np.zeros(h.shape[1]),
                              witness=np.array([[True, False], [False, True]]))
    calls, confidence, witness = chromosome._consensus(release, 1)
    np.testing.assert_array_equal(calls, [[0, 0], [-1, -1], [1, 0]])
    np.testing.assert_array_equal(witness, [[False, True], [False, False], [True, False]])
    _close(confidence, [[.01, .01], [.5, .5], [.99, .01]])


def test_feedback_resolves_unobserved_half_probabilities_in_canonical_order(monkeypatch):
    from haploom import local_search
    # The same site is represented once in each REF/ALT naming. A
    # material preference should survive. Ties and numerical noise
    # should nominate the same allele without creating a witness.
    proposals = []
    search = local_search.search_panel

    def record(*args, starts, **kwargs):
        proposals.append(starts[0].copy())
        return search(*args, starts=starts, **kwargs)

    monkeypatch.setattr(local_search, "search_panel", record)
    bits = np.repeat(np.array([[0], [1]], np.int8), 6, axis=1)
    p = np.array([[.5, .5+2e-13, .5-2e-13, .5+1e-5, .5-1e-5, .5]])
    # Include a supported update even though its prior is neutral.
    update = np.array([[-1, -1, -1, -1, -1, 1]], np.int8)
    for flip in (np.zeros(6, bool), np.ones(6, bool)):
        data = replace(_observations(bits ^ flip), swapped=flip)
        scored = replace(_rows(np.full_like(bits, -1)),
                         bit_log_odds=logit(np.where(flip, 1-p, p).repeat(2, axis=0)))
        block = local.LocalResult(0, 6, np.arange(6), None, scored)
        grid = path_search.prepare(data, [block], np.linspace(0., .002, 6), .01, map)
        panel = SimpleNamespace(paths=np.zeros((len(grid.starts), 1), int))
        calls = np.where((update >= 0) & flip, 1-update, update)
        chromosome._reselect(data, [block], grid, panel, SimpleNamespace(calls=calls),
                             row_room=None, scored=[block])
    assert len(proposals) == 2
    np.testing.assert_array_equal(proposals[0], proposals[1])
    assert proposals[0].sum() == 2


def test_selection_keeps_the_incumbent_before_and_after_a_feedback_round(monkeypatch):
    # The full-data winner can be absent from the discovery frontier.
    # Use a two-row candidate and let the assembled template lose one.
    width = 6
    bits = np.array([[0]*width, [1]*width], np.int8)
    data = _observations(bits)
    raw = local._release(data.block(np.arange(width), map, None), None, 0., .01)
    winner = raw.search.candidates[0].panel
    assert raw.tied == 1 and len(winner) == 2
    changed = chromosome._Selected(raw.calls, raw.bit_log_odds, raw.orientation_log_odds,
                                   raw.orientation_groups, raw.failure_probability, winner)
    active = []
    original = local._release

    def record(*args, starts, **kwargs):
        active.append(starts)
        return original(*args, starts=starts, **kwargs)

    monkeypatch.setattr(local, "_release", record)
    for previous in (raw, changed):
        block = local.LocalResult(0, width, np.arange(width), None, previous)
        grid = path_search.prepare(data, [block], np.linspace(0., .002, width), .01, map)
        panel = SimpleNamespace(paths=np.zeros((len(grid.starts), 1), int))
        update = SimpleNamespace(calls=winner[:1])
        result, changes = chromosome._reselect(data, [block], grid, panel, update,
                                               row_room=None, scored=[block])
        assert not changes and result[0] is block
        template, incumbent = active[-1]
        np.testing.assert_array_equal(template, winner[:1])
        np.testing.assert_array_equal(incumbent, winner)


def test_resumed_feedback_charges_saved_words_independently_of_live_width(tmp_path):
    from haploom.local_release import _archive_room

    panel = np.tile([[0, 1], [1, 0]], (1, 6))
    block = _observations(panel).raw
    fit = local._release(block, None, .002, .01)
    width = max(len(c.panel) for c in fit.search.candidates)
    archive = _archive_room(fit.search, panel.shape[1])
    assert archive > width
    path = tmp_path/"assembled"
    with path_store.writing(path, "resume", progress_minutes=0) as writer:
        writer.save([({"iteration": 0}, {0: fit})], None)
    with path_store.writing(path, "resume") as writer:
        with pytest.raises(local.LargerPanel) as error:
            writer.resume(local.PanelRoom(width, archive-1))
        assert error.value.required == local.PanelRoom(width, archive)
        writer.reload()
        history, search = writer.resume(local.PanelRoom(width, archive))
        assert search is None
        np.testing.assert_array_equal(history[0][1][0].calls, fit.calls)


def test_resume_charges_the_stored_rosters_including_rivals(tmp_path):
    # The writer could have doubled a 32-row reservation to 64. The
    # 33-row rival sets the new requirement, even with a 32-row winner.
    def panel(width):
        names = np.arange(width, dtype=np.int64)[None, :]
        return path_search.Panel(names, np.full(width, 1./width), -10., np.zeros(40), True, 1)

    path = tmp_path/"assembled"
    with path_store.writing(path, "key", progress_minutes=0) as writer:
        writer.save([], (panel(32), [], [panel(33)]))
    with path_store.writing(path, "key", progress_minutes=0) as writer:
        with pytest.raises(local.LargerPanel) as short:
            writer.resume(32)
        assert short.value.args == (33,)
        writer.reload()
        history, (winner, _, (rival,)) = writer.resume(33)
    assert not history
    np.testing.assert_array_equal(winner.paths, panel(32).paths)
    np.testing.assert_array_equal(rival.paths, panel(33).paths)

    # A settled fit and an earlier opponent can share path storage.
    # Comparison recognizes a prior visit by identity, even if another
    # independent fit has exactly the same labels in a different array.
    from haploom.path_hierarchy import Child, Continuation

    repeated = replace(winner, score=-9.)
    child = Child(0, 1, winner.paths, winner.frequency)
    trial = path_search.FirstStart((), (winner.paths,), (repeated,), (winner,),
                                   ((winner, panel(32), rival),))
    with path_store.writing(path, "key", progress_minutes=0) as writer:
        writer.save([], Continuation([child], [], [], (), trial))
    with path_store.writing(path, "key") as writer:
        with pytest.raises(local.LargerPanel) as short:
            writer.resume(32)
        assert short.value.args == (33,)
        writer.reload()
        _, stage = writer.resume(33)
    first, independent, wide = stage.root.groups[0]
    assert first is stage.root.polished[0]
    assert first.paths is stage.root.settled[0].paths is stage.root.retained[0]
    assert independent.paths is not first.paths
    np.testing.assert_array_equal(wide.paths, rival.paths)


def test_replanning_before_the_progress_interval_retains_feedback(tmp_path):
    path = tmp_path/"part"
    with path_store.writing(path, "fit", progress_minutes=60) as writer:
        rounds = [({"iteration": 0, "changed": 0}, {})]
        assert not writer.save(rounds, None)
        assert not path_store.pending(path)
        writer.reload()
        saved, search = writer.resume(32)
        assert search is None and saved == rounds
        assert writer.stats["feedback_reused"] == 1
        assert writer.stats["progress_bytes_written"] > 0


def test_deferred_root_checkpoint_freezes_the_completed_start(tmp_path, monkeypatch):
    from haploom import path_transmission

    pair = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], np.int8)
    data = _observations(np.tile(pair, (1, 3)))
    blocks = [local.LocalResult(i, i+4, np.arange(i, i+4), None, _rows(pair)) for i in range(0, 12, 4)]

    def fit(writer=None):
        return chromosome._assemble(data, blocks, [0, 1, 2], np.linspace(0., .002, 12), .01, map, 0,
                                    row_room=32, progress=writer)

    expected = fit()

    def pressure(*args, **kwargs):
        # Ownership and any second offer have already extended the
        # history. Only the first complete start may be in the snapshot.
        raise local.LargerPanel(33)

    path = tmp_path/"part"
    with monkeypatch.context() as patch:
        patch.setattr(path_transmission, "resolve", pressure)
        with path_store.writing(path, "fit", progress_minutes=60) as writer:
            with pytest.raises(local.LargerPanel):
                fit(writer)

    original = path_search._search

    def check(grid, start, *args):
        assert start is not grid.initial
        return original(grid, start, *args)

    monkeypatch.setattr(path_search, "_search", check)
    with path_store.writing(path, "fit") as writer:
        actual = fit(writer)
        assert writer.stats["root_start_reused"] == 1
    assert [row["operation"] for row in actual.history] == [row["operation"] for row in expected.history]
    np.testing.assert_array_equal(actual.calls, expected.calls)
    np.testing.assert_array_equal(actual.paths, expected.paths)
    _close(actual.frequency, expected.frequency)
    assert len(actual.alternatives) == len(expected.alternatives)
    for a, b in zip(actual.alternatives, expected.alternatives, strict=True):
        np.testing.assert_array_equal(a.paths, b.paths)
        _close(a.score, b.score)


@pytest.mark.parametrize("interrupt", ["copy", "rows", "mesh"])
def test_restart_last_complete_level_and_rebuild_boundary_report(tmp_path, monkeypatch, interrupt):
    import shutil

    from haploom import path_hierarchy, path_levels, path_mesh

    # Twelve connected blocks need two levels. Independent libraries
    # observe one last block, so its unresolved boundary must persist.
    sites = np.arange(13*4)
    pair = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], np.int8)
    words = np.tile(np.repeat(pair, 8, axis=0), 13)
    seen = (np.arange(16)[:, None] % 2) == (sites >= 48)
    gl = np.where(2*words[..., None] == np.arange(3), 0., -8.)
    axis = sites*.0001
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen,
                                  1+sites, depth=12*seen, outlier=0., gaps=np.diff(axis))
    blocks = [local.LocalResult(i, i+4, sites[i:i+4], None, _rows(pair)) for i in range(0, len(sites), 4)]

    def fit(writer=None, room=32):
        return chromosome._assemble(data, blocks, list(range(len(blocks))), axis, .01, map, 0,
                                    row_room=room, progress=writer)

    plans = []
    batches = path_levels.batches

    def record(*args, **kw):
        plan = batches(*args, **kw)
        if not plan.done:
            plans.append([vars(b) for b in plan.boundaries])
        return plan

    with monkeypatch.context() as patch:
        patch.setattr(path_levels, "batches", record)
        expected = fit()
    assert len(plans) == 2

    # A grant change before the normal clock tick must also save L1.
    error = dict(copy=InterruptedError, rows=local.LargerPanel, mesh=path_mesh.LargerMesh)[interrupt]
    merge = path_hierarchy._merge
    attempts = []

    def pause(*args):
        level = args[6]  # _merge receives the planning level after its children.
        attempts.append(level)
        if level == 2:
            raise error(64)
        return merge(*args)

    path = tmp_path/"component"
    with monkeypatch.context() as patch:
        patch.setattr(path_hierarchy, "_merge", pause)
        with path_store.writing(path, "fit", progress_minutes=0 if interrupt == "copy" else 60) as writer:
            with pytest.raises(error):
                fit(writer)
            assert writer.stats["progress_bytes_written"] > 0
    # Count the actual non-singleton batches that were completed in
    # the clean first level. The partition can be balanced several ways.
    first = next(e for e in expected.history if e["operation"] == "assembly level")
    joins = len(first["batches"])
    assert joins >= 2 and attempts == [1]*joins + [2]
    if interrupt == "copy":
        target = tmp_path/"copy"/path.name
        target.parent.mkdir()
        shutil.copyfile(path, target)
        path_store.verify(target, "fit", provisional=path_store.pending(path))
        path = target

    def resume(*args):
        assert args[6] == 2
        return merge(*args)

    monkeypatch.setattr(path_hierarchy, "_merge", resume)
    with path_store.writing(path, "fit") as writer:
        with pytest.raises(local.LargerPanel):
            writer.resume(1)
        writer.reload()
        actual = fit(writer, room=16)
        assert writer.stats["levels_reused"] == 1 and not writer.stats["panels_reused"]
        writer.append(actual)
        writer.finish(chromosome.release((actual,)))
    assert not path_store.pending(path)
    assembly = path_store.read(path, "fit")
    actual, = assembly.components
    for name in ("calls", "origin", "paths", "withheld"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    _close(actual.alt_probability, expected.alt_probability)
    _close(actual.frequency, expected.frequency)
    assert actual.breaks == expected.breaks and actual.identity_flags == expected.identity_flags
    assert actual.history[-1]["untested_row_cuts"] == expected.history[-1]["untested_row_cuts"] > 0

    folder = tmp_path/"report"
    path_report.write_tables(folder, [("x", assembly)])
    with (folder/"assembly_search.tsv").open() as stream:
        levels = [json.loads(row["details"]) for row in csv.DictReader(stream, dialect="excel-tab")
                  if row["operation"] == "assembly level"]
    live = {}
    for event, full in zip(levels, plans, strict=True):
        for change in event["boundary_updates"]:
            assert live.get(change["cut"]) != change
            live[change["cut"]] = change
        assert list(live.values()) == full
        for batch in event["batches"]:
            for cut in range(batch["first"]+1, batch["stop"]):
                live.pop(cut, None)
    assert list(live) == [12]


def test_replay_every_feedback_and_panel_boundary_once(tmp_path, monkeypatch):
    # A softened two-word dictionary changes only its probabilities.
    # Source ID 7 deliberately differs from the within-component index.
    data = _observations(np.array([[0, 1]*2, [1, 0]*2], np.int8), length=0.)
    sites = np.arange(4)
    raw = local._release(data.block(sites, map, None), None, 0., .01)
    softened = .2 + .6*raw.alt_probability
    initial = replace(raw, bit_log_odds=logit(softened))
    blocks = [local.LocalResult(0, 4, sites, None, initial)]

    def fit(writer, room=32):
        return chromosome._assemble(data, blocks, [7], np.zeros(4), .01, map, 2,
                                    row_room=room, progress=writer)

    expected = fit(None)
    rounds = [r["changes"] for r in expected.history if r["operation"] == "selection"]
    assert rounds == [((7, "probability"),), ()]
    path = tmp_path/"part"
    save = path_store._Writer.save
    stops = []

    def interrupt(writer, completed, searched):
        save(writer, completed, searched)
        kind = "feedback" if searched is None else "panel" if isinstance(searched, tuple) else "start"
        stops.append((len(completed), kind))
        raise InterruptedError("checkpoint cut")

    with monkeypatch.context() as patch:
        patch.setattr(path_store._Writer, "save", interrupt)
        for reused in (0, 1, 2, 2):
            with path_store.writing(path, "key", progress_minutes=0) as writer:
                with pytest.raises(InterruptedError, match="checkpoint cut"):
                    fit(writer)
                assert writer.stats["feedback_reused"] == reused
                assert writer.stats["progress_bytes_written"] > 0
    assert stops == [(1, "feedback"), (2, "feedback"), (2, "start"), (2, "panel")]
    assert not path_store.info(path).complete

    def repeated(*args, **kwargs):
        pytest.fail("reran an already recovered decision")

    monkeypatch.setattr(chromosome, "_reselect", repeated)
    monkeypatch.setattr(path_search, "reconstruct", repeated)
    with path_store.writing(path, "key", progress_minutes=0) as writer:
        # The actual retained two-row data still fit on a smaller grant.
        actual = fit(writer, room=16)
        writer.append(actual)
        writer.finish(chromosome.release((actual,)))
        assert writer.stats["panels_reused"] == 1 and writer.stats["feedback_reused"] == 2
    assert not path_store.pending(path)
    actual, = path_store.read(path, "key").components
    assert [r["changes"] for r in actual.history if r["operation"] == "selection"] == rounds
    assert actual.verified == expected.verified
    folder = tmp_path/"reported"
    path_report.write_tables(folder, [("x", chromosome.release((actual,)))])
    with (folder/"assembly_search.tsv").open() as stream:
        rows = list(csv.DictReader(stream, dialect="excel-tab"))
    for event, row in zip(expected.history, rows, strict=True):
        if event["operation"] in ("selection", "initial", "decision"):
            fields = json.loads(row["details"])
            assert 1 <= fields["sweeps"] <= path_search._FREQUENCY_UPDATES
            assert isinstance(fields["converged"], bool)
            for name in ("converged", "sweeps"):
                assert fields[name] == event[name]
    assert actual.reselections[0].block == 7
    np.testing.assert_array_equal(actual.paths, expected.paths)
    np.testing.assert_array_equal(actual.calls, expected.calls)
    _close(actual.frequency, expected.frequency)
    _close(actual.alt_probability, expected.alt_probability)


@pytest.mark.parametrize("resource", ["rows", "mesh"])
def test_sibling_readmission_keeps_other_completed_joins(tmp_path, monkeypatch, resource):
    from haploom import path_hierarchy, path_mesh

    pair = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], np.int8)
    data = _observations(np.tile(pair, (1, 12)))
    blocks = [local.LocalResult(i, i+4, np.arange(i, i+4), None, _rows(pair)) for i in range(0, 48, 4)]

    def fit(writer=None):
        return chromosome._assemble(data, blocks, tuple(range(12)), np.linspace(0., .002, 48),
                                    .01, map, 0, row_room=32, progress=writer)

    expected = fit()
    seen = []
    error = local.LargerPanel if resource == "rows" else path_mesh.LargerMesh
    merge = path_hierarchy._merge

    def admit(*args):
        children, level = args[5:7]
        if level == 1:
            seen.append((children[0].lo, children[-1].hi))
            if seen[-1] == (4, 8) and seen.count((4, 8)) == 1:
                raise error(64)
        return merge(*args)

    monkeypatch.setattr(path_hierarchy, "_merge", admit)
    path = tmp_path/"admission"
    with path_store.writing(path, "fit", progress_minutes=60) as writer:
        with pytest.raises(error):
            fit(writer)
        assert writer.stats["progress_bytes_written"] > 0
    with path_store.writing(path, "fit") as writer:
        actual = fit(writer)
        writer.append(actual)
        writer.finish(chromosome.release((actual,)))
    assert seen == [(0, 4), (4, 8), (8, 12), (4, 8)]
    np.testing.assert_array_equal(actual.paths, expected.paths)
    np.testing.assert_array_equal(actual.calls, expected.calls)
    _close(actual.frequency, expected.frequency)
    assert actual.identity_flags == expected.identity_flags and actual.breaks == expected.breaks
    assert [e["operation"] for e in actual.history] == [e["operation"] for e in expected.history]


def test_unlinked_terminal_block_preserves_completed_children_and_their_archive(monkeypatch):
    # Neither group observes the other island. The first twelve blocks
    # are linked by the same samples as in their standalone assembly.
    sites = np.arange(13*4)
    pair = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], np.int8)
    words = np.tile(np.repeat(pair, 8, axis=0), 13)
    seen = (np.arange(16)[:, None] % 2) == (sites >= 48)
    gl = np.where(2*words[..., None] == np.arange(3), 0., -8.)
    axis = sites*.0001
    data = path_data.prepare_data(gl, np.broadcast_to([.25, .5, .25], gl.shape), seen,
                                  1+sites, depth=12*seen, outlier=0., gaps=np.diff(axis))
    blocks = [local.LocalResult(i, i+4, sites[i:i+4], None, _rows(pair)) for i in range(0, len(sites), 4)]

    def fit(n):
        return chromosome._assemble(data, blocks[:n], tuple(range(n)), axis, .01, map, 0)

    linked = fit(12)
    offered = []
    solve = path_search.solve

    def inspect(grid, section, data, gaps, joined, *args, **kwargs):
        if len(section) == len(blocks):
            assert joined is not None
            offered.append([a for a, _ in grid.archive])
        return solve(grid, section, data, gaps, joined, *args, **kwargs)

    monkeypatch.setattr(path_search, "solve", inspect)
    full = fit(13)
    assert offered == [[0, 4, 8]]
    assert full.breaks == (48,) and not linked.breaks
    assert sorted(map(tuple, full.calls[:, :48])) == sorted(map(tuple, linked.calls))
