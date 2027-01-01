"""A local fit can be reopened and reported without AD, GLs or a new search."""

import csv
import json
import os
from dataclasses import fields, is_dataclass, replace

import numpy as np
import pytest

from haploom.local import ContigPanels, LocalBlock, LocalResult, discover
from haploom.local_release import calibrate, fit_calibration, forecasts, heldout, predictions, release
from haploom.local_search import LocalCandidate, PanelSearch
from haploom.local_store import (ambiguity_counts, ambiguity_summary, panel_progress, progress_info,
                                 read_panels, verify_progress, write_panels, write_tables)
from haploom.observation_law import CopySupport
from haploom.quality_stage import _tables

_THREADS = min(2, len(os.sched_getaffinity(0)))


def _evidence(dosage):
    truth = np.array(dosage)
    observed = truth >= 0
    likelihood = np.where(np.arange(3) == truth[..., None], 1., .01)
    likelihood[~observed] = 1.
    return LocalBlock(np.log(likelihood), np.broadcast_to([.25, .5, .25], likelihood.shape),
                      observed, np.zeros(3))


def _fixture():
    # Force two tied completions at the missing last site and an inferior
    # one-row explanation. Score support and held-out predictions through
    # the real release code. The middle block has no discovery sites.
    block = _evidence([[0, 1, 2, -1], [2, 1, 0, -1]]*4 + [[-1]*4])
    rows = np.array([[0, 0, 1, 0], [1, 1, 0, 0]], np.int8)
    other = rows.copy()
    other[0, 3] = 1
    choices = (LocalCandidate(rows, np.full(2, .5), -2., -1., -3., 0., -6., True, "pooled"),
               LocalCandidate(other, np.full(2, .5), -2., -1., -3., 0., -6., True, "alternate"),
               LocalCandidate(rows[:1], np.ones(1), -8., -1., -1., 0., -10., False, "death"))
    search = PanelSearch(choices, np.array([-np.inf, -10., -6., -np.inf]), 2,
                         (("tied edit", 3), ("unvisited counts", 1)), 3, "no distinct residual")
    initial = release(block, search, .01, unoriented=np.array([False, True, False, True]))
    validation = _evidence([[0, 1, 2, 2], [2, 1, 0, 0], [2, 1, 2, -1]])
    terms = (heldout(forecasts(initial), validation, .01),)
    calibration = fit_calibration([terms])
    selected = calibrate(initial, terms, calibration)
    empty = PanelSearch((), np.full(2, -np.inf), 0, (), 0, "unresolved")
    unresolved = release(block, empty, .01)
    blocks = (LocalResult(0, 6, np.array([0, 2, 3, 5]), initial, selected, span_cm=0.),
              LocalResult(6, 9, np.empty(0, np.int64), None, None),
              LocalResult(9, 13, np.arange(9, 13), unresolved, unresolved))
    result = ContigPanels(blocks, initial.unknown_copies, initial.copies, initial.exposure.mass, calibration)
    return result, terms


def _equal(actual, expected):
    # All values here are read straight back from storage, including
    # floating arrays and infinities. No inference is recomputed.
    if is_dataclass(expected):
        assert type(actual) is type(expected)
        for f in fields(expected):
            _equal(getattr(actual, f.name), getattr(expected, f.name))
    elif isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        for x, y in zip(actual, expected, strict=True):
            _equal(x, y)
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


def _rows(directory, name):
    with (directory/name).open(encoding="utf-8", newline="") as stream:
        result = list(csv.DictReader(stream, dialect="excel-tab"))
    assert all(None not in row and None not in row.values() for row in result)
    return result


def test_representative_price_covers_the_actual_release_arrays(tmp_path):
    from haploom.local import PanelRoom
    from haploom.library_overlap import LibraryEvidence

    original, _ = _fixture()
    block = _evidence([[0, 1, 2, -1], [2, 1, 0, -1]]*4 + [[-1]*4])
    profile = np.arange(9)
    weights = np.ones(9)
    profile[2], weights[[0, 2]] = 0, .6
    measurement = LibraryEvidence(np.arange(9), profile, weights, 4, 1, 1, 0.)
    result = original.blocks[0]
    fit = release(replace(block, precision=measurement), result.initial.search, .01)
    weighted = replace(result, initial=fit, selected=fit)
    data = replace(original, blocks=(weighted, *original.blocks[1:]))
    path = tmp_path/"panels"
    write_panels(path, "weighted", data)
    for panels in (data, read_panels(path, "weighted")):
        for i in (0, 2):
            row = panels.blocks[i].selected
            assert row.supporters.dtype == np.float64
            k, markers = row.calls.shape
            # The row archive, sample vectors and search are priced separately.
            arrays = [value for key, value in vars(row).items()
                      if isinstance(value, np.ndarray) and key not in ("unknown_slots", "has_depth")]
            assert sum(a.nbytes for a in arrays) == markers*PanelRoom(k, 0).retained_site()


def test_archive_preserves_release_calibration_and_alternatives(tmp_path):
    data, _ = _fixture()
    key, path = ("observations", "map", .01), tmp_path/"panels"
    size = write_panels(path, key, data, threads=_THREADS)
    info = progress_info(path, key)
    assert info.key == key and info.bytes == path.stat().st_size == size
    assert info.complete and info.initial == info.selected == info.blocks == 3 and info.arrays > 0
    recovered = read_panels(path, key)
    _equal(recovered, data)
    # Stored confidence can be reused by the downstream release interface.
    # The marginal combines two floating terms. This tolerance is far below
    # a relevant allele-confidence difference.
    np.testing.assert_allclose(recovered.blocks[0].selected.marginal_alt(),
                               data.blocks[0].selected.marginal_alt(), rtol=1e-9, atol=1e-9)
    recovered.blocks[0].initial.calls.fill(-1)
    _equal(read_panels(path, key, threads=_THREADS), data)
    with pytest.raises(ValueError, match="identity"):
        read_panels(path, ("observations", "other-map", .01))
    partial = tmp_path/"partial"
    partial.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        read_panels(partial, key)


def test_reopening_tied_phase_preserves_predictions_separately_from_calls(tmp_path):
    train = _evidence([[1]*4]*18)
    a = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], np.int8)
    b = np.array([[0, 1, 0, 1], [1, 0, 1, 0]], np.int8)
    leaders = tuple(LocalCandidate(h, np.full(2, .5), -2., -1., -3., 0., -6., True, "test")
                    for h in (a, b))
    search = PanelSearch(leaders, np.array([-np.inf, -np.inf, -6.]), 2, (), 2, "fixed")
    initial = release(train, search, .01)
    terms = (heldout(forecasts(initial), _evidence([[1]*4]*4), .01),)
    fit = fit_calibration([terms])
    selected = calibrate(initial, terms, fit)
    block = LocalResult(0, 4, np.arange(4), initial, selected)
    record = ContigPanels((block,), initial.unknown_copies, initial.copies, .01, fit)
    path = tmp_path / "panels"
    write_panels(path, "phase", record)
    saved = read_panels(path, "phase")
    result = saved.blocks[0].selected
    assert np.all(result.calls == -1)
    choices = tuple(predictions(result, calibration=saved.calibration))
    assert len(choices) == 2
    for expected, (candidate, p, _, _) in zip((a, b), choices, strict=True):
        np.testing.assert_array_equal(candidate.panel, expected)
        assert np.all(np.where(expected, p, 1-p) > .99)
    _equal(saved, record)


def test_report_join_keys_withholding_and_ordered_ties(tmp_path):
    original, _ = _fixture()
    path = tmp_path/"panels"
    write_panels(path, "one", original)
    saved = read_panels(path, "one")
    a, b = tmp_path/"original", tmp_path/"reopened"
    names = write_tables(a, original)
    # The same rows can also arrive as individually formatted chunks.
    assert names == write_tables(b, saved, distribute=map)
    assert set(names) == {p.name for p in b.iterdir()}
    for name in names:
        assert (a/name).read_bytes() == (b/name).read_bytes()
    with pytest.raises(FileExistsError):
        write_tables(b, saved)
    blocks = _rows(b, "blocks.tsv")
    assert [row["status"] for row in blocks] == ["fitted"]*2 + ["uncovered"]*2 + ["unresolved"]*2
    assert [row["stage"] for row in blocks] == ["initial", "selected"]*3
    assert blocks[0]["tied"] == "2" and blocks[0]["active_samples"] == "8"
    assert [r["span_cm"] for r in blocks[:4]] == ["0.0", "0.0", "", ""]  # stored plateau and empty block
    assert 0. < float(blocks[0]["objective_tie_band_nats"]) < 1e-6
    assert blocks[2]["founders"] == "" and blocks[-1]["founders"] == "0"
    assert blocks[2]["objective_tie_band_nats"] == blocks[-1]["objective_tie_band_nats"] == ""
    assert blocks[-1]["count_margin_nats"] == ""
    sites = _rows(b, "sites.tsv")
    assert [int(r["retained_index"]) for r in sites] == [0, 2, 3, 5, 9, 10, 11, 12]
    assert [r["candidate"] for r in _rows(b, "candidates.tsv")] == ["0", "1", "2"]*2
    assert [r["tied"] for r in _rows(b, "candidates.tsv")] == ["1", "1", "0"]*2
    rows = _rows(b, "rows.tsv")
    assert [r["latent_bits"] for r in rows[:3]] == ["0010", "1100", "0011"]
    mask = original.blocks[0].initial.search.candidates[0].loss_ambiguous[0]
    assert not mask[-1]  # The unobserved last marker cannot support a loss warning.
    assert rows[0]["loss_ambiguous_bits"] == "".join(str(int(x)) for x in mask)
    assert rows[4]["loss_ambiguous_bits"] == ""
    assert [r["omitted"] for r in _rows(b, "omissions.tsv")] == ["3", "1"]*2
    sample = _rows(b, "samples.tsv")[8]
    assert sample["sample_index"] == "8" and sample["has_depth"] == "0" and sample["unknown_slots"] == "2"
    calls = [r for r in _rows(b, "alleles.tsv") if r["stage"] == "selected"]
    assert calls[3]["call"] == "-1" and calls[3]["agreement"] == "0"
    fit = saved.blocks[0].selected
    # Stored numerical values pass through TSV text. Only decimal
    # roundoff is expected, well below the threshold for a supported call.
    for key, values in (("conditional_alt", fit.alt_probability),
                        ("calibrated_conditional_alt", fit.calibrated_alt_probability),
                        ("orientation_probability", fit.row_orientation),
                        ("calibrated_marginal_alt", fit.marginal_alt())):
        np.testing.assert_allclose([float(r[key]) for r in calls], values.ravel(), rtol=1e-9, atol=1e-9)
    assert [int(r["orientation_group"]) for r in calls] == fit.orientation_groups.ravel().tolist()
    np.testing.assert_allclose([float(r["selected_orientation_probability"]) for r in sites[:4]],
                               fit.orientation_probability, rtol=1e-9, atol=1e-9)
    summary = json.loads((b/"summary.json").read_text())
    assert "representative panel and row identity" in summary["interpretation"]
    assert (summary["retained"], summary["projected"], summary["exposed_copies"]) == (13, 8, 16)
    assert all(summary["conventions"][key] for key in ("order", "tie", "scope"))
    for stage in ("initial", "selected"):
        group = summary["ambiguity"][stage]
        assert (group["searched"], group["uncovered"], group["unresolved"]) == (2, 1, 1)
        assert (group["ambiguous"], group["count_ambiguous"], group["tied_alternatives"]) == (1, 0, 1)
        assert group["competing_candidates"] == 2 and group["with_omissions"] == 1
        assert group["omissions"] == {"tied edit": 3, "unvisited counts": 1}
        assert group["stop_reasons"] == {"no distinct residual": 1, "unresolved": 1}
        assert group["founder_cells"] == fit.calls.size
        assert group["without_agreement"] == np.count_nonzero(~fit.agreement)
    report = summary["calibration"]
    assert report["supported_sites"] == saved.calibration.sites
    assert report["observed"] == saved.calibration.observed
    # Well below any marker-level change in the estimated incidence.
    np.testing.assert_allclose(report["failure_rate"], saved.calibration.failure_rate, rtol=1e-9, atol=1e-9)


def test_managed_repair_reuses_checkpoint_and_preserves_empty_chromosome(tmp_path):
    path = tmp_path/"empty"
    result = ContigPanels((), 0., 0, .5, fit_calibration([]))
    write_panels(path, "empty-fit", result)
    saved = read_panels(path, "empty-fit")
    _equal(saved, result)
    out = tmp_path/"tables"
    out.mkdir()

    def render():
        return _tables(out, "empty-fit", lambda folder: write_tables(folder, saved),
                       modules=("local_store", "quality_report"))

    assert render() and not render()
    assert not _rows(out, "blocks.tsv")
    summary = json.loads((out/"summary.json").read_text())
    assert summary["ambiguity"] == ambiguity_summary([])
    for group in summary["ambiguity"].values():
        assert group["searched"] == 0 and group["omissions"] == {}
        for key in ("margin_nats", "count_margin_nats"):
            assert group[key] == dict(finite=0, below_one=0, minimum=None, median=None)
    unchanged = [path, out/"summary.json", out/"blocks.tsv"]
    times = [p.stat().st_mtime_ns for p in unchanged]
    damaged = out/"rows.tsv"
    content = damaged.read_bytes()
    damaged.write_bytes(b"partial")
    assert render() and damaged.read_bytes() == content
    assert [p.stat().st_mtime_ns for p in unchanged] == times


def test_report_separates_latent_rows_from_rows_with_calls(tmp_path):
    result, _ = _fixture()
    first, *rest = result.blocks
    # Only a single observation backs the second allele pattern.
    block = _evidence([[0, 0, 2, 0]]*8 + [[2, 2, 0, 2]])
    fit = release(block, first.initial.search, .01)
    assert np.any(fit.calls[0] >= 0) and np.all(fit.calls[1] < 0)
    result = replace(result, blocks=(replace(first, initial=fit), *rest))
    summary = ambiguity_counts(result)["initial"]
    assert summary["founder_rows"] == 2 and summary["rows_without_calls"] == 1
    write_tables(tmp_path, result)
    rows = _rows(tmp_path, "blocks.tsv")
    assert rows[0]["founders"] == "2" and rows[0]["rows_without_calls"] == "1"
    assert rows[2]["rows_without_calls"] == "" and rows[-1]["rows_without_calls"] == "0"


def test_report_surfaces_excluded_leader_without_inflating_competition(tmp_path):
    result, _ = _fixture()
    b, *rest = result.blocks
    initial = b.initial
    s = initial.search
    extra = replace(s.candidates[0], log_likelihood=-.5, objective=-np.inf,
                    separation=-.2, unsupported=(1,))
    revised = replace(initial, search=replace(s, candidates=(*s.candidates, extra)))
    result = replace(result, blocks=(replace(b, initial=revised), *rest))
    summary = ambiguity_counts(result)
    assert summary["initial"]["rejected_candidates"] == summary["initial"]["rejected_leaders"] == 1
    assert summary["selected"]["rejected_leaders"] == 0
    assert summary["initial"]["competing_candidates"] == len(s.candidates)-1
    write_tables(tmp_path, result)
    a, b, *_ = _rows(tmp_path, "blocks.tsv")
    assert a["rejected_leader_separation_nats"] == "-0.2"  # serialized fixture input
    assert b["rejected_leader_separation_nats"] == ""


def test_scope_pools_finite_margins_across_blocks_and_distinguishes_count_ties():
    first, _ = _fixture()
    train = _evidence([[0, 1, 2, -1], [2, 1, 0, -1]]*3)
    winner, _, other = first.blocks[0].initial.search.candidates
    blocks = []
    for i, gap in enumerate((0., 1., 2., 3., 5.)):
        # Supply exact score gaps independent of the proposal path. The
        # first tie crosses counts and is distinct from the same-K tie in
        # the first chromosome. Include a margin at the one-nat boundary.
        challenger = replace(other, log_likelihood=-4.-gap, objective=-6.-gap)
        scores = np.array([-np.inf, challenger.objective, winner.objective])
        search = PanelSearch((winner, challenger), scores, 2 if i == 0 else 1, (), 2, "fixed")
        fit = release(train, search, .01)
        a = 4*i
        blocks.append(LocalResult(a, a+4, np.arange(a, a+4), fit, fit))
    exposed = CopySupport.pool(b.initial.exposure for b in blocks)
    second = ContigPanels(tuple(blocks), exposed.unexplained, exposed.copies, exposed.mass, fit_calibration([]))
    parts = [ambiguity_counts(c) for c in (first, second)]
    pooled = ambiguity_summary(iter(parts))
    # Real NumPy reductions must remain JSON numbers under both aggregation
    # scopes. No custom serializer may be needed by the public CLI.
    public = json.loads(json.dumps(pooled, allow_nan=False))
    assert type(public["initial"]["without_agreement"]) is int
    assert type(public["selected"]["founder_cells"]) is int
    for group in pooled.values():
        assert group["searched"] == 7 and group["unresolved"] == 1 and group["uncovered"] == 1
        assert group["ambiguous"] == 2 and group["count_ambiguous"] == 1
        assert group["tied_alternatives"] == 2 and group["competing_candidates"] == 7
        assert group["omissions"] == {"tied edit": 3, "unvisited counts": 1}
        for key, below, median in (("margin_nats", 2, 1.5), ("count_margin_nats", 1, 2.5)):
            stats = group[key]
            assert (stats["finite"], stats["below_one"]) == (6, below)
            # Ample allowance for rounding relative to the half-nat steps.
            np.testing.assert_allclose([stats["minimum"], stats["median"]], [0., median],
                                       rtol=1e-9, atol=1e-9)
    # A second selection uses the same input, without inheriting earlier totals.
    for group in ambiguity_summary(parts[1:]).values():
        assert group["searched"] == 5 and group["omissions"] == {}


def test_reversing_and_recoding_public_evidence_preserves_ambiguity_reports(tmp_path):
    dosage = np.array([[0, 1, 2, 0], [2, 1, 0, 2], [1, 1, 1, 1]]*4)
    gaps = np.array([.0002, 0., .0005])
    outputs = []
    for step in (1, -1):
        flip = (np.arange(4) % 2 == 0) & (step == -1)
        x = _evidence(np.where(flip, 2-dosage, dosage)[::step, ::step])
        fit = discover(x.log_gl, x.background, x.observed, gaps[::step], np.ones(4, bool), np.ones(4),
                       outlier=.001, depth=np.full_like(dosage, 10), bp=np.arange(1, 5), swapped=flip[::step])
        out = tmp_path/str(step)
        write_tables(out, fit, counts=ambiguity_counts(fit))
        outputs.append(json.loads((out/"summary.json").read_text())["ambiguity"])
    for stage in ("initial", "selected"):
        a, b = (x[stage] for x in outputs)
        assert a["searched"] == 1 and a["unresolved"] == 0
        for key in ("margin_nats", "count_margin_nats"):
            left, right = a.pop(key), b.pop(key)
            for field in ("minimum", "median"):
                if left[field] is not None:
                    # Allow numerical differences below displayed scientific margins.
                    np.testing.assert_allclose(left.pop(field), right.pop(field), rtol=1e-8, atol=1e-9)
            assert left == right
        assert a == b


def test_checkpoint_recovers_out_of_order_commits_and_validates_active_copy(tmp_path, monkeypatch):
    data, terms = _fixture()
    spans = [(b.start, b.stop) for b in data.blocks]
    first = [(b.indices, b.initial, terms if i == 0 else ()) for i, b in enumerate(data.blocks)]
    second = [replace(b, selected=b.initial) for b in data.blocks]
    path, key = tmp_path/"panels", "one-map"
    assert not progress_info(path).bytes
    with panel_progress(path, key, spans) as stream:
        assert not stream.initial and not stream.selected
        with pytest.raises(BlockingIOError):
            with panel_progress(path, key, spans):
                pytest.fail("two simultaneous publication owners")
        stream.append_initial((2, first[2]))
        snap = progress_info(path, key)
        assert (snap.blocks, snap.initial, snap.selected, snap.complete) == (3, 1, 0, False)
        assert snap.arrays > 0 and stream.bytes == snap.bytes
        with pytest.raises(ValueError, match="selection"):
            stream.append_selected((0, second[0]))
        stream.append_initial((0, first[0]))
        # A reader chose its extent before the writer committed another
        # block. Only the recorded bytes belong to that read-only copy.
        copied = tmp_path/"copy"
        copied.write_bytes(path.read_bytes()[:snap.bytes])
        assert verify_progress(copied, key, threads=_THREADS) == snap
    with pytest.raises(ValueError, match="identity"):
        with panel_progress(path, "new-map", spans):
            pytest.fail("wrong identity accepted")
    with pytest.raises(ValueError, match="spans"):
        with panel_progress(path, key, spans[:1]):
            pytest.fail("changed projection plan accepted")

    def lost_write(_):
        raise OSError("interrupted before publication")

    with pytest.raises(OSError, match="interrupted"):
        with panel_progress(path, key, spans, threads=_THREADS) as stream:
            assert len(stream.initial) == 2
            stream.append_initial((1, first[1]))
            with pytest.raises(ValueError, match="selection"):
                stream.append_selected((0, second[1]))
            stream.append_selected((0, second[0]))
            stable = progress_info(path)
            assert (stable.initial, stable.selected) == (3, 1)
            with monkeypatch.context() as fault:
                fault.setattr(os, "fdatasync", lost_write)
                with stream.batch():
                    for i in (2, 1):
                        stream.append_selected((i, second[i]))
                    assert progress_info(path) == stable
    assert path.stat().st_size > stable.bytes
    assert progress_info(path) == verify_progress(path, key) == stable
    with pytest.raises(ValueError, match="incomplete"):
        read_panels(path, key)
    prefix = path.read_bytes()[:stable.bytes]
    with panel_progress(path, key, spans) as stream:
        assert path.stat().st_size == stable.bytes
        assert len(stream.selected) == 1
        _equal(stream.selected[0], second[0])
        assert stream.selected[0].initial is stream.initial[0][1]
        _equal(stream.initial[0][2], terms)
        with pytest.raises(ValueError, match="calibration"):
            stream.finish(data)
        with stream.batch():
            for i in (2, 1):
                stream.append_selected((i, second[i]))
            assert progress_info(path) == stable
        assert progress_info(path).selected == 3
    assert not progress_info(path).complete
    with panel_progress(path, key, spans) as stream:
        for i, expected in enumerate(second):
            _equal(stream.selected[i], expected)
        stream.finish(data)
        assert stream.complete
    assert path.read_bytes()[:stable.bytes] == prefix
    assert verify_progress(path, key).complete
    _equal(read_panels(path, key, threads=_THREADS), data)


def test_pilot_archive_reuses_the_same_fold_only_on_unchanged_projection(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from haploom import local, local_stage, local_store

    block = _evidence([[0, 0, 1, 1], [1, 1, 1, 1], [2, 2, 1, 1]]*9)
    depth = np.arange(1, block.observed.size+1).reshape(block.observed.shape)
    data = local.Projected(replace(block, depth=depth), np.arange(1, 5), None)
    at = np.array([7, 8, 10, 12])
    press = SimpleNamespace(rows=32, gaps=block.gaps)
    path, key = tmp_path/"pilot", ("axes", None, "included")
    jobs = (("chr1", 1), ("chr1", 3))
    calls = []
    original = local._release

    def record(current, *args, **kwargs):
        calls.append(len(current.observed))
        return original(current, *args, **kwargs)

    monkeypatch.setattr(local, "_release", record)
    score, nominations = local_stage._pilot_block(data)
    assert score.observed and len(calls) == 1 and calls[0] < len(depth)
    with local_store.pilot_progress(path, key, jobs) as stream:
        stream.append((jobs[1], (score, ("chr1", at, block.gaps, nominations))))
    with local_store.pilot_progress(path, key, jobs) as stream:
        _equal(stream.scores[jobs[1]], score)
        stream.append((jobs[0], (None, None)))
    assert verify_progress(path, key).initial == len(jobs)
    with local_store.pilot_folds(path, key, unchanged={"chr2"}) as other:
        assert other.required is None
    with local_store.pilot_folds(path, key, unchanged={"chr1"}) as read:
        assert read.required.rows == max(map(len, nominations[0]))
        assert read("chr2", at, press) is None
        assert read("chr1", at[:-1], press) is None
        assert read("chr1", at, SimpleNamespace(rows=32, gaps=np.array([0., .001, 0.]))) is None
        # A cache miss must not request the old projection's memory.
        assert read("chr1", at, SimpleNamespace(rows=1, gaps=np.full(3, .0001))) is None
        with pytest.raises(local.LargerPanel) as need:
            read("chr1", at, SimpleNamespace(rows=1, gaps=block.gaps))
        assert 1 < need.value.args[0] < press.rows
        restored = read("chr1", at, press)
        _equal(restored, nominations)
        calls.clear()
        reused, terms = local._discover(data, .003, restored)
        assert calls == [len(depth)]
        assert len(terms) == 1
    calls.clear()
    fresh, new_terms = local._discover(data, .003)
    assert len(calls) == 2 and calls[0] < calls[1] == len(depth)
    np.testing.assert_array_equal(reused.calls, fresh.calls)
    # Independently recomputed conditional probabilities and contrasts.
    np.testing.assert_allclose(reused.alt_probability, fresh.alt_probability, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(terms[0].failure_log_ratio, new_terms[0].failure_log_ratio,
                               rtol=1e-9, atol=1e-10)
    with pytest.raises(ValueError, match="identity"):
        with local_store.pilot_folds(path, ("axes", None, "excluded")):
            pytest.fail("wrong population reused")
