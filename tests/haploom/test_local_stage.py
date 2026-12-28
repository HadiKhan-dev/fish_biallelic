"""The public pilot and selected local dictionaries share one experiment."""

import csv
import json
import subprocess
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from haploom import api, family_stage, local_stage, local_store, runs
from haploom.resources import NodeBudget, _workload

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs/examples/observed.toml"
BIN = ROOT / "bin/haploom"


def test_optional_workers_leave_a_turn_and_room_for_the_next_block():
    from contextlib import ExitStack
    from operator import call

    n, width = 132, 64
    nbytes = (local_stage._retained(4 << 20, n, 2*width, 32)
              + local_stage._space(n, width, 32)[0]+2*local_stage._INTERPRETER+(1 << 20))
    node = NodeBudget(2, nbytes, resident_bytes=0)

    def enter(stack, rows):
        plan = local_stage._retained(4 << 20, n, 2*width, rows)
        size = plan + local_stage._space(n, width, rows)[0]
        return plan, stack.enter_context(local_stage._operators(node, .5, None, 2*n*width, size))

    with _workload(node, 2, node.capacity, .5) as client:
        with ExitStack() as stack:
            with _workload(node, 2, node.capacity, .5) as peer, peer.setup(2):
                plan, execute = enter(stack, 32)
                assert execute is call
            with local_stage._jobs(client, plan, n, width):
                assert node.snapshot().cpus == 1

        def attempt(*, rows):
            with ExitStack() as stack:
                plan, execute = enter(stack, rows)
                with local_stage._jobs(client, plan, n, width, rows):
                    if rows == 32:
                        assert execute is not call
                        raise local_stage.local.LargerPanel(33)
                    assert rows == 64 and execute is call

        local_stage._sized(attempt)
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


def test_growth_reply_releases_the_startup_charge():
    from concurrent.futures import ThreadPoolExecutor

    node = NodeBudget(2, 1 << 30, resident_bytes=0)
    def fit(count):
        if count > 32:
            raise local_stage.local.LargerPanel(count)
        return count

    # Isolate the receipt and the budget in one interpreter. The process
    # replay also checks a 33-row fit and the competing chromosome.
    with _workload(node, 2, node.capacity, 2) as team, ThreadPoolExecutor(1) as worker:
        assert team.reserve_pool(1, local_stage._INTERPRETER, 0)
        with pytest.raises(local_stage.local.LargerPanel, match="33"):
            local_stage._submit(worker, team, fit, 33)
        assert team.starting == 0
        assert local_stage._submit(worker, team, fit, 32) == 32
        assert team.starting == 0
        team.retired(local_stage._INTERPRETER)


@pytest.mark.parametrize("slots", [1, 2])
def test_widest_pending_block_can_start_early_without_reordering_the_prefix(slots):
    node = NodeBudget(slots, 1 << 30, resident_bytes=0)
    active = Event()
    order = []
    def fit(i):
        if i == 6:
            active.set()
        if slots == 2:
            assert active.wait(2)
        order.append(i)
        return i

    # Resume at position three, with a wider completed block present.
    widths = (224, 48, 42, 40, 63, 60, 111, 36)
    with _workload(node, slots, node.capacity, 4) as client:
        with local_stage._jobs(client, 0, 24, 111) as (blocks, _):
            output = list(blocks(fit, range(3, 8), width=widths.__getitem__))
    assert output == list(range(3, 8))
    if slots == 1:
        assert order == output
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


@pytest.mark.parametrize("rows", [32, 48])
def test_uneven_blocks_borrow_exact_width_and_return_each_grant(rows):
    # A long owner and two real N320 widths fit two slots only if the
    # scheduler charges the waiting block's width at the current row room.
    widths = (800, 243, 493)
    sizes = [local_stage._space(320, width, rows)[0] for width in widths]
    base = sizes[0] + (4 << 20)
    node = NodeBudget(2, base + sizes[2], resident_bytes=0)
    finished = Event()
    borrowed = []

    def fit(i):
        if i == 0:
            assert finished.wait(3)
        else:
            usage = node.snapshot()
            borrowed.append((i, usage.cpus, usage.active_bytes, usage.reserved_bytes))
            if i == 1:
                finished.set()
        return i

    with _workload(node, 2, node.capacity, 5) as client:
        with local_stage._jobs(client, 4 << 20, 320, widths[0], rows) as (blocks, _):
            assert list(blocks(fit, range(3), width=widths.__getitem__)) == [0, 1, 2]
            assert borrowed == [(i, 2, base + sizes[i], base + sizes[i]) for i in (2, 1)]
            assert node.snapshot().cpus == 1 and node.snapshot().reserved_bytes == base
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


def test_failed_late_block_stops_refill_while_first_block_is_busy():
    node = NodeBudget(2, 1 << 30, resident_bytes=0)
    failed, extra = Event(), Event()
    started = []

    def fit(i):
        started.append(i)
        if i == 3:
            failed.set()
            raise OSError("late read")
        if i == 0:
            assert failed.wait(2)
            extra.wait(.15)
        else:
            extra.set()

    with _workload(node, 2, node.capacity, 4) as client:
        with local_stage._jobs(client, 0, 32, 32) as (blocks, _):
            with pytest.raises(OSError, match="late read"):
                list(blocks(fit, range(4), width=lambda i: 10+i))
    assert sorted(started) == [0, 3]
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


@pytest.mark.parametrize("failure", ["block", "sample", "growth"])
def test_interrupted_work_keeps_the_grant_until_siblings_finish(failure):
    node = NodeBudget(2, 1 << 30, resident_bytes=0)
    active, done, returned = Event(), Event(), Event()
    growth = failure == "growth"

    def work(i):
        if i == 0:
            assert active.wait(2)
            if growth:
                raise local_stage.local.LargerPanel(33)
            raise InterruptedError("stop local fit")
        # Hold a real borrowed slot over the interruption, with a
        # bounded overlap even if the owner waits correctly.
        active.set()
        returned.wait(.1)
        done.set()
        if growth:
            raise local_stage.local.LargerPanel(48)

    with _workload(node, 2, node.capacity, 4) as client:
        with local_stage._jobs(client, 0, 32, 20) as (blocks, samples):
            error = local_stage.local.LargerPanel if growth else InterruptedError
            with pytest.raises(error, match="48" if growth else "stop local fit"):
                if failure == "sample":
                    samples(work, range(2))
                else:
                    list(blocks(work, range(2), width=lambda i: 10+i))
            finished = done.is_set()
            returned.set()
            assert finished and node.snapshot().cpus == 1
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == 0


def _stamps(folder):
    # Replacement and original can share an mtime on the same filesystem.
    return {p.relative_to(folder): runs._stamp(p) for p in folder.rglob("*") if p.is_file()}


def test_one_included_pilot_all_configured_family_and_explicit_discovery(tmp_path):
    root = tmp_path / "run"
    node = NodeBudget.application(4, "2GiB")
    first = runs.run(SOURCE, output=root, stop_after="discovery", exclude=["chr1"], budget=node)
    assert first["stage"] == "discovery" and first["state"] == "complete"
    assert list(first["discovery"]) == ["chr2"]
    assert first["relatedness"]["pilot_source"] == "discovery"
    with family_stage.families(root, budget=node) as family:
        assert family.contigs == ("chr2", "chr1")
        assert list(family.pilot["blocks"]) == ["chr2"]
        assert family.pilot["rate"] == first["relatedness"]["pilot_outlier"]  # saved scalar
    with local_stage.panels(root, "chr2", budget=node) as local:
        assert len(local.blocks) == 1
        assert local.blocks[0].stop == first["quality"]["chr2"]["kept"]
    before = runs.status(root)
    assert before["discovery"]["chr2"]["tables_current"]
    assert before["discovery"]["chr1"]["state"] == "missing"
    view = api.open_results(root, budget=node)
    assert view.product_identity("discovery", "chr1") is None
    assert view.product_identity("discovery", "chr2") == before["discovery"]["chr2"]["key"]
    prior_ties = _stamps(root / "ties")
    call = subprocess.run([BIN, "discovery", root, "--contigs", "chr1", "--cores", "1",
                           "--memory-limit", "2GiB"], check=True, capture_output=True, timeout=60)
    assert list(json.loads(call.stdout)) == ["chr1"]
    assert runs.status(root)["included"] == ["chr2"]
    assert _stamps(root / "ties") == prior_ties
    for stage in ("evidence", "quality", "discovery"):
        keys = [view.product_identity(stage, c) for c in ("chr1", "chr2")]
        assert all(keys) and keys[0] != keys[1]
    with pytest.raises(ValueError, match="pilot"):
        runs.run(root, exclude=[], budget=node, stop_after="discovery")
    assert runs.status(root)["included"] == ["chr2"]
    assert node.snapshot().cpus == 0


def test_tie_views_share_one_budgeted_snapshot_and_follow_selection(tmp_path, monkeypatch):
    root, target = tmp_path / "run", tmp_path / "reports"
    node = NodeBudget.application(2, "2GiB")
    collect = runs._tie_rows
    snapshots = []

    def checked(*args):
        usage = node.snapshot()
        assert usage.cpus == 1 and usage.active_bytes > 0
        snapshots.append(usage)
        return collect(*args)

    monkeypatch.setattr(runs, "_tie_rows", checked)
    full = runs.run(SOURCE, output=root, stop_after="discovery", budget=node)
    assert len(snapshots) == 1
    direct = root / "ties"
    selected = Path(full["output"]) / "ties"
    assert (direct / "summary.json").read_bytes() == (selected / "summary.json").read_bytes()
    stamps = _stamps(direct)
    runs.run(root, stop_after="quality", budget=node)
    assert _stamps(direct) == stamps

    # A damaged published input must not silently reduce the denominator.
    table = Path(full["discovery"]["chr2"]["output"]) / "blocks.tsv"
    with table.open("a") as f:
        f.write("truncated row\n")
    with pytest.raises(ValueError, match="stale discovery tables"):
        runs.run(root, stop_after="quality", budget=node)
    assert _stamps(direct) == stamps
    runs.run(root, stop_after="discovery", budget=node)

    report = runs.report(root, target, budget=node)
    stages = json.loads((target / "ties/summary.json").read_text())["stages"]
    for fit, stage in (("initial", "discovery"), ("selected", "selection")):
        # These aggregates use the same stored block values in the same order.
        assert stages[stage] == report["discovery_ambiguity"][fit]
    omitted = Path(report["discovery"]["chr2"]["output"])
    (omitted / "notes.txt").write_text("keep this annotation")
    prior = _stamps(omitted)
    narrowed = runs.report(root, target, budget=node, stage="discovery", contigs=["chr1"])
    active = json.loads((target / "output_selection.json").read_text())
    assert list(active["discovery"]) == ["chr1"] and list(active["quality"]) == ["chr2", "chr1"]
    assert _stamps(omitted) == prior
    stages = json.loads((target / "ties/summary.json").read_text())["stages"]
    assert stages["selection"] == narrowed["discovery_ambiguity"]["selected"]
    assert stages["quality"] == json.loads((direct / "summary.json").read_text())["stages"]["quality"]
    with (target / "ties/decisions.tsv").open() as stream:
        rows = list(csv.DictReader(stream, dialect="excel-tab"))
    assert [r["contig"] for r in rows if r["scope"] == "contig" and r["stage"] == "discovery"] == ["chr1"]
    runs.report(root, target, budget=node, stage="discovery")
    assert _stamps(omitted) == prior
    assert node.snapshot().cpus == 0


def test_selective_copy_repair_and_resume_on_one_slot(tmp_path):
    root = tmp_path / "joint"
    node = NodeBudget.application(3, "2GiB")
    first = api.run(SOURCE, output=root, stop_after="discovery", cores=3, memory_limit="2GiB")
    assert list(first["discovery"]) == ["chr2", "chr1"]
    snap = _stamps(root)
    copy = tmp_path / "copy"
    receipt = runs.copy_run(root, copy, contigs=["chr1"], budget=node)
    assert receipt["through"] == "discovery" and receipt["discovery"] == ["chr1"]
    assert receipt["assessed"] == ["chr2", "chr1"] and receipt["relatedness"]
    assert snap == _stamps(root)
    root.rename(tmp_path/"offline")
    before = _stamps(copy / "checkpoints")
    out = tmp_path / "report"
    report = runs.report(copy, out, budget=node)
    assert list(report["discovery"]) == ["chr1"]
    summary = json.loads((Path(report["discovery"]["chr1"]["output"])/"summary.json").read_text())
    # One selected chromosome. The aggregate reads those same saved scores.
    assert report["discovery_ambiguity"] == summary["ambiguity"]
    folder = Path(report["discovery"]["chr1"]["output"])
    expect = (folder/"alleles.tsv").read_bytes()
    (folder/"alleles.tsv").write_text("incomplete")
    intact = _stamps(folder)
    runs.report(copy, out, stage="discovery", contigs=["chr1"], budget=node)
    # Both renders use unchanged stored arrays.
    assert (folder/"alleles.tsv").read_bytes() == expect
    assert {p.name for p, t in _stamps(folder).items() if t != intact[p]} == {"alleles.tsv", "tables.json"}
    assert before == _stamps(copy/"checkpoints")
    restored = runs.run(copy, stop_after="discovery", cores=1, memory_limit="2GiB")
    assert restored["relatedness"]["reused"]
    assert restored["discovery"]["chr1"]["reused"] and not restored["discovery"]["chr2"]["reused"]
    for name in restored["discovery"]:
        assert runs.status(copy)["discovery"][name]["tables_current"]
        same = Path(restored["discovery"][name]["output"])/"alleles.tsv"
        old = tmp_path/"offline"/"discovery"/Path(first["discovery"][name]["output"]).name/"alleles.tsv"
        with same.open() as current, old.open() as original:
            for now, prior in zip(csv.DictReader(current, dialect="excel-tab"),
                                  csv.DictReader(original, dialect="excel-tab"), strict=True):
                # Allow reduction drift far below the scale of a scientific change.
                for field in ("conditional_alt", "calibrated_conditional_alt", "marginal_alt",
                              "calibrated_marginal_alt", "carrier_mass", "orientation_probability"):
                    assert float(now.pop(field)) == pytest.approx(float(prior.pop(field)), rel=1.e-8, abs=1.e-9)
                assert now == prior


@pytest.mark.parametrize("cut", ["append_initial", "append_selected", "finish"])
def test_interrupted_chromosome_and_active_prefix_resume(tmp_path, monkeypatch, cut):
    root = tmp_path / "interrupted"
    mirror = tmp_path / "mirror"
    node = NodeBudget.application(3, "2GiB")
    prior = {"append_initial": (0, 0), "append_selected": (1, 0), "finish": (1, 1)}[cut]

    def interrupt(progress, item):
        # Real file in progress under the writer claim. A second reader
        # must see exactly the prefix preceding this unpublished unit.
        status = runs.status(root)["discovery"]["chr2"]
        assert status["state"] == "partial"
        assert api.open_results(root).product_identity("discovery", "chr2") is None
        assert (status["initial"], status["selected"]) == prior
        runs.copy_run(root, mirror, contigs=["chr2"], budget=node)
        raise InterruptedError("before commit")

    with monkeypatch.context() as patch:
        patch.setattr(local_store._Progress, cut, interrupt)
        with pytest.raises(InterruptedError, match="before commit"):
            runs.run(SOURCE, output=root, stop_after="discovery", budget=node, contigs=["chr2"])
    assert node.snapshot().cpus == 0
    assert runs.status(root)["family_checkpoint"]
    sizes = []
    for folder, slots in ((root, 2), (mirror, 1)):
        status = runs.status(folder)["discovery"]["chr2"]
        sizes.append(status["bytes"])
        assert status["state"] == "partial"
        resumed = runs.run(folder, stop_after="discovery", contigs=["chr2"],
                           cores=slots, memory_limit="2GiB")
        assert resumed["relatedness"]["reused"]
        result = resumed["discovery"]["chr2"]
        assert not result["reused"]
        assert (result["initial_reused"], result["selected_reused"]) == prior
        assert runs.status(folder)["discovery"]["chr2"]["state"] == "complete"
    assert sizes[0] == sizes[1]
    with local_stage.panels(root, "chr2", budget=node) as first:
        with local_stage.panels(mirror, "chr2", budget=node) as second:
            for a, b in zip(first.blocks, second.blocks, strict=True):
                np.testing.assert_array_equal(a.indices, b.indices)
                if a.selected is None:
                    assert b.selected is None
                else:
                    np.testing.assert_array_equal(a.selected.calls, b.selected.calls)
                    # Allow rounding by the blocked likelihood reductions.
                    np.testing.assert_allclose(a.selected.calibrated_alt_probability,
                                               b.selected.calibrated_alt_probability,
                                               rtol=1.e-8, atol=1.e-9)


def test_pilot_interruption_reuses_committed_units_without_changing_axes(tmp_path, monkeypatch):
    root, target = tmp_path/"run", tmp_path/"prefix"
    node = NodeBudget.application(4, "2GiB")
    commit = local_store._Pilot.append
    evaluated = []

    def interrupt(writer, part):
        if writer.scores:
            status = runs.status(root)
            assert not status["family_checkpoint"]
            assert status["relatedness"]["pilot"]["completed"] == 1
            receipt = runs.copy_run(root, target, through="relatedness", contigs=["chr1"], budget=node)
            assert receipt["pilot_blocks"] == 1 and receipt["assessed"] == ["chr2", "chr1"]
            raise InterruptedError("before second pilot block")
        commit(writer, part)

    with monkeypatch.context() as patch:
        patch.setattr(local_store._Pilot, "append", interrupt)
        with pytest.raises(InterruptedError, match="before second pilot"):
            runs.run(SOURCE, output=root, stop_after="relatedness", budget=node)
    assert node.snapshot().cpus == 0
    with pytest.raises(ValueError, match="pilot"):
        runs.run(root, stop_after="relatedness", exclude=["chr1"], budget=node)
    with pytest.raises(ValueError, match="pilot"):
        runs.run(root, stop_after="relatedness", outlier_rate=.02, budget=node)

    def observe(writer, part):
        evaluated.append(len(writer.scores))
        commit(writer, part)

    with monkeypatch.context() as patch:
        patch.setattr(local_store._Pilot, "append", observe)
        second = runs.run(target, stop_after="relatedness", cores=1, memory_limit="2GiB")
    assert evaluated == [1]
    assert runs.status(target)["relatedness"]["pilot"]["state"] == "complete"
    direct = runs.run(SOURCE, output=tmp_path/"uninterrupted", stop_after="relatedness", budget=node)
    # Rates agree to a precision smaller than the grid interpolation error.
    assert second["relatedness"]["pilot_outlier"] == pytest.approx(
        direct["relatedness"]["pilot_outlier"], rel=1.e-8, abs=1.e-9)
    with family_stage.families(target, budget=node) as a:
        with family_stage.families(tmp_path/"uninterrupted", budget=node) as b:
            np.testing.assert_array_equal(a.family_of,b.family_of)
            np.testing.assert_array_equal(a.parents,b.parents)
            assert a.pilot["blocks"] == b.pilot["blocks"]
