"""Read-only regeneration from completed managed quality products."""

import json
from pathlib import Path

import pytest

from haploom import quality_stage, resources, runs
from haploom.invocations import invocation
from haploom.resources import NodeBudget, _workload

DOCS = Path(__file__).resolve().parents[2] / "docs/examples"


def _snapshot(root):
    return {p.relative_to(root): runs._stamp(p) for p in root.rglob("*") if p.is_file()}


def _events(note):
    return [row for row in map(json.loads, note.file.read_text().splitlines()) if row["kind"] == "event"]


def test_rebuild_without_variant_files_then_repair_one_sibling(tmp_path, monkeypatch):
    node = NodeBudget.application(2, "2GiB")
    source, root, home = tmp_path / "source", tmp_path / "run", tmp_path / "checkpoints"
    source.mkdir()
    for name in ("observed.toml", "observed.vcf", "cross-map.tsv"):
        (source / name).write_bytes((DOCS / name).read_bytes())
    runs.run(source / "observed.toml", output=root, checkpoints=home, stop_after="evidence", budget=node)
    with invocation(root, "quality", node) as note:
        original = quality_stage.quality(root, budget=node, lanes=1, note=note)
    # One lane exposes the schedule. The four-site chromosome is processed
    # before the two-site one, but the application presents the input order.
    events = _events(note)
    assert [row["contig"] for row in events] == ["chr1", "chr2"]
    assert list(original["contigs"]) == ["chr2", "chr1"]
    expected = {name: {p.name: p.read_bytes() for p in Path(row["output"]).glob("*.tsv")}
                for name, row in original["contigs"].items()}
    flags = Path(original["flagged_libraries"]).read_bytes()

    # Simulate an archive retaining just the settings and product records.
    # Even the old derived tables can be incomplete.
    source.rename(tmp_path / "offline")
    for path in list((home / "input").iterdir()):
        if path.name != "inference.toml":
            path.rename(tmp_path / "offline" / ("saved-" + path.name))
    (Path(original["contigs"]["chr1"]["output"]) / "markers.tsv").write_text("interrupted")
    before = _snapshot(root), _snapshot(home)
    state = runs._state(home)
    target = tmp_path / "elsewhere" / "quality"
    exclusive = runs._exclusive
    requests = []

    def observe_lock(folder, timeout, **kw):
        if folder == target:
            requests.append(node.snapshot().cpus)
        return exclusive(folder, timeout, **kw)

    monkeypatch.setattr(runs, "_exclusive", observe_lock)
    result = quality_stage.render_quality(home, state, ["chr1", "chr2"], target, budget=node)
    assert requests == [0]
    assert list(result["contigs"]) == ["chr2", "chr1"]
    assert Path(result["flagged_libraries"]).read_bytes() == flags
    for name, row in result["contigs"].items():
        folder = Path(row["output"])
        assert folder.parent == target and row["reused"] and row["rendered"]
        assert not row["site_applied"] and row["site_reason"]
        assert row["site_reason"] == original["contigs"][name]["site_reason"]
        assert {p.name: p.read_bytes() for p in folder.glob("*.tsv")} == expected[name]
        assert not (folder / "assessment").exists()

    first = _snapshot(target)
    folder = Path(result["contigs"]["chr1"]["output"])
    identity = events[0]["identity"]
    assert quality_stage._table_state(folder, identity)[-1]
    assert not quality_stage._table_state(folder, events[1]["identity"])[-1]
    damaged = folder / "markers.tsv"
    damaged.write_text("partial")
    _, prior, intact, current = quality_stage._table_state(folder, identity)
    assert not current and prior.keys() - intact == {"markers.tsv"}
    smaller = NodeBudget.application(1, "2GiB")
    again = quality_stage.render_quality(home, state, None, target, budget=smaller)
    assert again["contigs"]["chr1"]["rendered"] and not again["contigs"]["chr2"]["rendered"]
    assert damaged.read_bytes() == expected["chr1"]["markers.tsv"]
    changed = {p for p, stamp in _snapshot(target).items() if stamp != first[p]}
    assert changed == {p.relative_to(target) for p in (damaged, folder / "tables.json")}
    assert (_snapshot(root), _snapshot(home)) == before
    for grant in (node, smaller):
        assert grant.snapshot().cpus == 0 and grant.snapshot().reserved_bytes == grant.resident_bytes


def test_requested_assessments_must_be_available_and_compatible(tmp_path):
    node = NodeBudget.application(2, "2GiB")
    root = tmp_path / "run"
    runs.run(DOCS / "observed.toml", output=root, stop_after="evidence", budget=node)
    with invocation(root, "quality", node) as note:
        first = quality_stage.quality(root, budget=node, contigs=["chr2"], note=note)
        quality_stage.quality(root, budget=node, contigs=["chr2"], note=note)
    events = _events(note)
    assert [(row["contig"], row["state"]) for row in events] == [("chr2", "complete"), ("chr2", "reused")]
    assert events[0]["identity"] == events[1]["identity"]
    assert all(row["wall_seconds"] >= 0 and row["lock_wait_seconds"] >= 0 for row in events)
    home = runs._location(root)
    state = runs._state(home)
    assert state["code"]["quality"] == runs._code(quality_stage._MODULES)
    target = tmp_path / "report"
    before = _snapshot(root)
    with pytest.raises(ValueError, match="missing quality assessment for chr1"):
        quality_stage.render_quality(home, state, None, target, budget=node)
    assert not target.exists()
    subset = quality_stage.render_quality(home, state, ["chr2"], target, budget=node)
    assert list(subset["contigs"]) == ["chr2"]
    assert Path(subset["flagged_libraries"]).read_bytes() == Path(first["flagged_libraries"]).read_bytes()
    with pytest.raises(ValueError, match="checkpoint directory"):
        quality_stage.render_quality(home, state, ["chr2"], home / "quality", budget=node)
    assert _snapshot(root) == before

    # A mismatched complete product must be rejected even on a report cache hit.
    other = quality_stage.quality(root, budget=node, contigs=["chr1"])
    wrong = Path(other["contigs"]["chr1"]["output"]) / "assessment"
    product = Path(first["contigs"]["chr2"]["output"]) / "assessment"
    product.write_bytes(wrong.read_bytes())
    before = _snapshot(root), _snapshot(target)
    with pytest.raises(ValueError, match="assessment identity"):
        quality_stage.render_quality(home, state, ["chr2"], target, budget=node)
    assert (_snapshot(root), _snapshot(target)) == before
    assert node.snapshot().cpus == 0 and node.snapshot().reserved_bytes == node.resident_bytes

def test_calibration_deadline_belongs_to_each_running_fit(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from haploom import quality

    # Four rounds of successful fits outlast one task deadline. Advance
    # the test clock only between jobs. The pool lane has the last reply.
    elapsed = [0.]
    gate = Barrier(2, action=lambda: elapsed.__setitem__(0, elapsed[0]+.25))
    monkeypatch.setattr(resources, "monotonic", lambda: elapsed[0])

    def fit(item):
        gate.wait(timeout=1.)
        if item == 7:
            from time import sleep
            sleep(.04)
        return item*item

    with ThreadPoolExecutor(2) as pool, _workload(None, 2, 1 << 30, .75) as client:
        assert quality._map_bounded(pool, fit, range(8), 2, client) == [n*n for n in range(8)]


def test_quality_supervises_the_only_slot_and_observes_sibling_failures():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from haploom import quality

    done = Event()
    start = Event()

    def run(item):
        if item:
            assert start.wait(1.)
            raise ValueError("later tile")
        start.set()
        done.wait(.15)
        done.set()

    for items, expected, message in (([0], TimeoutError, "quality task"), ([0, 1], ValueError, "later tile")):
        start.clear()
        done.clear()
        with (ThreadPoolExecutor(2) as team, _workload(None, 2, 1 << 30, .05 if len(items) == 1 else 1.) as client):
            with pytest.raises(expected, match=message):
                quality._map_bounded(team, run, items, 2, client)
            assert done.is_set()  # Still inside the caller's lease.


def test_optimizer_helper_stops_before_releasing_its_grant():
    from threading import Event
    from haploom import quality

    started, done = Event(), Event()

    def fit(item, evaluate):
        def score(part):
            if not part:
                assert started.wait(1.)
                raise ValueError("fit failed")
            started.set()
            done.wait(.1)
            done.set()
        evaluate(score, [0, 1])

    with _workload(None, 2, 1 << 30, 1.) as client, client.setup():
        with pytest.raises(ValueError, match="fit failed"):
            quality._solvers(client, None, fit, [0], 1 << 20, 2)
        assert done.is_set() and client.cpus == 1


def test_each_objective_evaluation_renews_only_its_own_fit(monkeypatch):
    from threading import Event
    from haploom import quality
    clock = [0.]
    reply = Event()
    def run(item, tick):
        for _ in range(6):
            clock[0] += .3
            tick()
            assert reply.wait(1.)
            reply.clear()
        return item
    monkeypatch.setattr(resources, "monotonic", lambda: clock[0])
    with _workload(None, 1, 1 << 30, 1.) as client:
        client.pulse = reply.set
        assert quality._map_bounded(None, run, [4], 1, client, report=True) == [4]


def test_solver_progress_cannot_hide_a_silent_fit(monkeypatch):
    from threading import Event
    from haploom import quality

    now = [0.]
    monkeypatch.setattr(resources, "monotonic", lambda: now[0])
    quiet, finished = Event(), Event()

    def fit(i, tick):
        if i:
            assert quiet.wait(1.)
            try:
                for _ in range(6):
                    now[0] += .3
                    tick()
            finally:
                finished.set()
        else:
            quiet.set()
            assert finished.wait(1.)

    with _workload(None, 2, 1 << 30, 1.) as client:
        with pytest.raises(TimeoutError, match="quality task"):
            quality._map_bounded(None, fit, [0, 1], 2, client, report=True)


@pytest.mark.parametrize("mode", ["fit", "family", "close"])
def test_cancellation_drains_cooperative_tasks_and_returns_the_budget(mode, monkeypatch):
    from concurrent.futures import Future
    from threading import Event
    from time import sleep
    from haploom import family_stage, quality

    node = NodeBudget(2, 64 << 20, resident_bytes=0)
    monkeypatch.setattr(resources, "_SHUTDOWN_S", .25)
    started, joined = Event(), Event()
    cancelled = Future()

    def work(i, advance=None):
        if not i:
            assert started.wait(1.)
            if mode == "close":
                return 1
            raise ValueError("original error")

        def part(j):
            started.set()
            sleep(.01)
            return j

        try:
            if advance is None:
                return sum(team.within(part, range(90), scratch=4096))
            for j in range(90):
                part(j)
                advance()
        finally:
            joined.set()

    def execute():
        with _workload(node, 2, node.capacity, 2., cancelled=cancelled) as client:
            if mode == "fit":
                with client.setup(2):
                    quality._map_bounded(None, work, [0, 1], 2, client, report=True)
                return
            with family_stage.family_jobs(client, resident=4096, scratch=8192) as jobs:
                nonlocal team
                team = jobs
                stream = team(work, [0, 1], scratch=4096)
                if mode == "close":
                    assert next(stream) == 1
                    stream.close()
                else:
                    list(stream)

    team = None
    if mode == "close":
        execute()
        assert not cancelled.done()
    else:
        with pytest.raises(ValueError, match="original error"):
            execute()
    assert joined.is_set()
    with _workload(node, 2, node.capacity, 1.) as client, client.setup(2):
        assert client.cpus == 2
