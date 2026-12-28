"""Read-only regeneration from completed managed quality products."""

import json
from pathlib import Path

import pytest

from haploom import quality_stage, runs
from haploom.invocations import invocation
from haploom.resources import NodeBudget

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

    def observe_lock(folder, timeout):
        if folder == target:
            requests.append(node.snapshot().cpus)
        return exclusive(folder, timeout)

    monkeypatch.setattr(runs, "_exclusive", observe_lock)
    result = quality_stage.render_quality(home, state, ["chr1", "chr2"], target, budget=node)
    assert requests == [0]
    assert list(result["contigs"]) == ["chr2", "chr1"]
    assert Path(result["flagged_libraries"]).read_bytes() == flags
    for name, row in result["contigs"].items():
        folder = Path(row["output"])
        assert folder.parent == target and row["reused"] and row["rendered"]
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
