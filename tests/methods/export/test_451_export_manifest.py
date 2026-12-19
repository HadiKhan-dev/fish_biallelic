"""Regression tests for v4.51.0 BugHunt-08 export manifest & replacing-sentinel fixes (BH08-04)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.outputs.export import run as export_run, task as export_writer
from haplotype_reconstruction.outputs.export.records import SCHEMA as EXPORT_SCHEMA, ExportRecord
from haplotype_reconstruction.stages.export import records as export_records, tasks as export_tasks
from haplotype_reconstruction.store.protocol import publish, publish_output
from haplotype_reconstruction.store.store import CheckpointStore


class _InterruptRender(Exception):
    pass


def test_bh08_04_missing_file_rerender_publishes_replacing_sentinel(tmp_path, monkeypatch):
    """BH08-04 part 2: deleting an exported file with unchanged identity still publishes _REPLACING before re-write."""
    root, out = tmp_path / "ckpt", tmp_path / "out"
    (root / "contigs").mkdir(parents=True)
    store = CheckpointStore(root)
    reader = SimpleNamespace(
        synthetic=False,
        manifest={"source": {"reference_vcf": None}},
        analysis=SimpleNamespace(excluded=(), document=dict),
        product_identity=lambda *_a: None,
    )
    state = SimpleNamespace(fail=False, seen_replacing=False)

    def write(_reader, destination, contig, _config, identity, _previous, map_work):
        # During re-render, the stored receipt must already be the _REPLACING sentinel.
        mid = export_tasks._previous(store.contig(contig))
        state.seen_replacing = mid is not None and mid.identity.startswith(export_tasks._REPLACING)
        if state.fail:
            raise _InterruptRender
        (destination / f"{contig}.founders").write_text(identity)
        return ExportRecord(identity=identity, entry={"contig": contig, "files": [f"{contig}.founders"]})

    monkeypatch.setattr(export_tasks, "_open_run", lambda *_a: (reader, store))
    monkeypatch.setattr(export_records, "expected", lambda _r, c, cfg, checked=None: f"{c}-id-1")
    monkeypatch.setattr(export_writer, "write", write)
    monkeypatch.setattr(export_run, "write_founder_identity", lambda *_a, **_kw: None)

    export_tasks.run(str(root), str(out), "c1", False)
    assert not state.seen_replacing  # initial export had no previous receipt

    # Delete the exported file while keeping the exact same expected identity ("c1-id-1").
    (out / "export" / "c1.founders").unlink()
    state.fail = True
    with pytest.raises(_InterruptRender):
        export_tasks.run(str(root), str(out), "c1", False)
    assert state.seen_replacing is True
    # Concurrent write_manifest must refuse to certify while receipt is _REPLACING.
    with pytest.raises(SettingsError, match="c1: export changed"):
        export_tasks.write_manifest(
            str(root),
            str(out),
            ("c1",),
            False,
            parts=(({"contig": "c1", "files": ["c1.founders"]}, ("c1", "founder_refit", ()), "c1-id-1"),),
        )
    assert not (out / "export" / "manifest.json").exists()


def test_bh08_04_write_manifest_rejects_identity_replacement_with_identical_entry(tmp_path, monkeypatch):
    """BH08-04 part 1: write_manifest verifies current.identity == expected_identity under placement_lock even when
    current.entry dict is identical."""
    root, out = tmp_path / "ckpt", tmp_path / "out"
    (out / "export").mkdir(parents=True)
    store = CheckpointStore(root)
    entry = {"contig": "c1", "files": ["c1.founders.vcf.gz", "c1.samples.vcf.gz"]}
    publish_output(
        store.contig("c1"),
        export_records.KEY,
        "id-A",
        {"schema": EXPORT_SCHEMA, "identity": "id-A", "entry": entry},
    )
    publish(store.contig("c1"), "release", "rel-1", {"schema": 1, "identity_flags": []})
    reader = SimpleNamespace(
        synthetic=False,
        manifest={"source": {"reference_vcf": None}},
        analysis=SimpleNamespace(excluded=(), document=dict),
        product_identity=lambda prod, contig=None: "rel-1" if prod == "release" else "contam-1",
    )
    monkeypatch.setattr(export_tasks, "_open_run", lambda *_a: (reader, store))
    monkeypatch.setattr(export_run, "write_founder_identity", lambda *_a, **_kw: None)

    # Default manifest_part keeps 2-tuple backward compatibility; include_identity=True returns 3-tuple.
    p2 = export_tasks.manifest_part(str(root), str(out), "c1", False, identity="id-A", release_identity="rel-1")
    assert len(p2) == 2
    p3 = export_tasks.manifest_part(
        str(root), str(out), "c1", False, identity="id-A", release_identity="rel-1", include_identity=True
    )
    assert len(p3) == 3 and p3[2] == "id-A"

    # Another invocation replaces c1 with id-B while keeping the exact same entry dict!
    publish_output(
        store.contig("c1"),
        export_records.KEY,
        "id-B",
        {"schema": EXPORT_SCHEMA, "identity": "id-B", "entry": entry},
        supersede=True,
    )
    with pytest.raises(SettingsError, match="c1: export changed"):
        export_tasks.write_manifest(str(root), str(out), ("c1",), False, parts=(p3,))
    assert not (out / "export" / "manifest.json").exists()

    # With matching id-B in the 3-tuple part, write_manifest succeeds and writes manifest.json.
    p3_b = export_tasks.manifest_part(
        str(root), str(out), "c1", False, identity="id-B", release_identity="rel-1", include_identity=True
    )
    paths = export_tasks.write_manifest(str(root), str(out), ("c1",), False, parts=(p3_b,))
    assert paths == [out / "export" / "manifest.json"]
    assert json.loads((out / "export" / "manifest.json").read_text())["contigs"] == [entry]
