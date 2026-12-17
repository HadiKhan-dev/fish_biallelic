"""B-122: direct unit coverage for stages.release.tasks and stages.export.tasks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.assembly import FounderIdentityFlag
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.engine.graph import Expansion, RecordKey, ResourceRequest, ResultRef, TaskKey
from haplotype_reconstruction.outputs.export.records import ExportRecord
from haplotype_reconstruction.outputs.export.records import SCHEMA as EXPORT_SCHEMA
from haplotype_reconstruction.stages.context import StageRun
from haplotype_reconstruction.stages.export import records as export_records
from haplotype_reconstruction.stages.export import tasks as export_tasks
from haplotype_reconstruction.stages.release import records as release_records
from haplotype_reconstruction.stages.release import tasks as release_tasks
from haplotype_reconstruction.store.protocol import publish, publish_output
from haplotype_reconstruction.store.store import CheckpointStore


# ---------------------------------------------------------------------------
# stages.release.tasks
# ---------------------------------------------------------------------------


def _stage_run(root: Path, output: Path, *, cores: int = 8, contigs=("c1", "c2")) -> StageRun:
    resolved = SimpleNamespace(analysis=SimpleNamespace(included=tuple(contigs)))
    return StageRun(root=str(root), output=str(output), resolved=resolved, maps={}, manifest={"contigs": list(contigs)}, cores=cores)


def test_release_task_declares_dependencies_and_downgrades_cores_only_on_matching_release(tmp_path, monkeypatch):
    root = tmp_path / "ckpt"
    out = tmp_path / "out"
    ctx = _stage_run(root, out, cores=6)
    key = TaskKey("release", "contig", "c1")

    # No release record yet -> requests full context.cores and lists all four upstream dependencies.
    t_cold = release_tasks.task(key, ctx)
    assert t_cold.key == key
    assert t_cold.function is release_tasks.run
    assert t_cold.depends_on == (
        TaskKey("assembly", "contig", "c1"),
        TaskKey("painting", "contig", "c1"),
        TaskKey("refit", "contig", "c1"),
        TaskKey("evidence", "contig", "c1"),
    )
    assert t_cold.outputs == (RecordKey("c1", release_records.RELEASE),)
    assert t_cold.resources == ResourceRequest(1, 6)
    assert t_cold.thread_argument == "team"

    # Publish a matching complete release record -> task downgrades to 1 core.
    store = CheckpointStore(root)
    publish(store.contig("c1"), release_records.RELEASE, "rel-id-1", {"schema": 1})
    monkeypatch.setattr(
        release_records,
        "expected",
        lambda _s, _m, product, contig: SimpleNamespace(key=release_records.RELEASE, identity="rel-id-1", schema=1),
    )
    t_warm = release_tasks.task(key, ctx)
    assert t_warm.resources == ResourceRequest(1, 1)

    # Mismatched expected identity -> does NOT downgrade to 1 core.
    monkeypatch.setattr(
        release_records,
        "expected",
        lambda _s, _m, product, contig: SimpleNamespace(key=release_records.RELEASE, identity="rel-id-OTHER", schema=1),
    )
    t_stale = release_tasks.task(key, ctx)
    assert t_stale.resources == ResourceRequest(1, 6)

    # Exception from expected() -> handled gracefully and keeps full cores.
    def _boom(*_a, **_kw):
        raise InputError("missing upstream")

    monkeypatch.setattr(release_records, "expected", _boom)
    assert release_tasks.task(key, ctx).resources == ResourceRequest(1, 6)


def test_release_run_resumes_on_matching_record_and_rejects_bad_schema(tmp_path, monkeypatch):
    root = tmp_path / "ckpt"
    store = CheckpointStore(root)
    publish(store.contig("c1"), release_records.RELEASE, "rel-id-ok", {"schema": 1})

    monkeypatch.setattr(release_tasks, "task_inputs", lambda _r: (SimpleNamespace(manifest={}), store))
    monkeypatch.setattr(
        release_records,
        "expected",
        lambda _s, _m, product, contig: SimpleNamespace(key=release_records.RELEASE, identity="rel-id-ok", schema=1),
    )
    assert release_tasks.run(str(root), "c1", team=4) == "rel-id-ok"

    # Wrong schema raises InputError.
    publish(store.contig("c2"), release_records.RELEASE, "rel-id-bad", {"schema": 99})
    monkeypatch.setattr(
        release_records,
        "expected",
        lambda _s, _m, product, contig: SimpleNamespace(key=release_records.RELEASE, identity="rel-id-bad", schema=1),
    )
    with pytest.raises(InputError, match="schema"):
        release_tasks.run(str(root), "c2", team=2)


def test_release_run_executes_with_reused_assembly_painting_and_minimal_evidence(tmp_path, monkeypatch):
    from haplotype_reconstruction.stages.evidence import records as evidence_records
    from haplotype_reconstruction.stages.release import compute as release_compute

    root = tmp_path / "ckpt"
    store = CheckpointStore(root)

    @dataclass(frozen=True)
    class _FakeReq:
        kind: str
        identity: str = "ev-id"
        assembly: object = None
        painting: object = None

    assembly_obj = SimpleNamespace(prepared=("p0",), components=("comp0",))
    painting_obj = SimpleNamespace(tag="painting")
    refit_obj = SimpleNamespace(tag="refit")
    seen_requests: list[_FakeReq] = []
    receipts: list[tuple[object, str]] = []

    class _FakeReader:
        manifest = {}

        def request(self, _mod, product, contig, **kwargs):
            return _FakeReq(kind=product)

        def require(self, req, contig):
            seen_requests.append(req)
            return painting_obj if req.kind == "painting" else refit_obj

        def require_receipt(self, req, contig):
            receipts.append((req, contig))

    monkeypatch.setattr(release_tasks, "task_inputs", lambda _r: (_FakeReader(), store))
    monkeypatch.setattr(release_tasks, "required_product", lambda _reader, _mod, _prod, _contig: assembly_obj)
    monkeypatch.setattr(
        release_records,
        "expected",
        lambda _s, _m, product, contig: SimpleNamespace(key=release_records.RELEASE, identity="rel-new", schema=1),
    )
    monkeypatch.setattr(
        evidence_records,
        "load_arrays",
        lambda _file, names, expected_identity: {
            "positions": np.array([10, 20], dtype=np.int64),
            "observed": np.ones((2, 2), dtype=bool),
        },
    )
    monkeypatch.setattr(evidence_records, "load_search_alleles_reversed", lambda _file, expected_identity: True)

    captured: dict[str, object] = {}

    def _fake_execute(inputs, file, identity, *, cores):
        captured["inputs"] = inputs()
        captured["identity"] = identity
        captured["cores"] = cores

    monkeypatch.setattr(release_compute, "execute_release", _fake_execute)

    result = release_tasks.run(str(root), "c1", team=3)
    assert result == "rel-new"
    assert len(receipts) == 1 and receipts[0][1] == "c1"
    # Assembly was passed into painting request, and painting into refit request.
    assert seen_requests[0].assembly == (("p0",), ("comp0",))
    assert seen_requests[1].painting is painting_obj
    inputs = captured["inputs"]
    assert inputs.assembly is assembly_obj
    assert inputs.painting is painting_obj
    assert inputs.refit is refit_obj
    assert inputs.evidence.search_alleles_reversed is True
    assert captured["cores"] == 3


# ---------------------------------------------------------------------------
# stages.export.tasks
# ---------------------------------------------------------------------------


def test_export_task_and_manifest_tasks_graph_wiring(tmp_path):
    root = tmp_path / "ckpt"
    out = tmp_path / "out"
    ctx = _stage_run(root, out, cores=4, contigs=("c1", "c2"))
    key = TaskKey("export", "contig", "c1")

    # Cold export task uses run() with full cores.
    t_cold = export_tasks.task(key, ctx, full_length=True)
    assert t_cold.function is export_tasks.run
    assert t_cold.depends_on == (
        TaskKey("sites", "contig", "c1"),
        TaskKey("release", "contig", "c1"),
        TaskKey("phase", "contig", "c1"),
        TaskKey("contamination", "run", "run"),
    )
    assert t_cold.resources == ResourceRequest(1, 4)

    # Warm export record switches to 1-CPU _resume_or_render.
    store = CheckpointStore(root)
    publish_output(
        store.contig("c1"),
        export_records.KEY,
        "exp-id",
        {"schema": EXPORT_SCHEMA, "identity": "exp-id", "entry": {"files": []}},
    )
    t_warm = export_tasks.task(key, ctx, full_length=True)
    assert t_warm.function is export_tasks._resume_or_render
    assert t_warm.resources == ResourceRequest(1, 1)

    # manifest_tasks wires one part per contig plus the final gather.
    tasks = export_tasks.manifest_tasks(ctx, full_length=False)
    assert len(tasks) == 3
    p1, p2, gather = tasks
    assert p1.key == TaskKey("report", "contig", "c1", "export_manifest")
    assert p2.key == TaskKey("report", "contig", "c2", "export_manifest")
    assert gather.key == TaskKey("report", "run", "run", "export_manifest")
    assert gather.depends_on == (p1.key, p2.key)
    assert p1.depends_on == (TaskKey("export", "contig", "c1"), TaskKey("release", "contig", "c1"))
    assert isinstance(gather.args[4][0], ResultRef)


def test_export_resume_or_render_and_run_tombstone_replacement(tmp_path, monkeypatch):
    from haplotype_reconstruction.outputs.export import task as export_writer

    root = tmp_path / "ckpt"
    out = tmp_path / "out"
    dest = out / "export"
    dest.mkdir(parents=True)
    (dest / "c1.vcf.gz").write_bytes(b"ok")
    store = CheckpointStore(root)

    # Existing complete record -> _resume_or_render returns identity directly without expanding.
    publish_output(
        store.contig("c1"),
        export_records.KEY,
        "id-v1",
        {"schema": EXPORT_SCHEMA, "identity": "id-v1", "entry": {"contig": "c1", "files": ["c1.vcf.gz"]}},
    )
    monkeypatch.setattr(export_tasks, "_open_run", lambda _o, _r: (SimpleNamespace(), store))
    monkeypatch.setattr(export_records, "expected", lambda _reader, _c, _cfg, checked=None: "id-v1")

    key = TaskKey("export", "contig", "c1")
    assert export_tasks._resume_or_render(key, str(root), str(out), False, None, 4) == "id-v1"
    assert export_tasks.run(str(root), str(out), "c1", False) == "id-v1"

    # Stale identity -> _resume_or_render expands into run() with full cores.
    monkeypatch.setattr(export_records, "expected", lambda _reader, _c, _cfg, checked=None: "id-v2")
    expanded = export_tasks._resume_or_render(key, str(root), str(out), False, None, 4)
    assert isinstance(expanded, Expansion)
    assert expanded.subtasks == ()
    assert expanded.gather.function is export_tasks.run
    assert expanded.gather.resources == ResourceRequest(1, 4)

    # run() with stale previous publishes replacing:id-v2 before calling write(), then publishes id-v2.
    observed_mid_identity: list[str] = []

    def _fake_write(reader, destination, contig, config, identity, previous, map_work):
        mid = export_tasks._previous(store.contig(contig))
        assert mid is not None
        observed_mid_identity.append(mid.identity)
        (destination / "c1_v2.vcf.gz").write_bytes(b"v2")
        return ExportRecord(identity=identity, entry={"contig": contig, "files": ["c1_v2.vcf.gz"]})

    monkeypatch.setattr(export_writer, "write", _fake_write)
    assert export_tasks.run(str(root), str(out), "c1", False) == "id-v2"
    assert observed_mid_identity == ["replacing:id-v2"]
    final_rec = export_tasks._previous(store.contig("c1"))
    assert final_rec is not None and final_rec.identity == "id-v2"


def test_export_manifest_part_errors_and_write_manifest_round_trip(tmp_path, monkeypatch):
    from haplotype_reconstruction.outputs.export import run as export_run

    root = tmp_path / "ckpt"
    out = tmp_path / "out"
    (out / "export").mkdir(parents=True)
    store = CheckpointStore(root)
    reader = SimpleNamespace(
        synthetic=False,
        manifest={"source": {"reference_vcf": "ref.vcf"}},
        analysis=SimpleNamespace(excluded=(), document=lambda: {}),
        product_identity=lambda prod, contig: "rel-id",
    )
    monkeypatch.setattr(export_tasks, "_open_run", lambda _o, _r: (reader, store))

    # Missing export record -> SettingsError.
    with pytest.raises(SettingsError, match="export record is missing"):
        export_tasks.manifest_part(str(root), str(out), "c1", False, identity="exp-1", release_identity="rel-id")

    # Mismatched identity -> SettingsError.
    publish_output(
        store.contig("c1"),
        export_records.KEY,
        "exp-1",
        {"schema": EXPORT_SCHEMA, "identity": "exp-1", "entry": {"contig": "c1", "files": []}},
    )
    with pytest.raises(SettingsError, match="differs from current"):
        export_tasks.manifest_part(str(root), str(out), "c1", False, identity="exp-OTHER", release_identity="rel-id")

    # Missing release record -> SettingsError.
    with pytest.raises(SettingsError, match="identity flags are missing"):
        export_tasks.manifest_part(str(root), str(out), "c1", False, identity="exp-1", release_identity="rel-id")

    # Valid export + release record with FounderIdentityFlag decodes cleanly.
    flag = FounderIdentityFlag(
        export_component=0,
        founder_row=1,
        source_component=0,
        source_row=1,
        block=2,
        left_position=100,
        right_position=200,
        left_local_row=0,
        right_local_row=1,
        left_partner_component=0,
        left_partners=(0, 1),
        right_partners=(1, 2),
        at_release_break=False,
    )
    publish(store.contig("c1"), "release", "rel-id", {"schema": 1, "identity_flags": [to_payload(flag)]})
    entry, flag_tuple = export_tasks.manifest_part(
        str(root), str(out), "c1", False, identity="exp-1", release_identity="rel-id"
    )
    assert entry == {"contig": "c1", "files": []}
    assert flag_tuple == ("c1", "founder_refit", (flag,))

    # write_manifest publishes identity flags + manifest JSON and returns their paths.
    published_calls: list[dict] = []
    flags_path = out / "export" / "founder_identity.csv"
    monkeypatch.setattr(export_run, "write_founder_identity", lambda *_a, **_kw: flags_path)
    monkeypatch.setattr(export_run, "write_manifest", lambda *a, **kw: published_calls.append(kw))
    paths = export_tasks.write_manifest(str(root), str(out), ("c1",), False, parts=((entry, flag_tuple),))
    assert paths == [flags_path, out / "export" / "manifest.json"]
    assert published_calls[0]["contigs"] == [entry]


def test_export_map_writers_preserves_input_order():
    out = export_tasks.map_writers(lambda x: x * x, [3, 1, 4, 2])
    assert out == [9, 1, 16, 4]
