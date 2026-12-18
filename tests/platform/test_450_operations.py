"""Export manifests, abrupt failure records, reserved scratch and report receipts."""

import errno
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.core.errors import ResourceError, SettingsError
from haplotype_reconstruction.engine import memory, records as run_records
from haplotype_reconstruction.engine.graph import RecordKey, TaskKey
from haplotype_reconstruction.interface import report_resume
from haplotype_reconstruction.interface.status import run_status
from haplotype_reconstruction.outputs.export import run as export_run, task as export_writer
from haplotype_reconstruction.outputs.export.records import SCHEMA as EXPORT_SCHEMA, ExportRecord
from haplotype_reconstruction.stages.export import records as export_records, tasks as export_tasks
from haplotype_reconstruction.store import mapped
from haplotype_reconstruction.store.store import CheckpointStore


class Interrupted(Exception):
    pass


@pytest.fixture
def export_case(tmp_path, monkeypatch):
    """Two contigs whose placeholder export depends only on the full_length option."""
    root, out = tmp_path / "ckpt", tmp_path / "out"
    (root / "contigs").mkdir(parents=True)  # upstream records exist before any export
    store = CheckpointStore(root)
    reader = SimpleNamespace(
        synthetic=False,
        manifest={"source": {"reference_vcf": None}},
        analysis=SimpleNamespace(excluded=(), document=dict),
        product_identity=lambda *_a: None,
    )
    state = SimpleNamespace(fail=None, writes=[])

    def write(_reader, destination, contig, config, identity, _previous, map_work):
        state.writes.append(contig)
        for product in ("founders", "samples"):
            (destination / f"{contig}.{product}").write_text(identity)
            if state.fail == contig:
                raise Interrupted
        entry = dict(contig=contig, files=[f"{contig}.founders", f"{contig}.samples"])
        return ExportRecord(identity=identity, entry=entry)

    monkeypatch.setattr(export_tasks, "_open_run", lambda *_a: (reader, store))
    monkeypatch.setattr(
        export_records, "expected", lambda _r, contig, config, checked=None: f"{contig}-{config.full_length}"
    )
    monkeypatch.setattr(export_writer, "write", write)
    monkeypatch.setattr(export_run, "write_founder_identity", lambda *_a, **_kw: None)

    def export(full, contigs=("c1", "c2")):
        for contig in contigs:
            export_tasks.run(str(root), str(out), contig, full)

    def gather(full):
        parts = tuple(
            (dict(export_tasks._previous(store.contig(c)).entry), (c, "founder_refit", ())) for c in ("c1", "c2")
        )
        return export_tasks.write_manifest(str(root), str(out), ("c1", "c2"), full, parts=parts)

    return SimpleNamespace(state=state, export=export, gather=gather, store=store, directory=out / "export")


def test_interrupted_replacement_leaves_no_manifest_and_resumes(export_case):
    manifest = export_case.directory / "manifest.json"
    export_case.export(True)
    export_case.gather(True)
    before = manifest.read_bytes()

    # An unchanged export writes nothing and keeps the manifest.
    export_case.state.writes.clear()
    export_case.export(True)
    assert export_case.state.writes == [] and manifest.read_bytes() == before

    # c1 is replaced, then c2 stops between its two files: the old manifest must not describe the mixture.
    export_case.state.fail = "c2"
    with pytest.raises(Interrupted):
        export_case.export(False)
    assert (export_case.directory / "c2.founders").read_text() == "c2-False"
    assert (export_case.directory / "c2.samples").read_text() == "c2-True"
    assert not manifest.exists()
    with pytest.raises(SettingsError, match="c2: export changed"):
        export_case.gather(False)
    assert not manifest.exists()

    # Resuming redoes only the interrupted contig.
    export_case.state.fail = None
    export_case.state.writes.clear()
    export_case.export(False)
    assert export_case.state.writes == ["c2"]
    export_case.gather(False)
    assert json.loads(manifest.read_text())["site_set"].startswith("the sites")


def test_gather_refuses_a_contig_replaced_after_its_part_was_checked(export_case):
    export_case.export(True)
    parts = tuple(
        (dict(export_tasks._previous(export_case.store.contig(c)).entry, sites=1), (c, "founder_refit", ()))
        for c in ("c1", "c2")
    )
    root, out = export_case.store.root, export_case.directory.parent
    with pytest.raises(SettingsError, match="c1: export changed"):
        export_tasks.write_manifest(str(root), str(out), ("c1", "c2"), True, parts=parts)
    assert not (export_case.directory / "manifest.json").exists()


def _recorder(output):
    return run_records.RunRecorder(output, "run", output / "run.log")


def _states(output):
    return {Path(row["record"]): (row["state"], row["error"]) for row in run_status(output)["records"]}


def test_abrupt_failure_is_recorded_while_the_record_lock_is_held(tmp_path, monkeypatch):
    stalled, live = _recorder(tmp_path), _recorder(tmp_path)  # two invocations of one run folder
    assert stalled.path != live.path
    monkeypatch.setattr(run_records, "_ACTIVE", stalled)
    held, done = threading.Event(), threading.Event()

    def hold():
        with stalled.lock:
            held.set()
            done.wait(30)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(30)
        writer = threading.Thread(
            target=run_records.record_abrupt_failure, args=("Memory ledger stalled",), daemon=True
        )
        writer.start()
        writer.join(10)
        assert not writer.is_alive()
    finally:
        done.set()
        holder.join(30)
    assert _states(tmp_path) == {
        stalled.path: ("failed", "Memory ledger stalled"), live.path: ("running", None)
    }
    document = json.loads(stalled.path.read_text())
    assert document["finished_utc"] and document["command"] == "run"
    stalled.publish()  # a periodic publication that was waiting does not restore "running"
    assert _states(tmp_path)[stalled.path][0] == "failed"

    live.pid += 1  # a process that inherited another process's recorder never marks it
    monkeypatch.setattr(run_records, "_ACTIVE", live)
    run_records.record_abrupt_failure("not mine")
    assert _states(tmp_path)[live.path][0] == "running"


def test_watchdog_exit_marks_the_run_failed(tmp_path, monkeypatch):
    recorder = _recorder(tmp_path)
    monkeypatch.setattr(run_records, "_ACTIVE", recorder)

    class Exited(BaseException):
        pass

    def leave(code):
        raise Exited(code)

    monkeypatch.setattr(memory.os, "_exit", leave)
    monkeypatch.setattr(memory.time, "sleep", lambda _s: None)
    # No ledger: the diagnostic dump itself fails, and the run must still be marked.
    dog = SimpleNamespace(governor=SimpleNamespace(), pid=os.getpid(), diagnostic_directory=tmp_path)
    with pytest.raises(Exited):
        memory.LedgerWatchdog._fail(dog, 1800.0, 0.0, [], {})
    state, error = _states(tmp_path)[recorder.path]
    assert state == "failed" and "stalled" in error


def test_scratch_is_reserved_on_the_chosen_filesystem(tmp_path, monkeypatch):
    chosen = tmp_path / "scratch"
    places = []
    real = mapped.tempfile.TemporaryFile
    monkeypatch.setattr(mapped.tempfile, "TemporaryFile", lambda dir: places.append(Path(dir)) or real(dir=dir))
    allocate, release = mapped.scratch_arrays(str(chosen))
    array = allocate((64, 1024), np.float64)
    assert places == [chosen]
    size = os.fstat(mapped._FILES[array.base].fileno())
    assert size.st_blocks * 512 >= array.nbytes  # backed by real blocks, not a sparse file
    array[:] = 3.0
    release(array)
    assert float(array.sum()) == 3.0 * array.size
    assert not list(chosen.iterdir())

    def full(*_a):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(os, "posix_fallocate", full)
    with pytest.raises(ResourceError, match=r"cannot reserve 0\.00 GiB of scratch in .*scratch.*\[execution\] scratch"):
        allocate((64, 1024), np.float64)
    assert not list(chosen.iterdir())


def test_assembly_selection_and_relatedness_tasks_carry_the_run_scratch(tmp_path):
    from haplotype_reconstruction.stages.assembly import tasks as assembly_tasks
    from haplotype_reconstruction.stages.context import StageRun
    from haplotype_reconstruction.stages.selection import tasks as selection_tasks

    context = StageRun(str(tmp_path), str(tmp_path), None, None, {}, 4, scratch="/chosen")
    for module, stage in ((assembly_tasks, "assembly"), (selection_tasks, "selection")):
        assert module.task(TaskKey(stage, "contig", "c1", ""), context).kwargs["scratch"] == "/chosen"


def test_report_receipt_matches_the_single_identity_of_a_resumed_painting():
    key = TaskKey("painting", "contig", "c1")
    roots, same, other = ("haplotype_reconstruction.interface.report_tasks",), "a" * 64, "b" * 64

    def identity(value):
        return report_resume._identity(roots, [], [(key, value)])

    names = ("painting", "painting/summary", "painting/identity")
    live = {RecordKey("c1", name): same for name in names}
    assert identity(live) == identity(same)
    assert identity(live) != identity(other)
    assert identity({**live, RecordKey("c1", names[0]): other}) not in (identity(same), identity(other))
