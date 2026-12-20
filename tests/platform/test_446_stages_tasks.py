"""Release 4.46.0 regression tests for A38-B04 stage task helpers and catalog kernel coverage."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from haplotype_reconstruction.core.errors import InputError, InvariantError, SettingsError
from haplotype_reconstruction.stages import framework as fw
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.stages.catalog import STAGES
from haplotype_reconstruction.stages.context import StageRun
from haplotype_reconstruction.stages.graph import stage_kernel_modules
from haplotype_reconstruction.stages.inputs.protocol import ProductInputs
from haplotype_reconstruction.stages.record_support import dict_reader
from haplotype_reconstruction.store.container import CheckpointMismatch
from haplotype_reconstruction.store.identity import dependency_closure
from haplotype_reconstruction.store.progress import progress_directory
from haplotype_reconstruction.store.protocol import ClaimBusy, claim, is_complete, publish, resume
from haplotype_reconstruction.store.store import CheckpointStore


def _dummy_fn(*args, **kwargs):
    return args, kwargs


def _make_store(tmp_path: Path, name: str = "ckpt") -> CheckpointStore:
    store = CheckpointStore(tmp_path / name)
    store.bind_run_manifest({"schema": 1, "contigs": ["c1", "c2"]})
    return store


def test_read_matching_header_and_require_record(tmp_path: Path):
    file = _make_store(tmp_path).contig("c1")
    assert fw.read_matching_header(file, "item", "id-1", ("val",), schemas=2) is None
    with pytest.raises(InvariantError, match="custom missing"):
        fw.require_record(file, "item", "id-1", error="custom missing")

    publish(file, "item", "id-1", {"schema": 2, "val": 42, "extra": "ignored"})
    hdr = fw.read_matching_header(file, "item", "id-1", ("val",), schemas=2)
    assert hdr == {"schema": 2, "val": 42}
    assert fw.read_matching_header(file, "item", "id-1", schemas=(1, 2)) == {"schema": 2}
    assert fw.require_record(file, "item", "id-1")["extra"] == "ignored"

    with pytest.raises(InputError, match="schema 2"):
        fw.read_matching_header(file, "item", "id-1", schemas=3)
    with pytest.raises(CheckpointMismatch):
        fw.read_matching_header(file, "item", "wrong-id", schemas=2)


def test_record_keys_and_receipt_helpers(tmp_path: Path):
    assert fw.record_keys("c1", ("a", "b")) == (fw.RecordKey("c1", "a"), fw.RecordKey("c1", "b"))
    assert fw.record_keys("run", ()) == ()

    store = _make_store(tmp_path)
    reader = ProductInputs(store.root)
    contig_req = dict_reader("id-c", "prod", schema=1)
    run_req = dict_reader("id-r", "global", schema=1)

    assert fw.receipt_if_present(reader, None, "c1") is None
    assert fw.receipt_if_present(reader, contig_req, "c1") is None
    with pytest.raises(SettingsError, match="required publication is missing"):
        fw.require_receipt(reader, contig_req, "c1")

    publish(store.contig("c1"), "prod", "id-c", {"schema": 1, "n": 1})
    publish(store.run, "global", "id-r", {"schema": 1, "n": 2})

    assert fw.receipt_if_present(reader, contig_req, "c1") == {fw.RecordKey("c1", "prod"): "id-c"}
    assert fw.require_receipt(reader, contig_req, "c1") == {fw.RecordKey("c1", "prod"): "id-c"}
    assert fw.receipt_if_present(reader, run_req, None) == {fw.RecordKey("run", "global"): "id-r"}
    assert fw.require_receipt(reader, run_req, None) == {fw.RecordKey("run", "global"): "id-r"}


def test_contig_cores_respects_matching_record_and_cap(tmp_path: Path):
    store = _make_store(tmp_path)
    ctx = StageRun(root=str(store.root), output=str(tmp_path / "out"), resolved=None, maps=None, manifest=None, cores=16)
    expected_fn = lambda _s, _m: SimpleNamespace(identity="id-1")

    assert fw.contig_cores(ctx, "c1", "prod", ("prod",), expected_fn) == 16
    assert fw.contig_cores(ctx, "c1", "prod", ("prod",), expected_fn, cap=6) == 6

    publish(store.contig("c1"), "prod", "id-1", {"schema": 1})
    assert fw.contig_cores(ctx, "c1", "prod", ("prod",), expected_fn) == 1
    assert fw.contig_cores(ctx, "c1", "prod", ("prod",), expected_fn, cap=6) == 1


def test_claim_or_load_compute_resume_none_and_error_cleanup(tmp_path: Path):
    file = _make_store(tmp_path).contig("c1")
    saved_calls = 0

    def _save_none(_val):
        nonlocal saved_calls
        saved_calls += 1
        publish(file, "unit", "id-u", {"schema": 1, "result": None})

    # Error in compute does not invoke save and releases the claim for the next caller.
    with pytest.raises(ValueError, match="boom"):
        fw.claim_or_load(
            file, "unit", "id-u",
            load=lambda: "unexpected",
            compute=lambda: (_ for _ in ()).throw(ValueError("boom")),
            save=_save_none,
        )
    assert saved_calls == 0
    assert not is_complete(file, {"unit": "id-u"})

    # Legitimate None result is preserved both on compute and on resume.
    assert fw.claim_or_load(file, "unit", "id-u", load=lambda: "bad", compute=lambda: None, save=_save_none) is None
    assert saved_calls == 1
    assert fw.claim_or_load(
        file, "unit", "id-u",
        load=lambda: resume(file, "unit", "id-u").payload["result"],
        compute=lambda: pytest.fail("must not recompute"),
        save=_save_none,
    ) is None


def test_claim_or_load_ownership_race_nonblocking_and_blocking(tmp_path: Path):
    file = _make_store(tmp_path).contig("c1")
    with claim(file, "race", "id-1", blocking=False) as needed:
        assert needed is True
        with pytest.raises(ClaimBusy):
            fw.claim_or_load(
                file, "race", "id-1", load=lambda: "loaded", compute=lambda: "computed", blocking=False
            )

    held = threading.Event()
    release = threading.Event()
    outcome: dict[str, object] = {}

    def _owner() -> None:
        with claim(file, "race_b", "id-2", blocking=True) as needed:
            assert needed is True
            held.set()
            assert release.wait(timeout=10)
            publish(file, "race_b", "id-2", {"schema": 1, "value": "from-owner"})

    def _waiter() -> None:
        assert held.wait(timeout=10)
        outcome["value"] = fw.claim_or_load(
            file, "race_b", "id-2",
            load=lambda: fw.require_record(file, "race_b", "id-2")["value"],
            compute=lambda: "from-waiter",
            blocking=True,
        )

    t_owner = threading.Thread(target=_owner)
    t_waiter = threading.Thread(target=_waiter)
    t_owner.start()
    t_waiter.start()
    assert held.wait(timeout=10)
    release.set()
    t_owner.join(timeout=10)
    t_waiter.join(timeout=10)
    assert not t_owner.is_alive() and not t_waiter.is_alive()
    assert outcome["value"] == "from-owner"


def test_claim_with_progress_preserves_snapshot_on_error_and_clears_after_save(tmp_path: Path):
    file = _make_store(tmp_path).contig("c1")
    prog_dir = Path(progress_directory(file.path))

    def _fail_compute(progress):
        progress.save({"step": {"n": 3}})
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        fw.claim_with_progress(
            file, "blk", "id-b", load=lambda: -1, compute=_fail_compute, save=lambda _v: None
        )
    assert prog_dir.exists() and any(prog_dir.iterdir())

    # Exception in save also preserves the snapshot and releases the claim.
    def _fail_save(_val):
        raise OSError("disk full")

    resumed_step: list[object] = []

    def _ok_compute(progress):
        resumed_step.append(progress.take("step"))
        progress.save({"step": {"n": 4}})
        return 99

    with pytest.raises(OSError, match="disk full"):
        fw.claim_with_progress(file, "blk", "id-b", load=lambda: -1, compute=_ok_compute, save=_fail_save)
    assert resumed_step == [{"n": 3}]
    assert any(prog_dir.iterdir())

    # Succeeding save publishes and clears progress.
    val = fw.claim_with_progress(
        file, "blk", "id-b",
        load=lambda: -1,
        compute=_ok_compute,
        save=lambda v: publish(file, "blk", "id-b", {"schema": 1, "v": v}),
    )
    assert val == 99
    assert resumed_step[-1] == {"n": 4}
    assert not prog_dir.exists() or not any(prog_dir.iterdir())


def test_claim_and_publish_once_and_custom_writer(tmp_path: Path):
    file = _make_store(tmp_path).contig("c1")
    calls = 0

    def _build():
        nonlocal calls
        calls += 1
        return {"schema": 1, "x": 7}

    assert fw.claim_and_publish(file, "p", "id-p", _build) == "id-p"
    assert fw.claim_and_publish(file, "p", "id-p", _build) == "id-p"
    assert calls == 1
    assert fw.require_record(file, "p", "id-p")["x"] == 7

    assert fw.claim_and_publish(
        file, "q", "id-q", lambda: 11, writer=lambda f, k, i, v: publish(f, k, i, {"schema": 1, "v": v * 2})
    ) == "id-q"
    assert fw.require_record(file, "q", "id-q")["v"] == 22


def test_claimed_batch_flushes_defers_busy_and_rolls_back_on_error(tmp_path: Path):
    file = _make_store(tmp_path).contig("c1")
    publish(file, "done", "id-done", {"schema": 1, "v": 0})
    seen: list[tuple[str, bool | None]] = []

    with claim(file, "busy", "id-busy", blocking=False):
        with fw.ClaimedBatch(file, max_pending=2) as batch:
            for key, ident in (("done", "id-done"), ("busy", "id-busy"), ("a", "id-a"), ("b", "id-b"), ("c", "id-c")):
                with batch.acquire(key, ident) as needed:
                    seen.append((key, needed))
                    if needed:
                        prog = fw.unit_progress(file, key, ident)
                        prog.save({"s": {"k": key}})
                        batch.stage(((key, ident, {"schema": 1, "k": key}),), progress=prog)
        with pytest.raises(ClaimBusy):
            batch.raise_if_busy()

    assert seen == [("done", False), ("busy", None), ("a", True), ("b", True), ("c", True)]
    for key, ident in (("a", "id-a"), ("b", "id-b"), ("c", "id-c")):
        assert fw.require_record(file, key, ident)["k"] == key
    assert not is_complete(file, {"busy": "id-busy"})

    # Exception releases held claims without publishing staged items or clearing their progress snapshots.
    prog_dir = Path(progress_directory(file.path))
    with pytest.raises(RuntimeError, match="abort"):
        with fw.ClaimedBatch(file) as batch:
            with batch.acquire("x", "id-x") as needed:
                assert needed is True
                prog = fw.unit_progress(file, "x", "id-x")
                prog.save({"s": {"k": "x"}})
                batch.stage((("x", "id-x", {"schema": 1}),), progress=prog)
            raise RuntimeError("abort")

    assert not is_complete(file, {"x": "id-x"})
    assert prog_dir.exists() and any(prog_dir.iterdir())
    # Claim on "x" was released, so a fresh non-blocking claim succeeds.
    with claim(file, "x", "id-x", blocking=False) as needed:
        assert needed is True


def test_gather_expansion_wires_dependencies_and_metadata():
    t1 = fw.Task(fw.TaskKey("demo", "u", "c1", "0"), _dummy_fn, (1,))
    t2 = fw.Task(fw.TaskKey("demo", "u", "c1", "1"), _dummy_fn, (2,))
    gkey = fw.TaskKey("demo", "gather", "c1")
    req = fw.ResourceRequest(1, 2)
    exp = fw.gather_expansion(
        [t1, t2], gkey, _dummy_fn, args=(fw.ResultRef(t1.key),), kwargs={"flag": True},
        affinity="c1", resources=req, outputs=(fw.RecordKey("c1", "out"),), thread_argument="team",
    )
    assert exp.subtasks == (t1, t2)
    assert exp.gather.key == gkey
    assert exp.gather.depends_on == (t1.key, t2.key)
    assert exp.gather.kwargs == {"flag": True}
    assert exp.gather.affinity == "c1"
    assert exp.gather.resources == req
    assert exp.gather.outputs == (fw.RecordKey("c1", "out"),)
    assert exp.gather.thread_argument == "team"


def test_catalog_covers_wave1_wave2_kernels_and_closures_stay_isolated():
    pkg_root = Path(__file__).resolve().parents[2] / "haplotype_reconstruction"
    science_kernel_mods = {
        "haplotype_reconstruction." + p.relative_to(pkg_root).with_suffix("").as_posix().replace("/", ".")
        for p in (pkg_root / "science").rglob("*.py")
        if "@kernel" in p.read_text(errors="ignore")
    }
    by_stage = {
        name: set(stage_kernel_modules(SimpleNamespace(key=fw.TaskKey(name, "contig", "c1"))))
        for name in STAGES
    }
    covered = set().union(*by_stage.values())
    assert sorted(science_kernel_mods - covered) == []

    for stage_name in ("observation_fits", "discovery", "assembly"):
        assert "shared.viterbi12" in STAGES[stage_name].kernels
        assert "haplotype_reconstruction.science.shared.viterbi12" in by_stage[stage_name]
    assert "haplotype_reconstruction.science.painting.hmm_core" in by_stage["painting"]
    assert "haplotype_reconstruction.science.phase.transitions" in by_stage["phase"]
    assert "haplotype_reconstruction.science.phase.gauge_fb" in by_stage["phase"]
    assert "haplotype_reconstruction.science.assembly.site_viterbi" in by_stage["assembly"]

    fw_cl = dependency_closure(("stages.framework",))
    assert not any(".science." in m for m in fw_cl)
    assert [m for m in fw_cl if ".stages." in m] == ["haplotype_reconstruction.stages.framework"]

    join_cl = dependency_closure(JOIN_CODE_ROOTS)
    assert "haplotype_reconstruction.stages.framework" not in join_cl
    assert sorted(m for m in join_cl if ".stages." in m) == [
        "haplotype_reconstruction.stages.assembly",
        "haplotype_reconstruction.stages.assembly.join_records",
        "haplotype_reconstruction.stages.assembly.join_replay",
    ]
