"""eng-18: store layout, layout marker, run manifest and work states.

Spec (docs/methods/execution.md#eng-18, store/store.py): the checkpoint layout is bound and validated before any
publication; init owns the run manifest; scatter tasks can append only their contig container, while gather/init
own run-level writes; compatible schemas are required and foreign or earlier layouts are rejected; markers stay
separate from product authority and temporary work storage stays outside the immutable layout.
"""

import pytest

from haplotype_reconstruction.core.errors import InvariantError, SettingsError
from haplotype_reconstruction.store.container import CheckpointFile, CheckpointMismatch
from haplotype_reconstruction.store.store import LAYOUT, LAYOUT_KEY, CheckpointStore

pytestmark = pytest.mark.method_unit("eng-18")


def test_layout_is_bound_first_and_rebinding_is_a_no_op(tmp_path):
    store = CheckpointStore(tmp_path / "ck")
    store.bind_layout()
    assert store.run.keys() == (LAYOUT_KEY,) and store.run.get(LAYOUT_KEY) == LAYOUT
    size = store.run.size()
    store.bind_layout()
    store.check_layout()
    assert store.run.size() == size


def test_records_without_the_marker_are_refused(tmp_path):
    root = tmp_path / "ck"
    CheckpointFile(root / "run.ckpt", kind="run").put("old/product", 1)
    store = CheckpointStore(root)
    with pytest.raises(CheckpointMismatch, match="layout marker absent"):
        store.check_layout()
    with pytest.raises(CheckpointMismatch):
        store.bind_layout()


def test_contig_records_without_a_marked_run_are_refused(tmp_path):
    root = tmp_path / "ck"
    CheckpointFile(root / "contigs" / "c1.ckpt", kind="contig", name="c1").put("evidence", 1)
    with pytest.raises(CheckpointMismatch):
        CheckpointStore(root).check_layout()
    with pytest.raises(CheckpointMismatch):
        CheckpointStore(root).bind_layout()


def test_another_release_marker_is_refused(tmp_path):
    root = tmp_path / "ck"
    CheckpointFile(root / "run.ckpt", kind="run").put(LAYOUT_KEY, {"release": "0.0.1"})
    with pytest.raises(CheckpointMismatch, match="release 0.0.1"):
        CheckpointStore(root).check_layout()
    with pytest.raises(CheckpointMismatch):
        CheckpointStore(root).bind_layout()


@pytest.mark.parametrize("entry", ["pipeline_checkpoints", "stage_outputs"])
def test_directories_of_other_layouts_are_refused(tmp_path, entry):
    root = tmp_path / "ck"
    (root / entry).mkdir(parents=True)
    with pytest.raises(CheckpointMismatch):
        CheckpointStore(root)


def test_foreign_files_are_refused_before_binding(tmp_path):
    root = tmp_path / "ck"
    root.mkdir()
    (root / "results.pkl.b2").write_bytes(b"old")
    with pytest.raises(CheckpointMismatch):
        CheckpointStore(root).bind_layout()
    with pytest.raises(CheckpointMismatch):
        CheckpointStore(root).check_layout()


def test_markers_and_code_directories_are_part_of_the_layout(tmp_path):
    store = CheckpointStore(tmp_path / "ck")
    store.bind_layout()
    for name in ("markers", "code", "contigs"):
        (tmp_path / "ck" / name).mkdir(exist_ok=True)
    (tmp_path / "ck" / "markers" / "reconstruct.c1").write_text("done\n")
    CheckpointStore(tmp_path / "ck").check_layout()  # markers carry no product authority and are not foreign


def test_scatter_tasks_append_only_their_contig(tmp_path):
    store = CheckpointStore(tmp_path / "ck")
    store.bind_layout()
    store.run.put("relatedness", {"families": 2})
    view = store.scatter_view("c1")
    view.contig.put("evidence", {"n": 1})
    assert view.run.get("relatedness") == {"families": 2}  # run-level records stay readable
    with pytest.raises(InvariantError, match="scatter tasks cannot append run.ckpt"):
        view.run.put("intrusion", 1)
    with pytest.raises(InvariantError):
        view.run.put_once("manifest/x", {"a": 1})
    assert store.contig("c1").keys() == ("evidence",)


def test_init_binds_one_run_manifest(tmp_path):
    store = CheckpointStore(tmp_path / "ck")
    store.bind_run_manifest({"contigs": ["c1"], "parameters": {"a": 1}})
    store.bind_run_manifest({"contigs": ["c1"], "parameters": {"a": 1}})  # an equal initialiser is a no-op
    with pytest.raises(SettingsError, match="different configuration"):
        store.bind_run_manifest({"contigs": ["c1"], "parameters": {"a": 2}})
    assert store.run.get("manifest/run") == {"contigs": ["c1"], "parameters": {"a": 1}}


@pytest.mark.parametrize("name", ["", ".", "..", "a/b"])
def test_contig_names_are_path_components(tmp_path, name):
    with pytest.raises(ValueError, match="path-component"):
        CheckpointStore(tmp_path / "ck").contig(name)


def test_control_records_are_not_scientific_publications(tmp_path):
    from haplotype_reconstruction.store.protocol import publish

    store = CheckpointStore(tmp_path / "ck")
    store.bind_layout()
    store.run.put("simulation", {"seed": 4})
    assert store.control("simulation") == {"seed": 4}
    publish(store.run, "relatedness", "a" * 64, {"x": 1})
    with pytest.raises(CheckpointMismatch, match="expected identity"):
        store.control("relatedness")


def test_writer_release_and_compatible_release_range_stay_distinct_from_layout_floor(tmp_path, monkeypatch):
    import json
    import re

    import haplotype_reconstruction
    from haplotype_reconstruction.core.release import CHECKPOINT_LAYOUT, CURRENT_RELEASE, writer_release
    from haplotype_reconstruction.store import releases
    from haplotype_reconstruction.store.releases import (
        _parse_release,
        check_directory_release,
        is_compatible_release,
        require_current_release,
        unsupported_release,
    )

    assert CHECKPOINT_LAYOUT == CURRENT_RELEASE == "4.15"
    assert LAYOUT == {"release": CHECKPOINT_LAYOUT}
    current = writer_release()
    assert current == haplotype_reconstruction.__version__
    escaped = re.escape(current)

    for valid in (current, "4.15", "4.15.0", "4.20", "4.39.0"):
        assert is_compatible_release(valid), valid
        require_current_release({"release": valid}, tmp_path / "manifest.json")

    for invalid in (
        "4.3.0",
        "4.14",
        "4.14.9",
        "4.15a1",
        "4.15.dev0",
        "99.0.0",
        "5.0.0",
        "3.99.0",
        "4.999.0",
        None,
        4.15,
        4,
        True,
        ["4.15"],
        "",
        "4",
        "4.15.0.1",
        "04.15",
        "4.015",
        "4.15.00",
        "4.41.0a01",
        "4.41.0.dev01",
        "4.41.0.post01",
        "4.15\n",
        f"{current}\n",
        "v4.15",
        " 4.15",
        "4..15",
        "4.41.0+",
        "abc",
    ):
        assert not is_compatible_release(invalid), repr(invalid)
        with pytest.raises(CheckpointMismatch, match=rf"re-run with {escaped}"):
            require_current_release({"release": invalid}, tmp_path / "manifest.json")

    error = unsupported_release(tmp_path / "run", "4.14.9")
    assert "release 4.14.9" in str(error) and f"re-run with {current}" in str(error)

    # PEP 440 ordering: dev < a < b < rc < final < final+local < post.
    ordered = [
        "4.41.0.dev0",
        "4.41.0a1",
        "4.41.0b2",
        "4.41.0rc1",
        "4.41.0",
        "4.41.0+g1234",
        "4.41.0.post1",
    ]
    keys = [_parse_release(label) for label in ordered]
    assert all(key is not None for key in keys)
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert _parse_release("4.15a1") < _parse_release("4.15") == _parse_release("4.15.0")

    # Monkeypatched writer_release() scenarios: 4.40.0, PEP 440 dev/rc/post/local, RC -> final upgrade, and major 5.
    cases = [
        (
            "4.40.0",
            ("4.15", "4.15.0", "4.40", "4.40.0", "4.40.0rc1", "4.40.0.dev0"),
            ("4.15a1", "4.40.1", "4.41.0", "4.41.0rc1", "4.40.0.post1", "4.40.0+local", "04.15", "4.40.0\n"),
        ),
        (
            "4.41.0.dev0",
            ("4.15", "4.40.0", "4.41.0.dev0"),
            ("4.41.0.dev1", "4.41.0a1", "4.41.0rc1", "4.41.0", "4.41.0.post1"),
        ),
        (
            "4.41.0rc1",
            ("4.15", "4.40.0", "4.41.0.dev0", "4.41.0a1", "4.41.0b2", "4.41.0rc1"),
            ("4.15a1", "4.41.0rc2", "4.41.0", "4.41.0+g1234", "4.41.0.post1"),
        ),
        (
            "4.41.0",
            ("4.15", "4.40.0", "4.41.0.dev0", "4.41.0a1", "4.41.0b2", "4.41.0rc1", "4.41", "4.41.0"),
            ("4.15a1", "4.41.0+g1234", "4.41.0.post1", "4.41.1"),
        ),
        (
            "4.41.0.post1",
            ("4.15", "4.41.0", "4.41.0+g1234", "4.41.0.post0", "4.41.0.post1"),
            ("4.41.0.post2", "4.41.1"),
        ),
        (
            "4.41.0+local",
            ("4.15", "4.41.0rc1", "4.41.0", "4.41.0+local"),
            ("4.41.0.post1", "4.41.1"),
        ),
        (
            "5.0.0",
            ("5.0.0",),
            ("4.15", "4.40.0", "4.99.0", "5.1.0"),
        ),
        (
            "5.1.0",
            ("5.1.0",),
            ("4.15", "4.40.0", "5.0.0", "5.2.0"),
        ),
    ]
    for simulated_writer, accepted, rejected in cases:
        monkeypatch.setattr(releases, "writer_release", lambda label=simulated_writer: label)
        for label in accepted:
            assert is_compatible_release(label), (simulated_writer, label)
        for label in rejected:
            assert not is_compatible_release(label), (simulated_writer, label)
            with pytest.raises(CheckpointMismatch, match=rf"re-run with {re.escape(simulated_writer)}"):
                require_current_release({"release": label}, tmp_path / "manifest.json")
    monkeypatch.undo()

    # Directory check accepts both layout-floor 4.15 and current writer_release(), and rejects unsupported labels.
    run_dir = tmp_path / "run_compat"
    (run_dir / "run_records").mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps({"release": "4.15"}))
    (run_dir / "run_records" / "a.json").write_text(json.dumps({"schema": "run-record-v5", "release": current}))
    CheckpointStore(run_dir / "checkpoints").bind_layout()
    check_directory_release(run_dir)

    (run_dir / "manifest.json").write_text(json.dumps({"release": "4.14.9"}))
    with pytest.raises(CheckpointMismatch, match=rf"re-run with {escaped}"):
        check_directory_release(run_dir)
