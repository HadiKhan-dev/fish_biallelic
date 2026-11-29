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
