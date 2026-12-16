"""eng-08: completion predicates, completion markers, resume granularity and unit progress.

Spec (docs/methods/execution.md#eng-08): completion is decided from compatible required products, never from a
marker alone; workflow markers are written last, after the cut has checked its products (a missing marker is
repaired without recomputation); stale markers cannot authorise reuse. Long units keep partial progress
(store.progress.UnitProgress) under the unit's key and derivation identity in ``.<container>.progress/``,
written at most every ``progress_minutes`` of the unit's run (default 5), atomically replacing the previous
snapshot; a unit shorter than that writes nothing; the unit removes it after publishing; progress of other code or
inputs is never read; an unreadable snapshot is discarded with a warning.
"""

import os

import pytest

from haplotype_reconstruction.core.errors import InvariantError, SettingsError
from haplotype_reconstruction.engine.graph import RecordKey, TaskKey
from haplotype_reconstruction.stages.graph import Cut, complete_cut
from haplotype_reconstruction.store.container import CheckpointMismatch
from haplotype_reconstruction.store.progress import PROGRESS_SECONDS, UnitProgress, progress_directory
from haplotype_reconstruction.store.protocol import is_complete, mark_complete, publish
from haplotype_reconstruction.store.store import CheckpointStore

pytestmark = pytest.mark.method_unit("eng-08")

ID_A, ID_B = "a" * 64, "b" * 64


@pytest.fixture
def store(tmp_path):
    store = CheckpointStore(tmp_path / "checkpoints")
    store.bind_layout()
    return store


# -- completion predicates and markers ---------------------------------------------------------------------------


def test_completion_comes_from_records_not_markers(store, tmp_path):
    file = store.contig("c1")
    assert not is_complete(file, {"product": ID_A})
    marker = tmp_path / "markers" / "c1.done"
    marker.parent.mkdir()
    marker.write_text("stale\n")  # a marker with no record certifies nothing
    assert not is_complete(file, {"product": ID_A})
    with pytest.raises(InvariantError):
        mark_complete(file, "step", {"product": ID_A}, marker_path=tmp_path / "markers" / "step")
    assert not (tmp_path / "markers" / "step").exists()
    publish(file, "product", ID_A, {"v": 1})
    assert is_complete(file, {"product": ID_A})
    with pytest.raises(CheckpointMismatch):
        is_complete(file, {"product": ID_B})  # an incompatible record is refused, not counted as missing


def test_marker_is_written_after_records_and_repaired_without_recomputation(store, tmp_path):
    file = store.contig("c1")
    publish(file, "product", ID_A, {"v": 1})
    marker = tmp_path / "markers" / "step"
    mark_complete(file, "step", {"product": ID_A}, marker_path=marker)
    assert marker.exists()
    marker.unlink()  # process death between record and marker
    size = file.size()
    mark_complete(file, "step", {"product": ID_A}, marker_path=marker)
    assert marker.exists() and file.size() == size  # repaired; no product rewritten


def _cut_and_outputs():
    a, b = TaskKey("discovery", "contig", "c1"), TaskKey("discovery", "contig", "c2")
    cut = Cut("reconstruct", (a, b), ())
    outputs = {a: {RecordKey("c1", "product"): ID_A}, b: {RecordKey("c2", "product"): ID_A}}
    return cut, outputs


def test_workflow_marker_waits_for_every_checked_record(store, tmp_path):
    cut, outputs = _cut_and_outputs()
    containers = {"c1": store.contig("c1"), "c2": store.contig("c2")}
    marker = tmp_path / "markers" / "reconstruct"
    publish(containers["c1"], "product", ID_A, {"v": 1})
    assert complete_cut(cut, containers, outputs, marker) is False
    assert not marker.exists()
    publish(containers["c2"], "product", ID_A, {"v": 2})
    assert complete_cut(cut, containers, outputs, marker) is True
    assert marker.exists()
    # A task without declared outputs never completes a cut.
    assert complete_cut(cut, containers, {cut.nodes[0]: outputs[cut.nodes[0]]}, tmp_path / "m2") is False


def test_conflicting_or_mismatched_records_write_no_marker(store, tmp_path):
    cut, outputs = _cut_and_outputs()
    containers = {"c1": store.contig("c1"), "c2": store.contig("c2")}
    publish(containers["c1"], "product", ID_A, {"v": 1})
    publish(containers["c2"], "product", ID_B, {"v": 2})
    marker = tmp_path / "markers" / "reconstruct"
    with pytest.raises(CheckpointMismatch):
        complete_cut(cut, containers, outputs, marker)
    assert not marker.exists()
    conflicting = dict(outputs)
    conflicting[TaskKey("x", "contig", "c1")] = {RecordKey("c1", "product"): ID_B}
    cut2 = Cut("reconstruct", (*cut.nodes, TaskKey("x", "contig", "c1")), ())
    with pytest.raises(SettingsError, match="conflicting completion identities"):
        complete_cut(cut2, containers, conflicting, marker)


# -- unit progress -----------------------------------------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _unit(store, identity=ID_A, *, interval=300.0, clock=None):
    return UnitProgress(store.contig("c1").path, "selection/block/7", identity, interval=interval, clock=clock or Clock())


def test_default_interval_is_five_minutes():
    assert PROGRESS_SECONDS == 300.0


def test_short_units_write_nothing_and_due_units_snapshot(store):
    clock = Clock()
    unit = _unit(store, clock=clock)
    clock.now = 299.0
    assert unit.boundary("round", lambda: {"round": 1}) is False
    assert not os.path.exists(unit.state_path)
    clock.now = 300.0  # equality at the interval is due
    assert unit.boundary("round", lambda: {"round": 2}) is True
    assert os.path.exists(unit.state_path)
    clock.now = 400.0  # the interval restarts at each snapshot
    assert unit.boundary("round", lambda: {"round": 3}) is False
    shard_dir = os.path.dirname(unit.state_path)
    assert os.path.dirname(shard_dir) == progress_directory(store.contig("c1").path)
    assert len(os.path.basename(shard_dir)) == 2
    assert os.path.basename(unit.state_path).startswith(os.path.basename(shard_dir))
    assert os.path.basename(progress_directory(store.contig("c1").path)).startswith(".")


def test_resumed_unit_takes_back_the_latest_snapshot_with_its_frames(store):
    clock = Clock()
    unit = _unit(store, interval=0.0, clock=clock)
    with unit.frame("outer", lambda: {"layer": "outer", "step": 4}):
        unit.boundary("inner", lambda: {"sweep": 1})
        unit.boundary("inner", lambda: {"sweep": 2})  # replaces the previous snapshot
    resumed = _unit(store, interval=0.0)
    assert resumed.resuming()
    assert resumed.take("outer") == {"layer": "outer", "step": 4}
    assert resumed.take("inner") == {"sweep": 2}
    assert resumed.take("inner") is None  # each frame is taken once
    assert resumed.restored == 1


def test_progress_of_other_identity_is_never_read(store):
    unit = _unit(store, interval=0.0)
    unit.boundary("inner", lambda: {"sweep": 1})
    other = _unit(store, identity=ID_B, interval=0.0)
    assert other.take("inner") is None and not other.resuming()


def test_unreadable_snapshot_is_discarded_with_a_warning(store):
    unit = _unit(store, interval=0.0)
    unit.boundary("inner", lambda: {"sweep": 1})
    with open(unit.state_path, "r+b") as handle:
        handle.seek(0)
        handle.write(b"\0" * 32)
    resumed = _unit(store, interval=0.0)
    with pytest.warns(RuntimeWarning, match="unreadable progress"):
        assert resumed.take("inner") is None
    assert not os.path.exists(unit.state_path)


def test_unit_removes_its_progress_after_publishing(store):
    unit = _unit(store, interval=0.0)
    unit.boundary("inner", lambda: {"sweep": 1})
    unit.records().put("fit/1", {"value": 1})
    unit.clear()
    assert not os.path.exists(unit.state_path) and not os.path.exists(unit.records_path)
    assert _unit(store, interval=0.0).take("inner") is None


def test_progress_directory_is_invisible_to_the_store(store):
    unit = _unit(store, interval=0.0)
    unit.boundary("inner", lambda: {"sweep": 1})
    reopened = CheckpointStore(store.root)  # a dot-prefixed sibling under contigs/ is not a contig or a layout
    reopened.check_layout()
    assert reopened.contig_names() == ()
