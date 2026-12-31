"""Run-level family copies keep the exact observations that supplied the fit."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from haploom import runs
from haploom.family_stage import families, relatedness
from haploom.resources import NodeBudget
from haploom.simulator import VerifiedSimulation

BASE = Path(__file__).resolve().parents[2]
DOCS = BASE / "docs/examples"
PILOT = .013


def _observed(tmp_path):
    node = NodeBudget.application(2, "2GiB")
    root = tmp_path / "study"
    runs.run(DOCS / "observed.toml", output=root, exclude=["chr1"], budget=node, stop_after="init")
    result = relatedness(root, budget=node, outlier=PILOT)
    return root, Path(result["checkpoint"]), node


def test_default_cli_copy_closes_over_configured_chromosomes(tmp_path):
    root, checkpoint, node = _observed(tmp_path)
    target = tmp_path / "copy"
    target.mkdir()
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    command = [BASE / "bin/haploom", "copy", root, "--output", target, "--contigs", "chr2"]
    result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["through"] == "relatedness" and receipt["relatedness"]
    assert receipt["selected"] == ["chr2"] and receipt["dependencies"] == ["chr1"]
    assert receipt["complete"] == receipt["assessed"] == ["chr2", "chr1"]
    assert receipt["sites"] == {"chr2": 2, "chr1": 4} and not receipt["pending"]
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    assert not (target / "logs").exists() and not (target / "results").exists()
    assert not list((target / "checkpoints/quality").glob("*/*.tsv"))
    copied = target / "checkpoints/relatedness/families"
    # A copy transfers the already compressed record verbatim.
    assert copied.read_bytes() == checkpoint.read_bytes()
    stamp = copied.stat().st_mtime_ns
    root.rename(tmp_path / "offline")
    state = runs.status(target)
    assert state["origin"] == receipt and state["included"] == ["chr2"]
    with families(target, budget=node, outlier=PILOT) as fit:
        assert fit.contigs == ("chr2", "chr1")
    with pytest.raises(ValueError, match="pilot"):
        with families(target, budget=node, outlier=.01):
            pytest.fail("wrong pilot accepted")
    again = relatedness(target, budget=NodeBudget.application(1, "2GiB"), outlier=PILOT)
    assert again["reused"] and again["rendered"] and copied.stat().st_mtime_ns == stamp


def test_native_prefix_preserves_truth_and_only_transferred_code(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "generating.tsv").write_text("chromosome position_bp map_cm\n"
                                           "x 1 0\nx 1000000 5\ny 1 0\ny 1000000 6\n")
    source = inputs / "design.toml"
    source.write_text((DOCS / "simulator.toml").read_text().replace(
        "[simulation]", '[simulation]\ngenerating_map = "generating.tsv"'))
    root = tmp_path / "native"
    node = NodeBudget.application(2, "2GiB")
    runs.run(source, output=root, budget=node, stop_after="evidence")
    relatedness(root, outlier=PILOT, budget=node)
    with VerifiedSimulation(root / "checkpoints/input") as original:
        manifest = original.manifest
        truth = original.truth("x")["alleles"]
    inputs.rename(tmp_path / "unavailable")

    with pytest.warns(UserWarning, match="equivalence"):
        runs.run(root, budget=node, reuse_records=["all"], stop_after="init")
        stages = ("init", "evidence", "quality", "relatedness")
        for i, stage in enumerate(stages):
            clone = tmp_path / stage
            receipt = runs.copy_run(root, clone, through=stage, contigs=["y"], budget=node)
            status = runs.status(clone)
            assert set(status["reuse"]) == set(status["code"]) == set(stages[:i+1])
            assert receipt["relatedness"] == (stage == "relatedness")
            assert receipt["assessed"] == (["x", "y"] if i == 3 else ["y"] if i == 2 else [])
            with VerifiedSimulation(clone / "checkpoints/input") as saved:
                assert saved.manifest == manifest
                np.testing.assert_array_equal(saved.truth("x")["alleles"], truth)

        root.rename(tmp_path / "offline")
        resumed = runs.run(tmp_path / "quality", cores=1)
        assert resumed["written"] == {"x": 1000}
        assert resumed["quality"]["y"]["reused"] and not resumed["quality"]["x"]["reused"]
        assert relatedness(tmp_path / "relatedness", outlier=PILOT, budget=node)["reused"]


def test_copy_checks_family_and_inputs_before_publication(tmp_path):
    root, checkpoint, node = _observed(tmp_path)
    target = tmp_path / "copy"
    home = root / "checkpoints"
    raw, _ = runs._product(home, runs._state(home), "chr1")
    assessment = runs._quality_folder(raw) / "assessment"
    for path in (raw, assessment):
        pending = path.rename(tmp_path / "unavailable")
        with pytest.raises(ValueError, match="observations|assessment"):
            runs.copy_run(root, target, contigs=["chr2"], budget=node)
        assert not target.exists()
        pending.rename(path)
    with pytest.raises(MemoryError):
        runs.copy_run(root, target, budget=NodeBudget(1, 5 << 20, resident_bytes=0))
    assert not target.exists()
    checkpoint.write_bytes(checkpoint.read_bytes()[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        runs.copy_run(root, target, budget=node)
    assert not target.exists() and node.snapshot().cpus == 0
    # A damaged later stage cannot prevent an earlier cut for recomputation.
    earlier = runs.copy_run(root, target, through="quality", contigs=["chr2"], budget=node)
    assert earlier["assessed"] == ["chr2"] and not earlier["relatedness"]


def test_family_published_during_transfer_waits_for_next_snapshot(tmp_path, monkeypatch):
    root, checkpoint, node = _observed(tmp_path)
    pending = checkpoint.rename(tmp_path / "ready")
    copy_bytes = runs._copy_bytes

    def publish(path, dest, length, **options):
        if pending.exists():
            pending.rename(checkpoint)
        copy_bytes(path, dest, length, **options)

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_copy_bytes", publish)
        first = runs.copy_run(root, tmp_path / "early", contigs=["chr2"], budget=node)
    assert first["assessed"] == ["chr2"] and not first["relatedness"]
    assert "relatedness" not in runs.status(tmp_path / "early")["code"]
    target = tmp_path / "late"
    rename = Path.rename

    def interrupt(path, dest):
        if dest == target:
            assert (path / "checkpoints/relatedness/families").is_file()
            raise InterruptedError("before copy publication")
        return rename(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(InterruptedError, match="copy publication"):
            runs.copy_run(root, target, contigs=["chr2"], budget=node)
    assert not target.exists() and node.snapshot().cpus == 0
    second = runs.copy_run(root, target, contigs=["chr2"], budget=node)
    assert second["relatedness"] and second["assessed"] == ["chr2", "chr1"]


def test_initializer_and_family_writer_share_one_cpu(tmp_path, monkeypatch):
    root = tmp_path / "source"
    node = NodeBudget.application(1, "2GiB")
    runs.run(DOCS / "observed.toml", output=root, budget=node, stop_after="evidence")
    published, locked = Event(), Event()
    record, exclusive = runs._record_code, runs._exclusive

    def acknowledge(home, stage, code, timeout, writers=None):
        if stage == "relatedness":
            # Queue another initializer as the family writer registers
            # its revision. The initializer takes the run lock before a CPU.
            published.set()
            assert locked.wait(5)
        return record(home, stage, code, timeout, writers)

    @contextmanager
    def trace_lock(folder, timeout, **kw):
        with exclusive(folder, timeout, **kw) as delay:
            if folder == root / "checkpoints" and published.is_set():
                locked.set()
            yield delay

    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as team:
        patch.setattr(runs, "_record_code", acknowledge)
        patch.setattr(runs, "_exclusive", trace_lock)
        fit = team.submit(relatedness, root, budget=node, outlier=PILOT, timeout_s=10)
        assert published.wait(30)
        again = runs.run(root, budget=node, stop_after="init", timeout_s=2)
        assert again["stage"] == "init" and not fit.result(timeout=12)["reused"]
    assert node.snapshot().cpus == 0
    copy = tmp_path / "copy"
    assert runs.copy_run(root, copy, budget=node)["relatedness"]
    assert "relatedness" in runs.status(copy)["code"]
