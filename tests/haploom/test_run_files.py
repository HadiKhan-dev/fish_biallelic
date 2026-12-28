"""A scientist can initialize once, scatter actual observations and resume after a stop."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from haploom.records import observation_reader
from haploom.resources import NodeBudget
from haploom.runs import copy_run, report, run, status
from haploom.simulator import VerifiedSimulation

SCENARIO = Path(__file__).resolve().parents[2] / "docs/examples/simulator.toml"


def _files(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.stat().st_size)
            for p in root.rglob("*") if p.is_file()}


def test_run_recovery_selection_and_verified_copy(tmp_path):
    root, home = tmp_path / "run", tmp_path / "separate"
    seen = []

    def stop(name, sites, done):
        seen.append((name, sites, done))
        if done:
            raise InterruptedError("single chromosome")

    with pytest.raises(InterruptedError):
        run(SCENARIO, output=root, checkpoints=home, lanes=2, cores=1, progress=stop)
    assert seen == [("x", 1000, True)]
    info = status(root)
    assert info["latest"]["state"] == "interrupted"
    assert info["contigs"]["x"]["sites"] == 1000
    assert status(home)["contigs"]["y"]["state"] != "complete"
    # The pending y writer can leave an open file without a committed group.
    # A copy must keep only the durable prefix and allow independent completion.
    snapshot = tmp_path / "interrupted-copy"
    assert copy_run(root, snapshot)["sites"] == {"x": 1000}
    assert run(snapshot, cores=1)["written"] == {"y": 1000}
    ready, = [f for f in home.glob("*.ad") if f.stat().st_size]
    before = ready.stat().st_mtime_ns
    next_run = run(root, cores=2, lanes=1)
    assert next_run["written"] == {"y": 1000}
    assert next_run["state"] == "complete" and ready.stat().st_mtime_ns == before
    assert status(root)["latest"]["state"] == "complete"
    current = _files(Path(next_run["output"]))
    assert run(root, cores=1)["written"] == {}
    assert current == _files(Path(next_run["output"]))
    hidden = run(root, exclude=["x"], cores=1)
    assert hidden["included"] == ["y"] and hidden["output"] != next_run["output"]
    assert run(root, exclude=[], cores=1)["output"] == next_run["output"]
    assert current == _files(Path(next_run["output"]))

    copy = tmp_path / "copy"
    saved = _files(home)
    partial = copy_run(root, copy, contigs=["y"])
    assert partial["sites"] == {"y": 1000}
    assert run(copy, cores=1)["written"] == {"x": 1000}  # Resume the omitted product.
    assert _files(home) == saved
    with VerifiedSimulation(copy / "checkpoints" / "input") as package:
        assert list(package.indices) == ["x", "y"]
        assert package.truth("x")["alleles"].shape == (80, 1000, 2)
    with pytest.raises(ValueError, match="overlap"):
        copy_run(root, home / "inside")
    more = tmp_path / "more"
    copy_run(root, more, through="init")
    assert run(more, cores=1, contigs=["y"])["state"] == "stopped"
    assert run(more, cores=1)["written"] == {"x": 1000}


def test_simultaneous_init_and_settings_mismatch(tmp_path):
    root = tmp_path / "run"
    source = tmp_path / "random.toml"
    source.write_text(SCENARIO.read_text().replace("seed = 400", 'seed = "random"'))
    with ThreadPoolExecutor(2) as team:
        results = list(team.map(lambda _: run(source, output=root, cores=1, stop_after="init"), range(2)))
    assert all(r["stage"] == "init" for r in results)
    home = root / "checkpoints"
    package = home / "input"
    with VerifiedSimulation(package) as record:
        saved = record.manifest["seed"]
    with pytest.raises(ValueError, match="design changed"):
        run(SCENARIO, output=root, cores=1)
    assert VerifiedSimulation(package).manifest["seed"] == saved
    for opt in ({"contigs": ["y", "y"]}, {"exclude": ["y", "x"]}, {"reuse_records": ["evidence"]}):
        with pytest.raises(ValueError):
            run(root, cores=1, **opt)
    assert not list(home.glob("*.ad"))


def test_frozen_input_has_no_truth_dependency(tmp_path):
    root = tmp_path / "native"
    run(SCENARIO, output=root, stop_after="evidence", cores=2)
    src = root / "checkpoints" / "input"
    archive = tmp_path / "public"
    archive.mkdir()
    for name in ("observations.bcf", "observations.bcf.csi", "inference.toml"):
        (archive / name).write_bytes((src / name).read_bytes())
    recovered = tmp_path / "blind"
    result = run(archive, output=recovered, cores=2)
    assert result["state"] == "complete"
    ck = recovered / "checkpoints"
    assert not (ck / "input" / "truth").exists()
    for path in ck.glob("*.ad"):
        with observation_reader(path) as b, observation_reader(root / "checkpoints" / path.name) as a:
            assert a.input_id == b.input_id
            np.testing.assert_array_equal(a.read("ad"), b.read("ad"))
    # Read-only publication from saved inputs does not change the records.
    before = _files(ck)
    target = tmp_path / "reports"
    capacity = NodeBudget(2, 1 << 30, resident_bytes=384 << 20)
    report(recovered, target, budget=capacity)
    assert _files(ck) == before
    assert (target / "contigs.tsv").read_bytes() == (Path(result["output"]) / "contigs.tsv").read_bytes()


def test_reuse_choice_does_not_override_payload_or_analysis(tmp_path):
    root = tmp_path / "study"
    run(SCENARIO, output=root, cores=1, stop_after="evidence")
    path = root / "checkpoints" / "run.json"
    with pytest.warns(UserWarning, match="equivalence"):
        run(root, cores=1, stop_after="evidence", reuse_records=["all"])
    assert set(status(root)["reuse"]) == {"init", "evidence"}
    with pytest.warns(UserWarning, match="equivalence"):
        assert run(root, cores=1, stop_after="evidence")["written"] == {}
    run(root, cores=1, stop_after="init", reuse_records=["none"])
    assert not json.loads(path.read_text())["reuse"]
    (path.parent / "input" / "observations.bcf.csi").write_bytes(b"cut off")
    with pytest.raises(ValueError, match="changed"):
        run(root, cores=1, reuse_records=["all"])
    assert json.loads(path.read_text())["reuse"] == []
