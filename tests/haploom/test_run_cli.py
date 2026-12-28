"""Public recovery commands and isolated API on bounded experimental inputs."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from haploom.api import run

BASE = Path(__file__).resolve().parents[2]
EXAMPLE = BASE / "docs/examples/simulator.toml"
BIN = BASE / "bin/haploom"


def _cli(cwd, *args, code=0):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "NODEQ_", "PYTHONPATH"))}
    result = subprocess.run([BIN, *args], cwd=cwd, env=env, text=True, capture_output=True, timeout=90)
    assert result.returncode == code, result.stderr
    if code:
        assert not result.stdout
        return result.stderr
    return json.loads(result.stdout)


def test_public_init_concurrent_shards_and_gather(tmp_path):
    saved = _cli(tmp_path, "init", EXAMPLE, "--output", "study", "--cores", "2")
    assert saved["stage"] == "init"
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda c: _cli(tmp_path, "evidence", "study", "--cores", "1",
                                              "--contigs", c), ("y", "x")))
    assert [r["written"] for r in results] == [{"y": 1000}, {"x": 1000}]
    resumed = _cli(tmp_path, "run", "study", "--cores", "2", "--memory-limit", "2GiB", "--profile")
    assert resumed["written"] == {} and resumed["state"] == "complete"
    status = _cli(tmp_path, "status", "study", "--json")
    assert list(status["contigs"]) == ["x", "y"] and status["latest"]["state"] == "complete"
    copy = _cli(tmp_path, "copy", "study", "--output", "part", "--contigs", "x")
    assert copy["sites"] == {"x": 1000}
    report = _cli(tmp_path, "report", "part", "--output", "tables", "--cores", "1", "--contigs", "x")
    assert list(report["contigs"]) == ["x"] and report["written"] == 3
    assert (tmp_path / "tables/contigs.tsv").read_text().splitlines()[1].split("\t")[:2] == ["x", "1000"]


def test_isolation_and_exit_status(tmp_path):
    target = tmp_path / "job"
    parent = dict(os.environ)
    answer = run(EXAMPLE, output=target, cores=1, memory_limit="2GiB")
    assert answer["state"] == "complete" and answer["written"] == {"x": 1000, "y": 1000}
    assert run(target, cores=2, exclude=["y"])["included"] == ["x"]
    assert dict(os.environ) == parent
    with pytest.raises(ValueError, match="contigs"):
        run(target, contigs=["x", "x"])
    with pytest.raises(OSError):
        run(tmp_path / "absent.toml", output=tmp_path / "new")
    with pytest.raises(MemoryError):
        run(target, memory_limit="2MiB")
    code = """
from haploom.api import run
import sys
assert 'numpy' not in sys.modules
result = run(sys.argv[1], in_process=True, cores=1, stop_after='evidence')
assert result['written'] == {}
"""
    checked = subprocess.run([sys.executable, "-P", "-c", code, str(target)], text=True,
                             capture_output=True, timeout=60)
    assert checked.returncode == 0, checked.stderr


def test_portable_kernel_requirements_and_resumed_status(tmp_path):
    original = _cli(tmp_path, "prepare", "variants", "--cores", "1")
    manifest = tmp_path / "requirements.json"
    manifest.write_text(json.dumps(original))
    replay = _cli(tmp_path, "prepare", "--manifest", manifest, "--cores", "1")
    assert replay["hits"] == 1 and replay["compiled"] == 0
    assert replay["overloads"][0]["task"] == "variants"
    manifest.write_text(json.dumps(original | {"format": "unknown"}))
    assert "format" in _cli(tmp_path, "prepare", "--manifest", manifest, "--cores", "1", code=2)
