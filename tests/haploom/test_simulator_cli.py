"""Recover the published example and evaluate a known dosage change through bin/haploom."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from haploom.genetic_map import load_map
from haploom.observations import read_inference
from haploom.scenario import write_example
from haploom.simulator import VerifiedSimulation, simulate_to_directory
from haploom.variants import read_variants

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "docs/examples/simulator.toml"


def test_simulator_cli_from_interruption_to_bound_scores(tmp_path):
    def cli(*args, error=None):
        run = subprocess.run([ROOT / "bin/haploom", *args], cwd=tmp_path, text=True, capture_output=True, timeout=60)
        if error:
            assert run.returncode == 2 and error in run.stderr and not run.stdout, run.stderr
            return
        assert run.returncode == 0, run.stderr
        return json.loads(run.stdout)

    def pause(contig):
        raise RuntimeError(f"paused after {contig}")

    # Stop via the public callback at a durable boundary, then resume in a new process.
    with pytest.raises(RuntimeError, match="paused after"):
        simulate_to_directory(EXAMPLE, tmp_path / "draw", cpus=1, replicate=7, progress=pause)
    pending = cli("simulation-status", "draw")
    assert pending["state"] == "in_progress" and len(pending["completed"]) == 1
    cores = str(min(2, len(os.sched_getaffinity(0))))
    grant = ("--cores", cores, "--memory-bytes", str(2 << 30))
    done = cli("simulate", EXAMPLE, "--output", "draw", "--replicate", "7", "--resume", "--timeout-s", "60", *grant)
    assert done["state"] == "complete" and done["completed"] == ["x", "y"]
    assert (done["seed"], done["replicate"], done["samples"]) == (400, 7, 80)

    cli("copy-simulation", "draw", "--output", "copy")
    analysis = tmp_path / "analysis.toml"
    analysis.write_text(EXAMPLE.read_text() + '\n[quality]\nsite_filter = "on"\n')
    reuse = ("simulate", analysis, "--reuse", "copy", "--output", "reuse", *grant)
    cli(*reuse, error="replicate")  # The default replicate 0 cannot reuse draw 7.
    cli(*reuse, "--replicate", "7")
    assert read_inference(tmp_path / "reuse")["quality"]["site_filter"] == "on"
    original = VerifiedSimulation(tmp_path / "draw")
    reused = VerifiedSimulation(tmp_path / "reuse")
    for name, digest in original.manifest["files"].items():
        if name != "inference.toml":
            assert reused.manifest["files"][name] == digest

    # A clean example has identical scoring targets. Select one changed dosage from a small second draw.
    small = write_example(tmp_path / "small", contigs=1, sites=128, length_bp=20_000)
    with small.open("a") as stream:
        stream.write("\ninjected_outlier_rate = 0.25\n")
    cli("simulate", small, "--output", "damaged", *grant)
    package = tmp_path / "damaged"
    block, = read_variants(package / "observations.bcf", genetic_map=load_map(None, fallback_cm_per_mb=0))
    truth = VerifiedSimulation(package).truth(block.contig)
    changed = truth["alleles"].sum(axis=2) != truth["injected"].sum(axis=2)
    assert changed.any()
    row, site = np.argwhere(changed)[0]
    prediction = dict(contig=block.contig, samples=[block.samples[row]], positions_bp=[int(block.positions_bp[site])],
                      ad=[[block.ad[row, site].tolist()]], calls=[[truth["alleles"][row, site].tolist()]],
                      genotype_weights=[[[1, 1, 1]]], phased=[[0]], breaks=[[]])
    path = tmp_path / "prediction.json"
    path.write_text(json.dumps(prediction))
    for target, errors in (("biological", 0), ("injected", 1)):
        report = cli("score", path, "--simulation", package, "--target", target)
        assert report["target"] == target and report["scored_injected_cells"] == 1
        assert report["score"]["genotypes"] == 1 and report["score"]["genotype_errors"] == errors
