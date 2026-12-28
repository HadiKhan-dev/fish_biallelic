"""A resumed experiment, its portable blind inputs and its bound private truth."""

import fcntl
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from haploom import simulator
from haploom.experiment import Experiment
from haploom.genetic_map import load_map
from haploom.observations import read_inference, write_observations
from haploom.scenario import read_scenario
from haploom.simulation import Observations
from haploom.simulator import VerifiedSimulation, copy_simulation, simulate_to_directory, simulation_status
from haploom.variants import read_variants

COMMAND = Path(__file__).resolve().parents[2] / "bin/haploom"


def _design(root, seed):
    panel = root / "templates"
    panel.mkdir()
    for name, sites in (("z", 9), ("a", 7)):
        column = np.arange(sites)
        alleles = (np.arange(4)[:, None] >> (column % 2)) & 1
        np.savez(panel / f"{name}.npz", positions=2 + 4 * column, alleles=alleles.astype(np.int8))
    working = root / "inference.map"
    working.write_text("z p 0 2\nz q 25 34\na p 0 2\na q 0 26\na r 1 30\n")
    config = root / "cross.toml"
    config.write_text(f"""
        [input]
        kind = "simulation"
        contigs = ["z", "a"]
        [genetic_map]
        file = {json.dumps(str(working))}
        rate_cm_per_mb = 0
        [simulation]
        seed = {json.dumps(seed)}
        cohorts = [4, 5]
        observe_cohorts = [2]
        generating_rate_cm_per_mb = 4000000
        [simulation.source]
        kind = "file"
        file = {json.dumps(str(panel))}
        [simulation.reads]
        injected_outlier_rate = 0.25
        allele_misread = 0.05
    """)
    return config


def _read(directory):
    public = read_inference(directory)
    mapping = public["genetic_map"]
    assert Path(mapping["file"]).parent == Path(public["input"]["vcf"]).parent == directory
    working = load_map(mapping["file"], fallback_cm_per_mb=mapping["rate_cm_per_mb"])
    return list(read_variants(public["input"]["vcf"], genetic_map=working))


def test_interrupted_draw_preserves_seed_and_only_generates_missing_chromosomes(tmp_path, monkeypatch):
    config = _design(tmp_path, "random")
    target = tmp_path / "result"
    saved = []
    plan_file = simulator._work(target) / "plan.json"

    def check_owner():
        with plan_file.open("r+b") as peer, pytest.raises(BlockingIOError):
            fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def interrupt(name):
        check_owner()
        saved.append(name)
        raise RuntimeError("deliberate interruption after a durable save")

    with pytest.raises(RuntimeError, match="deliberate interruption"):
        simulate_to_directory(config, target, cpus=1, replicate=3, progress=interrupt)
    state = simulation_status(target)
    assert state["state"] == "in_progress" and state["completed"] == saved and len(saved) == 1
    assert isinstance(state["seed"], int)
    assert not (target / "observations.bcf").exists()

    # Both changes are independently disqualifying, even with unchanged
    # filenames and valid marker axes. Restore the exact inputs for resume.
    template = tmp_path / "templates" / f"{saved[0]}.npz"
    for path in (config, template):
        original = path.read_bytes()
        if path == config:
            path.write_bytes(original.replace(b'"random"', str(state["seed"] + 1).encode()))
        else:
            with np.load(template, allow_pickle=False) as source:
                bp, flipped = source["positions"], source["alleles"] ^ 1
            np.savez(template, positions=bp, alleles=flipped)
        with pytest.raises(ValueError):
            simulate_to_directory(config, target, cpus=1, replicate=3, resume=True)
        path.write_bytes(original)
        assert simulation_status(target)["completed"] == saved

    # The initial owner stopped. A second holder blocks a real resume
    # without changing any already published chromosome or seed.
    with plan_file.open("r+b") as peer:
        fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            simulate_to_directory(config, target, cpus=1, replicate=3, resume=True)
    assert simulation_status(target) == state
    retire = simulator._retire

    def check_retirement(workspace, parts):
        assert simulation_status(target)["state"] == "complete"
        check_owner()
        retire(workspace, parts)

    resumed = []
    grant = min(2, len(os.sched_getaffinity(0)))
    with monkeypatch.context() as patch:
        patch.setattr(simulator, "_retire", check_retirement)
        published = simulate_to_directory(config, target, cpus=grant, replicate=3, resume=True, progress=resumed.append)
    assert not plan_file.parent.exists()
    assert published == target
    assert len(resumed) == 1 and set(saved + resumed) == {"z", "a"}
    done = simulation_status(target)
    assert done["state"] == "complete" and done["seed"] == state["seed"]
    assert sorted(done["completed"]) == ["a", "z"]
    # A fresh draw at the recorded seed is independent of publication,
    # scratch layout, ordering of workers and the contents of the sidecar.
    settings = read_scenario(config)
    plan = Experiment(settings["simulation"], contigs=settings["input"]["contigs"],
                      replicate=3, realized_seed=done["seed"])
    verified = VerifiedSimulation(target)
    blocks = _read(target)
    assert [b.contig for b in blocks] == ["z", "a"]
    for b in blocks:
        obs, truth = plan.draw(b.contig)
        assert b.samples == obs.samples
        np.testing.assert_array_equal(b.positions_bp, obs.positions_bp)
        np.testing.assert_array_equal(b.ad, obs.ad)
        data = verified.truth(b.contig)
        np.testing.assert_array_equal(data["alleles"], truth.alleles)
        np.testing.assert_array_equal(data["injected"], truth.reads.injected)
        np.testing.assert_array_equal(data["initial_copy"], truth.lineage.starts)
        np.testing.assert_array_equal(data["parent_rows"], plan.parent_rows)


def test_incomplete_body_is_recomputed_and_prior_checkpoint_is_kept(tmp_path, monkeypatch):
    """An I/O error between the two writes must leave only the first part committed."""
    from haploom import simulator

    config = _design(tmp_path, 23)
    output = tmp_path / "frozen"
    original = simulator.write_part
    written = []

    def stop(path, samples, rid, length, block):
        assert (path.parent / "truth.npz").is_file()
        if rid == 1:
            raise OSError("interrupted observation write")
        return original(path, samples, rid, length, block)

    def probe(name):
        written.append(name)
        with pytest.raises(BlockingIOError):
            simulate_to_directory(config, output, cpus=1, resume=True)

    with monkeypatch.context() as scope:
        scope.setattr(simulator, "write_part", stop)
        with pytest.raises(OSError, match="interrupted observation write"):
            simulate_to_directory(config, output, cpus=1, progress=probe)
    assert written == ["z"] and simulation_status(output)["completed"] == written
    assert not output.exists()

    # Simulate unavailability of a committed payload without discarding it.
    part = tmp_path / ".frozen.simulating/0/ad.bgz"
    parked = tmp_path / "saved.bgz"
    part.rename(parked)
    with pytest.raises(ValueError, match="missing or changed"):
        simulate_to_directory(config, output, cpus=1, resume=True)
    parked.rename(part)
    simulate_to_directory(config, output, cpus=1, resume=True, progress=written.append)
    assert written == ["z", "a"]
    reference = simulate_to_directory(config, tmp_path / "uninterrupted", cpus=1)
    for actual, expected in zip(_read(output), _read(reference), strict=True):
        assert actual.contig == expected.contig
        np.testing.assert_array_equal(actual.ad, expected.ad)
        np.testing.assert_array_equal(VerifiedSimulation(output).truth(actual.contig)["alleles"],
                                      VerifiedSimulation(reference).truth(expected.contig)["alleles"])


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    root = tmp_path_factory.mktemp("published")
    return simulate_to_directory(_design(root, 17), root / "original", cpus=1)


def test_copy_binds_selected_marker_and_sample_counts_to_their_own_truth(tmp_path, package):
    copied = tmp_path / "copy"
    copied.mkdir()
    assert copy_simulation(package, copied) == copied
    assert (copied / "truth/manifest.json").is_file()
    verified = VerifiedSimulation(copied)
    z, a = _read(copied)
    # The blind reader uses the working 25 cM rise and plateau, although
    # the generating rate was strictly positive for both chromosomes.
    np.testing.assert_allclose(z.intervals_morgans.sum(), .25, rtol=1e-9, atol=1e-10)
    assert not a.intervals_morgans.any()
    rows, cols = [4, 0, 2], [0, 3, 5, 8]
    selected = Observations("z", tuple(z.samples[i] for i in rows), z.positions_bp[cols], z.ad[rows][:, cols])
    filtered = verified.truth_for(selected)
    np.testing.assert_array_equal(filtered["sample_indices"], rows)
    np.testing.assert_array_equal(filtered["marker_indices"], cols)
    full = verified.truth("z")
    for key in ("alleles", "injected", "replaced"):
        np.testing.assert_array_equal(filtered[key], full[key][rows][:, cols])
    changed = selected.ad.copy()
    changed[-1, 1, 1] += 1
    with pytest.raises(ValueError):
        verified.truth_for(replace(selected, ad=changed))
    with pytest.raises((ValueError, FileExistsError)):
        copy_simulation(package, copied)


@pytest.mark.parametrize("relative", [
    "observations.bcf", "observations.bcf.csi", "inference.toml", "genetic_map.tsv", "truth/contig_000000.npz",
])
def test_reject_mismatched_package_files_before_exposing_truth(tmp_path, package, relative):
    copy = copy_simulation(package, tmp_path / "copy")
    item = copy / relative
    if relative.startswith("observations"):
        # A valid alternative BCF/index pair with a different contig grid.
        other = Observations("other", ("a", "b", "c"), np.array([1]), np.zeros((3, 1, 2), np.int32))
        data, index = write_observations(tmp_path / "other.bcf", other.samples, {"other": 2}, [other])
        payload = (index if relative.endswith(".csi") else data).read_bytes()
    elif relative.startswith("truth/"):
        payload = (copy / "truth/contig_000001.npz").read_bytes()
    else:
        payload = item.read_bytes() + b"\n# different publication\n"
    assert payload != item.read_bytes()
    replacement = tmp_path / "substitute"
    replacement.write_bytes(payload)
    replacement.replace(item)
    with pytest.raises(ValueError):
        VerifiedSimulation(copy)


def test_checkout_example_and_simulate_commands(tmp_path):
    def invoke(*args):
        return subprocess.run([COMMAND, *args], cwd=tmp_path, capture_output=True, text=True, timeout=30)

    example = invoke("example", "example", "--contigs", "1", "--sites", "20", "--length-bp", "2000")
    assert example.returncode == 0, example.stderr
    assert json.loads(example.stdout)
    assert (tmp_path / "example/simulation.toml").is_file()
    args = ("simulate", "example/simulation.toml", "--output", "draw", "--cores", "1")
    run = invoke(*args)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["state"] == "complete"
    assert len(VerifiedSimulation(tmp_path / "draw").truth("x")["positions_bp"]) == 20
    repeated = invoke(*args)
    assert repeated.returncode == 2 and repeated.stderr and "Traceback" not in repeated.stderr
    assert simulation_status(tmp_path / "draw")["state"] == "complete"
