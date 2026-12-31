"""The same standalone experiment settings serve planning and frozen blind inputs."""

from pathlib import Path

import numpy as np
import pytest

from haploom.experiment import Experiment
from haploom.observations import read_inference, write_inference
from haploom.scenario import read_scenario, write_example

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("value", [True, 0, -.1, "0.25", float("nan"), float("inf")])
def test_discovery_target_requires_a_positive_distance(value):
    from haploom.scenario import validate_controls

    with pytest.raises(ValueError, match="discovery.target_cm"):
        validate_controls(dict(discovery=dict(target_cm=value)))


def _plan(settings):
    return Experiment(settings["simulation"], contigs=settings["input"]["contigs"])


def test_standalone_example_matches_checked_in_file_and_plans_the_cross(tmp_path):
    path = write_example(tmp_path)
    assert list(tmp_path.iterdir()) == [path] and path.name == "simulation.toml"
    assert path.read_bytes() == (ROOT / "docs/examples/simulator.toml").read_bytes()
    settings = read_scenario(path)
    assert settings["execution"] == dict(cores=2, memory_limit=2 << 30)
    assert settings["input"] == dict(kind="simulation", contigs=["x", "y"])
    sim = settings["simulation"]
    assert sim["source"]["populations"] == {"ancestral": {"size": 500}}  # Integer-valued design input.
    assert sim["cohorts"] == [20, 30, 30]
    plan = _plan(settings)
    assert plan.seed == 400 and len(plan.founders) == 3 and len(plan.samples) == 80
    assert plan.markers == {"x": 1000, "y": 1000}
    assert plan.lengths == {"x": 1_000_000, "y": 1_000_000}
    assert plan.reads.model.read_length_bp == 150
    # Nominal inputs with tolerance far below one read or a material error shift.
    assert (plan.depth, plan.reads.model.fragment_mean_bp, plan.reads.model.error_rate) == pytest.approx(
        (5., 375., .01), rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("count", [1, 4])
def test_example_dimensions_and_no_clobber(tmp_path, count):
    path = write_example(tmp_path / "trial", seed=0, contigs=count, sites=15, length_bp=30)
    plan = _plan(read_scenario(path))
    assert plan.seed == 0 and len(set(plan.contigs)) == count
    assert tuple(plan.markers.values()) == (15,) * count
    assert tuple(plan.lengths.values()) == (30,) * count
    with pytest.raises(ValueError, match="new or empty"):
        write_example(path.parent, seed=1)
    assert read_scenario(path)["simulation"]["seed"] == 0


@pytest.mark.parametrize("options", [
    {"sites": 0}, {"contigs": True}, {"contigs": 0}, {"seed": -1},
    {"length_bp": 1.5}, {"length_bp": 4, "sites": 5},
])
def test_impossible_example_rejected_before_output(tmp_path, options):
    with pytest.raises(ValueError):
        write_example(tmp_path / "invalid", **options)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name,founders,observed,markers", [
    ("simulation", 6, 280, 10_000),
    ("simulation_backcross", 8, 100, 10_000),
    ("simulation_close_families", 20, 24, 10_000),
    ("simulation_tromau_like", 4, 116, 120_000),
    ("simulation_two_cohorts", 26, 320, 10_000),
    ("cohort_callset", 26, 290, 17_000),
])
def test_repository_synthetic_designs_plan_without_generating_contigs(monkeypatch, name, founders, observed, markers):
    monkeypatch.chdir(ROOT)
    settings = read_scenario(Path("configs") / f"{name}.toml")
    plan = _plan(settings)
    assert len(plan.founders) == founders and len(plan.samples) == observed
    assert set(plan.markers.values()) == {markers}
    if "pedigree" in plan.options:
        assert Path(plan.options["pedigree"]).parent == ROOT / "configs"
    if name == "simulation_tromau_like":
        assert plan.qc == {"site_filter": "on", "sample_filter": "on"}
        # The named preset permits explicit read-model overrides.
        assert plan.reads.model.reference_bias == pytest.approx(.003, rel=1e-9, abs=1e-10)
    if name == "cohort_callset":
        assert plan.reads.model.read_length_bp == 150 and not plan.reads.calls.balance_dispersion
        assert plan.sites["variant_against"] == "reference"


def test_settings_relative_inputs_and_separate_working_map_survive_relocation(tmp_path, monkeypatch):
    root = tmp_path / "design"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    (root / "sites.txt").write_text("2 5 9\n")
    (root / "generated.map").write_text("x a 0 1\nx b 2 10\n")
    (root / "working.map").write_text("x a 0 1\nx b 3 10\n")
    (root / "breaks.tsv").write_text("chrom\tstart\tend\treason\nx\t2\t4\treversed_segment\n")
    path = root / "portable.toml"
    path.write_text("""
        [simulation]
        generating_map = { x = "generated.map" }
        founders = { base = 3 }
        cohorts = [3]
        [simulation.genome]
        contigs = ["x"]
        length_bp = 10
        [simulation.sites]
        positions = "sites.txt"
        [simulation.source]
        kind = "coalescent"
        populations = { base = { size = 40 } }
        [simulation.stocks.base]
        population = "base"
        founders = 3
        size = 3
        generations = 0
        [genetic_map]
        file = "working.map"
        [family_phase]
        protected_intervals = "breaks.tsv"
        [recombination]
        order_breakpoints = "breaks.tsv"
    """)
    settings = read_scenario(path)
    assert settings["simulation"]["generating_map"] == {"x": str(root / "generated.map")}
    assert settings["genetic_map"]["file"] == str(root / "working.map")
    assert settings["family_phase"]["protected_intervals"] == str(root / "breaks.tsv")
    assert settings["recombination"]["order_breakpoints"] == str(root / "breaks.tsv")
    plan = _plan(settings)
    np.testing.assert_array_equal(plan.sites["positions"], [2, 5, 9])
    package = tmp_path / "package"
    package.mkdir()
    write_inference(package, settings, qc=plan.qc)
    frozen = read_inference(package)
    assert Path(frozen["genetic_map"]["file"]).read_bytes() == (root / "working.map").read_bytes()
    assert "simulation" not in frozen


def test_inference_directory_owns_its_inputs_even_from_another_package(tmp_path, monkeypatch):
    from haploom import load_settings

    source = tmp_path/"map.tsv"
    source.write_text("position Rate(cM/Mb) Map(cM)\n1 0 0\n10 0 5\n")
    for name in ("first", "other"):
        directory = tmp_path/name
        directory.mkdir()
        write_inference(directory, {"genetic_map": {"file": {"a": source}},
                                    "family_phase": {"protected_intervals": source}})
        if name == "first":
            (directory/"observations.bcf").touch()
    monkeypatch.chdir(tmp_path/"first")
    other = tmp_path/"other"
    # A missing member stays bound to its package for the input reader
    # to diagnose. A present member cannot be shadowed by another package.
    for present in (False, True):
        if present:
            (other/"observations.bcf").touch()
        settings = load_settings("../other")
        assert settings["input"]["vcf"] == str(other/"observations.bcf")
        assert settings["genetic_map"]["file"] == {"a": str(other/"genetic_map_000000.tsv")}
        assert settings["family_phase"]["protected_intervals"] == str(other/"protected_intervals.tsv")
        assert not {"output", "checkpoints", "stop_after"} & settings["run"].keys()
    # A standalone TOML may intentionally name a working-directory input.
    with pytest.raises(ValueError, match="ambiguous"):
        load_settings(other/"inference.toml")


def test_file_source_absolute_resolution_and_conflicting_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "portable"
    source = root / "templates"
    source.mkdir(parents=True)
    np.savez(source / "x.npz", positions=[2, 3], alleles=np.zeros((4, 2), np.int8))
    path = root / "simulation.toml"
    path.write_text('[input]\ncontigs = ["x"]\n[simulation]\ncohorts = [3]\n[simulation.source]\nfile = "templates"\n')
    settings = read_scenario(path)
    assert settings["simulation"]["source"]["file"] == str(source)
    assert _plan(settings).lengths == {"x": 3}
    (tmp_path / "templates").mkdir()
    with pytest.raises(ValueError, match="ambiguous"):
        read_scenario(path)


def test_explicit_resources_are_converted_to_bytes_and_auto_uses_caller_defaults(tmp_path):
    path = tmp_path / "limits.toml"
    path.write_text('[simulation.genome]\ncontigs = ["x"]\n[execution]\ncores = "auto"\nmemory_limit = "1.5 GiB"\n')
    assert read_scenario(path)["execution"] == {"memory_limit": 3 * (1 << 29)}


@pytest.mark.parametrize("text", [
    '[input]\nkind = "vcf"\n[simulation]\n',
    '[input]\ncontigs = ["x"]\n',
    '[input]\ncontigs = ["x"]\n[simulation.genome]\ncontigs = ["y"]\n',
    '[simulation.genome]\ncontigs = ["x"]\n[execution]\ncores = true\n',
    '[simulation.genome]\ncontigs = ["x"]\n[execution]\nmemory_limit = "0GiB"\n',
])
def test_reject_wrong_input_source_or_disagreeing_contig_order(tmp_path, text):
    path = tmp_path / "invalid.toml"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_scenario(path)
