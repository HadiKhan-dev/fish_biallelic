"""Run controls have the same meaning from TOML and explicit invocation options."""

import json
from pathlib import Path

import pytest

from haploom import api, runs
from haploom.scenario import read_run_config, read_scenario

VCF = Path(__file__).resolve().parents[2] / "docs/examples/observed.vcf"
INPUT = f'[input]\nkind = "vcf"\nvcf = "{VCF}"\ncontigs = ["chr2", "chr1"]\n'


def _started(root):
    latest = runs.status(root)["latest"]
    with (root / "logs" / latest["log"]).open() as log:
        return json.loads(next(log))


def test_isolated_run_honors_toml_stop_and_grant(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "inputs" / "observed.toml"
    config.parent.mkdir()
    config.write_text("version = 4\n" + INPUT + """
        [run]
        output = "work"
        checkpoints = "records"
        stop_after = "evidence"
        exclude_contigs = ["chr1"]

        [execution]
        cores = 2
        memory_limit = "2GiB"
        scratch = "."
        contig_lanes = 1
        progress_minutes = 0
        profile = true
    """)
    result = api.run(config)
    root = tmp_path / "work"
    assert result["directory"] == str(root)
    assert (result["stage"], result["state"]) == ("evidence", "stopped")
    assert result["included"] == ["chr2"] and result["written"] == {"chr2": 2, "chr1": 4}
    status = runs.status(root)
    assert status["checkpoint_root"] == str(tmp_path / "records")
    assert not status["assessed"]
    start = _started(root)
    options = start["options"]
    assert start["grant"]["cpus"] == 2 and options["scratch"] == str(tmp_path)
    assert options["lanes"] == 1 and options["profile"] is True
    assert options["progress_minutes"] == 0  # Stored invocation value.


def test_explicit_options_override_config_and_transient_controls_clear(tmp_path):
    config = tmp_path / "observed.toml"
    config.write_text(INPUT + f"""
        [run]
        output = "{tmp_path / 'unused'}"
        checkpoints = "{tmp_path / 'unused-checkpoints'}"
        stop_after = "quality"
        exclude_contigs = ["chr2"]
        [execution]
        contig_lanes = 2
        profile = true
        progress_minutes = 4
        reuse_records = ["evidence"]
    """)
    root, home = tmp_path / "run", tmp_path / "storage"
    result = runs.run(config, output=root, checkpoints=home, stop_after="init",
                      exclude=[], lanes=1, profile=False, progress_minutes=0,
                      reuse_records=["none"], cores=1)
    assert result["stage"] == "init" and result["included"] == ["chr2", "chr1"]
    assert not (tmp_path / "unused").exists() and not (tmp_path / "unused-checkpoints").exists()
    options = _started(root)["options"]
    assert options["lanes"] == 1 and options["profile"] is False
    assert options["progress_minutes"] == 0  # Explicit zero survives serialization.
    public = read_run_config(home / "input" / "inference.toml")
    assert "execution" not in public
    assert public["run"] == {"exclude_contigs": ["chr2"]}


def test_toml_reuse_choice_applies_on_resume(tmp_path):
    config = tmp_path / "observed.toml"
    root = tmp_path / "work"
    config.write_text(INPUT + f'[run]\noutput = "{root}"\nstop_after = "init"\n')
    assert runs.run(config, cores=1)["state"] == "stopped"
    with config.open("a") as stream:
        stream.write('[execution]\nreuse_records = ["init"]\n')
    with pytest.warns(UserWarning, match="equivalence"):
        runs.run(config, cores=1)
    assert runs.status(root)["reuse"] == ["init"]
    runs.run(config, cores=1, reuse_records=["none"])
    assert not runs.status(root)["reuse"]


def test_scenario_and_import_accept_omission_and_auto(tmp_path):
    config = tmp_path / "controls.toml"
    config.write_text("""[simulation.genome]
        contigs = ["a"]
        [run]
        output = ""
        checkpoints = ""
        exclude_contigs = []
        stop_after = ""
        [execution]
        contig_lanes = "auto"
        scratch = ""
        reuse_records = []
    """)
    settings = read_scenario(config)
    assert settings["run"] == {"exclude_contigs": []}
    assert settings["execution"] == {}


@pytest.mark.parametrize("key, value", [
    ("version", "5"), ("version", "4.0"), ("version", '"4"'),
    ("run.stop_after", '"painting"'), ("run.output", "true"), ("run.checkpoints", "3"),
    ("run.exclude_contigs", '"chr1"'), ("run.stop", '"evidence"'),
    ("execution.contig_lanes", "false"), ("execution.contig_lanes", "0"),
    ("execution.profile", '"false"'), ("execution.progress_minutes", "true"),
    ("execution.progress_minutes", "nan"), ("execution.progress_minutes", "-1"),
    ("execution.scratch", "1"), ("execution.reuse_records", '"all"'),
    ("execution.serial", "true"), ("execution.max_contigs", "2"),
])
def test_invalid_controls_fail_before_setup(tmp_path, key, value):
    config = tmp_path / "bad.toml"
    config.write_text(f"{key} = {value}\n" + INPUT)
    root = tmp_path / "unused"
    with pytest.raises(ValueError, match=key.split(".")[-1]):
        runs.run(config, output=root, cores=1)
    assert not root.exists()


def test_directory_cannot_bypass_control_validation(tmp_path):
    package = tmp_path / "frozen"
    package.mkdir()
    (package / "inference.toml").write_text(
        'execution.contig_lanes = 0\n[input]\nkind = "vcf"\nvcf = "observations.bcf"\ncontigs = ["x"]\n')
    with pytest.raises(ValueError, match="contig_lanes"):
        runs.run(package, output=tmp_path / "run", cores=1)
    assert not (tmp_path / "run").exists()
