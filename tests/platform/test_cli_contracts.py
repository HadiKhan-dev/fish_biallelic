"""Command options checked through the CLI before executing the requested work."""

import json

import pytest

from haplotype_reconstruction.core.errors import ResourceError
from haplotype_reconstruction.interface import cli, run
from haplotype_reconstruction.interface.settings.load import load_settings
from haplotype_reconstruction.store import identity


@pytest.fixture(autouse=True)
def restore_installed_source_policy(monkeypatch):
    # A production invocation owns its interpreter. These tests call it in the shared pytest process.
    monkeypatch.setattr(identity, "_SOURCES_FIXED", identity._SOURCES_FIXED)


@pytest.fixture
def workflow_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "workflow.toml"
    path.write_text(
        'version = 4\n[input]\nvcf = "reads.vcf.gz"\ncontigs = ["chr2", "chr1"]\n[run]\noutput = "results"\n'
    )
    return path


@pytest.mark.parametrize(
    ("command", "options", "expected"),
    [
        pytest.param("init", [], {}, marks=pytest.mark.cli_command("init")),
        pytest.param("run", ["--contigs", "chr1"], {"contigs": ("chr1",)}, marks=pytest.mark.cli_command("run")),
        pytest.param("evidence", ["--contig", "chr1"], {"contig": "chr1"}, marks=pytest.mark.cli_command("evidence")),
        pytest.param("relatedness", [], {}, marks=pytest.mark.cli_command("relatedness")),
        pytest.param(
            "reconstruct", ["--contig", "chr2"], {"contig": "chr2"}, marks=pytest.mark.cli_command("reconstruct")
        ),
        pytest.param(
            "calibrate",
            ["--contig", "chr1", "--stage", "divisor", "--fold", "1", "--divisor", "4"],
            {"contig": "chr1", "calibration_stage": "divisor", "calibration_fold": 1, "calibration_divisor": 4.0},
            marks=pytest.mark.cli_command("calibrate"),
        ),
        pytest.param(
            "pedigree",
            ["--contig", "chr2", "--stage", "map-inputs"],
            {"contig": "chr2", "pedigree_stage": "map-inputs"},
            marks=pytest.mark.cli_command("pedigree"),
        ),
        pytest.param("phase", ["--contig", "chr1"], {"contig": "chr1"}, marks=pytest.mark.cli_command("phase")),
        pytest.param("report", [], {}, marks=pytest.mark.cli_command("report")),
    ],
)
def test_workflow_routes_validated_settings_and_scatter_options(
    command,
    options,
    expected,
    workflow_settings,
    monkeypatch,
):
    requests = []
    monkeypatch.setattr(run, "execute", lambda settings, **kw: requests.append((settings, kw)))
    argv = [command, str(workflow_settings), "--cores", "2", "--set", "execution.cores=1", *options]
    assert cli.main(argv) == 0
    ((settings, request),) = requests
    assert settings.execution.cores == 1
    assert settings.input.contigs == ("chr2", "chr1")
    assert settings.input.vcf == workflow_settings.parent / "reads.vcf.gz"
    assert settings.run.output == workflow_settings.parent / "results"
    assert request == dict(
        command=command,
        **(
            {
                "contig": None,
                "contigs": None,
                "calibration_stage": None,
                "pedigree_stage": None,
                "calibration_fold": None,
                "calibration_divisor": None,
                "list_divisor_fits": False,
                "tie_reverse": False,
                "tie_keep": (),
                "tie_census": None,
            }
            | expected
        ),
    )
    assert not settings.run.output.exists()


@pytest.mark.parametrize(
    ("overrides", "excluded"),
    [([], ("chr2",)), (["--set", 'run.exclude_contigs=["chr1"]'], ("chr1",))],
)
def test_run_uses_published_exclusions_unless_the_invocation_supplies_them(
    overrides,
    excluded,
    workflow_settings,
    monkeypatch,
):
    root = workflow_settings.parent / "results"
    root.mkdir()
    recorded = root / "config.toml"
    recorded.write_text(workflow_settings.read_text())
    published = root / "analysis_selection.json"
    published.write_text(json.dumps({"excluded_contigs": ["chr2"]}))
    seen = []
    monkeypatch.setattr(run, "execute", lambda settings, **kw: seen.append(settings.run.exclude_contigs))
    assert cli.main(["run", str(recorded), *overrides]) == 0
    assert seen == [excluded]
    assert json.loads(published.read_text())["excluded_contigs"] == ["chr2"]


@pytest.mark.cli_command("status")
def test_status_returns_read_only_json_for_an_uninitialized_checkpoint_directory(tmp_path, capsys):
    run_root, checkpoint_root = tmp_path / "output", tmp_path / "external-checkpoints"
    run_root.mkdir()
    assert cli.main(["status", str(run_root), "--checkpoints", str(checkpoint_root), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["output"] == str(run_root) and report["checkpoints"] == str(checkpoint_root)
    assert report["contigs"] == {} and report["exit_code"] == 1
    assert len(report["errors"]) == 1 and "no initialized run directory" in report["errors"][0]
    assert not checkpoint_root.exists() and list(run_root.iterdir()) == []


@pytest.mark.cli_command("example")
def test_example_writes_a_portable_settings_file_without_computing_observations(tmp_path, capsys):
    destination = tmp_path / "demo"
    assert (
        cli.main(
            ["example", str(destination), "--seed", "96", "--contigs", "2", "--sites", "20", "--length-bp", "2000"]
        )
        == 0
    )
    config = destination / "simulation.toml"
    assert str(config) in capsys.readouterr().out
    loaded = load_settings(config, cwd=tmp_path)
    assert loaded.input.kind == "simulation" and loaded.input.contigs == ("chr1", "chr2")
    assert loaded.simulation.seed == 96 and loaded.simulation.genome.length_bp == 2000
    assert loaded.simulation.sites.count == 20 and loaded.simulation.source.kind == "coalescent"
    assert {item.name for item in destination.iterdir()} == {"README.txt", "simulation.toml"}


@pytest.mark.cli_command("observations")
def test_observations_rejects_a_real_input_configuration_before_creating_a_destination(workflow_settings, capsys):
    destination = workflow_settings.parent / "observation-package"
    assert cli.main(["observations", str(workflow_settings), "--output", str(destination), "--cores", "1"]) == 3
    assert "writing observations requires a simulation configuration" in capsys.readouterr().err
    assert not destination.exists()


@pytest.mark.cli_command("evaluate")
def test_evaluate_rejects_an_alternate_destination_without_explicit_truth(tmp_path, capsys):
    source, destination = tmp_path / "source", tmp_path / "evaluation"
    assert cli.main(["evaluate", str(source), "--output", str(destination)]) == 2
    assert "haplotypes evaluate: evaluate --output requires --truth" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.cli_command("recombination")
def test_recombination_overrides_the_recorded_breakpoints_before_rerun(workflow_settings, monkeypatch):
    source = workflow_settings.parent / "previous"
    source.mkdir()
    (source / "config.toml").write_text(
        workflow_settings.read_text() + '[recombination]\norder_breakpoints = "old.tsv"\n'
    )
    seen = []

    def rerun(settings, directory):
        seen.append((settings, directory))

    monkeypatch.setattr(run, "rerun_recombination", rerun)
    assert (
        cli.main(
            [
                "recombination",
                str(source),
                "--cores",
                "1",
                "--order-breakpoints",
                "ordinary.tsv",
                "--set",
                'recombination.order_breakpoints="explicit.tsv"',
            ]
        )
        == 0
    )
    ((settings, directory),) = seen
    assert directory == source and settings.execution.cores == 1
    assert settings.recombination.order_breakpoints == source.parent / "explicit.tsv"
    assert settings.input.contigs == ("chr2", "chr1")
    assert {file.name for file in source.iterdir()} == {"config.toml"}


@pytest.mark.cli_command("export")
def test_export_routes_explicit_product_and_format_choices(tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "export"
    received = []

    def extract(args):
        received.append(
            (args.run_directory, args.destination, args.products, args.format, args.full_length, args.contigs)
        )
        return 0

    monkeypatch.setattr(run, "export_command", extract)
    assert (
        cli.main(
            [
                "export",
                str(source),
                str(destination),
                "--products",
                "tracks",
                "samples",
                "--format",
                "bcf",
                "--no-full-length",
                "--contigs",
                "chr2",
                "chr1",
            ]
        )
        == 0
    )
    assert received == [(source, destination, ["tracks", "samples"], "bcf", False, ["chr2", "chr1"])]


@pytest.mark.parametrize(
    ("failure", "code", "message"),
    [
        (ResourceError("fixture exceeds the memory ceiling"), 4, "fixture exceeds the memory ceiling"),
        (KeyboardInterrupt(), 130, "interrupted; recorded state is resumable"),
    ],
)
def test_workflow_reports_interruptions_and_resource_failures_as_stable_exit_codes(
    failure,
    code,
    message,
    workflow_settings,
    monkeypatch,
    capsys,
):
    def execute(*args, **kwargs):
        raise failure

    monkeypatch.setattr(run, "execute", execute)
    assert cli.main(["run", str(workflow_settings)]) == code
    assert message in capsys.readouterr().err


def test_export_rejects_older_publication_before_it_reads_settings_or_writes(tmp_path, capsys):
    source, destination = tmp_path / "source", tmp_path / "export"
    source.mkdir()
    manifest = source / "manifest.json"
    manifest.write_text(json.dumps({"release": "4.3.0"}))
    assert cli.main(["export", str(source), str(destination), "--cores", "1"]) == 2
    detail = capsys.readouterr().err
    assert "written by release 4.3.0" in detail and "use a new output root" in detail
    assert not destination.exists() and list(source.iterdir()) == [manifest]
