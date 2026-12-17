"""Public configuration and read-only status over compact initialized runs."""

from pathlib import Path

import pytest

from haplotype_reconstruction import open_results
from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.engine.records import RunRecorder
from haplotype_reconstruction.interface import api, reuse, run
from haplotype_reconstruction.interface.settings.load import write_settings
from haplotype_reconstruction.interface.status import format_status, run_status
from haplotype_reconstruction.stages.configure import resolve
from haplotype_reconstruction.store import identity
from haplotype_reconstruction.store.protocol import publish
from haplotype_reconstruction.store.store import CheckpointStore


def test_python_settings_precedence_and_run_mode_leave_the_supplied_settings_unchanged(tmp_path, monkeypatch):
    config = tmp_path / "run.toml"
    config.write_text(
        'version = 4\npreset = "generic"\n'
        '[input]\nvcf = "absent.vcf.gz"\ncontigs = ["c2", "c1"]\n'
        '[run]\noutput = "from_toml"\n'
    )
    options = {"execution": {"contig_lanes": 2}, "input": {"source_populations": 1}}
    loaded = api.load_settings(
        config,
        cwd=tmp_path,
        options=options,
        execution={"cores": 1},
        overrides=["execution.contig_lanes=3"],
        **{"input.source_populations": 2},
    )
    assert loaded.preset == "generic" and loaded.input.contigs == ("c2", "c1")
    assert loaded.input.source_populations == 2 and loaded.execution.contig_lanes == 3
    assert options == {"execution": {"contig_lanes": 2}, "input": {"source_populations": 1}}
    seen = []

    def execute(settings, *, command, in_process):
        seen.append((settings, command, in_process))
        return "recorded-only"

    monkeypatch.setattr(run, "execute", execute)
    monkeypatch.chdir(tmp_path)
    assert api.run(loaded, "override-result", cores=1, in_process=True) == "recorded-only"
    ((selected, command, in_process),) = seen
    assert command == "run" and in_process is True
    assert selected.run.output == tmp_path / "override-result"
    assert selected.execution.cores == 1 and loaded.run.output == tmp_path / "from_toml"
    assert not selected.run.output.exists()


def test_python_uses_the_isolated_runtime_by_default_and_validates_the_cpu_budget_first(tmp_path, monkeypatch):
    from haplotype_reconstruction.engine import runtime

    monkeypatch.chdir(tmp_path)
    config = tmp_path / "chosen.toml"
    config.write_text('version = 4\n[input]\nvcf = "input.bcf"\ncontigs = ["c1"]\n')
    requests = []

    def isolate(function, settings, available, *, cores):
        requests.append((function, settings, available, cores))
        return "isolated"

    monkeypatch.setattr(runtime, "isolated", isolate)
    assert api.run(config, "out", cores=1) == "isolated"
    ((entry, selected, available, cores),) = requests
    assert entry is api._run_configured and available == cores == 1
    assert selected.input.vcf == tmp_path / "input.bcf" and selected.run.output == tmp_path / "out"
    with pytest.raises(SettingsError, match="cores"):
        api.run(config, "out", cores=0)
    assert len(requests) == 1 and not selected.run.output.exists()


@pytest.fixture
def initialized_run(tmp_path):
    source = tmp_path / "archived" / "source.bcf"
    store = CheckpointStore(tmp_path / "external-checkpoints")
    output = tmp_path / "results"
    settings = api.load_settings(
        cwd=tmp_path,
        input={"vcf": str(source), "contigs": ["c2", "c1"]},
        run={"output": str(output), "checkpoints": str(store.root)},
    )
    resolved = resolve(settings, sample_ids=("a", "b", "z"))
    manifest = resolved.manifest()
    manifest["source"] = {"kind": "vcf", "reference_vcf": str(source), "input_sample_ids": ["z", "a", "b"]}
    store.bind_run_manifest(manifest)
    write_settings(settings, output / "config.toml")
    return output, settings, store


def test_status_applies_recorded_output_route_preserves_contig_order_and_does_not_open_input(initialized_run):
    root, config, store = initialized_run
    recorder = RunRecorder(root, "init", root / "logs/init.log", checkpoints=store.root)
    recorder.finish(clean_stop=True)
    c3 = store.contig("c3")
    c10 = store.contig("c10")
    for file in (c10, c3):
        file.put_once("metadata/label", {"configured": False})
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    report = run_status(root)
    assert report["errors"] == [] and report["exit_code"] == 0
    assert report["checkpoints"] == str(store.root)
    assert list(report["contigs"]) == ["c2", "c1", "c3", "c10"]
    assert report["records_reused"] == {"stages": [], "uses": 0, "last": []}
    assert report["records"][0]["state"] == "clean_stop"
    assert report["run"]["manifest"]["source"]["reference_vcf"] == str(config.input.vcf)
    assert "c1: not started" in format_status(report)
    assert list(run_status(root, contigs=("c1", "c2"))["contigs"]) == ["c1", "c2"]
    reader = open_results(root, checkpoints=store.root)
    assert reader.contigs == ("c2", "c1") and reader.input_sample_ids == ("z", "a", "b")
    assert reader.evidence_summary("c1") is None and not config.input.vcf.exists()
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_status_refuses_changed_recombination_settings_until_each_contig_has_its_binding(initialized_run):
    root, _, store = initialized_run
    path = root / "config.toml"
    table = root / "breakpoints.tsv"
    table.write_text("chrom\tstart\tend\treason\nc1\t10\t38\treversed_segment\n")
    requested = api.load_settings(path, overrides=[f'recombination.order_breakpoints="{table}"'])
    write_settings(requested, path)
    report = run_status(root)
    assert report["exit_code"] == 2
    assert "changed recombination settings have no stage parameter binding" in report["errors"][0]

    parameters = resolve(requested, sample_ids=("a", "b", "z")).manifest()["parameters"]["recombination"]
    for contig in ("c2", "c1"):
        publish(store.contig(contig), "configuration/recombination", "a" * 64, {"schema": 1, "parameters": parameters})
    report = run_status(root)
    assert report["exit_code"] == 0 and report["errors"] == []
    assert report["run"]["manifest"]["parameters"]["recombination"] != parameters


@pytest.fixture
def installed_fixture(tmp_path, monkeypatch):
    root = tmp_path / "haplotype_reconstruction"
    code = root / "stages/evidence/logic.py"
    code.parent.mkdir(parents=True)
    code.write_text("VALUE = 1\n")
    package_sources = identity.package_sources
    monkeypatch.setattr(identity, "PACKAGE_ROOT", root)
    monkeypatch.setattr(identity, "package_sources", lambda: package_sources(root))
    monkeypatch.setattr(identity, "_PINNED", {})
    monkeypatch.setattr(identity, "_PIN_GENERATION", 0)
    monkeypatch.setattr(identity, "_SOURCES_FIXED", False)
    return code, root


def test_reuse_persists_stage_sources_uses_them_read_only_and_can_be_cleared(installed_fixture, tmp_path, capsys):
    code, root = installed_fixture
    checkpoints = tmp_path / "checkpoints"
    module = "haplotype_reconstruction.stages.evidence.logic"
    original = identity.code_identity(module, package_root=root)
    original_digest = identity.source_digest()
    reuse.record(checkpoints, ("evidence", "calibration_divisor", "unknown-task"), ())
    initial = reuse.state(checkpoints)
    assert initial["stages"] == {"evidence": original_digest, "painting": original_digest}
    archive = checkpoints / reuse.DIRECTORY / f"{original_digest}.zip"
    assert archive.is_file() and initial["history"] == []

    code.write_text("VALUE = 2\n")
    installed = identity.code_identity(module, package_root=root)
    assert original != installed
    names = reuse.requested(("evidence", "evidence"))
    assert reuse.install(checkpoints, names, "run") == {"evidence": original_digest}
    assert identity.code_identity(module, package_root=root) == original
    assert identity.code_dependency_identity((module,), package_root=root, pinned=False).digest == installed
    after = reuse.state(checkpoints)
    assert len(after["history"]) == 1 and after["history"][-1]["command"] == "run"
    ledger = checkpoints / reuse.DIRECTORY / reuse.LEDGER
    before = ledger.read_bytes()
    assert reuse.install(checkpoints, None, "status") == {"evidence": original_digest}
    assert reuse.install(checkpoints, None, "read") == {"evidence": original_digest}
    reuse.worker_install(str(checkpoints), ("evidence",))
    assert ledger.read_bytes() == before and identity.pinned_stages() == ("evidence",)
    assert "records of evidence are accepted" in capsys.readouterr().out

    reuse.record(checkpoints, ("evidence", "relatedness"), ("evidence",))
    assert reuse.state(checkpoints)["stages"]["evidence"] == original_digest
    assert reuse.state(checkpoints)["stages"]["relatedness"] == identity.source_digest()
    assert reuse.install(checkpoints, reuse.requested(("none",)), "run") == {}
    assert identity.pinned_stages() == () and identity.code_identity(module, package_root=root) == installed
    history = reuse.state(checkpoints)["history"]
    assert len(history) == 2 and history[-1]["reused"] == {}


@pytest.mark.parametrize("request_names", [("none", "evidence"), ("missing-stage",)])
def test_reuse_refuses_unknown_or_mixed_names(request_names):
    with pytest.raises(SettingsError, match="name stages"):
        reuse.requested(request_names)


def test_reuse_refuses_unremembered_stage_and_reports_missing_snapshot(installed_fixture, tmp_path):
    checkpoints = tmp_path / "checkpoints"
    assert reuse.install(checkpoints, None, "status") == {} and not checkpoints.exists()
    with pytest.raises(SettingsError, match="remembers no sources"):
        reuse.install(checkpoints, ("evidence",), "run")
    reuse.record(checkpoints, ("evidence",), ())
    digest = reuse.state(checkpoints)["stages"]["evidence"]
    (checkpoints / reuse.DIRECTORY / f"{digest}.zip").rename(tmp_path / "archived.zip")
    with pytest.raises(SettingsError, match="remembered sources of a reused stage are missing"):
        reuse.install(checkpoints, reuse.requested(("all",)), "run")
    assert reuse.state(checkpoints)["history"] == []


def test_open_results_installs_remembered_reuse_state_read_only(initialized_run, installed_fixture):
    root, _, store = initialized_run
    code, pkg_root = installed_fixture
    module = "haplotype_reconstruction.stages.evidence.logic"
    original = identity.code_identity(module, package_root=pkg_root)
    reuse.record(store.root, ("evidence",), ())
    code.write_text("VALUE = 2\n")
    assert identity.code_identity(module, package_root=pkg_root) != original
    reuse.install(store.root, reuse.requested(("evidence",)), "run")
    # Simulate a fresh process opening the run folder via open_results(): pinned stages start empty.
    identity.pin_stage_sources({})
    assert identity.pinned_stages() == ()
    ledger = Path(store.root) / reuse.DIRECTORY / reuse.LEDGER
    before = ledger.read_bytes()

    reader = open_results(root, checkpoints=store.root)
    assert reader.contigs == ("c2", "c1")
    assert identity.pinned_stages() == ("evidence",)
    assert identity.code_identity(module, package_root=pkg_root) == original
    assert ledger.read_bytes() == before



def test_rejected_reuse_request_does_not_change_ledger(initialized_run, installed_fixture, monkeypatch):
    from dataclasses import replace

    from haplotype_reconstruction.core.errors import InputError
    from haplotype_reconstruction.engine import runtime

    _, settings, store = initialized_run
    reuse.record(store.root, ("evidence",), ())
    path = Path(store.root) / reuse.DIRECTORY / reuse.LEDGER
    before = path.read_bytes()
    monkeypatch.setattr(runtime, "configure_worker", lambda cores: None)
    requested = replace(settings, execution=replace(settings.execution, reuse_records=("all",)))
    with pytest.raises((InputError, SettingsError), match="(?i)source|input|vcf|bcf"):
        run.check_run(requested)
    assert path.read_bytes() == before
