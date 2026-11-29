"""eng-09: configuration loading and validation.

Spec (docs/methods/execution.md#eng-09, interface/settings/load.py): schema defaults < preset < TOML < ordinary CLI
values < explicit `--set` overrides; paths resolve against the invocation directory; unknown keys are rejected;
types and cross-key constraints are validated; only the current TOML format (version = 4) is accepted, with a clear
format message; the current schema defines accepted settings (the resolved configuration round-trips as TOML).
"""

from pathlib import Path

import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.interface.settings.load import load_settings, settings_text
from haplotype_reconstruction.interface.settings.schema import Settings, reference_rows, to_dict
from tests.methods.execution._builders import ROOT, minimal_settings_text

pytestmark = pytest.mark.method_unit("eng-09")


def _write(tmp_path, text, name="run.toml"):
    path = Path(tmp_path) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_precedence_defaults_preset_file_options_overrides(tmp_path):
    # tromau lists 22 contigs; each later layer replaces the earlier value.
    vcf = tmp_path / "x.vcf.gz"
    from_preset = load_settings(preset="tromau", options={"input": {"vcf": str(vcf)}}, cwd=tmp_path)
    assert len(from_preset.input.contigs) == 22
    path = _write(tmp_path, f'version = 4\npreset = "tromau"\n[input]\nvcf = "{vcf}"\ncontigs = ["f1"]\n')
    assert load_settings(path, cwd=tmp_path).input.contigs == ("f1",)
    options = {"input": {"contigs": ["o1"]}}
    assert load_settings(path, options=options, cwd=tmp_path).input.contigs == ("o1",)
    overridden = load_settings(path, options=options, overrides=['input.contigs=["s1", "s2"]'], cwd=tmp_path)
    assert overridden.input.contigs == ("s1", "s2")
    # A schema default holds until a layer sets the key.
    assert load_settings(path, cwd=tmp_path).quality.read_calibration is Settings().quality.read_calibration
    assert load_settings(path, overrides=["quality.read_calibration=false"], cwd=tmp_path).quality.read_calibration is False


def test_explicit_preset_argument_replaces_the_files_preset(tmp_path):
    text = 'preset = "tromau"\n' + minimal_settings_text(tmp_path)
    path = _write(tmp_path, text)
    assert load_settings(path, cwd=tmp_path).preset == "tromau"
    settings = load_settings(path, preset="generic", cwd=tmp_path)
    assert settings.preset == "generic"


def test_paths_resolve_against_the_invocation_directory(tmp_path):
    path = _write(tmp_path, minimal_settings_text(tmp_path) + '[run]\noutput = "out"\n', name="conf/run.toml")
    settings = load_settings(path, cwd=tmp_path / "work")
    assert settings.run.output == (tmp_path / "work" / "out").resolve()  # not beside the TOML file


@pytest.mark.parametrize(
    "extra,match",
    [
        ("bogus = 1\n", "top level: unknown key"),
        ("[execution]\nthreads = 4\n", r"\[execution\]: unknown key"),
        ("[samples]\nf0 = 1\n", "unknown key"),  # sample metadata has no section
        ("[pedigree]\nfile = \"p.tsv\"\n", "unknown key"),
    ],
)
def test_unknown_keys_and_sections_are_rejected(tmp_path, extra, match):
    base = minimal_settings_text(tmp_path)
    text = extra + base if not extra.startswith("[") else base.replace("[execution]\ncores = 1\n", "") + extra
    with pytest.raises(SettingsError, match=match):
        load_settings(_write(tmp_path, text), cwd=tmp_path)


@pytest.mark.parametrize(
    "override,match",
    [
        ('execution.cores="many"', "positive integer"),
        ("execution.cores=0", "positive integer"),
        ("execution.max_contigs=-1", "nonnegative integer"),
        ('quality.read_calibration="yes"', "true or false"),
        ("painting.read_classes=2", "not one of"),
        ('quality.site_filter="maybe"', "not one of"),
        ('execution.memory_limit="lots"', "size such as"),
        ("genetic_map.rate_cm_per_mb=nan", "finite number"),
    ],
)
def test_values_are_type_checked(tmp_path, override, match):
    path = _write(tmp_path, minimal_settings_text(tmp_path))
    with pytest.raises(SettingsError, match=match):
        load_settings(path, overrides=[override], cwd=tmp_path)


@pytest.mark.parametrize(
    "overrides,match",
    [
        (["execution.max_contigs=2", "execution.serial=false"], "max_contigs runs contigs serially"),
        (["execution.progress_minutes=-1.0"], "progress_minutes"),
        (["painting.foreign_read_share=1.0"], "foreign_read_share"),
        (['input.contigs=["c1", "c1"]'], "unique"),
        (["input.contigs=[]"], "contigs is required"),
        (['input.vcf=""'], "needs \\[input\\] vcf"),
        (["execution.serial=true", 'run.stop_after="discovery"'], "cannot stop after discovery"),
    ],
)
def test_cross_key_constraints(tmp_path, overrides, match):
    path = _write(tmp_path, minimal_settings_text(tmp_path))
    with pytest.raises(SettingsError, match=match):
        load_settings(path, overrides=overrides, cwd=tmp_path)


def test_max_contigs_implies_serial_unless_serial_is_refused(tmp_path):
    path = _write(tmp_path, minimal_settings_text(tmp_path))
    assert load_settings(path, overrides=["execution.max_contigs=2"], cwd=tmp_path).serial is True


@pytest.mark.parametrize("version", [3, 5, 0])
def test_only_the_current_format_version_is_accepted(tmp_path, version):
    text = minimal_settings_text(tmp_path).replace("version = 4", f"version = {version}")
    with pytest.raises(SettingsError, match="version = 4"):
        load_settings(_write(tmp_path, text), cwd=tmp_path)


def test_malformed_toml_and_overrides_fail_with_a_reason(tmp_path):
    with pytest.raises(SettingsError, match="run.toml"):
        load_settings(_write(tmp_path, "version = 4\n[input\n"), cwd=tmp_path)
    with pytest.raises(SettingsError, match="section.key=value"):
        load_settings(_write(tmp_path, minimal_settings_text(tmp_path)), overrides=["no_equals_sign"], cwd=tmp_path)
    with pytest.raises(SettingsError, match="unknown preset"):
        load_settings(_write(tmp_path, minimal_settings_text(tmp_path)), preset="nonesuch", cwd=tmp_path)


def test_resolved_configuration_round_trips_as_toml(tmp_path):
    path = _write(tmp_path, minimal_settings_text(tmp_path))
    settings = load_settings(
        path, overrides=["painting.read_classes=3", 'execution.memory_limit="2G"', "run.exclude_contigs=[\"c2\"]"],
        cwd=tmp_path,
    )
    written = _write(tmp_path, settings_text(settings), name="resolved.toml")
    assert to_dict(load_settings(written, cwd=tmp_path)) == to_dict(settings)


def test_settings_reference_lists_every_schema_key():
    # The generated settings reference is the documentation of accepted keys; every schema row appears in it.
    reference = (ROOT / "docs" / "reference" / "settings.md").read_text()
    missing = [f"{row['section']}.{row['key']}" for row in reference_rows() if f"`{row['key']}`" not in reference]
    assert missing == []
