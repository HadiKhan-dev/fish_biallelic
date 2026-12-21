"""Schema and user-supplied settings through portable TOML files."""

import tomllib

import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.interface.settings.load import _toml_value, load_settings, write_settings


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "user.toml"
    path.write_text(
        'version = 4\npreset = "generic"\n'
        '[input]\nvcf = "reads.bcf"\ncontigs = ["c2", "c1"]\nsource_populations = 2\n'
        '[run]\noutput = "result"\ncheckpoints = "scratch/checkpoints"\nexclude_contigs = ["c2"]\n'
        '[execution]\ncores = 1\nmemory_limit = "256M"\nscratch = "scratch"\n'
        '[quality]\nsite_filter = "on"\nsample_filter = "off"\nread_calibration = false\n'
        '[genetic_map]\nfile = "reference.tsv"\nrate_cm_per_mb = 2.5\nrate_estimate = "ignore"\n'
        "[assembly]\nread_classes = 5\n"
        "[painting]\nread_classes = 3\nforeign_read_share = 0.125\npair_sharing = true\n"
        '[family_phase]\nprotected_intervals = "protected.tsv"\n'
        '[recombination]\norder_breakpoints = "breakpoints.tsv"\n'
        "[export]\nenabled = false\nfull_length = false\n"
    )
    return path


@pytest.mark.settings_section("version")
@pytest.mark.settings_section("preset")
@pytest.mark.settings_section("input")
@pytest.mark.settings_section("run")
@pytest.mark.settings_section("execution")
def test_run_settings_preserve_input_order_separate_output_paths_and_type_memory(config, tmp_path):
    value = load_settings(config, cwd=tmp_path)
    assert value.version == 4 and value.preset == "generic"
    assert value.input.kind == "vcf" and value.input.source_populations == 2
    assert value.input.vcf == tmp_path / "reads.bcf" and value.input.contigs == ("c2", "c1")
    assert value.run.exclude_contigs == ("c2",)
    assert value.run.output == tmp_path / "result" and value.run.checkpoints == tmp_path / "scratch/checkpoints"
    assert value.execution.cores == 1 and value.execution.memory_limit == 256 * 1024**2
    assert value.execution.scratch == tmp_path / "scratch"
    resolved = write_settings(value, tmp_path / "resolved.toml")
    written = tomllib.loads(resolved.read_text())
    assert written["version"] == 4 and written["input"]["contigs"] == ["c2", "c1"]
    assert load_settings(resolved, cwd=tmp_path) == value


@pytest.mark.settings_section("quality")
@pytest.mark.settings_section("genetic_map")
@pytest.mark.settings_section("assembly")
@pytest.mark.settings_section("painting")
@pytest.mark.settings_section("family_phase")
@pytest.mark.settings_section("recombination")
@pytest.mark.settings_section("export")
def test_independent_scientific_map_paths_and_export_switches_survive_resolution(config, tmp_path):
    value = load_settings(config, cwd=tmp_path, overrides=["export.enabled=true"])
    assert (value.quality.site_filter, value.quality.sample_filter, value.quality.read_calibration) == (
        "on",
        "off",
        False,
    )
    assert value.genetic_map.file == tmp_path / "reference.tsv" and value.genetic_map.rate_estimate == "ignore"
    # Exact by construction: both TOML inputs are dyadic and stored without computation.
    assert value.genetic_map.rate_cm_per_mb == 2.5 and value.painting.foreign_read_share == 0.125
    assert value.painting.read_classes == 3 and value.painting.pair_sharing is True
    assert value.assembly.read_classes == 5
    assert value.family_phase.protected_intervals == tmp_path / "protected.tsv"
    assert value.recombination.order_breakpoints == tmp_path / "breakpoints.tsv"
    assert value.export.enabled is True and value.export.full_length is False
    recovered = write_settings(value, tmp_path / "resolved.toml")
    assert load_settings(recovered, cwd=tmp_path) == value


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ("family_phase.protected_intervals=[true]", r"protected_intervals.*path"),
        ("recombination.order_breakpoints=[12]", r"order_breakpoints.*path"),
        ('export.full_length="false"', r"full_length.*true or false"),
        ("input.source_populations=3", r"source_populations must be 1 or 2"),
    ],
)
def test_section_validation_identifies_the_user_field(config, tmp_path, override, match):
    with pytest.raises(SettingsError, match=match):
        load_settings(config, cwd=tmp_path, overrides=[override])


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"family_phase": {"protected_intervals": True}}, r"protected_intervals.*path"),
        ({"recombination": {"order_breakpoints": 12}}, r"order_breakpoints.*path"),
    ],
)
def test_section_validation_rejects_non_string_paths_in_mapping_inputs(config, tmp_path, options, match):
    with pytest.raises(SettingsError, match=match):
        load_settings(config, cwd=tmp_path, options=options)


@pytest.mark.settings_section("simulation")
def test_simulation_controls_require_simulated_inputs(config, tmp_path):
    with pytest.raises(SettingsError, match=r"settings need \[input\] kind.*simulation\.seed"):
        load_settings(config, cwd=tmp_path, overrides=["simulation.seed=96"])
    defaults = load_settings(config, cwd=tmp_path, overrides=["simulation.seed=400"])
    assert defaults.simulation.seed == 400
    assert defaults.input.kind == "vcf"


def test_supplementary_characters_survive_resolved_and_frozen_paths(config, tmp_path):
    from haplotype_reconstruction.interface.observations import inference_configuration

    output = tmp_path / "cohort-α-🐟"
    value = load_settings(config, cwd=tmp_path, options={"run": {"output": str(output)}})
    resolved = write_settings(value, tmp_path / "resolved.toml")
    assert load_settings(resolved, cwd=tmp_path).run.output == output
    frozen, _ = inference_configuration(value, output)
    assert tomllib.loads(frozen)["input"]["vcf"] == str(output / "observations.bcf")


def test_inline_table_keys_and_values_use_toml_string_escapes():
    original = {"𐐀.🐟": ['α"\\', "\x7f\x1f\n\t", "\\u007f"], "a\x7fb": "🌊"}
    assert tomllib.loads("test = " + _toml_value(original))["test"] == original
