"""eng-10 (with eng-06): user settings are classified and mapped to stage configurations.

Spec (docs/methods/execution.md#eng-10): user settings map to declared parameter fields; auto values resolve from
source kind and validated resources; scientific controls stay separate from scheduling, storage, diagnostics and
output selection; the resolved scientific configuration is persisted and invocation-specific export / pair-sharing
selections stay outside its identity. eng-06: resource allocation values, output paths and output selections do
not enter scientific identities.
"""

from pathlib import Path

import pytest

from haplotype_reconstruction.interface.settings.load import load_settings
from haplotype_reconstruction.interface.settings.schema import reference_rows
from haplotype_reconstruction.stages.configure import resolve, stage_configs
from tests.methods.execution._builders import minimal_settings_text

pytestmark = pytest.mark.method_unit("eng-10", "eng-06")

SAMPLES = ("s0", "s1", "s2")


@pytest.fixture
def path(tmp_path):
    file = Path(tmp_path) / "run.toml"
    file.write_text(minimal_settings_text(tmp_path))
    return file


def _identity(path, tmp_path, overrides=()):
    settings = load_settings(path, overrides=list(overrides), cwd=tmp_path)
    resolved = resolve(settings, sample_ids=SAMPLES)
    return resolved.scientific_json, resolved.identity


# Every setting the schema marks as not affecting results, changed to another valid value.
OPERATIONAL = [
    ["execution.cores=2"],
    ['execution.memory_limit="3G"'],
    ["execution.contig_lanes=3"],
    ["execution.serial=true"],
    ["execution.max_contigs=1"],
    ["execution.profile=true"],
    ["execution.progress_minutes=0.5"],
    ['execution.scratch="scratch"'],
    ['execution.reuse_records=["discovery"]'],
    ['run.output="elsewhere"'],
    ['run.checkpoints="ckpt"'],
    ['run.stop_after="painting"'],
    ["export.enabled=false"],
    ["export.full_length=false"],
    ["painting.pair_sharing=true"],
]


@pytest.mark.parametrize("overrides", OPERATIONAL, ids=lambda o: o[0].split("=")[0])
def test_operational_settings_do_not_enter_the_scientific_identity(path, tmp_path, overrides):
    assert _identity(path, tmp_path, overrides) == _identity(path, tmp_path)


def test_operational_list_covers_every_non_result_setting_of_the_run_sections():
    covered = {o[0].split("=")[0] for o in OPERATIONAL}
    declared = {
        f"{row['section']}.{row['key']}"
        for row in reference_rows()
        if not row["affects_results"] and row["section"] in {"run", "execution", "export", "painting"}
    }
    # export.full_length is a result-bearing schema field kept outside the identity by resolve (an output
    # parameter: changing it re-exports, never invalidates scientific records).
    assert declared <= covered


@pytest.mark.parametrize(
    "overrides",
    [
        ["quality.read_calibration=false"],
        ['quality.site_filter="off"'],
        ["painting.read_classes=3"],
        ["painting.foreign_read_share=0.1"],
        ['genetic_map.rate_estimate="adopt"'],
        ["genetic_map.rate_cm_per_mb=2.0"],
        ["input.source_populations=2"],
    ],
    ids=lambda o: o[0].split("=")[0],
)
def test_scientific_settings_change_the_identity(path, tmp_path, overrides):
    assert _identity(path, tmp_path, overrides)[1] != _identity(path, tmp_path)[1]


def test_sample_and_contig_orders_are_bound(path, tmp_path):
    settings = load_settings(path, cwd=tmp_path)
    base = resolve(settings, sample_ids=SAMPLES).identity
    assert resolve(settings, sample_ids=tuple(reversed(SAMPLES))).identity != base
    assert resolve(settings, sample_ids=SAMPLES, contigs=("c2", "c1")).identity != base


@pytest.mark.parametrize(
    "kind,value,expected", [("vcf", "auto", True), ("simulation", "auto", False), ("vcf", "off", False), ("simulation", "on", True)]
)
def test_auto_quality_switches_follow_the_source_kind(kind, value, expected):
    from types import SimpleNamespace

    from haplotype_reconstruction.interface.settings.schema import Settings

    defaults = Settings()
    settings = SimpleNamespace(
        quality=SimpleNamespace(site_filter=value, sample_filter=value, read_calibration=True),
        input=SimpleNamespace(kind=kind, source_populations=1),
        family_phase=defaults.family_phase,
        recombination=defaults.recombination,
        assembly=defaults.assembly,
        painting=defaults.painting,
        genetic_map=defaults.genetic_map,
        export=defaults.export,
    )
    configs = stage_configs(settings)
    assert configs.assembly.read_classes == defaults.assembly.read_classes == 1
    assert configs.evidence.site_quality.enabled is expected
    assert configs.evidence.sample_quality.enabled is expected


def test_settings_reach_their_declared_stage_fields(path, tmp_path):
    settings = load_settings(
        path,
        overrides=["painting.read_classes=7", 'genetic_map.rate_estimate="ignore"', "input.source_populations=2",
                   "painting.foreign_read_share=0.2", "export.full_length=false"],
        cwd=tmp_path,
    )
    configs = stage_configs(settings)
    assert configs.painting.read_classes == 7
    assert configs.painting.foreign_read_share == 0.2  # stored and read back: exact
    assert configs.relatedness.rate_estimate == "ignore"
    assert configs.relatedness.source_populations == 2
    assert configs.pedigree.map_scale.mode == "ignore"
    assert configs.export.full_length is False
    # The share is declared, never estimated: without the option the setting's default applies.
    default = stage_configs(load_settings(path, cwd=tmp_path))
    assert default.painting.foreign_read_share == 0.001  # stored and read back: exact
    # a declared share below the floor (0.0001) switches the foreign class off; at the floor it is kept
    below = stage_configs(load_settings(path, overrides=["painting.foreign_read_share=0.00005"], cwd=tmp_path))
    assert below.painting.foreign_read_share == 0.0
    at_floor = stage_configs(load_settings(path, overrides=["painting.foreign_read_share=0.0001"], cwd=tmp_path))
    assert at_floor.painting.foreign_read_share == 0.0001  # stored and read back: exact


def test_random_simulation_seed_is_realised_once_and_reused(tmp_path):
    from haplotype_reconstruction.core.errors import SettingsError
    from haplotype_reconstruction.interface.example import create_example

    config = create_example(tmp_path / "example", contigs=1, sites=50, length_bp=100_000)
    random = load_settings(config, overrides=['simulation.seed="random"'], cwd=tmp_path)
    first = resolve(random)
    seed = dict(first.realised_seeds)["simulation"]
    assert isinstance(seed, int)
    again = resolve(random, bound_seeds={"simulation": seed})
    assert again.identity == first.identity  # resume reuses the bound seed
    fixed = load_settings(config, overrides=[f"simulation.seed={seed + 1}"], cwd=tmp_path)
    with pytest.raises(SettingsError, match="seed differs"):
        resolve(fixed, bound_seeds={"simulation": seed})
