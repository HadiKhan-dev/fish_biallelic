"""OU22: the synthetic example generator (docs/methods/simulation.md#ou22).

A complete coalescent configuration: an exact count of segregating sites, three diploid cross founders, an explicit
effective population size, and the seed, contig, site and length flags setting its design.
"""

import tomllib

import pytest

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.interface.example import create_example
from haplotype_reconstruction.simulation.parameters import EXAMPLE_COHORTS, EXAMPLE_DEPTH

pytestmark = pytest.mark.method_unit("ou22")


def test_example_configuration_carries_its_design(tmp_path):
    from haplotype_reconstruction.interface.settings.load import load_settings
    from haplotype_reconstruction.stages.configure import simulation

    path = create_example(tmp_path / "ex", seed=7, contigs=2, sites=450, length_bp=900_000)
    mapping = tomllib.loads(path.read_text())
    section = mapping["simulation"]
    assert section["seed"] == 7
    assert section["sites"]["count"] == 450  # count mode: an exact number of segregating sites
    assert section["genome"]["contigs"] == ["chr1", "chr2"] == mapping["input"]["contigs"]
    assert section["genome"]["length_bp"] == 900_000
    assert section["cohorts"] == list(EXAMPLE_COHORTS)
    assert section["depth"] == EXAMPLE_DEPTH
    assert mapping["input"]["kind"] == "simulation"
    config = simulation(load_settings(path))
    assert config.source.kind == "coalescent"
    assert [p.size for p in config.source.populations] == [500.0]  # an explicit effective population size
    assert sum(count for _, count in config.founders) == 3  # three diploid cross founders
    assert config.sites.mode(900_000).count == 450 and config.sites.per_mb is None
    assert config.contigs == ("chr1", "chr2") and config.seed == 7
    assert (tmp_path / "ex" / "README.txt").is_file()


def test_flags_set_the_design(tmp_path):
    first = tomllib.loads(create_example(tmp_path / "a", seed=1, contigs=1, sites=400, length_bp=10_000).read_text())
    second = tomllib.loads(create_example(tmp_path / "b", seed=2, contigs=3, sites=401, length_bp=20_000).read_text())
    assert (first["simulation"]["seed"], second["simulation"]["seed"]) == (1, 2)
    assert first["simulation"]["genome"]["contigs"] == ["chr1"]
    assert second["simulation"]["genome"]["contigs"] == ["chr1", "chr2", "chr3"]
    assert (first["simulation"]["sites"]["count"], second["simulation"]["sites"]["count"]) == (400, 401)
    assert (first["simulation"]["genome"]["length_bp"], second["simulation"]["genome"]["length_bp"]) == (10_000, 20_000)


@pytest.mark.parametrize(
    "kwargs",
    [dict(contigs=0), dict(sites=0), dict(length_bp=-5), dict(contigs=True), dict(sites=11, length_bp=10)],
)
def test_invalid_designs_are_refused(tmp_path, kwargs):
    with pytest.raises(SettingsError):
        create_example(tmp_path / "ex", **kwargs)


def test_destination_must_be_new_or_empty(tmp_path):
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("")
    with pytest.raises(SettingsError):
        create_example(tmp_path / "full", contigs=1, sites=400, length_bp=10_000)
    (tmp_path / "empty").mkdir()
    assert create_example(tmp_path / "empty", contigs=1, sites=400, length_bp=10_000).is_file()
