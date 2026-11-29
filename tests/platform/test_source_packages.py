"""Founder-template intake and content-bound observation-package outputs."""

import tomllib
from dataclasses import replace

import numpy as np
import pytest
from cyvcf2 import VCF
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.source import ContigReads
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.interface.observations import inference_configuration
from haplotype_reconstruction.interface.settings.load import load_settings
from haplotype_reconstruction.outputs.observations import ObservationContig, write_package
from haplotype_reconstruction.results.truth import TruthSidecar
from haplotype_reconstruction.simulation.design import SimulationConfig, SourceSpec
from haplotype_reconstruction.simulation.stocks import StockRecord
from haplotype_reconstruction.simulation.truth import COMPLETE, SimulationManifest
from haplotype_reconstruction.stages.inputs.simulation import SimulationSource, _read_template
from tests.methods.evaluation._builders import make_contig_truth, make_painting


@pytest.mark.output_product("d9")
@pytest.mark.parametrize("coding", ["alleles", "allele_probabilities"])
def test_founder_npz_reads_the_documented_axes_in_haplotype_order(tmp_path, coding):
    positions = np.array([10, 40, 90], dtype=np.int64)
    alleles = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.int8)
    values = alleles if coding == "alleles" else np.eye(2, dtype=np.float64)[alleles]
    np.savez(tmp_path / "c1.npz", positions=positions, **{coding: values})
    (tmp_path / "haplotypes.tsv").write_text(
        "haplotype\tindividual\tpopulation\nh0\tp0\tstock0\nh1\tp0\tstock0\nh2\tp1\tstock1\nh3\tp1\tstock1\n"
    )
    config = SimulationConfig(contigs=("c1",), source=SourceSpec(file=tmp_path))
    assert SimulationSource(config).contigs() == ("c1",)
    decoded = _read_template(config, "c1")
    assert decoded.positions.dtype == np.int64
    assert_array_equal(decoded.positions, positions)
    assert decoded.population_names == ("stock0", "stock1")
    assert_array_equal(decoded.population, [0, 0, 1, 1])
    restored = getattr(decoded, coding)
    assert restored.dtype == values.dtype
    assert_array_equal(restored, values)  # NPZ values are stored exactly, including the 0/1 probability masses.


@pytest.mark.parametrize(
    ("positions", "alleles", "expected"),
    [
        ([10, 10], [[0, 1]] * 4, "positions must be non-empty and increasing"),
        ([10, 20], [[0, 1]] * 3, "even number of haplotypes"),
        ([10, 20], [[0, -1]] + [[0, 1]] * 3, "-1 requires unknown=draw"),
    ],
)
def test_source_preflight_refuses_unusable_template_files(tmp_path, positions, alleles, expected):
    np.savez(
        tmp_path / "c1.npz",
        positions=np.array(positions, dtype=np.int64),
        alleles=np.array(alleles, dtype=np.int8),
    )
    config = SimulationConfig(contigs=("c1",), source=SourceSpec(file=tmp_path))
    with pytest.raises(InputError, match=expected):
        SimulationSource(config)


@pytest.fixture
def observation_fixture(tmp_path):
    names = ("third", "first", "second")
    contigs = ("z", "a")
    stock = StockRecord("base", "base", np.array([2]), np.empty((0, 2)), 0, np.array([0, 1]))
    manifest = SimulationManifest(
        COMPLETE, 19, 19, contigs, {}, sample_ids=names, stocks=(stock.record(),), populations=("base",)
    )
    products = {}
    for index, contig in enumerate(contigs):
        positions = np.array([10, 20, 80], dtype=np.int64) + index
        founders = np.array([[0, 0, 1], [0, 1, 0], [0, 1, 1], [0, 0, 0]], dtype=np.int8)
        alleles = np.broadcast_to(founders[:2].T, (len(names), len(positions), 2)).copy()
        counts = np.array(
            [
                [[0, 0], [4, 0], [2, 1]],
                [[3, 0], [2, 1], [1, 3]],
                [[5, 0], [0, 2], [4, 2]],
            ],
            dtype=np.int32,
        )
        painting = make_painting([[(0, len(positions), 0, 1)] for _ in names])
        truth = make_contig_truth(names, positions, alleles, founders, painting=painting)
        products[contig] = ObservationContig(ContigReads(contig, names, positions, counts), truth, 1_000 + index)
    reference = tmp_path / "reference.tsv"
    reference.write_text("chrom\tposition_bp\tmap_cm\nz\t10\t0.0\nz\t80\t2.0\n")
    settings = load_settings(
        options={
            "input": {"kind": "simulation", "contigs": list(contigs)},
            "simulation": {"source": {"kind": "file", "file": str(tmp_path)}},
            "run": {"stop_after": "painting", "output": "uncopied"},
            "genetic_map": {"file": str(reference)},
        },
        cwd=tmp_path,
    )
    return manifest, products, settings, reference


@pytest.mark.output_product("d10")
def test_observation_package_publishes_indexed_counts_inference_settings_and_bound_truth(
    observation_fixture,
    tmp_path,
):
    manifest, products, settings, reference = observation_fixture
    destination = tmp_path / "observations"
    inference, files = inference_configuration(settings, destination)
    seen = []

    def load_contig(name):
        seen.append(name)
        return products[name]

    target = write_package(destination, manifest, load_contig, inference, generator={"seed": 19}, settings_files=files)
    assert target == destination and seen == ["z", "a"]
    assert {item.name for item in target.iterdir()} == {
        "observations.bcf",
        "observations.bcf.csi",
        "inference.toml",
        "genetic_map.tsv",
        "truth",
    }
    assert {item.name for item in (target / "truth").iterdir()} == {
        "manifest.json",
        "contig_000000.npz",
        "contig_000001.npz",
    }
    config = tomllib.loads((target / "inference.toml").read_text())
    assert "simulation" not in config and config["run"]["stop_after"] == ""
    loaded = load_settings(target / "inference.toml", cwd=tmp_path)
    assert loaded.input.kind == "vcf" and loaded.input.vcf == target / "observations.bcf"
    assert loaded.input.contigs == ("z", "a")
    assert loaded.quality.site_filter == loaded.quality.sample_filter == "off"
    assert loaded.genetic_map.file.read_bytes() == reference.read_bytes()

    reader = VCF(str(target / "observations.bcf"))
    try:
        assert reader.samples == ["third", "first", "second"]
        assert reader.seqnames == ["z", "a"] and reader.seqlens == [1_000, 1_001]
        assert "##source=synthetic-observations" in reader.raw_header and "contig_000000" not in reader.raw_header
        records = list(reader("z:10-80"))
        assert [record.POS for record in records] == [10, 20, 80]
        assert [(record.REF, record.ALT) for record in records] == [("A", ["C"])] * 3
        assert_array_equal(np.stack([record.format("AD") for record in records], axis=1), products["z"].reads.counts)
    finally:
        reader.close()

    package = TruthSidecar(target / "truth")
    assert package.contigs == manifest.contigs and package.sample_ids == manifest.sample_ids
    (stock,) = package.document["simulation"]["stocks"]
    assert stock["name"] == stock["population"] == "base"
    assert stock["sizes"] == [2] and stock["parents"] == [] and stock["taken"] == [0, 1]
    for name, product in products.items():
        restored = package.truth(name)
        assert_array_equal(restored.positions, product.reads.positions)
        assert_array_equal(restored.alleles, product.truth.alleles)
    (target / "inference.toml").write_text(inference + "# changed after publication\n")
    with pytest.raises(InputError, match="settings file digest differs from truth binding"):
        TruthSidecar(target / "truth")


def test_observation_package_with_mismatched_truth_axis_never_publishes(observation_fixture, tmp_path):
    manifest, products, settings, _ = observation_fixture
    destination = tmp_path / "observations"
    inference, files = inference_configuration(settings, destination)
    entry = products["a"]
    products["a"] = replace(entry, truth=replace(entry.truth, positions=entry.truth.positions + 1))

    with pytest.raises(InputError, match="a: observation and truth axes differ"):
        write_package(destination, manifest, products.__getitem__, inference, generator={}, settings_files=files)
    assert not destination.exists() and not list(tmp_path.glob(".observations-*"))
