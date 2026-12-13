"""Read the published products of the core simulation as their consumers do."""

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from haplotype_reconstruction.core.release import writer_release

CONTIGS = ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6")
FILTER_VALUES = re.compile(r"^(PASS|r[1-5](;r[1-5])*)$")


def _vcf(run_path, contig, kind):
    path = run_path("core") / "run" / "export" / f"{contig}.{kind}.vcf.gz"
    assert path.exists(), f"missing {path}"
    assert Path(f"{path}.tbi").exists(), f"missing tabix index of {path}"
    return path


@pytest.mark.output_product("d1")
@pytest.mark.parametrize("contig", CONTIGS)
def test_founder_vcf_layout(run_path, contig):
    from cyvcf2 import VCF

    vcf = VCF(str(_vcf(run_path, contig, "founders")))
    assert f"##haplotype_reconstruction_release={writer_release()}" in vcf.raw_header.splitlines()
    names = vcf.samples
    assert names and all(re.fullmatch(r"c\d+_H\d+", name) for name in names), names[:5]
    # Columns: segments in order, then rows ascending.
    keys = [tuple(map(int, re.findall(r"\d+", name))) for name in names]
    assert keys == sorted(keys)
    positions, filters = [], []
    for record in vcf:
        positions.append(record.POS)
        filters.append(record.FILTER or "PASS")
        assert record.CHROM == contig
        assert (record.REF, tuple(record.ALT)) == ("A", ("C",)), "simulations use A/C"
        assert record.FORMAT == ["GT"]
        alleles = np.array([gt[0] for gt in record.genotypes])
        assert np.isin(alleles, (-1, 0, 1)).all()
    vcf.close()
    assert positions and np.all(np.diff(positions) > 0), "positions strictly increasing"
    assert all(FILTER_VALUES.match(value) for value in filters), sorted(set(filters))[:5]


@pytest.mark.output_product("d2")
@pytest.mark.parametrize("contig", CONTIGS)
def test_sample_vcf_layout_and_phase_sets(run_path, results, contig):
    from cyvcf2 import VCF

    vcf = VCF(str(_vcf(run_path, contig, "samples")))
    assert f"##haplotype_reconstruction_release={writer_release()}" in vcf.raw_header.splitlines()
    assert tuple(vcf.samples) == results("core").input_sample_ids, "columns are input sample names, in order"
    founders = VCF(str(_vcf(run_path, contig, "founders")))
    founder_positions = [record.POS for record in founders]
    founders.close()
    positions, phased_cells = [], 0
    previous_start = np.zeros(len(vcf.samples), dtype=np.int32)
    set_starts = set()
    for record in vcf:
        positions.append(record.POS)
        assert record.FORMAT == ["GT", "PS"]
        alleles = np.asarray(record.genotypes)
        phased = alleles[:, 2].astype(bool)
        assert np.isin(alleles[:, :2], (-1, 0, 1)).all()
        ps = record.format("PS")[:, 0]
        starts = ps[phased]
        phased_cells += len(starts)
        # Phase set starts cannot move backward even when unphased sites intervene.
        assert np.all((starts > 0) & (starts <= record.POS) & (starts >= previous_start[phased]))
        previous_start[phased] = starts
        set_starts.update(starts.tolist())
        if (record.FILTER or "PASS") == "PASS":
            unphased = alleles[~phased]
            assert np.all(unphased[:, 0] <= unphased[:, 1]), record.POS
    vcf.close()
    assert positions == founder_positions, "sample and founder VCFs share their site rows"
    assert phased_cells > 0, "a simulated cross with family phase releases phased genotypes"
    assert set_starts <= set(positions), "every PS names a site of the file"
    # Both tabix indexes must independently return the same recorded site.
    middle = positions[len(positions) // 2]
    region = f"{contig}:{middle}-{middle}"
    for kind in ("founders", "samples"):
        indexed = VCF(str(_vcf(run_path, contig, kind)))
        try:
            assert [(row.CHROM, row.POS) for row in indexed(region)] == [(contig, middle)]
        finally:
            indexed.close()


@pytest.mark.output_product("d7")
def test_evaluation_summary_is_complete_json(run_path):
    summary_path = run_path("core") / "run" / "evaluation" / "summary.json"
    text = summary_path.read_text()
    assert "NaN" not in text, "evaluation JSON forbids NaN"
    summary = json.loads(text)
    for key in ("seed", "samples", "pedigree", "chromosomes", "phase_groups", "founders", "phase_totals", "totals"):
        assert key in summary, key
    assert summary["seed"] == 404
    assert {row["chromosome"] if "chromosome" in row else row.get("contig") for row in summary["chromosomes"]} == set(
        CONTIGS)
    for name in ("chromosomes.csv", "phase_groups.csv", "founders.csv", "founder_components.csv",
                 "founder_matches.csv"):
        assert (summary_path.parent / name).stat().st_size > 0, name


@pytest.mark.output_product("d3")
def test_export_manifest_resolves_every_file_and_component(run_path):
    export = run_path("core") / "run" / "export"
    manifest = json.loads((export / "manifest.json").read_text())
    assert manifest["schema"] == "released-allele-export-v4"
    assert manifest["release"] == writer_release()
    assert manifest["products"] == ["founders", "samples"]
    assert tuple(row["contig"] for row in manifest["contigs"]) == CONTIGS
    for row in manifest["contigs"]:
        contig = row["contig"]
        vcfs = [f"{contig}.{kind}.vcf.gz" for kind in manifest["products"]]
        assert set(row["files"]) == {*vcfs, *(f"{name}.tbi" for name in vcfs), "founder_identity.csv"}
        assert all((export / name).stat().st_size > 0 for name in row["files"])
        sites = row["sites"]
        assert sites["written"] == sites["kept"] + sites["removed"] == 1500
        assert row["founder_components"]
        for component in row["founder_components"]:
            assert component["first_position"] <= component["last_position"]
            assert component["vcf_file"] == vcfs[0]
            assert component["called_alleles"] + component["missing_alleles"] == (
                len(component["vcf_columns"]) * component["markers"]
            )


@pytest.mark.output_product("d4")
def test_identity_flags_table_belongs_to_the_manifest_contigs(run_path):
    path = run_path("core") / "run" / "export" / "founder_identity.csv"
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames == [
            "contig", "column", "component", "founder", "source_stage", "source_component", "source_row",
            "block", "left_position", "right_position", "left_local_row", "right_local_row", "left_partners",
            "right_partners", "at_release_break", "reason", "method", "status",
        ]
        for row in rows:
            assert row["contig"] in CONTIGS
            assert int(row["left_position"]) < int(row["right_position"])
            assert re.fullmatch(r"c\d+_H\d+", row["column"])


@pytest.mark.output_product("d6")
@pytest.mark.parametrize(
    "filename",
    [
        "family_phase/summary.csv", "founder_refit/summary.csv", "painting/sample_segments.csv",
        "painting/sample_switches.csv", "pedigree/chromosome_summary.csv", "recombination/summary.csv",
        "recombination/map.csv", "recombination/crossovers.csv", "recombination/meioses.csv",
    ],
)
def test_contig_reports_are_ordered(run_path, filename):
    with (run_path("core") / "run" / filename).open(newline="") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames[0] == "contig"
        order = [CONTIGS.index(row["contig"]) for row in rows]
    assert order and order == sorted(order)
    assert set(order) == set(range(len(CONTIGS)))


def test_status_reports_a_finished_run(run_path):
    from haplotype_reconstruction.interface.status import run_status

    status = run_status(run_path("core") / "run")
    assert status["exit_code"] == 0, status["errors"]
    assert tuple(status["contigs"]) == CONTIGS
    for contig in CONTIGS:
        stages = status["contigs"][contig]["stages"]
        assert stages["evidence"]["evidence"]
        for stage in ("painting", "phase", "recombination"):
            assert stages[stage]["complete"], (contig, stage)
