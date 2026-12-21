"""Released variant encodings with exact sample, site and founder-segment axes."""

import csv
import gzip
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from haplotype_reconstruction.contracts.phase import DISPLAYED_UNDETERMINED
from haplotype_reconstruction.contracts.samples import input_rows
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.release import writer_release
from haplotype_reconstruction.outputs.export import founders, samples, vcf
from haplotype_reconstruction.outputs.export import run as export_run
from haplotype_reconstruction.outputs.export import task as export_task
from haplotype_reconstruction.outputs.export.records import (
    FOUNDER_IDENTITY_FILE,
    ExportConfig,
    ExportRecord,
    SiteTable,
    complete,
    output_identity,
)
from haplotype_reconstruction.outputs.reports.tables import frame_in_input_order
from haplotype_reconstruction.science.assembly.release import identity_flags
from tests.methods.export._builders import make_phased_samples, make_release_segment, make_released_sites, read_vcf_text


def _sites():
    positions = 10 * np.arange(1, 8)
    bits = np.array([0, 1 << 5, 1 << 1, 0, 0, 0, 0], dtype=np.uint8)
    return SiteTable(
        "chr1", positions, bits == 0, bits, np.full(7, "A"), np.full(7, "C"),
        np.array([-1, 1, -1, -1, -1, -1, -1], dtype=np.int8), full_length=True,
    )


@pytest.mark.method_unit("ou04")
def test_founder_vcf_keeps_overlapping_columns_separate_and_fills_only_permitted_r5_cells(tmp_path, monkeypatch):
    sites = _sites()
    panels = [
        (np.array([10, 40]), np.array([[0, 1], [1, 0]], dtype=np.int8)),
        (np.array([40, 60]), np.array([[1, 0]], dtype=np.int8)),
    ]
    segment_info = [
        dict(source_component=0, segment_index=0, withheld_ambiguous_alleles=0, r5_withheld_rows=(1,)),
        dict(source_component=1, segment_index=0, withheld_ambiguous_alleles=0),
    ]
    path = tmp_path / "founders.vcf.gz"
    monkeypatch.setattr(founders, "VCF_CHUNK_SITES", 2)
    founders.write_founder_vcf(path, sites, panels, "refit", synthetic=True, file_format="vcf",
                              release_segments=segment_info)
    header, lines = read_vcf_text(path)
    assert f"##haplotype_reconstruction_release={writer_release()}" in header
    assert header[-1].split("\t")[9:] == ["c0_H0", "c0_H1", "c1_H0"]
    assert any("ID=c0,Start=10,End=40,Founders=2" in line for line in header)
    assert any("ID=c1,Start=40,End=60,Founders=1" in line for line in header)
    assert [line.split("\t")[9:] for line in lines] == [
        ["0", "1", "."], ["1", ".", "."], [".", ".", "."], ["1", "0", "1"],
        [".", ".", "."], [".", ".", "0"], [".", ".", "."],
    ]
    assert [line.split("\t")[6] for line in lines] == ["PASS", "r5", "r1", "PASS", "PASS", "PASS", "PASS"]
    with pytest.raises(InvariantError, match="not kept sites"):
        founders.founder_values(sites, [(np.array([20, 40]), panels[0][1])])


@pytest.mark.method_unit("ou05")
def test_sample_gt_ps_keeps_homozygous_set_start_and_recovers_phase_after_unphased_site(tmp_path, monkeypatch):
    sites = _sites()
    calls = np.array([
        [[0, 0], [1, 0], [1, 0], [0, 1], [1, -1]],
        [[1, 1], [0, 1], [0, 1], [0, 1], [0, -1]],
    ], dtype=np.int8)
    ambiguous = np.zeros((2, 5), dtype=np.int8)
    ambiguous[0, 1] = DISPLAYED_UNDETERMINED
    path = tmp_path / "sample.vcf.gz"
    monkeypatch.setattr(samples, "CHUNK_SITES", 3)
    samples.write_sample_phase(
        path, sites, sites.positions[sites.kept], calls, np.array([0, 0, 0, 0, -1]), ("b", "a"),
        synthetic=True, file_format="vcf", sample_rows=input_rows(("a", "b"), ("b", "a")),
        phase_breaks=(np.array([2]), np.empty(0, dtype=np.int64)), frame_undetermined=ambiguous,
    )
    header, lines = read_vcf_text(path)
    assert f"##haplotype_reconstruction_release={writer_release()}" in header
    assert header[-1].split("\t")[9:] == ["b", "a"]
    assert [line.split("\t")[8:] for line in lines] == [
        ["GT:PS", "1|1:10", "0|0:10"],
        ["GT:PS", "./.:.", "./.:."],
        ["GT:PS", "./.:.", "./.:."],
        ["GT:PS", "0|1:10", "0/1:."],
        ["GT:PS", "0|1:10", "1|0:10"],
        ["GT:PS", "0|1:10", "0|1:60"],
        ["GT:PS", "./0:.", "./1:."],
    ]


@pytest.mark.method_unit("ou06")
def test_duplicate_partner_flags_use_the_segment_row_mapping_on_each_side_of_a_break(tmp_path):
    positions = np.array([10, 20, 40, 50])
    offsets = np.array([0, 2])
    rows = np.array([[0, 0], [0, 1], [1, 0]], dtype=np.int32)
    calls = np.zeros((3, 2), dtype=np.int8)
    left = make_release_segment(positions[:2], calls.copy(), block_start=10, block_stop=11,
                                source_founder_rows=(2, 0, 1))
    right = make_release_segment(positions[2:], calls.copy(), block_start=11, block_stop=12,
                                 source_founder_rows=(1, 2, 0))
    paths = [(10, positions, offsets, rows)]
    flags = identity_flags(paths, (left, right))
    assert identity_flags(paths, (left,)) == ()
    flag = next(item for item in flags if item.source_row == 0)
    assert flag.at_release_break
    out = tmp_path / "identity.csv"
    founders.write_identity_flags(out, [("chr1", "refit", [flag])])
    with out.open(newline="") as handle:
        _, values = list(csv.reader(handle))
    assert values[:15] == ["chr1", "c1_H2", "1", "2", "refit", "0", "0", "11", "20", "40", "0", "0",
                           "c0_H2", "c1_H1", "1"]


@pytest.mark.method_unit("ou07")
def test_founder_track_text_preserves_local_width_order_and_withheld_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(founders, "CHUNK_SITES", 1)
    path = tmp_path / "tracks.csv.gz"
    founders.write_founder_tracks(path, "chr1", [
        (np.array([10, 20]), np.array([[0, -1], [1, 0]], dtype=np.int8)),
        (np.array([30]), np.array([[1]], dtype=np.int8)),
    ])
    with gzip.open(path, "rt", newline="") as handle:
        assert list(csv.reader(handle)) == [
            ["contig", "component", "pos", "h0", "h1"],
            ["chr1", "0", "10", "0", "1"], ["chr1", "0", "20", ".", "0"], ["chr1", "1", "30", "1", ""],
        ]


@pytest.mark.method_unit("ou08")
def test_export_completion_checks_options_and_requires_each_file_owned_by_the_contig(tmp_path):
    settings = ExportConfig()
    upstream = {"sites": "sites-v1", "release": "release-v1"}
    identity = output_identity(upstream, settings, "code-v1")
    assert output_identity(dict(reversed(list(upstream.items()))), settings, "code-v1") == identity
    assert output_identity(upstream, replace(settings, file_format="bcf"), "code-v1") != identity
    assert output_identity(upstream, replace(settings, products=("tracks",)), "code-v1") != identity
    data, index = "c1.vcf.gz", "c1.vcf.gz.tbi"
    entry = ExportRecord(identity, {"files": [data, index, FOUNDER_IDENTITY_FILE]})
    (tmp_path / data).write_text("example data")
    assert not complete(entry, identity, tmp_path)
    (tmp_path / index).write_text("example index")
    assert complete(entry, identity, tmp_path)
    assert not complete(entry, "changed", tmp_path)
    assert vcf.index_kind("vcf", 2**29 - 1) == "tbi"
    assert vcf.index_kind("vcf", 2**29) == "csi"
    assert vcf.index_kind("bcf", 1) == "csi"


@pytest.mark.method_unit("ou08")
@pytest.mark.parametrize("damage", ["truncated", "empty", "missing_columns"])
def test_sample_vcf_resume_recovers_interrupted_header(tmp_path, damage):
    reader = SimpleNamespace(
        sites=lambda _: make_released_sites(), phase=lambda _: make_phased_samples(),
        input_sample_ids=("a", "b"), manifest={"source": {"kind": "simulation"}},
    )
    args = reader, tmp_path, "chr1", ExportConfig(products=("samples",)), "current"
    entry = export_task.write(*args)
    path = tmp_path / "chr1.samples.vcf.gz"
    original = read_vcf_text(path)
    assert complete(entry, "current", tmp_path)
    assert export_task.write(*args, previous=entry) is entry
    if damage == "truncated":
        path.write_bytes(path.read_bytes()[:48])
    elif damage == "empty":
        path.write_bytes(b"")
    else:
        path.write_bytes(gzip.compress(b"##fileformat=VCFv4.2\n"))
    assert not complete(entry, "current", tmp_path)
    regenerated = export_task.write(*args, previous=entry)
    assert regenerated is not entry
    assert complete(regenerated, "current", tmp_path)
    assert read_vcf_text(path) == original


@pytest.mark.method_unit("ou09")
def test_sample_tables_restore_input_order_stably_and_reject_a_nonpermutation():
    assert_array_equal(input_rows(("a", "b", "c"), ("c", "a", "b")), [2, 0, 1])
    with pytest.raises(InvariantError, match="not a permutation"):
        input_rows(("a", "b", "c"), ("c", "a", "a"))
    table = pd.DataFrame({"Sample": ["x", "a", "b", "a", "y", "c"], "OriginalRow": range(6)})
    result = frame_in_input_order(table, ("c", "a", "b"))
    assert result["OriginalRow"].tolist() == [5, 1, 3, 2, 0, 4]
    assert table["OriginalRow"].tolist() == list(range(6))


@pytest.mark.method_unit("ou08")
def test_export_manifest_and_vcf_inspect_use_writer_release_and_compatible_range(tmp_path):
    import json
    import re

    from haplotype_reconstruction.stages.inputs.vcf import inspect as inspect_vcf
    from haplotype_reconstruction.store.container import CheckpointMismatch

    current = writer_release()
    escaped = re.escape(current)
    manifest = export_run.write_manifest(
        tmp_path, tmp_path / "ck", synthetic=True, reference=None, contigs=[]
    )
    assert manifest["release"] == current
    assert json.loads((tmp_path / "manifest.json").read_text())["release"] == current

    def _write_header_vcf(name: str, release_lines: tuple[str, ...]):
        path = tmp_path / name
        text = (
            "##fileformat=VCFv4.2\n"
            "##source=haplotype-reconstruction\n"
            + "".join(f"##haplotype_reconstruction_release={r}\n" for r in release_lines)
            + "##contig=<ID=chr1,length=100>\n"
            + '##FORMAT=<ID=GT,Number=1,Type=String,Description="GT">\n'
            + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\n"
            + "chr1\t10\t.\tA\tC\t.\tPASS\t.\tGT\t0/1\n"
        )
        path.write_text(text)
        return path

    for ok in ((current,), ("4.15",), ("4.25.0",)):
        hdr = inspect_vcf(_write_header_vcf(f"ok_{'_'.join(ok)}.vcf", ok))
        assert hdr.sample_ids == ("s0",)

    for bad in ((), ("4.3.0",), ("4.14",), ("99.0.0",)):
        path = _write_header_vcf(f"bad_{len(bad)}_{'_'.join(bad)}.vcf", bad)
        with pytest.raises(CheckpointMismatch, match=rf"re-run with {escaped}"):
            inspect_vcf(path)

    multi = _write_header_vcf("bad_multi.vcf", ("4.15", current))
    with pytest.raises(
        CheckpointMismatch,
        match=rf"multiple release headers \(4\.15, {escaped}\).*re-run with {escaped}",
    ):
        inspect_vcf(multi)
