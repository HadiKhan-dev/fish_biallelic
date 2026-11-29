"""Published VCF/BCF and failure handling at the data-plus-index boundary."""

from pathlib import Path

import numpy as np
import pytest
from cyvcf2 import VCF

from haplotype_reconstruction.contracts.phase import DISPLAYED_UNDETERMINED
from haplotype_reconstruction.outputs.export import vcf
from haplotype_reconstruction.outputs.export.records import SiteTable
from haplotype_reconstruction.outputs.export.samples import write_sample_phase


def sample_export(path, file_format, offset):
    positions = offset + np.array([10, 20, 30, 40, 50], dtype=np.int64)
    kept = np.array([True, True, False, True, True])
    sites = SiteTable(
        "chr1",
        positions,
        kept,
        np.array([0, 0, 1 << 5, 0, 0], dtype=np.uint8),
        np.array(["A"] * 5),
        np.array(["C"] * 5),
        np.array([-1, -1, 0, -1, -1], dtype=np.int8),
        full_length=True,
        contig_length=int(positions[-1] + 1),
    )
    calls = np.array(
        [
            [[1, 0], [1, 1], [0, 1], [0, 0]],
            [[0, 1], [0, 0], [1, 0], [1, -1]],
        ],
        dtype=np.int8,
    )
    frames = np.array([[0, 0, 0, 0], [0, DISPLAYED_UNDETERMINED, 0, 0]], dtype=np.int8)
    write_sample_phase(
        path,
        sites,
        positions[kept],
        calls,
        np.array([0, 0, 0, 1]),
        ["second", "first"],
        sample_rows=np.array([1, 0], dtype=np.int64),
        phase_breaks=[np.array([1], dtype=np.int64), np.empty(0, dtype=np.int64)],
        frame_undetermined=frames,
        synthetic=False,
        file_format=file_format,
    )
    return positions


@pytest.mark.parametrize(
    ("file_format", "offset", "index"),
    [("vcf", 0, ".tbi"), ("vcf", 1 << 29, ".csi"), ("bcf", 0, ".csi")],
)
def test_export_indexes_both_formats_and_round_trips_released_calls(tmp_path, file_format, offset, index):
    output = tmp_path / f"calls{vcf.suffix(file_format)}"
    staged = tmp_path / f"staged{vcf.suffix(file_format)}"
    positions = sample_export(staged, file_format, offset)
    names = vcf.place(staged, output, file_format=file_format, last_position=int(positions[-1]), index=True)
    assert names == [output.name, output.name + index]
    assert (tmp_path / names[1]).is_file() and not staged.exists()

    reader = VCF(str(output))
    try:
        assert reader.samples == ["second", "first"]
        rows = list(reader(f"chr1:{positions[0]}-{positions[-1]}"))
        assert [row.POS for row in rows] == positions.tolist()
        assert [(row.REF, row.ALT) for row in rows] == [("A", ["C"])] * 5
        assert rows[0].genotypes == [[0, 1, True], [1, 0, True]]
        assert rows[1].genotypes == [[0, 0, False], [1, 1, True]]
        assert rows[2].FILTER == "r5" and rows[2].genotypes == [[-1, -1, False]] * 2
        assert rows[3].genotypes == [[1, 0, True], [0, 1, True]]
        assert rows[4].genotypes == [[1, -1, True], [0, 0, True]]
        assert rows[0].format("PS").ravel().tolist() == [positions[0], positions[0]]
        assert rows[3].format("PS").ravel().tolist() == [positions[0], positions[3]]
        assert rows[4].format("PS").ravel().tolist() == [positions[4], positions[4]]
    finally:
        reader.close()


def test_index_publication_failure_keeps_the_previous_pair_readable(tmp_path, monkeypatch):
    final = tmp_path / "calls.vcf.gz"
    old_staging, new_staging = tmp_path / "first.vcf.gz", tmp_path / "second.vcf.gz"
    accepted = sample_export(old_staging, "vcf", 0)
    vcf.place(old_staging, final, file_format="vcf", last_position=int(accepted[-1]), index=True)
    original_data = final.read_bytes()
    old_index = tmp_path / "calls.vcf.gz.tbi"
    original_index = old_index.read_bytes()
    replacement = sample_export(new_staging, "vcf", 1 << 29)
    target = tmp_path / "calls.vcf.gz.csi"
    original_replace = Path.replace

    def fail_at_index_rename(path, to):
        # The data rename has happened and the existing TBI has been retired at this point.
        if to == target:
            assert final.read_bytes() != original_data
            assert not old_index.exists()
            raise OSError("fixture could not place the CSI index")
        return original_replace(path, to)

    monkeypatch.setattr(Path, "replace", fail_at_index_rename)
    with pytest.raises(OSError, match="could not place the CSI index"):
        vcf.place(new_staging, final, file_format="vcf", last_position=int(replacement[-1]), index=True)

    assert final.read_bytes() == original_data and old_index.read_bytes() == original_index
    assert not target.exists() and not new_staging.exists()
    assert {entry.name for entry in tmp_path.iterdir()} == {final.name, old_index.name, ".calls.vcf.gz.lock"}
    reader = VCF(str(final))
    try:
        assert [row.POS for row in reader("chr1:20-40")] == [20, 30, 40]
    finally:
        reader.close()
