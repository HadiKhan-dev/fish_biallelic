"""A failed read must not be mistaken for a shorter, complete experiment."""

import subprocess
import sys
from pathlib import Path

import pysam
import pytest

from haploom.genetic_map import load_map
from haploom.variants import read_variants

HEADER = """##fileformat=VCFv4.3
##contig=<ID=x>
##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">
#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT s1 s2
"""
FIRST = "x 1 . A T . PASS . AD 0,2 1,0\n"
SECOND = "x 2 . G C . PASS . AD 1,0 0,0\n"


def _input(tmp_path, last=SECOND, header=HEADER):
    path = tmp_path / "test.vcf"
    path.write_text((header + FIRST + last).replace(" ", "\t"))
    return path


def _read(path):
    return list(read_variants(path, genetic_map=load_map(None, fallback_cm_per_mb=1), block_sites=1))


@pytest.mark.parametrize("mode", ["wz", "wb"])
def test_eof_marker_required_for_block_compressed_input(tmp_path, mode):
    path = _input(tmp_path)
    compressed = tmp_path / ("two.bcf" if mode == "wb" else "two.vcf.gz")
    with pysam.VariantFile(path) as source, pysam.VariantFile(compressed, mode, header=source.header) as out:
        for record in source:
            out.write(record)
    assert [block.positions_bp.item() for block in _read(compressed)] == [1, 2]
    # Losing the last BGZF member is indistinguishable from losing whole
    # additional record blocks. An intact first block cannot prove completion.
    cut = tmp_path / "cut"
    cut.write_bytes(compressed.read_bytes()[:-28])
    with pytest.raises(ValueError, match="truncated"):
        _read(cut)


@pytest.mark.parametrize("last", [
    SECOND.rstrip(), "x 2 . G C . PASS .\n", "x 2 . G C . PASS . AD\n",
    "x 2 . G C . PASS . AD 0.3,4 1,1\n", "x 2 . G C . PASS . AD 1,0\n",
])
def test_incomplete_or_malformed_last_record(tmp_path, last):
    with pytest.raises(ValueError):
        _read(_input(tmp_path, last))


def test_empty_format_with_sample_columns_is_missing(tmp_path):
    first, second = _read(_input(tmp_path, "x 2 . G C . PASS . . . .\n"))
    assert first.ad.tolist() == [[[0, 2]], [[1, 0]]]
    assert second.ad.tolist() == [[[-1, -1]], [[-1, -1]]]


def test_duplicate_sample_header(tmp_path):
    with pytest.raises(ValueError):
        _read(_input(tmp_path, header=HEADER.replace("s1 s2", "s1 s1")))


def test_import_respects_numpy_error_policy():
    # Use a fresh process because cyvcf2 runs its setup on first import.
    subprocess.run(
        [sys.executable, "-c", "import numpy as np; np.seterr(invalid='raise'); "
         "import haploom.variants; assert np.geterr()['invalid'] == 'raise'"],
        cwd=Path(__file__).resolve().parents[2], timeout=10, check=True,
    )


def test_wide_text_coordinate_cannot_wrap_to_an_earlier_marker(tmp_path):
    # The low 32 bits of the two positions agree. Narrowing before duplicate
    # detection removes both markers, including the real position 99.
    path = _input(tmp_path)
    path.write_text(path.read_text().replace("x\t1\t", "x\t99\t").replace("x\t2\t", "x\t4294967395\t"))
    first, second = _read(path)
    assert first.positions_bp.tolist() == [99]
    assert second.positions_bp.tolist() == [4294967395]
    assert second.fallback_bp.tolist() == [2**32]


def test_ad_without_type_cannot_establish_integer_counts(tmp_path):
    with pytest.raises(ValueError, match="integer FORMAT/AD"):
        _read(_input(tmp_path, header=HEADER.replace("Type=Integer,", "")))


def test_undeclared_contig_cannot_be_added_midstream(tmp_path):
    # An HTS reader may silently extend its own header while decoding this line.
    with pytest.raises(ValueError, match="missing from header"):
        _read(_input(tmp_path, SECOND.replace("x 2", "new 2")))
