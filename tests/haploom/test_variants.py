"""Literal external observations, independently recoded samples and hand-integrated map gaps."""

from itertools import groupby

import numpy as np
import pysam
import pytest

from haploom.genetic_map import load_map
from haploom.variants import read_variants

HEADER = """##fileformat=VCFv4.3
##contig=<ID=z,length=10000000>
##contig=<ID=u,length=4000000>
##contig=<ID=ghost,length=10000000>
##FILTER=<ID=lowq,Description="Low quality">
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">
"""
SAMPLES = ("z9", "a0", "m5", "B1")
ORIGINAL = """z 1000000 . A C . PASS . AD 9,1 0,0 . 3,7
z 3000000 . T G . PASS . AD 0,5 4,0 1,1 .,.
z 4000000 . G A . PASS . AD 5,2 2,6 1,1 8,0
z 6000000 . C T . PASS . AD . . . .
z 8000000 . C A . PASS . AD 70000,3 0,1 6,0 4,3
z 10000000 . A G . PASS . AD 0,0 0,0 0,0 0,0
u 1000000 . T A . PASS . AD .,. 11,0 0,9 2,8
u 4000000 . A T . PASS . AD 2,0 3,4 5,7 1,6
"""
# Columns [2,0,3,1] renamed. Swap REF and ALT only on z at 1 and 8 Mb.
RECODED = """z 1000000 . C A . PASS . AD . 1,9 7,3 0,0
z 3000000 . T G . PASS . AD 1,1 0,5 .,. 4,0
z 4000000 . G A . PASS . AD 1,1 5,2 8,0 2,6
z 6000000 . C T . PASS . AD . . . .
z 8000000 . A C . PASS . AD 0,6 3,70000 3,4 1,0
z 10000000 . A G . PASS . AD 0,0 0,0 0,0 0,0
u 1000000 . T A . PASS . AD 0,9 .,. 2,8 11,0
u 4000000 . A T . PASS . AD 5,7 2,0 1,6 3,4
"""
# In original sample order, with the last two columns on a different contig.
EXPECTED = np.array([
    [[9, 1], [0, 5], [5, 2], [-1, -1], [70000, 3], [0, 0], [-1, -1], [2, 0]],
    [[0, 0], [4, 0], [2, 6], [-1, -1], [0, 1], [0, 0], [11, 0], [3, 4]],
    [[-1, -1], [1, 1], [1, 1], [-1, -1], [6, 0], [0, 0], [0, 9], [5, 7]],
    [[3, 7], [-1, -1], [8, 0], [-1, -1], [4, 3], [0, 0], [2, 8], [1, 6]],
])


def _file(tmp_path, rows, *, samples=SAMPLES, bcf=False, header=HEADER):
    columns = "#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT " + " ".join(samples)
    path = tmp_path / "hand.vcf"
    path.write_text(header + (columns + "\n" + rows).replace(" ", "\t"))
    if not bcf:
        return path
    binary = path.with_suffix(".bcf")
    # One ordered stream per fixture, at most nine records.
    with pysam.VariantFile(path) as source, pysam.VariantFile(binary, "wb", header=source.header) as output:
        for record in source:
            output.write(record)
    return binary


def _map(tmp_path, name="z"):
    path = tmp_path / "working.tsv"
    path.write_text(
        "chromosome position_bp map_cm\n"
        f"{name} 2000000 4\n{name} 4000000 10\n{name} 6000000 10\n{name} 9000000 13\n"
    )
    return load_map(path, fallback_cm_per_mb=2.5)


def _check_axis(blocks, sites, ref, alt, gaps, uncovered):
    # The first gap in each later block must link back to the previous block of this contig.
    start = 0
    for block in blocks:
        stop = start + len(block.positions_bp)
        assert block.previous_bp == (sites[start - 1] if start else None)
        np.testing.assert_array_equal(block.positions_bp, sites[start:stop])
        assert "".join(block.ref) == ref[start:stop]
        assert "".join(block.alt) == alt[start:stop]
        assert block.ad.shape == (4, stop - start, 2) and block.ad.dtype.kind == "i"
        span = slice(max(0, start - 1), stop - 1)
        np.testing.assert_array_equal(block.fallback_bp, uncovered[span])
        # Sign is a discrete quantity. In particular, a tiny positive gap would erase the plateau.
        np.testing.assert_array_equal(np.sign(block.intervals_morgans), np.sign(gaps[span]))
        # Above rounding drift, below a one-base displacement at these slope changes.
        np.testing.assert_allclose(block.intervals_morgans, gaps[span], rtol=1e-9, atol=1e-10)
        start = stop
    assert start == len(sites)


@pytest.mark.parametrize("bcf", [False, True])
@pytest.mark.parametrize("recoded", [False, True])
@pytest.mark.parametrize("block_sites", [1, 3, 256])
def test_hand_observations_and_working_map_across_block_boundaries(tmp_path, bcf, recoded, block_sites):
    names = ("f0", "b3", "x1", "A2") if recoded else SAMPLES
    path = _file(tmp_path, RECODED if recoded else ORIGINAL, samples=names, bcf=bcf)
    blocks = list(read_variants(path, genetic_map=_map(tmp_path), block_sites=block_sites))
    assert all(b.samples == names and 0 < len(b.positions_bp) <= block_sites for b in blocks)
    groups = [(name, list(group)) for name, group in groupby(blocks, key=lambda b: b.contig)]
    assert [name for name, _ in groups] == ["z", "u"]
    # Between knots the slopes are 3, 0 and 1 cM/Mb, with 2.5 on the two tails.
    _check_axis(
        groups[0][1], [1000000, 3000000, 4000000, 6000000, 8000000, 10000000],
        "CTGCAA" if recoded else "ATGCCA", "AGATCG" if recoded else "CGATAG",
        [.055, .03, 0, .02, .035], [1000000, 0, 0, 0, 1000000],
    )
    _check_axis(groups[1][1], [1000000, 4000000], "TA", "AT", [.075], [3000000])
    ad = np.concatenate([b.ad for b in blocks], axis=1)
    if recoded:
        ad = ad[[1, 3, 0, 2]]
        ad[:, [0, 4]] = ad[:, [0, 4], ::-1]
    np.testing.assert_array_equal(ad, EXPECTED)


@pytest.mark.parametrize("bcf", [False, True])
def test_partial_absent_and_observed_zero_ad_are_distinct(tmp_path, bcf):
    rows = """z 1 . a c . lowq . GT:AD 0/0:7,. 1/1:.,7 0/1:0,0 ./.:9,1
z 2 . C A . PASS . GT:AD 1/1:.,7 0/0:7,. 0/1:0,0 ./.:1,9
z 3 . A G . PASS . GT 0/0 1/1 1/0 ./.
z 4 . T C . PASS . AD .,. .,. .,. .,.
"""
    path = _file(tmp_path, rows, bcf=bcf)
    blocks = list(read_variants(path, genetic_map=_map(tmp_path)))
    ad = np.concatenate([b.ad for b in blocks], axis=1)
    np.testing.assert_array_equal(ad[:, 0], [[7, -1], [-1, 7], [0, 0], [9, 1]])
    np.testing.assert_array_equal(ad[:, 1], ad[:, 0, ::-1])
    np.testing.assert_array_equal(ad[:, 2:], np.full((4, 2, 2), -1))
    assert "".join("".join(b.ref) for b in blocks) == "ACAT"
    assert "".join("".join(b.alt) for b in blocks) == "CAGC"


@pytest.mark.parametrize("bcf", [False, True])
def test_maximum_integer_depth_and_one_column_missing_record(tmp_path, bcf):
    # A pair may have a total above signed int32 even when both depths fit.
    rows = """z 1 . A C . PASS . AD 2147483647,1 0,2147483647 2147483647,. .,2147483647
z 2 . G T . PASS . AD . . . .
"""
    path = _file(tmp_path, rows, bcf=bcf)
    blocks = list(read_variants(path, genetic_map=_map(tmp_path)))
    maximum = 2**31 - 1
    ad = np.concatenate([b.ad for b in blocks], axis=1)
    np.testing.assert_array_equal(ad[:, 0], [[maximum, 1], [0, maximum], [maximum, -1], [-1, maximum]])
    np.testing.assert_array_equal(ad[:, 1:], np.full((4, 1, 2), -1))


@pytest.mark.parametrize("bcf", [False, True])
def test_one_column_ad_requires_every_sample_to_be_missing(tmp_path, bcf):
    # No full pair to force padding. The observed scalar zero still lacks an ALT component.
    path = _file(tmp_path, "z 1 . A C . PASS . AD . . 0 .\n", bcf=bcf)
    working = _map(tmp_path)
    with pytest.raises(ValueError):
        list(read_variants(path, genetic_map=working))


@pytest.mark.parametrize("second_gt", ["0|1", "1|0"])
def test_balanced_depths_cannot_disclose_phase(tmp_path, second_gt):
    # One read from each copy gives identical AD for both 00+11 and 01+10.
    rows = f"z 1 . A C . PASS . GT:AD 0|1:1,1\nz 2 . A G . PASS . GT:AD {second_gt}:1,1\n"
    path = _file(tmp_path, rows, samples=("one",))
    blocks = list(read_variants(path, genetic_map=_map(tmp_path)))
    np.testing.assert_array_equal(np.concatenate([b.ad for b in blocks], axis=1), [[[1, 1], [1, 1]]])


def test_unmapped_first_contig_is_valid_and_selection_uses_only_emitted_contigs(tmp_path):
    z, u = ORIGINAL.split("u 1000000")
    path = _file(tmp_path, "u 1000000" + u + z)
    working = _map(tmp_path)
    blocks = list(read_variants(path, genetic_map=working, block_sites=1))
    assert [b.contig for b in blocks] == ["u"] * 2 + ["z"] * 6
    selected = list(read_variants(path, genetic_map=working, contigs=("z",)))
    assert all(b.contig == "z" for b in selected)
    np.testing.assert_array_equal(np.concatenate([b.ad for b in selected], axis=1), EXPECTED[:, :6])
    with pytest.raises(ValueError):
        list(read_variants(path, genetic_map=working, contigs=("u",)))
    with pytest.raises(ValueError):
        list(read_variants(path, genetic_map=working, contigs=("z", "ghost")))
    # With no supplied knots there is no overlap to require. At 1 cM/Mb, u spans .03 M.
    constant = load_map(None, fallback_cm_per_mb=1)
    selected = list(read_variants(path, genetic_map=constant, contigs=("u",)))
    _check_axis(selected, [1000000, 4000000], "TA", "AT", [.03], [3000000])


@pytest.mark.parametrize("name", ["ghost", "Z"])
def test_header_only_and_case_mismatched_map_names_do_not_count(tmp_path, name):
    path = _file(tmp_path, ORIGINAL)
    working = _map(tmp_path, name)
    with pytest.raises(ValueError):
        list(read_variants(path, genetic_map=working, block_sites=1))


@pytest.mark.parametrize("bcf", [False, True])
def test_admit_only_distinct_single_acgt_bases_after_case_folding(tmp_path, bcf):
    rows = """z 1 . t C . PASS . AD 1,0
z 2 . A a . PASS . AD 2,0
z 3 . g G . PASS . AD 3,0
z 4 . N A . PASS . AD 4,0
z 5 . t n . PASS . AD 5,0
z 6 . G * . PASS . AD 6,0
z 7 . tg t . PASS . AD 7,0
z 8 . a T . PASS . AD 8,0
"""
    path = _file(tmp_path, rows, samples=("one",), bcf=bcf)
    blocks = list(read_variants(path, genetic_map=_map(tmp_path)))
    np.testing.assert_array_equal(np.concatenate([b.positions_bp for b in blocks]), [1, 8])
    np.testing.assert_array_equal(np.concatenate([b.ad for b in blocks], axis=1), [[[1, 0], [8, 0]]])
    assert "".join("".join(b.ref) for b in blocks) == "TA"
    assert "".join("".join(b.alt) for b in blocks) == "CT"


@pytest.mark.parametrize("bcf", [False, True])
def test_remove_all_duplicate_snps_but_only_after_admission(tmp_path, bcf):
    rows = """z 1 . A C . PASS . AD 9,1
z 2 . G A . PASS . AD 1,2
z 2 . G T . PASS . AD 3,4
z 2 . G C . PASS . AD 5,6
z 3 . T TC . PASS . AD 2,1
z 4 . T A,C . PASS . AD 1,2,3
z 4 . T G . PASS . AD 0,7
z 5 . C T . PASS . AD 1,1
z 5 . C T . PASS . AD 1,1
"""
    path = _file(tmp_path, rows, samples=("one",), bcf=bcf)
    blocks = list(read_variants(path, genetic_map=_map(tmp_path), block_sites=1))
    np.testing.assert_array_equal(np.concatenate([b.positions_bp for b in blocks]), [1, 4])
    np.testing.assert_array_equal(np.concatenate([b.ad for b in blocks], axis=1), [[[9, 1], [0, 7]]])
    assert blocks[1].previous_bp == 1
    np.testing.assert_array_equal(blocks[1].fallback_bp, [3])


@pytest.mark.parametrize("bcf", [False, True])
@pytest.mark.parametrize("bad", ["7", "1,2,3", "-1,5", "0,-4"])
@pytest.mark.parametrize("duplicate", [False, True])
def test_invalid_depth_among_valid_pairs_even_on_a_duplicate(tmp_path, bcf, bad, duplicate):
    rows = "z 1 . A C . PASS . AD 1,2 3,4 5,6 7,8\n"
    if duplicate:
        rows += "z 2 . G T . PASS . AD 1,2 3,4 5,6 7,8\n"
    rows += f"z 2 . G A . PASS . AD 1,2 {bad} 5,6 7,8\n"
    path = _file(tmp_path, rows, bcf=bcf)
    working = _map(tmp_path)
    with pytest.raises(ValueError):
        list(read_variants(path, genetic_map=working, block_sites=1))


@pytest.mark.parametrize("middle", ["z 3", "u 1"])
def test_reject_unsorted_or_revisited_contig(tmp_path, middle):
    rows = f"z 1 . A C . PASS . AD 1,2\n{middle} . G A . PASS . AD 3,4\nz 2 . T C . PASS . AD 5,6\n"
    path = _file(tmp_path, rows, samples=("one",))
    working = _map(tmp_path)
    with pytest.raises(ValueError):
        list(read_variants(path, genetic_map=working, block_sites=1))


@pytest.mark.parametrize("declared", [False, True])
def test_ad_header_required_and_must_declare_integers(tmp_path, declared):
    if declared:
        header = HEADER.replace("Type=Integer", "Type=String")
        rows = "z 1 . A C . PASS . AD 1,0\n"
    else:
        header = HEADER.split("##FORMAT=<ID=AD")[0]
        rows = "z 1 . A C . PASS . GT 0/0\n"
    path = _file(tmp_path, rows, samples=("one",), header=header)
    working = _map(tmp_path)
    with pytest.raises(ValueError):
        list(read_variants(path, genetic_map=working))
