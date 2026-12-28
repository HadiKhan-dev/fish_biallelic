"""Physical cuts and export counts from hand-written variant records."""

import gzip

import numpy as np
import pysam
import pytest
from pysam import bcftools

from haploom.genetic_map import load_map
from haploom.variants import Exclusions, _blocks, _open, _window, allele_totals, read_variants

HEADER = """##fileformat=VCFv4.3
##contig=<ID=x>
##contig=<ID=y,length=2147483647>
##FILTER=<ID=low,Description="Retain">
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Depths">
##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">
#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT z a b
"""
# The deletion at 2 overlaps every later query on x. Position 4 has just
# one SNP, while all three SNPs at 5 must disappear despite the indel.
ROWS = """x 1 . a g . low . GT:AD 0|0:2,. 1/1:.,5 0/1:0,0
x 2 . ACCTAGTAGGGG A . PASS . AD 7,6 . .
x 3 . T C,A . PASS . AD 1,2,0 . .
x 4 . C . . PASS . AD 1 . .
x 4 . G A . PASS . GT:AD 0/0:0,0 1/1:. 0/1:.,.
x 5 . A C . PASS . AD 1,0 . .
x 5 . TT T . PASS . AD 1,2 . .
x 5 . A T . PASS . AD 1,0 . .
x 5 . A G . PASS . AD 1,0 . .
x 6 . C G . PASS . GT 0/. 1|1 .
x 7 . C T . PASS . GT:AD 1/1:.,. .|0:. 1:.,.
x 8 . a t . PASS . AD . . .
x 9 . T G . PASS . GT:AD 0/1:.,0 1/1:. 0/0:.
x 10 . A G . PASS . AD 2147483647,1 2147483647,. .,2147483647
x 11 . T t . PASS . AD 0,0 . .
y 2147483647 . G C . PASS . AD 9,0 0,1 .
"""


def _file(tmp_path, suffix, rows=ROWS, *, header=HEADER):
    text = tmp_path / "hand.vcf"
    text.write_text((header + rows).replace(" ", "\t"))
    if suffix == ".vcf":
        return text
    path = text.with_suffix(suffix)
    if suffix == ".bcf":
        with pysam.VariantFile(text) as src, pysam.VariantFile(path, "wb", header=src.header) as dst:
            for record in src:  # Ordered stream of at most 16 fixture records.
                dst.write(record)
    else:
        pysam.tabix_compress(str(text), str(path))
    bcftools.index("--csi", str(path))
    return path


@pytest.fixture(scope="module", params=[".vcf.gz", ".bcf"])
def twin(tmp_path_factory, request):
    return _file(tmp_path_factory.mktemp("variant-twins"), request.param)


def _read(path, **kwargs):
    return list(read_variants(path, genetic_map=load_map(None, fallback_cm_per_mb=2), **kwargs))


def _positions(tmp_path, tokens):
    rows = "".join(f"x {token} . A T . PASS . AD {i},0 . .\n" for i, token in enumerate(tokens, 1))
    return _file(tmp_path, ".vcf.gz", rows, header=HEADER.replace("ID=x>", "ID=x,length=32>"))


@pytest.mark.parametrize("token", ["010", "0010", "008", "009", "1_0"])
def test_bad_pos_rejected_before_a_physical_cut_can_hide_it(tmp_path, token):
    path = _positions(tmp_path, ["1", token, "20"])
    # Tabix can put 010 at 8. A decimal start filter would then drop the
    # record from 1–8 without ever seeing it in 9–16.
    for options in ({}, {"indexed": True}, {"intervals": {"x": (1, 8)}}):
        with pytest.raises(ValueError, match="POS"):
            _read(path, block_sites=1, **options)
    with pytest.raises(ValueError, match="POS"):
        allele_totals(path, "x", [1, 20], indexed=True)


def test_unambiguous_pos_survives_chunking(tmp_path):
    path = _positions(tmp_path, ["1", "007", "8", "9", "+10", "11", "20"])
    (stream,) = _read(path)
    pieces = [_read(path, intervals={"x": span})[0] for span in ((1, 8), (9, 16), (17, 32))]
    assert stream.positions_bp.tolist() == [1, 7, 8, 9, 10, 11, 20]
    np.testing.assert_array_equal(np.concatenate([p.positions_bp for p in pieces]), stream.positions_bp)
    np.testing.assert_array_equal(np.concatenate([p.ad for p in pieces], axis=1), stream.ad)


def test_indexed_full_contigs_follow_request_and_match_the_stream(twin):
    stream_drops, indexed_drops = {}, {}
    names = ("y", "x")
    x, y = _read(twin, contigs=names, drops=stream_drops)
    yi, xi = _read(twin, contigs=names, drops=indexed_drops, indexed=True)
    assert stream_drops == indexed_drops == {"x": Exclusions(4, 1, 3), "y": Exclusions()}
    assert x.contig == xi.contig == "x" and y.contig == yi.contig == "y"
    assert x.samples == xi.samples == y.samples == yi.samples == ("z", "a", "b")
    assert x.positions_bp.tolist() == xi.positions_bp.tolist() == [1, 4, 6, 7, 8, 9, 10]
    assert y.positions_bp.tolist() == yi.positions_bp.tolist() == [2147483647]
    assert x.ref == xi.ref == "AGCCATA" and x.alt == xi.alt == "GAGTTGG"
    np.testing.assert_array_equal(x.ad, xi.ad)
    np.testing.assert_array_equal(y.ad, yi.ad)
    np.testing.assert_array_equal(x.ad[:, 0], [[2, -1], [-1, 5], [0, 0]])
    np.testing.assert_array_equal(x.ad[:, 1], [[0, 0], [-1, -1], [-1, -1]])
    assert (x.ad[:, 2:5] == -1).all()  # GT-only and all-missing stay missing.
    np.testing.assert_array_equal(x.ad[:, 5], [[-1, 0], [-1, -1], [-1, -1]])


def test_inclusive_starts_ignore_external_overlaps_and_keep_the_incoming_gap(twin):
    drops = {}
    a, b, c = _read(twin, intervals={"y": (2147483647, 2147483647), "x": (4, 7)},
                    drops=drops, block_sites=2)
    assert a.contig == "y" and a.positions_bp.tolist() == [2147483647]
    assert b.positions_bp.tolist() == [4, 6] and c.positions_bp.tolist() == [7]
    assert b.previous_bp is None and c.previous_bp == 6
    assert b.fallback_bp.tolist() == [2] and c.fallback_bp.tolist() == [1]
    assert drops == {"y": Exclusions(), "x": Exclusions(2, 0, 3)}


def test_worker_continuations_count_only_consumed_starts_and_empty_suffix(twin):
    working = load_map(None, fallback_cm_per_mb=2)
    with _open(twin, indexed=True) as reader:
        def packet(first, end, width):
            drops = Exclusions()
            records = _window(reader, "x", first, end)
            block = next(_blocks("x", records, tuple(reader.samples), working, width, drops=drops), None)
            return ([] if block is None else block.positions_bp.tolist()), drops

        assert packet(1, 11, 2) == ([1, 4], Exclusions(2, 1, 0))
        assert packet(5, 5, 2) == ([], Exclusions(1, 0, 3))
        assert packet(6, 11, 5) == ([6, 7, 8, 9, 10], Exclusions())
        assert packet(11, 11, 1) == ([], Exclusions(1, 0, 0))


def test_earlier_long_overlap_does_not_own_the_new_window(twin):
    with _open(twin, indexed=True) as reader:
        # The deletion at 2 spans both windows, but only x:6 belongs here.
        assert [r.start + 1 for r in _window(reader, "x", 6, 6)] == [6]


@pytest.mark.parametrize("ambiguous", [
    "GT:AD:AD 0/0:.:5,2 1/1:.:0,3 ./.:.:.",
    "GT:GT 0/0:1/1 0/1:1/1 ./.:0/0",
])
@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
def test_repeated_format_key_cannot_drop_evidence(tmp_path, ambiguous, tie, indexed):
    rows = f"x 1 . A C . PASS . {ambiguous}\n"
    if tie:
        rows += "x 1 . G T . PASS . AD 5,1 0,1 1,1\n"
    path = _file(tmp_path, ".vcf.gz", rows + "x 2 . A T . PASS . AD 0,1 2,3 .\n")
    with pytest.raises(ValueError, match="FORMAT"):
        _read(path, indexed=indexed)
    with pytest.raises(ValueError, match="FORMAT"):
        allele_totals(path, "x", [2 if tie else 1], indexed=indexed)


@pytest.mark.parametrize(("kind", "indexed"), [
    ("vcf", False), ("gzip", False), ("bgzf", False), ("bgzf", True),
    ("raw-bcf", False), ("bcf", False), ("bcf", True),
])
def test_numeric_gt_labels_and_partial_calls(tmp_path, kind, indexed):
    rows = """x 1 . A C . PASS . GT 00/01 1|00 .
x 2 . C A . PASS . GT:AD ./01:. 00:. 01|.:.,.
x 3 . T C . PASS . AD 4,. 0,0 .,7
"""
    if kind in ("vcf", "gzip"):
        path = _file(tmp_path, ".vcf", rows)
        if kind == "gzip":
            stream = path.with_suffix(".gzip")
            stream.write_bytes(gzip.compress(path.read_bytes()))
            path = stream
    else:
        path = _file(tmp_path, ".vcf.gz" if kind == "bgzf" else ".bcf", rows)
        if kind == "raw-bcf":
            stream = path.with_suffix(".raw")
            stream.write_bytes(gzip.decompress(path.read_bytes()))
            path = stream
    (block,) = _read(path, indexed=indexed)
    assert block.ad[:, 2].tolist() == [[4, -1], [0, 0], [-1, 7]]
    totals = allele_totals(path, "x", [1, 2], indexed=indexed)
    assert totals.ref.tolist() == [2, 1] and totals.alt.tolist() == [2, 2]
    assert totals.source.tolist() == ["GT", "GT"]


@pytest.mark.parametrize(("version", "suffix"), [("4.4", ".vcf"), ("4.5", ".vcf.gz"), ("4.3", ".bcf")])
def test_phase_before_first_allele_leaves_gt_export_unchanged(tmp_path, version, suffix):
    # Encode the same allele list in BCF using ordinary between-allele separators.
    calls = "0/1 1|0 0|." if suffix == ".bcf" else "/0/1 |1|0 /0|."
    rows = f"x 1 . A C . PASS . GT {calls}\nx 2 . T C . PASS . GT:AD 0|1:.,0 1|1:. 0/1:.\n"
    path = _file(tmp_path, suffix, rows, header=HEADER.replace("VCFv4.3", f"VCFv{version}"))
    indexed = suffix != ".vcf"
    (block,) = _read(path, indexed=indexed)
    assert (block.ad[:, 0] == -1).all()
    totals = allele_totals(path, "x", [1], indexed=indexed)
    assert totals.ref.tolist() == [3] and totals.alt.tolist() == [2]
    subset = allele_totals(path, "x", [1, 2], ["b", "a"], indexed=indexed)
    assert subset.source.tolist() == ["GT", "AD"]
    assert subset.ref.tolist() == [2, 0] and subset.alt.tolist() == [1, 0]


@pytest.mark.parametrize("bad", [
    "0/02", "0/A", "0/", "-1", "/", "||0", "|/0", "/0//1", "0|/1", "0||1", "|0|1|", "/0/1/",
])
def test_only_consumed_gt_must_name_a_valid_allele(tmp_path, bad):
    rows = f"x 1 . A C . PASS . GT {bad} 0/1 .\nx 2 . G T . PASS . GT:AD {bad}:3,0 1/1:. .\n"
    path = _file(tmp_path, ".vcf.gz", rows)
    assert allele_totals(path, "x", [2], indexed=True).ref.tolist() == [3]
    assert allele_totals(path, "x", [1], ["a"], indexed=True).alt.tolist() == [1]
    with pytest.raises(ValueError, match="GT"):
        allele_totals(path, "x", [1], indexed=True)


def test_utf8_and_crlf_do_not_change_final_sample(tmp_path):
    header = HEADER.replace("#CHROM", '##FORMAT=<ID=FT,Number=1,Type=String,Description="Qualité">\n#CHROM')
    rows = "x 1 . A T . PASS . FT:AD prêt:4,1 . ą:.,7\nx 2 . C G . PASS . GT 0/1 . 01|0\n"
    raw = tmp_path / "utf8.vcf"
    raw.write_bytes((header + rows).replace(" ", "\t").replace("\n", "\r\n").encode())
    packed = pysam.tabix_index(str(raw), preset="vcf", keep_original=True)
    for path, indexed in ((raw, False), (packed, True)):
        (block,) = _read(path, indexed=indexed)
        assert block.ad[:, 0].tolist() == [[4, 1], [-1, -1], [-1, 7]]
        totals = allele_totals(path, "x", [2], indexed=indexed)
        assert totals.ref.tolist() == totals.alt.tolist() == [2]


@pytest.mark.parametrize("indexed", [False, True])
def test_export_source_decided_before_subset_and_exact_totals_in_request_order(twin, indexed):
    # At x:4 and x:9 sample a has GT=1/1 but sample z has 0,0 and .,0.
    # At x:7 the dot in .|0 is missing, its called REF allele must count once.
    positions = [10, 9, 8, 7, 6, 4, 1, 7]
    totals = allele_totals(twin, "x", positions, indexed=indexed)
    assert totals.ref.dtype == totals.alt.dtype == np.int64
    assert totals.ref.tolist() == [4294967294, 0, 0, 1, 1, 0, 2, 1]
    assert totals.alt.tolist() == [2147483648, 0, 0, 3, 2, 0, 5, 3]
    assert totals.source.tolist() == ["AD", "AD", "GT", "GT", "GT", "AD", "AD", "GT"]
    subset = allele_totals(twin, "x", positions, ["a"], indexed=indexed)
    assert subset.source.tolist() == totals.source.tolist()
    assert subset.ref.tolist() == [2147483647, 0, 0, 1, 0, 0, 0, 1]
    assert subset.alt.tolist() == [0, 0, 0, 0, 2, 0, 5, 0]


def test_sample_permutation_and_allele_exchange_transform_both_sources(tmp_path):
    # Rename and reorder z,a,b to c(b),d(z),e(a). Exchange REF and ALT.
    recoded = """x 1 . G A . PASS . GT:AD 0/1:0,0 1|1:.,2 0/0:5,.
x 7 . T C . PASS . GT 0 0/0 .|1
"""
    path = tmp_path / "recoded.vcf"
    path.write_text((HEADER.replace("z a b", "c d e") + recoded).replace(" ", "\t"))
    (block,) = _read(path)
    assert block.samples == ("c", "d", "e")
    np.testing.assert_array_equal(block.ad[[1, 2, 0], 0, ::-1], [[2, -1], [-1, 5], [0, 0]])
    totals = allele_totals(path, "x", [1, 7], ["e", "d"])
    assert totals.source.tolist() == ["AD", "GT"]
    assert totals.ref.tolist() == [5, 2] and totals.alt.tolist() == [2, 1]


@pytest.mark.parametrize("suffix", [".vcf", ".vcf.gz", ".bcf"])
def test_bad_depth_in_unselected_sample_on_duplicate_still_rejected(tmp_path, suffix):
    path = _file(tmp_path, suffix, ROWS.replace("A T . PASS . AD 1,0 . .", "A T . PASS . AD 1,0 . 3"))
    indexed = suffix != ".vcf"
    with pytest.raises(ValueError, match="x:5.*AD"):
        _read(path, indexed=indexed)
    with pytest.raises(ValueError, match="x:5.*AD"):
        allele_totals(path, "x", [7], ["a"], indexed=indexed)


@pytest.mark.parametrize("row", [
    "x -2 . C A . PASS . AD 2,. .,0 .", "x 0 . C A . PASS . AD 2,. .,0 .",
    "x 2 . C A . PASS . AD 2,. .,0", "x 2 . C A . PASS . AD 2.5,4 .,0 .",
    "x 2 . C A . PASS .", "x 2 . C A . PASS . AD 2,. .,0 . 0,0",
])
def test_index_does_not_certify_a_well_formed_record(tmp_path, row):
    # The Tabix index can be built before any sample column is parsed.
    path = _file(tmp_path, ".vcf.gz", row + "\nx 3 . G C . PASS . AD 1,0 2,2 .\n")
    with pytest.raises(ValueError):
        _read(path, indexed=True)


def test_truly_empty_format_has_no_called_alleles(tmp_path):
    path = _file(tmp_path, ".vcf.gz", "x 1 . A T . PASS . . . . .\n")
    totals = allele_totals(path, "x", [1], indexed=True)
    assert totals.ref.tolist() == totals.alt.tolist() == [0]
    assert totals.source.tolist() == ["GT"]


def test_tabix_fields_stop_at_colon_tab_and_end_of_row(tmp_path):
    rows = """x 1 . C T . PASS . GT:AD:DP 0/1:+23,.:23 0/1:.,0:0 1/1:.:99
x 2 . T A . PASS . GT:DP:AD 0/1:7 1/0 0/1:4:0,4
x 3 . G A . PASS . AD:DP 7,.:7 .:0 .,1:1
x 4 . T G . PASS . GT:DP:AD 0|1 . ./1:8
x 5 . A G . PASS . AD +2147483647,+0 . 0,2147483647
"""
    raw = _file(tmp_path, ".vcf", rows)
    path = pysam.tabix_index(str(raw), preset="vcf", keep_original=True)
    (block,) = _read(path, indexed=True)
    missing, limit = [-1, -1], 2**31 - 1
    np.testing.assert_array_equal(block.ad, [
        [[23, -1], missing, [7, -1], missing, [limit, 0]],
        [[-1, 0], missing, missing, missing, missing],
        [missing, [0, 4], [-1, 1], missing, [0, limit]],
    ])
    # The last field can be omitted per sample. DP alone cannot supply AD.
    totals = allele_totals(path, "x", [2, 4], indexed=True)
    assert totals.ref.tolist() == [0, 1] and totals.alt.tolist() == [4, 2]
    assert totals.source.tolist() == ["AD", "GT"]


@pytest.mark.parametrize("bad", [
    "", "1", "+,0", "-1,0", "1,-2", "1,", ",1", "1,0,1", "1,2x", "2147483648,0", ".,18446744073709551616",
])
def test_tabix_rejects_empty_internal_or_malformed_depth(tmp_path, bad):
    row = f"x 1 . C A . PASS . GT:AD:DP 0/1:2,2:4 1/1:{bad}:3 0/1:2,2:4\n"
    with pytest.raises(ValueError, match="x:1.*AD"):
        _read(_file(tmp_path, ".vcf.gz", row), indexed=True)


@pytest.mark.parametrize("query", [
    {"contigs": ["unknown"], "indexed": True}, {"contigs": [], "indexed": True},
    {"intervals": {}}, {"intervals": {"x": (2, 1)}}, {"intervals": {"x": (0, 1)}},
    {"intervals": {"x": (1, True)}}, {"intervals": {"x": (1.0, 4)}},
    {"intervals": {"x": (1,)}}, {"intervals": {"x": (1, 4)}, "contigs": ["x"]},
    {"intervals": {"x": (5, 5)}}, {"intervals": {"x": (50, 60)}},
])
def test_invalid_or_empty_indexed_selection(twin, query):
    with pytest.raises(ValueError):
        _read(twin, **query)


def test_no_index_missing_sample_and_excluded_site(tmp_path):
    path = _file(tmp_path, ".vcf")
    with pytest.raises(ValueError, match="indexed"):
        _read(path, indexed=True)
    with pytest.raises(ValueError, match="sample"):
        allele_totals(path, "x", [1], ["missing"])
    with pytest.raises(ValueError, match="x:5"):
        allele_totals(path, "x", [5])
    with pytest.raises(ValueError):
        allele_totals(path, "x", [1, -2])
