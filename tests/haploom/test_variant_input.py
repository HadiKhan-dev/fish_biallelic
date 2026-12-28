"""Preserve source fields, declared axes and record coverage through import."""

import gzip
from pathlib import Path

import pysam
import pytest
from pysam import bcftools

from haploom.genetic_map import load_map
from haploom.scenario import read_run_config, read_scenario, write_example
from haploom.variant_input import freeze_variants, header, indexed_bounds
from haploom.variants import read_variants

_HEADER = """##fileformat=VCFv4.3
##contig=<ID=z,length=19>
##contig=<ID=u>
##contig=<ID=empty,length=42>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Depths">
#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT z9 a1 m
"""
_ROWS = """z 1 . A C . PASS . GT:AD 0/0:7,. 0/1:.,9 1/1:0,0
z 38 . G T . PASS . AD 2147483647,0 . .,.
u 2 . T G . PASS . AD . 9,1 .
u 600001 . C A . PASS . GT 0/0 1|1 0/.
"""


def _raw(root, rows=_ROWS, declaration=_HEADER):
    path = root / "reads.vcf"
    path.write_text((declaration + rows).replace(" ", "\t"))
    return path


def _encode(path, kind):
    if kind == "vcf":
        return path
    if kind == "gzip":
        dest = path.with_suffix(".gzip")
        dest.write_bytes(gzip.compress(path.read_bytes()))
        return dest
    if kind == "bgzf":
        dest = path.with_suffix(".vcf.gz")
        pysam.tabix_compress(str(path), str(dest))
        return dest
    dest = path.with_suffix(".bcf")
    with pysam.VariantFile(path) as source, pysam.VariantFile(dest, "wb", header=source.header) as output:
        for record in source:  # One ordered stream of at most four fixture records.
            output.write(record)
    if kind == "raw-bcf":
        raw = path.with_suffix(".uncompressed")
        raw.write_bytes(gzip.decompress(dest.read_bytes()))
        return raw
    return dest


def _freeze(path, threads=1, *, verbatim=False):
    stage = path.parent / "private"
    stage.mkdir()
    filename, exact = freeze_variants(path, stage, threads)
    assert exact is verbatim
    return stage / filename


def test_external_toml_uses_scenario_paths_and_limits_without_opening_a_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "inputs"
    root.mkdir()
    config = root / "analysis.toml"
    config.write_text('''[input]
kind = "vcf"
vcf = "source with spaces.bcf"
contigs = ["u", "z"]
[genetic_map]
file = { z = "z.map" }
rate_cm_per_mb = 0
[execution]
cores = "auto"
memory_limit = "1.5 GiB"
''')
    settings = read_run_config(config)
    assert settings["input"] == dict(kind="vcf", vcf=str(root / "source with spaces.bcf"), contigs=["u", "z"])
    assert settings["genetic_map"] == dict(file={"z": str(root / "z.map")}, rate_cm_per_mb=0)
    assert settings["execution"] == {"memory_limit": 3 << 29}
    with pytest.raises(ValueError, match="simulation"):
        read_scenario(config)
    config.write_text('[input]\nkind = "vcf"\nvcf = "reads.vcf"\n')
    assert "contigs" not in read_run_config(config)["input"]
    _raw(root)
    _raw(tmp_path)
    with pytest.raises(ValueError, match="ambiguous"):
        read_run_config(config)
    example = write_example(tmp_path / "simulation")
    assert read_run_config(example) == read_scenario(example)  # Same values parsed directly from TOML.


@pytest.mark.parametrize("extra", [
    "", 'vcf = ""', 'vcf = 2', 'vcf = "x"\n[simulation]', 'vcf = "x"\ncontigs = []',
    'vcf = "x"\ncontigs = ["a", "a"]', 'vcf = "x"\ncontigs = "a"', 'vcf = "x"\ncontigs = [1]',
])
def test_bad_external_declaration(tmp_path, extra):
    path = tmp_path / "bad.toml"
    path.write_text('[input]\nkind = "vcf"\n' + extra)
    with pytest.raises(ValueError):
        read_run_config(path)


@pytest.mark.parametrize("kind", ["vcf", "gzip", "bgzf", "bcf", "raw-bcf"])
def test_lossless_reindex_over_mixed_lengths_with_records_beyond_the_declared_end(tmp_path, kind):
    # Large enough for the ordinary BCF CSI, although z is too short and
    # u has no declared length. Exercise the truly short CSI separately.
    declaration = _HEADER.replace("length=42", "length=700000")
    original = _raw(tmp_path, declaration=declaration)
    source = _encode(original, kind)
    encoded = source.read_bytes()
    expected = gzip.decompress(encoded) if kind in ("bcf", "bgzf", "gzip") else encoded
    if kind in ("bcf", "bgzf"):
        # Stale, valid CSI indexing an unrelated contig. Never reuse it or replace it.
        prior = tmp_path / "prior"
        prior.mkdir()
        old = _encode(_raw(prior, _ROWS.split("u 2")[0].replace("z ", "old "),
                           _HEADER.replace("ID=z", "ID=old")), kind)
        bcftools.index("--csi", str(old))
        stale = Path(str(old) + ".csi").read_bytes()
        Path(str(source) + ".csi").write_bytes(stale)
    lengths, samples = header(source)
    assert tuple(lengths.items()) == (("z", 19), ("u", None), ("empty", 700000))
    assert samples == ("z9", "a1", "m")
    frozen = _freeze(source, 2 if kind == "vcf" else 1, verbatim=kind in ("bcf", "bgzf"))
    assert frozen.name == ("observations.bcf" if "bcf" in kind else "observations.vcf.gz")
    assert gzip.decompress(frozen.read_bytes()) == expected
    assert source.read_bytes() == encoded
    if kind in ("bcf", "bgzf"):
        assert frozen.read_bytes() == encoded
        assert Path(str(source) + ".csi").read_bytes() == stale
    selected, names = header(frozen, ("u", "z"))
    assert tuple(selected.items()) == (("u", None), ("z", 19))
    assert names == samples
    bounds = indexed_bounds(frozen, selected)
    assert tuple(bounds) == ("u", "z") and bounds["u"] >= 600001 and bounds["z"] >= 38
    intervals = {name: (1, end) for name, end in bounds.items()}
    u, z = read_variants(frozen, genetic_map=load_map(None, fallback_cm_per_mb=1), intervals=intervals)
    assert u.positions_bp.tolist() == [2, 600001] and z.positions_bp.tolist() == [1, 38]
    assert z.ad.tolist() == [[[7, -1], [2147483647, 0]], [[-1, 9], [-1, -1]], [[0, 0], [-1, -1]]]
    assert u.ad[:, 1].tolist() == [[-1, -1]] * 3
    with pytest.raises(ValueError, match="no indexed records"):
        indexed_bounds(frozen, lengths)


@pytest.mark.parametrize("populated", [True, False])
def test_frozen_bcf_can_schedule_empty_contigs_without_clipping_populated_ones(tmp_path, populated):
    # z has a short declaration. Its first record at 2 leaves the second
    # record at 38 for the open-ended tail query. u has no declared length.
    rows = _ROWS.split("u 2")[0].replace("z 1 ", "z 2 ") if populated else ""
    path = _freeze(_encode(_raw(tmp_path, rows), "bcf"), verbatim=True)
    lengths, _ = header(path)
    bounds = indexed_bounds(path, lengths, allow_empty=True)
    assert tuple(bounds.items()) == (("z", 38 if populated else 19), ("u", 1), ("empty", 42))
    assert lengths == {"z": 19, "u": None, "empty": 42}
    with pytest.raises(ValueError, match="no indexed records"):
        indexed_bounds(path, lengths)


@pytest.mark.parametrize("kind,last,length", [
    ("bcf", 600001, None), ("bcf", 600001, 21), ("raw-bcf", 2**31 - 1, None),
])
def test_short_bcf_index_recovers_all_fields_at_unbounded_loci(tmp_path, kind, last, length):
    # The largest declaration is only 42 bp. An index sized to it cannot
    # address u, even though every observation is representable in BCF.
    declaration = _HEADER if length is None else _HEADER.replace("ID=u>", f"ID=u,length={length}>")
    source = _encode(_raw(tmp_path, _ROWS.replace("600001", str(last)), declaration), kind)
    original = source.read_bytes()
    frozen = _freeze(source, 2)
    assert source.read_bytes() == original
    assert header(frozen) == ({"z": 19, "u": length, "empty": 42}, ("z9", "a1", "m"))
    bounds = indexed_bounds(frozen, {"z": 19, "u": length})
    assert bounds["z"] >= 38 and bounds["u"] >= last
    intervals = {name: (1, end) for name, end in bounds.items()}
    z, u = read_variants(frozen, genetic_map=load_map(None, fallback_cm_per_mb=1), intervals=intervals)
    assert z.positions_bp.tolist() == [1, 38] and u.positions_bp.tolist() == [2, last]
    assert (z.ref, z.alt, u.ref, u.alt) == ("AG", "CT", "TC", "GA")
    assert z.ad.tolist() == [[[7, -1], [2147483647, 0]], [[-1, 9], [-1, -1]], [[0, 0], [-1, -1]]]
    assert u.ad.tolist() == [[[-1, -1], [-1, -1]], [[9, 1], [-1, -1]], [[-1, -1], [-1, -1]]]
    with pysam.VariantFile(frozen) as data:
        *_, final = data
        assert [cell["GT"] for cell in final.samples.values()] == [(0, 0), (1, 1), (0, None)]
        assert [cell.phased for cell in final.samples.values()] == [False, True, False]


@pytest.mark.parametrize("rows", [
    _ROWS.replace("z 1 ", "z 39 ").replace("600001", "38"),
    _ROWS.replace("z 1 ", "z 39 "),
    _ROWS.replace("u 2 ", "u 700000 "),
], ids=["within-index", "before-overrun", "after-overrun"])
def test_unsorted_bcf_cannot_trigger_conversion_even_with_a_short_header(tmp_path, monkeypatch, rows):
    # Same abbreviated declarations as the coordinate control. A record
    # beyond the index domain cannot excuse a separate ordering failure.
    source = _encode(_raw(tmp_path, rows), "bcf")
    monkeypatch.setattr(bcftools, "view", lambda *a, **kw: pytest.fail("converted unsorted BCF"))
    with pytest.raises(ValueError, match="cannot index") as failure:
        _freeze(source)
    assert isinstance(failure.value.__cause__, pysam.SamtoolsError)


def test_unrelated_bcf_index_error_keeps_its_cause_on_a_short_header(tmp_path, monkeypatch):
    source = _encode(_raw(tmp_path), "bcf")
    error = pysam.SamtoolsError("bcftools returned with error -1: stdout=, stderr=index: failed to create index: "
                                "cannot write CSI")
    index = bcftools.index

    def fail(*args):
        monkeypatch.setattr(bcftools, "index", index)
        raise error

    monkeypatch.setattr(bcftools, "index", fail)
    monkeypatch.setattr(bcftools, "view", lambda *a, **kw: pytest.fail("converted after a write error"))
    with pytest.raises(ValueError, match="cannot write CSI") as failure:
        _freeze(source)
    assert failure.value.__cause__ is error


@pytest.mark.parametrize("selection", [[], "u", ["Z"], ["z", "z"], [""]])
def test_exact_contig_selection(tmp_path, selection):
    with pytest.raises(ValueError):
        header(_raw(tmp_path), selection)


def test_declared_and_indexed_positions_do_not_wrap_at_int32(tmp_path):
    large = 2**32 + 99
    declaration = _HEADER.replace("length=19", f"length={large + 1}")
    rows = _ROWS.replace("z 38", f"z {large}")
    frozen = _freeze(_raw(tmp_path, rows, declaration))
    lengths, _ = header(frozen, ("z",))
    assert lengths == {"z": large + 1}
    assert indexed_bounds(frozen, {"z": None})["z"] >= large
    block, = read_variants(frozen, genetic_map=load_map(None, fallback_cm_per_mb=1),
                           intervals={"z": (large, large + 1)})
    assert block.positions_bp.tolist() == [large]


@pytest.mark.parametrize("rows", [
    _ROWS.replace("z 38", "z 0"), _ROWS.replace("z 1 ", "z 0 "), _ROWS.replace("z 1 ", "z -2 "),
    _ROWS.replace("z 38", "z 2").replace("z 1 ", "z 3 "), _ROWS.replace("u 2 ", "new 2 "),
    _ROWS.rstrip(),
])
def test_index_setup_rejects_invalid_starts_order_declarations_and_truncation(tmp_path, rows):
    with pytest.raises(ValueError):
        frozen = _freeze(_raw(tmp_path, rows))
        indexed_bounds(frozen, header(frozen, ["z", "u"])[0])


@pytest.mark.parametrize("kind,cut", [("gzip", 5), ("bgzf", 28), ("bcf", 28)])
def test_truncated_input_cannot_be_resealed_as_complete(tmp_path, kind, cut):
    source = _encode(_raw(tmp_path), kind)
    cut_file = tmp_path / "truncated"
    cut_file.write_bytes(source.read_bytes()[:-cut])
    with pytest.raises(ValueError, match="truncated"):
        _freeze(cut_file)


@pytest.mark.parametrize("change", [
    ("ID=AD", "ID=DP"), ("Type=Integer", "Type=String"), ("z9 a1", "z9 z9"), ("length=19", "length=0"),
])
def test_invalid_sample_axis_lengths_or_format_header(tmp_path, change):
    with pytest.raises(ValueError):
        header(_raw(tmp_path, declaration=_HEADER.replace(*change)))
