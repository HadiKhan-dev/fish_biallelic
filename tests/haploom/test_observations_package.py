"""A portable blind analysis must need only the published observation inputs."""

import tomllib

import numpy as np
import pysam
import pytest

from haploom.genetic_map import load_map
from haploom.observations import join_parts, read_inference, write_inference, write_observations, write_part
from haploom.simulation import Observations
from haploom.variants import Writer, _label_ids, _SNP_PAIRS, read_variants, write_variants

LIMIT = 2**31 - 1
SAMPLES = ("z", "a.1", "b")


def _block(contig, positions, ad=None, samples=SAMPLES):
    bp = np.asarray(positions, np.int64)
    if ad is None:
        ad = np.zeros((len(samples), len(bp), 2), np.int64)
    return Observations(contig, samples, bp, np.asarray(ad))


def test_sequential_and_csi_access_agree_across_unequal_and_empty_contigs(tmp_path):
    data = tmp_path / "observations.bcf"
    lengths = {"z.1": 101, "empty": 20, "a": LIMIT}
    first = _block("z.1", [1, 7], [[[0, 0], [4, 3]], [[7, 0], [5, 1]], [[2, 0], [0, 8]]])
    last = _block("a", [LIMIT], [[[1, LIMIT]], [[LIMIT, 1]], [[0, 0]]])
    blocks = iter((first, _block("empty", []), last))
    path, index = write_observations(data, SAMPLES, lengths, blocks)
    assert path == data and index == tmp_path / "observations.bcf.csi" and index.is_file()
    with pysam.VariantFile(data) as reader:
        header = reader.header
        assert "##source=synthetic-observations" in str(header)
        assert tuple(header.samples) == SAMPLES
        assert tuple(header.contigs) == tuple(lengths)
        assert [row.length for row in header.contigs.values()] == list(lengths.values())
        assert list(header.formats) == ["AD"] and not list(header.info)
        # Seek backwards after reading the final BCF position by index.
        (record,) = reader.fetch("a", LIMIT - 1, LIMIT)
        assert record.pos == LIMIT and record.samples["z"]["AD"] == (1, LIMIT)
        assert not list(reader.fetch("empty"))
        (record,) = reader.fetch("z.1", 6, 7)
        assert record.alleles in _SNP_PAIRS and not record.info and record.id is None
        assert record.samples["b"]["AD"] == (0, 8)
    public = list(read_variants(path, genetic_map=load_map(None, fallback_cm_per_mb=2)))
    assert [record.contig for record in public] == ["z.1", "a"]
    for source, restored in zip((first, last), public, strict=True):
        assert restored.samples == source.samples
        np.testing.assert_array_equal(restored.positions_bp, source.positions_bp)
        np.testing.assert_array_equal(restored.ad, source.ad)
        np.testing.assert_array_equal(restored.ad.sum(axis=0), source.ad.sum(axis=0))


def test_synthetic_labels_ignore_depths_and_chromosome_piece_boundaries(tmp_path):
    from haploom.observations import _append_bodies

    bp = np.arange(1, 1210)
    lengths = {"grp": len(bp)}
    whole = _block("grp", bp)
    bcf, _ = write_observations(tmp_path/"complete.bcf", SAMPLES, lengths, [whole])
    vcf = tmp_path/"complete.vcf"
    write_variants(vcf, whole)
    parts = []
    for i, start in enumerate(range(0, len(bp), 175)):
        piece = _block("grp", bp[start:start+175])
        piece.ad[:] = [1, 4]
        parts.append(write_part(tmp_path/f"part{i}", SAMPLES, 0, len(bp), piece, first=start))
    _append_bodies(tmp_path/"body", parts)
    merged, _ = join_parts(tmp_path/"parts.bcf", SAMPLES, lengths, [tmp_path/"body"])

    def labels(path):
        with pysam.VariantFile(path) as source:
            return [r.alleles for r in source]

    expected = labels(bcf)
    assert set(expected) == set(_SNP_PAIRS)
    assert expected == labels(vcf) == labels(merged)


def test_single_sample_tile_boundary_and_all_empty_header(tmp_path):
    samples = ("first",)
    path = tmp_path / "empty.bcf"
    write_observations(path, samples, {"x": 5}, [_block("x", [], samples=samples)])
    with pysam.VariantFile(path) as reader:
        assert tuple(reader.header.samples) == samples and list(reader) == []
        assert reader.header.contigs["x"].length == 5
    # Over a MiB when transposed to site-major int32. Check both sides
    # of the first tile boundary, preserving read-only input counts.
    samples = tuple(map(str, range(32)))
    ad = np.arange(32 * 4100 * 2, dtype=np.int32).reshape(32, 4100, 2)
    ad.flags.writeable = False
    block = _block("x", np.arange(1, 4101), ad, samples)
    path, _ = write_observations(tmp_path / "counts.bcf", samples, {"x": 9000}, [block])
    cut = (1 << 20) // (42 + 8 * len(samples))
    with pysam.VariantFile(path) as reader:
        got = [record.samples["29"]["AD"] for record in reader.fetch("x", cut - 2, cut + 2)]
    np.testing.assert_array_equal(got, ad[29, cut - 2:cut + 2])


def test_merge_headerless_parts_in_declared_order_with_typed_counts(tmp_path):
    lengths = {"z": 55, "empty": 12, "a": LIMIT}
    blocks = {
        "z": _block("z", [3, 8], np.arange(12, dtype=np.uint8).reshape(3, 2, 2)),
        "empty": _block("empty", []),
        "a": _block("a", [LIMIT], np.array([[[0, 128]], [[65536, LIMIT]], [[0, 0]]], np.uint32)),
    }
    # Completion order need not be chromosome order. The final dictionary
    # includes even the contig without any records.
    parts = {}
    for rid, name in reversed(list(enumerate(lengths))):
        path = tmp_path / f"{name}.bgz"
        parts[name] = write_part(path, SAMPLES, rid, lengths[name], blocks[name])
        assert parts[name] == path and not path.with_suffix(".bgz.csi").exists()
    path, index = join_parts(tmp_path / "result.bcf", SAMPLES, lengths, (parts[name] for name in lengths))
    assert index.is_file() and all(part.is_file() for part in parts.values())
    with pysam.VariantFile(path) as reader:
        assert tuple(reader.header.samples) == SAMPLES
        assert tuple(reader.header.contigs) == tuple(lengths)
        assert [row.length for row in reader.header.contigs.values()] == list(lengths.values())
        assert [(r.contig, r.pos) for r in reader] == [("z", 3), ("z", 8), ("a", LIMIT)]
        for name in reversed(lengths):
            records = list(reader.fetch(name))
            assert [r.pos for r in records] == list(blocks[name].positions_bp)
            for j, record in enumerate(records):
                actual = [record.samples[s]["AD"] for s in SAMPLES]
                np.testing.assert_array_equal(actual, blocks[name].ad[:, j])


@pytest.mark.parametrize("peak", [127, 128, 32767, 32768, LIMIT])
def test_uncompressed_body_matches_htslib_at_each_signed_width(tmp_path, peak):
    counts = np.array([[0, 1], [peak, 2], [4, 0]], np.int32)
    block = _block("a", [7], counts[:, None, :])
    body = write_part(tmp_path / "part.bgz", SAMPLES, 1, 12, block)
    # Independently encode this record using the original HTSlib route.
    # Only the uncompressed binary record is exact by construction.
    reference = tmp_path / "htslib.bcf"
    header = ('##fileformat=VCFv4.2\n##contig=<ID=x,length=5>\n##contig=<ID=a,length=12>\n'
              '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">\n'
              '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tz\ta.1\tb\n')
    writer = Writer.from_string(str(reference), header, mode="wb")
    try:
        writer.write_header()
        ref, alt = _SNP_PAIRS[_label_ids("a", 0, 1)[0]]
        row = writer.variant_from_string(f"a\t7\t.\t{ref}\t{alt}\t.\tPASS\t.\tAD" + "\t.,." * len(SAMPLES))
        row.set_format("AD", counts)
        assert writer.write_record(row) == 0
    finally:
        writer.close()
    with pysam.BGZFile(str(reference), "rb") as expected, pysam.BGZFile(str(body), "rb") as actual:
        assert expected.read(5) == b"BCF\x02\x02"
        expected.read(int.from_bytes(expected.read(4), "little"))
        assert actual.read() == expected.read()
    empty = write_part(tmp_path / "empty.bgz", SAMPLES, 0, 5, _block("x", []))
    path, _ = join_parts(tmp_path / "out.bcf", SAMPLES, {"x": 5, "a": 12}, [empty, body])
    with pysam.VariantFile(path) as source:
        record, = source.fetch("a", 6, 7)
        assert record.rid == 1 and record.pos == record.stop == 7
        assert record.id is None and record.qual is None and record.alleles == (ref, alt)
        assert list(record.filter) == ["PASS"] and not record.info and list(record.format) == ["AD"]
        np.testing.assert_array_equal([record.samples[s]["AD"] for s in SAMPLES], counts)


@pytest.mark.parametrize("names", [("x",), ("x", "y")])
def test_join_header_only_parts(tmp_path, names):
    lengths = dict.fromkeys(names, 40)
    parts = [write_part(tmp_path / f"{name}.bgz", SAMPLES, i, 40, _block(name, []))
             for i, name in enumerate(names)]
    path, index = join_parts(tmp_path / "all.bcf", SAMPLES, lengths, parts)
    assert index.is_file()
    with pysam.VariantFile(path) as reader:
        assert tuple(reader.header.contigs) == names
        assert not list(reader)
        assert not list(reader.fetch(names[-1]))


def test_failed_part_or_merge_does_not_publish_or_overwrite(tmp_path):
    part, destination = tmp_path / "part.bgz", tmp_path / "combined.bcf"
    lengths = {"x": 8}
    for bad in (_block("x,y", []), _block("x", [8], samples=SAMPLES[::-1]),
                _block("x", [4], np.full((3, 1, 2), LIMIT + 1, np.uint32))):
        with pytest.raises(ValueError):
            write_part(part, SAMPLES, 0, 8, bad)
        assert not part.exists()
    with pytest.raises(ValueError, match="at least one"):
        join_parts(destination, SAMPLES, lengths, iter(()))
    write_part(part, SAMPLES, 0, 8, _block("x", [1, 8]))
    saved = part.read_bytes()
    with pytest.raises(FileExistsError):
        write_part(part, SAMPLES, 0, 8, _block("x", []))
    assert part.read_bytes() == saved
    broken = tmp_path / "truncated.bgz"
    broken.write_bytes(saved[:-1])
    with pytest.raises(ValueError, match="end marker"):
        join_parts(destination, SAMPLES, lengths, [broken])
    index = destination.with_suffix(".bcf.csi")
    assert not destination.exists() and not index.exists()
    index.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        join_parts(destination, SAMPLES, lengths, [part])
    assert not destination.exists() and index.read_bytes() == b"existing"


@pytest.mark.parametrize("bad", [
    _block("y", [1], samples=SAMPLES[::-1]), _block("wrong", [1]), _block("y", [4, 4]),
    _block("y", [0]), _block("y", [21]), _block("y", [1], np.full((3, 1, 2), -1)),
    _block("y", [1], np.full((3, 1, 2), LIMIT + 1)), _block("y", [1], np.zeros((3, 1, 2))),
    _block("y", [1], np.zeros((2, 1, 2), np.int32)),
])
def test_late_invalid_block_cannot_publish_a_prefix(tmp_path, bad):
    with pytest.raises(ValueError):
        write_observations(tmp_path / "out.bcf", SAMPLES, {"x": 8, "y": 20}, [_block("x", [1]), bad])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("names,lengths", [
    (("x", "x"), {"c": 2}), (("tab\tname",), {"c": 2}), (SAMPLES, {"c,2": 2}),
    (SAMPLES, {"x": LIMIT + 1}), (SAMPLES, {"x": 0}), (SAMPLES, {}),
])
def test_malformed_header_is_rejected(tmp_path, names, lengths):
    with pytest.raises(ValueError):
        write_observations(tmp_path / "out.bcf", names, lengths, [])
    assert not list(tmp_path.iterdir())


def test_every_declared_contig_supplied_once_and_existing_files_preserved(tmp_path):
    data = tmp_path / "observations.bcf"
    for count in (0, 2):
        with pytest.raises(ValueError):
            write_observations(data, SAMPLES, {"x": 8}, [_block("x", [1])] * count)
        assert not list(tmp_path.iterdir())
    index = tmp_path / "observations.bcf.csi"
    index.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        write_observations(data, SAMPLES, {"x": 8}, [_block("x", [1])])
    assert index.read_bytes() == b"previous" and not data.exists()


def test_portable_analysis_preserves_working_choices_and_resolves_auto_before_vcf(tmp_path):
    work = tmp_path / "trial"
    work.mkdir()
    source = tmp_path / "working.map"
    source.write_text("x a 0 1\nx b 25 4\n")
    protected = tmp_path / "intervals.tsv"
    protected.write_text("chrom\tstart\tend\treason\nx\t1\t2\treversed_segment\n")
    settings = {
        "input": {"kind": "simulation", "contigs": ["x"], "source_populations": 2},
        "genetic_map": {"file": source, "rate_cm_per_mb": 4.5, "rate_estimate": "ignore"},
        "family_phase": {"protected_intervals": str(protected)},
        "recombination": {"order_breakpoints": protected},
        "quality": {"site_filter": "auto", "read_calibration": False},
        "execution": {"cores": 112, "scratch": "private"}, "preset": "private",
        "simulation": {"seed": 414, "generating_map": "private", "pedigree": "private"},
        "run": {"output": "private", "checkpoints": "private", "stop_after": "assembly", "exclude_contigs": ["x"]},
        "assembly": {"read_classes": 5}, "painting": {"foreign_read_share": .12},
        "export": {"enabled": True, "full_length": False},
    }
    write_observations(work / "observations.bcf", SAMPLES, {"x": 10}, [_block("x", [1, 4])])
    names = write_inference(work, settings, qc={"site_filter": "on", "sample_filter": "on"})
    assert names == ("inference.toml", "genetic_map.tsv", "protected_intervals.tsv", "order_breakpoints.tsv")
    assert settings["genetic_map"]["file"] == source and settings["input"]["kind"] == "simulation"
    text = (work / "inference.toml").read_text()
    assert "private" not in text and str(tmp_path) not in text
    assert tomllib.loads(text)["input"]["vcf"] == "observations.bcf"
    moved = work.rename(tmp_path / "moved-🐟")
    frozen = read_inference(moved)
    assert not {"execution", "simulation", "preset"} & frozen.keys()
    assert frozen["run"] == dict(output="", checkpoints="", stop_after="", exclude_contigs=["x"])
    assert frozen["input"] == dict(kind="vcf", vcf=str(moved / "observations.bcf"), contigs=["x"], source_populations=2)
    assert frozen["quality"] == dict(site_filter="off", sample_filter="on", read_calibration=False)
    for key in ("assembly", "painting", "export"):
        assert settings[key] == frozen[key]  # Direct configuration round trip.
    assert frozen["genetic_map"]["rate_estimate"] == "ignore"
    assert (moved / "genetic_map.tsv").read_bytes() == source.read_bytes()
    assert frozen["family_phase"]["protected_intervals"] == str(moved / "protected_intervals.tsv")
    assert frozen["recombination"]["order_breakpoints"] == str(moved / "order_breakpoints.tsv")
    for name in names[2:]:
        assert (moved / name).read_bytes() == protected.read_bytes()
    mapping = frozen["genetic_map"]
    working = load_map(mapping["file"], fallback_cm_per_mb=mapping["rate_cm_per_mb"])
    (block,) = read_variants(frozen["input"]["vcf"], genetic_map=working)
    # The known rise is 25 cM. Tolerance is far below 1 bp of this map.
    np.testing.assert_allclose(block.intervals_morgans, [.25], rtol=1e-9, atol=1e-10)
    with pytest.raises(FileExistsError):
        write_inference(moved, settings)


def test_assigned_maps_and_default_simulation_qc(tmp_path):
    path = tmp_path / "one.tsv"
    path.write_text("position Rate(cM/Mb) Map(cM)\n1 0 0\n10 0 5\n")
    source = {"z.1": path, "z.2": path}
    names = write_inference(tmp_path, {"genetic_map": {"file": source}})
    assert len(names) == 3
    restored = read_inference(tmp_path)
    assert restored["quality"] == dict(site_filter="off", sample_filter="off")
    mapping = restored["genetic_map"]["file"]
    assert list(mapping) == list(source)
    curve = load_map(mapping, fallback_cm_per_mb=0)
    # Shapeit knots differ by 5 cM, well above the rounding tolerance.
    np.testing.assert_allclose(curve.project("z.2", [1, 10]).intervals_morgans, [.05], rtol=1e-9, atol=1e-10)


def test_unset_optional_map_path_loads_the_fallback(tmp_path):
    settings = {"genetic_map": {"file": None, "rate_cm_per_mb": 0.0}}
    assert write_inference(tmp_path, settings) == ("inference.toml",)
    mapping = read_inference(tmp_path)["genetic_map"]
    source = load_map(mapping["file"], fallback_cm_per_mb=mapping["rate_cm_per_mb"])
    np.testing.assert_array_equal(source.project("x", [2, 4]).fallback_bp, [2])
