"""Portable, indexed synthetic AD and the working inputs for blind inference."""

import json
import os
import shutil
import tomllib
from contextlib import contextmanager
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .variants import _BGZF_EOF, _CONTIG, Writer, _check_end

_MAX = np.iinfo(np.int32).max


def _check_samples(samples):
    if (not samples or len(samples) >= 1 << 24 or len(set(samples)) != len(samples)
            or any(not isinstance(s, str) or not s or not s.isprintable() or any(c.isspace() for c in s)
                   for s in samples)):
        raise ValueError("expected unique nonempty BCF sample identifiers without whitespace")


def _check_contig(name, length):
    if not isinstance(name, str) or not _CONTIG.fullmatch(name):
        raise ValueError("invalid VCF contig name")
    if isinstance(length, bool) or not isinstance(length, Integral) or not 1 <= length <= _MAX:
        raise ValueError(f"{name} needs a positive signed int32 BCF length")


def _write_header(path, samples, lengths):
    """Let HTSlib build the only BCF header. PASS has ID 0 and AD is the only tag, ID 1."""
    _check_samples(samples)
    if not lengths:
        raise ValueError("supply at least one chromosome length")
    lines = ["##fileformat=VCFv4.2", "##source=synthetic-observations"]
    for name, length in lengths.items():
        _check_contig(name, length)
        lines.append(f"##contig=<ID={name},length={length}>")
    lines.extend(('##FORMAT=<ID=AD,Number=R,Type=Integer,Description="REF and ALT read counts">',
                  "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples)))
    writer = Writer.from_string(str(path), "\n".join(lines) + "\n", mode="wb")
    try:
        writer.write_header()
    finally:
        writer.close()
    _check_end(path)
    with path.open("r+b") as stream:
        stream.truncate(stream.seek(-len(_BGZF_EOF), os.SEEK_END))


# BCF 2.2 little-endian, packed without padding. Only position and the
# sample-by-two counts vary within a tile. The shared section has 24
# numeric bytes and seven bytes for missing ID, A, C and PASS.
_PREFIX = [
    ("shared", "<u4"), ("individual", "<u4"), ("rid", "<i4"), ("pos", "<i4"),
    ("rlen", "<i4"), ("qual", "<u4"), ("info", "<u2"), ("alleles", "<u2"),
    ("samples_fmt", "<u4"), ("id_ref_alt_filter", "S7"), ("ad_key", "S2"), ("ad_type", "u1"),
]


def _emit(stream, rid, name, length, samples, block):
    if block is None or name != block.contig or samples != tuple(block.samples):
        raise ValueError(f"expected observations for {name} in header sample order")
    bp, ad = np.asarray(block.positions_bp), np.asarray(block.ad)
    if (bp.ndim != 1 or bp.dtype.kind not in "iu" or len(bp)
            and (bp[0] < 1 or bp[-1] > length or np.any(bp[1:] <= bp[:-1]))):
        raise ValueError(f"{name} needs increasing integer markers within the contig")
    n = len(samples)
    if ad.dtype.kind not in "iu" or ad.shape != (n, len(bp), 2):
        raise ValueError(f"{name} needs integer AD[sample, site, REF/ALT]")
    # Bound the largest tile to one MiB or one wide sample row.
    width = max(1, (1 << 20) // (42 + 8 * n))
    for start in range(0, len(bp), width):
        tile = ad[:, start:start + width]
        high = tile.max()
        if tile.min() < 0 or high > _MAX:
            raise ValueError(f"{name} AD components must be nonnegative signed int32 counts")
        # BCF type IDs 1, 2 and 3 denote signed 8-, 16- and 32-bit counts.
        code = 1 if high <= 127 else 2 if high <= 32767 else 3
        size = 1 << (code - 1)
        rows = np.empty(tile.shape[1], dtype=_PREFIX + [("ad", f"<i{size}", (n, 2))])
        rows["shared"] = 31
        rows["individual"] = 3 + 2 * n * size  # Typed AD key, vector descriptor and data.
        rows["rid"] = rid
        rows["pos"] = bp[start:start + len(rows)] - 1
        rows["rlen"] = 1
        rows["qual"] = 0x7F800001  # HTSlib missing float bits.
        rows["info"] = 0
        rows["alleles"] = 2
        rows["samples_fmt"] = n | (1 << 24)  # One FORMAT field.
        rows["id_ref_alt_filter"] = b"\x07\x17A\x17C\x11\x00"
        rows["ad_key"] = b"\x11\x01"  # One int8 with dictionary ID 1.
        rows["ad_type"] = (2 << 4) | code
        rows["ad"] = tile.swapaxes(0, 1)
        if stream.write(rows.tobytes()) != rows.nbytes:
            raise OSError(f"short BGZF write at {name}:{bp[start]}")


@contextmanager
def _output(destination, threads, *, indexed):
    """Publish a closed BGZF stream and, for complete BCFs, its finished index."""
    if isinstance(threads, bool) or not isinstance(threads, Integral) or threads < 1:
        raise ValueError("threads must be a positive integer")
    data = Path(destination)
    if indexed and data.suffix != ".bcf":
        raise ValueError("choose a .bcf destination")
    index = data.with_suffix(".bcf.csi")
    for path in (data, index) if indexed else (data,):
        if os.path.lexists(path):
            raise FileExistsError(path)
    with TemporaryDirectory(dir=data.parent) as staging:
        staged = Path(staging) / "observations.bcf"
        yield staged, data, index
        _check_end(staged)
        if indexed:
            from pysam import bcftools

            bcftools.index("--csi", "--threads", str(int(threads) - 1), str(staged))
        os.link(staged, data)
        if indexed:
            os.link(staged.with_suffix(".bcf.csi"), index)


def write_part(path, samples, rid, length, block):
    """Write one headerless BGZF body, including a terminator even if empty.

    rid is the zero-based contig index in the final ordered header. The
    caller binds the contig name and sample order to this private checkpoint.
    """
    from pysam import BGZFile

    if block is None or isinstance(rid, bool) or not isinstance(rid, Integral) or not 0 <= rid <= _MAX:
        raise ValueError("expected one observation block and a nonnegative int32 contig index")
    samples = tuple(samples)
    _check_samples(samples)
    _check_contig(block.contig, length)
    with _output(path, 1, indexed=False) as (staged, data, _), BGZFile(str(staged), "wb") as body:
        _emit(body, rid, block.contig, length, samples, block)
    return data


def join_parts(destination, samples, lengths, parts, *, threads=1):
    """Join one write_part body per contig in header order and build one CSI.

    Parts must share the sample order. Copy the compressed streams as
    blocks, replacing each intermediate EOF with the next stream.
    """
    with _output(destination, threads, indexed=True) as (staged, data, index):
        paths = tuple(map(Path, parts))
        if not paths or len(paths) != len(lengths):
            raise ValueError("supply at least one BCF part and exactly one per contig")
        _write_header(staged, tuple(samples), lengths)
        _append_bodies(staged, paths)
    return data, index


def _append_bodies(staged, paths):
    """Combine consecutive BGZF streams and retain only the final terminator."""
    with staged.open("r+b" if staged.exists() else "xb") as merged:
        merged.seek(0, os.SEEK_END)
        for i, path in enumerate(paths):
            _check_end(path)
            if i:
                merged.seek(-len(_BGZF_EOF), os.SEEK_CUR)
            with path.open("rb") as body:
                shutil.copyfileobj(body, merged, 1 << 20)


def write_observations(destination, samples, lengths, blocks, *, threads=1):
    """Stream one public block per contig in lengths order into BCF and build its CSI.

    Header lengths are inclusive bp, independent of the final marker.
    The index thread budget includes the calling thread.
    """
    from pysam import BGZFile

    samples = tuple(samples)
    with _output(destination, threads, indexed=True) as (staged, data, index):
        _write_header(staged, samples, lengths)
        with BGZFile(str(staged), "ab") as body:
            for rid, (name, block) in enumerate(zip(lengths, blocks, strict=True)):
                _emit(body, rid, name, lengths[name], samples, block)
    return data, index


_TABLES = (
    ("genetic_map", "file", "genetic_map.tsv"),
    ("family_phase", "protected_intervals", "protected_intervals.tsv"),
    ("recombination", "order_breakpoints", "order_breakpoints.tsv"),
)


def _value(item):
    """TOML scalar, list or inline table, including quoted contig keys."""
    if isinstance(item, dict):
        return "{ " + ", ".join(f"{_value(k)} = {_value(v)}" for k, v in item.items()) + " }"
    if isinstance(item, (tuple, list)):
        return "[" + ", ".join(map(_value, item)) + "]"
    if isinstance(item, Path):
        item = str(item)
    # UTF-8 preserves supplementary Unicode characters. TOML also requires
    # DEL escaped in a quoted string.
    return json.dumps("" if item is None else item, ensure_ascii=False, allow_nan=False).replace("\x7f", "\\u007f")


_WORKING_RATE = 5.0  # cM/Mb on uncovered stretches, independent of the generating map.


def working_map_settings(settings):
    return {"rate_cm_per_mb": _WORKING_RATE} | settings.get("genetic_map", {})


def _quality_settings(settings, qc=None):
    """Resolve the effective filters before a native run becomes a public VCF."""
    native = settings.get("input", {}).get("kind", "simulation") == "simulation"
    if native and qc is None:
        from .libraries import preset

        qc = preset(settings.get("simulation", {}).get("reads", {}).get("preset", ""))["qc"]
    quality = dict(qc or {}) | settings.get("quality", {})
    for key in ("site_filter", "sample_filter"):
        if native and quality.get(key, "auto") == "auto":
            quality[key] = "off"
    return quality


def write_inference(directory, settings, *, qc=None, variant_name="observations.bcf"):
    """Freeze explicit analysis settings and return all their relative file names.

    Supply effective quality defaults in qc, with explicit settings taking
    precedence. Resolve auto filters for simulation before switching to VCF.
    All paths in inference.toml are relative to the published directory.
    """
    from .scenario import discovery_target

    root = Path(directory)
    sections = {key: dict(settings[key]) for key in (
        "input", "quality", "genetic_map", "assembly", "painting", "family_phase", "recombination", "export", "run"
    ) if key in settings}
    sections.setdefault("input", {}).update(kind="vcf", vcf=variant_name)
    sections["quality"] = _quality_settings(settings, qc)
    sections["genetic_map"] = working_map_settings(settings)
    sections["discovery"] = dict(target_cm=discovery_target(settings))
    sections.setdefault("run", {}).update(output="", checkpoints="", stop_after="")
    files = {}
    for name, key, filename in _TABLES:
        source = sections.get(name, {}).get(key)
        if not source:
            continue
        if name == "genetic_map" and isinstance(source, dict):
            assigned = {}
            for i, (contig, path) in enumerate(source.items()):
                local = f"genetic_map_{i:06d}.tsv"
                files[local] = path
                assigned[contig] = local
            sections[name][key] = assigned
        else:
            files[filename] = source
            sections[name][key] = filename
    lines = ["# Relative paths resolve from this file's directory."]
    for section, values in sections.items():
        lines.extend(("", f"[{section}]"))
        lines.extend(f"{key} = {_value(value)}" for key, value in values.items())
    for filename in ("inference.toml", *files):
        if os.path.lexists(root / filename):
            raise FileExistsError(root / filename)
    for filename, source in files.items():
        with Path(source).expanduser().open("rb") as stream, (root / filename).open("xb") as output:
            shutil.copyfileobj(stream, output)
    with (root / "inference.toml").open("x", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")
    return ("inference.toml", *files)


def read_inference(directory):
    """Read only the portable analysis inputs, resolving paths after relocation."""
    root = Path(directory).resolve()
    with (root / "inference.toml").open("rb") as stream:
        sections = tomllib.load(stream)
    sections["input"]["vcf"] = str(root / sections["input"]["vcf"])
    for name, key, _ in _TABLES:
        source = sections.get(name, {}).get(key)
        if isinstance(source, dict):
            sections[name][key] = {contig: str(root / file) for contig, file in source.items()}
        elif source == "":
            # An unset optional path uses TOML's empty string. In memory
            # load_map(None, ...) selects the declared fallback throughout.
            sections[name][key] = None
        elif source:
            sections[name][key] = str(root / source)
    return sections
