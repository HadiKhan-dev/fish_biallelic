"""Public VCF/BCF axes and lossless preparation for ordered, indexed access."""

import gzip
import os
import shutil
import struct
import subprocess
from contextlib import closing
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

_MAX_BP = 2**63 - 1  # Inclusive endpoint accepted by _window.


def _select(lengths, contigs):
    """Select exact names once, preserving the caller's order."""
    if contigs is None:
        return lengths
    if isinstance(contigs, str):
        raise ValueError("supply a collection of contig names")
    names = tuple(contigs)
    if (not names or not all(isinstance(name, str) and name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("supply distinct nonempty contig names")
    missing = [name for name in names if name not in lengths]
    if missing:
        raise ValueError(f"contigs missing from header: {', '.join(missing)}")
    return {name: lengths[name] for name in names}


def _header(reader, contigs=None):
    samples = tuple(reader.samples)
    if not samples or len(set(samples)) != len(samples) or not all(samples):
        raise ValueError("expected unique nonempty VCF sample identifiers")
    declared = {}
    has_ad = False
    for field in reader.header_iter():
        if field.type == "CONTIG":
            name = field.info()["ID"]
            # cyvcf2.seqlens narrows wide VCF declarations to int32.
            try:
                length = int(field["length"])
            except KeyError:
                length = None
            if length is not None and not 1 <= length <= _MAX_BP:
                raise ValueError(f"expected a positive int64 contig length for {name}")
            declared[name] = length
        elif field.type == "FORMAT":
            info = field.info()
            if info.get("ID") == "AD":
                has_ad = info.get("Type") == "Integer"
    if not has_ad:
        raise ValueError("expected an integer FORMAT/AD declaration")
    if not declared:
        raise ValueError("contigs missing from header")
    return _select(declared, contigs), samples


def header(path, contigs=None):
    """Return selected {contig: declared length in bp or None}, then sample IDs.

    Default to all declared contigs in header order. The sample tuple always
    follows the original columns. Neither axis comes from an external index.
    """
    from .variants import _open

    with _open(path) as reader:
        return _header(reader, contigs)


def _compress(stream, target, threads, binary):
    """Forward the original bytes without reformatting any VCF or BCF fields."""
    from pysam import BGZFile

    def transfer(output):
        last = b""
        while data := stream.read(1 << 20):
            output.write(data)
            last = data[-1:]
        if not binary and last != b"\n":
            raise ValueError("incomplete final VCF record, possibly truncated")

    # A single ordered gzip input consumes one slot. Delegate independent
    # BGZF blocks to bgzip where installed, preserving a pysam-only route.
    compressor = shutil.which("bgzip") if threads > 1 else None
    if compressor is None:
        with BGZFile(str(target), "wb") as output:
            transfer(output)
    else:
        command = [compressor, "-c", "-@"]
        with target.open("xb") as output:
            if isinstance(stream, gzip.GzipFile):
                with subprocess.Popen([*command, str(threads - 1)], stdin=subprocess.PIPE, stdout=output) as proc:
                    with proc.stdin:
                        transfer(proc.stdin)
            else:
                # A plain source needs no inflate process or second pass
                # through a pipe. -c preserves the input, including its name.
                proc = subprocess.run([*command, str(threads), "--", stream.name], stdout=output, check=False)
        if proc.returncode:
            raise OSError(f"bgzip failed with status {proc.returncode}")


def _private_copy(source, stage, threads):
    from .variants import _check_end

    _check_end(source)
    with source.open("rb") as raw:
        head = raw.read(16)
    compressed = head.startswith(b"\x1f\x8b")
    blocked = compressed and head[12:16] == b"BC\x02\x00"
    try:
        with (gzip.open(source, "rb") if compressed else source.open("rb")) as stream:
            binary = stream.peek(3).startswith(b"BCF")
            target = stage / ("observations.bcf" if binary else "observations.vcf.gz")
            if blocked:
                shutil.copyfile(source, target)
            else:
                _compress(stream, target, threads, binary)
    except (gzip.BadGzipFile, EOFError) as error:
        raise ValueError(f"{source}: malformed or truncated gzip input") from error
    return target, blocked


def _csi_header(index):
    # CSI v1. Each level spans eight bins of the level below.
    magic, shift, depth, extra = struct.unpack("<4siii", index.read(16))
    if magic != b"CSI\x01":
        raise ValueError(f"{index.name}: expected CSI v1")
    return shift, depth, extra


def indexed_layout(path, lengths, size, parts):
    """Sample the private CSI at evenly spaced file offsets, without visiting records.

    A leaf spans 2**shift bp. Within one chunk assume uniform density for
    scheduling only. A parent bin can cover those same bytes, so never
    count it a second time. A spanning record can pin the bin's loffset
    arbitrarily far back. Only use the chunk's own two virtual offsets.
    """
    from pysam import VariantFile

    weights, anchors, records = {}, {}, {}
    # The low 16 bits of a virtual offset are the position within a
    # BGZF block. At most one sample per planned cut across the file.
    stride = ((size << 16) + parts - 1) // parts
    with gzip.open(str(path) + ".csi", "rb") as index:
        shift, depth, extra = _csi_header(index)
        leaf = ((1 << (3 * depth)) - 1) // 7
        limit = 8 * leaf + 1
        if extra:  # Tabix stores its own names after seven int32 fields.
            names = dict(enumerate(index.read(extra)[28:].decode().rstrip("\x00").split("\x00")))
        else:
            with VariantFile(path) as source:
                names = {c.id: c.name for c in source.header.contigs.values()}
        for rid in range(int.from_bytes(index.read(4), "little")):
            name = names.get(rid)
            points = []
            for _ in range(int.from_bytes(index.read(4), "little")):
                key, _offset, chunks = struct.unpack("<IQi", index.read(16))
                for j in range(chunks):
                    start, stop = struct.unpack("<QQ", index.read(16))
                    if key == limit + 1 and j == 0:  # Metadata bin, whole reference extent.
                        weights[name] = stop - start
                    elif key == limit + 1 and j == 1:
                        # The second metadata pair counts mapped and
                        # unmapped records. It contains no file offsets.
                        records[name] = start + stop
                    if leaf <= key < limit and name in lengths:
                        base = (key - leaf) << shift
                        for cut in range((start // stride + 1) * stride, stop + 1, stride):
                            bp = base + ((cut - start) << shift) // (stop - start)
                            if 0 < bp < lengths[name]:
                                points.append(bp)
            if points:
                anchors[name] = sorted(points)
    return weights, anchors, records


def _outgrows_csi(path, threads):
    """Require a readable sorted BCF with a span outside its actual CSI domain.

    pysam reports the same index error for order and range failures. Only
    on that failure, index the same header without rows to ask HTSlib for
    its chosen binning, then inspect one record at a time to EOF.
    """
    from pysam import SamtoolsError, VariantFile, bcftools

    probe = path.with_name("header.bcf")
    try:
        with VariantFile(path, threads=threads) as reader:
            with VariantFile(probe, "wb", header=reader.header):
                pass
            bcftools.index("--csi", str(probe))
            with gzip.open(str(probe) + ".csi") as index:
                shift, depth, _ = _csi_header(index)
            limit = 1 << (shift + 3 * depth)
            overflow = False
            last, previous = {}, None
            for row in reader:
                if row.rid != previous and row.rid in last:
                    return False
                if row.start < last.get(row.rid, 0) or row.stop <= row.start:
                    return False
                last[row.rid], previous = row.start, row.rid
                overflow |= row.stop > limit
            return overflow
    except (OSError, ValueError, EOFError, struct.error, SamtoolsError):
        return False  # An inconclusive probe must preserve the original error.


def _index(path, threads):
    """Index even if a declared BCF length is too small for the real data."""
    from pysam import SamtoolsError, TabixFile, bcftools

    # HTSlib can add undeclared names when it finds an existing Tabix
    # index. Read the private declaration before creating its only index.
    declared, _ = header(path)
    workers = ("--threads", str(threads - 1))
    if path.suffix == ".bcf":
        try:
            bcftools.index("--csi", *workers, str(path))
            return path
        except SamtoolsError as error:
            # Diagnose only the opaque failure. A specific cause, even
            # on an overlong input, must reach the caller unchanged.
            opaque = f'index: failed to create index for "{path}"'
            if str(error.value).partition("stderr=")[2].strip() != opaque or not _outgrows_csi(path, threads):
                raise
            # BCF sizes its CSI from the largest declared length, even
            # for undeclared lengths. Tabix on VCF preserves integer AD/GT
            # without coarsening the index to a single bin per chromosome.
            vcf = path.with_suffix(".vcf.gz")
            bcftools.view("--no-version", "-Oz", *workers, "-o", str(vcf), str(path), catch_stdout=False)
            path = vcf
    bcftools.index("--csi", *workers, str(path))
    with TabixFile(str(path), index=str(path) + ".csi") as tabix:
        missing = set(tabix.contigs) - declared.keys()
        if missing:
            raise ValueError(f"contigs missing from header: {sorted(missing)}")
    return path


def freeze_variants(path, directory, threads):
    """Copy into private staging and return (indexed basename, verbatim).

    Only a byte-for-byte BGZF copy can reuse its digest as the original
    digest. Ignore all original sidecars. The caller publishes the directory.
    """
    from pysam import SamtoolsError

    if isinstance(threads, bool) or not isinstance(threads, Integral) or threads < 1:
        raise ValueError("threads must be a positive integer")
    with TemporaryDirectory(dir=directory) as tmp:
        copy, blocked = _private_copy(Path(path), Path(tmp), int(threads))
        try:
            target = _index(copy, int(threads))
        except SamtoolsError as error:
            raise ValueError(f"{path}: cannot index as a sorted VCF/BCF: {error}") from error
        for file in (target, Path(str(target) + ".csi")):
            os.link(file, Path(directory) / file.name)
        return target.name, blocked and target == copy


def indexed_bounds(path, lengths, *, allow_empty=False):
    """Find inclusive scheduling bounds without changing declared lengths.

    A header or package may include empty contigs. Give each its declared span
    or one scheduling position if unknown. Probe every populated contig
    past its declaration, doubling the bound up to the coordinate limit.
    A contig with an accurate length usually needs just two probes. Reuse a
    single open index and never scan all records to obtain a last position.
    """
    from .variants import _open, _window

    bounds = {}
    with _open(path, indexed=True) as reader:
        for name, length in lengths.items():
            # Tabix bins invalid POS <= 0 with POS 1. Check that first
            # group even when the first record itself is well formed.
            end = 0
            with closing(_window(reader, name, 1, None)) as starts:
                for record in starts:
                    end = record.start + 1
                    if end > 1:
                        break
            if not end:
                if not allow_empty:
                    raise ValueError(f"no indexed records for {name}")
                bounds[name] = length or 1
                continue
            end = max(length or 0, end)
            while end < _MAX_BP:
                record = next(_window(reader, name, end + 1, None), None)
                if record is None:
                    break
                end = max(min(end * 2, _MAX_BP), record.start + 1)
            bounds[name] = end
    return bounds
