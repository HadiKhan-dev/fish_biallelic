"""Read biallelic SNP depths with the analyst's working map. See docs/haploom.md."""

import gzip
from hashlib import blake2b
import os
import re
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import groupby
from numbers import Integral
from operator import attrgetter
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import NamedTuple

import numpy as np
from numba import njit

from ._arrays import marker_vector
from .genetic_map import GeneticMap
from .simulation import Observations

# cyvcf2 changes NumPy's invalid-operation policy at import time.
with np.errstate():
    from cyvcf2 import VCF, Writer

_MISSING, _END = -(2**31), -(2**31) + 1  # HTSlib's int32 missing value and vector-end padding.
_BASES = frozenset("ACGT")
# VCF 4.3 §1.4.7, also excluding a leading map comment and region delimiters.
_CONTIG = re.compile(r"[0-9A-Za-z!$%&+./;?@^_|~-][0-9A-Za-z!#$%&*+./;?@^_|~-]*")
# SAM §4.1.2. HTSlib can otherwise accept a transfer cut between BGZF blocks.
_BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


@dataclass
class Exclusions:
    """Disjoint counts of excluded records. Every repeated SNP copy counts."""

    not_snp: int = 0
    multiallelic: int = 0
    duplicate: int = 0


class AlleleTotals(NamedTuple):
    """Exact int64 counts and the source used at each requested export site."""

    ref: np.ndarray
    alt: np.ndarray
    source: np.ndarray


@dataclass(frozen=True)
class VariantBlock:
    """One contig in file order, with signed [sample, site, REF/ALT] depths.

    A missing component is -1. The first gap starts at previous_bp when
    present. Otherwise the first gap joins sites 0 and 1. Treat arrays as
    read-only. Advancing the reader never invalidates a returned block.
    """

    contig: str
    samples: tuple[str, ...]
    positions_bp: np.ndarray
    ref: str
    alt: str
    ad: np.ndarray
    previous_bp: int | None
    intervals_morgans: np.ndarray
    fallback_bp: np.ndarray


@njit(cache=True)
def _normalize(ad):
    """Validate one contiguous sample row and normalize HTSlib missing values in place.

    A single dot can be padded with vector end, a lone observed count cannot.
    One ordered stream per CPU. A thread team per tile was slower on short
    tails and consumed more CPU than serial row validation.
    """
    for sample in range(ad.shape[0]):
        a, b = ad[sample, 0], ad[sample, 1]
        if a < 0 or b < 0:
            if a < 0 and a != _MISSING:
                return False
            if b < 0 and b != _MISSING and not (a == _MISSING and b == _END):
                return False
            if a < 0:
                ad[sample, 0] = -1
            if b < 0:
                ad[sample, 1] = -1
    return True


def _depths(record, n):
    # The native BCF reader must unpack FORMAT before exposing its keys.
    ad = record.format("AD")
    fields = record.FORMAT or ()
    if fields.count("AD") > 1 or fields.count("GT") > 1:
        raise ValueError(f"{record.CHROM}:{record.start + 1}: repeated AD or GT in FORMAT")
    if ad is None:
        # HTSlib also reports no fields for a record cut just after INFO.
        # Only format an empty FORMAT record to distinguish actual dot columns.
        if not fields and str(record).count("\t") != 8 + n:
            raise ValueError(f"{record.CHROM}:{record.start + 1}: missing sample columns")
        return None
    if ad.dtype == np.int32:
        if ad.shape == (n, 2) and _normalize(ad):
            return ad
        if ad.shape == (n, 1) and np.all(ad == _MISSING):
            return None
    raise ValueError(f"{record.CHROM}:{record.start + 1}: expected REF and ALT depths or missing values in AD")


def _sites(records, n, drops):
    """The next record determines whether a position is duplicated, even across tiles."""
    last = 0
    # cyvcf2.POS can narrow wide VCF coordinates to int32. Its zero-based
    # start preserves the HTS coordinate, including across duplicate groups.
    for start, group in groupby(records, attrgetter("start")):
        position = start + 1
        if position <= last:
            raise ValueError(f"expected positive sorted positions, got {position} after {last}")
        last = position
        count = 0
        for record in group:
            alts = record.ALT
            if len(alts) > 1:
                drops.multiallelic += 1
                continue
            ref, alt = record.REF.upper(), alts[0].upper() if alts else ""
            if ref in _BASES and alt in _BASES and ref != alt:
                # Validate every admitted SNP, including any we later discard.
                candidate = ref, alt, _depths(record, n), record
                count += 1
            else:
                drops.not_snp += 1
        if count == 1:
            yield position, *candidate
        else:
            drops.duplicate += count


def _blocks(contig, records, samples, genetic_map, width, *, drops=None):
    """At a full tile the counters cover starts through its last retained bp."""
    if drops is None:
        drops = Exclusions()
    previous = None
    positions, refs, alts = [], [], []
    for position, ref, alt, depths, _ in _sites(records, len(samples), drops):
        if not positions:
            counts = np.empty((width, len(samples), 2), dtype=np.int32)
        counts[len(positions)] = -1 if depths is None else depths
        positions.append(position)
        refs.append(ref)
        alts.append(alt)
        if len(positions) == width:
            yield _block(contig, samples, positions, refs, alts, counts, previous, genetic_map)
            previous = position
            positions, refs, alts = [], [], []
    if positions:
        # A retained short contig should not keep a full-width buffer alive.
        yield _block(contig, samples, positions, refs, alts, counts[:len(positions)].copy(), previous, genetic_map)


def _block(contig, samples, positions, refs, alts, counts, previous, genetic_map):
    bp = np.asarray(positions, dtype=np.int64)
    gaps = genetic_map.project(contig, bp if previous is None else np.r_[previous, bp])
    return VariantBlock(contig, samples, bp, "".join(refs), "".join(alts), counts.swapaxes(0, 1),
                        previous, gaps.intervals_morgans, gaps.fallback_bp)


def _check_end(path, *, last_row=None):
    """Reject a missing final BGZF block or an unterminated text record."""
    with open(path, "rb", buffering=0) as stream:
        head = stream.read(16)
        if head.startswith(b"\x1f\x8b"):
            if head[12:16] != b"BC\x02\x00":
                return  # Ordinary gzip has no BGZF end block.
            end = _BGZF_EOF
        elif head.startswith(b"BCF"):
            return  # Uncompressed binary records have no end marker.
        else:
            end = last_row or b"\n"
        if stream.seek(0, os.SEEK_END) >= len(end):
            stream.seek(-len(end), os.SEEK_END)
            if stream.read() == end:
                return
    raise ValueError(f"{path}: missing end marker or incomplete final record, possibly truncated")


@njit(cache=True)
def _text_ad(raw, column, out):
    """Decode one sample row into the same pairs and sentinels as native BCF.

    This reader owns an ordered stream. Independent regions run in parallel.
    Splitting every sample and reformatting pairs took 2.7–4.3 times as long
    as the native stream on a million cells. Keep one cursor across the row.
    """
    left = 0
    size = len(raw)
    for sample in range(len(out)):
        field = 0
        while field < column and left < size and raw[left] != ord("\t"):
            if raw[left] == ord(":"):
                field += 1
            left += 1
        right = left
        while right < size and raw[right] != ord(":") and raw[right] != ord("\t"):
            right += 1
        # A trailing field may be omitted. A dot can mean the whole pair.
        if field < column or (right == left + 1 and raw[left] == ord(".")):
            out[sample, 0] = out[sample, 1] = _MISSING
        else:
            for allele in range(2):
                if allele:
                    if left >= right or raw[left] != ord(","):
                        return False
                    left += 1
                if left >= right:
                    return False
                if raw[left] == ord("."):
                    value = _MISSING
                    left += 1
                else:
                    if raw[left] == ord("+"):
                        left += 1
                    first = left
                    value = 0
                    while left < right and ord("0") <= raw[left] <= ord("9"):
                        value = value * 10 + raw[left] - ord("0")
                        if value > 2**31 - 1:
                            return False
                        left += 1
                    if left == first:
                        return False
                out[sample, allele] = value
            if left != right:
                return False
        while right < size and raw[right] != ord("\t"):
            right += 1
        left = right + 1
    return left == size + 1


class _TextRecord:
    """VCF text adapter for the shared admission, AD and export checks."""

    def __init__(self, line, n):
        fields = line.rstrip("\r\n").split("\t", 9)
        if len(fields) != 10 or fields[9].count("\t") != n - 1:
            raise ValueError("missing or surplus VCF sample columns")
        self.n = n
        self.CHROM = fields[0]
        digits = fields[1].removeprefix("+")
        if not digits.isascii() or not digits.isdecimal():
            raise ValueError(f"{self.CHROM}: expected decimal VCF POS, got {fields[1]!r}")
        bp = int(digits)
        # Tabix reads a leading zero as octal. Decimal and octal agree
        # only below 8. Reject ambiguity before filtering a window's hits.
        if not 1 <= bp <= 2**63 - 1 or (digits.startswith("0") and bp >= 8):
            raise ValueError(f"{self.CHROM}: use an unambiguous positive int64 POS, got {fields[1]!r}")
        self.start = bp - 1
        self.REF = fields[3]
        self.end = self.start + len(self.REF)
        self.ALT = fields[4].split(",")
        self.FORMAT = fields[8].split(":")
        self.cells = fields[9]

    def gt_alleles(self, rows):
        """Decode selected GT cells for export, retaining each partial call."""
        column = self.FORMAT.index("GT")
        for cell in np.asarray(self.cells.split("\t"), dtype=object)[rows]:
            fields = cell.split(":", column + 1)
            call = fields[column] if column < len(fields) else "."
            # VCF 4.4 permits a phase indicator on the first allele too.
            if call.startswith(("/", "|")):
                call = call[1:]
            for token in re.split(r"[/|]", call):
                if token == ".":
                    yield -1
                elif token.isascii() and token.isdecimal():
                    yield int(token)
                else:
                    raise ValueError("invalid GT allele")

    def format(self, key):
        if key not in self.FORMAT:
            return None
        ad = np.empty((self.n, 2), dtype=np.int32)
        raw = np.frombuffer(self.cells.encode(), dtype=np.uint8)
        if _text_ad(raw, self.FORMAT.index(key), ad):
            return ad
        raise ValueError(f"{self.CHROM}:{self.start + 1}: expected REF and ALT depths or missing values in AD")


class _TextSource:
    """cyvcf2 can return a broken indexed VCF record after a FORMAT error.

    Accessing that record's AD can crash the process. Decode original text
    both in a stream and from Tabix so the same field checks apply.
    """

    def __init__(self, path, header, tabix):
        self.path = path
        self.samples = header.samples
        self.header_iter = header.header_iter
        self.tabix = tabix
        self.populated = set(tabix.contigs) if tabix is not None else set()

    def __iter__(self):
        with _uncompressed(self.path) as stream:
            for line in stream:
                if line.startswith(b"#CHROM\t"):
                    break
            for line in stream:
                yield _TextRecord(line.decode("utf-8"), len(self.samples))

    def __call__(self, region):
        if region.rsplit(":", 1)[0] in self.populated:
            for line in self.tabix.fetch(region=region):
                yield _TextRecord(line, len(self.samples))


@contextmanager
def _uncompressed(path):
    # File-system defaults can read several MiB per reader to sniff a header.
    with open(path, "rb", buffering=65536) as raw:
        if raw.peek(2).startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=raw) as stream:
                yield stream
        else:
            yield raw


def _is_text(path):
    try:
        with _uncompressed(path) as stream:
            return stream.read(3) != b"BCF"
    except (gzip.BadGzipFile, EOFError) as exc:
        raise ValueError(f"{path}: malformed or truncated gzip input") from exc


def _csi(path):
    index = str(path) + ".csi"
    return index if os.path.isfile(index) else None


@contextmanager
def _open(path, *, indexed=False):
    _check_end(path)
    with ExitStack() as stack:
        text = _is_text(path)
        # Opening the header by file handle prevents an old Tabix index
        # beside the source from silently adding undeclared contigs.
        source = str(path) if indexed and not text else stack.enter_context(open(path, "rb"))
        try:
            reader = stack.enter_context(VCF(source, lazy=True))
        except Exception as exc:
            raise ValueError(f"{path}: cannot open VCF/BCF header: {exc}") from exc
        tabix = None
        if indexed and text:
            from pysam import TabixFile

            try:
                tabix = stack.enter_context(TabixFile(str(path), index=_csi(path), encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"{path}: cannot open indexed VCF: {exc}") from exc
        yield _TextSource(path, reader, tabix) if text else reader


def _records(reader, region=None):
    # cyvcf2 raises a bare Exception for some malformed records.
    try:
        yield from reader if region is None else reader(region)
    except Exception as exc:
        where = "" if region is None else f" in indexed region {region}"
        raise ValueError(f"could not decode VCF/BCF record{where}: {exc}") from exc


def _window(reader, name, first, end):
    """Own starts in the inclusive 1-based interval, even on HTS overlap queries."""
    if not _CONTIG.fullmatch(name):
        raise ValueError(f"invalid indexed contig name {name!r}")
    for bound in (first,) if end is None else (first, end):
        if isinstance(bound, bool) or not isinstance(bound, Integral) or not 1 <= int(bound) <= 2**63 - 1:
            raise ValueError("expected positive int64 interval bounds in bp")
    if end is not None and end < first:
        raise ValueError("interval end precedes start")
    region = f"{name}:{first}-" if end is None else f"{name}:{first}-{end}"
    for record in _records(reader, region):
        position = record.start + 1
        # A failed indexed VCF parse (e.g. negative POS) can return a
        # zero-span record at bp 1. Reject it before accessing alleles.
        if record.CHROM != name or position < 1 or record.end < position:
            raise ValueError(f"unexpected record {record.CHROM}:{position} in {region}")
        # An indel starting before the left cut can span many later windows.
        if position >= first and (end is None or position <= end):
            yield record


def _groups(reader, declared, selected, indexed, intervals):
    if indexed or intervals is not None:
        for name in selected:
            try:
                first, end = (1, None) if intervals is None else intervals[name]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}: expected a pair of interval bounds in bp") from exc
            yield name, _window(reader, name, first, end)
        return
    # A single HTS stream must follow file order. Keep the original header
    # since HTSlib can silently add undeclared contigs while decoding.
    seen = set()
    for name, records in groupby(_records(reader), attrgetter("CHROM")):
        if name not in declared:
            raise ValueError(f"contig {name!r} missing from header")
        if name in seen:
            raise ValueError(f"records for {name} must be contiguous")
        seen.add(name)
        if name in selected:
            yield name, records


@contextmanager
def _source(path, contigs, indexed, intervals=None):
    from .variant_input import _header, _select

    if not isinstance(indexed, bool):
        raise ValueError("indexed must be a boolean")
    if intervals is not None:
        if contigs is not None or not isinstance(intervals, Mapping):
            raise ValueError("supply either contigs or a mapping of contigs to intervals")
        contigs = tuple(intervals)
    with _open(path, indexed=indexed or intervals is not None) as reader:
        declared, samples = _header(reader)
        selected = _select(declared, contigs)
        yield samples, selected, _groups(reader, declared, selected, indexed, intervals)


def read_variants(path, *, genetic_map: GeneticMap, block_sites=256, contigs=None, drops=None,
                  indexed=False, intervals=None) -> Iterator[VariantBlock]:
    """Read sorted VCF/BCF, preserving sample order and 1-based bp.

    Stream in file order by default. With a current index use indexed=True
    for full contigs in request order (default header order), or supply
    intervals={name: (first, end)} instead of contigs for inclusive start
    positions in mapping order. Each interval starts a fresh map projection.
    An optional drops dictionary receives per-contig Exclusions.

    Exhaust the iterator before publishing results or using final counters.
    No retained SNPs overall, an empty explicit selection or a complete map
    mismatch raises ValueError. Memory beyond the header, index and map is
    O(samples × block_sites + contigs).
    """
    if isinstance(block_sites, bool) or not isinstance(block_sites, Integral) or block_sites < 1:
        raise ValueError("block_sites must be a positive integer")
    if drops is not None and not isinstance(drops, MutableMapping):
        raise ValueError("drops must be a mutable mapping")
    retained = set()
    with _source(path, contigs, indexed, intervals) as (samples, selected, groups):
        if drops is not None:
            drops.update((name, Exclusions()) for name in selected)
        for name, records in groups:
            counts = None if drops is None else drops[name]
            for block in _blocks(name, records, samples, genetic_map, int(block_sites), drops=counts):
                retained.add(name)
                yield block
                del block  # Release our reference before allocating the next tile.
    if (contigs is not None or intervals is not None) and len(retained) != len(selected):
        missing = ", ".join(name for name in selected if name not in retained)
        raise ValueError(f"no retained SNPs for: {missing}")
    if not retained:
        raise ValueError("no unique biallelic SNPs")
    genetic_map.require_overlap(retained)


def depth_totals(depths, rows):
    """Sum observed components for one row or an AD tile, deciding eligibility before sample selection."""
    use_ad = np.any(depths >= 0, axis=(0, -1))
    ref, alt = np.maximum(depths[rows], 0).sum(axis=0, dtype=np.int64).T
    return ref, alt, use_ad


def _totals(record, depths, rows):
    # Eligibility is a property of the whole record, even if all observed
    # counts are zero or belong to samples excluded from this export.
    if depths is not None:
        ref, alt, use_ad = depth_totals(depths, rows)
        if use_ad:
            return ref, alt, "AD"
    if "GT" not in record.FORMAT:
        return 0, 0, "GT"
    if isinstance(record, _TextRecord):
        try:
            alleles = np.fromiter(record.gt_alleles(rows), dtype=np.int64)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{record.CHROM}:{record.start + 1}: invalid GT allele") from exc
    else:
        alleles = record.genotype.array()[rows, :-1]  # Last column is phase.
    # Both representations use negative values for missing alleles or padding.
    if np.any(alleles > 1):
        raise ValueError(f"{record.CHROM}:{record.start + 1}: expected biallelic GT")
    return np.count_nonzero(alleles == 0), np.count_nonzero(alleles == 1), "GT"


def allele_totals(path, contig, positions, samples=None, *, indexed=False) -> AlleleTotals:
    """Return export-only REF and ALT counts and source in requested bp order.

    Use a checked public VCF/BCF and an optional current index. Samples are
    a subset by ID, counted once each, defaulting to all. Sum observed AD
    components in int64. Only if AD is absent across the original sample
    axis count called GT alleles instead. The GT label includes zero totals
    when there are no calls. No GT value is used by read_variants.

    Raise ValueError on unknown samples or missing or excluded positions.
    Scratch and output scale with samples plus requested sites, apart from
    the header and index. The selected contig is checked in one pass.
    """
    with _source(path, (contig,), indexed) as (names, _, groups):
        return _count_alleles(contig, positions, samples, names, groups)


def _export_regions(reader, contig, positions, progress):
    """Visit requested starts in order on the already verified input.

    Cut at the largest gaps. A deletion spanning the chromosome can be
    seen at most once per seek, so use the same logarithmic seek bound
    as a staging cursor. Decode AD only at the requested coordinates.
    """
    count = len(positions)
    steps = np.diff(positions)
    cuts = np.flatnonzero(steps > 1)
    limit = int(positions[-1]).bit_length() - 1
    if len(cuts) > limit:
        cuts = np.sort(cuts[np.argpartition(-steps[cuts], limit)[:limit]])
    i = 0
    for end in (*cuts, count - 1):
        last = positions[end]
        for j, record in enumerate(_window(reader, contig, positions[i], last)):
            if progress is not None and j % 16384 == 0:
                progress()
            at = record.start + 1
            while i < end and positions[i] < at:
                i += 1
            if positions[i] == at:
                yield record
        i = end + 1


@contextmanager
def export_counter(path):
    """One lazy indexed source for export lookups across a managed run.

    The caller uses sorted positions and sample IDs validated at import.
    A single owner controls the HTS cursor. Missing-AD sites are the only
    sites at which the QC stage needs to revisit the source.
    """
    from .variant_input import _header

    lock = Lock()
    reader = None
    with ExitStack() as stack:
        def count(contig, positions, samples, *, progress=None):
            nonlocal reader
            with lock:
                if reader is None:
                    source = stack.enter_context(_open(path, indexed=True))
                    _, names = _header(source)
                    reader = source, names
                source, names = reader
                records = _export_regions(source, contig, positions, progress)
                return _count_alleles(contig, positions, samples, names, [(contig, records)])
        yield count


def _count_alleles(contig, positions, samples, names, groups):
    bp, restore = np.unique(marker_vector(positions), return_inverse=True)
    if bp[0] < 1:
        raise ValueError("expected positive positions in bp")
    ref, alt = np.empty((2, len(bp)), dtype=np.int64)
    source = np.empty(len(bp), dtype="U2")
    i = 0
    rows = slice(None)
    if samples is not None:
        if isinstance(samples, str):
            raise ValueError("supply a collection of sample names")
        chosen = set(samples)
        if chosen.difference(names):
            raise ValueError("sample missing from VCF/BCF header")
        rows = np.array([name in chosen for name in names])
    for _, records in groups:
        for position, _, _, depths, record in _sites(records, len(names), Exclusions()):
            if i < len(bp) and position == bp[i]:
                ref[i], alt[i], source[i] = _totals(record, depths, rows)
                i += 1
    if i < len(bp):
        raise ValueError(f"{contig}:{bp[i]}: no retained SNP for export")
    return AlleleTotals(ref[restore], alt[restore], source[restore])


# A synthetic marker has two coded alleles but no physical bases. Give
# all twelve assignments equal opportunity, independently of read bias.
_SNP_PAIRS = tuple((x, y) for x in "ACGT" for y in "ACGT" if x != y)


def _label_ids(contig, start, count):
    """Dedicated stream indexed by public chromosome and marker ordinal.

    One raw word per site permits direct access by parallel BCF encoders.
    The imbalance from reducing one uint64 modulo twelve is below 2^-63.
    """
    seed = int.from_bytes(blake2b(contig.encode(), digest_size=16).digest(), "little")
    stream = np.random.PCG64(seed)
    stream.advance(int(start))
    return stream.random_raw(count) % len(_SNP_PAIRS)


def write_variants(path, observations: Observations):
    """Write one simulate_cross observation set to a new .vcf or .bcf file.

    Encode 0 as REF, 1 as ALT. Only public identifiers, positions and AD enter
    the file. The portable subset uses positive signed int32 bp, nonnegative
    int32 counts and whitespace-free names. No index is needed for streaming.
    """
    path = Path(path)
    chrom, samples = observations.contig, observations.samples
    bp, ad = observations.positions_bp, observations.ad
    if path.suffix not in (".vcf", ".bcf"):
        raise ValueError("choose a .vcf or .bcf destination")
    if any(not name.isprintable() or any(c.isspace() for c in name) for name in (chrom, *samples)):
        raise ValueError("VCF identifiers must be printable without whitespace")
    if not _CONTIG.fullmatch(chrom):
        raise ValueError("invalid VCF contig name")
    limit = np.iinfo(np.int32).max
    if bp[-1] > limit or ad.max() > limit:
        raise ValueError("positions and AD components must fit in signed int32")
    # Match Writer.from_string's built-in version to avoid two fileformat lines.
    header = (
        "##fileformat=VCFv4.2\n"
        f"##contig=<ID={chrom}>\n"
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allele depths">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(samples) + "\n"
    )
    # This writer needs a filename even when it accepts an open file object.
    # Only link a closed file, without replacing an existing destination.
    with NamedTemporaryFile(dir=path.parent) as stage:
        writer = Writer.from_string(stage.name, header, mode="wb" if path.suffix == ".bcf" else "w")
        try:
            sites = [writer.variant_from_string(
                f"{chrom}\t1\t.\t{x}\t{y}\t.\tPASS\t.\tAD" + "\t.,." * len(samples))
                for x, y in _SNP_PAIRS]
            labels = _label_ids(chrom, 0, len(bp))
            for index, position in enumerate(bp):
                site = sites[labels[index]]
                site.set_pos(int(position) - 1)
                site.set_format("AD", np.ascontiguousarray(ad[:, index], dtype=np.int32))
                if writer.write_record(site) != 0:
                    raise OSError(f"error writing {path} at {chrom}:{position}")
            last_row = str(site).encode() if path.suffix == ".vcf" else None
        finally:
            writer.close()
        _check_end(stage.name, last_row=last_row)
        os.link(stage.name, path)
