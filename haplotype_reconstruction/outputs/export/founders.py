"""Founder products of one chromosome.

Founder tracks (product ``tracks``): one gzip CSV per chromosome with contig/component/pos/h0/h1/... columns,
one row per panel site.
Cells are the released calls 0 / 1, or `.` where the panel withholds the allele (no imputation). Column hk is
founder row k of this segment: founder labels are segment-local (H0 of two segments is not one founder).

Founder VCF (product ``founders``): one BCF/VCF.gz per chromosome at the rows of an export.sites table, FORMAT GT
haploid, one column ``c<C>_H<k>`` per founder row k of every release segment C. A column has calls only inside its
segment's span (first to last panel position): the released call at the component's panel sites, `.` at a span
site without a panel allele, and in a full-length file the common allele at sites removed by r5 alone (`.` at sites
removed by r1-r4). Outside its span a column is `.`, so no column implies an identity across release segments.
Source inference components and segment indices are retained in the manifest and VCF header.
"""

from __future__ import annotations

import csv
import gzip
import io
from collections import defaultdict
from pathlib import Path

import numpy as np

from ...core.errors import InvariantError
from ...core.files import atomic_path
from ...core.release import writer_release
from ..reports.tables import write_text_table
from .records import SiteTable
from .vcf import (
    FILEFORMAT,
    BCFWriter,
    RecordWriter,
    bcf_filter_table,
    common_allele_line,
    contig_line,
    site_header_lines,
)

_ALLELE_BYTES = np.array([46, 48, 49], dtype=np.uint8)  # '.', '0', '1'
_HAPLOID_BCF = np.array([0, 2, 4], dtype=np.int32)  # bcf_gt_missing, bcf_gt_unphased(0), bcf_gt_unphased(1)
# Sites formatted at once: the text temporaries stay below ~20 bytes x founder rows x CHUNK_SITES.
CHUNK_SITES = 1 << 16
# Founder VCF rows formatted at once per component (text lists of founder rows x VCF_CHUNK_SITES).
VCF_CHUNK_SITES = 4096


def _csv_escape(value: str) -> str:
    """Format one scalar cell using csv.writer rules (escaping quotes/commas/newlines identically)."""
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow([value])
    return buf.getvalue()


def write_founder_tracks(path: Path, contig: str, panels) -> None:
    """One wide CSV per contig; component distinguishes the segment-local founder rows."""
    path = Path(path)
    width = max((len(calls) for _, calls in panels), default=0)
    escaped_contig = _csv_escape(str(contig))
    with atomic_path(path) as temporary, temporary.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, mtime=0, fileobj=raw) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["contig", "component", "pos", *(f"h{row}" for row in range(width))])
                for component, (positions, calls) in enumerate(panels):
                    n_founders = len(calls)
                    pad = width - n_founders
                    row_suffix_bytes = 2 * n_founders + pad + 1
                    prefix = f"{escaped_contig},{component},"
                    n_sites = len(positions)
                    for start in range(0, n_sites, CHUNK_SITES):
                        stop = min(n_sites, start + CHUNK_SITES)
                        chunk_len = stop - start
                        buf = np.full((chunk_len, row_suffix_bytes), 44, dtype=np.uint8)  # ','
                        if n_founders:
                            buf[:, 1 : 2 * n_founders : 2] = _ALLELE_BYTES[calls[:, start:stop].T + 1]
                        buf[:, -1] = 10  # '\n'
                        tails = buf.tobytes().decode("ascii").splitlines(True)
                        pos_list = positions[start:stop].tolist()
                        handle.write(
                            "".join(f"{prefix}{pos}{tail}" for pos, tail in zip(pos_list, tails, strict=True))
                        )


def vcf_column(component: int, row: int) -> str:
    """The founder VCF column of founder row ``row`` of component ``component``."""
    return f"c{component}_H{row}"


def component_record(
    contig: str,
    component: int,
    positions: np.ndarray,
    calls: np.ndarray,
    stage: str,
    filename: str | None = None,
    vcf_file: str | None = None,
    withheld: int | None = None,
    release_segment: dict | None = None,
) -> dict:
    """The manifest entry of one exported component (``filename``: its contig track CSV; ``vcf_file``: the founder VCF
    holding its columns; ``withheld``: alleles released as '.' because no painted carrier observes them)."""
    positions = np.asarray(positions)
    if not len(positions):
        raise InvariantError(f"{contig}: component {component} has no panel sites")
    calls = np.asarray(calls)
    entry = dict(contig=contig, component=component)
    if release_segment is not None:
        entry.update(release_segment)
    if filename is not None:
        entry["local_columns"] = {f"H{row}": str(row) for row in range(len(calls))}
    entry.update(
        first_position=int(positions[0]),
        last_position=int(positions[-1]),
        markers=len(positions),
        called_alleles=int((calls >= 0).sum()),
        missing_alleles=int((calls < 0).sum()),
        founder_stage=stage,
    )
    if withheld is not None:
        entry["withheld_unobserved_alleles"] = int(withheld)
    if filename is not None:
        entry["file"] = filename
    if vcf_file is not None:
        entry["vcf_file"] = vcf_file
        entry["vcf_columns"] = [vcf_column(component, row) for row in range(len(calls))]
    return entry


def founder_values(sites: SiteTable, panels, release_segments=None) -> list[tuple[int, int, np.ndarray]]:
    """Per component (row range [lo, hi) of ``sites`` covered by its span, int8 [K, hi - lo] alleles): the panel
    calls at its sites, the common allele at sites removed by r5 alone, -1 elsewhere."""
    rows = sites.positions
    blocks = []
    for component, (positions, calls) in enumerate(panels):
        positions = np.asarray(positions, dtype=np.int64)
        if not len(positions):
            raise InvariantError(f"{sites.contig}: component {component} has no panel sites")
        lo = int(np.searchsorted(rows, positions[0], side="left"))
        hi = int(np.searchsorted(rows, positions[-1], side="right"))
        columns = np.searchsorted(rows, positions)
        if (
            np.any(columns >= len(rows))
            or not np.array_equal(rows[np.minimum(columns, len(rows) - 1)], positions)
            or not sites.kept[columns].all()
        ):
            raise InvariantError(f"{sites.contig}: component {component} has panel sites that are not kept sites")
        values: np.ndarray = np.full((len(calls), hi - lo), -1, dtype=np.int8)
        values[:, columns - lo] = calls
        common = sites.common[lo:hi]
        fill = common >= 0  # set only at sites removed by r5 alone (never panel sites)
        values[:, fill] = common[fill]
        if release_segments is not None:
            no_fill = release_segments[component].get("r5_withheld_rows", ())
            if len(no_fill):
                values[np.ix_(no_fill, np.flatnonzero(fill))] = -1
        blocks.append((lo, hi, values))
    return blocks


def _iter_boundary_covers(blocks, boundaries):
    """Yield ``(a, b, cover)`` for each consecutive boundary pair in O(C_seg log C_seg + sum |cover| log |cover|)."""
    starts: dict[int, list[int]] = defaultdict(list)
    stops: dict[int, list[int]] = defaultdict(list)
    for index, (lo, hi, _) in enumerate(blocks):
        if lo < hi:
            starts[lo].append(index)
            stops[hi].append(index)
    active: set[int] = set()
    for a, b in zip(boundaries[:-1], boundaries[1:], strict=False):
        if a in stops:
            active.difference_update(stops[a])
        if a in starts:
            active.update(starts[a])
        yield a, b, (sorted(active) if active else ())


def _founder_chunk_sites(total_cols: int) -> int:
    if total_cols <= 0:
        return VCF_CHUNK_SITES
    return max(1, min(VCF_CHUNK_SITES, (1 << 20) // total_cols))


def write_founder_vcf(
    path: Path,
    sites: SiteTable,
    panels,
    stage: str,
    *,
    synthetic: bool,
    file_format: str,
    withheld=None,
    release_segments=None,
    threads: int = 1,
) -> None:
    """Write the founder VCF of one chromosome (module docstring) to ``path`` (format "bcf" or "vcf").

    ``panels``: [(positions int64 [L_c], released int8 [K_c, L_c])] in component order; ``withheld``: alleles
    per component released as '.' because no painted carrier observes them (header ##component lines).
    """

    contig = sites.contig
    panels = [(np.asarray(positions, dtype=np.int64), np.asarray(calls, dtype=np.int8)) for positions, calls in panels]
    blocks = founder_values(sites, panels, release_segments)
    columns = [vcf_column(component, row) for component, (_, calls) in enumerate(panels) for row in range(len(calls))]
    length = (int(sites.positions[-1]) if len(sites.positions) else 0) if synthetic else sites.contig_length
    header_parts = [
        FILEFORMAT,
        "##source=haplotype-reconstruction\n",
        f"##haplotype_reconstruction_release={writer_release()}\n",
        contig_line(contig, length),
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Founder allele (haploid): 0 REF, 1 ALT, . unknown '
        '(withheld, or no painted carrier observes it) or outside the column\'s component; no imputation">\n',
        site_header_lines(sites),
        '##founder_columns="cC_Hk is founder row k of release segment C of this chromosome. Founder labels '
        "are segment-local: columns of different segments (c0_H1, c1_H1) are not implied to be one "
        "founder. A column has calls only inside its segment's span (first to last panel position; "
        '##component lines) and . outside it; inside the span . marks an allele the panel withholds"\n',
        f"##founder_stage={stage}\n",
    ]
    for component, (positions, calls) in enumerate(panels):
        unobserved = "" if withheld is None else f",UnobservedWithheld={int(withheld[component])}"
        release_info = ""
        if release_segments is not None:
            segment = release_segments[component]
            release_info = (
                f",SourceComponent={segment['source_component']},"
                f"SegmentIndex={segment['segment_index']},"
                f"AmbiguousWithheld={segment['withheld_ambiguous_alleles']}"
            )
        header_parts.append(
            f"##component=<ID=c{component},Start={int(positions[0])},End={int(positions[-1])},"
            f"Founders={len(calls)},Sites={len(positions)}{unobserved}{release_info}>\n"
        )
    if release_segments is not None:
        for component, segment in enumerate(release_segments):
            for number, detail in enumerate(segment.get("count_unverified", ())):
                first, last = detail["uncertainty_interval"]
                header_parts.append(
                    f"##founder_count_verification=<ID=c{component}u{number},Status=count_unverified,"
                    f"SourceComponent={segment['source_component']},SegmentIndex={segment['segment_index']},"
                    f"Start={first},End={last},Cause={detail['cause']},"
                    f"DomainSize={detail['domain_size']},Evaluated={detail['evaluated']}>\n"
                )
            for number, detail in enumerate(segment.get("continuation_unverified", ())):
                first, last = detail["uncertainty_interval"]
                header_parts.append(
                    f"##founder_continuation_verification=<ID=c{component}v{number},"
                    f"Status=continuation_unverified,SourceComponent={segment['source_component']},"
                    f"SegmentIndex={segment['segment_index']},Start={first},End={last},"
                    f"Cause={detail['cause']},Alternatives={detail['alternative_count']},"
                    f"ObservedIntervals={len(detail['local_disagreement_intervals'])}>\n"
                )
            for number, detail in enumerate(segment.get("ambiguity", ())):
                first, last = detail["uncertainty_interval"]
                header_parts.append(
                    f"##founder_ambiguity=<ID=c{component}a{number},SourceComponent="
                    f"{segment['source_component']},SegmentIndex={segment['segment_index']},"
                    f"Start={first},End={last},Reason={detail['kind']},"
                    f"Alternatives={detail['alternative_count']}>\n"
                )
    if withheld is not None:
        header_parts.append(
            f"##unobserved_founder_alleles={int(sum(withheld))}\n"
            '##unobserved_founder_alleles_rule="a founder allele is written as . when no sample whose '
            'published painting (at the shared release posterior) names that founder at the site has read depth '
            'there (release 2.2; published calls 4.36)"\n'
        )
    if sites.full_length:
        header_parts.append(common_allele_line())
        if release_segments is not None:
            header_parts.append(
                '##assembly_ambiguity_r5="r5 filling cannot bridge release segments or restore a row '
                'withheld for evaluated unresolved assembly content"\n'
            )
    if synthetic:
        header_parts.append('##synthetic_alleles="A/C encode abstract simulated 0/1; not reference-genome bases"\n')
    header_parts.append(
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO" + ("\tFORMAT\t" + "\t".join(columns) if columns else "") + "\n"
    )
    header = "".join(header_parts)
    col_offsets: list[int] = []
    total_cols = 0
    for _, calls in panels:
        col_offsets.append(total_cols)
        total_cols += len(calls)
    n_rows = len(sites.positions)
    # Row ranges with one set of covering components (spans are disjoint in practice; overlaps are handled).
    boundaries = sorted({0, n_rows, *(lo for lo, _, _ in blocks), *(hi for _, hi, _ in blocks)})
    if file_format == "bcf":
        _write_founder_bcf(path, header, sites, blocks, col_offsets, total_cols, boundaries, threads=threads)
        return

    rows = sites.positions.tolist()
    refs = sites.ref.tolist()
    alts = sites.alt.tolist()
    filters = sites.filters()
    writer = RecordWriter(path, header, "vcf", threads=threads)
    dot_tail = ("\tGT\t" + "\t".join(["."] * total_cols) + "\n") if total_cols else "\n"

    def write_lines(lines: list[str]) -> None:
        if not lines:
            return
        joined = "".join(lines)
        raw = joined.encode()
        if len(raw) == len(joined):
            line_ends = np.cumsum([len(line) for line in lines], dtype=np.int64)
        else:
            line_ends = np.cumsum([len(line.encode()) for line in lines], dtype=np.int64)
        writer.write_chunk(np.frombuffer(raw, dtype=np.uint8), line_ends)

    step = _founder_chunk_sites(total_cols)
    try:
        for a, b, cover in _iter_boundary_covers(blocks, boundaries):
            if not total_cols or not cover:
                for start in range(a, b, step):
                    stop = min(b, start + step)
                    lines = [
                        f"{contig}\t{rows[row]}\t.\t{refs[row]}\t{alts[row]}\t.\t{filters[row]}\t.{dot_tail}"
                        for row in range(start, stop)
                    ]
                    write_lines(lines)
                continue
            suffix_width = 4 + 2 * total_cols
            for start in range(a, b, step):
                stop = min(b, start + step)
                chunk_len = stop - start
                # Vectorized byte formatting of "\tGT\t<c0>\t<c1>...\n" for all rows in chunk.
                geno = np.full((chunk_len, suffix_width), 9, dtype=np.uint8)  # '\t'
                geno[:, 1] = 71  # 'G'
                geno[:, 2] = 84  # 'T'
                geno[:, 4::2] = 46  # '.'
                geno[:, -1] = 10  # '\n'
                for index in cover:
                    lo, _, values = blocks[index]
                    c0 = col_offsets[index]
                    c1 = c0 + values.shape[0]
                    geno[:, 4 + 2 * c0 : 4 + 2 * c1 : 2] = _ALLELE_BYTES[values[:, start - lo : stop - lo].T + 1]
                tails = geno.tobytes().decode("ascii").splitlines(True)
                lines = [
                    f"{contig}\t{rows[row]}\t.\t{refs[row]}\t{alts[row]}\t.\t{filters[row]}\t.{tail}"
                    for row, tail in zip(range(start, stop), tails, strict=True)
                ]
                write_lines(lines)
    finally:
        writer.close()


def _write_founder_bcf(
    path: Path,
    header: str,
    sites: SiteTable,
    blocks: list[tuple[int, int, np.ndarray]],
    col_offsets: list[int],
    total_cols: int,
    boundaries: list[int],
    *,
    threads: int,
) -> None:
    """Direct binary BCF writer for founder haploid genotypes (zero text round-trip, checked htslib status)."""
    writer = BCFWriter(path, header, threads=threads)
    try:
        n_rows = len(sites.positions)
        if not n_rows:
            return
        rid = writer.contig_id(sites.contig)
        filt_table, _filt_keepalive = bcf_filter_table(writer, sites)
        allele_cache: dict[tuple[str, str], bytes] = {}
        refs = sites.ref.tolist()
        alts = sites.alt.tolist()
        bits_list = sites.removed_bits.tolist() if sites.full_length else None

        step = _founder_chunk_sites(total_cols)
        for a, b, cover in _iter_boundary_covers(blocks, boundaries):
            for start in range(a, b, step):
                stop = min(b, start + step)
                chunk_len = stop - start
                allele_pairs = []
                for row in range(start, stop):
                    pair = (refs[row], alts[row])
                    encoded = allele_cache.get(pair)
                    if encoded is None:
                        encoded = allele_cache[pair] = f"{pair[0]},{pair[1]}".encode("ascii")
                    allele_pairs.append(encoded)
                if bits_list is None:
                    filter_ids = [(None, 0)] * chunk_len
                else:
                    filter_ids = [filt_table[bits_list[row]] for row in range(start, stop)]
                if not total_cols:
                    gt_chunk = None
                else:
                    gt_chunk = np.zeros((chunk_len, total_cols), dtype=np.int32)
                    for index in cover:
                        lo, _, values = blocks[index]
                        c0 = col_offsets[index]
                        c1 = c0 + values.shape[0]
                        gt_chunk[:, c0:c1] = _HAPLOID_BCF[values[:, start - lo : stop - lo].T + 1]
                writer.write_haploid_gt_chunk(rid, sites.positions[start:stop], allele_pairs, filter_ids, gt_chunk)
    finally:
        writer.close()


IDENTITY_COLUMNS = (
    "contig",
    "column",
    "export_component",
    "founder_row",
    "source_stage",
    "source_component",
    "source_row",
    "block",
    "left_position",
    "right_position",
    "left_local_row",
    "right_local_row",
    "left_partners",
    "right_partners",
    "at_release_break",
    "reason",
    "method",
    "status",
)


def identity_rows(records):
    """Already-decided flags in contig then source enumeration order."""
    for contig, stage, flags in records:
        for flag in flags:
            yield (
                contig,
                vcf_column(flag.export_component, flag.founder_row),
                flag.export_component,
                flag.founder_row,
                stage,
                flag.source_component,
                flag.source_row,
                flag.block,
                flag.left_position,
                flag.right_position,
                flag.left_local_row,
                flag.right_local_row,
                ",".join(vcf_column(flag.left_partner_component, row) for row in flag.left_partners),
                ",".join(vcf_column(flag.export_component, row) for row in flag.right_partners),
                int(flag.at_release_break),
                flag.reason,
                flag.method,
                flag.status,
            )


def write_identity_flags(path: Path, records) -> Path:
    """Publish the single founder-identity CSV without making an identity decision."""
    return write_text_table(path, IDENTITY_COLUMNS, identity_rows(records))
