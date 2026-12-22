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
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ...core.errors import InvariantError
from ...core.files import atomic_path
from ...core.positions import insertion_indices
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
_LOG = logging.getLogger(__name__)
# Warn before emitting an unusually large wide founder VCF/BCF matrix (sites x total segment columns).
# Keeps the existing public wide column contract intact while flagging fragmented releases.
WIDE_MATRIX_WARN_CELLS = 10**9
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
    # Project all ordered release segments in one scan of the evidence positions.
    all_positions = np.concatenate([p for p, _ in panels]) if panels else np.empty(0, np.int64)
    projected = insertion_indices(rows, all_positions)
    cursor = 0
    for component, (positions, calls) in enumerate(panels):
        positions = np.asarray(positions, dtype=np.int64)
        if not len(positions):
            raise InvariantError(f"{sites.contig}: component {component} has no panel sites")
        columns = projected[cursor:cursor + len(positions)]
        cursor += len(positions)
        lo, hi = int(columns[0]), int(columns[-1]) + 1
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


def _format_release_header_line(
    channel: str,
    rec_tag: str,
    detail: Mapping,
    first_comp: int,
    last_comp: int,
    src: int,
    first_seg: int,
    last_seg: int,
) -> str:
    first, last = detail["uncertainty_interval"]
    if first_comp == last_comp and first_seg == last_seg:
        loc = f"SourceComponent={src},SegmentIndex={first_seg}"
    else:
        loc = (
            f"SourceComponent={src},SegmentStart={first_seg},SegmentEnd={last_seg},"
            f"ComponentStart={first_comp},ComponentEnd={last_comp}"
        )
    if channel == "count_unverified":
        capped = ",DomainSizeCapped=true" if detail.get("combinations_capped") else ""
        return (
            f"##founder_count_verification=<ID=u{rec_tag},Status=count_unverified,{loc},"
            f"Start={first},End={last},Cause={detail['cause']},"
            f"DomainSize={detail['domain_size']}{capped},Evaluated={detail['evaluated']}>\n"
        )
    if channel == "continuation_unverified":
        return (
            f"##founder_continuation_verification=<ID=v{rec_tag},Status=continuation_unverified,{loc},"
            f"Start={first},End={last},Cause={detail['cause']},Alternatives={detail['alternative_count']},"
            f"ObservedIntervals={len(detail['local_disagreement_intervals'])}>\n"
        )
    return (
        f"##founder_ambiguity=<ID=a{rec_tag},{loc},"
        f"Start={first},End={last},Reason={detail['kind']},"
        f"Alternatives={detail['alternative_count']}>\n"
    )


def _header_dedup_key(channel: str, detail: Mapping, src: int) -> tuple:
    first, last = detail["uncertainty_interval"]
    if channel == "count_unverified":
        return (
            channel,
            src,
            int(first),
            int(last),
            detail["cause"],
            detail["domain_size"],
            bool(detail.get("combinations_capped", False)),
            detail["evaluated"],
        )
    if channel == "continuation_unverified":
        return (
            channel,
            src,
            int(first),
            int(last),
            detail["cause"],
            detail["alternative_count"],
            len(detail["local_disagreement_intervals"]),
        )
    return (channel, src, int(first), int(last), detail["kind"], detail["alternative_count"])


def _append_release_run(runs: list[list[int]], component: int, src: int, seg_i: int) -> None:
    if not runs:
        runs.append([component, component, src, seg_i, seg_i])
        return
    run = runs[-1]
    if component == run[1]:
        return
    if component != run[1] + 1 or src != run[2] or seg_i != run[4] + 1:
        runs.append([component, component, src, seg_i, seg_i])
        return
    run[1] = component
    run[4] = seg_i


def _emit_release_runs(
    lines: list[str], channel: str, idx: int, detail: Mapping, runs: Sequence[Sequence[int]]
) -> None:
    if len(runs) == 1:
        lines.append(_format_release_header_line(channel, str(idx), detail, *runs[0]))
        return
    for run_i, run in enumerate(runs):
        lines.append(_format_release_header_line(channel, f"{idx}_{run_i}", detail, *run))


def _founder_release_header_lines(
    release_segments: Sequence[Mapping],
    release_records: Mapping[str, Sequence[Mapping]] | None = None,
) -> list[str]:
    """Emit each unique verification/ambiguity record once per contiguous per-source segment run."""
    lines: list[str] = []
    channels = ("count_unverified", "continuation_unverified", "ambiguity")
    for channel in channels:
        idx_key = f"{channel}_indices"
        table = () if release_records is None else release_records.get(channel, ())
        if bool(table) or any(idx_key in segment for segment in release_segments):
            if not table:
                continue
            runs_by_idx: dict[int, list[list[int]]] = {}
            for component, segment in enumerate(release_segments):
                idxs = segment.get(idx_key, ())
                if not idxs:
                    continue
                src = int(segment["source_component"])
                seg_i = int(segment["segment_index"])
                for idx in idxs:
                    _append_release_run(runs_by_idx.setdefault(int(idx), []), component, src, seg_i)
            for idx, detail in enumerate(table):
                runs = runs_by_idx.get(idx)
                if runs:
                    _emit_release_runs(lines, channel, idx, detail, runs)
            continue
        records: list[Mapping] = []
        runs_list: list[list[list[int]]] = []
        by_id: dict[tuple[int, int], tuple[Mapping, int]] = {}
        by_key: dict[tuple, int] = {}
        for component, segment in enumerate(release_segments):
            items = segment.get(channel, ())
            if not items:
                continue
            src = int(segment["source_component"])
            seg_i = int(segment["segment_index"])
            for detail in items:
                id_key = (id(detail), src)
                cached = by_id.get(id_key)
                if cached is not None and cached[0] is detail:
                    rec_idx = cached[1]
                else:
                    dkey = _header_dedup_key(channel, detail, src)
                    rec_idx = by_key.get(dkey, -1)
                    if rec_idx < 0:
                        rec_idx = len(records)
                        records.append(detail)
                        runs_list.append([])
                        by_key[dkey] = rec_idx
                    by_id[id_key] = (detail, rec_idx)
                _append_release_run(runs_list[rec_idx], component, src, seg_i)
        for rec_idx, (detail, runs) in enumerate(zip(records, runs_list, strict=True)):
            _emit_release_runs(lines, channel, rec_idx, detail, runs)
    return lines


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
    release_records: Mapping[str, Sequence[Mapping]] | None = None,
    threads: int = 1,
    warn_cells: int | None = WIDE_MATRIX_WARN_CELLS,
    max_cells: int | None = None,
) -> None:
    """Write the founder VCF of one chromosome (module docstring) to ``path`` (format "bcf" or "vcf").

    ``panels``: [(positions int64 [L_c], released int8 [K_c, L_c])] in component order; ``withheld``: alleles
    per component released as '.' because no painted carrier observes them (header ##component lines).
    """

    contig = sites.contig
    panels = [(np.asarray(positions, dtype=np.int64), np.asarray(calls, dtype=np.int8)) for positions, calls in panels]
    col_offsets: list[int] = []
    total_cols = 0
    for _, calls in panels:
        col_offsets.append(total_cols)
        total_cols += len(calls)
    n_rows = len(sites.positions)
    total_cells = n_rows * total_cols
    if max_cells is not None and total_cells > max_cells:
        raise ValueError(
            f"{contig}: wide founder {file_format.upper()} matrix has {total_cells:,} cells "
            f"({n_rows:,} sites x {total_cols:,} columns across {len(panels):,} release segments), "
            f"exceeding max_cells={max_cells:,}; export product 'tracks' for O(L * K) long-format output"
        )
    if warn_cells is not None and total_cells >= warn_cells:
        _LOG.warning(
            "%s: writing wide founder %s matrix of %s cells (%s sites x %s columns across %s release segments); "
            "use --products samples tracks for segment-local calls in O(L * K) cells without r5-only fills",
            contig,
            file_format.upper(),
            f"{total_cells:,}",
            f"{n_rows:,}",
            f"{total_cols:,}",
            f"{len(panels):,}",
        )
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
        header_parts.extend(_founder_release_header_lines(release_segments, release_records))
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
    # Row ranges with one set of covering components (spans are disjoint in practice; overlaps are handled).
    bounds = {0, n_rows, *(lo for lo, _, _ in blocks), *(hi for _, hi, _ in blocks)}
    boundaries = np.sort(np.fromiter(bounds, dtype=np.int64), kind="stable").tolist()
    if file_format == "bcf":
        _write_founder_bcf(path, header, sites, blocks, col_offsets, total_cols, boundaries, threads=threads)
        return

    rows = sites.positions.tolist()
    refs = sites.ref.tolist()
    alts = sites.alt.tolist()
    filters = sites.filters()
    writer = RecordWriter(path, header, "vcf", threads=threads)
    contig_b = contig.encode("utf-8")
    dot_tail_b = (b"\tGT" + b"\t." * total_cols + b"\n") if total_cols else b"\n"
    filt_b_cache: dict[str, bytes] = {}

    def _row_prefix(row: int) -> bytes:
        flt = filters[row]
        fb = filt_b_cache.get(flt)
        if fb is None:
            fb = filt_b_cache[flt] = f"\t.\t{flt}\t.".encode("utf-8")
        return contig_b + f"\t{rows[row]}\t.\t{refs[row]}\t{alts[row]}".encode("ascii") + fb

    def write_byte_lines(byte_lines: list[bytes]) -> None:
        if not byte_lines:
            return
        raw = b"".join(byte_lines)
        line_ends = np.cumsum([len(line) for line in byte_lines], dtype=np.int64)
        writer.write_chunk(np.frombuffer(raw, dtype=np.uint8), line_ends)

    step = _founder_chunk_sites(total_cols)
    try:
        for a, b, cover in _iter_boundary_covers(blocks, boundaries):
            if not total_cols or not cover:
                for start in range(a, b, step):
                    stop = min(b, start + step)
                    write_byte_lines([_row_prefix(row) + dot_tail_b for row in range(start, stop)])
                continue
            if len(cover) == 1:
                # Disjoint single-segment fast path (F250): format only the K active columns and reuse
                # constant left/right missing-column byte spans (zero UTF-8 decode/encode, zero O(L*total_cols) temp).
                index = cover[0]
                lo, _, values = blocks[index]
                c0 = col_offsets[index]
                k_cols = values.shape[0]
                c1 = c0 + k_cols
                left_b = b"\tGT" + b"\t." * c0
                right_b = b"\t." * (total_cols - c1) + b"\n"
                active_width = 2 * k_cols
                active_buf = np.empty((min(step, b - a), active_width), dtype=np.uint8)
                active_buf[:, 0::2] = 9  # '\t'
                for start in range(a, b, step):
                    stop = min(b, start + step)
                    chunk_len = stop - start
                    sub = active_buf[:chunk_len]
                    sub[:, 1::2] = _ALLELE_BYTES[values[:, start - lo : stop - lo].T + 1]
                    raw_active = memoryview(sub).cast("B")
                    byte_lines = [
                        _row_prefix(start + i)
                        + left_b
                        + raw_active[i * active_width : (i + 1) * active_width].tobytes()
                        + right_b
                        for i in range(chunk_len)
                    ]
                    write_byte_lines(byte_lines)
                continue
            suffix_width = 4 + 2 * total_cols
            geno_buf = np.full((min(step, b - a), suffix_width), 9, dtype=np.uint8)  # '\t'
            geno_buf[:, 1] = 71  # 'G'
            geno_buf[:, 2] = 84  # 'T'
            geno_buf[:, 4::2] = 46  # '.'
            geno_buf[:, -1] = 10  # '\n'
            for start in range(a, b, step):
                stop = min(b, start + step)
                chunk_len = stop - start
                geno = geno_buf[:chunk_len]
                for index in cover:
                    lo, _, values = blocks[index]
                    c0 = col_offsets[index]
                    c1 = c0 + values.shape[0]
                    geno[:, 4 + 2 * c0 : 4 + 2 * c1 : 2] = _ALLELE_BYTES[values[:, start - lo : stop - lo].T + 1]
                raw_geno = memoryview(geno).cast("B")
                byte_lines = [
                    _row_prefix(start + i) + raw_geno[i * suffix_width : (i + 1) * suffix_width].tobytes()
                    for i in range(chunk_len)
                ]
                write_byte_lines(byte_lines)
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
        # Reuse one pre-zeroed genotype matrix and clear only the active cover columns between chunks (F250).
        gt_buf = np.zeros((min(step, n_rows), total_cols), dtype=np.int32) if total_cols else None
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
                if gt_buf is None:
                    gt_chunk = None
                else:
                    gt_chunk = gt_buf[:chunk_len]
                    for index in cover:
                        lo, _, values = blocks[index]
                        c0 = col_offsets[index]
                        c1 = c0 + values.shape[0]
                        gt_chunk[:, c0:c1] = _HAPLOID_BCF[values[:, start - lo : stop - lo].T + 1]
                writer.write_haploid_gt_chunk(rid, sites.positions[start:stop], allele_pairs, filter_ids, gt_chunk)
                if gt_chunk is not None:
                    for index in cover:
                        c0 = col_offsets[index]
                        c1 = c0 + blocks[index][2].shape[0]
                        gt_chunk[:, c0:c1] = 0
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
