"""Final sample phase of one chromosome as a BCF/VCF.gz with FORMAT GT:PS.

Released calls only: an unknown allele stays `.` (no imputation). Sites inside a supported component are phased
(`|`) with PS = the position of the first site of the sample's phase set, so phase sets never cross a component
boundary; sites between components are unphased (`/`, PS `.`). With family phase's released ambiguity,
a sample's phase set also restarts at the first site after each of its phase breaks
(marker boundaries where the displayed phase of the right side relative to the left is not determined by the data),
and a site whose displayed frame is undetermined (an unplaceable switch inside an uninformative stretch) is written
unphased (`/`, PS `.`) without breaking the phase set around it. REF/ALT are the input VCF's alleles at each
position (which must be a biallelic SNP record), or A/C standing for the abstract alleles 0/1 of a simulation
(``synthetic``). In a full-length file (export.sites) every site the filter removed is `./.` in every sample, with
FILTER = the rules.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...contracts.phase import DISPLAYED_UNDETERMINED
from ...core.errors import InvariantError
from ...core.release import writer_release
from .formatting import sample_bcf_chunk, sample_vcf_chunk
from .records import RULE_DESCRIPTIONS, SiteTable
from .vcf import FILEFORMAT, BCFWriter, RecordWriter, bcf_filter_table, contig_line, site_header_lines

# Sites formatted at once: CHUNK_SITES, fewer with many samples so that a chunk stays compact in L2/L3 cache.
CHUNK_SITES = 4096
CHUNK_CELLS = 1 << 20
_KNOWN_RULE_BITS = sum(1 << int(rule[1:]) for rule in RULE_DESCRIPTIONS)
_HEADER_SPECIAL = frozenset(',><="\\\t \r\n')


def _format_header_value(value: str) -> str:
    """Quote and escape a structured VCF meta-information value when it contains syntax characters."""
    if any(ch in _HEADER_SPECIAL for ch in value):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def phase_set_starts(components: np.ndarray, breaks) -> list[np.ndarray] | None:
    """Per call row, the sorted site indices where a phase set starts: every component's first site and the site
    after each of the row's phase breaks (``breaks``: per row int64 marker boundaries i, between sites i and i + 1;
    None = component starts only)."""
    components = np.asarray(components)
    n_sites = len(components)
    starts: np.ndarray = np.flatnonzero((components >= 0) & np.r_[True, components[1:] != components[:-1]]).astype(
        np.int64
    )
    if breaks is None:
        return None if not len(starts) else [starts]
    result = []
    for row_breaks in breaks:
        if len(row_breaks) == 0:
            result.append(starts)
            continue
        extra = np.asarray(row_breaks, dtype=np.int64) + 1
        extra = extra[(extra > 0) & (extra < n_sites)]
        result.append(np.unique(np.r_[starts, extra]))
    return result


def write_sample_phase(
    path: Path,
    sites: SiteTable,
    positions: np.ndarray,
    calls: np.ndarray,
    components: np.ndarray,
    names,
    *,
    synthetic: bool,
    file_format: str,
    sample_rows: np.ndarray | None = None,
    phase_breaks=None,
    frame_undetermined: np.ndarray | None = None,
    threads: int = 1,
    extra_header: str = "",
) -> None:
    """Write one chromosome's phased calls int8 [N, L, 2] (-1 / 0 / 1) at ``positions`` (the kept rows of
    ``sites``) with the rows of ``sites`` to ``path`` (format "bcf" or "vcf").

    ``names`` are the written sample columns in order; ``sample_rows`` (int64 [N], optional) the row of ``calls``
    written in each column (the run's canonical sample order mapped back to the input order), applied
    chunk by chunk (no reordered copy of the calls). ``phase_breaks`` (per call row, int64 marker boundaries) and
    ``frame_undetermined`` (int8 [N, L], bit DISPLAYED_UNDETERMINED) are family phase's released phase ambiguity
    (None = none). ``extra_header``: further meta-information lines (contamination_header) placed before the column
    line."""
    positions = np.asarray(positions)
    calls_raw = np.asarray(calls)
    components = np.asarray(components)
    names = tuple(names)
    contig = sites.contig
    if calls_raw.shape != (len(names), len(positions), 2):
        raise InvariantError("final phase sample/site axes do not match")
    if calls_raw.size and (int(calls_raw.min()) < -1 or int(calls_raw.max()) > 1):
        raise InvariantError("final phase calls must be encoded in {-1, 0, 1}")
    calls = np.asarray(calls_raw, dtype=np.int8)
    if components.ndim != 1 or len(components) != len(positions):
        raise InvariantError("final phase component/site axes do not match")
    if sample_rows is not None:
        sample_rows = np.asarray(sample_rows, dtype=np.int64)
        if sorted(sample_rows.tolist()) != list(range(len(names))):
            raise InvariantError("sample_rows must be a permutation of the call rows")
    if not np.array_equal(sites.positions[sites.kept], positions):
        raise InvariantError(f"{contig}: final phase sites differ from the kept sites of the export")
    if phase_breaks is not None and len(phase_breaks) != len(names):
        raise InvariantError("phase breaks need one entry per sample")
    if frame_undetermined is not None and np.asarray(frame_undetermined).shape != (len(names), len(positions)):
        raise InvariantError("frame_undetermined sample/site axes do not match")

    length = (int(sites.positions[-1]) if len(sites.positions) else 0) if synthetic else sites.contig_length
    header = (
        FILEFORMAT
        + "##source=haplotype-reconstruction\n"
        + f"##haplotype_reconstruction_release={writer_release()}\n"
        + contig_line(contig, length)
        + '##FORMAT=<ID=GT,Number=1,Type=String,Description="Released genotype; no imputation">\n'
        '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set: the position of its first site; it '
        "restarts at every component boundary and after each of the sample's undetermined phase boundaries\">\n"
        + site_header_lines(sites)
    )
    if synthetic:
        header += '##synthetic_alleles="A/C encode abstract simulated 0/1; not reference-genome bases"\n'
    header += extra_header
    header += "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO" + (
        "\tFORMAT\t" + "\t".join(names) if names else ""
    ) + "\n"

    set_starts = phase_set_starts(components, phase_breaks)
    n_samples = len(names)
    rows_arr = np.arange(n_samples, dtype=np.int64) if sample_rows is None else np.array(sample_rows, dtype=np.int64)
    has_starts = set_starts is not None
    shared_starts = has_starts and len(set_starts) == 1
    if has_starts:
        starts_offsets = np.zeros(len(set_starts) + 1, dtype=np.int64)
        starts_offsets[1:] = np.cumsum([len(item) for item in set_starts], dtype=np.int64)
        starts_flat = (
            np.concatenate(set_starts).astype(np.int64, copy=False)
            if starts_offsets[-1]
            else np.empty(0, dtype=np.int64)
        )
    else:
        starts_offsets = np.zeros(2, dtype=np.int64)
        starts_flat = np.empty(0, dtype=np.int64)
    starts_flat = np.array(starts_flat, dtype=np.int64)

    ps_ptr = (
        np.zeros(n_samples, dtype=np.int64)
        if not has_starts or shared_starts
        else starts_offsets[rows_arr].astype(np.int64, copy=True)
    )
    has_und = frame_undetermined is not None
    und_full = np.asarray(frame_undetermined, dtype=np.int8) if has_und else np.empty((1, 1), dtype=np.int8)
    und_bit = np.int8(DISPLAYED_UNDETERMINED)
    comp_i32 = np.array(components, dtype=np.int32)
    pos_i64 = np.array(positions, dtype=np.int64)
    n_total = len(sites.positions)
    step = max(1, min(CHUNK_SITES, CHUNK_CELLS // max(1, n_samples)))

    if file_format == "bcf":
        _write_sample_bcf(
            path,
            header,
            sites,
            calls,
            n_samples,
            n_total,
            step,
            rows_arr,
            comp_i32,
            pos_i64,
            has_und,
            und_full,
            und_bit,
            has_starts,
            shared_starts,
            starts_flat,
            starts_offsets,
            ps_ptr,
            threads=threads,
        )
        return

    # VCF path: validate removed_bits and build 64-entry filter lookup table once.
    if not sites.full_length:
        filt_list = [b"."]
        filter_ids = np.zeros(n_total, dtype=np.uint8)
    else:
        if n_total and np.any((sites.removed_bits & np.uint8(~_KNOWN_RULE_BITS & 0xFF)) != 0):
            bad = int(sites.removed_bits[(sites.removed_bits & np.uint8(~_KNOWN_RULE_BITS & 0xFF)) != 0][0])
            raise InvariantError(f"{contig}: unknown site-filter removed_bits mask {bad}")
        filt_list = [
            b"PASS"
            if bits == 0
            else ";".join(rule for rule in RULE_DESCRIPTIONS if (bits >> int(rule[1:])) & 1).encode("ascii")
            for bits in range(64)
        ]
        filter_ids = np.array(sites.removed_bits, dtype=np.uint8)
    filt_flat = np.array(np.frombuffer(b"".join(filt_list), dtype=np.uint8), dtype=np.uint8)
    filt_offsets = np.zeros(len(filt_list) + 1, dtype=np.int64)
    filt_offsets[1:] = np.cumsum([len(item) for item in filt_list], dtype=np.int64)
    max_filt = max(len(item) for item in filt_list)

    contig_bytes = np.array(np.frombuffer(contig.encode(), dtype=np.uint8), dtype=np.uint8)
    ref_bytes = np.array(sites.ref.astype("S1").view(np.uint8), dtype=np.uint8)
    alt_bytes = np.array(sites.alt.astype("S1").view(np.uint8), dtype=np.uint8)
    ps_buf = np.zeros((n_samples, 12), dtype=np.uint8)
    ps_len = np.full(n_samples, -1, dtype=np.int32)
    max_prefix = len(contig_bytes) + max_filt + 40
    out = np.empty(step * (max_prefix + n_samples * 15 + 1), dtype=np.uint8)
    line_ends = np.empty(step, dtype=np.int64)

    writer = RecordWriter(path, header, "vcf", threads=threads)
    kept_cursor = 0
    try:
        for start in range(0, n_total, step):
            stop = min(start + step, n_total)
            kept_chunk = np.array(sites.kept[start:stop], dtype=np.bool_)
            k_count = int(kept_chunk.sum())
            if k_count and n_samples:
                c_slice = calls[:, kept_cursor : kept_cursor + k_count, :]
                calls_t = np.ascontiguousarray(c_slice[rows_arr].transpose(1, 0, 2), dtype=np.int8)
                und_t = (
                    np.ascontiguousarray(und_full[rows_arr, kept_cursor : kept_cursor + k_count].T, dtype=np.int8)
                    if has_und
                    else np.empty((1, 1), dtype=np.int8)
                )
            else:
                calls_t = np.empty((0, n_samples, 2), dtype=np.int8)
                und_t = np.empty((0, n_samples), dtype=np.int8)
            written = sample_vcf_chunk(
                contig_bytes,
                np.array(sites.positions[start:stop], dtype=np.int64),
                np.array(ref_bytes[start:stop], dtype=np.uint8),
                np.array(alt_bytes[start:stop], dtype=np.uint8),
                np.array(filter_ids[start:stop], dtype=np.uint8),
                filt_flat,
                filt_offsets,
                kept_chunk,
                np.int64(kept_cursor),
                calls_t,
                comp_i32,
                pos_i64,
                has_und,
                und_t,
                und_bit,
                has_starts,
                shared_starts,
                rows_arr,
                starts_flat,
                starts_offsets,
                ps_ptr,
                ps_buf,
                ps_len,
                out,
                line_ends[: stop - start],
            )
            kept_cursor += k_count
            writer.write_chunk(out[:written], line_ends[: stop - start])
    finally:
        writer.close()


def _write_sample_bcf(
    path: Path,
    header: str,
    sites: SiteTable,
    calls: np.ndarray,
    n_samples: int,
    n_total: int,
    step: int,
    rows_arr: np.ndarray,
    comp_i32: np.ndarray,
    pos_i64: np.ndarray,
    has_und: bool,
    und_full: np.ndarray,
    und_bit: np.int8,
    has_starts: bool,
    shared_starts: bool,
    starts_flat: np.ndarray,
    starts_offsets: np.ndarray,
    ps_ptr: np.ndarray,
    *,
    threads: int,
) -> None:
    """Direct binary BCF writer for sample phase (zero text formatting / parsing, checked htslib status)."""
    writer = BCFWriter(path, header, threads=threads)
    try:
        if not n_total:
            return
        rid = writer.contig_id(sites.contig)
        filt_table, _filt_keepalive = bcf_filter_table(writer, sites)
        allele_cache: dict[tuple[str, str], bytes] = {}
        refs = sites.ref.tolist()
        alts = sites.alt.tolist()
        bits_list = sites.removed_bits.tolist() if sites.full_length else None

        ps_val_cache = np.zeros(n_samples, dtype=np.int32)
        ps_has = np.zeros(n_samples, dtype=np.bool_)
        gt_buf = np.empty((step, 2 * n_samples), dtype=np.int32) if n_samples else None
        ps_buf = np.empty((step, n_samples), dtype=np.int32) if n_samples else None

        kept_cursor = 0
        for start in range(0, n_total, step):
            stop = min(start + step, n_total)
            chunk_len = stop - start
            kept_chunk = np.array(sites.kept[start:stop], dtype=np.bool_)
            k_count = int(kept_chunk.sum())
            if n_samples:
                assert gt_buf is not None and ps_buf is not None
                if k_count:
                    c_slice = calls[:, kept_cursor : kept_cursor + k_count, :]
                    calls_t = np.ascontiguousarray(c_slice[rows_arr].transpose(1, 0, 2), dtype=np.int8)
                    und_t = (
                        np.ascontiguousarray(und_full[rows_arr, kept_cursor : kept_cursor + k_count].T, dtype=np.int8)
                        if has_und
                        else np.empty((1, 1), dtype=np.int8)
                    )
                else:
                    calls_t = np.empty((0, n_samples, 2), dtype=np.int8)
                    und_t = np.empty((0, n_samples), dtype=np.int8)
                sample_bcf_chunk(
                    kept_chunk,
                    np.int64(kept_cursor),
                    calls_t,
                    comp_i32,
                    pos_i64,
                    has_und,
                    und_t,
                    und_bit,
                    has_starts,
                    shared_starts,
                    rows_arr,
                    starts_flat,
                    starts_offsets,
                    ps_ptr,
                    ps_val_cache,
                    ps_has,
                    gt_buf[:chunk_len],
                    ps_buf[:chunk_len],
                )
            kept_cursor += k_count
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
            writer.write_gt_ps_chunk(
                rid,
                sites.positions[start:stop],
                allele_pairs,
                filter_ids,
                None if gt_buf is None else gt_buf[:chunk_len],
                None if ps_buf is None else ps_buf[:chunk_len],
            )
    finally:
        writer.close()


def contamination_header(decision) -> str:
    """One meta-information line per corrected library (4.22 QC A: the owner's tier policy marks the library and its
    downstream calls): ##contamination=<ID=sample,Tier=...,Alpha=...,Donor=...,AlphaLowerBound=0|1>; empty when the
    run corrected no library. Alpha is the read fraction the correction uses (quality/contamination.csv)."""
    from ..reports.quality import CONTAMINATION_COLUMNS, contamination_rows

    lines = []
    for row in contamination_rows(decision):
        values = dict(zip(CONTAMINATION_COLUMNS, row, strict=True))
        if values["corrected"] != "1":
            continue
        sample_id = _format_header_value(values["sample"])
        donor_id = _format_header_value(values["donor"] or ".")
        lines.append(
            f"##contamination=<ID={sample_id},Tier={values['tier']},Alpha={values['correction_alpha']},"
            f"Donor={donor_id},AlphaLowerBound={values['alpha_lower_bound']}>\n"
        )
    return "".join(lines)
