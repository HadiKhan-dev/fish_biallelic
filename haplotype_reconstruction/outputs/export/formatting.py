"""Format sample-phase VCF/BCF records and their BGZF block boundaries.

Writing GT:PS cells directly into byte buffers avoids allocating a Python string per sample-site cell.
Each record contains its prefix (CHROM .. FORMAT), then one tab-separated cell per sample.
Allele codes are (".", "0", "1"): phased cells are "a|b:PS" with the set's first position
("." beyond int32, as htslib writes it). Unphased cells and wholly missing genotypes ("./.:.") are written
"lo/hi:." in ascending text order, missing first. A filtered record is "./.:." in every sample. ``block_cuts``
follows htslib's record-writer flush rule (vcf_write's bgzf_flush_try), preserving record boundaries in the
compressed stream.
"""

from __future__ import annotations

import numpy as np

from ...core.kernels import kernel


_DOT, _ZERO, _ONE, _TAB, _NEWLINE, _COLON, _SLASH, _BAR = 46, 48, 49, 9, 10, 58, 47, 124
_INT32_MAX = 2147483647  # largest FORMAT integer htslib keeps (BCF_MAX_BT_INT32)
_BCF_INT32_MISSING = -2147483648  # htslib bcf_int32_missing (INT32_MIN)
_MAX_DEC_SCALE = 1000000000000000000  # 10^18: safe upper bound before int64 overflow


@kernel(overloads="u8[1]:ro, i64[1], b[1], i64[2], i64[2], u8[1], i64[1]", cache=True, nogil=True)
def sample_lines(prefix, prefix_ends, kept, codes, phase_sets, out, line_ends):
    """Write the chunk's records into ``out`` (large enough; see sample_line_bytes) and their end offsets into
    ``line_ends``; return the bytes written. prefix uint8 (read-only): the records' prefixes concatenated, prefix_ends
    int64 [R] their end offsets; kept bool [R] (writable: the caller's own copy); codes, phase_sets int64
    [N, kept records]: 3 * (a + 1) + (b + 1) of each cell's allele codes a, b in {-1, 0, 1} and its phase set's first
    position (-1: unphased), in written column order."""
    samples = codes.shape[0]
    position = 0
    start = 0
    column = 0
    for row in range(prefix_ends.shape[0]):
        stop = prefix_ends[row]
        for i in range(start, stop):
            out[position] = prefix[i]
            position += 1
        start = stop
        for n in range(samples):
            if n:
                out[position] = _TAB
                position += 1
            first = 0
            second = 0
            phase_set = -1
            if kept[row]:
                code = codes[n, column]
                first = code // 3
                second = code - 3 * first
                phase_set = phase_sets[n, column]
            if phase_set < 0 or (first == 0 and second == 0):
                low = min(first, second)
                high = max(first, second)
                out[position] = _DOT if low == 0 else (_ZERO if low == 1 else _ONE)
                out[position + 1] = _SLASH
                out[position + 2] = _DOT if high == 0 else (_ZERO if high == 1 else _ONE)
                out[position + 3] = _COLON
                out[position + 4] = _DOT
                position += 5
            else:
                out[position] = _DOT if first == 0 else (_ZERO if first == 1 else _ONE)
                out[position + 1] = _BAR
                out[position + 2] = _DOT if second == 0 else (_ZERO if second == 1 else _ONE)
                out[position + 3] = _COLON
                position += 4
                if phase_set > _INT32_MAX:
                    # VCF/BCF FORMAT integers are int32 (htslib's writers store them so): a larger PS is written
                    # missing, the genotype staying phased.
                    out[position] = _DOT
                    position += 1
                    continue
                digits = 1
                scale = 10
                while phase_set >= scale and scale <= _MAX_DEC_SCALE:
                    digits += 1
                    scale *= 10
                value = phase_set
                for d in range(digits - 1, -1, -1):
                    out[position + d] = _ZERO + value % 10
                    value //= 10
                position += digits
        if kept[row]:
            column += 1
        out[position] = _NEWLINE
        position += 1
        line_ends[row] = position
    return position


@kernel(
    overloads=(
        "u8[1], i64[1], u8[1]*4, i64[1], b[1], i64, i8[3], i32[1], i64[1], b, i8[2], i8, b, b, i64[1]*4, u8[2], "
        "i32[1], u8[1], i64[1]"
    ),
    cache=True, nogil=True,
)
def sample_vcf_chunk(
    contig_bytes,
    pos_arr,
    ref_bytes,
    alt_bytes,
    filter_ids,
    filt_flat,
    filt_offsets,
    kept,
    kept_start,
    calls_t,
    components,
    kept_positions,
    has_undetermined,
    und_t,
    und_bit,
    has_starts,
    shared_starts,
    sample_rows,
    starts_flat,
    starts_offsets,
    ps_ptr,
    ps_buf,
    ps_len,
    out,
    line_ends,
):
    """Fused prefix + GT:PS VCF chunk formatter over row-major (L_chunk, N, 2) int8 calls with cached PS ASCII bytes."""
    n_samples = sample_rows.shape[0]
    n_rows = pos_arr.shape[0]
    c_len = contig_bytes.shape[0]
    pos = 0
    local_col = 0
    for row in range(n_rows):
        for i in range(c_len):
            out[pos + i] = contig_bytes[i]
        pos += c_len
        out[pos] = _TAB
        pos += 1
        p = pos_arr[row]
        digits = 1
        scale = 10
        while p >= scale and scale <= _MAX_DEC_SCALE:
            digits += 1
            scale *= 10
        v = p
        for d in range(digits - 1, -1, -1):
            out[pos + d] = _ZERO + (v % 10)
            v //= 10
        pos += digits
        out[pos] = _TAB
        out[pos + 1] = _DOT
        out[pos + 2] = _TAB
        out[pos + 3] = ref_bytes[row]
        out[pos + 4] = _TAB
        out[pos + 5] = alt_bytes[row]
        out[pos + 6] = _TAB
        out[pos + 7] = _DOT
        out[pos + 8] = _TAB
        pos += 9
        fid = filter_ids[row]
        f0 = filt_offsets[fid]
        f1 = filt_offsets[fid + 1]
        for i in range(f0, f1):
            out[pos] = filt_flat[i]
            pos += 1
        out[pos] = _TAB
        out[pos + 1] = _DOT
        pos += 2
        if n_samples == 0:
            if kept[row]:
                local_col += 1
            out[pos] = _NEWLINE
            pos += 1
            line_ends[row] = pos
            continue
        out[pos] = _TAB
        out[pos + 1] = 71  # G
        out[pos + 2] = 84  # T
        out[pos + 3] = _COLON
        out[pos + 4] = 80  # P
        out[pos + 5] = 83  # S
        out[pos + 6] = _TAB
        pos += 7
        if not kept[row]:
            for n in range(n_samples):
                if n:
                    out[pos] = _TAB
                    pos += 1
                out[pos] = _DOT
                out[pos + 1] = _SLASH
                out[pos + 2] = _DOT
                out[pos + 3] = _COLON
                out[pos + 4] = _DOT
                pos += 5
            out[pos] = _NEWLINE
            pos += 1
            line_ends[row] = pos
            continue
        col = kept_start + local_col
        comp_ok = components[col] >= 0
        for n in range(n_samples):
            if n:
                out[pos] = _TAB
                pos += 1
            if has_starts:
                s_idx = 0 if shared_starts else sample_rows[n]
                s_hi = starts_offsets[s_idx + 1]
                ptr = ps_ptr[n]
                moved = False
                while ptr + 1 < s_hi and starts_flat[ptr + 1] <= col:
                    ptr += 1
                    moved = True
                if ptr < s_hi and starts_flat[ptr] <= col:
                    if moved or ps_len[n] < 0:
                        ps_ptr[n] = ptr
                        ps_val = kept_positions[starts_flat[ptr]]
                        if ps_val > _INT32_MAX:
                            ps_buf[n, 0] = _DOT
                            ps_len[n] = 1
                        else:
                            digits = 1
                            scale = 10
                            while ps_val >= scale and scale <= _MAX_DEC_SCALE:
                                digits += 1
                                scale *= 10
                            v = ps_val
                            for d in range(digits - 1, -1, -1):
                                ps_buf[n, d] = _ZERO + (v % 10)
                                v //= 10
                            ps_len[n] = digits
                else:
                    ps_len[n] = -1
            a = calls_t[local_col, n, 0] + 1
            b = calls_t[local_col, n, 1] + 1
            phased = comp_ok and has_starts and ps_len[n] > 0 and (a != 0 or b != 0)
            if phased and has_undetermined and (und_t[local_col, n] & und_bit) != 0:
                phased = False
            if not phased:
                lo = a if a <= b else b
                hi = b if a <= b else a
                out[pos] = _DOT if lo == 0 else (_ZERO if lo == 1 else _ONE)
                out[pos + 1] = _SLASH
                out[pos + 2] = _DOT if hi == 0 else (_ZERO if hi == 1 else _ONE)
                out[pos + 3] = _COLON
                out[pos + 4] = _DOT
                pos += 5
            else:
                out[pos] = _DOT if a == 0 else (_ZERO if a == 1 else _ONE)
                out[pos + 1] = _BAR
                out[pos + 2] = _DOT if b == 0 else (_ZERO if b == 1 else _ONE)
                out[pos + 3] = _COLON
                pos += 4
                plen = ps_len[n]
                for d in range(plen):
                    out[pos + d] = ps_buf[n, d]
                pos += plen
        local_col += 1
        out[pos] = _NEWLINE
        pos += 1
        line_ends[row] = pos
    return pos


@kernel(
    overloads="b[1], i64, i8[3], i32[1], i64[1], b, i8[2], i8, b, b, i64[1]*4, i32[1], b[1], i32[2], i32[2]",
    cache=True, nogil=True,
)
def sample_bcf_chunk(
    kept,
    kept_start,
    calls_t,
    components,
    kept_positions,
    has_undetermined,
    und_t,
    und_bit,
    has_starts,
    shared_starts,
    sample_rows,
    starts_flat,
    starts_offsets,
    ps_ptr,
    ps_val_cache,
    ps_has,
    gt_out,
    ps_out,
):
    """Encode binary htslib FORMAT/GT (int32[R, 2*N]) and FORMAT/PS (int32[R, N]) directly from (L_chunk, N, 2)."""
    n_samples = sample_rows.shape[0]
    n_rows = kept.shape[0]
    local_col = 0
    for row in range(n_rows):
        if not kept[row]:
            for n in range(n_samples):
                gt_out[row, 2 * n] = 0
                gt_out[row, 2 * n + 1] = 0
                ps_out[row, n] = _BCF_INT32_MISSING
            continue
        col = kept_start + local_col
        comp_ok = components[col] >= 0
        for n in range(n_samples):
            if has_starts:
                s_idx = 0 if shared_starts else sample_rows[n]
                s_hi = starts_offsets[s_idx + 1]
                ptr = ps_ptr[n]
                moved = False
                while ptr + 1 < s_hi and starts_flat[ptr + 1] <= col:
                    ptr += 1
                    moved = True
                if ptr < s_hi and starts_flat[ptr] <= col:
                    if moved or not ps_has[n]:
                        ps_ptr[n] = ptr
                        val = kept_positions[starts_flat[ptr]]
                        ps_val_cache[n] = np.int32(_BCF_INT32_MISSING if val > _INT32_MAX else val)
                        ps_has[n] = True
                else:
                    ps_has[n] = False
            a = calls_t[local_col, n, 0]
            b = calls_t[local_col, n, 1]
            phased = comp_ok and has_starts and ps_has[n] and (a >= 0 or b >= 0)
            if phased and has_undetermined and (und_t[local_col, n] & und_bit) != 0:
                phased = False
            if not phased:
                lo = a if a <= b else b
                hi = b if a <= b else a
                gt_out[row, 2 * n] = 0 if lo < 0 else ((lo + 1) << 1)
                gt_out[row, 2 * n + 1] = 0 if hi < 0 else ((hi + 1) << 1)
                ps_out[row, n] = _BCF_INT32_MISSING
            else:
                gt_out[row, 2 * n] = 0 if a < 0 else ((a + 1) << 1)
                gt_out[row, 2 * n + 1] = 1 if b < 0 else (((b + 1) << 1) | 1)
                ps_out[row, n] = ps_val_cache[n]
        local_col += 1


def sample_line_bytes(prefix_bytes: int, records: int, samples: int) -> int:
    """An upper bound of sample_lines' output: the prefixes, then per record and sample a cell of at most 14
    characters ('0|1:2147483647'; PS > int32 max is '.') plus its separator (15 bytes/cell), and a newline."""
    return int(prefix_bytes) + int(records) * (int(samples) * 15 + 1)


@kernel(overloads="i64[1], i64, i64, i64[1]", cache=True, nogil=True)
def block_cuts(line_ends, offset, block, cuts):
    """The record starts (offsets into the chunk) before which htslib's writer flushes the current BGZF block, into
    ``cuts``; returns (their count, the block offset after the chunk). ``offset``: bytes already in the current block;
    ``block``: BGZF_BLOCK_SIZE. A record that does not fit in the rest of a non-empty block starts a new one
    (bgzf_flush_try); a write that fills a block flushes it (bgzf_write)."""
    count = 0
    previous = 0
    current = offset
    for row in range(line_ends.shape[0]):
        size = line_ends[row] - previous
        if current > 0 and current + size > block:
            cuts[count] = previous
            count += 1
            current = 0
        current += size
        if current >= block:
            current = current % block
        previous = line_ends[row]
    return count, current


__all__ = ["block_cuts", "sample_bcf_chunk", "sample_line_bytes", "sample_lines", "sample_vcf_chunk"]
