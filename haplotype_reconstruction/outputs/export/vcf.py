"""Pieces shared by the VCF writers: header lines, the htslib index and atomic placement of a file and its index."""

from __future__ import annotations

import ctypes
import functools
import os
from pathlib import Path

from ...core.files import placement_lock, staged_path
from .records import COMMON_ALLELE_RULE, RULE_DESCRIPTIONS, SiteTable

# Tabix (TBI) indexes address positions below 2^29; longer contigs get a CSI index.
TBI_LIMIT = 1 << 29
_CSI_MIN_SHIFT = 14
_BCF_DT_ID = 0
_BCF_DT_CTG = 1
_BCF_HT_INT = 1
_BGZF_EOF_BYTES = 28


def suffix(file_format: str) -> str:
    return ".bcf" if file_format == "bcf" else ".vcf.gz"


# Match htslib's declaration so each output has exactly one fileformat line.
FILEFORMAT = "##fileformat=VCFv4.2\n"


def contig_line(contig: str, length) -> str:
    return f"##contig=<ID={contig}" + (f",length={length}" if length and length > 0 else "") + ">\n"


def site_header_lines(sites: SiteTable) -> str:
    """FILTER definitions and the site-set notes of a full-length file (nothing for a kept-site file)."""
    if not sites.full_length:
        return ""
    lines = [f'##FILTER=<ID={rule},Description="{text}">\n' for rule, text in RULE_DESCRIPTIONS.items()]
    lines.append(
        f'##site_set="full length: every input biallelic SNP that reached the site-quality filter; FILTER '
        f"PASS = kept, else the applied rules that removed the site; site filter on this contig: "
        f'{sites.site_filter}"\n'
    )
    dropped = ", ".join(f"{count} {reason}" for reason, count in sites.dropped.items()) or "none"
    lines.append(
        f'##omitted_records="records the loader drops never reach the site filter and are not written: '
        f"non-biallelic records (multiallelic, not a SNP) and biallelic SNPs sharing a position "
        f'({dropped})"\n'
    )
    return "".join(lines)


def common_allele_line() -> str:
    return f'##common_allele="{COMMON_ALLELE_RULE}"\n'


@functools.cache
def _htslib():
    """The htslib shared library linked into cyvcf2 (a dependency; no extra package)."""
    from cyvcf2 import cyvcf2 as extension

    return ctypes.CDLL(extension.__file__)


@functools.cache
def _libc():
    """Standard C allocator for kstring_t buffers passed to htslib's vcf_parse."""
    libc = ctypes.CDLL(None)
    libc.realloc.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    libc.realloc.restype = ctypes.c_void_p
    libc.free.argtypes = (ctypes.c_void_p,)
    libc.free.restype = None
    return libc


@functools.cache
def _builder():
    """htslib's bcf_index_build3, from the htslib linked into cyvcf2."""
    function = _htslib().bcf_index_build3
    function.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    function.restype = ctypes.c_int
    return function


_BGZF_BLOCK = 0xFF00  # htslib's BGZF_BLOCK_SIZE: uncompressed bytes per block


@functools.cache
def _bgzf():
    """htslib's BGZF writer functions, from the htslib linked into cyvcf2 (as the index builder)."""
    library = _htslib()
    library.bgzf_open.restype = ctypes.c_void_p
    library.bgzf_open.argtypes = (ctypes.c_char_p, ctypes.c_char_p)
    library.bgzf_write.restype = ctypes.c_ssize_t
    library.bgzf_write.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
    library.bgzf_flush.restype = ctypes.c_int
    library.bgzf_flush.argtypes = (ctypes.c_void_p,)
    library.bgzf_close.restype = ctypes.c_int
    library.bgzf_close.argtypes = (ctypes.c_void_p,)
    library.bgzf_mt.restype = ctypes.c_int
    library.bgzf_mt.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
    library.bgzf_flush_try.restype = ctypes.c_ssize_t
    library.bgzf_flush_try.argtypes = (ctypes.c_void_p, ctypes.c_ssize_t)
    return library


class _KString(ctypes.Structure):
    _fields_ = [("l", ctypes.c_size_t), ("m", ctypes.c_size_t), ("s", ctypes.c_void_p)]


class _Bcf1Head(ctypes.Structure):
    _fields_ = [("pos", ctypes.c_int64), ("rlen", ctypes.c_int64), ("rid", ctypes.c_int32)]


@functools.cache
def _hts():
    """htslib's BCF writer functions with checked C return codes."""
    lib = _htslib()
    lib.hts_open.argtypes = (ctypes.c_char_p, ctypes.c_char_p)
    lib.hts_open.restype = ctypes.c_void_p
    lib.hts_close.argtypes = (ctypes.c_void_p,)
    lib.hts_close.restype = ctypes.c_int
    lib.hts_flush.argtypes = (ctypes.c_void_p,)
    lib.hts_flush.restype = ctypes.c_int
    lib.hts_set_threads.argtypes = (ctypes.c_void_p, ctypes.c_int)
    lib.hts_set_threads.restype = ctypes.c_int
    lib.bcf_hdr_init.argtypes = (ctypes.c_char_p,)
    lib.bcf_hdr_init.restype = ctypes.c_void_p
    lib.bcf_hdr_destroy.argtypes = (ctypes.c_void_p,)
    lib.bcf_hdr_destroy.restype = None
    lib.bcf_hdr_parse.argtypes = (ctypes.c_void_p, ctypes.c_char_p)
    lib.bcf_hdr_parse.restype = ctypes.c_int
    lib.bcf_hdr_write.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    lib.bcf_hdr_write.restype = ctypes.c_int
    lib.bcf_hdr_id2int.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p)
    lib.bcf_hdr_id2int.restype = ctypes.c_int
    lib.bcf_init.argtypes = ()
    lib.bcf_init.restype = ctypes.c_void_p
    lib.bcf_destroy.argtypes = (ctypes.c_void_p,)
    lib.bcf_destroy.restype = None
    lib.bcf_clear.argtypes = (ctypes.c_void_p,)
    lib.bcf_clear.restype = None
    lib.bcf_update_alleles_str.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)
    lib.bcf_update_alleles_str.restype = ctypes.c_int
    lib.bcf_update_filter.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
    lib.bcf_update_filter.restype = ctypes.c_int
    lib.bcf_update_format.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    )
    lib.bcf_update_format.restype = ctypes.c_int
    lib.vcf_parse.argtypes = (ctypes.POINTER(_KString), ctypes.c_void_p, ctypes.c_void_p)
    lib.vcf_parse.restype = ctypes.c_int
    lib.bcf_write.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    lib.bcf_write.restype = ctypes.c_int
    return lib


# BGZF blocks per job of htslib's compression thread pool (its own default in bgzip and samtools).
_BGZF_SUB_BLOCKS = 256


def htslib_header(path: Path, header: str) -> str:
    """The header text htslib writes for ``header`` (it normalises a header it parses), from a header-only write of
    an uncompressed VCF next to ``path``."""
    from cyvcf2 import Writer

    with staged_path(path.with_name(f"{path.name}.header.vcf")) as scratch:
        writer = Writer.from_string(str(scratch), header, mode="w")
        writer.close()
        return scratch.read_text()


class BCFWriter:
    """Direct htslib BCF writer checking every C status code (write, parse, flush and close).

    Supports both VCF text parsing (via ``vcf_parse``) and direct binary record construction
    (``write_ad_chunk``, ``write_sample_chunk``, ``write_founder_chunk``) with zero text round-trip.
    """

    def __init__(self, path: Path, header: str, *, threads: int = 1, flush_header: bool = False):
        self.path = Path(path)
        self.lib = _hts()
        self._libc = _libc()
        self._fp = None
        self._hdr = None
        self._rec = None
        self._head = None
        self._ks = _KString(0, 0, None)
        self._pass_id: ctypes.c_int32 | None = None

        fp = self.lib.hts_open(str(self.path).encode(), b"wb")
        if not fp:
            raise OSError(f"htslib could not open {self.path} for writing")
        self._fp = fp
        try:
            if threads > 1 and self.lib.hts_set_threads(fp, int(threads) - 1) != 0:
                raise OSError(f"htslib could not start {threads - 1} compression threads for {self.path}")
            hdr = self.lib.bcf_hdr_init(b"w")
            if not hdr:
                raise OSError(f"htslib could not allocate BCF header for {self.path}")
            self._hdr = hdr
            header_buf = ctypes.create_string_buffer(header.encode())
            if self.lib.bcf_hdr_parse(hdr, header_buf) != 0:
                raise OSError(f"htslib could not parse BCF header for {self.path}")
            if self.lib.bcf_hdr_write(fp, hdr) != 0:
                raise OSError(f"htslib could not write BCF header to {self.path}")
            if flush_header and self.lib.hts_flush(fp) != 0:
                raise OSError(f"htslib could not flush BCF header to {self.path}")
            rec = self.lib.bcf_init()
            if not rec:
                raise OSError(f"htslib could not allocate BCF record for {self.path}")
            self._rec = rec
            self._head = _Bcf1Head.from_address(rec)
        except BaseException:
            self._release(check_close=False)
            raise

    def contig_id(self, contig: str) -> int:
        rid = int(self.lib.bcf_hdr_id2int(self._hdr, _BCF_DT_CTG, contig.encode()))
        if rid < 0:
            raise OSError(f"contig {contig!r} is absent from BCF header of {self.path}")
        return rid

    def filter_id(self, name: str) -> int:
        fid = int(self.lib.bcf_hdr_id2int(self._hdr, _BCF_DT_ID, name.encode()))
        if fid < 0:
            raise OSError(f"FILTER {name!r} is absent from BCF header of {self.path}")
        return fid

    def _ensure_kstring(self, size: int) -> None:
        need = size + 1
        if self._ks.m < need:
            alloc = max(need, self._ks.m * 2, 256)
            ptr = self._libc.realloc(self._ks.s, alloc)
            if not ptr:
                raise MemoryError(f"could not allocate {alloc} bytes for BCF text parsing")
            self._ks.s = ptr
            self._ks.m = alloc

    def write_line(self, line: str | bytes) -> None:
        raw = (line.encode() if isinstance(line, str) else line).rstrip(b"\r\n")
        n = len(raw)
        self._ensure_kstring(n)
        ctypes.memmove(self._ks.s, raw, n)
        ctypes.memset(self._ks.s + n, 0, 1)
        self._ks.l = n
        self.lib.bcf_clear(self._rec)
        if self.lib.vcf_parse(ctypes.byref(self._ks), self._hdr, self._rec) != 0:
            raise OSError(f"htslib could not parse BCF record for {self.path}")
        if self.lib.bcf_write(self._fp, self._hdr, self._rec) != 0:
            raise OSError(f"htslib could not write BCF record to {self.path}")

    def _check_positions(self, positions) -> None:
        if len(positions) and (int(positions.min()) < 1 or int(positions.max()) >= (1 << 31)):
            raise OSError(f"BCF positions for {self.path} exceed 32-bit BCF limit (use VCF for POS >= 2^31)")

    def write_chunk_bytes(self, data, line_ends) -> None:
        import numpy as np

        buf = np.ascontiguousarray(data, dtype=np.uint8)
        base = buf.ctypes.data
        start = 0
        clear = self.lib.bcf_clear
        parse = self.lib.vcf_parse
        write = self.lib.bcf_write
        fp, hdr, rec = self._fp, self._hdr, self._rec
        ks_ref = ctypes.byref(self._ks)
        for end in line_ends.tolist():
            length = end - start
            if length > 0 and buf[end - 1] == 10:
                length -= 1
            self._ensure_kstring(length)
            ctypes.memmove(self._ks.s, base + start, length)
            ctypes.memset(self._ks.s + length, 0, 1)
            self._ks.l = length
            clear(rec)
            if parse(ks_ref, hdr, rec) != 0:
                raise OSError(f"htslib could not parse BCF record for {self.path}")
            if write(fp, hdr, rec) != 0:
                raise OSError(f"htslib could not write BCF record to {self.path}")
            start = end

    def write_ad_chunk(self, rid: int, positions, ad_chunk) -> None:
        """Write binary FORMAT/AD BCF records directly from contiguous int32 [M, N, 2] ``ad_chunk``."""
        self._check_positions(positions)
        if self._pass_id is None:
            self._pass_id = ctypes.c_int32(self.filter_id("PASS"))
        pass_ref = ctypes.byref(self._pass_id)
        fp, hdr, rec, head = self._fp, self._hdr, self._rec, self._head
        clear = self.lib.bcf_clear
        upd_alleles = self.lib.bcf_update_alleles_str
        upd_filter = self.lib.bcf_update_filter
        upd_format = self.lib.bcf_update_format
        write = self.lib.bcf_write
        alleles = b"A,C"
        ad_key = b"AD"
        n_vals = ad_chunk.shape[1] * 2
        base_ptr = ad_chunk.ctypes.data
        row_stride = ad_chunk.strides[0]
        pos_list = (positions - 1).tolist()
        for i, pos0 in enumerate(pos_list):
            clear(rec)
            head.rid = rid
            head.pos = pos0
            head.rlen = 1
            if upd_alleles(hdr, rec, alleles) != 0:
                raise OSError(f"htslib could not set alleles for {self.path}")
            if upd_filter(hdr, rec, pass_ref, 1) != 0:
                raise OSError(f"htslib could not set FILTER for {self.path}")
            if upd_format(hdr, rec, ad_key, base_ptr + i * row_stride, n_vals, _BCF_HT_INT) != 0:
                raise OSError(f"htslib could not set FORMAT/AD for {self.path}")
            if write(fp, hdr, rec) != 0:
                raise OSError(f"htslib could not write BCF record to {self.path}")

    def write_gt_ps_chunk(
        self,
        rid: int,
        positions,
        allele_pairs: list[bytes],
        filter_ids: list[tuple[int | None, int]],
        gt_chunk,
        ps_chunk,
    ) -> None:
        """Write binary FORMAT/GT:PS BCF records directly from int32 [M, 2*N] and int32 [M, N] arrays."""
        self._check_positions(positions)
        fp, hdr, rec, head = self._fp, self._hdr, self._rec, self._head
        clear = self.lib.bcf_clear
        upd_alleles = self.lib.bcf_update_alleles_str
        upd_filter = self.lib.bcf_update_filter
        upd_format = self.lib.bcf_update_format
        write = self.lib.bcf_write
        gt_key, ps_key = b"GT", b"PS"
        has_samples = gt_chunk is not None and gt_chunk.shape[1] > 0
        gt_base = gt_chunk.ctypes.data if has_samples else 0
        gt_stride = gt_chunk.strides[0] if has_samples else 0
        gt_n = gt_chunk.shape[1] if has_samples else 0
        ps_base = ps_chunk.ctypes.data if has_samples else 0
        ps_stride = ps_chunk.strides[0] if has_samples else 0
        ps_n = ps_chunk.shape[1] if has_samples else 0
        pos_list = (positions - 1).tolist()
        for i, pos0 in enumerate(pos_list):
            clear(rec)
            head.rid = rid
            head.pos = pos0
            head.rlen = 1
            if upd_alleles(hdr, rec, allele_pairs[i]) != 0:
                raise OSError(f"htslib could not set alleles for {self.path}")
            fptr, flen = filter_ids[i]
            if upd_filter(hdr, rec, fptr, flen) != 0:
                raise OSError(f"htslib could not set FILTER for {self.path}")
            if has_samples:
                if upd_format(hdr, rec, gt_key, gt_base + i * gt_stride, gt_n, _BCF_HT_INT) != 0:
                    raise OSError(f"htslib could not set FORMAT/GT for {self.path}")
                if upd_format(hdr, rec, ps_key, ps_base + i * ps_stride, ps_n, _BCF_HT_INT) != 0:
                    raise OSError(f"htslib could not set FORMAT/PS for {self.path}")
            if write(fp, hdr, rec) != 0:
                raise OSError(f"htslib could not write BCF record to {self.path}")

    def write_haploid_gt_chunk(
        self,
        rid: int,
        positions,
        allele_pairs: list[bytes],
        filter_ids: list[tuple[int | None, int]],
        gt_chunk,
    ) -> None:
        """Write binary haploid FORMAT/GT BCF records directly from int32 [M, K] array (or None for K=0)."""
        self._check_positions(positions)
        fp, hdr, rec, head = self._fp, self._hdr, self._rec, self._head
        clear = self.lib.bcf_clear
        upd_alleles = self.lib.bcf_update_alleles_str
        upd_filter = self.lib.bcf_update_filter
        upd_format = self.lib.bcf_update_format
        write = self.lib.bcf_write
        gt_key = b"GT"
        has_cols = gt_chunk is not None and gt_chunk.shape[1] > 0
        gt_base = gt_chunk.ctypes.data if has_cols else 0
        gt_stride = gt_chunk.strides[0] if has_cols else 0
        gt_n = gt_chunk.shape[1] if has_cols else 0
        pos_list = (positions - 1).tolist()
        for i, pos0 in enumerate(pos_list):
            clear(rec)
            head.rid = rid
            head.pos = pos0
            head.rlen = 1
            if upd_alleles(hdr, rec, allele_pairs[i]) != 0:
                raise OSError(f"htslib could not set alleles for {self.path}")
            fptr, flen = filter_ids[i]
            if upd_filter(hdr, rec, fptr, flen) != 0:
                raise OSError(f"htslib could not set FILTER for {self.path}")
            if has_cols and upd_format(hdr, rec, gt_key, gt_base + i * gt_stride, gt_n, _BCF_HT_INT) != 0:
                raise OSError(f"htslib could not set FORMAT/GT for {self.path}")
            if write(fp, hdr, rec) != 0:
                raise OSError(f"htslib could not write BCF record to {self.path}")

    def _release(self, *, check_close: bool) -> None:
        if self._ks.s:
            self._libc.free(self._ks.s)
            self._ks = _KString(0, 0, None)
        if self._rec:
            rec, self._rec = self._rec, None
            self._head = None
            self.lib.bcf_destroy(rec)
        if self._hdr:
            hdr, self._hdr = self._hdr, None
            self.lib.bcf_hdr_destroy(hdr)
        if self._fp:
            fp, self._fp = self._fp, None
            status = self.lib.hts_close(fp)
            if check_close and status != 0:
                raise OSError(f"htslib could not close {self.path}")

    def close(self) -> None:
        self._release(check_close=True)


def bcf_header_blocks(stage_dir: Path, header: str) -> bytes:
    """BGZF-compressed BCF header blocks (without the 28-byte BGZF EOF marker) for ``header``."""
    # Scratch name outside the published-output suffixes (hts_open "wb" writes BCF whatever the extension).
    with staged_path(stage_dir / "header.bcf.part") as scratch:
        writer = BCFWriter(scratch, header, threads=1)
        writer.close()
        raw = scratch.read_bytes()
    if len(raw) <= _BGZF_EOF_BYTES:
        raise OSError(f"htslib wrote truncated BCF header ({len(raw)} bytes)")
    return raw[:-_BGZF_EOF_BYTES]


def bcf_filter_table(writer: BCFWriter, sites: SiteTable):
    """Map SiteTable removed_bits uint8 values to reusable (int32_ptr, count) pairs for ``bcf_update_filter``."""
    import numpy as np

    if not sites.full_length:
        return {0: (None, 0)}, ()
    # Validate all removed_bits up front via SiteTable.filters() rules.
    known_mask = sum(1 << int(rule[1:]) for rule in RULE_DESCRIPTIONS)
    pass_arr = np.array([writer.filter_id("PASS")], dtype=np.int32)
    rule_ids = {rule: writer.filter_id(rule) for rule in RULE_DESCRIPTIONS}
    arrays = [pass_arr]
    table: dict[int, tuple[int | None, int]] = {0: (int(pass_arr.ctypes.data), 1)}
    raw_bits = sites.removed_bits
    distinct_bits = (
        np.flatnonzero(np.bincount(raw_bits, minlength=256)).tolist()
        if raw_bits.dtype == np.uint8
        else np.unique(raw_bits).tolist()
    )
    for bits in distinct_bits:
        if bits == 0:
            continue
        if bits & ~known_mask:
            from ...core.errors import InvariantError

            raise InvariantError(f"{sites.contig}: unknown site-filter removed_bits mask {bits}")
        arr = np.array([rule_ids[rule] for rule in RULE_DESCRIPTIONS if (bits >> int(rule[1:])) & 1], dtype=np.int32)
        arrays.append(arr)
        table[bits] = (int(arr.ctypes.data), len(arr))
    return table, tuple(arrays)


class RecordWriter:
    """Write VCF/BCF records given as text lines (no trailing newline) to ``path``.

    BCF: direct htslib BCF writer (BCFWriter), checking every parse/write/close return code.
    VCF: htslib's own header text, then the lines as text through htslib's bgzf_write, with the BGZF blocks
    htslib's record writer makes: its header write ends with a flush, and before each record it starts a new block
    when the record does not fit in the current one (vcf_write's bgzf_flush_try).
    """

    def __init__(self, path: Path, header: str, file_format: str, threads: int = 1):
        self.path = Path(path)
        self.pending: list[str] = []
        self.size = 0  # pending bytes
        self.offset = 0  # bytes in htslib's current block
        self.handle = None
        self.bcf: BCFWriter | None = None
        if file_format == "bcf":
            self.bcf = BCFWriter(self.path, header, threads=threads)
            return
        self.library = _bgzf()
        text = htslib_header(self.path, header)
        self.handle = self.library.bgzf_open(str(self.path).encode(), b"wz")
        if not self.handle:
            raise OSError(f"htslib could not open {self.path} for writing")
        try:
            if threads > 1 and self.library.bgzf_mt(self.handle, int(threads) - 1, _BGZF_SUB_BLOCKS) != 0:
                raise OSError(f"htslib could not start {threads - 1} compression threads for {self.path}")
            self._write(text.encode())
            self._flush_block()
        except BaseException:
            handle, self.handle = self.handle, None
            self.library.bgzf_close(handle)  # the header write failed: release the handle; its error is the one raised
            raise

    def _write(self, data) -> None:
        """bytes or a contiguous uint8 array."""
        import numpy as np

        buffer = np.frombuffer(data, dtype=np.uint8) if isinstance(data, (bytes, bytearray)) else data
        if len(buffer) and self.library.bgzf_write(self.handle, buffer.ctypes.data, len(buffer)) != len(buffer):
            raise OSError(f"htslib could not write {self.path}")

    def _flush_block(self) -> None:
        """End the current block (after the header: htslib's header write ends with a flush)."""
        if self.library.bgzf_flush(self.handle) != 0:
            raise OSError(f"htslib could not write {self.path}")
        self.offset = 0

    def _start_block(self) -> None:
        """Start a new block before a record that does not fit in the current, non-empty one, as vcf_write's
        bgzf_flush_try does: with compression threads it queues the block (bgzf_flush would wait for every queued
        block), otherwise it is bgzf_flush. Asking room for a whole block flushes exactly a non-empty block."""
        if self.library.bgzf_flush_try(self.handle, _BGZF_BLOCK) != 0:
            raise OSError(f"htslib could not write {self.path}")
        self.offset = 0

    def _emit(self) -> None:
        if self.pending:
            self._write(("\n".join(self.pending) + "\n").encode())
            self.offset = (self.offset + self.size) % _BGZF_BLOCK  # bgzf_write flushes each block it fills
            self.pending, self.size = [], 0

    def write(self, line: str) -> None:
        if self.bcf is not None:
            self.bcf.write_line(line)
            return
        n = (len(line) if line.isascii() else len(line.encode())) + 1
        if self.offset + self.size + n > _BGZF_BLOCK and self.offset + self.size > 0:
            self._emit()
            self._start_block()
        self.pending.append(line)
        self.size += n
        if self.offset + self.size >= _BGZF_BLOCK:  # a record that fills a block alone
            self._emit()

    def write_chunk(self, data, line_ends) -> None:
        """Records as bytes: ``data`` uint8 (contiguous), record i ending with its newline at ``line_ends[i]``
        (int64), written with htslib's record-writer blocks (formatting.block_cuts). BCF: parsed record by record."""
        import numpy as np

        from .formatting import block_cuts

        if self.bcf is not None:
            self.bcf.write_chunk_bytes(data, line_ends)
            return
        self._emit()
        cuts = np.empty(len(line_ends), dtype=np.int64)
        count, current = block_cuts(np.ascontiguousarray(line_ends, dtype=np.int64), self.offset, _BGZF_BLOCK, cuts)
        start = 0
        for cut in cuts[:count].tolist():
            self._write(data[start:cut])
            self._start_block()
            start = cut
        self._write(data[start:])
        self.offset = int(current)

    def close(self) -> None:
        if self.bcf is not None:
            bcf, self.bcf = self.bcf, None
            bcf.close()
            return
        if self.handle is None:
            return
        try:
            self._emit()
        finally:
            handle, self.handle = self.handle, None
            if self.library.bgzf_close(handle) != 0:
                raise OSError(f"htslib could not close {self.path}")


def index_path(path: Path, file_format: str, last_position: int) -> Path:
    """The index written next to ``path``: CSI for BCF and for VCF beyond TBI_LIMIT, else tabix (TBI)."""
    return Path(str(path) + "." + index_kind(file_format, last_position))


def build_index(data: Path, index: Path, *, csi: bool, threads: int = 1) -> None:
    """Write the CSI (``csi``) or tabix index of the BGZF-compressed ``data`` (BCF: CSI only) to ``index``;
    ``threads`` (the CPUs it may use) > 1: the caller indexes while threads - 1 workers decompress (the same index)."""
    status = _builder()(
        str(data).encode(), str(index).encode(), _CSI_MIN_SHIFT if csi else 0, int(threads) - 1 if threads > 1 else 0
    )
    if status != 0:
        raise RuntimeError(f"htslib could not index {data} (bcf_index_build3 returned {status})")


def place(
    temporary: Path, final: Path, *, file_format: str, last_position: int, index: bool, threads: int = 1
) -> list[str]:
    """Index ``temporary`` when asked (on ``threads``), then move it (and its index) to ``final``; returns the file
    names placed.

    A failure before the new index is in place preserves the previous publication: the new index is built
    first, the previous data is kept under a hard link while the new data and then its index are renamed into place,
    and it is restored beside its untouched index if the index cannot be placed (without previous data, the new data
    is removed rather than left unindexed). The rollback is decided by the files, so an interruption just after a
    rename leaves either the new pair or the previous one; an index of the other kind is moved aside first and
    restored only with the previous data. Writers of the same file serialise these moves
    (core.files.placement_lock); two renames are still not one atomic step for a concurrent reader, nor safe against
    a hard kill."""
    names = [final.name]
    # Own a caller's staged data even when indexing or placement fails.
    try:
        if not index:
            with placement_lock(final):
                temporary.replace(final)
                Path(str(final) + ".tbi").unlink(missing_ok=True)
                Path(str(final) + ".csi").unlink(missing_ok=True)
            return names
        target = index_path(final, file_format, last_position)
        other = Path(str(final) + (".tbi" if target.suffix == ".csi" else ".csi"))
        with staged_path(target) as staged, staged_path(final) as previous, staged_path(other) as retired:
            build_index(temporary, staged, csi=target.suffix == ".csi", threads=threads)
            # Only the moves are serialised: a duplicate writer that fails part-way restores the pair it found, never
            # data placed by another writer beside that writer's index.
            with placement_lock(final):
                try:
                    _keep_previous(final, previous)
                    if other.exists():
                        # The other index kind leaves the namespace before the commit (it is restored with the
                        # accepted data, or discarded with this staging), so no exit leaves it beside the new pair.
                        other.replace(retired)
                    temporary.replace(final)
                    staged.replace(target)
                except BaseException:
                    # Decided by the files rather than by the step that raised: an interruption (a handled SIGTERM)
                    # can arrive just after a rename completed.
                    if not staged.exists():
                        raise  # the new index is in place beside the new data: the new pair stands
                    if previous.exists():
                        previous.replace(final)  # the accepted data, kept by link or rename, beside its own index
                    elif not temporary.exists():
                        final.unlink(missing_ok=True)  # new data without previous data or its index
                    if retired.exists():
                        retired.replace(other)
                    raise
        names.append(target.name)
    finally:
        temporary.unlink(missing_ok=True)
    return names


def _keep_previous(final: Path, previous: Path) -> bool:
    """Keep ``final``'s current data at ``previous`` (a hard link; a rename where links are unsupported, which leaves
    ``final`` absent until the new data arrives); False when there is none."""
    if not final.exists():
        return False
    try:
        os.link(final, previous)
    except OSError:
        final.replace(previous)
    return True


def index_kind(file_format: str, last_position: int) -> str:
    """Choose CSI for BCF or last written position at/above the TBI address limit."""
    return "csi" if file_format == "bcf" or last_position >= TBI_LIMIT else "tbi"
