"""Read biallelic allele depths with the production admission and duplicate policy."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, cast

import numpy as np
from cyvcf2 import VCF

from haplotype_reconstruction.contracts.source import (
    DROPPED_DUPLICATE_POSITION,
    DROPPED_MULTIALLELIC,
    DROPPED_NOT_SNP,
    ContigReads,
)
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.store.protocol import ContigPayload, payload_identity

from . import vcf_alleles

_WINDOWS_PER_WORKER = 4
_MINIMUM_WINDOW_BP = 100_000
_INITIAL_CHUNK_SITES = 256
_MAX_CHUNK_SITES = 4096
# Lookup table for (n_ref_alleles, n_alt_alleles) -> fallback_gt_types code (matches vcf_alleles._FALLBACK_ALLELE_PAIRS).
_GT_PAIR_LUT = np.array([[2, 5, 3], [4, 1, 2], [0, 2, 2]], dtype=np.int8)


def _fast_fallback_gt_types(record: Any) -> np.ndarray:
    """Vectorized C-array counterpart of ``vcf_alleles.fallback_gt_types(record.genotypes)`` (F204)."""
    gt_obj = getattr(record, "genotype", None)
    array_fn = getattr(gt_obj, "array", None)
    if array_fn is None:
        return vcf_alleles.fallback_gt_types(record.genotypes)
    ga = array_fn()
    if ga.ndim != 2 or ga.shape[1] < 2:
        return vcf_alleles.fallback_gt_types(record.genotypes)
    alleles = ga[:, :-1]
    if alleles.shape[1] == 2:
        a0 = alleles[:, 0]
        a1 = alleles[:, 1]
        n0 = (a0 == 0).astype(np.intp) + (a1 == 0)
        n1 = (a0 == 1).astype(np.intp) + (a1 == 1)
        return _GT_PAIR_LUT[n0, n1].copy()
    n0 = np.count_nonzero(alleles == 0, axis=1)
    n1 = np.count_nonzero(alleles == 1, axis=1)
    valid = (n0 <= 2) & (n1 <= 2)
    out = np.full(ga.shape[0], 2, dtype=np.int8)
    out[valid] = _GT_PAIR_LUT[n0[valid], n1[valid]]
    return out


@dataclass(frozen=True)
class VcfHeader:
    """What the header of an input file declares."""

    sample_ids: tuple[str, ...]
    contigs: tuple[str, ...]
    lengths: dict  # contig -> length in bp (empty when the header gives none)
    has_allele_depths: bool

    @cached_property
    def contig_set(self) -> frozenset[str]:
        """O(1) membership view of ``contigs`` (cached once per header)."""
        return frozenset(self.contigs)


def inspect(path: str | Path) -> VcfHeader:
    """Read the header of an indexed VCF/BCF."""
    reader = VCF(str(path))
    try:
        from ...store.releases import is_compatible_release, unsupported_release

        lines = reader.raw_header.splitlines()
        if any(line.startswith("##source=haplotype-reconstruction") for line in lines):
            prefix = "##haplotype_reconstruction_release="
            releases = [line[len(prefix) :] for line in lines if line.startswith(prefix)]
            if len(releases) != 1 or not is_compatible_release(releases[0]):
                found: str | None = (
                    f"multiple release headers ({', '.join(releases)})"
                    if len(releases) > 1
                    else (releases[0] if releases else None)
                )
                raise unsupported_release(path, found)
        try:
            # cyvcf2 returns -1 for an unspecified length when another contig has a length.
            lengths = {
                contig: length
                for contig, length in zip(reader.seqnames, map(int, reader.seqlens), strict=False)
                if length > 0
            }
        except AttributeError:  # cyvcf2: "no sequence lengths found in header"
            lengths = {}
        return VcfHeader(
            sample_ids=tuple(reader.samples),
            contigs=tuple(reader.seqnames),
            lengths=lengths,
            has_allele_depths=any(line.startswith("##FORMAT=<ID=AD,") for line in lines),
        )
    finally:
        reader.close()


def _decode_window(
    path: str | Path, contig: str, start: int, stop: int | None, samples: Sequence[str] | None, with_payload: bool
):
    """One pass over the records starting in [start, stop): admit biallelic SNPs, decode and check their AD, then
    drop every member of each duplicate-position run. Returns (positions, site-major int32 chunks, metadata or None,
    not_snp, multiallelic, duplicated). Malformed AD raises even at duplicate positions, before filtering."""
    reader = VCF(str(path), lazy=True) if samples is None else VCF(str(path), samples=list(samples), lazy=True)
    try:
        n_samples = len(reader.samples)
        if stop is None:
            region = contig if start <= 1 else f"{contig}:{start}-"
        else:
            region = f"{contig}:{start}-{stop - 1}"
        admitted = array("q")
        chunks: list[np.ndarray] = []
        chunk_cap = _INITIAL_CHUNK_SITES
        buf: np.ndarray | None = None
        filled = 0
        usable_raw = bytearray()
        refs: list[str] = []
        alts: list[str] = []
        fallback: dict[int, np.ndarray] = {}
        not_snp = multiallelic = 0
        previous = 0
        raw_index = 0
        for record in reader(region):
            position = record.POS
            if position < start or (stop is not None and position >= stop):
                continue  # starts outside this window (overlap query)
            if position < previous:
                raise InputError(f"{path}: {contig}:{position}: records are not sorted by position")
            previous = position
            if len(record.ALT) > 1:
                multiallelic += 1
                continue
            if not vcf_alleles.biallelic_snp(record):
                not_snp += 1
                continue
            ad = record.format("AD")
            if ad is None or (
                ad.ndim == 2
                and ad.dtype.kind in "iu"
                and ad.shape[1] in (1, 2)
                and ad.size
                and ad[0, 0] < 0
                and np.all(ad < 0)
            ):
                # The VCF spellings . and .,. decode to one or two all-missing sentinel columns.
                ad = None
            elif ad.ndim != 2 or ad.dtype.kind not in "iu" or ad.shape != (n_samples, 2):
                raise InputError(
                    f"{path}: {contig}:{position}: AD must hold REF and ALT depths "
                    f"for every sample (found dtype {ad.dtype}, shape {ad.shape})"
                )
            if buf is None or filled == chunk_cap:
                if buf is not None:
                    chunks.append(buf)
                    chunk_cap = min(_MAX_CHUNK_SITES, chunk_cap * 2)
                buf = np.empty((chunk_cap, n_samples, 2), dtype=np.int32)
                filled = 0
            admitted.append(position)
            # Sequential site-major write into chunk buffer; copies out of cyvcf2's reused FORMAT buffer.
            if ad is None:
                buf[filled].fill(0)
                usable_raw.append(0)
            else:
                if ad.dtype == np.int32:
                    np.maximum(ad, 0, out=buf[filled])
                else:
                    buf[filled] = np.maximum(ad, 0).astype(np.int32, copy=False)
                usable_raw.append(1)
            filled += 1
            if with_payload:
                refs.append(record.REF)
                alts.append(record.ALT[0])
                if ad is None and "GT" in record.FORMAT:
                    fallback[raw_index] = _fast_fallback_gt_types(record)
            raw_index += 1
    finally:
        reader.close()
    if buf is not None and filled:
        chunks.append(buf[:filled].copy() if filled * 2 < chunk_cap else buf[:filled])
    buf = None
    positions = np.asarray(admitted, np.int64)
    # Equal positions always belong to the same physical window. Drop every member of each
    # duplicate run, including the first copy, so no duplicate position enters the source axis.
    keep = np.ones(len(positions), bool)
    repeated = positions[1:] == positions[:-1]
    keep[1:] &= ~repeated
    keep[:-1] &= ~repeated
    duplicated = int(len(positions) - np.count_nonzero(keep))
    if duplicated:
        kept_chunks: list[np.ndarray] = []
        base = 0
        for chunk in chunks:
            m = len(chunk)
            local = keep[base : base + m]
            base += m
            if local.all():
                kept_chunks.append(chunk)
            elif local.any():
                n_kept = int(np.count_nonzero(local))
                chunk[:n_kept] = chunk[local]
                kept_chunks.append(chunk[:n_kept].copy() if n_kept * 2 < m else chunk[:n_kept])
        chunks = kept_chunks
    metadata = None
    if with_payload:
        kept = np.flatnonzero(keep)
        ref = np.asarray([refs[i] for i in kept], dtype="<U1")
        alt = np.asarray([alts[i] for i in kept], dtype="<U1")
        usable = np.frombuffer(usable_raw, dtype=np.bool_)[keep].copy()
        gt_entries: list[tuple[int, np.ndarray]] = []
        if fallback:
            for column, index in enumerate(kept):
                idx = int(index)
                if not usable_raw[idx]:
                    fb = fallback.get(idx)
                    if fb is not None:
                        gt_entries.append((column, fb))
        metadata = (ref, alt, usable, gt_entries)
    return positions[keep], chunks, metadata, not_snp, multiallelic, duplicated


def _windows(length: int | None, workers: int) -> list[tuple[int, int | None]]:
    """Disjoint [start, stop) windows covering 1..length (one open window when length is unknown)."""
    if length is None or workers <= 1:
        return [(1, None)]
    count = max(1, min(workers * _WINDOWS_PER_WORKER, length // _MINIMUM_WINDOW_BP))
    bounds = np.linspace(1, length + 1, count + 1).astype(np.int64)
    windows: list[tuple[int, int | None]] = [
        (int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:], strict=False) if b > a
    ]
    # Records beyond the declared length (a malformed header) still belong to the last window.
    windows[-1] = (windows[-1][0], None)
    return windows


def _read(
    path: str | Path,
    contig: str,
    workers: int,
    samples: Sequence[str] | None,
    *,
    with_payload: bool,
    sample_order: np.ndarray | None = None,
    canonical_ids: tuple[str, ...] | None = None,
    header: VcfHeader | None = None,
) -> ContigReads | tuple[ContigReads, ContigPayload]:
    """Decode admitted SNPs directly into one final sample-major buffer, optionally in canonical sample order."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise InputError(f"{path}: VCF reader workers must be a positive integer, got {workers!r}")
    if header is None:
        header = inspect(path)
    contig_set = getattr(header, "contig_set", None)
    if contig not in (header.contigs if contig_set is None else contig_set):
        raise InputError(f"{path}: contig {contig!r} is not in the header")
    if not header.has_allele_depths:
        raise InputError(f"{path}: FORMAT/AD allele depths are required (GT- or PL-only input is not supported)")
    sample_ids = header.sample_ids
    if samples is not None:
        requested = set(samples)
        unknown = sorted(requested - set(sample_ids))
        if unknown:
            raise InputError(f"{path}: samples not in the header: {unknown}")
        sample_ids = tuple(name for name in sample_ids if name in requested)
    tasks = [
        (str(path), contig, start, stop, None if samples is None else sample_ids, with_payload)
        for start, stop in _windows(header.lengths.get(contig), workers)
    ]
    if len(tasks) == 1:
        results = [_decode_window(*tasks[0])]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda task: _decode_window(*task), tasks))
    positions = np.concatenate([result[0] for result in results]) if len(results) > 1 else results[0][0]
    total_sites = len(positions)
    out_sample_ids = sample_ids if canonical_ids is None else canonical_ids
    n_samples = len(out_sample_ids)
    counts = np.empty((n_samples, total_sites, 2), dtype=np.int32)
    dropped_not_snp = dropped_multiallelic = dropped_dup = 0
    meta_parts: list[tuple[int, Any]] = []
    col_offset = 0
    for ri in range(len(results)):
        win_pos, win_chunks, win_meta, n_ns, n_ma, n_dup = results[ri]
        results[ri] = None  # drop per-window tuple and positions immediately after unpacking
        dropped_not_snp += n_ns
        dropped_multiallelic += n_ma
        dropped_dup += n_dup
        if with_payload:
            meta_parts.append((len(win_pos), win_meta))
        del win_pos, win_meta
        for ci in range(len(win_chunks)):
            blk = win_chunks[ci]
            win_chunks[ci] = None  # release each site-major chunk immediately after transposing
            m = len(blk)
            if m:
                if sample_order is None:
                    counts[:, col_offset : col_offset + m, :] = np.transpose(blk, (1, 0, 2))
                elif m * n_samples * 8 > (16 << 20):
                    # Reorder large chunks in bounded <=8 MiB sample strips instead of copying the full chunk.
                    s_step = max(1, min(n_samples, (8 << 20) // (m * 8)))
                    for s0 in range(0, n_samples, s_step):
                        s1 = min(n_samples, s0 + s_step)
                        counts[s0:s1, col_offset : col_offset + m, :] = np.transpose(
                            blk[:, sample_order[s0:s1], :], (1, 0, 2)
                        )
                else:
                    counts[:, col_offset : col_offset + m, :] = np.transpose(blk[:, sample_order, :], (1, 0, 2))
                col_offset += m
            del blk
        win_chunks.clear()
        del win_chunks
    results.clear()
    dropped = {
        DROPPED_NOT_SNP: dropped_not_snp,
        DROPPED_MULTIALLELIC: dropped_multiallelic,
        DROPPED_DUPLICATE_POSITION: dropped_dup,
    }
    reads = ContigReads(contig, out_sample_ids, positions, counts, dropped)
    if not with_payload:
        return reads
    ref = np.concatenate([meta[0] for _, meta in meta_parts]) if len(meta_parts) > 1 else meta_parts[0][1][0]
    alt = np.concatenate([meta[1] for _, meta in meta_parts]) if len(meta_parts) > 1 else meta_parts[0][1][1]
    usable = np.concatenate([meta[2] for _, meta in meta_parts]) if len(meta_parts) > 1 else meta_parts[0][1][2]
    usable.flags.writeable = False
    gt_types: np.ndarray | None = None
    if not usable.all():
        gt_types = np.full((n_samples, total_sites), 2, dtype=np.int8)
        col_offset = 0
        for win_len, meta in meta_parts:
            for local_col, fb in meta[3]:
                gt_types[:, col_offset + local_col] = fb if sample_order is None else fb[sample_order]
            col_offset += win_len
        gt_types.flags.writeable = False
    meta_parts.clear()
    payload = ContigPayload(
        contig,
        out_sample_ids,
        reads.positions,
        tuple(ref.tolist()),
        tuple(alt.tolist()),
        reads.counts,
        usable,
        gt_types,
        header.lengths.get(contig),
        dropped,
    )
    return reads, payload


def read_with_payload(
    path: str | Path, contig: str, workers: int = 1, *, samples: Sequence[str] | None = None
) -> tuple[ContigReads, ContigPayload]:
    """Decode observations and consumed-source identity fields in the same single pass.

    AD availability is per record; fallback GT is retained only where AD is unusable.
    Input FILTER and GT at usable AD records have no effect on this payload.
    """
    return cast(tuple[ContigReads, ContigPayload], _read(path, contig, workers, samples, with_payload=True))


class VcfSource:
    """Indexed observations with explicit header checks and per-contig payload identity.

    Owns no checkpoint or digest cache: the evidence task binds those through ST1.
    Sample order here is the header order; CanonicalOrderSource permutes it once.
    """

    kind = "vcf"

    def __init__(self, path: str | Path, contigs: Sequence[str], *, workers: int = 1) -> None:
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise InputError(f"{path}: VCF reader workers must be a positive integer, got {workers!r}")
        self.path = Path(path)
        self._contigs = tuple(contigs)
        self.workers = workers
        self.header = inspect(self.path)

    def check(self) -> None:
        """Require AD, three unique samples, and declared populated contigs (EC01)."""
        header = self.header
        if not header.has_allele_depths:
            raise InputError(
                f"{self.path}: FORMAT/AD allele depths are required (GT- or PL-only input is not supported)"
            )
        if len(header.sample_ids) < 3 or len(set(header.sample_ids)) != len(header.sample_ids):
            raise InputError(f"{self.path}: at least three uniquely named samples are required")
        header_contigs = getattr(header, "contig_set", None)
        if header_contigs is None:
            header_contigs = set(header.contigs)
        missing = [contig for contig in self._contigs if contig not in header_contigs]
        if missing:
            raise InputError(f"{self.path}: contigs not in the header: {', '.join(missing)}")
        reader = VCF(str(self.path))
        try:
            empty = [contig for contig in self._contigs if next(iter(reader(contig)), None) is None]
        except (AssertionError, OSError, RuntimeError) as error:
            raise InputError(f"{self.path}: indexed VCF/BCF required ({error})") from error
        finally:
            reader.close()
        if empty:
            raise InputError(f"{self.path}: no indexed records for {', '.join(empty)}; select populated contigs")

    def contigs(self) -> tuple[str, ...]:
        """Configured contigs in their declared run order."""
        return self._contigs

    def sample_ids(self) -> tuple[str, ...]:
        """Header sample identifiers, before canonicalisation."""
        return self.header.sample_ids

    def identity(self) -> str:
        """Source descriptor independent of path, timestamp and header sample permutation."""
        return json_digest(dict(kind=self.kind, contigs=self._contigs, sample_ids=sorted(self.header.sample_ids)))

    def reads(
        self,
        contig: str,
        team: int | None = None,
        *,
        sample_order: np.ndarray | None = None,
        sample_ids: tuple[str, ...] | None = None,
    ) -> ContigReads:
        """Read this contig's observations without retaining identity scratch."""
        return cast(
            ContigReads,
            _read(
                self.path,
                contig,
                self.workers if team is None else team,
                None,
                with_payload=False,
                sample_order=sample_order,
                canonical_ids=sample_ids,
                header=self.header,
            ),
        )

    def read_with_payload(
        self,
        contig: str,
        team: int | None = None,
        *,
        sample_order: np.ndarray | None = None,
        sample_ids: tuple[str, ...] | None = None,
    ) -> tuple[ContigReads, ContigPayload]:
        """Read both products together; no checkpoint binding or cache side effect."""
        return cast(
            tuple[ContigReads, ContigPayload],
            _read(
                self.path,
                contig,
                self.workers if team is None else team,
                None,
                with_payload=True,
                sample_order=sample_order,
                canonical_ids=sample_ids,
                header=self.header,
            ),
        )

    def payload_identity(self, contig: str) -> str:
        """Digest freshly decoded consumed fields in this source's sample order."""
        return payload_identity(self.read_with_payload(contig)[1])

    def site_alleles(self, contig: str, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, int | None]:
        """Return REF/ALT and header length at requested positions; missing sites raise InputError."""
        payload = self.read_with_payload(contig)[1]
        return vcf_alleles._site_alleles(payload, positions)

    def allele_totals(self, contig: str, positions: np.ndarray, samples: Sequence[str]) -> tuple[np.ndarray, ...]:
        """Return AD totals, or unphased GT totals only at unusable AD records (OU01)."""
        payload = self.read_with_payload(contig)[1]
        return vcf_alleles._allele_totals(payload, positions, samples)


__all__ = ["VcfHeader", "VcfSource", "VerifiedVcfView", "inspect", "read_with_payload"]


@dataclass(frozen=True)
class VerifiedVcfView:
    """One fresh payload verified against evidence, shared by both export protocol calls."""

    payload: ContigPayload
    expected_identity: str

    def __post_init__(self) -> None:
        vcf_alleles.verify(self.payload, self.expected_identity)

    def site_alleles(self, contig: str, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, int | None]:
        """Return alleles from this verified payload; a different contig is an input error."""
        if contig != self.payload.contig:
            raise InputError(f"{contig}: verified payload belongs to {self.payload.contig}")
        return vcf_alleles._site_alleles(self.payload, positions)

    def allele_totals(self, contig: str, positions: np.ndarray, samples: Sequence[str]) -> tuple[np.ndarray, ...]:
        """Return source totals using the same fresh payload as site_alleles."""
        if contig != self.payload.contig:
            raise InputError(f"{contig}: verified payload belongs to {self.payload.contig}")
        return vcf_alleles._allele_totals(self.payload, positions, samples)
