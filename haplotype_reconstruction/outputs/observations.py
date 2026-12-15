"""Publish one immutable observation package, with truth outside the BCF header."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts.roles import record_field
from ..contracts.source import ContigReads
from ..core.concurrency import live_threads
from ..core.digest import array_digest, jsonable
from ..core.errors import InputError
from ..results.truth import (
    SIDECAR_SCHEMA,
    ContigTruth,
    file_digest,
    observation_binding,
    write_truth,
)
from .export.vcf import FILEFORMAT, BCFWriter, bcf_header_blocks, build_index, contig_line

_AD_CHUNK_SITES = 4096


def _observation_header(names: tuple[str, ...], contig_specs: list[tuple[str, int | None]]) -> str:
    return (
        FILEFORMAT
        + "##source=synthetic-observations\n"
        + "".join(contig_line(contig, length) for contig, length in contig_specs)
        + '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="REF and ALT read counts">\n'
        + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
        + "\t".join(names)
        + "\n"
    )


def _write_ad_bcf_contig(writer: BCFWriter, rid: int, positions: np.ndarray, counts: np.ndarray) -> None:
    """Stream one contig's FORMAT/AD records directly to binary BCF without text formatting or parsing."""
    n_sites = len(positions)
    for start in range(0, n_sites, _AD_CHUNK_SITES):
        stop = min(n_sites, start + _AD_CHUNK_SITES)
        ad_chunk = np.ascontiguousarray(counts[:, start:stop, :].transpose(1, 0, 2), dtype=np.int32)
        writer.write_ad_chunk(rid, positions[start:stop], ad_chunk)


@dataclass(frozen=True)
class ObservationContig:
    """One complete observation axis and its corresponding full truth."""

    reads: ContigReads = record_field("obs", dtype="ContigReads")
    truth: ContigTruth = record_field("obs", dtype="ContigTruth")
    length_bp: int = record_field("obs", units="bp", dtype="int64")


def _check_names(names, *, samples=False) -> None:
    if samples and len(names) < 3:
        raise InputError("observation package requires at least three uniquely named observed samples")
    bad = "\t\r\n " if samples else "\t\r\n ,=<>:"
    if not names or len(set(names)) != len(names) or any(not name or any(c in name for c in bad) for name in names):
        raise InputError("observation package needs unique VCF-compatible identifiers")


def _validate_contig(contig: str, names: tuple[str, ...], item: ObservationContig) -> tuple[np.ndarray, np.ndarray]:
    reads, truth = item.reads, item.truth
    positions, counts = np.asarray(reads.positions), np.asarray(reads.counts)
    if (
        reads.contig != contig
        or reads.sample_ids != names
        or tuple(truth.sample_ids) != names
        or not np.array_equal(positions, truth.positions)
    ):
        raise InputError(f"{contig}: observation and truth axes differ")
    if (
        positions.ndim != 1
        or positions.dtype != np.int64
        or not len(positions)
        or positions[0] < 1
        or np.any(positions[1:] <= positions[:-1])
    ):
        raise InputError(f"{contig}: observation package needs populated, positive, increasing sites")
    if counts.dtype != np.int32 or counts.shape != (len(names), len(positions), 2) or np.any(counts < 0):
        raise InputError(f"{contig}: FORMAT/AD must be nonnegative int32 REF, ALT counts")
    if not isinstance(item.length_bp, (int, np.integer)) or not positions[-1] <= item.length_bp <= 2147483647:
        raise InputError(f"{contig}: invalid BCF contig length")
    return positions, counts


def write_package(
    output: str | Path,
    manifest: Any,
    load_contig: Callable[[str], ObservationContig],
    inference_text: str,
    *,
    generator: Mapping[str, Any],
    settings_files: Mapping[str, Path] | None = None,
    threads: int | None = None,
) -> Path:
    """Write BCF/index, inference settings and truth, then publish the directory.

    ``load_contig`` is called once per contig, so counts are retained for at most
    one contig. Refuse malformed/empty axes without drawing replacements. A failed
    write leaves the destination unmodified; an existing nonempty package is refused.
    """
    worker_threads = max(1, int(live_threads() if threads is None else threads))
    output = Path(output).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise InputError("observation output directory must be new or empty")
    names, contigs = tuple(manifest.sample_ids), tuple(manifest.contigs)
    _check_names(names, samples=True)
    _check_names(contigs)
    if manifest.state != "complete":
        raise InputError("observation package requires complete simulated truth")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".observations-", dir=output.parent) as temporary:
        stage = Path(temporary) / "package"
        truth_dir = stage / "truth"
        truth_dir.mkdir(parents=True)
        bcf = stage / "observations.bcf"
        entries = []
        if len(contigs) == 1:
            # Single contig: length_bp is known before the first record, so stream directly to observations.bcf.
            contig = contigs[0]
            item = load_contig(contig)
            positions, counts = _validate_contig(contig, names, item)
            header = _observation_header(names, [(contig, int(item.length_bp))])
            writer = BCFWriter(bcf, header, threads=worker_threads)
            try:
                _write_ad_bcf_contig(writer, writer.contig_id(contig), positions, counts)
            finally:
                writer.close()
            index = 0
            filename = f"contig_{index:06d}.npz"
            write_truth(truth_dir / filename, item.truth)
            entries.append(
                dict(
                    contig=contig,
                    file=filename,
                    sha256=file_digest(truth_dir / filename),
                    sites=len(positions),
                    positions=array_digest(positions),
                    length_bp=int(item.length_bp),
                    payloads=observation_binding(item.reads, item.length_bp),
                )
            )
            del item, positions, counts
        else:
            # Multi-contig: stream compressed binary BCF records directly with a header flushed on a BGZF block
            # boundary, then prepend the final header carrying every discovered length_bp (zero text spool/parse).
            placeholder_header = _observation_header(names, [(contig, None) for contig in contigs])
            placeholder_prefix = bcf_header_blocks(stage, placeholder_header)
            body_bcf = stage / ".body.bcf.part"  # unpublished scratch: hts_open "wb" writes BCF whatever the name
            writer = BCFWriter(body_bcf, placeholder_header, threads=worker_threads, flush_header=True)
            try:
                for index, contig in enumerate(contigs):
                    item = load_contig(contig)
                    positions, counts = _validate_contig(contig, names, item)
                    _write_ad_bcf_contig(writer, writer.contig_id(contig), positions, counts)
                    filename = f"contig_{index:06d}.npz"
                    write_truth(truth_dir / filename, item.truth)
                    entries.append(
                        dict(
                            contig=contig,
                            file=filename,
                            sha256=file_digest(truth_dir / filename),
                            sites=len(positions),
                            positions=array_digest(positions),
                            length_bp=int(item.length_bp),
                            payloads=observation_binding(item.reads, item.length_bp),
                        )
                    )
                    del item, positions, counts
            finally:
                writer.close()
            final_header = _observation_header(
                names, [(entry["contig"], int(entry["length_bp"])) for entry in entries]
            )
            final_prefix = bcf_header_blocks(stage, final_header)
            with body_bcf.open("rb") as src, bcf.open("wb") as dst:
                leading = src.read(len(placeholder_prefix))
                if leading != placeholder_prefix:
                    raise OSError("BGZF header boundary mismatch while finalising observations.bcf")
                dst.write(final_prefix)
                shutil.copyfileobj(src, dst, length=1 << 20)
            body_bcf.unlink()
        bcf_index = Path(str(bcf) + ".csi")
        build_index(bcf, bcf_index, csi=True, threads=worker_threads)
        (stage / "inference.toml").write_text(inference_text)
        copied = []
        for name, source in (settings_files or {}).items():
            if Path(name).name != name or name in {
                "inference.toml",
                "observations.bcf",
                "observations.bcf.csi",
                "truth",
            }:
                raise InputError("observation settings files need distinct simple filenames")
            shutil.copyfile(source, stage / name)
            copied.append(dict(path=f"../{name}", sha256=file_digest(stage / name)))
        simulation = manifest.record()
        simulation["stocks"] = [
            {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in stock.items()}
            for stock in simulation["stocks"]
        ]
        document = dict(
            schema=SIDECAR_SCHEMA,
            generator=jsonable(generator),
            simulation=jsonable(simulation),
            sample_ids=names,
            contigs=entries,
            bcf=dict(path="../observations.bcf", sha256=file_digest(bcf), index_sha256=file_digest(bcf_index)),
            settings_files=[dict(path="../inference.toml", sha256=file_digest(stage / "inference.toml")), *copied],
        )
        (truth_dir / "manifest.json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
        stage.replace(output)
    return output
