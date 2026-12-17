"""Read content-bound observation truth without changing native release admission.

The sidecar stores plain truth-v2 records, a simulation manifest and independent
BCF, index, sample and site bindings. Inference never consumes these files.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path

import numpy as np

from ..contracts.payload import to_payload
from ..contracts.source import DROPPED_REASONS, ContigReads
from ..core.digest import array_digest, json_digest, jsonable
from ..core.errors import InputError
from ..stages.inputs.simulation_records import ContigTruth, SimulationManifest, truth_from_record
from ..store.protocol import ContigPayload, payload_identity

SIDECAR_SCHEMA = 1


def file_digest(path: Path) -> str:
    """SHA-256 of a file, with bounded read buffers."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_truth(path: Path, truth: ContigTruth) -> None:
    """Write a plain, pickle-free truth-v2 record to an NPZ archive."""
    arrays: dict[str, np.ndarray] = {}

    def separate(value):
        if isinstance(value, np.ndarray):
            key = f"array_{len(arrays)}"
            arrays[key] = value
            return {"array": key}
        if isinstance(value, dict):
            return {key: separate(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [separate(item) for item in value]
        return value

    metadata = separate(to_payload(truth))
    with Path(path).open("wb") as handle:
        np.savez_compressed(handle, metadata=np.asarray(json.dumps(metadata)), allow_pickle=False, **arrays)


def read_truth(path: Path) -> ContigTruth:
    """Decode a truth-v2 record (the current schema)."""
    with np.load(path, allow_pickle=False) as data:

        def restore(value):
            if isinstance(value, dict):
                if set(value) == {"array"}:
                    return data[value["array"]]
                return {key: restore(item) for key, item in value.items()}
            if isinstance(value, list):
                return [restore(item) for item in value]
            return value

        payload = restore(json.loads(str(data["metadata"])))
    return truth_from_record(payload)


def read_truth_axes(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    """Decode only sample_ids and positions from a truth-v2 NPZ without decompressing haplotype/allele arrays."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        sample_ids = tuple(str(name) for name in meta["sample_ids"])
        pos_spec = meta["positions"]
        positions = data[pos_spec["array"]] if isinstance(pos_spec, dict) and set(pos_spec) == {"array"} else np.asarray(pos_spec, dtype=np.int64)
    return sample_ids, np.asarray(positions, dtype=np.int64)


def observation_binding(reads: ContigReads, length_bp: int) -> dict[str, str]:
    """Consumed-payload identities for both supported canonical sample orders."""
    names = tuple(reads.sample_ids)
    reversed_names = names[::-1]
    name_index = {name: i for i, name in enumerate(names)}
    sites = len(reads.positions)
    ref = ("A",) * sites
    alt = ("C",) * sites
    usable = np.ones(sites, bool)
    dropped = {reason: 0 for reason in DROPPED_REASONS}
    result = {}
    for reverse in (False, True):
        ordered = tuple(sorted(names, reverse=reverse))
        if ordered == names:
            counts = reads.counts
            counts_order = None
        elif ordered == reversed_names:
            counts = reads.counts[::-1]
            counts_order = None
        else:
            counts = reads.counts
            counts_order = np.asarray([name_index[name] for name in ordered], np.int64)
        payload = ContigPayload(
            reads.contig,
            ordered,
            reads.positions,
            ref,
            alt,
            counts,
            usable,
            None,
            int(length_bp),
            dropped,
        )
        result[json_digest(ordered)] = payload_identity(payload, counts_order=counts_order)
    return result


def _project_intervals(record, rows, columns, *, paired):
    """Compress selected labels back to shared marker-index interval records in O(sum I_i log L) (L-33)."""
    offsets, starts, ends, first_labels, second_labels = [0], [], [], [], []
    n_cols = len(columns)
    for row in rows:
        first, stop = record.offsets[row : row + 2]
        if n_cols:
            rec_starts = record.start[first:stop]
            pos = np.searchsorted(columns, rec_starts, side="left")
            if len(pos) and int(pos[0]) == 0:
                seg_ends = np.empty_like(pos)
                seg_ends[:-1] = pos[1:]
                seg_ends[-1] = n_cols
                idx = np.flatnonzero(seg_ends > pos)
                if len(idx):
                    p_starts = pos[idx]
                    p_ends = seg_ends[idx]
                    if paired:
                        v1 = record.hap1[first + idx]
                        v2 = record.hap2[first + idx]
                        changes = (v1[1:] != v1[:-1]) | (v2[1:] != v2[:-1]) if len(idx) > 1 else np.empty(0, dtype=bool)
                    else:
                        v1 = record.source[first + idx]
                        changes = (v1[1:] != v1[:-1]) if len(idx) > 1 else np.empty(0, dtype=bool)
                    splits = np.flatnonzero(changes)
                    b_start = np.r_[0, splits + 1]
                    b_end = np.r_[splits, len(idx) - 1]
                    starts.extend(p_starts[b_start].tolist())
                    ends.extend(p_ends[b_end].tolist())
                    first_labels.extend(v1[b_start].tolist())
                    if paired:
                        second_labels.extend(v2[b_start].tolist())
            else:
                segment = np.searchsorted(rec_starts, columns, side="right") - 1 + first
                if paired:
                    first_values, second_values = record.hap1[segment], record.hap2[segment]
                    changes = (first_values[1:] != first_values[:-1]) | (second_values[1:] != second_values[:-1])
                else:
                    first_values = record.source[segment]
                    changes = first_values[1:] != first_values[:-1]
                boundaries = np.r_[0, np.flatnonzero(changes) + 1]
                starts.extend(boundaries.tolist())
                ends.extend(np.r_[boundaries[1:], n_cols].tolist())
                first_labels.extend(first_values[boundaries].tolist())
                if paired:
                    second_labels.extend(second_values[boundaries].tolist())
        offsets.append(len(starts))
    result = dict(offsets=np.asarray(offsets, np.int64), start=np.asarray(starts, np.int64))
    if paired:
        result.update(
            end=np.asarray(ends, np.int64),
            hap1=np.asarray(first_labels, np.int32),
            hap2=np.asarray(second_labels, np.int32),
        )
    else:
        result["source"] = np.asarray(first_labels, np.int32)
    return result


def _projection_indices(truth, positions, sample_ids):
    """Validate identifier subsets without gathering dense truth arrays."""
    names = tuple(map(str, sample_ids))
    sites = np.asarray(positions)
    if sites.ndim != 1 or sites.dtype.kind not in "iu" or np.any(sites[1:] <= sites[:-1]):
        raise InputError("projected truth sites must be strictly increasing integer positions")
    if len(set(names)) != len(names) or len(set(truth.sample_ids)) != len(truth.sample_ids):
        raise InputError("projected truth requires unique sample identifiers")
    by_name = {name: i for i, name in enumerate(truth.sample_ids)}
    missing = set(names) - set(by_name)
    if missing:
        raise InputError(f"samples absent from truth: {', '.join(sorted(missing))}")
    columns = np.searchsorted(truth.positions, sites)
    if np.any(columns >= len(truth.positions)) or not np.array_equal(truth.positions[columns], sites):
        raise InputError("run sites are absent from truth")
    rows = np.asarray([by_name[name] for name in names], np.int64)
    return names, sites, rows, columns


def _project_markers(columns, original):
    """Map sorted marker indices onto the projected site axis, dropping removed sites."""
    projected = np.searchsorted(columns, original)
    valid = projected < len(columns)
    projected, original = projected[valid], original[valid]
    return projected[columns[projected] == original]


def _regular_slice(indices: np.ndarray) -> slice | None:
    """Return an equivalent slice when 1-D ``indices`` is an arithmetic progression, else None."""
    n = len(indices)
    if n == 0:
        return slice(0, 0)
    first = int(indices[0])
    if n == 1:
        return slice(first, first + 1, 1)
    step = int(indices[1]) - first
    if step == 0 or not bool(np.all(indices[1:] == indices[:-1] + step)):
        return None
    stop = int(indices[-1]) + step
    return slice(first, None if stop < 0 else stop, step)


def _take_rows_cols(
    array: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    *,
    same_rows: bool,
    row_slice: slice | None,
    same_cols: bool,
    col_slice: slice | None,
) -> np.ndarray:
    """Index ``array[rows][:, columns]`` without copying identity/slice axes or an intermediate ``array[rows]``."""
    if same_rows and same_cols:
        return array
    if same_cols:
        return array[row_slice] if row_slice is not None else array[rows]
    if col_slice is not None and (same_rows or row_slice is not None):
        return array[:, col_slice] if same_rows else array[row_slice, col_slice]
    if same_rows:
        return array[:, columns]
    out = np.empty((len(rows), len(columns), *array.shape[2:]), dtype=array.dtype)
    if out.size == 0:
        return out
    for dst, src in enumerate(rows.tolist()):
        if col_slice is not None:
            out[dst] = array[src, col_slice]
        else:
            np.take(array[src], columns, axis=0, out=out[dst])
    return out


def project_truth(truth: ContigTruth, positions, sample_ids) -> ContigTruth:
    """Project shared truth by identifiers, including its marker-index records.

    Founder evaluation keeps the original record and its immutable truth grid.
    Phase/genotype evaluation receives this separate record on the product axes.
    """
    names, sites, rows, columns = _projection_indices(truth, positions, sample_ids)
    same_rows = names == tuple(truth.sample_ids)
    row_slice = None if same_rows else _regular_slice(rows)
    same_cols = len(columns) == len(truth.positions) and (
        len(columns) == 0 or (int(columns[0]) == 0 and int(columns[-1]) == len(columns) - 1)
    )
    col_slice = None if same_cols else _regular_slice(columns)

    def take_2d(array: np.ndarray) -> np.ndarray:
        return _take_rows_cols(
            array, rows, columns, same_rows=same_rows, row_slice=row_slice, same_cols=same_cols, col_slice=col_slice
        )

    def take_rows(array: np.ndarray) -> np.ndarray:
        if same_rows:
            return array
        return array[row_slice] if row_slice is not None else array[rows]

    def take_cols_1d(array: np.ndarray) -> np.ndarray:
        if same_cols:
            return array
        return array[col_slice] if col_slice is not None else array[columns]

    payload = to_payload(truth)
    payload.update(
        sample_ids=names,
        positions=truth.positions if same_cols else sites.astype(np.int64),
        alleles=take_2d(truth.alleles),
        source_haplotypes=(
            truth.source_haplotypes
            if same_cols
            else (truth.source_haplotypes[:, col_slice] if col_slice is not None else truth.source_haplotypes[:, columns])
        ),
        reference_derived=take_cols_1d(truth.reference_derived),
        spurious=take_cols_1d(truth.spurious),
        founder_mosaics=_project_intervals(
            truth.founder_mosaics, range(len(truth.founder_mosaics.offsets) - 1), columns, paired=False
        ),
    )
    for key in ("painting", "source_painting"):
        payload[key] = _project_intervals(getattr(truth, key), rows, columns, paired=True)
    offsets, markers = [0], []
    for row in rows:
        for slot in (0, 1):
            first, stop = truth.flips.offsets[2 * row + slot : 2 * row + slot + 2]
            markers.extend(_project_markers(columns, truth.flips.markers[first:stop]).tolist())
            offsets.append(len(markers))
    payload["flips"] = dict(offsets=np.asarray(offsets, np.int64), markers=np.asarray(markers, np.int64))
    crossovers = truth.crossovers
    name_index = {name: i for i, name in enumerate(names)}
    chosen = np.asarray([i for i, child in enumerate(crossovers.child) if child in name_index], np.int64)
    offsets, events = [0], []
    for i in chosen:
        first, stop = crossovers.offsets[i : i + 2]
        events.extend(crossovers.positions[first:stop].tolist())
        offsets.append(len(events))
    payload["crossovers"] = dict(
        child_index=np.asarray([name_index[crossovers.child[i]] for i in chosen], np.int64),
        child=tuple(crossovers.child[i] for i in chosen),
        parent=tuple(crossovers.parent[i] for i in chosen),
        parent_slot=crossovers.parent_slot[chosen],
        cohort_index=crossovers.cohort_index[chosen],
        offsets=np.asarray(offsets, np.int64),
        positions=np.asarray(events, np.float64),
    )
    if truth.missed is not None:
        payload["missed"] = take_2d(truth.missed)
    if truth.systematic_site is not None:
        payload["systematic_site"] = take_cols_1d(truth.systematic_site)
    if truth.structure is not None:
        structure = truth.structure
        switch_offsets, switches = [0], []
        for i in chosen:
            first, stop = structure.switch_offsets[i : i + 2]
            switches.extend(structure.switch_positions[first:stop].tolist())
            switch_offsets.append(len(switches))
        paralog_offsets, paralog_sites = [0], []
        for v in range(len(structure.paralog_offsets) - 1):
            first, stop = structure.paralog_offsets[v : v + 2]
            paralog_sites.extend(_project_markers(columns, structure.paralog_sites[first:stop]).tolist())
            paralog_offsets.append(len(paralog_sites))
        payload["structure"] = dict(
            payload["structure"],
            sample_carries=take_rows(structure.sample_carries),
            switch_offsets=np.asarray(switch_offsets, np.int64),
            switch_positions=np.asarray(switches, np.float64),
            paralog_offsets=np.asarray(paralog_offsets, np.int64),
            paralog_sites=np.asarray(paralog_sites, np.int64),
            collapsed_copies=(
                take_rows(structure.collapsed_copies)
                if structure.collapsed_copies.shape[0]
                else structure.collapsed_copies
            ),
            collapsed_psv_sites=_project_markers(columns, structure.collapsed_psv_sites).astype(np.int64),
        )
    if truth.injected_alleles is not None:
        payload["injected_alleles"] = take_2d(truth.injected_alleles)
    if truth.injected_mask is not None:
        payload["injected_mask"] = take_2d(truth.injected_mask)
    if truth.contamination_share is not None:
        payload["contamination_share"] = take_rows(truth.contamination_share)
    if truth.contamination_donor is not None:
        payload["contamination_donor"] = (
            truth.contamination_donor if same_rows else tuple(truth.contamination_donor[i] for i in rows)
        )
    if truth.duplicate_rate is not None:
        payload["duplicate_rate"] = take_rows(truth.duplicate_rate)
    if truth.library_error_factor is not None:
        payload["library_error_factor"] = take_rows(truth.library_error_factor)
    return truth_from_record(payload)


class TruthSidecar:
    """A checked frozen package; run bindings are checked separately from file digests."""

    def __init__(self, directory: str | Path, *, bcf: str | Path | None = None):
        self.root = Path(directory).expanduser().resolve()
        self.document = json.loads((self.root / "manifest.json").read_text())
        if self.document.get("schema") != SIDECAR_SCHEMA:
            raise InputError("unsupported observation truth manifest schema")
        self.manifest = SimulationManifest.from_record(self.document["simulation"])
        self.sample_ids = tuple(self.document["sample_ids"])
        self.contigs = tuple(entry["contig"] for entry in self.document["contigs"])
        if (
            self.sample_ids != self.manifest.sample_ids
            or self.contigs != self.manifest.contigs
            or len(set(self.contigs)) != len(self.contigs)
            or len(self.sample_ids) < 3
            or len(set(self.sample_ids)) != len(self.sample_ids)
        ):
            raise InputError("truth manifest sample or contig axes differ")
        self.bcf = (self.root / self.document["bcf"]["path"]).resolve() if bcf is None else Path(bcf).resolve()
        if file_digest(self.bcf) != self.document["bcf"]["sha256"]:
            raise InputError("observation BCF digest differs from truth binding")
        if file_digest(Path(str(self.bcf) + ".csi")) != self.document["bcf"]["index_sha256"]:
            raise InputError("observation BCF index digest differs from truth binding")
        for entry in self.document.get("settings_files", ()):
            path = self.root / entry["path"]
            if file_digest(path) != entry["sha256"]:
                raise InputError("observation settings file digest differs from truth binding")
        self._entries = {entry["contig"]: entry for entry in self.document["contigs"]}

    def decoded_bytes(self, contig: str) -> int:
        """Budget the uncompressed NPY members without loading the truth arrays."""
        from zipfile import ZipFile

        with ZipFile(self.root / self._entries[contig]["file"]) as archive:
            return sum(member.file_size for member in archive.infolist())

    def truth(self, contig: str) -> ContigTruth:
        """Verify bytes and axes before returning a frozen shared truth record."""
        if contig not in self._entries:
            raise InputError(f"{contig}: absent from observation truth")
        entry = self._entries[contig]
        path = self.root / entry["file"]
        if file_digest(path) != entry["sha256"]:
            raise InputError(f"{contig}: truth record digest differs")
        truth = read_truth(path)
        if (
            tuple(truth.sample_ids) != self.sample_ids
            or array_digest(truth.positions) != entry["positions"]
            or len(truth.positions) != entry["sites"]
        ):
            raise InputError(f"{contig}: truth sample or site axis differs from manifest")
        return truth

    def _truth_axes(self, contig: str) -> tuple[tuple[str, ...], np.ndarray]:
        """Verify bytes and axes without decompressing haplotype/allele arrays."""
        if contig not in self._entries:
            raise InputError(f"{contig}: absent from observation truth")
        entry = self._entries[contig]
        path = self.root / entry["file"]
        if file_digest(path) != entry["sha256"]:
            raise InputError(f"{contig}: truth record digest differs")
        sample_ids, positions = read_truth_axes(path)
        if (
            sample_ids != self.sample_ids
            or array_digest(positions) != entry["positions"]
            or len(positions) != entry["sites"]
        ):
            raise InputError(f"{contig}: truth sample or site axis differs from manifest")
        return sample_ids, positions

    def validate_run(self, reader, contigs: Sequence[str] | None = None) -> None:
        """Bind checked run inputs to the package before any score is computed."""
        from types import SimpleNamespace

        if reader.manifest.get("source", {}).get("kind") != "vcf":
            raise InputError("truth sidecars require a VCF-route run")
        if tuple(reader.manifest.get("source", {}).get("input_sample_ids", ())) != self.sample_ids:
            raise InputError("run input sample order differs from observation truth binding")
        if set(reader.contigs) - set(self.contigs):
            raise InputError("run contigs are absent from observation truth")
        selected = tuple(reader.contigs)
        if contigs is not None:
            requested = tuple(contigs)
            if len(set(requested)) != len(requested) or set(requested) - set(selected):
                raise InputError("evaluation contigs must be unique names in this simulation")
            requested_set = frozenset(requested)
            selected = tuple(c for c in selected if c in requested_set)
        for contig in selected:
            axes = reader.observation_axes(contig)
            entry = self._entries[contig]
            expected = entry["payloads"].get(json_digest(axes.sample_ids))
            if axes.payload_identity != expected:
                raise InputError(f"{contig}: run consumed a different observation payload")
            truth_samples, truth_positions = self._truth_axes(contig)
            _projection_indices(
                SimpleNamespace(sample_ids=truth_samples, positions=truth_positions),
                axes.positions,
                axes.sample_ids,
            )

    def description(self) -> dict:
        """Portable provenance for an evaluation report."""
        return jsonable(
            dict(schema=SIDECAR_SCHEMA, generator=self.document["generator"], bcf_sha256=self.document["bcf"]["sha256"])
        )
