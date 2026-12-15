"""Decode simulation records for results without importing stage orchestration.

Run-level manifest schema 2 binds the realised seed and ordered truth tables.
Contig reads and truth require independently supplied expected payload identity;
store.protocol.resume validates the immutable envelope before these decoders check
or reconstruct the schema-2 values. Publication, seed binding and resume scheduling
remain in stages.inputs.simulation (P3 ruling 8).
"""

from __future__ import annotations

from typing import Any

from ...core.errors import InputError
from ...simulation.truth import (
    MANIFEST,
    READS,
    SCHEMA,
    TRUTH,
    ContigTruth,
    SimulationManifest,
    require_simulation_schema,
    truth_from_record,
)
from ...store.container import CheckpointFile
from ...store.protocol import read_items, resume
from ...store.store import CheckpointStore
from ..record_support import RecordReader, record_progress

__all__ = [
    "check_reads",
    "load_manifest",
    "load_reads",
    "load_truth",
    "progress",
    "reads_reader",
    "truth_reader",
]


def reads_reader(identity: str) -> RecordReader[dict[str, Any]]:
    """Schema-checked RecordReader for a contig's simulated reads payload."""
    return RecordReader(identity, READS, lambda payload: dict(payload), schema=SCHEMA)


def truth_reader(identity: str) -> RecordReader[ContigTruth]:
    """Schema-checked RecordReader for a contig's simulated truth record."""
    return RecordReader(identity, TRUTH, truth_from_record, schema=SCHEMA)


def progress(file: CheckpointFile) -> dict[str, Any]:
    """Status row for a contig's simulated reads without decoding arrays."""
    return record_progress(file, READS, stage="simulation")


def load_manifest(store: CheckpointStore) -> SimulationManifest | None:
    """Return the bound run-level simulation manifest, checking its schema."""
    payload = store.control(MANIFEST)
    if payload is None:
        return None
    require_simulation_schema(payload)
    return SimulationManifest.from_record(payload)


def load_reads(file: CheckpointFile, identity: str) -> dict[str, Any]:
    """Read an identity-checked observation payload; refuse a missing contig."""
    reader = reads_reader(identity)
    record = resume(file, reader.key, reader.identity)
    if record is None:
        raise InputError(f"{file.label}: no simulated reads")
    return reader.decode(record.payload)


def check_reads(file: CheckpointFile, identity: str) -> None:
    """Refuse a missing contig, another identity or schema, as load_reads does, without decoding the counts (release
    4.10: the simulation's completion and resume checks; the evidence stage decodes and checks them in full)."""
    record = read_items(file, READS, identity, ("schema",))
    if record is None:
        raise InputError(f"{file.label}: no simulated reads")
    require_simulation_schema(record.payload)


def load_truth(file: CheckpointFile, identity: str) -> ContigTruth:
    """Read identity-checked truth for evaluation, never for inference."""
    reader = truth_reader(identity)
    record = resume(file, reader.key, reader.identity)
    if record is None:
        raise InputError(f"{file.label}: no simulated truth")
    return reader.decode(record.payload)
