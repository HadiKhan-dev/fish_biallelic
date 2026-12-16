"""Lightweight join-only derivation, local scoring identity, and join codecs.

Kept free of post-join refinement, exchange, and gap_refit imports so
JOIN_CODE_ROOTS binds only the modules that execute during a join batch (A17-12).
Local scoring identity (A20-01 / A35-02) binds the batch's exact objective mask plus
per-sample boundary float32 scoring triples, guaranteeing bit-identical join caching
without whole-contig objective invalidation across ctx.l1 -> ctx.l2 -> final.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass, replace
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from haplotype_reconstruction.contracts.assembly import JoinRecord, JoinTask, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.contracts.roles import require_schema
from haplotype_reconstruction.core.digest import array_digest, json_digest
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.identity import CodeIdentity, code_dependency_identity
from haplotype_reconstruction.store.protocol import Derivation, NumericalPolicy, publish, resume

JOINS = "assembly/joins/"
SCHEMA = 1

JOIN_CODE_ROOTS = (
    "haplotype_reconstruction.science.assembly.evidence",
    "haplotype_reconstruction.science.assembly.hierarchy.batch",
    "haplotype_reconstruction.stages.assembly.join_records",
)


_MAP_IDENTITY_CACHE: WeakKeyDictionary[ChromosomeGeneticMap, dict[str, Any]] = WeakKeyDictionary()
_MAP_IDENTITY_LOCK = threading.Lock()


def identity_value(value: Any) -> Any:
    """Hash array leaves while preserving scalar/container structure and presence."""
    if isinstance(value, np.ndarray):
        return {"array": array_digest(value)}
    if isinstance(value, ChromosomeGeneticMap):
        with _MAP_IDENTITY_LOCK:
            cached = _MAP_IDENTITY_CACHE.get(value)
        if cached is not None:
            return dict(cached)
        computed = {
            f.name: identity_value(getattr(value, f.name))
            for f in fields(value)
            if f.name not in ("schema",) and f.metadata.get("stored", True)
        }
        with _MAP_IDENTITY_LOCK:
            _MAP_IDENTITY_CACHE[value] = computed
        return dict(computed)
    if isinstance(value, ReleaseFamily):
        return {key: identity_value(item) for key, item in value.items()}
    if is_dataclass(value):
        return {
            f.name: identity_value(getattr(value, f.name))
            for f in fields(value)
            if f.name not in ("schema",) and f.metadata.get("stored", True)
        }
    if isinstance(value, Mapping):
        return {key: identity_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [identity_value(item) for item in value]
    return value


def join_code() -> CodeIdentity:
    """The code closure every join derivation binds: hash it once per level, not once per batch."""
    return code_dependency_identity(JOIN_CODE_ROOTS)


def normalise_join_task(task: JoinTask) -> tuple[JoinTask, int, int]:
    """Rebase sample/site transport axes on a JoinTask without copying scoring data."""
    first = int(task.prepared[0].site_start)
    stop = int(task.prepared[-1].site_start + task.prepared[-1].sites)
    prepared = tuple(replace(p, block=index, site_start=p.site_start - first) for index, p in enumerate(task.prepared))
    local = replace(task, index=0, prepared=prepared, samples=np.arange(len(task.samples), dtype=np.int64))
    return local, first, stop


def prepared_field_digests(prepared: Sequence[PreparedPanel]) -> dict[int, dict[str, dict[str, str]]]:
    """Hash each prepared panel's four join-bound arrays once, keyed by ``panel.block``, for reuse across levels."""
    return {
        int(p.block): dict(
            positions={"array": array_digest(p.positions)},
            kept={"array": array_digest(p.kept)},
            released={"array": array_digest(p.released)},
            inference={"array": array_digest(p.inference)},
        )
        for p in prepared
    }


def _prepared_join_identity(
    prepared: Sequence[PreparedPanel],
    *,
    source_blocks: Sequence[int] | None = None,
    field_digests: Mapping[int, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Hash the prepared-panel fields bound by join derivations (excluding unused alt_probability/support)."""
    if field_digests is not None and source_blocks is not None:
        return [
            dict(block=int(p.block), site_start=int(p.site_start), **field_digests[int(src_block)])
            for p, src_block in zip(prepared, source_blocks, strict=True)
        ]
    return [
        dict(
            block=int(p.block),
            site_start=int(p.site_start),
            positions={"array": array_digest(p.positions)},
            kept={"array": array_digest(p.kept)},
            released={"array": array_digest(p.released)},
            inference={"array": array_digest(p.inference)},
        )
        for p in prepared
    ]


def _scoring_slice_digest(scoring: np.ndarray, samples: np.ndarray, first: int, stop: int) -> str:
    """Exact array_digest(np.ascontiguousarray(scoring[samples, first:stop])) streamed row-by-row
    without allocating a multi-GiB full-slice copy."""
    arr = np.asarray(scoring)
    sample_indices = np.asarray(samples, dtype=np.int64)
    shape = (len(sample_indices), stop - first, *arr.shape[2:])
    digest = hashlib.sha256()
    digest.update(arr.dtype.str.encode() + b"\0" + repr(shape).encode() + b"\0")
    if shape[0] and shape[1]:
        for sample in sample_indices.tolist():
            row = np.ascontiguousarray(arr[sample, first:stop])
            digest.update(memoryview(row).cast("B"))
    return digest.hexdigest()


def objective_sites_mask(prepared: Sequence[PreparedPanel], sites: int) -> np.ndarray:
    """bool[sites]: objective sites of ``prepared`` (identical to read_memory.objective_sites, zero extra imports)."""
    mask = np.zeros(int(sites), dtype=np.bool_)
    for panel in prepared:
        start = int(panel.site_start)
        kept = np.asarray(panel.kept, dtype=np.bool_)
        mask[start : start + len(kept)] = kept & np.any(np.asarray(panel.inference) >= 0, axis=0)
    return mask


def local_scoring_identity(
    base_scoring_identity: str,
    objective: np.ndarray,
    scoring: np.ndarray | None,
    neutral: np.ndarray | None,
    samples: np.ndarray,
    first: int,
    stop: int,
    *,
    objective_digest: str | None = None,
) -> str:
    """Exact batch-local scoring identity for read-sharing-corrected scoring views (A20-01 / A35-02).

    In ``science.assembly.evidence._stay_probabilities``, the read-sharing correction at a sample's
    informative objective site ``j`` depends only on its immediately preceding and immediately following
    informative objective sites. Therefore, within batch ``[first, stop)``:
    - every interior informative objective site ``j_first(s) < j < j_last(s)`` is a pure function of
      ``(base_scoring_identity, objective[first:stop])``;
    - every non-objective or uninformative site is untouched (pure function of ``base_scoring_identity``);
    - only each sample's first and last informative objective sites ``j_first(s)`` and ``j_last(s)`` inside
      ``[first, stop)`` can be affected by ``objective`` outside ``[first, stop)``.

    Hashing ``base_scoring_identity`` + ``objective[first:stop]`` + each sample's exact boundary float32
    triples ``scoring[s, j_first(s)]`` and ``scoring[s, j_last(s)]`` (with their indices) is 100%
    bit-identical to hashing the full slice, with zero false cache hits and full cache reuse across
    distant block changes. When ``scoring`` is None, hashes the full ``objective`` mask safely (since any
    sample uninformative at ``prev_obj``/``next_obj`` depends on earlier/later informative objective sites).
    """
    obj = np.asarray(objective, dtype=np.bool_)
    first_i, stop_i = int(first), int(stop)
    if scoring is None:
        return json_digest(
            dict(
                base=base_scoring_identity,
                span=[first_i, stop_i],
                objective=(
                    array_digest(np.ascontiguousarray(obj, dtype=np.bool_))
                    if objective_digest is None
                    else objective_digest
                ),
            )
        )
    obj_slice = np.ascontiguousarray(obj[first_i:stop_i], dtype=np.bool_)
    obj_local = np.flatnonzero(obj_slice)
    sample_indices = np.asarray(samples, dtype=np.int64)
    n_samples = len(sample_indices)
    probe = scoring if neutral is None else neutral
    bounds_idx = np.full((n_samples, 2), -1, dtype=np.int64)
    bounds_val = np.zeros((n_samples, 2, 3), dtype=np.float32)
    if len(obj_local) and n_samples:
        obj_abs = obj_local + first_i
        n_obj = len(obj_abs)
        chunk_size = 4096
        for out_i, s in enumerate(sample_indices.tolist()):
            row_p = probe[s]
            j_first = -1
            for start in range(0, n_obj, chunk_size):
                chunk = obj_abs[start : start + chunk_size]
                vals = np.asarray(row_p[chunk], dtype=np.float64)
                ok = ((vals[:, 0] + vals[:, 1] + vals[:, 2]) > 0.0) & ~((vals[:, 0] == vals[:, 1]) & (vals[:, 1] == vals[:, 2]))
                if np.any(ok):
                    j_first = int(chunk[int(np.argmax(ok))])
                    break
            if j_first < 0:
                continue
            j_last = j_first
            for stop_idx in range(n_obj, 0, -chunk_size):
                start = max(0, stop_idx - chunk_size)
                if int(obj_abs[stop_idx - 1]) <= j_first:
                    break
                chunk = obj_abs[start:stop_idx]
                vals = np.asarray(row_p[chunk], dtype=np.float64)
                ok = ((vals[:, 0] + vals[:, 1] + vals[:, 2]) > 0.0) & ~((vals[:, 0] == vals[:, 1]) & (vals[:, 1] == vals[:, 2]))
                if np.any(ok):
                    candidate = int(chunk[len(chunk) - 1 - int(np.argmax(ok[::-1]))])
                    if candidate > j_first:
                        j_last = candidate
                    break
            bounds_idx[out_i, 0] = j_first - first_i
            bounds_idx[out_i, 1] = j_last - first_i
            bounds_val[out_i, 0] = scoring[s, j_first]
            bounds_val[out_i, 1] = scoring[s, j_last]
    return json_digest(
        dict(
            base=base_scoring_identity,
            objective=array_digest(obj_slice),
            boundary_sites=array_digest(bounds_idx),
            boundary_values=array_digest(bounds_val),
        )
    )


def join_derivation(
    task: JoinTask,
    scoring: np.ndarray | None = None,
    *,
    evidence_identity: str,
    scoring_identity: str | None = None,
    objective: np.ndarray | None = None,
    neutral: np.ndarray | None = None,
    numerical_policy: NumericalPolicy | None = None,
    code: CodeIdentity | None = None,
    settings_identity: Mapping[str, Any] | None = None,
    objective_digest: str | None = None,
    prepared_digests: Mapping[int, Mapping[str, Any]] | None = None,
) -> Derivation:
    """Identity of precisely the normalized batch data, masks, branches and sources.

    Cached PreparedPanel.digest is never read. Absolute bp positions, inference
    and release arrays are bound directly (unused alt_probability/support are omitted).
    L1 omits unused horizon controls. When ``scoring_identity`` is provided without
    ``objective``, scoring is bound by upstream identity + (samples, site_span) with
    zero array indexing; when ``objective`` is also provided (read-sharing correction
    active), ``local_scoring_identity`` binds only the batch's objective slice and
    per-sample boundary float32 triples for exact bit-identical locality.
    """
    local, first, stop = normalise_join_task(task)
    settings = identity_value(local.settings) if settings_identity is None else dict(settings_identity)
    if local.settings.level_one:
        settings["recombination_tolerance"] = None
    parameters: dict[str, Any] = dict(
        settings=settings,
        prepared=_prepared_join_identity(
            local.prepared,
            source_blocks=[int(p.block) for p in task.prepared] if prepared_digests is not None else None,
            field_digests=prepared_digests,
        ),
        components=identity_value(local.components),
        branches=identity_value(local.branches),
        branch_sources=identity_value(local.branch_sources),
        common_usable=identity_value(local.common_usable),
        common_mask_lost=local.common_mask_lost,
        common_usable_lost=local.common_usable_lost,
        overflow=local.overflow,
    )
    if scoring_identity is not None:
        parameters["samples"] = identity_value(np.asarray(task.samples, dtype=np.int64))
        parameters["site_span"] = [first, stop]
        if objective is not None:
            sc_arr = scoring if isinstance(scoring, np.ndarray) else None
            nu_arr = neutral if isinstance(neutral, np.ndarray) else None
            bound_scoring = local_scoring_identity(
                scoring_identity,
                objective,
                sc_arr,
                nu_arr,
                task.samples,
                first,
                stop,
                objective_digest=objective_digest,
            )
        else:
            bound_scoring = scoring_identity
        upstream = dict(evidence=evidence_identity, scoring=bound_scoring)
    else:
        if scoring is None:
            raise ValueError("join_derivation requires either scoring or scoring_identity")
        parameters["samples"] = identity_value(local.samples)
        upstream = dict(evidence=evidence_identity, scoring=_scoring_slice_digest(scoring, task.samples, first, stop))
    return Derivation(
        code_dependency_identity(JOIN_CODE_ROOTS) if code is None else code,
        parameters,
        numerical_policy or NumericalPolicy.current(),
        dict(upstream),
        tie_reverse=local.settings.reverse,
        schema=SCHEMA,
    )


def encode_join(record: JoinRecord) -> dict:
    payload = to_payload(record)
    payload["release_alternatives"] = [dict(f) for f in record.release_alternatives]
    payload["summary"] = None if record.summary is None else record.summary.record()
    return payload


def decode_join(payload: Mapping[str, Any], *, index: int) -> JoinRecord:
    require_schema(payload, SCHEMA)
    from haplotype_reconstruction.science.assembly.join.diagnostics import JoinSummary

    payload = dict(payload, index=index)
    payload["summary"] = None if payload["summary"] is None else JoinSummary.from_record(payload["summary"])
    payload["release_alternatives"] = tuple(ReleaseFamily.from_mapping(f) for f in payload["release_alternatives"])
    return JoinRecord(**payload)


def load_join(file: CheckpointFile, identity: str, *, index: int, reader: Any = None) -> JoinRecord | None:
    stored = resume(file, JOINS + identity, identity, reader=reader)
    return None if stored is None else decode_join(stored.payload, index=index)


def save_join(file: CheckpointFile, identity: str, result: JoinRecord) -> None:
    publish(file, JOINS + identity, identity, encode_join(result))


__all__ = [
    "JOINS",
    "JOIN_CODE_ROOTS",
    "SCHEMA",
    "decode_join",
    "encode_join",
    "identity_value",
    "join_code",
    "join_derivation",
    "load_join",
    "local_scoring_identity",
    "normalise_join_task",
    "objective_sites_mask",
    "save_join",
]
