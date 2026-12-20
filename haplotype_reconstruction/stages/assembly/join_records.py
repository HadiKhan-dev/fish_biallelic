"""Lightweight join-only derivation, local scoring identity, and join codecs.

Kept free of post-join refinement, exchange, and gap_refit imports so
JOIN_CODE_ROOTS binds only the modules that execute during a join batch (A17-12).
Corrected joins bind the scored cells used by the batch. A change to read
sharing outside the batch matters only if its effect reaches those cells.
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
from haplotype_reconstruction.science.assembly.prepared import scoring_alleles
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.identity import CodeIdentity, code_dependency_identity
from haplotype_reconstruction.store.protocol import Derivation, NumericalPolicy, publish, resume

JOINS = "assembly/joins/"
SCHEMA = 1
# join_replay decides which recorded join a probability-only revisit publishes under its own identity, so it is
# bound with the modules that compute a join.
JOIN_CODE_ROOTS = (
    "haplotype_reconstruction.science.assembly.evidence",
    "haplotype_reconstruction.science.assembly.hierarchy.batch",
    "haplotype_reconstruction.stages.assembly.join_records",
    "haplotype_reconstruction.stages.assembly.join_replay",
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


# The entry of a panel's field digests that holds its graded calls (prepared.scoring_alleles): what the join's
# likelihoods read of the stored ALT probabilities. It replaces ``alt_probability`` in the probability-free
# identity (join_identities) and never enters the join identity itself.
GRADES = "grades"


def _panel_field_digests(p: PreparedPanel) -> dict[str, dict[str, str]]:
    return dict(
        positions={"array": array_digest(p.positions)},
        kept={"array": array_digest(p.kept)},
        released={"array": array_digest(p.released)},
        inference={"array": array_digest(p.inference)},
        alt_probability={"array": array_digest(p.alt_probability)},
        reading_level={"scalar": json_digest(p.reading_level)},
        **{GRADES: {"array": array_digest(scoring_alleles(p))}},
    )


def prepared_field_digests(prepared: Sequence[PreparedPanel]) -> dict[int, dict[str, dict[str, str]]]:
    """Hash each prepared panel's five join-bound arrays, their reading level and their graded calls once, keyed by
    ``panel.block``, for reuse across levels."""
    return {int(p.block): _panel_field_digests(p) for p in prepared}


def _prepared_join_identity(
    prepared: Sequence[PreparedPanel],
    *,
    source_blocks: Sequence[int] | None = None,
    field_digests: Mapping[int, Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hash the prepared-panel fields bound by join derivations (excluding unused support): (the join identity's
    entries, the probability-free entries with the graded calls in place of the stored ALT probabilities)."""
    if field_digests is not None and source_blocks is not None:
        digests = [dict(field_digests[int(src_block)]) for src_block in source_blocks]
    else:
        digests = [_panel_field_digests(p) for p in prepared]
    full, graded = [], []
    for p, entry in zip(prepared, digests, strict=True):
        if GRADES not in entry:
            # A caller's digests from before the graded calls were hashed with them.
            entry = dict(entry, **{GRADES: {"array": array_digest(scoring_alleles(p))}})
        axes = dict(block=int(p.block), site_start=int(p.site_start))
        full.append(dict(axes, **{name: value for name, value in entry.items() if name != GRADES}))
        graded.append(dict(axes, **{name: value for name, value in entry.items() if name != "alt_probability"}))
    return full, graded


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
        mask[start : start + len(kept)] = kept & np.any(scoring_alleles(panel) >= 0, axis=0)
    return mask


def local_scoring_identity(
    base_scoring_identity: str,
    objective: np.ndarray,
    scoring: np.ndarray | None,
    samples: np.ndarray,
    first: int,
    stop: int,
    *,
    objective_digest: str | None = None,
) -> str:
    """Bind the corrected scores of the selected samples over just this batch.

    A fractional read-memory update retains part of the preceding state.
    Even interior cells can change with the same called sites and identical
    endpoint scores. Stream one sample at a time to bound scratch. With no
    array the caller supplies the upstream identity and full objective mask.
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
    return json_digest(
        dict(
            base=base_scoring_identity,
            objective=array_digest(obj_slice),
            scoring=_scoring_slice_digest(scoring, samples, first_i, stop_i),
        )
    )


def join_derivation(
    task: JoinTask,
    scoring: np.ndarray | None = None,
    *,
    evidence_identity: str,
    scoring_identity: str | None = None,
    objective: np.ndarray | None = None,
    numerical_policy: NumericalPolicy | None = None,
    code: CodeIdentity | None = None,
    settings_identity: Mapping[str, Any] | None = None,
    objective_digest: str | None = None,
    prepared_digests: Mapping[int, Mapping[str, Any]] | None = None,
) -> Derivation:
    """Identity of precisely the normalized batch data, masks, branches and sources.

    Bind positions, calls, retention and ALT probabilities directly, omitting
    support and the cached panel digest. L1 omits unused horizon controls.
    Uncorrected arrays need only upstream identity and sample/site ranges.
    For weighted read sharing, also bind the actual batch scores.
    """
    return join_identities(
        task,
        scoring,
        evidence_identity=evidence_identity,
        scoring_identity=scoring_identity,
        objective=objective,
        numerical_policy=numerical_policy,
        code=code,
        settings_identity=settings_identity,
        objective_digest=objective_digest,
        prepared_digests=prepared_digests,
    )[0]


def join_identities(
    task: JoinTask,
    scoring: np.ndarray | None = None,
    *,
    evidence_identity: str,
    scoring_identity: str | None = None,
    objective: np.ndarray | None = None,
    numerical_policy: NumericalPolicy | None = None,
    code: CodeIdentity | None = None,
    settings_identity: Mapping[str, Any] | None = None,
    objective_digest: str | None = None,
    prepared_digests: Mapping[int, Mapping[str, Any]] | None = None,
) -> tuple[Derivation, str | None]:
    """(the join derivation, the batch's probability-free identity or None), from one pass over the batch (the
    scored slice is hashed once).

    The probability-free identity binds everything the join derivation binds except the stored ALT probabilities
    of the prepared panels, in whose place it binds their graded calls (prepared.scoring_alleles). Two batches
    with equal probability-free identities differ at most in those probabilities at fixed grades: the only other
    thing a join reads of them is its nearest-row answers (join_replay, hierarchy.batch.probability_replay_agrees).
    The graded calls are hashed per prepared panel at its own reading level, while a materialised component is
    graded at its first panel's level (contracts.panels), so a batch whose panels do not share one reading level
    has no probability-free identity (None) and is never replayed.
    """
    local, first, stop = normalise_join_task(task)
    settings = identity_value(local.settings) if settings_identity is None else dict(settings_identity)
    if local.settings.level_one:
        settings["recombination_tolerance"] = None
    prepared_full, prepared_graded = _prepared_join_identity(
        local.prepared,
        source_blocks=[int(p.block) for p in task.prepared] if prepared_digests is not None else None,
        field_digests=prepared_digests,
    )
    parameters: dict[str, Any] = dict(
        settings=settings,
        prepared=prepared_full,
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
            bound_scoring = local_scoring_identity(
                scoring_identity,
                objective,
                sc_arr,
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
    code_identity = code_dependency_identity(JOIN_CODE_ROOTS) if code is None else code
    policy = numerical_policy or NumericalPolicy.current()
    derivation = Derivation(
        code_identity, parameters, policy, dict(upstream), tie_reverse=local.settings.reverse, schema=SCHEMA
    )
    if len({None if p.reading_level is None else float(p.reading_level) for p in task.prepared}) != 1:
        return derivation, None
    graded = Derivation(
        code_identity,
        dict(parameters, prepared=prepared_graded, probability_free=True),
        policy,
        dict(upstream),
        tie_reverse=local.settings.reverse,
        schema=SCHEMA,
    )
    return derivation, graded.identity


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
    "join_identities",
    "load_join",
    "local_scoring_identity",
    "normalise_join_task",
    "objective_sites_mask",
    "save_join",
]
