"""Translate discovery blocks to their recorded field representation."""

from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ...contracts.discovery import (
    BLOCK_SCHEMA,
    DiscoveryBlockResult,
    DiscoveryPlan,
    UnexplainedCopyEstimate,
)
from ...contracts.payload import from_payload, to_payload
from ...contracts.roles import require_schema
from ...core.errors import InputError, InvariantError
from ...core.ties import TieCounts, TieSettings
from ...science.discovery.parameters import DiscoveryParameters
from ...store.container import CheckpointFile
from ...store.identity import code_dependency_identity
from ...store.protocol import Derivation, NumericalPolicy, read_items, resume
from ...store.store import CheckpointStore
from ..record_support import (
    DataclassAdapter,
    TieSource,
    manifest_policy_and_ties,
    require_header,
    validated_contig,
)

STAGE = "discovery"
PLAN = "discovery/plan"
BLOCK_PREFIX = "discovery/blocks/"
DIAGNOSTIC_PREFIX = "discovery/diagnostics/"


def block_key(block: int) -> str:
    """The semantic per-block record key, independent of dispatch or completion order."""
    return f"{BLOCK_PREFIX}{block}"


def diagnostic_key(block: int) -> str:
    """The corresponding diagnostic record; never used as evidence of completion."""
    return f"{DIAGNOSTIC_PREFIX}{block}"


@dataclass(frozen=True)
class BlockAdapter(DataclassAdapter[DiscoveryBlockResult]):
    """Versioned discriminated block completion, decoded into its frozen record contract."""

    record_type: type[DiscoveryBlockResult] = DiscoveryBlockResult
    schema: int = BLOCK_SCHEMA


class PlanAdapter:
    """The ordered block domain and working-map block spans, stored through its canonical contract."""

    schema = 2

    def encode(self, product: DiscoveryPlan) -> dict:
        if type(product.blocks) is not int or product.blocks < 0:
            raise InvariantError("discovery block count must be a nonnegative integer")
        if len(product.block_spans) != product.blocks:
            raise InvariantError("discovery plan block_spans length differs from block count")
        return to_payload(product)

    def decode(self, payload: Mapping[str, Any]) -> DiscoveryPlan:
        return from_payload(DiscoveryPlan, payload)


def identities(
    parameters: DiscoveryParameters,
    *,
    contig: str,
    blocks: int,
    evidence_identity: str,
    observation_identity: str,
    map_identity: str,
    numerical_policy: NumericalPolicy,
    ties: TieSettings,
) -> dict[str, str]:
    """Bind the ordered block domain and each block to independent scientific inputs.

    Cache the result per process, keyed by every derivation input, so downstream readers do not
    repeatedly traverse thousands of block identities. Shared parts are converted to plain JSON data
    once for the key; ``jsonable`` returns that data unchanged."""
    import hashlib

    from ...core.digest import canonical_json, json_digest, jsonable

    code = jsonable(
        code_dependency_identity(("science.discovery", "stages.discovery.tasks", "stages.discovery.records"))
    )
    plain = jsonable(parameters)
    policy = jsonable(numerical_policy)
    key = (
        json_digest([code, plain, policy]), contig, int(blocks), evidence_identity, observation_identity, map_identity,
        ties.reverse, ties.keep,
    )
    with _CACHE_LOCK:
        cache = _PLAN_IDENTITIES if int(blocks) == 0 else _IDENTITIES
        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
            return cached

    def text(unit: tuple[str, int]) -> str:
        """The canonical text whose digest is the unit's Derivation(...).identity."""
        return canonical_json(jsonable(Derivation(
            code,
            dict(discovery=plain, contig=contig, unit=unit),
            policy,
            {"evidence": evidence_identity, "observation": observation_identity, "genetic_map": map_identity},
            ties.reverse,
            ties.keep,
        )))

    # The units' derivations differ only in the unit: write the canonical text once around a marker unit and
    # substitute each unit's own text, pre-hashing the shared prefix once via sha256.copy() (F209).
    marker = ("\0unit\0", -1)
    head, found, tail = text(marker).partition(canonical_json(list(marker)))
    if not found or canonical_json(list(marker)) in tail:
        raise InvariantError("discovery derivation text does not hold its unit exactly once")
    prefix_hash = hashlib.sha256(head.encode())
    tail_bytes = tail.encode()

    def derive_plan() -> str:
        h = prefix_hash.copy()
        h.update(b'["plan",0]')
        h.update(tail_bytes)
        return h.hexdigest()

    def derive_block(index: int) -> str:
        h = prefix_hash.copy()
        h.update(f'["block",{index}]'.encode())
        h.update(tail_bytes)
        return h.hexdigest()

    # The plan identity binds evidence, observation, working genetic map, discovery parameters (including
    # BlockPartitionParameters), code, policy and ties — which uniquely determine block_spans and block count.
    result: Mapping[str, str] = MappingProxyType(
        {PLAN: derive_plan(), **{block_key(i): derive_block(i) for i in range(blocks)}}
    )
    with _CACHE_LOCK:
        is_plan_only = int(blocks) == 0
        cache = _PLAN_IDENTITIES if is_plan_only else _IDENTITIES
        limit = _PLAN_IDENTITIES_MAX if is_plan_only else _IDENTITIES_MAX
        cache[key] = result
        cache.move_to_end(key)
        if len(cache) > limit:
            cache.popitem(last=False)
    return result


# Discovery identities per process, keyed by everything they derive from (bounded LRU).
# Separate tiny plan-only (blocks == 0) entries so probing plan_id does not halve _IDENTITIES capacity.
_IDENTITIES_MAX = 512
_IDENTITIES: OrderedDict[tuple, Mapping[str, str]] = OrderedDict()
_PLAN_IDENTITIES_MAX = 4096
_PLAN_IDENTITIES: OrderedDict[tuple, Mapping[str, str]] = OrderedDict()
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class Reader:
    """Read a verified complete block domain without trusting its completion marker."""

    file: CheckpointFile
    identities: Mapping[str, str]
    product: str
    blocks: int
    key: str = PLAN
    schema: int = PlanAdapter.schema
    items: tuple[str, ...] = ("schema", "blocks", "block_spans")

    @property
    def identity(self) -> str:
        return self.identities[PLAN]

    def decode(self, payload: Mapping[str, Any]) -> tuple:
        if PlanAdapter().decode(payload).blocks != self.blocks:
            raise InvariantError("discovery plan block count differs from expected")
        products = []
        with self.file.batch() as reader:  # one index snapshot and handle for every block record
            for index in range(self.blocks):
                key = block_key(index)
                saved = resume(self.file, key, self.identities[key], reader=reader)
                if saved is None:
                    raise InvariantError("discovery block domain is incomplete")
                products.append(BlockAdapter().decode(saved.payload).result)
        if self.product == "stage_panels":
            return tuple(product for product in products if product is not None)
        if self.product != "tie_sources":
            return tuple(products)
        counters = []
        with self.file.batch() as reader:
            for index in range(self.blocks):
                saved = resume(self.file, diagnostic_key(index), self.identities[block_key(index)], reader=reader)
                if saved is not None:
                    require_schema(saved.payload, 1)
                    counters.append(from_payload(TieCounts, saved.payload["tie_events"]))
        return (TieSource("discovery/blocks", tuple(counters), tuple(p.search for p in products if p is not None)),)

    def copy_mass(self) -> UnexplainedCopyEstimate:
        """The contig's estimate of the unexplained copy's mass: every block's stored counts
        (DiscoveryBlockResult.unknown_copies, .copies), read without decoding the panels."""
        unknowns: list[float] = []
        copies = 0
        with self.file.batch() as reader:  # one index snapshot and handle for every block record
            for index in range(self.blocks):
                key = block_key(index)
                saved = read_items(self.file, key, self.identities[key], ("schema", "unknown_copies", "copies"),
                                   reader=reader)
                if saved is None:
                    raise InvariantError("discovery block domain is incomplete")
                require_schema(saved.payload, BlockAdapter.schema)
                unknowns.append(float(saved.payload["unknown_copies"]))
                copies += int(saved.payload["copies"])
        return UnexplainedCopyEstimate(math.fsum(unknowns), copies)


# Discovery derivations whose every block this process has checked:
# (realpath, st_dev, st_ino, plan_record_identity, plan_id).
# RecordInfo.identity is a unique 32-hex-digit per-commit physical token (store.container.RecordInfo), so keying
# on it instead of (size, mtime_ns) or RecordInfo.seq preserves hits across downstream appends while invalidating
# on container replacement, append-overwrite, and same-inode truncation+rewrite (L-27, T2-10).
_CHECKED_MAX = 4096
_CHECKED: OrderedDict[tuple[str, int, int, str, str], None] = OrderedDict()


def _checked_key(
    path: Any, plan_id: str, record_identity: str | None = None
) -> tuple[str, int, int, str, str] | None:
    if path is None or not isinstance(record_identity, str) or not record_identity:
        return None
    try:
        st = os.stat(path)
        real = os.path.realpath(os.fspath(path))
    except (OSError, TypeError):
        return None
    return (real, st.st_dev, st.st_ino, record_identity, plan_id)


def expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    stage: str | None = None,
    blocks: int | None = None,
) -> Reader | None:
    """Derive expected identities from the manifest, checked evidence publication, and working map.

    The plan identity binds evidence, observation, working map and discovery parameters (including
    ``BlockPartitionParameters``), which uniquely determine ``DiscoveryPlan.block_spans`` and the
    block count. Callers before plan publication (``stages.discovery.tasks.run``) supply ``blocks``
    computed from ``partition_blocks``; downstream readers omit ``blocks`` and read the checked plan
    count under that independently derived plan identity.
    """
    from ..evidence import records as evidence_records
    from ..observation import records as observation_records
    from ..relatedness.working_map import map_identity

    contig = validated_contig(manifest, contig, "discovery")
    if product not in ("discovery", "discovered", "stage_panels", "tie_sources", "copy_mass"):
        raise InputError(f"unsupported discovery reader product {product!r}")
    if stage not in (None, "discovery"):
        raise InputError(f"unsupported discovery stage {stage!r}")
    file = store.contig(contig)
    request = evidence_records.result_reader(store, manifest, product="evidence", contig=contig)
    if request is None:
        raise InvariantError("discovery requires published evidence")
    require_header(file, request.key, request.identity, schemas=request.schema, context="discovery")
    discovery_params = from_payload(DiscoveryParameters, manifest["parameters"]["discovery"])
    observation_id = observation_records.bound_identity(store, manifest)
    # The working map partitions blocks (H1/H2) and prices switches between HMM bins (H3).
    working_map_id = map_identity(store, manifest, contig)
    policy, ties = manifest_policy_and_ties(manifest)
    if blocks is None:
        plan_id = identities(
            discovery_params,
            contig=contig,
            blocks=0,
            evidence_identity=request.identity,
            observation_identity=observation_id,
            map_identity=working_map_id,
            numerical_policy=policy,
            ties=ties,
        )[PLAN]
        count = int(
            require_header(file, PLAN, plan_id, ("blocks",), schemas=PlanAdapter.schema, context="discovery")["blocks"]
        )
    else:
        count = int(blocks)
    expected_ids = identities(
        discovery_params,
        contig=contig,
        blocks=count,
        evidence_identity=request.identity,
        observation_identity=observation_id,
        map_identity=working_map_id,
        numerical_policy=policy,
        ties=ties,
    )
    return Reader(file, expected_ids, product, count)


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    stage: str | None = None,
) -> Reader | None:
    """Check the expected plan and every block before exposing discovery."""
    if contig is None or not store.contig(contig).has(PLAN):
        return None
    request = expected(store, manifest, product=product, contig=contig, stage=stage)
    file, count = store.contig(contig), request.blocks
    expected_identities = request.identities
    plan_info = file.info(PLAN) if hasattr(file, "info") else None
    plan_token = None if plan_info is None else getattr(plan_info, "identity", None)
    checked = _checked_key(getattr(file, "path", None), expected_identities[PLAN], plan_token)
    if checked is not None:
        with _CACHE_LOCK:
            if checked in _CHECKED:
                _CHECKED.move_to_end(checked)
                return Reader(file, expected_identities, product, count)
    # One pass over the plan and every block: each record's envelope is checked once, with its small metadata. Every
    # record is read before deciding, so a present record whose identity differs raises CheckpointMismatch even when
    # another is missing; a missing record leaves the domain incomplete. Use one index snapshot and
    # one handle (CheckpointFile.batch); per block, an index refresh and an open cost a network filesystem far more
    # than the small decode (chr3 at 0.5x: 7,533 blocks, read again by every process that checks the domain).
    with file.batch() as reader:
        plan = read_items(
            file, PLAN, expected_identities[PLAN], ("schema", "blocks", "block_spans"), reader=reader
        )
        blocks = [
            read_items(
                file,
                block_key(i),
                expected_identities[block_key(i)],
                ("schema", "block", "kind"),
                reader=reader,
                metadata_only=True,
            )
            for i in range(count)
        ]
    present = [block for block in blocks if block is not None]
    if plan is None or len(present) < count:
        return None
    if PlanAdapter().decode(plan.payload).blocks != count:
        raise InvariantError("discovery plan block count differs from expected")
    for index, block in enumerate(present):
        require_schema(block.payload, BlockAdapter.schema)
        if block.payload["block"] != index or block.payload["kind"] not in ("discovered", "uninformative"):
            raise InvariantError("discovery block completion has invalid metadata")
    if checked is not None:
        after_info = file.info(PLAN) if hasattr(file, "info") else None
        after_token = None if after_info is None else getattr(after_info, "identity", None)
        checked_after = _checked_key(getattr(file, "path", None), expected_identities[PLAN], after_token)
        if checked_after == checked:
            with _CACHE_LOCK:
                _CHECKED[checked] = None
                _CHECKED.move_to_end(checked)
                if len(_CHECKED) > _CHECKED_MAX:
                    _CHECKED.popitem(last=False)
    return Reader(file, expected_identities, product, count)


def copy_mass(store: CheckpointStore, manifest: Mapping[str, Any], contig: str) -> UnexplainedCopyEstimate:
    """The contig's estimate of the unexplained copy's mass from its checked discovery publication: the input local
    selection and the painting read (science.shared.parameters, "The unexplained stretch")."""
    request = result_reader(store, manifest, product="copy_mass", contig=contig)
    if request is None:
        raise InvariantError(f"{contig}: the unexplained copy's estimate requires the contig's published discovery")
    return request.copy_mass()


def progress(file: CheckpointFile) -> dict[str, Any]:
    """Count committed block headers without opening every block's payload metadata.

    Schema and scientific compatibility are checked by result_reader, not status.
    """
    keys = file.keys(BLOCK_PREFIX)
    return dict(published=keys, completed_blocks=len(keys), plan_published=file.has(PLAN))
