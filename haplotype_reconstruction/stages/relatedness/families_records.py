"""Bind and publish the separate relatedness/families record.

The derivation excludes output selection. It includes the science/task closure,
evidence adapter, codecs, explicit numerical policy and bound sample/contig orders.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ...contracts.payload import from_payload, to_payload
from ...contracts.relatedness import RelatednessFamilies
from ...core.errors import InputError
from ...science.relatedness.parameters import FamilyParameters, RateParameters
from ...store.container import CheckpointFile, RecordInfo
from ...store.protocol import NumericalPolicy
from ...store.store import CheckpointStore
from ..framework import load_product, publish_product
from ..record_support import (
    DataclassAdapter,
    RecordReader,
    dataclass_reader,
    manifest_policy_and_ties,
    result_reader_if_present,
    stage_derivation,
)
from .evidence_pass import EvidenceInput, bound_upstream, upstream_identities

__all__ = ["KEY", "SCHEMA", "CODE_ROOTS", "Adapter", "identity", "write", "load", "Reader", "expected", "result_reader"]
KEY = "relatedness/families"
SCHEMA = 3
CODE_ROOTS = (
    "stages.relatedness.families_task",
    "science.relatedness.rate",
    "stages.relatedness.families_records",
    "stages.evidence.records",
    "contracts.payload",
    "store.codec",
)


@dataclass(frozen=True)
class Adapter(DataclassAdapter[RelatednessFamilies]):
    """Versioned plain-payload adapter; decoded arrays are read-only."""

    record_type: type[RelatednessFamilies] = RelatednessFamilies
    schema: int = SCHEMA


_ADAPTER = Adapter()
_DEFAULT_RATE = RateParameters()


def identity(
    inputs: tuple[EvidenceInput, ...],
    sample_ids: tuple[str, ...],
    parameters: FamilyParameters,
    observation_identity: str,
    rate: RateParameters = _DEFAULT_RATE,
    *,
    numerical_policy: NumericalPolicy | None = None,
    reverse: bool = False,
) -> str:
    """The deterministic scientific derivation; contigs retain their supplied order. ``observation_identity``: the
    run's observation product (its outlier rate prices the family sites' discordant genotypes)."""
    return _bound_identity(
        tuple(item.contig for item in inputs),
        sample_ids,
        parameters,
        rate,
        dict(upstream_identities(inputs), observation=observation_identity),
        numerical_policy=numerical_policy,
        reverse=reverse,
    )


def _bound_identity(
    contigs: tuple[str, ...],
    sample_ids: tuple[str, ...],
    parameters: FamilyParameters,
    rate: RateParameters,
    upstream: Mapping[str, str],
    *,
    numerical_policy: NumericalPolicy | None = None,
    reverse: bool = False,
) -> str:
    return stage_derivation(
        CODE_ROOTS,
        dict(families=parameters, rate=rate, sample_ids=sample_ids, contigs=contigs),
        upstream,
        policy=numerical_policy,
        reverse=reverse,
        schema=SCHEMA,
    ).identity


def write(file: CheckpointFile, product: RelatednessFamilies, derivation: str) -> RecordInfo:
    return publish_product(file, KEY, derivation, product, _ADAPTER)


def load(file: CheckpointFile, derivation: str) -> RelatednessFamilies | None:
    return load_product(file, KEY, derivation, _ADAPTER)


def Reader(identity: str, key: str = KEY) -> RecordReader[RelatednessFamilies]:
    """Structural Results.ProductReader; expected identity is rebuilt from bound inputs."""
    return dataclass_reader(RelatednessFamilies, identity, key, schema=SCHEMA)


def expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    upstream: Mapping[str, str] | None = None,
) -> RecordReader[RelatednessFamilies]:
    """Rebuild this run record's derivation without opening original evidence or map files."""
    if product != "families" or contig is not None:
        raise InputError("invalid relatedness reader request")
    contigs = tuple(manifest["contigs"])
    upstream = bound_upstream(store, manifest) if upstream is None else upstream
    parameters = FamilyParameters(**manifest["parameters"]["relatedness"])
    # The rate estimator's constants are not configurable (rl20): a run-level request rebuilds them as defaults.
    rate = from_payload(RateParameters, manifest["parameters"].get("rate", to_payload(RateParameters())))
    policy, ties = manifest_policy_and_ties(manifest)
    return Reader(
        _bound_identity(
            contigs,
            tuple(manifest["sample_ids"]),
            parameters,
            rate,
            upstream,
            reverse=ties.reverse,
            numerical_policy=policy,
        )
    )


def result_reader(store, manifest, *, product, contig=None):
    """Request the expected publication when its commit record exists."""
    return result_reader_if_present(
        store.run, KEY, lambda: expected(store, manifest, product=product, contig=contig)
    )
