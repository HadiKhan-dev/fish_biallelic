"""Publish recombination by derivation identity before consulting completion (RC07).

The binding survives a failed computation and an ordinary checkpoint copy.
A fresh root containing only upstream products has no recombination binding and
may choose its own downstream parameters. Arrays use the shared plain codec.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.payload import from_payload, to_payload
from ...contracts.pedigree import ParentEdges
from ...contracts.recombination import Recombination
from ...contracts.roles import require_schema
from ...core.digest import json_digest
from ...core.errors import InputError, InvariantError
from ...science.recombination.parameters import RecombinationParameters
from ...store.container import CheckpointFile
from ...store.identity import CodeIdentity
from ...store.protocol import Derivation, NumericalPolicy, publish, publish_many, resume
from ...store.store import CheckpointStore
from ..record_support import (
    DataclassAdapter,
    RecordReader,
    dataclass_reader,
    manifest_policy_and_ties,
    record_progress,
    stage_derivation,
    validated_contig,
)

KEY = "recombination"
BINDING_KEY = "identity/recombination"
CONFIGURATION_KEY = "configuration/recombination"
ANALYSIS_KEYS = (KEY, BINDING_KEY, CONFIGURATION_KEY, "complete/" + KEY)
CODE_ROOTS = ("haplotype_reconstruction.stages.recombination.tasks",)


@dataclass(frozen=True)
class RecombinationAdapter(DataclassAdapter[Recombination]):
    """Store schema 2 as named plain fields, preserving every scientific dtype and axis."""

    record_type: type[Recombination] = Recombination
    schema: int = 2


def derivation(
    contig: str,
    sample_ids: tuple[str, ...],
    phase_identity: str,
    edges: ParentEdges,
    parameters: RecombinationParameters,
    genetic_map: ChromosomeGeneticMap,
    *,
    reverse: bool = False,
    code: CodeIdentity | None = None,
    policy: NumericalPolicy | None = None,
) -> Derivation:
    """Bind the actual phase, pedigree, map, parameters, code closure and convention."""
    if not phase_identity or contig != genetic_map.contig or sample_ids != edges.sample_ids:
        raise InvariantError("recombination upstream identity, sample order or contig is inconsistent")
    return _bound_derivation(
        contig,
        sample_ids,
        parameters,
        dict(phase=phase_identity, pedigree=edges.identity, genetic_map=json_digest(genetic_map.identity())),
        reverse=reverse,
        code=code,
        policy=policy,
    )


def _bound_derivation(
    contig: str,
    sample_ids: tuple[str, ...],
    parameters: RecombinationParameters,
    inputs: Mapping[str, str],
    *,
    reverse: bool,
    code: CodeIdentity | None = None,
    policy: NumericalPolicy | None = None,
) -> Derivation:
    """One recipe over independently checked phase, pedigree and map identities."""
    return stage_derivation(
        CODE_ROOTS,
        dict(contig=contig, sample_ids=sample_ids, recombination=parameters),
        inputs,
        policy=policy,
        reverse=reverse,
        code=code,
    )


def bind(file: CheckpointFile, expected: Derivation) -> str:
    """Atomically bind derivation and parameter configuration before reading completion; conflicts refuse."""
    identity = expected.identity
    configuration = configuration_identity(
        expected.parameters["contig"], tuple(expected.parameters["sample_ids"]), expected.inputs
    )
    # Check BINDING_KEY before publishing either key; a single flock+sync prevents torn binding/configuration state.
    publish_many(
        file,
        (
            (BINDING_KEY, identity, dict(schema=1, stage=KEY, derivation=identity)),
            (
                CONFIGURATION_KEY,
                configuration,
                dict(schema=1, parameters=to_payload(expected.parameters["recombination"])),
            ),
        ),
    )
    return identity


def configuration_identity(contig: str, sample_ids: tuple[str, ...], inputs: Mapping[str, str]) -> str:
    """Name the upstream context of one immutable downstream parameter choice."""
    return json_digest(dict(schema=1, stage=KEY, contig=contig, sample_ids=sample_ids, inputs=dict(inputs)))


def bound_parameters(file: CheckpointFile, expected_configuration: str) -> RecombinationParameters:
    """Read parameters by independent upstream identity, never by the product envelope."""
    saved = resume(file, CONFIGURATION_KEY, expected_configuration)
    if saved is None:
        raise InvariantError("recombination parameter binding is incomplete; supply the requested parameters")
    require_schema(saved.payload, 1)
    return from_payload(RecombinationParameters, saved.payload["parameters"])


def load(file: CheckpointFile, expected: Derivation, *, bound: bool = False) -> Recombination | None:
    """Validate the persistent binding and then resume the complete scientific record."""
    identity = expected.identity if bound else bind(file, expected)
    record = resume(file, KEY, identity)
    return None if record is None else RecombinationAdapter().decode(record.payload)


def write(file: CheckpointFile, expected: Derivation, product: Recombination, *, bound: bool = False) -> None:
    """Publish the complete record through the same immutable binding."""
    from ...contracts.roles import freeze_record_arrays

    freeze_record_arrays(product)
    identity = expected.identity if bound else bind(file, expected)
    publish(file, KEY, identity, RecombinationAdapter().encode(product))


def Reader(
    identity: str, key: str = KEY, schema: int = 2, items: tuple[str, ...] | None = None
) -> RecordReader[Recombination]:
    """Concrete Results request with its expected identity rebuilt from manifest and checked phase."""
    return dataclass_reader(Recombination, identity, key, schema=schema, items=items)


def expected_with_inputs(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    parameters: RecombinationParameters | None = None,
) -> tuple[Derivation, dict[str, Any]]:
    """Rebuild identity from checked upstreams and return already-verified phase identity and ``ParentEdges``."""
    from ...store.protocol import read_items
    from ..phase import records as phase_records
    from ..relatedness.working_map import map_identity

    if product != "recombination":
        raise InputError("recombination reader requires a bound contig")
    contig = validated_contig(manifest, contig, "recombination")
    file = store.contig(contig)
    if not (file.has(phase_records.KEY) or file.has(phase_records.BINDING_KEY)):
        raise InvariantError("recombination requires a complete phase publication")
    phase, phase_bound = phase_records.expected_with_inputs(store, manifest, product="phase", contig=contig)
    checked = read_items(file, phase_records.KEY, phase.identity, ("schema", "edges_identity"))
    if checked is None:
        raise InvariantError("recombination phase publication is incomplete")
    edges_identity = checked.payload["edges_identity"]
    inputs = dict(
        phase=phase.identity,
        pedigree=edges_identity,
        genetic_map=map_identity(store, manifest, contig),
    )
    if parameters is None:
        parameters = bound_parameters(file, configuration_identity(contig, tuple(manifest["sample_ids"]), inputs))
    policy, ties = manifest_policy_and_ties(manifest)
    derived = _bound_derivation(
        contig,
        tuple(manifest["sample_ids"]),
        parameters,
        inputs,
        reverse=ties.reverse,
        policy=policy,
    )
    bound: dict[str, Any] = dict(phase_identity=phase.identity)
    cached_edges = phase_bound.get("edges")
    if cached_edges is not None and cached_edges.identity == edges_identity:
        bound["edges"] = cached_edges
        bound["pedigree_identity"] = phase_bound.get("pedigree_identity")
    return derived, bound


def expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    parameters: RecombinationParameters | None = None,
) -> Derivation:
    """Rebuild identity from checked upstreams and the immutable RC parameter choice.

    Alias preflight passes its explicit requested parameters. Ordinary Results
    reads the stage-owned binding, allowing an independent upstream-only root to
    choose RC settings without changing its original initialization manifest.
    """
    return expected_with_inputs(store, manifest, product=product, contig=contig, parameters=parameters)[0]


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    parameters: RecombinationParameters | None = None,
) -> RecordReader[Recombination] | None:
    """Request the same expected derivation used by the production publisher."""
    if contig is None or not (store.contig(contig).has(KEY) or store.contig(contig).has(BINDING_KEY)):
        return None
    request = expected(store, manifest, product=product, contig=contig, parameters=parameters)
    return Reader(request.identity)


def progress(file: CheckpointFile) -> dict[str, Any]:
    """Return committed product status from container metadata without decoding arrays."""
    return record_progress(file, KEY)
