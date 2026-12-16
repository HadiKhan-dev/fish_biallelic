"""Compute and publish one identity-checked recombination contig.

Science reads only PhasedSamples, conditioned ParentEdges and the shared map.
The task owns no pipeline orchestration, hidden cache or source-data reopening.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...contracts.genetic_map import GeneticMapSet
    from ...store.store import CheckpointStore
    from ..configure import ResolvedConfiguration
    from ..inputs.protocol import ProductInputs

import numpy as np

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.payload import from_payload
from ...contracts.pedigree import ParentEdges
from ...contracts.phase import PhaseDiagnostics, PhasedSamples
from ...contracts.recombination import Recombination
from ...core.errors import InvariantError, SettingsError
from ...science.recombination.follow import map_chromosome
from ...science.recombination.parameters import RecombinationParameters
from ...store.container import CheckpointFile
from ...store.protocol import Derivation, is_complete, mark_complete
from ..context import StageRun
from ..framework import RecordKey, ResourceRequest, Task, read_matching_header
from ..inputs.products import task_inputs
from . import records

# Recombination reads only meiosis chains, bin axes, site positions/components and diagnostics from phase,
# skipping calls, frame_undetermined, coverage and phase_breaks (~10.5x less resident RAM per contig).
_PHASE_RECOMBINATION_ITEMS = (
    "schema",
    "contig",
    "sample_ids",
    "positions",
    "component_ids",
    "bin_edges",
    "bin_edge_offsets",
    "bin_centers",
    "edges_identity",
    "chain_source",
    "chain_support",
    "chain_reset",
    "diagnostics",
)


def validate_inputs(phase: PhasedSamples, edges: ParentEdges, genetic_map: ChromosomeGeneticMap) -> None:
    """Reject mismatched conditioning and axes before any completion check or calculation."""
    if phase.edges_identity != edges.identity:
        raise InvariantError(f"{phase.contig}: family phase was conditioned on a different pedigree")
    if phase.sample_ids != edges.sample_ids or phase.contig != genetic_map.contig:
        raise InvariantError("recombination sample order or map contig differs from phase")
    if phase.chain_source is None:
        raise InvariantError(f"{phase.contig}: the phase record has no meiosis chains")
    expected = (len(edges.parents), len(phase.bin_centers))
    if any(np.shape(array) != expected for array in (phase.chain_source, phase.chain_support, phase.chain_reset)):
        raise InvariantError("recombination chain axes disagree with conditioned edges and painting bins")


def execute_recombination(
    phase: PhasedSamples,
    edges: ParentEdges,
    parameters: RecombinationParameters,
    genetic_map: ChromosomeGeneticMap,
    *,
    reverse: bool = False,
) -> Recombination:
    """Compute a complete conditional map; all worker exceptions propagate."""
    validate_inputs(phase, edges, genetic_map)
    return map_chromosome(phase, edges, parameters, genetic_map, reverse=reverse)


def publish_contig(
    file: CheckpointFile,
    phase: PhasedSamples,
    edges: ParentEdges,
    parameters: RecombinationParameters,
    genetic_map: ChromosomeGeneticMap,
    expected: Derivation,
    *,
    reverse: bool = False,
    bound: bool = False,
) -> Recombination:
    """Bind before resume, then publish and mark completion only after all checks pass."""
    validate_inputs(phase, edges, genetic_map)
    actual = records.derivation(
        phase.contig,
        phase.sample_ids,
        expected.inputs["phase"],
        edges,
        parameters,
        genetic_map,
        reverse=reverse,
        code=expected.code,
        policy=expected.numerical_policy,
    )
    if actual.identity != expected.identity:
        raise InvariantError("recombination task inputs differ from its supplied derivation")
    saved = records.load(file, expected, bound=bound)
    if saved is not None:
        mark_complete(file, records.KEY, {records.KEY: expected.identity})
        return saved
    product = execute_recombination(phase, edges, parameters, genetic_map, reverse=reverse)
    records.write(file, expected, product, bound=True)
    mark_complete(file, records.KEY, {records.KEY: expected.identity})
    return product


def _load_phase_chains(
    reader: ProductInputs, file: CheckpointFile, contig: str, *, phase_identity: str | None = None
) -> PhasedSamples:
    """Selectively decode only the meiosis-chain and axis fields of PhasedSamples."""
    from ..phase import records as phase_records

    if phase_identity is None:
        request = reader.request(phase_records, "phase", contig)
        key = None if request is None else request.key
        identity = None if request is None else request.identity
        schema = None if request is None else request.schema
    else:
        key = phase_records.KEY
        identity = phase_identity
        schema = phase_records.PhasedSamplesAdapter.schema
    payload = None if (key is None or identity is None or schema is None) else read_matching_header(
        file, key, identity, _PHASE_RECOMBINATION_ITEMS, schemas=schema
    )
    if payload is None:
        raise SettingsError(f"{contig}: required publication is missing")
    return PhasedSamples(
        contig=str(payload["contig"]),
        sample_ids=tuple(payload["sample_ids"]),
        positions=payload["positions"],
        component_ids=payload["component_ids"],
        bin_edges=payload["bin_edges"],
        bin_edge_offsets=payload["bin_edge_offsets"],
        bin_centers=payload["bin_centers"],
        calls=np.zeros((0, 0, 2), dtype=np.int8),
        coverage=np.zeros((0, 2), dtype=np.int64),
        coverage_offsets=np.zeros(0, dtype=np.int64),
        edges_identity=str(payload["edges_identity"]),
        frame_undetermined=np.zeros((0, 0), dtype=np.int8),
        phase_breaks=np.zeros(0, dtype=np.int64),
        phase_break_offsets=np.zeros(0, dtype=np.int64),
        chain_source=payload.get("chain_source"),
        chain_support=payload.get("chain_support"),
        chain_reset=payload.get("chain_reset"),
        diagnostics=from_payload(PhaseDiagnostics, payload["diagnostics"]),
    )


def _load_pedigree_edges(
    reader: ProductInputs, store: CheckpointStore, *, pedigree_identity: str | None = None
) -> ParentEdges:
    """Selectively decode only ParentEdges from the checked pedigree publication."""
    from ..pedigree import records as pedigree_records

    if pedigree_identity is None:
        request = reader.request(pedigree_records, "pedigree", None)
        key = None if request is None else request.key
        identity = None if request is None else request.identity
        schema = None if request is None else request.schema
    else:
        key = pedigree_records.PRODUCT
        identity = pedigree_identity
        schema = pedigree_records.PedigreeAdapter.schema
    payload = None if (key is None or identity is None or schema is None) else read_matching_header(
        store.run, key, identity, ("edges",), schemas=schema
    )
    if payload is None or "edges" not in payload:
        raise SettingsError("None: required publication is missing")
    edges = from_payload(ParentEdges, payload["edges"])
    if not isinstance(edges, ParentEdges):
        raise InvariantError("recombination upstream reader did not return the parent-edges contract")
    return edges


def run(
    root: str, contig: str, resolved: ResolvedConfiguration, maps: GeneticMapSet
) -> str:
    """Execute recombination against checked phase and conditioned edges, binding before resume."""
    from ..relatedness.working_map import working_maps

    reader, store = task_inputs(root)
    file = store.contig(contig)
    reverse = reader.manifest["ties"]["reverse"]
    expected, bound = records.expected_with_inputs(
        store,
        reader.manifest,
        product="recombination",
        contig=contig,
        parameters=resolved.parameters.recombination,
    )
    if read_matching_header(file, records.KEY, expected.identity, schemas=records.RecombinationAdapter.schema) is not None:
        configuration = records.configuration_identity(contig, tuple(reader.manifest["sample_ids"]), expected.inputs)
        if not is_complete(file, {records.BINDING_KEY: expected.identity, records.CONFIGURATION_KEY: configuration}):
            records.bind(file, expected)
        if not file.has("complete/" + records.KEY):
            mark_complete(file, records.KEY, {records.KEY: expected.identity})
        return expected.identity

    # Verify/publish the persistent binding before decoding upstream arrays.
    records.bind(file, expected)
    phase = _load_phase_chains(reader, file, contig, phase_identity=bound.get("phase_identity"))
    edges = bound.get("edges")
    if edges is None:
        edges = _load_pedigree_edges(reader, store, pedigree_identity=bound.get("pedigree_identity"))
    publish_contig(
        file,
        phase,
        edges,
        resolved.parameters.recombination,
        working_maps(store, reader.manifest, maps).for_contig(contig),
        expected,
        reverse=reverse,
        bound=True,
    )
    return expected.identity


def task(key, context: StageRun) -> Task:
    """Declare the production single-core conditional recombination action."""
    return Task(key, run, (context.root, key.scope, context.resolved, context.maps),
                outputs=(RecordKey(key.scope, "recombination"),), resources=ResourceRequest(1, 1))
