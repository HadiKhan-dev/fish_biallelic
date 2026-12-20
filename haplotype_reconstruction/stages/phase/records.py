"""Convert a neutral phase seam payload into frozen scientific inputs.

Owns representation conversion and the ParentEdges identity, not model choices.
The canonical shared map evaluates recorded knots at painting bin centres and observation sites;
the shared Haldane formula belongs in science.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from ...contracts.evidence import ContigEvidence
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import slice_likelihoods
from ...contracts.observations import slice_observed
from ...contracts.painting import Painting
from ...contracts.pedigree import ParentEdges
from ...contracts.phase import (
    PhaseBins,
    PhaseComponentInputs,
    PhasedSamples,
    PhaseInputIdentities,
    PhaseMap,
    PhaseObservations,
    PhasePainting,
    PhaseRefit,
    PhaseStates,
    PhaseSummary,
    PhaseTransitions,
)
from ...contracts.refit import FounderRefit
from ...science.phase.parameters import PhaseParameters
from ...store.container import CheckpointFile
from ...store.identity import CodeIdentity
from ...store.protocol import Derivation, NumericalPolicy
from ...store.store import CheckpointStore
from ..record_support import (
    DataclassAdapter,
    manifest_policy_and_ties,
    record_progress,
    require_header,
    stage_derivation,
    validated_contig,
)
from .boundaries import chromosome_prior_counts, validate_parent_edges, validate_sample_order

__all__ = ["canonical_component_inputs"]


def validate_canonical_inputs(
    evidence: ContigEvidence,
    painting: Painting,
    refit: FounderRefit,
    edges: ParentEdges,
    genetic_map: ChromosomeGeneticMap,
    identities: PhaseInputIdentities,
) -> None:
    """Validate independently supplied axes and identities before any resume or compute."""
    from dataclasses import fields

    from ...core.digest import json_digest
    from ...core.errors import InvariantError

    sample_ids = tuple(evidence.sample_ids)
    validate_sample_order(sample_ids, painting=painting.sample_ids, refit=refit.sample_ids, pedigree=edges.sample_ids)
    validate_parent_edges(edges)
    if painting.contig != evidence.contig or refit.contig != evidence.contig or genetic_map.contig != evidence.contig:
        raise InvariantError("phase upstream records refer to different contigs")
    if len(painting.components) != len(refit.components):
        raise InvariantError("phase painting/refit component counts differ")
    if any(not getattr(identities, f.name) for f in fields(identities)):
        raise InvariantError("phase requires every upstream derivation identity")
    if identities.pedigree != edges.identity or identities.genetic_map != json_digest(genetic_map.identity()):
        raise InvariantError("phase pedigree/map identity differs from its canonical input")
    n, length = len(sample_ids), len(evidence.positions)
    if evidence.likelihoods.shape != (n, length, 3) or evidence.observed.shape != (n, length):
        raise InvariantError("phase evidence arrays disagree with the sample/site axes")
    for painted, fitted in zip(painting.components, refit.components, strict=True):
        if (
            painted.panel is None
            or fitted.panel is None
            or not np.array_equal(painted.panel.positions, fitted.panel.positions)
        ):
            raise InvariantError("phase painting/refit component positions or order differ")
        if painted.panel.inference.shape != fitted.panel.inference.shape:
            raise InvariantError("phase painting/refit component row identities differ")


def canonical_component_inputs(
    evidence: ContigEvidence,
    painting: Painting,
    refit: FounderRefit,
    edges: ParentEdges,
    genetic_map: ChromosomeGeneticMap,
    parameters: PhaseParameters,
    *,
    component: int,
    identities: PhaseInputIdentities,
    cohort=None,
    validated: bool = False,
    prior_counts: tuple[int, int] | None = None,
) -> PhaseComponentInputs:
    """Project identity-checked canonical records onto one component, borrowing arrays.

    Read each record's independent sample axis. Painting/refit must retain their component
    panels (the canonical derived views), with identical row and site identities.
    Prior counts include every refit component, even ones without painting bins.
    """
    from ...core.errors import InvariantError
    from ...science.shared.cohort import CohortColumns, painting_cohort

    if not validated:
        validate_canonical_inputs(evidence, painting, refit, edges, genetic_map, identities)
    sample_ids = tuple(evidence.sample_ids)
    painted = painting.components[component]
    panel = refit.components[component].panel
    if panel is None:
        raise InvariantError("phase refit component has no reconstructed panel")
    source = panel.positions
    if not len(source):
        raise InvariantError("phase component panel must have at least one site")
    left = int(np.searchsorted(evidence.positions, source[0], side="left"))
    right = int(np.searchsorted(evidence.positions, source[-1], side="right"))
    states, bins = painted.states, painted.bins
    columns = np.arange(left, right, dtype=np.int64)
    if cohort is None:
        cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
    observations = PhaseObservations(
        sample_ids,
        evidence.positions[left:right],
        columns,
        slice_likelihoods(evidence.likelihoods, left, right),
        slice_observed(evidence.observed, left, right),
        evidence.founder_excluded,
        CohortColumns(cohort, columns),
        evidence.founder_weights,
    )
    phase_painting = PhasePainting(
        PhaseStates(
            states.positions, states.named_alleles, states.classes, states.background_frequency, states.n_states
        ),
        PhaseBins(bins.starts, bins.stops, bins.centers, bins.edges),
        PhaseTransitions(
            painted.transitions.reset,
            painted.transitions.destination,
            painted.transitions.site_correlation,
            painted.transitions.switch_rate,
        ),
        painted.local_keys,
        painted.eligible,
        painted.labels,
        painted.classes,
        painted.status,
        painted.member_ids,
        painted.member_sets,
        None,  # painting's cache used the held-out reference law
        painting.robustness_epsilon,
        painting.parameters.emission_log_floor,
        np.asarray(bins.window_index, dtype=np.int64),
        allele_misread=painting.allele_misread,
        sample_ids=sample_ids,
        panel_inference=painted.panel.inference,
        paths=painted.paths,
        pair_states=painted.pair_states,
        pair_masses=painted.pair_masses,
    )
    priors = chromosome_prior_counts([c.inference for c in refit.components]) if prior_counts is None else prior_counts
    fitted = PhaseRefit(source, panel.inference, *priors)
    phase_map = PhaseMap(
        np.asarray(genetic_map.interval_morgans(bins.centers[:-1], bins.centers[1:]), dtype=np.float64),
        tuple(parameters.protected_for(evidence.contig)),
        bin_cum_morgans=np.ascontiguousarray(genetic_map.cumulative_morgans(bins.centers), dtype=np.float64),
        site_cum_morgans=np.ascontiguousarray(
            genetic_map.cumulative_morgans(observations.positions), dtype=np.float64
        ),
    )
    return PhaseComponentInputs(
        evidence.contig,
        component,
        observations,
        phase_painting,
        fitted,
        edges,
        phase_map,
        identities=identities,
    )


@dataclass(frozen=True)
class PhasedSamplesAdapter(DataclassAdapter[PhasedSamples]):
    """Encode the complete schema-1 contig record with the shared frozen-record codec."""

    record_type: type[PhasedSamples] = PhasedSamples
    schema: int = 1


KEY = "phase"
BINDING_KEY = "identity/phase"
ANALYSIS_KEYS = (KEY, BINDING_KEY, "complete/" + KEY)
CODE_ROOTS = ("haplotype_reconstruction.stages.phase.tasks",)


def derivation(
    contig: str,
    sample_ids: tuple[str, ...],
    identities: PhaseInputIdentities,
    parameters: PhaseParameters,
    *,
    reverse: bool = False,
    code: CodeIdentity | None = None,
    policy: NumericalPolicy | None = None,
    included_contigs: tuple[str, ...] = (),
    included_contigs_digest: str | None = None,
) -> Derivation:
    """Bind both solves and release to canonical upstream identities; buffer routes are excluded."""
    from dataclasses import asdict

    from ...core.digest import json_digest
    from ...core.errors import InvariantError

    if any(not value for value in asdict(identities).values()):
        raise InvariantError("phase requires every upstream derivation identity")
    digest = (
        included_contigs_digest
        if included_contigs_digest is not None
        else (json_digest(dict(included_contigs=tuple(included_contigs))) if included_contigs else None)
    )
    return stage_derivation(
        CODE_ROOTS,
        dict(
            contig=contig,
            sample_ids=tuple(sample_ids),
            phase=parameters,
            **(dict(included_contigs_digest=digest) if digest else {}),
        ),
        asdict(identities),
        policy=policy,
        reverse=reverse,
        code=code,
    )


def bind(file: CheckpointFile, expected: Derivation) -> str:
    """Persist the phase binding before consulting completion or doing scientific work."""
    from ...store.protocol import publish

    publish(file, BINDING_KEY, expected.identity, dict(schema=1, stage=KEY, derivation=expected.identity))
    return expected.identity


def load(file: CheckpointFile, expected: Derivation) -> PhasedSamples | None:
    """Resume only a complete record with the expected externally derived identity."""
    from ...store.protocol import resume

    saved = resume(file, KEY, bind(file, expected))
    return None if saved is None else PhasedSamplesAdapter().decode(saved.payload)


def write(file: CheckpointFile, expected: Derivation, product: PhasedSamples) -> None:
    """Publish a complete contig product with its immutable derivation binding."""
    from ...contracts.roles import freeze_record_arrays
    from ...store.protocol import publish

    freeze_record_arrays(product)
    publish(file, KEY, bind(file, expected), PhasedSamplesAdapter().encode(product))


@dataclass(frozen=True)
class Reader:
    """Identity checked schema-1 product or diagnostics projection for Results."""

    identity: str
    product: str = "phase"
    elapsed_seconds: float | None = None
    key: str = KEY
    schema: int = 1

    @property
    def items(self) -> tuple[str, ...]:
        from dataclasses import fields

        from ...contracts.phase import PhasedSamples

        return (
            ("schema", "contig", "sample_ids", "positions", "bin_edge_offsets", "diagnostics")
            if self.product == "phase_summary"
            else tuple(f.name for f in fields(PhasedSamples))
        )

    def decode(self, payload: Mapping[str, Any]) -> PhasedSamples | PhaseSummary:
        from ...contracts.payload import from_payload
        from ...contracts.phase import PhaseDiagnostics
        from ...contracts.roles import require_schema

        require_schema(payload, self.schema)
        if self.product == "phase_summary":
            from ...contracts.phase import PhaseSummary

            d = from_payload(PhaseDiagnostics, payload["diagnostics"])
            return PhaseSummary(
                payload["contig"],
                len(payload["sample_ids"]),
                len(payload["positions"]),
                len(payload["bin_edge_offsets"]) - 1,
                int(sum(d.history_steps)),
                d.converged,
                float(sum(o[-1] for o in d.objective if o)),
                int(sum(d.junction_candidates)),
                d.withheld_joins,
                d.tie_breaks,
                d.called_alleles,
                d.phased_heterozygotes,
                d.unphased_heterozygotes,
                d.phase_sets,
                self.elapsed_seconds,
            )
        return PhasedSamplesAdapter().decode(payload)


_EDGES_CACHE_MAX = 16
_EDGES_CACHE: OrderedDict[tuple[str, int, int, str, str], ParentEdges] = OrderedDict()
_EDGES_CACHE_LOCK = threading.Lock()


def _load_cached_edges(run_file: CheckpointFile, key: str, identity: str, schema: int) -> ParentEdges:
    """Decode verified ``ParentEdges`` from ``run_file``, cached by physical commit token + derivation identity."""
    from ...contracts.payload import from_payload
    from ...contracts.roles import freeze_record_arrays
    from ...core.errors import InvariantError
    from ..inputs.protocol import _record_token_key

    token = _record_token_key(run_file, key)
    cache_key = None if token is None else (*token, identity)
    if cache_key is not None:
        with _EDGES_CACHE_LOCK:
            cached = _EDGES_CACHE.get(cache_key)
            if cached is not None:
                _EDGES_CACHE.move_to_end(cache_key)
                return cached
    pedigree_header = require_header(run_file, key, identity, ("edges",), schemas=schema, context="phase")
    if "edges" not in pedigree_header:
        raise InvariantError("phase pedigree publication is incomplete")
    edges = from_payload(ParentEdges, pedigree_header["edges"])
    if not isinstance(edges, ParentEdges):
        raise InvariantError("phase upstream reader did not return the parent-edges contract")
    if cache_key is not None and _record_token_key(run_file, key) == token:
        freeze_record_arrays(edges)
        with _EDGES_CACHE_LOCK:
            _EDGES_CACHE[cache_key] = edges
            _EDGES_CACHE.move_to_end(cache_key)
            if len(_EDGES_CACHE) > _EDGES_CACHE_MAX:
                _EDGES_CACHE.popitem(last=False)
    return edges


def expected_with_inputs(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
) -> tuple[Derivation, dict[str, Any]]:
    """Derive phase identity from checked upstreams and return the verified requests and decoded ``ParentEdges``."""
    from ...contracts.payload import from_payload
    from ...core.errors import InputError, InvariantError
    from ...store.protocol import read_items
    from ..evidence import records as evidence_records
    from ..inputs.protocol import analysis_contigs, analysis_namespace
    from ..painting import records as painting_records
    from ..pedigree import records as pedigree_records
    from ..refit import records as refit_records
    from ..relatedness.working_map import map_identity

    if product not in ("phase", "phase_summary"):
        raise InputError("phase reader requires a declared product and bound contig")
    contig = validated_contig(manifest, contig, "phase")
    file = store.contig(contig)
    requests = (
        evidence_records.result_reader(store, manifest, product="evidence", contig=contig),
        painting_records.result_reader(
            store, manifest, product="painting", contig=contig, panels=False, emissions=False
        ),
        refit_records.result_reader(store, manifest, product="refit", contig=contig, panels=False),
    )
    evidence_request, painting_request, refit_request = requests
    if evidence_request is None or painting_request is None or refit_request is None:
        raise InvariantError("phase upstream publication is absent")
    for request in (evidence_request, painting_request, refit_request):
        if read_items(file, request.key, request.identity, ("schema",)) is None:
            raise InvariantError("phase upstream publication is incomplete")
    pedigree_request = pedigree_records.result_reader(store, manifest, product="pedigree")
    if pedigree_request is None:
        raise InvariantError("phase pedigree publication is absent")
    # Only the edges enter phase's identity: decode that one field of the identity-checked pedigree publication
    # (its header identity is checked before any payload is decompressed) and derive the edge-content identity
    # from the decoded edges themselves, never from an envelope.
    edges = _load_cached_edges(store.run, pedigree_request.key, pedigree_request.identity, pedigree_request.schema)
    identities = PhaseInputIdentities(
        evidence_request.identity,
        painting_request.identity,
        refit_request.identity,
        edges.identity,
        map_identity(store, manifest, contig),
    )
    parameters = from_payload(PhaseParameters, manifest["parameters"]["family_phase"])
    selection = analysis_contigs(manifest)
    ns = analysis_namespace(manifest, selection) if selection.excluded else None
    policy, ties = manifest_policy_and_ties(manifest)
    derived = derivation(
        contig,
        tuple(manifest["sample_ids"]),
        identities,
        parameters,
        reverse=ties.reverse,
        policy=policy,
        included_contigs_digest=ns,
    )
    bound = dict(
        evidence=evidence_request,
        painting=painting_request,
        refit=refit_request,
        pedigree_identity=pedigree_request.identity,
        edges=edges,
    )
    return derived, bound


def expected(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
) -> Derivation:
    """Derive phase identity from checked upstream products, never the phase envelope itself."""
    return expected_with_inputs(store, manifest, product=product, contig=contig)[0]


def result_reader(
    store: CheckpointStore,
    manifest: Mapping[str, Any],
    *,
    product: str,
    contig: str | None = None,
    elapsed_seconds: float | None = None,
) -> Reader | None:
    """Read the publication using the same expected phase derivation as its writer."""
    if contig is None or not (store.contig(contig).has(KEY) or store.contig(contig).has(BINDING_KEY)):
        return None
    request = expected(store, manifest, product=product, contig=contig)
    return Reader(request.identity, product, elapsed_seconds)


def progress(file: CheckpointFile) -> dict[str, Any]:
    """Return committed product status from container metadata without decoding arrays."""
    return record_progress(file, KEY, stage="family_phase")


# The solved unit's payload version: 3 deduplicates read-only model arrays (E, par, transition logs) shared across
# the default and mirror solves so large E tensors are serialized once and re-aliased on decode (A35-05); 4 adds
# precomputed ``bstay = log1p(-beta)`` to the shared transition logs (A28-16).
SOLVED_SCHEMA = 4

# Arrays shared identically across default and mirror LabelModels in a solve unit.
_SHARED_MODEL_FIELDS = (
    "E",
    "par",
    "lstay",
    "lmove",
    "ldest",
    "mstay",
    "mmove",
    "ain",
    "astay",
    "bout",
    "bstay",
)

# Persist every numerical/model field, including cached pedigree orders and
# transition logs. Only execution callbacks and thread-local scratch are rebuilt.
_MODEL_FIELDS = (
    "E",
    "N",
    "S",
    "B",
    "par",
    "lstay",
    "lmove",
    "ldest",
    "mstay",
    "mmove",
    "ain",
    "astay",
    "bout",
    "bstay",
    "init_copy",
    "init_bottom",
    "child_tracks",
    "reverse",
    "order",
    "rank",
    "desc",
    "release_desc",
    "affected",
    "mark",
    "X",
    "V",
    "history",
    "settled",
    "pairing_odds",
    "pairing_moves",
    "pairings",
    "reads",
    "_sweep_waves",
    "_initial_waves",
)
_MODEL_EXECUTION_FIELDS = {"config", "map_work", "_scratch"}


def _same_array(first: Any, other: Any) -> bool:
    if first is other:
        return True
    return (
        isinstance(first, np.ndarray)
        and isinstance(other, np.ndarray)
        and first.dtype == other.dtype
        and first.shape == other.shape
        and bool(np.array_equal(first, other))
    )


def encode_unit(unit: tuple, value: Any) -> dict[str, Any]:
    """Encode exact unit state as plain values and arrays, without model instances."""
    from dataclasses import replace

    from ...contracts.payload import to_payload
    from ...core.errors import InvariantError

    kind = unit_kind(unit)
    if kind == "solve":
        models, parents = value
        for model in models:
            if set(vars(model)) != set(_MODEL_FIELDS) | _MODEL_EXECUTION_FIELDS:
                raise InvariantError("phase solved-model codec does not cover every model field")
        shared: dict[str, Any] = {}
        if len(models) > 1:
            first = models[0]
            for name in _SHARED_MODEL_FIELDS:
                base = getattr(first, name)
                if all(_same_array(base, getattr(other, name)) for other in models[1:]):
                    shared[name] = base
        encoded = []
        for model in models:
            state = {name: getattr(model, name) for name in _MODEL_FIELDS if name not in shared}
            # Lists of pairing triples may contain NumPy scalar indices.
            state["pairings"] = [[int(p), int(b), float(g)] for p, b, g in model.pairings]
            state["pairing_moves"] = [[int(p), int(b), float(g)] for p, b, g in model.pairing_moves]
            encoded.append(dict(state=state, parameters=to_payload(model.config)))
        return dict(schema=SOLVED_SCHEMA, shared=shared, models=encoded, parents=parents)
    if kind == "release":
        return dict(schema=1, releases=[[to_payload(sample) for sample in solved] for solved in value])
    # The ordinary contract codec requires string mapping keys. Restore these
    # sample indices explicitly, rather than silently changing their types.
    # phase_contig never reads state.emissions on component resume; omit the redundant E tensor (A35-05).
    state = replace(value, emissions=np.empty((0, 0, 0, 0), dtype=np.float64), withheld={}, pairing={})
    payload = to_payload(state)
    payload["withheld"] = {str(k): list(v) for k, v in value.withheld.items()}
    payload["pairing"] = {str(k): list(v) for k, v in value.pairing.items()}
    return dict(schema=1, component=payload)


def decode_unit(unit: tuple, payload: Mapping[str, Any]) -> Any:
    """Restore exact arrays/dtypes; solved models get fresh execution-only scratch."""
    import threading
    from dataclasses import replace

    from ...contracts.payload import from_payload
    from ...contracts.phase import PhaseComponentState, SampleRelease
    from ...contracts.roles import require_schema
    from ...science.phase.model import LabelModel

    kind = unit_kind(unit)
    require_schema(payload, SOLVED_SCHEMA if kind == "solve" else 1)
    if kind == "solve":
        shared = payload.get("shared", {})
        models = []
        for saved in payload["models"]:
            state = saved["state"]
            if (set(state) | set(shared)) != set(_MODEL_FIELDS):
                from ...core.errors import InputError

                raise InputError("phase solved-model payload has incompatible fields")
            model = LabelModel.__new__(LabelModel)
            for name in _MODEL_FIELDS:
                setattr(model, name, shared[name] if name in shared else state[name])
            model.pairings = [tuple(row) for row in model.pairings]
            model.pairing_moves = [tuple(row) for row in model.pairing_moves]
            model.config = from_payload(PhaseParameters, saved["parameters"])
            model.map_work = None
            model._scratch = threading.local()
            models.append(model)
        return tuple(models), payload["parents"]
    if kind == "release":
        return tuple(tuple(from_payload(SampleRelease, sample) for sample in solved) for solved in payload["releases"])
    saved = payload["component"]
    state = from_payload(PhaseComponentState, saved)
    return replace(
        state,
        withheld={int(k): tuple(v) for k, v in saved["withheld"].items()},
        pairing={int(k): tuple(v) for k, v in saved["pairing"].items()},
    )


def unit_kind(unit: tuple) -> str:
    """Validate the three science unit names before constructing storage keys."""
    from ...core.errors import InvariantError

    if (
        not isinstance(unit, tuple)
        or len(unit) not in (2, 3)
        or type(unit[0]) is not int
        or unit[0] < 0
        or unit[1] not in ("solve", "release", "component")
        or (unit[1] == "release") != (len(unit) == 3)
        or (len(unit) == 3 and (type(unit[2]) is not int or unit[2] < 0))
    ):
        raise InvariantError(f"invalid phase intermediate unit {unit!r}")
    return unit[1]


_UnitValue = TypeVar("_UnitValue")


class PhaseMemo:
    """Task-owned durable units beside the contig checkpoint, independent of scratch.

    The container protocol commits each record atomically and recovers torn tails.
    Keys and publication identities bind the full externally derived phase identity,
    component, unit, batch and fixed batch size. Other identities are never loaded.
    This execution capability is deliberately not a scientific product record.
    """

    def __init__(
        self, contig: CheckpointFile, expected: Derivation, *, skip_final_component: bool = False,
    ) -> None:
        from pathlib import Path

        from ...store.codec import FAST_CLEVEL
        from .parameters import PHASE_RELEASE_BATCH

        path = Path(contig.path)
        self.identity = expected.identity
        self.file = CheckpointFile(
            path.with_name(f"{path.name}.phase.{self.identity[:16]}.partial"),
            kind="contig",
            name=contig.name,
            nthreads=contig.nthreads,
            clevel=FAST_CLEVEL,
        )
        self.batch = PHASE_RELEASE_BATCH
        self.reused = 0
        self._skip_final_component = bool(skip_final_component)

    def binding(self, unit: tuple) -> tuple[str, str]:
        """Return the owned partial key and its independently derived identity."""
        from ...core.digest import json_digest

        kind = unit_kind(unit)
        identity = json_digest(dict(phase=self.identity, unit=unit, release_batch=self.batch))
        suffix = f"/{unit[2]}" if kind == "release" else ""
        return f"phase/{self.identity}/{self.batch}/{unit[0]}/{kind}{suffix}", identity

    def lookup(self, unit: tuple) -> Any | None:
        """Load a stored unit without computing; missing units return None."""
        from ...store.protocol import resume

        key, identity = self.binding(unit)
        saved = resume(self.file, key, identity)
        if saved is not None:
            value = decode_unit(unit, saved.payload)
            self.reused += 1
            return value
        return None

    def __call__(self, unit: tuple, compute: Callable[[], _UnitValue]) -> _UnitValue:
        saved = self.lookup(unit)
        if saved is not None:
            return saved
        value = compute()
        self.save(unit, value)
        return value

    def save(self, unit: tuple, value: Any) -> None:
        """Durably publish one complete unit; a test may interrupt after this returns."""
        if self._skip_final_component and unit == (0, "component"):
            return
        from ...store.protocol import publish

        key, identity = self.binding(unit)
        publish(self.file, key, identity, encode_unit(unit, value))

    def remove(self) -> None:
        """Called by the stage only after final completion and successful full decoding."""
        from pathlib import Path

        from ...store.container import forget_index

        path = Path(self.file.path)
        path.unlink(missing_ok=True)
        path.with_name(path.name + ".lock").unlink(missing_ok=True)
        forget_index(self.file.path)
