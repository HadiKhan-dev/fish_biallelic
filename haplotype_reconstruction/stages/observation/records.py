"""Derivations and readers of the run's observation pilot (docs/methods/observation.md; ADVICE2 sections 1 and 8, with
its notes of 16 November 2026 08:45 and 09:12 on the rate):

    evidence(c) for every analysed c -> counts -> fits(c) -> observation

first the run's shared pilot block counts across every analysed contig's configured map, then per analysed contig the
strict fits of its pilot blocks (discovery's block search at the strict outlier rate: no fit tolerates the discordance
it measures), then the run's outlier rate, the one-rate maximum likelihood over every known-state cell of the strict
fits. Discovery's evidence is read at face value (no evidence scale: the held-out scale search of option (b) was
removed by the owner's decision of 16 November 2026).
Every consumer (relatedness, discovery, local selection, assembly) binds the product's identity as an upstream input
and reads its rate through ``outlier_rate_blocks``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ...contracts.contigs import AnalysisContigs
from ...contracts.payload import from_payload, to_payload
from ...contracts.roles import require_schema
from ...core.errors import InvariantError
from ...science.discovery.parameters import DiscoveryParameters
from ...science.observation.parameters import ObservationParameters
from ...store.identity import code_dependency_identity
from ...store.protocol import Derivation, NumericalPolicy, read_items, resume

OBSERVATION = "observation"
SCHEMA = 6
CODE_ROOTS = (
    "science.observation.run",
    "science.observation.estimate",
    "stages.observation.tasks",
    "stages.observation.records",
)


def key(product: str) -> str:
    """The record key of the run's pilot counts, a contig's pilot fits, or the run's observation product."""
    if product == OBSERVATION:
        return OBSERVATION
    if product == "counts":
        return "observation/counts"
    if product == "fits":
        return "observation/fits"
    raise InvariantError(f"unknown observation record: {product}")


@dataclass(frozen=True)
class Reader:
    identity: str
    key: str
    schema: int = SCHEMA
    items: tuple | None = None

    def decode(self, payload):
        require_schema(payload, self.schema)
        return dict(payload)


def parameters(manifest: Mapping[str, Any]) -> tuple[DiscoveryParameters, ObservationParameters]:
    """The discovery model the pilot fits and the pilot's own settings (not configurable)."""
    return from_payload(DiscoveryParameters, manifest["parameters"]["discovery"]), ObservationParameters()


def _identities(store, manifest) -> dict:
    """Every pilot derivation of the run: (product, contig) -> identity."""
    from ..evidence import records as evidence_records

    contigs = tuple(AnalysisContigs.from_manifest(manifest).included)
    inputs = {}
    for c in contigs:
        request = evidence_records.expected(store, manifest, product="evidence", contig=c)
        if request is None:
            raise InvariantError("the observation pilot requires every analysed contig's evidence")
        inputs[c + "/evidence"] = request.identity
        # pilot_counts partitions every analysed contig's blocks on its configured map before sharing out pilot counts.
        inputs[c + "/genetic_map"] = manifest["map_identities"][c]
    discovery, observation = parameters(manifest)
    policy = NumericalPolicy(**manifest["numerical_policy"])
    code = code_dependency_identity(CODE_ROOTS)

    def identity(which, scope=None, upstream=None):
        return Derivation(
            code,
            dict(
                product=which, contig=scope, contigs=contigs, discovery=to_payload(discovery),
                observation=to_payload(observation), schema=SCHEMA,
            ),
            policy,
            dict(inputs, **(upstream or {})),
            tie_reverse=manifest["ties"]["reverse"],
            tie_keep=tuple(manifest["ties"]["keep"]),
        ).identity

    # Shared pilot block counts bind every analysed contig's evidence and configured map once (tasks.pilot_counts);
    # each contig's fits bind those counts alongside the analysed inputs; the pooled product binds every fit.
    counts_id = identity("counts")
    out = {("counts", None): counts_id}
    for c in contigs:
        out[("fits", c)] = identity("fits", c, upstream={"counts": counts_id})
    out[(OBSERVATION, None)] = identity(OBSERVATION, upstream={f"{c}/fits": out[("fits", c)] for c in contigs})
    return out


_CACHE: dict[tuple, dict] = {}


def identities(store, manifest) -> dict:
    """_identities, cached per process (keyed by store root, namespace location, contig payload bindings and manifest)."""
    import os
    from ...core.digest import json_digest, jsonable
    from ...store.identity import pin_generation
    from ...store.protocol import bound_payload_identity

    contigs = tuple(AnalysisContigs.from_manifest(manifest).included)
    payloads = tuple(bound_payload_identity(store.contig(c)) for c in contigs)
    location = getattr(store, "location", None)
    location_key = (
        None
        if location is None
        else (
            os.path.realpath(str(location.root)),
            location.namespace,
            tuple(location.keys),
            tuple(location.prefixes),
            json_digest(jsonable(dict(location.manifest_fields))),
        )
    )
    cache_key = (
        os.path.realpath(str(store.root)),
        location_key,
        payloads,
        json_digest(jsonable(dict(manifest))),
        pin_generation(),
    )
    found = _CACHE.get(cache_key)
    if found is None:
        found = _CACHE[cache_key] = _identities(store, manifest)
    return found


def expected(store, manifest, *, product: str = OBSERVATION, contig: str | None = None):
    """The derivation and key of the run's pilot counts, a contig's pilot fits, or the observation product."""
    found = identities(store, manifest).get((product, contig))
    if found is None:
        raise InvariantError(f"no observation derivation for {product}/{contig}")
    return Reader(found, key(product))


def bound_identity(store, manifest) -> str:
    """The observation product's derivation: the upstream input every consumer binds."""
    return expected(store, manifest).identity


def load(store, manifest) -> dict:
    """The run's published observation product; raises when missing."""
    request = expected(store, manifest)
    saved = resume(store.run, request.key, request.identity)
    if saved is None:
        raise InvariantError(f"the run's observation record {request.key} is not published")
    return request.decode(saved.payload)


def result_reader(store, manifest, *, product: str = OBSERVATION, contig: str | None = None):
    file = store.run if contig is None else store.contig(contig)
    request = expected(store, manifest, product=product, contig=contig)
    if not file.has(request.key):
        return None
    return request if read_items(file, request.key, request.identity, ("schema",)) is not None else None


def allele_misread() -> float:
    """The fixed pre-calibration rate. Downstream readers use painting calibration."""
    return ObservationParameters().allele_misread


def outlier_rate_blocks(reader, store) -> float:
    """The run's genotype outlier rate before the calibration barrier (``reader``: anything with ``.manifest``)."""
    return float(load(store, reader.manifest)["outlier_rate_blocks"])
