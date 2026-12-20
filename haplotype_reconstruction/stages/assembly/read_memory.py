"""Open the read chain of the scoring view's read-sharing correction for one assembly role.

Owns: the contig's three-class read chain for the correction (the painting's read-state builder fitted from the
evidence records with the run's detection threshold; no calibration product, so every role before the calibration
barrier can read it), the identity of what the chain reads (bound into every role's assembly identity via
stages.assembly.records.expected), the objective-site mask of the role's prepared panels and the role's report line.
Science applies the correction (science.assembly.evidence); nothing here changes a likelihood.
Method: docs/methods/assembly.md#read-sharing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.engine.records import record_diagnostic
from haplotype_reconstruction.science.assembly.evidence import DEFAULT_PILOT_WIDTH, READ_CLASSES, ReadMemory
from haplotype_reconstruction.science.assembly.prepared import scoring_alleles, site_informativity
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.selection.parameters import PathReleaseParameters

from ..record_support import DerivationCache

__all__ = [
    "ReadMemorySource",
    "objective_site_weights",
    "objective_sites",
    "open_builder",
    "open_read_memory",
    "source_identity",
]

_READ_SETUP_PREFIX = "assembly/read_setup/"
_READ_SETUP_SCHEMA = 1
_SOURCE_IDENTITY_CACHE: DerivationCache[str] = DerivationCache(require_fixed=True, maxsize=64)


@dataclass(frozen=True)
class ReadMemorySource:
    """What an assembly task needs to build the read-sharing chain: checkpoint root, contig, and painting parameters."""

    root: str
    contig: str
    painting: PaintingParameters


def source_identity(store, manifest) -> str:
    """Digest of what the read-sharing chain reads beyond assembly's own upstream (stages.assembly.records.expected):
    the painting's read-state settings and path divisor, the evidence identity of every analysed contig (the run's
    read-sharing detection threshold is computed from all of them) and the observation product (the outlier rate
    and the misread rate)."""
    from ...contracts.payload import from_payload, to_payload
    from ...core.digest import json_digest
    from ..evidence import records as evidence_records
    from ..inputs.protocol import analysis_contigs
    from ..observation import records as observation_records
    from ..relatedness.working_map import infers_rate

    included = analysis_contigs(manifest).included

    def _compute() -> str:
        painting = from_payload(PaintingParameters, manifest["parameters"]["painting"])
        return json_digest(
            dict(
                read_state=to_payload(painting.read_state),
                path_divisor=float(painting.path_divisor),
                detection=[
                    evidence_records.expected(store, manifest, product="evidence", contig=contig).identity
                    for contig in included
                ],
                observation=observation_records.expected(store, manifest).identity,
            )
        )

    if hasattr(store, "root") and hasattr(store, "run") and hasattr(store.run, "path"):
        stamp_contigs = tuple(manifest.get("contigs", included)) if infers_rate(manifest) else included
        found = _SOURCE_IDENTITY_CACHE.get_or_compute(
            store,
            manifest,
            ("read_memory_source_identity",),
            _compute,
            contigs=stamp_contigs,
        )
        assert found is not None
        return found
    return _compute()


def _read_setup_identity(evidence_identity: str, painting: PaintingParameters, manifest) -> str:
    """Derivation identity for one contig's persisted read-state library setup.

    Binds the contig's evidence record, the resolved read-state settings (including the run's family-wise
    detection threshold z* already applied by ``with_detection``), numerical policy, and the read-state
    fitting closure, so all three assembly roles (context l1, context l2, final) reuse one fitted setup
    without recomputing ``_library_laws()``."""
    from ...contracts.payload import to_payload
    from ...store.identity import code_dependency_identity
    from ...store.protocol import Derivation, NumericalPolicy

    policy_raw = manifest.get("numerical_policy") if isinstance(manifest, Mapping) else None
    policy = NumericalPolicy(**policy_raw) if isinstance(policy_raw, Mapping) else NumericalPolicy.current()
    return Derivation(
        code_dependency_identity(("haplotype_reconstruction.stages.painting.read_state",)),
        to_payload(painting.read_state),
        policy,
        {"evidence": str(evidence_identity)},
        schema=_READ_SETUP_SCHEMA,
    ).identity


def _load_or_publish_read_setup(file, evidence_identity: str, painting: PaintingParameters, manifest):
    """Resume the contig's fitted library setup from its checkpoint file, or fit and publish it once."""
    from ...contracts.roles import require_schema
    from ...store.protocol import publish, resume
    from ..framework import claim_or_load
    from ..painting.read_state import contig_read_libraries

    identity = _read_setup_identity(evidence_identity, painting, manifest)
    key = _READ_SETUP_PREFIX + identity

    def _fit():
        return contig_read_libraries(file, evidence_identity, painting)[2]

    def _load():
        saved = resume(file, key, identity)
        if saved is None:
            return _fit()
        require_schema(saved.payload, _READ_SETUP_SCHEMA)
        return saved.payload["read_setup"]

    return claim_or_load(
        file, key, identity, load=_load, compute=_fit,
        save=lambda setup: publish(file, key, identity, {"schema": _READ_SETUP_SCHEMA, "read_setup": setup}),
        blocking=True,
    )


def open_builder(source: ReadMemorySource, *, evidence=None, reader=None, store=None, detection=None):
    """(read-state builder, painting parameters with the run's detection threshold, reader, store, evidence, founder
    view) of the contig's read model from its evidence records (``evidence``: the contig's evidence when the caller
    already holds it). The caller checks that the read state is on (read_classes > 1)."""
    from ..evidence import records as evidence_records
    from ..inputs.products import task_inputs
    from ..painting.read_state import run_detection, stage_builder, with_detection

    if reader is None or store is None:
        reader, store = task_inputs(source.root)
    request = evidence_records.result_reader(store, reader.manifest, product="evidence", contig=source.contig)
    if evidence is None:
        evidence = reader.require(request, source.contig)
    founder = evidence.founder_view()
    # The run's family-wise read-sharing detection threshold, from every analysed contig's evidence record: the
    # same z* the calibration records for the paintings.
    if detection is None:
        detection = run_detection(store, reader.manifest, source.painting.read_state)
    painting = with_detection(source.painting, detection)
    file = store.contig(source.contig)
    setup = (
        None
        if painting.read_classes == 1
        else _load_or_publish_read_setup(file, request.identity, painting, reader.manifest)
    )
    builder = stage_builder(
        None,
        file,
        request.identity,
        evidence.cohort_frequencies,
        None,
        painting,
        unit_batches=True,
        read_setup=setup,
    )
    builder.cache_bytes = 0  # each consumer holds its own batch; the builder's parts cache would double it
    return builder, painting, reader, store, evidence, founder


def objective_sites(prepared: Sequence[PreparedPanel], sites: int) -> np.ndarray:
    """Kept sites with a non-uniform graded founder reading in the assembly likelihood."""
    mask = np.zeros(int(sites), dtype=np.bool_)
    for panel in prepared:
        start = int(panel.site_start)
        kept = np.asarray(panel.kept, dtype=np.bool_)
        mask[start : start + len(kept)] = kept & np.any(scoring_alleles(panel) >= 0, axis=0)
    return mask


def objective_site_weights(
    prepared: Sequence[PreparedPanel],
    sites: int,
    *,
    release_level: float | None = None,
) -> np.ndarray:
    """float64[sites]: continuous site weights in [0, 1] for read-sharing stay chains (D05-07).

    Uses smooth ``site_informativity`` on ``panel.alt_probability`` when present and non-placeholder,
    floored by called ``inference`` sites so hard-called sites keep weight 1.0 while near-threshold
    posteriors transition smoothly to 0.0 instead of splicing read-memory chains discontinuously.
    """
    level = PathReleaseParameters().min_call_probability if release_level is None else float(release_level)
    weights = np.zeros(int(sites), dtype=np.float64)
    for panel in prepared:
        start = int(panel.site_start)
        kept = np.asarray(panel.kept, dtype=np.bool_)
        hard = (kept & np.any(np.asarray(panel.inference) >= 0, axis=0)).astype(np.float64)
        alt = getattr(panel, "alt_probability", None)
        if alt is not None:
            alt_arr = np.asarray(alt, dtype=np.float64)
            if alt_arr.size and np.any(np.abs(alt_arr - 0.5) > 1e-12):
                soft = site_informativity(alt_arr, kept, level)
                hard = np.maximum(hard, soft)
        weights[start : start + len(kept)] = hard
    return weights


def open_read_memory(
    root: str,
    contig: str,
    painting: PaintingParameters,
    prepared: Sequence[PreparedPanel],
    sites: int,
    *,
    evidence=None,
    label: str = "",
    reader=None,
    store=None,
    detection=None,
    release_level: float | None = None,
) -> ReadMemory:
    """The role's ReadMemory: the objective sites of its ``prepared`` panels (the panels the role's joins and
    refinement read: science.assembly.prepared.prepare_panels of its selected panels) and the three-class chain's
    operators and marginal class laws of sample batches at every contig site for the bidirectional read-sharing
    correction. ``painting``: the run's painting parameters (their read-state settings; the chain carries own classes
    only). ``evidence``: the contig's evidence when the caller holds it. ``label``: the role's name in the report
    line."""
    source = ReadMemorySource(root, contig, replace(painting, read_classes=READ_CLASSES, foreign_read_share=0.0))
    builder = open_builder(source, evidence=evidence, reader=reader, store=store, detection=detection)[0]
    columns = np.arange(int(sites), dtype=np.int64)
    objective = objective_sites(prepared, sites)
    weights = objective_site_weights(prepared, sites, release_level=release_level)

    def operators(first: int, stop: int):
        return builder.site_operators(columns, slice(int(first), int(stop)), laws=True)

    def report(counts: dict) -> None:
        corrected = int(counts["corrected"])
        record_diagnostic(
            f"{contig}: assembly{label} read-sharing correction: {int(objective.sum())} of {int(sites)} objective "
            f"sites; {int(counts['deep'])} of {int(counts['samples'])} samples bypass the read state; "
            f"{corrected} of {int(counts['eligible'])} sample-sites adjacent to another objective site corrected, mean "
            f"stay probability {counts['stay'] / corrected if corrected else 0.0:.3f}"
        )

    return ReadMemory(
        objective,
        operators,
        report,
        pilot_width=max(1, int(getattr(builder, "_max_offsets", DEFAULT_PILOT_WIDTH))),
        objective_weights=weights,
    )
