"""Execute the independent relatedness/families task under one runtime CPU team.

Resume is by derivation before reading evidence.
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from ...engine.cpu import thread_team
from ...science.relatedness.parameters import FamilyParameters, RateParameters
from ...science.relatedness.rate import decide, estimate_rate
from ...science.relatedness.run import ContigTerms, combine_with_sources, contig_terms, fit_families
from ...store.mapped import discard_pages, mapped_array
from ...store.store import CheckpointStore
from ..framework import claim_and_publish
from . import families_records as records
from .evidence_pass import EvidenceArrays, EvidenceInput, bound_inputs, evidence_pass, upstream_identities

__all__ = ["run", "run_stage"]


def _rate_scratch(shape, root=None):
    """Reserve the whole anonymous table before writing so lack of space selects exact replay."""
    root = tempfile.gettempdir() if root is None else root
    try:
        return mapped_array(shape, np.float64, root=root, reserve=True), discard_pages
    except OSError:
        return None


class _ManifestReader:
    """The run manifest as the observation records read it."""

    def __init__(self, manifest):
        self.manifest = manifest
_DEFAULT_RATE = RateParameters()


def run(
    root: str | Path,
    inputs: tuple[EvidenceInput, ...],
    sample_ids: tuple[str, ...],
    parameters: FamilyParameters,
    rate: RateParameters = _DEFAULT_RATE,
    *,
    reverse: bool = False,
    team: int = 1,
    scratch: str | None = None,
) -> str:
    """Compute/publish once or reuse the same scientific record; return its derivation."""
    from ...contracts.payload import to_payload
    from ...store.protocol import NumericalPolicy

    store = CheckpointStore(root, nthreads=team)
    run_manifest = store.manifest("run")
    manifest = dict(
        contigs=tuple(item.contig for item in inputs), sample_ids=sample_ids,
        parameters={
            "relatedness": to_payload(parameters),
            "rate": to_payload(rate),
        },
        ties={"reverse": reverse},
        numerical_policy=(run_manifest or {}).get("numerical_policy", to_payload(NumericalPolicy.current())),
    )
    # These inputs have already been checked by evidence_pass; the reader derives the same named map/evidence set.
    from ..observation import records as observation_records

    observation_identity = observation_records.bound_identity(store, run_manifest)
    outlier_rate = observation_records.outlier_rate_blocks(_ManifestReader(run_manifest), store)
    allele_misread = observation_records.allele_misread()
    derivation = records.expected(
        store, manifest, product="families",
        upstream=dict(upstream_identities(inputs), observation=observation_identity),
    ).identity
    def _build():
        from ...engine.cpu import claim_threads

        def terms_of(item: EvidenceInput, evidence: EvidenceArrays) -> ContigTerms:
            claim_threads()  # each contig's terms on the task's current share
            return contig_terms(
                evidence, item.genetic_map, parameters, outlier_rate=outlier_rate, allele_misread=allele_misread
            )

        with thread_team(default=team):
            terms: list[ContigTerms | None] = list(evidence_pass(root, inputs, sample_ids, terms_of, team=team))
            # B3's record per contig (ADVICE2 17.3): read-sharing status, the consumers' reach, the median spacing
            sharing_record = dict(
                read_sharing_status=tuple(t.read_sharing_status for t in terms if t is not None),
                read_sharing_reach_bp=tuple(int(t.read_sharing_reach_bp) for t in terms if t is not None),
                site_spacing_bp=tuple(
                    float(np.median(np.diff(t.positions))) if t.positions is not None and len(t.positions) > 1
                    else float("nan") for t in terms if t is not None
                ),
            )
            # rl21: stream per-contig terms into preallocated combined buffers (packed 55-entry symmetric
            # ancestry_child when source_populations == 2), releasing each contig as it is copied.
            combined, sources = combine_with_sources(
                sample_ids, tuple(item.contig for item in inputs), terms, parameters, consume=True
            )
            del terms  # the concatenated copy alone is read from here on
            # The task starts beside discovery with the CPUs it was given (often one); every search step re-reads its
            # share, so it grows into the CPUs that finished tasks free (as painting does at each batch).
            product = fit_families(combined, parameters, threads=claim_threads, sources=sources)
            # The genome-wide rate from these families (rl20), on the same family-site terms.
            # Fitted on the map-free contigs when some contigs have map files (the estimate stands in for the
            # fallback rate only); a fully map-free or fully file-covered genome uses every contig.
            free = np.asarray([not item.genetic_map.has_map for item in inputs], dtype=np.bool_)
            fitted = estimate_rate(combined, product.family, product.parents, rate, threads=claim_threads,
                                   contig_mask=free if free.any() and not free.all() else None,
                                   unit_workspace=partial(_rate_scratch, root=scratch))
        del combined
        estimate = decide(
            fitted,
            tuple(item.contig for item in inputs),
            supplied_rate=inputs[0].genetic_map.default_rate_cm_per_mb,
            map_free_contigs=tuple(item.contig for item in inputs if not item.genetic_map.has_map),
            rate_estimate=parameters.rate_estimate,
            parameters=rate,
        )
        return replace(product, rate=estimate, **sharing_record)

    return claim_and_publish(
        store.run, records.KEY, derivation, _build, blocking=True, writer=lambda f, _k, i, p: records.write(f, p, i)
    )


def run_stage(root, resolved, maps, *, reverse=False, team=1, scratch=None):
    """Construct bound evidence inputs for the production graph entry."""
    inputs = bound_inputs(root, resolved, maps, team=team)
    return run(root, inputs, resolved.sample_ids, resolved.parameters.relatedness, reverse=reverse, team=team,
               scratch=scratch)
