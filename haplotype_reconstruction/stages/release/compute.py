"""Publish option-free founder release after assembly, painting, refit and evidence.

Owns checked input alignment, painting carrier views and durable FounderRelease output.
Science computes withholding, segmentation and partner flags; outputs only formats
this product. Method: docs/methods/export.md (founder release).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from haplotype_reconstruction.contracts.assembly import FounderRelease, ReleaseAxes
from haplotype_reconstruction.contracts.observations import dense_observed
from haplotype_reconstruction.contracts.payload import from_payload, to_payload
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.positions import insertion_indices
from haplotype_reconstruction.engine.cpu import thread_team
from haplotype_reconstruction.science.assembly.release import budget_overflow, release_founders, withhold_unobserved
from haplotype_reconstruction.store.protocol import publish
from ..framework import claim_or_load, require_record

if TYPE_CHECKING:
    from haplotype_reconstruction.contracts.assembly import AssemblyProduct
    from haplotype_reconstruction.contracts.evidence import ContigEvidence
    from haplotype_reconstruction.contracts.painting import Painting
    from haplotype_reconstruction.contracts.panels import FounderComponent
    from haplotype_reconstruction.contracts.refit import FounderRefit
    from haplotype_reconstruction.store.container import CheckpointFile

RELEASE = "release"


@dataclass(frozen=True)
class ReleaseEvidence:
    """Minimal evidence slice required by founder release (no genotype likelihoods)."""

    positions: np.ndarray
    observed: np.ndarray
    search_alleles_reversed: bool = False


@dataclass(frozen=True)
class ReleaseInputs:
    """Identity-checked upstream products with refit/painting panel views reconstructed."""

    assembly: AssemblyProduct
    painting: Painting
    refit: FounderRefit
    evidence: ContigEvidence | ReleaseEvidence


def _tail_release_source(
    component: FounderComponent, panel: ReleaseAxes, origin: np.ndarray, row_maps: np.ndarray | None
) -> tuple[FounderComponent, np.ndarray, np.ndarray]:
    """Recover the entry paths and displayed paths, with their final-to-entry displayed row map per block."""
    final_rows = np.asarray(component.rows)
    founders, blocks = final_rows.shape
    block = np.arange(blocks)
    row = np.arange(founders, dtype=np.int32)[:, None]
    # Painting maps each displayed row to an assembly row in the same prepared block.
    painted_to_assembly = np.broadcast_to(row, final_rows.shape) if row_maps is None else row_maps.T
    if (
        (panel.start, panel.stop) != (component.start, component.stop)
        or painted_to_assembly.shape != final_rows.shape
        or not np.array_equal(panel.rows, final_rows[painted_to_assembly, block])
    ):
        raise InvariantError("refit rows disagree with the final assembly and painting row maps")
    source = np.empty_like(final_rows)
    source[origin, block] = final_rows
    assembly_to_painted = np.empty_like(origin)
    assembly_to_painted[painted_to_assembly, block] = row
    displayed = source[painted_to_assembly, block]
    carried = assembly_to_painted[origin[painted_to_assembly, block], block]
    return replace(component, rows=source), displayed, carried


def compute_release(inputs: ReleaseInputs, *, cores: int = 1) -> FounderRelease:
    """Align painting carrier observation before applying either release mask."""
    panels = inputs.refit.panels
    painting = inputs.painting.components
    if len(panels) != len(painting):
        raise InvariantError("founder panels and painting components differ")
    sites = np.asarray(inputs.evidence.positions)
    observed = dense_observed(inputs.evidence.observed)
    original, seen = [], []
    # Components are disjoint in chromosome order. Merge the sparse positions just once.
    positions_all = np.concatenate([p.positions for p in panels]) if panels else np.empty(0, np.int64)
    projection = insertion_indices(sites, positions_all)
    if np.any(projection >= len(sites)) or not np.array_equal(sites[projection], positions_all):
        raise InvariantError("founder panel sites are missing from the evidence record")
    offset = 0
    with thread_team(default=cores):
        for component, panel in zip(painting, panels, strict=False):
            positions = np.asarray(panel.positions, dtype=np.int64)
            calls = np.asarray(panel.released, dtype=np.int8)
            columns = projection[offset : offset + len(positions)]
            offset += len(positions)
            original.append((positions, calls))
            # a carrier observes an allele where its published call (at the shared release posterior) names the row
            seen.append(component.published_view().carrier_observed(positions, columns, observed, len(calls)))
    del observed
    masked, _counts, masks = withhold_unobserved(original, seen)
    alternatives = inputs.assembly.release_alternatives
    need_alleles = any(
        budget_overflow(f) or (not f.get("unresolved_search", False) and len(f.get("panels", ())) > 1)
        for f in alternatives
    )
    prepared = tuple(p.released for p in inputs.assembly.prepared) if need_alleles else None
    axes = tuple(ReleaseAxes(p.start, p.stop, p.rows, p.atomic_offsets) for p in panels)
    paths = tuple((p.start, p.positions, p.atomic_offsets, p.rows) for p in panels)
    ambiguous = sum(int(np.sum(c.released[c.changed_rows, c.changed_sites] < 0)) for c in inputs.refit.components)
    source_components = source_rows = source_origin = None
    origins = (inputs.assembly.exchange or {}).get("tail_origin", ())
    if any(origin is not None for origin in origins):
        sources = []
        for component, panel, origin, continuity in zip(
            inputs.assembly.components, axes, origins, inputs.painting.label_continuity, strict=True
        ):
            sources.append(
                (None, None, None)
                if origin is None
                else _tail_release_source(component, panel, origin, continuity.row_maps if continuity.accepted else None)
            )
        source_components, source_rows, source_origin = zip(*sources, strict=True)
    return release_founders(
        axes,
        masked,
        alternatives,
        unobserved_masks=masks,
        nominal_components=inputs.assembly.components,
        source_components=source_components,
        source_rows=source_rows,
        source_origin=source_origin,
        prepared_alleles=prepared,
        identity_paths=paths,
        refit_ambiguous_alleles=ambiguous,
        search_alleles_reversed=getattr(inputs.evidence, "search_alleles_reversed", False),
    )


def execute_release(
    load_inputs: Callable[[], ReleaseInputs], file: CheckpointFile, identity: str, *, cores: int = 1
) -> FounderRelease:
    """Publish release once, checking its derivation before every resumed read."""
    return claim_or_load(
        file, RELEASE, identity,
        load=lambda: from_payload(FounderRelease, require_record(file, RELEASE, identity)),
        compute=lambda: compute_release(load_inputs(), cores=cores),
        save=lambda result: publish(file, RELEASE, identity, to_payload(result)),
        blocking=True,
    )
