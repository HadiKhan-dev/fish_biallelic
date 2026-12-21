"""Capture the corrected evidence used for pedigree while the reference grid is resident."""

from __future__ import annotations

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.painting import Painting
from ...contracts.pedigree import ReferenceProjection
from .parameters import PreparationParameters
from .prepare import ReferenceEvidence, ReferenceSupport, configured_morgans, selected_component


def for_pedigree(
    painting: Painting, evidence: ReferenceEvidence, chromosome_map: ChromosomeGeneticMap, config: PreparationParameters,
    *, support: ReferenceSupport | None = None,
) -> ReferenceProjection:
    """Record supported marker alleles and evidence-level whole-trajectory classes.

    Each refitted component carries its own alphabet. A bin-local equivalence
    key cannot serve as a founder trajectory in the pedigree. The configured
    span uses the entire evidence axis, including sites outside the refit.
    """
    components = tuple(
        selected_component(
            comp, evidence, config, painting.robustness_epsilon, painting.allele_misread,
            evidence.loo_frequencies, painting.contig, support,
        )
        for comp in painting.components
    )
    return ReferenceProjection(
        contig=painting.contig,
        sample_ids=painting.sample_ids,
        components=components,
        markers_per_bin=config.markers_per_bin,
        configured_morgans=configured_morgans(chromosome_map, evidence.positions),
        search_alleles_reversed=evidence.search_alleles_reversed,
    )
