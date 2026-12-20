"""Prepare a contig: site/sample quality, read-model calibration, likelihoods and site information."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from haplotype_reconstruction.contracts.evidence import ContigEvidence, EvidenceDecisions
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, founder_likelihoods
from haplotype_reconstruction.contracts.observations import PairArray, observation_counts, pair_views
from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.contracts.source import ContigReads
from haplotype_reconstruction.core.concurrency import ThreadSource
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.kernels import bounded_team

from ..shared.cohort import leave_one_out_frequencies
from ..shared.information import site_information
from .compact import build_likelihoods
from .likelihoods import _observation_mask
from .likelihoods import likelihoods_by_sample as likelihoods_by_sample
from .parameters import EvidenceParameters
from .quality.sample_quality import contamination_posterior
from .quality.site_quality import filter_sites
from .read_sharing import ReadSharing
from .read_model import calibrate as calibration
from .read_model.fit import fixed_model


@dataclass(frozen=True)
class PreparedEvidence:
    evidence: ContigEvidence = record_field("state", dtype="ContigEvidence")
    decisions: EvidenceDecisions = record_field("state", dtype="EvidenceDecisions")
    read_sharing: ReadSharing = record_field("state", dtype="ReadSharing")


def prepare_contig(
    reads: ContigReads, config: EvidenceParameters, team: ThreadSource = 1, *, map_work=map, map_cohort=None,
    reverse: bool = False, search_alleles_reversed: bool = False,
) -> PreparedEvidence:
    """The evidence of one contig from its allele depths.

    Order (as base): site filter and contamination QC on all input SNPs; read-model calibration
    on the kept sites of every analysed sample (flagged samples included); normalised
    likelihoods; observation mask; discovery sites (all samples); map-free per-site empirical
    genotype mutual information (founder-view active cohort).
    """
    if reads.n_sites == 0:
        raise InputError(f"{reads.contig}: no biallelic SNPs to analyse")
    contig = reads.contig
    input_positions, dropped = (reads.positions, dict(reads.dropped))
    # with them the read sharing between nearby sites (4.21), from the depths of the sites the sample QC reads
    site, samples, sharing = filter_sites(
        reads.positions,
        reads.counts,
        config.site_quality,
        config.sample_quality,
        contig=contig,
        team=team,
        map_work=map_work,
        reverse=reverse,
        search_alleles_reversed=search_alleles_reversed,
    )
    if site.kept.all():
        kept = reads
    else:
        indices = np.flatnonzero(site.kept)
        kept = replace(reads, positions=reads.positions[indices], counts=np.take(reads.counts, indices, axis=1))
        del indices
    del reads
    if kept.n_sites == 0:
        raise InputError(f"{contig}: the site filter kept no sites")
    counts, positions = (kept.counts, kept.positions)
    fitted, report = calibration.calibrate(
        counts, positions, config.read_model, map_work=map_work, search_alleles_reversed=search_alleles_reversed
    )
    model = fitted if fitted is not None else fixed_model(config.read_model.fixed_error, kept.n_samples)
    error, heterozygote = model.error_and_heterozygote()
    likelihoods = build_likelihoods(
        counts,
        error,
        heterozygote,
        model.heterozygote_inverse_concentration,
        config.read_model.lookup_depth,
        map_work=map_work,
    )
    total_depth = counts.sum(axis=(0, 2), dtype=np.int64)
    depth_threshold = int(config.discovery_sites.threshold())
    discovery_sites = total_depth >= depth_threshold
    # Smooth C^1 depth ramp on site_information across [threshold - 1, 2*threshold - 1] so a +/-1 read crossing
    # the discovery threshold does not jump site_information discontinuously from 0 to full MI (exact 0 below
    # threshold, exact 1.0 at >= 2*threshold - 1).
    if depth_threshold > 1:
        s_depth = np.clip((total_depth.astype(np.float64) - float(depth_threshold - 1)) / float(depth_threshold), 0.0, 1.0)
        discovery_weights = s_depth * s_depth * (3.0 - 2.0 * s_depth)
    else:
        discovery_weights = None
    clean = np.ones(kept.n_samples)
    if samples is not None and samples.applied and samples.significance_threshold is not None:
        clean -= contamination_posterior(samples.lrt, samples.significance_threshold)
    founder_excluded = clean <= 0.0
    founder_gl = founder_likelihoods(likelihoods, clean)
    evidence_counts: np.ndarray | PairArray
    observed: np.ndarray | PairArray
    if isinstance(likelihoods, CodedLikelihoods):
        evidence_counts, observed = pair_views(likelihoods, counts)
    else:
        with bounded_team(max(1, kept.n_samples)):
            observed = _observation_mask(counts)
        evidence_counts = counts
    # Recount, cohort fit and founder construction share the same clean fractions.
    cohort, loo = leave_one_out_frequencies(
        founder_gl, observed, kept.n_sites, excluded=founder_excluded,
        map_work=map_work if map_cohort is None else map_cohort, full_cohort=True,
    )
    active_samples = (observation_counts(observed, axis=1) > 0) & ~founder_excluded
    site_info = site_information(
        likelihoods,
        observed,
        cohort,
        active_samples=active_samples,
        sample_weights=clean,
        discovery_sites=discovery_sites,
        discovery_weights=discovery_weights,
    )
    evidence = ContigEvidence(
        payload_identity="",
        cohort_frequencies=cohort,
        loo_frequencies=loo,
        contig=contig,
        sample_ids=kept.sample_ids,
        positions=positions,
        counts=evidence_counts,
        likelihoods=likelihoods,
        observed=observed,
        discovery_sites=discovery_sites,
        founder_excluded=founder_excluded,
        founder_weights=clean,
        site_information=site_info,
        search_alleles_reversed=search_alleles_reversed,
    )
    return PreparedEvidence(
        evidence,
        EvidenceDecisions(
            contig=contig,
            input_positions=input_positions,
            dropped=dropped,
            site_quality=site,
            sample_quality=samples,
            read_model=report,
        ),
        sharing,
    )


__all__ = ["PreparedEvidence", "prepare_contig"]
