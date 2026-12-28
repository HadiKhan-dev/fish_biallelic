"""Genome-wide family inference on one ordered axis of assessed observations."""

from dataclasses import dataclass

import numpy as np

from .family_axis import support_units
from .family_model import FamilyModel
from .family_sites import FamilySites, select_sites
from .family_sources import SourceFit, fit_sources, frequency_weight
from .kinship import FamilyFit, fit_families
from .observation_law import observation_law
from .working_rate import WorkingRate, estimate_rate


@dataclass(frozen=True)
class Relatedness(FamilyFit):
    """Conditional fit. Family and parent rows index the input sample order."""

    samples: tuple[str, ...]
    contigs: tuple[str, ...]
    sites: tuple[FamilySites, ...]
    sources: SourceFit
    rate: WorkingRate
    ranges: np.ndarray
    weights: np.ndarray
    frequency_weight: float | None = None
    pilot: dict | None = None


def _centered(logs):
    """Make a dosage-independent likelihood exactly neutral for every family calculation."""
    values = logs - logs.max(axis=2, keepdims=True)
    # At unit likelihood a few rounded log mixtures can leave a spurious
    # contrast. Use the source fit's 32-epsilon allowance for one cell.
    values[values.min(axis=2) >= -32*np.finfo(float).eps] = 0.
    return values


def _evidence(assessments, sites, tiles, outlier, misread):
    lengths = tuple(len(s.indices) for s in sites)
    samples = assessments[0].samples
    raw = np.empty((len(samples), sum(lengths), 3))
    intervals = np.empty(sum(lengths))
    start = 0
    for assessment, panel, length in zip(assessments, sites, lengths, strict=True):
        if assessment.samples != samples:
            raise ValueError("family evidence requires identical ordered samples across chromosomes")
        if not length:
            continue
        stop = start + length
        intervals[start] = np.inf
        intervals[start+1:stop] = panel.intervals_morgans
        original = assessment.kept[panel.indices]
        offset = 0
        for tile in tiles(assessment.contig, panel.indices):
            end = offset + len(tile.original)
            if (tile.log_likelihoods.shape != (len(samples), end-offset, 3)
                    or not np.array_equal(tile.original, original[offset:end])):
                raise ValueError("evidence tile does not match the selected family axis")
            logs = observation_law(tile.log_likelihoods, tile.background, outlier=outlier,
                                   misread=misread).log_likelihood
            raw[:, start+offset:start+end] = _centered(logs)
            offset = end
        if offset != length:
            raise ValueError("incomplete family evidence")
        start = stop
    return raw, lengths, intervals


def fit_relatedness(assessments, tiles, genetic_map, *, outlier, misread,
                    populations=1, rate_estimate="veto", map_jobs=None, cache_bytes=0,
                    allele_order=None) -> Relatedness:
    """Infer families from all configured chromosomes, including later exclusions.

    tiles(contig, retained_indices) yields selected EvidenceTiles in order.
    The observation pilot is upstream. A conditioned prediction is never
    multiplied across samples in this joint fit.
    """
    assessments = tuple(assessments)
    contigs = tuple(a.contig for a in assessments)
    if not contigs or len(set(contigs)) != len(contigs):
        raise ValueError("expected one assessment per configured chromosome")
    sites = tuple(select_sites(a, fallback_cm_per_mb=genetic_map._fallback_cm_per_mb) for a in assessments)
    return _fit_selected(assessments, sites, tiles, genetic_map, outlier=outlier, misread=misread,
                         populations=populations, rate_estimate=rate_estimate, map_jobs=map_jobs,
                         cache_bytes=cache_bytes, allele_order=allele_order)


def _fit_selected(assessments, sites, tiles, genetic_map, *, outlier, misread,
                  populations, rate_estimate, map_jobs, cache_bytes, allele_order):
    contigs = tuple(a.contig for a in assessments)
    raw, lengths, intervals = _evidence(assessments, sites, tiles, outlier, misread)
    bp = np.concatenate([s.positions_bp for s in sites])
    frequency = np.concatenate([s.frequency for s in sites])
    # A chromosome start resets ancestry. It adds no artificial support length.
    ranges, weights = support_units(np.cumsum(np.where(np.isinf(intervals), 0., intervals)))
    # Two-source transmission uses the two fitted frequency columns
    # directly. Only a pooled founder prior needs the covariance estimate.
    retention = None
    if populations == 1:
        retention = frequency_weight(raw, map_jobs=map_jobs)
        frequency = .5 + retention * (frequency - .5)
    sources = fit_sources(raw, frequency, intervals, ranges, populations=populations, map_jobs=map_jobs)
    model = FamilyModel(sources.laws, ranges, map_jobs=map_jobs, cache_bytes=cache_bytes)
    flip = None if allele_order is None else np.concatenate([
        allele_order(contig, panel.indices) for contig, panel in zip(contigs, sites, strict=True)])
    fit = fit_families(model, weights=weights, allele_flip=flip)

    def slot_law(f, lo, hi):
        return model.slot_law(model.samples + f, fit.parents[f], lo, hi)

    # Complete class reductions before independent rate jobs consult them.
    for f, group in enumerate(fit.members):
        if len(group) > 1:
            model.class_probabilities(model.samples + f, fit.parents[f])
    rate = estimate_rate(bp, lengths, raw, fit.family_of, fit.parents, contigs, genetic_map,
                         rate_estimate=rate_estimate, slot_law=slot_law, map_jobs=map_jobs)
    return Relatedness(**vars(fit), samples=assessments[0].samples, contigs=contigs, sites=sites,
                       sources=sources, rate=rate, ranges=ranges, weights=weights, frequency_weight=retention)
