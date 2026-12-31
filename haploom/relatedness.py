"""Genome-wide family inference on one ordered axis of assessed observations."""

from dataclasses import dataclass

import numpy as np

from .family_axis import support_units
from .family_model import FamilyModel, FamilySteps
from .family_sites import FamilySites, select_sites, space_libraries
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


def _evidence(assessments, tiles, rate, outlier, misread):
    """Project one QC assessment at a time onto the common family axis.

    Release the input before loading the next chromosome. The packed GLs
    and their concatenation fit in the two cell arrays already charged
    for the subsequent family model. Empty scaffolds keep their identity.
    """
    def project(tile):
        logs = observation_law(tile.log_likelihoods, tile.background, outlier=outlier,
                               misread=misread).log_likelihood
        return tile.original, _centered(logs)

    def collect(fit, panel):
        length = len(panel.indices)
        data = np.empty((len(samples), length, 3))
        if length:
            original = fit.kept[panel.indices]
            offset = 0
            for source, logs in tiles(fit, panel.indices, project):
                end = offset + len(source)
                if (logs.shape != (len(samples), end-offset, 3)
                        or not np.array_equal(source, original[offset:end])):
                    raise ValueError("evidence tile does not match the selected family axis")
                data[:, offset:end] = logs
                offset = end
            if offset != length:
                raise ValueError("incomplete family evidence")
            space_libraries(data, panel, fit.sharing)
        return data

    samples = None
    axes, parts = {}, []
    for fit in assessments:
        if fit.contig in axes:
            raise ValueError("expected one assessment per configured chromosome")
        if samples is None:
            samples = fit.samples
        if fit.samples != samples:
            raise ValueError("family evidence requires identical ordered samples across chromosomes")
        panel = select_sites(fit, fallback_cm_per_mb=rate)
        axes[fit.contig] = panel
        parts.append(collect(fit, panel))
        del fit
    if not axes:
        raise ValueError("expected one assessment per configured chromosome")
    return samples, tuple(axes), tuple(axes.values()), np.concatenate(parts, axis=1)


def fit_relatedness(assessments, tiles, genetic_map, *, outlier, misread,
                    populations=1, rate_estimate="veto", map_jobs=None, cache_bytes=0,
                    allele_order=None) -> Relatedness:
    """Infer families from all configured chromosomes, including later exclusions.

    tiles(contig, retained_indices) yields selected EvidenceTiles in order.
    The observation pilot is upstream. A conditioned prediction is never
    multiplied across samples in this joint fit.
    """
    def projected(fit, indices, transform):
        return map(transform, tiles(fit.contig, indices))

    return _fit_selected(assessments, projected, genetic_map, outlier=outlier, misread=misread,
                         populations=populations, rate_estimate=rate_estimate, map_jobs=map_jobs,
                         cache_bytes=cache_bytes, allele_order=allele_order)


def _fit_selected(assessments, tiles, genetic_map, *, outlier, misread,
                  populations, rate_estimate, map_jobs, cache_bytes, allele_order, reserve_links=None,
                  progress=None):
    samples, contigs, sites, raw = _evidence(
        assessments, tiles, genetic_map._fallback_cm_per_mb, outlier, misread)
    lengths = tuple(len(s.indices) for s in sites)
    intervals = np.empty(sum(lengths))
    start = 0
    for panel, length in zip(sites, lengths, strict=True):
        if length:
            intervals[start] = np.inf
            intervals[start+1:start+length] = panel.intervals_morgans
            start += length
    bp = np.concatenate([s.positions_bp for s in sites])
    frequency = np.concatenate([s.frequency for s in sites])
    # A chromosome start resets ancestry. It adds no artificial support length.
    ranges, weights = support_units(np.cumsum(np.where(np.isinf(intervals), 0., intervals)))
    # Two-source transmission uses the two fitted frequency columns
    # directly. Only a pooled founder prior needs the covariance estimate.
    progress = progress or FamilySteps()
    retention = None
    if populations == 1:
        retention = progress.finish("retention", frequency_weight, raw, map_jobs=map_jobs)
        frequency = .5 + retention * (frequency - .5)
    sources = fit_sources(raw, frequency, intervals, ranges, populations=populations,
                          map_jobs=map_jobs, progress=progress)
    model = FamilyModel(sources.laws, ranges, map_jobs=map_jobs, cache_bytes=cache_bytes)
    flip = None if allele_order is None else np.concatenate([
        allele_order(contig, panel.indices) for contig, panel in zip(contigs, sites, strict=True)])

    def measure(of, parents, members):
        def slot_law(f, lo, hi):
            return model.slot_law(model.samples + f, parents[f], lo, hi)

        # Resolve the shared class reductions before parallel rate jobs.
        for f, group in enumerate(members):
            if len(group) > 1:
                model.class_probabilities(model.samples + f, parents[f])
        return estimate_rate(bp, lengths, raw, of, parents, contigs, genetic_map,
                             rate_estimate=rate_estimate, slot_law=slot_law, map_jobs=map_jobs,
                             allele_flip=flip)

    fit = fit_families(model, weights=weights, allele_flip=flip, reserve_links=reserve_links,
                       measure_rate=measure, progress=progress)
    rate = progress.values["rate"]
    return Relatedness(**vars(fit), samples=samples, contigs=contigs, sites=sites,
                       sources=sources, rate=rate, ranges=ranges, weights=weights, frequency_weight=retention)
