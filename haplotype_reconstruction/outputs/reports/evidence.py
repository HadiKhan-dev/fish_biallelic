"""Format recorded sample QC diagnostics as the original fixed-decimal cells.

Owns diagnostic report text only; no quality decisions or source reads occur here.
Method: docs/methods/evidence.md#sample-quality.
"""

from __future__ import annotations

import numpy as np

from ...contracts.evidence import EvidenceDecisions


def _cell(value, digits):
    return "NA" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _censored(samples, i: int) -> str:
    """1 when the fitted foreign fraction sits at the model ceiling a_hi, so the library's fraction is at least it."""
    value, ceiling = samples.foreign_fraction[i], samples.fraction_ceiling
    if ceiling is None or not np.isfinite(value):
        return "NA"
    return str(int(value >= ceiling * (1.0 - 1e-9)))


def sample_table(report: EvidenceDecisions, sample_ids) -> tuple[list[str], list[list[str]]] | None:
    """Rows of OUTPUT/quality/samples.csv (the sample quality exclusion per sample), or None when
    the QC did not run on this contig."""
    samples = report.sample_quality
    if samples is None:
        return None
    header = list(SAMPLE_COLUMNS)
    rows = [
        [
            str(name),
            str(int(samples.observed_cells[i])),
            str(int(samples.eligible_cells[i])),
            _cell(samples.eligible_windows[i], 1),
            str(int(samples.minor_cells[i])),
            str(int(samples.near_private_cells[i])),
            _cell(samples.lrt[i], 2),
            _cell(samples.foreign_fraction[i], 4),
            _censored(samples, i),
            _cell(samples.minimum_fraction, 4),
            _cell(samples.detection_limit_same_population[i], 6),
            _cell(samples.detection_limit_same_population_capped[i], 0)
            if np.isfinite(samples.detection_limit_same_population[i]) else "NA",
            _cell(samples.detection_limit_divergent[i], 6),
            _cell(samples.detection_limit_divergent_capped[i], 0)
            if np.isfinite(samples.detection_limit_divergent[i]) else "NA",
            _cell(samples.c_pop, 6),
            _cell(samples.foreign_share[i], 5),
            _cell(samples.artefact_share[i], 5),
            _cell(samples.artefact_peak[i], 4),
            _cell(samples.heterozygote_fit[i], 3),
            _cell(samples.heterozygote_dispersion[i], 4),
            _cell(samples.error_fit[i], 6),
            str(int(samples.flagged[i])),
        ]
        for i, name in enumerate(sample_ids)
    ]
    return header, rows


def segment_table(report: EvidenceDecisions, sample_ids) -> tuple[list[str], list[list[str]]] | None:
    """Rows of OUTPUT/quality/segments.csv (inherited-segment regions), or None when the QC
    did not run on this contig."""
    samples = report.sample_quality
    if samples is None:
        return None
    header = list(SEGMENT_COLUMNS)
    rows = [
        [
            str(sample_ids[row.sample]),
            "-" if row.partner < 0 else str(sample_ids[row.partner]),
            str(row.start),
            str(row.end),
            f"{row.events:.1f}",
            str(row.cells),
            f"{row.minor_read_fraction:.3f}",
            _cell(row.partner_minor_read_fraction, 3),
        ]
        for row in samples.segments
    ]
    return header, rows


# Published report column schemas.
# Row-dict tables use a headerless empty constructor; these constants do not
# impose columns on those tables. Scientific values remain upstream contract fields.
SAMPLE_COLUMNS = (
    "sample",
    "observed_cells",
    "eligible_cells",
    "eligible_windows",
    "minor_cells",
    "near_private_cells",
    "lrt",
    "foreign_fraction",
    "foreign_fraction_at_ceiling",
    "detection_floor",
    "detection_limit_same_population",
    "detection_limit_same_population_capped",
    "detection_limit_divergent",
    "detection_limit_divergent_capped",
    "c_pop",
    "foreign_share",
    "artefact_share",
    "artefact_peak",
    "heterozygote_fit",
    "heterozygote_dispersion",
    "error_fit",
    "flagged",
)
"""Columns in published order.

    sample: sample identifier (text).
    observed_cells: observed cells (count).
    eligible_cells: eligible cells (count).
    eligible_windows: eligible windows (1).
    minor_cells: minor cells (count).
    near_private_cells: near private cells (count).
    lrt: lrt (nats).
    foreign_fraction: fitted foreign-allele amplitude a, the share of the library's reads at an eligible site that
        show the foreign allele; NA when the fit gives a foreign component no weight. It is not the share of foreign
        reads: foreign reads at share alpha give a = alpha / 2 where the donor is heterozygous for the allele (the
        same-population donor model) and a = alpha where it is homozygous (a fixed difference). The two detection
        limits below are read shares under those two models, 2 x amplitude and 1 x amplitude (1).
    foreign_fraction_at_ceiling: 1 when the amplitude is at the model ceiling, so the true amplitude is at least it
        (1).
    detection_floor: smallest foreign-allele amplitude tested: max(minimum fraction / 2, 2 x clean error) (1).
    detection_limit_same_population: Library-specific foreign read fraction at 80% power under the same-population donor model, uncalibrated (1).
    detection_limit_same_population_capped: 1 if the model power target is unattained in the amplitude range and the reported fraction is the cap (flag).
    detection_limit_divergent: Library-specific foreign read fraction at 80% power under the fixed-difference donor model, uncalibrated (1).
    detection_limit_divergent_capped: 1 if the model power target is unattained in the amplitude range and the reported fraction is the cap (flag).
    c_pop: Contig median of each eligible library's sole-carrier count divided by its eligible-cell count (1).
    foreign_share: foreign share (1).
    artefact_share: artefact share (1).
    artefact_peak: artefact peak (1).
    heterozygote_fit: heterozygote fit (1).
    heterozygote_dispersion: heterozygote dispersion (1).
    error_fit: error fit (1).
    flagged: flagged (1).
"""

SEGMENT_COLUMNS = (
    "sample",
    "partner",
    "start",
    "end",
    "events",
    "cells",
    "minor_read_fraction",
    "partner_minor_read_fraction",
)
"""Columns in published order.

    sample: sample identifier (text).
    partner: QC partner identifier; - when absent (text).
    start: position of the segment's first event cell, inclusive (bp).
    end: position of the segment's last event cell, inclusive: the segment is the closed interval [start, end] (bp).
    events: events (1).
    cells: cells (1).
    minor_read_fraction: minor read fraction (1).
    partner_minor_read_fraction: partner minor read fraction (1).
"""
