"""Shared pure-stdlib validation for generating read and artefact settings (A34-S06).

Imports only stdlib, core.errors and simulation.parameters (zero numpy/numba/scipy),
so both ``interface.settings.load`` (at lazy CLI startup) and ``simulation.{design,artefacts}``
enforce one identical set of generating constraints without drift.
"""

from __future__ import annotations

import math
from typing import Any

from ..core.errors import SettingsError
from . import parameters as generating

__all__ = ["validate_read_model", "validate_artefact_model"]


def _finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _nonneg_int(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 0
    try:
        return math.isfinite(value) and int(value) == value and value >= 0
    except (TypeError, ValueError):
        return False


def validate_read_model(reads: Any) -> None:
    """Validate all read-generating parameters (shared by ReadModel and SimulationReadsSection)."""

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise SettingsError(message)

    require(
        _finite(reads.injected_outlier_rate) and 0 <= reads.injected_outlier_rate < 0.5,
        "injected_outlier_rate must be in [0, 0.5)",
    )
    require(_finite(reads.allele_misread) and 0 <= reads.allele_misread < 0.5, "allele_misread must be in [0, 0.5)")
    require(
        reads.injected_outlier_pattern in ("uniform", "heterogeneous", "clustered", "misspecified", "stretch"),
        "injected_outlier_pattern must be uniform, heterogeneous, clustered, misspecified or stretch",
    )
    require(
        not (reads.injected_outlier_pattern == "heterogeneous" and reads.injected_outlier_rate > 0.19),
        "heterogeneous injected_outlier_rate must be at most 0.19 (heavy samples at 10 r / 1.9)",
    )
    require(
        _finite(reads.error_rate) and 0 < reads.error_rate < 0.5,
        "generating error_rate must be between zero and 0.5",
    )
    require(
        _finite(reads.uncalled_base_probability) and 0 <= reads.uncalled_base_probability <= 1,
        "uncalled_base_probability must be in [0, 1]",
    )
    for name in (
        "depth_cv",
        "site_depth_cv",
        "region_depth_cv",
        "count_dispersion",
        "long_read_length_sigma",
        "read_quality_sd",
        "context_factor",
    ):
        value = getattr(reads, name)
        require(_finite(value) and value >= 0, f"{name} must be finite and nonnegative")
    for name in (
        "read_length_bp",
        "site_depth_window_bp",
        "site_loss_fine_window_bp",
        "region_depth_window_bp",
        "reference_bias_window_bp",
        "chimera_min_segment_bp",
        "exogenous_window_bp",
    ):
        require(_nonneg_int(getattr(reads, name)), f"{name} must be a nonnegative integer")
    require(
        _finite(reads.site_loss_fraction) and 0 <= reads.site_loss_fraction < 1,
        "site_loss_fraction must be in [0, 1)",
    )
    require(
        _finite(reads.site_loss_fine_fraction) and 0 <= reads.site_loss_fine_fraction < 1,
        "site_loss_fine_fraction must be in [0, 1)",
    )
    require(
        not reads.site_loss_fine_fraction or reads.site_loss_fine_window_bp > 0,
        "positive site_loss_fine_fraction requires positive site_loss_fine_window_bp",
    )
    require(
        not reads.region_depth_cv or reads.region_depth_window_bp > 0,
        "positive region_depth_cv requires positive region_depth_window_bp",
    )
    require(
        _finite(reads.heterozygote_alt_probability) and 0 < reads.heterozygote_alt_probability < 1,
        "heterozygote_alt_probability must be in (0, 1)",
    )
    with_reads = bool(reads.read_length_bp or reads.long_read_mean_bp)
    require(not with_reads or reads.heterozygote_alt_probability == 0.5, generating.HETEROZYGOTE_BALANCE_WITH_READS)
    require(_finite(reads.dropout_fraction) and 0 <= reads.dropout_fraction < 1, "dropout_fraction must be in [0, 1)")
    if reads.read_length_bp:
        require(
            _finite(reads.fragment_mean_bp)
            and reads.fragment_mean_bp > 0
            and _finite(reads.fragment_sd_bp)
            and reads.fragment_sd_bp >= 0,
            "fragment length mean must be positive and its sd nonnegative",
        )
    require(
        _finite(reads.long_read_mean_bp) and reads.long_read_mean_bp >= 0,
        "long_read_mean_bp must be finite and nonnegative",
    )
    require(
        not (reads.long_read_mean_bp and reads.read_length_bp),
        "long_read_mean_bp and read_length_bp select different samplers; set one",
    )
    require(
        not (reads.long_read_mean_bp and reads.uncalled_base_probability),
        "uncalled_base_probability applies only to the paired-end and independent-site samplers",
    )
    require(
        not reads.long_read_mean_bp or reads.long_read_mean_bp >= generating.LONG_READ_MIN_BP,
        f"long_read_mean_bp must be at least {generating.LONG_READ_MIN_BP} bp",
    )
    require(
        _finite(reads.read_quality_mean)
        and generating.READ_QUALITY_MIN <= reads.read_quality_mean <= generating.READ_QUALITY_MAX,
        f"read_quality_mean must be between {generating.READ_QUALITY_MIN} and {generating.READ_QUALITY_MAX}",
    )
    for name in ("substitution_share", "context_sites", "context_convert"):
        value = getattr(reads, name)
        require(_finite(value) and 0 <= value <= 1, f"{name} must be between zero and one")
    require(
        _finite(reads.reference_bias) and reads.reference_bias >= 0,
        "reference_bias must be finite and nonnegative",
    )
    require(
        _finite(reads.reference_bias_power) and reads.reference_bias_power > 0,
        "reference_bias_power must be finite and positive",
    )
    require(
        _finite(reads.reference_pull) and 0 <= reads.reference_pull <= 1,
        "reference_pull must be between zero and one",
    )
    require(
        _finite(reads.foreign_read_share) and 0 <= reads.foreign_read_share < 1,
        "foreign_read_share must be in [0, 1)",
    )
    require(
        not reads.foreign_read_share or with_reads,
        "foreign_read_share needs reads (read_length_bp or long_read_mean_bp): independent "
        "sites have no molecules to misassign; use contamination_* for a contaminated library",
    )
    require(
        _finite(reads.contamination_share) and 0 <= reads.contamination_share <= generating.CONTAMINATION_SHARE_LIMIT,
        "contamination_share must be in [0, 1]",
    )
    require(
        _finite(reads.contamination_sample_fraction) and 0 <= reads.contamination_sample_fraction <= 1,
        "contamination_sample_fraction must be between zero and one",
    )
    require(
        len(reads.contamination_shares) == len(reads.contamination_samples)
        and (not reads.contamination_donors or len(reads.contamination_donors) == len(reads.contamination_samples)),
        "contamination_shares (and contamination_donors, when given) must list one value per "
        "contamination_samples entry",
    )
    require(
        all(_finite(s) and 0 < s <= 1 for s in reads.contamination_shares),
        "contamination_shares must be in (0, 1]",
    )
    require(
        len(set(reads.contamination_samples)) == len(reads.contamination_samples),
        "contamination_samples must not repeat a sample",
    )
    require(
        not any(d == s for s, d in zip(reads.contamination_samples, reads.contamination_donors, strict=False)),
        "a contaminated sample cannot be its own donor",
    )
    require(
        not (reads.contamination_samples and reads.contamination_share),
        "set either contamination_samples (an explicit list) or contamination_share (a law)",
    )
    require(
        _finite(reads.library_error_sigma) and 0 <= reads.library_error_sigma <= 3,
        "library_error_sigma must be in [0, 3]",
    )
    require(
        _finite(reads.duplicate_rate) and 0 <= reads.duplicate_rate < generating.DUPLICATE_RATE_LIMIT,
        "duplicate_rate must be in [0, 0.9)",
    )
    require(
        not reads.duplicate_rate or bool(reads.read_length_bp),
        "duplicate_rate needs paired-end reads (read_length_bp): PCR-free long-read libraries "
        "carry few duplicates, and independent sites have no molecules",
    )
    require(
        _finite(reads.chimera_share)
        and 0 <= reads.chimera_share < 1
        and _finite(reads.chimera_mismap_share)
        and 0 <= reads.chimera_mismap_share <= 1,
        "chimera_share must be in [0, 1) and chimera_mismap_share in [0, 1]",
    )
    require(
        not reads.chimera_share or bool(reads.long_read_mean_bp),
        "chimera_share applies to long reads (long_read_mean_bp)",
    )
    require(
        _finite(reads.exogenous_read_share) and 0 <= reads.exogenous_read_share < 0.5,
        "exogenous_read_share must be in [0, 0.5)",
    )
    for name in ("exogenous_sample_fraction", "exogenous_window_fraction", "exogenous_alt_probability"):
        value = getattr(reads, name)
        require(_finite(value) and 0 <= value <= 1, f"{name} must be between zero and one")
    require(
        not reads.exogenous_read_share or (reads.exogenous_window_fraction > 0 and reads.exogenous_window_bp > 0),
        "exogenous_read_share needs positive exogenous_window_fraction and exogenous_window_bp",
    )
    require(
        not reads.reference_bias or with_reads,
        "reference_bias needs reads: set read_length_bp or long_read_mean_bp",
    )
    require(
        not (reads.long_read_mean_bp and reads.reference_bias) or reads.reference_bias_window_bp > 0,
        "positive reference_bias with long reads requires positive reference_bias_window_bp",
    )
    require(
        not (reads.read_length_bp and reads.reference_bias_window_bp),
        "reference_bias_window_bp applies to long reads only: a paired-end mate's ALT count is taken over "
        "the mate itself",
    )


def validate_artefact_model(artefacts: Any, *, validate_regions: bool = True) -> None:
    """Validate call-set artefact parameters (shared by ArtefactModel and SimulationArtefactsSection)."""

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise SettingsError(message)

    require(isinstance(artefacts.enabled, bool), "artefact enabled must be a boolean")
    for name in (
        "hard_sites",
        "hard_miss",
        "stretch_cover",
        "stretch_miss",
        "miss",
        "systematic_sites",
        "systematic_lo",
        "systematic_hi",
    ):
        value = getattr(artefacts, name)
        require(_finite(value) and 0 <= value <= 1, f"artefact {name} must be between zero and one")
    require(
        _finite(artefacts.balance_dispersion) and 0 <= artefacts.balance_dispersion < 1,
        "artefact balance_dispersion must be in [0, 1)",
    )
    require(
        _finite(artefacts.miss_sample_cv) and artefacts.miss_sample_cv >= 0,
        "artefact miss_sample_cv must be finite and nonnegative",
    )
    require(
        _finite(artefacts.hom_alt_miss_factor) and 0 <= artefacts.hom_alt_miss_factor <= 1,
        "artefact hom_alt_miss_factor must be between zero and one",
    )
    require(
        _finite(artefacts.block_band) and artefacts.block_band > 0,
        "artefact block_band must be finite and positive",
    )
    require(
        _finite(artefacts.stretch_sites) and artefacts.stretch_sites >= 1,
        "artefact stretch_sites must be a finite mean of at least one site",
    )
    if artefacts.stretch_cover:
        require(
            artefacts.stretch_cover < 1
            and artefacts.stretch_sites * (1 - artefacts.stretch_cover) / artefacts.stretch_cover >= 1,
            "artefact stretch_cover and stretch_sites require a geometric gap mean >= 1",
        )
    require(artefacts.systematic_lo <= artefacts.systematic_hi, "artefact systematic_lo must not exceed systematic_hi")
    if validate_regions:
        regions = []
        for region in artefacts.regions:
            if isinstance(region, tuple):
                contig, start, end, factor = region
            else:
                contig, start, end, factor = region.contig, region.start, region.end, region.factor
            require(
                isinstance(contig, str)
                and bool(contig)
                and _nonneg_int(start)
                and _nonneg_int(end)
                and start < end
                and _finite(factor)
                and factor >= 0,
                "artefact region needs a contig, 0 <= start < end and nonnegative factor",
            )
            regions.append((contig, int(start), int(end)))
        regions.sort()
        require(
            all(a[0] != b[0] or a[2] <= b[1] for a, b in zip(regions, regions[1:], strict=False)),
            "artefact regions on the same contig must not overlap",
        )
