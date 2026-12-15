"""Relatedness family calls and their measured fit summaries.

Only record definitions live here: no relatedness estimation, canonicalisation or storage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .roles import freeze_record_arrays, record_field, schema_field


@dataclass(frozen=True)
class RecombinationRateEstimate:
    """The genome-wide recombination rate estimated from full-sib families, its gate and the working-map decision.

    One fixed rate in cM/Mb for the whole genome; per-chromosome values are diagnostics and never enter a map.
    Family rows (R) cover every relatedness family of at least two members, in family order. ``decision`` is
    ``adopted`` (the fallback rate of the working map, on contigs without a map file and beyond every file's knots,
    is ``working_rate_cm_per_mb``, which then differs from the supplied rate; only with rate_estimate = adopt) or
    ``kept`` (the supplied map is the working map). ``map_free_contigs``: the contigs the estimate is fitted on when
    some contigs have map files (a fully file-covered genome is fitted on every contig, as a diagnostic). NaN marks an estimate or interval that does not exist.
    """

    estimate_cm_per_mb: float = record_field("diagnostic", units="cM/Mb")
    interval_low_cm_per_mb: float = record_field("diagnostic", units="cM/Mb")
    interval_high_cm_per_mb: float = record_field("diagnostic", units="cM/Mb")
    interval_kind: str = record_field("diagnostic")
    meioses: int = record_field("diagnostic", units="count")
    determined_sites: float = record_field("diagnostic", units="site")
    error_rate: float = record_field("diagnostic", units="share")
    artefact_rate_per_mb: float = record_field("diagnostic", units="1/Mb")
    artefact_length_kb: float = record_field("diagnostic", units="kb")
    at_grid_edge: bool = record_field("diagnostic")
    contigs: tuple[str, ...] = record_field("obs")
    per_chromosome_cm_per_mb: NDArray[np.float64] = record_field("diagnostic", units="cM/Mb")
    family: NDArray[np.int64] = record_field("diagnostic")
    family_members: NDArray[np.int64] = record_field("diagnostic", units="count")
    family_model: tuple[str, ...] = record_field("diagnostic")
    family_pairs: NDArray[np.int64] = record_field("diagnostic", units="count")
    family_sites: NDArray[np.float64] = record_field("diagnostic", units="site")
    family_estimate_cm_per_mb: NDArray[np.float64] = record_field("diagnostic", units="cM/Mb")
    family_status: tuple[str, ...] = record_field("diagnostic")
    family_inconsistency: NDArray[np.float64] = record_field("diagnostic", units="nats")
    gate_passed: bool = record_field("call")
    gate_reason: str = record_field("diagnostic")
    supplied_rate_cm_per_mb: float = record_field("obs", units="cM/Mb")
    rate_estimate: str = record_field("obs")
    map_free_contigs: tuple[str, ...] = record_field("obs")
    decision: str = record_field("call")
    decision_reason: str = record_field("diagnostic")
    working_rate_cm_per_mb: float = record_field("call", units="cM/Mb")
    warning: str = record_field("report")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class SourceStructure:
    """The two-source ancestry model fitted before the family fit (rl21); absent with one source population.

    ``sample_shares`` [N, 3]: each sample's estimated shares of the ancestry states (both homologues from source
    A, one from each, both from B; which source is called A is arbitrary). ``shares`` [T]: the homologue types'
    shares of source B; ``classes`` [K, 2]: each latent-parent class's two types. ``slot_class`` [F, 2]: the most
    probable class of each family's latent slots under the family's class posterior (-1 for a sequenced slot),
    ``slot_class_probability`` [F] that class pair's posterior probability. ``differentiated_fraction``: the share
    of family sites whose source frequencies differ by more than the reporting bound (a description; no site is
    removed). ``loglik``: the fit's log likelihood on its ``fit_sites`` sites after ``iterations`` EM iterations;
    ``start_spread``: the largest difference between the seeded starts' log likelihoods (0 when they agree).
    ``strong_fraction``: the share of family sites that are strongly differentiated between the sources, and
    ``depth``: the cohort's estimated reads per family site and sample; ``warnings``: the texts raised from them
    (the cohort does not look like a two-source cross or its sources are not identified; the depth is below what
    the setting was validated at), reported in the run log and the report. No result depends on them.
    """

    populations: int = record_field("obs", units="count")
    shares: tuple[float, ...] = record_field("obs", units="share")
    classes: NDArray[np.int64] = record_field("obs")
    sample_shares: NDArray[np.float64] = record_field("call", units="share")
    slot_class: NDArray[np.int64] = record_field("diagnostic")
    slot_class_probability: NDArray[np.float64] = record_field("diagnostic", units="probability")
    differentiated_fraction: float = record_field("diagnostic", units="share")
    fit_sites: int = record_field("diagnostic", units="site")
    loglik: float = record_field("diagnostic", units="nats")
    start_spread: float = record_field("diagnostic", units="nats")
    iterations: int = record_field("state", units="count")
    strong_fraction: float = record_field("diagnostic", units="share", default=float("nan"))
    depth: float = record_field("diagnostic", units="reads", default=float("nan"))
    warnings: tuple[str, ...] = record_field("report", default=())

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class RelatednessFamilies:
    """Full-sib families with aligned parent-slot/support and half-sib tables.

    Families are numbered by smallest member; half_sib and gains share one sorted
    row order. ``parents`` holds sequenced slot samples whose genotypes serve the family model as a parent's
    would. A slot sample may be a parent, child (the two directions tie for a one-member family), sib or another
    close relative. Parent calls, direction and their support belong to the pedigree stage.
    NaN slot support denotes a latent slot, and search_margin may be
    NaN when the alternate search was not measured. Canonicalisation is RL1 science.
    member_support / parent_support (FamilySupport, ParentSlot*Support): Morgan-weighted shares of the
    ``support_units`` pooled 1-Morgan units of the family sites' working map (DESIGN_417 D5).
    ``rate`` is the genome-wide recombination-rate estimate from these families (rl20); records built outside the
    relatedness stage may omit it. ``sources`` is the ancestry model of a cohort declared to descend from two source
    populations (rl21), None with one.
    """

    schema: int = schema_field(3)
    sample_ids: tuple[str, ...] = record_field("obs")
    contigs: tuple[str, ...] = record_field("obs")
    family: NDArray[np.int64] = record_field("call")
    parents: NDArray[np.int64] = record_field("call")
    member_support: NDArray[np.float64] = record_field("call", units="share")
    parent_support: NDArray[np.float64] = record_field("call", units="share")
    half_sib: NDArray[np.int64] = record_field("call")
    half_sib_gain: NDArray[np.float64] = record_field("call", units="nats")
    loglik: float = record_field("diagnostic", units="nats")
    sweeps: int = record_field("state", units="count")
    converged: bool = record_field("state")
    family_sites: int = record_field("diagnostic", units="site")
    chromosome_sites: tuple[int, ...] = record_field("diagnostic", units="site")
    support_units: int = record_field("diagnostic", default=0)
    search: str = record_field("state", default="")
    search_margin: float = record_field("diagnostic", units="nats", default=float("nan"))
    # B3 per contig (ADVICE2 17.3): the stride is a named compute exception, spaced by the read-sharing range only when
    # resolved; beside the status, the reach of the curve the consumers read and the strided sites' median spacing,
    # so a reader sees whether the stride covers it (empty for records built outside the relatedness stage)
    read_sharing_status: tuple[str, ...] = record_field("diagnostic", default=())
    read_sharing_reach_bp: tuple[int, ...] = record_field("diagnostic", units="bp", default=())
    site_spacing_bp: tuple[float, ...] = record_field("diagnostic", units="bp", default=())
    rate: RecombinationRateEstimate | None = record_field("diagnostic", default=None)
    sources: SourceStructure | None = record_field("diagnostic", default=None)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)
