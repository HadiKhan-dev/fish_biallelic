"""Immutable observation-model evidence and typed quality/calibration decisions.

Counts and raw likelihoods keep their values in the founder view; consumers must
consult observed or materialise neutral cells. The sample axis is canonical run
order. No model fitting, I/O, memory reservation, logging or environment access.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, is_dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..core.errors import InputError
from ..core.ties import TieCounts
from .likelihoods import CodedLikelihoods, LikelihoodView, founder_likelihoods
from .observations import PairArray
from .roles import freeze_record_arrays, frozen_array, record_field, schema_field

if TYPE_CHECKING:
    from ..science.evidence.quality.parameters import SampleQualityParameters


def _default_sample_quality_parameters() -> SampleQualityParameters:
    from ..science.evidence.quality.parameters import SampleQualityParameters

    return SampleQualityParameters()


@dataclass(frozen=True)
class ContigEvidence:
    """One contig's evidence (record ``evidence``): the stage boundary every later stage reads.

    contig, sample_ids: as in :class:`ContigReads` (N samples).
    positions: int64[L] sites kept by the site-quality filter (all input sites when the filter is
        off or not applied), strictly increasing.
    counts: dense int32[N, L, 2] or a pair-backed source of the same exact REF/ALT
        read depths at these sites, or None when the record was
        loaded without them (``evidence.records.load(..., counts=False)``; most stages need only
        likelihoods and the observation mask).
    likelihoods: dense float64[N, L, 3] or CodedLikelihoods with that logical shape.
        Explicit gathers return identical float64 P(reads | genotype g) under the contig's
        fitted read model (fixed binomial when calibration falls back), normalised over g;
        zero depth is exactly (1/3, 1/3, 1/3). No genotype prior or implicit ndarray
        conversion is applied. Evidence-v2 stores automatic per-sample codebooks only
        when exact table + codes and maps beat the joint 33-byte dense cell; other samples remain dense.
    observed: dense bool[N, L] or a pair-backed positive-depth source (REF + ALT > 0).
        Coded samples reconstruct counts and flags from the same pairs/codes as GL;
        only dense fallback rows retain separate count and mask arrays.
    discovery_sites: bool[L] sites the discovery search uses: total depth over all N samples at
        least ``DiscoverySiteRule.minimum_total_depth`` (5) reads, whatever the cohort size
        (``evidence.config.DiscoverySiteRule``; base loader ``keep_flags``).
    founder_weights: float64[N] clean fractions for founder estimation on this contig.
    founder_excluded: bool[N] samples with zero clean weight. Founder construction sees them
        unobserved (:meth:`founder_view`). The reported QC flag is a separate decision.
    site_information: float64[L] empirical genotype mutual information per active founder-view
        sample (nats) at every site (exact 0 on monomorphs, fixed-het paralogs, unobserved or
        uniform-GL sites, and non-discovery sites; bitwise 0/1 REF/ALT swap invariant). Discovery
        blocks are partitioned downstream from ``(positions, genetic_map, site_information,
        discovery_sites)`` rather than stored on evidence.
    """

    schema: int = schema_field(6)
    payload_identity: str = record_field("obs", kw_only=True)
    contig: str = record_field("obs")
    sample_ids: tuple[str, ...] = record_field("obs")
    positions: NDArray[np.int64] = record_field("obs", units="bp")
    counts: NDArray[np.int32] | PairArray | None = record_field("obs", units="reads")
    likelihoods: NDArray[np.float64] | CodedLikelihoods | LikelihoodView = record_field("evidence", units="probability")
    observed: NDArray[np.bool_] | PairArray = record_field("evidence")
    discovery_sites: NDArray[np.bool_] = record_field("state")
    founder_excluded: NDArray[np.bool_] = record_field("state")
    site_information: NDArray[np.float64] = record_field("evidence", units="nats")
    founder_weights: NDArray[np.float64] | None = record_field("state", units="probability", default=None, kw_only=True)
    cohort_frequencies: NDArray[np.float64] | None = record_field(
        "state",
        units="probability",
        default=None,
        kw_only=True,
    )
    """Full founder-view genotype frequencies for the relatedness allele-frequency prior."""
    loo_frequencies: NDArray[np.float32] | None = record_field("state", units="probability", default=None, kw_only=True)
    """Exact evidence redraw laws, storing the homozygote probabilities for each sample and site."""

    search_alleles_reversed: bool = record_field("obs", default=False, kw_only=True)
    """Whether the contig's first distinct nucleotide pair is in descending order in the source coding."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_ids", tuple(map(str, self.sample_ids)))
        object.__setattr__(self, "positions", frozen_array(self.positions, np.int64))
        if self.counts is not None and not isinstance(self.counts, PairArray):
            object.__setattr__(self, "counts", frozen_array(self.counts, np.int32))
        if not isinstance(self.likelihoods, (CodedLikelihoods, LikelihoodView)):
            object.__setattr__(self, "likelihoods", frozen_array(self.likelihoods, np.float64))
        if not isinstance(self.observed, PairArray):
            object.__setattr__(self, "observed", frozen_array(self.observed, np.bool_))
        object.__setattr__(self, "discovery_sites", frozen_array(self.discovery_sites, np.bool_))
        object.__setattr__(self, "founder_excluded", frozen_array(self.founder_excluded, np.bool_))
        clean = np.ones(len(self.sample_ids)) if self.founder_weights is None else self.founder_weights
        clean = np.where(self.founder_excluded, 0.0, clean)
        object.__setattr__(self, "founder_weights", frozen_array(clean, np.float64))
        info = np.asarray(self.site_information, np.float64)
        if info.shape != (len(self.positions),):
            raise ValueError(f"site_information must have shape ({len(self.positions)},); got {info.shape}")
        object.__setattr__(self, "site_information", frozen_array(info, np.float64))
        if self.cohort_frequencies is not None:
            object.__setattr__(self, "cohort_frequencies", frozen_array(self.cohort_frequencies, np.float64))
        if self.loo_frequencies is not None:
            object.__setattr__(self, "loo_frequencies", frozen_array(self.loo_frequencies, np.float32))

    @property
    def n_samples(self) -> int:
        return len(self.sample_ids)

    @property
    def n_sites(self) -> int:
        return len(self.positions)

    def founder_view(self) -> ContigEvidence:
        """Founder construction's missing-data view (discovery through founder refit).

        Excluded rows have no observations. Immutable counts and likelihoods are shared:
        consumers must mask unobserved cells before reading them, or materialise their
        neutral values (zero counts, likelihoods 1/3) in the block/view they already copy.
        Partially clean rows get a lazy mixture with a flat likelihood on each gather.
        Site axis, discovery sites and site_information are unchanged.
        """
        gl = founder_likelihoods(self.likelihoods, self.founder_weights)
        if not self.founder_excluded.any():
            return self if gl is self.likelihoods else replace(self, likelihoods=gl)
        if isinstance(self.observed, PairArray):
            excluded = self.founder_excluded
            if self.observed.excluded is not None:
                excluded = excluded | self.observed.excluded
            return replace(self, likelihoods=gl, observed=replace(self.observed, excluded=excluded))
        observed = np.array(self.observed, copy=True)
        observed[self.founder_excluded] = False
        return replace(self, likelihoods=gl, observed=observed)


@dataclass(frozen=True)
class FixedFitDetails:
    """Fixed fallback observation-model error; no fitted candidate."""

    error: float = record_field("state", units="probability")


@dataclass(frozen=True)
class SharedStart:
    """One shared-model start; None fields were not reached after a recorded failure."""

    initial: tuple[float, ...] = record_field("state")
    em_log_likelihood: float | None = record_field("state", units="nats", default=None)
    em_iterations: int | None = record_field("state", default=None)
    train_log_likelihood: float | None = record_field("state", units="nats", default=None)
    polish_iterations: int | None = record_field("state", default=None)
    polish_converged: bool | None = record_field("state", default=None)
    polish_termination: str | None = record_field("state", default=None)
    failure: str | None = record_field("state", default=None)
    phase: str | None = record_field("state", default=None)
    em_vector: tuple[float, ...] | None = record_field("state", default=None)
    vector: tuple[float, ...] | None = record_field("state", default=None)


@dataclass(frozen=True)
class SharedDistance:
    """Relative parameter distances with both indices on the original attempted-start axis."""

    first: int = record_field("state")
    second: int = record_field("state")
    shared: float = record_field("state")
    nuisance: float = record_field("state")


@dataclass(frozen=True)
class SharedFitDiagnostics:
    """All indices, including best_successful_start, refer to starts in attempted order.

    successful_start_indices maps the compact stationary_starts axis onto that axis.
    """

    starts: tuple[SharedStart, ...] = record_field("state")
    pairwise_distances: tuple[SharedDistance, ...] = record_field("state")
    reason: str | None = record_field("state", default=None)
    successful_start_indices: tuple[int, ...] = record_field("state", default=())
    best_successful_start: int | None = record_field("state", default=None)
    likelihood_tie_nats: float | None = record_field("state", units="nats", default=None)


@dataclass(frozen=True)
class StationaryStart:
    """One successfully polished shared-model endpoint."""

    train_log_likelihood: float = record_field("state", units="nats")
    em_iterations: int = record_field("state")
    polish_iterations: int = record_field("state")
    polish_converged: bool = record_field("state")
    polish_termination: str = record_field("state")
    gradient_max: float = record_field("state")


@dataclass(frozen=True)
class SharedFitDetails:
    """Shared-binomial fit endpoints, distances, warnings and fallbacks.

    fit_diagnostics records every start and distance, including successful fits
    without warnings. Producers supply these operands explicitly; the empty default
    represents absent diagnostics. shared_fit_diagnostics retains warning/fallback evidence.
    """

    message: str = record_field("diagnostic")
    iterations: int = record_field("diagnostic")
    train_log_likelihood: float = record_field("state", units="nats")
    failed_starts: tuple[str, ...] = record_field("state")
    starts_in_band: int = record_field("report")
    stationary_relative_distance: float = record_field("report")
    stationary_shared_relative_distance: float = record_field("report")
    stationary_nuisance_relative_distance: float = record_field("report")
    stationary_shared_resolution: float = record_field("report")
    stationary_nuisance_resolution: float = record_field("report")
    stationary_representative: str = record_field("report")
    stationary_sample_order: str = record_field("report")
    stationary_starts: tuple[StationaryStart, ...] = record_field("state")
    fit_diagnostics: SharedFitDiagnostics = record_field(
        "state",
        kw_only=True,
        default_factory=lambda: SharedFitDiagnostics(starts=(), pairwise_distances=()),
    )
    shared_fit_warning: str | None = record_field("state", default=None)
    shared_fit_diagnostics: SharedFitDiagnostics | None = record_field("state", default=None)
    # Exact genotype support during training and prediction. Finite logits initialise interior fits.
    boundary: str | None = record_field("state", default=None)


@dataclass(frozen=True)
class PooledFitDetails:
    """Sample-binomial empirical Bayes fit; hyperparameters affect held-out scores."""

    sample_fit_failures: int = record_field("state")
    polish_failures: int = record_field("state")
    hyper_mean: NDArray[np.float64] = record_field("state")
    hyper_variance: NDArray[np.float64] = record_field("state")
    identifiable_sample_effects: tuple[int, int] = record_field("report")
    approximation: str = record_field("report")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class JointFitDetails:
    """Joint sample fit and shared heterozygote concentration."""

    hyper_mean: NDArray[np.float64] = record_field("state")
    hyper_variance: NDArray[np.float64] = record_field("state")
    polish_steps: int = record_field("state")
    polish_converged: bool | None = record_field("state")
    polish_shift: float = record_field("report")
    message: str = record_field("diagnostic")
    iterations: int = record_field("diagnostic")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class ReadModelFit:
    """One fitted observation model of a contig's N samples.

    error_logit, balance_logit: float64[N]; e = expit(error_logit) is the homozygote error
    (REF/REF reads ALT with mean e, ALT/ALT reads REF with mean e), balance = expit(balance_logit)
    places the heterozygote ALT mean q = e + (1 - 2e) balance between e and 1 - e (homozygotes
    are binomial). log_concentration: shared heterozygote log kappa (beta-binomial
    heterozygotes), None for binomial heterozygotes. mixing: float64[N, 2] genotype-mixture logits
    relative to genotype 2 (training nuisances; never a genotype prior). success: the optimiser's
    own convergence flag (a diagnostic; selection does not use it). details: JSON-compatible fit
    diagnostics.
    """

    name: str = record_field("call")
    error_logit: NDArray[np.float64] = record_field("state", units="logit")
    balance_logit: NDArray[np.float64] = record_field("state", units="logit")
    log_concentration: float | None = record_field("state")
    mixing: NDArray[np.float64] = record_field("state", units="logit")
    success: bool = record_field("diagnostic")
    details: FixedFitDetails | SharedFitDetails | PooledFitDetails | JointFitDetails = record_field("state")

    @property
    def n_samples(self) -> int:
        return len(self.error_logit)

    @property
    def heterozygote_inverse_concentration(self) -> float:
        if self.log_concentration is None:
            return 0.0
        with np.errstate(over="ignore"):
            return float(np.exp(-self.log_concentration))

    def local(self) -> np.ndarray:
        """float64[N, 4]: error logit, balance logit, mixing logit 0, mixing logit 1."""
        return np.column_stack((self.error_logit, self.balance_logit, self.mixing))

    def error_and_heterozygote(self) -> tuple[np.ndarray, np.ndarray]:
        """(e, q) per sample: the homozygote error and heterozygote ALT mean."""
        def _expit(values: np.ndarray) -> np.ndarray:
            x = np.asarray(values, dtype=np.float64)
            pos = x >= 0.0
            out = np.empty_like(x)
            out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
            ex = np.exp(x[~pos])
            out[~pos] = ex / (1.0 + ex)
            return out

        error = _expit(self.error_logit)
        balance = _expit(self.balance_logit)
        return (error, error + (1.0 - 2.0 * error) * balance)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class ReadModelComparison:
    """A held-out comparison; accepted is the released model-choice call."""

    candidate: str = record_field("report")
    against: str = record_field("report")
    gain: float = record_field("report", units="nats")
    standard_error: float = record_field("report", units="nats")
    blocks: int = record_field("report")
    z: float = record_field("report")
    accepted: bool = record_field("call")

    exposure: float = record_field("report", units="count")  # depth-weighted held-out cells
    largest_block_share: float = record_field("report", units="share")
    exposure_centred_error: float = record_field("report", units="nats")
    leave_one_out_flips: int = record_field("report", units="count")


@dataclass(frozen=True)
class ReadModelDecision:
    """Calibrated-model decision, including produced candidates and exact fallback reasons."""

    applied: bool = record_field("call")
    selected: str | None = record_field("call")
    fallback_reason: str | None = record_field("call")
    fold_observations: tuple[int, ...] = record_field("report", units="count")
    observations_used: int = record_field("report", units="count")
    high_depth_excluded: int = record_field("report", units="count")
    candidates: Mapping[str, ReadModelFit] = record_field("state", default_factory=dict)
    scores: Mapping[str, tuple[float, float | None]] = record_field("report", units="nats", default_factory=dict)
    complex_fit_failure: str | None = record_field("state", default=None)
    shared_fit_warning: str | None = record_field("state", default=None)
    shared_fit_diagnostics: SharedFitDiagnostics | None = record_field("state", default=None)
    comparisons: tuple[ReadModelComparison, ...] = record_field("report", default=())
    tie_events: TieCounts = record_field("diagnostic", default_factory=lambda: TieCounts(()))
    model: str = record_field("report", default="heldout-read-model-v8")


@dataclass(frozen=True)
class InheritedSegment:
    """A region of heterozygous-like near-private events of one (sample, partner) pair.

    sample, partner: sample-axis indices (partner -1: private to the sample). start, end: bp of the
    first and last event cell. events: fragment events; cells: every near-private cell of the pair
    in the region; minor_read_fraction (and the partner's, None when private).
    """

    sample: int = record_field("report")
    partner: int = record_field("report")
    start: int = record_field("report", units="bp")
    end: int = record_field("report", units="bp")
    events: float = record_field("report")
    cells: int = record_field("report")
    minor_read_fraction: float = record_field("report")
    partner_minor_read_fraction: float | None = record_field("report")


@dataclass(frozen=True)
class SampleQualityDecision:
    """One contig's quality exclusion over the analysed samples (arrays of length N).

    applied: the QC could run (else ``reason``; nothing is flagged). flagged bool[N].
    Per sample (NaN where undefined): lrt (T, the likelihood-ratio statistic of H1 against H0 with the artefact
    components), foreign_fraction (a at the maximum with positive foreign share), foreign_share (c at the maximum),
    heterozygote_fit (the own-heterozygote ALT
    mean at the null maximum), heterozygote_dispersion (its rho), error_fit (the mean error rate of the null's fitted
    error distribution), artefact_share (the share of eligible-cell weight the null assigns to local artefacts) and
    artefact_peak (the null's largest regional artefact share pi_R), and model-based 80% power read fractions
    detection_limit_same_population and detection_limit_divergent (each with a cap flag). c_pop is the contig
    median private-carrier share used for a same-population donor. Counts: observed_cells,
    eligible_cells, eligible_windows (the sum of the composite
    weights), minor_cells (eligible cells with a minor read), near_private_cells. Scalars: error_rate (e),
    heterozygote_balance (h0), balance_interval ([h_lo, h_hi]) and balance_reason (r4's reason when the interval was
    widened, else None), significance_threshold (u_N), minimum_fraction (a_min), fraction_ceiling (a_hi),
    carrier_level (q / (N - 1)), artefact_regions (the regions actually cut); None when not applied.
    """

    applied: bool = record_field("report")
    reason: str | None = record_field("report")
    passing_sites: int = record_field("report")
    heterozygote_balance: float = record_field("report")
    balance_interval: tuple[float, float] = record_field("state")
    balance_reason: str | None = record_field("report")
    error_rate: float = record_field("report")
    flagged: NDArray[np.bool_] = record_field("call")
    lrt: NDArray[np.float64] = record_field("report", units="nats")
    foreign_fraction: NDArray[np.float64] = record_field("report")
    foreign_share: NDArray[np.float64] = record_field("report")
    heterozygote_fit: NDArray[np.float64] = record_field("report")
    heterozygote_dispersion: NDArray[np.float64] = record_field("report")
    error_fit: NDArray[np.float64] = record_field("report")
    artefact_share: NDArray[np.float64] = record_field("report")
    artefact_peak: NDArray[np.float64] = record_field("report")
    detection_limit_same_population: NDArray[np.float64] = record_field("report")
    detection_limit_divergent: NDArray[np.float64] = record_field("report")
    detection_limit_same_population_capped: NDArray[np.bool_] = record_field("report")
    detection_limit_divergent_capped: NDArray[np.bool_] = record_field("report")
    c_pop: float | None = record_field("report")
    observed_cells: NDArray[np.int64] = record_field("report", units="count")
    eligible_cells: NDArray[np.int64] = record_field("report", units="count")
    eligible_windows: NDArray[np.float64] = record_field("report")
    minor_cells: NDArray[np.int64] = record_field("report", units="count")
    near_private_cells: NDArray[np.int64] = record_field("report", units="count")
    significance_threshold: float | None = record_field("report")
    minimum_fraction: float | None = record_field("report")
    fraction_ceiling: float | None = record_field("report")
    carrier_level: float | None = record_field("report")
    artefact_regions: int = record_field("report")
    segments: tuple[InheritedSegment, ...] = record_field("report", default=())
    config: Any = record_field("report", default_factory=_default_sample_quality_parameters)
    tie_events: TieCounts = record_field("diagnostic", default_factory=lambda: TieCounts(()))

    version: str = record_field("report", default="private-allele-artefact-mixture-qc-v7")

    def __post_init__(self) -> None:
        if isinstance(self.config, Mapping):
            from ..science.evidence.quality.parameters import SampleQualityParameters
            from .payload import from_payload

            object.__setattr__(self, "config", from_payload(SampleQualityParameters, self.config))
        elif (
            not is_dataclass(self.config)
            or isinstance(self.config, type)
            or type(self.config).__name__ != "SampleQualityParameters"
            or type(self.config).__module__ != "haplotype_reconstruction.science.evidence.quality.parameters"
        ):
            raise InputError("SampleQualityDecision.config must be SampleQualityParameters or a mapping")
        freeze_record_arrays(self)


@dataclass(frozen=True)
class DepthCore:
    """Persisted depth core and accepted window. Optional peak details are recorded only when supplied."""

    mode: float = record_field("report")
    sd_left: float = record_field("report")
    sd_right: float = record_field("report")
    core_weight: float = record_field("report")
    low: float = record_field("report")
    high: float = record_field("report")
    poisson_sd: float = record_field("report")
    peak_density: float | None = record_field("report", default=None)
    tied_mode: bool | None = record_field("report", default=None)
    bins: int | None = record_field("report", default=None)


@dataclass(frozen=True)
class HeterogeneityCore:
    """Fitted log-depth heterogeneity core, or explicit no-fit reason."""

    mode: float | None = record_field("report", default=None)
    sd_log_left: float | None = record_field("report", default=None)
    sd_log_right: float | None = record_field("report", default=None)
    high: float | None = record_field("report", default=None)
    core_weight: float | None = record_field("report", default=None)
    applied: bool | None = record_field("report", default=None)
    reason: str | None = record_field("report", default=None)


@dataclass(frozen=True)
class ErrorMSteps:
    """Counts of r3 Newton outcomes; omitted counters mean zero occurrences."""

    stationary: int = record_field("report", units="count", default=0)
    precision: int = record_field("report", units="count", default=0)
    line_search: int = record_field("report", units="count", default=0)
    iterations: int = record_field("report", units="count", default=0)
    worst_gradient: float = record_field("report", default=0.0)


@dataclass(frozen=True)
class ErrorMixture:
    """r3 mixture; eps0 is consumed by sample quality, with explicit no-fit status."""

    applied: bool = record_field("report")
    eps0: float | None = record_field("state", default=None)
    pi_clean: float | None = record_field("report", default=None)
    eps1: float | None = record_field("report", default=None)
    shape: float | None = record_field("report", default=None)
    iterations: int | None = record_field("report", default=None)
    m_steps: ErrorMSteps | None = record_field("report", default=None)
    heterozygote_leakage: float | None = record_field("report", default=None)
    clean_leakage: float | None = record_field("report", default=None)
    reason: str | None = record_field("report", default=None)


@dataclass(frozen=True)
class BalanceStart:
    """One r4 start including certification and deterministic winner operands."""

    start: tuple[float, ...] = record_field("state")
    parameters: tuple[float, ...] = record_field("state")
    objective: float = record_field("state")
    projected_gradient: float = record_field("state")
    converged: bool = record_field("state")
    retries: int = record_field("state")
    polish_iterations: int = record_field("state")
    minimum_curvature: float | None = record_field("state")
    optimizer_success: bool = record_field("diagnostic")
    message: str = record_field("diagnostic")
    iterations: int = record_field("diagnostic")


@dataclass(frozen=True)
class BalanceMixture:
    """r4 mixture and explicit no-fit/ambiguous class-label state."""

    applied: bool = record_field("report")
    h0: float = record_field("state", units="probability")
    artefact_mean: float | None = record_field("state", units="probability", default=None)
    reason: str | None = record_field("state", default=None)
    model: str | None = record_field("report", default=None)
    h0_source: str | None = record_field("report", default=None)
    pi_clean: float | None = record_field("report", default=None)
    clean_inverse_concentration: float | None = record_field("report", default=None)
    clean_sd: float | None = record_field("report", default=None)
    artefact_inverse_concentration: float | None = record_field("report", default=None)
    artefact_sd: float | None = record_field("report", default=None)
    binomial_sd_at_median_reads: float | None = record_field("report", default=None)
    separation_scale: float | None = record_field("report", default=None)
    objective: float | None = record_field("report", default=None)
    projected_gradient: float | None = record_field("report", default=None)
    clean_binomial: bool | None = record_field("report", default=None)
    artefact_binomial: bool | None = record_field("report", default=None)
    clean_concentration: float | None = record_field("report", default=None)
    artefact_concentration: float | None = record_field("report", default=None)
    starts: tuple[BalanceStart, ...] = record_field("state", default=())


@dataclass(frozen=True)
class SiteQualityFit:
    """Fitted site-quality records; absent fits remain None, never invented estimates."""

    records: int | None = record_field("report", default=None)
    samples: int | None = record_field("report", default=None)
    snp: int | None = record_field("report", default=None)
    depth: DepthCore | None = record_field("report", default=None)
    heterogeneity: HeterogeneityCore | None = record_field("report", default=None)
    error: ErrorMixture | None = record_field("state", default=None)
    balance: BalanceMixture | None = record_field("state", default=None)
    tie_events: TieCounts = record_field("diagnostic", default_factory=lambda: TieCounts(()))


@dataclass(frozen=True)
class SiteQualityDecision:
    """Site removal decisions on the input site axis; sample QC is stored separately."""

    enabled: bool = record_field("call")
    applied: bool = record_field("call")
    reason: str | None = record_field("call")
    kept: NDArray[np.bool_] = record_field("call")
    rule_bits: NDArray[np.uint8] | None = record_field("call", default=None)
    applied_rules: tuple[str, ...] = record_field("call", default=())
    flagged: Mapping[str, int] = record_field("report", default_factory=dict)
    removed_only_by: Mapping[str, int] = record_field("report", default_factory=dict)
    parameters: SiteQualityFit = record_field("state", default_factory=SiteQualityFit)
    r5_excluded_samples: int = record_field("report", default=0)
    version: str = record_field("report", default="self-calibrated-site-quality-v4")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class EvidenceDecisions:
    """One contig QC and read-model decisions; sample_quality=None means QC did not run."""

    schema: int = schema_field(2)
    contig: str = record_field("obs")
    input_positions: NDArray[np.int64] = record_field("obs", units="bp")
    dropped: Mapping[str, int] = record_field("report")
    site_quality: SiteQualityDecision = record_field("call")
    sample_quality: SampleQualityDecision | None = record_field("call")
    read_model: ReadModelDecision = record_field("call")

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


@dataclass(frozen=True)
class EvidenceDiagnostics:
    """Runtime and fit diagnostic summaries without scientific decisions."""

    schema: int = schema_field(1)
    timings: Mapping[str, float] = record_field("diagnostic", units="seconds", default_factory=dict)
    tie_events: TieCounts = record_field("diagnostic", default_factory=lambda: TieCounts(()))
