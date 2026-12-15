"""Settings of raw block discovery (internal model constants).

Every internal control enters the discovery record identity. Backstops are K-scaled reported limits (``base + per_founder * K``), not
scientific bounds on the number of founders; generator sizes bound how many proposals of one
kind a search step fits, and their truncation is reported.

Terminology: an *unknown copy* is a sample chromosome copy that no panel row explains
(assignment sentinel K); its allele at a site is drawn from the cohort (science.shared.misfit).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ...core.ties import tie_quantum


@dataclass(frozen=True)
class BlockPartitionParameters:
    """Genetic-map and observable-information partitioning of contig discovery sites into blocks (H2).

    target_morgans: target genetic span L_target = 0.0025 M (0.25 cM = 10 * l_max), giving diploid
        within-block switching p_2 = 1 - exp(-2 * COPYING_RATE * L_target) = 1.00%.
    min_information_nats: minimum cumulative per-active-sample empirical genotype mutual information
        sum_j I_j (nats) needed to distinguish up to K = 30 founders across depths.
    min_sites: hard structural lower bound on discovery sites per block.
    max_sites: hard execution upper bound on discovery sites per block (splits 0 cM/Mb coldspots
        and inversions cleanly with zero statistical penalty).
    hard_desert_morgans: pre-split any single inter-marker genetic gap wider than this (5.0 cM),
        absorbing < min_sites orphans into whichever adjacent segment has the narrower gap.
    soft_desert_morgans: break before a single inter-marker gap wider than this (2.0 cM) once the
        accumulated block holds at least soft_desert_info_fraction * min_information_nats.
    soft_desert_info_fraction: minimum fraction of min_information_nats required before a soft
        desert break triggers (prevents tiny fragments on sparse Poisson maps).
    tail_merge_span_factor: merge an under-powered final block into its predecessor when combined
        count <= max_sites and span <= factor * target_morgans (or info <= factor * min_information_nats).
    max_total_site_factor: safeguard capping total contig sites spanned by one block to
        factor * max_sites once min_information_nats is satisfied (guards non-discovery deserts).
    """

    target_morgans: float = field(
        default=0.0025,
        metadata={
            "units": "Morgans",
            "provenance": (
                "Target genetic span per discovery block (0.25 cM = 10 * l_max; Morgans); keeps "
                "diploid within-block switching <= 1% under COPYING_RATE = 2.0/M."
            ),
        },
    )
    min_information_nats: float = field(
        default=25.0,
        metadata={
            "units": "nats per active sample",
            "provenance": (
                "Minimum cumulative per-active-sample empirical genotype mutual information "
                "(nats); calibrated for zero unrelated collision up to K = 30 across depths."
            ),
        },
    )
    min_sites: int = field(
        default=4,
        metadata={
            "units": "discovery sites",
            "provenance": (
                "Hard structural lower bound on discovery sites per block (sites); prevents "
                "degenerate tiny blocks."
            ),
        },
    )
    max_sites: int = field(
        default=800,
        metadata={
            "units": "discovery sites",
            "provenance": (
                "Hard execution upper cap on discovery sites per block (sites); bounds per-block "
                "memory and splits 0 cM/Mb coldspots with zero statistical penalty."
            ),
        },
    )
    hard_desert_morgans: float = field(
        default=0.05,
        metadata={
            "units": "Morgans",
            "provenance": (
                "Hard inter-marker genetic desert pre-split threshold (5.0 cM; Morgans); prevents "
                "short orphan runs from pulling multi-cM deserts inside a block."
            ),
        },
    )
    soft_desert_morgans: float = field(
        default=0.02,
        metadata={
            "units": "Morgans",
            "provenance": (
                "Soft inter-marker genetic desert break threshold (2.0 cM; Morgans); active once "
                "the current block reaches soft_desert_info_fraction * min_information_nats."
            ),
        },
    )
    soft_desert_info_fraction: float = field(
        default=0.5,
        metadata={
            "units": "fraction",
            "provenance": (
                "Fraction of min_information_nats required before breaking at a soft desert "
                "(dimensionless); avoids tiny crumbs on sparse Poisson marker spacing."
            ),
        },
    )
    tail_merge_span_factor: float = field(
        default=1.5,
        metadata={
            "units": "multiplier",
            "provenance": (
                "Tail-balancing merge span/information multiplier (dimensionless); merges a small "
                "final block into its predecessor when within this multiple of target/floor."
            ),
        },
    )
    max_total_site_factor: int = field(
        default=4,
        metadata={
            "units": "multiplier",
            "provenance": (
                "Total-site span cap multiple of max_sites once min_information_nats is reached "
                "(dimensionless); safeguards against long deserts of non-discovery sites."
            ),
        },
    )


@dataclass(frozen=True)
class FixedKModelParameters:
    """The hard fixed-K factorisation H (K binary rows) x A (per-bin unordered row pair).

    The unexplained copy's mass w (a state pays PATH_DIVISOR x log((1 - w) / (K w)) per unknown copy where it begins)
    is no setting: discovery runs before the contig's estimate exists and starts from 1 / (2N) for a cohort of N
    samples (science.shared.misfit.start_copy_mass), one copy among the cohort's 2N homologues; its fits supply the
    estimate the later stages read (contracts.discovery.UnexplainedCopyEstimate).
    max_bin_morgans: Option 4B scientific HMM bin ceiling (0.00025 M = 0.025 cM = l_max); adjacent bins
        pay exact per-edge 1- and 2-homologue copying switch penalties (PATH_DIVISOR * switch_cost(rho_e, K + 1)).
    pattern_chunk_sites: execution-only byte-chunk width (<= 8 sites, <= 256 jagged pattern slots) inside
        each HMM bin; zero scientific effect on emissions or switching costs.
    max_iterations: coordinate-descent iterations (A step + H step) per fit.
    """

    max_bin_morgans: float = field(
        default=0.00025,
        metadata={
            "units": "Morgans per HMM bin",
            "provenance": (
                "Maximum genetic span of one discovery switching-HMM bin (0.025 cM = l_max; "
                "Morgans); decouples scientific switching resolution from marker density."
            ),
        },
    )
    pattern_chunk_sites: int = field(
        default=8,
        metadata={
            "units": "sites per pattern chunk",
            "provenance": (
                "Execution-only byte-chunk width inside each HMM bin (sites, <= 8); bounds jagged "
                "uint8 pattern tables to <= 256 slots with zero scientific effect."
            ),
        },
    )
    max_iterations: int = field(
        default=50,
        metadata={
            "units": "A+H iterations per fit",
            "provenance": (
                "Maximum assignment-plus-founder coordinate iterations per fit (iterations); "
                "bounds a fixed-K fit."
            ),
        },
    )

    def __post_init__(self) -> None:
        if not (1 <= int(self.pattern_chunk_sites) <= 8):
            raise ValueError(f"pattern_chunk_sites must lie in [1, 8]; got {self.pattern_chunk_sites}")
        if not (math.isfinite(float(self.max_bin_morgans)) and float(self.max_bin_morgans) >= 0.0):
            raise ValueError(f"max_bin_morgans must be finite and >= 0.0; got {self.max_bin_morgans}")
        if int(self.max_iterations) < 0:
            raise ValueError(f"max_iterations must be >= 0; got {self.max_iterations}")

    @property
    def snps_per_bin(self) -> int:
        """Compatibility alias returning the execution chunk width for legacy callers awaiting H1 wiring."""
        return int(self.pattern_chunk_sites)


@dataclass(frozen=True)
class ResidualBirthParameters:
    """Soft-residual birth proposals (residual_births.py). Fractions are of the block's sites.

    residual_call_probability: residual strand allele called when its probability reaches this.
    min_residual_joint_known_fraction: residual pairs need this joint-known fraction for a
        finite Hamming distance (else distance 1).
    max_cluster_hamming: maximum pairwise Hamming distance inside a residual cluster.
    candidate_call_probability: consensus allele counted as known at this probability.
    min_candidate_known_fraction: a consensus needs this known fraction to be emitted.
    min_dedup_joint_known_fraction, min_dedup_bidirectional_coverage, dedup_hamming_fraction:
        a consensus within dedup_hamming_fraction of an existing row, with that joint-known
        fraction and coverage both ways, is a duplicate.
    min_soft_responsibility: minimum expected copies of a subtracted row for a residual record.
    min_unique_sample_support: distinct samples behind an emitted consensus.
    min_effective_sample_support: responsibility-weighted samples behind an emitted consensus.
    max_alternative_groups: soft count budget of alternative residual groups (edge-cover cliques),
        ranked by whole size classes. Admit a straddling class through twice this budget;
        omit it whole beyond that. Strictly smaller classes are ranked truncation.
    """

    # Bounded proposal geometry; zero explicitly selects the dense reference path.
    landmark_budget: int = field(
        default=256,
        metadata={
            "units": "anchors A",
            "provenance": (
                "Maximum residual geometry anchors (records); bounds proposal geometry, with zero "
                "selecting the dense reference path."
            ),
        },
    )
    residual_call_probability: float = field(
        default=0.80,
        metadata={
            "units": "probability",
            "provenance": (
                "Minimum residual allele posterior for a hard call (probability); leaves weaker "
                "strand evidence unknown."
            ),
        },
    )
    min_residual_joint_known_fraction: float = field(
        default=0.10,
        metadata={
            "units": "fraction of block sites",
            "provenance": (
                "Minimum jointly called block fraction for residual distance (fraction of sites); "
                "assigns distance one below that evidence level."
            ),
        },
    )
    max_cluster_hamming: float = field(
        default=0.10,
        metadata={
            "units": "fraction of jointly called sites",
            "provenance": (
                "Maximum within-cluster residual disagreement (fraction of jointly called sites); "
                "bounds residual-group diameter."
            ),
        },
    )
    candidate_call_probability: float = field(
        default=0.90,
        metadata={
            "units": "probability",
            "provenance": (
                "Minimum consensus allele probability counted as known (probability); defines "
                "consensus call coverage."
            ),
        },
    )
    min_candidate_known_fraction: float = field(
        default=0.80,
        metadata={
            "units": "fraction of block sites",
            "provenance": (
                "Minimum called block fraction of an emitted consensus (fraction of sites); "
                "excludes incomplete birth rows."
            ),
        },
    )
    min_dedup_joint_known_fraction: float = field(
        default=0.60,
        metadata={
            "units": "fraction of block sites",
            "provenance": (
                "Minimum shared called block fraction for duplicate comparison (fraction of "
                "sites); requires enough overlap to deduplicate rows."
            ),
        },
    )
    min_dedup_bidirectional_coverage: float = field(
        default=0.95,
        metadata={
            "units": "fraction",
            "provenance": (
                "Minimum call coverage in both duplicate-comparison directions (fraction); avoids "
                "merging rows on a small overlap."
            ),
        },
    )
    dedup_hamming_fraction: float = field(
        default=0.005,
        metadata={
            "units": "fraction of jointly called sites",
            "provenance": (
                "Maximum disagreement for residual-row deduplication (fraction of jointly called "
                "sites); treats sufficiently similar well-covered rows as duplicates."
            ),
        },
    )
    min_soft_responsibility: float = field(
        default=0.25,
        metadata={
            "units": "expected copies",
            "provenance": (
                "Minimum expected copies of a subtracted row (copies per sample); selects "
                "soft-residual records."
            ),
        },
    )
    min_unique_sample_support: int = field(
        default=2,
        metadata={
            "units": "distinct samples",
            "provenance": (
                "Minimum distinct samples behind a residual consensus (samples); prevents a "
                "single sample from seeding a birth."
            ),
        },
    )
    min_effective_sample_support: float = field(
        default=1.50,
        metadata={
            "units": "responsibility-weighted samples",
            "provenance": (
                "Minimum responsibility-weighted consensus support (samples); requires effective "
                "evidence beyond distinct-sample counts."
            ),
        },
    )
    max_alternative_groups: int = field(
        default=64,
        metadata={
            "units": "groups per connected component (straddle 128)",
            "provenance": (
                "Alternative residual-group budget per connected component (groups); admits a "
                "whole straddling size class through twice the budget and reports larger "
                "omissions."
            ),
        },
    )


@dataclass(frozen=True)
class ReleaseRuleParameters:
    """Raw-discovery allele release (release.py): a founder allele is released when its
    fixed-assignment pseudo-probability reaches ``min_call_probability`` and at least
    ``min_supporters`` informative samples (of either direction) carry the founder there."""

    min_call_probability: float = field(
        default=0.85,
        metadata={
            "units": "pseudo-probability",
            "provenance": (
                "Minimum fixed-assignment allele pseudo-probability (probability); with "
                "carrier support, gates raw-discovery allele release."
            ),
        },
    )
    min_supporters: int = field(
        default=2,
        metadata={
            "units": "informative carriers (either direction)",
            "provenance": (
                "Minimum informative founder carriers in either direction (samples); supplements "
                "the allele pseudo-probability gate."
            ),
        },
    )


@dataclass(frozen=True)
class SearchParameters:
    """Adaptive reversible search over complete panels (search.py, moves.py).

    beam_width: low-NLL basins expanded at the selected K.
    expansion_backstop_base/_per_founder, exact_score_backstop_base/_per_founder: reported
        backstops, K = the largest K represented in the search archive.
    max_proposals_per_expansion: generator size of deaths + gauge rewires, and of soft births.
    death_screen_width, gauge_screen_width: fixed-row NLL screening widths per K for deaths
        and gauge rewires before full refits; whole classes straddle through twice the width.
    soft_birth_screen_width, replacement_screen_width: corresponding per-K widths for
        soft births and birth-delete replacements. Data births are never screened.
    data_start_beam_width: K=1 data-seed fits kept as search starts.
    data_seed_count: soft-cluster seeds tried for K=1.
    seed_min_cluster_size: HDBSCAN minimum cluster size of the K=1 seeds.
    max_replacement_children: generator size of birth-delete replacements per expansion.
    max_cut_ties: the gauge-cut budget is eight times this value (32 by default). Keep the
        canonical prefix of the found best-weight family and report any truncation as a search limit.
        The later whole-class death/gauge start budget is separate.
    data_birth_attempts_factor: data births fit at most max(16, 2(K + 1)) x this many starts (the
        attempt budget).
    data_birth_children_factor: data births stop once (K + 1) x this many distinct complete
        children exist (3).
    data_birth_tie_budget_factor: data-birth tie groups (samples tied on excess NLL and observed
        sites) union distinct seeds before admission; a whole group is omitted (reported as
        "data_birth_tie_class_at_budget") when its starts would exceed this multiple of the attempt
        budget (the hard cap).

    Ranked search budgets generally admit a straddling class through twice the nominal budget; an
    overlarge class is omitted whole and recorded separately from ordinary ranked truncation.
    Landmark geometry uses its own non-straddling anchor budget.

    Ties: every order, winner and improvement test of the search uses the block's tie
    quanta (core.ties.BlockQuanta from the block's null NLL): NLL orders and the selection by tie
    classes of kind ``nll`` with the canonical key inside a class, improvement tests by the
    ``improvement`` quantum.
    """

    beam_width: int = field(
        default=6,
        metadata={
            "units": "panels per K (archive and parents; straddle 12)",
            "provenance": (
                "Archive and parent beam per founder count (panels); admits whole NLL classes "
                "through twice the nominal width."
            ),
        },
    )
    expansion_backstop_base: int = field(
        default=32,
        metadata={
            "units": "expansions",
            "provenance": (
                "Base search expansion allowance (expansions); combined with the per-founder "
                "allowance and reported when binding."
            ),
        },
    )
    expansion_backstop_per_founder: int = field(
        default=8,
        metadata={
            "units": "expansions per founder of K_max",
            "provenance": (
                "Extra expansion allowance per largest archived founder count (expansions per "
                "founder); scales the reported backstop with K."
            ),
        },
    )
    exact_score_backstop_base: int = field(
        default=96,
        metadata={
            "units": "scored panels",
            "provenance": (
                "Base scoring allowance (panels); combined with the per-founder allowance "
                "and reported when binding."
            ),
        },
    )
    exact_score_backstop_per_founder: int = field(
        default=12,
        metadata={
            "units": "scored panels per founder of K_max",
            "provenance": (
                "Extra scoring allowance per largest archived founder count (panels per "
                "founder); scales the reported backstop with K."
            ),
        },
    )
    max_proposals_per_expansion: int = field(
        default=128,
        metadata={
            "units": "starts (death+gauge) / soft candidates (straddle 256)",
            "provenance": (
                "Death-plus-gauge starts or soft-birth candidates per expansion (starts or "
                "candidates); admits a whole straddling class through twice the nominal budget."
            ),
        },
    )
    death_screen_width: int = field(
        default=6,
        metadata={
            "units": "starts per K before full refit (whole classes; straddle 2x)",
            "provenance": (
                "Fixed-row NLL screening width for deletion starts. "
                "One expansion-beam width of fixed-row leaders represents the nearby deletion basins. "
                "The screen predicts fitted endpoints for these moves; data births are excluded."
            ),
        },
    )

    gauge_screen_width: int = field(
        default=6,
        metadata={
            "units": "starts per K before full refit (whole classes; straddle 2x)",
            "provenance": (
                "Fixed-row NLL screening width for gauge-rewire starts. "
                "One expansion-beam width of fixed-row leaders represents the nearby gauge basins. "
                "The screen predicts fitted endpoints for these moves; data births are excluded."
            ),
        },
    )

    soft_birth_screen_width: int = field(
        default=12,
        metadata={
            "units": "starts per K before full refit (whole classes; straddle 2x)",
            "provenance": (
                "Fixed-row NLL screening width for soft-birth starts. "
                "Two expansion-beam widths retain a broader set of residual-consensus basins. "
                "The screen predicts fitted endpoints for these moves; data births are excluded."
            ),
        },
    )

    replacement_screen_width: int = field(
        default=12,
        metadata={
            "units": "starts per K before full refit (whole classes; straddle 2x)",
            "provenance": (
                "Fixed-row NLL screening width for birth-delete replacement starts. "
                "Two expansion-beam widths retain a broader set of replacement basins. "
                "The screen predicts fitted endpoints for these moves; data births are excluded."
            ),
        },
    )

    data_start_beam_width: int = field(
        default=6,
        metadata={
            "units": "K=1 fitted starts (straddle 12)",
            "provenance": (
                "K=1 fitted-start beam (panels); retains whole leading NLL classes with the "
                "straddling allowance."
            ),
        },
    )
    data_seed_count: int = field(
        default=8,
        metadata={
            "units": "K=1 seed rows (straddle 16)",
            "provenance": (
                "K=1 seed-row budget (rows); retains whole ranked seed classes with the "
                "straddling allowance."
            ),
        },
    )
    seed_landmark_budget: int = field(
        default=256,
        metadata={
            "units": "anchors for K=1 seed pools",
            "provenance": (
                "Maximum geometry anchors for K=1 seed pools (samples); bounds proposal geometry."
            ),
        },
    )
    seed_min_cluster_size: int = field(
        default=2,
        metadata={
            "units": "samples (HDBSCAN min cluster size and min samples)",
            "provenance": (
                "HDBSCAN minimum cluster size and minimum samples for K=1 seeds (samples); sets "
                "the smallest supported seed group."
            ),
        },
    )
    max_replacement_children: int = field(
        default=48,
        metadata={
            "units": "replacement starts (straddle 96)",
            "provenance": (
                "Birth-delete replacement-start budget (starts); admits a whole straddling class "
                "through twice the nominal budget."
            ),
        },
    )
    max_cut_ties: int = field(
        default=4,
        metadata={
            "units": "cuts (retained family budget 8x = 32)",
            "provenance": (
                "One eighth of the retained gauge-cut family budget (cuts); keep a canonical prefix "
                "of up to 32 cuts by default and report any truncated best-found tie class."
            ),
        },
    )
    data_birth_attempts_factor: int = field(
        default=3,
        metadata={
            "units": "multiplier of max(16, 2(K+1)) starts",
            "provenance": (
                "Multiplier of max(16, 2(K+1)) data-birth starts (dimensionless); scales the "
                "per-call attempt budget."
            ),
        },
    )
    data_birth_children_factor: int = field(
        default=3,
        metadata={
            "units": "multiplier of (K+1) children",
            "provenance": (
                "Multiplier of K+1 distinct data-birth children (dimensionless); stops a call "
                "after enough complete children exist."
            ),
        },
    )
    data_birth_tie_budget_factor: int = field(
        default=2,
        metadata={
            "units": "multiple of the attempt budget (hard cap)",
            "provenance": (
                "Hard-cap multiplier of the data-birth attempt budget (dimensionless); omits an "
                "overlarge tied start group whole."
            ),
        },
    )

    def __post_init__(self) -> None:
        if int(self.seed_min_cluster_size) < 2:
            raise ValueError(f"seed_min_cluster_size must be at least 2; got {self.seed_min_cluster_size}")

    def data_birth_attempts(self, k: int) -> int:
        """Attempt budget of one data-birth call from a K-row panel."""
        return max(16, 2 * (int(k) + 1)) * max(1, int(self.data_birth_attempts_factor))

    def data_birth_children(self, k: int) -> int:
        """Distinct complete children after which one data-birth call from a K-row panel stops."""
        return (int(k) + 1) * max(1, int(self.data_birth_children_factor))

    def replacement_children_limit(self, k: int) -> int:
        """Replacement-start budget of one expansion from a K-row panel (scales with K for K <= 30)."""
        return max(int(self.max_replacement_children), 4 * (int(k) + 1))

    def expansion_backstop(self, k: int) -> int:
        return self.expansion_backstop_base + self.expansion_backstop_per_founder * k

    def exact_score_backstop(self, k: int) -> int:
        return self.exact_score_backstop_base + self.exact_score_backstop_per_founder * k


@dataclass(frozen=True)
class DiscoveryParameters:
    """All raw-discovery settings (one record identity)."""

    blocks: BlockPartitionParameters = field(
        default_factory=BlockPartitionParameters,
        metadata={
            "provenance": (
                "Genetic-map and observable-information block-partition controls (parameter group); "
                "partitions contig discovery sites into balanced Morgan blocks."
            ),
        },
    )
    model: FixedKModelParameters = field(
        default_factory=FixedKModelParameters,
        metadata={
            "provenance": (
                "Fixed-K assignment and allele-fit controls (parameter group); defines the block "
                "factorization objective."
            ),
        },
    )
    search: SearchParameters = field(
        default_factory=SearchParameters,
        metadata={
            "provenance": (
                "Panel-search and reported work-budget controls (parameter group); governs "
                "candidate exploration."
            ),
        },
    )
    residual_births: ResidualBirthParameters = field(
        default_factory=ResidualBirthParameters,
        metadata={
            "provenance": (
                "Soft-residual birth controls (parameter group); governs strand grouping and "
                "consensus admission."
            ),
        },
    )
    release: ReleaseRuleParameters = field(
        default_factory=ReleaseRuleParameters,
        metadata={
            "provenance": (
                "Raw-discovery allele-release controls (parameter group); retains only "
                "probability- and carrier-supported calls."
            ),
        },
    )


# Numerical probability bounds and rounding allowances.
RESIDUAL_GEOMETRY_SLACK = 1e-12  # Fractional slack for residual geometry boundary comparisons.
LOG_ODDS_MAX = math.log((1.0 - np.finfo(np.float64).eps) / np.finfo(np.float64).eps)  # Maximum residual log odds (nats), finite at one minus float64 epsilon.
LOG_ODDS_MIN = -LOG_ODDS_MAX  # Minimum residual log odds (nats), symmetric with LOG_ODDS_MAX under 0/1 allele swap.
PROBABILITY_BAND = tie_quantum(0.0, "probability")  # Probability comparison band from the common GL-noise policy.
H_SUM_ERROR_FACTOR = 16.0  # Error-enclosure multiplier (dimensionless).
H_SUM_ERROR_CUTOFF = 0.0625  # Maximum count times float64 epsilon for the error enclosure.
SET_COUNT_ROUNDING_FLOOR = -1e-12  # Allowed roundoff below zero description length (nats).

# Extra gauge-cut starts from a finite rank-factorised max-cut SDP solve.
GAUGE_CUT_GW_PLANES = 16  # Hyperplanes (starts); improves cut coverage while bounding proposal work.
GAUGE_CUT_GW_SEED = 4134  # Dimensionless RNG seed combined with CRC-32 of content-ordered int64 weights.
GAUGE_CUT_SDP_SWEEPS = 2000  # Maximum mixing sweeps; bounds work even on slowly converging symmetric graphs.
GAUGE_CUT_SDP_TOLERANCE = 1e-20  # Summed squared unit-vector movement per sweep; each vector moves < 1e-10.
# The tolerance is a step-size stopping rule, not an SDP objective-error bound; only valid cuts enter scoring.

# Operational memo/tile bounds, outside the resolved scientific configuration.
MAX_CUT_CACHE_ENTRIES = 256  # Maximum memoized best-found cut problems (entries); eviction changes work only.
COUNT_CHUNK = 256  # Samples per omitted-start counting batch.
PREDICTIVE_CHUNK_BYTES = 32 * 1024 * 1024  # Residual predictive workspace target (bytes).

__all__ = [
    "MAX_CUT_CACHE_ENTRIES",
    "COUNT_CHUNK",
    "PREDICTIVE_CHUNK_BYTES",
    "BlockPartitionParameters",
    "DiscoveryParameters",
    "FixedKModelParameters",
    "ResidualBirthParameters",
    "ReleaseRuleParameters",
    "SearchParameters",
    "RESIDUAL_GEOMETRY_SLACK",
    "LOG_ODDS_MAX",
    "LOG_ODDS_MIN",
    "PROBABILITY_BAND",
    "H_SUM_ERROR_FACTOR",
    "H_SUM_ERROR_CUTOFF",
    "SET_COUNT_ROUNDING_FLOOR",
    "GAUGE_CUT_GW_PLANES",
    "GAUGE_CUT_GW_SEED",
    "GAUGE_CUT_SDP_SWEEPS",
    "GAUGE_CUT_SDP_TOLERANCE",
]
