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

from ...core.parameters import require_bounds, require_int, require_nonneg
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
    max_total_site_factor: maximum index difference between a block's outermost discovery sites
        in units of max_sites. Midpoint padding and terminal flanks can extend beyond it.
    """

    target_morgans: float = field(default=0.0025, metadata={"units": "Morgans", "provenance": (
        "Target genetic span per discovery block (0.25 cM = 10 * l_max; Morgans); keeps diploid within-block switching "
        "<= 1% under COPYING_RATE = 2.0/M.")})
    min_information_nats: float = field(default=25.0, metadata={"units": "nats per active sample", "provenance": (
        "Minimum cumulative per-active-sample empirical genotype mutual information (nats); calibrated for zero "
        "unrelated collision up to K = 30 across depths.")})
    min_sites: int = field(default=4, metadata={"units": "discovery sites", "provenance": (
        "Hard structural lower bound on discovery sites per block (sites); prevents degenerate tiny blocks.")})
    max_sites: int = field(default=800, metadata={"units": "discovery sites", "provenance": (
        "Hard execution upper cap on discovery sites per block (sites); bounds per-block memory and splits 0 cM/Mb "
        "coldspots with zero statistical penalty.")})
    hard_desert_morgans: float = field(default=0.05, metadata={"units": "Morgans", "provenance": (
        "Hard inter-marker genetic desert pre-split threshold (5.0 cM; Morgans); prevents short orphan runs from "
        "pulling multi-cM deserts inside a block.")})
    soft_desert_morgans: float = field(default=0.02, metadata={"units": "Morgans", "provenance": (
        "Soft inter-marker genetic desert break threshold (2.0 cM; Morgans); active once the current block reaches "
        "soft_desert_info_fraction * min_information_nats.")})
    soft_desert_info_fraction: float = field(default=0.5, metadata={"units": "fraction", "provenance": (
        "Fraction of min_information_nats required before breaking at a soft desert (dimensionless); avoids tiny "
        "crumbs on sparse Poisson marker spacing.")})
    tail_merge_span_factor: float = field(default=1.5, metadata={"units": "multiplier", "provenance": (
        "Tail-balancing merge span/information multiplier (dimensionless); merges a small final block into its "
        "predecessor when within this multiple of target/floor.")})
    max_total_site_factor: int = field(default=4, metadata={"units": "multiplier", "provenance": (
        "Cap the index difference between outermost discovery sites to this multiple of max_sites. Midpoint "
        "padding and terminal flanks can extend the output beyond this limit.")})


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

    max_bin_morgans: float = field(default=0.00025, metadata={"units": "Morgans per HMM bin", "provenance": (
        "Maximum genetic span of one discovery switching-HMM bin (0.025 cM = l_max; Morgans); decouples scientific "
        "switching resolution from marker density.")})
    pattern_chunk_sites: int = field(default=8, metadata={"units": "sites per pattern chunk", "provenance": (
        "Execution-only byte-chunk width inside each HMM bin (sites, <= 8); bounds jagged uint8 pattern tables to <= "
        "256 slots with zero scientific effect.")})
    max_iterations: int = field(default=50, metadata={"units": "A+H iterations per fit", "provenance": (
        "Maximum assignment-plus-founder coordinate iterations per fit (iterations); bounds a fixed-K fit.")})

    def __post_init__(self) -> None:
        require_int(self.pattern_chunk_sites, "pattern_chunk_sites", low=1, high=8, error=ValueError)
        require_nonneg(self.max_bin_morgans, "max_bin_morgans", error=ValueError)
        require_int(self.max_iterations, "max_iterations", low=0, error=ValueError)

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
    max_cluster_hamming: maximum pairwise Hamming distance among a group's geometry records
        (only its anchors for a pool above landmark_budget).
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

    landmark_budget: int = field(default=256, metadata={"units": "anchors A", "provenance": (
        "Maximum residual geometry anchors (records); strictly positive bound on proposal geometry.")})
    residual_call_probability: float = field(default=0.80, metadata={"units": "probability", "provenance": (
        "Minimum residual allele posterior for a hard call (probability); leaves weaker strand evidence unknown.")})
    min_residual_joint_known_fraction: float = field(default=0.10, metadata={"units": "fraction of block sites",
        "provenance": (
            "Minimum jointly called block fraction for residual distance (fraction of sites); assigns distance one "
            "below that evidence level.")})
    max_cluster_hamming: float = field(default=0.10, metadata={"units": "fraction of jointly called sites",
        "provenance": (
            "Maximum pairwise residual disagreement (fraction of jointly called sites) before lifting. For a pool "
            "above landmark_budget this bounds the anchor diameter. Lifted records can be farther apart.")})
    candidate_call_probability: float = field(default=0.90, metadata={"units": "probability", "provenance": (
        "Minimum consensus allele probability counted as known (probability); defines consensus call coverage.")})
    min_candidate_known_fraction: float = field(default=0.80, metadata={"units": "fraction of block sites",
        "provenance": (
            "Minimum called block fraction of an emitted consensus (fraction of sites); excludes incomplete birth "
            "rows.")})
    min_dedup_joint_known_fraction: float = field(default=0.60, metadata={"units": "fraction of block sites",
        "provenance": (
            "Minimum shared called block fraction for duplicate comparison (fraction of sites); requires enough "
            "overlap to deduplicate rows.")})
    min_dedup_bidirectional_coverage: float = field(default=0.95, metadata={"units": "fraction", "provenance": (
        "Minimum call coverage in both duplicate-comparison directions (fraction); avoids merging rows on a small "
        "overlap.")})
    dedup_hamming_fraction: float = field(default=0.005, metadata={"units": "fraction of jointly called sites",
        "provenance": (
            "Maximum disagreement for residual-row deduplication (fraction of jointly called sites); treats "
            "sufficiently similar well-covered rows as duplicates.")})
    min_soft_responsibility: float = field(default=0.25, metadata={"units": "expected copies", "provenance": (
        "Minimum expected copies of a subtracted row (copies per sample); selects soft-residual records.")})
    min_unique_sample_support: int = field(default=2, metadata={"units": "distinct samples", "provenance": (
        "Minimum distinct samples behind a residual consensus (samples); prevents a single sample from seeding a "
        "birth.")})
    min_effective_sample_support: float = field(default=1.50, metadata={"units": "responsibility-weighted samples",
        "provenance": (
            "Minimum responsibility-weighted consensus support (samples); requires effective evidence beyond "
            "distinct-sample counts.")})
    max_alternative_groups: int = field(default=64, metadata={"units": "groups per connected component (straddle 128)",
        "provenance": (
            "Alternative residual-group budget per connected component (groups); admits a whole straddling size class "
            "through twice the budget and reports larger omissions.")})

    def __post_init__(self) -> None:
        require_int(self.landmark_budget, "landmark_budget", low=1, high=MAX_LANDMARK_BUDGET, error=ValueError)
        require_bounds(
            self.min_soft_responsibility,
            "min_soft_responsibility",
            low=MIN_SOFT_RESPONSIBILITY_FLOOR,
            high=2.0,
            error=ValueError,
        )


@dataclass(frozen=True)
class ReleaseRuleParameters:
    """Raw-discovery allele release (release.py): a founder allele is released when its
    fixed-assignment pseudo-probability reaches ``min_call_probability`` and at least
    ``min_supporters`` informative samples (of either direction) carry the founder there."""

    min_call_probability: float = field(default=0.85, metadata={"units": "pseudo-probability", "provenance": (
        "Minimum fixed-assignment allele pseudo-probability (probability); with carrier support, gates raw-discovery "
        "allele release.")})
    min_supporters: int = field(default=2, metadata={"units": "informative carriers (either direction)", "provenance": (
        "Minimum informative founder carriers in either direction (samples); supplements the allele pseudo-probability "
        "gate.")})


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
    data_birth_attempts_factor: data births fit at most this many times the base attempt budget, which is
        max(16, 2(K + 1)) starts capped at max(16, 6 x ceil(log2(K + 1))). The cap binds from K = 12; at K = 30
        the default budget is 3 x 30 = 90 starts (``data_birth_attempts``).
    data_birth_children_factor: data births stop once this many times the base child count of distinct
        complete children exist; the base is K + 1 capped at max(8, 3 x ceil(log2(K + 1))). The cap binds from
        K = 12; at K = 30 the default is 3 x 15 = 45 children (``data_birth_children``).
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

    beam_width: int = field(default=6, metadata={"units": "panels per K (archive and parents; straddle 12)",
        "provenance": (
            "Archive and parent beam per founder count (panels); admits whole NLL classes through twice the nominal "
            "width.")})
    expansion_backstop_base: int = field(default=32, metadata={"units": "expansions", "provenance": (
        "Base search expansion allowance (expansions); combined with the per-founder allowance and reported when "
        "binding.")})
    expansion_backstop_per_founder: int = field(default=8, metadata={"units": "expansions per founder of K_max",
        "provenance": (
            "Extra expansion allowance per largest archived founder count (expansions per founder); scales the "
            "reported backstop with K.")})
    exact_score_backstop_base: int = field(default=96, metadata={"units": "scored panels", "provenance": (
        "Base scoring allowance (panels); combined with the per-founder allowance and reported when binding.")})
    exact_score_backstop_per_founder: int = field(default=12, metadata={"units": "scored panels per founder of K_max",
        "provenance": (
            "Extra scoring allowance per largest archived founder count (panels per founder); scales the reported "
            "backstop with K.")})
    max_proposals_per_expansion: int = field(default=128, metadata={
        "units": "starts (death+gauge) / soft candidates (straddle 256)", "provenance": (
        "Death-plus-gauge starts or soft-birth candidates per expansion (starts or candidates); admits a whole "
        "straddling class through twice the nominal budget.")})
    death_screen_width: int = field(default=6, metadata={
        "units": "starts per K before full refit (whole classes; straddle 2x)", "provenance": (
        "Fixed-row NLL screening width for deletion starts. One expansion-beam width of fixed-row leaders represents "
        "the nearby deletion basins. The screen predicts fitted endpoints for these moves; data births are excluded.")})
    gauge_screen_width: int = field(default=6, metadata={
        "units": "starts per K before full refit (whole classes; straddle 2x)", "provenance": (
        "Fixed-row NLL screening width for gauge-rewire starts. One expansion-beam width of fixed-row leaders "
        "represents the nearby gauge basins. The screen predicts fitted endpoints for these moves; data births are "
        "excluded.")})
    soft_birth_screen_width: int = field(default=12, metadata={
        "units": "starts per K before full refit (whole classes; straddle 2x)", "provenance": (
        "Fixed-row NLL screening width for soft-birth starts. Two expansion-beam widths retain a broader set of "
        "residual-consensus basins. The screen predicts fitted endpoints for these moves; data births are excluded.")})
    replacement_screen_width: int = field(default=12, metadata={
        "units": "starts per K before full refit (whole classes; straddle 2x)", "provenance": (
        "Fixed-row NLL screening width for birth-delete replacement starts. Two expansion-beam widths retain a broader "
        "set of replacement basins. The screen predicts fitted endpoints for these moves; data births are excluded.")})
    data_start_beam_width: int = field(default=6, metadata={"units": "K=1 fitted starts (straddle 12)", "provenance": (
        "K=1 fitted-start beam (panels); retains whole leading NLL classes with the straddling allowance.")})
    data_seed_count: int = field(default=8, metadata={"units": "K=1 seed rows (straddle 16)",
        "provenance": "K=1 seed-row budget (rows); retains whole ranked seed classes with the straddling allowance."})
    seed_landmark_budget: int = field(default=256, metadata={"units": "anchors for K=1 seed pools",
        "provenance": "Maximum geometry anchors for K=1 seed pools (samples); bounds proposal geometry."})
    seed_min_cluster_size: int = field(default=2, metadata={
        "units": "samples (HDBSCAN min cluster size and min samples)", "provenance": (
        "HDBSCAN minimum cluster size and minimum samples for K=1 seeds (samples); sets the smallest supported seed "
        "group.")})
    max_replacement_children: int = field(default=48, metadata={"units": "replacement starts (straddle 96)",
        "provenance": (
            "Birth-delete replacement-start budget (starts); admits a whole straddling class through twice the nominal "
            "budget.")})
    max_cut_ties: int = field(default=4, metadata={"units": "cuts (retained family budget 8x = 32)", "provenance": (
        "One eighth of the retained gauge-cut family budget (cuts); keep a canonical prefix of up to 32 cuts by "
        "default and report any truncated best-found tie class.")})
    data_birth_attempts_factor: int = field(default=3, metadata={"units": "multiplier of the base attempt budget",
        "provenance": (
            "Multiplier of the base attempt budget of one data-birth call (dimensionless). The base is "
            "max(16, 2(K+1)) starts, capped at max(16, 6 x ceil(log2(K+1))): the cap binds from K = 12, and at "
            "K = 30 the default budget is 3 x 30 = 90 starts.")})
    data_birth_children_factor: int = field(default=3, metadata={"units": "multiplier of the base child count",
        "provenance": (
            "Multiplier of the base number of distinct complete data-birth children after which a call stops "
            "(dimensionless). The base is K+1, capped at max(8, 3 x ceil(log2(K+1))): the cap binds from K = 12, and "
            "at K = 30 the default is 3 x 15 = 45 children.")})
    data_birth_tie_budget_factor: int = field(default=2, metadata={"units": "multiple of the attempt budget (hard cap)",
        "provenance": (
            "Hard-cap multiplier of the data-birth attempt budget (dimensionless); omits an overlarge tied start group "
            "whole.")})

    def __post_init__(self) -> None:
        require_int(self.seed_min_cluster_size, "seed_min_cluster_size", low=2, error=ValueError)
        require_int(self.seed_landmark_budget, "seed_landmark_budget", low=1, high=MAX_LANDMARK_BUDGET, error=ValueError)

    def data_birth_attempts(self, k: int) -> int:
        """Attempt budget of one data-birth call from a K-row panel (O(log K) ceiling; unchanged for K <= 11)."""
        ki = max(0, int(k))
        bits = max(1, ki).bit_length()
        base = min(max(16, 2 * (ki + 1)), max(16, DATA_BIRTH_ATTEMPTS_LOG_SCALE * bits))
        return base * max(1, int(self.data_birth_attempts_factor))

    def data_birth_children(self, k: int) -> int:
        """Distinct complete children after which one data-birth call stops (O(log K) ceiling; unchanged for K <= 11)."""
        ki = max(0, int(k))
        bits = max(1, ki).bit_length()
        base = min(ki + 1, max(8, DATA_BIRTH_CHILDREN_LOG_SCALE * bits))
        return base * max(1, int(self.data_birth_children_factor))

    def replacement_children_limit(self, k: int) -> int:
        """Replacement-start budget of one expansion from a K-row panel (O(1) ceiling; unchanged for K <= 15)."""
        return max(int(self.max_replacement_children), min(REPLACEMENT_CHILDREN_CAP, 4 * (int(k) + 1)))

    def expansion_backstop(self, k: int) -> int:
        return self.expansion_backstop_base + self.expansion_backstop_per_founder * k

    def exact_score_backstop(self, k: int) -> int:
        return self.exact_score_backstop_base + self.exact_score_backstop_per_founder * k


@dataclass(frozen=True)
class DiscoveryParameters:
    """All raw-discovery settings (one record identity)."""

    blocks: BlockPartitionParameters = field(default_factory=BlockPartitionParameters, metadata={"provenance": (
        "Genetic-map and observable-information block-partition controls (parameter group); partitions contig "
        "discovery sites into balanced Morgan blocks.")})
    model: FixedKModelParameters = field(default_factory=FixedKModelParameters, metadata={"provenance": (
        "Fixed-K assignment and allele-fit controls (parameter group); defines the block factorization objective.")})
    search: SearchParameters = field(default_factory=SearchParameters, metadata={"provenance": (
        "Panel-search and reported work-budget controls (parameter group); governs candidate exploration.")})
    residual_births: ResidualBirthParameters = field(default_factory=ResidualBirthParameters, metadata={"provenance": (
        "Soft-residual birth controls (parameter group); governs strand grouping and consensus admission.")})
    release: ReleaseRuleParameters = field(default_factory=ReleaseRuleParameters, metadata={"provenance": (
        "Raw-discovery allele-release controls (parameter group); retains only probability- and carrier-supported "
        "calls.")})


# Numerical probability bounds and rounding allowances.
DEFAULT_LANDMARK_BUDGET = 256  # Default strictly positive landmark-anchor budget (records/samples).
MAX_LANDMARK_BUDGET = 1024  # Upper bound on landmark-anchor budgets (records/samples); prevents O(N^4) clique cover.
MIN_SOFT_RESPONSIBILITY_FLOOR = 0.1  # Lower bound on min_soft_responsibility (expected copies); bounds records to <= 20 N.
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
GAUGE_CUT_SDP_MAX_RANK = 8  # Rank ceiling for Burer-Monteiro SDP (unchanged for K <= 24; keeps O(K^3) total).
GAUGE_CUT_SDP_LARGE_K_THRESHOLD = 16  # Founder count above which GAUGE_CUT_SDP_LARGE_K_SWEEPS applies.
GAUGE_CUT_SDP_LARGE_K_SWEEPS = 256  # Mixing-sweep ceiling above GAUGE_CUT_SDP_LARGE_K_THRESHOLD.
GAUGE_CUT_SINGLETON_STARTS = 16  # Highest-degree singleton starts per cut search (unchanged for K <= 17).
GAUGE_CUT_LOCAL_SWEEPS = 64  # Sweep cap per _local_search_cut start (keeps O(K^3) independent of edge weight W).

# Bounded-K complexity ceilings (keep discovery <= O(K^3 log K) time and RAM; preserve small-K behaviour).
DATA_BIRTH_ATTEMPTS_LOG_SCALE = 6  # Multiplier on ceil(log2(K+1)) for data_birth_attempts (unchanged for K <= 11).
DATA_BIRTH_CHILDREN_LOG_SCALE = 3  # Multiplier on ceil(log2(K+1)) for data_birth_children (unchanged for K <= 11).
REPLACEMENT_CHILDREN_CAP = 64  # Constant ceiling on 4*(K+1) in replacement_children_limit (unchanged for K <= 15).
DEATH_PRESCREEN_WIDTH = 12  # Nominal 1-row-drop pre-screen width (straddle 24; unchanged for K <= 24).
SHADOW_BEAM_WIDTH = 6  # Nominal winning-frontier beam width in merge_dropout_shadows (straddle 12).
MAX_SHADOW_BEAM_WIDTH = 64  # Upper bound on merge_dropout_shadows beam_width (prevents exponential frontier blow-up).
SHADOW_DROP_PRESCREEN_WIDTH = 6  # Nominal per-panel shadow-drop pre-screen width (straddle 12).
MAX_SHADOW_SCREEN_WIDTH = 64  # Upper bound on merge_dropout_shadows screen_width (keeps shadow drops bounded in K).
FIT_PANELS_COLLAPSE_BASE = 16  # Base recursive duplicate-row collapse refit budget per fit_panels call.
FIT_PANELS_COLLAPSE_FACTOR = 2  # Extra recursive collapse refits per distinct input start in fit_panels.
FIT_PANELS_MIN_COLLAPSE_DEPTH = 4  # Minimum recursive collapse depth in fit_panels (scales with bit_length(K)).
MAX_TIED_PARTNER_ROUTES = 8  # Records exceeding this many tied dominant partners stay in the global residual pool.
ARCHIVE_TIED_SCIENCE_BASE = 64  # Base heavily-tied known_key evaluations per _Archive before falling back to key.
ARCHIVE_TIED_SCIENCE_PER_FOUNDER = 16  # Extra heavily-tied known_key evaluations per founder of max_k.

# Operational memo/tile bounds, outside the resolved scientific configuration.
MAX_CUT_CACHE_ENTRIES = 256  # Maximum memoized best-found cut problems (entries); eviction changes work only.
COUNT_CHUNK = 256  # Samples per omitted-start counting batch.
PREDICTIVE_CHUNK_BYTES = 32 * 1024 * 1024  # Residual predictive workspace target (bytes).

__all__ = [
    "MAX_CUT_CACHE_ENTRIES", "COUNT_CHUNK", "PREDICTIVE_CHUNK_BYTES", "BlockPartitionParameters", "DiscoveryParameters",
    "DEFAULT_LANDMARK_BUDGET", "MAX_LANDMARK_BUDGET", "MIN_SOFT_RESPONSIBILITY_FLOOR",
    "FixedKModelParameters", "ResidualBirthParameters", "ReleaseRuleParameters", "SearchParameters",
    "RESIDUAL_GEOMETRY_SLACK", "LOG_ODDS_MAX", "LOG_ODDS_MIN", "PROBABILITY_BAND", "H_SUM_ERROR_FACTOR",
    "H_SUM_ERROR_CUTOFF", "SET_COUNT_ROUNDING_FLOOR", "GAUGE_CUT_GW_PLANES", "GAUGE_CUT_GW_SEED",
    "GAUGE_CUT_SDP_SWEEPS", "GAUGE_CUT_SDP_TOLERANCE", "GAUGE_CUT_SDP_MAX_RANK",
    "GAUGE_CUT_SDP_LARGE_K_THRESHOLD", "GAUGE_CUT_SDP_LARGE_K_SWEEPS", "GAUGE_CUT_SINGLETON_STARTS",
    "GAUGE_CUT_LOCAL_SWEEPS", "DATA_BIRTH_ATTEMPTS_LOG_SCALE", "DATA_BIRTH_CHILDREN_LOG_SCALE",
    "REPLACEMENT_CHILDREN_CAP", "DEATH_PRESCREEN_WIDTH", "SHADOW_BEAM_WIDTH", "MAX_SHADOW_BEAM_WIDTH",
    "SHADOW_DROP_PRESCREEN_WIDTH", "MAX_SHADOW_SCREEN_WIDTH",
    "FIT_PANELS_COLLAPSE_BASE", "FIT_PANELS_COLLAPSE_FACTOR", "FIT_PANELS_MIN_COLLAPSE_DEPTH",
    "MAX_TIED_PARTNER_ROUTES", "ARCHIVE_TIED_SCIENCE_BASE", "ARCHIVE_TIED_SCIENCE_PER_FOUNDER",
]
