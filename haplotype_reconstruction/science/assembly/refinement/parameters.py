"""Scientific tolerances, search domains and fixed refinement controls.

Owns parameter meaning and provenance, not configuration loading.
Method: docs/methods/founder_refinement.md#fixed-k-search (RS01, RS05–RS11).
The frontier switch and work debits are scientific state. Live-memory admission
may delay a solve but never changes its route, limits or search order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from haplotype_reconstruction.core.parameters import require_int, require_positive
from haplotype_reconstruction.core.parameters import state_int as _SI
from haplotype_reconstruction.core.ties import policy
from haplotype_reconstruction.science.shared.copying import COPYING_RATE

__all__ = ["RefinementParameters", "SEEDED_SEARCH_MAX_SEEDS"]

# Strict acceptance gain floor (nats), supplied by the calibrated acceptance policy.
ACCEPTANCE_GAIN_FLOOR = policy("assembly.refine.accept").quantum()
# Minimum genotype-fit loss tested by the coarse-move guard (nats), not a score tie band.
GUARD_TOLERANCE = 1e-6
# Closed-message dominance tolerance (nats): a dropped path cannot beat a retained path
# by more than this for any completion. Restricted programmes choose the canonical answer.
DOMINANCE_TOLERANCE = 1e-6
# Canonical-answer absolute tolerance (nats): 16 times the measured ~1e-6 motion of a
# window contrast under 1e-6 relative genotype-likelihood noise.
CANONICAL_TOL = 2.0**-14
# Relative arithmetic allowance between the box bound and programme sums (dimensionless).
BOX_ARITHMETIC_MARGIN = 5e-10
# Per-junction caps on full content rerankings and suffix exchanges (rounds).
CONTENT_FULL_ROUNDS = 4
EXCHANGE_ROUNDS = 4
# Exact-gain certificate: relative score allowance plus nats per accepted move.
EXACT_GAIN_RELATIVE = 1e-9
EXACT_GAIN_ABSOLUTE = 1e-6
# Pair-code table byte cap; above it the same recurrence scores directly.
PAIR_TABLE_BYTES = 1 << 31
# Minimum per-sample gain for inclusion in the shared-switch guard (nats).
AFFECTED_GAIN_TOLERANCE = 1e-9
# Roundoff allowances for programme, dominance and canonical-skip comparisons.
# Absolute margins are nats; relative margins and slack coefficients are dimensionless.
PROGRAMME_RELATIVE_MARGIN = 1e-9
DOMINANCE_ABSOLUTE_MARGIN = 1e-9
DOMINANCE_RELATIVE_MARGIN = 1e-13
CANONICAL_SKIP_ABSOLUTE_MARGIN = 1e-9
CANONICAL_SKIP_RELATIVE_MARGIN = 1e-12

# Fixed frontier and work limits for a complete component fit.
DEFAULT_WINDOW_WORK_COEFFICIENT = 1 << 25

# Exact-programme frontier (kept paths) above which a template takes the seeded
# search. In component replays of two known-truth simulations (6 and 30
# founders) 1.05% and 3.4% of templates exceeded it, and every released panel
# row equalled the exact programme's; the templates of a real chromosome with
# 27 to 30 local founders all exceeded it.
HYBRID_FRONTIER = 64
# Ascent starts (paths), whole wishes and restrictions: six plus six match exact
# gain on all six captured K13-K28 templates; three plus three reach 95.5% at K28.
SEED_STARTS = 6
# Restriction starts (paths): six plus six match exact gain on all six captured
# K13-K28 templates; three plus three reach 95.5% at K28.
INTERVAL_SEED_STARTS = 6
# Maximum distinct candidate seeds (paths) scored by seeded_search.interval_scores per focal
# (incumbent plus top carrier-count wishes, ties broken by canonical before order). Bounds
# interval_scores to O(N) while leaving cohorts with len(seeds) <= 128 unchanged.
SEEDED_SEARCH_MAX_SEEDS = 128
# Relative arithmetic allowance (dimensionless) between a sample's relaxed bound
# and background recurrence; suppresses last-bit relevance differences.
RELEVANCE_MARGIN = 1e-9
# Maximum improving single-unit ascent sweeps per start (iterations). Bounds work
# even when a discrete row path has a long sequence of small improvements.
LOCAL_ITERATIONS = 32
# Morgan-clamped proposal window targets (Morgans) and unit-count bounds (H10).
# Fine templates cover prepared blocks; coarse templates cover L1 spans; long polish
# templates cover prepared blocks with a fine-scaled private correction window.
# The final window is also included when its end falls between regular strides.
FINE_WINDOW_MORGANS = 0.015
FINE_WINDOW_MIN = 4
FINE_WINDOW_MAX = 12
COARSE_WINDOW_MORGANS = 0.08
COARSE_WINDOW_MIN = 2
COARSE_WINDOW_MAX = 6
LONG_WINDOW_MORGANS = 0.12
LONG_WINDOW_MIN = 16
LONG_WINDOW_MAX = 64
LONG_CORRECTION_MIN = 4
LONG_CORRECTION_MAX = 16

# Surrogate block sub-binning defaults (H10): blocks spanning at most 0.25 cM
# (matching discovery H2 L_target) stay a single surrogate bin (preserving the
# one-bin fast path on dense WGS and coldspots);
# wider blocks use a centred grid with up to three occupied cells at the default cap.
DEFAULT_SURROGATE_ONE_BIN_MORGANS = 0.0025
DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK = 4


# Fixed robust-emission mixture weight (probability), recorded for model validation.
DEFAULT_GENOTYPE_ERROR = 0.01
# Ancestry-reset opportunities per Morgan per homologue: the run's copying rate (science.shared.copying).
DEFAULT_RESET_RATE = COPYING_RATE
# Per-edge reset probability floor, keeping equal-position switch costs finite.
MAP_PROBABILITY_FLOOR = 1e-15


# Maximum one-founder deletion candidates refitted per deletion round (plus the whole refine_F
# tie class at the cut, and the optional cached self-gate slot). Set to 6 from the 9-arm v4.45.0
# scan and 13-row TroMau gate replay (c=4 flipped chr13 l2/00006 r0 under _gate_admits and
# chr17 l2/00006 r0 by total margin; c=6 gives 0/2,444 total-margin flips and 98.6% recall).
DEFAULT_DELETION_SCREEN_CAP = 6
# Consecutive accepted single-founder drops before switching to refitted galloping and binary
# search on K (keeps K_drop <= 1 on the exact step=1 fast path while bounding rounds to O(log K)).
DEFAULT_DELETION_GALLOP_START = 2


@dataclass(frozen=True)
class RefinementParameters:
    """Founder refinement settings.

    surrogate_one_bin_morgans: maximum prepared-block genetic span (Morgans) kept
        as one surrogate bin (0.25 cM, matching discovery H2 L_target). Blocks
        within this threshold stay m_b = 1 so the one-bin fast paths remain active
        for short blocks and coldspots. Wider blocks use a grid centred on the genetic
        midpoint. The surrogate proposes moves. Acceptance scores every site exactly.
    surrogate_max_bins_per_block: upper bound on surrogate sub-bins per prepared
        block (bins).
    sweep_limit: sweeps per fixed-K search; reaching it records nonconvergence.
    window_work_coefficient: positive dimensionless C in the per-template charged-work
        bound C * N * W * b^2 * max(K, R)^3. N is full sample count, W template unit
        count, b largest actual bin count, K current founder count, and R largest
        actual alphabet. One account covers every focal, its exact attempt and its seeded search. Exhaustion in
        the count pass discards the entire component refinement/count attempt,
        preserves input rows and families, and releases unevaluated source domains.
        The value 2^25 is the next power of two above twice the largest measured
        normalized charge in a 98-component census. It is neither a biological
        threshold nor a FLOP count or a bound on component fits/windows.
    alternative_branches: complete same-level count continuations, including the
        ordinary path and incoming panels. The shared 16-leaf budget retains a whole
        unresolved class when its full expansion would exceed the budget. Branches
        reuse labelled fixed-K fits on identical inputs. Independent count histories
        run concurrently when two or more exist, with their results taken in input
        order; a component whose work account stops under that schedule is run again
        sequentially (count._concurrently).
    genotype_error: robust emission's uniform-genotype mixture probability (0.01):
        max(log(0.99 P + 0.01/3), -2). Recorded, not varied.
    reset_rate: ancestry-reset opportunities per Morgan per homologue (the run's copying rate, 2.0); an
        edge of d Morgans has hazard reset_rate x d (component_workspace.map_hazards).
    map_probability_floor: smallest per-edge reset probability before gap
        composition, keeping switch costs finite at equal map positions.
    polish: after count selection, refit the decided panel and its same-K equal-F
        alternatives by one forward-first search. At every ordinary fixed point,
        offer beam escapes (beam.WindowBeam), long one-founder moves with one private
        correction (LONG_WINDOW_MORGANS clamped to [LONG_WINDOW_MIN, LONG_WINDOW_MAX]),
        and fine-window/suffix bridges. Count-pass fits use
        the ordinary window programmes. Polish never changes K or re-evaluates count
        decisions. Work exhaustion keeps the count panel unpolished and is recorded.
    deletion_screen_cap: maximum unrefitted-F0-screened deletion candidates refitted
        per count round (plus members sharing the cap-th candidate's refine_F tie class
        up to ``2 * deletion_screen_cap`` total). Cached self-gate rejections and
        low-distinctness candidates each have their own doubled cap. The union
        can exceed that cap. Include the last eligible deletion when
        it alone remains outside the union and the result fits the doubled cap.
        This keeps each round O(N L K^3).
    deletion_gallop_start: consecutive accepted single-founder deletions required
        before switching from step=1 probes to refitted galloping and binary search on
        K; keeps K_drop <= 1 on the step=1 fast path and bounds rounds to O(log K).
    """

    surrogate_one_bin_morgans: float = field(default=DEFAULT_SURROGATE_ONE_BIN_MORGANS, metadata={"provenance": (
        "Maximum prepared-block genetic span (Morgans) kept as a single surrogate bin (0.25 cM, matching discovery H2 "
        "L_target). Wider blocks use a grid centred on the genetic midpoint.")})
    surrogate_max_bins_per_block: int = field(default=DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK, metadata={
        "provenance": "Upper bound on surrogate bins per block. The centred grid uses the largest odd cap within this limit."})
    sweep_limit: int = field(default=100, metadata={
        "provenance": "Maximum sweeps per fixed-K search (sweeps); reaching it records nonconvergence."})
    window_work_coefficient: int = field(default=DEFAULT_WINDOW_WORK_COEFFICIENT, metadata={"provenance": (
        "Dimensionless work coefficient; next power of two above twice the 98-component normalized-charge maximum.")})
    alternative_branches: int = field(default=16, metadata={
        "provenance": ("Count-continuation leaf budget (histories); overflow retains the unresolved class. Independent "
                       "histories run concurrently, results in input order; a stopped work account reruns them in "
                       "sequence.")})
    genotype_error: float = field(default=DEFAULT_GENOTYPE_ERROR, metadata={"provenance": (
        "Uniform-genotype mixture probability (0.01) in the fixed robust emission; recorded for validation.")})
    reset_rate: float = field(default=DEFAULT_RESET_RATE, metadata={"provenance": (
        "Ancestry-reset opportunities per Morgan per homologue; multiplies each physical-edge map distance.")})
    map_probability_floor: float = field(default=MAP_PROBABILITY_FLOOR, metadata={
        "provenance": "Per-edge reset probability floor; keeps equal-map-position switch costs finite."})
    polish: bool = field(default=True, metadata={
        "provenance": "Boolean post-count fixed-K polish switch; offers extra move families without changing K."})
    deletion_screen_cap: int = field(default=DEFAULT_DELETION_SCREEN_CAP, metadata={
        **_SI,
        "units": "candidates",
        "provenance": (
            "Maximum unrefitted-F0-screened deletion candidates refitted per round (plus the refine_F tie class "
            "at the cut capped at <= 2 * deletion_screen_cap in deterministic mirror-symmetric canonical order). "
            "Cached self-gate rejections and low-distinctness candidates are independently capped at the same "
            "limit before taking the union. When only one eligible "
            "candidate remains and the full set fits the doubled cap, refit that candidate too. "
            "The original screen with cap 6 gave 0/2,444 total-margin "
            "flips across the 9-arm v4.45.0 scan after c=4 flipped chr13 l2/00006 r0 in the 13-row TroMau gate replay."),
    })
    deletion_gallop_start: int = field(default=DEFAULT_DELETION_GALLOP_START, metadata={
        **_SI,
        "units": "rounds",
        "provenance": (
            "Consecutive accepted single-founder drops before switching to refitted galloping and binary search "
            "on K; 2 preserves the step=1 trajectory when K_drop <= 1 (99.7% of components)."),
    })

    def __post_init__(self) -> None:
        require_positive(self.surrogate_one_bin_morgans, "surrogate_one_bin_morgans", error=ValueError)
        require_int(self.surrogate_max_bins_per_block, "surrogate_max_bins_per_block", low=1, error=ValueError)
        require_int(self.deletion_screen_cap, "deletion_screen_cap", low=1, error=ValueError)
        require_int(self.deletion_gallop_start, "deletion_gallop_start", low=1, error=ValueError)


# Long-repair donor/beam widths in paths.
LONG_DONORS = 2
LONG_BEAM_WIDTH = 16
POLISH_BEAM_WIDTH = 64
# Outward deletion-bound allowance relative to the total score scale.
COUNT_BOUND_RELATIVE = 1e-8
# Cost-only storage/planning constants: bytes unless named ENTRIES.
BRIDGE_BATCH_BYTES = 256 << 20
WINDOW_STORE_MIN_BYTES = 256 << 20
WINDOW_STORE_MAX_BYTES = 8 << 30
WINDOW_STORE_TEMPLATE_BYTES = 8 << 10
WINDOW_STORE_ENTRY_OVERHEAD = 512
WINDOW_STORE_TRACK_BYTES = 112
WINDOW_STORE_TRACKED_FITS = 128
POLISH_SHARE_MIN_BYTES = 64 << 20
POLISH_SHARE_MAX_BYTES = 2 << 30
POLISH_SHARE_TEMPLATE_BYTES = 2 << 10
# Standing-offer gain tables of a search (one per pass orientation): slots per window template and the smallest
# table (rounded up to a power of two). In replays of captured refinement components the tables evicted under 0.1 %
# of their inserts at K 15-30 on simulated crosses and 11-16 % on a hybrid cross at K 27-28. Runtime only: a missing
# entry recomputes the same gains.
GAIN_CACHE_TEMPLATE_SLOTS = 32
GAIN_CACHE_MIN_SLOTS = 1024
# Cumulative exact score miss admissions per component, shared by continuation branches.
# Both limits bound storage only; saturation recomputes the same score. The byte
# allowance keeps long panel keys from dominating small score vectors.
SCORE_LEDGER_ENTRIES = 4096
# Retained miss allowance (bytes), reserved once per component. A fixed 64 MiB
# bounds multiplied component residence; large keys reduce the admitted count.
SCORE_LEDGER_BYTES = 64 << 20
# Conservative bytes per miss for dictionary storage, admission counters
# and allocator slack; tuple/int keys and ndarray storage are charged separately.
SCORE_LEDGER_ENTRY_OVERHEAD = 512
FAMILY_BYTES = 1 << 30
COUNT_FANOUT_BYTES = 4 << 30
# Per-unit factored dominance table byte cap (A[cap, parents, samples] float64, K-independent).
DOMINANCE_CACHE_BYTES = 128 << 20
# Cross-segment carry-buffer (row_all/cnt_all/scale_all) and per-segment focal-patch byte caps in gains.py.
GAIN_CARRY_BYTES = 128 << 20
GAIN_PATCH_BYTES = 32 << 20
# Seed-count cap applied to the Phase-15 seeded-fallback work debit so it stays O(N) against work_budget.
SEED_DEBIT_CAP = 256
# O(K) structural guards enforcing R = O(K) per-unit alphabets and M_p = O(K) per-junction proposals (R-NEW-5).
MAX_ALPHABET_MIN = 256
MAX_ALPHABET_PER_FOUNDER = 16
MAX_JUNCTION_PROPOSALS_MIN = 64
MAX_JUNCTION_PROPOSALS_PER_FOUNDER = 8


# Per-unit canonical-fixing probe cap applied only to intermediate R-3b (step >= 2) refit probes (and their
# overshoot-guard probes so target + 1 and target are compared symmetrically) so composing _canonical_restricted
# with O(log K) deletion rounds stays O(K^3 log K) rather than O(K^3 log^2 K) (R-NEW-1 / ACT-05).
INTERMEDIATE_FIXING_PROBE_CAP = 1
# Maximum re-entries into R-3b galloping/binary search when the post-gallop exact step-1 confirmation accepts
# deletion_gallop_start consecutive drops (e.g. from non-monotone multi-step thresholds or capped-to-exact refit
# shifts); keeps total deletion rounds strictly O(log K) (ACT-05 / A01a-K1).
DELETION_GALLOP_MAX_REENTRIES = 3
# Minimum retained panel count when an incoming alternative-panel family overflows alternative_branches.
INCOMING_OVERFLOW_PANEL_MIN = 16


def incoming_panel_cap(founders: int) -> int:
    """Maximum retained panels in an overflowing incoming-root family (matches gap_refit's _rebind_panel_cap)."""
    return max(INCOMING_OVERFLOW_PANEL_MIN, 2 * max(1, int(founders)))


def alphabet_row_limit(founders: int) -> int:
    """Maximum admissible candidate-row alphabet size for ``founders`` to preserve O(K^3) refinement bounds."""
    return max(MAX_ALPHABET_MIN, MAX_ALPHABET_PER_FOUNDER * max(1, int(founders)))


def junction_proposal_limit(founders: int) -> int:
    """Maximum admissible anchored proposals per junction for ``founders`` to preserve O(K^3) acceptance bounds."""
    return max(MAX_JUNCTION_PROPOSALS_MIN, MAX_JUNCTION_PROPOSALS_PER_FOUNDER * max(1, int(founders)))

PARAMETER_PROVENANCE = {
    "HYBRID_FRONTIER": (
        "Kept paths. In component replays of two known-truth simulations (6 and 30 founders) 1.05% and 3.4% of "
        "templates exceeded it, and every released panel row equalled the exact programme's; the templates of a real "
        "chromosome with 27 to 30 local founders all exceeded it."),
    "SEED_STARTS": (
        "Whole-wish starts (paths); six whole plus six restriction starts match exact gain on all six captured K13-K28 "
        "templates; three plus three reach 95.5% at K28."),
    "INTERVAL_SEED_STARTS": (
        "Restriction starts (paths); six whole plus six restriction starts match exact gain on all six captured "
        "K13-K28 templates; three plus three reach 95.5% at K28."),
    "SEEDED_SEARCH_MAX_SEEDS": (
        "Maximum distinct candidate seeds (paths) passed to seeded_search.interval_scores per focal "
        "(incumbent plus highest carrier-count wishes, ties broken by canonical before order); "
        "bounds interval_scores to O(N) while leaving cohorts with <= 128 distinct seeds unchanged."),
    "RELEVANCE_MARGIN": "Relative arithmetic allowance (dimensionless) for background relevance comparisons.",
    "LOCAL_ITERATIONS": "Single-unit ascent limit per start (iterations); bounds improvement-chain work.",
    "BOX_ARITHMETIC_MARGIN": (
        "Dimensionless relative margin between box-bound and programme sums; certifies only clear bounds."),
    "CONTENT_FULL_ROUNDS": (
        "Full content reranking cap per junction (rounds); remaining candidates follow the last full ranking."),
    "EXCHANGE_ROUNDS": "Suffix-exchange acceptance cap per junction (rounds).",
    "DEFAULT_WINDOW_WORK_COEFFICIENT": (
        "Dimensionless per-template work coefficient, above twice the measured normalized-charge maximum."),
    "DEFAULT_SURROGATE_ONE_BIN_MORGANS": (
        "Maximum prepared-block span (Morgans) kept as a single surrogate bin (0.25 cM, matching H2 L_target)."),
    "DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK": "Maximum surrogate sub-bins per prepared block (bins).",
    "FINE_WINDOW_MORGANS": "Fine proposal window target width (Morgans; 1.5 cM).",
    "FINE_WINDOW_MIN": "Lower clamp of fine proposal window width (prepared blocks).",
    "FINE_WINDOW_MAX": "Upper clamp of fine proposal window width (prepared blocks).",
    "COARSE_WINDOW_MORGANS": "Coarse proposal window target width (Morgans; 8.0 cM).",
    "COARSE_WINDOW_MIN": "Lower clamp of coarse proposal window width (L1 spans).",
    "COARSE_WINDOW_MAX": "Upper clamp of coarse proposal window width (L1 spans).",
    "LONG_WINDOW_MORGANS": "Long-repair proposal window target width (Morgans; 12.0 cM).",
    "LONG_WINDOW_MIN": "Lower clamp of long-repair proposal window width (prepared blocks).",
    "LONG_WINDOW_MAX": "Upper clamp of long-repair proposal window width (prepared blocks).",
    "LONG_CORRECTION_MIN": "Lower clamp of private correction width for a long offer (prepared blocks).",
    "LONG_CORRECTION_MAX": "Upper clamp of private correction width for a long offer (prepared blocks).",
    "LONG_DONORS": "Screened correction donors per long offer (founder paths).",
    "LONG_BEAM_WIDTH": "Retained partial paths in the long-window beam (paths).",
    "POLISH_BEAM_WIDTH": "Retained partial paths in the polish escape beam (paths).",
    "COUNT_BOUND_RELATIVE": "Dimensionless relative outward allowance on aggregate count bounds.",
    "BRIDGE_BATCH_BYTES": "Message-byte budget per batch of bridge precursor scoring (bytes).",
    "WINDOW_STORE_MIN_BYTES": "Smallest window-result store budget of a component (bytes).",
    "WINDOW_STORE_MAX_BYTES": "Largest window-result store budget of a component (bytes).",
    "WINDOW_STORE_TEMPLATE_BYTES": (
        "Window-result store budget per window template and squared founder count (bytes); replays of captured "
        "components with incoming-root, continuation and polish alternatives stored 3.5-9.4 KiB per template and K^2 "
        "for every distinct solve of the whole component."),
    "WINDOW_STORE_ENTRY_OVERHEAD": "Bookkeeping charge per stored window result beyond its payload (bytes).",
    "WINDOW_STORE_TRACK_BYTES": "Bookkeeping charge per window-store key tracked for a count fit (bytes).",
    "WINDOW_STORE_TRACKED_FITS": (
        "Most recent count fits whose window-store keys are tracked for pinning (fits); covers the refits of a few "
        "concurrent K = 30 deletion rounds."),
    "POLISH_SHARE_MIN_BYTES": "Smallest budget of the polish answers shared by a component's polish fits (bytes).",
    "POLISH_SHARE_MAX_BYTES": "Largest budget of the polish answers shared by a component's polish fits (bytes).",
    "POLISH_SHARE_TEMPLATE_BYTES": "Shared polish-answer budget per window template and squared founder count (bytes).",
    "SCORE_LEDGER_ENTRIES": (
        "Cumulative per-sample/shadow score miss admissions per component (entries); fitted publications remain "
        "unconditional."),
    "SCORE_LEDGER_BYTES": (
        "Retained miss-score allowance per component (bytes), including vectors, panel keys and metadata; reserved "
        "once across branches."),
    "SCORE_LEDGER_ENTRY_OVERHEAD": (
        "Conservative miss-entry bookkeeping allowance (bytes) for dictionary storage, admission counters and "
        "allocator slack."),
    "FAMILY_BYTES": "Shadow-family scoring array budget (bytes); larger families are scored member by member.",
    "COUNT_FANOUT_BYTES": (
        "Concurrent count-scoring and shadow-decision transient budget (bytes); larger items run alone."),
    "DOMINANCE_CACHE_BYTES": (
        "Byte cap (bytes) on window_dp's per-unit factored cross-parent dominance table A[cap, parents, samples]."),
    "GAIN_CARRY_BYTES": (
        "Byte cap (bytes) on candidate_gains' cross-segment carry arrays (row_all, cnt_all, scale_all)."),
    "GAIN_PATCH_BYTES": (
        "Byte cap (bytes) on _build_cand_patch's focal-pair dosage override slab per segment wave."),
    "SEED_DEBIT_CAP": (
        "Seed-count cap (paths) on the Phase-15 seeded-fallback work debit so it scales O(N) with work_budget."),
    "MAX_ALPHABET_MIN": (
        "Minimum per-unit candidate-row alphabet guard (rows) at small founder counts K."),
    "MAX_ALPHABET_PER_FOUNDER": (
        "Linear per-founder factor (rows/founder) guarding per-unit alphabets R <= O(K)."),
    "MAX_JUNCTION_PROPOSALS_MIN": (
        "Minimum per-junction proposal guard (proposals) at small founder counts K."),
    "MAX_JUNCTION_PROPOSALS_PER_FOUNDER": (
        "Linear per-founder factor (proposals/founder) guarding per-junction proposals M_p <= O(K)."),
    "DEFAULT_DELETION_SCREEN_CAP": (
        "Default F0-screened deletion candidate cap per count round (candidates); chosen via the 13-row TroMau "
        "gate replay (c=4 produced 1 flip on chr13 l2/00006 r0; c=6 eliminates the sole total-margin flip)."),
    "DEFAULT_DELETION_GALLOP_START": (
        "Default consecutive accepted single-founder drops before refitted galloping and binary search (rounds)."),
    "INTERMEDIATE_FIXING_PROBE_CAP": (
        "Per-unit _canonical_restricted probe cap (probes/unit) on intermediate R-3b (step >= 2) deletion probes and "
        "their overshoot-guard probes; keeps start, step=1, K_drop <= 1 and polish exact while preventing "
        "O(K^3 log^2 K) composition and eliminating step=2 guard asymmetry."),
    "DELETION_GALLOP_MAX_REENTRIES": (
        "Maximum re-entries (iterations) into R-3b galloping/binary search after post-gallop step=1 confirmation "
        "accepts deletion_gallop_start consecutive drops; bounds total deletion rounds to O(log K)."),
    "INCOMING_OVERFLOW_PANEL_MIN": (
        "Lower bound (panels) on retained panels max(16, 2 * K) when an incoming alternative family overflows "
        "alternative_branches, matching gap_refit's _rebind_panel_cap."),
}
