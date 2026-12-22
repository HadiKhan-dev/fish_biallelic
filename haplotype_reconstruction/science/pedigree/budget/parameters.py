"""Named column indices and frozen numerical constants for the budget pedigree subsystem.

Method: docs/methods/pedigree.md#pd18.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BudgetConstants:
    """Frozen scaling and normalization constants for budget pedigree feature builders and guards."""

    h_scale: float = field(default=10.0, metadata={"units": "contigs",
        "provenance": "PD18; rational scaling h / (h + h_scale) keeps contig and component counts bounded in [0, 1)."})
    b_scale: float = field(default=200.0, metadata={"units": "bins",
        "provenance": "PD18; rational scaling b / (b + b_scale) keeps genome bin counts bounded in [0, 1)."})
    corrob_scale: float = field(default=4.0, metadata={"units": "samples", "provenance": (
        "PD18; rational scaling cnt / (cnt + corrob_scale) bounds local family corroboration GBDT inputs.")})
    volatility_run_scale: float = field(default=3.0, metadata={"units": "bins",
        "provenance": "PD18; exponential run-length decay scale in mirror-symmetric directional volatility."})
    exposure_reference_peers: float = field(default=19.0, metadata={"units": "samples",
        "provenance": "PD18; reference peer count (N_ref - 1 at N_ref = 20) anchoring N-invariant mean-pair exposure."})
    generation_scale: float = field(default=0.30 / 19.0, metadata={"units": "dimensionless",
        "provenance": "PD18; N-invariant generation-gap withholding scale in competition.withhold."})
    set_unexplained_scale: float = field(default=0.16 / 19.0, metadata={"units": "dimensionless",
        "provenance": "PD18; N-invariant unexplained-exposure scale for second-parent-set risk inflation."})
    set_unexplained_weight: float = field(default=3.0 * 19.0, metadata={"units": "dimensionless", "provenance": (
        "PD18; N-invariant exponential decay rate for unexplained exposure in second-parent-set scoring.")})
    recurrence_draws: int = field(default=3, metadata={"units": "draws", "provenance": (
        "PD18; independent shared-resolution comparisons required for whole-genotype recurrence. "
        "Three retain the allele gradient while approximating inherited genotype frequency on simulated panels.")})
    reuse_scale: float = field(default=0.45, metadata={"units": "dimensionless",
        "provenance": "PD18; per-donor intact-copy reuse penalty scale."})
    flat_reuse_weight: float = field(default=11.0, metadata={"units": "dimensionless",
        "provenance": "PD18; flat-donor interaction weight for per-donor reuse downweighting."})
    overlap_weight: float = field(default=18.0, metadata={"units": "dimensionless",
        "provenance": "PD18; normalized sibling-overlap weight in single.evidence."})
    flat_reference_samples: float = field(default=16.0, metadata={"units": "samples",
        "provenance": "PD18; reference cohort size mapping mean donor flatness to N-invariant effective flat mass."})
    diffuse_scale: float = field(default=0.25, metadata={"units": "dimensionless",
        "provenance": "PD18; Herfindahl dominance concentration scale in postgraph link scoring."})
    name_conflict_weight: float = field(default=300.0, metadata={"units": "per unit of single-donor conflict",
        "provenance": "PD18. Inflate the calibrated singleton risk for observed conflict with the named donor."})
    trio_contigs: int = field(default=12, metadata={"units": "contigs", "provenance": (
        "PD18. Lower boundary of the long-panel trio qualification experiments.")})
    transmission_bins: int = field(default=512, metadata={"units": "bins", "provenance": (
        "PD18. Require a substantial marker panel as well as multiple contigs.")})
    partial_contigs: int = field(default=20, metadata={"units": "contigs", "provenance": (
        "PD18. Require more segregation evidence for an open count than for a joint trio.")})
    transmission_coverage: float = field(default=0.5, metadata={"units": "fraction of bins", "provenance": (
        "PD18. Require callable evidence across at least half the panel for each comparison used as an anchor.")})
    transmission_conflict: float = field(default=0.001, metadata={"units": "fraction of callable evidence",
        "provenance": "PD18. Upper mismatch rate in a near-complete transmission. Distinct from the error budget."})
    trio_separation: float = field(default=0.02, metadata={"units": "fraction of callable evidence",
        "provenance": "PD18. Minimum trio advantage, reverse incompatibility and separation of its two donors."})
    donor_exchanges: float = field(default=0.05, metadata={"units": "forced switches per contig",
        "provenance": "PD18. Require evidence of transmission from both homologues of each named donor."})
    exposed_copy: float = field(default=0.05, metadata={"units": "fraction of evidence",
        "provenance": "PD18. Require child material outside the nominated donor, relative to bins for trios and "
        "callable mass for open counts."})
    trio_heterozygosity: float = field(default=0.25, metadata={"units": "fraction of bins",
        "provenance": "PD18. Each donor must carry distinguishable copies on a substantial part of the panel."})
    partial_heterozygosity: float = field(default=0.5, metadata={"units": "fraction of callable evidence",
        "provenance": "PD18. Distinguishable donor copies when a second parent is unavailable."})
    partial_novelty: float = field(default=0.1, metadata={"units": "changes per contig",
        "provenance": "PD18. Minimum excess of child over donor genotype changes, separately from forced switches."})
    alternate_conflict: float = field(default=0.005, metadata={"units": "fraction of callable evidence",
        "provenance": "PD18. Minimum conflict needed to distinguish another donor from a near-complete transmission."})
    ancestor_conflict: float = field(default=0.05, metadata={"units": "fraction of callable evidence",
        "provenance": "PD18. Each of the proposed donor's two parents must be inconsistent as a direct parent."})
    relative_identity: float = field(default=0.5, metadata={"units": "fraction of callable evidence",
        "provenance": "PD18. Withhold when a close match over at least half the evidence contradicts the donor."})
    additional_donors: int = field(default=2, metadata={"units": "other candidate donors",
        "provenance": "PD18. Require transmissions through multiple distinct relatives of a marginal donor."})
    substantial_conflict: float = field(default=0.01, metadata={"units": "fraction of callable evidence",
        "provenance": "PD18. Check for a skipped generation when one donor has substantial dyad conflict."})
    clean_peer_trios: int = field(default=2, metadata={"units": "other children", "provenance": (
        "PD18. Require replicated low trio mismatch elsewhere before interpreting a local conflict. "
        "This protects panels where painting error raises conflict throughout.")})
    conflict_multiple: float = field(default=3.0, metadata={"units": "dimensionless",
        "provenance": "PD18. Required pair advantage relative to its less compatible donor in that check."})
    qualified_pair_risk: float = field(default=6e-05, metadata={"units": "probability", "provenance": (
        "PD18. Rounded upper family error estimate among qualifying trios, covering both established and added pairs.")})
    qualified_partial_risk: float = field(default=0.0004, metadata={"units": "probability", "provenance": (
        "PD18. Rounded upper family error estimate among added open-count donor statements.")})
    later_pair_risk: float = field(default=0.0005, metadata={"units": "probability", "provenance": (
        "PD18. Family error allowance for newly named pairs that depend on earlier pair additions.")})
    regraded_pair_risk: float = field(default=0.0001, metadata={"units": "probability", "provenance": (
        "PD18. Separate family error allowance for existing pairs supported by earlier additions.")})


BUDGET_CONSTANTS = BudgetConstants()

# Module-level scalar bindings for Numba @njit kernels (exact mirrors of BUDGET_CONSTANTS).
H_SCALE: float = BUDGET_CONSTANTS.h_scale  # contig/component count rational scale
B_SCALE: float = BUDGET_CONSTANTS.b_scale  # bin count rational scale
CORROB_SCALE: float = BUDGET_CONSTANTS.corrob_scale  # local family corroboration rational scale
VOLATILITY_RUN_SCALE: float = BUDGET_CONSTANTS.volatility_run_scale  # directional volatility run decay scale
EXPOSURE_REFERENCE_PEERS: float = BUDGET_CONSTANTS.exposure_reference_peers  # N_ref - 1 reference peer count
GENERATION_SCALE: float = BUDGET_CONSTANTS.generation_scale  # N-invariant generation-gap scale
SET_UNEXPLAINED_SCALE: float = BUDGET_CONSTANTS.set_unexplained_scale  # N-invariant set unexplained scale
SET_UNEXPLAINED_WEIGHT: float = BUDGET_CONSTANTS.set_unexplained_weight  # N-invariant set unexplained decay
RECURRENCE_DRAWS: int = BUDGET_CONSTANTS.recurrence_draws
REUSE_SCALE: float = BUDGET_CONSTANTS.reuse_scale  # per-donor reuse scale
FLAT_REUSE_WEIGHT: float = BUDGET_CONSTANTS.flat_reuse_weight  # flat-donor reuse interaction weight
OVERLAP_WEIGHT: float = BUDGET_CONSTANTS.overlap_weight  # normalized sibling-overlap weight in single.evidence
FLAT_REFERENCE_SAMPLES: float = BUDGET_CONSTANTS.flat_reference_samples  # reference cohort scale for mean flatness
DIFFUSE_SCALE: float = BUDGET_CONSTANTS.diffuse_scale  # Herfindahl concentration scale in postgraph
NAME_CONFLICT_WEIGHT: float = BUDGET_CONSTANTS.name_conflict_weight

# Dyad summary table column indices (`dyad[c, j, col]`).
D_KNOWN: int = 0  # effective mass with affirmative or conflicting transmission evidence
D_INCOMPATIBLE: int = 1  # conflict mass for sharing at least one copy
D_IDENTICAL: int = 2  # bins where c and j carry identical unordered genotypes
D_DONOR_HOMO: int = 3  # supported homozygous donor mass
D_EXPOSED: int = 4  # bins where c carries an allele not carried by j (exposed)
D_DONOR_CHANGES: int = 5  # donor state transitions along components
D_FORCED_EXCHANGES: int = 6  # forced transmission-track switches along components
D_LONGEST_TRACT: int = 7  # longest incompatible tract length
D_DONOR_HET: int = 8  # supported heterozygous donor mass, excluding unknown comparisons

# Observed panel feature table column indices (`x[c, col]`, width 118).
X_PAIR_ERROR: int = 0  # best candidate pair mismatch rate
X_PAIR_GAP: int = 1  # gap between second-best and best pair mismatch rate
X_PAIR_REVERSE: int = 2  # reverse-pair incompatibility rate
X_PAIR_LONGEST_TRACT: int = 12  # best pair longest incompatible tract fraction
X_PAIR_COVERAGE: int = 14  # best pair joint bin coverage fraction
X_PANEL_MASS: int = 25  # leave-one-out panel mean observed mass
X_PANEL_HET: int = 28  # leave-one-out panel heterozygosity rate
X_PANEL_UNEXPLAINED: int = 30  # leave-one-out panel unexplained peer rate
X_PANEL_ERROR: int = 32  # leave-one-out panel peer error rate
X_PAIR_REPEAT: int = 36  # count of samples sharing the same best pair
X_PAIR_NOVELTY: int = 42  # best pair novelty score
X_PAIR_EXCHANGE_DIFF: int = 45  # best pair forced-exchange difference
X_OPPORTUNITY: int = 50  # coverage-weighted segregation opportunity in nats
X_COPARENT_CONFLICT: int = 68  # co-parent conflict rate
X_COPARENT_VOTE: int = 69  # strongest nomination linking the two proposed parents
X_PAIR_FAMILY_VOTES: int = 70  # family corroboration vote count for best pair
X_COPARENT_LINK: int = 71  # excess direct support for a generation gap between the proposed parents
X_PAIR_MIN_NOVELTY: int = 74  # minimum novelty across the two best-pair parents
X_PANEL_MEAN_NOVELTY: int = 75  # cohort mean novelty
X_SINGLE_DONOR: int = 78  # unique best single-donor index (-1 when absent or tied)
X_SINGLE_IN_BEST_PAIR: int = 79  # 1.0 when best single donor belongs to an optimal (possibly tied) pair
X_SINGLE_ERROR: int = 80  # best single-donor mismatch rate
X_SINGLE_TRACT: int = 81  # best single-donor longest incompatible tract fraction
X_SINGLE_COVERAGE: int = 82  # best single-donor joint coverage fraction
X_SINGLE_IDENTICAL: int = 83  # best single-donor identical-genotype rate
X_SINGLE_EXPOSED: int = 84  # best single-donor exposed-site rate
X_SINGLE_EXCHANGES: int = 85  # best single-donor forced-exchange rate
X_SINGLE_REV_EXCHANGES: int = 86  # best single-donor reverse forced-exchange rate
X_SINGLE_CHANGE_DIFF: int = 87  # best single-donor change-rate difference
X_SINGLE_CHANGES: int = 88  # best single-donor state-change rate
X_SINGLE_CHANGE_RATIO: int = 89  # best single-donor change ratio
X_SINGLE_FAMILY_VOTES: int = 92  # family corroboration vote count for best single donor
X_SINGLE_SCORE: int = 93  # best single-donor compatibility score
X_SINGLE_RUNNER: int = 96  # runner-up single-donor compatibility score
X_SINGLE_REVERSE_SCORE: int = 97  # reverse compatibility score of best single donor
X_SINGLE_EXCHANGE_DIFF: int = 98  # best single-donor exchange difference
X_WIDTH: int = 118  # total width of observed panel feature matrix

# Complement table column indices (`co[c, col]`).
CO_RESIDUAL: int = 0  # minimum residual complement mismatch rate
CO_CALLABLE: int = 1  # minimum callable bin fraction across observed complements

# Directional error-rate summary column indices (`er[i, col]`).
ER_ABA: int = 0  # immediate A-B-A bounce-back transition rate
ER_PRIVATE: int = 1  # private-allele rate (including homozygous private alleles)
ER_CHANGES: int = 2  # state-change transition rate
ER_VOLATILITY: int = 3  # mirror-symmetric transition run-length volatility
ER_COVERAGE: int = 4  # fraction of bins with both diploid tracks observed

# Assertion kind codes (`Claims.kind`).
KIND_UNRESOLVED: int = -1  # no assertion released
KIND_PAIR: int = 0  # both parents named (M2)
KIND_ZERO: int = 1  # zero sequenced parents (M0)
KIND_SINGLE: int = 2  # exactly one sequenced parent named (M1)
KIND_PARTIAL: int = 3  # one sequenced parent named, second parent left open

# Packaged fitted-model `.npz` schema version (v4 stores fitted lower and upper split endpoints).
MODEL_SCHEMA_VERSION: int = 4

# Maximum candidate parents per focal sample scored in the phase-2 trio scan of ``budget.scan.scan``
# (top half by oriented compatibility, remaining slots up to the cap by unoriented single-parent rate).
# Exact whenever ``N - 1 <= TRIO_SCAN_CANDIDATE_CAP``; scores at most O(N * (M + max(M, 256))² * B) trio work.
TRIO_SCAN_CANDIDATE_CAP: int = 128
