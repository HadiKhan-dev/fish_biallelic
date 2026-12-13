"""Named column indices and frozen numerical constants for the budget pedigree subsystem.

Method: docs/methods/pedigree.md#pd18.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BudgetConstants:
    """Frozen scaling and normalization constants for budget pedigree feature builders and guards."""

    h_scale: float = field(
        default=10.0,
        metadata={
            "provenance": "PD18; rational scaling h / (h + h_scale) keeps contig and component counts bounded in [0, 1).",
            "units": "contigs",
        },
    )
    b_scale: float = field(
        default=200.0,
        metadata={
            "provenance": "PD18; rational scaling b / (b + b_scale) keeps genome bin counts bounded in [0, 1).",
            "units": "bins",
        },
    )
    corrob_scale: float = field(
        default=4.0,
        metadata={
            "provenance": "PD18; rational scaling cnt / (cnt + corrob_scale) bounds local family corroboration GBDT inputs.",
            "units": "samples",
        },
    )
    volatility_run_scale: float = field(
        default=3.0,
        metadata={
            "provenance": "PD18; exponential run-length decay scale in mirror-symmetric directional volatility.",
            "units": "bins",
        },
    )
    exposure_reference_peers: float = field(
        default=19.0,
        metadata={
            "provenance": "PD18; reference peer count (N_ref - 1 at N_ref = 20) anchoring N-invariant mean-pair exposure.",
            "units": "samples",
        },
    )
    generation_scale: float = field(
        default=0.30 / 19.0,
        metadata={
            "provenance": "PD18; N-invariant generation-gap withholding scale in competition.withhold.",
            "units": "dimensionless",
        },
    )
    set_unexplained_scale: float = field(
        default=0.16 / 19.0,
        metadata={
            "provenance": "PD18; N-invariant unexplained-exposure scale for second-parent-set risk inflation.",
            "units": "dimensionless",
        },
    )
    set_unexplained_weight: float = field(
        default=3.0 * 19.0,
        metadata={
            "provenance": "PD18; N-invariant exponential decay rate for unexplained exposure in second-parent-set scoring.",
            "units": "dimensionless",
        },
    )
    reuse_scale: float = field(
        default=0.45,
        metadata={
            "provenance": "PD18; per-donor intact-copy reuse penalty scale.",
            "units": "dimensionless",
        },
    )
    flat_reuse_weight: float = field(
        default=11.0,
        metadata={
            "provenance": "PD18; flat-donor interaction weight for per-donor reuse downweighting.",
            "units": "dimensionless",
        },
    )
    overlap_weight: float = field(
        default=18.0,
        metadata={
            "provenance": "PD18; normalized sibling-overlap weight in single.evidence.",
            "units": "dimensionless",
        },
    )
    flat_reference_samples: float = field(
        default=16.0,
        metadata={
            "provenance": "PD18; reference cohort size mapping mean donor flatness to N-invariant effective flat mass.",
            "units": "samples",
        },
    )
    diffuse_scale: float = field(
        default=0.25,
        metadata={
            "provenance": "PD18; Herfindahl dominance concentration scale in postgraph link scoring.",
            "units": "dimensionless",
        },
    )
    panel_mass_scale: float = field(
        default=2.0 / 19.0,
        metadata={
            "provenance": "PD18; normalized cohort support scale in uncertainty.account_for_noise.",
            "units": "dimensionless",
        },
    )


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
REUSE_SCALE: float = BUDGET_CONSTANTS.reuse_scale  # per-donor reuse scale
FLAT_REUSE_WEIGHT: float = BUDGET_CONSTANTS.flat_reuse_weight  # flat-donor reuse interaction weight
OVERLAP_WEIGHT: float = BUDGET_CONSTANTS.overlap_weight  # normalized sibling-overlap weight in single.evidence
FLAT_REFERENCE_SAMPLES: float = BUDGET_CONSTANTS.flat_reference_samples  # reference cohort scale for mean flatness
DIFFUSE_SCALE: float = BUDGET_CONSTANTS.diffuse_scale  # Herfindahl concentration scale in postgraph
PANEL_MASS_SCALE: float = BUDGET_CONSTANTS.panel_mass_scale  # normalized support scale in uncertainty

# Dyad summary table column indices (`dyad[c, j, col]`).
D_KNOWN: int = 0  # jointly observed bins between c and j
D_INCOMPATIBLE: int = 1  # bins where c and j share no allele
D_IDENTICAL: int = 2  # bins where c and j carry identical unordered genotypes
D_DONOR_HOMO: int = 3  # jointly observed bins where donor j is homozygous
D_EXPOSED: int = 4  # bins where c carries an allele not carried by j (exposed)
D_DONOR_CHANGES: int = 5  # donor state transitions along components
D_FORCED_EXCHANGES: int = 6  # forced transmission-track switches along components
D_LONGEST_TRACT: int = 7  # longest contiguous incompatible tract length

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
X_COPARENT_VOTE: int = 69  # co-parent reciprocal vote count
X_PAIR_FAMILY_VOTES: int = 70  # family corroboration vote count for best pair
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

# Packaged fitted-model `.npz` schema version (v2 embeds schema_version, n_features, feature_names).
MODEL_SCHEMA_VERSION: int = 2
