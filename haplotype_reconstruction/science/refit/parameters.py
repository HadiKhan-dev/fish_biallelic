"""Settings of the founder refit (a conditional correction of the founder alleles given the painting)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ...core.ties import WIDE_CLASS_QUANTA as WIDE_QUANTA

# Move-gain tie quantum (nats), carrier-scaled quantum (nats per carrier) and class width (quanta).
REFIT_TIE_QUANTUM = 2.0**-16
REFIT_TIE_QUANTUM_PER_CARRIER = 2.0**-18
# Sites per independent parallel task; each task owns one founder-pair table.
SITE_TILE = 1024
# Maximum keys for stable comparison sort (keys); depth <=12 beats eight radix passes here.
# Larger arrays use fixed-width radix sorting to keep round ordering linear in candidate count.
STABLE_SORT_COMPARISON_LIMIT = 4096
# 4.21 acceptance (ADVICE2 section 12): a called cell's prior error p_c is estimated per contig and per carrier class
# (scoring carriers at the painted state); these declare the classes and the estimator's grid, not tuned values.
CARRIER_CLASS_EDGES = (2, 3, 5, 9, 17, 33)
"""Lower edges of the carrier classes 2, 3-4, 5-8, 9-16, 17-32, 33+ (one carrier is class 0: never changed, since
one carrier cannot separate a wrong allele from a sample that does not carry the row there)."""
MINIMUM_CLASS_CELLS = 4096
"""A carrier class with fewer start-state cells pools with the next class of more carriers (the last with the one
before), so every coefficient rests on thousands of cells; a declared constant, not an estimate."""
GAIN_BIN_WIDTH = 0.05
"""Width (nats) of the start-state gain histogram the prior is estimated from: integer counts, the same on any
thread count; 0.05 nats moves a threshold of 5 to 15 nats by far less than its sampling error."""
GAIN_LIMIT = 60.0
"""Gains beyond +-60 nats fall in the end bins (ADVICE2 15.1 item 2): the likelihood of c is flat in G there (exp(-60)
is negligible, and for a large positive G the term is G + log c whatever G)."""
WEIGHT_BLOCK_BYTES = 1 << 30
"""Dimension-only working-set bound (bytes) of the held-out carrier weights (science.refit.weights): the painting's
mixed likelihoods at a component's selected sites are built for this many bytes of samples at a time; values do not
depend on it (samples are independent)."""

# 4.34 site allele-loss rates (science/refit/miss.py; lab434m M3-M5, review rev434a/c): declared identifiability-derived
# half-space grids at uniform step 0.1, not tuned values. The nuisance classes occupy the minority half-spaces
# (conversion c in (0, 1/2], site misfit d' in (0, 1/2], balance shift b in (0, 1/2)), while allele loss occupies the
# complementary half-space m in [1/2, 1): at least half of heterozygotes lose the allele, keeping its heterozygote mean
# (1 - m)/2 <= 1/4 strictly inside the balance-contested range so mild imbalance never leaks into loss, and strictly
# below 1 so the lost allele retains observable evidence.
MISS_RATE_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
# The conversion classes' rates c (one allele's reads read as the other at a site, every genotype; REF -> ALT and
# ALT -> REF share the grid and each rate's share): uniform step 0.1 on the minority half-space (0, 1/2] (above 1/2
# the converted reads become the majority and flip allele identity, aliasing allele loss).
MISS_CONVERSION_GRID = (0.1, 0.2, 0.3, 0.4, 0.5)
# The site-misfit class's redraw rates d' against the cohort law: uniform step 0.1 on (0, 1/2] (the founder genotype
# stays the majority branch, 1 - d' >= 1/2; above 1/2 the site-empirical redraw q dominates and aliases allele loss).
MISS_MISFIT_GRID = (0.1, 0.2, 0.3, 0.4, 0.5)
# The balance-shift class's heterozygote allele fractions b of the deficient allele: uniform step 0.1 on the open
# half-space (0, 1/2) (1 - b is the mirror direction, 1/2 is ordinary; b >= 0.1 stays above complete silencing, which
# is unidentifiable from loss at depth 1-2).
MISS_BALANCE_GRID = (0.1, 0.2, 0.3, 0.4)
# Sweep guard for coordinate ascent refitting a site's founder alleles for each class and rate; each flip strictly raises
# a finite-state log likelihood and ascent stops as soon as a sweep changes nothing (every replayed design converges in
# at most 6 sweeps).
MISS_ALLELE_SWEEPS = 32
# Depth bound of the heterozygote prefix tables (reads; dimension only: deeper cells continue the sums term by term).
MISS_COUNT_TABLE_DEPTH = 512
# The site-class shares start here (each minority class) ...
MISS_SHARE_START = 0.001
# ... and the share fit stops when a plain EM update from its shares moves no share by more than this (absolute) ...
MISS_SHARE_TOLERANCE = 1e-10
# ... or after this many Newton steps (a guard, never reached on the replays; the fit records its steps).
MISS_SHARE_ITERATIONS = 20000
# Sites per fixed chunk of the share fit's sums (dimension only: fixed chunks make the sums the same on any thread
# count).
MISS_SHARE_CHUNK = 4096
# Floor of a cell's mixed likelihood before its logarithm in the profiles (never binding at a positive outlier rate).
MISS_LOG_FLOOR = 1e-300
# Sites per gathered tile of the profiles (bounds the gathered counts and laws; no value depends on it).
MISS_SITE_TILE = 4096

# 4.38 per-founder read-yield channel (science/refit/yield_loss.py, science/shared/yield_loss.py): simultaneous
# full-K Quasi-Poisson EM over physical windows of total read depth (REF + ALT) and painted founder labels, strictly
# invariant under swapping REF and ALT.

# Physical half-widths (bp) of the multi-scale depth windows around each marker site: 150 bp captures short-read
# haplotype-local mapping bias and small indels; 1,000 bp pools depth across wider deletions at low coverage.
YIELD_WINDOWS_BP = (150, 1000)
# Family-wise omnibus Quasi-Poisson F-test significance level across YIELD_WINDOWS_BP (probability): Bonferroni-adjusted
# per window to YIELD_F_ALPHA / len(YIELD_WINDOWS_BP) (= 5e-4 for two windows), matching the 0.1% release error budget
# scale on clean Poisson and overdispersed nulls.
YIELD_F_ALPHA = 1e-3
# Relative founder read-yield threshold below which a founder at an F-test-active site is re-evaluated by the
# loss-only refit (dimensionless ratio to the upper-quartile intact founder scale; intact founders at or above this
# threshold retain their primary refit alleles).
YIELD_LOSS_THRESHOLD = 0.70
# Fixed EM iteration count for the simultaneous K-founder Poisson MLE and Gamma-regularized updates (iterations;
# strictly linear O(N * YIELD_EM_ITERS + K) per site). Kept at 14: on het-only complete deletions EM converges
# sublinearly (1/(t+1)), and PROTO-SWEEP verified that increasing YIELD_EM_ITERS or lowering YIELD_PRIOR_ALPHA
# degrades low-depth specificity without improving high-depth recall.
YIELD_EM_ITERS = 14
# Symmetric Gamma(alpha, alpha) pseudo-count prior (reads) shrinking each founder's regularized yield toward the site
# null rate at low haploid exposure. Note: on a het-only complete deletion with haploid exposure H, the Gamma(1, 1)
# posterior fixed point shrinks as O(1/sqrt(H)) (~1/sqrt(H + 1), rather than 1/(H + 1)); kept at 1.0 by design
# (PROTO-SWEEP falsified lowering YIELD_PRIOR_ALPHA).
YIELD_PRIOR_ALPHA = 1.0
# Lower clamp on normalized relative founder read yield rho_eff (dimensionless ratio, preventing 0/0 in ordered
# heterozygote yield fractions for completely deleted founders).
YIELD_RHO_FLOOR = 0.02
# Upper clamp on normalized relative founder read yield rho_eff before loss clamping (dimensionless ratio).
YIELD_RHO_CEILING = 4.0
# Quantile across well-carried founders at an active site that normalizes intact founders to unit scale (~1.0),
# strictly invariant to founder row permutation.
YIELD_REF_QUANTILE = 0.75
# Minimum expected haploid read exposure (reads) for a founder to enter the active-site reference scale quantile.
YIELD_MIN_EXPOSURE = 1.0
# Minimum sample mean depth floor (reads per site) preventing division by zero in expected-depth normalization.
YIELD_DEPTH_FLOOR = 1e-6

# 4.45 M-B16: 0/1-symmetric founder-conditioned allelic-dropout and copy-gain/paralog withholding
# (science/refit/yield_loss.py withhold_artefact_alleles; lab445 W0-P4). Every rule below reads the reads of the
# painted carriers of one called founder cell against the cell's current call; each is exactly invariant under
# swapping REF and ALT, founder-row and sample permutations, and linear in K and N per site.

# Discrete heterozygote allelic-dropout rate grid m in (0, 1) evaluated under H_A1 (flipping founder r -> 1 - x[r]
# with surviving heterozygotes at rate 1 - m and homozygote dropout at DROPOUT_HOM_FACTOR * m); strictly 0/1-symmetric.
DROPOUT_RATE_GRID = (0.50, 0.65, 0.80, 0.90, 0.96)
# Ratio of homozygote-to-heterozygote dropout rate under H_A1 (dimensionless, matching FR09 homozygote_factor scale).
DROPOUT_HOM_FACTOR = 0.02
# Per-carrier log-likelihood-ratio floor (nats) for a sample to count as a discrete supporter of H_A1 or H_par.
ARTEFACT_CARRIER_LLR = 0.5
# Single-founder H_A1 log-likelihood-ratio threshold (nats; requires >= RefitParameters.min_supporters carriers):
# the recall/specificity knee of the W0-P4 sweep (0 withheld cells on the 1.5x low-depth control).
DROPOUT_ROW_LLR = 9.0
# Per-row LLR floor (nats) for a founder to contribute to the multi-founder site-sum dropout gate.
DROPOUT_SITE_ROW_FLOOR = 2.0
# Multi-founder pooled H_A1 site-sum LLR threshold (nats; catches sites where >=2 true minor founders each retain
# only 1-2 surviving heterozygotes, requiring total discrete supporters >= RefitParameters.min_supporters).
DROPOUT_SITE_SUM_LLR = 12.0

# Family-wise omnibus Quasi-Poisson F-test significance level for the copy-gain depth concordance arm B2 (probability;
# Bonferroni-adjusted per window to YIELD_GAIN_F_ALPHA / len(YIELD_WINDOWS_BP) = 0.05). Relaxed relative to
# YIELD_F_ALPHA because B2 requires independent paralogous allele-imbalance concordance (PARALOG_GAIN_LLR): total depth
# and the allele balance given depth are conditionally independent under the clean diploid null.
YIELD_GAIN_F_ALPHA = 0.10
# Minimum unclamped normalized founder depth ratio rho_norm for copy-gain concordance arm B2 (dimensionless ratio).
COPY_GAIN_RHO_MIN = 1.40
# Paralogous-haplotype (1/2 on (r,r), balance-adjusted 1/3 and 2/3 on (r,p)) LLR threshold (nats) for Arm B1
# (homozygote excess-het; requires >= RefitParameters.min_supporters predicted-homozygous supporters).
PARALOG_HOM_LLR = 15.0
# Paralogous-haplotype LLR threshold (nats) for Arm B2 (copy-gain depth concordance; requires gain_rho >= COPY_GAIN_RHO_MIN
# and >= PARALOG_GAIN_MIN_SUPPORTERS total supporting carriers).
PARALOG_GAIN_LLR = 6.0
# Minimum rounded carrier-mass supporter count for copy-gain concordance arm B2 (samples).
PARALOG_GAIN_MIN_SUPPORTERS = 4
# Sites per streamed tile of the artefact withholding's gathered counts and laws (bounds transient RAM; no value
# depends on it).
ARTEFACT_SITE_TILE = 4096


@dataclass(frozen=True)
class RefitParameters:
    """Conditional founder correction given the released painting.

    The acceptance rule (4.21, ADVICE2 section 12): a called cell of carrier class c changes when the move's
    likelihood gain exceeds log((1 - p_c) / p_c), p_c the estimated per-contig prior that a called cell of that class
    is wrong (science.refit.refit.class_priors; the sum of two thresholds for a two-row move), and an unknown cell is
    filled when its posterior log odds against the cohort's allele frequency reach the same threshold.
    coordinate_sweeps: sweeps of single-row flips and two-row moves (swaps and pair flips) per site (a guard: the
        rule raises a fixed log posterior, so it cannot cycle; sites still moving at the last sweep are reported).
    min_supporters: every change (flip, two-row move, fill) needs at least this many painted carriers whose own
        reads favour it (the same minimum as local selection's and discovery's ``min_supporters``).
    The genotype-error mixture is the painting's (``Painting.robustness_epsilon``), untempered:
    the refit is a per-site conditional correction given the painting's released labels, not the
    M-step of painting's tempered copying-model likelihood.
    """

    coordinate_sweeps: int = field(
        default=3,
        metadata={
            "provenance": (
                "Maximum single-row and two-row coordinate sweeps per site (sweeps); ends sooner "
                "if a sweep changes nothing."
            ),
            "role": "state",
            "axes": (),
            "units": "1",
            "dtype": "int64",
            "stored": True,
        },
    )
    min_supporters: int = field(
        default=2,
        metadata={
            "provenance": (
                "Minimum painted carriers whose own reads favour a change (samples): a declared identification "
                "rule (ADVICE2 12.2): with one carrier a wrong allele and a sample that does not carry the row are "
                "the same observation."
            ),
            "role": "state",
            "axes": (),
            "units": "1",
            "dtype": "int64",
            "stored": True,
        },
    )


__all__ = [
    "RefitParameters",
    "REFIT_TIE_QUANTUM",
    "REFIT_TIE_QUANTUM_PER_CARRIER",
    "WIDE_QUANTA",
    "SITE_TILE",
    "STABLE_SORT_COMPARISON_LIMIT",
    "CARRIER_CLASS_EDGES",
    "MINIMUM_CLASS_CELLS",
    "GAIN_BIN_WIDTH",
    "GAIN_LIMIT",
    "WEIGHT_BLOCK_BYTES",
    "MISS_RATE_GRID",
    "MISS_CONVERSION_GRID",
    "MISS_MISFIT_GRID",
    "MISS_BALANCE_GRID",
    "MISS_ALLELE_SWEEPS",
    "MISS_COUNT_TABLE_DEPTH",
    "MISS_SHARE_START",
    "MISS_SHARE_TOLERANCE",
    "MISS_SHARE_ITERATIONS",
    "MISS_SHARE_CHUNK",
    "MISS_LOG_FLOOR",
    "MISS_SITE_TILE",
    "YIELD_WINDOWS_BP",
    "YIELD_F_ALPHA",
    "YIELD_LOSS_THRESHOLD",
    "YIELD_EM_ITERS",
    "YIELD_PRIOR_ALPHA",
    "YIELD_RHO_FLOOR",
    "YIELD_RHO_CEILING",
    "YIELD_REF_QUANTILE",
    "YIELD_MIN_EXPOSURE",
    "YIELD_DEPTH_FLOOR",
    "DROPOUT_RATE_GRID",
    "DROPOUT_HOM_FACTOR",
    "ARTEFACT_CARRIER_LLR",
    "DROPOUT_ROW_LLR",
    "DROPOUT_SITE_ROW_FLOOR",
    "DROPOUT_SITE_SUM_LLR",
    "YIELD_GAIN_F_ALPHA",
    "COPY_GAIN_RHO_MIN",
    "PARALOG_HOM_LLR",
    "PARALOG_GAIN_LLR",
    "PARALOG_GAIN_MIN_SUPPORTERS",
    "ARTEFACT_SITE_TILE",
]
