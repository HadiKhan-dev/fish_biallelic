"""Scientific settings of the painting stage (label continuity, then component painting)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...core.errors import SettingsError
from ...core.parameters import (
    require_bounds,
    require_choice,
    require_int,
    require_nonneg,
    require_positive,
)
from ...core.parameters import state_bool as _SB
from ...core.parameters import state_float as _SF
from ...core.parameters import state_int as _SI
from ...core.parameters import state_meta as _sm
from ...core.ties import noise_quantum
from ..shared.copying import COPYING_RATE, PATH_DIVISOR
from ..shared.parameters import RELEASE_POSTERIOR

# Reset-rate bounds (per Morgan), the panel-error chain's bounds (stationary error share; total rate per bp) and fixed
# search step counts. A reached estimate bound is reported, not rejected: a share at 1e-6 indicates no support for
# error runs under this model and estimation schedule, not a test of their absence. The total-rate bounds put its
# inverse, the chain's length scale, between 10 bp and 100 Mb (an error run's mean length is 1 / ((1 - share) rate)).
RATE_BOUNDS = (1e-2, 1e3)
SHARE_BOUNDS = (1e-6, 0.5)
ERROR_RATE_BOUNDS = (1e-8, 1e-1)
# Bounds on BACKGROUND's destination mass w in the painting-scale copying-model MAP-EM (fidelity.mass_update,
# probability; 4.44 D-proc(a)): keeps log(w) and log(1 - w) finite while accommodating panels missing more than half
# of founders.
MASS_BOUNDS = (1e-6, 0.95)
# Beta(1 + alpha, 1 + alpha) = Beta(3/2, 3/2) log-prior pseudocount alpha on stationary destination draws in
# fidelity.mass_objective (draws; half-draw Jeffreys/Krichevsky-Trofimov pseudocount alpha = 0.5, whose MAP mode
# matches the Beta(1/2, 1/2) posterior mean (x + 1/2) / (n + 1) and discovery's copy_mass_estimate; 4.44 D-proc(a)):
# prevents boundary collapse on clean crosses while staying invariant to bin resolution, and passed 15-scenario
# truth-check and 20 kb error-tract falsification.
MASS_PRIOR_ALPHA = 0.5
# Log-spaced reset rates across RATE_BOUNDS for the initial scan before bounded Brent refinement.
# The scan brackets the best sampled peak of a potentially multimodal objective.
RESET_RATE_SCAN_POINTS = 61
# Maximum safeguarded Newton steps for the concave BACKGROUND mass update within MASS_BOUNDS.
# The derivative bracket also permits geometric bisection when a Newton step leaves the interval.
MASS_NEWTON_STEPS = 40
# Deterministic starts of the panel-error M-step's local search (fidelity.fidelity_update): log-spaced total rates
# across ERROR_RATE_BOUNDS at the previous share, beside the previous values and the moment start. At a saturated rate
# (every edge's switch probability 1) the objective is flat in the rate, so a search from there alone cannot move.
FIDELITY_RATE_STARTS = 8
# Fail-fast tolerance of the copying-model EM (fidelity.estimate_chain; relative to |objective|, plus nats): an
# update may lower the EM objective (log-likelihood or MAP objective) of the tempered emissions by at most
# EM_DECREASE_RELATIVE x |objective| + EM_DECREASE_NATS. The emissions do not depend on (r, share, rate, mass) and no
# coordinate M-step lowers its part of the expected complete-data MAP objective, so in exact arithmetic the objective
# never falls; a larger fall means a numerically corrupted E-step, which the fit must not return (4.23: the TroMau
# label-strength fits fell by 1,288 to 4,204 nats per contig, 1.2e-4 to 3.9e-4 relative, and collapsed to a boundary
# point). Rounding: the falls of 8,700 recorded fits of the 4.23 runs were at most 2.8e-9 nats (5.6e-16 relative, the
# last bits of a 4e6-nat sum); the relative bound is 1e6 times that and 1e5 times below the smallest corrupted fall.
EM_DECREASE_RELATIVE = 1e-9
# Absolute floor of that tolerance (nats), for an EM objective near zero: rounding of a sum of that size is far
# smaller (2.8e-9 nats at 4e6 nats above).
EM_DECREASE_NATS = 1e-6
# Smallest switch probability of a bin edge. Two bin centres inside a cold interval of the map (equal cumulative
# cM) are 0 Morgans apart; they keep a negligible chance to switch instead of none, so every transition weight
# stays finite (Viterbi, posteriors and pedigree's chains use the logs). Such edges carry no information about rho
# (painting.fidelity.rate_update leaves them out).
MINIMUM_SWITCH_PROBABILITY = 1e-15
# Normalized-GL spread threshold (probability) and Viterbi predecessor tie quantum (nats).
INFORMATIVE_SPREAD = 16.0 * np.finfo(np.float64).eps
VITERBI_TIE = noise_quantum(1.9e-6)
# int64 interval masks allow 63 labels; enforced at the decode boundary.
MAXIMUM_MASK_STATES = 63
# Unordered label pairs whose faithful posterior mass the painting product keeps per sample and bin (4.34 D3:
# ComponentPainting.pair_states / pair_masses, read by the founder refit's held-out carrier weights); the rest of the
# posterior is one remainder. On the 4.33 replays (15 designs, 30 contigs) the four largest pairs held at least 0.99
# of the mass in at least 99.7 % of eligible bins (96.1 % on the long-tract design ti10, where several founders share
# a bin's alleles). A dense posterior would be about 18 GB on a TroMau-sized run at K = 30, four pairs about 150 MB.
# A dimension of the stored summary, not a threshold of any decision.
PAIR_MASS_TOP = 4
# Dimension-only cache/window budgets (bytes); their values do not select scientific candidates.
# 8 GiB, so the largest chromosomes' estimation and label-continuity emissions stay resident (chr3 at
# N = 320: packed estimation emissions 1.0 GiB, label-continuity part emissions about 2.8 GB); a reported working
# set, not a reservation (the memory governor acts on measured pressure).
EMISSION_CACHE_MAX_BYTES = 8 << 30
WINDOW_BYTES = 64 << 20
# Read-state cache budget (bytes; dimension-only, PaintingParameters.read_classes > 1): the label-independent parts of
# the read state (painting/read_inputs.py) kept across a component's emission builds (copying-model fits, label
# continuity, decode). Values never depend on it: a build reuses the arrays it would compute.
# 16 GiB holds every sample's parts of the largest contig of the 8-contig paired-end designs (80 samples x 329,000
# selected sites x 400 bytes, 10.5 GB); larger cohorts keep the batches that fit and recompute the rest.
READ_STATE_CACHE_BYTES = 16 << 30
# Read-state batch budget (bytes; dimension-only): one sample batch's read-state working set (read matrices at both
# strengths, label-independent parts, their transient inputs over the evidence span). Batches shrink below the
# CPU-sized batch only where that would exceed it, e.g. near 30 founders over thousands of bins (496 label pairs x
# 5,000 bins x 5 classes: 0.27 GB of read matrices per sample and strength). Results do not depend on the batch.
READ_STATE_BATCH_BYTES = 16 << 30
# Read-state table cache (bytes; dimension-only): the depth and class tables of the read state's (survival bin, depth
# value) pairs (science/shared/reads.py build_tables), kept across a contig's sample batches; about 0.5 MB per pair
# at the deepest tables. A table is a function of its key alone, so values never depend on it.
READ_TABLE_CACHE_BYTES = 1 << 30
# Optional per-component ceilings in bytes, further limited by the current memory grant.
# The pilot caches scalar scores and masks, the copying fit caches scaled probabilities for one strength.
PILOT_CACHE_BYTES = 1 << 30
AMPLITUDE_CACHE_BYTES = 1 << 29
# Probability-product floor (dimensionless): fold the product into its log below this value;
# factors below it are logged directly, so bin aggregation never underflows.
EMISSION_RESCALE_BELOW = 1e-150

# Nominal informative-site count converting a full-window divisor into Kish's site correlation
# r = (divisor - 1) / (NOMINAL_WINDOW_SITES - 1) (path_divisor = 4 -> r = 3/99, 33.0 asymptotic effective sites per
# reference window; confidence_divisor = 8 -> r = 7/99, 14.1 effective sites per reference window). Applied to each
# variable-size Morgan/physical reference window via D = 1 + max(n_w - 1, 0) * r.
NOMINAL_WINDOW_SITES = 100
# Reference gap in bp. Both painting grids and family phase weight the count-law and effective-size
# adjustments by estimated read survival across this gap.
SHORT_READ_CARRY_REF_BP = 500.0
# Prior mass assigned to the cohort-frequency (BACKGROUND) donor state in the coherent foreign read chain
# (probability); the remaining 1 - FOREIGN_BACKGROUND_PRIOR is distributed uniformly across the K named panel founders.
FOREIGN_BACKGROUND_PRIOR = 0.05

# Site correlation (dimensionless; divisor 1 + r (NOMINAL_WINDOW_SITES - 1) = 1) of the opt-in diagnostic chain
# from which the legacy label-error statistic h = (u, v_0, v_1) is read when explicitly requested
# (fidelity.label_errors; paint_chromosome(..., label_errors=True)). Superseded in production by pair_masses (4.36
# family phase). In the 4.44 audit h at r = 0 showed higher blind-spot rates than 1 - pair_masses
# on six known-truth designs.
LABEL_ERROR_CORRELATION = 0.0
# Per-library contamination (4.22 QC A, science/painting/contamination.py). Ordinarily a library is corrected when its
# population-law alpha (read fraction of foreign DNA) is at least CONTAMINATION_ALPHA_FLOOR above the cohort's median
# alpha (the clean level) AND its robust z of alpha over the cohort is at least CONTAMINATION_Z_FLOOR. Both are needed:
# clean libraries carry a misfit floor (alpha 0.004-0.009 in known-truth designs, highest in a systematic subgroup --
# the F1s of TroMau-like crosses -- so a robust z alone flags clean F1s, z up to 6.7), and a fixed floor alone ignores a
# noisier cohort. The floor is on the excess over the median because the clean level moves with the data: under the
# realistic simulator's artefacts a clean half-sib cohort sat at alpha 0.010-0.017 (median 0.015) and a fixed 0.01
# floor let its founder subgroup (0.020, z 7-8) be flagged and corrected (4.22 release validation). 0.008 is the fixed
# 0.01 floor at the clean level of the runs it was validated on (median 0.0014-0.0018): on the saved reports of every
# known-truth run and of TroMau, the excess floor changes no decision except those three founders (TroMau's smallest
# corrected library, alpha 0.0101 with a named donor, keeps its correction; at an excess of 0.01 it would lose it).
# The relative floor was not re-run end to end (owner's ruling, 23 Nov). On five known-truth
# runs (~560 clean, 15 contaminated libraries at 2-30 %) the rule flagged no clean library and 14 of 15 contaminated
# ones (the miss: a nominal 2 % library whose realized share was ~1 %, which changed no pedigree call). When the
# cohort spread is zero (more than half of the cohort at one value) no z exists: the excess floor then stands with
# the fit's own likelihood gains, over alpha = 0 and over the zero-alpha reference (see population_flags).
# The best sequenced donor is named when its same-homozygote residual (foreign minor reads where library and donor are the
# same homozygote, per unit of donor alpha) is at most CONTAMINATION_DONOR_RESIDUAL: true donors gave 0.001-0.016 and
# stand-ins for an unsequenced source (founders standing in for an outside fish) 0.079-0.213 on known truth; a
# stand-in's donor law lost edges (96 vs 105 with the population plug-in), so a stand-in is never used. Libraries
# above CONTAMINATION_CARE_ALPHA are corrected and reported "interpret with care" (the owner's line, 3-5 %: 5 %).
# A declared foreign-read share below this counts as zero: the class is switched off (owner, 29 Nov 2026: below
# 0.01 % of reads the class has nothing to protect against, and the run takes the computation without it).
FOREIGN_READ_SHARE_FLOOR = 1e-4
CONTAMINATION_ALPHA_FLOOR = 0.008
CONTAMINATION_Z_FLOOR = 4.0
CONTAMINATION_DONOR_RESIDUAL = 0.04
CONTAMINATION_CARE_ALPHA = 0.05
# Domain of the contamination read fraction alpha (dimensionless fraction of a library's reads): a library with more
# foreign than own reads is a sample mix-up, which the painting, not this fit, has to see.
CONTAMINATION_ALPHA_BOUNDS = (0.0, 0.5)
# Domain of the library's own read error e (probability that a read of a homozygote shows the other allele), fitted
# continuously with alpha in every contamination fit (population law, its alpha = 0 reference, donor ranking and donor
# law; 4.50). The floor keeps the logarithms finite for a library without one minor read. The top is the model's own
# limit, not a tuned value: at e = 1/2 a homozygote's reads carry no genotype. Up to 4.49 e was profiled on 14
# geometric points in [1e-5, 2e-2] while alpha was solved continuously; alpha then absorbed whatever own error lay
# between two grid points or above the top (a clean library at 1.45 % own error was fitted at 0.96 % foreign reads and
# corrected).
CONTAMINATION_ERROR_BOUNDS = (1e-5, 0.5)
# Own error from which a corrected library without a named donor is marked "alpha is a lower bound" (probability):
# foreign reads that do not follow the cohort frequency (one unsequenced source) are fitted as own error, so a large
# own error beside a positive alpha means the foreign share may be larger than alpha. 0.02 is the level at which 4.49
# gave the mark (its grid top), kept so that the mark names the same libraries.
CONTAMINATION_ABSORBED_ERROR = 0.02
# Bracketed Newton solves of the contamination fits: most steps of one solve (steps; each step at least halves the
# bracket or is a Newton step inside it, so 64 steps reach the resolution from any bracket in [0, 1]) and the
# resolution at which a solve stops (alpha: absolute; own error: relative).
CONTAMINATION_SOLVER_STEPS = 64
CONTAMINATION_SOLVER_RESOLUTION = 1e-12
# EM over the genotypes of the sites whose painted law is split (population law and its per-genotype reference): most
# steps, and the gain of the marginal log likelihood, relative to 1 + its magnitude, below which EM has converged. At
# rate r the likelihood still to gain is at most the last gain x r / (1 - r): with the split sites a tenth of the
# information, 1e-12 leaves alpha within 1e-6 of the maximum.
CONTAMINATION_EM_STEPS = 200
CONTAMINATION_EM_TOLERANCE = 1e-12
# Log-spaced own errors scanned over CONTAMINATION_ERROR_BOUNDS for the alpha = 0 reference of a library with split
# sites, before bounded Brent refinement between the best point's neighbours (points; neighbour ratio 1.6, finer than
# the 1.8 of the 4.49 grid, so the bracket holds the maximum wherever that grid found it).
CONTAMINATION_ERROR_SCAN_POINTS = 24
# Symmetric foreign ALT probability bins for population cells: 257 points b / 256 in [0, 1] with 0.5 at bin 128 (bins).
CONTAMINATION_Q_BINS = 257
# Numerical probability floor for contamination binomial log likelihoods (probability).
CONTAMINATION_PROBABILITY_FLOOR = 1e-12
# Normal-consistency scale factor converting cohort MAD to standard deviation units (dimensionless).
CONTAMINATION_NORMAL_MAD_SCALE = 1.4826

# Joint observation-rate calibration controls (science/painting/observation_fit.py).
# Upper bound of the joint genotype-redraw and per-allele misread rate domain (probability).
RATE_LIMIT = 0.5
# Numerical lower bound of the joint observation-rate fit keeping positive density at boundary cells (probability).
RATE_FLOOR = 1e-12
# Initial per-allele misread probabilities for the two independent optimisation starts (probability).
MISREAD_STARTS = (0.001, 0.01)
# Physical block widths for the two block-sandwich standard-error scales: 50 kb and 500 kb (bp).
SANDWICH_WINDOWS_BP = (50_000, 500_000)
# Maximum projected rate score per observed cell for a converged joint fit (nats per cell per probability unit).
RATE_SCORE_TOLERANCE = 1e-7
# Material rate separation between the two fitted starts flagging an unresolved ridge (probability; 0.01 percentage points).
MATERIAL_RATE_DIFFERENCE = 1e-4
# One-sided 95% likelihood-ratio NLL rise cutoff: half the 90th percentile of chi-square with one degree of freedom (nats).
PROFILE_NLL_RISE = 1.352771727


@dataclass(frozen=True)
class ReadStateParameters:
    """Model constants of the painting's read state (science/shared/reads.py, painting/read_factor.py,
    painting/read_chain.py), used when ``PaintingParameters.read_classes`` > 1.

    Per sample and site of the evidence grid the read state holds the covering depth N = n + o (called depth n, loss
    offset o) and the class of the covering split between the two homologues; consecutive sites share reads through
    the library's read-survival law phi(d), fitted to the evidence stage's read-sharing curve.

    offsets: minimum number of retained loss offsets starting at zero (reads lost to deletions or third-base calls).
        Also the working width at zero fitted loss, where all the mass is at offset zero.
    loss_pilot_tail, loss_pilot_extra_offsets, loss_pilot_minimum_offsets, loss_pilot_maximum_offsets: upper-tail
        probability of the stationary Poisson lost-depth quantile, extra offsets for depth jumps, and the bounds
        on positive-loss pilot width. The 13–33 offset range was checked against a wider pilot on saved and
        high-loss fixtures. The floor exceeds the nine offsets needed by fitted-library depth-pair probes.
    loss_span_tail: maximum discarded probability mass within the pilot depth path law, by allocating an equal
        tail allowance to every evidence site in the span (union bound).
    survival_step: ratio of the log grid of 1 - phi on which the per-gap depth and class tables are shared.
    survival_floor: smallest tabulated 1 - phi.
    depth_step: per-homologue covering-depth bin width on which samples share tables (reads).
    minimum_arrival_depth: smallest per-homologue covering depth of the read-arrival law (reads).
    length_grid_low_bp, length_grid_high_bp, length_grid_points: the log-spaced read-length grid of the survival fit.
    minimum_sharing_bins: measured lag bins the survival fit needs.
    sharing_detection_alpha: the run's family-wise error of read-sharing detection. A fit detects sharing when some
        usable lag bin's excess exceeds z* jackknife standard errors, z* = Phi^-1(1 - alpha / M) (Bonferroni), M every
        one-sided test the run's detection can make: per analysed contig the lag bins holding site pairs (usable in
        the all-sample estimate or not), once for the all-sample fit and four times for each of at most
        2 ** library_levels - 1 candidate library splits (the parts' difference in both directions, each part's
        fit), a bound fixed before any test is read; library fits and the library-split test use the same z*, and
        the calibration records z*, M, alpha, the route, each library's largest excess / SE with its signed margin,
        winning bin and usable bins, and each candidate split's contrast and margin (a run-log warning when a
        library's statistic or a split's deciding contrast is within a factor of two of z*). Else a library
        shows no read sharing (independent sites): it takes the same read chain at survival zero, and a run in which
        no library shows sharing still takes the read state its read_classes sets. Why family-wise: a fixed per-bin z of 2 over ~41 bins flags a contig
        without sharing about 60 % of the time (std, simulated without sharing: 3 of 8 contigs), and the split
        tests must be counted (std chr18: a noise split at z 4.14 passes z* = 4.0 of the all-sample bins alone).
    detection_z: z*, resolved per run by the calibration (stages/painting/read_state.py run_detection) and carried on
        the paintings' parameters; None in the configuration. Without sharing the read state
        carries nothing between sites (painting/read_inputs.py ReadEmissionBuilder).
    maximum_loss: largest intermittent loss (probability) the model uses.
    loss_contrast_gap_bp, loss_quartet_span_bp, loss_cluster_bp: short-gap geometry and spatial block size for the
        repeated-depth moment check of a covariance fit at zero loss. The check uses the run's read-sharing multiplier
        as a conservative consistency criterion. Its contrasts are outside the read-sharing count of tests.
    deep_tail: P(a homologue holds <= minor of N covering reads) below which the covering depth N is 'deep' (split
        class 'balanced' with certainty to this precision); bounds the tables and the per-site work at any depth.
    table_minimum_depth, table_depth_margin: the tables cover covering depths up to max(table_minimum_depth, the
        deepest called site + offsets + table_depth_margin), capped at the deep bound + offsets + table_depth_margin.
    library_*: sequencing libraries are found by dividing the samples (two-means on their depth-correlation curves
        at library_lags_bp, seeded on library_seed_lag_bp, at most library_iterations rounds, library_levels
        divisions); a split is kept only when both parts have library_minimum_samples samples, their read-sharing
        estimates differ by more than z* standard errors (sharing_detection_alpha) at some lag bin AND their fitted
        survival laws differ by more than library_survival_tolerance somewhere on library_gaps_bp.
    fallback_error: per-read other-allele rate when the evidence stage applied its fixed binomial read model (the
        evidence stage records no fitted rate then).
    """

    offsets: int = field(default=3, metadata={**_SI, "units": "count", "provenance": (
        "Minimum number of retained consecutive loss offsets starting at zero; keeps the three-offset base support "
        "even when the depth posterior allows trimming further.")})
    loss_pilot_tail: float = field(default=1e-9, metadata={**_SF, "units": "probability", "provenance": (
        "Upper tail for the stationary Poisson lost-depth quantile at the library's largest mean covering depth. A "
        "small tail makes it a starting point for wide support.")})
    loss_pilot_extra_offsets: int = field(default=5, metadata={**_SI, "units": "count", "provenance": (
        "Pilot width added to the stationary quantile to allow for posterior shifts at called-depth jumps.")})
    loss_pilot_minimum_offsets: int = field(default=13, metadata={**_SI, "units": "count", "provenance": (
        "Positive-loss pilot floor. Fitted-library physical depth-pair tails were negligible at nine offsets, so "
        "thirteen leave room for conditioning on longer sequences.")})
    loss_pilot_maximum_offsets: int = field(default=33, metadata={**_SI, "units": "count", "provenance": (
        "Positive-loss pilot ceiling to bound work; the trial checked finite pilot widths against wider support on "
        "high-loss and deep-island fixtures.")})
    loss_span_tail: float = field(default=1e-4, metadata={**_SF, "units": "probability", "provenance": (
        "Maximum pilot depth-path mass discarded across the span, shared equally over its evidence sites. Allows "
        "pruning while bounding the total variation within the pilot.")})
    survival_step: float = field(default=1.02, metadata={**_SF, "units": "ratio", "provenance": (
        "Log-grid ratio of 1 - phi for table reuse (2 %): a linear grid rounds short-gap survival to one.")})
    survival_floor: float = field(default=1e-7, metadata={**_SF, "units": "probability",
        "provenance": "Smallest tabulated read turnover 1 - phi."})
    loss_contrast_gap_bp: int = field(default=5, metadata={**_SI, "units": "bp",
        "provenance": "Maximum adjacent spacing for extrapolating the called-depth variance to zero gap."})
    loss_quartet_span_bp: int = field(default=10, metadata={**_SI, "units": "bp",
        "provenance": "Maximum span of four consecutive distinct markers in the repeated-depth check."})
    loss_cluster_bp: int = field(default=1_000_000, metadata={**_SI, "units": "bp",
        "provenance": "Physical block width for the spatial delete-block uncertainty of the loss contrasts."})
    depth_step: float = field(default=0.25, metadata={**_SF, "units": "reads",
        "provenance": "Per-homologue covering-depth bins for table reuse."})
    minimum_arrival_depth: float = field(default=0.05, metadata={**_SF, "units": "reads", "provenance": (
        "Floor of the per-homologue covering depth in the read-arrival law: a sample with almost no reads still "
        "receives arrivals.")})
    length_grid_low_bp: float = field(default=50.0, metadata={**_SF, "units": "bp",
        "provenance": "Shortest read length of the survival fit's log-spaced grid."})
    length_grid_high_bp: float = field(default=2e6, metadata={**_SF, "units": "bp",
        "provenance": "Longest read length of the survival fit's log-spaced grid."})
    length_grid_points: int = field(default=60, metadata={**_SI, "units": "count",
        "provenance": "Read lengths of the survival fit's log-spaced grid."})
    minimum_sharing_bins: int = field(default=3, metadata={**_SI, "units": "count",
        "provenance": "Measured read-sharing lag bins the survival fit needs."})
    sharing_detection_alpha: float = field(default=0.01, metadata={**_SF, "units": "probability", "provenance": (
        "Owner 18 Nov: family-wise error 1 % over the run's read-sharing tests (Bonferroni; sharing_detection_alpha "
        "docstring); the per-bin z 2 it replaces flagged 3 of std's 8 contigs without sharing (max z 2.08-2.25) and a "
        "noise library split (split z 4.14, parts' max z 4.64 and 5.19: counting only the all-sample bins, z* 4.0, "
        "accepts it; counting the split tests, z* 4.58, does not); every sharing design measured has max z 14-414 "
        "(lab421/lr/cost/diag, diag2).")})
    detection_z: float | None = field(default=None, metadata={**_sm("float64 | None"), "units": "standard errors",
        "provenance": (
            "The run's family-wise detection threshold z*, resolved by the calibration from every analysed contig's "
            "read-sharing record and carried on the paintings' parameters (None in the configuration).")})
    maximum_loss: float = field(default=0.5, metadata={**_SF, "units": "probability", "provenance": (
        "Largest intermittent loss the model uses. A covariance fit above one starts at zero loss and may be corrected "
        "by the nearby-depth check.")})
    deep_tail: float = field(default=1e-12, metadata={**_SF, "units": "probability", "provenance": (
        "Tail probability of the deep covering depth (41, 47, 52 reads at minor 0, 1, 2): at and above it the split "
        "class is 'balanced', so tables and per-site work stay fixed at any depth.")})
    table_minimum_depth: int = field(default=24, metadata={**_SI, "units": "reads",
        "provenance": "Smallest covering-depth range of the tables."})
    table_depth_margin: int = field(default=2, metadata={**_SI, "units": "reads",
        "provenance": "Covering depths tabulated beyond the deepest called site and its offsets."})
    library_lags_bp: tuple[int, ...] = field(default=(25, 100, 300, 1000, 3000, 10000, 30000), metadata={
        **_sm("int64", axes=("lag",)), "units": "bp",
        "provenance": "Lags of the samples' depth-correlation curves compared by the library grouping."})
    library_gaps_bp: tuple[float, ...] = field(default=(100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0), metadata={
        **_sm("float64", axes=("gap",)), "units": "bp",
        "provenance": "Gaps at which two candidate libraries' fitted survival laws are compared."})
    library_seed_lag_bp: int = field(default=1000, metadata={**_SI, "units": "bp",
        "provenance": "Lag that seeds the two-means split when the contig is long enough for it."})
    library_iterations: int = field(default=50, metadata={**_SI, "units": "count",
        "provenance": "Largest number of two-means rounds of a candidate split."})
    library_minimum_samples: int = field(default=3, metadata={**_SI, "units": "count",
        "provenance": "Samples per library for its own read-sharing estimate."})
    library_survival_tolerance: float = field(default=0.2, metadata={**_SF, "units": "probability", "provenance": (
        "Survival difference that changes decisions (lab421: +-0.10 at 30 kb changed nothing, -0.22 by 0.005 "
        "percentage points); within-library differences measured <= 0.08, genuine libraries 0.95-0.97.")})
    library_levels: int = field(default=2, metadata={**_SI, "units": "count",
        "provenance": "Divisive levels of the library grouping (at most four libraries)."})
    fallback_error: float = field(default=0.02, metadata={**_SF, "units": "probability", "provenance": (
        "Per-read other-allele rate when the evidence stage applied its fixed binomial read model (the evidence "
        "stage's ReadModelParameters.fixed_error; no fitted rate is recorded then).")})

    def __post_init__(self) -> None:
        for name, lo in (("offsets", 1), ("length_grid_points", 2), ("library_minimum_samples", 1),
                         ("loss_contrast_gap_bp", 2), ("loss_quartet_span_bp", 3), ("loss_cluster_bp", 1),
                         ("loss_pilot_minimum_offsets", 1), ("loss_pilot_extra_offsets", 0)):
            require_int(getattr(self, name), name, low=lo)
        require_int(self.loss_pilot_maximum_offsets, "loss_pilot_maximum_offsets", low=self.loss_pilot_minimum_offsets)
        for name in ("loss_pilot_tail", "loss_span_tail", "deep_tail", "sharing_detection_alpha"):
            require_bounds(getattr(self, name), name, low=0.0, high=1.0, low_inclusive=False, high_inclusive=False)
        require_bounds(self.survival_step, "survival_step", low=1.0, low_inclusive=False)
        require_bounds(self.maximum_loss, "maximum_loss", low=0.0, high=1.0, high_inclusive=False)
        require_choice(self.library_seed_lag_bp, "library_seed_lag_bp", self.library_lags_bp)


@dataclass(frozen=True)
class PaintingParameters:
    """Model constants of the painting HMM; defaults are the production values.

    The copying process between bins (painting/transitions.py, painting/fidelity.py) uses the contig's genetic map
    and four parameters estimated per component from its samples (painting.fidelity.estimate_chain): the reset rate r
    of the label process, the panel-error chain's stationary share and total rate per bp, and BACKGROUND's destination
    mass w (initialised from discovery's unexplained-copy estimate and refined by painting-scale MAP-EM under a
    Beta(1 + alpha, 1 + alpha) = Beta(3/2, 3/2) log-prior: half-draw Jeffreys/Krichevsky-Trofimov pseudocount
    alpha = 0.5, whose MAP mode matches the Beta(1/2, 1/2) posterior mean (x + 1/2) / (n + 1)). The settings below are
    their starting values and the
    estimation's fixed schedule, not the values used.

    divisor_grid: without the read state (read_classes = 1), the candidate
        full-reference-window evidence divisors. Two strengths are chosen from it per run, from
        held-out reference windows pooled over the run (painting/calibration.py): the PATH divisor maximises the
        held-out score of the decoded label pairs and tempers the fit, the decoding and the pedigree's reading of
        the painting; the CONFIDENCE divisor maximises the held-out posterior predictive density and tempers the
        release posteriors and family phase. The correlation of a divisor is
        (divisor - 1) / (NOMINAL_WINDOW_SITES - 1).
    calibration_folds: without the read state, the number of held-out folds of the divisor_grid calibration; fold f
        hides the f-th of calibration_folds contiguous near-equal parts of every reference window's selected sites,
        so every window is predicted from the rest of its own data.
    initial_switch_rate: starting value of r, resets per Morgan per track of the copying process (cp01's rate: about
        two meioses since the founders, an F2 homologue).
    (The panel-error chain starts from the run's shared tract process: science.shared.parameters.TRACT_SHARE and
        TRACT_LENGTH_BP.)
    estimation_iterations: EM updates of (r, share, error rate, BACKGROUND mass), a fixed number from the fixed
        starting values (a truncated, deterministic estimator, not a convergence test; see docs/methods/painting.md for
        its sensitivity).
    estimate_grid: the estimates are rounded to this step in natural-log space (2^-6: about 1.6%), so
        genotype-likelihood noise far below it changes them only at a grid boundary.
    observation_fit_folds: number of read-independent calibration folds for the joint observation fit; contiguous
        physical blocks of width min(calibration_fold_max_bp, max(calibration_fold_min_bp, 2 * read_sharing_reach_bp)),
        clamped to [>= calibration_fold_min_sites, <= calibration_fold_max_morgans] (genetic cap taking precedence),
        cycled block_index % observation_fit_folds == fold.
    exclusion_epsilon_flag: diagnostic upper likelihood-range cutoff flagging high-outlier libraries in
        ``painting/calibration.json`` (``sample_rate_at_top``; diagnostic-only flag, no downstream stage reads it).
    The joint calibration fits the redraw rate of each sample and a shared allele-misread probability using
        predictive genotype laws at held-out sites. The reported common redraw rate maximises the pooled likelihood
        at the fitted allele-misread rate.
    max_bin_morgans: maximum genetic width (Morgans) of a fine painting bin inside its parent reference window
        (0.025 cM: diploid within-bin switch probability 2 r l = 0.001 = RELEASE_ERROR).
    max_bin_sites: execution site cap per fine painting bin (64 sites: bounds per-bin work, OpenMP stragglers,
        and K = 30 coldspot scratch RAM while resolving 20 kb panel-error tracts inside Delta M = 0 coldspots).
    min_bin_sites: minimum sites per fine painting bin when coalescing sparse bins symmetrically inside a parent
        reference window (5 sites; guarded by fine_bin_merge_max_morgans and exact no-op on dense WGS).
    fine_bin_merge_max_morgans: genetic-span ceiling (Morgans) guarding mirror-symmetric coalescing of sparse
        fine painting bins inside a parent reference window (0.50 cM).
    reference_window_morgans: maximum genetic width (Morgans) of a reference window (0.20 cM: keeps 30 kb long reads
        inside windows and keeps pedigree class_transfer_cache well under 1 GiB at K = 30).
    reference_window_max_bp: physical upper bound (bp) on dense reference windows (200 kb: bounds window physical span
        under 5x-10x too-low fallback maps and subdivides Delta M = 0 coldspots).
    reference_window_min_bp: physical lower bound (bp) on reference windows (25 kb: prevents 5x-high fallback maps
        from shrinking windows to 8-14 kb, except when reference_window_max_sites or reference_window_merge_max_morgans
        forces a split).
    reference_window_max_sites: maximum selected sites per reference window (1024 sites: bounds dense WGS memory).
    reference_window_min_sites: minimum selected sites per reference window (25 sites), coalesced symmetrically while
        the combined window stays <= reference_window_merge_max_morgans and <= reference_window_max_sites.
    reference_window_merge_max_morgans: hard genetic ceiling (Morgans) on coalescing under-populated or narrow
        reference windows (2.0 cM).
    reference_grid: when True, bins are the reference windows directly (B = W, window_index = 0..W-1) without fine
        subdivision (used for painting/refit_reference and calibration).
    calibration_fold_max_bp, calibration_fold_min_bp, calibration_fold_min_sites, calibration_fold_max_morgans:
        bounds of the contiguous read-independent Job B fold blocks for the joint observation fit.
    emission_log_floor: lower bound of each site's log emission (nats).
    minimum_release_posterior: tau of the release rule; a track pair is released when the posterior probability
        that both tracks copy its unordered class pair faithfully (no panel error) is >= tau, or (stage 2) that of
        its local allele-equivalence pair, if directly read-supported. The evidence level of the release the
        pedigree's schedules and the family phase's tie boundaries read (the other internal
        readers read the label-pair posterior, 4.36); the published calls
        (ComponentPainting.published_status, published_view) apply the same rule at the shared release posterior
        1 - RELEASE_ERROR.
    label_continuity_minimum_switch_gain: a row-suffix relabelling must lower
        the painted switch total by at least this many switches.
    label_continuity_maximum_loser_ratio: samples whose painted switches rise
        may be at most this fraction of the samples whose switches fall.
    label_continuity_check_budget: maximum charged candidate checks per search iteration, including tie peers.
        An undecided class withholds its repair and flags LabelContinuity.check_budget_reached.
    label_continuity_direction_morgans: genetic flank width (Morgans) inspected on each side of a link point when
        classifying winner switch directions (at least 2 bins, expanded to >= this Morgan span up to
        reference_window_max_bp in coldspots).
    read_classes: read-state classes per sample (1 = no read state; 3, 5, 7, 9 = 2 minor + 3 for minor 0..3;
        science/shared/reads.py): the painting's emissions carry each sample's reads across neighbouring sites. A
        library that shows no read sharing is the zero-survival case of the same chain: nothing is carried between
        its sites, and it takes the same computation as every other library. The calibration records the route
        (read_state: 'on' or
        'off: read_classes = 1'; stages/painting/read_state.py).
    foreign_read_share: fraction of called reads assigned to the foreign class (dimensionless): reads from another
        sample of the cross. One declared value for every library, never estimated (the user setting defaults to
        0.001, and positive shares are accepted continuously without snapping below FOREIGN_READ_SHARE_FLOOR; this
        record's default of zero is the class switched off). The class has one entry whatever the number
        of founders: a foreign read is unlabelled, its allele at a site follows the cohort frequency, and it persists
        along the library's read survival. Foreign occupancy is twice the share times covering depth per homologue.
    read_state: the read state's model constants (ReadStateParameters).
    path_divisor: with the read state (read_classes > 1), the path strength's fixed full-reference-window divisor
        (painting/read_calibration.py path_divisor); without it the path divisor is calibrated from divisor_grid.
    confidence_divisor: with the read state, the confidence strength's fixed full-reference-window divisor
        (painting/read_calibration.py confidence_divisor): it tempers both painting grids and the family
        phase emissions. Without the read state the confidence divisor is calibrated from divisor_grid.
    """

    read_classes: int = field(default=5, metadata={**_SI, "units": "classes",
        "provenance": "Owner 17 Nov 2026: user setting 1/3/5/7/9, default 5 (= 7 = 9 in every criterion measured)."})
    foreign_read_share: float = field(default=0.0, metadata={**_SF, "units": "fraction of reads",
        "provenance": "Declared library contamination fraction. Zero assigns all reads to the sample by default."})
    read_state: ReadStateParameters = field(default_factory=ReadStateParameters, metadata={
        **_sm("ReadStateParameters"), "units": "1", "provenance": (
        "Read-state parameter group; offsets, survival grid, deep bound and library grouping are declared by its "
        "fields.")})
    path_divisor: float = field(default=PATH_DIVISOR, metadata={**_SF, "units": "1", "provenance": (
        "Read-state path strength, fixed: on the four truth designs path divisor 4 decoded the fewest unmatched switch "
        "events at equal misses (seed 58 vs 94 at divisor 1, famhs 52 vs 79, bc8 17 vs 41, tl 26 vs 58); the "
        "within-window path score failed as a selector.")})
    confidence_divisor: float = field(default=8.0, metadata={**_SF, "units": "1", "provenance": (
        "Read-state confidence strength, fixed (4.25 item 4; held-out read prediction could not select it). Forced "
        "1-32 on 21 known-truth designs: 8 best or within the 8-16 plateau on all but one (std_h: 16); larger values "
        "raise genotype errors on clean designs (famhs_d 0.013 / 0.018 / 0.028 % at 8 / 16 / 32) with zero false "
        "released pedigree edges throughout.")})
    divisor_grid: tuple[float, ...] = field(default=(1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0), metadata={
        **_sm("float64", axes=("grid",)), "units": "1", "provenance": (
        "Legacy scalar route (read_classes = 1) only; skipped on the default read-state route (read_classes > 1). "
        "Audited in 4.44 across five known-truth designs and two synthetic correlated-read fixtures: octave steps "
        "1..256 bracket every selected optimum (conf <= 32, path <= 32), whereas half-octave refinement (1..512) "
        "chases held-out proxy overfit (-11k published calls and higher error on core, worse bin error on "
        "h_var_map).")})
    calibration_folds: int = field(default=3, metadata={**_SI, "units": "folds", "provenance": (
        "Legacy scalar route (read_classes = 1) only. Hide one deterministic part of each reference window in each of "
        "k folds when fitting divisor_grid. Audited in 4.44 (3 vs 5 folds across 7 scenarios): identical confidence "
        "divisor on 6/7 (2-nat plateau on the 7th), lower bin error than 5 folds on longread (0.060% vs 0.093%) due to "
        "wider 1/3-window held-out blocks, at 0.60x cost.")})
    initial_switch_rate: float = field(default=COPYING_RATE, metadata={**_SF, "units": "Morgan^-1", "provenance": (
        "Initial copying-change rate per track (per Morgan): component estimation starts at the number of the run's "
        "copying rate (science.shared.copying), the reset rate r of the painting's label process (a reset may copy the "
        "same label); the estimate replaces it.")})
    estimation_iterations: int = field(default=8, metadata={**_SI, "units": "count", "provenance": (
        "Fixed MAP-EM updates of (r, share, error_rate, BACKGROUND mass); defines a deterministic truncated estimator. "
        "Audited in 4.44 (4 vs 8 vs 16 vs 32 updates across 14 (contig, mode) cases): 4 updates under-converges (-17k "
        "calls on lowdepth, +11 switches on structure:repaint); by 8 updates r converges (|Delta log r| <= 0.0025 on "
        "13/14) and switches/bin errors lock in; 16-32 updates spend 2-4x EM compute on <0.008% boundary-tail LL in "
        "(share, error_rate) with no consistent truth gain.")})
    estimate_grid: float = field(default=2.0 ** (-6), metadata={**_SF, "units": "nats", "provenance": (
        "Rounding step for estimated parameters (natural-log units). Audited in 4.44 (2^-6 vs 2^-10 vs unrounded "
        "across 14 (contig, mode) cases): identical switches and published genotype errors on 14/14, identical "
        "evidence errors on 13/14 (<= 0.01% label diffs). After 4.43's analytic-gradient update, unrounded REF/ALT "
        "swap drift is <= 7.2e-8; 2^-6 snaps >99.999% of float32/batch/swap drift to bit-identical parameters.")})
    observation_fit_folds: int = field(default=3, metadata={**_SI, "units": "folds", "provenance": (
        "Number of read-independent calibration folds (Job B contiguous physical blocks of width "
        "min(calibration_fold_max_bp, max(calibration_fold_min_bp, 2 * read_sharing_reach_bp)), clamped to [>= "
        "calibration_fold_min_sites, <= calibration_fold_max_morgans] with the genetic cap taking precedence, cycled "
        "block_index % observation_fit_folds == fold) for the joint observation fit. Audited in 4.44 (2 vs 3 vs 5 "
        "folds across 6 known-truth runs): 2 folds biases epsilon downward on low-depth/sparse data (-53% to -100%) "
        "from wider hidden gaps; 3 vs 5 folds agree within |Delta eps| <= 7.3e-5 and |Delta d| <= 0.6 x SE while 5 "
        "folds costs +23%-64% wall time.")})
    exclusion_epsilon_flag: float = field(default=0.03, metadata={**_SF, "units": "probability", "provenance": (
        "Diagnostic upper likelihood-range threshold (probability) flagging high-outlier libraries as "
        "sample_rate_at_top in painting/calibration.json (0.03 upper cutoff matching the calibration grid's top redraw "
        "rate; A11 pedigree exclusion is retired and zero downstream scientific stages read this flag, audited in 4.44 "
        "A-misc).")})
    max_bin_morgans: float = field(default=0.00025, metadata={**_SF, "units": "Morgans", "provenance": (
        "Maximum genetic width of a fine painting bin (0.025 cM): holds within-bin diploid switch probability 2 r l = "
        "0.001 = RELEASE_ERROR at COPYING_RATE = 2/M (Wave 0C H11).")})
    max_bin_sites: int = field(default=64, metadata={**_SI, "units": "sites", "provenance": (
        "Execution site cap per fine painting bin (Wave 0C H11): bounds per-bin work and OpenMP stragglers on "
        "dense/coldspot contigs and caps K = 30 coldspot scratch RAM while resolving 20 kb panel-error tracts inside "
        "Delta M = 0 coldspots.")})
    min_bin_sites: int = field(default=5, metadata={**_SI, "units": "sites", "provenance": (
        "Minimum sites per fine painting bin when coalescing sparse bins symmetrically inside each parent reference "
        "window (H11 sparse guard; guarded by fine_bin_merge_max_morgans): cuts 1-SNP bin explosion ~5x on sparse "
        "10-12 sites/cM arrays while remaining an exact 100% no-op on dense WGS.")})
    fine_bin_merge_max_morgans: float = field(default=0.005, metadata={**_SF, "units": "Morgans", "provenance": (
        "Genetic-span ceiling 0.50 cM (0.005 M; H11 sparse guard) bounding mirror-symmetric coalescing of sparse fine "
        "painting bins (< min_bin_sites) inside their parent reference window.")})
    reference_window_morgans: float = field(default=0.002, metadata={**_SF, "units": "Morgans", "provenance": (
        "Maximum genetic width of a reference window for evidence tempering and pedigree reference decode (0.20 cM; "
        "Wave 0C H12: avoids 30 kb long-read leakage that doubled genotype errors at 0.10 cM).")})
    reference_window_max_bp: int = field(default=200_000, metadata={**_SI, "units": "bp", "provenance": (
        "Physical upper bound on dense reference windows (200 kb; Wave 0C H12): bounds window physical span under "
        "5x-10x too-low fallback maps and subdivides Delta M = 0 coldspots.")})
    reference_window_min_bp: int = field(default=25_000, metadata={**_SI, "units": "bp", "provenance": (
        "Physical lower bound on reference windows (25 kb; Wave 0C H12): prevents 5x-high fallback maps (25 cM/Mb) "
        "from shrinking windows to 8-14 kb and inflating runtime 3x-6x, unless reference_window_max_sites or "
        "reference_window_merge_max_morgans forces a split.")})
    reference_window_max_sites: int = field(default=1024, metadata={**_SI, "units": "sites",
        "provenance": "Maximum selected sites per reference window (Wave 0C H12): bounds dense WGS working memory."})
    reference_window_min_sites: int = field(default=25, metadata={**_SI, "units": "sites", "provenance": (
        "Minimum selected sites per reference window (Wave 0C H12): coalesces sparse windows symmetrically while "
        "combined genetic span stays <= reference_window_merge_max_morgans and sites <= max_sites.")})
    reference_window_merge_max_morgans: float = field(default=0.02, metadata={**_SF, "units": "Morgans", "provenance": (
        "Hard genetic ceiling (2.0 cM; Wave 0C H12) guarding reference_window_min_sites and reference_window_min_bp "
        "coalescing on sparse and ultra-high-rate maps.")})
    reference_grid: bool = field(default=False, metadata={**_SB, "units": "1", "provenance": (
        "When True, build painting bins directly on the reference-window grid (B = W, window_index = 0..W-1) with no "
        "fine subdivision (used for painting/refit_reference and calibration).")})
    calibration_fold_max_bp: int = field(default=100_000, metadata={**_SI, "units": "bp", "provenance": (
        "Upper physical width cap (100 kb; Wave 0C H12 Job B) of contiguous read-independent calibration fold blocks "
        "for the joint observation fit.")})
    calibration_fold_min_bp: int = field(default=10_000, metadata={**_SI, "units": "bp", "provenance": (
        "Lower physical target width (10 kb; Wave 0C H12 Job B) of contiguous calibration fold blocks when "
        "read_sharing_reach_bp is small or absent.")})
    calibration_fold_min_sites: int = field(default=15, metadata={**_SI, "units": "sites", "provenance": (
        "Minimum sites per Job B calibration fold block (Wave 0C H12), subordinate to calibration_fold_max_morgans on "
        "sparse arrays.")})
    calibration_fold_max_morgans: float = field(default=0.01, metadata={**_SF, "units": "Morgans", "provenance": (
        "Hard genetic ceiling (1.0 cM; Wave 0C H12 Job B) on contiguous calibration fold blocks; takes precedence over "
        "calibration_fold_min_sites on sparse maps.")})
    emission_log_floor: float = field(default=-50.0, metadata={**_SF, "units": "nats", "provenance": (
        "Numerical lower bound of a site log emission (nats) guarding degenerate eps = 0, d = 0 or zero-mass "
        "painting-LOO corners against log(0) underflow. Audited in 4.44 (A-misc) across 12 saved runs: 0 cells trigger "
        "-50 (bit-identical against -700 everywhere; minimum mixed log likelihood is -14.8 nats under evidence LOO and "
        "-21.1 nats under painting LOO, >= 29 nats margin).")})
    minimum_release_posterior: float = field(default=0.9, metadata={**_SF, "units": "probability", "provenance": (
        "Evidence level (probability) of the release read by pedigree preparation (the released classes of its "
        "reference decode) and the family phase's tie boundaries. The contamination screen, the founder refit and "
        "the family phase's site errors read the label-pair posterior; the pedigree reads no posterior, its "
        "reference decode stores none. Not user-facing: the published calls use "
        "RELEASE_POSTERIOR (docs/methods/release.md). Moving the 4.35 readers to the budget instead made the "
        "contamination screen flag a clean parent on one design (correct parent edges 33 to 28) and raised phase sets "
        "8-45 % on known truth (4.36).")})
    label_continuity_minimum_switch_gain: float = field(default=2.0, metadata={**_SF, "units": "count", "provenance": (
        "Minimum reduction in painted switches for a suffix relabelling (switches); also sets the score-screen "
        "admission level in switch units. Audited in 4.44 across 17 saved runs, TroMau, and synthetic truth stress "
        "tests: 0 false moves across min_gain in [1, 4] on 6 clean/stress simulations, while 2.0 retains the "
        "zero-loser TroMau chr7 repair (gain = 2.26, lost at 3.0).")})
    label_continuity_maximum_loser_ratio: float = field(default=0.1, metadata={**_SF, "units": "share", "provenance": (
        "Maximum switch-loser to switch-winner sample ratio (dimensionless); protects shared recombinant lineages "
        "during row relabelling. Audited in 4.44: 0% false positives on 15-65% shared recombinant lineages and 0 false "
        "moves across [0.05, 0.30] on 6 clean/stress simulations, while 0.1 tolerates 1/20 real crossovers at a "
        "planted exchange (which 0.05 misses).")})
    label_continuity_check_budget: int = field(default=64, metadata={**_SI, "units": "count", "provenance": (
        "Maximum charged candidate checks per search iteration, including tie peers (candidates). An unresolved class "
        "withholds its repair and ends the search with check_budget_reached; capability rejections need no decode or "
        "charge. Audited in 4.44 across 17 saved runs, TroMau, and K = 30 synthetic stress: 0 budget hits (max_checks "
        "= 11 << 64) and 3/3 planted exchanges recovered in 3 checks at K = 30.")})
    label_continuity_max_moves: int = field(default=256, metadata={**_SI, "units": "count", "provenance": (
        "Maximum accepted suffix-transposition moves per component (moves); bounds the outer relabelling loop to "
        "O(1) full-component screens and decodes in L and N (each accepted move still requires re-decoding the full "
        "component). Far above the <= 3 moves observed across 4.44 validation runs and TroMau, leaving typical runs "
        "exact while preventing O(N^2 B^2) worst-case runtime on adversarial inputs.")})
    label_continuity_direction_morgans: float = field(default=0.0005, metadata={**_SF, "units": "Morgans",
        "provenance": (
            "Minimum genetic flank distance (0.05 cM; H11, audited in 4.44 N-paint) inspected on each side of a link "
            "point when classifying winner switch directions, combined with at least 2 bins and bounded by "
            "reference_window_max_bp in coldspots.")})
    viterbi_tie: float = field(default=VITERBI_TIE, metadata={**_SF, "units": "nats", "provenance": (
        "Viterbi predecessor tie quantum (nats); noise_quantum(1.9e-6) places the preference for fewer track changes "
        "above the measured score-gap noise scale.")})

    def __post_init__(self) -> None:
        if not self.divisor_grid:
            raise SettingsError("divisor_grid must contain finite divisors >= 1")
        for x in self.divisor_grid:
            require_bounds(x, "divisor_grid", low=1)
        for name in ("confidence_divisor", "path_divisor"):
            require_bounds(getattr(self, name), name, low=1)
        for name in ("calibration_folds", "observation_fit_folds"):
            require_int(getattr(self, name), name, low=2)
        for name in ("estimation_iterations", "max_bin_sites", "min_bin_sites", "reference_window_max_bp",
                     "reference_window_max_sites", "calibration_fold_min_bp", "calibration_fold_min_sites"):
            require_int(getattr(self, name), name, low=1)
        require_int(self.label_continuity_check_budget, "label_continuity_check_budget", low=0)
        require_int(self.label_continuity_max_moves, "label_continuity_max_moves", low=0)
        for name in ("initial_switch_rate", "estimate_grid", "max_bin_morgans", "reference_window_morgans",
                     "calibration_fold_max_morgans", "label_continuity_minimum_switch_gain"):
            require_positive(getattr(self, name), name)
        for name in ("viterbi_tie", "fine_bin_merge_max_morgans", "label_continuity_direction_morgans"):
            require_nonneg(getattr(self, name), name)
        require_bounds(self.exclusion_epsilon_flag, "exclusion_epsilon_flag", low=0.0, high=0.5)
        require_bounds(self.emission_log_floor, "emission_log_floor", high=0.0)
        require_bounds(self.max_bin_morgans, "max_bin_morgans", high=self.reference_window_morgans * (1.0 + 1e-12))
        require_int(self.reference_window_min_bp, "reference_window_min_bp", low=0, high=self.reference_window_max_bp)
        require_int(self.max_bin_sites, "max_bin_sites", high=self.reference_window_max_sites)
        require_int(self.reference_window_min_sites, "reference_window_min_sites", low=1,
                    high=self.reference_window_max_sites)
        require_bounds(self.reference_window_merge_max_morgans, "reference_window_merge_max_morgans",
                       low=self.reference_window_morgans * (1.0 - 1e-12))
        require_int(self.calibration_fold_max_bp, "calibration_fold_max_bp", low=self.calibration_fold_min_bp)
        require_choice(self.read_classes, "read_classes", (1, 3, 5, 7, 9))
        require_bounds(self.foreign_read_share, "painting.foreign_read_share", low=0.0, high=1.0, high_inclusive=False)
        # >= 1/2: one released pair per bin; <= the published level: every published call is an evidence call
        require_bounds(self.minimum_release_posterior, "minimum_release_posterior", low=0.5, high=RELEASE_POSTERIOR)


__all__ = [
    "PaintingParameters", "ReadStateParameters", "NOMINAL_WINDOW_SITES", "EMISSION_RESCALE_BELOW", "RATE_BOUNDS",
    "SHARE_BOUNDS", "ERROR_RATE_BOUNDS", "MASS_BOUNDS", "MASS_PRIOR_ALPHA", "RESET_RATE_SCAN_POINTS", "MASS_NEWTON_STEPS",
    "FIDELITY_RATE_STARTS", "MINIMUM_SWITCH_PROBABILITY", "INFORMATIVE_SPREAD", "VITERBI_TIE", "MAXIMUM_MASK_STATES",
    "EMISSION_CACHE_MAX_BYTES", "WINDOW_BYTES", "READ_STATE_CACHE_BYTES", "READ_STATE_BATCH_BYTES",
    "READ_TABLE_CACHE_BYTES", "PILOT_CACHE_BYTES", "AMPLITUDE_CACHE_BYTES",
    "CONTAMINATION_ALPHA_BOUNDS", "CONTAMINATION_ERROR_BOUNDS", "CONTAMINATION_ABSORBED_ERROR",
    "CONTAMINATION_SOLVER_STEPS", "CONTAMINATION_SOLVER_RESOLUTION", "CONTAMINATION_EM_STEPS",
    "CONTAMINATION_EM_TOLERANCE", "CONTAMINATION_ERROR_SCAN_POINTS",
    "CONTAMINATION_Q_BINS", "CONTAMINATION_PROBABILITY_FLOOR", "CONTAMINATION_NORMAL_MAD_SCALE", "RATE_LIMIT",
    "RATE_FLOOR", "MISREAD_STARTS", "SANDWICH_WINDOWS_BP", "RATE_SCORE_TOLERANCE", "MATERIAL_RATE_DIFFERENCE",
    "PROFILE_NLL_RISE",
]
