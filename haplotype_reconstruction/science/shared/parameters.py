"""Constants that every stage shares: the founder-copying process (docs/methods/genetic_map.md#cp01) and the error
budget of a released call.

Declares values only; science/shared/copying.py holds the model that reads them.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "COPYING_RATE", "PATH_DIVISOR", "RESET_PROBABILITY_FLOOR", "TRACT_SHARE", "TRACT_LENGTH_BP",
    "FAILURE_RATE", "FAILURE_LENGTH", "UNIFORM_HOMOZYGOTE", "UNKNOWN_ALLELE_PRIOR",
    "FOUNDER_CALL_PROBABILITY", "RELEASE_ERROR", "RELEASE_POSTERIOR", "RELEASE_LOG_ODDS",
    "HOMOZYGOTE_MISS_FACTOR", "CALIBRATION_EVIDENCE_EDGES", "CALIBRATION_TERM_EDGES", "CALIBRATION_LOGIT_MAX",
    "CALIBRATION_LIKELIHOOD_FLOOR", "CALIBRATION_FAILURE_START", "CALIBRATION_FAILURE_ITERATIONS",
    "CALIBRATION_FAILURE_TOLERANCE", "CALIBRATION_FAILURE_BOUNDS", "CALIBRATION_PAVA_BISECTION_STEPS",
    "CALIBRATION_MAX_BIN_MORGANS",
    "YIELD_DIFF_TOLERANCE", "YIELD_LOG_FLOOR",
    "CHAIN_LOW", "CHAIN_HIGH", "LOG_RATIO_NEAR", "LANE_WIDTH", "LANE_ALIGN", "LANE_MIN_WIDTH",
    "RELEASE_SAMPLE_BATCH", "COMBINE_TILE",
]

# Local selection's posterior threshold, also used by direct assembly
# callers without a run configuration. See PathReleaseParameters.
FOUNDER_CALL_PROBABILITY = 0.85

# Resets per Morgan per homologue in the copying process (science/shared/copying.py): at a reset a homologue copies
# a founder drawn uniformly, so it changes founder at r (1 - 1/K) per Morgan. One declared number for the run. 2 is
# the scale of an F2, whose homologues have passed through two meioses since the founders; a reset is a modelling
# device (a crossover can stay within a founder), other crosses have other histories, and cohorts mix generations.
# The painting, which estimates its own rate of changes per component, reports what the data say (1.7 to 2.0
# changes per Morgan on the simulated F2 designs, r of 2.0 to 2.4 at six founders). Stages before the painting read
# the declared value: the cost of a change depends on it through its logarithm (across a short gap a factor of two
# moves it by 0.7 nats, 2.8 in the binned objectives). Whole-pipeline runs on known truth: at 2 everywhere founder allele errors
# move by +0.14 % against release 4.28's mixed rates, at 1 by +1.6 % (lab429, release 4.29). Kept declared (lab444
# C-rate): true mixed-cohort switching rate r_true lies tightly in 1.97-2.47 / M across 12 well-scaled crosses
# (real TroMau painted 1.35 / M, K = 30 run 1.69 / M). Across a 32x sweep (0.5-16.0 / M), 6/8 arms have 100%
# identical full assembly, pure F1 (r_true = 0.97 / M) is 100% perfect at every rate, and pure F8 (r_true = 7.52 / M)
# is worse and 36% slower at oracle r = 8.0 / M (10.54% vs 9.80% error at r = 2.0 / M). Every early data-driven
# estimator fails falsification: E1 (relatedness rate) passes its gate on only 1/14 arms, while E2 (single-block
# discovery copying MLE) and E3 (L1 multi-block MLE) explode to 16-32 / M (8-18x too high, even with oracle truth
# panels) on realistic WGS arms, degrading h_sparse_lowdepth assembly (switches 2 -> 8, error 1.76% -> 2.75%) and
# collapsing lowdepth pilot outlier estimation (7.7e-4 -> 1e-7). Painting estimates switch_rate per component from data.
COPYING_RATE = 2.0
# The multiplier of the cost of a change in discovery's fixed-K cost (an objective that maximises over paths of
# evidence summed inside bins), and the divisor of the painting's path strength. Until release 4.34 the join and
# the refinement proposal surrogate read it too; they now read science/assembly/parameters.py
# ASSEMBLY_PATH_DIVISOR, because assembly's scoring view carries the read-sharing correction. Motivation: summed per-site evidence overstates what a stretch of sites says about a path, because
# reads span sites. The value is empirical, from whole-pipeline runs on known-truth designs of six to eight founder
# haplotypes: in the join the cost alone failed (one catastrophic relink) and 2, 4 and 8 times the cost could not
# be ranked (single chromosome-scale junctions decide the totals); discovery and the surrogate were compared at 1
# and 4 times the cost; the painting's divisor was fixed in release 4.25. One shared value (lab429, release 4.29).
PATH_DIVISOR = 4.0
# Lower bound of a reset probability, so that a zero map distance has a finite cost.
RESET_PROBABILITY_FLOOR = 1e-15

# --- The unexplained stretch (model audit section D, release 4.30; science/shared/misfit.py) ---------------------
# The UNEXPLAINED COPY: the stationary probability w that a sample copy is unexplained by the panel as a LABEL of the
# copying process (an absent haplotype); a sample's two copies are independent. Not declared (release 4.36): it is
# estimated per contig from discovery's own fits (science.shared.misfit.copy_mass_estimate,
# contracts.discovery.UnexplainedCopyEstimate): w = (x + 1/2) / (n + 1) over the x unknown copies among the n copies with
# depth of the contig's discovered blocks (Jeffreys). Local selection and the painting read that estimate. Discovery
# and the observation pilot, which run before it exists, start from 1 / (2N) (science.shared.misfit.start_copy_mass):
# one copy among the cohort's 2N homologues, the least mass at which a single unexplained copy is expected. The MAP
# share discovery returns moves by at most 40 % over w = 0.001 to 0.02 (lab436 d_proc), so the start does not decide it.

# A TRACT: a stretch over which a row is locally wrong for a copy while its label continues. Stationary share of a
# copy's length inside tracts (dimensionless fraction): read by the assembly linker and used as the starting value of
# painting's per-component error-tract estimate. Kept declared (lab444 D-proc(b)(1), 24 real L1+L2 batches across 8
# designs + 8 synthetic 1%-5% 20-50 kb error-tract batches): top-1 gap-1 linkage accuracy is invariant (0/24 changes,
# mean 0.99283, mean beam Jaccard >= 0.987) across 0.1x-3x in TRACT_SHARE and 0.1x-10x in TRACT_LENGTH_BP. Disabling
# the tract (s = 0) degrades 5% 20 kb panel-row error-tract linkage by -7.61 pp (core: 1.0000 -> 0.9239) and -5.45 pp
# (h_var_map: 0.9158 -> 0.8614), while (0.001, 20 kb) sits at the protective optimum (s = 0.1x and L = 2 kb each lose
# -3.26 pp on core). Linker marginal log-likelihood fails identifiability: it collapses to s = 0 on clean crosses and
# to the shortest length L = 2 kb on realistic crosses (adq, tc3 -123.1 nats, d3p_f0 -14.4 nats) by absorbing isolated
# site misfit.
TRACT_SHARE = 0.001
# Mean length of a local panel-error tract (bp; 20 kb): read by the assembly linker and used as the starting length of
# painting's per-component error-tract estimate. Kept declared with TRACT_SHARE (lab444 D-proc(b)(1): 0/24 gap-1
# changes across 2-200 kb on real L1+L2 batches; L = 2 kb loses -3.26 pp on core and -2.97 pp on h_var_map under 5%
# 20 kb panel-row error tracts, while linker marginal log-likelihood collapses to L = 2 kb on realistic crosses).
TRACT_LENGTH_BP = 20000.0
# A painting FAILURE: a stretch over which a painted homologue is not its parent's copy. Entry rate per Morgan of the
# working map (1/Morgan): read by the family phase. Kept declared (lab444 D-proc(b)(2), 10 designs spanning clean,
# low-depth, long-read, variable-map and realistic stress arms + 2 controlled false-pedigree-edge stress tests):
# (0.2 / M, 0.0025 M) gives stationary occupancy 0.0005 (half the RELEASE_ERROR = 0.001 margin) and sits at the Pareto
# knee across opposing failure modes. Raising FAILURE_RATE to 0.6-2.0 / M pushes occupancy above 0.001 and cuts
# low-depth call rate by -5.2% to -20.0% (lowdepth) and -2.7% to -14.3% (h_sparse_lowdepth); lowering it
# (0.02-0.06 / M) worsens adq (+446..+751 GT errors) and low-depth false-edge errors (54 -> 96, switches 2 -> 4). Both
# data-driven estimators fail falsification: 2-pass empirical V == 2 estimation suffers positive-feedback blowup on adq
# (L -> 0.0060 M, +817 / +28% errors), and transferring painting's fidelity chain applies bp panel-tract rates to a
# different process (350x rate swing; regressing lowdepth_false_edges 54 -> 68, switches 2 -> 4, -1,404 called GTs).
FAILURE_RATE = 0.2
# Mean length of a painting-failure (not-a-copy) run in the family phase (Morgan; 0.25 cM). Kept declared with
# FAILURE_RATE (lab444 D-proc(b)(2)): stationary occupancy lambda*L/(1 + lambda*L) = 0.0005 sits at the Pareto knee.
# Shortening FAILURE_LENGTH (0.00025-0.00075 M) destroys false-pedigree-edge protection (core_false_edges: 1 ->
# 257-493 errors, switches 1 -> 5-7; lowdepth_false_edges: 54 -> 84-112 errors, switches 2 -> 4), while lengthening it
# (0.0075-0.025 M) inflates adq errors (+955, 2,939 -> 3,894).
FAILURE_LENGTH = 0.0025

# --- Uniform allele fallback and unknown-founder prior (lab444 A-misc; science/shared/misfit.py, emissions.py) ---

# Homozygote share (q0 = q2 = 0.25, q1 = 0.50; dimensionless probability) of the uniform f = 1/2 Hardy-Weinberg allele
# law used by science.shared.misfit.cohort_law as an API/unit-test fallback when cohort=None. Never reached in
# production, where stages/evidence always populates Dirichlet-smoothed leave-one-out cohort frequencies (lab444 A-misc
# audit: 0 production callers pass cohort=None).
UNIFORM_HOMOZYGOTE = 0.25
# Predictive ALT-allele probability (dimensionless probability, Bernoulli(1/2)) for an uncalled (-1) founder allele in
# shared pair-code emissions (science.shared.emissions, assembly founder_gate, observation pilot).
# Kept declared at 0.5 as the minimax MNAR-safe prior (lab444 A-misc truth audit over 2,438 uncalled founder cells
# across lowdepth, h_sparse_lowdepth and h_var_map; 19,249 sample-blocks; 183 consecutive edges): uncalled founder
# alleles are strongly Missing Not At Random (at q < 0.10, P(true=ALT | uncalled) is 0.228-0.714, 4x-11x above mean
# q = 0.051-0.066, with a symmetric mirror at q > 0.90). Replacing 0.5 with cohort allele frequency q worsens allele
# NLL on 2/3 real runs (0.7931 vs 0.6931 on lowdepth; 0.7425 vs 0.6931 on h_var_map), cuts the tightest Join margin
# more than in half on h_sparse_lowdepth (3.93 -> 1.70 nats), lowers Linker diagonal probability on uncalled rows
# (0.8693 -> 0.8668), and drops synthetic MNAR rare-ALT diplotype accuracy from 100.0% to 88.6%.
UNKNOWN_ALLELE_PRIOR = 0.5

# --- The error budget of a released call (model audit section F, release 4.32) -----------------------------------
# A call (a founder allele, a painted label, a genotype, a phase, a phase-set continuation) is released when the
# posterior probability that it is right is at least 1 - RELEASE_ERROR; otherwise it is withheld (missing). One
# declared number for every stage: 0.1 % per released call (the owner's ceiling, 3 December 2026). A threshold on a
# probability is RELEASE_POSTERIOR; on log odds against the alternative, RELEASE_LOG_ODDS = ln((1 - e) / e) = 6.907
# nats. The rule is only as good as the posterior's calibration: each stage's posterior was tested against known
# truth where it acts (lab432, docs/methods/release.md).
RELEASE_ERROR = 0.001
RELEASE_POSTERIOR = 1.0 - RELEASE_ERROR
RELEASE_LOG_ODDS = math.log((1.0 - RELEASE_ERROR) / RELEASE_ERROR)

# --- The allele-loss (miss) channel of the observation law (release 4.34; science/shared/observation.py) ---------
# At a site with an allele-loss rate m (estimated per site after the painting, science/refit/miss.py) one allele's
# evidence is lost: ALT loss (rate m > 0) -- a heterozygote's ALT evidence is lost with probability m and its retained
# reads are REF-like, L_m(1) = (1 - m) L(1) + m L(0) -- or, the same law with REF and ALT exchanged, REF loss (rate
# recorded as -m), L_m(1) = (1 - m) L(1) + m L(2) (the pipeline is equivariant under swapping the allele labels). The
# homozygote of the lost allele would be lost at the rate m f: L_m(2) = (1 - m f) L(2) + m f L(0) under ALT loss,
# L_m(0) = (1 - m f) L(0) + m f L(2) under REF loss. f = 0: a homozygote whose molecules of the one allele are all
# lost leaves none of the other allele to report, so a read set of the other allele at that homozygote needs a
# separate mechanism, and the data support none (lab434m M3: f = 0.02 against 0 moved the refit's hard-site ALT error
# by 0.2-1 point, within its sampling noise; Sol review rev434d item 1). Kept as a declared parameter at 0.
HOMOZYGOTE_MISS_FACTOR = 0.0

# --- Calibration of the search posterior (release 4.36, 4.38; science/shared/calibration.py) ---------------------
# Computational resolution of the held-out carrier estimator, not model constants: the histogram bins of |E_-n| (the
# rest of a cell's evidence, nats; 0.25 below 10, 1 to 40, one bin above), the bins of a carrier's aligned
# log-likelihood ratio (0.1 nats over [-15, 15], one open bin at each end) and the upper bound of the continuous
# isotonic logit h search [0, CALIBRATION_LOGIT_MAX] (30 nats, ~1e-13 error floor, well past the 6.9-nat release
# budget). The release budget's log odds (6.9 nats) sit inside the finest region of |E_-n|. The fit is a pure function
# of the binned counts, so these definitions belong with the shared parameters.
CALIBRATION_EVIDENCE_EDGES = np.concatenate([np.arange(0.0, 10.0, 0.25), np.arange(10.0, 40.0, 1.0), [40.0, np.inf]])
CALIBRATION_TERM_EDGES = np.concatenate([[-np.inf], np.arange(-15.0, 15.0001, 0.1), [np.inf]])
# Upper bound (nats) of the continuous isotonic logit h maximisation [0, CALIBRATION_LOGIT_MAX] (~1e-13 error floor).
CALIBRATION_LOGIT_MAX = 30.0
# Numerical likelihood floor (probability) before taking logarithms in panel calibration.
CALIBRATION_LIKELIHOOD_FLOOR = 1e-300
# Conventional failed-site share s for a completely flat, nonempty likelihood (fraction).
CALIBRATION_FAILURE_START = 1e-3
# A half-unit bracket needs at most 46 halvings at this tolerance, with extra steps for binary64.
CALIBRATION_FAILURE_ITERATIONS = 52
# Absolute bracket width on the failed-site share s (fraction).
CALIBRATION_FAILURE_TOLERANCE = 1e-14
# Lower and upper bounds on the failed-site minority share s (fraction; lower bound keeps log s finite).
CALIBRATION_FAILURE_BOUNDS = (1e-12, 0.5)
# Bisection iterations solving the continuous PAVA profile MLE (steps; CALIBRATION_LOGIT_MAX / 2^52 ~ 6.7e-15 nats).
CALIBRATION_PAVA_BISECTION_STEPS = 52
# Default switch-aware HMM bin span resolution for wide-block calibration (Morgans; 0.025 cM).
CALIBRATION_MAX_BIN_MORGANS = 0.00025
for _grid in (CALIBRATION_EVIDENCE_EDGES, CALIBRATION_TERM_EDGES):
    _grid.setflags(write=False)
del _grid

# --- Ordered per-founder read-yield observation channel (release 4.38; science/shared/yield_loss.py) -------------
# Minimum absolute difference |rho_x - rho_y| (dimensionless ratio) between two painted founders' local relative
# read yields required to engage the ordered read-yield likelihood kernel instead of the standard unordered
# likelihoods. At equal yields the ordered channel reduces identically to the deployed unordered model.
YIELD_DIFF_TOLERANCE = 1e-6
# Lower probability floor (dimensionless probability) applied before taking logarithms of mixed ordered read-yield
# observation probabilities (never binding at a positive outlier rate; matches science.refit.parameters.MISS_LOG_FLOOR).
YIELD_LOG_FLOOR = 1e-300

# --- Shared diploid copying-model kernel constants (science/shared/copying_model.py) ----------------------------
# Running products of one-bit likelihood ratios move into the log total outside [CHAIN_LOW, CHAIN_HIGH]
# (dimensionless bounds preventing overflow and underflow); LOG_RATIO_NEAR is the dimensionless close-ratio boundary
# selecting log1p for numerical stability.
CHAIN_LOW = 2.0**-300
CHAIN_HIGH = 2.0**300
LOG_RATIO_NEAR = 0.5
# Resource-only sample lane and reduction layout (values never depend on these): 64 sample lanes per likelihood block,
# multiples of 8 lanes for vector alignment, 16-lane narrowest worker block, 128 samples per release batch, and
# 4096-element parallel reduction tiles.
LANE_WIDTH = 64
LANE_ALIGN = 8
LANE_MIN_WIDTH = 16
RELEASE_SAMPLE_BATCH = 128
COMBINE_TILE = 4096
