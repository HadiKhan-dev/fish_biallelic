"""Family-phase model, solver and release constants.

Only ``protected_intervals`` is user-visible; the stage supplies decoded breakpoint intervals.
Recombination rates come from the chromosome's genetic map; the
founder label process comes from the painting's estimated copying model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ...core.errors import SettingsError
from ..shared.parameters import FAILURE_LENGTH, FAILURE_RATE, RELEASE_LOG_ODDS, RELEASE_POSTERIOR


# Independent site blocks bound scoring scratch per worker. The prevalence solver uses
# a fixed double-precision bracket and snaps its numerical endpoints to exact 0 and 1.
SITE_ERROR_BATCH = 384  # sites
SITE_ERROR_BISECTIONS = 54  # iterations to resolve the unit interval in float64
SITE_ERROR_PREVALENCE_BOUNDARY = 1e-15  # probability, within rounding of a bracket endpoint
# Bounds clipping the chromosome-wide empirical ALT allele share for panel-allele flip uncertainty (FP14; probability;
# default of PhaseParameters.prior_bounds). Enforces min(p, 1 - p) >= 0.01 = 10 * RELEASE_ERROR so |logit_prior| <=
# 4.595 < 6.907 = RELEASE_LOG_ODDS and the chromosome-wide prior alone can never release a zero-other-carrier founder
# allele. Kept declared (lab444 A-misc: contig ALT share lies in [0.2666, 0.3752] across 6/6 saved runs, making
# [1e-4, 1-1e-4], [0.01, 0.99] and [0.05, 0.95] 100% bit-identical; on synthetic skewed contigs at share = 0.0005,
# loosening to (1e-4, 1-1e-4) breaches RELEASE_ERROR = 0.001 with zero carriers and halves low-carrier true-ALT recall
# from 24.3% to 12.0%).
PRIOR_BOUNDS = (0.01, 0.99)


@dataclass(frozen=True)
class PhaseParameters:
    """Pedigree founder-mosaic phase of one chromosome (docs/methods/family_phase.md).

    Model:
      failure_rate: rate per Morgan of the working map at which a homologue linked to a parent enters the
        not-a-copy state (a painting failure: a painting or panel error, conversion or mutation, or a false edge);
        its label is then free (science.shared.parameters.FAILURE_RATE).
      failure_length: mean length of a not-a-copy run (Morgans; science.shared.parameters.FAILURE_LENGTH).
    Solver (exact block coordinate ascent):
      max_sweeps: work cap on block sweeps. Every applied block raises the objective by more than
        ``gain_quantum`` nats, so the ascent terminates without it; a component that reaches the cap keeps its
        (valid) current state and is recorded as not settled.
      gain_quantum: smallest objective gain (nats) for which a block path is applied.
      tie_quantum: Viterbi scores within this many nats are tied; ties keep the current state, then the lowest
        index (the highest under the explicit convention reversal).
    Identity junctions (bin edges where panel rows may have exchanged founder identity):
      junction_min_samples: distinct samples whose free or not-a-copy tracks must switch between the same two
        labels at one bin edge for the edge to be a junction candidate.
      junction_pin_nats: a carrier of both junction labels keeps its phase join across a candidate only when the
        parental homologue it copies there is pinned by the parent's own reads: on each flank the parent's pair beats
        every pair putting the other junction label on that homologue, whatever the partner, by at least this many
        nats.
      junction_pin_morgans: genetic flank span (Morgans) inspected on each side of a junction candidate while
        the parent's labels stay put (capped by ``junction_pin_max_bp`` in coldspots and ``junction_pin_max_bins``).
      junction_pin_max_bp: physical flank cap (bp) for the Morgan flank walk on low-recombination/coldspot spans.
      junction_pin_max_bins: fine-bin cap for the Morgan flank walk.
      junction_pin_min_sites: minimum painted sites inspected on each flank before stopping on sparse maps
        (guarded by ``junction_pin_max_morgans_sparse``).
      junction_pin_max_morgans_sparse: hard genetic ceiling (Morgans) on the sparse-map site-floor flank walk.
    Release (release.py):
      The release's site model: given its label pair, each homologue carries its label's panel allele (with its own
        leave-one-out flip probability, allele_evidence.py) or, with probability e = 1 - sqrt(1 - eps), departs to an
        allele drawn from the site's cohort ALT frequency q2 + q1/2, eps the run's outlier rate (estimated at the
        painting calibration; science.shared.observation), so the pair departs with probability eps
        (release_kernels.site_posteriors).
      genotype_posterior: a genotype is called where its posterior reaches this value (the shared release
        posterior, docs/methods/release.md).
      phase_posterior: a heterozygous call is eligible for phased release where its ordered allele posterior
        reaches this value. The same threshold defines high propagated noncopy support for the local agreement
        mask, requiring as strong support for uncertain origin as for calling a copy source.
      set_posterior: a gauge sample's phase set continues while the orientation of its alleles, given the set's
        anchor, stays at or above this value at its heterozygous bins (the median over a bin's witness sites, those
        confidently heterozygous under the set statistic's site model, of max(P01, P10) / (P01 + P10), release.py);
        uncertainty about which labels it carries does not break a set. The shared release posterior; the statistic
        is a median of per-site orientation certainties, a decision statistic, not a calibrated probability that a
        whole set or a continuation is right (longer sets still carry an upstream identity error over more sites).
        The set statistic reads the release's site model with no departure: the label pair, its panel-allele flips
        and the run's misread channel (release.py). Derivation: a departure (eps above) moves one homologue off its
        label at one site, so it carries no evidence about which homologue carries which label, the frame a set
        continues; an isolated departure is absorbed by the median over the bin's witness sites, and the per-site
        phase calls keep it (phase_posterior). A fully determined heterozygous witness (one label pair, no flip) then
        has certainty exactly 1 for every misread rate, and the statistic falls below this value only through the
        label-pair posterior and the panel-allele flips. A departure inside the statistic double-counts the median's
        robustness: on the 4.35 benchmark (30 simulated designs, two contigs each) the run's own eps there added 5.7 %
        phase sets (k16b, eps 0.0087: +83 %) and removed no switch, while no departure gives 1.5 % fewer sets than 4.20's
        working 0.001 against a uniform genotype, with the same switches and long switches (767, 48) and no more
        continuations across a true switch (86 vs 90; lab436 f_set). 4.20 kept that departure so that a label pair
        whose alleles cannot produce the reads entered at 50/50 instead of dropping out, against near-ties released
        as long switches; the benchmark shows no such switch without it.
        Phase sets also break at junction candidates for samples carrying both labels unless a parental homologue
        pins them, and, for samples without a linked parent, at painting tie boundaries (release.py); a sample with
        children keeps a tie break only where its children-anchored orientation certainty (the same statistic) at
        the nearest bin with a witness site on either side is below this value. Its odds, log(set_posterior /
        (1 - set_posterior)) = 6.9 nats, also decide a parent's pairing at a double label change (model.py): a joint
        move to the other pairing is kept only when it raises the objective by more than that, and a pairing whose
        alternative is closer breaks the parent's and its children's sets there (a working margin against one
        optimized alternative, not a calibrated pairing posterior).
      prior_bounds: lower and upper probability bounds clipping the chromosome-wide empirical ALT allele share for
        panel-allele flip uncertainty (FP14; default PRIOR_BOUNDS = (0.01, 0.99), enforcing 10 * RELEASE_ERROR so
        |logit_prior| <= 4.595 < RELEASE_LOG_ODDS).
      protected_intervals: (contig, start, end) closed bp intervals across which meiosis chains reset (the switch
        probability is 1/2): reference-order breakpoints, and both ends of reversed segments.
    """

    failure_rate: float = field(
        default=FAILURE_RATE,
        metadata={
            "provenance": (
                "FP02; the run's painting-failure rate (science.shared.parameters.FAILURE_RATE): a linked homologue "
                "enters the free not-a-copy state at this rate per Morgan of the working map. Kept declared (lab444 "
                "D-proc(b)(2), 10 designs + 2 false-pedigree-edge stress tests): (0.2 / M, 0.0025 M) sits at the "
                "Pareto knee (occupancy 0.0005 = 0.5 * RELEASE_ERROR); raising to 0.6-2.0 / M cuts low-depth call "
                "rate -5.2% to -20.0%, lowering to 0.02-0.06 / M worsens adq (+446..+751 GT errors) and low-depth "
                "false-edge errors (54 -> 96, switches 2 -> 4), and empirical / fidelity-transferred estimators fail "
                "falsification."
            ),
            "units": "1/Morgan",
        },
    )
    failure_length: float = field(
        default=FAILURE_LENGTH,
        metadata={
            "provenance": (
                "FP02; the run's painting-failure length (science.shared.parameters.FAILURE_LENGTH): mean not-a-copy "
                "run, which sets the exit rate. Kept declared (lab444 D-proc(b)(2)): shortening to 0.00025-0.00075 M "
                "destroys false-pedigree-edge protection (core_false_edges 1 -> 257-493 errors, switches 1 -> 5-7; "
                "lowdepth_false_edges 54 -> 84-112 errors, switches 2 -> 4), while lengthening to 0.0075-0.025 M "
                "inflates adq errors (+955, 2,939 -> 3,894)."
            ),
            "units": "Morgan",
        },
    )
    max_sweeps: int = field(
        default=30,
        metadata={
            "provenance": (
                "FP07-FP08; cap of 30 block-sweep passes; reaching it retains the current valid state as "
                "unsettled."
            ),
            "units": "passes",
        },
    )
    gain_quantum: float = field(
        default=1e-6,
        metadata={
            "provenance": "FP07; strict minimum accepted local objective gain of 1e-6 nats.",
            "units": "nats",
        },
    )
    tie_quantum: float = field(
        default=1e-9,
        metadata={
            "provenance": (
                "FP04; absolute Viterbi tie band 1e-9 nats, preferring the incumbent then the explicit index "
                "convention."
            ),
            "units": "nats",
        },
    )
    junction_min_samples: int = field(
        default=2,
        metadata={
            "provenance": "FP10; require 2 distinct switching samples to nominate a founder-identity junction.",
            "units": "samples",
        },
    )
    junction_pin_nats: float = field(
        default=RELEASE_LOG_ODDS,
        metadata={
            "provenance": (
                "FP10; pin a homologue at the release log odds ln((1 - e) / e) of the shared error budget "
                "(science.shared.parameters.RELEASE_ERROR) of parental own-read evidence per flank."
            ),
            "units": "nats",
        },
    )
    junction_pin_morgans: float = field(
        default=0.02,
        metadata={
            "provenance": (
                "FP10 / H14; inspect at least 2.0 cM (10 x 0.20 cM reference windows; matching baseline's ~2.2 cM "
                "flank on TroMau chr6) per flank while parental labels stay put."
            ),
            "units": "Morgans",
        },
    )
    junction_pin_max_bp: int = field(
        default=2_000_000,
        metadata={
            "provenance": "FP10 / H14; 2 Mb physical flank cap preventing unbounded walks in Delta M = 0 coldspots.",
            "units": "bp",
        },
    )
    junction_pin_max_bins: int = field(
        default=200,
        metadata={
            "provenance": "FP10 / H14; fine-bin cap on the Morgan flank walk.",
            "units": "bins",
        },
    )
    junction_pin_min_sites: int = field(
        default=1000,
        metadata={
            "provenance": (
                "FP10 / H14; sparse-map site floor matching baseline 10 x 100 painted sites per flank, recovering "
                "all pinnable flanks on fine Morgan grids (TroMau chr6 audit: 88 -> 82 = unbounded)."
            ),
            "units": "sites",
        },
    )
    junction_pin_max_morgans_sparse: float = field(
        default=0.25,
        metadata={
            "provenance": "FP10 / H14; 25 cM genetic ceiling bounding the sparse-map site-floor flank extension.",
            "units": "Morgans",
        },
    )
    genotype_posterior: float = field(
        default=RELEASE_POSTERIOR,
        metadata={
            "provenance": (
                "FP17-FP19; release a genotype (and count a confidently heterozygous witness) at the shared release "
                "posterior 1 - RELEASE_ERROR (science.shared.parameters)."
            ),
            "units": "probability",
        },
    )
    phase_posterior: float = field(
        default=RELEASE_POSTERIOR,
        metadata={
            "provenance": (
                "FP17-FP21; release an ordered heterozygote and a meiosis chain at the shared release posterior "
                "1 - RELEASE_ERROR, also requiring equivalently strong propagated noncopy support "
                "in both solves for a local phase mask."
            ),
            "units": "probability",
        },
    )
    set_posterior: float = field(
        default=RELEASE_POSTERIOR,
        metadata={
            "provenance": (
                "FP08/FP18-FP19; continue a phase set at the shared release posterior 1 - RELEASE_ERROR; its log "
                "odds also gate parental pairing moves."
            ),
            "units": "probability",
        },
    )
    prior_bounds: tuple[float, float] = field(
        default=PRIOR_BOUNDS,
        metadata={
            "provenance": (
                "FP14; bounds (0.01, 0.99) clipping the chromosome-wide empirical ALT allele share for panel-allele "
                "flip uncertainty. Enforces min(p, 1 - p) >= 0.01 = 10 * RELEASE_ERROR so |logit_prior| <= 4.595 < "
                "6.907 = RELEASE_LOG_ODDS and the chromosome-wide prior alone can never release a zero-other-carrier "
                "founder allele. Kept declared (lab444 A-misc: contig ALT share lies in [0.2666, 0.3752] on 6/6 "
                "saved runs, making [1e-4, 1-1e-4], [0.01, 0.99] and [0.05, 0.95] 100% bit-identical; on synthetic "
                "skewed contigs at share = 0.0005, loosening to (1e-4, 1-1e-4) breaches RELEASE_ERROR = 0.001 with "
                "zero carriers and halves low-carrier true-ALT recall from 24.3% to 12.0%)."
            ),
            "units": "probability",
        },
    )
    site_error_rates: tuple[float, ...] = field(
        default=(2.0**-10, 2.0**-9, 2.0**-8, 2.0**-7, 2.0**-6, 2.0**-5, 2.0**-4, 2.0**-3),
        metadata={
            "units": "probability",
            "provenance": (
                "D1 round 2; dyadic slab [2^-10, 2^-3] spans sparse to substantial recurrent wrong-allele reads "
                "in either homozygote, with equal weight per direction and rate. Upper bound 2^-3 = 0.125 is a "
                "heterozygote (h = 0.5) identifiability wall (4x separation below 0.5): extending to 2^-1 = 0.5 "
                "regressed genotype errors on all 3 realistic high-accuracy arms (tc3:c1 +75 / +8.5%, f3c2:chr2 "
                "+178 / +4.9%, d3p_f0:chr1 +83 / +7.0%). Lower bound 2^-10 is active on real TroMau (mode 2^-7, "
                "110-323 sites/contig at 2^-9, 43 at 2^-10 genome-wide). Continuous 1D MLE is 39.3x-40.8x slower "
                "in CPU; 8-point quadrature on [2^-10, 2^-3] matches 32-point exact integration (symdiff <= 1) "
                "and dyadic phase accuracy; keeping site_error over refit override_sites (88.3%-99.7% overlap) "
                "avoids +81 to +835 (+6.8% to +23.1%) genotype error regressions on standard-depth realistic arms."
            ),
        },
    )
    site_error_direction_posterior: float = field(
        default=0.5,
        metadata={
            "units": "probability",
            "provenance": "D1 round 2; use a strict posterior majority for one homozygote after marginalising the "
                          "rate and including the no-excess state.",
        },
    )
    protected_intervals: tuple[tuple[str, int, int], ...] = field(
        default=(),
        metadata={
            "provenance": (
                "FP02; supplied closed reference-order breakpoint intervals in bp; empty means no protected "
                "intervals."
            ),
            "units": "bp",
        },
    )

    def __post_init__(self):
        def _is_finite_real(value) -> bool:
            return not isinstance(value, (bool, np.bool_)) and isinstance(
                value, (int, float, np.integer, np.floating)
            ) and math.isfinite(float(value))

        if (
            not _is_finite_real(self.failure_rate)
            or not _is_finite_real(self.failure_length)
            or not self.failure_rate > 0
            or not self.failure_length > 0
        ):
            raise SettingsError("family_phase failure_rate (per Morgan) and failure_length (Morgans) must be positive")
        for name in ("max_sweeps", "junction_min_samples", "junction_pin_max_bp", "junction_pin_max_bins",
                     "junction_pin_min_sites"):
            value = getattr(self, name)
            if not _is_finite_real(value) or int(value) != value or value < 1:
                raise SettingsError(f"family_phase.{name} must be a positive integer")
        if (
            not _is_finite_real(self.junction_pin_morgans)
            or not _is_finite_real(self.junction_pin_max_morgans_sparse)
            or not self.junction_pin_morgans > 0
            or not self.junction_pin_max_morgans_sparse > 0
        ):
            raise SettingsError("family_phase junction pin Morgan bounds must be positive")
        if self.junction_pin_max_morgans_sparse < self.junction_pin_morgans:
            raise SettingsError("family_phase.junction_pin_max_morgans_sparse must be at least junction_pin_morgans")
        for name in ("genotype_posterior", "phase_posterior", "set_posterior"):
            value = getattr(self, name)
            if not _is_finite_real(value) or not 0.5 < value < 1:
                raise SettingsError(f"family_phase.{name} must lie strictly between 0.5 and 1")
        if self.set_posterior < self.phase_posterior:
            raise SettingsError("family_phase.set_posterior must be at least phase_posterior")
        if not _is_finite_real(self.junction_pin_nats) or not self.junction_pin_nats > 0:
            raise SettingsError("family_phase.junction_pin_nats must be positive")
        if (
            not _is_finite_real(self.gain_quantum)
            or not _is_finite_real(self.tie_quantum)
            or not self.gain_quantum > 0
            or not self.tie_quantum >= 0
        ):
            raise SettingsError("family_phase quanta must be positive")
        if not self.site_error_rates or any(
            not _is_finite_real(rate) or not (0.0 < rate < 0.5) for rate in self.site_error_rates
        ):
            raise SettingsError("family_phase.site_error_rates must be non-empty finite probabilities in (0, 0.5)")
        if not _is_finite_real(self.site_error_direction_posterior) or not (
            0.5 <= self.site_error_direction_posterior < 1.0
        ):
            raise SettingsError("family_phase.site_error_direction_posterior must lie in [0.5, 1)")
        if (
            not isinstance(self.prior_bounds, tuple)
            or len(self.prior_bounds) != 2
            or any(not _is_finite_real(bound) for bound in self.prior_bounds)
            or not (0.0 < self.prior_bounds[0] < self.prior_bounds[1] < 1.0)
        ):
            raise SettingsError("family_phase.prior_bounds must be two finite probabilities 0 < low < high < 1")
        for item in self.protected_intervals:
            if not isinstance(item, tuple) or len(item) != 3:
                raise SettingsError(
                    "family_phase.protected_intervals entries must be (contig, start, end) 3-tuples"
                )
            contig_name, start, end = item
            if (
                not isinstance(contig_name, str)
                or not _is_finite_real(start)
                or not _is_finite_real(end)
                or int(start) != start
                or int(end) != end
                or int(start) > int(end)
            ):
                raise SettingsError(
                    "family_phase.protected_intervals entries must have string contig and integer start <= end"
                )

    def protected_for(self, contig):
        """Closed bp intervals of ``contig`` where meiosis chains reset (reference-order breakpoints)."""
        return [(int(start), int(end)) for name, start, end in self.protected_intervals if name == contig]


# Fixed probability floors and log-weight guards for transitions and release (FP02, FP14, FP15, FP21).
LABEL_SWITCH_MINIMUM = 1e-15
MEIOSIS_SWITCH_MINIMUM = 1e-12
# Lower bound of the not-a-copy process's transition scale z = 1 - exp(-(lambda + mu) d) across an edge, so that
# a zero map distance keeps finite log weights; entry and exit share it, so their ratio stays the stationary one.
NOT_COPY_TRANSITION_MINIMUM = 1e-12
MEIOSIS_RESET_TOLERANCE = 1e-12
# M-B13 (4.45, FP10 linked-meiosis SV breakpoint detector, science/phase/junctions.py; lab445 W0-P5 Part B):
# exact Binomial upper-tail log-p cutoff (p <= 1e-5) rejecting independent crossovers of the linked meioses at one bin
# edge (multiple testing across bins x label pairs; p <= 1e-6 missed one of the five d3p_f0 breakpoints).
JUNCTION_LINKED_LOG_P = -5.0 * math.log(10.0)
# Minimum synchronous linked meiosis switches (V: 0 <-> 1) on a single label pair {a, b} at one non-protected edge
# (meioses; 2 added false joins on every realistic arm).
JUNCTION_LINKED_MIN_MEIOSES = 3
# Minimum distinct switching samples per label at one non-protected edge to flag a co-broken label pair {a, b} (samples).
JUNCTION_COBROKEN_MIN_SAMPLES = 4
FLIP_NEGLIGIBLE = 1e-15
FLIP_CEILING = 0.5
LOGIT_LIMIT = 700.0
POSTERIOR_LOG_FLOOR = -700.0
IMPOSSIBLE_LOG_WEIGHT = -1e300
# FP14/FP22: fixed chunks preserve carrier accumulation and complete-bin medians.
EVIDENCE_CHUNK = 4096
SITE_WINDOW = 4096
# FP20: independent bin batches for the two noncopy scans. Bound each worker's scratch to 512 bins per track.
ORIGIN_BIN_BATCH = 512
# Whole-bin site windows of the per-sample release loops: a workspace size (windows are whole bins, so every site
# posterior, call and bin orientation is the same at any size). It is large because each window costs one Python step
# per sample: with 4096-site windows most of 112 release threads waited for the interpreter (chr3, 0.5x).
RELEASE_WINDOW = 1 << 16
# Forward steps of an anchored gauge release are taken in pieces of about this many transition terms (bins x block
# states x predecessor states), and the continuation test is applied after each piece: a workspace size (the released
# values do not depend on it). One piece is one Python step of the sample's thread, so it is kept large enough that
# release threads do not queue for the interpreter, and small enough that a phase set that ends early wastes little.
RELEASE_ADVANCE_TERMS = 1 << 22
EMPTY_COMPONENT_BIN_SITES = 100
# Post-solve topological parent-uncertainty propagation and site-level switch-zone refinement (docs/methods/family_phase.md).
# Total-variation threshold between adjacent bin posteriors that triggers a site-level switch zone (probability).
SWITCH_ZONE_TV_THRESHOLD = 0.05
# Bins padded on each side of a detected switch edge to bound the site-level HMM window (bins), expanded
# symmetrically until both SWITCH_ZONE_PAD_MORGANS and SWITCH_ZONE_PAD_MIN_SITES are met (capped at
# SWITCH_ZONE_PAD_MAX_SITES on Delta M = 0 coldspots).
SWITCH_ZONE_PAD_BINS = 1
SWITCH_ZONE_PAD_MORGANS = 0.0005
SWITCH_ZONE_PAD_MIN_SITES = 25
SWITCH_ZONE_PAD_MAX_SITES = 256
# Truncation radius of the exponential read-sharing kernel exp(-d / carry_bp); exp(-14) < 1e-6 (carry lengths).
SWITCH_ZONE_READ_CUTOFF_MULTIPLIER = 14.0
# Minimum exclusion margin from any unordered MAP switch edge in either solve for interior calibration cells:
# at least INTERIOR_SWITCH_DISTANCE bins, expanded symmetrically until both INTERIOR_MARGIN_MORGANS (0.20 cM) and
# INTERIOR_MARGIN_MIN_SITES (50 sites) are covered, capped at INTERIOR_MARGIN_MAX_SITES (512 sites) on coldspots.
INTERIOR_SWITCH_DISTANCE = 2
INTERIOR_MARGIN_MORGANS = 0.002
INTERIOR_MARGIN_MIN_SITES = 50
INTERIOR_MARGIN_MAX_SITES = 512
# Deterministic striding cap for per-contig interior departure calibration on painting's reference cells (cells).
CAL_REF_MAX_CELLS = 1_000_000
# Minimum interior calibration cells required before replacing painting's saved outlier rate (cells).
CAL_REF_MIN_CELLS = 64
# Lower bound of the 1-D concave interior departure solver, matching painting's observation_fit domain (probability).
CAL_REF_RATE_FLOOR = 1e-12
# Upper bound of the 1-D concave interior departure solver, matching painting's observation_fit domain (probability).
CAL_REF_RATE_LIMIT = 0.5


__all__ = ["PhaseParameters", "PRIOR_BOUNDS"]
