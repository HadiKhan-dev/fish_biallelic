"""Name the scientific hierarchy, linker and join parameters with provenance.

Owns the hierarchy schedule and shared linker and join parameter records.
No settings files, environment flags or computational routing are read here.
Method: docs/methods/assembly.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from haplotype_reconstruction.core.errors import SettingsError
from haplotype_reconstruction.core.ties import WIDE_CLASS_QUANTA as WIDE_CLASS_QUANTA

from ..shared.parameters import PATH_DIVISOR, RELEASE_LOG_ODDS, TRACT_LENGTH_BP, TRACT_SHARE
from .count_rule.parameters import CountRuleParameters
from .refinement.parameters import RefinementParameters


@dataclass(frozen=True)
class LinkerParameters:
    """The distance-aware sum-product linker that fits dense haploid transitions between blocks.

    max_sites: linking proxies keep at most this many usable sites per input component (endpoint
        anchors plus Morgan-stratified interior proxies); emissions marginalise unknown alleles at
        partial sites.
    endpoint_anchors: usable sites anchored at each component boundary before allocating the
        remaining proxy budget across interior Morgan strata.
    coldspot_cap: maximum interior proxy sites kept on any zero-recombination (Delta M = 0)
        plateau so dense coldspots cannot crowd out recombining arms.
    max_iterations: maximum updates per gap fit (convergence may stop earlier).
    Genotype emissions: the centred view (the run's outlier rate against the cohort law; science.shared.emissions).
    error_fraction, error_tract_bp: the within-block error-tract model of the micro HMM (a
        fraction of copying in error tracts of this mean length).
    min_log_probability, pseudo_count, uniform_mix: M-step regularisation (log floor of a
        transition before renormalising, pseudocount added to every edge count, robust uniform
        mixture of each fitted row).
    min_change: stop when max(abs(M(T) - T)) is at most this value at the returned transitions,
        where M is the undamped regularised forward M-step. A capped fit may remain unconverged.
    learning_rate_decay, minimum_learning_rate: damping of the M-step towards the previous
        transitions, rate = max(decay^iteration, minimum). The default decay of 1 takes full
        M-steps; smaller values retain damped iteration for numerical comparisons.
    """

    max_sites: int = field(
        default=2000,
        metadata={
            "role": "state", "axes": (), "dtype": "int64", "stored": True,
            "units": "sites/component",
            "provenance": "At most 2000 usable proxy sites per component, bounding each gap fit scan.",
        },
    )
    endpoint_anchors: int = field(
        default=200,
        metadata={
            "role": "state", "axes": (), "dtype": "int64", "stored": True,
            "units": "sites/endpoint",
            "provenance": (
                "Anchor up to 200 usable proxy sites at each component boundary before Morgan-stratified "
                "interior allocation (Wave 0B H7: protects boundary linkage across 20 Mb zero-recombination "
                "coldspots while matching 4.39.0 top-1 accuracy 100.00% across L1-L4)."
            ),
        },
    )
    coldspot_cap: int = field(
        default=64,
        metadata={
            "role": "state", "axes": (), "dtype": "int64", "stored": True,
            "units": "sites/plateau",
            "provenance": (
                "Cap interior proxy sites per zero-recombination (Delta M = 0) plateau at 64 so dense "
                "coldspots cannot crowd out recombining arms (Wave 0B H7)."
            ),
        },
    )
    max_iterations: int = field(
        default=50,
        metadata={
            "role": "state", "axes": (), "dtype": "int64", "stored": True,
            "units": "updates/gap fit",
            "provenance": "At most 50 EM updates per gap fit; convergence may stop earlier.",
        },
    )
    error_fraction: float = field(
        default=TRACT_SHARE,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "probability",
            "provenance": "Stationary error-tract copying fraction TRACT_SHARE (0.001) in the within-block model.",
        },
    )
    error_tract_bp: float = field(
        default=TRACT_LENGTH_BP,
        metadata={
            'role': 'state',
            'axes': (),
            'dtype': 'float64',
            'stored': True,
            'units': 'bp',
            'provenance': 'Mean error-tract length 20000 bp in the within-block quality process.',
        },
    )
    min_log_probability: float = field(
        default=-10.0,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "nats",
            "provenance": "Transition log floor -10 before row renormalisation, retaining support for every edge.",
        },
    )
    pseudo_count: float = field(
        default=0.1,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "expected edge counts",
            "provenance": "Add 0.1 to each edge count before normalising the transition row.",
        },
    )
    uniform_mix: float = field(
        default=0.01,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "probability",
            "provenance": "Mix each fitted transition row with uniform weight 0.01 to retain robust support.",
        },
    )
    min_change: float = field(
        default=0.001,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "absolute probability",
            "provenance": "Stop when the maximum undamped M-step residual is at most 0.001.",
        },
    )
    learning_rate_decay: float = field(
        default=1.0,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "dimensionless",
            "provenance": "Per-update damping decay 1 takes full M-steps at the default.",
        },
    )
    minimum_learning_rate: float = field(
        default=0.1,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "dimensionless",
            "provenance": "Lower bound 0.1 on the M-step damping rate when decay is configured.",
        },
    )

    def __post_init__(self) -> None:
        if self.max_sites < 1:
            raise SettingsError("max_sites must be >= 1")
        if self.endpoint_anchors < 0:
            raise SettingsError("endpoint_anchors must be >= 0")
        if self.coldspot_cap < 0:
            raise SettingsError("coldspot_cap must be >= 0")
        if self.max_iterations < 1:
            raise SettingsError("max_iterations must be >= 1")
        if not math.isfinite(self.error_fraction) or not (0.0 <= self.error_fraction < 1.0):
            raise SettingsError("error_fraction must be finite and in [0, 1)")
        if not math.isfinite(self.error_tract_bp) or self.error_tract_bp <= 0.0:
            raise SettingsError("error_tract_bp must be finite and positive")
        if not math.isfinite(self.min_log_probability) or self.min_log_probability > 0.0:
            raise SettingsError("min_log_probability must be finite and <= 0")
        if not math.isfinite(self.pseudo_count) or self.pseudo_count < 0.0:
            raise SettingsError("pseudo_count must be finite and >= 0")
        if not math.isfinite(self.uniform_mix) or not (0.0 <= self.uniform_mix <= 1.0):
            raise SettingsError("uniform_mix must be finite and in [0, 1]")
        if not math.isfinite(self.min_change) or self.min_change < 0.0:
            raise SettingsError("min_change must be finite and >= 0")
        if not math.isfinite(self.learning_rate_decay) or not (0.0 < self.learning_rate_decay <= 1.0):
            raise SettingsError("learning_rate_decay must be finite and in (0, 1]")
        if not math.isfinite(self.minimum_learning_rate) or not (0.0 < self.minimum_learning_rate <= 1.0):
            raise SettingsError("minimum_learning_rate must be finite and in (0, 1]")


@dataclass(frozen=True)
class JoinParameters:
    """The endpoint beam and the certified panel search of one joined batch.

    paths_per_endpoint: beam quota of candidate chromosome paths per endpoint haplotype (16); the
        pool-saturation ladder doubles it up to quota 256, and up to 1024 once a move was
        accepted at the 256 rung.
    full_scores_per_kind: exact scores per proposal kind per tier-1 sweep.
    max_bin_morgans: maximum genetic width (Morgans) of each equal-Morgan emission bin inside an
        input component (empty bins omitted; 0 cM components collapse to 1 bin).
    min_bin_sites: minimum sites per equal-Morgan join bin when coalescing sparse bins symmetrically
        within an input component (no-op on dense WGS where bins already hold >= min_bin_sites).
    bin_merge_max_morgans: genetic-span guard (Morgans) when coalescing sparse join bins within an
        input component (0.50 cM).
    length_reference_morgans: reference batch genetic span (Morgans) of the continuous Morgan
        batch-length factor max(1, sqrt(min(span_morgans / length_reference_morgans,
        total_sites / length_reference_sites))).
    length_reference_sites: sparse-array site reference matching the legacy physical scale so
        sparse arrays with < length_reference_sites sites do not suffer Morgan penalty explosion
        while dense WGS and zero-recombination coldspots remain governed by length_reference_morgans.
    tensor_budget_mb: memory of one chunk of painting back pointers (MiB).
    """

    paths_per_endpoint: int = field(
        default=16,
        metadata={
            "role": "state", "axes": (), "dtype": "int64", "stored": True,
            "units": "paths/endpoint",
            "provenance": "Initial endpoint quota 16; saturation doubles it to test pool adequacy.",
        },
    )
    full_scores_per_kind: int = field(
        default=16,
        metadata={
            "role": "state", "axes": (), "dtype": "int64", "stored": True,
            "units": "proposals/kind/sweep",
            "provenance": "Exactly score the top 16 proposals per kind in a tier-one sweep.",
        },
    )
    max_bin_morgans: float = field(
        default=0.0005,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "Morgans/bin",
            "provenance": (
                "Target at most 0.05 cM (0.0005 M) per equal-Morgan emission bin inside each input "
                "component, omitting empty bins and dropping the legacy 2000-bin coarsening cap "
                "(Wave 0B H8: 100.00% identical to 0.025 cM across all 16 simulated contig-levels "
                "while 2-3x faster and 2.58 GB peak HWM at K = 30, S = 200, 1.5 M)."
            ),
        },
    )
    min_bin_sites: int = field(
        default=5,
        metadata={
            "role": "state", "axes": (), "dtype": "int64", "stored": True,
            "units": "sites/bin",
            "provenance": (
                "Minimum sites per equal-Morgan join bin when coalescing sparse bins symmetrically "
                "within an input component (guarded by bin_merge_max_morgans); prevents 1-SNP bin "
                "explosion on sparse 10-12 sites/cM arrays while remaining an exact no-op on dense WGS."
            ),
        },
    )
    bin_merge_max_morgans: float = field(
        default=0.005,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "Morgans",
            "provenance": (
                "Genetic-span ceiling 0.50 cM (0.005 M) guarding mirror-symmetric coalescing of "
                "sparse join bins with fewer than min_bin_sites sites within an input component."
            ),
        },
    )
    length_reference_morgans: float = field(
        default=0.015,
        metadata={
            "role": "state", "axes": (), "dtype": "float64", "stored": True,
            "units": "Morgans",
            "provenance": (
                "Reference span 1.5 cM (0.015 M) of the continuous Morgan batch-length factor "
                "max(1, sqrt(min(L_M / 0.015, total_sites / length_reference_sites))), replacing "
                "the discontinuous site-counted 5000-site cliff (Wave 0B H9: zero regressions across "
                "22 contig-levels and -34.6% L3 errors on 2x depth)."
            ),
        },
    )
    length_reference_sites: int = field(
        default=2000,
        metadata={
            "role": "state", "axes": (), "dtype": "int64", "stored": True,
            "units": "sites",
            "provenance": (
                "Sparse-array site reference (2000 sites) matching the legacy 4.39 physical scale so "
                "sparse 10-12 sites/cM arrays with < 2000 sites do not suffer 9-10x Morgan penalty "
                "explosion while dense WGS and 20 Mb zero-recombination coldspots remain governed "
                "purely by length_reference_morgans = 0.015."
            ),
        },
    )
    tensor_budget_mb: int = field(
        default=256,
        metadata={
            'role': 'diagnostic',
            'axes': (),
            'dtype': 'int64',
            'stored': True,
            'units': 'MiB',
            'provenance': 'Painting back-pointer chunks have a 256 MiB memory allowance.',
        },
    )

    def __post_init__(self) -> None:
        if self.paths_per_endpoint < 1:
            raise SettingsError("paths_per_endpoint must be >= 1")
        if self.full_scores_per_kind < 1:
            raise SettingsError("full_scores_per_kind must be >= 1")
        if not math.isfinite(self.max_bin_morgans) or self.max_bin_morgans <= 0.0:
            raise SettingsError("max_bin_morgans must be finite and positive")
        if self.min_bin_sites < 1:
            raise SettingsError("min_bin_sites must be >= 1")
        if not math.isfinite(self.bin_merge_max_morgans) or self.bin_merge_max_morgans <= 0.0:
            raise SettingsError("bin_merge_max_morgans must be finite and positive")
        if not math.isfinite(self.length_reference_morgans) or self.length_reference_morgans <= 0.0:
            raise SettingsError("length_reference_morgans must be finite and positive")
        if self.length_reference_sites < 1:
            raise SettingsError("length_reference_sites must be >= 1")
        if self.tensor_budget_mb < 1:
            raise SettingsError("tensor_budget_mb must be >= 1")


@dataclass(frozen=True)
class AssemblyParameters:
    """Assembly of local panels into chromosome-scale founder components.

    batch_size: maximum adjacent input components per joined batch at every level.
    minimum_levels: reducing hierarchy levels required before the loop may stop because
        only phase breaks separate the remaining components. The loop also stops whenever
        a level cannot reduce the component count.
    min_boundary_informative_samples: a boundary between adjacent components becomes a phase
        break (never joined) when fewer samples are informative on both sides.
    recombination_tolerance: the linker and beam's maximum transition gap at levels >= 2 skips components while
        the expected number of ancestry changes of a homologue across them (the copying rate x their mean span in
        Morgans) stays within this value: max(1, 1 + floor(recombination_tolerance / (COPYING_RATE x mean
        component span in Morgans))). Level 1 uses every gap. A proposal limit.
    read_classes: read-state classes per sample for assembly's read-sharing correction (3, the default, 5, 7, 9 =
        2 minor + 3 as in the painting; 1 = assembly reads no read state). With more than one class every role's
        scoring view takes the bidirectional read-sharing correction (science.assembly.evidence) from the
        three-class chain, and the join and the refinement surrogate charge the copying cost alone (path_strength).
        With 1 the scoring view is the centred view itself and both keep the shared path divisor.
    """

    batch_size: int = field(
        default=10,
        metadata={
            "units": "components/batch",
            "provenance": "Join at most 10 adjacent components in each symmetric hierarchy batch.",
        },
    )
    minimum_levels: int = field(
        default=4,
        metadata={
            "units": "levels",
            "provenance": "Run at least 4 reducing levels before the all-phase-breaks stopping condition applies.",
        },
    )
    min_boundary_informative_samples: int = field(
        default=4,
        metadata={
            "units": "samples",
            "provenance": "A boundary with fewer than 4 informative samples on both sides is a phase break.",
        },
    )
    recombination_tolerance: float = field(
        default=0.5,
        metadata={
            'units': 'expected ancestry changes per homologue',
            'provenance': (
                'Transitions at levels >= 2 skip components holding at most half an expected ancestry change '
                '(copying rate x Morgans). A search limit; with the copying rate at 2 in place of the former fixed '
                'scale of 3, founder allele errors of four known-truth designs moved by +0.18 % in single paired '
                'runs (lab429, release 4.29).'
            ),
        },
    )
    read_classes: int = field(
        default=3,
        metadata={
            "units": "classes",
            "provenance": (
                "Three classes (reads of homologue 1 only, of both, of homologue 2 only) drive assembly's "
                "bidirectional read-sharing correction on the scoring view (science.assembly.evidence); 1 "
                "switches read-sharing off and keeps the shared path divisor. Retained at 3 (1, 3, 5, 7, 9 "
                "accepted for compatibility) after retiring the post-refinement tail exchange (v4.45.0)."
            ),
        },
    )
    linker: LinkerParameters = field(
        default_factory=LinkerParameters,
        metadata={
            "units": "parameter record",
            "provenance": "Default transition-model and EM settings for the linking proxies.",
        },
    )
    join: JoinParameters = field(
        default_factory=JoinParameters,
        metadata={
            "units": "parameter record",
            "provenance": "Default endpoint-beam and certified panel-search settings.",
        },
    )
    count_rule: CountRuleParameters = field(
        default_factory=CountRuleParameters,
        metadata={
            "units": "parameter record",
            "provenance": "Default path-code and sequence-shadow founder-count settings.",
        },
    )
    refinement: RefinementParameters = field(
        default_factory=RefinementParameters,
        metadata={
            "units": "parameter record",
            "provenance": "Default founder-refinement settings used between hierarchy levels.",
        },
    )

    def __post_init__(self) -> None:
        if self.batch_size < 3:
            raise SettingsError("batch_size must be >= 3")
        if self.minimum_levels < 1:
            raise SettingsError("minimum_levels must be >= 1")
        if self.min_boundary_informative_samples < 0:
            raise SettingsError("min_boundary_informative_samples must be >= 0")
        if not math.isfinite(self.recombination_tolerance) or self.recombination_tolerance < 0.0:
            raise SettingsError("recombination_tolerance must be finite and >= 0")
        if self.read_classes not in (1, 3, 5, 7, 9):
            raise SettingsError("read_classes must be one of (1, 3, 5, 7, 9)")


# The path strength of assembly's binned objectives where their evidence carries the read-sharing correction
# (release 4.35): the multiplier of the copying process's cost of a change in the join's per-edge penalties
# (join/emissions.py base_switch_penalties) and in the refinement proposal surrogate's
# (refinement/component_workspace.py). Until 4.34 both read the shared PATH_DIVISOR (4), which stands for the
# dependence of summed site evidence on shared reads.
# The scoring view now removes the repeated heterozygote penalty that reads spanning sites cause
# (science/assembly/evidence.py), and on known truth the best path on the true panel is then nearest the true path
# at the copying model's own cost (lab435, agents/d2_objective: wrong founder pair on long reads 5.2 % at 4 c
# without the correction, 0.59 % at c with it; the clean short-read control is worse at 4 c than at c with it).
# Where the view is not corrected both keep PATH_DIVISOR (path_strength below). Discovery, local selection, the
# observation pilot and the painting keep PATH_DIVISOR. The refinement's exact objective F never read either
# constant (its cost is c per homologue).
ASSEMBLY_PATH_DIVISOR = 1.0


def path_strength(corrected: bool) -> float:
    """The multiplier of the copying process's cost of a change in assembly's binned objectives (the join's penalties
    and the refinement proposal surrogate's), decided here for both: ASSEMBLY_PATH_DIVISOR where the evidence they
    read carries the read-sharing correction (``corrected``: AssemblyEvidence.corrected, the role's scoring view has
    corrected cells), the shared PATH_DIVISOR where it does not ([assembly] read_classes = 1, or a contig all of
    whose samples bypass the read state). The cost alone on uncorrected evidence failed on known truth
    (science/shared/parameters.py PATH_DIVISOR), so the strength follows the view, never the setting alone."""
    return ASSEMBLY_PATH_DIVISOR if corrected else PATH_DIVISOR

# Join search settings (docs/methods/assembly.md#aj12 through #aj29).
# The exploratory painting runs at this fraction of the join's per-edge base switch penalties (before the
# continuous Morgan batch-length factor) to reveal coordinated switches; it generates proposals only, whose
# acceptance uses the ordinary join penalties.
EXPLORATORY_PENALTY_FRACTION = 0.5
POOL_QUOTA_DOUBLINGS = 4
POOL_EXTENDED_DOUBLINGS = 6
SWEEP_BACKSTOP_BASE = 100
SWEEP_BACKSTOP_PER_ROW = 20
MAX_BRANCHES = 4
IMPROVEMENT_ABSOLUTE = 1e-8
IMPROVEMENT_RELATIVE = 1e-9
SPARSE_RELATIVE = 1e-9
SPARSE_ABSOLUTE = 1e-6
NOVELTY_TOLERANCE = 1e-9
NOVELTY_FLOOR = 2.0**-19
SWAP_PASSES = 20
SEGMENT_MAXIMUM = 3
SEGMENT_MINIMUM_SPAN = 2
SEGMENT_WINDOW = 8
# Complete joint input continuations (docs/methods/assembly.md#u13), separate from endpoint beam quotas.
BRANCH_LIMIT = 16

# Single-copy haplotype-sequence copying mismatch rate (probability per site) of the founder gate's
# sequence mosaic z_seq (science/assembly/count_rule/founder_gate.py): calibrated to 0.12
# (mismatch penalty ln(0.88 / 0.12) = 1.9924 nats, unknown penalty ln(2 * 0.88) = 0.5653 nats) so
# K = 30 sparse interior-cluster founders never overfit via birthday-paradox partial matching
# (0/20 false rejections vs 16/20 at 0.05) while exact >= 10-site interior recombinants and >= 4-site
# short tail recombinants (e.g. core chr6 blk 27, 13 sites -> 25.9 >> 7.24 nats) are rejected cleanly.
SEQUENCE_MISMATCH_RATE = 0.12

# Linker probability floors, log-range bounds, and proxy stratification resolution (docs/methods/assembly.md#aj05, #aj07).
LINKER_MIN_SCALED_MASS = 1e-250
LINKER_MAX_LOG_RANGE = 500.0
# Target equal-Morgan stratum width (0.025 cM) for interior linking-proxy stratification (Wave 0B H7).
LINKER_TARGET_SPACING_MORGANS = 0.00025
# Cost/route only: existing execution lanes and block-product routing.
LINKER_LANE_WIDTH = 32
LINKER_MIN_ROUND_CELLS = 50000
LINKER_MAX_PRODUCT_LOG_RANGE = 500.0
LINKER_PROPAGATION_PRODUCT_FOUNDERS = 16
LINKER_EDGE_PRODUCT_FOUNDERS = 12

# --- Diplotype and site exchange settings (science.assembly.exchange) -------------------------------------------

# Maximum genetic spacing (0.025 cM = 0.00025 M) between consecutive cuts on the symmetric coarse site-exchange grid.
SITE_EXCHANGE_MAX_COARSE_MORGANS = 0.00025
# Maximum objective-site count between consecutive cuts on the symmetric coarse site-exchange grid.
SITE_EXCHANGE_MAX_COARSE_SITES = 25
# Relative tolerance on the coarse-grid Morgan cap preventing floating-point step-sum drift from splitting a boundary.
SITE_EXCHANGE_COARSE_SNAP_REL = 1e-10
# Per-sample site-exchange trial gain buffer budget (bytes) awaiting reduction across samples.
SITE_EXCHANGE_GAIN_BATCH_BYTES = 256 << 20
# Memory ceiling (bytes) per site-exchange pricing chunk for workers' backward messages and refinement request arrays.
SITE_EXCHANGE_PRICE_CHUNK_BYTES = 1 << 30
# Maximum refined site-exchange cuts shortlisted per round as a multiple of the founder count (2 * K).
SITE_EXCHANGE_SHORTLIST_PER_FOUNDER = 2
# Relative/absolute tie-detection tolerance in exchange maximum-path painting triggering mirror-symmetric tie breaking.
EXCHANGE_PAINT_TIE_TOL = 1e-11

# --- Cavity-zipper unmasking and single-carrier non-dropout gap refit (release 4.38) -----------------------------
# Shared by the final assembly's post-exchange gap refit (science.assembly.alleles.gap_refit) and local selection's
# context refit (science.selection.context_refit). All thresholds are strictly 0/1 REF/ALT symmetric.
# Log-likelihood-ratio hurdle (nats) for unmasking a founder block whose assembled alleles contradict its flanking
# cavity carriers relative to the panel-mean uncalled emission (code 2): equals RELEASE_LOG_ODDS = ln((1 - e) / e)
# (~6.907 nats, science.shared.parameters).
GAP_REFIT_UNMASK_LOG_ODDS = RELEASE_LOG_ODDS
# Minimum expected cavity carrier mass on at least one kept (non-unmasked) block for a founder row to qualify as an
# established multi-carrier founder eligible for cavity-zipper unmasking (excludes 1-sample foreign haplotypes that
# never carry >= 2 samples anywhere on the component while tolerating minor carrier uncertainty around 2 carriers).
GAP_REFIT_ESTABLISHED_CARRIERS = 1.8
# Maximum expected cavity carrier mass below which a duplicated block (multiplicity >= 2) of an established founder
# is unmasked as a zero-carrier placeholder even when delta_own is near zero.
GAP_REFIT_ZERO_CARRIER_MASS = 0.25
# Minimum one-sided (left and right flank) symmetrized excess carrier mass required on both sides of a duplicated
# block to rescue a trapped IBD twin after cavity-zipper convergence, alongside whole-block cavity excess >=
# GAP_REFIT_ESTABLISHED_CARRIERS and strictly positive whole-block delta_own and delta_mix.
GAP_REFIT_RESCUE_FLANK_EXCESS = 1.0
# Per-site noise floor (nats/site; e^2 ~= 7.4x odds) subtracted before summing whole-block cavity allele-flip
# opposition favouring 1 - h[r, f] over h[r, f] in the post-convergence rescue guard (v4.45.0 M-B06 Part A).
GAP_REFIT_RESCUE_SITE_FLIP_FLOOR = 2.0
# Carrier-mass fraction of whole-block cavity excess below which a hurt_base cell with zero site-flip opposition is
# treated as a garbage-collector selection artifact rather than a chimeric contradiction (v4.45.0 M-B06 Part A).
GAP_REFIT_RESCUE_HURT_MASS_RATIO = 0.20
# Maximum own Morgan span per cavity HMM sub-bin (0.50 cM = 0.005 M; release 4.40 H5): dense WGS blocks
# (<= 0.50 cM) keep 1 sub-bin identically (100% no-op), while wide sparse blocks (4-10 cM) subdivide symmetrically.
GAP_REFIT_CAVITY_MAX_BIN_MORGANS = 0.005
# Target genetic reach (5.0 cM = 0.05 M) and prepared-block bounds [10, 40] for cavity-zipper frontier expansion
# (release 4.40 H5); replaces the legacy fixed 20-block cap while keeping 0 cM coldspots bounded at 40 iterations.
GAP_REFIT_ZIPPER_REACH_MORGANS = 0.05
GAP_REFIT_ZIPPER_MIN_ITERATIONS = 10
GAP_REFIT_ZIPPER_MAX_ITERATIONS = 40
# Carrier-mass window [min, max] and dominant-carrier posterior weight floor certifying that an unmasked block is
# genuinely single-carrier dominated; 0-carrier and multi-carrier unmasked blocks stay safely uncalled (-1).
GAP_REFIT_SINGLE_CARRIER_MIN_MASS = 0.5
GAP_REFIT_SINGLE_CARRIER_MAX_MASS = 1.5
GAP_REFIT_SINGLE_CARRIER_TOP_WEIGHT = 0.70
# Site-posterior confidence floor for sites entering the dominant carrier's non-dropout log-likelihood ratio
# (HET_over_HOM + OPP_HOM vs the original assembled row, excluding HOM_over_HET deletion-shadow sites).
GAP_REFIT_NONDROP_POSTERIOR = 0.90
# Minimum non-dropout log-likelihood ratio (nats) required to release single-carrier calls on an unmasked block.
GAP_REFIT_NONDROP_MIN_LLR = 0.0
# Site-posterior threshold for releasing single-carrier calls on unmasked blocks passing the non-dropout gate
# (matches ContextRefitParameters.posterior_threshold).
GAP_REFIT_POSTERIOR_THRESHOLD = 0.99
# Relative posterior band for conservative MAP background-copy counts in the ordered-pair cavity HMM
# (matches selection.parameters.BACKGROUND_COUNT_BAND = 2^-15).
GAP_REFIT_BACKGROUND_COUNT_BAND = 2.0**-15


@dataclass(frozen=True)
class GapRefitParameters:
    """Cavity-zipper unmasking and HMM-anchored single-carrier non-dropout gap refit (release 4.38).

    Unmasks duplicated placeholder slots and contiguous wrong blocks inside established founders'
    single-carrier stretches using the ordered-pair cavity HMM (panel-mean uncalled emission, zero
    background magnet), wipes chimeric duplicates to uncalled (-1), and releases single-carrier
    site-posterior calls only where a single dominant carrier has strictly positive non-dropout
    evidence over the replaced assembly row.
    """

    unmask_log_odds: float = field(
        default=GAP_REFIT_UNMASK_LOG_ODDS,
        metadata={
            "units": "nats",
            "provenance": (
                "Unmask a candidate cell when its cavity-weighted emission relative to the panel-mean uncalled "
                "emission falls below -RELEASE_LOG_ODDS (-6.907 nats); matches the pipeline release error budget."
            ),
        },
    )
    established_carriers: float = field(
        default=GAP_REFIT_ESTABLISHED_CARRIERS,
        metadata={
            "units": "expected carriers",
            "provenance": (
                "Require expected carrier mass >= 1.8 on at least one kept block before unmasking any block of a "
                "founder row, excluding 1-sample foreign or contaminant haplotypes."
            ),
        },
    )
    zero_carrier_mass: float = field(
        default=GAP_REFIT_ZERO_CARRIER_MASS,
        metadata={
            "units": "expected carriers",
            "provenance": (
                "Unmask a duplicated block (multiplicity >= 2) of an established founder when its cavity carrier "
                "mass is below 0.25, wiping zero-carrier duplicate placeholders."
            ),
        },
    )
    rescue_flank_excess: float = field(
        default=GAP_REFIT_RESCUE_FLANK_EXCESS,
        metadata={
            "units": "expected carriers",
            "provenance": (
                "Minimum symmetrized excess carrier mass on each flank (left and right) required alongside "
                "whole-block cavity excess >= established_carriers and strictly positive whole-block delta_own "
                "and delta_mix to rescue a trapped IBD duplicate after cavity-zipper convergence (14-run saved "
                "benchmark + 54-case synthetic truth check: -36,575 missing alleles and +4,501 represented calls "
                "across 14 real runs including 2 -> 0 unmasked on suite_core chr4, while cutting synthetic "
                "false-unmasking FP from 112 to 14 with 0 added FN)."
            ),
        },
    )
    rescue_site_flip_floor: float = field(
        default=GAP_REFIT_RESCUE_SITE_FLIP_FLOOR,
        metadata={
            "units": "nats per site",
            "provenance": (
                "Per-site noise floor (2.0 nats, e^2 ~= 7.4x odds) subtracted from each site's cavity allele-flip "
                "log-odds before summing the whole-block site-flip opposition pos_flip_excess used by the "
                "post-convergence trapped-IBD rescue guard (v4.45.0 M-B06 Part A founder gate), so diffuse "
                "genotyping noise does not accumulate into an apparent contradiction on long blocks."
            ),
        },
    )
    rescue_hurt_mass_ratio: float = field(
        default=GAP_REFIT_RESCUE_HURT_MASS_RATIO,
        metadata={
            "units": "fraction of whole-block cavity excess carrier mass",
            "provenance": (
                "A hurt_base cell with pos_flip_excess <= 0 and base carrier mass below 0.20 * max(C_exc, 1e-6) "
                "is treated as a garbage-collector selection artifact rather than a chimeric contradiction and "
                "does not veto the rescue (v4.45.0 M-B06 Part A strict hurt guard)."
            ),
        },
    )
    cavity_max_bin_morgans: float = field(
        default=GAP_REFIT_CAVITY_MAX_BIN_MORGANS,
        metadata={
            "units": "Morgans",
            "provenance": (
                "Maximum own Morgan span per cavity HMM sub-bin (0.50 cM = 0.005 M; Wave 0A H5): dense WGS blocks "
                "stay at 1 sub-bin (exact 4,224 == 4,224 ctx_refit errors and 54 == 54 unmasked cells on rc2_famhsd "
                "chr2) while wide sparse blocks subdivide cleanly (suite_structure chr1 ctx_refit 5 -> 0 errors, chr2 "
                "gap_refit 383 -> 282 errors)."
            ),
        },
    )
    zipper_reach_morgans: float = field(
        default=GAP_REFIT_ZIPPER_REACH_MORGANS,
        metadata={
            "units": "Morgans",
            "provenance": (
                "Target genetic reach (5.0 cM = 0.05 M; Wave 0A H5) for cavity-zipper frontier expansion: sets the "
                "iteration budget to ceil(reach / median_block_morgans) clamped to [zipper_min_iterations, "
                "zipper_max_iterations]."
            ),
        },
    )
    zipper_min_iterations: int = field(
        default=GAP_REFIT_ZIPPER_MIN_ITERATIONS,
        metadata={
            "units": "iterations",
            "provenance": (
                "Lower clamp (10 iterations; Wave 0A H5) on the Morgan-scaled cavity-zipper iteration budget so "
                "sparse wide blocks still allow multi-block frontier unzipping."
            ),
        },
    )
    zipper_max_iterations: int = field(
        default=GAP_REFIT_ZIPPER_MAX_ITERATIONS,
        metadata={
            "units": "iterations",
            "provenance": (
                "Upper clamp (40 iterations; Wave 0A H5) on the Morgan-scaled cavity-zipper iteration budget and "
                "safe fallback on 0 cM coldspots (median_block_morgans <= 0)."
            ),
        },
    )
    max_iterations: int | None = field(
        default=None,
        metadata={
            "units": "iterations",
            "provenance": (
                "Optional explicit hard cap on frontier-expansion cavity passes (None uses the Morgan-scaled "
                "zipper reach clamped to [zipper_min_iterations, zipper_max_iterations]; an integer >= 0 overrides "
                "the budget directly; exact cycle breaking stops earlier)."
            ),
        },
    )
    single_carrier_min_mass: float = field(
        default=GAP_REFIT_SINGLE_CARRIER_MIN_MASS,
        metadata={
            "units": "expected carriers",
            "provenance": "Lower bound 0.5 on total cavity carrier mass for single-carrier allele release.",
        },
    )
    single_carrier_max_mass: float = field(
        default=GAP_REFIT_SINGLE_CARRIER_MAX_MASS,
        metadata={
            "units": "expected carriers",
            "provenance": "Upper bound 1.5 on total cavity carrier mass for single-carrier allele release.",
        },
    )
    single_carrier_top_weight: float = field(
        default=GAP_REFIT_SINGLE_CARRIER_TOP_WEIGHT,
        metadata={
            "units": "probability",
            "provenance": (
                "Require the top carrier's cavity weight to reach 0.70 so single-carrier calls come from one "
                "confidently anchored sample."
            ),
        },
    )
    nondrop_posterior: float = field(
        default=GAP_REFIT_NONDROP_POSTERIOR,
        metadata={
            "units": "probability",
            "provenance": (
                "Evaluate the non-dropout log-likelihood ratio on sites whose refitted allele posterior reaches 0.90 "
                "on either allele (strictly REF/ALT symmetric)."
            ),
        },
    )
    nondrop_min_llr: float = field(
        default=GAP_REFIT_NONDROP_MIN_LLR,
        metadata={
            "units": "nats",
            "provenance": (
                "Require strictly positive (> 0 nats) non-dropout log-likelihood ratio (HET_over_HOM + OPP_HOM) "
                "against the replaced assembly row to block deletion-shadow false calls."
            ),
        },
    )
    posterior_threshold: float = field(
        default=GAP_REFIT_POSTERIOR_THRESHOLD,
        metadata={
            "units": "probability",
            "provenance": "Release single-carrier refitted alleles when the site posterior reaches 0.99.",
        },
    )
    background_count_band: float = field(
        default=GAP_REFIT_BACKGROUND_COUNT_BAND,
        metadata={
            "units": "relative probability",
            "provenance": "Relative posterior band 2^-15 for conservative MAP background-copy counts.",
        },
    )

    def __post_init__(self) -> None:
        if not math.isfinite(self.rescue_flank_excess) or self.rescue_flank_excess <= 0.0:
            raise SettingsError("rescue_flank_excess must be finite and > 0")
