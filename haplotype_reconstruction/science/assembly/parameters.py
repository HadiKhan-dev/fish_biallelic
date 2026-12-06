"""Name the scientific hierarchy, linker and join parameters with provenance.

Owns the hierarchy schedule and shared linker and join parameter records.
No settings files, environment flags or computational routing are read here.
Method: docs/methods/assembly.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from haplotype_reconstruction.core.ties import WIDE_CLASS_QUANTA as WIDE_CLASS_QUANTA

from ..shared.parameters import PATH_DIVISOR, TRACT_LENGTH_BP, TRACT_SHARE
from .count_rule.parameters import CountRuleParameters
from .refinement.parameters import RefinementParameters


@dataclass(frozen=True)
class LinkerParameters:
    """The distance-aware sum-product linker that fits dense haploid transitions between blocks.

    max_sites: linking proxies keep at most this many sites per input component (a stride over
        its usable sites); emissions marginalise unknown alleles at partial sites.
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
            "provenance": "Stationary error-tract copying fraction 0.01 in the within-block model.",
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


@dataclass(frozen=True)
class JoinParameters:
    """The endpoint beam and the certified panel search of one joined batch.

    paths_per_endpoint: beam quota of candidate chromosome paths per endpoint haplotype (16); the
        pool-saturation ladder doubles it up to quota 256, and up to 1024 once a move was
        accepted at the 256 rung.
    full_scores_per_kind: exact scores per proposal kind per tier-1 sweep.
    max_bins: the join's binned emissions have at most this many bins per batch.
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
    max_bins: int = field(
        default=2000,
        metadata={
            "role": "state", "axes": (), "dtype": "int64", "stored": True,
            "units": "bins/batch",
            "provenance": "Target at most 2000 emission bins per batch when choosing the bin width.",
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
    cost_scale: scale of the per-founder cost c = cost_scale x (mean sites per block / 200) x S x B
        (count_rule.criterion.founder_cost) of the join and founder refinement.
    read_classes: read-state classes per sample of the final assembly's tail exchange (science.assembly.
        tail_exchange; 3, the default, 5, 7, 9 = 2 minor + 3 as in the painting; 1 = assembly reads no read state).
        The move prices every exchange of two founder rows' tails by the cohort's read-state likelihood at the
        painting's path strength (PaintingParameters.path_divisor) and read-state settings. With more than one
        class every role's scoring view also takes the read-sharing correction (science.assembly.evidence), always
        from the three-class chain, and the join and the refinement surrogate charge the copying cost alone
        (path_strength). With 1 the tail exchange is off, the scoring view is the centred view itself and both keep
        the shared path divisor.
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
    cost_scale: float = field(
        default=0.5,
        metadata={
            "units": "dimensionless",
            ("provenance"): (
                "Multiplier 0.5 in founder cost: scale times mean sites/200 times informative samples times blocks."
            ),
        },
    )
    read_classes: int = field(
        default=3,
        metadata={
            "units": "classes",
            "provenance": (
                "Three classes (reads of homologue 1 only, of both, of homologue 2 only) commit the chimeric-join "
                "repairs of the long-read truth designs; more classes cost as their square; 1 switches the move "
                "off. On by default since release 4.29: with the copying process's own switch costs the "
                "site-independent objective accepts some joins that most of the cohort contradicts (a junction "
                "carried by 11 homologues against 24), and this move, which carries a sample's reads across "
                "sites, undoes them on the known-truth designs. Its acceptance rule is an empirical hurdle, and "
                "from the true panel of one simulated chromosome it committed a wrong exchange across a "
                "high-recombination chromosome end (release 4.28)."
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
            "provenance": "Default effective-carrier and sequence-shadow founder-count settings.",
        },
    )
    refinement: RefinementParameters = field(
        default_factory=RefinementParameters,
        metadata={
            "units": "parameter record",
            "provenance": "Default founder-refinement settings used between hierarchy levels.",
        },
    )


# The path strength of assembly's binned objectives where their evidence carries the read-sharing correction
# (release 4.35): the multiplier of the copying process's cost of a change in the join's penalty (join/emissions.py
# base_switch_penalty) and in the refinement proposal surrogate's (refinement/component_workspace.py). Until 4.34
# both read the shared PATH_DIVISOR (4), which stands for the dependence of summed site evidence on shared reads.
# The scoring view now removes the repeated heterozygote penalty that reads spanning sites cause
# (science/assembly/evidence.py), and on known truth the best path on the true panel is then nearest the true path
# at the copying model's own cost (lab435, agents/d2_objective: wrong founder pair on long reads 5.2 % at 4 c
# without the correction, 0.59 % at c with it; the clean short-read control is worse at 4 c than at c with it).
# Where the view is not corrected both keep PATH_DIVISOR (path_strength below). Discovery, local selection, the
# observation pilot and the painting keep PATH_DIVISOR. The refinement's exact objective F never read either
# constant (its cost is c per homologue).
ASSEMBLY_PATH_DIVISOR = 1.0


def path_strength(corrected: bool) -> float:
    """The multiplier of the copying process's cost of a change in assembly's binned objectives (the join's penalty
    and the refinement proposal surrogate's), decided here for both: ASSEMBLY_PATH_DIVISOR where the evidence they
    read carries the read-sharing correction (``corrected``: AssemblyEvidence.corrected, the role's scoring view has
    corrected cells), the shared PATH_DIVISOR where it does not ([assembly] read_classes = 1, or a contig all of
    whose samples bypass the read state). The cost alone on uncorrected evidence failed on known truth
    (science/shared/parameters.py PATH_DIVISOR), so the strength follows the view, never the setting alone."""
    return ASSEMBLY_PATH_DIVISOR if corrected else PATH_DIVISOR

# Join search settings (docs/methods/assembly.md#aj12 through #aj29).
# Batch-length factor of the join's switch penalty (docs/methods/assembly.md#aj02): 1 while the batch's output (mean
# block length x blocks) has at most LENGTH_FLAT_SITES sites, else sqrt(output sites / LENGTH_REFERENCE_SITES). It is
# not part of the copying model: it limits the influence of evidence accumulated over a long batch on the choice of
# links. An inherited empirical threshold (before 4.29 it multiplied a flat 20 nats), with the step from 1 to 1.58
# at LENGTH_FLAT_SITES; without it founder allele errors of a design with 16 founder haplotypes at 2x rose by 36 %
# against release 4.28, with it by 4 % (lab429). What it stands for has not been measured; its principled form
# belongs with the dependence of summed site evidence (model audit, section B).
LENGTH_FLAT_SITES = 5000
LENGTH_REFERENCE_SITES = 2000
# The exploratory painting runs at this fraction of the join's base switch penalty (before the batch-length factor)
# to reveal coordinated switches; it generates proposals only, whose acceptance uses the ordinary join penalty.
EXPLORATORY_PENALTY_FRACTION = 0.5
POOL_QUOTA_DOUBLINGS = 4
POOL_EXTENDED_DOUBLINGS = 6
SWEEP_BACKSTOP_BASE = 100
SWEEP_BACKSTOP_PER_ROW = 20
BINS_PER_BLOCK = 20
MIN_SITES_PER_BIN = 10
MAX_SITES_PER_BIN = 100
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

# Linker probability floors and log-range bounds (docs/methods/assembly.md#aj07).
LINKER_THETA_CAP = 0.5
LINKER_THETA_FLOOR = 1e-15
LINKER_MIN_SCALED_MASS = 1e-250
LINKER_MAX_LOG_RANGE = 500.0
# Cost/route only: existing execution lanes and block-product routing.
LINKER_LANE_WIDTH = 32
LINKER_MIN_ROUND_CELLS = 50000
LINKER_MAX_PRODUCT_LOG_RANGE = 500.0
LINKER_PROPAGATION_PRODUCT_FOUNDERS = 16
LINKER_EDGE_PRODUCT_FOUNDERS = 32
