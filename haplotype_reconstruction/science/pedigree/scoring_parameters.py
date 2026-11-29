"""Pedigree preparation, transmission scoring and candidate panel parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...core.errors import SettingsError


@dataclass(frozen=True)
class PreparationParameters:
    """Marker subsampling of the prepared painting components."""

    # At most this many evenly spaced selected markers per painting bin enter the transmission model.
    markers_per_bin: int = field(
        default=10,
        metadata={
            "provenance": "PS01; select at most 10 evenly spaced markers per painting bin for transmission scoring.",
        },
    )


@dataclass(frozen=True)
class ScoringParameters:
    """Projected transmission model and forward scoring of M0/M1/M2 configurations. Child emissions read the
    children's mixed likelihoods (the painting's outlier rate against the cohort law; science.shared.observation):
    no allele-misread probability of their own (4.21, A8)."""

    # A candidate-parent bridge mixes in the uniform selector kernel with weight
    # switch probability x (1 - min(1, n / N)), n = the smaller informative selected-marker count of
    # the two adjacent parent bins, N = this value; 0 keeps the painter-interpolated chain.
    source_gap_support_sites: int = field(
        default=1,
        metadata={
            "provenance": (
                "PS04; 1 informative selected marker supplies full adjacent-bin support; less support mixes a "
                "uniform selector excursion."
            ),
        },
    )
    # Maximum-entropy bridge: post-check tolerance and independent bisection budget.
    bridge_postcheck_tolerance: float = field(
        default=2e-13,
        metadata={
            "provenance": (
                "PS04; dimensionless base tolerance 2e-13 for bridge probability and marginal residual checks."
            ),
        },
    )
    bridge_max_iterations: int = field(
        default=128,
        metadata={
            "provenance": "PS04; at most 128 bisection iterations for the maximum-entropy bridge root.",
        },
    )
    # Null source of an unobserved parent's slot: it starts from, and redraws from, the founder-state frequencies
    # transmitted by the other samples with an informative painting site (leave the child out), with a uniform
    # pseudo-count of this many samples (keeps a state no other sample carries possible).
    null_prior_samples: float = field(
        default=1.0,
        metadata={
            "provenance": (
                "PS04; 1 uniform pseudo-sample keeps every founder state possible in the leave-child-out null "
                "source."
            ),
        },
    )
    # The screen's retention level t (4.25, item 6). Candidate x keeps its raw M1 for child c when its
    # leave-one-contig-out evidence against the child's null donor (the leave-child-out source above),
    # sum_j l_j - min(0, min_j l_j) with l_j = M1_j(c | x) - M0_j(c), is at least -t; every other eligible identity
    # takes the floor profile, whose genome sum is M0(c) - t (selective_m1.search_batch). Leaving the most adverse
    # contig out keeps a candidate that one region excludes (a sib's IBD0 contig): the decision's bootstrap and
    # leave-one-unit-out fits down-weight that region, and in the paired replays of the item 6 design the plain genome
    # level (L >= -60 or -150) released false Tier B edges on the parent-free f3 design. The score is empirical:
    # Markov's e^-t bound for a true parent would need calibrated joint laws. The selected level of 60 nats
    # preserves the 4.24 Tier A and Tier B edges in the paired replays. At 150 nats, a true Tier B identity on
    # cs_tl becomes unresolved despite remaining in the screen. At 60, one unreleased foreign-read stress dyad
    # falls below the retention level. An excluded identity's raw full-data likelihood ratio against M0 is below
    # e^-t, so their total is at most (N - 1) e^-t (docs ps12).
    null_anchored_retention_nats: float = field(
        default=60.0,
        metadata={
            "units": "nats",
            "provenance": (
                "PS12. The 60-nat leave-one-contig-out level preserved the released 4.24 edges. "
                "The 150-nat replay lost one true Tier B release on cs_tl (4.25 item 6 decision replays)."
            ),
        },
    )

    def __post_init__(self) -> None:
        if not math.isfinite(self.null_anchored_retention_nats) or self.null_anchored_retention_nats <= 0:
            raise SettingsError("pedigree scoring null_anchored_retention_nats must be finite and positive")


@dataclass(frozen=True)
class PanelParameters:
    """Genome-wide M2 panel of bounded retained-parent pairs."""

    # Every eligible pair (p, q) of a child's genome-retained M1 parents enters the M2 panel: there is no relevance
    # screen (DESIGN_417 S8, 14 Nov 2026). A screen's exclusion guarantee covers only the fits it screens, and both
    # screens measured (full data alone; full data plus leave-one-chromosome-out fits) dropped pairs that bootstrap
    # and leave-one-unit-out fits select, changing released calls at low material. At most this many pairs of a
    # child enter (an owner decision): above it, the pairs with the largest full-data bound on their joint M2
    # likelihood (pedigree.pair_bound: both parents' transmission chains against the child's genotypes, bin by bin,
    # summed over the genome). Pairs tied with the last kept one (an equal bound) all enter, and a pair whose bound is
    # not a number is always kept. A child with more pairs is flagged (CandidatePanel.capped_children, the search
    # diagnostics' m2_panel_capped): its M2 evidence then covers fewer pairs, a lower bound, so its calls rest on an
    # incomplete panel. The cap binds when a child retains more than 23 parents (24 give 276 pairs): at low depth and
    # in large sib-rich cohorts. It bounds the panel at cap x N rows, so M2 scoring stays linear in N per child.
    max_pairs_per_child: int = field(
        default=256,
        metadata={
            "provenance": (
                "PS07; nominal cap of 256 M2 pairs per child, every retained eligible pair below it (no relevance "
                "screen, DESIGN_417 S8, owner 14 Nov 2026), the largest full-data bounds above it; boundary ties "
                "and unknown bounds remain, and binding is flagged."
            ),
        },
    )
    # States with at least this transmitted-state mass keep their own group in the pair bound (a parent's other named
    # states are aggregated). Any value keeps the bound valid; it only sets its tightness and cost.
    pair_bound_high_mass: float = field(
        default=0.01,
        metadata={
            "provenance": (
                "PS07; probability-mass cutoff 0.01 for separate named-state groups; controls bound tightness "
                "and cost."
            ),
        },
    )
    # Chromosome weights sqrt(markers) / median are clipped to [1 / ratio, ratio].
    maximum_contig_weight_ratio: float = field(
        default=4.0,
        metadata={
            "provenance": (
                "PS07; dimensionless ratio 4 clips sqrt(marker count) relative to its median before normalizing "
                "weights."
            ),
        },
    )
    # Utility = rank_weight x tied rank evidence + (1 - rank_weight) x contaminated softmax.
    rank_weight: float = field(
        default=0.35,
        metadata={
            "provenance": (
                "PS07; probability weight 0.35 for tied-rank evidence in diagnostic utility; the remainder uses "
                "contaminated softmax."
            ),
        },
    )
    # Softmax mixed with the uniform distribution over eligible parents at this weight.
    chromosome_contamination: float = field(
        default=0.02,
        metadata={
            "provenance": (
                "PS07; probability weight 0.02 of the uniform eligible-parent distribution in chromosome "
                "diagnostic utility."
            ),
        },
    )
