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
                "PS04; Perks Dirichlet prior (1/S per state, total weight w = 1.0 independent of K) keeps every "
                "founder state possible in the leave-child-out null source with K-invariant shrinkage 1/(N + 1) "
                "(2.44% at K = 30, N = 40, M0 KL bias -0.22 nats over 15 M vs 27.9% shrinkage and -12.1 nats bias "
                "under O(K) Jeffreys w = S/2 = 15.5). Replayed across 7 assessable runs (6 simulated designs and "
                "real TroMau; w in {0.25, 0.5, 1.0, 2.0, S/2}): 0 edge/state changes on 6/7 runs, while w = 0.5 "
                "added +1 false pre-guard partial edge on parent-free f3c2 (0 at w = 1.0)."
            ),
        },
    )
    # The screen's retention level t (4.25, item 6). Candidate x keeps its raw M1 for child c when its
    # leave-one-contig-out evidence against the child's null donor (the leave-child-out source above),
    # sum_j l_j - min(0, min_j l_j) with l_j = M1_j(c | x) - M0_j(c), is at least -t; every other eligible identity
    # takes the floor profile, whose genome sum is M0(c) - t (selective_m1.search_batch). Leaving the most adverse
    # contig out keeps a candidate that one region excludes (a sib's IBD0 contig): the decision's bootstrap and
    # leave-one-unit-out fits down-weight that region, and in the paired replays of the item 6 design the plain genome
    # level (L >= -60 or -150) released false edges on the parent-free f3 design. The score is empirical:
    # Markov's e^-t bound for a true parent would need calibrated joint laws. The selected level of 60 nats
    # preserves the 4.24 released edges in the paired replays. At 150 nats, a true released identity on
    # cs_tl becomes unresolved despite remaining in the screen. At 60, one unreleased foreign-read stress dyad
    # falls below the retention level. An excluded identity's raw full-data likelihood ratio against M0 is below
    # e^-t, so their total is at most (N - 1) e^-t (docs ps12).
    null_anchored_retention_nats: float = field(
        default=60.0,
        metadata={
            "units": "nats",
            "provenance": (
                "PS12. Compute screen with excluded tail mass (N - 1) e^-60 < 10^-23 against M0: drops 0 true "
                "parents across 7 simulated designs (including the stretch-stress base_ti2 simulation; under the "
                "parent painting-failure HMM, minimum true-parent LOCO(M1 - M0) is strictly positive everywhere: "
                "+10.8 on adq, +6.6 on tc3, +28.5 to +67.6 on clean controls). Tightening toward 12 nats barely "
                "reduces non-parents on f3c2 (3,791 vs ~3,400, 2,834 >= 0 still hitting the 256-pair cap) while "
                "shrinking stress margin; 150 nats lost one true released identity on cs_tl and worsened M2 cap "
                "binding on f3c2."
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
    # child enter (an owner decision): above it, the pairs with the largest full-data joint M2 log likelihood
    # (pair_bound_screen.chromosome_ranking: summed over the genome, rounded up to float32 once per chromosome). Pairs
    # tied with the last kept one (an equal key) all enter, and a pair whose key is not a number is always kept. A child with more pairs is flagged (CandidatePanel.capped_children, the search
    # diagnostics' m2_panel_capped): its M2 evidence then covers fewer pairs, a lower bound, so its calls rest on an
    # incomplete panel. The cap binds when a child retains more than 23 parents (24 give 276 pairs): at low depth and
    # in large sib-rich cohorts. It bounds the panel at cap x N rows, so M2 scoring stays linear in N per child.
    max_pairs_per_child: int = field(
        default=256,
        metadata={
            "provenance": (
                "PS07; nominal cap of 256 M2 pairs per child, every retained eligible pair below it (no relevance "
                "screen, DESIGN_417 S8, owner 14 Nov 2026), the largest full-data M2 keys above it; boundary ties "
                "and unknown keys remain, and binding is flagged."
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
