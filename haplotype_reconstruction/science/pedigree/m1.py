"""Genome-wide consistent M1 floor, fixed before decision and resampling.

Retain identities whose leave-one-contig-out score reaches the child's genome null donor M0 less t
(ScoringParameters.null_anchored_retention_nats; 4.25 anchors the level at the child's own null slot model, not at
its best candidate): sum_j l_j - min(0, min_j l_j) >= -t with l_j = M1_j - M0_j, i.e. the total with the identity's
most adverse contig term left out. A candidate excluded by one region stays, so resampled fits that down-weight that
region still see it (a plain genome level released false edges on a parent-free design in the 4.25 replays).
Retained identities keep raw chromosome scores. Every excluded identity takes its child's common chromosome profile,
the null donor less t spread over the contigs by their painting bins (the stacking's split, DESIGN_417 D7):
 f_cj = M0_cj - t * bins_j / sum(bins),
whose genome sum is the cutoff M0_c - t. All identity multiplicities and contamination are preserved downstream.

Method: docs/methods/pedigree.md#candidate-panel
"""

from __future__ import annotations

MODEL = "null-anchored-loco-m1-floor-retained-m2-v3"


def identity(config) -> dict:
    """Only model settings affecting aggregate M1 and therefore derived caches."""
    return dict(
        model=MODEL,
        chromosome_score_storage="raw",
        m2_panel="all-retained-eligible-pairs",
        retention_anchor="child-null-donor-m0",
        retention_score="leave-one-contig-out",
        null_anchored_retention_nats=config.scoring.null_anchored_retention_nats,
        floor_contig_split="painting-bins",
    )
