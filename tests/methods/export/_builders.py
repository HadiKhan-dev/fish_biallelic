"""Small typed contract builders for the export method-unit tests (docs/methods/export.md).

Constructs minimal valid immutable records (sites, releases, phase, painting, relatedness,
pedigree, quality, recombination, ties) directly from package contracts without running the
pipeline or touching external corpora.
"""

from __future__ import annotations

import gzip
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from haplotype_reconstruction.contracts.assembly import (
    FounderIdentityFlag,
    FounderRelease,
    ReleaseSegment,
)
from haplotype_reconstruction.contracts.evidence import (
    EvidenceDecisions,
    InheritedSegment,
    ReadModelDecision,
    SampleQualityDecision,
    SiteQualityDecision,
)
from haplotype_reconstruction.contracts.painting import (
    ComponentPainting,
    LabelContinuity,
    Painting,
    PaintingBins,
    PaintingStates,
    PaintingTransitions,
    TrackStatus,
)
from haplotype_reconstruction.contracts.panels import ComponentPanel, CountCall
from haplotype_reconstruction.contracts.pedigree import (
    AlternativeExplanationView,
    BirthOrderRecord,
    BlockSummaryView,
    CallExplanationView,
    CandidatePanel,
    CandidateView,
    ChromosomeSummaryView,
    ConfigurationSupport,
    CountDiagnostic,
    DiagnosticView,
    EligibilityRecord,
    EvidenceSummaryView,
    ExclusionEvidenceView,
    ExclusionSummary,
    GuardSummary,
    GuardView,
    GuardViewRow,
    ParentEdges,
    ParentStateView,
    PartialRelationshipView,
    Pedigree,
    PedigreeCalls,
    PedigreeViews,
    RelationshipView,
    RelativeContrasts,
    SearchDiagnosticView,
    TierReach,
)
from haplotype_reconstruction.contracts.phase import PhaseDiagnostics, PhasedSamples
from haplotype_reconstruction.contracts.recombination import (
    JunctionLocus,
    Recombination,
    RecombinationMap,
    RecombinationSummary,
)
from haplotype_reconstruction.contracts.relatedness import (
    RecombinationRateEstimate,
    RelatednessFamilies,
    SourceStructure,
)
from haplotype_reconstruction.contracts.release import ReleasedSites
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.stages.sites.tasks import SiteEvidence
from haplotype_reconstruction.store.protocol import ContigPayload, payload_identity


def make_contig_payload(
    *,
    contig: str = "chr1",
    sample_ids: Sequence[str] = ("s0", "s1", "s2"),
    positions: Sequence[int] = (100, 200, 300, 400),
    ref: Sequence[str] | None = None,
    alt: Sequence[str] | None = None,
    counts: np.ndarray | None = None,
    ad_usable: np.ndarray | None = None,
    gt_types: np.ndarray | None = None,
    contig_length: int | None = 1000,
    dropped: Mapping[str, int] | None = None,
) -> tuple[ContigPayload, str]:
    """Return a valid ContigPayload and its bound payload_identity."""
    pos = np.asarray(positions, dtype=np.int64)
    n, m = len(sample_ids), len(pos)
    ref_t = tuple("A" for _ in range(m)) if ref is None else tuple(ref)
    alt_t = tuple("C" for _ in range(m)) if alt is None else tuple(alt)
    cnt = np.ones((n, m, 2), dtype=np.int32) if counts is None else np.asarray(counts, dtype=np.int32)
    usable = np.ones(m, dtype=bool) if ad_usable is None else np.asarray(ad_usable, dtype=bool)
    gt = None if gt_types is None else np.asarray(gt_types, dtype=np.int8)
    payload = ContigPayload(
        contig=contig,
        sample_ids=tuple(sample_ids),
        positions=pos,
        ref=ref_t,
        alt=alt_t,
        counts=cnt,
        ad_usable=usable,
        gt_types=gt,
        contig_length=contig_length,
        dropped={} if dropped is None else dict(dropped),
    )
    return payload, payload_identity(payload)


def make_site_evidence(
    *,
    contig: str = "chr1",
    sample_ids: Sequence[str] = ("s0", "s1", "s2"),
    input_positions: Sequence[int] = (100, 200, 300, 400),
    kept_mask: Sequence[bool] | None = None,
    rule_bits: Sequence[int] | None = None,
    applied_rules: Sequence[str] = ("r1", "r2", "r3", "r4", "r5"),
    founder_excluded: Sequence[bool] | None = None,
    enabled: bool = True,
    applied: bool = True,
    reason: str | None = None,
    dropped: Mapping[str, int] | None = None,
    synthetic: bool = False,
) -> SiteEvidence:
    """Build a consistent SiteEvidence record."""
    inp = np.asarray(input_positions, dtype=np.int64)
    if kept_mask is None:
        kept = np.ones(len(inp), dtype=bool) if rule_bits is None else (np.asarray(rule_bits, dtype=np.uint8) == 0)
    else:
        kept = np.asarray(kept_mask, dtype=bool)
    bits = None if rule_bits is None else np.asarray(rule_bits, dtype=np.uint8)
    excl = (
        np.zeros(len(sample_ids), dtype=bool)
        if founder_excluded is None
        else np.asarray(founder_excluded, dtype=bool)
    )
    return SiteEvidence(
        contig=contig,
        sample_ids=tuple(sample_ids),
        positions=inp[kept],
        input_positions=inp,
        founder_excluded=excl,
        rule_bits=bits,
        applied_rules=tuple(applied_rules),
        enabled=enabled,
        applied=applied,
        reason=reason,
        dropped={} if dropped is None else dict(dropped),
        synthetic=synthetic,
    )


def make_released_sites(
    *,
    contig: str = "chr1",
    positions: Sequence[int] = (100, 200, 300, 400, 500),
    kept: Sequence[bool] = (True, False, True, False, True),
    removed_bits: Sequence[int] = (0, 1 << 5, 0, (1 << 1) | (1 << 5), 0),
    ref: Sequence[str] | None = None,
    alt: Sequence[str] | None = None,
    common: Sequence[int] = (-1, 1, -1, -1, -1),
    common_counts: Mapping[str, int] | None = None,
    contig_length: int | None = 1000,
    site_filter: str = "applied",
    applied_rules: Sequence[str] = ("r1", "r2", "r3", "r4", "r5"),
    dropped: Mapping[str, int] | None = None,
    synthetic: bool = False,
) -> ReleasedSites:
    """Build a minimal ReleasedSites contract record."""
    pos = np.asarray(positions, dtype=np.int64)
    m = len(pos)
    ref_arr = np.asarray(["A"] * m if ref is None else ref, dtype="<U1")
    alt_arr = np.asarray(["C"] * m if alt is None else alt, dtype="<U1")
    com = np.asarray(common, dtype=np.int8)
    counts = (
        dict(
            ref=int(np.sum(com == 0)),
            alt=int(np.sum(com == 1)),
            tie=int(np.sum((np.asarray(removed_bits, dtype=np.uint8) == (1 << 5)) & (com < 0))),
            from_reads=int(np.sum(com >= 0)),
            from_gt=0,
        )
        if common_counts is None
        else dict(common_counts)
    )
    return ReleasedSites(
        contig=contig,
        positions=pos,
        kept=np.asarray(kept, dtype=bool),
        removed_bits=np.asarray(removed_bits, dtype=np.uint8),
        ref=ref_arr,
        alt=alt_arr,
        common=com,
        common_counts=counts,
        contig_length=contig_length,
        site_filter=site_filter,
        applied_rules=tuple(applied_rules),
        dropped={"duplicate_position": 2} if dropped is None else dict(dropped),
        synthetic=synthetic,
    )


def make_release_segment(
    positions: Sequence[int],
    calls: np.ndarray,
    *,
    source_component: int = 0,
    segment_index: int = 0,
    block_start: int = 0,
    block_stop: int = 1,
    source_founder_rows: Sequence[int] | None = None,
    ambiguity: Sequence[Mapping[str, Any]] = (),
    continuation_unverified: Sequence[Mapping[str, Any]] = (),
    count_unverified: Sequence[Mapping[str, Any]] = (),
    withheld_ambiguous_alleles: int = 0,
    r5_withheld_rows: Sequence[int] = (),
    withheld_unobserved_alleles: int = 0,
) -> ReleaseSegment:
    """Build a consistent ReleaseSegment."""
    pos = np.asarray(positions, dtype=np.int64)
    arr = np.asarray(calls, dtype=np.int8)
    rows = tuple(range(arr.shape[0])) if source_founder_rows is None else tuple(source_founder_rows)
    return ReleaseSegment(
        positions=pos,
        calls=arr,
        source_component=source_component,
        segment_index=segment_index,
        block_start=block_start,
        block_stop=block_stop,
        source_founder_rows=rows,
        ambiguity=tuple(ambiguity),
        continuation_unverified=tuple(continuation_unverified),
        count_unverified=tuple(count_unverified),
        withheld_ambiguous_alleles=withheld_ambiguous_alleles,
        r5_withheld_rows=tuple(r5_withheld_rows),
        first_position=int(pos[0]),
        last_position=int(pos[-1]),
        markers=len(pos),
        called_alleles=int(np.count_nonzero(arr >= 0)),
        missing_alleles=int(np.count_nonzero(arr < 0)),
        withheld_unobserved_alleles=withheld_unobserved_alleles,
    )


def make_founder_release(
    segments: Sequence[ReleaseSegment],
    *,
    identity_flags: Sequence[FounderIdentityFlag] = (),
    refit_ambiguous_alleles: int = 0,
    founder_continuity_breaks: int = 0,
) -> FounderRelease:
    """Build a consistent FounderRelease from ReleaseSegments."""
    segs = tuple(segments)
    carrier = tuple(s.withheld_unobserved_alleles for s in segs)
    return FounderRelease(
        segments=segs,
        carrier_withheld_by_component=carrier,
        unobserved_founder_alleles=sum(carrier),
        founder_continuity_breaks=founder_continuity_breaks,
        assembly_ambiguous_alleles=sum(s.withheld_ambiguous_alleles for s in segs),
        assembly_ambiguity_metadata="recorded",
        assembly_continuation_unverified_records=sum(len(s.continuation_unverified) for s in segs),
        assembly_count_unverified_records=sum(len(s.count_unverified) for s in segs),
        identity_flags=tuple(identity_flags),
        refit_ambiguous_alleles=refit_ambiguous_alleles,
        work_counters={"components": len(segs), "segments": len(segs)},
    )


def make_phased_samples(
    *,
    contig: str = "chr1",
    sample_ids: Sequence[str] = ("a", "b"),
    positions: Sequence[int] = (100, 300, 500),
    component_ids: Sequence[int] = (0, 0, 0),
    calls: np.ndarray | None = None,
    phase_breaks: Sequence[Sequence[int]] | None = None,
    frame_undetermined: np.ndarray | None = None,
) -> PhasedSamples:
    """Build a minimal PhasedSamples record for sample VCF export tests."""
    pos = np.asarray(positions, dtype=np.int64)
    comp = np.asarray(component_ids, dtype=np.int32)
    n, l_sites = len(sample_ids), len(pos)
    if calls is None:
        calls_arr = np.zeros((n, l_sites, 2), dtype=np.int8)
        calls_arr[:, :, 1] = 1
    else:
        calls_arr = np.asarray(calls, dtype=np.int8)
    if phase_breaks is None:
        breaks_flat = np.zeros(0, dtype=np.int64)
        break_offsets = np.zeros(n + 1, dtype=np.int64)
    else:
        flat: list[int] = []
        offsets = [0]
        for row in phase_breaks:
            flat.extend(int(x) for x in row)
            offsets.append(len(flat))
        breaks_flat = np.asarray(flat, dtype=np.int64)
        break_offsets = np.asarray(offsets, dtype=np.int64)
    und = (
        np.zeros((n, l_sites), dtype=np.int8)
        if frame_undetermined is None
        else np.asarray(frame_undetermined, dtype=np.int8)
    )
    diag = PhaseDiagnostics(
        history_steps=(2,),
        settled=(True,),
        objective=((0.0, 1.0, 1.5),),
        junction_candidates=(0,),
        withheld_joins=0,
        tie_breaks=0,
        called_alleles=int(np.sum(calls_arr >= 0)),
        phased_heterozygotes=0,
        unphased_heterozygotes=0,
        phase_sets=n,
        mirrored_solves=(None,),
        pairings=(None,),
    )
    return PhasedSamples(
        contig=contig,
        sample_ids=tuple(sample_ids),
        positions=pos,
        component_ids=comp,
        bin_edges=np.asarray([int(pos[0]), int(pos[-1]) + 1], dtype=np.int64),
        bin_edge_offsets=np.asarray([0, 2], dtype=np.int64),
        bin_centers=np.asarray([0.5 * (int(pos[0]) + int(pos[-1]))], dtype=np.float64),
        calls=calls_arr,
        coverage=np.zeros((0, 2), dtype=np.int64),
        coverage_offsets=np.zeros(n + 1, dtype=np.int64),
        edges_identity="edges-id",
        frame_undetermined=und,
        phase_breaks=breaks_flat,
        phase_break_offsets=break_offsets,
        chain_source=np.zeros((0, 1), dtype=np.int8),
        chain_support=np.zeros((0, 1), dtype=np.float32),
        chain_reset=np.zeros((0, 1), dtype=bool),
        diagnostics=diag,
    )


def make_component_panel(
    positions: Sequence[int],
    released: np.ndarray,
    *,
    index: int = 0,
    start: int = 0,
    stop: int = 1,
    rows: np.ndarray | None = None,
    atomic_offsets: Sequence[int] | None = None,
    atomic_site_starts: Sequence[int] | None = None,
    break_before: str | None = None,
    break_after: str | None = None,
    count_call: CountCall | None = None,
) -> ComponentPanel:
    """Build a minimal ComponentPanel."""
    pos = np.asarray(positions, dtype=np.int64)
    rel = np.asarray(released, dtype=np.int8)
    k, l_sites = rel.shape
    b = stop - start
    row_paths = np.arange(k, dtype=np.int32)[:, None].repeat(b, axis=1) if rows is None else np.asarray(rows, np.int32)
    offsets = np.zeros(b, dtype=np.int64) if atomic_offsets is None else np.asarray(atomic_offsets, dtype=np.int64)
    starts = offsets if atomic_site_starts is None else np.asarray(atomic_site_starts, dtype=np.int64)
    return ComponentPanel(
        index=index,
        start=start,
        stop=stop,
        positions=pos,
        released=rel,
        inference=rel.copy(),
        kept=np.ones(l_sites, dtype=bool),
        alt_probability=np.where(rel >= 0, rel.astype(np.float64), 0.5),
        support=np.ones((k, l_sites), dtype=np.float64),
        atomic_offsets=offsets,
        atomic_site_starts=starts,
        rows=row_paths,
        break_before=break_before,
        break_after=break_after,
        count_call=count_call,
    )


def make_component_painting(
    *,
    panel: ComponentPanel,
    edges: Sequence[int],
    eligible: Sequence[bool],
    labels: np.ndarray,
    status: np.ndarray,
    member_ids: np.ndarray,
    member_sets: tuple[tuple[int, ...], ...],
    classes: np.ndarray | None = None,
    switch_counts: Sequence[int] | None = None,
    switch_rate: float = 2.0,
    error_entry: float = 0.01,
    error_exit: float = 0.25,
    site_correlation: float = 0.1,
) -> ComponentPainting:
    """Build a minimal ComponentPainting matching the given panel and bin edges."""
    edges_arr = np.asarray(edges, dtype=np.int64)
    n_bins = max(0, len(edges_arr) - 1)
    k = panel.released.shape[0]
    n_samples = len(eligible)
    n_sites = len(panel.positions)
    states = PaintingStates(
        site_indices=np.arange(n_sites, dtype=np.int64),
        positions=panel.positions,
        named_alleles=panel.released,
        classes=tuple((i,) for i in range(k)),
        background_frequency=np.full(n_sites, 0.5, dtype=np.float64),
    )
    if n_bins == 0:
        bins = PaintingBins(
            starts=np.zeros(0, dtype=np.int64),
            stops=np.zeros(0, dtype=np.int64),
            centers=np.zeros(0, dtype=np.float64),
            edges=np.zeros(0, dtype=np.int64),
        )
        n_edges = 0
    else:
        starts = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[:-1]
        stops = np.linspace(0, n_sites, n_bins + 1, dtype=np.int64)[1:]
        centers = 0.5 * (edges_arr[:-1] + edges_arr[1:])
        bins = PaintingBins(starts=starts, stops=stops, centers=centers, edges=edges_arr)
        n_edges = max(0, n_bins - 1)
    transitions = PaintingTransitions(
        n_states=k + 1,
        log_same=np.full(n_edges, -0.05, dtype=np.float64),
        log_one=np.full(n_edges, -3.5, dtype=np.float64),
        log_two=np.full(n_edges, -7.0, dtype=np.float64),
        switch_rate=switch_rate,
        error_entry=error_entry,
        error_exit=error_exit,
        site_correlation=site_correlation,
    )
    cls_arr = np.asarray(labels, dtype=np.int32) if classes is None else np.asarray(classes, dtype=np.int32)
    sw = np.zeros(n_samples, dtype=np.int64) if switch_counts is None else np.asarray(switch_counts, dtype=np.int64)
    return ComponentPainting(
        panel=panel,
        states=states,
        bins=bins,
        transitions=transitions,
        local_keys=np.broadcast_to(np.arange(k + 1, dtype=np.int32)[None, :], (n_bins, k + 1)).copy(),
        eligible=np.asarray(eligible, dtype=bool),
        labels=np.asarray(labels, dtype=np.int32),
        classes=cls_arr,
        status=np.asarray(status, dtype=np.uint8),
        direct=np.ones((n_samples, 2, n_bins), dtype=bool),
        member_ids=np.asarray(member_ids, dtype=np.int32),
        member_sets=member_sets,
        switch_counts=sw,
    )


def make_painting(
    *,
    contig: str = "chr1",
    sample_ids: Sequence[str] = ("s0", "s1"),
    components: Sequence[ComponentPainting],
    label_continuity: Sequence[LabelContinuity] | None = None,
    robustness_epsilon: float = 0.01,
    emission_divisor: float = 4.0,
    path_divisor: float = 2.0,
) -> Painting:
    """Build a minimal Painting product."""
    comps = tuple(components)
    if label_continuity is None:
        cont = tuple(
            LabelContinuity(
                accepted=False,
                reason="no_move",
                link_points=0,
                movable_rows=0,
                switch_unit_nats=None,
                switches_before=None,
                switches_after=None,
                candidate_checks=0,
                moves=(),
                row_maps=None,
            )
            for _ in comps
        )
    else:
        cont = tuple(label_continuity)
    return Painting(
        contig=contig,
        sample_ids=tuple(sample_ids),
        components=comps,
        label_continuity=cont,
        parameters=PaintingParameters(),
        robustness_epsilon=robustness_epsilon,
        emission_divisor=emission_divisor,
        path_divisor=path_divisor,
    )


@dataclass(frozen=True)
class JoinCountStub:
    cycles: int = 0
    cycles_undecided: int = 0


@dataclass(frozen=True)
class JoinSummaryStub:
    """Minimal JoinSummary interface consumed by painting diagnostic table writers."""

    count: JoinCountStub
    ambiguous_count_calls: int
    _records: tuple[dict[str, Any], ...] = ()

    def records(self) -> tuple[dict[str, Any], ...]:
        return self._records


def make_relatedness(
    *,
    sample_ids: Sequence[str] = ("a", "b", "c", "d"),
    contigs: Sequence[str] = ("chr1", "chr2"),
    family: Sequence[int] = (0, 0, 1, 1),
    parents: Sequence[Sequence[int]] = ((2, -1), (-1, -1)),
    member_support: Sequence[float] = (1.0, 0.9, 1.0, 0.8),
    parent_support: Sequence[Sequence[float]] = ((0.95, float("nan")), (float("nan"), float("nan"))),
    half_sib: Sequence[Sequence[int]] = ((0, 1),),
    half_sib_gain: Sequence[float] = (12.5,),
    search_margin: float = 3.25,
    rate: RecombinationRateEstimate | None = None,
    sources: SourceStructure | None = None,
) -> RelatednessFamilies:
    """Build a minimal RelatednessFamilies record."""
    return RelatednessFamilies(
        sample_ids=tuple(sample_ids),
        contigs=tuple(contigs),
        family=np.asarray(family, dtype=np.int64),
        parents=np.asarray(parents, dtype=np.int64),
        member_support=np.asarray(member_support, dtype=np.float64),
        parent_support=np.asarray(parent_support, dtype=np.float64),
        half_sib=np.asarray(half_sib, dtype=np.int64).reshape(-1, 2),
        half_sib_gain=np.asarray(half_sib_gain, dtype=np.float64),
        loglik=-123.4,
        sweeps=5,
        converged=True,
        family_sites=500,
        chromosome_sites=(300, 200),
        support_units=4,
        search="seeded",
        search_margin=search_margin,
        rate=rate,
        sources=sources,
    )


def make_pedigree(
    *,
    sample_ids: Sequence[str] = ("a", "b", "c"),
    contigs: Sequence[str] = ("chr1",),
    with_slot_basis: bool = True,
    exclusion_intervals: bool = False,
    certifiable: np.ndarray | None = None,
    regime: str = "standard",
    with_optional: bool = True,
    with_blocks: bool = True,
    with_empty_tables: bool = False,
) -> Pedigree:
    """Build a minimal typed Pedigree with all 17+ PedigreeViews populated."""
    names = tuple(sample_ids)
    n = len(names)
    slot_basis = ("unordered", "single", "none") if with_slot_basis else (None, None, None)

    if with_empty_tables:
        rel_b: tuple[RelationshipView, ...] = ()
        partial_b: tuple[PartialRelationshipView, ...] = ()
        rel_a: tuple[RelationshipView, ...] = ()
        partial_a: tuple[PartialRelationshipView, ...] = ()
        complete: tuple[RelationshipView, ...] = ()
        cand_sets: tuple[CandidateView, ...] = ()
        state_calls: tuple[ParentStateView, ...] = ()
        diags: tuple[DiagnosticView, ...] = ()
        call_expl: tuple[CallExplanationView, ...] = ()
        alt_expl: tuple[AlternativeExplanationView, ...] = ()
        search_diag: tuple[SearchDiagnosticView, ...] = ()
        excl_ev = ExclusionEvidenceView(
            sample=np.zeros(0, dtype=np.int64),
            candidate_parent=np.zeros(0, dtype=np.int64),
            log_e=np.zeros(0, dtype=np.float64),
            observed_sites=np.zeros(0, dtype=np.int64),
            log_e_lower=np.zeros(0, dtype=np.float64) if exclusion_intervals else None,
            log_e_upper=np.zeros(0, dtype=np.float64) if exclusion_intervals else None,
            log_e_exact=np.zeros(0, dtype=bool) if exclusion_intervals else None,
            certifiable=certifiable,
        )
        excl_diag: tuple[CountDiagnostic, ...] = ()
        ev_sum: tuple[EvidenceSummaryView, ...] = ()
        chr_sum: tuple[ChromosomeSummaryView, ...] = ()
        rel_c = None
        guard_v = GuardView(rows=(), cleaning_iterations=0, cleaning_converged=True, cleaning_iteration_bound=10)
        blocks: tuple[BlockSummaryView, ...] = ()
    else:
        rel_b = (
            RelationshipView(0, 1, 2, 2, 2.0, "tier_b_supported_two_observed_parents", "unit_resampling", slot_basis[0], None, "family"),
            RelationshipView(1, 2, -1, 1, 1.0, "tier_b_supported_one_observed_parent", "unit_resampling", slot_basis[1], None, "pair_only"),
            RelationshipView(2, -1, -1, -1, float("nan"), "unresolved", "none", slot_basis[2], None, ""),
        )
        partial_b = (
            PartialRelationshipView(0, 1, 2, 2, 2.0, "ok", True, True, True, 2, 2, "unit_resampling", slot_basis[0], None, "family"),
            PartialRelationshipView(1, 2, -1, 1, 1.0, "ok", True, False, True, 1, 1, "unit_resampling", slot_basis[1], None, "pair_only"),
            PartialRelationshipView(2, -1, -1, -1, float("nan"), "unresolved", False, False, False, 0, 2, "none", slot_basis[2], None, ""),
        )
        rel_a = (
            RelationshipView(0, 1, 2, 2, 2.0, "tier_a_ok", None, slot_basis[0], None, "family"),
            RelationshipView(1, -1, -1, -1, float("nan"), "unresolved", None, slot_basis[1], None, ""),
            RelationshipView(2, -1, -1, -1, float("nan"), "unresolved", None, slot_basis[2], None, ""),
        )
        partial_a = (
            PartialRelationshipView(0, 1, 2, 2, 2.0, "tier_a_ok", True, True, True, 2, 2, None, slot_basis[0], None, "family"),
            PartialRelationshipView(1, -1, -1, -1, float("nan"), "unresolved", False, False, False, 0, 2, None, slot_basis[1], None, ""),
            PartialRelationshipView(2, -1, -1, -1, float("nan"), "unresolved", False, False, False, 0, 2, None, slot_basis[2], None, ""),
        )
        complete = (
            RelationshipView(0, 1, 2, 2, 2.0, "complete", None, slot_basis[0], None, ""),
            RelationshipView(1, 2, -1, 1, 1.0, "complete", None, slot_basis[1], None, ""),
            RelationshipView(2, -1, -1, 0, 0.0, "complete", None, slot_basis[2], None, ""),
        )
        cand_sets = (
            CandidateView(0, 2, 2.0, 1, 2, (1,), (2,), ((1, 2),), True, "ok", True, True, 2, 2, True, "unit_resampling", slot_basis[0], None),
            CandidateView(1, 1, 1.0, 2, -1, (2,), (), ((2,),), True, "ok", True, False, 1, 1, True, "unit_resampling", slot_basis[1], None),
            CandidateView(2, -1, float("nan"), -1, -1, (0, 1), (), ((), (0,)), False, "unresolved", False, False, 0, 2, False, "none", slot_basis[2], None),
        )
        state_calls = (
            ParentStateView(0, 2, 2, 2.0, 2.0, "ok", False, False, False, False, 0.99, True, True, True, "unit_resampling"),
            ParentStateView(1, 1, 1, 1.0, 1.0, "ok", False, False, False, False, 0.95, False, True, True, "unit_resampling"),
            ParentStateView(2, -1, 0, float("nan"), 0.0, "unresolved", False, False, False, False, float("nan"), False, False, False, "none"),
        )
        diags = tuple(
            DiagnosticView(
                sample=i,
                m0_prior_sensitivity_state_agreement=True,
                m0_prior_sensitivity_graph_agreement=True,
                m0_prior_sensitivity_tier_veto=False,
                structure_child_evaluable=True,
                structure_selected_row_exposure_testable=True,
                structure_selected_row_cx_compatible=True,
                structure_parent1_coverage=0.9,
                structure_parent2_coverage=0.8 if i == 0 else float("nan"),
                structure_pair_explainability=0.95 if i == 0 else float("nan"),
                structure_parent1_direction_probability=0.98,
                structure_parent2_direction_probability=0.97 if i == 0 else float("nan"),
                best_m1_parent=1 if i == 0 else (2 if i == 1 else -1),
                best_m1_conditional_identity_margin=5.0,
                best_m2_parent1=1 if i == 0 else -1,
                best_m2_parent2=2 if i == 0 else -1,
                best_m2_conditional_identity_margin=6.0 if i == 0 else float("nan"),
                local_parent1=1 if i == 0 else (2 if i == 1 else -1),
                local_parent2=2 if i == 0 else -1,
                eligible_child=True,
                eligible_parent_count=2,
                eligible_parent_pair_count=1,
                complete_parent1=1 if i == 0 else (2 if i == 1 else -1),
                complete_parent2=2 if i == 0 else -1,
                selected_parent_state=2 if i == 0 else (1 if i == 1 else 0),
                local_winner_parent_state=2 if i == 0 else (1 if i == 1 else 0),
                observed_parent_count=float(2 - i),
                local_observed_parent_count=float(2 - i),
                identifiable=True,
                dag_displaced=False,
                graph_conflict=False,
                order_restricted=False,
                graph_direction_resolved_alternative=False,
                local_parent_role_probability=0.99,
                selected_parent_role_probability=0.99,
                raw_ancestry_junction_count=4.0,
                callable_ancestry_haplotype_bin_count=20.0,
                adjusted_ancestry_junction_burden=4.0,
                ancestry_painting_callability_fraction=1.0,
                informative_unit_count=4,
                informative_morgans=4.0,
                local_state_bootstrap_fraction=1.0,
                local_configuration_bootstrap_fraction=1.0,
                graph_configuration_bootstrap_fraction=1.0,
                selected_graph_configuration_bootstrap_fraction=1.0,
                selected_graph_parent1_bootstrap_fraction=1.0,
                selected_graph_parent2_bootstrap_fraction=1.0,
                parent1_bootstrap_fraction=1.0,
                parent2_bootstrap_fraction=1.0,
                local_state_lobo_fraction=1.0,
                local_configuration_lobo_fraction=1.0,
                graph_configuration_lobo_fraction=1.0,
                selected_graph_configuration_lobo_fraction=1.0,
                selected_graph_parent1_lobo_fraction=1.0,
                selected_graph_parent2_lobo_fraction=1.0,
                parent1_lobo_fraction=1.0,
                parent2_lobo_fraction=1.0,
                state_winner_margin=10.0,
                conditional_identity_margin=5.0,
                unconstrained_winner_margin=5.0,
                selected_aggregate_utility=20.0,
                selected_minus_unconstrained_best=0.0,
                state_log_evidence0=-20.0,
                state_log_evidence1=-10.0,
                state_log_evidence2=-1.0,
                state_support0=0.01,
                state_support1=0.09,
                state_support2=0.90,
                scored_candidate_count2=1,
                m2_candidate_screen_incomplete=False,
                prior_sensitivity_local_state_agreement_fraction=1.0,
                prior_sensitivity_local_identity_agreement_fraction=1.0,
                prior_sensitivity_graph_agreement_fraction=1.0,
                prior_sensitivity_selected_state_minimum_support=0.9,
                inference_status="ok",
                tier_a_state_call=i == 0,
                tier_b_state_call=i < 2,
                tier_a_exact_configuration=i == 0,
                tier_b_exact_configuration=i < 2,
                tier_a_exact_pair=i == 0,
                tier_b_exact_pair=i == 0,
                tier_a_parent1=i == 0,
                tier_a_parent2=i == 0,
                tier_b_parent1=i < 2,
                tier_b_parent2=i == 0,
                configuration_support_set=(
                    ConfigurationSupport(2, (1, 2), 0.9124),
                    ConfigurationSupport(0, (), 0.0876),
                )
                if i == 0
                else (ConfigurationSupport(0, (), 1.0),),
                parent1_candidate_set=(1, 2) if i == 0 else (),
                parent2_candidate_set=(2,) if i == 0 else (),
                evidence_configuration_set=((1, 2), (1,)) if i == 0 else (),
                tier_b_final_state_call=i < 2,
                tier_b_release_evidence="unit_resampling" if i < 2 else "none",
            )
            for i in range(n)
        )
        call_expl = (
            CallExplanationView(
                0, 2, 2.0, 1, 2, (1,), (2,), ((1, 2),), True, "ok", True, True, 2, 2,
                2, 2, 1, 2, False, 10.0, 5.0, 1.0, 1.0, 1, 1, False, False, "clear M2", True, "unit_resampling",
            ),
            CallExplanationView(
                1, 1, 1.0, 2, -1, (2,), (), ((2,),), True, "ok", True, False, 1, 1,
                1, 1, 2, -1, False, 8.0, 4.0, 1.0, 1.0, 1, 1, False, False, "clear M1", True, "unit_resampling",
            ),
            CallExplanationView(
                2, -1, float("nan"), -1, -1, (), (), (), False, "unresolved", False, False, 0, 2,
                0, 0, -1, -1, False, 0.5, float("nan"), 0.5, 0.5, 1, 1, False, False, "ambiguous", False, "none",
            ),
        )
        alt_expl = (
            AlternativeExplanationView(0, 2, 1, 2, True, True, 1, -1.0, 0.0, True, 2.0, 0.0, 1.0, 1.0, -0.5, 0.0, 0.5, 1.0),
            AlternativeExplanationView(0, 0, -1, -1, False, False, 1, -20.0, 0.0, True, 0.0, 0.0, -20.0, -20.0, -0.5, 0.0, -20.5, -20.0),
        )
        search_diag = (
            SearchDiagnosticView(0, 2, 1, 2, 1, 3.0, 0, -1, 1.0, 2.0, False, False),
            SearchDiagnosticView(1, 2, 1, 2, 1, 2.0, 0, -1, 1.0, float("nan"), False, False),
            SearchDiagnosticView(2, 2, 1, 2, 1, 0.5, 1, 0, float("nan"), float("nan"), True, True),
        )
        excl_ev = ExclusionEvidenceView(
            sample=np.asarray([2, 2], dtype=np.int64),
            candidate_parent=np.asarray([0, 1], dtype=np.int64),
            log_e=np.asarray([12.5, float("nan") if exclusion_intervals else 8.0], dtype=np.float64),
            observed_sites=np.asarray([100, 90], dtype=np.int64),
            log_e_lower=np.asarray([12.5, 7.0], dtype=np.float64) if exclusion_intervals else None,
            log_e_upper=np.asarray([12.5, 9.0], dtype=np.float64) if exclusion_intervals else None,
            log_e_exact=np.asarray([True, False], dtype=bool) if exclusion_intervals else None,
            certifiable=certifiable,
        )
        excl_diag = (
            CountDiagnostic(
                child=2,
                eligible_candidates=2,
                compatible=(0,),
                reverse=(1,),
                remaining=(),
                weakest_log_e=12.5 if not exclusion_intervals else float("nan"),
                threshold_log_e=10.0,
                complete_evidence=True,
                released=True,
                uses_supported_directions=True,
                weakest_lower=7.0 if exclusion_intervals else None,
                weakest_upper=9.0 if exclusion_intervals else None,
                weakest_exact=False if exclusion_intervals else None,
            ),
        )
        ev_sum = (EvidenceSummaryView("chr1", 250, 3.5, 18.0),)
        chr_sum = (ChromosomeSummaryView("chr1", 2, 2, 250, None, 1.5),)
        rel_c = (
            RelativeContrasts(
                pairs=np.asarray([[0, 1]], dtype=np.int64),
                views=(("tier_b", "complete"),),
                second_degree=np.asarray([15.2], dtype=np.float64),
                full_sib=np.asarray([18.4], dtype=np.float64),
                usable_chromosomes=np.asarray([1], dtype=np.int64),
                negative_second=np.asarray([0], dtype=np.int64),
                negative_full=np.asarray([0], dtype=np.int64),
                minimum_second=np.asarray([15.2], dtype=np.float64),
            )
            if with_optional
            else None
        )
        guard_v = (
            GuardView(
                rows=(
                    GuardViewRow(
                        parent=1,
                        child=0,
                        witnesses=3,
                        set_aside=0,
                        against=0,
                        supporting=3,
                        pair_score=5.0,
                        family_score=10.0,
                        score=15.0,
                        call="kept",
                        evidence_call="kept",
                        withdrawal_iteration=0,
                        withholding_basis="none",
                        relationship_basis="family",
                        transmission_call="kept",
                        transmission_witnesses=3,
                        transmission_segments=2,
                        transmission_score=8.5,
                        transmission_alternative="REL",
                    ),
                ),
                cleaning_iterations=1,
                cleaning_converged=True,
                cleaning_iteration_bound=10,
            )
            if with_optional
            else None
        )
        blocks = (
            (BlockSummaryView("chr1", 0, 0, 0, 9, 0, 1.0, 10, 120),)
            if with_blocks
            else ()
        )

    views = PedigreeViews(
        tier_b_relationships=rel_b,
        tier_b_partial_relationships=partial_b,
        tier_a_relationships=rel_a,
        tier_a_partial_relationships=partial_a,
        complete_relationships=complete,
        tier_b_candidate_sets=cand_sets,
        parent_state_calls=state_calls,
        diagnostics=diags,
        call_explanations=call_expl,
        alternative_explanations=alt_expl,
        search_diagnostics=search_diag,
        exclusion_evidence=excl_ev,
        exclusion_diagnostics=excl_diag,
        evidence_summary=ev_sum,
        chromosome_summary=chr_sum,
        relative_contrasts=rel_c,
        sibling_guard=guard_v,
        exclusion_intervals=exclusion_intervals,
        regime=regime,
        block_summary=blocks,
    )
    calls = PedigreeCalls(
        state=np.asarray([2, 1, -1], dtype=np.int8),
        parents=np.asarray([[1, 2], [2, -1], [-1, -1]], dtype=np.int64),
        status=("ok", "ok", "unresolved"),
    )
    edges = ParentEdges(
        sample_ids=names,
        parents=np.asarray([1, 2, 2], dtype=np.int64),
        children=np.asarray([0, 0, 1], dtype=np.int64),
        slots=np.asarray([0, 1, 0], dtype=np.int64),
        observed_parent_minimum=np.asarray([2, 1, 0], dtype=np.int64),
        observed_parent_maximum=np.asarray([2, 1, 2], dtype=np.int64),
    )
    reach = TierReach(
        informative_morgans=14.0 if regime == "standard" else 6.0,
        informative_units=14 if regime == "standard" else 6,
        regime=regime,
        tier_a_reachable=regime == "standard",
        tier_b_reachable=regime != "not_assessable",
        unit_morgans=1.0,
        assessable_morgans=4.0,
        standard_morgans=10.0,
        tier_a_morgans=12.0,
        statement=f"regime={regime}",
    )
    eligibility = EligibilityRecord(
        policy="every_sequenced_sample",
        sample_count=n,
        eligible_child_count=n,
        candidate_parent_sample_count=n,
        minimum_parent_candidates_per_target=n - 1,
        maximum_parent_candidates_per_target=n - 1,
        minimum_parent_pairs_per_target=(n - 1) * (n - 2) // 2,
        maximum_parent_pairs_per_target=(n - 1) * (n - 2) // 2,
        individual_parentage_ground_truth=False,
        sample_metadata=False,
        parent_slot_basis="unordered",
    )
    birth_order = BirthOrderRecord(10, 50, 20, 0, 0, 0, 0, 0)
    guard_summary = GuardSummary("sibling-guard-v1", 3, 1, 0, 1, True, 10, 0)
    exclusion = ExclusionSummary(
        model="mendelian-e-value",
        alpha=0.05,
        unresolved_rate_samples=0,
        conditional_on_supported_edge_directions=True,
        candidate_dyads=2,
        contigs=len(contigs),
        status="scored",
        released=1,
        chromosomes=[{"contig": contigs[0], "markers": 250}],
    )
    return Pedigree(
        sample_ids=names,
        contigs=tuple(contigs),
        informative_contigs=tuple(contigs),
        omitted={"chrX": "no_observed_nonuniform_component_evidence"},
        calls=calls,
        edges=edges,
        tier_a=calls,
        complete=calls,
        reach=reach,
        eligibility=eligibility,
        panel=CandidatePanel(
            trios=np.asarray([[0, 1, 2]], dtype=np.int64),
            screen_scores=np.zeros((n, n), dtype=np.float64),
        ),
        support=None,
        sibling_guard=None,
        views=views,
        birth_order=birth_order,
        guard_summary=guard_summary,
        exclusion=exclusion,
        retained=None,
        reports_complete=True,
        regime=regime,
    )


def make_evidence_decisions(
    *,
    contig: str = "chr1",
    n_samples: int = 3,
    with_sample_qc: bool = True,
    flagged: Sequence[bool] | None = None,
    foreign_fraction: Sequence[float] | None = None,
    fraction_ceiling: float | None = 0.25,
    detection_limit_same: Sequence[float] | None = None,
    detection_limit_div: Sequence[float] | None = None,
    segments: Sequence[InheritedSegment] = (),
) -> EvidenceDecisions:
    """Build a minimal EvidenceDecisions record for quality table tests."""
    pos = np.asarray([100, 200, 300], dtype=np.int64)
    site_qc = SiteQualityDecision(
        enabled=True,
        applied=True,
        reason=None,
        kept=np.ones(len(pos), dtype=bool),
        rule_bits=np.zeros(len(pos), dtype=np.uint8),
        applied_rules=("r1", "r2", "r3", "r4", "r5"),
    )
    read_model = ReadModelDecision(
        applied=False,
        selected="fixed",
        fallback_reason="synthetic",
        fold_observations=(10,),
        observations_used=10,
        high_depth_excluded=0,
    )
    if not with_sample_qc:
        sq = None
    else:
        fl = np.zeros(n_samples, dtype=bool) if flagged is None else np.asarray(flagged, dtype=bool)
        ff = (
            np.asarray([0.0012, 0.05678, float("nan")][:n_samples], dtype=np.float64)
            if foreign_fraction is None
            else np.asarray(foreign_fraction, dtype=np.float64)
        )
        dl_same = (
            np.asarray([0.0123456, float("nan"), 0.05][:n_samples], dtype=np.float64)
            if detection_limit_same is None
            else np.asarray(detection_limit_same, dtype=np.float64)
        )
        dl_div = (
            np.asarray([0.0054321, 0.02, float("nan")][:n_samples], dtype=np.float64)
            if detection_limit_div is None
            else np.asarray(detection_limit_div, dtype=np.float64)
        )
        sq = SampleQualityDecision(
            applied=True,
            reason=None,
            passing_sites=300,
            heterozygote_balance=0.5,
            balance_interval=(0.45, 0.55),
            balance_reason=None,
            error_rate=0.002,
            flagged=fl,
            lrt=np.asarray([0.123, 25.678, float("nan")][:n_samples], dtype=np.float64),
            plain_lrt=np.full(n_samples, float("nan"), dtype=np.float64),
            foreign_fraction=ff,
            foreign_share=np.asarray([0.001111, 0.123456, float("nan")][:n_samples], dtype=np.float64),
            heterozygote_fit=np.asarray([0.5012, 0.4899, float("nan")][:n_samples], dtype=np.float64),
            heterozygote_dispersion=np.asarray([0.0016, 0.0256, float("nan")][:n_samples], dtype=np.float64),
            error_fit=np.asarray([0.0012345, 0.0023456, float("nan")][:n_samples], dtype=np.float64),
            artefact_share=np.asarray([0.002222, 0.033333, float("nan")][:n_samples], dtype=np.float64),
            artefact_peak=np.asarray([0.01234, 0.23456, float("nan")][:n_samples], dtype=np.float64),
            detection_limit_same_population=dl_same,
            detection_limit_divergent=dl_div,
            detection_limit_same_population_capped=np.asarray([False, True, True][:n_samples], dtype=bool),
            detection_limit_divergent_capped=np.asarray([False, False, True][:n_samples], dtype=bool),
            c_pop=0.0456789,
            observed_cells=np.asarray([100, 95, 0][:n_samples], dtype=np.int64),
            eligible_cells=np.asarray([80, 70, 0][:n_samples], dtype=np.int64),
            eligible_windows=np.asarray([12.34, 9.86, 0.0][:n_samples], dtype=np.float64),
            minor_cells=np.asarray([2, 15, 0][:n_samples], dtype=np.int64),
            near_private_cells=np.asarray([1, 10, 0][:n_samples], dtype=np.int64),
            significance_threshold=15.0,
            minimum_fraction=0.005,
            fraction_ceiling=fraction_ceiling,
            carrier_level=0.01,
            artefact_regions=4,
            segments=tuple(segments),
        )
    return EvidenceDecisions(
        contig=contig,
        input_positions=pos,
        dropped={},
        site_quality=site_qc,
        sample_quality=sq,
        read_model=read_model,
    )


def make_recombination(
    *,
    contig: str = "chr1",
    sample_ids: Sequence[str] = ("p0", "p1", "c0", "c1"),
    junctions: Sequence[JunctionLocus] | None = None,
    with_zero_exposure_bin: bool = True,
) -> Recombination:
    """Build a minimal Recombination product for OU18 table and plot tests."""
    edges_bp = np.asarray([0.0, 1_000_000.0, 2_000_000.0], dtype=np.float64)
    rate_1 = float("nan") if with_zero_exposure_bin else 1.5
    called_rate_1 = float("nan") if with_zero_exposure_bin else 1.0
    exp_1 = 0.0 if with_zero_exposure_bin else 1_000_000.0
    rmap = RecombinationMap(
        edges_bp=edges_bp,
        crossover_count=np.asarray([1.0, 0.0], dtype=np.float64),
        exposure_meiosis_bp=np.asarray([2_000_000.0, exp_1], dtype=np.float64),
        expected_crossovers=np.asarray([0.8, 0.0], dtype=np.float64),
        called_exposure_meiosis_bp=np.asarray([2_000_000.0, exp_1], dtype=np.float64),
        called_rate_cM_per_Mb=np.asarray([50.0, called_rate_1], dtype=np.float64),
        covered_bp=np.asarray([1_000_000.0, 0.0 if with_zero_exposure_bin else 1_000_000.0], dtype=np.float64),
        effective_meioses=np.asarray([2.0, 0.0 if with_zero_exposure_bin else 1.0], dtype=np.float64),
        rate_cM_per_Mb=np.asarray([40.0, rate_1], dtype=np.float64),
        cM_on_covered_bp=np.asarray([40.0, 0.0], dtype=np.float64),
        cumulative_observed_cM=np.asarray([0.0, 40.0, 40.0], dtype=np.float64),
    )
    if junctions is None:
        juncs: tuple[JunctionLocus, ...] = (
            JunctionLocus(
                contig=contig,
                locus="L0",
                left_bp=400_000,
                right_bp=500_000,
                calls_left_bp=410_000,
                calls_right_bp=490_000,
                calls=2,
                parents_with_calls=2,
                odd_meioses=2,
                decidable_meioses=2,
                switch_fraction=1.0,
                flip_adjusted_switch_fraction=1.0,
                hotspot_ceiling=0.2,
                mixed_parents=0,
                all_or_none_parents=2,
                parents="p0:1/1;p1:1/1",
                children="c0;c0;c1",
                mixing_log_lr=1.5,
                paired_locus="",
                paired_odd_meioses=0,
                pairing_log_lr=0.0,
                pairing_tests=0,
                junction_log_lr=1.5,
                flagged=False,
                interpretation="ok",
                nearest_supplied_breakpoint="",
                breakpoint_distance_bp=float("nan"),
            ),
        )
    else:
        juncs = tuple(junctions)
    summary = RecombinationSummary(
        contig=contig,
        meioses=2,
        observable_meioses=2,
        crossovers=2,
        expected_crossovers=0.8,
        unresolved_bins=1,
        exposure_meiosis_bp=2_000_000.0 + exp_1,
        covered_bp=1_000_000.0,
        cumulative_observed_cM=40.0,
        uncovered_bins=1 if with_zero_exposure_bin else 0,
        order_breakpoints=0,
        order_breakpoint_masked_sites=0,
        junction_loci=len(juncs),
        junction_loci_flagged=sum(1 for j in juncs if j.flagged),
        family_phase_converged=True,
    )
    return Recombination(
        contig=contig,
        sample_ids=tuple(sample_ids),
        edge_parent=np.asarray([0, 1], dtype=np.int64),
        edge_child=np.asarray([2, 3], dtype=np.int64),
        edge_slot=np.asarray([0, 1], dtype=np.int64),
        crossover_offsets=np.asarray([0, 2, 2], dtype=np.int64),
        crossovers=np.asarray(
            [
                [100_000.0, 200_000.0, 0.95, 0.90, 0.0],
                [500_000.0, 600_000.0, 0.40, 0.30, 0.0],
            ],
            dtype=np.float64,
        ),
        reported_intervals=np.asarray([[80_000, 220_000], [480_000, 620_000]], dtype=np.int64),
        in_reversed_segment=np.asarray([False, True], dtype=bool),
        callable_offsets=np.asarray([0, 1, 2], dtype=np.int64),
        callable_spans=np.asarray([[50_000.0, 900_000.0, 0.0], [100_000.0, 800_000.0, 0.0]], dtype=np.float64),
        marker_counts=np.asarray([[10, 9, 1], [8, 8, 0]], dtype=np.int64),
        expected_crossovers=np.asarray([[0.5, 0.0], [0.3, 0.0]], dtype=np.float64),
        exposure=np.asarray([[1_000_000.0, 0.0], [1_000_000.0, 0.0]], dtype=np.float64),
        map=rmap,
        junctions=juncs,
        order_breakpoints=None,
        summary=summary,
    )


def read_vcf_text(path: Path) -> tuple[list[str], list[str]]:
    """Decompress a BGZF .vcf.gz file into (header_lines, record_lines) without trailing newlines."""
    with gzip.open(path, "rt") as handle:
        lines = [line.rstrip("\n") for line in handle]
    headers = [line for line in lines if line.startswith("#")]
    records = [line for line in lines if not line.startswith("#")]
    return headers, records
