"""Release 4.45.0 pedigree regression tests (I14).

Covers:
- A25-01: LOCAL_ALLELE_EQUIVALENCE masked out of released_state_classes (no phantom donor switches).
- A25-04 & A25-09: junctions._local_classes keeps all-uncalled founders distinct, handles empty bins,
  uses zero-copy readonly overload; PreparationParameters validates markers_per_bin >= 1.
- A25-08: budget_release._calls validates per-kind edge counts, self-edges, duplicates, bounds, and risks shape.
- A25-10: prepare._prepare_component chunked short-circuit has_evidence parity and bounded peak RAM.
- A26-01: hemizygous (a, -1) bins masked in resolution.boundaries, directional.{error_rates,observations},
  and panel.predict without mutating caller arrays.
- A26-02, A26-03, A26-07: bit-exact parity of RLE-accelerated panel.scan, directional._absence_core,
  second.profile / _profile_par / _propose_core (<16 and >=16 targets) against independent scalar references.
- A27-02 & A27-12: lazy parent-only decision._observed_counts_for_parents early-stop and tie fallback,
  plus resumed run_stored gather-input validation.
- A27-03, A27-15 & A25-16: records._DERIVED editable-source bypass & contig-inode invalidation,
  fast header-only pedigree_ties decode, and backward-compatible legacy manifest filtering in run_parameters.
- A27-08..11, A27-18 & M-S03: tasks.pipeline_start inputs, codec int8 sort-key overflow & descendant set check,
  model_data cyclic tree & non-integer metadata rejection, and pre-4.42 fossil deletion checks.
"""

from __future__ import annotations

import os
import tracemalloc
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.evidence import ContigEvidence
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap, GeneticMapSet
from haplotype_reconstruction.contracts.painting import (
    ComponentPainting,
    Painting,
    PaintingBins,
    PaintingStates,
    PaintingTransitions,
    TrackStatus,
)
from haplotype_reconstruction.contracts.payload import to_payload
from haplotype_reconstruction.contracts.pedigree import (
    ChromosomeSummaryView,
    ParentEdges,
    PreparedChromosome,
    PreparedComponent,
    ReferenceProjection,
)
from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.core.ties import TieCounts
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.states import local_allele_keys
from haplotype_reconstruction.science.pedigree import (
    budget,
    budget_release,
    junctions,
    material_parameters,
    prepare,
    regimes,
    slots,
)
from haplotype_reconstruction.science.pedigree.budget import directional, preprocessing, scan, second_set
from haplotype_reconstruction.science.pedigree.budget.parameters import (
    D_DONOR_CHANGES,
    D_DONOR_HOMO,
    D_EXPOSED,
    D_FORCED_EXCHANGES,
    D_IDENTICAL,
    D_INCOMPATIBLE,
    D_KNOWN,
    D_LONGEST_TRACT,
    ER_PRIVATE,
    MODEL_SCHEMA_VERSION,
)
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters, PreparationParameters
from haplotype_reconstruction.stages.pedigree import (
    codec,
    decision,
    model_data,
    records,
    tasks,
)
from haplotype_reconstruction.stages.pedigree import prepare as prepare_stage
from haplotype_reconstruction.store import identity as source_identity
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.protocol import NumericalPolicy, publish
from haplotype_reconstruction.store.store import CheckpointStore

pytestmark = pytest.mark.method_unit("pd18", "pd24", "pd27")

# Float64 comparison tolerances well above ULP/FMA/reduction-order drift and well below any decision scale.
RTOL = 1e-9
ATOL = 1e-10


# --------------------------------------------------------------------------- A25-01: LOCAL_ALLELE_EQUIVALENCE


def test_a25_01_local_allele_equivalence_masked_from_raw_trajectories():
    """Stage-2 LOCAL_ALLELE_EQUIVALENCE carries bin-local IBS keys and must never enter raw trajectories."""
    n_samples, n_classes, n_bins, m_per_bin = 4, 6, 5, 4
    n_sites = n_bins * m_per_bin
    rng = np.random.default_rng(7)
    named_alleles = rng.integers(0, 2, size=(n_classes, n_sites), dtype=np.int8)
    # Make classes 0 and 5 IBS-identical in bin 2, distinct elsewhere.
    named_alleles[5, 8:12] = named_alleles[0, 8:12]
    named_alleles[5, 0] = 1 - named_alleles[0, 0]
    named_alleles[5, 16] = 1 - named_alleles[0, 16]

    bins = PaintingBins(
        edges=np.arange(n_bins + 1, dtype=np.int64) * 1000 + 1,
        centers=np.arange(n_bins, dtype=np.float64) * 1000 + 500.0,
        starts=np.arange(n_bins, dtype=np.int64) * m_per_bin,
        stops=np.arange(1, n_bins + 1, dtype=np.int64) * m_per_bin,
        window_index=np.arange(n_bins, dtype=np.int64),
    )
    lkeys = local_allele_keys(named_alleles, bins)
    assert int(lkeys[2, 5]) == 0

    classes_arr = np.zeros((n_samples, 2, n_bins), dtype=np.int32)
    classes_arr[:, 0, :] = 5
    classes_arr[:, 1, :] = 3
    status_arr = np.full((n_samples, 2, n_bins), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8)
    status_arr[0, 0, 2] = int(TrackStatus.LOCAL_ALLELE_EQUIVALENCE)
    classes_arr[0, 0, 2] = int(lkeys[2, 5])
    # Also check POOLED_EQUIVALENCE stays unmasked while BACKGROUND / UNANCHORED are masked.
    status_arr[1, 0, 1] = int(TrackStatus.POOLED_EQUIVALENCE)
    status_arr[2, 1, 0] = int(TrackStatus.BACKGROUND)
    status_arr[3, 0, 4] = int(TrackStatus.UNANCHORED_TRAJECTORY)

    state_classes = prepare.released_state_classes(SimpleNamespace(status=status_arr, classes=classes_arr))
    assert int(state_classes[0, 2, 0]) == -1
    assert_array_equal(state_classes[0, :, 0], [5, 5, -1, 5, 5])
    assert int(state_classes[1, 1, 0]) == 5
    assert int(state_classes[2, 0, 1]) == -1
    assert int(state_classes[3, 4, 0]) == -1

    # Passing through budget_release.class_data -> panel.scan must record zero phantom donor switches.
    comp = PreparedComponent(
        named_alleles=named_alleles,
        bin_sizes=np.full(n_bins, m_per_bin, dtype=np.int64),
        selector_switch_probability=np.full(n_bins - 1, 0.01),
        state_classes=state_classes,
        selector_fallback_bp=np.full(n_bins - 1, 1000.0),
    )
    prep_chr = PreparedChromosome("chr1", 1, (comp,), None, 0.05)
    local, raw, sizes, _ = budget_release.collect([budget_release.class_data(prep_chr)], n_samples)
    ends = np.cumsum(sizes, dtype=np.int64)
    _, dyad, *_ = scan.scan(local, raw, ends)
    assert int(dyad[1, 0, D_DONOR_CHANGES]) == 0
    assert int(dyad[0, 1, D_DONOR_CHANGES]) == 0
    assert int(dyad[1, 0, D_FORCED_EXCHANGES]) == 0


# --------------------------------------------------------------------------- A25-04 & A25-09: junctions + params


def test_a25_04_junctions_keeps_uncalled_founders_distinct_and_handles_empty_bins():
    # Bin 0: all called & distinct; Bin 1: classes 0 & 1 both all -1 (uncalled);
    # Bin 2: classes 0 & 1 partially uncalled with identical called allele (should pool).
    na = np.array(
        [
            [0, 0, 0, -1, -1, -1, -1, 0, 1],
            [1, 1, 1, -1, -1, -1, -1, 0, 1],
            [0, 1, 0, 0, 1, 0, 1, 0, 1],
        ],
        dtype=np.int8,
    )
    na.setflags(write=False)
    bs = np.array([0, 3, 6], dtype=np.int64)
    be = np.array([3, 6, 9], dtype=np.int64)

    j_map = junctions.local_classes(na, bs, be)
    bins = PaintingBins(
        edges=np.array([1, 4, 7, 10], dtype=np.int64),
        centers=np.array([2.0, 5.0, 8.0]),
        starts=bs,
        stops=be,
        window_index=np.array([0, 1, 2], dtype=np.int64),
    )
    p_keys = local_allele_keys(na, bins)[:, :3]

    # Bin 0: all called & distinct; Bin 1: all-uncalled classes stay distinct (A25-04);
    # Bin 2: uncalled -1 acts as wildcard when sharing called alleles with zero opposing calls (D09-20).
    assert_array_equal(j_map[0], [0, 1, 2])
    assert_array_equal(j_map[1], [0, 1, 2])
    assert_array_equal(p_keys[1], [0, 1, 2])
    assert j_map[2, 0] == j_map[2, 1] and j_map[2, 2] == j_map[2, 0]
    # An opposing called allele (0 vs 1) still splits classes even with uncalled -1 wildcards.
    na_opp = np.array([[-1, 0, 1], [-1, 0, 1], [1, 1, 1]], dtype=np.int8)
    j_opp = junctions.local_classes(na_opp, np.array([0], dtype=np.int64), np.array([3], dtype=np.int64))
    assert j_opp[0, 0] == j_opp[0, 1] and j_opp[0, 2] != j_opp[0, 0]

    # Empty bin must keep all classes distinct rather than collapsing to [0, 0, 0].
    j_empty = junctions.local_classes(na, np.array([0, 3, 3], dtype=np.int64), np.array([3, 3, 6], dtype=np.int64))
    assert_array_equal(j_empty[1], [0, 1, 2])

    # Read-only named_alleles hits the declared readonly=True overload with zero undeclared signatures.
    decl = junctions._local_classes.kernel_declaration
    assert {tuple(sig) for sig in junctions._local_classes.signatures}.issubset(set(decl.overloads))


def test_a25_09_preparation_parameters_rejects_nonpositive_markers_per_bin():
    assert PreparationParameters(markers_per_bin=1).markers_per_bin == 1
    for bad in (0, -1, -10, False, True, 2.5):
        with pytest.raises(SettingsError):
            PreparationParameters(markers_per_bin=bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- A25-08: budget_release._calls


def test_a25_08_budget_release_rejects_malformed_edges_and_risks():
    ids = ("s0", "s1", "s2", "s3")
    n = 4
    counts = np.array([[100, 90, 80, 70]], dtype=np.int64)
    summary = (ChromosomeSummaryView("chr1", 1, 1, 100, None, 1.0),)
    axis = regimes.MaterialAxis(("chr1",), (0.0,), (1.0,), 1.0, 1)
    params = PedigreeParameters()

    bad_cases = (
        (np.array([-1, -1, -1, -1]), np.array([[1, 2], [-1, -1], [-1, -1], [-1, -1]])),  # unresolved + edges
        (np.array([0, -1, -1, -1]), np.array([[1, 1], [-1, -1], [-1, -1], [-1, -1]])),  # pair duplicate parent
        (np.array([0, -1, -1, -1]), np.array([[0, 1], [-1, -1], [-1, -1], [-1, -1]])),  # pair self-parent
        (np.array([1, -1, -1, -1]), np.array([[1, -1], [-1, -1], [-1, -1], [-1, -1]])),  # zero + edge
        (np.array([2, -1, -1, -1]), np.array([[1, 2], [-1, -1], [-1, -1], [-1, -1]])),  # single + 2 edges
        (np.array([0, -1, -1, -1]), np.array([[1, -1], [-1, -1], [-1, -1], [-1, -1]])),  # pair + 1 edge
        (np.array([2, -1, -1, -1]), np.array([[9, -1], [-1, -1], [-1, -1], [-1, -1]])),  # OOB parent
    )
    for kind, edges_arr in bad_cases:
        claims = SimpleNamespace(
            kind=kind,
            edges=edges_arr,
            risks=np.full((n, 4), 1e-4),
            second_set=np.zeros((n, n), dtype=bool),
            set_risk=np.ones(n),
            bins=10,
        )
        with pytest.raises(InputError):
            budget_release.assemble(ids, summary, axis, params, claims, counts)

    # Wrong risks shape rejected.
    bad_risks = SimpleNamespace(
        kind=np.array([-1, -1, -1, -1]),
        edges=np.full((n, 2), -1),
        risks=np.full((n, 3), 1e-4),
        second_set=np.zeros((n, n), dtype=bool),
        set_risk=np.ones(n),
        bins=10,
    )
    with pytest.raises(InputError, match="risks"):
        budget_release.assemble(ids, summary, axis, params, bad_risks, counts)


# --------------------------------------------------------------------------- A25-10: chunked has_evidence


def _make_evidence_fixture(n_samples: int, n_bins: int, m_per_bin: int, mode: str):
    n_sites = n_bins * m_per_bin
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 100
    gl = np.full((n_samples, n_sites, 3), 1.0 / 3.0, dtype=np.float64)
    if mode == "early":
        gl[0, 2] = [0.9, 0.08, 0.02]
    elif mode == "late":
        gl[n_samples - 1, n_sites - 1] = [0.05, 0.15, 0.80]
    evidence = ContigEvidence(
        contig="chr1",
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        positions=positions,
        counts=None,
        likelihoods=gl,
        observed=np.ones((n_samples, n_sites), dtype=bool),
        discovery_sites=np.ones(n_sites, dtype=bool),
        founder_excluded=np.zeros(n_samples, dtype=bool),
        site_information=np.ones(n_sites, dtype=np.float64),
        cohort_frequencies=np.full((n_sites, 3), 1.0 / 3.0, dtype=np.float64),
        loo_frequencies=np.full((n_samples, n_sites, 2), 0.25, dtype=np.float32),
        payload_identity="test-a25-10",
    )
    states = PaintingStates(
        positions=positions,
        site_indices=np.arange(n_sites, dtype=np.int64),
        named_alleles=np.zeros((2, n_sites), dtype=np.int8),
        background_frequency=np.full(n_sites, 0.5, dtype=np.float64),
        classes=((0,), (1,)),
    )
    edges = np.arange(0, n_bins + 1, dtype=np.int64) * m_per_bin * 100 + 1
    bins = PaintingBins(
        edges=edges,
        centers=(edges[:-1] + edges[1:]) * 0.5,
        starts=np.arange(n_bins, dtype=np.int64) * m_per_bin,
        stops=np.arange(1, n_bins + 1, dtype=np.int64) * m_per_bin,
        window_index=np.arange(n_bins, dtype=np.int64),
    )
    transitions = PaintingTransitions(
        n_states=3,
        reset=np.full(max(0, n_bins - 1), 0.05, dtype=np.float64),
        destination=np.full(3, 1.0 / 3.0, dtype=np.float64),
        switch_rate=1.0,
        error_share=0.0,
        error_rate=0.0,
    )
    classes = np.zeros((n_samples, 2, n_bins), dtype=np.int32)
    status = np.full((n_samples, 2, n_bins), int(TrackStatus.SINGLETON_NAMED), dtype=np.uint8)
    comp = ComponentPainting(
        states=states,
        bins=bins,
        transitions=transitions,
        local_keys=np.broadcast_to(np.arange(3, dtype=np.int32), (n_bins, 3)).copy(),
        eligible=np.ones(n_samples, dtype=bool),
        labels=classes.copy(),
        classes=classes,
        status=status,
        direct=np.ones((n_samples, 2, n_bins), dtype=bool),
        member_ids=np.zeros((n_samples, 2, n_bins), dtype=np.int32),
        member_sets=((0,),),
        switch_counts=np.zeros(n_samples, dtype=np.int64),
    )
    painting = Painting(
        contig="chr1",
        sample_ids=evidence.sample_ids,
        components=(comp,),
        label_continuity=(),
        parameters=PaintingParameters(read_classes=1),
        robustness_epsilon=0.01,
        emission_divisor=1.0,
        path_divisor=1.0,
    )
    return painting, evidence, ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0)


def test_a25_10_chunked_has_evidence_parity_and_bounded_memory():
    # Span multiple 256-site chunks (600 selected markers).
    for mode, expect_present in (("uniform", False), ("early", True), ("late", True)):
        painting, evidence, cmap = _make_evidence_fixture(4, 150, 4, mode)
        res = prepare.prepare_chromosome(painting, evidence, cmap, PreparationParameters(markers_per_bin=4))
        if expect_present:
            assert len(res.components) == 1 and res.omitted_reason is None
        else:
            assert res.components == () and res.omitted_reason == prepare.OMITTED

    # Peak RAM check on N=60, M_sel=4,000 (~58 MB full gather+mix vs <4 MB chunked).
    painting, evidence, cmap = _make_evidence_fixture(60, 1000, 4, "early")
    # Warm Numba kernels first so tracemalloc measures only data buffers.
    _ = prepare.prepare_chromosome(painting, evidence, cmap, PreparationParameters(markers_per_bin=4))
    tracemalloc.start()
    res = prepare.prepare_chromosome(painting, evidence, cmap, PreparationParameters(markers_per_bin=4))
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(res.components) == 1
    # Full [60, 4000, 3] float64 raw_gl + gl + bg would exceed 17 MB; 256-site chunk stays well under 8 MB.
    assert peak_bytes < 8_000_000, f"chunked has_evidence peaked at {peak_bytes / 1e6:.2f} MB"


# --------------------------------------------------------------------------- A26-01: hemizygous (a, -1) masking


def test_a26_01_hemizygous_tracks_masked_across_resolution_directional_and_predict():
    # 5 samples, 10 bins in 1 component. Sample 0 has hemizygous (a, -1) tracks switching every bin;
    # sample 1 carries private allele 7 across all 10 bins; sample 0 also carries allele 7 hemizygously at bin 0.
    n, b = 5, 10
    raw = np.zeros((n, b, 2), dtype=np.int16)
    raw[1, :, :] = [7, 2]
    raw[2, :, :] = [2, 3]
    raw[3, :, :] = [3, 4]
    raw[4, :, :] = [4, 2]
    # Clean reference where sample 0 is completely missing (-1, -1).
    raw_clean = raw.copy()
    raw_clean[0, :, :] = -1
    # Hemizygous variant where sample 0 has (7, -1), (8, -1), (9, -1), ... switching at every bin.
    raw_hemi = raw_clean.copy()
    for t in range(b):
        raw_hemi[0, t, 0] = 7 + (t % 3)
        raw_hemi[0, t, 1] = -1

    sizes = np.array([b], dtype=np.int64)
    ends = np.array([b], dtype=np.int64)

    # 1. preprocessing.boundaries & reduced must NOT inflate reduced bins on hemizygous switches.
    pos_clean, lens_clean = preprocessing.boundaries(raw_clean, raw_clean, sizes)
    pos_hemi, lens_hemi = preprocessing.boundaries(raw_hemi, raw_hemi, sizes)
    assert_array_equal(pos_hemi, pos_clean)
    assert_array_equal(lens_hemi, lens_clean)
    assert int(lens_hemi[0]) == 1

    # 2. directional.error_rates & observations must NOT count hemizygous alleles.
    er_clean = directional.error_rates(raw_clean, ends)
    er_hemi = directional.error_rates(raw_hemi, ends)
    assert_allclose(er_hemi, er_clean, rtol=RTOL, atol=ATOL)
    assert er_hemi[1, ER_PRIVATE] == er_clean[1, ER_PRIVATE]
    obs_clean = directional.observations(raw_clean)
    obs_hemi = directional.observations(raw_hemi)
    assert_array_equal(obs_hemi[:, :8], obs_clean[:, :8])
    assert int(obs_hemi[0, 7]) == 1  # only sample 1 (diploid), not sample 0's hemizygous (7, -1)

    # 3. panel.predict matches masked reference identically and does not mutate caller inputs.
    raw_hemi_snap = raw_hemi.copy()
    curves, models = model_data.tables(), model_data.models()
    claims_clean = budget.predict(raw_clean, raw_clean, sizes, 1, curves=curves, model=models)
    claims_hemi = budget.predict(raw_hemi, raw_hemi, sizes, 1, curves=curves, model=models)
    assert_array_equal(raw_hemi, raw_hemi_snap)
    assert claims_hemi.bins == claims_clean.bins
    assert_array_equal(claims_hemi.kind, claims_clean.kind)
    assert_array_equal(claims_hemi.edges, claims_clean.edges)
    assert_allclose(claims_hemi.risks, claims_clean.risks, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- A26-02, 03, 07: RLE exact parity


def _ref_scan_scalar(local: np.ndarray, raw: np.ndarray, ends: np.ndarray):
    """Independent scalar O(N^2 B + N^3 B) reference for panel.scan."""
    n, bins, _ = local.shape
    pair = np.full((n, 2), -1, np.int32)
    best = np.full(n, 2.0)
    second_best = np.full(n, 2.0)
    containing = np.full((n, n), 2.0)
    residual = np.full((n, n), bins, np.int32)
    callable_bins = np.full((n, n), bins, np.int32)
    overlap = np.zeros(n)
    mismatch = np.zeros(n)
    dyad = np.zeros((n, n, 8), np.int32)
    for c in range(n):
        m0 = np.zeros((n, bins), dtype=np.bool_)
        m1 = np.zeros((n, bins), dtype=np.bool_)
        m2 = np.zeros((n, bins), dtype=np.bool_)
        for p in range(n):
            if c == p:
                continue
            lo = 0
            d_long = 0
            for hi in ends:
                old = -1
                pa, pb = -1, -1
                run = 0
                for k in range(int(lo), int(hi)):
                    x, y = int(local[c, k, 0]), int(local[c, k, 1])
                    a, d0 = int(local[p, k, 0]), int(local[p, k, 1])
                    if min(x, y, a, d0) < 0:
                        continue
                    l = x == a or x == d0
                    r = y == a or y == d0
                    m0[p, k] = True
                    m1[p, k] = l
                    m2[p, k] = r
                    dyad[c, p, D_KNOWN] += 1
                    dyad[c, p, D_IDENTICAL] += int((x == a and y == d0) or (y == a and x == d0))
                    dyad[c, p, D_DONOR_HOMO] += int(a == d0)
                    dyad[c, p, D_EXPOSED] += int(l != r)
                    if l or r:
                        run = max(0, run - 4)
                    else:
                        run += 1
                        dyad[c, p, D_INCOMPATIBLE] += 1
                        if run > d_long:
                            d_long = run
                    u, v = int(raw[p, k, 0]), int(raw[p, k, 1])
                    sa, sb = min(u, v), max(u, v)
                    if sa != pa or sb != pb:
                        if pa >= 0:
                            dyad[c, p, D_DONOR_CHANGES] += 1
                        old = -1
                        pa, pb = sa, sb
                    if a != d0 and l != r:
                        h0 = x if l else y
                        hit = u if h0 == a else v
                        if old >= 0 and hit != old:
                            dyad[c, p, D_FORCED_EXCHANGES] += 1
                        old = hit
                lo = int(hi)
            dyad[c, p, D_LONGEST_TRACT] = min(int(dyad[c, p, D_INCOMPATIBLE]), d_long)
        seen = np.zeros(n, dtype=np.bool_)
        for p in range(n):
            if p == c:
                continue
            for q in range(p):
                if q == c:
                    continue
                known = int(np.sum(m0[p] & m0[q]))
                if known == 0:
                    continue
                correct = int(np.sum((m1[p] & m2[q]) | (m2[p] & m1[q])))
                seen[p] = seen[q] = True
                mis = max(0, known - correct - int(dyad[c, p, D_LONGEST_TRACT]) - int(dyad[c, q, D_LONGEST_TRACT]))
                residual[c, p] = min(int(residual[c, p]), mis)
                residual[c, q] = min(int(residual[c, q]), mis)
                callable_bins[c, p] = min(int(callable_bins[c, p]), known)
                callable_bins[c, q] = min(int(callable_bins[c, q]), known)
                rate = (known - correct + 0.5) / (known + 1.0)
                if rate < best[c]:
                    second_best[c] = best[c]
                    best[c] = rate
                    overlap[c] = known / bins
                    mismatch[c] = (known - correct) / known
                    pair[c, 0], pair[c, 1] = p, q
                elif rate < second_best[c]:
                    second_best[c] = rate
                containing[c, p] = min(containing[c, p], rate)
                containing[c, q] = min(containing[c, q], rate)
        for p in range(n):
            if not seen[p]:
                residual[c, p] = 0
                callable_bins[c, p] = 0
        if second_best[c] >= 2.0 or best[c] == second_best[c]:
            pair[c, 0] = pair[c, 1] = -1
            overlap[c] = mismatch[c] = 0.0
    return pair, dyad, best, second_best, containing, mismatch, overlap, residual, callable_bins


def _ref_second_profile_scalar(raw: np.ndarray, ends: np.ndarray, child: int, anchor: int):
    """Independent scalar reference for second.profile."""
    n = len(raw)
    coverage = np.zeros(n, np.int64)
    conflicts = np.zeros(n, np.int64)
    worst = np.zeros(n, np.int64)
    worst_cov = np.zeros(n, np.int64)
    for j in range(n):
        if j == child or j == anchor:
            continue
        start = 0
        for end in ends:
            comp_cov = count = 0
            for i in range(int(start), int(end)):
                x, y = int(raw[child, i, 0]), int(raw[child, i, 1])
                a, b0 = int(raw[anchor, i, 0]), int(raw[anchor, i, 1])
                u, v = int(raw[j, i, 0]), int(raw[j, i, 1])
                if min(x, y, a, b0, u, v) < 0:
                    continue
                left = x == a or x == b0
                right = y == a or y == b0
                if not (left or right):
                    continue
                comp_cov += 1
                if not ((left and (y == u or y == v)) or (right and (x == u or x == v))):
                    count += 1
            coverage[j] += comp_cov
            conflicts[j] += count
            if count > worst[j] or (count == worst[j] and count > 0 and comp_cov > worst_cov[j]):
                worst[j] = count
                worst_cov[j] = comp_cov
            start = int(end)
    return coverage, conflicts, worst, worst_cov


def test_a26_02_03_07_rle_kernels_match_scalar_reference_bit_for_bit():
    rng = np.random.default_rng(44501)
    n, b = 22, 135
    # Include multiple components across 64-bit word boundaries (64, 128) and track swaps + missing tracts.
    raw = np.empty((n, b, 2), dtype=np.int16)
    for i in range(n):
        pos = 0
        while pos < b:
            run_len = int(rng.integers(1, 14))
            val = rng.integers(0, 8, size=2, dtype=np.int16)
            if rng.random() < 0.12:
                val[:] = -1
            raw[i, pos : min(b, pos + run_len)] = val
            pos += run_len
    local = np.where(raw >= 0, raw % 5, -1).astype(np.int16)
    sizes = np.array([40, 35, 60], dtype=np.int64)
    local_r, raw_r, sizes_r = preprocessing.reduced(local, raw, sizes)
    ends = np.cumsum(sizes_r, dtype=np.int64)
    b_r = raw_r.shape[1]

    # 1. scan.scan RLE vs scalar reference.
    got_scan = scan.scan(local_r, raw_r, ends)
    ref_scan = _ref_scan_scalar(local_r, raw_r, ends)
    for idx, (got, ref) in enumerate(zip(got_scan, ref_scan, strict=True)):
        if got.dtype.kind in "iu":
            assert_array_equal(got, ref, err_msg=f"panel.scan discrete output {idx} mismatch")
        else:
            assert_allclose(got, ref, rtol=RTOL, atol=ATOL, err_msg=f"panel.scan float output {idx} mismatch")

    # 2. directional._absence_core RLE + bitset + suffix_max early-exit vs direct _observe_into + predict_one loop.
    d = got_scan[1]
    er = directional.error_rates(raw_r, ends)
    counts = directional.observations(raw_r)
    stats = er.sum(axis=0) / n
    edges = np.full((n, 2), -1, dtype=np.int32)
    edges[10:, 0] = 0
    edges[10:, 1] = 1
    b2, t2 = model_data.models()[3][2], model_data.models()[3][3]
    got_abs = directional._absence_core(d, raw_r, ends, edges, b2, t2, er)

    # Independent reference using _observe_into + predict_one.
    rates_mat = np.full((n, n), 2.0)
    for i in range(n):
        for j in range(n):
            if i != j:
                rates_mat[i, j] = (d[i, j, D_INCOMPATIBLE] / b_r + 1.0 / b_r) / (d[i, j, D_KNOWN] / b_r + 1.0 / b_r)
    med = np.array([np.median(np.delete(rates_mat[i], i)) for i in range(n)])
    s_rates = np.sort(rates_mat, axis=1)
    best_r, second_r = s_rates[:, 0], s_rates[:, 1]
    uncertainty = 100.0 * stats[1] + 40.0 * stats[3] + 3.0 * np.exp(-stats[2] * b_r / 8.0)
    ref_abs = np.full(n, -100.0)
    buf = np.empty(47)
    for ci in range(n):
        if edges[ci, 0] >= 0:
            continue
        cands = [j for j in range(n) if j != ci and edges[j, 0] != ci and edges[j, 1] != ci]
        if not cands:
            continue
        vis = min(d[ci, j, D_KNOWN] / b_r for j in cands)
        conf = min(d[ci, j, D_INCOMPATIBLE] / b_r for j in cands)
        if min(vis, conf) <= 0.0:
            continue
        cred = -np.expm1(-conf / 0.035) * er[ci, 4] * vis
        if cred <= 0.0:
            continue
        worst = -100.0
        for j in cands:
            directional._observe_into(d, raw_r, ends, er, counts, stats, ci, j, buf)
            buf[41] = med[ci]
            buf[42] = med[j]
            buf[43] = second_r[ci] if best_r[ci] == rates_mat[ci, j] else best_r[ci]
            buf[44] = second_r[j] if best_r[j] == rates_mat[j, ci] else best_r[j]
            worst = max(worst, float(directional.predict_one(buf, b2, t2)))
        ref_abs[ci] = max(-100.0, -worst - uncertainty + np.log(cred))
    assert_allclose(got_abs, ref_abs, rtol=RTOL, atol=ATOL)

    # 3. second_set.profile & _profile_par RLE vs scalar reference, plus batch >=16 path parity.
    for child, anchor in ((0, 1), (5, 2), (18, 3)):
        p_ser = second_set.profile(raw_r, ends, child, np.int32(anchor))
        p_par = second_set._profile_par(raw_r, ends, child, np.int32(anchor))
        p_ref = _ref_second_profile_scalar(raw_r, ends, child, anchor)
        for arr_s, arr_p, arr_r in zip(p_ser, p_par, p_ref, strict=True):
            assert_array_equal(arr_s, arr_r)
            assert_array_equal(arr_p, arr_r)

    # Batch path (m_targets == 17 >= 16) vs single-target path (< 16).
    kind_17 = np.full(n, -1, dtype=np.int32)
    kind_17[:17] = 3
    kind_17[17:20] = 0
    edges_17 = np.full((n, 2), -1, dtype=np.int32)
    for i in range(17):
        edges_17[i, 0] = 17 + (i % 3)
    for i in range(17, 20):
        edges_17[i, 0] = 20
        edges_17[i, 1] = 21
    exp_zero = (0.0, 0.0, 0.0, np.zeros(n))
    mem_batch, sc_batch = second_set._propose_core(d, b_r, raw_r, ends, kind_17, edges_17, exp_zero)
    for target in (0, 7, 16):
        kind_one = kind_17.copy()
        kind_one[:17] = -1
        kind_one[target] = 3
        mem_one, sc_one = second_set._propose_core(d, b_r, raw_r, ends, kind_one, edges_17, exp_zero)
        assert_array_equal(mem_batch[target], mem_one[target])
        assert_allclose(sc_batch[target], sc_one[target], rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- A27-03, A27-15, A25-16: records.py


def test_a27_03_derived_cache_respects_editable_sources_and_contig_inode_replacement(tmp_path, monkeypatch):
    root = tmp_path / "ckpt"
    store = CheckpointStore(root)
    store.bind_layout()
    policy = NumericalPolicy.current()
    params = PedigreeParameters()
    manifest = {
        "sample_ids": ["s0", "s1", "s2", "s3"],
        "contigs": ["chr1"],
        "analysis": {"included_contigs": ["chr1"], "excluded_contigs": []},
        "numerical_policy": to_payload(policy),
        "ties": {"reverse": False, "keep": []},
        "parameters": {"pedigree": to_payload(params)},
    }
    store.bind_manifest("run", manifest)

    def _seed(st: CheckpointStore, tag: str, replace_contig: bool):
        cpath = Path(st.contig("chr1").path)
        cfile = (
            CheckpointFile(tmp_path / f"chr1_{tag}.ckpt", kind="contig", name="chr1")
            if replace_contig
            else st.contig("chr1")
        )
        ev_id, p_id, m_id = f"ev-{tag}", f"paint-{tag}", f"map-{tag}"
        prep_id = prepare_stage.derivation(
            params.preparation,
            dict(painting=p_id, evidence=ev_id, genetic_map=m_id),
            reverse=False,
            numerical_policy=policy,
        )
        publish(cfile, "evidence", ev_id, {"schema": 6})
        publish(cfile, "painting/refit_reference", p_id, {"schema": ReferenceProjection.schema})
        publish(
            cfile,
            prepare_stage.KEY,
            prep_id,
            {
                "schema": 10,
                "contig": "chr1",
                "component_count": 0,
                "components": [],
                "omitted_reason": prepare.OMITTED,
                "configured_morgans": 1.0,
                "layout": [],
            },
        )
        if replace_contig:
            os.replace(tmp_path / f"chr1_{tag}.ckpt", cpath)
            st = CheckpointStore(st.root)
        return st, {"chr1": (p_id, ev_id, m_id)}

    store, causes1 = _seed(store, "v1", replace_contig=False)
    current = [causes1]
    code_ver = [1]
    monkeypatch.setattr(records, "contig_causes", lambda s, m: current[0])
    monkeypatch.setattr(
        records,
        "code_dependency_identity",
        lambda mods, **kw: source_identity.CodeIdentity(f"code-v{code_ver[0]}", tuple(mods)),
    )
    records._DERIVED.clear()

    b1 = records.bound_inputs(store, manifest)
    id_v1 = b1.identity
    empty_claims = budget.predict(
        np.empty((4, 0, 2), np.int16),
        np.empty((4, 0, 2), np.int16),
        np.empty(0, np.int64),
        0,
        curves=model_data.tables(),
        model=model_data.models(),
    )
    prod1 = budget_release.assemble(
        b1.sample_ids, b1.summary, b1.axis, b1.parameters, empty_claims, (), bins=0
    )
    publish(store.run, records.PRODUCT, id_v1, codec.PedigreeAdapter().encode(prod1))

    # (a) Editable sources (_SOURCES_FIXED=False): changing code digest must immediately reflect in result_reader.
    monkeypatch.setattr(source_identity, "_SOURCES_FIXED", False)
    r_v1 = records.result_reader(store, manifest, product="pedigree")
    assert r_v1 is not None and r_v1.identity == id_v1
    code_ver[0] = 2
    id_v2 = records.bound_inputs(store, manifest).identity
    r_v2 = records.result_reader(store, manifest, product="pedigree")
    assert id_v2 != id_v1
    assert r_v2 is not None and r_v2.identity == id_v2

    # (b) Fixed sources (_SOURCES_FIXED=True): replacing chr1.ckpt (new inode, untouched run.ckpt inode) invalidates.
    code_ver[0] = 1
    monkeypatch.setattr(source_identity, "_SOURCES_FIXED", True)
    r_fixed_1 = records.result_reader(store, manifest, product="pedigree")
    assert r_fixed_1 is not None and r_fixed_1.identity == id_v1

    run_ino_before = os.stat(store.run.path).st_ino
    chr1_ino_before = os.stat(store.contig("chr1").path).st_ino
    store, causes2 = _seed(store, "v2", replace_contig=True)
    assert os.stat(store.run.path).st_ino == run_ino_before
    assert os.stat(store.contig("chr1").path).st_ino != chr1_ino_before
    current[0] = causes2
    id_new = records.bound_inputs(store, manifest).identity
    assert id_new != id_v1
    r_fixed_2 = records.result_reader(store, manifest, product="pedigree")
    assert r_fixed_2 is not None and r_fixed_2.identity == id_new
    records._DERIVED.clear()


def test_a27_15_and_a25_16_pedigree_ties_fast_decode_and_legacy_manifest_compat():
    # A27-15: pedigree_ties reader requests only ("schema",) and decodes TieCounts(()) without full Pedigree.
    rdr = records.Reader("id-1", product="pedigree_ties")
    assert rdr.items == ("schema",)
    assert rdr.decode({"schema": codec.PedigreeAdapter.schema}) == TieCounts(())

    # A25-16: legacy 4.44 manifest payload containing retired parameter groups deserializes cleanly via run_parameters.
    legacy_manifest = {
        "ties": {"reverse": True},
        "parameters": {
            "pedigree": {
                **to_payload(PedigreeParameters()),
                "scoring": {"null_prior_samples": 1.0},
                "panel": {"max_pairs_per_child": 256},
                "exposure": {"minimum_exposed_units": 2.0},
                "direction": {"window_morgans": 1.0},
                "selection": {"state_priors": [0.5, 0.25, 0.25]},
                "release": {"minimum_informative_units": 2.0},
                "exclusion": {"alpha": 0.01},
                "family_transmission": {"minimum_witnesses": 2},
                "map_scale": {"mode": "veto"},
                "resampling": {"bootstrap_replicates": 40},
                "relationship": {"isolated_error": 0.01},
                "material": {
                    "unit_morgans": 1.0,
                    "tail_morgans": 0.5,
                    "switch_clip": 0.499999,
                    "assessable_morgans": 5.0,
                    "standard_morgans": 12.0,
                    "low_bootstrap": 0.95,
                    "low_leave_one_out": 1.0,
                },
                "order": {
                    "burn_in_sweeps": 50,
                    "resample_sweeps": 100,
                    "full_sweeps": 400,
                    "cancellation_guard": 1e-3,
                    "refresh_sweeps": 50,
                },
            }
        },
    }
    parsed = records.run_parameters(legacy_manifest)
    assert parsed.reverse_conventions is True
    assert parsed.material.unit_morgans == 1.0
    assert parsed.preparation.markers_per_bin == 10


# --------------------------------------------------------------------------- A27-02 & A27-12: decision.py


def test_a27_02_lazy_parent_only_observed_counts_stops_early_and_breaks_ties(monkeypatch):
    # 6 samples, 3 contigs. Parents in pairs are {1, 3} and {2, 4}.
    # D09-29: canonical_ranks sums genome-wide observed sites across all contigs first,
    # then breaks ties contig-by-contig; _observed_counts_for_parents still reads only parent row spans.
    matrix = {
        "c0": np.array([10, 100, 50, 80, 50, 20], dtype=np.int64),
        "c1": np.array([10, 40, 70, 40, 90, 20], dtype=np.int64),
        "c2": np.array([10, 10, 10, 10, 10, 10], dtype=np.int64),
    }
    opened: list[str] = []
    rows_read: list[tuple[str, tuple[int, int] | None]] = []

    from contextlib import contextmanager

    class _FakeObs:
        def __init__(self, cname: str):
            self.cname = cname
            self.shape = (6, 100)

    @contextmanager
    def fake_open_arrays(file, names, *, expected_identity):
        opened.append(file.label)
        yield {"observed": _FakeObs(file.label)}

    def fake_observation_counts(obs, axis=1, *, rows=None):
        rows_read.append((obs.cname, rows))
        lo, hi = (0, 6) if rows is None else rows
        return matrix[obs.cname][lo:hi]

    from haplotype_reconstruction.stages.evidence import records as ev_records

    monkeypatch.setattr(ev_records, "open_arrays", fake_open_arrays)
    monkeypatch.setattr(decision, "observation_counts", fake_observation_counts)

    fake_store = SimpleNamespace(contig=lambda name: SimpleNamespace(label=name))
    bound = SimpleNamespace(
        sample_ids=("s0", "s1", "s2", "s3", "s4", "s5"),
        dependencies=SimpleNamespace(evidence=(("c0", "e0"), ("c1", "e1"), ("c2", "e2"))),
    )
    pairs = {(1, 3), (2, 4)}
    gen = decision._observed_counts_for_parents(fake_store, bound, (1, 2, 3, 4))
    ranks_lazy = slots.canonical_ranks(gen, bound.sample_ids, pairs)
    ranks_full = slots.canonical_ranks([matrix["c0"], matrix["c1"], matrix["c2"]], bound.sample_ids, pairs)

    assert opened == ["c0", "c1", "c2"], f"expected all contigs summed for genome-wide totals, got {opened}"
    # Adjacent parent indices (1..4) coalesce into one span (1, 5) per contig; samples 0 and 5 are never read.
    assert rows_read == [("c0", (1, 5)), ("c1", (1, 5)), ("c2", (1, 5))]
    for a, b in pairs:
        assert (ranks_lazy[a] < ranks_lazy[b]) == (ranks_full[a] < ranks_full[b])


def test_a27_12_decision_resumed_validates_gather_inputs(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path / "checkpoints")
    store.bind_layout()
    manifest = {"sample_ids": ["s0", "s1", "s2", "s3"]}
    store.bind_manifest("run", manifest)
    bound = SimpleNamespace(
        dependencies=SimpleNamespace(prepared=(("chr1", "prep-real"),)),
    )
    monkeypatch.setattr(decision, "published_identity", lambda *a, **k: "ped-id-real")
    monkeypatch.setattr(decision, "bound_inputs", lambda *a, **k: bound)

    # Matching args succeed without recomputing.
    receipt = decision.run_stored(
        store.root,
        manifest,
        prepared=(prepare_stage.PreparedReference("chr1", "prep-real", None),),
    )
    assert receipt[next(iter(receipt))] == "ped-id-real"

    # Mismatched prepared must raise InputError even on resume.
    with pytest.raises(InputError, match="prepared contig axis"):
        decision.run_stored(
            store.root,
            manifest,
            prepared=(prepare_stage.PreparedReference("chr1", "BOGUS", None),),
        )


# ---------------------------------------------------------------------- A27-08..11 & M-S03: stage invariants & fossils


def test_a27_09_and_a27_10_codec_narrow_int_overflow_and_descendant_second_set():
    ids = ("a", "b", "x", "y", "z")
    kinds = np.array([1, -1, 0, 2, 3], dtype=np.int32)
    edges_arr = np.array([[-1, -1], [-1, -1], [0, 1], [0, -1], [1, -1]], dtype=np.int32)
    risk = np.ones((5, 4))
    risk[[0, 2, 3, 4], [1, 0, 2, 3]] = budget.RELEASE_ERROR / 4
    ss = np.zeros((5, 5), dtype=np.bool_)
    ss[4, [0, 2]] = True
    sr = np.ones(5)
    sr[4] = budget.RELEASE_ERROR / 2
    claims = SimpleNamespace(kind=kinds, edges=edges_arr, risks=risk, second_set=ss, set_risk=sr)
    summary = (ChromosomeSummaryView("one", 1, 1, 6, None, 1.0),)
    axis = regimes.MaterialAxis(("one",), (0.0,), (1.0,), 1.0, 1)
    obs_counts = np.array([[12, 15, 13, 10, 11]])
    product = budget_release.assemble(ids, summary, axis, PedigreeParameters(), claims, obs_counts)

    # A27-09: out-of-order narrow int8 children (100, 0) must NOT pass due to int8 wraparound (2*100 = -56 < 0).
    n_big = 105
    big_ids = tuple(f"s{i}" for i in range(n_big))
    big_kinds = np.full(n_big, -1, dtype=np.int32)
    big_kinds[0] = 2
    big_kinds[100] = 2
    big_edges_arr = np.full((n_big, 2), -1, dtype=np.int32)
    big_edges_arr[0, 0] = 1
    big_edges_arr[100, 0] = 2
    big_risks = np.ones((n_big, 4))
    big_risks[[0, 100], 2] = budget.RELEASE_ERROR / 4
    big_claims = SimpleNamespace(
        kind=big_kinds,
        edges=big_edges_arr,
        risks=big_risks,
        second_set=np.zeros((n_big, n_big), dtype=np.bool_),
        set_risk=np.ones(n_big),
    )
    big_prod = budget_release.assemble(big_ids, summary, axis, PedigreeParameters(), big_claims, ())
    bad_edges = ParentEdges(
        big_ids,
        np.array([2, 1], dtype=np.int8),
        np.array([100, 0], dtype=np.int8),
        np.array([0, 0], dtype=np.int8),
        big_prod.edges.observed_parent_minimum,
        big_prod.edges.observed_parent_maximum,
    )
    with pytest.raises(InputError, match="child/slot order"):
        codec.PedigreeAdapter().encode(replace(big_prod, edges=bad_edges))

    # A27-10: second_parent_set containing a child/descendant of sample must be rejected.
    # Build DAG where 4 -> 3 (4 is parent of 3) and 4 has anchor 1 with candidate set (0, 3) -> cycle 4 -> 3 -> 4!
    k_cyc = np.array([1, -1, 0, 2, 3], dtype=np.int32)
    e_cyc = np.array([[-1, -1], [-1, -1], [0, 1], [4, -1], [1, -1]], dtype=np.int32)
    ss_cyc = np.zeros((5, 5), dtype=np.bool_)
    ss_cyc[4, [0, 3]] = True
    c_cyc = SimpleNamespace(kind=k_cyc, edges=e_cyc, risks=risk, second_set=ss_cyc, set_risk=sr)
    p_cyc = budget_release.assemble(ids, summary, axis, PedigreeParameters(), c_cyc, obs_counts)
    with pytest.raises(InputError, match="descendant"):
        codec.PedigreeAdapter().encode(p_cyc)

    # Original valid product encodes cleanly.
    assert codec.PedigreeAdapter().encode(product)["schema"] == 16


def test_a27_11_model_data_rejects_cyclic_trees_and_float_schema_metadata():
    tree_key, expected_n, expected_names = model_data._MODEL_SCHEMAS["j_pair.npz"]
    valid_meta = {
        "base": np.float64(0.0),
        "schema_version": np.int64(MODEL_SCHEMA_VERSION),
        "n_features": np.int64(expected_n),
        "feature_names": np.array(expected_names),
    }

    # 2-cycle: node 0 -> (1, 1), node 1 -> (0, 0).
    cyclic = np.array([[[0.0, 0.5, 1.0, 1.0], [0.0, 0.2, 0.0, 0.0]]], dtype=np.float64)
    with pytest.raises(InputError, match="cycle"):
        model_data._validate_npz("j_pair.npz", {**valid_meta, tree_key: cyclic}, strict_schema=True)

    # Self-loop: node 0 -> (0, 1).
    self_loop = np.array([[[0.0, 0.5, 0.0, 1.0], [-1.0, 0.1, -1.0, -1.0]]], dtype=np.float64)
    with pytest.raises(InputError, match="cycle"):
        model_data._validate_npz("j_pair.npz", {**valid_meta, tree_key: self_loop}, strict_schema=True)

    # Valid non-topological acyclic tree (node 0 -> (2, 1), node 2 -> (1, 1), node 1 leaf) is accepted.
    acyclic_non_topo = np.array(
        [[[0.0, 0.5, 2.0, 1.0], [-1.0, 0.1, -1.0, -1.0], [1.0, 0.3, 1.0, 1.0]]], dtype=np.float64
    )
    model_data._validate_npz("j_pair.npz", {**valid_meta, tree_key: acyclic_non_topo}, strict_schema=True)

    # Float schema_version / n_features must be rejected instead of silently truncated.
    leaf = np.array([[[-1.0, 0.0, -1.0, -1.0]]], dtype=np.float64)
    with pytest.raises(InputError, match="integer"):
        model_data._validate_npz(
            "j_pair.npz", {**valid_meta, tree_key: leaf, "schema_version": np.float64(2.9)}, strict_schema=True
        )
    with pytest.raises(InputError, match="integer"):
        model_data._validate_npz(
            "j_pair.npz", {**valid_meta, tree_key: leaf, "n_features": np.float64(expected_n + 0.7)}, strict_schema=True
        )


def test_a27_08_pipeline_start_declares_refit_reference_and_scale_inputs(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path / "checkpoints")
    store.bind_layout()
    cmap = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=2.0)
    maps = GeneticMapSet({"chr1": cmap}, default_rate_cm_per_mb=2.0)
    manifest = {
        "sample_ids": ["s0", "s1", "s2", "s3"],
        "contigs": ["chr1"],
        "analysis_contigs": {"included": ["chr1"], "excluded": []},
        "numerical_policy": to_payload(NumericalPolicy.current()),
        "ties": {"reverse": False},
        "parameters": {"pedigree": to_payload(PedigreeParameters())},
        "map_identities": {},
    }
    store.bind_manifest("run", manifest)
    monkeypatch.setattr(tasks, "working_maps", lambda s, m, ms: ms)
    monkeypatch.setattr(tasks, "map_identity", lambda s, m, c: json_digest(maps.identity(c)))

    from haplotype_reconstruction.stages.framework import RecordKey

    exp = tasks.pipeline_start(str(tmp_path / "checkpoints"), maps, manifest, maximum_cores=2)
    by_unit = {t.key.unit: t for t in exp.subtasks}
    assert set(by_unit) == {"prepare"}
    assert set(by_unit["prepare"].inputs) == {
        RecordKey("chr1", "painting/refit_reference"),
        RecordKey("chr1", "evidence"),
    }


def test_ms03_pre_442_pedigree_fossils_and_dead_helpers_removed():
    pkg = Path(prepare.__file__).parent
    for deleted in (
        "workspace_parameters.py",
        "decision_parameters.py",
        "order_parameters.py",
        "relationship_parameters.py",
        "scoring_parameters.py",
        "exclusion_parameters.py",
        "family_transmission_parameters.py",
        "numerical_parameters.py",
        "blocks.py",
        "map_scale.py",
        "map_scale_chains.py",
        "map_scale_frames.py",
        "map_scale_kernels.py",
        "map_scale_operators.py",
        "map_scale_parameters.py",
        "map_scale_reads.py",
    ):
        assert not (pkg / deleted).exists(), f"dead pre-4.42 / map_scale fossil still present: {deleted}"

    # Trimmed modules no longer expose retired pre-4.42 / map_scale symbols.
    assert not hasattr(prepare, "path_correlation")
    assert not hasattr(prepare, "scalar_emissions")
    assert not hasattr(regimes, "material_choice")
    assert not hasattr(regimes, "rescaled")
    assert not hasattr(regimes, "reference_regime")
    assert not hasattr(slots, "orient_edges")
    mat = material_parameters.MaterialParameters()
    for dead_field in ("assessable_morgans", "standard_morgans", "low_bootstrap", "low_leave_one_out"):
        assert not hasattr(mat, dead_field)
    for dead_helper in ("pair_table", "forests", "upstream", "_cached_pair_table", "_cached_forests"):
        assert not hasattr(model_data, dead_helper)
    assert not hasattr(decision, "task_stored")


def test_adv3_03_pedigree_derived_cache_keys_causes_location_and_inplace_writes(tmp_path, monkeypatch):
    """ADV3-03: pedigree records._DERIVED keys on causes, store.location, and file stat stamps (in-place put)."""
    from haplotype_reconstruction.store.namespace import StoreLocation

    store = CheckpointStore(tmp_path / "ckpt")
    store.run.put(records.PRODUCT, {"schema": codec.PedigreeAdapter.schema})
    store.contig("chr1").put("evidence", {"schema": 1, "tag": "v1"})
    manifest = {
        "contigs": ("chr1",),
        "sample_ids": ("s0", "s1", "s2", "s3"),
        "ties": {"reverse": False, "keep": ()},
        "numerical_policy": to_payload(NumericalPolicy.current()),
        "parameters": {"pedigree": {}},
    }
    tag = ["v1"]
    calls: list[object] = []

    def fake_bound(st, mf, *, causes=None):
        calls.append((getattr(st, "location", None), causes, tag[0]))
        ns = None if getattr(st, "location", None) is None else st.location.namespace
        return SimpleNamespace(identity=f"id:{ns}:{causes}:{tag[0]}")

    monkeypatch.setattr(source_identity, "_SOURCES_FIXED", True)
    monkeypatch.setattr(records, "bound_inputs", fake_bound)
    records._DERIVED.clear()
    try:
        # 1. Distinct `causes` arguments must not alias in _DERIVED.
        r1 = records.result_reader(store, manifest, product="pedigree", causes={"chr1": ("p1", "e1", "m1")})
        r2 = records.result_reader(store, manifest, product="pedigree", causes={"chr1": ("p2", "e2", "m2")})
        assert r1 is not None and r2 is not None and r1.identity != r2.identity
        assert len(calls) == 2
        # Repeat with identical causes hits cache.
        r1_hit = records.result_reader(store, manifest, product="pedigree", causes={"chr1": ("p1", "e1", "m1")})
        assert r1_hit == r1 and len(calls) == 2

        # 2. In-place CheckpointFile.put on chr1 (same st_ino!) invalidates _DERIVED immediately.
        ino_before = os.stat(store.contig("chr1").path).st_ino
        store.contig("chr1").put("evidence", {"schema": 1, "tag": "v2-updated-longer-payload"})
        assert os.stat(store.contig("chr1").path).st_ino == ino_before
        tag[0] = "v2"
        r3 = records.result_reader(store, manifest, product="pedigree", causes={"chr1": ("p1", "e1", "m1")})
        assert r3 is not None and r3.identity != r1.identity and len(calls) == 3

        # 3. Distinct StoreLocation namespaces over the same root do not collide.
        loc_a = StoreLocation(
            root=str(tmp_path / "ckpt"), namespace="ns_a", keys=(records.PRODUCT,), manifest_fields={}
        )
        loc_b = StoreLocation(
            root=str(tmp_path / "ckpt"), namespace="ns_b", keys=(records.PRODUCT,), manifest_fields={}
        )
        st_a = CheckpointStore(loc_a)
        st_b = CheckpointStore(loc_b)
        st_a.run.put(records.PRODUCT, {"schema": codec.PedigreeAdapter.schema})
        st_b.run.put(records.PRODUCT, {"schema": codec.PedigreeAdapter.schema})
        ra = records.result_reader(st_a, manifest, product="pedigree")
        rb = records.result_reader(st_b, manifest, product="pedigree")
        assert ra is not None and rb is not None and ra.identity != rb.identity
    finally:
        records._DERIVED.clear()


def test_a26_13_packaged_gbdt_zero_unused_features_and_v445_bit_identity():
    """A26-13: all 6 packaged schema-v3 GBDT `.npz` models have 0 globally zero-split features (across both heads
    for `h_models.npz`) and produce exact bit-identical predictions to the unpruned v4.45.0 schema-v2 models."""
    import hashlib

    assert MODEL_SCHEMA_VERSION == 3
    # Expected (n_features, sha256 of little-endian float64 outputs on 256 deterministic stress rows) from v4.45.0.
    # Exact by construction: pruning zero-split columns leaves every split threshold and sequential leaf sum unchanged.
    expected = {
        "directional.npz": (47, "5320d92cd59ce23f7ea95fa080a7051222b51280053f7bd9e822e22e193c3ae7"),
        "edge.npz": (77, "2df0728808f31eaee323f5c66f3f8ae59234f240e327e8b8d08e89c9bed4c78c"),
        "h_models.npz": (66, "327921e4e84d1d1a316252a214600f5ee769e72cdf8906310c37f568f199bb43"),
        "j_pair.npz": (37, "bb6ea10df661fd553e4ff45b891a3022eacd468ffed15dfaaa32d0f621d71bf8"),
        "sib.npz": (91, "632cf3ff7edf2afdbb51de0bd2df82b00ccca069dd342834ed6cfa5682f6cd65"),
        "transmit.npz": (24, "4a8317b81024c39b6b53d636f8c0d08fd6fb671a1bb696c1cfd2740aa7b84da5"),
    }
    assert set(expected) == set(model_data._MODEL_SCHEMAS)

    def _eval(x: np.ndarray, base: float, trees: np.ndarray) -> np.ndarray:
        out = np.full(x.shape[0], np.float64(base), dtype=np.float64)
        xf = x.astype(np.float32)
        rows = np.arange(x.shape[0])
        for j in range(trees.shape[0]):
            nodes = trees[j]
            t = np.zeros(x.shape[0], dtype=np.int64)
            while True:
                feat = nodes[t, 0]
                act = feat >= 0.0
                if not np.any(act):
                    break
                ar, at = rows[act], t[act]
                fi = feat[act].astype(np.int64)
                t[act] = np.where(xf[ar, fi] <= nodes[at, 1], nodes[at, 2].astype(np.int64), nodes[at, 3].astype(np.int64))
            out += nodes[t, 1]
        return out

    for name, (exp_n, exp_sha) in expected.items():
        with np.load(model_data.DIRECTORY / name, allow_pickle=False) as fp:
            model_data._validate_npz(name, fp, strict_schema=True)
            assert int(fp["schema_version"]) == 3
            assert int(fp["n_features"]) == exp_n
            tree_key, schema_n, _ = model_data._MODEL_SCHEMAS[name]
            assert schema_n == exp_n
            base_key = "intercept" if name in ("h_models.npz", "transmit.npz") else "base"
            trees = np.asarray(fp[tree_key], dtype=np.float64)
            base = np.asarray(fp[base_key], dtype=np.float64)
        used = {int(v) for v in trees[..., 0][trees[..., 0] >= 0.0]}
        assert used == set(range(exp_n)), f"{name}: unused features {sorted(set(range(exp_n)) - used)}"

        x = np.random.Generator(np.random.PCG64(44601)).normal(0.5, 1.5, size=(256, exp_n))
        x[:64] = np.random.Generator(np.random.PCG64(44602)).random((64, exp_n))
        x[-16:, 0] = np.nan
        y = (
            np.stack([_eval(x, float(base[h]), trees[h]) for h in range(2)])
            if trees.ndim == 4
            else _eval(x, float(base.item()), trees)
        )
        assert hashlib.sha256(np.ascontiguousarray(y, dtype="<f8").tobytes()).hexdigest() == exp_sha
        # The digest pins the trained artifact. Check the live continuous
        # evaluator separately, including missing features and discrete atoms.
        from haplotype_reconstruction.science.pedigree.budget import preprocessing as prep
        for table, intercept in zip(trees.reshape(-1, *trees.shape[-3:]), base.reshape(-1), strict=True):
            table = np.ascontiguousarray(table)
            scales = prep._gbdt_inv_scales(table)
            used = table[:, :, 0] >= 0
            assert np.all(scales[used] > 0)
            for row in x[::8]:
                score = prep._gbdt_eval_scaled(row, float(intercept), table, scales)
                assert np.isfinite(score)
                np.testing.assert_allclose(score, prep._gbdt_eval(row, float(intercept), table), atol=1e-10, rtol=1e-9)
