"""PD29 painting-verified full-sib witness discovery (ZERO_NO_IBD2, zero new constants).

Tests pair screening, trio verification, median trio consistency filtering, false relatedness
singleton rejection vs true relatedness singleton retention, double-grandparent withholding by
PD29 once witnesses are discovered, half-sib/grandparent/parent/unrelated rejection, singleton
no-op, 0/1 REF/ALT swap invariance, parent slot-order digest invariance, determinism, cached
RelationshipChance reuse, and stages.pedigree.decision._release orchestration.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pedigree_pd_builders as builders
import pytest

from haplotype_reconstruction.contracts.pedigree import (
    HammingTransition,
    ParentEdges,
    PreparedChromosome,
    PreparedComponent,
    RelationshipEvidence,
    RelationshipRequest,
    SourceLaws,
)
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.engine.graph import ResourceRequest, Task, TaskKey, run_graph
from haplotype_reconstruction.science.pedigree import (
    family_transmission,
    guard,
    witness_discovery,
)
from haplotype_reconstruction.science.pedigree import (
    run as ped_run,
)
from haplotype_reconstruction.science.shared.alleles import complement_calls
from haplotype_reconstruction.science.shared.parameters import RELEASE_LOG_ODDS
from haplotype_reconstruction.stages.pedigree import (
    family_transmission as stage_ft,
)
from haplotype_reconstruction.stages.pedigree import (
    relationship as stage_rel,
)

pytestmark = pytest.mark.method_unit("pd23")


# --------------------------------------------------------------------------- synthetic meiosis fixture


def _meiosis_track(parent_haps: np.ndarray, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Transmit one recombinant homologue from diploid ``parent_haps`` [B, 2] under switch probabilities ``theta``."""
    n_bins = parent_haps.shape[0]
    out = np.empty(n_bins, dtype=np.int16)
    hom = int(rng.integers(0, 2))
    out[0] = parent_haps[0, hom]
    switches = rng.random(n_bins - 1) < theta
    for b in range(1, n_bins):
        if switches[b - 1]:
            hom = 1 - hom
        out[b] = parent_haps[b, hom]
    return out


def _random_snp_alleles(n_founders: int, n_bins: int, markers_per_bin: int, rng: np.random.Generator) -> np.ndarray:
    """int8 [n_founders, n_bins * markers_per_bin]: independent biallelic SNP founder haplotypes per contig."""
    return rng.integers(0, 2, size=(n_founders, n_bins * markers_per_bin), dtype=np.int8)


def _dummy_prepared_component(
    state_classes: np.ndarray,
    named_alleles: np.ndarray,
    bin_sizes: np.ndarray,
    theta: np.ndarray,
    component_index: int = 0,
) -> PreparedComponent:
    """Minimal valid PreparedComponent carrying real painted state_classes/named_alleles/theta."""
    n_samples, n_bins, _ = state_classes.shape
    n_named, n_markers = named_alleles.shape
    n_states = n_named + 1
    n_pairs = n_states * (n_states + 1) // 2
    anchored = np.ones(n_states, dtype=np.bool_)
    anchored[-1] = False
    transition = HammingTransition(np.full(n_bins - 1, 0.01), np.full(n_states, 1.0 / n_states))
    sources = SourceLaws(
        np.full((n_samples, n_bins, n_pairs), 1.0 / n_pairs),
        np.full((n_samples, n_bins, n_states), 1.0 / n_states),
        np.full((n_samples, n_bins - 1, n_states), 1.0 / n_states),
        np.zeros((n_samples, n_bins - 1, n_states)),
        np.zeros((n_samples, n_bins - 1, n_states)),
        np.full((n_samples, n_markers), 0.5),
        np.ones(n_samples, dtype=np.bool_),
    )
    return PreparedComponent(
        component_index=component_index,
        named_alleles=named_alleles,
        bin_sizes=bin_sizes,
        anchored_states=anchored,
        transition=transition,
        sources=sources,
        robustness_epsilon=1e-3,
        selector_switch_probability=theta,
        genotype_likelihoods=np.full((n_samples, n_markers, 3), 1.0 / 3.0),
        observed=np.ones((n_samples, n_markers), dtype=np.bool_),
        state_classes=state_classes,
    )


def _synthetic_cohort(seed: int = 439, n_contigs: int = 8, n_bins: int = 120, contig_morgans: float = 2.0):
    """Build a 19-sample, multi-contig painted cohort with exact Mendelian transmission:
      - 0..4: unrelated founders (10 distinct founder haplotypes 0..9)
      - 5 (P1 = 1x3), 6 (P2 = 2x4), 7 (P3 = 0x4): F1 parents
      - 8 (C_dgp): zero-IBD0 double grandchild of 0 via unsequenced u1 (0x1) and u2 (0x2)
      - 9, 10, 11 (S_dgp1..3): normal full sibs of 8 (also children of unsequenced u1 x u2)
      - 12, 13, 14, 15 (C_true, S_true1..3): full sibs, children of 5 x 6
      - 16 (HS): half-sib of 12..15, child of 5 x 7
      - 17 (UNR): unrelated child of 3 x 4
      - 18 (SINGLE): lone child of 6 x 7 (zero full sibs in cohort)
    """
    rng = np.random.default_rng(seed)
    n_samples = 19
    sample_ids = builders.names(n_samples)
    contigs = tuple(f"chr{i + 1}" for i in range(n_contigs))
    n_founders = 10
    markers_per_bin = 3
    step_morgans = contig_morgans / max(1, n_bins - 1)
    theta = np.full(n_bins - 1, 0.5 * (1.0 - np.exp(-2.0 * step_morgans)), dtype=np.float64)
    bin_sizes = np.full(n_bins, markers_per_bin, dtype=np.int64)

    prepared: list[PreparedChromosome] = []
    for contig in contigs:
        named_alleles = _random_snp_alleles(n_founders, n_bins, markers_per_bin, rng)
        sc = np.empty((n_samples, n_bins, 2), dtype=np.int16)
        # Founders 0..4 carry distinct diploid pairs (0,1), (2,3), (4,5), (6,7), (8,9).
        for f in range(5):
            sc[f, :, 0] = 2 * f
            sc[f, :, 1] = 2 * f + 1
        # Unsequenced F1 parents u1 (0 x 1) and u2 (0 x 2) — homologue 0 always comes from double grandparent 0.
        u1 = np.stack([_meiosis_track(sc[0], theta, rng), _meiosis_track(sc[1], theta, rng)], axis=1)
        u2 = np.stack([_meiosis_track(sc[0], theta, rng), _meiosis_track(sc[2], theta, rng)], axis=1)
        # Sequenced F1 parents 5 (1x3), 6 (2x4), 7 (0x4).
        sc[5] = np.stack([_meiosis_track(sc[1], theta, rng), _meiosis_track(sc[3], theta, rng)], axis=1)
        sc[6] = np.stack([_meiosis_track(sc[2], theta, rng), _meiosis_track(sc[4], theta, rng)], axis=1)
        sc[7] = np.stack([_meiosis_track(sc[0], theta, rng), _meiosis_track(sc[4], theta, rng)], axis=1)
        # Sample 8 (C_dgp): inherits u1's track 0 (from founder 0 -> 0 IBD0 bins with 0!) and normal track from u2.
        sc[8] = np.stack([u1[:, 0].copy(), _meiosis_track(u2, theta, rng)], axis=1)
        # Samples 9, 10, 11: normal full sibs of 8 from u1 x u2.
        for s in (9, 10, 11):
            sc[s] = np.stack([_meiosis_track(u1, theta, rng), _meiosis_track(u2, theta, rng)], axis=1)
        # Samples 12..15: true full sibs from 5 x 6.
        for s in (12, 13, 14, 15):
            sc[s] = np.stack([_meiosis_track(sc[5], theta, rng), _meiosis_track(sc[6], theta, rng)], axis=1)
        # Sample 16: half-sib of 12..15 from 5 x 7.
        sc[16] = np.stack([_meiosis_track(sc[5], theta, rng), _meiosis_track(sc[7], theta, rng)], axis=1)
        # Sample 17: unrelated child of 3 x 4.
        sc[17] = np.stack([_meiosis_track(sc[3], theta, rng), _meiosis_track(sc[4], theta, rng)], axis=1)
        # Sample 18: singleton child of 6 x 7 (no full sibs in cohort).
        sc[18] = np.stack([_meiosis_track(sc[6], theta, rng), _meiosis_track(sc[7], theta, rng)], axis=1)

        comp = _dummy_prepared_component(sc, named_alleles, bin_sizes, theta, component_index=0)
        prepared.append(PreparedChromosome(contig, 1, (comp,), configured_morgans=contig_morgans))
    return sample_ids, contigs, tuple(prepared)


def _score_relationship(prepared, req: RelationshipRequest, params, chances_by_contig=None):
    return tuple(
        stage_rel.run(
            p,
            params,
            req,
            idx,
            chances=None if chances_by_contig is None else chances_by_contig.get(p.contig),
        )
        for idx, p in enumerate(prepared)
    )


def _run_discovery(sample_ids, contigs, prepared, edges, rel, params):
    """Run guard fixed point + painting-verified witness discovery on ``prepared``."""
    families = guard.edge_families(sample_ids, edges.parents, edges.children, rel, params)
    rel_req = guard.relationship_request(families, sample_ids, contigs, params)
    rel_ev = _score_relationship(prepared, rel_req, params) if len(rel_req.dyads) else ()
    g_rec = guard.fixed_point(edges, rel, rel_req, rel_ev, params)
    chances = {r.contig: r.components for r in rel_ev}

    pair_plan = witness_discovery.plan_pair_screen(
        sample_ids, contigs, edges, g_rec, rel, rel_req, rel_ev, params
    )
    if pair_plan is None:
        return g_rec, rel_req, rel_ev, None, pair_plan, None
    extra_pairs = (
        _score_relationship(prepared, pair_plan.missing_request, params, chances)
        if len(pair_plan.missing_request.dyads)
        else ()
    )
    trio_plan = witness_discovery.plan_trio_verification(
        pair_plan, rel_req, rel_ev, extra_pairs, params
    )
    if trio_plan is None:
        return g_rec, rel_req, rel_ev, None, pair_plan, trio_plan
    extra_trios = (
        _score_relationship(prepared, trio_plan.missing_request, params, chances)
        if len(trio_plan.missing_request.trios)
        else ()
    )
    extra_witnesses = witness_discovery.select_witnesses(
        trio_plan, rel_req, rel_ev, extra_trios, params
    )
    return g_rec, rel_req, rel_ev, extra_witnesses, pair_plan, trio_plan


def _make_edges(sample_ids, pairs: list[tuple[int, int]]) -> ParentEdges:
    n = len(sample_ids)
    parents = np.asarray([p for p, _ in pairs], dtype=np.int64)
    children = np.asarray([c for _, c in pairs], dtype=np.int64)
    slot_counts: dict[int, int] = {}
    slots = []
    for _, c in pairs:
        s = slot_counts.get(c, 0)
        slots.append(s)
        slot_counts[c] = s + 1
    minimum = np.zeros(n, dtype=np.int64)
    for c, cnt in slot_counts.items():
        minimum[c] = cnt
    return ParentEdges(
        sample_ids,
        parents,
        children,
        np.asarray(slots, dtype=np.int64),
        minimum,
        np.full(n, 2, dtype=np.int64),
    )


def _available_threads(limit: int) -> int:
    """Respect the process's Numba thread cap (tests/run_suite.py runs workers with NUMBA_NUM_THREADS=1)."""
    import numba

    return max(1, min(int(limit), int(numba.config.NUMBA_NUM_THREADS)))


def _run_release_graph(stage_decision, inputs, params, decided, req, rel_ev, *, cores: int = 2):
    """Execute stages.pedigree.decision._release through the real graph scheduler and collect visited TaskKeys."""
    from haplotype_reconstruction.core.kernels import declarations

    cores = _available_threads(cores)
    visited: list[TaskKey] = []
    root = Task(
        TaskKey("pedigree", "release_test"),
        stage_decision._release,
        args=(inputs, params, decided, req, rel_ev),
        kwargs=dict(veto_only=True),
        affinity=stage_decision._AFFINITY,
        resources=ResourceRequest(max_cores=cores),
        thread_argument="workers",
    )
    preload = tuple(
        sorted(
            {
                "haplotype_reconstruction.stages.pedigree.decision",
                *(entry.module for entry in declarations() if entry.cache),
            }
        )
    )
    results = run_graph(
        [root],
        cores=cores,
        in_process=True,
        preload=preload,
        on_task=lambda task, _reply: visited.append(task.key),
    )
    return results[root.key], visited


# --------------------------------------------------------------------------- 1. pair screen boundaries


def test_pair_screen_uses_only_release_log_odds_and_map_fs_over_d2():
    """ZERO_NO_IBD2 pair screen checks FEAS < max(others) - RLO, FS > NEVER + RLO, and FS > D2 strictly."""
    thr = float(RELEASE_LOG_ODDS)
    # Clear full-sib: FEAS=-80, FS=-20, D2=-25, NEVER=-60 -> passes.
    assert witness_discovery.is_full_sib_pair(np.array([-80.0, -20.0, -25.0, -60.0]), thr)
    # Parent-offspring (FEAS leads or within thr of FS): rejected.
    assert not witness_discovery.is_full_sib_pair(np.array([-20.0, -20.0, -30.0, -60.0]), thr)
    assert not witness_discovery.is_full_sib_pair(np.array([-20.0 - thr, -20.0, -30.0, -60.0]), thr)
    # Unrelated (FS - NEVER <= thr): rejected.
    assert not witness_discovery.is_full_sib_pair(np.array([-80.0, -20.0, -30.0, -20.0 - thr]), thr)
    # 2nd-degree (D2 >= FS, including exact tie): rejected.
    assert not witness_discovery.is_full_sib_pair(np.array([-80.0, -20.0, -20.0, -60.0]), thr)
    assert not witness_discovery.is_full_sib_pair(np.array([-80.0, -25.0, -20.0, -60.0]), thr)
    # -inf in NEVER/D2 handled cleanly without warnings; NaN safely rejected.
    assert witness_discovery.is_full_sib_pair(np.array([-80.0, -20.0, -np.inf, -np.inf]), thr)
    assert not witness_discovery.is_full_sib_pair(np.array([-80.0, -np.inf, -np.inf, -np.inf]), thr)
    assert not witness_discovery.is_full_sib_pair(np.array([-80.0, -20.0, np.nan, -60.0]), thr)


# --------------------------------------------------------------------------- 2. fast path / no-op


def test_fast_path_skips_when_relatedness_already_supplies_enough_witnesses():
    """Edges that already have >= minimum_witnesses relatedness witnesses skip discovery completely."""
    ids = builders.names(6)
    params = builders.fast_parameters()
    rel = builders.family_relatedness(ids, {2: 0, 3: 0, 4: 0})
    edges = _make_edges(ids, [(0, 2), (1, 2)])
    families = guard.edge_families(ids, edges.parents, edges.children, rel, params)
    req = guard.relationship_request(families, ids, ("chr1",), params)
    records = builders.relationship_records(req, trio_margin=lambda k: 15.0)
    g_rec = guard.fixed_point(edges, rel, req, records, params)

    assert witness_discovery.plan_pair_screen(ids, ("chr1",), edges, g_rec, rel, req, records, params) is None

    # Passing extra_witnesses to family_transmission.request must leave >=2-witness edges untouched.
    observed = np.full((1, len(ids)), 100, dtype=np.int64)
    base_req, base_w = family_transmission.request(ids, ("chr1",), edges, g_rec, rel, req, records, observed, params)
    aug_req, aug_w = family_transmission.request(
        ids, ("chr1",), edges, g_rec, rel, req, records, observed, params, extra_witnesses={(0, 2): (5, 3, 4)}
    )
    assert aug_req.digest == base_req.digest
    assert aug_w == base_w == {(0, 2): 2, (1, 2): 2}


# --------------------------------------------------------------------------- 3 & 4. real painted meiosis recovery + DGP


@pytest.fixture(scope="module")
def synthetic_cohort():
    return _synthetic_cohort(seed=439, n_contigs=8, n_bins=120, contig_morgans=2.0)


def test_fragmented_family_recovers_only_true_full_sibs_and_withholds_double_grandparent(synthetic_cohort):
    """On a multi-contig Mendelian painting cohort:
      - Fragmented double grandchild 8 (0-IBD0 with double grandparent 0) recovers exact full sibs {9, 10, 11},
        rejecting parent/grandparent/half-sib/unrelated candidates, and PD29 WITHHOLDS (0 -> 8)!
      - Fragmented true nuclear-family child 12 recovers exact full sibs {13, 14, 15}, rejecting half-sib 16,
        grandparents 1..4, parents 5..6, and unrelated 17, and PD29 KEEPS (5 -> 12) and (6 -> 12)!
      - Singleton child 18 (no full sibs in cohort) discovers zero witnesses and stays UNTESTED!
    """
    sample_ids, contigs, prepared = synthetic_cohort
    params = builders.fast_parameters()
    # Fragment relatedness completely: every child is isolated (family = -1)!
    rel = builders.family_relatedness(sample_ids, {})
    # Retained pre-PD29 edges: false double-grandparent (0 -> 8), true parents (5 -> 12, 6 -> 12), singleton (6 -> 18).
    edges = _make_edges(sample_ids, [(0, 8), (5, 12), (6, 12), (6, 18)])

    g_rec, rel_req, rel_ev, extra_w, pair_plan, trio_plan = _run_discovery(
        sample_ids, contigs, prepared, edges, rel, params
    )
    assert pair_plan is not None and trio_plan is not None and extra_w is not None
    # PD28 pair check alone did NOT withhold zero-IBD0 double grandparent (0 -> 8).
    assert (0, 8) not in g_rec.withheld

    # 100% witness precision (only true full sibs, >= 2 per fragmented family, 0 false witnesses)!
    assert set(extra_w[(0, 8)]) <= {9, 10, 11} and len(extra_w[(0, 8)]) >= 2
    assert set(extra_w[(5, 12)]) <= {13, 14, 15} and len(extra_w[(5, 12)]) >= 2
    assert extra_w[(6, 12)] == extra_w[(5, 12)]
    # Singleton child 18 has no full sibs (half-sib 16, parents 6/7, unrelateds all rejected).
    assert (6, 18) not in extra_w

    # Verify already-scored dyads and trios were NOT re-requested in missing_request.
    base_dyads = {tuple(row) for row in rel_req.dyads.tolist()}
    miss_dyads = {tuple(row) for row in pair_plan.missing_request.dyads.tolist()}
    assert base_dyads.isdisjoint(miss_dyads)
    base_trios = {tuple(row) for row in rel_req.trios.tolist()}
    miss_trios = {tuple(row) for row in trio_plan.missing_request.trios.tolist()}
    assert base_trios.isdisjoint(miss_trios)

    observed = np.full((len(contigs), len(sample_ids)), 100, dtype=np.int64)
    # Without witness discovery, all 4 edges are UNTESTED (0 witnesses) and (0 -> 8) escapes!
    treq_base, w_base = family_transmission.request(
        sample_ids, contigs, edges, g_rec, rel, rel_req, rel_ev, observed, params
    )
    assert len(treq_base.parents) == 0
    assert all(cnt == 0 for cnt in w_base.values())

    # With painting-verified witness discovery, run real PD29 segment scoring across all contigs!
    treq_aug, w_aug = family_transmission.request(
        sample_ids, contigs, edges, g_rec, rel, rel_req, rel_ev, observed, params, extra_witnesses=extra_w
    )
    assert w_aug == {
        (0, 8): len(extra_w[(0, 8)]),
        (5, 12): len(extra_w[(5, 12)]),
        (6, 12): len(extra_w[(6, 12)]),
        (6, 18): 0,
    }
    tevs = tuple(stage_ft.run(p, params, treq_aug, threads=_available_threads(2)) for p in prepared)
    final_guard = family_transmission.apply(g_rec, treq_aug, w_aug, tevs, params)
    by_edge = {(v.family.parent, v.family.child): v for v in final_guard.votes}

    # Double grandparent (0 -> 8) is WITHHELD by PD29!
    v_dgp = by_edge[(0, 8)]
    assert v_dgp.call == guard.WITHHELD
    assert v_dgp.withholding_basis == family_transmission.BASIS
    assert v_dgp.transmission_call == family_transmission.WITHHELD
    assert v_dgp.transmission_witnesses == len(extra_w[(0, 8)])
    assert v_dgp.transmission_score < -params.relationship.withholding_score

    # True parents (5 -> 12) and (6 -> 12) are KEPT with strong positive PD29 scores!
    for key in ((5, 12), (6, 12)):
        v_true = by_edge[key]
        assert v_true.call != guard.WITHHELD
        assert v_true.transmission_call == family_transmission.KEPT
        assert v_true.transmission_witnesses == len(extra_w[key])
        assert v_true.transmission_score > params.relationship.withholding_score

    # Singleton (6 -> 18) remains UNTESTED and KEPT.
    v_single = by_edge[(6, 18)]
    assert v_single.call != guard.WITHHELD
    assert v_single.transmission_call == family_transmission.UNTESTED
    assert v_single.transmission_witnesses == 0


# --------------------------------------------------------------------------- 5. false vs true relatedness singletons


def test_false_relatedness_singleton_rejected_and_true_singleton_retained_plus_median_filter():
    """Verify:
      (a) An unchecked false relatedness singleton (e.g., grandparent paired with child) fails trio verification
          and is excluded from the final witness set when valid painting witnesses are discovered.
      (b) A true relatedness singleton that narrowly missed pair MAP (FS < D2) is included in the trio pool,
          passes trio verification with painting witnesses, and IS retained in the final witness set.
      (c) An outlier pair (b1, b2) that passes each other's trio check but contradicts 4 true sibs is
          removed by the median clipped trio check (< -withholding_score).
    """
    ids = builders.names(10)
    params = builders.fast_parameters()
    thr = float(params.relationship.withholding_score)

    # Case (a): child=1, parent=0; relatedness put false witness w_bad=2 in child 1's family; true sibs are 3, 4, 5.
    rel_a = builders.family_relatedness(ids, {1: 0, 2: 0}, support=0.4)
    edges_a = _make_edges(ids, [(0, 1)])
    fam_a = guard.edge_families(ids, edges_a.parents, edges_a.children, rel_a, params)
    req_a = guard.relationship_request(fam_a, ids, ("chr1",), params)
    ev_a = builders.relationship_records(req_a)
    g_a = guard.fixed_point(edges_a, rel_a, req_a, ev_a, params)

    pplan_a = witness_discovery.plan_pair_screen(ids, ("chr1",), edges_a, g_a, rel_a, req_a, ev_a, params)
    assert pplan_a is not None
    assert pplan_a.existing_by_child[1] == (2,)
    # Pair scores: 2, 3, 4, 5 pass pair screen; 6..9 are unrelated.
    pll_a = np.tile([-100.0, -100.0, -100.0, -10.0], (len(pplan_a.missing_request.dyads), 1))
    for i, (a, b) in enumerate(pplan_a.missing_request.dyads.tolist()):
        if {a, b} & {3, 4, 5} or {a, b} == {1, 2}:
            pll_a[i] = [-100.0, -20.0, -25.0, -80.0]
    ep_a = (RelationshipEvidence("chr1", ids, pplan_a.missing_request.dyads, pplan_a.missing_request.trios, pll_a, np.zeros((0, 4)), ()),)
    tplan_a = witness_discovery.plan_trio_verification(pplan_a, req_a, ev_a, ep_a, params)
    assert tplan_a is not None and 2 in tplan_a.pool_by_child[1]
    # Trio scores: (1, 3, 4), (1, 3, 5), (1, 4, 5) are strongly feasible (+15); any trio with w_bad=2 is -200!
    tll_a = np.tile([0.0, -15.0, -20.0, -50.0], (len(tplan_a.missing_request.trios), 1))
    for i, t in enumerate(tplan_a.missing_request.trios.tolist()):
        if 2 in t:
            tll_a[i] = [-200.0, 0.0, -10.0, -50.0]
    et_a = (RelationshipEvidence("chr1", ids, tplan_a.missing_request.dyads, tplan_a.missing_request.trios, np.zeros((0, 4)), tll_a, ()),)
    wits_a = witness_discovery.select_witnesses(tplan_a, req_a, ev_a, et_a, params)
    assert wits_a is not None and set(wits_a[(0, 1)]) == {3, 4, 5}
    observed = np.full((1, len(ids)), 100, dtype=np.int64)
    treq_a, counts_a = family_transmission.request(
        ids, ("chr1",), edges_a, g_a, rel_a, req_a, ev_a, observed, params, extra_witnesses=wits_a
    )
    assert counts_a[(0, 1)] == 3
    assert set(treq_a.members.tolist()) == {3, 4, 5}  # false witness 2 is gone!

    # Case (b): true relatedness singleton 2 narrowly misses pair MAP (FS=-25 < D2=-20), while 3 and 4 pass pair screen;
    # trio (1, 2, 3) and (1, 2, 4) are +15 -> true singleton 2 IS kept!
    pll_b = np.tile([-100.0, -100.0, -100.0, -10.0], (len(pplan_a.missing_request.dyads), 1))
    for i, (a, b) in enumerate(pplan_a.missing_request.dyads.tolist()):
        if {a, b} == {1, 2}:
            pll_b[i] = [-100.0, -25.0, -20.0, -80.0]  # misses FS > D2!
        elif {a, b} in ({1, 3}, {1, 4}):
            pll_b[i] = [-100.0, -20.0, -25.0, -80.0]
    ep_b = (RelationshipEvidence("chr1", ids, pplan_a.missing_request.dyads, pplan_a.missing_request.trios, pll_b, np.zeros((0, 4)), ()),)
    tplan_b = witness_discovery.plan_trio_verification(pplan_a, req_a, ev_a, ep_b, params)
    assert tplan_b is not None and set(tplan_b.pool_by_child[1]) == {2, 3, 4}
    tll_b = np.tile([0.0, -15.0, -20.0, -50.0], (len(tplan_b.missing_request.trios), 1))
    et_b = (RelationshipEvidence("chr1", ids, tplan_b.missing_request.dyads, tplan_b.missing_request.trios, np.zeros((0, 4)), tll_b, ()),)
    wits_b = witness_discovery.select_witnesses(tplan_b, req_a, ev_a, et_b, params)
    assert wits_b is not None and set(wits_b[(0, 1)]) == {2, 3, 4}

    # Case (c): median trio consistency check removes an outlier pair (6, 7) that passes (1, 6, 7) > thr
    # while contradicting true sibs {3, 4, 5, 8} at -100 < -thr.
    pll_c = np.tile([-100.0, -100.0, -100.0, -10.0], (len(pplan_a.missing_request.dyads), 1))
    for i, (a, b) in enumerate(pplan_a.missing_request.dyads.tolist()):
        if b in {3, 4, 5, 6, 7, 8} or a in {3, 4, 5, 6, 7, 8}:
            pll_c[i] = [-100.0, -20.0, -25.0, -80.0]
    ep_c = (RelationshipEvidence("chr1", ids, pplan_a.missing_request.dyads, pplan_a.missing_request.trios, pll_c, np.zeros((0, 4)), ()),)
    tplan_c = witness_discovery.plan_trio_verification(pplan_a, req_a, ev_a, ep_c, params)
    assert tplan_c is not None
    tll_c = np.zeros((len(tplan_c.missing_request.trios), 4))
    for i, t in enumerate(tplan_c.missing_request.trios.tolist()):
        others = set(t) - {1}
        if others <= {3, 4, 5, 8} or others == {6, 7}:
            tll_c[i] = [0.0, -(thr + 5.0), -20.0, -50.0]
        else:
            tll_c[i] = [-100.0, 0.0, -10.0, -50.0]
    et_c = (RelationshipEvidence("chr1", ids, tplan_c.missing_request.dyads, tplan_c.missing_request.trios, np.zeros((0, 4)), tll_c, ()),)
    wits_c = witness_discovery.select_witnesses(tplan_c, req_a, ev_a, et_c, params)
    assert wits_c is not None and set(wits_c[(0, 1)]) == {3, 4, 5, 8}


# --------------------------------------------------------------------------- 6. conflicting-parent & adjacency exclusions


def test_parent_conflict_and_adjacency_exclusions_enforced():
    """Adjacent samples (retained parents/children) and witnesses with conflicting retained parents are excluded
    both by witness_discovery and defensively by family_transmission.request."""
    ids = builders.names(8)
    params = builders.fast_parameters()
    rel = builders.family_relatedness(ids, {})
    # Retained edges: 0 -> 1 (target), 1 -> 2 (child of 1, adjacent!), 7 -> 3 (conflicting parent 7 on witness 3!).
    # Witnesses 4 and 5 have no conflicting parents; witness 6 shares parent 0 with child 1 (allowed!).
    edges = _make_edges(ids, [(0, 1), (1, 2), (7, 3), (0, 6)])
    fam = guard.edge_families(ids, edges.parents, edges.children, rel, params)
    req = guard.relationship_request(fam, ids, ("chr1",), params)
    ev = builders.relationship_records(req)
    g_rec = guard.fixed_point(edges, rel, req, ev, params)

    pplan = witness_discovery.plan_pair_screen(ids, ("chr1",), edges, g_rec, rel, req, ev, params)
    assert pplan is not None
    # Parent 0, child 2 (adjacent), AND sample 3 (conflicting parent 7) are excluded BEFORE pair scoring!
    assert 0 not in pplan.candidates_by_child[1]
    assert 2 not in pplan.candidates_by_child[1]
    assert 3 not in pplan.candidates_by_child[1]
    assert {4, 5, 6} <= set(pplan.candidates_by_child[1])
    assert (1, 3) not in {tuple(row) for row in pplan.missing_request.dyads.tolist()}

    # Defensive filtering in family_transmission.request: rejects self (1), parent (0), child (2),
    # conflicting-parent sample (3), duplicates, and out-of-range indices.
    observed = np.full((1, len(ids)), 100, dtype=np.int64)
    treq, counts = family_transmission.request(
        ids, ("chr1",), edges, g_rec, rel, req, ev, observed, params,
        extra_witnesses={(0, 1): (1, 0, 2, 3, 4, 5, 4, 6)},
    )
    assert counts[(0, 1)] == 3
    assert treq.members.tolist() == [4, 5, 6]

    with pytest.raises(InputError, match="sample axis"):
        family_transmission.request(
            ids, ("chr1",), edges, g_rec, rel, req, ev, observed, params,
            extra_witnesses={(0, 1): (4, 99)},
        )


def test_select_witnesses_excludes_conflicting_parent_before_trio_verification():
    """Direct counterexample: mutually incompatible witnesses (2, 3) with signed trio (1, 2, 3) = -5.0 MUST NOT
    pass via a conflicting-parent candidate 4 (parents_of[4] = {9}) whose trios (1, 2, 4) and (1, 3, 4) are +20."""
    ids = builders.names(10)
    params = builders.fast_parameters()
    base_req = RelationshipRequest(ids, ("chr1",), np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3), dtype=np.int64))
    trios = np.array([[1, 2, 3], [1, 2, 4], [1, 3, 4]], dtype=np.int64)
    miss_req = RelationshipRequest(ids, ("chr1",), np.zeros((0, 2), dtype=np.int64), trios)
    trio_plan = witness_discovery.TrioDiscoveryPlan(
        sample_ids=ids,
        contigs=("chr1",),
        needing_edges=((0, 1),),
        pool_by_child={1: (2, 3, 4)},
        parents_of={1: frozenset({0}), 4: frozenset({9})},
        adjacent={0: frozenset({1}), 1: frozenset({0}), 4: frozenset({9}), 9: frozenset({4})},
        missing_request=miss_req,
    )
    # (1, 2, 3) has signed margin -5.0 (< RLO); (1, 2, 4) and (1, 3, 4) have signed margin +20.0.
    tll = np.array(
        [
            [-5.0, 0.0, -10.0, -50.0],
            [0.0, -20.0, -30.0, -50.0],
            [0.0, -20.0, -30.0, -50.0],
        ],
        dtype=np.float64,
    )
    extra_ev = (RelationshipEvidence("chr1", ids, miss_req.dyads, trios, np.zeros((0, 4)), tll, ()),)
    assert witness_discovery.select_witnesses(trio_plan, base_req, (), extra_ev, params) is None


def test_pair_screen_caps_trio_pool_by_fs_margin_not_sample_index():
    """On a 40-candidate fragmented family, plan_trio_verification caps pair-screened candidates at
    max(sibship_check_partners, maximum_witnesses) (16 by default), ranked by descending FS - max(D2, NEVER)
    rather than sample index, bounding trio count cleanly."""
    n = 42  # 0=parent, 1=child, 2..41=40 full-sib candidates
    ids = builders.names(n)
    params = builders.fast_parameters()
    cap = max(params.relationship.sibship_check_partners, params.family_transmission.maximum_witnesses)
    assert cap == 16

    rel = builders.family_relatedness(ids, {})
    edges = _make_edges(ids, [(0, 1)])
    fam = guard.edge_families(ids, edges.parents, edges.children, rel, params)
    req = guard.relationship_request(fam, ids, ("chr1",), params)
    ev = builders.relationship_records(req)
    g_rec = guard.fixed_point(edges, rel, req, ev, params)

    pplan = witness_discovery.plan_pair_screen(ids, ("chr1",), edges, g_rec, rel, req, ev, params)
    assert pplan is not None and len(pplan.candidates_by_child[1]) == 40
    # Give HIGHER sample indices strictly STRONGER pair FS margins: FS - max(D2, NEVER) = 1.0 + w.
    pll = np.empty((len(pplan.missing_request.dyads), 4), dtype=np.float64)
    for i, (a, b) in enumerate(pplan.missing_request.dyads.tolist()):
        w = b if a == 1 else a
        margin = 1.0 + float(w)
        pll[i] = [-200.0, -20.0, -20.0 - margin, -20.0 - max(margin, 20.0)]
    ep = (
        RelationshipEvidence(
            "chr1", ids, pplan.missing_request.dyads, pplan.missing_request.trios, pll, np.zeros((0, 4)), ()
        ),
    )
    tplan = witness_discovery.plan_trio_verification(pplan, req, ev, ep, params)
    assert tplan is not None
    # Top 16 by FS margin are the highest indices 26..41 (NOT lowest indices 2..17!).
    expected_top = tuple(range(n - cap, n))
    assert tplan.pool_by_child[1] == expected_top
    assert len(tplan.missing_request.trios) == cap * (cap - 1) // 2


def test_one_relatedness_plus_one_painting_witness_boundary_and_min_witnesses_floor():
    """Exact 1-rel + 1-paint = 2 union boundary:
      - When the 1 surviving relatedness witness (which missed pair MAP) verifies with the 1 pair-screened witness,
        both {w_rel, w_paint} are returned.
      - When their trio fails, None is returned (even if minimum_witnesses=1, a lone unverified witness is never returned)."""
    ids = builders.names(6)
    params = builders.fast_parameters()
    rel = builders.family_relatedness(ids, {1: 0, 2: 0}, support=0.7)
    edges = _make_edges(ids, [(0, 1)])
    fam = guard.edge_families(ids, edges.parents, edges.children, rel, params)
    req = guard.relationship_request(fam, ids, ("chr1",), params)
    ev = builders.relationship_records(req)
    g_rec = guard.fixed_point(edges, rel, req, ev, params)

    pplan = witness_discovery.plan_pair_screen(ids, ("chr1",), edges, g_rec, rel, req, ev, params)
    assert pplan is not None and pplan.existing_by_child[1] == (2,)
    # Only w=3 passes the pair screen; existing relatedness witness w=2 misses FS > D2; w=4,5 are unrelated.
    pll = np.tile([-100.0, -100.0, -100.0, -10.0], (len(pplan.missing_request.dyads), 1))
    for i, (a, b) in enumerate(pplan.missing_request.dyads.tolist()):
        if {a, b} == {1, 2}:
            pll[i] = [-100.0, -25.0, -20.0, -80.0]
        elif {a, b} == {1, 3}:
            pll[i] = [-100.0, -20.0, -25.0, -80.0]
    ep = (
        RelationshipEvidence(
            "chr1", ids, pplan.missing_request.dyads, pplan.missing_request.trios, pll, np.zeros((0, 4)), ()
        ),
    )
    tplan = witness_discovery.plan_trio_verification(pplan, req, ev, ep, params)
    assert tplan is not None and tplan.pool_by_child[1] == (2, 3)
    assert tplan.missing_request.trios.tolist() == [[1, 2, 3]]

    # Passing trio -> {2, 3} kept.
    et_pass = (
        RelationshipEvidence(
            "chr1",
            ids,
            tplan.missing_request.dyads,
            tplan.missing_request.trios,
            np.zeros((0, 4)),
            np.array([[0.0, -15.0, -20.0, -50.0]]),
            (),
        ),
    )
    wits_pass = witness_discovery.select_witnesses(tplan, req, ev, et_pass, params)
    assert wits_pass == {(0, 1): (2, 3)}

    # Failing trio -> None, even when minimum_witnesses=1!
    et_fail = (
        RelationshipEvidence(
            "chr1",
            ids,
            tplan.missing_request.dyads,
            tplan.missing_request.trios,
            np.zeros((0, 4)),
            np.array([[-15.0, 0.0, -10.0, -50.0]]),
            (),
        ),
    )
    params_min1 = replace(params, family_transmission=replace(params.family_transmission, minimum_witnesses=1))
    assert witness_discovery.select_witnesses(tplan, req, ev, et_fail, params) is None
    assert witness_discovery.select_witnesses(tplan, req, ev, et_fail, params_min1) is None


def test_exact_tie_reverse_conventions_reverses_witness_order():
    """When verified witnesses have identical trio content keys, reverse_conventions=True strictly reverses their order."""
    ids = builders.names(6)
    base_req = RelationshipRequest(ids, ("chr1",), np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3), dtype=np.int64))
    trios = np.array([[1, 2, 3], [1, 2, 4], [1, 3, 4]], dtype=np.int64)
    miss_req = RelationshipRequest(ids, ("chr1",), np.zeros((0, 2), dtype=np.int64), trios)
    trio_plan = witness_discovery.TrioDiscoveryPlan(
        sample_ids=ids,
        contigs=("chr1",),
        needing_edges=((0, 1),),
        pool_by_child={1: (2, 3, 4)},
        parents_of={1: frozenset({0})},
        adjacent={0: frozenset({1}), 1: frozenset({0})},
        missing_request=miss_req,
    )
    # All three trios have identical signed margin +20.0 -> identical content[2] == content[3] == content[4]!
    tll = np.tile([0.0, -20.0, -30.0, -50.0], (len(trios), 1))
    extra_ev = (RelationshipEvidence("chr1", ids, miss_req.dyads, trios, np.zeros((0, 4)), tll, ()),)

    w_fwd = witness_discovery.select_witnesses(
        trio_plan, base_req, (), extra_ev, builders.fast_parameters(reverse_conventions=False)
    )
    w_rev = witness_discovery.select_witnesses(
        trio_plan, base_req, (), extra_ev, builders.fast_parameters(reverse_conventions=True)
    )
    assert w_fwd == {(0, 1): (2, 3, 4)}
    assert w_rev == {(0, 1): (4, 3, 2)}


# --------------------------------------------------------------------------- 7. 0/1 REF/ALT swap invariance


def test_ref_alt_zero_one_swap_invariance(synthetic_cohort):
    """Flipping 0 <-> 1 alleles produces identical discovered witnesses and identical TransmissionRequest digest."""
    sample_ids, contigs, prepared = synthetic_cohort
    swapped = tuple(
        replace(
            chrom,
            components=tuple(
                replace(comp, named_alleles=complement_calls(comp.named_alleles))
                for comp in chrom.components
            ),
            search_alleles_reversed=True,
        )
        for chrom in prepared
    )
    params = builders.fast_parameters()
    rel = builders.family_relatedness(sample_ids, {})
    edges = _make_edges(sample_ids, [(0, 8), (5, 12), (6, 12)])
    observed = np.full((len(contigs), len(sample_ids)), 100, dtype=np.int64)

    g1, req1, ev1, w1, _, _ = _run_discovery(sample_ids, contigs, prepared, edges, rel, params)
    g2, req2, ev2, w2, _, _ = _run_discovery(sample_ids, contigs, swapped, edges, rel, params)

    assert w1 == w2
    assert w1 is not None
    treq1, cnt1 = family_transmission.request(
        sample_ids, contigs, edges, g1, rel, req1, ev1, observed, params, extra_witnesses=w1
    )
    treq2, cnt2 = family_transmission.request(
        sample_ids, contigs, edges, g2, rel, req2, ev2, observed, params, extra_witnesses=w2
    )
    assert cnt1 == cnt2
    assert treq1.digest == treq2.digest


# --------------------------------------------------------------------------- 8. slot-order digest invariance & determinism


def test_slot_order_digest_invariance_and_determinism(family_decision, family_parameters, synthetic_cohort):
    """Witness discovery and release_decision are invariant to parent slot ordering (final_transmitted.digest ==
    transmitted.digest), deterministic across repeated runs, and preserve witness membership under reverse_conventions."""
    decided = family_decision
    ids = decided.scores.sample_ids
    # Fragment relatedness so child 2 (parents 0, 1) has 0 relatedness witnesses while 3 and 4 are true full sibs.
    rel = builders.family_relatedness(ids, {})
    request = ped_run.exclusion_request(decided, ("chr1",), rel, family_parameters, [14.0])
    records = builders.relationship_records(request.relationship)
    observed = np.array([[100, 120, 110, 150, 140, 90]], dtype=np.int64)

    # Extra witnesses for child 2's both edges (0 -> 2) and (1 -> 2).
    extra = {(0, 2): (3, 4), (1, 2): (3, 4), (0, 3): (2, 4), (1, 3): (2, 4), (0, 4): (2, 3), (1, 4): (2, 3)}
    treq1, w1 = ped_run.transmission_request(
        decided, request, rel, observed, family_parameters, relationship_evidence=records, extra_witnesses=extra
    )
    treq2, w2 = ped_run.transmission_request(
        decided, request, rel, observed, family_parameters, relationship_evidence=records, extra_witnesses=extra
    )
    assert treq1.digest == treq2.digest and w1 == w2
    assert len(treq1.parents) == 6

    # run.release_decision checks `final_transmitted.digest == transmitted.digest` after released_order slot sorting!
    tev = builders.transmission_records(treq1, ("chr1",), par_minus_alt=5.0)
    released = ped_run.release_decision(
        decided,
        request,
        (),
        rel,
        observed,
        family_parameters,
        relationship_evidence=records,
        transmission_evidence=tev,
        extra_witnesses=extra,
    )
    assert all(v.transmission_call == family_transmission.KEPT for v in released.guard.votes)
    assert all(v.transmission_witnesses == 2 for v in released.guard.votes)

    # Also verify witness_discovery itself is invariant to edge/slot ordering and deterministic under reverse_conventions.
    sample_ids, contigs, prepared = synthetic_cohort
    rel_s = builders.family_relatedness(sample_ids, {})
    edges_fwd = _make_edges(sample_ids, [(5, 12), (6, 12), (0, 8)])
    edges_rev = _make_edges(sample_ids, [(0, 8), (6, 12), (5, 12)])
    p_fwd = builders.fast_parameters(reverse_conventions=False)
    p_rev = builders.fast_parameters(reverse_conventions=True)

    _, _, _, wf1, _, _ = _run_discovery(sample_ids, contigs, prepared, edges_fwd, rel_s, p_fwd)
    _, _, _, wf2, _, _ = _run_discovery(sample_ids, contigs, prepared, edges_rev, rel_s, p_fwd)
    _, _, _, wr, _, _ = _run_discovery(sample_ids, contigs, prepared, edges_fwd, rel_s, p_rev)

    assert wf1 == wf2
    assert wf1 is not None and wr is not None
    assert wf1.keys() == wr.keys()
    for key in wf1:
        assert set(wf1[key]) == set(wr[key])


# --------------------------------------------------------------------------- 9. cached RelationshipChance reuse


def test_relationship_score_schedules_reuses_chances_identically():
    """Passing precomputed RelationshipChance laws from an earlier RelationshipEvidence produces identical pair and
    trio log likelihoods to fresh scoring."""
    sample_ids, contigs, prepared = _synthetic_cohort(seed=439, n_contigs=2, n_bins=40)
    params = builders.fast_parameters()
    req_base = RelationshipRequest(
        sample_ids, contigs, np.array([[0, 8], [5, 12]], dtype=np.int64), np.zeros((0, 3), dtype=np.int64)
    )
    ev_base = stage_rel.run(prepared[0], params, req_base, 0)

    req_extra = RelationshipRequest(
        sample_ids,
        contigs,
        np.array([[8, 9], [8, 10], [12, 13]], dtype=np.int64),
        np.array([[8, 9, 10], [12, 13, 14]], dtype=np.int64),
    )
    fresh = stage_rel.run(prepared[0], params, req_extra, 0)
    reused = stage_rel.run(prepared[0], params, req_extra, 0, chances=ev_base.components)

    # Identical (q, s, qt, st) laws -> same HMM sums (within rounding only).
    np.testing.assert_allclose(reused.pair_log_likelihoods, fresh.pair_log_likelihoods, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(reused.trio_log_likelihoods, fresh.trio_log_likelihoods, rtol=1e-9, atol=1e-10)
    # Changing reference_triples refuses reuse and recomputes with the new triple count.
    other_params = replace(params, relationship=replace(params.relationship, reference_triples=50))
    recomputed = stage_rel.run(prepared[0], other_params, req_extra, 0, chances=ev_base.components)
    assert len(recomputed.components[0].reference_triples) == 50


# --------------------------------------------------------------------------- 10. stage orchestration (_release)


@pytest.fixture(scope="module")
def stage_release_fixture(synthetic_cohort):
    from haplotype_reconstruction.stages.pedigree import decision as stage_decision

    sample_ids, contigs, prepared = synthetic_cohort
    base = builders.fast_parameters()
    params = replace(base, order=replace(base.order, full_sweeps=500))
    scores = builders.pedigree_scores(
        parents={8: (0,), 12: (5, 6)},
        n=len(sample_ids),
        units=14,
        sample_ids=sample_ids,
        parameters=params,
        panel=np.array([[12, 5, 6]], dtype=np.int64),
    )
    scores = replace(scores, real_contigs=contigs)
    decided = builders.decide(scores, params)
    observed = np.full((len(contigs), len(sample_ids)), 100, dtype=np.int64)
    dummy_identities = stage_decision.PedigreeDependencies(
        eligibility="e",
        panel="p",
        relatedness_families="r",
        prepared=tuple((c, f"prep-{c}") for c in contigs),
        floored_scores=tuple((c, f"score-{c}") for c in contigs),
    )
    return stage_decision, sample_ids, contigs, prepared, params, scores, decided, observed, dummy_identities


def test_decision_stage_release_fast_path_skips_discovery(stage_release_fixture):
    """stages.pedigree.decision._release skips witness_pairs / witness_trios when relatedness already supplies >=2 witnesses."""
    stage_decision, sample_ids, contigs, prepared, params, scores, decided, observed, dummy_identities = stage_release_fixture
    rel_full = builders.family_relatedness(sample_ids, {8: 0, 9: 0, 10: 0, 11: 0, 12: 1, 13: 1, 14: 1, 15: 1})
    req_full = ped_run.exclusion_request(decided, contigs, rel_full, params, [2.0] * len(contigs))
    rel_ev_full = _score_relationship(prepared, req_full.relationship, params)
    inputs_full = stage_decision.DecisionStageInputs(
        scores, contigs, prepared, rel_full, observed, {}, dummy_identities, {}
    )
    veto_full, keys_full = _run_release_graph(
        stage_decision, inputs_full, params, decided, req_full, rel_ev_full, cores=4
    )
    assert not any(k.unit in ("witness_pairs", "witness_trios") for k in keys_full)
    assert veto_full.parents[8].tolist() == [-1, -1]
    assert set(veto_full.parents[12].tolist()) == {5, 6}


def test_decision_stage_release_discovery_path_withholds_double_grandparent(stage_release_fixture):
    """stages.pedigree.decision._release expands witness_pairs -> witness_trios -> family_transmission when <2 witnesses
    and withholds the zero-IBD0 double-grandparent edge while keeping true parents."""
    stage_decision, sample_ids, contigs, prepared, params, scores, decided, observed, dummy_identities = stage_release_fixture
    rel_frag = builders.family_relatedness(sample_ids, {})
    req_frag = ped_run.exclusion_request(decided, contigs, rel_frag, params, [2.0] * len(contigs))
    rel_ev_frag = _score_relationship(prepared, req_frag.relationship, params)
    inputs_frag = stage_decision.DecisionStageInputs(
        scores, contigs, prepared, rel_frag, observed, {}, dummy_identities, {}
    )
    veto_frag, keys_frag = _run_release_graph(
        stage_decision, inputs_frag, params, decided, req_frag, rel_ev_frag, cores=4
    )
    assert any(k.unit == "witness_pairs" for k in keys_frag)
    assert any(k.unit == "witness_trios" for k in keys_frag)
    assert any(k.unit == "family_transmission" for k in keys_frag)
    assert veto_frag.parents[8].tolist() == [-1, -1]
    assert set(veto_frag.parents[12].tolist()) == {5, 6}


def test_decision_stage_both_maps_veto_and_applied_share_graph_without_collision(stage_release_fixture):
    """Running a both-maps veto chain (_veto_call, round='veto') followed by the applied chain (round='')
    inside ONE run_graph with fragmented relatedness runs witness discovery twice with zero TaskKey,
    RecordKey, or ResidentRef collisions."""
    from haplotype_reconstruction.core.kernels import declarations
    from haplotype_reconstruction.stages.framework import ResultRef

    stage_decision, sample_ids, contigs, prepared, params, scores, decided, observed, dummy_identities = stage_release_fixture
    rel_frag = builders.family_relatedness(sample_ids, {})
    req_frag = ped_run.exclusion_request(decided, contigs, rel_frag, params, [2.0] * len(contigs))
    rel_ev_frag = _score_relationship(prepared, req_frag.relationship, params)
    inputs_frag = stage_decision.DecisionStageInputs(
        scores, contigs, prepared, rel_frag, observed, {}, dummy_identities, {}
    )
    cores = _available_threads(4)
    veto_task = Task(
        TaskKey("pedigree", "decision.veto"),
        stage_decision._veto_call,
        args=(stage_decision._release, inputs_frag, params, decided, req_frag, rel_ev_frag),
        kwargs=dict(veto_only=True),
        affinity=stage_decision._AFFINITY,
        resources=ResourceRequest(max_cores=cores),
        thread_argument="workers",
    )
    applied_task = Task(
        TaskKey("pedigree", "decision.applied"),
        stage_decision._release,
        args=(inputs_frag, params, decided, req_frag, rel_ev_frag),
        kwargs=dict(veto=ResultRef(veto_task.key)),
        depends_on=(veto_task.key,),
        affinity=stage_decision._AFFINITY,
        resources=ResourceRequest(max_cores=cores),
        thread_argument="workers",
    )
    preload = tuple(
        sorted(
            {
                "haplotype_reconstruction.stages.pedigree.decision",
                *(entry.module for entry in declarations() if entry.cache),
            }
        )
    )
    visited: list[TaskKey] = []
    results = run_graph(
        [veto_task, applied_task],
        cores=cores,
        in_process=True,
        preload=preload,
        on_task=lambda task, _reply: visited.append(task.key),
    )
    veto_out = results[veto_task.key]
    applied_ped = results[applied_task.key]
    # Both rounds executed witness_pairs and witness_trios under distinct rounds without collision.
    assert any(k.unit == "witness_pairs" and "veto" in k.round for k in visited)
    assert any(k.unit == "witness_trios" and "veto" in k.round for k in visited)
    assert any(k.unit == "witness_pairs" and k.round == "" for k in visited)
    assert any(k.unit == "witness_trios" and k.round == "" for k in visited)
    assert veto_out.parents[8].tolist() == [-1, -1]
    assert set(veto_out.parents[12].tolist()) == {5, 6}
    assert applied_ped.calls.parents[8].tolist() == [-1, -1]
    assert set(applied_ped.calls.parents[12].tolist()) == {5, 6}
