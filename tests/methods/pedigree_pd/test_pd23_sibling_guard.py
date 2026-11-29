"""PD23: sibling-as-parent guard (family membership & linked-member cleaning, fixed cyclic ring partner selection without
refilling, frozen relationship requests, contig-summed process margins before max, support-band witness pricing, family
check & witness set-aside, multi-pass fixed point with irreversible withdrawals, and application to calls/edges/views)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

import pedigree_pd_builders as builders
from haplotype_reconstruction.contracts.pedigree import (
    M1,
    M2,
    NO_PARENT,
    UNRESOLVED,
    GuardRelatedness,
    ParentEdges,
    PedigreeCalls,
    RelationshipEvidence,
)
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.science.pedigree import guard, views

pytestmark = pytest.mark.method_unit("pd23")


def test_edge_families_ring_partner_window_and_frozen_request():
    """Verify sorted-identifier ring, linked-member cleaning, non-refilling cyclic partner window, and complete frozen
    relationship request covering linked members that can return in later passes."""
    ids = ("s0", "s1", "s2", "s3", "s4", "s5", "s6")
    # Relatedness family 0 holds s1, s2, s3, s4, s5, s6; s0 is outside.
    rel = builders.family_relatedness(ids, {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0})
    params = builders.fast_parameters(
        relationship=replace(builders.fast_parameters().relationship, sibship_check_partners=2)
    )

    # Mismatched sample_ids rejected.
    with pytest.raises(InputError, match="sample axis"):
        guard.edge_families(("a", "b"), [0], [1], rel, params)

    # Edges: (s2 -> s1) where s2 is inside family 0, and (s3 -> s4) linking s3 and s4 inside family 0.
    families = guard.edge_families(ids, [2, 3], [1, 4], rel, params)
    f0 = families[0]  # edge s2 -> s1
    assert f0.parent == 2 and f0.child == 1
    # Ring for child s1 is all other family members in sorted identifier order, INCLUDING proposed parent s2!
    assert f0.ring == (2, 3, 4, 5, 6)
    # Supported excludes child s1 and parent s2.
    assert f0.supported == (3, 4, 5, 6)
    # s3 and s4 are linked to each other by retained edge (3 -> 4), so both are dropped as "linked".
    assert f0.dropped == ((3, guard.LINKED), (4, guard.LINKED))
    assert f0.tested == (5, 6)

    # Fixed cyclic ring window of size P=2 after each witness, filtered to current witnesses (5, 6) WITHOUT refilling:
    # After 5 on ring (2, 3, 4, 5, 6): next 2 are (6, 2) -> keep {6} only (do NOT advance past 2!).
    # After 6 on ring (2, 3, 4, 5, 6): next 2 are (2, 3) -> neither in {5, 6} -> empty ()!
    partners = guard.check_partner_map(f0, limit=2, current=True)
    assert partners[5] == (6,)
    assert partners[6] == ()

    # Frozen relationship request must cover ALL supported members (including currently linked 3 and 4).
    req = guard.relationship_request(families, ids, ("chr1",), params)
    dyad_set = set(map(tuple, req.dyads.tolist()))
    trio_set = set(map(tuple, req.trios.tolist()))
    assert (1, 2) in dyad_set
    for w in (3, 4, 5, 6):
        assert tuple(sorted((w, 2))) in dyad_set
        assert tuple(sorted((1, 2, w))) in trio_set
    # Ring trio for linked witness 3: next 2 on ring (2,3,4,5,6) are (4, 5) -> (1, 3, 4) and (1, 3, 5) requested.
    assert (1, 3, 4) in trio_set and (1, 3, 5) in trio_set


def test_summed_margins_sums_contigs_before_taking_max_and_validates_request():
    """Summing 4-process log likelihoods across contigs before taking FEASIBLE - max(all 4) differs from summing
    per-contig margins when different alternative processes lead on different contigs."""
    ids = builders.names(3)
    rel = builders.family_relatedness(ids, {1: 0, 2: 0})
    params = builders.fast_parameters()
    families = guard.edge_families(ids, [0], [1], rel, params)
    req = guard.relationship_request(families, ids, ("chr1", "chr2"), params)

    # On chr1: process 0 = 0, process 1 = +4, process 2 = -10, process 3 = -10 (contig margin = -4).
    # On chr2: process 0 = 0, process 1 = -10, process 2 = +4, process 3 = -10 (contig margin = -4).
    # Summed over contigs: [0, -6, -6, -20] -> FEASIBLE is best, so summed margin = 0.0 (NOT -8.0!).
    p1 = np.tile([0.0, 4.0, -10.0, -10.0], (len(req.dyads), 1))
    p2 = np.tile([0.0, -10.0, 4.0, -10.0], (len(req.dyads), 1))
    t0 = np.tile([0.0, -10.0, -10.0, -10.0], (len(req.trios), 1))
    rec1 = RelationshipEvidence("chr1", ids, req.dyads, req.trios, p1, t0, ())
    rec2 = RelationshipEvidence("chr2", ids, req.dyads, req.trios, p2, t0, ())

    pair_m, _ = guard.summed_margins(req, (rec1, rec2))
    # Exact 0.0 because FEASIBLE (0) is strictly larger than all summed alternatives (-6, -6, -20).
    assert pair_m[(0, 1)] == 0.0

    # Validation refusals: wrong contig count or swapped contig order raises InputError.
    with pytest.raises(InputError):
        guard.summed_margins(req, (rec1,))
    with pytest.raises(InputError):
        guard.summed_margins(req, (rec2, rec1))


def test_decide_hand_derived_support_bands_family_check_set_aside_and_thresholds():
    """Exact verification of PD23 witness pricing, band boundaries, NaN support, even-count median family check,
    set-aside counts, against/supporting counts, single-witness bound, and pair/family/untested classifications."""
    ids = builders.names(7)
    params = builders.fast_parameters()
    rp = params.relationship  # bounds (0.5, 0.75), priors (0.67, 0.96, 0.99), withholding_score = log(1000)
    prices = [math.log(p / (1.0 - p)) for p in rp.sibship_prior]
    thr = rp.withholding_score

    # Child 1 has family members {1, 2, 3, 4, 5}; test edge (0 -> 1).
    # Member supports: c=1 has 0.90; w=2 has NaN (band 0), w=3 has 0.50 (exact bound -> band 1),
    # w=4 has 0.75 (exact bound -> band 2), w=5 has 0.85 (band 2).
    # Child 6 has NO family (family = -1): test edges (0 -> 6) with m = 0 (untested) and (2 -> 6) with m = -1 (kept).
    support = np.array([0.90, 0.90, np.nan, 0.50, 0.75, 0.85, 0.90])
    rel = GuardRelatedness(ids, np.array([-1, 0, 0, 0, 0, 0, -1], dtype=np.int64), support)
    families = guard.edge_families(ids, [0, 0, 2], [1, 6, 6], rel, params, cleaning_edges=set())

    # Set margins for edge 0 -> 1:
    # Pair margin m = -1.0.
    # Witnesses for 1 are (2, 3, 4, 5). Each has 3 ring partners (all other 3 witnesses; odd count=3 -> exact median).
    # - w=2 (band 0, price=prices[0]~0.708): d_par = -5.0 (<= -price), d_sib = -5.0 (<= -price) -> v=0, set_aside += 1!
    # - w=3 (band 1, price=prices[1]~3.178): family check median = -4.0 <= -price -> family_contradicts -> v=0, set_aside += 1!
    # - w=4 (band 2, price=prices[2]~4.595): d_par = -2.0, d_sib = 0.0 -> v = max(-2, -4.595) - max(0, -4.595) = -2.0 (against)
    # - w=5 (band 2, price=prices[2]~4.595): d_par = 0.0, d_sib = -10.0 -> v = 0 - (-4.595) = +4.595 (supporting)
    pair_m = {
        (0, 1): -1.0,
        (0, 2): -5.0,
        (0, 3): -1.0,
        (0, 4): -2.0,
        (0, 5): 0.0,
        (0, 6): 0.0,
        (2, 6): -1.0,
    }
    trio_m = {
        (0, 1, 2): -5.0,
        (0, 1, 3): 0.0,
        (0, 1, 4): 0.0,
        (0, 1, 5): -10.0,
        # Ring trios (1, w, w'): make all trios involving w=3 have margin -4.0 (contradicting w=3's family check),
        # while trios not involving 3 have margin 0.0 (so w=2,4,5 have 2 zeros and one -4.0 -> median 0.0!).
        (1, 2, 3): -4.0,
        (1, 2, 4): 0.0,
        (1, 2, 5): 0.0,
        (1, 3, 4): -4.0,
        (1, 3, 5): -4.0,
        (1, 4, 5): 0.0,
    }
    votes = guard.decide(families, pair_m, trio_m, params, support)
    v0, v_untested, v_kept_no_fam = votes

    expected_family_score = -2.0 + prices[2]
    expected_total = -1.0 + expected_family_score
    assert v0.set_aside == 2 and v0.against == 1 and v0.supporting == 1
    # Sum of closed-form terms; machine-epsilon tolerance.
    np.testing.assert_allclose(v0.family_score, expected_family_score, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(v0.score, expected_total, rtol=1e-9, atol=1e-10)
    assert v0.call == guard.KEPT and v0.relationship_basis == "pair_only" and v0.withholding_basis == "none"

    # Untested vs tested without family:
    assert v_untested.call == guard.UNTESTED and v_untested.relationship_basis == "pair_only"
    assert v_kept_no_fam.call == guard.KEPT and v_kept_no_fam.relationship_basis == "pair_only"

    # Single top-band witness cannot withhold when m > -(thr - top_price) ~ -2.31 nats; two top-band witnesses can!
    rel_one = builders.family_relatedness(ids[:3], {1: 0, 2: 0}, support=0.99)
    fam_one = guard.edge_families(ids[:3], [0], [1], rel_one, params, cleaning_edges=set())
    v_one = guard.decide(fam_one, {(0, 1): -2.0, (0, 2): -100.0}, {(0, 1, 2): 0.0}, params, rel_one.member_support)[0]
    assert v_one.call == guard.KEPT  # -2.0 - 4.595 = -6.595 > -6.908

    rel_two = builders.family_relatedness(ids[:4], {1: 0, 2: 0, 3: 0}, support=0.99)
    fam_two = guard.edge_families(ids[:4], [0], [1], rel_two, params, cleaning_edges=set())
    v_two = guard.decide(
        fam_two,
        {(0, 1): 0.0, (0, 2): -100.0, (0, 3): -100.0},
        {(0, 1, 2): 0.0, (0, 1, 3): 0.0, (1, 2, 3): 0.0},
        params,
        rel_two.member_support,
    )[0]
    assert v_two.call == guard.WITHHELD and v_two.withholding_basis == "family"
    assert v_two.score < -thr


def test_fixed_point_cascading_and_irreversible_withdrawals_and_apply_calls():
    """Verify multi-pass convergence where pass-1 withdrawal frees linked witnesses causing a pass-2 withdrawal, AND
    irreversible withdrawal where a pass-1 withdrawn edge's final-premise evidence_call turns back to 'kept' while its
    call remains 'withheld' at withdrawal_iteration=1; verify apply_calls preserves slot 1 and complete view."""
    ids = builders.names(7)
    params = builders.fast_parameters()
    # Family 0 holds samples 2, 3, 4, 5 (all top-band support 0.99 -> price ~ 4.595).
    # In pass one, linked siblings 3 and 4 are excluded as witnesses. The edge 0 -> 2 is then
    # withheld at -7.5 nats and 3 -> 4 is withheld by its pair margin. In pass two, the newly
    # available witnesses support 0 -> 2 and cause 1 -> 5 to be withheld. The independent
    # 6 -> 5 edge has no adverse witnesses and survives in slot one.
    rel = builders.family_relatedness(ids, {2: 0, 3: 0, 4: 0, 5: 0}, support=0.99)
    edges = ParentEdges(
        ids,
        parents=np.array([0, 3, 1, 6], dtype=np.int64),
        children=np.array([2, 4, 5, 5], dtype=np.int64),
        slots=np.array([0, 0, 0, 1], dtype=np.int64),
        observed_parent_minimum=np.array([0, 0, 1, 0, 1, 2, 0], dtype=np.int64),
        observed_parent_maximum=np.array([2, 2, 1, 2, 1, 2, 2], dtype=np.int64),
    )
    families = guard.edge_families(ids, edges.parents, edges.children, rel, params)
    req = guard.relationship_request(families, ids, ("chr1",), params)

    pair_m = {
        (0, 2): -3.0,
        (0, 3): 0.0,
        (0, 4): 0.0,
        (0, 5): -4.5,
        (3, 4): -10.0,
        (1, 5): -2.0,
        (1, 2): -2.0,
        (1, 3): -4.5,
        (1, 4): -4.5,
        (5, 6): -1.0,
    }
    trio_m = {
        (0, 2, 3): -10.0,  # for E0 (0->2): dpar(3,0)=0, dsib(2,0,3)=-10 -> v3 = +4.595 (supporting!)
        (0, 2, 4): -10.0,  # for E0 (0->2): dpar(4,0)=0, dsib(2,0,4)=-10 -> v4 = +4.595 (supporting!)
        (0, 2, 5): 0.0,    # for E0 (0->2): dpar(5,0)=-4.5, dsib=0 -> v5 = -4.5 (against!)
    }
    records = builders.relationship_records(
        req,
        pair_margin=lambda k: pair_m.get(k, 0.0),
        trio_margin=lambda k: trio_m.get(k, 0.0),
    )

    rec = guard.fixed_point(edges, rel, req, records, params)
    assert rec.cleaning_converged is True
    assert rec.cleaning_iterations == 3  # pass 1 withdraws E0 & E1, pass 2 withdraws E2, pass 3 fixed point
    assert rec.cleaning_iteration_bound == len(edges.parents) + 1

    by_edge = {(v.family.parent, v.family.child): v for v in rec.votes}
    # E0 (0->2): irreversible withdrawal from pass 1, even though final-premise evidence_call is 'kept'!
    assert by_edge[(0, 2)].call == guard.WITHHELD
    assert by_edge[(0, 2)].evidence_call == guard.KEPT
    assert by_edge[(0, 2)].withdrawal_iteration == 1
    assert by_edge[(0, 2)].withholding_basis == "family"
    # E1 (3->4): pair-basis withdrawal in pass 1.
    assert by_edge[(3, 4)].call == guard.WITHHELD and by_edge[(3, 4)].withholding_basis == "pair"
    assert by_edge[(3, 4)].withdrawal_iteration == 1
    # E2 (1->5): cascading withdrawal in pass 2 after 3 & 4 were unlinked.
    assert by_edge[(1, 5)].call == guard.WITHHELD and by_edge[(1, 5)].withholding_basis == "family"
    assert by_edge[(1, 5)].withdrawal_iteration == 2
    # E3 (0->5): retained on slot 1!
    assert by_edge[(6, 5)].call == guard.KEPT

    # apply_calls: withdraws affected calls, preserves surviving slot 1 WITHOUT renumbering, sets bounds [survivors, 2].
    calls_b = PedigreeCalls(
        np.array([0, 0, M1, 0, M1, M2, 0], dtype=np.int8),
        np.array([[-1, -1], [-1, -1], [0, -1], [-1, -1], [3, -1], [1, 6], [-1, -1]], dtype=np.int64),
        ("ok",) * 7,
    )
    calls_a = PedigreeCalls(calls_b.state.copy(), calls_b.parents.copy(), ("ok_a",) * 7)
    g_b, g_a, g_edges = guard.apply_calls(calls_b, calls_a, edges, rec)

    # Children 2, 4, 5 had a withheld edge -> unresolved in Tier B and Tier A.
    for c in (2, 4, 5):
        assert g_b.state[c] == UNRESOLVED and g_b.status[c] == guard.STATUS
        assert g_a.state[c] == UNRESOLVED and g_a.status[c] == guard.STATUS_A
    # The surviving 6 -> 5 edge keeps its original slot one.
    assert g_edges.parents.tolist() == [6]
    assert g_edges.children.tolist() == [5]
    assert g_edges.slots.tolist() == [1]
    assert g_edges.observed_parent_minimum[5] == 1 and g_edges.observed_parent_maximum[5] == 2
    assert g_edges.observed_parent_minimum[2] == 0 and g_edges.observed_parent_maximum[2] == 2
    assert g_edges.observed_parent_minimum[4] == 0 and g_edges.observed_parent_maximum[4] == 2


def test_apply_guard_views_relationship_basis_and_complete_invariance(family_release):
    """Verify views.apply_guard sets relationship_basis='family' iff every released parent has family evidence,
    clears withheld calls while retaining candidate lists, and leaves complete_relationships untouched."""
    from haplotype_reconstruction.contracts.pedigree import ChromosomeSummaryView, PedigreeReportInputs, RelativeContrasts, SearchDiagnosticView
    from haplotype_reconstruction.science.pedigree import api

    rel_dec = family_release["released"]
    dec = rel_dec.decision
    n = len(dec.scores.sample_ids)
    search = tuple(SearchDiagnosticView(i, n - 1, 0, 0, 0, 0.0, 0, -1, np.nan, np.nan, False) for i in range(n))
    chroms = (ChromosomeSummaryView("chr1", 1, 1, 100, None, 14.0),)
    rel_c = RelativeContrasts(
        np.empty((0, 2), np.int64), (), np.empty(0), np.empty(0),
        np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0),
    )
    pre_views = views.build(dec, rel_dec.count_release, search, chroms, builders.fast_parameters(), relative_contrasts=rel_c)

    # Craft a GuardRecord from rel_dec.guard:
    # - child 2: BOTH parents (0, 1) kept with relationship_basis='family' -> row gets 'family'
    # - child 3: parent 0 'family', parent 1 'pair_only' -> row gets 'pair_only' (requires EVERY parent to be 'family')
    # - child 4: parent 1 WITHHELD -> child 4 cleared in tier_b_relationships, candidate list kept, complete untouched!
    new_votes = []
    for v in rel_dec.guard.votes:
        p, c = v.family.parent, v.family.child
        if c == 2:
            new_votes.append(replace(v, call=guard.KEPT, relationship_basis="family"))
        elif c == 3:
            new_votes.append(replace(v, call=guard.KEPT, relationship_basis="family" if p == 0 else "pair_only"))
        elif c == 4 and p == 1:
            new_votes.append(replace(v, call=guard.WITHHELD, relationship_basis="", withdrawal_iteration=1,
                                     withholding_basis="family"))
        else:
            new_votes.append(replace(v, call=guard.KEPT, relationship_basis="pair_only"))
    custom_guard = replace(rel_dec.guard, votes=tuple(new_votes))

    guarded = views.apply_guard(pre_views, custom_guard)
    assert guarded.tier_b_relationships[2].relationship_basis == "family"
    assert guarded.tier_b_relationships[3].relationship_basis == "pair_only"
    assert guarded.tier_b_relationships[5].relationship_basis == ""  # M0 has no released parent
    assert guarded.tier_b_relationships[4].parent_state == UNRESOLVED
    assert guarded.tier_b_relationships[4].inference_status == guard.STATUS
    # Candidate list retains the pre-guard candidates for child 4.
    assert guarded.tier_b_candidate_sets[4].configuration_candidates == pre_views.tier_b_candidate_sets[4].configuration_candidates
    # Complete view is unchanged by the guard.
    assert guarded.complete_relationships == pre_views.complete_relationships
