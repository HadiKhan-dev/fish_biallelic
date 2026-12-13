"""PD23: sibling-as-parent guard (family membership & linked-member cleaning, fixed cyclic ring partner selection without
refilling, frozen relationship requests, contig-summed process margins before max, the run's isotonic empirical-Bayes
witness prior and its prices, family check & witness set-aside, multi-pass fixed point with irreversible withdrawals,
application to calls/edges/views) and the PD29 transmission vote's per-segment role prior."""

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
    GuardRecord,
    GuardRelatedness,
    ParentEdges,
    PedigreeCalls,
    RelationshipEvidence,
    SibshipPrior,
)
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.science.pedigree import family_transmission, guard, sibship, views
from haplotype_reconstruction.science.pedigree.orientation import unit_failure

pytestmark = pytest.mark.method_unit("pd23")


UNITS = builders.SUPPORT_UNITS


def _prior(lower, shares, upper=None, pairs=None):
    """A SibshipPrior with the given block lower supports and shares (support ranges and counts are reported only)."""
    lower = np.asarray(lower, dtype=np.float64)
    shares = np.asarray(shares, dtype=np.float64)
    count = np.full(len(lower), 10, dtype=np.int64) if pairs is None else np.asarray(pairs, dtype=np.int64)
    upper = lower.copy() if upper is None else np.asarray(upper, dtype=np.float64)
    return SibshipPrior(lower, upper, count, shares * (count + 2) - 1, shares, UNITS)


# Three blocks at the support cuts of the 4.17 bands, with the 4.17 shares: the prices of these hand-derived fixtures.
BANDED = _prior([0.0, 0.5, 0.75], [0.67, 0.96, 0.99])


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


def test_decide_hand_derived_witness_prices_family_check_set_aside_and_thresholds():
    """Exact verification of PD23 witness pricing from a witness prior's blocks (block lower ends, NaN support), the
    even-count median family check, set-aside counts, against/supporting counts, single-witness bound, and
    pair/family/untested classifications."""
    ids = builders.names(7)
    params = builders.fast_parameters()
    rp = params.relationship
    prices = [math.log(p / (1.0 - p)) for p in BANDED.probability]
    thr = rp.withholding_score

    # Child 1 has family members {1, 2, 3, 4, 5}; test edge (0 -> 1).
    # Member supports: c=1 has 0.90; w=2 has NaN (read as 0: block 0), w=3 has 0.50 (a block's lower end -> block 1),
    # w=4 has 0.75 (lower end -> block 2), w=5 has 0.85 (block 2).
    # Child 6 has NO family (family = -1): test edges (0 -> 6) with m = 0 (untested) and (2 -> 6) with m = -1 (kept).
    support = np.array([0.90, 0.90, np.nan, 0.50, 0.75, 0.85, 0.90])
    rel = GuardRelatedness(ids, np.array([-1, 0, 0, 0, 0, 0, -1], dtype=np.int64), support, UNITS)
    families = guard.edge_families(ids, [0, 0, 2], [1, 6, 6], rel, params, cleaning_edges=set())

    # Set margins for edge 0 -> 1:
    # Pair margin m = -1.0.
    # Witnesses for 1 are (2, 3, 4, 5). Each has 3 ring partners (all other 3 witnesses; odd count=3 -> exact median).
    # - w=2 (block 0, price=prices[0]~0.708): d_par = -5.0 (<= -price), d_sib = -5.0 (<= -price) -> v=0, set_aside += 1
    # - w=3 (block 1, price=prices[1]~3.178): family check median = -4.0 < -price -> family_contradicts -> v=0,
    #   set_aside += 1
    # - w=4 (block 2, price=prices[2]~4.595): d_par = -2.0, d_sib = 0.0 -> v = max(-2, -4.595) - max(0, -4.595) = -2.0
    #   (against)
    # - w=5 (block 2, price=prices[2]~4.595): d_par = 0.0, d_sib = -10.0 -> v = 0 - (-4.595) = +4.595 (supporting)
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
    votes = guard.decide(families, pair_m, trio_m, params, support, BANDED)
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
    v_one = guard.decide(fam_one, {(0, 1): -2.0, (0, 2): -100.0}, {(0, 1, 2): 0.0}, params, rel_one.member_support,
                         BANDED)[0]
    assert v_one.call == guard.KEPT  # -2.0 - 4.595 = -6.595 > -6.907

    rel_two = builders.family_relatedness(ids[:4], {1: 0, 2: 0, 3: 0}, support=0.99)
    fam_two = guard.edge_families(ids[:4], [0], [1], rel_two, params, cleaning_edges=set())
    v_two = guard.decide(
        fam_two,
        {(0, 1): 0.0, (0, 2): -100.0, (0, 3): -100.0},
        {(0, 1, 2): 0.0, (0, 1, 3): 0.0, (1, 2, 3): 0.0},
        params,
        rel_two.member_support,
        BANDED,
    )[0]
    assert v_two.call == guard.WITHHELD and v_two.withholding_basis == "family"
    assert v_two.score < -thr


def test_fixed_point_cascading_and_irreversible_withdrawals_and_apply_calls():
    """Verify multi-pass convergence where pass-1 withdrawal frees linked witnesses causing a pass-2 withdrawal, AND
    irreversible withdrawal where a pass-1 withdrawn edge's final-premise evidence_call turns back to 'kept' while its
    call remains 'withheld' at withdrawal_iteration=1; each pass prices witnesses by its own estimated prior; verify
    apply_calls preserves slot 1 and complete view."""
    ids = builders.names(20)
    params = builders.fast_parameters()
    # Family 0 holds samples 2, 3, 4, 5; family 1 holds samples 7-18 (one edge 19 -> 7), all at support 0.99. Every
    # ring trio inside a family is strongly sib-feasible (FEASIBLE leads by 10 nats), so every checked (child, witness)
    # pair passes and the one-block prior is (n + 1) / (n + 2) for n checked pairs: pass 1 has 13 (child 4's two and
    # family 1's 11; linked 3 and 4 leave children 2 and 5 a single unchecked witness), price ln 14 = 2.64; passes 2
    # and 3 have 19 (children 2 and 5 regain 3 and 4 after 3 -> 4 is withdrawn), price ln 20 = 3.00.
    # Pass 1: 0 -> 2 is withheld at -5 - 2.64 = -7.64 (family) and 3 -> 4 by its pair margin; 1 -> 5 (-2 - 2 = -4) is
    # kept. Pass 2: the freed witnesses 3 and 4 support 0 -> 2 (-5 + 3.0, kept under final premises) and vote
    # against 1 -> 5 (-2 - 2 - 2 x 3.0 = -10, withheld). The independent 6 -> 5 edge survives in slot one.
    family0, family1 = (2, 3, 4, 5), tuple(range(7, 19))
    rel = builders.family_relatedness(ids, {**{m: 0 for m in family0}, **{m: 1 for m in family1}}, support=0.99)
    edges = ParentEdges(
        ids,
        parents=np.array([0, 3, 1, 6, 19], dtype=np.int64),
        children=np.array([2, 4, 5, 5, 7], dtype=np.int64),
        slots=np.array([0, 0, 0, 1, 0], dtype=np.int64),
        observed_parent_minimum=np.array([0, 0, 1, 0, 1, 2, 0, 1] + [0] * 12, dtype=np.int64),
        observed_parent_maximum=np.array([2, 2, 1, 2, 1, 2, 2, 1] + [2] * 12, dtype=np.int64),
    )
    families = guard.edge_families(ids, edges.parents, edges.children, rel, params)
    req = guard.relationship_request(families, ids, ("chr1",), params)

    pair_m = {
        (0, 2): -5.0,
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
        (0, 2, 3): -10.0,  # for E0 (0->2): dpar(3,0)=0, dsib(2,0,3)=-10 -> v3 = +price (supporting!)
        (0, 2, 4): -10.0,  # for E0 (0->2): dpar(4,0)=0, dsib(2,0,4)=-10 -> v4 = +price (supporting!)
        (0, 2, 5): 0.0,    # for E0 (0->2): dpar(5,0)=-4.5, dsib=0 -> v5 = -price (against!)
    }

    def trio_margin(key):
        if key in trio_m:
            return trio_m[key]
        return 10.0 if set(key) <= set(family0) or set(key) <= set(family1) else 0.0

    records = builders.relationship_records(req, pair_margin=lambda k: pair_m.get(k, 0.0), trio_margin=trio_margin)

    rec = guard.fixed_point(edges, rel, req, records, params)
    assert rec.cleaning_converged is True
    assert rec.cleaning_iterations == 3  # pass 1 withdraws E0 & E1, pass 2 withdraws E2, pass 3 fixed point
    assert rec.cleaning_iteration_bound == len(edges.parents) + 1
    # The record keeps the final pass's prior: one block of 19 passing checks at support 0.99, (19 + 1) / (19 + 2) up to
    # the posterior pass probability of a +10-nat check (about 1 - 2e-6 each).
    assert rec.sibship.pairs.tolist() == [19]
    np.testing.assert_allclose(rec.sibship.probability, [20.0 / 21.0], rtol=0, atol=1e-4)
    assert rec.sibship.support_lower.tolist() == [0.99]  # a copied input support: exact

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
    # E3 (6->5) and the independent family's edge are retained.
    assert by_edge[(6, 5)].call == guard.KEPT
    assert by_edge[(19, 7)].call == guard.KEPT

    # apply_calls: withdraws affected calls, preserves surviving slot 1 WITHOUT renumbering, sets bounds [survivors, 2].
    state = np.zeros(20, dtype=np.int8)
    state[[2, 4, 7]] = M1
    state[5] = M2
    parents = np.full((20, 2), -1, dtype=np.int64)
    parents[2] = [0, -1]
    parents[4] = [3, -1]
    parents[5] = [1, 6]
    parents[7] = [19, -1]
    calls_b = PedigreeCalls(state, parents, ("ok",) * 20)
    g_b, g_edges = guard.apply_calls(calls_b, edges, rec)

    # Children 2, 4, 5 had a withheld edge -> unresolved in released calls; child 7 keeps its call.
    for c in (2, 4, 5):
        assert g_b.state[c] == UNRESOLVED and g_b.status[c] == guard.STATUS
    assert g_b.state[7] == M1
    # The surviving 6 -> 5 edge keeps its original slot one.
    assert g_edges.parents.tolist() == [6, 19]
    assert g_edges.children.tolist() == [5, 7]
    assert g_edges.slots.tolist() == [1, 0]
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
    # - child 4: parent 1 WITHHELD -> child 4 cleared in relationships, candidate list kept, complete untouched!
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
    assert guarded.relationships[2].relationship_basis == "family"
    assert guarded.relationships[3].relationship_basis == "pair_only"
    assert guarded.relationships[5].relationship_basis == ""  # M0 has no released parent
    assert guarded.relationships[4].parent_state == UNRESOLVED
    assert guarded.relationships[4].inference_status == guard.STATUS
    # Candidate list retains the pre-guard candidates for child 4.
    assert guarded.candidate_sets[4].configuration_candidates == pre_views.candidate_sets[4].configuration_candidates
    # Complete view is unchanged by the guard.
    assert guarded.complete_relationships == pre_views.complete_relationships


# --- The run's witness prior (science.pedigree.sibship) ------------------------------------------------------------


def _em(margins, iterations=20000):
    """Plain expectation-maximisation of pi = (sum sigmoid(y + logit pi) + 1) / (n + 2) from 1/2 (reference path)."""
    y = np.asarray(margins, dtype=np.float64)
    pi = 0.5
    for _ in range(iterations):
        pi = (float((1.0 / (1.0 + np.exp(-(y + math.log(pi / (1.0 - pi)))))).sum()) + 1.0) / (len(y) + 2.0)
    return pi


def test_block_share_is_the_fixed_point_of_the_rule_of_succession():
    """A block's share solves pi = (sum r_i + 1) / (n + 2), r_i = sigmoid(y_i + logit pi): decisive checks give the rule
    of succession (k passes of n: (k + 1) / (n + 2)), uninformative checks 1/2, and mixed margins the EM fixed point."""
    # Decisive checks (|y| = 40 nats): 7 of 10 pass -> 8 / 12; every pass -> 11 / 12; none -> 1 / 12.
    passes, pi = sibship.block_share(np.array([40.0] * 7 + [-40.0] * 3))
    # Iterative root, decisive margins: within 1e-9 of the closed form (rounding only).
    np.testing.assert_allclose([passes, pi], [7.0, 8.0 / 12.0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(sibship.block_share(np.full(10, 40.0))[1], 11.0 / 12.0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(sibship.block_share(np.full(10, -40.0))[1], 1.0 / 12.0, rtol=0, atol=1e-9)
    # Uninformative checks: the root of a symmetric equation, found by bisection (rounding only).
    np.testing.assert_allclose(sibship.block_share(np.zeros(6))[1], 0.5, rtol=0, atol=1e-10)
    # Mixed margins: the bisection root agrees with a long plain EM iteration and satisfies the fixed-point equation.
    rng = np.random.default_rng(23)
    y = rng.normal(1.0, 3.0, size=40)
    passes, pi = sibship.block_share(y)
    r = 1.0 / (1.0 + np.exp(-(y + math.log(pi / (1.0 - pi)))))
    np.testing.assert_allclose(pi, (r.sum() + 1.0) / (len(y) + 2.0), rtol=0, atol=1e-10)
    np.testing.assert_allclose(passes, r.sum(), rtol=0, atol=1e-8)
    np.testing.assert_allclose(pi, _em(y), rtol=0, atol=1e-8)
    # The share stays inside the rule of succession's bounds for any margins.
    assert 1.0 / 42.0 <= pi <= 41.0 / 42.0


def test_isotonic_estimate_known_pass_shares_ties_and_monotone_repair():
    """Hand-derived blocks: pairs of equal support form one atom; level sets of the pass signs; each block's share by
    the rule of succession; a later block whose share falls below an earlier one is pooled with it."""
    # Low support 0.2: 10 pairs, 3 pass; high support 0.9: 20 pairs, all pass (decisive margins, 40 nats).
    support = np.array([0.2] * 10 + [0.9] * 20)
    margins = np.array([40.0] * 3 + [-40.0] * 7 + [40.0] * 20)
    prior = sibship.estimate(support, margins, UNITS)
    assert prior.pairs.tolist() == [10, 20]
    # Closed forms (3 + 1) / 12 and 21 / 22; decisive margins leave only rounding.
    np.testing.assert_allclose(prior.probability, [4.0 / 12.0, 21.0 / 22.0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(prior.support_lower, [0.2, 0.9], rtol=0, atol=0)  # copied inputs: exact
    np.testing.assert_allclose(prior.support_upper, [0.2, 0.9], rtol=0, atol=0)
    # Input order is immaterial for decisive data (the same blocks and shares).
    order = np.random.default_rng(5).permutation(len(support))
    again = sibship.estimate(support[order], margins[order], UNITS)
    # Computed shares: only the summation order inside a block can differ (rounding).
    np.testing.assert_allclose(again.probability, prior.probability, rtol=1e-9, atol=1e-10)
    # Monotone repair: 19 of 20 pass at support 0.2 (pass share 0.95), 1 of 1 at 0.9 (1.0): the pass signs increase,
    # but the shares (20 / 22 against 2 / 3) would decrease, so the blocks pool: 20 of 21 -> 21 / 23.
    support = np.array([0.2] * 20 + [0.9])
    margins = np.array([40.0] * 19 + [-40.0] + [40.0])
    prior = sibship.estimate(support, margins, UNITS)
    assert prior.pairs.tolist() == [21]
    np.testing.assert_allclose(prior.probability, [21.0 / 23.0], rtol=0, atol=1e-9)
    np.testing.assert_allclose([prior.support_lower[0], prior.support_upper[0]], [0.2, 0.9], rtol=0, atol=0)
    # Exact-zero margins carry no evidence and are left out; NaN support is read as 0.
    prior = sibship.estimate(np.array([np.nan, 0.5, 0.5]), np.array([40.0, 0.0, 40.0]), UNITS)
    assert prior.pairs.tolist() == [2]
    np.testing.assert_allclose([prior.support_lower[0], prior.support_upper[0]], [0.0, 0.5], rtol=0, atol=0)
    # No checked pair, or only exact-zero margins: no block (each witness is then priced at its own support).
    assert len(sibship.estimate(np.zeros(0), np.zeros(0), UNITS).probability) == 0
    assert len(sibship.estimate(np.array([0.5, 0.9]), np.zeros(2), UNITS).probability) == 0


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_isotonic_estimate_is_non_decreasing_and_covers_every_checked_pair(seed):
    """Random supports (with ties) and margins: the shares never decrease with support, the blocks are ordered and
    disjoint, every nonzero-margin pair is in exactly one block, and every share lies in (0, 1)."""
    rng = np.random.default_rng(seed)
    n = 300
    support = np.round(rng.uniform(0.0, 1.0, size=n), 2)
    margins = rng.normal(0.0, 6.0, size=n) + 8.0 * (support - 0.5)
    margins[rng.random(n) < 0.05] = 0.0
    prior = sibship.estimate(support, margins, UNITS)
    assert np.all(np.diff(prior.probability) >= 0.0)
    assert np.all(prior.support_lower <= prior.support_upper)
    assert np.all(prior.support_upper[:-1] < prior.support_lower[1:])
    assert int(prior.pairs.sum()) == int(np.count_nonzero(margins))
    assert np.all((prior.probability > 0.0) & (prior.probability < 1.0))
    # Each block's share is its own fixed point.
    keep = margins != 0.0
    for k in range(len(prior.probability)):
        inside = keep & (support >= prior.support_lower[k]) & (support <= prior.support_upper[k])
        assert int(inside.sum()) == int(prior.pairs[k])
        np.testing.assert_allclose(prior.probability[k], sibship.block_share(margins[inside])[1], rtol=0, atol=1e-10)


def test_isotonic_estimate_recovers_simulated_family_shares():
    """A synthetic family set with known full-sib shares by support (0.3 below 0.5, 0.98 above 0.75; checks of a full
    sib centred at +6 nats, of a non-sib at -6, sd 2): the pair-weighted share in each group is within sampling
    error of the truth, and the low group is priced at zero while the high group carries a positive price."""
    rng = np.random.default_rng(433)
    low_s = rng.uniform(0.05, 0.5, size=400)
    high_s = rng.uniform(0.75, 1.0, size=400)
    low_sib = rng.random(400) < 0.3
    high_sib = rng.random(400) < 0.98
    support = np.concatenate([low_s, high_s])
    sib = np.concatenate([low_sib, high_sib])
    margins = np.where(sib, 6.0, -6.0) + rng.normal(0.0, 2.0, size=800)
    prior = sibship.estimate(support, margins, UNITS)
    assert np.all(np.diff(prior.probability) >= 0.0)
    shares = np.array([sibship.share(prior, s) for s in support])
    # Sampling sd of a share at n = 400: 0.023 (0.3) and 0.007 (0.98); tolerances are about 3 sd.
    assert abs(shares[:400].mean() - low_sib.mean()) < 0.07
    assert abs(shares[400:].mean() - high_sib.mean()) < 0.02
    assert sibship.witness_price(prior, 0.2) == 0.0
    assert sibship.witness_price(prior, 0.9) > 3.0


def test_witness_price_reads_the_step_function():
    """A support below the first block takes the first block; one between blocks the block below; NaN reads as 0; the
    price is max(0, logit pi)."""
    prior = _prior([0.2, 0.6], [0.4, 0.95], upper=[0.5, 0.9])
    assert sibship.share(prior, 0.0) == 0.4 and sibship.share(prior, float("nan")) == 0.4
    assert sibship.share(prior, 0.55) == 0.4  # in the gap between blocks: the block below
    assert sibship.share(prior, 0.6) == 0.95 and sibship.share(prior, 1.0) == 0.95
    assert sibship.witness_price(prior, 0.3) == 0.0  # share below 1/2: no vote (a literal zero)
    np.testing.assert_allclose(sibship.witness_price(prior, 0.7), math.log(0.95 / 0.05), rtol=1e-9, atol=0)
    # A block whose share is at most 1/2 is not floored at the witness's support: the run's own checks lower the price.
    assert sibship.witness_price(_prior([0.0], [0.25]), 0.95) == 0.0


def test_no_nonzero_signed_check_prices_each_witness_by_the_rule_of_succession_on_its_support():
    """Without blocks (no checked pair in the run, or every signed median exactly 0) a witness of support s, a share of
    U support units, has the share (s U + 1) / (U + 2): price 0 at or below s = 1/2 and at most ln(U + 1), reached at
    s = 1, so even a support of 1 leaves the vote capped; NaN support reads as 0."""
    empty = sibship.estimate(np.zeros(0), np.zeros(0), UNITS)
    assert empty.support_units == UNITS
    for s in (0.0, 0.3, 0.5, 0.9, 1.0):
        # closed form (rounding only)
        np.testing.assert_allclose(sibship.share(empty, s), (s * UNITS + 1.0) / (UNITS + 2.0), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(sibship.share(empty, float("nan")), 1.0 / (UNITS + 2.0), rtol=1e-9, atol=1e-10)
    assert sibship.witness_price(empty, 0.3) == 0.0 and sibship.witness_price(empty, 0.5) == 0.0  # literal zeros
    np.testing.assert_allclose(sibship.witness_price(empty, 0.9), math.log((0.9 * UNITS + 1.0) / (0.1 * UNITS + 1.0)),
                               rtol=1e-9, atol=0)
    top = sibship.witness_price(empty, 1.0)
    assert math.isfinite(top)
    np.testing.assert_allclose(top, math.log(UNITS + 1.0), rtol=1e-9, atol=0)
    assert all(sibship.witness_price(empty, s) <= top for s in np.linspace(0.0, 1.0, 101))
    # No support units: the rule of succession with no trials, 1/2 at every support (price 0).
    assert sibship.witness_price(sibship.estimate(np.zeros(0), np.zeros(0), 0), 1.0) == 0.0
    # A lone witness at support 1 votes at most ln(U + 1): d_par = -30, d_sib = -2 gives -ln(U + 1) + 2, not -28.
    ids = builders.names(3)
    params = builders.fast_parameters()
    rel = builders.family_relatedness(ids, {1: 0, 2: 0}, support=1.0)
    families = guard.edge_families(ids, [0], [1], rel, params, cleaning_edges=set())
    vote = guard.decide(families, {(0, 1): -1.0, (0, 2): -30.0}, {(0, 1, 2): -2.0}, params, rel.member_support,
                        empty)[0]
    np.testing.assert_allclose(vote.score, -1.0 - math.log(UNITS + 1.0) + 2.0, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("pd29")
@pytest.mark.parametrize("support, units, call", [
    (0.9, 42, "withheld"), (1.0, 15, "withheld"), (0.9, 15, "kept"), (0.4, 42, "kept"),
])
def test_lone_unchecked_witness_withholds_a_sibling_as_parent_edge(support, units, call):
    """The review's sparse fixture: proposed parent p = 0, child c = 1 and one other witness w = 2 in one relatedness
    family, no second witness for a ring check, so the run has no checked pair. The pair margin is -5, d_par = -4,
    d_sib = 0. The witness's share is (s U + 1) / (U + 2) and the edge is withheld when its price exceeds
    withholding_score - 5 = 1.907 nats (a share above 0.871): at support 0.9 with U = 42 (TroMau's units; price 2.010,
    score -7.010) and at support 1 with U = 15 (price ln 16 = 2.773), then not released; kept at support 0.9 with
    U = 15 (price 1.758, score -6.758: one witness at that support and that few units cannot withhold alone) and at
    support 0.4 (share below 1/2: no vote)."""
    ids = builders.names(3)
    params = builders.fast_parameters()
    threshold = params.relationship.withholding_score
    edges = ParentEdges(ids, np.array([0], dtype=np.int64), np.array([1], dtype=np.int64), np.zeros(1, dtype=np.int64),
                        np.array([0, 1, 0], dtype=np.int64), np.full(3, 2, dtype=np.int64))
    observed = np.full((1, 3), 100, dtype=np.int64)
    rel = builders.family_relatedness(ids, {0: 0, 1: 0, 2: 0}, support=support, support_units=units)
    families = guard.edge_families(ids, edges.parents, edges.children, rel, params)
    req = guard.relationship_request(families, ids, ("chr1",), params)
    records = builders.relationship_records(req, pair_margin=lambda k: {(0, 1): -5.0, (0, 2): -4.0}.get(k, 0.0))
    rec = guard.fixed_point(edges, rel, req, records, params)
    assert len(rec.sibship.probability) == 0 and rec.sibship.support_units == units
    vote = rec.votes[0]
    assert vote.family.tested == (2,) and vote.call == call
    pi = (support * units + 1.0) / (units + 2.0)
    expected = -5.0 - max(0.0, math.log(pi / (1.0 - pi)))
    np.testing.assert_allclose(vote.score, expected, rtol=1e-9, atol=1e-10)  # closed form: rounding only
    assert abs(vote.score + threshold) > 0.03  # every case clears the threshold by a margin, not by rounding
    treq, witnesses = family_transmission.request(ids, ("chr1",), edges, rec, rel, req, records, observed, params)
    if call == guard.WITHHELD:
        assert witnesses == {} and len(treq.parents) == 0
        rec = family_transmission.apply(rec, treq, witnesses, (), params)
        calls = PedigreeCalls(np.array([0, M1, 0], dtype=np.int8), np.array([[-1, -1], [0, -1], [-1, -1]]),
                              ("ok",) * 3)
        released_calls, released = guard.apply_calls(calls, edges, rec)
        assert len(released.parents) == 0
        assert released_calls.state[1] == UNRESOLVED and released_calls.status[1] == guard.STATUS
    else:
        assert witnesses == {(0, 1): 1}  # one witness: below minimum_witnesses, the PD29 vote is untested


def test_strict_family_check_keeps_a_witness_exactly_at_a_positive_price():
    """The family check sets a witness aside only when d_fam < -c_w: at a positive price (share 0.99, c = ln 99) a
    check exactly at -c keeps the witness and its vote. Pair margin -7.5; witness 2 has d_par = 0 and d_sib = -6, so it
    contributes +c and the edge is kept at -7.5 + c; setting it aside at the tie would have withheld at -7.5."""
    ids = builders.names(4)
    params = builders.fast_parameters()
    prior = _prior([0.0], [0.99])
    rel = builders.family_relatedness(ids, {1: 0, 2: 0, 3: 0}, support=0.9)
    families = guard.edge_families(ids, [0], [1], rel, params, cleaning_edges=set())
    price = sibship.witness_price(prior, 0.9)
    # The tie is exact by construction: the trio margin is the very price the guard computes.
    vote = guard.decide(families, {(0, 1): -7.5, (0, 2): 0.0, (0, 3): 0.0},
                        {(0, 1, 2): -6.0, (0, 1, 3): 0.0, (1, 2, 3): -price}, params, rel.member_support, prior)[0]
    assert -7.5 < -params.relationship.withholding_score - 0.5  # the inclusive comparator's score withholds
    assert vote.call == guard.KEPT and vote.set_aside == 0 and vote.supporting == 1
    np.testing.assert_allclose(vote.score, -7.5 + price, rtol=1e-9, atol=1e-10)


@pytest.mark.method_unit("pd29")
def test_transmission_vote_keeps_a_zero_price_witness_whose_checks_are_signed_zeros():
    """At price 0 (a block share at most 1/2) a witness whose ring trios are exact signed zeros (d_fam = 0) is counted
    as set aside by the guard (both hypothesis margins at or below -0) but stays a PD29 witness: the transmission
    request applies only the strict family check, not the guard's set-aside condition (it depends on the parent
    under test)."""
    ids = builders.names(5)
    params = builders.fast_parameters()
    prior = _prior([0.0], [0.25])
    rel = builders.family_relatedness(ids, {1: 0, 2: 0, 3: 0, 4: 0})
    edges = ParentEdges(ids, np.array([0], dtype=np.int64), np.array([1], dtype=np.int64), np.zeros(1, dtype=np.int64),
                        np.array([0, 1, 0, 0, 0], dtype=np.int64), np.full(5, 2, dtype=np.int64))
    families = guard.edge_families(ids, edges.parents, edges.children, rel, params)
    req = guard.relationship_request(families, ids, ("chr1",), params)
    records = builders.relationship_records(req)  # every pair and trio feasible: signed margins exactly 0
    assert all(v == 0.0 for v in guard.signed_trio_margins(req, records).values())
    pair, trio = guard.summed_margins(req, records)
    votes = guard.decide(families, pair, trio, params, rel.member_support, prior)
    assert votes[0].set_aside == 3 and votes[0].call == guard.KEPT
    record = GuardRecord(tuple(votes), 1, True, 2, prior)
    observed = np.full((1, 5), 100, dtype=np.int64)
    treq, witnesses = family_transmission.request(ids, ("chr1",), edges, record, rel, req, records, observed, params)
    assert witnesses == {(0, 1): 3}
    assert treq.members.tolist() == [2, 3, 4]


def test_sibship_prior_pools_partners_per_pair_and_ignores_edge_order():
    """guard.sibship_prior: one checked pair per (child, witness), its margin the median of the signed ring-trio margins
    over the union of its partners, support the smaller member support; the same record whatever the edge order."""
    ids = builders.names(6)
    params = builders.fast_parameters()
    # One family {1, 2, 3, 4, 5}; two edges into child 1 from outside parents 0 and (inside) 5.
    support = np.array([np.nan, 0.9, 0.8, 0.7, 0.95, 0.6])
    rel = GuardRelatedness(ids, np.array([-1, 0, 0, 0, 0, 0], dtype=np.int64), support, UNITS)
    signed = {}
    for key in ((1, 2, 3), (1, 2, 4), (1, 2, 5), (1, 3, 4), (1, 3, 5), (1, 4, 5)):
        signed[key] = 4.0 if 2 in key else -1.0
    forward = guard.edge_families(ids, [0, 5], [1, 1], rel, params, cleaning_edges=set())
    backward = guard.edge_families(ids, [5, 0], [1, 1], rel, params, cleaning_edges=set())
    a = guard.sibship_prior(forward, signed, rel, params)
    b = guard.sibship_prior(backward, signed, rel, params)
    for name in ("support_lower", "support_upper", "pairs"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))  # copied supports and integer counts: exact
    for name in ("passes", "probability"):
        # computed (pairs enter in canonical order, so only rounding could differ)
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-9, atol=1e-10)
    # Pairs (1, 2), (1, 3), (1, 4), (1, 5) (5 is a witness of the edge from 0 only). The edge from 5 keeps 5 on the
    # ring but not among the partners, so the union over both edges is every other witness: (1, 2) has trios with 3,
    # 4, 5, all +4 (median +4, passes); (1, 3), (1, 4) and (1, 5) have one +4 trio (with 2) and two -1 (median -1).
    # Supports min(s_1 = 0.9, s_w): 0.8, 0.7, 0.9, 0.6. Pass signs in support order 0, 0, 1, 0: level sets
    # {0.6, 0.7} (0 of 2) and {0.8, 0.9} (1 of 2).
    assert a.pairs.tolist() == [2, 2]
    np.testing.assert_array_equal(a.support_lower, [0.6, 0.8])  # copied inputs: exact
    np.testing.assert_array_equal(a.support_upper, [0.7, 0.9])
    expected = [sibship.block_share(np.array([-1.0, -1.0]))[1], sibship.block_share(np.array([4.0, -1.0]))[1]]
    np.testing.assert_allclose(a.probability, expected, rtol=1e-9, atol=1e-10)  # same inputs, same order: rounding only
    assert expected[0] < expected[1]


@pytest.mark.method_unit("pd29")
def test_zero_price_sets_aside_only_witnesses_with_evidence_against_them():
    """When the run's share is at most 1/2 the price is 0: a witness whose family check shows no evidence against it
    stays a transmission witness, one with evidence against it is set aside (the check is strict, d_fam < -c_w)."""
    ids = builders.names(14)
    params = builders.fast_parameters()
    # Family A {1, 2, 3, 4} (edge 0 -> 1), family B {10, 11, 12, 13} (edge 9 -> 10), all at support 0.9.
    rel = builders.family_relatedness(ids, {**{m: 0 for m in (1, 2, 3, 4)}, **{m: 1 for m in (10, 11, 12, 13)}})
    edges = ParentEdges(ids, np.array([0, 9], dtype=np.int64), np.array([1, 10], dtype=np.int64),
                        np.zeros(2, dtype=np.int64), np.array([0] + [1] + [0] * 8 + [1] + [0] * 3, dtype=np.int64),
                        np.full(14, 2, dtype=np.int64))
    families = guard.edge_families(ids, edges.parents, edges.children, rel, params)
    req = guard.relationship_request(families, ids, ("chr1",), params)
    # Child 1: (1, 2) passes (trios with 3 and 4 lead by 30 nats), (1, 3) and (1, 4) fail (median of +30 and -60);
    # child 10: every check fails (-30). One pass in six decisive checks: share (1 + 1) / (6 + 2) = 1/4, price 0.
    trio_m = {(1, 2, 3): 30.0, (1, 2, 4): 30.0, (1, 3, 4): -60.0}

    def trio_margin(key):
        return trio_m.get(key, -30.0 if set(key) <= {10, 11, 12, 13} else 0.0)

    records = builders.relationship_records(req, trio_margin=trio_margin)
    rec = guard.fixed_point(edges, rel, req, records, params)
    assert rec.sibship.pairs.tolist() == [6]
    # decisive checks (margins of 15 to 30 nats: pass probabilities within 1e-6 of 0 or 1): the rule of succession
    np.testing.assert_allclose(rec.sibship.probability, [0.25], rtol=0, atol=1e-6)
    assert sibship.witness_price(rec.sibship, 0.9) == 0.0
    assert all(v.call == guard.KEPT for v in rec.votes)
    observed = np.full((1, len(ids)), 100, dtype=np.int64)
    _, witnesses = family_transmission.request(ids, ("chr1",), edges, rec, rel, req, records, observed, params)
    # Edge 0 -> 1 keeps witness 2 (no evidence against it) and sets aside 3 and 4; every witness of 9 -> 10 fails.
    assert witnesses[(0, 1)] == 1
    assert witnesses[(9, 10)] == 0


# --- PD29: the transmission vote's per-segment role prior ----------------------------------------------------------


@pytest.mark.method_unit("pd29")
def test_role_prior_is_the_segment_failure_probability_over_five():
    """rho_u = eps(L_u) / 5 at the relationship's failure process: 0.0363 for 1 Morgan, increasing with length and
    below 1/5 (the child role keeps 1 - eps); the log weights are ln rho and ln(1 - eps)."""
    params = builders.fast_parameters()
    rp = params.relationship
    lengths = np.array([0.0, 0.25, 1.0, 1.24, 3.0])
    rho = family_transmission.role_prior(lengths, params)
    eps = unit_failure(lengths, rp.failure_region_rate, rp.failure_region_length)
    # The subtraction form of the same law (cancellation at L = 0 costs up to ~1e-13 relative): within 1e-9.
    np.testing.assert_allclose(rho, eps / 5.0, rtol=1e-9, atol=0)
    log_role, log_child = family_transmission.role_log_weights(lengths, params)
    np.testing.assert_allclose(log_role, np.log(eps / 5.0), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(log_child, np.log1p(-eps), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(family_transmission.role_prior(1.0, params), 0.03634, rtol=0, atol=5e-5)
    assert np.all(np.diff(rho) > 0.0) and np.all((rho > 0.0) & (rho < 0.2))


@pytest.mark.method_unit("pd29")
def test_role_log_weights_stay_finite_where_the_failure_probability_rounds_to_0_or_1():
    """In log space the weights stay finite at the failure law's ends: a rate of 100 per Morgan makes eps(1 M) round to
    1 (ln rho -> -ln 5, ln(1 - eps) = -(ln 1.25 + 100)); a rate of 1e-12 makes eps tiny (ln rho near ln(rate (L + l)) -
    ln 5). A rate whose stationary failure probability rounds to 0 (1e-20) or a rate x length that overflows is
    refused by the parameters."""
    params = builders.fast_parameters()
    rp = params.relationship
    lengths = np.array([0.0, 1.0, 50.0])
    high = replace(params, relationship=replace(rp, failure_region_rate=100.0))
    assert unit_failure(np.array([1.0]), 100.0, rp.failure_region_length)[0] == 1.0  # the subtraction form rounds to 1
    log_role, log_child = family_transmission.role_log_weights(lengths, high)
    assert np.all(np.isfinite(log_role)) and np.all(np.isfinite(log_child))
    # Closed forms at the ends (rounding only).
    np.testing.assert_allclose(log_role[1:], -math.log(5.0), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(log_child, -(math.log1p(100.0 * rp.failure_region_length) + 100.0 * lengths),
                               rtol=1e-9, atol=1e-10)
    low = replace(params, relationship=replace(rp, failure_region_rate=1e-12))
    log_role, log_child = family_transmission.role_log_weights(lengths, low)
    assert np.all(np.isfinite(log_role)) and np.all(log_child < 0.0)
    np.testing.assert_allclose(log_role, np.log(1e-12 * (lengths + rp.failure_region_length)) - math.log(5.0),
                               rtol=1e-9, atol=1e-10)
    for rate, length in ((1e-20, rp.failure_region_length), (1e308, 10.0)):
        with pytest.raises(SettingsError, match="stationary failure probability"):
            replace(rp, failure_region_rate=rate, failure_region_length=length)


@pytest.mark.method_unit("pd29")
def test_segment_fit_receives_its_own_role_prior(monkeypatch):
    """segment_unit passes each segment the log role priors of its own length to the family models, finite also where
    the failure probability rounds to 1."""
    from types import SimpleNamespace

    seen = []

    def fake_models(*args, log_roles, **kwargs):
        seen.append(log_roles)
        return {name: (0.0,) for name in ("PAR", "REL", "UNR", "C")}

    monkeypatch.setattr(family_transmission, "family_models", fake_models)
    params = builders.fast_parameters()
    bins = 10
    schedule = SimpleNamespace(
        classes=np.zeros((3, bins), dtype=np.int64), known=np.ones((3, bins), dtype=np.bool_),
        pairs=np.zeros((3, bins, 2), dtype=np.int64), homologue_error=None, pair_error=None,
    )
    lengths = np.array([1.0, 0.4])
    plan = (np.zeros((2, bins), dtype=np.int64), np.array([0, 6, bins], dtype=np.int64), lengths)
    theta = np.full(bins - 1, 0.01)
    high = replace(params, relationship=replace(params.relationship, failure_region_rate=100.0))
    for config in (params, high):
        seen.clear()
        for u in range(2):
            family_transmission.segment_unit(schedule, plan, theta, (0, 1, 2), u, config, 0.01, 0.001)
        expected = np.column_stack(family_transmission.role_log_weights(lengths, config))
        # The same function on the same lengths (rounding only).
        np.testing.assert_allclose(np.asarray(seen), expected, rtol=1e-9, atol=1e-10)
        assert np.all(np.isfinite(np.asarray(seen)))
