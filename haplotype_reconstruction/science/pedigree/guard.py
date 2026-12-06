"""Painting relationship evidence on every pre-guard Tier-B edge (PD23).

The fixed point withdraws irreversibly, recomputing linked-family cleaning against
surviving edges. Likelihoods are summed over contigs before taking process margins;
all possible witnesses are scored once. Count release and call application retain
those withdrawals.
Method: docs/methods/pedigree.md#sibling-as-parent-guard.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ...contracts.pedigree import (
    NO_PARENT,
    UNRESOLVED,
    EdgeFamily,
    GuardRecord,
    GuardVote,
    ParentEdges,
    PedigreeCalls,
    RelationshipRequest,
)
from ...core.errors import InputError, InvariantError
from . import sibship
from .parameters import PedigreeParameters
from .relationship import evidence, signed_evidence

__all__ = [
    "edge_families", "relationship_request", "sibship_prior", "decide", "withheld_edges", "fixed_point", "apply_calls"
]
WITHHELD, KEPT, UNTESTED = "withheld", "kept", "untested"
LINKED = "linked"
STATUS = "tier_b_sibling_guard_withheld"


def edge_families(sample_ids, parents, children, relatedness, config: PedigreeParameters, *, cleaning_edges=None):
    """Whole relatedness families, without the proposed parent or linked members."""
    if tuple(relatedness.sample_ids) != tuple(sample_ids):
        raise InputError("the relatedness product's sample axis differs from the pedigree's")
    released = (
        set(zip(np.asarray(parents).tolist(), np.asarray(children).tolist(), strict=True))
        if cleaning_edges is None
        else set(cleaning_edges)
    )
    adjacent: dict[int, set[int]] = {}
    for parent, child in released:
        adjacent.setdefault(parent, set()).add(child)
        adjacent.setdefault(child, set()).add(parent)
    out = []
    for parent, child in zip(np.asarray(parents).tolist(), np.asarray(children).tolist(), strict=True):
        members = (
            np.flatnonzero(relatedness.family == relatedness.family[child])
            if relatedness.family[child] >= 0
            else [child]
        )
        family = sorted((int(m) for m in members if int(m) != parent), key=lambda m: sample_ids[m])
        family_set = set(family)
        linked = {m for m in family if m != child and adjacent.get(m, set()) & family_set}
        supported = tuple(m for m in family if m != child)
        out.append(
            EdgeFamily(
                parent,
                child,
                supported,
                tuple((m, LINKED) for m in supported if m in linked),
                tuple(m for m in supported if m not in linked),
                tuple(sorted((int(m) for m in members if int(m) != child), key=lambda m: sample_ids[m])),
            )
        )
    return out


def check_partner_map(family: EdgeFamily, limit: int, *, current=True):
    """Next P on the fixed family ring, then filter by the current witness set.

    A proposed parent inside the family keeps its ring position. Filtering never
    advances the window to replace absent members. Build indices once per edge.
    """
    ring = family.ring or family.supported
    positions = {member: i for i, member in enumerate(ring)}
    members = family.tested if current else family.supported
    allowed = set(members)
    return {
        w: tuple(
            ring[(positions[w] + offset) % len(ring)]
            for offset in range(1, min(limit, len(ring) - 1) + 1)
            if ring[(positions[w] + offset) % len(ring)] in allowed
        )
        for w in members
    }


def relationship_request(families, sample_ids, contigs, config: PedigreeParameters | None = None, *,
                         allowances=None):
    """Score the original pair and every original family member, including linked ones.

    Cleaning can admit a linked member after a premise is withdrawn. Requesting
    the whole original family covers both returning and removed witnesses. ``allowances``: the run's label
    allowances (LabelAllowances, or None), frozen into the request: the pair units' isolated error and the family
    transmission vote's delta; None, or allowances that were not estimated, leave the declared values.
    """
    parameters = (config or PedigreeParameters()).relationship
    dyads, trios = set(), set()
    for f in families:
        dyads.add(tuple(sorted((f.child, f.parent))))
        partners = check_partner_map(f, parameters.sibship_check_partners, current=False)
        for w in f.supported:
            dyads.add(tuple(sorted((w, f.parent))))
            trios.add(tuple(sorted((f.child, f.parent, w))))
            for other in partners[w]:
                trios.add(tuple(sorted((f.child, w, other))))
    return RelationshipRequest(
        tuple(sample_ids),
        tuple(contigs),
        np.array(sorted(dyads), dtype=np.int64).reshape(-1, 2),
        np.array(sorted(trios), dtype=np.int64).reshape(-1, 3),
        pair_error=None if allowances is None or not allowances.estimated else float(allowances.pair_error),
        label_mismatch=None if allowances is None or not allowances.estimated else float(allowances.mismatch),
    )


def _summed(request, records):
    """float64 [D, 4] and [T, 4]: each process's log likelihood summed over chromosomes in configured order."""
    pair = np.zeros((len(request.dyads), 4))
    trio = np.zeros((len(request.trios), 4))
    if len(records) != (len(request.contigs) if len(request.dyads) else 0):
        raise InputError("relationship evidence must cover configured contigs in order")
    for c, record in zip(request.contigs, records, strict=bool(records)):
        if (
            record.contig != c
            or record.sample_ids != request.sample_ids
            or not np.array_equal(record.dyads, request.dyads)
            or not np.array_equal(record.trios, request.trios)
        ):
            raise InputError("relationship evidence differs from its frozen request")
        pair += record.pair_log_likelihoods
        trio += record.trio_log_likelihoods
    return pair, trio


def summed_margins(request, records):
    """Sum each process over chromosomes before forming evidence against feasibility."""
    pair, trio = _summed(request, records)
    return (
        dict(zip(map(tuple, request.dyads.tolist()), evidence(pair), strict=True)),
        dict(zip(map(tuple, request.trios.tolist()), evidence(trio), strict=True)),
    )


def signed_trio_margins(request, records):
    """Each requested trio's signed margin: FEASIBLE minus the best other process, summed over chromosomes first."""
    _, trio = _summed(request, records)
    return dict(zip(map(tuple, request.trios.tolist()), signed_evidence(trio), strict=True))


def sibship_prior(families, signed_trio, relatedness, config: PedigreeParameters):
    """The run's witness full-sib share (science.pedigree.sibship) from the guard's family checks on ``families``.

    One checked pair per (child, witness) with at least one current check partner (check_partner_map): its margin is
    the median of the signed trio margins (c, w, w') over the union of its partners in every edge where it is a
    witness (the edges of one child differ only where a proposed parent sits on the ring); its support is the smaller
    member support of c and w (NaN read as 0). Pairs enter in (child, witness) order, so the estimate does not depend
    on the edge order. ``relatedness`` (GuardRelatedness) also gives the support units for the share without
    blocks."""
    supports = np.nan_to_num(np.asarray(relatedness.member_support, dtype=np.float64), nan=0.0)
    partners_of: dict[tuple[int, int], set[int]] = {}
    for f in families:
        partners = check_partner_map(f, config.relationship.sibship_check_partners)
        for w in f.tested:
            if partners[w]:
                partners_of.setdefault((int(f.child), int(w)), set()).update(int(o) for o in partners[w])
    keys = sorted(partners_of)
    margins = np.asarray(
        [
            float(np.median([signed_trio[tuple(sorted((c, w, o)))] for o in sorted(partners_of[(c, w)])]))
            for c, w in keys
        ],
        dtype=np.float64,
    )
    support = np.asarray([min(supports[c], supports[w]) for c, w in keys], dtype=np.float64)
    return sibship.estimate(support, margins, relatedness.support_units)


def decide(families, pair_margins, trio_margins, config: PedigreeParameters, member_support, prior):
    """Profile likelihood score = pair margin plus checked witness contributions, in nats; each witness priced by
    the run's full-sib share ``prior`` (a SibshipPrior) at its support."""
    p = config.relationship
    threshold = p.withholding_score
    out = []
    supports = np.nan_to_num(member_support, nan=0.0)
    for f in families:
        margin = float(pair_margins[tuple(sorted((f.child, f.parent)))])
        contribution = 0.0
        set_aside = against = supporting = 0
        partners = check_partner_map(f, p.sibship_check_partners)
        for w in f.tested:
            dpar = float(pair_margins[tuple(sorted((w, f.parent)))])
            dsib = float(trio_margins[tuple(sorted((f.child, f.parent, w)))])
            price = sibship.witness_price(prior, min(supports[f.child], supports[w]))
            others = partners[w]
            # set aside only when d_fam < -c_w strictly (d_fam the median of the CLIPPED trio margins, <= 0): a check
            # exactly at -c_w keeps the witness. At c_w = 0 that keeps a check without evidence against the witness
            # (d_fam = 0)
            family_contradicts = (
                bool(others)
                and float(np.median([trio_margins[tuple(sorted((f.child, w, other)))] for other in others])) < -price
            )
            v = 0.0 if family_contradicts else max(dpar, -price) - max(dsib, -price)
            contribution += v
            set_aside += int(family_contradicts or (dpar <= -price and dsib <= -price))
            against += int(v < -1.0)
            supporting += int(v > 1.0)
        total = margin + contribution
        call = WITHHELD if total < -threshold else (UNTESTED if not f.tested and margin == 0.0 else KEPT)
        basis = "family" if total > threshold else "pair_only"
        withholding = ("pair" if margin < -threshold else "family") if call == WITHHELD else "none"
        out.append(
            GuardVote(
                f,
                set_aside,
                against,
                supporting,
                margin,
                contribution,
                total,
                "" if call == WITHHELD else basis,
                call,
                call,
                0,
                withholding,
            )
        )
    return out


def withheld_edges(families, decisions):
    """The (parent, child) edges the relationship evidence withholds."""
    return frozenset((f.parent, f.child) for f, v in zip(families, decisions, strict=True) if v.call == WITHHELD)


def _unresolve(calls: PedigreeCalls, children) -> PedigreeCalls:
    """The calls of ``children`` (sample indices with a withheld edge) become unresolved, named or count-only: the
    evidence that released the withheld edge also decided the child's count."""
    state, parents, status = calls.state.copy(), calls.parents.copy(), list(calls.status)
    for child in children:
        state[child] = UNRESOLVED
        parents[child] = NO_PARENT
        status[child] = STATUS
    return PedigreeCalls(state, parents, tuple(status))


def fixed_point(edges, relatedness, request, records, config: PedigreeParameters):
    """Contract retained edges in at most E+1 passes, with irreversible withdrawals; each pass re-estimates the
    witness prior from its own families (the record keeps the final pass's)."""
    pair, trio = summed_margins(request, records)
    signed = signed_trio_margins(request, records)
    initial = set(zip(edges.parents.tolist(), edges.children.tolist(), strict=True))
    retained = initial.copy()
    withdrawn = {}
    for iteration in range(1, len(initial) + 2):
        families = edge_families(
            edges.sample_ids, edges.parents, edges.children, relatedness, config, cleaning_edges=retained
        )
        # the witness prior of this pass: the family checks of the current witnesses (cleaning changes them)
        prior = sibship_prior(families, signed, relatedness, config)
        decisions = decide(families, pair, trio, config, relatedness.member_support, prior)
        removed = retained & withheld_edges(families, decisions)
        if not removed:
            break
        for vote in decisions:
            key = (vote.family.parent, vote.family.child)
            if key in removed:
                withdrawn[key] = (iteration, vote.withholding_basis)
        retained.difference_update(removed)
    else:
        raise InvariantError("sibling guard did not converge within its E+1 pass bound")
    votes = []
    for vote in decisions:
        key = (vote.family.parent, vote.family.child)
        if key in withdrawn:
            number, basis = withdrawn[key]
            vote = replace(
                vote, call=WITHHELD, relationship_basis="", withdrawal_iteration=number, withholding_basis=basis
            )
        votes.append(vote)
    return GuardRecord(tuple(votes), iteration, True, len(initial) + 1, prior)


def apply_calls(calls: PedigreeCalls, edges: ParentEdges, guard: GuardRecord) -> tuple[PedigreeCalls, ParentEdges]:
    """Withdraw guard-vetoed Tier B edges and the affected count calls.

    Surviving marginal edges remain; affected count bounds become [survivors, 2].
    The complete view is not a released view and is not changed (PD23).
    """
    keep = np.asarray([vote.call != WITHHELD for vote in guard.votes], dtype=np.bool_)
    if np.all(keep):
        return calls, edges
    children = sorted({int(child) for child in edges.children[~keep]})
    minimum, maximum = edges.observed_parent_minimum.copy(), edges.observed_parent_maximum.copy()
    retained = np.bincount(edges.children[keep], minlength=len(minimum))
    for child in children:
        minimum[child] = retained[child]
        maximum[child] = 2
    guarded = ParentEdges(
        edges.sample_ids, edges.parents[keep], edges.children[keep], edges.slots[keep], minimum, maximum
    )
    return _unresolve(calls, children), guarded
