"""Transmission checks in long panels with exhaustive donor search (PD18).

A complete proposal accounts for both inherited copies. An open-count name needs
additional evidence because sharing with a grandparent can mimic a direct transfer.
Check cycles jointly at each step. Subsequent trios need support from earlier counts.
"""

import numpy as np
from scipy.sparse.csgraph import connected_components

from . import parameters as col
from .parameters import BUDGET_CONSTANTS as bounds
from .parameters import KIND_PAIR, KIND_PARTIAL, KIND_SINGLE, KIND_UNRESOLVED, KIND_ZERO


def _acyclic(edges, second, undirected, proposed):
    """Veto a whole new statement if any possible new edge closes a directed cycle."""
    graph = second.copy()
    child, slot = np.nonzero(edges >= 0)
    graph[child, edges[child, slot]] = True
    for c, p in undirected:
        graph[c, p] = graph[p, c] = True
    child, slot = np.nonzero(proposed >= 0)
    parent = proposed[child, slot]
    graph[child, parent] = True
    _, component = connected_components(graph, directed=True, connection="strong")
    safe = np.ones(len(edges), dtype=bool)
    safe[child[component[child] == component[parent]]] = False
    return safe


def _replicated(pair, donors, partial):
    """Count distinct provisional donors sharing a parent, excluding the focal donor.

    These correlated observations describe the sampled family. They are never
    multiplied as if they were statistically independent.
    """
    candidates = np.unique(donors[partial])
    supported = np.zeros(len(pair), dtype=bool)
    for donor in candidates:
        a, b = pair[donor]
        related = (pair[candidates] == a).any(axis=1) | (pair[candidates] == b).any(axis=1)
        supported[donor] = np.count_nonzero(related) - 1 >= bounds.additional_donors
    return supported[donors]


def _open_count(x, pair, d, h, known, conflict, min_mass, donor, eligible, anchored):
    """A unique transfer from a donor whose own two parents establish direction."""
    child = np.arange(len(x))
    row = d[child, donor]
    mass = row[:, col.D_KNOWN]
    ancestors = pair[donor]
    possible = eligible & (donor >= 0) & anchored[donor] & (mass >= min_mass)
    possible &= conflict[child, donor] <= bounds.transmission_conflict
    possible &= (known[child[:, None], ancestors] >= min_mass).all(axis=1)
    possible &= (conflict[child[:, None], ancestors] >= bounds.ancestor_conflict).all(axis=1)
    possible &= row[:, col.D_DONOR_HET] >= bounds.partial_heterozygosity * mass
    possible &= row[:, col.D_EXPOSED] >= bounds.exposed_copy * mass
    possible &= row[:, col.D_FORCED_EXCHANGES] >= bounds.donor_exchanges * h
    changes = d[donor, child, col.D_DONOR_CHANGES] - row[:, col.D_DONOR_CHANGES]
    possible &= changes >= bounds.partial_novelty * h

    # A child that closely resembles another individual incompatible with this
    # donor can be part of an unobserved generation's brood.
    incompatible = (conflict[donor] >= bounds.alternate_conflict) & (known[donor] >= min_mass)
    similar = (d[:, :, col.D_IDENTICAL] >= bounds.relative_identity * known) & (known >= min_mass)
    possible &= ~(incompatible & similar).any(axis=1)
    competing = conflict < bounds.alternate_conflict
    competing[child, child] = False
    competing[child, donor] = False
    return possible & ~competing.any(axis=1)


def _supported_pairs(candidate, pair, exact):
    """Reach only proposals rooted in two already supported parent counts."""
    supported = exact.copy()
    while True:
        add = candidate & ~supported & supported[pair].all(axis=1)
        if not add.any():
            return supported & ~exact
        supported |= add


def _later_pairs(pair, pending, resolved, edges, second, undirected):
    """Check the entire proposed ancestry before using any of its counts."""
    later = _supported_pairs(pending, pair, resolved)
    if not later.any():
        return later
    proposed = np.full_like(edges, -1)
    proposed[later] = pair[later]
    safe = _acyclic(edges, second, undirected, proposed)
    # A vetoed ancestor cannot support a descendant, even indirectly.
    return _supported_pairs(later & safe, pair, resolved)


def refine(x, pair, d, h, bins, cycles, kind, edges, risks, second, undirected, pair_risk, partial_risk):
    """Update decisions in place on panels covered by the separate family qualification."""
    n = len(kind)
    if h < bounds.trio_contigs or bins < bounds.transmission_bins or n - 1 > col.TRIO_SCAN_CANDIDATE_CAP:
        return
    eligible = (kind == KIND_UNRESOLVED) & ~np.any(cycles, axis=0) & ~second.any(axis=0)
    for c, p in undirected:
        eligible[c] = eligible[p] = False
    known = d[:, :, col.D_KNOWN]
    # No information cannot rule out a competing donor.
    conflict = np.zeros_like(known)
    np.divide(d[:, :, col.D_INCOMPATIBLE], known, out=conflict, where=known > 0)
    child = np.arange(n)[:, None]
    worst = conflict[child, pair].max(axis=1)
    gap = x[:, col.X_PAIR_GAP]

    min_mass = bounds.transmission_coverage * bins
    reverse = x[:, col.X_PAIR_REVERSE]
    # With a separated pair, the scan's missing reverse sentinel remains above one.
    strong = (pair >= 0).all(axis=1) & (gap >= bounds.trio_separation)
    strong &= (reverse >= bounds.trio_separation) & (reverse <= 1.0)
    strong &= x[:, col.X_PAIR_ERROR] <= bounds.transmission_conflict
    strong &= x[:, col.X_PAIR_COVERAGE] >= bounds.transmission_coverage
    strong &= (known[child, pair] >= min_mass).all(axis=1) & (worst <= bounds.transmission_conflict)
    a, b = pair.T
    strong &= (known[a, b] >= min_mass) & (conflict[a, b] >= bounds.trio_separation)
    strong &= (d[child, pair, col.D_FORCED_EXCHANGES] >= bounds.donor_exchanges * h).all(axis=1)
    strong &= (d[child, pair, col.D_EXPOSED] >= bounds.exposed_copy * bins).all(axis=1)
    strong &= (d[child, pair, col.D_DONOR_HET] >= bounds.trio_heterozygosity * bins).all(axis=1)

    # Exact parent counts of zero, one and two are equally eligible. Neither
    # cohort membership nor the absence of sampled ancestors defines a parent.
    exact = (kind == KIND_PAIR) | (kind == KIND_SINGLE) | (kind == KIND_ZERO)
    qualified = strong & exact[pair].all(axis=1)
    new_pair = eligible & qualified
    existing = qualified & (kind == KIND_PAIR)
    anchored = strong & ((kind == KIND_PAIR) | new_pair)
    donor = x[:, col.X_SINGLE_DONOR].astype(int)
    marginal = np.zeros(n, dtype=bool)
    if h >= bounds.partial_contigs:
        marginal = _open_count(
            x, pair, d, h, known, conflict, min_mass, donor, eligible & ~strong, anchored,
        )
    if np.any(new_pair | marginal):
        proposed = np.full_like(edges, -1)
        proposed[new_pair] = pair[new_pair]
        proposed[marginal, 0] = donor[marginal]
        safe = _acyclic(edges, second, undirected, proposed)
        new_pair &= safe
        marginal &= safe & ((kind[donor] == KIND_PAIR) | new_pair[donor])
        marginal &= _replicated(pair, donor, marginal)
        kind[new_pair] = KIND_PAIR
        kind[marginal] = KIND_PARTIAL
        edges[new_pair | marginal] = proposed[new_pair | marginal]
    risks[existing | new_pair, KIND_PAIR] = pair_risk
    risks[marginal, KIND_PARTIAL] = partial_risk

    # Either donor can acquire an exact parent count in this same pass.
    # Keep all earlier calls fixed. Open counts never supply an exact count.
    if new_pair.any():
        resolved = exact | new_pair
        pending = eligible & strong & ~qualified
        later = _later_pairs(pair, pending, resolved, edges, second, undirected)
        resolved |= later
        regraded = strong & ~qualified & (kind == KIND_PAIR) & resolved[pair].all(axis=1)
        edges[later] = pair[later]
        kind[later] = KIND_PAIR
        risks[later, KIND_PAIR] = bounds.later_pair_risk
        risks[regraded, KIND_PAIR] = bounds.regraded_pair_risk
