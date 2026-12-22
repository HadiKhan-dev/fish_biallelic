"""Transmission checks on mapped panels with exhaustive donor search (PD18).

A complete proposal accounts for both inherited copies. An open-count name needs
additional evidence because sharing with a grandparent can mimic a direct transfer.
Check cycles jointly at each step. Subsequent trios need support from earlier counts.
"""

import numpy as np
from scipy.sparse.csgraph import connected_components

from ...shared.parameters import RELEASE_ERROR
from . import parameters as col
from .parameters import BUDGET_CONSTANTS as bounds
from .parameters import KIND_PAIR, KIND_PARTIAL, KIND_SINGLE, KIND_UNRESOLVED, KIND_ZERO
from .mapped import EITHER_PATH, OPEN, SINGLE_PATH, TRIO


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


def refine(x, pair, evidence, cycles, kind, edges, risks, second, undirected):
    """Apply calibrated rankings after competition, direction and dependent withdrawals."""
    if not len(evidence):
        return
    eligible = (kind == KIND_UNRESOLVED) & ~np.any(cycles, axis=0) & ~second.any(axis=0)
    for c, p in undirected:
        eligible[c] = eligible[p] = False
    # Screen each possible donor identity against simple grandparent
    # transmissions. The actual error allowance is estimated separately
    # on complete pedigrees, including the search and the graph decisions.
    required = np.log((len(kind) - 1) / RELEASE_ERROR)
    strong = (evidence[:, TRIO] >= col.TRIO_BOUNDARY) & (evidence[:, SINGLE_PATH] >= required)
    exact = (kind == KIND_PAIR) | (kind == KIND_SINGLE) | (kind == KIND_ZERO)
    qualified = strong & exact[pair].all(axis=1)
    new_pair = eligible & qualified
    existing = qualified & (kind == KIND_PAIR)
    anchored = strong & ((kind == KIND_PAIR) | new_pair)
    donor = x[:, col.X_SINGLE_DONOR].astype(int)
    marginal = (
        eligible & ~strong & (donor >= 0) & anchored[donor]
        & (evidence[:, OPEN] >= col.OPEN_BOUNDARY) & (evidence[:, EITHER_PATH] >= required)
    )
    if np.any(new_pair | marginal):
        proposed = np.full_like(edges, -1)
        proposed[new_pair] = pair[new_pair]
        proposed[marginal, 0] = donor[marginal]
        safe = _acyclic(edges, second, undirected, proposed)
        new_pair &= safe
        marginal &= safe & ((kind[donor] == KIND_PAIR) | new_pair[donor])
        kind[new_pair] = KIND_PAIR
        kind[marginal] = KIND_PARTIAL
        edges[new_pair | marginal] = proposed[new_pair | marginal]
    risks[existing | new_pair, KIND_PAIR] = bounds.qualified_pair_risk
    risks[marginal, KIND_PARTIAL] = bounds.qualified_partial_risk

    # Either donor can acquire an exact parent count in this same pass.
    # Keep all earlier calls fixed. Open counts never supply an exact count.
    if new_pair.any():
        resolved = exact | new_pair
        # Here a mistaken count in this same pass can enable a second
        # mistake. Calibrate new dependent names as a separate group.
        pending = eligible & strong & ~qualified & (evidence[:, TRIO] >= col.LATER_BOUNDARY)
        later = _later_pairs(pair, pending, resolved, edges, second, undirected)
        resolved |= later
        regraded = strong & ~qualified & (kind == KIND_PAIR) & resolved[pair].all(axis=1)
        edges[later] = pair[later]
        kind[later] = KIND_PAIR
        risks[later, KIND_PAIR] = bounds.later_pair_risk
        risks[regraded, KIND_PAIR] = bounds.regraded_pair_risk
