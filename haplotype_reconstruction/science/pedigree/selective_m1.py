"""Selected exact M1 kernel and batched one-sided search under the null-anchored floor model (m1).
Method: docs/methods/pedigree.md#candidate-panel
"""

from collections.abc import Callable
from typing import TypedDict, cast

import numpy as np

from ...core.errors import InvariantError
from ...core.numerics import ordered_sum
from .numerical_parameters import SELECTIVE_FRONTIER_ULPS, SELECTIVE_SUM_ULPS
from .parameters import PedigreeParameters


class SearchCounts(TypedDict):
    """Exact query counts by the certified search mechanism."""

    global_queries: int
    local_max_queries: int
    rounds: int
    seed_queries: int
    B_frontier_queries: int
    floor_frontier_queries: int
    nonfinite_upper_pairs: int
    eligible_chromosome_pairs: int
    queried_chromosome_pairs: int
    retained_pairs: int


class SearchBatch(TypedDict):
    """One child batch, with the complete retained set and certified local maxima."""

    children: np.ndarray
    best: np.ndarray
    cutoff: np.ndarray
    chromosome_best: np.ndarray
    floors: np.ndarray
    retained: list[np.ndarray]
    values: np.ndarray
    known: np.ndarray
    counts: SearchCounts


def outward_sum(values: np.ndarray) -> np.ndarray:
    total = np.sum(values, axis=0)
    with np.errstate(invalid="ignore"):
        guard = SELECTIVE_SUM_ULPS * np.finfo(float).eps * values.shape[0] * np.sum(np.abs(values), axis=0)
        return np.where(np.isfinite(total), np.nextafter(total + guard, np.inf), total)


def search_batch(
    upper: np.ndarray,
    children: np.ndarray,
    eligible: np.ndarray,
    null: np.ndarray,
    bins: np.ndarray,
    config: PedigreeParameters,
    score: Callable[[np.ndarray], np.ndarray],
) -> SearchBatch:
    """Certify B, the complete genome gate and all b in bulk exact-query phases.

    upper: C x batch x N; eligible: batch x N; null: C x batch, each child's chromosome M0 (the screen's null slot
    model, ScreenRecord.zero); bins: C, the painting bins of each contig's scored components. score receives
    triples of (chromosome index, GLOBAL child, parent) and returns exact raw component sums.
    The genome gate is leave-one-contig-out against the null donor: identity x is retained when its exact total M1
    with its most adverse contig term M1_j - M0_j (if negative) replaced by M0_j reaches the child's total M0 less t
    (ScoringParameters.null_anchored_retention_nats), i.e. sum_j l_j - min(0, min_j l_j) >= -t with l_j = M1_j -
    M0_j; ties at the cutoff are kept. A candidate excluded by a single region (a sib's IBD0 contig) is retained, so
    the decision's leave-one-unit-out and bootstrap fits that down-weight that region still see it. The cutoff is
    fixed before any query and depends on neither the best candidate nor marker counts. Excluded identities take the
    floor profile M0_j - t bins_j / sum(bins), whose genome sum is the cutoff. A child may retain no identity.
    No raw score is inspected before requested. Complete bound ties are queried; the floor frontier queries every
    identity whose leave-one-contig-out score of its certificates reaches the cutoff (the score is nondecreasing in
    every contig term, so the certificates bound it).
    Scratch is O(C batch N); no candidate cap or numerical ambiguity fallback.
    """
    upper = np.where(eligible[None], upper, -np.inf)
    contigs, batch, n = upper.shape
    children = np.asarray(children, np.int64)
    null = np.asarray(null, dtype=np.float64)
    bins = np.asarray(bins, dtype=np.float64)
    if null.shape != (contigs, batch) or bins.shape != (contigs,) or not np.all(bins > 0):
        raise InvariantError("screen null scores or contig bins do not match the bound axes")
    values = np.full_like(upper, np.nan)
    known = np.zeros(upper.shape, bool)
    best = np.full(batch, -np.inf)
    local = np.full((contigs, batch), -np.inf)
    total_upper = outward_sum(upper)
    level = float(config.scoring.null_anchored_retention_nats)
    active = eligible.any(axis=1)
    # The retention cutoff: the child's genome null donor less the level (a child with no eligible parent keeps -inf).
    cutoff = np.where(active, ordered_sum(null, axis=0) - level, -np.inf)
    counts = dict(global_queries=0, local_max_queries=0, rounds=0)

    def query(mask, kind):
        rows = np.argwhere(mask & ~known)
        if not len(rows):
            return
        requests = rows.copy()
        requests[:, 1] = children[rows[:, 1]]
        exact = np.asarray(score(requests), dtype=float)
        if exact.shape != (len(rows),) or not np.all(np.isfinite(exact)):
            raise InvariantError("selected M1 query returned nonfinite or malformed scores")
        if np.any(exact > upper[tuple(rows.T)]):
            raise InvariantError("selected exact M1 exceeds its upper certificate")
        values[tuple(rows.T)] = exact
        known[tuple(rows.T)] = True
        counts[kind] += len(rows)
        counts["rounds"] += 1

    def genome_rows(mask):
        return np.broadcast_to(mask, (contigs, batch, n))

    def update_best():
        for c in range(batch):
            completed = np.flatnonzero(eligible[c] & known[:, c].all(0))
            if len(completed):
                # The recorded best exact genome M1 (a certificate; retention does not read it).
                best[c] = np.max(ordered_sum(values[:, c, completed], axis=0))

    # First complete maximum-upper tie class, with no index-based tie split.
    seed = np.zeros((batch, n), bool)
    for c in range(batch):
        parents = np.flatnonzero(eligible[c])
        if len(parents):
            seed[c, parents] = total_upper[c, parents] == np.max(total_upper[c, parents])
    query(genome_rows(seed), "global_queries")
    update_best()
    counts["seed_queries"] = counts["global_queries"]
    while True:
        guard = SELECTIVE_FRONTIER_ULPS * np.finfo(float).eps * contigs * np.maximum(1.0, np.abs(best))
        contenders = eligible & ~known.all(0) & (total_upper >= best[:, None] - guard[:, None])
        if not np.any(contenders):
            break
        query(genome_rows(contenders), "global_queries")
        update_best()
    counts["B_frontier_queries"] = counts["global_queries"] - counts["seed_queries"]
    before_floor = counts["global_queries"]
    # NumPy 2.5's reduce stub omits the ordinary allocating out=None overload. Magnitudes of the finite best, cutoff
    # and chromosome M0 scale the rounding guard (a child with no eligible parent has none of them and no frontier).
    guard = (
        SELECTIVE_FRONTIER_ULPS
        * np.finfo(float).eps
        * contigs
        * np.maximum.reduce([
            np.ones(batch),
            np.where(np.isfinite(best), np.abs(best), 0.0),
            np.where(np.isfinite(cutoff), np.abs(cutoff), 0.0),
            np.max(np.abs(null), axis=0, initial=0.0),
        ])
    )
    # The leave-one-contig-out score of the certificates bounds every identity's exact score from above.
    with np.errstate(invalid="ignore"):
        loco_upper = total_upper - np.minimum(0.0, np.min(upper - null[:, :, None], axis=0, initial=np.inf))
    frontier = eligible & ~known.all(0) & ~(loco_upper < cutoff[:, None] - guard[:, None])
    query(genome_rows(frontier), "global_queries")
    update_best()
    counts["floor_frontier_queries"] = counts["global_queries"] - before_floor
    retained = []
    for c in range(batch):
        complete = np.flatnonzero(eligible[c] & known[:, c].all(0))
        if len(complete):
            totals = ordered_sum(values[:, c, complete], axis=0)
            # leave one contig out: the total without the identity's most adverse contig term against M0
            worst = np.minimum(0.0, np.min(values[:, c, complete] - null[:, c, None], axis=0, initial=np.inf))
            retained.append(complete[totals - worst >= cutoff[c]])
            for j in range(contigs):
                local[j, c] = np.max(values[j, c, complete])
        else:
            retained.append(np.empty(0, np.int64))
    # Every not-yet-known score that could reach the current maximum is exact.
    # After this query no missing score can reach the (possibly raised) maximum.
    pending = eligible[None] & ~known & (upper >= local[:, :, None])
    query(pending, "local_max_queries")
    for c in range(batch):
        parents = np.flatnonzero(eligible[c])
        if len(parents):
            for j in range(contigs):
                local[j, c] = np.max(values[j, c, parents[known[j, c, parents]]])
                missing = parents[~known[j, c, parents]]
                if not np.all(upper[j, c, missing] < local[j, c]):
                    raise InvariantError("selected M1 local maximum is not certified")
    # The floor profile of the excluded identities: the null donor less t, split over contigs by painting bins as
    # the stacking spreads the genome floor deficit over its units (DESIGN_417 D7).
    floors = np.full_like(local, -np.inf)
    floors[:, active] = null[:, active] - level * (bins / np.sum(bins))[:, None]
    counts["nonfinite_upper_pairs"] = int(np.count_nonzero(eligible[None] & ~np.isfinite(upper)))
    counts["eligible_chromosome_pairs"] = int(eligible.sum()) * contigs
    counts["queried_chromosome_pairs"] = int(known.sum())
    counts["retained_pairs"] = sum(map(len, retained))
    return dict(
        children=children,
        best=best,
        cutoff=cutoff,
        chromosome_best=local,
        floors=floors,
        retained=retained,
        values=values,
        known=known,
        counts=cast(SearchCounts, counts),  # filled key by key above: every SearchCounts key is set by here
    )
