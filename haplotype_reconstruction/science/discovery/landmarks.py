"""Bounded, order-free proposal geometry (A256).

Owns: landmark selection (LandmarkSet, select) and the landmark-bounded K = 1 seed groups and residual groups.
Must not: change the likelihood, priors or scores; read storage, the environment or a clock; or log.
Method: docs/methods/discovery.md, unit di12.
Identity: anchors are taken by whole probability-q distance classes within the landmark budget; an oversized class
stops selection whole.

Exact descriptor duplicates share an anchor identity, never an observation weight.
Selection takes complete probability-q distance classes: nearest to the population
prototype first, then farthest from the current set. An oversized class stops
selection; it is not broken by content order. Hierarchies see at most A anchors.
Lifted groups contain each original record once, including every nearest-anchor tie.
This changes proposal density and geometry, not the final likelihood or priors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.ties import rev, tie_quantum

from .diagnostics import BlockDiagnostics
from .parameters import RESIDUAL_GEOMETRY_SLACK

if TYPE_CHECKING:
    from .parameters import ResidualBirthParameters

__all__ = ["LandmarkSet", "select", "seed_groups", "residual_groups"]

# Supported lazy overloads for the declared kernel routes.


# Gap and half band of landmark fractions: the probability tie quantum of core.ties, placed above the 1e-6
# relative GL-noise scale.
QUANTUM = tie_quantum(0.0, "probability")


def _agreement_to(rows: np.ndarray, targets: np.ndarray, ceiling: float) -> np.ndarray:
    n, sites, _ = rows.shape
    m = len(targets)
    if n == 0 or m == 0:
        return np.empty((n, m), dtype=np.float64)
    if sites == 0:
        return np.full((n, m), max(0.0, float(ceiling)), dtype=np.float64)
    flat_rows = np.ascontiguousarray(rows, dtype=np.float64).reshape(n, sites * 3)
    flat_targets = np.ascontiguousarray(targets, dtype=np.float64).reshape(m, sites * 3)
    dots = flat_rows @ flat_targets.T
    return np.maximum(0.0, float(ceiling) - dots / float(sites))


def _agreement_ceiling(rows: np.ndarray) -> float:
    n, sites, _ = rows.shape
    if n == 0 or sites == 0:
        return 0.0
    flat = np.ascontiguousarray(rows, dtype=np.float64).reshape(n, sites * 3)
    return float(np.max(np.einsum("ij,ij->i", flat, flat)) / float(sites))


@kernel(overloads="i8[2]", cache=True, nogil=True)
def _pack(rows):
    known = np.zeros((len(rows), (rows.shape[1] + 63) // 64), dtype=np.uint64)
    alt = np.zeros_like(known)
    for i in range(len(rows)):
        for s in range(rows.shape[1]):
            if rows[i, s] >= 0:
                bit = np.uint64(1) << np.uint64(s & 63)
                known[i, s >> 6] |= bit
                if rows[i, s] == 1:
                    alt[i, s >> 6] |= bit
    return known, alt


@kernel(overloads="u64", cache=True, nogil=True)
def _popcount(x):
    n = 0
    while x:
        x &= x - np.uint64(1)
        n += 1
    return n


@kernel(overloads="u64[2]*4, i64", cache=True, nogil=True)
def _hamming_to(known, alt, target_known, target_alt, minimum_joint):
    out = np.empty((len(known), len(target_known)), dtype=np.float64)
    for i in range(len(known)):
        for j in range(len(target_known)):
            joint_count, mismatch_count = 0, 0
            for w in range(known.shape[1]):
                joint = known[i, w] & target_known[j, w]
                joint_count += _popcount(joint)
                mismatch_count += _popcount((alt[i, w] ^ target_alt[j, w]) & joint)
            out[i, j] = 1.0 if joint_count < minimum_joint else mismatch_count / joint_count
    return out


def _winning(values, descending=False):
    # Only complete class membership is used, never within-class order, spans,
    # or diagnostics. Preserve the exact chained-gap definition without building
    # and sorting every Python TieClasses record at each of A selections.
    values = np.asarray(values, dtype=np.float64)
    ordered = np.sort(values)
    if descending:
        ordered = ordered[::-1]
        gaps = ordered[:-1] - ordered[1:]
    else:
        gaps = ordered[1:] - ordered[:-1]
    breaks = np.flatnonzero((ordered[1:] != ordered[:-1]) & ~(gaps <= QUANTUM))
    boundary = ordered[int(breaks[0])] if len(breaks) else ordered[-1]
    return np.flatnonzero(values >= boundary if descending else values <= boundary)


def _nearest_ties(distance):
    """Every member of the first chained probability-q class, per row."""
    if distance.shape[1] <= 1:
        # Zero anchors: empty membership; one anchor: every record belongs to it.
        return np.ones(distance.shape, dtype=bool)
    ordered = np.sort(distance, axis=1)
    split = np.diff(ordered, axis=1) > QUANTUM
    first = np.where(split.any(axis=1), np.argmax(split, axis=1), distance.shape[1] - 1)
    return distance <= ordered[np.arange(len(ordered)), first, None]


@kernel(overloads="b[2], i64[1]", cache=True, nogil=True)
def _pack_memberships(nearest, inverse):
    """Each original record once per nearest-anchor tie; duplicates keep their indices."""
    result = np.zeros((nearest.shape[1], (len(inverse) + 63) // 64), dtype=np.uint64)
    for record in range(len(inverse)):
        bit = np.uint64(1) << np.uint64(record % 64)
        for anchor in range(nearest.shape[1]):
            if nearest[inverse[record], anchor]:
                result[anchor, record // 64] |= bit
    return result


@dataclass
class LandmarkSet:
    rows: np.ndarray = record_field("state", dtype="descriptor", axes=("R", "L"))
    inverse: np.ndarray = record_field("state", dtype="int64", axes=("R",))
    anchors: np.ndarray = record_field("state", dtype="int64", axes=("A",))
    distances: np.ndarray = record_field("state", dtype="float64", axes=("U", "A"))
    nearest: np.ndarray = record_field("state", dtype="bool", axes=("U", "A"))
    stats: dict = record_field("diagnostic", dtype="dict")

    def lift(self, group):
        if not len(group):
            return ()
        included = self.nearest[:, np.asarray(group, dtype=np.int64)].any(axis=1)
        return tuple(np.flatnonzero(included[self.inverse]).tolist())

    def packed_membership(self):
        return _pack_memberships(self.nearest, self.inverse)

    @property
    def matrix(self):
        return np.ascontiguousarray(self.distances[self.anchors])


def select(
    rows: np.ndarray,
    budget: int,
    *,
    kind: str,
    minimum_joint: int = 1,
    omissions: list[dict] | None = None,
    scope: str = "global",
) -> LandmarkSet:
    """Select complete landmark classes from explicit block inputs.

    ``rows``: the records, one per row (float64[R, L, 3] genotype likelihoods for ``kind="agreement"``, int8[R, L]
    hard calls for ``kind="hamming"``); ``budget``: at most this many anchors A, taken by whole distance classes;
    ``minimum_joint``: a Hamming pair called at fewer common sites has distance 1. Appends whole-class omissions to
    ``omissions`` (labelled ``scope``); mutates nothing else. Returns the LandmarkSet (anchors, nearest-anchor
    memberships, distances and diagnostic stats).
    """
    return _select(rows, budget, kind=kind, minimum_joint=minimum_joint, omissions=omissions, scope=scope)


def _second_moment_centrality_signed(x_all: np.ndarray, counts: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """0/1-swap and chromosome-mirror invariant second-moment centrality via BLAS:
    ``c2[u] = (1 / R) * sum_r (<x_u, x_r> / L)^2``, where 0/1 swap negates ``x``."""
    n_sites = x_all.shape[1]
    total_records = int(counts.sum())
    if n_sites == 0 or total_records == 0:
        return np.zeros(len(cand), dtype=np.float64)
    x_cand = x_all[cand]
    weights = counts.astype(np.float64) / float(total_records)
    inv_l2 = 1.0 / float(n_sites * n_sites)
    if n_sites <= len(x_all):
        gram = (x_all.T * weights[None, :]) @ x_all
        return np.einsum("ij,ij->i", x_cand @ gram, x_cand) * inv_l2
    dots = x_cand @ x_all.T
    return ((dots * dots) @ weights) * inv_l2


def _second_moment_centrality(unique: np.ndarray, counts: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """0/1-swap and chromosome-mirror invariant second-moment centrality for Hamming rows."""
    x_all = np.where(unique == 1, 1.0, np.where(unique == 0, -1.0, 0.0)).astype(np.float64, copy=False)
    return _second_moment_centrality_signed(x_all, counts, cand)


def _hamming_swap_symmetric_key(row: np.ndarray) -> bytes:
    """Order-reversing content key under 0/1 swap (0 -> 0, -1 -> 1, 1 -> 2), so {min, max} is swap-equivariant."""
    return np.where(row < 0, 1, np.where(row == 0, 0, 2)).astype(np.uint8, copy=False).tobytes()


def _agreement_swap_keys(row: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Conjugate key pair ``(k_pos, k_neg)`` under 0/1 swap ``(g0, g1, g2) <-> (g2, g1, g0)``.

    Satisfies ``k_pos(swap(r)) == k_neg(r)`` and ``k_neg(swap(r)) == k_pos(r)``, so
    ``{argmin k_pos, argmin k_neg}`` is exact 0/1-swap equivariant even when ``g2 - g0`` ties.
    """
    g0 = row[:, 0]
    g1 = row[:, 1]
    g2 = row[:, 2]
    tail = tuple(g1.tolist()) + tuple((g0 + g2).tolist())
    return (tuple((g2 - g0).tolist()) + tail, tuple((g0 - g2).tolist()) + tail)


def _select(rows, budget, *, kind, minimum_joint=1, omissions=None, scope="global"):
    """O(R log R * L + A*R log R + R*A*L) work; linear-in-R live arrays.

    Selection computes each unique-record/anchor distance once. Hamming distances
    use packed words; genotype agreement uses the fixed site/genotype sum.
    The Cauchy-Schwarz self-agreement maximum supplies the K1 distance offset.
    No R-by-R array is constructed, including when unique count is <= A.
    """
    from .residual_births import sample_sum

    if kind not in ("agreement", "hamming"):
        raise ValueError(kind)
    rows = np.ascontiguousarray(rows)
    shape = rows.shape[1:]
    if rows.shape[0] == 0 or rows.size == 0:
        unique = np.empty((0,) + shape, dtype=rows.dtype)
        inverse = np.zeros(len(rows), dtype=np.int64)
        anchors_arr = np.empty(0, dtype=np.int64)
        matrix = np.empty((0, 0), dtype=np.float64)
        ties = np.empty((0, 0), dtype=bool)
        return LandmarkSet(
            unique,
            inverse,
            anchors_arr,
            matrix,
            ties,
            dict(
                records=len(rows),
                unique=0,
                anchors=0,
                budget=int(budget),
                omitted_class=0,
                unrepresented=0,
                distance_entries=0,
                kind=kind,
                scope=scope,
                retained_array_bytes=int(unique.nbytes + inverse.nbytes + matrix.nbytes + ties.nbytes),
            ),
        )
    unique, inverse, counts = np.unique(
        rows.reshape(len(rows), -1), axis=0, return_inverse=True, return_counts=True
    )
    unique = np.ascontiguousarray(unique.reshape((-1,) + shape))
    proto_called = 0
    fraction = None
    ref_fraction = None
    if kind == "agreement":
        prototype = (sample_sum(rows.reshape(len(rows), -1)) / len(rows)).reshape((1,) + shape)
        ceiling = _agreement_ceiling(unique)
        initial = _agreement_to(unique, prototype, ceiling)[:, 0]

        def columns(indices):
            out = _agreement_to(unique, unique[indices], ceiling)
            out[indices, np.arange(len(indices))] = 0.0
            return out
    elif kind == "hamming":
        called = (rows >= 0).sum(axis=0)
        alt_count = (rows == 1).sum(axis=0)
        ref_count = called - alt_count
        fraction = np.divide(alt_count, called, out=np.full(shape, 0.5), where=called > 0)
        ref_fraction = np.divide(ref_count, called, out=np.full(shape, 0.5), where=called > 0)
        prototype = np.where(fraction > 0.5 + QUANTUM, 1, np.where(fraction < 0.5 - QUANTUM, 0, -1)).astype(np.int8)
        proto_called = int(np.count_nonzero(prototype >= 0))
        known, alt = _pack(unique)
        pk, pa = _pack(prototype[None, :])
        initial = _hamming_to(known, alt, pk, pa, minimum_joint)[:, 0]

        def columns(indices):
            out = _hamming_to(known, alt, known[indices], alt[indices], minimum_joint)
            out[indices, np.arange(len(indices))] = 0.0
            return out
    else:
        raise ValueError(kind)
    anchors, pieces = [], []
    available = np.ones(len(unique), dtype=bool)
    nearest = np.full(len(unique), np.inf)
    omitted = 0
    while available.any() and len(anchors) < budget:
        eligible = np.flatnonzero(available)
        if not anchors and kind == "hamming":
            cand = eligible if proto_called < minimum_joint else eligible[_winning(initial[eligible], descending=False)]
            if proto_called < minimum_joint or len(cand) > budget:
                assert fraction is not None and ref_fraction is not None
                # 1. 0/1-invariant expected mismatch to population allele fraction, then -n_called, then -counts.
                n_cal: np.ndarray | None = None
                if np.any(np.abs(fraction - 0.5) > QUANTUM):
                    sub = unique[cand]
                    n_cal = (sub >= 0).sum(axis=1)
                    mismatch = np.where(
                        sub == 0, fraction[None, :], np.where(sub == 1, ref_fraction[None, :], 0.0)
                    ).sum(axis=1)
                    e_dist = np.where(n_cal >= minimum_joint, mismatch / np.maximum(n_cal, 1), 1.0)
                    keep_idx = _winning(e_dist, descending=False)
                    cand = cand[keep_idx]
                    n_cal = n_cal[keep_idx]
                if len(cand) > budget:
                    n_called = n_cal if n_cal is not None else (unique[cand] >= 0).sum(axis=1)
                    cand = cand[n_called == int(n_called.max())]
                if len(cand) > budget:
                    cand_counts = counts[cand]
                    cand = cand[cand_counts == int(cand_counts.max())]
                # 2. 0/1-swap and mirror-invariant second-moment centrality via BLAS.
                if len(cand) > budget:
                    c2 = _second_moment_centrality(unique, counts, cand)
                    cand = cand[_winning(c2, descending=True)]
                # 3. Canonical 0/1-swap-equivariant min/max content-key pair backstop (<= 2 anchors).
                if len(cand) > budget:
                    cand_list = cand.tolist()
                    min_u = min(cand_list, key=lambda idx: _hamming_swap_symmetric_key(unique[idx]))
                    max_u = max(cand_list, key=lambda idx: _hamming_swap_symmetric_key(unique[idx]))
                    if budget >= 2 and min_u != max_u:
                        chosen_pair = sorted((int(min_u), int(max_u)))
                    else:
                        chosen_pair = [int(min_u)]
                    dropped = len(cand) - len(chosen_pair)
                    if dropped > 0:
                        omitted += dropped
                        if omissions is not None:
                            omissions.append(
                                dict(
                                    kind="tie_class_at_budget",
                                    cause=kind + "_landmark_tie_class_at_budget",
                                    count=int(dropped),
                                    count_kind="exact",
                                    scope=f"{scope}; A={budget}; admitted={len(anchors)}",
                                )
                            )
                    cand = np.asarray(chosen_pair, dtype=np.int64)
            group = cand
        elif not anchors and kind == "agreement":
            cand = eligible[_winning(initial[eligible], descending=False)]
            if len(cand) > budget:
                # 1. 0/1-swap invariant self-agreement (sharper GL rows first), then -counts.
                sites = unique.shape[1]
                if sites > 0:
                    flat_cand = unique[cand].reshape(len(cand), sites * 3)
                    self_ag = np.einsum("ij,ij->i", flat_cand, flat_cand) / float(sites)
                    cand = cand[_winning(self_ag, descending=True)]
                if len(cand) > budget:
                    cand_counts = counts[cand]
                    cand = cand[cand_counts == int(cand_counts.max())]
                # 2. 0/1-swap and mirror-invariant second-moment centrality on signed dosage (g2 - g0).
                if len(cand) > budget:
                    x_all = np.ascontiguousarray(unique[:, :, 2] - unique[:, :, 0], dtype=np.float64)
                    c2 = _second_moment_centrality_signed(x_all, counts, cand)
                    cand = cand[_winning(c2, descending=True)]
                # 3. Canonical 0/1-swap-equivariant conjugate-key pair backstop (<= 2 anchors).
                if len(cand) > budget:
                    cand_list = cand.tolist()
                    keys_map = {idx: _agreement_swap_keys(unique[idx]) for idx in cand_list}
                    u_pos = min(cand_list, key=lambda idx: keys_map[idx][0])
                    u_neg = min(cand_list, key=lambda idx: keys_map[idx][1])
                    if budget >= 2 and u_pos != u_neg:
                        chosen_pair = sorted((int(u_pos), int(u_neg)))
                    else:
                        chosen_pair = [int(u_pos)]
                    dropped = len(cand) - len(chosen_pair)
                    if dropped > 0:
                        omitted += dropped
                        if omissions is not None:
                            omissions.append(
                                dict(
                                    kind="tie_class_at_budget",
                                    cause=kind + "_landmark_tie_class_at_budget",
                                    count=int(dropped),
                                    count_kind="exact",
                                    scope=f"{scope}; A={budget}; admitted={len(anchors)}",
                                )
                            )
                    cand = np.asarray(chosen_pair, dtype=np.int64)
            group = cand
        else:
            scores = initial[eligible] if not anchors else nearest[eligible]
            group = eligible[_winning(scores, descending=bool(anchors))]
        if len(anchors) + len(group) > budget:
            omitted += len(group)
            if omissions is not None:
                omissions.append(
                    dict(
                        kind="tie_class_at_budget",
                        cause=kind + "_landmark_tie_class_at_budget",
                        count=int(len(group)),
                        count_kind="exact",
                        scope=f"{scope}; A={budget}; admitted={len(anchors)}",
                    )
                )
            break
        distance = columns(group)
        nearest = np.minimum(nearest, distance.min(axis=1))
        pieces.append(distance)
        anchors.extend(group.tolist())
        available[group] = False
    matrix = np.concatenate(pieces, axis=1) if pieces else np.empty((len(unique), 0))
    ties = _nearest_ties(matrix)
    return LandmarkSet(
        unique,
        inverse,
        np.asarray(anchors, dtype=np.int64),
        matrix,
        ties,
        dict(
            records=len(rows),
            unique=len(unique),
            anchors=len(anchors),
            budget=int(budget),
            omitted_class=int(omitted),
            unrepresented=int(available.sum()),
            distance_entries=int(len(unique) * (1 + len(anchors))),
            kind=kind,
            scope=scope,
            retained_array_bytes=int(unique.nbytes + inverse.nbytes + matrix.nbytes + ties.nbytes),
        ),
    )


def seed_groups(
    likelihoods: np.ndarray, budget: int, min_cluster_size: int, omissions: list[dict] | None = None
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """K = 1 sample clusters on at most ``budget`` agreement landmarks.

    ``likelihoods``: float64[N, L, 3]. Level-wise single-linkage density clustering on the landmark agreement
    distances, each cluster lifted back to every sample whose nearest anchor it holds; returns (int64 sample-index
    arrays in sorted group order, the landmark diagnostic stats). No clusters when fewer than ``min_cluster_size``
    anchors exist. Appends landmark omissions to ``omissions``; mutates nothing else.
    """
    from .residual_births import exact_density_labels

    chosen = select(likelihoods, budget, kind="agreement", omissions=omissions, scope="K1 samples")
    if len(chosen.anchors) < min_cluster_size:
        return [], chosen.stats
    labels = exact_density_labels(
        chosen.matrix, min_cluster_size=min_cluster_size, min_samples=min_cluster_size, allow_single_cluster=False
    )
    groups = {chosen.lift(np.flatnonzero(labels == label)) for label in np.unique(labels) if label != -1}
    return [np.asarray(g, dtype=np.int64) for g in sorted(groups) if g], chosen.stats


def residual_groups(
    hard_calls: np.ndarray,
    budget: int,
    minimum_joint: int,
    config: ResidualBirthParameters,
    omissions: list[dict] | None = None,
    scope: str = "global",
    cache: dict[Any, Any] | None = None,
    *,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
    diagnostics: BlockDiagnostics | None = None,
) -> tuple[tuple[tuple[int, ...], ...], bool, dict[str, Any]]:
    """Residual record groups on at most ``budget`` Hamming landmarks.

    ``hard_calls``: int8[R, L] called residual strands. Density groups plus the content-ordered edge-clique cover of
    the landmark graph (``config.max_cluster_hamming``, ``config.max_alternative_groups``), lifted to original
    records. Returns (groups of record indices, whether a size class or landmark class was omitted, diagnostic stats).
    ``cache`` (optional, one search's recomputation-only memo) is read and extended in source order: an entry above
    its byte bound is not stored, and an entry that would cross the bound clears it first. Omissions are appended to
    ``omissions``; ``diagnostics`` records clique statistics. Mutates nothing else.
    """
    from hashlib import blake2b

    from .residual_births import _cluster

    value = np.ascontiguousarray(hard_calls)
    key = (
        budget,
        minimum_joint,
        config.max_cluster_hamming,
        config.max_alternative_groups,
        scope,
        rev("d13", reverse=reverse, keep=keep),
        value.shape,
        blake2b(memoryview(value).cast("B"), digest_size=32).digest(),
    )
    if cache is not None and key in cache:
        groups, overflow, stats, details = cache[key]
        if omissions is not None:
            omissions.extend(details)
        return groups, overflow, dict(stats, cache_hit=True)
    details = []
    chosen = select(hard_calls, budget, kind="hamming", minimum_joint=minimum_joint, omissions=details, scope=scope)
    matrix = chosen.matrix
    pairs = len(matrix) * (len(matrix) - 1)
    edges = int(np.count_nonzero(matrix <= config.max_cluster_hamming + RESIDUAL_GEOMETRY_SLACK)) - len(matrix)
    chosen.stats.update(anchor_edges=edges // 2, anchor_edge_density=edges / pairs if pairs else 0.0)
    lifted, overflow = _cluster(
        matrix,
        config.max_cluster_hamming,
        config.max_alternative_groups,
        tuple(np.ascontiguousarray(row, dtype=np.int8).tobytes() for row in chosen.rows[chosen.anchors]),
        details,
        lifted=(chosen.packed_membership(), len(hard_calls)),
        reverse=reverse,
        keep=keep,
        diagnostics=diagnostics,
    )
    result = lifted, bool(overflow or chosen.stats["omitted_class"]), chosen.stats
    if omissions is not None:
        omissions.extend(details)
    if cache is not None:
        _remember_residual_groups(cache, key, (*result, tuple(details)))
    return result


def _remember_residual_groups(cache, key, value):
    """Merge recomputation-only pool cache entries in source order."""
    if key in cache:
        return
    groups, _, _, details = value
    size = 512 + sum(64 + 36 * len(group) for group in groups) + 512 * len(details)
    if size <= 8 * 1024 * 1024:
        if cache.get("bytes", 0) + size > 8 * 1024 * 1024:
            cache.clear()
        cache[key] = value
        cache["bytes"] = cache.get("bytes", 0) + size
