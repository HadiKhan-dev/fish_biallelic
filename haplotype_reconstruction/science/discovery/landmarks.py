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
from haplotype_reconstruction.core.parameters import require_int
from haplotype_reconstruction.core.ties import rev, tie_quantum

from .diagnostics import BlockDiagnostics
from .parameters import MAX_LANDMARK_BUDGET, RESIDUAL_GEOMETRY_SLACK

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


@kernel(overloads="u64", cache=True, inline="always", nogil=True)
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@kernel(overloads=(), inline="always", cache=True, nogil=True)
def _joint_distance(known, alt, i, target_known, target_alt, j, minimum_joint):
    """Hamming distance with cubic shrinkage toward one on sparse overlap."""
    joint_count, mismatch = 0, 0
    for w in range(known.shape[1]):
        joint = known[i, w] & target_known[j, w]
        joint_count += _popcount(joint)
        mismatch += _popcount((alt[i, w] ^ target_alt[j, w]) & joint)
    if joint_count == 0:
        return 1.0
    distance = float(mismatch) / float(joint_count)
    if joint_count < minimum_joint:
        u = float(joint_count) / float(minimum_joint)
        blend = u * u * (3.0 - 2.0 * u)
        distance = (1.0 - blend) + blend * distance
    return distance


@kernel(overloads="u64[2]*4, i64", cache=True, nogil=True)
def _hamming_to(known, alt, target_known, target_alt, minimum_joint):
    out = np.empty((len(known), len(target_known)), dtype=np.float64)
    for i in range(len(known)):
        for j in range(len(target_known)):
            out[i, j] = _joint_distance(known, alt, i, target_known, target_alt, j, minimum_joint)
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


@kernel(overloads="f64[2], f64", cache=True, nogil=True)
def _nearest_ties_kernel(distance, quantum):
    u, a = distance.shape
    out = np.zeros((u, a), dtype=np.bool_)
    for i in range(u):
        row_min = np.inf
        for j in range(a):
            v = distance[i, j]
            if v < row_min:
                row_min = v
        cur_max = row_min
        cnt = 0
        for j in range(a):
            v = distance[i, j]
            if v == row_min or (v - row_min) <= quantum:
                out[i, j] = True
                cnt += 1
                if v > cur_max:
                    cur_max = v
        if cnt > 1 and cur_max > row_min:
            while True:
                prev_max = cur_max
                changed = False
                for j in range(a):
                    if not out[i, j]:
                        v = distance[i, j]
                        if (v - prev_max) <= quantum:
                            out[i, j] = True
                            changed = True
                            if v > cur_max:
                                cur_max = v
                if not changed:
                    break
    return out


def _nearest_ties(distance):
    """Every member of the first chained probability-q class, per row."""
    if distance.shape[1] <= 1:
        # Zero anchors: empty membership; one anchor: every record belongs to it.
        return np.ones(distance.shape, dtype=bool)
    return _nearest_ties_kernel(np.ascontiguousarray(distance, dtype=np.float64), float(QUANTUM))


@kernel(overloads="u64[2]*2, i64*2, i64[1], f64", cache=True, nogil=True)
def _hamming_greedy_loop(known, alt, minimum_joint, budget, init_group, quantum):
    """Fused farthest-first Hamming landmark selection after the initial anchor class."""
    u = len(known)
    n0 = len(init_group)
    matrix = np.empty((u, budget), dtype=np.float64)
    anchors = np.empty(budget, dtype=np.int64)
    available = np.ones(u, dtype=np.bool_)
    nearest = np.full(u, np.inf, dtype=np.float64)
    in_group = np.zeros(u, dtype=np.bool_)
    group_buf = np.empty(u, dtype=np.int64)
    n_anchors = 0
    omitted = 0

    if n0 > budget:
        return anchors[:0], np.empty((u, 0), dtype=np.float64), np.int64(n0), np.int64(u)

    for g in range(n0):
        idx = init_group[g]
        anchors[n_anchors] = idx
        available[idx] = False
        for i in range(u):
            d = 0.0 if i == idx else _joint_distance(known, alt, i, known, alt, idx, minimum_joint)
            matrix[i, n_anchors] = d
            if d < nearest[i]:
                nearest[i] = d
        n_anchors += 1

    while n_anchors < budget:
        max_val = -np.inf
        avail_cnt = 0
        for i in range(u):
            if available[i]:
                avail_cnt += 1
                v = nearest[i]
                if v > max_val:
                    max_val = v
        if avail_cnt == 0:
            break
        cur_min = max_val
        grp_cnt = 0
        for i in range(u):
            if available[i]:
                v = nearest[i]
                if v == max_val or (max_val - v) <= quantum:
                    group_buf[grp_cnt] = i
                    grp_cnt += 1
                    in_group[i] = True
                    if v < cur_min:
                        cur_min = v
        if grp_cnt > 1 and cur_min < max_val:
            while True:
                prev_min = cur_min
                changed = False
                for i in range(u):
                    if available[i] and not in_group[i]:
                        v = nearest[i]
                        if v == prev_min or (prev_min - v) <= quantum:
                            group_buf[grp_cnt] = i
                            grp_cnt += 1
                            in_group[i] = True
                            changed = True
                            if v < cur_min:
                                cur_min = v
                if not changed:
                    break
        if n_anchors + grp_cnt > budget:
            for g in range(grp_cnt):
                in_group[group_buf[g]] = False
            omitted = grp_cnt
            break
        if grp_cnt == 1:
            idx = group_buf[0]
            in_group[idx] = False
            anchors[n_anchors] = idx
            available[idx] = False
            for i in range(u):
                d = 0.0 if i == idx else _joint_distance(known, alt, i, known, alt, idx, minimum_joint)
                matrix[i, n_anchors] = d
                if d < nearest[i]:
                    nearest[i] = d
            n_anchors += 1
        else:
            for idx in range(u):
                if in_group[idx]:
                    in_group[idx] = False
                    anchors[n_anchors] = idx
                    available[idx] = False
                    for i in range(u):
                        d = 0.0 if i == idx else _joint_distance(known, alt, i, known, alt, idx, minimum_joint)
                        matrix[i, n_anchors] = d
                        if d < nearest[i]:
                            nearest[i] = d
                    n_anchors += 1

    unrep = 0
    for i in range(u):
        if available[i]:
            unrep += 1
    out_mat = np.empty((u, n_anchors), dtype=np.float64)
    for i in range(u):
        for j in range(n_anchors):
            out_mat[i, j] = matrix[i, j]
    return anchors[:n_anchors].copy(), out_mat, np.int64(omitted), np.int64(unrep)


@kernel(overloads="b[2], i64[1]", cache=True, nogil=True)
def _pack_memberships(nearest, inverse):
    """Each original record once per nearest-anchor tie; duplicates keep their indices."""
    u_cnt, n_anc = nearest.shape
    result = np.zeros((n_anc, (len(inverse) + 63) // 64), dtype=np.uint64)
    if u_cnt == 0 or n_anc == 0 or len(inverse) == 0:
        return result
    u_ptr = np.zeros(u_cnt + 1, dtype=np.int64)
    for u in range(u_cnt):
        cnt = 0
        for a in range(n_anc):
            if nearest[u, a]:
                cnt += 1
        u_ptr[u + 1] = u_ptr[u] + cnt
    u_anc = np.empty(u_ptr[u_cnt], dtype=np.int64)
    pos = 0
    for u in range(u_cnt):
        for a in range(n_anc):
            if nearest[u, a]:
                u_anc[pos] = a
                pos += 1
    for record in range(len(inverse)):
        u = inverse[record]
        if u < 0 or u >= u_cnt:
            continue
        p0 = u_ptr[u]
        p1 = u_ptr[u + 1]
        if p0 < p1:
            bit = np.uint64(1) << np.uint64(record & 63)
            word = record >> 6
            for p in range(p0, p1):
                result[u_anc[p], word] |= bit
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

    def packed_membership(self, max_distance: float | None = None):
        mask = self.nearest if max_distance is None else (self.nearest & (self.distances <= float(max_distance)))
        return _pack_memberships(np.ascontiguousarray(mask, dtype=np.bool_), self.inverse)

    def packed_compatible(self, max_distance: float):
        return _pack_memberships(np.ascontiguousarray(self.distances <= float(max_distance), dtype=np.bool_), self.inverse)

    def anchor_weights(self, max_distance: float | None = None) -> np.ndarray:
        """Total original-record multiplicity absorbed per anchor (ties split equally across tied nearest anchors)."""
        n_anchors = len(self.anchors)
        if n_anchors == 0:
            return np.empty(0, dtype=np.float64)
        u_counts = np.bincount(self.inverse, minlength=len(self.rows)).astype(np.float64)
        mask = self.nearest if max_distance is None else (self.nearest & (self.distances <= float(max_distance)))
        n_ties = mask.sum(axis=1)
        share = np.divide(u_counts, n_ties, out=np.zeros_like(u_counts), where=n_ties > 0)
        return np.ascontiguousarray((mask.astype(np.float64) * share[:, None]).sum(axis=0), dtype=np.float64)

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
    Below ``minimum_joint``, cubic weighting shifts Hamming distance toward 1 at zero overlap. Appends omissions to
    ``omissions`` (labelled ``scope``); mutates nothing else. Returns the LandmarkSet (anchors, nearest-anchor
    memberships, distances and diagnostic stats).
    """
    return _select(rows, budget, kind=kind, minimum_joint=minimum_joint, omissions=omissions, scope=scope)


_CENTRALITY_TILE_ROWS = 256
_CENTRALITY_GRAM_MAX_SITES = 2048


def _second_moment_centrality_signed(x_all: np.ndarray, counts: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """0/1-swap and chromosome-mirror invariant exact second-moment centrality via tiled BLAS (D04-12):
    ``c2[u] = (1 / R) * sum_r (<x_u, x_r> / L)^2``, where 0/1 swap negates ``x``.

    Computes the exact formula for all matrix sizes (eliminating the 1 << 20 random-sketch switch):
    uses tiled ``L x L`` Gram accumulation when ``L <= min(U, _CENTRALITY_GRAM_MAX_SITES)``, and
    doubly tiled candidate-vs-all dot products otherwise, keeping live tile RAM bounded in O(1).
    """
    n_rows, n_sites = x_all.shape
    total_records = int(counts.sum())
    n_cand = len(cand)
    if n_cand == 0 or n_sites == 0 or total_records == 0:
        return np.zeros(n_cand, dtype=np.float64)
    weights = counts.astype(np.float64) / float(total_records)
    inv_l2 = 1.0 / float(n_sites * n_sites)
    out = np.empty(n_cand, dtype=np.float64)
    if n_sites <= n_rows and n_sites <= _CENTRALITY_GRAM_MAX_SITES:
        gram = np.zeros((n_sites, n_sites), dtype=np.float64)
        for start in range(0, n_rows, _CENTRALITY_TILE_ROWS):
            stop = start + _CENTRALITY_TILE_ROWS
            chunk = x_all[start:stop]
            gram += (chunk.T * weights[None, start:stop]) @ chunk
        for start in range(0, n_cand, _CENTRALITY_TILE_ROWS):
            xc = x_all[cand[start : start + _CENTRALITY_TILE_ROWS]]
            out[start : start + len(xc)] = np.einsum("ij,ij->i", xc @ gram, xc) * inv_l2
        return out
    for c_start in range(0, n_cand, _CENTRALITY_TILE_ROWS):
        xc = x_all[cand[c_start : c_start + _CENTRALITY_TILE_ROWS]]
        acc = np.zeros(len(xc), dtype=np.float64)
        for r_start in range(0, n_rows, _CENTRALITY_TILE_ROWS):
            r_stop = r_start + _CENTRALITY_TILE_ROWS
            dots = xc @ x_all[r_start:r_stop].T
            acc += (dots * dots) @ weights[r_start:r_stop]
        out[c_start : c_start + len(xc)] = acc * inv_l2
    return out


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


def _unique_hamming_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact equivalent of ``np.unique(rows, axis=0, return_inverse=True, return_counts=True)`` for int8[R, L]."""
    n_rows, n_sites = rows.shape
    shifted = np.ascontiguousarray(rows.view(np.uint8) ^ np.uint8(0x80))
    raw = shifted.tobytes()
    seen: dict[bytes, int] = {}
    first_idx: list[int] = []
    counts_list: list[int] = []
    raw_inv = np.empty(n_rows, dtype=np.int64)
    pos = 0
    for i in range(n_rows):
        key = raw[pos : pos + n_sites]
        pos += n_sites
        uid = seen.get(key)
        if uid is None:
            uid = len(first_idx)
            seen[key] = uid
            first_idx.append(i)
            counts_list.append(1)
        else:
            counts_list[uid] += 1
        raw_inv[i] = uid
    n_unique = len(first_idx)
    keys_sorted = sorted(seen.keys())
    old_to_new = np.empty(n_unique, dtype=np.int64)
    order = np.empty(n_unique, dtype=np.int64)
    counts = np.empty(n_unique, dtype=np.int64)
    for new_id, key in enumerate(keys_sorted):
        old_id = seen[key]
        old_to_new[old_id] = new_id
        order[new_id] = first_idx[old_id]
        counts[new_id] = counts_list[old_id]
    unique = np.ascontiguousarray(rows[order])
    inverse = old_to_new[raw_inv]
    return unique, inverse, counts


def _select(rows, budget, *, kind, minimum_joint=1, omissions=None, scope="global", _return_packed=False):
    """O(R log R * L + A*R log R + R*A*L) work; linear-in-R live arrays.

    Selection computes each unique-record/anchor distance once. Hamming distances
    use packed words; genotype agreement uses the fixed site/genotype sum.
    The Cauchy-Schwarz self-agreement maximum supplies the K1 distance offset.
    No R-by-R array is constructed, including when unique count is <= A.
    """
    from .residual_births import sample_sum

    if kind not in ("agreement", "hamming"):
        raise ValueError(kind)
    require_int(budget, "budget", low=1, high=MAX_LANDMARK_BUDGET, error=ValueError)
    budget = int(budget)
    rows = np.ascontiguousarray(rows)
    shape = rows.shape[1:]
    if rows.shape[0] == 0 or rows.size == 0:
        unique = np.empty((0,) + shape, dtype=rows.dtype)
        inverse = np.zeros(len(rows), dtype=np.int64)
        anchors_arr = np.empty(0, dtype=np.int64)
        matrix = np.empty((0, 0), dtype=np.float64)
        ties = np.empty((0, 0), dtype=bool)
        lset = LandmarkSet(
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
        if _return_packed:
            empty_u64 = np.empty((0, 0), dtype=np.uint64)
            return lset, empty_u64, empty_u64
        return lset
    if kind == "hamming" and rows.dtype == np.int8 and rows.ndim == 2:
        unique, inverse, counts = _unique_hamming_rows(rows)
    else:
        unique, inverse, counts = np.unique(
            rows.reshape(len(rows), -1), axis=0, return_inverse=True, return_counts=True
        )
        unique = np.ascontiguousarray(unique.reshape((-1,) + shape))
    if kind == "hamming":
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
        omitted = 0
        eligible = np.arange(len(unique), dtype=np.int64)
        cand = eligible if proto_called < minimum_joint else eligible[_winning(initial, descending=False)]
        if proto_called < minimum_joint or len(cand) > budget:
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
                                scope=f"{scope}; A={budget}; admitted=0",
                            )
                        )
                cand = np.asarray(chosen_pair, dtype=np.int64)
        anchors_arr, matrix, omitted_loop, unrep = _hamming_greedy_loop(
            known, alt, int(minimum_joint), int(budget), np.ascontiguousarray(cand, dtype=np.int64), float(QUANTUM)
        )
        if int(omitted_loop) > 0:
            omitted += int(omitted_loop)
            if omissions is not None:
                omissions.append(
                    dict(
                        kind="tie_class_at_budget",
                        cause=kind + "_landmark_tie_class_at_budget",
                        count=int(omitted_loop),
                        count_kind="exact",
                        scope=f"{scope}; A={budget}; admitted={len(anchors_arr)}",
                    )
                )
        ties = _nearest_ties(matrix)
        lset = LandmarkSet(
            unique,
            inverse,
            anchors_arr,
            matrix,
            ties,
            dict(
                records=len(rows),
                unique=len(unique),
                anchors=len(anchors_arr),
                budget=int(budget),
                omitted_class=int(omitted),
                unrepresented=int(unrep),
                distance_entries=int(len(unique) * (1 + len(anchors_arr))),
                kind=kind,
                scope=scope,
                retained_array_bytes=int(unique.nbytes + inverse.nbytes + matrix.nbytes + ties.nbytes),
            ),
        )
        if _return_packed:
            return lset, known, alt
        return lset
    prototype = (sample_sum(rows.reshape(len(rows), -1)) / len(rows)).reshape((1,) + shape)
    ceiling = _agreement_ceiling(unique)
    initial = _agreement_to(unique, prototype, ceiling)[:, 0]

    def columns(indices):
        out = _agreement_to(unique, unique[indices], ceiling)
        out[indices, np.arange(len(indices))] = 0.0
        return out

    anchors, pieces = [], []
    available = np.ones(len(unique), dtype=bool)
    nearest = np.full(len(unique), np.inf)
    omitted = 0
    while available.any() and len(anchors) < budget:
        eligible = np.flatnonzero(available)
        if not anchors:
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
            scores = nearest[eligible]
            group = eligible[_winning(scores, descending=True)]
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
    """K = 1 sample clusters on at most ``budget`` weighted agreement landmarks (D04-02).

    ``likelihoods``: float64[N, L, 3]. Weighted level-wise single-linkage density clustering on the landmark
    agreement distances (preserving exact duplicate multiplicities and smooth anchor absorption across the
    landmark budget), each cluster lifted back to every sample whose nearest anchor it holds; returns (int64
    sample-index arrays in sorted group order, the landmark diagnostic stats). Appends landmark omissions to
    ``omissions``; mutates nothing else.
    """
    from .residual_births import exact_density_labels

    # Uniform observations carry no genotype information. Multiplicity alone
    # cannot make them a density peak, even if many samples lack this block.
    use = np.flatnonzero(np.any(np.ptp(likelihoods, axis=2) > 0.0, axis=1))
    chosen = select(likelihoods[use], budget, kind="agreement", omissions=omissions, scope="K1 samples")
    if len(likelihoods) < min_cluster_size or len(chosen.anchors) < 2:
        return [], chosen.stats
    weights = chosen.anchor_weights()
    labels = exact_density_labels(
        chosen.matrix,
        min_cluster_size=min_cluster_size,
        min_samples=min_cluster_size,
        allow_single_cluster=False,
        weights=weights,
    )
    groups = {chosen.lift(np.flatnonzero(labels == label)) for label in np.unique(labels) if label != -1}
    return [use[np.asarray(g, dtype=np.int64)] for g in sorted(groups) if len(g) >= min_cluster_size], chosen.stats


@kernel(overloads="u64[2]*2, i64[1]*2, i64, f64", cache=True, nogil=True)
def _compatible_members(known, alt, members, multiplicity, minimum_joint, bound):
    """Peel the most conflicting descriptors until the group meets the diameter bound.

    Degree counts incompatible records, including duplicates. Remove a complete
    tied class together so input order and allele coding cannot resolve a tie.
    Recheck each pair at most once, on removal, to use linear scratch.
    """
    m = len(members)
    valid = np.ones(m, dtype=np.bool_)
    if m <= 1:
        return valid
    degree = np.zeros(m, dtype=np.int64)
    for i in range(m):
        mi = members[i]
        for j in range(i):
            if _joint_distance(known, alt, mi, known, alt, members[j], minimum_joint) > bound:
                degree[i] += multiplicity[j]
                degree[j] += multiplicity[i]
    max_deg = 0
    for i in range(m):
        if degree[i] > max_deg:
            max_deg = degree[i]
    if max_deg == 0:
        return valid
    removed = np.empty(m, dtype=np.int64)
    while True:
        worst = 0
        for i in range(m):
            if degree[i] > worst:
                worst = degree[i]
        if worst == 0:
            break
        n_rem = 0
        for i in range(m):
            if degree[i] == worst:
                removed[n_rem] = i
                n_rem += 1
                valid[i] = False
                degree[i] = 0
        for r in range(n_rem):
            ri = removed[r]
            mi = members[ri]
            mult_i = multiplicity[ri]
            for j in range(m):
                if valid[j] and degree[j] > 0:
                    if _joint_distance(known, alt, mi, known, alt, members[j], minimum_joint) > bound:
                        degree[j] -= mult_i
    return valid


_DEFAULT_COMPATIBLE_MEMBERS = _compatible_members


@kernel(overloads="i64[1]*4, i64", cache=True, nogil=True)
def _group_unique_descriptors(inverse, ids, stamp_buf, pos_buf, stamp):
    """Extract unique descriptors, local inverse, and multiplicities in O(|ids|) without sorting."""
    n = len(ids)
    desc = np.empty(n, dtype=np.int64)
    counts = np.empty(n, dtype=np.int64)
    local_inv = np.empty(n, dtype=np.int64)
    m = 0
    for k in range(n):
        u = inverse[ids[k]]
        if stamp_buf[u] != stamp:
            stamp_buf[u] = stamp
            pos_buf[u] = m
            desc[m] = u
            counts[m] = 1
            local_inv[k] = m
            m += 1
        else:
            p = pos_buf[u]
            counts[p] += 1
            local_inv[k] = p
    return desc[:m].copy(), local_inv, counts[:m].copy()


@kernel(overloads="u64[2]*2, i64[1]*3, i64, f64", cache=True, nogil=True)
def _filter_compatible_groups(known, alt, inverse, offsets, flat, minimum_joint, bound):
    """Fused diameter recheck across all lifted residual groups with O(U) timestamp dedup."""
    n_unique = len(known)
    n_groups = len(offsets) - 1
    total = len(flat)
    keep_mask = np.ones(total, dtype=np.bool_)
    seen_stamp = np.zeros(n_unique, dtype=np.int64)
    desc_pos = np.empty(n_unique, dtype=np.int64)
    max_g = 0
    for g in range(n_groups):
        gl = offsets[g + 1] - offsets[g]
        if gl > max_g:
            max_g = gl
    members = np.empty(max_g, dtype=np.int64)
    mult = np.empty(max_g, dtype=np.int64)
    degree = np.empty(max_g, dtype=np.int64)
    valid = np.empty(max_g, dtype=np.bool_)
    removed = np.empty(max_g, dtype=np.int64)
    excluded = np.int64(0)
    for g in range(n_groups):
        start = offsets[g]
        stop = offsets[g + 1]
        stamp = g + 1
        m = 0
        for p in range(start, stop):
            u = inverse[flat[p]]
            if seen_stamp[u] != stamp:
                seen_stamp[u] = stamp
                desc_pos[u] = m
                members[m] = u
                mult[m] = 1
                m += 1
            else:
                mult[desc_pos[u]] += 1
        if m <= 1:
            continue
        for i in range(m):
            degree[i] = 0
            valid[i] = True
        for i in range(m):
            mi = members[i]
            for j in range(i):
                if _joint_distance(known, alt, mi, known, alt, members[j], minimum_joint) > bound:
                    degree[i] += mult[j]
                    degree[j] += mult[i]
        max_deg = 0
        for i in range(m):
            if degree[i] > max_deg:
                max_deg = degree[i]
        if max_deg == 0:
            continue
        while True:
            worst = 0
            for i in range(m):
                if degree[i] > worst:
                    worst = degree[i]
            if worst == 0:
                break
            n_rem = 0
            for i in range(m):
                if degree[i] == worst:
                    removed[n_rem] = i
                    n_rem += 1
                    valid[i] = False
                    degree[i] = 0
            for r in range(n_rem):
                ri = removed[r]
                mi = members[ri]
                mult_i = mult[ri]
                for j in range(m):
                    if valid[j] and degree[j] > 0:
                        if _joint_distance(known, alt, mi, known, alt, members[j], minimum_joint) > bound:
                            degree[j] -= mult_i
        for p in range(start, stop):
            if not valid[desc_pos[inverse[flat[p]]]]:
                keep_mask[p] = False
                excluded += 1
    return keep_mask, excluded


_RESIDUAL_CACHE_MAX_BYTES = 8 * 1024 * 1024


class _PackedResidualCacheEntry:
    """Compact int32 CSR representation of cached residual groups (~9x smaller than Python tuples)."""

    __slots__ = ("offsets", "flat", "overflow", "stats", "details", "size")

    def __init__(self, groups, overflow, stats, details):
        n_groups = len(groups)
        total = sum(len(g) for g in groups)
        offsets = np.empty(n_groups + 1, dtype=np.int32 if total < 2**31 else np.int64)
        pos = 0
        offsets[0] = 0
        for i, g in enumerate(groups):
            pos += len(g)
            offsets[i + 1] = pos
        flat = np.fromiter((x for g in groups for x in g), dtype=np.int64, count=total)
        if total == 0 or int(flat.max()) < 2**31:
            flat = flat.astype(np.int32)
        self.offsets = offsets
        self.flat = flat
        self.overflow = bool(overflow)
        self.stats = stats
        self.details = details
        self.size = 512 + int(offsets.nbytes) + int(flat.nbytes) + 512 * len(details)

    def unpack(self):
        flat_list = self.flat.tolist()
        offs = self.offsets.tolist()
        return tuple(tuple(flat_list[offs[i] : offs[i + 1]]) for i in range(len(offs) - 1))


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
    """Residual record groups on at most ``budget`` weighted Hamming landmarks with diameter-bounded lifting (D04-03).

    ``hard_calls``: int8[R, L] called residual strands. Weighted density groups plus the content-ordered edge-clique
    cover of the landmark graph (``config.max_cluster_hamming``, ``config.max_alternative_groups``), lifted back to
    original records whose distance to every anchor in the group stays within ``max_cluster_hamming``. Returns
    (groups of record indices, whether a size class or landmark class was omitted, diagnostic stats).
    ``cache`` (optional, one search's recomputation-only memo) is read and extended in compact LRU order: an entry above
    its byte bound is not stored, and an entry that would cross the bound evicts oldest entries first. Omissions are
    appended to ``omissions``; ``diagnostics`` records clique statistics. Mutates nothing else.
    """
    from hashlib import blake2b

    from .residual_births import _cluster

    require_int(budget, "budget", low=1, high=MAX_LANDMARK_BUDGET, error=ValueError)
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
        entry = cache.pop(key)
        cache[key] = entry
        if isinstance(entry, _PackedResidualCacheEntry):
            groups = entry.unpack()
            overflow, stats, details = entry.overflow, entry.stats, entry.details
        else:
            groups, overflow, stats, details = entry
        if omissions is not None:
            omissions.extend(details)
        return groups, overflow, dict(stats, cache_hit=True)
    details = []
    bound = float(config.max_cluster_hamming) + RESIDUAL_GEOMETRY_SLACK
    # Identical records share a zero diagonal in the anchor matrix. Exclude
    # those with too little overlap to pass even against an identical copy.
    called = np.count_nonzero(value >= 0, axis=1)
    fraction = np.minimum(1.0, called / max(1, minimum_joint))
    use = np.flatnonzero((called > 0) & (1.0 - fraction**2 * (3.0 - 2.0 * fraction) <= bound))
    selected = value if len(use) == len(value) else value[use]
    chosen, known, alt = _select(
        selected,
        budget,
        kind="hamming",
        minimum_joint=minimum_joint,
        omissions=details,
        scope=scope,
        _return_packed=True,
    )
    matrix = chosen.matrix
    pairs = len(matrix) * (len(matrix) - 1)
    edges = int(np.count_nonzero(matrix <= bound)) - len(matrix)
    chosen.stats.update(anchor_edges=edges // 2, anchor_edge_density=edges / pairs if pairs else 0.0)
    lifted, overflow = _cluster(
        matrix,
        config.max_cluster_hamming,
        config.max_alternative_groups,
        tuple(np.ascontiguousarray(row, dtype=np.int8).tobytes() for row in chosen.rows[chosen.anchors]),
        details,
        lifted=(chosen.packed_membership(max_distance=bound), len(selected)),
        weights=chosen.anchor_weights(max_distance=bound),
        compat=chosen.packed_compatible(bound),
        reverse=reverse,
        keep=keep,
        diagnostics=diagnostics,
    )
    if lifted and len(chosen.rows) > len(chosen.anchors):
        # Missing-aware distance has no triangle inequality. Two valid
        # attachments to one anchor need not be compatible with each other.
        checked = set()
        if _compatible_members is _DEFAULT_COMPATIBLE_MEMBERS:
            n_groups = len(lifted)
            total = sum(len(g) for g in lifted)
            offsets = np.empty(n_groups + 1, dtype=np.int64)
            pos = 0
            offsets[0] = 0
            for i, g in enumerate(lifted):
                pos += len(g)
                offsets[i + 1] = pos
            flat = np.fromiter((x for g in lifted for x in g), dtype=np.int64, count=total)
            keep_mask, excluded_i64 = _filter_compatible_groups(
                known, alt, chosen.inverse, offsets, flat, int(minimum_joint), bound
            )
            excluded = int(excluded_i64)
            if excluded == 0:
                checked.update(g for g in lifted if len(g) >= 2)
            else:
                for i, g in enumerate(lifted):
                    s0 = int(offsets[i])
                    s1 = int(offsets[i + 1])
                    km = keep_mask[s0:s1]
                    if km.all():
                        if len(g) >= 2:
                            checked.add(g)
                    else:
                        kept = tuple(flat[s0:s1][km].tolist())
                        if len(kept) >= 2:
                            checked.add(kept)
        else:
            stamp_buf = np.zeros(len(chosen.rows), dtype=np.int64)
            pos_buf = np.empty(len(chosen.rows), dtype=np.int64)
            excluded = 0
            for gi, group in enumerate(lifted, start=1):
                ids = np.asarray(group, dtype=np.int64)
                descriptors, local_inv, counts = _group_unique_descriptors(
                    chosen.inverse, ids, stamp_buf, pos_buf, gi
                )
                valid = _compatible_members(known, alt, descriptors, counts, minimum_joint, bound)
                kept = ids[valid[local_inv]]
                excluded += len(ids) - len(kept)
                if len(kept) >= 2:
                    checked.add(tuple(kept.tolist()))
        chosen.stats["diameter_excluded_memberships"] = excluded
        chosen.stats["diameter_groups_lost"] = len(lifted) - len(checked)
        lifted = tuple(sorted(checked))
    if len(use) != len(value):
        lifted = tuple(tuple(int(use[i]) for i in group) for group in lifted)
        chosen.stats["insufficient_overlap"] = len(value) - len(use)
    result = lifted, bool(overflow or chosen.stats["omitted_class"]), chosen.stats
    if omissions is not None:
        omissions.extend(details)
    if cache is not None:
        _remember_residual_groups(cache, key, (*result, tuple(details)))
    return result


def _remember_residual_groups(cache, key, value):
    """Merge recomputation-only pool cache entries in compact LRU order."""
    if key in cache:
        cache[key] = cache.pop(key)
        return
    groups, overflow, stats, details = value
    entry = _PackedResidualCacheEntry(groups, overflow, stats, details)
    size = entry.size
    if size <= _RESIDUAL_CACHE_MAX_BYTES:
        used = int(cache.get("bytes", 0))
        if used + size > _RESIDUAL_CACHE_MAX_BYTES:
            for old_key in list(cache.keys()):
                if old_key == "bytes":
                    continue
                old_val = cache.pop(old_key)
                if isinstance(old_val, _PackedResidualCacheEntry):
                    used -= old_val.size
                else:
                    old_groups, _, _, old_details = old_val
                    used -= 512 + sum(64 + 36 * len(g) for g in old_groups) + 512 * len(old_details)
                if used < 0:
                    used = 0
                if used + size <= _RESIDUAL_CACHE_MAX_BYTES:
                    break
        cache[key] = entry
        cache["bytes"] = used + size
