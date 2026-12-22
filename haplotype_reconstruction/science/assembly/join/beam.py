"""The endpoint beam: candidate chromosome paths through a batch's blocks from linker transitions,
and the maximum transition gap used by both beam and linker.

A path picks one founder per block. Its score is the sum over all active edges u < v within the maximum gap
(a missing gap contributes nothing) of the mirror-symmetric edge weight w(u, v) = 0.5 * (1 / deg_in(v) + 1 / deg_out(u))
times the log transition weight log S(u, v). The endpoint beam runs bidirectionally: one forward beam (Pass 1 left to
right keeping at most a quota of paths per endpoint founder, followed by Pass 2 refining backwards from n - 1 down to 0
and archiving every kept path) and one mirror-reversed beam on the transposed reversed transitions, then unions their
archives (unreversing the reversed paths) and rescores the union under the symmetric edge weights. Cut tie classes are
split in mirror-symmetric canonical content order; every endpoint stays within its quota.
Constant transition families use first-covering representatives without Cartesian enumeration.

Arithmetic and ties: the log transitions are float64 (linker.em), and per-block step scores accumulate in float64 in
past-block order with symmetric weights w(u, v). Candidates are ranked by anchored tie classes of their scores
(core.ties rules; quantum ``ties.quantum("beam", scale of the cut)``), with mirror-symmetric key
``(min(path, path[::-1]), path)`` deciding inside a class; identical paths are kept once (their best score); an
endpoint's quota keeps at most q paths, including when it cuts a tie class. The archive is returned in the same
tie-class order (descending score, content inside a class), so the panel search's pool order is a content order up to
genuine score differences.

Owns: endpoint beam, constant family, linkage and maximum gap.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj08.
Invariant: Endpoint quotas split cut classes; archive/pass-2 sums and running pass-1 sums remain distinct.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.ties import count_vector_classes, motion, quantum
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE

from ..linker.em import Transitions
from .state import DEFAULT_TIE_SETTINGS

# Beam-cut census: scores of the paths within this many ranks of an endpoint's quota are recorded per cut.
_CENSUS_RANKS = 3


@dataclass(frozen=True)
class CartesianBeamFamily:
    """A complete Cartesian path family with one common linkage score.

    This is an exact representation of candidate membership, not a claim that the paths have
    equal genotype evidence or released alleles. Only O(B*K) first-covering members
    become proposals; omitted combinations are not evaluated. ``reverse`` preserves
    the beam's convention-reversal order.
    """

    founders: tuple[int, ...] = record_field("state", axes=(), units="1", dtype="tuple[int, ...]")
    score: float = record_field("state", axes=(), units="1", dtype="float64")
    reverse: bool = record_field("state", axes=(), units="1", dtype="bool", default=False)

    @property
    def cardinality(self) -> int:
        """The exact number of represented paths, without a fixed-width integer limit."""
        return math.prod(self.founders)

    def first_covering(self, block: int, founder: int) -> tuple[int, ...]:
        """The first old-order member covering one endpoint; no other members are selected."""
        if not 0 <= founder < self.founders[block]:
            raise IndexError(founder)
        path = [count - 1 if self.reverse else 0 for count in self.founders]
        path[block] = founder
        return tuple(path)

    def covering(self) -> list[tuple[tuple[int, ...], float]]:
        """Distinct first-covering proposals, in canonical path content order."""
        paths = {self.first_covering(block, row) for block, count in enumerate(self.founders) for row in range(count)}
        return [(path, self.score) for path in sorted(paths, reverse=self.reverse)]


class GapHorizon(int):
    """Integer active-gap support paired with a continuous decay horizon for C^1-smooth edge weights (D06-10).

    Behaves as a plain ``int`` for linker gap bounds and equality checks, while carrying ``horizon``
    (in block steps; ``math.inf`` when expected changes vanish) so :func:`_edge_weights` decays
    smoothly to zero at ``d = horizon + 1`` with zero jump as ``horizon`` crosses integer values.
    """

    horizon: float

    def __new__(cls, limit: int, horizon: float) -> GapHorizon:
        obj = super().__new__(cls, int(limit))
        obj.horizon = float(horizon)
        return obj


def _gap_affinity(distance: int, horizon: float | None) -> float:
    """Smooth compactly supported C^1 edge affinity ``a(d; h) = max(0, 1 - (d - 1)/h)^2`` (1.0 if unbounded)."""
    if horizon is None or not math.isfinite(horizon):
        return 1.0
    if distance <= 1:
        return 1.0
    if horizon <= 1.0:
        return 0.0
    ratio = 1.0 - float(distance - 1) / horizon
    return ratio * ratio if ratio > 0.0 else 0.0


def _edge_weights(lookup, gap_limit: int) -> list[list[float]]:
    """Mirror-symmetric edge weights w(u, v) = 0.5 * (a(u, v) / deg_in(v) + a(u, v) / deg_out(u)) for active u < v.

    When ``gap_limit`` is a :class:`GapHorizon`, ``a(u, v)`` decays C^1-smoothly with ``v - u`` (D06-10) so new
    diagonals enter at weight 0 with zero derivative; plain ``int`` callers use unit affinities.
    """
    n = len(lookup)
    horizon = getattr(gap_limit, "horizon", None)
    deg_in = [0.0] * n
    deg_out = [0.0] * n
    aff = [[0.0] * n for _ in range(n)]
    limit = int(gap_limit)
    for u in range(n):
        for v in range(u + 1, min(n, u + limit + 1)):
            if lookup[u][v] is not None:
                a = _gap_affinity(v - u, horizon)
                if a > 0.0:
                    aff[u][v] = a
                    deg_out[u] += a
                    deg_in[v] += a
    weights = [[0.0] * n for _ in range(n)]
    for u in range(n):
        for v in range(u + 1, min(n, u + limit + 1)):
            a = aff[u][v]
            if a > 0.0:
                weights[u][v] = 0.5 * (a / deg_in[v] + a / deg_out[u])
    return weights


def _mirror_path_keys(paths: np.ndarray) -> np.ndarray:
    """int64[m, 2 * B] mirror-symmetric content keys ``(min(path, path[::-1]), path)`` per row."""
    arr = np.asarray(paths, dtype=np.int64)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.empty((arr.shape[0], 2 * arr.shape[1]), dtype=np.int64)
    rev = arr[:, ::-1]
    diff = arr != rev
    has_diff = diff.any(axis=1)
    first_diff = np.argmax(diff, axis=1)
    row_idx = np.arange(len(arr))
    rev_smaller = has_diff & (rev[row_idx, first_diff] < arr[row_idx, first_diff])
    chosen = np.where(rev_smaller[:, None], rev, arr)
    return np.ascontiguousarray(np.concatenate((chosen, arr), axis=1), dtype=np.int64)


def _reversed_transitions(transitions: Transitions) -> Transitions:
    """Chromosome-reversed transitions: block ``i`` maps to ``n - 1 - i``, each matrix transposed."""
    rev_founders = np.ascontiguousarray(transitions.founders[::-1], dtype=np.int64)
    rev_log_forward = tuple(
        tuple(np.ascontiguousarray(mat.T, dtype=np.float64) for mat in reversed(gap_mats))
        for gap_mats in transitions.log_forward
    )
    return Transitions(founders=rev_founders, log_forward=rev_log_forward)


def _ordered_archive(archive, blocks, *, tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS):
    if not archive:
        return []
    keys = list(archive.keys())
    paths = np.asarray(keys, dtype=np.int64).reshape(len(archive), blocks)
    scores = np.asarray(list(archive.values()), dtype=np.float64)
    ranked, _, _, _ = _ranked(paths, scores, dedup=False, tie_settings=tie_settings)
    # The archive's keys are tuples of Python ints already (scores: Python floats of the same float64 values).
    return list(zip([keys[i] for i in ranked.tolist()], scores[ranked].tolist(), strict=False))


def _constant_family(
    transitions: Transitions,
    gap_limit: int,
    *,
    lookup=None,
    weights=None,
    tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
) -> CartesianBeamFamily | None:
    """Recognize the complete family when total weighted transition spread stays within one beam tie quantum (D06-09).

    Recognition is O(B G K^2) for B blocks, G active gaps and at most K rows per block; the returned family
    occupies O(B) storage. Using the beam quantum ``ties.quantum("beam", |score|)`` instead of 0-ULP float
    equality removes the regime switch between exact 0 and 1e-16 rounding noise while staying mirror-symmetric
    (min, max and mean are transpose-invariant).
    """
    founders = tuple(int(count) for count in transitions.founders)
    if lookup is None:
        lookup = _lookup(transitions)
    if weights is None:
        weights = _edge_weights(lookup, gap_limit)
    limit = int(gap_limit)
    score_terms: list[float] = []
    spread_terms: list[float] = []
    for current in range(1, len(founders)):
        for past in range(max(0, current - limit), current):
            matrix = lookup[past][current]
            w = weights[past][current]
            if matrix is None or w == 0.0 or matrix.size == 0:
                continue
            if np.isnan(matrix).any():
                return None
            lo = float(np.min(matrix))
            hi = float(np.max(matrix))
            if not (math.isfinite(lo) and math.isfinite(hi)):
                if lo != hi:
                    return None
                score_terms.append(w * lo)
                spread_terms.append(0.0)
            else:
                score_terms.append(w * float(np.mean(matrix)))
                spread_terms.append(w * (hi - lo))
    total_score = math.fsum(score_terms) if all(math.isfinite(v) for v in score_terms) else sum(score_terms)
    total_spread = math.fsum(spread_terms)
    scale = abs(total_score) if math.isfinite(total_score) else 0.0
    if total_spread > quantum("beam", scale):
        return None
    return CartesianBeamFamily(founders, float(total_score), tie_settings.reverse)


def _constant_family_cuts(
    family,
    transitions,
    gap_limit,
    quota,
    overrides,
    counter,
    key,
    *,
    lookup=None,
    weights=None,
    tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
):
    """Record the same endpoint-cut diagnostics without enumerating constant-score members."""
    sizes = family.founders
    if lookup is None:
        lookup = _lookup(transitions)
    if weights is None:
        weights = _edge_weights(lookup, gap_limit)
    steps = _step_scores(np.zeros(len(sizes), dtype=np.int64), lookup, gap_limit, weights=weights)
    prefix = 1
    forward_score = 0.0
    for current in range(1, len(sizes)):
        prefix *= sizes[current - 1]
        forward_score += float(steps[current])
        _constant_cut(
            sizes[current],
            prefix,
            current,
            quota,
            overrides,
            counter,
            None if key is None else f"{key}/p1/b{current}",
            forward_score,
            tie_settings=tie_settings,
        )
    for block in range(len(sizes) - 1, -1, -1):
        _constant_cut(
            sizes[block],
            family.cardinality // sizes[block],
            block,
            quota,
            overrides,
            counter,
            None if key is None else f"{key}/p2/b{block}",
            family.score,
            tie_settings=tie_settings,
        )


def _constant_cut(
    founders,
    members,
    block,
    quota,
    overrides,
    counter,
    key,
    score,
    *,
    tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
):
    inside = False
    collect = key is not None and ties.census_enabled(sink=tie_settings.census)
    for founder in range(founders):
        limit = int(overrides.get((block, founder), quota)) if overrides else int(quota)
        inside |= members > limit
        if collect and members > 1:
            low, high = max(0, limit - _CENSUS_RANKS), min(members, limit + _CENSUS_RANKS)
            if high - low > 1:
                ties.census("assembly.beam_cut", f"{key}/e{founder}", [score] * (high - low), sink=tie_settings.census)
    # count_vector_classes never reads its classes argument (kept for the calling interface).
    count_vector_classes(counter, "assembly.beam_cut", 0, (), inside)


def _lookup(transitions: Transitions) -> list[list[np.ndarray | None]]:
    """lookup[past][current]: the log transition matrix between two blocks, or None (unfitted gap)."""
    n = transitions.blocks
    return [
        [transitions.matrix(past, current) if past < current else None for current in range(n)] for past in range(n)
    ]


def _step_scores(path, lookup, gap_limit: int, weights=None) -> np.ndarray:
    """float64[n] per-step scores of one path (step 0 is 0): symmetric edge-weighted sum of transitions into each
    block (w(u, v) = 0.5 * (1 / deg_in(v) + 1 / deg_out(u)), float64 sums in past-block order)."""
    num_blocks = len(path)
    if weights is None:
        weights = _edge_weights(lookup, gap_limit)
    step_scores = np.zeros(num_blocks, dtype=np.float64)
    for current in range(1, num_blocks):
        earliest = max(0, current - gap_limit)
        step_total = 0.0
        for past in range(earliest, current):
            matrix = lookup[past][current]
            if matrix is not None:
                step_total += weights[past][current] * float(matrix[path[past], path[current]])
        step_scores[current] = step_total
    return step_scores


def _step_scores_many(paths, lookup, gap_limit: int, weights=None) -> np.ndarray:
    """float64[P, n] per-step scores of every path (rows of ``paths``): :func:`_step_scores` vectorised over the
    paths, each element the same float64 sum in past-block order."""
    n_paths, num_blocks = paths.shape
    if weights is None:
        weights = _edge_weights(lookup, gap_limit)
    steps = np.zeros((n_paths, num_blocks), dtype=np.float64)
    for current in range(1, num_blocks):
        earliest = max(0, current - gap_limit)
        step_total = np.zeros(n_paths, dtype=np.float64)
        for past in range(earliest, current):
            matrix = lookup[past][current]
            if matrix is not None:
                step_total += weights[past][current] * matrix[paths[:, past], paths[:, current]]
        steps[:, current] = step_total
    return steps


def _pack_rows(arr: np.ndarray, *, reverse: bool = False) -> np.ndarray:
    """Single-column lexicographic byte view of int64[n, m] (1 byte/col when values fit in 0..255)."""
    n, m = arr.shape
    if n == 0 or m == 0:
        return np.zeros(n, dtype=np.int64)
    mn = int(arr.min())
    mx = int(arr.max())
    if mn >= 0 and mx < 256:
        packed = np.ascontiguousarray(arr, dtype=np.uint8)
        if reverse:
            packed = np.uint8(255) - packed
        return packed.view(f"V{m}").ravel()
    # Order-preserving unsigned big-endian encoding for arbitrary int64 values.
    ordered = arr.astype(np.uint64) ^ np.uint64(1 << 63)
    if reverse:
        ordered = ~ordered
    return np.ascontiguousarray(ordered, dtype=">u8").view(f"V{8 * m}").ravel()


def _ranked(paths, scores, *, dedup: bool = True, tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS):
    """Tie-class order of the candidates, identical paths kept once when ``dedup`` is true (their best-scoring
    copy, the first index among equal scores). Tie classes break by mirror-symmetric
    ``(min(path, path[::-1]), path)`` (reversed when ``tie_settings.reverse=True``). Returns (kept indices in
    decision order, their classes in that order, wide classes, the quantum)."""
    scores = np.asarray(scores, dtype=np.float64)
    paths = np.asarray(paths, dtype=np.int64)
    count = len(paths)
    if count == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 0, quantum("beam", 0.0)
    if np.isnan(scores).any():
        raise ValueError("tie classes of NaN are undefined")
    if dedup and count > 1:
        packed = _pack_rows(paths)
        grouped = np.lexsort((-scores, packed))
        ordered_p = packed[grouped]
        first = np.empty(count, dtype=bool)
        first[0] = True
        first[1:] = ordered_p[1:] != ordered_p[:-1]
        representatives = grouped[first]
    else:
        representatives = np.arange(count, dtype=np.int64)
    values = scores[representatives]
    n = len(values)
    finite = values[np.isfinite(values)]
    q = quantum("beam", float(np.max(np.abs(finite))) if finite.size else 0.0)
    if n == 1:
        return representatives, np.zeros(1, dtype=np.int64), 0, q

    signed = -values
    order = np.argsort(signed, kind="mergesort")
    class_raw, _, _ = ties._class_membership(values, order, -1.0, q, 0.0, False)
    class_sorted = class_raw[order]
    starts = np.flatnonzero(np.r_[True, class_sorted[1:] != class_sorted[:-1]])
    ends = np.r_[starts[1:], n]
    wide_count = 0

    # Materialize mirror-symmetric keys and tie-break only for multi-member classes.
    sizes = ends - starts
    in_multi = sizes[class_sorted] > 1
    if np.any(in_multi):
        m_pos = np.flatnonzero(in_multi)
        m_cls = class_sorted[m_pos]
        m_idx = order[m_pos]
        sym = _mirror_path_keys(paths[representatives[m_idx]])
        m_key = _pack_rows(sym, reverse=tie_settings.reverse)
        sub_ord = np.lexsort((m_key, m_cls))
        order[m_pos] = m_idx[sub_ord]

    return representatives[order].astype(np.int64), class_sorted.astype(np.int64), wide_count, q


def _cut_boundaries(values, classes, cut_classes, q):
    """Boundary-guard events of a beam cut: leader-anchored distances entering and leaving each class an endpoint
    quota cuts (values and classes in decision order, classes non-decreasing) that lie within BOUNDARY_GUARD noise
    motions of q. Matches W1A core.ties leader-anchored balls."""
    guard_motion = motion("beam")
    if guard_motion is None or not cut_classes or len(values) == 0:
        return ()
    starts = np.flatnonzero(np.r_[True, classes[1:] != classes[:-1]])
    high = np.maximum.reduceat(values, starts)
    guard = ties.BOUNDARY_GUARD * guard_motion
    events: dict[int, float] = {}
    for c in sorted(cut_classes):
        if c > 0:
            gap = float(high[c - 1] - high[c])
            if math.isfinite(gap) and abs(gap - q) <= guard:
                events[int(c - 1)] = gap
        if c + 1 < len(starts):
            gap = float(high[c] - high[c + 1])
            if math.isfinite(gap) and abs(gap - q) <= guard:
                events[int(c)] = gap
    return tuple(events[edge] for edge in sorted(events))


def _endpoint_order(
    paths,
    scores,
    block,
    quota,
    overrides,
    *,
    dedup: bool = True,
    counter=None,
    census_key=None,
    tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
):
    """Indices of the candidates kept at ``block``, in selection (decision) order.

    Order: descending score classes, canonical content inside each class. Identical
    paths occur once. Keep at most the endpoint quota, splitting the cut class in
    that content order. Prepared local row indices are canonical content ranks.
    """
    ranked, in_order, wide, q = _ranked(paths, scores, dedup=dedup, tie_settings=tie_settings)
    endpoint = paths[ranked, block]
    n = len(ranked)
    kept = np.zeros(n, dtype=bool)
    collect = census_key is not None and ties.census_enabled(sink=tie_settings.census)
    scores = np.asarray(scores, dtype=np.float64)
    inside = False
    cut_classes = set()
    if n > 0:
        ep_order = np.argsort(endpoint, kind="stable")
        ep_sorted = endpoint[ep_order]
        boundaries = np.flatnonzero(np.r_[True, ep_sorted[1:] != ep_sorted[:-1], True])
        for idx in range(len(boundaries) - 1):
            lo, hi = int(boundaries[idx]), int(boundaries[idx + 1])
            founder = int(ep_sorted[lo])
            members = ep_order[lo:hi]
            limit = int(quota)
            if overrides:
                limit = int(overrides.get((block, founder), limit))
            if collect and len(members) > 1:
                low, high = max(0, limit - _CENSUS_RANKS), min(len(members), limit + _CENSUS_RANKS)
                if high - low > 1:
                    ties.census(
                        "assembly.beam_cut",
                        f"{census_key}/e{founder}",
                        scores[ranked[members[low:high]]].tolist(),
                        sink=tie_settings.census,
                    )
            if len(members) <= limit:
                kept[members] = True
                continue
            cut = in_order[members[limit - 1]]
            cut_classes.add(int(cut))
            inside |= bool(in_order[members[limit]] == cut)
            kept[members[:limit]] = True
    boundary = _cut_boundaries(scores[ranked], in_order, cut_classes, q)
    count_vector_classes(counter, "assembly.beam_cut", wide, boundary, inside)
    return ranked[kept]


def path_linkage(transitions: Transitions, max_gap: int | None = None):
    """A function path -> the path's mirror-symmetric linker log-probability score (float64 sum of its edge-weighted
    step scores, the beam's ranking value) for this batch's transitions; the join search's data criterion inside
    log-likelihood tie classes. Results are cached per path."""
    lookup = _lookup(transitions)
    gap_limit = max_gap if max_gap is not None else transitions.blocks
    weights = _edge_weights(lookup, gap_limit)
    cache: dict[tuple[int, ...], float] = {}

    def score(path) -> float:
        key = tuple(int(row) for row in path)
        found = cache.get(key)
        if found is None:
            found = cache[key] = float(_step_scores(np.asarray(key, dtype=np.int64), lookup, gap_limit, weights=weights).sum())
        return found

    return score


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _cmp_virtual_mirror_path(base_paths, col_block, is_append, u1, c1, u2, c2, reverse):
    """Compare mirror-symmetric keys ``(min(p, p[::-1]), p)`` of virtual paths ``(u1, c1)`` vs ``(u2, c2)``."""
    b_cols = base_paths.shape[1]
    length = b_cols + 1 if is_append else b_cols
    half = length // 2
    rev1 = False
    for t in range(half):
        a = c1 if t == col_block else base_paths[u1, t]
        t_r = length - 1 - t
        b = c1 if t_r == col_block else base_paths[u1, t_r]
        if a != b:
            rev1 = b < a
            break
    rev2 = False
    for t in range(half):
        a = c2 if t == col_block else base_paths[u2, t]
        t_r = length - 1 - t
        b = c2 if t_r == col_block else base_paths[u2, t_r]
        if a != b:
            rev2 = b < a
            break
    res = 0
    for t in range(length):
        t1 = (length - 1 - t) if rev1 else t
        t2 = (length - 1 - t) if rev2 else t
        v1 = c1 if t1 == col_block else base_paths[u1, t1]
        v2 = c2 if t2 == col_block else base_paths[u2, t2]
        if v1 != v2:
            res = -1 if v1 < v2 else 1
            break
    if res == 0:
        for t in range(length):
            v1 = c1 if t == col_block else base_paths[u1, t]
            v2 = c2 if t == col_block else base_paths[u2, t]
            if v1 != v2:
                res = -1 if v1 < v2 else 1
                break
    return -res if reverse else res


@kernel(overloads="i64[2], i64, b, i64[1], i64, b", cache=True, nogil=True)
def _sort_open_mirror(base_paths, col_block, is_append, open_idx, choices, reverse):
    """Stable bottom-up mergesort of candidate indices by mirror-symmetric virtual path key."""
    n = len(open_idx)
    if n <= 1:
        return
    if n <= 24:
        for i in range(1, n):
            key = open_idx[i]
            uk = key // choices
            ck = key % choices
            j = i - 1
            while j >= 0:
                cur = open_idx[j]
                if _cmp_virtual_mirror_path(
                    base_paths, col_block, is_append, cur // choices, cur % choices, uk, ck, reverse
                ) > 0:
                    open_idx[j + 1] = cur
                    j -= 1
                else:
                    break
            open_idx[j + 1] = key
        return
    buf = np.empty(n, np.int64)
    src = open_idx
    dst = buf
    width = 1
    while width < n:
        for lo in range(0, n, 2 * width):
            mid = lo + width
            if mid > n:
                mid = n
            hi = lo + 2 * width
            if hi > n:
                hi = n
            i = lo
            j = mid
            k = lo
            while i < mid and j < hi:
                ai = src[i]
                bj = src[j]
                if _cmp_virtual_mirror_path(
                    base_paths, col_block, is_append, ai // choices, ai % choices, bj // choices, bj % choices, reverse
                ) <= 0:
                    dst[k] = ai
                    i += 1
                else:
                    dst[k] = bj
                    j += 1
                k += 1
            while i < mid:
                dst[k] = src[i]
                i += 1
                k += 1
            while j < hi:
                dst[k] = src[j]
                j += 1
                k += 1
        src, dst = dst, src
        width *= 2
    if src is not open_idx:
        for i in range(n):
            open_idx[i] = src[i]


@kernel(overloads="i64[2], f64[2], i64", cache=True, nogil=True)
def _dedup_scaffolds_except_col(scaffold_paths, totals_2d, skip_col):
    """Deduplicate ``scaffold_paths`` on all columns except ``skip_col``, taking columnwise max score."""
    n, b = scaffold_paths.shape
    choices = totals_2d.shape[1]
    if n <= 1:
        return scaffold_paths.copy(), totals_2d.copy()
    order = np.arange(n, dtype=np.int64)
    buf = np.empty(n, dtype=np.int64)
    src = order
    dst = buf
    width = 1
    while width < n:
        for lo in range(0, n, 2 * width):
            mid = lo + width
            if mid > n:
                mid = n
            hi = lo + 2 * width
            if hi > n:
                hi = n
            i = lo
            j = mid
            k = lo
            while i < mid and j < hi:
                ri = src[i]
                rj = src[j]
                cmp = 0
                for col in range(b):
                    if col == skip_col:
                        continue
                    vi = scaffold_paths[ri, col]
                    vj = scaffold_paths[rj, col]
                    if vi != vj:
                        cmp = -1 if vi < vj else 1
                        break
                if cmp <= 0:
                    dst[k] = ri
                    i += 1
                else:
                    dst[k] = rj
                    j += 1
                k += 1
            while i < mid:
                dst[k] = src[i]
                i += 1
                k += 1
            while j < hi:
                dst[k] = src[j]
                j += 1
                k += 1
        src, dst = dst, src
        width *= 2
    if src is not order:
        for i in range(n):
            order[i] = src[i]
    # Count unique rows and collapse duplicates columnwise (max score per column).
    group_id = np.empty(n, dtype=np.int64)
    group_id[0] = 0
    n_uniq = 1
    for i in range(1, n):
        r_prev = order[i - 1]
        r_cur = order[i]
        same = True
        for col in range(b):
            if col != skip_col and scaffold_paths[r_prev, col] != scaffold_paths[r_cur, col]:
                same = False
                break
        if not same:
            n_uniq += 1
        group_id[i] = n_uniq - 1
    if n_uniq == n:
        return scaffold_paths, totals_2d
    out_paths = np.empty((n_uniq, b), dtype=np.int64)
    out_totals = np.empty((n_uniq, choices), dtype=np.float64)
    i = 0
    while i < n:
        g = group_id[i]
        r0 = order[i]
        for col in range(b):
            out_paths[g, col] = scaffold_paths[r0, col]
        for c in range(choices):
            out_totals[g, c] = totals_2d[r0, c]
        i += 1
        while i < n and group_id[i] == g:
            r = order[i]
            for c in range(choices):
                v = totals_2d[r, c]
                if v > out_totals[g, c]:
                    out_totals[g, c] = v
            i += 1
    return out_paths, out_totals


@kernel(overloads="i64[2], f64[2], i64, b, i64[1], b, f64*2, b", cache=True, nogil=True)
def _endpoint_order_2d_kernel(
    base_paths, scores_2d, col_block, is_append, limits, reverse, q, guard, with_guard
):
    """Exact zero-materialization endpoint selection + boundary-guard extraction on 2D ``(n_rows, choices)`` scores."""
    n_rows, choices = scores_2d.shape
    m = n_rows * choices
    b_cols = base_paths.shape[1]
    out_cols = b_cols + 1 if is_append else b_cols
    max_kept = 0
    rem_cols = 0
    for c in range(choices):
        lim = limits[c]
        if lim > 0:
            max_kept += lim if lim < n_rows else n_rows
            rem_cols += 1
    if m == 0 or max_kept == 0:
        return (
            np.empty((0, out_cols), dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            False,
        )
    flat_scores = scores_2d.ravel()
    neg = np.empty(m, dtype=np.float64)
    for i in range(m):
        neg[i] = -flat_scores[i]
    order = np.argsort(neg, kind="mergesort")

    # Build leader-anchored classes matching core.ties._class_membership exactly.
    cls_start = np.empty(m + 1, dtype=np.int64)
    cls_high = np.empty(m, dtype=np.float64)
    n_cls = 0
    start_value = 0.0
    for pos in range(m):
        idx = order[pos]
        val = neg[idx]
        if pos == 0 or (val != start_value and not (val - start_value <= q)):
            cls_start[n_cls] = pos
            cls_high[n_cls] = flat_scores[idx]
            n_cls += 1
            start_value = val
    cls_start[n_cls] = m

    col_kept = np.zeros(choices, dtype=np.int64)
    kept_u = np.empty(max_kept, dtype=np.int64)
    kept_c = np.empty(max_kept, dtype=np.int64)
    kept_scores = np.empty(max_kept, dtype=np.float64)
    n_kept = 0
    cut_flag = np.zeros(n_cls, dtype=np.bool_)
    inside = False
    open_buf = np.empty(m, dtype=np.int64)

    for cls in range(n_cls):
        if rem_cols == 0:
            break
        lo = cls_start[cls]
        hi = cls_start[cls + 1]
        if hi - lo == 1:
            idx = order[lo]
            u = idx // choices
            c = idx % choices
            lim = limits[c]
            if col_kept[c] < lim:
                kept_u[n_kept] = u
                kept_c[n_kept] = c
                kept_scores[n_kept] = flat_scores[idx]
                n_kept += 1
                col_kept[c] += 1
                if col_kept[c] == lim:
                    rem_cols -= 1
                    if n_rows > lim:
                        cut_flag[cls] = True
            continue
        k_open = 0
        for pos in range(lo, hi):
            idx = order[pos]
            c = idx % choices
            if col_kept[c] < limits[c]:
                open_buf[k_open] = idx
                k_open += 1
        if k_open == 0:
            continue
        if k_open > 1:
            _sort_open_mirror(base_paths, col_block, is_append, open_buf[:k_open], choices, reverse)
        for t in range(k_open):
            idx = open_buf[t]
            u = idx // choices
            c = idx % choices
            lim = limits[c]
            if col_kept[c] < lim:
                kept_u[n_kept] = u
                kept_c[n_kept] = c
                kept_scores[n_kept] = flat_scores[idx]
                n_kept += 1
                col_kept[c] += 1
                if col_kept[c] == lim:
                    rem_cols -= 1
                    if n_rows > lim:
                        cut_flag[cls] = True
            else:
                inside = True

    # Materialize ONLY kept paths.
    kept_paths = np.empty((n_kept, out_cols), dtype=np.int64)
    if is_append:
        for i in range(n_kept):
            u = kept_u[i]
            for col in range(b_cols):
                kept_paths[i, col] = base_paths[u, col]
            kept_paths[i, col_block] = kept_c[i]
    else:
        for i in range(n_kept):
            u = kept_u[i]
            for col in range(b_cols):
                kept_paths[i, col] = base_paths[u, col]
            kept_paths[i, col_block] = kept_c[i]

    # Exact _cut_boundaries events in ascending edge index order.
    if not with_guard:
        return kept_paths, kept_scores[:n_kept], np.empty(0, dtype=np.float64), inside
    edge_flag = np.zeros(max(0, n_cls - 1), dtype=np.bool_)
    edge_gap = np.empty(max(0, n_cls - 1), dtype=np.float64)
    n_events = 0
    for cls in range(n_cls):
        if not cut_flag[cls]:
            continue
        if cls > 0 and not edge_flag[cls - 1]:
            gap = cls_high[cls - 1] - cls_high[cls]
            if math.isfinite(gap) and abs(gap - q) <= guard:
                edge_flag[cls - 1] = True
                edge_gap[cls - 1] = gap
                n_events += 1
        if cls + 1 < n_cls and not edge_flag[cls]:
            gap = cls_high[cls] - cls_high[cls + 1]
            if math.isfinite(gap) and abs(gap - q) <= guard:
                edge_flag[cls] = True
                edge_gap[cls] = gap
                n_events += 1
    events = np.empty(n_events, dtype=np.float64)
    ptr = 0
    for e in range(n_cls - 1):
        if edge_flag[e]:
            events[ptr] = edge_gap[e]
            ptr += 1
    return kept_paths, kept_scores[:n_kept], events, inside


@kernel(overloads="i64[2]", cache=True, nogil=True)
def _dedup_paths_array(paths):
    """Deduplicate rows of ``int64[n, B]`` in O(n B log n) without Python tuples or void views."""
    n, b = paths.shape
    if n <= 1:
        return paths.copy()
    order = np.arange(n, dtype=np.int64)
    buf = np.empty(n, dtype=np.int64)
    src = order
    dst = buf
    width = 1
    while width < n:
        for lo in range(0, n, 2 * width):
            mid = lo + width
            if mid > n:
                mid = n
            hi = lo + 2 * width
            if hi > n:
                hi = n
            i = lo
            j = mid
            k = lo
            while i < mid and j < hi:
                ri = src[i]
                rj = src[j]
                cmp = 0
                for col in range(b):
                    vi = paths[ri, col]
                    vj = paths[rj, col]
                    if vi != vj:
                        cmp = -1 if vi < vj else 1
                        break
                if cmp <= 0:
                    dst[k] = ri
                    i += 1
                else:
                    dst[k] = rj
                    j += 1
                k += 1
            while i < mid:
                dst[k] = src[i]
                i += 1
                k += 1
            while j < hi:
                dst[k] = src[j]
                j += 1
                k += 1
        src, dst = dst, src
        width *= 2
    if src is not order:
        for i in range(n):
            order[i] = src[i]
    keep = np.empty(n, dtype=np.int64)
    keep[0] = order[0]
    n_u = 1
    for i in range(1, n):
        rp = order[i - 1]
        rc = order[i]
        same = True
        for col in range(b):
            if paths[rp, col] != paths[rc, col]:
                same = False
                break
        if not same:
            keep[n_u] = rc
            n_u += 1
    out = np.empty((n_u, b), dtype=np.int64)
    for i in range(n_u):
        r = keep[i]
        for col in range(b):
            out[i, col] = paths[r, col]
    return out


@kernel(overloads="i64[2], f64[1], b, f64", cache=True, nogil=True)
def _rank_unique_paths_kernel(paths, scores, reverse, q):
    """Order unique paths by leader-anchored score classes and mirror-symmetric path keys."""
    n = len(scores)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    neg = np.empty(n, dtype=np.float64)
    for i in range(n):
        neg[i] = -scores[i]
    order = np.argsort(neg, kind="mergesort")
    start_value = 0.0
    cls_lo = 0
    for pos in range(n):
        val = neg[order[pos]]
        if pos == 0:
            start_value = val
            cls_lo = 0
        elif val != start_value and not (val - start_value <= q):
            if pos - cls_lo > 1:
                _sort_open_mirror(paths, np.int64(-1), np.bool_(False), order[cls_lo:pos], np.int64(1), reverse)
            start_value = val
            cls_lo = pos
    if n - cls_lo > 1:
        _sort_open_mirror(paths, np.int64(-1), np.bool_(False), order[cls_lo:n], np.int64(1), reverse)
    return order


def _single_direction_beam_arrays(
    transitions: Transitions,
    lookup: list[list[np.ndarray | None]],
    weights: list[list[float]],
    gap_limit: int,
    quota: int,
    overrides: Mapping[tuple[int, int], int] | None,
    counter: ties.TieCounter | None,
    key: str | None,
    tie_settings: ties.TieSettings,
) -> np.ndarray:
    """One directional pass-1 + pass-2 endpoint beam returning archived ``int64[M, B]`` rows."""
    num_blocks = transitions.blocks
    first_founders = int(transitions.founders[0])
    collect = key is not None and ties.census_enabled(sink=tie_settings.census)
    guard_motion = motion("beam")
    with_guard = guard_motion is not None
    guard = ties.BOUNDARY_GUARD * guard_motion if with_guard else 0.0

    beam_paths = np.arange(first_founders, dtype=np.int64)[:, None]
    beam_scores = np.zeros(first_founders, dtype=np.float64)
    for current in range(1, num_blocks):
        choices = int(transitions.founders[current])
        earliest = max(0, current - gap_limit)
        transition_to_current = np.zeros((len(beam_paths), choices), dtype=np.float64)
        for past in range(earliest, current):
            matrix = lookup[past][current]
            if matrix is not None:
                transition_to_current += weights[past][current] * matrix[beam_paths[:, past], :]
        scores_2d = np.ascontiguousarray(beam_scores[:, None] + transition_to_current, dtype=np.float64)
        if collect:
            scores = scores_2d.ravel()
            paths = np.empty((len(beam_paths) * choices, current + 1), dtype=np.int64)
            paths[:, :current] = np.repeat(beam_paths, choices, axis=0)
            paths[:, current] = np.tile(np.arange(choices, dtype=np.int64), len(beam_paths))
            kept = _endpoint_order(
                paths,
                scores,
                current,
                quota,
                overrides,
                dedup=False,
                counter=counter,
                census_key=f"{key}/p1/b{current}",
                tie_settings=tie_settings,
            )
            beam_paths, beam_scores = paths[kept], scores[kept]
        else:
            if np.isnan(scores_2d).any():
                raise ValueError("tie classes of NaN are undefined")
            finite = scores_2d[np.isfinite(scores_2d)]
            q = quantum("beam", float(np.max(np.abs(finite))) if finite.size else 0.0)
            limits = np.full(choices, int(quota), dtype=np.int64)
            if overrides:
                for c in range(choices):
                    v = overrides.get((current, c))
                    if v is not None:
                        limits[c] = int(v)
            beam_paths, beam_scores, boundary, inside = _endpoint_order_2d_kernel(
                np.ascontiguousarray(beam_paths, dtype=np.int64),
                scores_2d,
                current,
                True,
                limits,
                bool(tie_settings.reverse),
                float(q),
                float(guard),
                bool(with_guard),
            )
            count_vector_classes(counter, "assembly.beam_cut", 0, tuple(boundary.tolist()), bool(inside))

    scaffold_paths = np.ascontiguousarray(beam_paths, dtype=np.int64)
    scaffold_totals = np.ascontiguousarray(
        _step_scores_many(scaffold_paths, lookup, gap_limit, weights=weights).sum(axis=1), dtype=np.float64
    )
    archived_chunks: list[np.ndarray] = [scaffold_paths]
    for refine_block in range(num_blocks - 1, -1, -1):
        choices = int(transitions.founders[refine_block])
        n_scaffolds = len(scaffold_paths)
        original = scaffold_paths[:, refine_block]
        old_inc = np.zeros(n_scaffolds, dtype=np.float64)
        new_inc = np.zeros((n_scaffolds, choices), dtype=np.float64)
        for past in range(max(0, refine_block - gap_limit), refine_block):
            matrix = lookup[past][refine_block]
            if matrix is not None:
                w = weights[past][refine_block]
                rows_p = scaffold_paths[:, past]
                old_inc += w * matrix[rows_p, original]
                new_inc += w * matrix[rows_p, :]
        for nxt in range(refine_block + 1, min(num_blocks, refine_block + gap_limit + 1)):
            matrix = lookup[refine_block][nxt]
            if matrix is not None:
                w = weights[refine_block][nxt]
                cols_n = scaffold_paths[:, nxt]
                old_inc += w * matrix[original, cols_n]
                new_inc += w * matrix[:, cols_n].T
        with np.errstate(invalid="ignore"):
            base_without = scaffold_totals - old_inc
        bad = ~np.isfinite(old_inc) | ~np.isfinite(base_without)
        if np.any(bad):
            bad_idx = np.flatnonzero(bad)
            sub_paths = scaffold_paths[bad_idx]
            rebuilt = np.zeros(len(bad_idx), dtype=np.float64)
            for cur in range(1, num_blocks):
                if cur == refine_block:
                    continue
                for past in range(max(0, cur - gap_limit), cur):
                    if past == refine_block:
                        continue
                    matrix = lookup[past][cur]
                    if matrix is not None:
                        rebuilt += weights[past][cur] * matrix[sub_paths[:, past], sub_paths[:, cur]]
            base_without[bad_idx] = rebuilt
        totals_2d = np.ascontiguousarray(base_without[:, None] + new_inc, dtype=np.float64)
        totals_2d[np.arange(n_scaffolds), original] = scaffold_totals
        if collect:
            paths = np.repeat(scaffold_paths, choices, axis=0)
            paths[:, refine_block] = np.tile(np.arange(choices, dtype=np.int64), n_scaffolds)
            totals = totals_2d.ravel()
            kept = _endpoint_order(
                paths,
                totals,
                refine_block,
                quota,
                overrides,
                dedup=True,
                counter=counter,
                census_key=f"{key}/p2/b{refine_block}",
                tie_settings=tie_settings,
            )
            scaffold_paths = paths[kept]
            scaffold_totals = totals[kept]
        else:
            if np.isnan(totals_2d).any():
                raise ValueError("tie classes of NaN are undefined")
            uniq_paths, uniq_totals = _dedup_scaffolds_except_col(scaffold_paths, totals_2d, refine_block)
            finite = uniq_totals[np.isfinite(uniq_totals)]
            q = quantum("beam", float(np.max(np.abs(finite))) if finite.size else 0.0)
            limits = np.full(choices, int(quota), dtype=np.int64)
            if overrides:
                for c in range(choices):
                    v = overrides.get((refine_block, c))
                    if v is not None:
                        limits[c] = int(v)
            scaffold_paths, scaffold_totals, boundary, inside = _endpoint_order_2d_kernel(
                uniq_paths,
                uniq_totals,
                refine_block,
                False,
                limits,
                bool(tie_settings.reverse),
                float(q),
                float(guard),
                bool(with_guard),
            )
            count_vector_classes(counter, "assembly.beam_cut", 0, tuple(boundary.tolist()), bool(inside))
        archived_chunks.append(scaffold_paths)
    if not archived_chunks:
        return np.empty((0, num_blocks), dtype=np.int64)
    return np.ascontiguousarray(np.vstack(archived_chunks), dtype=np.int64)


def _single_direction_beam(
    transitions: Transitions,
    lookup: list[list[np.ndarray | None]],
    weights: list[list[float]],
    gap_limit: int,
    quota: int,
    overrides: Mapping[tuple[int, int], int] | None,
    counter: ties.TieCounter | None,
    key: str | None,
    tie_settings: ties.TieSettings,
) -> dict[tuple[int, ...], float]:
    """One directional pass-1 (left-to-right) + pass-2 (right-to-left refinement) endpoint beam."""
    rows = _dedup_paths_array(
        _single_direction_beam_arrays(
            transitions, lookup, weights, gap_limit, quota, overrides, counter, key, tie_settings
        )
    )
    if len(rows) == 0:
        return {}
    totals = _step_scores_many(rows, lookup, gap_limit, weights=weights).sum(axis=1)
    return {tuple(r): float(t) for r, t in zip(rows.tolist(), totals.tolist(), strict=True)}


def endpoint_beam(
    transitions: Transitions,
    *,
    quota: int,
    overrides: Mapping[tuple[int, int], int] | None = None,
    max_gap: int | None = None,
    counter: ties.TieCounter | None = None,
    label: str | None = None,
    tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
) -> list[tuple[tuple[int, ...], float]] | CartesianBeamFamily:
    """Bidirectional candidate paths of one batch with their symmetric linkage scores, in tie-class order
    (descending score, mirror-symmetric ``(min(path, path[::-1]), path)`` inside a class).

    quota: paths kept per endpoint founder at every block. overrides: {(block, founder): quota} for endpoints
    whose quota differs (the panel search's pool extension and saturation re-runs). max_gap: the largest gap
    whose transitions enter a step (None: every fitted gap). Each item is (founder of each block, score); the
    score is the float64 sum of the path's symmetric edge-weighted step scores. counter: TieCounter of the batch
    (beam_cut decisions); label: the batch's census label (None: no census). A constant transition layout returns a
    CartesianBeamFamily for constant active transitions; its covering() members
    are the only proposals. Otherwise returns the explicit bounded bidirectional archive (forward | reversed).
    Cut ties are a declared bounded proposal approximation, never a search abort.
    """
    num_blocks = transitions.blocks
    gap_limit = max_gap if max_gap is not None else num_blocks
    lookup = _lookup(transitions)
    weights = _edge_weights(lookup, gap_limit)
    key = None
    if label is not None and ties.census_enabled(sink=tie_settings.census):
        signature = ",".join(f"{b}:{f}={v}" for (b, f), v in sorted((overrides or {}).items()))
        key = f"{label}/q{quota}/{signature}"

    family = _constant_family(transitions, gap_limit, lookup=lookup, weights=weights, tie_settings=tie_settings)
    if family is not None:
        _constant_family_cuts(
            family,
            transitions,
            gap_limit,
            quota,
            overrides,
            counter,
            key,
            lookup=lookup,
            weights=weights,
            tie_settings=tie_settings,
        )
        return family

    fwd_rows = _single_direction_beam_arrays(
        transitions,
        lookup,
        weights,
        gap_limit,
        quota,
        overrides,
        counter,
        None if key is None else f"{key}/fwd",
        tie_settings,
    )
    rev_transitions = _reversed_transitions(transitions)
    rev_lookup = _lookup(rev_transitions)
    rev_weights = _edge_weights(rev_lookup, gap_limit)
    rev_overrides = (
        {(num_blocks - 1 - b, f): v for (b, f), v in overrides.items()}
        if overrides
        else None
    )
    bwd_rev_rows = _single_direction_beam_arrays(
        rev_transitions,
        rev_lookup,
        rev_weights,
        gap_limit,
        quota,
        rev_overrides,
        counter,
        None if key is None else f"{key}/bwd",
        tie_settings,
    )
    combined = np.ascontiguousarray(np.vstack((fwd_rows, bwd_rev_rows[:, ::-1])), dtype=np.int64)
    uniq_paths = _dedup_paths_array(combined)
    if len(uniq_paths) == 0:
        return []
    totals = np.ascontiguousarray(
        _step_scores_many(uniq_paths, lookup, gap_limit, weights=weights).sum(axis=1), dtype=np.float64
    )
    if np.isnan(totals).any():
        raise ValueError("tie classes of NaN are undefined")
    finite = totals[np.isfinite(totals)]
    q = quantum("beam", float(np.max(np.abs(finite))) if finite.size else 0.0)
    ranked = _rank_unique_paths_kernel(uniq_paths, totals, bool(tie_settings.reverse), float(q))
    ordered_paths = uniq_paths[ranked].tolist()
    ordered_scores = totals[ranked].tolist()
    return [(tuple(p), float(s)) for p, s in zip(ordered_paths, ordered_scores, strict=True)]


def max_gap(
    blocks: Sequence[ComponentPanel],
    genetic_map,
    tolerance,
    *,
    reset_rate: float = COPYING_RATE,
) -> int:
    """The beam's (and linker's) maximum transition gap of a batch at levels >= 2 (the span-based horizon).

    A homologue changes ancestry ``reset_rate`` times per Morgan (default ``COPYING_RATE``, science.shared.copying),
    so a mean component holds ``reset_rate`` x its mean span in Morgans expected resets (the map's interval distance
    when available, else span bp x fallback rate). Transitions may skip components while the expected resets inside
    the skipped components stay within ``tolerance``: max(1, 1 + floor(tolerance / expected resets per component));
    all blocks when the expectation is zero, 1 when no component spans two sites. The rule reads the mean span of the
    batch's components and not the physical gaps between them. It limits proposals; accepted joins are scored by the
    join objective.
    """
    if isinstance(reset_rate, (bool, np.bool_)) or not (
        math.isfinite(float(reset_rate)) and float(reset_rate) > 0.0
    ):
        raise ValueError(f"reset_rate must be finite and positive, got {reset_rate!r}")
    spans = [block.positions[-1] - block.positions[0] for block in blocks if len(block.positions) > 1]
    if not spans:
        return GapHorizon(1, 1.0)
    rate = float(reset_rate)
    if genetic_map.has_map:
        morgans = [
            float(genetic_map.interval_morgans(block.positions[0], block.positions[-1]))
            for block in blocks
            if len(block.positions) > 1
        ]
        expected_changes = np.mean(morgans) * rate
    else:
        expected_changes = np.mean(spans) * genetic_map.fallback_rate_per_bp * rate
    if expected_changes <= 0.0:
        return GapHorizon(len(blocks), math.inf)
    ratio = float(tolerance) / float(expected_changes)
    if not math.isfinite(ratio):
        return GapHorizon(len(blocks), math.inf)
    horizon = max(1.0, ratio)
    return GapHorizon(max(1, int(math.ceil(horizon))), horizon)


__all__ = ["CartesianBeamFamily", "GapHorizon", "path_linkage", "endpoint_beam", "max_gap"]
