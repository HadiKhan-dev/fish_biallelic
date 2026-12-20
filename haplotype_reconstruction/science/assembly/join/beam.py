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
    num_blocks = transitions.blocks
    first_founders = int(transitions.founders[0])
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
        scores = (beam_scores[:, None] + transition_to_current).ravel()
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
            census_key=None if key is None else f"{key}/p1/b{current}",
            tie_settings=tie_settings,
        )
        beam_paths, beam_scores = paths[kept], scores[kept]

    scaffold_paths = beam_paths
    scaffold_totals = _step_scores_many(beam_paths, lookup, gap_limit, weights=weights).sum(axis=1)
    archive: dict[tuple[int, ...], float] = {}
    for path, total in zip(map(tuple, scaffold_paths.tolist()), scaffold_totals.tolist(), strict=False):
        archive.setdefault(path, float(total))
    for refine_block in range(num_blocks - 1, -1, -1):
        choices = int(transitions.founders[refine_block])
        n_scaffolds = len(scaffold_paths)
        original = scaffold_paths[:, refine_block]
        # Only edges incident to refine_block (at most 2 * gap_limit edges) change when refine_block changes.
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
        # Guard (-inf) - (-inf) -> NaN by recomputing non-incident edge sums directly on affected scaffolds.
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
        totals_2d = base_without[:, None] + new_inc
        totals_2d[np.arange(n_scaffolds), original] = scaffold_totals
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
            census_key=None if key is None else f"{key}/p2/b{refine_block}",
            tie_settings=tie_settings,
        )
        scaffold_paths = paths[kept]
        scaffold_totals = totals[kept]
        for path, total in zip(map(tuple, scaffold_paths.tolist()), scaffold_totals.tolist(), strict=False):
            archive[path] = float(total)
    return archive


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

    archive_fwd = _single_direction_beam(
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
    archive_bwd_rev = _single_direction_beam(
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
    all_paths = list(set(archive_fwd) | {path[::-1] for path in archive_bwd_rev})
    path_arr = np.asarray(all_paths, dtype=np.int64).reshape(len(all_paths), num_blocks)
    totals = _step_scores_many(path_arr, lookup, gap_limit, weights=weights).sum(axis=1)
    archive = {path: float(total) for path, total in zip(all_paths, totals.tolist(), strict=True)}
    return _ordered_archive(archive, num_blocks, tie_settings=tie_settings)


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
