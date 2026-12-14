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
from ..orders import path_class_order, path_codes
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


def _edge_weights(lookup, gap_limit: int) -> list[list[float]]:
    """Mirror-symmetric edge weights w(u, v) = 0.5 * (1 / deg_in(v) + 1 / deg_out(u)) for active edges u < v."""
    n = len(lookup)
    deg_in = [0] * n
    deg_out = [0] * n
    for u in range(n):
        for v in range(u + 1, min(n, u + gap_limit + 1)):
            if lookup[u][v] is not None:
                deg_out[u] += 1
                deg_in[v] += 1
    weights = [[0.0] * n for _ in range(n)]
    for u in range(n):
        for v in range(u + 1, min(n, u + gap_limit + 1)):
            if lookup[u][v] is not None:
                weights[u][v] = 0.5 * (1.0 / deg_in[v] + 1.0 / deg_out[u])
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
    ranked, _, _, _ = _ranked(paths, scores, tie_settings=tie_settings)
    # The archive's keys are tuples of Python ints already (scores: Python floats of the same float64 values).
    return list(zip([keys[i] for i in ranked.tolist()], scores[ranked].tolist(), strict=False))


def _constant_family(
    transitions: Transitions, gap_limit: int, *, tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS
) -> CartesianBeamFamily | None:
    """Recognize the complete family when every active transition matrix is constant.

    Recognition is O(B G K^2) for B blocks, G active gaps and at most K rows per block;
    the returned family occupies O(B) storage. Nonconstant matrices are left to the explicit
    beam, even if their path totals happen to tie. Every retained path has the same step
    scores, so neither endpoint cuts nor backward refinement can remove any member.
    """
    founders = tuple(int(count) for count in transitions.founders)
    lookup = _lookup(transitions)
    weights = _edge_weights(lookup, gap_limit)
    steps = np.zeros(len(founders), dtype=np.float64)
    for current in range(1, len(founders)):
        total = 0.0
        for past in range(max(0, current - gap_limit), current):
            matrix = lookup[past][current]
            if matrix is not None:
                value = float(matrix[0, 0])
                if not np.all(matrix == value):
                    return None
                total += weights[past][current] * value
        steps[current] = total
    return CartesianBeamFamily(founders, float(steps.sum()), tie_settings.reverse)


def _constant_family_cuts(
    family,
    transitions,
    gap_limit,
    quota,
    overrides,
    counter,
    key,
    *,
    tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
):
    """Record the same endpoint-cut diagnostics without enumerating constant-score members."""
    sizes = family.founders
    lookup = _lookup(transitions)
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


def _affected_steps(paths, step_scores, changed_block, choices, lookup, gap_limit: int, weights=None):
    """float64[P, choices, n] per-step scores of every path with every founder choice at ``changed_block``.

    Only step ``changed_block`` (transitions into it) and steps changed_block + 1 .. changed_block + gap_limit
    (transitions out of it) change; each follows the scalar recursion (float64 sums in past-block order),
    so the values equal :func:`_step_scores` bit for bit.
    """
    n_paths, num_blocks = paths.shape
    if weights is None:
        weights = _edge_weights(lookup, gap_limit)
    steps = np.repeat(step_scores[:, None, :], choices, axis=1)
    first = max(1, changed_block)  # step 0 is always 0
    last = min(changed_block + gap_limit, num_blocks - 1)
    for current in range(first, last + 1):
        earliest = max(0, current - gap_limit)
        step_total = np.zeros((n_paths, choices), dtype=np.float64)
        for past in range(earliest, current):
            matrix = lookup[past][current]
            if matrix is not None:
                w = weights[past][current]
                if current == changed_block:
                    step_total += w * matrix[paths[:, past], :]
                elif past == changed_block:
                    step_total += w * matrix[:, paths[:, current]].T
                else:
                    step_total += w * matrix[paths[:, past], paths[:, current]][:, None]
        steps[:, :, current] = step_total
    return steps


def _ranked(paths, scores, *, tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS):
    """Tie-class order of the candidates, identical paths kept once (their best-scoring copy, the first index among
    equal scores). Tie classes break by mirror-symmetric ``(min(path, path[::-1]), path)`` (reversed when
    ``tie_settings.reverse=True``). Returns (kept indices in decision order, their classes in that order, wide
    classes, the quantum)."""
    scores = np.asarray(scores, dtype=np.float64)
    count = len(paths)
    if count > 1:
        codes = path_codes(paths)
        if codes is not None:
            # One mixed-radix code per path gives the same stable order as sorting by columns.
            grouped = np.lexsort((-scores, codes))
            ordered = codes[grouped]
            first = np.ones(count, dtype=bool)
            first[1:] = ordered[1:] != ordered[:-1]
        else:
            grouped = np.lexsort((-scores,) + tuple(paths[:, column] for column in range(paths.shape[1] - 1, -1, -1)))
            ordered = paths[grouped]
            first = np.ones(count, dtype=bool)
            first[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
        representatives = grouped[first]
    else:
        representatives = np.arange(count, dtype=np.int64)
    values = scores[representatives]
    finite = values[np.isfinite(values)]
    q = quantum("beam", float(np.max(np.abs(finite))) if finite.size else 0.0)
    sym_keys = _mirror_path_keys(paths[representatives])
    order, classes, wide, _ = path_class_order(
        values, sym_keys, q, descending=True, reverse=tie_settings.reverse
    )
    return representatives[order], classes[order], wide, q


def _cut_boundaries(values, classes, cut_classes, q):
    """Boundary-guard events of a beam cut: the gaps entering and leaving each class an endpoint quota cuts
    (values and classes in decision order, classes non-decreasing) that lie within BOUNDARY_GUARD noise
    motions of q. Only these gaps decide which paths a quota keeps; gaps elsewhere in the candidate list are
    not exposures of the cut."""
    guard_motion = motion("beam")
    if guard_motion is None or not cut_classes:
        return ()
    starts = np.flatnonzero(np.r_[True, classes[1:] != classes[:-1]])
    finite = np.where(np.isfinite(values), values, 0.0)
    high = np.maximum.reduceat(finite, starts)
    low = np.minimum.reduceat(finite, starts)
    guard = ties.BOUNDARY_GUARD * guard_motion
    events = set()
    for c in sorted(cut_classes):
        for gap in ((low[c - 1] - high[c]) if c > 0 else None, (low[c] - high[c + 1]) if c + 1 < len(starts) else None):
            if gap is not None and abs(gap - q) <= guard:
                events.add((int(c), float(gap)))
    return tuple(gap for _, gap in sorted(events))


def _endpoint_order(
    paths,
    scores,
    block,
    quota,
    overrides,
    *,
    counter=None,
    census_key=None,
    tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
):
    """Indices of the candidates kept at ``block``, in selection (decision) order.

    Order: descending score classes, canonical content inside each class. Identical
    paths occur once. Keep at most the endpoint quota, splitting the cut class in
    that content order. Prepared local row indices are canonical content ranks.
    """
    ranked, in_order, wide, q = _ranked(paths, scores, tie_settings=tie_settings)
    endpoint = paths[ranked, block]
    kept = np.zeros(len(ranked), dtype=bool)
    collect = census_key is not None and ties.census_enabled(sink=tie_settings.census)
    scores = np.asarray(scores, dtype=np.float64)
    inside = False
    cut_classes = set()
    for founder in np.unique(endpoint).tolist():
        members = np.flatnonzero(endpoint == founder)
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
        inside |= in_order[members[limit]] == cut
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
            counter=counter,
            census_key=None if key is None else f"{key}/p1/b{current}",
            tie_settings=tie_settings,
        )
        beam_paths, beam_scores = paths[kept], scores[kept]

    scaffold_paths = beam_paths
    scaffold_steps = _step_scores_many(beam_paths, lookup, gap_limit, weights=weights)
    scaffold_totals = np.array([np.sum(steps) for steps in scaffold_steps])
    archive: dict[tuple[int, ...], float] = {}
    for path, total in zip(map(tuple, scaffold_paths.tolist()), scaffold_totals, strict=False):
        archive.setdefault(path, float(total))
    for refine_block in range(num_blocks - 1, -1, -1):
        choices = int(transitions.founders[refine_block])
        n_scaffolds = len(scaffold_paths)
        steps = _affected_steps(scaffold_paths, scaffold_steps, refine_block, choices, lookup, gap_limit, weights=weights)
        totals = steps.reshape(-1, num_blocks).sum(axis=1).reshape(n_scaffolds, choices)
        original = scaffold_paths[:, refine_block]
        rows = np.arange(n_scaffolds)
        steps[rows, original] = scaffold_steps
        totals[rows, original] = scaffold_totals
        paths = np.repeat(scaffold_paths, choices, axis=0)
        paths[:, refine_block] = np.tile(np.arange(choices, dtype=np.int64), n_scaffolds)
        totals = totals.ravel()
        kept = _endpoint_order(
            paths,
            totals,
            refine_block,
            quota,
            overrides,
            counter=counter,
            census_key=None if key is None else f"{key}/p2/b{refine_block}",
            tie_settings=tie_settings,
        )
        scaffold_paths = paths[kept]
        scaffold_steps = steps.reshape(-1, num_blocks)[kept]
        scaffold_totals = totals[kept]
        new_paths = list(map(tuple, scaffold_paths.tolist()))
        for path, total in zip(new_paths, scaffold_totals, strict=False):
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

    family = _constant_family(transitions, gap_limit, tie_settings=tie_settings)
    if family is not None:
        _constant_family_cuts(family, transitions, gap_limit, quota, overrides, counter, key, tie_settings=tie_settings)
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
        return 1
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
    if expected_changes <= 0:
        return len(blocks)
    return max(1, 1 + int(math.floor(tolerance / expected_changes)))


__all__ = ["CartesianBeamFamily", "path_linkage", "endpoint_beam", "max_gap"]
