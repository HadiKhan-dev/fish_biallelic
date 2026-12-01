"""The endpoint beam: candidate chromosome paths through a batch's blocks from linker transitions,
and the maximum transition gap used by both beam and linker.

A path picks one founder per block. Its score is the sum over blocks k >= 1 of the mean of the log transitions into
block k from the earlier blocks within the maximum gap (a missing gap contributes nothing). Pass 1 builds paths left
to right and keeps, at every block, at most a quota of the best paths per endpoint founder. Pass 2 refines
backwards: at each block k (n - 1 down to 0) every kept path tries every founder at k with the rest fixed (only the
affected steps are rescored), and the pooled candidates are selected with the same endpoint quota. Every path
selected at any refinement step is kept in an archive, so full paths through interior states survive.
Cut tie classes are split in canonical content order; every endpoint stays within its quota.
Constant transition families use first-covering representatives without Cartesian enumeration.

Arithmetic and ties: the log transitions are float64 (linker.em), scores accumulate in
float64 in past-block order and divide by the transition count in float64. Candidates are ranked by anchored
tie classes of their scores
(core.ties rules; quantum ``ties.quantum("beam", scale of the cut)``), the lexicographic path deciding inside
a class; identical paths are kept once (their best score); an endpoint's quota keeps at most q paths,
including when it cuts a tie class. The archive is returned in the same tie-class order
(descending score, content inside a class), so the panel search's pool order is a content order up to genuine
score differences.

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
    steps = np.zeros(len(founders), dtype=np.float64)
    for current in range(1, len(founders)):
        total = 0.0
        count = 0
        for past in range(max(0, current - gap_limit), current):
            matrix = transitions.matrix(past, current)
            if matrix is not None:
                value = float(matrix[0, 0])
                if not np.all(matrix == value):
                    return None
                total += value
                count += 1
        if count:
            steps[current] = total / count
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
    steps = _step_scores(np.zeros(len(sizes), dtype=np.int64), lookup, gap_limit)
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


def _step_scores(path, lookup, gap_limit: int) -> np.ndarray:
    """float64[n] per-step scores of one path (step 0 is 0): the mean of the transitions into each block (float64
    sums in past-block order)."""
    num_blocks = len(path)
    step_scores = np.zeros(num_blocks, dtype=np.float64)
    for current in range(1, num_blocks):
        earliest = max(0, current - gap_limit)
        step_total = 0.0
        count = 0
        for past in range(earliest, current):
            matrix = lookup[past][current]
            if matrix is not None:
                step_total += float(matrix[path[past], path[current]])
                count += 1
        if count > 0:
            step_scores[current] = step_total / count
    return step_scores


def _step_scores_many(paths, lookup, gap_limit: int) -> np.ndarray:
    """float64[P, n] per-step scores of every path (rows of ``paths``): :func:`_step_scores` vectorised over the
    paths, each element the same float64 sum in past-block order divided by the same count (bit for bit)."""
    n_paths, num_blocks = paths.shape
    steps = np.zeros((n_paths, num_blocks), dtype=np.float64)
    for current in range(1, num_blocks):
        earliest = max(0, current - gap_limit)
        step_total = np.zeros(n_paths, dtype=np.float64)
        count = 0
        for past in range(earliest, current):
            matrix = lookup[past][current]
            if matrix is not None:
                step_total += matrix[paths[:, past], paths[:, current]]
                count += 1
        if count > 0:
            steps[:, current] = step_total / count
    return steps


def _affected_steps(paths, step_scores, changed_block, choices, lookup, gap_limit: int):
    """float64[P, choices, n] per-step scores of every path with every founder choice at ``changed_block``.

    Only step ``changed_block`` (transitions into it) and steps changed_block + 1 .. changed_block + gap_limit
    (transitions out of it) change; each follows the scalar recursion (float64 sums in past-block order, divided
    by the transition count), so the values equal :func:`_step_scores` bit for bit.
    """
    n_paths, num_blocks = paths.shape
    steps = np.repeat(step_scores[:, None, :], choices, axis=1)
    first = max(1, changed_block)  # step 0 is always 0
    last = min(changed_block + gap_limit, num_blocks - 1)
    for current in range(first, last + 1):
        earliest = max(0, current - gap_limit)
        step_total = np.zeros((n_paths, choices), dtype=np.float64)
        count = 0
        for past in range(earliest, current):
            matrix = lookup[past][current]
            if matrix is not None:
                if current == changed_block:
                    step_total += matrix[paths[:, past], :]
                elif past == changed_block:
                    step_total += matrix[:, paths[:, current]].T
                else:
                    step_total += matrix[paths[:, past], paths[:, current]][:, None]
                count += 1
        if count > 0:
            steps[:, :, current] = step_total / count
        else:
            steps[:, :, current] = 0.0
    return steps


def _ranked(paths, scores, *, tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS):
    """Tie-class order of the candidates, identical paths kept once (their best-scoring copy, the first index among
    equal scores). Returns (kept indices in decision order, their classes in that order, wide classes, boundary
    gaps, the quantum)."""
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
    order, classes, wide, _ = path_class_order(
        values, paths[representatives], q, descending=True, reverse=tie_settings.reverse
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
    """A function path -> the path's linker log-probability score (float64 sum of its step scores, the beam's
    ranking value) for this batch's transitions; the join search's data criterion inside log-likelihood tie classes
    Results are cached per path."""
    lookup = _lookup(transitions)
    gap_limit = max_gap if max_gap is not None else transitions.blocks
    cache: dict[tuple[int, ...], float] = {}

    def score(path) -> float:
        key = tuple(int(row) for row in path)
        found = cache.get(key)
        if found is None:
            found = cache[key] = float(_step_scores(np.asarray(key, dtype=np.int64), lookup, gap_limit).sum())
        return found

    return score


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
    """Candidate paths of one batch with their scores, in tie-class order (descending score, the lexicographic path
    inside a class).

    quota: paths kept per endpoint founder at every block. overrides: {(block, founder): quota} for endpoints
    whose quota differs (the panel search's pool extension and saturation re-runs). max_gap: the largest gap
    whose transitions enter a step (None: every fitted gap). Each item is (founder of each block, score); the
    score is the float64 sum of the path's step scores. counter: TieCounter of the batch (beam_cut decisions);
    label: the batch's census label (None: no census). A constant transition layout returns a
    CartesianBeamFamily for constant active transitions; its covering() members
    are the only proposals. Otherwise returns the explicit bounded archive.
    Cut ties are a declared bounded proposal approximation, never a search abort.
    """
    num_blocks = transitions.blocks
    gap_limit = max_gap if max_gap is not None else num_blocks
    lookup = _lookup(transitions)
    key = None
    if label is not None and ties.census_enabled(sink=tie_settings.census):
        signature = ",".join(f"{b}:{f}={v}" for (b, f), v in sorted((overrides or {}).items()))
        key = f"{label}/q{quota}/{signature}"

    family = _constant_family(transitions, gap_limit, tie_settings=tie_settings)
    if family is not None:
        _constant_family_cuts(family, transitions, gap_limit, quota, overrides, counter, key, tie_settings=tie_settings)
        return family

    # Pass 1 (forward): mean of the transitions into each new block.
    first_founders = int(transitions.founders[0])
    beam_paths = np.arange(first_founders, dtype=np.int64)[:, None]
    beam_scores = np.zeros(first_founders, dtype=np.float64)
    for current in range(1, num_blocks):
        choices = int(transitions.founders[current])
        earliest = max(0, current - gap_limit)
        transition_to_current = np.zeros((len(beam_paths), choices), dtype=np.float64)
        count = 0
        for past in range(earliest, current):
            matrix = lookup[past][current]
            if matrix is not None:
                transition_to_current += matrix[beam_paths[:, past], :]
                count += 1
        mean_transition = transition_to_current / count if count > 0 else transition_to_current
        scores = (beam_scores[:, None] + mean_transition).ravel()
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

    # Pass 2 (backward refinement of the forward paths as scaffolds, with cached step scores).
    scaffold_paths = beam_paths
    scaffold_steps = _step_scores_many(beam_paths, lookup, gap_limit)
    scaffold_totals = np.array([np.sum(steps) for steps in scaffold_steps])
    archive: dict[tuple[int, ...], float] = {}
    for path, total in zip(map(tuple, scaffold_paths.tolist()), scaffold_totals, strict=False):
        archive.setdefault(path, total)
    for refine_block in range(num_blocks - 1, -1, -1):
        choices = int(transitions.founders[refine_block])
        n_scaffolds = len(scaffold_paths)
        steps = _affected_steps(scaffold_paths, scaffold_steps, refine_block, choices, lookup, gap_limit)
        totals = steps.reshape(-1, num_blocks).sum(axis=1).reshape(n_scaffolds, choices)
        # An unchanged scaffold keeps its cached scores.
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
            archive[path] = total

    return _ordered_archive(archive, num_blocks, tie_settings=tie_settings)


def max_gap(blocks: Sequence[ComponentPanel], genetic_map, tolerance) -> int:
    """The beam's (and linker's) maximum transition gap of a batch at levels >= 2 (the span-based horizon).

    A homologue changes ancestry COPYING_RATE times per Morgan (science.shared.copying), so a mean component holds
    COPYING_RATE x its mean span in Morgans expected resets (the map's interval distance when available, else span
    bp x fallback rate). Transitions may skip components while the expected resets inside the skipped components
    stay within ``tolerance``: max(1, 1 + floor(tolerance / expected resets per component)); all blocks when the
    expectation is zero, 1 when no component spans two sites. The rule reads the mean span of the batch's components
    and not the physical gaps between them. It limits proposals; accepted joins are scored by the join objective.
    """
    spans = [block.positions[-1] - block.positions[0] for block in blocks if len(block.positions) > 1]
    if not spans:
        return 1
    if genetic_map.has_map:
        morgans = [
            float(genetic_map.interval_morgans(block.positions[0], block.positions[-1]))
            for block in blocks
            if len(block.positions) > 1
        ]
        expected_changes = np.mean(morgans) * COPYING_RATE
    else:
        expected_changes = np.mean(spans) * genetic_map.fallback_rate_per_bp * COPYING_RATE
    if expected_changes <= 0:
        return len(blocks)
    return max(1, 1 + int(math.floor(tolerance / expected_changes)))


__all__ = ["CartesianBeamFamily", "path_linkage", "endpoint_beam", "max_gap"]
