"""Certified panel search of one joined batch: same-count moves under the join likelihood,
founder counts by the count rule.

Tier 1 is the bounded sweep: conditional fixed-painting gains and the other proposal generators
(:mod:`.proposals`) rank same-count edits, and the best improving panel among the top
``full_scores_per_kind`` proposals of each kind is accepted after an exact score (a proposal
replacing one path is scored only on the samples its two-region bound leaves open; elsewhere its
value is V(P minus f) exactly). At every tier-1 stall the count step (:mod:`.count_step`, the pipeline's founder
path-code and founder-gate rule on the total gain and its sequence part) decides one death (after deleting every path
without sequence of its own) or else one birth. Once the count step is quiescent, tier 2 bounds every same-count move
of an explicit K-scaled neighbourhood (:mod:`.certify`, :mod:`.moves`) and scores the survivors exactly (one-path
moves only on the samples their bound leaves open); an improving move returns the search to tier 1. A same-count
move must leave every changed path a private cell. At a panel certified for both, the
duplicate-seed births run (a copy of every selected founder when chimera-trap indicators
are present, refitted concurrently) and then a pool-saturation step re-runs the endpoint beam with doubled quotas
before the panel is certified (up to 256 paths per endpoint, up to 1024 for a join whose 256 rung
accepted a move). The panel size follows from the count rule; the pool, not a cap, bounds it; a
reported backstop never decides a normal result.

Costs: each sweep O(N m K^2 + K^2 B log K) (candidate scores only where a block-restart bound
leaves a candidate's novelty open); a tier-2 pass O(N m K (|C| + K^2)) (structural moves share
forward prefixes and backward suffixes); a count step O(N m K |C|) plus sparse exact scores.

Determinism: per-sample values are computed by one thread each and summed in sample order;
concurrent refits are evaluated in seed order; caches never change results; so the selected
panel does not depend on thread counts. The Numba team is bound by the caller callback at the
boundaries where the search changes phase (each full score or painting chunk, each panel's
forwards, each certify pass); the caller binds each concurrent refit to its assigned team.

Ties: the panel is kept in canonical order (its paths sorted, tie_rules.sort_panel) after
every change, so every slot tie-break (painting ties to the lower slot, proposal descriptions, the death candidate,
duplicate-seed enumeration) is a content rule; the pool comes from the beam in tie-class order. Every choice
between candidates on a continuous value (start panel, tier-1 winner, the top proposals of each kind,
tier-2 winner, death candidate, birth and seed choices) uses anchored tie classes of the join log likelihood (quantum
ties.quantum("join_ll", |LL|)) with the candidate panel's content (its sorted paths) deciding inside a class;
a truncation keeps every proposal of the class it cuts (at most twice the budget).

Owns: initial panel selection and the certified same-count/pool loop.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj12.
Invariant: Only changed ordered pool content triggers additional count evidence; cache identity does not.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numba
import numpy as np

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.progress import Progress
from haplotype_reconstruction.core.progress import frame as progress_frame

from .. import orders as tie_rules
from ..count_rule import criterion as count_criterion
from ..count_rule import geometry as count_geometry
from ..count_rule.parameters import BIRTH_SETS
from ..parameters import (
    COUNT_BACKSTOP_LOG_BASE,
    COUNT_BACKSTOP_LOG_SCALE,
    SEED_STEP_BACKSTOP,
    SWEEP_BACKSTOP_LOG_BASE,
    SWEEP_BACKSTOP_LOG_SCALE,
    EXPLORATORY_PENALTY_FRACTION,
    MAX_BRANCHES,
    POOL_EXTENDED_DOUBLINGS,
    POOL_QUOTA_DOUBLINGS,
)
from . import emissions, objective
from .alternatives import MAX_FAMILY_PANELS, bounded_family_panels
from .beam import CartesianBeamFamily
from .certify import _BIRTH_CACHE_BYTES, PanelForwards, trim_forwards_cache
from .count_step import (
    CountStep,
    JoinFounderGate,
    apply_same_count,
    count_step,
    final_census,
    record_count_family,
    seed_step,
)
from .diagnostics import (
    CountCensus,
    InitialPanel,
    JoinOutcome,
    JoinSummary,
    _plain,
    append_event,
    record_family,
)
from .moves import (
    MOVES_PER_CHUNK,
    REPLACE,
    SPLICE,
    Moves,
    best_improvement,
    improvement_cutoff,
    lower_bounds,
    replaced_row,
)
from .moves import improves as _improves
from .splice import pair_column, splice_totals
from .proposals import (
    ScoredEdits,
    boundary_proposals,
    boundary_vote_matrix,
    candidate_novelty,
    conditional_fields,
    cycle_permutations,
    fixed_paint_delta,
    greedy_permutations,
    local_candidates,
    pack_static_totals,
    prepare_candidate_scores,
    replacement_candidates,
    static_replacement_gains,
    truncate_tier1_order,
)
from .state import DEFAULT_TIE_SETTINGS, Panel, PanelKey, Path, choose_tie_order

if TYPE_CHECKING:
    from haplotype_reconstruction.contracts.assembly import JoinInputs, ReleaseFamily

    from ..count_rule.founder_gate import FounderGate
    from ..count_rule.parameters import CountRuleParameters
    from ..parameters import JoinParameters
    from .emissions import EmissionLayout

Beam = list[tuple[Path, float]] | CartesianBeamFamily
BeamRunner = Callable[[int, Mapping[tuple[int, int], int] | None], Beam]

# Reported backstops, never expected to bind: total sweeps (tier-1 sweeps plus accepted tier-2
# moves) <= base + per_row x max_b K_b, and the pool-saturation ladder. Every join doubles the
# endpoint quota up to POOL_QUOTA_DOUBLINGS times (16 x 2**4 = 256 paths per endpoint); a join
# whose 256 rung accepted a move climbs on, up to POOL_EXTENDED_DOUBLINGS (16 x 2**6 = 1024). A
# panel is certified only when no rung up to its ladder top adds a move; a move accepted at 1024
# is the reported pool backstop.
# The count-change backstop guards cycles returning through seed swaps, which the born-path
# freeze cannot see. Normal searches make at most a few count changes.


# Panels whose exclusion forwards are kept (a sweep, its stall, tier 2 and the saturation ladder
# often share one panel) and beam re-runs kept per search.
FORWARDS_KEPT = 3
BEAM_RUNS_KEPT = 4
# Pure cache cap on exact minimum_switch_count lookups per search (omitted entries recompute identically).
_SWITCH_COUNTS_KEPT = 1024
_DIGEST_MASK = (1 << 256) - 1
# O(log K) per-pass exact-scoring caps in best_improvement (never expected to bind on normal batches).
_CERTIFY_MAX_SCORES_BASE = 256
_CERTIFY_MAX_SCORES_LOG = 64
_CERTIFY_MAX_FLAT_BASE = 64
_CERTIFY_MAX_FLAT_LOG = 32
# Same-count proposal kinds of a tier-1 sweep, in evaluation order.
SAME_COUNT_KINDS = (
    "replace",
    "static_replace",
    "novel_replace",
    "local",
    "onesided",
    "splice",
    "cycle",
    "switch_splice",
    "switch_cycle",
)

__all__ = [
    "BEAM_RUNS_KEPT",
    "BIRTH_SETS",
    "CountCensus",
    "InitialPanel",
    "JoinOutcome",
    "JoinSummary",
    "MOVES_PER_CHUNK",
    "POOL_EXTENDED_DOUBLINGS",
    "POOL_QUOTA_DOUBLINGS",
    "PanelSearch",
    "search_panel",
]


def _materialize(description, selected, candidates):
    """Panel after a same-count move (paths keep their slots; unchanged tuples retain identity)."""
    kind, *args = description
    result = [path if type(path) is tuple else tuple(path) for path in selected]
    if kind == "replace":
        founder, candidate = args
        row = candidates[candidate]
        result[founder] = row if type(row) is tuple else tuple(row)
    elif kind == "local":
        founder, block, hap = args
        row = list(result[founder])
        row[block] = hap
        result[founder] = tuple(row)
    elif kind == "onesided":
        first, second, boundary = args
        result[first] = result[first][:boundary] + result[second][boundary:]
    elif kind == "splice":
        first, second, boundary = args
        a, b = result[first], result[second]
        result[first] = a[:boundary] + b[boundary:]
        result[second] = b[:boundary] + a[boundary:]
    elif kind == "cycle":
        boundary, permutation = args
        base = tuple(result)
        for first, second in enumerate(permutation):
            if first != second:
                result[first] = base[first][:boundary] + base[second][boundary:]
    else:
        raise ValueError(kind)
    return result


class _AdmissibilityChecker:
    """O(K B)-prepared, O(|changed| * B) exact same-count admissibility check (avoids O(K^2 B) broadcast)."""

    __slots__ = ("old", "k", "blocks", "exempt", "all_exempt", "counts", "path_counts", "base_dups")

    def __init__(self, old, exempt=frozenset()):
        self.old = tuple(map(tuple, old))
        self.k = len(self.old)
        self.blocks = len(self.old[0]) if self.k else 0
        self.exempt = exempt
        self.all_exempt = bool(exempt) and all(i in exempt for i in range(self.k))
        if self.all_exempt:
            self.counts: list[dict[int, int]] = []
            self.path_counts: dict[tuple[int, ...], int] = {}
            self.base_dups = 0
            return
        counts: list[dict[int, int]] = [{} for _ in range(self.blocks)]
        path_counts: dict[tuple[int, ...], int] = {}
        dups = 0
        for path in self.old:
            prev = path_counts.get(path, 0)
            if prev >= 1:
                dups += 1
            path_counts[path] = prev + 1
            for b, row in enumerate(path):
                col = counts[b]
                col[row] = col.get(row, 0) + 1
        self.counts = counts
        self.path_counts = path_counts
        self.base_dups = dups

    def check(self, new, changed=None) -> bool:
        k = self.k
        if len(new) != k:
            return False
        if self.all_exempt:
            return True
        old = self.old
        exempt = self.exempt
        if changed is None:
            changed = [i for i in range(k) if new[i] is not old[i] and new[i] != old[i]]
        else:
            changed = [i for i in changed if new[i] is not old[i] and new[i] != old[i]]
        if not changed:
            return bool(exempt) or self.base_dups == 0
        path_counts = self.path_counts
        p_delta: dict[tuple[int, ...], int] = {}
        dups = self.base_dups
        for i in changed:
            po = old[i]
            co = p_delta.get(po, path_counts.get(po, 0))
            if co >= 2:
                dups -= 1
            p_delta[po] = co - 1
        for i in changed:
            pn = new[i]
            cn = p_delta.get(pn, path_counts.get(pn, 0))
            if cn >= 1:
                dups += 1
            p_delta[pn] = cn + 1
        if not exempt and dups > 0:
            return False
        checked = [i for i in changed if i not in exempt] if exempt else changed
        if not checked:
            return True
        for i in checked:
            if p_delta[new[i]] > 1:
                return False
        counts = self.counts
        blocks = self.blocks
        if len(changed) == 1:
            i = checked[0]
            po, pn = old[i], new[i]
            for b in range(blocks):
                r = pn[b]
                if counts[b].get(r, 0) - (1 if po[b] == r else 0) == 0:
                    return True
            return False
        for i in changed:
            po, pn = old[i], new[i]
            for b in range(blocks):
                ro, rn = po[b], pn[b]
                if ro != rn:
                    col = counts[b]
                    col[ro] -= 1
                    col[rn] = col.get(rn, 0) + 1
        ok = True
        for i in checked:
            pn = new[i]
            has_private = False
            for b in range(blocks):
                if counts[b][pn[b]] == 1:
                    has_private = True
                    break
            if not has_private:
                ok = False
                break
        for i in changed:
            po, pn = old[i], new[i]
            for b in range(blocks):
                ro, rn = po[b], pn[b]
                if ro != rn:
                    col = counts[b]
                    col[ro] += 1
                    col[rn] -= 1
        return ok


def _admissible(old, new, exempt=frozenset()):
    """A same-count move keeps k distinct paths, and every changed path owns sequence.

    A changed path must keep a private cell; otherwise it would be a pure mosaic (q = 0), which
    the count rule deletes, so the move would turn a justified path into a deletion the count
    rule never decided. A path near-identical to another stays admissible: its few differing
    sites must pay its code at the next count decision. ``exempt`` slots (a seed and its copy
    during their refit) may duplicate each other or lack novelty; their panel is settled by the
    count rule afterwards.
    """
    return _AdmissibilityChecker(old, exempt).check(new)


def _improvement_distance(new_ll, old_ll) -> float:
    """Signed distance (nats of LL) of a rise to the improvement threshold of :func:`_improves`."""
    return (new_ll - old_ll) - 0.5 * improvement_cutoff(-2.0 * old_ll)[0]


def _single_replacement(panel, trial):
    """Return ``(removed, added)`` when ``trial`` replaces exactly one path of ``panel``, else None."""
    removed = list((Counter(panel) - Counter(trial)).elements())
    added = list((Counter(trial) - Counter(panel)).elements())
    if len(removed) != 1 or len(added) != 1:
        return None
    return removed[0], added[0]


def _bin_inputs(blocks, genetic_map, config):
    return emissions.morgan_join_bins(
        blocks,
        genetic_map,
        config.max_bin_morgans,
        min_bin_sites=config.min_bin_sites,
        max_merge_morgans=config.bin_merge_max_morgans,
    )


def _saw_birth_trap(events, since: int) -> bool:
    return any(e.get("traps_confirmed", 0) > 0 for e in events[since:] if e.get("stage") == "count_birth")


def _saw_count_cap(events, since: int, likelihood: float, base_likelihood: float | None = None) -> bool:
    """True if a count/seed event in ``events[since:]`` truncated a candidate or hit an approximate backstop."""
    ref_base = likelihood if base_likelihood is None else base_likelihood
    for event in events[since:]:
        stage = event.get("stage")
        if stage == "count_backstop":
            return True
        if stage == "count_birth" and event.get("birth_cap_reached"):
            return True
        if stage == "count_death" and event.get("pure_drop_backstop"):
            return True
        if stage == "count_seed":
            if event.get("refit_limit_reached") or event.get("survivor_cap_reached"):
                return True
            refit = event.get("refit")
            if isinstance(refit, list) and any(
                isinstance(entry, Mapping)
                and (entry.get("survivor_cap_reached") or entry.get("refit_limit_reached"))
                for entry in refit
            ):
                return True
            settle = event.get("settle")
            if isinstance(settle, dict):
                if settle.get("pure_drop_backstop"):
                    return True
                if settle.get("skipped_settle_cap") and _improves(
                    ref_base + float(event.get("likelihood_change", 0.0)), likelihood
                ):
                    return True
    return False


def _paths(beam) -> list[tuple[int, ...]]:
    """Distinct beam paths (tuples of Python ints) in beam order."""
    return list(dict.fromkeys(tuple(int(row) for row in path) for path, _ in beam))


@dataclasses.dataclass
class _Loop:
    """The search loop's own state (part of the complete state at a sweep boundary, AJ29).

    quota: the endpoint quota of the pool; ladder_top / quota_backstop: the saturation ladder's top and its
    backstop; largest_pool: the largest candidate pool so far; sweeps (tier-1 sweeps plus accepted tier-2 moves and
    saturation rungs), phase_sweeps (since the last count change: the sweep backstop's count), tier1_sweeps,
    tier2_passes, tier2_accepted, saturation_steps, saturation_accepted; certified / backstop_reached /
    pool_backstop: how the loop ended. Every field enters PanelSearch.state_key.
    """

    quota: int
    ladder_top: int
    quota_backstop: int
    largest_pool: int
    sweeps: int = 0
    phase_sweeps: int = 0
    tier1_sweeps: int = 0
    tier2_passes: int = 0
    tier2_accepted: int = 0
    saturation_steps: int = 0
    saturation_accepted: int = 0
    certified: bool = False
    backstop_reached: bool = False
    pool_backstop: bool = False
    seed_steps: int = 0


def _canonical(value):
    """A plain, order-defined form of a state value for the state key: ints and floats as Python numbers (repr is
    exact), sets sorted, dicts in insertion order, arrays as (dtype, shape, bytes)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return ("array", contiguous.dtype.str, contiguous.shape, contiguous.tobytes())
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(_canonical(item) for item in value)))
    if isinstance(value, Mapping):
        return ("map", tuple((_canonical(key), _canonical(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(item) for item in value)
    raise TypeError(f"no state-key form for {type(value).__name__}")


# PanelSearch attributes a progress snapshot does not hold (PanelSearch._snapshot): callbacks, locks and
# thread-local state; objects their owners save (the CountStep, saved separately; the batch's shared tie counter; the
# choice plan, the merge index and the progress capability, which belong to the enclosing frames); constants a
# construction from the same inputs computes again (configuration, emission layout and its derived tables, geometry,
# the beam's original pool and covering family, backstops); and caches of pure functions of the panel or pool
# (exclusion forwards and their birth bounds, the tier-1 candidate arrays and workspace, the pool digest), which
# refill with equal values and record no decisions.
_UNSAVED = frozenset(
    {
        "tie_settings",
        "choice_plan",
        "merge",
        "progress",
        "config",
        "linkage",
        "_claim_threads",
        "_map_tasks",
        "label",
        "tie_counter",
        "tie_lock",
        "beam_runner",
        "_local",
        "blocks",
        "samples",
        "initial_family",
        "binning",
        "base_penalty",
        "penalty",
        "code",
        "layout",
        "total_bins",
        "block_offsets",
        "block_sizes",
        "geometry",
        "counter",
        "_evaluations_lock",
        "original_pool",
        "original_set",
        "candidate_array",
        "candidate_workspace",
        "forwards_cache",
        "forwards_cache_bytes",
        "births_by_set",
        "birth_cache_bytes",
        "_cache_lock",
        "sweep_forwards",
        "sweep_backstop",
        "count_backstop",
        "static_totals",
        "_static_flat",
        "_pool_key",
        "_state_cache",
        "_state_gen",
        "_shared_replay",
        "_terminal_snapshots",
        "_restore_terminal",
        "_binned_block_cache",
        "_binned_block_keys",
    }
)
# CountStep attributes a snapshot does not hold: its callbacks into the search, lock, shared tie counter, the
# constants of the join, and its recomputable birth memo (only exact-score counters are saved).
_COUNT_STEP_UNSAVED = frozenset(
    {
        "tie_settings",
        "layout",
        "linkage",
        "choose_panel",
        "record_count_family",
        "total_bins",
        "offsets",
        "penalty",
        "code",
        "samples",
        "geometry",
        "config",
        "score",
        "_counts",
        "tie_counter",
        "label",
        "admits",
        "_memo",
        "_memo_context",
        "_memo_bytes",
    }
)


@dataclasses.dataclass
class _SharedReplayState:
    """Pure immutable inputs and bounded pure-function caches shared across bounded replays of one search_panel call."""

    binning: Any
    base_penalty: np.ndarray
    penalty: np.ndarray
    layout: Any
    static_totals: list[np.ndarray]
    static_flat: Any
    beam_cache: dict[tuple[int, tuple[tuple[tuple[int, int], int], ...]], Panel] | None
    forwards_cache: dict[PanelKey, PanelForwards]
    births_by_set: dict[PanelKey, dict[bytes, np.ndarray]]
    switch_counts: dict[PanelKey, int]
    terminal_snapshots: dict[tuple[Any, ...], dict[str, Any]] | None

    def clear_caches(self) -> None:
        if self.beam_cache is not None:
            self.beam_cache.clear()
        self.forwards_cache.clear()
        self.births_by_set.clear()
        self.switch_counts.clear()
        if self.terminal_snapshots is not None:
            self.terminal_snapshots.clear()


class PanelSearch:
    """One join's certified panel search (see the module docstring); :meth:`run` executes it.

    The search state: ``selected`` (the panel, a list of path tuples), its per-sample scores
    ``baseline_scores`` and log likelihood ``likelihood``; the candidate pool (``candidates``,
    with its array, sorted workspace and capacity); the paths the search's births added
    (``born``, followed through same-count moves); the panel sizes after every count change
    (``sizes``, with the changes that deleted a path without sequence of its own in
    ``cleanup_steps``) and the count tallies; the caches (exclusion forwards of the last panels,
    birth bounds by path set, beam re-runs), which never change results.

    STATE_FIELDS (with the loop's _Loop) is the complete state at a sweep boundary: everything the rest of the
    search reads that is neither a constant of the join, a pure cache, a record the search only appends to, nor a
    work or tie counter. state_key digests it; a replay whose key equals an earlier execution's adopts that
    execution's continuation (alternatives.ReplayMerge, AJ29).
    """

    _accepts_precomputed_splice = True

    STATE_FIELDS = (
        "selected",
        "baseline_scores",
        "likelihood",
        "candidates",
        "capacity",
        "born",
        "births_frozen",
        "birth_sets",
        "forwards_kept",
        "count_states",
        "sizes",
        "cleanup_steps",
        "count",
        "count_steps",
        "_sweeps_run",
        "_terminal_choices",
        "_plateau_candidates",
        "_plateau_certified",
        "refit_events",
    )
    # The bounded replays' merge index (alternatives.ReplayMerge; None: no merging).
    merge = None

    def __init__(
        self,
        inputs: JoinInputs,
        beam: Beam,
        beam_runner: BeamRunner,
        *,
        config: JoinParameters,
        count_rule_config: CountRuleParameters,
        founder_code: count_criterion.FounderCode,
        founder_gate: FounderGate | None = None,
        claim_threads: Callable[[], int] | None = None,
        map_tasks: Callable[[Callable, list], list] | None = None,
        label: str | None = None,
        counter: ties.TieCounter | None = None,
        linkage: Callable[[Path], float] | None = None,
        choice_plan: Any = None,
        shared_layout: EmissionLayout | None = None,
        tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
        merge: Any = None,
        progress: Progress | None = None,
        genetic_map: Any,
        corrected: bool = False,
        nearest_log: count_geometry.NearestLog | None = None,
        _shared_replay: _SharedReplayState | None = None,
        _restore_terminal: dict[str, Any] | None = None,
        _binned_block_cache: dict[tuple[int, str], np.ndarray] | None = None,
        _binned_block_keys: tuple[str, ...] | None = None,
    ) -> None:
        self._shared_replay = _shared_replay
        self._terminal_snapshots = None if _shared_replay is None else _shared_replay.terminal_snapshots
        self._restore_terminal = _restore_terminal
        self._binned_block_cache = _binned_block_cache
        self._binned_block_keys = _binned_block_keys
        self.tie_settings = tie_settings
        self.choice_plan = choice_plan
        self.merge = merge
        # The join's partial-progress capability (core.progress): the search offers its state at sweep boundaries.
        self.progress = progress
        self.config = config
        # The batch linker's path score (join/beam.path_linkage): the data criterion inside
        # log-likelihood tie classes (None: panel content alone decides inside a class).
        self.linkage = linkage
        self._claim_threads = claim_threads or numba.get_num_threads
        self._map_tasks = map_tasks
        # The batch's census label (None: no valley census) and its tie-class decision counter.
        self.label = label
        self.tie_counter = counter if counter is not None else ties.SharedCounter()
        self.tie_lock = threading.Lock()  # concurrent seed refits record decisions too
        self._sweeps_run = 0
        self.count_steps = 0
        self.beam_runner = beam_runner
        self._local = threading.local()
        self.blocks = len(inputs.blocks)
        self.samples = int(inputs.sample_count)
        self.initial_family = beam if isinstance(beam, CartesianBeamFamily) else None
        if self.initial_family is not None:
            # The constant family's bounded first-covering proposal pool. Other
            # Cartesian combinations are outside this declared search approximation.
            # self.initial_family is beam itself (the narrowed name for the type checker).
            candidates = list(
                dict.fromkeys(
                    self.initial_family.first_covering(block, row)
                    for block, count in enumerate(self.initial_family.founders)
                    for row in range(count)
                )
            )
        else:
            candidates = _paths(beam)
        if not candidates:
            raise ValueError("a join needs at least one beam path")
        if _shared_replay is not None:
            self.binning = _shared_replay.binning
            self.base_penalty = _shared_replay.base_penalty
            self.penalty = _shared_replay.penalty
            self.layout = _shared_replay.layout
        else:
            self.binning = _bin_inputs(inputs.blocks, genetic_map, config)
            # Per-edge copying-model switch penalties at the path strength (base_penalty), scaled by the
            # continuous Morgan batch-length factor (emissions.switch_penalties).
            self.base_penalty = emissions.base_switch_penalties(inputs.blocks, self.binning.bin_morgans, corrected)
            self.penalty = np.ascontiguousarray(
                self.base_penalty
                * emissions.length_factor(
                    self.binning.span_morgans,
                    config.length_reference_morgans,
                    n_sites=self.binning.total_sites,
                    reference_sites=config.length_reference_sites,
                ),
                dtype=np.float64,
            )
            self.layout = (
                emissions.binned_emissions(
                    inputs,
                    self.binning,
                    self.claim,
                    block_cache=_binned_block_cache,
                    block_keys=_binned_block_keys,
                )
                if shared_layout is None
                else shared_layout
            )
        # The founder path code of this batch's span (count_criterion.founder_code over its prepared rows).
        self.code = founder_code
        self.total_bins = self.layout.total_bins
        self.block_offsets = np.ascontiguousarray(self.layout.offsets[:-1], dtype=np.int64)
        self.block_sizes = [int(k) for k in self.layout.founders]
        # ``nearest_log``: the batch's record of every nearest-row answer (shared by the bounded replays, which
        # read the same blocks); the stored probabilities reach the search through those answers and the grades.
        self.geometry = count_geometry.RowGeometry.from_panels(
            inputs.blocks, reverse=self.tie_settings.reverse, log=nearest_log
        )
        self.release_families: list[dict[str, Any]] = []
        # Observed flat neighbours of the current panel: canonical panel -> (log likelihood, certify key).
        self._plateau_candidates: dict[PanelKey, tuple[float, str | None]] = {}
        self._plateau_certified: set[PanelKey] = set()
        self._state_cache: dict[str, Any] = {}
        self._state_gen: dict[str, int] = {}
        self._terminal_choices = 0
        self.seed_families: dict[str, list[dict[str, Any]]] = {}
        self._switch_counts: dict[PanelKey, int] = (
            {} if _shared_replay is None else _shared_replay.switch_counts
        )
        self.counter = CountStep(
            layout=self.layout,
            penalty=self.penalty,
            code=self.code,
            samples=self.samples,
            geometry=self.geometry,
            config=count_rule_config,
            score=self._score,
            tie_counter=self.tie_counter,
            label=label,
            linkage=linkage,
            choose_panel=self.prefer_panels,
            record_count_family=lambda family: record_count_family(self, family),
            tie_settings=self.tie_settings,
            admits=None if founder_gate is None else JoinFounderGate(founder_gate, inputs.blocks, claim=self.claim),
        )
        self.evaluations = 0
        self._evaluations_lock = threading.Lock()
        self.original_pool = candidates
        self.original_set = set(candidates)
        # None until _set_pool installs the original pool at the end of __init__ (nothing reads it before).
        self.candidates: Panel = cast("Panel", None)
        self.candidate_array = self.candidate_workspace = None
        self.capacity = 0
        self.beam_cache: dict[tuple[int, tuple[tuple[tuple[int, int], int], ...]], Panel] = (
            {}
            if (_shared_replay is None or _shared_replay.beam_cache is None)
            else _shared_replay.beam_cache
        )
        self.forwards_cache: dict[PanelKey, PanelForwards] = (
            {} if _shared_replay is None else _shared_replay.forwards_cache
        )
        self.births_by_set: dict[PanelKey, dict[bytes, np.ndarray]] = (
            {} if _shared_replay is None else _shared_replay.births_by_set
        )
        self.birth_sets = BIRTH_SETS
        self.forwards_kept = FORWARDS_KEPT
        self._cache_lock = threading.Lock()
        self.sweep_forwards = None  # (panel, exclusion forwards) of the last sweep
        self.born: set[Path] = set()
        self.births_frozen = False
        log_k = math.ceil(math.log2(max(2, max(self.block_sizes))))
        self.sweep_backstop = SWEEP_BACKSTOP_LOG_BASE + SWEEP_BACKSTOP_LOG_SCALE * log_k
        self.count_backstop = COUNT_BACKSTOP_LOG_BASE + COUNT_BACKSTOP_LOG_SCALE * log_k
        # Canonical panel states held after the start and after every count change (count-cycle guard).
        self.count_states: set[PanelKey] = set()
        self.events: list[dict[str, Any]] = []
        self.refit_events: dict[str, list[dict[str, Any]]] | None = None
        # The count tallies (CountCensus fields; ints, flags and an optional census).
        self.count: dict[str, Any] = dict(
            decisions=0,
            births=0,
            pool_births=0,
            seed_births=0,
            seed_swaps=0,
            deaths=0,
            pure_mosaic_deaths=0,
            ambiguous=0,
            births_frozen=False,
            start_size=0,
            cycles=0,
            cycles_undecided=0,
            trap_indicators=0,
            traps_confirmed=0,
            seed_refits=0,
            ladder_births=0,
            final_paths_failing_death_test=None,
            state_revisits=0,
            count_backstop_reached=False,
        )
        if _shared_replay is not None:
            self.static_totals = _shared_replay.static_totals
            self._static_flat = _shared_replay.static_flat
        else:
            self.static_totals = [self.layout.block(j).sum(axis=2) for j in range(self.blocks)]
            self._static_flat = pack_static_totals(self.static_totals)
        # The start: the anchor-covering panel of largest likelihood (tie classes of the join log
        # likelihood, the panel's content inside a class). It only seeds the search; the count rule
        # decides the panel size.
        self.initialization = []
        # None until set_panel installs the start panel below (nothing reads it before).
        self.selected: Panel = cast("Panel", None)
        if _restore_terminal is not None:
            # Terminal prefix snapshot restores exact initialization, selected panel, pool, and state in _search().
            self.baseline_scores = np.empty(0, dtype=np.float64)
            self.likelihood = 0.0
            self.selected_anchor = 0
            self.start_size = 0
            self.sizes = []
            self.cleanup_steps: set[int] = set()
        else:
            initial_panels = set()
            trials = []
            for anchor in range(self.blocks):
                seen = set()
                trial = []
                anchor_candidates = (
                    candidates
                    if self.initial_family is None
                    else [
                        self.initial_family.first_covering(anchor, row)
                        for row in (
                            range(self.initial_family.founders[anchor] - 1, -1, -1)
                            if self.initial_family.reverse
                            else range(self.initial_family.founders[anchor])
                        )
                    ]
                )
                for path in anchor_candidates:
                    if path[anchor] not in seen:
                        trial.append(path)
                        seen.add(path[anchor])
                signature = tie_rules.panel_key(trial)
                if signature in initial_panels:
                    continue
                initial_panels.add(signature)
                trial_scores = self._score(trial)
                trial_ll = float(trial_scores.sum())
                self.initialization.append(InitialPanel(anchor, len(trial), trial_ll))
                trials.append((trial_ll, signature, anchor, trial_scores))
            best = self.class_winner(
                "assembly.join_start",
                trials,
                lambda item: item[0],
                lambda item: item[1],
                census_key="start",
                quantum_kind="join_ll_wide",
                link=lambda item: self.panel_link(item[1]),
                panel=lambda item: item[1],
            )
            self.set_panel(best[1], best[3], best[0])
            self.selected_anchor = best[2]
            self.count_states.add(tie_rules.panel_key(self.selected))
            self.start_size = len(self.selected)
            self.count["start_size"] = self.start_size
            # Panel size at the start and after every count change, and the changes that deleted a
            # path without sequence of its own (count_criterion.pre_cycle_count).
            self.sizes = [self.start_size]
            self.cleanup_steps: set[int] = set()
            self._set_pool(self.original_pool)
            if self.initial_family is not None:
                self.events.append(
                    dict(
                        stage="beam_covering_proposals",
                        represented_paths=self.initial_family.cardinality,
                        proposed_paths=len(candidates),
                        complete=False,
                    )
                )

    # -- tie classes -----------------------------------------------------------------------------

    def _quantum(self, scale=None) -> float:
        """The join's tie quantum at the scale of ``scale`` (default: the current log likelihood)."""
        return ties.quantum("join_ll", self.likelihood if scale is None else scale)

    def _census(self, kind, key, values):
        if self.label is not None and ties.census_enabled(sink=self.tie_settings.census):
            with self.tie_lock:
                ties.census(kind, f"{self.label}/{key}", values, sink=self.tie_settings.census)

    def panel_link(self, panel):
        """The linker score of a panel (sum over its paths), or None without a linkage function."""
        if self.linkage is None:
            return None
        return float(sum(self.linkage(path) for path in panel))

    def class_order(
        self, kind, items, value, content, *, census_key=None, scale=None, quantum_kind="join_ll", link=None, panel=None
    ):
        """``items`` in tie-class order of value(item), descending (log likelihoods and gains: higher is
        better), content(item) deciding inside a class; returns (ordered items, TieClasses). The quantum
        is quantum_kind's at ``scale`` (join_ll: default the current log likelihood; join_proxy: default
        the largest |value|)."""
        items = list(items)
        if scale is None and quantum_kind == "join_ll":
            scale = getattr(self, "likelihood", None)
        if scale is None:
            finite = [abs(float(value(item))) for item in items if np.isfinite(float(value(item)))]
            scale = max(finite) if finite else 0.0
        return choose_tie_order(
            kind,
            items,
            value,
            content,
            scale=scale,
            tie_settings=self.tie_settings,
            tie_counter=self.tie_counter,
            lock=self.tie_lock,
            label=self.label,
            key=census_key,
            quantum_kind=quantum_kind,
            link=link,
            has_linkage=self.linkage is not None,
            panel=panel,
            choose_panel=self.prefer_panels,
            on_symmetric=lambda alts: append_event(
                self, dict(stage="symmetric_tie", kind=kind, alternatives=alts), census_key
            ),
        )

    def class_winner(
        self, kind, items, value, content, *, census_key=None, scale=None, quantum_kind="join_ll", link=None, panel=None
    ):
        ordered, _ = self.class_order(
            kind,
            items,
            value,
            content,
            census_key=census_key,
            scale=scale,
            quantum_kind=quantum_kind,
            link=link,
            panel=panel,
        )
        return ordered[0] if ordered else None

    def prefer_panels(self, kind, panels, scores, source=None):
        """Name a data-tied representative by the stated priors; retain the whole family.

        These are decision-point alternatives. Unrun continuations remain explicit rather
        than being claimed equal to the eventual final objective.
        """
        keys = [tie_rules.panel_key(panel) for panel in panels]
        first_idx: dict[PanelKey, int] = {}
        for idx, key in enumerate(keys):
            first_idx.setdefault(key, idx)
        distinct = sorted(first_idx)
        if len(distinct) == 1:
            return 0
        total_distinct = len(distinct)
        kept, truncated = bounded_family_panels(distinct, cap=MAX_FAMILY_PANELS)
        counts = {}
        smallest = min(map(len, kept))
        for key in kept:
            if len(key) == smallest:
                counts[key] = self.minimum_switch_count(key)
        # The stated priors (smaller count, then fewest exact switches) never reverse; the remaining content order is
        # the arbitrary convention, reversed under TieSettings.reverse (aj27; as count._tied_resolution does).
        chosen = min(counts, key=lambda key: (counts[key], ties.conv_key(key, reverse=self.tie_settings.reverse)))
        if self.choice_plan is not None:
            chosen = self.choice_plan.choose(kind, source, kept, chosen)
        family: dict[str, Any] = dict(
            panels=kept,
            reason=kind,
            source_decision=source,
            objective="join_ll",
            values=[float(scores[first_idx[key]]) for key in kept],
            representative_prior="smaller_K_then_exact_minimum_switches",
            minimum_switches=[counts.get(key) for key in kept],
            status="unresolved_replay_budget" if truncated else "unresolved_search",
            unresolved_search=True,
        )
        event: dict[str, Any] = dict(
            stage="symmetric_tie",
            kind=kind,
            alternatives=kept,
            representative_prior=family["representative_prior"],
        )
        if truncated:
            family.update(
                cause="unresolved_replay_budget",
                domain_size=total_distinct,
                evaluated=len(kept),
                enumeration_scope="bounded_symmetric_tie_prefix",
            )
            event["domain_size"] = total_distinct
        record_family(self, event, family, source)
        return first_idx[chosen]

    def set_panel(self, panel, scores, likelihood):
        """The search's panel, in canonical order (paths sorted), with its per-sample scores."""
        self.selected = tie_rules.sort_panel(panel)
        self.baseline_scores = scores
        self.likelihood = float(likelihood)
        # Flat neighbors belong to this exact nominal search state. A subsequent
        # count or same-count move needs its own terminal certification evidence.
        self._plateau_candidates = {}
        # Genuine accepted same-count/count moves end the uninterrupted flat
        # episode. A terminal continuation explicitly restores its visited set.
        self._plateau_certified = set()
        self._state_cache.pop("_plateau_candidates", None)
        self._state_cache.pop("_plateau_certified", None)
        self._state_cache.pop("baseline_scores", None)

    def _note_state_add(self, name: str, item: Any) -> None:
        """Incrementally update a cached set-field digest after inserting a previously absent ``item``."""
        cached = self._state_cache.get(name)
        if cached is None:
            return
        value = getattr(self, name)
        if cached[0] is value and cached[1] + 1 == len(value):
            acc = (cached[2] + int.from_bytes(hashlib.sha256(repr(_canonical(item)).encode()).digest(), "big")) & _DIGEST_MASK
            self._state_cache[name] = (value, len(value), acc, f"set:{len(value)}:{acc:064x}".encode())
        else:
            self._state_cache.pop(name, None)

    def state_key(self, loop: _Loop) -> bytes:
        """SHA-256 of the complete search state at a sweep boundary: STATE_FIELDS and the loop's fields.

        The rest of the search is a deterministic function of this state (with its later serialized choices at
        their defaults): two executions with one key continue identically. Floats enter by their exact value;
        the pool, baseline scores, count_states, and plateau sets/maps are cached per-object with dirty checks
        (order-independent additive SHA-256 sums for count_states and _plateau_certified) to avoid
        O(B K^4 log K) recomputation across sweeps.
        """
        state_cache = self._state_cache
        digest = hashlib.sha256()
        for name in self.STATE_FIELDS:
            value = getattr(self, name)
            if name == "candidates":
                cached = getattr(self, "_pool_key", None)
                if cached is None or cached[0] is not value:
                    pool = np.asarray(value, dtype=np.int64).reshape(len(value), -1)
                    cached = (value, hashlib.sha256(pool.tobytes() + repr(pool.shape).encode()).digest())
                    self._pool_key = cached
                encoded = cached[1]
            elif name in ("count_states", "_plateau_certified"):
                cached = state_cache.get(name)
                if cached is None or cached[0] is not value or cached[1] != len(value):
                    acc = 0
                    for item in value:
                        acc = (acc + int.from_bytes(hashlib.sha256(repr(_canonical(item)).encode()).digest(), "big")) & _DIGEST_MASK
                    cached = (value, len(value), acc, f"set:{len(value)}:{acc:064x}".encode())
                    state_cache[name] = cached
                encoded = cached[3]
            elif name == "_plateau_candidates":
                ver = self._state_gen.get(name, 0)
                cached = state_cache.get(name)
                if cached is None or cached[0] is not value or cached[1] != len(value) or cached[2] != ver:
                    cached = (value, len(value), ver, hashlib.sha256(repr(_canonical(value)).encode()).digest())
                    state_cache[name] = cached
                encoded = cached[3]
            elif name == "baseline_scores":
                cached = state_cache.get(name)
                if cached is None or cached[0] is not value:
                    arr = np.ascontiguousarray(value)
                    raw = hashlib.sha256(
                        arr.dtype.str.encode() + b"\0" + repr(arr.shape).encode() + b"\0" + arr.tobytes()
                    ).digest()
                    cached = (value, raw)
                    state_cache[name] = cached
                encoded = cached[1]
            else:
                encoded = repr(_canonical(value)).encode()
            digest.update(name.encode() + b"\0" + encoded + b"\0")
        digest.update(b"loop\0" + repr(dataclasses.astuple(loop)).encode())
        return digest.digest()

    # -- progress ------------------------------------------------------------------------------

    def _snapshot(self, loop: _Loop) -> dict[str, Any]:
        """The search's complete state at a sweep boundary, for a progress snapshot (store.progress).

        Every attribute except _UNSAVED: STATE_FIELDS and the rest the search reads later (records it appends to:
        events, release and seed families; its full-score count; the beam re-runs and switch counts it keeps, which
        decide what is recomputed and so which tie decisions are counted again), the CountStep's state (its exact
        score counters and birth memo), the loop, the batch's shared tie counts, the choice plan's transcript and
        whether the merge index holds this execution's pending boundaries."""
        plan = self.choice_plan
        return dict(
            state={name: value for name, value in vars(self).items() if name not in _UNSAVED},
            count_step={name: value for name, value in vars(self.counter).items() if name not in _COUNT_STEP_UNSAVED},
            loop=dataclasses.replace(loop),
            ties=self.tie_counter.counts_state(),
            plan=None if plan is None else (tuple(plan.observed), tuple(plan.excluded)),
        )

    def _make_terminal_snapshot(self, loop: _Loop, t2_capped: bool, stall_capped: bool) -> dict[str, Any]:
        """Deep snapshot of semantic state immediately before ``_continue_terminal_family`` for bounded replays."""
        skip = _UNSAVED | frozenset({"beam_cache", "_switch_counts"})
        plan = self.choice_plan
        return dict(
            state={name: copy.deepcopy(value) for name, value in vars(self).items() if name not in skip},
            count_step={
                name: copy.deepcopy(value) for name, value in vars(self.counter).items() if name not in _COUNT_STEP_UNSAVED
            },
            loop=dataclasses.replace(loop),
            plan=None if plan is None else (tuple(plan.observed), tuple(plan.excluded)),
            t2_capped=bool(t2_capped),
            stall_capped=bool(stall_capped),
        )

    def _apply_terminal_snapshot(self, saved: dict[str, Any]) -> tuple[_Loop, bool, bool]:
        """Restore a terminal prefix snapshot; resets execution-local work counters to count only new work."""
        for name, value in saved["state"].items():
            setattr(self, name, copy.deepcopy(value))
        self.evaluations = 0
        self._state_cache = {}
        self._state_gen = {}
        capacity = self.capacity
        self._set_pool(self.candidates)
        self.capacity = capacity
        vars(self.counter).update(copy.deepcopy(saved["count_step"]))
        self.counter.exact_scores = 0
        self.counter.exact_sample_scores = 0
        if saved["plan"] is not None and self.choice_plan is not None:
            self.choice_plan.observed = list(saved["plan"][0])
            self.choice_plan.excluded = list(saved["plan"][1])
        return dataclasses.replace(saved["loop"]), bool(saved["t2_capped"]), bool(saved["stall_capped"])

    def _restore(self, saved: dict[str, Any]) -> _Loop:
        """Continue a snapshot (_snapshot) on this search, freshly constructed from the same inputs and plan: its
        constants and caches are the snapshot's own by construction (caches of pure functions refill with equal
        values and no decisions); its state, counters and transcript become the snapshot's."""
        for name, value in saved["state"].items():
            setattr(self, name, value)
        self._state_cache = {}
        self._state_gen = {}
        capacity = self.capacity
        self._set_pool(self.candidates)
        self.capacity = capacity
        vars(self.counter).update(saved["count_step"])
        self.tie_counter.restore_counts(saved["ties"])
        if saved["plan"] is not None:
            self.choice_plan.observed, self.choice_plan.excluded = list(saved["plan"][0]), list(saved["plan"][1])
        if self.merge is not None:
            self.merge.rebind(self)
        return dataclasses.replace(saved["loop"])

    # -- threads -------------------------------------------------------------------------------

    def claim(self) -> int:
        """Ask the caller for the current team at an existing kernel boundary."""
        return self._claim_threads()

    def concurrent(self, function, items):
        """Return independent seed results in input order using the caller's mapper.

        The default evaluates in order on the caller's current team. A stage may
        supply an in-process map that binds a child team for each item.
        """
        if self._map_tasks is None:
            return [function(item) for item in items]
        return list(self._map_tasks(function, items))

    # -- objective -----------------------------------------------------------------------------

    def rows(self, paths) -> np.ndarray:
        """int64[len(paths), n] local rows of a list of paths (beam rows are local rows)."""
        return np.asarray(paths, dtype=np.int64).reshape(-1, self.blocks)

    def _score(self, paths) -> np.ndarray:
        """Exact per-sample join scores of a panel (counted as one full score)."""
        with self._evaluations_lock:
            self.evaluations += 1
        self.claim()
        return objective.panel_scores(self.layout, self.rows(paths), self.penalty)

    def _paint_tiles(self, panel, penalty):
        return objective.posterior_tiles(self.layout, self.rows(panel), penalty, self.config.tensor_budget_mb, self.claim)

    def _exact(self, trial):
        trial_scores = self._score(trial)
        trial_ll = float(trial_scores.sum())
        return -2.0 * trial_ll, (trial_ll, trial_scores)

    # -- pool, beam re-runs and caches -----------------------------------------------------------

    def _set_pool(self, pool):
        """Tier-1 workspaces of the current candidate pool."""
        self.candidates = pool
        self.candidate_array = np.asarray(pool, dtype=np.int64)
        self.candidate_workspace = prepare_candidate_scores(self.layout, self.candidate_array)
        self.capacity = len(pool)

    def _extension_pool(self, quota, panel):
        """C0 plus the beam with base quota and the panel's row multiplicity."""
        counts = {}
        for path in panel:
            for block, row in enumerate(path):
                counts[(block, row)] = counts.get((block, row), 0) + 1
        overrides = {endpoint: quota * count for endpoint, count in counts.items() if count >= 2}
        if quota == self.config.paths_per_endpoint and not overrides:
            return self.original_pool
        key = (quota, tuple(sorted(overrides.items())))
        if key not in self.beam_cache:
            while len(self.beam_cache) >= BEAM_RUNS_KEPT:
                self.beam_cache.pop(next(iter(self.beam_cache)))

            beam = self.beam_runner(quota, overrides)
            if isinstance(beam, CartesianBeamFamily):
                beam = beam.covering()
            paths = dict.fromkeys(_paths(beam))
            self.beam_cache[key] = self.original_pool + [path for path in paths if path not in self.original_set]
        return self.beam_cache[key]

    def panel_forwards(self, panel, wanted=None):
        """Exclusion forwards of a panel, cached under its canonical sorted distinct ``path_set`` (LRU).

        Permuted or duplicated panels (such as pass-0 duplicate-seed panels ``P + [P[seed]]``) share the
        same canonical ``PanelForwards`` via zero-copy :meth:`PanelForwards.project` in O(N K^2),
        eliminating redundant ``forward_covers`` and ``single_exclusions`` passes.
        ``wanted`` (optional ``bool[K]`` mask) restricts single-exclusion forwards ``G^{-f}``
        to the requested unique slots; a later request needing additional rows extends the cached
        canonical entry without discarding ``forward`` or ``births``.
        Birth bounds depend only on the set of distinct panel paths and are shared via ``births_by_set``."""
        key = tuple(map(tuple, panel))
        k = len(key)
        req = np.ones(k, dtype=np.bool_) if wanted is None else np.ascontiguousarray(wanted, dtype=np.bool_)
        path_set = tuple(sorted(set(key)))
        is_canonical = key == path_set
        if is_canonical:
            canon_req = req
        else:
            pos_of = {path: idx for idx, path in enumerate(path_set)}
            orig = [pos_of[path] for path in key]
            mult = [0] * len(path_set)
            for c in orig:
                mult[c] += 1
            canon_req = np.zeros(len(path_set), dtype=np.bool_)
            for i, c in enumerate(orig):
                if mult[c] == 1 and req[i]:
                    canon_req[c] = True
        with self._cache_lock:
            found = self.forwards_cache.pop(path_set, None)
            if found is not None:
                self.forwards_cache[path_set] = found
        if found is None:
            self.claim()
            computed = PanelForwards(self.layout, self.rows(path_set), self.penalty, self.total_bins, wanted=canon_req)
            # Share _cache_lock so concurrent birth_values lookups/inserts serialize with births_by_set updates.
            computed._births_lock = self._cache_lock
            with self._cache_lock:
                found = self.forwards_cache.pop(path_set, None)
                if found is None:
                    found = computed
                self.forwards_cache[path_set] = found
                trim_forwards_cache(self, default_kept=FORWARDS_KEPT)
        while len(canon_req) and not np.all(found.wanted[canon_req]):
            self.claim()
            expanded = found.with_exclusions(found.wanted | canon_req)
            with self._cache_lock:
                current = self.forwards_cache.get(path_set)
                if current is None or current is found:
                    self.forwards_cache.pop(path_set, None)
                    self.forwards_cache[path_set] = expanded
                    trim_forwards_cache(self, default_kept=FORWARDS_KEPT)
                    found = expanded
                    break
                found = current
        with self._cache_lock:
            shared = self.births_by_set.pop(path_set, None)
            if shared is None:
                shared = found.births
            elif shared is not found.births:
                n_samples = int(found.forward.shape[0])
                birth_budget = getattr(self, "birth_cache_bytes", None)
                if birth_budget is None:
                    birth_budget = _BIRTH_CACHE_BYTES
                max_entries = max(0, int(birth_budget) // (8 * n_samples)) if n_samples > 0 else 0
                room = max_entries - len(shared)
                if room > 0:
                    for bkey, bval in found.births.items():
                        if bkey not in shared:
                            shared[bkey] = bval
                            room -= 1
                            if room <= 0:
                                break
                found.births = shared
            self.births_by_set[path_set] = shared
            while len(self.births_by_set) > self.birth_sets:
                self.births_by_set.pop(next(iter(self.births_by_set)))
        if is_canonical:
            return found
        return found.project(self.rows(key), orig, mult, wanted=req)

    # -- tier 2 and the saturation rungs ----------------------------------------------------------

    def certify(self, *args, **kwargs):
        """A splice table is task-local; the stage declares its working set."""
        return self._certify_moves(*args, **kwargs)

    def _certify_moves(
        self,
        panel,
        pool,
        pool_offset,
        structural,
        pool_capacity,
        panel_ll=None,
        slots=None,
        refit_scores=None,
        key=None,
        precomputed_splice=None,
    ):
        """Bound every same-count move of N(P, pool) (or only replacements by pool paths).

        slots: a seed refit; only moves changing these rows, which are exempt from the
        novelty rule of same-count moves. refit_scores: the exact one-path scores shared by
        the seed refits of one count step. key: the pass's census key. The best move is chosen
        by tie classes of its exact change (the moved panel's content inside a class). Returns
        (best move or None, record, forwards)."""

        panel_ll = self.likelihood if panel_ll is None else panel_ll
        rows = np.asarray(panel, dtype=np.int64)
        moves = Moves(rows, pool_capacity)
        added = moves.add_pool(np.asarray(pool, dtype=np.int64).reshape(-1, self.blocks), pool_offset, slots=slots)
        if structural:
            moves.add_structural(self.block_sizes, slots)
        moves.finish()
        wanted = None
        if slots is not None:
            wanted = np.zeros(len(panel), dtype=np.bool_)
            for slot in slots:
                wanted[int(slot)] = True
        forwards = self.panel_forwards(panel, wanted=wanted)
        self.claim()
        splice_work = dict(tables=0, scores=0)
        has_splice = bool(
            moves.kernel_moves > moves.pool_moves
            and np.any(moves.kind[moves.pool_moves : moves.kernel_moves] == SPLICE)
        )
        splice_table = None
        if has_splice:
            k_panel = len(panel)
            pkey_tuple = tuple(map(tuple, panel))
            if precomputed_splice is not None:
                s_path_set, s_table = precomputed_splice
                if pkey_tuple == s_path_set:
                    splice_table = s_table
                elif k_panel == len(s_path_set) and tuple(sorted(set(pkey_tuple))) == s_path_set:
                    pos_of = {p: idx for idx, p in enumerate(s_path_set)}
                    remapped = np.full((s_table.shape[0], k_panel * (k_panel - 1) // 2), -np.inf, dtype=np.float64)
                    for f in range(k_panel):
                        pf = pos_of[pkey_tuple[f]]
                        for g in range(f + 1, k_panel):
                            if wanted is not None and not (wanted[f] or wanted[g]):
                                continue
                            pg = pos_of[pkey_tuple[g]]
                            a, b = (pf, pg) if pf < pg else (pg, pf)
                            remapped[:, pair_column(k_panel, f, g)] = s_table[:, pair_column(k_panel, a, b)]
                    splice_table = remapped
            if splice_table is None:
                g_last = (
                    np.ascontiguousarray(forwards.scores, dtype=np.float64)
                    if forwards.total_bins > 0
                    else None
                )
                # Deduplicate identical wanted rows (e.g. pass-0 duplicate-seed P + [P[seed]]):
                # splice(first, g) == splice(dup, g) identically, halving pass-0 splice_totals work.
                dup_map: list[tuple[int, int]] = []
                eff_wanted = wanted
                if wanted is not None:
                    first_of: dict[Path, int] = {}
                    dedup_w = wanted.copy()
                    for idx_r, p in enumerate(pkey_tuple):
                        if not wanted[idx_r]:
                            continue
                        prev_i = first_of.get(p)
                        if prev_i is not None:
                            dedup_w[idx_r] = False
                            dup_map.append((prev_i, idx_r))
                        else:
                            first_of[p] = idx_r
                    if dup_map:
                        eff_wanted = dedup_w
                splice_table = splice_totals(self.layout, rows, self.penalty, g_last=g_last, wanted=eff_wanted)
                if dup_map:
                    splice_table = splice_table.copy()
                    for src_f, dst_f in dup_map:
                        for g in range(k_panel):
                            if g == src_f or g == dst_f:
                                continue
                            a0, b0 = (src_f, g) if src_f < g else (g, src_f)
                            a1, b1 = (dst_f, g) if dst_f < g else (g, dst_f)
                            splice_table[:, pair_column(k_panel, a1, b1)] = splice_table[
                                :, pair_column(k_panel, a0, b0)
                            ]
                splice_work["tables"] += 1
        bounds, sample_bounds = lower_bounds(
            moves,
            forwards,
            panel_ll,
            self.rows,
            self.block_offsets,
            replaced=slots,
            splice_totals=splice_table,
            include_flat=slots is None,
            max_birth_bytes=getattr(self, "birth_cache_bytes", None),
        )
        # A seed refit moves the seed and its copy freely (no novelty rule for any path while the
        # copies separate); its panel is settled by the count rule afterwards.
        exempt = frozenset() if slots is None else frozenset(range(len(panel)))
        checker = _AdmissibilityChecker(panel, exempt)
        if slots is not None:
            replacing = moves.kind == REPLACE
            bounds[replacing & ~np.isin(moves.first_removed, list(slots))] = np.inf
        elif len(panel) > 0:
            uncovered = ~np.any(forwards.uses, axis=0)  # rows no sample's best path needs
            if np.any(uncovered):
                threshold, bound_eps = improvement_cutoff(-2.0 * panel_ll)
                single_row = (moves.second_removed < 0) & (moves.first_removed >= 0)
                flat_uncovered = single_row & (bounds > -threshold + bound_eps)
                if np.any(flat_uncovered):
                    idx = np.flatnonzero(flat_uncovered)
                    bounds[idx[uncovered[moves.first_removed[idx]]]] = np.inf
            pool_moves = moves.pool_moves
            if pool_moves > 0 and moves.pool_slots is None:
                # Pre-screen inadmissible replace(f, c) moves before sorting survivors: for c not in P,
                # (P \ {f}) U {c} gives c a private cell iff c has a count-0 cell (valid for all f) or
                # hits a count-1 cell uniquely owned by f (valid only for those f).
                pool_paths = moves.pool_paths
                n_pool = len(pool_paths)
                k = len(panel)
                shift = 1 if moves.pool_births else 0
                pool_view = bounds[:pool_moves].reshape(n_pool, k + shift)
                if checker.base_dups >= 2:
                    pool_view[:, shift:] = np.inf
                else:
                    if checker.base_dups == 1:
                        non_dup = np.fromiter(
                            (checker.path_counts[p] < 2 for p in checker.old), dtype=np.bool_, count=k
                        )
                        pool_view[:, shift + np.flatnonzero(non_dup)] = np.inf
                    has_new = np.zeros(n_pool, dtype=np.bool_)
                    owner_tables: list[np.ndarray] = []
                    for b in range(self.blocks):
                        col_p = rows[:, b]
                        col_c = pool_paths[:, b]
                        dim = int(max(col_p.max(), col_c.max())) + 1
                        cnt = np.bincount(col_p, minlength=dim)
                        owner = np.full(dim, -1, dtype=np.int64)
                        owner[col_p] = np.arange(k, dtype=np.int64)
                        owner[cnt != 1] = -1
                        has_new |= cnt[col_c] == 0
                        owner_tables.append(owner)
                    need = np.flatnonzero(~has_new)
                    for start in range(0, len(need), 65536):
                        chunk = need[start : start + 65536]
                        saved_parts = []
                        for b in range(self.blocks):
                            ow = owner_tables[b][pool_paths[chunk, b]]
                            valid = np.flatnonzero(ow >= 0)
                            if len(valid):
                                rows_v = chunk[valid]
                                cols_v = shift + ow[valid]
                                saved_parts.append((rows_v, cols_v, pool_view[rows_v, cols_v].copy()))
                        pool_view[chunk, shift:] = np.inf
                        for rows_v, cols_v, vals_v in saved_parts:
                            pool_view[rows_v, cols_v] = vals_v
        combined = self.candidates if not pool_offset else self.candidates + list(pool)
        sparse = dict(scores=0, samples=0)

        scored_changes = []

        def exact_move(trial, move):
            result = _exact_move(trial, move)
            if key is not None:
                scored_changes.append(result[1][0] - panel_ll)
            return result

        def _exact_move(trial, move):
            if moves.kind[move] == SPLICE:
                _, first, second, boundary, _ = moves.canonical[move]
                column = pair_column(len(panel), int(first), int(second))
                assert splice_table is not None
                trial_ll = float(splice_table[int(boundary) - 1, column])
                splice_work["scores"] += 1
                return -2.0 * trial_ll, (trial_ll, None, "splice")
            # A survivor replacing one path is scored exactly per sample where its bound exceeds
            # V_s(P minus f) (PanelForwards.replacement_scores); other moves by the full score.
            diff = _single_replacement(panel, trial)
            canonical = tie_rules.sort_panel(trial)
            if diff is None:
                return self._exact(canonical)
            removed_path, added_path = diff
            # Track the move's explicit replaced slot so duplicate-seed refit Pass 0 (where
            # panel[seed] == panel[K]) reuses precomputed sample_bounds for slot-K moves instead
            # of falling back to panel.index(removed_path) == seed != K.
            move_row = replaced_row(moves, move)
            row = move_row if move_row is not None and panel[move_row] == removed_path else panel.index(removed_path)
            shared = None
            has_live = refit_scores is not None and hasattr(refit_scores, "get_live")
            if refit_scores is not None:
                shared = (tuple(sorted(path for i, path in enumerate(panel) if i != row)), added_path)
                with self.tie_lock:
                    found = refit_scores.get_live(shared) if has_live else refit_scores.get(shared)
                if found is not None:
                    return found
            self.claim()
            # The bound's original slot is useful only for the same unique replacement.
            bound = sample_bounds.get(move) if move_row == row else None
            values, scored_samples = forwards.replacement_scores(
                row, self.rows([added_path])[0], self.rows(canonical), forwards.removal_scores([row]), bound
            )
            sparse["scores"] += 1
            sparse["samples"] += scored_samples
            trial_ll = float(values.sum())
            result = -2.0 * trial_ll, (trial_ll, values)
            if shared is not None:
                with self.tie_lock:
                    if has_live:
                        result = refit_scores.set_live(shared, result)
                    else:
                        existing = refit_scores.get(shared)
                        if existing is None:
                            refit_scores[shared] = result
                        else:
                            result = existing
            return result

        q_ll = self._quantum(panel_ll)
        flat = {}

        def observe(trial, exact_score, payload):
            trial_ll = -0.5 * exact_score
            if abs(trial_ll - panel_ll) <= ties.WIDE_CLASS_QUANTA * q_ll:
                flat[tie_rules.panel_key(trial)] = (float(trial_ll), key)

        def choose(entries):
            # Changes are in units of the join score -2 LL: the class value is the LL gain.
            return self.class_winner(
                "assembly.join_tier2",
                entries,
                lambda entry: -0.5 * entry[0],
                lambda entry: tie_rules.panel_key(entry[3]),
                census_key=key,
                scale=panel_ll,
                link=lambda entry: self.panel_link(entry[3]),
                panel=lambda entry: entry[3],
            )

        log_k = math.ceil(math.log2(max(2, len(panel))))
        # Seed refits (slots is not None) run up to O(log K) passes over K active seeds; keep per-pass
        # exact scoring O(1) so total refit_seeds work stays O(N m K^3 log K) rather than O(N m K^3 log^2 K).
        max_scores = (
            _CERTIFY_MAX_SCORES_BASE
            if slots is not None
            else _CERTIFY_MAX_SCORES_BASE + _CERTIFY_MAX_SCORES_LOG * log_k
        )
        max_flat_scores = _CERTIFY_MAX_FLAT_BASE + _CERTIFY_MAX_FLAT_LOG * log_k
        caps: dict[str, bool] = {}
        best_move, survivors, exact_scores = best_improvement(
            bounds,
            moves.canonical,
            lambda move: _materialize(moves.description(move), panel, combined),
            exact_move,
            -2.0 * panel_ll,
            signature=lambda trial: tuple(sorted(trial)),
            admissible=checker.check,
            reach=2.0 * (ties.WIDE_CLASS_QUANTA + 1.0) * q_ll,
            choose=choose,
            observe=observe if slots is None else None,
            max_scores=max_scores,
            max_flat_scores=max_flat_scores,
            caps=caps,
        )
        if best_move is not None and len(best_move[4]) == 3 and best_move[4][2] == "splice":
            # Prefix/suffix scores rank all exchanges cheaply. Count support needs a
            # consistent forward-scored baseline: tiny cancellation noise at zero
            # otherwise perturbs bootstrap count-rule margins. Score only this
            # selected panel before any continuation, including duplicate-seed fits.
            # The local payload tag survives a duplicate move replacing its witness.
            score, payload = self._exact(tie_rules.sort_panel(best_move[3]))
            best_move = (score + 2.0 * panel_ll, *best_move[1:4], payload)
        plateau_capped = bool(caps.get("flat"))
        if best_move is None and slots is None and flat:
            # Keep only known flat neighbors, bounded to O(log K) entries (symmetric selection on overflow).
            max_plateau = max(128, 2 * max_flat_scores)
            merged_flat = {**self._plateau_candidates, **flat}
            if len(merged_flat) <= max_plateau:
                self._plateau_candidates = merged_flat
            else:
                kept_keys, truncated = bounded_family_panels(sorted(merged_flat), cap=max_plateau)
                self._plateau_candidates = {pkey: merged_flat[pkey] for pkey in kept_keys}
                plateau_capped = plateau_capped or truncated
            self._state_gen["_plateau_candidates"] = self._state_gen.get("_plateau_candidates", 0) + 1
        if scored_changes:
            self._census(
                "assembly.join_improve",
                f"{key}/t2",
                [_improvement_distance(panel_ll + gain, panel_ll) for gain in scored_changes],
            )
        record = dict(
            panel_size=len(panel),
            pool=len(combined),
            pool_paths_tested=added,
            neighbourhood=moves.counts(),
            moves=len(moves),
            survivors=int(survivors),
            exact_scores=int(exact_scores),
            sparse_exact_scores=sparse["scores"],
            sparse_exact_samples=sparse["samples"],
            splice_exact_scores=splice_work["scores"],
            splice_tables=splice_work["tables"],
            observed_plateau_neighbours=len(flat) if best_move is None else 0,
            recomputed_exclusions_per_sample=float(forwards.recomputed_per_sample),
            accepted=None if best_move is None else str(moves.description(best_move[2])),
            accepted_likelihood_change=(None if best_move is None else -0.5 * float(best_move[0])),
        )
        if caps.get("scores"):
            record["survivor_cap_reached"] = True
        if plateau_capped:
            record["plateau_cap_reached"] = True
        return best_move, record, forwards

    # -- tier 1 ----------------------------------------------------------------------------------

    def _proposal_scores(self, panel, trial, wanted=None):
        """Exact per-sample scores of a tier-1 proposal: one that replaces one path is scored per
        sample where its two-region bound exceeds V_s(P minus f) (sparse; returns (scores, True));
        others in full (returns (scores, False))."""
        # A one-path replacement is identified by multiset difference, independent of slots.
        # A suffix exchange can have the same target as a local edit after row permutation.
        diff = _single_replacement(panel, trial)
        if diff is None:
            return self._score(tie_rules.sort_panel(trial)), False
        removed_path, added_path = diff
        founder = panel.index(removed_path)
        panel_tuple = tuple(panel)
        if (
            self.sweep_forwards is None
            or self.sweep_forwards[0] != panel_tuple
            or not self.sweep_forwards[1].wanted[founder]
        ):
            forwards = self.panel_forwards(panel, wanted=wanted)
            self.sweep_forwards = (panel_tuple, forwards)
        self.claim()
        forwards = self.sweep_forwards[1]
        values, _ = forwards.replacement_scores(
            founder, self.rows([added_path])[0], self.rows(tie_rules.sort_panel(trial)), forwards.removal_scores([founder])
        )
        return values, True

    def _painted_proposals(self, panel, local, eligible):
        """Reduce exact posterior fields over sample tiles before selecting permutations."""
        k = len(panel)
        blocks = self.blocks
        candidate_array = self.candidate_array
        proposals: dict[str, Any] = {kind: [] for kind in ("replace", "local", "onesided", "splice", "cycle")}
        offsets = self.layout.offsets
        fields = [np.zeros((k, int(self.layout.founders[b]))) for b in range(blocks)]
        corrections = [np.zeros((k, k)) for _ in range(blocks)]
        cached = None
        for samples, painted in self._paint_tiles(panel, self.penalty):
            for b in range(blocks):
                unary, pair = conditional_fields(
                    self.layout.block(b)[samples], painted[:, offsets[b] : offsets[b + 1]],
                    local[:, b], k, int(self.layout.founders[b]),
                )
                fields[b] += unary
                corrections[b] += pair
            if len(painted) == self.layout.samples:
                cached = [(samples, painted)]
            del painted
        gains = np.zeros((k, len(self.candidates)))
        for b in range(blocks):
            gains += fields[b][:, candidate_array[:, b]]
        proposals["replace"] = replacement_candidates(gains, eligible)
        proposals["local"] = local_candidates(fields, local)
        local_screened = len(proposals["local"])
        preference = np.zeros((k, k))
        pair_gain = np.zeros((k, k))
        # Larger cycles depend on the pooled fields. Stage their distinct
        # block changes for at most one additional posterior pass.
        cycle_tasks = []
        deltas: dict[tuple[int, tuple[int, ...]], float] = {}
        ident = np.arange(k)
        for boundary in range(blocks - 1, 0, -1):
            preference += fields[boundary][:, local[:, boundary]]
            pair_gain += corrections[boundary]
            proposals["onesided"].extend(
                boundary_proposals(preference, boundary, None, "onesided", reverse=self.tie_settings.reverse)
            )
            delta = preference + preference.T + pair_gain
            proposals["splice"].extend(
                boundary_proposals(delta, boundary, None, "splice", reverse=self.tie_settings.reverse)
            )
            for permutation in cycle_permutations(preference):
                moved = np.flatnonzero(permutation != ident)
                if len(moved) == 0:
                    continue
                perm_tuple = tuple(map(int, permutation))
                if len(moved) == 2:
                    # Pure 2-cycle swap (i <-> j): exact algebraic identity with splice delta[i, j].
                    gain = float(delta[int(moved[0]), int(moved[1])])
                    proposals["cycle"].append((gain, ("cycle", boundary, perm_tuple)))
                else:
                    keys = []
                    for b in range(boundary, blocks):
                        if not np.array_equal(local[:, b], local[permutation, b]):
                            key = (b, perm_tuple)
                            keys.append(key)
                            deltas[key] = 0.0
                    cycle_tasks.append((boundary, perm_tuple, keys))
        if deltas:
            tiles = cached if cached is not None else self._paint_tiles(panel, self.penalty)
            for samples, painted in tiles:
                for key in deltas:
                    b, perm_tuple = key
                    deltas[key] += float(fixed_paint_delta(
                        self.layout.block(b)[samples], painted[:, offsets[b] : offsets[b + 1]],
                        local[:, b], local[list(perm_tuple), b], k,
                    ))
                del painted
        for boundary, perm_tuple, keys in cycle_tasks:
            gain = sum(deltas[key] for key in keys)
            proposals["cycle"].append((float(gain), ("cycle", boundary, perm_tuple)))
        return proposals, local_screened

    def _exploratory_proposals(self, panel):
        """Pool all posterior boundary votes at the exploratory switch price."""
        k = len(panel)
        blocks = self.blocks
        offsets = self.layout.offsets
        proposals: dict[str, Any] = {"switch_splice": [], "switch_cycle": []}
        totals = np.zeros((blocks, k, k))
        for _, painted in self._paint_tiles(panel, EXPLORATORY_PENALTY_FRACTION * self.base_penalty):
            for boundary in range(1, blocks):
                totals[boundary] += boundary_vote_matrix(painted, int(offsets[boundary]), k)
            del painted
        for boundary in range(blocks - 1, 0, -1):
            votes = totals[boundary]
            switch_gain = votes + votes.T - np.diag(votes)[:, None] - np.diag(votes)[None, :]
            proposals["switch_splice"].extend(
                boundary_proposals(switch_gain, boundary, None, "splice", reverse=self.tie_settings.reverse)
            )
            # Both tie conventions of the greedy permutation (an order-invariant union).
            for permutation in greedy_permutations(votes):
                if np.any(permutation != np.arange(k)):
                    gain = float(votes[np.arange(k), permutation].sum() - np.trace(votes))
                    proposals["switch_cycle"].append((gain, ("cycle", boundary, tuple(map(int, permutation)))))
        return proposals

    def _truncate_proxy(self, decision_kind, items, values, contents, quota):
        """Tie-class truncate a sequence of proxy-scored items to ``quota`` (whole cut class, <= 2q)."""
        scale = max(abs(v) for v in values)
        quantum = ties.quantum("join_proxy", scale)
        result = ties.tie_classes(
            values,
            quantum,
            content=contents,
            descending=True,
            reverse=self.tie_settings.reverse,
        )
        ties.add_decision(
            self.tie_counter,
            decision_kind,
            result,
            values,
            quantum,
            ties.motion("join_proxy", scale),
            descending=True,
            cut=quota,
        )
        order_idx = np.asarray(result.order, dtype=np.int64)
        kept_idx = truncate_tier1_order(
            np.asarray(values, dtype=np.float64),
            order_idx,
            np.asarray(result.classes, dtype=np.int64)[order_idx],
            quota,
            quantum,
        )
        return [items[int(i)] for i in kept_idx]

    def _tier1_sweep(self, panel, panel_scores, panel_ll):
        """One bounded sweep at ``panel``: the best improving admissible move among the top
        proposals of every same-count kind. Returns (best or None, record)."""
        k = len(panel)
        blocks = self.blocks
        config = self.config
        quota = config.full_scores_per_kind

        sparse_scores = 0
        candidates = self.candidates
        candidate_array = self.candidate_array
        local = np.asarray(panel, dtype=np.int64)
        panel_set = set(panel)
        proposals = {kind: [] for kind in SAME_COUNT_KINDS}
        eligible = np.asarray([c for c, path in enumerate(candidates) if path not in panel_set], dtype=np.int64)
        proposal_counts = {}
        eligible_mask = np.zeros(len(candidates), dtype=bool)
        eligible_mask[eligible] = True
        self.claim()
        novelty, novelty_scored = candidate_novelty(
            local, candidate_array, self.penalty, panel_scores, eligible_mask, workspace=self.candidate_workspace
        )
        self._sweeps_run += 1
        sweep_key = f"s{self._sweeps_run}"
        # Novel candidates: novelty beyond the band at its exact zero (a rounding-level positive novelty,
        # equal scores reached by another summation order, is no novelty; band = the join_proxy floor),
        # in tie-class order of their novelty (content: the candidate path), the class the budget cuts
        # kept whole (at most twice the budget).
        band = ties.quantum("join_proxy")
        # Operand replays observe the comprehension line events; keep these boundaries explicit.
        # fmt: off
        novel_items = [c for c in np.flatnonzero(eligible_mask).tolist()
                       if candidates[c] not in panel_set and novelty[c] > band]
        # fmt: on
        census_on = self.label is not None and ties.census_enabled(sink=self.tie_settings.census)
        elig_nov = novelty[eligible_mask]
        if census_on:
            near = sorted(float(v) for v in elig_nov[(elig_nov > 0.0) & (elig_nov <= 1e3 * band)].tolist())
            in_band = bool(near and near[0] <= band)
        else:
            near = []
            in_band = bool(np.any((elig_nov > 0.0) & (elig_nov <= band)))
        with self.tie_lock:
            # The band at the exact zero of a non-novel candidate's novelty (symmetric candidates have exactly zero
            # novelty).
            self.tie_counter.note("assembly.join_novelty.band", inside_tie=in_band)
        if near:
            self._census("assembly.join_novelty.band", f"{sweep_key}", near[:16])
        novel = []
        if novel_items:
            values = [float(novelty[c]) for c in novel_items]
            novel = self._truncate_proxy(
                "assembly.join_novelty", novel_items, values, [candidates[c] for c in novel_items], quota
            )
            if census_on:
                self._census(
                    "assembly.join_novelty", f"{sweep_key}", sorted(-float(novelty[c]) for c in novel_items)[: 4 * quota]
                )
        for c in novel:
            similarity = np.mean(local == candidate_array[c], axis=1)
            # the two most similar founders, with every founder tied with the second (an order-invariant set)
            if len(similarity) > 2:
                second = np.sort(similarity)[::-1][1]
                ranked = [int(f) for f in np.flatnonzero(similarity >= second)]
            else:
                ranked = list(range(len(similarity)))
            for founder in ranked:
                proposals["novel_replace"].append(
                    (float(novelty[c] * (0.5 + similarity[founder])), ("replace", int(founder), int(c)))
                )
        self.claim()
        static_gains = static_replacement_gains(
            local,
            candidate_array,
            totals=self.static_totals,
            workspace=self.candidate_workspace,
            flat_totals=self._static_flat,
        )
        wide_quota = 2 * quota
        proposals["static_replace"] = replacement_candidates(static_gains, eligible)
        proposal_counts["replace"] = proposal_counts["static_replace"] = k * len(eligible)
        proposal_counts["onesided"] = (blocks - 1) * k * (k - 1)
        proposal_counts["splice"] = (blocks - 1) * k * (k - 1) // 2
        proposal_counts["switch_splice"] = proposal_counts["splice"]
        # Each posterior integrates over both traceback conventions.
        merged: dict[str, Any] = {}

        def _merge_generated(generated):
            for kind, items in generated.items():
                if isinstance(items, ScoredEdits):
                    if kind in merged:
                        merged[kind].merge(items)
                    else:
                        merged[kind] = items
                    continue
                bucket = merged.setdefault(kind, {})
                for gain, description in items:
                    if description not in bucket or gain > bucket[description]:
                        bucket[description] = gain

        generated, local_screened = self._painted_proposals(panel, local, eligible)
        proposal_counts["local"] = local_screened
        _merge_generated(generated)
        _merge_generated(self._exploratory_proposals(panel))
        for kind, bucket in merged.items():
            if isinstance(bucket, ScoredEdits):
                proposals[kind] = bucket
            else:
                proposals[kind].extend((gain, description) for description, gain in bucket.items())
        start_evaluations = self.evaluations
        best = None
        evaluated = []
        evaluated_by_kind = {}
        inadmissible = 0
        boundary_acceptances = []
        targets = {}
        current_signature = tuple(sorted(panel))
        checker = _AdmissibilityChecker(panel)
        improving_trials = []
        threshold_distances = []
        for kind, items in proposals.items():
            # The top q proposals of the kind before de-duplication: tie classes of their proxy gains
            # (content: the edit description, slots and pool indices being content ranks), the class
            # the budget cuts kept whole (at most 2q).
            ranked = []
            if isinstance(items, ScoredEdits):
                ranked = items.ranked(quota, self.tie_counter, reverse=self.tie_settings.reverse)
                if len(items) > quota and self.label is not None and ties.census_enabled(sink=self.tie_settings.census):
                    neg = -items.scores
                    if len(neg) > wide_quota:
                        top = np.partition(neg, wide_quota - 1)[:wide_quota]
                        top.sort()
                    else:
                        top = np.sort(neg)
                    self._census("assembly.join_proposals", f"{sweep_key}/{kind}", top.tolist())
            elif items:
                values = [float(item[0]) for item in items]
                ranked = self._truncate_proxy(
                    "assembly.join_proposals", items, values, [item[1] for item in items], quota
                )
                if census_on and len(items) > quota:
                    self._census(
                        "assembly.join_proposals",
                        f"{sweep_key}/{kind}",
                        sorted(-float(item[0]) for item in items)[:wide_quota],
                    )
            evaluated_by_kind[kind] = 0
            for proposal_rank, (gain, description) in enumerate(ranked, 1):
                trial = _materialize(description, panel, candidates)
                signature = tuple(sorted(trial))
                if signature == current_signature:
                    continue
                if not checker.check(trial):
                    inadmissible += 1
                    continue
                # Admissibility belongs to the edit witness. One inadmissible representation
                # must not suppress a different admissible route to the identical target.
                targets.setdefault(signature, []).append((kind, proposal_rank, gain, description, trial))
        tier1_wanted = np.zeros(k, dtype=np.bool_)
        for signature in targets:
            diff = _single_replacement(panel, signature)
            if diff is not None:
                tier1_wanted[panel.index(diff[0])] = True
        for signature, witnesses in sorted(targets.items()):
            # The descriptor names a witness, not the target's biological identity. Choose it
            # consistently for diagnostics; score the canonical target independent of the witness.
            kind, proposal_rank, gain, description, trial = min(witnesses, key=lambda w: w[3])
            trial_scores, sparse = self._proposal_scores(panel, list(signature), wanted=tier1_wanted)
            sparse_scores += sparse
            trial_ll = float(trial_scores.sum())
            evaluated_by_kind[kind] += 1
            evaluated.append((float(trial_ll), str(description)))
            improving = _improves(trial_ll, panel_ll)
            threshold_distances.append(_improvement_distance(trial_ll, panel_ll))
            if improving:
                boundary_acceptances.extend(w[0] for w in witnesses if w[1] == quota)
                improving_trials.append((trial_ll, trial, description, gain, trial_scores, signature))
        # The winner: tie classes of the improving trials' log likelihoods, their content (sorted
        # paths) inside a class.
        if improving_trials:
            best = self.class_winner(
                "assembly.join_tier1",
                improving_trials,
                lambda item: item[0],
                lambda item: item[5],
                census_key=f"{sweep_key}/winner",
                scale=panel_ll,
                link=lambda item: self.panel_link(item[1]),
                panel=lambda item: item[1],
            )[:5]
        if threshold_distances:
            # Valley census of the improvement threshold (a continuous threshold: the distances of the
            # evaluated trials' gains to it, in nats; positive = improving).
            self._census("assembly.join_improve", f"{sweep_key}/t1", threshold_distances)
        leading = sorted([(float(panel_ll), "current panel"), *evaluated], reverse=True)[:2]
        record = dict(
            panel_size=k,
            candidate_pool=len(candidates),
            proposals={kind: proposal_counts.get(kind, len(items)) for kind, items in proposals.items()},
            full_scores=self.evaluations - start_evaluations,
            sparse_scores=sparse_scores,
            novelty_scored=novelty_scored,
            likelihood=float(panel_ll),
            accepted=None if best is None else str(best[2]),
            full_scores_per_kind=quota,
            evaluated_by_kind=evaluated_by_kind,
            inadmissible=inadmissible,
            truncated_kinds=[
                kind for kind, items in proposals.items() if proposal_counts.get(kind, len(items)) > quota
            ],
            improving_at_budget_boundary=boundary_acceptances,
            leading_evaluated_alternatives=leading,
            scope="this sweep only; proxy-truncated and ungenerated edits are untested",
        )
        return best, record

    # -- the count step ---------------------------------------------------------------------------

    # -- the search --------------------------------------------------------------------------------

    def minimum_switch_count(self, panel=None) -> int:
        """Exact minimum switches of a requested finalist, cached on its canonical panel."""
        key = tie_rules.panel_key(self.selected if panel is None else panel)
        with self.tie_lock:
            found = self._switch_counts.get(key)
        if found is None:
            self.claim()
            found = int(
                objective.minimum_switches(*self.layout.arrays(), self.rows(key), self.penalty, self.samples).sum()
            )
            with self.tie_lock:
                self._switch_counts.pop(key, None)
                self._switch_counts[key] = found
                while len(self._switch_counts) > _SWITCH_COUNTS_KEPT:
                    self._switch_counts.pop(next(iter(self._switch_counts)))
        return found

    def _continue_terminal_family(self) -> bool:
        """Choose an observed flat neighbor, then run its ordinary continuation.

        The current panel has passed this history's count and saturation checks.
        Earlier certificates in the same uninterrupted flat episode are not
        revisited: their stay-here choice is already an earlier replay leaf. A
        genuine accepted move resets the episode, so its new count/history state
        is not mistaken for an already certified flat continuation.
        """
        if not self._plateau_candidates:
            return False
        from .alternatives import observed_plateau_family

        family = observed_plateau_family(
            self.selected,
            self.likelihood,
            self._plateau_candidates,
            linkage=self.linkage,
            tie_settings=self.tie_settings,
        )
        if family is None:
            return False

        nominal = tie_rules.panel_key(self.selected)
        panels = family["panels"]
        eligible = [panel for panel in panels if panel == nominal or panel not in self._plateau_certified]
        eligible_set = set(eligible)
        excluded = [panel for panel in panels if panel not in eligible_set]
        if nominal not in self._plateau_certified:
            self._plateau_certified.add(nominal)
            self._note_state_add("_plateau_certified", nominal)
        if len(eligible) < 2:
            # Every alternative is covered by an earlier source choice. Do not
            # create A->B->A replay cycles or erase those source families.
            self.events.append(
                dict(
                    stage="terminal_cycle_covered",
                    panel=nominal,
                    observed_panels=panels,
                    cycle_excluded_panels=excluded,
                )
            )
            return False
        self._terminal_choices += 1
        source = f"terminal_certification/{self._terminal_choices}"
        val_by_panel: dict[PanelKey, float] = {}
        for idx, panel in enumerate(panels):
            val_by_panel.setdefault(panel, family["values"][idx])
        values = [val_by_panel[panel] for panel in eligible]
        selected = eligible[self.prefer_panels(family["reason"], eligible, values, source)]
        # The replay event omits already certified predecessors solely to prevent
        # flat cycles. The release record retains the COMPLETE observed family;
        # its eligible identity is consumed only when the whole tree completes.
        record = self.release_families[-1]
        record.update(
            family,
            source_decision=source,
            replay_panels=eligible,
            cycle_excluded_panels=excluded,
            minimum_switches=[self.minimum_switch_count(panel) for panel in panels],
            selected_panel=selected,
        )
        self.events.append(
            dict(
                stage="terminal_choice",
                source_decision=source,
                observed_panels=len(panels),
                replay_choices=len(eligible),
                cycle_excluded=len(excluded),
                continued=selected != nominal,
                representative_prior=record["representative_prior"],
                minimum_switches=record["minimum_switches"],
            )
        )
        if selected == nominal:
            return False
        visited = self._plateau_certified
        visited_cache = self._state_cache.get("_plateau_certified")
        # This is a branch transition, not an improving move or count decision.
        # Reuse ordinary born-tag inheritance; keep count states, freeze flags,
        # accepted-change counters and all loop/backstop/quota state intact.
        scores = self._score(selected)
        apply_same_count(self, selected, scores)
        self._plateau_certified = visited
        if visited_cache is not None and visited_cache[0] is visited:
            self._state_cache["_plateau_certified"] = visited_cache
        return True

    def run(self, *, report_switches=False) -> JoinOutcome:
        """Search to a certified panel; optionally report the exact finalist switch prior."""
        outcome = self._search()
        if report_switches:
            # The outcome's panel: a merged replay's own panel is the one it held at the merge.
            outcome = replace(outcome, minimum_switches=self.minimum_switch_count(outcome.paths))
        return outcome

    def _search(self) -> JoinOutcome:
        config = self.config
        saved = None if self.progress is None else self.progress.take("search")
        enter_loop = True
        final_forwards = None
        if saved is not None:
            loop = self._restore(saved)
            resumed = True
        elif self._restore_terminal is not None:
            loop, t2_capped, stall_capped = self._apply_terminal_snapshot(self._restore_terminal)
            self._restore_terminal = None
            resumed = False
            if not self._continue_terminal_family():
                if t2_capped or stall_capped or loop.backstop_reached:
                    loop.backstop_reached = True
                else:
                    loop.certified = True
                final_forwards = self.panel_forwards(self.selected)
                enter_loop = False
        else:
            loop = _Loop(
                quota=config.paths_per_endpoint,
                ladder_top=config.paths_per_endpoint * 2**POOL_QUOTA_DOUBLINGS,
                quota_backstop=config.paths_per_endpoint * 2**POOL_EXTENDED_DOUBLINGS,
                largest_pool=len(self.candidates),
            )
            resumed = False
        # A resumed search re-enters the loop at the boundary its snapshot was taken at, past that boundary's merge
        # check (the snapshot holds its effect) and its own snapshot.
        while enter_loop:
            # A sweep boundary: the rest of the search reads only the state STATE_FIELDS and loop hold (AJ29).
            if not resumed:
                if self.merge is not None:
                    merged = self.merge.boundary(self, loop)
                    if merged is not None:
                        return merged
                if self.progress is not None:
                    self.progress.boundary("search", lambda: self._snapshot(loop))
            resumed = False
            # Bound cumulative sweeps across all phases (O(log K)) so count moves, post-backstop deaths,
            # and saturation rungs cannot compound into O(K^2) outer Tier-2 passes.
            if loop.sweeps >= self.sweep_backstop:
                loop.backstop_reached = True
                break
            best, record = self._tier1_sweep(self.selected, self.baseline_scores, self.likelihood)
            record.update(sweep=loop.tier1_sweeps + 1)
            self.events.append(record)
            loop.tier1_sweeps += 1
            loop.sweeps += 1
            loop.phase_sweeps += 1
            if best is not None:
                apply_same_count(self, best[1], best[4])
                continue
            # A tier-1 stall: count decisions first (re-certification only once they are quiescent).
            stall_forwards = self.panel_forwards(self.selected)
            events_before = len(self.events)
            ll_before = self.likelihood
            if count_step(self, stall_forwards):
                if _saw_count_cap(self.events, events_before, self.likelihood, ll_before):
                    loop.backstop_reached = True
                loop.phase_sweeps = 0
                continue
            stall_trap = _saw_birth_trap(self.events, events_before)
            stall_capped = _saw_count_cap(self.events, events_before, self.likelihood)
            # Tier 2 at the stall, on C0 plus the beam with the panel's multiplicity.
            pool_before = len(self.candidates)
            pool = self._extension_pool(loop.quota, self.selected)
            # A fresh list with identical ordered content adds no count evidence.
            if pool != self.candidates:
                old_set = set(self.candidates)
                added_paths = [path for path in pool if path not in old_set]
                self._set_pool(pool)
                loop.largest_pool = max(loop.largest_pool, len(self.candidates))
                # The pool grew: test only newly added paths for birth (deaths already ran on this panel).
                if added_paths:
                    events_before = len(self.events)
                    ll_before = self.likelihood
                    if count_step(self, stall_forwards, pool=added_paths):
                        if _saw_count_cap(self.events, events_before, self.likelihood, ll_before):
                            loop.backstop_reached = True
                        loop.phase_sweeps = 0
                        continue
                    stall_trap = stall_trap or _saw_birth_trap(self.events, events_before)
                    stall_capped = stall_capped or _saw_count_cap(self.events, events_before, self.likelihood)
            loop.tier2_passes += 1
            best_move, record, forwards = self.certify(
                self.selected, self.candidates, 0, True, self.capacity, key=f"t2/{loop.tier2_passes}"
            )
            record.update(
                tier=2,
                tier2_pass=loop.tier2_passes,
                quota=loop.quota,
                pool_before=pool_before,
            )
            self.events.append(record)
            if best_move is not None:
                loop.tier2_accepted += 1
                loop.sweeps += 1
                loop.phase_sweeps += 1
                apply_same_count(self, best_move[3], best_move[4][1])
                continue
            t2_capped = bool(record.get("survivor_cap_reached"))
            # Same-count certified and count-quiescent: duplicate-seed births only if the stall's
            # prior birth pass saw trap indicators (skip redundant deaths/birth on unchanged panel).
            if stall_trap and not self.births_frozen:
                if loop.seed_steps < SEED_STEP_BACKSTOP:
                    loop.seed_steps += 1
                    events_before = len(self.events)
                    ll_before = self.likelihood
                    if seed_step(self):
                        if _saw_count_cap(self.events, events_before, self.likelihood, ll_before):
                            loop.backstop_reached = True
                        loop.phase_sweeps = 0
                        continue
                    stall_capped = stall_capped or _saw_count_cap(self.events, events_before, self.likelihood)
                else:
                    stall_capped = True
                    self.events.append(
                        dict(
                            stage="seed_step_backstop",
                            seed_steps=loop.seed_steps,
                            panel_size=len(self.selected),
                        )
                    )
            # Pool saturation: certify only when no doubled quota up to the ladder top adds an
            # improving replacement or accepted birth. The top is 256 for every join; once a
            # move was accepted at the 256 rung (the quota reached it) the ladder climbs on to
            # the backstop.
            if loop.quota >= loop.ladder_top:
                loop.ladder_top = loop.quota_backstop
            if 2 * loop.quota > loop.ladder_top:
                loop.pool_backstop = True
                final_forwards = forwards
                break
            checked = set(self.candidates)
            level = loop.quota
            accepted = False
            while not accepted and 2 * level <= loop.ladder_top:
                level *= 2
                loop.saturation_steps += 1
                doubled = [path for path in self._extension_pool(level, self.selected) if path not in checked]
                best_move, record, level_forwards = self.certify(
                    self.selected,
                    doubled,
                    len(self.candidates),
                    False,
                    len(self.candidates) + len(doubled),
                    key=f"sat{loop.saturation_steps}",
                )
                checked.update(doubled)
                record.update(
                    stage="pool_saturation",
                    quota=loop.quota,
                    tested_quota=level,
                    new_paths=len(doubled),
                )
                self.events.append(record)
                if best_move is not None:
                    apply_same_count(self, best_move[3], best_move[4][1])
                    accepted = True
                elif doubled:
                    events_before = len(self.events)
                    ll_before = self.likelihood
                    if count_step(self, level_forwards, pool=doubled):
                        if _saw_count_cap(self.events, events_before, self.likelihood, ll_before):
                            loop.backstop_reached = True
                        self.count["ladder_births"] += 1
                        accepted = True
                    else:
                        stall_capped = stall_capped or _saw_count_cap(self.events, events_before, self.likelihood)
                t2_capped = t2_capped or bool(record.get("survivor_cap_reached"))
            if not accepted:
                if (
                    self._terminal_snapshots is not None
                    and self.choice_plan is not None
                    and self._plateau_candidates
                    and len(self._terminal_snapshots) < MAX_BRANCHES
                ):
                    prefix_key = tuple(self.choice_plan.observed)
                    if prefix_key not in self._terminal_snapshots:
                        self._terminal_snapshots[prefix_key] = self._make_terminal_snapshot(
                            loop, t2_capped, stall_capped
                        )
                if self._continue_terminal_family():
                    # No fresh sweep/backstop/quota budget and no improvement
                    # counter. The chosen neighbor must pass its own continuation.
                    continue
                if t2_capped or stall_capped or loop.backstop_reached:
                    loop.backstop_reached = True
                else:
                    loop.certified = True
                final_forwards = forwards
                break
            loop.saturation_accepted += 1
            loop.sweeps += 1
            loop.phase_sweeps = 0
            loop.quota = level
            self._set_pool(self._extension_pool(loop.quota, self.selected))
            loop.largest_pool = max(loop.largest_pool, len(self.candidates))
        # Sticky across resumed sweeps and flat continuations, including the
        # case where the count event preceded the final stall. A biological
        # cycle freeze by itself does not indicate a computational backstop.
        if self.count["count_backstop_reached"]:
            loop.backstop_reached = True
            loop.certified = False
        self.count["births_frozen"] = self.births_frozen
        if final_forwards is not None:
            self.count["final_paths_failing_death_test"] = final_census(self, final_forwards)
        summary = JoinSummary(
            final_panel_size=len(self.selected),
            final_likelihood=float(self.likelihood),
            total_full_scores=self.evaluations,
            initialization=tuple(self.initialization),
            selected_initial_anchor=self.selected_anchor,
            sweeps=loop.sweeps,
            tier1_sweeps=loop.tier1_sweeps,
            sweep_backstop=self.sweep_backstop,
            tier2_passes=loop.tier2_passes,
            tier2_accepted=loop.tier2_accepted,
            saturation_steps=loop.saturation_steps,
            saturation_accepted=loop.saturation_accepted,
            quota=loop.quota,
            ladder_top=loop.ladder_top,
            quota_backstop=loop.quota_backstop,
            count=CountCensus(**self.count),
            count_exact_scores=self.counter.exact_scores,
            count_exact_sample_scores=self.counter.exact_sample_scores,
            pool_original=len(self.original_pool),
            pool_final=len(self.candidates),
            pool_largest=loop.largest_pool,
            certified=loop.certified,
            backstop_reached=loop.backstop_reached,
            pool_backstop=loop.pool_backstop,
            events=tuple(_plain(event) for event in self.events),
            tie_events=self.tie_counter.record(),
            work_counters={},
        )
        return JoinOutcome(
            paths=np.asarray(self.selected, dtype=np.int32).reshape(-1, self.blocks),
            log_likelihood=float(self.likelihood),
            summary=summary,
            # JoinOutcome.__post_init__ types these family mappings (diagnostics.join_family).
            release_alternatives=cast("tuple[ReleaseFamily, ...]", tuple(self.release_families)),
        )


def search_panel(
    inputs: JoinInputs,
    beam: Beam,
    beam_runner: BeamRunner,
    *,
    config: JoinParameters,
    count_rule: CountRuleParameters,
    founder_code: count_criterion.FounderCode,
    founder_gate: FounderGate | None = None,
    claim_threads: Callable[[], int] | None = None,
    map_tasks: Callable[[Callable, list], list] | None = None,
    label: str | None = None,
    counter: ties.TieCounter | None = None,
    linkage: Callable[[Path], float] | None = None,
    report_switches: bool = False,
    max_branches: int = MAX_BRANCHES,
    tie_settings: ties.TieSettings = DEFAULT_TIE_SETTINGS,
    replay_merge: str = "on",
    progress: Progress | None = None,
    genetic_map: Any,
    corrected: bool = False,
    nearest_log: count_geometry.NearestLog | None = None,
    _binned_block_cache: dict[tuple[int, str], np.ndarray] | None = None,
    _binned_block_keys: tuple[str, ...] | None = None,
) -> JoinOutcome:
    """The certified panel of one joined batch.

    inputs: JoinInputs (n >= 2 input components, the informative samples' float32 evidence).
    beam: the batch's endpoint beam at quota ``config.paths_per_endpoint``, [(path, score)] with
        paths of local rows (one per input component). beam_runner(quota, overrides): the
        batch's endpoint beam re-run with a base quota and per-endpoint quotas
        ({(block, row): quota}), same format (pool extension and saturation rungs).
    genetic_map: the contig's working map (ChromosomeGeneticMap): the per-edge switch penalties are the copying
        process's costs across consecutive bin centres at the path strength, times the continuous Morgan
        batch-length factor (emissions.switch_penalties).
    config: JoinParameters; count_rule: CountRuleParameters; founder_code: the founder path code of the batch's
        span over its prepared rows (count_criterion.founder_code); founder_gate: the count rule's founder gate of
        the batch's prepared panels (count_rule.founder_gate; None: the path-code test alone or not applied).
        claim_threads binds the current team at kernel boundaries;
        map_tasks binds independent seed teams and returns results in input order. label: the census label (None:
        no census); counter: the batch's core.ties.TieCounter (shared with its beam; recorded as the
        summary's tie_events). max_branches: complete original-input executions, at
        most four including the primary; use one when an outer joint input family
        already consumes the branch budget. report_switches: return the exact final
        minimum-switch prior even if the terminal panel is unique. replay_merge: "on" (a replay whose
        complete search state equals an earlier execution's at a sweep boundary adopts that execution's
        continuation; its records are those of the full replay, its work and tie counters count only what ran),
        "off" (every execution runs to its end), or "verify" (every execution runs to its end and each state
        coincidence's adopted continuation is checked against it; alternatives.ReplayMergeMismatch otherwise).
    progress: the join's partial-progress capability (core.progress). Its "replays" frame holds the replay loop
        (alternatives.ReplayLoop: completed executions, the prefixes still to run, the execution in progress) and
        the merge index; PanelSearch adds its sweep-boundary state ("search"). A resumed join runs the execution in
        progress again from its inputs and continues it from the saved sweep boundary.
    nearest_log: receives every nearest-row question of every execution with its answer (count_rule.geometry.
        NearestLog; None: not recorded). A resumed join's log misses the questions asked before its snapshot.
    """
    from .alternatives import ReplayLoop, ReplayMerge, resolve_replays, run_bounded_replays

    shared_layout = None
    shared_replay: _SharedReplayState | None = None
    last_search = None
    shared_counter = counter if counter is not None else ties.SharedCounter()
    census_on = label is not None and ties.census_enabled(sink=tie_settings.census)
    if replay_merge not in ("on", "off", "verify"):
        raise ValueError(f"unknown replay merge mode: {replay_merge}")
    # One execution has nothing to merge with.
    merge = ReplayMerge(verify=replay_merge == "verify") if replay_merge != "off" and max_branches > 1 else None

    def run(plan):
        nonlocal shared_layout, shared_replay, last_search
        # Semantic search state starts fresh for every execution; immutable inputs and bounded
        # pure-function caches (emissions, beam outputs, PanelForwards, switch counts) are reused,
        # and deterministic terminal-choice prefix snapshots avoid re-running identical pre-choice work (F056).
        last_search = None
        restore_terminal = None
        if shared_replay is not None and shared_replay.terminal_snapshots and plan.forced:
            for cut in range(len(plan.forced) - 1, -1, -1):
                hit = shared_replay.terminal_snapshots.get(plan.forced[:cut])
                if hit is not None:
                    restore_terminal = hit
                    break
        last_search = PanelSearch(
            inputs,
            beam,
            beam_runner,
            config=config,
            count_rule_config=count_rule,
            founder_code=founder_code,
            founder_gate=founder_gate,
            claim_threads=claim_threads,
            map_tasks=map_tasks,
            label=label,
            counter=shared_counter,
            linkage=linkage,
            choice_plan=plan,
            shared_layout=shared_layout,
            tie_settings=tie_settings,
            merge=merge,
            progress=progress,
            genetic_map=genetic_map,
            corrected=corrected,
            nearest_log=nearest_log,
            _shared_replay=shared_replay,
            _restore_terminal=restore_terminal,
            _binned_block_cache=_binned_block_cache,
            _binned_block_keys=_binned_block_keys,
        )
        shared_layout = last_search.layout
        if shared_replay is None and max_branches > 1:
            snaps = {} if (progress is None and not census_on) else None
            shared_replay = _SharedReplayState(
                binning=last_search.binning,
                base_penalty=last_search.base_penalty,
                penalty=last_search.penalty,
                layout=last_search.layout,
                static_totals=last_search.static_totals,
                static_flat=last_search._static_flat,
                beam_cache=None if census_on else last_search.beam_cache,
                forwards_cache=last_search.forwards_cache,
                births_by_set=last_search.births_by_set,
                switch_counts=last_search._switch_counts,
                terminal_snapshots=snaps,
            )
            last_search._shared_replay = shared_replay
            last_search._terminal_snapshots = snaps
        try:
            outcome = last_search.run()
            if merge is not None:
                merge.complete(last_search, outcome)
            return outcome
        finally:
            # Break reference cycles and release per-execution scratch immediately via refcounting
            # so sequential hierarchy branches never need gc.collect() (F084/F085).
            last_search.counter = None
            last_search.beam_runner = None
            last_search.sweep_forwards = None
            last_search._state_cache.clear()
            if shared_replay is None:
                last_search.forwards_cache.clear()
                last_search.births_by_set.clear()
                last_search.beam_cache.clear()

    saved = None if progress is None else progress.take("replays")
    loop = ReplayLoop() if saved is None else saved["loop"]
    if saved is not None and merge is not None:
        merge.restore(saved["merge"])

    def replay_state():
        return dict(loop=loop, merge=None if merge is None else merge.state())

    try:
        with progress_frame(progress, "replays", replay_state):
            replay = run_bounded_replays(run, max_branches=max_branches, loop=loop)

        # A failed forced prefix may have raised during construction. Reuse the
        # immutable layout directly for finalist priors rather than depending on that
        # partially constructed mutable search.
        def minimum_switches(panel):
            nonlocal shared_layout
            if last_search is not None:
                return last_search.minimum_switch_count(panel)
            binning = _bin_inputs(inputs.blocks, genetic_map, config)
            penalties = emissions.switch_penalties(
                inputs.blocks,
                binning,
                corrected,
                reference_morgans=config.length_reference_morgans,
                reference_sites=config.length_reference_sites,
            )
            if shared_layout is None:
                shared_layout = emissions.binned_emissions(inputs, binning, claim_threads or numba.get_num_threads)
            if claim_threads is not None:
                claim_threads()
            return int(
                objective.minimum_switches(
                    *shared_layout.arrays(),
                    np.ascontiguousarray(panel, dtype=np.int64),
                    penalties,
                    int(inputs.sample_count),
                ).sum()
            )

        return resolve_replays(
            replay,
            minimum_switches,
            report_switches=report_switches,
            tie_events=shared_counter.record(),
            tie_settings=tie_settings,
        )
    finally:
        if shared_replay is not None:
            shared_replay.clear_caches()
        if last_search is not None:
            last_search.forwards_cache.clear()
            last_search.births_by_set.clear()
            last_search.beam_cache.clear()
            last_search._switch_counts.clear()
