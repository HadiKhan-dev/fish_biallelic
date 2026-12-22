"""Fixed-K fit C(X) of one component's founder paths: Gauss-Seidel sweeps to a certified stop.

Owns fixed-K orchestration, fit selection and polish scheduling; never opens storage or reads clocks.
The two search conventions own separate messages/proposals; their initial score vector is shared.
Method: docs/methods/founder_refinement.md#fixed-k-search (RS11–RS18).

A sweep (i) computes the exact normalised forward/backward block messages of the panel (a search
updates its previous sweep's messages in place, recomputing per sample only the blocks the last
pass changed and those whose start message changed; over consecutive sample ranges); (ii) computes
the window proposals of the panel at the start of the sweep (proposals.py; a window whose inputs
are bitwise unchanged since the search last solved it reuses that solve): for every founder and
every fine window a binned-surrogate offer: a completed exact programme gives the canonical
maximiser; if a focal frontier exceeds 64 kept paths, seeded search gives a heuristic answer,
rescored by the ordinary surrogate, without an optimality certificate or a beam_truncations count.
Where an L1 context exists, every founder and every coarse window uses the same hybrid over L1
span tuples; (iii) runs one exact
acceptance pass (acceptance.py), its direction alternating between sweeps; (iv) recomputes the
exact F, which must equal the start F plus the accepted gains. A sweep that accepts nothing stops
the search at a fixed point of the offered moves under the gain threshold and coarse-move guard.
An improving offer can remain below the threshold or fail the guard; convergence does not certify
a local or global optimum of F.
The sweep limit only marks a fit non-converged, never silently.

Best of two: every fit runs this search twice from the same start, concurrently, once with its
first pass forward and once reversed (both then alternate; each convention computes its own
proposals and directional messages). Each is a deterministic local search; the fit keeps the higher exact
F, decided by tie classes of F (two results within tie_rules.quantum("refine_F", |F|) are tied). Distinct tied
panels are retained as a family; the representative has the fewest exact-optimal switches, then the content
convention. At a fixed start the fit therefore never ends measurably below the forward-first search.
The fit's panel is returned in canonical founder order (rows sorted lexicographically), so founder
indices of the count pass (candidates and tie-breaks) are content ranks.
"""

from __future__ import annotations

import copy
import hashlib
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np

from haplotype_reconstruction.contracts.assembly import (
    Fit,
    FitAcceptanceTotals,
    FitSummary,
    FitWorkCounters,
    SweepHistory,
    WeakJunction,
)
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.errors import InvariantError

from .. import orders as tie_rules
from . import checkpoints, costs
from . import gains as gains_kernels
from . import messages as kernels
from . import proposals as proposals_mod
from . import window as window_mod
from .acceptance import MOVE_COARSE, MOVE_FINE, TOL, accept_pass, gain_cache, gain_cache_bytes, gain_cache_slots
from .beam import WindowBeam
from .cache import (
    Orientation,
    ProposalCache,
    WindowStore,
    frame_stage1,
    frame_window_result,
    merge_focals,
    state_permutation,
    template_receipt,
    unframe_stage1,
    unframe_window_result,
)
from .capabilities import ComponentWorkspaceView, RefinementExecution, RefinementRecords
from .ledger import FitLedger, panel_digest
from .objective import score_panel, score_switches_direct, selected_alleles
from .parameters import (
    BRIDGE_BATCH_BYTES,
    COUNT_FANOUT_BYTES,
    EXACT_GAIN_ABSOLUTE,
    EXACT_GAIN_RELATIVE,
    GAIN_CARRY_BYTES,
    LONG_BEAM_WIDTH,
    LONG_DONORS,
    PAIR_TABLE_BYTES,
    RefinementParameters,
)
from .polish_cache import GainBook, PolishShare, PolishStores, search_store_bytes
from .proposals import WindowSolver, refinement_windows, symmetric_window_starts
from .reductions import panel_objective
from .work_limit import WindowWorkState
from .workspace import sample_ranges, sample_threads

# The unpatched candidate-gain kernel: fits take the fused fast path only while tests have not monkeypatched it.
_DEFAULT_CANDIDATE_GAINS = gains_kernels.candidate_gains


class _DecisionGate:
    """Byte-budgeted reentrant concurrency gate for count-decision fan-outs (F007).

    Allows concurrent count histories to execute decisions in parallel while keeping aggregate
    scratch within ``capacity`` (``COUNT_FANOUT_BYTES``), always admitting at least one holder
    and staying reentrant per thread.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self._cond = threading.Condition(threading.Lock())
        self._used = 0
        self._active = 0
        self._local = threading.local()

    def _acquire(self, nbytes: int) -> int:
        depth = getattr(self._local, "depth", 0)
        if depth > 0:
            self._local.depth = depth + 1
            return 0
        need = max(1, min(self.capacity, int(nbytes))) if nbytes > 0 else max(1, self.capacity // 4)
        with self._cond:
            while self._active > 0 and self._used + need > self.capacity:
                self._cond.wait()
            self._used += need
            self._active += 1
        self._local.depth = 1
        return need

    def _release(self, held: int) -> None:
        depth = getattr(self._local, "depth", 0) - 1
        self._local.depth = max(0, depth)
        if held > 0:
            with self._cond:
                self._used = max(0, self._used - held)
                self._active = max(0, self._active - 1)
                self._cond.notify_all()

    @contextmanager
    def reserve(self, nbytes: int = 0):
        held = self._acquire(nbytes)
        try:
            yield
        finally:
            self._release(held)

    def __enter__(self):
        held = self._acquire(0)
        stack = getattr(self._local, "held_stack", None)
        if stack is None:
            stack = []
            self._local.held_stack = stack
        stack.append(held)
        return self

    def __exit__(self, exc_type, exc, tb):
        stack = getattr(self._local, "held_stack", None)
        held = stack.pop() if stack else 0
        self._release(held)
        return False


class _BoundedProofCache:
    """Thread-safe bounded LRU cache of summed deletion proofs shared across count histories (F001/F004)."""

    def __init__(self, max_entries: int = 64) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple, tuple[float, float, float]] = OrderedDict()

    def get(self, key: tuple, default=None):
        with self._lock:
            val = self._entries.get(key)
            if val is not None:
                self._entries.move_to_end(key)
                return val
            return default

    def __setitem__(self, key: tuple, value: tuple[float, float, float]) -> None:
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._entries


def _template_splits(sizes, caps, threads):
    """Focal chunks per template of one map (sizes: the templates' work estimates in map order; caps: the most chunks
    each can use): templates above an even share of the whole map on threads threads get ceil(size / share)
    chunks, at most their cap; every other template one. Chunks change scheduling only (merge_focal_chunks)."""
    if threads < 2 or len(sizes) < 2:
        return [1] * len(sizes)
    share = sum(sizes) / threads
    return [
        min(int(cap), -(-int(size) // max(1, int(share)))) if size > share and cap > 1 else 1
        for size, cap in zip(sizes, caps, strict=True)
    ]


def _canonical_order(X):
    """(order list[int], canonical int64[K, B]) sorting founder rows by content with ties by index."""
    order = sorted(range(len(X)), key=lambda f: (tuple(int(x) for x in X[f]), f))
    arr = np.asarray(X, np.int64)
    if order == list(range(len(order))) and arr.flags.c_contiguous:
        return order, arr
    return order, np.ascontiguousarray(arr[order])


def _unpermute_panel(panel, order):
    """Inverse of ``panel = X[order]`` (returns None when ``panel`` is None)."""
    if panel is None:
        return None
    out = np.empty_like(panel)
    out[order] = panel
    return out


def _dispatch_templates(budget, items, sizes, caps_of, runner):
    """Run ``runner(item, team, split=...)`` largest-first across ``budget`` and return results in input order."""
    order = sorted(range(len(items)), key=lambda i: (-sizes[i], i))
    caps = [caps_of(items[i]) for i in order]
    threads = int(budget.threads())
    splits = _template_splits([sizes[i] for i in order], caps, threads)
    if max(caps, default=1) > 1 and (threads > len(items) or max(splits, default=1) > 1):
        solved = [None] * len(order)
        for position, value in budget.concurrent(
            [partial(runner, items[i], split=splits[p]) for p, i in enumerate(order)],
            label="founder_refinement window solves",
            caps=caps,
        ):
            solved[position] = value
    else:
        solved = budget.thread_map(
            lambda item: runner(item),
            [items[i] for i in order],
            label="founder_refinement window solves",
        )
    computed = [None] * len(items)
    for i, value in zip(order, solved, strict=False):
        computed[i] = value
    return computed


def _top_class(values) -> np.ndarray:
    """Indices of the values in the closed band [max - q, max], q the refine_F floor quantum.

    The polish chooses among candidates whose exact gains differ by less than q (a safety margin over their
    motion under 1e-6 relative genotype-likelihood noise, not a significance level) by content, not by the last
    bits of the gains. It is a band at the maximum, not the chained tie classes of core.ties:
    (0, 0.75q, 1.5q) keeps the last two."""
    values = np.asarray(values, dtype=np.float64)
    return np.flatnonzero(values >= values.max() - tie_rules.quantum("refine_F", 0.0))


# Acceptance counters of the polish's escape and long-repair passes merged into their sweep's counters.
_POLISH_PASS_KEYS = (
    "evaluated",
    "false_positive",
    "exchange_tie",
    "content_tie",
    "tie_wide",
    "round_cap",
    "exchange_cap",
    "content_rounds",
    "stale_evaluated",
    "guard_shared_tests",
    "guard_rejected",
    "guard_traced_blocks",
    "guard_relaxed",
    "guard_shared_switches",
    "lex_items",
)
_MOVE_CODES = {"fine": MOVE_FINE, "coarse": MOVE_COARSE}
_TOTAL_KEYS = (
    "fine",
    "coarse",
    "exchange",
    "bridge",
    "escape",
    "long",
    "fine_gain",
    "coarse_gain",
    "exchange_gain",
    "bridge_gain",
    "escape_gain",
    "long_gain",
    "long_offers",
    "escape_offers",
    "escape_windows",
    "escape_beam_cut",
    "escape_beam_binding",
    "long_windows",
    "long_beam_cut",
    "long_beam_binding",
    "long_candidates",
    "evaluated",
    "false_positive",
    "guard_rejected",
    "guard_shared_tests",
    "guard_relaxed",
    "guard_shared_switches",
    "guard_traced_blocks",
    "changed_blocks",
    "content_rounds",
    "round_cap",
    "stale_evaluated",
    "exchange_cap",
    "lex_items",
    "lex_abort",
)
_PROPOSAL_WORK_KEYS = (
    "windows",
    "templates_solved",
    "templates_reused",
    "dp",
    "fixing_dps",
    "beam_truncations",
    "beam_fallbacks",
)
# Acceptance, escape and long-repair counters reported with every fit's work counters.
_WORK_KEYS = (
    "guard_shared_tests",
    "guard_traced_blocks",
    "content_rounds",
    "round_cap",
    "stale_evaluated",
    "exchange_cap",
    "escape_windows",
    "escape_beam_cut",
    "escape_beam_binding",
    "long_windows",
    "long_beam_cut",
    "long_beam_binding",
    "long_candidates",
    "lex_items",
    "lex_abort",
)


def _weak_junctions(gains, pairs, reverse, blocks, penalty):
    """Junctions whose best suffix exchange costs less than one switch penalty of the component's surrogate
    (``penalty``, ComponentWorkspace.penalty), consecutive ones with the same founder pair merged (exact against
    the final panel in the certifying sweep)."""
    records = []
    for p in range(1, blocks):
        if not gains[p] > -penalty:
            continue
        junction = blocks - p if reverse else p
        records.append((junction, int(pairs[p][0]), int(pairs[p][1]), float(gains[p])))
    if reverse:
        records.reverse()
    merged = []
    for junction, a, b, gain in records:
        if merged and merged[-1][2] == (a, b) and merged[-1][1] == junction - 1:
            merged[-1] = (merged[-1][0], junction, (a, b), max(merged[-1][3], gain))
        else:
            merged.append((junction, junction, (a, b), gain))
    return tuple(WeakJunction(first, last, pair, gain) for first, last, pair, gain in merged)


def _totals(history):
    return {key: sum(entry.get(key, 0) for entry in history) for key in _TOTAL_KEYS}


def _fit_summary(payload):
    """Restore declared fit counters without altering sparse outer diagnostics."""
    values = dict(payload)
    for name, kind in (("accepted", FitAcceptanceTotals), ("work_counters", FitWorkCounters)):
        if not isinstance(values[name], kind):
            values[name] = kind(**values[name])
    return FitSummary(**values)


def _block_labels(exchanges, founders, blocks, reverse):
    """The label map a pass's accepted suffix exchanges leave on every block, or None when none moved a label.

    exchanges: [(junction p of the pass's orientation, a, b)] in pass order; an exchange at p swaps the paths of
    labels a and b on the pass's blocks >= p. Returns sigma int64 (B, K) in forward block order: label k on block b
    now holds the path label sigma[b, k] held at the pass's start."""
    if not exchanges:
        return None
    sigma = np.empty((blocks, founders), np.int64)
    current = np.arange(founders, dtype=np.int64)
    i = 0
    for pb in range(blocks):
        while i < len(exchanges) and exchanges[i][0] <= pb:
            _, a, b = exchanges[i]
            current[a], current[b] = current[b], current[a]
            i += 1
        sigma[blocks - 1 - pb if reverse else pb] = current
    if not np.any(sigma != np.arange(founders)):
        return None
    return sigma


def _relabel_messages(fwd, bwd, fcnt, bcnt, sigma):
    """Restate held boundary messages (and switch counts) in the labels sigma leaves, in place: the forward
    message at boundary x in block x - 1's labels, the backward one at x in block x's (dense and checkpointed
    layouts; bwd/bcnt None: not held). The max-plus recursions take maxima and add per-state terms (no sum over
    states, no index tie-break), so renaming founders permutes their states bit for bit; the boundary-0 and
    boundary-B messages are uniform."""
    blocks, founders = sigma.shape
    identity = ~np.any(sigma != np.arange(founders), axis=1)
    maps = {}

    def states(block):
        key = sigma[block].tobytes()
        found = maps.get(key)
        if found is None:
            found = maps[key] = state_permutation(sigma[block])
        return found

    if fwd.dense:
        # One permutation per maximal run of blocks [b0, b1) with one non-identity map.
        b = 0
        while b < blocks:
            e = b + 1
            while e < blocks and np.array_equal(sigma[e], sigma[b]):
                e += 1
            if not identity[b]:
                perm = states(b)
                for array in (fwd.data, fcnt):
                    if array is not None:
                        array[b + 1 : e + 1] = array[b + 1 : e + 1][:, :, perm]
                if bwd is not None:
                    for array in (bwd.data, bcnt):
                        if array is not None:
                            array[b:e] = array[b:e][:, :, perm]
            b = e
        return
    for t, x in enumerate(np.asarray(fwd.bounds, np.int64)):
        x = int(x)
        if x >= 1 and not identity[x - 1]:
            perm = states(x - 1)
            for array in (fwd.data, fcnt):
                if array is not None:
                    array[t] = array[t][:, perm]
        if bwd is not None and x < blocks and not identity[x]:
            perm = states(x)
            for array in (bwd.data, bcnt):
                if array is not None:
                    array[t] = array[t][:, perm]


def _handed(holder):
    """A shallow copy of the dict `holder` (or None), after which `holder` is emptied: the caller's reference no longer
    keeps the contents alive."""
    if holder is None:
        return None
    handed = dict(holder)
    holder.clear()
    return handed


def _copy_messages(arrays):
    """A private deep copy of a message state (fwd, bwd, fcnt, bcnt, fscale, bscale)."""
    fwd, bwd, fcnt, bcnt, fscale, bscale = arrays
    fc = None if fcnt is None else fcnt.copy()
    bc = None if bcnt is None else bcnt.copy()
    return (
        checkpoints.BoundaryMessages(fwd.data.copy(), fc, fwd.bounds, fwd.haps, fwd.orientation, True),
        checkpoints.BoundaryMessages(bwd.data.copy(), bc, bwd.bounds, bwd.haps, bwd.orientation, False),
        fc,
        bc,
        fscale.copy(),
        bscale.copy(),
    )


def _relabelled_changes(panel, X, sigma):
    """Blocks whose messages update_messages must recompute after _relabel_messages(sigma): those where X differs
    from the held panel renamed by sigma, and both blocks at every junction where sigma changes (there the held
    path continuity differs). Exact for any sigma: on every other block the renamed held messages are X's."""
    renamed = np.take_along_axis(panel, np.ascontiguousarray(sigma.T), axis=0)
    changed = np.any(renamed != X, axis=0)
    jump = np.flatnonzero(np.any(sigma[1:] != sigma[:-1], axis=1)) + 1
    changed[jump] = True
    changed[jump - 1] = True
    return changed


__all__ = ["SweepEngine", "PAIR_TABLE_BYTES"]


class SweepEngine:
    """The fixed inputs of every converged fit of one component (workspace, window solver,
    both orientations, fit records)."""

    # Reference path (tests): each search computes its own sweep 0, and every exact reuse inside a search (restated
    # window results with their work receipts, relabelled message updates, cached standing-offer gains) is computed
    # afresh as well and compared; the fresh value is used and a difference raises InvariantError. A run with it
    # computes what the search computes without any of this reuse; off in production.
    verify_reuse = False
    _supports_fixing_probe_cap = True

    def __init__(
        self,
        workspace: ComponentWorkspaceView,
        context,
        config: RefinementParameters,
        records: RefinementRecords | None = None,
        name="component",
        counter=None,
        census_prefix=None,
        source_start=0,
        *,
        reverse=False,
        census=None,
    ):
        self.reverse = bool(reverse)
        self.workspace = workspace
        # Tie-class decisions of this component's fits (tie_rules.SharedCounter or None) and its census prefix.
        self.counter = counter
        self.census_prefix = census_prefix
        self.census = census
        self.config = config
        self.refinement_windows = refinement_windows(
            getattr(workspace, "panels", None),
            None if context is None else context[0],
            workspace.genetic_map,
        )
        self.windows = WindowSolver(
            workspace.emissions,
            context,
            workspace.penalty,
            work_coefficient=config.window_work_coefficient,
            source_start=source_start,
            windows=self.refinement_windows,
        )
        self.penalty = float(workspace.penalty)
        self.blocks = workspace.blocks
        # The window-beam proposer on the map-aware binned surrogate for the polish
        # fits (converge(polish=True)); count-pass fits use the window programmes only.
        # Built lazily on first access so count_pass never holds WindowBeam.logs in RAM.
        self._beam_context = context
        self._beam_holder = [None]
        self._beam_lock = threading.Lock()
        self.polish_enabled = bool(getattr(config, "polish", False))
        # The shared-junction guard applies to coarse moves, which exist with an L1 context.
        self.guarded = context is not None
        self.forward = Orientation(workspace, False)
        self._reversed = Orientation(workspace, True)
        # The component's fit-state records (load/save by fit label), or None.
        self.records = records
        self._base_records = records
        self.name = name
        spans = self.windows.spans
        self.cached_boundaries = len({a for a, _ in spans}) + len({c for _, c in spans})
        self.ledger = FitLedger()
        self.reused_fits = 0
        self.branch_key = None
        # The component attempt's window-result store and shared polish answers (component_store).
        self._window_store = None
        self._polish_share = None
        self.store_statistics: dict[str, dict[str, int]] = {}
        # Shallow branch copies share measured work; cached fits contribute no
        # new work. Updates occur only once per directional search, under a lock.
        self._profile_lock = threading.Lock()
        self._work_counters: dict[str, int] = {}
        self._fit_order = [0]
        self._ordinal_lock = threading.Lock()
        # Byte-budgeted concurrency gate for count-decision fan-outs across concurrent histories (F007).
        self.decision_lock = _DecisionGate(COUNT_FANOUT_BYTES)
        # Thread-safe bounded LRU of successful summed deletion proofs shared across histories (F001/F004).
        self.summed_proof: Any = _BoundedProofCache(64)
        # Fallback lock/cache for workspace boundary_costs when a test workspace stub has no dict.
        self._boundary_costs_lock = threading.Lock()
        self._boundary_costs_cache: dict[int, np.ndarray] = {}
        # Set when count histories of this attempt ran concurrently (count._concurrently).
        self.speculative = False

    @property
    def beam(self):
        """Lazily built WindowBeam proposer shared across shallow branch copies (None when polish is disabled)."""
        if not self.polish_enabled:
            return None
        b = self._beam_holder[0]
        if b is not None:
            return b
        with self._beam_lock:
            b = self._beam_holder[0]
            if b is None:
                b = self._beam_holder[0] = WindowBeam(
                    self.workspace,
                    self._beam_context,
                    self.workspace.genetic_map,
                    self.workspace.reset_rate,
                    self.workspace.map_probability_floor,
                    windows=self.refinement_windows,
                )
        return b

    @beam.setter
    def beam(self, value):
        with self._beam_lock:
            self._beam_holder[0] = value

    def bind_fits(self, count, requests=None):
        """Bind logical driver-order fit ordinals before any concurrent dispatch."""
        with self._ordinal_lock:
            start = self._fit_order[0]
            self._fit_order[0] += int(count)
            ordinals = tuple(range(start, start + int(count)))
        if requests is not None:
            if len(requests) != count:
                raise ValueError("fit binding count differs from requests")
            for ordinal, (label, panel, kind) in zip(ordinals, requests, strict=False):
                self.windows.work.bind_fit(ordinal, label, panel, kind, self.branch_key)
        return ordinals

    @contextmanager
    def component_store(self, window_bytes, polish_bytes):
        """One window-result store and one shared polish-answer store for the whole component attempt.

        Every fit of the component reads and fills them: the count pass, every incoming root, replay and
        continuation branch (branch engines are shallow copies made inside this scope), and the polish fits.
        Budgets are dimension-only (costs.component_store_bytes) and reserved by the stage with the component;
        eviction changes runtime only. Both stores are emptied when the attempt ends.
        """
        store, share = WindowStore(window_bytes, self.windows), PolishShare(polish_bytes)
        self._window_store, self._polish_share = store, share
        try:
            yield store
        finally:
            self._window_store = self._polish_share = None
            self.store_statistics = dict(
                window=dict(store.statistics),
                polish=dict(share.statistics),
                stage1=dict(store.stage1_statistics),
            )
            store.clear()
            share.clear()

    def restart(self, counter, records):
        """Start a sequential rerun of the component (run.refine_component): a fresh window-work account and
        fit ordinals, a fresh ledger (fits, scores, requests), work counters and tie counter, and the record view
        that hides the abandoned attempt's records. The window and polish stores keep their exact results."""
        self.windows.work = WindowWorkState(self.windows.work.source_start)
        self._fit_order[0] = 0
        self.ledger = FitLedger()
        self._work_counters.clear()
        self.reused_fits = 0
        self.counter = counter
        self.records = self._base_records = records
        self.speculative = False

    def pin_fit(self, fit):
        """Keep the window results of an adopted count fit (WindowStore.pin): later histories meet them again."""
        store, label = self._window_store, fit.summary.label
        start = self.ledger.invocations.get(label)
        if store is not None and start is not None:
            store.pin(WindowStore.tag_digest(label, start))

    def branch(self, choices, input_key=None):
        """A sequential count continuation sharing the evidence and completed fits.

        choices maps (fit label, canonical input panel) to a tied output panel.
        Replaying from the original input reconstructs the same bootstrap labels
        and best-by-K state before the chosen decision.
        """
        branch = copy.copy(self)
        branch.ledger = self.ledger.branch(choices)
        branch.reused_fits = 0
        branch.branch_key = hashlib.sha256(repr((input_key, tuple(sorted(choices.items())))).encode()).hexdigest()[:16]
        branch.records = (
            None if self._base_records is None else self._base_records.scoped(f"branch/{branch.branch_key}", nthreads=1)
        )
        branch.census_prefix = (
            None if self.census_prefix is None else f"{self.census_prefix}/branch/{branch.branch_key}"
        )
        return branch

    def _choose_fit(self, token, variants):
        wanted = self.ledger.forced_panels.get(token)
        fit = variants[0]
        if wanted is not None:
            fit = next(item for item in variants if tie_rules.panel_key(item.rows) == wanted)
            if fit is not variants[0]:
                self.ledger.fit_scores.pop(token[0], None)
        self.ledger.invocations[token[0]] = token[1]
        self.ledger.invocation_tokens[token[0]] = token
        self.ledger.chosen_panels[token] = tie_rules.panel_key(fit.rows)
        return fit

    def _load(self, label):
        return None if self.records is None else self.records.load(label)

    def _save(self, label, payload):
        if self.records is not None:
            self.records.save(label, payload)

    # ------------------------------------------------------------------ scores
    def window(self, orientation, founders, budget):
        """Read a window, filling lazy numerical tables on the live sample team."""
        with budget.scope(sample_threads(self.workspace.samples, budget)):
            return orientation.window(founders)

    def normalisers(self, founders, budget):
        """Read the cached panel-independent terms, computing them on the live sample team."""
        with budget.scope(sample_threads(self.workspace.samples, budget)):
            return self.workspace.normalisers(founders)

    def boundary_costs(self, founders, budget):
        """float64 (B + 1, S) forward boundary switch costs of K = founders, cached on ComponentWorkspace
        alongside normalisers so reversed sweeps never rescan the S x L x 3 evidence tensor."""
        key = int(founders)
        ws = self.workspace
        lock = getattr(ws, "_cost_lock", self._boundary_costs_lock)
        cache = getattr(ws, "_boundary_costs", None)
        if cache is None:
            with lock:
                cache = getattr(ws, "_boundary_costs", None)
                if cache is None:
                    try:
                        cache = {}
                        ws._boundary_costs = cache
                    except AttributeError:
                        cache = self._boundary_costs_cache
        with lock:
            found = cache.get(key)
        if found is None:
            meta = np.zeros(window_mod.META, np.int64)
            meta[window_mod.FOUNDERS] = key
            meta[window_mod.COST_ORIENT] = -1
            meta[window_mod.SITES] = ws.evidence.shape[1]
            light_win = (
                ws.evidence,
                ws.kept,
                np.empty(0, np.bool_),
                ws.hazards,
                np.empty((0, 0, 0), np.float64),
                np.empty((0, 0, 0), np.float64),
                np.empty(0, np.int64),
                np.empty((0, 0), np.float32),
                meta,
                False,
            )
            with budget.scope(sample_threads(ws.samples, budget)):
                found = kernels.boundary_costs(light_win, self.forward.offsets)
            with lock:
                found = cache.setdefault(key, found)
        return found

    def block_informative(self, budget):
        """bool (B, S) per-block informative-sample mask, cached on ComponentWorkspace."""
        ws = self.workspace
        lock = getattr(ws, "_cost_lock", self._boundary_costs_lock)
        found = getattr(ws, "_block_informative", None)
        if found is not None:
            return found
        fallback = getattr(self, "_block_informative_cache", None)
        if fallback is not None:
            return fallback
        with budget.scope(sample_threads(ws.samples, budget)):
            computed = window_mod.block_informative(ws.evidence, ws.kept, self.forward.offsets)
        with lock:
            existing = getattr(ws, "_block_informative", None)
            if existing is not None:
                return existing
            try:
                ws._block_informative = computed
            except AttributeError:
                self._block_informative_cache = computed
            return computed

    def _compute_per_sample(self, panel, budget):
        ws = self.workspace
        founders = len(panel)
        arr = np.ascontiguousarray(panel, np.int64)
        with budget.scope(sample_threads(ws.samples, budget)):
            alleles = selected_alleles(ws.leaves, ws.offsets, arr)
        window = self.window(self.forward, founders, budget)
        with budget.scope(sample_threads(ws.samples, budget)):
            scores = np.asarray(
                score_panel(alleles, window, sample_ranges(ws.samples, budget), PAIR_TABLE_BYTES, budget)
            )
        # The panel-independent terms of K (start and stay): scores of different K compare.
        return scores + self.normalisers(founders, budget)

    def per_sample(self, panel, budget):
        """Per-sample exact scores F_s of the panel, over consecutive sample ranges at the budget's
        live share re-read before each range (with inflight deduplication across concurrent histories)."""
        # The immutable component fixes scores of a canonical panel, including
        # founder multiplicity. Fits and previous misses share this exact vector.
        key = panel_digest(np.asarray(panel, np.int64))
        inflight = getattr(self.ledger, "_score_inflight", None)
        admission = getattr(self.ledger, "_score_admission", None)
        if inflight is None or admission is None:
            cached = self.ledger.get_score(key)
            if cached is not None:
                return cached
            scores = self._compute_per_sample(panel, budget)
            self.ledger.remember_score(key, scores)
            return scores
        while True:
            with admission.lock:
                cached = dict.get(self.ledger.scores, key)
                if cached is not None:
                    if key in admission.optional:
                        admission.optional.move_to_end(key)
                    return cached
                event = inflight.get(key)
                if event is None:
                    event = threading.Event()
                    inflight[key] = event
                    break
            event.wait()
        try:
            scores = self._compute_per_sample(panel, budget)
            self.ledger.remember_score(key, scores)
            return scores
        finally:
            with admission.lock:
                inflight.pop(key, None)
            event.set()

    def minimum_switches(self, panel, budget):
        """Fewest exact-optimal diplotype switches, summed over the common evidence."""
        arr = np.asarray(panel, np.int64)
        key = panel_digest(arr)
        found = self.ledger.get_minimum_switches(key)
        if found is not None:
            return found
        ws = self.workspace
        canon, _ = tie_rules.canonical_rows(arr)
        with budget.scope(sample_threads(self.workspace.samples, budget)):
            alleles = selected_alleles(ws.leaves, ws.offsets, np.ascontiguousarray(canon, np.int64))
        total = 0
        with budget.scope(sample_threads(ws.samples, budget)):
            win = ws.windows.view(len(alleles))
        for s0, s1, threads in sample_ranges(ws.samples, budget):
            with budget.scope(threads):
                _, counts = score_switches_direct(alleles, win, s0, s1)
            total += int(counts.sum())
        return self.ledger.remember_minimum_switches(key, total)

    def fit_scores(self, label, panel, budget):
        """Per-sample scores of the converged fit `label` (panel `panel`): the scores its last sweep
        computed, or computed now (a fit loaded from its record)."""
        key = panel_digest(np.asarray(panel, np.int64))
        scores = self.ledger.fit_scores.pop(label, None)
        if scores is None:
            scores = self.ledger.get_score(key)
        if scores is None:
            scores = self.per_sample(panel, budget)
        self.ledger.publish_score(key, scores)
        return scores

    def fit_bytes(self, founders, polish=False):
        """Declared message/acceptance working set of one search; cost only."""
        size = costs.fit_bytes(self.workspace, founders, self.guarded, self.cached_boundaries, polish)
        if polish:
            rw = self.refinement_windows
            size += search_store_bytes(
                founders,
                self.blocks,
                self.windows.templates,
                long_window=rw.long_window,
                long_stride=rw.long_stride,
                long_correction=rw.long_correction,
            )
        # The search's two standing-offer gain tables (one per pass orientation).
        size += 2 * gain_cache_bytes(self._gain_slots(), self.workspace.samples)
        return size

    def _gain_slots(self):
        """Slots of a search's gain table per orientation: GAIN_CACHE_TEMPLATE_SLOTS per window template, a power of two
        of at least GAIN_CACHE_MIN_SLOTS."""
        return gain_cache_slots(len(self.windows.spans), self.workspace.samples)

    # ------------------------------------------------------------------ messages and proposals
    def _full_messages(self, X, lex, budget):
        """messages(_lex) of panel X: (fwd, bwd, fcnt, bcnt, fscale, bscale), counts None without
        lex; over consecutive sample ranges at the budget's live share."""
        samples, offsets = self.workspace.samples, self.forward.offsets
        win = self.window(self.forward, len(X), budget)
        with budget.scope(sample_threads(self.workspace.samples, budget)):
            haps = self.forward.haps(X)
        step = self.workspace.message_step or checkpoints.stride(len(X), self.blocks, samples, self.guarded or lex)
        arrays = checkpoints.allocate(len(X), self.blocks, samples, lex, haps, self.forward, step)
        fwd, bwd, fcnt, bcnt, fscale, bscale = arrays
        changed = np.ones(self.blocks, np.bool_)
        count3 = np.zeros((1, 1, 1))
        for s0, s1, n in sample_ranges(samples, budget):
            with budget.scope(n):
                if fwd.dense:
                    if lex:
                        kernels.messages_lex(haps, win, offsets, s0, s1, fwd.data, bwd.data, fcnt, bcnt, fscale, bscale)
                    else:
                        kernels.messages(haps, win, offsets, s0, s1, fwd.data, bwd.data, fscale, bscale)
                else:
                    for msg, cnt, scale in ((fwd, fcnt, fscale), (bwd, bcnt, bscale)):
                        with budget.scope(sample_threads(s1 - s0, budget)):
                            checkpoints.update(
                                haps,
                                win,
                                offsets,
                                msg.bounds,
                                changed,
                                msg.data,
                                cnt if lex else count3,
                                scale,
                                False,
                                msg.forward,
                                lex,
                                s0,
                                s1,
                            )
        return arrays

    def _messages(self, X, budget, held=None, lex=None, sigma=None):
        """The messages of panel X (with switch counts when lex, default: under the guard).

        held: (panel, messages) of an earlier panel, owned by the caller: updated in place to X's
        where X differs from that panel (update_messages(_lex), bitwise the full computation); a
        held backward half of None is computed whole. Held messages without switch
        counts are not updated to lexicographic ones (computed whole); held counts are dropped
        when lex is False (the scores of both recursions are the same). sigma: the label map the
        pass's suffix exchanges left (_block_labels), or None: the held messages are first restated in those
        labels, and only the blocks _relabelled_changes names are recomputed."""
        lex = self.guarded if lex is None else bool(lex)
        if held is not None and lex and held[1][2] is None:
            held = None
        if held is None:
            return self._full_messages(X, lex, budget)
        samples, offsets = self.workspace.samples, self.forward.offsets
        win = self.window(self.forward, len(X), budget)
        with budget.scope(sample_threads(self.workspace.samples, budget)):
            haps = self.forward.haps(X)
        panel, (fwd, bwd, fcnt, bcnt, fscale, bscale) = held
        if not lex:
            fcnt = bcnt = None
        known = bwd is not None
        if not known:
            bcnt = None if not lex else np.zeros_like(fcnt)
            bwd = checkpoints.BoundaryMessages(np.zeros_like(fwd.data), bcnt, fwd.bounds, haps, self.forward, False)
            bscale = np.zeros_like(fscale)
        for msg, cnt in ((fwd, fcnt), (bwd, bcnt)):
            msg.haps, msg.counts = haps, cnt
            msg.clear()
        if sigma is not None:
            _relabel_messages(fwd, bwd if known else None, fcnt, bcnt if known else None, sigma)
            changed = _relabelled_changes(panel, X, sigma)
        else:
            changed = np.any(panel != X, axis=0)
        count3 = np.zeros((1, 1, 1))
        for s0, s1, n in sample_ranges(samples, budget):
            with budget.scope(n):
                if fwd.dense:
                    if lex:
                        kernels.update_messages_lex(
                            haps, win, offsets, changed, fwd.data, bwd.data, fcnt, bcnt, fscale, bscale, known, s0, s1
                        )
                    else:
                        kernels.update_messages(
                            haps, win, offsets, changed, fwd.data, bwd.data, fscale, bscale, known, s0, s1
                        )
                else:
                    for msg, cnt, scale, valid in ((fwd, fcnt, fscale, True), (bwd, bcnt, bscale, known)):
                        with budget.scope(sample_threads(s1 - s0, budget)):
                            checkpoints.update(
                                haps,
                                win,
                                offsets,
                                msg.bounds,
                                changed,
                                msg.data,
                                cnt if lex else count3,
                                scale,
                                valid,
                                msg.forward,
                                lex,
                                s0,
                                s1,
                            )
        return fwd, bwd, fcnt, bcnt, fscale, bscale

    def _get_stage1(self, store, index, s1_key, order, position, X, fwd, bwd, team=None, split=1, *, claim=True):
        """Fetch or (when ``claim`` is True) compute, store and release convention-free stage 1 for ``index``.

        Lock ordering with ``WindowStore``: callers may hold ``pending[win_key]`` when calling here, while
        ``_stage1_chunked`` never acquires any store claim, so ``pending -> stage1_pending`` is acyclic.
        """
        a, c = self.windows.spans[index]
        cached = store.claim_stage1(s1_key) if claim else store.peek_stage1(s1_key)
        if cached is not None:
            return unframe_stage1(cached, position, store.inactive_offset(index, a, c, fwd, bwd))
        if not claim:
            return None
        try:
            value = self._stage1_chunked(self.windows, index, X, fwd, bwd, team=team, split=split)
            off = store.inactive_offset(index, a, c, fwd, bwd)
            store.store_stage1(s1_key, frame_stage1(value, order, off))
        finally:
            store.release_stage1(s1_key)
        return value

    def proposals(
        self,
        X,
        fwd,
        bwd,
        budget,
        cache=None,
        convention=None,
        prefix=None,
        tag=None,
        stage1=None,
        framed_keys=None,
        *,
        share_stage1=True,
        fixing_probe_cap=0,
    ):
        """Every window template's proposals for panel X with messages fwd, bwd.

        cache (a search's ProposalCache, updated in place): a window problem is a pure function of
        the panel's rows in the window and the messages at its ends, and normalised max-plus
        messages of panels that differ only further away are often bitwise equal, so a template
        whose inputs equal the cached ones takes its cached result. The component's window store
        (component_store) serves and keeps every solve; on sweeps >= 1 (``stage1 is None``), misses
        also consult ``WindowStore``'s convention-free ``stage1`` cache (claim/store when
        ``share_stage1`` is True for two-direction count fits; read-only peek when False for
        forward-only polish fits) for exact, mirror-symmetric cross-convention reuse (A20-10)."""
        if hasattr(fwd, "lazy_flanks"):
            fwd = fwd.lazy_flanks()
        else:
            with budget.scope(sample_threads(self.workspace.samples, budget)):
                fwd = fwd.flanks(a for a, _ in self.windows.spans)
        if hasattr(bwd, "lazy_flanks"):
            bwd = bwd.lazy_flanks()
        else:
            with budget.scope(sample_threads(self.workspace.samples, budget)):
                bwd = bwd.flanks(c for _, c in self.windows.spans)
        try:
            return self._proposals_with_flanks(
                X,
                fwd,
                bwd,
                budget,
                cache=cache,
                convention=convention,
                prefix=prefix,
                tag=tag,
                stage1=stage1,
                framed_keys=framed_keys,
                share_stage1=share_stage1,
                fixing_probe_cap=fixing_probe_cap,
            )
        finally:
            if isinstance(fwd, checkpoints._LazyFlanks):
                fwd.clear()
            if isinstance(bwd, checkpoints._LazyFlanks):
                bwd.clear()

    def _proposals_with_flanks(
        self,
        X,
        fwd,
        bwd,
        budget,
        *,
        cache,
        convention,
        prefix,
        tag,
        stage1,
        framed_keys,
        share_stage1,
        fixing_probe_cap,
    ):

        fix_cap = max(0, int(fixing_probe_cap))
        fix_kw = {"fixing_probe_cap": fix_cap} if fix_cap > 0 else {}
        store = self._window_store
        if store is not None and store.solver is not self.windows:
            raise InvariantError("a window store serves only the component solver it was created for")
        # Never read or write exact stage-2 WindowStore entries when canonical fixing is probe-capped,
        # so intermediate R-3b probes stay schedule-independent and cannot poison exact fits.
        use_stage2_store = store is not None and fix_cap == 0

        def claim_or_none(index, key, s1_key, order, position, team, split):
            payload = store.claim(key, tag)
            if payload is None:
                return None
            result, flagged = unframe_window_result(payload, order, position)
            if flagged:
                s1 = None
                if s1_key is not None and store.stage1_limit > 0 and not self.verify_reuse:
                    s1 = self._get_stage1(
                        store, index, s1_key, order, position, X, fwd, bwd, claim=False
                    )
                fresh = self.windows.solve(
                    index,
                    X,
                    fwd,
                    bwd,
                    convention,
                    ordinal=ordinals[index],
                    team=team,
                    stage1=s1,
                    focals=flagged,
                    completion=True,
                    split=split,
                )
                result = merge_focals(result, fresh)
            # The identical problem was solved by any fit of this component: its logical receipt.
            self.windows.work.reused(ordinals[index], result)
            return result

        def run(index, team=None, split=1):
            s1_pre = None if stage1 is None else stage1[index]
            if store is None:
                return self.windows.solve(
                    index,
                    X,
                    fwd,
                    bwd,
                    convention,
                    ordinal=ordinals[index],
                    team=team,
                    stage1=s1_pre,
                    split=split,
                    **fix_kw,
                )
            if framed_keys is not None:
                fk = framed_keys[index]
                if len(fk) == 5:
                    k_f, k_t, s1_key, order, position = fk
                else:
                    k_f, k_t, order, position = fk
                    s1_key = None
                key = k_t if convention else k_f
            else:
                a, c = self.windows.spans[index]
                key, s1_key, order, position = store.framed_key_with_stage1(index, a, c, X, fwd, bwd, convention)
            if not use_stage2_store:
                s1 = s1_pre
                if s1 is None and s1_key is not None and store.stage1_limit > 0 and not self.verify_reuse:
                    self.windows.work.check(ordinals[index])
                    s1 = self._get_stage1(
                        store,
                        index,
                        s1_key,
                        order,
                        position,
                        X,
                        fwd,
                        bwd,
                        team=team,
                        split=split,
                        claim=bool(share_stage1),
                    )
                return self.windows.solve(
                    index,
                    X,
                    fwd,
                    bwd,
                    convention,
                    ordinal=ordinals[index],
                    team=team,
                    stage1=s1,
                    split=split,
                    **fix_kw,
                )
            cached = claim_or_none(index, key, s1_key, order, position, team, split)
            if cached is not None:
                return cached
            try:
                s1 = s1_pre
                if s1 is None and s1_key is not None and store.stage1_limit > 0 and not self.verify_reuse:
                    self.windows.work.check(ordinals[index])
                    s1 = self._get_stage1(
                        store,
                        index,
                        s1_key,
                        order,
                        position,
                        X,
                        fwd,
                        bwd,
                        team=team,
                        split=split,
                        claim=bool(share_stage1),
                    )
                result = self.windows.solve(
                    index,
                    X,
                    fwd,
                    bwd,
                    convention,
                    ordinal=ordinals[index],
                    team=team,
                    stage1=s1,
                    split=split,
                )
                store.store(key, frame_window_result(result, order), tag)
            finally:
                store.release(key)
            return result

        spans = self.windows.spans
        results = [None] * len(spans)
        lazy_flanks = isinstance(fwd, checkpoints._LazyFlanks) or isinstance(bwd, checkpoints._LazyFlanks)
        if cache is None:
            todo = list(range(len(spans)))
        elif lazy_flanks:
            with budget.scope(sample_threads(self.workspace.samples, budget)):
                todo = cache.lookup(spans, X, fwd, bwd, results)
        else:
            todo = cache.lookup(spans, X, fwd, bwd, results)
        restated = [] if cache is None else cache.restated_hits
        if self.verify_reuse and restated:
            self._verify_restated(X, fwd, bwd, budget, cache, convention, results, fixing_probe_cap=fix_cap)
        # Restated hits whose order-sensitive focals are solved afresh (their completions).
        completing = {} if cache is None else cache.partial_hits
        if prefix is None:
            prefix = (self.bind_fits(1)[0], 0, 0)
        ordinals = self.windows.work.bind(prefix, todo + restated)
        for index in restated:
            if index not in completing:
                self.windows.work.reused(ordinals[index], results[index])
                if use_stage2_store:
                    key, order, _ = store.framed_key(index, *spans[index], X, fwd, bwd, convention)
                    store.store(key, frame_window_result(results[index], order), tag)

        def complete(index, team=None, split=1):
            key = s1_key = order = position = None
            if use_stage2_store:
                key, s1_key, order, position = store.framed_key_with_stage1(
                    index, *spans[index], X, fwd, bwd, convention
                )
                stored = claim_or_none(index, key, s1_key, order, position, team, split)
                if stored is not None:
                    return stored
            try:
                s1 = None
                if (
                    use_stage2_store
                    and s1_key is not None
                    and store.stage1_limit > 0
                    and not self.verify_reuse
                ):
                    s1 = self._get_stage1(
                        store, index, s1_key, order, position, X, fwd, bwd, claim=False
                    )
                fresh = self.windows.solve(
                    index,
                    X,
                    fwd,
                    bwd,
                    convention,
                    ordinal=ordinals[index],
                    team=team,
                    stage1=s1,
                    focals=completing[index],
                    completion=True,
                    split=split,
                    **fix_kw,
                )
                merged = merge_focals(results[index], fresh)
                if use_stage2_store:
                    store.store(key, frame_window_result(merged, order), tag)
            finally:
                if use_stage2_store:
                    store.release(key)
            self.windows.work.reused(ordinals[index], merged)
            return merged

        windows = self.windows
        work = [(index, run) for index in todo] + [(index, complete) for index in completing]
        sizes = [
            windows.template_bytes(*windows.templates[index], self.workspace.samples, len(X))
            + (0 if store is None else store.transient_bytes(*spans[index], X, fwd, bwd))
            for index, _ in work
        ]
        computed = _dispatch_templates(
            budget,
            work,
            sizes,
            lambda item: windows.focal_chunk_cap(item[0], self.workspace.samples, len(X)),
            lambda item, team=None, split=1: item[1](item[0], team, split=split),
        )
        for (index, _), value in zip(work, computed, strict=False):
            results[index] = value
        if cache is not None:
            if lazy_flanks:
                with budget.scope(sample_threads(self.workspace.samples, budget)):
                    cache.store(spans, X, fwd, bwd, todo, computed[: len(todo)])
            else:
                cache.store(spans, X, fwd, bwd, todo, computed[: len(todo)])
            for index in completing:
                cache.keep(index, results[index])
        proposals = []
        stats = dict(
            windows=0,
            certified=0,
            dp=0,
            fixing_dps=0,
            max_frontier=0,
            fallbacks=0,
            changed=0,
            templates_solved=len(todo) + len(restated),
            templates_reused=len(spans) - len(todo) - len(restated),
            beam_truncations=0,
            beam_fallbacks=0,
        )
        for result in results:
            for kind, a, c, k, rows, diagnostic in result:
                stats["windows"] += 1
                stats["certified"] += int(diagnostic["certified"])
                stats["dp"] += int(diagnostic["dp"])
                stats["fixing_dps"] += diagnostic["fixing_dps"]
                stats["max_frontier"] = max(stats["max_frontier"], diagnostic["frontier"])
                stats["fallbacks"] += int(diagnostic["fallback"])
                stats["beam_truncations"] += int(diagnostic.get("beam_truncations", 0))
                stats["beam_fallbacks"] += int(diagnostic.get("beam_fallback", False))
                if rows is not None:
                    stats["changed"] += 1
                    proposals.append((kind, a, c, k, np.asarray(rows, np.int64)))
        return proposals, stats

    def _resolve_messages(self, X, lex, budget, messages):
        """Return precomputed/lazy ``messages`` tuple, or compute ``_full_messages(X, lex, budget)``."""
        if messages is not None:
            return messages() if callable(messages) else messages
        return self._full_messages(X, lex, budget)

    def _score_with_book(self, X, haps, orient, win, fwd, bwd, bscale, cands, stores, budget):
        """Score ``cands = [(a, c, k, r), ...]`` reusing ``GainBook`` when ``stores`` is present."""
        book = (
            None
            if stores is None
            else GainBook(
                stores,
                X,
                fwd,
                bwd,
                entering=self.boundary_costs(len(X), budget),
                block_inf=self.block_informative(budget),
            )
        )
        values, todo = ([None] * len(cands), list(range(len(cands)))) if book is None else book.lookup(cands)
        if todo:
            computed = self._score_candidates_indexed(
                haps, orient, win, fwd, bwd, bscale, [cands[m] for m in todo], budget
            )
            for m, val in zip(todo, computed, strict=True):
                values[m] = val
                if book is not None:
                    book.remember(cands[m], val)
        return values, book

    def _run_polish_accept(
        self, X, F, budget, convention, props, win, record, pass_label, fwd, bwd, fcnt, bcnt, bscale, *,
        guarded, include_counts
    ):
        """Run one exact polish acceptance pass, update ``record``, verify rescoring, and return ``(Y, scores, gain)``."""
        Xo = np.ascontiguousarray(X, np.int64).copy()
        acc, _, _ = accept_pass(
            self.forward,
            Xo,
            bwd,
            bcnt,
            bscale,
            props,
            win,
            guarded,
            budget,
            start_fwd=fwd,
            start_fcnt=fcnt,
            scale=abs(F),
            reverse=convention,
        )
        accepted = int(acc["fine"] + acc["coarse"] + acc["exchange"])
        predicted = float(acc["fine_gain"] + acc["coarse_gain"] + acc["exchange_gain"])
        record.update(accepted=accepted, predicted=predicted)
        if include_counts:
            record.update(fine=int(acc["fine"]), coarse=int(acc["coarse"]), exchange=int(acc["exchange"]))
        for name in _POLISH_PASS_KEYS:
            record[name] = float(acc[name]) if name == "guard_shared_switches" else int(acc[name])
        if not accepted:
            return None, None, 0.0
        scores = self.per_sample(Xo, budget)
        actual = panel_objective(scores) - F
        record.update(full_delta=actual)
        if not (abs(actual - predicted) <= EXACT_GAIN_RELATIVE * max(1.0, abs(F)) + EXACT_GAIN_ABSOLUTE * accepted):
            raise InvariantError(
                f"founder refinement {self.name}: {pass_label} gains {predicted} do not match "
                f"the full rescoring {actual}"
            )
        if not actual > TOL:
            record.update(accepted=0, rescore_rejected=accepted)
            return None, None, 0.0
        return Xo, scores, actual

    def beam_escape(self, X, F, budget, convention, stores=None, *, potts=None, canonical_messages=None):
        """Polish: one exact acceptance pass over the beam bank of panel X at an ordinary fixed point (forward
        orientation, the search's content convention). Returns (panel or None, its per-sample scores, exact
        gain, record, the bank's fine offers as bridge precursors).

        The pass runs on the panel's canonical founder order (rows sorted by content, ties by index) and its
        outcome is mapped back, so an escape depends on the panel only up to founder labels."""
        order, canonical = _canonical_order(X)
        Yc, scores, gain, record, fine = self._beam_escape_canonical(
            canonical, F, budget, convention, stores, potts=potts, messages=canonical_messages
        )
        return _unpermute_panel(Yc, order), scores, gain, record, [(a, c, order[k], rows) for a, c, k, rows in fine]

    def _beam_escape_canonical(self, X, F, budget, convention, stores=None, *, potts=None, messages=None):
        """beam_escape on a panel in canonical founder order."""
        offers, beam_stats = self.beam.generate(X, budget, convention, stores=stores, potts=potts)
        fine = [(a, c, k, rows) for kind, a, c, k, rows in offers if kind == "fine"]
        record = dict(
            offers=len(offers),
            windows=int(beam_stats["windows"]),
            certified=int(beam_stats["certified"]),
            beam_cut=int(beam_stats["beam_cut"]),
            beam_binding=int(beam_stats["beam_binding"]),
            box_max_gap=float(beam_stats["box_max_gap"]),
            accepted=0,
        )
        if not offers:
            return None, None, 0.0, record, fine
        props = {}
        for kind, a, c, k, rows in offers:
            props.setdefault(a, []).append((_MOVE_CODES[kind], c, k, rows))
        fwd, bwd, fcnt, bcnt, _, bscale = self._resolve_messages(X, self.guarded, budget, messages)
        Y, scores, actual = self._run_polish_accept(
            X,
            F,
            budget,
            convention,
            props,
            self.window(self.forward, len(X), budget),
            record,
            "beam escape",
            fwd,
            bwd,
            fcnt,
            bcnt,
            bscale,
            guarded=self.guarded,
            include_counts=True,
        )
        return Y, scores, actual, record, fine

    def _score_candidates_indexed(self, haps, orient, win, fwd, bwd, bscale, part, budget):
        """Score one-founder candidates [(a, c, k, r), ...] via deduplicated boundary pools + candidate_gains_indexed.

        Deduplicating shared (a, c) boundary messages across variants cuts boundary-copy RAM by ~25x
        while producing bit-identical exact per-sample gains and sums."""
        ws = self.workspace
        states = fwd.shape[2]
        max_pool = max(3, BRIDGE_BATCH_BYTES // max(1, 8 * ws.samples * states))
        is_indexed = gains_kernels.candidate_gains is _DEFAULT_CANDIDATE_GAINS
        # Cap candidate count C per wave as well as unique boundary blocks so sums + per (16 * C * N bytes)
        # and unindexed fallback pools (24 * C * N * Q bytes) stay bounded in long_repair (R-RAM-1).
        max_wave = (
            max(1, GAIN_CARRY_BYTES // max(1, 16 * ws.samples))
            if is_indexed
            else max(1, BRIDGE_BATCH_BYTES // max(1, 24 * ws.samples * states))
        )
        out = [0.0] * len(part)
        span_sums = {}
        i0 = 0
        try:
            while i0 < len(part):
                fb_set = set()
                g_set = set()
                i1 = i0
                while i1 < len(part):
                    a, c, _, _ = part[i1]
                    n_fb = len(fb_set) + (0 if a in fb_set else 1)
                    n_g = len(g_set) + (0 if a in g_set else 1) + (0 if c in g_set or c == a else 1)
                    if i1 > i0 and (n_fb + n_g > max_pool or i1 - i0 >= max_wave):
                        break
                    fb_set.add(a)
                    g_set.add(a)
                    g_set.add(c)
                    i1 += 1
                wave = part[i0:i1]
                u_fb = sorted(fb_set)
                u_g = sorted(g_set)
                fb_map = {b: idx for idx, b in enumerate(u_fb)}
                g_map = {b: idx for idx, b in enumerate(u_g)}
                with budget.scope(sample_threads(ws.samples, budget)):
                    f_pool = np.ascontiguousarray(np.stack([fwd[b] for b in u_fb], axis=0))
                    g_pool = np.ascontiguousarray(np.stack([bwd[b] for b in u_g], axis=0))
                n_w = len(wave)
                f_idx = np.asarray([fb_map[a] for a, _, _, _ in wave], np.int64)
                gs_idx = np.asarray([g_map[a] for a, _, _, _ in wave], np.int64)
                ge_idx = np.asarray([g_map[c] for _, c, _, _ in wave], np.int64)
                fb = np.asarray([a for a, _, _, _ in wave], np.int64)
                eb = np.asarray([c for _, c, _, _ in wave], np.int64)
                focal = np.asarray([k for _, _, k, _ in wave], np.int64)
                ro = np.zeros(n_w + 1, np.int64)
                ro[1:] = np.cumsum(eb - fb)
                rows = np.concatenate([np.asarray(r, np.int64) for _, _, _, r in wave])
                sums = np.empty((n_w, ws.samples), np.float64)
                for m, (a, c, _, _) in enumerate(wave):
                    key_ac = (a, c)
                    s_vec = span_sums.get(key_ac)
                    if s_vec is None:
                        s_vec = np.zeros(ws.samples, np.float64)
                        for b in range(a, c):
                            s_vec += bscale[b]
                        span_sums[key_ac] = s_vec
                    sums[m] = s_vec
                with budget.scope(sample_threads(ws.samples, budget)):
                    if gains_kernels.candidate_gains is _DEFAULT_CANDIDATE_GAINS:
                        per = gains_kernels.candidate_gains_indexed(
                            haps,
                            orient.leaves,
                            win,
                            orient.offsets,
                            f_pool,
                            f_idx,
                            g_pool,
                            gs_idx,
                            ge_idx,
                            focal,
                            fb,
                            eb,
                            rows,
                            ro,
                            sums,
                        )
                    else:
                        per = gains_kernels.candidate_gains(
                            haps,
                            orient.leaves,
                            win,
                            orient.offsets,
                            np.ascontiguousarray(f_pool[f_idx]),
                            np.ascontiguousarray(g_pool[gs_idx]),
                            focal,
                            fb,
                            eb,
                            rows,
                            ro,
                            np.ascontiguousarray(g_pool[ge_idx]),
                            sums,
                        )
                for m in range(n_w):
                    out[i0 + m] = panel_objective(per[m])
                i0 = i1
        finally:
            if isinstance(fwd, (checkpoints.BoundaryMessages, checkpoints._LazyFlanks)):
                fwd.clear()
            if isinstance(bwd, (checkpoints.BoundaryMessages, checkpoints._LazyFlanks)):
                bwd.clear()
        return out

    def long_repair(self, X, F, budget, convention, stores=None, *, potts=None, canonical_messages=None):
        """Polish only: long one-founder moves at an ordinary fixed point.

        WindowBeam offers on Morgan-clamped long windows (target 12 cM in [16, 64] blocks, stride max(1, w // 4);
        the window's best path that differs from the incumbent per founder, offered when its surrogate gain exceeds
        the tie quantum). Each offer, and every variant of it whose rows on one private correction window
        (max(4, min(16, fine_window)) blocks) inside its changed span are replaced by one of
        LONG_DONORS screened founders' rows or the incumbent's (one private correction: a long surrogate optimum is
        often exact-F negative only through a short stretch), is a one-founder content candidate on the offer's
        window, scored exactly from the panel's messages (gains.candidate_gains_indexed). Per offer the best candidate
        above TOL (content order among those within the refine_F floor quantum of the best, respecting ``convention``)
        enters ONE acceptance pass as a coarse move, so the shared-junction guard applies; accepted gains are verified
        by full rescoring and must clear TOL. Candidates per offer O(window), each O(S L_w Q).

        Runs on canonical founder order (rows sorted by content, ties by index) and unpermutes the returned panel,
        so long_repair depends on the panel only up to founder labels. Returns (panel or None, its per-sample scores,
        exact gain, record)."""
        order, canonical = _canonical_order(X)
        Yc, scores, gain, record = self._long_repair_canonical(
            canonical, F, budget, convention, stores, potts=potts, messages=canonical_messages
        )
        return _unpermute_panel(Yc, order), scores, gain, record

    def _long_repair_canonical(self, X, F, budget, convention, stores=None, *, potts=None, messages=None):
        """long_repair on a panel in canonical founder order."""
        founders, blocks = X.shape
        X = np.ascontiguousarray(X, np.int64)
        rev = bool(convention)
        rw = self.refinement_windows
        long_window, long_stride, long_correction = rw.long_window, rw.long_stride, rw.long_correction
        starts = symmetric_window_starts(blocks, long_window, long_stride)
        templates = [("fine", a, min(blocks, a + long_window)) for a in starts]
        offers, beam_stats = self.beam.generate(
            X, budget, convention, templates=templates, width=LONG_BEAM_WIDTH, stores=stores, potts=potts
        )
        record = dict(
            offers=len(offers),
            windows=int(beam_stats["windows"]),
            beam_cut=int(beam_stats["beam_cut"]),
            beam_binding=int(beam_stats["beam_binding"]),
            candidates=0,
            repaired=0,
            accepted=0,
        )
        # Regenerate variants fresh in canonical founder order (respecting convention on ties).
        # Only same-candidate scalar gains are reused.
        cands = []
        corr_step = max(1, long_correction // 2)
        for _kind, a, c, k, rows in offers:
            base = np.asarray(rows, np.int64)
            changed = np.flatnonzero(base != X[k, a:c])
            if not len(changed):
                continue
            c0, c1 = a + int(changed[0]), a + int(changed[-1]) + 1
            agree = [
                (-int(np.count_nonzero(X[d, c0:c1] == base[c0 - a : c1 - a])), -d if rev else d, d)
                for d in range(founders)
                if d != k
            ]
            donors = [k] + [d for _, _, d in sorted(agree)[:LONG_DONORS]]
            variants = {tuple(base.tolist()): base}
            for off in symmetric_window_starts(c1 - c0, long_correction, corr_step):
                u = c0 + off
                v = min(c1, u + long_correction)
                for d in donors:
                    r = base.copy()
                    r[u - a : v - a] = X[d, u:v]
                    if not np.array_equal(r, X[k, a:c]):
                        variants.setdefault(tuple(r.tolist()), r)
            cands.extend((int(a), int(c), int(k), r) for r in variants.values())
        record["candidates"] = len(cands)
        if not cands:
            return None, None, 0.0, record
        fwd, bwd, fcnt, bcnt, _, bscale = self._resolve_messages(X, self.guarded, budget, messages)
        orient = self.forward
        win = self.window(orient, founders, budget)
        threads = max(1, int(budget.threads()))
        with budget.scope(threads):
            haps = orient.haps(X)
        gains, book = self._score_with_book(X, haps, orient, win, fwd, bwd, bscale, cands, stores, budget)
        del book, haps
        groups = {}
        for (a, c, k, r), gain in zip(cands, gains, strict=False):
            if gain > TOL:
                groups.setdefault((a, c, k), []).append((gain, r))
        best = {}
        for unit, members in groups.items():
            # The variants within the quantum of the best gain are tied: content (the rows) decides.
            tied = _top_class([gain for gain, _ in members])
            r = (max if rev else min)((members[i][1] for i in tied), key=lambda rows: tuple(rows.tolist()))
            best[unit] = (None, r)
        record["repaired"] = len(best)
        if not best:
            return None, None, 0.0, record
        # A long edit can absorb a shared crossover even without L1 context.
        # Only a positive offer needs switch costs. Keep the caller's plain
        # messages intact for the bridge and subsequent sweeps.
        if bcnt is None:
            fwd, bwd, fcnt, bcnt, _, bscale = self._full_messages(X, True, budget)
        props = {}
        for (a, c, k), (_, r) in sorted(best.items()):
            props.setdefault(a, []).append((MOVE_COARSE, c, k, r))
        Y, scores, actual = self._run_polish_accept(
            X, F, budget, convention, props, win, record, "long repair", fwd, bwd, fcnt, bcnt, bscale,
            guarded=True, include_counts=False,
        )
        return Y, scores, actual, record

    def message_bytes(self, founders, lex):
        """Bytes of the selected dense or checkpointed message set, including normalisers."""
        states = founders * (founders + 1) // 2
        samples = self.workspace.samples
        step = self.workspace.message_step or checkpoints.stride(founders, self.blocks, samples, self.guarded or lex)
        return (
            8
            * samples
            * (len(checkpoints.boundaries(self.blocks, step)) * states * (4 if lex else 2) + 2 * self.blocks)
        )

    def bridge(self, X, fine_props, budget, convention=None, stores=None, *, canonical_messages=None):
        """Bridge search of panel X (retained per W1-PROTO A20-11 KEEP verdict: <0.5% polish CPU)."""
        if not fine_props:
            return None
        return self.bridge_search(X, fine_props, budget, convention, stores, canonical_messages=canonical_messages)

    def bridge_search(self, X, fine_props, budget, convention=None, stores=None, *, canonical_messages=None):
        """The best fine-window/suffix bridge of panel X (forward block order), or None.

        At an ordinary fixed point the fine proposals of the sweep (the surrogate's window
        maximisers, rejected by exact acceptance) are bridge precursors whatever the sign of their
        exact gain: per fine window the precursor of largest exact gain (content order inside the refine_F floor quantum
        of it, respecting ``convention``) is applied privately, and every founder-pair suffix exchange at every cut
        inside the window is scored exactly from the private panel's local messages (prefix and suffix outside the
        window unchanged). The offer is precursor gain + exchange gain; the largest above TOL is returned (ties within
        the quantum: content order of (cut, pair, window, founder, rows), respecting ``convention``) as (panel,
        predicted exact gain, record). Runs on canonical founder order (rows sorted by content, ties by index) and
        maps the returned panel and record indices back to input founder labels. The caller verifies the gain by full
        rescoring."""
        if not fine_props:
            return None
        order, canonical = _canonical_order(X)
        inv_order = [0] * len(order)
        for pos, orig in enumerate(order):
            inv_order[orig] = pos
        canon_props = [(int(a), int(c), inv_order[int(k)], r) for a, c, k, r in fine_props]
        found = self._bridge_search_canonical(
            canonical, canon_props, budget, convention, stores, messages=canonical_messages
        )
        if found is None:
            return None
        Yc, gain, record = found
        u_orig, v_orig = sorted((int(order[int(record["pair"][0])]), int(order[int(record["pair"][1])])))
        record = dict(record, founder=int(order[int(record["founder"])]), pair=[u_orig, v_orig])
        return _unpermute_panel(Yc, order), gain, record

    def _bridge_search_canonical(self, X, fine_props, budget, convention=None, stores=None, *, messages=None):
        """bridge_search on a panel in canonical founder order."""
        ws = self.workspace
        founders, blocks = X.shape
        if founders < 2:
            return None
        X = np.ascontiguousarray(X, np.int64)
        rev = bool(convention)
        fwd, bwd, _, _, _, bscale = self._resolve_messages(X, False, budget, messages)
        orient = self.forward
        win = self.window(orient, founders, budget)
        offsets, leaves = orient.offsets, orient.leaves
        haps = fwd.haps
        focal = np.asarray([k for _, _, k, _ in fine_props], np.int64)
        fb = np.asarray([a for a, _, _, _ in fine_props], np.int64)
        eb = np.asarray([c for _, c, _, _ in fine_props], np.int64)
        row_offsets = np.zeros(len(fine_props) + 1, np.int64)
        row_offsets[1:] = np.cumsum([c - a for a, c, _, _ in fine_props])
        rows = np.concatenate([np.asarray(r, np.int64) for _, _, _, r in fine_props])
        content, book = self._score_with_book(X, haps, orient, win, fwd, bwd, bscale, fine_props, stores, budget)
        windows = {}
        for m, (a, c, _k, _r) in enumerate(fine_props):
            windows.setdefault((a, c), []).append(m)
        best = {}
        for (a, c), members in windows.items():
            # Precursors within the quantum of the largest exact gain are tied: content decides.
            tied = [members[i] for i in _top_class([content[m] for m in members])]
            m = (max if rev else min)(
                tied, key=lambda m: (int(fine_props[m][2]), tuple(int(x) for x in fine_props[m][3]))
            )
            best[(a, c)] = (None, m)
        pa, pb = gains_kernels.exchange_pairs(founders)
        ident = np.arange(fwd.shape[2], dtype=np.int64)
        offers = []
        evaluated = 0

        def evaluate(item, child):
            (a, c), (_, m), left, right = item
            k = int(focal[m])
            r = rows[row_offsets[m] : row_offsets[m + 1]]
            s0, s1 = int(offsets[a]), int(offsets[c])
            haps_y = np.ascontiguousarray(haps[:, s0:s1]).copy()
            for b in range(a, c):
                haps_y[k, offsets[b] - s0 : offsets[b + 1] - s0] = leaves[b][r[b - a]]
            found = []
            count = 0
            # A streaming window is private to this child. Resident log tables
            # are immutable and shared, as in independent fixed-K refits.
            with ws.windows.lease(founders):
                local_win = self.window(orient, founders, child)
                team = sample_threads(ws.samples, child)
                with child.scope(team):
                    local_f = kernels.forward_boundaries_local(haps_y, s0, local_win, offsets, left, a, c)
                    local_b, _ = kernels.backward_chain_local(haps_y, s0, local_win, offsets, right, ident, a, c)
                for cut in range(max(1, a), min(blocks - 1, c) + 1):
                    team = sample_threads(ws.samples, child)
                    parallel = gains_kernels.parallel_exchanges(ws.samples, founders, team)
                    with child.scope(team):
                        swap = gains_kernels.exchange_gains(
                            np.ascontiguousarray(local_f[cut - a]), np.ascontiguousarray(local_b[cut - a]), parallel
                        )
                    count += len(swap)
                    # Filter valid (> TOL) members of the top tie class before choosing by convention.
                    valid = [int(idx) for idx in _top_class(swap) if content[m] + float(swap[int(idx)]) > TOL]
                    if valid:
                        p = valid[-1] if rev else valid[0]
                        gain = content[m] + float(swap[p])
                        found.append(
                            (
                                (cut, int(pa[p]), int(pb[p]), a, c, k, tuple(int(x) for x in r)),
                                cut,
                                int(pa[p]),
                                int(pb[p]),
                                gain,
                                m,
                            )
                        )
            return found, count

        # Windows have no accepted edits in common: every trial starts from X.
        # Bound their aggregate scratch, and copy checkpoint flanks on the parent
        # thread before dispatch (MessageSet's reconstruction cache is mutable).
        pending = []
        cached = {}
        keys = {}
        for unit, choice in sorted(best.items()):
            a, c = unit
            _, m = choice
            found = None
            if book is not None:
                r = rows[row_offsets[m] : row_offsets[m + 1]]
                key = book.window_key(a, c, focal[m], r, content[m], reverse=rev)
                keys[unit] = key
                found = stores.lookup(stores.bridge, unit, key)
            if found is None:
                pending.append((unit, choice))
            else:
                # Only the local trial is retained. Current proposal index and
                # global offer ordering are reconstructed on every invocation.
                trials, count = found
                cached[unit] = (
                    [
                        ((cut, u, v, a, c, int(focal[m]), tuple(int(x) for x in fine_props[m][3])), cut, u, v, gain, m)
                        for cut, u, v, gain in trials
                    ],
                    count,
                )
        per_window = [
            2 * founders * int(ws.offsets[c] - ws.offsets[a])
            + 16 * (c - a + 2) * ws.samples * fwd.shape[2]
            + ws.windows.window_bytes()
            for (a, c), _ in pending
        ]
        first = 0
        while first < len(pending):
            stop, total = first, 0
            while stop < len(pending) and (stop == first or total + per_window[stop] <= BRIDGE_BATCH_BYTES):
                total += per_window[stop]
                stop += 1
            wave = [
                (unit, choice, np.ascontiguousarray(fwd[unit[0]]), np.ascontiguousarray(bwd[unit[1]]))
                for unit, choice in pending[first:stop]
            ]
            values = [None] * len(wave)
            for index, result in budget.concurrent(
                [lambda child, item=item: evaluate(item, child) for item in wave],
                label="founder_refinement bridge windows",
            ):
                values[index] = result
            for (unit, _), (found, count) in zip(pending[first:stop], values, strict=True):
                cached[unit] = found, count
                if book is not None:
                    stores.put(stores.bridge, unit, keys[unit], (tuple(entry[1:5] for entry in found), count))
            first = stop
        for unit in sorted(best):
            found, count = cached[unit]
            offers.extend(found)
            evaluated += count
        if not offers:
            return None
        # Offers within the quantum of the largest gain are tied: content order of (cut, pair, window, founder, rows).
        tied = [offers[i] for i in _top_class([offer[4] for offer in offers])]
        _, cut, u, v, gain, m = (max if rev else min)(tied, key=lambda offer: offer[0])
        Y = X.copy()
        Y[int(focal[m]), int(fb[m]) : int(eb[m])] = rows[row_offsets[m] : row_offsets[m + 1]]
        Y[[u, v], cut:] = Y[[v, u], cut:]
        record = dict(
            window=[int(fb[m]), int(eb[m])],
            founder=int(focal[m]),
            precursor_gain=float(content[m]),
            cut=int(cut),
            pair=[u, v],
            predicted=float(gain),
            windows=len(best),
            exchanges_evaluated=int(evaluated),
        )
        return Y, float(gain), record

    def _sweep_inputs(
        self,
        X,
        budget,
        cache,
        held=None,
        convention=None,
        lex=None,
        prefix=None,
        tag=None,
        sigma=None,
        shared=None,
        *,
        share_stage1=True,
        fixing_probe_cap=0,
    ):
        """The messages of panel X and its window proposals (pure functions of the panel and the convention).

        sigma: the label map of the previous pass's suffix exchanges (_block_labels) or None: the held
        messages and the proposal cache are restated in it. shared: this search's sweep-0 inputs from
        _shared_sweep0 (its own message set and the templates' convention-free stage) or None."""
        stage1 = None
        framed_keys = None
        if shared is not None:
            message_state, stage1 = shared["messages"], shared["stage1"]
            framed_keys = shared.get("framed_keys")
        else:
            message_state = self._messages(X, budget, held, lex, sigma)
            if self.verify_reuse and sigma is not None and held is not None:
                self._verify_messages(X, message_state, budget)
        if sigma is not None:
            cache.relabel(self.windows.spans, sigma)
        proposals, stats = self.proposals(
            X,
            message_state[0],
            message_state[1],
            budget,
            cache,
            convention,
            prefix,
            tag,
            stage1=stage1,
            framed_keys=framed_keys,
            share_stage1=share_stage1,
            fixing_probe_cap=fixing_probe_cap,
        )
        return dict(
            messages=message_state,
            proposals=proposals,
            stats=stats,
        )

    def _verify_messages(self, X, message_state, budget):
        """verify_reuse: the relabelled message update must equal the full computation bit for bit."""
        full = self._full_messages(X, message_state[2] is not None, budget)
        for name, x, y in zip(("fwd", "bwd", "fcnt", "bcnt", "fscale", "bscale"), message_state, full, strict=True):
            x, y = getattr(x, "data", x), getattr(y, "data", y)
            if (x is None) != (y is None) or (x is not None and not np.array_equal(x, y)):
                raise InvariantError(f"founder refinement {self.name}: relabelled message update differs ({name})")

    def _verify_restated(self, X, fwd, bwd, budget, cache, convention, results, *, fixing_probe_cap=0):
        """verify_reuse: every restated proposal-cache hit is solved afresh and must equal the restatement (rows,
        focal diagnostics and the template's work receipt), except its order-sensitive focals, which the search
        solves afresh anyway (counted in cache.verify_flagged, and in verify_flagged_differ when the restatement
        would have differed); the fresh result is kept."""
        from .work_limit import WindowWorkState

        clone = copy.copy(self.windows)
        clone.work = WindowWorkState(self.windows.work.source_start)
        hits = list(cache.restated_hits)
        fix_kw = {"fixing_probe_cap": int(fixing_probe_cap)} if fixing_probe_cap > 0 else {}
        fresh = budget.thread_map(
            lambda index: clone.solve(index, X, fwd, bwd, convention, **fix_kw),
            hits,
            label="founder_refinement window solves",
        )
        names = ("certified", "dp", "frontier", "fixing_dps", "fallback", "status", "seeded_tie")
        for index, value in zip(hits, fresh, strict=True):
            old = results[index]
            flagged = set(cache.partial_hits.pop(index, ()))
            if template_receipt(old[0][5]) != template_receipt(value[0][5]):
                raise InvariantError(
                    f"founder refinement {self.name}: restated work receipt differs (template {index})"
                )
            for x, y in zip(old, value, strict=True):
                same = x[:4] == y[:4] and (x[4] is None) == (y[4] is None)
                same = same and (x[4] is None or np.array_equal(x[4], y[4]))
                same = same and all(x[5].get(name) == y[5].get(name) for name in names)
                if int(y[3]) in flagged:
                    cache.verify_flagged += 1
                    cache.verify_flagged_differ += int(not same)
                elif not same:
                    raise InvariantError(
                        f"founder refinement {self.name}: restated window result differs (template {index}, "
                        f"focal {y[3]})"
                    )
            results[index] = value
            cache.keep(index, value)

    def _shared_sweep0(self, start, budget):
        """What a fit's two searches share in sweep 0: the start panel's full messages (computed once; the
        reverse-first search takes a private copy) and the convention-free solve stage (WindowSolver.stage1) of
        every template that the component's window store does not already hold in both conventions (a held one is
        taken from the store), both pure functions of the start panel. Returns {first: {messages, stage1}}; each
        search pops its own entry, so nothing stays referenced beyond its sweep 0."""
        X = np.ascontiguousarray(start, np.int64).copy()
        lex = self.guarded
        arrays = self._full_messages(X, lex, budget)
        spans = self.windows.spans
        fwd = arrays[0].lazy_flanks()
        bwd = arrays[1].lazy_flanks()
        lazy_flanks = isinstance(fwd, checkpoints._LazyFlanks) or isinstance(bwd, checkpoints._LazyFlanks)
        windows = self.windows
        store = self._window_store
        needed = []
        framed_keys = None
        try:
            if store is None:
                needed = list(range(len(spans)))
            else:
                if lazy_flanks:
                    with budget.scope(sample_threads(self.workspace.samples, budget)):
                        framed_keys = [store.framed_keys_all(i, *spans[i], X, fwd, bwd) for i in range(len(spans))]
                else:
                    framed_keys = [store.framed_keys_all(i, *spans[i], X, fwd, bwd) for i in range(len(spans))]
                for i, (k_f, k_t, _, _, _) in enumerate(framed_keys):
                    if not (store.holds(k_f) and store.holds(k_t)):
                        needed.append(i)
            sizes = [windows.template_bytes(*windows.templates[i], self.workspace.samples, len(X)) for i in needed]

            def run_stage1(index, team=None, split=1):
                if store is None:
                    return self._stage1_chunked(windows, index, X, fwd, bwd, team=team, split=split)
                _, _, s1_key, s1_order, s1_pos = framed_keys[index]
                return self._get_stage1(
                    store, index, s1_key, s1_order, s1_pos, X, fwd, bwd, team=team, split=split, claim=True
                )

            solved = _dispatch_templates(
                budget,
                needed,
                sizes,
                lambda i: windows.focal_chunk_cap(i, self.workspace.samples, len(X)),
                run_stage1,
            )
        finally:
            if isinstance(fwd, checkpoints._LazyFlanks):
                fwd.clear()
            if isinstance(bwd, checkpoints._LazyFlanks):
                bwd.clear()
        stage1 = [None] * len(spans)
        for i, value in zip(needed, solved, strict=True):
            stage1[i] = value
        copy_of = _copy_messages(arrays)
        return {
            "fwd": dict(messages=arrays, stage1=stage1, framed_keys=framed_keys),
            "rev": dict(messages=copy_of, stage1=stage1, framed_keys=framed_keys),
        }

    @staticmethod
    def _stage1_chunked(windows, index, X, fwd, bwd, team=None, split=1):
        """Run WindowSolver.stage1 across interleaved focal chunks when the template's team/split > 1."""
        founders = len(X)
        samples = int(fwd.shape[1]) if hasattr(fwd, "shape") else int(next(iter(fwd.values())).shape[0])
        chunks = 1
        if team is not None:
            chunks = min(
                founders,
                max(int(team.threads()), int(split)),
                windows.focal_chunk_cap(index, samples, founders),
            )
        if chunks <= 1:
            return windows.stage1(index, X, fwd, bwd)
        kind, a, c = windows.templates[index]
        if kind == "fine":
            emissions = proposals_mod.slice_list(windows.emissions, a, c)
            cols = X[:, a:c].T
            sizes = windows.sizes[a:c]
            start, end = fwd[a], bwd[c]
        else:
            emissions, cols, sizes, _, a0, c0 = windows._coarse_problem(X, a, c)
            start, end = fwd[a0], bwd[c0]
        end = np.maximum(end, end.max(axis=1, keepdims=True) - windows.penalty)
        width = len(emissions)
        bins = max(int(array.shape[2]) for array in emissions)
        rows = max(map(int, sizes))
        proposals_mod.check_alphabet_bound(rows, founders, context="WindowSolver")
        height = max(founders, rows)
        work_budget = windows.work_coefficient * samples * width * bins * bins * height**3
        store_limit = proposals_mod._store_limit(samples, founders)
        cols = np.ascontiguousarray(cols, np.int64)
        sizes_arr = np.asarray(sizes, np.int64)
        focals = np.arange(founders, dtype=np.int64)
        parts = [np.ascontiguousarray(focals[k::chunks]) for k in range(chunks)]

        account = (work_budget, samples, width, founders, rows, bins, proposals_mod.HYBRID_FRONTIER)
        full_units, chunk_units = proposals_mod._chunk_work_units(account, chunks)

        def run_part(chosen, limit_units=chunk_units):
            work = proposals_mod._new_work(*account, limit_units=limit_units)
            try:
                code, value, paths, frontier = proposals_mod.solve_template_stage1(
                    emissions, cols, sizes_arr, chosen, windows.penalty, start, end, int(store_limit), work
                )
            except RuntimeError:
                if work[2] != proposals_mod.WORK_LIMIT:
                    raise
                return None, None, None, None, work
            return code, value, paths, frontier, work

        chunk_results = team.thread_map(run_part, parts, label="founder_refinement stage1 focal chunks")
        work = None
        final_pairs = list(zip(parts, chunk_results, strict=True))
        if all(res[0] is not None for res in chunk_results):
            work = proposals_mod._merge_work_chunks([res[4] for res in chunk_results], total_budget=full_units)
        elif chunk_units < full_units:
            ws_slot = proposals_mod.WINDOW_SHARED
            ok_pairs = [(p, r) for p, r in final_pairs if r[0] is not None]
            bad_parts = [p for p, r in final_pairs if r[0] is None]
            if ok_pairs and bad_parts:
                shared_one = int(ok_pairs[0][1][4][ws_slot]) + int(ok_pairs[0][1][4][ws_slot + 1])
                ok_non = sum(int(r[4][1]) - int(r[4][ws_slot]) - int(r[4][ws_slot + 1]) for _, r in ok_pairs)
                spent_all = sum(int(r[4][1]) - int(r[4][ws_slot]) - int(r[4][ws_slot + 1]) for r in chunk_results)
                if spent_all + shared_one <= full_units and ok_non < full_units:
                    rem = np.ascontiguousarray(np.concatenate(bad_parts))
                    retry_res = run_part(rem, limit_units=full_units - ok_non)
                    if retry_res[0] is not None:
                        final_pairs = [*ok_pairs, (rem, retry_res)]
                        work = proposals_mod._merge_work_chunks([r[4] for _, r in final_pairs], total_budget=full_units)
        if work is None:
            return windows.stage1(index, X, fwd, bwd)
        code = np.empty(founders, np.int64)
        value = np.empty(founders, np.float64)
        paths = np.empty((founders, width), np.int64)
        frontier = np.empty(founders, np.int64)
        for chosen, (c_p, v_p, p_p, f_p, _) in final_pairs:
            code[chosen] = c_p
            value[chosen] = v_p
            paths[chosen] = p_p
            frontier[chosen] = f_p
        return dict(code=code, value=value, paths=paths, frontier=frontier, work=work, limited=False)

    # ------------------------------------------------------------------ fixed-K fit
    def converge(
        self, start, label: str, budget: RefinementExecution, polish: bool = False, *, ordinal=None, fixing_probe_cap=0
    ) -> Fit:
        """Run one pre-bound fit scope and seal it only after every direction joins."""
        ordinal = self.bind_fits(1, [(label, start, "polish" if polish else "fit")])[0] if ordinal is None else ordinal
        self.windows.work.begin_fit(ordinal)
        try:
            return self._converge(start, label, budget, polish, ordinal, fixing_probe_cap=fixing_probe_cap)
        finally:
            self.windows.work.end_fit(ordinal)

    def _converge(self, start, label, budget, polish, ordinal, *, fixing_probe_cap=0):
        """C(start): the better of the forward-first search (default content-order convention) and the
        reverse-first search (reversed convention) (module docstring). Both run concurrently, each with its share
        of the budget; the higher exact F is kept (tie classes of F; within a class the canonically smaller panel,
        flagged as tied_panels when the panels differ). Returns a Fit whose rows are in canonical founder order.

        A fit is computed once per (label, start panel) token for the component: a completed one is taken from the
        shared ledger, and one that another count history is computing at the moment is waited for (if that
        computation fails, a waiter computes it). Every request is listed in the branch ledger's requests, from
        which count_pass reports the sequential driver's reuse."""
        fix_cap = max(0, int(fixing_probe_cap))
        start_key = tie_rules.panel_key(start)
        token = (label, start_key, fix_cap) if fix_cap else (label, start_key)
        with self.ledger.lock:
            self.ledger.requests.append(token)
        while True:
            with self.ledger.lock:
                cached = self.ledger.fits.get(token)
                if cached is not None:
                    self.reused_fits += 1
                    break
                event = self.ledger.inflight.get(token)
                if event is None:
                    self.ledger.inflight[token] = threading.Event()
                    cached = None
                    break
            event.wait()
        if cached is not None:
            return self._choose_fit(token, cached)
        try:
            return self._converge_token(
                token, start, label, budget, polish, ordinal, fixing_probe_cap=fixing_probe_cap
            )
        finally:
            with self.ledger.lock:
                event = self.ledger.inflight.pop(token)
            event.set()

    def _converge_token(self, token, start, label, budget, polish, ordinal, *, fixing_probe_cap=0):
        """_converge of a token this thread owns (no completed fit in the ledger)."""
        fix_cap = max(0, int(fixing_probe_cap))
        done = self._load(f"{label}.done")
        if (
            done is not None
            and int(done.get("fixing_probe_cap", 0)) == fix_cap
            and (not done["summary"].get("tied_panels") or "variants" in done)
        ):
            # The fit's own tie-class decisions count once per computed fit, resumed or not.
            if self.counter is not None:
                for kind, decisions, inside_tie, wide, boundary in done["tie_counts"]:
                    self.counter.add_counts(kind, decisions, inside_tie, wide, boundary)
            payloads = done.get("variants", (done,))
            variants = tuple(
                Fit(
                    np.asarray(item["rows"], np.int64).copy(),
                    _fit_summary(item["summary"]),
                    tuple(WeakJunction(*entry) for entry in item["weak_junctions"]),
                )
                for item in payloads
            )
            with self.ledger.lock:
                self.ledger.fits[token] = variants
            return self._choose_fit(token, variants)
        # The two searches differ in their start direction and in their content-order convention
        # (forward-first: the default order, reverse-first: the reversed one), so the kept fit is the better of
        # both conventions rather than a product of one (equal F with different panels: flagged tied_panels).
        # Their sweep-0 proposals differ. What does not depend on direction or convention is computed once: the
        # initial exact objective and, when neither search resumes, the start panel's messages and every
        # template's convention-free solve stage (_shared_sweep0).
        initial_scores = self.per_sample(start, budget)
        shared = None
        if not polish and not self.verify_reuse and self._fresh_searches(label):
            shared = self._shared_sweep0(start, budget)
        if polish:
            # Polish fits run the forward-first search only, with the whole budget (its extra move families
            # dominate its cost; the count pass's fits keep the best of two). No reverse search runs: the
            # summary aggregates the executed search only and records F_rev as None.
            for _, result in budget.concurrent(
                [
                    lambda child: self._converge_direction(
                        start, label, "fwd", child, initial_scores, polish, ordinal, fixing_probe_cap=fixing_probe_cap
                    )
                ],
                label="founder_refinement searches",
            ):
                X_fwd, fwd = result
            X_rev, rev = None, None
        else:
            searches = [None, None]
            for index, result in budget.concurrent(
                [
                    lambda child, first=first: self._converge_direction(
                        start,
                        label,
                        first,
                        child,
                        initial_scores,
                        polish,
                        ordinal,
                        shared,
                        fixing_probe_cap=fixing_probe_cap,
                    )
                    for first in ("fwd", "rev")
                ],
                label="founder_refinement searches",
            ):
                searches[index] = result
            (X_fwd, fwd), (X_rev, rev) = searches
        executed = (fwd,) if rev is None else (fwd, rev)
        # This fit's own tie-class decisions: added to the component's counter and kept in its done record, so
        # that a component resumed from the record reports the same tie counts.
        fit_ties = ties.TieCounter()
        chosen = "fwd"
        tied_panels = ()
        tied_scores = tied_switches = ()
        minimum_switches = None
        result = None
        if rev is not None:
            # Tie classes of the two exact F (quantum at |F|); within a class the canonically smaller
            # panel (sorted rows, compared as row tuples) is kept.
            values = [float(fwd["F"]), float(rev["F"])]
            contents = [tie_rules.panel_key(X_fwd), tie_rules.panel_key(X_rev)]
            scale = max(abs(v) for v in values)
            quantum = tie_rules.quantum("refine_F", scale)
            result = ties.fixed_policy("assembly.refine_converge", quantum, reverse=self.reverse).classes(
                values, content=contents, descending=True
            )
            tie_rules.add_decision(
                fit_ties,
                "assembly.refine_converge",
                result,
                values,
                quantum,
                tie_rules.motion("refine_F", scale),
                descending=True,
            )
            if self.census_prefix is not None:
                tie_rules.census(
                    "assembly.refine_converge", f"{self.census_prefix}/{label}", [-v for v in values], sink=self.census
                )
            chosen = ("fwd", "rev")[result.winner]
        if result is not None and result.tied_winner and contents[0] != contents[1]:
            tied_panels = tuple(sorted(contents))
            counts = [self.minimum_switches(X, budget) for X in (X_fwd, X_rev)]
            minimum_switches = min(counts)
            eligible = [i for i in result.order if counts[i] == minimum_switches]
            chosen = ("fwd", "rev")[eligible[0]]
            by_panel = {
                content: (value, count) for content, value, count in zip(contents, values, counts, strict=False)
            }
            tied_scores = tuple(by_panel[panel][0] for panel in tied_panels)
            tied_switches = tuple(by_panel[panel][1] for panel in tied_panels)
            fit_ties.note("assembly.refine_converge.symmetric", inside_tie=True)
        if self.counter is not None:
            self.counter.merge(fit_ties)
        X, kept = (X_rev, rev) if chosen == "rev" else (X_fwd, fwd)
        # Canonical founder order of the fit (weak-junction founder pairs follow the permutation).
        X, order = tie_rules.canonical_rows(np.asarray(X, np.int64))
        inverse = np.empty(len(order), dtype=np.int64)
        inverse[order] = np.arange(len(order), dtype=np.int64)
        scores = {first: self.ledger.fit_scores.pop(f"{label}.{first}", None) for first in ("fwd", "rev")}
        if scores[chosen] is not None:
            self.ledger.fit_scores[label] = scores[chosen]
            self.ledger.publish_score(tie_rules.panel_key(X), scores[chosen])
        summary = FitSummary(
            label=label,
            founders=int(kept["founders"]),
            F0=float(kept["F0"]),
            F=float(kept["F"]),
            converged=bool(kept["converged"]),
            sweeps=int(kept["sweeps"]),
            first=chosen,
            F_fwd=float(fwd["F"]),
            F_rev=None if rev is None else float(rev["F"]),
            max_frontier=int(kept["max_frontier"]),
            frontier_fallbacks=int(kept["frontier_fallbacks"]),
            accepted=FitAcceptanceTotals(**kept["accepted"]),
            max_deviation=float(kept["max_deviation"]),
            tied_panels=tied_panels,
            tied_scores=tied_scores,
            tied_switches=tied_switches,
            minimum_switches=minimum_switches,
            work_counters=FitWorkCounters(
                **{
                    name: sum(search.get("work_counters", {}).get(name, 0) for search in executed)
                    for name in _PROPOSAL_WORK_KEYS + _WORK_KEYS
                }
            ),
        )
        weak = tuple(
            WeakJunction(first, last, tuple(sorted((int(inverse[pair[0]]), int(inverse[pair[1]])))), gain)
            for first, last, pair, gain in kept["weak_junctions"]
        )
        variants = [Fit(X, summary, weak)]
        if tied_panels:
            other_name = "fwd" if chosen == "rev" else "rev"
            other_X, other = (X_fwd, fwd) if other_name == "fwd" else (X_rev, rev)
            other_X, order = tie_rules.canonical_rows(np.asarray(other_X, np.int64))
            inverse = np.empty(len(order), np.int64)
            inverse[order] = np.arange(len(order), dtype=np.int64)
            other_weak = tuple(
                WeakJunction(first, last, tuple(sorted((int(inverse[pair[0]]), int(inverse[pair[1]])))), gain)
                for first, last, pair, gain in other["weak_junctions"]
            )
            other_summary = replace(
                summary,
                F=float(other["F"]),
                first=other_name,
                converged=bool(other["converged"]),
                sweeps=int(other["sweeps"]),
                max_frontier=int(other["max_frontier"]),
                frontier_fallbacks=int(other["frontier_fallbacks"]),
                accepted=FitAcceptanceTotals(**other["accepted"]),
                max_deviation=float(other["max_deviation"]),
                minimum_switches=self.minimum_switches(other_X, budget),
            )
            variants.append(Fit(other_X, other_summary, other_weak))
            if scores[other_name] is not None:
                self.ledger.publish_score(tie_rules.panel_key(other_X), scores[other_name])
        payloads = [
            dict(
                rows=fit.rows.astype(np.int32),
                summary=vars(fit.summary).copy(),
                weak_junctions=[tuple(vars(item).values()) for item in fit.weak_junctions],
            )
            for fit in variants
        ]
        tie_counts = [
            [entry.kind, entry.decisions, entry.inside_tie, entry.wide, entry.boundary]
            for entry in fit_ties.record().entries
        ]
        done_payload = dict(payloads[0], variants=payloads, tie_counts=tie_counts)
        if fix_cap:
            done_payload["fixing_probe_cap"] = fix_cap
        self._save(f"{label}.done", done_payload)
        with self.ledger.lock:
            self.ledger.fits[token] = tuple(variants)
        return self._choose_fit(token, variants)

    def _fresh_searches(self, label):
        """Neither search of fit `label` has a record (sweep 0 is shared only when both compute it)."""
        if self.records is None:
            return True
        return all(
            self._load(f"{label}.{first}.done") is None and self._load(f"{label}.{first}.sweep0") is None
            for first in ("fwd", "rev")
        )

    def _converge_direction(
        self,
        start,
        label,
        first,
        budget,
        initial_scores=None,
        polish=False,
        ordinal=None,
        shared=None,
        *,
        fixing_probe_cap=0,
    ):
        """_search under one window lease of the panel's K: every kernel of the search reads the same
        streaming window (stages.assembly.storage.Windows.lease; nothing for a resident component)."""
        with self.workspace.windows.lease(len(start)):
            # The search's own sweep-0 inputs leave the shared dict here; _handed empties this frame's holder so the
            # search alone references them and drops them after its sweep 0 (a reference kept in this frame would hold
            # that message set for the whole search).
            mine = None if shared is None else shared.pop(first)
            return self._search(
                start, label, first, budget, initial_scores, polish, ordinal, _handed(mine),
                fixing_probe_cap=fixing_probe_cap,
            )

    def _search(
        self,
        start,
        label,
        first,
        budget,
        initial_scores=None,
        polish=False,
        ordinal=None,
        shared=None,
        *,
        fixing_probe_cap=0,
    ):
        """One search from start: sweeps until one accepts nothing (or the reported sweep limit);
        the first pass runs forward (first "fwd") or reversed ("rev"), later passes alternate.
        Records <label>.<first>.sweep<n> (that sweep's state and history entry) and .done.
        Initial exact scores may be shared; direction-dependent proposals never are.
        Returns (rows int64 K x B, search record dict)."""
        fix_cap = max(0, int(fixing_probe_cap))
        # A count fit's window-store keys are tracked under its fit token, so that adopting it can pin them.
        tag = None if polish else WindowStore.tag_digest(label, tie_rules.panel_key(start))
        label = f"{label}.{first}"
        done = self._load(f"{label}.done")
        if done is not None and int(done.get("fixing_probe_cap", 0)) == fix_cap:
            return np.asarray(done["rows"], np.int64).copy(), done["record"]
        X = np.ascontiguousarray(start, np.int64).copy()
        founders, blocks = X.shape
        # Per-sample scores of the current panel X, while known: a pass that accepts nothing leaves
        # the panel, hence its scores, unchanged.
        current = self.per_sample(X, budget) if initial_scores is None else initial_scores
        F0 = panel_objective(current)
        F, history, junctions, converged, sweep = F0, [], (), False, 0
        # Each direction owns its proposal cache: the two conventions' proposals differ from sweep 0.
        cache = ProposalCache()
        # This polish search owns its last-problem slots; a slot miss consults the answers every polish
        # fit of the component shared (identical framed problems). A resumed search starts with empty
        # slots; no store enters the ledger or a scientific record.
        stores = PolishStores(beam=self.beam) if polish else None
        if stores is not None:
            stores.share = self._polish_share
        # This search's own messages of the panel its last sweep started from, updated in place by
        # the next sweep: (panel, messages); a reversed pass keeps their forward half only, so the
        # search holds no more message arrays than its forward passes do.
        held = None
        # Lazy lexicographic sweeps: a guarded sweep runs its pass on plain messages
        # unless the previous sweep read switch costs; the plain pass stops at the first coarse
        # item above TOL and the sweep is then run guarded (same decisions, see accept_pass). A
        # search's first sweep starts lexicographic (it reads switch costs in ~95% of searches).
        lex_next = True
        limit = self.config.sweep_limit
        resumed = 0
        # The label map the last pass's suffix exchanges left (None: no exchange), and this search's standing-offer
        # gain tables by pass orientation.
        sigma = None
        tables = {}
        while sweep < limit:
            saved = self._load(f"{label}.sweep{sweep}")
            if saved is None or int(saved.get("fixing_probe_cap", 0)) != fix_cap:
                break
            X = np.asarray(saved["rows"], np.int64).copy()
            F = saved["F"]
            history.append(SweepHistory(**saved["entry"]) if isinstance(saved["entry"], dict) else saved["entry"])
            junctions = tuple(WeakJunction(*item) for item in saved["junctions"])
            current = None
            sweep += 1
            resumed += 1
            if saved["entry"]["accepted"] == 0:
                converged = True
                break
        while not converged and sweep < limit:
            inputs = self._sweep_inputs(
                X,
                budget,
                cache,
                held,
                convention=(first == "rev"),
                lex=self.guarded and lex_next,
                prefix=(ordinal, int(first == "rev"), sweep),
                tag=tag,
                sigma=sigma,
                shared=shared if (sweep == 0 and resumed == 0) else None,
                share_stage1=not polish,
                fixing_probe_cap=fixing_probe_cap,
            )
            shared = sigma = None
            held = None
            lex = inputs["messages"][2] is not None
            fwd, bwd, fcnt, bcnt, fscale, bscale = inputs["messages"]
            proposals, stats = inputs["proposals"], inputs["stats"]
            del inputs
            reverse = (sweep % 2 == 1) if first == "fwd" else (sweep % 2 == 0)
            fine_props = [(a, c, k, rows) for kind, a, c, k, rows in proposals if kind == "fine"]
            props = {}
            for kind, a, c, k, rows in proposals:
                if reverse:
                    props.setdefault(blocks - c, []).append((_MOVE_CODES[kind], blocks - a, k, rows[::-1].copy()))
                else:
                    props.setdefault(a, []).append((_MOVE_CODES[kind], c, k, rows))
            lex_aborts = 0
            table = tables.get(reverse)
            if table is None:
                table = tables[reverse] = gain_cache(self._gain_slots(), self.workspace.samples)
                table[5][1] = int(self.verify_reuse)
            table[5][2] = sweep + 1
            while True:
                exchanges = []
                with budget.scope(sample_threads(self.workspace.samples, budget)):
                    if reverse:
                        # The reversed pass stores the clamped forward messages; their per-block
                        # normalisers are the forward ones in reversed block order. Retain bwd/bcnt/bscale
                        # for incremental early-stop on the next sweep (F013); when eager dense clamping
                        # plus retained bwd would exceed MESSAGE_BYTES, clamp lazily per boundary.
                        orientation = self._reversed
                        entering = self.boundary_costs(founders, budget)
                        half_bytes = fwd.nbytes + (fcnt.nbytes if fcnt is not None else 0)
                        lazy_rev = fwd.dense and (3 * half_bytes > checkpoints.MESSAGE_BYTES)
                        stored = fwd.reversed(entering, lazy=lazy_rev)
                        stored_cnt = stored.counts
                        stored_scale = np.ascontiguousarray(fscale[::-1])
                        Xo = np.ascontiguousarray(X[:, ::-1])
                        start_fwd = start_fcnt = None
                        kept = (fwd, bwd, fcnt, bcnt, fscale, bscale)
                    else:
                        orientation, stored, stored_cnt, stored_scale = self.forward, bwd, bcnt, bscale
                        Xo = X.copy()
                        start_fwd, start_fcnt = fwd, fcnt
                        kept = (fwd, bwd, fcnt, bcnt, fscale, bscale)
                acc, gains, pairs = accept_pass(
                    orientation,
                    Xo,
                    stored,
                    stored_cnt,
                    stored_scale,
                    props,
                    self.window(orientation, founders, budget),
                    lex,
                    budget,
                    start_fwd=start_fwd,
                    start_fcnt=start_fcnt,
                    scale=abs(F),
                    reverse=(first == "rev"),
                    optimistic=self.guarded and not lex,
                    exchanges=exchanges,
                    gain_table=table,
                )
                if not acc["lex_abort"]:
                    break
                # The plain pass met a coarse candidate above TOL: the sweep's lexicographic messages.
                lex_aborts += 1
                del stored, stored_cnt, stored_scale, start_fwd, start_fcnt, kept, Xo
                del fwd, bwd, fcnt, bcnt, fscale, bscale
                message_state = self._messages(X, budget, None, lex=True)
                fwd, bwd, fcnt, bcnt, fscale, bscale = message_state
                del message_state
                lex = True
            del fwd, bwd, fcnt, bcnt, fscale, bscale
            lex_next = lex and acc["lex_items"] > 0
            acc["lex_abort"] = lex_aborts
            del stored, stored_cnt, stored_scale, start_fwd, start_fcnt
            held = (X, kept)
            del kept
            X = np.ascontiguousarray(Xo[:, ::-1]) if reverse else Xo
            if exchanges:
                sigma = _block_labels(exchanges, founders, blocks, reverse)
            if table[5][10]:
                raise InvariantError(f"founder refinement {self.name}.{label}:{sweep}: cached gains differ (verify)")
            accepted = acc["fine"] + acc["coarse"] + acc["exchange"]
            if accepted or current is None:
                current = self.per_sample(X, budget)
            F_new = panel_objective(current)
            accounted = acc["fine_gain"] + acc["coarse_gain"] + acc["exchange_gain"]
            deviation = F_new - (F + accounted)
            # Exactness check of the accepted gains: a relative allowance in F's scale plus a rounding
            # allowance per accepted move (each accepted gain is its own floating-point sum).
            if abs(deviation) > EXACT_GAIN_RELATIVE * max(1.0, abs(F_new)) + EXACT_GAIN_ABSOLUTE * accepted:
                raise InvariantError(
                    f"founder refinement {self.name}.{label}:{sweep}: exact F changed by "
                    f"{F_new - F}, accepted local gains {accounted}"
                )
            acc.update(
                bridge=0,
                bridge_gain=0.0,
                escape=0,
                escape_gain=0.0,
                escape_offers=0,
                escape_windows=0,
                escape_beam_cut=0,
                escape_beam_binding=0,
                long=0,
                long_gain=0.0,
                long_offers=0,
                long_windows=0,
                long_beam_cut=0,
                long_beam_binding=0,
                long_candidates=0,
            )
            bridge_record = None
            if accepted == 0 and polish:
                # Reuse fixed-point Potts messages and exact held messages across beam_escape,
                # long_repair, and bridge_search (~70% reduction in fixed-point message CPU).
                X_fp = X
                fp_order, fp_canonical = _canonical_order(X_fp)
                fp_is_ident = fp_order == list(range(founders))
                potts_canon = self.beam.potts_messages(fp_canonical, budget)
                fp_msgs_box = [None]
                fp_relabelled = [False]

                def get_canon_msgs():
                    if fp_msgs_box[0] is not None:
                        return fp_msgs_box[0]
                    h_msgs = held[1]
                    if h_msgs[1] is not None and (not self.guarded or h_msgs[2] is not None):
                        msgs = h_msgs
                    else:
                        msgs = self._messages(X_fp, budget, held, lex=self.guarded)
                    if not fp_is_ident:
                        sigma_c = np.broadcast_to(np.asarray(fp_order, np.int64), (blocks, founders))
                        _relabel_messages(msgs[0], msgs[1], msgs[2], msgs[3], sigma_c)
                        with budget.scope(sample_threads(self.workspace.samples, budget)):
                            canon_haps = self.forward.haps(fp_canonical)
                        msgs[0].haps = msgs[1].haps = canon_haps
                        msgs[0].clear()
                        msgs[1].clear()
                        fp_relabelled[0] = True
                    fp_msgs_box[0] = msgs
                    return msgs

                # Polish: a beam escape pass at the ordinary fixed point (beam_escape); its fine
                # offers are the bridge precursors.
                if "beam_escape" in self.__dict__:
                    Y, scores, gain, escape_record, fine_props = self.beam_escape(
                        X, F_new, budget, first == "rev", stores
                    )
                else:
                    Y, scores, gain, escape_record, fine_props = self.beam_escape(
                        X,
                        F_new,
                        budget,
                        first == "rev",
                        stores,
                        potts=potts_canon,
                        canonical_messages=get_canon_msgs,
                    )
                acc.update(
                    escape_offers=escape_record["offers"],
                    escape_windows=escape_record["windows"],
                    escape_beam_cut=escape_record["beam_cut"],
                    escape_beam_binding=escape_record["beam_binding"],
                )
                # The escape pass's own cap and guard counters join the sweep's.
                for name in _POLISH_PASS_KEYS:
                    acc[name] = acc.get(name, 0) + escape_record.get(name, 0)
                if Y is not None:
                    X, current, F_new = Y, scores, panel_objective(scores)
                    acc.update(escape=int(escape_record["accepted"]), escape_gain=gain)
                    accepted = int(escape_record["accepted"])
                    accounted += gain
                stats = dict(stats, escape=escape_record)
                if accepted == 0:
                    # Polish: long one-founder moves with one private correction (long_repair).
                    if "long_repair" in self.__dict__:
                        Y, scores, gain, long_record = self.long_repair(X, F_new, budget, first == "rev", stores)
                    else:
                        Y, scores, gain, long_record = self.long_repair(
                            X,
                            F_new,
                            budget,
                            first == "rev",
                            stores,
                            potts=potts_canon,
                            canonical_messages=get_canon_msgs,
                        )
                    acc.update(
                        long_offers=long_record["offers"],
                        long_windows=long_record["windows"],
                        long_beam_cut=long_record["beam_cut"],
                        long_beam_binding=long_record["beam_binding"],
                        long_candidates=long_record["candidates"],
                    )
                    for name in _POLISH_PASS_KEYS:
                        acc[name] = acc.get(name, 0) + long_record.get(name, 0)
                    if Y is not None:
                        X, current, F_new = Y, scores, panel_objective(scores)
                        acc.update(long=int(long_record["accepted"]), long_gain=gain)
                        accepted = int(long_record["accepted"])
                        accounted += gain
                    stats = dict(stats, long=long_record)
                del potts_canon
                if accepted == 0 and fine_props:
                    # Polish: fine-window/suffix bridges at an ordinary fixed point (bridge()).
                    if "bridge" in self.__dict__:
                        found = self.bridge(X, fine_props, budget, convention=(first == "rev"), stores=stores)
                    else:
                        found = self.bridge(
                            X,
                            fine_props,
                            budget,
                            convention=(first == "rev"),
                            stores=stores,
                            canonical_messages=get_canon_msgs,
                        )
                    if found is not None:
                        Y, predicted, bridge_record = found
                        scores = self.per_sample(Y, budget)
                        actual = panel_objective(scores) - F_new
                        bridge_record.update(full_delta=actual, delta_error=actual - predicted)
                        if not (abs(actual - predicted) <= EXACT_GAIN_RELATIVE * max(1.0, abs(F_new)) + EXACT_GAIN_ABSOLUTE):
                            raise InvariantError(
                                f"founder refinement {self.name}.{label}:{sweep}: bridge gain "
                                f"{predicted} does not match the full rescoring {actual}"
                            )
                        if actual > TOL:
                            X, current, F_new = Y, scores, panel_objective(scores)
                            acc.update(bridge=1, bridge_gain=actual)
                            accepted = 1
                            accounted += actual
                        else:
                            bridge_record.update(rescore_rejected=1)
                    stats = dict(stats, bridge=bridge_record)
                if fp_msgs_box[0] is not None:
                    if accepted > 0:
                        m = fp_msgs_box[0]
                        if fp_relabelled[0]:
                            inv_fp = np.argsort(np.asarray(fp_order, np.int64))
                            sigma_inv = np.broadcast_to(inv_fp, (blocks, founders))
                            _relabel_messages(m[0], m[1], m[2], m[3], sigma_inv)
                        held = (X_fp, m)
                    else:
                        held = None
                del fp_msgs_box
            junctions = _weak_junctions(gains, pairs, reverse, blocks, self.penalty)
            entry = SweepHistory(
                sweep=sweep,
                reverse=bool(reverse),
                F=F_new,
                dF=F_new - F,
                dF_accounted=float(accounted),
                deviation=float(deviation),
                accepted=int(accepted),
                **acc,
                proposals=stats,
            )
            history.append(entry)
            F = F_new
            sweep_payload = dict(
                rows=X.astype(np.int32),
                F=F,
                entry=entry,
                junctions=[tuple(vars(item).values()) for item in junctions],
            )
            if fix_cap:
                sweep_payload["fixing_probe_cap"] = fix_cap
            self._save(f"{label}.sweep{sweep}", sweep_payload)
            sweep += 1
            if accepted == 0:
                converged = True
        fallbacks = sum(h["proposals"]["fallbacks"] for h in history)
        if len(history) > resumed:
            self.ledger.fit_scores[label] = current
        record = dict(
            label=label,
            founders=int(founders),
            F0=float(F0),
            F=float(F),
            gain=float(F - F0),
            converged=bool(converged),
            sweeps=len(history),
            resumed_sweeps=resumed,
            sweep_limit=int(limit),
            first=first,
            accepted=_totals(history),
            max_frontier=max([h["proposals"]["max_frontier"] for h in history] or [0]),
            frontier_fallbacks=fallbacks,
            max_deviation=max([abs(h["deviation"]) for h in history] or [0.0]),
            weak_junctions=[tuple(vars(item).values()) for item in junctions],
            history=history,
            work_counters={
                name: sum(h["proposals"].get(name, 0) for h in history) for name in _PROPOSAL_WORK_KEYS
            },
        )
        for name in _WORK_KEYS:
            record["work_counters"][name] = sum(h.get(name, 0) for h in history)
        fresh = history[resumed:]
        work = {name: sum(h["proposals"].get(name, 0) for h in fresh) for name in _PROPOSAL_WORK_KEYS}
        work.update(searches=1, **{name: sum(h.get(name, 0) for h in fresh) for name in _WORK_KEYS})
        with self._profile_lock:
            for name, value in work.items():
                self._work_counters[name] = self._work_counters.get(name, 0) + value
        done_rec = dict(rows=X.astype(np.int32), record=record)
        if fix_cap:
            done_rec["fixing_probe_cap"] = fix_cap
        self._save(f"{label}.done", done_rec)
        return X, record
