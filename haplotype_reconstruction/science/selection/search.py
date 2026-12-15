"""Search local founder panels while preserving proposal order and block memo state.

Owns LS08-LS14: drop/merge/add starts, two-sided merge bounds, whole-class refit
cuts, winner/continuation rules and exact completion precedence. Must not release
calls, schedule work, read storage or inspect process state.
Method: docs/methods/selection.md#ls08.
Proposals keep first equal-frequency occurrences; only complete tie classes enter
the refit budget. The same-panel kind representative is not convention-reversed.
Whole-search reuse excludes the incumbent from its key. Packed
memos are scientific state: fresh and restored fits can carry different posterior
last bits, so hit order and completion precedence must be retained exactly.
The context-coded screen is quartic when context founders scale with K; uncertified
merge-code matching work is bounded by a constant number of cubic solves per round.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Iterator
from dataclasses import replace
from typing import TypedDict

import numpy as np

from ...contracts.selection import PackedFit, PackedPanel, RoundTrace, SearchOutcome, SelectionMemo
from ...core.digest import array_digest, json_digest
from ...core.errors import InvariantError
from ...core.progress import Progress
from ...core.ties import TieCounter, census, census_enabled, fixed_policy, improves, tie_classes
from .diagnostics import CensusSink
from .fit import PathFit, canonical, fit_fixed, fit_posteriors, unique_rows
from .objective import ContextFounders, ContextScreen, coded_regularizer, regularizer, selection_objective
from .parameters import (
    CONSENSUS_CENSUS_WINDOW,
    CONSENSUS_TIE,
    DECISION_MOTION,
    KIND_ORDER,
    MERGE_EXACT_CODES_PER_ROUND,
    PROPOSAL_FREQUENCY_TIE,
    PathSearchParameters,
)
from ..shared.copying_model import FLIPS, PathWorkspace, PreparedBlock, WorkspaceBuffers, log_likelihood

__all__ = [
    "merge_consensus",
    "proposals",
    "merge_lower_bound",
    "merge_bounds",
    "double_removal_merges",
    "content_key",
    "LikelihoodMemo",
    "search_input_key",
    "tied_cut",
    "fitted_start",
    "search_panel",
]


def _panel_packed_key(panel: np.ndarray) -> tuple[str, tuple[int, ...], bytes]:
    """Compact exact key of a 2-D integer panel (bit-packed when binary 0/1)."""
    if panel.size == 0 or (int(panel.min()) >= 0 and int(panel.max()) <= 1):
        return "b", panel.shape, np.packbits(panel.astype(np.uint8, copy=False), axis=1).tobytes()
    return "r", panel.shape, np.ascontiguousarray(panel).tobytes()


class _Starts:
    """Distinct (panel, frequencies) starts: the same panel bytes with frequencies equal up to
    PROPOSAL_FREQUENCY_TIE is one start (the first one generated is kept). Uses an exact spatial
    grid of width 2 * PROPOSAL_FREQUENCY_TIE on the leading frequency coordinates so duplicate checks
    stay O(1) amortized instead of O(M) per shared panel."""

    _STEP = 2.0 * PROPOSAL_FREQUENCY_TIE

    def __init__(self):
        self.by_panel: dict[tuple[str, tuple[int, ...], bytes], dict[tuple[int, ...], list[np.ndarray]]] = {}

    def _bucket(self, frequencies: np.ndarray) -> tuple[int, ...] | None:
        n = len(frequencies)
        if n == 0:
            return ()
        step = self._STEP
        f0 = float(frequencies[0])
        if not math.isfinite(f0):
            return None
        b0 = math.floor(f0 / step)
        if n == 1:
            return (b0,)
        f1 = float(frequencies[1])
        if not math.isfinite(f1):
            return None
        return (b0, math.floor(f1 / step))

    def add(self, panel, frequencies) -> bool:
        """Record a start; False when an equal one was recorded before."""
        frequencies = np.asarray(frequencies, dtype=np.float64)
        buckets = self.by_panel.setdefault(_panel_packed_key(panel), {})
        bucket = self._bucket(frequencies)
        if bucket is None:
            # Non-finite fallback: check every bucket for this panel.
            for group in buckets.values():
                for other in group:
                    if other.shape == frequencies.shape and np.max(np.abs(other - frequencies)) <= PROPOSAL_FREQUENCY_TIE:
                        return False
            buckets.setdefault((-1, -1, -1), []).append(frequencies)
            return True
        if len(bucket) == 0:
            neighbors = ((),)
        elif len(bucket) == 1:
            b0 = bucket[0]
            neighbors = ((b0 - 1,), (b0,), (b0 + 1,))
        else:
            b0, b1 = bucket
            neighbors = (
                (b0 - 1, b1 - 1),
                (b0 - 1, b1),
                (b0 - 1, b1 + 1),
                (b0, b1 - 1),
                (b0, b1),
                (b0, b1 + 1),
                (b0 + 1, b1 - 1),
                (b0 + 1, b1),
                (b0 + 1, b1 + 1),
            )
        for nb in neighbors:
            group = buckets.get(nb)
            if group is None:
                continue
            for other in group:
                if other.shape == frequencies.shape and np.max(np.abs(other - frequencies)) <= PROPOSAL_FREQUENCY_TIE:
                    return False
        buckets.setdefault(bucket, []).append(frequencies)
        return True


def merge_consensus(
    panel_i: np.ndarray, mean: np.ndarray, panel_j: np.ndarray | None = None, *, reverse: bool
) -> np.ndarray:
    """A merge's consensus row: ALT where the occupancy-weighted ALT probability exceeds 1/2, row
    i's allele within CONSENSUS_TIE of 1/2 (an exact 1/2, e.g. at a site without information, must
    not be decided by its last bits: a band at a mathematical tie). Row i is the
    lexicographically smaller row: a content-order convention (row j's allele under
    core.ties.reverse_conventions)."""
    kept = (
        panel_j
        if (panel_j is not None and fixed_policy("selection.merge.consensus", CONSENSUS_TIE, reverse=reverse).reverse)
        else panel_i
    )
    return np.where(np.abs(mean - 0.5) <= CONSENSUS_TIE, kept, mean > 0.5).astype(np.int64)


def proposals(
    fit: PathFit,
    bank: np.ndarray,
    ties: TieCounter | None = None,
    census_key: str | None = None,
    *,
    reverse: bool,
    census_sink: CensusSink | None = None,
) -> Iterator[tuple[str, np.ndarray, np.ndarray, int | tuple[int, int, np.ndarray] | None]]:
    """(kind, panel, frequencies, origin) of every drop, merge and add start.

    origin: the deleted row j of a drop; (i, j, consensus) of the merge of rows i < j (row j
    deleted, row i set to the occupancy-weighted consensus); None for an add. Starts equal to an
    earlier one (same panel, frequencies equal up to rounding) are skipped. ``ties`` counts the
    consensus band decisions (kind "ls.consensus.band": one per merge, inside the tie when some
    site's probability lies within the band); ``census_key`` records the sites near 1/2.
    """
    panel, f = fit.panel, fit.frequencies
    seen = _Starts()
    seen.add(panel, f)
    collect = census_key is not None and census_enabled(sink=census_sink)
    if len(panel) > 1:
        assert fit.occupancy is not None and fit.allele_probability is not None
        for i in range(len(panel)):
            p, q = canonical(np.delete(panel, i, axis=0), np.delete(f, i))
            if seen.add(p, q):
                yield "drop", p, q, i
        # The consensus is only an initialisation; the same model refits it.
        for i in range(len(panel)):
            for j in range(i + 1, len(panel)):
                p, q = np.delete(panel, j, axis=0), np.delete(f, j)
                weight = fit.occupancy[i] + fit.occupancy[j]
                mean = np.divide(
                    fit.occupancy[i] * fit.allele_probability[i] + fit.occupancy[j] * fit.allele_probability[j],
                    weight,
                    out=np.full(panel.shape[1], 0.5),
                    where=weight > 0,
                )
                p[i] = merge_consensus(panel[i], mean, panel[j], reverse=reverse)
                distance = mean - 0.5
                if ties is not None:
                    ties.note(
                        "ls.consensus.band", inside_tie=bool(np.any((np.abs(distance) <= CONSENSUS_TIE) & (weight > 0)))
                    )
                if collect:
                    for site in np.flatnonzero((np.abs(distance) <= CONSENSUS_CENSUS_WINDOW) & (weight > 0)):
                        census(
                            "ls.consensus.band",
                            f"{census_key}/m{i}_{j}/s{site}",
                            (0.0, float(distance[site])),
                            sink=census_sink,
                        )
                consensus = p[i].copy()
                q[i] += f[j]
                p, q = canonical(p, q)
                if seen.add(p, q):
                    yield "merge", p, q, (i, j, consensus)
    for row in bank:
        if np.any(np.all(panel == row, axis=1)):
            continue
        p, q = canonical(np.vstack((panel, row)), np.r_[f * len(panel) / (len(panel) + 1), 1 / (len(panel) + 1)])
        if seen.add(p, q):
            yield "add", p, q, None


def merge_lower_bound(
    drop_panel, drop_frequencies, drop_order, statistics, merged_panel, merged_frequencies, kept, consensus
) -> float:
    """EM lower bound on a merge's log likelihood from one drop panel's statistics.

    The merge of rows i and j equals the drop-j panel with row i replaced by the consensus (and
    the drop-i panel with row j replaced), with the pair's mass on the consensus. Under the drop
    posterior, Jensen's inequality gives LL(merge) >= LL(drop) + the kept row's complete-data
    flip gains at the consensus-changed sites + sum_a counts_a log(q'_a / q''_a) (counts:
    expected initial plus redraw-destination copies). A consensus equal to another row splits
    that row's mass proportionally to counts. O(L + K) per call.
    """
    log_likelihood_value, flip_gains, counts = statistics
    row = int(drop_order[kept])
    rows = drop_panel.copy()
    rows[row] = consensus
    changed = consensus != drop_panel[row]
    unique, inverse = unique_rows(rows, return_inverse=True)
    inverse = inverse.reshape(-1)
    group_counts = np.bincount(inverse, weights=counts, minlength=len(unique))
    group_sizes = np.bincount(inverse, minlength=len(unique))
    share = np.where(
        group_counts[inverse] > 0,
        counts / np.where(group_counts[inverse] > 0, group_counts[inverse], 1.0),
        1.0 / group_sizes[inverse],
    )
    frequency = merged_frequencies[inverse] * share
    used = counts > 0
    frequency_term = float(np.sum(counts[used] * (np.log(frequency[used]) - np.log(drop_frequencies[used]))))
    return log_likelihood_value + float(flip_gains[row, changed].sum()) + frequency_term


def merge_bounds(panel, drops, merges, prepared, buffers=None, *, drop_scores=None):
    """EM lower bounds of all merges (one forward-backward per drop panel, sharing one K - 1
    workspace); each merge takes the larger of its two bounds. Returns (bounds, passes).
    When ``drop_scores`` dict is provided, records each evaluated drop panel's log-likelihood."""
    workspace = PathWorkspace(len(panel) - 1, prepared, buffers)
    statistics, orders = {}, {}

    def bound(dropped, kept, merged_panel, merged_frequency, consensus):
        drop_panel, drop_frequency = drops[dropped]
        if dropped not in statistics:
            state = workspace.state(drop_panel, drop_frequency, FLIPS)
            counts = (state["initial_copy_counts"] + state["redraw_destination_counts"])[:-1]
            ll = float(state["log_likelihood"])
            # the bound is on the log likelihood: the emission part of the gains, without the founder prior's change
            statistics[dropped] = (ll, state["data_flip_gains"], counts)
            if drop_scores is not None:
                drop_scores[dropped] = ll
            order = unique_rows(np.delete(panel, dropped, axis=0), return_inverse=True)[1]
            orders[dropped] = np.asarray(order).reshape(-1)
        return merge_lower_bound(
            drop_panel,
            drop_frequency,
            orders[dropped],
            statistics[dropped],
            merged_panel,
            merged_frequency,
            kept,
            consensus,
        )

    bounds = [
        max(
            bound(j, i, merged_panel, merged_frequency, consensus),
            bound(i, j - 1, merged_panel, merged_frequency, consensus),
        )
        for merged_panel, merged_frequency, (i, j, consensus) in merges
    ]
    return bounds, len(statistics)


def _binary_hamming_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact [len(a), len(b)] Hamming distance matrix without materialising a 3-D boolean array."""
    na, length = a.shape
    nb = b.shape[0]
    if na == 0 or nb == 0 or length == 0:
        return np.zeros((na, nb), dtype=np.int64)
    out = np.empty((na, nb), dtype=np.int64)
    if int(a.min()) >= 0 and int(a.max()) <= 1 and int(b.min()) >= 0 and int(b.max()) <= 1:
        a_pack = np.packbits(a == 1, axis=1)
        b_pack = np.packbits(b == 1, axis=1)
        n_bytes = max(1, a_pack.shape[1])
        chunk = max(1, min(na, (256 * 1024) // max(1, nb * n_bytes)))
        for start in range(0, na, chunk):
            stop = min(na, start + chunk)
            out[start:stop] = np.bitwise_count(a_pack[start:stop, None, :] ^ b_pack[None, :, :]).sum(
                axis=2, dtype=np.int64
            )
        return out
    chunk = max(1, min(na, (256 * 1024) // max(1, nb * length)))
    for start in range(0, na, chunk):
        stop = min(na, start + chunk)
        out[start:stop] = (a[start:stop, None, :] != b[None, :, :]).sum(axis=2)
    return out


def double_removal_merges(
    panel, merges, bounds, tolerance, ties: TieCounter | None = None, *, reverse: bool
) -> set[int]:
    """Merges scored exactly besides their EM bounds: for every row k, the best-bounded merge of k with
    one of its nearest rows, and the best-bounded merge (i, j), k not in {i, j}, whose consensus is
    nearest row k. The fixed-posterior bound credits no re-routing of carriers, so it can rank such
    merges far below their exact scores. Within each nearest-distance class only its representative is scored
    exactly (the best of the class's EM bounds, tie classes of
    ``tolerance`` broken by content; a choice inside a tie class is counted as
    ``ls.rank.merge_representative``), so at most 2K merges are scored exactly per screen and the
    likelihood screening stays O(N L K^3).
    The other members keep their bounds. Tied bounds do not imply tied exact scores: the choice is
    deterministic for a fixed tie convention, not invariant to it."""
    if len(panel) < 2 or not merges:
        return set()
    panel = np.asarray(panel)
    consensus = np.asarray([origin[2] for _panel, _frequency, origin in merges], dtype=np.int64)
    pairs = np.asarray([origin[:2] for _panel, _frequency, origin in merges], dtype=np.int64)
    order = {(int(i), int(j)): m for m, (i, j) in enumerate(pairs)}
    rows = _binary_hamming_distances(panel, panel)
    np.fill_diagonal(rows, np.iinfo(np.int64).max)
    distance = _binary_hamming_distances(consensus, panel)

    def representative(members):
        members = sorted(set(members))
        if len(members) == 1:
            return members[0]
        classes = tie_classes(
            [bounds[m] for m in members],
            tolerance,
            content=[(merges[m][0].tobytes(), merges[m][1].tobytes()) for m in members],
            descending=True,
            motion=DECISION_MOTION,
            reverse=fixed_policy("selection.search.merge_representative", tolerance, reverse=reverse).reverse,
        )
        if ties is not None:
            ties.add("ls.rank.merge_representative", classes)
        return members[int(classes.order[0])]

    chosen = set()
    for k in range(len(panel)):
        nearest = [
            order[(min(k, int(n)), max(k, int(n)))]
            for n in np.flatnonzero(rows[k] == rows[k].min())
            if (min(k, int(n)), max(k, int(n))) in order
        ]
        if nearest:
            chosen.add(representative(nearest))
        valid = (pairs[:, 0] != k) & (pairs[:, 1] != k)
        if valid.any():
            minimum = distance[valid, k].min()
            chosen.add(representative(np.flatnonzero(valid & (distance[:, k] == minimum)).tolist()))
    return chosen


def content_key(*arrays: np.ndarray) -> bytes:
    """Exact content key of arrays (shape, dtype and bytes); a cache key only."""
    digest = hashlib.blake2b(digest_size=20)
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(memoryview(value).cast("B"))
    return digest.digest()


def _merge_bounds_key(panel: np.ndarray, frequencies: np.ndarray, merges: list) -> bytes:
    """Exact memo key for merge bounds: (panel, frequencies) plus the ordered merge origins,
    consensus rows and canonical merged panels/frequencies so a 1-ULP consensus flip never
    reuses stale or length-mismatched bounds."""
    digest = hashlib.blake2b(digest_size=20)
    for array in (panel, frequencies):
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(memoryview(value).cast("B"))
    digest.update(f"|merges:{len(merges)}|".encode())
    for merged_panel, merged_frequency, (i, j, consensus) in merges:
        digest.update(f"|{int(i)},{int(j)}|".encode())
        for array in (merged_panel, merged_frequency, consensus):
            value = np.ascontiguousarray(array)
            digest.update(str((value.shape, value.dtype.str)).encode())
            digest.update(memoryview(value).cast("B"))
    return digest.digest()


class _PackedState(TypedDict):
    """Internal memo representation; arrays are restored on demand."""

    panel: tuple[int, np.ndarray]
    frequencies: np.ndarray
    log_likelihood: float
    objective: float
    converged: bool
    termination: str
    selected: str
    selected_update: int
    endpoint_selection: float | None
    selected_selection: float | None
    context_snaps: int
    snap_ties: int


class LikelihoodMemo:
    """Likelihood results of one block, kept across rounds (context-aware fits keyed by their context).

    A fit is a deterministic function of its canonical start, a score of its (panel,
    frequencies), and the merge bounds of a fit's (panel, frequencies), given the block's data
    and model (fixed for a contig run by the round identities). Accretion (LS13):
    fit hits are stripped, while the first fresh return retains trajectory arrays.
    Canonical-row completion may differ in their last bits; memo hit patterns and
    completion precedence are scientific state. Panels are stored bit-packed.
    """

    def __init__(self, state: SelectionMemo | None = None):
        state = SelectionMemo() if state is None else state
        self.fits: dict[bytes, _PackedState] = {
            bytes.fromhex(key): dict(
                panel=(value.panel.sites, value.panel.rows),
                frequencies=value.frequencies,
                log_likelihood=value.log_likelihood,
                objective=value.objective,
                converged=value.converged,
                termination=value.termination,
                selected=value.selected,
                selected_update=value.selected_update,
                endpoint_selection=value.endpoint_selection,
                selected_selection=value.selected_selection,
                context_snaps=value.context_snaps,
                snap_ties=value.snap_ties,
            )
            for key, value in state.fits.items()
        }
        self.scores = {bytes.fromhex(key): value for key, value in state.scores.items()}
        self.bounds = {bytes.fromhex(key): list(value) for key, value in state.bounds.items()}
        self.hits = dict(fits=0, scores=0, bounds=0, completed=0)

    def state(self, *, keep_context_free: bool = True) -> SelectionMemo:
        """Freeze exact memo state for the next round; hex keys are a reversible encoding.
        When ``keep_context_free=False`` (covered context rounds), drops 20-byte context-free
        initial fits that cannot hit in subsequent covered context rounds."""
        fits = {
            key.hex(): PackedFit(
                panel=PackedPanel(*value["panel"]),
                frequencies=value["frequencies"],
                log_likelihood=value["log_likelihood"],
                objective=value["objective"],
                converged=value["converged"],
                termination=value["termination"],
                selected=value["selected"],
                selected_update=value["selected_update"],
                endpoint_selection=value["endpoint_selection"],
                selected_selection=value["selected_selection"],
                context_snaps=value["context_snaps"],
                snap_ties=value["snap_ties"],
            )
            for key, value in self.fits.items()
            if keep_context_free or len(key) > 20
        }
        return SelectionMemo(
            fits=fits,
            scores={key.hex(): value for key, value in self.scores.items()},
            bounds={key.hex(): tuple(value) for key, value in self.bounds.items()},
        )

    def fit(self, key) -> PathFit | None:
        stored = self.fits.get(key)
        if stored is None:
            return None
        self.hits["fits"] += 1
        length, packed = stored["panel"]
        panel = np.ascontiguousarray(np.unpackbits(packed, axis=1, count=length), dtype=np.int64)
        return PathFit(
            panel=panel,
            frequencies=stored["frequencies"],
            allele_probability=None,
            occupancy=None,
            log_likelihood=stored["log_likelihood"],
            objective=stored["objective"],
            converged=stored["converged"],
            termination=stored["termination"],
            selected=stored["selected"],
            selected_update=stored["selected_update"],
            endpoint_selection=stored["endpoint_selection"],
            selected_selection=stored["selected_selection"],
            context_snaps=stored["context_snaps"],
            snap_ties=stored["snap_ties"],
        )

    def add_fit(self, key, fit: PathFit) -> None:
        self.fits[key] = dict(
            panel=(fit.panel.shape[1], np.packbits(fit.panel.astype(np.uint8), axis=1)),
            frequencies=fit.frequencies,
            log_likelihood=fit.log_likelihood,
            objective=fit.objective,
            converged=fit.converged,
            termination=fit.termination,
            selected=fit.selected,
            selected_update=fit.selected_update,
            endpoint_selection=fit.endpoint_selection,
            selected_selection=fit.selected_selection,
            context_snaps=fit.context_snaps,
            snap_ties=fit.snap_ties,
        )


def context_digest(
    founders: np.ndarray | ContextFounders | None,
    site_frequency: np.ndarray | None = None,
) -> tuple[str, str] | None:
    """Canonical deduplicated digest of ContextFounders (invariant to row multiplicity and order)."""
    if founders is None:
        return None
    context = (
        founders
        if isinstance(founders, ContextFounders)
        else ContextFounders(founders, site_frequency=site_frequency)
    )
    if len(context):
        order = sorted(
            range(len(context.founders)),
            key=lambda f: (context.founders[f].tobytes(), context.called[f].tobytes()),
        )
        c_founders = np.ascontiguousarray(context.founders[order], dtype=np.int64)
        c_called = np.ascontiguousarray(context.called[order], dtype=np.bool_)
    else:
        c_founders = context.founders
        c_called = context.called
    return (array_digest(c_founders), array_digest(c_called))


def search_input_key(
    start: np.ndarray,
    bank: np.ndarray,
    prepared: PreparedBlock,
    search_config: PathSearchParameters,
    founders: np.ndarray | ContextFounders | None,
    reverse: bool = False,
) -> str:
    """Exact deterministic-search inputs: start, bank, data (including site_frequency), model and
    search settings, deduplicated canonical context founders, and the tie convention."""
    arrays = (start, bank, prepared.gl, prepared.observed, prepared.rates, prepared.site_frequency)
    return json_digest(
        {
            # The allowance and convention affect the shortlist, so both belong to search identity.
            "version": "selection-search-v3",
            "merge_exact_codes_per_round": MERGE_EXACT_CODES_PER_ROUND,
            "reverse": bool(reverse),
            "arrays": tuple(array_digest(value) for value in arrays),
            "context": context_digest(founders, prepared.site_frequency),
            "unknown_mass": prepared.unknown_mass,
            "search": search_config,
        }
    )


def tied_cut(classes, limit: int, cap: int) -> tuple[int, bool]:
    """(how many proposals of tie-class order ``classes.order`` (core.ties.TieClasses) are
    refitted, overflow). whole tie classes only, in class order, until at least
    ``limit``; a class that would take the total past ``cap`` is left out whole (overflow: its
    tied members are not refitted, and the caller counts and flags it). Order-invariant: no
    member of a class is preferred to another."""
    total = len(classes.order)
    if total <= limit:
        return total, False
    order = classes.order
    take = 0
    while take < total and take < limit:
        cut_class = classes.classes[int(order[take])]
        end = take
        while end < total and classes.classes[int(order[end])] == cut_class:
            end += 1
        if end > cap:
            return take, True
        take = end
    return take, False


def _merge_screen(fit, merges, bounds, exact, score, screen, context, tolerance, search_config, reverse, work):
    """The merge entries of the ranked screen with context codes.

    Every merge's screened value is its likelihood bound (or exact score for the double-removal representatives)
    plus its context-coded regularizer. Certified merges (independent-minima certificate, ContextScreen.merge_batch)
    enter with their exact code. The others, including merges whose consensus equals a third row (K - 2 rows), enter
    at an optimistic value: the regularizer with every row claimed at the sorted row-minima lower bound of the
    description (an upper bound on the all-exact screen value at the same likelihood bound, not on the refitted
    objective). Exact codes are then solved in batches, as the cut needs them: each step recomputes the tie classes
    and solves the unsolved members of the classes the cut examines (then those within the tolerance of their
    floor), until no unsolved merge can join or bridge an examined class. At most MERGE_EXACT_CODES_PER_ROUND exact
    codes are solved per round (requests per uncertified start: two frequency starts of one panel count twice); a
    batch that does not fit is truncated in order of optimistic value (descending), then panel bytes, then entry
    index (the last two reversed under the reversed "selection.search.rank" convention), and the remaining merges
    stay in the ranking at their optimistic values (same tie classes, content order and whole-class cut).

    Cost per round, F = Theta(K) context founders and M = K(K - 1)/2 merges: certificates and lower bounds
    O(M K F) = O(K^4) (the minimum-edge matching is repaired per merge), exact codes at most
    MERGE_EXACT_CODES_PER_ROUND x O(K^3); merge generation (proposals) builds and canonicalises M panels, O(K^3 L),
    and its start de-duplication compares the frequency vectors of starts sharing a panel, Theta(K^4) when endpoint
    consensuses repeat drop row sets. So the screen stays quartic in the worst case, from at
    least two sources.
    A strictly cubic screen would need a cheaper certificate and a cheaper start de-duplication."""
    limit, cap = search_config.refits_per_kind, search_config.refits_per_kind_cap
    values = [None] * len(merges)
    base = []
    batch = []
    pair_drops = set()
    for index, (bound, (panel, frequency, origin)) in enumerate(zip(bounds, merges, strict=True)):
        if index in exact:
            bound = score(panel, frequency)
        base.append(bound)
        if len(panel) == len(fit.panel) - 1:
            batch.append(index)
        else:
            # A consensus equal to a third row removes two rows. Its exact code shares the allowance
            # with ordinary merges; until requested it ranks at the sorted-minima optimistic value.
            values[index] = bound + regularizer(panel, frequency, screen.pair_drop_minima_lower(*origin[:2]))
            pair_drops.add(index)
    solved = [False] * len(merges)
    position = {}
    solve = None
    if batch:
        first = np.asarray([merges[n][2][0] for n in batch], dtype=np.int64)
        second = np.asarray([merges[n][2][1] for n in batch], dtype=np.int64)
        rows = np.asarray([merges[n][2][2] for n in batch], dtype=np.int64)
        _cost, certified, _free, code, lower, solve = screen.merge_batch(rows, first, second)
        position = {n: t for t, n in enumerate(batch)}
        for t, n in enumerate(batch):
            panel, frequency = merges[n][0], merges[n][1]
            if certified[t]:
                values[n] = base[n] + regularizer(panel, frequency, float(code[t]))
                solved[n] = True
            else:
                values[n] = base[n] + regularizer(panel, frequency, float(lower[t]))

    def solve_merges(indices):
        kernel_indices = [n for n in indices if n not in pair_drops]
        if kernel_indices:
            _got_free, got_code = solve([position[n] for n in kernel_indices])
            for n, c_value in zip(kernel_indices, got_code, strict=True):
                values[n] = base[n] + regularizer(merges[n][0], merges[n][1], float(c_value))
                solved[n] = True
        for n in indices:
            if n in pair_drops:
                values[n] = base[n] + coded_regularizer(merges[n][0], merges[n][1], context)
                solved[n] = True
        work["lazy_exact_codes"] = work.get("lazy_exact_codes", 0) + len(indices)

    if batch or pair_drops:
        allowance = int(MERGE_EXACT_CODES_PER_ROUND)
        rank_reverse = fixed_policy("selection.search.rank", tolerance, reverse=reverse).reverse
        spent = 0
        while True:
            classes = tie_classes(
                values,
                tolerance,
                content=[(merges[n][0].tobytes(), n) for n in range(len(merges))],
                descending=True,
                motion=DECISION_MOTION,
                reverse=rank_reverse,
            )
            order = classes.order
            take, _overflow = tied_cut(classes, limit, cap)
            last = min(take, len(order) - 1)
            examined = {int(classes.classes[int(order[t])]) for t in range(last + 1)} if len(order) else set()
            members = [n for n in range(len(merges)) if int(classes.classes[n]) in examined]
            pending = [n for n in members if not solved[n]]
            if not pending:
                floor = min((values[n] for n in members), default=np.inf)
                pending = [n for n in range(len(merges)) if not solved[n] and values[n] >= floor - tolerance]
                if not pending:
                    break
            if spent + len(pending) > allowance:
                work["merge_cap_binds"] = work.get("merge_cap_binds", 0) + 1
                pending = sorted(
                    pending,
                    key=lambda n: (-values[n], merges[n][0].tobytes(), n),
                    reverse=False,
                )
                if rank_reverse:
                    # Reversed convention: content order reversed inside equal values.
                    pending = sorted(pending, key=lambda n: (-values[n], _Reversed(merges[n][0].tobytes()), -n))
                pending = pending[: max(0, allowance - spent)]
                if pending:
                    solve_merges(pending)
                    spent += len(pending)
                work["merge_cap_unsolved"] = work.get("merge_cap_unsolved", 0) + sum(
                    1 for n in range(len(merges)) if not solved[n]
                )
                break
            solve_merges(pending)
            spent += len(pending)
    work["lazy_unsolved"] = work.get("lazy_unsolved", 0) + sum(1 for flag in solved if not flag)
    return [(values[n], merges[n][0], merges[n][1]) for n in range(len(merges))]


class _Reversed:
    """Sort key wrapper ordering bytes descending (the reversed content convention of exact-code request order)."""

    __slots__ = ("value",)

    def __init__(self, value: bytes):
        self.value = value

    def __lt__(self, other: _Reversed) -> bool:
        return self.value > other.value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Reversed) and self.value == other.value


def _selection(context):
    """The context-coded selection objective of a fit state (None without a context: the fit's own objective)."""
    if context is None:
        return None
    return lambda panel, frequencies, log_likelihood: log_likelihood + coded_regularizer(panel, frequencies, context)


def _context_key(context) -> bytes:
    """Memo-key suffix: a context-aware fit depends on the context rows and called masks."""
    return b"" if context is None else content_key(context.founders, context.called)


def fitted_start(
    start: np.ndarray,
    prepared: PreparedBlock,
    search_config: PathSearchParameters,
    memo: LikelihoodMemo,
    context: ContextFounders | None = None,
    *,
    reverse: bool,
    census_sink: CensusSink | None = None,
) -> PathFit:
    """The fixed-K fit of a start (memoised under the key search_panel uses, so the search from
    this start reuses it)."""
    start_panel, start_frequencies = canonical(start, None)
    memo_key = content_key(start_panel, start_frequencies) + _context_key(context)
    result = memo.fit(memo_key)
    if result is None:
        result = fit_fixed(
            start,
            None,
            prepared,
            search_config,
            WorkspaceBuffers(),
            selection=_selection(context),
            context=context,
            reverse=reverse,
            census_sink=census_sink,
            with_posteriors=False,
        )
        memo.add_fit(memo_key, result)
    return result


def _search_start(start, fit_panel, objective, incumbent_fit, tolerance, collect, census_key, census_sink):
    """The fit a search starts from: the start's, or the incumbent's (LS14). Returns (search_start label, fit,
    start_was_incumbent_panel, empty trace, first round)."""
    search_start = "start"
    fit = fit_panel(start)
    start_was_incumbent_panel = False
    if incumbent_fit is not None:
        if collect:
            census("ls.start", f"{census_key}/start", (-objective(incumbent_fit), -objective(fit)), sink=census_sink)
        if np.array_equal(fit.panel, incumbent_fit.panel):
            # The start's fit reached the incumbent's founders: the two fits differ only by EM
            # residuals, so continue from the incumbent fit (deterministic), unless the start's
            # frequencies are better by more than the decision tolerance.
            start_was_incumbent_panel = True
            if not improves(objective(fit), objective(incumbent_fit), tolerance):
                fit = incumbent_fit
                search_start = "incumbent"
        elif improves(objective(incumbent_fit), objective(fit), tolerance):
            # Climbing from the context start back to a better incumbent dominated the context
            # rounds' cost; explore the incumbent's neighbourhood instead (its refit only when that
            # improves it by more than the decision tolerance, e.g. an unconverged incumbent).
            trial = fit_panel(incumbent_fit.panel, incumbent_fit.frequencies)
            fit = trial if improves(objective(trial), objective(incumbent_fit), tolerance) else incumbent_fit
            search_start = "incumbent"
    return search_start, fit, start_was_incumbent_panel, [], 0


def search_panel(
    start: np.ndarray,
    bank: np.ndarray,
    prepared: PreparedBlock,
    search_config: PathSearchParameters,
    *,
    incumbent: SearchOutcome | None = None,
    founders: np.ndarray | ContextFounders | None = None,
    memo: LikelihoodMemo | None = None,
    ties: TieCounter | None = None,
    census_key: str | None = None,
    reverse: bool,
    census_sink: CensusSink | None = None,
    progress: Progress | None = None,
) -> SearchOutcome:
    """Local search from ``start``, or from ``incumbent`` (a previous round's selected outcome of
    the same block) when the start's fit reaches the incumbent's panel or the incumbent scores
    better by more than the decision tolerance; reuses the incumbent's whole search when the
    inputs are identical. ``founders``: the assembled context's founders in this block (context
    rounds); None codes every row as free. ``ties``: counts the decisions taken inside a tie class
    (and guard events); ``census_key``: the block's key for the valley census (core.ties).

    ``progress`` (core.progress): at the start of every round the search offers its "search" frame: the round
    number, the current fit exactly as held (with or without its posterior arrays, which decide whether the next
    round completes it by an E-step), the trace, the start labels and the work counters. The memo and tie
    counter it updates are the caller's (select_block's "block" frame). A resumed search continues from that
    round. The search-local completion cache is not saved: with the memo restored, a fit or
    score the uninterrupted search found in it is the memo's entry of identical value (fit hits are stripped
    either way; completion is a deterministic E-step of (panel, frequencies)), so only the work and memo-hit
    counters (execution observations) can differ."""
    tolerance = search_config.decision_tolerance
    ties = TieCounter() if ties is None else ties
    collect = census_key is not None and census_enabled(sink=census_sink)
    context = (
        None
        if founders is None
        else (founders if isinstance(founders, ContextFounders) else ContextFounders(founders, site_frequency=prepared.site_frequency))
    )
    input_key = search_input_key(start, bank, prepared, search_config, context, reverse)
    if incumbent is not None and incumbent.input_key.partition("|")[0] == input_key:
        return replace(incumbent, input_key=input_key, search_start="reused", work=(("reused_previous_search", 1),))
    memo = LikelihoodMemo() if memo is None else memo
    buffers = WorkspaceBuffers()
    work = dict(score_calls=0, fit_calls=0, bound_passes=0, exact_merges=0)
    incumbent_fit = None if incumbent is None else incumbent.fit

    def fit_panel(panel, frequencies=None) -> PathFit:
        # fit_fixed depends on its input only through this canonical start.
        start_panel, start_frequencies = canonical(panel, frequencies)
        memo_key = content_key(start_panel, start_frequencies) + _context_key(context)
        result = memo.fit(memo_key)
        if result is None:
            fit_key = None
            if collect:
                # A diagnostic key stable across reruns: the start panel and its frequencies to 1e-6.
                fit_key = f"{census_key}/fit{content_key(start_panel, np.round(start_frequencies, 6)).hex()[:16]}"
            result = fit_fixed(
                panel,
                frequencies,
                prepared,
                search_config,
                buffers,
                census_key=fit_key,
                selection=_selection(context),
                context=context,
                reverse=reverse,
                census_sink=census_sink,
                with_posteriors=False,
            )
            work["fit_calls"] += 1
            memo.add_fit(memo_key, result)
        return result

    completed: dict = {}

    def complete(value: PathFit) -> PathFit:
        """A memoised fit with its posterior arrays (functions of its (panel, frequencies): the
        incumbent's when it is the same fit, an earlier completion's, else one E-step)."""
        if value.occupancy is not None:
            return value
        key = (value.panel.tobytes(), value.frequencies.tobytes())
        if key not in completed:
            if (
                incumbent_fit is not None
                and np.array_equal(value.panel, incumbent_fit.panel)
                and np.array_equal(value.frequencies, incumbent_fit.frequencies)
            ):
                completed[key] = (incumbent_fit.allele_probability, incumbent_fit.occupancy)
            else:
                memo.hits["completed"] += 1
                completed[key] = fit_posteriors(value.panel, value.frequencies, prepared, buffers)
        allele_probability, occupancy = completed[key]
        return replace(value, allele_probability=allele_probability, occupancy=occupancy)

    def score(panel, frequency) -> float:
        memo_key = content_key(panel, frequency)
        value = memo.scores.get(memo_key)
        if value is None:
            value = log_likelihood(panel, frequency, prepared)
            work["score_calls"] += 1
            memo.scores[memo_key] = value
        else:
            memo.hits["scores"] += 1
        return value

    def objective(value: PathFit) -> float:
        return selection_objective(value, context)

    saved = None if progress is None else progress.take("search")
    if saved is not None:
        if saved["input_key"] != input_key:
            raise InvariantError("selection search progress belongs to another search")
        search_start, fit, trace = saved["search_start"], saved["fit"], list(saved["trace"])
        start_was_incumbent_panel, first_round = saved["start_was_incumbent_panel"], saved["round"]
        work.update(saved["work"])
    else:
        search_start, fit, start_was_incumbent_panel, trace, first_round = _search_start(
            start, fit_panel, objective, incumbent_fit, tolerance, collect, census_key, census_sink
        )

    def round_state():
        return dict(
            input_key=input_key,
            round=round_index,
            search_start=search_start,
            fit=fit,
            trace=tuple(trace),
            start_was_incumbent_panel=start_was_incumbent_panel,
            work=dict(work),
        )

    round_backstop = False
    for round_index in itertools.count(first_round):
        if progress is not None:
            progress.boundary("search", round_state)
        if round_index >= search_config.round_backstop(len(fit.panel)):
            round_backstop = True
            break
        ranked: dict[str, list] = {}
        drops: dict = {}
        drop_items: list = []
        merges: list = []
        fit = complete(fit)
        # One matching pass supplies every drop/add code; merge requests share one round allowance.
        screen = ContextScreen(fit.panel, context) if context is not None and len(context) else None
        current_rows = {row.tobytes(): index for index, row in enumerate(fit.panel)}
        for kind, panel, frequency, origin in proposals(
            fit,
            bank,
            ties,
            None if not collect else f"{census_key}/r{round_index}",
            reverse=reverse,
            census_sink=census_sink,
        ):
            if kind == "merge":
                # Screened below by its EM lower bound, not an exact forward.
                ranked.setdefault(kind, [])
                merges.append((panel, frequency, origin))
                continue
            if screen is None:
                code = coded_regularizer(panel, frequency, context, prepared.site_frequency)
            elif kind == "drop":
                code = regularizer(panel, frequency, screen.drop(int(origin))[1])
            else:
                added = next(row for row in panel if row.tobytes() not in current_rows)
                code = regularizer(panel, frequency, screen.add(added)[1])
            if kind == "drop":
                ranked.setdefault(kind, [])
                drops[origin] = (panel, frequency)
                drop_items.append((origin, panel, frequency, code))
            else:
                value = score(panel, frequency) + code
                ranked.setdefault(kind, []).append((value, panel, frequency))
        drop_scores: dict[int, float] = {}
        if merges:
            # Key merge bounds by (panel, frequencies) AND the canonical merge list so a 1-ULP
            # consensus flip between fresh and completed posteriors cannot reuse mismatched bounds.
            bounds_key = _merge_bounds_key(fit.panel, fit.frequencies, merges)
            bounds = memo.bounds.get(bounds_key)
            if bounds is None:
                bounds, passes = merge_bounds(fit.panel, drops, merges, prepared, buffers, drop_scores=drop_scores)
                work["bound_passes"] += passes
                memo.bounds[bounds_key] = bounds
            else:
                memo.hits["bounds"] += 1
        for origin, panel, frequency, code in drop_items:
            memo_key = content_key(panel, frequency)
            ll = memo.scores.get(memo_key)
            if ll is not None:
                memo.hits["scores"] += 1
            elif origin in drop_scores:
                ll = drop_scores[origin]
                memo.scores[memo_key] = ll
            else:
                ll = score(panel, frequency)
            ranked["drop"].append((ll + code, panel, frequency))
        if merges:
            exact = double_removal_merges(fit.panel, merges, bounds, tolerance, ties, reverse=reverse)
            work["exact_merges"] += len(exact)
            if screen is not None:
                ranked["merge"].extend(
                    _merge_screen(
                        fit, merges, bounds, exact, score, screen, context, tolerance, search_config, reverse, work
                    )
                )
            else:
                for index, (bound, (panel, frequency, _origin)) in enumerate(zip(bounds, merges, strict=True)):
                    if index in exact:
                        bound = score(panel, frequency)
                    ranked["merge"].append(
                        (bound + coded_regularizer(panel, frequency, context, prepared.site_frequency), panel, frequency)
                    )
        trials = []
        limit, cap = search_config.refits_per_kind, search_config.refits_per_kind_cap
        for kind, options in ranked.items():
            # Tie classes of the screened scores; whole classes are refitted until at least
            # ``limit`` (a class crossing ``cap`` is left out whole and counted as an overflow).
            classes = tie_classes(
                [option[0] for option in options],
                tolerance,
                content=[(option[1].tobytes(), n) for n, option in enumerate(options)],
                descending=True,
                motion=DECISION_MOTION,
                reverse=fixed_policy("selection.search.rank", tolerance, reverse=reverse).reverse,
            )
            ordered = classes.order
            take, overflow = tied_cut(classes, limit, cap)
            if len(options) > limit:
                ties.note(f"ls.rank.{kind}.join", inside_tie=take > limit)
                ties.note(f"ls.rank.{kind}.overflow", inside_tie=overflow)
                inside = bool(
                    0 < take < len(options)
                    and classes.classes[int(ordered[take - 1])] == classes.classes[int(ordered[take])]
                )
                ties.note(
                    f"ls.rank.{kind}", inside_tie=inside, wide=classes.wide_classes, boundary=len(classes.boundary_gaps)
                )
                if collect:
                    census(
                        f"ls.rank.{kind}",
                        f"{census_key}/r{round_index}/{kind}",
                        [-options[int(n)][0] for n in ordered[max(0, limit - 4) : limit + 4]],
                        sink=census_sink,
                    )
            for rank, n in enumerate(ordered[:take]):
                _score, panel, frequency = options[int(n)]
                trials.append((fit_panel(panel, frequency), kind, rank, panel.tobytes()))
        if not trials:
            break
        objectives = [objective(trial[0]) for trial in trials]
        if collect:
            # One value per distinct panel (its best refit) for the winner's valley; the spread of the
            # refits that reached one panel (EM residuals) separately.
            per_panel: dict = {}
            for trial_item, value in zip(trials, objectives, strict=True):
                per_panel.setdefault(trial_item[0].panel.tobytes(), []).append(value)
            census(
                "ls.trials",
                f"{census_key}/r{round_index}",
                sorted(-max(values) for values in per_panel.values())[:8],
                sink=census_sink,
            )
            for number, values in enumerate(sorted(per_panel.values(), key=max, reverse=True)[:4]):
                if len(values) > 1:
                    census(
                        "ls.trials.same_panel",
                        f"{census_key}/r{round_index}/p{number}",
                        sorted(values),
                        sink=census_sink,
                    )
        classes = tie_classes(
            objectives,
            tolerance,
            secondary=[(len(trial[0].panel),) for trial in trials],
            content=[(trial[0].panel.tobytes(), n) for n, trial in enumerate(trials)],
            descending=True,
            motion=DECISION_MOTION,
            reverse=fixed_policy("selection.search.winner", tolerance, reverse=reverse).reverse,
        )
        winner = int(classes.order[0])
        # Refits that reached the winning panel from different proposals are one answer (their fits
        # differ by EM residuals only): the refit of the proposal with the smallest (kind, proposal
        # panel) label represents it: this names the same answer independently of noise-scale
        # trial ordering and is not reversed by the tie convention.
        panel_key = trials[winner][0].panel.tobytes()
        same = [
            n
            for n in range(len(trials))
            if classes.classes[n] == classes.classes[winner] and trials[n][0].panel.tobytes() == panel_key
        ]
        if len(same) > 1:
            winner = min(same, key=lambda n: (KIND_ORDER[trials[n][1]], trials[n][3], trials[n][2]))
        # Inside a tie only when the best class holds different founder sets (refits reaching the
        # same canonical panel are one candidate).
        ties.note(
            "ls.winner",
            inside_tie=len({trials[int(n)][0].panel.tobytes() for n in classes.members(0)}) > 1,
            wide=classes.wide_classes,
            boundary=len(classes.boundary_gaps),
        )
        best, kind, rank, _proposal = trials[winner]
        trace.append(
            RoundTrace(
                proposals=tuple((name, len(values)) for name, values in ranked.items()),
                refits=len(trials),
                old_k=len(fit.panel),
                best_k=len(best.panel),
                gain=objective(best) - objective(fit),
                kind=kind,
                winner_rank=rank,
            )
        )
        if collect:
            census(
                "ls.stop", f"{census_key}/r{round_index}/stop", (-objective(best), -objective(fit)), sink=census_sink
            )
        if not improves(objective(best), objective(fit), tolerance):
            break
        fit = best
    fit = complete(fit)
    return SearchOutcome(
        fit=fit,
        selection_objective=objective(fit),
        trace=tuple(trace),
        search_start=search_start,
        round_backstop=round_backstop,
        context_founders=None if context is None else len(context),
        free_rows=len(fit.panel) if context is None else context.free(fit.panel),
        input_key=input_key,
        work=tuple(sorted(work.items())),
        start_was_incumbent_panel=start_was_incumbent_panel,
    )
