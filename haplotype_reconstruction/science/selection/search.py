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
With F = Theta(K) context founders, each round's context-coded screen stays within O(K^3 L + N L K^3)
(dominator-based certificates O(K^3), pivot-witness start deduplication O(K^3), binary-insertion merge
canonicalisation O(K^3 L), run-list dense content ranks O(K^2 L log K + K^2 log K), and a constant number of cubic
exact-code solves per round). Batched-halving rounds (never splitting a tie class) paired with the O(log K)
round backstop keep the whole search O((K^3 L + N L K^3) log K) in the worst case.
"""

from __future__ import annotations

import bisect
import functools
import hashlib
import itertools
import math
from collections.abc import Iterator
from dataclasses import replace
from typing import NamedTuple, TypedDict

import numpy as np

from ...contracts.selection import PackedFit, PackedPanel, RoundTrace, SearchOutcome, SelectionMemo
from ...core.digest import array_digest, json_digest
from ...core.errors import InvariantError
from ...core.progress import Progress
from ...core.ties import (
    BOUNDARY_GUARD,
    TieCounter,
    census,
    census_enabled,
    fixed_policy,
    improves,
    reverse_conventions,
    tie_classes,
)
from ..shared.misfit import row_code
from .diagnostics import CensusSink
from .fit import PathFit, _batch_halve_size, canonical, fit_fixed, fit_posteriors, unique_rows
from .objective import (
    ContextFounders,
    ContextScreen,
    _site_frequency,
    coded_regularizer,
    regularizer,
    selection_objective,
)
from .parameters import (
    BANK_FIT_K_EXTRA,
    BANK_FIT_K_FACTOR,
    BATCH_SNAPS_MAX_CALLS,
    BATCH_SNAPS_MAX_STEPS,
    BATCH_START_ROUND,
    BATCH_TRIAL_MAX_STEPS,
    CONSENSUS_CENSUS_WINDOW,
    CONSENSUS_TIE,
    DECISION_MOTION,
    KIND_ORDER,
    MERGE_EXACT_CODES_PER_ROUND,
    PROPOSAL_FREQUENCY_TIE,
    SNAP_MAX_ITERATIONS,
    PathSearchParameters,
    search_peak_founders,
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


def winning_members(classes, objectives):
    """Indices in the leader-anchored winning class before secondary preferences (D04-33)."""
    members = classes.members(0)
    if len(members) <= 1:
        return members.tolist()
    best = float(objectives[classes.winner])
    if math.isfinite(best):
        band = float(classes.quantum)
        return [int(i) for i in members if float(objectives[int(i)]) >= best - band]
    return [int(i) for i in members if float(objectives[int(i)]) == best]


class _LazyMerge(NamedTuple):
    """Deferred merge panel descriptor: avoids O(K^3 L) allocation until shortlisted/exact."""

    k_out: int
    pos: int  # >=0: insert consensus at pos after deleting (i, j); -1: delete (i, j); -2: delete j; -3: delete i


def _merge_k_out(mp: _LazyMerge | np.ndarray) -> int:
    return mp.k_out if isinstance(mp, _LazyMerge) else len(mp)


def _materialize_merge_panel(
    base_panel: np.ndarray, i: int, j: int, consensus: np.ndarray, mp: _LazyMerge | np.ndarray
) -> np.ndarray:
    """Materialize a deferred ``_LazyMerge`` into its canonical ``int64[k_out, L]`` panel."""
    if not isinstance(mp, _LazyMerge):
        return mp
    if mp.pos == -2:
        return np.delete(base_panel, j, axis=0)
    if mp.pos == -3:
        return np.delete(base_panel, i, axis=0)
    if mp.pos == -1:
        return np.delete(base_panel, (i, j), axis=0)
    return np.insert(np.delete(base_panel, (i, j), axis=0), mp.pos, consensus, axis=0)


def _regularizer_from_description(k: int, frequencies: np.ndarray, description: float) -> float:
    """Exact equivalent of ``regularizer(panel, frequencies, description)`` using only ``k`` and ``frequencies``."""
    return -float(description) - math.log(k) - math.log(k + 1) + float(np.log(k * frequencies).sum() / k)


def _panel_packed_key(panel: np.ndarray) -> tuple[str, tuple[int, ...], bytes]:
    """Compact 20-byte BLAKE2b key of a 2-D integer panel (bit-packed when binary 0/1)."""
    if panel.size == 0 or (int(panel.min()) >= 0 and int(panel.max()) <= 1):
        packed = np.packbits(panel.astype(np.uint8, copy=False), axis=1)
        return "b", panel.shape, hashlib.blake2b(memoryview(packed).cast("B"), digest_size=20).digest()
    arr = np.ascontiguousarray(panel)
    return "r", panel.shape, hashlib.blake2b(memoryview(arr).cast("B"), digest_size=20).digest()


def _merge_packed_key(
    base_packed: np.ndarray,
    k: int,
    length: int,
    i: int,
    j: int,
    c_pack: np.ndarray,
    pos_code: int,
    ins: int,
) -> tuple[str, tuple[int, ...], bytes]:
    """Compute the exact ``_panel_packed_key`` of a binary merge panel without materialising it."""
    digest = hashlib.blake2b(digest_size=20)
    if pos_code == -2:
        k_out = k - 1
        if j > 0:
            digest.update(memoryview(base_packed[:j]).cast("B"))
        if j + 1 < k:
            digest.update(memoryview(base_packed[j + 1 :]).cast("B"))
    elif pos_code == -3:
        k_out = k - 1
        if i > 0:
            digest.update(memoryview(base_packed[:i]).cast("B"))
        if i + 1 < k:
            digest.update(memoryview(base_packed[i + 1 :]).cast("B"))
    elif pos_code == -1:
        k_out = k - 2
        if i > 0:
            digest.update(memoryview(base_packed[:i]).cast("B"))
        if i + 1 < j:
            digest.update(memoryview(base_packed[i + 1 : j]).cast("B"))
        if j + 1 < k:
            digest.update(memoryview(base_packed[j + 1 :]).cast("B"))
    else:
        k_out = k - 1
        inserted = False
        for lo, hi in ((0, i), (i + 1, j), (j + 1, k)):
            if lo >= hi:
                continue
            if not inserted and ins <= lo:
                digest.update(memoryview(c_pack).cast("B"))
                inserted = True
            if not inserted and lo < ins < hi:
                digest.update(memoryview(base_packed[lo:ins]).cast("B"))
                digest.update(memoryview(c_pack).cast("B"))
                digest.update(memoryview(base_packed[ins:hi]).cast("B"))
                inserted = True
            else:
                digest.update(memoryview(base_packed[lo:hi]).cast("B"))
        if not inserted:
            digest.update(memoryview(c_pack).cast("B"))
    return "b", (k_out, length), digest.digest()


def _sorted_binary_row_keys(panel: np.ndarray) -> tuple[list[bytes], dict[bytes, int]] | None:
    """Packed lexicographic row keys and index map when ``panel`` is non-empty, binary 0/1, and strictly sorted."""
    k, length = panel.shape
    if k == 0 or length == 0 or int(panel.min()) < 0 or int(panel.max()) > 1:
        return None
    keys = [row.tobytes() for row in np.packbits(panel.astype(np.uint8, copy=False), axis=1)]
    if any(keys[r] >= keys[r + 1] for r in range(k - 1)):
        return None
    return keys, {key: r for r, key in enumerate(keys)}


def _dense_ranks(keys: list) -> list[int]:
    """Order-preserving dense integer ranks (equal keys receive the same rank, preserving reversal and tie order)."""
    n = len(keys)
    order = sorted(range(n), key=keys.__getitem__)
    ranks = [0] * n
    for pos in range(1, n):
        cur, prev = order[pos], order[pos - 1]
        ranks[cur] = ranks[prev] + (1 if keys[cur] != keys[prev] else 0)
    return ranks


def _msd_bytes_ranks(items: list[bytes]) -> list[int]:
    """Order-preserving dense integer ranks of equal-length byte strings in O(n * width) worst-case time."""
    n = len(items)
    if n <= 1:
        return [0] * n
    width = len(items[0])
    buckets: list[list[int]] = [[] for _ in range(256)]
    order: list[int] = []
    stack: list[tuple[list[int], int]] = [(list(range(n)), 0)]
    while stack:
        group, pos = stack.pop()
        while pos < width and len(group) > 1:
            first_b = items[group[0]][pos]
            if all(items[idx][pos] == first_b for idx in group):
                pos += 1
            else:
                break
        if len(group) == 1 or pos >= width:
            order.extend(group)
            continue
        for idx in group:
            buckets[items[idx][pos]].append(idx)
        # At most n - 1 splits scan all 256 buckets, keeping total work O(n * width).
        for b in range(255, -1, -1):
            if buckets[b]:
                stack.append((buckets[b], pos + 1))
                buckets[b] = []
    ranks = [0] * n
    for pos in range(1, n):
        cur, prev = order[pos], order[pos - 1]
        ranks[cur] = ranks[prev] + (1 if items[cur] != items[prev] else 0)
    return ranks


def _merge_panel_ranks(panel: np.ndarray, merges: list) -> list[int]:
    """Exact dense lexicographic ranks of ``merges[m][0].tobytes()`` in O(M L log M + M log M) = O(K^2 L log K).

    Ranks the ``<= K + M`` distinct binary rows once, then encodes each merge panel as ``<= 5`` contiguous slices of
    the strictly sorted ``panel`` plus an optional singleton consensus row so pairwise comparison runs in O(1) time.
    Falls back to ``_dense_ranks`` on non-binary, unsorted, empty, or non-standard panels."""
    m_count = len(merges)
    if m_count <= 1:
        return [0] * m_count
    panel = np.asarray(panel)
    def _fallback_bytes() -> list[bytes]:
        return [
            _materialize_merge_panel(panel, int(merges[t][2][0]), int(merges[t][2][1]), merges[t][2][2], merges[t][0]).tobytes()
            for t in range(m_count)
        ]

    sorted_info = _sorted_binary_row_keys(panel)
    if sorted_info is None:
        return _dense_ranks(_fallback_bytes())
    k, length = panel.shape
    s_keys, row_index = sorted_info
    cons_arr = np.asarray([merges[m][2][2] for m in range(m_count)])
    if cons_arr.shape != (m_count, length) or int(cons_arr.min()) < 0 or int(cons_arr.max()) > 1:
        return _dense_ranks(_fallback_bytes())
    cons_keys = [row.tobytes() for row in np.packbits(cons_arr.astype(np.uint8, copy=False), axis=1)]
    all_keys = sorted(set(s_keys).union(cons_keys))
    key_rank = {key: r for r, key in enumerate(all_keys)}
    s_rank = [key_rank[key] for key in s_keys]
    runs: list[tuple[tuple[int, int], ...]] = []
    for m in range(m_count):
        mp_len = _merge_k_out(merges[m][0])
        i, j = int(merges[m][2][0]), int(merges[m][2][1])
        if not (0 <= i < j < k):
            return _dense_ranks(_fallback_bytes())
        ckey = cons_keys[m]
        cr = key_rank[ckey]
        hit = row_index.get(ckey)
        base_runs: list[tuple[int, int]] = []
        if i > 0:
            base_runs.append((0, i))
        if i + 1 < j:
            base_runs.append((i + 1, j))
        if j + 1 < k:
            base_runs.append((j + 1, k))
        if hit is not None and hit != i and hit != j:
            if mp_len != k - 2:
                return _dense_ranks(_fallback_bytes())
            runs.append(tuple(base_runs))
        else:
            if mp_len != k - 1:
                return _dense_ranks(_fallback_bytes())
            ins = bisect.bisect_left(s_rank, cr)
            out_runs: list[tuple[int, int]] = []
            inserted = False
            for lo, hi in base_runs:
                if not inserted and ins <= lo:
                    out_runs.append((-1, cr))
                    inserted = True
                if not inserted and lo < ins < hi:
                    out_runs.append((lo, ins))
                    out_runs.append((-1, cr))
                    out_runs.append((ins, hi))
                    inserted = True
                else:
                    out_runs.append((lo, hi))
            if not inserted:
                out_runs.append((-1, cr))
            runs.append(tuple(out_runs))

    def _cmp(a: int, b: int) -> int:
        ra, rb = runs[a], runs[b]
        ia = ib = oa = ob = 0
        na, nb = len(ra), len(rb)
        while ia < na and ib < nb:
            alo, ahi = ra[ia]
            blo, bhi = rb[ib]
            if alo == -1:
                if blo == -1:
                    if ahi != bhi:
                        return -1 if ahi < bhi else 1
                    ia += 1
                    ib += 1
                else:
                    vb = s_rank[blo + ob]
                    if ahi != vb:
                        return -1 if ahi < vb else 1
                    ia += 1
                    ob += 1
                    if blo + ob == bhi:
                        ib += 1
                        ob = 0
            elif blo == -1:
                va = s_rank[alo + oa]
                if va != bhi:
                    return -1 if va < bhi else 1
                ib += 1
                oa += 1
                if alo + oa == ahi:
                    ia += 1
                    oa = 0
            else:
                ca = alo + oa
                cb = blo + ob
                if ca == cb:
                    step = min(ahi - ca, bhi - cb)
                    oa += step
                    ob += step
                    if alo + oa == ahi:
                        ia += 1
                        oa = 0
                    if blo + ob == bhi:
                        ib += 1
                        ob = 0
                else:
                    return -1 if ca < cb else 1
        if ia < na:
            return 1
        if ib < nb:
            return -1
        return 0

    order = sorted(range(m_count), key=functools.cmp_to_key(_cmp))
    ranks = [0] * m_count
    for pos in range(1, m_count):
        cur, prev = order[pos], order[pos - 1]
        ranks[cur] = ranks[prev] + (1 if _cmp(prev, cur) != 0 else 0)
    return ranks


def _freq_close(
    other: np.ndarray, opos: int, opiv: float, frequencies: np.ndarray, pivot: int, piv: float, shape: tuple[int, ...]
) -> bool:
    """Sound O(1) single-pivot witness rejection before the exact L_inf <= PROPOSAL_FREQUENCY_TIE check."""
    if other.shape != shape:
        return False
    eps = PROPOSAL_FREQUENCY_TIE
    if pivot >= 0 and abs(piv - float(other[pivot])) > eps:
        return False
    if opos >= 0 and abs(float(frequencies[opos]) - opiv) > eps:
        return False
    return bool(np.max(np.abs(other - frequencies)) <= eps)


class _Starts:
    """Distinct (panel, frequencies) starts: the same panel bytes with frequencies equal up to
    PROPOSAL_FREQUENCY_TIE is one start (the first one generated is kept). Uses an exact spatial
    grid of width 2 * PROPOSAL_FREQUENCY_TIE on the leading frequency coordinates plus a sound O(1)
    single-pivot coordinate witness before the exact L_inf check, keeping worst-case proposal
    deduplication O(K^3) even when leading coordinates collide."""

    _STEP = 2.0 * PROPOSAL_FREQUENCY_TIE

    def __init__(self):
        self.by_panel: dict[
            tuple[str, tuple[int, ...], bytes], dict[tuple[int, ...], list[tuple[np.ndarray, int, float]]]
        ] = {}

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

    def add(self, panel, frequencies, pivot: int = -1) -> bool:
        """Record a start; False when an equal one was recorded before. ``pivot`` is an optional
        bumped-coordinate index (or -1) used as a sound O(1) witness before the exact L_inf test."""
        return self.add_key(_panel_packed_key(panel), frequencies, pivot)

    def add_key(
        self, panel_key: tuple[str, tuple[int, ...], bytes], frequencies, pivot: int = -1
    ) -> bool:
        """Record a start by precomputed ``panel_key`` without requiring a materialized panel."""
        frequencies = np.asarray(frequencies, dtype=np.float64)
        shape = frequencies.shape
        piv = float(frequencies[pivot]) if pivot >= 0 else 0.0
        buckets = self.by_panel.setdefault(panel_key, {})
        bucket = self._bucket(frequencies)
        if bucket is None:
            # Non-finite fallback: check every bucket for this panel.
            for group in buckets.values():
                for other, opos, opiv in group:
                    if _freq_close(other, opos, opiv, frequencies, pivot, piv, shape):
                        return False
            buckets.setdefault((-1, -1, -1), []).append((frequencies, pivot, piv))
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
            for other, opos, opiv in group:
                if _freq_close(other, opos, opiv, frequencies, pivot, piv, shape):
                    return False
        buckets.setdefault(bucket, []).append((frequencies, pivot, piv))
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
    lazy_merges: bool = False,
) -> Iterator[tuple[str, np.ndarray | _LazyMerge, np.ndarray, int | tuple[int, int, np.ndarray] | None]]:
    """(kind, panel, frequencies, origin) of every drop, merge and add start.

    origin: the deleted row j of a drop; (i, j, consensus) of the merge of rows i < j (row j
    deleted, row i set to the occupancy-weighted consensus); None for an add. Starts equal to an
    earlier one (same panel, frequencies equal up to rounding) are skipped. ``ties`` counts the
    consensus band decisions (kind "ls.consensus.band": one per merge, inside the tie when some
    site's probability lies within the band); ``census_key`` records the sites near 1/2.
    When ``lazy_merges=True``, binary sorted merge proposals yield lightweight ``_LazyMerge``
    descriptors instead of materialising O(K^3 L) merge panels upfront.
    """
    panel = np.ascontiguousarray(fit.panel, dtype=np.int64)
    f = np.asarray(fit.frequencies, dtype=np.float64)
    seen = _Starts()
    seen.add(panel, f)
    collect = census_key is not None and census_enabled(sink=census_sink)
    if len(panel) > 1:
        assert fit.occupancy is not None and fit.allele_probability is not None
        sorted_info = _sorted_binary_row_keys(panel)
        base_packed = (
            np.packbits(panel.astype(np.uint8, copy=False), axis=1)
            if (lazy_merges and sorted_info is not None)
            else None
        )
        k_panel, length = panel.shape
        for i in range(len(panel)):
            if sorted_info is not None:
                p, q = np.delete(panel, i, axis=0), np.delete(f, i)
                q = q / q.sum()
            else:
                p, q = canonical(np.delete(panel, i, axis=0), np.delete(f, i))
            if seen.add(p, q):
                yield "drop", p, q, i
        # The consensus is only an initialisation; the same model refits it.
        for i in range(len(panel)):
            for j in range(i + 1, len(panel)):
                weight = fit.occupancy[i] + fit.occupancy[j]
                mean = np.divide(
                    fit.occupancy[i] * fit.allele_probability[i] + fit.occupancy[j] * fit.allele_probability[j],
                    weight,
                    out=np.full(panel.shape[1], 0.5),
                    where=weight > 0,
                )
                consensus = merge_consensus(panel[i], mean, panel[j], reverse=reverse)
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
                pivot = -1
                if sorted_info is not None:
                    row_keys, row_index = sorted_info
                    c_pack = np.packbits(consensus.astype(np.uint8, copy=False))
                    ckey = c_pack.tobytes()
                    hit = row_index.get(ckey)
                    pair_mass = f[i] + f[j]
                    ins = -1
                    if hit == i:
                        q = np.delete(f, j)
                        q[i] = pair_mass
                        pivot = i
                        pos_code = -2
                        k_out = k_panel - 1
                    elif hit == j:
                        q = np.delete(f, i)
                        q[j - 1] = pair_mass
                        pivot = j - 1
                        pos_code = -3
                        k_out = k_panel - 1
                    elif hit is not None:
                        q = np.delete(f, (i, j))
                        slot = hit - (1 if hit > i else 0) - (1 if hit > j else 0)
                        q[slot] = pair_mass + q[slot] if i < hit else q[slot] + pair_mass
                        pos_code = -1
                        k_out = k_panel - 2
                    else:
                        ins = bisect.bisect_left(row_keys, ckey)
                        pos_code = ins - (1 if ins > i else 0) - (1 if ins > j else 0)
                        q = np.insert(np.delete(f, (i, j)), pos_code, pair_mass)
                        k_out = k_panel - 1
                    q = q / q.sum()
                    if base_packed is not None:
                        pkey = _merge_packed_key(base_packed, k_panel, length, i, j, c_pack, pos_code, ins)
                        if seen.add_key(pkey, q, pivot):
                            yield "merge", _LazyMerge(k_out, pos_code), q, (i, j, consensus)
                        continue
                    p = _materialize_merge_panel(panel, i, j, consensus, _LazyMerge(k_out, pos_code))
                else:
                    p, q = np.delete(panel, j, axis=0), np.delete(f, j)
                    p[i] = consensus
                    q[i] += f[j]
                    p, q = canonical(p, q)
                if seen.add(p, q, pivot):
                    yield "merge", p, q, (i, j, consensus)
    for row in bank:
        if np.any(np.all(panel == row, axis=1)):
            continue
        p, q = canonical(np.vstack((panel, row)), np.r_[f * len(panel) / (len(panel) + 1), 1 / (len(panel) + 1)])
        if seen.add(p, q):
            yield "add", p, q, None


def merge_lower_bound(
    drop_panel,
    drop_frequencies,
    drop_order,
    statistics,
    merged_panel,
    merged_frequencies,
    kept,
    consensus,
    *,
    drop_row_map: dict[bytes, int] | None = None,
    drop_row_keys: list[bytes] | None = None,
) -> float:
    """EM lower bound on a merge's log likelihood from one drop panel's statistics.

    The merge of rows i and j equals the drop-j panel with row i replaced by the consensus (and
    the drop-i panel with row j replaced), with the pair's mass on the consensus. Under the drop
    posterior, Jensen's inequality gives LL(merge) >= LL(drop) + the kept row's complete-data
    flip gains at the consensus-changed sites + sum_a counts_a log(q'_a / q''_a) (counts:
    expected initial plus redraw-destination copies). A consensus equal to another row splits
    that row's mass proportionally to counts. O(L log K + K) per call with precomputed sorted
    ``drop_row_keys`` / ``drop_row_map`` (O(K L log K) standalone via ``unique_rows``).
    """
    log_likelihood_value, flip_gains, counts = statistics
    row = int(drop_order[kept])
    changed = consensus != drop_panel[row]
    used = counts > 0
    if (
        drop_row_map is not None
        and drop_row_keys is not None
        and len(consensus) > 0
        and int(consensus.min()) >= 0
        and int(consensus.max()) <= 1
    ):
        ckey = np.packbits(np.asarray(consensus, dtype=np.uint8)).tobytes()
        hit = drop_row_map.get(ckey)
        idx = np.arange(len(drop_panel), dtype=np.intp)
        if hit is None or hit == row:
            ins = row if hit == row else bisect.bisect_left(drop_row_keys, ckey)
            pos = ins - (1 if ins > row else 0)
            after = idx - (idx > row)
            inverse = after + (after >= pos)
            inverse[row] = pos
            frequency = merged_frequencies[inverse]
            frequency_term = float(np.sum(counts[used] * (np.log(frequency[used]) - np.log(drop_frequencies[used]))))
            return log_likelihood_value + float(flip_gains[row, changed].sum()) + frequency_term
        inverse = idx - (idx > row)
        inverse[row] = hit - (1 if hit > row else 0)
        n_unique = len(drop_panel) - 1
    else:
        rows = drop_panel.copy()
        rows[row] = consensus
        unique, inverse = unique_rows(rows, return_inverse=True)
        inverse = inverse.reshape(-1)
        n_unique = len(unique)
    group_counts = np.bincount(inverse, weights=counts, minlength=n_unique)
    group_sizes = np.bincount(inverse, minlength=n_unique)
    share = np.where(
        group_counts[inverse] > 0,
        counts / np.where(group_counts[inverse] > 0, group_counts[inverse], 1.0),
        1.0 / group_sizes[inverse],
    )
    frequency = merged_frequencies[inverse] * share
    frequency_term = float(np.sum(counts[used] * (np.log(frequency[used]) - np.log(drop_frequencies[used]))))
    return log_likelihood_value + float(flip_gains[row, changed].sum()) + frequency_term


def merge_bounds(panel, drops, merges, prepared, buffers=None, *, drop_scores=None):
    """EM lower bounds of all merges (one forward-backward per drop panel, sharing one K - 1
    workspace); each merge takes the larger of its two bounds. Returns (bounds, passes).
    When ``drop_scores`` dict is provided, records each evaluated drop panel's log-likelihood."""
    workspace = PathWorkspace(len(panel) - 1, prepared, buffers)
    statistics, orders, row_info = {}, {}, {}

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
            row_info[dropped] = _sorted_binary_row_keys(drop_panel)
        info = row_info[dropped]
        return merge_lower_bound(
            drop_panel,
            drop_frequency,
            orders[dropped],
            statistics[dropped],
            merged_panel,
            merged_frequency,
            kept,
            consensus,
            drop_row_map=None if info is None else info[1],
            drop_row_keys=None if info is None else info[0],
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
    panel, merges, bounds, tolerance, ties: TieCounter | None = None, *, reverse: bool, panel_rank: list[int] | None = None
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

    n_merges = len(merges)
    rep_reverse = fixed_policy("selection.search.merge_representative", tolerance, reverse=reverse).reverse
    use_rev = reverse_conventions(rep_reverse)
    quantum = float(tolerance)
    guard = BOUNDARY_GUARD * float(DECISION_MOTION)

    merge_rank: list | None = None
    sx: list[float] | None = None
    sorted_all: list[int] | None = None
    has_nan = False

    def _ensure_sorted() -> None:
        nonlocal merge_rank, sx, sorted_all, has_nan
        if sorted_all is not None:
            return
        if not math.isfinite(quantum) or quantum <= 0.0:
            raise ValueError("the tie quantum must be positive and finite")
        pr = _merge_panel_ranks(panel, merges) if panel_rank is None else panel_rank
        groups: dict[int, list[int]] = {}
        for m_idx, r_val in enumerate(pr):
            groups.setdefault(r_val, []).append(m_idx)
        if len(groups) == n_merges:
            merge_rank = pr
        else:
            # Only merges sharing identical panel bytes compare frequency bytes; MSD radix keeps O(K^3) total.
            merge_rank = [(pr[m_idx], 0) for m_idx in range(n_merges)]
            for group in groups.values():
                if len(group) > 1:
                    gbytes = [merges[m_idx][1].tobytes() for m_idx in group]
                    sub = (
                        _msd_bytes_ranks(gbytes)
                        if len({len(item) for item in gbytes}) == 1
                        else _dense_ranks(gbytes)
                    )
                    for m_idx, sr in zip(group, sub, strict=True):
                        merge_rank[m_idx] = (pr[m_idx], sr)
        sx = [-1.0 * float(bounds[m_idx]) for m_idx in range(n_merges)]
        has_nan = any(math.isnan(v) for v in sx)
        if has_nan:
            sorted_all = sorted(
                range(n_merges),
                key=lambda m_idx: (math.isnan(sx[m_idx]), 0.0 if math.isnan(sx[m_idx]) else sx[m_idx], merge_rank[m_idx]),
            )
        else:
            sorted_all = sorted(range(n_merges), key=lambda m_idx: (sx[m_idx], merge_rank[m_idx]))

    def _pick_from_exact_iter(it) -> int:
        assert sx is not None and merge_rank is not None
        current = -1
        boundary_count = 0
        start_value = 0.0
        class0_count = 0
        pos = 0
        best_m = -1
        best_rk = None
        for m in it:
            value = sx[m]
            if has_nan and math.isnan(value):
                raise ValueError("tie classes of NaN are undefined")
            if pos and value != start_value:
                gap = value - start_value
                if math.isfinite(gap) and abs(gap - quantum) <= guard:
                    boundary_count += 1
            if pos == 0 or (value != start_value and not (value - start_value <= quantum)):
                if pos and current == 0:
                    class0_count = pos
                    if ties is None and not has_nan:
                        break
                current += 1
                start_value = value
            if current == 0:
                rk = merge_rank[m]
                if best_m < 0 or (
                    (rk > best_rk or (rk == best_rk and m < best_m))
                    if use_rev
                    else (rk < best_rk or (rk == best_rk and m < best_m))
                ):
                    best_m = m
                    best_rk = rk
            pos += 1
        if pos and current == 0:
            class0_count = pos
        if ties is not None:
            ties.add_counts("ls.rank.merge_representative", 1, int(class0_count > 1), 0, boundary_count)
        return best_m

    chosen = set()
    for k in range(len(panel)):
        nearest = sorted(
            {
                order[(min(k, int(n)), max(k, int(n)))]
                for n in np.flatnonzero(rows[k] == rows[k].min())
                if (min(k, int(n)), max(k, int(n))) in order
            }
        )
        if len(nearest) == 1:
            chosen.add(nearest[0])
        elif nearest:
            _ensure_sorted()
            assert sx is not None and merge_rank is not None
            if has_nan and any(math.isnan(sx[m]) for m in nearest):
                raise ValueError("tie classes of NaN are undefined")
            nearest.sort(key=lambda m: (sx[m], merge_rank[m]))
            chosen.add(_pick_from_exact_iter(nearest))
        valid = (pairs[:, 0] != k) & (pairs[:, 1] != k)
        if valid.any():
            minimum = distance[valid, k].min()
            hit = valid & (distance[:, k] == minimum)
            hit_count = int(np.count_nonzero(hit))
            if hit_count == 1:
                chosen.add(int(np.argmax(hit)))
            elif hit_count > 1:
                _ensure_sorted()
                assert sorted_all is not None
                hit_list = hit.tolist()
                chosen.add(_pick_from_exact_iter(m for m in sorted_all if hit_list[m]))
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
    """Exact O(K^2 L) memo key for merge bounds: (panel, frequencies) once plus per-merge
    (i, j, k_out, merged_frequency, consensus) without hashing redundant O(K^3 L) merged panels."""
    digest = hashlib.blake2b(digest_size=20)
    for array in (panel, frequencies):
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(memoryview(value).cast("B"))
    digest.update(f"|merges:{len(merges)}|".encode())
    for merged_panel, merged_frequency, (i, j, consensus) in merges:
        k_out = _merge_k_out(merged_panel)
        digest.update(f"|{int(i)},{int(j)},{int(k_out)}|".encode())
        for array in (merged_frequency, consensus):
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
        self._obs_scores: dict[bytes, float] = {}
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


SEARCH_INPUT_KEY_VERSION = "selection-search-v4"


def search_input_key(
    start: np.ndarray,
    bank: np.ndarray,
    prepared: PreparedBlock,
    search_config: PathSearchParameters,
    founders: np.ndarray | ContextFounders | None,
    reverse: bool = False,
    *,
    max_founders: int | None = None,
) -> str:
    """Exact deterministic-search inputs: start, bank, data (including site_frequency), model and
    search settings, deduplicated canonical context founders, and the tie convention."""
    arrays = (start, bank, prepared.gl, prepared.observed, prepared.rates, prepared.site_frequency)
    return json_digest(
        {
            # The allowance, scaling caps and convention affect the shortlist, so all belong to search identity.
            "version": "selection-search-v4",
            "merge_exact_codes_per_round": MERGE_EXACT_CODES_PER_ROUND,
            "batch_start_round": BATCH_START_ROUND,
            "batch_trial_max_steps": BATCH_TRIAL_MAX_STEPS,
            "batch_snaps_max_steps": BATCH_SNAPS_MAX_STEPS,
            "batch_snaps_max_calls": BATCH_SNAPS_MAX_CALLS,
            "snap_max_iterations": SNAP_MAX_ITERATIONS,
            "bank_fit_k_factor": BANK_FIT_K_FACTOR,
            "bank_fit_k_extra": BANK_FIT_K_EXTRA,
            "round_backstop_mode": "bounded_by_start_k",
            "max_founders": None if max_founders is None else int(max_founders),
            "reverse": bool(reverse),
            "arrays": tuple(array_digest(value) for value in arrays),
            "context": context_digest(founders, prepared.site_frequency),
            "unknown_mass": prepared.unknown_mass,
            "search": search_config,
        }
    )


def tied_cut(classes, limit: int, cap: int) -> tuple[int, bool]:
    """(how many proposals of tie-class order ``classes.order`` (core.ties.TieClasses) are
    refitted, overflow). Whole tie classes are admitted until at least ``limit``; when a class
    would take the total past ``cap``, retains the deterministic top ``min(total, cap)`` proposals
    in ``classes.order`` (flagging overflow) instead of collapsing to ``take`` or ``0`` (D04-07)."""
    total = len(classes.order)
    if total <= limit:
        return total, False
    if cap <= 0:
        return 0, True
    order = classes.order
    take = 0
    while take < total and take < limit:
        cut_class = classes.classes[int(order[take])]
        end = take
        while end < total and classes.classes[int(order[end])] == cut_class:
            end += 1
        if end > cap:
            return min(total, cap), True
        take = end
    return take, False


def _merge_screen(
    fit, merges, bounds, exact, score, screen, context, tolerance, search_config, reverse, work, *, panel_rank: list[int] | None = None
):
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
    O(K^2 F + K^3 + M (K + F)) = O(K^3) (dominator tree and incremental ``max_avoid`` reverse BFS), exact codes at
    most MERGE_EXACT_CODES_PER_ROUND x O(K^3), merge generation (``proposals``) builds and canonicalises M panels by
    one-row insertion in O(K^3 L), pivot-witness start de-duplication runs in O(K^3), and run-list dense canonical content
    ranks are precomputed once in O(K^2 L log K) (alongside O(N L K^3) likelihood screening)."""
    limit, cap = search_config.refits_per_kind, search_config.refits_per_kind_cap
    values = [None] * len(merges)
    base = []
    batch = []
    pair_drops = set()
    for index, (bound, (panel, frequency, origin)) in enumerate(zip(bounds, merges, strict=True)):
        k_out = _merge_k_out(panel)
        if index in exact:
            mat_panel = _materialize_merge_panel(fit.panel, origin[0], origin[1], origin[2], panel)
            bound = score(mat_panel, frequency)
        base.append(bound)
        if k_out == len(fit.panel) - 1:
            batch.append(index)
        else:
            # A consensus equal to a third row removes two rows. Its exact code shares the allowance
            # with ordinary merges; until requested it ranks at the sorted-minima optimistic value.
            values[index] = bound + _regularizer_from_description(
                k_out, frequency, screen.pair_drop_minima_lower(*origin[:2])
            )
            pair_drops.add(index)
    solved = [False] * len(merges)
    position = {}
    solve = None
    batch_row_cost = None
    batch_code_sums = None
    if batch:
        first = np.asarray([merges[n][2][0] for n in batch], dtype=np.int64)
        second = np.asarray([merges[n][2][1] for n in batch], dtype=np.int64)
        rows = np.asarray([merges[n][2][2] for n in batch], dtype=np.int64)
        batch_row_cost, certified, _free, code, lower, solve = screen.merge_batch(rows, first, second)
        batch_new_codes = row_code(rows, context.site_frequency)
        batch_code_sums = screen.row_code_sum - screen.row_codes[first] - screen.row_codes[second] + batch_new_codes
        position = {n: t for t, n in enumerate(batch)}
        for t, n in enumerate(batch):
            k_out = _merge_k_out(merges[n][0])
            frequency = merges[n][1]
            if certified[t]:
                values[n] = base[n] + _regularizer_from_description(k_out, frequency, float(code[t]))
                solved[n] = True
            else:
                values[n] = base[n] + _regularizer_from_description(k_out, frequency, float(lower[t]))

    def solve_merges(indices):
        kernel_indices = [n for n in indices if n not in pair_drops]
        if kernel_indices:
            _got_free, got_code = solve([position[n] for n in kernel_indices])
            for n, c_value in zip(kernel_indices, got_code, strict=True):
                k_out = _merge_k_out(merges[n][0])
                values[n] = base[n] + _regularizer_from_description(k_out, merges[n][1], float(c_value))
                solved[n] = True
        for n in indices:
            if n in pair_drops:
                mp, freq, orig = merges[n]
                mat_panel = _materialize_merge_panel(fit.panel, orig[0], orig[1], orig[2], mp)
                values[n] = base[n] + coded_regularizer(mat_panel, freq, context)
                solved[n] = True
        work["lazy_exact_codes"] = work.get("lazy_exact_codes", 0) + len(indices)

    if batch or pair_drops:
        allowance = int(MERGE_EXACT_CODES_PER_ROUND)
        rank_reverse = fixed_policy("selection.search.rank", tolerance, reverse=reverse).reverse
        pr = _merge_panel_ranks(fit.panel, merges) if panel_rank is None else panel_rank
        content_keys = [(pr[n], n) for n in range(len(merges))]
        spent = 0
        while True:
            classes = tie_classes(
                values,
                tolerance,
                content=content_keys,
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
                    key=(lambda n: (-values[n], -pr[n], -n))
                    if rank_reverse
                    else (lambda n: (-values[n], pr[n], n)),
                )
                pending = pending[: max(0, allowance - spent)]
                if pending:
                    solve_merges(pending)
                    spent += len(pending)
                work["merge_cap_unsolved"] = work.get("merge_cap_unsolved", 0) + sum(
                    1 for n in range(len(merges)) if not solved[n]
                )
                # Conservative feasible-matching upper bound on description for still-unsolved merges (D04-32)
                # so unsolved merges never retain an artificial optimistic bonus over exact-coded merges.
                for n in range(len(merges)):
                    if not solved[n]:
                        k_out = _merge_k_out(merges[n][0])
                        orig = merges[n][2]
                        if n in pair_drops:
                            upper_desc = screen.pair_drop_upper_bound(int(orig[0]), int(orig[1]))
                        else:
                            t_idx = position[n]
                            assert batch_row_cost is not None and batch_code_sums is not None
                            upper_desc = screen.merge_upper_bound(
                                int(orig[0]), int(orig[1]), batch_row_cost[t_idx], float(batch_code_sums[t_idx])
                            )
                        values[n] = base[n] + _regularizer_from_description(k_out, merges[n][1], upper_desc)
                break
            solve_merges(pending)
            spent += len(pending)
    work["lazy_unsolved"] = work.get("lazy_unsolved", 0) + sum(1 for flag in solved if not flag)
    return [(values[n], merges[n][0], merges[n][1]) for n in range(len(merges))]


def _disjoint_merge_candidates(entries: list[tuple[float, object]], tolerance: float) -> list[tuple[float, object]]:
    """Select vertex-disjoint improving merges without breaking symmetry inside any single-linkage tie class.

    Within each descending tie class (gap > ``tolerance``), merges sharing a panel row with another available
    merge in the same class are withheld together and their rows blocked from lower classes; disjoint merges
    in the class are kept with the class's maximum score so subsequent halving keeps the class intact.
    """
    ordered = sorted(entries, key=lambda item: -item[0])
    chosen: list[tuple[float, object]] = []
    used: set[int] = set()
    start = 0
    n = len(ordered)
    while start < n:
        end = start + 1
        while end < n and ordered[end - 1][0] - ordered[end][0] <= tolerance:
            end += 1
        class_score = ordered[start][0]
        avail = [item for item in ordered[start:end] if item[1][0] not in used and item[1][1] not in used]
        if avail:
            deg: dict[int, int] = {}
            for _val, origin in avail:
                i, j = int(origin[0]), int(origin[1])
                deg[i] = deg.get(i, 0) + 1
                deg[j] = deg.get(j, 0) + 1
            for _val, origin in avail:
                if deg[int(origin[0])] == 1 and deg[int(origin[1])] == 1:
                    chosen.append((class_score, origin))
            used.update(deg)
        start = end
    return chosen


def _apply_batch(fit: PathFit, kind: str, subset: list) -> tuple[np.ndarray, np.ndarray] | None:
    """Apply >= 2 drop, add, or pairwise vertex-disjoint merge moves simultaneously before canonicalisation."""
    panel, freq = fit.panel, fit.frequencies
    k = len(panel)
    if kind == "drop":
        if len(subset) >= k:
            return None
        keep = np.ones(k, dtype=bool)
        keep[np.asarray(subset, dtype=np.intp)] = False
        return canonical(panel[keep], freq[keep])
    if kind == "add":
        total = k + len(subset)
        batch_panel, batch_freq = canonical(
            np.vstack((panel, np.asarray(subset, dtype=np.int64))),
            np.concatenate((freq * (k / total), np.full(len(subset), 1.0 / total))),
        )
        return (batch_panel, batch_freq) if len(batch_panel) > k else None
    drop_mask = np.zeros(k, dtype=bool)
    new_rows = []
    new_freqs = []
    for i, j, consensus in subset:
        drop_mask[int(i)] = True
        drop_mask[int(j)] = True
        new_rows.append(consensus)
        new_freqs.append(float(freq[int(i)] + freq[int(j)]))
    kept_panel = panel[~drop_mask]
    kept_freq = freq[~drop_mask]
    merged = np.asarray(new_rows, dtype=np.int64)
    rows = np.vstack((kept_panel, merged)) if len(kept_panel) else merged
    return canonical(rows, np.concatenate((kept_freq, np.asarray(new_freqs, dtype=np.float64))))


def _cap_add_batch_entries(
    ordered: list[tuple[float, object]], max_add: int, tolerance: float
) -> list[tuple[float, object]]:
    """Return the longest prefix of whole descending tie classes (consecutive gap <= ``tolerance``) with
    length ``<= max_add`` (never splitting a tie class; empty when ``max_add < 2`` or class 0 exceeds ``max_add``)."""
    if max_add < 2:
        return []
    if len(ordered) <= max_add:
        return ordered
    kept = 0
    n = len(ordered)
    while kept < n:
        end = kept + 1
        while end < n and (ordered[end - 1][0] == ordered[end][0] or ordered[end - 1][0] - ordered[end][0] <= tolerance):
            end += 1
        if end > max_add:
            break
        kept = end
    return ordered[:kept] if kept >= 2 else []


def _batch_trial(
    fit: PathFit,
    kind: str,
    entries: list[tuple[float, object]],
    base_obj: float,
    target_obj: float,
    tolerance: float,
    fit_panel,
    objective,
    seen_starts: set[tuple[bytes, bytes]],
    start_rank: int,
    winner_reverse: bool,
    *,
    k_peak_cap: int | None = None,
    max_steps: int = BATCH_TRIAL_MAX_STEPS,
    on_add_cap=None,
) -> tuple[PathFit, str, int, bytes] | None:
    """Evaluate a batched-halving sequence of whole tie classes (size >= 2) and return the best improving batch.

    For ``kind == "add"``, ``ordered`` is trimmed along whole tie-class boundaries so
    ``len(fit.panel) + len(subset) <= k_peak_cap`` (default ``search_peak_founders(len(fit.panel))``).
    At most ``max_steps`` novel batch sizes invoke ``fit_panel``.
    """
    if len(entries) < 2 or max_steps <= 0:
        return None
    ordered = (
        _disjoint_merge_candidates(entries, tolerance)
        if kind == "merge"
        else sorted(entries, key=lambda item: -item[0])
    )
    if kind == "add":
        cap = search_peak_founders(len(fit.panel)) if k_peak_cap is None else max(len(fit.panel), int(k_peak_cap))
        capped = _cap_add_batch_entries(ordered, cap - len(fit.panel), tolerance)
        if len(capped) < len(ordered) and on_add_cap is not None:
            on_add_cap()
        ordered = capped
    evaluated: list[tuple[float, PathFit, int, bytes]] = []
    step = 0
    tested = 0
    while len(ordered) >= 2 and tested < max_steps:
        built = _apply_batch(fit, kind, [origin for _val, origin in ordered])
        if built is not None:
            batch_panel, batch_freq = built
            key = (batch_panel.tobytes(), batch_freq.tobytes())
            if key not in seen_starts:
                seen_starts.add(key)
                tested += 1
                trial = fit_panel(batch_panel, batch_freq)
                val = objective(trial)
                if improves(val, base_obj, tolerance):
                    evaluated.append((val, trial, start_rank + step, key[0]))
                    if improves(val, target_obj, tolerance):
                        break
        gains = np.fromiter((val for val, _origin in ordered), dtype=np.float64, count=len(ordered))
        next_size = _batch_halve_size(gains, absolute=tolerance)
        if next_size == 0:
            break
        ordered = ordered[:next_size]
        step += 1
    if not evaluated:
        return None
    if len(evaluated) == 1:
        _val, trial, rank, pbytes = evaluated[0]
        return trial, kind, rank, pbytes
    classes = tie_classes(
        [item[0] for item in evaluated],
        tolerance,
        secondary=[(len(item[1].panel),) for item in evaluated],
        content=[(item[1].panel.tobytes(), item[2]) for item in evaluated],
        descending=True,
        motion=DECISION_MOTION,
        reverse=winner_reverse,
    )
    _val, trial, rank, pbytes = evaluated[int(classes.order[0])]
    return trial, kind, rank, pbytes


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
    max_founders: int | None = None,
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
    input_key = search_input_key(
        start, bank, prepared, search_config, context, reverse, max_founders=max_founders
    )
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

    obs_cols = np.asarray(prepared.observed, dtype=np.bool_).any(axis=0)
    has_unobserved_cols = not bool(obs_cols.all())

    def score(panel, frequency) -> float:
        memo_key = content_key(panel, frequency)
        value = memo.scores.get(memo_key)
        if value is None:
            if has_unobserved_cols:
                obs_key = content_key(panel[:, obs_cols], frequency)
                value = memo._obs_scores.get(obs_key)
                if value is None:
                    value = log_likelihood(panel, frequency, prepared)
                    work["score_calls"] += 1
                    memo._obs_scores[obs_key] = value
                else:
                    memo.hits["scores"] += 1
                memo.scores[memo_key] = value
                return value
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
        base_k = int(saved.get("base_k", len(fit.panel)))
        work.update(saved["work"])
    else:
        search_start, fit, start_was_incumbent_panel, trace, first_round = _search_start(
            start, fit_panel, objective, incumbent_fit, tolerance, collect, census_key, census_sink
        )
        base_k = len(fit.panel)
    k_peak_cap = search_peak_founders(base_k) if max_founders is None else max(base_k, int(max_founders))

    def _on_add_cap() -> None:
        work["add_k_backstop"] = work.get("add_k_backstop", 0) + 1
        ties.note("ls.search.add.overflow", inside_tie=True)

    def round_state():
        return dict(
            input_key=input_key,
            round=round_index,
            search_start=search_start,
            fit=fit,
            trace=tuple(trace),
            start_was_incumbent_panel=start_was_incumbent_panel,
            base_k=base_k,
            work=dict(work),
        )

    round_backstop = False
    for round_index in itertools.count(first_round):
        if progress is not None:
            progress.boundary("search", round_state)
        if round_index >= search_config.round_backstop(min(len(fit.panel), base_k)):
            round_backstop = True
            break
        ranked: dict[str, list] = {}
        origins: dict[str, list] = {}
        drops: dict = {}
        drop_items: list = []
        merges: list = []
        fit = complete(fit)
        base_obj = objective(fit)
        # One matching pass supplies every drop/add code; merge requests share one round allowance.
        screen = ContextScreen(fit.panel, context) if context is not None and len(context) else None
        current_rows = {row.tobytes(): index for index, row in enumerate(fit.panel)}
        add_capped_round = False
        for kind, panel, frequency, origin in proposals(
            fit,
            bank,
            ties,
            None if not collect else f"{census_key}/r{round_index}",
            reverse=reverse,
            census_sink=census_sink,
            lazy_merges=True,
        ):
            if kind == "add" and len(fit.panel) >= k_peak_cap:
                add_capped_round = True
                continue
            if kind == "merge":
                # Screened below by its EM lower bound, not an exact forward.
                ranked.setdefault(kind, [])
                merges.append((panel, frequency, origin))
                continue
            added = None if kind == "drop" else next(row for row in panel if row.tobytes() not in current_rows)
            if screen is None:
                code = coded_regularizer(panel, frequency, context, prepared.site_frequency)
            elif kind == "drop":
                code = regularizer(panel, frequency, screen.drop(int(origin))[1])
            else:
                code = regularizer(panel, frequency, screen.add(added)[1])
            if kind == "drop":
                ranked.setdefault(kind, [])
                drops[origin] = (panel, frequency)
                drop_items.append((origin, panel, frequency, code))
            else:
                value = score(panel, frequency) + code
                ranked.setdefault(kind, []).append((value, panel, frequency))
                origins.setdefault(kind, []).append(added)
        if add_capped_round:
            _on_add_cap()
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
            origins.setdefault("drop", []).append(int(origin))
        merge_panel_rank: list[int] | None = None
        if merges:
            merge_panel_rank = _merge_panel_ranks(fit.panel, merges)
            exact = double_removal_merges(
                fit.panel, merges, bounds, tolerance, ties, reverse=reverse, panel_rank=merge_panel_rank
            )
            work["exact_merges"] += len(exact)
            origins["merge"] = [origin for _panel, _frequency, origin in merges]
            if screen is not None:
                ranked["merge"].extend(
                    _merge_screen(
                        fit,
                        merges,
                        bounds,
                        exact,
                        score,
                        screen,
                        context,
                        tolerance,
                        search_config,
                        reverse,
                        work,
                        panel_rank=merge_panel_rank,
                    )
                )
            else:
                sf_eff = (
                    context.site_frequency
                    if context is not None
                    else _site_frequency(prepared.site_frequency, fit.panel.shape[1])
                )
                base_rc = row_code(fit.panel, sf_eff).tolist()
                k_cur = len(fit.panel)
                for index, (bound, (panel, frequency, origin)) in enumerate(zip(bounds, merges, strict=True)):
                    i_m, j_m, cons_m = origin
                    if index in exact:
                        mat_panel = _materialize_merge_panel(fit.panel, i_m, j_m, cons_m, panel)
                        bound = score(mat_panel, frequency)
                    if isinstance(panel, _LazyMerge):
                        k_out = panel.k_out
                        kept_terms = [base_rc[r] for r in range(k_cur) if r != i_m and r != j_m]
                        if k_out == k_cur - 1:
                            kept_terms.append(float(row_code(cons_m[None, :], sf_eff)[0]))
                        desc = float(math.fsum(kept_terms) - math.lgamma(k_out + 1.0))
                        reg_val = _regularizer_from_description(k_out, frequency, desc)
                    else:
                        reg_val = coded_regularizer(panel, frequency, context, prepared.site_frequency)
                    ranked["merge"].append((bound + reg_val, panel, frequency))
        trials = []
        seen_starts = {(fit.panel.tobytes(), fit.frequencies.tobytes())}
        winner_reverse = fixed_policy("selection.search.winner", tolerance, reverse=reverse).reverse
        limit, cap = search_config.refits_per_kind, search_config.refits_per_kind_cap
        for kind, options in ranked.items():
            # Tie classes of the screened scores; whole classes are refitted until at least
            # ``limit`` (a class crossing ``cap`` is left out whole and counted as an overflow).
            content = (
                [(merge_panel_rank[n], n) for n in range(len(options))]
                if kind == "merge" and merge_panel_rank is not None
                else [(option[1].tobytes(), n) for n, option in enumerate(options)]
            )
            classes = tie_classes(
                [option[0] for option in options],
                tolerance,
                content=content,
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
            kind_origins = origins.get(kind, [])
            trial_improving: list[tuple[float, object]] = []
            for rank, n in enumerate(ordered[:take]):
                idx = int(n)
                _score, panel, frequency = options[idx]
                if isinstance(panel, _LazyMerge):
                    i_m, j_m, cons_m = kind_origins[idx]
                    panel = _materialize_merge_panel(fit.panel, i_m, j_m, cons_m, panel)
                pbytes = panel.tobytes()
                seen_starts.add((pbytes, frequency.tobytes()))
                trial_fit = fit_panel(panel, frequency)
                trials.append((trial_fit, kind, rank, pbytes))
                t_obj = objective(trial_fit)
                if improves(t_obj, base_obj, tolerance):
                    trial_improving.append((t_obj, kind_origins[idx]))
            if round_index >= BATCH_START_ROUND:
                batch_entries = trial_improving
                if kind in ("drop", "add") and len(options) > take:
                    screened_improving = [
                        (options[n][0], kind_origins[n])
                        for n in range(len(options))
                        if improves(options[n][0], base_obj, tolerance)
                    ]
                    if len(screened_improving) > len(trial_improving):
                        batch_entries = screened_improving
                target_obj = max((val for val, _orig in trial_improving), default=base_obj)
                batched = _batch_trial(
                    fit,
                    kind,
                    batch_entries,
                    base_obj,
                    target_obj,
                    tolerance,
                    fit_panel,
                    objective,
                    seen_starts,
                    take,
                    winner_reverse,
                    k_peak_cap=k_peak_cap,
                    on_add_cap=_on_add_cap if kind == "add" else None,
                )
                if batched is not None:
                    trials.append(batched)
                    work["batch_trials"] = work.get("batch_trials", 0) + 1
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
        leading = winning_members(classes, objectives)
        same = [n for n in leading if trials[n][0].panel.tobytes() == panel_key]
        if len(same) > 1:
            winner = min(same, key=lambda n: (KIND_ORDER[trials[n][1]], trials[n][3], trials[n][2]))
        # Inside a tie only when the best class holds different founder sets (refits reaching the
        # same canonical panel are one candidate).
        ties.note(
            "ls.winner",
            inside_tie=len({trials[n][0].panel.tobytes() for n in leading}) > 1,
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
