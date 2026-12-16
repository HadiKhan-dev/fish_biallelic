"""Fit full-sib families with both production searches.

Method: docs/methods/relatedness.md.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from ...core.concurrency import ThreadSource, thread_count
from .class_kernels import FAMILY_FAMILY
from .family_kernels import (
    family_loglik_parallel,
    full_sib_gains,
    half_screen,
    half_sib_gains,
    merge_gains,
    pair_indices,
    screen_all,
    screen_one,
    screen_shapes,
)
from .keys import _ranked, _top
from .parameters import FamilyParameters
from .partition import _Partition
from .support import _support

_DEFAULT_FAMILY = FamilyParameters()


@dataclass(frozen=True)
class FamilyFit:
    """The fitted families (sample indices of the run's axis).

    members: one int64 array per family (sorted). parents: int64 [F, 2] sequenced sample per parent slot, -1 latent.
    member_support: float64 [N] Morgan-weighted share of support units (``ranges``, weighted by their working
    Morgans) on which the sample's family is its best placement
    (for a one-member family: on which staying alone beats joining any family; a latent one-member family is the
    sample alone, a tie, so it scores 0). parent_support: float64 [F, 2] Morgan-weighted share
    of support units on which the slot sample
    beats a latent slot (NaN for a latent slot). half_sib: int64 [H, 2] pairs of latent families sharing one latent
    parent better than not (gain above log N), half_sib_gain: float64 [H]. loglik: the objective. sweeps: search
    sweeps used; converged: whether the last sweep changed nothing. search: the search kept ("best_improvement" or
    "content_order"); search_margin: its objective minus the other search's.
    A slot sample's genotypes serve the model as a parent's would: it may be a parent, child (the two directions
    tie for a one-member family), sib or another close relative. Parent calls, direction and their support belong
    to the pedigree stage. With two source populations (rl21), slot_class: int64 [F, 2] the most probable ancestry
    class of each latent slot under the family's class posterior (-1 for a sequenced slot) and
    slot_class_probability: float64 [F] that class pair's posterior probability; None with one source.
    """

    members: tuple[np.ndarray, ...]
    parents: np.ndarray
    member_support: np.ndarray
    parent_support: np.ndarray
    half_sib: np.ndarray
    half_sib_gain: np.ndarray
    loglik: float
    sweeps: int
    converged: bool
    search: str = "best_improvement"
    search_margin: float = float("nan")
    slot_class: np.ndarray | None = None
    slot_class_probability: np.ndarray | None = None


class _PairGains:
    """Upper triangle in row order; no diagonal, lower triangle, or unused family slots."""

    def __init__(self, n):
        self.n = n
        rows = np.arange(n + 1, dtype=np.int64)
        self.offset = rows * (2 * n - rows - 1) // 2
        self.values = np.empty(n * (n - 1) // 2)

    def row(self, f):
        return self.values[self.offset[f] : self.offset[f + 1]]

    def get(self, f, g):
        return self.values[self.offset[f] + g - f - 1]

    def put(self, f, g, values):
        self.values[self.offset[f] + g - f - 1] = values

    def maximum(self, f):
        return self.row(f).max(initial=-np.inf)


def _agglomeration_entries(part: _Partition, first, second, gain, screen):
    """gain[first[t], second[t]] = the latent full-sib merge gain of the pair when positive and above its half-sib link
    gain, else -inf (pair_gains' comparison). The link is evaluated exactly only where its screen estimate is within the
    error bound of the full-sib gain (elsewhere the comparison is decided either way)."""
    first, second = np.asarray(first, dtype=np.int64), np.asarray(second, dtype=np.int64)
    full = np.empty(len(first))
    full_sib_gains(part.S, part.ll, first, second, part.logpi, full)
    entry = np.full(len(first), -np.inf)
    positive = np.flatnonzero(full > part.parameters.gain_tolerance)
    if len(positive):
        pi, y, Y, base = screen["pi"], screen["y"], screen["Y"], screen["half_base"]
        estimate = np.empty(len(positive))
        half_screen(part.S, part.logpi, pi, y, Y, base, first[positive], second[positive], estimate)
        value = full[positive]
        error = part.merge_error(first[positive], second[positive], estimate)
        above, below = value > estimate + error, value < estimate - error
        entry[positive[above]] = value[above]
        unsure = positive[~(above | below)]
        if len(unsure):
            half = np.empty(len(unsure))
            half_sib_gains(
                part.S,
                part.ll,
                np.ascontiguousarray(np.stack([first[unsure], second[unsure]], axis=1)),
                part.logpi,
                half,
            )
            entry[unsure] = np.where(full[unsure] > half, full[unsure], -np.inf)
    gain.put(first, second, entry)


class _BandNode:
    """AVL node keyed by ``(gain, f, g, vf, vg)`` caching the subtree's best canonical ``(pair_key, -f, -g)``."""

    __slots__ = ("v", "f", "g", "vf", "vg", "key", "rank", "best", "left", "right", "height")

    def __init__(self, v: float, f: int, g: int, vf: int, vg: int, rank):
        self.v = v
        self.f = f
        self.g = g
        self.vf = vf
        self.vg = vg
        self.key = (v, f, g, vf, vg)
        self.rank = rank
        self.best: _BandNode = self
        self.left: _BandNode | None = None
        self.right: _BandNode | None = None
        self.height = 1


def _band_pull(node: _BandNode) -> None:
    left = node.left
    right = node.right
    lh = left.height if left is not None else 0
    rh = right.height if right is not None else 0
    node.height = (lh if lh >= rh else rh) + 1
    best = node
    if left is not None and left.best.rank > best.rank:
        best = left.best
    if right is not None and right.best.rank > best.rank:
        best = right.best
    node.best = best


def _band_rot_left(a: _BandNode) -> _BandNode:
    b = a.right
    assert b is not None
    a.right = b.left
    b.left = a
    _band_pull(a)
    _band_pull(b)
    return b


def _band_rot_right(a: _BandNode) -> _BandNode:
    b = a.left
    assert b is not None
    a.left = b.right
    b.right = a
    _band_pull(a)
    _band_pull(b)
    return b


def _band_rebalance(node: _BandNode) -> _BandNode:
    _band_pull(node)
    left = node.left
    right = node.right
    lh = left.height if left is not None else 0
    rh = right.height if right is not None else 0
    if left is not None and lh - rh > 1:
        llh = left.left.height if left.left is not None else 0
        lrh = left.right.height if left.right is not None else 0
        if lrh > llh:
            node.left = _band_rot_left(left)
        return _band_rot_right(node)
    if right is not None and rh - lh > 1:
        rlh = right.left.height if right.left is not None else 0
        rrh = right.right.height if right.right is not None else 0
        if rlh > rrh:
            node.right = _band_rot_right(right)
        return _band_rot_left(node)
    return node


def _band_insert(root: _BandNode | None, node: _BandNode) -> _BandNode:
    if root is None:
        return node
    path: list[tuple[_BandNode, bool]] = []
    cur: _BandNode | None = root
    nk = node.key
    while cur is not None:
        go_left = nk < cur.key
        path.append((cur, go_left))
        cur = cur.left if go_left else cur.right
    repl: _BandNode = node
    while path:
        parent, went_left = path.pop()
        if went_left:
            parent.left = repl
        else:
            parent.right = repl
        repl = _band_rebalance(parent)
    return repl


def _band_delete(root: _BandNode | None, key) -> _BandNode | None:
    path: list[tuple[_BandNode, bool]] = []
    cur = root
    while cur is not None and cur.key != key:
        go_left = key < cur.key
        path.append((cur, go_left))
        cur = cur.left if go_left else cur.right
    if cur is None:
        return root
    if cur.left is None or cur.right is None:
        repl: _BandNode | None = cur.left if cur.left is not None else cur.right
    else:
        succ_path: list[_BandNode] = []
        succ = cur.right
        while succ.left is not None:
            succ_path.append(succ)
            succ = succ.left
        if succ_path:
            succ_path[-1].left = succ.right
            for i in range(len(succ_path) - 1, 0, -1):
                succ_path[i - 1].left = _band_rebalance(succ_path[i])
            succ.right = _band_rebalance(succ_path[0])
        succ.left = cur.left
        repl = _band_rebalance(succ)
    while path:
        parent, went_left = path.pop()
        if went_left:
            parent.left = repl
        else:
            parent.right = repl
        repl = _band_rebalance(parent)
    return repl


def _band_max(root: _BandNode) -> _BandNode:
    cur = root
    while cur.right is not None:
        cur = cur.right
    return cur


def _band_suffix_best(root: _BandNode | None, bound: float) -> _BandNode | None:
    best: _BandNode | None = None
    cur = root
    while cur is not None:
        if cur.v >= bound:
            if best is None or cur.rank > best.rank:
                best = cur
            right = cur.right
            if right is not None and right.best.rank > best.rank:
                best = right.best
            cur = cur.left
        else:
            cur = cur.right
    return best


def _agglomerate_loop(part: _Partition, gain: _PairGains, update_merged) -> None:
    """Shared greedy merge loop over packed upper-triangle ``gain`` using a lazy max-heap plus an AVL suffix tree
    over pulled pairs (each active pair is moved from ``rest_heap`` into the tree at most once; exact, O(N^2 log N)
    time and O(N^2) RAM even when merge gains oscillate)."""
    N = part.N
    tol = part.parameters.gain_tolerance
    pos = np.flatnonzero(gain.values > tol)
    if not len(pos):
        return
    alive = [False] * N
    for fi in part.live():
        alive[int(fi)] = True
    ver = [0] * N
    f_arr = np.searchsorted(gain.offset[1:], pos, side="right")
    g_arr = f_arr + 1 + pos - gain.offset[f_arr]
    rest_heap: list[tuple[float, int, int, int, int]] = [
        (-v, fi, 0, gi, 0)
        for v, fi, gi in zip(gain.values[pos].tolist(), f_arr.tolist(), g_arr.tolist(), strict=True)
        if alive[fi] and alive[gi]
    ]
    heapq.heapify(rest_heap)
    band_root: _BandNode | None = None
    while True:
        while band_root is not None:
            hi_node = _band_max(band_root)
            if alive[hi_node.f] and alive[hi_node.g] and hi_node.vf == ver[hi_node.f] and hi_node.vg == ver[hi_node.g]:
                break
            band_root = _band_delete(band_root, hi_node.key)
        while rest_heap:
            _, rf, rvf, rg, rvg = rest_heap[0]
            if alive[rf] and alive[rg] and rvf == ver[rf] and rvg == ver[rg]:
                break
            heapq.heappop(rest_heap)
        if band_root is None and not rest_heap:
            break
        top_band = _band_max(band_root).v if band_root is not None else -np.inf
        top_rest = -rest_heap[0][0] if rest_heap else -np.inf
        maximum = top_band if top_band >= top_rest else top_rest
        if maximum <= tol:
            break
        bound = maximum - tol
        pulled: list[tuple[float, int, int, int, int]] = []
        while rest_heap and -rest_heap[0][0] >= bound:
            item = heapq.heappop(rest_heap)
            _, rf, rvf, rg, rvg = item
            if alive[rf] and alive[rg] and rvf == ver[rf] and rvg == ver[rg]:
                pulled.append(item)
        if band_root is None and len(pulled) == 1:
            _, f, _, g, _ = pulled[0]
        else:
            for nv, rf, rvf, rg, rvg in pulled:
                band_root = _band_insert(band_root, _BandNode(-nv, rf, rg, rvf, rvg, (part.pair_key(rf, rg), -rf, -rg)))
            f = g = -1
            while band_root is not None:
                win = _band_suffix_best(band_root, bound)
                if win is None:
                    break
                band_root = _band_delete(band_root, win.key)
                if alive[win.f] and alive[win.g] and win.vf == ver[win.f] and win.vg == ver[win.g]:
                    f, g = win.f, win.g
                    break
            if f < 0:
                break
        thread_count(part.threads)
        part.merge(f, g, np.array([-1, -1]))
        alive[g] = False
        ver[f] += 1
        ver[g] += 1
        gain.row(g)[:] = -np.inf
        if g > 0:
            gain.put(np.arange(g, dtype=np.int64), g, -np.inf)
        others = np.asarray([h for h in part.live() if h != f], dtype=np.int64)
        if not len(others):
            break
        low, high = np.minimum(others, f), np.maximum(others, f)
        update_merged(f, others, low, high)
        updated = gain.get(low, high)
        good = np.flatnonzero(updated > tol)
        if len(good):
            vf_cur = ver[f]
            for li, hi_i, v in zip(low[good].tolist(), high[good].tolist(), updated[good].tolist(), strict=True):
                heapq.heappush(rest_heap, (-v, li, vf_cur if li == f else ver[li], hi_i, vf_cur if hi_i == f else ver[hi_i]))


def _agglomerate(part: _Partition):
    """Latent full-sib families from one-member families: repeatedly merge the pair with the largest full-sib gain,
    when positive and larger than its half-sib link gain.

    Only such gains are candidates, so the gain matrix keeps those (else -inf), and each row's maximum is kept and
    updated with the entries a merge changes. A screen (family_kernels.screen_all, screen_one: the full-sib gain in the
    linear domain, in float32) sets aside the pairs whose gain is below 0 by more than its error bound; only the
    others are evaluated exactly (_agglomeration_entries)."""
    if part.class_prior is not None:
        return _agglomerate_classes(part)
    N, M = part.N, part.M
    part.singletons()
    gain = _PairGains(N)
    W = np.ascontiguousarray((part.logpi[:, :, None] + part.logpi[:, None, :]).reshape(M, 9))
    W2 = W / 2
    m, A = np.empty((N, M)), np.empty((N, M, 9), dtype=np.float32)
    y, Y = np.empty((N, M)), np.empty((N, M, 3), dtype=np.float32)
    screen_shapes(part.S, part.everyone, W2, part.logpi, m, A, y, Y)
    full_base = m.sum(axis=1) - part.ll[:N]
    screen = dict(pi=np.exp(part.logpi), y=y, Y=Y, half_base=y.sum(axis=1) - part.ll[:N])
    # The screen writes directly into the packed table. Replace each bounded batch by exact gains (or -inf)
    # before the search starts; batching changes storage only, never arithmetic or candidate selection.
    thread_count(part.threads)
    screen_all(part.S, W, m, A, full_base, N, part.parameters.screen_tile, gain.values)
    for lo in range(0, len(gain.values), part.parameters.pair_batch):
        thread_count(part.threads)
        hi = min(len(gain.values), lo + part.parameters.pair_batch)
        pairs = pair_indices(N, lo, hi)
        first, second = pairs[:, 0], pairs[:, 1]
        estimate = gain.values[lo:hi]
        keep = estimate > -part.merge_error(first, second, estimate)
        first, second = first[keep], second[keep]
        gain.values[lo:hi] = -np.inf
        _agglomeration_entries(part, first, second, gain, screen)

    def _update_screened(f, others, low, high):
        screen_shapes(part.S, np.asarray([f], dtype=np.int64), W2, part.logpi, m, A, y, Y)
        full_base[f] = m[f].sum() - part.ll[f]
        screen["half_base"][f] = y[f].sum() - part.ll[f]
        estimate = np.empty(len(others))
        screen_one(part.S, W, m, A, full_base, f, others, estimate)
        gain.put(low, high, -np.inf)
        candidates = estimate > -part.merge_error(low, high, estimate)
        _agglomeration_entries(part, low[candidates], high[candidates], gain, screen)

    _agglomerate_loop(part, gain, _update_screened)


def _agglomerate_classes(part: _Partition):
    """_agglomerate with two source populations (rl21): the same merges by the same rule, every pair's entry exact
    (_Partition.class_pair_entries); no screen."""
    N = part.N
    part.singletons()
    gain = _PairGains(N)
    for lo in range(0, len(gain.values), part.parameters.pair_batch):
        thread_count(part.threads)
        hi = min(len(gain.values), lo + part.parameters.pair_batch)
        pairs = pair_indices(N, lo, hi)
        gain.values[lo:hi] = part.class_pair_entries(pairs[:, 0], pairs[:, 1])

    def _update_classed(_f, _others, low, high):
        gain.put(low, high, part.class_pair_entries(low, high))

    _agglomerate_loop(part, gain, _update_classed)


def _offer_gain(part: _Partition, f: int, k: int, p: int, member: bool, *, excluded: set[int] | None = None):
    """(gain, target) of filling family f's free slot k with sample p on the current partition: for a member, p
    first moves to its best other placement (target; -1 a new family). None when the offer no longer applies."""
    other = int(part.slots[f][1 - k])
    if member:
        if part.of[p] != f or len(part.members[f]) < 2:
            return None
        rest = part.member_parent(f)[p]
        # Exclude families descending from members[f] \ {p} so placing p as parent of f stays acyclic (A10-B07).
        # targets(p, exclude) also removes blocked_for(p), so unioning blocked_for over all members[f] (a single
        # O(N) traversal independent of p) yields the exact same candidate set.
        if excluded is None:
            exclude = part.blocked_for_any(part.members[f])
            exclude.add(int(f))
        else:
            exclude = excluded
        out_gain, target = part.best_placement(p, exclude=exclude)
        return (rest - part.ll[f]) + (out_gain - part.leave_gain(p)), target
    if part.of[p] == f:
        return None
    cached = part._slot_logliks.get((int(f), int(part.version[f])))
    if cached is not None:
        _, kept = cached
        if not np.isnan(kept[p]):
            return kept[p] - part.ll[f], None
    if part.class_prior is not None:
        return part.slotted(f, other, p) - part.ll[f], None
    return (
        family_loglik_parallel(part.S[f], part.S[f], 0.0, part.law(other), part.logpost[p], 0, part.M) - part.ll[f],
        None,
    )


def _assign_parents(part: _Partition, penalty: float, keep_versions=()) -> int:
    """One parent assignment per family with a free slot (best offers first): a sequenced non-member, or a member
    moved out to its best other placement first. Offers are ranked on the partition at the start of the sweep, and
    each is scored again on the current partition just before it is applied (earlier assignments change families),
    so an applied assignment raises the objective by more than ``penalty``; the parent graph must stay acyclic.
    Tied offers (gains within the tolerance, as a parent-offspring pair's two directions are) go to the offered
    parent with the larger content key, then the family with the larger key."""
    part.prune(keep_versions)
    live = part.live()
    open_families = [int(f) for f in live if -1 in part.slots[f]]
    movers = [p for f in open_families if len(part.members[f]) >= 2 for p in part.members[f]]
    part.sync_estimates(live)
    part.sync_leave(movers)
    part.prefetch_near_best(movers)
    offers = []
    for f in open_families:
        k = int(np.flatnonzero(part.slots[f] == -1)[0])
        other = int(part.slots[f][1 - k])
        allowed = np.ones(part.N, dtype=np.bool_)
        allowed[part.members[f]] = False
        if other >= 0:
            allowed[other] = False
        desc = part.descendants_of(part.members[f])
        if desc:
            allowed[list(desc)] = False
        gains = np.where(allowed, part.slot_logliks(f, allowed), np.nan)
        gains -= part.ll[f]
        if np.isfinite(gains).any():
            p = _top(gains, part.evidence_rank, part.parameters.gain_tolerance)
            offers.append((float(gains[p]), int(f), k, p, False))
        if len(part.members[f]) >= 2:
            excluded = part.blocked_for_any(part.members[f])
            excluded.add(int(f))
            for p in part.members[f]:
                gain, _ = _offer_gain(part, int(f), k, p, True, excluded=excluded)
                offers.append((float(gain), int(f), k, p, True))
    family_key = {int(f): part.key(f) for f in part.live()}
    offers = _ranked(
        offers,
        tolerance=part.parameters.gain_tolerance,
        key=lambda offer: (part.evidence_rank[offer[3]], family_key[offer[1]]),
    )
    changed, used_f, used_p = 0, set(), set()
    excl_clock = -1
    excl_cache: dict[int, set[int]] = {}
    for ranked, f, k, p, member in offers:
        if ranked <= penalty or f in used_f or p in used_p or not part.members[f]:
            continue
        if part.slots[f][k] != -1 or p in part.slots[f]:
            continue
        excluded = None
        if member:
            if excl_clock != part.clock:
                excl_cache.clear()
                excl_clock = part.clock
            excluded = excl_cache.get(f)
            if excluded is None:
                excluded = part.blocked_for_any(part.members[f])
                excluded.add(int(f))
                excl_cache[f] = excluded
        current = _offer_gain(part, f, k, p, member, excluded=excluded)
        if current is None or not current[0] > penalty:
            continue
        undo = None
        if member:
            undo = f
            part.move(p, current[1])
        part.slots[f][k] = p
        if not part.acyclic_with_parent(f, p):
            part.slots[f][k] = -1
            if undo is not None:
                part.move(p, undo)
            continue
        part.ll[f] = part.score(f)
        part.touch(f)
        used_f.add(f)
        used_p.add(p)
        changed += 1
    return changed


_EMPTY_SET: frozenset[int] = frozenset()


def _pick_sparse_move(part: _Partition, candidates: np.ndarray, cand_fams: list[list[int]], leave: np.ndarray, tol: float):
    """Select the winning ``(sample, target)`` among screened ``candidates`` and their near-best family lists."""
    pair_fams: list[int] = []
    pair_samples: list[int] = []
    cand_list = candidates.tolist()
    for c, fams in zip(cand_list, cand_fams, strict=True):
        if fams:
            pair_fams.extend(fams)
            pair_samples.extend([c] * len(fams))
    if pair_fams:
        part.sync_pairs(pair_fams, pair_samples)
    n_cand = len(cand_list)
    eligible = np.full(n_cand, -np.inf, dtype=np.float64)
    targets = np.full(n_cand, -1, dtype=np.int64)
    solo = part.solo
    join = part.join
    for ci, (c, fams) in enumerate(zip(cand_list, cand_fams, strict=True)):
        sc = float(solo[c])
        if not fams:
            tgt, best_join = -1, sc
        else:
            vals = [float(join[g, c]) for g in fams]
            mx = max(vals)
            best = sc if sc >= mx else mx
            if sc >= best - tol:
                tgt, best_join = -1, sc
            else:
                cut = best - tol
                tied_idx = [m for m, v in enumerate(vals) if v >= cut]
                m = tied_idx[0] if len(tied_idx) == 1 else max(
                    tied_idx, key=lambda idx: (part.key(fams[idx]), -fams[idx])
                )
                tgt, best_join = fams[m], vals[m]
        val = float(leave[c]) + best_join
        if val > tol:
            eligible[ci] = val
            targets[ci] = tgt
    if not np.isfinite(eligible).any():
        return None
    j = _top(eligible, part.evidence_rank[candidates], tol)
    return int(cand_list[j]), int(targets[j])


def _moves(part: _Partition) -> int:
    """Best-improvement single-sample moves: repeatedly the one move with the largest gain over all
    samples, each sample to its best valid placement (another family, or a new one-member family), at most N moves per
    sweep, until no move gains more than the tolerance. Ties go to content keys (_top), so the moves do not depend
    on sample names or input order.

    Every sample's leave gain is kept exactly, and its join gains as the screen's estimates (_Partition.estimate,
    within their error bound of the exact gains): a move changes only its two families, so only their rows are
    estimated again. After the first move, per-sample lazy max-heaps avoid scanning the full (N, F) estimate matrix
    on every move, preserving exact candidate selection in O(N^2 log F) instead of O(N^2 F)."""
    N = part.N
    if N <= 0:
        return 0
    tol = part.parameters.gain_tolerance
    solo = part.solo
    of = part.of
    max_abs_solo = float(np.abs(solo).max())
    thread_count(part.threads)
    live = part.live()
    part.sync_estimates(live)
    part.sync_leave(part.everyone)
    leave = part.leave

    heaps: list[list[tuple[float, int, int]]] | None = None
    is_live = np.zeros(N, dtype=np.bool_)
    fam_ver = np.zeros(N, dtype=np.int64)
    fam_max_abs = np.zeros(N, dtype=np.float64)
    blocked_set: list[set[int] | frozenset[int]] = [_EMPTY_SET for _ in range(N)]
    blocked_valid = np.zeros(N, dtype=np.bool_)
    deferred_blocked: list[list[int]] = [[] for _ in range(N)]
    top_est = np.empty(N, dtype=np.float64)

    def get_blocked(g: int) -> set[int] | frozenset[int]:
        if blocked_valid[g]:
            return blocked_set[g]
        blocked_valid[g] = True
        if part.slots[g, 0] < 0 and part.slots[g, 1] < 0:
            blocked_set[g] = _EMPTY_SET
        else:
            blocked_set[g] = part.blocked(g)
        return blocked_set[g]

    def update_fam_max(g: int) -> None:
        row = part.estimate[g]
        fin = np.isfinite(row)
        if part.members[g]:
            fin[part.members[g]] = False
        fam_max_abs[g] = float(np.abs(row[fin]).max()) if fin.any() else 0.0

    def push_family(g: int) -> None:
        assert heaps is not None
        vg = int(fam_ver[g])
        row = part.estimate[g]
        fin = np.isfinite(row)
        if part.members[g]:
            fin[part.members[g]] = False
        s_idx = np.flatnonzero(fin)
        if len(s_idx):
            for s, v in zip(s_idx.tolist(), row[s_idx].tolist(), strict=True):
                heapq.heappush(heaps[s], (-v, g, vg))

    changed = 0
    for _ in range(N):
        thread_count(part.threads)
        live = part.live()
        if heaps is None:
            estimate = part.estimate[live].T.copy()
            excluded = of[:, None] == live[None, :]
            for j, g in enumerate(live.tolist()):
                blk = get_blocked(g)
                if blk:
                    excluded[list(blk), j] = True
            estimate[excluded] = -np.inf
            finite = estimate[np.isfinite(estimate)]
            error = part.screen_error(
                2 * float(np.abs(part.ll[live]).max()) + max_abs_solo + (float(np.abs(finite).max()) if len(finite) else 0.0)
            )
            top_est[:] = estimate.max(axis=1)
        else:
            max_est = float(fam_max_abs[live].max()) if len(live) else 0.0
            error = part.screen_error(2 * float(np.abs(part.ll[live]).max()) + max_abs_solo + max_est)
            for s in range(N):
                h = heaps[s]
                own_s = int(of[s])
                top_v = -np.inf
                while h:
                    nv, gf, vg = h[0]
                    if not is_live[gf] or vg != fam_ver[gf] or gf == own_s:
                        heapq.heappop(h)
                        continue
                    if s in get_blocked(gf):
                        heapq.heappop(h)
                        deferred_blocked[gf].append(s)
                        continue
                    top_v = -nv
                    break
                top_est[s] = top_v

        low = np.maximum(solo, top_est - error)
        upper = leave + np.maximum(solo, top_est + error)
        lower = leave + low - tol
        candidates = np.flatnonzero((upper >= float(lower.max()) - tol) & (upper > tol))
        if not len(candidates):
            break

        cand_fams: list[list[int]] = [[] for _ in range(len(candidates))]
        if heaps is None:
            rows, cols = np.nonzero(estimate[candidates] + error >= (low[candidates] - tol)[:, None])
            live_list = live.tolist()
            for r_i, c_i in zip(rows.tolist(), cols.tolist(), strict=True):
                cand_fams[r_i].append(live_list[c_i])
        else:
            for ci, c_i in enumerate(candidates.tolist()):
                low_c = float(low[c_i])
                slack = 4.0 * float(np.spacing(max(abs(low_c), abs(float(error)), 1.0)))
                cutoff = low_c - tol - error - slack
                h = heaps[c_i]
                own_c = int(of[c_i])
                kept: list[tuple[float, int, int]] = []
                fams_c = cand_fams[ci]
                seen_g: set[int] = set()
                while h and -h[0][0] >= cutoff:
                    item = heapq.heappop(h)
                    nv, gf, vg = item
                    if not is_live[gf] or vg != fam_ver[gf] or gf == own_c or gf in seen_g:
                        continue
                    if c_i in get_blocked(gf):
                        deferred_blocked[gf].append(c_i)
                        continue
                    seen_g.add(gf)
                    kept.append(item)
                    if -nv + error >= low_c - tol:
                        fams_c.append(gf)
                if len(kept) > len(h):
                    h.extend(kept)
                    heapq.heapify(h)
                else:
                    for item in kept:
                        heapq.heappush(h, item)

        picked = _pick_sparse_move(part, candidates, cand_fams, leave, tol)
        if picked is None:
            break
        c, g = picked
        # scored again on the current partition before it is applied
        if g < 0:
            fresh = part.leave_gain(c) + solo[c]
        else:
            u, v = part.slots[g]
            fresh = (
                part.leave_gain(c)
                + (
                    part.joined(g, c) if part.class_prior is not None
                    else family_loglik_parallel(part.S[g], part.C[c], 1.0, part.law(u), part.law(v), 0, part.M)
                )
                - part.ll[g]
            )
        if not fresh > tol or (g >= 0 and c in part.blocked(g)):
            continue  # a stale score (not expected): every kept gain is current already
        src = int(of[c])
        src_parents = frozenset(int(p) for p in part.slots[src] if p >= 0)
        dst = int(part.move(c, g))
        dst_parents = frozenset(int(p) for p in part.slots[dst] if p >= 0)
        changed += 1
        dirty = [dst] if dst == src else ([src, dst] if part.members[src] else [dst])
        part.sync_estimates(dirty)
        part.sync_leave([m for r in dirty for m in part.members[r]])
        if heaps is None:
            if changed < N:
                cur_live = part.live()
                is_live[cur_live] = True
                heaps = [[] for _ in range(N)]
                for gf in cur_live.tolist():
                    update_fam_max(gf)
                    row = part.estimate[gf]
                    fin = np.isfinite(row)
                    if part.members[gf]:
                        fin[part.members[gf]] = False
                    s_idx = np.flatnonzero(fin)
                    if len(s_idx):
                        for s, v in zip(s_idx.tolist(), row[s_idx].tolist(), strict=True):
                            heaps[s].append((-v, gf, 0))
                for s in range(N):
                    heapq.heapify(heaps[s])
                blocked_valid[:] = False
        else:
            if dst != src and not part.members[src]:
                is_live[src] = False
                fam_ver[src] += 1
                fam_max_abs[src] = 0.0
                blocked_set[src] = _EMPTY_SET
                blocked_valid[src] = False
                deferred_blocked[src].clear()
            for gf in dirty:
                is_live[gf] = True
                fam_ver[gf] += 1
                blocked_valid[gf] = False
                deferred_blocked[gf].clear()
                update_fam_max(gf)
                push_family(gf)
            if src_parents != dst_parents and c in part._children_map():
                for desc_g in part.blocked_for(c):
                    blocked_valid[desc_g] = False
                    if deferred_blocked[desc_g]:
                        if is_live[desc_g]:
                            row_d = part.estimate[desc_g]
                            vd = int(fam_ver[desc_g])
                            for s in deferred_blocked[desc_g]:
                                if int(of[s]) != desc_g:
                                    ev = float(row_d[s])
                                    if math.isfinite(ev):
                                        heapq.heappush(heaps[s], (-ev, desc_g, vd))
                        deferred_blocked[desc_g].clear()
    return changed


def _content_moves(part: _Partition) -> int:
    """First-improvement single-sample moves in content order (the second search): each sample once, by
    decreasing content key, moves to its best valid placement when that gains more than the tolerance. Exact join
    gains near the best are prepared for a batch of the coming samples at a time (and again for a sample whose
    candidate families changed meanwhile)."""
    changed = 0
    order = part.content_order
    part.sync_estimates(part.live())
    part.sync_leave(part.everyone)
    batch = part.parameters.prefetch_batch
    for i, c in enumerate(order):
        if i % batch == 0:
            thread_count(part.threads)
            part.prefetch_near_best(order[i : i + batch])
        gain, target = part.best_placement(int(c))
        if gain > part.parameters.gain_tolerance:
            f = int(part.of[c])
            h = part.move(int(c), target)
            changed += 1
            rows = [h] + ([f] if part.members[f] else [])
            part.sync_leave([m for r in rows for m in part.members[r]])
    return changed


def _sweeps(part: _Partition, moves, penalty: float, max_sweeps: int, keep_versions=()):
    """Sweeps of slot assignment, ``moves``, kept-slot splits and one merge; (sweeps, converged)."""
    sweeps, changed = 0, 1
    while changed and sweeps < max_sweeps:
        thread_count(part.threads)
        changed = _assign_parents(part, penalty, keep_versions) + moves(part) + _split_moves(part, penalty)
        changed += _merge_one(part)
        sweeps += 1
    return sweeps, not changed


def _split_moves(part: _Partition, penalty: float) -> int:
    """Leave a family with at least two members for a new singleton keeping one sequenced slot sample.

    Repeatedly select the largest gain strictly above log N, at most N moves per sweep. Gains within the
    tolerance tie by the member's evidence rank, then the kept sample's rank. Rescore the selected leave on the
    current partition before applying it; the singleton likelihood is partition-independent and kept for the fit.
    The kept edge already existed, so this move introduces no ancestry or cycle. The other slot stays latent
    until ordinary slot assignment in a later sweep.
    """
    changed = 0
    for _ in range(part.N):
        thread_count(part.threads)
        families = [int(f) for f in part.live() if len(part.members[f]) >= 2 and (part.slots[f] >= 0).any()]
        part.sync_leave([c for f in families for c in part.members[f]])
        offers = []
        for f in families:
            for c in part.members[f]:
                for u in part.slots[f]:
                    if u < 0:
                        continue
                    gain = float(part.leave[c] + part.singleton_slot_loglik(c, u))
                    if gain > penalty:
                        offers.append((gain, int(c), int(u)))
        if not offers:
            break
        j = _top(
            np.asarray([offer[0] for offer in offers]),
            [(part.evidence_rank[c], part.evidence_rank[u]) for _, c, u in offers],
            part.parameters.gain_tolerance,
        )
        _, c, u = offers[j]
        f = int(part.of[c])
        a, b = part.slots[f]
        fresh = (
            (
                part.left(f, c) if part.class_prior is not None
                else family_loglik_parallel(part.S[f], part.C[c], -1.0, part.law(a), part.law(b), 0, part.M)
            )
            - part.ll[f]
            + part.singleton_slot_loglik(c, u)
        )
        if not fresh > penalty:
            continue
        h = part.move(c, -1)
        part.slots[h] = (u, -1)
        part.ll[h] = part.singleton_slot_loglik(c, u)
        part.touch(h)
        changed += 1
    return changed


def _merge_one(part: _Partition) -> int:
    """The best merge of two families whose sequenced parents are compatible (at most two, none a member); two latent
    families merge only when the full-sib gain beats their half-sib link. A pair's gains are kept for the two
    families' versions."""
    live = part.live()
    named_of = {int(f): {int(p) for p in part.slots[f] if p >= 0} for f in live}
    member_set = {int(f): set(part.members[f]) for f in live}
    anc_of = {
        int(f): set().union(*(part.ancestors(p) for p in named_of[int(f)])) if named_of[int(f)] else set()
        for f in live
    }
    row_list: list[tuple[int, int]] = []
    parent_list: list[list[int]] = []
    for a in range(len(live)):
        f = int(live[a])
        for b in range(a + 1, len(live)):
            g = int(live[b])
            union = named_of[f] | named_of[g]
            if (
                len(union) > 2
                or any(p in member_set[f] or p in member_set[g] for p in union)
                or (member_set[g] & anc_of[f])
                or (member_set[f] & anc_of[g])
            ):
                continue
            named = sorted(
                {int(p) for p in (*part.slots[f], *part.slots[g]) if p >= 0}, key=lambda p: -part.evidence_rank[p]
            )
            row_list.append((f, g))
            parent_list.append((named + [-1, -1])[:2])
    if not row_list:
        return 0
    rows, parents = np.asarray(row_list, dtype=np.int64), np.asarray(parent_list, dtype=np.int64)
    out = np.empty((len(rows), 2))
    keys = [(int(f), int(part.version[f]), int(g), int(part.version[g])) for f, g in rows]
    missing_list: list[int] = []
    for t, key in enumerate(keys):
        value = part._merge_pairs.get(key)
        if value is None:
            missing_list.append(t)
        else:
            out[t] = value
    if missing_list:
        thread_count(part.threads)
        missing = np.asarray(missing_list, dtype=np.int64)
        fresh = np.empty((len(missing), 2))
        if part.class_prior is not None:
            first, second = rows[missing, 0], rows[missing, 1]
            fresh[:, 0] = (
                part.class_values(FAMILY_FAMILY, first, second, slots=parents[missing]) - part.ll[first] - part.ll[second]
            )
            fresh[:, 1] = np.nan
            linked = np.flatnonzero((parents[missing] < 0).all(axis=1) & (fresh[:, 0] > part.parameters.gain_tolerance))
            if len(linked):
                fresh[linked, 1] = part.class_half_sib_gains(first[linked], second[linked])
        else:
            merge_gains(
                part.S,
                part.ll,
                np.ascontiguousarray(rows[missing]),
                np.ascontiguousarray(parents[missing]),
                part.logpi,
                part.logpost,
                part.parameters.gain_tolerance,
                fresh,
            )
        out[missing] = fresh
        for t, value in zip(missing.tolist(), fresh, strict=False):
            part._merge_pairs[keys[t]] = value.copy()
    full = np.where(np.isnan(out[:, 1]) | (out[:, 0] > out[:, 1]), out[:, 0], -np.inf)
    offers = [(float(full[t]), t) for t in np.flatnonzero(full > part.parameters.gain_tolerance)]
    if offers:
        _, t = _ranked(
            offers, tolerance=part.parameters.gain_tolerance, key=lambda offer: part.pair_key(*rows[offer[1]])
        )[0]
        f, g = int(rows[t, 0]), int(rows[t, 1])
        part.merge(f, g, parents[t])
        return 1
    return 0


def fit(
    C: np.ndarray,
    logpi: np.ndarray,
    logpost: np.ndarray,
    ranges: tuple[tuple[int, int], ...],
    weights: tuple[float, ...] | None = None,
    *,
    max_sweeps: int,
    parameters: FamilyParameters = _DEFAULT_FAMILY,
    threads: ThreadSource = 1,
    class_prior: np.ndarray | None = None,
    composition=None,
) -> FamilyFit:
    """Families over the samples of C [N, M, 9] (child terms), logpi [M, 3], logpost [N, M, 3]; ``ranges``: each
    support unit's site range (lo, hi), ``weights`` its working Morgans (None: equal weights). Two bounded production searches; screens
    use exact fallback gains. ``class_prior`` (rl21, two source populations): the ancestry classes' log laws
    over the parental configurations [K, M, G]; C is then [N, M, G x G] (child terms over configuration pairs) and
    logpost [N, M, G] (configuration posteriors), a latent slot is the marginal over the classes and every gain
    is exact; ``composition`` is the terms' ancestry_composition (rows: the genome, then ``ranges``)."""
    if C.shape[0] == 0:
        return FamilyFit(
            members=(),
            parents=np.empty((0, 2), dtype=np.int64),
            member_support=np.empty(0, dtype=np.float64),
            parent_support=np.empty((0, 2), dtype=np.float64),
            half_sib=np.empty((0, 2), dtype=np.int64),
            half_sib_gain=np.empty(0, dtype=np.float64),
            loglik=0.0,
            sweeps=0,
            converged=True,
            search="best_improvement",
            search_margin=0.0,
            slot_class=np.empty((0, 2), dtype=np.int64) if class_prior is not None else None,
            slot_class_probability=np.empty(0, dtype=np.float64) if class_prior is not None else None,
        )
    # Partition sums borrow singleton rows before detaching on mutation. A readonly
    # task input needs an owned buffer so Numba's mutable sum list remains valid.
    C = C if C.flags.writeable else C.copy()
    logpi = logpi if logpi.flags.writeable else logpi.copy()
    logpost = logpost if logpost.flags.writeable else logpost.copy()
    if class_prior is not None:
        class_prior = np.ascontiguousarray(class_prior, dtype=np.float64)
    part = _Partition(C, logpi, logpost, parameters, threads, class_prior, composition, ranges)
    penalty = float(np.log(part.N))
    _agglomerate(part)
    # Two order-free searches from the agglomeration, and the higher objective is kept (the first on a
    # tie): the objective has many local optima, and neither search reaches the better one on every design.
    start = part.snapshot(keep=True)
    start_versions = [(f, int(start[4]["version"][f])) for f in start[4]["S"]]
    sweeps, converged = _sweeps(part, _moves, penalty, max_sweeps, start_versions)
    first, first_total = (part.snapshot(), sweeps, converged), part.total()
    part.restore(start)
    del start
    sweeps, converged = _sweeps(part, _content_moves, penalty, max_sweeps)
    second_total = part.total()
    if second_total > first_total + part.parameters.gain_tolerance:
        search, margin = "content_order", second_total - first_total
    else:
        state, sweeps, converged = first
        part.restore(state)
        search, margin = "best_improvement", first_total - second_total
    member_support, parent_hits = _support(part, ranges, weights)
    live = part.live()
    parents = part.slots[live].copy()
    parent_support = np.where(parents >= 0, parent_hits[live], np.nan)
    latent = np.asarray([j for j, f in enumerate(live) if (part.slots[f] < 0).all()], dtype=np.int64)
    a, b = np.triu_indices(len(latent), k=1)
    pairs = np.stack([latent[a], latent[b]], axis=1).astype(np.int64).reshape(-1, 2)
    gains = np.empty(len(pairs))
    if len(pairs) and class_prior is not None:
        thread_count(part.threads)
        gains[:] = part.class_half_sib_gains(live[pairs][:, 0], live[pairs][:, 1])
    elif len(pairs):
        thread_count(part.threads)
        half_sib_gains(part.S, part.ll, np.ascontiguousarray(live[pairs]), part.logpi, gains)
    linked = gains > penalty
    slot_class = slot_probability = None
    if class_prior is not None:
        slot_class, slot_probability = part.slot_classes(live)
    return FamilyFit(
        members=tuple(np.asarray(sorted(part.members[f]), dtype=np.int64) for f in live),
        parents=parents,
        member_support=member_support,
        parent_support=parent_support,
        half_sib=pairs[linked].reshape(-1, 2),
        half_sib_gain=np.asarray(gains[linked], dtype=np.float64),
        loglik=part.total(),
        sweeps=sweeps,
        converged=converged,
        search=search,
        search_margin=float(margin),
        slot_class=slot_class,
        slot_class_probability=slot_probability,
    )


__all__ = ["FamilyFit", "fit"]
