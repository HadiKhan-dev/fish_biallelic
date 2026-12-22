"""Fit full-sib families with both production searches.

Method: docs/methods/relatedness.md.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from numba.typed import List

from ...core.concurrency import ThreadSource, thread_count
from ...core.kernels import kernel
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
from .keys import _ranked, _top, _top_keyed
from . import parameters as _rel_params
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


def _half_screen_chunked(
    part: _Partition,
    uniq: np.ndarray,
    lf: np.ndarray,
    lg: np.ndarray,
    w2: np.ndarray,
    logpi: np.ndarray,
    pi: np.ndarray,
    budget: int,
) -> np.ndarray:
    """Bounded-RAM site-chunked ``half_screen`` over compacted unique families ``uniq``."""
    n_u = len(uniq)
    M = part.M
    step = max(1, min(M, budget // max(1, n_u * 64)))
    m_buf = np.empty((n_u, step), dtype=np.float64)
    a_buf = np.empty((n_u, step, 9), dtype=np.float32)
    y_buf = np.empty((n_u, step), dtype=np.float64)
    Y_buf = np.empty((n_u, step, 3), dtype=np.float32)
    everyone_u = np.arange(n_u, dtype=np.int64)
    uniq_list = uniq.tolist()
    ll_u = part.ll[uniq]
    estimate = np.zeros(len(lf), dtype=np.float64)
    tmp = np.empty(len(lf), dtype=np.float64) if M > step else None
    for lo in range(0, M, step):
        hi = min(M, lo + step)
        w = hi - lo
        if w == step:
            m_w, a_w, y_w, Y_w = m_buf, a_buf, y_buf, Y_buf
        else:
            m_w = m_buf.ravel()[: n_u * w].reshape(n_u, w)
            a_w = a_buf.ravel()[: n_u * w * 9].reshape(n_u, w, 9)
            y_w = y_buf.ravel()[: n_u * w].reshape(n_u, w)
            Y_w = Y_buf.ravel()[: n_u * w * 3].reshape(n_u, w, 3)
        s_chunk = List([np.ascontiguousarray(part.S[f][lo:hi]) for f in uniq_list])
        screen_shapes(s_chunk, everyone_u, w2[lo:hi], logpi[lo:hi], m_w, a_w, y_w, Y_w)
        hb_w = y_w.sum(axis=1)
        if lo == 0:
            hb_w -= ll_u
            half_screen(s_chunk, logpi[lo:hi], pi[lo:hi], y_w, Y_w, hb_w, lf, lg, estimate)
        else:
            assert tmp is not None
            half_screen(s_chunk, logpi[lo:hi], pi[lo:hi], y_w, Y_w, hb_w, lf, lg, tmp)
            estimate += tmp
    return estimate


def _agglomeration_entries(part: _Partition, first, second, gain, screen):
    """gain[first[t], second[t]] = the latent full-sib merge gain of the pair when positive and above its half-sib link
    gain, else -inf (pair_gains' comparison). The link is evaluated exactly only where its screen estimate is within the
    error bound of the full-sib gain (elsewhere the comparison is decided either way)."""
    first, second = np.asarray(first, dtype=np.int64), np.asarray(second, dtype=np.int64)
    if not len(first):
        return
    full = np.empty(len(first))
    full_sib_gains(part.S, part.ll, first, second, part.logpi, full)
    entry = np.full(len(first), -np.inf)
    positive = np.flatnonzero(full > part.parameters.gain_tolerance)
    if len(positive):
        unsure = positive
        if screen is not None:
            if screen.get("chunked", False):
                fp, sp = first[positive], second[positive]
                uniq, inv = np.unique(np.concatenate((fp, sp)), return_inverse=True)
                if len(positive) > 4 * len(uniq) and part.M > 0:
                    lf = np.require(inv[: len(positive)], dtype=np.int64, requirements=("C", "W"))
                    lg = np.require(inv[len(positive) :], dtype=np.int64, requirements=("C", "W"))
                    estimate = _half_screen_chunked(
                        part, uniq, lf, lg, screen["W2"], screen["logpi"], screen["pi"], screen["budget"]
                    )
                    value = full[positive]
                    error = part.merge_error(fp, sp, estimate)
                    above, below = value > estimate + error, value < estimate - error
                    entry[positive[above]] = value[above]
                    unsure = positive[~(above | below)]
            else:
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


class _KeyTag:
    """Mutable order-preserving integer tag updated in place when ``_KeyOrder`` rebalances."""

    __slots__ = ("order",)

    def __init__(self, order: int):
        self.order = order


class _KeyNode:
    """Weight-balanced (scapegoat, alpha = 2/3) BST node for ``_KeyOrder``."""

    __slots__ = ("key", "tag", "left", "right", "size")

    def __init__(self, key, tag: _KeyTag):
        self.key = key
        self.tag = tag
        self.left: _KeyNode | None = None
        self.right: _KeyNode | None = None
        self.size = 1


def _key_rebuild(root: _KeyNode, lo: int, hi: int) -> _KeyNode:
    """Rebuild subtree ``root`` as a perfectly balanced BST with strictly increasing tags in ``[lo, hi)``."""
    nodes: list[_KeyNode] = []
    stack: list[_KeyNode] = []
    cur: _KeyNode | None = root
    while cur is not None or stack:
        while cur is not None:
            stack.append(cur)
            cur = cur.left
        cur = stack.pop()
        nodes.append(cur)
        cur = cur.right

    def _build(a: int, b: int, rlo: int, rhi: int) -> _KeyNode | None:
        if a >= b:
            return None
        m = (a + b) >> 1
        mid = (rlo + rhi) >> 1
        node = nodes[m]
        node.tag.order = mid
        node.left = _build(a, m, rlo, mid)
        node.right = _build(m + 1, b, mid + 1, rhi)
        node.size = b - a
        return node

    rebuilt = _build(0, len(nodes), lo, hi)
    assert rebuilt is not None
    return rebuilt


class _KeyOrder:
    """Dynamic order-preserving integer labeling of distinct comparable keys.

    Each distinct key is inserted once in O(log M) key comparisons; relabeling during scapegoat rebuilds is
    O(M log M) amortized and preserves strict ordering across every previously issued ``_KeyTag``.
    """

    __slots__ = ("_root", "_bits")

    def __init__(self, bits: int = 62):
        self._root: _KeyNode | None = None
        self._bits = bits

    def tag(self, key) -> _KeyTag:
        root = self._root
        if root is None:
            t = _KeyTag(1 << (self._bits - 1))
            self._root = _KeyNode(key, t)
            return t
        path: list[tuple[_KeyNode, bool, int, int]] = []
        cur: _KeyNode | None = root
        lo = 0
        hi = 1 << self._bits
        while cur is not None:
            ck = cur.key
            if key < ck:
                path.append((cur, True, lo, hi))
                hi = cur.tag.order
                cur = cur.left
            elif key > ck:
                path.append((cur, False, lo, hi))
                lo = cur.tag.order + 1
                cur = cur.right
            else:
                return cur.tag
        new_tag = _KeyTag((lo + hi) >> 1 if lo < hi else lo)
        new_node = _KeyNode(key, new_tag)
        parent, went_left, _, _ = path[-1]
        if went_left:
            parent.left = new_node
        else:
            parent.right = new_node
        rebuild_idx: int | None = len(path) - 1 if lo >= hi else None
        for i, entry in enumerate(path):
            node = entry[0]
            node.size += 1
            if rebuild_idx is None or i < rebuild_idx:
                lsz = node.left.size if node.left is not None else 0
                rsz = node.right.size if node.right is not None else 0
                if 3 * (lsz if lsz >= rsz else rsz) > 2 * node.size:
                    rebuild_idx = i
        if rebuild_idx is not None:
            while rebuild_idx >= 0:
                rnode, _, rlo, rhi = path[rebuild_idx]
                if rhi - rlo >= 4 * rnode.size:
                    break
                rebuild_idx -= 1
            if rebuild_idx < 0:
                min_bits = self._root.size.bit_length() * 2 + 4
                while self._bits < min_bits:
                    self._bits += 16
                self._root = _key_rebuild(self._root, 0, 1 << self._bits)
            else:
                rnode, _, rlo, rhi = path[rebuild_idx]
                rebuilt = _key_rebuild(rnode, rlo, rhi)
                if rebuild_idx == 0:
                    self._root = rebuilt
                else:
                    pnode, pleft, _, _ = path[rebuild_idx - 1]
                    if pleft:
                        pnode.left = rebuilt
                    else:
                        pnode.right = rebuilt
        return new_tag


def _rank_gt(a: tuple[_KeyTag, _KeyTag, int, int], b: tuple[_KeyTag, _KeyTag, int, int]) -> bool:
    a0 = a[0].order
    b0 = b[0].order
    if a0 != b0:
        return a0 > b0
    a1 = a[1].order
    b1 = b[1].order
    if a1 != b1:
        return a1 > b1
    if a[2] != b[2]:
        return a[2] > b[2]
    return a[3] > b[3]


class _BandNode:
    """AVL node keyed by ``(gain, f, g, vf, vg)`` caching the subtree's best ``(tag_hi, tag_lo, -f, -g)`` rank."""

    __slots__ = ("v", "f", "g", "vf", "vg", "key", "rank", "best", "left", "right", "height")

    def __init__(self, v: float, f: int, g: int, vf: int, vg: int, rank: tuple[_KeyTag, _KeyTag, int, int]):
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
    if left is not None and _rank_gt(left.best.rank, best.rank):
        best = left.best
    if right is not None and _rank_gt(right.best.rank, best.rank):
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
            if best is None or _rank_gt(cur.rank, best.rank):
                best = cur
            right = cur.right
            if right is not None and _rank_gt(right.best.rank, best.rank):
                best = right.best
            cur = cur.left
        else:
            cur = cur.right
    return best


@kernel(overloads="i64*2, i64[2], i64[1]", cache=True, inline="always", nogil=True)
def _better_pair(i, j, pairs, ranks):
    """Larger sorted family-key pair, then the first row-major pair for equal keys."""
    a, b = ranks[pairs[i, 0]], ranks[pairs[i, 1]]
    c, d = ranks[pairs[j, 0]], ranks[pairs[j, 1]]
    if max(a, b) != max(c, d):
        return i if max(a, b) > max(c, d) else j
    if min(a, b) != min(c, d):
        return i if min(a, b) > min(c, d) else j
    return min(i, j)


@kernel(overloads="i64[2], i64[1], i64[2], i64[1], i64[1], i64[1], b", cache=True, nogil=True)
def _change_offers(tree, state, pairs, ranks, bits, changed, insert):
    """Insert or remove incident pairs in the compressed radix tree, in dependency order.

    A negative child is the complemented index of a pair. Each fork stores the two
    children, highest-gain leaf, best-ranked leaf and first differing key bit.
    State holds the root, next unused fork, free list and current leaf count.
    """
    path = np.empty(128, np.int64)
    for i in changed:
        if not state[3]:
            state[0] = ~i
            state[3] = 1
            continue
        node = state[0]
        depth = 0
        while node >= 0:
            path[depth] = node
            depth += 1
            split = tree[node, 4]
            side = (bits[i] >> (split - 64)) & 1 if split >= 64 else (i >> split) & 1
            node = tree[node, side]
        if insert:
            # Descend to one leaf first, then splice just above the differing bit.
            other = ~node
            diff = bits[other] ^ bits[i]
            split = 63
            if not diff:
                diff = other ^ i
                split = -1
            while diff:
                diff >>= 1
                split += 1
            while depth and tree[path[depth - 1], 4] < split:
                node = path[depth - 1]
                depth -= 1
            fork = state[2]
            if fork < 0:
                fork = state[1]
                state[1] += 1
            else:
                state[2] = tree[fork, 0]
            side = (bits[i] >> (split - 64)) & 1 if split >= 64 else (i >> split) & 1
            tree[fork, side] = ~i
            tree[fork, 1 - side] = node
            tree[fork, 4] = split
            path[depth] = fork
            depth += 1
            state[3] += 1
            node = ~i
        else:
            state[3] -= 1
            if not depth:
                continue
            depth -= 1
            fork = path[depth]
            node = tree[fork, 1] if tree[fork, 0] == ~i else tree[fork, 0]
            tree[fork, 0] = state[2]
            state[2] = fork
        for level in range(depth - 1, -1, -1):
            fork = path[level]
            split = tree[fork, 4]
            side = (bits[i] >> (split - 64)) & 1 if split >= 64 else (i >> split) & 1
            tree[fork, side] = node
            left, right = tree[fork, 0], tree[fork, 1]
            tree[fork, 2] = ~right if right < 0 else tree[right, 2]
            a = ~left if left < 0 else tree[left, 3]
            b = ~right if right < 0 else tree[right, 3]
            tree[fork, 3] = _better_pair(a, b, pairs, ranks)
            node = fork
        state[0] = node


@kernel(overloads="i64[2], i64[1], i64[2], i64[1], f64[1], f64", cache=True, nogil=True)
def _winning_offer(tree, state, pairs, ranks, values, tolerance):
    """Best evidence rank over the inclusive gain suffix, even when its cutoff oscillates."""
    node = state[0]
    if node < 0:
        return ~node
    best = tree[node, 2]
    bound = values[best] - tolerance
    while node >= 0:
        left, right = tree[node, 0], tree[node, 1]
        if values[~left if left < 0 else tree[left, 2]] >= bound:
            other = ~right if right < 0 else tree[right, 3]
            best = _better_pair(best, other, pairs, ranks)
            node = left
        else:
            node = right
    return _better_pair(best, ~node, pairs, ranks)


def _agglomerate_loop(part: _Partition, gain: _PairGains, update_merged) -> None:
    """Exact greedy full-sib merges with O(N²) offer work and storage.

    A positive binary64 gain sorts by its bit pattern. Its low word is the
    unique int64 pair index. Every fork consumes a distinct one of 128 bits.
    Only edges touching either merged family change, at most 2N per merge.
    """
    n = part.N
    tol = part.parameters.gain_tolerance
    positive = np.flatnonzero(gain.values > tol)
    if not len(positive):
        return
    live = list(map(int, part.live()))
    if len(live) < n:
        alive = np.zeros(n, bool)
        alive[live] = True
    pairs = pair_indices(n, 0, len(gain.values))
    if len(live) < n:
        positive = positive[alive[pairs[positive]].all(axis=1)]
    keys = {i: part.key(i) for i in live}
    order = sorted(set(keys.values()))
    index = {key: i for i, key in enumerate(order)}
    ranks = np.zeros(n, dtype=np.int64)
    for i in live:
        ranks[i] = index[keys[i]]
    tree = np.empty((len(gain.values), 5), dtype=np.int64)
    state = np.array([-1, 0, -1, 0], dtype=np.int64)
    bits = gain.values.view(np.int64)
    _change_offers(tree, state, pairs, ranks, bits, positive, True)
    del positive
    while state[3]:
        winner = _winning_offer(tree, state, pairs, ranks, gain.values, tol)
        f, g = map(int, pairs[winner])
        others = np.asarray([h for h in live if h != f and h != g], dtype=np.int64)
        low, high = np.minimum(others, f), np.maximum(others, f)
        f_edges = gain.offset[low] + high - low - 1
        small, large = np.minimum(others, g), np.maximum(others, g)
        g_edges = gain.offset[small] + large - small - 1
        incident = np.concatenate((f_edges, g_edges, [winner]))
        removed = incident[gain.values[incident] > tol]
        _change_offers(tree, state, pairs, ranks, bits, removed, False)
        thread_count(part.threads)
        part.merge(f, g, np.array([-1, -1]))
        gain.values[incident] = -np.inf
        if not len(others):
            break
        live.remove(g)
        del keys[g]
        keys[f] = part.key(f)
        # Only f moved. Preserve the relative order of all remaining ranks,
        # including repeated keys. The other live member lists are disjoint.
        key = keys[f]
        below = max((int(ranks[h]) for h in others if keys[h] < key), default=-1)
        equal = next((h for h in others if keys[h] == key), None)
        if equal is None:
            ranks[ranks > below] += 1
            ranks[f] = below + 1
        else:
            ranks[f] = ranks[equal]
        update_merged(f, others, low, high)
        added = f_edges[gain.values[f_edges] > tol]
        _change_offers(tree, state, pairs, ranks, bits, added, True)


@kernel(overloads="f64[1], f64, f64[1], i64[1], i64[1], i64[1]", cache=True, nogil=True)
def _screen_heap_build(ub_arr, min_ub, h_ub, h_idx, h_ver, h_state):
    """Build a binary max-heap over all pairs with ``ub_arr[idx] > min_ub`` in O(len(ub_arr))."""
    size = np.int64(0)
    for idx in range(ub_arr.shape[0]):
        u = ub_arr[idx]
        if u > min_ub:
            h_ub[size] = u
            h_idx[size] = idx
            h_ver[size] = 0
            size += 1
    h_state[0] = size
    for start in range((size >> 1) - 1, -1, -1):
        i = start
        u = h_ub[i]
        e = h_idx[i]
        v = h_ver[i]
        while True:
            left = (i << 1) + 1
            if left >= size:
                break
            best = left
            right = left + 1
            if right < size and h_ub[right] > h_ub[left]:
                best = right
            if h_ub[best] <= u:
                break
            h_ub[i] = h_ub[best]
            h_idx[i] = h_idx[best]
            h_ver[i] = h_ver[best]
            i = best
        h_ub[i] = u
        h_idx[i] = e
        h_ver[i] = v


@kernel(overloads="i64[1], f64[1], i64[1], f64, f64[1], i64[1], i64[1], i64[1]", cache=True, nogil=True)
def _screen_heap_push(edge_idx, ub_arr, pair_ver, min_ub, h_ub, h_idx, h_ver, h_state):
    """Increment ``pair_ver`` for every updated edge and push those with ``ub > min_ub``."""
    size = h_state[0]
    for j in range(edge_idx.shape[0]):
        e = edge_idx[j]
        v = pair_ver[e] + 1
        pair_ver[e] = v
        u = ub_arr[j]
        if u > min_ub:
            i = size
            size += 1
            while i > 0:
                parent = (i - 1) >> 1
                if h_ub[parent] >= u:
                    break
                h_ub[i] = h_ub[parent]
                h_idx[i] = h_idx[parent]
                h_ver[i] = h_ver[parent]
                i = parent
            h_ub[i] = u
            h_idx[i] = e
            h_ver[i] = v
    h_state[0] = size


@kernel(
    overloads="f64[1], i64[1], i64[1], i64[1], i64[2], b[1], i64[1], f64, i64, i64[1]",
    cache=True, nogil=True,
)
def _screen_heap_pop(h_ub, h_idx, h_ver, h_state, pairs, alive, pair_ver, cutoff, max_pop, out_idx):
    """Pop up to ``max_pop`` live, current edges with ``ub >= cutoff``, discarding stale entries lazily."""
    size = h_state[0]
    count = np.int64(0)
    while size > 0 and count < max_pop:
        u = h_ub[0]
        e = h_idx[0]
        v = h_ver[0]
        is_live = alive[pairs[e, 0]] and alive[pairs[e, 1]] and (pair_ver[e] == v)
        if is_live and u < cutoff:
            break
        size -= 1
        if size > 0:
            lu = h_ub[size]
            le = h_idx[size]
            lv = h_ver[size]
            i = np.int64(0)
            while True:
                left = (i << 1) + 1
                if left >= size:
                    break
                best = left
                right = left + 1
                if right < size and h_ub[right] > h_ub[left]:
                    best = right
                if h_ub[best] <= lu:
                    break
                h_ub[i] = h_ub[best]
                h_idx[i] = h_idx[best]
                h_ver[i] = h_ver[best]
                i = best
            h_ub[i] = lu
            h_idx[i] = le
            h_ver[i] = lv
        if is_live:
            out_idx[count] = e
            count += 1
    h_state[0] = size
    return count


def _agglomerate(part: _Partition):
    """Latent full-sib families from one-member families: repeatedly merge the pair with the largest full-sib gain,
    when positive and larger than its half-sib link gain.

    Uses lazy branch-and-bound over the float32 linear-domain screen upper bounds (``estimate + merge_error``):
    exact full-sib and half-sib likelihoods (``_agglomeration_entries``) are evaluated only for pairs whose screen
    upper bound can reach within ``gain_tolerance`` of the best exact candidate found so far, avoiding O(N^2) exact
    evaluations inside large sibships while preserving exact merge order, tie-breaking, and non-merging proofs.
    """
    if part.class_prior is not None:
        return _agglomerate_classes(part)
    N, M = part.N, part.M
    part.singletons()
    gain = _PairGains(N)
    n_pairs = len(gain.values)
    if n_pairs == 0:
        part._agglom_latent = {int(f): int(part.version[f]) for f in part.live()}
        return
    W = np.ascontiguousarray((part.logpi[:, :, None] + part.logpi[:, None, :]).reshape(M, 9))
    W2 = W / 2
    budget = max(1, int(_rel_params.ANCESTRY_CHUNK_BYTES))
    chunked = N > 0 and M > 0 and N * M * 64 > budget
    if chunked:
        # AUDIT-05:153: bound 1-source screen buffers A, Y, m, y (64 N M) to ANCESTRY_CHUNK_BYTES by summing the
        # additive site-chunk full-sib screen, then releasing the scratch before the pair-batch & merge loops.
        logpi_c = np.ascontiguousarray(part.logpi)
        step = max(1, min(M, budget // max(1, N * 64)))
        m_buf = np.empty((N, step), dtype=np.float64)
        a_buf = np.empty((N, step, 9), dtype=np.float32)
        y_buf = np.empty((N, step), dtype=np.float64)
        Y_buf = np.empty((N, step, 3), dtype=np.float32)
        chunk_gain = np.empty_like(gain.values) if M > step else None
        ll_n = part.ll[:N]
        for s_lo in range(0, M, step):
            thread_count(part.threads)
            s_hi = min(M, s_lo + step)
            w = s_hi - s_lo
            if w == step:
                m_w, a_w, y_w, Y_w = m_buf, a_buf, y_buf, Y_buf
            else:
                m_w = m_buf.ravel()[: N * w].reshape(N, w)
                a_w = a_buf.ravel()[: N * w * 9].reshape(N, w, 9)
                y_w = y_buf.ravel()[: N * w].reshape(N, w)
                Y_w = Y_buf.ravel()[: N * w * 3].reshape(N, w, 3)
            s_chunk = List([np.ascontiguousarray(part.S[f][s_lo:s_hi]) for f in range(N)])
            screen_shapes(s_chunk, part.everyone, W2[s_lo:s_hi], logpi_c[s_lo:s_hi], m_w, a_w, y_w, Y_w)
            fb_w = m_w.sum(axis=1)
            if s_lo == 0:
                fb_w -= ll_n
                screen_all(s_chunk, W[s_lo:s_hi], m_w, a_w, fb_w, N, part.parameters.screen_tile, gain.values)
            else:
                assert chunk_gain is not None
                screen_all(s_chunk, W[s_lo:s_hi], m_w, a_w, fb_w, N, part.parameters.screen_tile, chunk_gain)
                gain.values += chunk_gain
        del m_buf, a_buf, y_buf, Y_buf, m_w, a_w, y_w, Y_w, s_chunk, chunk_gain
        screen = dict(chunked=True, W2=W2, logpi=logpi_c, pi=np.ascontiguousarray(np.exp(logpi_c)), budget=budget)
        m = A = y = Y = full_base = None
    else:
        m, A = np.empty((N, M)), np.empty((N, M, 9), dtype=np.float32)
        y, Y = np.empty((N, M)), np.empty((N, M, 3), dtype=np.float32)
        screen_shapes(part.S, part.everyone, W2, part.logpi, m, A, y, Y)
        full_base = m.sum(axis=1) - part.ll[:N]
        screen = dict(pi=np.exp(part.logpi), y=y, Y=Y, half_base=y.sum(axis=1) - part.ll[:N])
        thread_count(part.threads)
        screen_all(part.S, W, m, A, full_base, N, part.parameters.screen_tile, gain.values)

    # Convert screen estimates in-place to rigorous upper bounds (est + merge_error) and build the lazy max-heap.
    for lo in range(0, n_pairs, part.parameters.pair_batch):
        hi = min(n_pairs, lo + part.parameters.pair_batch)
        p_chunk = pair_indices(N, lo, hi)
        est = gain.values[lo:hi]
        gain.values[lo:hi] = est + part.merge_error(p_chunk[:, 0], p_chunk[:, 1], est)
    n_pos = int(np.count_nonzero(gain.values > 0.0))
    if n_pos == 0:
        part._agglom_latent = {int(f): int(part.version[f]) for f in part.live()}
        return
    h_cap = max(64, n_pos + 2 * N)
    h_ub = np.empty(h_cap, dtype=np.float64)
    h_idx = np.empty(h_cap, dtype=np.int64)
    h_ver = np.empty(h_cap, dtype=np.int64)
    h_state = np.zeros(1, dtype=np.int64)
    _screen_heap_build(gain.values, 0.0, h_ub, h_idx, h_ver, h_state)
    gain.values[:] = -np.inf

    tol = part.parameters.gain_tolerance
    live = list(map(int, part.live()))
    alive = np.zeros(N, dtype=np.bool_)
    alive[live] = True
    pairs = pair_indices(N, 0, n_pairs)
    pair_ver = np.zeros(n_pairs, dtype=np.int64)
    keys = {i: part.key(i) for i in live}
    order = sorted(set(keys.values()))
    index = {key: i for i, key in enumerate(order)}
    ranks = np.zeros(N, dtype=np.int64)
    for i in live:
        ranks[i] = index[keys[i]]
    tree = np.empty((n_pairs, 5), dtype=np.int64)
    state = np.array([-1, 0, -1, 0], dtype=np.int64)
    bits = gain.values.view(np.int64)
    pop_buf = np.empty(4096, dtype=np.int64)

    while True:
        fail_batch = 1
        while h_state[0] > 0:
            if state[3] > 0:
                root = state[0]
                top_idx = ~root if root < 0 else tree[root, 2]
                cutoff = float(gain.values[top_idx]) - tol
                max_pop = 256
            else:
                cutoff = 0.0
                max_pop = fail_batch
            cnt = int(
                _screen_heap_pop(h_ub, h_idx, h_ver, h_state, pairs, alive, pair_ver, cutoff, max_pop, pop_buf)
            )
            if cnt == 0:
                break
            batch = np.ascontiguousarray(pop_buf[:cnt], dtype=np.int64)
            thread_count(part.threads)
            _agglomeration_entries(part, pairs[batch, 0], pairs[batch, 1], gain, screen)
            added = batch[gain.values[batch] > tol]
            if len(added):
                _change_offers(tree, state, pairs, ranks, bits, added, True)
                fail_batch = 1
            elif state[3] == 0:
                fail_batch = min(4096, fail_batch * 4)
        if not state[3]:
            break
        winner = _winning_offer(tree, state, pairs, ranks, gain.values, tol)
        f, g = map(int, pairs[winner])
        others = np.asarray([h for h in live if h != f and h != g], dtype=np.int64)
        low, high = np.minimum(others, f), np.maximum(others, f)
        f_edges = gain.offset[low] + high - low - 1
        small, large = np.minimum(others, g), np.maximum(others, g)
        g_edges = gain.offset[small] + large - small - 1
        incident = np.concatenate((f_edges, g_edges, [winner]))
        removed = incident[gain.values[incident] > tol]
        if len(removed):
            _change_offers(tree, state, pairs, ranks, bits, removed, False)
        thread_count(part.threads)
        part.merge(f, g, np.array([-1, -1]))
        gain.values[incident] = -np.inf
        alive[g] = False
        if not len(others):
            break
        live.remove(g)
        del keys[g]
        keys[f] = part.key(f)
        key = keys[f]
        below = max((int(ranks[h]) for h in others if keys[h] < key), default=-1)
        equal = next((h for h in others if keys[h] == key), None)
        if equal is None:
            ranks[ranks > below] += 1
            ranks[f] = below + 1
        else:
            ranks[f] = ranks[equal]
        if chunked:
            pair_ver[f_edges] += 1
            _agglomeration_entries(part, low, high, gain, None)
            added = f_edges[gain.values[f_edges] > tol]
            if len(added):
                _change_offers(tree, state, pairs, ranks, bits, added, True)
        else:
            assert m is not None and A is not None and y is not None and Y is not None and full_base is not None
            screen_shapes(part.S, np.asarray([f], dtype=np.int64), W2, part.logpi, m, A, y, Y)
            full_base[f] = m[f].sum() - part.ll[f]
            screen["half_base"][f] = y[f].sum() - part.ll[f]
            estimate = np.empty(len(others))
            screen_one(part.S, W, m, A, full_base, f, others, estimate)
            ub_new = np.ascontiguousarray(estimate + part.merge_error(low, high, estimate), dtype=np.float64)
            need = int(h_state[0]) + len(f_edges)
            if need > len(h_ub):
                new_cap = max(need, len(h_ub) * 2)
                h_ub = np.resize(h_ub, new_cap)
                h_idx = np.resize(h_idx, new_cap)
                h_ver = np.resize(h_ver, new_cap)
            _screen_heap_push(
                np.ascontiguousarray(f_edges, dtype=np.int64), ub_new, pair_ver, 0.0, h_ub, h_idx, h_ver, h_state
            )

    # Every remaining live latent pair was proven non-merging (ub <= 0, full <= tol, or full <= half) above;
    # recording each family's post-agglomeration version lets _merge_one skip untouched latent pairs.
    part._agglom_latent = {int(f): int(part.version[f]) for f in part.live()}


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

    def _update_classed(f, _others, low, high):
        gain.put(low, high, part.class_pair_entries(low, high, merged=f))

    _agglomerate_loop(part, gain, _update_classed)
    part._agglom_latent = {int(f): int(part.version[f]) for f in part.live()}


def _ancestor_families(part: _Partition, seeds) -> set[int]:
    """Return ``seeds`` and every live ancestor family that can reach a seed through sequenced parent slots."""
    seen = {int(f) for f in seeds}
    stack = list(seen)
    slots = part.slots
    of = part.of
    while stack:
        cur = stack.pop()
        for par in slots[cur]:
            pi = int(par)
            if pi >= 0:
                pf = int(of[pi])
                if pf not in seen:
                    seen.add(pf)
                    stack.append(pf)
    return seen


def _offer_gain(
    part: _Partition,
    f: int,
    k: int,
    p: int,
    member: bool,
    *,
    excluded: set[int] | None = None,
    blocked_included: bool = False,
):
    """(gain, target) of filling family f's free slot k with sample p on the current partition: for a member, p
    first moves to its best other placement (target; -1 a new family). None when the offer no longer applies.

    A member's gain is the joint gain of the move and the slot, and the caller charges the penalty once on that sum:
    neither part has to exceed the penalty alone (docs/methods/relatedness.md#rl10)."""
    other = int(part.slots[f][1 - k])
    if member:
        if part.of[p] != f or len(part.members[f]) < 2:
            return None
        rest = part.member_parent(f)[p]
        # Exclude families descending from members[f] \ {p} so placing p as parent of f stays acyclic (A10-B07).
        # targets(p, exclude) also removes blocked_for(p), so unioning blocked_for over all members[f] (a single
        # O(N) traversal independent of p) yields the exact same candidate set and lets targets skip blocked_for(p).
        if excluded is None:
            exclude = part.blocked_for_any(part.members[f])
            exclude.add(int(f))
            blocked_included = True
        else:
            exclude = excluded
        out_gain, target = part.best_placement(p, exclude=exclude, blocked_included=blocked_included)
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
    excl_cache: dict[int, set[int]] = {}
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
            excl_cache[int(f)] = excluded
            for p in part.members[f]:
                gain, _ = _offer_gain(part, int(f), k, p, True, excluded=excluded, blocked_included=True)
                offers.append((float(gain), int(f), k, p, True))
    live_ids = [int(f) for f in part.live()]
    family_key = {f: part.key(f) for f in live_ids}
    ordered_fams = sorted(live_ids, key=lambda f: family_key[f])
    fam_rank: dict[int, int] = {}
    rk = 0
    for i, f in enumerate(ordered_fams):
        if i and family_key[f] != family_key[ordered_fams[i - 1]]:
            rk += 1
        fam_rank[f] = rk
    offers = _ranked(
        offers,
        tolerance=part.parameters.gain_tolerance,
        key=lambda offer: (part.evidence_rank[offer[3]], fam_rank[offer[1]]),
    )
    # At most N offers have member=True (one per sample across disjoint families), so blocked_for_any is O(N) per
    # miss and O(N^2) worst-case total. Selective ancestor-family invalidation (T2-48) keeps excl_cache entries whose
    # reachable family set cannot change instead of wiping the whole cache on every accepted assignment.
    changed, used_f, used_p = 0, set(), set()
    for ranked, f, k, p, member in offers:
        if ranked <= penalty or f in used_f or p in used_p or not part.members[f]:
            continue
        if part.slots[f][k] != -1 or p in part.slots[f]:
            continue
        excluded = None
        if member:
            if part.of[p] != f or len(part.members[f]) < 2:
                continue
            excluded = excl_cache.get(f)
            if excluded is None:
                excluded = part.blocked_for_any(part.members[f])
                excluded.add(int(f))
                excl_cache[f] = excluded
        current = _offer_gain(part, f, k, p, member, excluded=excluded, blocked_included=member)
        if current is None or not current[0] > penalty:
            continue
        # Record ancestor families of vertices whose outgoing family-DAG edges change, before mutating part.
        invalid: set[int] = set()
        if excl_cache:
            if member:
                dst_req = int(current[1])
                invalid = _ancestor_families(part, (f,) if dst_req < 0 else (f, dst_req))
            else:
                invalid = _ancestor_families(part, (int(part.of[p]),))
        undo = None
        moved_dst: int | None = None
        if member:
            undo = f
            moved_dst = int(part.move(p, current[1]))
        part.slots[f][k] = p
        if not part.acyclic_with_parent(f, p):
            part.slots[f][k] = -1
            if undo is not None:
                part.move(p, undo)
            continue
        part.ll[f] = part.score(f)
        part.touch(f)
        for q in invalid:
            excl_cache.pop(q, None)
        excl_cache.pop(f, None)
        if moved_dst is not None:
            excl_cache.pop(moved_dst, None)
        used_f.add(f)
        used_p.add(p)
        changed += 1
    return changed


def _mask_to_indices(mask: int) -> list[int]:
    """Extract set bit positions of a non-negative integer bitmask in ascending order."""
    out: list[int] = []
    while mask:
        lsb = mask & -mask
        out.append(lsb.bit_length() - 1)
        mask ^= lsb
    return out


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

    Every sample's leave gain is kept exactly, and its join gains start as the screen's estimates
    (``_Partition.estimate``, within their error bound of the exact gains): a move changes only its two families, so
    only their rows are estimated again. After the first move, each ``(sample, family, version)`` transitions out of
    its per-sample lazy screened max-heap into a persistent per-sample lazy exact max-heap and AVL tie-band (with
    order-preserving integer key tags) at most once when evaluated by ``sync_pairs``, avoiding repeated cutoff
    pop/re-heapify thrashing while preserving exact candidate selection and tie-breaking. Blocked ancestor sets and
    deferred blocked pairs use memoized integer bitmasks; parent-adding moves never re-push deferred pairs.
    """
    N = part.N
    if N <= 0:
        return 0
    tol = part.parameters.gain_tolerance
    classed = part.class_prior is not None
    solo = part.solo
    join = part.join
    of = part.of
    slots = part.slots
    max_abs_solo = float(np.abs(solo).max())
    thread_count(part.threads)
    live = part.live()
    part.sync_estimates(live)
    part.sync_leave(part.everyone)
    leave = part.leave

    screen_heap: list[list[tuple[float, int, int]]] | None = None
    exact_heap: list[list[tuple[float, int, int]]] | None = None
    exact_band: list[_BandNode | None] | None = None
    key_order = _KeyOrder()
    fam_tag: list[_KeyTag | None] = [None] * N
    fam_tag_ver = [-1] * N
    is_live = [False] * N
    fam_ver = [0] * N
    of_list = [int(x) for x in of.tolist()]
    fam_max_abs = np.zeros(N, dtype=np.float64)
    fam_raw_max = np.zeros(N, dtype=np.float64)
    fam_max_arg = [-1] * N
    fam_max_dirty = np.zeros(N, dtype=np.bool_)
    blocked_mask = [0] * N
    blocked_valid = [False] * N
    deferred_screen_mask = [0] * N
    deferred_exact_mask = [0] * N
    top_u = np.full(N, -np.inf, dtype=np.float64)
    top_ex = np.full(N, -np.inf, dtype=np.float64)

    def get_tag(fi: int) -> _KeyTag:
        vf = fam_ver[fi]
        if fam_tag_ver[fi] != vf:
            fam_tag[fi] = key_order.tag(part.key(fi))
            fam_tag_ver[fi] = vf
        tag = fam_tag[fi]
        assert tag is not None
        return tag

    def get_blocked_mask(g: int) -> int:
        if blocked_valid[g]:
            return blocked_mask[g]
        stack = [g]
        while stack:
            cur = stack[-1]
            if blocked_valid[cur]:
                stack.pop()
                continue
            p0 = int(slots[cur, 0])
            p1 = int(slots[cur, 1])
            f0 = of_list[p0] if p0 >= 0 else -1
            f1 = of_list[p1] if p1 >= 0 else -1
            need = False
            if f0 >= 0 and not blocked_valid[f0]:
                stack.append(f0)
                need = True
            if f1 >= 0 and not blocked_valid[f1]:
                stack.append(f1)
                need = True
            if need:
                continue
            mask = 0
            if p0 >= 0:
                mask |= (1 << p0) | blocked_mask[f0]
            if p1 >= 0:
                mask |= (1 << p1) | blocked_mask[f1]
            blocked_mask[cur] = mask
            blocked_valid[cur] = True
            stack.pop()
        return blocked_mask[g]

    def init_fam_max(g: int) -> None:
        row = part.estimate[g]
        fin = np.isfinite(row)
        if part.members[g]:
            fin[part.members[g]] = False
        if not fin.any():
            fam_raw_max[g] = 0.0
            fam_max_abs[g] = 0.0
            fam_max_arg[g] = -1
            fam_max_dirty[g] = False
            return
        abs_vals = np.where(fin, np.abs(row), -1.0)
        arg = int(np.argmax(abs_vals))
        raw = float(abs_vals[arg])
        fam_raw_max[g] = raw
        mask = get_blocked_mask(g)
        if not mask or not ((mask >> arg) & 1):
            fam_max_abs[g] = raw
            fam_max_arg[g] = arg
            fam_max_dirty[g] = False
            return
        abs_vals[_mask_to_indices(mask)] = -1.0
        arg2 = int(np.argmax(abs_vals))
        val2 = float(abs_vals[arg2])
        if val2 < 0.0:
            fam_max_abs[g] = 0.0
            fam_max_arg[g] = -1
        else:
            fam_max_abs[g] = val2
            fam_max_arg[g] = arg2
        fam_max_dirty[g] = False

    def get_max_est(live_arr: np.ndarray) -> float:
        if not len(live_arr):
            return 0.0
        dirty_mask = fam_max_dirty[live_arr]
        if not dirty_mask.any():
            return float(fam_max_abs[live_arr].max())
        clean = live_arr[~dirty_mask]
        best = float(fam_max_abs[clean].max()) if len(clean) else 0.0
        dirty_fams = live_arr[dirty_mask]
        over = dirty_fams[fam_raw_max[dirty_fams] > best]
        if len(over):
            order = over[np.argsort(-fam_raw_max[over], kind="stable")]
            for gf in order.tolist():
                if fam_raw_max[gf] <= best:
                    break
                init_fam_max(gf)
                if fam_max_abs[gf] > best:
                    best = float(fam_max_abs[gf])
        return best

    def push_family(g: int) -> None:
        assert screen_heap is not None and exact_heap is not None
        vg = fam_ver[g]
        target_heaps = exact_heap if classed else screen_heap
        row = join[g] if classed else part.estimate[g]
        fin = np.isfinite(row)
        if part.members[g]:
            fin[part.members[g]] = False
        s_idx = np.flatnonzero(fin)
        if len(s_idx):
            for s, v in zip(s_idx.tolist(), row[s_idx].tolist(), strict=True):
                heapq.heappush(target_heaps[s], (-v, g, vg))

    def clean_exact_top(s: int, own_s: int) -> float:
        assert exact_heap is not None and exact_band is not None
        root = exact_band[s]
        top_b = -np.inf
        if root is not None:
            while root is not None:
                hi_node = _band_max(root)
                hf = hi_node.f
                if not is_live[hf] or hi_node.vf != fam_ver[hf] or hf == own_s:
                    root = _band_delete(root, hi_node.key)
                    continue
                if (get_blocked_mask(hf) >> s) & 1:
                    root = _band_delete(root, hi_node.key)
                    deferred_exact_mask[hf] |= 1 << s
                    continue
                top_b = hi_node.v
                break
            exact_band[s] = root
        eh = exact_heap[s]
        top_h = -np.inf
        while eh:
            nv, gf, vg = eh[0]
            if not is_live[gf] or vg != fam_ver[gf] or gf == own_s:
                heapq.heappop(eh)
                continue
            if (get_blocked_mask(gf) >> s) & 1:
                heapq.heappop(eh)
                deferred_exact_mask[gf] |= 1 << s
                continue
            top_h = -nv
            break
        return top_b if top_b >= top_h else top_h

    changed = 0
    for _ in range(N):
        thread_count(part.threads)
        live = part.live()
        if screen_heap is None:
            estimate = part.estimate[live].T.copy()
            excluded = of[:, None] == live[None, :]
            for j, gf in enumerate(live.tolist()):
                mask = get_blocked_mask(gf)
                if mask:
                    excluded[_mask_to_indices(mask), j] = True
            estimate[excluded] = -np.inf
            finite = estimate[np.isfinite(estimate)]
            error = (
                0.0
                if classed
                else part.screen_error(
                    2 * float(np.abs(part.ll[live]).max())
                    + max_abs_solo
                    + (float(np.abs(finite).max()) if len(finite) else 0.0)
                )
            )
            top_u[:] = estimate.max(axis=1)
            top_ex[:] = -np.inf
        else:
            error = (
                0.0
                if classed
                else part.screen_error(2 * float(np.abs(part.ll[live]).max()) + max_abs_solo + get_max_est(live))
            )
            for s in range(N):
                own_s = of_list[s]
                if not classed:
                    h = screen_heap[s]
                    top_v = -np.inf
                    while h:
                        nv, gf, vg = h[0]
                        if not is_live[gf] or vg != fam_ver[gf] or gf == own_s:
                            heapq.heappop(h)
                            continue
                        if (get_blocked_mask(gf) >> s) & 1:
                            heapq.heappop(h)
                            deferred_screen_mask[gf] |= 1 << s
                            continue
                        top_v = -nv
                        break
                    top_u[s] = top_v
                if exact_band[s] is not None or exact_heap[s]:
                    top_ex[s] = clean_exact_top(s, own_s)
                else:
                    top_ex[s] = -np.inf

        low = np.maximum(solo, np.maximum(top_ex, top_u - error))
        upper = leave + np.maximum(solo, np.maximum(top_ex, top_u + error))
        lower = leave + low - tol
        candidates = np.flatnonzero((upper >= float(lower.max()) - tol) & (upper > tol))
        if not len(candidates):
            break

        if screen_heap is None:
            cand_fams: list[list[int]] = [[] for _ in range(len(candidates))]
            rows, cols = np.nonzero(estimate[candidates] + error >= (low[candidates] - tol)[:, None])
            live_list = live.tolist()
            for r_i, c_i in zip(rows.tolist(), cols.tolist(), strict=True):
                cand_fams[r_i].append(live_list[c_i])
            picked = _pick_sparse_move(part, candidates, cand_fams, leave, tol)
        else:
            assert exact_heap is not None and exact_band is not None
            cand_list = candidates.tolist()
            if not classed:
                sync_fams: list[int] = []
                sync_samples: list[int] = []
                sync_vers: list[int] = []
                for c_i in cand_list:
                    h = screen_heap[c_i]
                    if not h:
                        continue
                    low_c = float(low[c_i])
                    slack = 4.0 * float(np.spacing(max(abs(low_c), abs(float(error)), 1.0)))
                    cutoff = low_c - tol - error - slack
                    own_c = of_list[c_i]
                    while h and -h[0][0] >= cutoff:
                        _, gf, vg = heapq.heappop(h)
                        if not is_live[gf] or vg != fam_ver[gf] or gf == own_c:
                            continue
                        if (get_blocked_mask(gf) >> c_i) & 1:
                            deferred_screen_mask[gf] |= 1 << c_i
                            continue
                        sync_fams.append(gf)
                        sync_samples.append(c_i)
                        sync_vers.append(vg)
                if sync_fams:
                    part.sync_pairs(sync_fams, sync_samples)
                    for gf, s, vg in zip(sync_fams, sync_samples, sync_vers, strict=True):
                        jv = float(join[gf, s])
                        if math.isfinite(jv):
                            heapq.heappush(exact_heap[s], (-jv, gf, vg))
                            if jv > top_ex[s]:
                                top_ex[s] = jv
            eligible = np.full(len(cand_list), -np.inf, dtype=np.float64)
            targets = np.full(len(cand_list), -1, dtype=np.int64)
            for ci, c_i in enumerate(cand_list):
                sc = float(solo[c_i])
                m_ex = float(top_ex[c_i])
                best = sc if sc >= m_ex else m_ex
                lc = float(leave[c_i])
                if lc + best <= tol:
                    continue
                if sc >= best - tol:
                    tgt, best_join = -1, sc
                else:
                    cut = best - tol
                    eh = exact_heap[c_i]
                    root = exact_band[c_i]
                    own_c = of_list[c_i]
                    while eh and -eh[0][0] >= cut:
                        nv, gf, vg = heapq.heappop(eh)
                        if not is_live[gf] or vg != fam_ver[gf] or gf == own_c:
                            continue
                        if (get_blocked_mask(gf) >> c_i) & 1:
                            deferred_exact_mask[gf] |= 1 << c_i
                            continue
                        tg = get_tag(gf)
                        root = _band_insert(root, _BandNode(-nv, gf, 0, vg, 0, (tg, tg, -gf, 0)))
                    tgt, best_join = -1, sc
                    while root is not None:
                        win = _band_suffix_best(root, cut)
                        if win is None:
                            break
                        wf = win.f
                        if not is_live[wf] or win.vf != fam_ver[wf] or wf == own_c:
                            root = _band_delete(root, win.key)
                            continue
                        if (get_blocked_mask(wf) >> c_i) & 1:
                            root = _band_delete(root, win.key)
                            deferred_exact_mask[wf] |= 1 << c_i
                            continue
                        tgt, best_join = wf, win.v
                        break
                    exact_band[c_i] = root
                val = lc + best_join
                if val > tol:
                    eligible[ci] = val
                    targets[ci] = tgt
            if not np.isfinite(eligible).any():
                picked = None
            else:
                j = _top(eligible, part.evidence_rank[candidates], tol)
                picked = int(cand_list[j]), int(targets[j])

        if picked is None:
            break
        c, g = picked
        # scored again on the current partition before it is applied
        if g < 0:
            fresh = part.leave_gain(c) + solo[c]
        else:
            u, v = slots[g]
            fresh = (
                part.leave_gain(c)
                + (
                    part.joined(g, c) if classed
                    else family_loglik_parallel(part.S[g], part.C[c], 1.0, part.law(u), part.law(v), 0, part.M)
                )
                - part.ll[g]
            )
        if not fresh > tol or (g >= 0 and ((get_blocked_mask(g) >> c) & 1)):
            continue  # a stale score (not expected): every kept gain is current already
        src = of_list[c]
        if screen_heap is not None:
            old_c_anc = get_blocked_mask(src)
            new_c_anc = 0 if g < 0 else get_blocked_mask(g)
        else:
            old_c_anc = new_c_anc = 0
        dst = int(part.move(c, g))
        of_list[c] = dst
        changed += 1
        dirty = [dst] if dst == src else ([src, dst] if part.members[src] else [dst])
        part.sync_estimates(dirty)
        part.sync_leave([m for r in dirty for m in part.members[r]])
        if screen_heap is None:
            if changed < N:
                cur_live = part.live()
                blocked_valid = [False] * N
                blocked_mask = [0] * N
                screen_heap = [[] for _ in range(N)]
                exact_heap = [[] for _ in range(N)]
                exact_band = [None] * N
                if classed:
                    top_u[:] = -np.inf
                target_heaps = exact_heap if classed else screen_heap
                for gf in cur_live.tolist():
                    is_live[gf] = True
                    if not classed:
                        init_fam_max(gf)
                    row = join[gf] if classed else part.estimate[gf]
                    fin = np.isfinite(row)
                    if part.members[gf]:
                        fin[part.members[gf]] = False
                    s_idx = np.flatnonzero(fin)
                    if len(s_idx):
                        for s, v in zip(s_idx.tolist(), row[s_idx].tolist(), strict=True):
                            target_heaps[s].append((-v, gf, 0))
                for s in range(N):
                    heapq.heapify(target_heaps[s])
        else:
            assert exact_heap is not None
            if dst != src and not part.members[src]:
                is_live[src] = False
                fam_ver[src] += 1
                fam_raw_max[src] = 0.0
                fam_max_abs[src] = 0.0
                fam_max_arg[src] = -1
                fam_max_dirty[src] = False
                blocked_mask[src] = 0
                blocked_valid[src] = False
                deferred_screen_mask[src] = 0
                deferred_exact_mask[src] = 0
            if g < 0:
                blocked_mask[dst] = 0
                blocked_valid[dst] = True
            for gf in dirty:
                is_live[gf] = True
                fam_ver[gf] += 1
                deferred_screen_mask[gf] = 0
                deferred_exact_mask[gf] = 0
                if not classed:
                    init_fam_max(gf)
                push_family(gf)
            added_mask = new_c_anc & ~old_c_anc
            removed_mask = old_c_anc & ~new_c_anc
            if (added_mask or removed_mask) and c in part._children_map():
                descs = part.blocked_for(c)
                if not removed_mask:
                    # Adding parents only expands descendant blocked sets; no deferred entry becomes unblocked.
                    for desc_g in descs:
                        if blocked_valid[desc_g]:
                            prev = blocked_mask[desc_g]
                            nxt = prev | added_mask
                            if nxt != prev:
                                blocked_mask[desc_g] = nxt
                                if not classed and is_live[desc_g] and not fam_max_dirty[desc_g]:
                                    arg = fam_max_arg[desc_g]
                                    if arg >= 0 and ((added_mask >> arg) & 1):
                                        fam_max_dirty[desc_g] = True
                        elif not classed and is_live[desc_g] and fam_max_arg[desc_g] >= 0:
                            fam_max_dirty[desc_g] = True
                else:
                    old_masks: dict[int, int] = {}
                    for desc_g in descs:
                        if blocked_valid[desc_g]:
                            old_masks[desc_g] = blocked_mask[desc_g]
                            blocked_valid[desc_g] = False
                    for desc_g in descs:
                        if not is_live[desc_g]:
                            continue
                        d_s = deferred_screen_mask[desc_g]
                        d_e = deferred_exact_mask[desc_g]
                        if d_s or d_e:
                            new_m = get_blocked_mask(desc_g)
                            if new_m == old_masks.get(desc_g, -1):
                                continue
                            vd = fam_ver[desc_g]
                            unblk_s = d_s & ~new_m
                            if unblk_s:
                                deferred_screen_mask[desc_g] = d_s & new_m
                                row_d = part.estimate[desc_g]
                                for s in _mask_to_indices(unblk_s):
                                    if of_list[s] != desc_g:
                                        ev = float(row_d[s])
                                        if math.isfinite(ev):
                                            heapq.heappush(screen_heap[s], (-ev, desc_g, vd))
                            unblk_e = d_e & ~new_m
                            if unblk_e:
                                deferred_exact_mask[desc_g] = d_e & new_m
                                jrow_d = join[desc_g]
                                for s in _mask_to_indices(unblk_e):
                                    if of_list[s] != desc_g:
                                        jv = float(jrow_d[s])
                                        if math.isfinite(jv):
                                            heapq.heappush(exact_heap[s], (-jv, desc_g, vd))
                            if not classed:
                                fam_max_dirty[desc_g] = True
                        elif not classed:
                            fam_max_dirty[desc_g] = True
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
    agglom = part._agglom_latent
    row_list: list[tuple[int, int]] = []
    parent_list: list[list[int]] = []
    for a in range(len(live)):
        f = int(live[a])
        vf = int(part.version[f])
        f_untouched = agglom.get(f) == vf
        for b in range(a + 1, len(live)):
            g = int(live[b])
            union = named_of[f] | named_of[g]
            if not union and f_untouched and agglom.get(g) == int(part.version[g]):
                # Both families are still at their post-agglomeration latent versions, already proven non-merging.
                continue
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
    tol = part.parameters.gain_tolerance
    full = np.where((np.isnan(out[:, 1]) | (out[:, 0] > out[:, 1])) & (out[:, 0] > tol), out[:, 0], -np.inf)
    if float(full.max(initial=-np.inf)) > tol:
        t = _top_keyed(
            full,
            lambda idx: (part.pair_key(int(rows[idx, 0]), int(rows[idx, 1])), float(full[idx])),
            tol,
        )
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
    # task input needs an owned buffer so Numba's mutable sum list remains valid —
    # except in two-source mode when lazy/readonly/large inputs use _Partition's chunked path (zero copy).
    lazy_c = getattr(C, "is_lazy_ancestry", False)
    lazy_lp = getattr(logpost, "is_lazy_ancestry", False)
    chunk_classed = (class_prior is not None) and (
        lazy_c
        or lazy_lp
        or not C.flags.writeable
        or int(C.nbytes) > int(_rel_params.ANCESTRY_CHILD_CACHE_BYTES)
        or (not logpost.flags.writeable and int(logpost.nbytes) > int(_rel_params.ANCESTRY_CHILD_CACHE_BYTES))
    )
    if not chunk_classed:
        C = C if C.flags.writeable else C.copy()
        logpost = logpost if logpost.flags.writeable else logpost.copy()
    logpi = logpi if logpi.flags.writeable else logpi.copy()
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
        gains[:] = part.class_half_sib_gains(live[pairs[:, 0]], live[pairs[:, 1]])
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
