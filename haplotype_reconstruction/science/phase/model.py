"""The family-phase model of one painting component and its MAP by exact block coordinate ascent.

Every sample has two homologues. Homologue k of a sample with a released slot-k parent is a copy of one of
that parent's homologues (its meiosis chain V switches with the Haldane fraction between bin centres) or, for a run,
not a copy (V = 2: a painting or panel error, conversion or mutation, or a false edge), with a free label then.
Homologue k of a sample without a slot-k parent is a free label path under the painting's copying process. Emissions
are the painting's own tempered log emissions of the sample's unordered label pair. The MAP is found by exact block
coordinate ascent over one block per sample (kernels.block_viterbi): a block's path is applied only when it raises the
objective by more than the gain quantum, so the ascent is monotone and terminates.

Local gains: J is a sum of per-sample terms, each reading only that sample's labels and chains (kernels.row_terms).
A block of sample n changes only n's labels and chains, its children's chains (the gauge) and the copied labels of
its descendants, so its gain is the change in the terms of those samples, O(B) per sample changed instead of O(N B)
for the whole objective, and only their rows are saved and restored. The joint pairing moves use the same local
decomposition. Independent reference tests check it against full objectives;
no reference-only switch enters production science.

Identity junctions: a panel row is a trajectory through assembled blocks, not a certified biological homologue; rows
can exchange founder identity at a block junction. Carriers of one of the two rows then switch between them at that
edge, while carriers of both keep continuous labels whose content changes homologue, which no emission of theirs can
show. Shared ancestry of samples without released parents (an unsequenced parent's own crossover, inherited by its
children) produces the same switch pattern with continuous rows, so the switches do not identify an exchange.
``junction_candidates`` lists edges where at least ``junction_min_samples`` samples switch, by free or not-a-copy
tracks, between the same two labels; the release withholds the phase join of every sample carrying both labels there
(``withheld_joins``, release.py).

Parents' pairings: where both homologues of a sample without a released parent change label at one bin edge, its own
emissions (of unordered pairs) cost the same under both pairings of the old labels with the new, so only its children
decide the pairing. A child copying the arbitrary one absorbs it with a label switch of its other homologue, and no
block can undo that alone: the better configuration changes the parent and the child together. ``solve`` therefore
ends with joint moves (``pairing_pass``) that swap the parent's homologues from that edge on and give every child its
exact block optimum; a move is kept only when it raises J by more than log(set_posterior / (1 - set_posterior)), the
odds at which the release continues a set. Pairings whose alternative is closer than that (``ambiguous_pairings``)
are not decided by the data; the stage breaks the parent's and its children's phase sets there. The margin is a working
value against one optimized alternative (the children are re-solved one block at a time, not marginalized jointly),
not a calibrated posterior of the pairing.
"""

from __future__ import annotations

from collections import deque
import math
import threading

import numpy as np

from ...core.errors import InvariantError
from ...core.numerics import ordered_sum
from . import kernels
from .parameters import IMPOSSIBLE_LOG_WEIGHT

# Bounded per-parent per-pass exact re-solve caps keeping pairing_pass strictly O(M N B S^2) when K_acc = Theta(B).
_PAIRING_EXACT_ACCEPT_CAP = 8
_PAIRING_EXACT_RECHECK_CAP = 8
_PAIRING_INBRED_EXACT_CAP = 32


def pedigree_depths(par: np.ndarray) -> np.ndarray:
    """int64[N]: topological generation depth per sample (0 for unlinked roots, 1 + max parent depth).

    Raises ``InvariantError`` if the parent graph contains a directed cycle.
    """
    n_samples = len(par)
    depth = np.zeros(n_samples, dtype=np.int64)
    if n_samples == 0:
        return depth
    children: list[list[int]] = [[] for _ in range(n_samples)]
    indeg = [0] * n_samples
    for c in range(n_samples):
        p0 = int(par[c, 0])
        p1 = int(par[c, 1])
        if p0 >= 0:
            children[p0].append(c)
            indeg[c] += 1
        if p1 >= 0:
            children[p1].append(c)
            indeg[c] += 1
    queue = deque(n for n in range(n_samples) if indeg[n] == 0)
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        du = int(depth[u]) + 1
        for c in children[u]:
            if depth[c] < du:
                depth[c] = du
            indeg[c] -= 1
            if indeg[c] == 0:
                queue.append(c)
    if visited != n_samples:
        raise InvariantError("phase pedigree depth did not converge: directed cycle")
    return depth


class LabelModel:
    """One component.

    E float64 [N, S, S, B]: ordered-pair tempered log emissions (symmetric in the pair); par int64 [N, 2]: slot-k
    parent or -1; reset, theta_m, alpha, beta float64 [B - 1] per bin edge: a label track's reset (the painting's
    copying process, destination law ``destination`` [S], None = uniform), meiosis switch, entry into and exit from
    not-a-copy. ``config`` PhaseParameters. ``reverse``: the tie convention of the ascent (explicit,
    never read from the environment).
    """

    def __init__(self, E, par, reset, theta_m, alpha, beta, config, reverse=False, destination=None):
        raw_e = np.asarray(E)
        self.E = np.ascontiguousarray(raw_e, dtype=np.float32 if raw_e.dtype == np.float32 else np.float64)
        self.N, self.S, _, self.B = self.E.shape
        S = self.S
        self.config = config
        self.par = np.asarray(par, dtype=np.int64)
        destination = np.full(S, 1.0 / S) if destination is None else np.asarray(destination, dtype=np.float64)
        reset = np.asarray(reset, dtype=np.float64)[:, None]
        # per edge and label: a track stays with 1 - reset (1 - pi_L), moves into L with reset pi_L
        self.lstay = np.ascontiguousarray(np.log1p(-reset * (1.0 - destination[None, :])))
        move_prob = reset * destination[None, :]
        lmove = np.full(move_prob.shape, IMPOSSIBLE_LOG_WEIGHT, dtype=np.float64)
        np.log(move_prob, out=lmove, where=move_prob > 0.0)
        self.lmove = np.ascontiguousarray(lmove)
        ldest = np.full(destination.shape, IMPOSSIBLE_LOG_WEIGHT, dtype=np.float64)
        np.log(destination, out=ldest, where=destination > 0.0)
        self.ldest = np.ascontiguousarray(ldest)
        self.mstay = np.log1p(-theta_m)
        self.mmove = np.log(theta_m)
        self.ain = np.log(alpha)
        self.astay = np.log1p(-alpha)
        beta_arr = np.asarray(beta, dtype=np.float64)
        bout = np.full(beta_arr.shape, IMPOSSIBLE_LOG_WEIGHT, dtype=np.float64)
        np.log(beta_arr, out=bout, where=beta_arr > 0.0)
        self.bout = np.ascontiguousarray(bout, dtype=np.float64)
        bstay = np.full(beta_arr.shape, IMPOSSIBLE_LOG_WEIGHT, dtype=np.float64)
        np.log1p(-beta_arr, out=bstay, where=beta_arr < 1.0)
        self.bstay = np.ascontiguousarray(bstay, dtype=np.float64)
        # initial not-a-copy mass of a linked homologue: the stationary share lambda / (lambda + mu) of the
        # entry/exit process (odds lambda / mu = rate x length), the law every edge transition keeps (inputs.edge_rates)
        occupancy = config.failure_rate * config.failure_length
        bottom = occupancy / (1.0 + occupancy)
        self.init_copy = float(np.log((1.0 - bottom) / 2.0))
        self.init_bottom = float(np.log(bottom))  # the label's term ldest is added per label (kernels.slot_init)
        N = self.N
        children = [[] for _ in range(N)]
        for c in range(N):
            for k in range(2):
                if self.par[c, k] >= 0:
                    children[self.par[c, k]].append(2 * c + k)
        self.child_tracks = [np.asarray(sorted(t), dtype=np.int64) for t in children]
        depth = pedigree_depths(self.par)
        # pedigree order: ancestors first; within a depth by sample index (an arbitrary convention: reversed under
        # explicit convention reversal)
        self.reverse = bool(reverse)
        self.order = np.asarray(sorted(range(N), key=lambda i: (depth[i], -i if self.reverse else i)), dtype=np.int64)
        rank = np.empty(N, dtype=np.int64)
        rank[self.order] = np.arange(N)
        self.rank = rank
        release_order = (
            self.order
            if not self.reverse
            else np.asarray(sorted(range(N), key=lambda i: (depth[i], i)), dtype=np.int64)
        )
        mask = np.zeros(N, dtype=np.bool_)
        self.desc = []
        # Release sums use ancestors first, then ascending sample index, for both
        # solves and every worker count. Search continues to use its own desc order.
        self.release_desc = []
        for n in range(N):
            seen, stack = set(), [n]
            while stack:
                u = stack.pop()
                for t in children[u]:
                    c = int(t // 2)
                    if c not in seen:
                        seen.add(c)
                        stack.append(c)
            m = len(seen)
            if m == 0:
                self.desc.append(np.empty(0, dtype=np.int64))
                self.release_desc.append(np.empty(0, dtype=np.int64))
            elif m * m.bit_length() >= N:
                idx = np.fromiter(seen, dtype=np.int64, count=m)
                mask[idx] = True
                desc_n = self.order[mask[self.order]]
                self.desc.append(desc_n)
                self.release_desc.append(desc_n.copy() if not self.reverse else release_order[mask[release_order]])
                mask[idx] = False
            else:
                desc_n = np.asarray(sorted(seen, key=lambda i: rank[i]), dtype=np.int64)
                self.desc.append(desc_n)
                self.release_desc.append(
                    desc_n.copy() if not self.reverse else np.asarray(sorted(seen, key=lambda i: (depth[i], i)), dtype=np.int64)
                )
        # the samples whose labels or chains a block of n (or a pairing move of n) can change: n and its descendants
        self.affected = [np.concatenate(([n], self.desc[n])).astype(np.int64) for n in range(N)]
        self.mark = np.full(2 * N, -1, dtype=np.int8)
        self.X = np.zeros((N, 2, self.B), dtype=np.int64)
        self.V = np.full((N, 2, self.B), -1, dtype=np.int8)
        for n in range(N):
            for k in range(2):
                if self.par[n, k] >= 0:
                    self.V[n, k] = 0
        self.history = []
        self.settled = False
        # parents' pairings at double label changes (pairing_pass): moves kept, and (parent, edge, gain) of every
        # candidate in the final state
        self.pairing_odds = float(np.log(config.set_posterior / (1.0 - config.set_posterior)))
        self.pairing_moves = []
        self.pairings = []
        # Concurrent blocks (solve(map_work=...)). The rows a block of n writes (n and its descendants:
        # labels, chains, its children's gauge) and reads (those rows and their parents: the kernel's copied labels
        # and subtree marks, propagate) fix which blocks commute; ``_waves`` keeps the sequential order of every
        # pair that does not. Each thread has its own subtree mark scratch.
        self.map_work = None
        self.reads = []
        for rows in self.affected:
            linked = np.concatenate((rows, self.par[rows].ravel()))
            valid = linked[linked >= 0]
            m = len(valid)
            if m * m.bit_length() >= N and N > 0:
                mask[valid] = True
                self.reads.append(np.flatnonzero(mask).astype(np.int64, copy=False))
                mask[valid] = False
            else:
                self.reads.append(np.unique(valid))
        self._scratch = threading.local()
        self._sweep_waves = None
        self._initial_waves = None

    def _waves(self, order):
        """Partition ``order`` into waves of mutually independent blocks, each wave after every block it conflicts
        with: a block goes one wave after the latest wave that wrote a row it reads or read a row it writes (writes
        are among a block's reads). Running the waves in turn, each wave's blocks in any order or at once, applies
        every conflicting pair in its sequential order and so reproduces the sequential sweep exactly."""
        last_write = np.full(self.N, -1, dtype=np.int64)
        last_read = np.full(self.N, -1, dtype=np.int64)
        waves = []
        for n in order:
            n = int(n)
            writes, reads = self.affected[n], self.reads[n]
            wave = 1 + max(int(last_write[reads].max(initial=-1)), int(last_read[writes].max(initial=-1)))
            if wave == len(waves):
                waves.append([])
            waves[wave].append(n)
            last_write[writes] = np.maximum(last_write[writes], wave)
            last_read[reads] = np.maximum(last_read[reads], wave)
        return [np.asarray(members, dtype=np.int64) for members in waves]

    def _mark(self):
        """The subtree scratch for this thread (int8 [2N], -1 outside a block call)."""
        if self.map_work is None:
            return self.mark
        mark = getattr(self._scratch, "mark", None)
        if mark is None:
            mark = self._scratch.mark = np.full(2 * self.N, -1, dtype=np.int8)
        return mark

    def _concurrent(self, function, members):
        """function(n) for every member of one wave: on the map when a wave has more than one block."""
        if len(members) > 1:
            return self.map_work(function, members.tolist())
        return [function(int(n)) for n in members]

    # ------------------------------------------------------------------------------------------- objective
    def objective(self):
        return kernels.objective(
            self.E,
            self.X,
            self.V,
            self.par,
            self.lstay,
            self.lmove,
            self.mstay,
            self.mmove,
            self.ain,
            self.astay,
            self.bout,
            self.init_copy,
            self.init_bottom,
            self.ldest,
            self.bstay,
        )

    def _terms(self, X, V, rows):
        return kernels.row_terms(
            self.E,
            X,
            V,
            self.par,
            rows,
            self.lstay,
            self.lmove,
            self.mstay,
            self.mmove,
            self.ain,
            self.astay,
            self.bout,
            self.init_copy,
            self.init_bottom,
            self.ldest,
            self.bstay,
        )

    def _gain(self, rows, X0, V0):
        """(change of J, positions in ``rows`` of the samples whose labels or chains changed) from the saved rows X0,
        V0 of samples ``rows`` to the current state; every other sample's terms are unchanged. Each changed sample's
        terms are differenced before summing (math.fsum), so unchanged samples add exactly nothing."""
        X1, V1 = self.X[rows], self.V[rows]
        changed = np.flatnonzero((X1 != X0).any(axis=(1, 2)) | (V1 != V0).any(axis=(1, 2)))
        if not len(changed):
            return 0.0, changed
        sub = rows[changed]
        after = self._terms(X1[changed], V1[changed], sub)
        before = self._terms(X0[changed], V0[changed], sub)
        diff = np.subtract(after, before, out=np.zeros_like(after), where=after != before)
        if np.any(np.isposinf(diff)) and np.any(np.isneginf(diff)):
            return float("nan"), changed
        return ordered_sum(diff), changed

    def _restore(self, rows, X0, V0, changed):
        sub = rows[changed]
        self.X[sub] = X0[changed]
        self.V[sub] = V0[changed]

    def kinds(self, n):
        return np.asarray([1 if self.par[n, k] >= 0 else 0 for k in range(2)], dtype=np.int64)

    def parents(self, n):
        return np.asarray([max(0, self.par[n, k]) for k in range(2)], dtype=np.int64)

    # ------------------------------------------------------------------------------------------- blocks
    def _current(self, n, kinds):
        cur = []
        for k in range(2):
            if kinds[k] == 1:
                v = self.V[n, k].astype(np.int64)
                cur.append(np.where(v < 2, v, 2 + self.X[n, k]).astype(np.int32))
            else:
                cur.append(self.X[n, k].astype(np.int32))
        return cur

    def block(self, n, kinds=None, use_children=True):
        kinds = self.kinds(n) if kinds is None else kinds
        cur = self._current(n, kinds)
        child_tracks = self.child_tracks[n] if use_children else np.zeros(0, dtype=np.int64)
        desc = self.desc[n] if use_children else np.zeros(0, dtype=np.int64)
        return kernels.block_viterbi(
            n,
            kinds,
            self.parents(n),
            self.E,
            self.X,
            self.V,
            self.par,
            desc,
            child_tracks,
            self._mark(),
            self.S,
            self.lstay,
            self.lmove,
            self.mstay,
            self.mmove,
            self.ain,
            self.astay,
            self.bout,
            self.init_copy,
            self.init_bottom,
            self.ldest,
            cur[0],
            cur[1],
            self.config.tie_quantum,
            self.reverse,
            self.bstay,
        )

    def apply(self, n, path0, path1, gpath, kinds):
        for k, path in ((0, path0), (1, path1)):
            if kinds[k] == 1:
                p = self.par[n, k]
                self.V[n, k] = np.where(path < 2, path, 2).astype(np.int8)
                self.X[n, k] = np.where(path >= 2, path - 2, np.where(path == 1, self.X[p, 1], self.X[p, 0]))
            else:
                self.X[n, k] = path
        if np.any(gpath == 1):
            for t in self.child_tracks[n]:
                c, k = int(t // 2), int(t % 2)
                v = self.V[c, k]
                flip = (gpath == 1) & (v < 2)
                self.V[c, k] = np.where(flip, v ^ 1, v)
        self.propagate(self.desc[n])

    def propagate(self, order):
        """Labels of copied homologues from their parents (``order`` topological)."""
        X, V, par = self.X, self.V, self.par
        for n in order:
            for k in range(2):
                p = par[n, k]
                if p < 0:
                    continue
                v = V[n, k]
                src = np.where(v == 1, X[p, 1], X[p, 0])
                X[n, k] = np.where(v < 2, src, X[n, k])

    # ------------------------------------------------------------------------------------------- ascent
    def initialise(self):
        """Every sample by its own painting Viterbi (both homologues free, no relatives), then samples with a
        released parent, ancestors first, without their children's terms: parental origin orients them."""
        free = np.zeros(2, dtype=np.int64)

        def own(n):
            path0, path1, _, _ = self.block(n, free, use_children=False)
            self.X[n, 0] = path0
            self.X[n, 1] = path1

        def oriented(n):
            kinds = self.kinds(n)
            path0, path1, gpath, _ = self.block(n, kinds, use_children=False)
            self.apply(n, path0, path1, np.zeros_like(gpath), kinds)

        if self.map_work is not None:
            # The free blocks read and write only their own sample; the oriented ones run in waves.
            self._concurrent(own, np.arange(self.N, dtype=np.int64))
            if self._initial_waves is None:
                self._initial_waves = self._waves([n for n in self.order if np.any(self.par[n] >= 0)])
            for members in self._initial_waves:
                self._concurrent(oriented, members)
            return
        for n in range(self.N):
            own(n)
        for n in self.order:
            if np.all(self.par[n] < 0):
                continue
            oriented(n)

    def _sweep_block(self, n):
        """One block of a sweep: apply it when its local gain exceeds the gain quantum, else restore
        n's and its descendants' rows. Returns whether it was applied."""
        rows = self.affected[n]
        X0, V0 = self.X[rows], self.V[rows]
        kinds = self.kinds(n)
        path0, path1, gpath, _ = self.block(n, kinds)
        self.apply(n, path0, path1, gpath, kinds)
        gain, changed = self._gain(rows, X0, V0)
        if gain > self.config.gain_quantum:
            return True
        self._restore(rows, X0, V0, changed)
        return False

    def sweeps(self):
        """Block coordinate ascent from the current state until a sweep applies no block (``settled``) or
        ``max_sweeps`` sweeps have run (every applied block raised the objective, so the state is still valid). A
        block is applied when its local gain (_gain over n and its descendants) exceeds the gain quantum; J itself is
        evaluated once per sweep, for ``history``."""
        J = self.objective()
        self.history.append(float(J))
        concurrent = self.map_work is not None
        if concurrent and self._sweep_waves is None:
            self._sweep_waves = self._waves(self.order)
        for sweep_index in range(self.config.max_sweeps):
            accepted = 0
            if concurrent:
                for members in self._sweep_waves:
                    accepted += sum(self._concurrent(self._sweep_block, members))
            else:
                for n in self.order:
                    if self._sweep_block(int(n)):
                        accepted += 1
            J = self.objective()
            self.history.append(float(J))
            if accepted == 0:
                self.settled = True
                return J
        self.settled = False
        return J

    def solve(self, *, map_work=None):
        """The capped ascent below (_solve); with ``map_work(function, items)`` (ordered results, one thread per call)
        its initial blocks and sweep blocks run in conflict-free waves and reach the same state."""
        self.map_work = map_work
        try:
            return self._solve()
        finally:
            self.map_work = None

    def _solve(self):
        """Perform one capped global ascent and retain its final X/V for release.

        Initialise every sample, then alternate whole-pedigree block sweeps and
        joint parent/descendant pairing passes. Each sweep round and the pairing
        loop has the max_sweeps cap. A cap leaves a valid improved
        state; a capped pairing loop runs the final keep=False pass so ambiguity
        is measured at that final state. This is not independent family solving.
        The component runs default and mirror independently, then releases their
        agreement; neither solve supplies initial conditions to the other.
        """
        self.initialise()
        J = self.sweeps()
        for _ in range(self.config.max_sweeps):
            if not self.pairing_pass():
                break  # the pass's gains were measured in the final state
            J = self.sweeps()
        else:
            self.pairing_pass(keep=False)
        return J

    # ------------------------------------------------------------------------------------------- parents' pairings
    def pairing_candidates(self):
        """(p, j): every sample p without a released parent and with children (pedigree order) and every bin edge j
        (ascending) where both of p's homologues change label."""
        out = []
        for p in self.order:
            p = int(p)
            if np.any(self.par[p] >= 0) or not len(self.child_tracks[p]):
                continue
            x0, x1 = self.X[p, 0], self.X[p, 1]
            out.extend((p, int(j)) for j in np.flatnonzero((x0[1:] != x0[:-1]) & (x1[1:] != x1[:-1])) + 1)
        return out

    def children_of(self, p):
        """p's children (samples with a homologue linked to p), in pedigree order."""
        return sorted({int(t // 2) for t in self.child_tracks[p]}, key=lambda c: self.rank[c])

    def _pairing_move(self, p, j):
        """pairing_move, also returning the saved rows of p and its descendants (the only samples it can change)
        and the positions of those that changed: (gain, rows, X0, V0, changed)."""
        rows = self.affected[p]
        X0, V0 = self.X[rows], self.V[rows]
        self.X[p, :, j:] = self.X[p, ::-1, j:].copy()
        self.propagate(self.desc[p])
        for c in self.children_of(p):
            kinds = self.kinds(c)
            path0, path1, gpath, _ = self.block(c, kinds)
            self.apply(c, path0, path1, gpath, kinds)
        gain, changed = self._gain(rows, X0, V0)
        return gain, rows, X0, V0, changed

    def _parent_swap_delta(self, p, j, suf_p_em, fin_lim):
        """(delta, ok): parent p's own transition + emission change from swapping X[p, :, j:]."""
        xp0, xp1 = self.X[p, 0], self.X[p, 1]
        x0_l, x1_l = int(xp0[j - 1]), int(xp1[j - 1])
        x0_r, x1_r = int(xp0[j]), int(xp1[j])
        before = (
            float(self.lstay[j - 1, x0_r] if x0_l == x0_r else self.lmove[j - 1, x0_r])
            + float(self.lstay[j - 1, x1_r] if x1_l == x1_r else self.lmove[j - 1, x1_r])
        )
        after = (
            float(self.lstay[j - 1, x1_r] if x0_l == x1_r else self.lmove[j - 1, x1_r])
            + float(self.lstay[j - 1, x0_r] if x1_l == x0_r else self.lmove[j - 1, x0_r])
        )
        if not (math.isfinite(before) and math.isfinite(after) and abs(before) < fin_lim and abs(after) < fin_lim):
            return 0.0, False
        dt = 0.0 if after == before else after - before
        de = float(suf_p_em[j]) if suf_p_em is not None else 0.0
        if not math.isfinite(de) or abs(de) >= fin_lim:
            return 0.0, False
        return dt + de, True

    def _parent_suffix_em_diff(self, p, fin_lim):
        """Suffix sum of E[p, x1, x0, b] - E[p, x0, x1, b] (None when E[p] is symmetric on p's path)."""
        b_idx = np.arange(self.B, dtype=np.int64)
        xp0, xp1 = self.X[p, 0], self.X[p, 1]
        e_orig = self.E[p, xp0, xp1, b_idx].astype(np.float64, copy=False)
        e_swap = self.E[p, xp1, xp0, b_idx].astype(np.float64, copy=False)
        if np.array_equal(e_orig, e_swap):
            return None
        if self.E.itemsize == 4:
            e_orig = np.where((e_orig <= -1e29) & np.isfinite(e_orig), IMPOSSIBLE_LOG_WEIGHT, e_orig)
            e_swap = np.where((e_swap <= -1e29) & np.isfinite(e_swap), IMPOSSIBLE_LOG_WEIGHT, e_swap)
        neq = e_orig != e_swap
        bad = neq & (
            ~np.isfinite(e_orig) | ~np.isfinite(e_swap) | (np.abs(e_orig) >= fin_lim) | (np.abs(e_swap) >= fin_lim)
        )
        diff = np.subtract(e_swap, e_orig, out=np.zeros_like(e_orig), where=neq & ~bad)
        suf = np.cumsum(diff[::-1])[::-1]
        if np.any(bad):
            # Prevent opposing sentinel terms (e.g. +1e300 and -1e300) from cancelling in the reverse cumsum.
            suf_bad = np.logical_or.accumulate(bad[::-1])[::-1]
            suf = np.where(suf_bad, np.nan, suf)
        return suf

    def _flip_edge_gain(self, p, j, tracks, suf_p_em, parity, fin_lim):
        """(gain, ok): exact local gain of swapping X[p, :, j:] and flipping copied child V[c, k, j:] only."""
        dp, dp_ok = self._parent_swap_delta(p, j, None, fin_lim)
        if not dp_ok:
            return 0.0, False
        if suf_p_em is not None:
            de = float(suf_p_em[j])
            if not math.isfinite(de) or abs(de) >= fin_lim:
                return 0.0, False
            dp += -de if parity else de
        V = self.V
        mstay, mmove = self.mstay, self.mmove
        dc = 0.0
        for c, k in tracks:
            v0 = int(V[c, k, j - 1])
            v1 = int(V[c, k, j])
            if v0 < 2 and v1 < 2:
                dc += float(mstay[j - 1] - mmove[j - 1]) if v0 != v1 else float(mmove[j - 1] - mstay[j - 1])
        gain = dp + dc
        if not math.isfinite(gain):
            return 0.0, False
        return float(gain), True

    def _pairing_homozygous_tail(self, p, tail, keep, margin):
        """Evaluate pairing edges strictly past parent p's last heterozygous bin in O(deg(p) * B)."""
        records, kept = [], []
        for t_idx, j in enumerate(tail):
            # X[p, :, j:] is homozygous: swapping p is a no-op, so every remaining tail edge matches identically.
            gain, rows, X0, V0, changed = self._pairing_move(p, j)
            if not len(changed):
                break
            record = (p, j, float(gain))
            records.append(record)
            if keep and t_idx < _PAIRING_EXACT_ACCEPT_CAP and gain > margin:
                kept.append(record)
            else:
                self._restore(rows, X0, V0, changed)
                for j_rest in tail[t_idx + 1 :]:
                    records.append((p, j_rest, float(gain)))
                break
        return records, kept

    def _pairing_flip_tail(
        self, p, remaining, keep, margin, last_het, fin_lim, *, children=None, mark=None, tol=0.0
    ):
        """O(deg(p) * B) strictly monotone fallback once exact per-parent re-solve caps are hit.

        Evaluates swapping X[p, :, j:] together with flipping V[c, k, j:] on every copied child track of p (leaving
        every descendant's labels X unchanged, so the exact change in J is local to edge j - 1 plus p's suffix
        emission symmetry difference). Applies accepted swaps in one O(deg(p) * B) cumulative-XOR pass.
        For disjoint parents, runs one batch ``pairing_child_scores`` over the remaining unaccepted edges to
        obtain exact child Viterbi gains; never clobbers clearly decided finite negative gains to ``0.0`` (D10-09),
        recording ``0.0`` for non-finite or within-tolerance undecided edges.
        With overlapping descendants the forced flip is only a feasible alternative.
        Its gain can prove improvement but cannot certify a rejected alternative.
        """
        records, kept = [], []
        if not remaining:
            return records, kept
        suf_p_em = self._parent_suffix_em_diff(p, fin_lim)
        tracks = [(int(t // 2), int(t % 2)) for t in self.child_tracks[p]]
        V = self.V
        parity = 0
        flip_edges: list[int] = []
        pending_idx: list[int] = []
        pending_j: list[int] = []
        for j in remaining:
            if j > last_het:
                continue
            gain, ok = self._flip_edge_gain(p, j, tracks, suf_p_em, parity, fin_lim)
            if not ok:
                pending_idx.append(len(records))
                pending_j.append(j)
                records.append((p, j, 0.0))
                continue
            if keep and gain > margin:
                record = (p, j, gain)
                records.append(record)
                kept.append(record)
                parity ^= 1
                flip_edges.append(j)
            else:
                pending_idx.append(len(records))
                pending_j.append(j)
                records.append((p, j, max(0.0, gain) if children is None else gain))
        if flip_edges:
            diff = np.zeros(self.B, dtype=np.int8)
            np.add.at(diff, flip_edges, 1)
            flip = (np.cumsum(diff) & 1).astype(np.bool_)
            x0_new = self.X[p, 1, flip].copy()
            self.X[p, 1, flip] = self.X[p, 0, flip]
            self.X[p, 0, flip] = x0_new
            for c, k in tracks:
                mask = flip & (V[c, k] < 2)
                V[c, k, mask] ^= 1
        if children is not None and pending_j:
            # One O(deg(p) * B * S^2) batch exact Viterbi delta pass over all unaccepted edges
            # after flip_edges are applied (never clobbers clearly decided negative gains to 0.0).
            if mark is None:
                mark = self._mark()
            pend_arr = np.asarray(pending_j, dtype=np.int64)
            deltas = np.zeros(len(pending_j), dtype=np.float64)
            ok_arr = np.ones(len(pending_j), dtype=np.bool_)
            for c in children:
                kinds = self.kinds(c)
                cur = self._current(c, kinds)
                d_c, ok_c = kernels.pairing_child_scores(
                    c,
                    kinds,
                    self.parents(c),
                    bool(self.par[c, 0] == p),
                    bool(self.par[c, 1] == p),
                    pend_arr,
                    self.E,
                    self.X,
                    self.V,
                    self.par,
                    self.desc[c],
                    self.child_tracks[c],
                    mark,
                    self.S,
                    self.lstay,
                    self.lmove,
                    self.mstay,
                    self.mmove,
                    self.ain,
                    self.astay,
                    self.bout,
                    self.init_copy,
                    self.init_bottom,
                    self.ldest,
                    cur[0],
                    cur[1],
                    self.bstay,
                )
                deltas += d_c
                ok_arr &= ok_c
            post_suf = self._parent_suffix_em_diff(p, fin_lim) if flip_edges else suf_p_em
            for u, (rec_pos, j) in enumerate(zip(pending_idx, pending_j, strict=True)):
                dp, dp_ok = self._parent_swap_delta(p, j, post_suf, fin_lim)
                use_est = bool(ok_arr[u]) and dp_ok
                gain_est = dp + float(deltas[u]) if use_est else float("nan")
                if not use_est or not math.isfinite(gain_est) or abs(gain_est + self.pairing_odds) <= tol:
                    records[rec_pos] = (p, j, 0.0)
                else:
                    records[rec_pos] = (p, j, float(gain_est))
        return records, kept

    def _pairing_move_overlap_only(self, p, j, overlap_children, ov_desc, ov_rows_with_p):
        """Evaluate exact gain of swapping X[p, :, j:] and re-solving only ``overlap_children``, then restore."""
        X0, V0 = self.X[ov_rows_with_p], self.V[ov_rows_with_p]
        self.X[p, :, j:] = self.X[p, ::-1, j:].copy()
        self.propagate(ov_desc)
        for c in overlap_children:
            kinds = self.kinds(c)
            path0, path1, gpath, _ = self.block(c, kinds)
            self.apply(c, path0, path1, gpath, kinds)
        gain, changed = self._gain(ov_rows_with_p, X0, V0)
        self._restore(ov_rows_with_p, X0, V0, changed)
        return float(gain), bool(len(changed))

    def _overlap_child_scores(self, p, overlap_children, rem_arr, mark, fin_lim, tol):
        """Exact O(|overlap| * B * G * S^2) batch gains for overlapping children via global-swap trajectory splicing.

        Computes the global-swap trajectory once on a copy of ``X, V``, then runs one forward-backward splice pass per
        overlapping child. Whenever an earlier overlapping child's optimal path deviates from its spliced path at edge
        ``j`` (or ties at bin ``j``), ``ok[j]`` is cleared so ``pairing_pass`` falls back to exact ``_pairing_move``
        only on that specific edge.
        """
        n_cands = len(rem_arr)
        deltas = np.zeros(n_cands, dtype=np.float64)
        ok = np.ones(n_cands, dtype=np.bool_)
        ov_rows_set: set[int] = set()
        for c in overlap_children:
            ov_rows_set.update(int(u) for u in self.affected[c])
        ov_rows = sorted(ov_rows_set)

        # Save original full arrays (or just affected[p] rows) and construct global-swap trajectory once.
        X_pre = self.X.copy()
        V_pre = self.V.copy()
        rows_p = self.affected[p]
        X_save, V_save = self.X[rows_p].copy(), self.V[rows_p].copy()
        try:
            # Step 0: global swap of p + propagate(desc[p]).
            self.X[p] = self.X[p, ::-1].copy()
            self.propagate(self.desc[p])
            # Exact emission change of ov_rows under Step 0 (propagate never changes any descendant transition term).
            b_idx = np.arange(self.B, dtype=np.int64)
            step0_diff = np.zeros(self.B, dtype=np.float64)
            step0_bad = np.zeros(self.B, dtype=np.bool_)
            for u in ov_rows:
                e0 = self.E[u, X_pre[u, 0], X_pre[u, 1], b_idx].astype(np.float64, copy=False)
                e1 = self.E[u, self.X[u, 0], self.X[u, 1], b_idx].astype(np.float64, copy=False)
                if self.E.itemsize == 4:
                    e0 = np.where((e0 <= -1e29) & np.isfinite(e0), IMPOSSIBLE_LOG_WEIGHT, e0)
                    e1 = np.where((e1 <= -1e29) & np.isfinite(e1), IMPOSSIBLE_LOG_WEIGHT, e1)
                neq = e0 != e1
                bad = neq & (~np.isfinite(e0) | ~np.isfinite(e1) | (np.abs(e0) >= fin_lim) | (np.abs(e1) >= fin_lim))
                step0_bad |= bad
                step0_diff += np.subtract(e1, e0, out=np.zeros_like(e0), where=neq & ~bad)
            suf_step0 = np.cumsum(step0_diff[::-1])[::-1]
            if np.any(step0_bad):
                suf_bad = np.logical_or.accumulate(step0_bad[::-1])[::-1]
                ok &= ~suf_bad[rem_arr]
            deltas += suf_step0[rem_arr]

            n_ov = len(overlap_children)
            empty_sw = np.zeros(0, dtype=np.int32)
            match_tol_cap = 0.5 * float(self.config.tie_quantum)
            ok_step0 = ok.copy()
            d_step0 = deltas.copy()
            # Keep first/second child artifacts when n_ov == 2 so local coalescent tracing can certify
            # edges where c0 only deviates from global_sw for a small window around j.
            pair_info: list[tuple] = []
            for idx_c, c in enumerate(overlap_children):
                kinds = self.kinds(c)
                # cur_pre from X_pre/V_pre (before Step 0) and cur_suf from self.X/self.V (before c runs).
                cur_pre = [
                    np.where(V_pre[c, k] < 2, V_pre[c, k], 2 + X_pre[c, k]).astype(np.int32)
                    if kinds[k] == 1
                    else X_pre[c, k].astype(np.int32)
                    for k in range(2)
                ]
                cur_suf = self._current(c, kinds)
                X_suf_i = self.X.copy()
                V_suf_i = self.V.copy()
                check_splice = idx_c < n_ov - 1
                if check_splice:
                    sw0, sw1, swg, _ = self.block(c, kinds)
                    # Advance global-swap trajectory for subsequent overlapping siblings.
                    self.apply(c, sw0, sw1, swg, kinds)
                else:
                    sw0 = sw1 = swg = empty_sw
                d_c, ok_c, sp_c = kernels.pairing_child_scores_splice(
                    c,
                    kinds,
                    self.parents(c),
                    rem_arr,
                    self.E,
                    X_pre,
                    V_pre,
                    X_suf_i,
                    V_suf_i,
                    self.par,
                    self.desc[c],
                    self.child_tracks[c],
                    mark,
                    self.S,
                    self.lstay,
                    self.lmove,
                    self.mstay,
                    self.mmove,
                    self.ain,
                    self.astay,
                    self.bout,
                    self.init_copy,
                    self.init_bottom,
                    self.ldest,
                    cur_pre[0],
                    cur_pre[1],
                    cur_suf[0],
                    cur_suf[1],
                    sw0,
                    sw1,
                    swg,
                    check_splice,
                    tol,
                    self.bstay,
                    match_tol_cap,
                )
                deltas += d_c
                ok &= ok_c
                if check_splice:
                    ok &= sp_c
                if n_ov == 2:
                    pair_info.append((c, kinds, cur_pre, cur_suf, X_suf_i, V_suf_i, sw0, sw1, swg, d_c, ok_c, sp_c))

            # Exact gauge-0 alternate splice + boundary-coalescent local resolution for 2 non-nested overlapping
            # siblings (e.g. inbred full/half sibs sharing grandchildren).
            if n_ov == 2:
                c0, k0, cp0, cs0, Xs0, Vs0, sw0_0, sw1_0, swg_0, d_c0, ok_c0, sp_c0 = pair_info[0]
                c1, k1, cp1, cs1, Xs1, Vs1, _, _, _, _, _, _ = pair_info[1]
                bad_mask = ok_step0 & ok_c0 & ~sp_c0
                n_bad = int(np.count_nonzero(bad_mask))
                nested = (c1 in set(int(u) for u in self.desc[c0])) or (c0 in set(int(u) for u in self.desc[c1]))
                if n_bad > 0 and not nested and len(self.child_tracks[c0]) > 0:
                    # Solve c0 on (Xs0, Vs0) constrained to pure gauge g=0 or g=1 (G=1 with full desc[c0]) and
                    # splice-check bad_cands against that exact trajectory using c0's full unconstrained G=2 DP.
                    empty_tracks = np.zeros(0, dtype=np.int64)
                    c0_tracks_g = [(int(t // 2), int(t % 2)) for t in self.child_tracks[c0]]
                    for g_target in (0, 1):
                        if n_bad == 0:
                            break
                        if g_target == 0 and not np.any(swg_0 == 1):
                            continue
                        if g_target == 1 and np.all(swg_0[1:] == 1):
                            continue
                        bad_pos_g = np.flatnonzero(bad_mask)
                        bad_cands_g = rem_arr[bad_pos_g]
                        self.X[rows_p] = Xs0[rows_p]
                        self.V[rows_p] = Vs0[rows_p]
                        if g_target == 1:
                            for ch, ck in c0_tracks_g:
                                v_tr = self.V[ch, ck]
                                m_tr = v_tr < 2
                                v_tr[m_tr] ^= 1
                        sw0_alt, sw1_alt, _, _ = kernels.block_viterbi(
                            c0, k0, self.parents(c0), self.E, self.X, self.V, self.par,
                            self.desc[c0], empty_tracks, mark, self.S,
                            self.lstay, self.lmove, self.mstay, self.mmove, self.ain, self.astay, self.bout,
                            self.init_copy, self.init_bottom, self.ldest, cs0[0], cs0[1],
                            self.config.tie_quantum, self.reverse, self.bstay,
                        )
                        swg_alt = np.full(self.B, g_target, dtype=np.int32)
                        d_c0_alt, ok_c0_alt, sp_c0_alt = kernels.pairing_child_scores_splice(
                            c0, k0, self.parents(c0), bad_cands_g, self.E, X_pre, V_pre, Xs0, Vs0,
                            self.par, self.desc[c0], self.child_tracks[c0], mark, self.S,
                            self.lstay, self.lmove, self.mstay, self.mmove, self.ain, self.astay, self.bout,
                            self.init_copy, self.init_bottom, self.ldest,
                            cp0[0], cp0[1], cs0[0], cs0[1], sw0_alt, sw1_alt, swg_alt, True, tol, self.bstay, match_tol_cap,
                        )
                        hit_local = ok_c0_alt & sp_c0_alt
                        if np.any(hit_local):
                            hit_idx = np.flatnonzero(hit_local)
                            hit_orig = bad_pos_g[hit_idx]
                            hit_cands = bad_cands_g[hit_idx]
                            if g_target == 1:
                                self.V[rows_p] = Vs0[rows_p]
                            self.apply(c0, sw0_alt, sw1_alt, swg_alt, k0)
                            cs1_alt = self._current(c1, k1)
                            d_c1_alt, ok_c1_alt, _ = kernels.pairing_child_scores_splice(
                                c1, k1, self.parents(c1), hit_cands, self.E, X_pre, V_pre, self.X, self.V,
                                self.par, self.desc[c1], self.child_tracks[c1], mark, self.S,
                                self.lstay, self.lmove, self.mstay, self.mmove, self.ain, self.astay, self.bout,
                                self.init_copy, self.init_bottom, self.ldest,
                                cp1[0], cp1[1], cs1_alt[0], cs1_alt[1], empty_sw, empty_sw, empty_sw, False, tol, self.bstay, match_tol_cap,
                            )
                            for hi in range(len(hit_orig)):
                                if ok_c1_alt[hi]:
                                    oi = int(hit_orig[hi])
                                    deltas[oi] = float(d_step0[oi]) + float(d_c0_alt[int(hit_idx[hi])]) + float(d_c1_alt[hi])
                                    ok[oi] = True
                                    bad_mask[oi] = False
                        n_bad = int(np.count_nonzero(bad_mask))
                n_st_max = self.S + 2
                table_bytes = self.B * 2 * n_st_max * n_st_max * 8
                if n_bad > 0 and not nested and table_bytes <= (32 << 20):
                    bad_pos = np.flatnonzero(bad_mask)
                    bad_cands = rem_arr[bad_pos]
                    fwd0, bwd0, _, tab_ok0 = kernels.overlap_tables(
                        c0, k0, self.parents(c0), self.E, X_pre, V_pre, Xs0, Vs0,
                        self.par, self.desc[c0], self.child_tracks[c0], mark, self.S,
                        self.lstay, self.lmove, self.mstay, self.mmove, self.ain, self.astay, self.bout,
                        self.init_copy, self.init_bottom, self.ldest, cp0[0], cp0[1], cs0[0], cs0[1], self.bstay,
                    )
                    if tab_ok0:
                        tr_ok, b_lo_arr, b_hi_arr, p0_out, p1_out, pg_out = kernels.overlap_trace_c0(
                            bad_cands, fwd0, bwd0, int(k0[0]), int(k0[1]), self.S,
                            V_pre, Vs0, self.child_tracks[c0],
                            self.lstay, self.lmove, self.mstay, self.mmove, self.ain, self.astay, self.bout,
                            self.ldest, self.bstay, cp0[0], cp0[1], sw0_0, sw1_0, swg_0, tol,
                        )
                        if np.any(tr_ok):
                            fwd1, bwd1, t_suf1, tab_ok1 = kernels.overlap_tables(
                                c1, k1, self.parents(c1), self.E, X_pre, V_pre, Xs1, Vs1,
                                self.par, self.desc[c1], self.child_tracks[c1], mark, self.S,
                                self.lstay, self.lmove, self.mstay, self.mmove, self.ain, self.astay, self.bout,
                                self.init_copy, self.init_bottom, self.ldest, cp1[0], cp1[1], cs1[0], cs1[1], self.bstay,
                            )
                            if tab_ok1:
                                X_work = Xs1.copy()
                                V_work = Vs1.copy()
                                c0_tracks = [(int(t // 2), int(t % 2)) for t in self.child_tracks[c0]]
                                c0_desc = [int(u) for u in self.desc[c0]]
                                c1_par = self.parents(c1)
                                for bi in range(n_bad):
                                    if not tr_ok[bi]:
                                        continue
                                    orig_ci = int(bad_pos[bi])
                                    j = int(bad_cands[bi])
                                    b_lo = int(b_lo_arr[bi])
                                    b_hi = int(b_hi_arr[bi])
                                    w = b_hi - b_lo
                                    # Build exact local (X_work, V_work) on [b_lo - 1, b_hi):
                                    # pre on [b_lo - 1, j), suf_0 on [j, b_hi), suf_1 at b_hi and beyond.
                                    if j > b_lo - 1:
                                        X_work[:, :, b_lo - 1 : j] = X_pre[:, :, b_lo - 1 : j]
                                        V_work[:, :, b_lo - 1 : j] = V_pre[:, :, b_lo - 1 : j]
                                    if b_hi > j:
                                        X_work[:, :, j:b_hi] = Xs0[:, :, j:b_hi]
                                        V_work[:, :, j:b_hi] = Vs0[:, :, j:b_hi]
                                    # Apply c0's traced path on [b_lo, b_hi) + propagate c0_desc on [b_lo, b_hi).
                                    if w > 0:
                                        sl = slice(b_lo, b_hi)
                                        p0_s = p0_out[bi, :w]
                                        p1_s = p1_out[bi, :w]
                                        pg_s = pg_out[bi, :w]
                                        for kk, pth in ((0, p0_s), (1, p1_s)):
                                            if k0[kk] == 1:
                                                pp = int(self.par[c0, kk])
                                                V_work[c0, kk, sl] = np.where(pth < 2, pth, 2).astype(np.int8)
                                                X_work[c0, kk, sl] = np.where(
                                                    pth >= 2, pth - 2,
                                                    np.where(pth == 1, X_work[pp, 1, sl], X_work[pp, 0, sl]),
                                                )
                                            else:
                                                X_work[c0, kk, sl] = pth
                                        if np.any(pg_s == 1):
                                            g_flip = pg_s == 1
                                            for ch, ck in c0_tracks:
                                                v_sl = V_work[ch, ck, sl]
                                                fl = g_flip & (v_sl < 2)
                                                V_work[ch, ck, sl] = np.where(fl, v_sl ^ 1, v_sl)
                                        for u in c0_desc:
                                            for kk in range(2):
                                                pp = int(self.par[u, kk])
                                                if pp < 0:
                                                    continue
                                                v_sl = V_work[u, kk, sl]
                                                src_sl = np.where(v_sl == 1, X_work[pp, 1, sl], X_work[pp, 0, sl])
                                                X_work[u, kk, sl] = np.where(v_sl < 2, src_sl, X_work[u, kk, sl])
                                    d_c1_loc, ok_loc = kernels.overlap_c1_local_delta(
                                        c1, k1, c1_par, j, b_lo, b_hi, self.E, X_work, V_work,
                                        self.par, self.desc[c1], self.child_tracks[c1], mark, self.S,
                                        self.lstay, self.lmove, self.mstay, self.mmove, self.ain, self.astay, self.bout,
                                        self.ldest, self.bstay, cp1[0], cp1[1], cs1[0], cs1[1],
                                        fwd1[b_lo - 1], bwd1[b_hi], float(t_suf1[b_hi]),
                                    )
                                    # Restore only the tiny mutated slice [b_lo - 1, b_hi) from (Xs1, Vs1).
                                    X_work[:, :, b_lo - 1 : b_hi] = Xs1[:, :, b_lo - 1 : b_hi]
                                    V_work[:, :, b_lo - 1 : b_hi] = Vs1[:, :, b_lo - 1 : b_hi]
                                    if ok_loc:
                                        deltas[orig_ci] = float(d_step0[orig_ci]) + float(d_c0[orig_ci]) + float(d_c1_loc)
                                        ok[orig_ci] = True
        finally:
            self.X[rows_p] = X_save
            self.V[rows_p] = V_save
        return deltas, ok

    def pairing_pass(self, keep=True):
        """One pass over pairing_candidates: each move is kept when it raises J by more than ``pairing_odds`` (and
        ``keep``), else undone. Records (p, j, gain) of every candidate in ``pairings``; returns the number kept. A move
        that leaves every label and chain as it was (the parent's swapped suffix is the same configuration, e.g. a
        homozygous pair on both sides) is no competing pairing and is not recorded."""
        margin = max(self.pairing_odds, self.config.gain_quantum)
        fin_lim = 1.0e100
        by_parent = {}
        for p, j in self.pairing_candidates():
            by_parent.setdefault(p, []).append(j)

        def evaluate(p):
            cands = by_parent[p]
            records, kept = [], []
            children = self.children_of(p)
            # block_viterbi can drift <= 2 * tie_quantum per stage (<= 6 * tie_quantum per bin) per child;
            # 8 * C * B * tie_quantum keeps a 2 * C * B * tie_quantum margin across C children.
            tol = max(1e-6, 8.0 * float(self.config.tie_quantum) * self.B * max(1, len(children)))
            disjoint = sum(len(self.affected[c]) for c in children) == len(self.desc[p])
            if len(cands) <= 2:
                for j in cands:
                    gain, rows, X0, V0, changed = self._pairing_move(p, j)
                    if not len(changed):
                        continue  # the same state: nothing to choose between
                    record = (p, j, float(gain))
                    records.append(record)
                    if keep and gain > margin:
                        kept.append(record)
                    else:
                        self._restore(rows, X0, V0, changed)
                return p, (records, kept)

            if disjoint:
                disjoint_children = children
                overlap_children: list[int] = []
                ov_desc = np.empty(0, dtype=np.int64)
                ov_rows_with_p = np.empty(0, dtype=np.int64)
            else:
                row_counts: dict[int, int] = {}
                for c in children:
                    for u in self.affected[c]:
                        ui = int(u)
                        row_counts[ui] = row_counts.get(ui, 0) + 1
                disjoint_children = [c for c in children if all(row_counts[int(u)] == 1 for u in self.affected[c])]
                overlap_children = [c for c in children if any(row_counts[int(u)] > 1 for u in self.affected[c])]
                ov_set: set[int] = set()
                for c in overlap_children:
                    ov_set.update(int(u) for u in self.affected[c])
                ov_desc = np.asarray([int(u) for u in self.desc[p] if int(u) in ov_set], dtype=np.int64)
                ov_rows_with_p = np.asarray([p, *ov_desc], dtype=np.int64)

            het_idx = np.flatnonzero(self.X[p, 0] != self.X[p, 1])
            last_het = int(het_idx[-1]) if len(het_idx) else -1
            split = 0
            while split < len(cands) and cands[split] <= last_het:
                split += 1
            active = cands[:split]
            tail = cands[split:]

            pos = 0
            accepts = 0
            rechecks = 0
            tracks = None
            mark = self._mark()
            while pos < len(active):
                rem = active[pos:]
                if accepts >= _PAIRING_EXACT_ACCEPT_CAP:
                    t_rec, t_kept = self._pairing_flip_tail(
                        p, rem, keep, margin, last_het, fin_lim,
                        children=children if disjoint else None, mark=mark, tol=tol,
                    )
                    records.extend(t_rec)
                    kept.extend(t_kept)
                    break
                if len(rem) <= 2:
                    for j in rem:
                        gain, rows, X0, V0, changed = self._pairing_move(p, j)
                        if not len(changed):
                            continue
                        record = (p, j, float(gain))
                        records.append(record)
                        if keep and gain > margin:
                            kept.append(record)
                            accepts += 1
                        else:
                            self._restore(rows, X0, V0, changed)
                    break
                rem_arr = np.asarray(rem, dtype=np.int64)
                deltas_disj = np.zeros(len(rem), dtype=np.float64)
                ok_disj = np.ones(len(rem), dtype=np.bool_)
                for c in disjoint_children:
                    kinds = self.kinds(c)
                    cur = self._current(c, kinds)
                    d_c, ok_c = kernels.pairing_child_scores(
                        c,
                        kinds,
                        self.parents(c),
                        bool(self.par[c, 0] == p),
                        bool(self.par[c, 1] == p),
                        rem_arr,
                        self.E,
                        self.X,
                        self.V,
                        self.par,
                        self.desc[c],
                        self.child_tracks[c],
                        mark,
                        self.S,
                        self.lstay,
                        self.lmove,
                        self.mstay,
                        self.mmove,
                        self.ain,
                        self.astay,
                        self.bout,
                        self.init_copy,
                        self.init_bottom,
                        self.ldest,
                        cur[0],
                        cur[1],
                        self.bstay,
                    )
                    deltas_disj += d_c
                    ok_disj &= ok_c
                if overlap_children:
                    d_ov, ok_ov = self._overlap_child_scores(p, overlap_children, rem_arr, mark, fin_lim, tol)
                    deltas = deltas_disj + d_ov
                    ok = ok_disj & ok_ov
                else:
                    deltas = deltas_disj
                    ok = ok_disj
                suf_p_em = self._parent_suffix_em_diff(p, fin_lim)
                accepted_here = False
                for idx, j in enumerate(rem):
                    dp, dp_ok = self._parent_swap_delta(p, j, suf_p_em, fin_lim)
                    use_est = bool(ok[idx]) and dp_ok
                    gain_est = dp + float(deltas[idx]) if use_est else float("nan")
                    bad_est = not use_est or not math.isfinite(gain_est)
                    above_band = keep and not bad_est and gain_est > margin + tol
                    in_band = (not bad_est and not above_band) and (
                        (keep and gain_est > margin - tol)
                        or abs(gain_est - margin) <= tol
                        or abs(gain_est + self.pairing_odds) <= tol
                    )
                    if bad_est or above_band or in_band:
                        if overlap_children:
                            # Overlap families match base455's _PAIRING_INBRED_EXACT_CAP (32) and fall back
                            # to _pairing_flip_tail beyond it (never clobbering decided edges to hint=0.0).
                            if rechecks >= _PAIRING_INBRED_EXACT_CAP:
                                t_rec, t_kept = self._pairing_flip_tail(
                                    p, rem[idx:], keep, margin, last_het, fin_lim
                                )
                                records.extend(t_rec)
                                kept.extend(t_kept)
                                accepted_here = False
                                break
                            if disjoint_children and bad_est and bool(ok_disj[idx]):
                                # Overlap splice deviated while disjoint children are already certified in batch:
                                # re-solve only the overlapping subset to avoid re-solving all disjoint children.
                                ov_gain, ov_changed = self._pairing_move_overlap_only(
                                    p, j, overlap_children, ov_desc, ov_rows_with_p
                                )
                                comb_gain = ov_gain + float(deltas_disj[idx])
                                comb_ok = math.isfinite(comb_gain)
                                comb_decided = (
                                    comb_ok
                                    and not (keep and comb_gain > margin - tol)
                                    and abs(comb_gain - margin) > tol
                                    and abs(comb_gain + self.pairing_odds) > tol
                                )
                                if comb_decided:
                                    rechecks += 1
                                    if ov_changed or abs(float(deltas_disj[idx])) > 0.0:
                                        records.append((p, j, comb_gain))
                                    continue
                        elif rechecks >= _PAIRING_EXACT_RECHECK_CAP:
                            # Record 0.0 only for genuinely undecided edges (bad_est or within +/-tol of
                            # -pairing_odds); never clobber clearly decided gains (D10-09).
                            hint = 0.0 if (bad_est or abs(gain_est + self.pairing_odds) <= tol) else float(gain_est)
                            if keep and (bad_est or gain_est > margin - tol):
                                if tracks is None:
                                    tracks = [(int(t // 2), int(t % 2)) for t in self.child_tracks[p]]
                                f_gain, f_ok = self._flip_edge_gain(p, j, tracks, suf_p_em, 0, fin_lim)
                                if f_ok and f_gain > margin:
                                    t_rec, t_kept = self._pairing_flip_tail(
                                        p,
                                        rem[idx:],
                                        keep,
                                        margin,
                                        last_het,
                                        fin_lim,
                                        children=children,
                                        mark=mark,
                                        tol=tol,
                                    )
                                    records.extend(t_rec)
                                    kept.extend(t_kept)
                                    break
                                if f_ok and f_gain > hint:
                                    hint = f_gain
                            records.append((p, j, hint))
                            continue
                        charged = bad_est or in_band
                        if charged:
                            rechecks += 1
                        gain, rows, X0, V0, changed = self._pairing_move(p, j)
                        if len(changed):
                            record = (p, j, float(gain))
                            records.append(record)
                            if keep and gain > margin:
                                kept.append(record)
                                accepts += 1
                                pos += idx + 1
                                accepted_here = True
                                break
                            self._restore(rows, X0, V0, changed)
                        if not charged:
                            rechecks += 1
                    else:
                        # j <= last_het guarantees X[p] itself changes under the suffix swap.
                        records.append((p, j, float(gain_est)))
                if not accepted_here:
                    break

            h_rec, h_kept = self._pairing_homozygous_tail(p, tail, keep, margin)
            records.extend(h_rec)
            kept.extend(h_kept)
            return p, (records, kept)

        # Each move can update only the parent's affected rows. Re-solving its children
        # reads those rows and their parents, the same conflict bounds as a sweep block.
        # Different edges of one parent still depend on the earlier accepted moves.
        results = {}
        if self.map_work is not None and len(by_parent) > 1:
            for wave in self._waves(by_parent):
                results.update(self._concurrent(evaluate, wave))
        else:
            results.update(map(evaluate, by_parent))
        self.pairings = []
        kept_count = 0
        for p in by_parent:
            records, kept = results[p]
            self.pairings.extend(records)
            self.pairing_moves.extend(kept)
            kept_count += len(kept)
        return kept_count

    def ambiguous_pairings(self):
        """(p, j) of the final state whose other pairing is within ``pairing_odds`` of J: not decided by the data."""
        result = []
        for p, j, gain in self.pairings:
            ambiguous = not (gain <= -self.pairing_odds)
            if ambiguous:
                result.append((p, j))
        return result



    @property
    def theta_m(self) -> np.ndarray:
        """Per-edge meiosis switch probabilities recovered from ``mmove = log(theta_m)`` (FP10 junctions)."""
        return np.exp(self.mmove)


__all__ = ["LabelModel", "pedigree_depths"]
