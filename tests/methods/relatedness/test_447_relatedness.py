"""Regression tests for v4.47.0 science/{relatedness,evidence}/ fixes (I47-02)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse.linalg import ArpackNoConvergence

from haplotype_reconstruction.science.evidence.quality import sample_quality
from haplotype_reconstruction.science.evidence.quality.parameters import SampleQualityParameters
from haplotype_reconstruction.science.relatedness import ancestry, partition, run, search
from haplotype_reconstruction.science.relatedness.class_kernels import FAMILY, FAMILY_FAMILY, FAMILY_SAMPLE, SAMPLE
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from tests.methods.relatedness import _builders as RB


def _sylvester_hadamard(order_pow: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(order_pow):
        h = np.block([[h, h], [h, -h]])
    return h


def _build_hadamard_g2():
    """T2-39 repro from T2_ADV_UPSTREAM.md: n = 256, 104 sites with dominant H[:, 4..5] and large-norm H[:, 6..9]."""
    H = _sylvester_hadamard(8)  # 256 x 256
    n, m = 256, 104
    g = np.zeros((n, m, 3), dtype=np.float64)
    for j in range(50):
        pos = H[:, 4] > 0
        g[pos, j] = (0.3, 0.7, 0.0)
        g[~pos, j] = (0.0, 0.7, 0.3)
    for j in range(50, 100):
        pos = H[:, 5] > 0
        g[pos, j] = (0.29, 0.71, 0.0)
        g[~pos, j] = (0.0, 0.71, 0.29)
    for k, j in enumerate(range(100, 104)):
        pos = H[:, 6 + k] > 0
        g[pos, j] = (1.0, 0.0, 0.0)
        g[~pos, j] = (0.0, 0.0, 1.0)
    return H, g


def test_t2_39_hadamard_block_subspace_and_spectral_starts_rescue(monkeypatch):
    H, g = _build_hadamard_g2()
    n, m = g.shape[:2]
    obs = np.ones((n, m), dtype=bool)
    weight = obs.astype(np.float64)
    calls = np.full(n, float(m), dtype=np.float64)
    unobs = np.zeros(n, dtype=bool)
    active = ~unobs

    # Centered expected-dosage matrix matching ancestry._spectral_starts.
    d = g[..., 1] + 2.0 * g[..., 2]
    c = d - d.mean(axis=0, keepdims=True)
    scale = float(m)
    het = g[..., 1].mean(axis=1)
    diag = np.einsum("ij,ij->i", c, c) / scale
    trace = float(diag.sum())
    d_max = float(diag.max())
    top_cols = np.arange(100, 104, dtype=np.int64)
    # Analytical eigenvalues: d - 1 has amplitude 0.3 on H[:, 4] (50 sites) and 0.29 on H[:, 5] (50 sites).
    expected_vals = np.array([50.0 * 0.29**2 * n / scale, 50.0 * 0.3**2 * n / scale], dtype=np.float64)

    max_eigh_dim = 0
    orig_eigh = np.linalg.eigh

    def spy_eigh(a, *args, **kwargs):
        nonlocal max_eigh_dim
        max_eigh_dim = max(max_eigh_dim, int(np.asarray(a).shape[0]))
        return orig_eigh(a, *args, **kwargs)

    monkeypatch.setattr(ancestry.np.linalg, "eigh", spy_eigh)

    # 1. Direct _block_subspace_top2 with seed_vecs=None (top_cols are exact subdominant eigenvectors).
    vals_none, vecs_none = ancestry._block_subspace_top2(
        c, scale, active, het, diag, d_max, trace, top_cols, seed_vecs=None
    )
    # Iterative subspace tolerance is 1e-10; compare well above float64 ULP drift.
    assert_allclose(vals_none, expected_vals, rtol=1e-9, atol=1e-10)
    assert abs(float(np.corrcoef(vecs_none[:, 1], H[:, 4])[0, 1])) >= 1.0 - 1e-9
    assert abs(float(np.corrcoef(vecs_none[:, 0], H[:, 5])[0, 1])) >= 1.0 - 1e-9
    assert max_eigh_dim <= 18

    # 2. Direct _block_subspace_top2 with trapped exact subdominant seed_vecs=[H[:, 7], H[:, 6]] / 16.
    max_eigh_dim = 0
    trapped = np.column_stack((H[:, 7], H[:, 6])) / 16.0
    vals_trap, vecs_trap = ancestry._block_subspace_top2(
        c, scale, active, het, diag, d_max, trace, top_cols, seed_vecs=trapped
    )
    assert_allclose(vals_trap, expected_vals, rtol=1e-9, atol=1e-10)
    assert abs(float(np.corrcoef(vecs_trap[:, 1], H[:, 4])[0, 1])) >= 1.0 - 1e-9
    assert abs(float(np.corrcoef(vecs_trap[:, 0], H[:, 5])[0, 1])) >= 1.0 - 1e-9
    assert max_eigh_dim <= 18

    # 3. Also guard when alt (H[:, 1]) itself is an exact subdominant eigenvector.
    g_alt = g.copy()
    pos1 = H[:, 1] > 0
    g_alt[pos1, 100] = (1.0, 0.0, 0.0)
    g_alt[~pos1, 100] = (0.0, 0.0, 1.0)
    d_alt = g_alt[..., 1] + 2.0 * g_alt[..., 2]
    c_alt = d_alt - d_alt.mean(axis=0, keepdims=True)
    diag_alt = np.einsum("ij,ij->i", c_alt, c_alt) / scale
    vals_alt, _ = ancestry._block_subspace_top2(
        c_alt, scale, active, het, diag_alt, float(diag_alt.max()), float(diag_alt.sum()), top_cols, seed_vecs=trapped
    )
    assert_allclose(vals_alt, expected_vals, rtol=1e-9, atol=1e-10)

    # 4. End-to-end _spectral_starts under ArpackNoConvergence fallback (seed_vecs=None).
    def fail_eigsh(*_a, **_kw):
        raise ArpackNoConvergence("forced", np.empty(0), np.empty((n, 0)))

    monkeypatch.setattr(ancestry, "eigsh", fail_eigsh)
    inits_fail, _ = ancestry._spectral_starts(g, obs, weight, calls, unobs, 3)
    assert abs(float(np.corrcoef(inits_fail[0][:, 0], H[:, 4])[0, 1])) >= 1.0 - 1e-9
    assert abs(float(np.corrcoef(inits_fail[2][:, 0], H[:, 5])[0, 1])) >= 1.0 - 1e-9

    # 5. End-to-end _spectral_starts under trapped eigsh rescue.
    sub_val = float(n) / scale

    def trapped_eigsh(*_a, **_kw):
        return np.array([sub_val, sub_val], dtype=np.float64), trapped.copy()

    monkeypatch.setattr(ancestry, "eigsh", trapped_eigsh)
    inits_rescue, _ = ancestry._spectral_starts(g, obs, weight, calls, unobs, 3)
    assert abs(float(np.corrcoef(inits_rescue[0][:, 0], H[:, 4])[0, 1])) >= 1.0 - 1e-9
    assert abs(float(np.corrcoef(inits_rescue[2][:, 0], H[:, 5])[0, 1])) >= 1.0 - 1e-9


def test_t2_40_thin_svd_collinear_tiny_leading_column():
    n = 100
    e0 = np.zeros(n, dtype=np.float64)
    e1 = np.zeros(n, dtype=np.float64)
    e0[0] = 1.0
    e1[1] = 1.0
    q_axis = ancestry._orthonormalize_cols(np.column_stack((1e-16 * e0, e0, e1)))
    assert q_axis.shape == (n, 2)
    # Orthonormal basis spans both e0 and e1 to machine precision.
    assert_allclose(np.linalg.norm(q_axis.T @ e0), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(np.linalg.norm(q_axis.T @ e1), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(q_axis.T @ q_axis, np.eye(2), rtol=1e-9, atol=1e-10)

    rng = np.random.default_rng(44702)
    u_raw, _ = np.linalg.qr(rng.standard_normal((n, 2)))
    u1, u2 = u_raw[:, 0], u_raw[:, 1]
    c = np.column_stack((10.0 * u1, u2))
    basis = np.column_stack((1e-16 * u1, u1, u2))
    vals, vecs = ancestry._rayleigh_ritz_top2(c, 1.0, basis)
    assert_allclose(vals, np.array([1.0, 100.0]), rtol=1e-9, atol=1e-10)
    assert abs(float(vecs[:, 1] @ u1)) >= 1.0 - 1e-9
    assert abs(float(vecs[:, 0] @ u2)) >= 1.0 - 1e-9

    # Column scaling and column permutation invariance.
    q_scaled = ancestry._orthonormalize_cols(np.column_stack((1e-16 * u1, 10.0 * u1, u2)))
    assert q_scaled.shape == (n, 2)
    assert_allclose(np.linalg.norm(q_scaled.T @ u1), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(np.linalg.norm(q_scaled.T @ u2), 1.0, rtol=1e-9, atol=1e-10)

    # Empty and all-zero degenerate inputs.
    assert ancestry._orthonormalize_cols(np.empty((n, 0), dtype=np.float64)).shape == (n, 0)
    assert ancestry._orthonormalize_cols(np.zeros((n, 4), dtype=np.float64)).shape == (n, 0)


def test_key_order_invariants_and_widening():
    rng = np.random.default_rng(44703)
    for bits in (2, 62):
        ko = search._KeyOrder(bits=bits)
        seen: dict[tuple[int, ...], search._KeyTag] = {}
        sequences = (
            [(i,) for i in range(60)],
            [(100 - i,) for i in range(60)],
            [(0,) * 20 + (i,) for i in range(40)],
            [tuple(rng.integers(0, 5, size=6).tolist()) for _ in range(150)],
        )
        for seq in sequences:
            for key in seq:
                tag = ko.tag(key)
                if key in seen:
                    assert tag is seen[key]
                else:
                    seen[key] = tag
            ordered = sorted(seen.items(), key=lambda kv: kv[0])
            for a, b in zip(ordered, ordered[1:], strict=False):
                assert a[1].order < b[1].order


def test_act27_agglomerate_loop_tied_clones_parity_and_scaling():
    class _DummyPart:
        def __init__(self, n: int, ranks: np.ndarray, tol: float):
            self.N = n
            self.parameters = SimpleNamespace(gain_tolerance=tol)
            self.threads = 1
            self.members = [[i] for i in range(n)]
            self.ranks = ranks
            self.merges: list[tuple[int, int]] = []

        def live(self):
            return [i for i in range(self.N) if self.members[i]]

        def key(self, f: int):
            return (tuple(sorted((int(self.ranks[c]) for c in self.members[f]), reverse=True)), (-1, -1))

        def pair_key(self, f: int, g: int):
            return tuple(sorted((self.key(f), self.key(g)), reverse=True))

        def merge(self, f: int, g: int, _parents):
            self.merges.append((f, g))
            self.members[f] = self.members[f] + self.members[g]
            self.members[g] = []

    def ref_loop(part, gain, upd):
        tol = part.parameters.gain_tolerance
        while True:
            maximum = max((gain.maximum(f) for f in part.live()), default=-np.inf)
            if maximum <= tol:
                break
            bound = maximum - tol
            tied = []
            for r in part.live():
                row = gain.row(r)
                tied.extend((int(r), int(r + 1 + c)) for c in np.flatnonzero((row > tol) & (row >= bound)))
            f, g = tied[0] if len(tied) == 1 else max(tied, key=lambda pair: part.pair_key(*pair))
            part.merge(f, g, np.array([-1, -1]))
            gain.row(g)[:] = -np.inf
            if g > 0:
                gain.put(np.arange(g, dtype=np.int64), g, -np.inf)
            others = np.asarray([h for h in part.live() if h != f], dtype=np.int64)
            if not len(others):
                break
            low, high = np.minimum(others, f), np.maximum(others, f)
            upd(f, others, low, high)

    rng = np.random.default_rng(44704)
    for seed in range(4):
        n = 40
        ranks = np.zeros(n, dtype=np.int64)
        ranks[n // 2 :] = rng.integers(0, 3, size=n - n // 2)
        vals = rng.choice([5.0, 5.0 - 5e-7, 5.0 + 5e-7, -np.inf], size=n * (n - 1) // 2, p=[0.4, 0.25, 0.25, 0.1])
        gr, gn = search._PairGains(n), search._PairGains(n)
        gr.values[:] = vals
        gn.values[:] = vals
        pr, pn = _DummyPart(n, ranks, 1e-6), _DummyPart(n, ranks, 1e-6)

        def make_upd(g_obj, s0=seed):
            step = [0]

            def upd(_f, others, low, high):
                rl = np.random.default_rng(7000 * s0 + step[0])
                step[0] += 1
                g_obj.put(low, high, rl.choice([5.0, 5.0 - 4e-7, 5.0 + 4e-7, -np.inf], size=len(others)))

            return upd

        ref_loop(pr, gr, make_upd(gr))
        search._agglomerate_loop(pn, gn, make_upd(gn))
        assert pn.merges == pr.merges

    # Scaling check: N = 220 all-cloned fully tied plateau stays sub-second with O(1) tag comparisons.
    n_big = 220
    gb = search._PairGains(n_big)
    gb.values[:] = 3.0
    pb = _DummyPart(n_big, np.zeros(n_big, dtype=np.int64), 1e-6)
    t0 = time.perf_counter()
    search._agglomerate_loop(pb, gb, lambda f, o, lo, hi: gb.put(lo, hi, np.full(len(o), 3.0)))
    assert len(pb.merges) == n_big - 1
    assert time.perf_counter() - t0 < 5.0


def _ref_moves_brute(part):
    N = part.N
    tol = part.parameters.gain_tolerance
    classed = part.class_prior is not None
    changed = 0
    for _ in range(N):
        live = part.live()
        part.sync_estimates(live)
        part.sync_leave(part.everyone)
        leave = part.leave
        estimate = part.estimate[live].T.copy()
        excluded = part.of[:, None] == live[None, :]
        for j, g in enumerate(live.tolist()):
            if (part.slots[g] >= 0).any():
                blk = part.blocked(g)
                if blk:
                    excluded[list(blk), j] = True
        estimate[excluded] = -np.inf
        finite = estimate[np.isfinite(estimate)]
        error = (
            0.0
            if classed
            else part.screen_error(
                2 * float(np.abs(part.ll[live]).max())
                + float(np.abs(part.solo).max())
                + (float(np.abs(finite).max()) if len(finite) else 0.0)
            )
        )
        low = np.maximum(part.solo, (estimate - error).max(axis=1))
        upper = leave + np.maximum(part.solo, (estimate + error).max(axis=1))
        lower = leave + low - tol
        candidates = np.flatnonzero((upper >= float(lower.max()) - tol) & (upper > tol))
        if not len(candidates):
            break
        rows, cols = np.nonzero(estimate[candidates] + error >= (low[candidates] - tol)[:, None])
        part.sync_pairs(live[cols], candidates[rows])
        gains = np.full((len(candidates), len(live)), -np.inf)
        gains[rows, cols] = part.join[live[cols], candidates[rows]]
        family_keys = [part.key(int(g)) for g in live.tolist()]
        key_rank = {key: i for i, key in enumerate(sorted(set(family_keys)))}
        keys = np.asarray([key_rank[key] for key in family_keys], dtype=np.int64)
        solo = part.solo[candidates]
        best = np.maximum(gains.max(axis=1, initial=-np.inf), solo)
        prefer_alone = solo >= best - tol
        tied = gains >= (best - tol)[:, None]
        pick = np.where(tied, keys[None, :], -1).argmax(axis=1)
        target = np.where(prefer_alone, -1, live[pick])
        gain = leave[candidates] + np.where(target >= 0, gains[np.arange(len(candidates)), pick], solo)
        eligible = np.where(gain > tol, gain, -np.inf)
        if not np.isfinite(eligible).any():
            break
        j = search._top(eligible, part.evidence_rank[candidates], tol)
        c, g = int(candidates[j]), int(target[j])
        if g < 0:
            fresh = part.leave_gain(c) + part.solo[c]
        else:
            u, v = part.slots[g]
            fresh = (
                part.leave_gain(c)
                + (
                    part.joined(g, c)
                    if classed
                    else search.family_loglik_parallel(
                        part.S[g], part.C[c], 1.0, part.law(u), part.law(v), 0, part.M
                    )
                )
                - part.ll[g]
            )
        if not fresh > tol or (g >= 0 and c in part.blocked(g)):
            continue
        part.move(c, g)
        changed += 1
    return changed


class _SyntheticMovePartition:
    """Minimal exact-contract partition mock for fast deterministic _moves parity, pop-count, and DAG tests."""

    def __init__(self, n: int, *, tol: float = 1e-6, screen_margin: float = 0.3, screen_rounding: float = 0.0, classed: bool = False):
        self.N = n
        self.M = 1
        self.threads = 1
        self.parameters = SimpleNamespace(gain_tolerance=tol)
        self.class_prior = object() if classed else None
        self._screen_margin = screen_margin
        self._screen_rounding = screen_rounding
        self.members: list[list[int]] = [[] for _ in range(n)]
        self.slots = np.full((n, 2), -1, dtype=np.int64)
        self.of = np.full(n, -1, dtype=np.int64)
        self.free = list(range(n - 1, -1, -1))
        self.ll = np.zeros(n, dtype=np.float64)
        self.solo = np.full(n, -1000.0, dtype=np.float64)
        self.leave = np.zeros(n, dtype=np.float64)
        self.estimate = np.full((n, n), -np.inf, dtype=np.float64)
        self.join = np.full((n, n), -np.inf, dtype=np.float64)
        self.evidence_rank = np.arange(n, dtype=np.int64)
        self.everyone = np.arange(n, dtype=np.int64)
        self.S = [None] * n
        self.C = [None] * n
        self.version = np.zeros(n, dtype=np.int64)
        self.sync_pair_calls = 0
        self.sync_pair_entries = 0
        self.max_screen_mag = 0.0
        self.move_log: list[tuple[int, int]] = []
        self._children: dict[int, list[int]] = {}
        self.row_fn = lambda g: (np.full(self.N, -1000.05), np.full(self.N, -1000.05))
        self.leave_fn = lambda s: 1000.01 if len(self.members[int(self.of[s])]) > 1 else 1000.0

    def rebuild_children(self):
        ch: dict[int, list[int]] = {}
        for g in range(self.N):
            if not self.members[g]:
                continue
            for p in self.slots[g]:
                if p >= 0:
                    ch.setdefault(int(p), []).append(g)
        self._children = ch

    def _children_map(self):
        return self._children

    def add_family(self, mems, slots=(-1, -1), ll=-100.0):
        f = self.free.pop()
        self.members[f] = sorted(mems, key=lambda c: -int(self.evidence_rank[c]))
        self.slots[f] = slots
        self.ll[f] = ll
        for c in mems:
            self.of[c] = f
        self.version[f] += 1
        self.rebuild_children()
        return f

    def live(self):
        return np.asarray([f for f in range(self.N) if self.members[f]], dtype=np.int64)

    def key(self, f: int):
        return (
            tuple(sorted((int(self.evidence_rank[c]) for c in self.members[f]), reverse=True)),
            tuple(sorted((int(self.evidence_rank[p]) if p >= 0 else -1 for p in self.slots[f]), reverse=True)),
        )

    def ancestors(self, x: int):
        seen, stack = set(), [int(x)]
        while stack:
            for p in self.slots[int(self.of[stack.pop()])]:
                if p >= 0 and int(p) not in seen:
                    seen.add(int(p))
                    stack.append(int(p))
        return seen

    def blocked(self, g: int):
        out = set()
        for p in self.slots[g]:
            if p >= 0:
                out.add(int(p))
                out |= self.ancestors(int(p))
        return out

    def blocked_for(self, c: int):
        out: set[int] = set()
        stack = [int(c)]
        seen = {int(c)}
        while stack:
            x = stack.pop()
            for g in self._children.get(x, ()):
                if g not in out:
                    out.add(g)
                    for m in self.members[g]:
                        if m not in seen:
                            seen.add(m)
                            stack.append(m)
        return out

    def screen_error(self, mag):
        m = float(mag)
        if m > self.max_screen_mag:
            self.max_screen_mag = m
        return 0.0 if self.class_prior is not None else self._screen_margin + self._screen_rounding * m

    def sync_estimates(self, rows):
        for g in np.asarray(rows, dtype=np.int64).tolist():
            est, jn = self.row_fn(g)
            self.estimate[g] = est
            if self.class_prior is not None:
                self.join[g] = jn

    def sync_pairs(self, families, samples):
        fams = np.asarray(families, dtype=np.int64).tolist()
        samps = np.asarray(samples, dtype=np.int64).tolist()
        self.sync_pair_calls += 1
        self.sync_pair_entries += len(fams)
        for g, s in zip(fams, samps, strict=True):
            _, jn = self.row_fn(g)
            self.join[g, s] = jn[s]

    def sync_leave(self, samples):
        for s in np.asarray(samples, dtype=np.int64).tolist():
            self.leave[s] = self.leave_fn(s)

    def leave_gain(self, c: int):
        return float(self.leave_fn(c))

    def joined(self, g: int, c: int):
        _, jn = self.row_fn(g)
        return float(self.ll[g] + jn[c])

    def law(self, p: int):
        return p

    def move(self, c: int, g: int):
        self.move_log.append((int(c), int(g)))
        f = int(self.of[c])
        self.members[f].remove(c)
        if self.members[f]:
            self.version[f] += 1
        else:
            self.slots[f] = -1
            self.ll[f] = 0.0
            self.free.append(f)
            self.version[f] += 1
        if g < 0:
            dst = self.free.pop()
            self.members[dst] = [c]
            self.slots[dst] = -1
            self.ll[dst] = -100.0
            self.of[c] = dst
            self.version[dst] += 1
        else:
            dst = int(g)
            self.members[dst].append(c)
            self.members[dst].sort(key=lambda x: -int(self.evidence_rank[x]))
            self.of[c] = dst
            self.version[dst] += 1
        self.rebuild_children()
        return dst


def test_act26_moves_parity_pop_count_and_blocked_max(monkeypatch):
    # 1. A05-N1 trigger: N/2 pairs splitting to singletons while all unrelated estimates lie inside screen error band.
    def run_trigger(n: int, *, use_ref: bool = False):
        p = _SyntheticMovePartition(n, screen_margin=0.3)
        for i in range(0, n, 2):
            p.add_family([i, i + 1])
        pops = [0]
        orig_pop = search.heapq.heappop

        def count_pop(h):
            pops[0] += 1
            return orig_pop(h)

        with monkeypatch.context() as mp:
            mp.setattr(search.heapq, "heappop", count_pop)
            changed = _ref_moves_brute(p) if use_ref else search._moves(p)
        return changed, p.move_log, pops[0], p.sync_pair_entries

    c_ref, log_ref, _, _ = run_trigger(40, use_ref=True)
    c_new, log_new, _, _ = run_trigger(40, use_ref=False)
    assert c_new == c_ref == 20
    assert log_new == log_ref

    c80, _, pops80, entries80 = run_trigger(80)
    c160, _, pops160, entries160 = run_trigger(160)
    assert c80 == 40 and c160 == 80
    # Strict O(N^2) transitions: doubling N gives ~4x (not ~8x cubic) and stays well under 6 * N^2.
    assert pops160 <= 6 * 160 * 160
    assert pops160 / max(1, pops80) < 5.0
    assert entries160 <= 6 * 160 * 160

    # 2. T2-48: huge finite estimate on a blocked sample must be excluded from fam_max_abs / screen_error.
    pb = _SyntheticMovePartition(12, screen_margin=0.1, screen_rounding=1e-12)
    for i in range(6):
        pb.add_family([i])
    f_child = pb.add_family([6, 7], slots=(0, -1))
    pb.add_family([8, 9], slots=(6, -1))
    pb.add_family([10, 11])
    base_est = np.full(12, -1000.05)

    def row_with_huge_blocked(g: int):
        est = base_est.copy()
        if g == f_child:
            est[0] = 1e18  # sample 0 is a direct parent of f_child -> blocked!
        elif g in pb.blocked_for(6):
            est[0] = 1e18  # sample 0 is a grandparent -> blocked!
        return est, est.copy()

    pb.row_fn = row_with_huge_blocked
    search._moves(pb)
    assert pb.max_screen_mag < 1e6

    # 3. Randomized oscillating tie-band parity vs brute force (both 1-source and 2-source, with clones).
    for classed in (False, True):
        for seed in range(6):
            rng = np.random.default_rng(44710 + 100 * int(classed) + seed)
            n = 20
            # Build deterministic pair-table keyed by (frozenset(members), tuple(slots)) so both instances match.
            cache: dict[tuple[frozenset[int], tuple[int, int]], tuple[np.ndarray, np.ndarray]] = {}
            lcache: dict[tuple[int, frozenset[int]], float] = {}
            ranks = np.zeros(n, dtype=np.int64) if seed % 3 == 0 else rng.integers(0, 6, size=n)

            def make_part():
                pt = _SyntheticMovePartition(n, tol=1e-6, screen_margin=0.0 if classed else 0.5, classed=classed)
                pt.evidence_rank = ranks.copy()
                pt.solo = (
                    np.full(n, -10.0)
                    if seed == 0
                    else np.random.default_rng(800 + seed).choice([-10.0, -10.0 - 5e-7, -10.5], size=n)
                )

                def rfn(g: int):
                    sig = (frozenset(pt.members[g]), (int(pt.slots[g, 0]), int(pt.slots[g, 1])))
                    if sig not in cache:
                        rl = np.random.default_rng(hash((seed, tuple(sorted(sig[0])), sig[1])) & 0xFFFFFFFF)
                        jn = rl.choice([-10.0, -10.0 + 4e-7, -10.0 - 4e-7, -9.8, -10.4, -np.inf], size=n)
                        noise = np.zeros(n) if classed else rl.uniform(-0.2, 0.2, size=n)
                        est = np.where(np.isfinite(jn), jn + noise, -np.inf)
                        cache[sig] = (est, jn)
                    return cache[sig]

                def lfn(s: int):
                    f = int(pt.of[s])
                    sig = (int(s), frozenset(pt.members[f]))
                    if sig not in lcache:
                        rl = np.random.default_rng(hash((seed, 99, sig[0], tuple(sorted(sig[1])))) & 0xFFFFFFFF)
                        lcache[sig] = float(rl.choice([10.0, 10.01, 10.01 + 3e-7, 9.5]))
                    return lcache[sig]

                pt.row_fn = rfn
                pt.leave_fn = lfn
                perm = np.random.default_rng(900 + seed).permutation(n)
                fams = [pt.add_family(chunk.tolist()) for chunk in np.array_split(perm, 6)]
                if seed >= 3:
                    # Attach acyclic parent slots in topological family order so blocked masks, deferred screen/exact
                    # unblocking, and fam_max_dirty invalidation are exercised alongside tie-band transitions.
                    rs = np.random.default_rng(1200 + seed)
                    for fi_idx in range(1, len(fams)):
                        cand_p = [m for prev in fams[:fi_idx] for m in pt.members[prev]]
                        p0 = int(rs.choice(cand_p)) if rs.random() < 0.7 else -1
                        p1 = int(rs.choice(cand_p)) if rs.random() < 0.4 else -1
                        if p1 == p0:
                            p1 = -1
                        pt.slots[fams[fi_idx]] = (p0, p1)
                    pt.rebuild_children()
                return pt

            pr, pn = make_part(), make_part()
            # Keep family_loglik_parallel consistent with pt.join for 1-source fresh rescore.
            if not classed:
                orig_fll = search.family_loglik_parallel

                def make_mock_fll(pt):
                    # Store family/sample indices in S/C so mock fresh lookup knows (g, c).
                    pt.S = list(range(n))
                    pt.C = list(range(n))

                    def mock_fll(g_idx, c_idx, _sgn, _lu, _lv, _lo, _hi):
                        _, jn = pt.row_fn(g_idx)
                        return float(pt.ll[g_idx] + jn[c_idx])

                    return mock_fll

                with monkeypatch.context() as mp:
                    mp.setattr(search, "family_loglik_parallel", make_mock_fll(pr))
                    cr = _ref_moves_brute(pr)
                with monkeypatch.context() as mp:
                    mp.setattr(search, "family_loglik_parallel", make_mock_fll(pn))
                    cn = search._moves(pn)
                assert orig_fll is search.family_loglik_parallel
            else:
                cr = _ref_moves_brute(pr)
                cn = search._moves(pn)
            assert cn == cr, (classed, seed)
            assert pn.move_log == pr.move_log, (classed, seed)


def test_act27_moves_deep_pedigree_parity_and_no_unneeded_repush(monkeypatch):
    def build_deep(depth: int):
        # Chain 0 -> 1 -> ... -> depth - 1 (each in its own singleton family with parent slot (i - 1, -1)),
        # plus an unparented extra family holding [depth, depth + 1, ...] and a parented pair.
        n = depth + 4
        pt = _SyntheticMovePartition(n, tol=1e-6, screen_margin=0.0, classed=True)
        pt.solo = np.full(n, -10.0)
        f_root = pt.add_family([0])
        for i in range(1, depth):
            pt.add_family([i], slots=(i - 1, -1))
        # Put depth..depth+1 in an extra family whose parent is 0 (so moving an internal node to it keeps 0, drops 1..i-1).
        f_alt = pt.add_family([depth, depth + 1], slots=(0, -1))
        # Put depth+2 in a family with parent 1, and depth+3 unparented.
        f_alt2 = pt.add_family([depth + 2], slots=(1, -1))
        pt.add_family([depth + 3])
        # Give high join gain for early ancestors into deep descendants (all blocked!) to populate deferred_exact_mask.
        def rfn(g: int):
            jn = np.full(n, -12.0)
            # Ancestors 0..depth-2 strongly want to join every family (will be deferred when blocked).
            jn[:depth] = -5.0
            # Node depth // 2 prefers joining f_alt (drops parents 1..depth//2-1, keeps 0).
            if g == f_alt:
                jn[depth // 2] = -2.0
            # Node depth // 2 + 1 prefers joining f_alt2 (drops 2..depth//2, keeps 0, 1).
            if g == f_alt2:
                jn[depth // 2 + 1] = -3.0
            return jn, jn

        pt.row_fn = rfn
        pt.leave_fn = lambda s: 10.0 if s in (depth // 2, depth // 2 + 1) else 10.0
        _ = f_root
        return pt

    pr, pn = build_deep(24), build_deep(24)
    assert search._moves(pn) == _ref_moves_brute(pr)
    assert pn.move_log == pr.move_log

    # Parent-adding-only move (removed_mask == 0): must NOT re-push any deferred entries.
    def build_add_only(depth: int):
        n = depth + 2
        pt = _SyntheticMovePartition(n, tol=1e-6, screen_margin=0.0, classed=True)
        pt.solo = np.full(n, -10.0)
        # Founders 0..3; node 4 has parent 0; chain 5..depth-1 under 4; node depth in family with parents (0, 1).
        for i in range(4):
            pt.add_family([i])
        pt.add_family([4], slots=(0, -1))
        for i in range(5, depth):
            pt.add_family([i], slots=(i - 1, -1))
        f_both = pt.add_family([depth], slots=(0, 1))
        pt.add_family([depth + 1])

        def rfn(g: int):
            jn = np.full(n, -12.0)
            jn[:4] = -5.0  # blocked from all descendants of 4
            if g == f_both:
                jn[4] = -1.0  # moves 4 from parent {0} to {0, 1}: removed_mask == 0!
            return jn, jn

        pt.row_fn = rfn
        pt.leave_fn = lambda _s: 10.0
        return pt

    pa_r, pa_n = build_add_only(24), build_add_only(24)
    assert search._moves(pa_n) == _ref_moves_brute(pa_r)
    assert pa_n.move_log == pa_r.move_log

    # Make an independent move fire first so screen_heap/exact_heap are active when 4 performs the parent-adding move,
    # and check that deferred ancestor entries for 0 are NOT re-pushed when 4 moves from {0} to {0, 1}.
    def build_add_only_after_warmup(depth: int):
        n = depth + 4
        pt = _SyntheticMovePartition(n, tol=1e-6, screen_margin=0.0, classed=True)
        pt.solo = np.full(n, -10.0)
        for i in range(4):
            pt.add_family([i])
        pt.add_family([4], slots=(0, -1))
        for i in range(5, depth):
            pt.add_family([i], slots=(i - 1, -1))
        f_both = pt.add_family([depth], slots=(0, 1))
        f_warm_src = pt.add_family([depth + 1, depth + 2])
        f_warm_dst = pt.add_family([depth + 3])

        def rfn(g: int):
            jn = np.full(n, -12.0)
            jn[0] = -1.0  # blocked from 4 and all descendants 5..depth-1 (gets deferred on heap pass)
            jn[depth + 1] = -12.0
            if g == f_warm_dst:
                jn[depth + 1] = 5.0  # runs on move 0 so heaps are initialized before 4 moves
            if g == f_both:
                jn[4] = 2.0  # runs on move 1: moves 4 from {0} to {0, 1} (removed_mask == 0)
            return jn, jn

        pt.row_fn = rfn
        pt.leave_fn = lambda _s: 10.0
        _ = f_warm_src
        return pt, f_both

    pw_r, _ = build_add_only_after_warmup(30)
    pw_n, f_both = build_add_only_after_warmup(30)
    pushed_fams: list[int] = []
    orig_push = search.heapq.heappush

    def spy_push(h, item):
        pushed_fams.append(int(item[1]))
        return orig_push(h, item)

    with monkeypatch.context() as mp:
        mp.setattr(search.heapq, "heappush", spy_push)
        cw_n = search._moves(pw_n)
    cw_r = _ref_moves_brute(pw_r)
    assert cw_n == cw_r
    assert pw_n.move_log == pw_r.move_log
    # Only f_both (the dirty destination family of 4) should be pushed for 4's move; none of the 25 descendant
    # chain families 5..29 may be re-pushed from deferred_exact_mask.
    desc_fams = pw_n.blocked_for(4)
    assert len(desc_fams) >= 20
    assert not (set(pushed_fams) & desc_fams)

    # Larger depth=120 completes fast without recursion error or cubic blowup.
    pb = build_deep(120)
    t0 = time.perf_counter()
    search._moves(pb)
    assert time.perf_counter() - t0 < 3.0


def test_act34_assign_parents_and_merge_one_tied_parity(monkeypatch):
    # 1. _merge_one excludes entries <= tol even when max(full) - tol < entry <= tol, and breaks exact pair_key ties
    #    by larger gain then smaller index (matching _ranked(...)[0]).
    rng = np.random.default_rng(44734)
    _, gl, obs, p = RB.simulate([None] * 6, 40, rng, error=0.02)
    # Make samples 0..1 and 2..3 exact clones so families share identical pair_key.
    gl[1] = gl[0]
    obs[1] = obs[0]
    gl[3] = gl[2]
    obs[3] = obs[2]
    C, logpi, logpost = RB.terms(gl, obs, p)
    tol = 1e-3
    params = FamilyParameters(gain_tolerance=tol)

    def run_merge(out_table, use_ref: bool):
        pt = partition._Partition(C.copy(), logpi.copy(), logpost.copy(), params)
        for i in range(6):
            pt.new_family([i])

        def mock_merge_gains(_S, _ll, rows_m, _par, _lp, _lpost, _tol, out):
            for idx, (f, g) in enumerate(rows_m.tolist()):
                out[idx] = out_table.get((f, g), (-1.0, np.nan))

        with monkeypatch.context() as mp:
            mp.setattr(search, "merge_gains", mock_merge_gains)
            if use_ref:
                live = pt.live()
                rows_list = [(int(live[a]), int(live[b])) for a in range(len(live)) for b in range(a + 1, len(live))]
                offers = []
                for t_i, pair in enumerate(rows_list):
                    v0, v1 = out_table.get(pair, (-1.0, np.nan))
                    val = v0 if (np.isnan(v1) or v0 > v1) else -np.inf
                    if val > tol:
                        offers.append((float(val), t_i))
                if not offers:
                    return None
                _, win_t = search._ranked(offers, tolerance=tol, key=lambda o: pt.pair_key(*rows_list[o[1]]))[0]
                return rows_list[win_t]
            before = {f: tuple(pt.members[f]) for f in pt.live().tolist()}
            res = search._merge_one(pt)
            if not res:
                return None
            after = {f: tuple(pt.members[f]) for f in pt.live().tolist()}
            gone = next(iter(set(before) - set(after)))
            grown = next(f for f in after if len(after[f]) == 2)
            return (grown, gone)

    # Case A: max is 1.5 * tol on a low-key pair; high-key pair sits at 0.8 * tol (must be excluded!).
    table_a = {(0, 1): (1.5 * tol, np.nan), (4, 5): (0.8 * tol, np.nan)}
    assert run_merge(table_a, False) == run_merge(table_a, True) == (0, 1)

    # Case B: exact pair_key tie across (0, 2) and (1, 3) (all clones of same rank) with slightly different gains.
    # Larger gain (1, 3) must win, matching _ranked(...)[0].
    table_b = {(0, 2): (2.0 * tol, np.nan), (1, 3): (2.5 * tol, np.nan)}
    assert run_merge(table_b, False) == run_merge(table_b, True) == (1, 3)

    # Case C: exact pair_key AND exact gain tie -> smaller index (0, 2) wins.
    table_c = {(0, 2): (2.0 * tol, np.nan), (1, 3): (2.0 * tol, np.nan)}
    assert run_merge(table_c, False) == run_merge(table_c, True) == (0, 2)

    # 2. _assign_parents with cloned samples (identical family_key tuples) matches pre-ranked tuple sorting.
    pt_r = partition._Partition(C.copy(), logpi.copy(), logpost.copy(), params)
    pt_n = partition._Partition(C.copy(), logpi.copy(), logpost.copy(), params)
    for pt in (pt_r, pt_n):
        pt.new_family([0, 2])
        pt.new_family([1, 3])
        pt.new_family([4])
        pt.new_family([5])
    # Run _assign_parents and compare against tuple-key _ranked ordering directly on the same offers.
    live_ids = [int(f) for f in pt_n.live()]
    assert pt_n.key(live_ids[0]) == pt_n.key(live_ids[1])
    search._assign_parents(pt_n, penalty=-1e9)
    assert pt_n.acyclic()
    # Verify pre-rank reproduces exact tuple-key ordering on randomized tied offers.
    sample_offers = [(1.0 - 1e-4 * (i % 3), live_ids[i % 4], 0, i % 6, False) for i in range(24)]
    fk = {f: pt_r.key(f) for f in live_ids}
    ordered_fams = sorted(live_ids, key=lambda f: fk[f])
    fr: dict[int, int] = {}
    rk = 0
    for i, f in enumerate(ordered_fams):
        if i and fk[f] != fk[ordered_fams[i - 1]]:
            rk += 1
        fr[f] = rk
    by_tuple = search._ranked(sample_offers, tolerance=tol, key=lambda o: (pt_r.evidence_rank[o[3]], fk[o[1]]))
    by_int = search._ranked(sample_offers, tolerance=tol, key=lambda o: (pt_r.evidence_rank[o[3]], fr[o[1]]))
    assert by_int == by_tuple


def test_act35_held_and_batched_class_values_half_sib_parity(monkeypatch):
    rng = np.random.default_rng(44735)
    n, m, n_cls, n_types = 10, 12, 6, 3
    G = len(ancestry.CONFIGURATIONS)
    C = rng.normal(-2.0, 0.5, size=(n, m, ancestry.PACKED_PAIR_COUNT))
    logpi = np.log(RB.hardy_weinberg(rng.uniform(0.2, 0.8, size=m)))
    raw_lp = rng.uniform(0.05, 1.0, size=(n, m, G))
    logpost = np.log(raw_lp / raw_lp.sum(axis=2, keepdims=True))
    raw_cp = rng.uniform(0.05, 1.0, size=(n_cls, m, G))
    class_prior = np.log(raw_cp / raw_cp.sum(axis=2, keepdims=True))
    comp_table = rng.normal(0.0, 0.2, size=(1, n, n_types, n_types))
    class_type = np.arange(n_cls, dtype=np.int64) % n_types
    sample_type = rng.integers(0, n_types, size=n, dtype=np.int64)
    composition = (comp_table, class_type, sample_type)

    def make_part(batch: int):
        pt = partition._Partition(
            C.copy(), logpi.copy(), logpost.copy(),
            FamilyParameters(pair_batch=batch),
            class_prior=class_prior.copy(),
            composition=composition,
        )
        for grp in ([0, 1], [2, 3, 4], [5], [6, 7], [8, 9]):
            pt.new_family(grp)
        pt.slots[0] = (5, -1)
        pt.slots[3] = (8, 9)
        return pt

    ref_pt = make_part(100_000)

    # 1. _held parity vs np.unique reference across all 4 kinds, empty, single, and duplicate indices.
    def ref_held(pt, kind, fam, oth, sign, row):
        tab = pt.composition[row]
        if kind == SAMPLE:
            return tab[fam]
        fams, idx = np.unique(fam, return_inverse=True)
        out = np.stack([tab[pt.members[f]].sum(axis=0) for f in fams])[idx.reshape(-1)]
        if kind == FAMILY_SAMPLE:
            out = out + sign * tab[oth]
        elif kind == FAMILY_FAMILY:
            fams2, idx2 = np.unique(oth, return_inverse=True)
            out = out + np.stack([tab[pt.members[g]].sum(axis=0) for g in fams2])[idx2.reshape(-1)]
        return out

    assert ref_pt._held(FAMILY, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 1.0, 0).shape == (0, n_types, n_types)
    for fam, oth, sign in (
        (np.array([0]), np.array([2]), 1.0),
        (np.array([0, 4, 0, 2, 4, 1]), np.array([1, 0, 4, 3, 2, 1]), -1.0),
        (np.array([2, 2, 2]), np.array([2, 2, 2]), 1.0),
    ):
        for kind in (SAMPLE, FAMILY, FAMILY_SAMPLE, FAMILY_FAMILY):
            got = ref_pt._held(kind, fam, oth, sign, 0)
            exp = ref_held(ref_pt, kind, fam, oth, sign, 0)
            # Identical sums over members; compare well above float64 ULP drift.
            assert_allclose(got, exp, rtol=1e-9, atol=1e-10)

    # 2. class_values, class_half_sib_gains, and sync_estimates parity across pair_batch = 1, 3, 7, 100_000.
    fam_idx = rng.integers(0, 5, size=23, dtype=np.int64)
    oth_fam = rng.integers(0, 5, size=23, dtype=np.int64)
    oth_smp = rng.integers(0, n, size=23, dtype=np.int64)
    fam_ro = fam_idx.copy()
    fam_ro.flags.writeable = False
    slots_23 = np.stack([np.where(rng.random(23) < 0.3, 0, -1), np.where(rng.random(23) < 0.2, 5, -1)], axis=1)

    ref_ff = ref_pt.class_values(FAMILY_FAMILY, fam_idx, oth_fam, slots=slots_23)
    ref_fs = ref_pt.class_values(FAMILY_SAMPLE, fam_idx, oth_smp, sign=-1.0, slots=(-1, -1))
    ref_hs = ref_pt.class_half_sib_gains(fam_idx, oth_fam)
    ref_pt.sync_estimates(ref_pt.live())

    orig_cft = partition.class_family_tasks
    orig_chs = partition.class_half_sib_tasks
    for batch in (1, 3, 7):
        max_seen = [0]

        def spy_cft(*args, _orig=orig_cft):
            max_seen[0] = max(max_seen[0], int(args[-1].shape[0]))
            return _orig(*args)

        def spy_chs(*args, _orig=orig_chs):
            max_seen[0] = max(max_seen[0], int(args[-1].shape[0]))
            return _orig(*args)

        pt = make_part(batch)
        with monkeypatch.context() as mp:
            mp.setattr(partition, "class_family_tasks", spy_cft)
            mp.setattr(partition, "class_half_sib_tasks", spy_chs)
            got_ff = pt.class_values(FAMILY_FAMILY, fam_ro, oth_fam, slots=slots_23)
            got_fs = pt.class_values(FAMILY_SAMPLE, fam_ro, oth_smp, sign=-1.0, slots=(-1, -1))
            got_hs = pt.class_half_sib_gains(fam_ro, oth_fam)
            pt.sync_estimates(pt.live())
        assert max_seen[0] <= batch
        assert_allclose(got_ff, ref_ff, rtol=1e-9, atol=1e-10)
        assert_allclose(got_fs, ref_fs, rtol=1e-9, atol=1e-10)
        assert_allclose(got_hs, ref_hs, rtol=1e-9, atol=1e-10)
        assert_allclose(pt.estimate[:5], ref_pt.estimate[:5], rtol=1e-9, atol=1e-10)


def test_act36_publish_families_counting_sort_parity():
    rng = np.random.default_rng(44736)
    for n_fam, pairs in (
        (0, np.empty((0, 2), dtype=np.int64)),
        (5, np.empty((0, 2), dtype=np.int64)),
        (5, np.array([[3, 1]], dtype=np.int64)),
        (8, np.array([[4, 2], [2, 4], [0, 7], [4, 2], [1, 3], [0, 1]], dtype=np.int64)),
        (20, rng.integers(0, 20, size=(120, 2), dtype=np.int64)),
    ):
        a = np.sort(pairs, axis=1)
        got = run._counting_sort_pairs(a, n_fam)
        exp = np.lexsort((a[:, 1], a[:, 0])) if len(a) else np.arange(0, dtype=np.int64)
        assert_array_equal(got, exp)

    # Dense N = 200 reversed half-sib pairs via publish_families.
    n_fam = 200
    members = tuple(np.array([n_fam - 1 - i], dtype=np.int64) for i in range(n_fam))
    u, v = np.triu_indices(n_fam, k=1)
    perm = rng.permutation(len(u))
    half_sib = np.stack([u[perm], v[perm]], axis=1).astype(np.int64)
    gains = rng.uniform(5.0, 20.0, size=len(u))
    ft = run.FamilyTerms(
        sample_ids=tuple(f"s{i}" for i in range(n_fam)),
        contigs=("c1",),
        child=np.zeros((n_fam, 4, 9)),
        log_prior=np.zeros((4, 3)),
        log_posterior=np.zeros((n_fam, 4, 3)),
        ranges=((0, 4),),
        chromosome_sites=(4,),
        weights=(1.0,),
    )
    ff = search.FamilyFit(
        members=members,
        parents=np.full((n_fam, 2), -1, dtype=np.int64),
        member_support=np.ones(n_fam),
        parent_support=np.full((n_fam, 2), np.nan),
        half_sib=half_sib,
        half_sib_gain=gains,
        loglik=0.0,
        sweeps=1,
        converged=True,
    )
    pub = run.publish_families(ft, ff)
    order = np.asarray(sorted(range(n_fam), key=lambda f: int(members[f][0])), dtype=np.int64)
    remap = np.empty(n_fam, dtype=np.int64)
    remap[order] = np.arange(n_fam, dtype=np.int64)
    links = np.sort(remap[half_sib], axis=1)
    ref_rows = np.lexsort((links[:, 1], links[:, 0]))
    assert_array_equal(pub.half_sib, links[ref_rows])
    # Exact permutation of stored input floats (unchanged by construction).
    assert_array_equal(pub.half_sib_gain, gains[ref_rows])


def test_sample_quality_mergesort_and_striped_unresolved_reach_parity(monkeypatch):
    rng = np.random.default_rng(44737)
    n_samples, n_sites = 9, 45
    dep = rng.integers(0, 18, size=(n_samples, n_sites), dtype=np.int32)
    alt = np.zeros_like(dep)
    for s in range(n_samples):
        for j in range(n_sites):
            if dep[s, j] > 0:
                alt[s, j] = rng.binomial(int(dep[s, j]), 0.03 if s < 7 else 0.15)
    # Plant a contributing 50/50 allele tie (1 REF vs 1 ALT), a 2-carrier site, a 3-carrier site, and an all-zero site.
    dep[:, 5] = 0
    alt[:, 5] = 0
    dep[0, 5] = 2
    alt[0, 5] = 1
    dep[:, 10] = 20
    alt[:, 10] = 0
    alt[:2, 10] = 10
    dep[:, 15] = 20
    alt[:, 15] = 0
    alt[:3, 15] = 10
    dep[:, 20] = 0
    alt[:, 20] = 0
    counts = np.stack([dep - alt, alt], axis=2).astype(np.int32)
    positions = np.cumsum(rng.integers(0, 50, size=n_sites, dtype=np.int64)) + 100  # includes duplicate positions (0 step)
    passing = np.ones(n_sites, dtype=bool)
    passing[[2, 17, 33]] = False
    params = SampleQualityParameters(artefact_regions=4, minimum_samples=4)

    orig_weigh = sample_quality._Collector._weigh
    for top_edge in (int(positions[-1]) * 2, int(np.iinfo(np.int64).max)):
        edges = np.array([0, 40, 200, top_edge], dtype=np.int64)
        phi = np.array([0.4, 0.15, 0.05], dtype=np.float64)
        rs = SimpleNamespace(applied_tail=None, range_bp=top_edge, consumer_curve=lambda e=edges, p=phi, r=top_edge: (e, p, r))
        for mask_pass in (passing, np.ones(n_sites, dtype=bool)):
            for rev in (False, True):
                with monkeypatch.context() as mp:
                    mp.setattr(sample_quality, "_SAMPLE_STRIP_TRIGGER", 10**12)
                    ref = sample_quality.assess_counts(
                        counts, positions, mask_pass, 0.5, 0.01, params, read_sharing=rs, chunk_sites=7, reverse=rev
                    )
                weigh_calls = [0]

                def spy_weigh(self, *args, **kwargs):
                    weigh_calls[0] += 1
                    return orig_weigh(self, *args, **kwargs)

                with monkeypatch.context() as mp:
                    mp.setattr(sample_quality, "_SAMPLE_STRIP_TRIGGER", 0)
                    mp.setattr(sample_quality, "_SAMPLE_STRIP_BUDGET", 2 * n_sites)
                    mp.setattr(sample_quality._Collector, "_weigh", spy_weigh)
                    got = sample_quality.assess_counts(
                        counts, positions, mask_pass, 0.5, 0.01, params, read_sharing=rs, chunk_sites=7, reverse=rev
                    )
                assert weigh_calls[0] >= 4
                assert ref.applied
                assert got.applied == ref.applied
                assert got.passing_sites == ref.passing_sites
                assert_array_equal(got.flagged, ref.flagged)
                assert_array_equal(got.observed_cells, ref.observed_cells)
                assert_array_equal(got.eligible_cells, ref.eligible_cells)
                assert_array_equal(got.minor_cells, ref.minor_cells)
                assert_array_equal(got.near_private_cells, ref.near_private_cells)
                assert got.tie_events == ref.tie_events
                assert got.segments == ref.segments
                # Exact same per-sample sorted positions and binned weights; compare well above float64 ULP drift.
                assert_allclose(got.eligible_windows, ref.eligible_windows, rtol=1e-9, atol=1e-10)
                assert_allclose(got.lrt, ref.lrt, rtol=1e-9, atol=1e-10, equal_nan=True)
                assert_allclose(
                    got.detection_limit_same_population,
                    ref.detection_limit_same_population,
                    rtol=1e-9,
                    atol=1e-10,
                    equal_nan=True,
                )
