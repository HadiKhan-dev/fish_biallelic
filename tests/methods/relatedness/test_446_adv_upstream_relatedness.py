"""Regression tests for ADV_UPSTREAM fixes in relatedness (ancestry, search, rate) and shared.reads."""

from __future__ import annotations

import time
import types

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse.linalg import ArpackNoConvergence

from haplotype_reconstruction.science.relatedness import ancestry, rate, search
from haplotype_reconstruction.science.shared import reads
from haplotype_reconstruction.science.painting.parameters import ReadStateParameters


def _build_invariant_subspace_input():
    """ADV_UPSTREAM repro: N = 100 split into halves A, B where v0 = 1 + het + diag/d_max lies strictly in V_+."""
    half = 50
    n = 2 * half
    rng = np.random.default_rng(44693)
    # 50 sites S1: A=0, B=2; 50 sites S2: A=2, B=0 -> u1 = (+1, -1)/10 orthogonal to V_+.
    # 40 sites S3: identical genotypes on A_i and B_i spanning distinct non-zero eigenvalues in V_+.
    m_sep = 100
    m_sym = 40
    m = m_sep + m_sym
    g = np.zeros((n, m, 3), dtype=np.float64)
    g[:half, :50, 0] = 1.0
    g[half:, :50, 2] = 1.0
    g[:half, 50:100, 2] = 1.0
    g[half:, 50:100, 0] = 1.0
    # Soft dosages in [0, 2] with A_i == B_i and varying het across i.
    p_sym = rng.uniform(0.1, 0.9, size=(half, m_sym))
    g_sym = np.stack([(1.0 - p_sym) ** 2, 2.0 * p_sym * (1.0 - p_sym), p_sym ** 2], axis=-1)
    g[:half, m_sep:, :] = g_sym
    g[half:, m_sep:, :] = g_sym
    obs = np.ones((n, m), dtype=bool)
    w = obs.astype(np.float64)
    calls = np.full(n, float(m), dtype=np.float64)
    unobs = np.zeros(n, dtype=bool)
    return g, obs, w, calls, unobs


def test_spectral_starts_escapes_invariant_subspace_and_avoids_large_eigh(monkeypatch):
    g, obs, w, calls, unobs = _build_invariant_subspace_input()
    max_eigh_dim = 0
    orig_eigh = np.linalg.eigh

    def spy_eigh(a, *args, **kwargs):
        nonlocal max_eigh_dim
        max_eigh_dim = max(max_eigh_dim, int(np.asarray(a).shape[0]))
        return orig_eigh(a, *args, **kwargs)

    monkeypatch.setattr(ancestry.np.linalg, "eigh", spy_eigh)
    inits, _ = ancestry._spectral_starts(g, obs, w, calls, unobs, 3)
    # Must never call O(N^3) eigh on the N=100 Gram matrix (only tiny <= 18 projected Rayleigh-Ritz matrices).
    assert max_eigh_dim <= 18
    # Leading start must separate the two exact halves A (0..49) and B (50..99).
    q_a = inits[0][:50, 2]
    q_b = inits[0][50:, 2]
    assert abs(float(q_a.mean() - q_b.mean())) > 0.7
    assert_allclose(q_a, q_a[0], rtol=1e-6, atol=1e-6)
    assert_allclose(q_b, q_b[0], rtol=1e-6, atol=1e-6)

    # Also test when eigsh raises ArpackNoConvergence: block subspace fallback stays O(N M) (no large eigh).
    max_eigh_dim = 0

    def fail_eigsh(*_a, **_kw):
        raise ArpackNoConvergence("forced", np.empty(0), np.empty((g.shape[0], 0)))

    monkeypatch.setattr(ancestry, "eigsh", fail_eigsh)
    inits_fb, _ = ancestry._spectral_starts(g, obs, w, calls, unobs, 3)
    assert max_eigh_dim <= 18
    q_a_fb = inits_fb[0][:50, 2]
    q_b_fb = inits_fb[0][50:, 2]
    assert abs(float(q_a_fb.mean() - q_b_fb.mean())) > 0.7

    # Also verify fallback finds u1 on a spectrum where trace/rank_bound does NOT catch missing u1.
    monkeypatch.undo()
    rng = np.random.default_rng(44694)
    n2, m2 = 80, 120
    p2 = rng.uniform(0.15, 0.85, size=(n2, m2))
    p2[:40, :15] = 0.05
    p2[40:, :15] = 0.95
    g2 = np.stack([(1.0 - p2) ** 2, 2.0 * p2 * (1.0 - p2), p2 ** 2], axis=-1)
    obs2 = np.ones((n2, m2), dtype=bool)
    w2 = obs2.astype(np.float64)
    ref_inits, _ = ancestry._spectral_starts(g2, obs2, w2, np.full(n2, float(m2)), np.zeros(n2, bool), 3)
    monkeypatch.setattr(ancestry, "eigsh", fail_eigsh)
    fb_inits, _ = ancestry._spectral_starts(g2, obs2, w2, np.full(n2, float(m2)), np.zeros(n2, bool), 3)
    # Iterative subspace tolerance 1e-10; compare shares within 1e-5.
    assert_allclose(fb_inits[0], ref_inits[0], rtol=1e-5, atol=1e-5)


def test_agglomerate_loop_oscillating_plateau_parity_and_scaling():
    class _DummyPart:
        def __init__(self, n: int, ranks: np.ndarray, tol: float):
            self.N = n
            self.parameters = types.SimpleNamespace(gain_tolerance=tol)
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

    def run_oscillating(n: int, runner):
        # Plateau at v = 10 over indices 0..m-1; use a pair_key where merged (size >= 2) families sort below
        # singletons so each v = 100 pair created by update_merged sits behind the entire v = 10 plateau in pair_key
        # order (exposing O(N^3 log N) bouncing/duplication in the prior two-heap split while staying O(N^2 log N) now).
        class _OscPart(_DummyPart):
            def key(self, f: int):
                mem = self.members[f]
                return (-len(mem), tuple(sorted((int(self.ranks[c]) for c in mem), reverse=True)))

        m = n // 2
        ranks = np.arange(n, dtype=np.int64)
        g = search._PairGains(n)
        g.values[:] = -np.inf
        for i in range(m):
            g.row(i)[: m - 1 - i] = 10.0
        p = _OscPart(n, ranks, tol=1e-6)
        cursor = [m]
        step = [0]

        def upd(f, others, low, high):
            nv = np.full(len(others), -np.inf)
            s = step[0]
            step[0] += 1
            if s % 2 == 0 and cursor[0] < n:
                target = cursor[0]
                cursor[0] += 1
                hit = np.flatnonzero(others == target)
                if len(hit):
                    nv[hit[0]] = 100.0
            g.put(low, high, nv)

        runner(p, g, upd)
        return p.merges

    # Exact parity against reference at N = 40.
    assert run_oscillating(40, search._agglomerate_loop) == run_oscillating(40, ref_loop)

    # Also test exact parity with random near-ties and alternating spikes (exercises AVL delete with 2 children).
    rng = np.random.default_rng(44695)
    for seed in range(6):
        n = 36
        ranks = rng.integers(0, 6, size=n)
        vals = rng.choice([10.0, 10.0 - 5e-7, 10.0 + 5e-7, 50.0, -np.inf], size=n * (n - 1) // 2, p=[0.25, 0.2, 0.2, 0.02, 0.33])
        gr, gn = search._PairGains(n), search._PairGains(n)
        gr.values[:] = vals
        gn.values[:] = vals
        pr, pn = _DummyPart(n, ranks, 1e-6), _DummyPart(n, ranks, 1e-6)

        def make_upd(g_obj, s0=seed):
            st = [0]

            def upd(_f, others, low, high):
                r_loc = np.random.default_rng(9000 * s0 + st[0])
                st[0] += 1
                nv = r_loc.choice([10.0, 10.0 - 4e-7, 80.0, -np.inf], size=len(others), p=[0.2, 0.2, 0.05, 0.55])
                g_obj.put(low, high, nv)

            return upd

        ref_loop(pr, gr, make_upd(gr))
        search._agglomerate_loop(pn, gn, make_upd(gn))
        assert pn.merges == pr.merges

    # Scaling check: N = 300 oscillating plateau (previously ~11k pairs * 75 bounces -> O(N^3 log N) + O(N^3) RAM).
    t0 = time.perf_counter()
    merges_big = run_oscillating(300, search._agglomerate_loop)
    assert len(merges_big) > 100
    assert time.perf_counter() - t0 < 3.0


def test_exclude_inconsistent_canonical_sum_order_and_overflow_scaling():
    # 1. Family-ID permutation must yield identical exclusions and LRs even on exact float summation ties.
    base_tabs = [
        np.array([[[[1.0, 0.0]]], ], dtype=np.float64),
        np.array([[[[1e-16, 1.0]]], ], dtype=np.float64),
        np.array([[[[1e-16, 1e-16]]], ], dtype=np.float64),
        np.array([[[[0.0, 1e-16]]], ], dtype=np.float64),
        np.array([[[[-20.0, 0.0]]], ], dtype=np.float64),
    ]
    # Add two more contrasting grid cells so flipping argmax between cell 0 and cell 1 changes LR dramatically.
    tabs = []
    for k, t in enumerate(base_tabs):
        full = np.full((1, 1, 1, 2), -10.0, dtype=np.float64)
        full[0, 0, 0, :] = t[0, 0, 0, :]
        tabs.append(full)
    tabs[4][0, 0, 0, 0] = 50.0
    tabs[4][0, 0, 0, 1] = -50.0
    fams_a = [types.SimpleNamespace(family=i, table=tabs[i]) for i in range(len(tabs))]
    perm = [3, 0, 4, 2, 1]
    fams_b = [types.SimpleNamespace(family=perm[i], table=tabs[i]) for i in range(len(tabs))]
    kept_a, drop_a = rate._exclude_inconsistent(fams_a, 10.0)
    kept_b, drop_b = rate._exclude_inconsistent(fams_b, 10.0)
    assert {perm[f.family] for f in kept_a} == {f.family for f in kept_b}
    assert {perm[k] for k in drop_a} == set(drop_b)

    # 2. Overflowing finite sum (previously triggered O(N^3) np.delete fallback) stays exact and O(N^2 G_r).
    n_fam = 160
    big_fams = []
    for k in range(n_fam):
        tab = np.full((1, 2, 2, 8), -1e308, dtype=np.float64)
        tab[0, 0, 0, 1] = -1e300 if k >= 20 else -1e308
        if k < 20:
            tab[0, 1, 1, 7] = 1e308  # inconsistent outlier, own_max = 1e308 vs LOO max at (0,0,1) = -1e308
        big_fams.append(types.SimpleNamespace(family=k, table=tab))
    t0 = time.perf_counter()
    with np.errstate(over="ignore", invalid="ignore"):
        kept_o, drop_o = rate._exclude_inconsistent(big_fams, 10.0)
    assert len(drop_o) == 20 and len(kept_o) == n_fam - 20
    assert time.perf_counter() - t0 < 5.0

    # 3. Exact argmax under float64 sum overflow: both cells overflow (-2.4e308 vs -2.0e308) without rescaling;
    # power-of-two rescaling preserves cell 1 > cell 0 so only outlier family 3 (LR = 100) is dropped.
    ov_fams = [
        types.SimpleNamespace(family=0, table=np.array([[[[-1.2e308, -1.0e308]]]])),
        types.SimpleNamespace(family=1, table=np.array([[[[-1.2e308, -1.0e308]]]])),
        types.SimpleNamespace(family=2, table=np.array([[[[-1.2e308, -1.0e308]]]])),
        types.SimpleNamespace(family=3, table=np.array([[[[50.0, -50.0]]]])),
    ]
    with np.errstate(over="ignore"):
        kept_s, drop_s = rate._exclude_inconsistent(ov_fams, 10.0)
    assert set(drop_s) == {3} and len(kept_s) == 3


def test_shared_reads_streamed_depth_lazy_skips_classes_and_rejects_stacked(monkeypatch):
    rp = ReadStateParameters(offsets=6)
    law = reads.ReadSurvival(np.array([100.0, 500.0]), np.array([0.008, 0.002]), 0.05, "fitted", carry_bp=500.0)
    covering = np.array([1.0, 2.0, 3.0, 4.0])
    gaps = np.array([0.0, 10.0, 50.0, 200.0], dtype=np.float64)
    t_eager = reads.build_tables(gaps, law, covering, 10, 1, rp)
    cache: dict = {}
    t_stream = reads.build_tables(gaps, law, covering, 10, 1, rp, cache=cache, cache_bytes=100_000, max_table_bytes=1)
    assert t_stream._stream is not None and t_stream.stacked is None

    # Cold depth lookup must not invoke _table_chunk / _class_tables_kernel or store partial (depth, None) in cache.
    class_calls = 0
    orig_chunk = reads._table_chunk

    def spy_chunk(job):
        nonlocal class_calls
        class_calls += 1
        return orig_chunk(job)

    monkeypatch.setattr(reads, "_table_chunk", spy_chunk)
    first_bin = next(iter(t_eager.depth))
    got_depth = t_stream.depth[first_bin]
    assert class_calls == 0
    assert_allclose(got_depth, t_eager.depth[first_bin], rtol=1e-9, atol=1e-10)
    assert all(k[0] == "rows" for k in cache)

    # _stacked_tables must reject streamed ReadTables instead of bypassing max_table_bytes.
    with pytest.raises(ValueError, match="streamed"):
        reads._stacked_tables(t_stream)
