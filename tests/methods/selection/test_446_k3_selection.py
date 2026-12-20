"""Release 4.46.0 regression tests for K3-SEL (Batch A: Sel 1a+1b+1c+1d; Batch B: Sel 1e-W1).

Batch A and Batch B live in separate classes (``TestBatchASel1a1b1c1d`` and ``TestBatchBSel1eW1``) so Batch B
reverts cleanly in one command via ``tests_sel_batch_b.patch`` alongside ``sel_batch_b.patch``.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.selection import PathFit
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import fixed_policy, tie_classes
from haplotype_reconstruction.science.selection import fit as sel_fit
from haplotype_reconstruction.science.selection import objective as sel_obj
from haplotype_reconstruction.science.selection import search as sel_search
from haplotype_reconstruction.science.selection.parameters import (
    DECISION_MOTION,
    MERGE_EXACT_CODES_PER_ROUND,
    PROPOSAL_FREQUENCY_TIE,
)

pytestmark = pytest.mark.method_unit("ls05", "ls08", "ls09", "ls11")


def _max_matching(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference Kuhn maximum matching for exact saturation checks."""
    k, f_count = edges.shape
    match_row = np.full(k, -1, dtype=np.int64)
    match_f = np.full(f_count, -1, dtype=np.int64)
    for row in range(k):
        seen = np.zeros(f_count, dtype=bool)

        def _dfs(u: int) -> bool:
            for founder in np.flatnonzero(edges[u]):
                if not seen[founder]:
                    seen[founder] = True
                    if match_f[founder] < 0 or _dfs(int(match_f[founder])):
                        match_f[founder] = u
                        match_row[u] = int(founder)
                        return True
            return False

        _dfs(row)
    return match_row, match_f


def _ref_saturates(edges: np.ndarray, i: int, j: int, extra: np.ndarray) -> bool:
    sub = np.vstack([np.delete(edges, (i, j), axis=0), extra[None, :]])
    match_row, _ = _max_matching(sub)
    return int(np.count_nonzero(match_row >= 0)) == edges.shape[0] - 1


def _fit_stub(panel: np.ndarray, freq: np.ndarray, ap: np.ndarray | None = None, occ: np.ndarray | None = None) -> PathFit:
    panel = np.ascontiguousarray(panel, dtype=np.int64)
    freq = np.asarray(freq, dtype=np.float64)
    return PathFit(
        panel=panel,
        frequencies=freq,
        allele_probability=panel.astype(np.float64) if ap is None else np.asarray(ap, dtype=np.float64),
        occupancy=np.ones(panel.shape, dtype=np.float64) if occ is None else np.asarray(occ, dtype=np.float64),
        log_likelihood=0.0,
        objective=0.0,
        converged=True,
        termination="conditional_fixed_point",
    )


class TestBatchASel1a1b1c1d:
    """Batch A: exact O(K^3) merge certificates, pivot-witness _Starts, dense ranks, and 1d insertion."""

    def test_sel1a_merge_certificates_all_cases_and_no_undeclared_overloads(self):
        assert not hasattr(sel_obj, "_minimum_edges_saturate_buf")
        rng = np.random.default_rng(44601)
        hit = {"c1": 0, "c2a": 0, "c2b_sat": 0, "c2b_unsat": 0, "c3a": 0, "c3b": 0, "c3c_sat": 0, "c3c_unsat": 0}
        # Hand-crafted Case 3c SAT example from K3_SEL_REFIT.md (K=4, F=3).
        e_hand = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]], dtype=np.bool_)
        mr_h, mf_h = _max_matching(e_hand)
        rc_h = np.array([[1.0, 1.0, 0.0]], dtype=np.float64)
        cert_h, _, _, _ = sel_obj._merge_certificates(
            e_hand, mr_h, mf_h, np.zeros(4), rc_h, np.array([0], np.int64), np.array([1], np.int64),
            np.arange(4, dtype=np.float64) * -2.0, 3, np.array([5.0]),
        )
        assert bool(cert_h[0]) is True

        for trial in range(240):
            k = int(rng.integers(2, 10))
            f_count = int(rng.integers(max(1, k - 2), k + 3))
            p_edge = float(rng.choice([0.15, 0.3, 0.5, 0.75]))
            edges = rng.random((k, f_count)) < p_edge
            for r in range(k):
                if not edges[r].any():
                    edges[r, int(rng.integers(0, f_count))] = True
            mode = trial % 4
            if mode in (1, 2) and k >= 3 and f_count >= k - 1:
                n_col = int(rng.integers(1, min(k - 1, f_count)))
                n_bad = min(k, n_col + mode)
                edges[:n_bad, n_col:] = False
                for r in range(n_bad):
                    if not edges[r, :n_col].any():
                        edges[r, int(rng.integers(0, n_col))] = True
                edges = np.ascontiguousarray(edges[rng.permutation(k)][:, rng.permutation(f_count)])
            match_row, match_f = _max_matching(edges)
            tm = int(np.count_nonzero(match_row >= 0))
            pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
            first = np.array([a for a, _ in pairs], dtype=np.int64)
            second = np.array([b for _, b in pairs], dtype=np.int64)
            m = len(pairs)
            row_cost = rng.uniform(0.2, 5.0, size=(m, f_count))
            for t in range(m):
                mask = rng.random(f_count) < p_edge
                if not mask.any():
                    mask[int(rng.integers(0, f_count))] = True
                row_cost[t, mask] = 0.0
            minimum = rng.uniform(0.0, 3.0, size=k)
            rows = k - 1
            top = min(f_count, rows)
            dictionary = np.arange(rows + 1, dtype=np.float64) * (-2.0)
            code_sums = rng.uniform(5.0, 20.0, size=m)
            cert, _free, _code, _lower = sel_obj._merge_certificates(
                edges, match_row, match_f, minimum, row_cost, first, second, dictionary, top, code_sums
            )
            for t, (i, j) in enumerate(pairs):
                extra = row_cost[t] == row_cost[t].min()
                want = _ref_saturates(edges, i, j, extra)
                assert bool(cert[t]) == want
                if rows <= f_count:
                    rem = tm - int(match_row[i] >= 0) - int(match_row[j] >= 0)
                    if tm == k:
                        hit["c1"] += 1
                    elif tm == k - 1:
                        if rem == k - 2:
                            hit["c2a"] += 1
                        else:
                            hit["c2b_sat" if want else "c2b_unsat"] += 1
                    elif tm == k - 2:
                        if rem == k - 2:
                            hit["c3a"] += 1
                        elif rem == k - 3:
                            hit["c3b"] += 1
                        else:
                            hit["c3c_sat" if want else "c3c_unsat"] += 1
        assert all(v > 0 for v in hit.values()), f"Missing certificate case coverage: {hit}"

        undeclared = [
            (d.function, sig)
            for d in declarations()
            if d.module == "haplotype_reconstruction.science.selection.objective"
            for sig in d.dispatcher.signatures
            if sig not in set(d.overloads)
        ]
        assert undeclared == []

    def test_sel1a_context_screen_symmetries(self):
        rng = np.random.default_rng(44602)
        panel, _ = sel_fit.canonical(rng.integers(0, 2, size=(6, 16), dtype=np.int64))
        founders = panel[:4].copy()
        founders[rng.random(founders.shape) < 0.15] ^= 1
        founders[rng.random(founders.shape) < 0.1] = -1
        sf = rng.uniform(0.15, 0.85, size=16)
        k = len(panel)
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        rows_new = np.array([np.where(rng.random(16) < 0.5, panel[i], panel[j]) for i, j in pairs], dtype=np.int64)
        f_arr = np.array([i for i, _ in pairs], dtype=np.int64)
        s_arr = np.array([j for _, j in pairs], dtype=np.int64)
        base = sel_obj.ContextScreen(panel, sel_obj.ContextFounders(founders, site_frequency=sf))
        _, c0, fr0, d0, lo0, _ = base.merge_batch(rows_new, f_arr, s_arr)

        # 0/1 REF/ALT swap and chromosome mirror preserve certificate booleans, free counts, and descriptions.
        for p_t, fn_t, rn_t, sf_t in (
            (1 - panel, np.where(founders >= 0, 1 - founders, -1), 1 - rows_new, 1.0 - sf),
            (panel[:, ::-1].copy(), founders[:, ::-1].copy(), rows_new[:, ::-1].copy(), sf[::-1].copy()),
        ):
            scr = sel_obj.ContextScreen(p_t, sel_obj.ContextFounders(fn_t, site_frequency=sf_t))
            _, ct, frt, dt, lot, _ = scr.merge_batch(rn_t, f_arr, s_arr)
            assert_array_equal(ct, c0)
            assert_array_equal(frt, fr0)
            # Tolerance well above summation-order rounding (rtol >= 1e-9), far below description scale.
            assert_allclose(dt, d0, rtol=1e-9, atol=1e-10)
            assert_allclose(lot, lo0, rtol=1e-9, atol=1e-10)

        # Row permutation preserves per-merge certificates via mapped indices.
        perm = rng.permutation(k)
        inv = np.empty(k, dtype=np.int64)
        inv[perm] = np.arange(k)
        scr_p = sel_obj.ContextScreen(panel[perm], sel_obj.ContextFounders(founders, site_frequency=sf))
        pf = np.minimum(inv[f_arr], inv[s_arr])
        ps = np.maximum(inv[f_arr], inv[s_arr])
        _, cp, frp, dp, lop, _ = scr_p.merge_batch(rows_new, pf, ps)
        assert_array_equal(cp, c0)
        assert_array_equal(frp, fr0)
        assert_allclose(dp, d0, rtol=1e-9, atol=1e-10)
        assert_allclose(lop, lo0, rtol=1e-9, atol=1e-10)

    def test_sel1b_starts_pivot_witness_200_boundary_trials(self):
        rng = np.random.default_rng(44603)
        eps = PROPOSAL_FREQUENCY_TIE
        for trial in range(200):
            k = int(rng.integers(3, 14))
            freq = rng.dirichlet(np.ones(k))
            if trial % 4 == 0:
                d_tiny = int(rng.integers(0, k))
                freq[d_tiny] = eps * float(rng.choice([0.1, 0.99, 1.0, 1.01, 2.0]))
                freq /= freq.sum()
            panel, freq = sel_fit.canonical(rng.integers(0, 2, size=(k, 16), dtype=np.int64), freq)
            k = len(panel)
            fast = sel_search._Starts()
            naive: dict[bytes, list[np.ndarray]] = {}

            def _naive_add(p: np.ndarray, q: np.ndarray) -> bool:
                grp = naive.setdefault(p.tobytes(), [])
                if any(o.shape == q.shape and np.max(np.abs(o - q)) <= eps for o in grp):
                    return False
                grp.append(q)
                return True

            for d in range(k):
                p = np.delete(panel, d, axis=0)
                q = np.delete(freq, d)
                q = q / q.sum()
                assert fast.add(p, q) is _naive_add(p, q)
                for j in range(k):
                    if j == d:
                        continue
                    qm = np.delete(freq, d).copy()
                    pos = j if j < d else j - 1
                    qm[pos] += freq[d]
                    qm /= qm.sum()
                    assert fast.add(p, qm, pivot=pos) is _naive_add(p, qm)
        # Non-finite coordinates with pivot remain sound (NaN never matches; matching finite never masked).
        p2 = np.array([[0, 1], [1, 0]], dtype=np.int64)
        st = sel_search._Starts()
        assert st.add(p2, np.array([np.nan, 0.5]), pivot=0) is True
        assert st.add(p2, np.array([np.nan, 0.5]), pivot=0) is True
        assert st.add(p2, np.array([0.4, 0.6]), pivot=1) is True
        assert st.add(p2, np.array([0.4, 0.6 + 0.5 * eps]), pivot=1) is False

    def test_sel1c_dense_ranks_on_all_tied_and_shared_panel_merges(self):
        rng = np.random.default_rng(44604)
        panel, freq = sel_fit.canonical(rng.integers(0, 2, size=(6, 12), dtype=np.int64), np.full(6, 1.0 / 6.0))
        k = len(panel)
        merges = []
        for i in range(k):
            for j in range(i + 1, k):
                cons = panel[0].copy() if (i + j) % 2 == 0 else (1 - panel[0])
                p, q = sel_fit.canonical(
                    np.vstack([np.delete(panel, (i, j), axis=0), cons[None, :]]),
                    np.r_[np.delete(freq, (i, j)), freq[i] + freq[j]],
                )
                merges.append((p, q, (i, j, cons)))
        bounds = [1.0] * len(merges)
        tol = 2.0**-10
        for rev in (False, True):
            got = sel_search.double_removal_merges(panel, merges, bounds, tol, reverse=rev)
            pairs = np.asarray([o[:2] for _, _, o in merges], dtype=np.int64)
            cons = np.asarray([o[2] for _, _, o in merges], dtype=np.int64)
            rm = sel_search._binary_hamming_distances(panel, panel)
            np.fill_diagonal(rm, np.iinfo(np.int64).max)
            dm = sel_search._binary_hamming_distances(cons, panel)
            ord_map = {(int(a), int(b)): m for m, (a, b) in enumerate(pairs)}
            rev_flag = fixed_policy("selection.search.merge_representative", tol, reverse=rev).reverse
            ref = set()

            def _rep(members):
                members = sorted(set(members))
                if len(members) == 1:
                    return members[0]
                cl = tie_classes(
                    [bounds[m] for m in members],
                    tol,
                    content=[(merges[m][0].tobytes(), merges[m][1].tobytes()) for m in members],
                    descending=True,
                    motion=DECISION_MOTION,
                    reverse=rev_flag,
                )
                return members[int(cl.order[0])]

            for r in range(k):
                nr = [ord_map[(min(r, int(n)), max(r, int(n)))] for n in np.flatnonzero(rm[r] == rm[r].min()) if (min(r, int(n)), max(r, int(n))) in ord_map]
                if nr:
                    ref.add(_rep(nr))
                valid = (pairs[:, 0] != r) & (pairs[:, 1] != r)
                if valid.any():
                    ref.add(_rep(np.flatnonzero(valid & (dm[:, r] == dm[valid, r].min())).tolist()))
            assert got == ref
        # Also verify _dense_ranks preserves equality and reversal on shared-panel keys.
        keys = [b"b", b"a", b"b", b"c", b"a"]
        ranks = sel_search._dense_ranks(keys)
        assert ranks == [1, 0, 1, 2, 0]
        assert MERGE_EXACT_CODES_PER_ROUND == 128

    def test_sel1d_proposals_insertion_and_merge_lower_bound_fast_path(self):
        rng = np.random.default_rng(44605)
        for trial in range(40):
            k = int(rng.integers(2, 9))
            length = int(rng.integers(1, 20))
            panel, freq = sel_fit.canonical(rng.integers(0, 2, size=(k, length), dtype=np.int64), rng.dirichlet(np.ones(k)))
            if len(panel) < 2:
                continue
            ap = rng.random(panel.shape)
            if trial % 3 == 0:
                ap[0] = ap[1] = panel[0]
            if trial % 4 == 0 and len(panel) >= 3:
                ap[0] = ap[1] = panel[2]
            occ = rng.uniform(0.5, 2.0, size=panel.shape)
            fit = _fit_stub(panel, freq, ap, occ)
            bank = rng.integers(0, 2, size=(3, length), dtype=np.int64)
            got = list(sel_search.proposals(fit, bank, reverse=bool(trial % 2)))
            # Compare against naive unsorted-fallback equivalent via canonical.
            seen = sel_search._Starts()
            seen.add(panel, freq)
            exp = []
            for i in range(len(panel)):
                p, q = sel_fit.canonical(np.delete(panel, i, axis=0), np.delete(freq, i))
                if seen.add(p, q):
                    exp.append(("drop", p, q, i))
            for i in range(len(panel)):
                for j in range(i + 1, len(panel)):
                    w = occ[i] + occ[j]
                    mn = (occ[i] * ap[i] + occ[j] * ap[j]) / w
                    c = sel_search.merge_consensus(panel[i], mn, panel[j], reverse=bool(trial % 2))
                    p, q = np.delete(panel, j, axis=0), np.delete(freq, j)
                    p[i] = c
                    q[i] += freq[j]
                    p, q = sel_fit.canonical(p, q)
                    if seen.add(p, q):
                        exp.append(("merge", p, q, (i, j, c)))
            for row in bank:
                if not np.any(np.all(panel == row, axis=1)):
                    p, q = sel_fit.canonical(np.vstack((panel, row)), np.r_[freq * len(panel) / (len(panel) + 1), 1.0 / (len(panel) + 1)])
                    if seen.add(p, q):
                        exp.append(("add", p, q, None))
            assert len(got) == len(exp)
            for (gk, gp, gq, go), (ek, ep, eq, eo) in zip(got, exp, strict=True):
                assert gk == ek
                assert_array_equal(gp, ep)
                # Tolerance above float ULP/reduction drift, well below PROPOSAL_FREQUENCY_TIE scale.
                assert_allclose(gq, eq, rtol=1e-9, atol=1e-10)
                if gk == "merge":
                    assert go[:2] == eo[:2] and np.array_equal(go[2], eo[2])
                else:
                    assert go == eo
            drops = {o: (p, q) for kind, p, q, o in got if kind == "drop"}
            merges = [(p, q, o) for kind, p, q, o in got if kind == "merge"]
            for dropped, (dp, df) in drops.items():
                info = sel_search._sorted_binary_row_keys(dp)
                assert info is not None
                keys, rmap = info
                cnt = rng.uniform(0.0, 5.0, size=len(dp))
                cnt[0] = 0.0
                stats = (-20.0, rng.normal(size=dp.shape), cnt)
                d_ord = np.arange(len(dp), dtype=np.intp)
                for mp, mf, (i, j, cons) in merges:
                    if j == dropped or i == dropped:
                        kept = i if j == dropped else j - 1
                        v_ref = sel_search.merge_lower_bound(dp, df, d_ord, stats, mp, mf, kept, cons)
                        v_fast = sel_search.merge_lower_bound(
                            dp, df, d_ord, stats, mp, mf, kept, cons, drop_row_map=rmap, drop_row_keys=keys
                        )
                        # Tolerance above float ULP/reduction drift, well below decision_tolerance (2^-10 nats).
                        assert_allclose(v_fast, v_ref, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# Batch B (Sel 1e-W1): batched-halving rounds + O(log K) backstops
# Revert with `sel_batch_b.patch` + `tests_sel_batch_b.patch` if falling back to Option 1.
# ---------------------------------------------------------------------------


class TestBatchBSel1eW1:
    """Batch B: O(log K) backstops, batched-halving rounds, tie-class preservation, symmetries, and _tied_move guard."""

    def test_sel1e_backstop_formulas_and_search_key_version(self):
        import inspect
        import math

        from haplotype_reconstruction.science.selection.parameters import CandidateBankParameters, PathSearchParameters

        scfg = PathSearchParameters()
        bcfg = CandidateBankParameters()
        for k in (0, 1, 2, 3, 4, 8, 9, 16, 30, 32, 45):
            lg = math.ceil(math.log2(max(2, k)))
            assert scfg.round_backstop(k) == 8 + 2 * lg
            assert scfg.update_backstop(k, 50) == 20 + 4 * lg + 2 * 6  # ceil(log2(50)) = 6
            assert scfg.update_backstop(k, 2000) == 20 + 4 * lg + 2 * 11  # ceil(log2(2000)) = 11
            assert bcfg.round_backstop(k) == 8 + lg
        assert scfg.round_backstop(30) == 18
        assert "selection-search-v4" in inspect.getsource(sel_search.search_input_key)

    def test_sel1e_tied_move_guard_skips_above_k(self):
        calls = 0

        class _CountingWorkspace:
            class prepared:
                site_frequency = np.full(6, 0.5)

            def state(self, *_args, **_kwargs):
                nonlocal calls
                calls += 1
                return {"log_likelihood": -10.0}

        panel = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int64)
        freq = np.array([0.5, 0.5])
        moves = [(0, np.array([s], dtype=np.intp)) for s in range(3)]  # 3 > K=2
        # D04-27: above cap, tests O(1) symmetric simultaneous flip (1-2 calls) rather than O(len(moves)).
        assert sel_fit._tied_move(panel, freq, moves, _CountingWorkspace(), -10.0) is None
        assert 1 <= calls <= 2

    def test_sel1e_batched_halving_drop_add_and_tie_class_preservation(self):
        tol = 2.0**-10
        panel = np.array(
            [
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 1, 1],
                [0, 1, 1, 0, 0, 1],
                [1, 0, 1, 0, 1, 0],
                [1, 1, 0, 1, 0, 0],
                [1, 1, 1, 1, 1, 1],
            ],
            dtype=np.int64,
        )
        freq = np.full(6, 1.0 / 6.0)
        fit = _fit_stub(panel, freq)
        evaluated_ks: list[int] = []

        def _fake_fit(p: np.ndarray, q: np.ndarray) -> PathFit:
            p_c, q_c = sel_fit.canonical(p, q)
            evaluated_ks.append(len(p_c))
            return _fit_stub(p_c, q_c)

        # 4 improving drops in two tied pairs (gains 10, 10, 5, 5); full drop of 4 overshoots, half (2) succeeds.
        def _obj_drop(tr: PathFit) -> float:
            return {2: -5.0, 4: 25.0}.get(len(tr.panel), 0.0)

        entries = [(10.0, 0), (10.0, 1), (5.0, 2), (5.0, 3)]
        got = sel_search._batch_trial(fit, "drop", entries, 0.0, 10.0, tol, _fake_fit, _obj_drop, set(), 4, False)
        assert got is not None
        assert evaluated_ks == [2, 4]
        assert_array_equal(got[0].panel, panel[2:])
        assert got[1] == "drop" and got[2] == 5

        # All-tied improving drops: never splits the single tie class (only full size tried).
        evaluated_ks.clear()
        tied_entries = [(10.0, 0), (10.0 - 0.5 * tol, 1), (10.0 - tol, 2), (10.0 - 1.5 * tol, 3)]
        got_none = sel_search._batch_trial(
            fit, "drop", tied_entries, 0.0, 10.0, tol, _fake_fit, lambda _tr: -1.0, set(), 4, False
        )
        assert got_none is None and evaluated_ks == [2]

        # Dropping all K rows in one all-tied class is rejected without splitting to K-1.
        evaluated_ks.clear()
        all_k = [(10.0, i) for i in range(6)]
        assert sel_search._batch_trial(fit, "drop", all_k, 0.0, 10.0, tol, _fake_fit, lambda _tr: 50.0, set(), 6, False) is None
        assert evaluated_ks == []

        # Batched add assigns equal mass 1/(K + a) to each added row and scales incumbent by K/(K + a).
        new_rows = [np.array([0, 1, 0, 1, 0, 1]), np.array([1, 0, 0, 0, 0, 1]), np.array([0, 0, 1, 1, 0, 0])]
        built = sel_search._apply_batch(fit, "add", new_rows)
        assert built is not None
        bp, bf = built
        assert len(bp) == 9
        # Frequencies scale by 6/9 and 1/9; tolerance above float ULP drift.
        assert_allclose(bf.sum(), 1.0, rtol=1e-9, atol=1e-10)
        assert_allclose(np.sort(bf), np.sort(np.full(9, 1.0 / 9.0)), rtol=1e-9, atol=1e-10)

    def test_sel1e_disjoint_merge_candidates_preserves_tie_symmetry(self):
        tol = 2.0**-10
        c = np.zeros(4, dtype=np.int64)
        # Tied conflicting pair (0,1) and (0,2) withheld together; disjoint (3,4) in same class kept;
        # lower-class (2,5) blocked because row 2 participated in the higher-class conflict; (5,6) kept.
        entries = [
            (10.0, (0, 1, c)),
            (10.0 - 0.5 * tol, (0, 2, c)),
            (10.0 - 0.8 * tol, (3, 4, c)),
            (8.0, (2, 5, c)),
            (8.0, (5, 6, c)),
        ]
        got = sel_search._disjoint_merge_candidates(entries, tol)
        pairs = {o[:2] for _v, o in got}
        assert pairs == {(3, 4), (5, 6)}

        # Removing a conflicting middle merge must keep remaining members of that class at one shared class score.
        chain = [
            (10.0, (0, 1, c)),
            (10.0 - 0.8 * tol, (2, 3, c)),
            (10.0 - 0.9 * tol, (2, 4, c)),
            (10.0 - 1.6 * tol, (5, 6, c)),
        ]
        got_chain = sel_search._disjoint_merge_candidates(chain, tol)
        assert len(got_chain) == 2
        assert abs(got_chain[0][0] - got_chain[1][0]) <= tol

    def test_sel1e_batched_halving_swap_perm_and_mirror_invariance(self):
        import selection_ls_builders as B
        from haplotype_reconstruction.science.selection.parameters import PathSearchParameters

        rng = np.random.default_rng(44606)
        length = 12
        true_f = B.distinct_rows(rng, 2, length)
        # 3 clearly distinct uncarried spurious rows -> batched drop removes all 3 simultaneously.
        spurious = B.distinct_rows(rng, 8, length)
        extra = [r for r in spurious if all(np.count_nonzero(r != t) >= 4 for t in true_f)][:3]
        assert len(extra) == 3
        start, _ = sel_fit.canonical(np.vstack([true_f, extra]))
        d = B.simulate_block(rng, founders=true_f, copies=rng.integers(0, 2, size=(20, 2), dtype=np.int64), depth=4.0)
        iv = B.intervals(rng, length)
        cfg = PathSearchParameters()
        out0 = sel_search.search_panel(start, start, B.prepared(d["gl"], d["observed"], iv), cfg, reverse=False)
        assert_array_equal(out0.fit.panel, sel_fit.canonical(true_f)[0])
        # Rounds 0..1 run single-step (BATCH_START_ROUND=2), round 2 finishes dropping the 3rd spurious row, round 3 stops.
        assert not out0.round_backstop and len(out0.trace) <= 4

        # Row permutation of start.
        perm = rng.permutation(len(start))
        out_p = sel_search.search_panel(start[perm], start[perm], B.prepared(d["gl"], d["observed"], iv), cfg, reverse=False)
        assert_array_equal(out_p.fit.panel, out0.fit.panel)

        # 0/1 REF/ALT swap.
        prep_s = B.prepared(np.ascontiguousarray(d["gl"][..., ::-1]), d["observed"], iv)
        out_s = sel_search.search_panel(1 - start, 1 - start, prep_s, cfg, reverse=False)
        assert_array_equal(out_s.fit.panel, sel_fit.canonical(1 - out0.fit.panel)[0])

        # Chromosome mirror.
        prep_m = B.prepared(
            np.ascontiguousarray(d["gl"][:, ::-1, :]),
            np.ascontiguousarray(d["observed"][:, ::-1]),
            np.ascontiguousarray(iv[::-1]),
        )
        out_m = sel_search.search_panel(start[:, ::-1].copy(), start[:, ::-1].copy(), prep_m, cfg, reverse=False)
        assert_array_equal(out_m.fit.panel, sel_fit.canonical(out0.fit.panel[:, ::-1])[0])

    def test_sel1e_oversplit_k45_to_k30_finishes_in_log_rounds(self):
        import selection_ls_builders as B
        from haplotype_reconstruction.science.selection.parameters import PathSearchParameters

        rng = np.random.default_rng(44607)
        k_true, k_extra, length = 30, 15, 24
        pool: list[np.ndarray] = []
        while len(pool) < k_true + k_extra:
            cand = rng.integers(0, 2, size=length, dtype=np.int64)
            if all(np.count_nonzero(cand != prev) >= 6 for prev in pool):
                pool.append(cand)
        true_f, _ = sel_fit.canonical(np.asarray(pool[:k_true], dtype=np.int64))
        start, _ = sel_fit.canonical(np.asarray(pool, dtype=np.int64))
        assert len(true_f) == 30 and len(start) == 45
        # Every true founder carried 3 times (1 homozygote + 1 heterozygote across 45 diploids); 15 extras uncarried.
        hom = np.column_stack([np.arange(k_true), np.arange(k_true)])
        het = np.column_stack([np.arange(0, k_true, 2), np.arange(1, k_true, 2)])
        copies = np.vstack([hom, het])
        d = B.simulate_block(rng, founders=true_f, copies=copies, depth=8.0)
        iv = np.full(length - 1, 1e-4, dtype=np.float64)
        prep = B.prepared(d["gl"], d["observed"], iv)
        cfg = PathSearchParameters()
        out = sel_search.search_panel(start, start, prep, cfg, reverse=False)
        assert not out.round_backstop
        assert len(out.trace) <= 6  # O(log K) rounds vs 15 sequential drops
        assert_array_equal(out.fit.panel, true_f)
