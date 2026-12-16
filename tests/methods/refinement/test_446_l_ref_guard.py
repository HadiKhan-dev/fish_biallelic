"""v4.46 L-scan exact-parity and scaling tests for refinement/{guard.py,acceptance.py}.

Covers:
- L-05 / N-02 (guard.py): 3-pass mergesort event_order (reverse-sorted traceback & duplicates),
  canonical_sites (searchsorted block locator + (s1, s2, j) cursor + lazy suf_perm),
  shared_savings (2K FIFO excursion pairing with queue reuse, parallel monotonic per-(s, u, v)
  interval scan including mixed partners & negative uncalled alleles, exact 2-pass sweep-line
  overlap marking, and sub-quadratic scaling on all-overlapping IBD spans).
- L-05 (acceptance.py): _advance_lex_subset exact parity (resident & non-clobbering streaming),
  per-junction guard memo hits on duplicate/disjoint coarse candidates and exact invalidation on
  overlapping edits.
- L-06 (acceptance.py:1100): half-window cover() clamping parity vs resident window (forward &
  reversed) and bounded refill count when JUNCTION_REACH exceeds streaming window capacity.
- L-11 (acceptance.py): lazy suffix permutation suf_perm exact parity vs per-junction flushed
  pass_chunk across multi-chunk passes (cycles, cancelling swaps, fine/coarse edits, guarded &
  unguarded, reverse & forward, gain_cache verify=1, optimistic abort).
- L-13 (acceptance.py): _forward_to geometric-growth rolling buffer in-place reuse & parity;
  _ensure_chain_impl / _backward_chain_early_stop exact parity & reduced computed blocks on both
  p2 > frontier and p2 <= frontier edits (plain/lex, suf_active False/True).
- L-14 (acceptance.py): packed uint64 OR diff-tree fuzz parity, _exchange_winner_impl parity vs
  orders._exchange_winner, _rank_moves / _rank_moves_impl mergesort + bounded k1==k2 parity vs
  naive insertion sort + orders._move_cmp, and scaling on all-tied passes.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.science.assembly import orders
from haplotype_reconstruction.science.assembly.refinement import acceptance, guard, messages
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.window import BASE, cover
from haplotype_reconstruction.science.assembly.refinement.workspace import Orientation
from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc08", "rs08", "rs09", "rs10")


def _ref_pair_code7(x: int, y: int) -> int:
    if x >= 0 and y >= 0:
        return x + y
    if x >= 0:
        return 3 + x
    if y >= 0:
        return 3 + y
    return 6 if x == y else 5


def _ref_transition_list(first, second, before: int, after: int) -> list[tuple[int, int]]:
    x1, y1 = int(first[before]), int(second[before])
    x2, y2 = int(first[after]), int(second[after])
    if x1 == x2:
        return [(y1, y2)]
    if x1 == y2:
        return [(y1, x2)]
    if y1 == x2:
        return [(x1, y2)]
    if y1 == y2:
        return [(x1, x2)]
    return [(x1, x2), (y1, y2), (x1, y2), (y1, x2)]


def _ref_shared_savings(rem_sample, rem_offsets, rem_events, rem_costs, saved, focal, first, second, haps, inf_mask):
    """Direct brute-force O(E^2 + M L K + M^2) Python oracle matching original guard.shared_savings."""
    founders, total_sites = haps.shape
    n_events = len(rem_events)
    one_way = [True] * n_events
    for i in range(len(rem_sample)):
        lo, hi = int(rem_offsets[i]), int(rem_offsets[i + 1])
        opened = [False] * (hi - lo)
        ku = [-1] * (hi - lo)
        kv = [-1] * (hi - lo)
        for e in range(hi - lo):
            ev = rem_events[lo + e]
            tl = _ref_transition_list(first, second, int(ev[1]), int(ev[2]))
            if len(tl) != 1:
                continue
            u, v = tl[0]
            if focal != u and focal != v:
                continue
            ku[e], kv[e] = u, v
            partner = -1
            for w in range(e):
                if opened[w] and ku[w] == v and kv[w] == u:
                    partner = w
                    break
            if partner >= 0:
                opened[partner] = False
                one_way[lo + partner] = False
                one_way[lo + e] = False
            else:
                opened[e] = True
    entries = []
    ev_span: dict[int, tuple[int, int]] = {}
    for i in range(len(rem_sample)):
        s = int(rem_sample[i])
        for e in range(int(rem_offsets[i]), int(rem_offsets[i + 1])):
            if not one_way[e]:
                continue
            bf, af = int(rem_events[e, 1]), int(rem_events[e, 2])
            tl = _ref_transition_list(first, second, bf, af)
            partner = -1
            if len(tl) == 1:
                x1, y1 = int(first[bf]), int(second[bf])
                x2, y2 = int(first[af]), int(second[af])
                partner = x1 if (x1 == x2 or x1 == y2) else y1
            ev_span[e] = (len(entries), len(tl))
            for u, v in tl:
                entries.append((s, e, u, v, partner, int(rem_events[e, 0])))
    if not entries:
        return 0.0
    ivs = []
    for s, _e, u, v, partner, j in entries:
        lo = -1
        for i in range(j - 1, -1, -1):
            hu, hv = int(haps[u, i]), int(haps[v, i])
            if hu != hv and inf_mask[s, i]:
                if partner >= 0:
                    hw = int(haps[partner, i])
                    if _ref_pair_code7(hu, hw) != _ref_pair_code7(hv, hw):
                        lo = i
                        break
                elif hu >= 0 or hv >= 0:
                    lo = i
                    break
                elif any(w != u and w != v and int(haps[w, i]) in (hu, hv) for w in range(founders)):
                    lo = i
                    break
        hi = total_sites
        for i in range(j, total_sites):
            hu, hv = int(haps[u, i]), int(haps[v, i])
            if hu != hv and inf_mask[s, i]:
                if partner >= 0:
                    hw = int(haps[partner, i])
                    if _ref_pair_code7(hu, hw) != _ref_pair_code7(hv, hw):
                        hi = i
                        break
                elif hu >= 0 or hv >= 0:
                    hi = i
                    break
                elif any(w != u and w != v and int(haps[w, i]) in (hu, hv) for w in range(founders)):
                    hi = i
                    break
        ivs.append((lo, hi))
    m = len(entries)
    shared = [False] * m
    for a in range(m):
        sa, _, ua, va, _, _ = entries[a]
        la, ha = ivs[a]
        for b in range(a + 1, m):
            sb, _, ub, vb, _, _ = entries[b]
            if ua == ub and va == vb and sa != sb and max(la, ivs[b][0]) < min(ha, ivs[b][1]):
                shared[a] = True
                shared[b] = True
    total = 0.0
    for i in range(len(rem_sample)):
        cost = 0.0
        for e in range(int(rem_offsets[i]), int(rem_offsets[i + 1])):
            if e not in ev_span:
                continue
            f0, cnt = ev_span[e]
            if cnt == 1:
                if shared[f0]:
                    cost += float(rem_costs[e])
            else:
                pa = int(shared[f0]) + int(shared[f0 + 1])
                pb = int(shared[f0 + 2]) + int(shared[f0 + 3])
                cost += 0.5 * float(rem_costs[e]) * max(pa, pb)
        if cost > 0.0:
            total += min(float(saved[int(rem_sample[i])]), cost)
    return total


def _run_flushed_per_junction(
    orient, X_in, bwd, bcnt, bscale, props, win, guarded, budget, *, start_fwd=None, start_fcnt=None, scale=0.0, reverse=False, optimistic=False, gain_table=None
):
    """Run pass_chunk one junction at a time so suf_perm is flushed to identity after every junction."""
    from haplotype_reconstruction.science.assembly.refinement.acceptance import (
        ACC_KEYS,
        INTEGER_KEYS,
        JUNCTION_BATCH,
        Ahead,
        Chain,
        _A_LEX_ABORT,
        candidate_arrays,
        disabled_gain_cache,
        pass_chunk,
    )
    from haplotype_reconstruction.science.assembly.refinement.gains import exchange_pairs, parallel_exchanges
    from haplotype_reconstruction.core.ties import policy

    X = X_in.copy()
    founders, blocks = X.shape
    tie_q = policy("assembly.refine.accept", reverse=reverse).quantum(scale)
    sf_data = start_fwd.data if (bwd.dense and start_fwd is not None) else None
    sc_data = start_fcnt if sf_data is not None else None
    bwd.clear()
    stored = bwd.source(private_view=True)
    samples, states = stored[0].shape[1], stored[0].shape[2]
    haps = orient.haps(X)
    cands = candidate_arrays(props, blocks)
    count2 = np.zeros((1, 1))
    count3 = np.zeros((1, 1, 1))
    if guarded:
        ckpts = (blocks - 1) // JUNCTION_BATCH + 1
        local = np.empty((ckpts, samples, states))
        local_cnt = np.empty((ckpts, samples, states))
    else:
        local, local_cnt = np.zeros((1, 1, 1)), count3
    acc = np.zeros(len(ACC_KEYS))
    f = np.zeros((samples, states))
    fcnt = np.zeros((samples, states)) if guarded else count2
    gperm = np.arange(states, dtype=np.int64)
    lab = np.arange(founders, dtype=np.int64)
    pa, pb = exchange_pairs(founders)
    ahead = Ahead(False, 0, -1, np.zeros((1, 1, 1)), count3)
    chain = Chain(False, 0, 0, np.zeros((1, 1, 1)), count3, np.zeros((1, 1)))
    pristine = sf_data is not None
    if sf_data is None:
        sf_data = np.zeros((1, 1, 1))
    if sc_data is None:
        sc_data = count3
    jg_all = np.full(blocks + 1, -np.inf)
    jp_all = np.zeros((blocks + 1, 2), np.int64)
    log = np.zeros((16 * blocks + 1, 3), np.int64)
    reuse = (*(disabled_gain_cache() if gain_table is None else gain_table), log)
    frontier = 0
    for p in range(blocks):
        jg, jp, gperm, f, fcnt, frontier, accepted, ahead, chain = pass_chunk(
            haps, X, orient.leaves, win, orient.offsets, p, p + 1, frontier, f, fcnt, local, local_cnt,
            stored, bcnt if guarded else count3, bscale, gperm, lab, *cands, pa, pb, bool(guarded),
            parallel_exchanges(samples, founders, 1), acc, ahead, chain, sf_data, sc_data, pristine,
            tie_q, bool(reverse), bool(optimistic and not guarded), reuse,
        )
        pristine = pristine and not accepted
        jg_all[p] = jg[0]
        jp_all[p] = jp[0]
        if acc[_A_LEX_ABORT]:
            break
    exchanges = [(int(q), int(a), int(b)) for q, a, b in log[1 : 1 + log[0, 0]]]
    rec = {k: (int(round(v)) if k in INTEGER_KEYS else float(v)) for k, v in zip(ACC_KEYS, acc.tolist(), strict=True)}
    return X, rec, jg_all, jp_all, exchanges


# ---------------------------------------------------------------------------
# L-05 / N-02: guard.py
# ---------------------------------------------------------------------------


def test_l05_event_order_exact_stability_and_reverse_sorted_scaling():
    rng = np.random.default_rng(44601)
    assert_array_equal(guard.event_order(np.zeros((0, 3), np.int64), 0), np.zeros(0, np.int64))
    assert_array_equal(guard.event_order(np.array([[5, 1, 2]], np.int64), 1), np.array([0], np.int64))
    for n in (2, 17, 128, 500):
        ev = np.column_stack(
            [rng.integers(0, 8, size=n), rng.integers(0, 4, size=n), rng.integers(0, 4, size=n)]
        ).astype(np.int64)
        got = guard.event_order(ev, n)
        ref = np.array(sorted(range(n), key=lambda i: (int(ev[i, 0]), int(ev[i, 1]), int(ev[i, 2]))), np.int64)
        assert_array_equal(got, ref)
    # Reverse-sorted traceback killer input: Theta(E^2) for insertion sort, O(E log E) for mergesort.
    m = 40_000
    rev = np.column_stack([np.arange(m - 1, -1, -1), rng.integers(0, 10, size=m), rng.integers(0, 10, size=m)]).astype(
        np.int64
    )
    t0 = time.perf_counter()
    got_rev = guard.event_order(rev, m)
    elapsed = time.perf_counter() - t0
    assert_array_equal(got_rev, np.arange(m - 1, -1, -1, dtype=np.int64))
    assert elapsed < 2.0, f"event_order on {m} reverse-sorted events took {elapsed:.3f}s"


def test_l05_canonical_sites_parity_and_scaling():
    rng = np.random.default_rng(44602)
    syn = B.make_component(44602, founders=4, blocks=12, sites=6, samples=5, missing=0.35, not_kept=0.2, extra_rows=2)
    ws = B.workspace(syn)
    first, second = unordered_pairs(4)
    n_states = len(first)
    inf_fwd = B.informative(syn.evidence, ws.kept)
    for rev_flag in (False, True):
        orient = Orientation(ws, rev_flag)
        win = ws.windows.view(4, reverse=rev_flag)
        inf_mask = inf_fwd[:, ::-1] if rev_flag else inf_fwd
        L = orient.offsets[-1]
        haps_log = rng.choice(np.array([0, 1, -2, -3, -4], np.int16), size=(4, L), p=[0.4, 0.4, 0.08, 0.06, 0.06])
        leaves = List([rng.choice(np.array([0, 1, -2, -3], np.int16), size=(3, 6)) for _ in range(12)])
        perm = np.array([2, 0, 3, 1], np.int64)
        inv = np.argsort(perm)
        for trial in range(15):
            s = int(rng.integers(0, 5))
            lo_site = int(rng.integers(0, L // 2))
            count = int(rng.integers(0, 30))
            ev = np.empty((count + 3, 3), np.int64)
            for e in range(count):
                ev[e, 0] = rng.integers(max(0, lo_site - 2), L)
                s1 = int(rng.integers(0, n_states))
                s2 = int(rng.integers(0, n_states))
                ev[e, 1], ev[e, 2] = s1, s2
            focal = -1 if trial % 2 == 0 else int(rng.integers(0, 4))
            p1 = 0 if focal < 0 else int(rng.integers(0, 8))
            p2 = 0 if focal < 0 else int(rng.integers(p1, 13))
            rows = rng.integers(0, 3, size=max(0, p2 - p1), dtype=np.int64)
            mat_site = int(rng.integers(0, L + 1))
            haps_phys = haps_log.copy()
            haps_phys[:, mat_site:] = haps_log[inv, mat_site:]
            got = guard._canonical_sites_impl(
                ev, count, s, haps_phys, leaves, win, orient.offsets, first, second, focal, p1, p2, rows, lo_site, mat_site, perm
            )
            # Brute-force reference on logical panel.
            ref = ev[:count].copy()
            for e in range(count):
                j = int(ev[e, 0])
                x1, y1 = int(first[ev[e, 1]]), int(second[ev[e, 1]])
                x2, y2 = int(first[ev[e, 2]]), int(second[ev[e, 2]])
                lo = lo_site - 1
                for i in range(j - 1, lo_site - 1, -1):
                    if not inf_mask[s, i]:
                        continue
                    if focal >= 0 and orient.offsets[p1] <= i < orient.offsets[p2]:
                        b = int(np.searchsorted(orient.offsets, i, side="right") - 1)
                        own = int(leaves[b][rows[b - p1], i - orient.offsets[b]])
                        d1 = _ref_pair_code7(own if x1 == focal else int(haps_log[x1, i]), own if y1 == focal else int(haps_log[y1, i]))
                        d2 = _ref_pair_code7(own if x2 == focal else int(haps_log[x2, i]), own if y2 == focal else int(haps_log[y2, i]))
                    else:
                        d1 = _ref_pair_code7(int(haps_log[x1, i]), int(haps_log[y1, i]))
                        d2 = _ref_pair_code7(int(haps_log[x2, i]), int(haps_log[y2, i]))
                    if d1 != d2:
                        lo = i
                        break
                ref[e, 0] = lo + 1
            assert_array_equal(got, ref)
    # Scaling: B = 2000 blocks, L = 4000 identical sites, E = 2000 repeated-transition events.
    syn_big = B.make_component(44603, founders=3, blocks=2000, sites=2, samples=2)
    ws_big = B.workspace(syn_big)
    win_big = ws_big.windows.view(3)
    f3, s3 = unordered_pairs(3)
    h_flat = np.zeros((3, 4000), np.int16)
    h_flat[1, 10] = 1
    e_big = np.column_stack([np.arange(3999, 1999, -1), np.zeros(2000), np.ones(2000)]).astype(np.int64)
    leaves_big = List([np.zeros((1, 2), np.int16) for _ in range(2000)])
    rows_big = np.zeros(2000, np.int64)
    t0 = time.perf_counter()
    out_big = guard.canonical_sites(e_big, 2000, 0, h_flat, leaves_big, win_big, ws_big.offsets, f3, s3, 0, 0, 2000, rows_big, 0)
    elapsed = time.perf_counter() - t0
    assert_array_equal(out_big[:, 0], np.full(2000, 11, np.int64))
    assert elapsed < 2.0, f"canonical_sites scaling took {elapsed:.3f}s"


def test_l05_n02_shared_savings_parity_and_ibd_scaling():
    rng = np.random.default_rng(44604)
    K, n_samp, L = 5, 8, 60
    syn = B.make_component(44604, founders=K, blocks=12, sites=5, samples=n_samp, missing=0.3, not_kept=0.15)
    ws = B.workspace(syn)
    inf_fwd = B.informative(syn.evidence, ws.kept)
    first, second = unordered_pairs(K)
    n_states = len(first)
    for rev_flag in (False, True):
        win = ws.windows.view(K, reverse=rev_flag)
        inf_mask = inf_fwd[:, ::-1] if rev_flag else inf_fwd
        for trial in range(25):
            # Heavy negative uncalled alleles to stress both same-partner and mixed-partner conditional paths.
            haps_log = rng.choice(
                np.array([0, 1, -2, -3, -4, -5], np.int16), size=(K, L), p=[0.2, 0.2, 0.15, 0.15, 0.15, 0.15]
            )
            focal = int(rng.integers(0, K))
            per_s = []
            rem_sample = []
            rem_offsets = [0]
            costs = []
            for s in range(n_samp):
                cnt = int(rng.integers(0, 14))
                if cnt == 0:
                    continue
                rem_sample.append(s)
                sites = sorted(rng.integers(0, L, size=cnt).tolist())
                for site in sites:
                    bf = int(rng.integers(0, n_states))
                    af = int(rng.integers(0, n_states))
                    per_s.append([site, bf, af])
                    costs.append(float(rng.uniform(0.1, 5.0)))
                rem_offsets.append(len(per_s))
            if not rem_sample:
                continue
            rs = np.array(rem_sample, np.int64)
            ro = np.array(rem_offsets, np.int64)
            re_arr = np.array(per_s, np.int64).reshape(-1, 3)
            rc = np.array(costs, np.float64)
            saved = rng.uniform(0.0, 20.0, size=n_samp)
            ref = _ref_shared_savings(rs, ro, re_arr, rc, saved, focal, first, second, haps_log, inf_mask)
            got = guard.shared_savings(rs, ro, re_arr, rc, saved, focal, first, second, haps_log, win, L)
            assert_allclose(got, ref, rtol=1e-9, atol=1e-10)  # summed costs; tolerance above ULP drift
            # Also verify _shared_savings_impl with non-trivial lazy suf_perm.
            perm = rng.permutation(K).astype(np.int64)
            inv = np.argsort(perm)
            mat_site = int(rng.integers(0, L + 1))
            haps_phys = haps_log.copy()
            haps_phys[:, mat_site:] = haps_log[inv, mat_site:]
            got_p, slo, shi = guard._shared_savings_impl(
                rs, ro, re_arr, rc, saved, focal, first, second, haps_phys, win, L, np.int64(mat_site), perm
            )
            assert_allclose(got_p, ref, rtol=1e-9, atol=1e-10)  # same logical alleles; above ULP drift
            assert 0 <= slo <= L and 0 <= shi <= L
    # Repeated excursion oscillation exceeding 2K (= 10) for one sample tests touched-queue tracking.
    win0 = ws.windows.view(K)
    n_osc = 40
    osc_ev = np.array([[i, 0 if i % 2 == 0 else 1, 1 if i % 2 == 0 else 0] for i in range(n_osc)], np.int64)
    # Append one unpaired event at site 45 for sample 0 and matching event at site 46 for sample 1.
    all_ev = np.vstack([osc_ev, [[45, 0, 1], [46, 0, 1]]])
    haps_osc = np.zeros((K, L), np.int16)
    haps_osc[1, 0] = 1
    got_osc = guard.shared_savings(
        np.array([0, 1], np.int64),
        np.array([0, n_osc + 1, n_osc + 2], np.int64),
        all_ev,
        np.ones(n_osc + 2, np.float64),
        np.full(n_samp, 100.0),
        0,
        first,
        second,
        haps_osc,
        win0,
        L,
    )
    assert_allclose(got_osc, 2.0, rtol=1e-9, atol=1e-10)  # exact integer-valued cost sum
    # Scaling: M = 8000 mutually overlapping entries in a single (0, 1) IBD span.
    syn_s = B.make_component(44605, founders=3, blocks=10, sites=10, samples=40)
    ws_s = B.workspace(syn_s)
    win_s = ws_s.windows.view(3)
    f3, s3 = unordered_pairs(3)
    haps_ibd = np.zeros((3, 100), np.int16)
    e_per = 200
    ev_s = np.column_stack([rng.integers(0, 100, size=40 * e_per), np.zeros(40 * e_per), np.ones(40 * e_per)]).astype(
        np.int64
    )
    rs_s = np.arange(40, dtype=np.int64)
    ro_s = np.arange(0, 40 * e_per + 1, e_per, dtype=np.int64)
    rc_s = np.ones(40 * e_per, np.float64)
    saved_s = np.full(40, 1000.0)
    t0 = time.perf_counter()
    got_s = guard.shared_savings(rs_s, ro_s, ev_s, rc_s, saved_s, 0, f3, s3, haps_ibd, win_s, 100)
    elapsed = time.perf_counter() - t0
    assert_allclose(got_s, float(40 * e_per), rtol=1e-9, atol=1e-10)  # exact integer-valued cost sum
    assert elapsed < 2.0, f"shared_savings IBD sweep (M={40 * e_per}) took {elapsed:.3f}s"


def test_l05_advance_lex_subset_and_guard_memo_exact():
    syn = B.make_component(44606, founders=3, blocks=12, sites=6, samples=16, switch_rate=0.1, missing=0.1, extra_rows=2)
    ws_res = B.workspace(syn, resident=True)
    ws_str = B.workspace(syn, resident=False, capacity=20)
    eng_res = B.engine(ws_res)
    X = syn.component.rows.astype(np.int64).copy()
    haps = eng_res.forward.haps(X)
    rng = np.random.default_rng(44606)
    states = len(unordered_pairs(3)[0])
    start = rng.normal(size=(16, states))
    start_cnt = rng.uniform(0.0, 5.0, size=(16, states))
    subset = np.array([1, 5, 12], np.int64)
    ref_f, ref_c = messages.advance_lex(haps, ws_res.windows.view(3), ws_res.offsets, start, start_cnt, 0, 9)
    win_str = ws_str.windows.view(3)
    cover(win_str, 50, 70, 0, 16, False)
    base_before = int(win_str[8][BASE])
    got_f, got_c = acceptance._advance_lex_subset(haps, win_str, ws_str.offsets, start, start_cnt, subset, 0, 9)
    assert_allclose(got_f, ref_f[subset], rtol=1e-9, atol=1e-10)  # DP messages; above ULP drift
    assert_allclose(got_c, ref_c[subset], rtol=1e-9, atol=1e-10)
    assert int(win_str[8][BASE]) == base_before  # small subset did not clobber wider cached streaming window
    # Guard memo: 12 samples share (0, 2) -> (1, 2) at block 4; 14 samples carry pure (1, 2) so a suffix
    # exchange (0, 1) at block 4 is unprofitable; sample 0 carries pure (0, 2) with 1 informative site on
    # [4, 10) (site 4*spb) so replacing founder 0's [4, 10) with row 1 yields dF > 0, dE < 0, and
    # dF - C_shared <= TOL (rejected by the guard).
    from dataclasses import replace

    n_blk, spb = 10, 6
    n_s = 1 + 12 + 14
    L_g = n_blk * spb
    truth = np.zeros((3, L_g), np.int8)
    truth[1, :] = 1
    truth[2, 1::2] = 1
    labels = np.zeros((n_s, 2, n_blk), np.int64)
    labels[:, 1, :] = 2
    labels[1:13, 0, 4:] = 1  # shared 0 -> 1 crossover at block 4 across 12 samples
    labels[13:, 0, :] = 1  # 14 pure (1, 2) samples block suffix exchange (0, 1)
    syn_g = B.make_component(44612, founders=3, blocks=n_blk, sites=spb, samples=n_s, error=0.02, truth=truth, labels=labels, extra_rows=1)
    ev_g = syn_g.evidence.copy()
    ev_g[0, 4 * spb + 1 :, :] = 1.0  # missing after site 4*spb so sample 0 incurs a single-site penalty
    syn_g = replace(syn_g, evidence=ev_g)
    ws_g = B.workspace(syn_g, resident=True)
    eng = B.engine(ws_g)
    budget = B.team(1)
    Xg = syn_g.component.rows.astype(np.int64).copy()
    fwd, bwd, fcnt, bcnt, _, bscale = eng._full_messages(Xg, True, budget)
    win = eng.window(eng.forward, 3, budget)
    recomb_row = np.ones(n_blk - 4, dtype=np.int64)
    props_one = {4: [(acceptance.MOVE_COARSE, n_blk, 0, recomb_row)]}
    props_dup = {4: [(acceptance.MOVE_COARSE, n_blk, 0, recomb_row)] * 4}
    X1, X2 = Xg.copy(), Xg.copy()
    r1, jg1, jp1 = acceptance.accept_pass(eng.forward, X1, bwd, bcnt, bscale, props_one, win, True, budget, start_fwd=fwd, start_fcnt=fcnt, scale=1.0, reverse=False)
    r2, jg2, jp2 = acceptance.accept_pass(eng.forward, X2, bwd, bcnt, bscale, props_dup, win, True, budget, start_fwd=fwd, start_fcnt=fcnt, scale=1.0, reverse=False)
    assert_array_equal(X1, X2)
    assert_allclose(jg1, jg2, rtol=1e-9, atol=1e-10)
    assert_array_equal(jp1, jp2)
    assert r1["guard_shared_tests"] == 1 and r1["guard_rejected"] == 1
    assert r2["guard_rejected"] == 4
    assert r2["guard_traced_blocks"] == r1["guard_traced_blocks"]  # memoized all 3 duplicates
    assert_allclose(r2["guard_shared_switches"], 4.0 * r1["guard_shared_switches"], rtol=1e-9, atol=1e-10)
    # Invalidation on overlapping accepted edit: corrupt founder 2 at block 4 (single-site edit via extra row)
    # so round 0 rejects coarse, accepts fine [4, 5), invalidates the guard memo, and round 1 re-traces coarse.
    X_ov = Xg.copy()
    X_ov[2, 4] = 3
    # Keep fine edit's gain smaller than coarse's by making founder 2 at block 4 match on most sites via missingness.
    ev_ov = ev_g.copy()
    ev_ov[2:, 4 * spb : 5 * spb, :] = 1.0
    ev_ov[2:, 5 * spb :, :] = ev_g[2:, 5 * spb :, :]
    syn_ov = replace(syn_g, evidence=ev_ov)
    ws_ov = B.workspace(syn_ov, resident=True)
    eng_ov = B.engine(ws_ov)
    f_ov, b_ov, fc_ov, bc_ov, _, bs_ov = eng_ov._full_messages(X_ov, True, budget)
    win_ov = eng_ov.window(eng_ov.forward, 3, budget)
    props_ov = {
        4: [
            (acceptance.MOVE_COARSE, n_blk, 0, recomb_row),
            (acceptance.MOVE_FINE, 5, 2, np.array([2], np.int64)),
        ]
    }
    X_ov_got = X_ov.copy()
    r_ov, _, _ = acceptance.accept_pass(eng_ov.forward, X_ov_got, b_ov, bc_ov, bs_ov, props_ov, win_ov, True, budget, start_fwd=f_ov, start_fcnt=fc_ov, scale=1.0, reverse=False)
    # Compare against coarse-only starting from the post-fine panel: round 1 must have re-traced after fine edit.
    X_post = X_ov.copy()
    X_post[2, 4] = 2
    f_po, b_po, fc_po, bc_po, _, bs_po = eng_ov._full_messages(X_post, True, budget)
    r_po, _, _ = acceptance.accept_pass(eng_ov.forward, X_post, b_po, bc_po, bs_po, props_one, win_ov, True, budget, start_fwd=f_po, start_fcnt=fc_po, scale=1.0, reverse=False)
    assert r_ov["fine"] == 1 and r_ov["guard_shared_tests"] == 2
    assert r_ov["guard_traced_blocks"] > r_po["guard_traced_blocks"]  # invalidated and re-traced in round 1
    assert_array_equal(X_ov_got, X_post)


# ---------------------------------------------------------------------------
# L-06: acceptance.py half-window cover clamping
# ---------------------------------------------------------------------------


def test_l06_streaming_cover_clamping_parity_and_bounded_refills():
    syn = B.make_component(44607, founders=3, blocks=48, sites=8, samples=10, switch_rate=0.08, extra_rows=1)
    ws_res = B.workspace(syn, resident=True)
    # capacity = 40 < JUNCTION_REACH (24) * 8 = 192: previously refilled every junction!
    ws_str = B.workspace(syn, resident=False, capacity=40)
    X0 = syn.component.rows.astype(np.int64).copy()
    X0[:, 12:] = X0[[1, 0, 2], 12:]  # induce a suffix exchange
    props = {p: [(acceptance.MOVE_FINE, p + 1, p % 3, np.array([3], np.int64))] for p in range(0, 48, 4)}
    for rev in (False, True):
        eng_r = B.engine(ws_res)
        eng_s = B.engine(ws_str)
        budget = B.team(1)
        Xr, Xs = X0.copy(), X0.copy()
        or_r, or_s = eng_r.forward, eng_s.forward
        fr, br, fcr, bcr, _, bsr = eng_r._full_messages(Xr, False, budget)
        fs, bs, fcs, bcs, _, bss = eng_s._full_messages(Xs, False, budget)
        rr, jgr, jpr = acceptance.accept_pass(or_r, Xr, br, bcr, bsr, props, eng_r.window(or_r, 3, budget), False, budget, start_fwd=fr, start_fcnt=fcr, scale=10.0, reverse=rev)
        rs, jgs, jps = acceptance.accept_pass(or_s, Xs, bs, bcs, bss, props, eng_s.window(or_s, 3, budget), False, budget, start_fwd=fs, start_fcnt=fcs, scale=10.0, reverse=rev)
        assert_array_equal(Xr, Xs)
        assert_allclose(jgr, jgs, rtol=1e-9, atol=1e-10)  # DP gains; above ULP drift
        assert_array_equal(jpr, jps)
        assert rr["exchange"] == rs["exchange"] and rr["fine"] == rs["fine"]
    # Verify clamped cover schedule triggers <= ceil(2 L / cap) + 1 refills in both window orientations.
    for rev_win in (False, True):
        offsets = Orientation(ws_str, rev_win).offsets
        blocks = len(offsets) - 1
        win = ws_str.windows.view(3, reverse=rev_win)
        cap = 40
        refills = 0
        prev_base = -999
        for p in range(blocks):
            p_lo = int(offsets[p])
            p_hi = int(offsets[min(blocks, p + acceptance.JUNCTION_REACH)])
            half_cap = min(cap, max(int(offsets[p + 1]) - p_lo, cap >> 1))
            p_hi = min(p_hi, p_lo + half_cap)
            cover(win, p_lo, p_hi, 0, 10, False)
            cur_base = int(win[8][BASE])
            if cur_base != prev_base:
                refills += 1
                prev_base = cur_base
        assert refills <= 2 * int(offsets[-1]) // cap + 1


# ---------------------------------------------------------------------------
# L-11: lazy suffix permutation parity across chunks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_l11_lazy_suf_perm_matches_flushed_per_junction(guarded, reverse):
    # 36 blocks > 2 * JUNCTION_BATCH (16) to exercise suf_perm carryover across 3 pass_chunk calls.
    syn = B.make_component(44608, founders=4, blocks=36, sites=5, samples=12, switch_rate=0.05, uncalled=0.1, extra_rows=2)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(2)
    X0 = syn.component.rows.astype(np.int64).copy()
    # Inject a 3-cycle and a cancelling swap across blocks spanning chunk boundaries.
    X0[:, 5:14] = X0[[1, 0, 2, 3], 5:14]
    X0[:, 14:22] = X0[[1, 2, 0, 3], 14:22]
    X0[:, 22:30] = X0[[2, 1, 0, 3], 22:30]
    # Also sprinkle wrong rows so fine & coarse proposals fire alongside exchanges.
    X0[0, 3] = 4
    X0[2, 18] = 5
    X0[1, 25:28] = 4
    props = {
        3: [(acceptance.MOVE_FINE, 4, 0, np.array([0], np.int64)), (acceptance.MOVE_FINE, 4, 0, np.array([5], np.int64))],
        17: [(acceptance.MOVE_COARSE, 21, 0, np.array([0, 2, 2, 2], np.int64)), (acceptance.MOVE_FINE, 19, 2, np.array([2], np.int64))],
        18: [(acceptance.MOVE_FINE, 19, 0, np.array([2], np.int64))],
        24: [(acceptance.MOVE_COARSE, 29, 1, np.array([1, 1, 1, 1, 1], np.int64))],
    }
    fwd, bwd, fcnt, bcnt, _, bscale = eng._full_messages(X0, guarded, budget)
    win = eng.window(eng.forward, 4, budget)
    gt = acceptance.gain_cache(64, 12)
    gt[5][acceptance.G_VERIFY] = 1
    gt[5][acceptance.G_STAMP] = 1
    X_got = X0.copy()
    ex_got: list[tuple[int, int, int]] = []
    rec_got, jg_got, jp_got = acceptance.accept_pass(
        eng.forward, X_got, bwd, bcnt, bscale, props, win, guarded, budget,
        start_fwd=fwd, start_fcnt=fcnt, scale=5.0, reverse=reverse, exchanges=ex_got, gain_table=gt,
    )
    assert int(gt[5][acceptance.G_BAD]) == 0
    X_ref, rec_ref, jg_ref, jp_ref, ex_ref = _run_flushed_per_junction(
        eng.forward, X0, bwd, bcnt, bscale, props, win, guarded, budget,
        start_fwd=fwd, start_fcnt=fcnt, scale=5.0, reverse=reverse,
    )
    assert_array_equal(X_got, X_ref)
    assert ex_got == ex_ref
    assert len(ex_got) >= 3  # ensure exchanges actually happened across multiple junctions
    assert_allclose(jg_got, jg_ref, rtol=1e-9, atol=1e-10)  # DP gains; above ULP drift
    assert_array_equal(jp_got, jp_ref)
    for key in ("fine", "coarse", "exchange", "evaluated", "guard_rejected", "guard_shared_tests", "guard_relaxed", "changed_blocks"):
        assert rec_got[key] == rec_ref[key], f"mismatch on {key}: {rec_got[key]} vs {rec_ref[key]}"


def test_l11_optimistic_abort_flushes_suffix_perm():
    syn = B.make_component(44609, founders=3, blocks=12, sites=5, samples=8, switch_rate=0.02, extra_rows=1)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    X0 = syn.component.rows.astype(np.int64).copy()
    X0[:, 3:] = X0[[1, 0, 2], 3:]  # exchange at junction 3
    X0[0, 6:10] = 3  # broken coarse span for physical founder 0 (logical founder 1 after swap at 3)
    props = {6: [(acceptance.MOVE_COARSE, 10, 0, np.array([0, 0, 0, 0], np.int64))]}
    fwd, bwd, _, _, _, bscale = eng._full_messages(X0, False, budget)
    win = eng.window(eng.forward, 3, budget)
    X_got = X0.copy()
    rec_got, jg_got, jp_got = acceptance.accept_pass(
        eng.forward, X_got, bwd, None, bscale, props, win, False, budget, start_fwd=fwd, scale=1.0, reverse=False, optimistic=True
    )
    X_ref, rec_ref, jg_ref, jp_ref, _ = _run_flushed_per_junction(
        eng.forward, X0, bwd, None, bscale, props, win, False, budget, start_fwd=fwd, scale=1.0, reverse=False, optimistic=True
    )
    assert rec_got["lex_abort"] == rec_ref["lex_abort"]
    assert_array_equal(X_got, X_ref)
    assert_array_equal(jp_got, jp_ref)


# ---------------------------------------------------------------------------
# L-13: ahead rolling buffer & chain clean-block early stop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("suf_active", [False, True])
def test_l13_forward_to_and_ensure_chain_early_stop(guarded, suf_active):
    syn = B.make_component(44610, founders=3, blocks=40, sites=6, samples=8, switch_rate=0.05, extra_rows=1)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    X_log = syn.component.rows.astype(np.int64).copy()
    haps_log = eng.forward.haps(X_log)
    perm = np.array([1, 2, 0], np.int64) if suf_active else np.arange(3, dtype=np.int64)
    inv = np.argsort(perm)
    haps_phys = np.ascontiguousarray(haps_log[inv])
    first, second = unordered_pairs(3)
    sp, spi, active = acceptance._state_perms_from_founders(perm, first, second, 3)
    win = eng.window(eng.forward, 3, budget)
    states = len(first)
    f0 = np.zeros((8, states))
    fc0 = np.zeros((8, states))
    acc = np.zeros(len(acceptance.ACC_KEYS))
    ref_fv, ref_fc = (
        messages.forward_boundaries_lex(haps_log, win, ws.offsets, f0, fc0, 0, 40)
        if guarded
        else (messages.forward_boundaries(haps_log, win, ws.offsets, f0, 0, 40), np.zeros((1, 1, 1)))
    )
    ahead = acceptance.Ahead(False, 0, -1, np.zeros((1, 1, 1)), np.zeros((1, 1, 1)))
    alloc_ids = set()
    for need in range(2, 40, 2):
        ahead = acceptance._forward_to_impl(ahead, np.int64(0), np.int64(need), f0, fc0, haps_phys, win, ws.offsets, guarded, acc, active, sp, spi)
        alloc_ids.add(ahead.values.__array_interface__["data"][0])
        assert_allclose(ahead.values[need - ahead.start], ref_fv[need], rtol=1e-9, atol=1e-10)
        if guarded:
            assert_allclose(ahead.counts[need - ahead.start], ref_fc[need], rtol=1e-9, atol=1e-10)
    assert len(alloc_ids) < 10  # geometric growth reuses buffer in place (vs 19 reallocs for concat)
    # Truncate and re-extend after advancing p.
    ahead = acceptance._truncate_ahead(ahead, np.int64(15))
    ahead = acceptance._forward_to_impl(ahead, np.int64(10), np.int64(30), ref_fv[10], ref_fc[10] if guarded else fc0, haps_phys, win, ws.offsets, guarded, acc, active, sp, spi)
    for b in range(10, 31):
        assert_allclose(ahead.values[b - ahead.start], ref_fv[b], rtol=1e-9, atol=1e-10)
    # _ensure_chain_impl early stop on p2 > frontier (edit only blocks 36..39, keep 0..35 clean).
    _, bwd, _, bcnt, _, _ = eng._full_messages(X_log, guarded, budget)
    bwd.clear()
    stored = bwd.source(private_view=True)
    gperm = np.arange(states, dtype=np.int64)
    clean = np.zeros(40, np.bool_)
    empty_old = acceptance.Chain(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
    ch = acceptance.Chain(False, np.int64(0), np.int64(0), np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
    ch, _ = acceptance._ensure_chain_impl(
        ch, empty_old, clean, np.int64(36), np.int64(0), haps_phys, win, ws.offsets, stored, bcnt if guarded else np.zeros((1, 1, 1)), gperm, guarded, acc, active, sp, spi
    )
    old_ch = ch
    clean[0:36] = True
    # Edit blocks 37..39 (p2 = 40 > frontier = 36).
    for bx in (37, 38, 39):
        X_log[0, bx] = 3
        haps_log[0, ws.offsets[bx] : ws.offsets[bx + 1]] = eng.forward.leaves[bx][3]
        haps_phys[perm[0], ws.offsets[bx] : ws.offsets[bx + 1]] = eng.forward.leaves[bx][3]
    ch_inv = acceptance.Chain(False, ch.start, ch.end, ch.values, ch.counts, ch.scales)
    before_blk = acc[acceptance._A_CHAIN]
    ch_new, _ = acceptance._ensure_chain_impl(
        ch_inv, old_ch, clean, np.int64(40), np.int64(0), haps_phys, win, ws.offsets, stored, bcnt if guarded else np.zeros((1, 1, 1)), gperm, guarded, acc, active, sp, spi
    )
    computed = acc[acceptance._A_CHAIN] - before_blk
    end40, end40_c = stored[0][40], (bcnt[40] if guarded else np.zeros((1, 1)))
    if guarded:
        rv, rc, rs = messages.backward_chain_lex(haps_log, win, ws.offsets, end40, end40_c, gperm, 0, 40)
        assert_allclose(ch_new.counts, rc, rtol=1e-9, atol=1e-10)  # DP switch costs; above ULP drift
    else:
        rv, rs = messages.backward_chain(haps_log, win, ws.offsets, end40, gperm, 0, 40)
    assert_allclose(ch_new.values, rv, rtol=1e-9, atol=1e-10)  # DP backward messages; above ULP drift
    assert_allclose(ch_new.scales, rs, rtol=1e-9, atol=1e-10)
    if not guarded:
        assert computed < 40, f"expected early stop on clean [0, 36), computed {computed}/40 blocks"
    # For guarded=True (where unnormalised switch counts shift when a sample uses the edited founder on
    # [37, 40)), verify full early-stop skipping on a component whose samples carry only (1, 2) on [36, 40).
    if guarded:
        lbl_q = np.ones((8, 2, 40), np.int64)
        lbl_q[:, 1, :] = 2
        syn_q = B.make_component(44613, founders=3, blocks=40, sites=6, samples=8, error=0.01, labels=lbl_q, extra_rows=1)
        ws_q = B.workspace(syn_q)
        eng_q = B.engine(ws_q)
        Xq = syn_q.component.rows.astype(np.int64).copy()
        hq_log = eng_q.forward.haps(Xq)
        hq_phys = np.ascontiguousarray(hq_log[inv])
        _, bwd_q, _, bcnt_q, _, _ = eng_q._full_messages(Xq, True, budget)
        bwd_q.clear()
        st_q = bwd_q.source(private_view=True)
        win_q = eng_q.window(eng_q.forward, 3, budget)
        cl_q = np.zeros(40, np.bool_)
        ch_q, _ = acceptance._ensure_chain_impl(
            empty_old, empty_old, cl_q, np.int64(36), np.int64(0), hq_phys, win_q, ws_q.offsets, st_q, bcnt_q, gperm, True, acc, active, sp, spi
        )
        old_q = ch_q
        cl_q[0:36] = True
        for bx in (37, 38, 39):
            hq_log[0, ws_q.offsets[bx] : ws_q.offsets[bx + 1]] = eng_q.forward.leaves[bx][3]
            hq_phys[perm[0], ws_q.offsets[bx] : ws_q.offsets[bx + 1]] = eng_q.forward.leaves[bx][3]
        ch_qi = acceptance.Chain(False, ch_q.start, ch_q.end, ch_q.values, ch_q.counts, ch_q.scales)
        b0 = acc[acceptance._A_CHAIN]
        ch_qn, _ = acceptance._ensure_chain_impl(
            ch_qi, old_q, cl_q, np.int64(40), np.int64(0), hq_phys, win_q, ws_q.offsets, st_q, bcnt_q, gperm, True, acc, active, sp, spi
        )
        comp_q = acc[acceptance._A_CHAIN] - b0
        rvq, rcq, rsq = messages.backward_chain_lex(hq_log, win_q, ws_q.offsets, st_q[0][40], bcnt_q[40], gperm, 0, 40)
        assert_allclose(ch_qn.values, rvq, rtol=1e-9, atol=1e-10)
        assert_allclose(ch_qn.counts, rcq, rtol=1e-9, atol=1e-10)
        assert_allclose(ch_qn.scales, rsq, rtol=1e-9, atol=1e-10)
        assert comp_q < 40, f"expected guarded early stop on clean [0, 36), computed {comp_q}/40 blocks"
    # Interior edit p2 <= frontier (edit block 25, keeping [0, 25) clean and reusing suffix [26, 40]).
    old_int = ch_new
    clean[:] = True
    clean[25] = False
    haps_log[0, ws.offsets[25] : ws.offsets[26]] = eng.forward.leaves[25][3]
    haps_phys[perm[0], ws.offsets[25] : ws.offsets[26]] = eng.forward.leaves[25][3]
    ch_trim = acceptance._chain_from(ch_new, np.int64(26), guarded)
    ch_int, _ = acceptance._ensure_chain_impl(
        ch_trim, old_int, clean, np.int64(40), np.int64(0), haps_phys, win, ws.offsets, stored, bcnt if guarded else np.zeros((1, 1, 1)), gperm, guarded, acc, active, sp, spi
    )
    if guarded:
        rvi, rci, rsi = messages.backward_chain_lex(haps_log, win, ws.offsets, end40, end40_c, gperm, 0, 40)
        assert_allclose(ch_int.counts, rci, rtol=1e-9, atol=1e-10)
    else:
        rvi, rsi = messages.backward_chain(haps_log, win, ws.offsets, end40, gperm, 0, 40)
    assert_allclose(ch_int.values, rvi, rtol=1e-9, atol=1e-10)
    assert_allclose(ch_int.scales, rsi, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# L-14: diff tree, _exchange_winner_impl, _rank_moves mergesort
# ---------------------------------------------------------------------------


def test_l14_diff_tree_exchange_winner_and_rank_moves_parity():
    rng = np.random.default_rng(44611)
    K, blocks = 5, 200
    X = rng.integers(0, 3, size=(K, blocks), dtype=np.int64)
    tree_p, tree = acceptance._diff_tree_build(X)
    for _ in range(40):
        r = int(rng.integers(0, K))
        bx = int(rng.integers(0, blocks))
        X[r, bx] = int(rng.integers(0, 3))
        acceptance._diff_tree_update_row(tree, tree_p, X, r, bx)
    col = 128
    X[:, col] = X[rng.permutation(K), col]
    acceptance._diff_tree_update_col(tree, tree_p, X, col)
    for _ in range(200):
        u, v = int(rng.integers(0, K)), int(rng.integers(0, K))
        st = int(rng.choice([0, 1, 63, 64, 65, 127, 128, 199, 200, int(rng.integers(0, blocks))]))
        lim = int(rng.integers(st, blocks + 1))
        got = int(acceptance._first_diff(X, u, v, st, lim, True, tree_p, tree))
        ref = lim
        for x in range(st, lim):
            if X[u, x] != X[v, x]:
                ref = x
                break
        assert got == ref
    # _exchange_winner_impl vs orders._exchange_winner with lazy suf_perm.
    from haplotype_reconstruction.science.assembly.refinement.gains import exchange_pairs

    pa, pb = exchange_pairs(K)
    for trial in range(50):
        X_log = rng.integers(0, 2, size=(K, blocks), dtype=np.int64)
        X_log[:, :130] = 0  # force deep comparison across 64-bit word boundaries
        p = int(rng.integers(1, blocks))
        perm = rng.permutation(K).astype(np.int64)
        inv = np.argsort(perm)
        X_phys = X_log.copy()
        X_phys[:, p:] = X_log[inv, p:]
        tp, tr = acceptance._diff_tree_build(X_phys)
        gains = rng.choice(np.array([-1.0, 0.0, 0.5, 0.5005, 0.501, 0.502, 1.0]), size=len(pa))
        q = float(rng.choice([0.0, 1e-3, 1.0]))
        floor = -np.inf if trial % 2 == 0 else 0.0
        rev = bool(trial % 3 == 0)
        ref_w = orders._exchange_winner(gains, pa, pb, X_log, p, q, floor, rev)
        got_w = acceptance._exchange_winner_impl(gains, pa, pb, X_phys, p, q, floor, rev, perm, True, True, tp, tr)
        assert got_w == ref_w
    # _rank_moves_impl vs naive insertion sort + orders._move_cmp.
    for trial in range(50):
        X_log = rng.integers(0, 2, size=(K, blocks), dtype=np.int64)
        X_log[:, :140] = 0
        p = int(rng.integers(0, blocks - 10))
        perm = rng.permutation(K).astype(np.int64)
        inv = np.argsort(perm)
        X_phys = X_log.copy()
        X_phys[:, p:] = X_log[inv, p:]
        tp, tr = acceptance._diff_tree_build(X_phys)
        n = int(rng.integers(0, 25))
        it_k = rng.integers(0, K, size=n, dtype=np.int64)
        it_p1 = rng.integers(p, blocks - 1, size=n, dtype=np.int64)
        it_p2 = np.minimum(blocks, it_p1 + rng.integers(1, 8, size=n, dtype=np.int64))
        rows_list = [rng.integers(0, 2, size=int(it_p2[i] - it_p1[i]), dtype=np.int64) for i in range(n)]
        it_rs = np.zeros(n, np.int64)
        for i in range(1, n):
            it_rs[i] = it_rs[i - 1] + len(rows_list[i - 1])
        cand_rows = np.concatenate(rows_list) if rows_list else np.zeros(0, np.int64)
        it_cand = np.arange(n, dtype=np.int64)
        gain = rng.choice(np.array([1.0, 1.001, 1.002, 1.003, 1.004, 1.005, 1.01, 2.0]), size=n)
        q = float(rng.choice([0.0, 0.0015, 0.01]))
        rev = bool(trial % 2 == 1)
        ord_got = np.arange(n, dtype=np.int64)
        cs_got = np.ones(max(n, 1), np.int64)
        acc_got = np.zeros(len(acceptance.ACC_KEYS))
        acceptance._rank_moves_impl(
            ord_got, n, gain, X_phys, cand_rows, it_k, it_p1, it_p2, it_rs, it_cand, q, cs_got, acc_got, rev,
            p, perm, True, True, tp, tr, False,
        )
        # Naive insertion sort reference matching original _rank_moves.
        ord_ref = np.arange(n, dtype=np.int64)
        cs_ref = np.ones(max(n, 1), np.int64)
        wide_ref = 0

        def _before(u, v, by_val):
            if by_val and gain[u] != gain[v]:
                return gain[u] > gain[v]
            return (
                orders._move_cmp(
                    X_log, cand_rows, it_k[u], it_p1[u], it_p2[u], it_rs[u], it_cand[u],
                    it_k[v], it_p1[v], it_p2[v], it_rs[v], it_cand[v], rev,
                )
                < 0
            )

        for i in range(1, n):
            j = i
            while j > 0 and _before(ord_ref[j], ord_ref[j - 1], True):
                ord_ref[j - 1], ord_ref[j] = ord_ref[j], ord_ref[j - 1]
                j -= 1
        st = 0
        while st < n:
            en = st + 1
            while en < n and gain[ord_ref[en - 1]] - gain[ord_ref[en]] <= q:
                en += 1
            if en - st > 1:
                if gain[ord_ref[st]] - gain[ord_ref[en - 1]] > acceptance.WIDE_QUANTA * q:
                    wide_ref += 1
                else:
                    for i in range(st + 1, en):
                        j = i
                        while j > st and _before(ord_ref[j], ord_ref[j - 1], False):
                            ord_ref[j - 1], ord_ref[j] = ord_ref[j], ord_ref[j - 1]
                            j -= 1
            cs_ref[st:en] = en - st
            st = en
        assert_array_equal(ord_got, ord_ref)
        assert_array_equal(cs_got[:n], cs_ref[:n])
        assert int(acc_got[acceptance._A_TIE_WIDE]) == wide_ref
    # Scaling: all-tied n = 600, B = 2000, K = 10 identical rows.
    Xb = np.zeros((10, 2000), np.int64)
    n_b = 600
    kb = rng.integers(0, 10, size=n_b, dtype=np.int64)
    p1b = np.full(n_b, 1990, np.int64)
    p2b = np.full(n_b, 1994, np.int64)
    rsb = np.arange(0, 4 * n_b, 4, dtype=np.int64)
    crb = rng.integers(0, 2, size=4 * n_b, dtype=np.int64)
    icb = np.arange(n_b, dtype=np.int64)
    gb = np.ones(n_b)
    ob = np.arange(n_b, dtype=np.int64)
    csb = np.ones(n_b, np.int64)
    ab = np.zeros(len(acceptance.ACC_KEYS))
    t0 = time.perf_counter()
    acceptance._rank_moves(ob, n_b, gb, Xb, crb, kb, p1b, p2b, rsb, icb, 0.01, csb, ab, False)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"_rank_moves all-tied scaling took {elapsed:.3f}s"


def test_zero_undeclared_overloads_guard_and_acceptance():
    for mod in (guard, acceptance):
        for decl in core_kernels.declarations():
            if decl.module != mod.__name__ or not decl.overloads:
                continue
            undeclared = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"
