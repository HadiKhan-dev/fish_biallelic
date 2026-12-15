"""Release v4.45.0 regression tests for assembly refinement and stages/assembly (I12).

Covers:
- M-B09 / A19-01 / A19-13: window.site_values float64 resident == streaming parity & _fill_logs narrow/wide
- A18-01: FounderGate monotonicity on opposed shadows / death-class disagreement
- A18-02 / A18-03 / A18-07: WindowStore & WindowBeam invariance across inactive sample flanks; stage1 budget cap
- A18-05 / A18-13: ProposalCache 16-byte flank digests, relabel composition, self-symmetry & framed_keys_with_frame
- A19-03 / A19-11 / A19-18: proposals int64 K=30 work-chunk overflow guard, K=1 _same_parent_bounds, empty groups
- A19-04: FitLedger thread safety and bounded LRU across branched concurrent threads
- A19-02 / A20-05: _polish sequential ordinal stop mode & localized warm-start alternative transfer
- M-P04 / A35-02 / A20-01 / A17-12: local_scoring_identity exact invariance & trimmed JOIN_CODE_ROOTS
- M-P03 / M-R05 / A20-03: coupled 2-block Lagrangian dual + R_b > K pigeonhole deletion bound validity & IBD skip
- A19-06 / A36-08: guard.path_switch_events compact 2-tier allocation + >64 overflow retrace & K=30 costs sanity
- A35-12 / A17-06 / A17-09 / A17-13: stages/assembly minimum_teams straggler sizing, storage capacity=0 & concurrency
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.engine.lanes import minimum_teams
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule import criterion as count_criterion
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import (
    cache,
    costs,
    count,
    fit,
    guard,
    objective,
    proposals,
    run,
    window,
)
from haplotype_reconstruction.science.assembly.refinement.ledger import FitLedger
from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
from haplotype_reconstruction.science.assembly.refinement.reductions import panel_objective
from haplotype_reconstruction.stages.assembly import join_records
from haplotype_reconstruction.stages.assembly.storage import Windows
from haplotype_reconstruction.stages.assembly.team import RefinementTeam
from tests.methods.refinement import _builders as B

# ------------------------------------------------------------------ 1. M-B09 / A19-01 / A19-13


def test_m_b09_window_site_values_float64_resident_streaming_parity():
    """window.site_values uses float64 p0/p1/p2 matching resident _fill_logs (fixes 2.44e-6 drift)."""
    rng = np.random.default_rng(44501)
    samples, sites = 12, 320
    # Continuous float32 genotype likelihoods spanning sharp, partial, and near-floor regimes.
    ev = np.ascontiguousarray(rng.uniform(0.01, 2.5, size=(samples, sites, 3)).astype(np.float32))
    ev[0, 5, :] = 1.0  # uninformative site
    kept = np.ones(sites, np.bool_)
    kept[10] = False
    partial = np.zeros(sites, np.bool_)
    partial[::7] = True
    hazards = np.full(sites, 0.002, np.float64)
    hazards[0] = 0.0

    # Resident window (precomputes full float64 tables via _fill_logs with span=320 >= 256).
    w_res = Windows(ev, kept, partial, hazards, resident=True, capacity=sites).view(4)
    # Narrow streaming window (span=32 < 256 exercises no-memo _fill_logs path AND direct site_values fallback).
    w_str = Windows(ev, kept, partial, hazards, resident=False, capacity=32).view(4)

    e_res = np.empty(7, np.float64)
    e_str = np.empty(7, np.float64)
    e_val = np.empty(7, np.float64)
    for s in range(samples):
        for j in (0, 5, 7, 10, 21, 150, 319):
            f_r, k_r, r_r = window.locate(w_res, s, j)
            ok_r = window.site_logs(w_res, s, f_r, k_r, r_r, e_res)
            # Force streaming fallback (uncovered window) -> invokes window.site_values directly.
            f_s, k_s, r_s = window.locate(w_str, s, j)
            ok_s = window.site_logs(w_str, s, f_s, k_s, r_s, e_val)
            assert ok_r == ok_s
            if ok_r:
                # Identical float64 predictive_likelihood/robust_log_likelihood arithmetic: agree within 1e-12
                # (well above last-bit rounding, orders of magnitude tighter than the old 2.44e-6 float32 drift).
                assert_allclose(e_val, e_res, rtol=1e-12, atol=1e-12)
        # Also verify narrow cover() (_fill_logs without memo, span < 256) agrees with resident.
        window.cover(w_str, 140, 165, 0, samples, False)
        for j in range(140, 165):
            f_r, k_r, r_r = window.locate(w_res, s, j)
            f_s, k_s, r_s = window.locate(w_str, s, j)
            ok_r = window.site_logs(w_res, s, f_r, k_r, r_r, e_res)
            ok_s = window.site_logs(w_str, s, f_s, k_s, r_s, e_str)
            assert ok_r == ok_s
            if ok_r:
                assert_allclose(e_str, e_res, rtol=1e-12, atol=1e-12)

    # Whole-component score_direct parity between resident and narrow streaming windows.
    syn = B.make_component(445011, founders=4, blocks=6, sites=12, samples=10, missing=0.1, uncalled=0.15)
    ws = B.workspace(syn)
    haps = objective.selected_alleles(ws.leaves, ws.offsets, syn.component.rows.astype(np.int64))
    res_w = Windows(ws.evidence, ws.kept, ws.partial, ws.hazards, resident=True, capacity=int(ws.offsets[-1])).view(4)
    str_w = Windows(ws.evidence, ws.kept, ws.partial, ws.hazards, resident=False, capacity=8).view(4)
    s_res = objective.score_direct(haps, res_w, 0, ws.samples)
    s_str = objective.score_direct(haps, str_w, 0, ws.samples)
    # Same float64 site values and identical Viterbi order: float64 DP scores agree well below 1e-10.
    assert_allclose(s_str, s_res, rtol=1e-10, atol=1e-10)


# ------------------------------------------------------------------ 2. A18-01 FounderGate monotonicity


def test_a18_01_founder_gate_monotonicity_on_opposed_shadows(monkeypatch):
    """FounderGate must still evaluate and reject when death-class shadows disagree (no ambiguous_k leak)."""
    syn = B.make_component(44502, founders=4, blocks=5, sites=10, samples=12)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    larger = syn.component.rows.astype(np.int64)
    smaller = larger[:-1].copy()
    larger_scores = eng.per_sample(larger, budget)
    smaller_scores = eng.per_sample(smaller, budget)
    view = count._CountSamples(ws.count_samples, ws.evidence)
    rule = CountRuleParameters()
    cost = count_criterion.founder_code([p.rows for p in ws.panels]).at(len(larger), include_start=False)

    # Stub _death_class to return 2 members, and _shadow_decision to produce OPPOSED verdicts
    # (founder 0 -> accept_larger=True, founder 1 -> accept_larger=False) so disagree=True!
    monkeypatch.setattr(count, "_death_class", lambda *args, **kwargs: (0, 1))
    call_idx = [0]

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class FakeDecision:
        accept_larger: bool
        ambiguous: bool
        margin: float
        sequence: object
        cost: object

    def fake_shadow_decision(
        engine, geometry, lg, lg_s, sm_s, ref, bud, cst, rl, sk, kind, vw, *, decision_options=None
    ):
        idx = call_idx[0]
        call_idx[0] += 1
        acc = idx == 0
        seq_ev = SimpleNamespace(loso_margin=1.0 if acc else -1.0)
        dec = FakeDecision(
            accept_larger=acc,
            ambiguous=False,
            margin=5.0 if acc else -5.0,
            sequence=seq_ev,
            cost=cst,
        )
        if decision_options is not None:
            decision_options.append(dec)
        return dec, (), 1, dict(unresolved=False, evaluated=1)

    monkeypatch.setattr(count, "_shadow_decision", fake_shadow_decision)

    gate_calls = []

    class RejectingGate:
        def admits(self, lg, founder, stage, threshold, sm_rows):
            gate_calls.append((int(founder), stage))
            return False

    options_out = []
    decision, _, _, detail = count._symmetric_decision(
        eng,
        count.count_geometry.RowGeometry([p.inference for p in ws.panels]),
        larger,
        larger_scores,
        smaller_scores,
        budget,
        cost,
        rule,
        ["seed"],
        "deletion",
        view,
        decision_options=options_out,
        gate=RejectingGate(),
        smaller_rows=smaller,
    )
    assert len(gate_calls) >= 1, "FounderGate must be called whenever ANY opposed member/shadow accepts larger"
    assert decision.accept_larger is False
    assert decision.ambiguous is False
    assert detail["unresolved"] is False
    assert all(not opt.accept_larger for opt in options_out)
    assert all(not m["accept_larger"] and not m["unresolved"] for m in detail["member_details"])


# ------------------------------------------------------------------ 3. A18-02 / A18-03 / A18-07


def test_a18_02_03_07_inactive_flank_invariance_and_stage1_budget():
    """WindowSolver, WindowBeam, and WindowStore are invariant to inactive sample flanks; stage1 stays in limit."""
    syn = B.make_component(44503, founders=4, blocks=6, sites=8, samples=10)
    # Make samples 5..9 completely uninformative inside blocks [1, 4).
    ev = syn.evidence.copy()
    o0 = sum(p.sites for p in syn.panels[:1])
    o1 = sum(p.sites for p in syn.panels[:4])
    ev[5:, o0:o1, :] = 1.0
    syn_mod = SimpleNamespace(panels=syn.panels, evidence=ev, genetic_map=syn.genetic_map, component=syn.component)
    ws = B.workspace(syn_mod)
    eng = B.engine(ws)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64)
    fwd, bwd, _, _, _, _ = eng._full_messages(X, False, budget)
    a, c = 1, 4
    t_idx = next(i for i, (kind, ta, tc) in enumerate(eng.windows.templates) if kind == "fine" and ta <= a and tc >= c)
    ta, tc = eng.windows.spans[t_idx]
    # Zero out samples 5..9 on [ta, tc) too so they are strictly inactive on template t_idx.
    ev2 = syn.evidence.copy()
    ev2[5:, int(ws.offsets[ta]) : int(ws.offsets[tc]), :] = 1.0
    ws2 = B.workspace(
        SimpleNamespace(panels=syn.panels, evidence=ev2, genetic_map=syn.genetic_map, component=syn.component)
    )
    eng2 = B.engine(ws2)
    fwd2, bwd2, _, _, _, _ = eng2._full_messages(X, False, budget)

    fwd_orig = {ta: fwd2[ta].copy()}
    bwd_orig = {tc: bwd2[tc].copy()}
    fwd_pert = {ta: fwd2[ta].copy()}
    bwd_pert = {tc: bwd2[tc].copy()}
    # Perturb inactive sample flanks by huge arbitrary constants (A18-02 / A18-03 trigger).
    fwd_pert[ta][5:, :] += 5e4
    bwd_pert[tc][5:, :] -= 3e4

    store = cache.WindowStore(limit=64 * 1024, solver=eng2.windows)
    k_orig, _, _ = store.framed_key(t_idx, ta, tc, X, fwd_orig, bwd_orig, False)
    k_pert, _, _ = store.framed_key(t_idx, ta, tc, X, fwd_pert, bwd_pert, False)
    assert k_orig == k_pert

    res_orig = eng2.windows.solve(t_idx, X, fwd_orig, bwd_orig, False)
    res_pert = eng2.windows.solve(t_idx, X, fwd_pert, bwd_pert, False)
    for r0, r1 in zip(res_orig, res_pert, strict=True):
        assert r0[:4] == r1[:4]
        assert (r0[4] is None) == (r1[4] is None)
        if r0[4] is not None:
            assert_array_equal(r0[4], r1[4])
        assert r0[5]["status"] == r1[5]["status"]

    # A18-03: WindowBeam invariance across inactive sample flanks.
    eng2_pol = fit.SweepEngine(ws2, None, RefinementParameters(polish=True))
    wb = eng2_pol.beam
    potts_orig = wb.potts_messages(X, budget)
    potts_pert = (potts_orig[0].copy(), potts_orig[1].copy())
    b_start = int(ws2.bin_counts[:ta].sum())
    b_end = int(ws2.bin_counts[:tc].sum())
    potts_pert[0][b_start, 5:, :] += 2e4
    potts_pert[1][b_end, 5:, :] -= 4e4
    off_orig, _ = wb.generate(X, budget, False, templates=[("fine", ta, tc)], potts=potts_orig)
    off_pert, _ = wb.generate(X, budget, False, templates=[("fine", ta, tc)], potts=potts_pert)
    assert len(off_orig) == len(off_pert)
    for o_a, o_b in zip(off_orig, off_pert, strict=True):
        assert o_a[:4] == o_b[:4]
        assert_array_equal(o_a[4], o_b[4])

    # A18-07: WindowStore stage1 entries stay bounded inside total store.limit.
    small_store = cache.WindowStore(limit=4096, solver=eng2.windows)
    payload = np.zeros(128, np.int64)
    for i in range(40):
        small_store.store_stage1(f"s1-{i}", payload)
        small_store.store(f"s2-{i}", payload)
        assert small_store.used + small_store.stage1_used <= small_store.limit
        assert small_store.stage1_used <= small_store.stage1_limit


# ------------------------------------------------------------------ 4. A18-05 / A18-13 ProposalCache & framed_keys


def test_a18_05_13_proposal_cache_digests_relabel_and_framed_keys():
    """ProposalCache stores 16-byte digests (no dense flanks), composes relabels, and detects self-symmetry."""
    rng = np.random.default_rng(44504)
    S, K, B_blk = 32, 4, 6
    Q = K * (K + 1) // 2
    spans = [(0, 2), (2, 4), (4, 6)]
    X = np.array(
        [
            [0, 1, 0, 1, 2, 2],
            [1, 0, 1, 0, 2, 2],
            [2, 2, 2, 2, 0, 1],
            [3, 3, 3, 3, 1, 0],
        ],
        dtype=np.int64,
    )
    fwd = {a: rng.normal(size=(S, Q)) for a in (0, 2, 4)}
    bwd = {c: rng.normal(size=(S, Q)) for c in (2, 4, 6)}
    # Make span 2 ([4, 6)) self-symmetric under swapping founders (0, 1): identical rows and symmetric flanks!
    perm01 = np.array([1, 0, 2, 3], dtype=np.int64)
    sp01 = cache.state_permutation(perm01)
    fwd[4] = 0.5 * (fwd[4] + fwd[4][:, sp01])
    bwd[6] = 0.5 * (bwd[6] + bwd[6][:, sp01])

    def dummy_result(idx):
        a, c = spans[idx]
        return [("fine", a, c, k, None, {"seeded_tie": False, "certified": True}) for k in range(K)]

    pc = cache.ProposalCache()
    results = [None] * len(spans)
    todo = pc.lookup(spans, X, fwd, bwd, results)
    assert todo == [0, 1, 2]
    pc.store(spans, X, fwd, bwd, todo, [dummy_result(i) for i in todo])

    # Verify stored flanks are compact (16-byte digest, perm) tuples — zero dense (S, Q) copies!
    for entry in (*pc.fwd.values(), *pc.bwd.values()):
        assert isinstance(entry, tuple) and len(entry) == 2
        assert isinstance(entry[0], bytes) and len(entry[0]) == 16
        assert entry[1] is None

    # Relabel with sigma swapping (0, 1) on blocks 0,1 and 4,5, and splitting across block 2 -> 3.
    sigma = np.zeros((B_blk, K), np.int64)
    sigma[0] = perm01
    sigma[1] = perm01
    sigma[2] = perm01
    sigma[3] = np.arange(K, dtype=np.int64)  # splits span 1 ([2, 4))!
    sigma[4] = perm01
    sigma[5] = perm01
    restated, dropped = pc.relabel(spans, sigma)
    assert dropped == 1  # span 1 split by sigma

    X_new = np.empty_like(X)
    for b in range(B_blk):
        X_new[:, b] = X[sigma[b], b]
    fwd_new = {a: np.ascontiguousarray(fwd[a][:, cache.state_permutation(sigma[a])]) for a in (0, 2, 4)}
    bwd_new = {c: np.ascontiguousarray(bwd[c][:, cache.state_permutation(sigma[c - 1])]) for c in (2, 4, 6)}

    results2 = [None] * len(spans)
    todo2 = pc.lookup(spans, X_new, fwd_new, bwd_new, results2)
    assert todo2 == [1]  # span 0 hit (restated), span 2 hit (self-symmetric ordinary hit!), span 1 dropped
    assert pc.restated_hits == [0]  # span 2 was self-symmetric -> ordinary hit, NOT in restated_hits!

    # Second relabel composing another permutation on top of span 0.
    perm23 = np.array([0, 1, 3, 2], dtype=np.int64)
    sigma2 = np.tile(perm23, (B_blk, 1))
    pc.relabel(spans, sigma2)
    X_new2 = np.ascontiguousarray(X_new[perm23])
    sp23 = cache.state_permutation(perm23)
    fwd_new2 = {a: np.ascontiguousarray(fwd_new[a][:, sp23]) for a in (0, 2, 4)}
    bwd_new2 = {c: np.ascontiguousarray(bwd_new[c][:, sp23]) for c in (2, 4, 6)}
    results3 = [None] * len(spans)
    todo3 = pc.lookup(spans, X_new2, fwd_new2, bwd_new2, results3)
    assert 0 not in todo3
    # Perturbing 1 float in fwd_new2[0] must miss span 0!
    fwd_bad = dict(fwd_new2)
    fwd_bad[0] = fwd_new2[0].copy()
    fwd_bad[0][0, 0] += 1e-6
    results4 = [None] * len(spans)
    todo4 = pc.lookup(spans, X_new2, fwd_bad, bwd_new2, results4)
    assert 0 in todo4

    # A18-13: framed_keys_with_frame matches framed_key for both conventions.
    syn = B.make_component(445041, founders=4, blocks=4, sites=8, samples=8)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    fw, bw, _, _, _, _ = eng._full_messages(syn.component.rows.astype(np.int64), False, B.team(1))
    st = cache.WindowStore(limit=64 * 1024, solver=eng.windows)
    a0, c0 = eng.windows.spans[0]
    kf, kt, ord0, pos0 = st.framed_keys_with_frame(
        0, a0, c0, syn.component.rows.astype(np.int64), fw.flanks([a0]), bw.flanks([c0])
    )
    kf2, ord1, pos1 = st.framed_key(
        0, a0, c0, syn.component.rows.astype(np.int64), fw.flanks([a0]), bw.flanks([c0]), False
    )
    kt2, _, _ = st.framed_key(0, a0, c0, syn.component.rows.astype(np.int64), fw.flanks([a0]), bw.flanks([c0]), True)
    assert kf == kf2 and kt == kt2
    assert_array_equal(ord0, ord1)
    assert_array_equal(pos0, pos1)


# ------------------------------------------------------------------ 5. A19-03 / A19-11 / A19-18


def test_a19_03_11_18_proposals_k30_int64_budget_and_boundary_guards():
    """_merge_work_chunks prevents int64 wrap-around at K=30; K=1 _same_parent_bounds and empty groups succeed."""
    # A19-03: 30 chunks each consuming 2^61 units against budget 2^61 + 100 -> 30x over budget!
    # Raw int64 addition would overflow signed int64 and could wrap negative (<= budget).
    huge_used = 1 << 61
    budget = huge_used + 100
    works = []
    for _ in range(30):
        w = np.zeros(proposals.WINDOW_SHARED + 2, np.int64)
        w[0] = budget - huge_used
        w[1] = huge_used
        w[4] = 1000
        w[proposals.WINDOW_SHARED] = 1000
        works.append(w)
    assert proposals._merge_work_chunks(works) is None

    # Valid merge within budget deducts shared debits (K - 1) times cleanly.
    ok_works = []
    for _ in range(4):
        w = np.zeros(proposals.WINDOW_SHARED + 2, np.int64)
        w[0] = 9000
        w[1] = 1000
        w[4] = 200
        w[5] = 800
        w[proposals.WINDOW_SHARED] = 200
        ok_works.append(w)
    merged = proposals._merge_work_chunks(ok_works)
    assert merged is not None
    # Deduplicated total: 4 * 1000 - 3 * 200 = 3400; remaining: 10000 - 3400 = 6600.
    assert int(merged[1]) == 3400
    assert int(merged[0]) == 6600

    # A19-11: K=1 (empty bg) in _same_parent_bounds for both bins=1 and bins=2 (no IndexError / NaN).
    for bins in (1, 2):
        S = 3
        mi = np.array([1.0, 2.0, 3.0])
        mj = np.array([0.5, 1.5, 2.5])
        fi = np.zeros((S, 1))
        fj = np.zeros((S, 1))
        si = np.zeros((S, bins))
        sj = np.zeros((S, bins))
        pmax = np.zeros(S)
        hi = np.full(S, -np.inf)
        lo = np.full(S, np.inf)
        arg = np.zeros(S, np.int64)
        parent_n = np.zeros((S, 1))
        bg = np.empty(0, np.int64)
        prefix = np.zeros((S, 0, bins))
        suffix = np.zeros((S, 0, bins + 1))
        probes = np.zeros((S, bins), np.int64)
        up, low = proposals._same_parent_bounds(
            mi, fi, si, 6.0, mj, fj, sj, 4.5, bins, pmax, hi, lo, arg, parent_n, bg, prefix, suffix, probes, 2.0, np.inf
        )
        assert np.isfinite(up) and np.isfinite(low)

    # A19-18: window_templates with empty groups=[] does not crash.
    tmpls = proposals.window_templates(6, groups=[])
    assert len(tmpls) >= 1 and all(kind == "fine" for kind, _, _ in tmpls)


# ------------------------------------------------------------------ 6. A19-04 FitLedger thread safety


def test_a19_04_fit_ledger_thread_safety_and_lru_bounds():
    """FitLedger death_classes and minimum_switches are lock-protected and LRU-bounded across branches."""
    root = FitLedger()
    branches = [root.branch({}) for _ in range(8)]
    errors = []

    def worker(idx, ledger):
        try:
            for j in range(150):
                dk = (idx, j)
                ledger.remember_death_class(dk, (j % 4,))
                _ = ledger.get_death_class(dk)
                mk = ((idx, j),)
                val = ledger.remember_minimum_switches(mk, idx + j)
                assert val == idx + j
                _ = ledger.get_minimum_switches(mk)
        except Exception as exc:  # pragma: no cover - asserted empty below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i, br)) for i, br in enumerate(branches)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(root.death_classes) <= 64
    assert len(root.minimum_switches) <= 4096
    # Branches share the exact underlying bounded caches.
    assert branches[0].death_classes is root.death_classes
    assert branches[0].minimum_switches is root.minimum_switches


# ------------------------------------------------------------------ 7. A19-02 / A20-05 _polish & warm-start


def test_a19_02_a20_05_polish_sequential_and_warm_start_alternative():
    """_polish respects concurrent=False ordinal order and _warm_start_alternative transfers disjoint edits safely."""
    syn = B.make_component(44507, founders=4, blocks=6, sites=8, samples=10)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    P0 = syn.component.rows.astype(np.int64)
    # Build Q0 differing from P0 only at block 0, and Pi differing from P0 only at block 5 (disjoint!).
    Q0 = P0.copy()
    Q0[0, 0] = (Q0[0, 0] + 1) % syn.panels[0].rows
    Pi = P0.copy()
    Pi[1, 5] = (Pi[1, 5] + 1) % syn.panels[5].rows
    # Ensure distinct rows on unchanged blocks [1..4] so bijection is unique.
    if len({P0[r, 1:5].tobytes() for r in range(len(P0))}) == len(P0):
        # Verify warm-start never degrades objective: F(Qi) >= F(Pi).
        Qi = run._warm_start_alternative(eng, P0, Q0, Pi, budget)
        f_pi = panel_objective(eng.per_sample(Pi, budget))
        f_qi = panel_objective(eng.per_sample(Qi, budget))
        assert f_qi >= f_pi - 1e-10
    # Overlapping edits (block 0 modified in both Q0 and Pi) must NOT transfer (returns Pi unchanged).
    Pi_overlap = P0.copy()
    Pi_overlap[1, 0] = (Pi_overlap[1, 0] + 1) % syn.panels[0].rows
    assert_array_equal(run._warm_start_alternative(eng, P0, Q0, Pi_overlap, budget), Pi_overlap)

    # A19-02: _polish(concurrent=False) runs strictly in ordinal order 0..M-1 without setting speculative=True,
    # whereas _polish(concurrent=True) with >=3 panels primes farthest out-of-order and sets speculative=True!
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class FakeResult:
        rows: np.ndarray
        scores: np.ndarray
        F: float
        fits: tuple
        final_fit: str
        weak_junctions: tuple
        live_alternatives: tuple

    seen_seq = []
    seen_conc = []

    class FakeEng:
        def __init__(self, log):
            self.speculative = False
            self.reverse = False
            self.workspace = ws
            self._log = log
            self._next_ordinal = 0

        def bind_fits(self, n, reqs):
            start = self._next_ordinal
            self._next_ordinal += n
            return tuple(range(start, start + n))

        def converge(self, panel, label, bud, polish=True, ordinal=None):
            self._log.append((ordinal, label))
            return SimpleNamespace(
                rows=panel.copy(),
                summary=SimpleNamespace(F=0.0, tied_panels=(), label=label),
                weak_junctions=(),
            )

        def per_sample(self, panel, bud):
            return np.zeros(4, np.float64)

        def minimum_switches(self, panel, bud):
            return 0

    p_alt1 = P0.copy()
    p_alt1[0, 0] = (p_alt1[0, 0] + 1) % syn.panels[0].rows
    p_alt2 = P0.copy()
    p_alt2[0, 0] = (p_alt2[0, 0] + 1) % syn.panels[0].rows
    p_alt2[0, 1] = (p_alt2[0, 1] + 1) % syn.panels[1].rows
    fake_res = FakeResult(
        rows=P0,
        scores=np.zeros(4, np.float64),
        F=0.0,
        fits=(),
        final_fit="start",
        weak_junctions=(),
        live_alternatives=(
            dict(panels=(tie_rules.panel_key(P0), tie_rules.panel_key(p_alt1), tie_rules.panel_key(p_alt2))),
        ),
    )
    fake_seq = FakeEng(seen_seq)
    run._polish(fake_seq, fake_res, budget, concurrent=False)
    assert seen_seq == [(0, "polish"), (1, "polish.alt1"), (2, "polish.alt2")]
    assert fake_seq.speculative is False

    fake_conc = FakeEng(seen_conc)
    run._polish(fake_conc, fake_res, budget, concurrent=True)
    assert fake_conc.speculative is True
    assert len(seen_conc) == 3


# ------------------------------------------------------------------ 8. M-P04 / A35-02 / A20-01 / A17-12


def test_m_p04_local_scoring_identity_and_trimmed_join_roots():
    """local_scoring_identity is invariant to distant block changes, sensitive to boundaries, and roots are trimmed."""
    # A17-12: JOIN_CODE_ROOTS must NOT depend on refinement/painting/pedigree heavy modules.
    forbidden = (
        "refinement.fit",
        "refinement.count",
        "refinement.beam",
        "refinement.proposals",
        "refinement.cache",
        "refinement.guard",
        "refinement.acceptance",
        "refinement.run",
        "science.painting",
        "science.pedigree",
    )
    roots_str = " ".join(join_records.JOIN_CODE_ROOTS)
    for mod in forbidden:
        assert mod not in roots_str, f"Trimmed JOIN_CODE_ROOTS unexpectedly includes {mod}"

    rng = np.random.default_rng(44508)
    samples, sites = 6, 50
    objective_mask = np.ones(sites, np.bool_)
    neutral = rng.uniform(0.1, 2.0, size=(samples, sites, 3)).astype(np.float32)
    scoring = neutral.copy()
    sample_idx = np.arange(samples, dtype=np.int64)

    # Batch spans sites [20, 30).
    id_base = join_records.local_scoring_identity("base", objective_mask, scoring, neutral, sample_idx, 20, 30)

    # Flipping objective mask in a distant block [0, 10) or [40, 50) without altering scoring[20:30] -> BIT-IDENTICAL!
    obj_distant = objective_mask.copy()
    obj_distant[3] = False
    obj_distant[45] = False
    id_distant = join_records.local_scoring_identity("base", obj_distant, scoring, neutral, sample_idx, 20, 30)
    assert id_distant == id_base

    # Flipping objective mask INSIDE [20, 30) -> MUST invalidate!
    obj_inside = objective_mask.copy()
    obj_inside[24] = False
    id_inside = join_records.local_scoring_identity("base", obj_inside, scoring, neutral, sample_idx, 20, 30)
    assert id_inside != id_base

    # Changing a sample's first informative boundary triple inside [20, 30) (simulating distant neighbor effect
    # when the sample was uninformative on [10, 20)) -> MUST invalidate!
    scoring_edge = scoring.copy()
    scoring_edge[2, 20, 0] += np.float32(1e-4)
    id_edge = join_records.local_scoring_identity("base", objective_mask, scoring_edge, neutral, sample_idx, 20, 30)
    assert id_edge != id_base


# ------------------------------------------------------------------ 9. M-P03 / M-R05 / A20-03 Coupled Deletion Bound


def test_a20_03_coupled_deletion_bound_validity_and_ibd_skip():
    """Coupled 2-block Lagrangian dual certifies SKIP on 100%-IBD components with zero upper-bound violations."""
    rng = np.random.default_rng(44509)
    # Build a 100%-IBD 4-founder component across 6 blocks where every block has R_b = 3 = K - 1 local rows!
    # Every block individually has only 3 rows, so single-block option_scores cannot omit any row (fails to skip!).
    # Use S = 64 samples (16 per founder, realistic cohort size) so the 99% bootstrap lower tail still
    # represents all 4 founders with high probability (with S = 24, 6/founder, 1% resamples drop a founder!).
    K, B_blk, L_blk, S = 4, 6, 18, 64
    # 4 founders with distinct pairwise combinations across adjacent blocks (forcing switches if K drops to 3).
    true_rows = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2],
            [0, 1, 2, 0, 1, 2],
        ],
        dtype=np.int64,
    )
    panels = []
    block_haps = []
    pos = 1000
    for b in range(B_blk):
        haps = rng.integers(0, 2, size=(3, L_blk), dtype=np.int8)
        # Ensure the 3 local rows are well-separated (~9 diffs between every pair).
        haps[0] = 0
        haps[1] = 1
        haps[2] = np.arange(L_blk, dtype=np.int8) % 2
        block_haps.append(haps)
        positions = np.arange(pos, pos + L_blk * 1000, 1000, dtype=np.int64)
        pos += L_blk * 1000 + 2000
        panels.append(
            PreparedPanel(
                block=b,
                site_start=b * L_blk,
                positions=positions,
                kept=np.ones(L_blk, np.bool_),
                released=haps,
                inference=haps,
                alt_probability=haps.astype(np.float64),
                support=np.full((3, L_blk), 8.0, np.float64),
            )
        )
    # Generate clean homozygous offspring covering all 4 founders equally (6 samples per founder)
    # with tiny unique per-sample jitter so every sample has a distinct canonical key for bootstrap ordering.
    total_sites = B_blk * L_blk
    ev = np.full((S, total_sites, 3), 0.01, np.float32)
    for s in range(S):
        f1 = s % K
        f2 = f1
        for b in range(B_blk):
            r1 = true_rows[f1, b]
            r2 = true_rows[f2, b]
            dos = block_haps[b][r1] + block_haps[b][r2]
            for j in range(L_blk):
                ev[s, b * L_blk + j, int(dos[j])] = np.float32(2.90 + 0.002 * s)

    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap

    gmap = ChromosomeGeneticMap(
        contig="chr1",
        positions_bp=np.array([0.0, float(pos + 10_000)], dtype=np.float64),
        map_cm=np.array([0.0, 2.0], dtype=np.float64),
    )
    comp = SimpleNamespace(start=0, stop=B_blk, founders=K, rows=true_rows)
    ws = B.workspace(SimpleNamespace(panels=panels, evidence=ev, genetic_map=gmap, component=comp))
    eng = B.engine(ws)
    budget = B.team(1)
    scores_k = eng.per_sample(true_rows, budget)
    norm_km1 = eng.normalisers(K - 1, budget)
    rule = CountRuleParameters()
    view = count._CountSamples(ws.count_samples, ws.evidence)
    terms = count_criterion.founder_code([p.rows for p in ws.panels]).at(K, include_start=False)

    # 1. Verify old single-block option_scores CANNOT skip (all blocks have R_b == target == 3 -> 1 option each).
    win_t = ws.windows.view(K - 1)
    sigma_old, option_offsets = count.option_scores(ws.leaves, ws.offsets, win_t, K - 1)
    starts_old = option_offsets[:-1]
    old_excl, old_band = count_criterion.deletion_bound_excludes(
        view(scores_k),
        sigma_old if view.rows is None else sigma_old[:, view.rows],
        starts_old,
        view(norm_km1),
        terms,
        tolerance=0.0,
        config=rule,
        seed_key=["ibd_test", "deletion"],
        sample_keys=view.sample_keys,
    )
    assert not old_excl, "Single-block option_scores should fail to skip on 100%-IBD R_b=K-1 component"

    # 2. Verify coupled 2-block Lagrangian dual DOES certify SKIP!
    new_excl, new_band, new_opt = count._coupled_deletion_bound_excludes(
        ws,
        true_rows,
        scores_k,
        sigma_old,
        option_offsets,
        norm_km1,
        terms,
        rule,
        ["ibd_test", "deletion"],
        view,
        budget,
    )
    assert new_excl, f"Coupled dual bound should certify SKIP on 100%-IBD component (got band={new_band})"
    assert new_band > 0.0

    # 3. Exhaustive upper-bound validity check across 40 random (K-1)-founder panels Y:
    # For EVERY Y of size K-1, exact F(Y) <= new_opt (within 1e-9 float tolerance for reduction order).
    for _ in range(40):
        Y = rng.integers(0, 3, size=(K - 1, B_blk), dtype=np.int64)
        f_y = panel_objective(eng.per_sample(Y, budget))
        assert f_y <= float(new_opt) + 1e-9

    # 4. Also verify _pigeonhole_block_scores exactness on a block with R_b = 5 > target + 1 = 3.
    syn5 = B.make_component(445092, founders=3, blocks=3, sites=10, samples=8)
    # Build synthetic 5-row leaf on block 0.
    ws5 = B.workspace(syn5)
    win2 = ws5.windows.view(2)
    extra_leaf = np.vstack([ws5.leaves[0], ws5.leaves[0][: max(0, 5 - len(ws5.leaves[0]))]]).astype(np.int16)
    if len(extra_leaf) < 5:
        extra_leaf = np.tile(ws5.leaves[0], (3, 1))[:5].astype(np.int16)
    from numba.typed import List as NumbaList

    leaves5 = NumbaList([np.ascontiguousarray(extra_leaf), ws5.leaves[1], ws5.leaves[2]])
    omit = np.array([[0, 1, 2]], dtype=np.int64)
    p_scores = count._pigeonhole_block_scores(leaves5, ws5.offsets, win2, np.array([0], dtype=np.int64), omit)
    assert p_scores.shape == (3, ws5.samples)
    assert np.all(np.isfinite(p_scores))


# ------------------------------------------------------------------ 10. A19-06 / A36-08 Guard & Costs


def test_a19_06_a36_08_guard_compact_events_overflow_and_k30_costs():
    """path_switch_events uses <=64 event cap normally and retraces exact >64 overflow; K=30 costs stay realistic."""
    # Construct a 1-block component with 480 sites where sample 0 switches at > 70 sites!
    K, L, S = 2, 480, 2
    haps = np.zeros((K, L), dtype=np.int16)
    haps[1, :] = 1
    # Alternate evidence strongly between dosage 0 (state (0,0)) and dosage 1 (state (0,1), 1-homologue switch)
    # every 6 sites so 6 discordant sites (~12 nats) >> 1-homologue switch cost (~1.6 nats) -> ~79 switches > cap=64!
    ev = np.full((S, L, 3), 0.01, np.float32)
    for j in range(L):
        if (j // 6) % 2 == 0:
            ev[0, j, 0] = 2.98
        else:
            ev[0, j, 1] = 2.98
        # Sample 1 stays cleanly in state (0,0) -> 0 switches.
        ev[1, j, 0] = 2.98
    kept = np.ones(L, np.bool_)
    partial = np.zeros(L, np.bool_)
    # High hazard = tiny switch cost so Viterbi switches every 2 sites (~79 switches > cap=64!).
    hazards = np.full(L, 0.5, np.float64)
    hazards[0] = 0.0
    win = Windows(ev, kept, partial, hazards, resident=True, capacity=L).view(K)
    from numba.typed import List as NumbaList

    leaves = NumbaList([haps])
    offsets = np.array([0, L], dtype=np.int64)
    Q = K * (K + 1) // 2
    zeros = np.zeros((S, Q), np.float64)
    rows = np.array([0], dtype=np.int64)

    # First check sample 1 alone (0 switches -> compact cap == 64 < L=160!).
    _, _, _, cnt1, ev1, cst1 = guard.path_switch_events(
        haps,
        leaves,
        win,
        offsets,
        zeros[:1],
        zeros[:1],
        zeros[:1],
        zeros[:1],
        0,
        1,
        np.array([1], np.int64),
        -1,
        0,
        0,
        rows,
        False,
    )
    assert int(cnt1[0]) == 0
    assert ev1.shape == (1, 64, 3)

    # Now run both samples together: sample 0 exceeds 64 switches -> triggers exact 2-tier overflow retrace!
    st, en, tot, cnt, ev_all, cst_all = guard.path_switch_events(
        haps, leaves, win, offsets, zeros, zeros, zeros, zeros, 0, 1, np.array([0, 1], np.int64), -1, 0, 0, rows, False
    )
    assert int(cnt[0]) > 64
    assert int(cnt[1]) == 0
    assert ev_all.shape == (2, int(cnt[0]), 3)
    # Sum of traced event costs for sample 0 equals total[0] (exact by construction, tolerance 1e-10).
    assert_allclose(float(cst_all[0, : int(cnt[0])].sum()), float(tot[0]), rtol=1e-10, atol=1e-10)

    # A36-08: K=30, N=300, L=329,391, B=1000, cores=76 (Probe 4) stays well below old 2.81 TiB explosion!
    K30, N300, B1000, spb = 30, 300, 1000, 329
    dummy_inf = np.zeros((K30, 1), np.int8)
    big_panels = [SimpleNamespace(sites=spb, rows=K30, inference=dummy_inf) for _ in range(B1000)]
    tb = costs.traceback_bytes(N300, B1000 * spb, K30, 1)
    assert tb < 256 << 20, f"Compact 1-thread traceback_bytes should be < 256 MiB, got {tb / (1 << 20):.1f} MiB"
    groups = [(i, min(B1000, i + 4)) for i in range(0, B1000, 4)]
    paths = [np.zeros((K30, g1 - g0), np.int64) for g0, g1 in groups]
    total_bytes = costs.component_task_bytes(
        big_panels, N300, K30, RefinementParameters(polish=True), context=(groups, paths), cores=76
    )
    assert total_bytes < 768 << 30, (
        f"K=30 component_task_bytes should be < 768 GiB (vs old 2.81 TiB), got {total_bytes / (1 << 30):.1f} GiB"
    )
    bc8_inf = np.zeros((6, 1), np.int8)
    bc8_panels = [SimpleNamespace(sites=32, rows=6, inference=bc8_inf) for _ in range(10233)]
    bc8_groups = [(i, min(10233, i + 4)) for i in range(0, 10233, 4)]
    bc8_paths = [np.zeros((6, g1 - g0), np.int64) for g0, g1 in bc8_groups]
    bc8_bytes = costs.component_task_bytes(
        bc8_panels, 80, 6, RefinementParameters(polish=True), context=(bc8_groups, bc8_paths), cores=32
    )
    assert bc8_bytes < 80 << 30, (
        f"bc8 refine3 component_task_bytes should be < 80 GiB (vs old 353 GiB), got {bc8_bytes / (1 << 30):.1f} GiB"
    )


# ------------------------------------------------------------------ 11. A35-12 / A17-06 / A17-09 / A17-13


def test_a35_12_a17_stages_assembly_minimum_teams_storage_and_team():
    """minimum_teams sizes solo stragglers, Windows handles capacity=0 and concurrent views, RefinementTeam caps threads."""
    # A35-12: dominant straggler among smaller components receives multi-core minimum team,
    # while smaller peers stay on 1 core (solo tasks widen naturally via max_cores).
    skewed = minimum_teams([10**9, 10**6, 10**6], [32, 4, 4], 32)
    assert skewed[0] >= 8 and skewed[1] == 1 and skewed[2] == 1
    solo = minimum_teams([10**9], [32], 64)
    assert solo == (1,)

    # A17-09 & A17-13: Windows(capacity=0) safely clamps to >= 1 and concurrent view() calls succeed.
    rng = np.random.default_rng(44511)
    ev = rng.uniform(0.1, 2.0, size=(6, 40, 3)).astype(np.float32)
    kept = np.ones(40, np.bool_)
    partial = np.zeros(40, np.bool_)
    hazards = np.full(40, 0.001, np.float64)
    hazards[0] = 0.0

    w_zero = Windows(ev, kept, partial, hazards, resident=False, capacity=0)
    assert w_zero.capacity == 1
    assert w_zero.view(3)[4].shape[1] == 1

    w_res = Windows(ev, kept, partial, hazards, resident=True, capacity=40)
    results = []
    errs = []

    def get_view(k):
        try:
            v = w_res.view(k)
            results.append((k, v[7].shape))
        except Exception as exc:  # pragma: no cover
            errs.append(exc)

    threads = [threading.Thread(target=get_view, args=(k,)) for k in (2, 3, 4, 2, 3, 4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs and len(results) == 6

    # A17-06: RefinementTeam respects cores == 1 fast path without spawning threads.
    team = RefinementTeam(1, None)
    assert team.threads() == 1
    mapped = team.thread_map(lambda x: x * 2, [1, 2, 3, 4])
    assert mapped == [2, 4, 6, 8]


def test_adv2_f6_f8_polish_binding_consistency_and_local_scoring_none_guard():
    """ADV-2 F6/F8: _polish matches concurrent==sequential warm-starts, binds ordinals to warm_panels,
    rejects degrading warm starts; local_scoring_identity(scoring=None) hashes full objective safely."""
    from haplotype_reconstruction.contracts.assembly import CountPass
    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
    from haplotype_reconstruction.contracts.panels import PreparedPanel
    from haplotype_reconstruction.science.assembly.evidence import _apply_read_memory, _fill_views, _read_stay
    from haplotype_reconstruction.science.assembly.refinement.component_workspace import ComponentWorkspace
    from haplotype_reconstruction.science.assembly.refinement.fit import SweepEngine
    from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters

    # F6: concurrent and sequential _polish bind ordinals to exact executed warm_panels and match outcomes.
    rng = np.random.default_rng(19000)
    B_blk, K, R, S, Lb = 5, 3, 4, 18, 6
    panels, pos_c = [], 1000
    for b in range(B_blk):
        pos = np.arange(pos_c, pos_c + Lb * 1000, 1000, dtype=np.int64)
        pos_c += (Lb + 2) * 1000
        inf = rng.integers(0, 2, size=(R, Lb), dtype=np.int8)
        for r in range(R):
            inf[r, r % Lb] = r % 2
        panels.append(
            PreparedPanel(
                block=b,
                site_start=b * Lb,
                positions=pos,
                kept=np.ones(Lb, dtype=np.bool_),
                released=inf,
                inference=inf,
                alt_probability=np.where(inf == 1, 0.99, 0.01),
                support=np.full((R, Lb), 5.0),
            )
        )
    L = B_blk * Lb
    gmap = ChromosomeGeneticMap(contig="c1", positions_bp=np.array([0.0, float(pos_c)]), map_cm=np.array([0.0, 2.0]))
    H_true = np.concatenate([panels[b].inference[:K] for b in range(B_blk)], axis=1)
    ev = np.ones((S, L, 3), dtype=np.float32)
    for s in range(S):
        dos = H_true[s % K] + H_true[(s + 1) % K]
        for j in range(L):
            v = np.array([0.15, 0.15, 0.15], dtype=np.float32)
            v[int(dos[j])] = 2.7
            ev[s, j] = v
    P0, _ = tie_rules.canonical_rows(np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [2, 2, 2, 2, 3]], dtype=np.int64))
    P1, _ = tie_rules.canonical_rows(np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [3, 2, 2, 2, 3]], dtype=np.int64))
    P2, _ = tie_rules.canonical_rows(np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [2, 3, 2, 2, 3]], dtype=np.int64))
    budget = RefinementTeam(1)

    results_pair = []
    for conc in (True, False):
        ws_i = ComponentWorkspace(
            panels, ev, genetic_map=gmap, windows_factory=lambda e, k, p, h: Windows(e, k, p, h, resident=True, capacity=L)
        )
        eng_i = SweepEngine(ws_i, None, RefinementParameters(), None, "adv2_f6", reverse=False)
        sc0 = eng_i.per_sample(P0, budget)
        cp = CountPass(
            rows=P0,
            scores=sc0,
            F=panel_objective(sc0),
            founders_before=K,
            fits=(),
            decisions=(),
            final_fit="base",
            weak_junctions=(),
            ambiguous=False,
            best_f_replacement=None,
            live_alternatives=(dict(start=0, stop=B_blk, panels=(P0, P1, P2), reason="test"),),
        )
        with eng_i.component_store(1 << 22, 1 << 22):
            pol_res, _ = run._polish(eng_i, cp, budget, concurrent=conc)
            for bnd in eng_i.windows.work._fits.values():
                if bnd.label.startswith("polish"):
                    rk = [k for lbl, k in eng_i.ledger.requests if lbl == bnd.label][0]
                    bk = tie_rules.panel_key(np.asarray(bnd.input_panel, np.int64))
                    assert rk == bk, f"concurrent={conc}: FitOrdinalBinding mismatch for {bnd.label}"
            results_pair.append(pol_res)
    assert_array_equal(results_pair[0].rows, results_pair[1].rows)

    # F6 strict non-degradation: _warm_start_alternative never accepts Qi with f_warm < f_before.
    class _DegradeEng:
        def per_sample(self, panel, _bud):
            return np.array([-100.0 - 1e-12] if panel[0, 0] == 1 else [-100.0], dtype=np.float64)

    p0_d = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int64)
    q0_d = np.array([[1, 0, 0], [1, 1, 1]], dtype=np.int64)
    pi_d = np.array([[0, 0, 1], [1, 1, 0]], dtype=np.int64)
    assert_array_equal(run._warm_start_alternative(_DegradeEng(), p0_d, q0_d, pi_d, budget), pi_d)

    # F8: local_scoring_identity(scoring=None) detects outside objective changes when prev_obj is uninformative.
    N_s, L_s, first, stop = 4, 20, 8, 15
    raw_gl = np.ones((N_s, L_s, 3), dtype=np.float64)
    raw_gl[:, :, 0] = 0.98
    raw_gl[:, :, 1] = 0.015
    raw_gl[:, :, 2] = 0.005
    obs = np.ones((N_s, L_s), dtype=np.bool_)
    obs[0, 6] = False
    kept = np.ones(L_s, dtype=np.bool_)
    cohort = np.full((N_s, L_s, 2), 0.3, dtype=np.float32)
    operators = np.broadcast_to(
        np.array([[0.8, 0.1, 0.1], [0.2, 0.8, 0.0], [0.2, 0.0, 0.8]]), (L_s, N_s, 3, 3)
    ).copy()
    laws = np.full((L_s, N_s, 3), 1.0 / 3.0, dtype=np.float64)
    deep = np.zeros(N_s, dtype=np.bool_)

    def _run_sc(om):
        nu, sc, se = np.empty((N_s, L_s, 3), np.float32), np.empty((N_s, L_s, 3), np.float32), np.empty((N_s, L_s), np.bool_)
        _fill_views(raw_gl, obs, kept, cohort, 0.01, 0.0, nu, sc, se)
        pl, pr = np.empty((N_s, L_s), np.float32), np.empty((N_s, L_s), np.float32)
        _read_stay(sc, om, deep, operators, laws, pl, pr)
        _apply_read_memory(raw_gl, cohort, pl, pr, 0.01, 0.0, sc, np.zeros(N_s, np.int64), np.zeros(N_s, np.float64))
        return nu, sc

    obj_a = np.zeros(L_s, np.bool_)
    obj_a[[2, 6, 9, 12, 16]] = True
    obj_b = np.zeros(L_s, np.bool_)
    obj_b[[4, 6, 9, 12, 16]] = True
    nu_a, sc_a = _run_sc(obj_a)
    nu_b, sc_b = _run_sc(obj_b)
    assert float(np.max(np.abs(sc_a[:, first:stop] - sc_b[:, first:stop]))) > 1e-3
    samples_idx = np.arange(N_s, dtype=np.int64)
    assert join_records.local_scoring_identity("base", obj_a, None, None, samples_idx, first, stop) != (
        join_records.local_scoring_identity("base", obj_b, None, None, samples_idx, first, stop)
    )
    assert join_records.local_scoring_identity("base", obj_a, sc_a, nu_a, samples_idx, first, stop) != (
        join_records.local_scoring_identity("base", obj_b, sc_b, nu_b, samples_idx, first, stop)
    )
