"""v4.52.0 Discontinuity Smoothing (W3A-AsmRefine) boundary-continuity and known-truth tests.

Covers all 13 W3A-assigned discontinuity items (D07-02, D07-03, D07-04, D07-06, D07-08, D07-09,
D07-10, D07-11, D07-13, D07-14, D07-17, D07-19, D07-29) plus W2B _exchange_winner_impl parity
and zero undeclared Numba overloads across all edited refinement modules.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule.criterion import founder_code
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import founder_gate
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import (
    acceptance,
    beam,
    component_workspace,
    count,
    guard,
    objective,
    polish_cache,
    proposals,
    window,
)
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    AFFECTED_GAIN_TOLERANCE,
    DEFAULT_RESET_RATE,
    DELETION_GALLOP_MAX_REENTRIES,
    MAP_PROBABILITY_FLOOR,
    RefinementParameters,
)
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.stages.assembly.storage import Windows
from tests.methods.refinement import _builders as B
from tests.methods.refinement.test_446_k3_refinement import _StubEngine, _disable_option_bounds

pytestmark = pytest.mark.method_unit(
    "rc01", "rc08", "rc09", "rc10", "rc11", "rc12", "rc13", "rs02", "rs05", "rs08", "rs15"
)


_COMPILED_BEFORE: dict[tuple[str, str], frozenset] = {}


@pytest.fixture(scope="module", autouse=True)
def _signatures_compiled_before_this_module():
    """Signatures each declared kernel had compiled before this module's first test ran in this process.

    Other test modules call kernels directly with argument types production never passes; without this snapshot
    the overload checks below depended on which tests had run earlier in the same process (as in test_447_ref_a)."""
    _COMPILED_BEFORE.clear()
    _COMPILED_BEFORE.update({(d.module, d.function): frozenset(d.dispatcher.signatures) for d in declarations()})
    yield


def _assert_zero_undeclared(module) -> None:
    for decl in declarations():
        if decl.module != module.__name__ or not decl.overloads:
            continue
        before = _COMPILED_BEFORE.get((decl.module, decl.function), frozenset())
        undeclared = set(decl.dispatcher.signatures) - set(decl.overloads) - before
        assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"


def _pair_tables(k_n: int) -> tuple[np.ndarray, np.ndarray]:
    f_idx, s_idx = np.triu_indices(k_n)
    return np.ascontiguousarray(f_idx, dtype=np.int64), np.ascontiguousarray(s_idx, dtype=np.int64)


# ---------------------------------------------------------------------------- W2B handoff: _exchange_winner_impl
def test_452_w2b_exchange_winner_leader_anchored_parity():
    """_exchange_winner_impl uses leader-anchored balls (wide=False, span <= q), matching orders._exchange_winner."""
    from haplotype_reconstruction.science.assembly.refinement.gains import exchange_pairs

    K, blocks = 5, 16
    X = np.arange(K * blocks, dtype=np.int64).reshape(K, blocks) % 3
    pa, pb = exchange_pairs(K)
    n_pairs = len(pa)
    scale = 100.0
    q = float(tie_rules.quantum("refine_F", scale))
    # Chain of 10 pairs spaced by 0.65 * q: single-linkage would collapse all 10 into a wide class;
    # leader-anchored ball admits ONLY the top 2 pairs within q of best (indices 0 and 1).
    gains_arr = np.array([scale - 0.65 * q * i for i in range(n_pairs)], dtype=np.float64)
    tp, tr = acceptance._diff_tree_build(X)
    suf_perm = np.arange(K, dtype=np.int64)
    p = blocks // 2
    for reverse in (False, True):
        ref_w, ref_sz, ref_wide = tie_rules._exchange_winner(gains_arr, pa, pb, X, p, q, 0.0, reverse)
        got_w, got_sz, got_wide = acceptance._exchange_winner_impl(
            gains_arr, pa, pb, X, p, q, 0.0, reverse, suf_perm, False, True, tp, tr
        )
        assert ref_wide is False and got_wide is False
        assert int(ref_sz) == 2 and int(got_sz) == 2
        assert int(got_w) == int(ref_w)


# ---------------------------------------------------------------------------- D07-02: step=1 vs step>=2 alignment
def test_452_d07_02_step1_and_step2_fixing_precision_aligned(monkeypatch):
    """Gallop (step>=2), overshoot guard, and _SteppedReplay all use exact fixing_probe_cap=0."""
    _disable_option_bounds(monkeypatch, 16)
    k0, samples = 10, 16
    inf = np.zeros((k0, 6), np.int8)
    for i in range(k0):
        inf[i] = [(i >> b) & 1 for b in range(6)]
    geom = RowGeometry([inf, inf])
    cost = founder_code([k0, k0])
    rule = CountRuleParameters(bootstrap_resamples=16)
    true4 = {(i, i) for i in range(4)}
    X10 = np.array([(i, i) for i in range(k0)], dtype=np.int64)

    def score_fn(panel):
        present = {tie_rules.path_key(r) for r in panel}
        return np.full(samples, (4000.0 * len(present & true4)) / samples)

    eng = _StubEngine(score_fn, samples=samples, blocks=2, rows_per_block=k0, screen_cap=3, gallop_start=2)
    eng._supports_fixing_probe_cap = True
    seen_caps: list[tuple[str, int]] = []
    orig = eng.converge

    def spy_converge(start_arr, label, bud, polish=False, *, ordinal=None, fixing_probe_cap=0):
        seen_caps.append((str(label), int(fixing_probe_cap)))
        return orig(start_arr, label, bud, ordinal=ordinal)

    eng.converge = spy_converge
    res = count.count_pass(eng, geom, X10, cost, rule, B.team(1), ("d07-02", 1), record_hidden_failures=False)
    assert len(res.rows) == 4
    # Must have exercised step>=2 gallop probes AND kept fixing_probe_cap == 0 everywhere.
    assert any("_" in lbl.split(".del")[-1] for lbl, _ in seen_caps if ".del" in lbl)
    assert all(cap == 0 for _, cap in seen_caps)


# ---------------------------------------------------------------------------- D07-03: no 16->0 overflow cliff
def test_452_d07_03_incoming_overflow_prioritizes_budget_instead_of_zero(monkeypatch):
    """Crossing n_inputs > alternative_branches runs top alternative_branches roots instead of collapsing to 1."""
    _disable_option_bounds(monkeypatch, 8)
    rows = ((0, 0), (1, 1), (2, 2))
    # 18 distinct roots (exceeding both alternative_branches=4 and incoming_panel_cap(3)=16).
    alts = [((0, 0), (1, 1), (2, i)) for i in range(3, 20)]
    inf = np.zeros((24, 6), np.int8)
    for i in range(24):
        inf[i] = [(i >> b) & 1 for b in range(6)]
    geom = RowGeometry([inf, inf])
    eng = _StubEngine(lambda p: np.full(8, 120.0 / 8.0), samples=8, blocks=2, rows_per_block=24)
    eng.config = RefinementParameters(polish=False, alternative_branches=4)
    res = count.count_pass(
        eng,
        geom,
        np.asarray(rows, np.int64),
        founder_code([24, 24]),
        CountRuleParameters(bootstrap_resamples=16),
        B.team(1),
        ("d07-03", 1),
        alternative_starts=alts,
        record_hidden_failures=False,
    )
    assert res.branch_status == "unresolved_budget"
    (fam,) = [f for f in res.unresolved_alternatives if f.get("source_decision") == "incoming_panel"]
    assert fam["domain_size"] == 18
    assert fam["evaluated"] == 4  # prioritized top-4 roots instead of collapsing 4 -> 1
    assert fam["source_replay_complete"] is False


# ---------------------------------------------------------------------------- D07-04: smooth relink & gate band
def test_452_d07_04_smooth_relinking_weight_and_borderline_gate_ambiguity():
    """_relinking_weight ramps smoothly from 0 -> 1 without 1-cell cliff; borderline gate sets ambiguous=True."""
    B_n = 10
    larger = np.array([[0] * B_n, [1] * B_n, [2] * B_n], dtype=np.int64)
    weights = []
    for n_edits in range(0, 7):
        smaller = larger[:2].copy()
        smaller[0, :n_edits] = 2
        weights.append(count._relinking_weight(larger, smaller))
    assert weights[0] == 0.0
    assert 0.0 < weights[1] < 0.2
    assert_allclose(weights[5], 1.0, rtol=1e-9, atol=1e-10)
    # Continuous monotonic ramp up to 50/50 chimera and exact symmetry around 0.5
    assert all(weights[i + 1] >= weights[i] for i in range(5))
    assert_allclose(weights[6], weights[4], rtol=1e-9, atol=1e-10)

    # Borderline real FounderGate margin within [-band, +band] propagates gate_margin & gate_band
    syn = B.make_component(45204, founders=3, blocks=3, sites=8, samples=18)
    gate = founder_gate(syn.panels, syn.genetic_map, syn.evidence)
    assert gate is not None
    rows = syn.component.rows.astype(np.int64)
    smaller = rows[:2]
    g_val = float(gate.carrier_evidence(rows, 2, smaller))
    diag: dict = {}
    # Threshold just below g_val (within gate uncertainty band) -> admitted with margin < band
    admitted, absent = count._gate_admits(gate, rows, 2, g_val - 0.1, smaller, diagnostics=diag)
    assert admitted is True and absent == (2,)
    assert diag["gate_band"] >= 1.0
    assert 0.0 < diag["gate_margin"] < diag["gate_band"]
    assert_allclose(diag["relink_weight"], 0.0, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- D07-06: smooth informativity
def test_452_d07_06_smooth_informativity_and_mirror_symmetry():
    """Barely-informative (1, 1, 1+eps) transitions C^1 smoothly without O(log K) cliff or count_samples flip."""
    L = 32
    kept = np.ones(L, dtype=np.bool_)
    hazards = np.full(L, 0.01, dtype=np.float64)
    hazards[0] = 0.0
    eps_grid = [0.0, 1e-6, 1e-4, 2e-3, 5e-3, 1e-2, 0.5]

    for K in (2, 10, 30):
        norms = []
        inf_flags = []
        for eps in eps_grid:
            ev = np.full((1, L, 3), 1.0, dtype=np.float32)
            ev[0, 5] = np.array([1.0, 1.0, 1.0 + eps], dtype=np.float32)
            norms.append(float(window.map_normalisers(ev, kept, hazards, float(K))[0]))
            inf_flags.append(bool(window.informative_samples(ev, kept)[0]))
        target = -2.0 * math.log(K)
        assert_allclose(norms[0], 0.0, rtol=1e-9, atol=1e-10)
        assert abs(norms[1]) < 1e-5  # dust eps=1e-6 does NOT jump by -2*log(K)
        assert inf_flags[1] is False  # dust does NOT flip count_samples S -> S+1
        assert_allclose(norms[-1], target, rtol=1e-9, atol=1e-10)
        assert inf_flags[-1] is True
        assert all(norms[i + 1] <= norms[i] + 1e-10 for i in range(len(norms) - 1))

    # Interior site mirror symmetry
    ev_m = np.full((1, L, 3), 1.0, dtype=np.float32)
    ev_m[0, 4] = [2.9, 0.05, 0.05]
    ev_m[0, 16] = [1.0, 1.0, 1.004]
    ev_m[0, 27] = [0.05, 0.05, 2.9]
    n_fwd = float(window.map_normalisers(ev_m, kept, hazards, 8.0)[0])
    ev_rev = np.ascontiguousarray(ev_m[:, ::-1, :])
    haz_rev = np.zeros(L, dtype=np.float64)
    haz_rev[1:] = hazards[1:][::-1]
    n_rev = float(window.map_normalisers(ev_rev, kept[::-1].copy(), haz_rev, 8.0)[0])
    assert_allclose(n_fwd, n_rev, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- D07-08: stage-2 overflow keeps DP
def test_452_d07_08_stage2_overflow_retains_stage1_dp_optimum(monkeypatch):
    """On stage-2 HYBRID_FRONTIER BACKSTOP, _focal_stage2_eval retains the exact stage-1 DP optimum."""
    from numba.typed import List

    # One block, two identical starting rows. Only replacing the focal
    # row by 1 permits the strongly supported homozygote.
    emissions = List()
    emissions.append(np.array([[[0.0], [0.0], [10.0]]]))
    cols = np.zeros((1, 2), dtype=np.int64)
    sizes = np.array([2])
    focal = np.array([0])
    penalty = 4.5
    flank = np.zeros((1, 3))
    work = np.zeros(24, dtype=np.int64)
    work[0] = 10**6
    code, value, paths, reached = proposals.solve_template_stage1(
        emissions, cols, sizes, focal, penalty, flank, flank, 4, work,
    )
    assert code[0] == proposals.S1_CANONICAL
    assert paths[0].tolist() == [1]
    incumbent = cols[:, 0].copy()

    # Dispatch the stage-2 controller in Python so both forced results
    # take effect even if the compiled version is already cached.
    def overflow(*args):
        return proposals.BACKSTOP, incumbent.copy(), 0, reached[0]

    def no_improvement(*args):
        return proposals.UNCHANGED, incumbent.copy(), 0

    monkeypatch.setattr(proposals, "_canonical_restricted_ro", overflow)
    monkeypatch.setattr(proposals, "_seeded_fallback", no_improvement)
    offsets, cands, first, second = proposals._template_axes(sizes, 2, False)
    status, chosen, _, _, tied = proposals._focal_stage2_eval.py_func(
        proposals._ro_f64_list(emissions), cols, cands, offsets, 0, incumbent, first, second,
        penalty, flank, np.zeros(1), flank, None, 0.0, proposals.CANONICAL_TOL, 4,
        None, None, None, None, None, work, code[0], value[0], paths[0], reached[0],
    )
    assert status == proposals.CHANGED and tied >= 2
    np.testing.assert_array_equal(chosen, paths[0])


# ---------------------------------------------------------------------------- D07-09: lex ties & guard ramp
def test_452_d07_09_lex_tie_immunity_and_smooth_guard_ramp():
    """Lagrangian lex_better is immune to +-1e-14 ULP noise; guard_w ramps C^1 smoothly across -GUARD_TOLERANCE."""
    # (a) Equal-score tie perturbed by +-1e-14 ULP noise still prefers lower switch cost
    assert objective.lex_better(100.0, 0.0, 100.0, 5.0) is True
    assert objective.lex_better(100.0, 0.0, 100.0 + 1e-14, 5.0) is True
    assert objective.lex_better(100.0 - 1e-14, 0.0, 100.0, 5.0) is True
    # Genuine score improvement (+1e-6) still wins over switch cost
    assert objective.lex_better(100.0, 0.0, 100.0 + 1e-6, 5.0) is False

    # (b) Smooth guard weight ramp across -GUARD_TOLERANCE
    ramp = acceptance._GUARD_E_RAMP
    w_at_tol = float(guard._guard_smoothstep(0.0))
    w_just_neg = float(guard._guard_smoothstep(1e-6 / ramp))
    w_mid = float(guard._guard_smoothstep((0.5 * ramp) / ramp))
    w_deep = float(guard._guard_smoothstep((1.2 * ramp) / ramp))
    assert_allclose(w_at_tol, 0.0, rtol=1e-9, atol=1e-10)
    assert w_just_neg < 1e-6
    assert_allclose(w_mid, 0.5, rtol=1e-9, atol=1e-10)
    assert_allclose(w_deep, 1.0, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- D07-10 & D07-11: smooth guard
def test_452_d07_10_and_11_smooth_guard_and_uncoalesced_isolation():
    """Smooth witness weights, smooth 1-site boundary LLR transition, and zero uncoalesced global contagion."""
    L, S, K = 40, 4, 3
    first, second = _pair_tables(K)
    haps = np.zeros((K, L), dtype=np.int16)
    haps[1, [10, 15, 25, 30]] = 1
    haps[2, :] = 1
    kept = np.ones(L, dtype=np.bool_)
    partial = np.zeros(L, dtype=np.bool_)
    hazards = np.full(L, 0.005, dtype=np.float64)
    hazards[0] = 0.0
    ev = np.full((S, L, 3), 1.0, dtype=np.float32)
    for s in range(S):
        ev[s, 10] = [2.97, 0.015, 0.015]
        ev[s, 15] = [2.97, 0.015, 0.015]
        ev[s, 25] = [0.015, 0.015, 2.97]
        ev[s, 30] = [0.015, 0.015, 2.97]
    w = window._ro_win(Windows(ev, kept, partial, hazards, resident=True, capacity=L).view(K))
    window.cover(w, 0, L, 0, S, False)
    mat_site = np.int64(L)
    suf_perm = np.arange(K, dtype=np.int64)

    # D07-11 (a): witness weight ramp across AFFECTED_GAIN_TOLERANCE -> 2e-3
    rs = np.array([0, 1], dtype=np.int64)
    ro = np.array([0, 1, 2], dtype=np.int64)
    re = np.array([[20, 0, 1], [20, 0, 1]], dtype=np.int64)
    rc = np.array([5.0, 5.0], dtype=np.float64)
    w_sweep = []
    for g in (0.0, 2e-9, 2e-4, 5e-4, 2e-3):
        sav = np.array([5.0, g, 0.0, 0.0], dtype=np.float64)
        ww = np.array(
            [1.0, float(guard._guard_smoothstep((g - AFFECTED_GAIN_TOLERANCE) / acceptance._GUARD_WITNESS_SCALE)), 0.0, 0.0],
            dtype=np.float64,
        )
        sh, _, _ = guard._shared_savings_smooth_impl(
            rs, ro, re, rc, sav, ww, 0, first, second, haps, w, L, mat_site, suf_perm
        )
        w_sweep.append(float(sh))
    assert_allclose(w_sweep[0], 0.0, rtol=1e-9, atol=1e-10)
    assert w_sweep[1] < 1e-6  # no binary jump at 2e-9
    assert_allclose(w_sweep[-1], 5.0 + 2e-3, rtol=1e-9, atol=1e-6)
    assert all(w_sweep[i + 1] >= w_sweep[i] - 1e-10 for i in range(len(w_sweep) - 1))

    # D07-11 (b): 1-site boundary LLR sweep (uniform -> high-depth wall >= 1.4 nats -> exact 0.0)
    b_sweep = []
    for p_hom in (1.0 / 3.0, 0.45, 0.60, 0.90, 0.99):
        ev_f = ev.copy()
        pr = (1.0 - p_hom) / 2.0
        ev_f[0, 15] = [3.0 * p_hom, 3.0 * pr, 3.0 * pr]
        ev_f[1, 15] = [3.0 * p_hom, 3.0 * pr, 3.0 * pr]
        wf = window._ro_win(Windows(ev_f, kept, partial, hazards, resident=True, capacity=L).view(K))
        window.cover(wf, 0, L, 0, S, False)
        sh, _, _ = guard._shared_savings_smooth_impl(
            rs,
            ro,
            np.array([[12, 0, 1], [20, 0, 1]], dtype=np.int64),
            rc,
            np.array([5.0, 5.0, 0.0, 0.0], dtype=np.float64),
            np.ones(S, dtype=np.float64),
            0,
            first,
            second,
            haps,
            wf,
            L,
            mat_site,
            suf_perm,
        )
        b_sweep.append(float(sh))
    assert_allclose(b_sweep[0], 10.0, rtol=1e-9, atol=1e-10)
    assert_allclose(b_sweep[-1], 0.0, rtol=1e-9, atol=1e-10)
    assert all(b_sweep[i + 1] <= b_sweep[i] + 1e-10 for i in range(len(b_sweep) - 1))

    # D07-10: uncoalesced sample 0 (saved[0]=0, charged directly as uncoalesced_shared) causes ZERO
    # contagion onto disjoint coalesced samples 1 and 2.
    sh_iso, _, _ = guard._shared_savings_smooth_impl(
        np.array([0, 1, 2], dtype=np.int64),
        np.array([0, 1, 2, 3], dtype=np.int64),
        np.array([[5, 0, 1], [12, 0, 1], [28, 0, 1]], dtype=np.int64),
        np.array([6.0, 6.0, 6.0], dtype=np.float64),
        np.array([0.0, 6.0, 6.0, 0.0], dtype=np.float64),
        np.ones(S, dtype=np.float64),
        0,
        first,
        second,
        haps,
        w,
        L,
        mat_site,
        suf_perm,
    )
    assert_allclose(float(sh_iso), 0.0, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------- D07-13: refit-gate safety certificate
def test_452_d07_13_tangled_split_never_skips_and_untangles():
    """Tangled split (2 true founders split into 3 tangled rows) never skips via bound and untangles to K=2."""
    sites = 12
    a0, b0 = np.zeros(sites, np.int8), np.ones(sites, np.int8)
    x0 = a0.copy()
    x0[0] = 1  # 1-SNP noisy shadow of A0
    a1, b1 = np.zeros(sites, np.int8), np.ones(sites, np.int8)
    x1 = b1.copy()
    x1[0] = 0  # 1-SNP noisy shadow of B1
    truth = np.stack([np.concatenate([a0, a1]), np.concatenate([b0, b1]), np.concatenate([x0, x1])], axis=0)
    carriers = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    labels = np.broadcast_to(carriers[:, None, None], (len(carriers), 2, 2)).copy()
    comp = B.make_component(
        45213, founders=3, blocks=2, sites=sites, samples=len(carriers), truth=truth, labels=labels,
        start_rows=[[0, 2], [2, 1], [1, 0]],
    )
    out_comp, res = B.refine(comp)
    assert res.founders == 2
    assert not any(d.skipped_by_bound for d in res.decisions if d.kind == "deletion")
    assert sorted(tuple(r.tolist()) for r in out_comp.rows) == [(0, 0), (1, 1)]


# ---------------------------------------------------------------------------- D07-14: private-cell smoothing
def test_452_d07_14_continuous_distinctness_drops_chimeras_keeps_genuine():
    """Both 0-private-cell mosaic and 1-private-cell 1-SNP chimera drop to K=2; genuine 3rd founder stays K=3."""
    sites = 12
    for mode, expected_k in (("mosaic", 2), ("near_mosaic", 2), ("genuine", 3)):
        h0 = np.zeros(sites * 3, np.int8)
        h1 = np.ones(sites * 3, np.int8)
        h2 = np.concatenate([np.zeros(sites, np.int8), np.ones(sites, np.int8), np.zeros(sites, np.int8)])
        if mode == "near_mosaic":
            h2[2 * sites] = 1
        elif mode == "genuine":
            h2[2 * sites : 3 * sites] = np.tile([0, 1], sites // 2)
        truth = np.stack([h0, h1, h2], axis=0)
        if mode != "genuine":
            carriers = np.array([0] * 12 + [1] * 12, dtype=np.int64)
            labels = np.broadcast_to(carriers[:, None, None], (len(carriers), 2, 3)).copy()
            labels[0:4, 0, :] = [0, 1, 0]
            start_rows = [[0, 0, 0], [1, 1, 1], [0, 1, 0 if mode == "mosaic" else 2]]
        else:
            carriers = np.repeat(np.arange(3), 12)
            labels = np.broadcast_to(carriers[:, None, None], (len(carriers), 2, 3)).copy()
            start_rows = [[0, 0, 0], [1, 1, 1], [0, 1, 2]]
        comp = B.make_component(
            45214 + expected_k + (10 if mode == "near_mosaic" else 0),
            founders=3, blocks=3, sites=sites, samples=len(carriers),
            truth=truth, labels=labels, start_rows=start_rows,
        )
        _, res = B.refine(comp)
        assert res.founders == expected_k, f"{mode}: got K={res.founders}, expected {expected_k}"


# ---------------------------------------------------------------------------- D07-17: final binary search closure
def test_452_d07_17_gallop_reentry_finishes_via_final_binary_search(monkeypatch):
    """Hitting DELETION_GALLOP_MAX_REENTRIES runs a final full-range binary search over [2, K] instead of stranding."""
    _disable_option_bounds(monkeypatch, 16)
    k0, samples = 24, 16
    inf = np.zeros((k0, 6), np.int8)
    for i in range(k0):
        inf[i] = [(i >> b) & 1 for b in range(6)]
    geom = RowGeometry([inf, inf])
    cost = founder_code([k0, k0])
    rule = CountRuleParameters(bootstrap_resamples=16)
    X24 = np.array([(i, i) for i in range(k0)], dtype=np.int64)
    keep2 = {(0, 0), (1, 1)}

    def mono_score(panel):
        present = {tie_rules.path_key(r) for r in panel}
        if not keep2.issubset(present):
            return np.full(samples, -1e6 / samples)
        return np.full(samples, (5000.0 - 0.01 * len(panel)) / samples)

    eng = _StubEngine(mono_score, samples=samples, blocks=2, rows_per_block=k0, screen_cap=2, gallop_start=2)
    orig = eng.converge
    step2_calls = [0]

    def trap_early_step2(start_arr, label, bud, polish=False, *, ordinal=None, fixing_probe_cap=0):
        lbl = str(label)
        if ".del" in lbl and "_" in lbl.split(".del")[-1]:
            step2_calls[0] += 1
            # Fail the first DELETION_GALLOP_MAX_REENTRIES + 1 multi-step waves, then allow final binary search!
            if step2_calls[0] <= (DELETION_GALLOP_MAX_REENTRIES + 1) * 4:
                bad = np.array([(i + 2, i + 2) for i in range(len(start_arr))], dtype=np.int64)
                return orig(bad, label, bud, ordinal=ordinal)
        return orig(start_arr, label, bud, ordinal=ordinal)

    eng.converge = trap_early_step2
    res = count.count_pass(eng, geom, X24, cost, rule, B.team(1), ("d07-17", 1), record_hidden_failures=False)
    # Without D07-17 this would strand at K ~ 14; with final binary search over [2, K] it reaches K = 2!
    assert len(res.rows) == 2
    assert not any(getattr(u, "cause", None) == "gallop_reentry_cap" for u in res.count_unverified)


# ---------------------------------------------------------------------------- D07-19: exact float64 cache keys
def test_452_d07_19_exact_flank_and_gainbook_keys_no_quantization_aliasing():
    """Flanks differing by 3e-12 (within old 1e-11 snap bucket) produce distinct keys; +-0.0 canonicalizes."""
    a = np.array([[0.0, -0.0, 1.0]], dtype=np.float64)
    b = np.array([[0.0, 0.0, 1.0 + 3e-12]], dtype=np.float64)
    c = np.array([[-0.0, 0.0, 1.0]], dtype=np.float64)
    sa = polish_cache._snap_flank(a)
    sb = polish_cache._snap_flank(b)
    sc = polish_cache._snap_flank(c)
    assert sa.dtype == np.float64
    assert sa.tobytes() == sc.tobytes()  # -0.0 canonicalized to +0.0
    assert sa.tobytes() != sb.tobytes()  # 3e-12 difference NOT aliased

    # GainBook.window_key uses exact float64 hex (no 1e-11 rounding)
    X_gb = np.array([[0, 0], [1, 1]], dtype=np.int64)
    fwd_gb = np.zeros((3, 2, 3), dtype=np.float64)
    bwd_gb = np.zeros((3, 2, 3), dtype=np.float64)
    gb = polish_cache.GainBook(None, X_gb, fwd_gb, bwd_gb)
    k1 = gb.window_key(0, 2, 0, np.array([0, 1], dtype=np.int64), 1.0)
    k2 = gb.window_key(0, 2, 0, np.array([0, 1], dtype=np.int64), 1.0 + 3e-12)
    k3 = gb.window_key(0, 2, 0, np.array([0, 1], dtype=np.int64), -0.0)
    k4 = gb.window_key(0, 2, 0, np.array([0, 1], dtype=np.int64), 0.0)
    assert k1 != k2
    assert k3 == k4


# ---------------------------------------------------------------------------- D07-29: explicit bin informative count
def test_452_d07_29_explicit_bin_informative_count_survives_cancelling_sum():
    """A surrogate bin with informative sites whose summed emissions cancel to 0.0 remains informative=True."""
    syn = B.make_component(45229, founders=2, blocks=2, sites=4, samples=4)
    ev = syn.evidence.copy()
    ev[1, :4] = 1.0  # uniform -> 0 informative sites in block 0
    ws = component_workspace.ComponentWorkspace(
        syn.panels,
        ev,
        genetic_map=syn.genetic_map,
        windows_factory=lambda e, k, p, h: Windows(e, k, p, h, resident=True, capacity=e.shape[1]),
    )
    assert ws.bin_informative_counts[0, 0] == 4
    assert ws.bin_informative_counts[1, 0] == 0
    # Zero out the summed emissions of sample 0 bin 0 (simulating exact cancellation) while keeping
    # bin_informative_counts[0, 0] == 4 > 0 -> WindowBeam must STILL mark bin (0, 0) informative!
    ws.emissions[0][0, :, 0] = 0.0
    bm = beam.WindowBeam(ws, None, syn.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    assert bool(bm.informative[0, 0]) is True
    assert bool(bm.informative[1, 0]) is False


# ---------------------------------------------------------------------------- Rev452-Upstream regressions: M3, M9
def test_m3_guard_soft_flank_exact_max_perm_matches_quadratic_oracle():
    """M3: _shared_savings_smooth_impl preserves shorter high-permeability witnesses when longer low-permeability
    witnesses enter, avoids matching witnesses strictly to the right/left, and matches O(M^2) oracle exactly."""
    L, S, K = 60, 6, 3
    first, second = _pair_tables(K)
    # Build haplotype differences at sites 5, 10, 15, 25, 35, 45, 50, 55 so we can place crisp walls of varying LLR!
    haps = np.zeros((K, L), dtype=np.int16)
    diff_sites = [5, 10, 15, 25, 35, 45, 50, 55]
    haps[1, diff_sites] = 1
    haps[2, :] = 1
    kept = np.ones(L, dtype=np.bool_)
    partial = np.zeros(L, dtype=np.bool_)
    hazards = np.full(L, 0.005, dtype=np.float64)
    hazards[0] = 0.0

    def _ev_for_llr(p_hom: float) -> list[float]:
        pr = (1.0 - p_hom) / 2.0
        return [3.0 * p_hom, 3.0 * pr, 3.0 * pr]

    # Sample 0 (query): event at site 30 -> hard interval [26, 35) (walls at 25 and 35).
    # Sample 1 (short high-perm witness): event at site 12 -> hard [11, 15), soft right wall at 15 has tiny LLR ->
    #   high permeability perm_hi ~ 0.99 reaching across 15..25 -> soft_hi = 35 (overlaps query [26, 35)!).
    # Samples 2, 3 (longer low-perm witnesses): event at site 7 -> hard [6, 10), wall at 10 has strong LLR ->
    #   low permeability perm_hi ~ 0.01 reaching across 10..45 -> soft_hi = 45 > 35 (longer reach, tiny perm!).
    # Sample 4 (witness strictly to the RIGHT of query): event at site 47 -> hard [46, 50), wall at 50 weak ->
    #   soft_hi = 55 > la=26, MUST NOT falsely match query 0!
    ev = np.full((S, L, 3), 1.0, dtype=np.float32)
    strong = _ev_for_llr(0.995)  # hard wall (LLR >> 1.4)
    weak_hi = _ev_for_llr(0.36)  # tiny LLR -> high permeability (~0.99)
    weak_lo = _ev_for_llr(0.75)  # moderate LLR -> low permeability (~0.02-0.1)
    # Query sample 0: hard walls at 25 and 35
    ev[0, 25] = strong
    ev[0, 35] = strong
    # Sample 1: hard wall at 10, weak_hi at 15 (soft flank crosses 15..35, hard wall at 35)
    ev[1, 10] = strong
    ev[1, 15] = weak_hi
    ev[1, 35] = strong
    # Samples 2 & 3: hard wall at 5, weak_lo at 10 (soft flank crosses 10..50, hard wall at 50!)
    for s in (2, 3):
        ev[s, 5] = strong
        ev[s, 10] = weak_lo
        ev[s, 50] = strong
    # Sample 4: strictly to the right of query 0: hard walls at 45 and 55, weak_hi at 50
    ev[4, 45] = strong
    ev[4, 50] = weak_hi
    ev[4, 55] = strong

    w = window._ro_win(Windows(ev, kept, partial, hazards, resident=True, capacity=L).view(K))
    window.cover(w, 0, L, 0, S, False)
    mat_site = np.int64(L)
    suf_perm = np.arange(K, dtype=np.int64)

    # First run with ONLY query 0 + sample 1 (high-perm short witness): get baseline credit for query 0.
    sh_base, _, _ = guard._shared_savings_smooth_impl(
        np.array([0, 1], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
        np.array([[30, 0, 1], [12, 0, 1]], dtype=np.int64),
        np.array([10.0, 10.0], dtype=np.float64),
        np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),  # only query 0 has positive saved!
        np.ones(S, dtype=np.float64),
        0,
        first,
        second,
        haps,
        w,
        L,
        mat_site,
        suf_perm,
    )
    assert sh_base > 9.0  # sample 1's high-permeability flank gives ~0.99 * 10 = ~9.9 credit!

    # Now add samples 2 & 3 (longer soft_hi=50, tiny perm_hi) AND sample 4 (strictly right):
    # old top-2-by-endpoint sweep DROPPED sample 1 and collapsed sh_with from ~9.9 -> ~0.1!
    sh_with, _, _ = guard._shared_savings_smooth_impl(
        np.array([0, 1, 2, 3, 4], dtype=np.int64),
        np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
        np.array([[30, 0, 1], [12, 0, 1], [7, 0, 1], [7, 0, 1], [47, 0, 1]], dtype=np.int64),
        np.array([10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64),
        np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.ones(S, dtype=np.float64),
        0,
        first,
        second,
        haps,
        w,
        L,
        mat_site,
        suf_perm,
    )
    assert_allclose(sh_with, sh_base, rtol=1e-9, atol=1e-10)

    # Confirm sample 4 alone (strictly to the right of query 0, with soft_hi=55 > la=26) gives ZERO credit!
    sh_right_only, _, _ = guard._shared_savings_smooth_impl(
        np.array([0, 4], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
        np.array([[30, 0, 1], [47, 0, 1]], dtype=np.int64),
        np.array([10.0, 10.0], dtype=np.float64),
        np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.ones(S, dtype=np.float64),
        0,
        first,
        second,
        haps,
        w,
        L,
        mat_site,
        suf_perm,
    )
    assert_allclose(sh_right_only, 0.0, rtol=1e-9, atol=1e-10)

    # Random stress parity against O(M^2) exact overlap oracle (via partial-witness path at w_wit = 1 - 1e-6).
    rng = np.random.default_rng(45203)
    n_s_rand = 14
    ev_r = np.full((n_s_rand, L, 3), 1.0, dtype=np.float32)
    for s in range(n_s_rand):
        for ds in diff_sites:
            p_h = float(rng.choice([0.34, 0.45, 0.65, 0.85, 0.99]))
            ev_r[s, ds] = _ev_for_llr(p_h)
    wr = window._ro_win(Windows(ev_r, kept, partial, hazards, resident=True, capacity=L).view(K))
    window.cover(wr, 0, L, 0, n_s_rand, False)
    rs_r = np.arange(n_s_rand, dtype=np.int64)
    ro_r = np.arange(n_s_rand + 1, dtype=np.int64)
    ev_sites = rng.choice([7, 12, 20, 30, 40, 47, 52], size=n_s_rand)
    re_r = np.column_stack([ev_sites, np.zeros(n_s_rand, np.int64), np.ones(n_s_rand, np.int64)])
    rc_r = rng.uniform(1.0, 8.0, size=n_s_rand)
    sav_r = rng.uniform(1.0, 10.0, size=n_s_rand)
    sh_full, _, _ = guard._shared_savings_smooth_impl(
        rs_r, ro_r, re_r, rc_r, sav_r, np.ones(n_s_rand, np.float64), 0, first, second, haps, wr, L, mat_site, suf_perm
    )
    # Using w_wit = 1 - 1e-7 routes every witness through the exact O(M^2) partial-witness loop -> scale back by 1/(1-1e-7)!
    ww_quad = np.full(n_s_rand, 1.0 - 1e-7, dtype=np.float64)
    sh_quad, _, _ = guard._shared_savings_smooth_impl(
        rs_r, ro_r, re_r, rc_r, sav_r, ww_quad, 0, first, second, haps, wr, L, mat_site, suf_perm
    )
    assert_allclose(sh_full, sh_quad, rtol=1e-5, atol=1e-5)


def test_m9_gate_admits_preserve_self_gate_ramps_smoothly_across_relink_weight():
    """M9: preserve_self_gate=True ramps admission continuously across w_relink in [0, 1] without 0->1 edit cliff."""
    class _StubGate:
        def __init__(self, g_val: float, sw_val: float = 0.0, self_ok: bool = True):
            self.g_val = g_val
            self.sw_val = sw_val
            self.self_ok = self_ok

        def carrier_evidence(self, rows, focal, smaller=None):
            return self.g_val

        def carrier_evidence_with_switches(self, rows, focal, smaller=None):
            return self.g_val + self.sw_val

        def bound_skips(self, rows, threshold):
            return self.self_ok

    B_n = 10
    larger = np.array([[0] * B_n, [1] * B_n, [2] * B_n], dtype=np.int64)
    thr = 100.0
    # total_g = 20.0 (2 absent rows * 10.0 each for edits >= 1, 1 absent row * 20.0 for edits == 0), mean_sw1 = 0.0.
    # At 0 edits (w_relink == 0): total_g = 20 <= 100 -> rejected.
    # At 1 edit (w_relink ~ 0.104): eff_score = 20 + 0.104*100 = 30.4 <= 100 -> MUST STILL REJECT (no 0->1 cliff!).
    # At 5 edits (w_relink == 1.0): genuine musical-chairs relinking -> admits via bound_skips(larger, thr)!
    admitted_list = []
    margins = []
    for n_edits in range(0, 6):
        smaller = larger[:2].copy()
        smaller[0, :n_edits] = 2
        g_per_row = 20.0 if n_edits == 0 else 10.0
        diag: dict = {}
        adm, _ = count._gate_admits(
            _StubGate(g_per_row, 0.0, self_ok=True),
            larger,
            2,
            thr,
            smaller,
            preserve_self_gate=True,
            diagnostics=diag,
        )
        admitted_list.append(bool(adm))
        margins.append(float(diag["gate_margin"]))
    assert admitted_list[0] is False
    assert admitted_list[1] is False  # previously flipped True immediately at 1 edit!
    assert admitted_list[2] is False
    assert admitted_list[5] is True
    # Margins ramp smoothly and monotonically across 0..4 edits before full relinking at 5 edits.
    assert all(margins[i + 1] > margins[i] for i in range(4))
    assert margins[1] - margins[0] < 15.0  # smooth step (~10.4), not a jump to +inf!


# ---------------------------------------------------------------------------- Overloads hygiene across all W3A modules
def test_452_zero_undeclared_numba_overloads():
    """Every W3A-edited Numba module compiles with zero undeclared overloads."""
    for mod in (window, component_workspace, beam, objective, guard, acceptance, proposals, count):
        _assert_zero_undeclared(mod)


def test_single_deletion_priorities_score_the_panel_once(monkeypatch):
    rows = np.arange(30)[:, None]
    seen = []

    def score(panel, geometry):
        seen.append(len(panel))
        return np.arange(len(panel), dtype=np.float64)

    monkeypatch.setattr(count, "_sequence_distinctness", score)
    assert count._deletion_priorities(rows, None) == ((), (0, 1))
    rows[0] = rows[1]
    assert count._deletion_priorities(rows, None) == ((0, 1), ())
    assert seen == [30]


@pytest.mark.parametrize("founders", [2, 10, 30])
def test_weak_site_history_retains_old_anchors_and_agrees_with_direct_expectation(founders):
    rng = np.random.default_rng(4520706)
    for sites, spacing in [(18, 0.01), (100, 0.15), (440, 0.4)]:
        ev = np.ones((2, sites, 3), np.float32)
        ev[0, (0, -1)] = [2.9, 0.05, 0.05]
        ev[0, 1:-1, 2] += 0.0001 if sites == 18 else rng.uniform(0.0001, 0.0006, sites - 2)
        ev[1, :, 2] += 0.00005
        h = np.r_[0.0, rng.uniform(0.5 * spacing, 1.5 * spacing, sites - 1)]
        kept = np.ones(sites, bool)
        weights = np.array([window._site_info_weight(*row) for row in ev[0]])
        # Direct enumeration of consecutive Bernoulli observations on this short fixture.
        previous = np.zeros(sites)
        expected = -2.0 * math.log(founders)
        for j in range(1, sites):
            previous[:j - 1] *= 1.0 - weights[j - 1]
            previous[j - 1] = weights[j - 1]
            gaps = np.cumsum(h[1:j + 1][::-1])[::-1]
            log_stay = np.log1p(np.expm1(-gaps) * (1.0 - 1.0 / founders))
            expected += 2.0 * weights[j] * (previous[:j] @ log_stay)
        actual = window.map_normalisers(ev, kept, h, float(founders))
        assert_allclose(actual, [expected, 0.0], rtol=1e-9, atol=1e-10)
        np.testing.assert_array_equal(window.informative_samples(ev, kept), [True, False])
        reverse = window.map_normalisers(ev[:, ::-1].copy(), kept, np.r_[0.0, h[1:][::-1]], float(founders))
        assert_allclose(reverse, actual, rtol=1e-9, atol=1e-10)


def test_score_bound_cannot_certify_gate_for_tied_relinked_alternative():
    """Two score-optimal omissions have opposite founder decisions."""
    blocks, sites, copies = 4, 16, 24
    a = np.zeros(sites * blocks, np.int8)
    c = a.copy()
    c[1::2] = 1
    b = a.copy()
    b[0::2] = 1
    b[1:sites * blocks // 2:2] = 1
    labels = np.ones((2 * copies, 2, blocks), np.int64)
    labels[:copies, 0] = 0
    labels[copies:, 0] = 2
    syn = B.make_component(
        13, founders=3, blocks=blocks, sites=sites, samples=len(labels), truth=np.stack([a, b, c]), labels=labels,
    )
    x = np.ascontiguousarray(syn.component.rows, np.int64)
    gate = founder_gate(syn.panels, syn.genetic_map, syn.evidence)
    threshold = founder_code([3] * blocks).at(3, include_start=False).threshold
    assert gate.bound_skips(x, threshold)
    assert gate.deletion_lower_bound(x) < threshold  # a relinked omission remains possible
    y = np.array([[0, 0, 2, 2], [1, 1, 1, 1]])
    assert count._gate_admits(gate, x, 0, threshold, x[1:])[0]
    assert not count._gate_admits(gate, x, 2, threshold, y)[0]
    def score(panel):
        return B.reference_scores(syn.panels, syn.evidence, syn.genetic_map, panel).sum()
    assert_allclose(score(x[1:]), score(y), rtol=1e-9, atol=1e-10)
    _, result = B.refine(syn)
    decisions = [d for d in result.decisions if d.kind == "deletion"]
    assert decisions and not decisions[0].skipped_by_bound and decisions[0].refitted


def test_weak_marker_cannot_halve_the_available_switch_interval():
    """A vanishing middle observation approaches the unsplit cost on both incident edges."""
    for length in (3, 1025):
        mid = length // 2
        ev = np.ones((1, length, 3), np.float32)
        ev[0, 0] = (2.9, 0.05, 0.05)
        ev[0, -1] = (0.05, 0.05, 2.9)
        hazards = np.zeros(length)
        hazards[mid], hazards[-1] = 0.004, 0.016
        kept = np.ones(length, bool)
        for k in (2.0, 10.0, 30.0):
            ev[0, mid, 2] = 1.000057
            original = window.cost_value(ev, kept, hazards, 0, length - 1, k, False)
            ev[0, mid, 2] = 1.000059
            costs = np.empty((1, length), np.float32)
            indexed = window.indexed_hazards(ev, kept, hazards)
            for reverse in (False, True):
                window._fill_costs(ev, kept, indexed, costs, 0, 0, 1, 0, length, int(k), reverse)
                for endpoint in (mid, 0 if reverse else length - 1):
                    point = window.cost_value(ev, kept, hazards, 0, endpoint, k, reverse)
                    # The residual weight above the dust floor is below five parts per million.
                    assert abs(point - original) < 1e-5
                    assert_allclose(costs[0, endpoint], point, rtol=1e-6, atol=1e-7)
            hazards[mid] = 0.0
            assert np.isinf(window.cost_value(ev, kept, hazards, 0, mid, k, False))
            hazards[mid] = 0.004


def test_weak_chains_match_independent_nearest_anchor_probabilities():
    """Every cut, both directions. The oracle sums all possible adjacent retained pairs."""
    from haplotype_reconstruction.stages.assembly.storage import Windows

    rng = np.random.default_rng(452706)
    for n in (3, 10, 24, 129, 271):
        length = n + 2
        ev = np.ones((2, length, 3), dtype=np.float32)
        ev[:, (0, -1), 2] = 1.2
        ev[0, 1:-1, 2] = 1.000059
        ev[1, 1:-1, 2] += rng.uniform(0.0001, 0.0075, n)
        hazards = np.r_[0.0, rng.uniform(1e-6, 0.01, n + 1)]
        hazards *= 0.02 / hazards.sum()
        kept = np.ones(length, bool)
        mass = np.cumsum(hazards)
        want = np.zeros((2, length - 1))
        for s in range(2):
            floor = window._SAMPLE_INFO_WEIGHT_FLOOR
            w = np.array([(window._site_info_weight(*v) - floor) / (1 - floor) for v in ev[s]])
            for a in range(length - 1):
                p = w[a]
                for b in range(a + 1, length):
                    want[s, a:b] += p * w[b] * (-np.expm1(mass[a] - mass[b]))
                    p *= 1 - w[b]
        for resident in (False, True):
            store = Windows(ev, kept, np.zeros(length, bool), hazards, resident=resident, capacity=11)
            for reverse in (False, True):
                win = store.view(10, reverse)
                for start in range(0, length, 11):
                    stop = min(start + 11, length)
                    if not resident:
                        window.refill(win, start, stop, 0, 2)
                    offset = win[8][window.BASE]
                    for j in range(start, stop):
                        if j == (length - 1 if reverse else 0):
                            continue
                        rho = want[:, j if reverse else j - 1]
                        # One float32 storage round, far below any of the false split penalties.
                        assert_allclose(win[7][:, j - offset], np.log(10.0 / rho - 9.0), rtol=1e-6, atol=1e-7)


def test_graded_assembly_emissions_against_shared_and_independent_allele_laws():
    """Nine grades, all pairs and both sides of the configured release level."""
    from dataclasses import replace
    from types import SimpleNamespace

    from haplotype_reconstruction.science.assembly import prepared
    from haplotype_reconstruction.science.assembly.join import emissions as join
    from haplotype_reconstruction.science.assembly.linker import emissions as linker
    from haplotype_reconstruction.science.shared.emissions import CENTER, CENTRED_FLOOR
    from haplotype_reconstruction.stages.assembly.records import decode_prepared, encode_prepared

    synthetic = B.make_component(452507, founders=9, blocks=2, sites=11, samples=3)
    synthetic.evidence[:] = [0.8, 1.9, 0.3]
    p = np.arange(9) / 8.0
    # Independent latent draws for different owners. A homozygous copy of
    # one founder carries its *same* allele twice.
    expected = []
    for b, y in enumerate(p):
        for a, x in enumerate(p[:b + 1]):
            law = (1 - x, 0.0, x) if a == b else ((1 - x) * (1 - y), x + y - 2*x*y, x*y)
            expected.append(np.dot(law, synthetic.evidence[0, 0]))
    target = np.maximum(np.log(expected), CENTRED_FLOOR) - CENTER
    for level in (0.85, 0.99):
        for delta in (-1e-8, 1e-8):
            width = min(0.10, 1.0 - level)
            confidence = level + (np.abs(p - 0.5) * 4.0 - 1.0) * width + delta
            post = np.clip(np.where(p > 0.5, confidence, 1.0 - confidence), 0, 1)
            post = np.broadcast_to(post[:, None], (9, 11)).copy()
            panels = tuple(
                replace(panel, alt_probability=post, reading_level=level,
                        inference=prepared.read_alleles(post, panel.kept, level))
                for panel in synthetic.panels
            )
            synthetic.panels = decode_prepared(encode_prepared(panels))
            block = SimpleNamespace(**vars(panels[0]), founders=9, source_rows=np.broadcast_to(
                np.arange(9, dtype=np.int32)[:, None], (9, 11)).copy())
            gl = synthetic.evidence[:, :11].copy()
            inputs = SimpleNamespace(blocks=[block], gl=gl, sample_count=3, offsets=[0])
            bins = SimpleNamespace(bin_counts=[11], site_bins=[np.arange(11)])
            got = join.binned_emissions(inputs, bins).block(0)
            # GL inputs are float32, accumulation is in float64.
            assert_allclose(got[0, :, 0], target, rtol=1e-6, atol=1e-7)
            codes = linker.pair_codes(prepared.scoring_alleles(block), block.source_rows)
            logs = linker.log_emissions(gl, prepared.ASSEMBLY_CODES)
            lower = np.tril_indices(9)
            assert_allclose(logs[0, 0, codes[0].reshape(9, 9)[lower]], np.log(expected), rtol=1e-6, atol=1e-7)
            for resident in (True, False):
                ws = B.workspace(synthetic, resident=resident, capacity=5)
                assert_allclose(ws.emissions[0][0].sum(axis=1), 11 * target, rtol=1e-6, atol=1e-6)
                first, second = objective.unordered_pairs(9)
                dos = objective.pair_dosages(ws.leaves[0], first, second, 0, 11)
                for rev in (False, True):
                    win = ws.windows.view(9, rev)
                    if not resident:
                        window.refill(win, 3, 8, 0, 3)
                    e = np.zeros(prepared.ASSEMBLY_CODES)
                    assert window.held_site(win, 0, 0, e)
                    # Viterbi orders by the smaller row first, bins by the larger.
                    expected_dp = target[second * (second + 1) // 2 + first]
                    assert_allclose(e[dos[0]], expected_dp, rtol=1e-6, atol=1e-7)


def test_join_reuse_binds_the_assembly_reading_level():
    """Two equal hard calls can have different predictive laws."""
    from dataclasses import replace

    from haplotype_reconstruction.science.assembly.prepared import scoring_alleles
    from haplotype_reconstruction.stages.assembly import join_records as jr

    source = B.make_component(507, founders=3, blocks=2, sites=8).panels[0]
    a = replace(source, reading_level=0.85, alt_probability=np.full(source.inference.shape, 0.89),
                inference=np.ones_like(source.inference))
    b = replace(a, reading_level=0.88)
    assert np.any(scoring_alleles(a) != scoring_alleles(b))
    assert a.digest != b.digest
    assert jr._prepared_join_identity((a,)) != jr._prepared_join_identity((b,))
    for panel in (a, b):
        cached = jr.prepared_field_digests((panel,))
        assert jr._prepared_join_identity((panel,), source_blocks=(panel.block,), field_digests=cached) == (
            jr._prepared_join_identity((panel,))
        )


def test_shadow_geometry_uses_joint_scoring_sites_across_release_level():
    from dataclasses import replace

    from haplotype_reconstruction.science.assembly.prepared import read_alleles

    source = B.make_component(5507, founders=3, blocks=2, sites=8).panels[0]
    keys = []
    for offset in (-1e-8, 1e-8):
        probability = np.full((3, 8), 0.5)
        probability[:, :2] = [[0.85 + offset, 0.99], [0.99, 0.85], [0.01, 0.99]]
        panel = replace(source, reading_level=0.85, alt_probability=probability,
                        inference=read_alleles(probability, source.kept, 0.85))
        geo = RowGeometry.from_panels([panel])
        assert geo.nearest_options(0, 0, (1, 2)) == (1,)
        keys.append(geo.stream_key())
    assert keys[0] == keys[1]


def test_founder_gate_bound_covers_every_two_block_relinking():
    """Enumerate every pair of two-block paths, including duplicates, gaps and unused rows."""
    from dataclasses import replace
    from itertools import combinations_with_replacement, product

    for extra in (0, 1):
        syn = B.make_component(711 + extra, founders=3, blocks=2, sites=12, samples=24, extra_rows=extra)
        if extra:
            panels = []
            for p in syn.panels:
                alleles = p.inference.copy()
                alleles[-1, ::2] = -1  # unknowns may exist only on the extra row
                panels.append(replace(p, inference=alleles))
            syn.panels = tuple(panels)
        x = np.repeat(np.arange(3)[:, None], 2, axis=1)
        gate = founder_gate(syn.panels, syn.genetic_map, syn.evidence)
        lower = gate.deletion_lower_bound(x)
        assert np.isfinite(lower)
        for pair in combinations_with_replacement(product(range(3 + extra), repeat=2), 2):
            y = np.array(pair)
            absent = count._absent_rows(x, y)
            gate.prefetch(x, absent, y)
            observed = sum(gate.carrier_evidence(x, r, y) for r in absent)
            # The two traversal orders may differ in floating-point summation.
            assert lower <= observed + 1e-8, (x, y, lower, observed)


def test_unavoidable_private_sequence_clears_gate_on_long_panel():
    """Every smaller panel omits a strongly supported private allele in every block."""
    # A perfectly mirror-symmetric panel has two canonical orders and
    # deliberately falls back. Use distinct private tract lengths here.
    truth = np.tile(np.repeat(np.eye(3, dtype=np.int8), (7, 8, 9), axis=1), 5)
    labels = np.repeat(np.arange(3).repeat(12)[:, None, None], 2, axis=1)
    labels = np.repeat(labels, 5, axis=2)
    syn = B.make_component(716, founders=3, blocks=5, sites=24, samples=len(labels), truth=truth, labels=labels)
    x = np.ascontiguousarray(syn.component.rows, np.int64)
    gate = founder_gate(syn.panels, syn.genetic_map, syn.evidence)
    threshold = founder_code([3] * 5).at(3, include_start=False).threshold
    assert gate.deletion_lower_bound(x) > threshold + 1.0
    _, result = B.refine(syn)
    decisions = [d for d in result.decisions if d.kind == "deletion"]
    assert decisions and decisions[0].skipped_by_bound and decisions[0].accept_larger
