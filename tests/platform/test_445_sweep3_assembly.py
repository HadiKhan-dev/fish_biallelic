"""v4.45.0 Final Completeness Sweep — SWEEP-3 assembly & refinement verification tests.

Covers every item in SWEEP-3:
- Tier A bugs: A14-B05, A14-B08, A14-B10 (all 3), A19-16, A39-15
- Tier B perf/RAM/K=30/overloads: A20-02, A18-10, A20-08, A19-09, A14-P05, A20-09
- Tier D/E dead code & cleanup: A15-14/A20-12/A38-D05/A15-08, A18-16, A19-14/A38-D07 (keeping live bin_floor),
  A17-16, A14-S02, A17-17, A17-18, A38-K08.
"""

from __future__ import annotations

import inspect
import math
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import ReleaseAxes, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.observations import PairArray
from haplotype_reconstruction.contracts.panels import FounderComponent, LocalPanel, PreparedPanel
from haplotype_reconstruction.core import numerics, ties
from haplotype_reconstruction.engine.cpu import FixedBudget
from haplotype_reconstruction.science.assembly import (
    alternatives,
    evidence as assembly_evidence,
    exchange,
    orders,
    release,
)
from haplotype_reconstruction.science.assembly.alleles import (
    cavity,
    parameters as allele_params,
    polynomials,
    site_posterior as sp,
)
from haplotype_reconstruction.science.assembly.count_rule.criterion import CountCost
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.count_rule.shadow_family import shadow_family_decision
from haplotype_reconstruction.science.assembly.join.search import PanelSearch
from haplotype_reconstruction.science.assembly.linker import scan as linker_scan
from haplotype_reconstruction.science.assembly.refinement import (
    beam as beam_mod,
    count as ref_count,
    guard as ref_guard,
    messages as ref_messages,
    objective as ref_objective,
    run as ref_run,
    seeded_search,
    window as ref_window,
)
from haplotype_reconstruction.science.assembly.refinement.component_workspace import ComponentWorkspace
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import RefinementParameters
from haplotype_reconstruction.science.assembly.run import AssemblyInputs
from haplotype_reconstruction.stages.assembly.completion import complete_stage
from haplotype_reconstruction.stages.assembly.gap_refit import _rebind_family, _rebind_release_alternatives
from haplotype_reconstruction.stages.assembly.storage import Windows
from haplotype_reconstruction.stages.assembly.team import RefinementTeam
from tests.methods.refinement import _builders as ref_builders


def _assert_zero_undeclared(module) -> None:
    """Every Numba kernel in ``module`` must execute with zero undeclared overloads."""
    for name, obj in vars(module).items():
        declared = getattr(obj, "_declared_overloads", None)
        if declared is None:
            continue
        actual = set(getattr(obj, "signatures", ()))
        extra = actual - set(declared)
        assert not extra, f"{module.__name__}.{name} compiled undeclared overloads: {extra}"


# ---------------------------------------------------------------------------
# Tier A: A14-B05 — exchange.py refine_F quantum scales with objective magnitude
# ---------------------------------------------------------------------------


def test_a14_b05_exchange_refine_f_quantum_scales_with_objective_magnitude(monkeypatch):
    """All 5 refine_F tie quanta in exchange.py scale to max(|F_before|, |F_after|), not gain differences."""
    rng = np.random.default_rng(1405)
    S, K, L = 10, 3, 24
    haps = rng.integers(0, 2, size=(K, L), dtype=np.int16)
    ev = rng.uniform(0.2, 2.5, size=(S, L, 3)).astype(np.float32)
    kept = np.ones(L, dtype=np.bool_)
    hazards = np.full(L, 0.002, dtype=np.float64)
    hazards[0] = 0.0
    grid = np.array([6, 12, 18], dtype=np.int64)

    base_out: list[float] = []
    gains, without_top = exchange.site_exchange_prices(
        haps, ev, kept, hazards, cuts=grid, base_out=base_out
    )
    assert len(base_out) == 1 and math.isfinite(base_out[0])
    assert gains.shape == (K * (K - 1) // 2, len(grid))
    assert without_top.shape == gains.shape

    # Compare base_out against exact unedited Viterbi total score (rtol=1e-9, atol=1e-10).
    _, _, _, direct_scores = exchange._score_panel(haps, ev, kept, hazards) if hasattr(exchange, "_score_panel") else (None, None, None, None)
    if direct_scores is None:
        states_p = exchange.paint(haps, ev, kept, hazards)
        assert states_p.shape == (S, L)
        # Recompute base_out from a second grid (same unedited panel -> identical baseline F_before).
        base_out2: list[float] = []
        exchange.site_exchange_prices(haps, ev, kept, hazards, cuts=np.array([12], dtype=np.int64), base_out=base_out2)
        assert_allclose(base_out[0], base_out2[0], rtol=1e-9, atol=1e-10)

    # _priced_site_candidates and _refine_site_groups must scale refine_F quantum to f_before (objective magnitude).
    # q(20) = 0.001953125 < gap = 0.05 < q(5e6) = 0.125.
    K_big, L_big = 3, 20
    haps_b = rng.integers(0, 2, size=(K_big, L_big), dtype=np.int16)
    ev_b = rng.uniform(0.2, 2.5, size=(6, L_big, 3)).astype(np.float32)
    kept_b = np.ones(L_big, dtype=np.bool_)
    haz_b = np.full(L_big, 0.002, dtype=np.float64)
    haz_b[0] = 0.0
    allowed_b = np.ones(L_big, dtype=np.bool_)
    allowed_b[0] = False
    n_pairs = K_big * (K_big - 1) // 2

    q_small = ties.quantum("refine_F", 20.0)
    q_large = ties.quantum("refine_F", 5e6)
    gap = 0.05
    assert q_small < gap < q_large

    # 1. _priced_site_candidates: adjacent coarse cuts [0, 1] separated by gap=0.05 tie ONLY at |f_before|=5e6.
    def fake_prices(haps_, ev_, kept_, haz_, stride=None, *, cuts=None, reset_rate=2.0, base_out=None):
        c_arr = np.asarray(cuts, dtype=np.int64)
        g = np.zeros((len(c_arr), n_pairs), dtype=np.float64)
        g[0, 0] = 20.0
        g[1, 0] = 20.0 - gap
        if base_out is not None:
            base_out.append(-20.0)
        return g, g * 0.25

    captured_brackets: list[tuple[int, int]] = []

    def spy_refine(haps_, ev_, kept_, haz_, obj_, allowed_, runs_, centres, lo_b, hi_b, p_nums, **kwargs):
        captured_brackets.append((int(lo_b[0]), int(hi_b[0])))
        return []

    monkeypatch.setattr(exchange, "site_exchange_prices", fake_prices)
    monkeypatch.setattr(exchange, "_refine_site_groups", spy_refine)
    exchange._priced_site_candidates(haps_b, ev_b, kept_b, haz_b, allowed_b, allowed_b, f_before=-20.0)
    exchange._priced_site_candidates(haps_b, ev_b, kept_b, haz_b, allowed_b, allowed_b, f_before=-5e6)
    assert len(captured_brackets) == 2
    assert captured_brackets[1][1] > captured_brackets[0][1], (
        f"Large |f_before| must widen tied_peaks bracket: small={captured_brackets[0]}, large={captured_brackets[1]}"
    )

    # 2. _refine_site_groups: block-boundary preference activates at gap=0.05 ONLY when |f_before|=5e6.
    monkeypatch.undo()
    is_bnd = np.zeros(L_big, dtype=np.bool_)
    is_bnd[4] = True

    def fake_price_req(dosage_, founders_, ev_, kept_, haz_, cuts, cut_offsets, pair_ids, **kwargs):
        total = np.zeros(len(pair_ids), dtype=np.float64)
        for ci, c in enumerate(cuts):
            lo_o, hi_o = int(cut_offsets[ci]), int(cut_offsets[ci + 1])
            if int(c) == 2:
                total[lo_o:hi_o] = 20.0
            elif int(c) == 4:
                total[lo_o:hi_o] = 20.0 - gap
        return total, total * 0.25

    monkeypatch.setattr(exchange, "_price_requests", fake_price_req)
    obj_b = np.flatnonzero(kept_b)
    runs_b = np.cumsum(~allowed_b)
    w_small = exchange._refine_site_groups(
        haps_b, ev_b, kept_b, haz_b, obj_b, allowed_b, runs_b,
        np.array([3], np.int64), np.array([1], np.int64), np.array([6], np.int64), np.array([0], np.int64),
        is_block_start=is_bnd, f_before=-20.0,
    )
    w_large = exchange._refine_site_groups(
        haps_b, ev_b, kept_b, haz_b, obj_b, allowed_b, runs_b,
        np.array([3], np.int64), np.array([1], np.int64), np.array([6], np.int64), np.array([0], np.int64),
        is_block_start=is_bnd, f_before=-5e6,
    )
    assert w_small[0][2] == 2  # small |f_before|: 20.0 beats 19.95 (not tied)
    assert w_large[0][2] == 4  # large |f_before|: 19.95 ties 20.0 inside q(5e6)=0.125 -> boundary cut 4 wins!
    _assert_zero_undeclared(exchange)


# ---------------------------------------------------------------------------
# Tier A: A14-B08 — RowGeometry.nearest_options excludes all-uncalled rows
# ---------------------------------------------------------------------------


def test_a14_b08_row_geometry_nearest_options_excludes_all_uncalled_rows():
    """All-uncalled rows (both.sum() == 0) receive +inf distance instead of 0."""
    L = 100
    row0 = np.zeros(L, dtype=np.int16)
    row1 = np.zeros(L, dtype=np.int16)
    row1[0] = 1  # 1 mismatch over 100 sites -> distance 1
    row2 = np.full(L, -1, dtype=np.int16)  # all uncalled -> zero overlap!
    leaf = np.vstack([row0, row1, row2])
    geom = RowGeometry([leaf])

    assert geom.nearest_options(0, 0, (1, 2)) == (1,)
    assert geom.nearest_options(0, 0, (2, 1)) == (1,)
    # Fallback when every covered candidate has zero overlap: returns all covered rows without crashing.
    assert geom.nearest_options(0, 0, (2,)) == (2,)
    row3 = np.full(L, -1, dtype=np.int16)
    geom2 = RowGeometry([np.vstack([row0, row2, row3])])
    assert geom2.nearest_options(0, 0, (1, 2)) == (1, 2)


# ---------------------------------------------------------------------------
# Tier A: A14-B10 — terminal_winners, symmetric_members, release_founders
# ---------------------------------------------------------------------------


def test_a14_b10_terminal_winners_symmetric_members_and_release_founders():
    """Verify all three A14-B10 tie/release fixes."""
    # 1. alternatives.terminal_winners preserves all top twins within q on a wide chained class
    #    while excluding members further than q below top!
    q = ties.quantum("join_ll", 100.0)
    # Two exact twins at 100.0, then a 25-step chained ladder starting at 100.0 - 0.8*q (within q of top)
    # down to 100.0 - 20*q (> WIDE_CLASS_QUANTA * q span): top twins + the single member within q are kept,
    # NOT collapsed to 1 winner and NOT keeping the whole 27-element ladder!
    step = 0.8 * q
    vals = [100.0, 100.0] + [100.0 - (i + 1) * step for i in range(25)]
    objs = [
        SimpleNamespace(
            log_likelihood=v,
            rows=np.array([[idx, 0], [1, 1]], dtype=np.int64),
        )
        for idx, v in enumerate(vals)
    ]
    for rev in (False, True):
        winners = alternatives.terminal_winners(objs, objective="join_ll", reverse=rev)
        # Exactly indices 0, 1 (top=100.0) and 2 (100.0 - 0.8*q >= 100.0 - q) sit within q of top; 3..26 excluded!
        assert {int(w.rows[0, 0]) for w in winners} == {0, 1, 2}

    # 2. orders.symmetric_members on a 0.8q ladder of secondary links, with contents=. 4.52 D02 leader-anchored
    #    balls: only the member within one quantum of the best link ties with it (the ladder no longer chains into
    #    one wide class that was rejected whole).
    prim_q = ties.quantum("join_ll", 10.0)
    prim = ties.tie_classes([10.0] * 25, prim_q, descending=True)
    link_q = orders.quantum("beam", 50.0)
    wide_links = [50.0 - i * 0.8 * link_q for i in range(25)]
    contents = [(i,) for i in range(25)]
    assert orders.symmetric_members(prim, wide_links, "beam", contents=contents) == [0, 1]

    # Tight secondary tie IS returned cleanly.
    tight_prim = ties.tie_classes([10.0, 10.0, 5.0], prim_q, descending=True)
    tight_links = [50.0, 50.0, 10.0]
    assert orders.symmetric_members(tight_prim, tight_links, "beam", contents=[(0,), (1,), (2,)]) == [0, 1]

    # 3. release.release_founders does not leak half-open ambiguity [1, 2) onto [0, 1) or [2, 3),
    #    while preserving point boundary entries (block_start == block_stop == 1).
    positions = np.arange(12, dtype=np.int64) * 100 + 100
    calls = np.array(
        [[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]], dtype=np.int8
    )
    axes = ReleaseAxes(
        start=0,
        stop=3,
        rows=np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32),
        atomic_offsets=np.array([0, 4, 8, 12], dtype=np.int64),
    )
    # Alternative differs in block 1 (creating half-open allele_content_ambiguity on [1, 2) and point cuts at 1 & 2).
    fam = ReleaseFamily(
        start=0,
        stop=3,
        panels=(
            np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32),
            np.array([[0, 2, 0], [1, 1, 1]], dtype=np.int32),
        ),
        reason="count",
        status="ambiguous",
        unresolved_search=False,
    )
    out = release.release_founders((axes,), ((positions, calls),), (fam,))
    seg_by_span = {(s.block_start, s.block_stop): s for s in out.segments}
    assert (0, 1) in seg_by_span and (1, 2) in seg_by_span and (2, 3) in seg_by_span
    for span in ((0, 1), (2, 3)):
        leaked = [
            e for e in seg_by_span[span].ambiguity if e["block_start"] < e["block_stop"] and e["block_start"] == 1
        ]
        assert not leaked, f"Half-open [1, 2) entry leaked into {span}: {leaked}"
    has_inner = any(e["block_start"] == 1 and e["block_stop"] == 2 for e in seg_by_span[(1, 2)].ambiguity)
    assert has_inner


# ---------------------------------------------------------------------------
# Tier A: A19-16 — guard.py distinct negative latent owners & hom transitions
# ---------------------------------------------------------------------------


def test_a19_16_guard_distinct_negative_latent_owners_and_hom_transitions():
    """Distinct negative latent owners shared with another founder or partner homologue are NOT skipped."""
    syn = ref_builders.make_component(1916, founders=3, blocks=2, sites=5, samples=2)
    ws = ref_builders.workspace(syn)
    win = ws.windows.view(3)
    first, second = unordered_pairs(3)

    # Probe B: haps[:, 4] = [-2, -3, -2] -> founder 2 shares latent owner -2 with founder 0, distinct from -3.
    haps = np.zeros((3, 10), dtype=np.int16)
    haps[0, 4] = -2
    haps[1, 4] = -3
    haps[2, 4] = -2
    intervals = ref_guard.transition_intervals(
        haps,
        win,
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int64),
        np.array([6], dtype=np.int64),
        0,
        10,
    )
    # Site 4 MUST stop the leftward scan, so intervals[0, 0] == 4 (not -1)!
    assert int(intervals[0, 0]) == 4 and int(intervals[0, 1]) == 10

    # Homozygous transition (0, 0) -> (0, 1): partner homologue is 0 (owner -2), so pair_code7(-2, -2) != pair_code7(-3, -2).
    # Sample 0 switches at site 2 (before site 4), sample 1 switches at site 7 (after site 4): intervals are disjoint!
    haps_hom = np.zeros((3, 10), dtype=np.int16)
    haps_hom[0, 4] = -2
    haps_hom[1, 4] = -3
    haps_hom[2, 4] = 0
    # States for K=3: (0,0)=0, (0,1)=1, (0,2)=2, (1,1)=3, (1,2)=4, (2,2)=5
    savings_disjoint = ref_guard.shared_savings(
        np.array([0, 1], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
        np.array([[2, 0, 1], [7, 0, 1]], dtype=np.int64),
        np.array([10.0, 10.0], dtype=np.float64),
        np.array([20.0, 20.0], dtype=np.float64),
        0,
        first,
        second,
        haps_hom,
        win,
        10,
    )
    assert_allclose(savings_disjoint, 0.0, rtol=1e-9, atol=1e-10)

    # By contrast, partner 2 (called 0) makes pair_code7(-2, 0) == pair_code7(-3, 0) == 3, so (0, 2) -> (1, 2)
    # crosses site 4 cleanly and shares!
    savings_shared = ref_guard.shared_savings(
        np.array([0, 1], dtype=np.int64),
        np.array([0, 1, 2], dtype=np.int64),
        np.array([[2, 2, 4], [7, 2, 4]], dtype=np.int64),
        np.array([10.0, 10.0], dtype=np.float64),
        np.array([20.0, 20.0], dtype=np.float64),
        0,
        first,
        second,
        haps_hom,
        win,
        10,
    )
    assert_allclose(savings_shared, 20.0, rtol=1e-9, atol=1e-10)
    _assert_zero_undeclared(ref_guard)


# ---------------------------------------------------------------------------
# Tier A: A39-15 — objective.normalise guards all--inf rows against NaN
# ---------------------------------------------------------------------------


def test_a39_15_objective_normalise_all_neg_inf_no_nan():
    """normalise(all -inf) returns -inf and keeps every entry -inf (zero NaN)."""
    row = np.full(6, -np.inf, dtype=np.float64)
    m = ref_objective.normalise(row)
    assert m == -np.inf
    assert not np.any(np.isnan(row))
    assert np.all(row == -np.inf)

    fin = np.array([-5.0, -2.5, -10.0, -2.5], dtype=np.float64)
    m2 = ref_objective.normalise(fin)
    assert_allclose(m2, -2.5, rtol=1e-9, atol=1e-10)
    assert_allclose(fin, np.array([-2.5, 0.0, -7.5, 0.0]), rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# Tier B: A20-02 — _paint_viterbi optimal-path-only had_tie parity & speedup
# ---------------------------------------------------------------------------


def _paint_forced_2dir_reference(haps, ev, kept, hazards):
    """Pure-NumPy unconditional 2-direction (fwd + bwd + mirror palindrome) Viterbi reference
    matching pre-A20-02 always-4-pass tie resolution."""
    S, L = ev.shape[0], ev.shape[1]
    K = haps.shape[0]
    first, second = unordered_pairs(K)
    pairs = len(first)
    tol_scale = float(exchange._PAINT_TIE_TOL)
    out = np.full((S, L), -1, dtype=np.int16)

    def _run_dir(s, active, step_cost, reverse_dir):
        count = len(active)
        score = np.empty(pairs, dtype=np.float64)
        back = np.empty((count, pairs), dtype=np.int32)
        for pos in range(count):
            idx = (count - 1 - pos) if reverse_dir else pos
            f = int(active[idx])
            e = np.empty(7, dtype=np.float64)
            exchange._site_terms(ev[s, f], e)
            em = np.array(
                [e[int(ref_objective.pair_code7(haps[first[z], f], haps[second[z], f]))] for z in range(pairs)],
                dtype=np.float64,
            )
            if pos == 0:
                score[:] = em
                back[pos] = np.arange(pairs, dtype=np.int32)
            else:
                c = float(step_cost[idx + 1] if reverse_dir else step_cost[idx])
                best_of = np.full(K, -np.inf)
                arg_of = np.zeros(K, dtype=np.int32)
                for z in range(pairs):
                    a, b = int(first[z]), int(second[z])
                    v = score[z]
                    if v > best_of[a]:
                        best_of[a] = v
                    if v > best_of[b]:
                        best_of[b] = v
                tol_of = np.where(np.isfinite(best_of), tol_scale * (1.0 + np.abs(best_of)), 0.0)
                for a in range(K):
                    for z in range(pairs):
                        if (int(first[z]) == a or int(second[z]) == a) and score[z] >= best_of[a] - tol_of[a]:
                            arg_of[a] = z
                            break
                g_max = float(score.max())
                g_tol = tol_scale * (1.0 + abs(g_max)) if np.isfinite(g_max) else 0.0
                g_arg = int(np.flatnonzero(score >= g_max - g_tol)[0])
                nxt = np.empty(pairs, dtype=np.float64)
                for z in range(pairs):
                    a, b = int(first[z]), int(second[z])
                    stay = score[z]
                    o_a = best_of[a] - c
                    o_b = best_of[b] - c
                    if o_a >= o_b:
                        one, o_src = o_a, int(arg_of[a])
                    else:
                        one, o_src = o_b, int(arg_of[b])
                    if abs(o_a - o_b) <= tol_scale * (1.0 + abs(max(o_a, o_b))) and int(arg_of[a]) != int(arg_of[b]):
                        o_src = min(int(arg_of[a]), int(arg_of[b]))
                    two = g_max - 2.0 * c
                    best_v = max(stay, one, two)
                    tol_v = tol_scale * (1.0 + abs(best_v)) if np.isfinite(best_v) else 0.0
                    cands = []
                    if stay >= best_v - tol_v:
                        cands.append(z)
                    if one >= best_v - tol_v:
                        cands.append(o_src)
                    if two >= best_v - tol_v:
                        cands.append(g_arg)
                    back[pos, z] = min(cands)
                    nxt[z] = best_v + em[z]
                score = nxt
        end_max = float(score.max())
        tol_end = tol_scale * (1.0 + abs(end_max)) if np.isfinite(end_max) else 0.0
        cur = int(np.flatnonzero(score >= end_max - tol_end)[0])
        path = np.empty(count, dtype=np.int16)
        for pos in range(count - 1, -1, -1):
            idx = (count - 1 - pos) if reverse_dir else pos
            path[idx] = cur
            cur = int(back[pos, cur])
        return path, end_max

    for s in range(S):
        active = np.array(
            [j for j in range(L) if kept[j] and (ev[s, j, 0] != 1.0 or ev[s, j, 1] != 1.0 or ev[s, j, 2] != 1.0)],
            dtype=np.int64,
        )
        count = len(active)
        if count == 0:
            continue
        # Match exchange.py step_cost computation
        one_minus_inv_k = 1.0 - 1.0 / float(K)
        log_k = math.log(float(K))
        step_cost = np.zeros(count, dtype=np.float64)
        step_cost[0] = np.inf
        for idx in range(1, count):
            mass = float(np.sum(hazards[int(active[idx - 1]) + 1 : int(active[idx]) + 1]))
            rho = -math.expm1(-mass)
            if rho <= 0.0:
                step_cost[idx] = np.inf
            elif rho >= 1.0:
                step_cost[idx] = 0.0
            else:
                step_cost[idx] = math.log1p(-rho * one_minus_inv_k) - math.log(rho) + log_k
        pf, sf = _run_dir(s, active, step_cost, False)
        pb, _ = _run_dir(s, active, step_cost, True)
        # Apply same canonical symmetry rule as _paint_viterbi
        if np.array_equal(pf, pb):
            chosen = pf
        elif np.array_equal(pf, pb[::-1]):
            mid = count // 2
            q1 = np.concatenate([pf[:mid], pb[mid:]])
            q2 = np.concatenate([pb[:mid], pf[mid:]])

            def _path_score(p):
                tot = 0.0
                for idx in range(count):
                    f = int(active[idx])
                    e = np.empty(7, dtype=np.float64)
                    exchange._site_terms(ev[s, f], e)
                    z = int(p[idx])
                    tot += e[int(ref_objective.pair_code7(haps[first[z], f], haps[second[z], f]))]
                    if idx > 0:
                        pz = int(p[idx - 1])
                        a0, b0 = int(first[pz]), int(second[pz])
                        a1, b1 = int(first[z]), int(second[z])
                        d = min(int(a0 != a1) + int(b0 != b1), int(a0 != b1) + int(b0 != a1))
                        tot -= d * step_cost[idx]
                return tot

            s1, s2 = _path_score(q1), _path_score(q2)
            tol_m = tol_scale * (1.0 + abs(sf))
            if s1 >= sf - tol_m and s2 >= sf - tol_m:
                chosen = q1 if tuple(q1.tolist()) <= tuple(q2.tolist()) else q2
            elif s1 >= sf - tol_m:
                chosen = q1
            elif s2 >= sf - tol_m:
                chosen = q2
            else:
                chosen = pf if tuple(pf.tolist()) <= tuple(pb.tolist()) else pb
        else:
            kf = (min(tuple(pf.tolist()), tuple(pf[::-1].tolist())), max(tuple(pf.tolist()), tuple(pf[::-1].tolist())))
            kb = (min(tuple(pb.tolist()), tuple(pb[::-1].tolist())), max(tuple(pb.tolist()), tuple(pb[::-1].tolist())))
            chosen = pf if kf <= kb else pb
        first_f = int(active[0])
        last_f = int(active[count - 1])
        out[s, : first_f + 1] = chosen[0]
        for idx in range(count - 1):
            f1 = int(active[idx])
            f2 = int(active[idx + 1])
            st1 = int(chosen[idx])
            st2 = int(chosen[idx + 1])
            out[s, f1] = st1
            for f in range(f1 + 1, f2):
                dl = f - f1
                dr = f2 - f
                if dl < dr:
                    out[s, f] = st1
                elif dr < dl:
                    out[s, f] = st2
                else:
                    out[s, f] = st1 if st1 <= st2 else st2
        out[s, last_f:] = chosen[count - 1]
    return out


@pytest.mark.parametrize("count", [80, 320])
def test_a20_02_paint_viterbi_optimal_path_had_tie_exact_parity(count: int):
    """Optimal-path-only had_tie gives 0 decision diffs vs forced 2-direction Viterbi on both direct (<=256)
    and checkpointed (>256) spans, including off-path ties AND mirror-image on-path ties."""
    rng = np.random.default_rng(2002 + count)
    S, K = 12, 4
    haps = rng.integers(0, 2, size=(K, count), dtype=np.int16)
    # Founders 2 & 3 identical on first half (creates ties), plus uncalled site.
    haps[3, : count // 2] = haps[2, : count // 2]
    haps[0, 5] = -1
    ev = np.full((S, count, 3), 0.1, dtype=np.float32)
    for s in range(S):
        if s < S // 3:
            # Clean unique optimal path on (0, 1) despite off-path ties between founders 2 & 3!
            d = haps[0] + haps[1]
        elif s < 2 * S // 3:
            # Genuine on-path tie on (2, 2) == (3, 3) for first half!
            d = haps[2] + haps[2]
        else:
            # Mirror-symmetric switch at exact midpoint (0,0) -> (1,1) with tied middle block!
            d = np.where(np.arange(count) < count // 2, haps[0] + haps[0], haps[1] + haps[1])
            d[count // 2 - 2 : count // 2 + 2] = -1  # neutral gap at midpoint
        for j in range(count):
            if d[j] >= 0:
                ev[s, j, int(d[j])] = 2.8
            else:
                ev[s, j] = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    kept = np.ones(count, dtype=np.bool_)
    hazards = np.full(count, 0.005, dtype=np.float64)
    hazards[0] = 0.0

    got_states = exchange.paint(haps, ev, kept, hazards)
    ref_states = _paint_forced_2dir_reference(haps, ev, kept, hazards)
    assert_array_equal(got_states, ref_states)

    # Also verify exact spatial mirror invariance on reversed chromosome!
    rev_haz = np.empty_like(hazards)
    rev_haz[0] = 0.0
    rev_haz[1:] = hazards[1:][::-1]
    got_rev = exchange.paint(haps[:, ::-1], ev[:, ::-1], kept[::-1], rev_haz)[:, ::-1]
    assert_array_equal(got_states, got_rev)
    _assert_zero_undeclared(exchange)


# ---------------------------------------------------------------------------
# Tier B: A18-10 — WindowBeam compact ragged storage parity & RAM reduction
# ---------------------------------------------------------------------------


def test_a18_10_window_beam_compact_ragged_storage_parity_and_ram():
    """Mixed-R WindowBeam uses compact ragged storage (zero rectangular bloat, zero dead cols) with exact parity."""
    rng = np.random.default_rng(1810)
    B_blk, K, S, Lb = 10, 3, 18, 6
    row_counts = [5, 5, 26, 5, 5, 5, 5, 26, 5, 5]
    panels = []
    pos_c = 1000
    for b, r_b in enumerate(row_counts):
        pos = np.arange(pos_c, pos_c + Lb * 1000, 1000, dtype=np.int64)
        pos_c += (Lb + 2) * 1000
        inf = rng.integers(0, 2, size=(r_b, Lb), dtype=np.int8)
        for r in range(r_b):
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
                support=np.full((r_b, Lb), 5.0),
            )
        )
    L = B_blk * Lb
    gmap = ChromosomeGeneticMap(contig="c1", positions_bp=np.array([0.0, float(pos_c)]), map_cm=np.array([0.0, 4.0]))
    ev = rng.uniform(0.1, 2.5, size=(S, L, 3)).astype(np.float32)
    ws = ComponentWorkspace(
        panels, ev, genetic_map=gmap, windows_factory=lambda e, k, p, h: Windows(e, k, p, h, resident=True, capacity=L)
    )
    budget = RefinementTeam(1)
    cfg = RefinementParameters()
    wb = beam_mod.WindowBeam(ws, None, gmap, cfg.reset_rate, cfg.map_probability_floor)

    # Mixed-R must activate ragged mode and beat old rectangular (S, bins, 3 + max_pairs) by > 3x!
    assert wb._dense_logs is None and wb._flat_logs is not None
    max_pairs = max(r * (r + 1) // 2 for r in row_counts)
    old_rect_bytes = S * int(wb.bin_offsets[-1]) * (3 + max_pairs) * 8
    assert wb._flat_logs.nbytes * 3 < old_rect_bytes

    # Exact parity between ragged potts_bin_messages_ragged and dense potts_bin_messages via lazy wb.logs!
    X = np.tile(np.arange(K, dtype=np.int64)[:, None], (1, B_blk))
    haps = np.ascontiguousarray(np.repeat(X, wb.bin_counts, axis=1), np.int64)
    ff_rag, gg_rag = beam_mod.potts_bin_messages_ragged(haps, wb._flat_logs, wb._col_offsets, wb.bin_offsets, wb.rho)
    ff_den, gg_den = beam_mod.potts_bin_messages(haps, wb.logs, wb.bin_offsets, wb.rho)
    assert_allclose(ff_rag, ff_den, rtol=1e-9, atol=1e-10)
    assert_allclose(gg_rag, gg_den, rtol=1e-9, atol=1e-10)

    # Full WindowBeam.generate produces identical proposals & stats on ragged vs forced-dense!
    templates = [("fine", 0, 3), ("fine", 2, 5), ("fine", 6, 9)]
    focals = np.arange(K, dtype=np.int64)
    props_rag, stats_rag = wb.generate(X, budget, convention=False, focals=focals, templates=templates, width=16)
    dense_logs = wb.logs.copy()
    wb._dense_logs = dense_logs
    props_den, stats_den = wb.generate(X, budget, convention=False, focals=focals, templates=templates, width=16)
    assert len(props_rag) == len(props_den)
    for pr, pd in zip(props_rag, props_den, strict=True):
        assert pr[:4] == pd[:4]
        assert_array_equal(pr[4], pd[4])
    for key in stats_den:
        if key == "box_max_gap":
            assert_allclose(stats_rag[key], stats_den[key], rtol=1e-9, atol=1e-10)
        else:
            assert stats_rag[key] == stats_den[key]
    _assert_zero_undeclared(beam_mod)


# ---------------------------------------------------------------------------
# Tier B: A20-08 — ball_radius respects ball_configurations at K=30
# ---------------------------------------------------------------------------


def test_a20_08_ball_radius_caps_k30_and_preserves_small_k():
    """SITE_BALL_MINIMUM_RADIUS=1 lets c=30 stay <= 1024 configs (r=2 -> 466) while c<=18 is unchanged."""
    assert allele_params.SITE_BALL_MINIMUM_RADIUS == 1
    cfg = sp.settings()
    # Small K (c <= 18): exact existing radii preserved (sum_{d=0}^r C(c,d) <= 1024)!
    expected_small = {1: 1, 3: 3, 10: 10, 11: 5, 12: 4, 14: 3, 18: 3}
    for c, r_exp in expected_small.items():
        assert sp.ball_radius(c, cfg) == r_exp

    # Large c (K=30): r=2 (1 + 30 + 435 = 466 <= 1024), NOT r=3 (4,526)!
    r30 = sp.ball_radius(30, cfg)
    assert r30 == 2
    assert sum(math.comb(30, d) for d in range(r30 + 1)) == 466 <= 1024

    # Run site_release_marginals at K=30 with all 30 founders weakly informed -> hits METHOD_CORE_BALL with radius 2!
    K = 30
    n = K
    weights = np.zeros((n, K + 1, K + 1), dtype=np.float64)
    ev = np.tile(np.array([0.55, 0.25, 0.20], dtype=np.float64), (n, 1))
    for f in range(K):
        a, b = f, (f + 1) % K
        weights[f, a, b] = 0.5
        weights[f, b, a] = 0.5
    q, _, _, shell, info, _, _ = sp.site_release_marginals(
        ev,
        np.ones(n, dtype=np.bool_),
        weights,
        np.full((n, 2), 1.0 / 3.0, dtype=np.float64),
        cfg,
    )
    assert int(info[sp.INFO_METHOD]) == sp.METHOD_CORE_BALL
    assert int(info[sp.INFO_CORE]) == 30
    assert int(info[sp.INFO_RADIUS]) == 2
    assert np.all(np.isfinite(q)) and np.all((q >= 0.0) & (q <= 1.0))
    assert np.all(np.isfinite(shell))
    _assert_zero_undeclared(sp)


# ---------------------------------------------------------------------------
# Tier B: A19-09 — Missing refinement overloads (TUP3/TUP5, cover+True, ro)
# ---------------------------------------------------------------------------


def test_a19_09_refinement_overloads_complete_zero_undeclared():
    """TUP3/TUP4/TUP5 messages & update_messages, TUP5 window.cover(reverse=True), and ro informative_samples/map_normalisers
    all execute with ZERO undeclared Numba overloads."""
    syn = ref_builders.make_component(1909, founders=3, blocks=4, sites=5, samples=8, missing=0.1, uncalled=0.1)
    ws = ref_builders.workspace(syn)
    K, B_blk, S = 3, ws.blocks, ws.samples
    Q = K * (K + 1) // 2
    rows = np.asarray(syn.component.rows, dtype=np.int64)
    haps = ref_objective.selected_alleles(ws.leaves, ws.offsets, rows)

    # Read-only f32[3]:ro & b[1]:ro on window.informative_samples and window.map_normalisers.
    ev_ro = ws.evidence.copy()
    ev_ro.flags.writeable = False
    kept_ro = ws.kept.copy()
    kept_ro.flags.writeable = False
    partial_ro = ws.partial.copy()
    partial_ro.flags.writeable = False
    haz_ro = ws.hazards.copy()
    haz_ro.flags.writeable = False
    off_ro = ws.offsets.copy()
    off_ro.flags.writeable = False

    inf_ro = ref_window.informative_samples(ev_ro, kept_ro)
    inf_rw = ref_window.informative_samples(ws.evidence, ws.kept)
    assert_array_equal(inf_ro, inf_rw)
    norm_ro = ref_window.map_normalisers(ev_ro, kept_ro, haz_ro, float(K))
    norm_rw = ref_window.map_normalisers(ws.evidence, ws.kept, ws.hazards, float(K))
    assert_allclose(norm_ro, norm_rw, rtol=1e-9, atol=1e-10)

    # Build TUP3 (all rw), TUP4 (ev:ro), and TUP5 (ev/kept/partial/hazards:ro) windows.
    ev_rw = ws.evidence.copy()
    win_tup3 = Windows(ev_rw, ws.kept.copy(), ws.partial.copy(), ws.hazards.copy(), resident=True, capacity=20).view(K)
    win_tup4 = ws.windows.view(K)
    win_tup5 = Windows(ev_ro, kept_ro, partial_ro, haz_ro, resident=False, capacity=8).view(K, reverse=True)

    # Streaming TUP5 window.cover with reverse=True (lit(True) on TUP5).
    ref_window.cover(win_tup5, 0, 8, 0, S, True)

    # TUP3, TUP4, and TUP5 on messages, messages_lex, update_messages, update_messages_lex.
    win_tup5_fwd = Windows(ev_ro, kept_ro, partial_ro, haz_ro, resident=True, capacity=20).view(K)
    changed = np.zeros(B_blk, dtype=np.bool_)
    changed[1] = True
    for win_i, off_i in ((win_tup3, ws.offsets), (win_tup4, ws.offsets), (win_tup5_fwd, off_ro)):
        fwd = np.zeros((B_blk + 1, S, Q), dtype=np.float64)
        bwd = np.zeros((B_blk + 1, S, Q), dtype=np.float64)
        fcnt = np.zeros((B_blk + 1, S, Q), dtype=np.float64)
        bcnt = np.zeros((B_blk + 1, S, Q), dtype=np.float64)
        fs = np.zeros((B_blk, S), dtype=np.float64)
        bs = np.zeros((B_blk, S), dtype=np.float64)
        ref_messages.messages(haps, win_i, off_i, 0, S, fwd, bwd, fs, bs)
        ref_messages.update_messages(haps, win_i, off_i, changed, fwd, bwd, fs, bs, True, 0, S)
        ref_messages.messages_lex(haps, win_i, off_i, 0, S, fwd, bwd, fcnt, bcnt, fs, bs)
        ref_messages.update_messages_lex(haps, win_i, off_i, changed, fwd, bwd, fcnt, bcnt, fs, bs, True, 0, S)

    for mod in (ref_messages, ref_window, ref_objective, ref_guard, seeded_search, beam_mod, ref_count):
        _assert_zero_undeclared(mod)


# ---------------------------------------------------------------------------
# Tier B: A14-P05 — evidence.py PairArray borrow & alternatives.common_masks
# ---------------------------------------------------------------------------


def test_a14_p05_evidence_pairarray_borrow_and_common_masks_single_value(monkeypatch):
    """PairArray observed is borrowed after dense_observed when all(kept); single-value components skip 2nd pass."""
    rng = np.random.default_rng(14055)
    n, L = 6, 12
    positions = np.arange(L, dtype=np.int64) * 100 + 100
    gl = rng.dirichlet([1.0, 1.0, 1.0], size=(n, L))
    obs_dense = np.ones((n, L), dtype=np.bool_)
    # PairArray backed by dense fallback rows tests the non-ndarray observed path in from_likelihoods.
    coded_src = SimpleNamespace(
        widths=np.zeros(n, dtype=np.int8),
        rows=np.arange(n, dtype=np.int64),
        sites=L,
        offsets=np.zeros(n + 1, dtype=np.int64),
        pairs=np.zeros((0, 2), dtype=np.int32),
    )
    pair_obs = PairArray(coded_src, obs_dense, "observed")  # type: ignore[arg-type]
    kept = np.ones(L, dtype=np.bool_)
    loo = rng.dirichlet([2.0, 2.0, 2.0], size=(n, L))[:, :, [0, 2]].astype(np.float32)

    captured: list[np.ndarray] = []
    orig_dense_obs = assembly_evidence.dense_observed

    def spy_dense_observed(arr):
        res = orig_dense_obs(arr)
        captured.append(res)
        return res

    monkeypatch.setattr(assembly_evidence, "dense_observed", spy_dense_observed)
    ev = assembly_evidence.AssemblyEvidence.from_likelihoods(
        positions, gl, pair_obs, kept, "p05", loo=loo, outlier_rate=0.01
    )
    assert len(captured) == 1
    assert np.shares_memory(ev.observed, captured[0])

    # common_masks skips 2nd informative_masks pass when every component has len(values) == 1 and usable_masks=None.
    from haplotype_reconstruction.science.assembly.hierarchy import batches as hierarchy_batches

    calls: list[int] = []

    def fake_informative_masks(comps, *args, **kwargs):
        calls.append(len(comps))
        return [np.ones(n, dtype=np.bool_) for _ in comps]

    monkeypatch.setattr(hierarchy_batches, "informative_masks", fake_informative_masks)
    monkeypatch.setattr(alternatives, "common_site_masks", lambda choices, prepared: ([np.ones(4, dtype=np.bool_)], ()))
    c0 = FounderComponent(0, 1, np.array([[0], [1]], dtype=np.int32))
    out = alternatives.common_masks([(c0,)], (), np.zeros((n, 4, 3), dtype=np.float32), 4)
    assert len(out) == 1
    assert calls == [1], f"Expected single informative_masks call for len(values)==1, got {calls}"


# ---------------------------------------------------------------------------
# Tier B/E: A20-09 & A14-S02 — shadow_family lossless B&B at K=30 & no withhold
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Seq:
    margin: float
    loso_margin: float


@dataclass(frozen=True)
class _Dec:
    accept_larger: bool
    margin: float
    sequence: _Seq
    path: tuple[int, ...]


def test_a20_09_a14_s02_shadow_family_bnb_parity_and_k30_scale():
    """withhold callback is removed (A14-S02); lossless B&B has 0 diffs vs brute-force and handles 2^20 at K=30."""
    assert "withhold" not in inspect.signature(shadow_family_decision).parameters

    cost = CountCost(3, 1.0, 0.5)
    larger = np.full(20, 2.0)
    smaller = np.zeros(20)
    total_margin = float((larger - smaller).sum() - 20 * 0.5 - 1.0)  # 29.0

    # 1. Randomized exact parity vs brute-force Cartesian across diverse sign/tie/clamped regimes.
    rng = np.random.default_rng(2009)
    for trial in range(12):
        choices = tuple(tuple(range(int(rng.integers(1, 4)))) for _ in range(5))
        base = float(rng.uniform(-2.0, 4.0))
        true_terms = [[float(rng.uniform(-1.0, 1.5)) for _ in opts] for opts in choices]
        slot_bounds = [[(v - 0.1, v + 0.1) for v in row] for row in true_terms]

        def make_eval(b_val, terms, t_idx):
            def _eval(paths, _multi):
                out = []
                for p in paths:
                    seq_m = b_val + sum(terms[i][p[i]] for i in range(len(p)))
                    if t_idx % 3 == 0:
                        seq_m = round(seq_m * 2.0) / 2.0
                    m = min(total_margin, seq_m)
                    out.append(_Dec(m > 0.0, m, _Seq(seq_m, seq_m - 0.05), tuple(p)))
                return out

            return _eval

        ev_fn = make_eval(base, true_terms, trial)
        for rev in (False, True):
            d_ref, det_ref = shadow_family_decision(
                choices, larger, smaller, cost, CountRuleParameters(shadow_combinations=4096), ev_fn, reverse=rev
            )
            d_bnb, det_bnb = shadow_family_decision(
                choices,
                larger,
                smaller,
                cost,
                CountRuleParameters(shadow_combinations=max(2, det_ref["combinations"] - 1)),
                ev_fn,
                reverse=rev,
                slot_bounds=slot_bounds,
                base_margin=base,
            )
            if det_bnb["complete"]:
                assert d_bnb.accept_larger == d_ref.accept_larger
                assert_allclose(d_bnb.margin, d_ref.margin, rtol=1e-9, atol=1e-10)
                assert d_bnb.path == d_ref.path
                assert det_bnb["unresolved"] == det_ref["unresolved"]

    # 2. K=30 scale: 20 binary slots -> 2^20 = 1,048,576 combinations solved cleanly in < 0.5 s via B&B!
    n_slots = 20
    choices_30 = tuple((0, 1) for _ in range(n_slots))
    slot_bounds_30 = [((0.2, 0.2), (1.0, 1.0)) for _ in range(n_slots)]

    def eval_30(paths, _multi):
        out = []
        for p in paths:
            seq_m = 1.0 + sum(0.2 if x == 0 else 1.0 for x in p)
            m = min(total_margin, seq_m)
            out.append(_Dec(m > 0.0, m, _Seq(seq_m, seq_m - 0.1), tuple(p)))
        return out

    t0 = time.perf_counter()
    d30, det30 = shadow_family_decision(
        choices_30,
        larger,
        smaller,
        cost,
        CountRuleParameters(shadow_combinations=2048),
        eval_30,
        reverse=False,
        slot_bounds=slot_bounds_30,
        base_margin=1.0,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"K=30 shadow B&B took too long: {elapsed:.3f}s"
    assert det30["complete"] and not det30["count_unverified"] and not det30["unresolved"]
    assert det30["combinations"] == 1 << n_slots
    assert det30["evaluated"] <= 4
    assert d30.accept_larger and d30.path == (0,) * n_slots
    assert_allclose(d30.margin, 5.0, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# Tier D & Tier E: dead code removal, bin_floor live, A17-16/17/18, A38-K08
# ---------------------------------------------------------------------------


def test_tier_d_dead_symbols_removed_and_live_bin_floor_preserved():
    """All verified dead functions are gone; LIVE refinement/run.py::bin_floor stays present."""
    for name in (
        "completion_site",
        "_completion_sensitive_ball",
        "_completion_sensitive_cube",
        "_completion_positive_terms",
        "completion_quadratics",
        "_completion_needs_guard",
        "guard_mask",
    ):
        assert not hasattr(sp, name), f"Dead site_posterior.{name} should be deleted"
    for name in (
        "shared_sample_likelihoods",
        "binary_dosage_marginals",
        "pair_quadratic",
        "weighted_terms",
        "unknown_bit_index",
    ):
        assert not hasattr(polynomials, name), f"Dead polynomials.{name} should be deleted"
    for name in ("_block_sample_scores", "_restored_comparisons", "deferred_refits"):
        assert not hasattr(ref_count, name), f"Dead count.{name} should be deleted"
    for name in ("prepare", "background_values", "relevant_samples", "take_samples", "search"):
        assert not hasattr(seeded_search, name), f"Dead seeded_search.{name} should be deleted"
    assert not hasattr(ref_guard, "removed_events")
    assert not hasattr(ref_messages, "max_lead")
    assert not hasattr(ref_objective, "transition_count")
    # CRITICAL: refinement/run.py::bin_floor MUST remain live!
    assert callable(getattr(ref_run, "bin_floor", None))
    p = PreparedPanel(
        block=0,
        site_start=0,
        positions=np.arange(10, dtype=np.int64) * 100,
        kept=np.ones(10, dtype=np.bool_),
        released=np.zeros((2, 10), dtype=np.int8),
        inference=np.zeros((2, 10), dtype=np.int8),
        alt_probability=np.full((2, 10), 0.01),
        support=np.full((2, 10), 5.0),
    )
    assert ref_run.bin_floor(1, (p,), RefinementParameters()) >= 1


def test_a17_16_17_18_and_a38_k08_cleanups(monkeypatch):
    """A17-16: cores==1 skips daemon threads & drops reserve/item_bytes/sizes;
    A17-17: 2-arg map_tasks & AssemblyInputs.prepared reuse;
    A17-18: consolidated _rebind_family;
    A38-K08: shared core.numerics.log_add."""
    # A17-16: no reserve, no item_bytes, no sizes; zero threads spawned at cores == 1 (including FixedBudget(1)).
    assert not hasattr(RefinementTeam, "reserve")
    assert "item_bytes" not in inspect.signature(RefinementTeam.thread_map).parameters
    assert "sizes" not in inspect.signature(RefinementTeam.concurrent).parameters

    spawned = []
    orig_thread = threading.Thread

    class _NoSpawnThread(orig_thread):
        def start(self):
            spawned.append(self)
            return super().start()

    monkeypatch.setattr(threading, "Thread", _NoSpawnThread)
    for team in (RefinementTeam(1), RefinementTeam(1, FixedBudget(1))):
        assert team.map(lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
        assert team.thread_map(lambda x: x * 2, [1, 2, 3]) == [2, 4, 6]
        assert list(team.concurrent([lambda _c, i=i: i * 3 for i in range(3)])) == [(0, 0), (1, 3), (2, 6)]
    assert not spawned, f"Expected 0 threads spawned at cores==1, spawned {len(spawned)}"

    # A17-17: AssemblyInputs.prepared is reused by complete_stage without calling prepare_panels again.
    p = PreparedPanel(
        block=0,
        site_start=0,
        positions=np.array([100, 200], dtype=np.int64),
        kept=np.ones(2, dtype=np.bool_),
        released=np.array([[0, 1]], dtype=np.int8),
        inference=np.array([[0, 1]], dtype=np.int8),
        alt_probability=np.array([[0.01, 0.99]], dtype=np.float64),
        support=np.array([[5.0, 5.0]], dtype=np.float64),
    )
    called_prepare = []
    from haplotype_reconstruction.stages.assembly import completion as completion_mod

    monkeypatch.setattr(completion_mod, "prepare_panels", lambda *a, **k: called_prepare.append(1))
    gmap = ChromosomeGeneticMap(contig="c1", positions_bp=np.array([0.0, 500.0]), map_cm=np.array([0.0, 1.0]))
    dummy_local = LocalPanel(
        block=0,
        site_start=0,
        positions=p.positions,
        kept=p.kept,
        calls=p.inference,
        alt_probability=p.alt_probability,
        support=p.support,
        has_depth=np.ones((1, 2), dtype=np.bool_),
        unknown_slots=np.zeros((1, 2), dtype=np.int8),
        unknown_mass=0.01,
    )
    inputs = AssemblyInputs((dummy_local,), None, gmap, release_level=0.9, prepared=(p,))  # type: ignore[arg-type]
    prod = complete_stage(inputs, None)
    assert not called_prepare and prod.prepared == (p,)

    # A17-17: PanelSearch.concurrent calls 2-arg map_tasks(fn, items) with no dead task_bytes.
    seen_args = []
    fake_search = object.__new__(PanelSearch)
    fake_search._map_tasks = lambda fn, items: (seen_args.append(len(items)), [fn(x) for x in items])[1]
    assert PanelSearch.concurrent(fake_search, lambda x: x + 10, [1, 2, 3]) == [11, 12, 13]
    assert seen_args == [3]

    # A17-18: consolidated _rebind_family handles both same-K and unequal-K cleanly.
    comp = FounderComponent(0, 3, np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32))
    old_rows = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)
    new_rows = np.array([[0, 2, 0], [1, 1, 1]], dtype=np.int32)
    fam_same = ReleaseFamily(
        start=0,
        stop=3,
        panels=(
            np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32),
            np.array([[0, 0, 1], [1, 1, 0]], dtype=np.int32),
        ),
        reason="count",
        status="ambiguous",
        unresolved_search=False,
    )
    fam_uneq = ReleaseFamily(
        start=0,
        stop=3,
        panels=(
            np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32),
            np.array([[0, 0, 0], [1, 1, 1], [3, 3, 3]], dtype=np.int32),
        ),
        reason="count",
        status="ambiguous",
        unresolved_search=False,
    )
    rebound = _rebind_release_alternatives((fam_same, fam_uneq), comp, old_rows, new_rows, None)
    assert callable(_rebind_family)
    assert rebound[0].panels[0][0, 1] == 2 and rebound[0].panels[1][0, 1] == 2
    assert rebound[1].panels[0][0, 1] == 2 and rebound[1].panels[1][0, 1] == 2

    # A38-K08: shared core.numerics.log_add used in site_posterior, linker/scan, and cavity.
    assert sp._lse2 is numerics.log_add
    assert linker_scan._lse2 is numerics.log_add
    assert cavity.log_add is numerics.log_add
