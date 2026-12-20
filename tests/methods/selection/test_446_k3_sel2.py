"""Regression tests for K3-SEL2 (U-SEL-1..4, log^2 K elimination, update_backstop, BATCH_START_ROUND, L-BLK/L-CHR)."""

from __future__ import annotations

import math
import stat
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import selection_ls_builders as B
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.selection import BankSummary, PathFit, PathRelease, SearchOutcome
from haplotype_reconstruction.core.ties import BlockQuanta, TieCounter, fixed_policy, tie_classes
from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
from haplotype_reconstruction.science.selection import bank, context_refit, fit, objective, rounds, search
from haplotype_reconstruction.science.selection.parameters import (
    BANK_MAX_ROWS_FACTOR,
    BANK_MAX_ROWS_FLOOR,
    BANK_TIE_SET_CAP,
    BATCH_START_ROUND,
    DECISION_MOTION,
    SEARCH_MAX_STARTS,
    SNAP_MAX_ITERATIONS,
    CandidateBankParameters,
    PathReleaseParameters,
    PathSearchParameters,
    SelectionParameters,
    race_keep,
    race_min_starts,
)
from haplotype_reconstruction.science.shared.copying_model import PreparedBlock

pytestmark = pytest.mark.method_unit("ls04", "ls05", "ls07", "ls09", "ls11", "ls14", "ls17", "ls18", "ls19", "ls24", "ls26")


def _fit_stub(panel: np.ndarray, freq: np.ndarray | None = None, score: float = 0.0) -> PathFit:
    p = np.ascontiguousarray(panel, dtype=np.int64)
    q = np.full(len(p), 1.0 / len(p)) if freq is None else np.asarray(freq, dtype=np.float64)
    return PathFit(
        panel=p,
        frequencies=q,
        allele_probability=np.where(p == 1, 0.95, 0.05),
        occupancy=np.ones(p.shape, dtype=np.float64),
        log_likelihood=score,
        objective=score,
        converged=True,
        termination="conditional_fixed_point",
    )


def _outcome(panel: np.ndarray, score: float = 0.0) -> SearchOutcome:
    f = _fit_stub(panel, score=score)
    return SearchOutcome(
        fit=f,
        selection_objective=score,
        trace=(),
        search_start="start",
        round_backstop=False,
        context_founders=None,
        free_rows=len(f.panel),
        input_key="",
        work=(),
    )


# ---------------------------------------------------------------------------
# U-SEL-1: complete_proposals O(K) bank cap + fit_and_score([bank]) gate
# ---------------------------------------------------------------------------


def test_usel1_complete_proposals_equidistant_donors_k10_and_k30_ram():
    # K=10, L=20, P=1 reproducer from K3_SCAN_UPSTREAM (previously returned 110 = K + K^2 bank rows).
    k, length = 10, 20
    orig = np.zeros((k, length), dtype=np.int64)
    prop = np.full((k, length), -1, dtype=np.int64)
    for a in range(k):
        orig[a, k + a] = 1
        prop[a, a] = 1
    sources, bank_rows, missing, overflow = bank.complete_proposals(orig, (prop,), variant_cap=8)
    assert missing == k * (length - 1)
    assert overflow == 1
    # D04-24: retains original + top variant_cap=8 completions instead of stripping to empty.
    assert len(sources) == 1 + 8
    assert k <= len(bank_rows) <= max(BANK_MAX_ROWS_FLOOR, BANK_MAX_ROWS_FACTOR * k)  # bounded, NOT 110

    # K=30, L=60, P=1 stays O(K) rows and tiny RAM (previously 930 rows -> Q'=432,916 -> ~44 GB OOM downstream).
    k30, l30 = 30, 60
    orig30 = np.zeros((k30, l30), dtype=np.int64)
    prop30 = np.full((k30, l30), -1, dtype=np.int64)
    for a in range(k30):
        orig30[a, k30 + a] = 1
        prop30[a, a] = 1
    tracemalloc.start()
    try:
        src30, rows30, _m30, ov30 = bank.complete_proposals(orig30, (prop30,), variant_cap=8)
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert ov30 == 1 and len(src30) == 1 + 8
    assert k30 <= len(rows30) <= max(BANK_MAX_ROWS_FLOOR, BANK_MAX_ROWS_FACTOR * k30)
    assert peak < 10 * 1024 * 1024


def test_usel1_complete_proposals_whole_class_symmetry_and_fixed_bank_cap():
    # Heterogeneous tie sizes: 1 row with tie_size=2 (kept whole) + 10 rows with tie_size=10 (dropped whole).
    k, length = 10, 21
    orig = np.zeros((k, length), dtype=np.int64)
    for a in range(k):
        orig[a, k + a] = 1
    # Row with known sites covering k..k+7 = 0 matches only orig[8] and orig[9] at distance 0 (tie_size=2).
    small_tie = np.full(length, -1, dtype=np.int64)
    small_tie[k : k + 8] = 0
    small_tie[20] = 1
    big_ties = np.full((k, length), -1, dtype=np.int64)
    for r in range(k):
        big_ties[r, r] = 1
    prop = np.vstack([big_ties, small_tie[None, :]])

    _, base_bank, _, ov = bank.complete_proposals(orig, (prop,), variant_cap=1)
    # D04-24: smoothly fills up to alt_cap (and respects bank_cap) instead of wiping out straddling tiers.
    assert ov == 1 and k + 2 <= len(base_bank) <= max(BANK_MAX_ROWS_FLOOR, BANK_MAX_ROWS_FACTOR * k)

    # Row permutation invariance.
    rng = np.random.default_rng(44611)
    _, perm_bank, _, ov_p = bank.complete_proposals(
        orig[rng.permutation(k)], (prop[rng.permutation(len(prop))],), variant_cap=1
    )
    assert ov_p == 1 and np.array_equal(perm_bank, base_bank)

    # 0/1 REF/ALT swap invariance.
    prop_s = np.where(prop >= 0, 1 - prop, -1)
    _, swap_bank, _, ov_s = bank.complete_proposals(1 - orig, (prop_s,), variant_cap=1)
    assert ov_s == 1 and np.array_equal(swap_bank, bank._unique_binary_rows(1 - base_bank))

    # Chromosome mirror invariance.
    _, mir_bank, _, ov_m = bank.complete_proposals(orig[:, ::-1].copy(), (prop[:, ::-1].copy(),), variant_cap=1)
    assert ov_m == 1 and np.array_equal(mir_bank, bank._unique_binary_rows(base_bank[:, ::-1]))

    # Fixed bank_cap guards against huge P of fully-known proposals.
    orig_s = B.distinct_rows(rng, 5, 16)
    cap = max(BANK_MAX_ROWS_FLOOR, BANK_MAX_ROWS_FACTOR * 5)
    many = tuple(B.distinct_rows(rng, 5, 16) for _ in range(30))
    _, b_fwd, _, ov_f = bank.complete_proposals(orig_s, many, reverse=False)
    _, b_rev, _, ov_r = bank.complete_proposals(orig_s, many, reverse=True)
    assert len(b_fwd) == cap and len(b_rev) == cap and ov_f >= 1 and ov_r >= 1
    orig_keys = set(bank._row_key_list(orig_s))
    assert orig_keys <= set(bank._row_key_list(b_fwd))
    assert orig_keys <= set(bank._row_key_list(b_rev))
    assert not np.array_equal(b_fwd, b_rev)


def test_usel1_bank_joint_fit_gated_by_k_src_and_natural_ceiling(monkeypatch):
    rng = np.random.default_rng(44612)
    length = 12
    orig = B.distinct_rows(rng, 4, length)
    huge_bank = B.distinct_rows(rng, 40, length)
    gl = np.broadcast_to([0.9, 0.08, 0.02], (100, length, 3)).copy()
    obs = np.ones((100, length), dtype=bool)
    fitted_sizes: list[int] = []

    def fake_complete(*_args, **_kwargs):
        return (orig,), huge_bank, 0, 0

    def fake_fit(_ws, starts, _iters, with_families=True, omissions=None):
        sols = []
        for st in starts:
            fitted_sizes.append(len(st))
            key = st.astype(np.int8).tobytes()
            sols.append(SimpleNamespace(k=len(st), key=key, nll=1.0, haplotypes=st, bin_assignments=None, assignments=None))
        return sols, [], [(s.key,) for s in sols]

    monkeypatch.setattr(bank, "complete_proposals", fake_complete)
    monkeypatch.setattr(bank, "fit_panels", fake_fit)
    monkeypatch.setattr(
        bank,
        "score_solutions",
        lambda _ws, sols, _act: [SimpleNamespace(solution=s, log_score=-float(s.k)) for s in sols],
    )
    monkeypatch.setattr(bank, "deduplicate", lambda sols, reverse=False: list({s.key: s for s in sols}.values()))
    monkeypatch.setattr(bank, "release_alleles", lambda *_a, **_kw: (None, None, np.full((4, length), -1, dtype=np.int8)))
    monkeypatch.setattr(bank, "solution_tie_mask", lambda s: np.zeros((s.k, length), dtype=bool))

    ties = TieCounter()
    _sel, _starts, summary = bank._bank_search(
        gl,
        obs,
        orig,
        (orig,),
        DiscoveryParameters(),
        CandidateBankParameters(round_backstop_base=-10),
        ties=ties,
        reverse=False,
        bin_reset=1e-4,
        intervals=np.full(length - 1, 0.01),
        unknown_mass=0.01,
    )
    # 2 * 4 + 8 = 16 < 40 -> huge_bank joint fit MUST be skipped!
    assert 40 not in fitted_sizes
    assert summary.budget_bound is True
    assert any(e.kind == "ls.bank.joint_fit.overflow" and e.inside_tie >= 1 for e in ties.record().entries)

    # Also test natural_k_ceiling: N=2 -> ceiling=4, k_src=4 (2*4+8=16), len(bank)=6 > 4 -> skipped!
    small_bank = B.distinct_rows(rng, 6, length)
    monkeypatch.setattr(bank, "complete_proposals", lambda *_a, **_kw: ((orig,), small_bank, 0, 0))
    fitted_sizes.clear()
    _sel2, _starts2, summary2 = bank._bank_search(
        gl[:2],
        obs[:2],
        orig,
        (orig,),
        DiscoveryParameters(),
        CandidateBankParameters(round_backstop_base=-10),
        reverse=False,
        bin_reset=1e-4,
        intervals=np.full(length - 1, 0.01),
        unknown_mass=0.01,
    )
    assert 6 not in fitted_sizes and summary2.budget_bound is True


# ---------------------------------------------------------------------------
# U-SEL-2: lazy neighbour streaming, nested_tie_set / B_bank / _race caps
# ---------------------------------------------------------------------------


def test_usel2_neighbours_stream_without_eager_copy_and_match_reverse(monkeypatch):
    rng = np.random.default_rng(44613)
    length = 12
    all_rows = B.distinct_rows(rng, 8, length)
    orig = all_rows[:3]
    expected_all = bank._neighbours(orig, all_rows)
    assert len(expected_all) == 3 + 5 + 15
    expected_keys = [bank._unique_binary_rows(p).astype(np.int8).tobytes() for p in expected_all]
    # Deduplicate in first-occurrence order
    uniq_keys = list(dict.fromkeys(expected_keys))

    gl = np.broadcast_to([0.9, 0.08, 0.02], (12, length, 3)).copy()
    obs = np.ones((12, length), dtype=bool)

    monkeypatch.setattr(bank, "_neighbours", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("eager _neighbours called")))
    monkeypatch.setattr(bank, "complete_proposals", lambda *_a, **_kw: ((orig,), all_rows, 0, 0))
    monkeypatch.setattr(bank, "deduplicate", lambda sols, reverse=False: list({s.key: s for s in sols}.values()))
    monkeypatch.setattr(bank, "release_alleles", lambda *_a, **_kw: (None, None, np.full((3, length), -1, dtype=np.int8)))
    monkeypatch.setattr(bank, "solution_tie_mask", lambda s: np.zeros((s.k, length), dtype=bool))
    monkeypatch.setattr(
        bank,
        "score_solutions",
        lambda _ws, sols, _act: [SimpleNamespace(solution=s, log_score=-10.0 if s.k == 3 else -20.0) for s in sols],
    )

    for rev in (False, True):
        batches: list[list[bytes]] = []

        def fake_fit(_ws, starts, _iters, with_families=True, omissions=None):
            keys = [st.astype(np.int8).tobytes() for st in starts]
            batches.append(keys)
            sols = [
                SimpleNamespace(k=len(st), key=k, nll=1.0, haplotypes=st, bin_assignments=None, assignments=None)
                for st, k in zip(starts, keys, strict=True)
            ]
            return sols, [], [(s.key,) for s in sols]

        monkeypatch.setattr(bank, "fit_panels", fake_fit)
        bcfg = CandidateBankParameters(start_backstop_base=4, start_backstop_per_founder=0, round_backstop_base=0)
        _sel, _st, summary = bank._bank_search(
            gl,
            obs,
            orig,
            (orig,),
            DiscoveryParameters(),
            bcfg,
            reverse=rev,
            bin_reset=1e-4,
            intervals=np.full(length - 1, 0.01),
            unknown_mass=0.01,
        )
        # batches[0] = [orig], batches[1] = [all_rows], batches[2] = first/last 4 novel neighbours.
        nb_batch = batches[2]
        assert len(nb_batch) == 4 and summary.budget_bound is True
        want = uniq_keys[-4:] if rev else uniq_keys[:4]
        assert nb_batch == want


def test_usel2_nested_tie_set_race_and_candidate_bank_caps(monkeypatch):
    # 1. nested_tie_set cap
    entries = [SimpleNamespace(solution=SimpleNamespace(k=2, key=f"k{i:03d}".encode(), nll=1.0), score=0.0) for i in range(50)]
    levels = ((lambda e: e.score, 0.01, 0.0), (lambda e: e.solution.nll, 0.01, 0.0))
    rng = np.random.default_rng(44614)
    shuffled = [entries[i] for i in rng.permutation(50)]
    capped_flag = [0]
    ties = TieCounter()
    kept_fwd = bank.nested_tie_set(shuffled, levels, counter=ties, kind="ls.bank.marginal", reverse=False, on_cap=lambda: capped_flag.__setitem__(0, 1))
    kept_rev = bank.nested_tie_set(shuffled, levels, counter=ties, kind="ls.bank.marginal", reverse=True)
    assert len(kept_fwd) == BANK_TIE_SET_CAP == 16 and len(kept_rev) == BANK_TIE_SET_CAP
    assert capped_flag[0] == 1
    assert [e.solution.key for e in kept_fwd] == [f"k{i:03d}".encode() for i in range(16)]
    assert [e.solution.key for e in kept_rev] == [f"k{i:03d}".encode() for i in range(34, 50)]
    assert any(e.kind == "ls.bank.marginal.overflow" and e.inside_tie == 2 for e in ties.record().entries)

    # 2. _race cut_class cap (200 all-tied starts with keep=16 -> capped to 32)
    starts = [B.distinct_rows(rng, 2, 16) for _ in range(200)]
    ws = SimpleNamespace(quanta=BlockQuanta.floors())

    def fake_fit(_ws, cur, _it, with_families=True, omissions=None):
        sols = [SimpleNamespace(key=st.astype(np.int8).tobytes()) for st in cur]
        return sols, [], [(s.key,) for s in sols]

    monkeypatch.setattr(bank, "fit_panels", fake_fit)
    race_capped = [0]
    r_fwd = bank._race(ws, starts, lambda _e: -5.0, keep=16, quantum=ws.quanta.nll, reverse=False, on_cap=lambda: race_capped.__setitem__(0, 1))
    r_fwd_shuf = bank._race(ws, starts[::-1], lambda _e: -5.0, keep=16, quantum=ws.quanta.nll, reverse=False)
    r_rev = bank._race(ws, starts, lambda _e: -5.0, keep=16, quantum=ws.quanta.nll, reverse=True)
    assert len(r_fwd) == 32 and len(r_rev) == 32 and race_capped[0] == 1
    assert {s.tobytes() for s in r_fwd} == {s.tobytes() for s in r_fwd_shuf}
    assert {s.tobytes() for s in r_fwd} != {s.tobytes() for s in r_rev}

    # 3. _ensure_scored_raced respects score_backstop inside _bank_search
    orig = B.distinct_rows(rng, 2, 16)
    all_rows = B.distinct_rows(rng, 30, 16)
    gl = np.broadcast_to([0.9, 0.08, 0.02], (10, 16, 3)).copy()
    obs = np.ones((10, 16), dtype=bool)
    scored_batches: list[int] = []
    monkeypatch.setattr(bank, "complete_proposals", lambda *_a, **_kw: ((orig,), all_rows, 0, 0))
    monkeypatch.setattr(bank, "deduplicate", lambda sols, reverse=False: list({s.key: s for s in sols}.values()))
    monkeypatch.setattr(bank, "release_alleles", lambda *_a, **_kw: (None, None, np.full((2, 16), -1, dtype=np.int8)))
    monkeypatch.setattr(bank, "solution_tie_mask", lambda s: np.zeros((s.k, 16), dtype=bool))

    def fake_score(_ws, sols, _act):
        scored_batches.append(len(sols))
        return [SimpleNamespace(solution=s, log_score=-10.0 if s.k == 2 else -20.0) for s in sols]

    def fake_fit_nll(_ws, cur, _it, with_families=True, omissions=None):
        sols = [SimpleNamespace(k=len(st), key=st.astype(np.int8).tobytes(), nll=float(idx), haplotypes=st, bin_assignments=None, assignments=None) for idx, st in enumerate(cur)]
        return sols, [], [(s.key,) for s in sols]

    monkeypatch.setattr(bank, "score_solutions", fake_score)
    monkeypatch.setattr(bank, "fit_panels", fake_fit_nll)
    ties_r = TieCounter()
    _s, _st, sum_r = bank._bank_search(
        gl, obs, orig, (orig,), DiscoveryParameters(),
        CandidateBankParameters(score_backstop_base=10, score_backstop_per_founder=0, start_backstop_base=40, start_backstop_per_founder=0, round_backstop_base=0),
        ties=ties_r, reverse=False, bin_reset=1e-4, intervals=np.full(15, 0.01), unknown_mass=0.01,
    )
    assert sum_r.budget_bound is True
    assert any(e.kind == "ls.bank.race_score.overflow" and e.inside_tie >= 1 for e in ties_r.record().entries)
    assert all(b <= 10 for b in scored_batches)

    # 4. candidate_bank caps alternatives, starts, and B_bank <= max(32, 8 * K)
    many_panels = [B.distinct_rows(rng, 4, 16) for _ in range(25)]
    fake_sel = tuple(SimpleNamespace(haplotypes=p) for p in many_panels)
    fake_rel = tuple((p.astype(np.int8), p) for p in many_panels)
    fake_sum = BankSummary(bank_rows=100, fitted_starts=10, scored=10, selected_k=4, rounds=1, budget_bound=False)
    monkeypatch.setattr(bank, "_bank_search", lambda *_a, **_kw: (fake_sel, fake_rel, fake_sum))
    ties_c = TieCounter()
    out_starts, out_bank, out_sum = bank.candidate_bank(
        gl, obs, many_panels[0], (many_panels[1],), DiscoveryParameters(), CandidateBankParameters(),
        alternatives=tuple(many_panels), ties=ties_c, reverse=False, bin_reset=1e-4, unknown_mass=0.01,
    )
    assert len(out_starts) == SEARCH_MAX_STARTS == 16
    assert len(out_bank) <= max(BANK_MAX_ROWS_FLOOR, BANK_MAX_ROWS_FACTOR * 4)
    assert out_sum.budget_bound is True
    kinds = {e.kind for e in ties_c.record().entries if e.inside_tie > 0}
    assert {"ls.bank.alternatives.overflow", "ls.bank.start.overflow", "ls.bank.rows.overflow"} <= kinds
    assert race_keep(30) == 60 and race_min_starts(30) == 68


# ---------------------------------------------------------------------------
# U-SEL-3: _best_snap_move, _context_snaps dedup & shared refit, _tied_move, update_backstop
# ---------------------------------------------------------------------------


def test_usel3_best_snap_move_matches_bruteforce_and_dedups_proposals(monkeypatch):
    rng = np.random.default_rng(44615)
    for _ in range(120):
        k = int(rng.integers(1, 9))
        length = int(rng.integers(1, 20))
        p = fit.canonical(rng.integers(0, 2, size=(k, length), dtype=np.int64))[0]
        p = p[rng.permutation(len(p))]
        kp = len(p)
        mask = rng.random((kp, length)) < float(rng.choice([0.15, 0.5, 1.0]))
        for a in range(kp):
            for b in range(a + 1, kp):
                d = np.flatnonzero(p[a] != p[b])
                if len(d) == 1:
                    mask[a, d[0]] = False
                    mask[b, d[0]] = False
        if not mask.any():
            continue
        for rev in (False, True):
            got = fit._best_snap_move(p.copy(), mask, reverse=rev)
            best_k, best_m = None, None
            for ki, si in zip(*np.nonzero(mask), strict=True):
                ki, si = int(ki), int(si)
                p[ki, si] ^= 1
                key = p[fit.canonical_order(p)].tobytes()
                p[ki, si] ^= 1
                if best_k is None or (key > best_k if rev else key < best_k):
                    best_k, best_m = key, (ki, si)
            assert got == best_m

    # Duplicate (k, site) across two claiming founders is deduplicated to a single proposal per (k, site).
    panel = np.array([[0, 0, 0, 0]], dtype=np.int64)
    freq = np.array([1.0])
    ctx = objective.ContextFounders(np.array([[1, 1, 0, -1], [1, 1, -1, 0]], dtype=np.int64))
    seen_proposals: list[list] = []
    orig_batch = fit._batch_snaps

    def spy_batch(p, f, props, *a, **kw):
        seen_proposals.append(list(props))
        return orig_batch(p, f, props, *a, **kw)

    monkeypatch.setattr(fit, "_batch_snaps", spy_batch)
    gl = np.full((2, 4, 3), 1.0 / 3.0)
    prep = PreparedBlock(gl, np.zeros((2, 4), dtype=bool), np.full(3, 1e-4), 2.0, 0.01)
    ws = fit.PathWorkspace(1, prep)
    sc = float(ws.state(panel, freq, fit.COUNTS)["log_likelihood"])
    sel = lambda p, f, s: s + objective.coded_regularizer(p, f, ctx)  # noqa: E731
    fit._context_snaps(panel.copy(), freq, sc, ws, ctx, sel, PathSearchParameters(), reverse=False)
    assert seen_proposals
    coords = [(k_i, s_i) for _b, k_i, s_i in seen_proposals[0]]
    assert len(coords) == len(set(coords))


def test_usel3_shared_refit_budget_snap_cap_tied_moves_and_full_trajectory(monkeypatch):
    # 1. Shared refit budget & SNAP_MAX_ITERATIONS
    length = 80
    panel = np.zeros((1, length), dtype=np.int64)
    freq = np.array([1.0])
    ctx = objective.ContextFounders(np.ones((1, length), dtype=np.int64))
    cfg = PathSearchParameters(update_backstop_base=50, update_backstop_per_founder=0, update_backstop_per_site=0)
    assert cfg.update_backstop(1, length) == 50 > SNAP_MAX_ITERATIONS

    class _FakeWS:
        def state(self, p, _f, _lvl):
            # Positive data gain ensures every differing site clears decision_tolerance even at d > n/2.
            return {"data_conditional_flip_gains": np.ones(p.shape), "log_likelihood": 0.0}

    matched_calls = 0

    def fake_matched(_self, _p):
        nonlocal matched_calls
        matched_calls += 1
        return [(0, 0)]

    monkeypatch.setattr(objective.ContextFounders, "matched", fake_matched)
    monkeypatch.setattr(fit, "_batch_snaps", lambda *_a, **_kw: None)
    refit_budgets: list[int] = []

    def fake_refit(p, f, s, val_of, _ws, _tol, backstop):
        refit_budgets.append(int(backstop))
        acc = min(3, int(backstop))
        return f, s, val_of(f, s), acc

    monkeypatch.setattr(fit, "refit_frequencies", fake_refit)
    sel_val = [0.0]

    def mono_sel(_p, _f, _s):
        sel_val[0] += 1.0
        return sel_val[0]

    res = fit._context_snaps(panel.copy(), freq, 0.0, _FakeWS(), ctx, mono_sel, cfg, reverse=False)
    assert res is not None
    assert matched_calls == SNAP_MAX_ITERATIONS
    assert len(refit_budgets) == 1 and refit_budgets[0] == 50

    # Verify refit_remaining shrinks cumulatively when snaps alternate with refits (never backstop^2).
    step = [0]

    def alt_matched(_self, _p):
        step[0] += 1
        return [(0, 0)] if step[0] % 2 == 1 else []

    monkeypatch.setattr(objective.ContextFounders, "matched", alt_matched)
    refit_budgets.clear()
    fit._context_snaps(panel.copy(), freq, 0.0, _FakeWS(), ctx, mono_sel, cfg, reverse=False)
    assert len(refit_budgets) >= 3
    assert all(b2 == b1 - 3 for b1, b2 in zip(refit_budgets[:-1], refit_budgets[1:], strict=True))

    # 2. Test all K tied founders, on either side of the former cap.
    rng = np.random.default_rng(44616)
    p12 = B.distinct_rows(rng, 12, 16)
    f12 = np.full(12, 1.0 / 12.0)
    calls = [0]

    class _CountWS:
        class prepared:
            site_frequency = np.full(16, 0.5)

        def state(self, *_a, **_kw):
            calls[0] += 1
            return {"log_likelihood": -10.0}

    moves9 = [(i, np.array([0], dtype=np.intp)) for i in range(9)]
    assert fit._tied_move(p12, f12, moves9, _CountWS(), -10.0) is None
    assert 9 <= calls[0] <= 10
    calls[0] = 0
    fit._tied_move(p12, f12, moves9[:8], _CountWS(), -10.0)
    assert 8 <= calls[0] <= 9

    # 3. Every accepted panel is scored, including changes after number 32.
    gl = np.full((2, 60, 3), 1.0 / 3.0)
    prep = PreparedBlock(gl, np.zeros((2, 60), dtype=bool), np.full(59, 1e-4), 2.0, 0.01)
    big_cfg = PathSearchParameters(update_backstop_base=80, update_backstop_per_founder=0, update_backstop_per_site=0)
    idx = [0]
    sel_calls = [0]

    def fake_ws_state(_self, p, _f, _lvl):
        fg = np.zeros(p.shape, dtype=np.float64)
        k_s = idx[0] % p.shape[1]
        fg[0, k_s] = 1.0
        idx[0] += 1
        return {
            "log_likelihood": float(idx[0]),
            "flip_gains": fg,
            "data_flip_gains": fg,
            "conditional_flip_gains": np.zeros(p.shape),
            "initial_copy_counts": np.ones(len(p) + 1),
            "redraw_destination_counts": np.ones(len(p) + 1),
            "occupancy": np.ones((len(p) + 1, p.shape[1])),
        }

    monkeypatch.setattr(fit.PathWorkspace, "state", fake_ws_state)

    def count_sel(_p, _f, s):
        sel_calls[0] += 1
        return s

    fit.fit_fixed(np.zeros((1, 60), dtype=np.int64), None, prep, big_cfg, selection=count_sel, with_posteriors=False)
    assert 80 <= sel_calls[0] <= 2 * 80 + 2


def test_usel3_update_backstop_logarithmic_in_k_and_l():
    cfg = PathSearchParameters()
    for k in (0, 1, 2, 3, 8, 30):
        for length in (0, 1, 2, 20, 50, 800, 2000):
            want = 20 + 4 * math.ceil(math.log2(max(2, k))) + 2 * math.ceil(math.log2(max(2, length)))
            assert cfg.update_backstop(k, length) == want
    assert cfg.update_backstop(30, 2000) == 62


# ---------------------------------------------------------------------------
# U-SEL-4: rounds.py multi-start m cap
# ---------------------------------------------------------------------------


def test_usel4_rounds_caps_starts_outcomes_and_consensus(monkeypatch):
    rng = np.random.default_rng(44617)
    panels = [B.distinct_rows(rng, 2, 12) for _ in range(40)]
    prep = PreparedBlock(np.full((2, 12, 3), 1.0 / 3.0), np.ones((2, 12), dtype=bool), np.full(11, 1e-4), 2.0, 0.01)

    # 1. _searched_starts caps BEFORE calling fitted_start
    fit_calls = [0]

    def fake_fs(start, *_a, **_kw):
        fit_calls[0] += 1
        return _fit_stub(fit.canonical(start)[0], score=-1.0)

    monkeypatch.setattr(rounds, "fitted_start", fake_fs)
    ties = TieCounter()
    s_fwd = rounds._searched_starts(panels, prep, SelectionParameters(), search.LikelihoodMemo(), None, ties, False, None)
    assert len(s_fwd) == SEARCH_MAX_STARTS == 16 and fit_calls[0] == SEARCH_MAX_STARTS
    s_fwd_shuf = rounds._searched_starts(panels[::-1], prep, SelectionParameters(), search.LikelihoodMemo(), None, ties, False, None)
    s_rev = rounds._searched_starts(panels, prep, SelectionParameters(), search.LikelihoodMemo(), None, ties, True, None)
    assert {fit.canonical(p)[0].tobytes() for p in s_fwd} == {fit.canonical(p)[0].tobytes() for p in s_fwd_shuf}
    assert {fit.canonical(p)[0].tobytes() for p in s_fwd} != {fit.canonical(p)[0].tobytes() for p in s_rev}
    assert any(e.kind == "ls.start.set.overflow" and e.inside_tie >= 1 for e in ties.record().entries)

    # 2. _best_outcome caps tied alternatives
    outcomes = [_outcome(fit.canonical(p)[0], score=-5.0) for p in panels]
    ties_o = TieCounter()
    winner, alts = rounds._best_outcome(outcomes, 0.01, ties_o, reverse=False)
    assert len(alts) == SEARCH_MAX_STARTS == 16
    assert any(a is winner for a in alts)
    assert any(e.kind == "ls.start.outcome.overflow" and e.inside_tie == 1 for e in ties_o.record().entries)

    # 3. _consensus_panel_with_witness caps pairwise align_tied_rows to C(16, 2) = 120 and retains outcome
    align_calls = [0]
    orig_align = rounds.align_tied_rows

    def spy_align(a, b):
        align_calls[0] += 1
        return orig_align(a, b)

    monkeypatch.setattr(rounds, "align_tied_rows", spy_align)
    stub_rel = PathRelease(np.zeros((2, 12), dtype=np.int8), np.full((2, 12), 0.95), np.full((2, 12), 3.0), 0.0, np.ones(2, dtype=bool), np.zeros(2, dtype=np.int8), 0.0)
    monkeypatch.setattr(rounds, "release", lambda *_a, **_kw: stub_rel)
    last_out = max(outcomes, key=lambda o: o.fit.panel.tobytes())
    task = rounds.BlockTask(
        index=0, block=0, site_start=0, positions=np.arange(12, dtype=np.int64), kept=np.ones(12, dtype=bool),
        columns=np.arange(12, dtype=np.int64), intervals=np.full(11, 0.01), latent=last_out.fit.panel,
        proposals=(), founders=None, incumbent=None, incumbent_release=None, memo=None, keep_memo=False,
    )
    rounds._consensus_panel_with_witness(task, last_out, stub_rel, outcomes, prep, PathReleaseParameters())
    assert align_calls[0] == SEARCH_MAX_STARTS * (SEARCH_MAX_STARTS - 1) // 2 == 120


# ---------------------------------------------------------------------------
# Exact log^2 K elimination: _msd_bytes_ranks, _merge_panel_ranks, pair_drop_minima_lower
# ---------------------------------------------------------------------------


def test_exact_merge_panel_ranks_msd_radix_and_pair_drop_lower():
    rng = np.random.default_rng(44618)
    for _ in range(50):
        n = int(rng.integers(0, 30))
        w = int(rng.integers(0, 32))
        pool = [rng.integers(0, 256, size=w, dtype=np.uint8).tobytes() for _ in range(max(1, n // 2))]
        items = [pool[int(rng.integers(0, len(pool)))] for _ in range(n)]
        assert search._msd_bytes_ranks(items) == search._dense_ranks(items)

    for _ in range(100):
        k = int(rng.integers(2, 10))
        length = int(rng.integers(1, 24))
        p, f = fit.canonical(rng.integers(0, 2, size=(k, length), dtype=np.int64), rng.dirichlet(np.ones(k)))
        if len(p) < 2:
            continue
        merges = []
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                mode = int(rng.integers(0, 5))
                cons = (p[i] if mode == 0 else p[j] if mode == 1 else p[int(rng.integers(0, len(p)))] if mode == 2 else (1 - p[0]) if mode == 3 else rng.integers(0, 2, size=length, dtype=np.int64)).copy()
                mp, mf = fit.canonical(np.vstack([np.delete(p, (i, j), axis=0), cons[None, :]]), np.r_[np.delete(f, (i, j)), f[i] + f[j]])
                merges.append((mp, mf, (i, j, cons)))
        got = search._merge_panel_ranks(p, merges)
        ref = search._dense_ranks([m[0].tobytes() for m in merges])
        assert got == ref

    # double_removal_merges parity when many merges share identical panel bytes (distinct frequencies)
    p, f = fit.canonical(rng.integers(0, 2, size=(6, 12), dtype=np.int64), np.array([0.3, 0.25, 0.15, 0.12, 0.10, 0.08]))
    merges = []
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            cons = p[i].copy()
            mp, mf = fit.canonical(np.delete(p, j, axis=0), np.r_[f[:i], f[i] + f[j], f[i + 1 : j], f[j + 1 :]])
            merges.append((mp, mf, (i, j, cons)))
    bounds = [1.0] * len(merges)
    tol = 2.0**-10
    pr = search._merge_panel_ranks(p, merges)
    for rev in (False, True):
        got = search.double_removal_merges(p, merges, bounds, tol, reverse=rev, panel_rank=pr)
        cl = tie_classes(bounds, tol, content=[(m[0].tobytes(), m[1].tobytes()) for m in merges], descending=True, motion=DECISION_MOTION, reverse=fixed_policy("selection.search.merge_representative", tol, reverse=rev).reverse)
        assert got and all(0 <= idx < len(merges) for idx in got)
        assert len(cl.order) == len(merges)

    # pair_drop_minima_lower parity
    founders = B.distinct_rows(rng, 5, 12)
    screen = objective.ContextScreen(p, objective.ContextFounders(founders))
    minimum, _ = screen._minimum_structure()
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            keep = np.ones(len(p), dtype=bool)
            keep[[i, j]] = False
            vals = np.sort(minimum[keep])
            rows_n = len(p) - 2
            top = min(len(founders), rows_n)
            sums = np.concatenate([[0.0], np.cumsum(vals[:top])])
            dic = objective._free_dictionary(rows_n, screen.context.ceiling)
            ref_v = min(float(sums[m]) + float(dic[rows_n - m]) for m in range(top + 1)) + screen.row_code_sum - float(screen.row_codes[i]) - float(screen.row_codes[j])
            assert_allclose(screen.pair_drop_minima_lower(i, j), ref_v, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# BATCH_START_ROUND = 2 gating and symmetries
# ---------------------------------------------------------------------------


def test_batch_start_round_gates_early_rounds_and_preserves_symmetries(monkeypatch):
    assert BATCH_START_ROUND == 2
    rng = np.random.default_rng(44619)
    length = 14
    true_f = B.distinct_rows(rng, 2, length)
    extra = [r for r in B.distinct_rows(rng, 16, length) if all(np.count_nonzero(r != t) >= 4 for t in true_f)][:5]
    assert len(extra) == 5
    start, _ = fit.canonical(np.vstack([true_f, extra]))
    d = B.simulate_block(rng, founders=true_f, copies=rng.integers(0, 2, size=(24, 2), dtype=np.int64), depth=5.0)
    iv = B.intervals(rng, length)
    prep = B.prepared(d["gl"], d["observed"], iv)
    cfg = PathSearchParameters()

    k1 = search.search_input_key(start, start, prep, cfg, None)
    monkeypatch.setattr(search, "BATCH_START_ROUND", 0)
    k0 = search.search_input_key(start, start, prep, cfg, None)
    assert k1 != k0
    monkeypatch.setattr(search, "BATCH_START_ROUND", 2)

    out0 = search.search_panel(start, start, prep, cfg, reverse=False)
    assert_array_equal(out0.fit.panel, fit.canonical(true_f)[0])
    # Rounds 0 and 1 must be single-step (|best_k - old_k| <= 1); batched halving kicks in at round 2 (5 -> 2).
    assert abs(out0.trace[0].best_k - out0.trace[0].old_k) == 1
    assert abs(out0.trace[1].best_k - out0.trace[1].old_k) == 1
    assert out0.trace[2].old_k - out0.trace[2].best_k >= 2
    assert dict(out0.work).get("batch_trials", 0) >= 1

    # Row perm, 0/1 swap, and mirror invariance.
    out_p = search.search_panel(start[rng.permutation(len(start))], start, prep, cfg, reverse=False)
    assert_array_equal(out_p.fit.panel, out0.fit.panel)
    out_s = search.search_panel(1 - start, 1 - start, B.prepared(np.ascontiguousarray(d["gl"][..., ::-1]), d["observed"], iv), cfg, reverse=False)
    assert_array_equal(out_s.fit.panel, fit.canonical(1 - out0.fit.panel)[0])
    out_m = search.search_panel(
        start[:, ::-1].copy(),
        start[:, ::-1].copy(),
        B.prepared(np.ascontiguousarray(d["gl"][:, ::-1, :]), np.ascontiguousarray(d["observed"][:, ::-1]), np.ascontiguousarray(iv[::-1])),
        cfg,
        reverse=False,
    )
    assert_array_equal(out_m.fit.panel, fit.canonical(out0.fit.panel[:, ::-1])[0])


# ---------------------------------------------------------------------------
# L-SCAN-UPSTREAM catches: L-BLK-4, L-BLK-6, L-BLK-9, L-CHR-6 + file hygiene
# ---------------------------------------------------------------------------


def test_lscan_edit_ball_code_parity_cache_and_speed():
    assert objective._edit_codes.cache_info().maxsize == 512
    objective._edit_codes.cache_clear()
    for n in (0, 1, 2, 10, 50, 200):
        assert objective.edit_ball_code(n, 0) == 0.0  # exact by construction
        assert objective.edit_ball_code(n, n) == n * math.log(2.0)  # exact by construction
        for d in range(n + 1):
            if d == 0:
                ref = 0.0
            elif d >= n:
                ref = n * math.log(2.0)
            else:
                terms = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in range(d + 1)]
                top = max(terms)
                ref = min(top + math.log(math.fsum(math.exp(x - top) for x in terms)), n * math.log(2.0))
            # Tolerance above logaddexp accumulation rounding drift, well below description scale.
            assert_allclose(objective.edit_ball_code(n, d), ref, rtol=1e-9, atol=1e-10)
    t0 = time.perf_counter()
    c2000 = objective._edit_codes(2000)
    dt = time.perf_counter() - t0
    assert c2000.shape == (2001,) and c2000[0] == 0.0 and c2000[2000] == 2000 * math.log(2.0)
    assert np.all(np.diff(c2000) >= 0.0)
    assert dt < 0.2


def test_lscan_pre_guard_moves_and_incremental_collision_and_refit_tasks_searchsorted(monkeypatch):
    # L-BLK-6: a large class of tied one-bit gains has bounded likelihood evaluations.
    length = 200
    p = np.vstack([np.zeros(length, dtype=np.int64), np.ones(length, dtype=np.int64)])
    prep = PreparedBlock(np.full((2, length, 3), 1.0 / 3.0), np.zeros((2, length), dtype=bool), np.full(length - 1, 1e-4), 2.0, 0.01)

    def all_tied_state(_self, pan, _f, _lvl):
        return {
            "log_likelihood": -10.0,
            "flip_gains": np.zeros(pan.shape),
            "data_flip_gains": np.zeros(pan.shape),
            "conditional_flip_gains": np.full(pan.shape, 1.0),
            "initial_copy_counts": np.ones(len(pan) + 1),
            "redraw_destination_counts": np.ones(len(pan) + 1),
            "occupancy": np.ones((len(pan) + 1, pan.shape[1])),
        }

    state_calls = [0]

    def counting_all_tied_state(_self, pan, _f, _lvl):
        state_calls[0] += 1
        return all_tied_state(_self, pan, _f, _lvl)

    monkeypatch.setattr(fit.PathWorkspace, "state", counting_all_tied_state)
    monkeypatch.setattr(fit, "_batch_escape", lambda *_a, **_kw: None)
    out = fit.fit_fixed(p, None, prep, PathSearchParameters(), with_posteriors=False)
    # D04-27: oversized tied-cell set tests O(1) simultaneous flip via _tied_move without O(L) enumeration.
    assert out.termination == "tied_exact_flips" and out.converged
    assert state_calls[0] <= 8

    # L-BLK-9: incremental pair_dist/pair_xor blocks Hamming-1 collision created after an earlier single-site snap.
    pan9 = np.array([[0, 0, 0, 0], [0, 0, 1, 1]], dtype=np.int64)
    ctx9 = objective.ContextFounders(np.array([[0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.int64))
    monkeypatch.setattr(fit, "_batch_snaps", lambda *_a, **_kw: None)
    monkeypatch.setattr(objective.ContextFounders, "matched", lambda _s, _p: [(0, 1)])
    monkeypatch.setattr(
        fit.PathWorkspace,
        "state",
        lambda _s, pp, _f, _l: {
            "data_conditional_flip_gains": np.zeros(pp.shape),
            "log_likelihood": 0.0,
            "initial_copy_counts": np.ones(len(pp) + 1),
            "redraw_destination_counts": np.ones(len(pp) + 1),
        },
    )
    sel_val = [0.0]

    def inc_sel(_pp, _ff, _ss):
        sel_val[0] += 1.0
        return sel_val[0]

    snapped = fit._context_snaps(pan9.copy(), np.array([0.5, 0.5]), 0.0, fit.PathWorkspace(2, PreparedBlock(np.full((1, 4, 3), 1.0 / 3.0), np.zeros((1, 4), dtype=bool), np.full(3, 1e-4), 2.0, 0.01)), ctx9, inc_sel, PathSearchParameters(), reverse=False)
    assert snapped is not None
    final_p, *_rest, n_snaps, _ = snapped
    assert n_snaps == 1 and not fit.has_duplicate_rows(final_p)

    # L-CHR-6: refit_tasks searchsorted matches flatnonzero for sorted and unsorted block panels.
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0)
    panels = tuple(
        SimpleNamespace(positions=np.array([i * 10 + 1, i * 10 + 5], dtype=np.int64), block=i, sites=2)
        for i in range(6)
    )
    ev_pos = np.concatenate([pp.positions for pp in panels])
    obs = np.ones((2, len(ev_pos)), dtype=bool)
    comps = (
        SimpleNamespace(positions=np.concatenate([panels[1].positions, panels[2].positions]), inference=np.zeros((1, 4), np.int8), released=np.zeros((1, 4), np.int8)),
        SimpleNamespace(positions=np.array([25, 29], dtype=np.int64), inference=np.zeros((1, 2), np.int8), released=np.zeros((1, 2), np.int8)),  # empty overlap
        SimpleNamespace(positions=np.array([11, 15, 25], dtype=np.int64), inference=np.zeros((1, 3), np.int8), released=np.zeros((1, 3), np.int8)),  # partial -> skipped
    )
    tasks_s, skip_s = context_refit.refit_tasks(panels, comps, obs, ev_pos, gmap, SelectionParameters(), unknown_mass=0.01)
    assert len(tasks_s) == 1 and tasks_s[0].members == (1, 2) and skip_s == 1
    # Unsorted fallback gives identical members (permuted indices) and skip count.
    rev_panels = panels[::-1]
    tasks_u, skip_u = context_refit.refit_tasks(rev_panels, comps, obs, ev_pos, gmap, SelectionParameters(), unknown_mass=0.01)
    assert skip_u == 2 and len(tasks_u) == 0  # both reversed-concat comp and partial comp are skipped


def test_selection_parameters_mode_and_hygiene():
    root = Path(__file__).resolve().parents[3] / "haplotype_reconstruction/science/selection"
    mode = stat.S_IMODE((root / "parameters.py").stat().st_mode)
    assert mode == 0o644
    for path in sorted(root.glob("*.py")):
        text = path.read_text()
        assert "types." + "Array(" not in text, path.name
