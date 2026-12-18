"""Focused regression tests for ADV_ASM_JOIN adversarial audit findings (P1 #1-#8, P2 #9-#21)."""

from __future__ import annotations

import concurrent.futures
import math
import threading
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.alleles import gap_refit as gap_refit_mod
from haplotype_reconstruction.science.assembly.count_rule import founder_gate as fg_mod
from haplotype_reconstruction.science.assembly.count_rule import geometry
from haplotype_reconstruction.science.assembly.count_rule.criterion import CountCost
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.count_rule.shadow_family import _exact_sum, shadow_family_decision
from haplotype_reconstruction.science.assembly.join import (
    alternatives,
    certify,
    count_step,
    emissions,
    objective,
)
from haplotype_reconstruction.science.assembly.join import moves as join_moves
from haplotype_reconstruction.science.assembly.join import search as join_search
from haplotype_reconstruction.science.assembly.join import splice as join_splice
from haplotype_reconstruction.stages.assembly.join_records import JOIN_CODE_ROOTS
from haplotype_reconstruction.store.identity import dependency_closure
from tests.methods.assembly.test_445_gap_refit_founder_gate import _block_panel, _centred_from_reads
from tests.methods.assembly.test_446_k3_join import _make_counter, _reference_settle_pure_seq
from tests.methods.assembly_aj._builders import free_growth_test
from tests.methods.assembly_aj.test_aj12_aj28_search import make_search

# Continuous tolerance well above float64 ULP/reduction drift (~1e-13) and well below scientific scale (AGENTS.md §2.6).
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)
MAP = ChromosomeGeneticMap("synthetic", default_rate_cm_per_mb=1.0)
FLOOR = 1e-12


@dataclass(frozen=True)
class _StubSeq:
    margin: float
    loso_margin: float


@dataclass(frozen=True)
class _StubDecision:
    accept_larger: bool
    margin: float
    sequence: _StubSeq


def _make_p1_interacting_layout(*, tie_s2_b0: bool = False):
    """Exact ADV_ASM_JOIN #1 repro: 8 pure paths over 3x3 blocks with interacting fallback backups."""
    haps = [3, 3]
    panel = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (0, 2), (1, 2)]
    lay = emissions.EmissionLayout(8, haps, [1, 1])
    lay.flat[:] = -500.0

    def _set_shared_b1(s, b1_row, b0_scores):
        lay.block(1)[s, emissions.pair_index(b1_row, b1_row), 0] = 10.0
        for b0_row, total in b0_scores:
            lay.block(0)[s, emissions.pair_index(b0_row, b0_row), 0] = total - 10.0

    # Single-path homozygous scores matching ADV_ASM_JOIN #1 (sum on [(0,1),(0,2),(1,0),(2,0)] == 157.489).
    _set_shared_b1(0, 0, [(0, 20.0), (2, 19.99)])
    _set_shared_b1(1, 1, [(0, 20.0), (2, 10.0)])
    _set_shared_b1(2, 0, [(1, 20.0), (0, 19.5 if tie_s2_b0 else 19.9), (2, 0.0)])
    _set_shared_b1(3, 1, [(1, 20.0), (0, 19.5)])
    _set_shared_b1(4, 0, [(2, 20.0), (0, 10.0)])
    _set_shared_b1(5, 1, [(2, 20.0), (0, 18.0)])
    _set_shared_b1(6, 2, [(0, 20.0), (1, 10.0)])
    _set_shared_b1(7, 2, [(1, 20.0), (0, 19.999)])
    pen = emissions.as_penalties(1000.0, lay.total_bins)
    return lay, pen, haps, panel


@pytest.mark.method_unit("aj21")
def test_p1_01_pure_mosaic_galloping_exact_census_and_tie_symmetry():
    """ADV_ASM_JOIN #1: pure-mosaic galloping matches 1-by-1 deletion, is invariant to census, and never splits ties."""
    lay, pen, haps, panel = _make_p1_interacting_layout(tie_s2_b0=False)
    sc = objective.panel_scores(lay, np.asarray(panel, dtype=np.int64), pen)
    cs_ref = _make_counter(lay, pen, haps)
    ref_p, ref_sc, ref_rem = _reference_settle_pure_seq(cs_ref, panel, sc)

    sink: list = []
    cs_off = _make_counter(lay, pen, haps)
    cs_on = _make_counter(lay, pen, haps, census=sink.append, label="p1_01")
    sp_off, ssc_off, rec_off, _ = cs_off.settle(panel, sc)
    sp_on, ssc_on, rec_on, _ = cs_on.settle(panel, sc, key="k")
    assert rec_off["removed_pure"] == rec_on["removed_pure"] == ref_rem
    assert tie_rules.panel_key(sp_off) == tie_rules.panel_key(sp_on) == tie_rules.panel_key(ref_p)
    assert_allclose(ssc_off, ref_sc, **FLOAT_TOL)
    assert_allclose(ssc_on, ref_sc, **FLOAT_TOL)
    assert len(sp_off) == 4
    assert_allclose(float(ssc_off.sum()), 157.489, rtol=1e-9, atol=1e-6)

    # Interacting tied class {f2, f3} behind f0: f0 drops alone so f2 is NOT falsely dropped; once f0 is gone,
    # f2's loss jumps to 20.0 and both reverse=False/True agree on the exact 1-by-1 4-row panel (LL=157.489).
    lay_t, pen_t, haps_t, panel_t = _make_p1_interacting_layout(tie_s2_b0=True)
    sc_t = objective.panel_scores(lay_t, np.asarray(panel_t, dtype=np.int64), pen_t)
    ref_tp, ref_tsc, _ = _reference_settle_pure_seq(_make_counter(lay_t, pen_t, haps_t), panel_t, sc_t)
    for rev in (False, True):
        sp_t, ssc_t, _, _ = _make_counter(lay_t, pen_t, haps_t, reverse=rev).settle(panel_t, sc_t)
        assert tie_rules.panel_key(sp_t) == tie_rules.panel_key(ref_tp)
        assert_allclose(ssc_t, ref_tsc, **FLOAT_TOL)
        assert len(sp_t) == 4

    # Non-interacting tied class {f2, f3} behind f0 (s2's backup is f4, not f0): step=2 stops before splitting
    # {f2, f3}, and the next round invokes choose_panel symmetrically across reverse=False/True.
    lay_nt, pen_nt, haps_nt, panel_nt = _make_p1_interacting_layout(tie_s2_b0=True)
    lay_nt.block(0)[2, emissions.pair_index(0, 0), 0] = -10.0
    lay_nt.block(0)[2, emissions.pair_index(2, 2), 0] = 9.5
    sc_nt = objective.panel_scores(lay_nt, np.asarray(panel_nt, dtype=np.int64), pen_nt)
    results = []
    for rev in (False, True):
        calls = [0]

        def _choose(_kind, panels, _scores, _src, _c=calls):
            _c[0] += 1
            keys = [tie_rules.panel_key(p) for p in panels]
            return int(min(range(len(keys)), key=keys.__getitem__))

        cs_nt = _make_counter(lay_nt, pen_nt, haps_nt, reverse=rev)
        cs_nt.choose_panel = _choose
        sp_nt, ssc_nt, _, _ = cs_nt.settle(panel_nt, sc_nt)
        assert calls[0] >= 1
        results.append((tie_rules.panel_key(sp_nt), float(ssc_nt.sum())))
    assert results[0][0] == results[1][0]
    assert_allclose(results[0][1], results[1][1], **FLOAT_TOL)

    # deaths() also matches census=False vs census=True on the interacting backup fixture.
    def _run_deaths(with_census: bool):
        dsink: list = []
        cs_d = _make_counter(lay, pen, haps, census=dsink.append if with_census else None, label="d1" if with_census else None)
        stub = SimpleNamespace(
            selected=tie_rules.sort_panel(panel),
            baseline_scores=sc.copy(),
            likelihood=float(sc.sum()),
            counter=cs_d,
            count_steps=1,
            count=dict(decisions=0, deaths=0, pure_mosaic_deaths=0, ambiguous=0, cycles=0, cycles_undecided=0, state_revisits=0),
            events=[],
            born=set(),
            births_frozen=False,
            count_states=set(),
            sizes=[len(panel)],
            cleanup_steps=set(),
        )
        stub.set_panel = lambda p, s, ll: (
            setattr(stub, "selected", tie_rules.sort_panel(p)),
            setattr(stub, "baseline_scores", s),
            setattr(stub, "likelihood", float(ll)),
        )
        stub.panel_forwards = lambda p, wanted=None: certify.PanelForwards(
            lay, np.asarray(p, dtype=np.int64), pen, lay.total_bins, wanted=wanted
        )
        pf0 = stub.panel_forwards(stub.selected)
        count_step.deaths(stub, pf0)
        return stub.count["pure_mosaic_deaths"], tie_rules.panel_key(stub.selected), stub.likelihood

    d_off = _run_deaths(False)
    d_on = _run_deaths(True)
    assert d_off[:2] == d_on[:2]
    assert_allclose(d_off[2], d_on[2], **FLOAT_TOL)

    # _safe_pure_drop_batch stops before splitting a still-pure multi-member tie class that exceeds step or breaks cover.
    p_small = [(0, 0), (1, 0), (1, 1), (0, 1), (2, 0), (2, 2)]
    class_of = {0: 0, 1: 1, 2: 1, 3: 2}
    assert count_step._safe_pure_drop_batch(p_small, [0, 1, 2, 3], step=2, class_of=class_of) == [0]
    assert count_step._safe_pure_drop_batch(p_small, [0, 1, 2, 3], step=4, class_of=class_of) == [0]

    # _verified_pure_drop rejects when dropping d0 makes a heterozygous partner x leapfrog d1.
    # d0=(0,0,0) and x=(1,1,0) form the unique het pair for s0 (loss 10 each; x also loses 5 on s1 -> 15 total);
    # d1=(0,1,1) loses 12 on s2. Dropping {d0, d1} is additive (10+12), yet after d0 drops, x's loss falls to 5 < 12.
    p_l = [(0, 0, 0), (0, 1, 1), (1, 1, 0), (1, 0, 1), (2, 0, 0), (2, 1, 1), (0, 0, 1), (1, 1, 1)]
    lay_l = emissions.EmissionLayout(8, [3, 2, 2], [1, 1, 1])
    lay_l.flat[:] = -500.0
    # s0: het (d0, x) = 30.0, fallback hom (2,0,0) = 20.0 (avoiding extra b0/b1 pairs).
    lay_l.block(0)[0, emissions.pair_index(0, 1), 0] = 10.0
    lay_l.block(1)[0, emissions.pair_index(0, 1), 0] = 10.0
    lay_l.block(2)[0, emissions.pair_index(0, 0), 0] = 10.0
    lay_l.block(0)[0, emissions.pair_index(2, 2), 0] = 5.0
    lay_l.block(1)[0, emissions.pair_index(0, 0), 0] = 5.0
    # s1: hom x=(1,1,0) = 30.0, fallback hom (1,1,1) = 25.0 -> loss 5.
    lay_l.block(0)[1, emissions.pair_index(1, 1), 0] = 10.0
    lay_l.block(1)[1, emissions.pair_index(1, 1), 0] = 10.0
    lay_l.block(2)[1, emissions.pair_index(0, 0), 0] = 10.0
    lay_l.block(2)[1, emissions.pair_index(1, 1), 0] = 5.0
    # s2: hom d1=(0,1,1) = 30.0, fallback hom (0,0,1) = 18.0 -> loss 12.
    lay_l.block(0)[2, emissions.pair_index(0, 0), 0] = 10.0
    lay_l.block(1)[2, emissions.pair_index(1, 1), 0] = 10.0
    lay_l.block(2)[2, emissions.pair_index(1, 1), 0] = 10.0
    lay_l.block(1)[2, emissions.pair_index(0, 0), 0] = -2.0
    # s3..s7: anchor p_l[3..7] with loss 50 so ord_l[:3] == [0, 1, 2].
    for idx in range(3, 8):
        a, b, c = p_l[idx]
        lay_l.block(0)[idx, emissions.pair_index(a, a), 0] = 20.0
        lay_l.block(1)[idx, emissions.pair_index(b, b), 0] = 20.0
        lay_l.block(2)[idx, emissions.pair_index(c, c), 0] = 20.0
    pen_l = emissions.as_penalties(1000.0, lay_l.total_bins)
    sc_l = objective.panel_scores(lay_l, np.asarray(p_l, dtype=np.int64), pen_l)
    pf_l = certify.PanelForwards(lay_l, np.asarray(p_l, dtype=np.int64), pen_l, lay_l.total_bins)
    rem_l = pf_l.removal_scores()
    tot_l = objective.column_sums(np.ascontiguousarray(rem_l))
    pure_l = np.flatnonzero(~geometry.novel_paths(p_l))
    cs_l = _make_counter(lay_l, pen_l, [3, 2, 2])
    ref_lp, _, _ = _reference_settle_pure_seq(cs_l, p_l, sc_l)
    ord_l, tc_l = cs_l._order_deaths(p_l, pure_l, tot_l, float(sc_l.sum()))
    assert ord_l[:3] == [0, 1, 2]
    drop_l, _, approx_l = cs_l._verified_pure_drop(p_l, pure_l, ord_l, tc_l, pf_l, sc_l, rem_l, tot_l, step=2)
    assert drop_l == [0] and not approx_l
    got_lp, _, _, _ = _make_counter(lay_l, pen_l, [3, 2, 2]).settle(p_l, sc_l)
    assert tie_rules.panel_key(got_lp) == tie_rules.panel_key(ref_lp)


@pytest.mark.method_unit("aj12", "aj21")
def test_p1_02_count_and_seed_caps_withhold_certified(monkeypatch):
    """ADV_ASM_JOIN #2: birth_cap_reached, improving skipped_settle_cap, and SEED_STEP_BACKSTOP clear certified."""
    def _run_case(mode: str):
        srch = make_search(runner=lambda q, o: [((0, 0), 0.0), ((1, 1), 0.0), ((0, 1), 0.0), ((1, 0), 0.0)])
        srch.sweep_backstop = 50
        monkeypatch.setattr(srch, "_tier1_sweep", lambda *a, **kw: (None, dict(stage="t1")))
        monkeypatch.setattr(srch, "certify", lambda *a, **kw: (None, dict(stage="t2"), None))
        if mode == "birth_cap":
            monkeypatch.setattr(
                join_search,
                "count_step",
                lambda s, *_a, **_kw: s.events.append(dict(stage="count_birth", birth_cap_reached=True)) or False,
            )
        elif mode == "sat_birth_cap":
            def _ext(q, _p):
                base = list(srch.original_pool)
                return base if q == srch.config.paths_per_endpoint else base + [(1, 0), (0, 1), (0, 0), (1, 1)]
            srch.candidates = [srch.original_pool[0]]
            monkeypatch.setattr(srch, "_extension_pool", _ext)
            def _cs(s, _f, pool=None, **_kw):
                if pool is not None:
                    s.events.append(dict(stage="count_birth", birth_cap_reached=True))
                else:
                    s.events.append(dict(stage="count_birth", traps_confirmed=0))
                return False
            monkeypatch.setattr(join_search, "count_step", _cs)
        elif mode in ("seed_cap_improving", "seed_cap_flat"):
            delta = 5.0 if mode == "seed_cap_improving" else 0.0
            monkeypatch.setattr(
                join_search,
                "count_step",
                lambda s, *_a, **_kw: s.events.append(dict(stage="count_birth", traps_confirmed=1)) or False,
            )
            monkeypatch.setattr(
                join_search,
                "seed_step",
                lambda s: s.events.append(
                    dict(stage="count_seed", likelihood_change=delta, settle=dict(skipped_settle_cap=True))
                )
                or False,
            )
        elif mode == "seed_backstop":
            monkeypatch.setattr(
                join_search,
                "count_step",
                lambda s, *_a, **_kw: s.events.append(dict(stage="count_birth", traps_confirmed=1)) or False,
            )
            monkeypatch.setattr(join_search, "seed_step", lambda _s: True)
        return srch.run().summary

    for capped_mode in ("birth_cap", "sat_birth_cap", "seed_cap_improving", "seed_backstop"):
        summary = _run_case(capped_mode)
        assert summary.backstop_reached and not summary.certified, capped_mode
    flat_summary = _run_case("seed_cap_flat")
    assert flat_summary.certified and not flat_summary.backstop_reached


@pytest.mark.method_unit("aj12", "aj23")
def test_p1_03_seed_refit_certify_max_scores_is_o1(monkeypatch):
    """ADV_ASM_JOIN #3: _certify_moves uses O(1) max_scores when slots is not None (keeps refit_seeds O(N m K^3 log K))."""
    srch = make_search()
    seen: list[tuple[object, int]] = []
    orig_bi = join_search.best_improvement

    def spy_bi(*args, **kwargs):
        seen.append((kwargs.get("observe"), int(kwargs["max_scores"])))
        return orig_bi(*args, **kwargs)

    monkeypatch.setattr(join_search, "best_improvement", spy_bi)
    srch.certify(srch.selected, srch.candidates, 0, True, srch.capacity)
    srch.certify(srch.selected + [srch.selected[0]], srch.candidates, 0, True, srch.capacity, slots={0, len(srch.selected)})
    assert len(seen) == 2
    t2_log_k = math.ceil(math.log2(max(2, len(srch.selected))))
    assert seen[0][1] == join_search._CERTIFY_MAX_SCORES_BASE + join_search._CERTIFY_MAX_SCORES_LOG * t2_log_k
    assert seen[1][1] == join_search._CERTIFY_MAX_SCORES_BASE


@pytest.mark.method_unit("aj37")
def test_p1_04_bound_skips_order_mirror_invariance_and_separated_cache(monkeypatch):
    """ADV_ASM_JOIN #4: bound_skips scans all rows (no early exit), stays 4-way invariant, and keeps G_free/U_seq separate."""
    rng = np.random.default_rng(446404)
    k_base, length, n_samples = 4, 160, 16
    probs = np.where(rng.integers(0, 2, size=(k_base, length)) == 1, 0.95, 0.05)
    # Two distinct recombinants A and B; neither should hide the other in bound_skips or prescreen_panel.
    rec_a = np.concatenate([probs[0, :80], probs[1, 80:]])
    rec_b = np.concatenate([probs[2, :100], probs[3, 100:]])
    all_probs = np.vstack([probs, rec_a, rec_b])
    leaf = np.where(all_probs >= 0.5, 1, 0).astype(np.int16)
    dosage = np.array([leaf[s % k_base] + leaf[(s + 1) % k_base] for s in range(n_samples)], dtype=np.int64)
    ev = _centred_from_reads(rng, dosage, depth=5.0)
    panel = _block_panel(all_probs)
    thr = 120.0

    # Forward rows [0..5] vs reversed/permuted rows [5, 4, 3, 2, 1, 0].
    rows_fwd = np.arange(6, dtype=np.int64)[:, None]
    perm = np.array([5, 4, 3, 2, 1, 0], dtype=np.int64)
    rows_perm = rows_fwd[perm].copy()

    gate_fwd = fg_mod.FounderGate([panel], MAP, ev, leaves=[leaf])
    gate_perm = fg_mod.FounderGate([panel], MAP, ev, leaves=[leaf])
    vit_calls = [0]
    real_vit = fg_mod._pi_plus_viterbi_kernel
    monkeypatch.setattr(fg_mod, "_pi_plus_viterbi_kernel", lambda *a: (vit_calls.__setitem__(0, vit_calls[0] + 1) or real_vit(*a)))
    assert gate_fwd.bound_skips(rows_fwd, thr) is False
    assert gate_perm.bound_skips(rows_perm, thr) is False
    assert vit_calls[0] == 0

    g_f, rej_f = gate_fwd.cached_self_evidence(rows_fwd, thr)
    g_p, rej_p = gate_perm.cached_self_evidence(rows_perm, thr)
    assert g_f is None and g_p is None
    assert {4, 5}.issubset(rej_f.keys())
    mapped_p = {int(perm[i]): u for i, u in rej_p.items()}
    assert set(mapped_p.keys()) == set(rej_f.keys())
    for k_idx in rej_f:
        assert_allclose(mapped_p[k_idx], rej_f[k_idx], **FLOAT_TOL)

    # Chromosome mirror: reverse sites across leaf and evidence; same set of row identities pruned.
    panel_rev = _block_panel(all_probs[:, ::-1].copy())
    gate_rev = fg_mod.FounderGate([panel_rev], MAP, ev[:, ::-1, :].copy(), leaves=[leaf[:, ::-1].copy()])
    assert gate_rev.bound_skips(rows_perm, thr) is False
    _, rej_r = gate_rev.cached_self_evidence(rows_perm, thr)
    mapped_r = {int(perm[i]): u for i, u in rej_r.items()}
    assert set(mapped_r.keys()) == set(rej_f.keys())
    for k_idx in rej_f:
        assert_allclose(mapped_r[k_idx], rej_f[k_idx], **FLOAT_TOL)

    # Single-row admits() hits must NOT leak into cached_self_evidence or truncate a later bound_skips scan.
    gate_iso = fg_mod.FounderGate([panel], MAP, ev, leaves=[leaf])
    assert gate_iso.admits(rows_fwd, 4, "join_birth", thr) is False
    assert gate_iso.cached_self_evidence(rows_fwd, thr) == (None, {})
    assert gate_iso.bound_skips(rows_fwd, thr) is False
    _, rej_iso = gate_iso.cached_self_evidence(rows_fwd, thr)
    assert set(rej_iso.keys()) == set(rej_f.keys())

    # Exact _row_evidence G_free is NEVER mixed with U_seq upper bounds in cached_self_evidence.
    raw = rows_fwd.tobytes()
    gate_mix = fg_mod.FounderGate([panel], MAP, ev, leaves=[leaf])
    gate_mix._row_evidence[(rows_fwd.shape, raw, 0, None)] = (10.0, 0.0)
    gate_mix._panel_prescreen[(rows_fwd.shape, raw)] = (gate_mix._prescreen_margin(thr), {4: 20.0})
    g_m, rej_m = gate_mix.cached_self_evidence(rows_fwd, thr)
    assert g_m is None and set(rej_m.keys()) == {4}
    g_s, exact_s, upper_s = gate_mix.cached_self_evidence(rows_fwd, thr, separate=True)
    assert g_s is None and exact_s == {} and set(upper_s.keys()) == {4}
    assert_allclose(upper_s[4], 20.0, **FLOAT_TOL)

    # prescreen_panel returns the complete map explicitly without depending on prior cache state.
    gate_exp = fg_mod.FounderGate([panel], MAP, ev, leaves=[leaf])
    assert set(gate_exp.prescreen_panel(rows_fwd, thr).keys()) == set(rej_f.keys())


@pytest.mark.method_unit("aj37")
def test_p1_05_and_p2_21_rle_prebudget_stop_working_bytes_and_int64_lat(monkeypatch):
    """ADV_ASM_JOIN #5 & #21: RLE checks budget before allocating, stops on overflow, working_bytes is accurate, site_lat_start is int64."""
    # Alternating-state high-switch paths: 200 runs per sample -> 1200 B/sample.
    bs, length = 4, 200
    bp = np.tile(np.array([0, 1], dtype=np.uint16), (bs, length // 2))
    bp_rev = np.tile(np.array([1, 0], dtype=np.uint16), (bs, length // 2))
    tie_slot = np.arange(bs, dtype=np.int64)
    fill_calls = [0]
    real_fill = fg_mod._rle_fill_kernel
    monkeypatch.setattr(fg_mod, "_rle_fill_kernel", lambda *a: (fill_calls.__setitem__(0, fill_calls[0] + 1) or real_fill(*a)))
    # Tight budget aborts BEFORE calling _rle_fill_kernel / allocating f_starts.
    enc, est = fg_mod._rle_encode_batch(bp, bs, bp_rev, tie_slot, bs, max_bytes=200)
    assert enc is None and est > 200 and fill_calls[0] == 0
    # Budget fits forward (base=80 + 4800 = 4880) but not reverse (4880 + 4800 + 32 = 9712): aborts before tr_starts.
    fill_calls[0] = 0
    enc2, est2 = fg_mod._rle_encode_batch(bp, bs, bp_rev, tie_slot, bs, max_bytes=6000)
    assert enc2 is None and est2 > 6000 and fill_calls[0] == 1
    # Generous budget encodes and reuses tr_* when all tied samples differ in order.
    enc3, nb3 = fg_mod._rle_encode_batch(bp, bs, bp_rev, tie_slot, bs, max_bytes=20_000)
    assert enc3 is not None and nb3 <= 20_000

    # Single-strip mosaic_evidence_components stops encoding immediately when batch 0 overflows _PI_RLE_BUDGET_BYTES.
    monkeypatch.setattr(fg_mod, "_rle_fill_kernel", real_fill)
    rng = np.random.default_rng(446405)
    n_samples, k, n_sites = 12, 3, 60
    coded = rng.integers(0, 2, size=(k, n_sites), dtype=np.int16)
    coded[0, 5] = -2
    coded[1, 5] = -2
    ev = rng.uniform(0.1, 1.0, size=(n_samples, n_sites, 3)).astype(np.float32)
    cols = np.arange(n_sites, dtype=np.int64)
    kept = np.ones(n_sites, dtype=np.bool_)
    partial = np.any(coded < 0, axis=0)
    haz = np.full(n_sites, 1e-3, dtype=np.float64)
    haz[0] = 0.0
    tested = np.arange(k, dtype=np.int64)
    ref_g, ref_sw = fg_mod.mosaic_evidence_components(ev, cols, kept, partial, haz, coded, tested, coded, True, FLOOR, 1)

    encode_calls = [0]
    real_enc = fg_mod._rle_encode_batch
    monkeypatch.setattr(fg_mod, "_rle_encode_batch", lambda *a, **kw: (encode_calls.__setitem__(0, encode_calls[0] + 1) or real_enc(*a, **kw)))
    monkeypatch.setattr(fg_mod, "SAMPLE_BATCH", 2)
    monkeypatch.setattr(fg_mod, "_BATCH_BUF_BUDGET", 2 * n_sites * 4)
    monkeypatch.setattr(fg_mod, "_PI_RLE_BUDGET_BYTES", 1)
    holder: dict = {"entry": None}
    got_g, got_sw = fg_mod.mosaic_evidence_components(
        ev, cols, kept, partial, haz, coded, tested, coded, True, FLOOR, 1, pi_cache=holder
    )
    assert encode_calls[0] == 1 and holder["entry"] is None
    assert_allclose(got_g, ref_g, **FLOAT_TOL)
    assert_allclose(got_sw, ref_sw, **FLOAT_TOL)

    # Multi-strip overflow: batch 0 (~60 B) fits in 100 B, batch 1 (~120 B) overflows -> stops encoding at call 2 of 6.
    encode_calls[0] = 0
    monkeypatch.setattr(fg_mod, "_ACCUM_BUDGET_BYTES", 1)  # n_strips == k == 3
    monkeypatch.setattr(fg_mod, "_PI_RLE_BUDGET_BYTES", 100)
    holder2: dict = {"entry": None}
    got_g2, got_sw2 = fg_mod.mosaic_evidence_components(
        ev, cols, kept, partial, haz, coded, tested, coded, True, FLOOR, 1, pi_cache=holder2
    )
    assert encode_calls[0] == 2 and holder2["entry"] is None
    assert_allclose(got_g2, ref_g, **FLOAT_TOL)
    assert_allclose(got_sw2, ref_sw, **FLOAT_TOL)

    # P2 #21: site_lat_start is int64 (no int32 wrap at >= 2^31 latent slots).
    starts, counts, total, has_unk = fg_mod._canonicalize_latents_kernel(coded.copy(), coded.copy(), kept, True)
    assert starts.dtype == np.int64 and counts.dtype == np.int32 and total == 1 and has_unk is True

    # P1 #5: working_bytes includes site_viterbi scratch + adj_step_cost + int64 site_lat_start + 2 * RLE budget.
    monkeypatch.undo()
    wb_1m = fg_mod.working_bytes(1_000_000, 31, 76)
    assert (1500 << 20) < wb_1m < (2 << 30)
    assert fg_mod.working_bytes(100_000, 31, 76) > (700 << 20)


@pytest.mark.method_unit("aj33")
def test_p1_06_p2_19_p2_20_shadow_family_nan_overflow_and_zero_budget():
    """ADV_ASM_JOIN #6, #19, #20: NaN slot_bounds never prune/break symmetry; _exact_sum handles overflow; budget=0 safe."""
    cost = CountCost(2, 0.0, 0.0)
    larger = np.array([100.0])
    smaller = np.array([0.0])
    vals = {(0,): -5.0, (1,): 10.0}

    def _eval(paths, _m):
        return [_StubDecision(vals[tuple(p)] > 0.0, vals[tuple(p)], _StubSeq(vals[tuple(p)], vals[tuple(p)])) for p in paths]

    cfg = CountRuleParameters(shadow_combinations=16)
    d_fwd, det_fwd = shadow_family_decision(
        ((0, 1),), larger, smaller, cost, cfg, _eval, reverse=False,
        slot_bounds=[((0.0, -5.0), (5.0, math.nan))], base_margin=-1.0,
    )
    vals_rev = {(0,): 10.0, (1,): -5.0}

    def _eval_rev(paths, _m):
        return [_StubDecision(vals_rev[tuple(p)] > 0.0, vals_rev[tuple(p)], _StubSeq(vals_rev[tuple(p)], vals_rev[tuple(p)])) for p in paths]

    d_rev, det_rev = shadow_family_decision(
        ((0, 1),), larger, smaller, cost, cfg, _eval_rev, reverse=True,
        slot_bounds=[((5.0, math.nan), (0.0, -5.0))], base_margin=-1.0,
    )
    assert det_fwd["evaluated"] == det_rev["evaluated"] == 2
    assert det_fwd["complete"] and det_rev["complete"]
    assert det_fwd["unresolved"] and det_rev["unresolved"]
    assert d_fwd.accept_larger is False and d_rev.accept_larger is False

    # P2 #19: _exact_sum handles float64 overflow without raising OverflowError.
    assert math.isinf(_exact_sum([1e308, 1e308, 1e308]))
    _, det_ov = shadow_family_decision(
        ((0, 1),), larger, smaller, cost, cfg, _eval, reverse=False,
        slot_bounds=[((1e308, 1e308), (1e308, 1e308))], base_margin=1e308,
    )
    assert det_ov["complete"] and det_ov["evaluated"] == 2

    # P2 #20: budget <= 0 returns a valid non-None decision (matching the non-B&B path).
    cfg_zero = SimpleNamespace(shadow_combinations=0)
    d_zero, det_zero = shadow_family_decision(
        ((0, 1),), larger, smaller, cost, cfg_zero, _eval, reverse=False,
        slot_bounds=[((-5.0, -5.0), (10.0, 10.0))], base_margin=0.0,
    )
    assert d_zero is not None and d_zero.accept_larger is False and det_zero["count_unverified"] is True


@pytest.mark.method_unit("aj17", "aj19")
def test_p1_07_p2_09_p2_15_p2_16_moves_budget_flat_cap_and_add_pool(monkeypatch):
    """ADV_ASM_JOIN #7, #9, #15, #16: splice RAM pre-cap, wider splice_totals parity, flat max_scores cap, add_pool guards."""
    rng = np.random.default_rng(446407)
    lay = emissions.EmissionLayout(5, [3, 3, 3], [2, 2, 2])
    lay.flat[:] = rng.normal(-1.0, 1.5, size=lay.flat.shape)
    rows = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.int64)
    pen = emissions.as_penalties(1.0, lay.total_bins)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
    pf = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    mv = join_moves.Moves(rows, 5)
    mv.add_structural([3, 3, 3])
    mv.finish()

    # P1 #7: max_kept_bytes=0 must never call splice_scores_selected; small budget slices want[:room].
    call_lens: list[int] = []
    real_sel = join_moves.splice_scores_selected

    def spy_sel(layout, r, p, cuts, cols, **kw):
        call_lens.append(len(cuts))
        return real_sel(layout, r, p, cuts, cols, **kw)

    monkeypatch.setattr(join_moves, "splice_scores_selected", spy_sel)
    _, k0 = join_moves.structural_move_bounds(
        pf, mv, mv.new_paths, offs, lambda s: np.ones(len(s), dtype=bool), max_kept_bytes=0
    )
    assert call_lens == [] and k0 == {}
    _, k2 = join_moves.structural_move_bounds(
        pf, mv, mv.new_paths, offs, lambda s: np.ones(len(s), dtype=bool), max_kept_bytes=80
    )
    assert call_lens == [2] and len(k2) == 2

    # P2 #15: wider precomputed splice_totals with narrower splice_wanted & keep_splice=True stores matching finite vectors.
    monkeypatch.setattr(join_moves, "splice_scores_selected", real_sel)
    wide_tot = join_splice.splice_totals(lay, rows, pen)
    res_w, kept_w = join_moves.structural_move_bounds(
        pf, mv, mv.new_paths, offs, lambda s: np.ones(len(s), dtype=bool),
        splice_totals=wide_tot, splice_wanted=np.array([True, False, False]), keep_splice=True,
    )
    for pos, vec in kept_w.items():
        if mv.kind[mv.pool_moves + pos] == join_moves.SPLICE:
            assert np.all(np.isfinite(vec))
            assert_allclose(float(vec.sum()), float(res_w[pos]), **FLOAT_TOL)

    # P2 #9: hitting max_scores on a flat move records caps["flat"], not caps["scores"].
    bounds = np.array([-2.0, -1.0, 0.0, 0.0], dtype=np.float64)
    canon = np.column_stack([np.zeros((4, 4), dtype=np.int64), np.arange(4, dtype=np.int64)])
    caps: dict[str, bool] = {}
    join_moves.best_improvement(
        bounds, canon, lambda m: [(m, 0)], lambda p, m: (-1000.0, None), -1000.0,
        signature=tuple, admissible=lambda p: True, observe=lambda *a: None,
        max_scores=2, max_flat_scores=10, caps=caps,
    )
    assert caps.get("flat") is True and "scores" not in caps

    # P2 #16: add_pool respects self.capacity when include_births=True and rejects bool slots.
    mv_cap = join_moves.Moves(rows, capacity=3)
    mv_cap.add_pool(np.array([[0, 1, 2]], dtype=np.int64), include_births=True)
    mv_cap.finish()
    assert mv_cap.pool_births is False and "birth" not in mv_cap.counts()
    for bad_slots in (np.array([False, False, True]), [True, False], (0, True)):
        with pytest.raises(TypeError):
            join_moves.Moves(rows, capacity=5).add_pool(np.array([[0, 1, 2]], dtype=np.int64), slots=bad_slots)


@pytest.mark.method_unit("aj19")
def test_p1_08_p2_17_splice_zero_bin_wanted_and_mask_validation():
    """ADV_ASM_JOIN #8 & #17: zero-bin cuts respect wanted; _wanted_mask rejects bad bool shapes & copies readonly."""
    rng = np.random.default_rng(446408)
    lay = emissions.EmissionLayout(4, [3, 3, 3, 3], [0, 3, 2, 0])
    lay.flat[:] = rng.normal(-1.0, 1.0, size=lay.flat.shape)
    rows = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]], dtype=np.int64)
    pen = emissions.as_penalties(1.0, lay.total_bins)
    wanted = np.array([True, False, False], dtype=np.bool_)
    wanted.setflags(write=False)  # also tests P2 #17 readonly mask handling
    tot = join_splice.splice_totals(lay, rows, pen, wanted=wanted)
    col_12 = join_splice.pair_column(3, 1, 2)
    assert np.all(tot[:, col_12] == -np.inf)
    assert np.all(np.isfinite(tot[:, join_splice.pair_column(3, 0, 1)]))

    sel = join_splice.splice_scores_selected(
        lay, rows, pen, np.array([0, 2], dtype=np.int64), np.array([col_12, col_12], dtype=np.int64), wanted=wanted
    )
    assert np.all(sel == -np.inf)

    # _wanted_mask rejects wrong-shape bool arrays and returns a writable copy for readonly bool[K].
    with pytest.raises(ValueError, match="shape"):
        join_splice._wanted_mask(3, np.array([False, True]))
    norm = join_splice._wanted_mask(3, wanted)
    assert norm.flags.c_contiguous and norm.flags.writeable

    # fill_splice_sample respects wanted at t == 0.
    first, second = objective.pair_lists(np.ones(3, np.bool_))
    index = np.empty((3, 3), dtype=np.int64)
    for st in range(len(first)):
        index[first[st], second[st]] = st
        index[second[st], first[st]] = st
    qa = np.array([0, 0, 1], dtype=np.int64)
    qb = np.array([1, 2, 2], dtype=np.int64)
    stbl = np.full((3, 3, 4), -1, dtype=np.int64)
    stbl[0, 1, 0] = 0
    stbl[1, 2, 0] = 1
    out = np.zeros((1, 2), dtype=np.float64)
    join_splice.fill_splice_sample(
        0, *lay.arrays(), np.ascontiguousarray(lay.offsets[:-1], np.int64), rows, pen,
        lay.total_bins, -7.5, first, second, index, qa, qb, norm, stbl, 3, out,
    )
    assert_allclose(out[0, 0], -7.5, **FLOAT_TOL)
    assert out[0, 1] == -np.inf


@pytest.mark.method_unit("aj23", "aj27", "aj29")
def test_p2_10_11_12_13_wide_seed_cap_family_symmetry_and_plateau(monkeypatch):
    """ADV_ASM_JOIN #10, #11, #12, #13: wide class-0 LL order, rem==1 flip symmetry, cap dedup, symmetric plateau."""
    # P2 #10: wide single-linkage chain in class 0 picks top exact-LL endpoints (never discards seed 0 at max LL).
    n_seeds = 20
    q = float(ties.quantum("join_ll", 100.0))
    # Put highest LL at middle pkey index (seed 10) and step by 0.5 * q so all 20 chain into 1 wide class (span 9.5q > 4q).
    chain_lls = [100.0 - 0.5 * q * abs(i - 10) - 0.01 * q * (1 if i > 10 else 0) for i in range(n_seeds)]
    expected_top6 = set(sorted(range(n_seeds), key=lambda i: -chain_lls[i])[: count_step._SETTLE_ENDPOINT_CAP])
    selected = [(i, 0) for i in range(n_seeds)]
    for rev in (False, True):
        settled_ids: list[int] = []
        fake_refits = [(selected + [(100 + i, 1)], np.array([chain_lls[i], 0.0]), chain_lls[i], []) for i in range(n_seeds)]
        s = SimpleNamespace(
            selected=selected, likelihood=0.0, count_steps=1, count={"seed_refits": 0}, events=[],
            baseline_scores=np.zeros(2),
            tie_lock=threading.Lock(), seed_families={}, tie_settings=TieSettings(reverse=rev),
            forwards_cache={}, forwards_kept=3,
            counter=SimpleNamespace(
                settle=lambda p, sc, key=None: (settled_ids.append(int(key.split("seed")[1])) or (list(p), sc.copy(), dict(removed_pure=0, decided=None), True)),
                growth_test=free_growth_test,
            ),
            concurrent=lambda fn, items: [fn(i) for i in items],
            class_winner=lambda _k, cands, *_a, **_kw: cands[0],
            panel_link=lambda _p: 0.0,
        )
        monkeypatch.setattr(count_step, "refit_seeds", lambda *_a: fake_refits)
        count_step._run_seed_births(s)
        assert set(settled_ids) == expected_top6
    monkeypatch.undo()

    # P2 #11: bounded_family_panels with 15 symmetric K=2 + 4 symmetric K=3 panels at cap=16 is 0/1 flip invariant.
    bits = [((i >> 2) & 1, (i >> 1) & 1, i & 1) for i in range(8)]
    k2_pairs = sorted((bits[a], bits[b]) for a in range(8) for b in range(a + 1, 8))
    # Pick 7 conjugate pairs + 1 self-conjugate pair -> 15 0/1-symmetric K=2 panels.
    flip_p = lambda p: tuple(sorted(tuple(1 - x for x in r) for r in p))
    self_conj = [p for p in k2_pairs if flip_p(p) == p][:1]
    non_self = []
    seen_ns: set = set()
    for p in k2_pairs:
        fp = flip_p(p)
        if fp != p and p not in seen_ns:
            non_self.extend([p, fp])
            seen_ns.update([p, fp])
            if len(non_self) == 14:
                break
    k2_15 = sorted(self_conj + non_self)
    k3_base = (bits[0], bits[1], bits[2])
    k3_base2 = (bits[0], bits[1], bits[3])
    k3_4 = sorted({k3_base, flip_p(k3_base), k3_base2, flip_p(k3_base2)})
    fam_in = sorted(k2_15 + k3_4)
    kept_a, trunc_a = alternatives.bounded_family_panels(fam_in, cap=16)
    kept_b, trunc_b = alternatives.bounded_family_panels(sorted(flip_p(p) for p in fam_in), cap=16)
    assert trunc_a and trunc_b and len(kept_a) == 15
    assert {flip_p(p) for p in kept_a} == set(kept_b)

    # P2 #12: duplicate-only cap_family_record shrinks to <= cap; resolve_replays deduplicates 15-vs-16 selected_panel skew.
    dup_fam = dict(reason="r", source_decision="s", status="unresolved_search", panels=[((0, 0),)] * 25, values=[1.0] * 25)
    capped_dup = alternatives.cap_family_record(dup_fam, cap=16)
    assert len(capped_dup["panels"]) == 1 and capped_dup["status"] == "unresolved_search"

    big_panels = tuple(((i, 0),) for i in range(24))
    big_fam = dict(
        reason="assembly.join_tier2", source_decision="t2/1", status="unresolved_search",
        unresolved_search=True, panels=big_panels, selected_panel=big_panels[12],
        values=tuple(-1.0 for _ in big_panels),
    )
    big_budget = dict(
        reason="assembly.join_tier2", source_decision="t2/1", status="unresolved_replay_budget",
        unresolved_search=True, panels=big_panels,
    )
    base_out = make_search().run()
    replay = SimpleNamespace(
        complete=False,
        branches=[alternatives.ReplayBranch(replace(base_out, release_alternatives=(big_fam,)), (), 0)],
        unresolved_families=[big_budget],
        diagnostics=lambda: dict(attempted=1, completed=1, complete=False, unresolved_families=1),
    )
    resolved = alternatives.resolve_replays(replay, minimum_switches=lambda _p: 0)
    assert len(resolved.release_alternatives) == 1
    assert resolved.release_alternatives[0]["status"] == "unresolved_replay_budget"
    assert len(resolved.release_alternatives[0]["panels"]) == 15

    # P2 #13: overflowing _plateau_candidates merges symmetrically via bounded_family_panels.
    all_8bit = [(((i >> 7) & 1, (i >> 6) & 1, (i >> 5) & 1, (i >> 4) & 1, (i >> 3) & 1, (i >> 2) & 1, (i >> 1) & 1, i & 1),) for i in range(256)]
    rungs = [all_8bit[10:90], all_8bit[90:170], all_8bit[170:246]]
    kept_sets = []
    for flip_flag in (False, True):
        srch_p = make_search()
        for rung in rungs:
            items = [flip_p(p) for p in rung] if flip_flag else rung
            def _fake_bi(*_a, _items=items, observe=None, caps=None, **_kw):
                for p in _items:
                    observe(list(p), -2.0 * srch_p.likelihood, None)
                return None, len(_items), 0
            monkeypatch.setattr(join_search, "best_improvement", _fake_bi)
            srch_p.certify(srch_p.selected, srch_p.candidates, 0, False, srch_p.capacity)
        kept_sets.append(set(srch_p._plateau_candidates.keys()))
    assert len(kept_sets[0]) == 192
    assert {flip_p(p) for p in kept_sets[0]} == kept_sets[1]


@pytest.mark.method_unit("aj17")
def test_p2_14_panel_forwards_trim_and_concurrent_births_lock(monkeypatch):
    """ADV_ASM_JOIN #14: expansion re-insert trims forwards_cache and PanelForwards.births is serialized."""
    rng = np.random.default_rng(446414)
    lay = emissions.EmissionLayout(6, [4, 4], [2, 2])
    lay.flat[:] = rng.normal(-1.0, 1.0, size=lay.flat.shape)
    pen = emissions.as_penalties(1.0, lay.total_bins)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
    stub = SimpleNamespace(
        layout=lay, penalty=pen, total_bins=lay.total_bins, forwards_cache={}, births_by_set={},
        birth_sets=2, forwards_kept=3, _cache_lock=threading.Lock(), claim=lambda: 1,
        rows=lambda p: np.asarray(p, dtype=np.int64),
    )
    p0 = [(0, 0), (1, 1)]
    pf0 = join_search.PanelSearch.panel_forwards(stub, p0, wanted=np.array([True, False]))
    assert pf0._births_lock is stub._cache_lock
    # Evict p0 while keeping cache full at limit=3, then trigger with_exclusions re-insert.
    stub.forwards_cache.clear()
    for i in range(1, 4):
        join_search.PanelSearch.panel_forwards(stub, [(i, 0), (0, i)])
    assert len(stub.forwards_cache) == 3
    orig_we = certify.PanelForwards.with_exclusions

    def _evict_during_expand(self, wanted=None):
        with stub._cache_lock:
            stub.forwards_cache.pop(tuple(p0), None)
            stub.forwards_cache[(((9, 9),),)] = self
        return orig_we(self, wanted=wanted)

    join_search.PanelSearch.panel_forwards(stub, p0, wanted=np.array([True, False]))
    monkeypatch.setattr(certify.PanelForwards, "with_exclusions", _evict_during_expand)
    join_search.PanelSearch.panel_forwards(stub, p0, wanted=np.array([True, True]))
    assert len(stub.forwards_cache) <= 3
    monkeypatch.undo()

    # Concurrent birth_values + panel_forwards births_by_set eviction never raises RuntimeError.
    queries = np.array([[a, b] for a in range(4) for b in range(4)], dtype=np.int64)
    panels = [[(a, 0), (b, 1)] for a in range(4) for b in range(4) if a != b]

    def _worker(tid: int):
        for step in range(25):
            pf = join_search.PanelSearch.panel_forwards(stub, panels[(tid + step) % len(panels)])
            bv = pf.birth_values(queries, offs)
            assert bv.shape == (6, len(queries))

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for fut in [pool.submit(_worker, t) for t in range(4)]:
            fut.result()


def test_p2_18_fill_masked_emissions_lazy_single_eviction_scan(monkeypatch):
    """ADV_ASM_JOIN #18: _fill_masked_emissions collects evictable clean keys once per call (O(B), not O(B^2))."""
    n_blocks = 200
    h_inf = np.zeros((1, n_blocks), dtype=np.int8)
    em_full = np.zeros((2, n_blocks, 2, 2), dtype=np.float64)
    out = np.zeros_like(em_full)
    gl = np.full((2, n_blocks, 3), 1.0 / 3.0, dtype=np.float64)
    obs = np.ones((2, n_blocks), dtype=np.bool_)
    law = np.full((2, n_blocks, 2), 0.25, dtype=np.float64)
    starts = np.arange(n_blocks, dtype=np.int64)
    stops = starts + 1
    monkeypatch.setattr(gap_refit_mod, "_copy_blocks", lambda src, dst, blks: None)
    monkeypatch.setattr(gap_refit_mod, "_emission_grid_blocks", lambda *a: None)

    class _CountingDict(dict):
        def __init__(self):
            super().__init__()
            self.iters = 0

        def __iter__(self):
            self.iters += 1
            return super().__iter__()

    cache = _CountingDict()
    sub_bytes = int(out[:, 0].size * out.itemsize)
    half = n_blocks // 2
    budget = [0, half * sub_bytes]
    for b in range(half):
        cache[b] = (b"\x01", np.zeros((2, 2, 2), dtype=np.float64))
        budget[0] += sub_bytes
    unmasked = np.zeros((1, n_blocks), dtype=np.bool_)
    unmasked[0, half:] = True
    gap_refit_mod._fill_masked_emissions(
        h_inf, unmasked, em_full, gl, obs, law, starts, stops, out,
        dirty_cache=cache, dirty_cache_budget=budget,
    )
    assert cache.iters == 1
    assert set(cache.keys()) == set(range(half, n_blocks))
    assert budget[0] == half * sub_bytes


def test_overloads_and_join_code_roots_unchanged():
    """Zero undeclared Numba overloads on founder_gate/splice and the 86-module join closure."""
    target = {fg_mod.__name__, join_splice.__name__}
    for decl in declarations():
        if decl.module in target and decl.overloads:
            undeclared = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert undeclared == set(), f"{decl.module}.{decl.name}: {undeclared}"
    closure = dependency_closure(JOIN_CODE_ROOTS)
    assert len(closure) == 86
    assert "haplotype_reconstruction.core.positions" in closure  # ChromosomeGeneticMap.inverse_morgans
