"""Focused v4.47.0 regression tests for refinement half A (`I47-09a`).

Covers:
- T2-57 (#1, P1): shared FounderGate history purity (zero opportunistic cached_self_evidence reads in count.py).
- T2-58 (#2, P1): batch_deletion_round overshoot guard flag reset, count_unverified cleanup, and unmixed scales.
- ACT-57 (T2-59 / A01a-L1): guard._trace_one_sample use_stream_scan dyadic parity & indexed boundary gap lookup.
- ACT-05 (A01a-K1 / T2-60): step==2 guard fixing_probe_cap symmetry & bounded post-gallop re-entry.
- ACT-06 (A01a-K2): gains.py hoisted base_dos (1x/segment) & sample-outer streaming chunking parity.
- ACT-55 (A01a-L2): guard.transition_intervals delegation parity & K<=2 fast path.
- T2-66 (#10, P2): _DigestDict __eq__/__ne__/fromkeys & probe_cache per-start reuse on gate_cands shift.
- LINEAR-RAM (AUDIT-01a §3): _family_scores digests, _score_bytes window_bytes, _dual_boundary_savings parity,
  and WindowWorkState compact interning & post-bound pruning.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import WindowOrdinal
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule.criterion import founder_code
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import founder_gate
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.refinement import (
    count,
    gains,
    guard,
    ledger,
    messages,
    objective,
    window,
)
from haplotype_reconstruction.science.assembly.refinement.component_workspace import frozen
from haplotype_reconstruction.science.assembly.refinement.fit import SweepEngine
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    DELETION_GALLOP_MAX_REENTRIES,
    GAIN_CARRY_BYTES,
    RefinementParameters,
)
from haplotype_reconstruction.science.assembly.refinement.work_limit import WindowWorkLimit, WindowWorkState
from haplotype_reconstruction.science.assembly.refinement.workspace import Orientation
from tests.methods.refinement import _builders as B
from tests.methods.refinement.test_446_k3_refinement import (
    _StubEngine,
    _disable_option_bounds,
    _make_panels,
)

pytestmark = pytest.mark.method_unit("rc08", "rc09", "rc11", "rc12", "rs05", "rs08", "rs09")

_RTOL = 1e-9
_ATOL = 1e-10


_COMPILED_BEFORE: dict[tuple[str, str], frozenset] = {}


@pytest.fixture(scope="module", autouse=True)
def _signatures_compiled_before_this_module():
    """Signatures each declared kernel had compiled before this module's first test ran in this process.

    Other test modules call kernels directly with argument types production never passes (writable arrays in
    test_446_l_ref_win.py, for one). Those overloads say nothing about the calls made here, and without this
    snapshot the check below depended on which tests had run earlier in the same process."""
    _COMPILED_BEFORE.clear()
    _COMPILED_BEFORE.update({(d.module, d.function): frozenset(d.dispatcher.signatures) for d in declarations()})
    yield


def _assert_zero_undeclared_overloads(*modules) -> None:
    names = {m.__name__ for m in modules}
    for decl in declarations():
        if decl.module in names and decl.overloads:
            before = _COMPILED_BEFORE.get((decl.module, decl.function), frozenset())
            extra = set(decl.dispatcher.signatures) - set(decl.overloads) - before
            assert not extra, f"{decl.module}.{decl.function} compiled undeclared overloads: {extra}"


def _make_streaming_window(ev, kept, partial, hazards, founders: int, cap_sites: int, *, reverse: bool, ro: bool):
    samples, sites = int(ev.shape[0]), int(ev.shape[1])
    # All refinement windows share canonical TUP5 read-only leading views (frozen copy vs zero-copy view).
    ev_a = frozen(ev.copy() if ro else ev, np.float32)
    kept_a = frozen(kept.copy() if ro else kept, np.bool_)
    part_a = frozen(partial.copy() if ro else partial, np.bool_)
    haz_a = frozen(hazards.copy() if ro else hazards, np.float64)
    n_partial = max(1, int(np.count_nonzero(part_a)))
    logs = np.empty((samples, cap_sites, 3), np.float64)
    plogs = np.empty((samples, n_partial, 4), np.float64)
    pmap = np.full(cap_sites, -1, np.int64)
    costs = np.empty((samples, cap_sites), np.float32)
    meta = np.array([0, 0, 0, 0, int(founders), -1, sites, 0], np.int64)
    return (ev_a, kept_a, part_a, haz_a, logs, plogs, pmap, costs, meta, bool(reverse))


def _make_resident_window(ev, kept, partial, hazards, founders: int, *, reverse: bool):
    samples, sites = int(ev.shape[0]), int(ev.shape[1])
    win = _make_streaming_window(ev, kept, partial, hazards, founders, sites, reverse=reverse, ro=False)
    win[8][window.RESIDENT] = 1
    window.refill(win, 0, sites, 0, samples)
    return win


# ---------------------------------------------------------------------------------------------- T2-57
def test_t2_57_shared_gate_history_purity_and_no_cached_sniffing(monkeypatch):
    src = inspect.getsource(count)
    assert ".cached_self_evidence" not in src
    assert "cached_self_evidence(" not in src

    syn = B.make_component(44701, founders=8, blocks=2, sites=5, samples=10)
    ws = B.workspace(syn)
    panels = _make_panels(blocks=2, rows_per_block=8, sites=5, seed=44701)
    geom = RowGeometry.from_panels(panels)
    cost = founder_code([8, 8])
    rule = CountRuleParameters(bootstrap_resamples=32, shadow_combinations=8)
    _disable_option_bounds(monkeypatch, 10)

    def make_gate():
        g = founder_gate(
            syn.panels,
            syn.genetic_map,
            ws.evidence,
            np.arange(int(ws.offsets[-1]), dtype=np.int64),
            reset_rate=RefinementParameters().reset_rate,
            map_probability_floor=RefinementParameters().map_probability_floor,
            leaves=ws.leaves,
        )
        # Ensure count_pass never calls cached_self_evidence on FounderGate.
        monkeypatch.setattr(
            g,
            "cached_self_evidence",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("count.py called cached_self_evidence")),
        )
        return g

    # (a) Pre-populating _panel_evidence on a shared gate must not change a count_pass (including
    #     when prescreen prunes one row and _panel_evidence has a different argmin, and in batch_deletion_round).
    X = np.array([(i, i) for i in range(8)], dtype=np.int64)
    true4 = {(i, i) for i in range(4)}

    def score_fn(panel):
        present = {tie_rules.path_key(r) for r in panel}
        return np.full(10, (5000.0 * len(present & true4) - 0.1 * len(panel)) / 10.0)

    gate_cold = make_gate()
    gate_warm = make_gate()
    # Warm up _panel_evidence on X (K=8) and a K=6 subpanel plus partial _pruned_upper.
    raw8 = X.tobytes()
    gate_warm._panel_evidence[(X.shape, raw8)] = (np.linspace(-500.0, 100.0, 8), np.zeros(8))
    gate_warm._pruned_upper[(X.shape, raw8, 7, None)] = -1000.0
    sub6 = X[:6].copy()
    gate_warm._panel_evidence[(sub6.shape, sub6.tobytes())] = (np.array([10.0, 9.0, 8.0, 7.0, 6.0, 1.0]), np.zeros(6))

    # Pin prescreen_panel so both gates return the same pruned row 6 on X (and empty elsewhere) without
    # running heavy Viterbi, and keep admits open only on K <= 4.
    for g in (gate_cold, gate_warm):
        monkeypatch.setattr(g, "prescreen_panel", lambda rows, thr: {6: 1.0} if len(rows) == 8 else {})
        monkeypatch.setattr(g, "panel_evidence", lambda rows: np.full(len(rows), 1000.0 if len(rows) <= 4 else -10.0))
        monkeypatch.setattr(g, "admits", lambda rows, f, dec, thr, alt=None: len(rows) <= 4)

    # Confirm cold and warm produce identical rows, decisions, and converge call sequences.
    eng_cold = _StubEngine(score_fn, samples=10, blocks=2, rows_per_block=8, screen_cap=3, gallop_start=2)
    eng_warm = _StubEngine(score_fn, samples=10, blocks=2, rows_per_block=8, screen_cap=3, gallop_start=2)
    res_cold = count.count_pass(eng_cold, geom, X, cost, rule, B.team(1), ("purity", 1), gate=gate_cold, record_hidden_failures=False)
    res_warm = count.count_pass(eng_warm, geom, X, cost, rule, B.team(1), ("purity", 1), gate=gate_warm, record_hidden_failures=False)
    assert_array_equal(res_cold.rows, res_warm.rows)
    assert eng_cold.converge_calls == eng_warm.converge_calls
    assert res_cold.decisions == res_warm.decisions
    # Also ensure the round-local prescreen candidate (row 6) was actually included on K=8 in BOTH runs,
    # and NOT silently upgraded to _panel_evidence's argmin (row 0).
    assert any(lbl == "r0.del6" for lbl, _ in eng_cold.converge_calls)
    assert any(lbl == "r0.del6" for lbl, _ in eng_warm.converge_calls)
    assert not any(lbl == "r0.del0" for lbl, _ in eng_warm.converge_calls)

    # (b) When `without` is non-empty (rows share cells), deletion_round skips bound_skips and must NOT read
    #     pre-populated _panel_evidence or _pruned_upper.
    X_dup = np.array([(i, i) for i in range(4)] + [(0, 1), (0, 2), (1, 2), (2, 3)], dtype=np.int64)
    g_dup_cold = make_gate()
    g_dup_warm = make_gate()
    g_dup_warm._panel_evidence[(X_dup.shape, X_dup.tobytes())] = (
        np.array([500.0, 500.0, 500.0, 500.0, 500.0, 500.0, 500.0, -999.0]),
        np.zeros(8),
    )
    def _assert_no_prescreen_when_without(rows, thr):
        if not count._own_sequence(rows).all():
            raise AssertionError("should not prescreen when without is non-empty")
        return {}

    for g in (g_dup_cold, g_dup_warm):
        monkeypatch.setattr(g, "admits", lambda rows, f, dec, thr, alt=None: len(rows) <= 4)
        monkeypatch.setattr(g, "prescreen_panel", _assert_no_prescreen_when_without)

    e1 = _StubEngine(score_fn, samples=10, blocks=2, rows_per_block=8, screen_cap=2, gallop_start=2)
    e2 = _StubEngine(score_fn, samples=10, blocks=2, rows_per_block=8, screen_cap=2, gallop_start=2)
    r1 = count.count_pass(e1, geom, X_dup, cost, rule, B.team(1), ("dup", 1), gate=g_dup_cold, record_hidden_failures=False)
    r2 = count.count_pass(e2, geom, X_dup, cost, rule, B.team(1), ("dup", 1), gate=g_dup_warm, record_hidden_failures=False)
    assert_array_equal(r1.rows, r2.rows)
    assert e1.converge_calls == e2.converge_calls


# ---------------------------------------------------------------------------------------------- T2-58
def test_t2_58_overshoot_guard_resets_flags_clears_unverified_and_keeps_scales_separate(monkeypatch):
    samples = 20
    _disable_option_bounds(monkeypatch, samples)
    k0 = 8
    panels = _make_panels(blocks=2, rows_per_block=k0, sites=6, seed=44702)
    geom = RowGeometry.from_panels(panels)
    cost = founder_code([k0, k0])
    rule = CountRuleParameters(bootstrap_resamples=32, shadow_combinations=8)
    c5 = float(cost.at(5, include_start=False).threshold)
    true4 = {(i, i) for i in range(4)}
    weak = (4, 4)
    extras = [(i, (i + 1) % 5) for i in range(3)]
    X = np.array([(i, i) for i in range(5)] + extras, dtype=np.int64)

    def tie_score(panel):
        present = {tie_rules.path_key(r) for r in panel}
        base = 5000.0 * min(4, len(present & true4)) if len(panel) != 4 else 20000.0
        if weak in present and len(panel) >= 5:
            base += 1.6 * c5
        dilution = 2.0 * c5 if len(panel) >= 6 else 0.0
        return np.full(samples, (base - dilution) / samples)

    # Inject unresolved + count_unverified shadows on EVERY K=6 -> 4 batch member AND force endpoint_family=True.
    orig_sym = count._symmetric_decision

    def spy_sym(*args, **kwargs):
        dec, without, cells, detail = orig_sym(*args, **kwargs)
        larger = args[2]
        if len(larger) == 6 and kwargs.get("step", 1) == 2:
            detail = dict(detail, unresolved=True, count_unverified=True, combinations=16, evaluated=8)
        return dec, without, cells, detail

    orig_expand = count._count_refit_endpoints

    def spy_expand(eng, chosen, refits):
        c_out, r_out, flag = orig_expand(eng, chosen, refits)
        if r_out and len(r_out[0].rows) == 4:
            return c_out, r_out, True
        return c_out, r_out, flag

    monkeypatch.setattr(count, "_symmetric_decision", spy_sym)
    monkeypatch.setattr(count, "_count_refit_endpoints", spy_expand)

    eng = _StubEngine(tie_score, samples=samples, blocks=2, rows_per_block=k0, screen_cap=6, gallop_start=2)
    res = count.count_pass(eng, geom, X, cost, rule, B.team(1), ("t2-58", 1), record_hidden_failures=False)
    assert len(res.rows) == 5
    gd = next(d for d in res.decisions if any(sa.get("overshoot_guarded") for sa in (d.shadow_alternatives or ())))
    assert gd.accept_larger is True
    assert gd.ambiguous_k is False
    assert gd.ambiguous is False
    assert gd.prior is None
    assert gd.unresolved_panels == ()
    assert gd.alternatives == ()
    assert gd.continuation_key is None
    assert gd.count_unverified == ()
    assert res.ambiguous is False
    assert all(fam.get("source_count_key") is not None for fam in res.unresolved_alternatives)
    assert all(fam.get("source_decision") != gd.round for fam in res.unresolved_alternatives)
    assert all(fam.get("status") != "ambiguous_k" for fam in res.unresolved_alternatives)
    assert res.count_unverified == ()
    assert len(gd.shadow_alternatives) >= 2
    for sa in gd.shadow_alternatives:
        assert not sa.get("unresolved")
        assert not sa.get("count_unverified")
        assert sa.get("batch_shadow_unresolved") is True
        assert sa.get("batch_shadow_count_unverified") is True
    # tie_decisions stays on the K=6 -> 4 scale; guard verdict is attached separately on the selected row.
    assert gd.tie_decisions is not None and len(gd.tie_decisions) >= 2
    for item in gd.tie_decisions:
        assert item["accept_larger"] is False
    sel_tie = next(t for t in gd.tie_decisions if t["candidate"] == gd.selected)
    assert sel_tie["overshoot_guarded"] is True
    assert sel_tie["guard_founders"] == 5
    assert sel_tie["guard_accept_larger"] is True
    assert_allclose(sel_tie["guard_margin"], gd.margin, rtol=_RTOL, atol=_ATOL)
    assert gd.tie_decisions_agree is True
    # fit_family_evaluations stays strictly scoped to K=6 (never mixes target+1=5 margins into K=6).
    assert gd.fit_family_evaluations
    for row in gd.fit_family_evaluations:
        for crit in row["criteria"]:
            assert crit["criterion"]["founders"] == 6


# ---------------------------------------------------------------------------------------------- ACT-57
@pytest.mark.parametrize("reverse_win", [False, True])
@pytest.mark.parametrize("ro", [False, True])
def test_act_57_guard_stream_scan_dyadic_parity_and_indexed_gap(reverse_win: bool, ro: bool):
    # Verify the T2-59 1-float32-ULP midpoint discrepancy exists between naive left-to-right and canonical dyadic.
    k_founders = 6
    sites = 4600  # crosses _COST_INDEX_CHUNK = 4096
    samples = 8
    rng = np.random.default_rng(44703)
    hazards = np.zeros(sites, np.float64)
    hazards[1:] = rng.uniform(1e-4, 5e-4, size=sites - 1)
    # Place exact T2-59 gap [4201, 4520) (length 319 > 256) and [1, 320) (length 319 > 256).
    for base_g in (1, 4201):
        hazards[base_g] = 0.009990004042685475
        hazards[base_g + 1 : base_g + 319] = 4e-19
    naive_mass = 0.0
    for t in range(1, 320):
        naive_mass += float(hazards[t])
    dyadic_mass = float(window._hazard_sum_direct(hazards, 1, 320))
    assert np.float32(window.gap_cost(naive_mass, float(k_founders))) != np.float32(
        window.gap_cost(dyadic_mass, float(k_founders))
    )

    ev = np.ones((samples, sites, 3), np.float32)  # 1.0 = uninformative
    kept = np.ones(sites, np.bool_)
    partial = np.zeros(sites, np.bool_)

    def set_inf(s: int, pos: int) -> None:
        ev[s, pos, 0] = 0.9
        ev[s, pos, 1] = 0.08
        ev[s, pos, 2] = 0.02

    # Sample 0: hits the T2-59 midpoint gap [1, 320) and long >4096 chunk-crossing gap [320, 4200] and [4201, 4520).
    for p in (0, 319, 4200, 4519):
        set_inf(0, p)
    # Sample 1: informative only at 0 and 4550 (gap 4550 > 4096, misses _LOCAL_PROBE).
    set_inf(1, 0)
    set_inf(1, 4550)
    # Sample 2: completely uninformative.
    # Sample 3: single informative site inside query window.
    set_inf(3, 4250)
    # Sample 4: dense short gaps (<= 256) around query boundaries.
    for p in range(0, sites, 17):
        set_inf(4, p)
    # Sample 5: gap exactly at _LOCAL_PROBE and _LOCAL_PROBE + 1.
    set_inf(5, 3944)
    set_inf(5, 4200)
    set_inf(5, 4457)
    # Sample 6: informative at 50 and 4300 (hits chunk m0 boundary with earlier site).
    set_inf(6, 50)
    set_inf(6, 4300)
    # Sample 7: informative near end.
    for p in (4150, 4210, 4490, 4599):
        set_inf(7, p)

    # 10 blocks of 460 sites each (4600 total); block 0..1 has [0, 920), block 9 has [4140, 4600).
    offsets = np.arange(0, sites + 1, 460, dtype=np.int64)
    haps = rng.integers(0, 2, size=(k_founders, sites), dtype=np.int16)
    leaves = List()
    for b in range(len(offsets) - 1):
        leaves.append(np.ascontiguousarray(haps[:, offsets[b] : offsets[b + 1]], np.int16))
    states = k_founders * (k_founders + 1) // 2

    res_win = _make_resident_window(ev, kept, partial, hazards, k_founders, reverse=reverse_win)
    # Small cap_sites=64 forces hi - lo > capacity(win) -> use_stream_scan = True; also test wider_cached.
    stm_win = _make_streaming_window(ev, kept, partial, hazards, k_founders, 64, reverse=reverse_win, ro=ro)
    # Also test a streaming window with a wider cached sample range that must NOT be clobbered.
    stm_wide = _make_streaming_window(ev, kept, partial, hazards, k_founders, 512, reverse=reverse_win, ro=ro)
    window.cover(stm_wide, 0, 100, 0, samples, False)
    wide_meta_before = stm_wide[8].copy()

    # Include duplicate sample index (0 twice) and unsorted order to verify deduplication in _lookup_cost_index.
    q_samples = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0], dtype=np.int64)
    n_q = len(q_samples)
    f_start = rng.normal(0.0, 0.5, size=(n_q, states))
    fcnt_start = np.zeros((n_q, states), np.float64)
    g_end = rng.normal(0.0, 0.5, size=(n_q, states))
    gcnt_end = np.zeros((n_q, states), np.float64)
    empty_rows = np.empty(0, np.int64)

    def _assert_trace_equal(got_t, ref_t):
        for idx_f in range(4):
            assert_array_equal(got_t[idx_f], ref_t[idx_f])
        for i_s in range(len(ref_t[3])):
            cnt = int(ref_t[3][i_s])
            assert_array_equal(got_t[4][i_s, :cnt], ref_t[4][i_s, :cnt])
            assert_array_equal(got_t[5][i_s, :cnt], ref_t[5][i_s, :cnt])

    for a, c in ((0, 2), (9, 10), (0, 10)):
        ref = guard.path_switch_events(
            haps, leaves, res_win, offsets, f_start, fcnt_start, g_end, gcnt_end,
            a, c, q_samples, -1, 0, 0, empty_rows, False,
        )
        got = guard.path_switch_events(
            haps, leaves, stm_win, offsets, f_start, fcnt_start, g_end, gcnt_end,
            a, c, q_samples, -1, 0, 0, empty_rows, False,
        )
        # Bit-identical by construction: identical canonical dyadic gap_cost and Viterbi recurrence.
        _assert_trace_equal(got, ref)
        # Verify duplicate sample 0 entries match each other.
        assert got[3][0] == got[3][-1]
        assert_array_equal(got[4][0, : got[3][0]], got[4][-1, : got[3][-1]])

    # Narrow subset on wider_cached window triggers use_stream_scan=True without clobbering cached metadata.
    sub_s = np.array([0, 1], dtype=np.int64)
    ref_sub = guard.path_switch_events(
        haps, leaves, res_win, offsets, f_start[:2], fcnt_start[:2], g_end[:2], gcnt_end[:2],
        9, 10, sub_s, -1, 0, 0, empty_rows, False,
    )
    got_sub = guard.path_switch_events(
        haps, leaves, stm_wide, offsets, f_start[:2], fcnt_start[:2], g_end[:2], gcnt_end[:2],
        9, 10, sub_s, -1, 0, 0, empty_rows, False,
    )
    _assert_trace_equal(got_sub, ref_sub)
    assert_array_equal(stm_wide[8], wide_meta_before)

    # Force a switch across the exact T2-59 gap [1, 320) (length 319 > 256) so event_costs hits the 1-ULP site.
    fs_gap = np.full((1, states), -100.0, np.float64)
    fs_gap[0, 0] = 0.0
    ge_gap = np.full((1, states), -100.0, np.float64)
    ge_gap[0, 1] = 0.0
    fc_z = np.zeros((1, states), np.float64)
    a_g, c_g = (0, 2) if not reverse_win else (8, 10)
    ref_g = guard.path_switch_events(
        haps, leaves, res_win, offsets, fs_gap, fc_z, ge_gap, fc_z,
        a_g, c_g, np.array([0], np.int64), -1, 0, 0, empty_rows, False,
    )
    got_g = guard.path_switch_events(
        haps, leaves, stm_win, offsets, fs_gap, fc_z, ge_gap, fc_z,
        a_g, c_g, np.array([0], np.int64), -1, 0, 0, empty_rows, False,
    )
    assert int(ref_g[3][0]) >= 1
    _assert_trace_equal(got_g, ref_g)


# ---------------------------------------------------------------------------------------------- ACT-05
def test_act_05_step2_guard_fix_cap_symmetry_and_post_gallop_reentry_bound(monkeypatch):
    samples = 20
    _disable_option_bounds(monkeypatch, samples)
    k0 = 28
    panels = _make_panels(blocks=2, rows_per_block=k0, sites=6, seed=44704)
    geom = RowGeometry.from_panels(panels)
    cost = founder_code([k0, k0])
    rule = CountRuleParameters(bootstrap_resamples=32, shadow_combinations=8)
    c5 = float(cost.at(5, include_start=False).threshold)

    # (a) step==2 guard passes INTERMEDIATE_FIXING_PROBE_CAP symmetrically when _supports_fixing_probe_cap=True,
    #     and subsequent exact step=1 deletion_round still runs with fixing_probe_cap=0 (no capped reuse).
    true4 = {(i, i) for i in range(4)}
    weak = (4, 4)
    X8 = np.array([(i, i) for i in range(8)], dtype=np.int64)

    def diluted_score(panel):
        present = {tie_rules.path_key(r) for r in panel}
        base = 5000.0 * len(present & true4) + (1.6 * c5 if weak in present else 0.0)
        dilution = 2.0 * c5 if len(panel) >= 6 else 0.0
        return np.full(samples, (base - dilution) / samples)

    eng_sym = _StubEngine(diluted_score, samples=samples, blocks=2, rows_per_block=k0, screen_cap=6, gallop_start=2)
    eng_sym._supports_fixing_probe_cap = True
    conv_caps: list[tuple[str, int, int]] = []
    orig_conv = eng_sym.converge

    def rec_conv(start_arr, label, bud, polish=False, *, ordinal=None, fixing_probe_cap=0):
        conv_caps.append((str(label), len(start_arr), int(fixing_probe_cap)))
        return orig_conv(start_arr, label, bud, ordinal=ordinal)

    eng_sym.converge = rec_conv
    res_sym = count.count_pass(eng_sym, geom, X8, cost, rule, B.team(1), ("act05-sym", 1), record_hidden_failures=False)
    assert len(res_sym.rows) == 5
    guard_k5 = [cap for lbl, k, cap in conv_caps if k == 5 and ".guard.del" in lbl]
    # D07-02: step >= 2 batch, guard, and exact step=1 probes all align on exact fixing_probe_cap == 0
    # (so guard_k5's exact fits are reused directly by the binary search without redundant refitting).
    assert guard_k5 and all(c == 0 for c in guard_k5)
    assert all(c == 0 for _, _, c in conv_caps)

    # (b) Pathological non-monotone trap: every step >= 2 batch probe returns a terrible panel (rejected),
    #     while every step == 1 probe drops cleanly from K=28 toward K=2. Total rounds MUST stop at
    #     DELETION_GALLOP_MAX_REENTRIES instead of running Theta(K) step-1 rounds!
    X28 = np.array([(i, i) for i in range(k0)], dtype=np.int64)
    bad_sentinel = {(0, 0), (1, 1)}

    def mono_score(panel):
        present = {tie_rules.path_key(r) for r in panel}
        if not bad_sentinel.issubset(present):
            return np.full(samples, -1e6 / samples)
        return np.full(samples, (5000.0 - 0.01 * len(panel)) / samples)

    eng_trap = _StubEngine(mono_score, samples=samples, blocks=2, rows_per_block=k0, screen_cap=2, gallop_start=2)
    events: list = []
    eng_trap.census = events.append
    orig_trap = eng_trap.converge

    def trap_step2(start_arr, label, bud, polish=False, *, ordinal=None, fixing_probe_cap=0):
        lbl = str(label)
        if ".del" in lbl and "_" in lbl.split(".del")[-1]:
            # Drop true rows (0,0) and (1,1) so every step >= 2 batch probe fails the count rule.
            bad = np.array([(i + 2, i + 2) for i in range(len(start_arr))], dtype=np.int64)
            return orig_trap(bad, label, bud, ordinal=ordinal)
        return orig_trap(start_arr, label, bud, ordinal=ordinal)

    eng_trap.converge = trap_step2
    res_trap = count.count_pass(eng_trap, geom, X28, cost, rule, B.team(1), ("act05-cap", 2), record_hidden_failures=False)
    # D07-17: after DELETION_GALLOP_MAX_REENTRIES, runs one final O(log K) binary search over [2, len(X)]
    # plus 1 step-1 confirmation before flagging non-monotone exhaustion (still strictly O(log K) << K).
    min_rounds = 2 + (DELETION_GALLOP_MAX_REENTRIES + 1) * 4
    assert min_rounds <= len(res_trap.decisions) <= min_rounds + 8
    assert any(ev.key == "gallop_reentry_cap" and ev.values[0] == float(DELETION_GALLOP_MAX_REENTRIES) for ev in events)

    assert any(
        d["cause"] == "gallop_reentry_cap" and d["scope"]["target"] == len(res_trap.rows) - 1
        for d in res_trap.count_unverified
    )
    assert not any(d["cause"] == "gallop_reentry_cap" for d in res_sym.count_unverified)

    # (c) Re-entry into gallop after 2 step-1 drops succeeds and repeats exact.k* when another step>=2 lands.
    X20 = np.array([(i, i) for i in range(20)], dtype=np.int64)
    eng_re = _StubEngine(mono_score, samples=samples, blocks=2, rows_per_block=k0, screen_cap=2, gallop_start=2)
    eng_re._supports_fixing_probe_cap = True
    re_caps: list[tuple[str, int, int]] = []
    orig_re = eng_re.converge

    def trap_once_at_18(start_arr, label, bud, polish=False, *, ordinal=None, fixing_probe_cap=0):
        lbl = str(label)
        re_caps.append((lbl, len(start_arr), int(fixing_probe_cap)))
        # Only trap the initial 18 -> 16 batch probe; after step-1 drops reach 15, gallop runs to K=2!
        if len(start_arr) == 16 and ".del" in lbl and "_" in lbl.split(".del")[-1]:
            bad = np.array([(i + 2, i + 2) for i in range(16)], dtype=np.int64)
            return orig_re(bad, label, bud, ordinal=ordinal)
        return orig_re(start_arr, label, bud, ordinal=ordinal)

    eng_re.converge = trap_once_at_18
    res_re = count.count_pass(eng_re, geom, X20, cost, rule, B.team(1), ("act05-reenter", 3), record_hidden_failures=False)
    assert len(res_re.rows) == 2
    # D07-02: step >= 2 fits already run exact fixing_probe_cap=0 (no extra exact.k2 refit required).
    assert all(cap == 0 for _, _, cap in re_caps)
    assert len(res_re.decisions) < 14


# ---------------------------------------------------------------------------------------------- ACT-06
def test_act_06_gains_hoisted_base_dos_and_cover_parity(monkeypatch):
    # _gain_carry_limits fills alloc_cross up to max_live_cross first, then chooses s_step.
    alloc_c, s_step, nbytes = gains._gain_carry_limits(30, 2500, 1380, False)
    assert alloc_c == 1380 and s_step == 26 and nbytes <= GAIN_CARRY_BYTES
    assert gains._gain_carry_limits(30, 2500, 0, False) == (0, 2500, 0)

    syn = B.make_component(44705, founders=5, blocks=12, sites=5, samples=11, extra_rows=2)
    ws = B.workspace(syn)
    X = np.ascontiguousarray(syn.component.rows, np.int64)
    k = len(X)
    states = k * (k + 1) // 2
    bps_plain = (states + 1) * 8

    for rev in (False, True):
        orient = Orientation(ws, rev)
        leaves, offsets = orient.leaves, orient.offsets
        haps = orient.haps(X)
        res_win = ws.windows.view(k, reverse=rev)
        n_blk = len(offsets) - 1
        fwd = np.zeros((n_blk + 1, ws.samples, states), np.float64)
        bwd = np.zeros((n_blk + 1, ws.samples, states), np.float64)
        fscale = np.zeros((n_blk, ws.samples), np.float64)
        bscale = np.zeros((n_blk, ws.samples), np.float64)
        messages.messages(haps, res_win, offsets, 0, ws.samples, fwd, bwd, fscale, bscale)
        fwd_l = np.zeros_like(fwd)
        bwd_l = np.zeros_like(bwd)
        fcnt = np.zeros_like(fwd)
        bcnt = np.zeros_like(bwd)
        fscale_l = np.zeros_like(fscale)
        bscale_l = np.zeros_like(bscale)
        messages.messages_lex(haps, res_win, offsets, 0, ws.samples, fwd_l, bwd_l, fcnt, bcnt, fscale_l, bscale_l)
        # Two disjoint crossing components ([0..4] and [7..12]), single-only segment at [5..6], plus singles inside both.
        cands = [
            (0, 0, 1, np.array([1], np.int64)),
            (1, 0, 3, np.array([2, 0, 1], np.int64)),
            (2, 1, 4, np.array([3, 1, 2], np.int64)),
            (3, 0, 4, np.array([4, 2, 1, 0], np.int64)),
            (4, 2, 4, np.array([0, 3], np.int64)),
            (0, 5, 6, np.array([1], np.int64)),
            (1, 7, 10, np.array([2, 1, 0], np.int64)),
            (2, 8, 12, np.array([3, 0, 1, 2], np.int64)),
            (3, 7, 12, np.array([4, 1, 2, 0, 3], np.int64)),
            (4, 9, 10, np.array([1], np.int64)),
            (0, 10, 12, np.array([2, 3], np.int64)),
        ]
        n = len(cands)
        focal = np.array([c[0] for c in cands], np.int64)
        fb = np.array([c[1] for c in cands], np.int64)
        eb = np.array([c[2] for c in cands], np.int64)
        ro = np.zeros(n + 1, np.int64)
        ro[1:] = np.cumsum(eb - fb)
        flat = np.concatenate([c[3] for c in cands])
        sums = np.zeros((n, ws.samples), np.float64)
        for i in range(n):
            sums[i] = bscale[fb[i] : eb[i]].sum(axis=0)
        f_pool = np.ascontiguousarray(fwd)
        g_pool = np.ascontiguousarray(bwd)
        fl_pool = np.ascontiguousarray(fwd_l)
        fc_pool = np.ascontiguousarray(fcnt)
        gl_pool = np.ascontiguousarray(bwd_l)
        gc_pool = np.ascontiguousarray(bcnt)

        ref_g = gains.candidate_gains_indexed(
            haps, leaves, res_win, offsets, f_pool, fb, g_pool, fb, eb, focal, fb, eb, flat, ro, sums
        )
        ref_lg, ref_ls = gains.candidate_gains_lex_indexed(
            haps, leaves, res_win, offsets, fl_pool, fc_pool, fb, gl_pool, gc_pool, fb, eb, focal, fb, eb, flat, ro, sums
        )
        rng = np.random.default_rng(44706 + int(rev))
        dirty = rng.random((n, ws.samples)) < 0.5
        dirty[2, :] = False
        ref_dg = np.full((n, ws.samples), -77.25, np.float64)
        gains.candidate_gains_indexed_dirty(
            haps, leaves, res_win, offsets, f_pool, fb, g_pool, fb, eb, focal, fb, eb, flat, ro, sums, dirty, ref_dg
        )

        # Streaming window with small capacity (10 sites = 2 blocks) so candidates span multiple segments.
        ev_s, kept_s, part_s, haz_s = res_win[0], res_win[1], res_win[2], res_win[3]
        empty3 = np.empty((0, 0, 0), np.float64)
        empty2 = np.empty((0, 0), np.float64)
        empty_b = np.empty((0, 0), np.bool_)
        for carry_b, patch_b in (
            (1 << 20, 1 << 20),  # 1 wave, full samples
            (5 * 2 * bps_plain, 300),  # 1 wave, s_step < samples
            (2 * bps_plain, 200),  # multi-wave + slot reuse, s_step = 1
            (32, 64),  # alloc_cross = 1, s_step = 1
        ):
            swin = _make_streaming_window(ev_s, kept_s, part_s, haz_s, k, 10, reverse=rev, ro=False)
            g_out = np.zeros((n, ws.samples), np.float64)
            gains._candidate_gains_core(
                haps, leaves, swin, offsets, f_pool, empty3, fb, g_pool, empty3, fb, g_pool, empty3, eb,
                focal, fb, eb, flat, ro, sums, False, False, empty_b, g_out, empty2,
                np.int64(carry_b), np.int64(patch_b),
            )
            # Bit-identical by construction: identical per-(candidate, sample, site) DP arithmetic.
            assert_array_equal(g_out, ref_g)

            lg_out = np.zeros((n, ws.samples), np.float64)
            ls_out = np.zeros((n, ws.samples), np.float64)
            gains._candidate_gains_core(
                haps, leaves, swin, offsets, fl_pool, fc_pool, fb, gl_pool, gc_pool, fb, gl_pool, gc_pool, eb,
                focal, fb, eb, flat, ro, sums, True, False, empty_b, lg_out, ls_out,
                np.int64(carry_b), np.int64(patch_b),
            )
            assert_array_equal(lg_out, ref_lg)
            assert_array_equal(ls_out, ref_ls)

            dg_out = np.full((n, ws.samples), -77.25, np.float64)
            gains._candidate_gains_core(
                haps, leaves, swin, offsets, f_pool, empty3, fb, g_pool, empty3, fb, g_pool, empty3, eb,
                focal, fb, eb, flat, ro, sums, False, True, dirty, dg_out, empty2,
                np.int64(carry_b), np.int64(patch_b),
            )
            assert_array_equal(dg_out, ref_dg)

        if not rev:
            # Verify pair_dosages is invoked at most once per planned segment (never rebuilt across waves/chunks).
            swin = _make_streaming_window(ev_s, kept_s, part_s, haz_s, k, 10, reverse=False, ro=False)
            dos_spans: list[tuple[int, int]] = []
            orig_pd = gains.pair_dosages

            def spy_pd(h, fst, snd, lo_p, hi_p):
                dos_spans.append((int(lo_p), int(hi_p)))
                return orig_pd(h, fst, snd, lo_p, hi_p)

            monkeypatch.setattr(gains, "pair_dosages", spy_pd)
            g_out = np.zeros((n, ws.samples), np.float64)
            gains._candidate_gains_core.py_func(
                haps, leaves, swin, offsets, f_pool, empty3, fb, g_pool, empty3, fb, g_pool, empty3, eb,
                focal, fb, eb, flat, ro, sums, False, False, empty_b, g_out, empty2,
                np.int64(2 * bps_plain), np.int64(200),
            )
            assert_array_equal(g_out, ref_g)
            assert len(dos_spans) == len(set(dos_spans)), f"pair_dosages rebuilt duplicate spans: {dos_spans}"
            monkeypatch.setattr(gains, "pair_dosages", orig_pd)


# ---------------------------------------------------------------------------------------------- ACT-55
def _ref_transition_intervals(haps, win, samples, u_arr, v_arr, sites, lo_site, hi_site):
    founders_n = haps.shape[0]
    n = len(samples)
    out = np.empty((n, 2), np.int64)
    for e in range(n):
        s, u, v, j = int(samples[e]), int(u_arr[e]), int(v_arr[e]), int(sites[e])
        lo = lo_site - 1
        for i in range(j - 1, lo_site - 1, -1):
            hu, hv = int(haps[u, i]), int(haps[v, i])
            if hu != hv and not bool(window.skipped(win, s, i)):
                if hu >= 0 or hv >= 0 or founders_n <= 2:
                    lo = i
                    break
                if any(w != u and w != v and int(haps[w, i]) in (hu, hv) for w in range(founders_n)):
                    lo = i
                    break
        hi = hi_site
        for i in range(j, hi_site):
            hu, hv = int(haps[u, i]), int(haps[v, i])
            if hu != hv and not bool(window.skipped(win, s, i)):
                if hu >= 0 or hv >= 0 or founders_n <= 2:
                    hi = i
                    break
                if any(w != u and w != v and int(haps[w, i]) in (hu, hv) for w in range(founders_n)):
                    hi = i
                    break
        out[e, 0] = lo
        out[e, 1] = hi
    return out


@pytest.mark.parametrize("k_founders", [2, 3, 5])
@pytest.mark.parametrize("reverse_win", [False, True])
def test_act_55_transition_intervals_parity_and_two_founder_fast_path(k_founders: int, reverse_win: bool):
    rng = np.random.default_rng(44707 + 10 * k_founders + int(reverse_win))
    sites_n = 48
    n_samples = 4
    ev = rng.uniform(0.1, 1.0, size=(n_samples, sites_n, 3)).astype(np.float32)
    ev[rng.random((n_samples, sites_n)) < 0.25] = 1.0  # skipped sites
    kept = rng.random(sites_n) > 0.1
    partial = np.ones(sites_n, np.bool_)
    hazards = np.full(sites_n, 1e-3, np.float64)
    hazards[0] = 0.0
    win = _make_resident_window(ev, kept, partial, hazards, k_founders, reverse=reverse_win)
    haps = rng.choice(np.array([-3, -2, -1, 0, 1], np.int16), size=(k_founders, sites_n))
    if k_founders == 2:
        # Ensure double-uncalled differing codes (-1, -2) exist at an informative site to exercise K<=2 fast path.
        haps[0, 12], haps[1, 12] = -1, -2
        kept[12] = True
        ev[0, 12 if not reverse_win else sites_n - 13] = np.array([0.8, 0.15, 0.05], np.float32)

    for lo_s, hi_s in ((0, sites_n), (7, 39), (12, 12), (20, 15)):
        n_ev = 40
        es = rng.integers(0, n_samples, size=n_ev, dtype=np.int64)
        eu = rng.integers(0, k_founders, size=n_ev, dtype=np.int64)
        ev_arr = rng.integers(0, k_founders, size=n_ev, dtype=np.int64)
        if hi_s > lo_s:
            ej = rng.integers(lo_s, hi_s + 1, size=n_ev, dtype=np.int64)
        else:
            ej = np.full(n_ev, lo_s, dtype=np.int64)
        ref = _ref_transition_intervals(haps, win, es, eu, ev_arr, ej, lo_s, hi_s)
        got = guard.transition_intervals(haps, win, es, eu, ev_arr, ej, lo_s, hi_s)
        got_py = guard.transition_intervals.py_func(haps, win, es, eu, ev_arr, ej, lo_s, hi_s)
        assert_array_equal(got, ref)
        assert_array_equal(got_py, ref)
    # Empty event array.
    z = np.empty(0, np.int64)
    assert guard.transition_intervals(haps, win, z, z, z, z, 0, sites_n).shape == (0, 2)

    # K=2 double-uncalled (-1, -2) must stop transition_intervals (fast path) while shared_savings ignores it.
    if k_founders == 2 and not reverse_win:
        h2 = np.zeros((2, 10), np.int16)
        h2[0, 4], h2[1, 4] = -1, -2
        w2 = _make_resident_window(
            np.broadcast_to(np.array([0.9, 0.08, 0.02], np.float32), (2, 10, 3)).copy(),
            np.ones(10, np.bool_),
            np.ones(10, np.bool_),
            np.full(10, 1e-3, np.float64),
            2,
            reverse=False,
        )
        iv = guard.transition_intervals(
            h2, w2, np.array([0], np.int64), np.array([0], np.int64), np.array([1], np.int64), np.array([6], np.int64), 0, 10
        )
        assert_array_equal(iv, [[4, 10]])
        fst, snd = unordered_pairs(2)
        # Double-homologue / single-homologue switch: with K=2, (0,0)->(1,1) has 4 partner=-1 transitions;
        # shared_savings must NOT split on (-1, -2) when no 3rd founder shares either code.
        charged = guard.shared_savings(
            np.array([0, 1], np.int64),
            np.array([0, 1, 2], np.int64),
            np.array([[2, 0, 2], [7, 0, 2]], np.int64),
            np.array([6.0, 6.0], np.float64),
            np.array([10.0, 10.0], np.float64),
            0,
            fst,
            snd,
            h2,
            w2,
            10,
        )
        assert_allclose(charged, 12.0, rtol=_RTOL, atol=_ATOL)


# ---------------------------------------------------------------------------------------------- T2-66
def test_t2_66_digest_dict_eq_fromkeys_and_probe_cache_partial_reuse(monkeypatch):
    unsorted_t = ((2, 3), (0, 1))
    sorted_t = ((0, 1), (2, 3))
    other_t = ((4, 5), (0, 1))
    arr = np.array([[2, 3], [0, 1]], np.int64)
    v_a = np.array([1.0, 2.0, 3.0], np.float64)
    v_b = np.array([4.0, 5.0, 6.0], np.float64)

    fk = ledger._DigestDict.fromkeys([unsorted_t, sorted_t, arr], v_a)
    assert isinstance(fk, ledger._DigestDict)
    assert len(fk) == 1 and sorted_t in fk and fk[unsorted_t] is v_a

    dd = ledger._DigestDict()
    dd[unsorted_t] = v_a.copy()
    assert dd == {sorted_t: v_a.copy()}
    assert {sorted_t: v_a.copy()} == dd
    assert dd == {ledger.panel_digest(sorted_t): v_a}
    assert not (dd != {sorted_t: v_a})
    assert dd != {sorted_t: v_b}
    assert dd != {sorted_t: np.array([1.0, 2.0])}
    assert dd != {unsorted_t: v_a, sorted_t: v_a}
    assert dd != {("bad", "key"): v_a}
    assert dd != {123: v_a}
    assert (dd == []) is False

    dd[other_t] = v_b
    assert dd != {unsorted_t: v_a, sorted_t: v_a}
    dd2 = ledger._DigestDict()
    dd2[sorted_t] = v_a.copy()
    dd2[other_t] = v_b.copy()
    assert dd == dd2 and not (dd != dd2)

    # probe_cache partial reuse: guard probes K=5 from X_6 with cands=[4, 5] (no gate), then deletion_round
    # receives round-local gate_evidence adding row 3 -> [3, 4, 5]. Only row 3 is refitted!
    samples = 20
    _disable_option_bounds(monkeypatch, samples)
    panels = _make_panels(blocks=2, rows_per_block=8, sites=6, seed=44708)
    geom = RowGeometry.from_panels(panels)
    cost = founder_code([8, 8])
    rule = CountRuleParameters(bootstrap_resamples=32, shadow_combinations=8)
    c5 = float(cost.at(5, include_start=False).threshold)
    true4 = {(i, i) for i in range(4)}
    weak = (4, 4)
    X8 = np.array([(i, i) for i in range(8)], dtype=np.int64)

    def diluted_score(panel):
        present = {tie_rules.path_key(r) for r in panel}
        base = 5000.0 * len(present & true4) + (1.6 * c5 if weak in present else 0.0)
        dilution = 2.0 * c5 if len(panel) >= 6 else 0.0
        return np.full(samples, (base - dilution) / samples)

    syn = B.make_component(44708, founders=8, blocks=2, sites=6, samples=samples)
    ws = B.workspace(syn)
    gate = founder_gate(
        syn.panels,
        syn.genetic_map,
        ws.evidence,
        np.arange(int(ws.offsets[-1]), dtype=np.int64),
        reset_rate=RefinementParameters().reset_rate,
        map_probability_floor=RefinementParameters().map_probability_floor,
        leaves=ws.leaves,
    )
    # On K=6, bound_skips returns False and prescreen adds row 0 (outside the top-2 F0 screen_cap).
    monkeypatch.setattr(gate, "prescreen_panel", lambda rows, thr: {0: -1.0} if len(rows) == 6 else {})
    monkeypatch.setattr(gate, "panel_evidence", lambda rows: np.array([-1.0 if i == 0 else 1e4 for i in range(len(rows))]))
    monkeypatch.setattr(gate, "admits", lambda rows, f, dec, thr, alt=None: len(rows) <= 5)

    eng = _StubEngine(diluted_score, samples=samples, blocks=2, rows_per_block=8, screen_cap=2, gallop_start=2)
    count.count_pass(eng, geom, X8, cost, rule, B.team(1), ("t2-66-pc", 1), gate=gate, record_hidden_failures=False)
    k5_calls = [(lbl, pk) for lbl, pk in eng.converge_calls if len(pk) == 5]
    k5_guard_pks = {pk for lbl, pk in k5_calls if ".guard.del" in lbl}
    k5_step1_pks = {pk for lbl, pk in k5_calls if ".guard." not in lbl}
    assert k5_guard_pks and k5_step1_pks
    # None of the guard-fitted K=5 panels may be refitted by the subsequent step-1 deletion_round!
    assert k5_guard_pks.isdisjoint(k5_step1_pks)


# ---------------------------------------------------------------------------------------------- LINEAR-RAM
def _ref_dual_boundary_savings(row_off, f1, f_hom, b1, b_hom, c_cross, target, n_iter):
    n_bounds = len(row_off) - 2
    samples = c_cross.shape[1]
    savings = np.zeros(n_bounds, np.float64)
    best_tau = np.zeros((n_bounds, samples), np.float64)
    for b in range(n_bounds):
        ra0, ra1, rb1 = int(row_off[b]), int(row_off[b + 1]), int(row_off[b + 2])
        ra, rb = ra1 - ra0, rb1 - ra1
        n_edges = ra * rb
        if n_edges <= target or samples == 0:
            continue
        cs = c_cross[b]
        w_e = np.maximum(0.0, 0.5 * (f1[ra0:ra1, None, :] + b1[None, ra1:rb1, :]) + cs[None, None, :]).reshape(n_edges, samples).T
        hom_e = np.maximum(0.0, f_hom[ra0:ra1, None, :] + b_hom[None, ra1:rb1, :] + 2.0 * cs[None, None, :]).reshape(n_edges, samples).T
        tau = np.zeros(samples, np.float64)
        best_val = 0.0
        for it in range(n_iter):
            tot_e = np.zeros(n_edges, np.float64)
            base_sum = 0.0
            for s in range(samples):
                t_s = tau[s]
                t2 = 2.0 * t_s
                base_sum += -2.0 * cs[s] + t2
                for e_idx in range(n_edges):
                    ex1 = w_e[s, e_idx] - t_s
                    ex2 = hom_e[s, e_idx] - t2
                    ex = ex1 if ex1 > ex2 else ex2
                    if ex > 0.0:
                        tot_e[e_idx] += ex
            top_idx = np.full(target, -1, np.int64)
            top_val = np.full(target, -1.0, np.float64)
            for e_idx in range(n_edges):
                val = tot_e[e_idx]
                if val > top_val[target - 1]:
                    pos = target - 1
                    while pos > 0 and val > top_val[pos - 1]:
                        top_val[pos] = top_val[pos - 1]
                        top_idx[pos] = top_idx[pos - 1]
                        pos -= 1
                    top_val[pos] = val
                    top_idx[pos] = e_idx
            cur_val = base_sum + sum(top_val[k_i] for k_i in range(target) if top_idx[k_i] >= 0)
            if cur_val < best_val:
                best_val = cur_val
                best_tau[b] = tau
            step = 1.5 / (1.0 + 0.15 * it)
            for s in range(samples):
                t_s = tau[s]
                t2 = 2.0 * t_s
                grad = 2.0
                for k_i in range(target):
                    e_idx = int(top_idx[k_i])
                    if e_idx < 0:
                        continue
                    ex1 = w_e[s, e_idx] - t_s
                    ex2 = hom_e[s, e_idx] - t2
                    if ex2 > 0.0 and ex2 > ex1:
                        grad -= 2.0
                    elif ex1 > 0.0:
                        grad -= 1.0
                nt = t_s - step * grad
                tau[s] = nt if nt > 0.0 else 0.0
        savings[b] = best_val
    return savings, best_tau


def test_linear_ram_family_scores_score_bytes_dual_boundary_and_work_limit(monkeypatch):
    # (a) _dual_boundary_savings bitwise parity across shapes, sample counts, and iteration counts.
    rng = np.random.default_rng(44709)
    for counts_r in ([2, 2, 5, 1, 6, 4], [1, 1, 1]):
        row_off = np.array([0, *np.cumsum(counts_r)], np.int64)
        tot_r = int(row_off[-1])
        for n_samp in (0, 1, 7):
            f1 = rng.normal(-1.0, 2.0, size=(tot_r, n_samp))
            fh = rng.normal(-2.0, 2.5, size=(tot_r, n_samp))
            b1 = rng.normal(-1.0, 2.0, size=(tot_r, n_samp))
            bh = rng.normal(-2.0, 2.5, size=(tot_r, n_samp))
            cc = rng.uniform(0.0, 5.0, size=(len(counts_r) - 1, n_samp))
            for n_iter in (0, 1, 12):
                ref_s, ref_t = _ref_dual_boundary_savings(row_off, f1, fh, b1, bh, cc, 3, n_iter)
                got_s, got_t = count._dual_boundary_savings(row_off, f1, fh, b1, bh, cc, 3, n_iter)
                # Bit-identical by construction: identical reduction order and scalar arithmetic.
                assert_array_equal(got_s, ref_s)
                assert_array_equal(got_t, ref_t)

    # (b) _score_bytes includes streaming window_bytes() and handles resident / stub windows.
    ws_stub = SimpleNamespace(offsets=np.array([0, 100], np.int64), samples=10, windows=SimpleNamespace())
    ws_res = SimpleNamespace(offsets=np.array([0, 100], np.int64), samples=10, windows=SimpleNamespace(window_bytes=lambda: 0))
    ws_stm = SimpleNamespace(offsets=np.array([0, 100], np.int64), samples=10, windows=SimpleNamespace(window_bytes=lambda: 123456))
    base_b = count._score_bytes(SimpleNamespace(workspace=ws_stub), 4)
    assert count._score_bytes(SimpleNamespace(workspace=ws_res), 4) == base_b
    assert count._score_bytes(SimpleNamespace(workspace=ws_stm), 4) == base_b + 123456

    # (c) _family_scores passes 32-byte bytes digests (not PanelKey tuples) to ledger.remember_score.
    syn = B.make_component(44710, founders=3, blocks=2, sites=4, samples=5, extra_rows=2)
    eng = SweepEngine(B.workspace(syn), None, RefinementParameters(polish=False), None)
    seen_keys: list = []
    orig_rem = eng.ledger.remember_score

    def spy_rem(key, vec):
        seen_keys.append(key)
        return orig_rem(key, vec)

    monkeypatch.setattr(eng.ledger, "remember_score", spy_rem)
    choices = ((2, 0), (1,), (0, 1), (0,), (1,), (2,))
    res_fam = count._family_scores(eng, choices, (3, 2), B.team(1))
    assert res_fam is not None and len(res_fam) == 4
    assert len(seen_keys) == 4 and all(isinstance(k, bytes) and len(k) == 32 for k in seen_keys)

    # (d) WindowWorkState compact interning, exact row-order preservation, and post-bound pruning.
    st = WindowWorkState(source_start=0)
    p_base = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], np.int64)
    p_reord = p_base[[2, 1, 0]].copy()
    st.bind_fit(0, "start", p_base, "fit", "nom")
    st.bind_fit(0, "start", p_base.copy(), "fit", "nom")  # identical rebind is allowed
    with pytest.raises(InvariantError):
        st.bind_fit(0, "start", p_reord, "fit", "nom")  # different row order is distinct
    st.bind_fit(1, "dup", p_base, "fit", "nom")
    assert len(st._panels) == 1
    assert len(st._row_pool) == 3
    for d in range(3):
        st.bind_fit(2 + d, f"del{d}", np.delete(p_base, d, axis=0), "fit", "nom")
    assert len(st._row_pool) == 3  # all 3 deletion starts reuse the exact same 3 interned rows
    # Wide integer dtypes (int16, int32, int64) round-trip losslessly without mutating caller's writable array.
    p_wide = np.array([[1000, -1000, 5], [100_000, -100_000, 0], [1 << 40, -(1 << 40), 7]], np.int64)
    st.bind_fit(10, "wide", p_wide, "fit", None)
    assert p_wide.flags.writeable
    assert st._fits[10].input_panel == tuple(tuple(int(x) for x in row) for row in p_wide)
    assert 0 in st._fits and True not in st._fits and "0" not in st._fits and len(st._fits) == 6

    # Trigger WindowWorkLimit at fit ordinal 1 -> prunes fit bindings > 1 and their unreferenced rows.
    ords = st.bind((1, 0, 0), [0])
    diag = {
        "status": "work_limit",
        "account_scope": "template",
        "work_limit": True,
        "work_phase": 0,
        "work_retries": 0,
        "work_discarded": 1,
        "work_budget": 10,
        "work_used": 10,
        "phase_work": (10,),
        "work_quantum": 1,
        "work_used_units": 10,
        "phase_work_units": (10,),
        "work_coefficient": 1,
        "work_shape": {"samples": 2, "units": 1, "bins": 1, "founders": 3, "alphabet": 2, "height": 1},
    }
    with pytest.raises(WindowWorkLimit):
        st.finish_bound(ords[0], [(0, None, diag)], p_base, "fine", [(0, 1)], [2], None, False)
    assert set(st._fits) == {0, 1}
    assert len(st._panels) == 1 and len(st._row_pool) == 3
    stop = st.stop_record()
    assert stop is not None and stop.first == WindowOrdinal(1, 0, 0, 0)
    assert [b.ordinal for b in stop.fits] == [0, 1]
    assert stop.fits[0].input_panel == ((0, 1, 2), (3, 4, 5), (6, 7, 8))
    # Binding a fit strictly after stop.fit is ignored without growing _panels/_row_pool.
    st.bind_fit(20, "after", p_wide, "fit", None)
    assert 20 not in st._fits and len(st._row_pool) == 3


# ---------------------------------------------------------------------------------------------- overloads
def test_all_edited_modules_zero_undeclared_overloads():
    _assert_zero_undeclared_overloads(guard, gains, count, window, objective)
