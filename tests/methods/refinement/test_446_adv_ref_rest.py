"""Focused regression tests for ADV_REF_REST.md (7 P1s, clean P2s, and combinations_capped)."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly.refinement.component_workspace import alphabet_row_limit, frozen
from haplotype_reconstruction.science.assembly import exchange
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule.criterion import founder_code
from haplotype_reconstruction.science.assembly.count_rule.geometry import RowGeometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.exchange import ACCEPTANCE_GAIN_FLOOR
from haplotype_reconstruction.science.assembly.refinement import (
    cache,
    count,
    ledger,
    objective,
    proposals,
    run,
)
from haplotype_reconstruction.science.assembly.refinement.fit import SweepEngine
from haplotype_reconstruction.science.assembly.refinement.objective import selected_alleles, unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    DOMINANCE_CACHE_BYTES,
    HYBRID_FRONTIER,
    RefinementParameters,
)
from tests.methods.refinement import _builders as B
from tests.methods.refinement.test_446_k3_ref2 import _build_window_fixture
from tests.methods.refinement.test_446_k3_refinement import (
    _StubEngine,
    _disable_option_bounds,
    _make_panels,
)

pytestmark = pytest.mark.method_unit("rc09", "rc11", "rc12", "rs05", "rs06")

_RTOL = 1e-9
_ATOL = 1e-10


class _MemRecords:
    """In-memory persistent-record stand-in for checkpoint resume tests."""

    def __init__(self) -> None:
        self.data: dict[str, object] = {}

    def load(self, name: str):
        val = self.data.get(name)
        return None if val is None else copy.deepcopy(val)

    def save(self, name: str, payload) -> None:
        self.data[name] = copy.deepcopy(payload)


def _assert_module_overloads_clean(*modules) -> None:
    names = {m.__name__ for m in modules}
    for decl in declarations():
        if decl.module in names and decl.overloads:
            extra = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not extra, f"{decl.module}.{decl.function} compiled undeclared overloads: {extra}"


# ---------------------------------------------------------------------------------------------- P1 #1 & P2 #8 (carriers)
def test_p1_1_exact_local_multi_chunk_parity_single_bwd_and_unsorted_carriers(monkeypatch):
    rng = np.random.default_rng(446101)
    k, s, sites = 6, 18, 260
    haps = rng.choice(np.array([-3, -2, 0, 1], np.int16), size=(k, sites))
    haps_called = np.ascontiguousarray(np.where(haps >= 0, haps, -1), np.int8)
    ev = rng.lognormal(0.0, 0.9, size=(s, sites, 3)).astype(np.float32)
    kept = frozen(rng.random(sites) > 0.1, np.bool_)
    # Include all-uninformative and single-informative samples.
    ev[0] = 1.0
    ev[1, 1:] = 1.0
    ev[2, :-1] = 1.0
    ev[rng.random((s, sites)) < 0.25] = 1.0
    haz = frozen(np.r_[0.0, rng.uniform(0.0, 0.2, size=sites - 1)], np.float64)
    ev_ro = frozen(ev, np.float32)

    # Mix short, boundary-crossing, and long runs across unsorted founders/starts, sharing bins so bins split.
    spans = [(0, 4), (1, 3), (2, 10), (3, 18), (5, 190), (20, 22), (20, 25), (45, 52), (100, 105), (100, 260), (240, 260)]
    raw_jobs = []
    non_copy = []
    for idx, (left, right) in enumerate(spans):
        v, u, w = idx % k, (idx + 1) % k, (idx + 2) % k
        carriers_sorted = sorted(rng.choice(s, size=6, replace=False).tolist())
        ci = len(non_copy)
        non_copy.append(dict(v=v, u=u, w=w, start=left, stop=right, carriers=carriers_sorted, extended=False))
        raw_jobs.append((v, u, w, left, right, [ci]))
    # Duplicate bin jobs with a second founder so max_jobs=2 splits individual bins cleanly.
    for left in (2, 3, 4, 21, 22, 23):
        ci = len(non_copy)
        non_copy.append(dict(v=5, u=0, w=1, start=left, stop=left + 3, carriers=[0, 2, 5, 7, 11, 15], extended=False))
        raw_jobs.append((5, 0, 1, left, left + 3, [ci]))
    perm = rng.permutation(len(raw_jobs)).tolist()
    shuffled_jobs = [raw_jobs[i] for i in perm]

    def _run_once(delta_bytes: int, cands_in, jobs_in):
        monkeypatch.setattr(exchange, "_EXCHANGE_DELTA_BATCH_BYTES", delta_bytes)
        cands = [dict(c) for c in cands_in]
        rec = dict(scored=0, passing=0)
        out = exchange._score_exchange_exact_local(
            haps, haps_called, ev_ro, kept, haz, jobs_in, cands, -500.0, float(ACCEPTANCE_GAIN_FLOOR), rec
        )
        return cands, rec, out

    ref_cands, ref_rec, _ = _run_once(64 << 20, non_copy, raw_jobs)

    # Count samples evaluated in _bwd_exchange_checkpoints under tiny delta cap (many chunks, including split bins).
    bwd_samples = [0]
    chunk_calls = [0]
    orig_bwd = exchange._bwd_exchange_checkpoints
    orig_score = exchange._score_exchange_jobs_batch

    def spy_bwd(*args):
        bwd_samples[0] += int(args[7]) - int(args[6])
        return orig_bwd(*args)

    def spy_score(*args):
        chunk_calls[0] += 1
        return orig_score(*args)

    monkeypatch.setattr(exchange, "_bwd_exchange_checkpoints", spy_bwd)
    monkeypatch.setattr(exchange, "_score_exchange_jobs_batch", spy_score)

    # Also reverse/shuffle carriers on every candidate (P2 #8).
    unsorted_cands = []
    for c in non_copy:
        cu = dict(c)
        cu["carriers"] = list(reversed(c["carriers"]))
        unsorted_cands.append(cu)

    for cap in (16, 32, 64):
        bwd_samples[0] = 0
        chunk_calls[0] = 0
        got_cands, got_rec, _ = _run_once(cap, unsorted_cands, shuffled_jobs)
        assert got_rec == ref_rec
        assert bwd_samples[0] == s, f"expected 1 backward sweep per sample ({s}), got {bwd_samples[0]} (cap={cap})"
        assert chunk_calls[0] > 4
        for gc, rc in zip(got_cands, ref_cands, strict=True):
            # Floating-point summation across chunked sample batches agrees well within tolerance.
            assert_allclose([gc["gain"], gc["gain_without_top"]], [rc["gain"], rc["gain_without_top"]], rtol=_RTOL, atol=_ATOL)
            assert ("carrier_backed_gain" in gc) == ("carrier_backed_gain" in rc)
            if "carrier_backed_gain" in rc:
                assert_allclose(
                    [gc["carrier_backed_gain"], gc["carrier_residual"]],
                    [rc["carrier_backed_gain"], rc["carrier_residual"]],
                    rtol=_RTOL,
                    atol=_ATOL,
                )

    # Verify max_jobs alignment with _EXCHANGE_DELTA_BATCH_BYTES (64 MiB) keeps s_batch >= workers at 76 threads.
    monkeypatch.undo()
    workers = 76
    delta_cap = exchange._EXCHANGE_DELTA_BATCH_BYTES
    max_jobs = max(1, delta_cap // max(1, 8 * workers))
    s_batch = min(200, max(1, delta_cap // max(1, 8 * max_jobs)))
    assert s_batch >= workers


# ---------------------------------------------------------------------------------------------- P1 #2 & P1 #3
def test_p1_2_and_p1_3_overshoot_guard_dilution_reuse_unmixed_record_and_flags(monkeypatch):
    samples = 20
    _disable_option_bounds(monkeypatch, samples)
    k0 = 8
    panels = _make_panels(blocks=2, rows_per_block=k0, sites=6, seed=446102)
    geom = RowGeometry.from_panels(panels)
    cost = founder_code([k0, k0])
    rule = CountRuleParameters(bootstrap_resamples=32, shadow_combinations=8)
    c5 = float(cost.at(5, include_start=False).threshold)
    # Construct switch-cost dilution: F(6) - F(4) < 0 < C_5 (so the old F(6) - F(4) + norm_adj > C_5 gate
    # skipped the guard!), yet F(5) - F(4) = 1.6 * C_5 > C_5, so founder #4 MUST survive!
    true5 = {(i, i) for i in range(5)}
    true4 = {(i, i) for i in range(4)}
    weak = (4, 4)
    extras = [(i, (i + 1) % 5) for i in range(3)]
    X = np.array([(i, i) for i in range(5)] + extras, dtype=np.int64)

    def diluted_score(panel):
        present = {tie_rules.path_key(r) for r in panel}
        base = 5000.0 * len(present & true4) + (1.6 * c5 if weak in present else 0.0)
        # Simulate extra switch-cost penalty at K >= 6 (M * (c(K) - c(5)) = 2.0 * C_5) even with unused rows.
        dilution = 2.0 * c5 if len(panel) >= 6 else 0.0
        return np.full(samples, (base - dilution) / samples)

    eng = _StubEngine(diluted_score, samples=samples, blocks=2, rows_per_block=k0, screen_cap=6, gallop_start=2)
    res = count.count_pass(eng, geom, X, cost, rule, B.team(1), ("dilution-guard", 1), record_hidden_failures=False)
    assert len(res.rows) == 5
    assert {tie_rules.path_key(r) for r in res.rows} == true5

    guarded_decs = [
        d for d in res.decisions if any(sa.get("overshoot_guarded") for sa in (d.shadow_alternatives or ()))
    ]
    assert guarded_decs, "Expected unconditional overshoot guard to catch diluted 6 -> 4 jump"
    gd = guarded_decs[0]
    assert gd.accept_larger is True
    assert gd.criterion is not None
    # P1 #3: criterion must be unmixed g_dec (target + 1 = 5), not a hybrid with K = 6.
    assert gd.criterion["founders"] == 5
    assert gd.criterion["accept_larger"] is True
    assert gd.criterion["total"]["passes"] is True
    assert gd.criterion["sequence"]["passes"] is True
    assert_allclose(gd.criterion["margin"], gd.margin, rtol=_RTOL, atol=_ATOL)
    sa = next(item for item in gd.shadow_alternatives if item.get("overshoot_guarded"))
    assert sa["guard_founders"] == 5
    assert sa["guard_decision"] == gd.criterion
    assert sa["batch_decision"]["founders"] == gd.founders == 6
    assert sa["batch_decision"]["accept_larger"] is False

    # P1 #2 reuse: binary search probing target = 5 from X_6 reuses the guard probe batch (no second r*.del{d} batch).
    guard_del_labels = {lbl.split(".guard.del")[1] for lbl, _ in eng.converge_calls if ".guard.del" in lbl and "_" not in lbl.split(".guard.del")[1]}
    r_k5_labels = [lbl for lbl, arr in eng.converge_calls if len(arr) == 5 and ".guard." not in lbl]
    assert guard_del_labels and not r_k5_labels, f"Expected step-1 K=5 probe to reuse guard fits, got {r_k5_labels}"

    # P1 #3 / T2-58: overshoot guard resets superseded K -> target ambiguity/prior/unresolved_panels
    # so a multi-panel family cannot leak into CountPass.unresolved_alternatives.
    orig_shadow_flags = count._shadow_flags

    def inject_shadow_flag(flags, details, refits, X_cur):
        out = orig_shadow_flags(flags, details, refits, X_cur)
        if len(X_cur) == 6 and len(refits[0].rows) == 4:
            return dict(
                out,
                ambiguous_k=True,
                prior="test_prior",
                unresolved_panels=(tie_rules.panel_key(refits[0].rows), tie_rules.panel_key(X_cur)),
            )
        return out

    monkeypatch.setattr(count, "_shadow_flags", inject_shadow_flag)
    eng2 = _StubEngine(diluted_score, samples=samples, blocks=2, rows_per_block=k0, screen_cap=6, gallop_start=2)
    res2 = count.count_pass(eng2, geom, X, cost, rule, B.team(1), ("dilution-flags", 2), record_hidden_failures=False)
    gd2 = next(d for d in res2.decisions if any(sa.get("overshoot_guarded") for sa in (d.shadow_alternatives or ())))
    assert gd2.ambiguous_k is False
    assert gd2.ambiguous is False
    assert gd2.prior is None
    assert gd2.unresolved_panels == ()
    assert gd2.alternatives == ()
    assert res2.ambiguous is False
    assert all(fam.get("source_count_key") is not None for fam in res2.unresolved_alternatives)
    assert all(fam.get("source_decision") != gd2.round for fam in res2.unresolved_alternatives)
    assert all(fam.get("status") != "ambiguous_k" for fam in res2.unresolved_alternatives)
    # Also verify tie_decisions stays on the K -> target scale (guard outcome attached separately, never mixed).
    def tie_score(panel):
        present = {tie_rules.path_key(r) for r in panel}
        base = 5000.0 * min(4, len(present & true4)) if len(panel) != 4 else 20000.0
        if weak in present and len(panel) >= 5:
            base += 1.6 * c5
        dilution = 2.0 * c5 if len(panel) >= 6 else 0.0
        return np.full(samples, (base - dilution) / samples)

    eng3 = _StubEngine(tie_score, samples=samples, blocks=2, rows_per_block=k0, screen_cap=6, gallop_start=2)
    res3 = count.count_pass(eng3, geom, X, cost, rule, B.team(1), ("dilution-ties", 3), record_hidden_failures=False)
    gd3 = next(d for d in res3.decisions if any(sa.get("overshoot_guarded") for sa in (d.shadow_alternatives or ())))
    assert gd3.tie_decisions is not None and len(gd3.tie_decisions) >= 2
    sel_tie = next(t for t in gd3.tie_decisions if t["candidate"] == gd3.selected)
    assert sel_tie["accept_larger"] is False
    assert sel_tie["overshoot_guarded"] is True
    assert sel_tie["guard_founders"] == 5
    assert sel_tie["guard_accept_larger"] is True
    assert_allclose(sel_tie["guard_margin"], gd3.margin, rtol=_RTOL, atol=_ATOL)
    assert gd3.tie_decisions_agree == (len({t["accept_larger"] for t in gd3.tie_decisions}) == 1)


# ---------------------------------------------------------------------------------------------- P1 #4
def test_p1_4_r3b_exit_refits_capped_final_and_probes_direct_step1(monkeypatch):
    samples = 16
    _disable_option_bounds(monkeypatch, samples)
    k0 = 10
    panels = _make_panels(blocks=2, rows_per_block=k0, sites=6, seed=446104)
    geom = RowGeometry.from_panels(panels)
    cost = founder_code([k0, k0])
    rule = CountRuleParameters(bootstrap_resamples=32, shadow_combinations=8)
    team = B.team(1)

    # (a) Last accepted drop is step >= 2 (8 -> 4 via gallop): exact.k4 must run with fixing_probe_cap=0,
    #     and if the exact refit changes X_4, final uses the exact panel.
    true4 = {(i, i) for i in range(4)}
    X10 = np.array([(i, i) for i in range(k0)], dtype=np.int64)

    def score_a(panel):
        present = {tie_rules.path_key(r) for r in panel}
        return np.full(samples, (4000.0 * len(present & true4)) / samples)

    eng_a = _StubEngine(score_a, samples=samples, blocks=2, rows_per_block=k0, screen_cap=3, gallop_start=2)
    eng_a._supports_fixing_probe_cap = True
    calls_a: list[tuple[str, int, int]] = []
    orig_conv = eng_a.converge

    def rec_conv(start_arr, label, bud, polish=False, *, ordinal=None, fixing_probe_cap=0):
        calls_a.append((str(label), len(start_arr), int(fixing_probe_cap)))
        return orig_conv(start_arr, label, bud, ordinal=ordinal)

    eng_a.converge = rec_conv
    res_a = count.count_pass(eng_a, geom, X10, cost, rule, team, ("p1-4a", 1), record_hidden_failures=False)
    assert len(res_a.rows) == 4
    # D07-02: step >= 2 gallop probes already run with exact fixing_probe_cap=0, so no degraded
    # capped fit is produced and no trailing exact.k4 cleanup refit is needed.
    assert calls_a and all(cap == 0 for _, _, cap in calls_a)

    # Also verify _SteppedReplay runs multi-drop replay steps with exact fixing_probe_cap=0.
    eng_rep = _StubEngine(score_a, samples=samples, blocks=2, rows_per_block=k0)
    eng_rep._supports_fixing_probe_cap = True
    rep_calls: list[tuple[str, int]] = []
    orig_rep = eng_rep.converge

    def rec_rep(start_arr, label, bud, polish=False, *, ordinal=None, fixing_probe_cap=0):
        rep_calls.append((str(label), int(fixing_probe_cap)))
        return orig_rep(start_arr, label, bud, ordinal=ordinal)

    eng_rep.converge = rec_rep
    ref0 = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5]], dtype=np.int64)
    alt0 = ref0.copy()
    alt0[0, 0] = 9
    ref4 = np.delete(ref0, (4, 5), axis=0)
    path = count._DeletionPath(start=ref0, steps=[("r2", (4, 5), ref4)])
    dummy = count.CountPass(
        rows=ref4, scores=np.zeros(samples), F=0.0, founders_before=6, fits=(), decisions=(),
        final_fit="r2.del4_5", weak_junctions=(), ambiguous=False,
    )
    replayed = count._SteppedReplay(eng_rep, alt0, path).finish(dummy, team)
    assert replayed is not None and replayed is not count._MERGED
    assert ("r2.del3_4", 0) in rep_calls
    assert all(cap == 0 for _, cap in rep_calls)

    # (b) lo=6 set by rejecting multi-step 8 -> 6 (because batch refit from K=8 is trapped in a suboptimal panel
    #     that drops a true founder), then 8 -> 7 succeeds, and direct 7 -> 6 MUST be probed and succeed!
    true6 = {(i, i) for i in range(6)}
    bad6 = np.array([(i, i) for i in range(5)] + [(9, 9)], dtype=np.int64)

    def score_b(panel):
        present = {tie_rules.path_key(r) for r in panel}
        return np.full(samples, (4000.0 * len(present & true6)) / samples)

    eng_b = _StubEngine(score_b, samples=samples, blocks=2, rows_per_block=k0, screen_cap=6, gallop_start=2)
    orig_conv_b = eng_b.converge

    def trap_batch_6(start_arr, label, bud, polish=False, *, ordinal=None, fixing_probe_cap=0):
        if len(start_arr) == 6 and ".del" in str(label) and "_" in str(label).split(".del")[-1]:
            return orig_conv_b(bad6, label, bud, ordinal=ordinal)
        return orig_conv_b(start_arr, label, bud, ordinal=ordinal)

    eng_b.converge = trap_batch_6
    res_b = count.count_pass(eng_b, geom, X10, cost, rule, team, ("p1-4b", 2), record_hidden_failures=False)
    assert len(res_b.rows) == 6
    assert {tie_rules.path_key(r) for r in res_b.rows} == true6
    # Confirm 8 -> 6 was rejected, 8 -> 7 accepted, then direct 7 -> 6 accepted.
    assert any(d.founders == 7 and not d.accept_larger for d in res_b.decisions)


# ---------------------------------------------------------------------------------------------- P1 #5 & P2 #14
@pytest.mark.parametrize("bin_counts", [[1, 1, 1, 1], [1, 3, 2, 1]])
def test_p1_5_stream_dom_slices_child_debits_and_matches_cached(bin_counts: list[int]):
    k, r, samples = 4, 5, 5
    em, _arrays, cols, sizes, start, end, penalty = _build_window_fixture(
        44620 + sum(bin_counts), k, r, bin_counts, samples, penalty=1.4
    )
    first, second = unordered_pairs(k)
    st_n, st_c = proposals._closed_start(start, penalty)
    en_c = proposals._closed_end(end, penalty)
    offs = np.zeros(len(bin_counts) + 1, dtype=np.int64)
    offs[1:] = np.cumsum(sizes)
    cands = np.concatenate([np.arange(r, dtype=np.int64) for _ in bin_counts])
    tabs = List()
    for u in range(len(bin_counts)):
        tabs.append(proposals._state_tables(em[u], cols[u], first, second))
    fz, bg = proposals._focal_layout(0, first, second)
    prefs, suffs, segs = List(), List(), List()
    for u in range(len(bin_counts)):
        pr, su, sg = proposals._unit_tables(*tabs[u], 0, bg)
        prefs.append(pr)
        suffs.append(su)
        segs.append(sg)
    upper = proposals.window_box(em, cols, cands, offs, 0, first, second, penalty, en_c, fz, bg, prefs, suffs, segs)
    inc = np.ascontiguousarray(cols[:, 0])
    lower = float(proposals.path_value(em, cols, 0, inc, first, second, penalty, st_n, st_c, en_c)) - 0.5

    def _run(store_limit: int, dom_bytes: int):
        work = proposals._new_work(10**12, samples, len(bin_counts), k, r, max(bin_counts), HYBRID_FRONTIER)
        res = proposals._window_dp_core(
            em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
            upper, lower, 0.0, 1e-6, HYBRID_FRONTIER, store_limit, fz, bg, prefs, suffs, segs, work,
            np.int64(dom_bytes),
        )
        return res, work

    (st_ref, val_ref, path_ref, _, _), _ = _run(1024, DOMINANCE_CACHE_BYTES)
    # Single-tile streaming (dom_bytes large enough for s_tile == samples, too small for full F*(F+b)*N).
    c_bins = max(bin_counts) - 1 if max(bin_counts) > 1 else 0
    single_tile_bytes = 8 * (c_bins + 2) * samples
    (_, val_st_t, path_st_t, _, _), work_store = _run(1024, single_tile_bytes)
    (_, val_st_f, path_st_f, _, _), work_nostore_1 = _run(1, single_tile_bytes)
    # Multi-tile (s_tile = 1, 6 tiles).
    (_, val_mt_f, path_mt_f, _, _), work_nostore_6 = _run(1, 8 * (c_bins + 2))
    assert st_ref == proposals.OK
    assert_allclose(val_st_t, val_ref, rtol=_RTOL, atol=_ATOL)
    assert_allclose(val_st_f, val_ref, rtol=_RTOL, atol=_ATOL)
    assert_allclose(val_mt_f, val_ref, rtol=_RTOL, atol=_ATOL)
    assert_array_equal(path_st_t, path_ref)
    assert_array_equal(path_st_f, path_ref)
    assert_array_equal(path_mt_f, path_ref)
    # Phase-7 work slot (index 4 + 7 = 11) must debit _child when store=False, and 6 tiles must NOT be 6x 1 tile.
    p7_store = int(work_store[4 + 7])
    p7_ns1 = int(work_nostore_1[4 + 7])
    p7_ns6 = int(work_nostore_6[4 + 7])
    assert p7_ns1 > p7_store
    assert p7_ns6 <= 2 * p7_ns1 + 128


def test_p2_14_template_bytes_caps_bins_under_dominance_cache():
    syn = B.make_component(446114, founders=4, blocks=4, sites=8, samples=4)
    ws = B.workspace(syn)
    solver = SweepEngine(ws, None, RefinementParameters(polish=False), None).windows
    # Replace first template's array with a 5-bin dummy shape and compare template_bytes at huge N.
    orig_arr = solver.arrays[0]
    solver.arrays = [np.zeros((orig_arr.shape[0], orig_arr.shape[1], 5), np.float64), *solver.arrays[1:]]
    idx = next(i for i, (kind, a, c) in enumerate(solver.templates) if kind == "fine" and a == 0)
    # With bins=5 vs bins=100 at N=10_000_000, the dominance-cache term stays capped at DOMINANCE_CACHE_BYTES.
    n_big = 10_000_000
    kind, a, c = solver.templates[idx]
    b5 = solver.template_bytes(kind, a, c, n_big, 4)
    # Subtract the non-dominance terms (exact formula check for bins=5).
    states = 4 * 5 // 2
    unit_bins = [int(arr.shape[2]) for arr in solver.arrays[a:c]]
    bins, total_bins = max(unit_bins), sum(unit_bins)
    rows = max(solver.sizes[a:c])
    sl = proposals._store_limit(n_big, 4)
    bg_cache = min(HYBRID_FRONTIER, sl) * 8 * n_big * states
    stored_children = max(1, min(HYBRID_FRONTIER * rows, (sl * states) // max(1, 4 + bins + 1)))
    child_store = 8 * n_big * (4 + bins + 1) * stored_children
    tables = 8 * n_big * states * (4 * total_bins + 2 * len(unit_bins) + 1)
    frontier = 20 * n_big * (states + 4 + bins + 2) * HYBRID_FRONTIER + bg_cache + child_store + DOMINANCE_CACHE_BYTES
    expected = tables + frontier + proposals.seeded_search_bytes(n_big, len(unit_bins), total_bins, rows, 4)
    assert b5 == expected


# ---------------------------------------------------------------------------------------------- P1 #6
def test_p1_6_site_exchange_early_exit_no_spurious_wide_collapse(monkeypatch):
    # Repro from ADV_REF_REST #6: current = -2**20 places f_scale = 2**20 right on a power-of-two boundary.
    samples = 4
    current = -float(1 << 20)
    q = ties.quantum("refine_F", abs(current))
    # W1A D01-01 removed the 2x dyadic jump in ties.quantum; verify continuous scaling across 2**20.
    q_upper = ties.quantum("refine_F", abs(current) * (1.0 + 4e-9) + 2.0 * float(ACCEPTANCE_GAIN_FLOOR))
    assert q < q_upper < 1.0001 * q
    gains = [100.0 - m * q for m in (0.0, 0.8, 1.6, 2.4, 4.3, 6.0, 7.7, 9.4)]
    next_g = 100.0 - 3.2 * q
    all_gains = [*gains, next_g]
    panels = _make_panels(blocks=2, rows_per_block=4, sites=20, seed=446106)
    rows = np.arange(4, dtype=np.int64)[:, None].repeat(2, axis=1)
    sites = sum(p.sites for p in panels)
    kept = np.ones(sites, bool)
    ev = np.ones((samples, sites, 3), np.float32)
    haz = np.full(sites, 1e-3, np.float64)
    haz[0] = 0.0

    # Place offered trials at distinct block-0 interior sites with exact matching priced gains.
    offered = [(0, 1, 2 + 2 * i, g, g * 0.75) for i, g in enumerate(all_gains)]
    round_no = [0]

    def fake_priced(*a, **kw):
        round_no[0] += 1
        return (list(offered), 0, 0) if round_no[0] == 1 else ([], 0, 0)

    monkeypatch.setattr(exchange, "_priced_site_candidates", fake_priced)
    scored_gains: list[float] = []

    class FakeExactScorer:
        _windows = object()
        _leaves = object()

        def __init__(self, gain_for_trial: float | None = None):
            self._g = gain_for_trial

        def _normalisers(self, k, team):
            return np.zeros(samples)

        def per_sample(self, path, team):
            if self._g is None:
                return np.full(samples, current / samples)
            scored_gains.append(self._g)
            return np.full(samples, (current + self._g) / samples)

    call_idx = [-1]

    def fake_build(tp, tl):
        call_idx[0] += 1
        if call_idx[0] == 0:
            return FakeExactScorer(None)
        if call_idx[0] <= len(all_gains):
            return FakeExactScorer(all_gains[call_idx[0] - 1])
        return FakeExactScorer(all_gains[0])

    _, _, _, _, rep = exchange.site_exchange_pass(
        rows, panels, (None, None), ev, kept, haz, kept, fake_build, B.team(1)
    )
    # Must NOT break before scoring next_g = 100 - 3.2q (which lies in the true non-wide tie class at q!).
    assert rep["rounds"][0]["scored"] == len(all_gains)
    assert next_g in scored_gains[: len(all_gains)]


# ---------------------------------------------------------------------------------------------- P1 #7
def test_p1_7_stage1_chunked_enforces_alphabet_bound():
    syn = B.make_component(446107, founders=3, blocks=3, sites=4, samples=4)
    ws = B.workspace(syn)
    eng = SweepEngine(ws, None, RefinementParameters(polish=False), None)
    X = syn.component.rows.astype(np.int64).copy()
    team = B.team(2)
    fwd, bwd, *_ = eng._full_messages(X, False, team)
    idx = next(i for i, (kind, a, c) in enumerate(eng.windows.templates) if kind == "fine")
    _, a, c = eng.windows.templates[idx]
    eng.windows.sizes[a] = alphabet_row_limit(len(X)) + 5
    with pytest.raises(InputError):
        SweepEngine._stage1_chunked(eng.windows, idx, X, fwd, bwd, team=team, split=2)


# ---------------------------------------------------------------------------------------------- P2 #8, #9, #10, #17
def test_p2_8_exchange_pass_commit_after_verify_and_retries_floor_fail(monkeypatch):
    panels = _make_panels(blocks=1, rows_per_block=4, sites=20, seed=446108)
    rows = np.arange(4, dtype=np.int64)[:, None]
    ev = np.ones((4, 20, 3), np.float32)
    kept = np.ones(20, bool)
    haz = np.zeros(20, np.float64)
    c1 = dict(v=0, u=1, w=2, start=0, stop=10, carriers=[0, 1, 2, 3], extended=False)
    c2 = dict(v=0, u=1, w=3, start=0, stop=10, carriers=[0, 1, 2, 3], extended=False)
    x_row = np.zeros(10, np.int8)
    monkeypatch.setattr(exchange, "paint", lambda *a: np.zeros((4, 20), np.int16))
    monkeypatch.setattr(exchange, "locked_partners", lambda *a: np.full((4, 20), -1, np.int16))
    monkeypatch.setattr(exchange, "_is_copy_numba", lambda *a: False)
    monkeypatch.setattr(exchange, "_cap_exchange_candidates", lambda found, *a: (found, 0))
    calls_cand = [0]

    def fake_cands(*a):
        calls_cand[0] += 1
        return [dict(c1), dict(c2)] if calls_cand[0] == 1 else []

    monkeypatch.setattr(exchange, "candidates", fake_cands)

    def fake_local(haps, haps_called, evidence, kept, hazards, jobs, non_copy, current, floor, record):
        for g, c in ((20.0, non_copy[0]), (10.0, non_copy[1])):
            c.update(gain=g, gain_without_top=g * 0.75, F_before=current, F_after=current + g)
            record["scored"] += 1
            record["passing"] += 1
        return [(20.0, non_copy[0], x_row), (10.0, non_copy[1], x_row)]

    monkeypatch.setattr(exchange, "_score_exchange_exact_local", fake_local)
    monkeypatch.setattr(exchange, "shared_exchange_support", lambda delta, *a: (float(delta.sum()), float(delta.sum()), 0.0))

    # (a) Verification raises -> commit must NOT have been called.
    commits = []

    class RaisingBuilder:
        def commit(self, p, l):
            commits.append((p, l))

        def __call__(self, p, l):
            base_call = p[0].rows == 4

            class Sc:
                _windows = object()
                _leaves = object()

                def _normalisers(self, k, t):
                    return np.zeros(4)

                def per_sample(self, r, t):
                    if base_call:
                        return np.zeros(4)
                    raise RuntimeError("boom")

            return Sc()

    with pytest.raises(RuntimeError, match="boom"):
        exchange.exchange_pass(rows, panels, (None,), ev, kept, haz, RaisingBuilder(), SimpleNamespace(threads=lambda: 1))
    assert commits == []

    # (b) First candidate fails exact floor check, second passes -> skips first and commits second once.
    calls_cand[0] = 0
    verify_no = [0]

    class RetryBuilder:
        def commit(self, p, l):
            commits.append(p[0].rows)

        def __call__(self, p, l):
            base_call = p[0].rows == 4

            class Sc:
                _windows = object()
                _leaves = object()

                def _normalisers(self, k, t):
                    return np.zeros(4)

                def per_sample(self, r, t):
                    if base_call:
                        return np.zeros(4)
                    verify_no[0] += 1
                    return np.full(4, 0.0 if verify_no[0] == 1 else 2.5)

            return Sc()

    _, _, _, _, rep = exchange.exchange_pass(
        rows, panels, (None,), ev, kept, haz, RetryBuilder(), SimpleNamespace(threads=lambda: 1)
    )
    assert verify_no[0] == 2
    assert commits == [5]
    assert len(rep["accepted"]) == 1 and rep["accepted"][0]["w"] == 3

    # P2 #17: max_rounds=0 does NOT set round_cap_reached in exchange_pass or site_exchange_pass.
    _, _, _, _, rep0 = exchange.exchange_pass(
        rows, panels, (None,), ev, kept, haz, RetryBuilder(), SimpleNamespace(threads=lambda: 1), max_rounds=0
    )
    assert "round_cap_reached" not in rep0
    _, _, _, _, srep0 = exchange.site_exchange_pass(
        rows, panels, (None,), ev, kept, haz, kept, RetryBuilder(), SimpleNamespace(threads=lambda: 1), max_rounds=0
    )
    assert "round_cap_reached" not in srep0


def test_p2_9_streamed_pricer_two_level_below_64_chunks(monkeypatch):
    monkeypatch.setattr(exchange, "_BWD_CKPT_ONE_LEVEL_BYTES", 64)
    k, s, sites = 4, 4, 40
    haps_t = np.zeros((sites, k), np.int16)
    ev = np.ones((s, sites, 3), np.float32)
    kept = np.ones(sites, np.bool_)
    haz = np.full(sites, 1e-3, np.float64)
    p16 = exchange._StreamedPricer(haps_t, ev, kept, haz, np.arange(1, 33, 2, dtype=np.int64))
    assert p16._top_stride > 1
    assert len(p16._top_rows) + len(p16._sub_rows) < 16
    p4 = exchange._StreamedPricer(haps_t, ev, kept, haz, np.array([2, 4, 6, 8], dtype=np.int64))
    assert p4._top_stride == 1


def test_p2_10_cap_span_bucket_tie_key_uses_u_and_is_symmetric(monkeypatch):
    monkeypatch.setattr(exchange, "_EXCHANGE_MAX_SITES_PER_FOUNDER", 1)
    monkeypatch.setattr(exchange, "_EXCHANGE_MAX_ANCHORS_PER_RUN", 16)
    k, s, sites = 6, 4, 20
    rng = np.random.default_rng(446110)
    haps = rng.integers(0, 2, size=(k, sites), dtype=np.int8)
    # Give every candidate anchor w the exact same slice so only u / exchange row distinguishes them.
    haps[3] = haps[4] = haps[5] = np.zeros(sites, np.int8)
    haps[1, 4:16] = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1], np.int8)
    haps[2, 4:16] = np.array([1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0], np.int8)
    kept = frozen(np.ones(sites, np.bool_), np.bool_)
    states = np.zeros((s, sites), np.int16)
    # Two centered span-12 candidates (sum=24 > budget 20), identical pkey and identical w slice, differing u.
    found = [
        dict(v=0, u=1, w=3, start=4, stop=16, carriers=[0, 1], extended=False),
        dict(v=0, u=2, w=3, start=4, stop=16, carriers=[0, 1], extended=False),
    ]
    k_fwd, d_fwd = exchange._cap_exchange_candidates(found, states, haps, kept, k)
    k_rev_in, _ = exchange._cap_exchange_candidates(list(reversed(found)), states, haps, kept, k)
    k_swap, _ = exchange._cap_exchange_candidates(found, states, (1 - haps).astype(np.int8), kept, k)
    k_mirror, _ = exchange._cap_exchange_candidates(
        found, np.ascontiguousarray(states[:, ::-1]), np.ascontiguousarray(haps[:, ::-1]), kept, k
    )
    assert d_fwd == 1
    assert k_fwd[0]["u"] == k_rev_in[0]["u"] == k_swap[0]["u"] == k_mirror[0]["u"]


# ---------------------------------------------------------------------------------------------- P2 #11, #12, #13, #15, #16, #17, combinations_capped
def test_p2_11_ledger_digest_and_dict_methods():
    arr = np.array([[2, 3], [0, 1], [1, 2]], np.int64)
    unsorted_tup = ((2, 3), (0, 1), (1, 2))
    sorted_tup = ((0, 1), (1, 2), (2, 3))
    assert ledger.panel_digest(unsorted_tup) == ledger.panel_digest(sorted_tup) == ledger.panel_digest(arr)
    assert ledger.panel_digest(np.array([1, 2], np.int64)) != ledger.panel_digest(np.empty((2, 0), np.int64))
    dd = ledger._DigestDict()
    v1 = np.array([1.0])
    dd.update({unsorted_tup: v1})
    assert sorted_tup in dd and dd[arr] is v1
    cp = dd.copy()
    assert isinstance(cp, ledger._DigestDict) and sorted_tup in cp
    v2 = np.array([2.0])
    dd |= {((4, 5), (0, 1)): v2}
    assert ((0, 1), (4, 5)) in dd
    merged = cp | {((4, 5), (0, 1)): v2}
    assert isinstance(merged, ledger._DigestDict) and ((0, 1), (4, 5)) in merged


def test_p2_12_round_score_cache_uses_compact_bytes_keys():
    d1 = count._family_choices_digest((1, 1), ((0, 1),))
    d2 = count._family_choices_digest((1, 2), ((0,), (1,)))
    d3 = count._family_choices_digest((2, 1), ((0,), (1,)))
    assert len(d1) == 32 and len({d1, d2, d3}) == 3
    syn = B.make_component(446112, founders=3, blocks=2, sites=4, samples=4, extra_rows=2)
    eng = SweepEngine(B.workspace(syn), None, RefinementParameters(polish=False), None)
    rc = count._RoundScoreCache(1 << 20)
    count._family_scores(eng, ((0, 1), (0,), (1,), (1,), (2,), (2,)), (3, 2), B.team(1), score_cache=rc)
    assert rc._entries
    assert all(isinstance(k, bytes) and len(k) == 36 for k in rc._entries)


def test_p2_13_converge_separates_fixing_probe_cap_and_tied_endpoints():
    syn = B.make_component(446113, founders=3, blocks=3, sites=4, samples=4, extra_rows=2)
    ws = B.workspace(syn)
    recs = _MemRecords()
    eng = SweepEngine(ws, None, RefinementParameters(polish=False), recs)
    X = syn.component.rows.astype(np.int64).copy()
    team = B.team(1)
    f1 = eng.converge(X, "lbl", team, fixing_probe_cap=1)
    assert recs.data["lbl.done"].get("fixing_probe_cap") == 1
    f0 = eng.converge(X, "lbl", team, fixing_probe_cap=0)
    assert "fixing_probe_cap" not in recs.data["lbl.done"]
    assert len(eng.ledger.fits) == 2
    assert eng.reused_fits == 0
    assert ("lbl", tie_rules.panel_key(X), 1) in eng.ledger.fits
    assert ("lbl", tie_rules.panel_key(X)) in eng.ledger.fits
    # Resume check: reloading cap=1 from a cap=0 record does NOT reuse cap=0.
    eng2 = SweepEngine(ws, None, RefinementParameters(polish=False), recs)
    f0_res = eng2.converge(X, "lbl", team, fixing_probe_cap=0)
    assert_array_equal(f0_res.rows, f0.rows)
    f1_res = eng2.converge(X, "lbl", team, fixing_probe_cap=1)
    assert recs.data["lbl.done"].get("fixing_probe_cap") == 1
    assert_array_equal(f1_res.rows, f1.rows)
    # _count_refit_endpoints resolves 3-tuple tokens when a fixing_probe_cap=1 fit has tied_panels.
    pk = tie_rules.panel_key(X)
    tok = ("tied_cap", pk, 1)
    tied_fit = copy.deepcopy(f1)
    tied_fit = tied_fit.__class__(
        tied_fit.rows,
        tied_fit.summary.__class__(**{**vars(tied_fit.summary), "label": "tied_cap", "tied_panels": (pk, pk)}),
        tied_fit.weak_junctions,
    )
    eng.ledger.invocations["tied_cap"] = pk
    eng.ledger.invocation_tokens["tied_cap"] = tok
    eng.ledger.fits[tok] = (tied_fit,)
    origins, eps, is_fam = count._count_refit_endpoints(eng, [0], [tied_fit])
    assert is_fam and origins == [0] and len(eps) == 1


def test_p2_15_selected_alleles_accepts_readonly_panel():
    syn = B.make_component(446115, founders=3, blocks=2, sites=5, samples=4)
    ws = B.workspace(syn)
    panel_rw = np.ascontiguousarray(syn.component.rows, np.int64).copy()
    panel_ro = frozen(panel_rw.copy(), np.int64)
    assert not panel_ro.flags.writeable
    a_rw = selected_alleles(ws.leaves, ws.offsets, panel_rw)
    a_ro = selected_alleles(ws.leaves, ws.offsets, panel_ro)
    assert_array_equal(a_rw, a_ro)
    rw_leaves = List([np.array(leaf, copy=True) for leaf in ws.leaves])
    rw_offsets = np.array(ws.offsets, copy=True)
    assert_array_equal(selected_alleles(rw_leaves, rw_offsets, panel_ro), a_rw)
    _assert_module_overloads_clean(objective, exchange, proposals)


def test_p2_16_17_and_combinations_capped(monkeypatch):
    # P2 #16: clear_macro_context_cache & byte cap eviction.
    run.clear_macro_context_cache()
    assert len(run._MACRO_CONTEXT_CACHE) == 0 and run._MACRO_CONTEXT_USED == 0
    monkeypatch.setattr(run, "_MACRO_CONTEXT_CACHE_BYTES", 200)
    t1 = (SimpleNamespace(start=0, stop=2, rows=np.zeros((2, 10), np.int64)),)
    t2 = (SimpleNamespace(start=0, stop=2, rows=np.zeros((2, 10), np.int64)),)
    run._macro_context_index(t1)
    assert len(run._MACRO_CONTEXT_CACHE) == 1
    run._macro_context_index(t2)
    assert len(run._MACRO_CONTEXT_CACHE) == 1 and run._MACRO_CONTEXT_USED <= 200
    run.clear_macro_context_cache()
    assert len(run._MACRO_CONTEXT_CACHE) == 0 and run._MACRO_CONTEXT_USED == 0

    # P2 #17: WindowStore._track guards WINDOW_STORE_TRACKED_FITS <= 0.
    monkeypatch.setattr(cache, "WINDOW_STORE_TRACKED_FITS", 0)
    ws_store = cache.WindowStore(1 << 20, 1 << 20)
    ws_store._track(("lbl", ()), ("k",))
    assert len(ws_store.tracked) == 0

    # combinations_capped preserved in _unverified_shadow.
    u_true = count._unverified_shadow(dict(combinations=64, combinations_capped=True, evaluated=8), dict(kind="deletion"))
    u_false = count._unverified_shadow(dict(combinations=16, evaluated=8), dict(kind="deletion"))
    assert u_true["domain_size"] == 64 and u_true["combinations_capped"] is True
    assert u_false["domain_size"] == 16 and u_false["combinations_capped"] is False

    # P2 #17: seen_panels cache hit pops duplicate ledger.fit_scores[label].
    X = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], np.int64)
    ep = np.array([[0, 0], [1, 1], [2, 2]], np.int64)
    x_set = {tuple(r.tolist()) for r in X}
    _disable_option_bounds(monkeypatch, 6)
    eng = _StubEngine(
        lambda a: np.full(6, (5000.0 if len(a) == 4 and {tuple(r.tolist()) for r in a} == x_set else 100.0) / 6.0),
        samples=6, blocks=2, rows_per_block=4, converge_fn=lambda a: ep if len(a) == 3 else a, screen_cap=6,
    )
    inf = np.array([[0, 0, 0, 1, 1, 1], [1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 1], [1, 0, 1, 1, 0, 0]], np.int8)
    count.count_pass(
        eng, RowGeometry([inf, inf]), X, founder_code([4, 4]),
        CountRuleParameters(bootstrap_resamples=32), B.team(1), ("pop-fit-scores", 1), record_hidden_failures=False,
    )
    assert not eng.ledger.fit_scores
