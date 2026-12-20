"""Release v4.47.0 regression tests for science/assembly core fixes (I47-06).

Covers:
- ACT-14 (AUDIT-02 B1): cached ``bwd_prev`` / ``start_prev`` in ``_StreamedPricer`` eliminates repeated
  ``_prev_info_site`` scans across uninformative gaps while preserving exact pricing parity.
- ACT-15 (AUDIT-02 B2): ``fs < bin_stops[s_hi - 1]`` guard and cached ``ckpt_prev`` / ``gap_rows`` (incl. ``last_f``
  slot 0) in ``_score_exchange_jobs_batch`` eliminate ``O(L^1.5)`` gap rescans with exact parity.
- ACT-16 (AUDIT-02 B3, B4): scalar-bucketed tie-breaking before SHA-256, single ``tie_classes`` outside verification,
  memoized digests, no ``list.pop(win_idx)``, wide-class handling, and ``_EXCHANGE_MAX_VERIFY_REJECTIONS`` cap.
- ACT-55 (AUDIT-02 B5-B8): ``candidates`` empty ``sites == 0`` guard & symmetric cap (preserving 2-arg signature),
  non-exact fallback candidate limit, ``orders.path_codes`` early exit, ``FounderGate.span`` zero-copy prefix slices,
  and bounded LRU eviction on ``_step_c_cache`` and the 5 result dicts.
- ACT-58 (AUDIT-02 D1 / L-13): ``changed_blocks=`` forwarding in ``exchange_pass`` and ``site_exchange_pass``,
  preserving legacy 2-arg ``build`` / ``commit`` stubs.
- T2-26 (F-1): ``gap_refit.cavity_zipper_unmask`` fails closed to ``u_base`` with ``relapse_budget_exhausted=True``
  when the relapse loop budget is exhausted with still-relapsing cells (and forwards to ``GapRefitResult``).
- T2-27 (F-2): ``_z_seq_prescreen_kernel`` pure-tie branch rejects early-aborted reverse pass even when
  ``0.5 * (u_fwd + u_rev) <= margin_thr`` at ``thr = 10, 50, 100``.
- T2-28..33 (F-3..F-8): outer sample batching in ``_StreamedPricer`` callers, ``record["passing"]`` decrement on
  rejected winner, ``is_exact_scorer`` guard + dyadic ``_gap_hazard_cost`` parity, ``NaN``/``+inf`` ``prescreen_panel``
  cache-poisoning guard, ``working_bytes(..., samples=...)`` + ``hierarchy.costs.batch_memory_bytes``, and ``MAX_ROWS``
  validation across all founder-gate entrypoints.
"""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinSettings, JoinTask
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.assembly import exchange, orders
from haplotype_reconstruction.science.assembly.alleles import gap_refit
from haplotype_reconstruction.science.assembly.count_rule import founder_gate as fg_mod
from haplotype_reconstruction.science.assembly.count_rule.founder_gate import (
    MAX_ROWS,
    FounderGate,
    mosaic_evidence,
    mosaic_evidence_components,
    working_bytes,
)
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.hierarchy.costs import batch_memory_bytes
from haplotype_reconstruction.science.assembly.parameters import (
    GapRefitParameters,
    JoinParameters,
    LinkerParameters,
)
from haplotype_reconstruction.science.assembly.refinement.component_workspace import frozen
from haplotype_reconstruction.science.assembly.refinement.gains import pair_index
from haplotype_reconstruction.science.assembly.refinement.objective import pair_dosages, unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.window import _LOCAL_PROBE, _hazard_sum_direct, gap_cost
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from haplotype_reconstruction.stages.assembly import exchange as stage_ex
from tests.methods.refinement import _builders as RB

pytestmark = pytest.mark.method_unit("u14")

# Continuous Viterbi scores compare well above float64 ULP/reduction drift (~1e-13) and far below gain floor (~2e-3).
_RTOL = 1e-9
_ATOL = 1e-10
_MAP = ChromosomeGeneticMap("chr1", default_rate_cm_per_mb=1.0)
_FLOOR = 1e-15


def _make_panels(blocks: int, k: int, spb: int, seed: int) -> tuple[PreparedPanel, ...]:
    rng = np.random.default_rng(seed)
    out = []
    for b in range(blocks):
        inf = rng.integers(0, 2, size=(k, spb), dtype=np.int8)
        out.append(
            PreparedPanel(
                block=b,
                site_start=b * spb,
                positions=np.arange(b * spb, (b + 1) * spb, dtype=np.int64) * 100 + 10,
                kept=np.ones(spb, dtype=np.bool_),
                released=inf.copy(),
                inference=inf.copy(),
                alt_probability=inf.astype(np.float64),
                support=np.ones((k, spb), dtype=np.float64),
            )
        )
    return tuple(out)


# ---------------------------------------------------------------------------
# T2-27 (F-2), T2-31 (F-6), T2-32 (F-7), T2-33 (F-8), ACT-55 (B8): founder_gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "thr,u_fwd",
    [
        (10.0, 5.329070518200751e-15),
        (50.0, 2.1316282072803006e-14),
        (100.0, 4.263256414560601e-14),
    ],
)
def test_f2_prescreen_pure_tie_rejects_early_aborted_reverse_ulp(monkeypatch, thr: float, u_fwd: float):
    """F-2: pure_tie branch must return pruned=False when u_rev > rem even if 0.5*(u_fwd+u_rev) <= margin_thr."""
    margin_thr = thr - fg_mod._PRESCREEN_REL_MARGIN * (1.0 + abs(thr))
    limit_fwd = 2.0 * margin_thr
    rem = limit_fwd - u_fwd
    u_rev_partial = math.nextafter(rem, math.inf)
    # Confirm the exact IEEE-754 rounding window reproduces the pre-4.47 hazard.
    assert u_fwd <= limit_fwd
    assert u_rev_partial > rem
    assert 0.5 * (u_fwd + u_rev_partial) <= margin_thr

    calls: list[float] = []

    def fake_pure_pass(coded, r, alt, excl, kept_idx, seq_step_c, reverse, check_ties, z_buf):
        z_buf[:] = 1 if reverse else 0
        return not reverse

    def fake_ub(ev, cols, partial, kept_idx, coded, r, alt, z_buf, limit):
        calls.append(float(limit))
        return u_fwd if len(calls) == 1 else u_rev_partial

    monkeypatch.setattr(fg_mod, "_z_pure_pass_1d", fake_pure_pass)
    monkeypatch.setattr(fg_mod, "_prescreen_upper_bound", fake_ub)

    ev = np.ones((1, 2, 3), dtype=np.float32)
    cols = np.arange(2, dtype=np.int64)
    partial = np.zeros(2, dtype=np.bool_)
    kept_idx = np.arange(2, dtype=np.int32)
    step_c = np.zeros(2, dtype=np.float64)
    coded = np.array([[0, 1], [1, 0]], dtype=np.int16)

    pruned, u_out = fg_mod._z_seq_prescreen_kernel.py_func(
        ev, cols, partial, kept_idx, step_c, coded, 0, coded, True, margin_thr
    )
    assert pruned is False
    assert math.isfinite(u_out)
    assert len(calls) == 2

    # When the reverse pass completes strictly at or below rem (no early exit), pruning succeeds.
    calls.clear()

    def fake_ub_ok(ev, cols, partial, kept_idx, coded, r, alt, z_buf, limit):
        calls.append(float(limit))
        return u_fwd if len(calls) == 1 else rem

    monkeypatch.setattr(fg_mod, "_prescreen_upper_bound", fake_ub_ok)
    pruned_ok, _ = fg_mod._z_seq_prescreen_kernel.py_func(
        ev, cols, partial, kept_idx, step_c, coded, 0, coded, True, margin_thr
    )
    assert pruned_ok is True


def test_f6_prescreen_panel_nan_and_inf_do_not_scan_or_poison_cache(monkeypatch):
    """F-6: NaN/+inf thresholds return {} without scanning or overwriting valid _panel_prescreen entries."""
    # Row 2 equals row 0 on all sites -> strictly pruned at threshold=50.0.
    inf = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.int8)
    panel = PreparedPanel(
        0, 0, np.arange(4, dtype=np.int64) * 100 + 10, np.ones(4, dtype=np.bool_),
        inf.copy(), inf.copy(), inf.astype(np.float64), np.ones(inf.shape, dtype=np.float64),
    )
    ev = np.full((3, 4, 3), 0.2, dtype=np.float32)
    ev[:, :, 1] = 2.0
    gate = FounderGate([panel], _MAP, ev)
    rows = np.arange(3, dtype=np.int64)[:, None]

    valid = gate.prescreen_panel(rows, 50.0)
    assert 0 in valid and 2 in valid
    pkey = (rows.shape, rows.tobytes())
    saved_entry = gate._panel_prescreen[pkey]

    scan_calls = [0]
    orig_kernel = fg_mod._z_seq_prescreen_kernel

    def spy_kernel(*args, **kwargs):
        scan_calls[0] += 1
        return orig_kernel(*args, **kwargs)

    monkeypatch.setattr(fg_mod, "_z_seq_prescreen_kernel", spy_kernel)
    for bad_thr in (float("nan"), float("inf"), -1.0, float("-inf")):
        assert gate.prescreen_panel(rows, bad_thr) == {}
    assert scan_calls[0] == 0
    assert gate._panel_prescreen[pkey] is saved_entry

    # Direct kernel call with NaN fails closed to (False, +inf).
    cols, _, partial, _, offsets, leaves = gate.span(1)
    kept_idx, step_c = gate._hoisted_seq_step_c(1, 2)
    coded = gate.coded(rows, offsets, leaves)
    pruned, u_val = orig_kernel(ev, cols, partial, kept_idx, step_c, coded, 0, coded, True, float("nan"))
    assert pruned is False and math.isinf(u_val) and u_val > 0.0

    # Direct _prescreen_panel with +inf must not overwrite _panel_prescreen with a non-finite threshold.
    monkeypatch.setattr(fg_mod, "_z_seq_prescreen_kernel", orig_kernel)
    gate._prescreen_panel(rows, float("inf"))
    assert gate._panel_prescreen[pkey] is saved_entry


def test_f8_founder_gate_enforces_max_rows_across_entrypoints():
    """F-8: all founder-gate entrypoints reject > MAX_ROWS (255) panel or alternative rows."""
    panels = _make_panels(blocks=1, k=4, spb=4, seed=44708)
    ev = np.ones((2, 4, 3), dtype=np.float32)
    gate = FounderGate(panels, _MAP, ev)
    cols = np.arange(4, dtype=np.int64)
    kept = np.ones(4, dtype=np.bool_)
    partial = np.zeros(4, dtype=np.bool_)
    haz = np.full(4, 1e-3, dtype=np.float64)
    haz[0] = 0.0
    tested = np.array([0], dtype=np.int64)

    ok_coded = np.zeros((2, 4), dtype=np.int16)
    big_coded = np.zeros((MAX_ROWS + 1, 4), dtype=np.int16)
    with pytest.raises(ValueError, match="at most 255 rows"):
        mosaic_evidence_components(ev, cols, kept, partial, haz, big_coded, tested, ok_coded, False, _FLOOR, 1)
    with pytest.raises(ValueError, match="at most 255 rows"):
        mosaic_evidence_components(ev, cols, kept, partial, haz, ok_coded, tested, big_coded, False, _FLOOR, 1)
    with pytest.raises(ValueError, match="at most 255 rows"):
        mosaic_evidence(ev, cols, kept, partial, haz, ok_coded, tested, big_coded, False, _FLOOR, 1)

    ok_rows = np.zeros((2, 1), dtype=np.int64)
    big_rows = np.zeros((MAX_ROWS + 1, 1), dtype=np.int64)
    with pytest.raises(ValueError, match="at most 255 rows"):
        gate.prescreen_panel(big_rows, 10.0)
    with pytest.raises(ValueError, match="at most 255 rows"):
        gate.bound_skips(big_rows, 10.0)
    with pytest.raises(ValueError, match="at most 255 rows"):
        gate.admits(big_rows, 0, "join_birth", 10.0)
    with pytest.raises(ValueError, match="at most 255 rows"):
        gate.admits(ok_rows, 0, "join_birth", 10.0, alternative=big_rows)
    with pytest.raises(ValueError, match="at most 255 rows"):
        gate._prescreen_row(ok_rows, 0, big_rows, -1.0)
    with pytest.raises(ValueError, match="at most 255 rows"):
        gate._mosaic_evidence_components(ok_rows, tested, big_rows, False)

    # Direct kernel call also enforces MAX_ROWS.
    kept_idx = np.arange(4, dtype=np.int32)
    step_c = np.zeros(4, dtype=np.float64)
    with pytest.raises(ValueError, match="MAX_ROWS"):
        fg_mod._z_seq_prescreen_kernel(ev, cols, partial, kept_idx, step_c, ok_coded, 0, big_coded, False, 10.0)

    # Boundary MAX_ROWS (255) passes the guard on empty length.
    empty_coded = np.zeros((MAX_ROWS, 0), dtype=np.int16)
    g0, sw0 = mosaic_evidence_components(
        ev[:, :0, :], cols[:0], kept[:0], partial[:0], haz[:0], empty_coded, tested, empty_coded, False, _FLOOR, 1
    )
    assert g0.shape == (1,) and sw0.shape == (1,)


def test_f7_working_bytes_samples_and_hierarchy_costs():
    """F-7 / F5: passing samples clamps the gate LRU cache estimate on tiny spans while samples=None keeps the full
    sample-independent LRU bound (without dead Viterbi RLE cache over-booking)."""
    wb_none = working_bytes(50, 4, 1)
    assert wb_none > fg_mod._gate_cache_bytes(50, 4, None)
    wb_0 = working_bytes(50, 4, 1, samples=0)
    wb_16 = working_bytes(50, 4, 1, samples=16)
    wb_huge = working_bytes(50, 4, 1, samples=10_000_000)
    assert wb_0 < wb_16 < (4 << 20)
    assert wb_16 <= wb_huge <= wb_none
    # Monotonic in samples.
    vals = [working_bytes(500, 10, 4, samples=s) for s in (0, 1, 8, 64, 512, 10_000)]
    assert vals == sorted(vals)

    # hierarchy.costs.batch_memory_bytes passes samples so tiny tasks do not pay the flat 256 MiB RLE floor.
    panels = _make_panels(blocks=1, k=4, spb=20, seed=44707)
    comp = (FounderComponent(0, 1, np.zeros((4, 1), dtype=np.int32)),)
    settings = JoinSettings(
        LinkerParameters(), JoinParameters(tensor_budget_mb=1), CountRuleParameters(), 0.5, False, _MAP
    )
    task = JoinTask(0, comp, panels, np.arange(8, dtype=np.int64), settings)
    assert batch_memory_bytes(task, max_cores=1) < (16 << 20)


def test_b8_founder_gate_zero_copy_prefix_spans_and_bounded_lru(monkeypatch):
    """ACT-55 B8: span(b) slices the full span zero-copy; _step_c_cache and 5 result dicts are bounded LRUs."""
    panels = _make_panels(blocks=3, k=4, spb=10, seed=44755)
    ev = np.ones((2, 30, 3), dtype=np.float32)
    leaf_calls = [0]
    orig_leaf = fg_mod.coded_leaf

    def spy_leaf(*args, **kwargs):
        leaf_calls[0] += 1
        return orig_leaf(*args, **kwargs)

    monkeypatch.setattr(fg_mod, "coded_leaf", spy_leaf)
    gate = FounderGate(panels, _MAP, ev)
    s1 = gate.span(1)
    s2 = gate.span(2)
    s3 = gate.span(3)
    assert leaf_calls[0] == 3  # coded_leaf computed once per block despite 3 prefix queries
    for idx in range(5):  # columns, kept, partial, hazards, offsets
        assert np.shares_memory(s1[idx], s3[idx])
        assert np.shares_memory(s2[idx], s3[idx])
    fresh1 = FounderGate(panels[:1], _MAP, ev)
    f1 = fresh1.span(1)
    for idx in (0, 1, 2, 4):
        assert_array_equal(s1[idx], f1[idx])
    assert_allclose(s1[3], f1[3], rtol=_RTOL, atol=_ATOL)

    # _hoisted_seq_step_c slices full-span entry zero-copy and matches fresh 1-block gate.
    k1, sc1 = gate._hoisted_seq_step_c(1, 2)
    k3, sc3 = gate._hoisted_seq_step_c(3, 2)
    assert np.shares_memory(k1, k3) and np.shares_memory(sc1, sc3)
    fk1, fsc1 = fresh1._hoisted_seq_step_c(1, 2)
    assert_array_equal(k1, fk1)
    assert_allclose(sc1, fsc1, rtol=_RTOL, atol=_ATOL)
    assert gate.span(0)[0].size == 0
    with pytest.raises(ValueError, match="out of range"):
        gate.span(4)

    # _BoundedLRU enforces entry count, byte cap, oversized-item rejection, and LRU touch order.
    lru = fg_mod._BoundedLRU(max_entries=3, max_bytes=100, size_fn=lambda k, v: len(k) + len(v))
    lru[b"a"] = b"1" * 30  # 31
    lru[b"b"] = b"2" * 30  # 62
    assert lru.touch(b"a") == b"1" * 30
    lru[b"c"] = b"3" * 30  # 93
    lru[b"d"] = b"4" * 30  # evicts b (LRU) -> {a, c, d}
    assert list(lru.keys()) == [b"a", b"c", b"d"]
    assert lru.nbytes == 93
    lru[b"huge"] = b"x" * 200  # exceeds max_bytes -> ignored
    assert b"huge" not in lru
    lru.pop(b"c")
    assert lru.nbytes == 62
    lru.clear()
    assert lru.nbytes == 0 and len(lru) == 0

    for attr in ("_step_c_cache", "_panel_evidence", "_row_evidence", "_pruned_upper", "_row_pruned_upper", "_panel_prescreen"):
        assert isinstance(getattr(gate, attr), fg_mod._BoundedLRU)


# ---------------------------------------------------------------------------
# T2-26 (F-1): gap_refit relapse rollback
# ---------------------------------------------------------------------------


def test_f1_gap_refit_relapse_exhaustion_rolls_back_and_reports(monkeypatch):
    """F-1: budget exhaustion while cells still relapse reverts to u_base and sets relapse_budget_exhausted=True."""
    rng = np.random.default_rng(44726)
    k, blocks, spb = 4, 8, 6
    length = blocks * spb
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    h_inf = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    h_inf[3, spb : 7 * spb] = h_inf[2, spb : 7 * spb]
    gl = np.full((6, length, 3), 0.1, dtype=np.float64)
    gl[:, :, 1] = 0.8
    obs = np.ones((6, length), dtype=np.bool_)
    coh = np.full((6, length, 2), 0.25, dtype=np.float64)
    iv = np.full(blocks - 1, 0.002, dtype=np.float64)
    mult = gap_refit.local_row_multiplicity(h_inf, starts, stops)

    orig_stats = gap_refit._cavity_block_stats

    def _force_base_stats(*args, **kwargs):
        cm, do, dm = orig_stats(*args, **kwargs)
        cm = np.maximum(cm, 10.0)
        if kwargs.get("partner_unmasked_sub") is None:
            do, dm = do.copy(), dm.copy()
            do[3, 1:7] = -50.0
            dm[3, 1:7] = -50.0
        else:
            do, dm = np.maximum(do, 50.0), np.maximum(dm, 50.0)
        return cm, do, dm

    def _force_rescue(*_a, **_kw):
        pos = np.full((k, blocks), 20.0, dtype=np.float64)
        return pos, pos, pos, pos, pos, np.zeros((k, blocks), dtype=np.float64)

    def _relapse_one_col(*args, **_kw):
        still_res = args[20]
        zero = np.zeros((k, blocks), dtype=np.float64)
        pf = np.zeros((k, blocks), dtype=np.float64)
        cols = np.flatnonzero(np.any(still_res, axis=0))
        if len(cols):
            pf[:, cols[0]] = 100.0
        return zero, zero, zero, pf

    monkeypatch.setattr(gap_refit, "_cavity_block_stats", _force_base_stats)
    monkeypatch.setattr(gap_refit, "_cavity_block_rescue", _force_rescue)
    monkeypatch.setattr(gap_refit, "_whole_block_relapse_eval", _relapse_one_col)
    monkeypatch.setattr(gap_refit, "_relapse_round_budget", lambda _k: 2)

    res = gap_refit.gap_refit_component(
        h_inf, h_inf.copy(), mult, gl, obs, coh, starts, stops, iv,
        float(COPYING_RATE), 0.01, GapRefitParameters(max_iterations=1),
    )
    assert res.relapse_budget_exhausted is True
    assert_array_equal(np.flatnonzero(res.unmasked[3]), np.arange(1, 7))

    # When relapse stops before exhausting the budget, rescued cells stay rescued and flag is False.
    monkeypatch.setattr(gap_refit, "_whole_block_relapse_eval", lambda *_a, **_kw: (
        np.zeros((k, blocks)), np.zeros((k, blocks)), np.zeros((k, blocks)), np.zeros((k, blocks))
    ))
    ok = gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv,
        float(COPYING_RATE), 0.01, GapRefitParameters(max_iterations=1), return_cavity=False,
    )
    assert ok.relapse_budget_exhausted is False
    assert np.flatnonzero(ok.unmasked[3]).size == 0

    # If the very last round legitimately clears the last rescued cell, u_cur == u_base with NO exhaustion flag.
    monkeypatch.setattr(gap_refit, "_relapse_round_budget", lambda _k: 1)

    def _relapse_all(*args, **_kw):
        still_res = args[20]
        zero = np.zeros((k, blocks), dtype=np.float64)
        pf = np.where(still_res, 100.0, 0.0)
        return zero, zero, zero, pf

    monkeypatch.setattr(gap_refit, "_whole_block_relapse_eval", _relapse_all)
    done_exact = gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv,
        float(COPYING_RATE), 0.01, GapRefitParameters(max_iterations=1), return_cavity=False,
    )
    assert done_exact.relapse_budget_exhausted is False
    assert_array_equal(np.flatnonzero(done_exact.unmasked[3]), np.arange(1, 7))


def test_f1_gap_refit_relapse_exhaustion_preserves_stable_rows_and_reverifies(monkeypatch):
    """On relapse exhaustion, unstable rows roll back to u_base while stable rows survive iff re-verification passes."""
    rng = np.random.default_rng(44727)
    k, blocks, spb = 4, 8, 6
    length = blocks * spb
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    h_inf = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    # Row 2 and row 3 are duplicated across blocks 1..6 and both start unmasked in u_base (h_var_map/c3 pattern).
    h_inf[3, spb : 7 * spb] = h_inf[2, spb : 7 * spb]
    gl = np.full((6, length, 3), 0.1, dtype=np.float64)
    gl[:, :, 1] = 0.8
    obs = np.ones((6, length), dtype=np.bool_)
    coh = np.full((6, length, 2), 0.25, dtype=np.float64)
    iv = np.full(blocks - 1, 0.002, dtype=np.float64)
    mult = gap_refit.local_row_multiplicity(h_inf, starts, stops)
    orig_stats = gap_refit._cavity_block_stats

    def _force_base_stats(*args, **kwargs):
        cm, do, dm = orig_stats(*args, **kwargs)
        cm = np.maximum(cm, 10.0)
        if kwargs.get("partner_unmasked_sub") is None:
            do, dm = do.copy(), dm.copy()
            do[2:4, 1:7] = -50.0
            dm[2:4, 1:7] = -50.0
        else:
            do, dm = np.maximum(do, 50.0), np.maximum(dm, 50.0)
        return cm, do, dm

    def _force_rescue(*_a, **_kw):
        pos = np.full((k, blocks), 20.0, dtype=np.float64)
        return pos, pos, pos, pos, pos, np.zeros((k, blocks), dtype=np.float64)

    monkeypatch.setattr(gap_refit, "_cavity_block_stats", _force_base_stats)
    monkeypatch.setattr(gap_refit, "_cavity_block_rescue", _force_rescue)
    monkeypatch.setattr(gap_refit, "_relapse_round_budget", lambda _k: 2)

    # Case A: row 3 keeps peeling from both ends past budget=2; row 2 stays relapse-free after row 3 reverts.
    seen_calls = []

    def _relapse_row3_only(*args, **kwargs):
        still_res = args[20]
        seen_calls.append(still_res.copy())
        zero = np.zeros((k, blocks), dtype=np.float64)
        pf = np.zeros((k, blocks), dtype=np.float64)
        cols = np.flatnonzero(still_res[3])
        if len(cols):
            pf[3, cols[0]] = 100.0
            pf[3, cols[-1]] = 100.0
        return zero, zero, zero, pf

    monkeypatch.setattr(gap_refit, "_whole_block_relapse_eval", _relapse_row3_only)
    res_a = gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv,
        float(COPYING_RATE), 0.01, GapRefitParameters(max_iterations=1), return_cavity=False,
    )
    assert res_a.relapse_budget_exhausted is True
    assert len(seen_calls) == 4  # Two rounds, boundary verification, then recheck surviving row 2.
    assert_array_equal(np.flatnonzero(seen_calls[2][3]), [3, 4])
    assert not np.any(seen_calls[3][3]) and np.all(seen_calls[3][2, 1:7])
    assert_array_equal(np.flatnonzero(res_a.unmasked[2]), [])
    assert_array_equal(np.flatnonzero(res_a.unmasked[3]), np.arange(1, 7))

    # Mirror symmetry holds under row-scoped rollback.
    res_rev = gap_refit.cavity_zipper_unmask(
        np.ascontiguousarray(h_inf[:, ::-1]), np.ascontiguousarray(mult[:, ::-1]),
        np.ascontiguousarray(gl[:, ::-1]), np.ascontiguousarray(obs[:, ::-1]),
        np.ascontiguousarray(coh[:, ::-1]), starts, stops, np.ascontiguousarray(iv[::-1]),
        float(COPYING_RATE), 0.01, GapRefitParameters(max_iterations=1), return_cavity=False,
    )
    assert res_rev.relapse_budget_exhausted is True
    assert_array_equal(res_rev.unmasked[:, ::-1], res_a.unmasked)

    # A clean final update needs no rollback of the stable centre.
    def settled_after_two(*args, **kwargs):
        if np.count_nonzero(args[20][3]) <= 2:
            return (np.zeros((k, blocks)),) * 4
        return _relapse_row3_only(*args, **kwargs)

    monkeypatch.setattr(gap_refit, "_whole_block_relapse_eval", settled_after_two)
    settled = gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01,
        GapRefitParameters(max_iterations=1), return_cavity=False,
    )
    assert_array_equal(np.flatnonzero(settled.unmasked[3]), [1, 2, 5, 6])

    # Case B: if reverting row 3 causes row 2 to newly relapse during cleanup, row 2 also reverts to u_base.
    def _relapse_cascade_to_row2(*args, **kwargs):
        still_res = args[20]
        zero = np.zeros((k, blocks), dtype=np.float64)
        pf = np.zeros((k, blocks), dtype=np.float64)
        cols3 = np.flatnonzero(still_res[3])
        if len(cols3):
            pf[3, cols3[0]] = 100.0
        else:
            pf[2, 1] = 100.0
        return zero, zero, zero, pf

    monkeypatch.setattr(gap_refit, "_whole_block_relapse_eval", _relapse_cascade_to_row2)
    res_b = gap_refit.cavity_zipper_unmask(
        h_inf, mult, gl, obs, coh, starts, stops, iv,
        float(COPYING_RATE), 0.01, GapRefitParameters(max_iterations=1), return_cavity=False,
    )
    assert res_b.relapse_budget_exhausted is True
    assert_array_equal(np.flatnonzero(res_b.unmasked[2]), np.arange(1, 7))
    assert_array_equal(np.flatnonzero(res_b.unmasked[3]), np.arange(1, 7))



# ---------------------------------------------------------------------------
# ACT-55 (B7): orders.path_codes early exit
# ---------------------------------------------------------------------------


def test_b7_path_codes_early_exit():
    """ACT-55 B7: path_codes returns None as soon as cumulative radix hits 2^62."""
    p61 = np.vstack([np.zeros(61, dtype=np.int64), np.ones(61, dtype=np.int64)])
    c61 = orders.path_codes(p61)
    assert c61 is not None
    assert_array_equal(c61, np.array([0, (1 << 61) - 1], dtype=np.int64))

    p62 = np.vstack([np.zeros(62, dtype=np.int64), np.ones(62, dtype=np.int64)])
    assert orders.path_codes(p62) is None

    # 5,000 wide columns exit immediately without constructing a 24,000-bit bigint.
    p5000 = np.vstack([np.zeros(5000, dtype=np.int64), np.full(5000, 29, dtype=np.int64)])
    assert orders.path_codes(p5000) is None


# ---------------------------------------------------------------------------
# ACT-14 (B1) + F-3 + F-5: _StreamedPricer bwd_prev, sample batching, dyadic hazards
# ---------------------------------------------------------------------------


def test_b1_f3_f5_streamed_pricer_gap_parity_prev_skip_and_sample_batching(monkeypatch):
    """ACT-14 / F-3 / F-5: _StreamedPricer matches unchunked across long gaps (> _LOCAL_PROBE), skips
    _prev_info_site inside gaps, outer-batches samples under _BWD_CKPT_ONE_LEVEL_BYTES, and matches dyadic hazards."""
    rng = np.random.default_rng(44714)
    k, s, length = 5, 6, 420
    pairs = k * (k - 1) // 2
    haps = rng.choice(np.array([-3, -2, 0, 1], np.int16), size=(k, length))
    ev = rng.lognormal(0.0, 0.7, size=(s, length, 3)).astype(np.float32)
    kept = np.ones(length, dtype=np.bool_)
    kept[17::29] = False
    # Sample 0: huge interior uninformative gap (2, 410) spanning > _LOCAL_PROBE = 256.
    ev[0, 3:410] = 1.0
    # Sample 1: zero informative sites; sample 2: single informative site.
    ev[1] = 1.0
    ev[2, 1:] = 1.0
    haz = rng.uniform(1e-4, 5e-3, size=length)
    haz[0] = 0.0

    # F-5: _gap_hazard_cost matches window._hazard_sum_direct bitwise on gap > _LOCAL_PROBE.
    assert 410 - 2 > _LOCAL_PROBE
    got_c = np.float32(exchange._gap_hazard_cost.py_func(haz, 2, 410, float(k)))
    ref_c = np.float32(gap_cost(_hazard_sum_direct.py_func(haz, 3, 411), float(k)))
    # Both execute the identical _hazard_sum_direct -> gap_cost DAG (exact float32 representation parity).
    assert got_c.tobytes() == ref_c.tobytes()

    b_ref: list[float] = []
    tot_ref, top_ref = exchange.site_exchange_prices(haps, ev, kept, haz, stride=1, base_out=b_ref)
    off_ref = exchange._priced_site_candidates(haps, ev, kept, haz, kept, kept)

    # Check _stream_sample_batch enforces the 128 MiB cap at large S.
    assert exchange._stream_sample_batch(987, 30 * 31 // 2, 50_000) < 600
    assert exchange._stream_sample_batch(987, 30 * 31 // 2, 200) == 200

    # Force small chunks + 2-level checkpointing + outer sample batching (s_batch = 1).
    monkeypatch.setattr(exchange, "_SITE_PRICE_CHUNK_BYTES", 128 * pairs * 4)
    monkeypatch.setattr(exchange, "_SITE_GAIN_BATCH_BYTES", 8 * pairs * 4)
    monkeypatch.setattr(exchange, "_BWD_CKPT_ONE_LEVEL_BYTES", 64)
    b_2l: list[float] = []
    tot_2l, top_2l = exchange.site_exchange_prices(haps, ev, kept, haz, stride=1, base_out=b_2l)
    off_2l = exchange._priced_site_candidates(haps, ev, kept, haz, kept, kept)
    assert_allclose(tot_2l, tot_ref, rtol=_RTOL, atol=_ATOL)
    assert_allclose(top_2l, top_ref, rtol=_RTOL, atol=_ATOL)
    assert_allclose(b_2l[0], b_ref[0], rtol=_RTOL, atol=_ATOL)
    assert [x[:3] for x in off_2l[0]] == [x[:3] for x in off_ref[0]]

    # _price_requests also matches when outer sample batching triggers.
    first, second = unordered_pairs(k)
    dos = pair_dosages(frozen(haps, np.int16), first, second, 0, length)
    obj = np.flatnonzero(kept)
    req_tot, req_top = exchange._price_requests(
        dos, k, ev, kept, haz, obj[1:12], np.arange(12, dtype=np.int64) * pairs,
        np.tile(np.arange(pairs, dtype=np.int64), 11),
    )
    assert_allclose(req_tot.reshape(11, pairs), tot_ref[1:12], rtol=_RTOL, atol=_ATOL)
    assert_allclose(req_top.reshape(11, pairs), top_ref[1:12], rtol=_RTOL, atol=_ATOL)

    # Verify _prev_info_site is NOT called repeatedly across chunks inside sample 0's gap (2, 410).
    monkeypatch.undo()
    prev_calls = [0]
    orig_prev = exchange._prev_info_site.py_func

    def spy_prev(*args):
        prev_calls[0] += 1
        return orig_prev(*args)

    monkeypatch.setattr(exchange, "_prev_info_site", spy_prev)
    haps_t = frozen(np.ascontiguousarray(haps.T, np.int16), np.int16)
    ev0 = frozen(ev[:1], np.float32)
    kept_f = frozen(kept, np.bool_)
    haz_f = frozen(haz, np.float64)
    states = k * (k + 1) // 2
    targets = np.arange(20, 400, 10, dtype=np.int64)
    fi = np.empty(1, np.int64)
    li = np.empty(1, np.int64)
    top_r = np.empty((len(targets), 1, states), np.float64)
    top_s = np.empty((len(targets), 1), np.int64)
    top_p = np.empty((len(targets), 1), np.int64)
    exchange._bwd_checkpoints_batch.py_func(
        haps_t, ev0, kept_f, haz_f, targets, np.empty((0, 0), np.float64), np.empty(0, np.int64),
        np.empty(0, np.int64), False, fi, li, top_r, top_s, top_p, 0, 1,
    )
    assert np.all(top_s[:, 0] == 410)
    assert np.all(top_p[:, 0] == 2)
    prev_calls[0] = 0
    # Sub-block call with use_start=True across 10 targets strictly inside (2, 410] -> 0 _prev_info_site calls!
    sub_t = np.arange(50, 150, 10, dtype=np.int64)
    sub_r = np.empty((len(sub_t), 1, states), np.float64)
    sub_s = np.empty((len(sub_t), 1), np.int64)
    sub_p = np.empty((len(sub_t), 1), np.int64)
    exchange._bwd_checkpoints_batch.py_func(
        haps_t, ev0, kept_f, haz_f, sub_t, top_r[15], top_s[15], top_p[15], True,
        fi, li, sub_r, sub_s, sub_p, 0, 1,
    )
    assert prev_calls[0] == 0
    # _price_sample_batch across a chunk strictly inside (2, 410] -> 0 _prev_info_site calls!
    cuts = np.array([100, 105, 110], dtype=np.int64)
    offsets = np.array([0, 1, 2, 3], dtype=np.int64)
    trials = np.array([0, 1, 2], dtype=np.int64)
    pa, pb = exchange.exchange_pairs(k)
    exchange._price_sample_batch.py_func(
        haps_t, ev0, kept_f, haz_f, cuts, offsets, trials, pair_index(k), pa, pb,
        np.zeros(3), np.full(3, -np.inf), np.zeros(1), fi, li,
        sub_r[6], sub_s[6], sub_p[6], np.zeros((1, states)), np.zeros(1, np.int64), np.zeros(1, np.int8), 0, 1,
    )
    assert prev_calls[0] == 0


# ---------------------------------------------------------------------------
# ACT-15 (B2): _score_exchange_jobs_batch gap parity & skip
# ---------------------------------------------------------------------------


def test_b2_score_exchange_jobs_batch_gap_parity_and_skip(monkeypatch):
    """ACT-15: short-bin and long-job gap shortcuts match _ExchangeScorer across single/multi-chunk and last_f gap."""
    rng = np.random.default_rng(44715)
    k, s, length = 4, 4, 900
    panels = _make_panels(blocks=3, k=k, spb=300, seed=44715)
    rows = np.repeat(np.arange(k, dtype=np.int64)[:, None], 3, axis=1)
    haps = exchange.coded_alleles(panels, rows, (None,) * 3)
    haps_called = np.ascontiguousarray(haps, dtype=np.int8)
    ev = rng.lognormal(0.0, 0.8, size=(s, length, 3)).astype(np.float32)
    # Sample 0: huge terminal gap (2, 899) -> exercises last_f slot 0 AND interior checkpoints.
    ev[0, 3:899] = 1.0
    # Sample 1: huge interior gap (10, 820) + dense tail -> exercises checkpoint gap_rows.
    ev[1, 11:820] = 1.0
    # Sample 2: single informative site at 0.
    ev[2, 1:] = 1.0
    kept = np.ones(length, dtype=np.bool_)
    haz = rng.uniform(1e-4, 2e-3, size=length)
    haz[0] = 0.0

    # Mix short jobs inside the gap bins and long jobs ending inside the gap and near last_f (b_end >= n_ck).
    non_copy = []
    jobs = []
    spans = [(0, 40), (10, 80), (260, 310), (520, 560), (0, 600), (0, 800), (0, 890), (0, 899), (10, 885)]
    for ci, (lo, hi) in enumerate(spans):
        c = dict(v=0, u=1, w=2, start=lo, stop=hi, carriers=[0, 1, 2, 3], extended=False)
        non_copy.append(c)
        jobs.append((0, 1, 2, lo, hi, [ci]))

    offsets = np.asarray([0, 300, 600, 900], dtype=np.int64)
    team = RB.team(1)
    builder = stage_ex._ExchangeBuilder(
        panels, (None,) * 3, frozen(ev, np.float32), frozen(kept, np.bool_),
        offsets, frozen(haz, np.float64), lambda kk, t: np.zeros(s), team,
    )
    with team.scope():
        base = np.asarray(builder(panels, (None,) * 3).per_sample(rows, team), np.float64)
    current = float(base.sum())

    # Compare exact full-component gains vs single-chunk and forced multi-chunk _score_exchange_exact_local.
    ref_gains = []
    for c in non_copy:
        lo, hi = c["start"], c["stop"]
        x = exchange._make_exchange_row(haps_called, kept, 0, 1, 2, lo, hi)
        tp, tl, tr = list(panels), [None, None, None], rows.copy()
        for blk, src, st, sp, al, rl in exchange._entries(c, x, x, rows, offsets):
            tl[blk] = exchange.extended_identity(tl[blk], tp[blk].rows, tp[blk].sites, src, st, sp)
            tp[blk] = exchange.with_exchange_row(tp[blk], src, st, sp, al, rl)
            tr[0, blk] = panels[blk].rows
        with team.scope():
            sc = np.asarray(builder(tp, tl).per_sample(tr, team), np.float64)
        ref_gains.append(float((sc - base).sum()))

    for cap in (64 << 20, 16):
        monkeypatch.setattr(exchange, "_EXCHANGE_DELTA_BATCH_BYTES", cap)
        cands_copy = [dict(c) for c in non_copy]
        rec = dict(scored=0, passing=0)
        exchange._score_exchange_exact_local(
            haps, haps_called, frozen(ev, np.float32), frozen(kept, np.bool_), frozen(haz, np.float64),
            jobs, cands_copy, current, 1e9, rec,
        )
        assert rec["scored"] == len(non_copy)
        got_gains = [c["gain"] for c in cands_copy]
        assert_allclose(got_gains, ref_gains, rtol=_RTOL, atol=_ATOL)

    # Verify _prev_info_site is skipped in _score_exchange_jobs_batch when checkpoints hold the gap.
    monkeypatch.undo()
    prev_calls = [0]
    orig_prev = exchange._prev_info_site.py_func

    def spy_prev(*args):
        prev_calls[0] += 1
        return orig_prev(*args)

    monkeypatch.setattr(exchange, "_prev_info_site", spy_prev)
    haps_t = frozen(np.ascontiguousarray(haps.T, np.int16), np.int16)
    ev0 = frozen(ev[:1], np.float32)
    step = 256
    n_ck = (length - 1) // step + 1
    states = k * (k + 1) // 2
    fi = np.empty(1, np.int64)
    li = np.empty(1, np.int64)
    br = np.empty(1, np.float64)
    ckr = np.empty((1, n_ck, states), np.float64)
    cks = np.empty((1, n_ck), np.int64)
    ckp = np.empty((1, n_ck), np.int64)
    ckg = np.empty((1, n_ck), np.int64)
    gwr = np.empty((1, n_ck, states), np.float64)
    exchange._bwd_exchange_checkpoints.py_func(
        haps_t, ev0, frozen(kept, np.bool_), frozen(haz, np.float64), step, n_ck, 0, 1,
        fi, li, br, ckr, cks, ckp, ckg, gwr,
    )
    assert ckg[0, 0] >= 0 and ckp[0, 0] == 2  # terminal gap (2, 899) cached in slot 0
    prev_calls[0] = 0
    # Sort spans by (start // step, start, stop) and give bin 0/1/2 short-stop slots for Path 1 & Path 2 checks.
    py_spans = sorted(spans, key=lambda ab: (ab[0] // step, ab[0], ab[1]))
    # Bin 0: 7 jobs (6 long, 2 short: (0,40),(10,80)); Bin 1: (260,310); Bin 2: (520,560).
    b0_cnt = sum(1 for a, _ in py_spans if a // step == 0)
    b1_cnt = sum(1 for a, _ in py_spans if a // step == 1)
    n_j = len(py_spans)
    bin_stops = np.array([40, 80, 310, 560], np.int64)
    stop_slots = np.array(
        [0 if ab == (0, 40) else 1 if ab == (10, 80) else 0 if ab in ((260, 310), (520, 560)) else -1 for ab in py_spans],
        np.int64,
    )
    deltas = np.zeros((1, n_j), np.float64)
    exchange._score_exchange_jobs_batch.py_func(
        haps_t, ev0, frozen(kept, np.bool_), frozen(haz, np.float64),
        np.zeros(n_j, np.int64), np.ones(n_j, np.int64), np.full(n_j, 2, np.int64),
        np.array([a for a, _ in py_spans], np.int64), np.array([b for _, b in py_spans], np.int64),
        stop_slots,
        np.array([0, 1, 2], np.int64), np.array([0, b0_cnt, b0_cnt + b1_cnt, n_j], np.int64),
        bin_stops, np.array([0, 2, 3], np.int64), np.array([2, 3, 4], np.int64), np.zeros(3, np.bool_),
        step, n_ck, 2, 0, 1, True,
        fi, li, br, ckr, cks, ckp, ckg, gwr,
        np.zeros((1, states)), np.array([fi[0]], np.int64),
        np.empty((0, 0, 0)), np.full(1, -1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64), deltas,
    )
    assert prev_calls[0] == 0


# ---------------------------------------------------------------------------
# ACT-16 (B3, B4), F-4, ACT-55 (B5, B6), ACT-58 (D1), F-5 patched pricer
# ---------------------------------------------------------------------------


def test_b5_candidates_empty_and_symmetric_cap(monkeypatch):
    """ACT-55 B5: _candidates_impl handles sites==0/founders==0; candidates keeps 2-arg signature and caps ext."""
    assert list(inspect.signature(exchange.candidates).parameters) == ["states", "partner"]
    assert exchange.candidates(np.empty((2, 0), np.int16), np.empty((4, 0), np.int16)) == []
    assert exchange.candidates(np.empty((2, 10), np.int16), np.empty((0, 10), np.int16)) == []

    idx = pair_index(4)
    states = np.full((3, 60), int(idx[2, 3]), dtype=np.int16)
    states[0, :] = states[1, :] = int(idx[0, 1])
    states[0, 0] = states[1, 0] = states[0, 59] = states[1, 59] = int(idx[0, 2])
    states[2, 2:58:2] = int(idx[0, 3])
    partner = exchange.locked_partners(frozen(states, np.int16), 4, 1)
    monkeypatch.setattr(exchange, "_EXCHANGE_MAX_SITES_PER_FOUNDER", 2)
    capped = exchange.candidates(states, partner)
    expected = exchange._candidates_impl(states, partner, max_ext_mult=2)
    assert capped == expected


def test_b3_b4_b6_f4_exchange_pass_tie_bucketing_passing_count_and_caps(monkeypatch):
    """ACT-16 / F-4 / B6: scalar bucketing skips SHA-256 on distinct distances, tie_classes runs once,
    record['passing'] decrements on rejection, verify recheck cap and fallback candidate cap hold."""
    panels = _make_panels(blocks=1, k=4, spb=40, seed=44716)
    rows = np.arange(4, dtype=np.int64)[:, None]
    ev = np.ones((4, 40, 3), dtype=np.float32)
    kept = np.ones(40, dtype=np.bool_)
    haz = np.zeros(40, dtype=np.float64)
    monkeypatch.setattr(exchange, "paint", lambda *a: np.zeros((4, 40), np.int16))
    monkeypatch.setattr(exchange, "locked_partners", lambda *a: np.full((4, 40), -1, np.int16))
    monkeypatch.setattr(exchange, "_is_copy_numba", lambda *a: False)
    monkeypatch.setattr(exchange, "_cap_exchange_candidates", lambda found, *a: (found, 0))
    monkeypatch.setattr(exchange, "shared_exchange_support", lambda d, *a: (float(d.sum()), float(d.sum()), 0.0))

    # (a) B3: Two tied candidates with different site_center_dist -> 0 SHA-256 digest calls!
    hash_calls = [0]
    orig_digest = exchange._row_mirror_digest

    def spy_digest(arr):
        hash_calls[0] += 1
        return orig_digest(arr)

    monkeypatch.setattr(exchange, "_row_mirror_digest", spy_digest)
    # Center of 40 is 20: [18, 22) has dist 0; [2, 6) has dist 32.
    c_near = dict(v=0, u=1, w=2, start=18, stop=22, carriers=[0, 1, 2, 3], extended=False)
    c_far = dict(v=0, u=1, w=3, start=2, stop=6, carriers=[0, 1, 2, 3], extended=False)
    rd = [0]
    monkeypatch.setattr(exchange, "candidates", lambda *a: (rd.__setitem__(0, rd[0] + 1) or ([dict(c_far), dict(c_near)] if rd[0] == 1 else [])))

    class _StubNonExact:
        def per_sample(self, path, _team):
            return np.full(4, 0.0 if int(path.max()) < 4 else 5.0)

    _, _, _, _, rep = exchange.exchange_pass(
        rows, panels, (None,), ev, kept, haz, lambda _p, _l: _StubNonExact(), SimpleNamespace(threads=lambda: 1)
    )
    assert hash_calls[0] == 0
    assert rep["accepted"][0]["start"] == 18 and rep["accepted"][0]["stop"] == 22

    # (b) F-4: single locally passing winner rejected by exact verify -> record['passing'] == 0, no cap flag.
    class _RejectExactBuilder:
        def __call__(self, tp, tl, *, changed_blocks=None):
            base_call = tp[0].rows == 4

            class _Sc:
                _windows = object()
                _leaves = object()

                def _normalisers(self, k, t):
                    return np.zeros(4)

                def per_sample(self, r, t):
                    return np.zeros(4) if base_call else np.full(4, 1e-6)

            return _Sc()

    rd[0] = 0
    monkeypatch.setattr(exchange, "candidates", lambda *a: (rd.__setitem__(0, rd[0] + 1) or ([dict(c_near)] if rd[0] == 1 else [])))
    monkeypatch.setattr(
        exchange, "_score_exchange_exact_local",
        lambda h, hc, e, kp, hz, jobs, nc, cur, fl, rec: (
            rec.__setitem__("scored", len(nc)),
            rec.__setitem__("passing", len(nc)),
            [nc_i.update(gain=10.0, gain_without_top=7.5, F_before=cur, F_after=cur + 10.0) for nc_i in nc],
            [(10.0, nc_i, np.zeros(nc_i["stop"] - nc_i["start"], np.int8)) for nc_i in nc],
        )[3],
    )
    _, _, _, _, rep_rej = exchange.exchange_pass(
        rows, panels, (None,), ev, kept, haz, _RejectExactBuilder(), SimpleNamespace(threads=lambda: 1)
    )
    assert rep_rej["accepted"] == []
    assert rep_rej["rounds"][0]["passing"] == 0
    assert "verify_recheck_cap_reached" not in rep_rej["rounds"][0]

    # (c) B4: many rejected candidates -> tie_classes called ONCE, digests memoized, stops at cap.
    monkeypatch.setattr(exchange, "_EXCHANGE_MAX_VERIFY_REJECTIONS", 4)
    tc_calls = [0]
    orig_tc = ties.tie_classes

    def spy_tc(*a, **kw):
        tc_calls[0] += 1
        return orig_tc(*a, **kw)

    monkeypatch.setattr(ties, "tie_classes", spy_tc)
    many = [dict(v=0, u=1, w=2, start=i, stop=i + 2, carriers=[0, 1, 2, 3], extended=False) for i in range(10)]
    rd[0] = 0
    monkeypatch.setattr(exchange, "candidates", lambda *a: (rd.__setitem__(0, rd[0] + 1) or ([dict(c) for c in many] if rd[0] == 1 else [])))
    hash_calls[0] = 0
    _, _, _, _, rep_cap = exchange.exchange_pass(
        rows, panels, (None,), ev, kept, haz, _RejectExactBuilder(), SimpleNamespace(threads=lambda: 1)
    )
    assert tc_calls[0] == 1
    assert rep_cap["rounds"][0].get("verify_recheck_cap_reached") is True
    assert rep_cap["rounds"][0]["passing"] == 10 - 4
    # Only the 2 symmetric scalar buckets needed for 4 rejections are hashed (4 base rows + at most 4 candidates).
    assert hash_calls[0] <= 4 + 4

    # (d) Wide tie class with a rejection advances cleanly to the next candidate.
    tie_q = ties.quantum("refine_F", 100.0)
    wide_n = 2 * int(ties.WIDE_CLASS_QUANTA) + 4
    wide_cands = [dict(v=0, u=1, w=2, start=i, stop=i + 2, carriers=[0, 1, 2, 3], extended=False) for i in range(wide_n)]
    wide_gains = [100.0 - 0.5 * tie_q * i for i in range(wide_n)]
    rd[0] = 0
    monkeypatch.setattr(exchange, "candidates", lambda *a: (rd.__setitem__(0, rd[0] + 1) or ([dict(c) for c in wide_cands] if rd[0] == 1 else [])))
    monkeypatch.setattr(
        exchange, "_score_exchange_exact_local",
        lambda h, hc, e, kp, hz, jobs, nc, cur, fl, rec: (
            rec.__setitem__("scored", len(nc)),
            rec.__setitem__("passing", len(nc)),
            [nc[i].update(gain=wide_gains[i], gain_without_top=wide_gains[i] * 0.75, F_before=cur, F_after=cur + wide_gains[i]) for i in range(len(nc))],
            [(wide_gains[i], nc[i], np.zeros(2, np.int8)) for i in range(len(nc))],
        )[3],
    )
    ver_seen = [0]

    class _AcceptSecondBuilder:
        def __call__(self, tp, tl, *, changed_blocks=None):
            base_call = tp[0].rows == 4

            class _Sc:
                _windows = object()
                _leaves = object()

                def _normalisers(self, k, t):
                    return np.zeros(4)

                def per_sample(self, r, t):
                    if base_call:
                        return np.zeros(4)
                    ver_seen[0] += 1
                    return np.zeros(4) if ver_seen[0] == 1 else np.full(4, 20.0)

            return _Sc()

    tc_calls[0] = 0
    _, _, _, _, rep_wide = exchange.exchange_pass(
        rows, panels, (None,), ev, kept, haz, _AcceptSecondBuilder(), SimpleNamespace(threads=lambda: 1)
    )
    assert tc_calls[0] == 1 and ver_seen[0] == 2 and len(rep_wide["accepted"]) == 1

    # (e) B6: non-exact fallback enforces candidate count limit.
    monkeypatch.setattr(exchange, "_EXCHANGE_FALLBACK_MAX_CANDIDATES", 3)
    rd[0] = 0
    with pytest.raises(InvariantError, match="non-exact exchange_pass fallback"):
        exchange.exchange_pass(
            rows, panels, (None,), ev, kept, haz, lambda _p, _l: _StubNonExact(), SimpleNamespace(threads=lambda: 1)
        )


def test_d1_changed_blocks_forwarding_and_f5_patched_pricer(monkeypatch):
    """ACT-58 & F-5: changed_blocks= is forwarded to build/commit (2-arg stubs still work); patched _price_requests
    disables early-exit pruning in site_exchange_pass."""
    panels = _make_panels(blocks=3, k=4, spb=10, seed=44758)
    rows = np.repeat(np.arange(4, dtype=np.int64)[:, None], 3, axis=1)
    ev = np.ones((4, 30, 3), dtype=np.float32)
    kept = np.ones(30, dtype=np.bool_)
    haz = np.zeros(30, dtype=np.float64)

    monkeypatch.setattr(exchange, "paint", lambda *a: np.zeros((4, 30), np.int16))
    monkeypatch.setattr(exchange, "locked_partners", lambda *a: np.full((4, 30), -1, np.int16))
    monkeypatch.setattr(exchange, "_is_copy_numba", lambda *a: False)
    monkeypatch.setattr(exchange, "_cap_exchange_candidates", lambda found, *a: (found, 0))
    monkeypatch.setattr(exchange, "shared_exchange_support", lambda d, *a: (float(d.sum()), float(d.sum()), 0.0))

    # Candidate spanning blocks 1 and 2 ([12, 24)).
    cand = dict(v=0, u=1, w=2, start=12, stop=24, carriers=[0, 1, 2, 3], extended=False)
    seen_build: list[tuple[int, ...] | None] = []
    seen_commit: list[tuple[int, ...] | None] = []

    class _TrackingBuilder:
        def __init__(self, exact: bool):
            self.exact = exact

        def commit(self, p, l, *, changed_blocks=None):
            seen_commit.append(None if changed_blocks is None else tuple(changed_blocks))

        def __call__(self, tp, tl, *, changed_blocks=None):
            seen_build.append(None if changed_blocks is None else tuple(changed_blocks))

            class _Sc:
                _windows = object()
                _leaves = object()

                def _normalisers(self, k, t):
                    return np.zeros(4)

                def per_sample(self, r, t):
                    # Base rows are strictly in 0..3; any appended exchange/splice row has index >= 4.
                    return np.zeros(4) if int(r.max()) < 4 else np.full(4, 2.5)

            if not self.exact:
                del _Sc._windows
            return _Sc()

    monkeypatch.setattr(
        exchange, "_score_exchange_exact_local",
        lambda h, hc, e, kp, hz, jobs, nc, cur, fl, rec: (
            rec.__setitem__("scored", 1),
            rec.__setitem__("passing", 1),
            nc[0].update(gain=10.0, gain_without_top=7.5, F_before=cur, F_after=cur + 10.0),
            [(10.0, nc[0], np.zeros(12, np.int8))],
        )[3],
    )

    for exact_flag in (True, False):
        seen_build.clear()
        seen_commit.clear()
        rd = [0]
        monkeypatch.setattr(
            exchange, "candidates",
            lambda *a: (rd.__setitem__(0, rd[0] + 1) or ([dict(cand)] if rd[0] == 1 else [])),
        )
        _, _, _, _, rep = exchange.exchange_pass(
            rows, panels, (None, None, None), ev, kept, haz, _TrackingBuilder(exact_flag), SimpleNamespace(threads=lambda: 1)
        )
        assert len(rep["accepted"]) == 1
        assert (1, 2) in seen_build
        assert seen_commit == [(1, 2)]

    # site_exchange_pass: interior cut in block 1 (site=15) forwards changed_blocks=(1,).
    # Also verify F-5: patching _price_requests forces scoring of all 3 offered trials (no early exit).
    seen_build.clear()
    seen_commit.clear()
    srd = [0]
    monkeypatch.setattr(
        exchange, "_priced_site_candidates",
        lambda *a, **kw: (
            srd.__setitem__(0, srd[0] + 1),
            ([(0, 1, 15, 10.0, 7.5), (0, 2, 16, 1.0, 0.5), (1, 2, 17, 0.5, 0.2)] if srd[0] == 1 else [], 0, 0),
        )[1],
    )
    orig_pr = exchange._price_requests
    monkeypatch.setattr(exchange, "_price_requests", lambda *a, **kw: orig_pr(*a, **kw))
    _, _, _, _, srep = exchange.site_exchange_pass(
        rows, panels, (None, None, None), ev, kept, haz, kept,
        _TrackingBuilder(True), SimpleNamespace(threads=lambda: 1),
    )
    assert len(srep["accepted"]) == 1
    assert srep["rounds"][0]["scored"] == 3  # F-5: patched _price_requests disabled early exit
    assert (1,) in seen_build
    assert seen_commit == [(1,)]

    # Legacy 2-arg build and commit stubs still work cleanly in site_exchange_pass.
    legacy_commits = [0]

    class _LegacyBuilder:
        def commit(self, p, l):
            legacy_commits[0] += 1

        def __call__(self, tp, tl):
            base_call = tp[1].rows == 4
            return SimpleNamespace(per_sample=lambda r, t: np.zeros(4) if base_call else np.full(4, 2.5))

    srd[0] = 0
    _, _, _, _, lrep = exchange.site_exchange_pass(
        rows, panels, (None, None, None), ev, kept, haz, kept, _LegacyBuilder(), SimpleNamespace(threads=lambda: 1)
    )
    assert len(lrep["accepted"]) == 1 and legacy_commits[0] == 1


def test_zero_undeclared_overloads_in_exchange_and_founder_gate():
    """Every compiled overload on exchange and founder_gate kernels matches its declared signature."""
    for mod in (exchange, fg_mod):
        for decl in declarations():
            if decl.module != mod.__name__ or not decl.overloads:
                continue
            extra = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not extra, f"{decl.function} compiled undeclared overloads: {extra}"


def _make_adv47_refit_data(seed: int, *, dup_block: int | None, invert_dup: bool = False):
    rng = np.random.default_rng(seed)
    k, blocks, spb, n = 3, 5, 8, 5
    length = blocks * spb
    h_true = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    for b in range(blocks):
        lo = b * spb
        for r in range(k):
            h_true[r, lo + r] = 1 - h_true[r, lo + r]
    if dup_block is not None:
        lo, hi = dup_block * spb, (dup_block + 1) * spb
        if invert_dup:
            h_true[0, lo:hi] = 0
            h_true[1, lo:hi] = 1
        else:
            h_true[1, lo:hi] = h_true[0, lo:hi]
    h_inf = h_true.copy()
    if dup_block is not None and invert_dup:
        lo, hi = dup_block * spb, (dup_block + 1) * spb
        h_inf[1, lo:hi] = h_true[0, lo:hi]
    pair_list = [(0, 1), (0, 2), (1, 2), (0, 0), (1, 2)]
    dosage = np.stack([h_true[a] + h_true[b] for a, b in pair_list], axis=0)
    err = 0.002
    table = np.array(
        [[1.0 - 2.0 * err, err, err], [err, 1.0 - 2.0 * err, err], [err, err, 1.0 - 2.0 * err]],
        dtype=np.float64,
    )
    gl = table[dosage]
    obs = np.ones((n, length), dtype=np.bool_)
    coh = np.full((n, length, 2), 0.25, dtype=np.float64)
    starts = np.arange(blocks, dtype=np.int64) * spb
    stops = starts + spb
    iv = np.full(blocks - 1, 0.002, dtype=np.float64)
    return h_inf, gl, obs, coh, starts, stops, iv


def test_adv47_03_01_streamed_refit_readonly_h_zero_undeclared_overloads(monkeypatch):
    """ADV47-03-01: streamed context_refit with frozen read-only h hits zero undeclared overloads."""
    from haplotype_reconstruction.science.assembly.alleles import cavity
    from haplotype_reconstruction.science.selection import context_refit
    from haplotype_reconstruction.science.selection.parameters import ContextRefitParameters

    cfg = ContextRefitParameters()
    gparams = GapRefitParameters(established_carriers=1.5)
    seen_ro_stream: list[bool] = []
    seen_unmasked_any: list[bool] = []
    record_spy = [False]
    orig_stream = gap_refit._stream_cavity_subbins
    orig_unmask = gap_refit.cavity_zipper_unmask

    def spy_stream(h_masked, *args, **kwargs):
        if record_spy[0]:
            seen_ro_stream.append(not h_masked.flags.writeable)
        return orig_stream(h_masked, *args, **kwargs)

    def spy_unmask(*args, **kwargs):
        res = orig_unmask(*args, **kwargs)
        if record_spy[0]:
            seen_unmasked_any.append(bool(np.any(res.unmasked)))
        return res

    monkeypatch.setattr(gap_refit, "_stream_cavity_subbins", spy_stream)
    monkeypatch.setattr(context_refit, "cavity_zipper_unmask", spy_unmask)

    for dup_block, use_site_morgans in ((None, False), (None, True), (2, False), (2, True)):
        h, gl, obs, coh, starts, stops, iv = _make_adv47_refit_data(470301, dup_block=dup_block, invert_dup=False)
        site_morgans = np.linspace(0.0, 0.04, gl.shape[1]) if use_site_morgans else None
        h_ro = h.copy()
        h_ro.setflags(write=False)
        st_in = starts.copy()
        sp_in = stops.copy()
        if not use_site_morgans:
            st_in.setflags(write=False)
            sp_in.setflags(write=False)

        record_spy[0] = False
        monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
        monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
        ref = context_refit.refit_component(
            h, gl, obs, starts, stops, iv, float(COPYING_RATE), cfg, 0.01,
            cohort=coh, reverse=False, gap_parameters=gparams, site_morgans=site_morgans,
        )

        # Force chunked streaming (want_chunked=True and chunked=True in cavity_zipper_unmask).
        seen_ro_stream.clear()
        seen_unmasked_any.clear()
        record_spy[0] = True
        monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1)
        monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1)
        got = context_refit.refit_component(
            h_ro, gl, obs, st_in, sp_in, iv, float(COPYING_RATE), cfg, 0.01,
            cohort=coh, reverse=False, gap_parameters=gparams, site_morgans=site_morgans,
        )
        assert seen_ro_stream == [True], f"expected read-only h in _stream_cavity_subbins (dup={dup_block})"
        assert seen_unmasked_any == [False], "expected all-False unmasked mask"
        assert_array_equal(got[0], ref[0])
        assert_allclose(got[1], ref[1], rtol=_RTOL, atol=_ATOL)
        assert_allclose(got[2], ref[2], rtol=_RTOL, atol=_ATOL)
        assert_array_equal(got[3], ref[3])
        assert_array_equal(got[5], ref[5])

    watched = {cavity.__name__, gap_refit.__name__, context_refit.__name__}
    for decl in declarations():
        if decl.module in watched and decl.overloads:
            extra = set(decl.dispatcher.signatures) - set(decl.overloads)
            assert not extra, f"{decl.module}.{decl.function} compiled undeclared overloads: {extra}"


def test_adv47_03_03_stream_cavity_subbins_budget_accounting(monkeypatch):
    """Check sample chunking and the one-slice working floor of the streamed cavity pass."""
    h, gl, obs, coh, starts, stops, iv = _make_adv47_refit_data(470303, dup_block=None)
    from haplotype_reconstruction.science.assembly.alleles import cavity

    n, n_sub, s = gl.shape[0], len(starts), h.shape[0] + 1
    per_slice = 8 * n * s * s
    # Budget allows 5 slices total; depth=1 has 2 live checkpoints (not 3), and mode==2 divides remaining by 3.
    budget = 5 * per_slice
    seen_calls: list[tuple[int, int, int]] = []
    orig_lanes = gap_refit._cavity_span_lanes

    def spy_lanes(log_em_c, *args):
        mode = int(args[12])
        sel_offs = args[9]
        seen_calls.append((mode, int(log_em_c.shape[0]), len(sel_offs)))
        return orig_lanes(log_em_c, *args)

    monkeypatch.setattr(gap_refit, "_cavity_span_lanes", spy_lanes)
    em_ref, _ = cavity._emission_grid(h, gl, obs, coh, starts, stops)
    cav_ref = em_ref.copy()
    is_log = np.zeros(n, dtype=np.bool_)
    cavity._carrier_weights(cav_ref, iv, float(COPYING_RATE), 0.01, 0.5, is_log_out=is_log)

    emitted: dict[int, np.ndarray] = {}
    gap_refit._stream_cavity_subbins(
        h, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01, is_log,
        np.arange(n_sub, dtype=np.int64), lambda sb, sl: emitted.__setitem__(sb, sl.copy()),
        budget=budget, claim_threads=lambda: None,
    )
    assert sorted(emitted) == list(range(n_sub))
    for sb in range(n_sub):
        assert_allclose(emitted[sb], cav_ref[:, sb], rtol=_RTOL, atol=_ATOL)
    # At depth=0 with count=5==m_leaf, out_cav uses 5*per_slice, leaving rem_budget=1 so c_span must be 1 (not 5).
    mode2_chunks = [c for mode, c, _ in seen_calls if mode == 2]
    assert mode2_chunks == [1] * n

    # A tight budget forces single-slice slabs. Mode 2 also advances the forward boundary.
    seen_calls.clear()
    emitted_tight: dict[int, np.ndarray] = {}
    gap_refit._stream_cavity_subbins(
        h, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01, is_log,
        np.arange(n_sub, dtype=np.int64), lambda sb, sl: emitted_tight.__setitem__(sb, sl.copy()),
        budget=2 * per_slice, claim_threads=lambda: None,
    )
    assert any(mode == 1 for mode, _, _ in seen_calls)
    assert sum(c for mode, c, _ in seen_calls if mode == 2) == n * n_sub
    assert not any(mode == 0 for mode, _, _ in seen_calls)  # no duplicate forward sweep
    assert all(m <= 1 for mode, _, m in seen_calls if mode == 2)
    for sb in range(n_sub):
        assert_allclose(emitted_tight[sb], cav_ref[:, sb], rtol=_RTOL, atol=_ATOL)


def test_adv47_03_04_cavity_span_lanes_preserves_asymmetric_boundaries():
    """ADV47-03-04: _cavity_span_lanes preserves asymmetric fwd_in/bwd_in on symmetric emission sub-spans."""
    from haplotype_reconstruction.science.assembly.alleles import cavity

    rng = np.random.default_rng(470304)
    n, n_sub, s = 2, 4, 3
    log_em = np.zeros((n, n_sub, s, s), dtype=np.float64)
    # Strongly asymmetric outer bins [0] and [3]; strictly symmetric (all-zero) inner sub-span [1, 3).
    log_em[:, 0] = rng.normal(0.0, 2.0, size=(n, s, s))
    log_em[:, 3] = rng.normal(0.0, 2.0, size=(n, s, s))
    iv = np.full(n_sub - 1, 0.02, dtype=np.float64)
    rate = float(COPYING_RATE)
    bg = 0.05
    is_log = np.zeros(n, dtype=np.bool_)

    cav_full = log_em.copy()
    cavity._carrier_weights_lanes(cav_full, iv, rate, bg, 0.5, 1, is_log)
    assert not np.any(is_log)
    assert not np.allclose(cav_full[:, 1], np.swapaxes(cav_full[:, 1], 1, 2))
    assert not np.allclose(cav_full[:, 2], np.swapaxes(cav_full[:, 2], 1, 2))

    empty_f3 = np.empty((0, 0, 0), dtype=np.float64)
    empty_f4 = np.empty((0, 0, 0, 0), dtype=np.float64)
    empty_i1 = np.empty(0, dtype=np.int64)

    fwd_1 = np.empty((n, s, s), dtype=np.float64)
    fwd_3 = np.empty((n, s, s), dtype=np.float64)
    bwd_3 = np.empty((n, s, s), dtype=np.float64)
    bwd_1 = np.empty((n, s, s), dtype=np.float64)
    cavity._cavity_span_lanes(np.ascontiguousarray(log_em[:, :1]), iv, 0, 1, n_sub, rate, bg, is_log, empty_f3, empty_f3, empty_i1, fwd_1, empty_f4, 0, 1)
    cavity._cavity_span_lanes(np.ascontiguousarray(log_em[:, 3:]), iv, 3, 4, n_sub, rate, bg, is_log, empty_f3, empty_f3, empty_i1, bwd_3, empty_f4, 1, 1)
    # Propagate asymmetric boundaries across symmetric sub-span [1, 3) in modes 0, 1, and 2.
    cavity._cavity_span_lanes(np.ascontiguousarray(log_em[:, 1:3]), iv, 1, 3, n_sub, rate, bg, is_log, fwd_1, empty_f3, empty_i1, fwd_3, empty_f4, 0, 1)
    cavity._cavity_span_lanes(np.ascontiguousarray(log_em[:, 1:3]), iv, 1, 3, n_sub, rate, bg, is_log, empty_f3, bwd_3, empty_i1, bwd_1, empty_f4, 1, 1)
    assert not np.allclose(fwd_3, np.swapaxes(fwd_3, 1, 2))
    assert not np.allclose(bwd_1, np.swapaxes(bwd_1, 1, 2))

    out_mid = np.empty((n, 2, s, s), dtype=np.float64)
    cavity._cavity_span_lanes(
        np.ascontiguousarray(log_em[:, 1:3]), iv, 1, 3, n_sub, rate, bg, is_log,
        fwd_1, bwd_3, np.array([0, 1], dtype=np.int64), empty_f3, out_mid, 2, 1,
    )
    assert_allclose(out_mid, cav_full[:, 1:3], rtol=_RTOL, atol=_ATOL)

    # Also test boundary bins [0] and [3] reconstructed from bwd_1 and fwd_3.
    out_3 = np.empty((n, 1, s, s), dtype=np.float64)
    cavity._cavity_span_lanes(
        np.ascontiguousarray(log_em[:, 3:]), iv, 3, 4, n_sub, rate, bg, is_log,
        fwd_3, empty_f3, np.array([0], dtype=np.int64), empty_f3, out_3, 2, 1,
    )
    assert_allclose(out_3[:, 0], cav_full[:, 3], rtol=_RTOL, atol=_ATOL)


def test_adv47_03_05_cavity_zipper_callback_contract_and_context_refit(monkeypatch):
    """ADV47-03-05: return_cavity=True rejects callbacks; docstring documents kwargs; context_refit gates on want_chunked."""
    from haplotype_reconstruction.science.selection import context_refit
    from haplotype_reconstruction.science.selection.parameters import ContextRefitParameters

    doc = gap_refit.cavity_zipper_unmask.__doc__ or ""
    for token in (
        "on_cavity_chunk", "on_cavity_subbin", "stream_budget_bytes", "count_band_override",
        "return_cavity", "no_unmask", "ValueError",
    ):
        assert token in doc, f"missing {token!r} in cavity_zipper_unmask docstring"

    h, gl, obs, coh, starts, stops, iv = _make_adv47_refit_data(470305, dup_block=2, invert_dup=True)
    mult_dup = gap_refit.local_row_multiplicity(h, starts, stops)
    mult_one = np.ones_like(mult_dup)
    noop = lambda *a, **kw: None  # noqa: E731
    for mult_arg in (mult_dup, mult_one):
        for kw in (dict(on_cavity_chunk=noop), dict(on_cavity_subbin=noop), dict(on_cavity_chunk=noop, on_cavity_subbin=noop)):
            with pytest.raises(ValueError, match="return_cavity"):
                gap_refit.cavity_zipper_unmask(
                    h, mult_arg, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01,
                    return_cavity=True, **kw,
                )

    # Even when budget fits (unchunked), return_cavity=False dispatches both callbacks and returns cavity=None.
    chunks_seen: list[tuple[int, int]] = []
    subbins_seen: list[int] = []
    res_cb = gap_refit.cavity_zipper_unmask(
        h, mult_dup, gl, obs, coh, starts, stops, iv, float(COPYING_RATE), 0.01,
        return_cavity=False,
        on_cavity_chunk=lambda s0, s1, _c, _sl: chunks_seen.append((s0, s1)),
        on_cavity_subbin=lambda sb, _c, _r: subbins_seen.append(sb),
        stream_budget_bytes=1 << 28,
    )
    assert res_cb.cavity is None and res_cb.slots is not None
    assert chunks_seen == [(0, gl.shape[0])]
    assert subbins_seen == list(range(len(starts)))

    # context_refit.refit_component passes callbacks ONLY when want_chunked is True (never when return_cavity=True).
    seen_kwargs: list[tuple[bool, bool, bool]] = []
    orig_unmask = gap_refit.cavity_zipper_unmask

    def spy_unmask(*args, **kwargs):
        seen_kwargs.append((
            bool(kwargs.get("return_cavity", True)),
            kwargs.get("on_cavity_chunk") is not None,
            kwargs.get("on_cavity_subbin") is not None,
        ))
        return orig_unmask(*args, **kwargs)

    monkeypatch.setattr(context_refit, "cavity_zipper_unmask", spy_unmask)
    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1 << 30)
    context_refit.refit_component(
        h, gl, obs, starts, stops, iv, float(COPYING_RATE), ContextRefitParameters(), 0.01,
        cohort=coh, reverse=False,
    )
    monkeypatch.setattr(context_refit, "_CAVITY_GRID_BUDGET_BYTES", 1)
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", 1)
    context_refit.refit_component(
        h, gl, obs, starts, stops, iv, float(COPYING_RATE), ContextRefitParameters(), 0.01,
        cohort=coh, reverse=False,
    )
    assert seen_kwargs == [(True, False, False), (False, True, True)]


def test_adv47_03_07_refine_site_groups_super_chunk_acc_bound(monkeypatch):
    """Excess accumulators are mapped once, without restarting a sample batch's recurrence."""
    import weakref

    from haplotype_reconstruction.store.mapped import scratch_arrays
    rng = np.random.default_rng(470307)
    k, n_sites, n_samples = 4, 24, 5
    haps = rng.integers(0, 2, size=(k, n_sites), dtype=np.int8)
    # Introduce a switch between founders 0 and 1 at site 12 so multiple cuts gain positively.
    hap_a = np.concatenate([haps[0, :12], haps[1, 12:]])
    hap_b = np.concatenate([haps[1, :12], haps[0, 12:]])
    ev = np.empty((n_samples, n_sites, 3), dtype=np.float32)
    for s_i in range(n_samples):
        dos = (hap_a if s_i < 3 else hap_b) + haps[2]
        ev[s_i] = np.where(dos[:, None] == np.arange(3)[None, :], 0.0, -5.0).astype(np.float32)
    kept = np.ones(n_sites, dtype=np.bool_)
    haz = np.full(n_sites - 1, 0.01, dtype=np.float64)
    obj = np.arange(n_sites, dtype=np.int64)
    runs = np.zeros(n_sites, dtype=np.int64)
    pairs = k * (k - 1) // 2
    centres = np.full(pairs, 12, dtype=np.int64)
    blo = np.full(pairs, 2, dtype=np.int64)
    bhi = np.full(pairs, 21, dtype=np.int64)
    pnums = np.arange(pairs, dtype=np.int64)

    monkeypatch.setattr(exchange, "_stream_chunk_cuts", lambda *_a: 4)
    monkeypatch.setattr(exchange, "_stream_sample_batch", lambda *_a: n_samples)
    ref_single = exchange._refine_site_groups(haps, ev, kept, haz, obj, kept, runs, centres, blo, bhi, pnums)

    monkeypatch.setattr(exchange, "_stream_sample_batch", lambda *_a: 2)
    monkeypatch.setattr(exchange, "_REFINE_ACC_BUDGET_BYTES", 1 << 30)
    ref_multi = exchange._refine_site_groups(haps, ev, kept, haz, obj, kept, runs, centres, blo, bhi, pnums)

    # Cap at 50 trials (800 B). The full 120-trial accumulator cannot stay resident.
    cap_trials = 50
    monkeypatch.setattr(exchange, "_REFINE_ACC_BUDGET_BYTES", cap_trials * 16)
    orig_pricer_cls = exchange._StreamedPricer
    pricer_target_lens: list[int] = []
    pricer_trial_totals: list[int] = []

    class _SpyPricer(orig_pricer_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pricer_target_lens.append(int(self.n_chunks))
            pricer_trial_totals.append(0)
            self._slot = len(pricer_trial_totals) - 1

        def price_chunk(self, chunk_idx, cuts, offsets, trials):
            pricer_trial_totals[self._slot] += int(len(trials))
            return super().price_chunk(chunk_idx, cuts, offsets, trials)

    monkeypatch.setattr(exchange, "_StreamedPricer", _SpyPricer)
    mapped, discard = scratch_arrays()
    released = []
    handles = []

    def allocate(shape, dtype):
        array = mapped(shape, dtype)
        handles.extend((weakref.ref(array), weakref.ref(array.base)))
        return array

    def release(array):
        handles.append(weakref.ref(array))
        released.append(array.nbytes)
        discard(array)

    got = exchange._refine_site_groups(
        haps, ev, kept, haz, obj, kept, runs, centres, blo, bhi, pnums, scratch=(allocate, release),
    )
    assert pricer_target_lens == [5] * 3  # one pass over all five chunks per sample batch
    assert pricer_trial_totals == [20 * pairs] * 3
    assert released and max(released) <= cap_trials * 16
    assert all(ref() is None for ref in handles)
    assert len(got) == len(ref_single) == len(ref_multi)
    for w_g, w_r, w_m in zip(got, ref_single, ref_multi, strict=True):
        assert w_g[:3] == w_r[:3] == w_m[:3]
        assert_allclose(w_g[3:], w_r[3:], rtol=_RTOL, atol=_ATOL)
        assert_allclose(w_g[3:], w_m[3:], rtol=_RTOL, atol=_ATOL)

    # Even a single chunk exceeding the cap must not trigger a restart.
    pricer_target_lens.clear()
    monkeypatch.setattr(exchange, "_REFINE_ACC_BUDGET_BYTES", 16)
    got_one = exchange._refine_site_groups(
        haps, ev, kept, haz, obj, kept, runs, centres, blo, bhi, pnums, scratch=(allocate, release),
    )
    assert pricer_target_lens == [5] * 3
    assert all(ref() is None for ref in handles)
    assert [w[:3] for w in got_one] == [w[:3] for w in ref_single]

    # Disallowed mask (0 requested trials across all chunks) exits cleanly with [].
    assert exchange._refine_site_groups(
        haps, ev, kept, haz, obj, np.zeros(n_sites, dtype=np.bool_), runs, centres, blo, bhi, pnums
    ) == []


def test_adv47_03_08_and_09_cached_self_evidence_atomic_and_release_clean():
    """ADV47-03-08: cached_self_evidence ignores partial _pruned_upper; ADV47-03-09: dead metadata removed."""
    from haplotype_reconstruction.science.assembly import release

    panels = _make_panels(blocks=2, k=4, spb=8, seed=470308)
    ev = np.ones((4, 16, 3), dtype=np.float32)
    gate = FounderGate(panels, _MAP, ev)
    rows = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.int64)
    raw = rows.tobytes()
    pkey = (rows.shape, raw)
    thr = 50.0
    mthr = gate._prescreen_margin(thr)

    # Populate atomic _panel_prescreen and mirrored _pruned_upper, then evict _panel_prescreen and row 1.
    gate._panel_prescreen[pkey] = (mthr, {0: 1.0, 1: 2.0})
    gate._pruned_upper[(rows.shape, raw, 0, None)] = 1.0
    gate._pruned_upper[(rows.shape, raw, 1, None)] = 2.0
    assert gate.cached_self_evidence(rows, thr) == (None, {0: 1.0, 1: 2.0})

    gate._panel_prescreen.clear()
    gate._pruned_upper.pop((rows.shape, raw, 1, None), None)
    assert gate.cached_self_evidence(rows, thr) == (None, {})
    assert gate.cached_self_evidence(rows, thr, separate=True) == (None, {}, {})

    assert not hasattr(release, "_ReleaseSegmentMetadata")
    assert not hasattr(release, "TYPE_CHECKING")
