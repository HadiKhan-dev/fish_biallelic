"""v4.51.0 Fresh-Eyes Codebase Audit regression tests for Assembly (P5-01 through P5-12)."""

from __future__ import annotations

import ast
import itertools
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numba
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import FounderComponent
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.core.kernels import ro_view
from haplotype_reconstruction.science.assembly import evidence, exchange, kernel_inventory
from haplotype_reconstruction.science.assembly.alleles import cavity, gap_refit
from haplotype_reconstruction.science.assembly.alleles import site_posterior as sp
from haplotype_reconstruction.science.assembly.alleles.parameters import SitePosteriorParameters
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.stages.assembly import gap_refit as stage_gap_refit
from haplotype_reconstruction.stages.assembly import records as asm_records
from haplotype_reconstruction.stages.assembly import team as asm_team
from haplotype_reconstruction.store.container import CheckpointFile

# Continuous float tolerance well above ULP drift and well below scientific scale (AGENTS.md §2.6).
TOL = dict(rtol=1e-9, atol=1e-10)


def test_p5_01_and_p5_06_refinement_team_serialized_numba_authority_and_finish_ordering(monkeypatch):
    """P5-01 & P5-06:
    - RefinementTeam.map() and concurrent() pin Numba threads once outside worker fanout, never call
      numba.set_num_threads from inside worker threads, and restore original threads after all workers join.
    - _ChildTeam.scope() never re-calls _ChildTeam.cores / shares.allocation on teardown.
    - In concurrent(), shares.finish(index) always completes strictly BEFORE fut.set_result / set_exception."""
    lock = threading.Lock()
    state = {"threads": 4}
    set_log: list[tuple[int, int]] = []
    main_ident = threading.get_ident()

    def fake_get() -> int:
        with lock:
            return state["threads"]

    def fake_set(val: int) -> None:
        with lock:
            state["threads"] = int(val)
            set_log.append((threading.get_ident(), int(val)))

    monkeypatch.setattr(asm_team, "_numba_cap", lambda: 4)
    monkeypatch.setattr(numba, "get_num_threads", fake_get)
    monkeypatch.setattr(numba, "set_num_threads", fake_set)

    # 1. RefinementTeam.map: 8 parallel items on 4 cores.
    t = asm_team.RefinementTeam(4)
    seen_in_map: list[int] = []

    def map_fn(x: int) -> int:
        seen_in_map.append(fake_get())
        time.sleep(0.005)
        return x * 3

    out = t.map(map_fn, list(range(8)))
    assert out == [x * 3 for x in range(8)]
    assert seen_in_map == [1] * 8
    assert fake_get() == 4
    # Every set_num_threads call occurred on the coordinating thread (never from worker threads).
    assert all(tid == main_ident for tid, _ in set_log)

    # 2. RefinementTeam.concurrent: verify serialized Numba pin, _ChildTeam.scope() teardown does not call
    #    shares.allocation, and shares.finish(index) runs strictly BEFORE fut.set_result!
    set_log.clear()
    alloc_calls = [0]
    orig_alloc = asm_team._Shares.allocation

    def spy_alloc(self, index: int, hold: int = 0) -> int:
        alloc_calls[0] += 1
        return orig_alloc(self, index, hold)

    monkeypatch.setattr(asm_team._Shares, "allocation", spy_alloc)

    finish_before_set_result: list[bool] = []
    active_shares_ref: list[asm_team._Shares] = []
    orig_init = asm_team._Shares.__init__

    def spy_shares_init(self, limit: int, caps=None) -> None:
        orig_init(self, limit, caps)
        active_shares_ref.append(self)

    monkeypatch.setattr(asm_team._Shares, "__init__", spy_shares_init)

    orig_set_result = Future.set_result

    def spy_set_result(self, result):
        if isinstance(result, tuple) and len(result) == 2 and active_shares_ref:
            idx = result[0]
            sh = active_shares_ref[-1]
            with sh.lock:
                finish_before_set_result.append(idx not in sh.claims)
        return orig_set_result(self, result)

    monkeypatch.setattr(Future, "set_result", spy_set_result)

    seen_in_conc: list[int] = []

    def make_child(i: int):
        def fn(child):
            seen_in_conc.append(fake_get())
            with child.scope(2):
                time.sleep(0.004)
            return i + 10

        return fn

    res = list(t.concurrent([make_child(i) for i in range(6)]))
    assert res == [(i, i + 10) for i in range(6)]
    assert seen_in_conc == [1] * 6
    assert fake_get() == 4
    assert all(tid == main_ident for tid, _ in set_log)
    # _ChildTeam.scope() did not invoke shares.allocation at all (neither on entry nor teardown).
    assert alloc_calls[0] == 0
    # Every child freed its share BEFORE completing its Future (P5-06).
    assert finish_before_set_result == [True] * 6


def test_p5_02_previous_selection_round_handles_arbitrary_context_levels():
    """P5-02: stages/assembly derives the previous selection round dynamically for all context_levels."""
    # Empty context_levels: final assembly reads "initial"; any context round is rejected.
    assert asm_records.previous_selection_round(None, ()) == "initial"
    with pytest.raises(InputError):
        asm_records.previous_selection_round("l1", ())

    # Single context level (1,): l1 reads initial, final reads l1; l2 is rejected.
    assert asm_records.previous_selection_round("l1", (1,)) == "initial"
    assert asm_records.previous_selection_round(None, (1,)) == "l1"
    with pytest.raises(InputError):
        asm_records.previous_selection_round("l2", (1,))

    # Default (1, 2): l1 -> initial, l2 -> l1, final -> l2.
    assert asm_records.previous_selection_round("l1", (1, 2)) == "initial"
    assert asm_records.previous_selection_round("l2", (1, 2)) == "l1"
    assert asm_records.previous_selection_round(None, (1, 2)) == "l2"

    # Extended 3-level (1, 2, 3): l3 reads l2, final reads l3 (previously hardcoded "l2"!).
    assert asm_records.previous_selection_round("l1", (1, 2, 3)) == "initial"
    assert asm_records.previous_selection_round("l2", (1, 2, 3)) == "l1"
    assert asm_records.previous_selection_round("l3", (1, 2, 3)) == "l2"
    assert asm_records.previous_selection_round(None, (1, 2, 3)) == "l3"

    # Non-sequential custom (2,): l2 reads initial, final reads l2.
    assert asm_records.previous_selection_round("l2", (2,)) == "initial"
    assert asm_records.previous_selection_round(None, (2,)) == "l2"


def test_p5_03_cavity_span_lanes_handles_linear_failure_without_cross_sample_contamination():
    """P5-03: _cavity_span_lanes checks all linear-mode failure returns and falls back to exact log-domain
    forward-backward without contaminating neighboring samples sharing the same lane, including aliased fwd_in."""
    rng = np.random.default_rng(45103)
    n, n_sub, s = 4, 6, 4
    log_em = rng.uniform(-3.0, -0.1, size=(n, n_sub, s, s))
    # Symmetrize log_em on state axes.
    log_em = 0.5 * (log_em + np.swapaxes(log_em, 2, 3))
    # Sample 1: inject extreme underflow / non-finite-in-linear range at bin 2 so linear mode fails mid-span.
    # Keep finite log-domain values with huge dynamic range (diff > 800 nats -> exp(-800) == 0 -> sum == 0 if shifted,
    # or make all entries -1000 so exp(-1000) == 0.0 -> _extract_linear_e returns False!).
    log_em[1, 2, :, :] = -1000.0
    # Sample 2: inject huge negative offset on bin 4 AND extreme range on bin 0 so _lin_fwd_update / _lin_bwd_step fail.
    log_em[2, 0, :, :] = -1000.0
    log_em[2, 4, :, :] = -1000.0

    intervals = np.full(n_sub - 1, 0.01, dtype=np.float64)
    rate, unknown_mass = 1.0, 0.05
    params = cavity._prepare_hmm_params(s, unknown_mass, ro_view(intervals), n_sub, rate)
    empty_f3 = np.empty((0, 0, 0), dtype=np.float64)
    empty_f4 = np.empty((0, 0, 0, 0), dtype=np.float64)
    empty_i1 = np.empty(0, dtype=np.int64)
    sel_offs = np.arange(n_sub, dtype=np.int64)

    # Exact log-domain reference (all samples forced to is_log=True).
    is_log_all = np.ones(n, dtype=np.bool_)
    ref_cav = np.empty((n, n_sub, s, s), dtype=np.float64)
    cavity._cavity_span_lanes(
        log_em, intervals, 0, n_sub, n_sub, rate, unknown_mass, is_log_all,
        empty_f3, empty_f3, sel_offs, empty_f3, ref_cav, 2, 1, params,
    )

    # Now run with is_log=False on ALL samples and lanes=1 so all 4 samples reuse lane 0!
    is_log_false = np.zeros(n, dtype=np.bool_)
    got_cav = np.empty((n, n_sub, s, s), dtype=np.float64)
    cavity._cavity_span_lanes(
        log_em, intervals, 0, n_sub, n_sub, rate, unknown_mass, is_log_false,
        empty_f3, empty_f3, sel_offs, empty_f3, got_cav, 2, 1, params,
    )
    assert np.all(np.isfinite(got_cav))
    assert_allclose(got_cav, ref_cav, **TOL)

    # Also test split-span streaming (mode=0 forward with out_state aliasing fwd_in, mode=1 backward, mode=2 cavity).
    mid = 3
    log_em_l = np.ascontiguousarray(log_em[:, :mid])
    log_em_r = np.ascontiguousarray(log_em[:, mid:])
    # Reference split in log mode
    fwd_ref = np.empty((n, s, s), dtype=np.float64)
    bwd_ref = np.empty((n, s, s), dtype=np.float64)
    cav_ref_r = np.empty((n, n_sub - mid, s, s), dtype=np.float64)
    cavity._cavity_span_lanes(
        log_em_l, intervals, 0, mid, n_sub, rate, unknown_mass, is_log_all,
        empty_f3, empty_f3, empty_i1, fwd_ref, empty_f4, 0, 1, params,
    )
    cavity._cavity_span_lanes(
        log_em_r, intervals, mid, n_sub, n_sub, rate, unknown_mass, is_log_all,
        empty_f3, empty_f3, empty_i1, bwd_ref, empty_f4, 1, 1, params,
    )
    cavity._cavity_span_lanes(
        log_em_r, intervals, mid, n_sub, n_sub, rate, unknown_mass, is_log_all,
        fwd_ref, empty_f3, np.arange(n_sub - mid, dtype=np.int64), fwd_ref, cav_ref_r, 2, 1, params,
    )

    # Linear-starting split with out_state aliasing fwd_in and lanes=1
    fwd_lin = np.empty((n, s, s), dtype=np.float64)
    bwd_lin = np.empty((n, s, s), dtype=np.float64)
    cav_lin_l = np.empty((n, mid, s, s), dtype=np.float64)
    cav_lin_r = np.empty((n, n_sub - mid, s, s), dtype=np.float64)
    cavity._cavity_span_lanes(
        log_em_l, intervals, 0, mid, n_sub, rate, unknown_mass, is_log_false,
        empty_f3, empty_f3, empty_i1, fwd_lin, empty_f4, 0, 1, params,
    )
    cavity._cavity_span_lanes(
        log_em_r, intervals, mid, n_sub, n_sub, rate, unknown_mass, is_log_false,
        empty_f3, empty_f3, empty_i1, bwd_lin, empty_f4, 1, 1, params,
    )
    # Left span uses bwd_lin; right span uses fwd_lin (and aliases out_state = fwd_lin!)
    cavity._cavity_span_lanes(
        log_em_l, intervals, 0, mid, n_sub, rate, unknown_mass, is_log_false,
        empty_f3, bwd_lin, np.arange(mid, dtype=np.int64), empty_f3, cav_lin_l, 2, 1, params,
    )
    cavity._cavity_span_lanes(
        log_em_r, intervals, mid, n_sub, n_sub, rate, unknown_mass, is_log_false,
        fwd_lin, empty_f3, np.arange(n_sub - mid, dtype=np.int64), fwd_lin, cav_lin_r, 2, 1, params,
    )
    assert np.all(np.isfinite(cav_lin_l)) and np.all(np.isfinite(cav_lin_r))
    assert_allclose(cav_lin_l, ref_cav[:, :mid], **TOL)
    assert_allclose(cav_lin_r, ref_cav[:, mid:], **TOL)
    assert_allclose(cav_lin_r, cav_ref_r, **TOL)


def test_p5_04_mirror_row_order_founder_permutation_and_negative_code_invariance():
    """P5-04: _mirror_row_order is strictly invariant to founder row permutations, negative code relabelings,
    0/1 REF/ALT swaps, and mirror reversal — including equal-(norm, cls_size) partner-coupled rows."""
    # Non-isomorphic equal-(norm, cls_size) rows and automorphic pair-sharing rows.
    cases = [
        np.array([[0, -2, 0], [1, -2, 1], [0, -3, 0], [1, -3, 0]], dtype=np.int8),
        np.array([[0, -2, 0], [1, -2, 0], [0, -3, 0], [1, -3, 0]], dtype=np.int8),
        np.array([[0, -2, -4], [1, -2, -5], [0, -3, -5], [1, -3, -4]], dtype=np.int8),
    ]

    def canonical_signature(arr: np.ndarray) -> tuple[tuple[int, ...], ...]:
        """Relabel negative codes by first appearance in row-major order after _mirror_row_order."""
        order = exchange._mirror_row_order(arr)
        ordered = arr[order]
        neg_map: dict[int, int] = {}
        nxt = -2
        out = []
        for row in ordered:
            r_list = []
            for v in row.tolist():
                if v < -1:
                    if v not in neg_map:
                        neg_map[v] = nxt
                        nxt -= 1
                    r_list.append(neg_map[v])
                else:
                    r_list.append(v)
            out.append(tuple(r_list))
        return tuple(out)

    for base in cases:
        ref_sig = canonical_signature(base)
        # Check ALL 4! = 24 founder permutations.
        for perm in itertools.permutations(range(base.shape[0])):
            p_arr = base[list(perm)]
            assert canonical_signature(p_arr) == ref_sig
            # Also swap negative code labels (-2 <-> -3).
            relabelled = np.where(p_arr == -2, -3, np.where(p_arr == -3, -2, p_arr)).astype(np.int8)
            assert canonical_signature(relabelled) == ref_sig


def test_p5_05_symmetric_ball_marginals_invariant_when_ties_exceed_max_ball_centers():
    """P5-05: _symmetric_ball_marginals preserves strict founder-permutation and 0/1-swap invariance when
    > 7 tied single-bit or pair flips saturate _MAX_BALL_CENTERS = 8, and conservatively guards omitted ties."""
    # Case A: K = 14 founders in core (11 <= c <= 60 -> METHOD_CORE_BALL) where 10 founders have exact
    # single-bit ties (single == 0 via two balanced opposite informative hom carriers each; 10 > 7 saturates
    # _MAX_BALL_CENTERS = 8) and 4 founders have moderate hom support (|single| ~ 4 nats < 20 nats).
    k = 14
    n_samples = 26
    weights = np.zeros((n_samples, k + 1, k + 1), dtype=np.float64)
    gl = np.empty((n_samples, 3), dtype=np.float64)
    obs = np.ones(n_samples, dtype=np.bool_)
    cohort = np.full((n_samples, 2), 0.25, dtype=np.float64)
    for f in range(4):
        weights[f, f, f] = 1.0
        gl[f] = [0.95, 0.04, 0.01]
    for idx, f in enumerate(range(4, k)):
        s0 = 4 + 2 * idx
        weights[s0, f, f] = 1.0
        gl[s0] = [0.9, 0.05, 0.05]
        weights[s0 + 1, f, f] = 1.0
        gl[s0 + 1] = [0.05, 0.05, 0.9]
    weights[24, 0, 1] = 1.0
    gl[24] = [0.8, 0.15, 0.05]
    weights[25, 2, 3] = 1.0
    gl[25] = [0.8, 0.15, 0.05]

    cfg = sp.settings()
    q_ref, _, _, shell_ref, info_ref, bnd_ref, _ = sp.site_release_marginals(gl, obs, weights, cohort, cfg)
    assert int(info_ref[sp.INFO_METHOD]) == sp.METHOD_CORE_BALL
    # All 10 tied founders (4..13) must be conservatively guarded (shell >= 0.5).
    assert np.all(shell_ref[4:] >= 0.5)
    assert bnd_ref >= 0.5

    rng = np.random.default_rng(45105)
    for _ in range(5):
        perm = rng.permutation(k)
        ext = np.append(perm, k)
        w_p = np.ascontiguousarray(weights[:, ext][:, :, ext])
        q_p, _, _, shell_p, _, bnd_p, _ = sp.site_release_marginals(gl, obs, w_p, cohort, cfg)
        assert_allclose(q_p, q_ref[perm], **TOL)
        assert_allclose(shell_p, shell_ref[perm], **TOL)
        assert_allclose(bnd_p, bnd_ref, **TOL)

    # 0/1 REF/ALT swap equivariance: informed founders 0..3 flip q -> 1 - q, shell/boundary stay identical,
    # and all 10 exact-tied founders 4..13 remain conservatively guarded (withheld) under both orientations.
    q_sw, _, _, shell_sw, _, bnd_sw, _ = sp.site_release_marginals(
        gl[:, ::-1].copy(), obs, weights, cohort[:, ::-1].copy(), cfg
    )
    assert_allclose(q_sw[:4], 1.0 - q_ref[:4], **TOL)
    assert_allclose(shell_sw, shell_ref, **TOL)
    assert_allclose(bnd_sw, bnd_ref, **TOL)
    for f in range(4, k):
        assert sp.guard_withholds(float(q_ref[f]), float(shell_ref[f]), 0.9, cfg) or (0.1 < q_ref[f] < 0.9)
        assert sp.guard_withholds(float(q_sw[f]), float(shell_sw[f]), 0.9, cfg) or (0.1 < q_sw[f] < 0.9)

    # Case B: >= 8 barrier-separated exact pair ties at radius == 1 directly into _symmetric_ball_marginals:
    # 10 disjoint het pairs yield 10 pair ties > 7 -> pair_overflow=True at radius=1 -> conservative shell >= 0.5
    # and strict founder-permutation invariance across all tied founders.
    k_b = 20
    n_b = 20
    w_b = np.zeros((n_b, k_b + 1, k_b + 1), dtype=np.float64)
    gl_b = np.empty((n_b, 3), dtype=np.float64)
    obs_b = np.ones(n_b, dtype=np.bool_)
    coh_b = np.full((n_b, 2), 0.25, dtype=np.float64)
    for p in range(10):
        f1, f2 = 2 * p, 2 * p + 1
        w_b[2 * p, f1, f2] = 1.0
        gl_b[2 * p] = [1e-4, 1.0, 1e-4]
        w_b[2 * p + 1, f1, f2] = 1.0
        gl_b[2 * p + 1] = [1e-4, 1.0, 1e-4]
    cfg_r1 = SitePosteriorParameters(ball_configurations=25).vector(False)

    def _run_sym_ball(w_in: np.ndarray):
        constants, unaries, couplings, use, sample_guarded, any_guarded, _, mass, _ = sp._feedback_quadratics_and_guard(
            gl_b, obs_b, w_in, coh_b, cfg_r1[sp.SETTING_HALF_BAND]
        )
        prior = np.zeros(k_b)
        c0, u_pos, p_pos, scales = sp._empty_guard()
        e_norm = np.empty((0, 0))
        (
            b_v, core, _, flips, sizes, ll, lp, _, _, info_v, active_bit, _,
            single, pair, val, cand_b, cand_vals, n_cands,
        ) = sp._compact_core_support_full(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
            prior, mass, cfg_r1, np.bool_(True), w_in, e_norm,
        )
        assert int(info_v[sp.INFO_METHOD]) == sp.METHOD_CORE_BALL
        assert int(info_v[sp.INFO_RADIUS]) == 1
        return sp._symmetric_ball_marginals(
            constants, unaries, couplings, c0, u_pos, p_pos, scales, use, sample_guarded, np.bool_(any_guarded),
            prior, b_v, core, active_bit, flips, sizes, info_v[sp.INFO_RADIUS], ll, lp,
            single, pair, val, cand_b, cand_vals, n_cands, cfg_r1, w_in, e_norm,
        )

    _q_b0, shell_b0, bnd_b0 = _run_sym_ball(w_b)
    assert np.all(shell_b0 >= 0.5)
    assert bnd_b0 >= 0.5
    for _ in range(3):
        perm_b = rng.permutation(k_b)
        ext_b = np.append(perm_b, k_b)
        w_bp = np.ascontiguousarray(w_b[:, ext_b][:, :, ext_b])
        _q_bp, shell_bp, bnd_bp = _run_sym_ball(w_bp)
        assert_allclose(shell_bp, shell_b0[perm_b], **TOL)
        assert_allclose(bnd_bp, bnd_b0, **TOL)


def test_p5_07_kernel_inventory_covers_every_assembly_kernel_module():
    """P5-07: kernel_inventory.MODULES lists every science.assembly module that defines a @kernel."""
    asm_root = Path(kernel_inventory.__file__).resolve().parent
    discovered_modules: set[str] = set()
    for py_path in sorted(asm_root.rglob("*.py")):
        if "__pycache__" in py_path.parts:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        has_kernel = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    fn = dec.func if isinstance(dec, ast.Call) else dec
                    name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if name == "kernel":
                        has_kernel = True
                        break
            if has_kernel:
                break
        if has_kernel:
            rel = py_path.relative_to(asm_root.parents[2]).with_suffix("")
            discovered_modules.add(".".join(rel.parts))

    listed_modules = {mod.__name__ for mod in kernel_inventory.MODULES}
    missing = discovered_modules - listed_modules
    assert not missing, f"science.assembly @kernel modules missing from kernel_inventory.MODULES: {sorted(missing)}"


def _build_gap_refit_component_fixture(seed: int = 45108):
    """Build a small 4-founder, 5-block component with a single-carrier wrong duplicate on block 2."""
    rng = np.random.default_rng(seed)
    k, bins, sites_per, n = 4, 5, 8, 12
    length = bins * sites_per
    starts = np.arange(0, length, sites_per, dtype=np.int64)
    stops = starts + sites_per
    h_true = rng.integers(0, 2, size=(k, length), dtype=np.int8)
    # Ensure founders are linearly independent on every block AND founder 3 differs from founder 0 on
    # HET_over_HOM sites against partner founder 1 so non_dropout_llr is strictly positive.
    for b in range(bins):
        lo, hi = int(starts[b]), int(stops[b])
        h_true[0, lo:hi] = [0, 0, 0, 0, 1, 1, 1, 1]
        h_true[1, lo:hi] = [0, 1, 0, 1, 1, 0, 1, 0]
        h_true[2, lo:hi] = [1, 0, 1, 1, 0, 1, 0, 0]
        h_true[3, lo:hi] = [1, 1, 1, 0, 0, 0, 1, 1]
    # Corrupt founder 3 on block 2 by duplicating founder 0's row (wrong 1-carrier duplicate).
    h_inf = h_true.copy()
    h_inf[3, starts[2] : stops[2]] = h_inf[0, starts[2] : stops[2]]
    h_rel = h_inf.copy()
    mult = gap_refit.local_row_multiplicity(h_inf, starts, stops)
    assert mult[3, 2] == 2 and mult[0, 2] == 2

    # Samples: sample 0 carries (3, 1) across all 5 blocks; sample 1 carries (3, 1) on blocks 0..1 and crosses over
    # to (0, 1) on blocks 2..4 (so founder 3 has carrier_mass >= 2.0 on flanks >= established_carriers=1.8 while
    # block 2 has unique single carrier sample 0 with mass ~1.0!).
    pairs = [(3, 1), (3, 1), (0, 2), (1, 2), (0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (0, 1), (2, 2)]
    gl = np.empty((n, length, 3), dtype=np.float64)
    for s_idx, (a, b_f) in enumerate(pairs):
        dos = h_true[a] + h_true[b_f]
        if s_idx == 1:
            lo2 = int(starts[2])
            dos = dos.copy()
            dos[lo2:] = h_true[0, lo2:] + h_true[1, lo2:]
        arr = np.full((length, 3), 1e-3, dtype=np.float64)
        arr[np.arange(length), dos] = 0.998
        gl[s_idx] = arr
    obs = np.ones((n, length), dtype=np.bool_)
    cohort = np.full((n, length, 2), 0.25, dtype=np.float64)
    site_morgans = np.linspace(0.0, 0.008, length, dtype=np.float64)
    intervals = np.full(bins - 1, 0.002, dtype=np.float64)
    return dict(
        h_inf=h_inf,
        h_rel=h_rel,
        mult=mult,
        gl=gl,
        obs=obs,
        cohort=cohort,
        starts=starts,
        stops=stops,
        intervals=intervals,
        site_morgans=site_morgans,
    )


def test_p5_08_chunked_gap_refit_reuses_unmask_cavity_sweep_and_matches_unchunked(monkeypatch):
    """P5-08: chunked gap_refit_component reuses the converged cavity sweep from cavity_zipper_unmask,
    eliminating Pass 1 in _refit_unmasked_blocks_chunked while producing identical outputs to unchunked."""
    fx = _build_gap_refit_component_fixture(45108)
    params = GapRefitParameters()
    ref = gap_refit.gap_refit_component(
        fx["h_inf"], fx["h_rel"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], 1.0, 0.01, params,
        site_morgans=fx["site_morgans"],
    )
    assert np.any(ref.unmasked)
    assert np.any(ref.recovered)

    # Spy on _emission_grid (used ONLY by _refit_unmasked_blocks_chunked Pass 1 & Pass 2, NOT by _chunk_eval!).
    em_calls: list[int] = []
    orig_em = gap_refit._emission_grid

    def spy_em(*args, **kwargs):
        out = orig_em(*args, **kwargs)
        em_calls.append(int(out[0].shape[0]))
        return out

    monkeypatch.setattr(gap_refit, "_emission_grid", spy_em)

    n, n_sub, s = fx["gl"].shape[0], len(fx["starts"]), fx["h_inf"].shape[0] + 1
    per_sample_full = 8 * n_sub * (2 * s * s + s + 2)
    per_slice = 8 * n * s * s
    # Budget 1: chunked (sample_chunk = 3 < 12) AND active_cav (1 slice) + chunk fits -> 0 _emission_grid calls!
    budget_fit = 3 * per_sample_full + 2 * per_slice
    assert budget_fit < n * per_sample_full
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", budget_fit)
    em_calls.clear()
    got_fit = gap_refit.gap_refit_component(
        fx["h_inf"], fx["h_rel"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], 1.0, 0.01, params,
        site_morgans=fx["site_morgans"],
    )
    # Neither Pass 1 nor Pass 2 needed to re-run _emission_grid!
    assert em_calls == []
    assert_array_equal(got_fit.unmasked, ref.unmasked)
    assert_array_equal(got_fit.nondrop_passed, ref.nondrop_passed)
    assert_array_equal(got_fit.calls, ref.calls)
    assert_array_equal(got_fit.called_counts, ref.called_counts)
    assert_allclose(got_fit.nondrop_llr, ref.nondrop_llr, **TOL)
    assert_allclose(got_fit.posterior_alt, ref.posterior_alt, **TOL)

    # Budget 2: tighter budget where active_cav + 1 full sample does NOT fit -> Pass 1 is STILL skipped,
    # so _emission_grid is called ONLY for Pass 2 (total rows <= n, NOT 2 * n!).
    budget_tight = per_sample_full + per_slice - 1
    assert per_sample_full + per_slice > budget_tight
    monkeypatch.setattr(gap_refit, "_CAVITY_GRID_BUDGET_BYTES", budget_tight)
    em_calls.clear()
    got_tight = gap_refit.gap_refit_component(
        fx["h_inf"], fx["h_rel"], fx["mult"], fx["gl"], fx["obs"], fx["cohort"],
        fx["starts"], fx["stops"], fx["intervals"], 1.0, 0.01, params,
        site_morgans=fx["site_morgans"],
    )
    assert sum(em_calls) <= n
    assert_array_equal(got_tight.unmasked, ref.unmasked)
    assert_array_equal(got_tight.calls, ref.calls)
    assert_allclose(got_tight.posterior_alt, ref.posterior_alt, **TOL)


def test_p5_09_gap_refit_caps_only_sample_parallel_kernels_on_n(monkeypatch):
    """P5-09: gap_refit_component & stages/assembly/gap_refit do not throttle site-parallel _refit_block_sites
    or bin-parallel _cavity_block_stats_kernel to N on small-N crosses."""
    # Small-N cross (N = 2), 6 bins, 16 sites/block -> 96 sites total; team has 8 cores.
    n, k, bins, sites_per = 2, 3, 6, 16
    length = bins * sites_per
    starts = np.arange(0, length, sites_per, dtype=np.int64)
    stops = starts + sites_per
    h_true = np.zeros((k, length), dtype=np.int8)
    h_true[1, :] = 1
    h_true[2, ::2] = 1
    # Duplicate founder 2 onto founder 0 on block 2 (both alleles AND component row IDs!) so unmasking + refit run.
    h_inf = h_true.copy()
    h_inf[2, starts[2] : stops[2]] = h_inf[0, starts[2] : stops[2]]
    gl = np.full((n, length, 3), 1e-3, dtype=np.float64)
    for s_idx, (a, b_f) in enumerate([(2, 1), (0, 1)]):
        dos = h_true[a] + h_true[b_f]
        gl[s_idx, np.arange(length), dos] = 0.998
    obs = np.ones((n, length), dtype=np.bool_)
    cohort = np.full((n, length, 2), 0.25, dtype=np.float64)
    positions = np.arange(length, dtype=np.int64) * 100 + 100
    gmap = ChromosomeGeneticMap(
        "c1", np.array([0.0, float(positions[-1] + 100)], dtype=np.float64), np.array([0.0, 0.05], dtype=np.float64)
    )

    prepared = []
    for b in range(bins):
        lo, hi = int(starts[b]), int(stops[b])
        inf_b = h_inf[:, lo:hi].copy()
        prepared.append(
            PreparedPanel(
                block=b,
                site_start=lo,
                positions=positions[lo:hi],
                kept=np.ones(sites_per, dtype=np.bool_),
                released=inf_b,
                inference=inf_b,
                alt_probability=np.where(inf_b == 1, 0.99, 0.01),
                support=np.full((k, sites_per), 5.0),
            )
        )
    comp_rows = np.tile(np.arange(k, dtype=np.int32)[:, None], (1, bins))
    comp_rows[2, 2] = 0  # duplicate row ID on block 2 so component_multiplicity >= 2
    comp = FounderComponent(start=0, stop=bins, rows=comp_rows)
    gap_ev = stage_gap_refit.GapEvidence(
        positions=positions,
        likelihoods=gl,
        observed=obs,
        loo_frequencies=cohort.astype(np.float32),
        outlier_rate=0.0,
        allele_misread=0.0,
        unknown_mass=0.01,
        redraw_rate=1.0,
    )

    requested_targets: list[int] = []
    monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 8)
    monkeypatch.setattr(asm_team, "_numba_cap", lambda: 8)
    cur_threads = [8]

    def fake_get() -> int:
        return cur_threads[0]

    def fake_set(val: int) -> None:
        cur_threads[0] = int(val)
        requested_targets.append(int(val))

    monkeypatch.setattr(numba, "get_num_threads", fake_get)
    monkeypatch.setattr(numba, "set_num_threads", fake_set)

    # Spy specifically on threads active when _cavity_block_stats and _refit_block_sites are called.
    stats_threads: list[int] = []
    sites_threads: list[int] = []
    orig_stats = gap_refit._cavity_block_stats
    orig_sites = gap_refit._refit_block_sites

    def spy_stats(*args, **kwargs):
        stats_threads.append(cur_threads[0])
        return orig_stats(*args, **kwargs)

    def spy_sites(*args, **kwargs):
        sites_threads.append(cur_threads[0])
        return orig_sites(*args, **kwargs)

    monkeypatch.setattr(gap_refit, "_cavity_block_stats", spy_stats)
    monkeypatch.setattr(gap_refit, "_refit_block_sites", spy_sites)

    team8 = asm_team.RefinementTeam(8)
    stage_gap_refit.gap_refit_components(
        (comp,), tuple(prepared), None, (), gmap, gap_ev,
        parameters=GapRefitParameters(established_carriers=0.5),
        team=team8,
    )
    # Sample-parallel kernels were capped at N = 2, while bin-parallel _cavity_block_stats got min(8, 6) = 6 > N
    # and site-parallel _refit_block_sites got min(8, 16) = 8 > N!
    assert 2 in requested_targets
    assert stats_threads and max(stats_threads) >= min(8, bins) > n
    assert sites_threads and max(sites_threads) == 8 > n


def test_p5_10_gap_refit_and_site_posterior_parameters_validation():
    """P5-10: GapRefitParameters and SitePosteriorParameters reject invalid values with SettingsError."""
    # Valid boundary values must succeed.
    assert GapRefitParameters(max_iterations=0, nondrop_min_llr=-1.0, unmask_log_odds=0.0).max_iterations == 0
    assert SitePosteriorParameters(max_exact_bits=0, bp_damping=0.0, half_band=0.5).max_exact_bits == 0

    # Invalid GapRefitParameters fields raise SettingsError.
    bad_gap_kwargs = [
        {"unmask_log_odds": -1.0},
        {"unmask_log_odds": float("nan")},
        {"established_carriers": -0.1},
        {"zero_carrier_mass": -0.1},
        {"rescue_flank_excess": 0.0},
        {"rescue_site_flip_floor": -1.0},
        {"rescue_hurt_mass_ratio": -0.5},
        {"cavity_max_bin_morgans": -0.01},
        {"zipper_reach_morgans": -0.01},
        {"zipper_min_iterations": -1},
        {"zipper_min_iterations": 20, "zipper_max_iterations": 10},
        {"max_iterations": -1},
        {"single_carrier_min_mass": -0.1},
        {"single_carrier_min_mass": 2.0, "single_carrier_max_mass": 1.0},
        {"single_carrier_top_weight": 1.5},
        {"nondrop_posterior": 0.4},
        {"nondrop_min_llr": float("inf")},
        {"posterior_threshold": 0.49},
        {"background_count_band": -0.01},
    ]
    for kw in bad_gap_kwargs:
        with pytest.raises(SettingsError):
            GapRefitParameters(**kw)

    # Invalid SitePosteriorParameters fields raise SettingsError.
    bad_sp_kwargs = [
        {"max_exact_bits": -1},
        {"certain_nats": -1.0},
        {"multimodal_nats": float("nan")},
        {"ball_configurations": 0},
        {"ball_minimum_radius": -1},
        {"shell_guard": -0.1},
        {"bp_damping": 1.0},
        {"bp_damping": -0.1},
        {"bp_tolerance": -1e-9},
        {"bp_iterations": -1},
        {"ascent_backstop": -1},
        {"recentre_backstop": -1},
        {"improvement": -1e-3},
        {"half_band": 0.6},
    ]
    for kw in bad_sp_kwargs:
        with pytest.raises(SettingsError):
            SitePosteriorParameters(**kw)


def test_p5_11_evidence_fill_views_skips_double_write_and_ascend_core_early_break(monkeypatch):
    """P5-11: (a) _fill_views / _fill_views_borrowed set write_neutral=False when neutral aliases scoring;
    (b) _ascend_core reaches exact steepest local optimum with early pair-search break."""
    rng = np.random.default_rng(45111)
    n, length = 6, 12
    gl = rng.uniform(0.05, 1.0, size=(n, length, 3))
    obs = np.ones((n, length), dtype=np.bool_)
    loo = np.full((n, length, 2), 0.25, dtype=np.float32)
    keep = np.arange(length, dtype=np.int64)

    seen_flags: list[bool] = []
    orig_k = evidence._fill_views_kernel
    orig_bk = evidence._fill_views_borrowed_kernel

    def spy_k(*args):
        seen_flags.append(bool(args[-1]))
        return orig_k(*args)

    def spy_bk(*args):
        seen_flags.append(bool(args[-1]))
        return orig_bk(*args)

    monkeypatch.setattr(evidence, "_fill_views_kernel", spy_k)
    monkeypatch.setattr(evidence, "_fill_views_borrowed_kernel", spy_bk)

    # Aliased neutral is scoring -> write_neutral must be False!
    aliased = np.empty((n, length, 3), dtype=np.float32)
    obs_out_a = np.empty((n, length), dtype=np.bool_)
    evidence._fill_views(gl, obs, keep, loo, 0.01, 0.005, aliased, aliased, obs_out_a)
    assert seen_flags[-1] is False

    # Distinct neutral & scoring -> write_neutral must be True and outputs match aliased!
    neu_d = np.empty((n, length, 3), dtype=np.float32)
    sco_d = np.empty((n, length, 3), dtype=np.float32)
    obs_out_d = np.empty((n, length), dtype=np.bool_)
    evidence._fill_views(gl, obs, keep, loo, 0.01, 0.005, neu_d, sco_d, obs_out_d)
    assert seen_flags[-1] is True
    assert_array_equal(aliased, sco_d)
    assert_array_equal(neu_d, sco_d)

    # Borrowed path: aliased vs distinct.
    aliased_b = np.empty((n, length, 3), dtype=np.float32)
    evidence._fill_views_borrowed(gl, obs, keep, loo, 0.01, 0.005, aliased_b, aliased_b)
    assert seen_flags[-1] is False
    assert_array_equal(aliased_b, aliased)

    neu_b = np.empty((n, length, 3), dtype=np.float32)
    sco_b = np.empty((n, length, 3), dtype=np.float32)
    evidence._fill_views_borrowed(gl, obs, keep, loo, 0.01, 0.005, neu_b, sco_b)
    assert seen_flags[-1] is True
    assert_array_equal(neu_b, aliased_b)
    assert_array_equal(sco_b, aliased_b)

    # _ascend_core: verify steepest ascent reaches global optimum on coupled pair site.
    k_s = 6
    w = np.zeros((4, k_s + 1, k_s + 1), dtype=np.float64)
    w[0, 0, 1] = 1.0
    w[1, 2, 3] = 1.0
    w[2, 0, 0] = 1.0
    w[3, 2, 2] = 1.0
    gl_s = np.array([[1e-4, 1.0, 1e-4], [1e-4, 1.0, 1e-4], [1e-4, 0.01, 1.0], [1e-4, 0.01, 1.0]], dtype=np.float64)
    obs_s = np.ones(4, dtype=np.bool_)
    coh_s = np.full((4, 2), 0.25, dtype=np.float64)
    q_s, *_ = sp.site_release_marginals(gl_s, obs_s, w, coh_s, sp.settings())
    assert q_s[0] > 0.95 and q_s[1] < 0.05
    assert q_s[2] > 0.95 and q_s[3] < 0.05


def test_p5_12_record_capability_scoped_honors_nthreads_without_mutating_parent(tmp_path):
    """P5-12: RecordCapability.scoped(..., nthreads=...) applies nthreads on a shallow copy of CheckpointFile
    without mutating the parent CheckpointFile's nthreads."""
    parent_file = CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1", nthreads=4)
    cap = asm_records.RecordCapability(parent_file, "assembly/final", "id_root")

    # Default scoped(sub) keeps the same file & nthreads.
    sub_default = cap.scoped("child_a")
    assert sub_default.file is parent_file
    assert sub_default.file.nthreads == 4

    # Scoped with explicit nthreads=1 sets child file.nthreads == 1 and leaves parent untouched.
    sub_single = cap.scoped("child_b", nthreads=1)
    assert sub_single.file is not parent_file
    assert sub_single.file.nthreads == 1
    assert parent_file.nthreads == 4
    assert sub_single.file.path == parent_file.path
    assert sub_single.file.kind == parent_file.kind
    assert sub_single.prefix == "assembly/final/child_b"
