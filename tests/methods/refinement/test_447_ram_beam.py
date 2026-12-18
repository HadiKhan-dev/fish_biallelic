"""v4.47.0 Wave 2b bounded-RAM WindowBeam & Potts messages regression tests (I47-12d).

Covers:
- §4 Row 6a: 3-level cube-root checkpointed Potts messages (_PottsBoundary) parity across dense,
  ragged (mixed-R), and streamed workspace.emissions backings, forward/backward/random access,
  sub-sampled L3 slab, clear(), and multi-threaded reads.
- §4 Row 6b: sample-tiled _beam_template_tiled / _beam_template_budget parity vs dense
  beam_template and _beam_template_shared across chunk sizes (cs=1, ragged cs=3, full),
  use_shared={False, True}, all 4 log_modes, tight beam widths (cuts/ties/dominance),
  inactive-sample flank zeroing, box-skip early exit, w=0, n=0, and _bounded_map throttling.
- §4 Row 3 / beam logs: streamed workspace.emissions mode above BEAM_LOGS_CACHE_BYTES and
  bounded per-wave active-unit log slicing & _beam_state_tables fallback in WindowBeam.generate,
  including REF/ALT 0/1 swap equivariance, PolishStores reuse, and SweepEngine polish parity.
- costs.py / WindowBeam.scratch_bytes ref-scale bounds and parameters.WINDOW_STORE_TRACK_BYTES == 112.
- Zero undeclared Numba overloads on refinement.beam.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.refinement import (
    beam as beam_mod,
    checkpoints,
    costs,
    parameters,
)
from haplotype_reconstruction.science.assembly.refinement.beam import (
    WindowBeam,
    _beam_state_tables,
    _beam_template_budget,
    _beam_template_shared,
    _bounded_map,
    _PottsBoundary,
    beam_per_thread_bytes,
    beam_template,
    beam_working_bytes,
    potts_bin_messages,
    potts_message_bytes,
)
from haplotype_reconstruction.science.assembly.refinement.component_workspace import ComponentWorkspace
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    DEFAULT_RESET_RATE,
    MAP_PROBABILITY_FLOOR,
    RefinementParameters,
)
from haplotype_reconstruction.science.assembly.refinement.polish_cache import PolishStores
from haplotype_reconstruction.stages.assembly.storage import Windows
from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rc07", "rs15", "rs16")


def _make_mixed_workspace(seed: int, row_counts: list[int], samples: int, sites: int = 8, map_cm: float = 20.0):
    rng = np.random.default_rng(seed)
    panels = []
    pos_c = 1000
    for b, r_b in enumerate(row_counts):
        pos = np.arange(pos_c, pos_c + sites * 1000, 1000, dtype=np.int64)
        pos_c += (sites + 2) * 1000
        inf = rng.integers(0, 2, size=(r_b, sites), dtype=np.int8)
        for r in range(r_b):
            inf[r, r % sites] = r % 2
        if b % 3 == 0:
            inf[-1, 0] = -1
        kept = np.ones(sites, dtype=np.bool_)
        kept[-1] = False
        inf[:, ~kept] = -1
        panels.append(
            PreparedPanel(
                block=b,
                site_start=b * sites,
                positions=pos,
                kept=kept,
                released=inf,
                inference=inf,
                alt_probability=np.where(inf == 1, 0.99, 0.01),
                support=np.full((r_b, sites), 5.0),
            )
        )
    total_sites = len(row_counts) * sites
    gmap = ChromosomeGeneticMap(contig="c1", positions_bp=np.array([0.0, float(pos_c)]), map_cm=np.array([0.0, map_cm]))
    ev = rng.uniform(0.05, 3.0, size=(samples, total_sites, 3)).astype(np.float32)
    # Inject whole-block missingness so some bins are uninformative.
    ev[0, :sites, :] = 1.0
    ev[1, 2 * sites : 3 * sites, :] = 1.0
    ev[-1, :, :] = 1.0
    ws = ComponentWorkspace(
        panels,
        ev,
        genetic_map=gmap,
        windows_factory=lambda e, k, p, h: Windows(e, k, p, h, resident=True, capacity=total_sites),
    )
    return ws, gmap


def _assert_beam_parity(p_got, s_got, p_ref, s_ref):
    assert set(s_got) == set(s_ref)
    for key in s_ref:
        if key == "box_max_gap":
            # Continuous float gap; tolerance well above float64 rounding across sample chunks (AGENTS.md §2.6).
            assert_allclose(s_got[key], s_ref[key], rtol=1e-9, atol=1e-10)
        else:
            assert s_got[key] == s_ref[key], f"stat mismatch for {key}: {s_got[key]} != {s_ref[key]}"
    assert len(p_got) == len(p_ref)
    for got, ref in zip(p_got, p_ref, strict=True):
        assert got[:4] == ref[:4]
        assert_array_equal(got[4], ref[4])


@pytest.mark.parametrize("mode", ["dense", "ragged", "streamed"])
@pytest.mark.parametrize("blocks", [2, 8, 12, 19])
def test_potts_checkpointed_boundary_parity_and_bounds(monkeypatch, mode, blocks):
    """3-level cube-root _PottsBoundary matches dense potts_bin_messages across all 3 backings."""
    k = 3
    samples = 11
    row_counts = [4] * blocks if mode == "dense" else [4 + (b % 3) * 2 for b in range(blocks)]
    # Wider map exercises multi-bin surrogate blocks.
    ws, gmap = _make_mixed_workspace(447100 + blocks, row_counts, samples, sites=8, map_cm=30.0)
    wb_ref = WindowBeam(ws, None, gmap, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    X = np.tile(np.arange(k, dtype=np.int64)[:, None], (1, blocks))
    for b in range(0, blocks, 4):
        X[0, b] = 3
    haps = np.ascontiguousarray(np.repeat(X, wb_ref.bin_counts, axis=1), np.int64)
    f_ref, g_ref = potts_bin_messages(haps, wb_ref.logs, wb_ref.bin_offsets, wb_ref.rho)

    if mode == "streamed":
        monkeypatch.setattr(beam_mod, "BEAM_LOGS_CACHE_BYTES", 1)
    wb = WindowBeam(ws, None, gmap, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    if mode == "dense":
        assert wb._dense_logs is not None
    elif mode == "ragged":
        assert wb._dense_logs is None and wb._flat_logs is not None
    else:
        assert wb._dense_logs is None and wb._flat_logs is None
        assert wb._logs_nbytes == wb.informative.nbytes
        assert wb.nbytes() < wb_ref.nbytes()

    # Force checkpointing and minimal L3 slab (2 entries) so sub-sampled L3 fill executes.
    monkeypatch.setattr(beam_mod, "POTTS_MESSAGE_BYTES", 1)
    monkeypatch.setattr(beam_mod, "POTTS_FLANK_CACHE_BYTES", 1)
    ff, gg = wb.potts_messages(X, B.team(1))
    assert isinstance(ff, _PottsBoundary) and isinstance(gg, _PottsBoundary)
    assert ff.shape == f_ref.shape and gg.shape == g_ref.shape
    assert ff._max_entries == 2 and gg._max_entries == 2
    l1_bytes_f = ff._l1_data.nbytes
    if blocks >= 8:
        assert l1_bytes_f < f_ref.nbytes

    rng = np.random.default_rng(447150 + blocks)
    orders = [
        list(range(blocks + 1)),
        list(range(blocks, -1, -1)),
        rng.permutation(blocks + 1).tolist(),
    ]
    for order in orders:
        for idx in order:
            # Exact block-normalised recurrence; tolerance absorbs any float64 ULP drift (AGENTS.md §2.6).
            assert_allclose(ff[idx], f_ref[idx], rtol=1e-9, atol=1e-10)
            assert_allclose(gg[idx], g_ref[idx], rtol=1e-9, atol=1e-10)

    # Negative indexing and bounds errors.
    assert_allclose(ff[-1], f_ref[-1], rtol=1e-9, atol=1e-10)
    assert_allclose(gg[-blocks - 1], g_ref[0], rtol=1e-9, atol=1e-10)
    with pytest.raises(IndexError):
        _ = ff[blocks + 1]
    with pytest.raises(IndexError):
        _ = gg[-blocks - 2]

    # Concurrent multi-threaded reads stay thread-safe and exact.
    if blocks == 12:
        queries = list(range(blocks + 1)) * 2
        with ThreadPoolExecutor(max_workers=4) as ex:
            f_outs = list(ex.map(lambda i: ff[i], queries))
            g_outs = list(ex.map(lambda i: gg[i], queries))
        for i, fo, go in zip(queries, f_outs, g_outs, strict=True):
            assert_allclose(fo, f_ref[i], rtol=1e-9, atol=1e-10)
            assert_allclose(go, g_ref[i], rtol=1e-9, atol=1e-10)

    # copy() materialises the exact dense array, and clear() releases transient L2/L3 slabs.
    if blocks == 8:
        assert_allclose(ff.copy(), f_ref, rtol=1e-9, atol=1e-10)
        assert_allclose(gg.copy(), g_ref, rtol=1e-9, atol=1e-10)
    ff.clear()
    gg.clear()
    assert ff.nbytes == l1_bytes_f
    assert gg.nbytes == gg._l1_data.nbytes


def test_potts_dense_streamed_emissions_mode(monkeypatch):
    """When BEAM_LOGS_CACHE_BYTES is tiny but POTTS_MESSAGE_BYTES stays large, potts_messages returns dense ndarrays."""
    ws, gmap = _make_mixed_workspace(447190, [4, 5, 4, 6, 4], samples=7, sites=6)
    wb_ref = WindowBeam(ws, None, gmap, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    X = np.tile(np.arange(3, dtype=np.int64)[:, None], (1, 5))
    f_ref, g_ref = wb_ref.potts_messages(X, B.team(1))
    monkeypatch.setattr(beam_mod, "BEAM_LOGS_CACHE_BYTES", 1)
    wb_s = WindowBeam(ws, None, gmap, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    f_got, g_got = wb_s.potts_messages(X, B.team(1))
    assert isinstance(f_got, np.ndarray) and isinstance(g_got, np.ndarray)
    # Same recurrence directly over workspace.emissions; tolerance above float64 rounding (AGENTS.md §2.6).
    assert_allclose(f_got, f_ref, rtol=1e-9, atol=1e-10)
    assert_allclose(g_got, g_ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("use_shared", [False, True])
@pytest.mark.parametrize("width", [2, 3, 16])
@pytest.mark.parametrize("convention", [False, True])
def test_beam_template_tiled_exact_parity_all_log_modes(use_shared, width, convention):
    """_beam_template_budget matches dense beam_template/_beam_template_shared across cs=1, ragged cs, and log_modes."""
    syn = B.make_component(
        447200 + int(convention) + 2 * width,
        founders=6 if use_shared else 4,
        blocks=8,
        sites=8,
        samples=17,  # prime -> exercises ragged final sample chunk
        switch_rate=0.06,
        error=0.01,
        extra_rows=2,
    )
    k = 6 if use_shared else 4
    ws = B.workspace(syn)
    truth_X = np.tile(np.arange(k, dtype=np.int64)[:, None], (1, 8))
    chim_X = truth_X.copy()
    chim_X[0, 1:6] = k
    chim_X[1, 3:7] = k + 1
    wb = WindowBeam(ws, None, syn.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    # Build an auxiliary ragged backing on the same data so log_mode=2 is tested on identical inputs.
    col_off = np.r_[0, np.cumsum(1 + wb._bin_pair_counts)].astype(np.int64)
    flat_logs, _ = beam_mod.rank_table_ragged(List(ws.emissions), wb.bin_offsets, col_off)
    em_list = wb._get_emissions_list()
    first, second = unordered_pairs(k)
    states = len(first)
    quantum = float(tie_rules.quantum("refine_F", 0.0))
    haps = np.ascontiguousarray(np.repeat(chim_X, wb.bin_counts, axis=1), np.int64)
    ff, gg = potts_bin_messages(haps, wb.logs, wb.bin_offsets, wb.rho)
    # Perturb last 3 samples' flanks on an all-uninformative copy to verify inactive-sample zeroing too.
    groups_arr = np.asarray([(b, b + 1) for b in range(wb.blocks)], np.int64)
    logs_l, cc_l, cols_l, choices_l = List(), List(), List(), List()
    cur = np.zeros((wb.blocks, k), np.int64)
    unit_mp = np.full(wb.blocks, wb._max_pairs, np.int64)
    st_all = List.empty_list(beam_mod._BEAM_TABLE)
    for u in range(wb.blocks):
        p = np.arange(ws.panels[u].rows, dtype=np.int64)[:, None]
        order_u = sorted(
            range(len(p)),
            key=lambda r: (wb.leaf_content_keys[u][p[r, 0]], int(p[r, 0])),
            reverse=convention,
        )
        p = p[order_u]
        for f in range(k):
            cur[u, f] = next(r for r, row in enumerate(p) if int(row[0]) == int(chim_X[f, u]))
        lo, hi = int(wb.bin_offsets[u]), int(wb.bin_offsets[u + 1])
        lu = np.ascontiguousarray(wb.logs[:, lo:hi])
        cu = np.ascontiguousarray(haps[:, lo:hi])
        logs_l.append(lu)
        cc_l.append(np.ascontiguousarray(wb.rho[:, lo:hi]))
        cols_l.append(cu)
        choices_l.append(np.ascontiguousarray(np.repeat(p[:, 0:1], wb.bin_counts[u], axis=1), np.int64))
        st_all.append(_beam_state_tables(lu, cu, first, second))

    a, c = 1, 7
    st_slice = List.empty_list(beam_mod._BEAM_TABLE)
    for u in range(a, c):
        st_slice.append(st_all[u])
    empty_dense = np.empty((0, 0, 0), np.float64)
    empty_flat = np.empty((0, 0), np.float64)
    empty_i64 = np.empty(0, np.int64)
    empty_em = List.empty_list(beam_mod._F64_3)
    empty_rho = np.empty((0, 0), np.float64)
    empty_shared = List.empty_list(beam_mod._BEAM_TABLE)
    empty_cc = List.empty_list(beam_mod._F64_2)

    saw_cuts = False
    saw_offer = False
    for focal in (0, 1, k - 1):
        ref = (
            _beam_template_shared(
                logs_l, cc_l, states, cols_l, choices_l, first, second, focal, groups_arr,
                ff, gg, a, c, width, cur, quantum, st_slice,
            )
            if use_shared
            else beam_template(
                logs_l, cc_l, states, cols_l, choices_l, first, second, focal, groups_arr,
                ff, gg, a, c, width, cur, quantum,
            )
        )
        if int(ref[2][2]) > 0:
            saw_cuts = True
        if np.any(ref[0] >= 0) and float(ref[1]) > quantum:
            saw_offer = True
        modes = (0,) if use_shared else (0, 1, 2, 3)
        for lm in modes:
            # budget=1 forces cs=1; budget=1<<14 forces ragged multi-chunk cs on K=4/6, N=17; 1<<30 stays dense.
            for s_budget in (1, 1 << 14, 1 << 30):
                got = _beam_template_budget(
                    logs_l if lm == 0 else empty_em,
                    cc_l if lm == 0 else empty_cc,
                    wb._dense_logs if lm == 1 else empty_dense,
                    flat_logs if lm == 2 else empty_flat,
                    col_off if lm == 2 else empty_i64,
                    em_list if lm == 3 else empty_em,
                    wb.rho if lm != 0 else empty_rho,
                    wb.bin_offsets if lm != 0 else empty_i64,
                    unit_mp if lm != 0 else empty_i64,
                    np.int64(lm),
                    states,
                    cols_l,
                    choices_l,
                    first,
                    second,
                    focal,
                    groups_arr,
                    np.ascontiguousarray(ff[a]),
                    np.ascontiguousarray(gg[c]),
                    a,
                    c,
                    width,
                    cur,
                    quantum,
                    st_slice if use_shared else empty_shared,
                    use_shared,
                    np.int64(s_budget),
                )
                assert_array_equal(got[0], ref[0])
                assert_array_equal(got[2], ref[2])
                # Continuous gain and certificate entries; tolerance above float64 ULP drift (AGENTS.md §2.6).
                if np.isfinite(ref[1]):
                    assert_allclose(got[1], ref[1], rtol=1e-9, atol=1e-10)
                else:
                    assert got[1] == ref[1]
                for idx in range(len(ref[3])):
                    if np.isfinite(ref[3][idx]):
                        assert_allclose(got[3][idx], ref[3][idx], rtol=1e-9, atol=1e-10)
                    else:
                        assert got[3][idx] == ref[3][idx]
    assert saw_offer, "Fixture must exercise full forward beam loop with winning offers"
    if width == 2:
        assert saw_cuts, "Narrow width=2 must exercise beam cuts in tiled loop"


def test_beam_template_tiled_ties_mutual_dominance_and_edge_cases():
    """Verify exact tie-cohort mutual dominance (incumbent vs distinct), inactive flanks, w=0, and n=0."""
    k, n, rmax = 2, 7, 4
    first, second = unordered_pairs(k)
    states = len(first)
    mp = int(beam_mod.pair(rmax - 1, rmax - 1)) + 1
    # Unit 0: identical emissions across incumbent row 0 and distinct rows 1..3 (triggers mutual dominance
    # between incumbent and distinct children once unit 1 lets bound clear incumbent + quantum).
    log_u0 = np.zeros((n, 1, 1 + mp), dtype=np.float64)
    log_u0[:5, 0, 0] = 1.0
    log_u0[:5, 0, 1:] = -1.5
    log_u1 = log_u0.copy()
    for r in range(1, rmax):
        for r2 in range(rmax):
            log_u1[:5, 0, 1 + int(beam_mod.pair(r, r2))] = -0.2
    # Samples 5..6 are completely inactive.
    cost_u = np.full((n, 1), 0.05, dtype=np.float64)
    col_u = np.array([[0], [0]], dtype=np.int64)
    cand_u = np.arange(rmax, dtype=np.int64)[:, None]
    logs_l = List([log_u0, log_u1])
    cc_l = List([cost_u, cost_u.copy()])
    cols_l = List([col_u, col_u.copy()])
    cands_l = List([cand_u, cand_u.copy()])
    groups = np.array([[0, 1], [1, 2]], dtype=np.int64)
    cur = np.zeros((2, k), dtype=np.int64)
    fwd = np.zeros((3, n, states), dtype=np.float64)
    bwd = np.zeros((3, n, states), dtype=np.float64)
    fwd[0, :5, 1:] = -2.0
    bwd[2, :5, 1:] = -2.0
    fwd_pert = fwd.copy()
    bwd_pert = bwd.copy()
    fwd_pert[:, 5:, :] = 5e4
    bwd_pert[:, 5:, :] = -3e4
    ref = beam_template(logs_l, cc_l, states, cols_l, cands_l, first, second, 0, groups, fwd, bwd, 0, 2, 2, cur, 1e-6)
    empty_dense = np.empty((0, 0, 0), np.float64)
    empty_flat = np.empty((0, 0), np.float64)
    empty_i64 = np.empty(0, np.int64)
    empty_em = List.empty_list(beam_mod._F64_3)
    empty_rho = np.empty((0, 0), np.float64)
    empty_shared = List.empty_list(beam_mod._BEAM_TABLE)
    got = _beam_template_budget(
        logs_l, cc_l, empty_dense, empty_flat, empty_i64, empty_em, empty_rho, empty_i64, empty_i64,
        np.int64(0), states, cols_l, cands_l, first, second, 0, groups,
        np.ascontiguousarray(fwd_pert[0]), np.ascontiguousarray(bwd_pert[2]),
        0, 2, 2, cur, 1e-6, empty_shared, False, np.int64(1),
    )
    assert_array_equal(got[0], ref[0])
    assert_array_equal(got[2], ref[2])
    # Exact float parity up to ULP drift (AGENTS.md §2.6).
    assert_allclose(got[3], ref[3], rtol=1e-9, atol=1e-10)
    assert int(got[2][4]) > 0, "Identical rows must exercise pairwise mutual dominance"

    # Empty window w=0 and zero-sample n=0 stay safe without raising or crashing.
    res_w0 = _beam_template_budget(
        logs_l, cc_l, empty_dense, empty_flat, empty_i64, empty_em, empty_rho, empty_i64, empty_i64,
        np.int64(0), states, cols_l, cands_l, first, second, 0, groups,
        np.ascontiguousarray(fwd[0]), np.ascontiguousarray(bwd[0]),
        1, 1, 2, cur, 1e-6, empty_shared, False, np.int64(1),
    )
    assert res_w0[0].shape == (0,) and np.isneginf(res_w0[1])

    logs_0 = List([np.empty((0, 1, 1 + mp), np.float64)])
    cc_0 = List([np.empty((0, 1), np.float64)])
    z0 = np.empty((0, states), np.float64)
    res_n0 = _beam_template_budget(
        logs_0, cc_0, empty_dense, empty_flat, empty_i64, empty_em, empty_rho, empty_i64, empty_i64,
        np.int64(0), states, cols_l, cands_l, first, second, 0, groups,
        z0, z0, 0, 1, 2, cur, 1e-6, empty_shared, False, np.int64(1),
    )
    assert res_n0[0].shape == (1,)


@pytest.mark.parametrize("convention", [False, True])
@pytest.mark.parametrize("threads", [1, 2])
def test_window_beam_generate_all_caps_forced_and_polish_stores(monkeypatch, convention, threads):
    """End-to-end WindowBeam.generate with every RAM cap forced tiny matches dense baseline (fine + coarse + stores)."""
    syn = B.make_component(
        447300 + int(convention),
        founders=6,
        blocks=12,
        sites=8,
        samples=19,
        switch_rate=0.05,
        error=0.01,
        extra_rows=1,
    )
    ws = B.workspace(syn)
    truth_X = np.tile(np.arange(6, dtype=np.int64)[:, None], (1, 12))
    chim_X = truth_X.copy()
    chim_X[0, 3:8] = 6
    chim_X[2, 6:10] = 6
    coarse_groups = [(0, 4), (4, 8), (8, 12)]
    coarse_ctx = [truth_X[:, a:c].copy() for a, c in coarse_groups]
    templates = [("fine", 0, 4), ("fine", 2, 6), ("fine", 4, 8), ("fine", 8, 12), ("coarse", 0, 2), ("coarse", 1, 3)]

    wb_ref = WindowBeam(ws, (coarse_groups, coarse_ctx), syn.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    stores_ref = PolishStores(wb_ref)
    p_ref, s_ref = wb_ref.generate(chim_X, B.team(1), convention, templates=templates, stores=stores_ref)
    assert len(p_ref) > 0

    # Force all caps tiny: streamed emissions, checkpointed Potts, streamed templates, cs=1, 1-worker throttle.
    for attr in (
        "POTTS_MESSAGE_BYTES",
        "POTTS_FLANK_CACHE_BYTES",
        "BEAM_WAVE_FLANK_BYTES",
        "BEAM_LOGS_CACHE_BYTES",
        "BEAM_UNIT_LOGS_BYTES",
        "BEAM_TABLE_BYTES",
        "BEAM_SCRATCH_BYTES",
        "BEAM_THREAD_BYTES",
    ):
        monkeypatch.setattr(beam_mod, attr, 1)

    wb_low = WindowBeam(ws, (coarse_groups, coarse_ctx), syn.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    assert wb_low._dense_logs is None and wb_low._flat_logs is None
    budget = B.team(threads)
    potts_low = wb_low.potts_messages(chim_X, budget)
    assert isinstance(potts_low[0], _PottsBoundary) and isinstance(potts_low[1], _PottsBoundary)
    l1_f = potts_low[0]._l1_data.nbytes
    l1_g = potts_low[1]._l1_data.nbytes

    stores_low = PolishStores(wb_low)
    p_low, s_low = wb_low.generate(
        chim_X, budget, convention, templates=templates, stores=stores_low, potts=potts_low
    )
    _assert_beam_parity(p_low, s_low, p_ref, s_ref)
    # generate() finally-block must clear transient L2/L3 slabs while keeping L1 for reuse (e.g. long_repair).
    assert potts_low[0].nbytes == l1_f and potts_low[1].nbytes == l1_g

    # Warm-cache replay + partial miss on PolishStores (reuse potts_low on cold hit, fresh on mutated X).
    p_hit, s_hit = wb_low.generate(
        chim_X, budget, convention, templates=templates, stores=stores_low, potts=potts_low
    )
    assert s_hit["templates_solved"] == 0 and s_hit["templates_reused"] == len(templates)
    assert len(p_hit) == len(p_ref)

    X_part = chim_X.copy()
    X_part[4, 10] = 6
    p_part_ref, s_part_ref = wb_ref.generate(X_part, B.team(1), convention, templates=templates, stores=stores_ref)
    p_part_low, s_part_low = wb_low.generate(X_part, budget, convention, templates=templates, stores=stores_low)
    _assert_beam_parity(p_part_low, s_part_low, p_part_ref, s_part_ref)


def test_window_beam_multi_log_wave_and_table_fallback_and_mixed_r(monkeypatch):
    """Multi-wave sliced logs (1 template/wave) and table-budget fallback match dense baseline on mixed-R data."""
    ws, gmap = _make_mixed_workspace(447350, [4, 7, 4, 8, 5, 4, 6, 4], samples=14, sites=6, map_cm=25.0)
    k = 4
    X = np.tile(np.arange(k, dtype=np.int64)[:, None], (1, 8))
    X[0, 2:5] = 3
    wb = WindowBeam(ws, None, gmap, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    assert wb._dense_logs is None and wb._flat_logs is not None
    templates = [("fine", 0, 3), ("fine", 2, 5), ("fine", 4, 7), ("fine", 5, 8)]
    # Reverse template order to exercise monotonic Potts scan sorting.
    p_ref, s_ref = wb.generate(X, B.team(1), False, templates=templates)
    one_tpl_bytes = max(
        sum(8 * wb.n_samples * int(wb.bin_counts[u]) * (2 + int(wb._bin_pair_counts[wb.bin_offsets[u]])) for u in range(a, c))
        for _, a, c in templates
    )
    monkeypatch.setattr(beam_mod, "BEAM_UNIT_LOGS_BYTES", one_tpl_bytes)
    monkeypatch.setattr(beam_mod, "BEAM_TABLE_BYTES", 1)
    monkeypatch.setattr(beam_mod, "POTTS_MESSAGE_BYTES", 1)
    monkeypatch.setattr(beam_mod, "BEAM_WAVE_FLANK_BYTES", 1)
    p_got, s_got = wb.generate(X, B.team(1), False, templates=list(reversed(templates)))
    assert {(o[:4], tuple(o[4].tolist())) for o in p_got} == {(o[:4], tuple(o[4].tolist())) for o in p_ref}
    assert s_got["changed"] == s_ref["changed"]


def test_sweep_engine_polish_parity_under_forced_checkpointed_potts(monkeypatch):
    """SweepEngine.converge(polish=True) returns identical panel and F with forced checkpointed Potts & tiled beam."""
    syn = B.make_component(447400, founders=4, blocks=10, sites=6, samples=16, switch_rate=0.05, extra_rows=1)
    ws = B.workspace(syn, resident=True)
    X0 = np.tile(np.arange(4, dtype=np.int64)[:, None], (1, 10))
    X0[0, 3:7] = 4
    eng_ref = B.engine(ws, polish=True)
    fit_ref = eng_ref.converge(X0, "pol_ref", B.team(1), polish=True)

    for attr in ("POTTS_MESSAGE_BYTES", "BEAM_LOGS_CACHE_BYTES", "BEAM_UNIT_LOGS_BYTES", "BEAM_SCRATCH_BYTES"):
        monkeypatch.setattr(beam_mod, attr, 1)
    eng_low = B.engine(ws, polish=True)
    fit_low = eng_low.converge(X0, "pol_low", B.team(1), polish=True)
    assert_array_equal(fit_low.rows, fit_ref.rows)
    # Exact polish objective F; tolerance above float64 rounding (AGENTS.md §2.6).
    assert_allclose(float(fit_low.summary.F), float(fit_ref.summary.F), rtol=1e-9, atol=1e-10)


def test_window_beam_ref_alt_swap_equivariance_under_tiling(monkeypatch):
    """Swapping 0/1 alleles (with search_alleles_reversed) preserves WindowBeam proposals under tiled/streamed mode."""
    syn = B.make_component(447450, founders=4, blocks=8, sites=6, samples=13, switch_rate=0.05, extra_rows=1)
    ws_a = B.workspace(syn)
    # Swap 0<->1 in panel alleles and dosage 0<->2 in centred evidence.
    swapped_panels = []
    for p in syn.panels:
        inf = p.inference.copy()
        m0 = inf == 0
        m1 = inf == 1
        inf[m0] = 1
        inf[m1] = 0
        swapped_panels.append(
            PreparedPanel(
                p.block, p.site_start, p.positions, p.kept, inf, inf, 1.0 - p.alt_probability, p.support
            )
        )
    ev_b = np.ascontiguousarray(syn.evidence[:, :, ::-1])
    syn_b = syn.__class__(
        tuple(swapped_panels), ev_b, syn.genetic_map, syn.component, 1 - syn.founders_true, syn.diplotypes, syn.positions
    )
    ws_b = B.workspace(syn_b)
    ws_b.search_alleles_reversed = True
    X = np.tile(np.arange(4, dtype=np.int64)[:, None], (1, 8))
    X[0, 2:6] = 4

    for attr in ("POTTS_MESSAGE_BYTES", "BEAM_LOGS_CACHE_BYTES", "BEAM_UNIT_LOGS_BYTES", "BEAM_SCRATCH_BYTES"):
        monkeypatch.setattr(beam_mod, attr, 1)
    wb_a = WindowBeam(ws_a, None, syn.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    wb_b = WindowBeam(ws_b, None, syn_b.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    p_a, s_a = wb_a.generate(X, B.team(1), False)
    p_b, s_b = wb_b.generate(X, B.team(1), False)
    _assert_beam_parity(p_a, s_a, p_b, s_b)


def test_bounded_map_caps_concurrency_and_preserves_order():
    """_bounded_map limits simultaneous active workers to max_workers and preserves input order."""
    lock = threading.Lock()
    active = 0
    peak = 0

    class _PoolBudget:
        def threads(self):
            return 8

        def scope(self, cores=None):
            return threading.Lock()

        def map(self, fn, items):
            with ThreadPoolExecutor(max_workers=len(items)) as ex:
                return list(ex.map(fn, items))

    def work(x):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        return x * x

    items = list(range(12))
    out = _bounded_map(_PoolBudget(), work, items, max_workers=3)
    assert out == [x * x for x in items]
    assert peak <= 3
    assert _bounded_map(_PoolBudget(), work, items, max_workers=1) == [x * x for x in items]


def test_costs_scratch_bytes_and_window_store_track_bytes_at_ref_scale():
    """Verify bounded RAM formulas at L=1M, B=4000, N=2500, K=30, T=76 and WINDOW_STORE_TRACK_BYTES == 112."""
    assert parameters.WINDOW_STORE_TRACK_BYTES == 112

    b, n, k, t = 4000, 2500, 30, 76
    stored_potts = potts_message_bytes(b, n, k, include_scratch=False)
    total_potts = potts_message_bytes(b, n, k, include_scratch=True)
    dense_potts = 16 * (b + 1) * n * (k * (k + 1) // 2)
    assert dense_potts > 70_000_000_000
    assert stored_potts < 512 << 20, f"L1 Potts checkpoints too large: {stored_potts / (1 << 20):.1f} MiB"
    assert total_potts < 1 << 30, f"Total Potts + scratch too large: {total_potts / (1 << 20):.1f} MiB"

    fine_work = beam_working_bytes(n, k, 12, 1, 64, t, max_pairs=465)
    long_work = beam_working_bytes(n, k, 64, 5, 16, t, max_pairs=465)
    assert fine_work <= beam_mod.BEAM_SCRATCH_BYTES
    assert long_work <= beam_mod.BEAM_SCRATCH_BYTES

    # Extreme K forces worker throttling below requested threads while staying within BEAM_SCRATCH_BYTES.
    per_w, workers = beam_per_thread_bytes(1000, 250, 12, 1, 64, 76, max_pairs=31_375)
    assert workers < 76
    assert workers * per_w <= beam_mod.BEAM_SCRATCH_BYTES or workers == 1

    # costs.fit_bytes accounts for bounded Potts messages when polish=True (not 74.4 GB!).
    ws_stub = SimpleNamespace(
        blocks=b, samples=n, message_step=checkpoints.CHECKPOINT_BLOCKS, windows=SimpleNamespace(window_bytes=lambda: 0)
    )
    fb_no = costs.fit_bytes(ws_stub, k, False, 100, polish=False)
    fb_pol = costs.fit_bytes(ws_stub, k, False, 100, polish=True)
    # Polish also widens fit_bytes's lookahead/chain transient span from 48 to 64 blocks (2 * 16 boundaries).
    extra_span = 8 * n * (k * (k + 1) // 2) * 2 * (64 - 48)
    # A positive context-free repair recovers counted flanks while retaining
    # the ordinary messages. Its guard checkpoints carried prefixes every 16 blocks.
    step = checkpoints.CHECKPOINT_BLOCKS
    checkpoints_per_set = 1 + (b + step - 1) // step
    guard_boundaries = 4 * checkpoints_per_set + 2 * ((b + 15) // 16) + 2 * checkpoints.CACHE_SEGMENTS * (step + 1)
    extra_guard = 8 * n * (guard_boundaries * (k * (k + 1) // 2) + 2 * b)
    assert fb_pol - fb_no == total_potts + extra_span + extra_guard
    guarded = costs.fit_bytes(ws_stub, k, True, 100, polish=True)
    assert guarded - costs.fit_bytes(ws_stub, k, True, 100) == total_potts + extra_span

    # costs.component_bytes drops the duplicate 37.3 GB beam_table above BEAM_LOGS_CACHE_BYTES.
    panels = [SimpleNamespace(sites=250, rows=k, inference=None, kept=None) for _ in range(b)]
    cb = costs.component_bytes(panels, n, surrogate_max_bins_per_block=1)
    assert cb < 75 << 30, f"component_bytes should omit duplicate 37.3 GB beam_table, got {cb / (1 << 30):.1f} GiB"
    # component_task_bytes polish overhead beyond pre-existing search_store_bytes stays bounded
    # (16 * (potts_total + 256 MiB wave) ~ 17.3 GiB vs old uncheckpointed 1.19 TB Potts + ~500 GB beam).
    ctb_pol = costs.component_task_bytes(
        panels, n, k, RefinementParameters(polish=True, surrogate_max_bins_per_block=1), context=None, cores=t
    )
    ctb_no = costs.component_task_bytes(
        panels, n, k, RefinementParameters(polish=False, surrogate_max_bins_per_block=1), context=None, cores=t
    )
    ctb_pol_1 = costs.component_task_bytes(
        panels,
        n,
        k,
        RefinementParameters(polish=True, surrogate_max_bins_per_block=1, alternative_branches=1),
        context=None,
        cores=t,
    )
    ctb_no_1 = costs.component_task_bytes(
        panels,
        n,
        k,
        RefinementParameters(polish=False, surrogate_max_bins_per_block=1, alternative_branches=1),
        context=None,
        cores=t,
    )
    from haplotype_reconstruction.science.assembly.refinement.polish_cache import search_store_bytes
    from haplotype_reconstruction.science.assembly.refinement.proposals import window_templates

    tpl = window_templates(
        b,
        None,
        fine_window=parameters.FINE_WINDOW_MIN,
        coarse_window=parameters.COARSE_WINDOW_MIN,
    )
    ps = max(
        search_store_bytes(k, b, tpl, long_window=lw, long_correction=parameters.LONG_CORRECTION_MIN)
        for lw in range(parameters.LONG_WINDOW_MIN, parameters.LONG_WINDOW_MAX + 1)
    )
    assert ctb_pol_1 - ctb_no_1 - ps < 4 << 30, f"1-fit polish beam/potts delta: {(ctb_pol_1 - ctb_no_1 - ps) / (1 << 30):.2f} GiB"
    assert ctb_pol - ctb_no - 16 * ps < 24 << 30, f"16-fit polish beam/potts delta: {(ctb_pol - ctb_no - 16 * ps) / (1 << 30):.2f} GiB"

    # WindowBeam.scratch_bytes uses bounded Potts and wave budgets (far below 300+ GB).
    syn = B.make_component(447500, founders=3, blocks=4, sites=5, samples=6, extra_rows=1)
    wb = WindowBeam(B.workspace(syn), None, syn.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    assert wb.scratch_bytes(3, 1) > 0


def test_checkpoints_lazy_flanks_reversed_boundary_parity():
    """Verify I47-09b lazy_flanks() also matches dense reversed clamped BoundaryMessages."""
    syn = B.make_component(447550, founders=3, blocks=10, sites=5, samples=8, switch_rate=0.05, extra_rows=1)
    ws_d = B.workspace(syn, resident=True, message_step=1)
    ws_c = B.workspace(syn, resident=True, message_step=2)
    eng_d = B.engine(ws_d)
    eng_c = B.engine(ws_c)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    fwd_d, *_ = eng_d._full_messages(X, False, budget)
    fwd_c, *_ = eng_c._full_messages(X, False, budget)
    entering = eng_c.boundary_costs(len(X), budget)
    rev_d = fwd_d.reversed(entering).lazy_flanks()
    rev_c = fwd_c.reversed(entering).lazy_flanks(max_bytes=1)
    assert isinstance(rev_c, checkpoints._LazyFlanks)
    for i in range(11):
        # Clamped reversed checkpoint matches dense reversed boundary (AGENTS.md §2.6).
        assert_allclose(rev_c[i], rev_d[i], rtol=1e-9, atol=1e-10)
    rev_c.clear()
    assert len(rev_c._cache) == 0 and rev_c._source is None


def test_zero_undeclared_overloads_and_no_duplicates_in_beam():
    """Every compiled refinement.beam kernel matches its declared overloads with zero duplicates."""
    checked = 0
    for decl in core_kernels.declarations():
        if decl.module != beam_mod.__name__ or not decl.overloads:
            continue
        assert len(decl.overloads) == len(set(decl.overloads)), f"duplicate overloads on {decl.function}"
        undeclared = set(decl.dispatcher.overloads) - set(decl.overloads)
        assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"
        checked += 1
    assert checked > 0


# --------------------------------------------------------------------------- ADV47-01 regressions
def test_adv47_01_01_wave_lists_dense_and_gapped_parity(monkeypatch):
    """Wave typed Lists have length O(|wave_units|) (not B) on sliced, shared, and streamed gapped waves."""
    blocks = 24
    ws, gmap = _make_mixed_workspace(447701, [6] * blocks, samples=10, sites=6, map_cm=20.0)
    k = 6
    X = np.tile(np.arange(k, dtype=np.int64)[:, None], (1, blocks))
    X[0, 1] = 5
    X[1, 11] = 4
    X[2, 21] = 3
    # Gapped templates (leaving wide unused holes) across direct, shared (K=6), and streamed paths.
    templates = [("fine", 0, 2), ("fine", 10, 12), ("fine", 20, 22)]
    wb = WindowBeam(ws, None, gmap, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    p_ref, s_ref = wb.generate(X, B.team(1), False, templates=templates)

    seen_lens: list[int] = []
    orig_budget = beam_mod._beam_template_budget
    orig_shared = beam_mod._beam_template_shared
    orig_dense = beam_mod.beam_template

    def wrap_budget(*args, **kwargs):
        seen_lens.append(len(args[11]))  # cols typed List
        return orig_budget(*args, **kwargs)

    def wrap_shared(*args, **kwargs):
        seen_lens.append(len(args[3]))  # cols typed List
        return orig_shared(*args, **kwargs)

    def wrap_dense(*args, **kwargs):
        seen_lens.append(len(args[3]))  # cols typed List
        return orig_dense(*args, **kwargs)

    monkeypatch.setattr(beam_mod, "_beam_template_budget", wrap_budget)
    monkeypatch.setattr(beam_mod, "_beam_template_shared", wrap_shared)
    monkeypatch.setattr(beam_mod, "beam_template", wrap_dense)

    # 1. Sliced + shared path, all 3 gapped templates in one wave: len(cols) == 6 << 24.
    seen_lens.clear()
    p_all, s_all = wb.generate(X, B.team(1), False, templates=templates)
    assert seen_lens and max(seen_lens) == 6
    _assert_beam_parity(p_all, s_all, p_ref, s_ref)

    # 2. Sliced 1-template/wave + table fallback (direct path): len(cols) == 2 << 24.
    unit_b = max(
        8 * wb.n_samples * int(wb.bin_counts[u]) * (2 + wb._max_pairs) for u in range(blocks)
    )
    monkeypatch.setattr(beam_mod, "BEAM_UNIT_LOGS_BYTES", 2 * unit_b)
    monkeypatch.setattr(beam_mod, "BEAM_TABLE_BYTES", 1)
    monkeypatch.setattr(beam_mod, "POTTS_MESSAGE_BYTES", 1)
    seen_lens.clear()
    p_one, s_one = wb.generate(X, B.team(1), False, templates=templates)
    assert seen_lens and max(seen_lens) == 2
    _assert_beam_parity(p_one, s_one, p_ref, s_ref)

    # 3. Streamed path with gapped templates + lazy Potts 1 template/flank wave: len(cols) == 2 << 24.
    monkeypatch.setattr(beam_mod, "BEAM_UNIT_LOGS_BYTES", 1)
    monkeypatch.setattr(beam_mod, "BEAM_WAVE_FLANK_BYTES", 1)
    seen_lens.clear()
    p_st, s_st = wb.generate(X, B.team(1), False, templates=templates)
    assert seen_lens and max(seen_lens) == 2
    _assert_beam_parity(p_st, s_st, p_ref, s_ref)


def test_adv47_01_02_potts_backward_l3_linear_steps_and_descending_fetch(monkeypatch):
    """_PottsBoundary holds full L2 interior (r - 1) so ascending gg reads take <= 3 B block steps total."""
    blocks = 64  # r = 4, r - 1 = 3 > 2
    ws, gmap = _make_mixed_workspace(447702, [3] * blocks, samples=6, sites=4, map_cm=15.0)
    wb = WindowBeam(ws, None, gmap, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    X = np.tile(np.arange(3, dtype=np.int64)[:, None], (1, blocks))
    f_ref, g_ref = wb.potts_messages(X, B.team(1))
    assert isinstance(f_ref, np.ndarray) and isinstance(g_ref, np.ndarray)

    monkeypatch.setattr(beam_mod, "POTTS_MESSAGE_BYTES", 1)
    monkeypatch.setattr(beam_mod, "POTTS_FLANK_CACHE_BYTES", 1)
    ff, gg = wb.potts_messages(X, B.team(1))
    assert ff._r == 4 and gg._r == 4
    assert ff._max_entries == 3 and gg._max_entries == 3

    steps_g = blocks  # include initial L1 sweep in potts_messages
    orig_adv_g = gg._advance

    def count_adv_g(init_msg, start_b, end_b, bounds_out, out_buf):
        nonlocal steps_g
        steps_g += int(end_b - start_b)
        return orig_adv_g(init_msg, start_b, end_b, bounds_out, out_buf)

    monkeypatch.setattr(gg, "_advance", count_adv_g)
    for idx in range(blocks + 1):
        # Exact recurrence; tolerance absorbs float64 ULP drift (AGENTS.md §2.6).
        assert_allclose(gg[idx], g_ref[idx], rtol=1e-9, atol=1e-10)
    assert steps_g <= 3 * blocks, f"expected <= {3 * blocks} backward steps, got {steps_g}"

    # potts_message_bytes reflects l3_entries = min(b - 1, r - 1) even when POTTS_FLANK_CACHE_BYTES is tiny.
    monkeypatch.setattr(beam_mod, "BEAM_WAVE_FLANK_BYTES", 1)
    pb = 8 * wb.n_samples * 6
    # B=64, r=4, s1=16 -> n1=5, n2=5, l3=3, wave=2
    expected = (2 * 5 + 2 * 5 + 2 * 3 + 2) * pb
    assert potts_message_bytes(blocks, wb.n_samples, 3) == expected

    # _fetch_wave_flanks reads gg endpoints in descending order.
    gg.clear()
    seen_c: list[int] = []
    gg_cls_get = _PottsBoundary.__getitem__

    def spy_get(self, index):
        if self is gg:
            seen_c.append(int(index))
        return gg_cls_get(self, index)

    monkeypatch.setattr(_PottsBoundary, "__getitem__", spy_get)
    monkeypatch.setattr(beam_mod, "BEAM_WAVE_FLANK_BYTES", 1 << 20)
    wb.generate(X, B.team(1), False, templates=[("fine", 0, 2), ("fine", 2, 5), ("fine", 5, 9)], potts=(ff, gg))
    assert seen_c == [9, 5, 2]


def test_adv47_01_03_bounded_map_live_budget_never_skips_bucketing():
    """Live dynamic budgets stay bucketed even when max_workers >= initial threads or threads == 1."""
    lock = threading.Lock()
    active = 0
    peak = 0
    map_calls = 0

    class _LiveBudget:
        live = True

        def __init__(self, initial: int):
            self._t = initial
            self.scopes: list[int | None] = []

        def threads(self):
            return self._t

        def scope(self, cores=None):
            self.scopes.append(cores)
            return threading.Lock()

        def map(self, fn, items):
            nonlocal map_calls
            map_calls += 1
            # Simulate sibling polish fits finishing mid-wave: spawn len(items) concurrent workers!
            with ThreadPoolExecutor(max_workers=max(1, len(items))) as ex:
                return list(ex.map(fn, items))

    def work(x):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        return x + 1

    items = list(range(12))
    # max_workers == initial threads == 2 on a live budget must still bucket into 2 workers.
    b2 = _LiveBudget(initial=2)
    assert _bounded_map(b2, work, items, max_workers=2) == [x + 1 for x in items]
    assert peak <= 2

    # max_workers == 1 on a live budget runs sequentially under scope(1) without calling budget.map.
    peak = 0
    map_calls = 0
    b1 = _LiveBudget(initial=1)
    assert _bounded_map(b1, work, items, max_workers=1) == [x + 1 for x in items]
    assert peak == 1 and map_calls == 0 and b1.scopes == [1]


def test_adv47_01_04_and_05_potts_exception_safety_from_l3_and_nbytes(monkeypatch):
    """_PottsBoundary resets tags on failure, drops L3 before realloc on from_l3, and locks nbytes; cc_l is counted."""
    blocks = 64  # r = 4, r^2 = 16 -> multiple L1 segments
    ws, gmap = _make_mixed_workspace(447704, [3] * blocks, samples=6, sites=4, map_cm=15.0)
    wb = WindowBeam(ws, None, gmap, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    X = np.tile(np.arange(3, dtype=np.int64)[:, None], (1, blocks))
    f_ref, _ = wb.potts_messages(X, B.team(1))
    monkeypatch.setattr(beam_mod, "POTTS_MESSAGE_BYTES", 1)
    ff, _ = wb.potts_messages(X, B.team(1))

    # Populate L1 segment 0, then fail while building L1 segment 1 (L2 miss).
    _ = ff[4]
    assert ff._l2_tag == 0
    orig_adv = ff._advance
    fail_once = {"flag": True}

    def fail_on_seg1(init_msg, start_b, end_b, bounds_out, out_buf):
        if fail_once["flag"] and start_b == 16 and end_b == 32:
            fail_once["flag"] = False
            raise MemoryError("simulated L2 OOM")
        return orig_adv(init_msg, start_b, end_b, bounds_out, out_buf)

    monkeypatch.setattr(ff, "_advance", fail_on_seg1)
    with pytest.raises(MemoryError):
        _ = ff[20]
    assert ff._l2_tag == -1 and ff._l2_bounds is None
    # Subsequent reuse on segment 0 succeeds without KeyError on stale _l2_tag.
    assert_allclose(ff[5], f_ref[5], rtol=1e-9, atol=1e-10)

    # Simulate failure on L3 miss -> _l3_tag reset to (-1, -1).
    ff.clear()
    fail_l3 = {"flag": True}

    def fail_on_l3(init_msg, start_b, end_b, bounds_out, out_buf):
        if fail_l3["flag"] and start_b == 0 and end_b == 3:
            fail_l3["flag"] = False
            raise MemoryError("simulated L3 OOM")
        return orig_adv(init_msg, start_b, end_b, bounds_out, out_buf)

    monkeypatch.setattr(ff, "_advance", fail_on_l3)
    with pytest.raises(MemoryError):
        _ = ff[2]
    assert ff._l3_tag == (-1, -1) and ff._l3_data is None
    assert_allclose(ff[2], f_ref[2], rtol=1e-9, atol=1e-10)

    # ADV47-01-05: force from_l3=True (shrink _max_entries to 1) and verify _l3_data is released before _advance.
    ff.clear()
    ff._max_entries = 1
    saw_none_on_from_l3 = []

    def check_l3_released(init_msg, start_b, end_b, bounds_out, out_buf):
        if start_b == 1 and end_b == 2:
            saw_none_on_from_l3.append(ff._l3_data is None)
        return orig_adv(init_msg, start_b, end_b, bounds_out, out_buf)

    monkeypatch.setattr(ff, "_advance", check_l3_released)
    assert_allclose(ff[1], f_ref[1], rtol=1e-9, atol=1e-10)
    assert_allclose(ff[2], f_ref[2], rtol=1e-9, atol=1e-10)
    assert saw_none_on_from_l3 == [True]
    ff._max_entries = 3
    monkeypatch.setattr(ff, "_advance", orig_adv)

    # Concurrent nbytes() with clear() and reads never raises AttributeError.
    stop = threading.Event()
    errs: list[Exception] = []

    def reader():
        try:
            i = 0
            while not stop.is_set():
                _ = ff[i % (blocks + 1)]
                if i % 5 == 0:
                    ff.clear()
                i += 1
        except Exception as exc:
            errs.append(exc)

    t = threading.Thread(target=reader)
    t.start()
    try:
        for _ in range(300):
            assert ff.nbytes >= ff._l1_data.nbytes
    finally:
        stop.set()
        t.join()
    assert not errs

    # unit_log_nbytes counts cc_l: (2 + mp), not (1 + mp).
    bu = int(wb.bin_counts[0])
    mp = int(wb._max_pairs)
    old_sz = 8 * wb.n_samples * bu * (1 + mp)
    new_sz = 8 * wb.n_samples * bu * (2 + mp)
    modes_seen: list[int] = []
    orig_tb = beam_mod._beam_template_budget

    def spy_tb(*args, **kwargs):
        modes_seen.append(int(args[9]))
        return orig_tb(*args, **kwargs)

    monkeypatch.setattr(beam_mod, "_beam_template_budget", spy_tb)
    monkeypatch.setattr(beam_mod, "BEAM_UNIT_LOGS_BYTES", old_sz)
    wb.generate(X, B.team(1), False, templates=[("fine", 0, 1)])
    assert modes_seen and all(m != 0 for m in modes_seen)
    modes_seen.clear()
    monkeypatch.setattr(beam_mod, "BEAM_UNIT_LOGS_BYTES", new_sz)
    monkeypatch.setattr(beam_mod, "POTTS_MESSAGE_BYTES", 1)
    wb.generate(X, B.team(1), False, templates=[("fine", 0, 1)])
    assert modes_seen and all(m == 0 for m in modes_seen)


def test_adv47_01_06_lazy_flanks_negative_and_bounds():
    """_LazyFlanks.__getitem__ normalizes negative indices and raises IndexError outside [0, B]."""
    syn = B.make_component(447706, founders=3, blocks=8, sites=4, samples=6, switch_rate=0.05, extra_rows=1)
    eng_d = B.engine(B.workspace(syn, resident=True, message_step=1))
    eng_c = B.engine(B.workspace(syn, resident=True, message_step=2))
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    fwd_d, *_ = eng_d._full_messages(X, False, budget)
    fwd_c, *_ = eng_c._full_messages(X, False, budget)
    entering = eng_c.boundary_costs(len(X), budget)
    for dense_v, lazy_v in (
        (fwd_d.lazy_flanks(), fwd_c.lazy_flanks(max_bytes=1)),
        (fwd_d.reversed(entering).lazy_flanks(), fwd_c.reversed(entering).lazy_flanks(max_bytes=1)),
    ):
        assert_allclose(lazy_v[-1], dense_v[-1], rtol=1e-9, atol=1e-10)
        assert_allclose(lazy_v[-9], dense_v[0], rtol=1e-9, atol=1e-10)
        with pytest.raises(IndexError):
            _ = lazy_v[9]
        with pytest.raises(IndexError):
            _ = lazy_v[-10]
        lazy_v.clear()


def test_adv47_01_07_08_09_costs_concurrent_flanks_monotonic_and_beam_total():
    """Verify costs.py fixes: concurrent fwd/bwd _LazyFlanks + private windows, monotonic beam_table, intermediate m."""
    # 07: fit_bytes doubles CACHE_SEGMENTS and adds two segment-sized private streaming windows (<= 2 * window_bytes).
    b, n, k = 32, 200, 6
    q = k * (k + 1) // 2
    offsets = np.arange(0, (b + 1) * 10, 10, dtype=np.int64)
    win_stub = SimpleNamespace(window_bytes=lambda: 1_000_000, capacity=200, partial_capacity=0)
    ws_chk = SimpleNamespace(blocks=b, samples=n, message_step=4, offsets=offsets, windows=win_stub)
    ws_res = SimpleNamespace(
        blocks=b, samples=n, message_step=4, offsets=offsets, windows=SimpleNamespace(window_bytes=lambda: 0)
    )
    ws_dense = SimpleNamespace(blocks=b, samples=n, message_step=1, offsets=offsets, windows=win_stub)
    diff_stream = costs.fit_bytes(ws_chk, k, False, 10) - costs.fit_bytes(ws_res, k, False, 10)
    # 1 leased window + 2 segment-sized private windows (seg_sites=40 < capacity=200).
    expected_seg = n * 40 * 28 + 40 * 8 + n * 1 * 32
    assert diff_stream == 1_000_000 + 2 * expected_seg
    assert costs.fit_bytes(ws_dense, k, False, 10) - costs.fit_bytes(
        SimpleNamespace(blocks=b, samples=n, message_step=1, offsets=offsets, windows=SimpleNamespace(window_bytes=lambda: 0)),
        k, False, 10,
    ) == 1_000_000
    # Stub without offsets falls back to 2 * window_bytes().
    ws_no_off = SimpleNamespace(blocks=b, samples=n, message_step=4, windows=SimpleNamespace(window_bytes=lambda: 5000))
    assert costs.fit_bytes(ws_no_off, k, False, 10) - costs.fit_bytes(ws_res, k, False, 10) == 15_000

    # 07: guarded CACHE_SEGMENTS term doubles on checkpointed fit_bytes (unguarded = 2*2*5 vs 1*2*5).
    ws_step4_no_win = SimpleNamespace(blocks=b, samples=n, message_step=4, windows=SimpleNamespace(window_bytes=lambda: 0))
    fb_u = costs.fit_bytes(ws_step4_no_win, k, False, 0)
    ncheck = len(checkpoints.boundaries(b, 4))
    expected_u = 8 * (ncheck * 2 + 2 * 1 * checkpoints.CACHE_SEGMENTS * 5) * n * q + 8 * n * q * (9 * k + 96) + (32 << 20)
    assert fb_u == expected_u

    # 08: component_bytes has no non-monotonic cliff across BEAM_LOGS_CACHE_BYTES.
    panels_08 = [SimpleNamespace(sites=10, rows=7, inference=None, kept=None) for _ in range(1000)]
    cb_1 = costs.component_bytes(panels_08, 1000, surrogate_max_bins_per_block=1)
    cb_5 = costs.component_bytes(panels_08, 1000, surrogate_max_bins_per_block=5)
    assert cb_5 > cb_1

    # 09: intermediate m = 2 with remainder cores (16, 15) exceeds endpoint max at cores=31, alt=16.
    # Also verify raw_beam_logs uses (2 + R(R+1)//2) and raw_beam_tables takes max with coarse_bins.
    panels_09 = [SimpleNamespace(sites=2, rows=2, inference=None, kept=None) for _ in range(6)]
    cfg_p1 = RefinementParameters(polish=True, alternative_branches=1, surrogate_max_bins_per_block=5)
    cfg_p0 = RefinementParameters(polish=False, alternative_branches=1, surrogate_max_bins_per_block=5)
    from haplotype_reconstruction.science.assembly.refinement.polish_cache import search_store_bytes
    from haplotype_reconstruction.science.assembly.refinement.proposals import window_templates

    groups_09 = [(0, 6)]
    paths_09 = [np.zeros((2, 6), np.int64)]
    ctx_09 = (groups_09, paths_09)
    n_09, k_09, q_09 = 4, 2, 3
    ctb_on = costs.component_task_bytes(panels_09, n_09, k_09, cfg_p1, context=ctx_09, cores=1)
    ctb_off = costs.component_task_bytes(panels_09, n_09, k_09, cfg_p0, context=ctx_09, cores=1)
    tpl_09 = window_templates(6, groups_09, fine_window=parameters.FINE_WINDOW_MIN, coarse_window=parameters.COARSE_WINDOW_MIN)
    ps_09 = max(
        search_store_bytes(k_09, 6, tpl_09, long_window=lw, long_correction=parameters.LONG_CORRECTION_MIN)
        for lw in range(parameters.LONG_WINDOW_MIN, parameters.LONG_WINDOW_MAX + 1)
    )
    exp_logs = 6 * 8 * n_09 * (2 + 2 * 3 // 2) * 2
    exp_tabs = max(6 * 8 * n_09 * ((2 + 1) * q_09 + 5 * 4), 8 * n_09 * ((12 + 1) * q_09 + 5 * 144))
    assert ctb_on - ctb_off == ps_09 + potts_message_bytes(6, n_09, k_09) + exp_logs + exp_tabs
    # With cores=31, alt=16 and large N so beam dominates proposal/score: m=2 (16, 15) must exceed endpoints.
    # Verify exact monotonic jump between alt=1 (m=1 only) and alt=16 (includes m=2..16 with remainder cores).
    n_big = 200_000
    p_big = [SimpleNamespace(sites=2, rows=2, inference=None, kept=None) for _ in range(12)]
    d1 = costs.component_task_bytes(
        p_big, n_big, 2, RefinementParameters(polish=True, alternative_branches=1, surrogate_max_bins_per_block=1), context=None, cores=31
    ) - costs.component_task_bytes(
        p_big, n_big, 2, RefinementParameters(polish=False, alternative_branches=1, surrogate_max_bins_per_block=1), context=None, cores=31
    )
    d2 = costs.component_task_bytes(
        p_big, n_big, 2, RefinementParameters(polish=True, alternative_branches=2, surrogate_max_bins_per_block=1), context=None, cores=31
    ) - costs.component_task_bytes(
        p_big, n_big, 2, RefinementParameters(polish=False, alternative_branches=2, surrogate_max_bins_per_block=1), context=None, cores=31
    )
    d16 = costs.component_task_bytes(
        p_big, n_big, 2, RefinementParameters(polish=True, alternative_branches=16, surrogate_max_bins_per_block=1), context=None, cores=31
    ) - costs.component_task_bytes(
        p_big, n_big, 2, RefinementParameters(polish=False, alternative_branches=16, surrogate_max_bins_per_block=1), context=None, cores=31
    )
    assert d16 >= d2 >= d1


def test_adv47_01_10_score_candidates_indexed_clears_on_exception(monkeypatch):
    """_score_candidates_indexed clears checkpointed fwd/bwd in finally when scoring raises."""
    from haplotype_reconstruction.science.assembly.refinement import fit as fit_mod

    syn = B.make_component(447710, founders=3, blocks=8, sites=4, samples=6, switch_rate=0.05, extra_rows=1)
    ws = B.workspace(syn, resident=True, message_step=2)
    eng = B.engine(ws)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, _, _, _, bscale = eng._full_messages(X, False, budget)
    win = eng.window(eng.forward, 3, budget)
    haps = eng.forward.haps(X)

    def boom(*args, **kwargs):
        assert fwd._source is not None and bwd._source is not None
        raise RuntimeError("injected wave error")

    monkeypatch.setattr(fit_mod.gains_kernels, "candidate_gains_indexed", boom)
    with pytest.raises(RuntimeError, match="injected wave error"):
        eng._score_candidates_indexed(haps, eng.forward, win, fwd, bwd, bscale, [(1, 2, 0, np.array([0], np.int64))], budget)
    assert fwd._source is None and bwd._source is None


def test_adv47_01_11_12_and_cross_shard_2_ledger_and_held_inflight():
    """_FitTokenDict supports |=/|/fromkeys/ndarray __eq__; FitLedger interns PanelKeys; _hold uses _FitTokenDict."""
    from haplotype_reconstruction.science.assembly.refinement import count, ledger

    pk1 = ((0, 300, 1, 2), (4, 5, 6, 7))
    pk2 = ((0, 300, 1, 2), (8, 9, 10, 11))  # shares row 0 with pk1
    t1 = ("f1", pk1)
    t2 = ("f2", pk2, 1)
    d = ledger._FitTokenDict()
    d |= {t1: np.array([1.0, 2.0])}
    assert t1 in d
    for sk in dict.keys(d):
        assert isinstance(sk[1], bytes) and len(sk[1]) == 32
    d2 = d | {t2: np.array([3.0, 4.0])}
    assert isinstance(d2, ledger._FitTokenDict) and t1 in d2 and t2 in d2 and t2 not in d
    assert d == ledger._FitTokenDict({t1: np.array([1.0, 2.0])})
    assert d != ledger._FitTokenDict({t1: np.array([1.0, 9.0])})
    fk = ledger._FitTokenDict.fromkeys([t1, t2], "ok")
    assert isinstance(fk, ledger._FitTokenDict) and fk[t1] == "ok" and fk[t2] == "ok"
    for sk in dict.keys(fk):
        assert isinstance(sk[1], bytes) and len(sk[1]) == 32

    # ADV47-01-12: sibling FitLedger fields/values store _InternedPanel handles, not raw PanelKey tuples.
    fl = ledger.FitLedger()
    fl.invocations["f1"] = pk1
    fl.invocation_tokens["f1"] = t1
    fl.invocation_tokens["f2"] = t2
    fl.chosen_panels[t1] = pk2
    fl.forced_count_choices["c1"] = pk1
    fl.chosen_count_panels["c1"] = pk2
    fl.requests.append(t1)
    fl.requests.append(t2)
    child = fl.branch({t1: pk2})
    child.requests.append(t1)
    assert isinstance(dict.get(fl.invocations, "f1"), ledger._InternedPanel)
    assert isinstance(dict.get(fl.invocation_tokens, "f2")[1], ledger._InternedPanel)
    assert all(isinstance(v, ledger._InternedPanel) for v in dict.values(fl.chosen_panels))
    assert all(isinstance(v, ledger._InternedPanel) for v in dict.values(child.forced_panels))
    assert isinstance(dict.get(fl.forced_count_choices, "c1"), ledger._InternedPanel)
    assert isinstance(dict.get(fl.chosen_count_panels, "c1"), ledger._InternedPanel)
    assert isinstance(list.__getitem__(fl.requests, 0)[1], ledger._InternedPanel)
    # Row deduplication: pk1 (2 rows) + pk2 (shares row 0) => only 3 unique packed rows in shared pool.
    assert len(fl._panel_pool._rows) == 3
    # Lossless materialization preserves exact equality & repr (for fit.py:574 branch_key).
    assert fl.invocations["f1"] == pk1 and repr(fl.invocations["f1"]) == repr(pk1)
    assert fl.invocation_tokens["f2"] == t2 and repr(fl.invocation_tokens["f2"]) == repr(t2)
    assert fl.chosen_panels[t1] == pk2 and child.forced_panels.get(t1) == pk2
    assert {"f1": pk1} == fl.invocations
    assert t1 in fl.requests and t2 in fl.requests and list(fl.requests) == [t1, t2] and [t1, t2] == fl.requests
    assert count._sequential_reuse(fl.requests, [SimpleNamespace(ledger=child)]) == 1
    fl.start_count_pass()
    assert isinstance(fl.chosen_count_panels, ledger._PanelDict) and len(fl.chosen_count_panels) == 0

    # Cross-shard note #2: _SteppedReplay._hold keeps worker.ledger.inflight as _FitTokenDict.
    worker = SimpleNamespace(
        records=None, counter=None, census=None, _work_counters={}, _profile_lock=threading.Lock(), ledger=fl
    )
    sr = count._SteppedReplay.__new__(count._SteppedReplay)
    sr.worker = worker
    sr._held = None
    sr._hold()
    assert isinstance(worker.ledger.inflight, ledger._FitTokenDict)
    ev = threading.Event()
    worker.ledger.inflight[t1] = ev
    assert worker.ledger.inflight[("f1", ledger.panel_digest(pk1))] is ev
    sr.discard([])
    assert worker.ledger.inflight is fl.inflight


def test_adv47_01_13_polish_share_unified_limit():
    """PolishShare charges _beam_window_meta_bytes against self.limit alongside self.used."""
    from haplotype_reconstruction.science.assembly.refinement import polish_cache

    entry_meta = (np.arange(16, dtype=np.int64), np.zeros(16, dtype=np.float64))
    m_sz = polish_cache._beam_meta_bytes(entry_meta)
    probe = polish_cache.PolishShare(1 << 20)
    probe.put("bridge", b"k0" * 16, np.zeros(8, dtype=np.int64))
    e_sz = probe.used

    limit = m_sz + e_sz  # fits at most 1 meta + 1 answer entry combined
    share = polish_cache.PolishShare(limit, meta_limit=limit * 10)
    assert share._beam_window_meta_limit == limit  # clamped to self.limit
    share.put("bridge", b"a" * 32, np.zeros(8, dtype=np.int64))
    share._put_beam_meta(("fine", 0, 1, 3), entry_meta)
    assert share.used + share._beam_window_meta_bytes <= limit
    # Adding a second answer entry must evict meta (or answer) so total stays <= limit.
    share.put("bridge", b"b" * 32, np.zeros(8, dtype=np.int64))
    assert share.used + share._beam_window_meta_bytes <= limit
    # Adding meta when entries fill limit evicts old entry to stay <= limit.
    share._put_beam_meta(("fine", 0, 1, 6), entry_meta)
    assert share.used + share._beam_window_meta_bytes <= limit
    # Growing SharedGains respects unified limit too.
    share.clear()
    share._put_beam_meta(("fine", 0, 1, 3), entry_meta)
    tbl = share.get_or_create_gains(b"g" * 32)
    for i in range(40):
        tbl[(i, b"x" * 32)] = float(i)
        assert share.used + share._beam_window_meta_bytes <= limit


def test_adv47_01_14_and_15_dead_proposals_removed_and_p_bg_skipped(monkeypatch):
    """Dead helpers/overloads are removed and _window_dp_core leaves p_bg empty when not cache_bg."""
    from haplotype_reconstruction.science.assembly.refinement import overloads, proposals

    for name in ("_cross_lower_bound", "_multi_bin_background", "_dominance_shared"):
        assert not hasattr(proposals, name)
    for full in ("refinement.proposals._cross_lower_bound", "refinement.proposals._multi_bin_background"):
        assert full not in overloads._SIGNATURES
        assert overloads.overloads_for(proposals.__name__, full.rsplit(".", 1)[-1]) == ()

    # Check _window_dp_core skips growing p_bg when store_limit == 0 (cache_bg is False) and matches parity.
    syn = B.make_component(447715, founders=3, blocks=3, sites=6, samples=8, switch_rate=0.05, extra_rows=2)
    ws = B.workspace(syn)
    eng = B.engine(ws)
    budget = B.team(1)
    X = syn.component.rows.astype(np.int64).copy()
    fwd, bwd, *_ = eng._full_messages(X, False, budget)
    ref_props, ref_stats = eng.proposals(X, fwd, bwd, budget)
    monkeypatch.setattr(proposals, "_store_limit", lambda s, f: 0)
    low_props, low_stats = eng.proposals(X, fwd, bwd, budget)
    assert low_stats == ref_stats and len(low_props) == len(ref_props)
    for (kr, ar, cr, fr, rr), (kl, al, cl, fl, rl) in zip(ref_props, low_props, strict=True):
        assert (kr, ar, cr, fr) == (kl, al, cl, fl)
        assert_array_equal(rr, rl)
