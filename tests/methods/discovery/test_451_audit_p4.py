"""v4.51.0 Fresh-Eyes Codebase Audit regression tests for Discovery (P4-02, P4-03, P4-06, P4-07, P4-08, P4-09, P4-10)."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import ro_view
from haplotype_reconstruction.science.discovery import moves, release, residual_births, search
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.fixed_k.assign import (
    assign,
    death_drop_costs,
)
from haplotype_reconstruction.science.discovery.fixed_k.update import update_founders
from haplotype_reconstruction.science.discovery.fixed_k.workspace import FixedKWorkspace
from haplotype_reconstruction.science.discovery.parameters import (
    DiscoveryParameters,
    FixedKModelParameters,
    ReleaseRuleParameters,
    ResidualBirthParameters,
)

# Continuous float tolerance well above ULP drift and well below scientific scale (AGENTS.md §2.6).
TOL = dict(rtol=1e-9, atol=1e-10)


def _synthetic_block(seed: int, n: int, length: int, k: int):
    rng = np.random.default_rng(seed)
    h = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    gl = np.empty((n, length, 3), dtype=np.float64)
    for s in range(n):
        f1 = int(rng.integers(0, k))
        f2 = int(rng.integers(0, k))
        dos = h[f1] + h[f2]
        probs = np.full((length, 3), 0.04, dtype=np.float64)
        probs[np.arange(length), dos] = 0.92
        noise = rng.uniform(0.8, 1.2, size=(length, 3))
        probs = probs * noise
        probs /= probs.sum(axis=1, keepdims=True)
        gl[s] = probs
    obs = rng.random((n, length)) > 0.05
    cohort = np.full((n, length, 2), 0.25, dtype=np.float64)
    return h, gl, obs, cohort


def test_p4_02_assign_and_responsibility_tiled_interchanged_loops_match_exact_reference():
    """P4-02: interchanged innermost u-loop in _assign_range_core and _diplotype_responsibility_tiled
    matches naive un-tiled reference across multiple tiles (N > 32)."""
    h, gl, obs, cohort = _synthetic_block(45102, n=73, length=18, k=5)
    ws = FixedKWorkspace(gl, obs, FixedKModelParameters(), bin_reset=1e-3, cohort=cohort, unknown_copy_mass=0.05)

    # 1. Verify _assign_range_core via assign() against brute-force per-sample exact diplotype costs (0-switch check
    #    with bin_reset=0 and tiny unknown_copy_mass so no sample takes unknown slots).
    ws_0 = FixedKWorkspace(gl, obs, FixedKModelParameters(), bin_reset=0.0, cohort=cohort, unknown_copy_mass=1e-12)
    asgn, cost, unk = assign(ws_0, h)
    log_gl = ws_0.log_probs
    ref_costs = np.full(gl.shape[0], np.inf, dtype=np.float64)
    for i in range(h.shape[0]):
        for j in range(i, h.shape[0]):
            dos = h[i] + h[j]
            nll = -np.sum(log_gl[:, np.arange(h.shape[1]), dos], axis=1)
            ref_costs = np.minimum(ref_costs, nll)
    assert_allclose(cost, ref_costs, **TOL)
    assert np.all(unk == 0)
    assert asgn.shape == (gl.shape[0], 2)

    # 2. Verify _diplotype_responsibility_tiled (via workspace) matches _diplotype_responsibility_kernel exactly.
    pairs = [(i, j) for i in range(h.shape[0]) for j in range(i, h.shape[0])]
    pair_i = np.array([p[0] for p in pairs], dtype=np.int64)
    pair_j = np.array([p[1] for p in pairs], dtype=np.int64)
    resp_tiled = residual_births._diplotype_responsibility(ws.log_probs, h, pair_i, pair_j, workspace=ws)
    resp_ref = residual_births._diplotype_responsibility(ws.log_probs, h, pair_i, pair_j, workspace=None)
    assert_allclose(resp_tiled, resp_ref, **TOL)
    assert_allclose(resp_tiled.sum(axis=1), np.ones(gl.shape[0]), **TOL)


def test_p4_03_death_drop_costs_tiled_parallel_matches_single_worker_and_exact_ref():
    """P4-03: tiled/parallel _death_drop_costs_kernel (including K > 24 and multi-tile N) matches
    brute-force exact assign() costs and is invariant across worker counts."""
    # K = 26 exercises the K > 24 path; N = 70 spans 3 32-sample tiles.
    h, gl, obs, cohort = _synthetic_block(45103, n=70, length=10, k=26)
    ws1 = FixedKWorkspace(
        gl, obs, FixedKModelParameters(), bin_reset=0.0, cohort=cohort, unknown_copy_mass=0.05, threads=1
    )
    ws4 = FixedKWorkspace(
        gl, obs, FixedKModelParameters(), bin_reset=0.0, cohort=cohort, unknown_copy_mass=0.05, threads=4
    )
    costs_1 = death_drop_costs(ws1, h)
    costs_4 = death_drop_costs(ws4, h)
    assert_allclose(costs_4, costs_1, **TOL)

    # Cross-check a sample of dropped founders directly against full assign() on h without founder d.
    for drop_idx in (0, 7, 15, 25):
        h_drop = np.delete(h, drop_idx, axis=0)
        _, c_drop, _ = assign(ws1, h_drop)
        assert_allclose(costs_1[drop_idx], float(c_drop.sum()), **TOL)

    # Also test non-unit bins (bin_reset > 0, all_unit=False) across threads=1 vs threads=4.
    ws_bin1 = FixedKWorkspace(
        gl, obs, FixedKModelParameters(), bin_reset=1e-2, cohort=cohort, unknown_copy_mass=0.05, threads=1
    )
    ws_bin4 = FixedKWorkspace(
        gl, obs, FixedKModelParameters(), bin_reset=1e-2, cohort=cohort, unknown_copy_mass=0.05, threads=4
    )
    assert_allclose(death_drop_costs(ws_bin4, h), death_drop_costs(ws_bin1, h), **TOL)


def test_death_costs_over_tile_allowance_match_full_assignment_at_k30():
    from haplotype_reconstruction.science.discovery.fixed_k.assign import (
        _ASSIGN_KEEP_BYTES, _ASSIGN_TILE, _emission_mode,
    )

    k = 30
    h, gl, obs, cohort = _synthetic_block(45406, n=35, length=320, k=k)
    ws = FixedKWorkspace(
        gl, obs, FixedKModelParameters(), bin_reset=0.01, cohort=cohort, unknown_copy_mass=0.05, threads=2
    )
    assert _emission_mode(ws) >= 2
    assert 8 * ws.n_bins * ((k + 1) * (k + 2) // 2) * _ASSIGN_TILE > _ASSIGN_KEEP_BYTES
    costs = death_drop_costs(ws, h)
    for row in (0, 13, k - 1):
        _, expected, _ = assign(ws, np.delete(h, row, axis=0))
        assert_allclose(costs[row], expected.sum(), **TOL)


def test_p4_06_discovery_degenerate_empty_inputs_do_not_crash():
    """P4-06: residual_births and release handle N == 0, L == 0, and K == 0 cleanly without crashing."""
    empty_gl = np.empty((0, 6, 3), dtype=np.float64)
    empty_obs = np.empty((0, 6), dtype=np.bool_)
    empty_h = np.empty((0, 6), dtype=np.int64)
    nonempty_h = np.zeros((2, 6), dtype=np.int64)
    zero_len_gl = np.empty((4, 0, 3), dtype=np.float64)
    zero_len_obs = np.empty((4, 0), dtype=np.bool_)
    zero_len_h = np.empty((2, 0), dtype=np.int64)

    # hardening_fallback / hardening_fallbacks on N == 0: 0.5 marginal hits the >= 1/2 ALT rule cleanly (no /0).
    fb = residual_births.hardening_fallback(empty_gl)
    assert fb.shape == (6,)
    assert_array_equal(fb, np.ones(6, dtype=np.bool_))
    fbs = residual_births.hardening_fallbacks(empty_gl)
    assert len(fbs) >= 1 and all(arr.shape == (6,) for arr in fbs)

    # _diplotype_responsibility on 0 pairs
    resp = residual_births._diplotype_responsibility(
        np.zeros((4, 6, 3), dtype=np.float64),
        nonempty_h,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
    )
    assert resp.shape == (4, 0)

    # _residual_records_compact on N == 0
    s_idx, sub, w_out, hard, comp, l_odds, p_mem = residual_births._residual_records_compact(
        np.empty((0, 1), dtype=np.float64),
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int64),
        np.int64(0),
        ro_view(empty_gl),
        ro_view(empty_obs),
        ro_view(nonempty_h),
        0.5,
        1e-3,
        1e-6,
        1e-6,
    )
    assert len(s_idx) == 0 and len(sub) == 0 and len(w_out) == 0
    assert hard.shape == (0, 6) and comp.shape == (0, 6) and l_odds.shape == (0, 6) and len(p_mem) == 0

    # soft_candidates on N == 0, L == 0, and K == 0
    rb_cfg = ResidualBirthParameters()
    inp_n0 = residual_births.ResidualInputs(empty_gl, empty_obs)
    out_n0 = residual_births.soft_candidates(nonempty_h, inp_n0, rb_cfg)
    assert out_n0.shape == (0, 6)

    inp_l0 = residual_births.ResidualInputs(zero_len_gl, zero_len_obs)
    out_l0 = residual_births.soft_candidates(zero_len_h, inp_l0, rb_cfg)
    assert out_l0.shape == (0, 0)

    inp_k0 = residual_births.ResidualInputs(np.ones((4, 6, 3)) / 3.0, np.ones((4, 6), dtype=np.bool_))
    out_k0 = residual_births.soft_candidates(empty_h, inp_k0, rb_cfg)
    assert out_k0.shape == (0, 6)

    # release_alleles on N == 0, L == 0, and K == 0
    rel_params = ReleaseRuleParameters()
    for h_in, gl_in, obs_in in [
        (nonempty_h, empty_gl, empty_obs),
        (zero_len_h, zero_len_gl, zero_len_obs),
        (empty_h, np.ones((4, 6, 3)) / 3.0, np.ones((4, 6), dtype=np.bool_)),
    ]:
        asgn_in = np.zeros((gl_in.shape[0], 2), dtype=np.int64)
        alt_prob_out, support_out, alleles_out = release.release_alleles(gl_in, h_in, asgn_in, obs_in, None, rel_params)
        assert alleles_out.shape == h_in.shape
        assert alt_prob_out.shape == h_in.shape
        assert support_out.shape == h_in.shape
        assert np.all(alleles_out == -1)


def test_p4_07_parallel_residual_records_compact_and_batch_unique_slots_match_reference():
    """P4-07: parallel _residual_records_compact matches _residual_records, and assign_batch_parallel
    with parallel unique-slot compression matches single-panel assign()."""
    h, gl, obs, cohort = _synthetic_block(45107, n=48, length=12, k=4)
    ws = FixedKWorkspace(gl, obs, FixedKModelParameters(), bin_reset=1e-3, cohort=cohort, unknown_copy_mass=0.05)

    # 1. _residual_records_compact vs _residual_records
    pairs = [(i, j) for i in range(h.shape[0]) for j in range(i, h.shape[0])]
    pair_i = np.array([p[0] for p in pairs], dtype=np.int64)
    pair_j = np.array([p[1] for p in pairs], dtype=np.int64)
    resp = residual_births._diplotype_responsibility(ws.log_probs, h, pair_i, pair_j, workspace=ws)
    n_rows_arg = np.int64(2 * gl.shape[0])
    ref_s, ref_sub, ref_w, _ref_soft, ref_hard, ref_comp, ref_lo, ref_pm = residual_births._residual_records(
        resp, pair_i, pair_j, n_rows_arg, gl, obs, h, 0.5, 0.01, 1e-6, 1e-6
    )
    cmp_s, cmp_sub, cmp_w, cmp_hard, cmp_comp, cmp_lo, cmp_pm = residual_births._residual_records_compact(
        resp, pair_i, pair_j, n_rows_arg, ro_view(gl), ro_view(obs), ro_view(h), 0.5, 0.01, 1e-6, 1e-6
    )
    assert_array_equal(cmp_s, ref_s)
    assert_array_equal(cmp_sub, ref_sub)
    assert_allclose(cmp_w, ref_w, **TOL)
    assert_array_equal(cmp_hard, ref_hard)
    assert_array_equal(cmp_comp, ref_comp)
    assert_allclose(cmp_lo, ref_lo, **TOL)
    assert_array_equal(cmp_pm, ref_pm)

    # 2. _assignment_batch (which invokes assign_batch_parallel + parallel unique-slot compression) matches assign()
    ws4 = FixedKWorkspace(
        gl, obs, FixedKModelParameters(), bin_reset=1e-3, cohort=cohort, unknown_copy_mass=0.05, threads=4
    )
    rng = np.random.default_rng(451070)
    panels = [h.copy()]
    for _ in range(5):
        p = h.copy()
        p[int(rng.integers(0, h.shape[0])), int(rng.integers(0, h.shape[1]))] ^= 1
        panels.append(p)
    keys = [p.astype(np.int8).tobytes() for p in panels]
    batch_out = fk_fit._assignment_batch(ws4, panels, keys)
    for p, key in zip(panels, keys, strict=True):
        b_asgn, b_cost, b_unk = batch_out[key][:3]
        s_asgn, s_cost, s_unk = assign(ws, p)
        assert_array_equal(b_asgn, s_asgn)
        assert_allclose(b_cost, s_cost, **TOL)
        assert_array_equal(b_unk, s_unk)


def test_p4_08_update_founders_respects_uninformative_when_bin_assignments_none():
    """P4-08: update_founders excludes workspace.uninformative samples even when bin_assignments is None."""
    n, length = 12, 6
    gl = np.empty((n, length, 3), dtype=np.float64)
    # Samples 0..5 support founder 0 = all-0, founder 1 = all-1.
    gl[:3] = np.array([0.99, 0.008, 0.002])
    gl[3:6] = np.array([0.002, 0.008, 0.99])
    # Samples 6..11 are completely unobserved (uninformative).
    gl[6:] = np.array([1e-6, 1e-6, 1.0])
    obs = np.ones((n, length), dtype=np.bool_)
    obs[6:] = False
    ws = FixedKWorkspace(gl, obs, FixedKModelParameters(), bin_reset=0.0, unknown_copy_mass=0.05)
    assert np.all(ws.uninformative[6:])
    assert not np.any(ws.uninformative[:6])

    # Inject strong conflicting log_probs on uninformative samples 6..11 so founder 0 would flip to all-1 if
    # update_founders failed to exclude workspace.uninformative when bin_assignments is None.
    fake_lp = ws.log_probs.copy()
    fake_lp[6:, :, 0] = -100.0
    fake_lp[6:, :, 2] = 0.0
    ws.log_probs = fake_lp
    h = np.array([[0] * length, [1] * length], dtype=np.int64)
    assignments = np.array([[0, 0]] * 3 + [[1, 1]] * 3 + [[0, 0]] * 6, dtype=np.int64)
    unknown_slots = np.zeros(n, dtype=np.int8)

    changed = update_founders(ws, h, assignments, unknown_slots, bin_assignments=None)
    assert changed == 0
    assert_array_equal(h[0], np.zeros(length, dtype=np.int64))
    assert_array_equal(h[1], np.ones(length, dtype=np.int64))


def test_p4_09_moves_tiny_floor_matches_workspace_and_avoids_negative_excess():
    """P4-09: moves._TINY equals 1e-300 (matching FixedKWorkspace) so sub-1e-300 positive GL sites
    never yield negative excess (cost - oracle_nll < 0)."""
    assert moves._TINY == 1e-300
    # Sub-1e-300 positive GL (valid_gl is True since sum > 0): both FixedKWorkspace and growth_inputs clamp to 1e-300.
    gl = np.array([[[1e-310, 0.0, 0.0], [0.99, 0.005, 0.005]]], dtype=np.float64)
    obs = np.array([[True, True]], dtype=np.bool_)
    ws = FixedKWorkspace(gl, obs, FixedKModelParameters(), bin_reset=0.0, unknown_copy_mass=1e-12)
    growth = moves.growth_inputs(gl, obs)
    _, cost, _ = assign(ws, np.array([[0, 0]], dtype=np.int64))
    # With old _TINY = finfo.tiny (~2.2e-308), oracle_nll exceeded cost by ~17.6 nats!
    assert float(cost[0] - growth.oracle_nll[0]) >= -1e-10


def test_p4_10_search_state_snapshot_deep_clones_mutable_containers():
    """P4-10: SearchState.snapshot() isolates mutable containers (caches, sets, dicts, archive, TieCounter)."""
    _h, gl, obs, cohort = _synthetic_block(45110, n=12, length=8, k=2)
    state = search.SearchState(
        gl, obs, DiscoveryParameters(), bin_reset=1e-3, cohort=cohort, reverse=False, keep=()
    )

    # Populate mutable state and archive attributes.
    state.ordinary_expanded.add(b"k1")
    state.generated_offsets[b"k1"] = {1, 2}
    state.omissions.append({"kind": "test", "count": 1})
    state.limits.append("l1")
    state.archive.fitted[b"k1"] = 1.0
    state.archive.beams[1] = ["beam1"]
    state.counter.note("birth", inside_tie=True)

    snap = state.snapshot()

    # Mutate live state and archive containers (including nested set/list/dict) after snapshot.
    state.ordinary_expanded.add(b"k2")
    state.generated_offsets[b"k1"].add(99)
    state.omissions.append({"kind": "test", "count": 2})
    state.limits.append("l2")
    state.archive.fitted[b"k2"] = 2.0
    state.archive.beams[1].append("beam2")
    state.counter.note("birth", inside_tie=True)

    # Restore snapshot and verify ZERO post-snapshot mutations leaked into snap or restored state.
    state.restore(snap)
    assert state.ordinary_expanded == {b"k1"}
    assert state.generated_offsets == {b"k1": {1, 2}}
    assert len(state.omissions) == 1
    assert state.limits == ["l1"]
    assert set(state.archive.fitted.keys()) == {b"k1"}
    assert state.archive.beams == {1: ["beam1"]}
    assert state.counter.counts_state()["birth"].decisions == 1
