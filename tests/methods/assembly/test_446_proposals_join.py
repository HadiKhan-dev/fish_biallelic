"""v4.46.0 parity, symmetry, and deduplication tests for refinement/proposals.py and join/ (A19-08, A19-15, A38-B01, A20-11)."""

from __future__ import annotations

import ast
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.join import (
    alternatives,
    beam,
    certify,
    count_step,
    diagnostics,
    emissions,
    objective,
    pair_segments,
    proposals as join_proposals,
    state as join_state,
)
from haplotype_reconstruction.science.assembly.linker.em import Transitions
from haplotype_reconstruction.science.assembly.refinement import proposals
from haplotype_reconstruction.stages.assembly import join_records
from tests.methods.assembly_aj._builders import free_growth_test

# Tolerance well above float64 rounding/reduction drift (~1e-13) and well below scientific scale (AGENTS.md §2.6).
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)


def _pair_axes(founders: int) -> tuple[np.ndarray, np.ndarray]:
    states = founders * (founders + 1) // 2
    first = np.empty(states, dtype=np.int64)
    second = np.empty(states, dtype=np.int64)
    q = 0
    for a in range(founders):
        for b in range(a, founders):
            first[q], second[q] = a, b
            q += 1
    return first, second


def _make_window(seed: int, founders: int, bins: int, width: int = 3, samples: int = 8, rows: int = 5):
    rng = np.random.default_rng(seed)
    n_pairs = rows * (rows + 1) // 2
    arrays = []
    for _ in range(width):
        arr = -rng.uniform(0.0, 2.5, size=(samples, n_pairs, bins)).astype(np.float64)
        for s in range(samples):
            fav = rng.choice(n_pairs, size=min(4, n_pairs), replace=False)
            arr[s, fav, :] += rng.uniform(1.0, 3.0, size=(len(fav), 1))
        arrays.append(arr)
    cols = rng.integers(0, rows, size=(width, founders), dtype=np.int64)
    sizes = np.full(width, rows, dtype=np.int64)
    states = founders * (founders + 1) // 2
    start = -rng.uniform(0.0, 4.0, size=(samples, states)).astype(np.float64)
    end = -rng.uniform(0.0, 4.0, size=(samples, states)).astype(np.float64)
    return arrays, cols, sizes, start, end, 2.5


# ---------------------------------------------------------------------------
# 1. refinement/proposals.py parity, LRU, symmetry, BEAM_LIMIT removal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bins", [1, 3])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("readonly", [False, True])
def test_proposals_template_stage1_stage2_and_focal_parity(bins: int, reverse: bool, readonly: bool):
    arrays, cols, sizes, start, end, penalty = _make_window(44601 + bins * 10 + int(reverse), 4, bins)
    if readonly:
        for arr in arrays:
            arr.setflags(write=False)
    em = List(arrays)
    focals = np.arange(4, dtype=np.int64)
    no_work = np.zeros(0, dtype=np.int64)
    budget_work = proposals._new_work(10**12, start.shape[0], len(arrays), 4, int(sizes.max()), bins, proposals.HYBRID_FRONTIER)

    res_full = proposals.solve_template(em, cols, sizes, focals, penalty, start, end, 1024, reverse, budget_work.copy())
    w_s1 = budget_work.copy()
    code, val, paths, f1 = proposals.solve_template_stage1(em, cols, sizes, focals, penalty, start, end, 1024, w_s1)
    w_s2 = w_s1.copy()
    res_s2 = proposals.solve_template_stage2(em, cols, sizes, focals, penalty, start, end, 1024, reverse, w_s2, code, val, paths, f1)
    for a, b in zip(res_full, res_s2, strict=True):
        assert_array_equal(a, b)

    # Also match direct solve_focal calls
    first, second = _pair_axes(4)
    st_n, st_c = proposals._closed_start(start, penalty)
    en_c = proposals._closed_end(end, penalty)
    offs = np.zeros(len(arrays) + 1, dtype=np.int64)
    offs[1:] = np.cumsum(sizes)
    cands = np.concatenate(
        [np.arange(int(s) - 1, -1, -1, dtype=np.int64) if reverse else np.arange(int(s), dtype=np.int64) for s in sizes]
    )
    inc_val = proposals.path_value(em, cols, 0, np.ascontiguousarray(cols[:, 0]), first, second, penalty, st_n, st_c, en_c)
    tabs = List()
    for u in range(len(arrays)):
        tabs.append(proposals._state_tables(em[u], cols[u], first, second))
    for k in range(4):
        sf = proposals.solve_focal(
            em, cols, cands, offs, k, np.ascontiguousarray(cols[:, k]), first, second, penalty,
            st_n, st_c, en_c, inc_val, tabs, 1024, no_work,
        )
        assert sf[0] == res_full[0][k]
        assert_array_equal(sf[1], res_full[1][k])
        assert sf[2] == res_full[2][k] and sf[3] == res_full[3][k]
        assert sf[4] == res_full[4][k] and sf[5] == res_full[5][k] and sf[6] == res_full[6][k]


@pytest.mark.parametrize("bins", [1, 3])
def test_proposals_store_limit_lru_and_backstop(bins: int):
    # Force store_limit=1 to exercise LRU parent-background eviction and _multi_bin_background on 1-bin & multi-bin.
    arrays, cols, sizes, start, end, penalty = _make_window(44602 + bins, 5, bins, width=4, samples=10, rows=7)
    em = List(arrays)
    focals = np.arange(5, dtype=np.int64)
    no_work = np.zeros(0, dtype=np.int64)
    res_big = proposals.solve_template(em, cols, sizes, focals, penalty, start, end, 4096, False, no_work)
    res_lru = proposals.solve_template(em, cols, sizes, focals, penalty, start, end, 1, False, no_work)
    for a, b in zip(res_big, res_lru, strict=True):
        assert_array_equal(a, b)

    # Empty focal list fast path
    empty = proposals.solve_template(em, cols, sizes, np.zeros(0, dtype=np.int64), penalty, start, end, 64, False, no_work)
    assert empty[0].shape == (0,) and empty[1].shape == (0, 4)

    # Force BACKSTOP with backstop=1 on a non-trivial instance where frontier >= 2
    first, second = _pair_axes(5)
    st_n, st_c = proposals._closed_start(start, penalty)
    en_c = proposals._closed_end(end, penalty)
    offs = np.zeros(5, dtype=np.int64)
    offs[1:] = np.cumsum(sizes)
    cands = np.concatenate([np.arange(int(s), dtype=np.int64) for s in sizes])
    tabs = List()
    for u in range(4):
        tabs.append(proposals._state_tables(em[u], cols[u], first, second))
    fz, bg = proposals._focal_layout(0, first, second)
    prefs, suffs, segs = List(), List(), List()
    for u in range(4):
        pr, su, sg = proposals._unit_tables(*tabs[u], 0, bg)
        prefs.append(pr)
        suffs.append(su)
        segs.append(sg)
    upper = proposals.window_box(em, cols, cands, offs, 0, first, second, penalty, en_c, fz, bg, prefs, suffs, segs)
    inc = np.ascontiguousarray(cols[:, 0])
    st, _, _, fr, _ = proposals.window_dp(
        em, cols, cands, offs, 0, inc, first, second, penalty, st_n, st_c, 0, en_c,
        upper, -1e9, 0.0, 0.0, 1, 1, fz, bg, prefs, suffs, segs, no_work,
    )
    assert st == proposals.BACKSTOP and fr == 2


def test_proposals_alphabet_reversal_and_founder_permutation_symmetry():
    arrays, cols, sizes, start, end, penalty = _make_window(44603, 4, 2, width=3, samples=8, rows=5)
    rows = 5
    em = List(arrays)
    focals = np.arange(4, dtype=np.int64)
    no_work = np.zeros(0, dtype=np.int64)
    res = proposals.solve_template(em, cols, sizes, focals, penalty, start, end, 512, False, no_work)

    # Reverse alphabet indices r -> rows - 1 - r and flip reverse=True: unique optimum reverses identically.
    rev_arrays = []
    for arr in arrays:
        out = np.empty_like(arr)
        for a in range(rows):
            for b in range(a, rows):
                p_old = emissions.pair_index(a, b)
                p_new = emissions.pair_index(rows - 1 - a, rows - 1 - b)
                out[:, p_new, :] = arr[:, p_old, :]
        rev_arrays.append(out)
    rev_cols = (rows - 1 - cols).astype(np.int64)
    res_rev = proposals.solve_template(List(rev_arrays), rev_cols, sizes, focals, penalty, start, end, 512, True, no_work)
    assert_array_equal(res_rev[0], res[0])
    assert_array_equal(res_rev[1], rows - 1 - res[1])

    # Permute non-focal founders (keep focal 0 at index 0; swap founders 1, 2, 3 -> 3, 1, 2).
    # Flank arrays use row-major _pair_axes order, whereas emission arrays use column-major pair_index.
    perm = [0, 3, 1, 2]
    first, second = _pair_axes(4)
    pos_of = {(int(a), int(b)): q for q, (a, b) in enumerate(zip(first, second, strict=True))}
    pair_map = np.array(
        [pos_of[(min(perm[a], perm[b]), max(perm[a], perm[b]))] for a, b in zip(first, second, strict=True)],
        dtype=np.int64,
    )
    p_cols = np.empty_like(cols)
    for old_f, new_f in enumerate(perm):
        p_cols[:, new_f] = cols[:, old_f]
    p_start = np.empty_like(start)
    p_end = np.empty_like(end)
    p_start[:, pair_map] = start
    p_end[:, pair_map] = end
    r0 = proposals.solve_template(em, cols, sizes, np.array([0], dtype=np.int64), penalty, start, end, 512, False, no_work)
    rp = proposals.solve_template(em, p_cols, sizes, np.array([0], dtype=np.int64), penalty, p_start, p_end, 512, False, no_work)
    assert_array_equal(rp[0], r0[0])
    assert_array_equal(rp[1], r0[1])


def test_proposals_beam_limit_removed_and_small_helpers():
    assert not hasattr(proposals, "BEAM_LIMIT")
    arrays, cols, sizes, start, end, penalty = _make_window(44604, 3, 1, width=3, samples=6, rows=4)
    solver = proposals.WindowSolver(arrays, None, penalty, 10**6)
    X = np.ascontiguousarray(cols.T, dtype=np.int64)
    fwd = [start.copy() for _ in range(4)]
    bwd = [end.copy() for _ in range(4)]
    s1 = solver.stage1(0, X, fwd, bwd)
    out = solver.solve(0, X, fwd, bwd)
    out_s1 = solver.solve(0, X, fwd, bwd, stage1=s1)
    assert all(diag["beam_fallback"] is False for *_, diag in out)
    for a, b in zip(out, out_s1, strict=True):
        assert a[0] == b[0] and a[3] == b[3]
        assert (a[4] is None and b[4] is None) or np.array_equal(a[4], b[4])
        assert a[5]["status"] == b[5]["status"]

    rng = np.random.default_rng(44605)
    for n in range(1, 14):
        a = rng.normal(size=n)
        b = rng.normal(size=n)
        assert_allclose(proposals._sum_max(a, b), float(np.max(a + b)), **FLOAT_TOL)
        assert_allclose(proposals._diff_max(a, b), float(np.max(a - b)), **FLOAT_TOL)

    ni = rng.normal(size=(6, 10))
    nj = rng.normal(size=(6, 10))
    for tol in (-5.0, 0.0, 5.0, 100.0):
        assert proposals._dominance(ni, 1.0, nj, 1.2, tol) == proposals._dominance_value(ni, 1.0, nj, 1.2, tol)[0]

    # _closed_end equals _closed_start[0] up to float identity by construction (same kernel).
    assert_array_equal(proposals._closed_end(end, penalty), proposals._closed_start(end, penalty)[0])


# ---------------------------------------------------------------------------
# 2. science/assembly/join/ dedup parity
# ---------------------------------------------------------------------------


def test_join_objective_painting_both_and_pair_segments_parity():
    rng = np.random.default_rng(44606)
    k, s, blocks, bpb = 6, 10, 4, 5
    lay = emissions.EmissionLayout(s, [k + 1] * blocks, [bpb] * blocks)
    lay.flat[:] = rng.choice([-2.0, -1.0, 0.0, 1.0], size=lay.flat.shape)  # ties present
    rows = np.asarray([rng.permutation(k + 1)[:k] for _ in range(blocks)], dtype=np.int64).T.copy()
    pen = emissions.as_penalties(1.0, lay.total_bins)
    # 4.52 D06-36: painting_both returns posterior pair marginals (one tensor for both tie conventions); their values
    # are checked against path enumeration in test_445_assembly_join. Here: a distribution per sample and bin, and
    # invariance to the sample chunking (1 MiB budget against 64 MiB).
    fwd, rev, differs = objective.painting_both(lay, rows, pen, 1, lambda: None)
    assert rev is fwd and differs is False
    assert fwd.shape == (s, lay.total_bins, k * (k + 1) // 2)
    assert_allclose(fwd.sum(axis=2), 1.0, rtol=1e-5, atol=1e-5)  # float32 marginals
    assert_allclose(objective.painting_both(lay, rows, pen, 64, lambda: None)[0], fwd, rtol=1e-6, atol=1e-7)

    # pair_segments exact pair_segment_dp (pruned vs unpruned) and O(K^2 + P) interval_values parity
    assert not hasattr(pair_segments, "regions")
    assert not hasattr(pair_segments, "choose_segments")
    k_ps, m_ps = 7, 40
    lay_ps = emissions.EmissionLayout(1, [k_ps], [m_ps])
    lay_ps.flat[:] = rng.normal(0.0, 1.0, size=lay_ps.flat.shape)
    qa = np.array([a for a in range(k_ps) for b in range(a + 1, k_ps)], dtype=np.int64)
    qb = np.array([b for a in range(k_ps) for b in range(a + 1, k_ps)], dtype=np.int64)
    first, second = objective.pair_lists(np.ones(k_ps, dtype=np.bool_))
    em = np.column_stack([lay_ps.block(0)[0, emissions.pair_index(first[z], second[z]), :] for z in range(len(first))])
    for pen_val in (1.5, 50.0):
        pen_ps = emissions.as_penalties(pen_val, m_ps)
        ref_noprune, _, _, _ = pair_segments.pair_segment_dp(em, first, second, qa, qb, pen_ps, False)
        ref_prune, _, _, _ = pair_segments.pair_segment_dp(em, first, second, qa, qb, pen_ps, True)
        assert_allclose(ref_prune, ref_noprune, **FLOAT_TOL)


def test_join_certify_replace_bounds_both_directions_and_birth_values():
    rng = np.random.default_rng(44607)
    k, s, blocks, bpb = 5, 6, 4, 3
    lay = emissions.EmissionLayout(s, [k + 2] * blocks, [bpb] * blocks)
    lay.flat[:] = rng.normal(-1.0, 1.0, size=lay.flat.shape)
    rows = np.asarray([rng.permutation(k + 2)[:k] for _ in range(blocks)], dtype=np.int64).T.copy()
    pen = emissions.as_penalties(1.5, lay.total_bins)
    pf = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)

    # Prefix-heavy vs suffix-heavy pools exercise both store_backward=False and store_backward=True in replace_bounds.
    for prefix_heavy in (True, False):
        pool = rng.integers(0, k + 2, size=(12, blocks), dtype=np.int64)
        if prefix_heavy:
            pool[:, :2] = 0
        else:
            pool[:, 2:] = 1
        sums, kept = pf.pool_bounds(pool, offs, lambda sm: np.ones_like(sm, dtype=bool))
        bv_pool = pf.birth_values(pool, offs)
        sids = np.arange(s, dtype=np.int64)
        for pi in range(len(pool)):
            nr = np.ascontiguousarray(pool[pi : pi + 1], dtype=np.int64)
            # v4.56 F065: pool_bounds uses tighter copy_birth_bounds (when pf._copy_vr is active) for birth
            # and min(birth_values, replace_bounds) on single-cover replacement samples. Verify parity + soundness.
            exact_b = objective.scores_and_uses(*lay.arrays(), np.vstack([rows, nr]), pen, s)[0]
            b_col = bv_pool[:, pi]
            assert np.all(b_col >= exact_b - 1e-9 * (1.0 + np.abs(exact_b)))
            assert_allclose(sums[pi, 0], float(np.sum(b_col)), **FLOAT_TOL)
            for f in range(k):
                ref_r = certify.move_bounds(
                    *lay.arrays(), rows, pen, lay.total_bins, pf.forward, pf.index, pf.excluded,
                    pf.second, pf.pairs, nr, f, -1, sids,
                )
                cov = pf.index[:, f] >= 0
                expected_r = np.where(cov, np.minimum(b_col, ref_r), b_col)
                assert_allclose(sums[pi, 1 + f], float(np.sum(expected_r)), **FLOAT_TOL)
                assert_allclose(kept[(pi, 1 + f)], expected_r, **FLOAT_TOL)
                p_rep = rows.copy()
                p_rep[f] = nr[0]
                exact_r = objective.scores_and_uses(*lay.arrays(), p_rep, pen, s)[0]
                assert np.all(kept[(pi, 1 + f)] >= exact_r - 1e-9 * (1.0 + np.abs(exact_r)))

    # birth_values deduplicates unsorted duplicate queries
    q = np.array([[0, 1, 2, 0], [1, 0, 0, 1], [0, 1, 2, 0]], dtype=np.int64)
    bv = pf.birth_values(q, offs)
    assert bv.shape == (s, 3)
    assert_array_equal(bv[:, 0], bv[:, 2])


def test_join_proposals_state_diagnostics_and_seed_swaps_retained():
    # _both_conventions via cycle_permutations / greedy_permutations
    uniq = np.array([[0.0, 5.0, 1.0], [1.0, 0.0, 5.0], [5.0, 1.0, 0.0]])
    assert len(join_proposals.cycle_permutations(uniq)) == 1
    assert len(join_proposals.greedy_permutations(uniq)) == 1
    tied_grd = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert len(join_proposals.greedy_permutations(tied_grd)) == 2
    tied_off = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    assert len(join_proposals.cycle_permutations(tied_off)) == 2

    # seed_source_key & alternatives._is_seed_source consistency
    assert join_state.seed_source_key("c2/seed4/p1") == "c2/seed4"
    assert join_state.seed_source_key("c2/seed4/death") == "c2/seed4"
    assert join_state.seed_source_key("c2/death0") is None
    assert join_state.seed_source_key(None) is None

    # choose_tie_order respects reverse & linkage
    items = [("a", 10.0, 1.0), ("b", 10.0, 1.0), ("c", 5.0, 9.0)]
    ord_f, _ = join_state.choose_tie_order(
        "assembly.test", items, lambda x: x[1], lambda x: x[0],
        scale=10.0, tie_settings=TieSettings(reverse=False), link=lambda x: x[2], has_linkage=True,
    )
    ord_r, _ = join_state.choose_tie_order(
        "assembly.test", items, lambda x: x[1], lambda x: x[0],
        scale=10.0, tie_settings=TieSettings(reverse=True), link=lambda x: x[2], has_linkage=True,
    )
    assert ord_f[0][0] == "a" and ord_r[0][0] == "b"

    # record_family routes seed sources into seed_families vs release_families
    stub = SimpleNamespace(events=[], seed_families={}, release_families=[], tie_lock=threading.Lock())
    diagnostics.record_family(stub, {"stage": "e"}, {"f": 1}, "c1/seed2/p0")
    diagnostics.record_family(stub, {"stage": "e"}, {"f": 2}, "c1/death0")
    assert stub.seed_families == {"c1/seed2": [{"f": 1}]}
    assert stub.release_families == [{"f": 2}]

    # _update_born_tags + seed_swaps retained in _commit_count_move
    born = {(0, 0)}
    count_step._update_born_tags(born, [(0, 0), (1, 1)], [(1, 1), (2, 2)], is_birth=False)
    assert born == {(2, 2)}
    count_step._update_born_tags(born, [(1, 1), (2, 2)], [(1, 1), (2, 2), (3, 3)], is_birth=True)
    assert born == {(2, 2), (3, 3)}

    # _commit_count_move increments seed_swaps when len(new_panel) == len(selected)
    sw_search = SimpleNamespace(
        count={"decisions": 0, "births": 0, "seed_births": 0, "pool_births": 0, "seed_swaps": 0, "ambiguous": 0},
        count_states=set(),
        count_steps=1,
        selected=[(0, 0), (1, 1)],
        born={(0, 0)},
        sizes=[2],
        events=[],
        seed_families={},
        release_families=[],
        set_panel=lambda p, s, ll: None,
    )
    ok = count_step._commit_count_move(sw_search, (5.0, [(2, 2), (1, 1)], np.array([5.0]), {"seed": 0}, "seed"), [])
    assert ok is True and sw_search.count["seed_swaps"] == 1 and sw_search.born == {(2, 2)}
    assert hasattr(alternatives, "resolve_replays")


def test_join_emissions_scatter_64_vs_wide():
    rng = np.random.default_rng(44608)
    samples, n_bins, spb = 3, 2, 10
    n_sites = n_bins * spb
    alleles = rng.integers(0, 2, size=(68, n_sites), dtype=np.int8)
    alleles[:, 1] = alleles[:, 0]  # repeat complete pattern
    alleles[0, 3] = -1
    alleles[1, 3] = -1
    alleles[66, 3] = -1
    src = np.repeat(np.arange(68, dtype=np.int32)[:, None], n_sites, axis=1)
    src[1, 3] = 0
    gl = rng.uniform(0.05, 3.0, size=(samples, n_sites, 3)).astype(np.float32)
    usable = np.ones(n_sites, dtype=np.bool_)
    complete = (alleles >= 0).all(axis=0)
    site_bins = np.repeat(np.arange(n_bins, dtype=np.int64), spb)
    lay_w = emissions.EmissionLayout(samples, [68], [n_bins])
    emissions._binned_log_emissions(lay_w.flat, 0, gl, 0, alleles, src, usable, complete, site_bins, n_bins)
    assert np.all(np.isfinite(lay_w.flat))

    # Compare overlapping 6 founders against narrow (<=64) run on a shared-complete-only mask
    comp_only = complete.copy()
    lay_n = emissions.EmissionLayout(samples, [6], [n_bins])
    lay_w2 = emissions.EmissionLayout(samples, [68], [n_bins])
    emissions._binned_log_emissions(lay_n.flat, 0, gl, 0, alleles[:6].copy(), src[:6].copy(), comp_only, comp_only, site_bins, n_bins)
    emissions._binned_log_emissions(lay_w2.flat, 0, gl, 0, alleles, src, comp_only, comp_only, site_bins, n_bins)
    for a in range(6):
        for b in range(a, 6):
            p = emissions.pair_index(a, b)
            assert_allclose(lay_n.block(0)[:, p, :], lay_w2.block(0)[:, p, :], **FLOAT_TOL)


def test_join_code_roots_has_no_refinement_import():
    for root in join_records.JOIN_CODE_ROOTS:
        assert "refinement" not in str(root)
    join_dir = Path(count_step.__file__).resolve().parent
    for py_file in join_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "refinement" not in node.module, f"{py_file.name} imports {node.module}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "refinement" not in alias.name, f"{py_file.name} imports {alias.name}"


def test_join_beam_constant_family_reuses_lookup():
    tr = Transitions(
        founders=np.full(5, 3, dtype=np.int64),
        log_forward=(tuple(np.zeros((3, 3), dtype=np.float64) for _ in range(4)),),
    )
    fam = beam.endpoint_beam(tr, quota=16, max_gap=1, tie_settings=TieSettings(reverse=False))
    assert fam.founders == (3, 3, 3, 3, 3)


# ---------------------------------------------------------------------------
# 3. refit_seeds & post-refit settle deduplication
# ---------------------------------------------------------------------------


class _RefitStub:
    def __init__(self, selected, certify_fn, *, tie_settings=None, sweep_backstop=3):
        self.selected = list(selected)
        self.baseline_scores = np.array([1.0, 1.0], dtype=np.float64)
        self.likelihood = 2.0
        self.candidates = list(selected) + [(9, 9)]
        self.count_steps = 1
        self.sweep_backstop = sweep_backstop
        self.block_offsets = np.array([0, 1, 2], dtype=np.int64)
        self.tie_lock = threading.Lock()
        self.birth_sets = 1
        self.forwards_kept = 3
        self.tie_settings = TieSettings() if tie_settings is None else tie_settings
        self._certify_fn = certify_fn
        self.calls: list[tuple[int, int, frozenset[int]]] = []

    def panel_forwards(self, _panel, wanted=None):
        return SimpleNamespace(birth_values=lambda *a, **k: None)

    def rows(self, paths):
        return np.asarray(paths, dtype=np.int64)

    def claim(self):
        return None

    def certify(self, panel, _cands, _off, _struct, _cap, *, panel_ll, slots, refit_scores, key):
        seed_id = int(key.split("seed")[1].split("/")[0])
        pass_id = int(key.split("/p")[1])
        self.calls.append((seed_id, pass_id, frozenset(slots)))
        return self._certify_fn(seed_id, pass_id, panel, panel_ll, slots)

    def concurrent(self, fn, items):
        return [fn(item) for item in items]


def _rec(accepted=None, change=None):
    return dict(accepted=accepted, survivors=1, exact_scores=1, accepted_likelihood_change=change)


def test_refit_seeds_distinct_slots_not_merged():
    # chr15 b=22 analog: seeds 0 and 1 both reach identical canonical P + q on pass 0,
    # keeping distinct movable slots {0, 2} vs {1, 2}. Only seed 1 can move on pass 1!
    selected = [(0, 0), (1, 1)]
    q = (2, 2)
    r = (3, 3)

    def cert(seed_id, pass_id, panel, _ll, slots):
        if pass_id == 0:
            nxt = list(panel)
            nxt[2] = q
            return (0, 0, 0, nxt, (10.0, np.array([5.0, 5.0]))), _rec("replace", 8.0)
        if pass_id == 1 and 1 in slots:
            nxt = list(panel)
            nxt[1] = r
            return (0, 0, 0, nxt, (15.0, np.array([7.5, 7.5]))), _rec("local", 5.0)
        return None, _rec()

    stub = _RefitStub(selected, cert)
    out = count_step.refit_seeds(stub, [0, 1], {})
    pass1_seeds = {s for s, p, _ in stub.calls if p == 1}
    assert pass1_seeds == {0, 1}
    # Exact integer-valued literal float scores returned by stub (no arithmetic).
    assert out[0][2] == 10.0 and out[1][2] == 15.0
    assert tie_rules.panel_key(out[1][0]) == tie_rules.panel_key([(0, 0), r, q])


def test_refit_seeds_shared_fixed_movable_path_not_merged():
    # If a path appears in BOTH movable slots and fixed slots, slot-canonical witness order can
    # cross the fixed/movable boundary under permutation, so trajectories must NOT be merged.
    selected = [(0, 0), (1, 1), (2, 2)]

    def cert_same(seed_id, pass_id, panel, _ll, slots):
        if pass_id == 0:
            nxt = [(5, 5), (0, 0), (5, 5), (6, 6)] if seed_id == 0 else [(0, 0), (5, 5), (5, 5), (6, 6)]
            return (0, 0, 0, nxt, (8.0, np.array([4.0, 4.0]))), _rec("local", 6.0)
        return None, _rec()

    stub2 = _RefitStub(selected, cert_same)
    count_step.refit_seeds(stub2, [0, 1], {})
    assert {s for s, p, _ in stub2.calls if p == 1} == {0, 1}


@pytest.mark.parametrize("reverse,expected_rep", [(False, 0), (True, 1)])
def test_refit_seeds_identical_disjoint_slots_merged_and_census_bypass(monkeypatch, reverse: bool, expected_rep: int):
    # Two seeds reach identical canonical panel, identical movable-slot path multiset, and identical ll,
    # with movable slot paths disjoint from fixed paths -> merged on pass 1, mirror-symmetric representative.
    selected = [(0, 0), (1, 1)]

    def cert(seed_id, pass_id, panel, _ll, slots):
        if pass_id == 0:
            nxt = [(5, 5), (0, 0), (6, 6)] if seed_id == 0 else [(0, 0), (6, 6), (5, 5)]
            return (0, 0, 0, nxt, (12.0, np.array([6.0, 6.0]))), _rec("local", 10.0)
        if pass_id == 1:
            nxt = list(panel)
            nxt[2] = (7, 7)
            return (0, 0, 0, nxt, (14.0, np.array([7.0, 7.0]))), _rec("local", 2.0)
        return None, _rec()

    stub = _RefitStub(selected, cert, tie_settings=TieSettings(reverse=reverse), sweep_backstop=4)
    out = count_step.refit_seeds(stub, [0, 1], {})
    assert [s for s, p, _ in stub.calls if p == 1] == [expected_rep]
    # Exact integer-valued literal float scores returned by stub (no arithmetic).
    assert out[0][2] == 14.0 and out[1][2] == 14.0
    assert tie_rules.panel_key(out[0][0]) == tie_rules.panel_key(out[1][0])
    assert len(out[0][3]) == len(out[1][3]) == 3

    # With tie census enabled and a label set, dedup is bypassed so both seeds run pass 1 (label=None keeps dedup).
    sink = []
    monkeypatch.setattr(ties, "census_enabled", lambda sink=None: sink is not None)
    stub_nolbl = _RefitStub(selected, cert, tie_settings=TieSettings(reverse=reverse, census=sink), sweep_backstop=4)
    count_step.refit_seeds(stub_nolbl, [0, 1], {})
    assert [s for s, p, _ in stub_nolbl.calls if p == 1] == [expected_rep]
    stub_c = _RefitStub(selected, cert, tie_settings=TieSettings(reverse=reverse, census=sink), sweep_backstop=4)
    stub_c.label = "test"
    count_step.refit_seeds(stub_c, [0, 1], {})
    assert sorted(s for s, p, _ in stub_c.calls if p == 1) == [0, 1]


def test_settle_dedup_converged_seeds_mirror_and_score_sensitivity(monkeypatch):
    # chr2 b=18 analog: 3 seeds end refit_seeds at identical canonical panel in distinct row orders.
    selected = [(0, 0), (1, 1), (2, 2)]
    p_a = [(0, 0), (1, 1), (2, 2), (3, 3)]
    p_b = [(3, 3), (0, 0), (2, 2), (1, 1)]
    p_c = [(2, 2), (3, 3), (1, 1), (0, 0)]
    sc = np.array([5.0, 6.0], dtype=np.float64)

    def make_search(reverse: bool, census=None):
        settle_calls = []

        def settle_fn(panel, scores, key=None):
            settle_calls.append((list(panel), key))
            return list(panel), scores.copy(), {"removed_pure": 0, "decided": None}, True

        s = SimpleNamespace(
            selected=selected,
            likelihood=2.0,
            baseline_scores=np.array([1.0, 1.0]),
            count_steps=1,
            count={"seed_refits": 0},
            events=[],
            tie_lock=threading.Lock(),
            seed_families={},
            tie_settings=TieSettings(reverse=reverse, census=census),
            counter=SimpleNamespace(settle=settle_fn, growth_test=free_growth_test),
            concurrent=lambda fn, items: [fn(i) for i in items],
            class_winner=lambda _k, cands, *_a, **_kw: cands[0],
            panel_link=lambda _p: 0.0,
        )
        return s, settle_calls

    fake_refits = [
        (p_a, sc.copy(), 11.0, [{"accepted": "x"}]),
        (p_b, sc.copy(), 11.0, [{"accepted": "x"}]),
        (p_c, sc.copy(), 11.0, [{"accepted": "x"}]),
    ]
    monkeypatch.setattr(count_step, "refit_seeds", lambda _s, _ch, _rs: fake_refits)

    for reverse, expected_key in ((False, "c1/seed0"), (True, "c1/seed2")):
        s, calls = make_search(reverse)
        best, cands = count_step._run_seed_births(s)
        assert len(calls) == 1
        assert calls[0][1] == expected_key
        assert calls[0][0] == tie_rules.sort_panel(p_a)
        assert s.count["seed_refits"] == 3
        assert sum(1 for e in s.events if e["stage"] == "count_seed") == 3
        assert len(cands) == 3 and best is not None

    # 1-ULP per-sample score difference keeps that seed in its own settle group (2 calls).
    sc_ulp = sc.copy()
    sc_ulp[0] = np.nextafter(sc_ulp[0], np.inf)
    fake_refits_ulp = [
        (p_a, sc.copy(), 11.0, []),
        (p_b, sc_ulp, 11.0, []),
        (p_c, sc.copy(), 11.0, []),
    ]
    monkeypatch.setattr(count_step, "refit_seeds", lambda _s, _ch, _rs: fake_refits_ulp)
    s_u, calls_u = make_search(False)
    count_step._run_seed_births(s_u)
    assert len(calls_u) == 2

    # Census enabled keeps settle dedup & endpoint cap active so census stays strictly observational (ACT-52).
    monkeypatch.setattr(count_step, "refit_seeds", lambda _s, _ch, _rs: fake_refits)
    sink = []
    s_c, calls_c = make_search(False, census=sink)
    s_c.label = "test"
    monkeypatch.setattr(ties, "census_enabled", lambda sink=None: sink is not None)
    count_step._run_seed_births(s_c)
    assert len(calls_c) == 1
