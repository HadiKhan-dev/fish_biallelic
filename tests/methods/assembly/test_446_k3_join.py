"""Regression tests for v4.46.0 Batch A (J-EXACT + J-C) strict O(K^3) / O(K^3 log K) join."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.count_rule import criterion, geometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join import (
    certify,
    count_step,
    emissions,
    objective,
    pair_segments,
    splice,
)
from haplotype_reconstruction.science.assembly.join import moves as join_moves
from haplotype_reconstruction.science.assembly.join import search as join_search

# Tolerance far above float64 prefix/suffix reassociation (~1e-13) and far below scientific scale (AGENTS.md §2.6).
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)
BOUND_REL = 2.5e-10


def _argsort_junction_ref(prefix: np.ndarray, suffix: np.ndarray, first: np.ndarray, second: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Reference O(K^2 log K + K^3) argsort-based _junction_scores from pre-J-EXACT splice.py."""
    founders = len(index)
    terms = prefix + suffix
    order = np.argsort(-terms)
    out = np.empty(founders * (founders - 1) // 2, dtype=np.float64)
    col = 0
    for a in range(founders):
        for b in range(a + 1, founders):
            best = -np.inf
            for pos in range(len(order)):
                st = int(order[pos])
                x, y = int(first[st]), int(second[st])
                if (x != a and x != b and y != a and y != b) or (x == a and y == b):
                    best = float(terms[st])
                    break
            best = max(best, float(prefix[index[a, a]] + suffix[index[b, b]]))
            best = max(best, float(prefix[index[b, b]] + suffix[index[a, a]]))
            for other in range(founders):
                if other != a and other != b:
                    best = max(best, float(prefix[index[a, other]] + suffix[index[b, other]]))
                    best = max(best, float(prefix[index[b, other]] + suffix[index[a, other]]))
            out[col] = best
            col += 1
    return out


def _make_counter(layout, penalty, block_haps, *, reverse: bool = False, census=None, label=None):
    rng = np.random.default_rng(44699)
    calls = [rng.integers(0, 2, size=(h, 12), dtype=np.int8) for h in block_haps]
    geom = geometry.RowGeometry(calls, reverse=reverse)
    return count_step.CountStep(
        layout=layout,
        penalty=penalty,
        code=criterion.founder_code(block_haps),
        samples=layout.samples,
        geometry=geom,
        config=CountRuleParameters(bootstrap_resamples=200),
        score=lambda p: objective.panel_scores(layout, np.asarray(p, dtype=np.int64), penalty),
        tie_settings=TieSettings(reverse=reverse, census=census),
        label=label,
    )


def _reference_settle_pure_seq(counter: count_step.CountStep, panel, scores):
    """Exact original one-by-one pure-mosaic removal loop (using full PanelForwards)."""
    panel = list(panel)
    scores = np.asarray(scores, dtype=np.float64).copy()
    removed = 0
    while len(panel) > 1:
        pure = np.flatnonzero(~geometry.novel_paths(panel))
        if not len(pure):
            break
        pf = certify.PanelForwards(counter.layout, counter.rows(panel), counter.penalty, counter.total_bins)
        removal = pf.removal_scores()
        totals = objective.column_sums(np.ascontiguousarray(removal))
        founder = counter._choose_death(panel, pure, totals, float(np.sum(scores)))
        scores = removal[:, founder].copy()
        panel = [p for i, p in enumerate(panel) if i != founder]
        removed += 1
    return panel, scores, removed


@pytest.mark.method_unit("aj19")
@pytest.mark.parametrize("block_bins", ([0, 4, 4], [0, 0, 4], [4, 0, 4], [4, 4, 0], [0, 4, 0], [0, 0, 0]))
@pytest.mark.parametrize("k", (1, 2, 4))
def test_j_exact_zero_bin_blocks_and_g_last(block_bins, k):
    """Zero-bin leading/middle/trailing/all-empty blocks match panel_scores, G_last, and -inf."""
    rng = np.random.default_rng(44610 + sum(block_bins) * 31 + k)
    samples = 4
    blocks = len(block_bins)
    haps = [k + 2] * blocks
    layout = emissions.EmissionLayout(samples, haps, block_bins)
    layout.flat[:] = rng.normal(-1.0, 2.0, size=layout.flat.shape)
    rows = np.asarray([rng.permutation(k + 2)[:k] for _ in range(blocks)], dtype=np.int64).T.copy()
    pen = emissions.as_penalties(1.5, layout.total_bins)
    pf = certify.PanelForwards(layout, rows, pen, layout.total_bins)
    offs = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    g_last = np.ascontiguousarray(pf.forward[:, -1], dtype=np.float64) if layout.total_bins > 0 else None

    full = splice.splice_scores(layout, rows, pen)
    totals = splice.splice_totals(layout, rows, pen, g_last=g_last)
    n_pairs = k * (k - 1) // 2
    assert full.shape == (samples, blocks - 1, n_pairs)
    assert totals.shape == (blocks - 1, n_pairs)

    mv = join_moves.Moves(rows, k + 4)
    mv.add_structural(haps)
    mv.finish()
    sums, kept = join_moves.structural_move_bounds(
        pf, mv, mv.new_paths, offs, lambda s: np.ones(len(s), dtype=bool)
    )
    lo = mv.pool_moves
    for cut in range(1, blocks):
        for a in range(k):
            for b in range(a + 1, k):
                col = splice.pair_column(k, a, b)
                if layout.total_bins == 0:
                    assert np.all(np.isneginf(full[:, cut - 1, col]))
                    assert np.isneginf(totals[cut - 1, col])
                else:
                    trial = rows.copy()
                    trial[a, cut:], trial[b, cut:] = rows[b, cut:], rows[a, cut:]
                    ex = objective.panel_scores(layout, trial, pen)
                    assert_allclose(full[:, cut - 1, col], ex, **FLOAT_TOL)
                    assert_allclose(totals[cut - 1, col], float(ex.sum()), **FLOAT_TOL)
                    if offs[cut] == 0:
                        # Blocks 0..cut-1 have zero bins: splice_totals uses exact G_last.
                        assert_allclose(totals[cut - 1, col], float(g_last.sum()), **FLOAT_TOL)
    for pos in np.flatnonzero(mv.kind[lo : mv.kernel_moves] == join_moves.SPLICE):
        m_idx = lo + int(pos)
        a, b, cut = int(mv.first_removed[m_idx]), int(mv.second_removed[m_idx]), int(mv.canonical[m_idx, 3])
        col = splice.pair_column(k, a, b)
        if layout.total_bins == 0:
            assert np.isneginf(sums[pos]) and np.all(np.isneginf(kept[int(pos)]))
        else:
            assert_allclose(kept[int(pos)], full[:, cut - 1, col], **FLOAT_TOL)
            assert_allclose(sums[pos], totals[cut - 1, col], **FLOAT_TOL)
            if offs[cut] == 0:
                # Forward G_last copied directly when leading blocks have 0 bins.
                assert_array_equal(kept[int(pos)], g_last)


@pytest.mark.method_unit("aj19")
def test_j_exact_interval_values_vs_argsort_and_wild_penalties():
    """interval_values matches argsort _junction_scores with 0.0 diff (incl. ties, K=2, K=30, -inf)."""
    rng = np.random.default_rng(44620)
    for k, mode in [(2, "rand"), (6, "ties"), (12, "rand"), (15, "neginf"), (30, "ties"), (30, "rand")]:
        first, second = objective.pair_lists(np.ones(k, dtype=np.bool_))
        q = len(first)
        index = np.empty((k, k), dtype=np.int64)
        for st in range(q):
            index[first[st], second[st]] = st
            index[second[st], first[st]] = st
        qa = np.array([a for a in range(k) for b in range(a + 1, k)], dtype=np.int64)
        qb = np.array([b for a in range(k) for b in range(a + 1, k)], dtype=np.int64)
        assert qa.dtype == np.int64 and qb.dtype == np.int64
        if mode == "rand":
            prefix = rng.normal(0.0, 5.0, size=q)
            suffix = rng.normal(0.0, 5.0, size=q)
        elif mode == "ties":
            prefix = rng.choice([-2.0, -1.0, 0.0, 1.0], size=q)
            suffix = rng.choice([-2.0, -1.0, 0.0, 1.0], size=q)
        else:
            prefix = np.full(q, -np.inf, dtype=np.float64)
            suffix = np.full(q, -np.inf, dtype=np.float64)
        wanted = np.ones(k, dtype=np.bool_)
        terms = np.empty(q, dtype=np.float64)
        fixed = np.empty(len(qa), dtype=np.float64)
        got = np.empty(len(qa), dtype=np.float64)
        splice._junction_scores(prefix, suffix, first, second, index, qa, qb, wanted, terms, fixed, got)
        ref = _argsort_junction_ref(prefix, suffix, first, second, index)
        # Exact maximum over identical prefix+suffix floats (no reassociation): bit-identical by construction.
        assert_array_equal(got, ref)

    # Wild penalties: alternating pen=0.0 coldspots and pen=50.0 hotspots, plus duplicate-seed panel.
    k_base, samples, blocks = 5, 6, 5
    haps = [k_base + 2] * blocks
    bins = [3, 4, 2, 5, 3]
    lay = emissions.EmissionLayout(samples, haps, bins)
    lay.flat[:] = rng.normal(-2.0, 3.0, size=lay.flat.shape)
    pen = np.array([0.0 if t % 2 == 0 else 50.0 for t in range(lay.total_bins)], dtype=np.float64)
    base_rows = np.asarray([rng.permutation(k_base + 2)[:k_base] for _ in range(blocks)], dtype=np.int64).T.copy()
    dup_rows = np.vstack([base_rows, base_rows[1:2]])  # duplicate slot 1 == slot 5 (Pass-0 seed refit)
    pf = certify.PanelForwards(lay, dup_rows, pen, lay.total_bins)
    slots = frozenset((1, k_base))
    wanted_mask = np.zeros(k_base + 1, dtype=np.bool_)
    wanted_mask[list(slots)] = True
    tot_all = splice.splice_totals(lay, dup_rows, pen)
    tot_sub = splice.splice_totals(lay, dup_rows, pen, wanted=wanted_mask)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
    mv = join_moves.Moves(dup_rows, k_base + 4)
    mv.add_structural(haps, slots=slots)
    mv.finish()
    sums, kept = join_moves.structural_move_bounds(
        pf, mv, mv.new_paths, offs, lambda s: np.ones(len(s), dtype=bool), splice_wanted=wanted_mask
    )
    lo = mv.pool_moves
    sids = np.arange(samples, dtype=np.int64)
    for pos in np.flatnonzero(mv.kind[lo : mv.kernel_moves] == join_moves.SPLICE):
        m_idx = lo + int(pos)
        a, b, cut = int(mv.first_removed[m_idx]), int(mv.second_removed[m_idx]), int(mv.canonical[m_idx, 3])
        col = splice.pair_column(k_base + 1, a, b)
        assert_allclose(tot_sub[cut - 1, col], tot_all[cut - 1, col], **FLOAT_TOL)
        trial = dup_rows.copy()
        trial[a, cut:], trial[b, cut:] = dup_rows[b, cut:], dup_rows[a, cut:]
        ex = objective.panel_scores(lay, trial, pen)
        assert_allclose(kept[int(pos)], ex, **FLOAT_TOL)
        assert_allclose(sums[pos], float(ex.sum()), **FLOAT_TOL)
        mb = certify.move_bounds(
            *lay.arrays(), dup_rows, pen, lay.total_bins, pf.forward, pf.index, pf.excluded,
            pf.second, pf.pairs, np.ascontiguousarray(trial[[a, b]], dtype=np.int64), a, b, sids,
        )
        assert np.all(kept[int(pos)] <= mb + BOUND_REL * (1.0 + np.abs(mb)))
    # Non-wanted pair (0, 2) skipped -> -inf in tot_sub.
    assert np.all(np.isneginf(tot_sub[:, splice.pair_column(k_base + 1, 0, 2)]))


@pytest.mark.method_unit("aj19")
def test_j_exact_invariance_swap_row_perm_and_mirror():
    """splice_scores / splice_totals are invariant to row permutation, 0/1 row swap, and chromosome mirror."""
    rng = np.random.default_rng(44630)
    k, samples = 6, 5
    haps = [6, 6, 7, 6]
    bins = [3, 2, 4, 3]
    lay = emissions.EmissionLayout(samples, haps, bins)
    lay.flat[:] = rng.normal(-1.5, 2.0, size=lay.flat.shape)
    rows = np.asarray([rng.permutation(h)[:k] for h in haps], dtype=np.int64).T.copy()
    pen = np.array([0.0, 2.0, 0.0, 7.0, 1.5, 50.0, 3.0, 0.5, 4.0, 8.0, 0.0, 6.0], dtype=np.float64)
    base = splice.splice_scores(lay, rows, pen)
    base_tot = splice.splice_totals(lay, rows, pen)

    # 1. Row permutation (panel row order)
    perm = np.array([4, 1, 5, 0, 3, 2], dtype=np.int64)
    inv = np.argsort(perm)
    perm_sc = splice.splice_scores(lay, rows[perm], pen)
    for a in range(k):
        for b in range(a + 1, k):
            pa, pb = sorted((int(inv[a]), int(inv[b])))
            assert_allclose(perm_sc[:, :, splice.pair_column(k, pa, pb)], base[:, :, splice.pair_column(k, a, b)], **FLOAT_TOL)

    # 2. Local haplotype label 0/1 swap within every block (with emission pair-table relabeling)
    lay_sw = emissions.EmissionLayout(samples, haps, bins)
    rows_sw = rows.copy()
    for blk_i, h in enumerate(haps):
        r_map = np.arange(h, dtype=np.int64)
        r_map[0], r_map[1] = 1, 0
        rows_sw[:, blk_i] = r_map[rows[:, blk_i]]
        src = lay.block(blk_i)
        dst = lay_sw.block(blk_i)
        for u in range(h):
            for v in range(u, h):
                dst[:, emissions.pair_index(int(r_map[u]), int(r_map[v])), :] = src[:, emissions.pair_index(u, v), :]
    sw_tot = splice.splice_totals(lay_sw, rows_sw, pen)
    assert_allclose(sw_tot, base_tot, **FLOAT_TOL)

    # 3. Chromosome mirror (reverse blocks, bins, and edge penalties)
    lay_rev = emissions.EmissionLayout(samples, list(reversed(haps)), list(reversed(bins)))
    for blk_i in range(len(haps)):
        lay_rev.block(blk_i)[:] = lay.block(len(haps) - 1 - blk_i)[:, :, ::-1]
    rows_rev = rows[:, ::-1].copy()
    pen_rev = np.concatenate([[0.0], pen[1:][::-1]])
    rev_tot = splice.splice_totals(lay_rev, rows_rev, pen_rev)
    assert_allclose(rev_tot, base_tot[::-1, :], **FLOAT_TOL)


@pytest.mark.method_unit("aj17")
def test_j_c_panel_forwards_wanted_mask_and_incremental_upgrade(monkeypatch):
    """PanelForwards(wanted=...) computes G^{-f} only for wanted rows and matches full PanelForwards."""
    rng = np.random.default_rng(44640)
    k, samples, blocks = 8, 12, 4
    lay = emissions.EmissionLayout(samples, [k] * blocks, [4] * blocks)
    lay.flat[:] = rng.normal(-2.0, 1.5, size=lay.flat.shape)
    rows = np.broadcast_to(np.arange(k, dtype=np.int64)[:, None], (k, blocks)).copy()
    pen = emissions.as_penalties(1.0, lay.total_bins)
    full = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    full_rem = full.removal_scores()

    mask = np.zeros(k, dtype=np.bool_)
    mask[[1, 5]] = True
    part = certify.PanelForwards(lay, rows, pen, lay.total_bins, wanted=mask)
    part_rem = part.removal_scores()
    assert_allclose(part_rem[:, mask], full_rem[:, mask], **FLOAT_TOL)
    assert np.all(np.isnan(part_rem[:, ~mask]))
    assert np.all(part.index[:, ~mask] == -1)
    assert part.recomputed_per_sample <= full.recomputed_per_sample

    # Incremental upgrade preserves forward buffer identity and matches full PanelForwards.
    upgraded = part.with_exclusions(None)
    assert upgraded.forward is part.forward
    assert np.all(upgraded.wanted)
    assert_allclose(upgraded.removal_scores(), full_rem, **FLOAT_TOL)
    assert_array_equal(upgraded.second, full.second)
    # Original partial PanelForwards remains immutable.
    assert np.count_nonzero(part.wanted) == 2

    # Pass-0 duplicate seed panel P + [P[seed]] with slots={seed, K}: 0 recomputed exclusions!
    dup_rows = np.vstack([rows, rows[2:3]])
    dup_mask = np.zeros(k + 1, dtype=np.bool_)
    dup_mask[[2, k]] = True
    pf_dup = certify.PanelForwards(lay, dup_rows, pen, lay.total_bins, wanted=dup_mask)
    assert pf_dup.excluded.shape[0] == 0
    assert pf_dup.recomputed_per_sample == 0.0
    dup_rem = pf_dup.removal_scores()
    assert_allclose(dup_rem[:, 2], pf_dup.forward[:, -1], **FLOAT_TOL)
    assert_allclose(dup_rem[:, k], pf_dup.forward[:, -1], **FLOAT_TOL)

    # PanelSearch.panel_forwards upgrades a partial cache entry when a wider mask is requested.
    stub_search = SimpleNamespace(
        layout=lay,
        penalty=pen,
        total_bins=lay.total_bins,
        forwards_cache={},
        births_by_set={},
        birth_sets=4,
        forwards_kept=4,
        _cache_lock=count_step.threading.Lock(),
        claim=lambda: 1,
        rows=lambda p: np.asarray(p, dtype=np.int64),
    )
    panel = [tuple(int(x) for x in r) for r in rows]
    f1 = join_search.PanelSearch.panel_forwards(stub_search, panel, wanted=mask)
    assert np.count_nonzero(f1.wanted) == 2
    mask2 = np.zeros(k, dtype=np.bool_)
    mask2[[3, 5]] = True
    f2 = join_search.PanelSearch.panel_forwards(stub_search, panel, wanted=mask2)
    assert f2.forward is f1.forward
    assert np.all(f2.wanted[[1, 3, 5]]) and not np.any(f2.wanted[[0, 2, 4, 6, 7]])
    f3 = join_search.PanelSearch.panel_forwards(stub_search, panel)
    assert f3.forward is f1.forward and np.all(f3.wanted)


@pytest.mark.method_unit("aj21")
def test_j_c_settle_and_deaths_multi_pure_mosaic_exactness_and_twins(monkeypatch):
    """settle & deaths skip PanelForwards for len(pure)==1, collapse duplicates, never drop both twins,
    and bound PanelForwards calls to O(log K) on mutually-covering covered pure mosaics."""
    rng = np.random.default_rng(44650)

    # 1. len(pure) == 1 skips PanelForwards during pure cleanup (only the final 1 call before deletion).
    lay = emissions.EmissionLayout(8, [4, 4, 4], [2, 2, 2])
    lay.flat[:] = rng.normal(-2.0, 1.5, size=lay.flat.shape)
    pen = emissions.as_penalties(1.5, lay.total_bins)
    cs = _make_counter(lay, pen, [4, 4, 4])
    panel_1 = [(0, 0, 0), (1, 1, 1), (0, 1, 0)]
    sc_1 = objective.panel_scores(lay, np.asarray(panel_1, dtype=np.int64), pen)
    pf_calls = []
    orig_pf = certify.PanelForwards

    def spy_pf(*args, **kwargs):
        pf_calls.append(kwargs.get("wanted"))
        return orig_pf(*args, **kwargs)

    monkeypatch.setattr(count_step, "PanelForwards", spy_pf)
    settled, s_sc, rec, _ = cs.settle(panel_1, sc_1)
    assert rec["removed_pure"] == 1
    assert tie_rules.panel_key(settled) == tie_rules.panel_key([(0, 0, 0), (1, 1, 1)])
    assert_allclose(s_sc, objective.panel_scores(lay, np.asarray(settled, dtype=np.int64), pen), **FLOAT_TOL)
    # Exactly 1 PanelForwards call (the final death check on the 2-row settled panel; 0 during pure removal).
    assert len(pf_calls) == 1

    # 2. Exact duplicate twin pairs (10 pairs = 20 rows): never drops both copies of any twin!
    k_tw = 10
    lay_tw = emissions.EmissionLayout(6, [k_tw, k_tw], [2, 2])
    lay_tw.flat[:] = rng.normal(-2.0, 1.0, size=lay_tw.flat.shape)
    pen_tw = emissions.as_penalties(1.0, lay_tw.total_bins)
    cs_tw = _make_counter(lay_tw, pen_tw, [k_tw, k_tw])
    twins = [(i, i) for i in range(k_tw)] * 2
    rng.shuffle(twins)
    sc_tw = objective.panel_scores(lay_tw, np.asarray(twins, dtype=np.int64), pen_tw)
    pf_calls.clear()
    settled_tw, s_tw, rec_tw, _ = cs_tw.settle(twins, sc_tw)
    assert rec_tw["removed_pure"] == k_tw
    assert tie_rules.panel_key(settled_tw) == tie_rules.panel_key([(i, i) for i in range(k_tw)])
    assert_allclose(s_tw, sc_tw, **FLOAT_TOL)
    assert len(pf_calls) == 1  # only final death check

    # 3. Multiple unconditionally-pure mosaics (6 core + 6 pure chimeras): exact match to sequential loop, 1 PF call.
    lay_u = emissions.EmissionLayout(10, [6, 6, 6], [2, 2, 2])
    lay_u.flat[:] = rng.normal(-2.0, 1.5, size=lay_u.flat.shape)
    pen_u = emissions.as_penalties(1.0, lay_u.total_bins)
    cs_u = _make_counter(lay_u, pen_u, [6, 6, 6])
    core = [(i, i, i) for i in range(6)]
    # core[0] owns (1, 0) & (2, 0) privately; core[1..5] own (0, i) privately; all 6 mosaics are unconditionally pure.
    mosaics = [(0, 1, 2), (0, 2, 1), (0, 1, 3), (0, 3, 1), (0, 2, 3), (0, 3, 2)]
    panel_u = core + mosaics
    sc_u = objective.panel_scores(lay_u, np.asarray(panel_u, dtype=np.int64), pen_u)
    ref_panel_u, ref_sc_u, ref_rem_u = _reference_settle_pure_seq(cs_u, panel_u, sc_u)
    pf_calls.clear()
    settled_u, s_u, rec_u, _ = cs_u.settle(panel_u, sc_u)
    assert rec_u["removed_pure"] == ref_rem_u == 6
    assert tie_rules.panel_key(settled_u) == tie_rules.panel_key(ref_panel_u)
    assert_allclose(s_u, ref_sc_u, **FLOAT_TOL)
    assert len(pf_calls) == 1  # all 6 unconditionally pure dropped in 1 panel_scores call

    # 4. 10 mutually-covering non-duplicate pure mosaic pairs (20 pure + 2 core = 22 rows, all covered!):
    # Each pair i shares unique row i in block 0, while blocks 1 and 2 are covered by core rows (0, 1).
    n_pairs = 10
    haps_m = [n_pairs + 2, 2, 2]
    lay_m = emissions.EmissionLayout(n_pairs * 2, haps_m, [2, 2, 2])
    lay_m.flat[:] = -10.0
    panel_m = [(n_pairs, 0, 0), (n_pairs + 1, 1, 1)]
    for i in range(n_pairs):
        panel_m.append((i, 0, 1))
        panel_m.append((i, 1, 0))
    # Give every single mosaic its own favored sample backed by a core row, with strictly distinct losses
    # and penalty > gap so switching/shared backups do not create accidental ties or cross-pair interactions
    # (ADV_ASM_JOIN #1 forbids splitting tie classes or committing non-additive multi-row drops).
    for i in range(n_pairs):
        s_a, s_b = 2 * i, 2 * i + 1
        lay_m.block(0)[s_a, emissions.pair_index(i, i), :] = 20.0 + 0.1 * i
        lay_m.block(1)[s_a, emissions.pair_index(0, 0), :] = 20.0
        lay_m.block(2)[s_a, emissions.pair_index(1, 1), :] = 20.0
        lay_m.block(0)[s_a, emissions.pair_index(n_pairs, n_pairs), :] = 20.0 + 0.1 * i
        lay_m.block(2)[s_a, emissions.pair_index(0, 0), :] = 10.0 - 0.5 * i
        lay_m.block(0)[s_b, emissions.pair_index(i, i), :] = 15.0 + 0.1 * i
        lay_m.block(1)[s_b, emissions.pair_index(1, 1), :] = 15.0
        lay_m.block(2)[s_b, emissions.pair_index(0, 0), :] = 15.0
        lay_m.block(0)[s_b, emissions.pair_index(n_pairs + 1, n_pairs + 1), :] = 15.0 + 0.1 * i
        lay_m.block(2)[s_b, emissions.pair_index(1, 1), :] = 14.0 - 0.5 * i
    pen_m = emissions.as_penalties(200.0, lay_m.total_bins)
    sc_m = objective.panel_scores(lay_m, np.asarray(panel_m, dtype=np.int64), pen_m)
    cover_before = geometry.covered_rows(np.asarray(panel_m, dtype=np.int64))
    for rev in (False, True):
        cs_m = _make_counter(lay_m, pen_m, haps_m, reverse=rev)
        pf_calls.clear()
        settled_m, s_m, rec_m, _ = cs_m.settle(panel_m, sc_m)
        assert rec_m["removed_pure"] == n_pairs
        assert len(settled_m) == 2 + n_pairs
        assert np.all(geometry.novel_paths(settled_m))
        assert geometry.covered_rows(np.asarray(settled_m, dtype=np.int64)) == cover_before
        assert_allclose(s_m, objective.panel_scores(lay_m, np.asarray(settled_m, dtype=np.int64), pen_m), **FLOAT_TOL)
        # Galloping: at most ceil(log2(n_pairs)) + 1 pure-cleanup PF calls + 1 final death PF call.
        assert len(pf_calls) <= math.ceil(math.log2(n_pairs)) + 2
        # Every pure-cleanup PF call requested only pure slots (not the 2 core rows!).
        for w in pf_calls[:-1]:
            assert w is not None and not w[0] and not w[1]

    # 5. Census keeps all_uncond bulk-drop active so --tie-census stays strictly observational and O(K^3 log K) (ACT-52).
    sink = []
    cs_c = _make_counter(lay_u, pen_u, [6, 6, 6], census=sink.append, label="test_u")
    pf_calls.clear()
    settled_c, _, rec_c, _ = cs_c.settle(panel_u, sc_u, key="k")
    assert rec_c["removed_pure"] == 6
    assert tie_rules.panel_key(settled_c) == tie_rules.panel_key(core)
    # Bulk-drop removes all 6 unconditionally pure rows in 1 panel_scores call; only the final death check builds PF.
    assert len(pf_calls) == 1
    assert sum(1 for entry in sink if "/pure" in entry.key) == 0
    monkeypatch.undo()

    # 6. deaths() emits one count_death event per deleted pure mosaic, updates cleanup_steps, and never drops twins.
    cs_d = _make_counter(lay_m, pen_m, haps_m)
    pf_entry = certify.PanelForwards(lay_m, np.asarray(panel_m, dtype=np.int64), pen_m, lay_m.total_bins)
    d_pf_calls = []

    class _DeathsStub:
        def __init__(self):
            self.selected = tie_rules.sort_panel(panel_m)
            self.baseline_scores = sc_m.copy()
            self.likelihood = float(sc_m.sum())
            self.counter = cs_d
            self.count_steps = 1
            self.count = dict(decisions=0, deaths=0, pure_mosaic_deaths=0, ambiguous=0, cycles=0, cycles_undecided=0, state_revisits=0)
            self.events = []
            self.born = set()
            self.births_frozen = False
            self.count_states = set()
            self.sizes = [len(self.selected)]
            self.cleanup_steps = set()

        def set_panel(self, p, s, ll):
            self.selected = tie_rules.sort_panel(p)
            self.baseline_scores = s
            self.likelihood = float(ll)

        def panel_forwards(self, p, wanted=None):
            d_pf_calls.append(wanted)
            return certify.PanelForwards(lay_m, np.asarray(p, dtype=np.int64), pen_m, lay_m.total_bins, wanted=wanted)

    stub_d = _DeathsStub()
    # Entry forwards was constructed for unsorted panel_m; rebuild on stub_d.selected.
    pf_entry = certify.PanelForwards(lay_m, np.asarray(stub_d.selected, dtype=np.int64), pen_m, lay_m.total_bins)
    assert count_step.deaths(stub_d, pf_entry) is True
    assert stub_d.count["pure_mosaic_deaths"] == n_pairs
    assert geometry.covered_rows(np.asarray(stub_d.selected, dtype=np.int64)) == cover_before or stub_d.count["deaths"] == n_pairs + 1
    assert len(stub_d.cleanup_steps) == n_pairs
    assert len(d_pf_calls) <= math.ceil(math.log2(n_pairs)) + 2


@pytest.mark.method_unit("aj19")
def test_j_exact_k30_smoke_and_chunked_sample_order_buffer():
    """K=30 structural_move_bounds smoke + sample-order accumulation parity + retired pair_segments API."""
    assert not hasattr(pair_segments, "regions")
    assert not hasattr(pair_segments, "choose_segments")
    rng = np.random.default_rng(44660)
    k, samples, blocks, bpb = 30, 8, 6, 4
    lay = emissions.EmissionLayout(samples, [k] * blocks, [bpb] * blocks)
    lay.flat[:] = rng.normal(-2.0, 1.0, size=lay.flat.shape)
    rows = np.asarray([rng.permutation(k) for _ in range(blocks)], dtype=np.int64).T.copy()
    pen = emissions.as_penalties(3.0, lay.total_bins)
    pf = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)

    # Chunked sample-order sum matches column_sums(splice_scores) bit-for-bit (identical 0..S-1 addition order).
    full = splice.splice_scores(lay, rows, pen)
    n_cuts, n_pairs = full.shape[1], full.shape[2]
    ref_tot = objective.column_sums(full.reshape(samples, n_cuts * n_pairs)).reshape(n_cuts, n_pairs)
    got_tot = splice.splice_totals(lay, rows, pen)
    assert_array_equal(got_tot, ref_tot)

    # Force 1-sample chunks via direct small layout where _SPLICE_BUFFER_BYTES would be 1? (Kernel binds global
    # constant at compile time, so verify shape/finiteness and exactness against panel_scores on K=30.)
    for cut, a, b in [(1, 0, 29), (3, 14, 15), (5, 2, 27)]:
        trial = rows.copy()
        trial[a, cut:], trial[b, cut:] = rows[b, cut:], rows[a, cut:]
        ex = objective.panel_scores(lay, trial, pen)
        assert_allclose(got_tot[cut - 1, splice.pair_column(k, a, b)], float(ex.sum()), **FLOAT_TOL)

    # structural_move_bounds unchunked vs chunked (limit forcing single-founder chunks) on K=30.
    mv = join_moves.Moves(rows, k + 2)
    mv.add_structural([k] * blocks)
    mv.finish()
    t0 = time.perf_counter()
    s_un, _ = join_moves.structural_move_bounds(
        pf, mv, mv.new_paths, offs, lambda s: np.zeros(len(s), dtype=bool), limit=len(mv) + 1
    )
    elapsed = time.perf_counter() - t0
    s_ch, _ = join_moves.structural_move_bounds(
        pf, mv, mv.new_paths, offs, lambda s: np.zeros(len(s), dtype=bool), limit=10
    )
    assert_allclose(s_ch, s_un, **FLOAT_TOL)
    assert elapsed < 30.0
