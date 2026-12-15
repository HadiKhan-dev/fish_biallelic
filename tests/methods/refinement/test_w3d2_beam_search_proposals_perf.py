"""Wave 3D2 regression & scientific-equivalence tests:
- B-059: WindowBeam zero inner-loop allocations, hoisted focal-independent state tables, scalar dominates.
- B-060: seeded_search filter-before-gather (search_emissions) & cache-friendly prepare layout.
- B-061: seeded_search O(P W + U W log U) hash-dedup/mergesort unique & prefix-trie interval_scores.
- B-191: proposals.window_dp K-scaled _store_limit, multi-slot LRU background cache, and c_s buffer reuse.
"""

from __future__ import annotations

import numpy as np
import pytest
from numba.typed import List
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core import kernels as core_kernels
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly.refinement import beam as beam_mod
from haplotype_reconstruction.science.assembly.refinement import proposals, seeded_search
from haplotype_reconstruction.science.assembly.refinement.beam import (
    WindowBeam,
    _beam_state_tables,
    _beam_template_shared,
    beam_template,
    box_unit,
    dominates,
    extend,
    normalized,
    potts_bin_messages,
    rank_children,
    unit_tables,
)
from haplotype_reconstruction.science.assembly.refinement.emissions import pair_index
from haplotype_reconstruction.science.assembly.refinement.objective import unordered_pairs
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    DEFAULT_RESET_RATE,
    HYBRID_FRONTIER,
    MAP_PROBABILITY_FLOOR,
)
from haplotype_reconstruction.science.assembly.refinement.window import switch_cost
from tests.methods.refinement import _builders as B

pytestmark = pytest.mark.method_unit("rs05", "rs06", "rs07", "rs15", "rs16")


def _assert_zero_undeclared(module):
    for decl in core_kernels.declarations():
        if decl.module != module.__name__ or not decl.overloads:
            continue
        compiled = set(decl.dispatcher.overloads)
        undeclared = compiled - set(decl.overloads)
        assert not undeclared, f"{decl.module}.{decl.function} compiled undeclared overloads: {undeclared}"


# ---------------------------------------------------------------------------
# Reference implementations (independent pure-Python / NumPy oracles)
# ---------------------------------------------------------------------------


def _ref_unit_tables(logs, cols, first, second, focal, tail):
    n, b, _ = logs.shape
    active = np.where((first == focal) | (second == focal))[0]
    bg = np.where((first != focal) & (second != focal))[0]
    prefix = np.zeros((n, b + 1, len(bg)))
    seg = np.full((n, b, b), -np.inf)
    endseg = np.full((n, b), -np.inf)
    for s in range(n):
        for zi, state in enumerate(bg):
            aa, bb = int(first[state]), int(second[state])
            for j in range(b):
                e = logs[s, j, 1 + int(beam_mod.pair(int(cols[aa, j]), int(cols[bb, j])))] if logs[s, j, 0] != 0 else 0.0
                prefix[s, j + 1, zi] = prefix[s, j, zi] + e
            for t in range(b):
                endseg[s, t] = max(endseg[s, t], prefix[s, b, zi] - prefix[s, t, zi] + tail[s, state])
                for j in range(t, b):
                    seg[s, t, j] = max(seg[s, t, j], prefix[s, j + 1, zi] - prefix[s, t, zi])
    return active, bg, prefix, seg, endseg


def _ref_box_unit(logs, rho, states, cols, candidates, first, second, focal, tail):
    active, bg, prefix, seg, _ = _ref_unit_tables(logs, cols, first, second, focal, tail)
    n, b, _ = logs.shape
    out = np.full_like(tail, -np.inf)
    for s in range(n):
        ue = np.full(b, -np.inf)
        for zi, z in enumerate(bg):
            for j in range(b):
                ue[j] = max(ue[j], tail[s, z] + prefix[s, b, zi] - prefix[s, j, zi])
        best_floor = np.full(b, -np.inf)
        for r in range(len(candidates)):
            vals = tail[s, active].copy()
            floors = np.full(b, -np.inf)
            for j in range(b - 1, -1, -1):
                if logs[s, j, 0] == 0:
                    continue
                top = ue[j]
                for t in range(j + 1, b):
                    top = max(top, floors[t] + seg[s, j, t - 1])
                for zi, z in enumerate(active):
                    aa, bb = int(first[z]), int(second[z])
                    ra = int(candidates[r, j]) if aa == focal else int(cols[aa, j])
                    rb = int(candidates[r, j]) if bb == focal else int(cols[bb, j])
                    vals[zi] += logs[s, j, 1 + int(beam_mod.pair(ra, rb))]
                    top = max(top, vals[zi])
                floors[j] = top - float(switch_cost(float(rho[s, j]), int(states)))
                vals = np.maximum(vals, floors[j])
            out[s, active] = np.maximum(out[s, active], vals)
            best_floor = np.maximum(best_floor, floors)
        for zi, z in enumerate(bg):
            val = tail[s, z] + prefix[s, b, zi]
            for j in range(b):
                val = max(val, best_floor[j] + prefix[s, j, zi])
            out[s, z] = val
    return out


def _ref_rank_children(messages, logs, rho, states, cols, candidates, first, second, focal, tail, active, bg, prefix, seg, endseg):
    parents, n, _ = messages.shape
    b = logs.shape[1]
    rmax = len(candidates)
    totals = np.zeros((parents, rmax))
    for p in range(parents):
        for s in range(n):
            bgbase = np.full(b, -np.inf)
            endbase = -np.inf
            bgstart = -np.inf
            for zi, z in enumerate(bg):
                bgstart = max(bgstart, messages[p, s, z])
                endbase = max(endbase, messages[p, s, z] + prefix[s, b, zi] + tail[s, z])
                for j in range(b):
                    bgbase[j] = max(bgbase[j], messages[p, s, z] + prefix[s, j + 1, zi])
            for r in range(rmax):
                focalvals = messages[p, s, active].copy()
                floors = np.full(b, -np.inf)
                bgmax = bgstart
                for j in range(b):
                    if logs[s, j, 0] != 0:
                        fl = max(bgmax, float(np.max(focalvals))) - float(switch_cost(float(rho[s, j]), int(states)))
                        floors[j] = fl
                        for zi, z in enumerate(active):
                            aa, bb = int(first[z]), int(second[z])
                            ra = int(candidates[r, j]) if aa == focal else int(cols[aa, j])
                            rb = int(candidates[r, j]) if bb == focal else int(cols[bb, j])
                            focalvals[zi] = max(focalvals[zi], fl) + logs[s, j, 1 + int(beam_mod.pair(ra, rb))]
                    bgmax = bgbase[j]
                    for t in range(j + 1):
                        bgmax = max(bgmax, floors[t] + seg[s, t, j])
                value = endbase
                for t in range(b):
                    value = max(value, floors[t] + endseg[s, t])
                for zi, z in enumerate(active):
                    value = max(value, focalvals[zi] + tail[s, z])
                totals[p, r] += value
    return totals


def _ref_unique(paths, count, incumbent, reverse):
    rows = [tuple(int(v) for v in paths[i]) for i in range(count)]
    inc = tuple(int(v) for v in incumbent)

    def key(row):
        out = []
        for u, v in enumerate(row):
            if v == inc[u]:
                out.append((0, 0))
            else:
                out.append((1, -v if reverse else v))
        return tuple(out)

    uniq = sorted(set(rows), key=key)
    if not uniq:
        return np.empty((0, paths.shape[1]), dtype=np.int64)
    return np.asarray(uniq, dtype=np.int64)


# ---------------------------------------------------------------------------
# B-059: WindowBeam zero inner-loop allocs, hoisted state tables, scalar dominates
# ---------------------------------------------------------------------------


def test_b059_beam_unit_kernels_and_dominates_match_reference():
    """unit_tables, box_unit, rank_children, extend, normalized, and dominates match reference
    across multi-bin units with missing/uninformative bins and K=6 founders."""
    rng = np.random.default_rng(34201)
    k_founders, n, b, rmax, parents = 6, 8, 4, 5, 3
    first, second = unordered_pairs(k_founders)
    states = len(first)
    max_pairs = rmax * (rmax + 1) // 2

    logs = np.zeros((n, b, 1 + max_pairs), dtype=np.float64)
    logs[:, :, 0] = rng.choice([0.0, 1.0], size=(n, b), p=[0.25, 0.75])
    logs[:, :, 1:] = rng.normal(scale=0.6, size=(n, b, max_pairs)) * logs[:, :, 0:1]
    rho = np.where(logs[:, :, 0] > 0.0, rng.uniform(0.01, 0.25, size=(n, b)), 0.0)
    cols = rng.integers(0, rmax, size=(k_founders, b), dtype=np.int64)
    candidates = rng.integers(0, rmax, size=(rmax, b), dtype=np.int64)
    tail = rng.normal(scale=1.0, size=(n, states))
    messages = rng.normal(scale=1.0, size=(parents, n, states))

    for focal in range(k_founders):
        act, bg, pref, seg, endseg = unit_tables(logs, cols, first, second, focal, tail)
        r_act, r_bg, r_pref, r_seg, r_endseg = _ref_unit_tables(logs, cols, first, second, focal, tail)
        assert_array_equal(act, r_act)
        assert_array_equal(bg, r_bg)
        # Reordered (a + b) - c vs (b - c) + a agrees well within float64 rounding (AGENTS.md §2.6).
        assert_allclose(pref, r_pref, rtol=1e-9, atol=1e-10)
        assert_allclose(seg, r_seg, rtol=1e-9, atol=1e-10)
        assert_allclose(endseg, r_endseg, rtol=1e-9, atol=1e-10)

        got_box = box_unit(logs, rho, states, cols, candidates, first, second, focal, tail)
        ref_box = _ref_box_unit(logs, rho, states, cols, candidates, first, second, focal, tail)
        assert_allclose(got_box, ref_box, rtol=1e-9, atol=1e-10)

        got_rank = rank_children(
            messages, logs, rho, states, cols, candidates, first, second, focal, tail, act, bg, pref, seg, endseg
        )
        ref_rank = _ref_rank_children(
            messages, logs, rho, states, cols, candidates, first, second, focal, tail, r_act, r_bg, r_pref, r_seg, r_endseg
        )
        assert_allclose(got_rank, ref_rank, rtol=1e-9, atol=1e-10)

        ext = extend(messages[0], logs, rho, states, cols, np.ascontiguousarray(candidates[0]), first, second, focal)
        norm_ext, tot = normalized(ext)
        assert_allclose(np.max(norm_ext, axis=1), np.zeros(n), rtol=1e-9, atol=1e-10)
        assert_allclose(tot, float(np.sum(np.max(ext, axis=1))), rtol=1e-9, atol=1e-10)

    # Scalar dominates: early exit before loop when loser_total - winner_total > tol, and exact inner checks.
    m0, t0 = normalized(messages[0])
    m1, t1 = normalized(messages[1])
    exact_diff = (t0 - t1) + float(np.sum(np.max(m0 - m1, axis=1)))
    assert dominates(m0, t0, m1, t1, exact_diff + 1e-6)
    assert not dominates(m0, t0, m1, t1, exact_diff - 1e-6)
    # Pre-loop early exit case: loser_total - winner_total > tol must immediately return False.
    assert not dominates(m0, 10.0, m1, 5.0, 4.0)
    assert dominates(m0, t0, m0, t0, 0.0)


def test_b059_dominates_propagates_nan_and_neginf_minus_neginf_and_bin_cost_cached():
    """dominates returns False whenever NaN or (-inf) - (-inf) occurs at any state z (including
    z >= 1 followed by finite states) or in totals, matching np.max; bin_cost has cache=True."""
    n, q = 3, 5
    base = np.zeros((n, q), dtype=np.float64)
    base[:, 1:] = -1.0

    # Test NaN and (-inf, -inf) at z = 0, interior z = 1 (followed by finite states), and last z = q - 1.
    for sample_idx in (0, 2):
        for z_pos in (0, 1, q - 1):
            loser_nan = base.copy()
            winner_nan = base.copy()
            loser_nan[sample_idx, z_pos] = np.nan
            assert not dominates(loser_nan, 0.0, winner_nan, 0.0, 1e9)
            assert not dominates(winner_nan, 0.0, loser_nan, 0.0, 1e9)

            loser_inf = base.copy()
            winner_inf = base.copy()
            loser_inf[sample_idx, z_pos] = -np.inf
            winner_inf[sample_idx, z_pos] = -np.inf
            assert not dominates(loser_inf, 0.0, winner_inf, 0.0, 1e9)
            assert not dominates(loser_inf, 0.0, winner_inf, 0.0, np.inf)

    # NaN in totals: (-inf) - (-inf) or explicit NaN must return False.
    assert not dominates(base, -np.inf, base, -np.inf, 1e9)
    assert not dominates(base, np.nan, base, 0.0, 1e9)

    # Verify bin_cost carries cache=True in kernel declarations.
    bin_cost_decls = [
        d for d in core_kernels.declarations() if d.module == beam_mod.__name__ and d.function == "bin_cost"
    ]
    assert len(bin_cost_decls) == 1 and bin_cost_decls[0].cache is True


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("convention", [False, True])
def test_b059_shared_beam_tables_match_beam_template_at_k6_and_zero_undeclared(threads, convention):
    """At K=6 (where F*(nb-1) > 3*states activates hoisted _beam_state_tables + _beam_template_shared),
    WindowBeam.generate matches direct per-focal beam_template exactly for both single- and multi-thread maps."""
    syn = B.make_component(
        44359 + int(convention),
        founders=6,
        blocks=8,
        sites=8,
        samples=24,
        switch_rate=0.06,
        error=0.01,
        extra_rows=1,
    )
    ws = B.workspace(syn)
    truth_X = np.tile(np.arange(6, dtype=np.int64)[:, None], (1, 8))
    chim_X = truth_X.copy()
    # Perturb founder 0 and founder 3 so multiple focals produce genuine offers through the beam.
    chim_X[0, 2:6] = 6
    chim_X[3, 4:8] = 6

    wb = WindowBeam(ws, None, syn.genetic_map, DEFAULT_RESET_RATE, MAP_PROBABILITY_FLOOR)
    templates = [("fine", 0, 8)] if threads == 2 else [("fine", 0, 6), ("fine", 2, 8)]
    props_shared, stats_shared = wb.generate(chim_X, B.team(threads), convention, templates=templates)
    assert len(props_shared) > 0, "Fixture must produce non-empty beam offers to test full forward sweep"

    # Compare every (template, focal) directly against standalone beam_template (no hoisted shared tables).
    first, second = unordered_pairs(len(chim_X))
    states = len(first)
    quantum = float(tie_rules.quantum("refine_F", 0.0))
    haps = np.ascontiguousarray(np.repeat(chim_X, wb.bin_counts, axis=1), np.int64)
    ff, gg = potts_bin_messages(haps, wb.logs, wb.bin_offsets, wb.rho)
    groups_list = [(b, b + 1) for b in range(wb.blocks)]
    groups_arr = np.asarray(groups_list, np.int64)
    logs_l, cc_l, cols_l, choices_l = List(), List(), List(), List()
    cur = np.zeros((wb.blocks, len(chim_X)), np.int64)
    for u, (a_u, c_u) in enumerate(groups_list):
        p = np.arange(ws.panels[a_u].rows, dtype=np.int64)[:, None]
        order_u = sorted(
            range(len(p)),
            key=lambda r: (tuple(wb.leaf_content_keys[b][p[r, b - a_u]] for b in range(a_u, c_u)), tuple(p[r])),
            reverse=convention,
        )
        p = p[order_u]
        for f in range(len(chim_X)):
            cur[u, f] = next(r for r, path in enumerate(p) if np.array_equal(path, chim_X[f, a_u:c_u]))
        lo, hi = wb.bin_offsets[a_u], wb.bin_offsets[c_u]
        logs_l.append(np.ascontiguousarray(wb.logs[:, lo:hi]))
        cc_l.append(np.ascontiguousarray(wb.rho[:, lo:hi]))
        cols_l.append(np.ascontiguousarray(haps[:, lo:hi]))
        choices_l.append(
            np.ascontiguousarray(np.repeat(p[:, 0:1], wb.bin_counts[a_u], axis=1), np.int64)
        )

    for _, a_t, c_t in templates:
        st_list = List.empty_list(beam_mod._BEAM_TABLE)
        for u in range(a_t, c_t):
            st_list.append(_beam_state_tables(logs_l[u], cols_l[u], first, second))
        for f in range(len(chim_X)):
            res_direct = beam_template(
                logs_l, cc_l, states, cols_l, choices_l, first, second, f, groups_arr,
                ff, gg, a_t, c_t, beam_mod.BEAM_WIDTH, cur, quantum,
            )
            res_shared = _beam_template_shared(
                logs_l, cc_l, states, cols_l, choices_l, first, second, f, groups_arr,
                ff, gg, a_t, c_t, beam_mod.BEAM_WIDTH, cur, quantum, st_list,
            )
            assert_array_equal(res_shared[0], res_direct[0])
            assert_array_equal(res_shared[2], res_direct[2])
            # Gain and certificate bounds agree up to float64 rounding (AGENTS.md §2.6).
            if np.isfinite(res_direct[1]):
                assert_allclose(res_shared[1], res_direct[1], rtol=1e-9, atol=1e-10)
            else:
                assert res_shared[1] == res_direct[1]
            for idx in range(len(res_direct[3])):
                if np.isfinite(res_direct[3][idx]):
                    assert_allclose(res_shared[3][idx], res_direct[3][idx], rtol=1e-9, atol=1e-10)
                else:
                    assert res_shared[3][idx] == res_direct[3][idx]

    assert stats_shared["changed"] == len(props_shared)
    _assert_zero_undeclared(beam_mod)


# ---------------------------------------------------------------------------
# B-060: seeded_search filter-before-gather & cache-friendly prepare
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("readonly", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_b060_search_emissions_matches_prepare_plus_search_exactly(readonly, reverse):
    """search_emissions filters relevant samples before allocating (M, B, R, K) and matches
    prepare + search identically across sparse-relevant, zero-relevant, and no-background inputs."""
    rng = np.random.default_rng(44360 + int(reverse) + 2 * int(readonly))
    n, k_founders, units, rmax = 40, 4, 5, 4
    bin_counts = [1, 2, 1, 3, 2]
    first, second = unordered_pairs(k_founders)
    states = len(first)
    cols = rng.integers(0, rmax, size=(units, k_founders), dtype=np.int64)
    offsets = np.r_[0, np.cumsum(np.full(units, rmax, dtype=np.int64))].astype(np.int64)
    cands = np.empty(offsets[-1], dtype=np.int64)
    for u in range(units):
        for r in range(rmax):
            cands[offsets[u] + r] = (rmax - 1 - r) if reverse else r

    emissions = List()
    for bu in bin_counts:
        arr = rng.normal(scale=0.3, size=(n, rmax * (rmax + 1) // 2, bu)).astype(np.float64)
        # Make only samples 0..4 strongly favour focal state with row 3, leaving 87.5% irrelevant.
        arr[:5, pair_index(3, 3), :] += 4.0
        if readonly:
            arr.flags.writeable = False
        emissions.append(arr)

    focal = 0
    incumbent = np.ascontiguousarray(cols[:, focal])
    fz, bg = proposals._focal_layout(focal, first, second)
    penalty = 1.5
    tol = 1e-6

    start = np.zeros((n, states), dtype=np.float64)
    end = np.zeros((n, states), dtype=np.float64)
    # Strongly penalise focal states in start/end for samples 5..39 so only a small subset stays relevant.
    for c in fz:
        start[5:, c] = -50.0
        end[5:, c] = -50.0
    tables = List()
    prefixes, suffixes, segs = List(), List(), List()
    for u in range(units):
        t_u = proposals._state_tables(emissions[u], cols[u], first, second)
        tables.append(t_u)
        pr, su, sg = proposals._unit_tables(*t_u, focal, bg)
        prefixes.append(pr)
        suffixes.append(su)
        segs.append(sg)
    upper = proposals.window_box(
        emissions, cols, cands, offsets, focal, first, second, penalty, end, fz, bg, prefixes, suffixes, segs
    )

    # 1. Sparse relevant subset (5..15% relevant) finds improving path whose gain matches exact path_value.
    best_opt, gain_opt, stats_opt = seeded_search.search_emissions(
        emissions, cols, cands, offsets, focal, incumbent, first, second, fz, bg, penalty, start, end, upper, tol, reverse
    )
    assert 0 < int(stats_opt[1]) < n, f"Expected sparse relevant subset, got {stats_opt[1]}/{n}"
    zeros_n = np.zeros(n, dtype=np.float64)
    base_val = proposals.path_value(emissions, cols, focal, incumbent, first, second, penalty, start, zeros_n, end)
    best_val = proposals.path_value(emissions, cols, focal, best_opt, first, second, penalty, start, zeros_n, end)
    assert_allclose(gain_opt, best_val - base_val, rtol=1e-9, atol=1e-10)
    assert gain_opt >= 0.0

    # 2. Zero relevant samples: strongly favour a pure background pair at every bin so relaxed <= background.
    emissions_none = List()
    for u, bu in enumerate(bin_counts):
        arr_none = np.full((n, rmax * (rmax + 1) // 2, bu), -20.0, dtype=np.float64)
        z_bg = int(bg[0])
        p_bg = int(pair_index(int(cols[u, int(first[z_bg])]), int(cols[u, int(second[z_bg])])))
        arr_none[:, p_bg, :] = 10.0
        if readonly:
            arr_none.flags.writeable = False
        emissions_none.append(arr_none)
    start_none = np.full((n, states), -50.0, dtype=np.float64)
    end_none = np.full((n, states), -50.0, dtype=np.float64)
    start_none[:, int(bg[0])] = 0.0
    end_none[:, int(bg[0])] = 0.0
    prefixes_n, suffixes_n, segs_n = List(), List(), List()
    for u in range(units):
        t_u = proposals._state_tables(emissions_none[u], cols[u], first, second)
        pr, su, sg = proposals._unit_tables(*t_u, focal, bg)
        prefixes_n.append(pr)
        suffixes_n.append(su)
        segs_n.append(sg)
    upper_none = proposals.window_box(
        emissions_none, cols, cands, offsets, focal, first, second, penalty, end_none, fz, bg, prefixes_n, suffixes_n, segs_n
    )
    b0_opt, g0_opt, s0_opt = seeded_search.search_emissions(
        emissions_none, cols, cands, offsets, focal, incumbent, first, second, fz, bg, penalty, start_none, end_none, upper_none, tol, reverse
    )
    assert int(s0_opt[1]) == 0
    assert_array_equal(b0_opt, incumbent)
    assert g0_opt == 0.0

    # 3. Empty background (nb == 0): keeps all n samples and matches exact path_value gain.
    cols1 = np.zeros((units, 1), dtype=np.int64)
    first1, second1 = unordered_pairs(1)
    fz1, bg1 = proposals._focal_layout(0, first1, second1)
    assert len(bg1) == 0 and len(fz1) == 1
    st1 = np.zeros((n, 1), dtype=np.float64)
    en1 = np.zeros((n, 1), dtype=np.float64)
    up1 = np.zeros((units + 1, n, 1), dtype=np.float64)
    inc1 = np.zeros(units, dtype=np.int64)
    b1_opt, g1_opt, s1_opt = seeded_search.search_emissions(
        emissions, cols1, cands, offsets, 0, inc1, first1, second1, fz1, bg1, penalty, st1, en1, up1, tol, reverse
    )
    assert int(s1_opt[1]) == n
    base1 = proposals.path_value(emissions, cols1, 0, inc1, first1, second1, penalty, st1, zeros_n, en1)
    best1 = proposals.path_value(emissions, cols1, 0, b1_opt, first1, second1, penalty, st1, zeros_n, en1)
    assert_allclose(g1_opt, best1 - base1, rtol=1e-9, atol=1e-10)

    _assert_zero_undeclared(seeded_search)


# ---------------------------------------------------------------------------
# B-061: seeded_search fast unique & prefix-trie / last_diff interval_scores
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reverse", [False, True])
def test_b061_unique_matches_canonical_reference_across_edge_cases_and_scale(reverse):
    """Hash-dedup + iterative mergesort unique preserves exact incumbent-first canonical order."""
    rng = np.random.default_rng(44361 + int(reverse))
    width = 10
    incumbent = np.array([2, 0, 5, 1, 3, 2, 4, 0, 1, 2], dtype=np.int64)

    # Empty, singleton, partial count < len(paths), heavy duplicates, all unique.
    empty = np.empty((0, width), dtype=np.int64)
    assert_array_equal(seeded_search.unique(empty, 0, incumbent, reverse), _ref_unique(empty, 0, incumbent, reverse))

    one = np.array([incumbent], dtype=np.int64)
    assert_array_equal(seeded_search.unique(one, 1, incumbent, reverse), _ref_unique(one, 1, incumbent, reverse))

    # Heavy duplicates + incumbent + partial count.
    pool = rng.integers(0, 6, size=(25, width), dtype=np.int64)
    pool[0] = incumbent
    heavy = pool[rng.integers(0, len(pool), size=400)]
    for cnt in (1, 7, 150, 400):
        got = seeded_search.unique(heavy, cnt, incumbent, reverse)
        ref = _ref_unique(heavy, cnt, incumbent, reverse)
        assert_array_equal(got, ref)

    # All-distinct rows at P = 512 (exercises multi-level mergesort + hash table resize).
    distinct = rng.integers(0, 50, size=(512, width), dtype=np.int64)
    distinct[17] = incumbent
    got_d = seeded_search.unique(distinct, len(distinct), incumbent, reverse)
    ref_d = _ref_unique(distinct, len(distinct), incumbent, reverse)
    assert_array_equal(got_d, ref_d)


def test_b061_interval_scores_prefix_trie_and_last_diff_match_direct_h_reference():
    """interval_scores with prefix-trie sharing, last_diff early stop, base_b split, and incremental
    prefix matches direct h_reference across unsorted, duplicate, trailing-unchanged, and shared-prefix seeds."""
    rng = np.random.default_rng(44362)
    n, k_founders, units, rmax = 6, 3, 6, 5
    bin_counts = [1, 3, 2, 1, 4, 2]
    arrays = [rng.normal(scale=0.4, size=(n, rmax * (rmax + 1) // 2, bu)).astype(np.float64) for bu in bin_counts]
    cols = rng.integers(0, rmax, size=(units, k_founders), dtype=np.int64)
    # Place incumbent values in the middle of [0..rmax-1] to stress incumbent-first trie ordering.
    cols[:, 0] = np.array([2, 2, 2, 2, 2, 2], dtype=np.int64)
    incumbent = cols[:, 0].copy()

    cands = np.tile(np.arange(rmax, dtype=np.int64), units)
    offsets = np.arange(0, (units + 1) * rmax, rmax, dtype=np.int64)
    first, second = unordered_pairs(k_founders)
    fz, bg = proposals._focal_layout(0, first, second)
    emissions = List(arrays)
    bins_arr = np.zeros(units + 1, dtype=np.int64)
    for u in range(units):
        bins_arr[u + 1] = bins_arr[u] + arrays[u].shape[2]
    total_b = int(bins_arr[units])
    fe = np.zeros((n, total_b, rmax, len(fz)), dtype=np.float64)
    be = np.zeros((n, total_b, len(bg)), dtype=np.float64)
    unit_arr = np.empty(total_b, dtype=np.int64)
    for u in range(units):
        lo_u, hi_u = int(bins_arr[u]), int(bins_arr[u + 1])
        unit_arr[lo_u:hi_u] = u
        arr_u = arrays[u]
        for zi, z in enumerate(bg):
            be[:, lo_u:hi_u, zi] = arr_u[:, int(pair_index(int(cols[u, int(first[z])]), int(cols[u, int(second[z])]))), :]
        for r in range(rmax):
            for fi, z in enumerate(fz):
                a, b_f = int(first[z]), int(second[z])
                ra = r if a == 0 else int(cols[u, a])
                rb = r if b_f == 0 else int(cols[u, b_f])
                fe[:, lo_u:hi_u, r, fi] = arr_u[:, int(pair_index(ra, rb)), :]

    start = rng.normal(scale=0.5, size=(n, len(first)))
    end = rng.normal(scale=0.5, size=(n, len(first)))
    penalty = 1.3
    ctx = seeded_search.context(be, start, end, fz, bg, penalty)

    # Deliberately crafted unsorted seed bank covering:
    # - exact incumbent (last_diff == -1)
    # - shared prefixes where shorter trailing-unchanged seed sits between longer seeds
    # - exact duplicate seeds
    # - leading-unchanged + trailing-unchanged restrictions
    # - random dense seeds
    crafted = np.array(
        [
            [2, 2, 2, 2, 2, 2],  # identical to incumbent
            [0, 1, 2, 3, 2, 2],  # trailing unchanged at u=4,5
            [0, 1, 2, 2, 2, 2],  # shares prefix [0,1] with shorter last_diff=1
            [0, 1, 2, 4, 1, 2],  # shares prefix [0,1,2] past shorter neighbor
            [0, 1, 2, 3, 2, 2],  # exact duplicate
            [2, 2, 3, 4, 2, 2],  # leading and trailing unchanged
            [2, 2, 3, 4, 0, 1],  # extends [2,2,3,4]
            [4, 3, 1, 0, 4, 3],  # all units changed
            [2, 0, 2, 0, 2, 2],  # alternating changes
            [2, 0, 2, 1, 2, 3],  # shares [2,0,2]
        ],
        dtype=np.int64,
    )
    extra = rng.integers(0, rmax, size=(12, units), dtype=np.int64)
    seeds = np.vstack([crafted, extra])

    scores, valid = seeded_search.interval_scores(fe, unit_arr, bins_arr, seeds, incumbent, ctx, penalty)

    for i in range(len(seeds)):
        for a in range(units):
            for c in range(a + 1, units + 1):
                expected_valid = bool(seeds[i, a] != incumbent[a] and seeds[i, c - 1] != incumbent[c - 1])
                assert bool(valid[i, a, c]) == expected_valid
                if expected_valid:
                    trial = incumbent.copy()
                    trial[a:c] = seeds[i, a:c]
                    expected_score = B.h_reference(arrays, cols, 0, trial, penalty, start, end)
                    # Equivalent max-plus factorisation in different addition order (AGENTS.md §2.6).
                    assert_allclose(scores[i, a, c], expected_score, rtol=1e-9, atol=1e-10)
                else:
                    assert scores[i, a, c] == 0.0


# ---------------------------------------------------------------------------
# B-191: proposals.window_dp K-scaled _store_limit, LRU p_bg cache, c_s reuse
# ---------------------------------------------------------------------------


def test_b191_store_limit_scales_with_k_for_k30_frontier_retention():
    """_store_limit preserves 128 MiB at K<=8 and scales with K so K=30 keeps >= HYBRID_FRONTIER slots."""
    # Small K <= 8 matches baseline STORE_BYTES = 128 MiB.
    for k in (2, 4, 6, 8):
        states = k * (k + 1) // 2
        assert proposals._store_limit(600, k) == max(1, proposals.STORE_BYTES // (8 * 600 * states))

    # At K=30 (states=465), realistic sample counts N=600, 1000, 2000 must all keep >= HYBRID_FRONTIER=64.
    for samples in (200, 600, 1000, 2000):
        lim = proposals._store_limit(samples, 30)
        assert lim >= HYBRID_FRONTIER, f"Expected store_limit >= {HYBRID_FRONTIER} at K=30, N={samples}; got {lim}"
    # Monotone with K-band scaling: K=30 gets 4x the byte budget of K=6.
    assert proposals._store_limit(600, 30) > max(1, proposals.STORE_BYTES // (8 * 600 * 465))

    # WindowSolver.template_bytes accounts for the K-scaled LRU p_bg cache + child buffers at K=30.
    arrays_k30 = [np.zeros((1, 465, 2), dtype=np.float64) for _ in range(4)]
    solver = proposals.WindowSolver(arrays_k30, None, 1.5, 1)
    samples_k30, founders_k30, states_k30 = 600, 30, 465
    lim_k30 = proposals._store_limit(samples_k30, founders_k30)
    expected_bg = min(HYBRID_FRONTIER, lim_k30) * 8 * samples_k30 * states_k30
    expected_children = max(1, min(HYBRID_FRONTIER * 30, (lim_k30 * states_k30) // (30 + 2 + 1)))
    expected_child_store = 8 * samples_k30 * (30 + 2 + 1) * expected_children
    legacy_frontier = 20 * samples_k30 * (states_k30 + founders_k30 + 2 + 2) * HYBRID_FRONTIER
    legacy_tables = 8 * samples_k30 * states_k30 * (4 * 8 + 2 * 4 + 1)
    got_bytes = solver.template_bytes("fine", 0, 4, samples_k30, founders_k30)
    assert got_bytes >= legacy_tables + legacy_frontier + expected_bg + expected_child_store


@pytest.mark.parametrize("readonly", [False, True])
def test_b191_window_dp_invariance_across_store_limits_lru_and_variable_bins(readonly):
    """solve_focal / window_dp produces identical statuses, paths, frontiers, fixing counts, and work
    debits across store_limit values from 1 (heavy LRU eviction, store=False) through 2 and 4
    (partial LRU) to 1024 (full cache_bg, store=True), on variable bin counts [1, 3, 1, 2, 4]
    exercising c_s_buf reshape reuse and multi-parent frontiers."""
    rng = np.random.default_rng(44391 + int(readonly))
    n, k_founders, rmax = 6, 4, 4
    bin_counts = [1, 3, 1, 2, 4]
    units = len(bin_counts)
    first, second = unordered_pairs(k_founders)
    states = len(first)

    emissions = List()
    for bu in bin_counts:
        arr = rng.normal(scale=0.35, size=(n, rmax * (rmax + 1) // 2, bu)).astype(np.float64)
        # Mildly prefer row 3 on early units while leaving competing paths alive to grow a multi-parent frontier.
        arr[:3, pair_index(3, 3), :] += 0.6
        if readonly:
            arr.flags.writeable = False
        emissions.append(arr)

    cols = rng.integers(0, rmax - 1, size=(units, k_founders), dtype=np.int64)
    sizes = np.full(units, rmax, dtype=np.int64)
    focals = np.arange(k_founders, dtype=np.int64)
    penalty = 1.4
    start = rng.normal(scale=0.2, size=(n, states))
    end = rng.normal(scale=0.2, size=(n, states))

    results = {}
    works = {}
    for lim in (1, 2, 4, 64, 1024):
        work = np.zeros(24, dtype=np.int64)
        work[0] = 10**12
        res = proposals.solve_template(
            emissions, cols, sizes, focals, penalty, start, end, lim, False, work
        )
        results[lim] = res
        works[lim] = work

    ref_status, ref_rows, ref_box, ref_dp, ref_frontier, ref_fixing, ref_tied = results[1024]
    assert int(np.max(ref_frontier)) > 2, (
        f"Expected multi-parent frontier > 2 to stress LRU bg cache, got {ref_frontier}"
    )
    assert np.any(ref_dp), "Expected at least one focal to execute window_dp"
    for lim in (1, 2, 4, 64):
        st, rows, bx, dp, fr, fx, td = results[lim]
        assert_array_equal(st, ref_status)
        assert_array_equal(rows, ref_rows)
        assert_array_equal(bx, ref_box)
        assert_array_equal(dp, ref_dp)
        assert_array_equal(fr, ref_frontier)
        assert_array_equal(fx, ref_fixing)
        assert_array_equal(td, ref_tied)
        assert_array_equal(works[lim], works[1024])

    _assert_zero_undeclared(proposals)


def test_b060_b191_solve_focal_and_stage2_overflow_to_search_emissions_parity():
    """Force frontier overflow into seeded_search.search_emissions inside BOTH solve_template and
    solve_template_stage2 (writable & read-only), verifying exact parity, exact work debits, and
    zero undeclared overloads."""
    rng = np.random.default_rng(44392)
    n, k_founders, rmax, units = 18, 4, 6, 5
    bin_counts = [1, 2, 1, 2, 1]
    states = k_founders * (k_founders + 1) // 2
    cols = rng.integers(0, rmax, size=(units, k_founders), dtype=np.int64)
    sizes = np.full(units, rmax, dtype=np.int64)
    focals = np.arange(k_founders, dtype=np.int64)
    start = rng.normal(scale=0.3, size=(n, states))
    end = rng.normal(scale=0.3, size=(n, states))
    # Moderate-high switch penalty + heterogeneous per-sample preferences keep >64 partial paths
    # pairwise non-dominated, triggering HYBRID_FRONTIER overflow -> seeded_search.search_emissions.
    penalty = 4.5
    saw_overflow = False

    for readonly in (False, True):
        emissions = List()
        for bu in bin_counts:
            arr = rng.normal(scale=2.5, size=(n, rmax * (rmax + 1) // 2, bu)).astype(np.float64)
            if readonly:
                arr.flags.writeable = False
            emissions.append(arr)

        for reverse in (False, True):
            w_full = np.zeros(24, dtype=np.int64)
            w_full[0] = 10**13
            res1 = proposals.solve_template(
                emissions, cols, sizes, focals, penalty, start, end, 4, reverse, w_full
            )
            w_s1 = np.zeros(24, dtype=np.int64)
            w_s1[0] = 10**13
            code, val, paths, f1 = proposals.solve_template_stage1(
                emissions, cols, sizes, focals, penalty, start, end, 4, w_s1
            )
            if np.any(code == proposals.S1_LIMIT):
                saw_overflow = True
            w_s2 = w_s1.copy()
            res2 = proposals.solve_template_stage2(
                emissions, cols, sizes, focals, penalty, start, end, 4, reverse, w_s2, code, val, paths, f1
            )
            assert_array_equal(res1[0], res2[0])
            assert_array_equal(res1[1], res2[1])
            assert_array_equal(res1[2], res2[2])
            assert_array_equal(res1[3], res2[3])
            assert_array_equal(res1[4], res2[4])
            assert_array_equal(res1[5], res2[5])
            assert_array_equal(res1[6], res2[6])
            assert_array_equal(w_full, w_s2)

    assert saw_overflow, "Fixture must trigger HYBRID_FRONTIER overflow into seeded_search.search_emissions"
    _assert_zero_undeclared(proposals)
    _assert_zero_undeclared(seeded_search)
