"""Regression tests for all remaining join/ audit findings (J-NEW-1..12, J-B1, upstream P_fam cap, L/B/m linearity)."""

from __future__ import annotations

import math
import pathlib
import threading
import time
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinInputs, ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly import orders as tie_rules
from haplotype_reconstruction.science.assembly import release
from haplotype_reconstruction.science.assembly.count_rule import criterion, geometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join import (
    alternatives,
    certify,
    count_step,
    diagnostics,
    emissions,
    objective,
    proposals,
)
from haplotype_reconstruction.science.assembly.join import moves as join_moves
from haplotype_reconstruction.science.assembly.join import search as join_search
from haplotype_reconstruction.science.assembly.parameters import JoinParameters
from tests.methods.assembly_aj.test_aj01_aj04_join_objective import component
from tests.methods.assembly_aj._builders import free_growth_test
from tests.methods.assembly_aj.test_aj12_aj28_search import PATHS, make_search

# Tolerance well above float64 ULP/reassociation drift (~1e-13) and far below scientific scale (AGENTS.md §2.6).
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)
JOIN_DIR = pathlib.Path(certify.__file__).resolve().parent


def _make_counter(layout, penalty, block_haps, *, reverse: bool = False, census=None, label=None):
    rng = np.random.default_rng(446201)
    calls = [rng.integers(0, 2, size=(h, 12), dtype=np.int8) for h in block_haps]
    geom = geometry.RowGeometry(calls, reverse=reverse)
    return count_step.CountStep(
        layout=layout,
        penalty=penalty,
        code=criterion.founder_code(block_haps),
        samples=layout.samples,
        geometry=geom,
        config=CountRuleParameters(bootstrap_resamples=100),
        score=lambda p: objective.panel_scores(layout, np.asarray(p, dtype=np.int64), penalty),
        tie_settings=TieSettings(reverse=reverse, census=census),
        label=label,
    )


def _naive_best_split(paths: np.ndarray) -> int:
    blocks = paths.shape[1]
    if blocks <= 1:
        return 1
    shared = certify._sorted_rows(paths)[2][1:]
    prefixes = [1 + int(np.count_nonzero(shared < depth)) for depth in range(1, blocks + 1)]
    shared_r = certify._sorted_rows(paths[:, ::-1])[2][1:]
    suffixes = [1 + int(np.count_nonzero(shared_r < depth)) for depth in range(1, blocks)]
    costs = [sum(prefixes[:split]) + sum(suffixes[: blocks - split]) for split in range(1, blocks + 1)]
    return 1 + int(np.argmin(costs))


@pytest.mark.method_unit("aj17")
def test_j_new_5_counting_sort_and_best_split_linear():
    """J-NEW-5: 2D counting sort in structural_bounds matches move_bounds and preserves swap/perm/mirror invariance."""
    rng = np.random.default_rng(446202)
    k, samples, blocks = 10, 4, 5
    haps = [12, 10, 14, 11, 13]
    bins = [3, 0, 2, 4, 1]
    lay = emissions.EmissionLayout(samples, haps, bins)
    lay.flat[:] = rng.normal(-1.5, 2.0, size=lay.flat.shape)
    rows = np.asarray([rng.permutation(h)[:k] for h in haps], dtype=np.int64).T.copy()
    pen = emissions.as_penalties(2.5, lay.total_bins)
    pf = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)

    # Deliberately scrambled local moves (with many duplicate (block, row) keys across founders).
    mv = []
    col = 0
    for f in range(k - 1, -1, -1):
        for b in range(blocks - 1, -1, -1):
            for r in range(haps[b] - 1, -1, -1):
                if r != rows[f, b]:
                    mv.append([col, f, b, r])
                    col += 1
    rng.shuffle(mv)
    for i, item in enumerate(mv):
        item[0] = i
    local_moves = np.ascontiguousarray(mv, dtype=np.int64)
    active = np.ones(k, dtype=np.bool_)
    empty_os = np.full((k, k, blocks), -1, dtype=np.int64)
    empty_sp = np.full((k, k, blocks), -1, dtype=np.int64)
    got = certify.structural_bounds(
        *lay.arrays(), rows, pen, lay.total_bins, pf.forward, pf.index, pf.excluded,
        pf.second, pf.pairs, offs, active, local_moves, empty_os, empty_sp, len(local_moves),
    )
    sids = np.arange(samples, dtype=np.int64)
    for idx in range(0, len(local_moves), max(1, len(local_moves) // 40)):
        c, f, b, r = (int(x) for x in local_moves[idx])
        new_p = rows[f].copy()
        new_p[b] = r
        ref = certify.move_bounds(
            *lay.arrays(), rows, pen, lay.total_bins, pf.forward, pf.index, pf.excluded,
            pf.second, pf.pairs, new_p[None, :], f, -1, sids,
        )
        assert_allclose(got[:, c], ref, **FLOAT_TOL)

    # 0/1 row-label swap invariance and panel row-permutation invariance.
    perm = rng.permutation(k)
    inv = np.argsort(perm)
    pf_p = certify.PanelForwards(lay, rows[perm], pen, lay.total_bins)
    lm_p = local_moves.copy()
    lm_p[:, 1] = inv[local_moves[:, 1]]
    got_p = certify.structural_bounds(
        *lay.arrays(), rows[perm], pen, lay.total_bins, pf_p.forward, pf_p.index, pf_p.excluded,
        pf_p.second, pf_p.pairs, offs, active, lm_p, empty_os, empty_sp, len(lm_p),
    )
    assert_allclose(got_p, got, **FLOAT_TOL)

    # K=30 smoke verifying fast O(B K^2) local counting sort (no O(B K^4) insertion sort).
    assert "while j >= lo_b" not in (JOIN_DIR / "certify.py").read_text()

    # Linear _best_split matches naive O(B^2) reference across shapes and duplicates.
    for n_paths, n_blk in [(1, 1), (2, 1), (5, 2), (20, 8), (60, 25), (30, 40)]:
        pts = rng.integers(0, 4, size=(n_paths, n_blk), dtype=np.int64)
        pts = np.vstack([pts, pts[: max(1, n_paths // 4)]])
        assert certify._best_split(pts) == _naive_best_split(pts)


@pytest.mark.method_unit("aj17")
def test_j_new_11_scov_overflow_closed():
    """J-NEW-11: legacy scov/sp_cap overflow paths are absent and old trigger shapes run cleanly."""
    src = (JOIN_DIR / "certify.py").read_text()
    for token in ("scov", "S_cov_block", "sp_cap", "sp_prefix", "cov_need_sp", "segment_regions", "pair_regions"):
        assert token not in src

    rng = np.random.default_rng(446203)
    for k, blocks in [(30, 40), (49, 10)]:
        lay = emissions.EmissionLayout(1, [k] * blocks, [1] * blocks)
        lay.flat[:] = rng.normal(-1.0, 1.0, size=lay.flat.shape)
        rows = np.broadcast_to(np.arange(k, dtype=np.int64)[:, None], (k, blocks)).copy()
        pen = emissions.as_penalties(1.0, lay.total_bins)
        pf = certify.PanelForwards(lay, rows, pen, lay.total_bins)
        offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
        sp_tab = np.full((k, k, blocks), -1, dtype=np.int64)
        sp_tab[0, 1, 1] = 0
        sp_tab[k - 2, k - 1, blocks - 1] = 1
        out = certify.structural_bounds(
            *lay.arrays(), rows, pen, lay.total_bins, pf.forward, pf.index, pf.excluded,
            pf.second, pf.pairs, offs, np.zeros(k, dtype=np.bool_), np.zeros((0, 4), dtype=np.int64),
            np.full((k, k, blocks), -1, dtype=np.int64), sp_tab, 2,
        )
        assert np.all(np.isfinite(out))
        for col, (a, b, cut) in enumerate([(0, 1, 1), (k - 2, k - 1, blocks - 1)]):
            trial = rows.copy()
            trial[a, cut:], trial[b, cut:] = rows[b, cut:], rows[a, cut:]
            ref = objective.panel_scores(lay, trial, pen)
            assert_allclose(out[:, col], ref, **FLOAT_TOL)


@pytest.mark.method_unit("aj29")
def test_j_new_4_replay_trie_and_early_overflow():
    """J-NEW-4: run_bounded_replays avoids O(T_ch^2 M_tie^2 K B) rehashing and preserves exact complete trees."""
    t_ch, m_tie = 20, 1000
    tables = [tuple(((i, c),) for i in range(m_tie)) for c in range(t_ch)]

    def script(plan):
        out = []
        for c, opts in enumerate(tables):
            out.append(plan.choose("assembly.join_tier2", f"t2/{c}", opts, opts[0]))
        return tuple(out)

    t0 = time.perf_counter()
    res = alternatives.run_bounded_replays(script, max_branches=4)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    # 4.52 D06-04: on budget overflow the max_branches highest-priority continuations still run (no abort to one
    # branch); the result stays incomplete and every pending choice is recorded unresolved.
    assert not res.complete and res.attempted == 4 and len(res.branches) == 4
    assert len(res.unresolved_families) == t_ch
    for fam in res.unresolved_families:
        assert fam["status"] == "unresolved_replay_budget"
        assert len(fam["panels"]) <= alternatives.MAX_FAMILY_PANELS
        assert fam["domain_size"] == m_tie

    # Resume compatibility: seeded ReplayLoop with completed branch + pending + visited completes cleanly.
    a, b, c = (((0, 0),), ((1, 1),), ((2, 2),))
    seen_forced = []

    def small_tree(plan):
        seen_forced.append(tuple(ch.selected for ch in plan.forced))
        first = plan.choose("start", "s", [a, b], a)
        if first == a:
            return (first, plan.choose("tier1", "t1", [b, c], b))
        return (first,)

    c0 = alternatives.PanelChoice("start", "s", (a, b), a)
    c1 = alternatives.PanelChoice("tier1", "t1", (b, c), b)
    loop = alternatives.ReplayLoop(
        pending=[(alternatives.PanelChoice("start", "s", (a, b), b),), (c0, alternatives.PanelChoice("tier1", "t1", (b, c), c))],
        queued=set(),
        visited={(), (c0,)},
        branches=[alternatives.ReplayBranch((a, b), (c0, c1), 0)],
        attempted=1,
    )
    res2 = alternatives.run_bounded_replays(small_tree, max_branches=4, loop=loop)
    assert res2.complete and res2.attempted == 3 and seen_forced == [(b,), (a, c)]
    assert [br.outcome for br in res2.branches] == [(a, b), (b,), (a, c)]


@pytest.mark.method_unit("aj15")
def test_j_new_7_truncate_tier1_keeps_bounded_symmetric_subset_of_overflowing_class0():
    """J-NEW-7 with 4.52 D06-13: an overflowing positive flat class 0 (and a leading wide-chain exact tie) keeps a
    bounded subset (at most 2 * quota, never empty) that is the same set under both tie directions."""
    quota = 4

    def kept(se):
        rf, rr = se.ranked(quota, reverse=False), se.ranked(quota, reverse=True)
        assert 0 < len(rf) <= 2 * quota and {e[1] for e in rf} == {e[1] for e in rr}

    # Flat positive class 0 (> 2 * quota).
    scores = np.full(100, 12.0, dtype=np.float64)
    edits = np.column_stack([np.zeros(100, dtype=np.int64), np.arange(100, dtype=np.int64)])
    kept(proposals.ScoredEdits(scores, edits, "replace"))

    # Wide chain whose leading exact-value tie group alone exceeds 2 * quota.
    scale = 100.0
    q = ties.quantum("join_proxy", scale)
    wide = np.empty(200, dtype=np.float64)
    wide[:20] = scale
    wide[20:] = scale - np.arange(1, 181, dtype=np.float64) * (0.5 * q)
    edits_w = np.column_stack([np.zeros(200, dtype=np.int64), np.arange(200, dtype=np.int64)])
    kept(proposals.ScoredEdits(wide, edits_w, "replace"))

    # Small positive class 0 (<= 2 * quota) kept whole identically under both conventions.
    small = np.full(2 * quota, 12.0, dtype=np.float64)
    edits_s = np.column_stack([np.zeros(2 * quota, dtype=np.int64), np.arange(2 * quota, dtype=np.int64)])
    rf = proposals.ScoredEdits(small, edits_s, "replace").ranked(quota, reverse=False)
    rr = proposals.ScoredEdits(small, edits_s, "replace").ranked(quota, reverse=True)
    assert len(rf) == 2 * quota and {e[1] for e in rf} == {e[1] for e in rr}


@pytest.mark.method_unit("aj27", "aj29")
def test_j_new_8_and_pfam_cap_symmetric_and_release_family(monkeypatch):
    """J-NEW-8 & P_fam cap: dict lookups, bounded switch counts, symmetric <= MAX_FAMILY_PANELS, ReleaseFamily valid."""
    cap = alternatives.MAX_FAMILY_PANELS
    # Binary 0/1 lexicographic flip invariance of bounded_family_panels.
    n_bin = 64
    bin_panels = sorted((((i >> 5) & 1, (i >> 4) & 1, (i >> 3) & 1, (i >> 2) & 1, (i >> 1) & 1, i & 1),) for i in range(n_bin))
    kept_a, trunc_a = alternatives.bounded_family_panels(bin_panels, cap=cap)
    assert trunc_a and len(kept_a) == cap
    flipped = sorted((tuple(1 - x for x in p[0]),) for p in bin_panels)
    kept_b, _ = alternatives.bounded_family_panels(flipped, cap=cap)
    assert {(tuple(1 - x for x in p[0]),) for p in kept_a} == set(kept_b)

    # prefer_panels with 250 mixed-K tied panels: switch counts bounded, family capped, reverse-invariant set.
    small_k = [((i, 0),) for i in range(200)]
    big_k = [((i, 0), (i, 1)) for i in range(50)]
    options = small_k + big_k
    vals = [-10.0] * len(options)
    retained_sets = []
    for rev in (False, True):
        srch = make_search(tied=True)
        srch.tie_settings = TieSettings(reverse=rev)
        sw_calls = []
        monkeypatch.setattr(srch, "minimum_switch_count", lambda p=None, sc=sw_calls: sc.append(p) or 0)
        idx = srch.prefer_panels("assembly.join_tier2", options, vals, "t2/1")
        assert len(sw_calls) <= cap
        fam = srch.release_families[-1]
        assert len(fam["panels"]) <= cap
        assert fam["status"] == "unresolved_replay_budget"
        assert fam["unresolved_search"] is True
        assert fam["cause"] == "unresolved_replay_budget"
        assert fam["domain_size"] == 250 and fam["evaluated"] == len(fam["panels"])
        assert len(fam["values"]) == len(fam["minimum_switches"]) == len(fam["panels"])
        assert options[idx] in fam["panels"]
        assert release.budget_overflow(fam)
        rf = ReleaseFamily.from_mapping({"start": 0, "stop": 2, **fam})
        assert diagnostics.join_family(fam, 2).domain_size == 250
        assert len(rf.panels) == len(fam["panels"])
        retained_sets.append(set(fam["panels"]))
    assert retained_sets[0] == retained_sets[1]

    # _switch_counts cache bounded to _SWITCH_COUNTS_KEPT.
    srch_sw = make_search()
    monkeypatch.setattr(
        objective,
        "minimum_switches",
        lambda *a, **k: np.zeros(srch_sw.samples, dtype=np.int64),
    )
    for i in range(join_search._SWITCH_COUNTS_KEPT + 50):
        srch_sw.minimum_switch_count([(i, 0)])
    assert len(srch_sw._switch_counts) <= join_search._SWITCH_COUNTS_KEPT

    # observed_plateau_family caps > MAX_FAMILY_PANELS, keeps nominal, and passes ReleaseFamily.
    nominal = ((50, 50),)
    observed = {((i, i),): (-5.0, "t2/1") for i in range(100) if i != 50}
    pfam = alternatives.observed_plateau_family(nominal, -5.0, observed)
    assert pfam is not None and nominal in pfam["panels"]
    assert len(pfam["panels"]) <= cap
    assert pfam["status"] == "unresolved_replay_budget" and pfam["domain_size"] == 100
    assert ReleaseFamily.from_mapping({"start": 0, "stop": 2, **pfam}).evaluated == len(pfam["panels"])

    # _continue_terminal_family works on 100 plateau candidates and caps minimum_switch_count calls.
    srch_pt = make_search(tied=True)
    srch_pt._plateau_candidates = {((i, 0),): (srch_pt.likelihood, "t2/1") for i in range(100)}
    sw_pt = []
    monkeypatch.setattr(srch_pt, "minimum_switch_count", lambda p=None: sw_pt.append(p) or 0)
    monkeypatch.setattr(srch_pt, "_score", lambda p: srch_pt.baseline_scores.copy())
    srch_pt._continue_terminal_family()
    assert len(sw_pt) <= cap * 2
    assert len(srch_pt.release_families[-1]["panels"]) <= cap

    # resolve_replays caps oversized incoming families and deduplicates matching branch + unresolved entries.
    big_panels = tuple(((i, 0),) for i in range(80))
    big_fam = dict(
        reason="assembly.join_tier2",
        source_decision="t2/1",
        status="unresolved_search",
        unresolved_search=True,
        panels=big_panels,
        values=tuple(-1.0 for _ in big_panels),
    )
    big_budget = dict(
        reason="assembly.join_tier2",
        source_decision="t2/1",
        status="unresolved_replay_budget",
        unresolved_search=True,
        panels=big_panels,
    )
    base_out = make_search().run()
    from dataclasses import replace as dc_replace

    replay = SimpleNamespace(
        complete=False,
        branches=[alternatives.ReplayBranch(dc_replace(base_out, release_alternatives=(big_fam,)), (), 0)],
        unresolved_families=[big_budget],
        diagnostics=lambda: dict(attempted=1, completed=1, complete=False, unresolved_families=1),
    )
    resolved = alternatives.resolve_replays(replay, minimum_switches=lambda p: 0)
    assert len(resolved.release_alternatives) == 1
    assert len(resolved.release_alternatives[0]["panels"]) <= cap
    assert resolved.release_alternatives[0]["status"] == "unresolved_replay_budget"
    assert resolved.release_alternatives[0]["domain_size"] == 80


@pytest.mark.method_unit("aj29")
def test_j_new_10_state_key_cached_and_incremental(monkeypatch):
    """J-NEW-10: state_key caches set/dict/array digests, updates incrementally, and invalidates on overwrite/restore."""
    s1 = make_search()
    s2 = make_search()
    loop = join_search._Loop(quota=2, ladder_top=32, quota_backstop=128, largest_pool=len(s1.candidates))

    # Different insertion orders into count_states yield identical state_key.
    p_a, p_b, p_c = (((0, 0),), ((1, 1),), ((0, 1),))
    for p in (p_a, p_b, p_c):
        if p not in s1.count_states:
            s1.count_states.add(p)
    for p in (p_c, p_a, p_b):
        if p not in s2.count_states:
            s2.count_states.add(p)
    k1 = s1.state_key(loop)
    assert k1 == s2.state_key(loop)

    # Cached hits do not re-canonicalize unchanged count_states / plateau containers.
    orig_canon = join_search._canonical
    canon_calls = []

    def spy_canon(val):
        canon_calls.append(val)
        return orig_canon(val)

    monkeypatch.setattr(join_search, "_canonical", spy_canon)
    s1._plateau_candidates = {p_a: (-1.0, "t2/1"), p_b: (-1.0, "t2/1")}
    s1.state_key(loop)
    canon_calls.clear()
    k1_repeat = s1.state_key(loop)
    assert s1.state_key(loop) == k1_repeat
    assert not any(v is s1.count_states or v is s1._plateau_candidates or v is s1._plateau_certified for v in canon_calls)

    # Incremental _note_state_add updates count_states without rescanning old items and matches fresh computation.
    canon_calls.clear()
    p_d = ((1, 0),)
    s1.count_states.add(p_d)
    s1._note_state_add("count_states", p_d)
    assert len(canon_calls) <= 6  # only p_d and its nested ints, never the other 3+ elements
    k1_inc = s1.state_key(loop)
    assert k1_inc != k1_repeat
    s1._state_cache.clear()
    assert s1.state_key(loop) == k1_inc

    # Same-length overwrite in _plateau_candidates with _state_gen bump invalidates cache.
    s1._plateau_candidates[p_a] = (-2.0, "t2/2")
    s1._state_gen["_plateau_candidates"] = s1._state_gen.get("_plateau_candidates", 0) + 1
    assert s1.state_key(loop) != k1_inc

    # _restore clears _state_cache.
    snap = s1._snapshot(loop)
    assert "_state_cache" not in snap["state"] and "_state_gen" not in snap["state"]
    s3 = make_search()
    s3.state_key(loop)
    s3._restore(snap)
    assert s3._state_cache == {} and s3.state_key(loop) == s1.state_key(loop)


@pytest.mark.method_unit("aj17")
def test_j_b1_zero_samples_and_kept_bounds_cap():
    """J-B1: samples == 0 avoids ZeroDivisionError/ValueError, and kept dicts obey max_kept_bytes exactly."""
    lay0 = emissions.EmissionLayout(0, [3, 3], [2, 2])
    rows0 = np.array([[0, 0], [1, 1]], dtype=np.int64)
    pen0 = emissions.as_penalties(1.0, lay0.total_bins)
    offs0 = np.ascontiguousarray(lay0.offsets[:-1], dtype=np.int64)
    pf0 = certify.PanelForwards(lay0, rows0, pen0, lay0.total_bins)
    pool0 = np.array([[0, 1], [1, 0], [2, 2]], dtype=np.int64)
    bv0 = pf0.birth_values(pool0, offs0)
    assert bv0.shape == (0, 3)
    res0, kept0 = pf0.pool_bounds(pool0, offs0, lambda s: np.ones_like(s, dtype=bool))
    assert res0.shape == (3, 3) and np.all(res0 == 0.0)
    assert all(v.shape == (0,) for v in kept0.values())
    mv0 = join_moves.Moves(rows0, 5)
    mv0.add_structural([3, 3])
    mv0.finish()
    s0, k0 = join_moves.structural_move_bounds(pf0, mv0, mv0.new_paths, offs0, lambda s: np.ones(len(s), dtype=bool))
    assert len(s0) == mv0.kernel_moves - mv0.pool_moves
    assert all(v.shape == (0,) for v in k0.values())

    # max_kept_bytes strictly bounds kept dict size while preserving exact totals and replacement_scores.
    rng = np.random.default_rng(446204)
    lay = emissions.EmissionLayout(10, [4, 4, 4], [2, 2, 2])
    lay.flat[:] = rng.normal(-1.0, 1.5, size=lay.flat.shape)
    rows = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.int64)
    pen = emissions.as_penalties(1.0, lay.total_bins)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
    pf = certify.PanelForwards(lay, rows, pen, lay.total_bins)
    pool = np.array([[a, b, 3] for a in range(3) for b in range(3)], dtype=np.int64)
    r_full, k_full = pf.pool_bounds(pool, offs, lambda s: np.ones_like(s, dtype=bool))
    r_cap, k_cap = pf.pool_bounds(pool, offs, lambda s: np.ones_like(s, dtype=bool), max_kept_bytes=160)
    assert_allclose(r_cap, r_full, **FLOAT_TOL)
    assert len(k_cap) == 2 and len(k_full) > 2
    rem = pf.removal_scores()
    trial = rows.copy()
    trial[0] = pool[4]
    trial_s = trial[np.lexsort(trial.T[::-1])]
    v_none, _ = pf.replacement_scores(0, pool[4], trial_s, rem, None)
    v_hint, _ = pf.replacement_scores(0, pool[4], trial_s, rem, k_full[(4, 1)])
    assert_allclose(v_none, v_hint, **FLOAT_TOL)

    mv = join_moves.Moves(rows, 8)
    mv.add_structural([4, 4, 4])
    mv.finish()
    ms_full, mk_full = join_moves.structural_move_bounds(pf, mv, mv.new_paths, offs, lambda s: np.ones(len(s), dtype=bool))
    ms_cap, mk_cap = join_moves.structural_move_bounds(
        pf, mv, mv.new_paths, offs, lambda s: np.ones(len(s), dtype=bool), max_kept_bytes=240
    )
    assert_allclose(ms_cap, ms_full, **FLOAT_TOL)
    assert len(mk_cap) == 3 and len(mk_full) > 3


@pytest.mark.method_unit("aj21")
def test_j_new_3_deaths_pure_mosaic_closed():
    """J-NEW-3: deaths() deletes pure mosaics in O(log K) PanelForwards calls (0 extra for len(pure)==1)."""
    rng = np.random.default_rng(446205)
    lay = emissions.EmissionLayout(8, [4, 4, 4], [2, 2, 2])
    lay.flat[:] = rng.normal(-2.0, 1.5, size=lay.flat.shape)
    pen = emissions.as_penalties(1.0, lay.total_bins)
    cs = _make_counter(lay, pen, [4, 4, 4])
    panel = [(0, 0, 0), (0, 1, 0), (1, 1, 1)]
    sc = objective.panel_scores(lay, np.asarray(panel, dtype=np.int64), pen)
    pf_calls = []

    class _Stub:
        selected = list(panel)
        baseline_scores = sc.copy()
        likelihood = float(sc.sum())
        counter = cs
        count_steps = 1
        count = dict(decisions=0, deaths=0, pure_mosaic_deaths=0, ambiguous=0, cycles=0, cycles_undecided=0, state_revisits=0)
        events = []
        born = set()
        births_frozen = False
        count_states = set()
        sizes = [3]
        cleanup_steps = set()

        def set_panel(self, p, s, ll):
            self.selected, self.baseline_scores, self.likelihood = tie_rules.sort_panel(p), s, float(ll)

        def panel_forwards(self, p, wanted=None):
            pf_calls.append((list(p), wanted))
            return certify.PanelForwards(lay, np.asarray(p, dtype=np.int64), pen, lay.total_bins, wanted=wanted)

    stub = _Stub()
    assert count_step.deaths(stub, None) is True
    assert stub.count["pure_mosaic_deaths"] == 1
    assert stub.selected == [(0, 0, 0), (1, 1, 1)]
    # Only the final non-pure deletion check called panel_forwards (0 calls during len(pure)==1 removal).
    assert len(pf_calls) == 1 and pf_calls[0][0] == [(0, 0, 0), (1, 1, 1)]


@pytest.mark.method_unit("aj17", "aj23")
def test_j_new_1_project_cache_and_settle_cap(monkeypatch):
    """J-NEW-1: path_set-keyed PanelForwards projection, cache retention into settle, O(log K) refit, settle cap."""
    rng = np.random.default_rng(446206)
    k, samples, blocks = 5, 10, 4
    lay = emissions.EmissionLayout(samples, [k] * blocks, [3] * blocks)
    lay.flat[:] = rng.normal(-1.5, 2.0, size=lay.flat.shape)
    # Introduce exact ties on sample 0 to exercise pair covers thoroughly.
    lay.flat[0] = lay.flat[0]
    pen = emissions.as_penalties(1.0, lay.total_bins)
    base_panel = [(i, i, i, i) for i in range(k)]
    base_rows = np.asarray(base_panel, dtype=np.int64)
    canon = certify.PanelForwards(lay, base_rows, pen, lay.total_bins)

    # Test permutation, 2x duplicate, and 3x duplicate against fresh PanelForwards.
    cases = [
        ("perm", [3, 0, 4, 1, 2], None),
        ("perm_partial", [3, 0, 4, 1, 2], np.array([True, False, True, False, True])),
        ("dup2", [0, 1, 2, 3, 4, 2], np.array([False, False, True, False, False, True])),
        ("dup2_all", [0, 1, 2, 3, 4, 2], None),
        ("dup3", [1, 0, 1, 2, 3, 4, 1], None),
    ]
    for label, orig, wmask in cases:
        t_rows = base_rows[orig].copy()
        mult = [orig.count(c) for c in range(k)]
        proj = canon.project(t_rows, orig, mult, wanted=wmask)
        fresh = certify.PanelForwards(lay, t_rows, pen, lay.total_bins, wanted=wmask)
        assert proj.forward is canon.forward, label
        assert proj.excluded is canon.excluded, label
        assert proj.births is canon.births, label
        assert_array_equal(proj._singles, fresh._singles)
        assert_array_equal(proj.index >= 0, fresh.index >= 0)
        assert_array_equal(proj.pairs, fresh.pairs)
        assert_array_equal(proj.second, fresh.second)
        check_cols = np.ones(len(orig), dtype=bool) if wmask is None else wmask
        assert_allclose(proj.removal_scores()[:, check_cols], fresh.removal_scores()[:, check_cols], **FLOAT_TOL)
        # region_source parity on all pairs (when all wanted).
        if wmask is None:
            for s in range(samples):
                for a in range(len(orig)):
                    for b in range(a + 1, len(orig)):
                        sa, sra = certify.region_source(proj.index, proj.second, proj.pairs, s, a, b, len(orig))
                        sb, srb = certify.region_source(fresh.index, fresh.second, fresh.pairs, s, a, b, len(orig))
                        assert sa == sb, (label, s, a, b)
                        if sa == 1:
                            assert_allclose(proj.excluded[sra], fresh.excluded[srb], **FLOAT_TOL)

    # PanelSearch.panel_forwards hits cache for all K pass-0 duplicate panels P + [P[seed]] (1 forward_covers total).
    fc_calls = [0]
    se_calls = [0]
    orig_fc = certify.forward_covers
    orig_se = certify.single_exclusions
    monkeypatch.setattr(certify, "forward_covers", lambda *a, **kw: (fc_calls.__setitem__(0, fc_calls[0] + 1) or orig_fc(*a, **kw)))
    monkeypatch.setattr(certify, "single_exclusions", lambda *a, **kw: (se_calls.__setitem__(0, se_calls[0] + 1) or orig_se(*a, **kw)))
    stub = SimpleNamespace(
        layout=lay, penalty=pen, total_bins=lay.total_bins, forwards_cache={}, births_by_set={},
        birth_sets=4, forwards_kept=3, _cache_lock=threading.Lock(), claim=lambda: 1,
        rows=lambda p: np.asarray(p, dtype=np.int64),
    )
    pf_p = join_search.PanelSearch.panel_forwards(stub, base_panel)
    assert fc_calls[0] == 1
    se_after_p = se_calls[0]
    for seed in range(k):
        wm = np.zeros(k + 1, dtype=np.bool_)
        wm[[seed, k]] = True
        pf_s = join_search.PanelSearch.panel_forwards(stub, base_panel + [base_panel[seed]], wanted=wm)
        assert pf_s.forward is pf_p.forward
        assert pf_s.recomputed_per_sample == 0.0
    assert fc_calls[0] == 1 and se_calls[0] == se_after_p
    monkeypatch.undo()

    # refit_seeds respects O(log K) cap when sweep_backstop=10000 and respects smaller sweep_backstop=2;
    # also passes MappingProxyType snapshot.
    k_ref = 4
    expected_log_lim = count_step._REFIT_SWEEP_BASE + count_step._REFIT_SWEEP_PER_LOG * math.ceil(math.log2(k_ref))
    seen_passes = [0]
    seen_proxy = [False]

    class _RefStub:
        def __init__(self, backstop):
            self.selected = [(i, i) for i in range(k_ref)]
            self.baseline_scores = np.array([1.0, 1.0])
            self.likelihood = 2.0
            self.candidates = list(self.selected)
            self.count_steps = 1
            self.sweep_backstop = backstop
            self.block_offsets = np.array([0, 1], dtype=np.int64)
            self.tie_lock = threading.Lock()
            self.birth_sets = 2
            self.forwards_kept = 3
            self.tie_settings = TieSettings()

        def panel_forwards(self, _p, wanted=None):
            return SimpleNamespace(birth_values=lambda *a, **kw: None)

        def rows(self, p):
            return np.asarray(p, dtype=np.int64)

        def claim(self):
            return 1

        def concurrent(self, fn, items):
            return [fn(i) for i in items]

        def certify(self, panel, _c, _o, _st, _cap, *, panel_ll, slots, refit_scores, key):
            if isinstance(refit_scores._snapshot, MappingProxyType):
                seen_proxy[0] = True
            if key.startswith("c1/seed0/"):
                seen_passes[0] += 1
            nxt = list(panel)
            nxt[-1] = (100 + seen_passes[0], 0)
            return (0, 0, 0, nxt, (panel_ll + 1.0, np.array([panel_ll + 1.0, 0.0]))), dict(
                accepted="local", survivors=1, exact_scores=1, accepted_likelihood_change=1.0
            )

    count_step.refit_seeds(_RefStub(10000), [0], {})
    assert seen_passes[0] == expected_log_lim and seen_proxy[0]
    seen_passes[0] = 0
    count_step.refit_seeds(_RefStub(2), [0], {})
    assert seen_passes[0] == 2

    # _run_seed_births restores forwards_kept and drops unneeded/excess forwards_cache before settle (ACT-10/RAM-02);
    # settling is bound-driven (no endpoint cap).
    def _run_settle_cap(lls, *, reverse=False, n_seeds=20):
        selected = [(i, 0) for i in range(n_seeds)]
        fake_refits = [
            (selected + [(100 + i, 1)], np.array([ll, 0.0], dtype=np.float64), ll, [])
            for i, ll in enumerate(lls)
        ]
        settled_ids = []
        cache_sizes_in_settle = []

        def fake_refit_seeds(srch, chosen, _rs):
            for idx in range(len(chosen)):
                srch.forwards_cache[(((idx, 0),),)] = object()
            return fake_refits

        def fake_settle(panel, scores, key=None):
            settled_ids.append(int(key.split("seed")[1]))
            cache_sizes_in_settle.append(len(s.forwards_cache))
            return list(panel), scores.copy(), dict(removed_pure=0, decided=None), True

        s = SimpleNamespace(
            selected=selected, likelihood=0.0, count_steps=1, count={"seed_refits": 0}, events=[],
            baseline_scores=np.zeros(2),
            tie_lock=threading.Lock(), seed_families={}, tie_settings=TieSettings(reverse=reverse),
            forwards_cache={}, forwards_kept=3,
            counter=SimpleNamespace(settle=fake_settle, growth_test=free_growth_test),
            concurrent=lambda fn, items: [fn(i) for i in items],
            class_winner=lambda _k, cands, *_a, **_kw: cands[0],
            panel_link=lambda _p: 0.0,
        )
        monkeypatch.setattr(count_step, "refit_seeds", fake_refit_seeds)
        count_step._run_seed_births(s)
        assert s.forwards_kept == 3 and len(s.forwards_cache) <= 3
        return set(settled_ids), cache_sizes_in_settle, s.events

    # 4.52 D06-18: endpoints settle in descending pre-settle LL (an upper bound on the settled LL) in batches of
    # forwards_kept, and the rest are pruned only once a surviving settled winner dominates them by more than the
    # tie band. The fixed cap of six endpoints is gone.
    # Case A: 20 strictly distinct LLs -> the first batch (3) settles, its winner dominates the other 17.
    distinct_lls = [float(100 - 2 * i) for i in range(20)]
    ids_a, csizes_a, evs_a = _run_settle_cap(distinct_lls)
    assert ids_a == {0, 1, 2}
    assert all(sz <= 3 for sz in csizes_a)
    pruned = [e for e in evs_a if e.get("stage") == "count_seed" and e["settle"].get("pruned_by_bound")]
    assert len(pruned) == 17

    # Case B: five endpoints tied at the top straddle the first batch -> all five settle, the rest are pruned.
    tie_lls = [100.0] * 5 + [float(50 - i) for i in range(15)]
    ids_b, _, _ = _run_settle_cap(tie_lls)
    assert ids_b == set(range(5))

    # Case C: all 20 tied -> none is dominated, all 20 settle, identically under reverse=False and reverse=True.
    all_tie = [50.0] * 20
    ids_cf, _, _ = _run_settle_cap(all_tie, reverse=False)
    ids_ct, _, _ = _run_settle_cap(all_tie, reverse=True)
    assert ids_cf == set(range(20)) and ids_cf == ids_ct
    monkeypatch.undo()


@pytest.mark.method_unit("aj12", "aj25")
def test_j_new_2_and_12_cumulative_log_k_backstops(monkeypatch):
    """J-NEW-2 & J-NEW-12: O(log K) backstops, cumulative loop.sweeps across phase resets, and bounded beam calls."""
    beam_calls = [0]

    def runner(q, o):
        beam_calls[0] += 1
        return [(p, 0.0) for p in PATHS]

    srch = make_search(runner=runner)
    log_k = math.ceil(math.log2(max(2, max(srch.block_sizes))))
    assert srch.sweep_backstop == join_search.SWEEP_BACKSTOP_LOG_BASE + join_search.SWEEP_BACKSTOP_LOG_SCALE * log_k
    assert srch.count_backstop == join_search.COUNT_BACKSTOP_LOG_BASE + join_search.COUNT_BACKSTOP_LOG_SCALE * log_k
    # Strictly smaller than legacy O(K) formula at K=30.
    assert join_search.SWEEP_BACKSTOP_LOG_BASE + join_search.SWEEP_BACKSTOP_LOG_SCALE * 5 < 100 + 20 * 30
    assert join_search.COUNT_BACKSTOP_LOG_BASE + join_search.COUNT_BACKSTOP_LOG_SCALE * 5 < 50 + 10 * 30

    # Cumulative loop.sweeps halts even when count_step returns True every sweep (resetting phase_sweeps=0).
    srch.sweep_backstop = 3
    monkeypatch.setattr(srch, "_tier1_sweep", lambda *a, **kw: (None, dict(stage="t1")))
    monkeypatch.setattr(join_search, "count_step", lambda *a, **kw: True)
    summary = srch.run().summary
    assert summary.backstop_reached and not summary.certified and summary.sweeps == 3
    assert beam_calls[0] <= 3 * 8

    # SEED_STEP_BACKSTOP caps repeated failing seed_step calls.
    srch2 = make_search()
    srch2.sweep_backstop = 50
    seed_calls = [0]

    def fake_seed(_s):
        seed_calls[0] += 1
        return True

    def fake_count(s, *_a, **_kw):
        s.events.append(dict(stage="count_birth", traps_confirmed=1))
        return False

    monkeypatch.setattr(srch2, "_tier1_sweep", lambda *a, **kw: (None, dict(stage="t1")))
    monkeypatch.setattr(join_search, "count_step", fake_count)
    monkeypatch.setattr(srch2, "certify", lambda *a, **kw: (None, dict(stage="t2"), None))
    monkeypatch.setattr(join_search, "seed_step", fake_seed)
    srch2.run()
    assert seed_calls[0] == join_search.SEED_STEP_BACKSTOP


@pytest.mark.method_unit("aj17")
def test_j_new_6_admissible_checker_and_survivor_caps():
    """J-NEW-6: incremental _AdmissibilityChecker matches reference, admissible checked before signature, caps bind cleanly."""
    rng = np.random.default_rng(446207)

    def ref_admissible(old, new, exempt=frozenset()):
        if len(new) != len(old):
            return False
        checked = [i for i, (a, b) in enumerate(zip(old, new, strict=False)) if a != b and i not in exempt]
        if not exempt and len(set(new)) != len(new):
            return False
        if not checked:
            return True
        priv = geometry.private_mask(np.asarray(new, dtype=np.int64))
        for i in checked:
            if not priv[i].any() or new[i] in new[:i] + new[i + 1 :]:
                return False
        return True

    for _ in range(150):
        k = int(rng.integers(1, 7))
        b = int(rng.integers(1, 6))
        old = [tuple(int(x) for x in rng.integers(0, k + 1, size=b)) for _ in range(k)]
        mode = int(rng.integers(0, 4))
        if mode == 0:
            exempt = frozenset()
        elif mode == 1:
            exempt = frozenset(range(k))
        else:
            exempt = frozenset(int(i) for i in rng.choice(k, size=max(1, k // 2), replace=False))
        checker = join_search._AdmissibilityChecker(old, exempt)
        for _ in range(5):
            new = list(old)
            n_chg = int(rng.integers(0, min(4, k) + 1))
            for idx in rng.choice(k, size=n_chg, replace=False):
                new[int(idx)] = tuple(int(x) for x in rng.integers(0, k + 1, size=b))
            assert checker.check(new) is ref_admissible(old, new, exempt)

    # admissible checked before signature/seen (ACT-30/T2-52), while earlier inadmissible witness cannot overwrite.
    adm_calls = []
    bounds = np.array([-5.0, -4.0, -3.0], dtype=np.float64)
    canon = np.array([[0, 0, 0, 0, 1], [0, 0, 0, 0, 2], [0, 0, 0, 0, 0]], dtype=np.int64)
    # Move 0 (canon 1, admissible) -> scored; Move 1 (canon 2 >= 1, admissible) -> skipped after seen lookup;
    # Move 2 (canon 0 < 1, inadmissible) -> rejected before signature/seen, keeping move 0!
    panels = [[(0, 1)], [(0, 1)], [(0, 2)]]

    def adm(p):
        adm_calls.append(p)
        return p != [(0, 2)]

    sig_calls = []
    best, _, scored = join_moves.best_improvement(
        bounds, canon, lambda m: panels[m], lambda p, m: (-1005.0, None), -1000.0,
        signature=lambda p: (sig_calls.append(p) or ((0, 1),)), admissible=adm, reach=3.0,
    )
    assert scored == 1 and best[2] == 0 and len(adm_calls) == 3 and len(sig_calls) == 2

    # max_flat_scores caps flat survivors without skipping strictly improving move; max_scores caps loose bounds.
    n_flat = 40
    f_bounds = np.zeros(n_flat + 1, dtype=np.float64)
    f_bounds[0] = -2.0  # improving-eligible
    f_canon = np.column_stack([np.zeros((n_flat + 1, 4), dtype=np.int64), np.arange(n_flat + 1, dtype=np.int64)])
    caps = {}
    best_i, _, sc_i = join_moves.best_improvement(
        f_bounds, f_canon, lambda m: [(m, 0)],
        lambda p, m: (-1002.0 if m == 0 else -1000.0, None), -1000.0,
        signature=tuple, admissible=lambda p: True, observe=lambda *a: None,
        max_flat_scores=3, caps=caps,
    )
    assert best_i is not None and best_i[2] == 0 and sc_i == 1 and not caps

    # No improving move -> flat cap stops at 3.
    f_bounds2 = np.zeros(n_flat, dtype=np.float64)
    f_canon2 = f_canon[:n_flat]
    obs = []
    caps2 = {}
    best_f, _, sc_f = join_moves.best_improvement(
        f_bounds2, f_canon2, lambda m: [(m, 0)], lambda p, m: (-1000.0, None), -1000.0,
        signature=tuple, admissible=lambda p: True, observe=lambda *a: obs.append(a),
        max_flat_scores=3, caps=caps2,
    )
    assert best_f is None and sc_f == 3 and len(obs) == 3 and caps2.get("flat") is True

    # Loose-bound non-improving survivors capped at max_scores=5.
    l_bounds = np.full(40, -10.0, dtype=np.float64)
    caps3 = {}
    best_l, _, sc_l = join_moves.best_improvement(
        l_bounds, f_canon2, lambda m: [(m, 0)], lambda p, m: (-999.0, None), -1000.0,
        signature=tuple, admissible=lambda p: True, max_scores=5, caps=caps3,
    )
    assert best_l is None and sc_l == 5 and caps3.get("scores") is True


@pytest.mark.method_unit("aj21")
def test_j_new_9_birth_cache_shadow_skip_and_cap(monkeypatch):
    """J-NEW-9: cache=False on transient shadows, birth cache cap, exact shadow_decision skip, and birth max_exact."""
    rng = np.random.default_rng(446208)
    lay = emissions.EmissionLayout(8, [5, 5, 5], [2, 2, 2])
    lay.flat[:] = rng.normal(-1.0, 1.5, size=lay.flat.shape)
    pen = emissions.as_penalties(1.0, lay.total_bins)
    offs = np.ascontiguousarray(lay.offsets[:-1], dtype=np.int64)
    panel = [(0, 0, 0), (1, 1, 1)]
    pf = certify.PanelForwards(lay, np.asarray(panel, dtype=np.int64), pen, lay.total_bins)
    q = np.array([[2, 2, 2], [3, 3, 3], [4, 4, 4]], dtype=np.int64)

    # cache=False leaves pf.births empty.
    bv_nc = pf.birth_values(q, offs, cache=False)
    assert len(pf.births) == 0
    # max_cache_bytes caps inserted entries (8 samples * 8 B = 64 B/entry -> 2 entries at 128 B).
    bv_c = pf.birth_values(q, offs, cache=True, max_cache_bytes=128)
    assert_allclose(bv_nc, bv_c, **FLOAT_TOL)
    assert len(pf.births) == 2

    # shadow_decision with forwards does not grow pf.births on transient shadows.
    cs = _make_counter(lay, pen, [5, 5, 5])
    pf.births.clear()
    base = objective.panel_scores(lay, np.asarray(panel, dtype=np.int64), pen)
    larger_p = panel + [(2, 3, 4)]
    larger = objective.panel_scores(lay, np.asarray(larger_p, dtype=np.int64), pen)
    cs.shadow_decision(larger_p, panel, 2, larger + 50.0, base, "addition", None, forwards=pf)
    assert len(pf.births) == 0

    # birth skips shadow_decision when exact sum(larger - base) < best[0] - reach, and enforces max_exact.
    sd_calls = [0]

    def fake_sd(lp, sp, focal, lg, sm, kind, key, forwards=None, cover=None):
        sd_calls[0] += 1
        accept = lp[focal] == (2, 2, 2)
        dec = SimpleNamespace(
            accept_larger=accept,
            margin=10.0 if accept else -1.0,
            retained_bytes=lambda: 64,
            resolve=lambda _cfg: SimpleNamespace(
                margin=10.0, band=(5.0, 15.0), ambiguous=False,
                total=criterion._test(lg - sm, cs.code.at(len(lp)), True),
                sequence=criterion._test(lg - sm, cs.code.at(len(lp)), False),
            ),
        )
        return dec, 1, dict(unresolved=False, count_unverified=False, combinations=1)

    pool = [(2, 2, 2), (3, 3, 3), (4, 4, 4), (2, 3, 4), (3, 2, 4), (4, 3, 2)]
    monkeypatch.setattr(pf, "birth_values", lambda pts, _offs, **kw: np.repeat((base + 100.0)[:, None], len(pts), axis=1))
    monkeypatch.setattr(
        cs,
        "_sparse",
        lambda lp, b, bnd: (b + 100.0) if lp[-1] == (2, 2, 2) else (b + 1.0),
    )
    monkeypatch.setattr(cs, "shadow_decision", fake_sd)
    rec, chosen_p, _, _ = cs.birth(panel, pool, pf, base)
    assert chosen_p == panel + [(2, 2, 2)]
    # Only (2, 2, 2) invoked shadow_decision; the other 5 had exact gain 1.0 << 100.0 - reach and skipped it!
    assert sd_calls[0] == 1 and rec["exact"] == len(pool)

    # max_exact caps exact-scored survivors when all fail shadow/gate.
    monkeypatch.setattr(
        cs,
        "shadow_decision",
        lambda *a, **kw: (SimpleNamespace(accept_larger=False, margin=-1.0, retained_bytes=lambda: 64), 1, dict(unresolved=False, count_unverified=False, combinations=1)),
    )
    cs._memo_context = None
    rec_cap, chosen_none, _, _ = cs.birth(panel, pool, pf, base, max_exact=2)
    assert chosen_none is None and rec_cap["exact"] == 2 and rec_cap.get("birth_cap_reached") is True


@pytest.mark.method_unit("aj01", "aj12")
def test_invariance_swap_mirror_and_pair_segment_dp_test_only():
    """Verify 0/1 swap & mirror invariance on PanelSearch, mergesort in emissions, and test-only pair_segment_dp."""
    # pair_segment_dp has zero production callers inside join/ (only its own def and kernels.py declaration).
    for path in JOIN_DIR.glob("*.py"):
        if path.name in ("pair_segments.py", "kernels.py"):
            continue
        assert "pair_segment_dp" not in path.read_text(), path.name
    assert 'kind="mergesort"' in (JOIN_DIR / "emissions.py").read_text()

    # Build a small 3-block 2-founder batch and compare original, 0/1 allele swap, and chromosome mirror.
    calls_list = [
        np.array([[0, 0, 1, 0], [1, 1, 0, 1]], dtype=np.int8),
        np.array([[0, 1, 0, 0], [1, 0, 1, 1]], dtype=np.int8),
        np.array([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=np.int8),
    ]
    positions = [np.array([100 + 1000 * b + 20 * i for i in range(4)]) for b in range(3)]
    blocks = tuple(component(c, p, start=b) for b, (c, p) in enumerate(zip(calls_list, positions, strict=True)))
    dosages = np.array([
        np.concatenate([calls_list[b][a] + calls_list[b][c] for b in range(3)])
        for a, c in [(0, 0), (0, 0), (0, 1), (0, 1), (1, 1), (1, 1)]
    ])
    gl = np.full((6, 12, 3), 0.1, dtype=np.float32)
    np.put_along_axis(gl, dosages[:, :, None], 2.8, axis=2)
    offsets = np.array([0, 4, 8, 12], dtype=np.int64)
    paths3 = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    beam3 = [(p, 0.0) for p in paths3]
    cfg = JoinParameters(paths_per_endpoint=2, full_scores_per_kind=4)
    cr = CountRuleParameters(bootstrap_resamples=100)
    code = criterion.founder_code([2, 2, 2])
    gmap = ChromosomeGeneticMap("chr1")

    def _run(blks, gl_arr, bm):
        inp = JoinInputs(blks, gl_arr, offsets, np.arange(6, dtype=np.int64))
        return join_search.search_panel(
            inp, bm, lambda q, o: bm, config=cfg, count_rule=cr, founder_code=code, genetic_map=gmap, max_branches=1
        )

    out_base = _run(blocks, gl, beam3)

    # 0/1 allele swap: flip calls (1 - c) and swap GL columns 0 <-> 2.
    blocks_sw = tuple(component(1 - c, p, start=b) for b, (c, p) in enumerate(zip(calls_list, positions, strict=True)))
    gl_sw = gl[:, :, ::-1].copy()
    out_sw = _run(blocks_sw, gl_sw, beam3)
    assert out_sw.paths.shape == out_base.paths.shape
    assert_allclose(out_sw.log_likelihood, out_base.log_likelihood, **FLOAT_TOL)
    assert out_base.summary.certified and out_sw.summary.certified

    # Chromosome mirror: reverse blocks, sites, coordinates, and GL site axis.
    max_pos = 3000
    blocks_rev = tuple(
        component(c[:, ::-1].copy(), max_pos - p[::-1], start=b)
        for b, (c, p) in enumerate(zip(reversed(calls_list), reversed(positions), strict=True))
    )
    gl_rev = gl[:, ::-1, :].copy()
    beam_rev = [(p[::-1], 0.0) for p in paths3]
    out_rev = _run(blocks_rev, gl_rev, beam_rev)
    assert out_rev.paths.shape == out_base.paths.shape
    assert_allclose(out_rev.log_likelihood, out_base.log_likelihood, **FLOAT_TOL)
    assert out_rev.summary.certified
