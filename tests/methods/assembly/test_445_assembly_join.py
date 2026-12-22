"""Regression tests for v4.45.0 science/assembly/join fixes, speedups, and K=30 scaling.

Covers A16-01..16, A17-01..05, A17-09..10, A17-14..15, and A36-09:
- Tier-1 stall redundant deaths() elimination & MAX_BRANCHES=4 preservation (A17-01)
- Leading zero-bin block handling in structural_bounds, birth_bounds, replace_bounds (A16-01)
- CountStep.birth width-guard reach (5q + slack), gate rejection clearing count_unverified/unresolved,
  seed-swap born-tag transfer, and duplicate-shadow/pure-mosaic fast paths (A16-02..04, A16-13)
- Symmetric region_source and thread-scaled pool_bounds K=30 core utilization (A16-05..06)
- beam.max_gap overflow guard, _cut_boundaries -inf/edge dedup, and vectorized endpoint_beam (A16-07..08, A16-11)
- emissions empty-blocks switch penalties and uint64 pattern-dedup equivalence (A16-09, A16-12)
- moves.py exact-tie flat plateau retention and uncovered zero-bound suppression (A17-02)
- resolve_replays duplicate family deduplication and ReplayMismatch minimum_switches recovery (A17-03..04)
- Converging duplicate seeds tie-count hygiene and snapshot CountStep._memo exclusion (A17-05, A17-14)
- boundary_vote_matrix bounds guard/vectorization and paint_both Tier-1 deduplication (A17-09..10, A17-15)
- certify.py f0-decoupling, shared-switch _eval_local_block, bounded-scratch streaming overflow,
  and compact hybrid pair_segments K=30 scaling (A16-10, A16-15, A36-09).
"""

from __future__ import annotations

import math
import itertools
import pickle
import time
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.assembly import JoinInputs
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.ties import TieSettings
from haplotype_reconstruction.science.assembly.count_rule import criterion, geometry
from haplotype_reconstruction.science.assembly.count_rule.parameters import CountRuleParameters
from haplotype_reconstruction.science.assembly.join import (
    alternatives,
    beam,
    certify,
    count_step,
    emissions,
    objective,
    pair_segments,
    proposals,
    splice,
)
from haplotype_reconstruction.science.assembly.join import (
    moves as join_moves,
)
from haplotype_reconstruction.science.assembly.join import (
    search as join_search,
)
from haplotype_reconstruction.science.assembly.linker.em import Transitions
from haplotype_reconstruction.science.assembly.parameters import JoinParameters
from haplotype_reconstruction.science.shared.emissions import (
    CENTER,
    centred_likelihoods,
    pair_code,
    predictive_likelihood,
    robust_log_likelihood,
)

# Tolerance well above float64 summation-order drift (~1e-13) and well below scientific scale (AGENTS.md §2.6).
FLOAT_TOL = dict(rtol=1e-9, atol=1e-10)


def _make_component(alleles, positions, start=0):
    arr = np.asarray(alleles, dtype=np.int8)
    k, n_sites = arr.shape
    return ComponentPanel(
        index=start,
        start=start,
        stop=start + 1,
        positions=np.asarray(positions, dtype=np.int64),
        kept=np.ones(n_sites, dtype=bool),
        released=arr.copy(),
        inference=arr.copy(),
        alt_probability=arr.astype(np.float64),
        support=np.ones(arr.shape, dtype=np.float64),
        rows=np.arange(k, dtype=np.int32)[:, None],
        atomic_offsets=np.array([0], dtype=np.int64),
        atomic_site_starts=np.array([start * n_sites], dtype=np.int64),
    )


def _structural_tables(rows, block_haps):
    k, blocks = rows.shape
    mv = join_moves.Moves(rows, capacity=k + 10)
    mv.add_structural(block_haps)
    mv.finish()
    lo, hi = mv.pool_moves, mv.kernel_moves
    kind = mv.kind[lo:hi]
    founder = mv.first_removed[lo:hi]
    partner = mv.canonical[lo:hi, 2]
    position = mv.canonical[lo:hi, 3]
    cols = np.arange(hi - lo)
    active = np.zeros(k, dtype=np.bool_)
    active[founder[kind != join_moves.SPLICE]] = True
    local = kind == join_moves.LOCAL
    moves_local = (
        np.ascontiguousarray(
            np.stack(
                [
                    cols[local],
                    founder[local],
                    position[local],
                    mv.new_paths[mv.first_new[lo:hi][local], position[local]],
                ],
                axis=1,
            ),
            dtype=np.int64,
        )
        if np.any(local)
        else np.zeros((0, 4), dtype=np.int64)
    )
    os_table = np.full((k, k, blocks), -1, dtype=np.int64)
    m_os = kind == join_moves.ONESIDED
    os_table[founder[m_os], partner[m_os], position[m_os]] = cols[m_os]
    sp_table = np.full((k, k, blocks), -1, dtype=np.int64)
    m_sp = kind == join_moves.SPLICE
    sp_table[founder[m_sp], partner[m_sp], position[m_sp]] = cols[m_sp]
    return mv, lo, hi, active, moves_local, os_table, sp_table


# ---------------------------------------------------------------------------
# A17-01: Redundant deaths() at Tier-1 stall & trap-indicator seed_step
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj12")
def test_stall_no_redundant_deaths_and_stays_within_max_branches():
    """3-founder panel with shared block-0 row runs deaths() ONCE at stall and stays within MAX_BRANCHES=4."""
    blocks = (
        _make_component([[0, 0, 0, 0], [1, 1, 1, 1]], [100, 110, 120, 130], start=0),
        _make_component([[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 0, 1]], [1100, 1110, 1120, 1130], start=1),
    )
    # 3 equal-sized clusters (0,0), (0,2), (1,1): symmetric death tie across the 3 founders.
    n_samples = 18
    gl = np.full((n_samples, 8, 3), 0.05, dtype=np.float32)
    for s in range(0, 6):
        gl[s, 0:4, 0] = 2.9
        gl[s, 4:8, 0] = 2.9
    for s in range(6, 12):
        gl[s, 0:4, 0] = 2.9
        gl[s, 4:8, [0, 2, 0, 2]] = 2.9
    for s in range(12, 18):
        gl[s, 0:4, 2] = 2.9
        gl[s, 4:8, 2] = 2.9
    inputs = JoinInputs(blocks, gl, np.array([0, 4, 8], dtype=np.int64), np.arange(n_samples, dtype=np.int64))
    base_pool = [(0, 0), (0, 2), (1, 1)]
    ext_pool = [(0, 0), (0, 2), (1, 1), (0, 1), (1, 0), (1, 2)]

    def beam_fn(quota, overrides):
        if overrides:
            return [(p, 0.0) for p in ext_pool]
        return [(p, 0.0) for p in base_pool]

    outcome = join_search.search_panel(
        inputs,
        beam_fn(2, None),
        beam_fn,
        config=JoinParameters(paths_per_endpoint=2, full_scores_per_kind=8),
        count_rule=CountRuleParameters(),
        founder_code=criterion.founder_code([2, 3]),
        genetic_map=ChromosomeGeneticMap("chr1"),
        max_branches=4,
    )
    death_events = [e for e in outcome.summary.events if e.get("stage") == "count_death"]
    assert len(death_events) == 1
    replay_events = [e for e in outcome.summary.events if e.get("stage") == "join_replay"]
    assert replay_events
    assert replay_events[-1]["complete"] is True
    assert replay_events[-1]["unresolved_families"] == 0
    assert replay_events[-1]["resolved"] is True
    assert len(outcome.release_alternatives) == 0


@pytest.mark.method_unit("aj12")
def test_seed_step_helper_invokes_only_seed_births(monkeypatch):
    """seed_step(search) skips deaths/pool birth and dispatches directly to seed refit."""
    called = []
    monkeypatch.setattr(count_step, "refit_seeds", lambda s, seeds, memo: called.append(list(seeds)) or [])
    search_stub = SimpleNamespace(
        births_frozen=False,
        count_steps=0,
        count_backstop=10,
        count={"decisions": 0, "seed_swaps": 0, "seed_refits": 0, "count_backstop_reached": False},
        selected=[(0, 0), (1, 1)],
        events=[],
        counter=SimpleNamespace(
            birth=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("birth must not run")),
            deletion=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("deletion must not run")),
        ),
        tie_settings=TieSettings(),
        seed_families={},
        release_families=[],
        candidates=[(0, 0), (1, 1)],
        refit_events=None,
        concurrent=lambda fn, items: [fn(x) for x in items],
    )
    assert count_step.seed_step(search_stub) is False
    assert called == [[0, 1]]


# ---------------------------------------------------------------------------
# A16-01: Empty / leading zero-bin blocks in certify.py
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj17")
@pytest.mark.parametrize("block_bins", ([0, 4, 4], [0, 0, 4], [4, 0, 4], [4, 4, 0], [0, 4, 0], [0, 0, 0]))
@pytest.mark.parametrize("k", (1, 2, 4))
def test_certify_empty_blocks_exact_vs_move_bounds(block_bins, k):
    """structural_bounds, birth_bounds, and replace_bounds match move_bounds on all zero-bin layouts."""
    rng = np.random.default_rng(44501 + sum(block_bins) * 17 + k)
    samples = 4
    blocks = len(block_bins)
    block_haps = [k + 2] * blocks
    layout = emissions.EmissionLayout(samples, block_haps, block_bins)
    layout.flat[:] = rng.normal(-1.0, 2.0, size=layout.flat.shape)
    rows = np.asarray([rng.permutation(k + 2)[:k] for _ in range(blocks)], dtype=np.int64).T.copy()
    pen = emissions.as_penalties(1.5, layout.total_bins)
    pf = certify.PanelForwards(layout, rows, pen, layout.total_bins)
    offsets = np.ascontiguousarray(layout.offsets[:-1], dtype=np.int64)
    mv, lo, hi, active, moves_local, os_table, sp_table = _structural_tables(rows, block_haps)

    # Also test self-onesided entry (f == g) to guard identity fallback in f0-decoupling.
    extra_cols = 0
    if blocks > 1:
        os_table[0, 0, 1] = hi - lo
        extra_cols = 1
    sb = certify.structural_bounds(
        *layout.arrays(),
        rows,
        pen,
        layout.total_bins,
        pf.forward,
        pf.index,
        pf.excluded,
        pf.second,
        pf.pairs,
        offsets,
        active,
        moves_local,
        os_table,
        sp_table,
        hi - lo + extra_cols,
    )
    sp_table_ref = splice.splice_scores(layout, rows, pen)
    sample_ids = np.arange(samples, dtype=np.int64)
    for idx in range(hi - lo):
        m_idx = lo + idx
        kind = int(mv.kind[m_idx])
        a, b = int(mv.first_removed[m_idx]), int(mv.second_removed[m_idx])
        n1, n2 = int(mv.first_new[m_idx]), int(mv.second_new[m_idx])
        new_rows = mv.new_paths[n1 : n1 + 1] if n2 < 0 else np.vstack([mv.new_paths[n1], mv.new_paths[n2]])
        ref = certify.move_bounds(
            *layout.arrays(),
            rows,
            pen,
            layout.total_bins,
            pf.forward,
            pf.index,
            pf.excluded,
            pf.second,
            pf.pairs,
            np.ascontiguousarray(new_rows, dtype=np.int64),
            a,
            b,
            sample_ids,
        )
        if layout.total_bins == 0:
            assert np.all(np.isneginf(sb[:, idx])) and np.all(np.isneginf(ref))
        elif kind == join_moves.SPLICE:
            cut = int(mv.canonical[m_idx, 3])
            sp_ref = sp_table_ref[:, cut - 1, splice.pair_column(k, a, b)]
            assert_allclose(sb[:, idx], sp_ref, **FLOAT_TOL)
            assert np.all(sb[:, idx] <= ref + 2.5e-10 * (1.0 + np.abs(ref)))
            if offsets[cut] == 0:
                assert_allclose(sb[:, idx], pf.scores, **FLOAT_TOL)
        else:
            assert_allclose(sb[:, idx], ref, **FLOAT_TOL)
    if extra_cols:
        ref_self = certify.move_bounds(
            *layout.arrays(),
            rows,
            pen,
            layout.total_bins,
            pf.forward,
            pf.index,
            pf.excluded,
            pf.second,
            pf.pairs,
            np.ascontiguousarray(rows[0:1], dtype=np.int64),
            0,
            -1,
            sample_ids,
        )
        if layout.total_bins == 0:
            assert np.all(np.isneginf(sb[:, hi - lo]))
        else:
            assert_allclose(sb[:, hi - lo], ref_self, **FLOAT_TOL)

    pool = np.asarray([rng.integers(0, k + 2, size=blocks) for _ in range(10)], dtype=np.int64)
    sums, kept = pf.pool_bounds(pool, offsets, lambda s: np.ones_like(s, dtype=bool))
    for pi in range(len(pool)):
        nr = np.ascontiguousarray(pool[pi : pi + 1], dtype=np.int64)
        ref_b = certify.move_bounds(
            *layout.arrays(),
            rows,
            pen,
            layout.total_bins,
            pf.forward,
            pf.index,
            pf.excluded,
            pf.second,
            pf.pairs,
            nr,
            -1,
            -1,
            sample_ids,
        )
        if layout.total_bins == 0:
            assert np.isneginf(sums[pi, 0])
        else:
            # v4.56 F065: birth_values uses tighter per-copy copy_birth_bounds when pf._copy_vr is active,
            # removing 2-copy Potts switch slack relative to 4.55 move_bounds. Verify exact parity with
            # copy_birth_bounds (when active) / move_bounds (otherwise) AND upper-bound soundness exact <= bound.
            if pf._copy_vr is not None:
                c_rows, copy_v, copy_r, _, _ = pf._copy_vr
                b_ref = certify.copy_birth_bounds(
                    *layout.arrays(), c_rows, pen, copy_v, copy_r, nr, np.zeros(1, dtype=np.int64), offsets, 0, 1, 1
                )[:, 0]
            else:
                b_ref = ref_b
            exact_b = objective.scores_and_uses(*layout.arrays(), np.vstack([rows, nr]), pen, samples)[0]
            assert_allclose(sums[pi, 0], b_ref.sum(), **FLOAT_TOL)
            assert sums[pi, 0] >= float(exact_b.sum()) - 1e-9 * (1.0 + abs(float(exact_b.sum())))
        for f in range(k):
            ref_r = certify.move_bounds(
                *layout.arrays(),
                rows,
                pen,
                layout.total_bins,
                pf.forward,
                pf.index,
                pf.excluded,
                pf.second,
                pf.pairs,
                nr,
                f,
                -1,
                sample_ids,
            )
            vec = kept[(pi, 1 + f)]
            if layout.total_bins == 0:
                assert np.all(np.isneginf(vec))
            else:
                p_rep = rows.copy()
                p_rep[f] = nr[0]
                exact_r = objective.scores_and_uses(*layout.arrays(), p_rep, pen, samples)[0]
                cov = pf.index[:, f] >= 0
                # On single-cover samples pool_bounds tightens replace_bounds with birth_values:
                # V_s((P \ {f}) U {q}) <= V_s(P U {q}) <= birth_values, and <= move_bounds(replace).
                assert_allclose(vec[cov], np.minimum(b_ref[cov], ref_r[cov]), **FLOAT_TOL)
                assert_allclose(vec[~cov], b_ref[~cov], **FLOAT_TOL)
                assert np.all(vec >= exact_r - 1e-9 * (1.0 + np.abs(exact_r)))


# ---------------------------------------------------------------------------
# A16-02, A16-03, A16-04, A16-13: CountStep correctness & fast paths
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj24")
def test_count_step_birth_width_guard_reach_preserves_winner():
    """CountStep.birth on a 0.9q chain of gains: the winner comes from the leader's one-quantum tie ball."""
    samples = 4
    base_val = 100.0
    q = ties.quantum("join_ll", samples * base_val)
    calls = [
        np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int8),
        np.array([[0, 0, 0, 0], [1, 1, 1, 1]] + [[0, 1, 0, 1]] * 6, dtype=np.int8),
    ]
    geom = geometry.RowGeometry(calls)
    layout = emissions.EmissionLayout(samples, [2, 8], [1, 1])
    layout.flat[:] = 0.0
    for b_arr in (layout.block(0), layout.block(1)):
        b_arr[:, emissions.pair_index(0, 0), 0] = 50.0
        b_arr[:, emissions.pair_index(1, 1), 0] = 50.0
        b_arr[:, emissions.pair_index(0, 1), 0] = 50.0
    for r, gain in {
        7: 20.0,
        6: 20.0 - 0.9 * q,
        5: 20.0 - 1.8 * q,
        4: 20.0 - 2.7 * q,
        3: 20.0 - 3.6 * q,
        2: 20.0 - 4.5 * q,
    }.items():
        layout.block(1)[:, emissions.pair_index(0, r), 0] = 50.0 + gain / samples
        layout.block(1)[:, emissions.pair_index(r, r), 0] = 50.0
        layout.block(1)[:, emissions.pair_index(1, r), 0] = 50.0
    penalties = np.array([0.0, 50.0], dtype=np.float64)
    panel = [(0, 0), (1, 1)]
    rows = np.asarray(panel, dtype=np.int64)
    pf = certify.PanelForwards(layout, rows, penalties, 2)
    base = objective.panel_scores(layout, rows, penalties)
    cs = count_step.CountStep(
        layout=layout,
        penalty=penalties,
        code=criterion.founder_code([2, 8]),
        samples=samples,
        geometry=geom,
        config=CountRuleParameters(),
        score=lambda p: objective.panel_scores(layout, np.asarray(p, dtype=np.int64), penalties),
    )
    pool = [(0, r) for r in (2, 3, 4, 5, 6, 7)]
    rec, _, _, _ = cs.birth(panel, pool, pf, base)
    # 4.52 D02 leader-anchored tie balls: only candidates within one quantum of the leader (7) tie with it, so the
    # 0.9q chain no longer links 7 down to 2. Candidate 6 (0.9q below) is in the ball and the forward convention takes
    # the lower key; 5 and below (1.8q+) can never win.
    assert rec["accepted"] == [0, 6]
    assert rec["exact"] == 6


@pytest.mark.method_unit("aj33")
def test_count_step_gate_reject_clears_count_unverified_and_unresolved():
    """FounderGate rejection definitively rejects larger_panel and clears count_unverified / unresolved."""
    calls = [np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 1, 1]], dtype=np.int8) for _ in range(3)]
    geom = geometry.RowGeometry(calls)
    layout = emissions.EmissionLayout(4, [3, 3, 3], [1, 1, 1])
    layout.flat[:] = 0.0
    for b in range(3):
        blk = layout.block(b)
        blk[0, emissions.pair_index(0, 0), 0] = 100.0
        blk[1, emissions.pair_index(0, 0), 0] = 100.0
        blk[2, emissions.pair_index(1, 1), 0] = 100.0
        blk[3, emissions.pair_index(2, 2), 0] = 30.0
    pen = np.zeros(3, dtype=np.float64)
    families = []
    cs = count_step.CountStep(
        layout=layout,
        penalty=pen,
        code=criterion.founder_code([3, 3, 3]),
        samples=4,
        geometry=geom,
        config=CountRuleParameters(shadow_combinations=2),
        score=lambda p: objective.panel_scores(layout, np.asarray(p, dtype=np.int64), pen),
        record_count_family=families.append,
        admits=lambda panel, focal, kind, threshold: False,
    )
    panel3 = [(0, 0, 0), (1, 1, 1), (2, 2, 2)]
    pf3 = certify.PanelForwards(layout, np.asarray(panel3, dtype=np.int64), pen, 3)
    base3 = objective.panel_scores(layout, np.asarray(panel3, dtype=np.int64), pen)
    rec_d, _, _ = cs.deletion(panel3, pf3, base3, key="del_gate_reject")
    assert rec_d["deleted"] is True
    assert not rec_d.get("count_unverified", False)
    assert not any(f.get("unresolved_search") for f in families)

    panel2 = [(0, 0, 0), (1, 1, 1)]
    pf2 = certify.PanelForwards(layout, np.asarray(panel2, dtype=np.int64), pen, 3)
    base2 = objective.panel_scores(layout, np.asarray(panel2, dtype=np.int64), pen)
    rec_b, _, _, _ = cs.birth(panel2, [(2, 2, 2)], pf2, base2, key="birth_gate_reject")
    assert rec_b["accepted"] is None
    assert not rec_b.get("count_unverified", False)
    assert not any(f.get("unresolved_search") for f in families)


@pytest.mark.method_unit("aj24")
def test_count_step_seed_swap_transfers_born_tags():
    """Seed swaps transfer search.born to replacement paths and prune vanished paths."""

    class _MockSearch:
        def __init__(self):
            self.selected = [(0, 0), (1, 1), (2, 2)]
            self.born = {(2, 2)}
            self.count_states = {tuple(sorted(self.selected))}
            self.sizes = [2, 3]
            self.cleanup_steps = set()
            self.count = {
                "decisions": 1,
                "births": 1,
                "pool_births": 1,
                "seed_births": 0,
                "seed_swaps": 0,
                "state_revisits": 0,
                "cycles": 0,
                "cycles_undecided": 0,
                "count_backstop_reached": False,
            }
            self.events = []
            self.release_families = []
            self.seed_families = {}
            self.count_steps = 1
            self.births_frozen = False
            self.likelihood = 10.0
            self.baseline_scores = np.array([5.0, 5.0])

        def set_panel(self, panel, scores, ll):
            self.selected = sorted(panel)
            self.baseline_scores = scores
            self.likelihood = float(ll)

    ms = _MockSearch()
    best = (12.0, [(0, 0), (1, 1), (2, 3)], np.array([6.0, 6.0]), {"seed": 2}, "seed")
    count_step._commit_count_move(ms, best, [best])
    assert ms.born == {(2, 3)}
    assert ms.count["seed_swaps"] == 1


@pytest.mark.method_unit("aj33")
def test_count_step_duplicate_shadow_skips_score_and_pure_mosaic_skips_bootstrap():
    """Duplicate shadow path skips score callback; pure-mosaic deletion skips 2000-draw bootstrap."""
    calls = [
        np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int8),
        np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int8),
    ]
    geom = geometry.RowGeometry(calls)
    layout = emissions.EmissionLayout(4, [2, 2], [1, 1])
    layout.flat[:] = 0.0
    for b in range(2):
        blk = layout.block(b)
        blk[:2, emissions.pair_index(0, 0), 0] = 20.0
        blk[2:, emissions.pair_index(1, 1), 0] = 20.0
    pen = np.array([0.0, 2.0], dtype=np.float64)
    score_calls = 0

    def counting_score(p):
        nonlocal score_calls
        score_calls += 1
        return objective.panel_scores(layout, np.asarray(p, dtype=np.int64), pen)

    cs = count_step.CountStep(
        layout=layout,
        penalty=pen,
        code=criterion.founder_code([2, 2]),
        samples=4,
        geometry=geom,
        config=CountRuleParameters(),
        score=counting_score,
    )
    # Focal (0, 1) is a pure mosaic of [(0, 0), (1, 1)] -> deletion skips bootstrap and deletes cleanly.
    panel = [(0, 0), (1, 1), (0, 1)]
    pf = certify.PanelForwards(layout, np.asarray(panel, dtype=np.int64), pen, 2)
    base = objective.panel_scores(layout, np.asarray(panel, dtype=np.int64), pen)
    rec, rest, _ = cs.deletion(panel, pf, base, key="mosaic_del")
    assert rec["deleted"] is True
    assert rec["ambiguous"] is False
    assert sorted(rest) == [(0, 0), (1, 1)]

    # Direct shadow_decision with a duplicate candidate already in smaller_panel invokes score 0 times.
    score_calls = 0
    smaller = [(0, 0), (1, 1)]
    smaller_scores = objective.panel_scores(layout, np.asarray(smaller, dtype=np.int64), pen)
    larger = [(0, 0), (1, 1), (0, 0)]
    cs.shadow_decision(larger, smaller, 2, smaller_scores, smaller_scores, "birth", "dup_key")
    assert score_calls == 0


# ---------------------------------------------------------------------------
# A16-05, A16-06: Symmetric region_source & K=30 pool_bounds thread scaling
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj17")
def test_region_source_symmetric_in_pair_order():
    """region_source checks both slot_a and slot_b non-covers before falling back to src=2."""
    index = np.array([[0, 1, -1]], dtype=np.int64)
    second = np.zeros((1, 3, 3), dtype=np.bool_)
    second[0, 0, 1] = True
    second[0, 1, 0] = False
    pairs = np.zeros((1, 3, 3), dtype=np.bool_)
    assert certify.region_source(index, second, pairs, 0, 0, 1, 3) == (1, 1)
    assert certify.region_source(index, second, pairs, 0, 1, 0, 3) == (1, 1)


@pytest.mark.method_unit("aj17")
def test_pool_bounds_thread_scaled_step_preserves_k30_core_utilization():
    """Thread-scaled step_scratch keeps K=30 core utilization >= 0.8 on 76-core nodes within 64 MiB."""
    k, samples, blocks, widest, threads = 30, 200, 10, 200, 76
    for width in (10, 15, 20):
        max_nreg = width
        step_out = certify._REPLACE_CHUNK_BYTES // (8 * samples * width)
        target_concurrent = min(samples, threads)
        fixed_per_sample = 8 * (blocks + 2) * max_nreg * (k + 2) + 8 * widest * (k + 1)
        per_store_all = 8 * max_nreg * (k + 2) * target_concurrent
        avail_for_store = max(1, certify._REPLACE_SCRATCH_BYTES - fixed_per_sample * target_concurrent)
        step_scratch = avail_for_store // max(1, per_store_all)
        step = max(64, min(step_out, step_scratch))
        sample_chunk = certify._replace_sample_chunk(samples, step, blocks, max_nreg, k, widest)
        assert sample_chunk >= target_concurrent
        per_sample = 8 * (step + blocks + 2) * max_nreg * (k + 2) + 8 * widest * (k + 1)
        assert sample_chunk * per_sample <= certify._REPLACE_SCRATCH_BYTES


# ---------------------------------------------------------------------------
# A16-07, A16-08, A16-11: beam.py fixes & vectorization equivalence
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj08")
def test_beam_max_gap_overflow_and_cut_boundaries():
    """beam.max_gap avoids OverflowError on tiny rate; _cut_boundaries ignores -inf and deduplicates edges."""
    blocks = [_make_component([[0, 1]], [0, 1000], start=j) for j in range(3)]
    tiny_map = SimpleNamespace(has_map=False, fallback_rate_per_bp=1e-320)
    assert beam.max_gap(blocks, tiny_map, 0.05) == 3

    vals = np.array([1.0, 0.5, -np.inf, -np.inf], dtype=np.float64)
    classes = np.array([0, 1, 2, 2], dtype=np.int64)
    assert beam._cut_boundaries(vals, classes, {1, 2}, 0.5) == (0.5,)

    vals2 = np.array([1.0, 0.5, -0.5], dtype=np.float64)
    classes2 = np.array([0, 1, 2], dtype=np.int64)
    # Adjacent cut classes {0, 1} share boundary edge (0, 1) with gap 0.5 == q; must be emitted once, not twice.
    assert beam._cut_boundaries(vals2, classes2, {0, 1}, 0.5) == (0.5,)


@pytest.mark.method_unit("aj08")
def test_beam_vectorized_endpoint_beam_and_large_k_packing():
    """Vectorized _ranked / _pack_rows handles K>255, heavy ties, reverse=True, and NaN rejection."""
    big_paths = np.array([[300, 10], [299, 500], [300, 10], [0, 1000]], dtype=np.int64)
    scores = np.array([1.0, 1.0, 2.0, 1.0], dtype=np.float64)
    ranked_f, cls_f, _, _ = beam._ranked(big_paths, scores, tie_settings=TieSettings(reverse=False))
    ranked_r, cls_r, _, _ = beam._ranked(big_paths, scores, tie_settings=TieSettings(reverse=True))
    assert ranked_f[0] == 2  # best-scoring copy of [300, 10] kept once
    assert len(ranked_f) == 3 and len(ranked_r) == 3
    assert ranked_f[1:].tolist() == list(reversed(ranked_r[1:].tolist()))
    assert cls_f[0] == 0 and cls_f[1] == cls_f[2] == 1

    with pytest.raises(ValueError, match="NaN"):
        beam._ranked(big_paths, np.array([1.0, np.nan, 2.0, 1.0]))

    rng = np.random.default_rng(44511)
    K = [8] * 6
    lf = [tuple(rng.choice([-2.0, -1.0, -0.5], size=(8, 8)) for _ in range(6 - g)) for g in range(1, 3)]
    tr = Transitions(founders=np.asarray(K, dtype=np.int64), log_forward=tuple(lf))
    out_f = beam.endpoint_beam(tr, quota=4, max_gap=2, tie_settings=TieSettings(reverse=False))
    out_r = beam.endpoint_beam(tr, quota=4, max_gap=2, tie_settings=TieSettings(reverse=True))
    assert len(out_f) > 0 and len(out_r) > 0


# ---------------------------------------------------------------------------
# A16-09, A16-12: emissions.py empty-block guard & pattern-dedup equivalence
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj01")
def test_emissions_empty_penalties_and_pattern_dedup_equivalence():
    """base_switch_penalties handles empty blocks; _binned_log_emissions dedup matches reference."""
    empty_pen = emissions.base_switch_penalties([], np.empty(0, dtype=np.float64), True)
    assert empty_pen.shape == (0,) and empty_pen.dtype == np.float64

    rng = np.random.default_rng(44512)
    for founders, has_inc in ((12, False), (12, True), (65, True)):
        samples, n_bins, sites_per_bin = 4, 3, 20
        n_sites = n_bins * sites_per_bin
        alleles = np.empty((founders, n_sites), dtype=np.int8)
        for b in range(n_bins):
            pats = rng.integers(0, 2, size=(founders, 6), dtype=np.int8)
            alleles[:, b * sites_per_bin : (b + 1) * sites_per_bin] = pats[:, rng.integers(0, 6, size=sites_per_bin)]
        if has_inc:
            alleles[0, 1] = -1
            alleles[1, 1] = -1
            alleles[2, 22] = -1
        source_rows = np.repeat(np.arange(founders, dtype=np.int32)[:, None], n_sites, axis=1)
        if has_inc:
            source_rows[1, 1] = 0  # shared latent unknown allele
        gl = rng.uniform(0.05, 3.0, size=(samples, n_sites, 3)).astype(np.float32)
        gl[0, 0, :] = 1.0  # uninformative site
        usable = np.ones(n_sites, dtype=np.bool_)
        usable[5] = False
        complete = (alleles >= 0).all(axis=0)
        site_bins = np.repeat(np.arange(n_bins, dtype=np.int64), sites_per_bin)

        lay = emissions.EmissionLayout(samples, [founders], [n_bins])
        emissions._binned_log_emissions(lay.flat, 0, gl, 0, alleles, source_rows, usable, complete, site_bins, n_bins)

        # Reference site-by-site computation
        pairs = founders * (founders + 1) // 2
        ref = np.zeros((samples, pairs, n_bins), dtype=np.float64)
        for s in range(samples):
            for site in range(n_sites):
                if not usable[site]:
                    continue
                inf, p0, p1, p2 = centred_likelihoods(gl[s, site, 0], gl[s, site, 1], gl[s, site, 2])
                if not inf:
                    continue
                b = int(site_bins[site])
                fp0, fp1, fp2 = float(p0), float(p1), float(p2)
                if complete[site]:
                    logs = [
                        robust_log_likelihood(fp0) - CENTER,
                        robust_log_likelihood(fp1) - CENTER,
                        robust_log_likelihood(fp2) - CENTER,
                    ]
                else:
                    # Numba boxes scalar float32 returns to Python float; pass np.float32 to match kernel overload.
                    logs = [
                        robust_log_likelihood(predictive_likelihood(np.float32(p0), np.float32(p1), np.float32(p2), c))
                        - CENTER
                        for c in range(7)
                    ]
                p = 0
                for f2 in range(founders):
                    for f1 in range(f2 + 1):
                        code = pair_code(
                            int(alleles[f1, site]),
                            int(alleles[f2, site]),
                            int(source_rows[f1, site]) == int(source_rows[f2, site]),
                        )
                        ref[s, p, b] += logs[code]
                        p += 1
        assert_allclose(lay.block(0), ref, **FLOAT_TOL)


# ---------------------------------------------------------------------------
# A17-02, A17-03, A17-04, A17-05, A17-09, A17-10, A17-14
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj12")
def test_moves_exact_ties_observed_and_uncovered_zero_bounds_excluded():
    """moves.py preserves 100% of flat plateau neighbors at small and large |LL| without zero-bound bloat."""
    blocks = tuple(_make_component([[0], [1]], [100 + 1000 * j], start=j) for j in range(2))
    paths = [(0, 0), (0, 1), (1, 0), (1, 1)]
    beam_list = [(p, 0.0) for p in paths]

    # Small |LL| < 4.5 AND 15 random large-|LL| exact-tie trials: 100% observe all 3 flat neighbors.
    for trial_idx, n_samples in enumerate([1] + [20] * 15):
        rng = np.random.default_rng(44520 + trial_idx)
        gl = np.empty((n_samples, 2, 3), dtype=np.float32)
        for s in range(n_samples):
            hom = float(rng.uniform(1.1, 2.5)) if n_samples > 1 else 1.25
            gl[s, :, 0] = hom
            gl[s, :, 1] = 0.5
            gl[s, :, 2] = hom
        inputs = JoinInputs(blocks, gl, np.array([0, 1, 2], dtype=np.int64), np.arange(n_samples, dtype=np.int64))
        srch = join_search.PanelSearch(
            inputs,
            beam_list,
            lambda q, o: beam_list,
            config=JoinParameters(paths_per_endpoint=4, full_scores_per_kind=4),
            count_rule_config=CountRuleParameters(),
            founder_code=criterion.founder_code([2, 2]),
            genetic_map=ChromosomeGeneticMap("chr1"),
        )
        sc = srch._score([(1, 1)])
        srch.set_panel([(1, 1)], sc, float(sc.sum()))
        move, rec, _ = srch.certify(srch.selected, srch.candidates, 0, True, srch.capacity, key=f"t{trial_idx}")
        assert move is None
        assert rec["observed_plateau_neighbours"] == 3

    # With observe=None, exact zero-bound moves never survive best_improvement.
    zero_bounds = np.array([0.0, -1e-13, 1e-13], dtype=np.float64)
    canon = np.zeros((3, 5), dtype=np.int64)
    best, surv, scored = join_moves.best_improvement(
        zero_bounds,
        canon,
        lambda m: [(0, 0)],
        lambda p, m: (-1000.0, None),
        -1000.0,
        signature=tuple,
        admissible=lambda p: True,
        observe=None,
    )
    assert best is None and surv == 0 and scored == 0


@pytest.mark.method_unit("aj29")
def test_resolve_replays_deduplicates_unresolved_alternatives():
    """resolve_replays upgrades existing branch families to unresolved_replay_budget without duplicates."""
    blocks = tuple(_make_component([[0, 0], [1, 1]], [100 + 1000 * j, 110 + 1000 * j], start=j) for j in range(2))
    gl = np.full((6, 4, 3), 0.1, dtype=np.float32)
    gl[:3, :, 0] = 2.8
    gl[3:, :, 2] = 2.8
    inputs = JoinInputs(blocks, gl, np.array([0, 2, 4], dtype=np.int64), np.arange(6, dtype=np.int64))
    paths = [(0, 0), (1, 1), (0, 1), (1, 0)]
    beam_list = [(p, 0.0) for p in paths]
    base_outcome = join_search.search_panel(
        inputs,
        beam_list,
        lambda q, o: beam_list,
        config=JoinParameters(paths_per_endpoint=2, full_scores_per_kind=4),
        count_rule=CountRuleParameters(),
        founder_code=criterion.founder_code([2, 2]),
        genetic_map=ChromosomeGeneticMap("chr1"),
        max_branches=1,
    )
    fam1 = {
        "reason": "assembly.join_death",
        "source_decision": "c1/death0",
        "status": "unresolved_search",
        "unresolved_search": True,
        "panels": (((0, 0), (1, 1)), ((0, 0), (0, 1))),
        "values": (-10.0, -10.0),
    }
    fam1_budget = {
        "reason": "assembly.join_death",
        "source_decision": "c1/death0",
        "status": "unresolved_replay_budget",
        "unresolved_search": True,
        "panels": (((0, 0), (1, 1)), ((0, 0), (0, 1))),
    }
    from dataclasses import replace

    outcome_with_fam = replace(base_outcome, release_alternatives=(fam1,))
    replay = SimpleNamespace(
        complete=False,
        branches=[alternatives.ReplayBranch(outcome_with_fam, (), 0)],
        unresolved_families=[fam1_budget],
        diagnostics=lambda: {
            "attempted": 1,
            "completed": 1,
            "complete": False,
            "unresolved_families": 1,
        },
    )
    resolved = alternatives.resolve_replays(replay, minimum_switches=lambda p: 0)
    assert len(resolved.release_alternatives) == 1
    assert resolved.release_alternatives[0]["status"] == "unresolved_replay_budget"
    assert list(resolved.release_alternatives[0]["values"]) == [-10.0, -10.0]


@pytest.mark.method_unit("aj29")
def test_search_panel_replay_mismatch_after_resume_no_attribute_error():
    """search_panel recovers cleanly without AttributeError when ReplayMismatch occurs with shared_layout=None."""
    blocks = tuple(_make_component([[0, 0], [1, 1]], [100 + 1000 * j, 110 + 1000 * j], start=j) for j in range(2))
    law = np.array([1.25, 0.5, 1.25], dtype=np.float32)
    gl = np.broadcast_to(law, (6, 4, 3)).copy()
    inputs = JoinInputs(blocks, gl, np.array([0, 2, 4], dtype=np.int64), np.arange(6, dtype=np.int64))
    paths = [(0, 0), (0, 1), (1, 0), (1, 1)]
    beam_list = [(p, 0.0) for p in paths]
    cfg = JoinParameters(paths_per_endpoint=2, full_scores_per_kind=4)
    cr_cfg = CountRuleParameters()
    code = criterion.founder_code([2, 2])
    gmap = ChromosomeGeneticMap("chr1")

    outcome0 = join_search.search_panel(
        inputs,
        beam_list,
        lambda q, o: beam_list,
        config=cfg,
        count_rule=cr_cfg,
        founder_code=code,
        max_branches=1,
        genetic_map=gmap,
    )
    bad_choice = alternatives.PanelChoice("assembly.join_start", "start", (((0, 0),), ((99, 99),)), ((99, 99),))
    resumed_loop = alternatives.ReplayLoop(
        pending=[],
        queued=set(),
        visited={()},
        branches=[alternatives.ReplayBranch(outcome0, (), 0)],
        attempted=1,
        current=(bad_choice,),
    )

    class _FakeProgress:
        def __init__(self, state):
            self._state = {"replays": state}

        def take(self, name):
            return self._state.pop(name, None)

        def frame(self, name, reader):
            return nullcontext()

        def boundary(self, name, reader):
            return False

    prog = _FakeProgress({"loop": resumed_loop, "merge": alternatives.ReplayMerge().state()})
    out_resumed = join_search.search_panel(
        inputs,
        beam_list,
        lambda q, o: beam_list,
        config=cfg,
        count_rule=cr_cfg,
        founder_code=code,
        genetic_map=gmap,
        progress=prog,
        report_switches=True,
    )
    assert out_resumed.minimum_switches is not None


@pytest.mark.method_unit("aj12")
def test_converging_duplicate_seeds_no_false_symmetric_tie():
    """Two distinct seeds converging to the same settled panel record inside_tie=0 for join_seed."""
    blocks = tuple(
        _make_component([[0, 0, 0, 0], [1, 1, 1, 1]], [100 + 1000 * j + 10 * i for i in range(4)], start=j)
        for j in range(2)
    )
    gl = np.full((8, 8, 3), 0.05, dtype=np.float32)
    gl[:4, :, 0] = 2.9
    gl[4:, :, 2] = 2.9
    inputs = JoinInputs(blocks, gl, np.array([0, 4, 8], dtype=np.int64), np.arange(8, dtype=np.int64))
    paths = [(0, 0), (1, 1), (0, 1), (1, 0)]
    beam_list = [(p, 0.0) for p in paths]
    srch = join_search.PanelSearch(
        inputs,
        beam_list,
        lambda q, o: beam_list,
        config=JoinParameters(paths_per_endpoint=4, full_scores_per_kind=4),
        count_rule_config=CountRuleParameters(),
        founder_code=criterion.founder_code([2, 2]),
        genetic_map=ChromosomeGeneticMap("chr1"),
    )
    # Test class_order directly with two identical-panel candidates having equal scores.
    cand = [(0.0, ((0, 0), (1, 1))), (0.0, ((0, 0), (1, 1)))]
    order = srch.class_order(
        "assembly.join_seed",
        cand,
        lambda x: x[0],
        lambda x: x[1],
        panel=lambda x: x[1],
    )
    assert len(order) == 2
    sym = [e for e in srch.tie_counter.record().entries if e.kind == "assembly.join_seed.symmetric"]
    assert all(e.inside_tie == 0 for e in sym)


@pytest.mark.method_unit("aj12")
def test_boundary_vote_matrix_guards_and_matches_scalar():
    """boundary_vote_matrix returns zeros for out-of-range boundary_bin and matches scalar pair alignment."""
    k = 4
    # Encoded diploid pairs a*k + b exercising direct, crossed, homozygote, and ambiguous 0.5/0.5 cases.
    paths = np.array(
        [
            [0 * k + 0, 0 * k + 1, 0 * k + 2, 1 * k + 1],  # direct (0==0)
            [0 * k + 0, 1 * k + 2, 2 * k + 0, 0 * k + 0],  # crossed (2==2)
            [0 * k + 0, 0 * k + 1, 2 * k + 3, 0 * k + 0],  # ambiguous (0 shared -> 0.5 each)
            [0 * k + 0, 1 * k + 1, 2 * k + 3, 0 * k + 0],  # homozygote pre -> direct
        ],
        dtype=np.int32,
    )
    assert np.all(proposals.boundary_vote_matrix(paths, 0, k) == 0.0)
    assert np.all(proposals.boundary_vote_matrix(paths, 4, k) == 0.0)
    assert np.all(proposals.boundary_vote_matrix(paths[:0], 2, k) == 0.0)

    got = proposals.boundary_vote_matrix(paths, 2, k)
    ref = np.zeros((k, k), dtype=np.float64)
    for row in paths:
        pre, post = int(row[1]), int(row[2])
        a, b = pre // k, pre % k
        c, d = post // k, post % k
        direct = (a == c) + (b == d)
        crossed = (a == d) + (b == c)
        if direct > crossed or a == b or c == d:
            ref[a, c] += 1.0
            ref[b, d] += 1.0
        elif crossed > direct:
            ref[a, d] += 1.0
            ref[b, c] += 1.0
        else:
            ref[a, c] += 0.5
            ref[b, d] += 0.5
            ref[a, d] += 0.5
            ref[b, c] += 0.5
    assert np.array_equal(got, ref)


@pytest.mark.method_unit("aj04")
def test_painting_both_posterior_matches_brute_force_path_enumeration():
    """painting_both (4.52 D06-36) returns the Boltzmann posterior pair marginals: on a tiny layout they equal an
    explicit enumeration of every ordered diploid path, with and without exact emission ties."""
    rng = np.random.default_rng(44510)
    k, samples, haps, bins = 3, 2, [4, 4], [2, 2]
    total = sum(bins)
    pairs = [(a, b) for a in range(k) for b in range(a, k)]
    ordered = [(a, b) for a in range(k) for b in range(k)]
    for tied in (False, True):
        lay = emissions.EmissionLayout(samples, haps, bins)
        if tied:
            lay.flat[:] = rng.choice([-1.0, 0.0, 1.0], size=lay.flat.shape)
        else:
            lay.flat[:] = rng.normal(-2.0, 3.0, size=lay.flat.shape)
        rows = np.array([[0, 1], [2, 3], [3, 0]], dtype=np.int64)  # founder x block -> block haplotype
        pen = emissions.as_penalties(0.7, lay.total_bins)
        post, post_rev, differs = objective.painting_both(lay, rows, pen, 64, lambda: 1)
        # One marginal tensor serves both tie conventions: a posterior has no traceback convention.
        assert post_rev is post and differs is False
        assert post.shape == (samples, total, len(pairs))
        for s in range(samples):
            # em[t, a, b]: emission of founders (a, b) in bin t; weight of a path = exp(sum of emissions) times
            # exp(-penalty) per homologue change (changing both homologues at one boundary pays twice).
            em = np.empty((total, k, k))
            t = 0
            for block, n_bins in enumerate(bins):
                for marker in range(n_bins):
                    for a in range(k):
                        for b in range(k):
                            em[t, a, b] = lay.block(block)[s, emissions.pair_index(rows[a, block], rows[b, block]), marker]
                    t += 1
            mass = np.zeros((total, k, k))
            for path in itertools.product(range(len(ordered)), repeat=total):
                log_w = 0.0
                for t, state in enumerate(path):
                    a, b = ordered[state]
                    log_w += em[t, a, b]
                    if t:
                        pa, pb = ordered[path[t - 1]]
                        log_w -= pen[t] * ((a != pa) + (b != pb))
                weight = math.exp(log_w)
                for t, state in enumerate(path):
                    mass[(t, *ordered[state])] += weight
            mass /= mass.sum(axis=(1, 2), keepdims=True)
            want = np.array([[mass[t, a, b] if a == b else mass[t, a, b] + mass[t, b, a] for a, b in pairs] for t in range(total)])
            # float32 output of a float64 recursion: 1e-5 absolute is far above its rounding, far below any marginal
            # difference that matters to proposal scoring.
            assert_allclose(post[s], want, rtol=1e-5, atol=1e-5)


@pytest.mark.method_unit("aj29")
def test_snapshot_excludes_count_step_memo_and_restores_cleanly():
    """PanelSearch._snapshot excludes CountStep._memo/_memo_context/_memo_bytes and restores cleanly."""
    blocks = tuple(
        _make_component([[0, 0, 0, 0], [1, 1, 1, 1]], [100 + 1000 * j + 10 * i for i in range(4)], start=j)
        for j in range(2)
    )
    gl = np.full((8, 8, 3), 0.09, dtype=np.float32)
    gl[:4, :, 0] = 2.82
    gl[4:, :, 2] = 2.82
    inputs = JoinInputs(blocks, gl, np.array([0, 4, 8], dtype=np.int64), np.arange(8, dtype=np.int64))
    paths = [(0, 0), (1, 0), (0, 1), (1, 1)]
    beam_list = [(p, 0.0) for p in paths]
    srch = join_search.PanelSearch(
        inputs,
        beam_list,
        lambda q, o: beam_list,
        config=JoinParameters(paths_per_endpoint=2, full_scores_per_kind=4),
        count_rule_config=CountRuleParameters(),
        founder_code=criterion.founder_code([2, 2]),
        genetic_map=ChromosomeGeneticMap("chr1"),
    )
    sc = srch._score([(0, 0)])
    srch.set_panel([(0, 0)], sc, float(sc.sum()))
    srch.counter.birth(srch.selected, paths, srch.panel_forwards(srch.selected), srch.baseline_scores)
    assert len(srch.counter._memo) > 0

    loop = join_search._Loop(quota=2, ladder_top=32, quota_backstop=128, largest_pool=4)
    snap = srch._snapshot(loop)
    assert "_memo" not in snap["count_step"]
    assert "_memo_context" not in snap["count_step"]
    assert "_memo_bytes" not in snap["count_step"]
    restored = pickle.loads(pickle.dumps(snap))

    srch2 = join_search.PanelSearch(
        inputs,
        beam_list,
        lambda q, o: beam_list,
        config=JoinParameters(paths_per_endpoint=2, full_scores_per_kind=4),
        count_rule_config=CountRuleParameters(),
        founder_code=criterion.founder_code([2, 2]),
        genetic_map=ChromosomeGeneticMap("chr1"),
    )
    srch2._restore(restored)
    # Subsequent birth call repopulates memo cleanly without KeyError.
    rec, _, _, _ = srch2.counter.birth(
        srch2.selected, paths, srch2.panel_forwards(srch2.selected), srch2.baseline_scores
    )
    assert "accepted" in rec


# ---------------------------------------------------------------------------
# A36-09, A16-10, A16-15: K=30 streaming equivalence, hybrid fallback & speed
# ---------------------------------------------------------------------------


@pytest.mark.method_unit("aj17")
def test_certify_k30_streaming_equivalence_and_segment_scaling():
    """Verify retired pair_segments.regions/choose_segments, pair_segment_dp parity, and J-EXACT K=30 splice scaling."""
    # 1. O(m K^4) pair_segments.regions and choose_segments are retired under J-EXACT.
    assert not hasattr(pair_segments, "regions")
    assert not hasattr(pair_segments, "choose_segments")

    # 2. Pruned pair_segment_dp matches exact pair_segment_dp(..., prune=False) under low and high penalty.
    rng = np.random.default_rng(44530)
    k_fb, m_fb = 8, 100
    lay_fb = emissions.EmissionLayout(1, [k_fb], [m_fb])
    lay_fb.flat[:] = rng.normal(0.0, 1.0, size=lay_fb.flat.shape)
    qa_fb = np.array([a for a in range(k_fb) for b in range(a + 1, k_fb)], dtype=np.int64)
    qb_fb = np.array([b for a in range(k_fb) for b in range(a + 1, k_fb)], dtype=np.int64)
    first_fb, second_fb = objective.pair_lists(np.ones(k_fb, np.bool_))
    em_fb = np.empty((m_fb, len(first_fb)))
    for z in range(len(first_fb)):
        em_fb[:, z] = lay_fb.block(0)[0, emissions.pair_index(first_fb[z], second_fb[z]), :]
    for pen_val in (2.0, 100.0):
        pen_fb = emissions.as_penalties(pen_val, m_fb)
        got, _, _, _ = pair_segments.pair_segment_dp(em_fb, first_fb, second_fb, qa_fb, qb_fb, pen_fb, True)
        ref, _, _, _ = pair_segments.pair_segment_dp(em_fb, first_fb, second_fb, qa_fb, qb_fb, pen_fb, False)
        assert_allclose(got, ref, **FLOAT_TOL)

    # 3. Heavy-tie K=12 structural_bounds: local/onesided == move_bounds, splice == splice_scores <= move_bounds.
    k_tie, s_tie, b_tie, bpb_tie = 12, 6, 5, 16
    lay_tie = emissions.EmissionLayout(s_tie, [k_tie + 1] * b_tie, [bpb_tie] * b_tie)
    lay_tie.flat[:] = rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0], size=lay_tie.flat.shape)
    rows_tie = np.asarray([rng.permutation(k_tie + 1)[:k_tie] for _ in range(b_tie)], dtype=np.int64).T.copy()
    pen_tie = emissions.as_penalties(1.0, lay_tie.total_bins)
    pf_tie = certify.PanelForwards(lay_tie, rows_tie, pen_tie, lay_tie.total_bins)
    offs_tie = np.ascontiguousarray(lay_tie.offsets[:-1], dtype=np.int64)
    mv, lo, hi, active, ml, os_t, sp_t = _structural_tables(rows_tie, [k_tie + 1] * b_tie)
    sb_tie = certify.structural_bounds(
        *lay_tie.arrays(),
        rows_tie,
        pen_tie,
        lay_tie.total_bins,
        pf_tie.forward,
        pf_tie.index,
        pf_tie.excluded,
        pf_tie.second,
        pf_tie.pairs,
        offs_tie,
        active,
        ml,
        os_t,
        sp_t,
        hi - lo,
    )
    sp_tie_ref = splice.splice_scores(lay_tie, rows_tie, pen_tie)
    sids_tie = np.arange(s_tie, dtype=np.int64)
    for idx in rng.choice(hi - lo, size=40, replace=False):
        m_idx = lo + int(idx)
        kind = int(mv.kind[m_idx])
        a, b = int(mv.first_removed[m_idx]), int(mv.second_removed[m_idx])
        n1, n2 = int(mv.first_new[m_idx]), int(mv.second_new[m_idx])
        nr = mv.new_paths[n1 : n1 + 1] if n2 < 0 else np.vstack([mv.new_paths[n1], mv.new_paths[n2]])
        ref = certify.move_bounds(
            *lay_tie.arrays(),
            rows_tie,
            pen_tie,
            lay_tie.total_bins,
            pf_tie.forward,
            pf_tie.index,
            pf_tie.excluded,
            pf_tie.second,
            pf_tie.pairs,
            np.ascontiguousarray(nr, dtype=np.int64),
            a,
            b,
            sids_tie,
        )
        if kind == join_moves.SPLICE:
            cut = int(mv.canonical[m_idx, 3])
            sp_ref = sp_tie_ref[:, cut - 1, splice.pair_column(k_tie, a, b)]
            assert_allclose(sb_tie[:, idx], sp_ref, **FLOAT_TOL)
            assert np.all(sb_tie[:, idx] <= ref + 2.5e-10 * (1.0 + np.abs(ref)))
        else:
            assert_allclose(sb_tie[:, idx], ref, **FLOAT_TOL)

    # 4. K=30, blocks=260, S=1 splice-only structural_bounds matches exact splice scores and <= move_bounds.
    k30, b_big = 30, 260
    lay_ov = emissions.EmissionLayout(1, [k30] * b_big, [1] * b_big)
    lay_ov.flat[:] = rng.normal(-3.0, 0.5, size=lay_ov.flat.shape)
    rows_ov = np.broadcast_to(np.arange(k30, dtype=np.int64)[:, None], (k30, b_big)).copy()
    for blk_idx in range(b_big):
        f1 = (blk_idx // 2) % 12
        f2 = (f1 + 1) % 12
        lay_ov.block(blk_idx)[0, emissions.pair_index(f1, f2), 0] = 10.0
    pen_ov = emissions.as_penalties(1.0, b_big)
    pf_ov = certify.PanelForwards(lay_ov, rows_ov, pen_ov, b_big)
    n_cov_actual = int(np.count_nonzero(pf_ov.index[0] >= 0))
    assert n_cov_actual >= 8
    offs_ov = np.ascontiguousarray(lay_ov.offsets[:-1], dtype=np.int64)
    sp_ov = np.full((k30, k30, b_big), -1, dtype=np.int64)
    cols_ov = []
    col_id = 0
    for f in range(12):
        for g in range(f + 1, 12):
            sp_ov[f, g, 130] = col_id
            cols_ov.append((col_id, f, g, 130))
            col_id += 1
    sb_ov = certify.structural_bounds(
        *lay_ov.arrays(),
        rows_ov,
        pen_ov,
        b_big,
        pf_ov.forward,
        pf_ov.index,
        pf_ov.excluded,
        pf_ov.second,
        pf_ov.pairs,
        offs_ov,
        np.zeros(k30, dtype=np.bool_),
        np.zeros((0, 4), dtype=np.int64),
        np.full((k30, k30, b_big), -1, dtype=np.int64),
        sp_ov,
        col_id,
    )
    sp_ov_ref = splice.splice_scores(lay_ov, rows_ov, pen_ov)
    for c_id, f, g, pos in cols_ov[::3]:
        p1 = np.concatenate([rows_ov[f, :pos], rows_ov[g, pos:]])
        p2 = np.concatenate([rows_ov[g, :pos], rows_ov[f, pos:]])
        ref = certify.move_bounds(
            *lay_ov.arrays(),
            rows_ov,
            pen_ov,
            b_big,
            pf_ov.forward,
            pf_ov.index,
            pf_ov.excluded,
            pf_ov.second,
            pf_ov.pairs,
            np.ascontiguousarray(np.vstack([p1, p2]), dtype=np.int64),
            f,
            g,
            np.array([0], dtype=np.int64),
        )
        assert_allclose(sb_ov[0, c_id], sp_ov_ref[0, pos - 1, splice.pair_column(k30, f, g)], **FLOAT_TOL)
        assert sb_ov[0, c_id] <= ref[0] + 2.5e-10 * (1.0 + abs(ref[0]))

    # 5. K=30, B=60, m=3000 exact splice_totals completes rapidly (O(m K^2 + B K^3), O(B K^2) RAM).
    lay_k30 = emissions.EmissionLayout(1, [k30] * 60, [50] * 60)
    lay_k30.flat[:] = rng.normal(0.0, 1.0, size=lay_k30.flat.shape)
    rows_k30 = np.broadcast_to(np.arange(k30, dtype=np.int64)[:, None], (k30, 60)).copy()
    pen_k30 = emissions.as_penalties(2.0, 3000)
    # Warm-up call before timing so cold Numba compilation is excluded.
    splice.splice_totals(lay_k30, rows_k30, pen_k30)
    t0 = time.perf_counter()
    vals30 = splice.splice_totals(lay_k30, rows_k30, pen_k30)
    elapsed = time.perf_counter() - t0
    assert vals30.shape == (59, 435)
    assert np.all(np.isfinite(vals30))
    assert elapsed < 3.0
