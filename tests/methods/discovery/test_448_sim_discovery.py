"""Focused checks for deletion, batched fits, omission status and tied discovery moves."""

import numpy as np
import pytest

from haplotype_reconstruction.science.discovery.fixed_k.assign import assign, death_drop_costs, pair_indices
from haplotype_reconstruction.science.discovery.fixed_k.fit import _batch_chunk_slots, prepare_workspace
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters


@pytest.mark.parametrize("k", [25, 30])
def test_deleting_a_perfect_mosaic_requires_its_own_certificate(k):
    # One observed sample, two 100-site plateaux. The unobserved tail distinguishes the other founders.
    rows = np.zeros((k, 205), dtype=np.int64)
    rows[0, 100:200] = 1
    rows[1::2, :200] = 1
    rows[:, 200:] = (np.arange(k)[:, None] >> np.arange(5)) & 1
    observed = np.arange(205)[None, :] < 200
    gl = np.full((1, 205, 3), 0.005)
    gl[0, np.arange(200), 2 * rows[0, :200]] = 0.99
    gl[~observed] = 1 / 3
    gaps = np.zeros(204)
    gaps[99] = 0.001
    ws = prepare_workspace(
        gl, observed, FixedKModelParameters(), bin_reset=0.001, intervals=gaps, unknown_copy_mass=1 / 200
    )
    assert ws.n_bins == 2
    got = death_drop_costs(ws, rows)
    no_switch = -200 * np.log(0.99)
    min_pen = ws.edge_penalties(k - 1)[0]
    switch = no_switch + 2 * min_pen
    unknown = -200 * np.log(0.25 * 0.99 + 0.75 * 0.005) + 2 * ws.unknown_entry(k - 1)
    # v4.53.0 D04-15: death_drop_costs computes exact switching-Viterbi NLL for all K single-row deletions,
    # matching assign(ws, rows[1:])[1] exactly without the approximate midpoint surrogate.
    np.testing.assert_allclose(assign(ws, rows[1:])[1], switch, rtol=1e-9, atol=1e-10)
    assert switch < unknown
    np.testing.assert_allclose(got[0], switch, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(got[1:], no_switch, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("k", [2, 12, 30])
def test_shared_pairs_use_the_same_patterns_as_individual_assignments(k, rng):
    # Include reversed row order, repeats inside one panel and entirely unrelated panels.
    from haplotype_reconstruction.science.discovery.fixed_k.assign import chunk_patterns

    batch = rng.integers(0, 2, size=(5, k, 101), dtype=np.int64)
    batch[1] = batch[0, ::-1]
    batch[2, 0] = batch[2, 1]
    gl = rng.dirichlet([1, 1, 1], size=(8, 101))
    observed = np.ones(gl.shape[:2], dtype=bool)
    gaps = np.zeros(100)
    gaps[40] = 0.001
    ws = prepare_workspace(gl, observed, FixedKModelParameters(), bin_reset=0.001, intervals=gaps)
    first, second = pair_indices(k)
    rows, pairs = _batch_chunk_slots(ws, batch, first, second)
    for panel, row_slots, pair_slots in zip(batch, rows, pairs, strict=True):
        row, pair = chunk_patterns(panel, first, second, ws.chunk_starts, ws.chunk_stops)
        np.testing.assert_array_equal(row_slots, ws.patterns.slots(row).T)
        np.testing.assert_array_equal(pair_slots, ws.patterns.slots(pair).T)


def test_lifted_diameter_is_a_bound_on_anchors_only():
    from haplotype_reconstruction.science.discovery.landmarks import residual_groups
    from haplotype_reconstruction.science.discovery.parameters import ResidualBirthParameters

    calls = np.zeros((258, 200), dtype=np.int8)
    calls[1, :20] = 1
    # Each other row has ten ones on the right, with two families of distinct cyclic patterns.
    offsets = np.arange(256)[:, None]
    steps = np.where(offsets < 180, 1, 7)
    calls[2 + offsets, 20 + (offsets + steps * np.arange(10)) % 180] = 1
    cfg = ResidualBirthParameters()
    groups, overflow, stats = residual_groups(calls, cfg.landmark_budget, 20, cfg)
    assert stats["anchors"] == 2 and overflow
    # v4.53.0 D04-03: diameter-respecting lifting keeps calls[2..257] (distance 0.15 > 0.10 from anchor 1)
    # out of the {0, 1} clique while emitting the tight anchor-0 core group {0, 2..257} (distance 0.05 <= 0.10).
    group_sets = [set(g) for g in groups]
    assert {0, 1} in group_sets
    assert ({0} | set(range(2, 258))) in group_sets
    assert set(range(258)) not in group_sets
    assert np.count_nonzero(calls[0] != calls[1]) == 20
    assert np.count_nonzero(calls[1] != calls[2]) == 30


def test_tied_parent_keys_are_excluded_before_replacement_budget():
    from haplotype_reconstruction.science.discovery import moves, panel
    from haplotype_reconstruction.science.discovery.fixed_k.fit import fit_starts
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters

    rows = np.eye(3, 8, dtype=np.int64)
    gl = np.broadcast_to([0.005, 0.99, 0.005], (4, 8, 3)).copy()
    ws = prepare_workspace(gl, np.ones((4, 8), bool), FixedKModelParameters(), bin_reset=0.001)

    def fitted(h):
        return panel.canonical_solution(fit_starts(ws, [panel.unique_rows(h)], 0)[0], ws)

    first, second = fitted(rows[[0, 1]]), fitted(rows[[0, 2]])
    birth, novel = fitted(rows), fitted(rows[[1, 2]])
    for x, y in ((first, second), (second, first)):
        result, omitted = moves.replacements(ws, x, (birth,), DiscoveryParameters(), limit=1, peers=(y,))
        assert omitted == 0
        assert novel.key in {child.key for child in result}
        assert all(child.key not in {x.key, y.key} for child in result)


def test_initial_seed_overflow_respects_tie_convention():
    from haplotype_reconstruction.science.discovery import moves
    from haplotype_reconstruction.science.discovery.panel import whole_class_cut

    rows = np.eye(18, dtype=np.int64)
    gl = np.full((18, 18, 3), 0.005)
    np.put_along_axis(gl, (rows * 2)[:, :, None], 0.99, axis=2)

    def admitted(reverse, keep=()):
        seeds = moves._dosage_seeds(gl, np.arange(18), reverse=reverse, keep=keep)
        accepted, cut = whole_class_cut(seeds, [0] * len(seeds), 8)
        assert cut and len(accepted) == 16
        return np.argmax(accepted, axis=1)

    np.testing.assert_array_equal(admitted(False), np.arange(17, 1, -1))
    np.testing.assert_array_equal(admitted(True), np.arange(16))
    np.testing.assert_array_equal(admitted(True, ("all",)), admitted(False))


def test_ordinary_deaths_report_collapsed_descendants(monkeypatch):
    from haplotype_reconstruction.science.discovery import moves, panel
    from haplotype_reconstruction.science.discovery.fixed_k import fit
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters

    # A controlled fit family duplicates one more row per refit. Exercise the real
    # recursive collapse, screening, and the caller's search-limit propagation.
    rows = np.eye(8, 10, dtype=np.int64)
    gl = np.broadcast_to([0.99, 0.005, 0.005], (4, 10, 3)).copy()
    cfg = DiscoveryParameters()
    ws = prepare_workspace(gl, np.ones((4, 10), bool), cfg.model, bin_reset=0.001)
    parent = panel.canonical_solution(fit.fit_starts(ws, [rows], 0)[0], ws)

    def collapse(_ws, starts, it, with_initial=False):
        fitted = []
        for start in starts:
            end = start.copy()
            end[-1] = end[0]
            initial, final = fit.fit_starts(ws, [start, end], 0)
            fitted.append((initial, (final,)) if with_initial else (final,))
        return fitted

    monkeypatch.setattr(fit, "fit_families", collapse)
    monkeypatch.setattr(moves, "gauge_cut_family", lambda *args: ())
    result = moves.ordinary_moves(ws, parent, gl, None, 8, moves.MaximumCuts(4), cfg)
    assert "fit_panels_collapse_budget" in result.limits
    assert any(row["cause"] == "fit_panels_collapse_budget" and row["count"] > 0 for row in result.omissions)


def test_padded_discovery_span_prices_pending_arrays():
    from haplotype_reconstruction.science.discovery.blocks import partition_blocks
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
    from haplotype_reconstruction.science.discovery.run import BlockEvidence
    from haplotype_reconstruction.stages.discovery.tasks import _chunk_bytes, block_task_bytes

    n = 20_000
    cfg = DiscoveryParameters()
    positions = np.arange(1, n + 1)
    kept = np.abs(positions - 10_000.5) < 2
    spans = partition_blocks(positions, np.zeros(n), np.ones(n), kept, cfg.blocks)
    np.testing.assert_array_equal(spans, [[0, n]])
    gl = np.full((4, n, 3), 1 / 3)
    block = BlockEvidence(0, 0, positions, kept, gl, np.ones((4, n), dtype=bool))
    estimate = block_task_bytes(block, cfg, founders=30)
    assert _chunk_bytes((block, block), cfg, 30, 1) >= estimate + n * (13 * 30 + 9)


def test_display_convention_cannot_choose_another_contig_copy_prior():
    from haplotype_reconstruction.science.discovery.panel import FixedKSolution, panel_key
    from haplotype_reconstruction.science.discovery.parameters import DiscoveryParameters
    from haplotype_reconstruction.science.discovery.release import materialise
    from haplotype_reconstruction.science.discovery.search import BlockSearch, SearchSummary

    gl = np.broadcast_to([0.998, 0.001, 0.001], (4, 3, 3)).copy()
    observed = np.ones((4, 3), bool)
    summary = SearchSummary(
        k_values=np.array([1], np.int16), k_log_scores=np.array([-4.0]), natural_k_ceiling=4,
        expansions=2, data_starts=2, exact_scores=2, exact_score_cache_hits=0, residual_calls=1, residual_rows=0,
        limits=(), heuristic_gauge_cuts=False, stop_reason="generated_neighbourhood_local_optimum", certified=True,
        ambiguous=True, tied_alternatives=1,
    )

    def solution(value):
        h = np.full((1, 3), value, np.int64)
        pairs = np.zeros((4, 2), np.int64)
        pairs[0, 1] = value
        return FixedKSolution(h, pairs, np.ones(4), pairs.sum(axis=1), 0, 4., False, panel_key(h))

    a, b = solution(0), solution(1)
    for first, other in ((a, b), (b, a)):
        block = materialise(
            0, 0, np.arange(1, 4), np.ones(3, bool), gl, observed, BlockSearch(first, summary, (other,)),
            DiscoveryParameters(),
        )
        np.testing.assert_array_equal(block.latent, first.haplotypes)
        # Smooth mean over the tied winning class (D04-21), invariant to display convention order.
        np.testing.assert_allclose(block.unknown_copies, 0.5, rtol=1e-9, atol=1e-10)
