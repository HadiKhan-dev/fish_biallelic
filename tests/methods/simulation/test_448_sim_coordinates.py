"""Simulation coordinate kernels against direct references on identical draws."""

import numpy as np

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.kernels import ro_view
from haplotype_reconstruction.simulation import reads, sites
from haplotype_reconstruction.simulation.haplotypes import Mosaic, source_at, transmit
from haplotype_reconstruction.simulation.structure import _LayoutIndex


def test_repeated_cuts_at_endpoints_and_inherited_mutation_cancellation():
    positions = np.arange(1, 31)
    parent = [Mosaic([1, 10, 21], [0, 1, 2], [7, 8, 9], [0, 9, 12, 21, 29]),
              Mosaic([1, 11, 20], [3, 4, 5], [11, 12, 13], [0, 11, 12, 24, 29])]
    cuts, extra = [1, 10, 10, 12, 21, 30], [29, 21, 0, 15]
    result = transmit(parent, 0, cuts, extra, positions)
    owner = np.searchsorted(cuts, positions, side="right") % 2
    expected = np.empty(len(positions), np.int64)
    changed = set(extra)
    for h, parent_h in enumerate(parent):
        expected[owner == h] = parent_h.source[np.searchsorted(parent_h.starts, positions[owner == h], side="right") - 1]
        changed ^= {i for i in parent_h.flips if owner[i] == h}
    np.testing.assert_array_equal(source_at(result, positions), expected)
    np.testing.assert_array_equal(result.flips, sorted(changed))


def test_window_endpoint_index_clusters_gaps_terminal_and_unordered(rng):
    x = np.r_[np.arange(1, 5078), np.arange(99991, 100105)]
    grid = reads._window_grid(x, -499, 100604, 500)
    np.testing.assert_array_equal(grid[2], np.searchsorted(x, np.r_[grid[0], 100105]))
    queries = np.r_[rng.integers(-1000, 101000, 10000), grid[0], x[-1], x[-1] + 1]
    np.testing.assert_array_equal(reads._read_columns(x, queries, grid), np.searchsorted(x, queries))


def test_batch_cursor_resumes_mid_window_and_skips_zero_windows():
    counts = np.array([0, 0, 17, 0, 3, 8, 0, 0, 1])
    ends = counts.cumsum()
    all_windows = np.repeat(np.arange(len(counts)), counts)
    cursor = 0
    for a in range(0, int(ends[-1]), 5):
        m = min(5, int(ends[-1]) - a)
        lo, batch = reads._batch_window_counts(counts, ends, a, m, cursor)
        cursor = lo + len(batch) - 1
        np.testing.assert_array_equal(np.repeat(np.arange(lo, cursor + 1), batch), all_windows[a:a + m])


def test_chimera_weight_index_matches_right_cdf_on_plateaus_and_tails(rng):
    local = rng.lognormal(0, 2, size=4096)
    local[:100] = local[1500:3000] = local[-50:] = 0
    weights = np.cumsum(local)
    draws = np.r_[weights, weights[-1] * rng.random(5000), np.nextafter(weights, -np.inf)]
    tree = reads._weight_splits(ro_view(weights.view(np.int64)))
    offsets = np.searchsorted(weights, np.linspace(0.0, weights[-1], len(weights) + 1), side="right")
    w = reads._weighted_windows(ro_view(weights), ro_view(tree), ro_view(offsets), ro_view(draws))
    np.testing.assert_array_equal(w, np.searchsorted(weights, draws, side="right"))
    windows = dict(edges=np.arange(len(local)), widths=np.ones(len(local), np.int64), local=local)
    g, reference = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(3):
        starts, envelopes = reads._place_reads(g, 500, 0, len(local), windows)
        want = np.searchsorted(weights, reference.random(500) * weights[-1], side="right")
        reference.random(500)
        np.testing.assert_array_equal(starts, want)
        # An unchanged lookup into the input values.
        np.testing.assert_array_equal(envelopes, local[want])


def test_plateau_cascade_matches_all_bases_exclusions_and_mask_edges(rng):
    extent = (1, 302)
    bp = np.array([1, 26, 33, 39, 49, 201, 302])
    cm = ChromosomeGeneticMap("c", positions_bp=np.array([1, 26, 49, 302]), map_cm=np.array([0., 1., 1., 3.]))
    x = sites.relative_morgans(extent, cm, bp)
    weights = np.array([0., 1., 3., 4., 0., 2., 8.])
    excluded = np.array([24, 30, 31, 47, 200, 258])
    profile = sites.realise_profile(extent, sites.Profile("cascade", masked_fraction=.2, masked_mean_bp=3), rng)
    starts, counts, values = sites._exact_runs(extent, cm, *extent, x, weights, profile, excluded, bp)
    y = np.concatenate([np.arange(a, a + c) for a, c in zip(starts, counts, strict=True)])
    grid = np.arange(1, 303)
    expected = weights[np.searchsorted(bp, grid, side="right") - 1] * sites.profile_values(profile, grid)
    expected[excluded - 1] = 0
    np.testing.assert_array_equal(y, grid[expected > 0])
    # The two ways of evaluating profile weights can round differently.
    np.testing.assert_allclose(np.repeat(values, counts), expected[expected > 0], rtol=1e-9, atol=1e-10)


def test_residual_clock_chunks_match_full_race_including_run_boundaries(monkeypatch):
    monkeypatch.setattr(sites, "SITE_CHUNK_BP", 7)
    starts, counts = np.array([1, 9, 35, 60]), np.array([7, 25, 2, 6])
    weights = np.array([.2, 1.3, .1, 4.5])
    y = np.concatenate([np.arange(a, a + c) for a, c in zip(starts, counts, strict=True)])
    for need in (2, 6, 8, 20):
        got = sites._remaining_clocks(starts, counts, weights, need, np.random.default_rng(4))
        clocks = np.random.default_rng(4).exponential(size=len(y)) / np.repeat(weights, counts)
        np.testing.assert_array_equal(np.sort(got), np.sort(y[np.argsort(clocks)[:need]]))


def test_sparse_breakpoint_predecessors_across_bytes_and_touching_intervals(rng):
    index = _LayoutIndex()
    points = [0, 1, 255, 256, 2**31 - 1, 2**53 + 1, 2**62, *rng.integers(2, 2**63 - 1, size=100)]
    for x in points:
        index.add(x)
    ordered = sorted(points)
    for x in points:
        for y in [int(x) - 1, int(x), int(x) + 1]:
            assert index.before(y) == max((p for p in ordered if p < y), default=-1)
    intervals = _LayoutIndex()
    intervals.add(2, 8)
    intervals.add(10, 21)
    assert intervals.overlaps(3, 5)
    assert intervals.overlaps(1, 21)
    assert not intervals.overlaps(8, 10)
