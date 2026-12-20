"""The painting-only depth cache must preserve the ordinary offset posterior and transition law."""

from dataclasses import replace

import numpy as np
import pytest

from haplotype_reconstruction.science.painting.parameters import ReadStateParameters
from haplotype_reconstruction.science.shared import reads


def _compare(cache, covering, depth, gaps, survival, minor, params, budget, adaptive=False):
    p = replace(params, offsets=8) if adaptive else params
    width = reads.table_depth(depth, minor, p)
    old = reads.build_tables(gaps, survival, covering, width, minor, p)
    new = cache.build(gaps, survival, covering, width, minor, p, cache_bytes=budget, map_work=map)
    assert cache.nbytes <= budget

    def law(tables):
        if adaptive:
            return reads.adaptive_offset_operators(depth, covering, survival.loss, tables, params)
        return reads.offset_operators_fast(depth, covering, survival.loss, tables)

    posterior, matrices, counts = law(old)
    actual, transitions, held_counts = law(new)
    np.testing.assert_array_equal(counts, held_counts)
    # Independent split sums and the conservation formula can round differently.
    np.testing.assert_allclose(actual, posterior, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(transitions, matrices, rtol=1e-9, atol=1e-10)
    assert np.min(transitions) >= 0.
    return new


@pytest.mark.parametrize('minor', [0, 1, 2, 3])
@pytest.mark.parametrize('adaptive', [False, True])
def test_reachable_depth_cells_match_split_sums(minor, adaptive):
    params = ReadStateParameters(offsets=3)
    survival = replace(reads.no_survival(params), carry_bp=30_000., status='fitted', loss=.12)
    gaps = np.array([0, 1, 7, 10, 2, 1, 5000, 3, 1000, 120000])
    coverage = np.array([1.25, 2.75, 1.25])
    counts = np.array([
        [0, 1, 3, 0, 2, 1, 2, 0, 1, 4],
        [7, 6, 8, 5, 8, 4, 0, 6, 4, 6],
        [1, 0, 4, 3, 3, 3, 6, 2, 5, 0],
    ])
    cache = reads.DepthCache(coverage, params)
    budget = 24 << 20
    first = _compare(cache, coverage, counts, gaps, survival, minor, params, budget, adaptive)
    assert first._resident is not None
    # Reachable cells alone are initialized. The next batch has the same grid,
    # different sample order and additional depth transitions in those same slots.
    slots = first._resident
    initialized = np.count_nonzero(slots.flags == 2)
    assert 0 < initialized < slots.flags.size
    second = _compare(cache, coverage[::-1], counts[::-1, ::-1].copy(), gaps, survival, minor, params, budget, adaptive)
    assert second._resident is slots
    assert np.count_nonzero(slots.flags == 2) > initialized


def test_eviction_geometry_change_and_tight_budget_keep_depth_laws():
    params = ReadStateParameters(offsets=3)
    coverage = np.array([1., 2., 3., 4.])
    gaps = np.array([0, 5, 15, 25, 40, 1])
    survival = replace(reads.no_survival(params), carry_bp=180., status='fitted', loss=.02)
    cache = reads.DepthCache(coverage, params)
    counts = np.array([[1, 3, 2, 1, 2, 3], [6, 8, 7, 4, 3, 2]])
    first = _compare(cache, coverage[:2], counts, gaps, survival, 1, params, 4 << 20)
    assert first._resident is not None
    # The same two slots must be usable on a new set of physical depths.
    budget = cache.nbytes
    first = _compare(cache, coverage[:2], counts, gaps, survival, 1, params, budget * 3 // 4)
    assert first._resident is not None and len(first._resident.means) < len(coverage)
    second = _compare(cache, coverage[2:], counts, gaps, survival, 1, params, budget * 3 // 4)
    assert first._resident is second._resident
    _compare(cache, coverage[:2], counts, gaps[::-1], reads.no_survival(params), 1, params, budget)
    counts[0, 1] = 2_000_000
    small = _compare(cache, coverage[:2], counts, gaps, survival, 1, params, 1, adaptive=True)
    assert small._resident is None and cache.nbytes == 0


@pytest.mark.parametrize('minor', [0, 1, 2, 3])
def test_zero_loss_observed_edges_match_full_offset_chain(minor):
    # Zero to extreme depth at a zero gap exercises the ordinary log fallback,
    # the depth clamp, and class rows with no possible source split.
    params = ReadStateParameters(offsets=3)
    survival = replace(reads.no_survival(params), carry_bp=100_000., status='fitted')
    coverage = np.array([0.05, 2.5])
    gaps = np.array([0, 4, 1, 0, 0, 1, 150, 4, 70_000])
    depth = np.array([[0, 1, 0, 2_000_000, 0, 1, 3, 2, 6], [4, 5, 0, 55, 1, 2, 3, 0, 0]])
    nmax = reads.table_depth(depth, minor, params)
    cache = reads.DepthCache(coverage, params)
    tables = cache.build(gaps, survival, coverage, nmax, minor, params, cache_bytes=64 << 20, map_work=map)
    post, transitions, counts = reads.observed_depth_operators(depth, tables)
    # Only the transitions at observed depth (at most 2 bracketing survival bins per gap, D03-16) should be materialised.
    assert np.count_nonzero(tables._resident.flags) <= 2 * len(coverage) * (len(gaps) - 1)
    full, reference, depths = reads.offset_operators_fast(depth, coverage, 0., tables)
    assert post.shape == (len(gaps), len(coverage), 1)
    np.testing.assert_array_equal(counts, depths[:, :, :1])
    # The full contraction normalises conditional rows again, allowing last-bit drift.
    np.testing.assert_allclose(post, full[:, :, :1], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(transitions, reference, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(transitions.sum(axis=-1), 1., rtol=1e-9, atol=1e-10)
