"""Join emissions and exact likelihood versus its traceback and secondary prior."""

import itertools
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.assembly import JoinInputs
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.science.assembly.join.emissions import (
    EmissionLayout,
    JoinBinning,
    as_penalties,
    binned_emissions,
)
from haplotype_reconstruction.science.assembly.join.objective import minimum_switches, painting, panel_scores
from tests.methods.assembly_aj._builders import random_layout, viterbi


def component(calls, positions, *, rows=None, offsets=(0,), kept=None, start=0):
    calls = np.asarray(calls, dtype=np.int8)
    if rows is None:
        rows = np.arange(calls.shape[0], dtype=np.int32)[:, None]
    return ComponentPanel(
        index=start,
        start=start,
        stop=start + len(offsets),
        positions=np.asarray(positions, dtype=np.int64),
        released=np.where(calls >= 0, calls, 0),
        inference=calls,
        kept=np.ones(calls.shape[1], dtype=bool) if kept is None else np.asarray(kept, dtype=bool),
        alt_probability=np.where(calls >= 0, calls, 0.5),
        support=np.ones(calls.shape, dtype=np.float64),
        atomic_offsets=np.asarray(offsets, dtype=np.int64),
        atomic_site_starts=np.asarray(offsets, dtype=np.int64),
        rows=np.asarray(rows, dtype=np.int32),
    )


@pytest.mark.method_unit("aj01")
def test_join_bins_sum_robust_site_terms_and_use_prefill_calls():
    first = component(
        [[0, 0, 1, -1, -1], [1, 1, 1, -1, -1], [1, 1, 0, -1, 1]],
        [10, 20, 30, 42, 60],
        rows=[[0, 0], [1, 0], [2, 1]],
        offsets=(0, 3),
        kept=[True, False, True, True, True],
    )
    second = component([[0, 1, 0], [1, 0, 1]], [70, 85, 90], start=2)
    gl = np.array(
        [
            [[0.03, 1.85, 1.12], [0.2, 0.7, 2.1], [2.2, 0.6, 0.2], [0.4, 2.1, 0.5],
             [0.35, 2.3, 0.35], [1, 1, 1], [0.3, 2.0, 0.7], [2.1, 0.7, 0.2]],
            [[2.4, 0.4, 0.2], [0.5, 2.3, 0.2], [0.2, 2.4, 0.4], [2.5, 0.3, 0.2],
             [2.2, 0.6, 0.2], [0.6, 2.2, 0.2], [1, 1, 1], [0.3, 1.1, 1.6]],
        ],
        dtype=np.float32,
    )
    inputs = JoinInputs((first, second), gl, np.array([0, 5, 8]), np.arange(2, dtype=np.int64))
    binning = JoinBinning(
        site_bins=(np.array([0, 0, 1, 1, 2], dtype=np.int64), np.array([0, 0, 1], dtype=np.int64)),
        bin_counts=(3, 2),
        bin_morgans=np.zeros(5, dtype=np.float64),
        span_morgans=0.0,
    )
    layout = binned_emissions(inputs, binning)
    assert_array_equal(layout.bins, [3, 2])
    assert_array_equal(layout.offsets, [0, 3, 5])
    assert_array_equal(layout.start, [0, 36])
    floor = math.log(3.0) - 2.0
    for j, block in enumerate(inputs.blocks):
        expected = np.zeros_like(layout.block(j))
        states = [(a, b) for b in range(block.founders) for a in range(b + 1)]
        likelihoods = inputs.block_gl(j).astype(np.float64)
        for p, (a, b) in enumerate(states):
            for i, (aa, bb) in enumerate(zip(block.inference[a], block.inference[b], strict=True)):
                if not block.kept[i] or not np.any(block.inference[:, i] >= 0):
                    continue
                if aa >= 0 and bb >= 0:
                    law = np.eye(3)[aa + bb]
                elif max(aa, bb) >= 0:
                    law = 0.5 * (np.eye(3)[max(aa, bb)] + np.eye(3)[max(aa, bb) + 1])
                elif block.source_rows[a, i] == block.source_rows[b, i]:
                    law = [0.5, 0.0, 0.5]
                else:
                    law = [0.25, 0.5, 0.25]
                expected[:, p, i // 2] += np.maximum(np.log(likelihoods[:, i] @ law), floor)
        # The inputs are float32 and a predictive mixture is formed before taking float64 logs.
        assert_allclose(layout.block(j), expected, rtol=0.0, atol=4e-7)


@pytest.mark.method_unit("aj02")
@pytest.mark.parametrize("penalty", [0.0, 1.7, 5.3])
def test_exact_join_scores_match_pair_dp_for_reordered_samples(penalty):
    layout = random_layout(np.random.default_rng(2831), 9, [4, 4, 3], [2, 1, 3])
    rows = np.array([[1, 3, 0], [3, 2, 2], [0, 0, 1]], dtype=np.int64)
    expected = viterbi(layout, rows, penalty)
    # A few float64 recurrences allow 1e-11 nats for reduction and arithmetic rounding.
    assert_allclose(panel_scores(layout, rows, penalty), expected, rtol=0.0, atol=1e-10)
    assert_allclose(panel_scores(layout, rows[::-1], penalty, [8, 0, 3]), expected[[8, 0, 3]], rtol=0.0, atol=1e-10)


@pytest.mark.method_unit("aj02")
def test_switch_penalty_is_the_path_strength_of_the_view_times_the_copying_cost_times_the_batch_length_factor():
    from types import SimpleNamespace

    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
    from haplotype_reconstruction.science.assembly.join.emissions import (
        base_switch_penalties,
        length_factor,
        morgan_join_bins,
        switch_penalties,
    )
    from haplotype_reconstruction.science.assembly.parameters import ASSEMBLY_PATH_DIVISOR
    from haplotype_reconstruction.science.shared.parameters import COPYING_RATE, PATH_DIVISOR

    genetic_map = ChromosomeGeneticMap("test", default_rate_cm_per_mb=5.0)

    def blocks(count, founders=6, spacing=500):
        # 200-site blocks; at 5 cM/Mb = 5e-8 M/bp, spacing=500 bp gives 0.005 M (0.5 cM) per block
        return tuple(
            SimpleNamespace(positions=np.arange(b * 200, (b + 1) * 200, dtype=np.int64) * spacing, founders=founders)
            for b in range(count)
        )

    def expected_edge(dm, founders, strength=ASSEMBLY_PATH_DIVISOR):
        rho = 1.0 - math.exp(-COPYING_RATE * dm)
        return strength * (math.log(1.0 - rho * (1.0 - 1.0 / founders)) - math.log(rho / founders))

    # 1e-9 relative: closed-form logs of float64 values, far above rounding.
    tol = dict(rtol=1e-9, atol=1e-10)
    short = blocks(2)  # span ~0.01 M <= 0.015 M -> length_factor == 1.0
    binning_short = morgan_join_bins(short, genetic_map, max_bin_morgans=0.0005)
    base_short = base_switch_penalties(short, binning_short.bin_morgans, True)
    scaled_short = switch_penalties(short, binning_short, True)
    assert base_short[0] == 0.0 and scaled_short[0] == 0.0
    diffs_short = np.diff(binning_short.bin_morgans)
    expected_short = np.array([0.0] + [expected_edge(float(dm), 6) for dm in diffs_short])
    assert_allclose(base_short, expected_short, **tol)
    assert_allclose(scaled_short, expected_short, **tol)

    # Continuous Morgan batch-length factor: flat 1.0 up to 0.015 M, then sqrt(span / 0.015).
    assert length_factor(0.0) == 1.0
    assert length_factor(0.015) == 1.0  # exact 1.0 by construction at reference_morgans
    assert_allclose(length_factor(0.06), 2.0, **tol)
    assert_allclose(length_factor(0.03), math.sqrt(2.0), **tol)

    # A longer dense batch (span ~0.06 M = 4 * 0.015 M, >= 8,000 sites so L_M / 0.015 governs)
    # scales per-edge base penalties by ~2.0.
    dense_long = tuple(
        SimpleNamespace(positions=np.arange(b * 800, (b + 1) * 800, dtype=np.int64) * 125, founders=6)
        for b in range(12)
    )
    binning_long = morgan_join_bins(dense_long, genetic_map, max_bin_morgans=0.0005)
    assert binning_long.total_sites == 9600
    base_long = base_switch_penalties(dense_long, binning_long.bin_morgans, True)
    scaled_long = switch_penalties(dense_long, binning_long, True)
    expected_lf = math.sqrt(binning_long.span_morgans / 0.015)
    assert_allclose(scaled_long, base_long * expected_lf, **tol)

    # A sparse batch (< 2,000 sites over the same 0.06 M span) stays at length_factor == 1.0.
    sparse_long = tuple(
        SimpleNamespace(positions=np.arange(b * 100, (b + 1) * 100, dtype=np.int64) * 1000, founders=6)
        for b in range(12)
    )
    binning_sparse = morgan_join_bins(sparse_long, genetic_map, max_bin_morgans=0.0005)
    assert binning_sparse.total_sites == 1200
    base_sparse = base_switch_penalties(sparse_long, binning_sparse.bin_morgans, True)
    assert_allclose(switch_penalties(sparse_long, binning_sparse, True), base_sparse, **tol)

    # Wider Morgan bins are further apart, so a reset is likelier and a change cheaper; more founders make it dearer.
    coarse = morgan_join_bins(short, genetic_map, max_bin_morgans=0.002)
    assert np.median(switch_penalties(short, coarse, True)[1:]) < np.median(scaled_short[1:])
    k30 = blocks(2, founders=30)
    expected_k30 = np.array([0.0] + [expected_edge(float(dm), 30) for dm in diffs_short])
    assert_allclose(switch_penalties(k30, binning_short, True), expected_k30, **tol)
    # Components with different founder counts use the largest.
    mixed = (*blocks(1, founders=4), SimpleNamespace(positions=np.arange(200, 400, dtype=np.int64) * 500, founders=9))
    expected_mixed = np.array([0.0] + [expected_edge(float(dm), 9) for dm in diffs_short])
    assert_allclose(switch_penalties(mixed, binning_short, True), expected_mixed, **tol)
    # Uncorrected evidence multiplies by PATH_DIVISOR instead of ASSEMBLY_PATH_DIVISOR.
    expected_uncorr = np.array([0.0] + [expected_edge(float(dm), 6, PATH_DIVISOR) for dm in diffs_short])
    assert_allclose(switch_penalties(short, binning_short, False), expected_uncorr, **tol)
    assert_allclose(base_switch_penalties(short, binning_short.bin_morgans, False), expected_uncorr, **tol)


@pytest.mark.method_unit("aj03")
def test_switch_prior_is_the_fewest_homologue_changes_among_exact_score_maxima():
    layout = EmissionLayout(3, [2], [3])
    rows = np.array([[0], [1]], dtype=np.int64)
    emissions = np.array(
        [
            [[9, 0, 0], [0, 0, 0], [0, 9, 9]],
            [[8, 0, 8], [0, 0, 0], [0, 8, 0]],
            [[2, 2, 2], [2, 2, 2], [2, 2, 2]],
        ]
    )
    layout.block(0)[:] = emissions
    penalty = 4.0
    paths = np.array(list(itertools.product(range(3), repeat=3)))
    # Codes 0, 1, 2 are the pairs {0, 0}, {0, 1}, {1, 1}: their difference is the number of homologues that change.
    changes = np.abs(np.diff(paths, axis=1)).sum(axis=1)
    values = emissions[:, paths, np.arange(3)].sum(axis=-1) - penalty * changes
    best = values.max(axis=1)
    counts = np.min(np.where(values == best[:, None], changes, 5), axis=1)
    # Integer-valued emissions and penalties have exact sums at these sizes.
    penalties = as_penalties(penalty, layout.total_bins)
    assert_array_equal(panel_scores(layout, rows, penalties), best)
    assert_array_equal(minimum_switches(*layout.arrays(), rows, penalties, 3), counts)
    assert_array_equal(counts, [2, 0, 0])


@pytest.mark.method_unit("aj04")
@pytest.mark.parametrize("reverse", [False, True])
def test_painting_resolves_tied_tracebacks_but_retains_decisive_pair_changes(reverse):
    layout = EmissionLayout(3, [2, 2], [2, 1])
    rows = np.array([[0, 0], [1, 1]], dtype=np.int64)
    layout.block(0).fill(0.0)
    layout.block(1).fill(0.0)
    layout.block(0)[0, 0, :] = 10.0
    layout.block(1)[0, 2, 0] = 10.0
    layout.block(0)[2, 1, :] = 10.0
    layout.block(1)[2, 1, 0] = 10.0
    claims = []
    traced = painting(layout, rows, 2.0, 0.0, lambda: claims.append(None), reverse=reverse)
    expected_tie = 3 if reverse else 0
    assert_array_equal(traced, [[0, 0, 3], [expected_tie] * 3, [1] * 3])
    assert len(claims) == layout.samples
    assert_array_equal(painting(layout, rows, 2.0, 1.0, lambda: None, reverse=reverse), traced)
