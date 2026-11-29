"""Structured positive-share map-scale frames and dense_operators against a dense basis-row reference."""

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import read_operator
from haplotype_reconstruction.science.pedigree import map_scale_chains as chains
from haplotype_reconstruction.science.pedigree.map_scale_operators import (
    FULL_SIB_COLUMNS, FrameOperators, FrameSource, dense_operators, frame_action,
)
from haplotype_reconstruction.science.pedigree.read_gaps import apply_gap

OWN = 5
# Different summation orders of the same linear action; 1e-9 rel / 1e-10 abs absorbs any SIMD/FMA/ULP drift
# while remaining orders of magnitude below the map-scale fit's nat scale.
RTOL = 1e-9
ATOL = 1e-10


def _frames(named, *, coded=True, frames=7, samples=3, bins=3, sites_per_bin=6, seed=0):
    """Synthetic frames on a painting tape with foreign read arrivals."""
    rng = np.random.default_rng(seed + 31 * named + coded)
    states = named + 1
    sites = bins * sites_per_bin
    class_lik = rng.random((samples, sites, 4, OWN)) + 0.01
    law = rng.random((sites, samples, OWN))
    law /= law.sum(axis=2, keepdims=True)
    operators = rng.random((sites, samples, OWN, OWN)) + 0.05
    operators /= operators.sum(axis=3, keepdims=True)
    observed = rng.random((samples, sites)) < 0.8
    alt = rng.integers(0, 2, (states, sites)).astype(np.float64)
    if not coded:
        alt[0] = rng.uniform(0.2, 0.8, sites)
    alt[-1] = rng.random(sites)
    gl = rng.random((samples, sites, 3)) + 0.01
    cohort = rng.dirichlet(np.ones(3), size=sites)
    starts = np.arange(0, sites, sites_per_bin, dtype=np.int64)
    stops = starts + sites_per_bin
    counts = rng.integers(0, 4, (samples, sites, 2)).astype(np.float64)
    bypass = np.zeros(samples, dtype=np.bool_)
    bypass[-1] = True
    tape, _, _ = read_operator.site_tape((operators, law, class_lik), observed, alt, gl, cohort, 0.02, starts, stops,
                                         counts, np.full(samples, 0.01), np.full(samples, 0.1),
                                         np.full((samples, sites), 0.9), np.full(samples, 0.5), bypass)
    assert bool(tape[4].size) == coded
    exponent = rng.uniform(0.5, 1.0, (samples, bins))
    exponent[:, 0] = 1.0
    width = OWN + states
    perm = np.arange(width, dtype=np.int64)
    perm[:2], perm[2:4] = [1, 0], [3, 2]
    source = FrameSource(np.empty((0, 0, 0, 0, 0), dtype=np.float32), tape, exponent, perm)
    index = np.column_stack((np.zeros(frames, np.int64), rng.integers(0, samples, frames),
                             np.sort(rng.integers(0, bins, frames)), np.full(frames, -1, np.int64)))
    labels = np.array([rng.permutation(states)[:4] for _ in range(frames)], np.int64)
    weight = rng.normal(-2.0, 1.0, (frames, states * (states + 1) // 2))
    gap = np.zeros((frames, OWN + 1, width + 1))
    gap[:, :OWN, :OWN] = rng.random((frames, OWN, OWN))
    gap[:, OWN, width] = 0.8
    gap[:, OWN, OWN:width] = rng.dirichlet(np.ones(states), size=frames) * 0.15
    gap[:, :OWN, OWN:width] = rng.dirichlet(np.ones(states), size=(frames, OWN)) * 0.05
    gap[0] = 0.0
    gap[0, :OWN, :OWN] = np.eye(OWN)
    gap[0, OWN, width] = 1.0
    return FrameOperators((source,), index, labels, weight, gap, np.empty((0, 26, 1, 1))), width


def _one_row_at_a_time(ops, width):
    """The frame matrices from painting's bin action on one gap-applied basis row at a time."""
    source = ops.sources[0]
    matrix, tape, exponent, perm = source.bin_inputs()
    states = width - OWN
    out = np.zeros((len(ops.index), 26, width, width))
    error = 2.0 / (states * (states + 1))
    for frame, (_, sample, block, _) in enumerate(ops.index):
        symbol = np.full(states, 4)
        symbol[ops.labels[frame]] = np.arange(4)
        for c in range(width):
            basis = np.zeros(width)
            basis[c] = 1.0
            row = np.empty(width)
            apply_gap(ops.gap[frame], basis, row, False)
            for first in range(states):
                for second in range(states):
                    low, high = min(first, second), max(first, second)
                    pair = low * states - low * (low + 1) // 2 + high
                    moved, work = np.empty(width), np.empty((4, width))
                    gauge = read_operator.apply_bin(matrix, tape, exponent, sample, pair, block, first > second, perm,
                                                    row, moved, work, False)
                    scale = np.exp(ops.log_weight[frame, pair] + gauge)
                    norm = float((states - 4) ** int(symbol[first] == 4) * (states - 4) ** int(symbol[second] == 4))
                    value = scale * moved
                    out[frame, 5 * symbol[first] + symbol[second], c] += value / norm
                    out[frame, 25, c] += (error if first == second else error / 2.0) * value
    return out


@pytest.mark.parametrize("named,coded", [(3, True), (5, False), (8, True)])
def test_frame_actions_equal_the_bin_actions_one_basis_row_at_a_time(named, coded):
    ops, width = _frames(named, coded=coded, frames=2)
    dense = _one_row_at_a_time(ops, width)
    native = ops.native()
    row = np.random.default_rng(named).random(width)
    out, vectors, scratch = np.empty(width), np.empty((3, width)), np.empty((4, width))
    empty = np.empty((0, 0, 0, 0))
    for frame in range(len(ops.index)):
        for backward in (False, True):
            action = 0.93 * dense[frame, 3] + 0.07 * dense[frame, 25]
            frame_action(empty, native, frame, 3, 25, 0.07, row, out, vectors, scratch, backward)
            np.testing.assert_allclose(out, row @ (action.T if backward else action), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("named", [3, 8])
def test_dense_frames_reproduce_the_structured_chains_at_widths_beyond_twelve(named):
    ops, width = _frames(named, frames=9)
    assert width == OWN + named + 1
    dense = _one_row_at_a_time(ops, width)
    offsets = np.array([0, 4, 9], dtype=np.int64)
    pos = np.cumsum(np.full(9, 3e5))
    entry = np.random.default_rng(named).dirichlet(np.ones(width), size=9)
    rates, deltas = np.array([0.5, 5.0]), np.array([0.0, 0.01, 0.3])
    five = np.ascontiguousarray(dense[:, list(FULL_SIB_COLUMNS)])
    np.testing.assert_allclose(chains.frame_loglik(offsets, pos, five, entry, rates, deltas),
                               chains.frame_loglik(offsets, pos, ops, entry, rates, deltas), rtol=RTOL, atol=ATOL)
    ein, eout = np.array([0.0, 1e-3]), np.array([0.01, 0.1])
    np.testing.assert_allclose(chains.target_loglik(offsets, pos, dense, entry, 5.0, 0.01, ein, eout),
                               chains.target_loglik(offsets, pos, ops, entry, 5.0, 0.01, ein, eout),
                               rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(chains.target_posterior(offsets, pos, dense, entry, 5.0, 0.01, 1e-3, 0.1),
                               chains.target_posterior(offsets, pos, ops, entry, 5.0, 0.01, 1e-3, 0.1),
                               rtol=RTOL, atol=ATOL)
    segment = np.arange(9, dtype=np.int64)
    np.testing.assert_allclose(
        chains.error_run_loglik(offsets, pos, five, entry, segment, 9, rates, 0.01, np.array([0.0, 1e-3]),
                                np.array([0.1])),
        chains.error_run_loglik(offsets, pos, ops, entry, segment, 9, rates, 0.01, np.array([0.0, 1e-3]),
                                np.array([0.1])), rtol=RTOL, atol=ATOL)


def test_the_gather_retains_structured_frame_parts():
    from haplotype_reconstruction.stages.pedigree import map_scale as stage

    ops, width = _frames(8)
    n = len(ops.index)
    part = stage._FamilyFrames(0, 0, 1, np.zeros(1, np.int64), np.array([0, n], np.int64), np.arange(n, dtype=float),
                               ops, np.full((n, width), 1.0 / width))
    frames, guard = stage._join_frames([part], True)
    for operators in (frames.emissions[0], guard[0]):
        assert isinstance(operators, FrameOperators)
        # Integer index table preserved unchanged by construction.
        np.testing.assert_array_equal(operators.index, ops.index)


@pytest.mark.parametrize("named,coded", [(3, True), (5, False), (8, True)])
def test_dense_operators_build_the_reference_matrices_once(named, coded):
    ops, width = _frames(named, coded=coded, frames=9)
    reference = _one_row_at_a_time(ops, width)
    dense = dense_operators(ops)
    assert np.all(dense.index[:, 0] < 0)
    np.testing.assert_allclose(dense.compact, reference, rtol=RTOL, atol=ATOL)
    offsets = np.array([0, 4, 9], dtype=np.int64)
    pos = np.cumsum(np.full(9, 3e5))
    entry = np.random.default_rng(named).dirichlet(np.ones(width), size=9)
    segment = np.arange(9, dtype=np.int64)
    rates = np.array([0.5, 5.0])
    np.testing.assert_allclose(
        chains.error_run_loglik(offsets, pos, dense, entry, segment, 9, rates, 0.01, np.array([0.0, 1e-3]),
                                np.array([0.1])),
        chains.error_run_loglik(offsets, pos, ops, entry, segment, 9, rates, 0.01, np.array([0.0, 1e-3]),
                                np.array([0.1])), rtol=RTOL, atol=ATOL)
