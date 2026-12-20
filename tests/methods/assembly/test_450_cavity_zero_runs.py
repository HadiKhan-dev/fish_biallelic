"""Cavity weights over zero-distance runs: the merged-chain route against the log-space recurrences.

Bins joined by zero-distance edges share one hidden state. ``cavity._carrier_weights_lanes`` merges each such run,
runs the linear pass over the merged chain and rebuilds each bin's cavity in the log domain; before 4.50 one such edge
sent every sample of the component to the log-space recurrences, which ``cavity._carrier_weights_kernel`` still
applies when called on the unmerged chain. These tests hold the first to the second.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import ro_view
from haplotype_reconstruction.science.assembly.alleles import cavity

pytestmark = pytest.mark.method_unit("u10")

# Both routes add the same log emissions (sums of up to about 1e4 nats here) in different orders, so normalised
# weights agree to about 1e-11 relative; 1e-9 is far above that and far below any weight difference that matters.
# An absolute error of 1e-10 in a near-zero weight is far below the carrier and release thresholds.
TOL = dict(rtol=1e-9, atol=1e-10)
RATE = 2.0
BAND = 1e-4


def _log_route(log_em, intervals, background, lanes=1):
    """The unmerged chain through the kernel: a zero-distance edge puts every sample on the log-space route."""
    weights = log_em.copy()
    flags = np.zeros(len(weights), dtype=np.bool_)
    slots = cavity._carrier_weights_kernel(weights, ro_view(intervals), RATE, background, BAND, lanes, flags, True, np.empty((0, 0)))
    return weights, slots, flags


def _merged_route(log_em, intervals, background, lanes=1):
    weights = log_em.copy()
    flags = np.ones(len(weights), dtype=np.bool_)
    slots = cavity._carrier_weights_lanes(weights, intervals, RATE, background, BAND, lanes, flags)
    return weights, slots, flags


def _emissions(seed, samples, bins, states, scale=300.0):
    """Log emissions with thousands of nats between states of one bin; even samples are symmetric in the ordered
    pair (the kernel's symmetric path), odd ones are not; a few state pairs are impossible in a bin."""
    rng = np.random.default_rng(seed)
    log_em = rng.normal(scale=scale, size=(samples, bins, states, states))
    log_em[::2] = 0.5 * (log_em[::2] + np.swapaxes(log_em[::2], 2, 3))
    impossible = rng.random((samples, bins)) < 0.15
    log_em[impossible, 0, 1] = -np.inf
    log_em[impossible, 1, 0] = -np.inf
    return log_em


def _intervals(bins, zero_edges):
    intervals = np.linspace(0.002, 0.02, bins - 1)
    intervals[list(zero_edges)] = 0.0
    return intervals


LAYOUTS = {
    # runs at both ends, one long run in the middle, single bins between them
    "ends_and_middle": lambda bins: [0, 1, 2, *range(8, 17), bins - 4, bins - 3, bins - 2],
    "one_edge": lambda bins: [5],
    "every_edge": lambda bins: range(bins - 1),
    "alternating": lambda bins: range(0, bins - 1, 2),
}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("states,background", [(4, 0.05), (6, 0.01), (5, 0.0)])
def test_merged_runs_equal_the_log_space_route(layout, states, background):
    samples, bins = 6, 24
    intervals = _intervals(bins, LAYOUTS[layout](bins))
    log_em = _emissions(45100 + states, samples, bins, states)
    want, want_slots, want_log = _log_route(log_em, intervals, background)
    assert want_log.all()  # the reference really is the log-space route
    for lanes in (1, 3):
        got, got_slots, got_log = _merged_route(log_em, intervals, background, lanes)
        assert not got_log.any()  # the merged chain stayed on the linear pass
        assert_allclose(got, want, **TOL)
        assert_array_equal(got_slots, want_slots)  # MAP background copy counts
    if background == 0.0:
        # A state of zero prior mass has weight exactly zero in both routes (by construction: no arithmetic reaches it).
        assert not got[:, :, -1, :].any() and not got[:, :, :, -1].any()
        assert not want[:, :, -1, :].any() and not want[:, :, :, -1].any()


def test_a_run_with_opposing_halves_keeps_the_weights_the_linear_pass_would_lose():
    """Inside one long run four bins favour pair (0, 0) by 400 nats each and the next four pair (1, 1) by 700 each: a
    linear pass without redraws drops (1, 1) after two bins and cannot recover it."""
    states, bins, background = 4, 12, 0.05
    log_em = np.full((1, bins, states, states), -10_000.0)
    log_em[0, :, 0, 0] = -400.0
    log_em[0, :, 1, 1] = -400.0
    log_em[0, 2:6, 0, 0] = 0.0
    log_em[0, 6:10, 1, 1] = 300.0
    intervals = _intervals(bins, range(1, 10))  # bins 1..10 form one run with regular edges on both sides
    want, want_slots, _ = _log_route(log_em, intervals, background)
    got, got_slots, got_log = _merged_route(log_em, intervals, background)
    assert not got_log.any()
    assert_allclose(got, want, **TOL)
    assert_array_equal(got_slots, want_slots)
    # The run is explained by (1, 1), 4 x 700 nats against 4 x 400 for (0, 0), with or without any one of its bins.
    assert got[0, 3, 1, 1] > 0.999999 and got[0, 8, 1, 1] > 0.999999


def test_a_sample_the_linear_pass_cannot_take_is_redone_on_the_unmerged_chain():
    samples, bins, states, background = 5, 10, 4, 0.05
    intervals = _intervals(bins, [2, 3, 6])
    log_em = _emissions(45190, samples, bins, states, scale=50.0)
    log_em[1, 4, 2, 2] = np.inf  # not a log likelihood: the linear pass declines the sample
    log_em[3, 7] = -np.inf  # a bin that excludes every state: the log-space route reads it as uninformative
    want, want_slots, _ = _log_route(log_em, intervals, background)
    got, got_slots, got_log = _merged_route(log_em, intervals, background, lanes=2)
    assert_array_equal(got_log, [False, True, False, True, False])
    assert_allclose(got, want, equal_nan=True, **TOL)
    assert_array_equal(got_slots, want_slots)


def test_chains_the_plan_declines_take_the_unchanged_kernel():
    bins, states = 8, 4
    regular = _intervals(bins, [])
    assert cavity._zero_run_plan(regular, RATE, 0.05, states, bins) is None  # no zero-distance edge
    tiny = _intervals(bins, [3])
    tiny[5] = 1e-200  # a positive edge below the redraw floor: only the log-space route covers it
    assert cavity._zero_run_plan(tiny, RATE, 0.05, states, bins) is None
    assert cavity._zero_run_plan(_intervals(bins, [3]), RATE, 1e-60, states, bins) is None  # a prior below the floor
    starts, kept = cavity._zero_run_plan(_intervals(bins, [0, 3, 4]), RATE, 0.05, states, bins)
    assert_array_equal(starts, [0, 2, 3, 6, 7])  # runs {0, 1}, {2}, {3, 4, 5}, {6}, {7}
    # Stored and read back: the kept intervals are the unchanged entries of the positive edges.
    assert_array_equal(kept, _intervals(bins, [0, 3, 4])[[1, 2, 5, 6]])
    log_em = _emissions(45195, 3, bins, states, scale=40.0)
    want, want_slots, want_log = _log_route(log_em, tiny, 0.05)
    got, got_slots, got_log = _merged_route(log_em, tiny, 0.05)
    assert got_log.all() and want_log.all()
    assert_allclose(got, want, **TOL)  # the same kernel on the same input
    assert_array_equal(got_slots, want_slots)


def test_unmerged_retries_stay_within_one_slab(monkeypatch):
    # One zero-distance run fits in a single merged slab. Only two unmerged samples fit at a time.
    samples, bins, states, background = 7, 12, 4, 0.05
    intervals = _intervals(bins, range(bins - 1))
    log_em = _emissions(45196, samples, bins, states, scale=50.0)
    log_em[1::2, 4] = -np.inf
    want, want_slots, _ = _log_route(log_em, intervals, background)
    kernel = cavity._carrier_weights_kernel
    batches = []

    def record(weights, *args):
        batches.append(weights.shape[:2])
        return kernel(weights, *args)

    monkeypatch.setattr(cavity, "_ZERO_RUN_SLAB_BYTES", 2 * bins * states * states * 8)
    monkeypatch.setattr(cavity, "_carrier_weights_kernel", record)
    got, got_slots, got_log = _merged_route(log_em, intervals, background, lanes=2)
    assert batches == [(samples, 1), (2, bins), (1, bins)]
    assert_array_equal(got_log, [False, True, False, True, False, True, False])
    assert_allclose(got, want, equal_nan=True, **TOL)
    assert_array_equal(got_slots, want_slots)


@pytest.mark.parametrize("zero", [True, False])
def test_mean_background_uses_own_emission_in_linear_merged_and_log_paths(zero):
    e = _emissions(45229, 3, 12, 4, scale=1.0)
    iv = _intervals(12, [1, 2, 3, 5, 6, 7] if zero else [])
    for direct in (False, True):
        weights = e.copy()
        means = np.full(weights.shape[:2], np.nan)
        flags = np.zeros(len(e), bool)
        if direct:
            cavity._carrier_weights_kernel(weights, ro_view(iv), RATE, 0.08, BAND, 2, flags, True, means)
        else:
            cavity._carrier_weights_lanes(weights, iv, RATE, 0.08, BAND, 2, flags, expected_out=means)
        post = weights * np.exp(e)
        post /= post.sum(axis=(2, 3), keepdims=True)
        assert_allclose(means, cavity.expected_background_copies(post), **TOL)
        assert np.max(np.abs(means - cavity.expected_background_copies(weights))) > 0.001
