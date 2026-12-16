"""Release 4.46.0 regression tests for A38-B08 RLE argument bundling & A38-K07 serial/parallel dedup."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.discovery import panel
from haplotype_reconstruction.science.discovery.fixed_k import assign as fk_assign
from haplotype_reconstruction.science.discovery.fixed_k import fit as fk_fit
from haplotype_reconstruction.science.discovery.fixed_k import update as fk_update
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters
from tests.methods.discovery import _discovery_builders as B

# Sum of per-site log probabilities; 1e-10 lies far above ULP rounding and far below tie quanta.
TOL = dict(rtol=1e-10, atol=1e-10)


def test_rle_kernel_arities_reduced_and_no_manual_types_array():
    assert len(inspect.signature(fk_assign._assign_sample_rle.py_func).parameters) == 6
    assert len(inspect.signature(fk_assign._assign_range_core.py_func).parameters) == 10
    assert len(inspect.signature(fk_update._rle_singleton_sweep_tile.py_func).parameters) == 8
    assert len(inspect.signature(fk_update._rle_fractional_sweep_tile.py_func).parameters) == 9
    for mod in (fk_assign, fk_update):
        src = inspect.getsource(mod)
        assert "types.Array(" not in src


@pytest.mark.parametrize("chunk_sites", [1, 6])
@pytest.mark.parametrize("max_bin_morgans", [0.0001, 0.001, 0.05])
@pytest.mark.parametrize("k", [1, 4, 10])
def test_assign_bundled_serial_equals_parallel_all_modes(chunk_sites: int, max_bin_morgans: float, k: int):
    rng = np.random.default_rng(44650 + chunk_sites * 19 + k * 7 + int(max_bin_morgans * 1e5))
    n, length = 40, 60
    founders = panel.unique_rows(rng.integers(0, 2, size=(k, length), dtype=np.int64))
    sim = B.simulate_block(44651 + k, n=n, length=length, k=k, depth=5.0)
    obs = sim.observed.copy()
    obs[0, :] = False  # uninformative sample path
    obs[-1, :] = False
    iv = np.full(length - 1, 0.004 / (length - 1), dtype=np.float64)
    model = FixedKModelParameters(max_bin_morgans=max_bin_morgans, pattern_chunk_sites=chunk_sites)

    ws1 = fk_fit.prepare_workspace(sim.likelihoods, obs, model, bin_reset=B.BIN_RESET, intervals=iv, threads=1)
    ws4 = fk_fit.prepare_workspace(sim.likelihoods, obs, model, bin_reset=B.BIN_RESET, intervals=iv, threads=4)
    if chunk_sites == 1:
        assert fk_assign._emission_mode(ws1) in (0, 1)
    else:
        assert fk_assign._emission_mode(ws1) in (2, 3)

    # Duplicate row 0 onto row 1 when k >= 2 to exercise tie-band & fractional paths too.
    h_test = founders.copy()
    if k >= 2:
        h_test[1] = h_test[0]

    a1, c1, u1, m1, r1 = fk_assign.assign(ws1, h_test, with_ties=True, with_bins=True)
    a4, c4, u4, m4, r4 = fk_assign.assign(ws4, h_test, with_ties=True, with_bins=True)
    assert_array_equal(a1, a4)
    assert_array_equal(u1, u4)
    assert_array_equal(m1, m4)
    assert_allclose(c1, c4, **TOL)
    assert_array_equal(r1.seg_offsets, r4.seg_offsets)
    assert_array_equal(r1.seg_bstart, r4.seg_bstart)
    assert_array_equal(r1.seg_bstop, r4.seg_bstop)
    assert_array_equal(r1.seg_a, r4.seg_a)
    assert_array_equal(r1.seg_b, r4.seg_b)
    assert_array_equal(r1.seg_cat, r4.seg_cat)
    assert_array_equal(r1.tie_offsets, r4.tie_offsets)
    assert_array_equal(r1.tie_states, r4.tie_states)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("n_tiles", [1, 2, 7, 16])
@pytest.mark.parametrize("length", [0, 1, 19, 137])
def test_rle_singleton_serial_equals_parallel_exact(reverse: bool, n_tiles: int, length: int):
    rng = np.random.default_rng(44670 + length * 11 + n_tiles * 3 + int(reverse))
    n = 28
    k = 1 if length == 1 else 6
    if length == 0:
        h_s = np.empty((k, 0), dtype=np.int64)
        h_p = h_s.copy()
        bs = np.empty(0, dtype=np.int64)
        be = np.empty(0, dtype=np.int64)
        seg_off = np.zeros(n + 1, dtype=np.int32)
        empty32 = np.empty(0, dtype=np.int32)
        empty16 = np.empty(0, dtype=np.int16)
        uninf = np.zeros(n, dtype=np.bool_)
        gc = np.empty((n, 3, 0), dtype=np.float64)
        uc = np.empty((n, 2, 0), dtype=np.float64)
        for arr in (bs, be, seg_off, empty32, empty16, uninf, gc, uc):
            arr.setflags(write=False)
        r_s = fk_update.rle_singleton_step(h_s, bs, be, seg_off, empty32, empty32, empty16, empty16, uninf, gc, uc, 1e-4, reverse)
        r_p = fk_update._rle_singleton_step_parallel(h_p, bs, be, seg_off, empty32, empty32, empty16, empty16, uninf, gc, uc, 1e-4, reverse, n_tiles)
        assert r_s == r_p == (0, False, True)
        return

    sim = B.simulate_block(44671 + length, n=n, length=length, k=k, depth=4.0)
    iv = np.full(max(0, length - 1), 0.005 / max(1, length - 1), dtype=np.float64)
    ws = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=iv, threads=1)
    h0 = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    # Build pure-singleton multi-bin RLE.
    _, _, _, _, rle = fk_assign.assign(ws, sim.founders, with_ties=True, with_bins=True)
    rle_args = (rle.bin_starts, rle.bin_stops, rle.seg_offsets, rle.seg_bstart, rle.seg_bstop, rle.seg_a, rle.seg_b)
    h_s, h_p = h0.copy(), h0.copy()
    r_s = fk_update.rle_singleton_step(
        h_s, *rle_args, ws.uninformative, ws.genotype_cost_by_sample, ws.unknown_cost_by_sample, ws.h_policy.quantum(), reverse
    )
    r_p = fk_update._rle_singleton_step_parallel(
        h_p, *rle_args, ws.uninformative, ws.genotype_cost_by_sample, ws.unknown_cost_by_sample, ws.h_policy.quantum(), reverse, n_tiles
    )
    assert r_s == r_p
    assert_array_equal(h_s, h_p)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("n_tiles", [1, 5, 16])
@pytest.mark.parametrize("tie_scale", [0.0, 1.0])
def test_rle_fractional_serial_equals_parallel_exact(reverse: bool, n_tiles: int, tie_scale: float):
    rng = np.random.default_rng(44690 + n_tiles * 17 + int(reverse))
    n, length, k = 32, 96, 5
    sim = B.simulate_block(44691, n=n, length=length, k=k, depth=4.0)
    iv = np.full(length - 1, 0.006 / (length - 1), dtype=np.float64)
    ws = fk_fit.prepare_workspace(sim.likelihoods, sim.observed, FixedKModelParameters(), bin_reset=B.BIN_RESET, intervals=iv, threads=1)
    h_dup = sim.founders.copy()
    h_dup[1] = h_dup[0]  # forces tied states -> fractional RLE entries
    _, _, _, _, rle = fk_assign.assign(ws, h_dup, with_ties=True, with_bins=True)
    assert len(rle.tie_states) > 0
    first, second = fk_assign.pair_indices(k)
    rle_args = (rle.bin_starts, rle.bin_stops, rle.seg_offsets, rle.seg_bstart, rle.seg_bstop, rle.seg_a, rle.seg_b)
    tie_args = (rle.tie_offsets, rle.tie_states, first, second)
    h0 = rng.integers(0, 2, size=(k, length), dtype=np.int64)
    h_s, h_p = h0.copy(), h0.copy()
    # Huge cost_bound exercises the accurate-sum expansion fallback on some sites too.
    bound = 1e12 if tie_scale == 0.0 else ws.h_term_bound
    tie = ws.h_policy.quantum() * tie_scale
    r_s = fk_update.rle_fractional_step(
        h_s, *rle_args, *tie_args, ws.uninformative, ws.genotype_cost_by_sample, ws.unknown_cost_by_sample, tie, reverse, bound
    )
    r_p = fk_update._rle_fractional_step_parallel(
        h_p, *rle_args, *tie_args, ws.uninformative, ws.genotype_cost_by_sample, ws.unknown_cost_by_sample, tie, reverse, bound, n_tiles
    )
    assert r_s == r_p
    assert_array_equal(h_s, h_p)


def test_discovery_assign_and_update_overloads_declared_and_cached():
    watched = {
        "haplotype_reconstruction.science.discovery.fixed_k.assign",
        "haplotype_reconstruction.science.discovery.fixed_k.update",
    }
    decls = [d for d in declarations() if d.module in watched]
    assert {d.module for d in decls} == watched
    for d in decls:
        assert d.cache is True, f"{d.module}.{d.function} missing cache=True"
        assert len(d.overloads) == len(set(d.overloads))
        declared = set(d.overloads)
        extra = set(d.dispatcher.signatures) - declared
        assert not extra, f"undeclared in {d.module}.{d.function}: {extra}"
