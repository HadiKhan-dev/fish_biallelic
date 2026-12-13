"""P5b unit tests: bounded scratch allocation in ``_assign_jagged_slots`` and full-table skip in ``PatternTables``.

Verifies:
1. Cold, partial, warm, full, and read-only pattern lookups produce identical global slots and exact chunk
   contractions in ``PatternTables``.
2. When only ``r`` slots remain unassigned, ``_assign_jagged_slots`` bounds its scratch to ``min(cells, r)``
   and breaks early upon reaching ``max_total_slots``.
3. Once full (``_n_used[0] >= max_total_slots``), ``PatternTables.slots()`` bypasses ``_assign_jagged_slots``
   completely (zero scratch allocation).
4. Backing-buffer size check on ``_assign_jagged_slots`` directly verifies scratch length is bounded by
   ``min(rows * chunks, remaining)`` (independent of input batch size) and matches the compiled kernel.
5. Zero undeclared Numba overloads on ``workspace.py``, ``pilot.py``, and ``observation.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.discovery.fixed_k import workspace as ws_mod
from haplotype_reconstruction.science.discovery.fixed_k.workspace import PatternTables, _assign_jagged_slots
from haplotype_reconstruction.science.observation.pilot import decode_units
from haplotype_reconstruction.science.shared.observation import background_likelihoods, mix_likelihoods

pytestmark = pytest.mark.method_unit("di03")


def _make_pattern_tables(seed: int = 44151, n_samples: int = 12, widths: tuple[int, ...] = (3, 4, 2, 1)):
    rng = np.random.default_rng(seed)
    chunk_starts = np.zeros(len(widths), dtype=np.int64)
    chunk_stops = np.cumsum(widths, dtype=np.int64)
    chunk_starts[1:] = chunk_stops[:-1]
    length = int(chunk_stops[-1])
    diff1 = np.ascontiguousarray(rng.normal(size=(length, n_samples)), dtype=np.float64)
    w = np.ascontiguousarray(rng.normal(size=(length, n_samples)), dtype=np.float64)
    kw_diff = np.ascontiguousarray(rng.normal(size=(length, n_samples)), dtype=np.float64)
    for arr in (diff1, w, kw_diff, chunk_starts, chunk_stops):
        arr.setflags(write=False)
    return PatternTables(diff1, w, kw_diff, chunk_starts, chunk_stops), diff1, w, kw_diff, chunk_starts, chunk_stops


def _exact_contraction(mat: np.ndarray, s0: int, width: int, pat: int) -> np.ndarray:
    acc = np.zeros(mat.shape[1], dtype=np.float64)
    for bit in range(width):
        if (pat >> bit) & 1:
            acc += mat[s0 + bit]
    return acc


def test_p5b_pattern_tables_cold_partial_warm_full_and_readonly(monkeypatch):
    """PatternTables handles cold, partial, warm, full, and read-only inputs accurately and skips
    _assign_jagged_slots once all max_total_slots are populated."""
    pt, diff1, w, kw_diff, c_starts, c_stops = _make_pattern_tables(widths=(3, 4, 2, 1))
    widths = c_stops - c_starts
    # Total distinct slots = 1 + (7 + 15 + 3 + 1) = 27.
    assert pt.max_total_slots == 1 + sum((1 << int(wi)) - 1 for wi in widths) == 27

    # 1. Cold batch (writable): subset of patterns including 0.
    cold = np.array([[0, 0, 0, 0], [1, 5, 2, 1], [3, 5, 0, 1]], dtype=np.uint8)
    slots_cold = pt.slots(cold)
    assert slots_cold.shape == cold.shape and slots_cold.dtype == np.int32
    assert_array_equal(slots_cold[0], [0, 0, 0, 0])
    assert int(pt._n_used[0]) < pt.max_total_slots

    # 2. Partial batch (read-only input!): mixes warm hits and unseen patterns.
    partial = np.array([[1, 5, 2, 1], [7, 15, 3, 0], [2, 8, 1, 1]], dtype=np.uint8)
    partial.setflags(write=False)
    slots_partial = pt.slots(partial)
    assert_array_equal(slots_partial[0], slots_cold[1])

    # 3. Fill every remaining pattern across every chunk (leaving table exactly full).
    max_pat = max(1 << int(wi) for wi in widths)
    fill_rows = np.zeros((max_pat, len(widths)), dtype=np.uint8)
    for c, wi in enumerate(widths):
        pats = np.arange(1 << int(wi), dtype=np.uint8)
        fill_rows[: len(pats), c] = pats
    slots_full = pt.slots(fill_rows)
    assert int(pt._n_used[0]) == pt.max_total_slots

    # Verify EVERY contracted slot matches exact bit-order sum across all 3 tables
    # (sums of up to 8 float64 terms; 1e-9 / 1e-10 is well above ULP drift and far below decision scale).
    for c, wi in enumerate(widths):
        s0 = int(c_starts[c])
        for pat in range(1 << int(wi)):
            sl = int(slots_full[pat, c])
            assert 0 <= sl < pt.max_total_slots
            assert_allclose(pt.diff1_table[sl], _exact_contraction(diff1, s0, int(wi), pat), rtol=1e-9, atol=1e-10)
            assert_allclose(pt.w_table[sl], _exact_contraction(w, s0, int(wi), pat), rtol=1e-9, atol=1e-10)
            assert_allclose(pt.kw_diff_table[sl], _exact_contraction(kw_diff, s0, int(wi), pat), rtol=1e-9, atol=1e-10)

    # 4. Once full, PatternTables.slots() MUST skip _assign_jagged_slots completely (both writable and read-only).
    monkeypatch.setattr(
        ws_mod,
        "_assign_jagged_slots",
        lambda *a, **kw: pytest.fail("_assign_jagged_slots must be skipped once PatternTables is full"),
    )
    again_w = pt.slots(cold)
    again_ro = pt.slots(partial)
    assert_array_equal(again_w, slots_cold)
    assert_array_equal(again_ro, slots_partial)


def test_p5b_bounded_scratch_early_break_and_backing_buffer_size():
    """On a nearly-full table (4 remaining slots) with a 48,000-cell lookup batch, _assign_jagged_slots
    allocates backing buffers of length exactly min(cells, remaining) = 4 (32 bytes each, not 48,000),
    handles partial fills (< cap) and full tables (remaining == 0 -> 0 bytes), and the compiled Numba
    kernel agrees identically with py_func."""
    # 40 chunks of width 2 -> max_total_slots = 1 + 40 * 3 = 121.
    widths = (2,) * 40
    pt_py, _, _, _, _, _ = _make_pattern_tables(seed=44152, n_samples=8, widths=widths)
    pt_jit, _, _, _, _, _ = _make_pattern_tables(seed=44152, n_samples=8, widths=widths)
    assert pt_py.max_total_slots == 121

    # Pre-populate all but 4 slots (leave pat=3 unassigned in the last 4 chunks).
    init_rows = np.zeros((3, 40), dtype=np.uint8)
    init_rows[0, :] = 1
    init_rows[1, :] = 2
    init_rows[2, :36] = 3
    pt_py.slots(init_rows)
    pt_jit.slots(init_rows)
    remaining = 4
    assert int(pt_py._n_used[0]) == pt_py.max_total_slots - remaining

    # Large batch (1,200 rows x 40 chunks = 48,000 cells; unbounded scratch would have base.size == 48,000).
    rng = np.random.default_rng(44153)
    big_batch = rng.integers(0, 4, size=(1200, 40), dtype=np.uint8)

    py_c, py_p, py_s, py_needed = _assign_jagged_slots.py_func(
        big_batch, pt_py.slot_offsets, pt_py.slot_of, pt_py._n_used
    )
    jit_c, jit_p, jit_s, jit_needed = _assign_jagged_slots(
        big_batch, pt_jit.slot_offsets, pt_jit.slot_of, pt_jit._n_used
    )

    # Directly verify backing buffer allocation size is bounded by remaining slots (falsifies unbounded allocation).
    for buf in (py_c, py_p, py_s):
        assert buf.base is not None
        assert buf.base.size == remaining
        assert buf.base.nbytes == remaining * 8
    assert len(py_c) == remaining
    assert py_needed == pt_py.max_total_slots
    assert int(pt_py._n_used[0]) == pt_py.max_total_slots

    # Compiled Numba kernel agrees identically on outputs and mutated state.
    assert jit_needed == py_needed
    assert_array_equal(jit_c, py_c)
    assert_array_equal(jit_p, py_p)
    assert_array_equal(jit_s, py_s)
    assert_array_equal(pt_jit.slot_of, pt_py.slot_of)
    assert_array_equal(pt_jit._n_used, pt_py._n_used)

    # When already full (remaining == 0), backing scratch size is strictly 0 even on a 48,000-cell batch.
    zero_c, zero_p, zero_s, zero_needed = _assign_jagged_slots.py_func(
        big_batch, pt_py.slot_offsets, pt_py.slot_of, pt_py._n_used
    )
    for buf in (zero_c, zero_p, zero_s):
        assert buf.base is not None and buf.base.size == 0 and buf.base.nbytes == 0
    assert zero_needed == pt_py.max_total_slots


def test_p5b_zero_undeclared_numba_overloads_across_workspace_pilot_and_observation():
    """Verify workspace.py, pilot.py, and observation.py stay strictly within their declared Numba overloads."""
    # Exercise both writable and read-only overloads of workspace, pilot, and observation kernels.
    pt, _, _, _, _, _ = _make_pattern_tables(seed=44155, n_samples=6, widths=(3, 2))
    pats_w = np.array([[1, 2], [3, 1]], dtype=np.uint8)
    pats_ro = pats_w.copy()
    pats_ro.setflags(write=False)
    pt.slots(pats_w)
    pt.slots(pats_ro)

    lh = np.full((4, 12, 3), 1.0 / 3.0, dtype=np.float64)
    coh = np.full((4, 12, 2), 0.25, dtype=np.float64)
    obs = np.ones((4, 12), dtype=bool)
    bg = background_likelihoods(lh, coh)
    _ = mix_likelihoods(lh, bg, 0.01, 0.005)
    lat = np.array([[0, 1] * 6, [1, 0] * 6], dtype=np.int8)
    decode_units(
        lh, bg, obs, lat, snps_per_bin=4, cohort=coh, unknown_entry=2.0, switch_penalty=3.0,
        decode_rate=1e-6, grid=np.array([1e-6, 1e-3], dtype=np.float64),
    )

    watched_modules = {
        "haplotype_reconstruction.science.discovery.fixed_k.workspace",
        "haplotype_reconstruction.science.observation.pilot",
        "haplotype_reconstruction.science.shared.observation",
    }
    undeclared = []
    for decl in declarations():
        if decl.module not in watched_modules:
            continue
        actual = set(getattr(decl.dispatcher, "signatures", ()))
        extra = actual - set(decl.overloads)
        if extra:
            undeclared.append((decl.module, decl.function, extra))
    assert undeclared == [], f"undeclared Numba overloads found: {undeclared}"
