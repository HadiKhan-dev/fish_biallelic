"""Release 4.45.0 regression tests for core/ (A01) and store/ (A02) bug fixes, speedups, and cleanups."""

from __future__ import annotations

import enum
import fcntl
import importlib
import math
import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import blosc2
import numba
import numpy as np
import pytest
from numba.core.caching import FunctionCache, NullCache

from haplotype_reconstruction.core import digest, files, kernels, numerics, ties
from haplotype_reconstruction.core import random as cr
from haplotype_reconstruction.store import (
    codec,
    container,
    identity,
    namespace,
    progress,
    protocol,
    status_index,
)
from haplotype_reconstruction.store import (
    store as store_mod,
)

# ---------------------------------------------------------------------------
# A01: core/ fixes, speedups & cleanups
# ---------------------------------------------------------------------------


def test_a01_01_a01_07_array_digest_rejects_object_and_structured_and_streams_views():
    # Object arrays must be rejected rather than hashing raw PyObject* heap pointers.
    obj = np.array(["s0", "s1"], dtype=object)
    with pytest.raises(TypeError, match="plain array dtype"):
        digest.array_digest(obj)

    # Structured, subarray-field, and metadata dtypes must be rejected.
    structured = np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f8")])
    with pytest.raises(TypeError, match="plain array dtype"):
        digest.array_digest(structured)

    sub_field = np.zeros(3, dtype=[("v", "(2,)i4")])
    with pytest.raises(TypeError, match="plain array dtype"):
        digest.array_digest(sub_field)

    meta_dt = np.dtype("i4", metadata={"tag": "x"})
    with pytest.raises(TypeError, match="plain array dtype"):
        digest.array_digest(np.zeros(3, dtype=meta_dt))

    # 0-D scalar arrays must not collide with 1-D (1,) arrays.
    assert digest.array_digest(np.array(5, dtype=np.int64)) != digest.array_digest(np.array([5], dtype=np.int64))

    # Non-contiguous 2D and 1D views must stream to the exact same digest as contiguous copies.
    grid = np.arange(200 * 600, dtype=np.int32).reshape(200, 600)
    view2d = grid[::2, 1::3]
    assert not view2d.flags.c_contiguous
    assert digest.array_digest(view2d) == digest.array_digest(np.ascontiguousarray(view2d))

    view1d = np.arange(10_000, dtype=np.int64)[::3]
    assert not view1d.flags.c_contiguous
    assert digest.array_digest(view1d) == digest.array_digest(np.ascontiguousarray(view1d))

    # Empty arrays with distinct shapes stay distinct.
    assert digest.array_digest(np.empty((0, 4), dtype=np.float32)) != digest.array_digest(
        np.empty((4, 0), dtype=np.float32)
    )


def test_a01_06_jsonable_mapping_key_collisions_and_enum_unwrapping():
    with pytest.raises(ValueError, match="collision"):
        digest.json_digest({"1": "a", 1: "b"})
    with pytest.raises(ValueError, match="collision"):
        digest.json_digest({1: "b", "1": "a"})
    with pytest.raises(ValueError, match="collision"):
        digest.json_digest({True: "x", "True": "y"})

    class PlainMode(enum.Enum):
        ALPHA = "alpha"

    class StrMode(str, enum.Enum):  # noqa: UP042 - the (str, Enum) mixin is the case under test
        ALPHA = "alpha"

    assert digest.jsonable(PlainMode.ALPHA) == "alpha"
    assert digest.jsonable({PlainMode.ALPHA: 1}) == {"alpha": 1}
    assert digest.jsonable({StrMode.ALPHA: 1}) == {"alpha": 1}
    with pytest.raises(ValueError, match="collision"):
        digest.jsonable({PlainMode.ALPHA: 1, "alpha": 2})


def test_a01_02_relevant_boundaries_detects_intraclass_gaps_for_winner_and_cut():
    q, motion = 1.0, 0.01  # guard = 0.10 -> boundary band [0.90, 1.10]

    # Winner decision: intra-class gap 0.99 inside class 0.
    vals = np.array([0.0, 0.99, 5.0])
    tc = ties.tie_classes(vals, q, motion=motion)
    assert tc.tied_winner and len(tc.boundary_gaps) == 1
    assert ties.relevant_boundaries(vals, tc, q, motion, descending=False, cut=None) == 1
    ctr = ties.TieCounter()
    ties.add_decision(ctr, "nll", tc, vals, q, motion, descending=False, cut=None)
    assert ctr.record().entries[0].boundary == 1

    # Both intra-class leader gap (0.99) and inter-class leader gap (1.02) touching class 0 -> 2 events.
    vals_both = np.array([0.0, 0.99, 1.02])
    tc_both = ties.tie_classes(vals_both, q, motion=motion)
    assert ties.relevant_boundaries(vals_both, tc_both, q, motion, descending=False, cut=None) == 2

    # Truncation decision: intra-class gap 0.99 inside cut_class=1 for cut=2.
    vals2 = np.array([0.0, 10.0, 10.99, 20.0])
    tc2 = ties.tie_classes(vals2, q, motion=motion)
    assert ties.relevant_boundaries(vals2, tc2, q, motion, descending=False, cut=2) == 1

    # Intra-class gap in a non-deciding class (class 2) must not be counted for winner (class 0).
    vals3 = np.array([0.0, 5.0, 10.0, 10.99])
    tc3 = ties.tie_classes(vals3, q, motion=motion)
    assert ties.relevant_boundaries(vals3, tc3, q, motion, descending=False, cut=None) == 0

    # All items in a single class with an intra-class boundary gap still counts.
    vals4 = np.array([0.0, 0.99])
    tc4 = ties.tie_classes(vals4, q, motion=motion)
    assert ties.relevant_boundaries(vals4, tc4, q, motion, descending=False, cut=None) == 1


def test_a01_03_continuous_quanta_and_noise_quantum_ceiling():
    # Static noise_quantum floors remain exact powers of two across representative exponents.
    for exp in range(-500, 500, 17):
        motion = math.ldexp(1.0, exp) / ties.NOISE_MARGIN
        exact_pow = math.ldexp(1.0, exp)
        assert ties.noise_quantum(motion) == exact_pow  # exact power of two by construction
        above = math.nextafter(motion, math.inf)
        got = ties.noise_quantum(above)
        assert got >= ties.NOISE_MARGIN * above and got < 2.0 * ties.NOISE_MARGIN * above
        m, _ = math.frexp(got)
        assert m == 0.5  # power of two by construction

    # Scale-dependent tie_quantum and quantum are continuous max(floor, factor * |scale|) with zero 2x jumps.
    floor_nll, factor_nll = ties.QUANTUM_KINDS["nll"]
    scale_nll = math.nextafter(floor_nll, math.inf) / factor_nll
    np.testing.assert_allclose(ties.tie_quantum(scale_nll, "nll"), max(floor_nll, factor_nll * scale_nll), rtol=1e-9, atol=1e-10)

    floor_ref, factor_ref = ties.ASSEMBLY_QUANTA["refine_F"]
    scale_ref = math.nextafter(floor_ref, math.inf) / factor_ref
    np.testing.assert_allclose(ties.quantum("refine_F", scale_ref), max(floor_ref, factor_ref * scale_ref), rtol=1e-9, atol=1e-10)


def test_a01_05_block_scale_fused_matches_reference_and_handles_edge_cases():
    rng = np.random.default_rng(123)
    for shape, obs_rate in [((40, 80), 0.7), ((15, 25), 0.0), ((10, 12), 1.0)]:
        gl = rng.uniform(0.0, 1.0, size=(*shape, 3))
        gl[0, 0] = 0.0  # exercises 1e-300 floor
        obs = rng.random(shape) < obs_rate
        q0 = rng.uniform(0.05, 0.45, size=shape)
        q2 = rng.uniform(0.05, 0.45, size=shape)
        cohort = np.stack([q0, q2], axis=-1)

        # Reference via scalar libm math.log + math.fsum.
        q1 = np.maximum(0.0, 1.0 - q0 - q2)
        floored = np.maximum(gl, 1e-300)
        mix = np.maximum(q0 * floored[..., 0] + q1 * floored[..., 1] + q2 * floored[..., 2], 1e-300)
        ref = math.fsum(-math.log(v) for v in mix[obs].tolist())

        got = ties.block_scale(gl, obs, cohort)
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-10)

        # Read-only contiguous inputs must also work through the compiled overloads.
        gl_ro = gl.copy()
        obs_ro = obs.copy()
        cohort_ro = cohort.copy()
        gl_ro.flags.writeable = False
        obs_ro.flags.writeable = False
        cohort_ro.flags.writeable = False
        np.testing.assert_allclose(ties.block_scale(gl_ro, obs_ro, cohort_ro), ref, rtol=1e-9, atol=1e-10)


def test_a01_10_a01_11_a01_12_a01_16_ties_edge_guards_and_singleton_fast_path():
    # A01-10: non-finite quantum / scale rejected.
    for bad_q in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        with pytest.raises(ValueError):
            ties.tie_classes([1.0, 2.0], bad_q)
    for bad_s in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            ties.tie_quantum(bad_s, "nll")
        with pytest.raises(ValueError):
            ties.BlockQuanta.for_scale(bad_s)

    # A01-11: leader-anchored balls keep spans finite and <= q even on extreme float64 scales (no chaining overflow).
    q = 0.35e308
    vals = np.array([-0.9e308, -0.6e308, -0.3e308, 0.0, 0.3e308, 0.6e308, 0.9e308])
    tc = ties.tie_classes(vals, q)
    assert np.all(np.isfinite(tc.spans)) and np.all(tc.spans <= q) and not tc.wide and tc.wide_classes == 0

    # Equal infinities still have finite 0.0 span.
    tc_inf = ties.tie_classes([np.inf, 1.0, np.inf, -np.inf, -np.inf], 0.5)
    assert np.all(np.isfinite(tc_inf.spans))

    # A01-12: truncate(limit<=0), _exact_key numpy/tuple floats, motion(unknown).
    tc3 = ties.tie_classes([1.0, 1.0, 1.0], 0.1)
    assert ties.truncate(["a", "b", "c"], tc3, limit=0) == []
    assert ties.truncate(["a", "b", "c"], tc3, limit=-2) == []

    with pytest.raises(TypeError, match="floats"):
        ties.tie_classes([1.0, 1.0], 0.1, content=[np.float32(1.5), np.float32(1.2)])
    with pytest.raises(TypeError, match="floats"):
        ties.tie_classes([1.0, 1.0], 0.1, content=[(1, (2, 1.5)), (1, (2, 1.2))])
    with pytest.raises(KeyError):
        ties.motion("nonexistent_kind")

    # A01-16: singleton fast path validates secondary keys and preserves order.
    with pytest.raises(TypeError, match="floats"):
        ties.tie_classes([0.0, 10.0, 20.0], 0.1, secondary=[1.5, 2.5, 3.5])
    tc_single = ties.tie_classes([20.0, 0.0, 10.0], 0.1, content=["c", "a", "b"])
    assert tc_single.order.tolist() == [1, 2, 0]


def test_a01_04_a01_08_a01_09_a01_15_a01_19_numerics_fixes_and_speedups():
    # A01-08: weights require explicit axis.
    with pytest.raises(ValueError, match="weights require an explicit axis"):
        numerics.ordered_sum(np.array([1.0, 2.0, 3.0]), weights=np.array([10.0, 20.0, 30.0]))

    # A01-09: log_add(+inf, +inf) == +inf while preserving NaN propagation.
    assert numerics.log_add(math.inf, math.inf) == math.inf
    assert numerics.log_add.py_func(math.inf, math.inf) == math.inf
    assert numerics.log_add(-math.inf, math.inf) == math.inf
    assert math.isnan(numerics.log_add(math.inf, math.nan))
    assert math.isnan(numerics.log_add(math.nan, -math.inf))

    # A01-04 & A01-15: 1D (C, F, strided, empty, cancellation fallback) and 2D row/col (weighted/unweighted).
    rng = np.random.default_rng(9)
    vec = rng.normal(0.0, 10.0, size=5_000)
    # Exact math.fsum agreement by construction (certified TwoSum + expansion_sum fallback).
    np.testing.assert_allclose(numerics.ordered_sum(vec), math.fsum(vec.tolist()), rtol=1e-9, atol=1e-10)
    assert numerics.ordered_sum(np.empty(0, dtype=np.float64)) == 0.0

    # Exact cancellation forces uncertified fallback to math.fsum / _fsum_row.
    cancel = np.array([1e16, 1.0, -1e16], dtype=np.float64)
    np.testing.assert_allclose(numerics.ordered_sum(cancel), 1.0, rtol=1e-9, atol=1e-10)

    # Non-finite exceptions match math.fsum.
    with pytest.raises(ValueError, match="-inf \\+ inf"):
        numerics.ordered_sum(np.array([math.inf, -math.inf]))
    with pytest.raises(OverflowError):
        numerics.ordered_sum(np.array([1e308, 1e308, -1e308]))

    # 2D C-order axis=1 (contiguous row path) & axis=0 (unweighted & weighted), including read-only.
    mat = rng.normal(0.0, 5.0, size=(64, 128))
    w_row = rng.normal(0.0, 2.0, size=128)
    w_col = rng.normal(0.0, 2.0, size=64)
    mat_ro = mat.copy()
    mat_ro.flags.writeable = False

    ref_r = np.array([math.fsum(mat[i].tolist()) for i in range(64)])
    ref_rw = np.array([math.fsum((mat[i] * w_row).tolist()) for i in range(64)])
    ref_c = np.array([math.fsum(mat[:, j].tolist()) for j in range(128)])
    ref_cw = np.array([math.fsum((mat[:, j] * w_col).tolist()) for j in range(128)])

    np.testing.assert_allclose(numerics.ordered_sum(mat_ro, axis=1), ref_r, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(numerics.ordered_sum(mat_ro, axis=-1, weights=w_row), ref_rw, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(numerics.ordered_sum(mat_ro, axis=0), ref_c, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(numerics.ordered_sum(mat_ro, axis=0, weights=w_col), ref_cw, rtol=1e-9, atol=1e-10)

    # F-order ND axis=None and strided 1D axis=None.
    mat_f = np.asfortranarray(mat)
    np.testing.assert_allclose(numerics.ordered_sum(mat_f), math.fsum(mat.ravel().tolist()), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(numerics.ordered_sum(vec[::3]), math.fsum(vec[::3].tolist()), rtol=1e-9, atol=1e-10)

    # A01-19: dead log_sum removed.
    assert not hasattr(numerics, "log_sum")
    assert "log_sum" not in numerics.__all__
    assert not hasattr(files, "placement_lock_path")


def test_a01_13_a01_14_a01_18_random_and_kernels_fixes(tmp_path, monkeypatch):
    # A01-13: NumPy integers and bools match Python ints/bools in bootstrap_seed.
    assert cr.bootstrap_seed([100, 200, True, "lbl"]) == cr.bootstrap_seed(
        [np.int64(100), np.int32(200), np.bool_(True), "lbl"]
    )

    # A01-18: dead streams, bootstrap_multiplicities, and core/parameters.py removed.
    assert not hasattr(cr, "bootstrap_multiplicities")
    for dead in (
        "pedigree.bootstrap",
        "pedigree.relationship.reference",
        "pedigree.family_transmission.starts",
        "pedigree.order.chain",
        "templates.example",
    ):
        assert dead not in cr.STREAMS
        with pytest.raises(ValueError, match="unknown random stream"):
            cr.stream(dead, seed=1)
    # core.parameters was reinstated in v4.46.0 (A38-B10) as a pure-stdlib leaf helper.
    importlib.import_module("haplotype_reconstruction.core.parameters")

    # Collapsed sample-keyed simulation streams stay distinct and deterministic.
    draws = {
        name: cr.stream(name, seed=42, key="S1").integers(0, 10**9)
        for name in (
            "simulation.exogenous_level",
            "simulation.contamination_level",
            "simulation.duplicate_level",
            "simulation.library_error",
        )
    }
    assert len(set(draws.values())) == 4
    assert draws["simulation.exogenous_level"] == cr.stream("simulation.exogenous_level", seed=42, key="S1").integers(
        0, 10**9
    )

    # A01-14: enable_caches(None) disables active FunctionCaches and clears CACHE_DIR.
    prev_dir = getattr(numba.config, "CACHE_DIR", "")
    prev_enabled = kernels._CACHES_ENABLED
    prev_enabled_dir = kernels._ENABLED_CACHE_DIR
    try:
        cache_dir = tmp_path / "nb_cache"
        kernels.enable_caches(cache_dir)
        assert isinstance(numerics.log_add._cache, FunctionCache)
        kernels.enable_caches(None)
        assert isinstance(numerics.log_add._cache, NullCache)
        assert numba.config.CACHE_DIR == ""
        kernels.enable_caches()
        assert kernels._ENABLED_CACHE_DIR == ""
        kernels.enable_caches(None)
    finally:
        if prev_enabled:
            kernels.enable_caches(prev_enabled_dir if prev_enabled_dir else prev_dir)
        else:
            kernels.enable_caches(None)
            numba.config.CACHE_DIR = prev_dir

    # A01-14: _compile_lock closes fd if BaseException interrupts flock.
    closed_fds: list[int] = []
    real_close = os.close

    def spy_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    def interrupt_flock(fd, op):
        raise KeyboardInterrupt("simulated interrupt")

    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(fcntl, "flock", interrupt_flock)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        with kernels._compile_lock(str(tmp_path / "k.lock")):
            pass
    assert len(closed_fds) == 1


# ---------------------------------------------------------------------------
# A02: store/ fixes, speedups & cleanups
# ---------------------------------------------------------------------------


def test_a02_01_inode_reuse_resets_stale_index_via_file_identity(tmp_path):
    target = tmp_path / "c1.ckpt"

    def _make_bytes(name: str, key: str, payload: dict) -> bytes:
        src = tmp_path / f"tpl_{name}.ckpt"
        if src.exists():
            src.unlink()
        container.forget_index(src)
        container.CheckpointFile(src, kind="contig", name="c1").put(key, payload)
        data = src.read_bytes()
        src.unlink()
        container.forget_index(src)
        return data

    # Deterministic check: replace container IN-PLACE (guaranteeing identical st_dev & st_ino!)
    # for shorter, longer, and same-size replacements with distinct 16-byte file_identity.
    for case, old_pay, new_pay in [
        ("shorter", {"arr": np.arange(2000, dtype=np.int64)}, {"v": 7}),
        ("longer", {"v": 1}, {"arr": np.arange(3000, dtype=np.int64)}),
        ("same_size", {"val": 1111}, {"val": 2222}),
    ]:
        if target.exists():
            target.unlink()
        container.forget_index(target)
        reader = container.CheckpointFile(target, kind="contig", name="c1")
        reader.put("old_key", old_pay)
        old_stat = os.stat(target)
        assert reader.keys() == ("old_key",)

        new_bytes = _make_bytes(case, "new_key", new_pay)
        # Overwrite exact same inode (same st_dev, same st_ino), bumping mtime_ns/ctime_ns if equal.
        with open(target, "wb") as fh:
            fh.write(new_bytes)
        new_stat = os.stat(target)
        assert (new_stat.st_dev, new_stat.st_ino) == (old_stat.st_dev, old_stat.st_ino)
        if case == "same_size" and new_stat.st_mtime_ns == old_stat.st_mtime_ns:
            os.utime(target, ns=(new_stat.st_atime_ns, new_stat.st_mtime_ns + 1_000_000))

        assert reader.keys() == ("new_key",)
        assert not reader.has("old_key")
        assert reader.has("new_key")
        reader.put("k3", {"ok": case})
        assert reader.keys() == ("k3", "new_key")
        assert reader.get("k3") == {"ok": case}


def test_a02_02_zero_byte_existing_file_rejected_without_corruption(tmp_path):
    p = tmp_path / "empty.ckpt"
    p.write_bytes(b"")
    f = container.CheckpointFile(p, kind="contig", name="c0")
    with pytest.raises(ValueError, match="empty file"):
        f.put("k1", {"a": 1})
    assert p.read_bytes() == b""
    with pytest.raises(ValueError, match="empty file"):
        f.put_many([("k1", {"a": 1}), ("k2", {"b": 2})])
    assert p.read_bytes() == b""


def test_a02_03_torn_refuses_mid_file_corruption_and_protects_later_records(tmp_path):
    trailer_size = container._TRAILER.size + container._U32.size

    # Case 1: Zeroed first 52 bytes of middle single record k2, followed by intact k3.
    p1 = tmp_path / "mid_zero52.ckpt"
    f1 = container.CheckpointFile(p1, kind="contig", name="c1")
    f1.put("k1", {"v": 1})
    i2 = f1.put("k2", {"v": 2})
    f1.put("k3", {"v": 3})
    raw1 = bytearray(p1.read_bytes())
    raw1[i2.offset : i2.offset + 52] = bytes(52)
    p1.write_bytes(raw1)
    container.forget_index(p1)
    with open(p1, "rb") as fh:
        assert container._torn(fh.fileno(), i2.offset, len(raw1), i2.seq) is False
    with pytest.raises(ValueError, match="refusing to truncate"):
        container.CheckpointFile(p1, kind="contig", name="c1").put("k4", {"v": 4})
    assert p1.stat().st_size == len(raw1)

    # Case 2: Zeroed 32-byte trailer of middle single record k2, followed by intact k3.
    p2 = tmp_path / "mid_single_zero_tr.ckpt"
    f2 = container.CheckpointFile(p2, kind="contig", name="c1")
    f2.put("k1", {"v": 1})
    j2 = f2.put("k2", {"v": 2})
    f2.put("k3", {"v": 3})
    raw2 = bytearray(p2.read_bytes())
    raw2[j2.payload_end : j2.payload_end + trailer_size] = bytes(trailer_size)
    p2.write_bytes(raw2)
    container.forget_index(p2)
    with open(p2, "rb") as fh:
        assert container._torn(fh.fileno(), j2.offset, len(raw2), j2.seq) is False
    with pytest.raises(ValueError, match="refusing to truncate"):
        container.CheckpointFile(p2, kind="contig", name="c1").put("k4", {"v": 4})
    assert p2.stat().st_size == len(raw2)

    # Case 3: Zeroed 32-byte trailer of middle batch record, followed by intact k4.
    p3 = tmp_path / "mid_batch_zero_tr.ckpt"
    f3 = container.CheckpointFile(p3, kind="contig", name="c1")
    f3.put("k1", {"v": 1})
    b_infos = f3.put_many([("b1", {"a": 1}), ("b2", {"b": 2})])
    batch_end = p3.stat().st_size
    f3.put("k4", {"v": 4})
    raw3 = bytearray(p3.read_bytes())
    raw3[batch_end - trailer_size : batch_end] = bytes(trailer_size)
    p3.write_bytes(raw3)
    container.forget_index(p3)
    with open(p3, "rb") as fh:
        assert container._torn(fh.fileno(), b_infos[0].offset, len(raw3), b_infos[0].seq) is False
    with pytest.raises(ValueError, match="refusing to truncate"):
        container.CheckpointFile(p3, kind="contig", name="c1").put("k5", {"v": 5})
    assert p3.stat().st_size == len(raw3)


def test_a02_04_namespaced_file_isolates_namespaces_and_validates_namespace(tmp_path):
    for bad_ns in ("", "a/b", "a\\b", ".", ".."):
        with pytest.raises(ValueError, match="invalid checkpoint namespace"):
            namespace.StoreLocation(str(tmp_path), bad_ns, keys=("pedigree",), manifest_fields={})

    p = tmp_path / "run.ckpt"
    loc_a = namespace.StoreLocation(str(tmp_path), "nsA", keys=("pedigree",), manifest_fields={})
    loc_b = namespace.StoreLocation(str(tmp_path), "nsB", keys=("pedigree",), manifest_fields={})
    fa = namespace.NamespacedFile(p, location=loc_a, kind="run")
    fb = namespace.NamespacedFile(p, location=loc_b, kind="run")

    fa.put("pedigree", {"owner": "A"})
    assert fb.has("analysis/nsA/pedigree") is False
    assert fb.info("analysis/nsA/pedigree") is None
    with pytest.raises(KeyError):
        fb.get("analysis/nsA/pedigree")
    with pytest.raises(ValueError, match="reserved namespace prefix"):
        fb.put("analysis/nsA/pedigree", {"owner": "CORRUPTED"})
    with pytest.raises(ValueError, match="reserved namespace prefix"):
        fb.put_many([("analysis/nsA/pedigree", {"owner": "CORRUPTED"})])
    with pytest.raises(ValueError, match="reserved namespace prefix"):
        protocol.publish(fb, "analysis/nsA/pedigree", "a" * 64, {"owner": "CORRUPTED"})
    assert fa.get("pedigree") == {"owner": "A"}


def test_a02_05_a02_16_index_thread_safe_and_no_sync_lock(tmp_path):
    path = str(tmp_path / "same.ckpt")
    container.forget_index(path)
    barrier = threading.Barrier(8)
    ids: list[int] = [0] * 8

    def worker(i: int):
        barrier.wait()
        ids[i] = id(container._index(path))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(ids)) == 1
    assert not hasattr(container._index(path), "sync_lock")


def test_a02_06_slices_zero_row_sample_tiles_and_gather_validation(tmp_path):
    p = tmp_path / "slices.ckpt"
    f = container.CheckpointFile(p, kind="contig", name="c1")
    arr = np.arange(40, dtype=np.int32).reshape(4, 10)
    f.put("rec", {"zero_rows": np.empty((0, 10), dtype=np.float32), "normal": arr})
    with f.open_arrays("rec", ("zero_rows", "normal")) as reader:
        assert list(reader["zero_rows"].sample_tiles(slice(0, 0), 4)) == []
        # Valid 1D boolean mask selects matching columns (matches NumPy indexing).
        mask = np.array([True, False, True, False, False, False, False, False, False, True])
        got = reader["normal"].gather(slice(0, 2), mask)
        np.testing.assert_array_equal(got, arr[0:2][:, mask])  # exact: stored and read back
        # Empty Python list works.
        assert reader["normal"].gather(slice(0, 2), []).shape == (2, 0)
        # Wrong-length boolean mask raises IndexError.
        with pytest.raises(IndexError, match="boolean column mask length"):
            reader["normal"].gather(slice(0, 2), np.array([True, False]))
        # Float column indices raise TypeError instead of silently truncating.
        with pytest.raises(TypeError, match="integers or a boolean mask"):
            reader["normal"].gather(slice(0, 2), np.array([1.9, 2.7]))


def test_a02_07_a02_14_identity_import_module_and_editable_stat_cache(tmp_path):
    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "target.py").write_text("VALUE = 1\n")
    (pkg / "bare.py").write_text("from importlib import import_module\ndef f(): return import_module('mypkg.target')\n")
    (pkg / "kw.py").write_text("import importlib\ndef f(): return importlib.import_module(name='mypkg.target')\n")
    (pkg / "rel.py").write_text(
        "import importlib\ndef f(): return importlib.import_module('.target', package='mypkg')\n"
    )
    for mod in ("bare", "kw", "rel"):
        closure = identity.dependency_closure((mod,), package_root=pkg)
        assert "mypkg.target" in closure

    # Stat-validated editable cache returns identical CodeIdentity without re-reading unchanged files.
    c1 = identity.code_dependency_identity(("store.progress",))
    c2 = identity.code_dependency_identity(("store.progress",))
    assert c1 == c2


def test_a02_08_unit_progress_clear_removes_orphan_tmp_when_unwritten(tmp_path):
    up = progress.UnitProgress(tmp_path / "c1.ckpt", "selection/block/0", "ident123", interval=300.0)
    os.makedirs(os.path.dirname(up.state_path), exist_ok=True)
    orphan = Path(up.state_path + ".host.1234.5678.deadbeef.tmp")
    orphan.write_bytes(b"partial")
    assert up.take("outer") is None
    assert up._written is False
    up.clear()
    assert not orphan.exists()


def test_a02_09_cached_payload_identity_checks_st_dev(tmp_path, monkeypatch):
    src = tmp_path / "input.vcf"
    src.write_text("##fileformat=VCFv4.2\n")
    f = container.CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    calls = 0

    def compute():
        nonlocal calls
        calls += 1
        return "d" * 64

    got1 = protocol.cached_payload_identity(f, src, compute)
    assert got1 == "d" * 64 and calls == 1
    cached = f.get("input/payload-cache")
    assert cached["source_dev"] == src.stat().st_dev
    # Source dict keys stay compatible with stages/inputs/sources.py.
    assert set(cached["source"]) == {"path", "size", "mtime_ns", "ino", "ctime_ns"}

    # Cache hit when st_dev matches.
    assert protocol.cached_payload_identity(f, src, compute) == "d" * 64 and calls == 1

    # Simulated st_dev mismatch forces recomputation rather than trusting stale cache.
    real_stat = Path.stat

    class _FakeStat:
        def __init__(self, st, dev):
            self._st = st
            self.st_dev = dev

        def __getattr__(self, name):
            return getattr(self._st, name)

    monkeypatch.setattr(Path, "stat", lambda self, *a, **kw: _FakeStat(real_stat(self, *a, **kw), 999_999_999))
    assert protocol.cached_payload_identity(f, src, compute) == "d" * 64 and calls == 2


_MP_GC_SCRIPT = """
import sys, numpy as np
from haplotype_reconstruction.store import container, protocol
path, wid, n_items = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
f = container.CheckpointFile(path, kind="contig", name="c1")
arr = np.full((8, 16), wid, dtype=np.int32)
for i in range(n_items):
    info = protocol.publish(f, f"w/{wid}/{i}", f"{wid:032x}{i:032x}", {"w": wid, "i": i, "arr": arr})
    assert info.key == f"w/{wid}/{i}"
dup = protocol.publish(f, f"w/{wid}/0", f"{wid:032x}{0:032x}", {"w": wid, "i": 0, "arr": arr})
assert dup.key == f"w/{wid}/0"
try:
    protocol.publish(f, f"w/{wid}/0", "f" * 64, {"w": wid, "i": 0})
except container.CheckpointMismatch:
    pass
else:
    raise AssertionError("expected CheckpointMismatch")
"""


def test_a02_10_recovered_duplicates_and_multiprocess_group_commit(tmp_path, monkeypatch):
    # 1. A fresh process has no proof of durability. Sync once, then reuse that proof.
    p = tmp_path / "dup.ckpt"
    f = container.CheckpointFile(p, kind="contig", name="c1")
    protocol.publish(f, "k1", "a" * 64, {"v": 1})
    container.forget_index(p)

    fsync_calls: list[int] = []
    real_fsync = container._fsync
    monkeypatch.setattr(container, "_fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1])

    protocol.publish(f, "k1", "a" * 64, {"v": 1})
    assert len(fsync_calls) == 1
    protocol.publish(f, "k1", "a" * 64, {"v": 1})
    assert len(fsync_calls) == 1

    st = store_mod.CheckpointStore(tmp_path / "st_bind")
    st.bind_layout()
    container.forget_index(st.run.path)
    fsync_calls.clear()
    st.bind_layout()
    assert len(fsync_calls) == 1
    st.bind_layout()
    assert len(fsync_calls) == 1
    monkeypatch.undo()

    # 2. Multi-process concurrent publish exercises group commit with conflicts, duplicates, and zero leftovers.
    pm = tmp_path / "mp_gc.ckpt"
    f0 = container.CheckpointFile(pm, kind="contig", name="c1")
    f0.put("seed", {"ok": True})
    procs = [subprocess.Popen([sys.executable, "-c", _MP_GC_SCRIPT, str(pm), str(w), "5"]) for w in range(8)]
    codes = [proc.wait(timeout=60) for proc in procs]
    assert codes == [0] * 8
    container.forget_index(pm)
    keys = f0.keys()
    assert len(keys) == 1 + 8 * 5
    for w in range(8):
        for i in range(5):
            rec = protocol.resume(f0, f"w/{w}/{i}", f"{w:032x}{i:032x}")
            assert rec is not None and rec.payload["w"] == w and rec.payload["i"] == i
            np.testing.assert_array_equal(rec.payload["arr"], np.full((8, 16), w, dtype=np.int32))
    assert not [name for name in os.listdir(tmp_path) if ".gc." in name]


def test_a02_11_codec_clevel_1_itemsize_typesize_and_legacy_decode_compat(tmp_path):
    assert codec.CLEVEL == 1
    assert codec.FAST_CLEVEL == 1

    # Verify Blosc2 chunks record the true array itemsize (1, 2, 4, 8) and roundtrip losslessly.
    cases = {
        "u8": np.arange(4096, dtype=np.uint8),
        "u16": np.arange(4096, dtype=np.uint16),
        "f32": np.linspace(0.0, 1.0, 4096, dtype=np.float32),
        "f64": np.linspace(0.0, 1.0, 4096, dtype=np.float64),
        "be_f4": np.array([1.25, 2.5, 3.75, 4.5], dtype=">f4"),
        "odd_i8": np.arange(13, dtype=np.int8),
    }
    for name, arr in cases.items():
        p = tmp_path / f"{name}{codec.PAYLOAD_SUFFIX}"
        codec.write_payload(p, {"x": arr})
        got = codec.read_payload(p)["x"]
        assert got.dtype == arr.dtype and got.shape == arr.shape
        np.testing.assert_array_equal(got, arr)  # exact: stored and read back

    # Check chunk typesize directly for a single-buffer payload.
    p_f32 = tmp_path / f"f32{codec.PAYLOAD_SUFFIX}"
    raw_file = p_f32.read_bytes()
    # Skip standalone header (24B) + n_bufs (4B) + buf_desc (9B) + n_chunks (4B) + chunk_desc (20B)
    chunk_off = codec._HEADER.size + 4 + 9 + 4
    _rsize, csize, _crc = codec._CHUNK_DESC.unpack_from(raw_file, chunk_off)
    blob = raw_file[chunk_off + codec._CHUNK_DESC.size : chunk_off + codec._CHUNK_DESC.size + csize]
    # Byte 3 of a Blosc2 header is typesize.
    assert blob[3] == 4

    # Backward read compatibility: chunks compressed with legacy clevel=5, typesize=8 decode identically.
    src = np.arange(1024, dtype=np.float32)
    legacy_blob = blosc2.compress2(
        memoryview(src).cast("B"),
        cparams=blosc2.CParams(nthreads=1, clevel=5, codec=blosc2.Codec.ZSTD, typesize=8),
    )
    dst = np.empty(src.nbytes, dtype=np.uint8)
    codec._decompress_into(legacy_blob, dst, 1, "legacy")
    np.testing.assert_array_equal(np.frombuffer(dst, dtype=np.float32), src)  # exact: stored and read back


def test_a02_12_a02_15_a02_17_decode_items_zero_alloc_out_claim_and_cleanups(tmp_path, monkeypatch):
    # A02-15 & A02-17: dead RecordScope and _SCOPED_CHECK / _record_check removed.
    assert not hasattr(store_mod, "RecordScope")
    assert "RecordScope" not in store_mod.__all__
    assert not hasattr(codec, "_SCOPED_CHECK")
    assert not hasattr(codec, "_record_check")

    # A02-12: metadata_only and non-array decode_items never scan buffer groups or allocate np.empty placeholders.
    f = container.CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    a = np.arange(1024, dtype=np.int32)
    b = np.arange(2048, dtype=np.float32)
    d = "b" * 64
    protocol.publish(f, "rec", d, {"meta": "hello", "a": a, "b": b})

    group_scans = 0
    real_headers = codec._buffer_group_headers

    def spy_headers(*args, **kwargs):
        nonlocal group_scans
        group_scans += 1
        return real_headers(*args, **kwargs)

    monkeypatch.setattr(codec, "_buffer_group_headers", spy_headers)
    meta = protocol.publication_metadata(f, "rec", ("meta",))
    assert meta is not None and meta.fields == {"meta": "hello"} and group_scans == 0
    assert protocol.is_complete(f, {"rec": d}) is True and group_scans == 0
    monkeypatch.undo()

    # A02-12: out= on packed group copies directly into caller target without intermediate _aligned_buffer copy.
    allocs: list[int] = []
    real_aligned = codec._aligned_buffer
    monkeypatch.setattr(codec, "_aligned_buffer", lambda n: (allocs.append(n), real_aligned(n))[1])
    target = np.empty_like(a)
    got = protocol.read_items(f, "rec", d, ("a",), out={"a": target})
    assert got is not None and got.payload["a"] is target
    np.testing.assert_array_equal(target, a)  # exact: stored and read back
    assert len(allocs) == 1  # only 1 allocation for packed backing; 0 intermediate detached copy!
    monkeypatch.undo()

    # A02-12: claim(blocking=True) on already-complete record creates no .claim file.
    with protocol.claim(f, "rec", d, blocking=True) as needed:
        assert needed is False
    assert not list(tmp_path.glob("*.claim"))

    # A02-12: is_complete on multiple records verifies all without copying full index dict.
    protocol.publish(f, "rec2", "c" * 64, {"x": 2})
    assert protocol.is_complete(f, {"rec": d, "rec2": "c" * 64}) is True
    assert protocol.is_complete(f, {"rec": d, "missing": "e" * 64}) is False
    with pytest.raises(container.CheckpointMismatch):
        protocol.is_complete(f, {"missing": "e" * 64, "rec2": "0" * 64})


def test_a02_13_slotted_record_info_lazy_written_utc_and_status_index(tmp_path):
    f = container.CheckpointFile(tmp_path / "c1.ckpt", kind="contig", name="c1")
    info = f.put("k1", {"x": 1})
    assert not hasattr(info, "__dict__")  # slots=True
    assert isinstance(info._written, float)
    utc = info.written_utc
    assert utc.endswith("Z") and "T" in utc

    # Roundtrip through pickle and status_index.save_index / load_index.
    assert pickle.loads(pickle.dumps(info)) == info
    status_index.save_index(f)
    container.forget_index(f.path)
    status_index.load_index(f)
    loaded = container._index(f.path).records["k1"]
    assert isinstance(loaded._written, str)
    assert loaded == info
    assert hash(loaded) == hash(info)


def _strict_ndarray_reconstruct(arr):
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Expected ndarray, got {type(arr).__name__}")
    return arr


class _StrictNdarrayWrap:
    def __init__(self, arr):
        self.arr = arr

    def __reduce__(self):
        return (_strict_ndarray_reconstruct, (self.arr,))


def _gc_leader_worker(path_str: str, ready_ev, go_ev) -> None:
    import fcntl
    import time

    cf_leader = container.CheckpointFile(path_str, kind="contig", name="c1")
    fd = os.open(path_str, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    ready_ev.set()
    go_ev.wait(timeout=5.0)
    time.sleep(0.05)
    try:
        with cf_leader.encode({"v": "leader"}) as enc:
            cf_leader._execute_group_locked(
                fd,
                container._index(os.path.abspath(path_str)),
                (("k_ldr", "k_ldr", None, enc),),
                False,
                sweep_peers=True,
            )
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_adv1_p2_group_commit_peer_lagging_st_size_and_selective_unpickler_fallback(tmp_path, monkeypatch):
    """ADV-1 P2 #5/#7: _commit_group peer path refreshes index past leader commit under lagging st_size;
    _SelectiveUnpickler falls back cleanly to zero-stride ndarray placeholders for strict __reduce__ wrappers."""
    import multiprocessing as mp

    # P2 #5: peer read-your-own-writes under lagging os.stat().st_size.
    p = tmp_path / "gc_lag.ckpt"
    cf_peer = container.CheckpointFile(p, kind="contig", name="c1")
    cf_peer.put("k0", {"v": 0})
    size_after_k0 = p.stat().st_size

    ctx = mp.get_context("spawn")
    ready_ev = ctx.Event()
    go_ev = ctx.Event()
    proc = ctx.Process(target=_gc_leader_worker, args=(str(p), ready_ev, go_ev))
    proc.start()
    try:
        assert ready_ev.wait(timeout=5.0)
        real_stat = os.stat

        def lagging_stat(path, *args, **kwargs):
            st = real_stat(path, *args, **kwargs)
            if Path(path) == p:
                class _LagStat:
                    def __getattr__(self, name):
                        return size_after_k0 if name == "st_size" else getattr(st, name)

                return _LagStat()
            return st

        go_ev.set()
        monkeypatch.setattr(os, "stat", lagging_stat)
        cf_peer.put("k1", {"v": 1})
        assert cf_peer.has("k1") is True
        assert cf_peer.get("k1") == {"v": 1}
        monkeypatch.undo()
    finally:
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.terminate()
    assert proc.exitcode == 0

    # P2 #7: unselected custom object requiring isinstance(arr, np.ndarray) in __reduce__.
    cf_sel = container.CheckpointFile(tmp_path / "strict_wrap.ckpt", kind="contig", name="c1")
    sel_arr = np.arange(6, dtype=np.int64)
    cf_sel.put("rec", {"meta": 42, "sel": sel_arr, "heavy": _StrictNdarrayWrap(np.arange(16, dtype=np.float64))})
    got = cf_sel.get("rec", items=("meta", "sel"))
    assert got["meta"] == 42
    np.testing.assert_array_equal(got["sel"], sel_arr)  # exact: stored and read back


def test_a32_16_fast_import_records_prefix_truncation_and_statement_walk_parity():
    """A32-16: prefix-truncated statement-only _import_records matches full AST walk on edge cases and live code."""
    import ast

    def _ref_records(text: str, restricted: bool) -> set[tuple]:
        tree = ast.parse(text)
        nodes: list[ast.AST] = []
        todo: list[ast.AST] = [tree]
        while todo:
            node = todo.pop()
            nodes.append(node)
            if restricted and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.If) and identity._is_type_checking(node.test):
                todo.extend(node.orelse)
                continue
            todo.extend(ast.iter_child_nodes(node))
        out: set[tuple] = set()
        for node in nodes:
            if isinstance(node, ast.Import):
                out.add(("import", tuple(a.name for a in node.names)))
            elif isinstance(node, ast.ImportFrom):
                out.add(("from", node.module or "", node.level, tuple(a.name for a in node.names)))
            elif isinstance(node, ast.Call) and (
                (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
                or (isinstance(node.func, ast.Name) and node.func.id == "import_module")
            ):
                name_node = node.args[0] if node.args else None
                pkg_node = node.args[1] if len(node.args) >= 2 else None
                for kw in node.keywords:
                    if kw.arg == "name":
                        name_node = kw.value
                    elif kw.arg == "package":
                        pkg_node = kw.value
                if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
                    pkg = (
                        pkg_node.value
                        if isinstance(pkg_node, ast.Constant) and isinstance(pkg_node.value, str)
                        else None
                    )
                    out.add(("call", name_node.value, pkg))
        return out

    cases = (
        "x = 1\ndef no_imports():\n    return x\n",
        's = """\nimport fake\ndef not_real():\n    pass\n"""\nimport os\n',
        'import os\ns = """\nimport fake_later\nnot_a_stmt = 1\n"""\nx = 2\n',
        '@tag("import")\ndef f():\n    return 1\n',
        "from os import \\\n    path\nx = 1\n",
        "from os import (\n    path,\n    sep,\n)\ndef f():\n    return 1\n",
        (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    import fake_tc\nelse:\n    import os\ndef g(): pass\n"
        ),
        "try:\n    import a\nexcept Exception:\n    import b\nelse:\n    import c\nfinally:\n    import d\nx = 1\n",
        "match x:\n    case 1:\n        import a\n    case _:\n        import b\ny = 2\n",
        (
            "import importlib\ndef f():\n"
            "    return importlib.import_module(name='.sub', package='pkg')\ndef big():\n    return 1\n"
        ),
        "# café\nimport os\nx = 'αβγ'\n",
    )
    for src in cases:
        for restricted in (False, True):
            assert set(identity._import_records(src, restricted, "<test>")) == _ref_records(src, restricted)

    # Also verify exact parity on representative live package modules (including root __init__.py).
    for rel in ("__init__.py", "core/kernels.py", "store/identity.py", "stages/pedigree/records.py"):
        src = (identity.PACKAGE_ROOT / rel).read_text()
        for restricted in (False, True):
            assert set(identity._import_records(src, restricted, rel)) == _ref_records(src, restricted)


def test_a02_18_format2_crc_truncation_bitflip_and_format1_rejection(tmp_path, monkeypatch):
    """A02-18: Format-2 single-write whole-record CRC, 1 fdatasync, rolled spool, bitflip rejection & Format-1 refusal."""
    import random
    import struct
    import zlib

    assert container.CONTAINER_VERSION == 2

    # 1. _crc32_combine matches zlib.crc32(a + b) across empty, small, and varied payload lengths.
    prng = random.Random(42)
    for la, lb in [(0, 0), (0, 17), (17, 0), (1, 1), (7, 13), (64, 129), (1024, 4097)]:
        a = prng.randbytes(la)
        b = prng.randbytes(lb)
        assert container._crc32_combine(zlib.crc32(a), zlib.crc32(b), lb) == zlib.crc32(a + b)
    for _ in range(100):
        a = prng.randbytes(prng.randint(0, 512))
        b = prng.randbytes(prng.randint(0, 512))
        assert container._crc32_combine(zlib.crc32(a), zlib.crc32(b), len(b)) == zlib.crc32(a + b)

    # 2. Single put and put_many execute exactly 1 _fsync on an existing container.
    p = tmp_path / "f2.ckpt"
    f = container.CheckpointFile(p, kind="contig", name="c1")
    f.put("seed", {"v": 0})
    calls: list[int] = []
    real_fsync = container._fsync
    monkeypatch.setattr(container, "_fsync", lambda fd: (calls.append(fd), real_fsync(fd))[1])
    info_s = f.put("single", {"arr": np.arange(32, dtype=np.int32)})
    assert len(calls) == 1
    calls.clear()
    infos_b = f.put_many([("b0", {"x": 1}), ("b1", {"y": np.arange(16, dtype=np.float64)})])
    assert len(calls) == 1
    monkeypatch.undo()

    # 3. Mid-record payload bitflip in both single and batch records is rejected by whole-record CRC (never truncated).
    raw = p.read_bytes()
    for tag, flip_pos, rec_off, rec_seq in (
        ("single_mid", info_s.payload_offset + info_s.stored_bytes // 2, info_s.offset, info_s.seq),
        ("batch_mid", infos_b[0].payload_offset + infos_b[0].stored_bytes // 2, infos_b[0].offset, infos_b[0].seq),
    ):
        corrupt = bytearray(raw)
        corrupt[flip_pos] ^= 0x04
        cp = tmp_path / f"{tag}.ckpt"
        cp.write_bytes(bytes(corrupt))
        cf = container.CheckpointFile(cp, kind="contig", name="c1")
        container.forget_index(cf.path)
        with pytest.raises(ValueError, match="record CRC mismatch"):
            cf.keys()
        with pytest.raises(ValueError, match="record CRC mismatch"):
            cf.put("after", {"v": 9})
        with open(cp, "rb") as fh:
            assert container._torn(fh.fileno(), rec_off, len(corrupt), rec_seq) is False
        assert cp.stat().st_size == len(corrupt)

    # 4. Rolled-to-disk SpooledTemporaryFile fallback round-trips cleanly for single and batch records.
    monkeypatch.setattr(container, "_SPOOL_BYTES", 64)
    pr = tmp_path / "rolled.ckpt"
    fr = container.CheckpointFile(pr, kind="contig", name="c1")
    big_a = np.arange(2000, dtype=np.int64)
    big_b = np.linspace(0.0, 1.0, 2000, dtype=np.float64)
    fr.put("big_single", {"a": big_a})
    fr.put_many([("big_b0", {"a": big_a + 1}), ("big_b1", {"b": big_b})])
    container.forget_index(pr)
    np.testing.assert_array_equal(fr.get("big_single")["a"], big_a)  # exact: stored and read back
    np.testing.assert_array_equal(fr.get("big_b0")["a"], big_a + 1)  # exact: stored and read back
    np.testing.assert_array_equal(fr.get("big_b1")["b"], big_b)  # exact: stored and read back
    monkeypatch.undo()

    # 5. Truncation at every byte offset of a single record and a multi-record batch recovers committed records.
    ps = tmp_path / "trunc_src.ckpt"
    fs = container.CheckpointFile(ps, kind="contig", name="c1")
    fs.put("base", {"ok": True})
    base_len = ps.stat().st_size
    fs.put("rec", {"k": "v", "n": np.arange(12, dtype=np.int32)})
    single_raw = ps.read_bytes()
    pb = tmp_path / "batch_src.ckpt"
    fb = container.CheckpointFile(pb, kind="contig", name="c1")
    fb.put("base", {"ok": True})
    batch_base = pb.stat().st_size
    fb.put_many([("m0", {"i": 0}), ("m1", {"i": 1})])
    batch_raw = pb.read_bytes()
    pt = tmp_path / "trunc_work.ckpt"
    monkeypatch.setattr(container, "_fsync", lambda _fd: None)
    for full, prefix_len in ((single_raw, base_len), (batch_raw, batch_base)):
        for cut in range(prefix_len + 1, len(full)):
            pt.write_bytes(full[:cut])
            ft = container.CheckpointFile(pt, kind="contig", name="c1")
            container.forget_index(pt)
            assert ft.keys() == ("base",)
            with pytest.warns(RuntimeWarning, match="discarded an incomplete record"):
                added = ft.put("next", {"cut": cut})
            assert added.offset == prefix_len
            assert ft.get("base") == {"ok": True}
    monkeypatch.undo()

    # 6. Format-1 file (and CheckpointStore check_layout / bind_layout) fails cleanly with CheckpointMismatch.
    f1_dir = tmp_path / "legacy_v1"
    f1_dir.mkdir()
    f1_run = f1_dir / "run.ckpt"
    f1_hdr = struct.pack("<8sHB16sH", b"HRCKFILE", 1, 0, b"\xaa" * 16, 0)
    f1_bytes = f1_hdr + struct.pack("<I", zlib.crc32(f1_hdr))
    f1_run.write_bytes(f1_bytes)
    f1_cf = container.CheckpointFile(f1_run, kind="run")
    container.forget_index(f1_run)
    with pytest.raises(container.CheckpointMismatch, match="format 1 is not supported"):
        f1_cf.keys()
    with pytest.raises(container.CheckpointMismatch, match="format 1 is not supported"):
        f1_cf.put("x", 1)
    st = store_mod.CheckpointStore(f1_dir)
    with pytest.raises(container.CheckpointMismatch, match="format 1 is not supported"):
        st.check_layout()
    with pytest.raises(container.CheckpointMismatch, match="format 1 is not supported"):
        st.bind_layout()
    assert f1_run.read_bytes() == f1_bytes


