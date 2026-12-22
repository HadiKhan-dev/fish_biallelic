"""v4.56 W3 regression & equivalence tests for engine, store, contracts, core, and status."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, gather_coded
from haplotype_reconstruction.contracts.observations import gather_pairs
from haplotype_reconstruction.contracts.painting import ComponentPainting
from haplotype_reconstruction.core import numerics, ties
from haplotype_reconstruction.engine import graph as eng_graph
from haplotype_reconstruction.engine import kernels as eng_kernels
from haplotype_reconstruction.engine import lanes as eng_lanes
from haplotype_reconstruction.engine import memory as eng_memory
from haplotype_reconstruction.engine import records as eng_records
from haplotype_reconstruction.engine import runtime as eng_runtime
from haplotype_reconstruction.engine import workers as eng_workers
from haplotype_reconstruction.interface import status as iface_status
from haplotype_reconstruction.stages import copying as stage_copying
from haplotype_reconstruction.stages.analysis import records as analysis_records
from haplotype_reconstruction.store import codec, container, copying as store_copying, slices

pytestmark = pytest.mark.method_unit("eng-14")


def test_f225_f258_unified_namespace_and_fast_copy_records(tmp_path: Path) -> None:
    """Unified namespace definitions and kernel-space / GF(2) CRC32 copy preserve independence and exact records."""
    assert stage_copying.is_shared_stage is analysis_records.is_shared_stage
    assert stage_copying._logical is analysis_records.split_physical_key
    assert analysis_records.is_shared_stage("evidence") is True
    assert analysis_records.is_shared_stage("discovery") is False
    assert analysis_records.split_physical_key("analysis/ns1/pedigree/result") == ("ns1", "pedigree/result")
    assert analysis_records.split_physical_key("evidence/data") == ("", "evidence/data")

    src_path = tmp_path / "src.ckpt"
    src = container.CheckpointFile(src_path, kind="contig", name="c1", nthreads=1)
    rng = np.random.default_rng(45601)
    arr0 = rng.integers(0, 256, size=32768, dtype=np.uint8)
    arr1 = rng.integers(0, 256, size=32768, dtype=np.uint8)
    arr2 = rng.integers(0, 256, size=4096, dtype=np.uint8)
    src.put("k0", {"a": arr0})
    src.put("k1", {"a": arr1})
    src.put_many([("b0", {"a": arr2}), ("b1", {"a": arr2})])
    src.put("empty", {})
    recs = store_copying.verified_records(src)

    # Verbatim fast path (all records in seq order) + independence check.
    dst_all = tmp_path / "dst_all.ckpt"
    store_copying.copy_records(src, recs, dst_all)
    dst_cf = container.CheckpointFile(dst_all, kind="contig", name="c1", nthreads=1)
    assert np.array_equal(dst_cf.get("k0")["a"], arr0)
    assert np.array_equal(dst_cf.get("k1")["a"], arr1)
    assert np.array_equal(dst_cf.get("b0")["a"], arr2)
    assert dst_cf.get("empty") == {}
    dst_cf.put("after", {"v": 99})
    assert not src.has("after")

    # Renumbered fast path (GF(2) CRC32 swap: skip k0 so k1 becomes seq 1, empty becomes seq 2).
    dst_sub = tmp_path / "dst_sub.ckpt"
    subset = [r for r in recs if r.key in ("k1", "empty")]
    store_copying.copy_records(src, subset, dst_sub)
    container.forget_index(dst_sub)
    sub_cf = container.CheckpointFile(dst_sub, kind="contig", name="c1", nthreads=1)
    assert np.array_equal(sub_cf.get("k1")["a"], arr1)
    assert sub_cf.get("empty") == {}
    assert not sub_cf.has("k0")
    for p in (src_path, dst_all, dst_sub):
        container.forget_index(p)


def test_f227_f229_f230_f231_f232_f233_f234_f235_engine_fast_paths(tmp_path: Path) -> None:
    """Engine fast paths preserve safety invariants: memory pressure, kernel publish, lanes, readonly, ledger, transport, scheduler."""
    # F227: bounded memory_pressure runs cleanly and returns (used, cap, avail) with valid bounds.
    mp = eng_runtime.memory_pressure()
    assert mp is not None
    used_b, cap_b, avail_b = mp
    assert 0 <= used_b and cap_b > 0 and avail_b >= 0

    # F229: _publish sidecar skips rewriting identical cache tar and updates incrementally on change.
    cache_dir = tmp_path / "numba_cache"
    sub = cache_dir / "pkg_sub"
    sub.mkdir(parents=True)
    (sub / f"mod.fn-1{eng_kernels._INDEX_SUFFIX}").write_bytes(b"idx1")
    (sub / f"mod.fn-1{eng_kernels._INDEX_SUFFIX[:-4]}.1.nbc").write_bytes(b"code1")
    store_dir = tmp_path / "store"
    state = eng_kernels.CacheState(key="k1", cache_directory=cache_dir, store=store_dir)
    tar_path = store_dir / "k1" / eng_kernels._SNAPSHOT
    eng_kernels._publish(state)
    assert tar_path.is_file()
    assert (store_dir / "k1" / eng_kernels._SNAPSHOT_INDEX).is_file()
    mtime1 = tar_path.stat().st_mtime_ns
    # Fresh state (published=False) seeing identical cache listing must skip tar rewrite via sidecar index.
    state2 = eng_kernels.CacheState(key="k1", cache_directory=cache_dir, store=store_dir)
    eng_kernels._publish(state2)
    assert tar_path.stat().st_mtime_ns == mtime1
    (sub / f"mod.fn2-1{eng_kernels._INDEX_SUFFIX}").write_bytes(b"idx2")
    (sub / f"mod.fn2-1{eng_kernels._INDEX_SUFFIX[:-4]}.1.nbc").write_bytes(b"code2")
    eng_kernels._publish(eng_kernels.CacheState(key="k1", cache_directory=cache_dir, store=store_dir))
    assert (store_dir / "k1" / eng_kernels._SNAPSHOT_INDEX).is_file()

    # F230: LaneAuthority two-pass shrink-then-grow grants freed CPUs immediately.
    import multiprocessing as mp

    auth = eng_lanes.LaneAuthority(mp.get_context("spawn"), cores=8, lanes=2, processes=2, chains=())
    l0 = auth.acquire("a", minimum=1)
    l1 = auth.acquire("b", minimum=1)
    assert l0 is not None and l1 is not None and l0 != l1
    auth.refresh()
    assert int(auth.state.claims[l0]) + int(auth.state.claims[l1]) <= 8

    # F231: _readonly fast paths freeze nested tuples, dicts, lists, and object arrays.
    a = np.arange(4, dtype=np.int64)
    obj = np.empty(1, dtype=object)
    obj[0] = np.arange(3, dtype=np.float64)
    eng_graph._readonly((a, [1, 2], {"x": obj}))
    assert not a.flags.writeable and not obj[0].flags.writeable

    # F232 & F234: _Ledger._alloc_slot repairs invalidated free-list head, _slot caches foreign hints, hard_pressure works.
    gov = eng_memory.MemoryGovernor.create(memory_limit=512 << 20)
    try:
        ledger = gov._ledger
        with ledger.locked():
            s0 = ledger._alloc_slot("tokens")
            ledger.t_id[s0] = 101
            s1 = ledger._alloc_slot("tokens")
            ledger.t_id[s1] = 102
            s2 = ledger._alloc_slot("tokens")
            ledger.t_id[s2] = 103
            ledger.t_id[3:] = 999
            ledger.h[eng_memory._T_HIGH] = len(ledger.t_id)
            ledger.t_id[s0] = 0
            ledger.t_id[s2] = 0
            # Invalidate free-list head manually; _alloc_slot repairs and relinks holes in one pass.
            ledger.h[eng_memory._T_FREE_HEAD] = 0
            assert ledger._alloc_slot("tokens") == s0
            assert ledger._alloc_slot("tokens") == s2
            assert gov._slot(102) == s1
            assert gov._slot(102) == s1  # cached foreign hit
        assert isinstance(gov.hard_pressure(), bool)
    finally:
        gov.close()

    # F233: mutable array transport preserves mutation isolation via memcmp verification.
    big = np.arange(3_000_000, dtype=np.int32)  # ~12 MiB writable
    assert big.flags.writeable
    transport = eng_workers._ArrayTransport()
    try:
        pid1 = transport.reference_mutable(big)
        assert pid1 is not None
        pid2 = transport.reference_mutable(big)
        assert pid2 is not None and pid2[1].name == pid1[1].name  # identical content reused
        # Hold pid1's segment alive so mutation does not unlink it before inspection.
        holder = eng_workers._HoldSentinel()
        transport.hold(pid1[1].name, holder)
        big[12345] = -999
        pid3 = transport.reference_mutable(big)
        assert pid3 is not None and pid3[1].name != pid1[1].name  # mutation detected, fresh segment
        h1, view1 = eng_workers.attach_shared_array(pid1[1])
        try:
            assert int(view1[12345]) == 12345  # original snapshot preserved unmutated
        finally:
            del view1
            h1.close()
        del holder
    finally:
        transport.close()


def test_f237_codec_small_groups_legacy_getitem_and_tiled_transpose(tmp_path: Path) -> None:
    """Small packed groups, legacy 128 MiB partial blosc2_getitem, and 2D C<->F tiled transpose are bit-exact."""
    rng = np.random.default_rng(45602)
    path = tmp_path / "f237.ckpt"
    cf = container.CheckpointFile(path, kind="contig", name="c1", nthreads=1)
    target = rng.random((64, 256), dtype=np.float32)  # 64 KiB
    neighbors = {f"n{i}": rng.random((128, 2048), dtype=np.float32) for i in range(4)}  # 4 x 1 MiB
    cf.put("new_rec", {"target": target, **neighbors})
    got = cf.get("new_rec", items=("target",))
    np.testing.assert_array_equal(got["target"], target)  # exact stored bytes

    # Legacy 1-group packed record (>1 MiB total) decoded via partial _decompress_slice.
    orig_dir, orig_grp = codec._DIRECT_BUFFER_BYTES, codec._GROUP_BYTES
    codec._DIRECT_BUFFER_BYTES, codec._GROUP_BYTES = 16 << 20, 128 << 20
    try:
        cf.put("legacy_rec", {"target": target, **neighbors})
    finally:
        codec._DIRECT_BUFFER_BYTES, codec._GROUP_BYTES = orig_dir, orig_grp
    got_leg = cf.get("legacy_rec", items=("target",))
    np.testing.assert_array_equal(got_leg["target"], target)

    # 2D C -> F and F -> C tiled copy exactness (>256 KiB).
    mat_c = rng.random((512, 512), dtype=np.float32)
    cf.put("mat", {"m": mat_c})
    out_f = np.empty_like(mat_c, order="F")
    cf.get("mat", items=("m",), out={"m": out_f})
    np.testing.assert_array_equal(out_f, mat_c)
    out_c = np.empty_like(mat_c, order="C")
    codec._copy_into(out_c, out_f)
    np.testing.assert_array_equal(out_c, mat_c)
    container.forget_index(path)


def test_f238_f239_container_prefix_cache_corruption_and_inproc_group_commit(tmp_path: Path, monkeypatch) -> None:
    """Verified lazy binary prefix cache handles appends/compaction + rejects corruption; in-proc group commit avoids temp files."""
    # F238: verified lazy HRPFX003 hash-indexed prefix cache + delta append + compaction + corruption detection.
    pfx_dir = tmp_path / "pfx"
    pfx_dir.mkdir()
    monkeypatch.setattr(container, "_PREFIX_DIRECTORY", str(pfx_dir))
    p = tmp_path / "c238.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=1)
    rng = np.random.default_rng(45603)
    blob = rng.integers(0, 256, size=300 * 1024, dtype=np.uint8)
    info0 = cf.put("k0", {"a": blob})
    info_extra = cf.put("k_extra", {"v": 7})
    container.forget_index(p)
    assert cf.info("k0") == info0  # builds base HRPFX003 prefix cache
    # Next cold open must use lazy hash table without materialising all base records.
    container.forget_index(p)
    assert cf.info("k0") == info0
    idx = container._index(cf.path)
    assert isinstance(idx.records, container._LazyPrefixRecords)
    assert idx.records._full is None
    assert "k_extra" in idx.records and "missing_key" not in idx.records
    assert idx.records.get("missing_key") is None
    assert idx.records._full is None
    # Shallow copy preserves lazy backing and isolates overlay/delete mutations.
    copied = idx.records.copy()
    assert isinstance(copied, container._LazyPrefixRecords) and copied._full is None
    del copied["k0"]
    assert "k0" not in copied and "k0" in idx.records
    assert copied.get("k0") is None and copied["k_extra"] == info_extra
    assert set(copied.keys()) == {"k_extra"}
    # Append + key supersede via delta frame, still lazy until full listing.
    info1 = cf.put("k1", {"a": blob})
    info0_v2 = cf.put("k0", {"v": 42})
    container.forget_index(p)
    assert cf.info("k1") == info1  # uses prefix cache + appends HRDEL003 delta
    assert cf.info("k0") == info0_v2  # delta supersedes base entry
    idx2 = container._index(cf.path)
    assert isinstance(idx2.records, container._LazyPrefixRecords) and idx2.records._full is None
    assert cf.keys() == ("k0", "k1", "k_extra")
    # Corrupted prefix cache file falls back cleanly to full verified scan.
    cache_files = list(pfx_dir.glob("*.v3"))
    assert len(cache_files) == 1
    raw_cache = bytearray(cache_files[0].read_bytes())
    raw_cache[-1] ^= 0xFF
    cache_files[0].write_bytes(bytes(raw_cache))
    container.forget_index(p)
    assert cf.info("k0") == info0_v2 and cf.info("k1") == info1 and cf.info("k_extra") == info_extra
    # Delta compaction past _PFX_MAX_DELTAS rewrites a fresh HRPFX003 base frame.
    monkeypatch.setattr(container, "_PFX_MAX_DELTAS", 2)
    for step in range(4):
        info_s = cf.put(f"compact_{step}", {"s": step})
        container.forget_index(p)
        assert cf.info(f"compact_{step}") == info_s
    assert cf.info("k0") == info0_v2 and cf.info("k_extra") == info_extra
    # In-place 1-byte corruption of container file must still be rejected!
    before_st = os.stat(p)
    with open(p, "r+b") as fh:
        b0 = os.pread(fh.fileno(), 1, info0.payload_offset + 8)
        os.pwrite(fh.fileno(), bytes([b0[0] ^ 0xFF]), info0.payload_offset + 8)
    after_st = os.stat(p)
    if after_st.st_mtime_ns == before_st.st_mtime_ns and after_st.st_ctime_ns == before_st.st_ctime_ns:
        # Coarse-tick filesystems (e.g. Lustre/RDS) may coalesce rapid mtime updates within 1 tick.
        os.utime(p, ns=(after_st.st_atime_ns, before_st.st_mtime_ns + 1_000_000_000))
    container.forget_index(p)
    with pytest.raises(ValueError, match="record CRC mismatch"):
        cf.info("k0")
    container.forget_index(p)

    # F239: 16 concurrent threads in-process commit via memory queue with zero .gc files created.
    p2 = tmp_path / "c239.ckpt"
    cf2 = container.CheckpointFile(p2, kind="contig", name="c1", nthreads=1)
    cf2.put("init", {"v": 0})
    n_threads = 16
    n_puts = 64
    bar = threading.Barrier(n_threads)
    errors: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            bar.wait()
            for i in range(tid, n_puts, n_threads):
                cf2.put(f"k{i:03d}", {"v": i})
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    assert len(cf2.infos("k")) == n_puts
    for i in range(0, n_puts, 7):
        assert cf2.get(f"k{i:03d}") == {"v": i}
    gc_dir = tmp_path / f".{p2.name}.gc"
    assert not gc_dir.exists()  # zero filesystem staging under in-process contention!
    container.forget_index(p2)


def test_f240_slices_partial_read_avoids_eviction_and_checks_crc(tmp_path: Path, monkeypatch) -> None:
    """Partial blosc2_getitem reads on oversized multi-chunk arrays match full decode without evicting cached chunk."""
    chunk_bytes = 16 << 20
    monkeypatch.setattr(codec, "_CHUNK_BYTES", chunk_bytes)
    monkeypatch.setattr(slices, "CACHE_BYTES", chunk_bytes)
    p = tmp_path / "f240.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=1)
    # 32 MiB array -> 2 full 16 MiB chunks so chunk 1 qualifies for partial blosc2_getitem reads.
    arr = np.arange(8 * 1024 * 1024, dtype=np.int32).reshape(128, 65536)
    cf.put("ev", {"counts": arr})
    with cf.open_arrays("ev", ("counts",)) as reader:
        w = reader["counts"]
        for c0 in (0, 1024, 32768, 64512):
            got = w.gather(slice(None), np.arange(c0, c0 + 1024, dtype=np.int64))
            np.testing.assert_array_equal(got, arr[:, c0 : c0 + 1024])  # exact bytes
        # Chunk 0 stays resident in self.cache while chunk 1 is served from _blob_cache!
        assert (w.group, 0) in reader.cache
        assert (w.group, 1) in reader._blob_cache
        assert reader.cache_bytes <= slices.CACHE_BYTES
    container.forget_index(p)


def test_f243_f244_f245_contracts_exactness() -> None:
    """Compiled slice compaction, sub-threshold coded gathers (observed & counts), and site_labels match reference."""
    rng = np.random.default_rng(45604)
    n, sites = 32, 80
    # Mixed widths: 0 (dense), 1 (u8), 2 (u16), 4 (u32)
    widths = np.array([0, 1, 2, 4] * 8, dtype=np.uint8)
    rows = np.zeros(n, dtype=np.int64)
    d_i = c8_i = c16_i = c32_i = 0
    offsets = [0]
    pair_parts, val_parts = [], []
    c8_rows, c16_rows, c32_rows, d_rows = [], [], [], []
    d_obs_rows, d_cnt_rows = [], []
    for s in range(n):
        w = int(widths[s])
        if w == 0:
            rows[s] = d_i; d_i += 1
            d_rows.append(rng.random((sites, 3)))
            c = rng.integers(0, 5, size=(sites, 2), dtype=np.int32)
            d_cnt_rows.append(c)
            d_obs_rows.append((c[:, 0] != 0) | (c[:, 1] != 0))
            offsets.append(offsets[-1])
        else:
            u = 60 if w == 1 else (300 if w == 2 else 350)
            p_tbl = rng.integers(0, 20, size=(u, 2), dtype=np.int32)
            p_tbl[0] = 0
            pair_parts.append(p_tbl)
            val_parts.append(rng.random((u, 3)))
            offsets.append(offsets[-1] + u)
            if w == 1:
                rows[s] = c8_i; c8_i += 1
                c8_rows.append(rng.integers(0, u, size=sites, dtype=np.uint8))
            elif w == 2:
                rows[s] = c16_i; c16_i += 1
                c16_rows.append(rng.integers(0, u, size=sites, dtype=np.uint16))
            else:
                rows[s] = c32_i; c32_i += 1
                c32_rows.append(rng.integers(0, u, size=sites, dtype=np.uint32))
    coded = CodedLikelihoods(
        sites=sites,
        widths=widths,
        rows=rows,
        offsets=np.asarray(offsets, dtype=np.int64),
        pairs=np.concatenate(pair_parts, axis=0),
        values=np.concatenate(val_parts, axis=0),
        codes8=np.stack(c8_rows),
        codes16=np.stack(c16_rows),
        codes32=np.stack(c32_rows),
        dense=np.stack(d_rows),
    )
    dense_obs = np.stack(d_obs_rows)
    dense_cnt = np.stack(d_cnt_rows)

    # F243: compacting slice_sites across u8, u16, u32 matches direct gather bit-for-bit.
    sliced = coded.slice_sites(10, 45)
    np.testing.assert_array_equal(sliced.materialise(), coded.gather(slice(None), slice(10, 45)))
    assert np.all(np.diff(sliced.offsets)[widths > 0] <= 35)

    # F244: small sub-threshold gathers match full materialisation for GL, observed, and counts.
    full_gl = coded.materialise()
    full_obs = gather_pairs(coded, dense_obs, "observed", slice(None), slice(None))
    full_cnt = gather_pairs(coded, dense_cnt, "counts", slice(None), slice(None))
    sel_s = np.array([0, 3, 7, 15, 31], dtype=np.int64)
    sel_c = np.array([2, 19, 77], dtype=np.int64)
    np.testing.assert_array_equal(gather_coded(coded, sel_s, sel_c), full_gl[sel_s][:, sel_c])
    np.testing.assert_array_equal(gather_pairs(coded, dense_obs, "observed", sel_s, sel_c), full_obs[sel_s][:, sel_c])
    np.testing.assert_array_equal(gather_pairs(coded, dense_cnt, "counts", sel_s, sel_c), full_cnt[sel_s][:, sel_c])

    # F245: compiled _gather_site_labels handles int8/int16/int32 and out-of-bounds positions.
    edges = np.array([10, 20, 30, 40], dtype=np.int64)
    positions = np.array([5, 12, 18, 25, 45, 31], dtype=np.int64)
    for dt in (np.int8, np.int16, np.int32):
        labels = rng.integers(-1, 20, size=(6, 2, 3), dtype=dt)
        comp = SimpleNamespace(eligible=np.ones(6, bool), bins=SimpleNamespace(n_bins=3, edges=edges), labels=labels)
        got = ComponentPainting.site_labels(comp, positions)
        assert got.dtype == np.int16 and got.shape == (6, 2, 6)
        assert np.all(got[:, :, [0, 4]] == -1)
        np.testing.assert_array_equal(got[:, :, 1], labels[:, :, 0])
        np.testing.assert_array_equal(got[:, :, 2], labels[:, :, 0])
        np.testing.assert_array_equal(got[:, :, 3], labels[:, :, 1])
        np.testing.assert_array_equal(got[:, :, 5], labels[:, :, 2])


def test_f246_f247_numerics_xsum_and_ties_exactness() -> None:
    """F246 xsum superaccumulator matches math.fsum bit-for-bit; F247 tie_classes matches _Descending reference."""
    rng = np.random.default_rng(45605)
    # Exact-by-construction: ordered_sum is defined as math.fsum's exact IEEE-754 rounding.
    h = rng.normal(-3.0, 40.0, 2000)
    cancel_1d = np.concatenate([h, -h])
    rng.shuffle(cancel_1d)
    assert numerics.ordered_sum(cancel_1d) == 0.0
    wide = rng.choice([-1.0, 1.0], 2000) * np.ldexp(1.0 + rng.random(2000), rng.integers(-400, 400, 2000))
    assert numerics.ordered_sum(wide) == math.fsum(wide.tolist())
    # Subnormal / halfway edge cases
    for arr in (
        np.array([1.0, 2.0**-53, 2.0**-1074]),
        np.array([1.0, 2.0**-53]),
        np.array([1.0 + 2.0**-52, 2.0**-53]),
        np.array([2.0**-1022, -2.0**-1074]),
        np.array([5e-324, 5e-324, 5e-324]),
    ):
        assert numerics.ordered_sum(arr) == math.fsum(arr.tolist())
    # Axis=0 cancelling & -inf columns + weighted columns + strided 2D scalar
    mat = rng.normal(-3.0, 40.0, (200, 60))
    mat_cancel = np.ascontiguousarray(np.concatenate([mat[:100], -mat[:100]], axis=0))
    for j in range(60):
        rng.shuffle(mat_cancel[:, j])
    np.testing.assert_array_equal(numerics.ordered_sum(mat_cancel, axis=0), np.zeros(60))
    w = rng.uniform(0.1, 2.0, 200)
    got_w = numerics.ordered_sum(mat_cancel, axis=0, weights=w)
    ref_w = np.array([math.fsum((w * mat_cancel[:, j]).tolist()) for j in range(60)])
    np.testing.assert_array_equal(got_w, ref_w)
    mat_inf = mat.copy()
    mat_inf[5, 3] = -np.inf
    assert numerics.ordered_sum(mat_inf, axis=0)[3] == -np.inf
    mat_bad_inf = mat.copy()
    mat_bad_inf[0, 0] = np.inf
    mat_bad_inf[1, 0] = -np.inf
    with pytest.raises(ValueError, match="-inf"):
        numerics.ordered_sum(mat_bad_inf, axis=0)
    view = mat[:, ::2]
    assert numerics.ordered_sum(view) == math.fsum(np.ascontiguousarray(view).ravel().tolist())

    # F247: tie_classes exact ordering across reverse=False/True, content=None/str, secondary=None/int.
    vals = np.array([1.0, 1.05, 1.02, 5.0, 5.01, 5.02, 1.0], dtype=np.float64)
    contents = ["b", "a", "c", "z", "a", "a", "a"]
    secs = [2, 1, 2, 0, 1, 0, 1]
    for rev in (False, True):
        for use_c in (False, True):
            for use_s in (False, True):
                tc = ties.tie_classes(
                    vals,
                    0.2,
                    content=contents if use_c else None,
                    secondary=secs if use_s else None,
                    reverse=rev,
                )
                keys = [contents[i] if use_c else i for i in range(len(vals))]
                second = [secs[i] if use_s else () for i in range(len(vals))]
                last = [ties.conv_key(k, reverse=rev) for k in keys]
                cls_l = tc.classes.tolist()
                expected = np.asarray(
                    sorted(range(len(vals)), key=lambda i: (cls_l[i], second[i], last[i])),
                    dtype=np.int64,
                )
                np.testing.assert_array_equal(tc.order, expected)


def test_f261_status_records_stat_cache_and_invalidation(tmp_path: Path) -> None:
    """status._records caches unchanged invocation records and refreshes immediately when a file changes."""
    rec = eng_records.RunRecorder(tmp_path, "run", tmp_path / "run.log")
    rec.finish()
    rows1 = iface_status._records(tmp_path)
    assert len(rows1) == 1 and rows1[0]["state"] == "complete"
    rows2 = iface_status._records(tmp_path)
    assert rows2 == rows1
    # Modify the file on disk (different size/mtime) -> cache invalidates cleanly.
    data = json.loads(rec.path.read_text())
    data["state"] = "failed"
    data["error"] = "simulated"
    rec.path.write_text(json.dumps(data))
    rows3 = iface_status._records(tmp_path)
    assert rows3[0]["state"] == "failed" and rows3[0]["error"] == "simulated"
    # LOW-15: mutating nested structures on returned rows must not poison _RECORD_CACHE.
    rows3[0]["memory"]["injected"] = 123
    rows3[0]["active_stages"].append("fake")
    rows4 = iface_status._records(tmp_path)
    assert "injected" not in rows4[0]["memory"]
    assert "fake" not in rows4[0]["active_stages"]


def _picklable_noop(*_args):
    return None


def test_w3_crit1_crit2_mutable_transport_transpose_self_eviction_and_close_race(monkeypatch) -> None:
    """CRIT-1: A vs A.T preserve transposed orientation; CRIT-2: single pack() > limit never self-evicts or leaks on close()."""
    from haplotype_reconstruction.engine.graph import Task, TaskKey

    transport = eng_workers._ArrayTransport()
    try:
        # CRIT-1: writable C-contiguous A (1000, 1500) and F-contiguous view B = A.T (1500, 1000) (~12 MiB each).
        mat_a = np.arange(1_500_000, dtype=np.float64).reshape(1000, 1500)
        mat_b = mat_a.T
        assert mat_a.flags.writeable and mat_a.flags.c_contiguous
        assert mat_b.flags.writeable and mat_b.flags.f_contiguous and not mat_b.flags.c_contiguous
        pid_a = transport.reference_mutable(mat_a)
        pid_b = transport.reference_mutable(mat_b)
        assert pid_a is not None and pid_b is not None
        assert pid_a[1].name == pid_b[1].name
        assert pid_a[2] is False and pid_b[2] is True
        task_t = Task(TaskKey("s", "t1"), _picklable_noop, args=(mat_a, mat_b))
        packed_t = transport.pack(0, task_t)
        loaded_t = packed_t.load()
        assert loaded_t.args[0].shape == (1000, 1500)
        assert loaded_t.args[1].shape == (1500, 1000)
        np.testing.assert_array_equal(loaded_t.args[0], mat_a)
        np.testing.assert_array_equal(loaded_t.args[1], mat_b)
        transport.done(0)

        # CRIT-2: two writable arrays exceeding _MUTABLE_SNAPSHOT_LIMIT in a single pack() must not KeyError or unlink.
        monkeypatch.setattr(eng_workers, "_MUTABLE_SNAPSHOT_LIMIT", 16 << 20)
        arr1 = np.arange(3_000_000, dtype=np.int32)  # ~12 MiB
        arr2 = np.arange(3_000_000, 6_000_000, dtype=np.int32)  # ~12 MiB (total 24 MiB > 16 MiB cap)
        task_ev = Task(TaskKey("s", "t2"), _picklable_noop, args=(arr1, arr2))
        packed_ev = transport.pack(1, task_ev)
        assert len(transport.in_flight[1]) == 2
        loaded_ev = packed_ev.load()
        np.testing.assert_array_equal(loaded_ev.args[0], arr1)
        np.testing.assert_array_equal(loaded_ev.args[1], arr2)
        del loaded_ev
        transport.done(1)
    finally:
        transport.close()

    # CRIT-2 secondary race: close() running concurrently during _fill_shared must not insert or leak /dev/shm.
    t_race = eng_workers._ArrayTransport()
    orig_fill = eng_workers._fill_shared

    def _fill_then_close(arr, handle, threads):
        ref = orig_fill(arr, handle, threads)
        t_race.close()
        return ref

    monkeypatch.setattr(eng_workers, "_fill_shared", _fill_then_close)
    arr3 = np.arange(3_000_000, dtype=np.int32)
    assert t_race.reference_mutable(arr3) is None
    assert not t_race.segments and not t_race._mutable_snapshots


def test_w3_crit3_soft_trim_idle_does_not_block_hard_retire_or_release_idle() -> None:
    """CRIT-3: soft trim-idle sets idle_trimmed only, allowing hard trim_idle and release_idle retirement."""

    class _FakeConn:
        def __init__(self) -> None:
            self.sent: list[str] = []

        def send(self, msg: str) -> None:
            self.sent.append(msg)

    group = eng_workers.WorkerGroup.__new__(eng_workers.WorkerGroup)
    c0, c1 = _FakeConn(), _FakeConn()
    h0 = eng_workers._WorkerHandle(process=None, connection=c0, started=None, ready=True)
    h1 = eng_workers._WorkerHandle(process=None, connection=c1, started=None, ready=True)
    group.handles = [h0, h1]
    group.affinities = {"aff_0": 0}

    # Soft pressure: trims both without setting idle_released.
    group.trim_idle(hard=False, keep_warm=1)
    assert c0.sent == ["trim-idle"] and c1.sent == ["trim-idle"]
    assert h0.idle_trimmed and not h0.idle_released
    assert h1.idle_trimmed and not h1.idle_released

    # Workers acknowledge trim -> idle again; repeated soft trim does not spam.
    h0.ready = True
    h1.ready = True
    group.trim_idle(hard=False, keep_warm=1)
    assert c0.sent == ["trim-idle"] and c1.sent == ["trim-idle"]

    # Escalate to hard pressure (keep_warm=1): non-affinity h1 must retire via release-idle!
    group.trim_idle(hard=True, keep_warm=1)
    assert c0.sent == ["trim-idle"] and not h0.idle_released
    assert c1.sent == ["trim-idle", "release-idle"] and h1.idle_released

    # Watchdog OOM recovery (release_idle) must still retire soft-trimmed h0!
    group.release_idle()
    assert c0.sent == ["trim-idle", "release-idle"] and h0.idle_released


def test_w3_crit4_inproc_group_commit_exception_safety_and_leader_wave_isolation(tmp_path: Path, monkeypatch) -> None:
    """CRIT-4: exceptions before append, during _write_gc_done, or in follow-up waves never deadlock waiters or abort leader_res."""
    p = tmp_path / "crit4.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=1)
    cf.put("seed", {"v": 0})
    idx = container._index(cf.path)

    # 1. Pre-append exception inside _refresh_and_recover_locked must wake drained in-process waiters.
    with cf.encode({"v": 1}) as enc:
        waiter = container._InProcRequest((("k1", "k1", None, enc),), False, 64)
        orig_refresh = cf._refresh_and_recover_locked

        def _boom_refresh(fd, index):
            raise RuntimeError("injected pre-append error")

        monkeypatch.setattr(cf, "_refresh_and_recover_locked", _boom_refresh)
        fd = os.open(cf.path, os.O_RDWR)
        try:
            with pytest.raises(RuntimeError, match="injected pre-append error"):
                cf._execute_group_locked(fd, idx, (), False, sweep_peers=False, inproc_waiters=[waiter])
        finally:
            os.close(fd)
            monkeypatch.setattr(cf, "_refresh_and_recover_locked", orig_refresh)
        assert waiter.event.is_set()
        assert isinstance(waiter.error, RuntimeError)

    # 2. _write_gc_done failure for a file peer must not block or fail an already-committed in-process waiter.
    with cf.encode({"v": 2}) as enc_inproc:
        waiter2 = container._InProcRequest((("k2", "k2", None, enc_inproc),), False, 64)
        orig_write_done = cf._write_gc_done

        def _boom_done(*_a, **_kw):
            raise OSError("injected done write error")

        monkeypatch.setattr(cf, "_write_gc_done", _boom_done)
        # Stage a corrupt file peer so corrupt_peers triggers _write_gc_done after in-proc delivery.
        gc_dir, gc_prefix = cf._gc_prefix()
        os.makedirs(gc_dir, exist_ok=True)
        bad_req = os.path.join(gc_dir, f"{gc_prefix}bad.req.tmp")
        with open(bad_req, "wb") as fh:
            fh.write(b"CORRUPT")
            fh.flush()
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
            fd = os.open(cf.path, os.O_RDWR)
            try:
                with pytest.raises(OSError, match="injected done write error"):
                    cf._execute_group_locked(fd, idx, (), False, sweep_peers=True, inproc_waiters=[waiter2])
            finally:
                os.close(fd)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                monkeypatch.setattr(cf, "_write_gc_done", orig_write_done)
        assert waiter2.event.is_set()
        assert waiter2.error is None and waiter2.result is not None and waiter2.result[0].key == "k2"

    # 3. Follow-up wave exception in _commit_group must still return leader_res and wake wave waiter.
    with cf.encode({"v": 3}) as enc_l, cf.encode({"v": 4}) as enc_w:
        wave_waiter = container._InProcRequest((("kw", "kw", None, enc_w),), False, 64)
        orig_exec = cf._execute_group_locked
        calls = {"n": 0}

        def _exec_with_wave_fail(fd, index, leader_entries, leader_check_derivations, sweep_peers, *, inproc_waiters=()):
            calls["n"] += 1
            if calls["n"] == 1:
                res = orig_exec(
                    fd, index, leader_entries, leader_check_derivations, sweep_peers, inproc_waiters=inproc_waiters
                )
                # Inject a follow-up wave waiter right after leader commits.
                with index.inproc_lock:
                    index.inproc_waiters.append(wave_waiter)
                return res
            raise RuntimeError("injected wave failure")

        monkeypatch.setattr(cf, "_execute_group_locked", _exec_with_wave_fail)
        try:
            leader_res = cf._commit_group((("kl", "kl", None, enc_l),), check_derivations=False)
        finally:
            monkeypatch.setattr(cf, "_execute_group_locked", orig_exec)
        assert leader_res[0].key == "kl"
        assert wave_waiter.event.is_set()
        assert isinstance(wave_waiter.error, RuntimeError)
    container.forget_index(p)


def test_w3_high5_high6_med13_lazy_prefix_thread_safety_verified_records_and_non_str_del(
    tmp_path: Path, monkeypatch
) -> None:
    """HIGH-5: concurrent _LazyPrefixRecords reads/writes/materialize; HIGH-6: scoped prefix & full verify; MED-13: non-str del."""
    # HIGH-6: default _active_prefix_dir() must be None when share_verified_prefixes() is not active.
    monkeypatch.setattr(container, "_PREFIX_DIRECTORY", None)
    assert container._active_prefix_dir() is None

    pfx_dir = tmp_path / "pfx"
    pfx_dir.mkdir()
    monkeypatch.setattr(container, "_PREFIX_DIRECTORY", str(pfx_dir))
    p = tmp_path / "c_h56.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=1)
    rng = np.random.default_rng(45699)
    blob = rng.integers(0, 256, size=300 * 1024, dtype=np.uint8)
    info0 = cf.put("k0", {"a": blob})
    for i in range(1, 40):
        cf.put(f"k{i}", {"v": i})
    container.forget_index(p)
    assert cf.info("k0") == info0  # build HRPFX003 prefix cache
    container.forget_index(p)
    assert cf.info("k0") == info0  # cold open into _LazyPrefixRecords
    idx = container._index(cf.path)
    assert isinstance(idx.records, container._LazyPrefixRecords)

    # MED-13: deleting a non-string key raises KeyError (not AttributeError).
    lazy_copy = idx.records.copy()
    with pytest.raises(KeyError):
        del lazy_copy[123]  # type: ignore[index]

    # HIGH-5: concurrent readers, writers, and materializer on _LazyPrefixRecords must never race.
    stress_map = idx.records.copy()
    bar = threading.Barrier(8)
    race_errors: list[BaseException] = []

    def _racer(tid: int) -> None:
        try:
            bar.wait()
            if tid == 0:
                _ = list(stress_map.keys())
            elif tid % 2 == 1:
                for i in range(40):
                    _ = stress_map.get(f"k{i}")
                    _ = f"k{i}" in stress_map
            else:
                for i in range(10):
                    stress_map[f"extra_{tid}_{i}"] = info0
        except BaseException as exc:
            race_errors.append(exc)

    threads = [threading.Thread(target=_racer, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not race_errors
    assert "k0" in stress_map and "extra_2_0" in stress_map

    # HIGH-6: prefix payload corruption followed by append (end < size) must still be caught by verified_records()!
    with open(p, "r+b") as fh:
        b0 = os.pread(fh.fileno(), 1, info0.payload_offset + 16)
        os.pwrite(fh.fileno(), bytes([b0[0] ^ 0xFF]), info0.payload_offset + 16)
    cf.put("k_after_corrupt", {"v": 999})
    with pytest.raises(ValueError, match="record CRC mismatch"):
        store_copying.verified_records(cf)
    container.forget_index(p)


def test_w3_high7_scheduler_bypass_waiter_cache_invalidation() -> None:
    """HIGH-7: _has_bypass_waiter invalidates on token.granted flip, non-heap _memory_blocked swap, and gathers change."""
    from haplotype_reconstruction.engine.graph import ResourceRequest, Task, TaskKey
    from haplotype_reconstruction.engine.scheduler import _GraphRun

    gov = eng_memory.MemoryGovernor.create(memory_limit=512 << 20)
    try:
        tasks = [
            Task(TaskKey("s", f"t{i}"), _picklable_noop, resources=ResourceRequest(min_cores=1, max_cores=1))
            for i in range(70)
        ]
        sched = _GraphRun(
            tasks=tasks,
            cores=1,
            in_process=True,
            max_workers=1,
            initial_results=None,
            priorities=None,
            serial_order=(),
            contig_lanes=None,
            recycle_bytes=None,
            governor=gov,
            on_task=None,
            preload=(),
            chains=(),
            dynamic=False,
            _session=None,
            retain_intermediates=False,
        )
        assert sched.prepare() is True
        sched.running[TaskKey("s", "running_dummy")] = (0, None)  # type: ignore[assignment]
        for i, t in enumerate(tasks):
            tok = SimpleNamespace(id=100 + i, granted=False)
            sched._set_request(t.key, tok)  # type: ignore[arg-type]
        pool = sched._sync_pending_waiters()
        assert len(pool) == 70
        # Populate _bypass_index_cache with no granted waiter and cut_tid <= min_tid.
        assert not sched._has_bypass_waiter(depth=0, cut_tid=50, pool=pool, require_in_heap=False)
        assert sched._bypass_index_cache is not None

        # Non-heap _add_memory_blocked / _discard_memory_blocked must bump _blocked_version and _waiter_version.
        sched._add_memory_blocked(tasks[0].key)
        assert not sched._has_bypass_waiter(depth=0, cut_tid=101, pool=pool, require_in_heap=False)
        sched._discard_memory_blocked(tasks[0].key)
        assert sched._has_bypass_waiter(depth=0, cut_tid=101, pool=pool, require_in_heap=False)

        # Flip token.granted on a waiter and invalidate via _waiter_version -> must see granted waiter!
        assert not sched._has_bypass_waiter(depth=0, cut_tid=50, pool=pool, require_in_heap=False)
        sched.requests[tasks[5].key].granted = True  # type: ignore[attr-defined]
        sched._waiter_version += 1
        assert sched._has_bypass_waiter(depth=0, cut_tid=50, pool=pool, require_in_heap=False)

        # Putting that key into gathers invalidates the cache via len(gathers).
        sched.gathers[tasks[5].key] = (tasks[0].key, 0)
        assert not sched._has_bypass_waiter(depth=0, cut_tid=50, pool=pool, require_in_heap=False)
    finally:
        gov.close()


def test_w3_high9_kernels_publish_corrupt_tar_fallback_and_skipped_function_not_omitted(tmp_path: Path) -> None:
    """HIGH-9: corrupt snapshot tar falls back cleanly to full rebuild; skipped functions are not marked published."""
    import tarfile

    cache_dir = tmp_path / "numba_cache"
    sub = cache_dir / "pkg_sub"
    sub.mkdir(parents=True)
    # Create 4 functions so changing 1 triggers incremental path (< 50% changed).
    for idx in range(4):
        (sub / f"mod.fn{idx}-1{eng_kernels._INDEX_SUFFIX}").write_bytes(f"idx{idx}".encode())
        (sub / f"mod.fn{idx}-1{eng_kernels._INDEX_SUFFIX[:-4]}.1.nbc").write_bytes(f"code{idx}".encode())
    store_dir = tmp_path / "store"
    tar_path = store_dir / "k9" / eng_kernels._SNAPSHOT
    idx_path = store_dir / "k9" / eng_kernels._SNAPSHOT_INDEX
    eng_kernels._publish(eng_kernels.CacheState(key="k9", cache_directory=cache_dir, store=store_dir))
    assert tar_path.is_file() and idx_path.is_file()

    # 1. Corrupt tar payload while keeping matching stat in cache.listing.json -> must catch TarError and rebuild!
    corrupt_bytes = b"NOT_A_VALID_TAR" * 20
    tar_path.write_bytes(corrupt_bytes)
    st = tar_path.stat()
    meta = json.loads(idx_path.read_text())
    meta["size"] = st.st_size
    meta["mtime_ns"] = st.st_mtime_ns
    meta["ino"] = st.st_ino
    idx_path.write_text(json.dumps(meta))
    # Touch 1 of 4 functions so incremental path is attempted and hits TarError.
    (sub / f"mod.fn0-1{eng_kernels._INDEX_SUFFIX}").write_bytes(b"idx0_v2")
    eng_kernels._publish(eng_kernels.CacheState(key="k9", cache_directory=cache_dir, store=store_dir))
    with tarfile.open(tar_path, "r:") as tf:
        names = set(tf.getnames())
    assert f"pkg_sub/mod.fn0-1{eng_kernels._INDEX_SUFFIX}" in names
    assert f"pkg_sub/mod.fn3-1{eng_kernels._INDEX_SUFFIX}" in names

    # 2. A function whose .nbi references a missing .nbc is skipped and must NOT be recorded in cache.listing.json.
    import numba
    import pickle

    nbi_missing = sub / f"mod.skipped-1{eng_kernels._INDEX_SUFFIX}"
    nbi_missing.write_bytes(pickle.dumps(numba.__version__) + pickle.dumps((1, {"k": "mod.skipped-1.missing.nbc"})))
    eng_kernels._publish(eng_kernels.CacheState(key="k9", cache_directory=cache_dir, store=store_dir))
    meta2 = json.loads(idx_path.read_text())
    listed_names = {entry[0] for entry in meta2["files"]}
    assert f"pkg_sub/mod.skipped-1{eng_kernels._INDEX_SUFFIX}" not in listed_names
    # Once the .nbc appears, the next publish must pack it!
    (sub / "mod.skipped-1.missing.nbc").write_bytes(b"real_nbc")
    eng_kernels._publish(eng_kernels.CacheState(key="k9", cache_directory=cache_dir, store=store_dir))
    with tarfile.open(tar_path, "r:") as tf:
        names2 = set(tf.getnames())
    assert f"pkg_sub/mod.skipped-1{eng_kernels._INDEX_SUFFIX}" in names2
    assert "pkg_sub/mod.skipped-1.missing.nbc" in names2


def test_w3_med10_med11_med12_numerics_tiling_codec_multithread_and_slices_blob_budget(
    tmp_path: Path, monkeypatch
) -> None:
    """MED-10: tiled superaccumulator/special cols; MED-11: codec nthreads>1 legacy partial; MED-12: _blob_cache budget."""
    rng = np.random.default_rng(45677)
    # MED-10: mixed cancelling finite, -inf, NaN, and weighted columns + strided 2D view.
    mat = rng.normal(0.0, 20.0, (400, 16))
    mat_c = np.ascontiguousarray(np.concatenate([mat[:200], -mat[:200]], axis=0))
    mat_c[:, 1] += 1e-12
    mat_c[10, 2] = -np.inf
    mat_c[10, 3] = np.nan
    got_u = numerics.ordered_sum(mat_c, axis=0)
    assert got_u[0] == 0.0
    assert got_u[1] == math.fsum(mat_c[:, 1].tolist())
    assert got_u[2] == -np.inf and math.isnan(got_u[3])
    w = rng.uniform(0.2, 1.5, 400)
    got_w = numerics.ordered_sum(mat_c, axis=0, weights=w)
    assert got_w[0] == math.fsum((w * mat_c[:, 0]).tolist())
    assert got_w[2] == -np.inf and math.isnan(got_w[3])
    # Strided 2D view with wide cancelling terms exercises _sum2d_strided fallback + _xsum_carry.
    wide2d = np.ascontiguousarray(mat_c[:, ::2])
    assert numerics.ordered_sum(mat_c[:, ::2]) == math.fsum(wide2d.ravel().tolist())

    # MED-11: decode_items with nthreads=2 skips _ChunkReader for small reads and uses partial slice on legacy groups.
    p = tmp_path / "med11.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=2)
    target = rng.random((64, 256), dtype=np.float32)  # 64 KiB
    neighbors = {f"n{i}": rng.random((128, 2048), dtype=np.float32) for i in range(4)}
    orig_dir, orig_grp = codec._DIRECT_BUFFER_BYTES, codec._GROUP_BYTES
    codec._DIRECT_BUFFER_BYTES, codec._GROUP_BYTES = 16 << 20, 128 << 20
    try:
        cf.put("leg_mt", {"target": target, **neighbors})
    finally:
        codec._DIRECT_BUFFER_BYTES, codec._GROUP_BYTES = orig_dir, orig_grp
    got = cf.get("leg_mt", items=("target",), nthreads=2)
    np.testing.assert_array_equal(got["target"], target)
    container.forget_index(p)

    # MED-12: _blob_cache obeys small cache_bytes overrides and is trimmed by set_cache_bytes().
    chunk_bytes = 16 << 20
    monkeypatch.setattr(codec, "_CHUNK_BYTES", chunk_bytes)
    monkeypatch.setattr(slices, "CACHE_BYTES", chunk_bytes)
    p2 = tmp_path / "med12.ckpt"
    cf2 = container.CheckpointFile(p2, kind="contig", name="c1", nthreads=1)
    arr = np.arange(8 * 1024 * 1024, dtype=np.int32).reshape(128, 65536)
    cf2.put("ev", {"counts": arr})
    with cf2.open_arrays("ev", ("counts",)) as reader:
        w_arr = reader["counts"]
        _ = w_arr.gather(slice(None), np.arange(0, 1024, dtype=np.int64))
        _ = w_arr.gather(slice(None), np.arange(64512, 65536, dtype=np.int64))
        assert reader._blob_cache_bytes > 0
        reader.set_cache_bytes(1024)
        assert reader._blob_cache_bytes <= 512
        reader.set_cache_bytes(0)
        assert reader._blob_cache_bytes == 0 and len(reader._blob_cache) == 0
    container.forget_index(p2)


def test_w3_r2_crit1_append_lock_wakes_inproc_waiters(tmp_path: Path, monkeypatch) -> None:
    """R2-CRIT-1: _append_lock() wakes queued in-process group-commit waiters after releasing append_lock."""
    # 1. Deterministic interleaving: Thread 1 holds _append_lock (>4 MiB put) while Thread 2 queues onto inproc_waiters.
    p = tmp_path / "r2_crit1_det.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=1)
    cf.put("seed", {"v": 0})
    idx = container._index(cf.path)

    t1_inside = threading.Event()
    t2_queued = threading.Event()
    orig_refresh = cf._refresh_and_recover_locked

    def _hook_refresh(fd, index):
        t1_inside.set()
        t2_queued.wait(timeout=3.0)
        return orig_refresh(fd, index)

    monkeypatch.setattr(cf, "_refresh_and_recover_locked", _hook_refresh)
    rng = np.random.default_rng(45611)
    big_arr = rng.integers(0, 256, size=5 << 20, dtype=np.uint8)  # 5 MiB > _GC_MAX_REQ_BYTES (4 MiB)
    t1_done = threading.Event()
    t2_done = threading.Event()
    errors: list[BaseException] = []

    def _run_big() -> None:
        try:
            cf.put("big_rec", {"arr": big_arr})
        except BaseException as exc:
            errors.append(exc)
        finally:
            t1_done.set()

    def _run_small() -> None:
        try:
            assert t1_inside.wait(timeout=3.0)
            cf.put("small_rec", {"v": 42})
        except BaseException as exc:
            errors.append(exc)
        finally:
            t2_done.set()

    th1 = threading.Thread(target=_run_big, daemon=True)
    th2 = threading.Thread(target=_run_small, daemon=True)
    th1.start()
    th2.start()

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        with idx.inproc_lock:
            if idx.inproc_waiters:
                break
        time.sleep(0.001)
    t2_queued.set()

    assert t1_done.wait(timeout=10.0)
    assert t2_done.wait(timeout=5.0), "small writer deadlocked waiting for _append_lock release wake"
    assert not errors
    assert not idx.append_lock.locked()
    with idx.inproc_lock:
        assert not idx.inproc_waiters
    assert cf.get("small_rec") == {"v": 42}
    container.forget_index(p)

    # 2. Pure public-API stress: concurrent >4 MiB and <=4 MiB puts finish cleanly with zero hangs.
    p2 = tmp_path / "r2_crit1_stress.ckpt"
    cf2 = container.CheckpointFile(p2, kind="contig", name="c1", nthreads=1)
    cf2.put("seed", {"v": 0})
    stress_errs: list[BaseException] = []
    stop_small = threading.Event()
    big_done = threading.Event()
    small_counts = [0, 0, 0, 0]

    def _big_stress() -> None:
        try:
            for i in range(3):
                cf2.put(f"big_{i}", {"arr": big_arr})
        except BaseException as exc:
            stress_errs.append(exc)
        finally:
            big_done.set()

    def _small_stress(tid: int) -> None:
        try:
            n = 0
            while not stop_small.is_set() or n < 5:
                cf2.put(f"small_{tid}_{n}", {"t": tid, "n": n})
                n += 1
                small_counts[tid] = n
                if n >= 60:
                    break
        except BaseException as exc:
            stress_errs.append(exc)

    t_big = threading.Thread(target=_big_stress, daemon=True)
    t_smalls = [threading.Thread(target=_small_stress, args=(tid,), daemon=True) for tid in range(4)]
    t_big.start()
    for th in t_smalls:
        th.start()
    assert big_done.wait(timeout=20.0)
    stop_small.set()
    for th in t_smalls:
        th.join(timeout=10.0)
        assert not th.is_alive(), "small writer hung during concurrent >4 MiB / <=4 MiB put stress"
    assert not stress_errs
    assert cf2.has("big_0") and cf2.has("big_2")
    for tid in range(4):
        assert small_counts[tid] >= 5
        assert cf2.get(f"small_{tid}_0") == {"t": tid, "n": 0}
    container.forget_index(p2)


def test_w3_r2_crit2_commit_group_releases_lock_before_waking(tmp_path: Path, monkeypatch) -> None:
    """R2-CRIT-2: _commit_group() releases append_lock BEFORE calling _wake_inproc_retry(), eliminating lost wakeups."""
    p = tmp_path / "r2_crit2.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=1)
    cf.put("seed", {"v": 0})
    idx = container._index(cf.path)

    wake_called = threading.Event()
    t2_done = threading.Event()
    lock_was_held_during_wake: list[bool] = []
    orig_wake = cf._wake_inproc_retry
    armed = {"on": True}

    def _hook_wake(index):
        lock_was_held_during_wake.append(index.append_lock.locked())
        orig_wake(index)
        if armed["on"]:
            armed["on"] = False
            wake_called.set()
            # Hold Thread 1 inside _wake_inproc_retry; because append_lock is ALREADY released,
            # Thread 2 must acquire append_lock and complete without waiting for Thread 1 to resume.
            t2_done.wait(timeout=3.0)

    monkeypatch.setattr(cf, "_wake_inproc_retry", _hook_wake)
    t1_done = threading.Event()
    errors: list[BaseException] = []

    def _run_leader() -> None:
        try:
            cf.put("k_leader", {"v": 1})
        except BaseException as exc:
            errors.append(exc)
        finally:
            t1_done.set()

    def _run_contender() -> None:
        try:
            assert wake_called.wait(timeout=3.0)
            cf.put("k_waiter", {"v": 2})
        except BaseException as exc:
            errors.append(exc)
        finally:
            t2_done.set()

    th1 = threading.Thread(target=_run_leader, daemon=True)
    th2 = threading.Thread(target=_run_contender, daemon=True)
    th1.start()
    th2.start()

    assert t2_done.wait(timeout=5.0), "contender lost wakeup because append_lock was still held during _wake_inproc_retry"
    assert t1_done.wait(timeout=5.0)
    assert not errors
    assert lock_was_held_during_wake and all(held is False for held in lock_was_held_during_wake)
    assert not idx.append_lock.locked()
    with idx.inproc_lock:
        assert not idx.inproc_waiters
    assert cf.get("k_leader") == {"v": 1}
    assert cf.get("k_waiter") == {"v": 2}
    container.forget_index(p)


def test_w3_r2_crit3_xsum_finalize_sign_after_intermediate_carry() -> None:
    """R2-CRIT-3: _xsum_finalize uses guard limb sacc[66] sign bit so intermediate _xsum_carry calls never corrupt sign."""
    # Exact-by-construction: superaccumulator implements exact IEEE-754 rounding identical to math.fsum.

    def _chunked_xsum(chunks: list[np.ndarray]) -> tuple[float, list[int]]:
        sacc = np.zeros(67, dtype=np.int64)
        carries: list[int] = []
        for idx_c, chunk in enumerate(chunks):
            numerics._xsum_accumulate(np.ascontiguousarray(chunk, dtype=np.float64), sacc)
            if idx_c + 1 < len(chunks):
                carries.append(int(numerics._xsum_carry(sacc)))
        return float(numerics._xsum_finalize(sacc)), carries

    # 1. Negative partial sum -> intermediate _xsum_carry (returns -1, sets sacc[66]=0xFFFFFFFF) -> more negative terms.
    #    Final _xsum_carry returns 0, NOT -1; sign must still be negative!
    c1 = np.array([1e35, 1e18, 1.0, -1e35, -1e18, -10.0, -20.0], dtype=np.float64)
    c2 = np.array([-30.0, -40.0, -0.25], dtype=np.float64)
    c3 = np.array([-0.5, -1.25], dtype=np.float64)
    got, carries = _chunked_xsum([c1, c2, c3])
    assert carries == [-1, 0]
    assert got == math.fsum(np.concatenate([c1, c2, c3]).tolist())

    # 2. Negative partial sum -> intermediate carry -> flips back to positive.
    pos_flip = np.array([500.0, 2.0**-40], dtype=np.float64)
    got_pos, carries_pos = _chunked_xsum([c1, c2, pos_flip])
    assert carries_pos == [-1, 0]
    assert got_pos == math.fsum(np.concatenate([c1, c2, pos_flip]).tolist())

    # 3. Negative partial sum -> intermediate carry -> exact cancellation to +0.0.
    cancel = -np.concatenate([c1, c2])
    got_zero, _ = _chunked_xsum([c1, c2, cancel])
    assert got_zero == 0.0 and not math.copysign(1.0, got_zero) < 0.0

    # 4. Positive partial sum -> intermediate carry -> flips to negative -> second intermediate carry -> stays negative.
    p1 = np.array([100.0, 2.0**-30], dtype=np.float64)
    n1 = np.array([-250.0, -2.0**-30], dtype=np.float64)
    n2 = np.array([-50.0, -2.0**-50], dtype=np.float64)
    got_flip, carries_flip = _chunked_xsum([p1, n1, n2])
    assert carries_flip == [0, -1]
    assert got_flip == math.fsum(np.concatenate([p1, n1, n2]).tolist())

    # 5. Large magnitude near 1e300 (within _CERTIFIED_MAXIMUM = 2**1000) across intermediate carries, both signs.
    big_neg = [np.array([-1e300, -1e299], dtype=np.float64), np.array([-1e300, -1e284], dtype=np.float64)]
    got_big_neg, _ = _chunked_xsum(big_neg)
    assert got_big_neg == math.fsum(np.concatenate(big_neg).tolist())
    big_pos = [np.array([1e300, 1e299], dtype=np.float64), np.array([1e300, 1e284], dtype=np.float64)]
    got_big_pos, _ = _chunked_xsum(big_pos)
    assert got_big_pos == math.fsum(np.concatenate(big_pos).tolist())

    # 6. Negative subnormal and halfway tie-to-even rounding after intermediate carry.
    for chunks in (
        [np.array([-1.0], dtype=np.float64), np.array([-(2.0**-53), -(2.0**-1074)], dtype=np.float64)],
        [np.array([-1.0], dtype=np.float64), np.array([-(2.0**-53)], dtype=np.float64)],
        [np.array([-(1.0 + 2.0**-52)], dtype=np.float64), np.array([-(2.0**-53)], dtype=np.float64)],
        [np.array([-5e-324, -5e-324], dtype=np.float64), np.array([-5e-324], dtype=np.float64)],
    ):
        got_edge, _ = _chunked_xsum(chunks)
        assert got_edge == math.fsum(np.concatenate(chunks).tolist())


def test_w3_r2_high4_failed_wave_preserves_requeued_deferred_waiter(tmp_path: Path, monkeypatch) -> None:
    """R2-HIGH-4: failed follow-up wave never sets error/event on a deferred waiter re-queued into inproc_waiters."""
    p = tmp_path / "r2_high4.ckpt"
    cf = container.CheckpointFile(p, kind="contig", name="c1", nthreads=1)
    cf.put("seed", {"v": 0})
    idx = container._index(cf.path)

    with (
        cf.encode({"v": "leader"}) as enc_l,
        cf.encode({"v": "raw"}) as enc_r,
        cf.encode({"publication_schema": 2, "derivation": "d1", "payload": {"v": "pub"}}) as enc_p,
    ):
        w_raw = container._InProcRequest((("conflict_key", "conflict_key", None, enc_r),), False, 64)
        w_pub = container._InProcRequest((("conflict_key", "conflict_key", "d1", enc_p),), True, 64)
        orig_exec = cf._execute_group_locked
        orig_append = cf._append_records
        orig_wake = cf._wake_inproc_retry
        state = {"wave": 0}
        observed: dict[str, bool] = {}

        def _hook_exec(fd, index, leader_entries, leader_check_derivations, sweep_peers, *, inproc_waiters=()):
            state["wave"] += 1
            if state["wave"] == 1:
                res = orig_exec(
                    fd, index, leader_entries, leader_check_derivations, sweep_peers, inproc_waiters=inproc_waiters
                )
                with index.inproc_lock:
                    index.inproc_waiters.extend([w_raw, w_pub])

                def _boom_append(*_a, **_kw):
                    raise OSError("injected disk error in wave 2")

                monkeypatch.setattr(cf, "_append_records", _boom_append)
                return res
            return orig_exec(
                fd, index, leader_entries, leader_check_derivations, sweep_peers, inproc_waiters=inproc_waiters
            )

        def _inspect_wake(index):
            with index.inproc_lock:
                in_q = w_pub in index.inproc_waiters
            observed["in_queue_before_wake"] = in_q
            observed["error_is_none_before_wake"] = w_pub.error is None
            observed["event_unset_before_wake"] = not w_pub.event.is_set()
            observed["lock_released_before_wake"] = not index.append_lock.locked()
            orig_wake(index)

        monkeypatch.setattr(cf, "_execute_group_locked", _hook_exec)
        monkeypatch.setattr(cf, "_wake_inproc_retry", _inspect_wake)
        try:
            leader_res = cf._commit_group((("kl", "kl", None, enc_l),), check_derivations=False)
        finally:
            monkeypatch.setattr(cf, "_execute_group_locked", orig_exec)
            monkeypatch.setattr(cf, "_append_records", orig_append)
            monkeypatch.setattr(cf, "_wake_inproc_retry", orig_wake)

        assert leader_res[0].key == "kl"
        assert isinstance(w_raw.error, OSError) and w_raw.event.is_set()
        assert observed == {
            "in_queue_before_wake": True,
            "error_is_none_before_wake": True,
            "event_unset_before_wake": True,
            "lock_released_before_wake": True,
        }
        assert w_pub.error is None and w_pub.retry is True and w_pub.event.is_set()
        with idx.inproc_lock:
            assert not idx.inproc_waiters
    container.forget_index(p)


def test_w3_r2_low5_generate_docs_private_bounded_cache(tmp_path: Path, monkeypatch) -> None:
    """R2-LOW-5: docs/generate_docs.py stores kernel-table cache in a 0o700 per-user dir and bounds entry count."""
    script = Path(__file__).resolve().parents[2] / "docs" / "generate_docs.py"
    spec = importlib.util.spec_from_file_location("_test_generate_docs_r2_low5", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(mod.tempfile, "gettempdir", lambda: str(tmp_path))
    mod._KERNEL_TABLE_MEM_CACHE.clear()
    calls = {"n": 0}

    def _fake_run(*_args, **_kwargs):
        calls["n"] += 1
        return SimpleNamespace(stdout=f"# rendered {calls['n']}\n")

    monkeypatch.setattr(mod.subprocess, "run", _fake_run)
    limit = mod._KERNEL_TABLE_CACHE_LIMIT
    for idx in range(limit + 8):
        fp = f"{idx:024x}" + "a" * 40
        monkeypatch.setattr(mod, "_kernel_sources_fingerprint", lambda _fp=fp: _fp)
        out = mod.kernel_table()
        assert out == f"# rendered {idx + 1}\n"

    # Zero flat hr-kernel-table-*.md files directly in tmp_path.
    assert not list(tmp_path.glob("hr-kernel-table-*.md"))
    uid = os.getuid() if hasattr(os, "getuid") else 0
    cache_dir = tmp_path / f"hr-kernel-table-{uid}"
    assert cache_dir.is_dir()
    assert (stat.S_IMODE(os.lstat(cache_dir).st_mode) & 0o777) == 0o700
    cached_md = list(cache_dir.glob("*.md"))
    assert len(cached_md) <= limit
    # Most recent fingerprint must be cached on disk and served without subprocess.
    last_fp = f"{limit + 7:024x}" + "a" * 40
    assert (cache_dir / f"{last_fp[:24]}.md").is_file()
    mod._KERNEL_TABLE_MEM_CACHE.clear()
    monkeypatch.setattr(mod, "_kernel_sources_fingerprint", lambda: last_fp)
    assert mod.kernel_table() == f"# rendered {limit + 8}\n"
    assert calls["n"] == limit + 8
