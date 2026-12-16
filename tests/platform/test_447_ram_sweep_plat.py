"""Regression and equivalence tests for v4.47.0 I47-13c secondary LINEAR-RAM sweep."""

from __future__ import annotations

import csv
import gc
import math
import tempfile
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts import painting as painting_mod
from haplotype_reconstruction.contracts import pair_sharing as pair_sharing_mod
from haplotype_reconstruction.contracts.painting import ComponentPainting, TrackStatus
from haplotype_reconstruction.contracts.source import ContigReads
from haplotype_reconstruction.core import numerics
from haplotype_reconstruction.core.digest import array_digest, json_digest
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.evaluation import identity as eval_identity
from haplotype_reconstruction.evaluation import tasks as eval_tasks
from haplotype_reconstruction.interface import run as iface_run
from haplotype_reconstruction.outputs.reports import quality as quality_mod
from haplotype_reconstruction.results import read_sharing as results_read_sharing
from haplotype_reconstruction.results import truth as results_truth
from haplotype_reconstruction.simulation import genealogy as sim_genealogy
from haplotype_reconstruction.simulation import parameters as sim_params
from haplotype_reconstruction.simulation import structure as sim_structure
from haplotype_reconstruction.simulation.parameters import GENEALOGY_INTERVAL_LIMIT
from haplotype_reconstruction.stages import record_support
from haplotype_reconstruction.store import codec, container, protocol
from haplotype_reconstruction.store.container import CheckpointFile
from haplotype_reconstruction.store.namespace import NamespacedFile, StoreLocation
from haplotype_reconstruction.store.protocol import ContigPayload, payload_identity, publish, publish_many
from haplotype_reconstruction.store.store import CheckpointStore

pytestmark = pytest.mark.method_unit("eng-14")


# ---------------------------------------------------------------------------
# 1. store/codec.py: decode_items releases each packed group's backing eagerly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nthreads", [1, 2])
def test_i47_13c_01_decode_items_releases_group_backing_early(tmp_path: Path, monkeypatch, nthreads: int) -> None:
    """Reading one tiny item from each of many packed groups never retains all group backings simultaneously."""
    monkeypatch.setattr(codec, "_GROUP_BYTES", 4096)
    monkeypatch.setattr(codec, "_DIRECT_BUFFER_BYTES", 1024 * 1024 if nthreads == 1 else 2048)

    n_groups = 12
    payload: dict[str, Any] = {}
    expected: dict[str, np.ndarray] = {}
    for g in range(n_groups):
        tiny = np.array([g, g + 100], dtype=np.int32)  # 8 B
        # Two arrays per group (64 + 4000 = 4064 B <= 4096; adding the next tiny would exceed 4096 B).
        pad = np.full(1000, g, dtype=np.int32)  # 4000 B
        payload[f"tiny_{g}"] = tiny
        payload[f"pad_{g}"] = pad
        expected[f"tiny_{g}"] = tiny

    # Encode with _DIRECT_BUFFER_BYTES above 3200 so each (tiny, pad) pair packs into its own group.
    monkeypatch.setattr(codec, "_DIRECT_BUFFER_BYTES", 16384)
    ckpt = CheckpointFile(tmp_path / f"g_{nthreads}.ckpt", kind="contig", name="c1")
    ckpt.put("packed", payload)
    # Restore small _DIRECT_BUFFER_BYTES for the multi-thread decode branch so _ChunkReader activates.
    if nthreads > 1:
        monkeypatch.setattr(codec, "_DIRECT_BUFFER_BYTES", 2048)

    live_large = 0
    peak_large = 0
    total_large = 0
    real_aligned = codec._aligned_buffer

    def _on_free(size: int) -> None:
        nonlocal live_large
        live_large -= size

    def spy_aligned(nbytes: int):
        nonlocal live_large, peak_large, total_large
        buf = real_aligned(nbytes)
        if nbytes >= 1024:
            live_large += nbytes
            total_large += nbytes
            peak_large = max(peak_large, live_large)
            weakref.finalize(buf.base, _on_free, nbytes)
        return buf

    monkeypatch.setattr(codec, "_aligned_buffer", spy_aligned)
    keys = tuple(f"tiny_{g}" for g in range(n_groups))
    got = ckpt.get("packed", items=keys, nthreads=nthreads)
    gc.collect()

    assert total_large >= n_groups * 4000
    assert live_large == 0
    max_expected_peak = 4096 if nthreads == 1 else 2 * 4096 + 4096
    assert peak_large <= max_expected_peak
    for key in keys:
        assert_array_equal(got[key], expected[key])
        assert not got[key].flags.writeable or got[key].nbytes == 8

    # Also verify out= (both matching C order and mismatched F order) across packed groups.
    f_arr = np.asfortranarray(np.arange(12, dtype=np.int32).reshape(3, 4))
    ckpt.put("frec", {"f": f_arr, "pad": np.zeros(800, dtype=np.int32)})
    c_target = np.empty((3, 4), dtype=np.int32, order="C")
    f_target = np.empty((3, 4), dtype=np.int32, order="F")
    got_c = ckpt.get("frec", items=("f",), out={"f": c_target}, nthreads=nthreads)
    got_f = ckpt.get("frec", items=("f",), out={"f": f_target}, nthreads=nthreads)
    assert got_c["f"] is c_target and got_f["f"] is f_target
    assert_array_equal(c_target, f_arr)
    assert_array_equal(f_target, f_arr)


# ---------------------------------------------------------------------------
# 2. store/protocol.py: chunked fallback GT digest in payload_identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_bytes", [5, 17, 64, 4096])
@pytest.mark.parametrize("mode", ["partial", "all_fallback", "all_usable", "empty_rows", "fortran"])
def test_i47_13c_02_payload_identity_chunked_gt_exact(monkeypatch, chunk_bytes: int, mode: str) -> None:
    """Chunked _masked_columns_digest matches array_digest(gt_types[:, fallback]) bit-for-bit."""
    rng = np.random.default_rng(1302)
    n_samples = 0 if mode == "empty_rows" else 7
    n_sites = 19
    positions = np.arange(10, 10 + n_sites * 5, 5, dtype=np.int64)
    counts = rng.integers(0, 20, size=(n_samples, n_sites, 2), dtype=np.int32)
    gt = rng.integers(-1, 3, size=(n_samples, n_sites), dtype=np.int8)
    if mode == "fortran":
        gt = np.asfortranarray(gt)
    if mode == "all_fallback":
        ad_usable = np.zeros(n_sites, dtype=bool)
    elif mode == "all_usable":
        ad_usable = np.ones(n_sites, dtype=bool)
    else:
        ad_usable = rng.random(n_sites) > 0.45
        ad_usable[0] = False
        ad_usable[-1] = False

    payload = ContigPayload(
        contig="c1",
        sample_ids=tuple(f"s{i}" for i in range(n_samples)),
        positions=positions,
        ref=("A",) * n_sites,
        alt=("C",) * n_sites,
        counts=counts,
        ad_usable=ad_usable,
        gt_types=gt,
        contig_length=500,
        dropped={},
    )
    fallback = ~ad_usable
    expected = json_digest(
        dict(
            payload_schema=protocol._PAYLOAD_SCHEMA,
            contig="c1",
            sample_ids=payload.sample_ids,
            positions=array_digest(positions),
            ref=payload.ref,
            alt=payload.alt,
            counts=array_digest(counts),
            ad_usable=array_digest(ad_usable),
            fallback_gt=array_digest(gt[:, fallback]) if np.any(fallback) else None,
            contig_length=500,
            dropped={},
        )
    )
    monkeypatch.setattr(protocol, "_DIGEST_CHUNK_BYTES", chunk_bytes)
    assert payload_identity(payload) == expected

    if np.any(fallback):
        with pytest.raises(InputError, match="GT types are required"):
            payload_identity(replace(payload, gt_types=None))

    if n_samples > 0:
        order = rng.permutation(n_samples)
        expected_reord = payload_identity(replace(payload, counts=counts[order]))
        assert payload_identity(payload, counts_order=order) == expected_reord


# ---------------------------------------------------------------------------
# 3. store/container.py & store/protocol.py: bounded batch spool RAM & FDs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gc_enabled", [False, True])
def test_i47_13c_03_batch_spool_bounds_memory_and_fds(tmp_path: Path, monkeypatch, gc_enabled: bool) -> None:
    """put_many and publish_many cap cumulative in-memory spool at _SPOOL_BYTES and open at most 1 spill FD."""
    budget = 256
    monkeypatch.setattr(container, "_SPOOL_BYTES", budget)
    real_tmp = tempfile.TemporaryFile
    real_spooled = tempfile.SpooledTemporaryFile
    tmp_opens = 0
    open_now = 0
    peak_open = 0
    batch_budgets: list[int] = []

    class _TrackedFile:
        def __init__(self, inner):
            self._inner = inner
            self._closed = False

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def close(self):
            nonlocal open_now
            if not self._closed:
                self._closed = True
                open_now -= 1
            return self._inner.close()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    def spy_tmp(*args, **kwargs):
        nonlocal tmp_opens, open_now, peak_open
        tmp_opens += 1
        open_now += 1
        peak_open = max(peak_open, open_now)
        return _TrackedFile(real_tmp(*args, **kwargs))

    class _TrackingSpooled(real_spooled):
        def __init__(self, max_size=0, *args, **kwargs):
            if max_size <= budget:
                batch_budgets.append(max_size)
            super().__init__(max_size=max_size, *args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryFile", spy_tmp)
    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", _TrackingSpooled)

    ckpt = CheckpointFile(tmp_path / f"batch_{gc_enabled}.ckpt", kind="contig", name="c1")
    monkeypatch.setattr(ckpt, "_group_commit_enabled", gc_enabled)
    items = [(f"k{i}", {"idx": i, "arr": np.arange(i, i + 128, dtype=np.int64)}) for i in range(40)]
    infos = ckpt.put_many(items)
    assert len(infos) == 40
    # At most 1 rollover temp file (immediately copied & closed) + 1 shared spill file across all 40 records.
    assert tmp_opens <= 2 and peak_open <= 2 and open_now == 0
    assert batch_budgets == sorted(batch_budgets, reverse=True) and max(batch_budgets, default=0) <= budget

    container.forget_index(ckpt.path)
    for i, (_key, expected) in enumerate(items):
        got = ckpt.get(f"k{i}")
        assert got["idx"] == i
        assert_array_equal(got["arr"], expected["arr"])

    # Also verify publish_many (including NamespacedFile) with single shared spill file.
    tmp_opens = 0
    peak_open = 0
    batch_budgets.clear()
    loc = StoreLocation(str(tmp_path), "ns1", (), {}, ("p",))
    ns = NamespacedFile(tmp_path / f"pub_{gc_enabled}.ckpt", kind="contig", name="c1", location=loc)
    monkeypatch.setattr(ns, "_group_commit_enabled", gc_enabled)
    recs = [(f"p/{i}", f"{i:064x}", {"v": i, "a": np.full(100, i, dtype=np.int32)}) for i in range(30)]
    pub_infos = publish_many(ns, recs)
    assert len(pub_infos) == 30
    assert tmp_opens <= 2 and peak_open <= 2 and open_now == 0
    container.forget_index(ns.path)
    for i in range(30):
        got = protocol.resume(ns, f"p/{i}", f"{i:064x}")
        assert got is not None and got.payload["v"] == i
        assert_array_equal(got.payload["a"], np.full(100, i, dtype=np.int32))


# ---------------------------------------------------------------------------
# 4. core/numerics.py: chunked uncertified ordered_sum & multi-axis views
# ---------------------------------------------------------------------------


def test_i47_13c_04_ordered_sum_chunked_exact_and_no_full_copy(monkeypatch) -> None:
    """ordered_sum preserves exact cross-chunk Shewchuk rounding, special values, and ND middle-axis parity."""
    monkeypatch.setattr(numerics, "_FSUM_CHUNK", 16)
    monkeypatch.setattr(numerics, "_AXIS_CHUNK_ELEMS", 24)

    # Cross-chunk cancellation: 1e100 in chunk 0, 1.0 in chunk 2, -1e100 in chunk 4 (naive chunking loses 1.0).
    vec = np.zeros(80, dtype=np.float64)
    vec[0] = 1e100
    vec[35] = 1.0
    vec[70] = -1e100
    # Tolerance well above float64 ULP drift, strictly verifying no cancellation loss (AGENTS.md §2.6).
    assert_allclose(numerics.ordered_sum(vec), 1.0, rtol=1e-9, atol=1e-10)
    assert_allclose(numerics.ordered_sum(vec[::1]), math.fsum(vec.tolist()), rtol=1e-9, atol=1e-10)

    # F-contiguous and non-contiguous ND uncertified cancellation + C-order overflow semantics.
    mat_f = np.asfortranarray(vec.reshape(8, 10))
    assert_allclose(numerics.ordered_sum(mat_f), 1.0, rtol=1e-9, atol=1e-10)
    mat_nc = np.zeros((8, 20), dtype=np.float64)
    mat_nc[:, ::2] = vec.reshape(8, 10)
    assert_allclose(numerics.ordered_sum(mat_nc[:, ::2]), 1.0, rtol=1e-9, atol=1e-10)

    # Strided 1-D uncertified cancellation.
    vec_s = np.zeros(160, dtype=np.float64)
    vec_s[::2] = vec
    assert_allclose(numerics.ordered_sum(vec_s[::2]), 1.0, rtol=1e-9, atol=1e-10)

    # Special values & exceptions match math.fsum.
    assert math.isnan(numerics.ordered_sum(np.array([1.0] * 20 + [math.nan] + [2.0] * 20)))
    assert numerics.ordered_sum(np.array([1.0] * 20 + [math.inf] + [2.0] * 20)) == math.inf  # exact special value
    assert numerics.ordered_sum(np.array([1.0] * 20 + [-math.inf] + [2.0] * 20)) == -math.inf  # exact special value
    assert numerics.ordered_sum(np.array([-0.0] * 25)) == 0.0  # exact zero
    with pytest.raises(ValueError, match="-inf \\+ inf"):
        numerics.ordered_sum(np.array([math.inf] + [0.0] * 30 + [-math.inf]))
    with pytest.raises(OverflowError):
        numerics.ordered_sum(np.array([1e308] + [0.0] * 30 + [1e308, -1e308]))

    # F-order intermediate overflow follows C-order traversal (matches math.fsum(a.ravel('C').tolist())).
    ov_f = np.zeros((4, 8), dtype=np.float64, order="F")
    ov_f[0, 0] = 1e308
    ov_f[0, 1] = 1e308
    ov_f[1, 0] = -1e308
    with pytest.raises(OverflowError):
        numerics.ordered_sum(ov_f)

    # 3-D and 4-D middle-axis reductions (C, F, strided) with and without weights.
    rng = np.random.default_rng(1304)
    arr3 = rng.normal(size=(3, 5, 4))
    w = rng.normal(size=5)
    for candidate in (arr3, np.asfortranarray(arr3), np.broadcast_to(arr3, (3, 5, 4)).copy()[:, :, ::-1]):
        ref = np.array([[math.fsum(candidate[i, :, k].tolist()) for k in range(4)] for i in range(3)])
        ref_w = np.array([[math.fsum((candidate[i, :, k] * w).tolist()) for k in range(4)] for i in range(3)])
        # Tolerance well above float64 ULP drift (AGENTS.md §2.6).
        assert_allclose(numerics.ordered_sum(candidate, axis=1), ref, rtol=1e-9, atol=1e-10)
        assert_allclose(numerics.ordered_sum(candidate, axis=1, weights=w), ref_w, rtol=1e-9, atol=1e-10)

    arr4 = rng.normal(size=(2, 3, 4, 2))[..., ::-1]
    for ax in range(4):
        moved = np.moveaxis(arr4, ax, 0).reshape(arr4.shape[ax], -1)
        ref4 = np.array([math.fsum(moved[:, j].tolist()) for j in range(moved.shape[1])]).reshape(
            arr4.shape[:ax] + arr4.shape[ax + 1 :]
        )
        assert_allclose(numerics.ordered_sum(arr4, axis=ax), ref4, rtol=1e-9, atol=1e-10)

    assert_array_equal(numerics.ordered_sum(np.empty((2, 0, 3), dtype=np.float64), axis=1), np.zeros((2, 3)))


# ---------------------------------------------------------------------------
# 5. contracts/painting.py: held_out_labels & chunked site_labels
# ---------------------------------------------------------------------------


def test_i47_13c_05_held_out_labels_no_double_copy_and_chunked_site_labels(monkeypatch) -> None:
    """held_out_labels avoids duplicating site_labels; copy=False returns view on 1:1 int16 bins; site_labels chunks."""
    monkeypatch.setattr(painting_mod, "_SITE_LABEL_CHUNK_BYTES", 32)
    positions = np.array([5, 10, 20, 30, 40, 99], dtype=np.int64)
    bins = SimpleNamespace(n_bins=2, edges=np.array([10, 25, 60]))
    released = np.arange(16, dtype=np.int32).reshape(4, 2, 2)

    created: list[np.ndarray] = []

    def _make_mock(cells, rows, labels=released, pos=positions, b=bins):
        obj = SimpleNamespace(
            states=SimpleNamespace(positions=pos),
            bins=b,
            eligible=np.ones(labels.shape[0], bool),
            labels=labels,
            held_out_cells=cells,
            held_out_rows=rows,
        )

        def _sl(where, **kw):
            out = ComponentPainting.site_labels(obj, where, **kw)
            created.append(out)
            return out

        obj.site_labels = _sl
        return obj

    # Empty held-out: returns the exact array from site_labels without doubling.
    p_empty = _make_mock(np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int16))
    got_empty = ComponentPainting.held_out_labels(p_empty)
    assert got_empty is created[-1]
    assert got_empty.dtype == np.int16
    assert np.all(got_empty[:, :, 0] == -1) and np.all(got_empty[:, :, 5] == -1)
    assert_array_equal(got_empty[:, :, 1], released[:, :, 0])
    assert_array_equal(got_empty[:, :, 2], released[:, :, 0])
    assert_array_equal(got_empty[:, :, 3], released[:, :, 1])
    assert_array_equal(got_empty[:, :, 4], released[:, :, 1])

    # Non-empty held-out: updates fresh site_labels buffer in place without allocating a second copy.
    p_hit = _make_mock(np.array([[1, 2], [3, 4]], dtype=np.int64), np.array([[-1, 9], [8, 7]], dtype=np.int16))
    got_hit = ComponentPainting.held_out_labels(p_hit)
    assert got_hit is created[-1]
    assert got_hit[1, 0, 2] == -1 and got_hit[1, 1, 2] == 9
    assert got_hit[3, 0, 4] == 8 and got_hit[3, 1, 4] == 7

    # 1:1 int16 bins with no held-out and copy=False -> read-only view sharing memory with labels.
    labels_i16 = np.arange(12, dtype=np.int16).reshape(2, 2, 3)
    labels_i16.flags.writeable = False
    p_view = _make_mock(
        np.empty((0, 2), dtype=np.int64),
        np.empty((0, 2), dtype=np.int16),
        labels=labels_i16,
        pos=np.array([10, 20, 30], dtype=np.int64),
        b=SimpleNamespace(n_bins=3, edges=np.array([10, 20, 30, 40])),
    )
    view = ComponentPainting.held_out_labels(p_view, copy=False)
    assert np.shares_memory(view, labels_i16) and not view.flags.writeable
    assert_array_equal(view, labels_i16)

    # Non-contiguous inside positions (unsorted caller input) match reference.
    unsorted = np.array([15, 999, 30, -5, 12], dtype=np.int64)
    got_u = ComponentPainting.site_labels(p_empty, unsorted)
    assert_array_equal(got_u[:, :, [0, 2, 4]], got_empty[:, :, [1, 3, 1]])
    assert np.all(got_u[:, :, [1, 3]] == -1)


# ---------------------------------------------------------------------------
# 6. contracts/pair_sharing.py: tiled component_pair_lengths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [64, 256, 1024, 1 << 20])
def test_i47_13c_06_component_pair_lengths_chunked_exact(monkeypatch, budget: int) -> None:
    """Bin-and-row tiled component_pair_lengths matches direct scalar reference."""
    rng = np.random.default_rng(1306)
    n_samples, n_bins = 9, 37
    labels = rng.integers(-1, 5, size=(n_samples, 2, n_bins), dtype=np.int32)
    status = rng.integers(0, len(TrackStatus), size=(n_samples, 2, n_bins), dtype=np.int8)
    weights = rng.uniform(0.01, 2.0, size=n_bins)
    comp = SimpleNamespace(labels=labels, status=status)

    n_pairs = n_samples * (n_samples - 1) // 2
    ref = np.zeros((n_pairs, 6), dtype=np.float64)
    p = 0
    for i in range(n_samples - 1):
        for j in range(i + 1, n_samples):
            for b in range(n_bins):
                cats = [int(pair_sharing_mod.TRACK_CATEGORY[status[s, t, b]]) for s in (i, j) for t in (0, 1)]
                worst = max(cats)
                if worst == pair_sharing_mod.NAMED:
                    a0, a1 = sorted((int(labels[i, 0, b]), int(labels[i, 1, b])))
                    b0, b1 = sorted((int(labels[j, 0, b]), int(labels[j, 1, b])))
                    code = max((a0 == b0) + (a1 == b1), (a0 == b1) + (a1 == b0))
                else:
                    code = 2 + worst
                ref[p, code] += weights[b]
            p += 1

    monkeypatch.setattr(pair_sharing_mod, "_PAIR_WORKSPACE_BYTES", budget)
    out = np.zeros((n_pairs, 6), dtype=np.float64)
    pair_sharing_mod.component_pair_lengths(comp, weights, out)
    # Non-negative Morgan sums across distinct tile boundaries agree up to float64 rounding (AGENTS.md §2.6).
    assert_allclose(out, ref, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------------------
# 7. outputs/reports/quality.py: streaming CSV flagged_libraries
# ---------------------------------------------------------------------------


def test_i47_13c_07_write_quality_streams_samples_csv_without_pandas_read(tmp_path: Path, monkeypatch) -> None:
    """_flagged_libraries_from_csv matches flagged_libraries(pd.read_csv(...)) without calling pd.read_csv."""
    rows_data = [
        {"contig": "c1", "sample": "s_b", "flagged": "0", "lrt": "1.2", "foreign_fraction": "0.01", "foreign_fraction_at_ceiling": "0"},
        {"contig": "c1", "sample": "s_a", "flagged": "1", "lrt": "10.0", "foreign_fraction": "0.5", "foreign_fraction_at_ceiling": "NA"},
        {"contig": "c2", "sample": "s_a", "flagged": "1", "lrt": "NA", "foreign_fraction": "0.50", "foreign_fraction_at_ceiling": "0"},
        {"contig": "c3", "sample": "s_a", "flagged": "1", "lrt": "12.0", "foreign_fraction": "0.5", "foreign_fraction_at_ceiling": "1"},
        {"contig": "c4", "sample": "s_a", "flagged": "0", "lrt": "inf", "foreign_fraction": "0.9", "foreign_fraction_at_ceiling": "1"},
        {"contig": "c1", "sample": "s_c", "flagged": "1", "lrt": "nan", "foreign_fraction": "NA", "foreign_fraction_at_ceiling": "1"},
        {"contig": "c2", "sample": "s_c", "flagged": "0", "lrt": "3.0", "foreign_fraction": "0.1", "foreign_fraction_at_ceiling": "0"},
        {"contig": "c1", "sample": "s_d", "flagged": "1", "lrt": "8.0", "foreign_fraction": "0.25", "foreign_fraction_at_ceiling": ""},
        {"contig": "c2", "sample": "s_d", "flagged": "1", "lrt": "9.0", "foreign_fraction": "0.25", "foreign_fraction_at_ceiling": "2"},
    ]
    csv_path = tmp_path / "samples.csv"
    pd.DataFrame(rows_data).to_csv(csv_path, index=False)

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, na_values=())
    for input_ids in (None, ("s_d", "s_b", "s_a"), ("s_a", "s_c", "s_d")):
        assert quality_mod._flagged_libraries_from_csv(csv_path, input_ids=input_ids) == quality_mod.flagged_libraries(
            df, input_ids=input_ids
        )

    # Without lrt or foreign_fraction_at_ceiling columns.
    csv_min = tmp_path / "samples_min.csv"
    df_min = df[["contig", "sample", "flagged", "foreign_fraction"]]
    df_min.to_csv(csv_min, index=False)
    assert quality_mod._flagged_libraries_from_csv(csv_min) == quality_mod.flagged_libraries(df_min)

    # Unflagged / header-only / missing flagged column return None.
    csv_none = tmp_path / "none.csv"
    pd.DataFrame([{"contig": "c1", "sample": "s_a", "flagged": "0", "foreign_fraction": "0.1"}]).to_csv(csv_none, index=False)
    assert quality_mod._flagged_libraries_from_csv(csv_none) is None
    csv_empty = tmp_path / "empty.csv"
    csv_empty.write_text("contig,sample,lrt\n", encoding="utf-8")
    assert quality_mod._flagged_libraries_from_csv(csv_empty) is None

    # write_quality invokes _flagged_libraries_from_csv and never calls pd.read_csv.
    out_dir = tmp_path / "out"
    qual_dir = out_dir / "quality"
    qual_dir.mkdir(parents=True)
    target_samples = qual_dir / "samples.csv"
    target_samples.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(quality_mod, "write_contig_tables", lambda *_a, **_kw: [target_samples])
    monkeypatch.setattr(pd, "read_csv", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("pd.read_csv called")))
    written = quality_mod.write_quality(out_dir, [], input_ids=("s_d", "s_a", "s_c"))
    flagged_csv = next(p for p in written if p.name == "flagged_libraries.csv")
    with open(flagged_csv, "r", encoding="utf-8", newline="") as handle:
        parsed = list(csv.reader(handle))
    assert parsed[0] == list(quality_mod.FLAGGED_COLUMNS)
    assert parsed[1:] == quality_mod.flagged_libraries(df, input_ids=("s_d", "s_a", "s_c"))


# ---------------------------------------------------------------------------
# 8. results/read_sharing.py: native int32 depth, no int32 -> int64 copy
# ---------------------------------------------------------------------------


def test_i47_13c_08_read_sharing_depth_stays_int32_and_guards_overflow(monkeypatch) -> None:
    """diagnostic's depth loader returns native int32 without int64 widening and rejects > int32 max."""

    class _FakeWin:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype

        def gather(self, samples, cols):
            return self.arr[samples, cols].copy()

    class _FakeCtx:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __enter__(self):
            return {"counts": _FakeWin(self._arr)}

        def __exit__(self, *exc):
            pass

    captured_depth: list[np.ndarray] = []
    manifest = {
        "sample_ids": ["s0", "s1"],
        "realised_seeds": {"simulation": 1},
        "parameters": {"painting": {"read_state": {}}},
    }
    monkeypatch.setattr(
        results_read_sharing.AnalysisContigs,
        "from_manifest",
        staticmethod(lambda _m: SimpleNamespace(included=("c1",))),
    )
    monkeypatch.setattr(results_read_sharing.read_library_records, "read_state_parameters", lambda _m: object())
    monkeypatch.setattr(
        results_read_sharing.records, "expected", lambda *_a, **_kw: SimpleNamespace(identity="0" * 64)
    )
    monkeypatch.setattr(
        results_read_sharing.records,
        "load_arrays",
        lambda *_a, **_kw: {"positions": np.array([10, 20, 30], dtype=np.int64)},
    )
    counts = np.array([[[10, 5], [0, 3], [7, 8]], [[1, 2], [4, 6], [9, 0]]], dtype=np.int32)
    monkeypatch.setattr(results_read_sharing.records, "open_arrays", lambda *_a, **_kw: _FakeCtx(counts))
    monkeypatch.setattr(
        results_read_sharing,
        "scan_libraries",
        lambda _c, _s, _p, _par, _seed, _ls, load_depth, *_a, **_kw: captured_depth.append(load_depth("c1")[0]),
    )
    fake_store = SimpleNamespace(contig=lambda _c: object())
    results_read_sharing.diagnostic(fake_store, manifest, {"read_libraries": []})
    assert captured_depth[0].dtype == np.int32
    assert_array_equal(captured_depth[0], counts.sum(axis=2, dtype=np.int32))

    # Overflow beyond int32 max fails fast instead of promoting the full matrix to int64.
    huge = np.array([[[0x7FFFFFFF, 1]]], dtype=np.int32)
    monkeypatch.setattr(
        results_read_sharing.records, "load_arrays", lambda *_a, **_kw: {"positions": np.array([10], dtype=np.int64)}
    )
    monkeypatch.setattr(results_read_sharing.records, "open_arrays", lambda *_a, **_kw: _FakeCtx(huge))
    with pytest.raises(OverflowError, match="int32"):
        results_read_sharing.diagnostic(fake_store, manifest, {"read_libraries": []})


# ---------------------------------------------------------------------------
# 9. results/truth.py: observation_binding & project_truth avoid redundant copies
# ---------------------------------------------------------------------------


def test_i47_13c_09_observation_binding_and_project_truth_skip_copies(monkeypatch) -> None:
    """observation_binding hashes without copying reads.counts; project_truth reuses views on identity/slices."""
    from tests.methods.evaluation._builders import make_contig_truth, make_crossovers, make_painting

    rng = np.random.default_rng(1309)
    positions = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    counts = rng.integers(0, 10, size=(4, 5, 2), dtype=np.int32)
    for sample_ids in (("a", "b", "c", "d"), ("d", "c", "b", "a"), ("c", "a", "d", "b")):
        reads = ContigReads("c1", sample_ids, positions, counts)
        monkeypatch.setattr(protocol, "_DIGEST_CHUNK_BYTES", 32)
        got = results_truth.observation_binding(reads, 100)
        name_idx = {n: i for i, n in enumerate(sample_ids)}
        for rev in (False, True):
            ordered = tuple(sorted(sample_ids, reverse=rev))
            order = np.asarray([name_idx[n] for n in ordered], np.int64)
            ref = payload_identity(
                ContigPayload("c1", ordered, positions, ("A",) * 5, ("C",) * 5, counts[order], np.ones(5, bool), None, 100, {r: 0 for r in results_truth.DROPPED_REASONS})
            )
            assert got[json_digest(ordered)] == ref

    names = ("a", "b", "c", "d")
    founders = np.array([[0, 1, 0, 1, 1], [1, 0, 1, 0, 0]], dtype=np.int8)
    alleles = rng.integers(0, 2, size=(4, 5, 2), dtype=np.int8)
    truth = make_contig_truth(
        names,
        positions,
        alleles,
        founders,
        painting=make_painting([[(0, 5, 0, 1)] for _ in range(4)]),
        crossovers=make_crossovers([]),
    )
    truth = replace(truth, missed=rng.random((4, 5)) > 0.5)

    # Identity: alleles & missed share memory (zero copy).
    p_id = results_truth.project_truth(truth, positions, names)
    assert np.shares_memory(p_id.alleles, truth.alleles)
    assert np.shares_memory(p_id.missed, truth.missed)

    # Reverse rows + contiguous cols: zero-copy views.
    p_rev = results_truth.project_truth(truth, positions[1:4], names[::-1])
    assert np.shares_memory(p_rev.alleles, truth.alleles)
    assert_array_equal(p_rev.alleles, truth.alleles[::-1][:, 1:4])
    assert_array_equal(p_rev.missed, truth.missed[::-1][:, 1:4])

    # Arbitrary non-slice rows & cols: exact output.
    p_arb = results_truth.project_truth(truth, np.array([10, 40, 50]), ("c", "a", "d"))
    assert_array_equal(p_arb.alleles, truth.alleles[[2, 0, 3]][:, [0, 3, 4]])
    assert_array_equal(p_arb.missed, truth.missed[[2, 0, 3]][:, [0, 3, 4]])


# ---------------------------------------------------------------------------
# 10. interface/run.py: _phase_costs zero-decode & _model_actions stamp_scope
# ---------------------------------------------------------------------------


def test_i47_13c_10_phase_costs_reads_shape_only_and_model_actions_scopes(tmp_path: Path, monkeypatch) -> None:
    """_phase_costs reads positions length without touching buffer groups; _model_actions enters stamp_scope."""
    store = CheckpointStore(tmp_path)
    publish(store.contig("c1"), "evidence", "a" * 64, {"positions": np.arange(1234, dtype=np.int64)})
    publish(store.contig("c2"), "simulation/reads", "b" * 64, {"positions": np.arange(50, dtype=np.int64)})

    monkeypatch.setattr(
        codec, "_buffer_group_headers", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("scanned buffer groups"))
    )
    monkeypatch.setattr(
        codec, "_read_chunks", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("decoded chunks"))
    )
    prepared = SimpleNamespace(paths=SimpleNamespace(checkpoints=tmp_path), source=None)
    resolved = SimpleNamespace(contigs=("c1", "c2", "c3"), sample_ids=("s0", "s1", "s2"))
    costs = iface_run._phase_costs(prepared, resolved)
    # Exact integer-valued counts cast to float by construction.
    assert costs == {"c1": 1234.0 * 3, "c2": 50.0 * 3, "c3": 1.0}

    # Verify _model_actions wraps cut.nodes construction inside record_support.stamp_scope().
    observed_scopes: list[object] = []

    class _FakeMod:
        @staticmethod
        def task(key, bound, **_kw):
            observed_scopes.append(record_support._STAMP_SCOPE.get())
            return f"task:{key.scope}"

    import importlib

    real_import = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name: _FakeMod if name.endswith(".tasks") else real_import(name))
    from haplotype_reconstruction.engine.graph import TaskKey

    node1 = TaskKey("evidence", "c1", "c1")
    node2 = TaskKey("evidence", "c2", "c2")
    prep2 = SimpleNamespace(
        paths=SimpleNamespace(checkpoints=tmp_path, output=tmp_path / "out"),
        genetic_maps=None,
        manifest={},
        cores=1,
        source=None,
        settings=SimpleNamespace(execution=SimpleNamespace(scratch=tmp_path / "scratch")),
    )
    res2 = SimpleNamespace(analysis=SimpleNamespace(excluded=()))
    cut = SimpleNamespace(nodes=(node1, node2), step="evidence")
    assert record_support._STAMP_SCOPE.get() is None
    actions = iface_run._model_actions(prep2, res2, cut)
    assert record_support._STAMP_SCOPE.get() is None
    assert observed_scopes[0] is not None and observed_scopes[0] is observed_scopes[1]
    assert actions == {node1: "task:c1", node2: "task:c2"}


# ---------------------------------------------------------------------------
# 11. simulation/structure.py: skip unused frequency draw & chunked draw_collapsed
# ---------------------------------------------------------------------------


def test_i47_13c_11_structure_draws_skip_unused_and_stay_bit_identical(monkeypatch) -> None:
    """draw_structure skips (total_sources, V) when genealogy is given; chunked paths stay bit-identical."""
    # 1. With genealogy: rng.random must NEVER be called with a 2-D tuple shape.
    shapes_seen: list[Any] = []
    real_stream = sim_structure.sv_stream

    def spy_stream(*args):
        rng = real_stream(*args)
        real_random = rng.random

        class _Proxy:
            def __getattr__(self, name):
                return getattr(rng, name)

            def random(self, size=None, *a, **kw):
                shapes_seen.append(size)
                return real_random(size, *a, **kw)

        return _Proxy()

    model_sv = sim_structure.StructureModel(
        enabled=True,
        variants=(
            ("inversion", "c1", 10, 20),
            ("deletion", "c1", 30, 40),
            ("duplication", "c1", 50, 60, 80),
        ),
        carrier_frequency=0.37,
    )
    monkeypatch.setattr(sim_structure, "sv_stream", spy_stream)

    def _gen(anchors, uniforms):
        return np.array([[u < 0.5 for u in uniforms], [u >= 0.5 for u in uniforms], [False] * len(uniforms)], dtype=bool)

    sim_structure.draw_structure(model_sv, 19, "c1", 1, 100, 2, _gen)
    assert shapes_seen == [3]

    # 2. Without genealogy: bit-identical to unchunked rng.random(V) + rng.random((S, V)).
    monkeypatch.setattr(sim_structure, "sv_stream", real_stream)
    monkeypatch.setattr(sim_structure, "_SV_DRAW_CHUNK", 3)
    model_rand = replace(
        sim_structure.StructureModel.preset(),
        inversion_rate=2,
        small_inversion_rate_per_mb=15,
        small_inversion_mean_bp=500,
        deletion_rate_per_mb=15,
        deletion_mean_bp=500,
        duplication_rate_per_mb=15,
        duplication_mean_bp=500,
        carrier_frequency=0.41,
    )
    got_sv = sim_structure.draw_structure(model_rand, 77, "c1", 1, 200_000, 6)
    monkeypatch.setattr(sim_structure, "_SV_DRAW_CHUNK", 1_000_000)
    ref_sv = sim_structure.draw_structure(model_rand, 77, "c1", 1, 200_000, 6)
    assert_array_equal(got_sv.carriers, ref_sv.carriers)
    assert_array_equal(got_sv.start, ref_sv.start)

    # 3. draw_collapsed: chunked matches reference full rng.random((S, n))[:, kept] < p bit-for-bit.
    for freq in (0.0, 0.37, 1.0):
        cfg = sim_structure.StructureModel(
            enabled=True,
            collapsed_fraction=0.6,
            collapsed_mean_bp=12,
            collapsed_psv_share=0.5,
            collapsed_carrier_frequency=freq,
        )
        rng_ref = real_stream("simulation.sv.collapsed", 42, "c1")
        extent = 1000
        n = int(rng_ref.poisson(cfg.collapsed_fraction * extent / cfg.collapsed_mean_bp))
        starts = 1 + rng_ref.integers(0, extent, size=n)
        lengths = np.maximum(1, np.rint(rng_ref.exponential(cfg.collapsed_mean_bp, size=n))).astype(np.int64)
        draws = rng_ref.random((5, n))
        kept, last_end = [], 1
        for i in np.argsort(starts, kind="stable"):
            a, b = int(starts[i]), min(int(starts[i] + lengths[i]), extent + 1)
            if a >= last_end and b > a:
                kept.append(int(i))
                last_end = b
        ref_carriers = draws[:, np.asarray(kept, np.int64)] < freq
        monkeypatch.setattr(sim_structure, "_SV_DRAW_CHUNK", 7)
        got_col = sim_structure.draw_collapsed(cfg, 42, "c1", 1, extent, 5)
        assert got_col is not None
        assert_array_equal(got_col.carriers, ref_carriers)


# ---------------------------------------------------------------------------
# 12. simulation/parameters.py & genealogy.py: accurate 3-array comment
# ---------------------------------------------------------------------------


def test_i47_13c_12_genealogy_interval_limit_comment_mentions_three_arrays() -> None:
    """GENEALOGY_INTERVAL_LIMIT stays 60_000_000 and documents 3 float64 arrays (rx, rs, rb ≈ 1.44 GB)."""
    assert GENEALOGY_INTERVAL_LIMIT == 60_000_000
    params_text = Path(sim_params.__file__).read_text(encoding="utf-8")
    gen_text = Path(sim_genealogy.__file__).read_text(encoding="utf-8")
    line = next(ln for ln in params_text.splitlines() if ln.startswith("GENEALOGY_INTERVAL_LIMIT"))
    assert "rb" in line and "1.44 GB" in line
    assert "rx, rs, rb" in gen_text and "1.44 GB" in gen_text


# ---------------------------------------------------------------------------
# 13. evaluation/tasks.py & evaluation/identity.py
# ---------------------------------------------------------------------------


def test_i47_13c_13_evaluate_projected_and_window_mismatches(monkeypatch) -> None:
    """_evaluate_projected avoids copying truth.alleles for identity/permutations/slices; mismatches match when chunked."""
    from tests.methods.evaluation._builders import make_contig_truth, make_crossovers, make_painting, make_phase_arrays

    rng = np.random.default_rng(1313)
    truth_names = ("c", "a", "b", "d")
    positions = np.arange(10, 70, 10, dtype=np.int64)
    founders = np.array([[0, 1, 0, 1, 1, 0], [1, 0, 1, 0, 0, 1]], dtype=np.int8)
    alleles = rng.integers(0, 2, size=(4, 6, 2), dtype=np.int8)
    truth = make_contig_truth(
        truth_names,
        positions,
        alleles,
        founders,
        painting=make_painting([[(0, 6, 0, 1)] for _ in range(4)]),
        crossovers=make_crossovers([]),
    )

    from haplotype_reconstruction.evaluation import evaluate as eval_mod

    seen_alleles: list[np.ndarray] = []
    real_phase_scores = eval_mod.phase_scores

    def spy_phase_scores(product, ptruth, names, counts, *, contig):
        seen_alleles.append(ptruth.alleles)
        return real_phase_scores(product, ptruth, names, counts, contig=contig)

    monkeypatch.setattr(eval_mod, "phase_scores", spy_phase_scores)
    for req_names, row_idx in (
        (truth_names, [0, 1, 2, 3]),  # identity
        (("a", "b", "c", "d"), [1, 2, 0, 3]),  # arbitrary full permutation
        (("a", "b"), [1, 2]),  # contiguous strict slice
        (("d", "b"), [3, 2]),  # reversed contiguous strict slice
    ):
        phase = make_phase_arrays(req_names, positions, alleles[row_idx])
        reader = SimpleNamespace(
            truth_sidecar=object(),
            phase=lambda _c, _p=phase: _p,
            recombination=lambda _c: None,
            simulation_truth=lambda _c: truth,
            observation_axes=lambda _c, _n=req_names: SimpleNamespace(positions=positions, sample_ids=_n),
        )
        task = eval_tasks.EvaluationTask(
            "c1", req_names, (), ("family_phase",), parent_counts=np.arange(len(req_names), dtype=np.int64) % 3
        )
        res = eval_tasks._evaluate_projected(task, reader, truth)
        assert res.chromosome["genotype_errors"] == 0
        assert res.chromosome["switch_errors"] == 0
        assert np.shares_memory(seen_alleles[-1], truth.alleles)

    # _component_window_mismatches chunked vs unchunked parity (full windows, partial windows, and skipped gaps).
    w_size = eval_identity.IDENTITY_WINDOW_MARKERS
    n_rows, n_founders = 6, 8
    total_sites = 5 * w_size + 12
    hap = rng.integers(0, 2, size=(n_founders, total_sites), dtype=np.int8)
    truth_pos = np.arange(total_sites, dtype=np.int64) * 10
    prepared = eval_identity.prepare_identity_truth(
        {"positions": truth_pos, "haplotypes": hap}, np.ones_like(hap, dtype=np.int32)
    )
    # Build index with 2 contiguous full windows, a tiny dropped window (1 site), a partial window, and 2 full windows.
    idx_parts = [
        np.arange(0, 2 * w_size, dtype=np.int64),
        np.array([2 * w_size], dtype=np.int64),
        np.arange(3 * w_size, 3 * w_size + max(eval_identity.LABEL_MIN_CALLS + 1, 2), dtype=np.int64),
        np.arange(4 * w_size, 5 * w_size, dtype=np.int64),
    ]
    index = np.concatenate(idx_parts)
    window = prepared.marker_window[index]
    calls = rng.integers(-1, 2, size=(n_rows, len(index)), dtype=np.int8)

    monkeypatch.setattr(eval_identity, "_MISMATCH_CHUNK_BYTES", 1 << 30)
    ref_w, ref_c, ref_m = eval_identity._component_window_mismatches(calls, index, window, prepared)
    for tiny_budget in (1, 256, 2048, 8192):
        monkeypatch.setattr(eval_identity, "_MISMATCH_CHUNK_BYTES", tiny_budget)
        got_w, got_c, got_m = eval_identity._component_window_mismatches(calls, index, window, prepared)
        assert_array_equal(got_w, ref_w)
        assert_array_equal(got_c, ref_c)
        assert_array_equal(got_m, ref_m)
