"""P4: pooled int32 fine_blocks in calibration pooling and block-sandwich SEs."""

from __future__ import annotations

import numpy as np
import pytest

from haplotype_reconstruction.science.painting import observation_fit
from haplotype_reconstruction.stages.painting import calibration_tasks
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr02")

# Continuous float tolerances (AGENTS 2.6): well above reduction-order rounding, well below meaningful scale.
RTOL, ATOL = 1e-9, 1e-10


def _make_shard(rng, positions_per_sample):
    """Build one synthetic reference-shard dict matching calibration_tasks._gather_reference."""
    lengths = np.array([len(p) for p in positions_per_sample], dtype=np.int64)
    offsets = np.r_[0, lengths.cumsum()]
    total = int(offsets[-1])
    if total == 0:
        return dict(
            offsets=offsets,
            coefficients=np.empty((0, 4), dtype=np.float64),
            positions=np.empty(0, dtype=np.int64),
            fold_seconds=((0.1, 0.1),),
            seconds=0.1,
            cpu_seconds=0.1,
        )
    # Build valid coefficients via collect_cells-compatible positive GLs and laws per cell.
    gl = rng.uniform(0.05, 1.0, size=(total, 3))
    gl /= gl.sum(axis=1, keepdims=True)
    own = rng.dirichlet([3.0, 2.0, 3.0], size=total)
    other = rng.dirichlet([2.0, 2.0, 2.0], size=total)
    l0, l1, l2 = gl[:, 0], gl[:, 1], gl[:, 2]
    p0, p1, p2 = own[:, 0], own[:, 1], own[:, 2]
    q0, q1, q2 = other[:, 0], other[:, 1], other[:, 2]
    contrast = l0 - 2.0 * l1 + l2
    coeffs = np.column_stack((
        p0 * l0 + p1 * l1 + p2 * l2,
        2.0 * p0 * (l1 - l0) + p1 * contrast + 2.0 * p2 * (l1 - l2),
        contrast * (p0 - p1 + p2),
        q0 * l0 + q1 * l1 + q2 * l2,
    ))
    positions = np.concatenate([np.asarray(p, dtype=np.int64) for p in positions_per_sample])
    return dict(
        offsets=offsets,
        coefficients=np.ascontiguousarray(coeffs, dtype=np.float64),
        positions=np.ascontiguousarray(positions, dtype=np.int64),
        fold_seconds=((0.1, 0.1),),
        seconds=0.1,
        cpu_seconds=0.1,
    )


def _legacy_pool_positions(shards_by_contig, contigs):
    """Reference per-contig symmetric fine-block pooling (coarse-aligned per contig, A37-11)."""
    shard_counts = [np.diff(shards_by_contig[c]["offsets"]) for c in contigs]
    counts = np.sum(shard_counts, axis=0, dtype=np.int64)
    offsets = np.r_[0, counts.cumsum()]
    cursor = offsets[:-1].copy()
    coefficients = np.empty((offsets[-1], 4), dtype=np.float64)
    fine_blocks = np.empty(offsets[-1], dtype=np.int32)
    fine_w = observation_fit.SANDWICH_WINDOWS_BP[0]
    coarse = observation_fit.SANDWICH_WINDOWS_BP[-1]
    ratio = coarse // fine_w
    fine_origin = 0
    for c, lengths in zip(contigs, shard_counts, strict=True):
        shard = shards_by_contig[c]
        local_offsets = shard["offsets"]
        lo_all, hi_all = int(local_offsets[0]), int(local_offsets[-1])
        if hi_all > lo_all:
            active_pos = shard["positions"][lo_all:hi_all]
            pos_min, pos_max = int(active_pos.min()), int(active_pos.max())
            for start, lo, hi in zip(cursor, local_offsets[:-1], local_offsets[1:], strict=True):
                if hi <= lo:
                    continue
                stop = start + hi - lo
                coefficients[start:stop] = shard["coefficients"][lo:hi]
                fb_slice, _ = observation_fit.symmetric_fine_blocks(
                    shard["positions"][lo:hi], pos_min, pos_max, fine_w, coarse
                )
                fine_blocks[start:stop] = fb_slice + fine_origin
            fine_origin += ratio * ((pos_max - pos_min) // coarse + 1)
        cursor += lengths
    return observation_fit.Cells(coefficients, offsets, fine_blocks=fine_blocks)


def _assert_fits_equivalent(fit_a, fit_b):
    assert fit_a["observed_cells"] == fit_b["observed_cells"]
    assert fit_a["unresolved"] == fit_b["unresolved"]
    assert fit_a["allele_misread_at_bound"] == fit_b["allele_misread_at_bound"]
    assert fit_a["epsilon_at_bound"] == fit_b["epsilon_at_bound"]
    np.testing.assert_allclose(fit_a["epsilon"], fit_b["epsilon"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(fit_a["allele_misread"], fit_b["allele_misread"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(fit_a["sample_rates"], fit_b["sample_rates"], rtol=RTOL, atol=ATOL)
    if fit_b["eps_d_correlation"] is None:
        assert fit_a["eps_d_correlation"] is None
    else:
        np.testing.assert_allclose(fit_a["eps_d_correlation"], fit_b["eps_d_correlation"], rtol=RTOL, atol=ATOL)
    assert tuple(fit_a["sandwich"].keys()) == tuple(fit_b["sandwich"].keys())
    for key, ref in fit_b["sandwich"].items():
        got = fit_a["sandwich"][key]
        assert got["blocks"] == ref["blocks"], key
        for field in ("d_se", "epsilon_se", "correlation"):
            if ref[field] is None:
                assert got[field] is None, (key, field)
            else:
                np.testing.assert_allclose(got[field], ref[field], rtol=RTOL, atol=ATOL)
        for field in ("d_interval", "epsilon_interval"):
            if ref[field] is None:
                assert got[field] is None, (key, field)
            else:
                np.testing.assert_allclose(got[field], ref[field], rtol=RTOL, atol=ATOL)


def test_pooled_fine_blocks_match_legacy_positions_across_boundaries_gaps_empty_and_permuted(monkeypatch):
    """Exact equivalence vs legacy int64 positions across exact 50 kb/500 kb boundaries, sparse gaps,
    1-site contig, empty contig, excluded samples, >2.1 Gb base bp, non-monotone contig & shard order."""
    rng = np.random.default_rng(44101)
    # 5 samples: sample 2 is completely excluded (0 observed cells everywhere); sample 4 only observed on 2 contigs.
    # Contig 1: exact 50 kb and 500 kb boundaries (0, 49_999, 50_000, ..., 1_000_000) + base shift.
    c1_pos = np.array([
        12_345, 12_345 + 49_999, 12_345 + 50_000, 12_345 + 99_999, 12_345 + 100_000,
        12_345 + 499_999, 12_345 + 500_000, 12_345 + 550_000, 12_345 + 999_999, 12_345 + 1_000_000,
    ], dtype=np.int64)
    # Contig 2: empty contig (0 observed cells across all samples).
    # Contig 3: 1-site contig (span_bp == 0), > 2.1 Gb coordinate.
    c3_pos = np.array([3_000_000_123], dtype=np.int64)
    # Contig 4: sparse multi-Mb gaps with exact 499_999 span sub-range + large jump.
    c4_pos = np.array([
        5_000, 5_000 + 25_000, 5_000 + 499_999, 5_000 + 3_250_000, 5_000 + 3_300_000, 5_000 + 6_000_000,
    ], dtype=np.int64)
    # Contig 5: non-monotone (shuffled) positions inside each sample shard!
    c5_sorted = np.arange(0, 1_600_000, 35_000, dtype=np.int64) + 77_000
    c5_permuted = [c5_sorted[rng.permutation(len(c5_sorted))] for _ in range(5)]

    shards = {
        "c_bounds": _make_shard(rng, [c1_pos, c1_pos[1:], [], c1_pos[:-1], c1_pos[::2]]),
        "c_empty_mid": _make_shard(rng, [[], [], [], [], []]),
        "c_one_site": _make_shard(rng, [c3_pos, [], [], c3_pos, []]),
        "c_sparse": _make_shard(rng, [c4_pos, c4_pos[[0, 2, 4]], [], c4_pos[1:], []]),
        "c_nonmono": _make_shard(rng, [c5_permuted[0], c5_permuted[1], [], c5_permuted[3], c5_permuted[4]]),
        "c_empty_end": _make_shard(rng, [[], [], [], [], []]),
    }

    requested_fields = []

    def fake_stored(store, manifest, product, contig=None, *, fold=None, fields=None):
        assert product == "reference"
        requested_fields.append((contig, fields))
        shard = shards[contig]
        return {k: shard[k] for k in fields}

    monkeypatch.setattr(calibration_tasks, "_stored", fake_stored)

    for order in (
        ("c_bounds", "c_empty_mid", "c_one_site", "c_sparse", "c_nonmono", "c_empty_end"),
        ("c_empty_end", "c_nonmono", "c_one_site", "c_sparse", "c_empty_mid", "c_bounds"),
    ):
        requested_fields.clear()
        pooled, headers = calibration_tasks._pooled_cells(None, {}, order)
        assert len(headers) == len(order)
        assert pooled.markers is None and pooled.positions is None
        assert pooled.fine_blocks is not None and pooled.fine_blocks.dtype == np.int32
        # Verify "markers" is never requested on shard reads!
        load_calls = [fields for _, fields in requested_fields if "coefficients" in fields]
        assert len(load_calls) == len(order)
        assert all(fields == ("coefficients", "positions") for fields in load_calls)

        legacy = _legacy_pool_positions(shards, order)
        np.testing.assert_array_equal(pooled.offsets, legacy.offsets)
        np.testing.assert_array_equal(pooled.coefficients, legacy.coefficients)
        # Verify fine_blocks matches reference per-contig symmetric fine blocks exactly!
        np.testing.assert_array_equal(pooled.fine_blocks, legacy.fine_blocks)

        fit_p4 = observation_fit.fit(pooled, 0.01)
        fit_legacy = observation_fit.fit(legacy, 0.01)
        _assert_fits_equivalent(fit_p4, fit_legacy)
        assert fit_p4["sandwich"]["50000"]["blocks"] > fit_p4["sandwich"]["500000"]["blocks"] >= 4


def test_sampling_uncertainty_mid_coarse_block_offset_and_empty_fine_blocks():
    """Mid-coarse-block starting positions match symmetric fine_blocks identically (int32 & int64)."""
    rng = np.random.default_rng(44102)
    n_samples, n_sites = 4, 260
    gl, obs = B.likelihoods_from_dosage(rng, rng.integers(0, 3, size=(n_samples, n_sites)), depth=4.0)
    pred = rng.dirichlet([3.0, 2.0, 3.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    sites = np.arange(n_sites, dtype=np.int64)
    sums = pred.astype(np.float64).sum(axis=0)
    fine_w = observation_fit.SANDWICH_WINDOWS_BP[0]
    coarse_w = observation_fit.SANDWICH_WINDOWS_BP[-1]

    for start_bp in (175_000, 675_000, 1_499_999):
        positions = start_bp + np.arange(n_sites, dtype=np.int64) * 7_500
        cells_pos = observation_fit.collect_cells(gl, obs, sites, pred, sums, n_samples, positions=positions)
        pmin, pmax = int(cells_pos.positions.min()), int(cells_pos.positions.max())
        fb_raw, _ = observation_fit.symmetric_fine_blocks(cells_pos.positions, pmin, pmax, fine_w, coarse_w)
        fb_i32 = fb_raw.astype(np.int32)
        fb_i64 = fb_raw.astype(np.int64)
        cells_fb32 = observation_fit.Cells(cells_pos.coefficients, cells_pos.offsets, fine_blocks=fb_i32)
        cells_fb64 = observation_fit.Cells(cells_pos.coefficients, cells_pos.offsets, fine_blocks=fb_i64)

        fit_ref = observation_fit.fit(cells_pos, 0.01)
        fit_32 = observation_fit.fit(cells_fb32, 0.01)
        fit_64 = observation_fit.fit(cells_fb64, 0.01)
        _assert_fits_equivalent(fit_32, fit_ref)
        _assert_fits_equivalent(fit_64, fit_ref)

    # Empty fine_blocks Cells returns (None, {}) cleanly.
    empty = observation_fit.Cells(
        np.empty((0, 4), dtype=np.float64),
        np.zeros(n_samples + 1, dtype=np.int64),
        fine_blocks=np.empty(0, dtype=np.int32),
    )
    corr, win = observation_fit.sampling_uncertainty(
        empty, np.full(n_samples + 1, 0.01), 0.01, np.zeros(n_samples, dtype=bool)
    )
    assert corr is None and win == {}


def test_pooled_fine_blocks_int32_overflow_guard(monkeypatch):
    """_pooled_cells raises OverflowError when pooled fine_blocks indices would exceed int32 maximum."""
    rng = np.random.default_rng(44103)
    fine_w = observation_fit.SANDWICH_WINDOWS_BP[0]
    coarse_w = observation_fit.SANDWICH_WINDOWS_BP[-1]
    ratio = coarse_w // fine_w
    int32_max = int(np.iinfo(np.int32).max)

    # Largest coarse-aligned block count whose max index (next_origin - 1) fits in int32:
    # next_origin = ratio * coarse_blocks <= int32_max + 1 -> max coarse_blocks = (int32_max + 1) // ratio.
    max_coarse_blocks = (int32_max + 1) // ratio
    # A single contig spanning (max_coarse_blocks - 1) * coarse_w fits exactly (next_origin - 1 <= int32_max).
    edge_span = (max_coarse_blocks - 1) * coarse_w
    # One more coarse block overflows int32 (next_origin - 1 > int32_max).
    overflow_span = max_coarse_blocks * coarse_w

    shards_ok = {
        "c_edge": _make_shard(rng, [np.array([0, edge_span], dtype=np.int64), []]),
    }
    monkeypatch.setattr(
        calibration_tasks,
        "_stored",
        lambda store, manifest, product, contig=None, *, fold=None, fields=None: {
            k: shards_ok[contig][k] for k in fields
        },
    )
    pooled_ok, _ = calibration_tasks._pooled_cells(None, {}, ("c_edge",))
    assert pooled_ok.fine_blocks.dtype == np.int32
    expected_fb, _ = observation_fit.symmetric_fine_blocks(
        np.array([0, edge_span], dtype=np.int64), 0, edge_span, fine_w, coarse_w
    )
    np.testing.assert_array_equal(pooled_ok.fine_blocks, expected_fb.astype(np.int32))

    # Single-contig overflow:
    shards_over_single = {
        "c_over": _make_shard(rng, [np.array([0, overflow_span], dtype=np.int64), []]),
    }
    monkeypatch.setattr(
        calibration_tasks,
        "_stored",
        lambda store, manifest, product, contig=None, *, fold=None, fields=None: {
            k: shards_over_single[contig][k] for k in fields
        },
    )
    with pytest.raises(OverflowError, match="int32"):
        calibration_tasks._pooled_cells(None, {}, ("c_over",))

    # Multi-contig overflow (first contig fits at edge, second nonempty contig pushes past int32_max):
    shards_over_multi = {
        "c_edge": shards_ok["c_edge"],
        "c_next": _make_shard(rng, [np.array([100], dtype=np.int64), []]),
    }
    monkeypatch.setattr(
        calibration_tasks,
        "_stored",
        lambda store, manifest, product, contig=None, *, fold=None, fields=None: {
            k: shards_over_multi[contig][k] for k in fields
        },
    )
    with pytest.raises(OverflowError, match="int32"):
        calibration_tasks._pooled_cells(None, {}, ("c_edge", "c_next"))


def test_fine_blocks_zero_int64_promotion_and_declared_numba_overloads(monkeypatch):
    """sampling_uncertainty keeps int32 fine_blocks in int32 (zero promotion, zero copy when writable)
    and compiles strictly within _block_influences's declared overloads."""
    rng = np.random.default_rng(44104)
    n_samples, n_sites = 3, 120
    gl, obs = B.likelihoods_from_dosage(rng, rng.integers(0, 3, size=(n_samples, n_sites)), depth=4.0)
    pred = rng.dirichlet([3.0, 2.0, 3.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    positions = np.arange(n_sites, dtype=np.int64) * 10_000 + 5_000
    sites = np.arange(n_sites, dtype=np.int64)
    sums = pred.astype(np.float64).sum(axis=0)

    cells_pos = observation_fit.collect_cells(gl, obs, sites, pred, sums, n_samples, positions=positions)
    fb = np.ascontiguousarray(cells_pos.positions // observation_fit.SANDWICH_WINDOWS_BP[0], dtype=np.int32)
    cells_fb = observation_fit.Cells(cells_pos.coefficients, cells_pos.offsets, fine_blocks=fb)

    fb_ro = fb.copy()
    fb_ro.flags.writeable = False
    cells_fb_ro = observation_fit.Cells(cells_pos.coefficients, cells_pos.offsets, fine_blocks=fb_ro)

    seen_calls = []
    real_kernel = observation_fit._block_influences

    def spy_block_influences(*args):
        coords_arg = args[2]
        width_arg = args[11]
        seen_calls.append((coords_arg.dtype, coords_arg is fb, width_arg))
        return real_kernel(*args)

    monkeypatch.setattr(observation_fit, "_block_influences", spy_block_influences)

    theta = np.full(n_samples + 1, 0.01, dtype=np.float64)
    observed = np.ones(n_samples, dtype=bool)
    observation_fit.sampling_uncertainty(cells_pos, theta, 0.01, observed)
    observation_fit.sampling_uncertainty(cells_fb, theta, 0.01, observed)
    observation_fit.sampling_uncertainty(cells_fb_ro, theta, 0.01, observed)

    assert seen_calls == [
        (np.dtype(np.int64), False, observation_fit.SANDWICH_WINDOWS_BP[0]),
        (np.dtype(np.int32), True, 1),   # zero promotion AND zero copy!
        (np.dtype(np.int32), False, 1),  # frozen int32 copied as writable int32, never int64!
    ]

    declared = set(real_kernel.kernel_declaration.overloads)
    compiled = {tuple(sig) for sig in real_kernel.signatures}
    assert len(declared) == 2
    assert compiled == declared, (compiled, declared)
