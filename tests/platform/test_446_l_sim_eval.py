"""Regression tests for release 4.46 simulation/ and evaluation/ scaling & loop-safety fixes (SL-01..SL-10, SN-01..SN-05)."""

from __future__ import annotations

import math
import time
from bisect import bisect_left, bisect_right, insort
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.errors import InputError, SettingsError
from haplotype_reconstruction.core.random import stream
from haplotype_reconstruction.evaluation import evaluate as eval_mod
from haplotype_reconstruction.evaluation.identity import (
    STRATA,
    _component_window_mismatches,
    evaluate_identity_stage,
    prepare_identity_truth,
)
from haplotype_reconstruction.evaluation.metrics import (
    _fill_chunk_absent,
    _merge_sorted_intervals,
    _prepare_absent_intervals,
    released_phase_counts,
)
from haplotype_reconstruction.evaluation.parameters import (
    COVERAGE_MAX_GAP,
    IDENTITY_WINDOW_MARKERS,
    LABEL_ERROR_FRACTION,
    LABEL_MARGIN,
    LABEL_MIN_CALLS,
    LABEL_MIN_ERRORS,
)
from haplotype_reconstruction.simulation import genealogy, reads, sites, source
from haplotype_reconstruction.simulation.artefacts import ArtefactModel, ArtefactRegion, draw_site_artefacts
from haplotype_reconstruction.simulation.design import (
    PedigreeRow,
    PopulationSpec,
    ReadModel,
    SimulationConfig,
    SimulationDesign,
    SiteSpec,
    SourceSpec,
    StockSpec,
)
from haplotype_reconstruction.simulation.haplotypes import Extent, Mosaic, founder_mosaic
from haplotype_reconstruction.simulation.pedigree import (
    gamete,
    simulate_explicit_pedigree,
    simulate_pedigree,
)
from haplotype_reconstruction.simulation.reads import (
    LIBRARY_DONOR,
    _donor_window_alt,
    _fragment_intervals_kernel,
    _fragment_own_batch_kernel,
    contamination_levels,
    precompute_read_aggregates,
    read_inputs,
    read_rows,
)
from haplotype_reconstruction.simulation.sites import (
    Profile,
    _draw_count_from_runs,
    _wide_threshold_compressed,
    realise_profile,
)
from haplotype_reconstruction.simulation.source import (
    FounderTemplate,
    _cached_cross_plan,
    _cached_read_seeds,
    contig_read_inputs,
    prepare_contig,
    prepare_stocks,
    streamed_cross,
)
from haplotype_reconstruction.simulation.stocks import stock_gamete
from haplotype_reconstruction.simulation.structure import (
    DELETION,
    DUPLICATION,
    INVERSION,
    MOVED,
    ORDER,
    REVERSED,
    UNLINKED,
    ContigStructure,
    StructuralVariant,
    StructureModel,
    StructureReads,
    _blocks,
    _check_layout,
    _owners,
    _random_variants,
    filter_crossovers,
    structured_transmit,
)
from haplotype_reconstruction.simulation.truth import COMPLETE


# ---------------------------------------------------------------------------
# SL-01: genealogy._traverse_kernel geometric capacity growth
# ---------------------------------------------------------------------------


def _run_traverse_case(n_seg: int, block: int, ceiling: int, seed: int = 7, *, by_bp: bool = False, py: bool = False):
    n = 2
    pp = np.array([-1], dtype=np.int64)
    ps = np.array([np.inf], dtype=np.float64)
    pz = np.array([1.0], dtype=np.float64)
    parent = np.array([2, 2, -1], dtype=np.int64)
    left = np.array([-1, -1, 0], dtype=np.int64)
    right = np.array([-1, -1, 1], dtype=np.int64)
    time_arr = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    npop = np.zeros(3, dtype=np.int64)
    length = 1e-4
    seg_x = np.linspace(0.0, length, n_seg + 1, dtype=np.float64)
    carried = np.ones((n_seg, n), dtype=np.bool_)
    carried[1::2, 0] = False
    seg_bp = (
        np.r_[-np.inf, np.arange(1, n_seg, dtype=np.float64), np.inf] if by_bp else np.empty(0, dtype=np.float64)
    )
    empty = np.empty(0, dtype=np.float64)
    rng = np.random.default_rng(seed)
    fn = genealogy._traverse_kernel.py_func if py else genealogy._traverse_kernel
    return fn(
        2, length, pp, ps, pz, rng, seg_x, carried, empty, empty, seg_bp, empty,
        True, block, ceiling, parent, left, right, time_arr, npop, -1,
    )


def test_sl01_genealogy_geometric_growth(monkeypatch):
    # Exact parity between tiny initial block=1 and full preallocated block (both plain and by_bp).
    for by_bp in (False, True):
        res_small = _run_traverse_case(1_500, block=1, ceiling=10_000, by_bp=by_bp)
        res_big = _run_traverse_case(1_500, block=10_000, ceiling=10_000, by_bp=by_bp)
        # Same operations in the same order: outputs are stored/copied identically.
        np.testing.assert_array_equal(res_small[0], res_big[0])
        np.testing.assert_array_equal(res_small[1], res_big[1])
        assert res_small[2] == res_big[2]
        np.testing.assert_array_equal(res_small[5], res_big[5])
        assert len(res_small[0]) >= 1_500

    # Verify O(log I) reallocations (not O(I) from linear cap + block) via Python fallback spy.
    real_empty = np.empty
    alloc_count = 0

    def spy_empty(*args, **kwargs):
        nonlocal alloc_count
        alloc_count += 1
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(genealogy.np, "empty", spy_empty)
    _run_traverse_case(2_048, block=1, ceiling=100_000, by_bp=True, py=True)
    # 12 doublings * 3 arrays = 36 reallocs plus ~10 scratch arrays (linear would do > 6,000).
    assert alloc_count < 80
    monkeypatch.undo()

    # Zero initial block with positive ceiling still grows cleanly; hitting ceiling still raises ValueError.
    res_zero = _run_traverse_case(16, block=0, ceiling=100)
    assert len(res_zero[0]) >= 16
    with pytest.raises(ValueError, match="ceiling"):
        _run_traverse_case(50, block=4, ceiling=10)

    # Large nrec with block=1 runs well below linear copy time (50k^2 / 2 ~ 1.25e9 copies if linear).
    t0 = time.perf_counter()
    res_large = _run_traverse_case(50_000, block=1, ceiling=200_000, by_bp=True)
    assert len(res_large[0]) >= 50_000
    assert time.perf_counter() - t0 < 5.0


# ---------------------------------------------------------------------------
# SL-02: sites.py 3 infinite-loop hazards
# ---------------------------------------------------------------------------


def test_sl02_realise_profile_guards():
    rng = np.random.default_rng(1)
    for bad in (0.0, 1e-300, 1e-18, 0.5, -1.0, math.nan, math.inf):
        with pytest.raises(InputError):
            Profile("cascade", np.zeros(5), masked_fraction=0.5, masked_mean_bp=bad)

    # Even if frozen validation is bypassed, realise_profile rejects masked_mean_bp < 1 bp.
    bypassed = Profile("cascade", np.zeros(5), masked_fraction=0.5, masked_mean_bp=10.0)
    object.__setattr__(bypassed, "masked_mean_bp", 1e-300)
    with pytest.raises(InputError):
        realise_profile((1, 100), bypassed, rng)

    # Preserves exact RNG draw order on normal inputs.
    spec = Profile("cascade", np.array([0.0, 0.0, 0.0, 0.0, 0.0]), masked_fraction=0.4, masked_mean_bp=5.0)
    r_actual = np.random.default_rng(123)
    out = realise_profile((1, 200), spec, r_actual)
    r_ref = np.random.default_rng(123)
    for scale in (10, 100, 1_000, 10_000, 100_000):
        a, b = int(math.floor(0 / scale)), int(math.floor(199 / scale))
        r_ref.standard_normal(b - a + 1)
    hazard = -np.log1p(-0.4)
    rate = hazard / 5.0
    k = r_ref.poisson(hazard)
    r_ref.exponential(5.0, k)
    x = 1.0
    while True:
        x += r_ref.exponential(1 / rate)
        if x > 200.0:
            break
        r_ref.exponential(5.0)
    assert r_actual.bit_generator.state == r_ref.bit_generator.state
    assert len(out.mask_starts) == len(out.mask_ends)

    # Large float64 coordinate where ulp(x) >= 1 and subnormal rate == 0 both terminate cleanly.
    big = float(2**53)
    res_big = realise_profile((big, big + 64.0), Profile("cascade", np.zeros(5), 0.5, 1.0), np.random.default_rng(2))
    assert np.all(np.isfinite(res_big.mask_starts))
    res_tiny_frac = realise_profile(
        (1.0, 100.0), Profile("cascade", np.zeros(5), 1e-320, 1e10), np.random.default_rng(3)
    )
    assert len(res_tiny_frac.mask_starts) == 0


def test_sl02_wide_threshold_compressed_overflow_guard():
    ld_max = np.finfo(np.longdouble).max
    # Lower at/near longdouble max, zero lower, zero weight, and unreachable target all terminate cleanly.
    for u, m, target, lower in (
        ([5e-324], [100], 50.0, float(np.finfo(np.float64).max)),
        ([5e-324], [100], 50.0, ld_max),
        ([5e-324], [100], 50.0, ld_max / np.longdouble(1.5)),
        ([1e-320], [10], 20.0, 1e308),
        ([0.0], [100], 50.0, 1e308),
        ([1e-308], [100], 50.0, 0.0),
    ):
        c = _wide_threshold_compressed(np.array(u, dtype=np.float64), np.array(m, dtype=np.int64), target, lower)
        assert np.isfinite(c) and 0 <= c <= ld_max

    # Normal extended-range solve still hits target accurately.
    u_ok = np.array([1e-308], dtype=np.float64)
    m_ok = np.array([1_000], dtype=np.int64)
    c_ok = _wide_threshold_compressed(u_ok, m_ok, 500.0, 1e307)
    exp_val = float(np.sum(m_ok.astype(np.longdouble) * (-np.expm1(-c_ok * u_ok.astype(np.longdouble)))))
    # Wide-range bisection tolerance (80 steps on factor-of-2 bracket).
    assert exp_val == pytest.approx(500.0, rel=1e-9, abs=1e-10)


def test_sl02_draw_count_from_runs_underflow_guard(monkeypatch):
    r_starts = np.array([1], dtype=np.int64)
    r_counts = np.array([10_000], dtype=np.int64)

    # Zero weights fail fast instead of looping forever.
    with pytest.raises(InputError):
        _draw_count_from_runs(r_starts, r_counts, np.array([0.0]), 10, np.random.default_rng(1))

    # Simulate 53-bit longdouble cap where c_hi * 5e-324 underflows expected hits to ~1e-12: rescaling recovers.
    real_wide = sites._wide_threshold_compressed
    monkeypatch.setattr(sites, "_wide_threshold_compressed", lambda *a, **k: np.float64(np.finfo(np.float64).max))
    picked = _draw_count_from_runs(r_starts, r_counts, np.array([5e-324]), 12, np.random.default_rng(4))
    monkeypatch.setattr(sites, "_wide_threshold_compressed", real_wide)
    assert len(picked) == 12
    assert np.all(np.diff(picked) > 0)
    assert picked[0] >= 1 and picked[-1] <= 10_000

    # Zero-hit probability after rescaling fails cleanly instead of looping forever.
    monkeypatch.setattr(sites, "_run_hit_probs", lambda c_hi, vals: np.zeros_like(vals))
    with pytest.raises(InputError):
        _draw_count_from_runs(r_starts, r_counts, np.array([1.0]), 10, np.random.default_rng(5))

    # Tiny nonzero probability exhausting retry streak raises InputError cleanly.
    monkeypatch.setattr(sites, "_run_hit_probs", lambda c_hi, vals: np.full_like(vals, 1e-15))
    with pytest.raises(InputError):
        _draw_count_from_runs(r_starts, r_counts, np.array([1.0]), 10, np.random.default_rng(6))


# ---------------------------------------------------------------------------
# SL-03: pedigree.gamete & stocks.stock_gamete bp >= 2**53 guard
# ---------------------------------------------------------------------------


def test_sl03_gamete_and_stock_gamete_large_bp():
    base = 2**53
    parent = [founder_mosaic(float(base), 0, 0), founder_mosaic(float(base), 1, 1)]
    # int64 and float64 coordinates >= 2**53 where float64(bp) + 1.0 == float64(bp) both terminate cleanly.
    for locs in (
        np.array([base, base + 20, base + 40], dtype=np.int64),
        np.array([float(base), float(base + 40)], dtype=np.float64),
    ):
        _, _, events = gamete(parent, parent, locs, recombination_rate=0.5, mutation_rate=0.0, rng=np.random.default_rng(9))
        assert np.all(np.isfinite(events))

    cmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=50_000_000.0)  # 0.5 / bp
    m = stock_gamete(parent, Extent(float(base), float(base + 40)), cmap, np.random.default_rng(10))
    assert len(m.starts) >= 1

    # v4.53.0 D02-18: continuous homogeneous Poisson crossovers match constant-rate linear ChromosomeGeneticMap.
    locs_norm = np.arange(1, 5_001, dtype=np.int64)
    p_norm = [founder_mosaic(1.0, 0, 0), founder_mosaic(1.0, 1, 1)]
    r1 = np.random.default_rng(42)
    _, _, ev1 = gamete(p_norm, p_norm, locs_norm, recombination_rate=2e-3, mutation_rate=0.0, rng=r1)
    r2 = np.random.default_rng(42)
    lin_map = ChromosomeGeneticMap(
        "c1",
        positions_bp=np.array([1.0, 5_000.0]),
        map_cm=np.array([0.0, (5_000.0 - 1.0) * 2e-3 * 100.0]),
    )
    _, _, ev2 = gamete(p_norm, p_norm, locs_norm, recombination_rate=2e-3, mutation_rate=0.0, rng=r2, chromosome_map=lin_map)
    # Same continuous Poisson arrivals mapped linearly. rtol=1e-9/atol=1e-8 well above float64 rounding.
    np.testing.assert_allclose(ev1, ev2, rtol=1e-9, atol=1e-8)
    assert r1.bit_generator.state == r2.bit_generator.state


# ---------------------------------------------------------------------------
# SL-04: evaluation/metrics._fill_chunk_absent O(N(D + L)) sweep
# ---------------------------------------------------------------------------


def test_sl04_fill_chunk_absent_parity_and_large_d():
    rng = np.random.default_rng(17)
    n_samples, n_sites, n_dels = 6, 311, 120
    # Mix unsorted, overlapping, touching, out-of-range, and empty [s, s) intervals.
    starts = rng.integers(-5, n_sites + 5, size=n_dels, dtype=np.int64)
    lens = rng.integers(0, 40, size=n_dels, dtype=np.int64)
    ends = starts + lens
    # Add a chromosome-spanning deletion to verify nested intervals do not stall the cursor.
    starts[0], ends[0] = 0, n_sites
    carries = rng.random((n_samples, n_dels)) < 0.25

    dense = np.zeros((n_samples, n_sites), dtype=np.bool_)
    for s in range(n_samples):
        for d in np.flatnonzero(carries[s]):
            lo, hi = max(0, int(starts[d])), min(n_sites, int(ends[d]))
            if lo < hi:
                dense[s, lo:hi] = True

    truth = rng.integers(0, 2, size=(n_samples, n_sites, 2), dtype=np.int8)
    calls = truth.copy()
    calls[:, ::11] = calls[:, ::11, ::-1]
    comp = np.zeros(n_sites, dtype=np.int64)
    pos = np.arange(1, n_sites + 1, dtype=np.int64) * 100

    ref = released_phase_counts(calls, truth, comp, None, pos, absent=dense, return_allele_counts=True)
    for chunk in (7, 16, n_sites, n_sites + 10):
        got = released_phase_counts(
            calls, truth, comp, None, pos, absent_intervals=(starts, ends, carries),
            return_allele_counts=True, _chunk_size=chunk,
        )
        np.testing.assert_array_equal(got[0], ref[0])
        for a, b in zip(got[1], ref[1], strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(got[2], ref[2], strict=True):
            np.testing.assert_array_equal(a, b)
        assert got[3:] == ref[3:]

    # Direct _fill_chunk_absent check: cursor sweep, cursorless searchsorted, and legacy 7-arg signature.
    sd = _prepare_absent_intervals((starts, ends, carries))
    dels0 = np.flatnonzero(sd[2][0])
    merged0 = _merge_sorted_intervals(sd[0][dels0], sd[1][dels0])
    buf = np.empty(13, dtype=np.bool_)
    cur = [0]
    for left in range(0, n_sites, 13):
        right = min(n_sites, left + 13)
        np.testing.assert_array_equal(
            _fill_chunk_absent(None, None, 0, (), left, right, buf, merged_intervals=merged0, cursor=cur),
            dense[0, left:right],
        )
        np.testing.assert_array_equal(
            _fill_chunk_absent(None, None, 0, (), left, right, buf, merged_intervals=merged0),
            dense[0, left:right],
        )
        np.testing.assert_array_equal(
            _fill_chunk_absent(None, (starts, ends, carries), 0, np.flatnonzero(carries[0]), left, right, buf),
            dense[0, left:right],
        )

    # Large D scaling: 20k deletions over 100k sites across 1,563 chunks of 64.
    big_l, big_d = 100_000, 20_000
    b_starts = np.arange(0, big_d, dtype=np.int64) * 5
    b_ends = b_starts + 3
    b_carries = np.ones((1, big_d), dtype=np.bool_)
    b_calls = np.zeros((1, big_l, 2), dtype=np.int8)
    b_calls[:, :, 1] = 1
    t0 = time.perf_counter()
    res_big = released_phase_counts(
        b_calls, b_calls, np.zeros(big_l, dtype=np.int64), None, np.arange(1, big_l + 1, dtype=np.int64),
        absent_intervals=(b_starts, b_ends, b_carries), return_allele_counts=True, _chunk_size=64,
    )
    assert res_big[4] == big_d * 3
    assert time.perf_counter() - t0 < 2.0


# ---------------------------------------------------------------------------
# SL-05: evaluation/identity.py sparse span parity & scaling
# ---------------------------------------------------------------------------


def _dense_identity_reference(panels, prepared, flags=None):
    positions = prepared.positions
    founders = len(prepared.haplotypes)
    windows = prepared.windows
    marker_window = prepared.marker_window
    centre = prepared.centre
    window_class = prepared.window_class
    eligible = prepared.eligible
    pair_gap = prepared.pair_gap
    keys = [f"{k}_{v}_{n}" for k in ("direct", "gap") for v in ("correct", "wrong") for n in STRATA]
    single = {k: 0 for k in keys}
    single.update(flagged_correct=0, flagged_wrong=0, labelled_cells=0)
    set_res = dict(direct_correct=0, direct_wrong=0, gap_correct=0, gap_wrong=0)
    single_gap = np.zeros((founders, windows), dtype=np.int32)
    single_cls = np.zeros((founders, windows), dtype=np.int8)
    for f in range(founders):
        ew = np.flatnonzero(eligible[f])
        if len(ew) > 1:
            gaps = np.diff(ew)
            keep = gaps <= COVERAGE_MAX_GAP
            single_gap[f, ew[1:][keep]] = gaps[keep]
            single_cls[f, ew[1:][keep]] = np.where(np.minimum(window_class[f, ew[:-1][keep]], window_class[f, ew[1:][keep]]) >= 2, 2, 1)
    cov_s = np.zeros((founders, windows), dtype=bool)
    cov_su = np.zeros((founders, windows), dtype=bool)
    cov_set = np.zeros((founders, windows), dtype=bool)
    sizes = np.zeros(founders + 1, dtype=np.int64)
    for comp, (p_sites, calls) in enumerate(panels):
        idx = np.searchsorted(positions, np.asarray(p_sites))
        occ_w, n_counts, mm = _component_window_mismatches(np.asarray(calls), idx, marker_window[idx], prepared)
        if not len(occ_w) or not len(calls) or not founders:
            continue
        part = np.partition(mm, 1, axis=1)
        best, second = part[:, 0, :], part[:, 1, :]
        # v4.53.0 D02-06: linear mismatch tolerance without floor staircase.
        base_ok = (n_counts >= LABEL_MIN_CALLS) & (best <= np.maximum(float(LABEL_MIN_ERRORS), LABEL_ERROR_FRACTION * n_counts + 1e-12))
        labels = np.full((len(calls), windows), -1, dtype=np.int32)
        labels[:, occ_w] = np.where(base_ok & ((second - best) >= LABEL_MARGIN), np.argmin(mm, axis=1), -1)
        single["labelled_cells"] += int(np.count_nonzero(labels >= 0))
        members = np.zeros((len(calls), founders, windows), dtype=bool)
        members[:, :, occ_w] = (mm - best[:, None, :] < LABEL_MARGIN) & base_ok[:, None, :]
        for row in range(len(calls)):
            marks = None if flags is None else flags.get(comp, {}).get(row)
            lw = np.flatnonzero(labels[row] >= 0).tolist()
            for a, b in zip(lw[:-1], lw[1:], strict=True):
                fa, fb = int(labels[row, a]), int(labels[row, b])
                good = fa == fb
                st = min(int(window_class[fa, a]), int(window_class[fa, b])) if good else int(window_class[fa, b])
                single[f"{'direct' if b == a + 1 else 'gap'}_{'correct' if good else 'wrong'}_{STRATA[st]}"] += 1
                if marks is not None and np.any((marks > centre[a]) & (marks <= centre[b])):
                    single["flagged_correct" if good else "flagged_wrong"] += 1
            for w1 in range(windows):
                f = int(labels[row, w1])
                if f < 0:
                    continue
                for g in range(1, min(COVERAGE_MAX_GAP, windows - 1 - w1) + 1):
                    w2 = w1 + g
                    if labels[row, w2] != f or single_gap[f, w2] != g:
                        continue
                    if all(labels[row, u] in (-1, f) for u in range(w1 + 1, w2)):
                        cov_s[f, w2] = True
                        if marks is None or not np.any((marks > centre[w1]) & (marks <= centre[w2])):
                            cov_su[f, w2] = True
            sizes += np.bincount(members[row].sum(axis=0)[occ_w], minlength=founders + 1)
            sw = np.flatnonzero(members[row].any(axis=0)).tolist()
            for a, b in zip(sw[:-1], sw[1:], strict=True):
                good = bool(np.any(members[row, :, a] & members[row, :, b]))
                set_res[f"{'direct' if b == a + 1 else 'gap'}_{'correct' if good else 'wrong'}"] += 1
            labelled_mask = members[row].any(axis=0)
            for f in range(founders):
                for w1 in range(windows):
                    if not members[row, f, w1]:
                        continue
                    for g in range(1, min(COVERAGE_MAX_GAP, windows - 1 - w1) + 1):
                        w2 = w1 + g
                        if members[row, f, w2] and pair_gap[f, w2] == g and all(
                            members[row, f, u] or not labelled_mask[u] for u in range(w1 + 1, w2)
                        ):
                            cov_set[f, w2] = True
    for cls_id, name in ((1, "single"), (2, "multi")):
        m = single_cls == cls_id
        single[f"coverage_pairs_{name}"] = int(np.count_nonzero(m))
        single[f"coverage_covered_{name}"] = int(np.count_nonzero(m & cov_s))
        single[f"coverage_covered_unflagged_{name}"] = int(np.count_nonzero(m & cov_su))
    single["windows"] = windows
    return single, set_res, cov_set


def test_sl05_identity_sparse_span_parity_and_speed():
    rng = np.random.default_rng(21)
    n_win, n_f = 28, 4
    w_len = IDENTITY_WINDOW_MARKERS
    n_sites = n_win * w_len
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 10
    haps = rng.integers(0, 2, size=(n_f, n_sites), dtype=np.int8)
    # Create tied windows where founders 0 and 1 are identical to exercise set-valued multi-founder sets.
    for w in (3, 4, 10, 11, 20):
        haps[1, w * w_len : (w + 1) * w_len] = haps[0, w * w_len : (w + 1) * w_len]
    counts = rng.integers(0, 4, size=(n_f, n_sites), dtype=np.int32)
    counts[:, ::2 * w_len] = 2
    prepared = prepare_identity_truth(dict(haplotypes=haps, positions=positions), counts)

    panels = []
    flags = {}
    # Mix sparse (n_occ < 16) and wide (n_occ >= 16) interleaved components across the full span.
    for comp, chosen_wins in enumerate(([0, 1, 3, 27], list(range(0, 20)) + [22, 24, 27], [1, 2, 4, 5, 10, 11, 25])):
        p_idx = np.concatenate([np.arange(w * w_len, w * w_len + 25) for w in chosen_wins])
        calls = np.full((3, len(p_idx)), -1, dtype=np.int8)
        for row in range(3):
            for j, w in enumerate(chosen_wins):
                f = int(rng.integers(0, n_f + 1))
                if f < n_f:
                    calls[row, j * 25 : (j + 1) * 25] = haps[f, w * w_len : w * w_len + 25]
        panels.append((positions[p_idx], calls))
        flags[comp] = {0: np.sort(rng.choice(positions, size=5, replace=False))}

    got_s, got_set = evaluate_identity_stage(panels, prepared, flags=flags)
    ref_s, ref_set, ref_cov = _dense_identity_reference(panels, prepared, flags=flags)
    assert got_s == ref_s
    for k in ("direct_correct", "direct_wrong", "gap_correct", "gap_wrong"):
        assert got_set[k] == ref_set[k]
    assert got_set["coverage_covered"] == int(np.count_nonzero((prepared.pair_gap > 0) & ref_cov))

    # Huge-span interleaved components: 200 components each spanning 1,000 windows with only 2 occupied windows.
    big_w = 1_000
    big_pos = np.arange(1, big_w * w_len + 1, dtype=np.int64)
    big_haps = rng.integers(0, 2, size=(6, big_w * w_len), dtype=np.int8)
    big_cnt = np.full((6, big_w * w_len), 2, dtype=np.int32)
    big_prep = prepare_identity_truth(dict(haplotypes=big_haps, positions=big_pos), big_cnt)
    end_idx = np.r_[np.arange(0, 20), np.arange((big_w - 1) * w_len, (big_w - 1) * w_len + 20)]
    big_calls = big_haps[:, end_idx].copy()
    big_panels = [(big_pos[end_idx], big_calls) for _ in range(200)]
    t0 = time.perf_counter()
    evaluate_identity_stage(big_panels, big_prep)
    assert time.perf_counter() - t0 < 2.0


# ---------------------------------------------------------------------------
# SL-06 & SL-07 & SL-08 & SL-09 (structure.py)
# ---------------------------------------------------------------------------


def _ref_random_variants(model: StructureModel, rng, first_bp: int, last_bp: int):
    """Verbatim reference of the original O(V^2) list.insert/insort _random_variants."""
    length = last_bp - first_bp + 1
    mb = length / 1e6
    kinds, starts, ends, targets = [], [], [], []
    order_starts, order_ends, order_bps, moved_targets = [], [], [], []
    content_starts, content_ends, del_starts, del_ends, dup_targets = [], [], [], [], []

    def accept(kind, start, end, target):
        start, end, target = int(start), int(end), int(target)
        if not first_bp <= start < end <= last_bp + 1:
            return
        if kind in ORDER:
            idx = bisect_left(order_starts, start)
            if (idx > 0 and order_ends[idx - 1] > start) or (idx < len(order_starts) and order_starts[idx] < end):
                return
            m_idx = bisect_right(moved_targets, start)
            if m_idx < len(moved_targets) and moved_targets[m_idx] < end:
                return
            if kind == MOVED:
                if start <= target <= end:
                    return
                o_idx = bisect_left(order_starts, target) - 1
                if o_idx >= 0 and target < order_ends[o_idx]:
                    return
            order_starts.insert(idx, start)
            order_ends.insert(idx, end)
            insort(order_bps, start)
            insort(order_bps, end)
            if kind == MOVED:
                insort(moved_targets, target)
                insort(order_bps, target)
        else:
            idx = bisect_left(content_starts, start)
            if (idx > 0 and content_ends[idx - 1] > start) or (idx < len(content_starts) and content_starts[idx] < end):
                return
            if order_bps:
                bp_idx = bisect_right(order_bps, start)
                if bp_idx < len(order_bps) and order_bps[bp_idx] < end:
                    return
            if kind == DELETION:
                d_idx = bisect_left(dup_targets, start)
                if d_idx < len(dup_targets) and dup_targets[d_idx] < end:
                    return
                content_starts.insert(idx, start)
                content_ends.insert(idx, end)
                d_pos = bisect_left(del_starts, start)
                del_starts.insert(d_pos, start)
                del_ends.insert(d_pos, end)
            elif kind == DUPLICATION:
                if start < target < end:
                    return
                anchor = end - 1 if target == end else target
                d_idx = bisect_right(del_starts, anchor) - 1
                if d_idx >= 0 and anchor < del_ends[d_idx]:
                    return
                content_starts.insert(idx, start)
                content_ends.insert(idx, end)
                insort(dup_targets, anchor)
        kinds.append(kind)
        starts.append(start)
        ends.append(end)
        targets.append(target)

    for _ in range(int(rng.poisson(model.inversion_rate))):
        span = int(round(length * rng.uniform(model.inversion_span_lo, model.inversion_span_hi)))
        start = first_bp + int(rng.integers(0, max(1, length - span + 1)))
        accept(INVERSION, start, start + span, 0)
    for _ in range(int(rng.poisson(model.misorder_rate_per_mb * mb))):
        size = max(1, int(math.ceil(rng.exponential(model.misorder_mean_bp))))
        start = first_bp + int(rng.integers(0, max(1, length - size + 1)))
        kind = (REVERSED, MOVED, UNLINKED)[int(rng.integers(0, 3))]
        target = first_bp + int(rng.integers(0, length))
        accept(kind, start, start + size, target if kind == MOVED else 0)
    for _ in range(int(rng.poisson(model.small_inversion_rate_per_mb * mb))):
        size = max(1, int(math.ceil(rng.exponential(model.small_inversion_mean_bp))))
        start = first_bp + int(rng.integers(0, max(1, length - size + 1)))
        accept(INVERSION, start, start + size, 0)
    for _ in range(int(rng.poisson(model.deletion_rate_per_mb * mb))):
        size = max(1, int(math.ceil(rng.exponential(model.deletion_mean_bp))))
        start = first_bp + int(rng.integers(0, max(1, length - size + 1)))
        accept(DELETION, start, start + size, 0)
    for _ in range(int(rng.poisson(model.duplication_rate_per_mb * mb))):
        size = max(1, int(math.ceil(rng.exponential(model.duplication_mean_bp))))
        start = first_bp + int(rng.integers(0, max(1, length - size + 1)))
        dispersed = rng.random() < model.dispersed_fraction
        target = first_bp + int(rng.integers(0, length)) if dispersed else start + size
        accept(DUPLICATION, start, start + size, target)
    return kinds, starts, ends, targets


def test_sl06_random_variants_exact_parity_and_scaling():
    model = StructureModel(
        enabled=True,
        inversion_rate=3.0,
        inversion_span_lo=0.01,
        inversion_span_hi=0.1,
        misorder_rate_per_mb=1500.0,
        misorder_mean_bp=20.0,
        small_inversion_rate_per_mb=1500.0,
        small_inversion_mean_bp=20.0,
        deletion_rate_per_mb=2000.0,
        deletion_mean_bp=15.0,
        duplication_rate_per_mb=2000.0,
        duplication_mean_bp=15.0,
        dispersed_fraction=0.6,
    )
    for seed in range(10):
        r1 = np.random.default_rng(100 + seed)
        r2 = np.random.default_rng(100 + seed)
        got = _random_variants(model, r1, 1, 50_000)
        ref = _ref_random_variants(model, r2, 1, 50_000)
        assert got == ref
        assert r1.bit_generator.state == r2.bit_generator.state

    # High-volume scaling (~20k candidates).
    big_model = StructureModel(
        enabled=True,
        misorder_rate_per_mb=200.0,
        misorder_mean_bp=10.0,
        small_inversion_rate_per_mb=200.0,
        small_inversion_mean_bp=10.0,
        deletion_rate_per_mb=800.0,
        deletion_mean_bp=10.0,
        duplication_rate_per_mb=800.0,
        duplication_mean_bp=10.0,
    )
    t0 = time.perf_counter()
    ks, ss, es, ts = _random_variants(big_model, np.random.default_rng(999), 1, 10_000_000)
    assert len(ks) > 1_000
    assert time.perf_counter() - t0 < 2.0
    _check_layout(ks, ss, es, ts, "c1")


def test_sl07_structure_filter_blocks_owners_parity_and_scaling():
    rng = np.random.default_rng(33)
    # Disjoint order variants of all 4 kinds + a deletion.
    kinds = np.array([INVERSION, DELETION, REVERSED, MOVED, UNLINKED, INVERSION, UNLINKED], dtype=np.int8)
    starts = np.array([10, 100, 200, 300, 400, 500, 600], dtype=np.int64)
    ends = np.array([80, 150, 260, 350, 460, 580, 660], dtype=np.int64)
    targets = np.array([0, 0, 0, 175, 0, 0, 0], dtype=np.int64)
    carriers = np.zeros((2, len(kinds)), dtype=bool)
    carriers[0, [0, 5]] = True
    carriers[1, [5, 1]] = True  # v=0 het inv, v=5 hom inv, v=1 het del
    cs = ContigStructure("c1", kinds, starts, ends, targets, carriers, seed=1, paralog_divergence=0.0)
    states = carriers.copy()

    # Include exact boundaries, odd/even inversions, deletion interior, duplicates, and unsorted order.
    events = np.array([5.0, 10.0, 20.0, 30.0, 40.0, 80.0, 100.0, 120.0, 510.0, 520.0, 580.0])
    got_ev = filter_crossovers(events, cs, states)
    expected_ev = np.array([5.0, 10.0, 80.0, 100.0, 510.0, 520.0, 580.0])
    np.testing.assert_array_equal(got_ev, expected_ev)

    # Even number inside het inversion is kept.
    ev_even = np.array([10.0, 20.0, 40.0, 80.0])
    np.testing.assert_array_equal(filter_crossovers(ev_even, cs, states), ev_even)

    # _blocks and _owners vs brute-force 2D broadcast reference.
    layout = _blocks(cs, states)
    lo, comp, rank, rev = layout
    assert lo[0] == -np.inf and np.all(np.diff(lo) > 0)
    pts = np.r_[-np.inf, rng.uniform(0, 700, size=200), starts.astype(float), ends.astype(float)]
    cuts = np.r_[rng.uniform(0, 700, size=100), starts[:3].astype(float), starts[:1].astype(float)]
    coins = np.array([1, 0], dtype=np.int64)
    for first in (0, 1):
        got_own = _owners(pts, cuts, layout, first, coins)
        bp = np.searchsorted(lo, pts, side="right") - 1
        bc = np.searchsorted(lo, cuts, side="right") - 1
        st = np.where(comp[bp] == 0, first, coins[np.maximum(comp[bp] - 1, 0)])
        op = np.where(rev[bp], -pts, pts)[:, None]
        oc = np.where(rev[bc], -cuts, cuts)[None, :]
        tc = np.where(rev[bc], 2, 0)[None, :]
        before = (comp[bp][:, None] == comp[bc][None, :]) & (
            (rank[bc][None, :] < rank[bp][:, None])
            | ((rank[bc][None, :] == rank[bp][:, None]) & ((oc < op) | ((oc == op) & (tc < 1))))
        )
        ref_own = (st + before.sum(axis=1)) % 2
        np.testing.assert_array_equal(got_own, ref_own)
    assert len(_owners(np.empty(0), cuts, layout, 0, coins)) == 0
    assert len(_owners(pts, np.empty(0), layout, 0, coins)) == len(pts)

    # Scaling: 2,000 inversions + 500 each of reversed/moved/unlinked; 5,000 points & 5,000 cuts.
    n_ord = 3_500
    b_starts = np.arange(n_ord, dtype=np.int64) * 10 + 10
    b_ends = b_starts + 4
    b_kinds = np.array(([INVERSION] * 4 + [REVERSED, MOVED, UNLINKED]) * 500, dtype=np.int8)
    b_targets = np.where(b_kinds == MOVED, 5, 0).astype(np.int64)
    b_car = np.zeros((2, n_ord), dtype=bool)
    b_car[0, ::2] = True
    b_cs = ContigStructure("c1", b_kinds, b_starts, b_ends, b_targets, b_car, seed=2, paralog_divergence=0.0)
    t0 = time.perf_counter()
    b_lay = _blocks(b_cs, b_car)
    _owners(np.linspace(0, 40_000, 5_000), np.linspace(1, 39_999, 5_000), b_lay, 0, np.zeros(500, dtype=np.int64))
    filter_crossovers(np.linspace(0, 40_000, 5_000), b_cs, b_car)
    assert time.perf_counter() - t0 < 2.0


def test_sl08_structure_index_before_cast_and_source_flips(monkeypatch):
    # Ensure structured_transmit never casts the full int64 positions array to float64.
    class _NoFullFloatCast:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def __len__(self) -> int:
            return len(self._arr)

        def __getitem__(self, key):
            return self._arr[key]

        def __array__(self, dtype=None, copy=None):
            if dtype is not None and np.dtype(dtype) == np.float64:
                raise AssertionError("full positions array cast to float64 before indexing flips")
            return self._arr

    raw_pos = np.arange(1, 1_001, dtype=np.int64) * 10
    cs = ContigStructure(
        "c1",
        np.array([INVERSION], dtype=np.int8),
        np.array([100], dtype=np.int64),
        np.array([500], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([[True], [True]], dtype=bool),
        seed=1,
        paralog_divergence=0.0,
    )
    parent = (
        Mosaic(np.array([10.0]), np.array([0], np.int32), np.array([0], np.int32), np.array([5, 25, 800], np.int64)),
        Mosaic(np.array([10.0]), np.array([1], np.int32), np.array([1], np.int32), np.empty(0, np.int64)),
    )
    m_wrapped = structured_transmit(parent, 0, np.array([250.0]), np.empty(0, np.int64), _NoFullFloatCast(raw_pos), cs)
    m_plain = structured_transmit(parent, 0, np.array([250.0]), np.empty(0, np.int64), raw_pos, cs)
    np.testing.assert_array_equal(m_wrapped[0].flips, m_plain[0].flips)

    # Coalescent prepare_contig skips np.isin when translating flips and still drops sentinel + spurious flips.
    cfg = SimulationConfig(
        contigs=("c1",),
        seed=5,
        cohorts=(4,),
        source=SourceSpec(kind="coalescent", populations=(PopulationSpec("P", 100.0),)),
        stocks=(StockSpec("S", "P", founders=4, size=4, generations=1),),
        founders=(("S", 2),),
        length_bp=20_000,
        sites=SiteSpec(count=50, spurious_fraction=0.2),
        mutation_rate_per_bp=0.0,
    )
    records, order = prepare_stocks(cfg, 5, None)
    maps = [ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0)]
    ref_task = prepare_contig(cfg, 5, 0, maps, None, records, order)

    real_isin = np.isin

    def forbid_isin(*args, **kwargs):
        raise AssertionError("np.isin should not be called on coalescent flip translation")

    monkeypatch.setattr(source.np, "isin", forbid_isin)
    got_task = prepare_contig(cfg, 5, 0, maps, None, records, order)
    monkeypatch.setattr(source.np, "isin", real_isin)
    for p_got, p_ref in zip(got_task.offspring, ref_task.offspring, strict=True):
        for h_got, h_ref in zip(p_got, p_ref, strict=True):
            np.testing.assert_array_equal(h_got.flips, h_ref.flips)

    # Also test non-empty coalescent flips (including spurious and terminal sentinel) without np.isin.
    cfg_mut = replace(cfg, mutation_rate_per_bp=0.4)
    monkeypatch.setattr(source.np, "isin", forbid_isin)
    mut_task = prepare_contig(cfg_mut, 5, 0, maps, None, records, order)
    monkeypatch.setattr(source.np, "isin", real_isin)
    n_panel = len(mut_task.positions)
    for pair in mut_task.offspring:
        for hap in pair:
            assert np.all((hap.flips >= 0) & (hap.flips < n_panel))
            assert not np.any(mut_task.panel.spurious[hap.flips])
    assert any(len(h.flips) > 0 for pair in mut_task.offspring for h in pair)


def test_sl09_artefacts_structure_grouping_and_fragment_bisect():
    # draw_site_artefacts: sorted and unsorted parity + large R_art speed.
    regions = tuple(ArtefactRegion("c1", 10 + i * 20, 18 + i * 20, 1.5 + (i % 3)) for i in range(40)) + (
        ArtefactRegion("c2", 0, 10_000, 9.0),
    )
    model = ArtefactModel(enabled=True, regions=regions)
    pos_sorted = np.arange(1, 1_000, dtype=np.int64)
    got = draw_site_artefacts(pos_sorted, 7, "c1", model)
    expected = np.ones(len(pos_sorted), dtype=np.float64)
    for r in regions:
        if r.contig == "c1":
            expected[(pos_sorted >= r.start) & (pos_sorted < r.end)] = r.factor
    # Exact region factor assignment (stored and copied, no arithmetic).
    np.testing.assert_array_equal(got.region_factor, expected)

    perm = np.random.default_rng(8).permutation(len(pos_sorted))
    got_u = draw_site_artefacts(pos_sorted[perm], 7, "c1", model)
    np.testing.assert_array_equal(got_u.region_factor, expected[perm])

    big_regions = tuple(ArtefactRegion("c1", i * 20, i * 20 + 10, 2.0) for i in range(5_000))
    big_model = ArtefactModel(enabled=True, regions=big_regions)
    big_pos = np.arange(0, 100_000, dtype=np.int64)
    t0 = time.perf_counter()
    draw_site_artefacts(big_pos, 7, "c1", big_model)
    assert time.perf_counter() - t0 < 1.0

    # StructureModel grouping across many contigs.
    svs = tuple(StructuralVariant("deletion", f"c{i // 2}", 100 * (i % 2), 100 * (i % 2) + 50) for i in range(1_000))
    t0 = time.perf_counter()
    StructureModel(enabled=True, variants=svs)
    assert time.perf_counter() - t0 < 1.0
    with pytest.raises(SettingsError):
        StructureModel(enabled=True, variants=(StructuralVariant("deletion", "c0", 10, 50), StructuralVariant("deletion", "c0", 40, 80)))

    # _fragment_intervals_kernel & _fragment_own_batch_kernel bisect parity on wide dense insert gaps (> 16 sites).
    positions = np.arange(0, 20_000, 10, dtype=np.int64)  # 2,000 sites
    win_first = np.array([0, 1_000], dtype=np.int64)
    win_stop = np.array([1_000, 2_000], dtype=np.int64)
    starts_f = np.array([0, 55, 1_000, 5_000, 9_990, 19_500], dtype=np.int64)
    lengths_f = np.array([10_000, 120, 40, 8_000, 500, 400], dtype=np.int64)
    w_arr = np.array([0, 0, 0, 0, 0, 1], dtype=np.int64)
    r = 60
    got_f, got_a1, got_b1, got_a2, got_b2, got_s2f = _fragment_intervals_kernel(
        positions, win_first, win_stop, w_arr, starts_f, lengths_f, r
    )
    for idx in range(len(got_f)):
        i = int(got_f[idx])
        st, ln = int(starts_f[i]), int(lengths_f[i])
        s_hi = int(win_stop[w_arr[i] + 1] if w_arr[i] + 1 < 2 else win_stop[w_arr[i]])
        f_end = st + min(ln, r)
        s2_full_bp = max(st, st + ln - r)
        s2_st_bp = max(s2_full_bp, f_end)
        s2_end = st + ln
        assert got_a1[idx] == min(s_hi, int(np.searchsorted(positions, st, side="left")))
        assert got_b1[idx] == min(s_hi, int(np.searchsorted(positions, f_end, side="left")))
        assert got_a2[idx] == min(s_hi, int(np.searchsorted(positions, s2_st_bp, side="left")))
        assert got_b2[idx] == min(s_hi, int(np.searchsorted(positions, s2_end, side="left")))
        assert got_s2f[idx] == min(s_hi, int(np.searchsorted(positions, s2_full_bp, side="left")))

    # _fragment_own_batch_kernel runs cleanly with huge mate gap and ref_bias > 0 (matching compiled vs py_func).
    h0 = np.ones(len(positions), dtype=np.int8)
    h1 = np.zeros(len(positions), dtype=np.int8)
    empty_f64 = np.empty(0, dtype=np.float64)
    empty_i64 = np.empty(0, dtype=np.int64)
    empty_b2 = np.empty((0, 0), dtype=np.bool_)
    c_a, a_a = np.zeros(len(positions), dtype=np.int64), np.zeros(len(positions), dtype=np.int64)
    c_b, a_b = np.zeros(len(positions), dtype=np.int64), np.zeros(len(positions), dtype=np.int64)
    f_max = 10_000
    lo_span = -f_max
    span = int(positions[-1]) + 1 - lo_span
    edges_w = np.arange(lo_span, lo_span + span + f_max, f_max, dtype=np.int64)
    wf = np.searchsorted(positions, edges_w[:-1])
    ws = np.searchsorted(positions, edges_w[1:])
    _fragment_own_batch_kernel(
        np.random.default_rng(11), c_a, a_a, positions, wf, ws, h0, h1, h0, h1, empty_f64, empty_b2,
        empty_i64, empty_i64, empty_f64, empty_i64, 0, 200, lo_span, span, 60, 50, f_max, 5_000.0, 500.0, 0.05, 1.0, 0.01, 0.0,
    )
    _fragment_own_batch_kernel.py_func(
        np.random.default_rng(11), c_b, a_b, positions, wf, ws, h0, h1, h0, h1, empty_f64, empty_b2,
        empty_i64, empty_i64, empty_f64, empty_i64, 0, 200, lo_span, span, 60, 50, f_max, 5_000.0, 500.0, 0.05, 1.0, 0.01, 0.0,
    )
    np.testing.assert_array_equal(c_a, c_b)
    np.testing.assert_array_equal(a_a, a_b)


# ---------------------------------------------------------------------------
# SL-10 & SN-04 & SN-05: streamed_cross, design, evaluate, pedigree, source
# ---------------------------------------------------------------------------


def test_sl10_streamed_cross_design_and_evaluate(tmp_path):
    contigs = ("c0", "c1", "c2", "c3")
    maps = [ChromosomeGeneticMap(c, default_rate_cm_per_mb=1.0) for c in contigs]
    pos_list = [np.arange(1, 51, dtype=np.int64) * 100 for _ in contigs]
    founders_all = [
        [(founder_mosaic(100.0, 0, 2 * i), founder_mosaic(100.0, 0, 2 * i + 1)) for i in range(3)]
        for _ in contigs
    ]
    design = SimulationDesign(backcross_fraction=0.5, backcross_start_cohort=2, observed_fraction=0.8)
    cfg = SimulationConfig(contigs=contigs, seed=13, cohorts=(4, 6), source=SourceSpec(file=tmp_path), design=design)
    ref_gen, ref_contigs = simulate_pedigree(
        founders_all, pos_list, cfg.cohorts, seed=13,
        recombination_rate=[m.fallback_rate_per_bp for m in maps],
        mutation_rate=cfg.mutation_rate_per_bp, chromosome_maps=[None] * 4, design=design,
    )
    _cached_cross_plan.cache_clear()
    g0, o0, s0, sim0 = streamed_cross(cfg, 13, maps, None, 3)
    assert g0 == ref_gen and sim0 is None
    for idx in range(4):
        g, o, s, sim = streamed_cross(cfg, 13, maps, None, 3, active=idx, founders=founders_all[idx], positions=pos_list[idx])
        assert g == ref_gen and o == o0
        np.testing.assert_array_equal(s, s0)
        assert len(sim.haplotypes) == len(ref_contigs[idx].haplotypes)
        for hg, hr in zip(sim.haplotypes, ref_contigs[idx].haplotypes, strict=True):
            for mg, mr in zip(hg, hr, strict=True):
                np.testing.assert_array_equal(mg.starts, mr.starts)
                np.testing.assert_array_equal(mg.source, mr.source)
                np.testing.assert_array_equal(mg.flips, mr.flips)
        assert len(sim.gametes) == len(ref_contigs[idx].gametes)
    info = _cached_cross_plan.cache_info()
    assert info.misses == 1 and info.hits == 4

    # Explicit pedigree parity.
    rows = (
        PedigreeRow("F0", "", "", "", "G0", True),
        PedigreeRow("F1", "", "", "", "G0", False),
        PedigreeRow("C0", "F0", "F1", "", "F1", True),
        PedigreeRow("C1", "F0", "C0", "", "F2", True),
    )
    f_exp = [[(founder_mosaic(100.0, 0, 2 * i), founder_mosaic(100.0, 0, 2 * i + 1)) for i in range(2)] for _ in contigs]
    ref_eg, ref_ec = simulate_explicit_pedigree(
        f_exp, pos_list, rows, seed=19, recombination_rate=[1e-8] * 4,
        mutation_rate=cfg.mutation_rate_per_bp, chromosome_maps=[None] * 4,
    )
    eg, _, es, esim = streamed_cross(cfg, 19, maps, rows, 2, active=2, founders=f_exp[2], positions=pos_list[2])
    assert eg == ref_eg
    np.testing.assert_array_equal(es, np.array([0, 2, 3], dtype=np.int64))
    assert len(esim.gametes) == len(ref_ec[2].gametes)

    # _cached_read_seeds caches repeated calls for the same (seed, contigs).
    _cached_read_seeds.cache_clear()
    rs1 = _cached_read_seeds(99, 500)
    rs2 = _cached_read_seeds(99, 500)
    assert rs1 == rs2 and _cached_read_seeds.cache_info().misses == 1 and _cached_read_seeds.cache_info().hits == 1

    # SimulationConfig with 1,000 contigs & per-contig length_bp map is O(1)/lookup, hashable, and replaceable.
    big_c = tuple(f"c{i}" for i in range(1_000))
    big_len = tuple((c, 1_000 + i) for i, c in enumerate(big_c))
    t0 = time.perf_counter()
    big_cfg = SimulationConfig(
        contigs=big_c,
        seed=1,
        cohorts=(4,),
        source=SourceSpec(kind="coalescent", populations=(PopulationSpec("P", 10.0),)),
        stocks=(StockSpec("S", "P", founders=4, size=4, generations=0),),
        founders=(("S", 2),),
        length_bp=big_len,
        sites=SiteSpec(count=10),
    )
    assert all(big_cfg.contig_length(c) == 1_000 + i for i, c in enumerate(big_c))
    assert isinstance(hash(big_cfg), int)
    assert replace(big_cfg, seed=2).contig_length("c999") == 1_999
    assert time.perf_counter() - t0 < 1.0

    with pytest.raises(SettingsError):
        SimulationConfig(
            contigs=("c0", "c1"),
            seed=1,
            cohorts=(4,),
            source=SourceSpec(kind="coalescent", populations=(PopulationSpec("P", 10.0),)),
            stocks=(StockSpec("S", "P", founders=4, size=4, generations=0),),
            founders=(("S", 2),),
            length_bp=(("c0", 100),),
            sites=SiteSpec(count=10),
        )

    # evaluate.collect and evaluate.plan_evaluation on 1,000 contigs.
    report = eval_mod.new_report(1, ("s0",), ("available",), tmp_path)
    results = []
    for i, c in enumerate(big_c):
        crow = {"contig": c, "total_alleles": 2, "called_alleles": 2, **{k: 0 for k in eval_mod.PHASE_COLUMNS}}
        pg = {
            "contig": c,
            "parent_group": "all",
            "samples": 1,
            **{k: 0 for k in eval_mod.PHASE_COLUMNS},
            "phase_set_spans_bp": [10 + i],
            "released_phase_set_spans_bp": [20 + i],
        }
        results.append((crow, [], [], [], [pg], []))
    t0 = time.perf_counter()
    eval_mod.collect(report, results)
    assert report["chromosomes"][999]["phase_set_n50_bp"] == 1_009
    assert report["chromosomes"][999]["released_phase_set_n50_bp"] == 1_019
    assert time.perf_counter() - t0 < 1.0

    fake_reader = SimpleNamespace(
        root=tmp_path,
        checkpoints=tmp_path,
        contigs=big_c,
        simulation_manifest=lambda: SimpleNamespace(state=COMPLETE, seed=1, sample_ids=("s0",), observed=object()),
        pedigree=lambda: None,
        stage_present=lambda contig, stage: False,
    )
    want = tuple(reversed(big_c[::2]))
    t0 = time.perf_counter()
    _, tasks = eval_mod.plan_evaluation(fake_reader, contigs=want)
    assert tuple(t.contig for t in tasks) == big_c[::2]
    assert time.perf_counter() - t0 < 1.0


def test_sn04_and_sn05_pedigree_and_donor_lookup(tmp_path):
    # SN-04: deep explicit pedigree chain (depth 300) and backcrossing random cohorts.
    rows = [
        PedigreeRow("F0", "", "", "", "G0", True),
        PedigreeRow("F1", "", "", "", "G0", True),
    ]
    prev_a, prev_b = "F0", "F1"
    for d in range(1, 301):
        name = f"D{d}"
        rows.append(PedigreeRow(name, prev_a, prev_b, "", f"G{d}", False))
        prev_a, prev_b = prev_b, name
    founders = [[(founder_mosaic(1.0, 0, 2 * i), founder_mosaic(1.0, 0, 2 * i + 1)) for i in range(2)]]
    pos = [np.array([1, 100], dtype=np.int64)]
    t0 = time.perf_counter()
    tbl, _ = simulate_explicit_pedigree(founders, pos, tuple(rows), seed=3, recombination_rate=0.0, mutation_rate=0.0, chromosome_maps=[None])
    assert tbl.cohorts[-1] == 300
    assert time.perf_counter() - t0 < 1.0

    bc_design = SimulationDesign(backcross_fraction=0.5, backcross_start_cohort=2)
    bc_tbl, _ = simulate_pedigree(founders, pos, (80, 80, 80), seed=4, recombination_rate=0.0, mutation_rate=0.0, chromosome_maps=[None], design=bc_design)
    assert len(bc_tbl.samples) == 240

    # SN-05: prepare_contig resolves many distinct unsequenced contamination donors in O(N + N_d).
    for i in range(200):
        rows.append(PedigreeRow(f"O{i}", "F0", "F1", "", "F1", True))
    unseq = [f"D{d}" for d in range(1, 201)]
    c_samples = tuple(f"O{i}" for i in range(200))
    c_shares = tuple(0.01 for _ in unseq)
    c_donors = tuple(unseq)
    rm = ReadModel(contamination_samples=c_samples, contamination_shares=c_shares, contamination_donors=c_donors)
    cfg = SimulationConfig(
        contigs=("c0",), seed=3, cohorts=(2,),
        design=SimulationDesign(pedigree=Path("unused.tsv")),
        source=SourceSpec(file=tmp_path), reads=rm,
    )
    tpl = FounderTemplate(positions=np.array([1, 100], dtype=np.int64), alleles=np.zeros((4, 2), dtype=np.int8))
    task = prepare_contig(cfg, 3, 0, [ChromosomeGeneticMap("c0", default_rate_cm_per_mb=0.0)], tuple(rows), (), (), tpl)
    assert task.donor_ids == tuple(unseq)
    assert len(task.donor_haplotypes) == 200
    cri = contig_read_inputs(task)
    assert cri.has_any_deletion is None and cri.foreign_copy_totals is None

    bad_rm = ReadModel(contamination_samples=("F0",), contamination_shares=(0.05,), contamination_donors=("MISSING",))
    bad_cfg = replace(cfg, reads=bad_rm)
    with pytest.raises(SettingsError):
        prepare_contig(bad_cfg, 3, 0, [ChromosomeGeneticMap("c0", default_rate_cm_per_mb=0.0)], tuple(rows), (), (), tpl)


# ---------------------------------------------------------------------------
# SN-01 & SN-02 & SN-03: reads.py
# ---------------------------------------------------------------------------


def _ref_donor_window_alt(donor, site, side, cohort, library_alt, bounds, cohort_present=None):
    out = np.empty(len(site), dtype=np.int64)
    for i in range(len(site)):
        d, s, h = int(donor[i]), int(site[i]), int(side[i])
        if d == LIBRARY_DONOR:
            out[i] = int(library_alt[h][s])
            continue
        lo, hi = int(bounds[0][s]), int(bounds[1][s])
        if hi <= lo:
            out[i] = 0
        else:
            vals = cohort[h][d, lo:hi]
            if cohort_present is not None:
                vals = np.where(cohort_present[d, h, lo:hi], vals, 0)
            out[i] = int(vals.sum())
    return out


def test_sn01_donor_window_alt_parity_and_speed():
    rng = np.random.default_rng(77)
    n, n_sites = 8, 2_000
    hap0 = rng.integers(0, 2, size=(n, n_sites), dtype=np.int8)
    hap1 = rng.integers(0, 2, size=(n, n_sites), dtype=np.int8)
    present = rng.random((n, 2, n_sites)) < 0.85
    cohort = (hap0, hap1, 0)
    # Construct wide bounds (> 64) with separated clusters (gap == 64, 65, 500) plus a zero-width site.
    lo = np.clip(np.arange(n_sites) - 80, 0, n_sites).astype(np.int64)
    hi = np.clip(np.arange(n_sites) + 80, 0, n_sites).astype(np.int64)
    lo[50], hi[50] = 50, 50  # zero-width
    lo[51], hi[51] = 60, 55  # inverted (clamped to 0)
    bounds = (lo, hi)
    lib_alt = (rng.integers(0, 50, size=n_sites, dtype=np.int64), rng.integers(0, 50, size=n_sites, dtype=np.int64))

    # Build > 1M total hit-sites with mean width > 64 to enter the wide-window fallback directly.
    base_sites = np.array([50, 51, 80, 200, 304, 305, 1_500, 1_900], dtype=np.int64)
    n_hits = 15_000
    donor = rng.integers(1, n, size=n_hits, dtype=np.int64)
    donor[::17] = LIBRARY_DONOR
    site = rng.choice(base_sites, size=n_hits)
    side = rng.integers(0, 2, size=n_hits, dtype=np.int64)
    f_mask = donor != LIBRARY_DONOR
    f_total = int(np.maximum(hi[site[f_mask]] - lo[site[f_mask]], 0).sum())
    assert f_total > 1_000_000 and f_total > 64 * int(f_mask.sum())

    ref = _ref_donor_window_alt(donor, site, side, cohort, lib_alt, bounds, cohort_present=present)
    got_gap = _donor_window_alt(donor, site, side, cohort, lib_alt, bounds, cohort_present=present)
    np.testing.assert_array_equal(got_gap, ref)

    # Ski-rental donor_alt_cache populates on repeated wide scans and stays exact.
    cache = ({}, {})
    for _ in range(3):
        got_c = _donor_window_alt(donor, site, side, cohort, lib_alt, bounds, cohort_present=present, donor_alt_cache=cache)
        np.testing.assert_array_equal(got_c, ref)
    assert len(cache[0]) > 0

    # Precomputed cohort_window_alt fast path.
    cwa = (np.zeros((n, n_sites), dtype=np.uint16), np.zeros((n, n_sites), dtype=np.uint16))
    for r_i in range(n):
        for h_i in (0, 1):
            src = np.where(present[r_i, h_i], cohort[h_i][r_i], 0)
            ps = np.r_[0, np.cumsum(src, dtype=np.int64)]
            cwa[h_i][r_i] = ps[np.maximum(hi, lo)] - ps[lo]
    got_pre = _donor_window_alt(donor, site, side, cohort, lib_alt, bounds, cohort_present=present, cohort_window_alt=cwa)
    np.testing.assert_array_equal(got_pre, ref)

    # Speed test: separated clusters across L = 100,000, N = 200 (gap-split skips the 99,600-site middle gap).
    sn_n, sn_l = 200, 100_000
    sh0 = rng.integers(0, 2, size=(sn_n, sn_l), dtype=np.int8)
    sh1 = rng.integers(0, 2, size=(sn_n, sn_l), dtype=np.int8)
    s_lo = np.zeros(sn_l, dtype=np.int64)
    s_hi = np.zeros(sn_l, dtype=np.int64)
    s_lo[0], s_hi[0] = 0, 200
    s_lo[1], s_hi[1] = sn_l - 200, sn_l
    d_grid = np.repeat(np.arange(sn_n, dtype=np.int64), 64)
    sd_grid = np.tile(np.repeat([0, 1], 32), sn_n).astype(np.int64)
    st_grid = np.tile([0, 1], sn_n * 32).astype(np.int64)
    t0 = time.perf_counter()
    out_s = _donor_window_alt(d_grid, st_grid, sd_grid, (sh0, sh1, 0), None, (s_lo, s_hi))
    assert out_s.shape == (sn_n * 64,)
    assert out_s[0] == int(sh0[0, :200].sum())
    assert out_s[1] == int(sh0[0, sn_l - 200 :].sum())
    assert time.perf_counter() - t0 < 1.0


def test_sn02_precompute_read_aggregates_and_wide_long_read_parity():
    rng = np.random.default_rng(55)
    n, n_sites = 6, 300
    hap0 = rng.integers(0, 2, size=(n, n_sites), dtype=np.int8)
    hap1 = rng.integers(0, 2, size=(n, n_sites), dtype=np.int8)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 5
    model = ReadModel(
        long_read_mean_bp=600,
        reference_bias=0.05,
        reference_bias_window_bp=500,  # ~200 markers per window (> 64)
        foreign_read_share=0.25,
    )
    raw_in = read_inputs(hap0, hap1, positions, 8.0, model, np.random.default_rng(56))
    present = rng.random((n, 2, n_sites)) < 0.9
    copies = np.full((n, 2, n_sites), -1, dtype=np.int8)
    copies[:, :, 20:30] = rng.integers(0, 2, size=(n, 2, 10), dtype=np.int8)
    sr = StructureReads(present, copies, np.array([0], np.int64), np.empty(0, np.int64))
    col_allele = np.full(n_sites, -1, dtype=np.int8)
    col_allele[100:120] = 1
    raw_in = replace(
        raw_in,
        structure=sr,
        collapsed_start=np.array([500], np.int64),
        collapsed_end=np.array([605], np.int64),
        collapsed_copies=np.ones((n, 1), dtype=np.int8),
        collapsed_allele=col_allele,
    )
    pre_in = precompute_read_aggregates(raw_in)
    assert pre_in.has_any_deletion is True
    assert pre_in.foreign_copy_totals is not None and len(pre_in.foreign_copy_totals) == 2
    assert pre_in.collapsed_totals is not None
    assert pre_in.bias_bounds is not None
    assert pre_in.cohort_window_alt is not None

    ref = read_rows(raw_in, 0, n)
    got_full = read_rows(pre_in, 0, n)
    got_blocks = np.concatenate([read_rows(pre_in, i, i + 1) for i in range(n)], axis=0)
    np.testing.assert_array_equal(got_full, ref)
    np.testing.assert_array_equal(got_blocks, ref)

    # Also verify empty copies/no-deletion branch and narrow window (cohort_window_alt stays None).
    narrow_model = ReadModel(long_read_mean_bp=600, reference_bias=0.05, reference_bias_window_bp=20, foreign_read_share=0.1)
    n_in = read_inputs(hap0, hap1, positions, 4.0, narrow_model, np.random.default_rng(57))
    n_sr = StructureReads(np.ones((n, 2, n_sites), dtype=bool), np.full((n, 2, n_sites), -1, dtype=np.int8), np.array([0], np.int64), np.empty(0, np.int64))
    n_pre = precompute_read_aggregates(replace(n_in, structure=n_sr))
    assert n_pre.has_any_deletion is False
    assert n_pre.foreign_copy_totals == ()
    assert n_pre.cohort_window_alt is None


def test_sn03_contamination_levels_parity():
    names = [f"S_{i:03d}" for i in np.random.default_rng(1).permutation(200)]
    ordered = sorted(names)
    row = {s: i for i, s in enumerate(names)}

    # Explicit contamination_samples without donors.
    m_exp = ReadModel(contamination_samples=tuple(names[:50]), contamination_shares=(0.1,) * 50)
    sh, dn = contamination_levels(names, m_exp, seed=71)
    for sample in names[:50]:
        g = stream("simulation.contamination_level", seed=71, key=sample)
        others = [s for s in ordered if s != sample]
        assert dn[row[sample]] == row[others[int(g.random() * len(others))]]
        assert sh[row[sample]] == 0.1

    # Random contamination_share law.
    m_rnd = ReadModel(contamination_share=0.05, contamination_sample_fraction=0.4)
    sh2, dn2 = contamination_levels(names, m_rnd, seed=73)
    for sample in names:
        g = stream("simulation.contamination_level", seed=73, key=sample)
        cont = g.random() < 0.4
        lvl = 0.05 * g.exponential(1.0)
        others = [s for s in ordered if s != sample]
        exp_d = row[others[int(g.random() * len(others))]]
        if cont and lvl > 0:
            assert dn2[row[sample]] == exp_d
            # Continuous share compared above last-bit rounding drift.
            assert sh2[row[sample]] == pytest.approx(min(lvl, reads.CONTAMINATION_SHARE_LIMIT), rel=1e-9, abs=1e-10)
        else:
            assert dn2[row[sample]] == -1 and sh2[row[sample]] == 0.0
