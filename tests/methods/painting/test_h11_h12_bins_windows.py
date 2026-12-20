"""H11 & H12: Morgan/physical painting bins, reference windows, Job B calibration folds, physical sandwich windows,
label continuity Morgan flanks, PAINTING_SCHEMA = 6 window_index contract, and 0/1 equivariance."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.painting import (
    PAINTING_SCHEMA,
    PaintingBins,
    painting_from_payload,
    painting_to_payload,
)
from haplotype_reconstruction.core.errors import InputError, InvariantError
from haplotype_reconstruction.science.painting import api as painting_api
from haplotype_reconstruction.science.painting import (
    calibration,
    diagnostics,
    emissions,
    label_continuity,
    observation_fit,
)
from haplotype_reconstruction.science.painting.parameters import PaintingParameters
from haplotype_reconstruction.science.painting.read_inputs import design_weights
from haplotype_reconstruction.science.painting.states import (
    build_bins,
    build_calibration_fold_blocks,
    build_reference_windows,
    build_states,
    local_allele_keys,
)
from haplotype_reconstruction.science.refit import weights as refit_weights
from haplotype_reconstruction.stages.painting import records as painting_records
from haplotype_reconstruction.stages.painting.compute import paint_chromosome
from haplotype_reconstruction.stages.painting.tasks import windowed_emissions
from haplotype_reconstruction.store.container import CheckpointFile
from tests.methods.painting import _builders as B

pytestmark = pytest.mark.method_unit("pr02")

# Continuous float tolerances (AGENTS 2.6): well above reduction-order rounding, well below meaningful scale.
RTOL, ATOL = 1e-9, 1e-10


def _mirror_map(gmap: ChromosomeGeneticMap, p_max: int) -> ChromosomeGeneticMap:
    """Exact mirror of a ChromosomeGeneticMap over [0, p_max]: M'(p) = M(p_max) - M(p_max - p)."""
    if not gmap.has_map:
        return ChromosomeGeneticMap(gmap.contig, default_rate_cm_per_mb=gmap.default_rate_cm_per_mb)
    p = np.asarray(gmap.positions_bp, dtype=np.int64)
    cm = np.asarray(gmap.map_cm, dtype=np.float64)
    p_rev = p_max - p[::-1]
    cm_rev = cm[-1] - cm[::-1]
    return ChromosomeGeneticMap(
        gmap.contig,
        positions_bp=p_rev,
        map_cm=cm_rev,
        default_rate_cm_per_mb=gmap.default_rate_cm_per_mb,
    )


def _mirror_spans(spans: list[tuple[int, int]], n_sites: int) -> list[tuple[int, int]]:
    return [(n_sites - stop, n_sites - start) for start, stop in reversed(spans)]


def _mirror_regimes():
    """Diverse map regimes covering flat, fallback, hotspot/coldspot, sparse, dense, palindrome and 500-1000 cM."""
    rng = np.random.default_rng(44001)
    cases = []

    # 1. Flat 5 cM/Mb fallback map
    pos = np.cumsum(rng.integers(50, 2500, size=600)).astype(np.int64) + 10_000
    cases.append(("flat_5cM", pos, ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)))

    # 2. High 25 cM/Mb (5x fallback)
    pos = np.cumsum(rng.integers(50, 1800, size=700)).astype(np.int64) + 5_000
    cases.append(("high_25cM", pos, ChromosomeGeneticMap("c1", default_rate_cm_per_mb=25.0)))

    # 3. Low 0.5 cM/Mb (10x low fallback)
    pos = np.cumsum(rng.integers(200, 4000, size=700)).astype(np.int64) + 1_000
    cases.append(("low_0.5cM", pos, ChromosomeGeneticMap("c1", default_rate_cm_per_mb=0.5)))

    # 4. Variable hotspot + coldspot reaching ~600 cM (tests coordinate-scaled 1e-11 ULP snap)
    map_bp = np.array([0, 2_000_000, 4_000_000, 6_000_000, 8_000_000, 10_000_000], dtype=np.int64)
    map_cm = np.array([0.0, 250.0, 250.0, 480.0, 480.0, 600.0], dtype=np.float64)
    gmap_var = ChromosomeGeneticMap("c1", positions_bp=map_bp, map_cm=map_cm)
    pos = np.sort(rng.choice(np.arange(10_000, 9_990_000, 200, dtype=np.int64), size=1200, replace=False))
    cases.append(("var_600cM_coldspot", pos, gmap_var))

    # 5. Extreme 1000 cM map with exact grid-boundary sites (worst-case float rounding at 10 M)
    map_bp_1k = np.array([0, 20_000_000], dtype=np.int64)
    map_cm_1k = np.array([0.0, 1000.0], dtype=np.float64)
    gmap_1k = ChromosomeGeneticMap("c1", positions_bp=map_bp_1k, map_cm=map_cm_1k)
    pos = np.arange(0, 20_000_001, 40_000, dtype=np.int64)  # exact multiples of 2 cM / 0.2 cM
    cases.append(("exact_grid_1000cM", pos, gmap_1k))

    # 6. Sparse map (~10 sites per cM)
    pos = np.cumsum(rng.integers(5_000, 35_000, size=250)).astype(np.int64) + 1_000
    cases.append(("sparse_10_per_cM", pos, ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)))

    # 7. Dense coldspot (500 sites in 20 kb at Delta M = 0)
    pos = np.cumsum(rng.integers(5, 80, size=500)).astype(np.int64) + 100_000
    cases.append(("dense_coldspot", pos, ChromosomeGeneticMap("c1", default_rate_cm_per_mb=0.0)))

    # 8. Exact palindromic positions at 800 cM with odd site count
    half = np.cumsum(rng.integers(100, 5000, size=300)).astype(np.int64)
    mid = int(half[-1] + 2000)
    pos_pal = np.concatenate((half, np.array([mid], dtype=np.int64), 2 * mid - half[::-1]))
    gmap_pal = ChromosomeGeneticMap(
        "c1", positions_bp=np.array([0, 2 * mid], dtype=np.int64), map_cm=np.array([0.0, 800.0])
    )
    cases.append(("palindrome_800cM", pos_pal, gmap_pal))

    return cases


@pytest.mark.parametrize("name, positions, gmap", _mirror_regimes(), ids=[c[0] for c in _mirror_regimes()])
def test_chromosome_mirror_symmetry_windows_bins_and_job_b_folds(name, positions, gmap):
    """Reversing a chromosome yields the exact mirror of reference windows, fine bins and Job B folds (0 mismatches)."""
    params = PaintingParameters()
    n = len(positions)
    p_max = max(int(positions[-1] + positions[0]), int(gmap.positions_bp[-1]) if gmap.has_map else 0)
    rev_positions = p_max - positions[::-1]
    rev_gmap = _mirror_map(gmap, p_max)

    # 1. Reference windows
    w_fwd = build_reference_windows(positions, gmap, params)
    w_rev = build_reference_windows(rev_positions, rev_gmap, params)
    assert w_rev == _mirror_spans(w_fwd, n), f"{name}: reference windows broke mirror symmetry"

    # 2. Fine bins + window_index + centres
    b_fwd = build_bins(positions, gmap, params)
    b_rev = build_bins(rev_positions, rev_gmap, params)
    spans_fwd = list(zip(b_fwd.starts.tolist(), b_fwd.stops.tolist(), strict=True))
    spans_rev = list(zip(b_rev.starts.tolist(), b_rev.stops.tolist(), strict=True))
    assert spans_rev == _mirror_spans(spans_fwd, n), f"{name}: fine bins broke mirror symmetry"
    n_win = b_fwd.n_windows
    np.testing.assert_array_equal(b_rev.window_index, (n_win - 1) - b_fwd.window_index[::-1])
    np.testing.assert_allclose(b_rev.centers, p_max - b_fwd.centers[::-1], rtol=0, atol=1e-6)

    # 3. Job B calibration folds across short and long read sharing reaches
    for reach_bp in (0, 15_000, 30_000, 100_000):
        f_fwd = build_calibration_fold_blocks(positions, gmap, params, read_sharing_reach_bp=reach_bp)
        f_rev = build_calibration_fold_blocks(rev_positions, rev_gmap, params, read_sharing_reach_bp=reach_bp)
        assert f_rev == _mirror_spans(f_fwd, n), f"{name} reach={reach_bp}: Job B folds broke mirror symmetry"


def test_ref_alt_swap_equivariance_across_painting_calibration_and_refit():
    """Swapping 0 <-> 1 (panel alleles, GL[0]<->GL[2], cohort q0<->q2) leaves all painting, calibration and refit
    quantities invariant."""
    rng = np.random.default_rng(44002)
    n_founders, n_samples, n_sites = 4, 8, 180
    inference = rng.integers(0, 2, size=(n_founders, n_sites)).astype(np.int8)
    inference[rng.random(inference.shape) < 0.08] = -1
    inference[0, np.all(inference < 0, axis=0)] = 0
    positions = np.cumsum(rng.integers(500, 3500, size=n_sites)).astype(np.int64) + 10_000
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    params = PaintingParameters(max_bin_sites=16, reference_window_max_sites=48, reference_window_min_sites=8)

    dosage = rng.integers(0, 3, size=(n_samples, n_sites))
    gl, observed = B.likelihoods_from_dosage(rng, dosage, depth=3.0)
    cohort = rng.uniform(0.05, 0.45, size=(n_samples, n_sites, 2))

    # Swapped 0 <-> 1 inputs
    inf_swap = np.where(inference >= 0, 1 - inference, -1).astype(np.int8)
    gl_swap = np.ascontiguousarray(gl[..., ::-1])
    cohort_swap = np.ascontiguousarray(cohort[..., ::-1])

    states = build_states(positions, inference, np.ones(n_sites, dtype=bool))
    states_swap = build_states(positions, inf_swap, np.ones(n_sites, dtype=bool))
    bins = build_bins(states.positions, gmap, params)
    bins_swap = build_bins(states_swap.positions, gmap, params)
    np.testing.assert_array_equal(bins.starts, bins_swap.starts)
    np.testing.assert_array_equal(bins.window_index, bins_swap.window_index)

    # 1. design_effect, confidence_scale, design_weights
    de_a = painting_api.design_effect(gl, observed, bins.starts, 0.25, bins.window_index)
    de_b = painting_api.design_effect(gl_swap, observed, bins.starts, 0.25, bins.window_index)
    np.testing.assert_allclose(de_a, de_b, rtol=RTOL, atol=ATOL)

    raw_a, _, inf_a = emissions.tempered_emissions(
        gl, observed, states.site_indices, slice(None), states.alt_probability(), states.background_frequency,
        bins.starts, bins.stops, params, cohort=cohort, robustness_epsilon=0.03, site_correlation=0.2,
        window_index=bins.window_index,
    )
    raw_b, _, inf_b = emissions.tempered_emissions(
        gl_swap, observed, states_swap.site_indices, slice(None), states_swap.alt_probability(),
        states_swap.background_frequency, bins.starts, bins.stops, params, cohort=cohort_swap,
        robustness_epsilon=0.03, site_correlation=0.2, window_index=bins.window_index,
    )
    np.testing.assert_array_equal(inf_a, inf_b)
    np.testing.assert_allclose(raw_a, raw_b, rtol=RTOL, atol=ATOL)

    win_a, _, _ = windowed_emissions(
        gl, observed, states.site_indices, slice(None), states.alt_probability(), states.background_frequency,
        bins.starts, bins.stops, params, cohort=cohort, robustness_epsilon=0.03, site_correlation=0.2,
        window_bytes=1024, sample_tile=3, window_index=bins.window_index,
    )
    win_b, _, _ = windowed_emissions(
        gl_swap, observed, states_swap.site_indices, slice(None), states_swap.alt_probability(),
        states_swap.background_frequency, bins.starts, bins.stops, params, cohort=cohort_swap,
        robustness_epsilon=0.03, site_correlation=0.2, window_bytes=1024, sample_tile=3,
        window_index=bins.window_index,
    )
    np.testing.assert_allclose(win_a, win_b, rtol=RTOL, atol=ATOL)

    cs_a = painting_api.confidence_scale(inf_a, bins.starts, 0.05, 0.35, bins.window_index)
    cs_b = painting_api.confidence_scale(inf_b, bins.starts, 0.05, 0.35, bins.window_index)
    np.testing.assert_allclose(cs_a, cs_b, rtol=RTOL, atol=ATOL)

    dw_a = design_weights(inf_a, bins.starts, 0.25, bins.window_index)
    dw_b = design_weights(inf_b, bins.starts, 0.25, bins.window_index)
    np.testing.assert_allclose(dw_a, dw_b, rtol=RTOL, atol=ATOL)

    # 2. observation_fit (collect_cells + fit + sampling_uncertainty)
    laws = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    laws_swap = np.ascontiguousarray(laws[..., ::-1])
    sites = np.arange(n_sites, dtype=np.int64)
    cells_a = observation_fit.collect_cells(
        gl, observed, sites, laws, laws.astype(np.float64).sum(axis=0), n_samples, positions=positions
    )
    cells_b = observation_fit.collect_cells(
        gl_swap, observed, sites, laws_swap, laws_swap.astype(np.float64).sum(axis=0), n_samples, positions=positions
    )
    fit_a = observation_fit.fit(cells_a, 0.01)
    fit_b = observation_fit.fit(cells_b, 0.01)
    np.testing.assert_allclose(fit_a["epsilon"], fit_b["epsilon"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(fit_a["allele_misread"], fit_b["allele_misread"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(fit_a["sample_rates"], fit_b["sample_rates"], rtol=RTOL, atol=ATOL)
    assert set(fit_a["sandwich"]) == {str(w) for w in observation_fit.SANDWICH_WINDOWS_BP}
    for key in fit_a["sandwich"]:
        assert fit_a["sandwich"][key]["blocks"] == fit_b["sandwich"][key]["blocks"]
        if fit_a["sandwich"][key]["epsilon_se"] is not None:
            np.testing.assert_allclose(
                fit_a["sandwich"][key]["epsilon_se"], fit_b["sandwich"][key]["epsilon_se"], rtol=RTOL, atol=ATOL
            )
        if fit_a["sandwich"][key]["d_se"] is not None:
            np.testing.assert_allclose(
                fit_a["sandwich"][key]["d_se"], fit_b["sandwich"][key]["d_se"], rtol=RTOL, atol=ATOL
            )

    # 3. refit/weights (design_effects + held_out_masses)
    mixed_a, _ = refit_weights.painting_mixed(gl, states.site_indices, cohort, observed, 0.02, 0.003, bins.starts)
    mixed_b, _ = refit_weights.painting_mixed(gl_swap, states.site_indices, cohort_swap, observed, 0.02, 0.003,
                                              bins.starts)
    rde_a = refit_weights.design_effects(mixed_a, observed, bins.starts, 0.2, bins.window_index)
    rde_b = refit_weights.design_effects(mixed_b, observed, bins.starts, 0.2, bins.window_index)
    np.testing.assert_allclose(rde_a, rde_b, rtol=RTOL, atol=ATOL)

    pair_states = np.zeros((n_samples, bins.n_bins, 2, 2), dtype=np.uint8)
    pair_states[:, :, 0, :] = [0, 1]
    pair_states[:, :, 1, :] = [2, 3]
    pair_masses = np.full((n_samples, bins.n_bins, 2), 0.45, dtype=np.float32)
    released = np.zeros((n_samples, bins.n_bins, 2), dtype=np.int64)
    released[:, :, 1] = 1
    comp_a = SimpleNamespace(states=states, bins=bins, transitions=SimpleNamespace(site_correlation=0.2))
    comp_b = SimpleNamespace(states=states_swap, bins=bins_swap, transitions=SimpleNamespace(site_correlation=0.2))
    hm_a = refit_weights.held_out_masses(comp_a, pair_states, pair_masses, mixed_a, observed, released,
                                         emission_log_floor=-30.0)
    hm_b = refit_weights.held_out_masses(comp_b, pair_states, pair_masses, mixed_b, observed, released,
                                         emission_log_floor=-30.0)
    np.testing.assert_allclose(hm_a, hm_b, rtol=RTOL, atol=ATOL)


def test_coldspot_max_bin_sites_64_cap_and_k30_ram_budget():
    """50k sites at Delta M = 0 stay capped at <= 64 sites/fine bin, <= 1024 sites/window, exact window_index
    nesting, and verify the K = 30 per-active-sample RAM bounds at max_bin_sites = 64."""
    n_sites = 50_000
    # 50k sites over 2.5 Mb (50 bp spacing) inside a Delta M = 0 coldspot.
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 50
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=0.0)
    params = PaintingParameters()
    assert params.max_bin_sites == 64

    bins = build_bins(positions, gmap, params)
    windows = build_bins(positions, gmap, params, reference_only=True)
    fine_sizes = bins.stops - bins.starts
    win_sizes = windows.stops - windows.starts
    assert np.all((fine_sizes >= 1) & (fine_sizes <= 64))
    assert np.all((win_sizes >= 1) & (win_sizes <= params.reference_window_max_sites))
    assert bins.n_windows == windows.n_bins
    # Every fine bin sits strictly inside its parent reference window and tiles it contiguously.
    for w in range(windows.n_bins):
        members = np.flatnonzero(bins.window_index == w)
        assert len(members) >= 1
        assert bins.starts[members[0]] == windows.starts[w]
        assert bins.stops[members[-1]] == windows.stops[w]

    # K = 30 per-active-sample working RAM budget at max_bin_sites = 64:
    # n_labels = 31 (30 anchored + BG), n_tracks = 61, n_pairs = 3721, named_count = 465, s_tree = 512, c_read = 5.
    # - History (P1 single entering[B, P, C], eliminating forward[B, P, C]): 8 * B * P * C
    # - Rolling / per-bin track-pair buffers (cur_forward, stage_flat, backward, new_backward, weight_c, 1D arrays):
    #     40 * P * C + 40 * P + 8 * Q + 8 * (n_labels + n_tracks + 7) * C + C + 529
    # - Site-walk + segment-tree scratch (longest = max_m):
    #     max_m * (41 * P + 32 * Q + 64 * s_tree + 24 * C + 49)
    n_labels = 31
    n_tracks = 2 * 30 + 1
    n_pairs = n_tracks * n_tracks
    named_count = 30 * 31 // 2
    s_tree = 1
    while s_tree < named_count + 1:
        s_tree *= 2
    max_m = int(fine_sizes.max())
    c_read = 5
    site_walk_bytes = max_m * (41 * n_pairs + 32 * named_count + 64 * s_tree + 24 * c_read + 49)
    rolling_bytes = (
        40 * n_pairs * c_read
        + 40 * n_pairs
        + 8 * named_count
        + 8 * (n_labels + n_tracks + 7) * c_read
        + c_read
        + 529
    )
    assert site_walk_bytes + rolling_bytes < 16 * 1024 * 1024  # ~13.09 MiB/thread at max_m <= 64

    # P1 single-history saving at reference K = 30, B = 856, C = 5: 121.50 MiB vs legacy 243.01 MiB two-history cost.
    b_ref = 856
    p1_history_bytes = 8 * b_ref * n_pairs * c_read
    legacy_two_history_bytes = 16 * b_ref * n_pairs * c_read
    saved_mib = (legacy_two_history_bytes - p1_history_bytes) / (1024 * 1024)
    assert abs(saved_mib - 121.5048) < 0.01
    assert p1_history_bytes + site_walk_bytes + rolling_bytes < 140 * 1024 * 1024

    # Synthetic K = 30 state + local_allele_keys compatibility check (tiny 128-site slice, no live run).
    rng = np.random.default_rng(44003)
    inf30 = rng.integers(0, 2, size=(30, 128)).astype(np.int8)
    states30 = build_states(positions[:128], inf30, np.ones(128, dtype=bool))
    bins30 = build_bins(states30.positions, gmap, params)
    keys30 = local_allele_keys(states30.named_alleles, bins30)
    assert states30.n_states == 31 and keys30.shape == (bins30.n_bins, 31)
    assert np.all(bins30.stops - bins30.starts <= 64)


def test_reference_window_guards_high_low_fallback_and_sparse_maps():
    """H12 Job A guards: W_bp_min = 25 kb on 25 cM/Mb (5x high), W_bp = 200 kb on 0.5 cM/Mb (10x low),
    W_sites_max = 1024 & merge_max_morgans = 2.0 cM precedence, and W_sites_min = 25 guarded by <= 2.0 cM."""
    params = PaintingParameters()

    # 1. 5x high fallback (25 cM/Mb): 0.20 cM is only 8 kb, so W_bp_min = 25 kb must prevent 8 kb fragmentation.
    pos_high = np.arange(1, 2001, dtype=np.int64) * 500  # 1 Mb total, 2 sites/kb -> 50 sites per 25 kb
    gmap_high = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=25.0)
    w_high = build_reference_windows(pos_high, gmap_high, params)
    widths_high = np.array([int(pos_high[e - 1] - pos_high[s]) for s, e in w_high])
    assert np.median(widths_high) >= params.reference_window_min_bp - 500
    assert len(w_high) <= 45  # ~1 Mb / 25 kb = 40 windows, NOT 125 windows at 8 kb!

    # 2. 10x low fallback (0.5 cM/Mb): 0.20 cM is 400 kb, so W_bp = 200 kb must cap dense windows at <= 200 kb.
    pos_low = np.arange(1, 2001, dtype=np.int64) * 1000  # 2 Mb total, 1 site/kb -> 200 sites per 200 kb
    gmap_low = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=0.5)
    w_low = build_reference_windows(pos_low, gmap_low, params)
    widths_low = np.array([int(pos_low[e - 1] - pos_low[s]) for s, e in w_low])
    assert np.all(widths_low <= params.reference_window_max_bp)
    assert len(w_low) >= 10  # >= 2 Mb / 200 kb = 10 windows (not 5 at 400 kb!)

    # 3. W_sites_max = 1024 overrides W_bp_min = 25 kb on ultra-dense sites (3000 sites in 9 kb).
    pos_ultra = np.arange(1, 3001, dtype=np.int64) * 3
    gmap_std = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    w_ultra_std = build_reference_windows(pos_ultra, gmap_std, params)
    assert np.all(np.array([e - s for s, e in w_ultra_std]) <= params.reference_window_max_sites)
    assert len(w_ultra_std) == 3  # 9 kb = 0.045 cM <= 0.20 cM -> exact site-cap split ceil(3000 / 1024) = 3
    w_ultra_high = build_reference_windows(pos_ultra, gmap_high, params)
    assert np.all(np.array([e - s for s, e in w_ultra_high]) <= params.reference_window_max_sites)
    # Center-anchored Morgan grid (D08-15) keeps 3 balanced windows <= 1024 sites rather than jumping 3 -> 4 at 0.20 cM.
    assert len(w_ultra_high) == 3

    # 4. merge_max_morgans = 2.0 cM overrides W_bp_min = 25 kb on extreme hotspot (250 cM/Mb: 25 kb = 6.25 cM).
    pos_hot = np.arange(1, 501, dtype=np.int64) * 500  # 250 kb = 62.5 cM
    gmap_hot = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=250.0)
    w_hot = build_reference_windows(pos_hot, gmap_hot, params)
    m_hot = gmap_hot.cumulative_morgans(pos_hot)
    spans_m_hot = np.array([m_hot[e - 1] - m_hot[s] for s, e in w_hot])
    assert np.all(spans_m_hot <= params.reference_window_merge_max_morgans * (1.0 + 1e-9))

    # 5. Sparse map: W_sites_min = 25 coalesces when combined span <= 2.0 cM, but stops at <= 2.0 cM when ultra-sparse.
    # Moderate sparsity: 1 site every 4 kb at 5 cM/Mb -> 0.02 cM/site -> 25 sites = 0.5 cM <= 2.0 cM.
    pos_mod_sparse = np.arange(1, 201, dtype=np.int64) * 4000
    w_mod = build_reference_windows(pos_mod_sparse, gmap_std, params)
    assert np.all(np.array([e - s for s, e in w_mod]) >= params.reference_window_min_sites)

    # Ultra-sparse: 1 site every 100 kb at 5 cM/Mb -> 0.5 cM/site -> at most 5 sites fit within 2.0 cM!
    pos_ultra_sparse = np.arange(1, 61, dtype=np.int64) * 100_000
    w_us = build_reference_windows(pos_ultra_sparse, gmap_std, params)
    m_us = gmap_std.cumulative_morgans(pos_ultra_sparse)
    spans_m_us = np.array([m_us[e - 1] - m_us[s] for s, e in w_us])
    assert np.all(spans_m_us <= params.reference_window_merge_max_morgans * (1.0 + 1e-9))
    assert np.all(np.array([e - s for s, e in w_us]) < params.reference_window_min_sites)


def test_job_b_folds_sizing_precedence_and_physical_sandwich_windows():
    """H12 Job B: job_b_100k_cmcap fold block sizing, <= 1.0 cM precedence over >= 15 sites, reference_fold holdout
    independence, and physical SANDWICH_WINDOWS_BP = (50 kb, 500 kb) with int64 > 2.1 Gb safety."""
    params = PaintingParameters()
    assert observation_fit.SANDWICH_WINDOWS_BP == (50_000, 500_000)

    # 1. Scaling with read_sharing_reach_bp: 0 -> 10 kb, 15 kb -> 30 kb, 30 kb -> 60 kb, 80 kb -> capped at 100 kb.
    pos = np.arange(1, 4001, dtype=np.int64) * 200  # 800 kb at 1 cM/Mb -> 0.8 cM total, 5 sites/kb
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=1.0)
    counts = {}
    for reach_bp, expected_width in ((0, 10_000), (15_000, 30_000), (30_000, 60_000), (80_000, 100_000)):
        blocks = build_calibration_fold_blocks(pos, gmap, params, read_sharing_reach_bp=reach_bp)
        widths = np.array([int(pos[e - 1] - pos[s]) for s, e in blocks])
        # Nearest-integer equal-bp split centres block width on target_bp without halving right above target_bp.
        assert 0.85 * expected_width <= widths.mean() <= 1.15 * expected_width
        assert np.all(widths <= 1.5 * expected_width)
        counts[reach_bp] = len(blocks)
    assert counts[0] > counts[15_000] > counts[30_000] > counts[80_000]
    # Exceeding 50 kb reach saturates at 100 kb cap.
    assert counts[80_000] == len(build_calibration_fold_blocks(pos, gmap, params, read_sharing_reach_bp=50_000))

    # 2. <= 1.0 cM takes strict precedence over >= 15 sites on sparse high-rate chromosomes.
    pos_sparse = np.arange(1, 101, dtype=np.int64) * 40_000  # 4 Mb at 5 cM/Mb -> 0.20 cM/site -> 6 sites = 1.0 cM
    gmap_5 = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    blocks_sparse = build_calibration_fold_blocks(pos_sparse, gmap_5, params, read_sharing_reach_bp=30_000)
    m_sparse = gmap_5.cumulative_morgans(pos_sparse)
    for s, e in blocks_sparse:
        assert m_sparse[e - 1] - m_sparse[s] <= params.calibration_fold_max_morgans * (1.0 + 1e-9)
        assert (e - s) < params.calibration_fold_min_sites

    # 3. When <= 1.0 cM permits, short blocks coalesce to >= 15 sites.
    pos_mod = np.arange(1, 301, dtype=np.int64) * 2_000  # 600 kb at 1 cM/Mb -> 5 sites per 10 kb, 15 sites = 30 kb = 0.03 cM
    blocks_mod = build_calibration_fold_blocks(pos_mod, gmap, params, read_sharing_reach_bp=0)
    assert np.all(np.array([e - s for s, e in blocks_mod]) >= params.calibration_fold_min_sites)

    # 4. reference_fold respects read_sharing_reach_bp and never leaks held-out likelihoods.
    case = B.simulated_component(44004, n_samples=4, n_sites=60, n_founders=2, depth=6.0, spacing=3_000)
    cal_params = B.config(observation_fit_folds=3, calibration_fold_min_sites=5)
    expected_blocks = build_calibration_fold_blocks(
        case.positions, B.genetic_map(), cal_params, read_sharing_reach_bp=20_000, folds=3
    )
    expected_cols = np.concatenate([np.arange(s, e, dtype=np.int64) for k, (s, e) in enumerate(expected_blocks) if k % 3 == 1])
    ev = B.evidence(case.likelihoods, case.observed, case.cohort)
    cols, laws = calibration.reference_fold(
        (case.panel,), ev, cal_params, B.genetic_map(), 0.01, fold=1, folds=3, batch_samples=4, reverse=False,
        divisor=2.0, emission_builder=B.builder(case.cohort), copy_mass=B.COPY_MASS, read_sharing_reach_bp=20_000,
    )
    np.testing.assert_array_equal(cols, expected_cols)
    mutated = case.likelihoods.copy()
    mutated[:, cols] = np.array([0.001, 0.001, 0.998])
    cols2, laws2 = calibration.reference_fold(
        (case.panel,), B.evidence(mutated, case.observed, case.cohort), cal_params, B.genetic_map(), 0.01,
        fold=1, folds=3, batch_samples=4, reverse=False, divisor=2.0, emission_builder=B.builder(case.cohort),
        copy_mass=B.COPY_MASS, read_sharing_reach_bp=20_000,
    )
    np.testing.assert_array_equal(cols, cols2)
    np.testing.assert_allclose(laws, laws2, atol=1e-7)  # float32 published laws

    # 5. Physical SANDWICH_WINDOWS_BP = (50 kb, 500 kb) with int64 positions > 2.1 Gb (no int32 overflow) and preserved markers.
    rng = np.random.default_rng(44005)
    n_samples, n_sites = 4, 240
    gl, obs = B.likelihoods_from_dosage(rng, rng.integers(0, 3, size=(n_samples, n_sites)), depth=4.0)
    pred = rng.dirichlet([3.0, 2.0, 3.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    base_pos = np.arange(n_sites, dtype=np.int64) * 5_000  # 1.2 Mb -> 24 blocks at 50 kb, 3 blocks at 500 kb
    big_offset = np.int64(3_000_000_000)  # > int32 max (2.147e9); exact multiple of 500 kb
    sites = np.arange(n_sites, dtype=np.int64)
    sums = pred.astype(np.float64).sum(axis=0)
    cells_base = observation_fit.collect_cells(gl, obs, sites, pred, sums, n_samples, positions=base_pos)
    cells_big = observation_fit.collect_cells(gl, obs, sites, pred, sums, n_samples, positions=base_pos + big_offset)
    assert cells_base.markers.dtype == np.int32 and cells_big.markers.dtype == np.int32
    assert cells_base.positions is not None and cells_base.positions.dtype == np.int64
    assert cells_big.positions is not None and cells_big.positions.dtype == np.int64
    np.testing.assert_array_equal(cells_base.markers, cells_big.markers)
    fit_base = observation_fit.fit(cells_base, 0.01)
    fit_big = observation_fit.fit(cells_big, 0.01)
    assert tuple(fit_base["sandwich"].keys()) == ("50000", "500000")
    assert fit_base["sandwich"]["50000"]["blocks"] > fit_base["sandwich"]["500000"]["blocks"] >= 2
    for key in ("50000", "500000"):
        assert fit_big["sandwich"][key]["blocks"] == fit_base["sandwich"][key]["blocks"]
        if fit_base["sandwich"][key]["epsilon_se"] is not None:
            np.testing.assert_allclose(
                fit_big["sandwich"][key]["epsilon_se"], fit_base["sandwich"][key]["epsilon_se"], rtol=RTOL, atol=ATOL
            )
        if fit_base["sandwich"][key]["d_se"] is not None:
            np.testing.assert_allclose(
                fit_big["sandwich"][key]["d_se"], fit_base["sandwich"][key]["d_se"], rtol=RTOL, atol=ATOL
            )


def test_painting_schema_6_window_index_validation_and_round_trip(tmp_path):
    """PAINTING_SCHEMA == 6 persists and reloads PaintingBins.window_index and enforces contiguity invariants."""
    assert PAINTING_SCHEMA == 6

    # Invalid window_index layouts are rejected on construction.
    starts = np.array([0, 3, 6], dtype=np.int64)
    stops = np.array([3, 6, 9], dtype=np.int64)
    centers = np.array([10.0, 40.0, 70.0])
    edges = np.array([0, 25, 55, 90], dtype=np.int64)
    for bad in (
        np.array([0, 0], dtype=np.int64),        # wrong length
        np.array([1, 1, 2], dtype=np.int64),     # does not start at 0
        np.array([0, 2, 2], dtype=np.int64),     # skips window 1
        np.array([0, 1, 0], dtype=np.int64),     # decreases
    ):
        with pytest.raises(InvariantError):
            PaintingBins(starts, stops, centers, edges, bad)

    valid = PaintingBins(starts, stops, centers, edges, np.array([0, 0, 1], dtype=np.int64))
    assert not valid.window_index.flags.writeable
    assert valid.n_windows == 2

    # Full Painting payload + CheckpointFile round-trip at schema 6, rejecting schema 5.
    case = B.simulated_component(44006, n_founders=3, n_samples=6, n_sites=120, depth=4.0, spacing=2_000)
    params = PaintingParameters(max_bin_sites=12, reference_window_max_sites=36, reference_window_min_sites=12)
    ev = B.evidence(case.likelihoods, case.observed, case.cohort)
    painting = paint_chromosome(
        (case.panel,), ev, params, B.genetic_map(), reverse=False, robustness_epsilon=0.01,
        site_correlation=0.0, copy_mass=B.COPY_MASS,
    )
    comp = painting.components[0]
    assert comp.bins.n_bins > comp.bins.n_windows >= 1

    payload = painting_to_payload(painting)
    assert payload["schema"] == 6
    reloaded = painting_from_payload(payload)
    np.testing.assert_array_equal(reloaded.components[0].bins.window_index, comp.bins.window_index)
    assert not reloaded.components[0].bins.window_index.flags.writeable

    stale = dict(payload)
    stale["schema"] = 5
    with pytest.raises(InputError):
        painting_from_payload(stale)

    file = CheckpointFile(tmp_path / "schema6.ckpt", name="c1", kind="contig")
    painting_records.write(file, "h11-schema6-id", painting, diagnostics.summarise(painting))
    disk = painting_records.load(file, "h11-schema6-id", emissions=False)
    assert disk is not None and disk.schema == 6
    np.testing.assert_array_equal(disk.components[0].bins.window_index, comp.bins.window_index)


def test_label_continuity_winner_directions_morgan_flank_and_coldspot_cap():
    """H12 Job C: direction_flank_bins expands from >= 2 bins to >= label_continuity_direction_morgans on dense
    sub-bins, caps physical reach at reference_window_max_bp in Delta M = 0 coldspots, and repairs dense exchanges."""
    n_bins = 40
    # 1. Dense grid: 40 bins spaced by 1 kb at 5 cM/Mb -> 0.005 cM/bin -> 0.05 cM needs 10 bins (>> 2 bins).
    centers = np.arange(1, n_bins + 1, dtype=np.float64) * 1_000.0
    gmap = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    morgans = np.asarray(gmap.cumulative_morgans(centers), dtype=np.float64)
    params = PaintingParameters(label_continuity_direction_morgans=0.0005)  # 0.05 cM = 10 kb = 10 bins
    low, high = label_continuity.direction_flank_bins(
        20, morgans, centers, params.label_continuity_direction_morgans, float(params.reference_window_max_bp)
    )
    assert (low, high) == (10, 30)  # expanded symmetrically to cover >= 0.05 cM on both sides
    # With 0.0 M threshold, falls back to the 2-bin minimum flank.
    assert label_continuity.direction_flank_bins(20, morgans, centers, 0.0, float(params.reference_window_max_bp)) == (
        18, 22
    )

    # 2. Coldspot (Delta M = 0): flank caps at reference_window_max_bp (200 kb = 4 bins at 50 kb/bin).
    centers_cold = np.arange(1, n_bins + 1, dtype=np.float64) * 50_000.0
    morgans_cold = np.zeros(n_bins, dtype=np.float64)
    low_c, high_c = label_continuity.direction_flank_bins(
        20, morgans_cold, centers_cold, params.label_continuity_direction_morgans, float(params.reference_window_max_bp)
    )
    assert (low_c, high_c) == (16, 24)  # 4 bins x 50 kb = 200 kb cap, NOT walking to (0, 39)

    # 3. End-to-end dense relabel_component: sub-bins at 0.005 cM each still classify bidirectional winners cleanly.
    case = B.continuity_case(44008, n_founders=3, n_samples=16, n_sites=160, offsets=(0, 80), exchange_at=80,
                             exchange=(0, 1), depth=6.0, spacing=200)
    dense_cfg = PaintingParameters(
        max_bin_morgans=0.00025, max_bin_sites=8, reference_window_morgans=0.002, reference_window_max_sites=32,
        reference_window_min_sites=8,
    )
    model = B.fitted_model(case, dense_cfg)
    repaired, outcome = B.relabel(case, dense_cfg, model)
    assert outcome.accepted and len(outcome.moves) == 1
    assert outcome.moves[0].winners_forward > 0 and outcome.moves[0].winners_reverse > 0
    np.testing.assert_array_equal(repaired.inference, case.haplotypes.astype(np.int8))

    # 4. 1-ULP mirror tolerance on direction_max_bp (fractional centers shifted by large p_max).
    p_max = 100_000_000.0
    centers_frac = np.arange(1, n_bins + 1, dtype=np.float64) * 50_000.0 + (1.0 / 3.0)
    centers_rev = p_max - centers_frac[::-1]
    link = 20
    low_f, high_f = label_continuity.direction_flank_bins(
        link, morgans_cold, centers_frac, params.label_continuity_direction_morgans, float(params.reference_window_max_bp)
    )
    low_r, high_r = label_continuity.direction_flank_bins(
        (n_bins - 1) - link, morgans_cold, centers_rev, params.label_continuity_direction_morgans,
        float(params.reference_window_max_bp),
    )
    assert (low_r, high_r) == ((n_bins - 1) - high_f, (n_bins - 1) - low_f)


def test_modified_numba_kernels_compile_only_declared_overloads():
    """Every Numba kernel updated in H11/H12 compiles strictly within its declared overload set, including frozen
    read-only inputs."""
    rng = np.random.default_rng(44007)
    n_samples, n_sites = 3, 40
    gl, obs = B.likelihoods_from_dosage(rng, rng.integers(0, 3, size=(n_samples, n_sites)), depth=4.0)
    cohort = B.flat_cohort(n_samples, n_sites)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 2_000
    inference = rng.integers(0, 2, size=(3, n_sites)).astype(np.int8)
    states = build_states(positions, inference, np.ones(n_sites, dtype=bool))
    params = PaintingParameters(max_bin_sites=10, reference_window_max_sites=20, reference_window_min_sites=1)
    bins = build_bins(states.positions, B.genetic_map(), params)

    # Exercise _tempered_into with read-only frozen window_index
    emissions.tempered_emissions(
        gl, obs, states.site_indices, slice(None), states.alt_probability(), states.background_frequency,
        bins.starts, bins.stops, params, cohort=cohort, robustness_epsilon=0.02, site_correlation=0.15,
        window_index=bins.window_index,
    )
    # Exercise _fit_coefficients and _block_influences with BOTH writable and frozen (writeable=False) arrays
    pred = rng.dirichlet([2.0, 2.0, 2.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    sites = np.arange(n_sites, dtype=np.int64)
    sums = pred.astype(np.float64).sum(axis=0)
    cells = observation_fit.collect_cells(gl, obs, sites, pred, sums, n_samples, positions=positions)
    observation_fit.fit(cells, 0.01)

    frozen_pos = positions.copy()
    frozen_pos.flags.writeable = False
    frozen_sites = sites.copy()
    frozen_sites.flags.writeable = False
    frozen_gl = gl.copy()
    frozen_gl.flags.writeable = False
    frozen_obs = obs.copy()
    frozen_obs.flags.writeable = False
    frozen_pred = pred.copy()
    frozen_pred.flags.writeable = False
    cells_ro = observation_fit.collect_cells(
        frozen_gl, frozen_obs, frozen_sites, frozen_pred, sums, n_samples, positions=frozen_pos
    )
    # Also freeze the Cells buffers themselves before sampling_uncertainty / _block_influences.
    for arr in (cells_ro.coefficients, cells_ro.offsets, cells_ro.markers, cells_ro.positions):
        arr.flags.writeable = False
    observation_fit.fit(cells_ro, 0.01)

    for kernel in (emissions._tempered_into, observation_fit._fit_coefficients, observation_fit._block_influences):
        declared = set(kernel.kernel_declaration.overloads)
        compiled = {tuple(sig) for sig in kernel.signatures}
        assert compiled and compiled <= declared, (kernel.kernel_declaration.function, compiled - declared)


def test_observation_fit_sandwich_handles_permuted_positions_single_block_and_empty_cells():
    """BLOCKER-1 regression: sampling_uncertainty and _block_influences accumulate across non-monotonic/permuted
    positions to match sorted positions exactly, and handle 1-block and empty Cells cleanly."""
    rng = np.random.default_rng(44009)
    n_samples, n_sites = 4, 240
    gl, obs = B.likelihoods_from_dosage(rng, rng.integers(0, 3, size=(n_samples, n_sites)), depth=4.0)
    pred = rng.dirichlet([3.0, 2.0, 3.0], size=(n_samples, n_sites))[..., [0, 2]].astype(np.float32)
    positions = np.arange(n_sites, dtype=np.int64) * 5_000 + 10_000  # 1.2 Mb across 24 fine / 3 coarse blocks
    sites = np.arange(n_sites, dtype=np.int64)
    sums = pred.astype(np.float64).sum(axis=0)
    cells_sorted = observation_fit.collect_cells(gl, obs, sites, pred, sums, n_samples, positions=positions)

    # Permute cells independently inside each sample (breaking monotonic position order and revisiting blocks).
    coeff_perm = cells_sorted.coefficients.copy()
    mark_perm = cells_sorted.markers.copy()
    pos_perm = cells_sorted.positions.copy()
    for n in range(n_samples):
        a, b = int(cells_sorted.offsets[n]), int(cells_sorted.offsets[n + 1])
        order = rng.permutation(b - a)
        coeff_perm[a:b] = coeff_perm[a:b][order]
        mark_perm[a:b] = mark_perm[a:b][order]
        pos_perm[a:b] = pos_perm[a:b][order]
    cells_perm = observation_fit.Cells(coeff_perm, cells_sorted.offsets.copy(), mark_perm, pos_perm)

    fit_sorted = observation_fit.fit(cells_sorted, 0.01)
    fit_perm = observation_fit.fit(cells_perm, 0.01)
    np.testing.assert_allclose(fit_perm["epsilon"], fit_sorted["epsilon"], rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(fit_perm["allele_misread"], fit_sorted["allele_misread"], rtol=RTOL, atol=ATOL)
    for key in ("50000", "500000"):
        assert fit_perm["sandwich"][key]["blocks"] == fit_sorted["sandwich"][key]["blocks"]
        if fit_sorted["sandwich"][key]["epsilon_se"] is not None:
            np.testing.assert_allclose(
                fit_perm["sandwich"][key]["epsilon_se"], fit_sorted["sandwich"][key]["epsilon_se"],
                rtol=RTOL, atol=ATOL,
            )
        if fit_sorted["sandwich"][key]["d_se"] is not None:
            np.testing.assert_allclose(
                fit_perm["sandwich"][key]["d_se"], fit_sorted["sandwich"][key]["d_se"], rtol=RTOL, atol=ATOL
            )

    # 1-block case: all positions sit inside a single 50 kb block.
    pos_one = np.arange(n_sites, dtype=np.int64) * 50 + 1_000
    cells_one = observation_fit.collect_cells(gl, obs, sites, pred, sums, n_samples, positions=pos_one)
    fit_one = observation_fit.fit(cells_one, 0.01)
    assert fit_one["sandwich"]["50000"]["blocks"] == 1
    assert fit_one["sandwich"]["500000"]["blocks"] == 1

    # Empty Cells case: sampling_uncertainty returns (None, {}) and fit returns unresolved=True, sandwich={}.
    empty_cells = observation_fit.Cells(
        np.zeros((0, 4), dtype=np.float64),
        np.zeros(n_samples + 1, dtype=np.int64),
        np.zeros(0, dtype=np.int32),
        np.zeros(0, dtype=np.int64),
    )
    corr_empty, win_empty = observation_fit.sampling_uncertainty(
        empty_cells, np.full(n_samples + 1, 0.01), 0.01, np.zeros(n_samples, dtype=bool)
    )
    assert corr_empty is None and win_empty == {}
    fit_empty = observation_fit.fit(empty_cells, 0.01)
    assert fit_empty["unresolved"] is True and fit_empty["sandwich"] == {}


@pytest.mark.parametrize("n_sites", [401, 2001])
def test_odd_regular_grid_has_no_midpoint_sliver_or_2x_cap_violation(n_sites):
    """MAJOR-2 regression: odd-site-count regular grids with an exact midpoint site never emit a 1-site midpoint
    sliver or coalesce back into 2x cap violations across low/coldspot/standard maps and Job B folds."""
    params = PaintingParameters()

    # 1. Low fallback 0.5 cM/Mb (400 kb / 2 Mb span -> W_bp = 200 kb cap must hold strictly).
    pos_bp = np.arange(n_sites, dtype=np.int64) * 1_000 + 10_000
    gmap_low = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=0.5)
    w_low = build_reference_windows(pos_bp, gmap_low, params)
    assert all(int(pos_bp[e - 1] - pos_bp[s]) <= params.reference_window_max_bp for s, e in w_low)
    assert min(e - s for s, e in w_low) >= params.reference_window_min_sites

    # 2. Delta M = 0 coldspot (400 kb / 2 Mb span -> W_bp = 200 kb cap must hold strictly).
    gmap_cold = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=0.0)
    w_cold = build_reference_windows(pos_bp, gmap_cold, params)
    assert all(int(pos_bp[e - 1] - pos_bp[s]) <= params.reference_window_max_bp for s, e in w_cold)
    assert min(e - s for s, e in w_cold) >= params.reference_window_min_sites

    # 3. Standard 5.0 cM/Mb (80 kb = 0.40 cM for 401 sites; 400 kb = 2.0 cM for 2001 sites -> W_M = 0.20 cM cap).
    pos_std = np.arange(n_sites, dtype=np.int64) * 200 + 10_000
    gmap_std = ChromosomeGeneticMap("c1", default_rate_cm_per_mb=5.0)
    w_std = build_reference_windows(pos_std, gmap_std, params)
    m_std = gmap_std.cumulative_morgans(pos_std)
    assert all((m_std[e - 1] - m_std[s]) <= params.reference_window_morgans * (1.0 + 1e-9) for s, e in w_std)
    bins_std = build_bins(pos_std, gmap_std, params)
    assert np.all((bins_std.stops - bins_std.starts) <= params.max_bin_sites)
    for s, e in zip(bins_std.starts, bins_std.stops, strict=True):
        assert (m_std[e - 1] - m_std[s]) <= params.max_bin_morgans * (1.0 + 1e-9)

    # 4. Job B calibration folds (200 kb span with reach_bp = 50 kb -> target_bp = 100 kb, exact midpoint at 100 kb).
    step_job_b = 200_000 // (n_sites - 1)
    pos_jb = np.arange(n_sites, dtype=np.int64) * step_job_b + 10_000
    blocks = build_calibration_fold_blocks(pos_jb, gmap_cold, params, read_sharing_reach_bp=50_000)
    assert len(blocks) >= 2
    assert all(int(pos_jb[e - 1] - pos_jb[s]) <= params.calibration_fold_max_bp for s, e in blocks)
    assert min(e - s for s, e in blocks) >= params.calibration_fold_min_sites


def test_1000cm_piecewise_map_first_window_boundary_is_exact_mirror_symmetric():
    """MAJOR-3 regression: on a 1000 cM piecewise map where the first window spans 0.20000000002 cM (just inside
    1000 cM coordinate-scaled ULP tolerance), forward and reversed chromosomes emit identical mirrored windows,
    fine bins and Job B blocks (0 mismatches)."""
    # Piecewise map: [0, 40 kb] spans 0.20000000002 cM, then rises linearly to 1000 cM at 20 Mb.
    map_bp = np.array([0, 40_000, 20_000_000], dtype=np.int64)
    map_cm = np.array([0.0, 0.20000000002, 1000.0], dtype=np.float64)
    gmap = ChromosomeGeneticMap("c1", positions_bp=map_bp, map_cm=map_cm)
    # 60 sites inside the first [0, 40 kb] segment + 60 sites near the far end [19.96 Mb, 20 Mb] + interior sites.
    pos = np.unique(
        np.concatenate((
            np.linspace(0, 40_000, 60, dtype=np.int64),
            np.linspace(40_000, 19_960_000, 400, dtype=np.int64),
            np.linspace(19_960_000, 20_000_000, 60, dtype=np.int64),
        ))
    )
    p_max = 20_000_000
    rev_pos = p_max - pos[::-1]
    rev_gmap = _mirror_map(gmap, p_max)
    params = PaintingParameters()
    n = len(pos)

    w_fwd = build_reference_windows(pos, gmap, params)
    w_rev = build_reference_windows(rev_pos, rev_gmap, params)
    assert w_rev == _mirror_spans(w_fwd, n)

    b_fwd = build_bins(pos, gmap, params)
    b_rev = build_bins(rev_pos, rev_gmap, params)
    assert b_fwd.n_bins == b_rev.n_bins
    spans_fwd = list(zip(b_fwd.starts.tolist(), b_fwd.stops.tolist(), strict=True))
    spans_rev = list(zip(b_rev.starts.tolist(), b_rev.stops.tolist(), strict=True))
    assert spans_rev == _mirror_spans(spans_fwd, n)
    np.testing.assert_array_equal(b_rev.window_index, (b_fwd.n_windows - 1) - b_fwd.window_index[::-1])

    f_fwd = build_calibration_fold_blocks(pos, gmap, params, read_sharing_reach_bp=30_000)
    f_rev = build_calibration_fold_blocks(rev_pos, rev_gmap, params, read_sharing_reach_bp=30_000)
    assert f_rev == _mirror_spans(f_fwd, n)


def test_refit_design_effects_rejects_decreasing_window_index():
    """MINOR-6 regression: science.refit.weights._divisors refuses non-monotonic window_index."""
    mixed = np.full((2, 12, 3), [0.98, 0.01, 0.01], dtype=np.float64)
    observed = np.ones((2, 12), dtype=bool)
    starts = np.array([0, 3, 6, 9], dtype=np.int64)
    with pytest.raises(ValueError, match="non-decreasing"):
        refit_weights.design_effects(mixed, observed, starts, 0.2, np.array([0, 1, 0, 1], dtype=np.int64))
