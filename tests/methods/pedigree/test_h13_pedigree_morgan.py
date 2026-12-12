"""H13 pedigree tests: Morgan-weighted exposure, PD28 persistence coldspot invariance, map_scale two-pass unitization,
and chromosome-mirror symmetry.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.pedigree import exposure, map_scale, relationship
from haplotype_reconstruction.science.pedigree.decision_parameters import ExposureParameters
from haplotype_reconstruction.science.pedigree.map_scale_frames import Frames
from haplotype_reconstruction.science.pedigree.map_scale_parameters import MapScaleParameters
from haplotype_reconstruction.science.pedigree.material_parameters import MaterialParameters
from haplotype_reconstruction.science.pedigree.numerical_parameters import SELECTOR_SWITCH_FLOOR

pytestmark = pytest.mark.method_unit("pd05", "pd17", "pd23")


def _coldspot_selector(b_arm: int = 100, b_cold: int = 100, arm_step_m: float = 0.002) -> np.ndarray:
    """Selector switch probabilities for a recombining arm followed by a ΔM = 0 coldspot."""
    arm_theta = 0.5 * (1.0 - math.exp(-2.0 * arm_step_m))
    return np.r_[
        np.full(b_arm - 1, arm_theta, dtype=np.float64),
        arm_theta,
        np.full(b_cold - 1, SELECTOR_SWITCH_FLOOR, dtype=np.float64),
    ]


def test_coldspot_exposure_morgan_weighting_blocks_hijacking_and_preserves_arm():
    """Wave 0C Check 3C: on 100-bin (0.20 cM) arm + 100-bin (20 Mb ΔM=0) coldspot, unanchored coldspot gives
    exposed_frac ≈ 0.995 (not 0.50), while coldspot-only anchor gives ≈ 0.005 (cleanly failing min_frac = 0.10)."""
    n_samples, n_states = 4, 5  # 4 anchored founders + BACKGROUND
    b_arm, b_cold = 100, 100
    b_tot = b_arm + b_cold
    pair_first, pair_second = np.triu_indices(n_states)
    feat_of = np.zeros((n_states, n_states), dtype=np.int64)
    feat_of[pair_first, pair_second] = np.arange(len(pair_first))
    feat_of[pair_second, pair_first] = np.arange(len(pair_first))
    anchored = np.array([True, True, True, True, False])
    available = np.ones(n_samples, dtype=bool)
    required = np.ones((n_samples, n_samples), dtype=bool)
    trios = np.array([[1, 0, 2]], dtype=np.int64)

    selector = _coldspot_selector(b_arm, b_cold, arm_step_m=0.002)
    weights = exposure.bin_morgan_weights(selector, nominal_morgans=0.002)
    total = float(weights.sum())
    # 100 arm bins (weight 1.0) + 1 boundary bin (weight 0.5) + 99 interior coldspot bins (weight 0.0) = 100.5.
    # Tolerance well above float64 Haldane inversion rounding, far below any meaningful weight scale.
    assert_allclose(total, 100.5, rtol=1e-9, atol=1e-10)
    # Exact 0.0 by construction: edges at SELECTOR_SWITCH_FLOOR are masked to exact zero distance.
    assert_array_equal(weights[b_arm + 1 :], np.zeros(b_cold - 1, dtype=np.float64))

    # Scenario A: Coldspot unanchored (BG), arm 100% anchored -> exposed_frac ≈ 100 / 100.5 = 0.99502.
    masses_a = np.zeros((n_samples, b_tot, len(pair_first)), dtype=np.float64)
    for i in range(n_samples):
        masses_a[i, :b_arm, feat_of[i % 4, (i + 1) % 4]] = 1.0
        masses_a[i, b_arm:, feat_of[4, 4]] = 1.0
    _, edge_exp_a, _, pair_exp_a = exposure.expected_structure(
        masses_a, anchored, required, trios, available, bin_weights=weights
    )
    assert_allclose(edge_exp_a[0, 1] / total, 100.0 / 100.5, rtol=1e-9, atol=1e-10)
    assert_allclose(pair_exp_a[0] / total, 100.0 / 100.5, rtol=1e-9, atol=1e-10)

    # Scenario B: ONLY coldspot anchored, arm BG -> exposed_frac ≈ 0.5 / 100.5 = 0.00498 < 0.10.
    masses_b = np.zeros((n_samples, b_tot, len(pair_first)), dtype=np.float64)
    for i in range(n_samples):
        masses_b[i, :b_arm, feat_of[4, 4]] = 1.0
        masses_b[i, b_arm:, feat_of[i % 4, (i + 1) % 4]] = 1.0
    _, edge_exp_b, _, pair_exp_b = exposure.expected_structure(
        masses_b, anchored, required, trios, available, bin_weights=weights
    )
    min_frac = ExposureParameters().minimum_exposed_fraction
    assert_allclose(edge_exp_b[0, 1] / total, 0.5 / 100.5, rtol=1e-9, atol=1e-10)
    assert edge_exp_b[0, 1] / total < min_frac
    assert pair_exp_b[0] / total < min_frac


def test_exposure_zero_genetic_length_falls_back_to_equal_weights_and_is_mirror_symmetric():
    """Zero-Morgan chromosome & 1-bin component honor fallback_uniform; nominal_morgans <= 0 is refused;
    Morgan-weighted exposure is mirror-symmetric."""
    zero_sel = np.full(19, SELECTOR_SWITCH_FLOOR, dtype=np.float64)
    fallback = exposure.bin_morgan_weights(zero_sel, nominal_morgans=0.002, fallback_uniform=True)
    # Exact by construction: uniform fallback returns literal ones/zeros.
    assert_array_equal(fallback, np.ones(20, dtype=np.float64))
    no_fallback = exposure.bin_morgan_weights(zero_sel, nominal_morgans=0.002, fallback_uniform=False)
    assert_array_equal(no_fallback, np.zeros(20, dtype=np.float64))

    # 1-bin component honors fallback_uniform so it cannot suppress chromosome-wide uniform fallback.
    empty_sel = np.empty(0, dtype=np.float64)
    assert_array_equal(exposure.bin_morgan_weights(empty_sel, fallback_uniform=True), np.ones(1, dtype=np.float64))
    assert_array_equal(exposure.bin_morgan_weights(empty_sel, fallback_uniform=False), np.zeros(1, dtype=np.float64))
    for bad in (0.0, -0.001, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="nominal_morgans"):
            exposure.bin_morgan_weights(zero_sel, nominal_morgans=bad)

    rng = np.random.default_rng(1301)
    n_samples, n_bins, n_states = 5, 24, 4
    first, _ = np.triu_indices(n_states)
    masses = np.ascontiguousarray(rng.dirichlet(np.full(len(first), 0.7), size=(n_samples, n_bins)))
    sel = np.r_[rng.uniform(0.0005, 0.02, size=12), np.full(11, SELECTOR_SWITCH_FLOOR)]
    weights = exposure.bin_morgan_weights(sel, nominal_morgans=0.002)
    weights_rev = exposure.bin_morgan_weights(sel[::-1], nominal_morgans=0.002)
    # Tolerance well above float64 rounding in Haldane inversion and midpoint averaging.
    assert_allclose(weights_rev, weights[::-1], rtol=1e-9, atol=1e-10)

    anchored = np.array([True, True, True, False])
    available = np.ones(n_samples, dtype=bool)
    required = np.ones((n_samples, n_samples), dtype=bool)
    trios = np.array([[0, 1, 2], [3, 0, 4]], dtype=np.int64)

    fwd = exposure.expected_structure(masses, anchored, required, trios, available, bin_weights=weights)
    rev = exposure.expected_structure(
        np.ascontiguousarray(masses[:, ::-1, :]), anchored, required, trios, available, bin_weights=weights_rev
    )
    for f_arr, r_arr in zip(fwd, rev, strict=True):
        # Mirror reversal only changes floating-point summation order across bins; 1e-9/1e-10 is far above ULP drift.
        assert_allclose(r_arr, f_arr, rtol=1e-9, atol=1e-10)


def test_pd28_pair_persistence_and_trio_reference_coldspot_and_mirror_invariance():
    """Appending a 20 Mb ΔM = 0 coldspot leaves pair_persistence and trio_reference invariant; constant-rate maps
    keep persistence intact; reversing the chromosome gives identical persistence."""
    rng = np.random.default_rng(1302)
    n_samples, b_arm, b_cold = 12, 120, 120
    cls_arm = np.zeros((n_samples, b_arm, 2), dtype=np.int64)
    for i in range(n_samples):
        h0, h1 = int(rng.integers(0, 6)), int(rng.integers(0, 6))
        for b in range(b_arm):
            if b > 0 and rng.random() < 0.08:
                h0 = int(rng.integers(0, 6))
            if b > 0 and rng.random() < 0.08:
                h1 = int(rng.integers(0, 6))
            cls_arm[i, b, 0], cls_arm[i, b, 1] = h0, h1
    known_arm = np.ones((n_samples, b_arm), dtype=bool)
    triples = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=np.int64)

    # Constant-rate arm distances (> 0 on every interior edge)
    theta_arm = np.full(b_arm - 1, 0.5 * (1.0 - math.exp(-2.0 * 0.002)), dtype=np.float64)
    dist_arm = relationship.haldane_distances(theta_arm)
    s_arm = relationship.pair_persistence(cls_arm, known_arm, distances=dist_arm)
    s_arm_none = relationship.pair_persistence(cls_arm, known_arm)
    # When every edge has ΔM > 0, distances=dist_arm and distances=None are identical by construction.
    assert s_arm == s_arm_none
    assert 0.5 < s_arm < 0.96

    # Append 120 constant ΔM = 0 coldspot bins at the exact same Morgan coordinate as the last arm bin
    cls_cold = np.repeat(cls_arm[:, -1:, :], b_cold, axis=1)
    cls_both = np.concatenate([cls_arm, cls_cold], axis=1)
    known_both = np.ones((n_samples, b_arm + b_cold), dtype=bool)
    theta_both = np.r_[theta_arm, np.full(b_cold, SELECTOR_SWITCH_FLOOR, dtype=np.float64)]
    dist_both = relationship.haldane_distances(theta_both)

    # Legacy unweighted persistence inflates sharply on the coldspot; distance-aware persistence is invariant!
    # Tolerance well above float64 ratio rounding, far below any meaningful persistence shift.
    s_unweighted_inflated = relationship.pair_persistence(cls_both, known_both, distances=None)
    s_with_cold = relationship.pair_persistence(cls_both, known_both, distances=dist_both)
    assert s_unweighted_inflated - s_arm > 0.02
    assert_allclose(s_with_cold, s_arm, rtol=1e-9, atol=1e-10)

    # Same invariance for trio_reference
    _, st_arm = relationship.trio_reference(cls_arm, known_arm, triples, distances=dist_arm)
    _, st_cold = relationship.trio_reference(cls_both, known_both, triples, distances=dist_both)
    assert_allclose(st_cold, st_arm, rtol=1e-9, atol=1e-10)

    # Chromosome-mirror symmetry (distances on reversed chromosome have reversed edges)
    dist_both_rev = relationship.haldane_distances(theta_both[::-1])
    s_rev = relationship.pair_persistence(cls_both[:, ::-1, :], known_both[:, ::-1], distances=dist_both_rev)
    _, st_rev = relationship.trio_reference(cls_both[:, ::-1, :], known_both[:, ::-1], triples, distances=dist_both_rev)
    assert_allclose(s_rev, s_with_cold, rtol=1e-9, atol=1e-10)
    assert_allclose(st_rev, st_cold, rtol=1e-9, atol=1e-10)

    # Pure ΔM = 0 component falls back cleanly to empirical unweighted persistence (~0.99 on constant coldspot)
    dist_only_cold = relationship.haldane_distances(np.full(b_cold - 1, SELECTOR_SWITCH_FLOOR, dtype=np.float64))
    s_only_cold = relationship.pair_persistence(cls_cold, np.ones((n_samples, b_cold), dtype=bool), distances=dist_only_cold)
    assert s_only_cold >= 0.98


def _synthetic_frames(
    *,
    seed: int = 1303,
    true_rate_cm_per_mb: float = 5.0,
    n_contigs: int = 4,
    contig_mb: float = 32.0,
    step_bp: int = 200_000,
    n_families: int = 4,
    targets_per_family: int = 2,
    positions_multiplier: float = 1.0,
) -> Frames:
    """Build synthetic full-sib frames across ``n_contigs * contig_mb`` Mb at ``true_rate_cm_per_mb``."""
    rng = np.random.default_rng(seed)
    n_frames = int(contig_mb * 1_000_000 // step_bp)
    bp = np.arange(n_frames, dtype=np.float64) * step_bp
    switch = 0.5 * (1.0 - math.exp(-2.0 * true_rate_cm_per_mb * 1e-8 * step_bp))
    frames = Frames()
    target_id = 0
    for family in range(n_families):
        for _ in range(targets_per_family):
            for contig in range(n_contigs):
                flips = rng.random((n_frames, 2)) < switch
                state = (np.cumsum(flips, axis=0) % 2) @ np.array([2, 1])
                emission = np.full((n_frames, 5, 1, 1), 0.002, dtype=np.float64)
                emission[np.arange(n_frames), state, 0, 0] = 0.994
                emission[:, 4, 0, 0] = 0.25
                frames.family.append(family)
                frames.contig.append(contig)
                frames.target.append(target_id)
                frames.positions.append(bp * positions_multiplier)
                frames.emissions.append(emission)
                frames.entry.append(np.ones((n_frames, 1), dtype=np.float64))
            target_id += 1
    return frames


def test_map_scale_two_pass_unitization_invariant_to_working_rate_map_free():
    """H13 map_scale fix: on 128 Mb at true 5.0 cM/Mb (~6.4 M -> 6 units), working rates 0.5 (10x low),
    1.0 (5x low), 5.0 (1x), and 25.0 (5x high) produce identical units, populated CI, and adopted == True."""
    frames = _synthetic_frames(
        seed=1303, true_rate_cm_per_mb=5.0, n_contigs=4, contig_mb=32.0, step_bp=200_000,
        n_families=6, targets_per_family=4,
    )
    params = MapScaleParameters(
        rate_grid=(0.2, 30.0, 41),
        bootstrap_replicates=64,
        misfit_weights=(0.0, 0.02),
        error_run_starts=(0.0, 0.01),
        error_run_ends=(0.1, 0.4),
    )
    material = MaterialParameters()
    results = {}
    for working_rate in (0.5, 1.0, 5.0, 25.0):
        maps = {c: ChromosomeGeneticMap(f"chr{c}", default_rate_cm_per_mb=working_rate) for c in range(4)}
        fitted = map_scale.fit(frames, maps, params, material)
        assert fitted is not None
        adopted, reason, usable, _ = map_scale.gate(fitted, params)
        assert fitted.units >= params.minimum_interval_units, f"rate={working_rate}: units={fitted.units}"
        assert 5 <= fitted.units <= 8, f"rate={working_rate}: expected ~6 units on 128 Mb @ 5 cM/Mb, got {fitted.units}"
        assert fitted.interval is not None, f"rate={working_rate}: CI unexpectedly None"
        assert adopted and usable, f"rate={working_rate}: expected adopted=True, got {reason!r}"
        assert fitted.estimate == pytest.approx(5.0, rel=0.20)
        results[working_rate] = fitted

    ref = results[5.0]
    for rate in (0.5, 1.0, 25.0):
        got = results[rate]
        assert got.units == ref.units
        # Two-pass unitization uses er_p1 directly; 1e-9/1e-10 covers float64 scaling rounding.
        assert_allclose(got.estimate, ref.estimate, rtol=1e-9, atol=1e-10)
        assert_allclose(got.interval, ref.interval, rtol=1e-9, atol=1e-10)


def test_map_scale_two_pass_unitization_file_map_mode():
    """H13 map_scale fix in file-map mode (coordinate_maps=None): a 5x-low file map still recovers ~6 units,
    populated CI, and ratio ≈ 5.0 instead of collapsing to U = 1."""
    # File map says 1.0 cM/Mb while truth is 5.0 cM/Mb -> pseudo-bp = cM_file * 1e6 = bp * 1.0!
    # Wait: at file_rate = 1.0 cM/Mb, 1 bp = 1e-6 cM -> pseudo-bp = bp * 1.0, so realized ratio r = 5.0!
    frames_low = _synthetic_frames(
        seed=1304, true_rate_cm_per_mb=5.0, n_contigs=4, contig_mb=32.0, step_bp=200_000, positions_multiplier=1.0
    )
    # File map says 5.0 cM/Mb (1x) -> pseudo-bp = bp * 5.0, so realized ratio r = 1.0!
    frames_1x = _synthetic_frames(
        seed=1304, true_rate_cm_per_mb=5.0, n_contigs=4, contig_mb=32.0, step_bp=200_000, positions_multiplier=5.0
    )
    params = MapScaleParameters(
        rate_grid=(0.1, 20.0, 41),
        bootstrap_replicates=64,
        misfit_weights=(0.0, 0.02),
        error_run_starts=(0.0, 0.01),
        error_run_ends=(0.1, 0.4),
    )
    material = MaterialParameters()
    fit_low = map_scale.fit(frames_low, None, params, material, positions_scale=1e6)
    fit_1x = map_scale.fit(frames_1x, None, params, material, positions_scale=1e6)
    assert fit_low is not None and fit_1x is not None
    assert fit_low.units == fit_1x.units
    assert 5 <= fit_low.units <= 8
    assert fit_low.interval is not None and fit_1x.interval is not None
    # True ratio is 5.0 on the 5x-low file map and 1.0 on the 1x file map; 1% tolerance covers discrete 41-point
    # log-grid parabolic interpolation alignment differences between r = 1.0 and r = 5.0.
    assert fit_low.estimate == pytest.approx(5.0, rel=0.20)
    assert fit_1x.estimate == pytest.approx(1.0, rel=0.20)
    assert_allclose(fit_low.estimate / fit_1x.estimate, 5.0, rtol=1e-2, atol=1e-2)

    # Non-default positions_scale (1e4 instead of 1e6) with scaled grid: pos * _PER_BP * er_p1 recovers identical units!
    frames_scaled = _synthetic_frames(
        seed=1304, true_rate_cm_per_mb=5.0, n_contigs=4, contig_mb=32.0, step_bp=200_000, positions_multiplier=0.01
    )
    params_scaled = MapScaleParameters(
        rate_grid=(10.0, 2000.0, 41),
        bootstrap_replicates=64,
        misfit_weights=(0.0, 0.02),
        error_run_starts=(0.0, 0.01),
        error_run_ends=(0.1, 0.4),
    )
    fit_scaled = map_scale.fit(frames_scaled, None, params_scaled, material, positions_scale=1e4)
    assert fit_scaled is not None and fit_scaled.units == fit_low.units

    # File-backed map (cmap.has_map=True) with large additive cumulative offset (1000 cM) keeps full precision & units.
    maps_offset = {
        c: ChromosomeGeneticMap(f"chr{c}", [0, 32_000_000], [1000.0, 1032.0], default_rate_cm_per_mb=1.0)
        for c in range(4)
    }
    fit_offset = map_scale.fit(frames_low, maps_offset, params, material)
    assert fit_offset is not None and fit_offset.units == fit_low.units
    assert_allclose(fit_offset.estimate, fit_low.estimate, rtol=1e-9, atol=1e-10)


def test_map_scale_fit_and_unit_segments_mirror_symmetry():
    """Reversing chromosome coordinates preserves map_scale estimate, events, units, and integer-span segments."""
    # Exact 6.0 M integer-Morgan span (600 frames x 0.01 M): unit_segments mirrors cleanly!
    n_frames = 120
    coord = np.linspace(0.0, 6.0, n_frames, dtype=np.float64)
    contig = np.zeros(n_frames, dtype=np.int64)
    offsets = np.array([0, n_frames], dtype=np.int64)
    u_fwd, _, _, c_fwd, span_fwd = map_scale.unit_segments(contig, coord, offsets, MaterialParameters())
    u_rev, _, _, c_rev, span_rev = map_scale.unit_segments(contig, 6.0 - coord[::-1], offsets, MaterialParameters())
    assert c_fwd == c_rev == 6
    # Tolerance well above float64 subtraction rounding on reversed coordinates.
    assert_allclose(span_fwd, span_rev, rtol=1e-9, atol=1e-10)
    assert u_fwd[0] == 0 and u_fwd[-1] == 5 and u_rev[0] == 0 and u_rev[-1] == 5

    # Full map_scale.fit mirror invariance on reversed per-contig frames
    frames = _synthetic_frames(seed=1305, true_rate_cm_per_mb=5.0, n_contigs=4, contig_mb=30.0, step_bp=200_000)
    frames_rev = Frames()
    for c, f, t, pos, em, ent in zip(
        frames.contig, frames.family, frames.target, frames.positions, frames.emissions, frames.entry, strict=True
    ):
        max_bp = float(pos[-1])
        frames_rev.contig.append(c)
        frames_rev.family.append(f)
        frames_rev.target.append(t)
        frames_rev.positions.append(np.ascontiguousarray(max_bp - pos[::-1]))
        frames_rev.emissions.append(np.ascontiguousarray(em[::-1]))
        frames_rev.entry.append(np.ascontiguousarray(ent[::-1]))
    params = MapScaleParameters(
        rate_grid=(0.5, 20.0, 41),
        bootstrap_replicates=32,
        misfit_weights=(0.0, 0.02),
        error_run_starts=(0.0, 0.01),
        error_run_ends=(0.1, 0.4),
    )
    maps = {c: ChromosomeGeneticMap(f"chr{c}", default_rate_cm_per_mb=1.0) for c in range(4)}
    res_fwd = map_scale.fit(frames, maps, params, MaterialParameters())
    res_rev = map_scale.fit(frames_rev, maps, params, MaterialParameters())
    assert res_fwd is not None and res_rev is not None
    assert res_fwd.units == res_rev.units
    assert res_fwd.delta == res_rev.delta
    # Reversible 4-state + error-run chain yields identical total likelihood and estimate under reversal.
    assert_allclose(res_rev.estimate, res_fwd.estimate, rtol=1e-7, atol=1e-7)
    assert_allclose(res_rev.events, res_fwd.events, rtol=1e-7, atol=1e-7)
