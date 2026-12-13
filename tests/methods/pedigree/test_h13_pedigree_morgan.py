"""H13 pedigree map_scale tests: two-pass unitization and chromosome-mirror symmetry."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.science.pedigree import map_scale
from haplotype_reconstruction.science.pedigree.map_scale_frames import Frames
from haplotype_reconstruction.science.pedigree.map_scale_parameters import MapScaleParameters
from haplotype_reconstruction.science.pedigree.material_parameters import MaterialParameters

pytestmark = pytest.mark.method_unit("pd17")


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
