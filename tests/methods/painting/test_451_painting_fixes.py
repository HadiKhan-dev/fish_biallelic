"""Regression tests for v4.51.0 science/painting fixes (BH05-03, BH05-04, BH05-05, BH05-06)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.painting import emissions
from haplotype_reconstruction.science.painting.projected import ProjectedBuilder
from haplotype_reconstruction.science.painting.read_decode import ReadEmissions
from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder, design_weights
from haplotype_reconstruction.science.shared.reads import no_survival
from tests.methods.painting import _builders as pb

# AGENTS 2.6: well above float64 ULP/last-bit drift and far below any meaningful scale.
RTOL, ATOL = 1e-9, 1e-10


def _small_read_builder(*, foreign_share: float = 0.0, n_samples: int = 6):
    rng = np.random.default_rng(45103)
    n_sites = 12
    n_named = 2
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 200
    cohort = np.tile(np.array([0.25, 0.25], dtype=np.float64), (n_samples, n_sites, 1))
    counts = rng.integers(1, 6, size=(n_samples, n_sites, 2), dtype=np.int32)
    gl = rng.dirichlet(np.ones(3) * 0.5, size=(n_samples, n_sites))
    observed = np.ones((n_samples, n_sites), dtype=np.bool_)
    alt_prob = rng.uniform(0.1, 0.9, size=(n_named, n_sites))
    bg = np.full(n_sites, 0.5, dtype=np.float64)
    config = pb.config(read_classes=5, foreign_read_share=foreign_share)
    law0 = no_survival(config.read_state)
    law1 = replace(law0, status="fitted", carry_bp=5_000.0)
    library = np.arange(n_samples, dtype=np.int64) % 2
    builder = ReadEmissionBuilder(
        pb.builder(cohort),
        counts,
        positions,
        law0,
        np.full(n_samples, 0.01),
        np.full(n_samples, 3.0),
        cohort,
        1,
        config.read_state,
        library=library,
        survivals=[law0, law1],
        confidence_correlation=0.2,
        foreign_read_share=foreign_share,
    )
    sites = np.arange(n_sites, dtype=np.int64)
    bin_starts = np.array([0, 4, 8], dtype=np.int64)
    bin_stops = np.array([4, 8, 12], dtype=np.int64)
    return builder, gl, observed, sites, alt_prob, bg, bin_starts, bin_stops, config


@pytest.mark.parametrize("foreign_share", [0.0, 0.01])
def test_bh05_03_read_emission_builder_strided_slices(foreign_share):
    """BH05-03: all five ReadEmissionBuilder methods honor samples.step and build_at meta_key includes step."""
    builder, gl, observed, sites, alt_prob, bg, starts, stops, config = _small_read_builder(
        foreign_share=foreign_share, n_samples=6
    )
    strided = slice(0, 6, 2)
    picked = [0, 2, 4]

    # 1. without_sharing
    ws_strided = builder.without_sharing(strided)
    assert ws_strided.shape == (3,)
    assert_array_equal(ws_strided, np.array([True, True, True]))
    ws_odd = builder.without_sharing(slice(1, 6, 2))
    assert_array_equal(ws_odd, np.array([False, False, False]))

    # 2. site_operators
    deep_s, ops_s, laws_s = builder.site_operators(sites, strided, laws=True)
    assert deep_s.shape == (3,) and ops_s.shape[1] == 3 and laws_s.shape[1] == 3
    for out_i, row_i in enumerate(picked):
        d1, o1, l1 = builder.site_operators(sites, slice(row_i, row_i + 1), laws=True)
        assert deep_s[out_i] == d1[0]
        assert_allclose(ops_s[:, out_i], o1[:, 0], rtol=RTOL, atol=ATOL)
        assert_allclose(laws_s[:, out_i], l1[:, 0], rtol=RTOL, atol=ATOL)

    # 3. chain_parts
    c_deep, c_ops, c_laws = builder.chain_parts(sites, strided)
    assert c_deep.shape == (3,) and c_ops.shape[1] == 3 and c_laws.shape[1] == 3
    for out_i, row_i in enumerate(picked):
        cd1, co1, cl1 = builder.chain_parts(sites, slice(row_i, row_i + 1))
        assert c_deep[out_i] == cd1[0]
        assert_allclose(c_ops[:, out_i], co1[:, 0], rtol=RTOL, atol=ATOL)
        assert_allclose(c_laws[:, out_i], cl1[:, 0], rtol=RTOL, atol=ATOL)

    # 4. __call__
    em_s, fl_s, inf_s = builder(
        gl, observed, sites, strided, alt_prob, bg, starts, stops, config,
        robustness_epsilon=0.01, site_correlation=0.05,
    )
    assert em_s.raw.shape[0] == 3 and fl_s.shape[0] == 3 and inf_s.shape[0] == 3
    for out_i, row_i in enumerate(picked):
        em1, fl1, inf1 = builder(
            gl, observed, sites, slice(row_i, row_i + 1), alt_prob, bg, starts, stops, config,
            robustness_epsilon=0.01, site_correlation=0.05,
        )
        assert_allclose(em_s.raw[out_i], em1.raw[0], rtol=RTOL, atol=ATOL)
        assert_allclose(em_s.read[out_i], em1.read[0], rtol=1e-6, atol=1e-6)  # float32 read matrices
        assert_allclose(em_s.read_log[out_i], em1.read_log[0], rtol=RTOL, atol=ATOL)
        assert_array_equal(fl_s[out_i], fl1[0])
        assert_array_equal(inf_s[out_i], inf1[0])

    # 5. build_at + cache meta_key step discrimination (slice(0, 6, 1) vs slice(0, 6, 2))
    bins = np.array([0, 2], dtype=np.int64)
    em_full_at, _, _ = builder.build_at(
        gl, observed, sites, slice(0, 6, 1), alt_prob, bg, starts, stops, config,
        robustness_epsilon=0.01, site_correlation=0.05, bins=bins,
    )
    assert em_full_at.raw.shape[0] == 6
    em_strided_at, _, _ = builder.build_at(
        gl, observed, sites, strided, alt_prob, bg, starts, stops, config,
        robustness_epsilon=0.01, site_correlation=0.05, bins=bins,
    )
    assert em_strided_at.raw.shape[0] == 3
    assert_allclose(em_strided_at.raw, em_s.raw[:, :, bins], rtol=RTOL, atol=ATOL)
    assert_allclose(em_strided_at.read_log, em_s.read_log[:, :, bins], rtol=RTOL, atol=ATOL)


def test_bh05_04_gather_sites_strided_and_non_contiguous_inputs():
    """BH05-04: gather_sites routes non-contiguous / float32 / strided slices cleanly to NumPy without Numba errors."""
    rng = np.random.default_rng(45104)
    gl_c = rng.uniform(0.05, 1.0, size=(6, 10, 3))
    obs_c = rng.random((6, 10)) > 0.2
    non_consec = np.array([0, 2, 5, 9], dtype=np.int64)
    consec = np.array([2, 3, 4, 5], dtype=np.int64)
    empty = np.empty(0, dtype=np.int64)

    for gl_in, obs_in, samples, sites in (
        (gl_c, obs_c, slice(0, 6, 2), non_consec),
        (gl_c, obs_c, slice(0, 6, 2), consec),
        (gl_c.astype(np.float32), obs_c, slice(None), non_consec),
        (np.asfortranarray(gl_c), np.asfortranarray(obs_c), slice(1, 5), non_consec),
        (gl_c, obs_c, slice(0, 6, 2), empty),
    ):
        vals, flags = emissions.gather_sites(gl_in, obs_in, sites, samples)
        assert vals.dtype == np.float64 and vals.flags.c_contiguous
        assert flags.dtype == np.bool_ and flags.flags.c_contiguous
        assert_allclose(vals, gl_in[samples][:, sites].astype(np.float64), rtol=RTOL, atol=ATOL)
        assert_array_equal(flags, obs_in[samples][:, sites])


def test_bh05_05_design_weights_and_projected_empty_bins():
    """BH05-05: design_weights and ProjectedBuilder handle empty bins (leading/middle/trailing) without crashing."""
    informative = np.array([[True, True, False, True, True, True], [True, False, False, True, False, True]])
    starts = np.array([0, 0, 3, 3, 6], dtype=np.int64)
    stops = np.array([0, 3, 3, 6, 6], dtype=np.int64)
    w_idx = np.arange(len(starts), dtype=np.int64)
    corr = 0.25

    w_imp = design_weights(informative, starts, corr, w_idx)
    w_exp = design_weights(informative, starts, corr, w_idx, bin_stops=stops)
    expected = np.array([
        [1.0, 1.0 / (1.0 + 1 * corr), 1.0, 1.0 / (1.0 + 2 * corr), 1.0],
        [1.0, 1.0, 1.0, 1.0 / (1.0 + 1 * corr), 1.0],
    ])
    assert_allclose(w_imp, expected, rtol=RTOL, atol=ATOL)
    assert_allclose(w_exp, expected, rtol=RTOL, atol=ATOL)

    # ProjectedBuilder with an interior empty bin [4, 4) and trailing empty bin [12, 12).
    builder, gl, observed, sites, alt_prob, bg, _, _, config = _small_read_builder(foreign_share=0.01, n_samples=4)
    proj = ProjectedBuilder(builder, pb.genetic_map(), copy_mass=0.01, path_correlation=0.05)
    e_starts = np.array([0, 4, 4, 8, 12], dtype=np.int64)
    e_stops = np.array([4, 4, 8, 12, 12], dtype=np.int64)
    raw, flags, inf = proj(
        gl, observed, sites, slice(0, 4), alt_prob, bg, e_starts, e_stops, config,
        robustness_epsilon=0.01, site_correlation=0.05,
    )
    assert raw.shape == (4, 9, 5)
    assert np.all(np.isfinite(raw))


def test_bh05_06_projected_builder_cache_key_readonly_and_copy_fit_slice():
    """BH05-06: ProjectedBuilder key includes emission_log_floor & initial_switch_rate, marks cached masks read-only,
    and ReadEmissions.copy_fit_slice fills None ratio slices with 1.0."""
    builder, gl, observed, sites, alt_prob, bg, starts, stops, config = _small_read_builder(
        foreign_share=0.01, n_samples=4
    )
    proj = ProjectedBuilder(builder, pb.genetic_map(), copy_mass=0.01, path_correlation=0.05)
    proj.cache_bytes = 64 << 20

    cfg_a = replace(config, emission_log_floor=-20.0, initial_switch_rate=0.01)
    cfg_b = replace(config, emission_log_floor=-2.0, initial_switch_rate=0.01)
    cfg_c = replace(config, emission_log_floor=-20.0, initial_switch_rate=10.0)

    raw_a, flags_a, inf_a = proj(
        gl, observed, sites, slice(0, 4), alt_prob, bg, starts, stops, cfg_a,
        robustness_epsilon=0.01, site_correlation=0.05,
    )
    assert not flags_a.flags.writeable and not inf_a.flags.writeable
    with pytest.raises(ValueError):
        flags_a[0, 0] = False
    with pytest.raises(ValueError):
        inf_a[0, 0] = False

    # Changing emission_log_floor or initial_switch_rate must miss cache and produce distinct keys.
    n_keys_1 = len(proj._cache)
    raw_b, _, _ = proj(
        gl, observed, sites, slice(0, 4), alt_prob, bg, starts, stops, cfg_b,
        robustness_epsilon=0.01, site_correlation=0.05,
    )
    assert len(proj._cache) == n_keys_1 + 1
    assert not np.allclose(raw_a, raw_b)

    raw_c, _, _ = proj(
        gl, observed, sites, slice(0, 4), alt_prob, bg, starts, stops, cfg_c,
        robustness_epsilon=0.01, site_correlation=0.05,
    )
    assert len(proj._cache) == n_keys_1 + 2
    assert not np.allclose(raw_a, raw_c)

    # ReadEmissions.copy_fit_slice: mixed non-None / None confidence_ratio and label_ratio batches fill 1.0.
    batch0 = ReadEmissions(
        raw=np.ones((2, 4, 3), dtype=np.float64),
        read=np.ones((2, 3, 3, 1, 1), dtype=np.float32),
        read_log=np.zeros((2, 3, 3), dtype=np.float64),
        initial=np.ones((2, 1), dtype=np.float64),
        minor=-1,
        bypass=np.array([True, False]),
        confidence_ratio=np.full((2, 3), 0.75, dtype=np.float64),
        label_ratio=np.full((2, 3), 0.5, dtype=np.float64),
    )
    batch1 = ReadEmissions(
        raw=np.ones((2, 4, 3), dtype=np.float64),
        read=np.ones((2, 3, 3, 1, 1), dtype=np.float32),
        read_log=np.zeros((2, 3, 3), dtype=np.float64),
        initial=np.ones((2, 1), dtype=np.float64),
        minor=-1,
        bypass=None,
        confidence_ratio=None,
        label_ratio=None,
    )
    buf = batch0.fit_buffer(4)
    # Poison buffer with NaN before copying to prove batch1 writes 1.0 rather than leaving uninitialized memory.
    buf.confidence_ratio[:] = np.nan
    buf.label_ratio[:] = np.nan
    v0 = buf.copy_fit_slice(batch0, 0, 2)
    v1 = buf.copy_fit_slice(batch1, 2, 4)
    assert_allclose(v0.confidence_ratio, 0.75, rtol=RTOL, atol=ATOL)
    assert_allclose(v0.label_ratio, 0.5, rtol=RTOL, atol=ATOL)
    # Exact 1.0 by construction for missing ratio slices.
    assert_array_equal(v1.confidence_ratio, np.ones((2, 3), dtype=np.float64))
    assert_array_equal(v1.label_ratio, np.ones((2, 3), dtype=np.float64))
    assert_array_equal(buf.confidence_ratio[2:4], np.ones((2, 3), dtype=np.float64))
    assert_array_equal(buf.label_ratio[2:4], np.ones((2, 3), dtype=np.float64))
    assert_array_equal(buf.bypass[2:4], np.array([False, False]))


def test_bh01_02_het_gamma_table_deep_low_inv_no_lgamma_cancellation():
    """BH01-02 follow-through: read_operator._het_gamma_table avoids lgamma cancellation at dp > 2048 and tiny inv."""
    from haplotype_reconstruction.science.painting.read_operator import _het_gamma_table
    from haplotype_reconstruction.science.shared.yield_loss import betabinom_log_pq

    counts = np.array([[[1300, 1200]]], dtype=np.int32)
    seen = np.array([[True]], dtype=np.bool_)
    het_q = np.array([0.5], dtype=np.float64)
    apply_gamma = np.array([True], dtype=np.bool_)
    is_override = np.array([False], dtype=np.bool_)
    out = np.empty((1, 1), dtype=np.float64)
    inv = 2e-12
    _het_gamma_table(counts, seen, het_q, inv, apply_gamma, is_override, out)
    expected = np.exp(2500.0 * np.log(0.5) - betabinom_log_pq(1200, 1300, 0.5, 0.5, inv, 0.0, 0.0))
    # Tolerance well above ULP drift, well below the pre-fix ~1.2e-3 lgamma cancellation error (AGENTS.md §2.6).
    assert_allclose(out[0, 0], expected, rtol=RTOL, atol=ATOL)
    assert abs(out[0, 0] - 1.0) < 1e-6
