"""Regression tests for v4.51.0 science/refit fixes (BH05-01, BH05-02, BH05-05)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.contracts.painting import PaintingBins, PaintingStates
from haplotype_reconstruction.science.refit import miss as miss_mod
from haplotype_reconstruction.science.refit import weights as weights_mod
from haplotype_reconstruction.science.refit import yield_loss as refit_yl

# AGENTS 2.6: well above float64 ULP/last-bit drift and far below any meaningful scale.
RTOL, ATOL = 1e-9, 1e-10


def test_bh05_01_iter_posterior_carriers_non_contiguous_and_gapped_bins():
    """BH05-01: non-contiguous PaintingBins (leading/interior/trailing gaps + empty bin) skip gaps and preserve divisors."""
    rng = np.random.default_rng(45101)
    n_samples, n_sel, n_classes = 3, 12, 3
    named = rng.integers(0, 2, size=(n_classes, n_sel)).astype(np.int8)
    positions = np.arange(1, n_sel + 1, dtype=np.int64) * 100
    states = PaintingStates(
        site_indices=np.arange(n_sel, dtype=np.int64),
        positions=positions,
        named_alleles=named,
        classes=tuple((k,) for k in range(n_classes)),
        background_frequency=np.full(n_sel, 0.5),
    )
    # Non-contiguous bins: leading gap [0, 2), bin 0=[2, 5), interior gap [5, 7), empty bin 1=[7, 7),
    # bin 2=[7, 10), trailing gap [10, 12).
    starts = np.array([2, 7, 7], dtype=np.int64)
    stops = np.array([5, 7, 10], dtype=np.int64)
    edges = np.array([300, 600, 800, 1100], dtype=np.int64)
    window_index = np.array([0, 0, 1], dtype=np.int64)
    bins = PaintingBins(starts=starts, stops=stops, centers=np.array([400.0, 800.0, 900.0]), edges=edges,
                        window_index=window_index)
    n_bins = bins.n_bins

    # Two stored pairs per bin summing to 1.0
    paths = np.zeros((n_samples, 2, n_bins), dtype=np.int64)
    paths[:, 0, :] = 0
    paths[:, 1, :] = 1
    pair_states = np.zeros((n_samples, n_bins, 2, 2), dtype=np.uint8)
    pair_states[:, :, 0, :] = (0, 1)
    pair_states[:, :, 1, :] = (0, 2)
    pair_masses = np.zeros((n_samples, n_bins, 2), dtype=np.float32)
    pair_masses[:, :, 0] = 0.8
    pair_masses[:, :, 1] = 0.2

    gl = rng.dirichlet(np.ones(3) * 0.4, size=(n_samples, n_sel))
    observed = np.ones((n_samples, n_sel), dtype=np.bool_)
    cohort = np.full((n_samples, n_sel, 2), 0.25, dtype=np.float64)

    panel = SimpleNamespace(positions=positions, site_indices=lambda: np.arange(n_sel, dtype=np.int64))
    component = SimpleNamespace(
        states=states,
        bins=bins,
        panel=panel,
        labels=paths,
        paths=paths,
        pair_states=pair_states,
        pair_masses=pair_masses,
        eligible=np.ones(n_samples, dtype=np.bool_),
        transitions=SimpleNamespace(site_correlation=0.3),
    )
    painting = SimpleNamespace(
        components=(component,),
        parameters=SimpleNamespace(read_classes=1, emission_log_floor=-30.0),
        robustness_epsilon=0.01,
        allele_misread=0.0,
    )
    evidence = SimpleNamespace(
        observed=observed,
        founder_view=lambda: SimpleNamespace(likelihoods=gl),
    )

    def _collect(chunk_bytes):
        streams = miss_mod.iter_posterior_carriers(painting, evidence, cohort, chunk_bytes=chunk_bytes)
        assert len(streams) == 1
        f_out = np.full((n_samples, n_sel), -9, dtype=np.int64)
        s_out = np.full((n_samples, n_sel), -9, dtype=np.int64)
        w_out = np.full((n_samples, n_sel), -9.0, dtype=np.float64)
        for s0, s1, f_ch, s_ch, w_ch in streams[0].iter_chunks():
            f_out[:, s0:s1] = f_ch
            s_out[:, s0:s1] = s_ch
            w_out[:, s0:s1] = w_ch
        return f_out, s_out, w_out

    f_full, s_full, w_full = _collect(chunk_bytes=1 << 20)
    f_chunked, s_chunked, w_chunked = _collect(chunk_bytes=1)
    assert_array_equal(f_full, f_chunked)
    assert_array_equal(s_full, s_chunked)
    assert_allclose(w_full, w_chunked, rtol=RTOL, atol=ATOL)

    # Gap sites [0, 1, 5, 6, 10, 11] must be cleanly skipped (-1 labels, 0.0 weight).
    gaps = [0, 1, 5, 6, 10, 11]
    assert np.all(f_full[:, gaps] == -1)
    assert np.all(s_full[:, gaps] == -1)
    assert np.all(w_full[:, gaps] == 0.0)

    # Binned sites [2, 3, 4, 7, 8, 9] must match direct carrier_masses with exact gapped divisors.
    ref_masses = weights_mod.carrier_masses(painting, component, panel, gl, observed, np.arange(n_sel), cohort)
    binned = [2, 3, 4, 7, 8, 9]
    assert np.all(f_full[:, binned] == 0)
    assert np.all(s_full[:, binned] == 1)
    assert_allclose(w_full[:, binned], ref_masses[:, binned, 0], rtol=RTOL, atol=ATOL)


def test_bh05_02_estimate_component_yields_zero_half_bp_colocated_markers():
    """BH05-02: half_bp <= 0 sets n_win = 1 even when multiple markers share one bp position."""
    n_samples, n_founders, m = 24, 3, 8
    # 4 sites colocated at bp 1000 vs 4 distinct bp positions, identical per-site counts!
    pos_coloc = np.array([500, 600, 1000, 1000, 1000, 1000, 2000, 3000], dtype=np.int64)
    pos_sep = np.array([500, 600, 1000, 1100, 1200, 1300, 2000, 3000], dtype=np.int64)

    x0 = np.zeros((n_samples, 1), dtype=np.int64)
    x1 = np.zeros((n_samples, 1), dtype=np.int64)
    # 8 samples per diploid founder pair (0,1), (0,2), (1,2)
    pairs = [(0, 1)] * 8 + [(0, 2)] * 8 + [(1, 2)] * 8
    for n, (a, b) in enumerate(pairs):
        x0[n, 0] = a
        x1[n, 0] = b

    counts = np.zeros((n_samples, m, 2), dtype=np.int32)
    # Baseline intact sites (0, 1, 6, 7): depth 20 per sample.
    counts[:, [0, 1, 6, 7], 0] = 20
    # Target sites (2, 3, 4, 5): founder 0 has copy gain (depth 60 vs 20) -> exercises win_rel_dp cap.
    for n in range(n_samples):
        dp_val = 40 if (x0[n, 0] == 0 or x1[n, 0] == 0) else 20
        counts[n, 2:6, 0] = dp_val

    site_indices = np.arange(m, dtype=np.int64)
    bin_edges = np.array([0, 10_000], dtype=np.int64)
    excluded = np.zeros(n_samples, dtype=np.bool_)
    mu = np.ones(n_samples, dtype=np.float64)
    site_dp = counts.sum(axis=(0, 2), dtype=np.int64)
    denom = float(n_samples)

    res_coloc = refit_yl.estimate_component_yields(
        counts, site_indices, pos_coloc, x0, x1, bin_edges, excluded, n_founders, mu, site_dp, denom,
        windows_bp=(0,), f_alpha=0.05, gain_f_alpha=0.05,
    )
    res_sep = refit_yl.estimate_component_yields(
        counts, site_indices, pos_sep, x0, x1, bin_edges, excluded, n_founders, mu, site_dp, denom,
        windows_bp=(0,), f_alpha=0.05, gain_f_alpha=0.05,
    )
    assert len(res_coloc.gain_sites) > 0
    assert_array_equal(res_coloc.gain_sites, res_sep.gain_sites)
    assert_allclose(res_coloc.gain_rho, res_sep.gain_rho, rtol=RTOL, atol=ATOL)
    assert_array_equal(res_coloc.active_sites, res_sep.active_sites)
    assert_allclose(res_coloc.rho_loss, res_sep.rho_loss, rtol=RTOL, atol=ATOL)


def test_bh05_05_refit_design_effects_empty_and_gapped_bins():
    """BH05-05: design_effects handles empty leading/middle/trailing bins and explicit bin_stops without error."""
    mixed = np.tile(np.array([0.95, 0.04, 0.01], dtype=np.float64), (2, 6, 1))
    observed = np.ones((2, 6), dtype=np.bool_)
    observed[1, 1] = False

    # Empty leading [0,0), bin [0,3), empty middle [3,3), bin [3,6), empty trailing [6,6).
    starts = np.array([0, 0, 3, 3, 6], dtype=np.int64)
    stops = np.array([0, 3, 3, 6, 6], dtype=np.int64)
    w_idx = np.arange(len(starts), dtype=np.int64)
    corr = 0.2

    de_implicit = weights_mod.design_effects(mixed, observed, starts, corr, w_idx)
    de_explicit = weights_mod.design_effects(mixed, observed, starts, corr, w_idx, bin_stops=stops)
    assert_allclose(de_implicit, de_explicit, rtol=RTOL, atol=ATOL)
    # Empty bins have count 0 -> design effect 1.0; sample 0 has counts [0, 3, 0, 3, 0], sample 1 [0, 2, 0, 3, 0].
    expected = np.array([
        [1.0, 1.0 + 2 * corr, 1.0, 1.0 + 2 * corr, 1.0],
        [1.0, 1.0 + 1 * corr, 1.0, 1.0 + 2 * corr, 1.0],
    ])
    assert_allclose(de_explicit, expected, rtol=RTOL, atol=ATOL)

    # Gapped bins [0, 2) and [4, 6) exclude sites 2 and 3.
    de_gap = weights_mod.design_effects(
        mixed, observed, np.array([0, 4], dtype=np.int64), corr, np.array([0, 1], dtype=np.int64),
        bin_stops=np.array([2, 6], dtype=np.int64),
    )
    assert_allclose(
        de_gap,
        np.array([[1.0 + 1 * corr, 1.0 + 1 * corr], [1.0, 1.0 + 1 * corr]]),
        rtol=RTOL,
        atol=ATOL,
    )
