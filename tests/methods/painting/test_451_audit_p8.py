"""Regression tests for v4.51.0 Fresh-Eyes Audit items P8-01, P8-04, P8-09, P8-10, and P8-11 (painting)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from haplotype_reconstruction.science.painting import (
    calibration,
    emissions,
    fidelity,
    hmm_core,
    pilot,
    read_chain,
    read_factor,
    read_operator,
)
from haplotype_reconstruction.science.painting.projected import ProjectedBuilder
from haplotype_reconstruction.science.painting.read_inputs import ReadEmissionBuilder
from haplotype_reconstruction.science.shared.reads import no_survival
from tests.methods.painting import _builders as pb

# AGENTS.md §2.6: well above float64 ULP/last-bit drift and far below any meaningful scale.
RTOL, ATOL = 1e-9, 1e-10


def _small_read_builder(*, foreign_share: float = 0.0, n_samples: int = 6):
    rng = np.random.default_rng(45180)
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
        label_correlation=0.35,
        foreign_read_share=foreign_share,
    )
    sites = np.arange(n_sites, dtype=np.int64)
    bin_starts = np.array([0, 4, 8], dtype=np.int64)
    bin_stops = np.array([4, 8, 12], dtype=np.int64)
    return builder, gl, observed, sites, alt_prob, bg, bin_starts, bin_stops, config


def test_p8_01_deep_biased_sites_never_overflow_or_nan_in_read_operator():
    """P8-01: deep biased homozygote (g1 == 0, gamma ~ 1e304) and deep biased het (g1 == 1) produce finite factors."""
    # Site 0: deep biased hom-ALT (alt=2000, ref=0, q=0.35) -> gamma ~ 1e304, g1 == 0.0.
    # Site 1: deep biased het (alt=2000, ref=1500, q=0.20) -> gamma ~ 1e304, g1 == 1.0.
    # Site 2: ordinary site (alt=5, ref=5, q=0.45) -> exact unscaled parity.
    counts = np.array([[[0.0, 2000.0], [1500.0, 2000.0], [5.0, 5.0]]], dtype=np.float64)
    seen = np.ones((1, 3), dtype=np.bool_)
    het_q = np.array([0.35], dtype=np.float64)
    apply_g = np.array([True], dtype=np.bool_)
    gamma_site = read_operator.het_gamma_table(counts, seen, het_q, 0.0, apply_g)
    # Force gamma[0, 1] to exp(700) to stress g1 == 1.0 with huge gamma and kappa ~ 1e5.
    gamma_site[0, 1] = math.exp(700.0)
    assert gamma_site[0, 0] > 1e300

    law = np.broadcast_to(np.array([[[0.99999, 1e-5, 0.0]]], dtype=np.float64), (3, 1, 3)).copy()
    class_lik = np.zeros((1, 3, 4, 3), dtype=np.float64)
    class_lik[0, :, :, 0] = [1e-10, 1e-10, 1e-10, 1.0]
    class_lik[0, :, 1, 1] = 1.0  # kappa[1, 1] ~ 1e5 -> previously overflowed to +inf * 0.0 = NaN
    class_lik[0, :, 2, 1] = 1.0
    class_lik[0, :, 0, 1] = 1e-10
    class_lik[0, :, 3, 1] = 1.0
    gl = np.array([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.01, 0.98, 0.01]]], dtype=np.float64)
    cohort = np.full((1, 3), 0.25, dtype=np.float64)
    alt = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]], dtype=np.float64)
    codes = read_operator._compact_codes(alt)
    first, second = np.triu_indices(len(alt))
    err = np.array([0.01], dtype=np.float64)
    loss = np.array([0.05], dtype=np.float64)
    byp = np.array([False], dtype=np.bool_)
    miss = np.zeros(3, dtype=np.float64)

    out = np.empty((1, 3, read_operator.ALLELE_FACTOR_ROWS, 3), dtype=np.float64)
    read_operator._site_factors(
        class_lik, law, seen, alt, gl, cohort, 0.01, codes, first, second, counts, err, loss, byp, out,
        0.0, miss, 0.0, gamma_site,
    )
    assert np.all(np.isfinite(out))

    kappa_own = np.empty((1, 3, 4, 3), dtype=np.float64)
    r_ref = np.empty((1, 3, 4), dtype=np.float64)
    r_alt = np.empty((1, 3, 4), dtype=np.float64)
    read_operator._build_site_tables_coherent(
        class_lik, law, seen, counts, err, np.full((1, 3), 0.05), byp, gl, miss, 0.0, 0.0,
        gamma_site, kappa_own, r_ref, r_alt, np.empty(0, np.int64), np.empty((0, 0, 2)),
    )
    assert np.all(np.isfinite(kappa_own))
    assert np.all(np.isfinite(r_ref))
    assert np.all(np.isfinite(r_alt))
    assert np.all(np.isfinite(kappa_own[0, 0, 1] * gl[0, 0, 1]))
    # Ordinary site 2 keeps exact gamma scaling without capping.
    mean1 = float(np.dot(law[2, 0], class_lik[0, 2, 1]))
    assert_allclose(kappa_own[0, 2, 1], (class_lik[0, 2, 1] / mean1) * gamma_site[0, 2], rtol=RTOL, atol=ATOL)


def test_p8_04_parallel_read_de_and_single_window_design_per_batch(monkeypatch):
    """P8-04: _window_read_de_symmetric runs parallel over samples, and ReadEmissionBuilder / ProjectedBuilder
    compute WindowDesign once per batch across multiple strengths."""
    assert emissions._window_read_de_symmetric.targetoptions.get("parallel") is True

    # Reversal symmetry and exact dense-pair parity for parallel _window_read_de_symmetric.
    rng = np.random.default_rng(45104)
    positions = np.sort(rng.integers(1, 50_000, size=40, dtype=np.int64))
    informative = rng.random((8, 40)) > 0.25
    starts = np.array([0, 10, 20, 30], dtype=np.int64)
    stops = np.array([10, 20, 30, 40], dtype=np.int64)
    w_idx = np.array([0, 0, 1, 1], dtype=np.int64)
    carry = np.array([0.0, 500.0, 2_000.0, 10_000.0, 0.0, 1_500.0, 5_000.0, 30_000.0])
    de_fwd = emissions.window_read_de_symmetric(positions, informative, starts, stops, w_idx, carry)
    pos_rev = positions[-1] - positions[::-1]
    de_rev = emissions.window_read_de_symmetric(pos_rev, informative[:, ::-1].copy(), starts, stops, w_idx, carry)
    assert_allclose(de_fwd, de_rev[:, ::-1], rtol=RTOL, atol=ATOL)

    # ReadEmissionBuilder.__call__ with 3 distinct strengths invokes window_design ONCE, not 3x.
    builder, gl, observed, sites, alt_prob, bg, starts_b, stops_b, config = _small_read_builder(
        foreign_share=0.0, n_samples=6
    )
    calls = []
    orig_wd = emissions.window_design

    def spy_wd(*args, **kwargs):
        calls.append(1)
        return orig_wd(*args, **kwargs)

    monkeypatch.setattr("haplotype_reconstruction.science.painting.read_inputs.window_design", spy_wd)
    em, _, inf = builder(
        gl, observed, sites, slice(0, 6), alt_prob, bg, starts_b, stops_b, config,
        robustness_epsilon=0.01, site_correlation=0.05,
    )
    assert len(calls) == 1
    assert em.confidence_ratio is not None and em.label_ratio is not None
    # Exact parity against direct read_design_effect for each strength.
    w_b = np.arange(len(starts_b), dtype=np.int64)
    cb = builder._sample_carry_bp(np.arange(6, dtype=np.int64))
    de_path = emissions.read_design_effect(builder.positions[sites], inf, starts_b, stops_b, w_b, 0.05, cb)
    de_conf = emissions.read_design_effect(builder.positions[sites], inf, starts_b, stops_b, w_b, 0.2, cb)
    de_lbl = emissions.read_design_effect(builder.positions[sites], inf, starts_b, stops_b, w_b, 0.35, cb)
    assert_allclose(em.confidence_ratio, de_path / de_conf, rtol=RTOL, atol=ATOL)
    assert_allclose(em.label_ratio, de_path / de_lbl, rtol=RTOL, atol=ATOL)

    # ProjectedBuilder.batch_design reuses the last batch's WindowDesign and drops it on clear().
    proj = ProjectedBuilder(builder, pb.genetic_map(), copy_mass=0.01, path_correlation=0.05)
    proj.cache_bytes = 64 << 20
    _, _, inf_p = proj(
        gl, observed, sites, slice(0, 6), alt_prob, bg, starts_b, stops_b, config,
        robustness_epsilon=0.01, site_correlation=0.05,
    )
    hit = proj.batch_design(0, 6, sites, starts_b, stops_b, w_b, inf_p)
    assert hit is not None
    assert_allclose(hit.divisor(0.2), de_conf, rtol=RTOL, atol=ATOL)
    # Wrong informative mask or clear() misses safely.
    bad_inf = inf_p.copy()
    bad_inf.setflags(write=True)
    bad_inf[0, 0] = not bad_inf[0, 0]
    assert proj.batch_design(0, 6, sites, starts_b, stops_b, w_b, bad_inf) is None
    proj.clear()
    assert proj.batch_design(0, 6, sites, starts_b, stops_b, w_b, inf_p) is None


def test_p8_09_divisor_unit_refits_model_when_label_continuity_accepted(monkeypatch):
    """P8-09: calibration._divisor_unit refits ChainModel on the relabelled panel when continuity.accepted is True."""
    data = pb.continuity_case(45109, n_samples=16)
    dosage = pb.mosaic_dosage(data.haplotypes, data.labels)
    p = np.array([0.01, 0.5, 0.99])
    alt = np.random.default_rng(45109).binomial(6, p[dosage])
    gl = p ** alt[..., None] * (1.0 - p) ** (6 - alt[..., None])
    gl /= gl.sum(axis=2, keepdims=True)
    evidence = pb.evidence(gl, np.ones_like(alt, bool), data.cohort)
    cfg = pb.config(
        reference_grid=True,
        calibration_folds=2,
        divisor_grid=(1.0,),
        estimation_iterations=2,
    )
    fit_panels = []
    orig_cm = calibration.component_model

    def spy_cm(panel, *args, **kwargs):
        fit_panels.append(panel)
        return orig_cm(panel, *args, **kwargs)

    accepted_flags = []
    orig_relabel = calibration.relabel_component

    def spy_relabel(*args, **kwargs):
        painted, cont = orig_relabel(*args, **kwargs)
        accepted_flags.append(bool(cont.accepted))
        return painted, cont

    monkeypatch.setattr(calibration, "component_model", spy_cm)
    monkeypatch.setattr(calibration, "relabel_component", spy_relabel)

    calibration.divisor_unit(
        (data.panel,), evidence, cfg, pb.genetic_map(), 0.01, fold=0, divisor=1.0,
        batch_samples=8, reverse=False, emission_builder=pb.builder(data.cohort), copy_mass=pb.COPY_MASS,
    )
    assert accepted_flags == [True]
    # Must fit twice: once on the initial panel and once on the accepted relabelled panel.
    assert len(fit_panels) == 2
    assert not np.array_equal(fit_panels[0].inference, fit_panels[1].inference)


def test_p8_10_read_emit_fwd_underflow_and_pilot_nonfinite_guards():
    """P8-10: _read_emit_fwd log-domain fallback and pilot _transport/_filter_sample subnormal & -inf guards."""
    # 1. _read_emit_fwd: high-emission tiny-mass state vs lower-emission normal-mass state.
    capable = np.array([0, 0, 0], dtype=np.int64)
    tracks = fidelity.track_states(capable)
    n_labels, n_bins = 3, 2
    dest = np.array([0.3, 0.3, 0.4], dtype=np.float64)
    trans = np.zeros((n_bins - 1, 2, n_labels), dtype=np.float64)
    trans[:, 0, :] = 0.8
    trans[:, 1, :] = 0.2
    fid = fidelity.fidelity_table(np.array([100.0]), 0.04, 1e-4)
    raw = np.zeros((1, n_labels * n_labels, n_bins), dtype=np.float64)
    # Pair (0, 0) has +745 nats emission at bin 1, while pair (1, 1) has 0.0; read matrix scales (0, 0) by tiny subnormal.
    raw[0, 0, 1] = 745.0
    raw[0, 4, 1] = 0.0
    perm = read_factor.swap_classes(0)
    width = len(perm)
    n_u = n_labels * (n_labels + 1) // 2
    pair_u, pair_swap = read_chain.track_pair_maps(tracks.labels, tracks.emission, n_labels)
    read_mat = np.broadcast_to(np.eye(width, dtype=np.float32), (1, n_u, n_bins, width, width)).copy()
    # Set read_mat at u=0 (pair (0,0)), bin 1 to tiny float32 subnormal so dst_row * exp(0) is subnormal (< 1e-250 if scaled)
    # and test an exact scale == 0.0 / subnormal case via _read_emit_fwd directly.
    n = len(tracks.labels)
    n_pairs = n * n
    em_idx = np.arange(n_pairs, dtype=np.int64)
    pre = np.zeros((n_pairs, width), dtype=np.float64)
    pre[0, 0] = 1e-320  # log ~ -736.8; + 745 -> +8.2
    pre[4, 0] = 1.0     # log = 0.0; + 0 -> 0.0 (exp(-745) underflows to 0 without log-domain fallback!)
    dst = np.zeros((n_pairs, width), dtype=np.float64)
    logs = np.empty(n_pairs, dtype=np.float64)
    work = np.empty((4, width), dtype=np.float64)
    init = fidelity.initial_log(tracks, capable, 0.04, dest)
    init_row = np.full(width, 1.0 / width, dtype=np.float64)
    read_log = np.zeros((1, n_u, n_bins), dtype=np.float64)
    term = hmm_core._read_emit_fwd.py_func(
        raw, em_idx, read_mat, read_log, pair_u, pair_swap, perm,
        init, init_row, pre, dst, logs, work, 0, 1, n, width, False, False,
    )
    assert math.isfinite(term)
    expected_ll = np.logaddexp(math.log(1e-320) + 745.0, 0.0)
    assert_allclose(term, expected_ll, rtol=RTOL, atol=ATOL)
    assert_allclose(dst.sum(), 1.0, rtol=RTOL, atol=ATOL)
    assert dst[4, 0] > 0.0  # pair (1, 1) was NOT lost to underflow!

    # 2. pilot._transport: subnormal positive `new` must not produce inf or NaN via 1.0 / new.
    first = np.array([0, 0, 1], dtype=np.int64)
    second = np.array([0, 1, 1], dtype=np.int64)
    prior = np.array([0.5, 0.5], dtype=np.float64)
    swap = read_factor.swap_classes(0)
    weights = np.array([1e-320, 0.0, 0.0], dtype=np.float64)
    own = np.full((3, width), 1.0 / width, dtype=np.float64)
    donor = np.array([[0.0, 0.25], [0.1, 0.1], [0.2, 0.0]], dtype=np.float64)
    cond = np.full((3, width), 1.0 / width, dtype=np.float64)
    rows_ws = np.empty((2, 2 * width + 2 + 1), dtype=np.float64)
    total_ws = np.empty(2 * width + 2 + 1, dtype=np.float64)
    pilot._transport(first, second, prior, 0.1, swap, weights, own, donor, cond, rows_ws, total_ws)
    assert np.all(np.isfinite(weights))
    assert np.all(np.isfinite(own))
    assert np.all(np.isfinite(donor))
    assert np.all(np.isfinite(cond))

    # 3. pilot.coherent_likelihood: all -inf bin emissions in `raw` must not poison subsequent bins with NaN.
    builder, gl, observed, sites, alt_prob, bg, starts_b, stops_b, config = _small_read_builder(
        foreign_share=0.01, n_samples=2
    )
    rows = np.array([0, 1], dtype=np.int64)
    alt_rows = np.vstack((alt_prob, bg[None, :]))
    tape, initial, _ = builder._build_coherent_tape(
        rows, sites, gl[:2], observed[:2], alt_rows, 0.01, starts_b, stops_b,
    )
    raw_bad = np.full((2, len(alt_rows) ** 2, len(starts_b)), -np.inf, dtype=np.float64)
    inv_de = np.ones((2, len(starts_b)), dtype=np.float64)
    prior_d = np.full(len(alt_rows), 1.0 / len(alt_rows), dtype=np.float64)
    resets = np.full(len(starts_b) - 1, 0.05, dtype=np.float64)
    scales = pilot.coherent_likelihood(tape, initial, raw_bad, inv_de, prior_d, resets)
    assert np.all(np.isfinite(scales))


def test_p8_11_read_chain_stride_guard_and_projected_trial_cache():
    """P8-11: _read_chain_kernel guards checkpoint_stride >= n_bins; ProjectedBuilder does not retain path_only trials."""
    # 1. _read_chain_kernel with checkpoint_stride >= n_bins matches stride=1 exactly.
    capable = np.array([1, 0], dtype=np.int64)
    tracks = fidelity.track_states(capable)
    n_labels, n_bins = 2, 5
    rng = np.random.default_rng(45111)
    raw = rng.normal(0.0, 0.5, size=(2, n_labels * n_labels, n_bins))
    # Symmetrize off-diagonals
    raw[:, 2, :] = raw[:, 1, :]
    perm = read_factor.swap_classes(0)
    width = len(perm)
    n_u = n_labels * (n_labels + 1) // 2
    pair_u, pair_swap = read_chain.track_pair_maps(tracks.labels, tracks.emission, n_labels)
    read_mat = np.broadcast_to(np.eye(width, dtype=np.float32), (2, n_u, n_bins, width, width)).copy()
    read_log = np.zeros((2, n_u, n_bins), dtype=np.float64)
    read_init = np.full((2, width), 1.0 / width, dtype=np.float64)
    dest = np.array([0.6, 0.4], dtype=np.float64)
    init = fidelity.initial_log(tracks, capable, 0.04, dest)
    trans = np.zeros((n_bins - 1, 2, n_labels), dtype=np.float64)
    trans[:, 0, :] = 0.85
    trans[:, 1, :] = 0.15
    fid = fidelity.fidelity_table(np.full(n_bins - 1, 100.0), 0.04, 1e-4)
    elig = np.ones(2, dtype=np.bool_)
    base_res = read_chain.read_chain_kernel(
        raw, read_mat, read_log, pair_u, pair_swap, perm, read_init,
        tracks.labels, tracks.fidelity, tracks.error_of, capable, init, trans, fid, 0.04,
        elig, True, False, False, True, need_stats=True, checkpoint_stride=1,
    )
    big_stride_res = read_chain.read_chain_kernel(
        raw, read_mat, read_log, pair_u, pair_swap, perm, read_init,
        tracks.labels, tracks.fidelity, tracks.error_of, capable, init, trans, fid, 0.04,
        elig, True, False, False, True, need_stats=True, checkpoint_stride=100,
    )
    assert_allclose(big_stride_res[9], base_res[9], rtol=RTOL, atol=ATOL)
    assert_allclose(big_stride_res[10], base_res[10], rtol=RTOL, atol=ATOL)

    # 2. ProjectedBuilder._cache skips caching one-shot path_only=True rejected trials while still hitting cached base.
    builder, gl, observed, sites, alt_prob, bg, starts_b, stops_b, config = _small_read_builder(
        foreign_share=0.01, n_samples=4
    )
    proj = ProjectedBuilder(builder, pb.genetic_map(), copy_mass=0.01, path_correlation=0.05)
    proj.cache_bytes = 64 << 20
    # Populate baseline panel (path_only=False)
    base_raw, _, _ = proj(
        gl, observed, sites, slice(0, 4), alt_prob, bg, starts_b, stops_b, config,
        robustness_epsilon=0.01, site_correlation=0.05, path_only=False,
    )
    assert len(proj._cache) == 1
    used_before = proj.used_bytes
    # Baseline path_only=True hits cache without growing used_bytes.
    hit_raw, _, _ = proj(
        gl, observed, sites, slice(0, 4), alt_prob, bg, starts_b, stops_b, config,
        robustness_epsilon=0.01, site_correlation=0.05, path_only=True,
    )
    assert_allclose(hit_raw, base_raw, rtol=RTOL, atol=ATOL)
    assert len(proj._cache) == 1 and proj.used_bytes == used_before
    # Rejected trial panels (path_only=True with modified alt_prob) do NOT pollute _cache or used_bytes.
    for k in range(3):
        trial_alt = np.clip(alt_prob + 0.05 * (k + 1), 0.05, 0.95)
        trial_raw, _, _ = proj(
            gl, observed, sites, slice(0, 4), trial_alt, bg, starts_b, stops_b, config,
            robustness_epsilon=0.01, site_correlation=0.05, path_only=True,
        )
        assert trial_raw.shape == base_raw.shape
        assert len(proj._cache) == 1
        assert proj.used_bytes == used_before
