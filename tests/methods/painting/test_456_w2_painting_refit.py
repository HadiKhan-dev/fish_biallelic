"""v4.56 W2 regression, parity, symmetry, and K=30 scaling tests for painting, calibration, and refit.

Covers: F096, F098, F099, F105, F107, F108, F109, F110, F118, F119, F210, F211.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.painting import (
    contamination,
    fidelity,
    observation_fit,
    projected,
    read_factor,
    read_inputs,
    read_operator,
)
from haplotype_reconstruction.science.painting.parameters import MISREAD_STARTS
from haplotype_reconstruction.science.refit import refit as refit_mod
from haplotype_reconstruction.science.refit import yield_loss as refit_yl
from haplotype_reconstruction.science.shared import reads
from haplotype_reconstruction.stages.painting import compute
from tests.methods.painting import _builders as pb



def test_f211_projected_packed_scores_and_tight_headroom_exactness():
    """F211: exact float64 upper-triangle packed _Scores halves pilot RAM and preserves tight-headroom painting."""
    n_samples = 12
    data = pb.continuity_case(448, n_samples=n_samples)
    dosage = pb.mosaic_dosage(data.haplotypes, data.labels)
    rng = np.random.default_rng(456211)
    depth = np.clip(rng.poisson(4, size=dosage.shape), 1, 10)
    p = np.array([0.01, 0.5, 0.99])
    alt = rng.binomial(depth, p[dosage])
    counts = np.stack((depth - alt, alt), axis=2).astype(np.int32)
    gl = p ** alt[..., None] * (1.0 - p) ** ((depth - alt)[..., None])
    gl /= gl.sum(axis=2, keepdims=True)
    evidence = pb.evidence(gl, np.ones_like(alt, dtype=np.bool_), data.cohort)
    config = pb.config(read_classes=5, foreign_read_share=0.001, estimation_iterations=1)
    law = replace(reads.no_survival(config.read_state), status="fitted", carry_bp=30_000.0, loss=0.02)

    def make_builder():
        return read_inputs.ReadEmissionBuilder(
            pb.builder(data.cohort), counts, data.positions, law, np.full(n_samples, 0.01),
            np.full(n_samples, 4.0), data.cohort, 1, config.read_state,
            confidence_correlation=7 / 99, foreign_read_share=0.001, unit_batches=False,
        )

    dense_old = 8 * ((12 * 12 + 2) * 200 + 1) + 2 * 1000 + 2048
    assert projected.cache_row_bytes(1000, 12, 200) < 0.6 * dense_old

    raw_size = compute._size_read_batches
    recorded = []

    def run_painted(low: bool):
        def plan(builder, selected, states, bins, samples, requested, extra_strengths, budget, raw_headroom, **kw):
            if low:
                per = builder.sample_bytes(selected, states.n_states, bins.n_bins, extra_strengths) + compute._decoder_bytes(
                    states, bins.n_bins
                )
                fixed = (
                    samples * (8 * len(selected) + (64 + 6 * compute.PAIR_MASS_TOP) * bins.n_bins)
                    + len(selected) * (8 * states.n_states + 1)
                )
                triangle = 8 * samples * (states.n_states * (states.n_states + 1) // 2) * bins.n_bins
                raw_headroom = fixed + per + triangle - 1
            out = raw_size(builder, selected, states, bins, samples, requested, extra_strengths, budget, raw_headroom, **kw)
            if low:
                recorded.append((int(builder.cache_bytes), int(builder.reads.table_cache_bytes)))
            return out

        compute._size_read_batches = plan
        try:
            return compute.paint_chromosome(
                (data.panel,), evidence, config, pb.genetic_map(),
                batch_samples=2, reverse=False, emission_builder=make_builder(),
                site_correlation=3 / 99, confidence_correlation=7 / 99,
                copy_mass=0.01, robustness_epsilon=0.001,
            )
        finally:
            compute._size_read_batches = raw_size

    p_hi = run_painted(False)
    p_lo = run_painted(True)
    assert recorded and all(c > 0 and t > 0 for c, t in recorded)
    for s, t in zip(p_hi.components, p_lo.components, strict=True):
        for field in ("paths", "classes", "status", "published_status", "switch_counts", "pair_states"):
            assert_array_equal(getattr(s, field), getattr(t, field))
        for field in ("genotype_laws", "pair_masses"):
            assert_allclose(getattr(s, field), getattr(t, field), rtol=1e-6, atol=1e-7)


def test_f210_f105_streamed_lockstep_and_damped_arrowhead_newton_parity():
    """F210/F105: StreamedCells lockstep fit and forced fallback damped Newton match resident Cells exactly."""
    rng = np.random.default_rng(456210)
    n, s_sites = 32, 800
    d_true, e_true = 0.006, 0.02
    shards = []
    full_parts = []
    counts_tot = np.zeros(n, dtype=np.int64)
    for ci in range(3):
        depth = rng.poisson(4.0, size=(n, s_sites))
        q = rng.uniform(0.05, 0.95, size=(s_sites, 3))
        q /= q.sum(axis=1, keepdims=True)
        g_true = rng.integers(0, 3, size=(n, s_sites))
        g_paint = np.where(rng.random((n, s_sites)) < d_true, (g_true + 1) % 3, g_true)
        p_alt = np.array([e_true, 0.5, 1.0 - e_true])[g_true]
        k = rng.binomial(depth, p_alt)
        gl = np.empty((n, s_sites, 3), dtype=np.float64)
        for g, p in enumerate((e_true, 0.5, 1.0 - e_true)):
            gl[:, :, g] = k * math.log(p) + (depth - k) * math.log(1.0 - p)
        gl = np.exp(gl - gl.max(axis=2, keepdims=True))
        own = np.full((n, s_sites, 3), 0.0005)
        own[np.arange(n)[:, None], np.arange(s_sites)[None, :], g_paint] = 0.999
        other = np.broadcast_to(q[None], (n, s_sites, 3)).copy()
        obs = depth > 0
        cnt = obs.sum(axis=1).astype(np.int64)
        off = np.r_[0, np.cumsum(cnt)].astype(np.int64)
        coeffs = np.empty((int(off[-1]), 4), dtype=np.float64)
        pos = np.empty(int(off[-1]), dtype=np.int64)
        observation_fit._fit_coefficients(
            gl, np.ascontiguousarray(own[:, :, [0, 2]]), np.ascontiguousarray(other[:, :, [0, 2]]),
            obs, np.arange(s_sites, dtype=np.int64), np.arange(s_sites, dtype=np.int64) * 2000,
            off, coeffs, np.empty(0, np.int32), pos,
        )
        shards.append((coeffs, off, pos + ci * 1_000_000_000))
        counts_tot += cnt
    for i in range(n):
        for c, o, _ in shards:
            full_parts.append(c[o[i]:o[i + 1]])
    offsets_tot = np.r_[0, np.cumsum(counts_tot)].astype(np.int64)
    from haplotype_reconstruction.science.painting.parameters import SANDWICH_WINDOWS_BP

    fine_unit = int(SANDWICH_WINDOWS_BP[0])
    coarse_ratio = int(SANDWICH_WINDOWS_BP[-1]) // fine_unit
    shard_blocks = []
    block_offset = 0
    for ci, (c, o, p) in enumerate(shards):
        raw_p = p - ci * 1_000_000_000
        fb = (raw_p // fine_unit).astype(np.int32)
        slots = ((int(fb.max()) + 1 + coarse_ratio - 1) // coarse_ratio) * coarse_ratio
        shard_blocks.append((fb, slots, block_offset))
        block_offset += slots
    full_fb = []
    for i in range(n):
        for (c, o, _), (fb, _, boff) in zip(shards, shard_blocks, strict=True):
            full_fb.append(fb[o[i]:o[i + 1]] + boff)
    res_cells = observation_fit.Cells(
        np.ascontiguousarray(np.concatenate(full_parts)),
        offsets_tot,
        fine_blocks=np.concatenate(full_fb).astype(np.int32),
    )

    def load_coefficients(ci: int):
        c, o, _ = shards[ci]
        return c, o

    def load_blocks(ci: int):
        c, o, _ = shards[ci]
        fb, slots, _ = shard_blocks[ci]
        return c, o, fb, slots

    stream_cells = observation_fit.StreamedCells(
        offsets_tot, len(shards), load_coefficients, load_blocks,
    )

    fit_res = observation_fit.fit(res_cells, 0.01)
    fit_str = observation_fit.fit(stream_cells, 0.01)
    assert_allclose(fit_res["allele_misread"], fit_str["allele_misread"], rtol=1e-9, atol=1e-10)
    assert_allclose(fit_res["sample_rates"], fit_str["sample_rates"], rtol=1e-9, atol=1e-10)
    assert_allclose(fit_res["epsilon"], fit_str["epsilon"], rtol=1e-9, atol=1e-10)
    assert_allclose(fit_res["allele_misread_se"], fit_str["allele_misread_se"], rtol=1e-7, atol=1e-8)

    # F105: _fit_start converges with LM-damped O(N) arrowhead Newton (0 L-BFGS-B iterations);
    # polishing from a far perturbed start converges to the exact MLE without L-BFGS-B.
    obs_mask = counts_tot > 0
    theta_ref, info_ref = observation_fit._fit_start(res_cells, MISREAD_STARTS[0], obs_mask)
    assert info_ref["lbfgs_iterations"] == 0
    theta_perturbed = np.clip(theta_ref * 1.4 + 0.005, 1e-6, 0.35)
    theta_pol, _, newton_steps = observation_fit._polish(res_cells, theta_perturbed)
    assert_allclose(theta_pol, theta_ref, rtol=1e-8, atol=1e-9)
    assert newton_steps <= 25
    theta_fb, _, _ = observation_fit._lbfgs_fallback(res_cells, theta_perturbed, obs_mask, MISREAD_STARTS[0])
    assert_allclose(theta_fb, theta_ref, rtol=1e-8, atol=1e-9)


def test_f109_f108_f110_read_operator_and_factor_k30_parity():
    """F109/F108/F110: bounded segments (1024->1025), prefix trie at K=30, and dynamic het gamma (>2048)."""
    # F110: dynamic _het_gamma_table parity crossing depth 2048 -> 2049 -> 4096 + REF/ALT symmetry.
    depths = np.array([10, 500, 2048, 2049, 4096], dtype=np.int32)
    alts = np.array([4, 240, 1020, 1024, 2000], dtype=np.int32)
    refs = (depths - alts).astype(np.int32)
    c_fwd = np.stack([refs, alts], axis=1)[None, :, :]
    c_rev = np.stack([alts, refs], axis=1)[None, :, :]
    seen = np.ones((1, len(depths)), dtype=np.bool_)
    apply_g = np.ones(1, dtype=np.bool_)
    is_ov = np.zeros(len(depths), dtype=np.bool_)
    out_f = np.ones((1, len(depths)), dtype=np.float64)
    out_r = np.ones((1, len(depths)), dtype=np.float64)
    read_operator._het_gamma_table(c_fwd, seen, np.array([0.48]), 0.02, apply_g, is_ov, out_f)
    read_operator._het_gamma_table(c_rev, seen, np.array([0.52]), 0.02, apply_g, is_ov, out_r)
    assert_allclose(out_f, out_r, rtol=1e-9, atol=1e-10)

    # F108: hash-assisted _compute_pair_representatives parity vs naive brute-force grouping at K=30.
    rng = np.random.default_rng(456108)
    k, n_sites = 30, 128
    alt_f = rng.choice([0.01, 0.99], size=(k, n_sites)).astype(np.float64)
    left, right = np.triu_indices(k)
    left = left.astype(np.int64)
    right = right.astype(np.int64)
    n_pairs = len(left)
    starts = np.array([0, 64], dtype=np.int64)
    stops = np.array([64, 128], dtype=np.int64)
    out_rep = np.empty((n_pairs, 2), dtype=np.int64)
    out_swap = np.empty((n_pairs, 2), dtype=np.bool_)
    read_factor._compute_pair_representatives(alt_f, starts, stops, left, right, True, out_rep, out_swap)
    for b_i in range(2):
        s0, s1 = int(starts[b_i]), int(stops[b_i])
        for p_idx in range(n_pairs):
            r_idx = int(out_rep[p_idx, b_i])
            a1, b1 = int(left[p_idx]), int(right[p_idx])
            a2, b2 = int(left[r_idx]), int(right[r_idx])
            if out_swap[p_idx, b_i]:
                a2, b2 = b2, a2
            assert_allclose(alt_f[a1, s0:s1], alt_f[a2, s0:s1], rtol=1e-9, atol=1e-10)
            assert_allclose(alt_f[b1, s0:s1], alt_f[b2, s0:s1], rtol=1e-9, atol=1e-10)

    # F109: bin_matrices crossing 1024 -> 1025 sites/bin matches finite bounded-segment evaluation.
    c = 5
    for bin_len in (1024, 1025):
        n_s = bin_len
        obs = np.zeros((1, n_s), dtype=np.bool_)
        obs[0, ::100] = True
        composed = np.broadcast_to(np.eye(c, dtype=np.float64)[None, None], (n_s, 1, c, c)).copy()
        laws = np.full((n_s, 1, c), 1.0 / c, dtype=np.float64)
        clik = np.ones((n_s, 1, c, 3), dtype=np.float64)
        clik[obs[0], 0, :, 0] = 0.8
        clik[obs[0], 0, :, 1] = 0.5
        clik[obs[0], 0, :, 2] = 0.2
        gl = np.ones((1, n_s, 3), dtype=np.float64) / 3.0
        gl[0, obs[0]] = np.array([0.7, 0.2, 0.1])
        bg = np.full((n_s, 3), 1.0 / 3.0, dtype=np.float64)
        alt_rows = rng.uniform(0.05, 0.95, size=(6, n_s))
        cnts = np.zeros((1, n_s, 2), dtype=np.int32)
        cnts[0, obs[0], 0] = 2
        cnts[0, obs[0], 1] = 1
        parts = (composed, laws, clik)
        tape, init = read_operator.site_tape(
            parts, obs, alt_rows, gl, bg, 0.01,
            np.array([0], dtype=np.int64), np.array([n_s], dtype=np.int64),
            cnts, np.array([0.01]), np.array([0.0]), np.array([3.0]), np.array([False]),
        )
        weight = np.full((1, 1), 0.5, dtype=np.float64)
        mats, scales = read_operator.bin_matrices(tape, init, weight)
        assert mats.shape == (1, 21, 1, c, c)
        assert np.all(np.isfinite(mats)) and np.all(np.isfinite(scales))


def test_f096_checkpointed_fidelity_blocks_k30_and_symmetries():
    """F096: direct and sqrt(B)-checkpointed fidelity_blocks match generic chain_statistics and mirror symmetry."""
    rng = np.random.default_rng(456096)
    k = 30
    n_states = k + 1
    anchored = np.ones(n_states, dtype=np.bool_)
    anchored[-1] = False
    tracks = fidelity.track_states(anchored)
    capable = anchored.copy()

    def _sym_emissions(n_samples: int, n_bins: int) -> np.ndarray:
        raw = rng.normal(-1.5, 0.6, size=(n_samples, n_states, n_states, n_bins))
        sym = 0.5 * (raw + np.swapaxes(raw, 1, 2))
        return np.ascontiguousarray(sym.reshape(n_samples, n_states * n_states, n_bins), dtype=np.float64)

    # 1. Uncheckpointed direct_statistics (B = 180) vs generic _chain_kernel(checkpoint_stride=1) + mirror symmetry.
    n_samples, n_bins = 2, 180
    em = _sym_emissions(n_samples, n_bins)
    morgans = np.full(n_bins - 1, 0.002, dtype=np.float64)
    edge_bp = np.full(n_bins - 1, 2000.0, dtype=np.float64)
    model = fidelity.model_for(morgans, n_states, 1.0, 0.01, 0.01, 0.05, edge_bp=edge_bp, mass=0.02)
    eligible = np.ones(n_samples, dtype=np.bool_)

    st_res = fidelity.chain_statistics(
        em, tracks, capable, model.transition, model.fidelity, model.share, eligible, model.destination,
        checkpoint_stride=1,
    )
    st_dir = fidelity.chain_statistics(
        em, tracks, capable, model.transition, model.fidelity, model.share, eligible, model.destination,
        checkpoint_stride=None,
    )
    for idx in range(10):
        assert_allclose(st_dir[idx], st_res[idx], rtol=1e-9, atol=1e-10)

    # Chromosome-mirror reversal invariance of total log-likelihood (index 9) and reversed label-change counts (index 0).
    model_rev = fidelity.model_for(
        np.ascontiguousarray(morgans[::-1]), n_states, 1.0, 0.01, 0.01, 0.05,
        edge_bp=np.ascontiguousarray(edge_bp[::-1]), mass=0.02,
    )
    st_rev = fidelity.chain_statistics(
        np.ascontiguousarray(em[:, :, ::-1]),
        tracks, capable, model_rev.transition, model_rev.fidelity, model_rev.share,
        eligible, model_rev.destination, checkpoint_stride=None,
    )
    assert_allclose(st_rev[9], st_dir[9], rtol=1e-9, atol=1e-10)
    assert_allclose(st_rev[0][:, ::-1], st_dir[0], rtol=1e-9, atol=1e-10)

    # 2. Checkpointed fidelity_blocks._sample (B = 1200 at K = 30 -> 35.7 MiB > 32 MiB threshold -> use_ckpt = True).
    b_long = 1200
    em_long = _sym_emissions(1, b_long)
    m_long = np.full(b_long - 1, 0.002, dtype=np.float64)
    bp_long = np.full(b_long - 1, 2000.0, dtype=np.float64)
    mod_long = fidelity.model_for(m_long, n_states, 1.0, 0.01, 0.01, 0.05, edge_bp=bp_long, mass=0.02)
    el_one = np.ones(1, dtype=np.bool_)
    st_long_ref = fidelity.chain_statistics(
        em_long, tracks, capable, mod_long.transition, mod_long.fidelity, mod_long.share, el_one, mod_long.destination,
        checkpoint_stride=1,
    )
    st_long_ckpt = fidelity.chain_statistics(
        em_long, tracks, capable, mod_long.transition, mod_long.fidelity, mod_long.share, el_one, mod_long.destination,
        checkpoint_stride=None,
    )
    for idx in range(10):
        assert_allclose(st_long_ckpt[idx], st_long_ref[idx], rtol=1e-9, atol=1e-10)


def test_f098_f099_contamination_newton_and_donor_block_parity():
    """F098/F099: 2D/3D Newton fit_population matches REF/ALT swap symmetry; tiled donor_cell_block is exact."""
    rng = np.random.default_rng(456098)
    n_sites = 30_000
    bins = rng.integers(0, contamination.Q_BINS, size=n_sites, dtype=np.int64)
    depth = np.full(n_sites, 4.0, dtype=np.float64)
    q = bins / (contamination.Q_BINS - 1)
    g_true = rng.integers(0, 3, size=n_sites)
    p_own = np.array([0.006, 0.5, 0.994])[g_true]
    alt = rng.binomial(4, 0.90 * p_own + 0.10 * q).astype(np.float64)
    law = np.zeros((n_sites, 3), dtype=np.float64)
    law[np.arange(n_sites), g_true] = 0.6
    law[np.arange(n_sites), (g_true + 1) % 3] = 0.4
    soft = contamination.SoftSites(bins, alt, depth, law)
    soft_sw = contamination.SoftSites((contamination.Q_BINS - 1) - bins, depth - alt, depth, law[:, ::-1].copy())
    zeros = np.zeros((3, contamination.Q_BINS), dtype=np.float64)

    fit_f = contamination.fit_population(zeros, zeros, 0.5, soft)
    fit_r = contamination.fit_population(zeros, zeros, 0.5, soft_sw)
    assert 0.05 < fit_f.alpha < 0.15
    assert_allclose(fit_f.alpha, fit_r.alpha, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_f.error, fit_r.error, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_f.log_likelihood, fit_r.log_likelihood, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_f.log_likelihood_null, fit_r.log_likelihood_null, rtol=1e-9, atol=1e-10)
    assert_allclose(fit_f.zero_alpha_support, fit_r.zero_alpha_support, rtol=1e-8, atol=1e-9)

    f_rows, d_rows, s_len = 5, 18, 2500
    a_r = rng.poisson(2, size=(f_rows, s_len)).astype(np.float64)
    d_r = a_r + rng.poisson(2, size=(f_rows, s_len)).astype(np.float64)
    r_laws = rng.uniform(0.0, 1.0, size=(f_rows, s_len, 3)).astype(np.float32)
    r_laws /= r_laws.sum(axis=2, keepdims=True)
    d_laws = rng.uniform(0.0, 1.0, size=(d_rows, s_len, 3)).astype(np.float32)
    d_laws /= d_laws.sum(axis=2, keepdims=True)
    ac_got, rc_got = contamination.donor_cell_block(a_r, d_r, r_laws, d_laws, donor_block=7)
    ac_ref = np.einsum("fs,fsg,dsh->fdgh", a_r, r_laws.astype(np.float64), d_laws.astype(np.float64))
    rc_ref = np.einsum("fs,fsg,dsh->fdgh", d_r - a_r, r_laws.astype(np.float64), d_laws.astype(np.float64))
    assert_allclose(ac_got, ac_ref, rtol=1e-9, atol=1e-10)
    assert_allclose(rc_got, rc_ref, rtol=1e-9, atol=1e-10)


def test_f119_f118_refit_class_priors_and_yield_loss_k30_parity():
    """F119/F118: analytic Newton class_priors & same-read unique-rho prefix tables match reference & symmetries."""
    # F119: class_priors across boundary and interior histogram regimes.
    n_bins = 200
    h_int = np.zeros((3, n_bins), dtype=np.float64)
    h_int[0, 50:150] = 5.0
    h_int[1, 60:140] = 12.0
    h_int[2, 50:150] = 5.0
    h_bnd = np.zeros((3, n_bins), dtype=np.float64)
    h_bnd[0, 20:110] = 40.0
    h_bnd[1, 95:105] = 1.0
    h_bnd[2, 90:180] = 40.0
    for hist in (h_int, h_bnd):
        pr_f = refit_mod.class_priors(hist)
        pr_r = refit_mod.class_priors(hist[[0, 2, 1], :].copy())
        assert np.all(np.isfinite(pr_f.penalty[1:]))
        assert_allclose(pr_f.penalty[1:], pr_r.penalty[1:][::-1], rtol=1e-9, atol=1e-10)

    # F118: refit_yield_loss with K=30 founders, Beta-Binomial, and unique-rho prefix tables + REF/ALT symmetry.
    rng = np.random.default_rng(456118)
    k, n_samp, m_sites = 30, 80, 32
    alleles = rng.integers(0, 2, size=(k, m_sites), dtype=np.int8)
    kept = np.ones(m_sites, dtype=np.bool_)
    labels = np.stack(
        [rng.integers(0, k, size=(n_samp, m_sites)), rng.integers(0, k, size=(n_samp, m_sites))],
        axis=1,
    ).astype(np.int32)
    pair_mass = np.ones((n_samp, m_sites), dtype=np.float64)
    depth = np.clip(rng.poisson(10, size=(n_samp, m_sites)), 1, 20).astype(np.int32)
    dos = alleles[labels[:, 0, :], np.arange(m_sites)[None, :]] + alleles[labels[:, 1, :], np.arange(m_sites)[None, :]]
    alt = rng.binomial(depth, np.array([0.01, 0.5, 0.99])[dos]).astype(np.int32)
    ref = (depth - alt).astype(np.int32)
    counts = np.stack([ref, alt], axis=2).astype(np.int32)
    obs = depth > 0
    site_idx = np.arange(m_sites, dtype=np.int64)
    coh = np.full((n_samp, m_sites, 3), 1.0 / 3.0, dtype=np.float64)
    rho = np.clip(rng.choice([0.6, 0.85, 1.0], size=(k, m_sites)), 0.1, 1.0)
    err = np.full(n_samp, 0.01, dtype=np.float64)
    het = np.full(n_samp, 0.5, dtype=np.float64)

    rel_f, inf_f = refit_yl.refit_yield_loss(
        alleles, alleles, kept, labels, pair_mass, obs, counts, site_idx, coh,
        site_idx, rho, err, het, 0.05, 0.01, 0.0, 2,
    )
    rel_r, inf_r = refit_yl.refit_yield_loss(
        (1 - alleles).astype(np.int8), (1 - alleles).astype(np.int8), kept, labels, pair_mass, obs,
        counts[..., ::-1].copy(), site_idx, coh[:, :, ::-1].copy(),
        site_idx, rho, err, 1.0 - het, 0.05, 0.01, 0.0, 2,
    )
    assert_array_equal(rel_f, np.where(rel_r >= 0, 1 - rel_r, rel_r))
    assert_array_equal(inf_f, np.where(inf_r >= 0, 1 - inf_r, inf_r))


def test_w2_review_read_operator_trie_overflow_and_zero_times_inf_guard():
    """HIGH-1: _apply_segment_trie avoids 0.0*exp(>710)=NaN and normalizes m_cur on trie overflow."""
    width = 2
    n_steps = 4
    named = 12
    first, second = np.triu_indices(named)
    first = np.ascontiguousarray(first, dtype=np.int64)
    second = np.ascontiguousarray(second, dtype=np.int64)
    n_rep = len(first)  # 78 -> cap_nodes = 26 -> triggers trie overflow when steps branch
    rep_pairs = np.arange(n_rep, dtype=np.int64)
    rng = np.random.default_rng(4561081)
    codes = rng.integers(0, 3, size=(n_steps, named), dtype=np.int64)
    obs_sites = np.arange(n_steps, dtype=np.int64)
    # Diagonal transitions with huge inter-state gauge spread: state 0 shrinks by 1e-100/step, state 1 grows by 1e100/step.
    t_comp = np.zeros((n_steps, width, width), dtype=np.float64)
    for k_i in range(n_steps):
        t_comp[k_i, 0, 0] = 1e-100
        t_comp[k_i, 1, 1] = 1e100
    factors = np.ones((1, n_steps, read_operator.ALLELE_FACTOR_ROWS, width), dtype=np.float64)
    for k_i in range(n_steps):
        for rw in range(read_operator.ALLELE_FACTOR_ROWS):
            factors[0, k_i, rw, 0] = 0.5 + 0.02 * rw
            factors[0, k_i, rw, 1] = 0.4 + 0.03 * rw
    bin_factors = np.empty((0, 0, 0), dtype=np.float64)
    # cur_all has inactive state m_i=1 for r_idx=0 (0.0) while g_cur[u, 1] - g_cur[u, 0] >> 710.
    cur_all = np.zeros((n_rep, width, width), dtype=np.float64)
    cur_all[:, 0, 0] = 1.0
    cur_all[:, 1, 1] = 1.0
    gauge_all = np.zeros((n_rep, width), dtype=np.float64)

    read_operator._apply_segment_trie(
        n_steps, obs_sites, t_comp, factors, 0, bin_factors, False, 1.0,
        codes, first, second, named, rep_pairs, n_rep, width, cur_all, gauge_all, False, True,
    )
    assert np.all(np.isfinite(cur_all))
    assert np.all(np.isfinite(gauge_all))
    # Verify exact log-values against analytical diagonal product per pair.
    for ri in range(n_rep):
        p = int(rep_pairs[ri])
        x, y = int(first[p]), int(second[p])
        log_d0 = 0.0
        log_d1 = 0.0
        for k_i in range(n_steps):
            fc = int(codes[k_i, x])
            rw = (
                read_operator.ALLELE_FACTOR_ROWS - 1
                if (x == y and x < named and fc == 2)
                else 4 * fc + int(codes[k_i, y])
            )
            log_d0 += math.log(1e-100 * factors[0, k_i, rw, 0])
            log_d1 += math.log(1e100 * factors[0, k_i, rw, 1])
        assert_allclose(cur_all[ri, 0, 0], 1.0, rtol=1e-9, atol=1e-10)
        assert_allclose(cur_all[ri, 1, 1], 1.0, rtol=1e-9, atol=1e-10)
        assert_allclose(cur_all[ri, 1, 0], 0.0, rtol=1e-9, atol=1e-10)
        assert_allclose(cur_all[ri, 0, 1], 0.0, rtol=1e-9, atol=1e-10)
        assert_allclose(gauge_all[ri, 0], log_d0, rtol=1e-9, atol=1e-10)
        assert_allclose(gauge_all[ri, 1], log_d1, rtol=1e-9, atol=1e-10)


def test_w2_review_contamination_boundary_unlock_and_large_scale_convergence():
    """HIGH-2 & HIGH-3: 3D null unlocks boundary coordinates; 2D/3D Newton converges at whole-genome |ll| ~ 1e7."""
    # HIGH-2: null_ll_derivs_3d must produce nonzero inward gradient when p[g] sits at _PROBABILITY_FLOOR / 1 - floor.
    bins = np.array([10, 128, 240], dtype=np.int64)
    alt = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    depth = np.array([4.0, 4.0, 4.0], dtype=np.float64)
    law = np.array([[0.7, 0.3, 0.0], [0.2, 0.6, 0.2], [0.0, 0.3, 0.7]], dtype=np.float64)
    soft_b = contamination.SoftSites(bins, alt, depth, law)
    pf = contamination._PROBABILITY_FLOOR
    _, g_bnd, _ = soft_b.null_ll_derivs_3d(np.array([pf, 0.5, 1.0 - pf], dtype=np.float64))
    assert g_bnd[0] > 0.0, "3D boundary coordinate at floor locked with zero gradient"
    assert g_bnd[2] < 0.0, "3D boundary coordinate at ceiling locked with zero gradient"

    # HIGH-3: whole-genome scale (|cur_v| ~ 5e6) with a low-count genotype where raw pg_norm <= 1e-8*|cur_v|
    # previously exited Newton early and left non-zero error in zero_alpha_support.
    rng = np.random.default_rng(4560983)
    alt_cells = np.zeros((3, contamination.Q_BINS), dtype=np.float64)
    ref_cells = np.zeros((3, contamination.Q_BINS), dtype=np.float64)
    q = contamination.Q_CENTRES
    # Large depth in genotypes 0 & 2 (~2e6 reads each -> |ll| ~ 5e6), tiny depth in genotype 1 (~50 reads).
    p_true = np.clip(0.92 * np.array([[0.005], [0.52], [0.995]]) + 0.08 * q[None, :], 1e-9, 1.0 - 1e-9)
    dep0 = np.full(contamination.Q_BINS, 20_000.0)
    dep1 = np.full(contamination.Q_BINS, 0.2)
    alt_cells[0] = dep0 * p_true[0]
    ref_cells[0] = dep0 * (1.0 - p_true[0])
    alt_cells[1] = dep1 * p_true[1]
    ref_cells[1] = dep1 * (1.0 - p_true[1])
    alt_cells[2] = dep0 * p_true[2]
    ref_cells[2] = dep0 * (1.0 - p_true[2])
    n_soft = 4000
    s_bins = rng.integers(0, contamination.Q_BINS, size=n_soft, dtype=np.int64)
    s_dep = np.full(n_soft, 6.0, dtype=np.float64)
    s_g = rng.choice([0, 1, 2], size=n_soft, p=[0.48, 0.04, 0.48])
    s_p = np.clip(0.92 * np.array([0.005, 0.52, 0.995])[s_g] + 0.08 * q[s_bins], 1e-9, 1.0 - 1e-9)
    s_alt = rng.binomial(6, s_p).astype(np.float64)
    s_law = np.full((n_soft, 3), 0.15, dtype=np.float64)
    s_law[np.arange(n_soft), s_g] = 0.70
    soft_big = contamination.SoftSites(s_bins, s_alt, s_dep, s_law)
    fit_big = contamination.fit_population(alt_cells, ref_cells, 0.5, soft_big)
    assert abs(fit_big.log_likelihood) > 1e5
    # Verify exact 3D reference by running pure EM from the same soft sites & cells.
    c_alt = alt_cells.sum(axis=1)
    c_ref = ref_cells.sum(axis=1)
    p_em = np.clip(contamination.own_probabilities(fit_big.error, 0.5), pf, 1.0 - pf)
    for _ in range(300):
        v_em, sa, sr = soft_big.null_posterior(p_em)
        ref_em = float((c_alt * np.log(p_em) + c_ref * np.log1p(-p_em)).sum()) + v_em
        tot_a = c_alt + sa
        tot_d = tot_a + c_ref + sr
        p_next = np.clip(tot_a / np.maximum(tot_d, 1.0), pf, 1.0 - pf)
        if np.max(np.abs(p_next - p_em)) < 1e-13:
            p_em = p_next
            break
        p_em = p_next
    v_em, _, _ = soft_big.null_posterior(p_em)
    ref_em = float((c_alt * np.log(p_em) + c_ref * np.log1p(-p_em)).sum()) + v_em
    expected_sup = max(0.0, 2.0 * (fit_big.log_likelihood - ref_em))
    assert_allclose(fit_big.zero_alpha_support, expected_sup, rtol=1e-7, atol=1e-6)


def test_w2_review_observation_fit_common_epsilon_bounds_and_projected_ro_cache():
    """M2 & L4: _common_epsilon_and_info detects RATE_FLOOR/RATE_LIMIT near bounds; _SYM_INDEX_CACHE is read-only."""
    # L4: _SYM_INDEX_CACHE arrays are read-only.
    upper_flat, expand_flat = projected._sym_pair_indices(8)
    assert not upper_flat.flags.writeable
    assert not expand_flat.flags.writeable

    # M2: construct cells whose concave common-epsilon MLE sits strictly at RATE_FLOOR (background < a)
    # and strictly at RATE_LIMIT (background > a), and start initial_eps within 1*RATE_FLOOR of the bound.
    coeffs_lo = np.tile(np.array([[0.9, 0.0, 0.0, 0.1]], dtype=np.float64), (20, 1))
    coeffs_hi = np.tile(np.array([[0.1, 0.0, 0.0, 0.9]], dtype=np.float64), (20, 1))
    offsets = np.array([0, 10, 20], dtype=np.int64)
    cells_lo = observation_fit.Cells(coeffs_lo, offsets)
    cells_hi = observation_fit.Cells(coeffs_hi, offsets)

    eps_lo, diag_lo, cross_lo = observation_fit._common_epsilon_and_info(
        cells_lo, 0.01, initial_eps=1.5 * observation_fit.RATE_FLOOR
    )
    assert eps_lo == observation_fit.RATE_FLOOR
    _, ref_diag_lo, ref_cross_lo = observation_fit._common_information(cells_lo, 0.01, observation_fit.RATE_FLOOR)
    assert_allclose(diag_lo, ref_diag_lo, rtol=1e-9, atol=1e-10)
    assert_allclose(cross_lo, ref_cross_lo, rtol=1e-9, atol=1e-10)

    eps_hi, diag_hi, cross_hi = observation_fit._common_epsilon_and_info(
        cells_hi, 0.01, initial_eps=observation_fit.RATE_LIMIT - 0.5 * observation_fit.RATE_FLOOR
    )
    assert eps_hi == observation_fit.RATE_LIMIT
    _, ref_diag_hi, ref_cross_hi = observation_fit._common_information(cells_hi, 0.01, observation_fit.RATE_LIMIT)
    assert_allclose(diag_hi, ref_diag_hi, rtol=1e-9, atol=1e-10)
    assert_allclose(cross_hi, ref_cross_hi, rtol=1e-9, atol=1e-10)


def test_w2_r2_high1_common_epsilon_near_floor_and_high_eps_crawl():
    """R2-HIGH-1: _common_epsilon_and_info & fit() avoid premature RATE_FLOOR exit and 40-iter doubling crawl."""
    from scipy.optimize import brentq

    def _brentq_ref(cells, d: float) -> float:
        def slope(x: float) -> float:
            return observation_fit._common_information(cells, d, x)[0]

        if slope(observation_fit.RATE_FLOOR) >= 0.0:
            return float(observation_fit.RATE_FLOOR)
        if slope(observation_fit.RATE_LIMIT) <= 0.0:
            return float(observation_fit.RATE_LIMIT)
        return float(brentq(slope, observation_fit.RATE_FLOOR, observation_fit.RATE_LIMIT, xtol=1e-15))

    # 1. Direct _common_epsilon_and_info near RATE_FLOOR (1a_tiny_1e3_clean & 1a_med_2e6_clean).
    for n_clean, init_eps in ((1000, 1.0000000001e-12), (200_000, 1.0000001e-12)):
        coeffs = np.vstack([
            np.tile(np.array([[0.99, 0.0, 0.0, 0.01]]), (n_clean, 1)),
            np.array([[0.0, 0.0, 0.0, 1.0]]),
        ])
        cells = observation_fit.Cells(
            np.ascontiguousarray(coeffs, dtype=np.float64),
            np.array([0, n_clean, n_clean + 1], dtype=np.int64),
        )
        eps, diag, cross = observation_fit._common_epsilon_and_info(cells, 0.01, initial_eps=init_eps)
        ref_eps = _brentq_ref(cells, 0.01)
        assert_allclose(eps, ref_eps, rtol=1e-9, atol=1e-10)
        assert_allclose(eps / ref_eps, 1.0, rtol=1e-9, atol=1e-10)
        _, ref_diag, ref_cross = observation_fit._common_information(cells, 0.01, eps)
        assert_allclose(diag, ref_diag, rtol=1e-9, atol=1e-10)
        assert_allclose(cross, ref_cross, rtol=1e-9, atol=1e-10)

    # 2. Pure public-API observation_fit.fit(cells, 0.01): median(theta) = 1.5e-12, true common MLE ~ 0.4849.
    samples = []
    for _ in range(5):
        samples.append(np.column_stack([np.ones(500), np.zeros(500), np.zeros(500), np.zeros(500)]))
    k_b, target_med = 100, 1.5e-12
    a0 = (1.0 / (k_b + 1) - target_med) / (1.0 - target_med)
    samples.append(np.column_stack([
        np.r_[np.ones(k_b), a0], np.zeros(k_b + 1), np.zeros(k_b + 1), np.r_[np.zeros(k_b), 1.0],
    ]))
    for _ in range(5):
        samples.append(np.column_stack([
            np.r_[np.ones(500), np.zeros(960)], np.zeros(1460), np.zeros(1460), np.r_[np.zeros(500), np.ones(960)],
        ]))
    offs = np.r_[0, np.cumsum([len(s) for s in samples])].astype(np.int64)
    c_all = np.ascontiguousarray(np.vstack(samples), dtype=np.float64)
    cells_crawl = observation_fit.Cells(c_all, offs, positions=np.arange(len(c_all), dtype=np.int64) * 100)
    res = observation_fit.fit(cells_crawl, 0.01)
    ref_crawl = _brentq_ref(cells_crawl, res["allele_misread"])
    assert not res["epsilon_at_bound"]
    assert_allclose(res["epsilon"], ref_crawl, rtol=1e-9, atol=1e-10)

    # 3. Pure public-API common_epsilon(cells, 0.0) on multi-scale outliers targeting ~ 0.44.
    as_ms = np.concatenate([
        np.ones(10_000),
        np.zeros(1),
        np.full(2, 1e-10),
        np.full(5, 1e-9),
        np.full(15, 1e-8),
        np.full(40, 1e-7),
        np.full(100, 1e-6),
        np.full(300, 1e-5),
        np.full(900, 1e-4),
        np.full(2500, 1e-3),
        np.full(4200, 1e-2),
    ])
    bs_ms = np.r_[np.zeros(10_000), np.ones(len(as_ms) - 10_000)]
    c_ms = np.ascontiguousarray(np.column_stack([as_ms, np.zeros(len(as_ms)), np.zeros(len(as_ms)), bs_ms]))
    cells_ms = observation_fit.Cells(c_ms, np.array([0, len(c_ms)], dtype=np.int64))
    ce_ms = observation_fit.common_epsilon(cells_ms, 0.0)
    assert_allclose(ce_ms, _brentq_ref(cells_ms, 0.0), rtol=1e-9, atol=1e-10)


def test_w2_r2_med1_refit_class_priors_convex_precision_parity():
    """R2-MED-1: refit.class_priors matches 100-iteration bisection on convex-decreasing tiny-floor histograms."""
    nb = 4001
    offsets = np.arange(nb, dtype=np.float64) - 0.5 * (nb - 1)
    offsets -= 0.5 * np.sign(offsets)
    centres = offsets * refit_mod.GAIN_BIN_WIDTH
    info_mask = centres != 0.0

    def _bisect_reference(hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cells = hist.sum(axis=1)
        floor = 0.5 / max(int(cells.sum()), refit_mod.MINIMUM_CLASS_CELLS)
        groups = [[i] for i in range(1, hist.shape[0])]
        group_info = []
        for group in groups:
            row = hist[group].sum(axis=0).astype(np.float64)
            row[~info_mask] = 0.0
            group_info.append(row)
        coef = np.full(hist.shape[0], np.nan)
        pen = np.full(hist.shape[0], np.inf)
        for number, group in enumerate(groups):
            own = group_info[number]
            nb_w = np.zeros_like(own)
            for other in range(len(groups)):
                if other != number:
                    nb_w += math.exp(-abs(number - other)) * group_info[other]
            n_nb = float(nb_w.sum())
            counts = (
                own + (refit_mod._EB_NEIGHBOR_CELLS / (refit_mod._EB_NEIGHBOR_CELLS + n_nb)) * nb_w
                if n_nb > 0.0
                else own
            )
            used = counts > 0.0
            c_val = floor
            if used.any():
                gains, weights = centres[used], counts[used]
                beta_neg = refit_mod._EB_CONSERVATIVE_NEG
                if refit_mod._prior_score(floor, gains, weights, beta_neg) <= 0.0:
                    c_val = floor
                elif refit_mod._prior_score(0.5, gains, weights, beta_neg) >= 0.0:
                    c_val = 0.5
                else:
                    lo, hi = floor, 0.5
                    for _ in range(100):
                        mid = 0.5 * (lo + hi)
                        if refit_mod._prior_score(mid, gains, weights, beta_neg) > 0.0:
                            lo = mid
                        else:
                            hi = mid
                    c_val = 0.5 * (lo + hi)
            for index in group:
                coef[index] = c_val
                pen[index] = math.log((1.0 - c_val) / c_val)
        return coef, pen

    specs = [
        (10**12, [(4000, 1)], [(0, 10**8)]),
        (10**12, [(4000, 1), (2600, 50), (2100, 5000)], [(0, 10**7)]),
        (10**13, [(4000, 1), (2400, 20), (2020, 10**4)], [(0, 10**9)]),
    ]
    for n_neut, pos_bins, neg_bins in specs:
        h = np.zeros((3, nb), dtype=np.int64)
        h[:, nb // 2] = n_neut
        for b_idx, cnt in pos_bins:
            h[1, b_idx] = cnt
            h[2, b_idx] = cnt * 3
        for b_idx, cnt in neg_bins:
            h[1, b_idx] = cnt
            h[2, b_idx] = max(1, cnt // 3)
        pr = refit_mod.class_priors(h)
        ref_coef, ref_pen = _bisect_reference(h)
        # Dimensionless ratio and log-odds penalty both check relative coefficient precision against rtol >= 1e-9.
        assert_allclose(pr.coefficient[1:] / ref_coef[1:], 1.0, rtol=1e-9, atol=1e-10)
        assert_allclose(pr.penalty[1:], ref_pen[1:], rtol=1e-9, atol=1e-10)


def test_w2_r2_low1_fidelity_nonuniform_guard_and_empty_masses_shape():
    """R2-LOW-1: safe_geometry rejects non-uniform destination/transition; want_masses=False preserves empty shapes."""
    from haplotype_reconstruction.science.painting import fidelity_blocks
    from haplotype_reconstruction.science.painting.transitions import reset_probabilities, track_transition

    rng = np.random.default_rng(4560962)
    k, n_samples, n_bins = 4, 3, 20
    n_states = k + 1
    anchored = np.ones(n_states, dtype=np.bool_)
    anchored[-1] = False
    tracks = fidelity.track_states(anchored)
    raw = rng.normal(-1.5, 0.5, size=(n_samples, n_states, n_states, n_bins))
    sym = np.ascontiguousarray(
        (0.5 * (raw + np.swapaxes(raw, 1, 2))).reshape(n_samples, n_states * n_states, n_bins), dtype=np.float64
    )
    elig = np.array([True, False, True], dtype=np.bool_)
    morgans = np.full(n_bins - 1, 0.002, dtype=np.float64)
    edge_bp = np.full(n_bins - 1, 2000.0, dtype=np.float64)
    mod = fidelity.model_for(morgans, n_states, 1.0, 0.01, 0.01, 0.05, edge_bp=edge_bp, mass=0.02)

    # 1. Empty masses shape parity on want_masses=False (both slice_major=False and slice_major=True).
    assert fidelity_blocks.safe_geometry(mod.transition, mod.fidelity, mod.share, mod.destination)
    for slice_major, expected_shape in (
        (False, (0, 0, n_bins)),
        (True, (0, 0, n_states * n_states, n_bins)),
    ):
        st_dir = fidelity.chain_statistics(
            sym, tracks, anchored, mod.transition, mod.fidelity, mod.share, elig, mod.destination,
            stays=True, slice_major=slice_major, checkpoint_stride=None,
        )
        st_ref = fidelity.chain_statistics(
            sym, tracks, anchored, mod.transition, mod.fidelity, mod.share, elig, mod.destination,
            stays=True, slice_major=slice_major, checkpoint_stride=1,
        )
        assert st_dir[10].shape == expected_shape
        assert st_dir[10].shape == st_ref[10].shape

    # 2. Non-uniform destination rejected by safe_geometry and routed to generic _chain_kernel with exact parity.
    dest_nu = np.array([0.45, 0.25, 0.15, 0.10, 0.05], dtype=np.float64)
    tr_nu = track_transition(reset_probabilities(morgans, 1.0), dest_nu)
    assert not fidelity_blocks.safe_geometry(tr_nu, mod.fidelity, mod.share, dest_nu)
    st_nu_auto = fidelity.chain_statistics(
        sym, tracks, anchored, tr_nu, mod.fidelity, mod.share, elig, dest_nu, stays=True, checkpoint_stride=None,
    )
    st_nu_ref = fidelity.chain_statistics(
        sym, tracks, anchored, tr_nu, mod.fidelity, mod.share, elig, dest_nu, stays=True, checkpoint_stride=1,
    )
    for idx in (*range(10), 11, 12):
        assert_allclose(st_nu_auto[idx], st_nu_ref[idx], rtol=1e-9, atol=1e-10)

    # 3. Uniform destination paired with non-uniform transition also rejected by safe_geometry.
    tr_skew = mod.transition.copy()
    tr_skew[3, 0, 1] *= 0.99
    assert not fidelity_blocks.safe_geometry(tr_skew, mod.fidelity, mod.share, mod.destination)
    st_sk_auto = fidelity.chain_statistics(
        sym, tracks, anchored, tr_skew, mod.fidelity, mod.share, elig, mod.destination, stays=True, checkpoint_stride=None,
    )
    st_sk_ref = fidelity.chain_statistics(
        sym, tracks, anchored, tr_skew, mod.fidelity, mod.share, elig, mod.destination, stays=True, checkpoint_stride=1,
    )
    for idx in (*range(10), 11, 12):
        assert_allclose(st_sk_auto[idx], st_sk_ref[idx], rtol=1e-9, atol=1e-10)


def test_w2_painting_refit_kernel_overloads_declared():
    """All modified painting/refit @kernel declarations specify cache=True and explicit overloads."""
    watched = {
        "haplotype_reconstruction.science.painting.contamination",
        "haplotype_reconstruction.science.painting.fidelity",
        "haplotype_reconstruction.science.painting.fidelity_blocks",
        "haplotype_reconstruction.science.painting.observation_fit",
        "haplotype_reconstruction.science.painting.read_factor",
        "haplotype_reconstruction.science.painting.read_operator",
        "haplotype_reconstruction.science.refit.refit",
        "haplotype_reconstruction.science.refit.yield_loss",
    }
    for decl in declarations():
        if decl.module not in watched:
            continue
        assert decl.cache is True, f"{decl.module}.{decl.function} missing cache=True"
        assert len(decl.overloads) == len(set(decl.overloads)), f"{decl.module}.{decl.function} duplicate overloads"
        declared = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            assert sig in declared, f"Undeclared overload {decl.module}.{decl.function}: {sig}"
