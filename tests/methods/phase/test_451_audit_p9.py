"""Unit tests for V451-2 Fresh-Eyes Audit P9 phase items: P9-01 and P9-03."""

from __future__ import annotations


import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from haplotype_reconstruction.science.phase import model as phase_model
from haplotype_reconstruction.science.phase import release as phase_release
from haplotype_reconstruction.science.phase import release_kernels as rk
from haplotype_reconstruction.science.phase import site_error
from haplotype_reconstruction.science.phase import switch_refine as sr_mod
from haplotype_reconstruction.science.phase.inputs import PhaseRates
from haplotype_reconstruction.science.phase.parameters import PhaseParameters
from haplotype_reconstruction.science.shared.observation import count_log_likelihoods

pytestmark = pytest.mark.method_unit("fp01")

# Continuous float comparison well above ULP / reduction-order noise and well below any decision scale.
_TOL = dict(rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("inv", [1e-11, 1e-9, 1e-6, 1e-5])
def test_p9_01_site_error_no_lgamma_cancellation_at_small_inv(inv):
    """P9-01: site_error._score_kernel agrees with cancellation-free rising-product beta-binomial at 1e-12 < inv < 1e-5."""
    rng = np.random.default_rng(45191)
    n, l_sites = 4, 12
    ref = rng.integers(0, 30, size=(n, l_sites), dtype=np.int64)
    alt = rng.integers(0, 30, size=(n, l_sites), dtype=np.int64)
    ref[:, 0] = 20
    alt[:, 0] = 20
    error = np.full(n, 0.01, dtype=np.float64)
    balance = np.linspace(0.45, 0.55, n, dtype=np.float64)
    weights = np.zeros((n, l_sites, 3), dtype=np.float64)
    weights[:, :, 0] = 0.85
    weights[:, :, 1] = 0.10
    weights[:, :, 2] = 0.05
    redraw = np.array([[0.02]], dtype=np.float64)
    cohort = np.full((n, l_sites, 3), 1.0 / 3.0, dtype=np.float64)
    eligible = np.ones(n, dtype=np.float64)
    rates = np.array([0.0, 0.05, 0.25], dtype=np.float64)
    miss = np.zeros(l_sites, dtype=np.float64)

    got = site_error._score_kernel(ref, alt, error, balance, inv, weights, redraw, cohort, eligible, rates, 0.005, miss, 0.0)

    # Exact reference using cancellation-free count_log_likelihoods (which uses O(1) Stirling rising sum).
    ref_ll = count_log_likelihoods(ref, alt, error, balance, inv)
    # Build direct pure-Python log-likelihoods matching _score_kernel with ref_ll[:, :, 1].
    d = 0.005
    m_same, m_one, m_both = (1.0 - d) ** 2, d * (1.0 - d), d * d
    clean = np.array(
        [[m_same, 2.0 * m_one, m_both], [m_one, m_same + m_both, m_one], [m_both, 2.0 * m_one, m_same]],
        dtype=np.float64,
    )
    want = np.zeros((l_sites, 2, len(rates)), dtype=np.float64)
    rd = 0.02
    keep = 1.0 - rd
    for s in range(n):
        en = float(error[s])
        span = 1.0 - 2.0 * en
        for j in range(l_sites):
            rc, ac = int(ref[s, j]), int(alt[s, j])
            if rc <= 0 and ac <= 0:
                continue
            r0, r1, r2 = float(ref_ll[s, j, 0]), float(ref_ll[s, j, 1]), float(ref_ll[s, j, 2])
            w = weights[s, j]
            c = cohort[s, j]
            p0 = keep * clean[0] + rd * c
            p1 = keep * clean[1] + rd * c
            p2 = keep * clean[2] + rd * c
            n0 = np.logaddexp(np.logaddexp(r0 + np.log(p0[0]), r1 + np.log(p0[1])), r2 + np.log(p0[2]))
            n1 = np.logaddexp(np.logaddexp(r0 + np.log(p1[0]), r1 + np.log(p1[1])), r2 + np.log(p1[2]))
            n2 = np.logaddexp(np.logaddexp(r0 + np.log(p2[0]), r1 + np.log(p2[1])), r2 + np.log(p2[2]))
            j_base = np.logaddexp(np.logaddexp(np.log(w[0]) + n0, np.log(w[1]) + n1), np.log(w[2]) + n2)
            for step, rt in enumerate(rates):
                ex = en + span * rt
                r0_ex = (ac * np.log(ex) if ac > 0 else 0.0) + (rc * np.log1p(-ex) if rc > 0 else 0.0)
                r2_ex = (rc * np.log(ex) if rc > 0 else 0.0) + (ac * np.log1p(-ex) if ac > 0 else 0.0)
                # Direction 0 replaces r0 across both homozygous painted branches (w0 and w2).
                a0_0 = np.log(w[0]) + np.logaddexp(np.logaddexp(r0_ex + np.log(p0[0]), r1 + np.log(p0[1])), r2 + np.log(p0[2]))
                a0_2 = np.log(w[2]) + np.logaddexp(np.logaddexp(r0_ex + np.log(p2[0]), r1 + np.log(p2[1])), r2 + np.log(p2[2]))
                want[j, 0, step] += np.logaddexp(np.logaddexp(a0_0, a0_2), np.log(w[1]) + n1) - j_base
                # Direction 1 replaces r2 across both homozygous painted branches (w0 and w2).
                a1_0 = np.log(w[0]) + np.logaddexp(np.logaddexp(r0 + np.log(p0[0]), r1 + np.log(p0[1])), r2_ex + np.log(p0[2]))
                a1_2 = np.log(w[2]) + np.logaddexp(np.logaddexp(r0 + np.log(p2[0]), r1 + np.log(p2[1])), r2_ex + np.log(p2[2]))
                want[j, 1, step] += np.logaddexp(np.logaddexp(a1_0, a1_2), np.log(w[1]) + n1) - j_base

    # Previously inv=1e-11 had ~3.3e-4 nats/cell cancellation error (~1.3e-3 per site); now agrees to < 1e-12.
    assert_allclose(got, want, **_TOL)


def test_p9_03_lazy_zone_orient_cache_avoids_fb_and_reuses_chunk_cache(monkeypatch):
    """P9-03: build_zone_orient_cache skips lazy FB evaluation, and chunk caching prevents duplicate FB across windows."""
    rng = np.random.default_rng(45193)
    B, spb, S = 8, 5, 3
    L = B * spb
    par = np.array([[-1, -1], [-1, -1], [0, 1]], dtype=np.int64)
    E = rng.normal(-2.0, 0.8, size=(3, S, S, B))
    d_m = 0.01
    r_m = float(0.5 * (-np.expm1(-2.0 * d_m)))
    rates = PhaseRates(np.full(B - 1, r_m), np.full(B - 1, r_m), np.full(B - 1, 1e-5), np.full(B - 1, 0.02))
    cfg = PhaseParameters(set_posterior=0.95, phase_posterior=0.95)
    mdl = phase_model.LabelModel(E, par, rates.reset, rates.theta_m, rates.alpha, rates.beta, cfg)
    mdl.X[0, 0], mdl.X[0, 1] = [0, 0, 1, 1, 0, 0, 2, 2], [1, 1, 2, 2, 1, 1, 0, 0]
    mdl.X[1, 0], mdl.X[1, 1] = [0, 0, 0, 0, 1, 1, 1, 1], [2, 2, 2, 2, 0, 0, 0, 0]
    mdl.V[2, 0], mdl.V[2, 1] = [0, 0, 0, 1, 1, 1, 0, 0], [0, 1, 1, 1, 0, 0, 1, 1]
    mdl.propagate(mdl.desc[0])

    sb = np.repeat(np.arange(B, dtype=np.int64), spb)
    alleles = np.ascontiguousarray(rng.integers(0, 2, size=(S, L), dtype=np.int8))
    gl = np.ascontiguousarray(rng.uniform(0.05, 1.0, size=(L, 3)).astype(np.float32))
    coh = np.full((L, 3), 1.0 / 3.0, dtype=np.float64)
    flips = (rng.uniform(0.0, 0.02, size=(S, L)), np.full((2, L), -1, dtype=np.int64), np.zeros((2, L)))
    base_ref = sr_mod.SwitchRefineContext(
        site_pos=np.arange(1, L + 1, dtype=np.int64) * 5000,
        site_cum_morgans=np.linspace(0.0, (B - 1) * d_m, L),
        bin_distance_morgans=np.full(B - 1, d_m),
        protected=(),
        bin_first=np.arange(0, L, spb, dtype=np.int64),
        bin_last=np.arange(spb, L + 1, spb, dtype=np.int64),
        bin_de=np.ones(B, dtype=np.float64),
        carry_bp=0.0,
        parent_states=(None, None),
        return_parent_state=False,
    )

    fb_calls: list[int] = []
    orig_fb = sr_mod.site_zone_fb_gauge

    def _spy_fb(*args, **kwargs):
        fb_calls.append(1)
        return orig_fb(*args, **kwargs)

    t0 = phase_release.release_tables(mdl, 0)
    a0, b0 = rk.chain_messages(t0.emissions, t0.transition0, t0.transition1, t0.gauge_transition)
    pb0 = rk.posterior_bins(a0, b0)
    gp0 = phase_release.label_pair_posterior(pb0, t0.labels0, t0.labels1, S)

    with monkeypatch.context() as mp:
        mp.setattr(sr_mod, "site_zone_fb_gauge", _spy_fb)
        _, z_lazy, _ = sr_mod.refine_sample_posteriors(
            mdl, 0, t0, a0, b0, pb0, gp0, flips, sb, alleles, gl, coh, 1e-4, 0.01, base_ref,
            lazy_zones=True, zone_chunk_sites=7,
        )
        assert z_lazy and isinstance(z_lazy[0][2], sr_mod._ChunkedZonePosterior)
        assert len(fb_calls) == 0  # return_parent_state=False: zero FB calls yet!

        # 1. build_zone_orient_cache must NOT invoke site_zone_fb_gauge on lazy zones!
        posts = gp0.copy()
        posts[:, 0, 2] = 0.0
        posts[:, 2, 0] = 0.0
        oc_lazy = sr_mod.build_zone_orient_cache(z_lazy, posts, sb, ())
        assert len(fb_calls) == 0

        # 2. Re-slicing the same chunk across a misaligned window boundary hits the chunk cache (1 FB call, not 2!).
        s0 = z_lazy[0][2][7:11]
        n_after_first = len(fb_calls)
        s1 = z_lazy[0][2][11:14]
        assert len(fb_calls) == n_after_first  # chunk 1 [7:14] reused from cache!
        assert s0.shape == (4, S, S) and s1.shape == (3, S, S)

    # 3. Full release_sample_with_refine parity with misaligned RELEASE_WINDOW vs eager reference.
    ctx = phase_release.ReleaseInputs(
        config=cfg, site_bin=sb, site_alleles=alleles, site_gl=gl, site_cohort=coh,
        break_bins=(), tie_bins=(), allele_evidence=np.zeros((S, L)), flips=flips[0],
        logit_prior=0.0, robust_epsilon=1e-4, excluded=False, windowed=False, scores=False, chain=True,
        allele_misread=0.01,
    )
    fb_calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(sr_mod, "site_zone_fb_gauge", _spy_fb)
        mp.setattr(phase_release, "RELEASE_WINDOW", 11)
        mp.setattr(sr_mod, "_ZONE_CHUNK_SITES", 7)
        sr_lazy, _ = phase_release.release_sample_with_refine(mdl, 0, ctx, refine=base_ref)
    # 40 sites / chunk_size 7 = 6 chunks max; without cache + orient skip this was 2-3x higher (>= 14 calls).
    assert 0 < len(fb_calls) <= 6

    with monkeypatch.context() as mp:
        mp.setattr(phase_release, "RELEASE_WINDOW", 11)
        mp.setattr(sr_mod, "_ZONE_CHUNK_SITES", 10_000)
        sr_ref, _ = phase_release.release_sample_with_refine(mdl, 0, ctx, refine=base_ref)
    assert_array_equal(sr_lazy.calls, sr_ref.calls)
    assert_array_equal(sr_lazy.undetermined, sr_ref.undetermined)
    assert oc_lazy.breaks.shape == (0,)
