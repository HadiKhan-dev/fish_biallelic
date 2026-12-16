"""Release 4.46.0 regression tests for A38-K07 family_kernels helper deduplication."""

from __future__ import annotations

import numpy as np
from numba.typed import List
from numpy.testing import assert_allclose

from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.relatedness import family_kernels as fk

# Exact log-sum-exp over 9 genotype states; 1e-10 is far above ULP drift.
TOL = dict(rtol=1e-10, atol=1e-10)


def test_family_loglik_serial_equals_parallel_and_empty_range():
    rng = np.random.default_rng(44611)
    m = 513
    s = rng.uniform(-8.0, 0.0, size=(m, 9))
    d = rng.uniform(-3.0, 0.0, size=(m, 9))
    au = np.log(rng.dirichlet([1.0, 1.0, 1.0], size=m))
    av = np.log(rng.dirichlet([1.0, 1.0, 1.0], size=m))
    for lo, hi in ((0, m), (17, 409), (5, 5)):
        for sign in (-1.0, 0.0, 1.0):
            v_s = fk.family_loglik(s, d, sign, au, av, lo, hi)
            v_p = fk.family_loglik_parallel(s, d, sign, au, av, lo, hi)
            assert_allclose(v_p, v_s, **TOL)


def test_screen_log_domain_fallbacks_match_exact_kernels():
    rng = np.random.default_rng(44612)
    m = 64
    pi = rng.dirichlet([1.0, 1.0, 1.0], size=m)
    logpi = np.log(pi)
    # Disjoint genotype peaks push linear float32 inner products below _SCREEN_FLOOR, triggering log fallbacks.
    sf = np.full((m, 9), -60.0, dtype=np.float64)
    sg = np.full((m, 9), -60.0, dtype=np.float64)
    sf[:, 0] = 0.0
    sg[:, 8] = 0.0
    sf[0::2, 4] = -1.0  # mix normal and fallback sites
    sg[0::2, 4] = -1.0

    w = np.empty((m, 9), dtype=np.float64)
    for gu in range(3):
        for gv in range(3):
            w[:, 3 * gu + gv] = logpi[:, gu] + logpi[:, gv]
    s_list = List([sf, sg])
    fams = np.array([0, 1], dtype=np.int64)
    mm = np.empty((2, m), dtype=np.float64)
    aa = np.empty((2, m, 9), dtype=np.float32)
    yy = np.empty((2, m), dtype=np.float64)
    yy3 = np.empty((2, m, 3), dtype=np.float32)
    fk.screen_shapes(s_list, fams, 0.5 * w, logpi, mm, aa, yy, yy3)

    # half_screen vs half_sib_loglik
    out_hs = np.empty(1, dtype=np.float64)
    fk.half_screen(s_list, logpi, pi, yy, yy3, np.zeros(2), np.array([0]), np.array([1]), out_hs)
    exact_hs = fk.half_sib_loglik(sf, sg, logpi, 0, m) - float(yy[0].sum() + yy[1].sum())
    assert_allclose(out_hs[0], exact_hs, rtol=1e-5, atol=1e-5)  # float32 screen on non-fallback sites

    # Pure fallback (all sites below _SCREEN_FLOOR) agrees to float64 precision.
    sf_f = np.full((m, 9), -80.0, dtype=np.float64)
    sg_f = np.full((m, 9), -80.0, dtype=np.float64)
    sf_f[:, 0] = 0.0
    sg_f[:, 8] = 0.0
    s_list_f = List([sf_f, sg_f])
    fk.screen_shapes(s_list_f, fams, 0.5 * w, logpi, mm, aa, yy, yy3)
    fk.half_screen(s_list_f, logpi, pi, yy, yy3, np.zeros(2), np.array([0]), np.array([1]), out_hs)
    exact_hs_f = fk.half_sib_loglik(sf_f, sg_f, logpi, 0, m) - float(yy[0].sum() + yy[1].sum())
    assert_allclose(out_hs[0], exact_hs_f, **TOL)

    # slot_screen fallback vs family_loglik
    logpost = np.full((1, m, 3), -80.0, dtype=np.float64)
    logpost[0, :, 2] = 0.0
    post = np.empty_like(logpost, dtype=np.float32)
    fk.posterior_screen(logpost, post)
    out_sl = np.empty(1, dtype=np.float64)
    fk.slot_screen(sf_f, logpi, post, logpost, out_sl)
    assert_allclose(out_sl[0], fk.family_loglik(sf_f, sf_f, 0.0, logpi, logpost[0], 0, m), **TOL)

    # join_screen fallback vs family_loglik
    c_arr = sg_f[None, :, :].copy()
    nn = np.empty((1, m), dtype=np.float64)
    gg = np.empty((1, m, 9), dtype=np.float32)
    hh = np.empty(m, dtype=np.float64)
    hm = np.empty((m, 9), dtype=np.float64)
    fk.sample_screen(c_arr, nn, gg)
    fk.family_screen(sf_f, logpi, logpi, hh, hm)
    out_jn = np.empty(1, dtype=np.float64)
    fk.join_screen(sf_f, logpi, logpi, hh, hm, float(hh.sum()), c_arr, nn, gg, np.array([float(nn.sum())]), out_jn)
    assert_allclose(out_jn[0], fk.family_loglik(sf_f, sg_f, 1.0, logpi, logpi, 0, m), **TOL)

    # Verify all compiled overloads are declared and cached.
    mod = "haplotype_reconstruction.science.relatedness.family_kernels"
    for decl in declarations():
        if decl.module == mod:
            assert decl.cache is True
            assert len(decl.overloads) == len(set(decl.overloads))
            assert set(decl.dispatcher.signatures) <= set(decl.overloads)
