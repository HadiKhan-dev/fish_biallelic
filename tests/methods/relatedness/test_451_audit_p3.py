"""Unit tests for V451-2 Fresh-Eyes Audit P3 relatedness items: P3-03, P3-05, P3-06."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from numba.core.errors import NumbaWarning
from numpy.testing import assert_allclose, assert_array_equal
from support import rate_reference

from haplotype_reconstruction.science.relatedness import rate as rel_rate
from haplotype_reconstruction.science.relatedness import search as rel_search
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters
from haplotype_reconstruction.science.relatedness.partition import _Partition

pytestmark = pytest.mark.method_unit("rl15", "rl20")

# Continuous float comparison well above ULP / reduction-order noise and well below any decision scale.
_TOL = dict(rtol=1e-9, atol=1e-10)


def test_p3_03_loo_inconsistency_uses_positive_error_subgrid_and_keeps_consistent_family():
    """P3-03: 4 clean families picking eps=0.0 must not expel a 5th consistent family with 1 site error (-inf at eps=0)."""
    # Shape per family table: [C=1, E=3 (eps=0.0, 1e-3, 1e-2), A=1 (rho=0.0), R=4].
    error_rates = (0.0, 1e-3, 1e-2)
    # 4 clean families with 50,000 sites: eps=0.0 beats eps=1e-3 by ~37.5 nats; all peak at rate index r=2.
    r_prof_good = np.array([-30.0, -5.0, 0.0, -8.0], dtype=np.float64)
    clean_tab = np.zeros((1, 3, 1, 4), dtype=np.float64)
    clean_tab[0, 0, 0] = -1000.0 + r_prof_good
    clean_tab[0, 1, 0] = -1037.5 + r_prof_good
    clean_tab[0, 2, 0] = -1200.0 + r_prof_good

    # 5th consistent family (same rate peak r=2) with a single site error -> -inf at eps=0.0, finite at eps > 0.
    one_err_tab = np.zeros((1, 3, 1, 4), dtype=np.float64)
    one_err_tab[0, 0, 0] = -np.inf
    one_err_tab[0, 1, 0] = -1040.0 + r_prof_good  # peaks at r=2, eps=1e-3 (consistent!)
    one_err_tab[0, 2, 0] = -1195.0 + r_prof_good

    fams = [
        rel_rate._Family(i, 4, "xor", 6, clean_tab.copy(), 50000.0) for i in range(4)
    ] + [rel_rate._Family(4, 4, "xor", 6, one_err_tab, 50000.0)]

    # Without positive-error filtering (legacy all-grid LOO), family 4 gets LR = +inf and is dropped.
    kept_raw, dropped_raw = rel_rate._exclude_inconsistent(fams, 10.0)
    assert 4 in dropped_raw and np.isinf(dropped_raw[4])
    assert len(kept_raw) == 4

    # With error_rates passed (production estimate_rate path), both own_max and LOO score on eps > 0:
    # all 5 consistent families are retained (and none of the 4 clean families is falsely expelled!).
    kept, dropped = rel_rate._exclude_inconsistent(fams, 10.0, error_rates)
    assert dropped == {}
    assert [f.family for f in kept] == [0, 1, 2, 3, 4]

    # A genuinely inconsistent family (peaking sharply at r=0, losing 50 nats at r=2) is still expelled.
    bad_tab = np.zeros((1, 3, 1, 4), dtype=np.float64)
    r_prof_bad = np.array([0.0, -25.0, -50.0, -60.0], dtype=np.float64)
    bad_tab[0, 0, 0] = -1000.0 + r_prof_bad
    bad_tab[0, 1, 0] = -1037.5 + r_prof_bad
    bad_tab[0, 2, 0] = -1200.0 + r_prof_bad
    fams_with_bad = fams + [rel_rate._Family(5, 4, "xor", 6, bad_tab, 50000.0)]
    kept2, dropped2 = rel_rate._exclude_inconsistent(fams_with_bad, 10.0, error_rates)
    assert list(dropped2) == [5]
    assert [f.family for f in kept2] == [0, 1, 2, 3, 4]


def test_p3_05_merge_one_skips_untouched_agglomeration_latent_pairs(monkeypatch):
    """P3-05: _merge_one skips untouched post-agglomeration latent-latent pairs while preserving exact fit results."""
    rng = np.random.default_rng(45105)
    n, m = 12, 80
    # Construct 3 distinct unrelated clusters of 4 sibs + singletons in 1-source format.
    p = rng.uniform(0.2, 0.8, size=m)
    pi = np.column_stack(((1.0 - p) ** 2, 2.0 * p * (1.0 - p), p**2))
    logpi = np.ascontiguousarray(np.log(pi), dtype=np.float64)
    C = np.ascontiguousarray(rng.normal(-1.5, 0.4, size=(n, m, 9)), dtype=np.float64)
    # Give samples (0,1) and (2,3) strong shared parental signal; leave others unrelated.
    shared_a = rng.normal(0.0, 1.5, size=(m, 9))
    shared_b = rng.normal(0.0, 1.5, size=(m, 9))
    C[0] += shared_a
    C[1] += shared_a
    C[2] += shared_b
    C[3] += shared_b
    logpost = np.ascontiguousarray(np.log(rng.dirichlet([1.0, 1.0, 1.0], size=(n, m))), dtype=np.float64)
    params = FamilyParameters()

    # Run _agglomerate then call _merge_one directly, counting calls to merge_gains.
    part = _Partition(C, logpi, logpost, params, threads=1)
    rel_search._agglomerate(part)
    live_after = part.live()
    assert len(live_after) >= 4
    assert len(part._agglom_latent) == len(live_after)

    eval_counts = []
    orig_merge_gains = rel_search.merge_gains

    def _spy_merge_gains(S, ll, rows, parents, lp, lpost, tol, out):
        eval_counts.append(len(rows))
        return orig_merge_gains(S, ll, rows, parents, lp, lpost, tol, out)

    monkeypatch.setattr(rel_search, "merge_gains", _spy_merge_gains)

    # All families are still untouched latent post-agglomeration: _merge_one evaluates 0 pairs.
    changed_fast = rel_search._merge_one(part)
    assert changed_fast == 0
    assert eval_counts == []

    # Clearing _agglom_latent forces full O(F^2) evaluation and yields the exact same decision (0).
    part._agglom_latent.clear()
    changed_ref = rel_search._merge_one(part)
    assert changed_ref == 0
    assert eval_counts == [len(live_after) * (len(live_after) - 1) // 2]

    # Full fit() parity: with vs without _agglom_latent skip.
    monkeypatch.setattr(rel_search, "merge_gains", orig_merge_gains)
    fit_fast = rel_search.fit(C, logpi, logpost, ((0, m),), max_sweeps=8, parameters=params, threads=1)

    orig_agglom = rel_search._agglomerate

    def _agglom_no_cache(pt):
        orig_agglom(pt)
        pt._agglom_latent.clear()

    monkeypatch.setattr(rel_search, "_agglomerate", _agglom_no_cache)
    fit_ref = rel_search.fit(C, logpi, logpost, ((0, m),), max_sweeps=8, parameters=params, threads=1)

    assert [list(m) for m in fit_fast.members] == [list(m) for m in fit_ref.members]
    assert_array_equal(fit_fast.parents, fit_ref.parents)
    assert_allclose(fit_fast.loglik, fit_ref.loglik, **_TOL)


@pytest.mark.parametrize("xor", [False, True])
def test_p3_06_rate_factored_emissions_single_unit_reversibility_and_wide_path(xor):
    """P3-06: Factored emissions, single-unit forward-only shortcut, P*R wide path, and disk caching all match oracle."""
    rng = np.random.default_rng(45106 + int(xor))
    samples, sites = 6, 60
    base = rng.uniform(-8.0, 0.0, (sites, 9))
    peak = np.full(sites, 4) if xor else rng.integers(0, 9, sites)
    base[np.arange(sites), peak] += 25.0
    kids = base.copy()
    child = rng.uniform(-1.0, 0.0, (samples, sites, 9))
    scaled = rng.uniform(0.05, 1.0, (samples, sites, 3))
    observed = rng.random((samples, sites)) > 0.1
    pos = np.sort(rng.uniform(0.0, 15e6, sites))
    rates = np.array([1e-8, 5e-8, 2e-7])
    rhos = np.array([0.0, 1e-6, 4e-6])
    ells = np.array([20e3, 150e3, 30e3])
    epss = np.array([0.0, 0.005, 0.03])
    pairs = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int64)
    tau, tau_kids = (0.5, 0.0) if xor else (0.5, 0.3)

    # 1. span=1 with all unit == 0 (exercises forward-only exact detailed-balance branch + wide P*R path).
    unit_zero = np.zeros(sites, dtype=np.int64)
    want_0, want_n0 = rate_reference.pair_tables(
        xor, base, kids, child, scaled, observed, pos, unit_zero, pairs, rates, rhos, ells, epss, tau, tau_kids, 1
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NumbaWarning)
        got_0, got_n0 = rate_reference.production_tables(
            xor, base, kids, child, scaled, observed, pos, unit_zero, pairs, rates, rhos, ells, epss, tau, tau_kids, 1
        )
    assert not [w for w in caught if "Cannot cache compiled function" in str(w.message)]
    assert_allclose(got_n0, want_n0, **_TOL)
    assert_allclose(got_0, want_0, **_TOL)

    # 2. span=1 window of a 3-unit contig (middle sites have local unit == 0, flanking sites -1/+1 -> must NOT skip reverse).
    unit_3 = np.where(pos < 4e6, 0, np.where(pos <= 10e6, 1, 2)).astype(np.int64)
    want_3, want_n3 = rate_reference.pair_tables(
        xor, base, kids, child, scaled, observed, pos, unit_3, pairs, rates, rhos, ells, epss, tau, tau_kids, 3
    )
    got_m, got_nm = rate_reference.production_tables(
        xor, base, kids, child, scaled, observed, pos, unit_3 - 1, pairs, rates, rhos, ells, epss, tau, tau_kids, 1
    )
    assert_allclose(got_nm, want_n3, **_TOL)
    assert_allclose(got_m, want_3[..., 1:2], **_TOL)

    # 3. Large P (> 64 pairs -> non-wide path) matches P <= 64 (wide P*R path) exactly.
    many_pairs = np.tile(pairs, (25, 1))  # P = 75 > 64
    got_many, got_nmany = rate_reference.production_tables(
        xor, base, kids, child, scaled, observed, pos, unit_zero, many_pairs, rates, rhos, ells, epss, tau, tau_kids, 1
    )
    assert_allclose(got_nmany[:3], got_n0, **_TOL)
    assert_allclose(got_many[:3], got_0, **_TOL)
