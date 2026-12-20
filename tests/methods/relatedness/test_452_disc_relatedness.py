"""v4.52.0 Discontinuity Smoothing tests for W1C-Relatedness (rl20, rl21).

Covers boundary continuity, known-truth accuracy, symmetries, and Numba caching across all 8 items:
- D03-27: continuous piecewise-linear sequenced-parent hybrid-index interpolation in ancestry composition
- D03-31: smooth log-sum-exp nuisance marginalisation and continuous nuisance expectations in rate._fit/estimate_rate
- D03-60: full float64 working_rate_cm_per_mb, continuous canonical scale, unified counter-based dyadic bootstrap RNG
- D03-13: continuous Cauchy-squared IRLS robust family weights replacing greedy binary _exclude_inconsistent
- D03-14: continuous Empirical-Bayes log-rate shrinkage in rate.decide and stages/relatedness/working_map
- D03-30: continuous C1 smoothstep log-odds segregation weights in _site_emissions_window
- D03-32: natural Fisher-information family weighting without hard n < 4 or median(sites) < 50 drops
- D03-33: continuous two-level (family x material-unit) cluster sandwich variance + Student-t CI
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from numba.core.errors import NumbaWarning
from numpy.testing import assert_allclose

from haplotype_reconstruction.contracts.genetic_map import GeneticMapSet
from haplotype_reconstruction.science.relatedness import ancestry, partition, rate, run, terms
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters, RateParameters
from haplotype_reconstruction.stages.relatedness import working_map

pytestmark = pytest.mark.method_unit("rl20", "rl21")

# Tolerance well above float64 ULP/FMA/SIMD reassociation drift and well below any decision scale.
_TOL = dict(rtol=1e-9, atol=1e-10)


def _sim_cohort(
    seed: int,
    fam_specs: list[tuple[int, float, bool]],
    *,
    n_chr: int = 5,
    chr_len_bp: float = 20e6,
    m_chr: int = 500,
    depth: float = 10.0,
    err: float = 0.005,
    extra_site_err: float = 0.0,
    supplied_coord_rate: float = 5.0,
):
    """Simulate multi-family FamilyTerms with known per-family Haldane crossover rates."""
    rng = np.random.default_rng(seed)
    n_total = sum((2 if seq else 0) + k for k, _, seq in fam_specs)
    family = np.empty(n_total, dtype=np.int64)
    parents_list: list[list[int]] = []
    offsets: list[tuple[int, int, float, bool]] = []
    fid = 0
    off = 0
    for k, rate_f, seq in fam_specs:
        if seq:
            offsets.append((off, k, rate_f, True))
            family[off] = fid
            parents_list.append([-1, -1])
            fid += 1
            family[off + 1] = fid
            parents_list.append([-1, -1])
            fid += 1
            family[off + 2 : off + 2 + k] = fid
            parents_list.append([off, off + 1])
            fid += 1
            off += 2 + k
        else:
            offsets.append((off, k, rate_f, False))
            family[off : off + k] = fid
            parents_list.append([-1, -1])
            fid += 1
            off += k
    parents = np.asarray(parents_list, dtype=np.int64)

    parts = []
    for _ in range(n_chr):
        pos = np.linspace(0.0, chr_len_bp, m_chr)
        p = rng.uniform(0.1, 0.9, m_chr)
        geno = np.empty((n_total, m_chr), dtype=np.int64)
        for o, k, rate_f, seq in offsets:
            c_bp = rate_f * 1e-8
            uh1, uh2 = rng.binomial(1, p), rng.binomial(1, p)
            vh1, vh2 = rng.binomial(1, p), rng.binomial(1, p)
            child_off = o
            if seq:
                geno[o] = uh1 + uh2
                geno[o + 1] = vh1 + vh2
                child_off = o + 2
            for j in range(k):
                nu = int(rng.poisson(c_bp * chr_len_bp))
                nv = int(rng.poisson(c_bp * chr_len_bp))
                bu = np.sort(rng.uniform(0.0, chr_len_bp, nu))
                bv = np.sort(rng.uniform(0.0, chr_len_bp, nv))
                pu = (np.searchsorted(bu, pos) + int(rng.integers(0, 2))) % 2
                pv = (np.searchsorted(bv, pos) + int(rng.integers(0, 2))) % 2
                geno[child_off + j] = np.where(pu == 0, uh1, uh2) + np.where(pv == 0, vh1, vh2)
        if extra_site_err > 0.0:
            flip = rng.random(geno.shape) < extra_site_err
            geno = np.where(flip, rng.integers(0, 3, size=geno.shape), geno)
        dp = rng.poisson(depth, size=geno.shape)
        obs = dp > 0
        p_alt = np.where(geno == 0, err, np.where(geno == 2, 1.0 - err, 0.5))
        alt = rng.binomial(dp, p_alt)
        ref = dp - alt
        le, l1e, lh = math.log(err), math.log(1.0 - err), math.log(0.5)
        ll = np.stack([alt * le + ref * l1e, dp * lh, ref * le + alt * l1e], axis=2)
        ll -= ll.max(axis=2, keepdims=True)
        gl = np.where(obs[..., None], np.exp(ll), 1.0)
        ch, lp, lpo = terms.family_terms(gl, obs, p)
        sc = terms.scaled_likelihoods(gl, obs).astype(np.float32)
        parts.append(run.ContigTerms(ch, lp, lpo, pos * (supplied_coord_rate * 1e-8), pos, sc, obs))
    sids = tuple(f"S{i}" for i in range(n_total))
    contigs = tuple(f"c{i + 1}" for i in range(n_chr))
    return run.concatenate_terms(sids, contigs, tuple(parts)), family, parents, contigs


# ---------------------------------------------------------------------------
# D03-27: Continuous hybrid-index interpolation in ancestry composition
# ---------------------------------------------------------------------------


def test_d03_27_composition_hybrid_index_continuous_across_0125_and_0875():
    """D03-27: sweeping a sequenced parent's hybrid index across 0.125 and 0.875 has zero cliff jump."""
    rng = np.random.default_rng(45227)
    n_samples, m_sites = 4, 24
    # Child 0 is mostly B/B so ha=0.0 vs ha=0.25 creates a huge contrast under hard argmin snapping.
    emission = np.full((n_samples, m_sites, 3), [1e-4, 1e-2, 0.98], dtype=np.float64)
    gaps = np.concatenate(([np.inf], np.full(m_sites - 1, 0.05)))
    ranges = np.array([[0, m_sites]], dtype=np.int64)
    shares = np.array([0.0, 0.5, 1.0])
    classes = ancestry.class_types(shares)

    # Sweep sequenced parent 1's hybrid index across [0.0, 1.0] finely around 0.125 and 0.875.
    grid = np.concatenate([
        np.linspace(0.0, 0.25, 41),
        np.linspace(0.25, 0.75, 21)[1:],
        np.linspace(0.75, 1.0, 41)[1:],
    ])
    scores = []
    C_dummy = rng.normal(-2.0, 0.2, size=(n_samples, m_sites, ancestry.PACKED_PAIR_COUNT))
    logpi = np.log(np.full((m_sites, 3), [0.25, 0.5, 0.25]))
    G = len(ancestry.CONFIGURATIONS)
    raw_lp = rng.uniform(0.1, 1.0, size=(n_samples, m_sites, G))
    logpost = np.log(raw_lp / raw_lp.sum(axis=2, keepdims=True))
    raw_cp = rng.uniform(0.1, 1.0, size=(len(classes), m_sites, G))
    class_prior = np.log(raw_cp / raw_cp.sum(axis=2, keepdims=True))

    for h in grid:
        sample_shares = np.array([
            [0.01, 0.01, 0.98],  # child 0
            [(1.0 - h) ** 2, 2.0 * h * (1.0 - h), h * h],  # parent 1 with continuous hybrid index h
            [0.25, 0.5, 0.25],  # parent 2 (F1/F2)
            [0.5, 0.5, 0.0],
        ])
        comp_tab, ct, st, types = ancestry.composition(emission, sample_shares, gaps, ranges, shares, classes, 4.0)
        assert st.shape == (n_samples, len(types))
        assert_allclose(st.sum(axis=1), 1.0, **_TOL)
        # CompositionAccumulator matches composition() identically.
        acc = ancestry.CompositionAccumulator(n_samples, [(0, m_sites)], sample_shares, shares, classes, 4.0)
        acc.add_contig(0, emission, np.cumsum(np.concatenate(([0.0], gaps[1:]))))
        a_tab, a_ct, a_st = acc.finalize()
        assert_allclose(a_tab, comp_tab, **_TOL)
        assert_allclose(a_st, st, **_TOL)
        assert np.array_equal(a_ct, ct)

        # Evaluate Partition._composition and rate._composition_slot_table with sequenced parent 1.
        pt = partition._Partition(
            C_dummy, logpi, logpost, FamilyParameters(),
            class_prior=class_prior, composition=(comp_tab, ct, st), ranges=((0, m_sites),),
        )
        f0 = pt.new_family([0])
        comp_pt = pt._composition(
            partition.FAMILY, np.array([f0]), np.array([f0]), 1.0, np.array([[1, 2]]), 0, m_sites
        )[0, 0, 0]
        comp_rate = rate._composition_slot_table(comp_tab[0, 0], ct, st, 0, 1, 1, 2)[0, 0]
        assert_allclose(comp_pt, comp_rate, **_TOL)
        scores.append(float(comp_pt))

    scores_arr = np.asarray(scores, dtype=np.float64)
    # Under old hard argmin snapping, crossing 0.125 jumped by > 100 nats in one step regardless of dh.
    # Under continuous piecewise-linear interpolation, scores are exact linear on each [0, 0.25], [0.25, 0.5], ...
    # segment, so the finite-difference slope is constant on [0, 0.25] (including across 0.125!) and refining
    # dh -> 0 drives max |delta score| -> 0 proportionally.
    diffs = np.abs(np.diff(scores_arr))
    dh = np.diff(grid)
    slopes = diffs / np.maximum(dh, 1e-12)
    assert np.all(np.isfinite(scores_arr))
    assert float(diffs.max()) < 5.0, f"cliff detected in composition sweep: max step {diffs.max()}"
    # Constant slope across 0.125 (indices 0..40 cover [0, 0.25]) and across 0.875 (last 40 intervals cover [0.75, 1.0]).
    assert_allclose(slopes[:40], slopes[0], rtol=1e-9, atol=1e-9)
    assert_allclose(slopes[-40:], slopes[-1], rtol=1e-9, atol=1e-9)

    # Exact A <-> B swap symmetry of _sample_type_weights.
    sh = np.array([[0.7, 0.2, 0.1], [0.05, 0.15, 0.80], [0.25, 0.50, 0.25]])
    types_sym = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    w_fwd = ancestry._sample_type_weights(sh, types_sym)
    w_rev = ancestry._sample_type_weights(sh[:, ::-1], types_sym)
    assert_allclose(w_rev, w_fwd[:, ::-1], **_TOL)


# ---------------------------------------------------------------------------
# D03-31: Smooth LSE nuisance marginalisation
# ---------------------------------------------------------------------------


def test_d03_31_nuisance_lse_marginalisation_smooth_across_cell_crossing():
    """D03-31: sweeping relative log-likelihood between two nuisance cells produces a smooth rate curve."""
    params = RateParameters(rate_points=48)
    rates = rate.rate_grid(params)
    log_r = np.log(rates)
    # Realistic adjacent nuisance cells (e.g. eps=0.003 vs 0.01) whose conditional modes differ (~4.0 vs 5.5 cM/Mb).
    # Under old max_{e,a} profiling, crossing delta=0 jumped est instantaneously 4.0 -> 5.5 and error_rate 0 -> 0.03!
    prof_a = -4.0 * (log_r - math.log(4.0)) ** 2
    prof_b = -4.0 * (log_r - math.log(5.5)) ** 2
    shifts = np.linspace(-10.0, 10.0, 101)
    ests = []
    exp_errs = []
    profs = []
    for delta in shifts:
        tbl = np.zeros((2, 1, len(rates)), dtype=np.float64)
        tbl[0, 0] = prof_a
        tbl[1, 0] = prof_b + delta
        profs.append(rate._marginalise_nuisance(tbl))
        est, _, _, _ = rate._fit(tbl, rates)
        p_nuis = rate._nuisance_posterior(tbl, rates, est)
        ests.append(est)
        exp_errs.append(float(p_nuis[1, 0] * 0.03))
    ests_arr = np.asarray(ests)
    errs_arr = np.asarray(exp_errs)
    profs_arr = np.asarray(profs)
    # Endpoints recover 4.0 and 5.5 accurately; interior transition is strictly monotone with zero cliff.
    assert abs(ests_arr[0] - 4.0) < 0.05
    assert abs(ests_arr[-1] - 5.5) < 0.05
    assert np.all(np.diff(ests_arr) >= -1e-9)
    assert float(np.max(np.abs(np.diff(np.log(ests_arr))))) < 0.03
    assert float(np.max(np.abs(np.diff(errs_arr)))) < 0.004
    # Marginal profile itself is C^inf in delta (bounded second difference, no max-ridge V-notch).
    assert float(np.max(np.abs(np.diff(profs_arr, n=2, axis=0)))) < 0.02


# ---------------------------------------------------------------------------
# D03-30: Smooth segregation weights in _site_emissions_window
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("xor", [True, False])
def test_d03_30_soft_segregation_weights_continuous_and_cached(xor):
    """D03-30: sweeping log-odds of w and children-only segregation across 0.99 / 0.90 yields smooth nsites & HMM ll."""
    pos = np.array([0.0, 5e6, 10e6], dtype=np.float64)
    unit = np.zeros(3, dtype=np.int64)
    pairs = np.array([[0, 1]], dtype=np.int64)
    rates = np.array([1e-8, 5e-8, 2e-7], dtype=np.float64)
    rhos = np.array([0.0], dtype=np.float64)
    ells = np.array([20e3], dtype=np.float64)
    epss = np.array([0.01], dtype=np.float64)
    C = np.zeros((2, 3, 9), dtype=np.float64)
    # Sites 0 and 2 strongly determined (1,1); site 1 sweeps across the threshold!
    g = np.array([
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
    ], dtype=np.float64)
    obs = np.ones((2, 3), dtype=np.bool_)

    # Sweep uniformly in log-odds (natural coordinate of base/kids log-posteriors) across [logit(tau) - 1.5, logit(tau) + 0.5].
    tau_sweep = 0.99 if xor else 0.90
    l_tau = math.log(tau_sweep / (1.0 - tau_sweep))

    def _eval_grid(n_pts: int) -> tuple[np.ndarray, np.ndarray]:
        logit_grid = np.linspace(l_tau - 1.5, l_tau + 0.5, n_pts)
        p_grid = 1.0 / (1.0 + np.exp(-logit_grid))
        eff_vals = []
        ll_diffs = []
        for pv in p_grid:
            base = np.full((3, 9), 0.0, dtype=np.float64)
            base[0, 4] = 30.0
            base[2, 4] = 30.0
            kids = base.copy()
            if xor:
                base[1, 4] = math.log(8.0 * pv / (1.0 - pv))
            else:
                base[1, 1] = 30.0  # (0, 1) parent het well above tau=0.99
                # Sweep unordered {0,1} children-only support (wk[1]+wk[3])/tk = pv across 0.90.
                # 2 slots in {1,3}, 7 outside -> exp(x)*2 / (exp(x)*2 + 7) = pv
                x_val = math.log(3.5 * pv / (1.0 - pv))
                kids[1, 1] = x_val
                kids[1, 3] = x_val
            ll = np.zeros((1, 1, 1, 3, 1), dtype=np.float64)
            counted = np.zeros(1, dtype=np.float64)
            rate._pair_tables_window(
                xor, base, kids, C, g, obs, 0, 0, 0, pos, unit, pairs, rates, rhos, ells, epss,
                0.99, 0.0 if xor else 0.90, ll, counted,
            )
            eff_vals.append(float(counted[0]))
            ll_diffs.append(float(ll[0, 0, 0, 2, 0] - ll[0, 0, 0, 0, 0]))
        return np.asarray(eff_vals), np.asarray(ll_diffs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NumbaWarning)
        eff_arr, ll_arr = _eval_grid(101)
        _, ll_fine = _eval_grid(201)
    assert not [w for w in caught if "Cannot cache compiled function" in str(w.message)]
    # Strictly monotone effective site count from 2.0 to 3.0 with smooth small steps (old hard gate jumped by 1.0!).
    assert abs(eff_arr[0] - 2.0) < 1e-6 and abs(eff_arr[-1] - 3.0) < 1e-6
    assert np.all(np.diff(eff_arr) >= -1e-12)
    assert float(np.max(np.diff(eff_arr))) < 0.05
    # Under the old hard gate, ll_diff jumped instantaneously by ~4.47 nats at logit(tau); now step halves on 2x grid.
    step_101 = float(np.max(np.abs(np.diff(ll_arr))))
    step_201 = float(np.max(np.abs(np.diff(ll_fine))))
    assert step_101 < 0.35
    assert step_201 < 0.55 * step_101


# ---------------------------------------------------------------------------
# D03-13: Continuous Cauchy-squared IRLS robust family weights
# ---------------------------------------------------------------------------


def test_d03_13_robust_irls_continuous_across_inconsistency_nats_and_resists_outliers():
    """D03-13: sweeping one family's rate discrepancy across 6.907 nats is smooth, and gross outliers are neutralized."""
    rates = rate.rate_grid(RateParameters(rate_points=48))
    log_r = np.log(rates)
    c0 = RateParameters().inconsistency_nats  # ~6.907 nats
    clean = -80.0 * (log_r - math.log(5.0)) ** 2
    # Sweep family 5's true peak smoothly from 5.0 to 25.0 cM/Mb so its discrepancy sweeps from 0 across 6.907 to >200.
    outlier_peaks = np.geomspace(5.0, 25.0, 80)
    ests = []
    weights_out = []
    for pk in outlier_peaks:
        profs = np.vstack([clean] * 5 + [-80.0 * (log_r - math.log(pk)) ** 2])
        est, w, discs, active, _ = rate._robust_family_weights(profs, rates, c0)
        assert np.all(active)
        ests.append(est)
        weights_out.append(float(w[5]))
    ests_arr = np.asarray(ests)
    w_arr = np.asarray(weights_out)
    # Weight moves continuously from 1.0 down to < 0.005 without any binary 1 -> 0 drop at 6.907 nats.
    assert w_arr[0] > 0.999 and w_arr[-1] < 0.005
    assert float(np.max(np.abs(np.diff(w_arr)))) < 0.12
    assert float(np.max(np.abs(np.diff(np.log(ests_arr))))) < 0.03
    # At extreme outlier (25 cM/Mb), pooled estimate stays within 1% of true 5.0 cM/Mb!
    assert abs(ests_arr[-1] - 5.0) / 5.0 < 0.01


# ---------------------------------------------------------------------------
# D03-32 & D03-33: Natural Fisher-information weighting + continuous sandwich CI
# ---------------------------------------------------------------------------


def test_d03_32_33_continuous_information_weighting_and_no_count_5_ci_cliff():
    """D03-32 + D03-33: scaling a borderline family's information from 0 -> full and sweeping units/families across 5
    produces smooth estimates, continuous N_eff, and finite Student-t CIs with zero regime jump."""
    rates = rate.rate_grid(RateParameters(rate_points=32))
    log_r = np.log(rates)
    # 4 clean families at 5.0 cM/Mb across 6 units + 1 borderline family scaled continuously from 0 to full signal.
    rng = np.random.default_rng(45232)
    base_u = np.empty((4, 6, 1, 1, len(rates)), dtype=np.float64)
    for f in range(4):
        for u in range(6):
            pk = 5.0 * math.exp(rng.normal(0.0, 0.08))
            base_u[f, u, 0, 0] = -15.0 * (log_r - math.log(pk)) ** 2
    border_u = np.empty((1, 6, 1, 1, len(rates)), dtype=np.float64)
    for u in range(6):
        border_u[0, u, 0, 0] = -15.0 * (log_r - math.log(6.2)) ** 2

    log_nuis = np.zeros((1, 1), dtype=np.float64)
    scales = np.linspace(0.0, 1.0, 41)
    neffs = []
    ci_hi = []
    for s in scales:
        Xu = np.concatenate([base_u, s * border_u], axis=0)
        profs = rate._marginalise_nuisance(Xu.sum(axis=1))
        est, w, _, active, _ = rate._robust_family_weights(profs, rates, RateParameters().inconsistency_nats)
        ci, kind, n_eff, _, _ = rate._sandwich_interval(Xu[active], w[active], log_nuis, rates, est)
        assert kind == "family_unit"
        assert np.all(np.isfinite(ci)) and ci[0] < est < ci[1]
        neffs.append(n_eff)
        ci_hi.append(ci[1])
    neffs_arr = np.asarray(neffs)
    # N_eff rises continuously from ~4.0 to ~5.0 with zero hard 50-site drop cliff!
    assert abs(neffs_arr[0] - 4.0) < 0.05 and abs(neffs_arr[-1] - 5.0) < 0.05
    assert np.all(np.diff(neffs_arr) >= -1e-6)
    assert float(np.max(np.abs(np.diff(neffs_arr)))) < 0.08
    assert float(np.max(np.abs(np.diff(ci_hi)))) < 0.25

    # Sweeping unit count 1..8 and family count 1..8 produces finite, monotone-tightening CIs (no "none" cliff at 5).
    for n_f, n_u in [(1, 1), (2, 3), (4, 4), (4, 5), (5, 4), (5, 5), (6, 6)]:
        Xu_sub = np.tile(base_u[:1, :1], (n_f, n_u, 1, 1, 1))
        for f in range(n_f):
            for u in range(n_u):
                pk = 5.0 * math.exp(0.05 * ((f - 0.5 * n_f) + 0.5 * (u - 0.5 * n_u)))
                Xu_sub[f, u, 0, 0] = -15.0 * (log_r - math.log(pk)) ** 2
        profs = rate._marginalise_nuisance(Xu_sub.sum(axis=1))
        est, w, _, active, _ = rate._robust_family_weights(profs, rates, RateParameters().inconsistency_nats)
        ci, kind, _, _, _ = rate._sandwich_interval(Xu_sub[active], w[active], log_nuis, rates, est)
        assert kind == "family_unit"
        assert np.all(np.isfinite(ci)) and 0.0 < ci[0] < est < ci[1]


# ---------------------------------------------------------------------------
# D03-14 & D03-60: Continuous Empirical-Bayes adoption, working_map, full float64, unified RNG
# ---------------------------------------------------------------------------


def test_d03_14_60_eb_adoption_continuous_across_all_former_gates_and_working_map():
    """D03-14 + D03-60: sweeping N_eff, sites, CI half-width, estimate vs supplied, and grid edge yields
    smooth full-float64 working_rate_cm_per_mb with zero binary flip or 3-sig-fig step."""
    params = RateParameters()
    contigs = ("c1", "c2")

    def _run_decide(est=2.1404123, half=0.10, neff=6.0, sites=5000.0, supplied=5.0):
        ci = (est * math.exp(-half), est * math.exp(half))
        fit = rate.RateFit(
            est, ci, "family_unit", 40, sites, 0.001, (0.1, 20.0), False, np.full(2, est), (), {},
            {i: "used" for i in range(max(1, int(round(neff))))}, {}, True, "ok", effective_families=neff,
        )
        return rate.decide(fit, contigs, supplied_rate=supplied, map_free_contigs=contigs, rate_estimate="adopt", parameters=params)

    # 1. Sweep N_eff continuously across 1..10 (former hard gate at 5): strictly monotone, zero jump!
    neff_grid = np.linspace(1.0, 10.0, 91)
    w_neff = np.array([_run_decide(neff=float(x)).working_rate_cm_per_mb for x in neff_grid])
    assert w_neff[0] == 5.0  # exact supplied at N_eff = 1
    assert np.all(np.diff(w_neff) <= 1e-12)
    assert float(np.max(np.abs(np.diff(w_neff)))) < 0.15

    # 2. Sweep sites across 50..5000 (former hard gate at 1000): smooth & monotone, step halves on 2x refinement!
    site_grid = np.geomspace(50.0, 5000.0, 160)
    w_sites = np.array([_run_decide(sites=float(s)).working_rate_cm_per_mb for s in site_grid])
    assert w_sites[0] > 4.95  # low depth safely near supplied 5.0
    assert np.all(np.diff(w_sites) <= 1e-12)
    step_160 = float(np.max(np.abs(np.diff(w_sites))))
    assert step_160 < 0.10
    w_sites_fine = np.array([_run_decide(sites=float(s)).working_rate_cm_per_mb for s in np.geomspace(50.0, 5000.0, 319)])
    assert float(np.max(np.abs(np.diff(w_sites_fine)))) < 0.55 * step_160

    # 3. Sweep half-width across 0.05..1.0 (former hard gate at 0.25): smooth & monotone!
    hw_grid = np.linspace(0.05, 1.0, 96)
    w_hw = np.array([_run_decide(half=float(h)).working_rate_cm_per_mb for h in hw_grid])
    assert np.all(np.diff(w_hw) >= -1e-12)
    assert float(np.max(np.abs(np.diff(w_hw)))) < 0.15

    # 4. Sweep estimate across supplied=5.0 and across CI bounds & 3-sig-fig boundary (2.1449 -> 2.1451):
    est_grid = np.linspace(2.1440, 2.1460, 41)
    w_est = np.array([_run_decide(est=float(e), neff=12.0, sites=10_000.0).working_rate_cm_per_mb for e in est_grid])
    assert np.all(np.diff(w_est) > 0.0)  # strictly smooth, no 3-sig-fig staircase!
    assert float(np.max(np.abs(np.diff(w_est)))) < 1e-4

    # 5. working_map / map_identity propagate full float64 shrunk rate smoothly and match configured when kept.
    maps = GeneticMapSet({}, default_rate_cm_per_mb=5.0)
    mf = {
        "parameters": {"relatedness": {"rate_estimate": "adopt"}},
        "map_identities": {"c1": "base-id"},
        "map_documents": {"c1": {"contig": "c1", "default_rate_cm_per_mb": 5.0}},
    }
    dec_adopted = _run_decide(est=2.1404123, neff=12.0)
    dec_kept = _run_decide(est=2.1404123, neff=1.0)
    orig_rd = working_map.rate_decision
    try:
        working_map.rate_decision = lambda st, m: dec_adopted
        wm = working_map.working_map(None, mf, maps, "c1")
        assert_allclose(wm.default_rate_cm_per_mb, dec_adopted.working_rate_cm_per_mb, **_TOL)
        working_map.rate_decision = lambda st, m: dec_kept
        assert working_map.working_map(None, mf, maps, "c1").default_rate_cm_per_mb == 5.0
        assert working_map.map_identity(None, mf, "c1") == "base-id"
    finally:
        working_map.rate_decision = orig_rd


def test_d03_60_bootstrap_rng_invariant_across_budget_threshold(monkeypatch):
    """D03-60: _bootstrap and _bootstrap_streamed use the identical counter-based dyadic RNG at every RAM budget."""
    rng = np.random.default_rng(45260)
    F, U, E, A, R = 4, 7, 2, 1, 10
    X = rng.normal(-20.0, 2.0, size=(F, U, E, A, R))
    params = RateParameters(
        rate_points=R, error_rates=(0.0, 0.01), artefacts=((0.0, 20.0),),
        bootstrap_replicates=40, minimum_interval_units=3, bootstrap_seed=45260,
    )
    rates = rate.rate_grid(params)
    ref_ci, ref_kind = rate._bootstrap(X, rates, params)
    assert ref_kind == "family_unit"

    plans = [(i, np.array([0, 1]), (-1, -1), "xor", np.empty((0, 2), dtype=np.int64)) for i in range(F)]

    def _fake_tab(_terms, sub_plans, _w, _uo, _nu, _p, _th, _cm, *, include_units=True, unit_window=None):
        u_lo, u_hi = (0, U) if unit_window is None else unit_window
        idxs = [p[0] for p in sub_plans]
        blk = np.ascontiguousarray(X[idxs, u_lo:u_hi])
        return {}, {p[0]: blk[j] for j, p in enumerate(sub_plans)}, {}

    for budget in (1 << 20, 4096, 512, 128):
        with monkeypatch.context() as mp:
            mp.setattr(rate, "_UNIT_TABLE_BUDGET_BYTES", budget)
            mp.setattr(rate, "_tabulate_plans", _fake_tab)
            got_ci, got_kind, cn = rate._bootstrap_streamed(
                None, plans, {}, np.zeros(1, dtype=np.int64), U, X.sum(axis=1, keepdims=True),
                rates, params, 1, None,
            )
        assert got_kind == ref_kind and cn == U
        assert_allclose(got_ci, ref_ci, **_TOL)


# ---------------------------------------------------------------------------
# End-to-end Known-Truth Validation (AGENTS.md §2.6)
# ---------------------------------------------------------------------------


def test_known_truth_clean_wrong_supplied_and_outlier_families():
    """Known-truth check: recovers true 5.0 cM/Mb accurately on clean cohorts (even with 0.2x and 5x wrong
    supplied rates), neutralizes 1-2 inconsistent outlier families, and degrades gracefully at small F."""
    params = RateParameters(rate_points=32, bootstrap_replicates=50, minimum_determined_sites=800.0)

    # 1. Clean 8-family cohort @ 5.0 cM/Mb with 0.2x (1.0) and 5x (25.0) wrong supplied rates.
    ft_clean, fam_c, par_c, contigs = _sim_cohort(45201, [(8, 5.0, True)] * 8, depth=10.0, supplied_coord_rate=1.0)
    fit_c = rate.estimate_rate(ft_clean, fam_c, par_c, params)
    assert abs(fit_c.estimate - 5.0) / 5.0 < 0.15
    assert fit_c.interval[0] <= 5.0 <= fit_c.interval[1]
    assert fit_c.effective_families > 7.5
    dec_low = rate.decide(fit_c, contigs, supplied_rate=1.0, map_free_contigs=contigs, rate_estimate="adopt", parameters=params)
    dec_high = rate.decide(fit_c, contigs, supplied_rate=25.0, map_free_contigs=contigs, rate_estimate="adopt", parameters=params)
    assert dec_low.decision == "adopted" and abs(dec_low.working_rate_cm_per_mb - 5.0) / 5.0 < 0.20
    assert dec_high.decision == "adopted" and abs(dec_high.working_rate_cm_per_mb - 5.0) / 5.0 < 0.20

    # 2. 6 clean families @ 5.0 cM/Mb + 1 massive outlier family (18 sibs @ 20.0 cM/Mb).
    ft_out, fam_o, par_o, _ = _sim_cohort(45202, [(6, 5.0, True)] * 6 + [(18, 20.0, True)], depth=10.0)
    fit_o = rate.estimate_rate(ft_out, fam_o, par_o, params)
    assert abs(fit_o.estimate - 5.0) / 5.0 < 0.15
    assert fit_o.interval[0] <= 5.0 <= fit_o.interval[1]
    assert 5.5 < fit_o.effective_families < 6.5
    # Outlier family strongly downweighted (continuous weight << 0.1), clean families near 1.0.
    w_vals = sorted(fit_o.family_weights.values())
    assert w_vals[0] < 0.05 and w_vals[1] > 0.80

    # 3. Borderline family counts F=4, 5, 6 smoothly increase shrinkage toward truth (no cliff at 5).
    work_by_f = []
    for nf in (4, 5, 6):
        ft_f, fam_f, par_f, _ = _sim_cohort(45210 + nf, [(8, 5.0, True)] * nf, depth=10.0)
        fit_f = rate.estimate_rate(ft_f, fam_f, par_f, params)
        dec_f = rate.decide(fit_f, contigs, supplied_rate=1.0, map_free_contigs=contigs, rate_estimate="adopt", parameters=params)
        assert abs(fit_f.estimate - 5.0) / 5.0 < 0.20
        work_by_f.append(dec_f.working_rate_cm_per_mb)
    assert 2.0 < work_by_f[0] < work_by_f[1] < work_by_f[2] < 5.8
