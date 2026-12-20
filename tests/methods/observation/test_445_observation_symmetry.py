"""Regression & symmetry tests for v4.45.0 GAP-1:
- science/observation/ (A11-06, A11-08, A11-10, A11-13, A11-14, A39-08, A37-07)
- science/discovery/fixed_k/assign.py (A37-07 symmetric H4 Viterbi mirror invariance)
- science/relatedness/rate.py (A37-10 mirror-symmetric unit split & unit-canonical bootstrap)
- science/selection/{objective,release}.py (A37-12 optimal-claimer intersection & swap/mirror invariance)
- Numba kernel overload audit across all modified modules.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest
from support import rate_reference

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.core.kernels import declarations
from haplotype_reconstruction.science.discovery.fixed_k.assign import (
    assign as dk_assign,
)
from haplotype_reconstruction.science.discovery.fixed_k.assign import (
    _viterbi_12_fb_inplace,
    pair_indices,
)
from haplotype_reconstruction.science.discovery.fixed_k.workspace import FixedKWorkspace
from haplotype_reconstruction.science.discovery.parameters import FixedKModelParameters
from haplotype_reconstruction.science.observation.estimate import rate_grid, two_level_rate
from haplotype_reconstruction.science.observation.pilot import decode_units, pilot_block_indices
from haplotype_reconstruction.science.relatedness import rate as rel_rate
from haplotype_reconstruction.science.relatedness.parameters import FamilyParameters, RateParameters
from haplotype_reconstruction.science.relatedness.run import concatenate_terms, contig_terms
from haplotype_reconstruction.science.selection.fit import fit_fixed
from haplotype_reconstruction.science.selection.objective import (
    ContextFounders,
    _optimal_matching_support,
    matching_costs,
)
from haplotype_reconstruction.science.selection.parameters import PathReleaseParameters, SelectionParameters
from haplotype_reconstruction.science.selection.release import context_witnessed
from haplotype_reconstruction.science.selection.release import release as sel_release
from haplotype_reconstruction.science.shared.calibration import _cal_viterbi_12_fb, unknown_entry_cost
from haplotype_reconstruction.science.shared.cohort import leave_one_out_frequencies
from haplotype_reconstruction.science.shared.copying import COPYING_RATE
from haplotype_reconstruction.science.shared.copying_model import PreparedBlock
from haplotype_reconstruction.science.shared.observation import background_likelihoods

pytestmark = pytest.mark.method_unit("ob01")


def _flip_alleles(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr).copy()
    z, o = (out == 0), (out == 1)
    out[z], out[o] = 1, 0
    return out


# ---------------------------------------------------------------------------------------------
# 1. science/observation/ (A11-10, A11-06, A39-08, A11-13, A11-14, A11-08 / A37-07)
# ---------------------------------------------------------------------------------------------


def test_a11_10_pilot_block_indices_clamps_negative_and_empty():
    """A11-10: negative count or non-positive n_blocks must return empty int64 arrays, never slice from the end."""
    for n_blocks, count in [(10, -1), (10, -100), (10, 0), (0, 4), (0, -1), (-3, 4)]:
        got = pilot_block_indices("chr1", n_blocks, count)
        assert got.dtype == np.int64
        assert got.size == 0


def test_a11_06_a39_08_zero_gl_and_zero_rate_stay_finite_and_two_level_validates():
    """A11-06 & A39-08: zero-sum GL cells and incompatible zero-rate cells never poison unit_ll with -inf/NaN,
    and two_level_rate fails fast on non-finite unit inputs."""
    grid = rate_grid(1e-7, 0.3, 31)

    # Zero-GL observed cell alongside a valid cell -> zero-GL cell skipped cleanly, valid cell scored finitely.
    gl_zero = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=np.float64)
    obs_zero = np.array([[True, True]], dtype=bool)
    coh_zero = np.full((1, 2, 2), 0.25, dtype=np.float64)
    bg_zero = background_likelihoods(gl_zero, coh_zero)
    lat_zero = np.array([[0, 0]], dtype=np.int8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ll_z, c_z = decode_units(
            gl_zero, bg_zero, obs_zero, lat_zero,
            snps_per_bin=2, cohort=coh_zero, switch_penalty=1.0,
            unknown_entry=1.0, decode_rate=1e-6, grid=grid,
        )
        est = two_level_rate(ll_z, int(c_z.sum()), grid, fallback=1e-6)
    assert not caught
    assert c_z.tolist() == [1]
    assert np.all(np.isfinite(ll_z))
    assert math.isfinite(est.outlier_rate) and math.isfinite(est.gain)
    assert all(math.isfinite(v) for v in est.surface)

    # Valid discordant cell [1, 0, 0] against founder [1] at decode_rate=0.0 and grid[0]=0.0 -> 1e-300 floor.
    gl_disc = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float64)
    obs_disc = np.array([[True]], dtype=bool)
    coh_mono = np.array([[[0.0, 1.0]]], dtype=np.float64)  # bg == 0.0
    bg_mono = background_likelihoods(gl_disc, coh_mono)
    lat_alt = np.array([[1]], dtype=np.int8)
    grid_zero = np.array([0.0, 1e-6, 0.1], dtype=np.float64)
    ll_d, c_d = decode_units(
        gl_disc, bg_mono, obs_disc, lat_alt,
        snps_per_bin=1, cohort=coh_mono, switch_penalty=1.0,
        unknown_entry=10.0, decode_rate=0.0, grid=grid_zero,
    )
    assert c_d.tolist() == [1]
    assert np.all(np.isfinite(ll_d))
    # All rates see 0.0 -> floored at 1e-300.
    np.testing.assert_allclose(ll_d[0], np.full(3, math.log(1e-300)), rtol=1e-12, atol=1e-12)

    # Direct non-finite inputs to two_level_rate fail fast with ValueError.
    with pytest.raises(ValueError, match="finite"):
        two_level_rate(np.full((2, len(grid)), -np.inf), 10, grid, fallback=1e-6)
    nan_units = np.zeros((2, len(grid)), dtype=np.float64)
    nan_units[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        two_level_rate(nan_units, 10, grid, fallback=1e-6)


def test_a11_13_two_level_rate_zero_exp_newton_matches_reference_bisection():
    """A11-13: zero-exp safeguarded Newton matches 80-step bisection across extreme, tiny, tied & planted units."""
    rng = np.random.default_rng(44513)
    grid = rate_grid(1e-7, 0.3, 15)

    def ref_pair(ui, uj):
        low, high = 1e-12, 1.0 - 1e-12

        def deriv(pi):
            t = uj - ui
            out = np.empty_like(t)
            hi = t > 30.0
            e = np.exp(-t[hi])
            out[hi] = (1.0 - e) / (pi + (1.0 - pi) * e)
            x = np.exp(t[~hi])
            out[~hi] = (x - 1.0) / ((1.0 - pi) + pi * x)
            return float(out.sum())

        if deriv(low) <= 0.0:
            pi = low
        elif deriv(high) >= 0.0:
            pi = high
        else:
            for _ in range(80):
                mid = 0.5 * (low + high)
                if deriv(mid) > 0.0:
                    low = mid
                else:
                    high = mid
            pi = 0.5 * (low + high)
        a = ui + math.log1p(-pi)
        b = uj + math.log(pi)
        return float(np.sum(np.logaddexp(a, b))), pi

    x = np.linspace(-3.0, 3.0, len(grid))
    cases = [
        # Realistic smooth unimodal mixture
        -10.0 * (x[None, :] - rng.uniform(-2.0, 2.0, size=(200, 1))) ** 2 - 50.0,
        # Extreme log-likelihood ratios (|t| > 500)
        np.vstack([
            -500.0 * (x - (-2.5)) ** 2,
            -500.0 * (x - 2.5) ** 2,
            -400.0 * (x - (-2.0)) ** 2,
            -400.0 * (x - 2.0) ** 2,
        ]),
        # Tiny differences near float64 cancellation scale (~1e-12)
        -1e-12 * (x[None, :] - rng.uniform(-1.0, 1.0, size=(20, 1))) ** 2,
    ]
    from haplotype_reconstruction.science.observation.estimate import _scan_pairs

    log_step = math.log(grid[1]) - math.log(grid[0])
    first_idx, second_idx = np.triu_indices(len(grid), k=1)
    first_ro = np.ascontiguousarray(first_idx, dtype=np.int64)
    second_ro = np.ascontiguousarray(second_idx, dtype=np.int64)
    first_ro.flags.writeable = False
    second_ro.flags.writeable = False

    for units in cases:
        # 1. Exact pair-by-pair parity between zero-exp safeguarded Newton (_scan_pairs) and 80-step bisection.
        u_ro = np.ascontiguousarray(units, dtype=np.float64)
        u_ro.flags.writeable = False
        got_ll = np.empty(len(first_ro), dtype=np.float64)
        got_pi = np.empty(len(first_ro), dtype=np.float64)
        _scan_pairs(u_ro, first_ro, second_ro, got_ll, got_pi)

        est = two_level_rate(units, 50_000, grid, fallback=1e-6)
        single = units.sum(axis=0)
        j1 = int(np.argmax(single))
        best_ll = -math.inf
        best_pair = (0, 0, 0.0)
        for k_pair, (i, j) in enumerate(zip(first_idx, second_idx, strict=True)):
            ll, pi = ref_pair(units[:, int(i)], units[:, int(j)])
            np.testing.assert_allclose(got_ll[k_pair], ll, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(got_pi[k_pair], pi, rtol=1e-9, atol=1e-9)
            if ll > best_ll:
                best_ll = ll
                best_pair = (int(i), int(j), pi)
        if best_ll <= single[j1] + 1e-12:
            # Flat/near-flat reduction can leave ~1e-16 float noise; check gain near 0.
            np.testing.assert_allclose(est.gain, 0.0, rtol=0.0, atol=1e-10)
        else:
            # 2. Continuous 2D parabolic refinement (D03-59) stays within half a log-grid step of the discrete winner.
            i_b, j_b, _ = best_pair
            assert abs(math.log(est.outlier_rate) - math.log(grid[i_b])) <= 0.5 * log_step + 1e-9
            assert abs(math.log(est.unexplained_rate) - math.log(grid[j_b])) <= 0.5 * log_step + 1e-9
            assert est.outlier_rate < est.unexplained_rate
            assert 0.0 < est.unexplained_share < 1.0
            assert est.gain > 0.0


def test_a11_08_a37_07_pilot_decode_mirror_symmetry_negative_unknown_entry():
    """A11-08 & A37-07: pilot.decode_units is strictly chromosome-mirror invariant when unknown_entry < 0."""
    rng = np.random.default_rng(44507)
    grid = rate_grid(1e-7, 0.3, 11)

    # Exact A11-08 repro: ue = -2.0, c1 = 0.5 (previously cells_fwd=[4,0,0,8] vs cells_rev=[4,4,4,12]).
    n_samples, k_founders, n_sites = 4, 3, 16
    gl = rng.uniform(0.05, 1.0, size=(n_samples, n_sites, 3))
    gl /= gl.sum(axis=-1, keepdims=True)
    obs = np.ones((n_samples, n_sites), dtype=bool)
    cohort = np.full((n_samples, n_sites, 2), 0.25, dtype=np.float64)
    latent = rng.integers(0, 2, size=(k_founders, n_sites), dtype=np.int8)
    gl[0, :4] = [0.99, 0.005, 0.005]
    latent[0, :4] = 0
    gl[0, 4:] = [0.005, 0.99, 0.005]
    latent[:, 4:] = 0
    bg = background_likelihoods(gl, cohort)

    for ue in (-10.832, -2.0, -0.5, 0.0, 1.5):
        for c1 in (0.0, 0.5, 3.0):
            ll_f, c_f = decode_units(
                gl, bg, obs, latent, snps_per_bin=4, cohort=cohort,
                switch_penalty=c1, unknown_entry=ue, decode_rate=1e-6, grid=grid,
            )
            ll_r, c_r = decode_units(
                np.ascontiguousarray(gl[:, ::-1]), np.ascontiguousarray(bg[:, ::-1]),
                np.ascontiguousarray(obs[:, ::-1]), np.ascontiguousarray(latent[:, ::-1]),
                snps_per_bin=4, cohort=np.ascontiguousarray(cohort[:, ::-1]),
                switch_penalty=c1, unknown_entry=ue, decode_rate=1e-6, grid=grid,
            )
            np.testing.assert_array_equal(c_f, c_r)
            np.testing.assert_allclose(ll_f, ll_r, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# 2. science/discovery/fixed_k/assign.py (A37-07)
# ---------------------------------------------------------------------------------------------


def test_a37_07_fixed_k_assign_mirror_and_calibration_parity():
    """A37-07: fixed_k.assign matches calibration.py's symmetric add_pen/drop_pen convention and eliminates
    the 3.002-nat chromosome-mirror break at K=15, w=0.5, gap=0.6 M (ue = -10.832)."""
    k = 15
    hap = np.zeros((k, 8), dtype=np.int64)
    for r in range(k):
        for s in range(4):
            hap[r, s] = (r >> s) & 1
    morgans = np.array([0.0, 0.0, 0.0, 0.0, 0.6, 0.6, 0.6, 0.6], dtype=np.float64)
    intervals = np.diff(morgans)
    gl = np.zeros((2, 8, 3), dtype=np.float64)
    gl[:, :4] = [0.99, 0.005, 0.005]
    gl[:, 4:] = [0.001, 0.001, 0.998]
    obs = np.ones((2, 8), dtype=bool)
    coh = np.zeros((2, 8, 2), dtype=np.float64)
    coh[:, :4] = [0.006, 0.988]
    coh[:, 4:] = [0.005, 0.990]

    w = 0.5
    mcfg = FixedKModelParameters()
    ws_o = FixedKWorkspace(gl, obs, mcfg, bin_reset=0.5, cohort=coh, intervals=intervals, unknown_copy_mass=w)
    ws_r = FixedKWorkspace(
        np.ascontiguousarray(gl[:, ::-1, :]), np.ascontiguousarray(obs[:, ::-1]), mcfg, bin_reset=0.5,
        cohort=np.ascontiguousarray(coh[:, ::-1, :]), intervals=np.ascontiguousarray(intervals[::-1]),
        unknown_copy_mass=w,
    )
    assert ws_o.unknown_entry(k) < -10.0  # triggers the c1 + ue < 0 regime
    res_o = dk_assign(ws_o, hap, with_bins=True)
    res_r = dk_assign(ws_r, np.ascontiguousarray(hap[:, ::-1]), with_bins=True)
    assert abs(float(res_o[1].sum()) - float(res_r[1].sum())) < 1e-12
    np.testing.assert_array_equal(res_o[2], res_r[2])
    assert res_o[3].seg_a.tolist() == res_r[3].seg_a.tolist()[::-1]
    assert res_o[3].seg_b.tolist() == res_r[3].seg_b.tolist()[::-1]

    # Exact parity between _viterbi_12_fb_inplace and calibration._cal_viterbi_12_fb across signs of ue,
    # plus exact reversal symmetry on randomized multi-bin problems.
    def _fk_viterbi_fb(emissions, first_i, second_i, pens_arr, ue_val, k_val):
        n_st, n_b = emissions.shape
        em_t = np.ascontiguousarray(emissions.T, dtype=np.float64)
        a_t = np.empty((n_b, n_st), dtype=np.float64)
        b_t = np.empty((n_b, n_st), dtype=np.float64)
        v = _viterbi_12_fb_inplace(
            em_t, first_i, second_i, pens_arr, float(ue_val), int(k_val), a_t, b_t,
            np.empty(k_val), np.empty(k_val), np.empty(n_st), np.empty(k_val), np.empty(k_val),
        )
        a_out, b_out = a_t.T.copy(), b_t.T.copy()
        return a_out, b_out, a_out + b_out, v

    rng = np.random.default_rng(44537)
    for k_t in (1, 4, 15, 30):
        n_bins = 5
        n_pairs = k_t * (k_t + 1) // 2
        n_states = n_pairs + k_t + 1
        em = rng.uniform(-12.0, -0.1, size=(n_states, n_bins))
        pens = rng.uniform(0.0, 12.0, size=n_bins - 1)
        first, second = pair_indices(k_t)
        first_w = first.copy()
        second_w = second.copy()
        for ue in (unknown_entry_cost(k_t, 0.5), -10.832, 0.0, 4.5):
            a_fk, b_fk, m_fk, v_fk = _fk_viterbi_fb(em, first, second, pens, ue, k_t)
            # Calibration kernel exact parity
            a_cal = np.empty((n_states, n_bins), dtype=np.float64)
            b_cal = np.empty((n_states, n_bins), dtype=np.float64)
            v_cal = _cal_viterbi_12_fb(
                em, first_w, second_w, pens, ue, k_t, a_cal, b_cal,
                np.empty(k_t), np.empty(k_t), np.empty(n_states), np.empty(k_t), np.empty(k_t),
            )
            np.testing.assert_allclose(v_fk, v_cal, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(m_fk, a_cal + b_cal, rtol=1e-12, atol=1e-12)
            # Mirror reversal invariance
            _, _, m_rev, v_rev = _fk_viterbi_fb(
                np.ascontiguousarray(em[:, ::-1]), first, second, np.ascontiguousarray(pens[::-1]), ue, k_t
            )
            np.testing.assert_allclose(v_fk, v_rev, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(m_fk, m_rev[:, ::-1], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# 3. science/relatedness/rate.py (A37-10)
# ---------------------------------------------------------------------------------------------


def _forward_only_contig_ll(em, x, c, rho, ell, xor, eps):
    """Independent forward-only whole-contig log-likelihood reference for exact sum-preservation checks.

    A10-B10: the label-free (`xor=True`) model uses the exact 3-state IBD Markov lumping
    (IBD in {0, 1, 2}, stationary pi = (1/4, 1/2, 1/4), single-parent flip f = 0.5*(1 - exp(-4*c*d))).
    """
    n = len(x)
    K = 3 if xor else 4
    pi = np.array([0.25, 0.5, 0.25]) if xor else np.full(4, 0.25)
    if rho == 0.0:
        k = 0.0
        pin = 0.0
    else:
        k = rho + 1.0 / ell
        pin = rho / k
    a = np.empty((K, 2), dtype=np.float64)
    ll = 0.0
    for site in range(n):
        e = em[site, :3].copy() if xor else em[site, :4].copy()
        bar = float(np.dot(pi, e))
        if eps > 0.0:
            e = (1.0 - eps) * e + eps * bar
        if site == 0:
            a[:, 0] = pi * (1.0 - pin) * e
            a[:, 1] = pi * pin * bar
        else:
            d = max(0.0, float(x[site] - x[site - 1]))
            f = 0.5 * (1.0 - math.exp(-4.0 * c * d))
            g = 1.0 - f
            if xor:
                gg = g * g
                ff = f * f
                fg = f * g
                # T[i, j] = P(Z_t = j | Z_{t-1} = i), forward uses T.T @ a
                T = np.array([[gg, 2.0 * fg, ff], [fg, ff + gg, fg], [ff, 2.0 * fg, gg]])
                b = T.T @ a
            else:
                P1 = np.array([[g, f], [f, g]])
                P = np.kron(P1, P1)
                b = P @ a
            if pin == 0.0:
                a[:, 0] = b[:, 0] * e
                a[:, 1] = 0.0
            else:
                q = math.exp(-k * d)
                p01 = pin * (1.0 - q)
                p11 = pin + (1.0 - pin) * q
                n0 = b[:, 0] * (1.0 - p01) + b[:, 1] * (1.0 - p11)
                n1 = b[:, 0] * p01 + b[:, 1] * p11
                a[:, 0] = n0 * e
                a[:, 1] = n1 * bar
        tot = float(a.sum())
        ll += math.log(tot)
        a /= tot
    return ll


def test_a37_10_rate_chain_and_pair_tables_mirror_and_sum_preservation():
    """A37-10: the rate chain (plain oracle; the shipped windowed kernel is held to it in
    relatedness/test_450_rate_window_oracle.py) preserves contig sums and is mirror-invariant per unit."""
    rng = np.random.default_rng(44510)
    n, n_units = 60, 4
    pos = np.sort(rng.uniform(1e4, 1e8, size=n))
    pos_rev = np.ascontiguousarray(pos[-1] + pos[0] - pos[::-1])
    unit = np.repeat(np.arange(n_units, dtype=np.int64), n // n_units)
    unit_rev = np.ascontiguousarray((n_units - 1) - unit[::-1])
    em = rng.uniform(0.05, 1.0, size=(n, 4))
    em_rev = np.ascontiguousarray(em[::-1])

    for xor in (False, True):
        for rho, ell in ((0.0, 20_000.0), (2e-6, 150_000.0)):
            for eps in (0.0, 0.02):
                out_f = np.zeros(n_units, dtype=np.float64)
                out_r = np.zeros(n_units, dtype=np.float64)
                ll_f = rate_reference.chain_loglik(em, pos, unit, n, 2.5e-8, rho, ell, xor, eps, out_f)
                ll_r = rate_reference.chain_loglik(em_rev, pos_rev, unit_rev, n, 2.5e-8, rho, ell, xor, eps, out_r)
                ref_ll = _forward_only_contig_ll(em, pos, 2.5e-8, rho, ell, xor, eps)
                # Exact contig sum preservation
                np.testing.assert_allclose(out_f.sum(), ref_ll, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(ll_f, ref_ll, rtol=1e-12, atol=1e-12)
                # Exact per-unit mirror invariance
                np.testing.assert_allclose(out_f, out_r[::-1], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(ll_f, ll_r, rtol=1e-12, atol=1e-12)


def test_a37_10_estimate_rate_full_mirror_swap_and_sample_perm_invariance():
    """A37-10 end-to-end repro (fuzz_01c_rate): per-unit profiles and 95% bootstrap CI are invariant under
    chromosome mirror, 0/1 REF/ALT swap, and sample permutation."""
    rng = np.random.default_rng(777)
    n_sites = 200
    p_afs = rng.uniform(0.25, 0.75, size=n_sites)
    pos = np.linspace(10_000, 400_000_000, n_sites).astype(np.int64)
    gmap = ChromosomeGeneticMap(
        contig="chr1",
        positions_bp=np.array([float(pos[0]), float(pos[-1])]),
        map_cm=np.array([0.0, 500.0]),
        default_rate_cm_per_mb=1.25,
    )
    coords = gmap.cumulative_morgans(pos)

    def sim_hap():
        return (rng.random(n_sites) < p_afs).astype(np.int8)

    def meiosis(h0, h1):
        dm = np.diff(coords)
        rec = rng.random(n_sites - 1) < 0.5 * (1.0 - np.exp(-2.0 * dm))
        phase = np.concatenate([[rng.integers(0, 2)], np.cumsum(rec) % 2])
        return np.where(phase == 0, h0, h1)

    haps = []
    for _ in range(3):
        p1a, p1b = sim_hap(), sim_hap()
        p2a, p2b = sim_hap(), sim_hap()
        haps.extend([(p1a, p1b), (p2a, p2b)])
        for _ in range(6):
            haps.append((meiosis(p1a, p1b), meiosis(p2a, p2b)))
    n_samples = len(haps)
    gt = np.array([a + b for a, b in haps], dtype=np.int8)
    depth = rng.poisson(20.0, size=(n_samples, n_sites))
    eps = 0.005
    p_alt = np.where(gt == 0, eps, np.where(gt == 2, 1.0 - eps, 0.5))
    alt = rng.binomial(depth, p_alt)
    ref = depth - alt
    gl = np.ones((n_samples, n_sites, 3), dtype=np.float64)
    obs = depth > 0
    for g_idx, pg in enumerate([eps, 0.5, 1.0 - eps]):
        gl[..., g_idx] = alt * np.log(pg) + ref * np.log(1.0 - pg)
    gl = np.exp(gl - gl.max(axis=2, keepdims=True))
    gl /= gl.sum(axis=2, keepdims=True)
    gl[~obs] = 1.0 / 3.0

    class _Ev:
        def __init__(self, sids, p_bp, g_l, ob):
            self.sample_ids = tuple(sids)
            self.positions = p_bp
            self.likelihoods = g_l
            self.observed = ob
            coh, loo = leave_one_out_frequencies(g_l, ob, len(p_bp), full_cohort=True)
            self.cohort_frequencies = coh
            self.loo_frequencies = loo
            self.read_sharing_range = 0
            self.read_sharing_status = "none_detected"
            self.read_sharing_reach = 0

    sids = tuple(f"S{i:02d}" for i in range(n_samples))
    fparams = FamilyParameters(support_unit_morgans=0.5, support_tail_morgans=0.25)
    fam = np.zeros(n_samples, dtype=np.int64)
    parents_list = []
    fi = 0
    for blk in range(3):
        base = blk * 8
        fam[base] = fi
        parents_list.append([-1, -1])
        fi += 1
        fam[base + 1] = fi
        parents_list.append([-1, -1])
        fi += 1
        fam[base + 2 : base + 8] = fi
        parents_list.append([base, base + 1])
        fi += 1
    parents = np.array(parents_list, dtype=np.int64)

    ct_o = contig_terms(_Ev(sids, pos, gl, obs), gmap, fparams, outlier_rate=0.005)
    ft_o = concatenate_terms(sids, ("chr1",), (ct_o,), fparams)

    pos_rev = int(pos[-1]) + int(pos[0]) - pos[::-1]
    gmap_rev = ChromosomeGeneticMap(
        contig="chr1",
        positions_bp=(float(pos[0]) + float(pos[-1]) - gmap.positions_bp[::-1]),
        map_cm=(gmap.map_cm[-1] - gmap.map_cm[::-1]),
        default_rate_cm_per_mb=gmap.default_rate_cm_per_mb,
    )
    ct_r = contig_terms(
        _Ev(sids, pos_rev, np.ascontiguousarray(gl[:, ::-1, :]), np.ascontiguousarray(obs[:, ::-1])),
        gmap_rev, fparams, outlier_rate=0.005,
    )
    ft_r = concatenate_terms(sids, ("chr1",), (ct_r,), fparams)

    ct_s = contig_terms(_Ev(sids, pos, np.ascontiguousarray(gl[..., ::-1]), obs), gmap, fparams, outlier_rate=0.005)
    ft_s = concatenate_terms(sids, ("chr1",), (ct_s,), fparams)

    perm = rng.permutation(n_samples)
    inv_perm = np.argsort(perm)
    fam_p = fam[perm]
    parents_p = np.where(parents >= 0, inv_perm[np.maximum(parents, 0)], -1)
    ct_p = contig_terms(_Ev([sids[i] for i in perm], pos, gl[perm], obs[perm]), gmap, fparams, outlier_rate=0.005)
    ft_p = concatenate_terms(tuple(sids[i] for i in perm), ("chr1",), (ct_p,), fparams)

    rparams = RateParameters(bootstrap_replicates=100, minimum_interval_units=3, minimum_determined_sites=20.0)
    ro = rel_rate.estimate_rate(ft_o, fam, parents, rparams)
    rr = rel_rate.estimate_rate(ft_r, fam, parents, rparams)
    rs = rel_rate.estimate_rate(ft_s, fam, parents, rparams)
    rp = rel_rate.estimate_rate(ft_p, fam_p, parents_p, rparams)

    assert ro.interval_kind == "family_unit"
    # Per-unit profiles match to < 1e-12 under chromosome mirror (was 3.52-4.43 nats!).
    for fo, fr in zip(ro.families, rr.families, strict=True):
        if fo.units is not None:
            assert fr.units is not None
            np.testing.assert_allclose(fo.units, fr.units[::-1], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(fo.table, fr.table, rtol=1e-12, atol=1e-12)
    # Point estimates and 95% bootstrap CIs match identically across mirror, 0/1 swap, and sample perm!
    for other in (rr, rs, rp):
        np.testing.assert_allclose(ro.estimate, other.estimate, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ro.interval, other.interval, rtol=1e-12, atol=1e-12)

    # Also test direct _bootstrap invariance under arbitrary unit permutation/reversal + family permutation.
    r_grid = rel_rate.rate_grid(RateParameters(rate_points=20))
    X_boot = rng.normal(-20.0, 3.0, size=(4, 6, 1, 1, 20))
    rp_boot = RateParameters(rate_points=20, bootstrap_replicates=60, minimum_interval_units=3)
    ci_orig, kind_orig = rel_rate._bootstrap(X_boot, r_grid, rp_boot)
    u_perm = rng.permutation(6)
    f_perm = rng.permutation(4)
    ci_rev, kind_rev = rel_rate._bootstrap(X_boot[:, ::-1], r_grid, rp_boot)
    ci_both, kind_both = rel_rate._bootstrap(X_boot[f_perm][:, u_perm], r_grid, rp_boot)
    assert kind_orig == kind_rev == kind_both == "family_unit"
    np.testing.assert_allclose(ci_orig, ci_rev, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ci_orig, ci_both, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# 4. science/selection/{objective,release}.py (A37-12)
# ---------------------------------------------------------------------------------------------


def test_a37_12_optimal_matching_support_matches_brute_force_enumeration():
    """Verify _optimal_matching_support against brute-force enumeration of ALL size-m minimum-cost matchings."""
    rng = np.random.default_rng(44512)
    for _trial in range(30):
        f_count = int(rng.integers(1, 5))
        k = int(rng.integers(1, 5))
        # Small integer costs to create frequent multi-way ties and alternating cycles.
        cost = rng.integers(0, 4, size=(f_count, k)).astype(np.float64)
        sizes = matching_costs(cost)
        for m in range(len(sizes)):
            opt_total, assignment = sizes[m]
            always_got, claimers_got = _optimal_matching_support(cost, assignment, opt_total)

            # Brute-force enumerate all size-m matchings with cost within 1e-9 of opt_total.
            opt_matchings = []
            for f_sub in itertools.combinations(range(f_count), m):
                for r_sub in itertools.permutations(range(k), m):
                    tot = sum(cost[f, r] for f, r in zip(f_sub, r_sub, strict=True))
                    if tot <= opt_total + 1e-9:
                        opt_matchings.append(list(zip(f_sub, r_sub, strict=True)))
            assert len(opt_matchings) >= 1
            always_ref = np.array(
                [all(any(r == row for _, r in match) for match in opt_matchings) for row in range(k)],
                dtype=bool,
            )
            claimers_ref = tuple(
                tuple(sorted({f for match in opt_matchings for f, r in match if r == row}))
                for row in range(k)
            )
            np.testing.assert_array_equal(always_got, always_ref)
            assert claimers_got == claimers_ref


def test_a37_12_context_witnessed_and_release_swap_mirror_and_perm_invariant():
    """A37-12: tied context claimers intersect witnesses across all optimal matchings so context_witnessed
    and selection.release are strictly invariant to 0/1 swap, chromosome mirror, and founder/row permutation."""
    # Exact fuzz_02c_selection repro + shared agreed witnessed site (site 2) that MUST still be rescued!
    cf_founders = np.array(
        [
            [0, 1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    cf_witness = np.array(
        [
            [True, False, True, False, False, False],
            [False, True, True, False, False, False],
        ],
        dtype=bool,
    )
    panel1 = np.array([[0, 0, 0, 0, 0, 0]], dtype=np.int64)
    sf = np.full(6, 0.5, dtype=np.float64)

    ctx_o = ContextFounders(cf_founders, site_frequency=sf)
    w_o = context_witnessed(panel1, ctx_o, cf_witness)
    # Sites 0 and 1 disagree/unwitnessed on one optimal claimer -> withheld; site 2 witnessed by BOTH -> rescued!
    np.testing.assert_array_equal(w_o, np.array([[False, False, True, False, False, False]]))

    ctx_s = ContextFounders(_flip_alleles(cf_founders), site_frequency=1.0 - sf)
    w_s = context_witnessed(_flip_alleles(panel1), ctx_s, cf_witness)
    ctx_r = ContextFounders(np.ascontiguousarray(cf_founders[:, ::-1]), site_frequency=np.ascontiguousarray(sf[::-1]))
    w_r = context_witnessed(
        np.ascontiguousarray(panel1[:, ::-1]), ctx_r, np.ascontiguousarray(cf_witness[:, ::-1])
    )[:, ::-1]
    ctx_fp = ContextFounders(np.ascontiguousarray(cf_founders[::-1]), site_frequency=sf)
    w_fp = context_witnessed(panel1, ctx_fp, np.ascontiguousarray(cf_witness[::-1]))

    np.testing.assert_array_equal(w_o, w_s)
    np.testing.assert_array_equal(w_o, w_r)
    np.testing.assert_array_equal(w_o, w_fp)
    # ContextFounders.matched returns BOTH optimal claimers symmetrically across all axes.
    assert ctx_o.matched(panel1) == [(0, 0), (1, 0)]
    assert ctx_s.matched(_flip_alleles(panel1)) == [(0, 0), (1, 0)]
    assert ctx_r.matched(np.ascontiguousarray(panel1[:, ::-1])) == [(0, 0), (1, 0)]

    # End-to-end sel_release with 1-supporter panel needing witness rescue:
    gl1 = np.full((2, 6, 3), 1.0 / 3.0)
    gl1[0, :] = [0.9999, 0.00005, 0.00005]
    obs1 = np.ones((2, 6), dtype=bool)
    obs1[1] = False
    coh1 = np.full((2, 6, 2), 0.25)
    scfg = SelectionParameters()
    rcfg = PathReleaseParameters()
    pb_o = PreparedBlock(gl1, obs1, np.full(5, 1e-4), COPYING_RATE, 0.01, cohort=coh1)
    pb_s = PreparedBlock(np.ascontiguousarray(gl1[..., ::-1]), obs1, np.full(5, 1e-4), COPYING_RATE, 0.01,
                         cohort=np.ascontiguousarray(coh1[..., ::-1]))
    pb_r = PreparedBlock(np.ascontiguousarray(gl1[:, ::-1, :]), np.ascontiguousarray(obs1[:, ::-1]),
                         np.full(5, 1e-4), COPYING_RATE, 0.01, cohort=np.ascontiguousarray(coh1[:, ::-1, :]))
    r_o = sel_release(fit_fixed(panel1, None, pb_o, scfg.search), pb_o, rcfg, context=ctx_o, witness=cf_witness)
    r_s = sel_release(
        fit_fixed(_flip_alleles(panel1), None, pb_s, scfg.search), pb_s, rcfg, context=ctx_s, witness=cf_witness
    )
    r_r = sel_release(
        fit_fixed(np.ascontiguousarray(panel1[:, ::-1]), None, pb_r, scfg.search), pb_r, rcfg,
        context=ctx_r, witness=np.ascontiguousarray(cf_witness[:, ::-1]),
    )
    np.testing.assert_array_equal(r_o.calls, _flip_alleles(r_s.calls))
    np.testing.assert_array_equal(r_o.calls, r_r.calls[:, ::-1])
    assert r_o.calls[0].tolist() == [-1, -1, 0, -1, -1, -1]

    # Ambiguous free vs claimed row (1 founder equidistant to 2 rows): neither row is always claimed -> all False.
    f_one = np.array([[0, 0, 0, 0]], dtype=np.int64)
    p_two = np.array([[0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.int64)
    w_one = np.ones((1, 4), dtype=bool)
    ctx_amb = ContextFounders(f_one)
    assert not context_witnessed(p_two, ctx_amb, w_one).any()
    assert not context_witnessed(_flip_alleles(p_two), ContextFounders(_flip_alleles(f_one)), w_one).any()
    assert not context_witnessed(
        np.ascontiguousarray(p_two[:, ::-1]), ContextFounders(np.ascontiguousarray(f_one[:, ::-1])), w_one
    ).any()


# ---------------------------------------------------------------------------------------------
# 5. Numba kernel overload audit across all GAP-1 modified modules
# ---------------------------------------------------------------------------------------------


def test_gap1_numba_overloads_fully_declared():
    """Every compiled Numba overload across all GAP-1 modified modules must be declared (undeclared == set())."""
    watched = {
        "haplotype_reconstruction.science.observation.estimate",
        "haplotype_reconstruction.science.observation.pilot",
        "haplotype_reconstruction.science.discovery.fixed_k.assign",
        "haplotype_reconstruction.science.relatedness.rate",
        "haplotype_reconstruction.science.selection.objective",
    }
    undeclared = set()
    for decl in declarations():
        if decl.module not in watched:
            continue
        declared = set(decl.overloads)
        for sig in decl.dispatcher.signatures:
            if sig not in declared:
                undeclared.add((decl.module, decl.function, sig))
    assert undeclared == set(), f"Undeclared compiled Numba overloads: {undeclared}"
