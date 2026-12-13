"""Simultaneous full-K Quasi-Poisson founder read-yield estimator and loss-only refit (FR10).

Estimates per-founder relative read yield ``rho[f, s]`` in ``[YIELD_RHO_FLOOR, 1.0]`` purely from
total read depth ``DP[n, s] = REF + ALT`` and painted founder labels, using simultaneous K-founder
Poisson EM over multi-scale physical windows ``YIELD_WINDOWS_BP`` with exact across-sample residual
Pearson dispersion ``phi_resid`` and an omnibus Quasi-Poisson F-test (Bonferroni-adjusted across
windows to ``YIELD_F_ALPHA / len(YIELD_WINDOWS_BP)``).

Because total depth ``REF + ALT`` is bit-identical under swapping REF and ALT, the yield estimates,
dispersion, F-statistics, and active-site mask are bit-identical under ``0/1`` swap. Work per site is
strictly ``O(N * YIELD_EM_ITERS + K)`` (linear in ``K``, scaling cleanly to ``K = 30``).

At F-test-active sites not already gated by Front-1A ``site_miss`` (loss, conversion, or misfit), the
loss-only founder refit re-evaluates ONLY depressed-yield founders (``rho < YIELD_LOSS_THRESHOLD``)
under the ordered read-yield observation law (``science.shared.yield_loss``), holding intact founders
fixed at their primary refit alleles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import prange, types
from numpy.typing import NDArray
from scipy.stats import f as f_dist

from ...core.kernels import bounded_team, kernel
from ..shared.cohort import gather_laws
from ..shared.parameters import RELEASE_LOG_ODDS
from ..shared.yield_loss import ordered_yield_mixed_logs, sample_read_scalars
from .parameters import (
    REFIT_TIE_QUANTUM,
    YIELD_DEPTH_FLOOR,
    YIELD_EM_ITERS,
    YIELD_F_ALPHA,
    YIELD_LOSS_THRESHOLD,
    YIELD_MIN_EXPOSURE,
    YIELD_PRIOR_ALPHA,
    YIELD_REF_QUANTILE,
    YIELD_REFIT_SWEEPS,
    YIELD_RHO_CEILING,
    YIELD_RHO_FLOOR,
    YIELD_WINDOWS_BP,
)

__all__ = [
    "ComponentYieldEstimate",
    "contig_depth_profile",
    "estimate_component_yields",
    "refit_yield_loss",
]

_F = types.float64
_I64 = types.int64
_I32 = types.int32
_INV_TOL = 1e-12


def _ro(dtype, ndim: int):
    return types.Array(dtype, ndim, "C", readonly=True, aligned=True)


def _frozen(array: np.ndarray, dtype) -> np.ndarray:
    arr = np.ascontiguousarray(array, dtype=dtype)
    view = arr.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True)
class ComponentYieldEstimate:
    """Sparse per-component founder read-yield estimates and site-level Quasi-Poisson diagnostics.

    active_sites: ascending int64[A] component-panel column indices passing the Bonferroni F-test.
    rho_loss: float64[K, A] loss-clamped relative founder read yields in [YIELD_RHO_FLOOR, 1.0].
    pval: float64[L] smallest omnibus F-test p-value across windows (1.0 when untested).
    phi: float64[L] across-sample residual Pearson dispersion (>= 1.0) of the selected window.
    f_stat: float64[L] omnibus Quasi-Poisson F-statistic of the selected window.
    """

    active_sites: NDArray[np.int64]
    rho_loss: NDArray[np.float64]
    pval: NDArray[np.float64]
    phi: NDArray[np.float64]
    f_stat: NDArray[np.float64]


@kernel(
    overloads=((_ro(_I32, 3), _ro(types.bool_, 1), _F),),
    cache=True,
    parallel=True,
    nogil=True,
)
def _sample_site_depths(counts, excluded, depth_floor):
    """Exact int64 sample mean depths mu[N] and non-excluded per-site total depth site_dp[L_ev].

    Parallel over samples for mu and over sites for site_dp (fixed 0..N-1 summation order: bit-identical
    under 0/1 swap and invariant to thread count).
    """
    n_samples, n_sites, _ = counts.shape
    mu = np.empty(n_samples, dtype=np.float64)
    inv_sites = 1.0 / float(n_sites)
    for n in prange(n_samples):
        total = np.int64(0)
        for s in range(n_sites):
            total += np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
        mean_dp = float(total) * inv_sites
        mu[n] = mean_dp if mean_dp >= depth_floor else depth_floor

    site_dp = np.empty(n_sites, dtype=np.int64)
    for s in prange(n_sites):
        total = np.int64(0)
        for n in range(n_samples):
            if not excluded[n]:
                total += np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
        site_dp[s] = total
    return mu, site_dp


def contig_depth_profile(
    counts: np.ndarray,
    excluded: np.ndarray,
    *,
    depth_floor: float = YIELD_DEPTH_FLOOR,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute contig-wide per-sample mean depths ``mu[N]``, non-excluded site depth sums ``site_dp[L_ev]``,
    and the normalization denominator ``denom = sum_{n not excluded} mu[n]`` directly from int32 counts.
    """
    counts_a = np.asarray(counts)
    excl_a = np.asarray(excluded, dtype=np.bool_)
    n_samples, n_sites = counts_a.shape[0], counts_a.shape[1]
    if n_samples == 0 or n_sites == 0:
        return (
            np.full(n_samples, float(depth_floor), dtype=np.float64),
            np.zeros(n_sites, dtype=np.int64),
            0.0,
        )
    with bounded_team(max(n_samples, n_sites)):
        mu, site_dp = _sample_site_depths(
            _frozen(counts_a, np.int32),
            _frozen(excl_a, np.bool_),
            float(depth_floor),
        )
    denom = float(mu[~excl_a].sum()) if np.any(~excl_a) else 0.0
    return mu, site_dp, denom


@kernel(
    overloads=((_ro(_I32, 3), _ro(_I64, 1), _ro(_I64, 1), _F, _ro(_I64, 1), _I64),),
    cache=True,
    parallel=True,
    nogil=True,
)
def _windowed_dp_from_counts(counts, site_indices, site_dp, denom, positions, half_bp):
    """Exact O(N * m) physical-window depth sums W_O[N, m] and expected-scale sums W_C[m] via int64 prefix sums.

    Parallel over samples n; exact integer prefix sums eliminate floating-point cancellation across long contigs
    and guarantee bit-identical output under 0/1 REF/ALT swap.
    """
    n_samples = counts.shape[0]
    m = site_indices.shape[0]
    inv_denom = 1.0 / denom
    W_O = np.empty((n_samples, m), dtype=np.float64)
    W_C = np.empty(m, dtype=np.float64)

    if half_bp <= 0:
        for s in range(m):
            W_C[s] = float(site_dp[site_indices[s]]) * inv_denom
        for n in prange(n_samples):
            for s in range(m):
                c = site_indices[s]
                W_O[n, s] = float(np.int64(counts[n, c, 0]) + np.int64(counts[n, c, 1]))
        return W_O, W_C

    lo = np.empty(m, dtype=np.int64)
    hi = np.empty(m, dtype=np.int64)
    left = 0
    right = 0
    for s in range(m):
        ps = positions[s]
        while left < m and positions[left] < ps - half_bp:
            left += 1
        while right < m and positions[right] <= ps + half_bp:
            right += 1
        lo[s] = left
        hi[s] = right

    pref_c = np.empty(m + 1, dtype=np.int64)
    pref_c[0] = 0
    acc_c = np.int64(0)
    for s in range(m):
        acc_c += site_dp[site_indices[s]]
        pref_c[s + 1] = acc_c
    for s in range(m):
        W_C[s] = float(pref_c[hi[s]] - pref_c[lo[s]]) * inv_denom

    for n in prange(n_samples):
        pref = np.empty(m + 1, dtype=np.int64)
        pref[0] = 0
        acc = np.int64(0)
        for s in range(m):
            c = site_indices[s]
            acc += np.int64(counts[n, c, 0]) + np.int64(counts[n, c, 1])
            pref[s + 1] = acc
        for s in range(m):
            W_O[n, s] = float(pref[hi[s]] - pref[lo[s]])
    return W_O, W_C


@kernel(
    overloads=(
        (
            _ro(_F, 2),          # W_O [N, m]
            _ro(_F, 1),          # mu [N]
            _ro(_F, 1),          # W_C [m]
            _ro(_I64, 2),        # x0 [N, B]
            _ro(_I64, 2),        # x1 [N, B]
            _ro(_I64, 1),        # site_bin [m]
            _ro(types.bool_, 1), # excluded [N]
            _I64,                # K
            _I64,                # em_iters
            _F,                  # prior_alpha
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _founder_yield_em(W_O, mu, W_C, x0, x1, site_bin, excluded, K, em_iters, prior_alpha):
    """Simultaneous full-K Quasi-Poisson EM per site with exact rank degrees of freedom, residual dispersion
    phi_resid, omnibus F-stat, and isolated size-2 bipartite pair indicator.

    Computes active founder exposures ``H[f] > 1e-9`` first, then runs an iterative Parity Union-Find strictly
    over active-founder edges ``(H[a] > 1e-9 and H[c] > 1e-9)`` so inactive founders cannot bridge active
    components, yielding the exact unsigned incidence-matrix rank ``rank = k_act - n_bip`` and flagging
    founders belonging to an isolated size-2 bipartite pair (whose individual yields are unidentifiable).
    Parallel over independent sites s in prange(m) with fixed 0..N-1 sample summation order: strictly
    O(N * em_iters + K) per site (linear in K, tested to K = 30), core-count invariant, and bit-identical
    under 0/1 REF/ALT swap.
    """
    n_samples, m = W_O.shape
    n_bins = x0.shape[1]
    rho_reg = np.ones((K, m), dtype=np.float64)
    f_stat = np.zeros(m, dtype=np.float64)
    df1_out = np.zeros(m, dtype=np.int32)
    df2_out = np.zeros(m, dtype=np.int32)
    phi_out = np.ones(m, dtype=np.float64)
    exp_hap = np.zeros((K, m), dtype=np.float64)
    iso_bip_pair = np.zeros((K, m), dtype=np.bool_)

    for s in prange(m):
        b = site_bin[s]
        wc = W_C[s]
        if b < 0 or b >= n_bins or wc <= 0.0:
            continue
        H = np.zeros(K, dtype=np.float64)
        tot_O = 0.0
        tot_E = 0.0
        n_valid = 0
        for n in range(n_samples):
            if excluded[n]:
                continue
            a = x0[n, b]
            c = x1[n, b]
            if a < 0 or a >= K or c < 0 or c >= K:
                continue
            e = mu[n] * wc
            if e <= 1e-12:
                continue
            o = W_O[n, s]
            tot_O += o
            tot_E += e
            H[a] += 0.5 * e
            H[c] += 0.5 * e
            n_valid += 1

        k_act = 0
        for f in range(K):
            exp_hap[f, s] = H[f]
            if H[f] > 1e-9:
                k_act += 1
        if k_act < 2:
            continue

        parent = np.empty(K, dtype=np.int64)
        parity = np.zeros(K, dtype=np.int8)
        odd = np.zeros(K, dtype=np.bool_)
        comp_size = np.ones(K, dtype=np.int64)
        for f in range(K):
            parent[f] = f
        for n in range(n_samples):
            if excluded[n]:
                continue
            a = x0[n, b]
            c = x1[n, b]
            if a < 0 or a >= K or c < 0 or c >= K:
                continue
            if mu[n] * wc <= 1e-12:
                continue
            if H[a] <= 1e-9 or H[c] <= 1e-9:
                continue
            if a == c:
                ra = a
                while parent[ra] != ra:
                    ra = parent[ra]
                odd[ra] = True
            else:
                ra = a
                pa = 0
                while parent[ra] != ra:
                    pa = pa ^ int(parity[ra])
                    ra = parent[ra]
                cur = a
                cp = pa
                while parent[cur] != ra:
                    nxt = parent[cur]
                    edge_p = int(parity[cur])
                    parent[cur] = ra
                    parity[cur] = cp
                    cp = cp ^ edge_p
                    cur = nxt
                rc = c
                pc = 0
                while parent[rc] != rc:
                    pc = pc ^ int(parity[rc])
                    rc = parent[rc]
                cur = c
                cp = pc
                while parent[cur] != rc:
                    nxt = parent[cur]
                    edge_p = int(parity[cur])
                    parent[cur] = rc
                    parity[cur] = cp
                    cp = cp ^ edge_p
                    cur = nxt
                if ra == rc:
                    if pa == pc:
                        odd[ra] = True
                else:
                    if comp_size[ra] < comp_size[rc]:
                        tmp_r = ra
                        ra = rc
                        rc = tmp_r
                        tmp_p = pa
                        pa = pc
                        pc = tmp_p
                    parent[rc] = ra
                    parity[rc] = pa ^ pc ^ 1
                    if odd[rc]:
                        odd[ra] = True
                    comp_size[ra] += comp_size[rc]

        n_bip = 0
        for f in range(K):
            if H[f] > 1e-9 and parent[f] == f and not odd[f]:
                n_bip += 1
        for f in range(K):
            if H[f] > 1e-9:
                rf = f
                while parent[rf] != rf:
                    rf = parent[rf]
                if (not odd[rf]) and comp_size[rf] == 2:
                    iso_bip_pair[f, s] = True
        rank = k_act - n_bip
        if rank < 2 or n_valid <= rank or tot_O <= 0.0 or tot_E <= 0.0:
            continue
        r_null = tot_O / tot_E

        # 1. Unpenalized Poisson MLE EM for exact deviance and residual dispersion
        r = np.full(K, r_null, dtype=np.float64)
        M = np.empty(K, dtype=np.float64)
        for _ in range(em_iters):
            for f in range(K):
                M[f] = 0.0
            for n in range(n_samples):
                if excluded[n]:
                    continue
                a = x0[n, b]
                c = x1[n, b]
                if a < 0 or a >= K or c < 0 or c >= K:
                    continue
                if mu[n] * wc <= 1e-12:
                    continue
                o = W_O[n, s]
                if o <= 0.0:
                    continue
                if a == c:
                    M[a] += o
                else:
                    ra = r[a]
                    rc = r[c]
                    den = ra + rc
                    if den > 1e-30:
                        M[a] += o * (ra / den)
                        M[c] += o * (rc / den)
            for f in range(K):
                if H[f] > 1e-9:
                    r[f] = M[f] / H[f]
                else:
                    r[f] = r_null

        # 2. Gamma(prior_alpha, prior_alpha)-regularized EM around r_null
        rr = np.full(K, r_null, dtype=np.float64)
        a_o = prior_alpha * r_null
        for _ in range(em_iters):
            for f in range(K):
                M[f] = 0.0
            for n in range(n_samples):
                if excluded[n]:
                    continue
                a = x0[n, b]
                c = x1[n, b]
                if a < 0 or a >= K or c < 0 or c >= K:
                    continue
                if mu[n] * wc <= 1e-12:
                    continue
                o = W_O[n, s]
                if o <= 0.0:
                    continue
                if a == c:
                    M[a] += o
                else:
                    ra = rr[a]
                    rc = rr[c]
                    den = ra + rc
                    if den > 1e-30:
                        M[a] += o * (ra / den)
                        M[c] += o * (rc / den)
            for f in range(K):
                if H[f] > 1e-9:
                    rr[f] = (a_o + M[f]) / (prior_alpha + H[f])
                else:
                    rr[f] = r_null

        inv_rn = 1.0 / (r_null if r_null > 1e-12 else 1e-12)
        for f in range(K):
            rho_reg[f, s] = rr[f] * inv_rn

        # 3. Exact Poisson deviance 2*(ll1 - ll0) and across-sample residual Pearson dispersion
        dev = 0.0
        chi2 = 0.0
        for n in range(n_samples):
            if excluded[n]:
                continue
            a = x0[n, b]
            c = x1[n, b]
            if a < 0 or a >= K or c < 0 or c >= K:
                continue
            e = mu[n] * wc
            if e <= 1e-12:
                continue
            o = W_O[n, s]
            lam0 = e * r_null
            lam1 = 0.5 * e * (r[a] + r[c])
            if o > 0.0 and lam1 > 1e-30 and lam0 > 1e-30:
                dev += 2.0 * (o * math.log(lam1 / lam0) - (lam1 - lam0))
            else:
                dev += 2.0 * (lam0 - lam1)
            if lam1 > 1e-6:
                diff = o - lam1
                chi2 += (diff * diff) / lam1
        if dev < 0.0:
            dev = 0.0
        df1 = rank - 1
        df2 = n_valid - rank
        phi = chi2 / float(df2) if df2 > 0 else 1.0
        if phi < 1.0:
            phi = 1.0
        phi_out[s] = phi
        df1_out[s] = df1
        df2_out[s] = df2
        f_stat[s] = (dev / float(df1)) / phi

    return rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair


def estimate_component_yields(
    counts: np.ndarray,
    site_indices: np.ndarray,
    positions: np.ndarray,
    x0: np.ndarray,
    x1: np.ndarray,
    bin_edges: np.ndarray,
    excluded: np.ndarray,
    n_founders: int,
    mu: np.ndarray,
    site_dp: np.ndarray,
    denom: float,
    *,
    windows_bp: tuple[int, ...] = YIELD_WINDOWS_BP,
    f_alpha: float = YIELD_F_ALPHA,
    em_iters: int = YIELD_EM_ITERS,
    prior_alpha: float = YIELD_PRIOR_ALPHA,
    rho_floor: float = YIELD_RHO_FLOOR,
    rho_ceiling: float = YIELD_RHO_CEILING,
    ref_quantile: float = YIELD_REF_QUANTILE,
    min_exposure: float = YIELD_MIN_EXPOSURE,
) -> ComponentYieldEstimate:
    """Estimate multi-scale per-founder loss-clamped read yields for one painted component.

    Each window in ``windows_bp`` is tested at the Bonferroni-adjusted threshold
    ``f_alpha / len(windows_bp)``; when multiple windows flag a site, the window with the
    smallest omnibus F-test p-value (earliest window on exact ties) supplies ``rho_loss``.
    """
    site_idx = np.asarray(site_indices, dtype=np.int64)
    pos_a = np.asarray(positions, dtype=np.int64)
    m = len(site_idx)
    K = int(n_founders)
    n_samples = counts.shape[0]
    n_bins = max(0, len(bin_edges) - 1)

    empty = ComponentYieldEstimate(
        active_sites=np.zeros(0, dtype=np.int64),
        rho_loss=np.ones((K, 0), dtype=np.float64),
        pval=np.ones(m, dtype=np.float64),
        phi=np.ones(m, dtype=np.float64),
        f_stat=np.zeros(m, dtype=np.float64),
    )
    if m == 0 or K < 2 or n_samples == 0 or n_bins == 0 or denom <= 1e-9 or not windows_bp:
        return empty

    windows = tuple(int(w) for w in windows_bp)
    per_window_alpha = float(f_alpha) / float(len(windows))
    site_bin = (np.searchsorted(np.asarray(bin_edges, dtype=np.int64), pos_a, side="right") - 1).astype(np.int64)

    counts_ro = _frozen(counts, np.int32)
    site_idx_ro = _frozen(site_idx, np.int64)
    site_dp_ro = _frozen(site_dp, np.int64)
    pos_ro = _frozen(pos_a, np.int64)
    mu_ro = _frozen(mu, np.float64)
    x0_ro = _frozen(x0, np.int64)
    x1_ro = _frozen(x1, np.int64)
    bin_ro = _frozen(site_bin, np.int64)
    excl_ro = _frozen(excluded, np.bool_)

    best_active = np.zeros(m, dtype=np.bool_)
    best_pval = np.ones(m, dtype=np.float64)
    best_phi = np.ones(m, dtype=np.float64)
    best_f = np.zeros(m, dtype=np.float64)
    best_rho = np.ones((K, m), dtype=np.float64)

    for half_bp in windows:
        with bounded_team(n_samples):
            W_O, W_C = _windowed_dp_from_counts(counts_ro, site_idx_ro, site_dp_ro, float(denom), pos_ro, int(half_bp))
        with bounded_team(m):
            rho_reg, f_stat, df1, df2, phi, exp_hap, iso_bip_pair = _founder_yield_em(
                _frozen(W_O, np.float64),
                mu_ro,
                _frozen(W_C, np.float64),
                x0_ro,
                x1_ro,
                bin_ro,
                excl_ro,
                K,
                int(em_iters),
                float(prior_alpha),
            )
        valid = (df1 > 0) & (df2 > 0) & (f_stat > 0.0)
        pval = np.ones(m, dtype=np.float64)
        if np.any(valid):
            pval[valid] = f_dist.sf(f_stat[valid], df1[valid], df2[valid])
        win_active = pval < per_window_alpha

        # Keep the best-p-value diagnostic everywhere, and update active rho_loss whenever a window improves pval
        take = win_active & (~best_active | (pval < best_pval))
        if np.any(take):
            cols = np.flatnonzero(take)
            r_act = rho_reg[:, cols]
            h_act = exp_hap[:, cols]
            ref_scale = np.ones(len(cols), dtype=np.float64)
            for j in range(len(cols)):
                ok = h_act[:, j] > float(min_exposure)
                vals = r_act[ok, j] if np.any(ok) else r_act[:, j]
                if len(vals) > 0:
                    ref_scale[j] = max(1e-6, float(np.quantile(vals, float(ref_quantile))))
            r_norm = np.clip(r_act / ref_scale[None, :], float(rho_floor), float(rho_ceiling))
            r_loss = np.minimum(r_norm, 1.0)
            r_loss[h_act <= float(min_exposure)] = 1.0
            r_loss[iso_bip_pair[:, cols]] = 1.0
            best_rho[:, cols] = r_loss
            best_active[cols] = True
            best_pval[cols] = pval[cols]
            best_phi[cols] = phi[cols]
            best_f[cols] = f_stat[cols]
        # Track best p-value on inactive sites for diagnostics without touching rho
        diag_better = (~best_active) & (pval < best_pval)
        if np.any(diag_better):
            best_pval[diag_better] = pval[diag_better]
            best_phi[diag_better] = phi[diag_better]
            best_f[diag_better] = f_stat[diag_better]

    active_cols = np.flatnonzero(best_active & (best_rho.min(axis=0) < 1.0 - 1e-12)).astype(np.int64)
    rho_sparse = np.ascontiguousarray(best_rho[:, active_cols], dtype=np.float64)
    return ComponentYieldEstimate(
        active_sites=active_cols,
        rho_loss=rho_sparse,
        pval=best_pval,
        phi=best_phi,
        f_stat=best_f,
    )


_REFIT_YIELD_OVERLOAD = (
    (
        _ro(types.int8, 2),  # refit_base [K, M]
        _ro(_I64, 2),        # lab0 [N, M]
        _ro(_I64, 2),        # lab1 [N, M]
        _ro(_F, 2),          # pair_mass [N, M]
        _ro(_F, 2),          # mass_first [N, M]
        _ro(_F, 2),          # mass_second [N, M]
        _ro(types.bool_, 2), # observed [N, M]
        _ro(_I32, 3),        # counts [N, M, 2]
        _ro(_F, 3),          # laws [N, M, 2] (q0, q2)
        _ro(_F, 2),          # rho [K, M]
        _ro(_F, 1),          # err [N]
        _ro(_F, 1),          # log_e [N]
        _ro(_F, 1),          # log_1me [N]
        _ro(_F, 1),          # b_alt [N]
        _ro(_F, 1),          # b_ref [N]
        _F,                  # inverse
        _F,                  # eps
        _F,                  # allele_misread
        _F,                  # release_log_odds
        _I64,                # min_supporters
        _F,                  # loss_threshold
        _I64,                # sweeps
    ),
)


@kernel(overloads=_REFIT_YIELD_OVERLOAD, cache=True, parallel=True, nogil=True)
def _refit_yield_loss_kernel(
    refit_base,
    lab0,
    lab1,
    pair_mass,
    mass_first,
    mass_second,
    observed,
    counts,
    laws,
    rho,
    err,
    log_e,
    log_1me,
    b_alt,
    b_ref,
    inverse,
    eps,
    allele_misread,
    release_log_odds,
    min_supporters,
    loss_threshold,
    sweeps,
):
    """Re-evaluate ONLY depressed-yield founders (rho[r, j] < loss_threshold) under ordered read-yield GLs.

    Intact founders (rho[r, j] >= loss_threshold) are held strictly fixed at ``refit_base``. Uses synchronous
    Jacobi sweeps over depressed founders (strictly invariant under founder-row permutations and 0/1 REF/ALT swap)
    with per-carrier support gated by REFIT_TIE_QUANTUM and rounded expected carrier-row posterior mass counts
    consistent with FR02/FR08. Parallel over active sites j with fixed 0..N-1 sample summation order.
    """
    K, M = refit_base.shape
    N = lab0.shape[0]
    out = np.empty((K, M), dtype=np.int8)
    use_bb = inverse > _INV_TOL
    conc = 1.0 / inverse if use_bb else 0.0
    lgamma_conc = math.lgamma(conc) if use_bb else 0.0

    for j in prange(M):
        cur = np.empty(K, dtype=np.int8)
        nxt = np.empty(K, dtype=np.int8)
        any_loss = False
        for r in range(K):
            cur[r] = refit_base[r, j]
            if rho[r, j] < loss_threshold:
                any_loss = True
        if not any_loss:
            for r in range(K):
                out[r, j] = cur[r]
            continue

        lg = np.zeros((N, 4), dtype=np.float64)
        for n in range(N):
            if not observed[n, j]:
                continue
            a = lab0[n, j]
            c = lab1[n, j]
            if a < 0 or a >= K or c < 0 or c >= K:
                continue
            rx = rho[a, j]
            ry = rho[c, j]
            if rx >= loss_threshold and ry >= loss_threshold:
                continue
            ref = np.int64(counts[n, j, 0])
            alt = np.int64(counts[n, j, 1])
            dp = ref + alt
            l00 = alt * log_e[n] + ref * log_1me[n]
            l11 = ref * log_e[n] + alt * log_1me[n]
            bb_depth = (lgamma_conc - math.lgamma(dp + conc)) if (use_bb and dp > 0) else 0.0
            lg00, lg01, lg10, lg11 = ordered_yield_mixed_logs(
                ref, alt, err[n], b_alt[n], b_ref[n], inverse, conc, l00, l11, bb_depth,
                rx, ry, 0.0, 0.0, laws[n, j, 0], laws[n, j, 1], eps, allele_misread, pair_mass[n, j],
            )
            lg[n, 0] = lg00
            lg[n, 1] = lg01
            lg[n, 2] = lg10
            lg[n, 3] = lg11

        for _ in range(sweeps):
            for r in range(K):
                nxt[r] = cur[r]
            for r in range(K):
                if rho[r, j] >= loss_threshold:
                    continue
                ev1 = 0.0
                sup0_mass = 0.0
                sup1_mass = 0.0
                for n in range(N):
                    if not observed[n, j]:
                        continue
                    a = lab0[n, j]
                    c = lab1[n, j]
                    if a < 0 or a >= K or c < 0 or c >= K:
                        continue
                    if a == r and c == r:
                        diff = lg[n, 3] - lg[n, 0]
                        ev1 += diff
                        w_row = mass_first[n, j]
                        if diff > REFIT_TIE_QUANTUM:
                            sup1_mass += w_row
                        elif diff < -REFIT_TIE_QUANTUM:
                            sup0_mass += w_row
                    elif a == r:
                        ac = cur[c]
                        if ac < 0:
                            continue
                        diff = (lg[n, 3] - lg[n, 1]) if ac == 1 else (lg[n, 2] - lg[n, 0])
                        ev1 += diff
                        w_row = mass_first[n, j]
                        if diff > REFIT_TIE_QUANTUM:
                            sup1_mass += w_row
                        elif diff < -REFIT_TIE_QUANTUM:
                            sup0_mass += w_row
                    elif c == r:
                        aa = cur[a]
                        if aa < 0:
                            continue
                        diff = (lg[n, 3] - lg[n, 2]) if aa == 1 else (lg[n, 1] - lg[n, 0])
                        ev1 += diff
                        w_row = mass_second[n, j]
                        if diff > REFIT_TIE_QUANTUM:
                            sup1_mass += w_row
                        elif diff < -REFIT_TIE_QUANTUM:
                            sup0_mass += w_row
                sup1 = np.int64(math.floor(sup1_mass + 0.5))
                sup0 = np.int64(math.floor(sup0_mass + 0.5))
                if ev1 >= release_log_odds and sup1 >= min_supporters:
                    nxt[r] = 1
                elif -ev1 >= release_log_odds and sup0 >= min_supporters:
                    nxt[r] = 0
                else:
                    nxt[r] = -1
            for r in range(K):
                cur[r] = nxt[r]

        for r in range(K):
            out[r, j] = cur[r]
    return out


def refit_yield_loss(
    released_base: np.ndarray,
    inference_base: np.ndarray,
    panel_inference: np.ndarray,
    labels: np.ndarray,
    pair_mass: np.ndarray,
    observed: np.ndarray,
    counts: np.ndarray,
    site_indices: np.ndarray,
    cohort,
    yield_sites: np.ndarray,
    yield_rho: np.ndarray,
    error: np.ndarray,
    het: np.ndarray,
    inverse: float,
    epsilon: float,
    allele_misread: float,
    min_supporters: int,
    *,
    mass_first: np.ndarray | None = None,
    mass_second: np.ndarray | None = None,
    excluded_rows=(),
    skip_ev_sites=(),
    loss_threshold: float = YIELD_LOSS_THRESHOLD,
    sweeps: int = YIELD_REFIT_SWEEPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Loss-only founder refit at F-test-active sites not gated by Front-1A ``site_miss``.

    Returns ``(new_released, new_inference)``. Only founders with ``rho < loss_threshold`` at eligible active
    sites can change; intact founders (``rho >= loss_threshold``) and all Front-1A gated loss/conversion/misfit
    sites remain strictly unchanged in both ``released`` and ``inference``.
    """
    y_sites = np.asarray(yield_sites, dtype=np.int64)
    y_rho = np.asarray(yield_rho, dtype=np.float64)
    if len(y_sites) == 0 or released_base.shape[0] == 0 or labels.shape[0] == 0:
        return released_base, inference_base

    has_loss = y_rho.min(axis=0) < float(loss_threshold)
    if len(skip_ev_sites):
        skip_arr = np.asarray(skip_ev_sites, dtype=np.int64)
        ev_cols = np.asarray(site_indices, dtype=np.int64)[y_sites]
        has_loss = has_loss & ~np.isin(ev_cols, skip_arr)
    eligible = np.flatnonzero(has_loss)
    if len(eligible) == 0:
        return released_base, inference_base

    flag_cols = y_sites[eligible]
    flag_ev = np.asarray(site_indices, dtype=np.int64)[flag_cols]
    obs_sub = np.array(observed[:, flag_cols], dtype=np.bool_, copy=True)
    if len(excluded_rows):
        obs_sub[np.asarray(excluded_rows, dtype=np.int64)] = False

    mf_arr = pair_mass if mass_first is None else mass_first
    ms_arr = pair_mass if mass_second is None else mass_second

    laws_sub = np.ascontiguousarray(gather_laws(cohort, flag_ev), dtype=np.float64)
    cnt_sub = np.ascontiguousarray(counts[:, flag_ev], dtype=np.int32)
    rho_sub = np.ascontiguousarray(y_rho[:, eligible], dtype=np.float64)
    err_f, log_e, log_1me, b_alt, b_ref = sample_read_scalars(error, het)

    with bounded_team(len(flag_cols)):
        new_sub = _refit_yield_loss_kernel(
            _frozen(released_base[:, flag_cols], np.int8),
            _frozen(labels[:, 0, flag_cols], np.int64),
            _frozen(labels[:, 1, flag_cols], np.int64),
            _frozen(pair_mass[:, flag_cols], np.float64),
            _frozen(mf_arr[:, flag_cols], np.float64),
            _frozen(ms_arr[:, flag_cols], np.float64),
            _frozen(obs_sub, np.bool_),
            _frozen(cnt_sub, np.int32),
            _frozen(laws_sub, np.float64),
            _frozen(rho_sub, np.float64),
            err_f,
            log_e,
            log_1me,
            b_alt,
            b_ref,
            float(inverse),
            float(epsilon),
            float(allele_misread),
            float(RELEASE_LOG_ODDS),
            int(min_supporters),
            float(loss_threshold),
            int(sweeps),
        )

    depressed = rho_sub < float(loss_threshold)
    new_released = np.array(released_base, dtype=np.int8, copy=True)
    new_inference = np.array(inference_base, dtype=np.int8, copy=True)
    base_rel_sub = released_base[:, flag_cols]
    base_inf_sub = inference_base[:, flag_cols]
    pan_inf_sub = panel_inference[:, flag_cols]
    new_released[:, flag_cols] = np.where(depressed, new_sub, base_rel_sub)
    new_inference[:, flag_cols] = np.where(
        depressed,
        np.where(pan_inf_sub >= 0, new_sub, -1).astype(np.int8),
        base_inf_sub,
    )
    return new_released, new_inference
