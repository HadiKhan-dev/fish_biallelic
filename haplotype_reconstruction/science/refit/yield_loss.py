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


@kernel(
    overloads=(
        (
            _ro(_I32, 3),
            _ro(types.bool_, 1),
            types.Array(_I64, 1, "C", readonly=False, aligned=True),
            types.Array(_I64, 1, "C", readonly=False, aligned=True),
            _I64,
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _accumulate_chunk_depths(counts, excluded, sample_totals, site_dp, offset):
    """Accumulate exact int64 per-sample depth totals and per-site non-excluded depths for a site chunk."""
    n_samples, chunk_sites, _ = counts.shape
    for n in prange(n_samples):
        total = np.int64(0)
        for s in range(chunk_sites):
            total += np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
        sample_totals[n] += total
    for s in prange(chunk_sites):
        total = np.int64(0)
        for n in range(n_samples):
            if not excluded[n]:
                total += np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
        site_dp[offset + s] = total


def contig_depth_profile(
    counts: np.ndarray,
    excluded: np.ndarray,
    *,
    depth_floor: float = YIELD_DEPTH_FLOOR,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute contig-wide per-sample mean depths ``mu[N]``, non-excluded site depth sums ``site_dp[L_ev]``,
    and the normalization denominator ``denom = sum_{n not excluded} mu[n]`` directly from int32 counts
    (streaming lazily when ``counts`` is a PairArray so no full [N, L, 2] array is materialised).
    """
    excl_a = np.asarray(excluded, dtype=np.bool_)
    n_samples, n_sites = int(counts.shape[0]), int(counts.shape[1])
    if n_samples == 0 or n_sites == 0:
        return (
            np.full(n_samples, float(depth_floor), dtype=np.float64),
            np.zeros(n_sites, dtype=np.int64),
            0.0,
        )
    if isinstance(counts, np.ndarray):
        with bounded_team(max(n_samples, n_sites)):
            mu, site_dp = _sample_site_depths(
                _frozen(counts, np.int32),
                _frozen(excl_a, np.bool_),
                float(depth_floor),
            )
    else:
        excl_ro = _frozen(excl_a, np.bool_)
        sample_totals = np.zeros(n_samples, dtype=np.int64)
        site_dp = np.empty(n_sites, dtype=np.int64)
        chunk_sites = max(1, min(65536, (32 << 20) // max(1, n_samples * 8)))
        for left in range(0, n_sites, chunk_sites):
            right = min(n_sites, left + chunk_sites)
            cols = np.arange(left, right, dtype=np.int64)
            block = counts.gather(slice(None), cols)
            with bounded_team(max(n_samples, right - left)):
                _accumulate_chunk_depths(
                    _frozen(block, np.int32), excl_ro, sample_totals, site_dp, np.int64(left)
                )
        inv_sites = 1.0 / float(n_sites)
        mu = np.maximum(sample_totals.astype(np.float64) * inv_sites, float(depth_floor))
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


def _rw(dtype, ndim: int):
    return types.Array(dtype, ndim, "C", readonly=False, aligned=True)


@kernel(
    overloads=((_I64, _I64, _rw(_I64, 1), _rw(_I64, 1), _rw(types.bool_, 1), _rw(types.bool_, 1)),),
    cache=True,
    inline="always",
    nogil=True,
)
def _bin_dsu_rank(K, n_valid, valid_a, valid_c, active_flag, iso_out):
    """Iterative Parity Union-Find strictly over active-founder edges; returns rank = k_act - n_bip and fills iso_out."""
    k_act = np.int64(0)
    for f in range(K):
        iso_out[f] = False
        if active_flag[f]:
            k_act += 1
    if k_act < 2:
        return np.int64(0)
    parent = np.empty(K, dtype=np.int64)
    parity = np.zeros(K, dtype=np.int8)
    odd = np.zeros(K, dtype=np.bool_)
    comp_size = np.ones(K, dtype=np.int64)
    for f in range(K):
        parent[f] = f
    for i in range(n_valid):
        a = valid_a[i]
        c = valid_c[i]
        if not (active_flag[a] and active_flag[c]):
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
    n_bip = np.int64(0)
    for f in range(K):
        if active_flag[f] and parent[f] == f and not odd[f]:
            n_bip += 1
    for f in range(K):
        if active_flag[f]:
            rf = f
            while parent[rf] != rf:
                rf = parent[rf]
            if (not odd[rf]) and comp_size[rf] >= 2:
                iso_out[f] = True
    return k_act - n_bip


@kernel(
    overloads=(
        (
            _I64, _F, _ro(_F, 2), _ro(_F, 1), _I64, _I64, _F,
            _I64, _rw(_I64, 1), _rw(_I64, 1), _rw(_I64, 1), _rw(_I64, 1),
            _I64, _rw(_I64, 1), _rw(_I64, 1),
            _rw(_F, 1), _F, _I64, _rw(types.bool_, 1),
            _rw(_F, 1), _rw(_F, 1), _rw(_F, 1), _rw(_F, 1), _rw(_F, 1), _rw(_F, 1),
            _rw(_F, 2), _rw(_F, 1), _rw(_I32, 1), _rw(_I32, 1), _rw(_F, 1), _rw(_F, 2), _rw(types.bool_, 2),
        ),
    ),
    cache=True,
    nogil=True,
)
def _score_yield_site_fast(
    s, wc, W_O, mu, K, em_iters, prior_alpha,
    n_valid, valid_n, valid_a, valid_c, valid_slot,
    n_het, het_a, het_c,
    raw_H, tot_mu, rank, iso_bin,
    H, diag_O, het_O, r, rr, M,
    rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
):
    """Per-site EM + deviance reusing bin-level Parity-DSU and pair-aggregated depth sufficient statistics."""
    for f in range(K):
        hf = raw_H[f] * wc
        H[f] = hf
        exp_hap[f, s] = hf
        iso_bip_pair[f, s] = iso_bin[f]
    if rank < 2 or n_valid <= rank:
        return
    for f in range(K):
        diag_O[f] = 0.0
    for pid in range(n_het):
        het_O[pid] = 0.0
    tot_O = 0.0
    for i in range(n_valid):
        o = W_O[valid_n[i], s]
        tot_O += o
        if o > 0.0:
            slot = valid_slot[i]
            if slot < 0:
                diag_O[valid_a[i]] += o
            else:
                het_O[slot] += o
    tot_E = tot_mu * wc
    if tot_O <= 0.0 or tot_E <= 0.0:
        return
    r_null = tot_O / tot_E

    for f in range(K):
        r[f] = r_null
    for _ in range(em_iters):
        for f in range(K):
            M[f] = diag_O[f]
        for pid in range(n_het):
            o = het_O[pid]
            if o <= 0.0:
                continue
            a = het_a[pid]
            c = het_c[pid]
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

    a_o = prior_alpha * r_null
    for f in range(K):
        rr[f] = r_null
    for _ in range(em_iters):
        for f in range(K):
            M[f] = diag_O[f]
        for pid in range(n_het):
            o = het_O[pid]
            if o <= 0.0:
                continue
            a = het_a[pid]
            c = het_c[pid]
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

    dev = 0.0
    chi2 = 0.0
    for i in range(n_valid):
        n = valid_n[i]
        e = mu[n] * wc
        o = W_O[n, s]
        lam0 = e * r_null
        lam1 = 0.5 * e * (r[valid_a[i]] + r[valid_c[i]])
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


@kernel(
    overloads=(
        (
            _I64, _I64, _F, _ro(_F, 2), _ro(_F, 1), _ro(_I64, 2), _ro(_I64, 2), _ro(types.bool_, 1),
            _I64, _I64, _F,
            _rw(_F, 2), _rw(_F, 1), _rw(_I32, 1), _rw(_I32, 1), _rw(_F, 1), _rw(_F, 2), _rw(types.bool_, 2),
        ),
    ),
    cache=True,
    nogil=True,
)
def _score_yield_site_slow(
    s, b, wc, W_O, mu, x0, x1, excluded, K, em_iters, prior_alpha,
    rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
):
    """Exact per-site DSU + EM fallback for ultra-low exposure sites where per-sample/founder thresholds filter edges."""
    n_samples = W_O.shape[0]
    H = np.zeros(K, dtype=np.float64)
    tot_O = 0.0
    tot_E = 0.0
    valid_n = np.empty(n_samples, dtype=np.int64)
    valid_a = np.empty(n_samples, dtype=np.int64)
    valid_c = np.empty(n_samples, dtype=np.int64)
    n_valid = np.int64(0)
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
        valid_n[n_valid] = n
        valid_a[n_valid] = a
        valid_c[n_valid] = c
        n_valid += 1

    active_flag = np.zeros(K, dtype=np.bool_)
    k_act = np.int64(0)
    for f in range(K):
        exp_hap[f, s] = H[f]
        if H[f] > 1e-9:
            active_flag[f] = True
            k_act += 1
    if k_act < 2:
        return
    iso_loc = np.zeros(K, dtype=np.bool_)
    rank = _bin_dsu_rank(K, n_valid, valid_a, valid_c, active_flag, iso_loc)
    for f in range(K):
        iso_bip_pair[f, s] = iso_loc[f]
    if rank < 2 or n_valid <= rank or tot_O <= 0.0 or tot_E <= 0.0:
        return
    r_null = tot_O / tot_E

    r = np.full(K, r_null, dtype=np.float64)
    M = np.empty(K, dtype=np.float64)
    for _ in range(em_iters):
        for f in range(K):
            M[f] = 0.0
        for i in range(n_valid):
            o = W_O[valid_n[i], s]
            if o <= 0.0:
                continue
            a = valid_a[i]
            c = valid_c[i]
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

    rr = np.full(K, r_null, dtype=np.float64)
    a_o = prior_alpha * r_null
    for _ in range(em_iters):
        for f in range(K):
            M[f] = 0.0
        for i in range(n_valid):
            o = W_O[valid_n[i], s]
            if o <= 0.0:
                continue
            a = valid_a[i]
            c = valid_c[i]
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

    dev = 0.0
    chi2 = 0.0
    for i in range(n_valid):
        n = valid_n[i]
        e = mu[n] * wc
        o = W_O[n, s]
        lam0 = e * r_null
        lam1 = 0.5 * e * (r[valid_a[i]] + r[valid_c[i]])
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
    phi_resid, omnibus F-stat, and unidentifiable bipartite component indicator (size >= 2).

    Runs Parity Union-Find and builds compact unordered carrier-pair sufficient statistics ONCE per distinct
    painting bin (B-204), broadcasting rank/iso_bip_pair to all sites in that bin whose exposures clear the
    active thresholds and falling back to exact per-site DSU on ultra-low exposure sites. Bit-identical under
    0/1 REF/ALT swap and invariant to core count.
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
    if m == 0 or K < 2 or n_samples == 0 or n_bins == 0:
        return rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair

    bin_counts = np.zeros(n_bins, dtype=np.int64)
    for s in range(m):
        b = site_bin[s]
        if 0 <= b < n_bins and W_C[s] > 0.0:
            bin_counts[b] += 1
    n_used = np.int64(0)
    bin_to_ub = np.full(n_bins, -1, dtype=np.int64)
    for b in range(n_bins):
        if bin_counts[b] > 0:
            bin_to_ub[b] = n_used
            n_used += 1
    if n_used == 0:
        return rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair

    used_bins = np.empty(n_used, dtype=np.int64)
    ub_off = np.empty(n_used + 1, dtype=np.int64)
    ub_off[0] = 0
    for b in range(n_bins):
        ub = bin_to_ub[b]
        if ub >= 0:
            used_bins[ub] = b
            ub_off[ub + 1] = ub_off[ub] + bin_counts[b]
    cursor = np.empty(n_used, dtype=np.int64)
    for ub in range(n_used):
        cursor[ub] = ub_off[ub]
    ub_sites = np.empty(ub_off[n_used], dtype=np.int64)
    for s in range(m):
        b = site_bin[s]
        if 0 <= b < n_bins and W_C[s] > 0.0:
            ub = bin_to_ub[b]
            pos = cursor[ub]
            ub_sites[pos] = s
            cursor[ub] = pos + 1

    max_het = max(np.int64(1), min(np.int64(n_samples), K * (K - 1) // 2))

    if n_used >= 64:
        # Many distinct bins (real chromosomes): parallelize across bins with O(N + K^2) thread-local buffers.
        for ub in prange(n_used):
            b = used_bins[ub]
            raw_H = np.zeros(K, dtype=np.float64)
            active_flag = np.zeros(K, dtype=np.bool_)
            iso_bin = np.zeros(K, dtype=np.bool_)
            valid_n = np.empty(n_samples, dtype=np.int64)
            valid_a = np.empty(n_samples, dtype=np.int64)
            valid_c = np.empty(n_samples, dtype=np.int64)
            valid_slot = np.empty(n_samples, dtype=np.int64)
            het_map = np.full(K * K, -1, dtype=np.int64)
            het_a = np.empty(max_het, dtype=np.int64)
            het_c = np.empty(max_het, dtype=np.int64)
            n_valid = np.int64(0)
            n_het = np.int64(0)
            tot_mu = 0.0
            min_mu = math.inf
            for n in range(n_samples):
                if excluded[n]:
                    continue
                a = x0[n, b]
                c = x1[n, b]
                if a < 0 or a >= K or c < 0 or c >= K:
                    continue
                mn = mu[n]
                if mn <= 0.0:
                    continue
                tot_mu += mn
                if mn < min_mu:
                    min_mu = mn
                raw_H[a] += 0.5 * mn
                raw_H[c] += 0.5 * mn
                valid_n[n_valid] = n
                valid_a[n_valid] = a
                valid_c[n_valid] = c
                if a == c:
                    valid_slot[n_valid] = -1
                else:
                    lo_r = a if a < c else c
                    hi_r = c if a < c else a
                    key = lo_r * K + hi_r
                    pid = het_map[key]
                    if pid < 0:
                        pid = n_het
                        het_map[key] = pid
                        het_a[pid] = lo_r
                        het_c[pid] = hi_r
                        n_het += 1
                    valid_slot[n_valid] = pid
                n_valid += 1
            min_raw_H = math.inf
            for f in range(K):
                if raw_H[f] > 0.0:
                    active_flag[f] = True
                    if raw_H[f] < min_raw_H:
                        min_raw_H = raw_H[f]
            if n_valid == 0:
                min_mu = 0.0
                min_raw_H = 0.0
                rank = np.int64(0)
            else:
                if math.isinf(min_raw_H):
                    min_raw_H = 0.0
                rank = _bin_dsu_rank(K, n_valid, valid_a, valid_c, active_flag, iso_bin)
            H = np.empty(K, dtype=np.float64)
            diag_O = np.empty(K, dtype=np.float64)
            het_O = np.empty(max_het, dtype=np.float64)
            r = np.empty(K, dtype=np.float64)
            rr = np.empty(K, dtype=np.float64)
            M = np.empty(K, dtype=np.float64)
            for idx in range(ub_off[ub], ub_off[ub + 1]):
                s = ub_sites[idx]
                wc = W_C[s]
                if n_valid > 0 and min_mu * wc > 2e-12 and min_raw_H * wc > 2e-9:
                    _score_yield_site_fast(
                        s, wc, W_O, mu, K, em_iters, prior_alpha,
                        n_valid, valid_n, valid_a, valid_c, valid_slot,
                        n_het, het_a, het_c,
                        raw_H, tot_mu, rank, iso_bin,
                        H, diag_O, het_O, r, rr, M,
                        rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
                    )
                else:
                    _score_yield_site_slow(
                        s, b, wc, W_O, mu, x0, x1, excluded, K, em_iters, prior_alpha,
                        rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
                    )
    else:
        # Few distinct bins: precompute per-bin DSU + pair tables once, then parallelize across all sites s.
        bin_raw_H = np.zeros((n_used, K), dtype=np.float64)
        bin_iso = np.zeros((n_used, K), dtype=np.bool_)
        bin_valid_n = np.empty((n_used, n_samples), dtype=np.int64)
        bin_valid_a = np.empty((n_used, n_samples), dtype=np.int64)
        bin_valid_c = np.empty((n_used, n_samples), dtype=np.int64)
        bin_valid_slot = np.empty((n_used, n_samples), dtype=np.int64)
        bin_het_a = np.empty((n_used, max_het), dtype=np.int64)
        bin_het_c = np.empty((n_used, max_het), dtype=np.int64)
        bin_n_valid = np.zeros(n_used, dtype=np.int64)
        bin_n_het = np.zeros(n_used, dtype=np.int64)
        bin_tot_mu = np.zeros(n_used, dtype=np.float64)
        bin_min_mu = np.zeros(n_used, dtype=np.float64)
        bin_min_raw_H = np.zeros(n_used, dtype=np.float64)
        bin_rank = np.zeros(n_used, dtype=np.int64)
        for ub in prange(n_used):
            b = used_bins[ub]
            active_flag = np.zeros(K, dtype=np.bool_)
            het_map = np.full(K * K, -1, dtype=np.int64)
            n_valid = np.int64(0)
            n_het = np.int64(0)
            tot_mu = 0.0
            min_mu = math.inf
            for n in range(n_samples):
                if excluded[n]:
                    continue
                a = x0[n, b]
                c = x1[n, b]
                if a < 0 or a >= K or c < 0 or c >= K:
                    continue
                mn = mu[n]
                if mn <= 0.0:
                    continue
                tot_mu += mn
                if mn < min_mu:
                    min_mu = mn
                bin_raw_H[ub, a] += 0.5 * mn
                bin_raw_H[ub, c] += 0.5 * mn
                bin_valid_n[ub, n_valid] = n
                bin_valid_a[ub, n_valid] = a
                bin_valid_c[ub, n_valid] = c
                if a == c:
                    bin_valid_slot[ub, n_valid] = -1
                else:
                    lo_r = a if a < c else c
                    hi_r = c if a < c else a
                    key = lo_r * K + hi_r
                    pid = het_map[key]
                    if pid < 0:
                        pid = n_het
                        het_map[key] = pid
                        bin_het_a[ub, pid] = lo_r
                        bin_het_c[ub, pid] = hi_r
                        n_het += 1
                    bin_valid_slot[ub, n_valid] = pid
                n_valid += 1
            min_raw_H = math.inf
            for f in range(K):
                if bin_raw_H[ub, f] > 0.0:
                    active_flag[f] = True
                    if bin_raw_H[ub, f] < min_raw_H:
                        min_raw_H = bin_raw_H[ub, f]
            bin_n_valid[ub] = n_valid
            bin_n_het[ub] = n_het
            bin_tot_mu[ub] = tot_mu
            if n_valid > 0:
                bin_min_mu[ub] = min_mu
                bin_min_raw_H[ub] = 0.0 if math.isinf(min_raw_H) else min_raw_H
                bin_rank[ub] = _bin_dsu_rank(
                    K, n_valid, bin_valid_a[ub], bin_valid_c[ub], active_flag, bin_iso[ub]
                )
        for s in prange(m):
            b = site_bin[s]
            wc = W_C[s]
            if b < 0 or b >= n_bins or wc <= 0.0:
                continue
            ub = bin_to_ub[b]
            if ub < 0:
                continue
            n_valid = bin_n_valid[ub]
            if n_valid > 0 and bin_min_mu[ub] * wc > 2e-12 and bin_min_raw_H[ub] * wc > 2e-9:
                H = np.empty(K, dtype=np.float64)
                diag_O = np.empty(K, dtype=np.float64)
                het_O = np.empty(max_het, dtype=np.float64)
                r = np.empty(K, dtype=np.float64)
                rr = np.empty(K, dtype=np.float64)
                M = np.empty(K, dtype=np.float64)
                _score_yield_site_fast(
                    np.int64(s), wc, W_O, mu, K, em_iters, prior_alpha,
                    n_valid, bin_valid_n[ub], bin_valid_a[ub], bin_valid_c[ub], bin_valid_slot[ub],
                    bin_n_het[ub], bin_het_a[ub], bin_het_c[ub],
                    bin_raw_H[ub], bin_tot_mu[ub], bin_rank[ub], bin_iso[ub],
                    H, diag_O, het_O, r, rr, M,
                    rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
                )
            else:
                _score_yield_site_slow(
                    np.int64(s), b, wc, W_O, mu, x0, x1, excluded, K, em_iters, prior_alpha,
                    rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
                )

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

    site_dp_arr = np.asarray(site_dp, dtype=np.int64)
    mu_ro = _frozen(mu, np.float64)
    x0_ro = _frozen(x0, np.int64)
    x1_ro = _frozen(x1, np.int64)
    excl_ro = _frozen(excluded, np.bool_)

    best_active = np.zeros(m, dtype=np.bool_)
    best_pval = np.ones(m, dtype=np.float64)
    best_phi = np.ones(m, dtype=np.float64)
    best_f = np.zeros(m, dtype=np.float64)
    best_rho = np.ones((K, m), dtype=np.float64)

    def _apply_window(c0: int, c1: int, W_O_chunk: np.ndarray, W_C_chunk: np.ndarray) -> None:
        cm = c1 - c0
        with bounded_team(cm):
            rho_reg, f_stat, df1, df2, phi, exp_hap, iso_bip_pair = _founder_yield_em(
                _frozen(W_O_chunk, np.float64),
                mu_ro,
                _frozen(W_C_chunk, np.float64),
                x0_ro,
                x1_ro,
                _frozen(site_bin[c0:c1], np.int64),
                excl_ro,
                K,
                int(em_iters),
                float(prior_alpha),
            )
        valid = (df1 > 0) & (df2 > 0) & (f_stat > 0.0)
        pval = np.ones(cm, dtype=np.float64)
        if np.any(valid):
            pval[valid] = f_dist.sf(f_stat[valid], df1[valid], df2[valid])
        win_active = pval < per_window_alpha

        ba = best_active[c0:c1]
        bp = best_pval[c0:c1]
        # Keep the best-p-value diagnostic everywhere, and update active rho_loss whenever a window improves pval
        take = win_active & (~ba | (pval < bp))
        if np.any(take):
            cols = np.flatnonzero(take)
            r_act = rho_reg[:, cols]
            h_act = exp_hap[:, cols]
            bip_act = iso_bip_pair[:, cols]
            ref_scale = np.ones(len(cols), dtype=np.float64)
            for j in range(len(cols)):
                ok = (h_act[:, j] > float(min_exposure)) & (~bip_act[:, j])
                vals = r_act[ok, j] if np.any(ok) else r_act[:, j]
                if len(vals) > 0:
                    ref_scale[j] = max(1e-6, float(np.quantile(vals, float(ref_quantile))))
            r_norm = np.clip(r_act / ref_scale[None, :], float(rho_floor), float(rho_ceiling))
            r_loss = np.minimum(r_norm, 1.0)
            r_loss[h_act <= float(min_exposure)] = 1.0
            r_loss[bip_act] = 1.0
            gcols = c0 + cols
            best_rho[:, gcols] = r_loss
            best_active[gcols] = True
            best_pval[gcols] = pval[cols]
            best_phi[gcols] = phi[cols]
            best_f[gcols] = f_stat[cols]
        # Track best p-value on inactive sites for diagnostics without touching rho
        diag_better = (~best_active[c0:c1]) & (pval < best_pval[c0:c1])
        if np.any(diag_better):
            dcols = np.flatnonzero(diag_better)
            gdcols = c0 + dcols
            best_pval[gdcols] = pval[dcols]
            best_phi[gdcols] = phi[dcols]
            best_f[gdcols] = f_stat[dcols]

    # Stream halo-padded site chunks when counts are lazy (PairArray) or W_O would exceed 128 MiB.
    chunk_target_bytes = 128 << 20
    need_chunk = (not isinstance(counts, np.ndarray)) or (n_samples * m * 8 > chunk_target_bytes)
    if not need_chunk:
        counts_ro = _frozen(counts, np.int32)
        site_idx_ro = _frozen(site_idx, np.int64)
        site_dp_ro = _frozen(site_dp_arr, np.int64)
        pos_ro = _frozen(pos_a, np.int64)
        for half_bp in windows:
            with bounded_team(n_samples):
                W_O, W_C = _windowed_dp_from_counts(
                    counts_ro, site_idx_ro, site_dp_ro, float(denom), pos_ro, int(half_bp)
                )
            _apply_window(0, m, W_O, W_C)
            del W_O, W_C
    else:
        max_half_bp = max(windows)
        chunk_sites = max(1, chunk_target_bytes // max(1, n_samples * 16))
        for c0 in range(0, m, chunk_sites):
            c1 = min(m, c0 + chunk_sites)
            h0 = int(np.searchsorted(pos_a, pos_a[c0] - max_half_bp, side="left"))
            h1 = int(np.searchsorted(pos_a, pos_a[c1 - 1] + max_half_bp, side="right"))
            halo_ev = site_idx[h0:h1]
            halo_counts = (
                counts[:, halo_ev] if isinstance(counts, np.ndarray) else counts.gather(slice(None), halo_ev)
            )
            halo_counts_ro = _frozen(halo_counts, np.int32)
            local_idx_ro = _frozen(np.arange(h1 - h0, dtype=np.int64), np.int64)
            halo_dp_ro = _frozen(site_dp_arr[halo_ev], np.int64)
            halo_pos_ro = _frozen(pos_a[h0:h1], np.int64)
            i0, i1 = c0 - h0, c1 - h0
            for half_bp in windows:
                with bounded_team(n_samples):
                    W_O_h, W_C_h = _windowed_dp_from_counts(
                        halo_counts_ro, local_idx_ro, halo_dp_ro, float(denom), halo_pos_ro, int(half_bp)
                    )
                _apply_window(c0, c1, W_O_h[:, i0:i1], W_C_h[i0:i1])
                del W_O_h, W_C_h
            del halo_counts, halo_counts_ro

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
    # Support compact per-active-site sample arrays (shape [..., len(y_sites)]) alongside full [..., L] arrays.
    packed_active = observed.shape[1] == len(y_sites) and len(y_sites) < released_base.shape[1]
    sample_cols = eligible if packed_active else flag_cols
    obs_sub = np.array(observed[:, sample_cols], dtype=np.bool_, copy=True)
    if len(excluded_rows):
        obs_sub[np.asarray(excluded_rows, dtype=np.int64)] = False

    mf_arr = pair_mass if mass_first is None else mass_first
    ms_arr = pair_mass if mass_second is None else mass_second

    laws_sub = np.ascontiguousarray(gather_laws(cohort, flag_ev), dtype=np.float64)
    cnt_sub = np.ascontiguousarray(
        counts[:, flag_ev] if isinstance(counts, np.ndarray) else counts.gather(slice(None), flag_ev),
        dtype=np.int32,
    )
    rho_sub = np.ascontiguousarray(y_rho[:, eligible], dtype=np.float64)
    err_f, log_e, log_1me, b_alt, b_ref = sample_read_scalars(error, het)

    with bounded_team(len(flag_cols)):
        new_sub = _refit_yield_loss_kernel(
            _frozen(released_base[:, flag_cols], np.int8),
            _frozen(labels[:, 0, sample_cols], np.int64),
            _frozen(labels[:, 1, sample_cols], np.int64),
            _frozen(pair_mass[:, sample_cols], np.float64),
            _frozen(mf_arr[:, sample_cols], np.float64),
            _frozen(ms_arr[:, sample_cols], np.float64),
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
