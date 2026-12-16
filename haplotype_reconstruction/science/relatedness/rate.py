"""Estimate one genome-wide recombination rate from full-sib families and decide the working fallback rate (rl20).

Unit: a pair (i, j) of one relatedness family f with parent slots u, v (a sequenced sample or latent). Per site the
law of the parents' genotype pair leaves the pair out:

    w(G_u, G_v) ∝ slot_u(G_u) slot_v(G_v) prod_{k in f, k != i, j} C_k(G_u, G_v)

(slot: a sequenced slot's log genotype posterior or the latent Hardy-Weinberg prior; C: the stage's child terms), so
site selection uses no read of the pair, whose meioses are independent of the other members'.

- At least one sequenced slot: the two-indicator chain (I_u, I_v) (whether the pair received the same copy of each
  parent; each flips at 2c per bp) on sites whose most likely parental pair has leave-pair-out posterior >=
  site_posterior with a heterozygous parent, and that the other members alone (both slots latent) support with
  posterior >= segregation_posterior.
- Both slots latent: the slots are exchangeable, so only both-heterozygous sites are label-free; the exact 3-state IBD
  Markov lumping S = I_u + I_v in {0, 1, 2} (stationary distribution pi = (1/4, 1/2, 1/4), single-parent flip
  probability f = (1 - exp(-4 c d)) / 2) on sites whose (1, 1) posterior is >= site_posterior.
- Emission: the pair's likelihood given each chain state, averaged over the parental genotype law w (all nine pairs);
  the selection only chooses the sites. Conditioning on the most likely pair instead treats its residual posterior as
  zero, and in a simulated sib-ship whose parents were sequenced at depth 10.5 that read the parents' miscalls (which
  parent is heterozygous) as inheritance changes (+17 %).
- Genotype errors the likelihoods do not represent: each site's state emissions are mixed with their state mean,
  e' = (1 - eps) e + eps mean(e); eps is fitted by maximum likelihood on the error_rates grid.
- Artefact stretches (start rate rho per bp, mean length ell; inside a stretch the emission is the state average).
- Composite log-likelihood: pairs weighted 1 / (n_f - 1); (eps, rho, ell) are shared nuisances of the data set, fitted
  with c. Inconsistent families are dropped one at a time. The interval is a two-level percentile bootstrap: families
  with replacement, then each drawn family's chromosomes with replacement (families only with fewer contigs).

Method: docs/methods/relatedness.md#rl20.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numba
import numpy as np

from ...contracts.relatedness import RecombinationRateEstimate
from ...core.concurrency import ThreadSource, thread_count
from ...core.kernels import bounded_team, kernel
from ..shared.material import partition_coordinates
from ..shared.observation import refined_maximum
from .class_kernels import class_family_table
from .parameters import RateParameters

__all__ = ["RateFit", "estimate_rate", "decide", "rate_grid"]

_DEFAULT_RATE = RateParameters()
_PER_BP = 1e-8  # cM/Mb to Morgans per bp
_UNIT_MORGANS = 1.0  # 1-Morgan material units for rate bootstrap (matches FamilyParameters.support_unit_morgans)
_TAIL_MORGANS = 0.5  # Tail-merge threshold (matches FamilyParameters.support_tail_morgans)

@kernel(
    overloads="f64[2]*6, b[1]*2, f64[1], i64[1], f64*2, b, f64[2], f64[1], i64[1]",
    cache=True,
    nogil=True,
)
def _site_emissions(base, base_kids, Ci, Cj, gi, gj, oi, oj, pos, unit, tau, tau_kids, xor, em, x, u):
    """Fill em[:n], x[:n] and u[:n] (each selected site's material unit, from ``unit``) for the pair's jointly
    observed selected sites; return (n, summed log row maxima).

    Selection, from the leave-pair-out parental law w: xor, the (1, 1) posterior >= tau; else the most likely pair has
    posterior >= tau and a heterozygous parent and, with tau_kids > 0, the other members alone (both slots latent:
    base_kids) support that unordered pair with posterior >= tau_kids. Emission: the pair's likelihood of each state
    (I_u I_v = 00, 01, 10, 11) averaged over w; xor stores (e00, (e01 + e10) / 2, e11) in em[:, 0:3]. Rows are
    divided by their maxima."""
    n = 0
    logm = 0.0
    M = pos.shape[0]
    w = np.empty(9)
    wk = np.empty(9)
    e = np.empty(4)
    for site in range(M):
        if not (oi[site] and oj[site]):
            continue
        mx = -1e308
        km = 0
        for k in range(9):
            w[k] = base[site, k] - Ci[site, k] - Cj[site, k]
            if w[k] > mx:
                mx = w[k]
                km = k
        tot = 0.0
        for k in range(9):
            w[k] = np.exp(w[k] - mx)
            tot += w[k]
        for k in range(9):
            w[k] /= tot
        if xor:
            if w[4] < tau:
                continue
        else:
            if w[km] < tau:
                continue
            gu0 = km // 3
            gv0 = km % 3
            if gu0 != 1 and gv0 != 1:
                continue
            if tau_kids > 0.0:
                mk = -1e308
                for k in range(9):
                    wk[k] = base_kids[site, k] - Ci[site, k] - Cj[site, k]
                    if wk[k] > mk:
                        mk = wk[k]
                tk = 0.0
                for k in range(9):
                    wk[k] = np.exp(wk[k] - mk)
                    tk += wk[k]
                support = wk[km] if gu0 == gv0 else wk[km] + wk[3 * gv0 + gu0]
                if support / tk < tau_kids:
                    continue
        for s in range(4):
            e[s] = 0.0
        for gu in range(3):
            for gv in range(3):
                weight = w[3 * gu + gv]
                if weight < 1e-300:
                    continue
                for iu in range(2):
                    for iv in range(2):
                        acc = 0.0
                        for su in range(2):
                            au_i = 0 if gu == 0 else (1 if gu == 2 else su)
                            sj = su if iu == 1 else 1 - su
                            au_j = 0 if gu == 0 else (1 if gu == 2 else sj)
                            for sv in range(2):
                                av_i = 0 if gv == 0 else (1 if gv == 2 else sv)
                                tj = sv if iv == 1 else 1 - sv
                                av_j = 0 if gv == 0 else (1 if gv == 2 else tj)
                                acc += 0.25 * gi[site, au_i + av_i] * gj[site, au_j + av_j]
                        e[2 * iu + iv] += weight * acc
        if xor:
            e0, e1, e2 = e[0], 0.5 * (e[1] + e[2]), e[3]
            m = max(e0, max(e1, e2))
            if m <= 0:
                continue
            em[n, 0] = e0 / m
            em[n, 1] = e1 / m
            em[n, 2] = e2 / m
        else:
            m = max(max(e[0], e[1]), max(e[2], e[3]))
            if m <= 0:
                continue
            for s in range(4):
                em[n, s] = e[s] / m
        x[n] = pos[site]
        u[n] = unit[site]
        logm += np.log(m)
        n += 1
    return n, logm


@kernel(
    overloads="f64[2], f64[1], i64[1], i64, f64*3, b, f64, f64[1]",
    cache=True,
    nogil=True,
)
def _chain_loglik(em, x, u, n, c, rho, ell, xor, eps, out):
    """Mirror-symmetric log-likelihood of the inheritance chain at rate c (Morgans per bp) with the artefact-stretch
    process (start rate rho per bp, mean length ell bp) and the isolated-error mixture eps. xor: em [n, 3] read as
    the exact label-free 3-state IBD Markov lumping S = I_u + I_v in {0, 1, 2} on both-heterozygous sites with
    stationary distribution pi = (1/4, 1/2, 1/4) and single-parent flip f = (1 - exp(-4 c d)) / 2; else em [n, 4].
    Averages forward and reverse predictive increments ``0.5 * (fwd_u + bwd_u)`` per material unit (A37-10),
    preserving the exact contig log-likelihood sum while guaranteeing exact chromosome-mirror invariance."""
    if n == 0:
        return 0.0
    K = 3 if xor else 4
    if rho == 0.0 or ell <= 0.0:
        k = 0.0
        pin = 0.0
    else:
        k = rho + 1.0 / ell
        pin = rho / k
    a = np.empty((K, 2))
    e = np.empty(K)
    b = np.empty((K, 2))
    pi = np.empty(K)
    if xor:
        pi[0] = 0.25
        pi[1] = 0.5
        pi[2] = 0.25
    else:
        for s in range(4):
            pi[s] = 0.25
    n_u = out.shape[0]
    fwd_u = np.zeros(n_u)
    bwd_u = np.zeros(n_u)
    ll_fwd = 0.0
    ll_bwd = 0.0
    for direction in range(2):
        ll_dir = 0.0
        for step_idx in range(n):
            site = step_idx if direction == 0 else (n - 1 - step_idx)
            bar = 0.0
            for s in range(K):
                ev = em[site, s]
                e[s] = ev
                bar += pi[s] * ev
            if eps > 0.0:
                for s in range(K):
                    e[s] = (1.0 - eps) * e[s] + eps * bar
            if step_idx == 0:
                tot = 0.0
                if pin == 0.0:
                    for s in range(K):
                        a[s, 0] = pi[s] * e[s]
                        a[s, 1] = 0.0
                        tot += a[s, 0]
                else:
                    for s in range(K):
                        a[s, 0] = pi[s] * (1.0 - pin) * e[s]
                        a[s, 1] = pi[s] * pin * bar
                        tot += a[s, 0] + a[s, 1]
            else:
                d = (x[site] - x[site - 1]) if direction == 0 else (x[site + 1] - x[site])
                if d < 0.0:
                    d = 0.0
                f = 0.5 * (1.0 - math.exp(-4.0 * c * d))
                g = 1.0 - f
                if xor:
                    gg = g * g
                    ff = f * f
                    fg = f * g
                    for nu in range(2):
                        b[0, nu] = gg * a[0, nu] + fg * a[1, nu] + ff * a[2, nu]
                        b[1, nu] = 2.0 * fg * (a[0, nu] + a[2, nu]) + (ff + gg) * a[1, nu]
                        b[2, nu] = ff * a[0, nu] + fg * a[1, nu] + gg * a[2, nu]
                else:
                    for nu in range(2):
                        t0 = g * a[0, nu] + f * a[2, nu]
                        t1 = g * a[1, nu] + f * a[3, nu]
                        t2 = f * a[0, nu] + g * a[2, nu]
                        t3 = f * a[1, nu] + g * a[3, nu]
                        b[0, nu] = g * t0 + f * t1
                        b[1, nu] = f * t0 + g * t1
                        b[2, nu] = g * t2 + f * t3
                        b[3, nu] = f * t2 + g * t3
                if pin == 0.0:
                    tot = 0.0
                    for s in range(K):
                        a[s, 0] = b[s, 0] * e[s]
                        a[s, 1] = 0.0
                        tot += a[s, 0]
                else:
                    q = math.exp(-k * d)
                    p01 = pin * (1.0 - q)
                    p11 = pin + (1.0 - pin) * q
                    tot = 0.0
                    for s in range(K):
                        n0 = b[s, 0] * (1.0 - p01) + b[s, 1] * (1.0 - p11)
                        n1 = b[s, 0] * p01 + b[s, 1] * p11
                        a[s, 0] = n0 * e[s]
                        a[s, 1] = n1 * bar
                        tot += a[s, 0] + a[s, 1]
            if tot <= 0.0:
                for j in range(n):
                    out[u[j]] = -np.inf
                return -np.inf
            step = math.log(tot)
            ll_dir += step
            if direction == 0:
                fwd_u[u[site]] += step
            else:
                bwd_u[u[site]] += step
            for s in range(K):
                a[s, 0] /= tot
                a[s, 1] /= tot
        if direction == 0:
            ll_fwd = ll_dir
        else:
            ll_bwd = ll_dir
    for k_u in range(n_u):
        out[k_u] += 0.5 * (fwd_u[k_u] + bwd_u[k_u])
    return 0.5 * (ll_fwd + ll_bwd)


@kernel(
    overloads="b, f64[2]*2, f64[3]*2, b[2], f64[1], i64[1], i64[2], f64[1]*4, f64*2, f64[5], f64[1]",
    parallel=True,
    cache=True,
    nogil=True,
)
def pair_tables(xor, base, base_kids, C, g, obs, pos, unit, pairs, rates, rhos, ells, epss, tau, tau_kids, ll, nsites):
    """ll[t, e, a, r, k]: pair t's chain log-likelihood at rates[r] (Morgans per bp), nuisance (rhos[a], ells[a]) and
    error mixture epss[e], split by the material unit k (``unit``: each site's unit, 0-based on this contig) of each
    site's predictive term; nsites[t]: its selected sites. The emission rows' maxima are a constant of each pair and
    drop out of every comparison. Pairs are independent; every value is computed by one thread in site order."""
    P = pairs.shape[0]
    M = pos.shape[0]
    R = rates.shape[0]
    A = rhos.shape[0]
    E = epss.shape[0]
    K = 3 if xor else 4
    pi = np.empty(K)
    if xor:
        pi[0] = 0.25
        pi[1] = 0.5
        pi[2] = 0.25
    else:
        for st in range(4):
            pi[st] = 0.25
    for t in numba.prange(P):
        i = pairs[t, 0]
        j = pairs[t, 1]
        x = np.empty(M)
        em = np.empty((M, 4))
        u = np.empty(M, np.int64)
        n, _lm = _site_emissions(base, base_kids, C[i], C[j], g[i], g[j], obs[i], obs[j], pos, unit, tau, tau_kids,
                                 xor, em, x, u)
        nsites[t] = n
        if n == 0:
            continue
        dists = np.empty(n)
        dists[0] = 0.0
        for s in range(1, n):
            d = x[s] - x[s - 1]
            dists[s] = d if d > 0.0 else 0.0
        pin_arr = np.empty(A)
        p01_arr = np.empty((A, n))
        p11_arr = np.empty((A, n))
        for q in range(A):
            rho = rhos[q]
            if rho == 0.0 or ells[q] <= 0.0:
                pin_arr[q] = 0.0
            else:
                k_rate = rho + 1.0 / ells[q]
                pin = rho / k_rate
                pin_arr[q] = pin
                for s in range(1, n):
                    qv = math.exp(-k_rate * dists[s])
                    p01_arr[q, s] = pin * (1.0 - qv)
                    p11_arr[q, s] = pin + (1.0 - pin) * qv
        e_base = np.empty((n, K))
        bar_arr = np.empty(n)
        for s in range(n):
            if xor:
                e0 = em[s, 0]
                e1 = em[s, 1]
                e2 = em[s, 2]
                e_base[s, 0] = e0
                e_base[s, 1] = e1
                e_base[s, 2] = e2
                bar_arr[s] = 0.25 * e0 + 0.5 * e1 + 0.25 * e2
            else:
                bv = 0.0
                for st in range(4):
                    e_base[s, st] = em[s, st]
                    bv += em[s, st] * 0.25
                bar_arr[s] = bv
        f_arr = np.empty(n)
        a = np.empty((K, 2))
        b = np.empty((K, 2))
        e_cur = np.empty(K)
        span = ll.shape[4]
        fwd_u = np.empty(span)
        bwd_u = np.empty(span)
        for r in range(R):
            mult = -4.0 * rates[r]
            for s in range(1, n):
                f_arr[s] = 0.5 * (1.0 - math.exp(mult * dists[s]))
            for z in range(E):
                eps = epss[z]
                one_m_eps = 1.0 - eps
                for q in range(A):
                    pin = pin_arr[q]
                    zero_rho = pin == 0.0
                    out_row = ll[t, z, q, r]
                    for k_u in range(span):
                        fwd_u[k_u] = 0.0
                        bwd_u[k_u] = 0.0
                    failed = False
                    for direction in range(2):
                        if failed:
                            break
                        for step_idx in range(n):
                            s = step_idx if direction == 0 else (n - 1 - step_idx)
                            bar = bar_arr[s]
                            if eps > 0.0:
                                for st in range(K):
                                    e_cur[st] = one_m_eps * e_base[s, st] + eps * bar
                            else:
                                for st in range(K):
                                    e_cur[st] = e_base[s, st]
                            if step_idx == 0:
                                tot = 0.0
                                if zero_rho:
                                    for st in range(K):
                                        a[st, 0] = pi[st] * e_cur[st]
                                        tot += a[st, 0]
                                else:
                                    for st in range(K):
                                        a[st, 0] = pi[st] * (1.0 - pin) * e_cur[st]
                                        a[st, 1] = pi[st] * pin * bar
                                        tot += a[st, 0] + a[st, 1]
                            else:
                                gap = s if direction == 0 else (s + 1)
                                fv = f_arr[gap]
                                gv = 1.0 - fv
                                if zero_rho:
                                    if xor:
                                        gg = gv * gv
                                        ff = fv * fv
                                        fg = fv * gv
                                        b0 = gg * a[0, 0] + fg * a[1, 0] + ff * a[2, 0]
                                        b1 = 2.0 * fg * (a[0, 0] + a[2, 0]) + (ff + gg) * a[1, 0]
                                        b2 = ff * a[0, 0] + fg * a[1, 0] + gg * a[2, 0]
                                        a[0, 0] = b0 * e_cur[0]
                                        a[1, 0] = b1 * e_cur[1]
                                        a[2, 0] = b2 * e_cur[2]
                                        tot = a[0, 0] + a[1, 0] + a[2, 0]
                                    else:
                                        t0 = gv * a[0, 0] + fv * a[2, 0]
                                        t1 = gv * a[1, 0] + fv * a[3, 0]
                                        t2 = fv * a[0, 0] + gv * a[2, 0]
                                        t3 = fv * a[1, 0] + gv * a[3, 0]
                                        a[0, 0] = (gv * t0 + fv * t1) * e_cur[0]
                                        a[1, 0] = (fv * t0 + gv * t1) * e_cur[1]
                                        a[2, 0] = (gv * t2 + fv * t3) * e_cur[2]
                                        a[3, 0] = (fv * t2 + gv * t3) * e_cur[3]
                                        tot = a[0, 0] + a[1, 0] + a[2, 0] + a[3, 0]
                                else:
                                    if xor:
                                        gg = gv * gv
                                        ff = fv * fv
                                        fg = fv * gv
                                        for nu in range(2):
                                            b[0, nu] = gg * a[0, nu] + fg * a[1, nu] + ff * a[2, nu]
                                            b[1, nu] = 2.0 * fg * (a[0, nu] + a[2, nu]) + (ff + gg) * a[1, nu]
                                            b[2, nu] = ff * a[0, nu] + fg * a[1, nu] + gg * a[2, nu]
                                    else:
                                        for nu in range(2):
                                            t0 = gv * a[0, nu] + fv * a[2, nu]
                                            t1 = gv * a[1, nu] + fv * a[3, nu]
                                            t2 = fv * a[0, nu] + gv * a[2, nu]
                                            t3 = fv * a[1, nu] + gv * a[3, nu]
                                            b[0, nu] = gv * t0 + fv * t1
                                            b[1, nu] = fv * t0 + gv * t1
                                            b[2, nu] = gv * t2 + fv * t3
                                            b[3, nu] = fv * t2 + gv * t3
                                    p01 = p01_arr[q, gap]
                                    p11 = p11_arr[q, gap]
                                    tot = 0.0
                                    for st in range(K):
                                        n0 = b[st, 0] * (1.0 - p01) + b[st, 1] * (1.0 - p11)
                                        n1 = b[st, 0] * p01 + b[st, 1] * p11
                                        a[st, 0] = n0 * e_cur[st]
                                        a[st, 1] = n1 * bar
                                        tot += a[st, 0] + a[st, 1]
                            if tot <= 0.0:
                                failed = True
                                break
                            step = math.log(tot)
                            if direction == 0:
                                fwd_u[u[s]] += step
                            else:
                                bwd_u[u[s]] += step
                            if zero_rho:
                                for st in range(K):
                                    a[st, 0] /= tot
                            else:
                                for st in range(K):
                                    a[st, 0] /= tot
                                    a[st, 1] /= tot
                    if failed:
                        for idx_all in range(n):
                            out_row[u[idx_all]] = -np.inf
                    else:
                        for k_u in range(span):
                            out_row[k_u] += 0.5 * (fwd_u[k_u] + bwd_u[k_u])


@kernel(
    overloads="f64[3]:?, i64[1], f64[2]",
    parallel=True,
    cache=True,
    nogil=True,
)
def _sum_member_rows(ancestry_child, rows, out):
    """Sum selected sample rows of ancestry_child [N, M, G^2] into out [M, G^2] without copying [n_rows, M, G^2]."""
    M, G2 = out.shape
    n_rows = len(rows)
    for m in numba.prange(M):
        for k in range(G2):
            acc = 0.0
            for r in range(n_rows):
                acc += ancestry_child[rows[r], m, k]
            out[m, k] = acc


@kernel(
    overloads="f64[2], i64*2, f64[3]*2, i64*2, f64[2]",
    parallel=True,
    cache=True,
    nogil=True,
)
def _class_family_table_parallel(member_sum, a, b, laws, posterior, M, n_chunks, out):
    """Parallelise class_family_table over disjoint site chunks and reduce in fixed chunk order."""
    nu, nv = out.shape
    chunks = np.empty((n_chunks, nu, nv), dtype=np.float64)
    for c in numba.prange(n_chunks):
        lo = (c * M) // n_chunks
        hi = ((c + 1) * M) // n_chunks
        class_family_table(member_sum, member_sum, 0.0, a, b, laws, posterior, lo, hi, chunks[c])
    for i in range(nu):
        for j in range(nv):
            total = 0.0
            for c in range(n_chunks):
                total += chunks[c, i, j]
            out[i, j] = total


def rate_grid(parameters: RateParameters = _DEFAULT_RATE) -> np.ndarray:
    """The log-spaced rate grid (cM/Mb)."""
    return np.geomspace(parameters.rate_low, parameters.rate_high, parameters.rate_points)


def _grid_argmax(rates: np.ndarray, ll: np.ndarray) -> float:
    """Maximiser of a log-likelihood tabulated on a log-spaced grid: the parabola through the best point and its two
    neighbours on log(rate); a grid edge (or a non-concave / non-finite triple) returns the grid point."""
    k = int(np.argmax(ll))
    if k == 0 or k == len(rates) - 1 or not np.all(np.isfinite(ll[k - 1 : k + 2])):
        return float(rates[k])
    return refined_maximum(rates, ll, k)


def _fit(table: np.ndarray, rates: np.ndarray) -> tuple[float, int, int, bool]:
    """(rate, error index, nuisance index, at a grid edge) of a composite table [E, A, R]."""
    e, a, r = np.unravel_index(int(np.argmax(table)), table.shape)
    return _grid_argmax(rates, table[e, a]), int(e), int(a), r in (0, len(rates) - 1)


@dataclass(frozen=True)
class _Family:
    family: int
    members: int
    model: str
    pairs: int
    table: np.ndarray | None  # [C, E, A, R], pair-weighted; None when not tabulated
    sites: float  # median selected sites per pair over the genome
    units: np.ndarray | None = None  # [U, E, A, R]: the same split by equal-material unit of the support axis


@dataclass(frozen=True)
class RateFit:
    """The estimate and its gate, before the working-map decision."""

    estimate: float
    interval: tuple[float, float]
    interval_kind: str
    meioses: int
    determined_sites: float
    error_rate: float
    artefact: tuple[float, float]
    at_grid_edge: bool
    per_chromosome: np.ndarray
    families: tuple[_Family, ...]
    family_estimate: dict[int, float]
    status: dict[int, str]
    inconsistency: dict[int, float]
    gate_passed: bool
    gate_reason: str

    @property
    def used_families(self) -> int:
        return sum(1 for value in self.status.values() if value == "used")


# Pairs per kernel call (execution grain only: bounds the [pairs, E, A, R, units] workspace).
_PAIR_CHUNK = 256


def _tabulate_plans(
    terms,
    plans,
    weights: dict[int, tuple[np.ndarray, np.ndarray]],
    unit_of: np.ndarray,
    n_units: int,
    parameters: RateParameters,
    threads: ThreadSource,
    contig_mask: np.ndarray | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Tabulate per-contig [C, E, A, R], per-unit [U, E, A, R], and per-pair site counts for ``plans``."""
    rates = rate_grid(parameters) * _PER_BP
    rhos = np.asarray([start / 1e6 for start, _ in parameters.artefacts], dtype=np.float64)
    ells = np.asarray([length * 1e3 for _, length in parameters.artefacts], dtype=np.float64)
    epss = np.asarray(parameters.error_rates, dtype=np.float64)
    bounds = np.concatenate(([0], np.cumsum(np.asarray(terms.chromosome_sites, dtype=np.int64))))
    contigs = len(bounds) - 1
    classed = getattr(terms, "class_prior", None) is not None
    shape = (contigs, len(epss), len(rhos), len(rates))
    tables = {f: np.zeros(shape) for f, *_ in plans}
    unit_tables = {f: np.zeros((max(1, n_units),) + shape[1:]) for f, *_ in plans}
    sites = {f: np.zeros(len(pairs)) for f, *_, pairs in plans}
    for c in range(contigs):
        lo, hi = int(bounds[c]), int(bounds[c + 1])
        if hi == lo or not plans or (contig_mask is not None and not contig_mask[c]):
            continue
        first_unit = int(unit_of[lo:hi].min())
        local_unit = np.ascontiguousarray(unit_of[lo:hi] - first_unit)
        span = int(local_unit.max()) + 1
        M = hi - lo
        C = np.array(terms.child[:, lo:hi], dtype=np.float64)
        prior = np.array(terms.log_prior[lo:hi], dtype=np.float64)
        g = np.array(terms.scaled[:, lo:hi], dtype=np.float64)
        obs = np.array(terms.observed[:, lo:hi], dtype=np.bool_)
        pos = np.array(terms.positions[lo:hi], dtype=np.float64)
        latent = (prior[:, :, None] + prior[:, None, :]).reshape(M, 9)
        laws = np.exp(np.asarray(terms.class_prior[:, lo:hi], dtype=np.float64)) if classed else None
        for f, rows, (u, v), model, pairs in plans:
            thread_count(threads)  # each family's pairs on the task's current share
            member_sum = C[rows].sum(0)
            if classed:
                # rl21: a latent slot's law is the classes' mean law under the family's class posterior
                slots, both = weights[f]
                lu = np.exp(np.asarray(terms.log_posterior[u, lo:hi], dtype=np.float64))[None] if u >= 0 else laws
                lv = np.exp(np.asarray(terms.log_posterior[v, lo:hi], dtype=np.float64))[None] if v >= 0 else laws
                base = np.ascontiguousarray(_mixed_law(slots, lu, lv) + member_sum)
                kids = base if model == "xor" else np.ascontiguousarray(_mixed_law(both, laws, laws) + member_sum)
            else:
                su = np.array(terms.log_posterior[u, lo:hi], dtype=np.float64) if u >= 0 else prior
                sv = np.array(terms.log_posterior[v, lo:hi], dtype=np.float64) if v >= 0 else prior
                base = np.ascontiguousarray((su[:, :, None] + sv[:, None, :]).reshape(M, 9) + member_sum)
                kids = base if model == "xor" else np.ascontiguousarray(latent + member_sum)
            nsites = np.zeros(len(pairs))
            acc = np.zeros(shape[1:] + (span,))
            for start in range(0, len(pairs), _PAIR_CHUNK):
                chunk = np.ascontiguousarray(pairs[start:start + _PAIR_CHUNK])
                ll = np.zeros((len(chunk),) + shape[1:] + (span,))
                counted = np.zeros(len(chunk))
                pair_tables(
                    model == "xor", base, kids, C, g, obs, pos, local_unit, chunk, rates, rhos, ells, epss,
                    float(parameters.site_posterior),
                    0.0 if model == "xor" else float(parameters.segregation_posterior),
                    ll, counted,
                )
                acc += ll.sum(0)
                nsites[start:start + len(chunk)] = counted
            acc /= len(rows) - 1
            unit_tables[f][first_unit:first_unit + span] += np.moveaxis(acc, -1, 0)
            tables[f][c] = acc.sum(-1)
            sites[f] += nsites
    return tables, unit_tables, sites


def _prepare_family_tables(
    terms, family: np.ndarray, parents: np.ndarray, parameters: RateParameters, threads: ThreadSource,
    contig_mask: np.ndarray | None = None,
) -> tuple[list[_Family], list, dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Tabulate families on ``terms.ranges`` and return ``(families, plans, class_weights, unit_of)``."""
    bounds = np.concatenate(([0], np.cumsum(np.asarray(terms.chromosome_sites, dtype=np.int64))))
    classed = getattr(terms, "class_prior", None) is not None
    members: dict[int, list[int]] = {}
    for sample, f in enumerate(np.asarray(family)):
        if f >= 0:
            members.setdefault(int(f), []).append(sample)
    plans = []  # (family, rows, slots, model, pairs) of tabulated families
    result: dict[int, _Family] = {}
    for f in sorted(members):
        m = members[f]
        n = len(m)
        if n < 2:
            continue
        u, v = (int(s) for s in parents[f])
        sequenced = (u >= 0) + (v >= 0)
        model = "two_indicator" if sequenced else "xor"
        pairs = np.asarray([(m[a], m[b]) for a in range(n) for b in range(a + 1, n)], dtype=np.int64)
        insufficient_info = n - 2 + 2 * sequenced < parameters.minimum_information
        # In 1-source mode, segregation_posterior >= 0.5 requires leave-pair-out children alone (both slots latent)
        # to support the parental genotype pair: n=2 has 0 other children (0 sites possible) and n=3 has only 1 other
        # child (passing only 1-3 MAF-edge artifact sites that inflate used_families and blow up bootstrap CIs).
        insufficient_seg = (
            not classed
            and sequenced > 0
            and parameters.segregation_posterior >= 0.5
            and n - 2 < parameters.minimum_information
        )
        if insufficient_info or insufficient_seg:
            result[f] = _Family(f, n, model, len(pairs), None, float("nan"))
            continue
        plans.append((f, np.asarray(m, dtype=np.int64), (u, v), model, pairs))
    if classed and plans:
        thread_count(threads)
        # Precompute exp(ancestry_prior) and reuse scratch buffers once outside the family loop.
        ancestry_laws = np.ascontiguousarray(np.exp(np.asarray(terms.ancestry_prior, dtype=np.float64)))
        ancestry_child = np.ascontiguousarray(terms.ancestry_child, dtype=np.float64)
        member_buf = np.empty(ancestry_child.shape[1:], dtype=np.float64)
        posterior_buf = np.zeros((2, ancestry_laws.shape[1], ancestry_laws.shape[2]), dtype=np.float64)
        weights = {
            f: _class_weights(
                terms,
                rows,
                slots,
                laws=ancestry_laws,
                ancestry_child=ancestry_child,
                member_buf=member_buf,
                posterior_buf=posterior_buf,
            )
            for f, rows, slots, _, _ in plans
        }
        del ancestry_laws, member_buf, posterior_buf
    else:
        weights = {}
    unit_of = np.zeros(int(bounds[-1]), np.int64)
    for k, (first, stop) in enumerate(terms.ranges):
        unit_of[first:stop] = k
    n_units = max(1, len(terms.ranges))
    tables, unit_tables, sites = _tabulate_plans(
        terms, plans, weights, unit_of, n_units, parameters, threads, contig_mask
    )
    for f, rows, _, model, pairs in plans:
        result[f] = _Family(f, len(rows), model, len(pairs), tables[f], float(np.median(sites[f])), unit_tables[f])
    return [result[f] for f in sorted(result)], plans, weights, unit_of


def _family_tables(terms, family: np.ndarray, parents: np.ndarray, parameters, threads,
                   contig_mask: np.ndarray | None = None) -> list[_Family]:
    """Each family's pair-weighted composite tables, per contig [C, E, A, R] and per equal-material unit of the
    support axis [U, E, A, R] (FamilyTerms.ranges: 1-Morgan units of the working map, DESIGN_417 D5), and its median
    selected sites per pair. Contigs outside ``contig_mask`` are not tabulated (zero rows). Contigs are the outer loop
    (one copy of a contig's terms), families the inner; every value is independent of the order."""
    families, _, _, _ = _prepare_family_tables(terms, family, parents, parameters, threads, contig_mask)
    return families


def _class_weights(
    terms,
    rows,
    slots,
    *,
    laws: np.ndarray | None = None,
    ancestry_child: np.ndarray | None = None,
    member_buf: np.ndarray | None = None,
    posterior_buf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """rl21: a family's class posteriors from all its members over every family site, on the family fit's own terms
    (child terms over parental configurations): (the weights of its slots' laws [n_u, n_v], n = 1 for a sequenced
    slot; the weights [K, K] with both slots latent). Classes are constant over the genome, so the posterior is that
    of the whole genome; it does not use which sites a pair shares."""
    u, v = slots
    child_arr = np.ascontiguousarray(terms.ancestry_child, dtype=np.float64) if ancestry_child is None else ancestry_child
    rows_arr = np.require(rows, dtype=np.int64, requirements=("C", "W"))
    member_sum = np.empty(child_arr.shape[1:], dtype=np.float64) if member_buf is None else member_buf
    if member_sum.shape[0]:
        _sum_member_rows(child_arr, rows_arr, member_sum)
    if laws is None:
        laws = np.ascontiguousarray(np.exp(np.asarray(terms.ancestry_prior, dtype=np.float64)))
    classes, M, G = laws.shape
    if u >= 0 or v >= 0:
        posterior = np.zeros((2, M, G), dtype=np.float64) if posterior_buf is None else posterior_buf
        if u >= 0:
            posterior[0] = terms.ancestry_posterior[u]
        if v >= 0:
            posterior[1] = terms.ancestry_posterior[v]
    else:
        posterior = np.empty((0, 0, 0), dtype=np.float64)

    held = None
    if terms.ancestry_composition is not None:
        held, class_type, sample_type = terms.ancestry_composition
        held = held[0][rows_arr].sum(axis=0)  # the members' ancestry along the map, by the parents' transmitted shares

    n_chunks = max(1, min(M // 512 if M >= 512 else 1, 4 * int(numba.get_num_threads())))

    def weights(a: int, b: int, su: int, sv: int) -> np.ndarray:
        table = np.empty((classes if a < 0 else 1, classes if b < 0 else 1), dtype=np.float64)
        if n_chunks > 1 and M > 0:
            with bounded_team(n_chunks):
                _class_family_table_parallel(member_sum, a, b, laws, posterior, M, n_chunks, table)
        else:
            class_family_table(member_sum, member_sum, 0.0, a, b, laws, posterior, 0, M, table)
        if held is not None:
            tu = class_type if a < 0 else sample_type[[su]]
            tv = class_type if b < 0 else sample_type[[sv]]
            table += held[tu[:, None], tv[None, :]]
        table = np.exp(table - table.max())  # the classes' prior weights are equal
        return table / table.sum()

    both = weights(-1, -1, u, v)
    return (both if u < 0 and v < 0 else weights(0 if u >= 0 else -1, 1 if v >= 0 else -1, u, v)), both


def _mixed_law(weights: np.ndarray, laws_u: np.ndarray, laws_v: np.ndarray) -> np.ndarray:
    """float64 [M, 9]: log sum_{a, b} weights[a, b] laws_u[a, i, g_u] laws_v[b, i, g_v], the slots' joint law."""
    joint = np.einsum("ab,amg,bmh->mgh", weights, laws_u, laws_v)
    return np.log(np.maximum(joint, 1e-300)).reshape(joint.shape[0], 9)


def _exclude_inconsistent(families: list[_Family], threshold: float):
    """Drop, one at a time, the family whose composite log-likelihood ratio between its own maximum and the
    leave-one-family-out pooled maximiser (shared nuisances) is largest, while it exceeds ``threshold`` nats and at
    least three families are present (leaving at least two). Ties are broken by canonical table order rather than
    published family ID so exclusions are invariant to input sample order."""
    keep = {item.family: item for item in families}
    dropped = {}
    if len(keep) < 3:
        return [keep[k] for k in sorted(keep)], dropped
    raw_keys = sorted(keep)
    X_full_raw = np.stack([keep[k].table for k in raw_keys])
    init_order = _canonical_family_order(X_full_raw)
    keys_all = [raw_keys[int(i)] for i in init_order]
    X_full_all = X_full_raw[init_order]
    X_all = X_full_all.sum(axis=1)
    own_max_all = np.asarray([float(X_all[i].max()) for i in range(len(keys_all))], dtype=np.float64)
    fin_abs = np.where(np.isfinite(X_full_all), np.abs(X_full_all), 0.0)
    row_max_abs = fin_abs.max(axis=tuple(range(1, fin_abs.ndim)), initial=0.0)
    cur_max_abs = float(row_max_abs.max(initial=0.0))
    cur_scale = 2.0 ** math.floor(math.log2(cur_max_abs)) if cur_max_abs > 0.0 else 1.0
    alive = list(range(len(keys_all)))
    while len(alive) >= 3:
        X = X_all[alive]
        total = X.sum(0)
        all_finite = bool(np.isfinite(total).all())
        if not all_finite:
            is_fin = np.isfinite(X)
            fin_vals = np.where(is_fin, X, 0.0)
            with np.errstate(over="ignore"):
                fin_sum = fin_vals.sum(axis=0)
            if not np.isfinite(fin_sum).all():
                # Exact power-of-two rescaling prevents float64 sum overflow while preserving argmax and O(F_r G_r).
                scale_pow = math.ldexp(1.0, -len(alive).bit_length())
                fin_vals = fin_vals * scale_pow
                fin_sum = fin_vals.sum(axis=0)
            nan_cnt = np.isnan(X).sum(axis=0)
            pos_cnt = np.isposinf(X).sum(axis=0)
            neg_cnt = np.isneginf(X).sum(axis=0)
        lrs = np.empty(len(alive), dtype=np.float64)
        for i in range(len(alive)):
            xi = X[i]
            if all_finite:
                loo = total - xi
            else:
                r_nan = nan_cnt - np.isnan(xi)
                r_pos = pos_cnt - np.isposinf(xi)
                r_neg = neg_cnt - np.isneginf(xi)
                loo = fin_sum - fin_vals[i]
                bad_nan = (r_nan > 0) | ((r_pos > 0) & (r_neg > 0))
                loo = np.where(bad_nan, np.nan, np.where(r_pos > 0, np.inf, np.where(r_neg > 0, -np.inf, loo)))
            index = np.unravel_index(int(np.argmax(loo)), loo.shape)
            lrs[i] = float(own_max_all[alive[i]] - xi[index])
        valid = ~np.isnan(lrs)
        if not np.any(valid):
            break
        best_lr = float(np.max(lrs[valid]))
        if not (best_lr > threshold):
            break
        cutoff = best_lr if math.isinf(best_lr) else best_lr - 1e-9
        pick = int(np.flatnonzero(valid & (lrs >= cutoff))[0])
        popped = alive.pop(pick)
        worst = keys_all[popped]
        dropped[worst] = float(lrs[pick])
        del keep[worst]
        if len(alive) >= 3 and float(row_max_abs[popped]) == cur_max_abs:
            new_max = float(row_max_abs[alive].max(initial=0.0))
            new_scale = 2.0 ** math.floor(math.log2(new_max)) if new_max > 0.0 else 1.0
            if new_scale != cur_scale:
                sub_order = _canonical_family_order(X_full_all[alive])
                alive = [alive[int(i)] for i in sub_order]
                cur_scale = new_scale
            cur_max_abs = new_max
    return [keep[k] for k in sorted(keep)], dropped


def _canonical_family_order(X: np.ndarray) -> np.ndarray:
    """Deterministic, sample-order- and sample-name-invariant ordering of family rows ``X`` [F, U, E, A, R].

    Quantises finite entries against a single shared power-of-two scale (8 decimal digits, well above floating-point
    summation noise) so permuting input samples or family IDs gives the same bootstrap family order.
    """
    F = X.shape[0]
    if F <= 1:
        return np.arange(F, dtype=np.int64)
    finite = np.isfinite(X)
    vals = np.where(finite, X, 0.0)
    max_abs = float(np.max(np.abs(vals))) if vals.size else 0.0
    scale = 2.0 ** math.floor(math.log2(max_abs)) if max_abs > 0.0 else 1.0
    q = np.rint((vals / scale) * 1e8).astype(np.int64)
    q_flat = q.reshape(F, -1)
    q_unit = q.reshape(F, X.shape[1], -1).sum(axis=2)
    q_rate = q.sum(axis=(1, 2, 3))
    finite_counts = finite.reshape(F, -1).sum(axis=1)
    nz_counts = np.count_nonzero(vals.reshape(F, -1), axis=1)
    summary = [
        (
            int(finite_counts[f]),
            int(nz_counts[f]),
            int(q_flat[f].sum()),
            tuple(int(v) for v in q_unit[f]),
            tuple(int(v) for v in q_rate[f]),
        )
        for f in range(F)
    ]
    if len(set(summary)) == F:
        return np.asarray(sorted(range(F), key=summary.__getitem__), dtype=np.int64)
    full = [
        (summary[f], tuple(q_flat[f].tolist()), tuple(finite[f].ravel().tolist()))
        for f in range(F)
    ]
    return np.asarray(sorted(range(F), key=full.__getitem__), dtype=np.int64)


def _canonical_unit_order(X: np.ndarray) -> np.ndarray:
    """Deterministic, chromosome-mirror- and family-order-invariant ordering of material units ``X`` [F, U, E, A, R].

    Quantises finite entries against a single shared power-of-two scale (8 decimal digits) and aggregates across
    families symmetrically (totals, rate profiles, and sorted per-family signatures) so unit order is invariant
    under both chromosome reversal and family permutation before bootstrap resampling (A37-10).
    """
    F, U = X.shape[0], X.shape[1]
    if U <= 1:
        return np.arange(U, dtype=np.int64)
    finite = np.isfinite(X)
    vals = np.where(finite, X, 0.0)
    max_abs = float(np.max(np.abs(vals))) if vals.size else 0.0
    scale = 2.0 ** math.floor(math.log2(max_abs)) if max_abs > 0.0 else 1.0
    q = np.rint((vals / scale) * 1e8).astype(np.int64)
    q_fu = q.reshape(F, U, -1).sum(axis=2)  # [F, U]
    q_rate = q.sum(axis=(0, 2, 3))  # [U, R]
    finite_u = finite.reshape(F, U, -1).sum(axis=(0, 2))
    nz_u = np.count_nonzero(vals.reshape(F, U, -1), axis=(0, 2))
    summary = [
        (
            int(finite_u[u]),
            int(nz_u[u]),
            int(q_fu[:, u].sum()),
            tuple(int(v) for v in q_rate[u]),
            tuple(sorted(int(v) for v in q_fu[:, u])),
        )
        for u in range(U)
    ]
    if len(set(summary)) == U:
        return np.asarray(sorted(range(U), key=summary.__getitem__), dtype=np.int64)
    full = [
        (
            summary[u],
            tuple(sorted((tuple(q[f, u].ravel().tolist()), tuple(finite[f, u].ravel().tolist())) for f in range(F))),
        )
        for u in range(U)
    ]
    return np.asarray(sorted(range(U), key=full.__getitem__), dtype=np.int64)


def _bootstrap(X: np.ndarray, rates: np.ndarray, parameters: RateParameters):
    """Two-level percentile bootstrap of the estimate from family tables X [F, U, E, A, R] split by equal-material
    unit (nuisances refitted): with at least minimum_interval_units units, families with replacement and then each
    drawn family's units with replacement ("family_unit"); with less material but that many families, families only
    ("family"). No count of chromosomes enters (owner, 13 Nov 2026: material, not chromosomes). Both material units
    and family rows are canonicalised by content before resampling so bootstrap intervals are invariant to chromosome
    mirror, sample order, and family numbering."""
    F = X.shape[0]
    units = X.shape[1]
    rng = np.random.default_rng(parameters.bootstrap_seed)
    unit_order = _canonical_unit_order(X)
    unit_ordered = X[:, unit_order]
    order = _canonical_family_order(unit_ordered)
    ordered = unit_ordered[order]
    if units >= parameters.minimum_interval_units:
        kind, by_family = "family_unit", ordered
    elif F >= parameters.minimum_interval_units:
        kind, by_family = "family", ordered.sum(1, keepdims=True)
    else:
        return (float("nan"), float("nan")), "none"
    Cn = by_family.shape[1]
    reps = int(parameters.bootstrap_replicates)
    flat = np.ascontiguousarray(by_family.reshape(F * Cn, -1), dtype=np.float64)
    W = np.zeros((reps, F * Cn), dtype=np.float64)
    for rep in range(reps):
        for f in rng.integers(0, F, F).tolist():
            if Cn > 1:
                np.add.at(W[rep], int(f) * Cn + rng.integers(0, Cn, Cn), 1.0)
            else:
                W[rep, int(f)] += 1.0
    if np.isfinite(flat).all():
        accs = (W @ flat).reshape((reps,) + X.shape[2:])
    else:
        accs = np.empty((reps,) + X.shape[2:], dtype=np.float64)
        for rep in range(reps):
            nz = np.flatnonzero(W[rep] > 0.0)
            accs[rep] = (W[rep, nz] @ flat[nz]).reshape(X.shape[2:]) if len(nz) else 0.0
    draws = np.asarray([_fit(accs[rep], rates)[0] for rep in range(reps)])
    return (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))), kind


def _estimated_units(
    terms,
    estimate: float,
    used: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Partition the included contigs' physical positions into 1-Morgan material units at ``estimate`` (cM/Mb)."""
    bounds = np.concatenate(([0], np.cumsum(np.asarray(terms.chromosome_sites, dtype=np.int64))))
    total_sites = int(bounds[-1])
    unit_of = np.full(total_sites, -1, dtype=np.int64)
    parts: list[np.ndarray] = []
    slices: list[tuple[int, int]] = []
    offset = 0.0
    scale = float(estimate) * _PER_BP
    for c in range(len(bounds) - 1):
        lo, hi = int(bounds[c]), int(bounds[c + 1])
        if hi == lo or not used[c]:
            continue
        pos_c = np.asarray(terms.positions[lo:hi], dtype=np.float64)
        coords_c = offset + (pos_c - pos_c[0]) * scale
        parts.append(coords_c)
        slices.append((lo, hi))
        offset += float((pos_c[-1] - pos_c[0]) * scale)
    if not parts:
        return unit_of, 0
    coordinates = np.concatenate(parts)
    dense, units = partition_coordinates(coordinates, _UNIT_MORGANS, _TAIL_MORGANS)
    n_units = len(units)
    if n_units == 0 or sum(m for _, _, m, _ in units) <= 0.0:
        dense = np.zeros(len(coordinates), dtype=np.int64)
        n_units = 1
    cursor = 0
    for lo, hi in slices:
        length = hi - lo
        unit_of[lo:hi] = dense[cursor : cursor + length]
        cursor += length
    return unit_of, n_units


def _same_unit_partition(unit_init: np.ndarray, unit_est: np.ndarray, terms, used: np.ndarray) -> bool:
    """Whether ``unit_init`` and ``unit_est`` induce the exact same site-to-unit partition on the ``used`` contigs."""
    bounds = np.concatenate(([0], np.cumsum(np.asarray(terms.chromosome_sites, dtype=np.int64))))
    init_parts: list[np.ndarray] = []
    est_parts: list[np.ndarray] = []
    for c in range(len(bounds) - 1):
        lo, hi = int(bounds[c]), int(bounds[c + 1])
        if hi == lo or not used[c]:
            continue
        init_parts.append(unit_init[lo:hi])
        est_parts.append(unit_est[lo:hi])
    if not init_parts:
        return True
    u_init = np.concatenate(init_parts)
    u_est = np.concatenate(est_parts)
    _, inv_init = np.unique(u_init, return_inverse=True)
    return bool(np.array_equal(inv_init, u_est))


def estimate_rate(
    terms, family: np.ndarray, parents: np.ndarray, parameters: RateParameters = _DEFAULT_RATE, *,
    threads: ThreadSource = 1, contig_mask: np.ndarray | None = None,
) -> RateFit:
    """Fit the genome-wide rate on ``terms`` (a FamilyTerms with positions, scaled likelihoods and observations)
    from the relatedness families (``family`` per sample, ``parents`` per family) and apply the gate.
    ``contig_mask``: the contigs the fit uses (the map-free contigs of a genome that also has map files: the estimate
    stands in for the fallback rate only); None: every contig. Per-chromosome values of the others are NaN."""
    rates = rate_grid(parameters)
    contigs = len(terms.chromosome_sites)
    families, plans, class_weights, unit_of_init = _prepare_family_tables(
        terms, family, parents, parameters, threads, contig_mask
    )
    status = {item.family: "too_little_information" for item in families if item.table is None}
    min_family_sites = max(2.0, min(50.0, 0.05 * float(parameters.minimum_determined_sites)))
    informative = [item for item in families if item.table is not None and item.sites >= min_family_sites]
    status.update(
        {
            item.family: "no_informative_sites"
            for item in families
            if item.table is not None and not (item.sites >= min_family_sites)
        }
    )
    kept, dropped = _exclude_inconsistent(informative, parameters.inconsistency_nats)
    status.update({f: "inconsistent" for f in dropped})
    status.update({item.family: "used" for item in kept})
    family_estimate = {item.family: _fit(item.table.sum(0), rates)[0] for item in informative}
    nan2 = (float("nan"), float("nan"))
    if not kept:
        return RateFit(
            float("nan"), nan2, "none", 0, float("nan"), float("nan"), nan2, False, np.full(contigs, np.nan),
            tuple(families), family_estimate, status, dropped, False, "no informative family",
        )
    X = np.stack([item.table for item in kept])  # [F, C, E, A, R]
    estimate, e, a, edge = _fit(X.sum((0, 1)), rates)
    start, length = parameters.artefacts[a]
    used = np.ones(X.shape[1], bool) if contig_mask is None else np.asarray(contig_mask, bool)
    chromosome_profiles = X[:, :, e, a].sum(axis=0)
    # A flat profile has no rate estimate. In particular, no qualifying pair sites
    # gives a zero profile and must not present the first grid point as evidence.
    per_chromosome = np.asarray([
        _grid_argmax(rates, profile) if included and np.any(profile != profile[0]) else float("nan")
        for included, profile in zip(used, chromosome_profiles, strict=True)
    ])
    # Partition bootstrap material units at the estimated rate rather than the supplied fallback map so a 10x-low
    # fallback does not collapse units and a 10x-high fallback cannot fabricate fake units on < 5 true Morgans.
    if np.isfinite(estimate) and estimate > 0.0:
        unit_of_est, n_units_est = _estimated_units(terms, estimate, used)
    else:
        unit_of_est, n_units_est = unit_of_init, max(1, len(terms.ranges))
    if _same_unit_partition(unit_of_init, unit_of_est, terms, used):
        Xu = np.stack([item.units for item in kept])  # [F, U, E, A, R]
        occupied = np.flatnonzero(np.any(Xu != 0, axis=(0, 2, 3, 4)))
        n_occupied = len(occupied)
        interval, kind = _bootstrap(np.ascontiguousarray(Xu[:, occupied]), rates, parameters)
    elif n_units_est < parameters.minimum_interval_units:
        # Fewer than minimum_interval_units estimated Morgans: family_unit bootstrap cannot run; family-only
        # bootstrap (if len(kept) >= minimum_interval_units) needs only family totals already in X.
        n_occupied = n_units_est
        interval, kind = _bootstrap(np.ascontiguousarray(X.sum(axis=1, keepdims=True)), rates, parameters)
    else:
        kept_ids = {item.family for item in kept}
        kept_plans = [plan for plan in plans if plan[0] in kept_ids]
        _, est_unit_tables, _ = _tabulate_plans(
            terms, kept_plans, class_weights, unit_of_est, n_units_est, parameters, threads, contig_mask
        )
        Xu = np.stack([est_unit_tables[item.family] for item in kept])
        occupied = np.flatnonzero(np.any(Xu != 0, axis=(0, 2, 3, 4)))
        n_occupied = len(occupied)
        interval, kind = _bootstrap(np.ascontiguousarray(Xu[:, occupied]), rates, parameters)
    weights = np.asarray([2 * item.members for item in kept], dtype=np.float64)
    sites = float(np.sum(weights * np.asarray([item.sites for item in kept])) / np.sum(weights))
    meioses = int(weights.sum())
    if edge or estimate <= parameters.edge_low or estimate >= parameters.edge_high:
        passed, reason = False, "estimate at grid edge"
    elif sites < parameters.minimum_determined_sites:
        passed, reason = False, (
            f"weighted determined sites per pair {sites:.0f} < {parameters.minimum_determined_sites:.0f}"
        )
    elif kind == "none":
        passed, reason = False, f"{n_occupied} material units and {len(kept)} families: no interval"
    else:
        half = (interval[1] - interval[0]) / 2 / estimate
        label = kind.replace("_", " x ")
        if half > parameters.maximum_half_width:
            passed, reason = False, f"{label} 95 % half-width {half:.0%} > {parameters.maximum_half_width:.0%}"
        else:
            passed, reason = True, f"{label} interval [{interval[0]:.2f}, {interval[1]:.2f}]"
    return RateFit(
        estimate, interval, kind, meioses, sites, float(parameters.error_rates[e]), (float(start), float(length)),
        bool(edge), per_chromosome, tuple(families), family_estimate, status, dropped, passed, reason,
    )


def _rate_text(value: float) -> str:
    return f"{value:.3g}"


def decide(
    fit: RateFit,
    contigs: tuple[str, ...],
    *,
    supplied_rate: float,
    map_free_contigs: tuple[str, ...],
    rate_estimate: str,
    parameters: RateParameters = _DEFAULT_RATE,
) -> RecombinationRateEstimate:
    """The working-map decision. Unless ``rate_estimate`` is adopt the supplied rate is kept (veto and ignore: the
    early estimate is a diagnostic). With adopt, the estimate replaces the supplied fallback rate (contigs without a
    map file and the stretches beyond every file's knots) when the gate passes, the supplied rate lies outside the
    estimate's 95 % interval and at least minimum_adoption_families informative families were used: with fewer,
    between-family variation in the rate cannot be measured, whatever the interval. A map file's own distances never
    change. The warning (empty when none) is reported once in the run log and in the report."""
    infer_rate = rate_estimate == "adopt"
    low, high = fit.interval
    outside = fit.gate_passed and not (low <= supplied_rate <= high)
    enough = fit.used_families >= parameters.minimum_adoption_families
    kind = fit.interval_kind.replace("_", " x ")
    summary = (
        f"genome-wide recombination rate estimated from relatives {_rate_text(fit.estimate)} cM/Mb, 95 % {kind} "
        f"interval [{low:.2f}, {high:.2f}] ({fit.meioses} meioses, {fit.used_families} families)"
    )
    supplied = f"the supplied fallback rate {_rate_text(supplied_rate)} cM/Mb"
    few = (
        f"the estimate rests on {fit.used_families} informative "
        f"famil{'y' if fit.used_families == 1 else 'ies'}; --rate-estimate adopt adopts it only with at least "
        f"{parameters.minimum_adoption_families}"
    )
    decision, working, warning = "kept", float(supplied_rate), ""
    if not fit.gate_passed:
        reason = f"gate failed: {fit.gate_reason}"
    elif not map_free_contigs:
        reason = "every contig has a map file"
    elif not outside:
        reason = "the supplied rate lies inside the interval"
    elif infer_rate and enough:
        digits = parameters.working_digits
        decision, working = "adopted", float(f"{fit.estimate:.{digits}g}")
        reason = "rate_estimate = adopt: the supplied rate lies outside the interval"
    elif infer_rate:
        reason = f"rate_estimate = adopt: fewer than {parameters.minimum_adoption_families} informative families"
        warning = f"{summary}; {supplied} lies outside it, but {few}, so the supplied rate is kept."
    else:
        reason = f"the supplied rate lies outside the interval (rate_estimate = {rate_estimate})"
        advice = (
            "set [genetic_map] rate_cm_per_mb, or run with --rate-estimate adopt ([genetic_map] rate_estimate = "
            "\"adopt\") to use the estimate" if enough else f"set [genetic_map] rate_cm_per_mb ({few})"
        )
        warning = f"{summary}; {supplied} lies outside it. Contigs without a map file keep the supplied rate: {advice}."
    rows = fit.families
    return RecombinationRateEstimate(
        estimate_cm_per_mb=float(fit.estimate),
        interval_low_cm_per_mb=float(low),
        interval_high_cm_per_mb=float(high),
        interval_kind=fit.interval_kind,
        meioses=int(fit.meioses),
        determined_sites=float(fit.determined_sites),
        error_rate=float(fit.error_rate),
        artefact_rate_per_mb=float(fit.artefact[0]),
        artefact_length_kb=float(fit.artefact[1]),
        at_grid_edge=bool(fit.at_grid_edge),
        contigs=tuple(contigs),
        per_chromosome_cm_per_mb=np.asarray(fit.per_chromosome, dtype=np.float64),
        family=np.asarray([item.family for item in rows], dtype=np.int64),
        family_members=np.asarray([item.members for item in rows], dtype=np.int64),
        family_model=tuple(item.model for item in rows),
        family_pairs=np.asarray([item.pairs for item in rows], dtype=np.int64),
        family_sites=np.asarray([item.sites for item in rows], dtype=np.float64),
        family_estimate_cm_per_mb=np.asarray(
            [fit.family_estimate.get(item.family, float("nan")) for item in rows], dtype=np.float64
        ),
        family_status=tuple(fit.status[item.family] for item in rows),
        family_inconsistency=np.asarray(
            [fit.inconsistency.get(item.family, float("nan")) for item in rows], dtype=np.float64
        ),
        gate_passed=bool(fit.gate_passed),
        gate_reason=fit.gate_reason,
        supplied_rate_cm_per_mb=float(supplied_rate),
        rate_estimate=str(rate_estimate),
        map_free_contigs=tuple(map_free_contigs),
        decision=decision,
        decision_reason=reason,
        working_rate_cm_per_mb=working,
        warning=warning,
    )
