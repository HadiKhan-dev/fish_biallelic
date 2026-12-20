"""Plain-Python oracles of the rate estimator's pair chain (docs/methods/relatedness.md#rl20).

The production kernels are ``science.relatedness.rate._site_emissions_window`` and ``_pair_tables_window`` (hoisted
exponentials, offsets into genome-wide arrays, a window of material units). These three functions are the direct,
unwindowed form of the same arithmetic: one pair's selected-site emissions, one chain log-likelihood at one grid
point, and the whole grid for a list of pairs. The first two were compiled kernels of the package until 4.50 (with a
hoisted ``pair_tables``), although no production code called them; they live here so that tests keep an independent
reference and no run compiles them. They run as ordinary Python: use small inputs.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["site_emissions", "chain_loglik", "pair_tables", "production_tables"]


def production_tables(
    xor, base, base_kids, C, g, obs, pos, unit, pairs, rates, rhos, ells, epss, tau, tau_kids, units, offset=0
):
    """Call the shipped kernel ``rate._pair_tables_window`` as the rate estimator does (read-only C-contiguous arrays,
    genome arrays read at ``offset``) and return ``(ll [pairs, eps, nuisance, rate, units], selected sites [pairs])``.
    ``C``, ``g`` and ``obs`` are indexed [sample, offset + site]; ``g`` keeps its float width (32 or 64 bits)."""
    from haplotype_reconstruction.science.relatedness import rate
    from haplotype_reconstruction.science.relatedness.ancestry import _ro_array

    ll = np.zeros((len(pairs), len(epss), len(rhos), len(rates), int(units)))
    counted = np.zeros(len(pairs))
    rate._pair_tables_window(
        bool(xor), _ro_array(base, np.float64), _ro_array(base_kids, np.float64), _ro_array(C, np.float64),
        _ro_array(g), _ro_array(obs, np.bool_), int(offset), int(offset), int(offset), _ro_array(pos, np.float64),
        _ro_array(unit, np.int64), _ro_array(pairs, np.int64), _ro_array(rates, np.float64),
        _ro_array(rhos, np.float64), _ro_array(ells, np.float64), _ro_array(epss, np.float64),
        float(tau), float(tau_kids), ll, counted,
    )
    return ll, counted


def _smooth_prob_gate(p: float, tau: float, width_logit: float = 1.0) -> float:
    """Plain-Python oracle of ``rate._smooth_prob_gate`` (D03-30)."""
    if tau <= 0.0:
        return 1.0
    if tau >= 1.0:
        return 1.0 if p >= 1.0 else 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    l_tau = math.log(tau / (1.0 - tau))
    l_p = math.log(p / (1.0 - p))
    if l_p >= l_tau:
        return 1.0
    lo = l_tau - width_logit
    if l_p <= lo:
        return 0.0
    t = (l_p - lo) / width_logit
    return t * t * (3.0 - 2.0 * t)


def site_emissions(base, base_kids, Ci, Cj, gi, gj, oi, oj, pos, unit, tau, tau_kids, xor, em, x, u):
    """Fill em[:n], x[:n] and u[:n] (each active site's material unit, from ``unit``) for the pair's jointly
    observed sites; return ``(n, effective_sites)``.

    Soft segregation weighting (D03-30): matches ``rate._site_emissions_window``."""
    n = 0
    eff_sites = 0.0
    M = pos.shape[0]
    w = np.empty(9)
    wk = np.empty(9)
    e = np.empty(4)
    width_logit = 1.0
    for site in range(M):
        if not (oi[site] and oj[site]):
            continue
        mx = -1e308
        for k in range(9):
            w[k] = base[site, k] - Ci[site, k] - Cj[site, k]
            if w[k] > mx:
                mx = w[k]
        tot = 0.0
        for k in range(9):
            w[k] = math.exp(w[k] - mx)
            tot += w[k]
        for k in range(9):
            w[k] /= tot
        if xor:
            alpha = _smooth_prob_gate(w[4], tau, width_logit)
            if alpha <= 0.0:
                continue
        else:
            a1 = _smooth_prob_gate(w[1], tau, width_logit)
            a3 = _smooth_prob_gate(w[3], tau, width_logit)
            a4 = _smooth_prob_gate(w[4], tau, width_logit)
            a5 = _smooth_prob_gate(w[5], tau, width_logit)
            a7 = _smooth_prob_gate(w[7], tau, width_logit)
            if a1 <= 0.0 and a3 <= 0.0 and a4 <= 0.0 and a5 <= 0.0 and a7 <= 0.0:
                continue
            if tau_kids > 0.0:
                mk = -1e308
                for k in range(9):
                    wk[k] = base_kids[site, k] - Ci[site, k] - Cj[site, k]
                    if wk[k] > mk:
                        mk = wk[k]
                tk = 0.0
                for k in range(9):
                    wk[k] = math.exp(wk[k] - mk)
                    tk += wk[k]
                inv_tk = 1.0 / tk
                g01 = _smooth_prob_gate((wk[1] + wk[3]) * inv_tk, tau_kids, width_logit)
                g11 = _smooth_prob_gate(wk[4] * inv_tk, tau_kids, width_logit)
                g12 = _smooth_prob_gate((wk[5] + wk[7]) * inv_tk, tau_kids, width_logit)
                a1 *= g01
                a3 *= g01
                a4 *= g11
                a5 *= g12
                a7 *= g12
            alpha = 1.0 - (1.0 - a1) * (1.0 - a3) * (1.0 - a4) * (1.0 - a5) * (1.0 - a7)
            if alpha <= 0.0:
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
            e0 /= m
            e1 /= m
            e2 /= m
            if alpha < 1.0:
                bar = 0.25 * e0 + 0.5 * e1 + 0.25 * e2
                om = 1.0 - alpha
                b_fl = 1e-4 * om * om * bar
                inv_b = 1.0 / (bar + b_fl)
                em[n, 0] = bar * ((e0 + b_fl) * inv_b) ** alpha
                em[n, 1] = bar * ((e1 + b_fl) * inv_b) ** alpha
                em[n, 2] = bar * ((e2 + b_fl) * inv_b) ** alpha
            else:
                em[n, 0] = e0
                em[n, 1] = e1
                em[n, 2] = e2
        else:
            m = max(max(e[0], e[1]), max(e[2], e[3]))
            if m <= 0:
                continue
            e0 = e[0] / m
            e1 = e[1] / m
            e2 = e[2] / m
            e3 = e[3] / m
            if alpha < 1.0:
                bar = 0.25 * (e0 + e1 + e2 + e3)
                om = 1.0 - alpha
                b_fl = 1e-4 * om * om * bar
                inv_b = 1.0 / (bar + b_fl)
                em[n, 0] = bar * ((e0 + b_fl) * inv_b) ** alpha
                em[n, 1] = bar * ((e1 + b_fl) * inv_b) ** alpha
                em[n, 2] = bar * ((e2 + b_fl) * inv_b) ** alpha
                em[n, 3] = bar * ((e3 + b_fl) * inv_b) ** alpha
            else:
                em[n, 0] = e0
                em[n, 1] = e1
                em[n, 2] = e2
                em[n, 3] = e3
        x[n] = pos[site]
        u[n] = unit[site]
        eff_sites += alpha
        n += 1
    return n, eff_sites


def chain_loglik(em, x, u, n, c, rho, ell, xor, eps, out):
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


def pair_tables(xor, base, base_kids, C, g, obs, pos, unit, pairs, rates, rhos, ells, epss, tau, tau_kids, units):
    """Return ``(ll [pairs, eps, nuisance, rate, units], selected sites [pairs])``: each pair's ``site_emissions``
    followed by one ``chain_loglik`` per grid point (no hoisting, no window). ``C``, ``g``, ``obs`` are indexed
    [sample, site] on this contig and ``unit`` is 0-based on it."""
    M = pos.shape[0]
    ll = np.zeros((len(pairs), len(epss), len(rhos), len(rates), int(units)))
    counted = np.zeros(len(pairs))
    g64 = np.asarray(g, dtype=np.float64)
    for t, (i, j) in enumerate(np.asarray(pairs)):
        em = np.empty((M, 4))
        x = np.empty(M)
        u = np.empty(M, dtype=np.int64)
        n, eff_s = site_emissions(
            base, base_kids, C[i], C[j], g64[i], g64[j], obs[i], obs[j], pos, unit, tau, tau_kids, xor, em, x, u
        )
        counted[t] = eff_s
        if n == 0:
            continue
        for e, eps in enumerate(epss):
            for a, (rho, ell) in enumerate(zip(rhos, ells, strict=True)):
                for r, c in enumerate(rates):
                    chain_loglik(em, x, u, n, float(c), float(rho), float(ell), xor, float(eps), ll[t, e, a, r])
    return ll, counted
