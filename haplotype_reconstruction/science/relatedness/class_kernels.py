"""Evaluate full-sib families and half-sib links with ancestry classes on the latent parent slots (rl21).

With two source populations a parent is described at a site by one of G configurations (its local ancestry state
with the alleles on its homologues, ancestry.CONFIGURATIONS), a sample's child terms run over the G x G parental
configuration pairs, and a latent parent's law over its configurations depends on its ancestry class, which is
constant over the family's sites. A family's term is therefore the marginal over the class pair of its latent slots:

    log sum_{c_u, c_v} w(c_u) w(c_v) prod_i sum_{h_u, h_v} pi_{c_u, i}(h_u) pi_{c_v, i}(h_v) exp S_i[G h_u + h_v]

(a sequenced slot is one fixed law, the sample's configuration posterior). The kernels return the per-class-pair
log-likelihoods. Per site the G x G exponentials are taken once and every class pair is a linear-domain product,
rescaled by powers of two; a site term below the floor is added in the log domain. These kernels run only with two
source populations; one source runs family_kernels unchanged.
Method: docs/methods/relatedness.md#rl21.
"""

from __future__ import annotations

import math

import numba
import numpy as np

from ...core.kernels import kernel
from .parameters import LOG_ZERO, SCALE_EXPONENT, SCREEN_FLOOR, TERM_FLOOR


_FLOOR = SCREEN_FLOOR
_TINY = TERM_FLOOR
_SCALE_UP = 2.0**SCALE_EXPONENT
_SCALE_DOWN = 2.0**-SCALE_EXPONENT
_LOG_SCALE = float(SCALE_EXPONENT) * np.log(2.0)

# What a task evaluates: the sums of family ``family[t]``, those sums plus or minus sample ``other[t]``'s child terms,
# those sums plus family ``other[t]``'s sums, or sample ``family[t]``'s child terms alone.
FAMILY = 0
FAMILY_SAMPLE = 1
FAMILY_FAMILY = 2
SAMPLE = 3


@kernel(overloads="f64[2], f64[2], f64, i64, i64, f64[3], f64[3], i64, i64, f64[2]", cache=True, nogil=True)
def class_family_table(base, change, sign, u, v, laws, slot_laws, lo, hi, table):
    """table[a, b] = sum over sites [lo, hi) of log sum_{h_u, h_v} P_a(h_u) Q_b(h_v) exp((base + sign change)[G h_u +
    h_v]) for every law a of slot u and b of slot v: the classes' laws ``laws`` [classes, M, G] (probabilities) for a
    latent slot (u or v < 0), else the one law exp(slot_laws[u]) (log probabilities [N, M, G]). table is [n_u, n_v]
    with n = classes or 1. Supports both unpacked [M, G*G] and packed symmetric upper-triangle [M, G*(G+1)//2]
    representations. Sites in order; each class pair's product is rescaled by powers of two."""
    nu, nv = table.shape[0], table.shape[1]
    G = laws.shape[2]
    n_packed = (G * (G + 1)) // 2
    packed = base.shape[1] == n_packed
    both_latent = (u < 0) and (v < 0)
    all_sym = True
    P = np.ones((nu, nv))
    E = np.zeros((nu, nv), dtype=np.int64)
    X = np.zeros((nu, nv))
    e = np.empty(G * G)
    raw = np.empty(n_packed if packed else G * G)
    pu = np.empty((nu, G))
    pv = np.empty(G)
    R = np.empty((nv, G))
    lpu = np.empty(G)
    lpv = np.empty(G)
    vu = np.empty(G, dtype=np.bool_)
    vv = np.empty(G, dtype=np.bool_)
    log_tiny = math.log(_TINY)
    tops = 0.0
    for i in range(lo, hi):
        if packed:
            top = LOG_ZERO
            for k in range(n_packed):
                val = base[i, k] if sign == 0.0 else base[i, k] + sign * change[i, k]
                raw[k] = val
                if val > top:
                    top = val
            tops += top
            idx = 0
            for g in range(G):
                row_g = G * g
                for h in range(g, G):
                    rv = raw[idx]
                    ev = math.exp(rv - top) if np.isfinite(rv) else 0.0
                    e[row_g + h] = ev
                    e[G * h + g] = ev
                    idx += 1
        else:
            site_sym = True
            top = LOG_ZERO
            for g in range(G):
                row_g = G * g
                vd = base[i, row_g + g] if sign == 0.0 else base[i, row_g + g] + sign * change[i, row_g + g]
                raw[row_g + g] = vd
                if vd > top:
                    top = vd
                for h in range(g + 1, G):
                    v1 = base[i, row_g + h] if sign == 0.0 else base[i, row_g + h] + sign * change[i, row_g + h]
                    v2 = base[i, G * h + g] if sign == 0.0 else base[i, G * h + g] + sign * change[i, G * h + g]
                    raw[row_g + h] = v1
                    raw[G * h + g] = v2
                    if v1 != v2:
                        site_sym = False
                    if v1 > top:
                        top = v1
                    if v2 > top:
                        top = v2
            tops += top
            if site_sym:
                for g in range(G):
                    row_g = G * g
                    for h in range(g, G):
                        rv = raw[row_g + h]
                        ev = math.exp(rv - top) if np.isfinite(rv) else 0.0
                        e[row_g + h] = ev
                        e[G * h + g] = ev
            else:
                if all_sym and both_latent:
                    for a in range(nu):
                        for b in range(a + 1, nv):
                            P[b, a] = P[a, b]
                            E[b, a] = E[a, b]
                            X[b, a] = X[a, b]
                all_sym = False
                for k in range(G * G):
                    rv = raw[k]
                    e[k] = math.exp(rv - top) if np.isfinite(rv) else 0.0
        if u < 0:
            for a in range(nu):
                for g in range(G):
                    pu[a, g] = laws[a, i, g]
        else:
            for g in range(G):
                pu[0, g] = math.exp(slot_laws[u, i, g])
        for b in range(nv):
            if v < 0:
                for h in range(G):
                    pv[h] = laws[b, i, h]
            else:
                for h in range(G):
                    pv[h] = math.exp(slot_laws[v, i, h])
            for g in range(G):
                acc = 0.0
                row_g = G * g
                for h in range(G):
                    acc += pv[h] * e[row_g + h]
                R[b, g] = acc
        sym_pairs = both_latent and all_sym
        for a in range(nu):
            b_start = a if sym_pairs else 0
            for b in range(b_start, nv):
                d = 0.0
                for g in range(G):
                    d += pu[a, g] * R[b, g]
                if d < _FLOOR:
                    # Exact log-domain fallback when the shifted linear sum underflows (e.g. large sibships).
                    for g in range(G):
                        if u < 0:
                            lv = laws[a, i, g]
                            if lv > 0.0:
                                lpu[g] = math.log(lv)
                                vu[g] = True
                            else:
                                vu[g] = False
                        else:
                            lpg = slot_laws[u, i, g]
                            if lpg > LOG_ZERO:
                                lpu[g] = lpg
                                vu[g] = True
                            else:
                                vu[g] = False
                    for h in range(G):
                        if v < 0:
                            lv = laws[b, i, h]
                            if lv > 0.0:
                                lpv[h] = math.log(lv)
                                vv[h] = True
                            else:
                                vv[h] = False
                        else:
                            lqh = slot_laws[v, i, h]
                            if lqh > LOG_ZERO:
                                lpv[h] = lqh
                                vv[h] = True
                            else:
                                vv[h] = False
                    best = LOG_ZERO
                    has_term = False
                    for g in range(G):
                        if not vu[g]:
                            continue
                        lpg = lpu[g]
                        for h in range(G):
                            if not vv[h]:
                                continue
                            if packed:
                                lo_gh = g if g <= h else h
                                hi_gh = h if g <= h else g
                                rv = raw[lo_gh * G - (lo_gh * (lo_gh - 1)) // 2 + (hi_gh - lo_gh)]
                            else:
                                rv = raw[G * g + h]
                            if not np.isfinite(rv):
                                continue
                            term = lpg + lpv[h] + (rv - top)
                            if (not has_term) or term > best:
                                best = term
                                has_term = True
                    if not has_term:
                        X[a, b] += log_tiny
                    else:
                        sacc = 0.0
                        for g in range(G):
                            if not vu[g]:
                                continue
                            lpg = lpu[g]
                            for h in range(G):
                                if not vv[h]:
                                    continue
                                if packed:
                                    lo_gh = g if g <= h else h
                                    hi_gh = h if g <= h else g
                                    rv = raw[lo_gh * G - (lo_gh * (lo_gh - 1)) // 2 + (hi_gh - lo_gh)]
                                else:
                                    rv = raw[G * g + h]
                                if not np.isfinite(rv):
                                    continue
                                sacc += math.exp(lpg + lpv[h] + (rv - top) - best)
                        X[a, b] += best + math.log(sacc)
                else:
                    P[a, b] *= d
                    if P[a, b] < _SCALE_DOWN:
                        P[a, b] *= _SCALE_UP
                        E[a, b] -= 1
    if both_latent and all_sym:
        for a in range(nu):
            for b in range(a, nv):
                val = tops + math.log(P[a, b]) + E[a, b] * _LOG_SCALE + X[a, b]
                table[a, b] = val
                table[b, a] = val
    else:
        for a in range(nu):
            for b in range(nv):
                table[a, b] = tops + math.log(P[a, b]) + E[a, b] * _LOG_SCALE + X[a, b]


@kernel(
    overloads="list(f64[2]), f64[3], i64[1]*3, f64[1], i64[1], i64[1], f64[3], f64[3], i64, i64, f64[3]",
    parallel=True, cache=True, nogil=True,
)
def class_family_tasks(S, C, kind, family, other, sign, slot_u, slot_v, laws, slot_laws, lo, hi, out):
    """out[t, a, b] = class_family_table of task t over sites [lo, hi): member sums S[family[t]] (kind FAMILY),
    S[family[t]] + sign[t] C[other[t]] (FAMILY_SAMPLE), S[family[t]] + S[other[t]] (FAMILY_FAMILY) or C[family[t]]
    alone (SAMPLE), with slots slot_u[t], slot_v[t]: < 0 latent (one entry per class), else the one law
    slot_laws[slot] (entry 0; the other entries are LOG_ZERO). Tasks are independent; each is one thread's work in
    site order."""
    classes = laws.shape[0]
    for t in numba.prange(kind.shape[0]):
        k = kind[t]
        base = C[family[t]] if k == SAMPLE else S[family[t]]
        if k == FAMILY_SAMPLE:
            change = C[other[t]]
            s = sign[t]
        elif k == FAMILY_FAMILY:
            change = S[other[t]]
            s = 1.0
        else:
            change = base
            s = 0.0
        u, v = slot_u[t], slot_v[t]
        nu = classes if u < 0 else 1
        nv = classes if v < 0 else 1
        table = np.empty((nu, nv))
        class_family_table(base, change, s, u, v, laws, slot_laws, lo, hi, table)
        for a in range(classes):
            for b in range(classes):
                out[t, a, b] = table[a, b] if (a < nu and b < nv) else LOG_ZERO


@kernel(overloads="list(f64[2]), i64[1], i64[1], f64[3], i64, i64, f64[4]", parallel=True, cache=True, nogil=True)
def class_half_sib_tasks(S, first, second, laws, lo, hi, out):
    """out[t, a, b, c] = the log-likelihood over sites [lo, hi) of latent families f = first[t], g = second[t]
    sharing ONE latent parent of class a, their other parents of classes b (f's) and c (g's): sum_i log
    sum_{h_u} pi_a(h_u) [sum_{h_v} pi_b(h_v) exp S_f[G h_u + h_v]] [sum_{h_w} pi_c(h_w) exp S_g[G h_u + h_w]]."""
    n = laws.shape[0]
    G = laws.shape[2]
    n_packed = (G * (G + 1)) // 2
    log_tiny = math.log(_TINY)
    for t in numba.prange(first.shape[0]):
        Sf, Sg = S[first[t]], S[second[t]]
        packed_f = Sf.shape[1] == n_packed
        packed_g = Sg.shape[1] == n_packed
        P = np.ones((n, n, n))
        E = np.zeros((n, n, n), dtype=np.int64)
        X = np.zeros((n, n, n))
        ef = np.empty(G * G)
        eg = np.empty(G * G)
        Rf = np.empty((n, G))
        Rg = np.empty((n, G))
        lterms = np.empty(G)
        lvalid = np.empty(G, dtype=np.bool_)
        l_row = np.empty(G)
        v_row = np.empty(G, dtype=np.bool_)
        tops = 0.0
        for i in range(lo, hi):
            tf = LOG_ZERO
            if packed_f:
                for k in range(n_packed):
                    if Sf[i, k] > tf:
                        tf = Sf[i, k]
                idx = 0
                for g in range(G):
                    row_g = G * g
                    for h in range(g, G):
                        ev = math.exp(Sf[i, idx] - tf) if np.isfinite(Sf[i, idx]) else 0.0
                        ef[row_g + h] = ev
                        ef[G * h + g] = ev
                        idx += 1
            else:
                sym_f = True
                for g in range(G):
                    row_g = G * g
                    vd = Sf[i, row_g + g]
                    if vd > tf:
                        tf = vd
                    for h in range(g + 1, G):
                        v1 = Sf[i, row_g + h]
                        v2 = Sf[i, G * h + g]
                        if v1 != v2:
                            sym_f = False
                        if v1 > tf:
                            tf = v1
                        if v2 > tf:
                            tf = v2
                if sym_f:
                    for g in range(G):
                        row_g = G * g
                        for h in range(g, G):
                            rv = Sf[i, row_g + h]
                            ev = math.exp(rv - tf) if np.isfinite(rv) else 0.0
                            ef[row_g + h] = ev
                            ef[G * h + g] = ev
                else:
                    for k in range(G * G):
                        rv = Sf[i, k]
                        ef[k] = math.exp(rv - tf) if np.isfinite(rv) else 0.0

            tg = LOG_ZERO
            if packed_g:
                for k in range(n_packed):
                    if Sg[i, k] > tg:
                        tg = Sg[i, k]
                idx = 0
                for g in range(G):
                    row_g = G * g
                    for h in range(g, G):
                        ev = math.exp(Sg[i, idx] - tg) if np.isfinite(Sg[i, idx]) else 0.0
                        eg[row_g + h] = ev
                        eg[G * h + g] = ev
                        idx += 1
            else:
                sym_g = True
                for g in range(G):
                    row_g = G * g
                    vd = Sg[i, row_g + g]
                    if vd > tg:
                        tg = vd
                    for h in range(g + 1, G):
                        v1 = Sg[i, row_g + h]
                        v2 = Sg[i, G * h + g]
                        if v1 != v2:
                            sym_g = False
                        if v1 > tg:
                            tg = v1
                        if v2 > tg:
                            tg = v2
                if sym_g:
                    for g in range(G):
                        row_g = G * g
                        for h in range(g, G):
                            rv = Sg[i, row_g + h]
                            ev = math.exp(rv - tg) if np.isfinite(rv) else 0.0
                            eg[row_g + h] = ev
                            eg[G * h + g] = ev
                else:
                    for k in range(G * G):
                        rv = Sg[i, k]
                        eg[k] = math.exp(rv - tg) if np.isfinite(rv) else 0.0

            tops += tf + tg
            for b in range(n):
                for g in range(G):
                    af = 0.0
                    ag = 0.0
                    row_g = G * g
                    for h in range(G):
                        lb = laws[b, i, h]
                        af += lb * ef[row_g + h]
                        ag += lb * eg[row_g + h]
                    Rf[b, g] = af
                    Rg[b, g] = ag
            for a in range(n):
                for b in range(n):
                    for c in range(n):
                        d = 0.0
                        for g in range(G):
                            d += laws[a, i, g] * Rf[b, g] * Rg[c, g]
                        if d < _FLOOR:
                            # Exact log-domain fallback when the shifted linear product underflows.
                            best = LOG_ZERO
                            has_any = False
                            for g in range(G):
                                lvalid[g] = False
                                la = laws[a, i, g]
                                if la <= 0.0:
                                    continue
                                if Rf[b, g] >= _FLOOR:
                                    lrf = math.log(Rf[b, g])
                                else:
                                    mf = LOG_ZERO
                                    has_f = False
                                    for h in range(G):
                                        lb = laws[b, i, h]
                                        if lb <= 0.0:
                                            v_row[h] = False
                                            continue
                                        if packed_f:
                                            lo_gh = g if g <= h else h
                                            hi_gh = h if g <= h else g
                                            sfv = Sf[i, lo_gh * G - (lo_gh * (lo_gh - 1)) // 2 + (hi_gh - lo_gh)]
                                        else:
                                            sfv = Sf[i, G * g + h]
                                        if not np.isfinite(sfv):
                                            v_row[h] = False
                                            continue
                                        vf = math.log(lb) + (sfv - tf)
                                        l_row[h] = vf
                                        v_row[h] = True
                                        if (not has_f) or vf > mf:
                                            mf = vf
                                            has_f = True
                                    if not has_f:
                                        continue
                                    sf = 0.0
                                    for h in range(G):
                                        if v_row[h]:
                                            sf += math.exp(l_row[h] - mf)
                                    lrf = mf + math.log(sf)
                                if Rg[c, g] >= _FLOOR:
                                    lrg = math.log(Rg[c, g])
                                else:
                                    mg = LOG_ZERO
                                    has_g = False
                                    for w in range(G):
                                        lc = laws[c, i, w]
                                        if lc <= 0.0:
                                            v_row[w] = False
                                            continue
                                        if packed_g:
                                            lo_gw = g if g <= w else w
                                            hi_gw = w if g <= w else g
                                            sgv = Sg[i, lo_gw * G - (lo_gw * (lo_gw - 1)) // 2 + (hi_gw - lo_gw)]
                                        else:
                                            sgv = Sg[i, G * g + w]
                                        if not np.isfinite(sgv):
                                            v_row[w] = False
                                            continue
                                        vg = math.log(lc) + (sgv - tg)
                                        l_row[w] = vg
                                        v_row[w] = True
                                        if (not has_g) or vg > mg:
                                            mg = vg
                                            has_g = True
                                    if not has_g:
                                        continue
                                    sg = 0.0
                                    for w in range(G):
                                        if v_row[w]:
                                            sg += math.exp(l_row[w] - mg)
                                    lrg = mg + math.log(sg)
                                val = math.log(la) + lrf + lrg
                                lterms[g] = val
                                lvalid[g] = True
                                if (not has_any) or val > best:
                                    best = val
                                    has_any = True
                            if not has_any:
                                X[a, b, c] += log_tiny
                            else:
                                sacc = 0.0
                                for g in range(G):
                                    if lvalid[g]:
                                        sacc += math.exp(lterms[g] - best)
                                X[a, b, c] += best + math.log(sacc)
                        else:
                            P[a, b, c] *= d
                            if P[a, b, c] < _SCALE_DOWN:
                                P[a, b, c] *= _SCALE_UP
                                E[a, b, c] -= 1
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    out[t, a, b, c] = tops + math.log(P[a, b, c]) + E[a, b, c] * _LOG_SCALE + X[a, b, c]


__all__ = [
    "FAMILY",
    "FAMILY_SAMPLE",
    "FAMILY_FAMILY",
    "SAMPLE",
    "class_family_table",
    "class_family_tasks",
    "class_half_sib_tasks",
]
