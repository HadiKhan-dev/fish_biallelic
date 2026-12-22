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
    raw_full = np.empty(G * G)
    pu = np.empty((nu, G))
    pv = np.empty(G)
    R = np.empty((nv, G))
    lpu = np.empty((nu, G))
    lpv = np.empty((nv, G))
    vu = np.empty((nu, G), dtype=np.bool_)
    vv = np.empty((nv, G), dtype=np.bool_)
    log_R = np.empty((nv, G))
    r_ok = np.empty((nv, G), dtype=np.bool_)
    r_stamp = np.full((nv, G), -1, dtype=np.int64)
    lterms = np.empty(G)
    lvalid = np.empty(G, dtype=np.bool_)
    row_terms = np.empty(G)
    row_valid = np.empty(G, dtype=np.bool_)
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
                    if np.isfinite(rv):
                        df = rv - top
                        ev = 1.0 if df == 0.0 else (0.0 if df < -708.0 else math.exp(df))
                    else:
                        ev = 0.0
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
                        if np.isfinite(rv):
                            df = rv - top
                            ev = 1.0 if df == 0.0 else (0.0 if df < -708.0 else math.exp(df))
                        else:
                            ev = 0.0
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
                    if np.isfinite(rv):
                        df = rv - top
                        e[k] = 1.0 if df == 0.0 else (0.0 if df < -708.0 else math.exp(df))
                    else:
                        e[k] = 0.0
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
        site_log_ready = False
        for a in range(nu):
            b_start = a if sym_pairs else 0
            for b in range(b_start, nv):
                d = 0.0
                for g in range(G):
                    d += pu[a, g] * R[b, g]
                if d < _FLOOR:
                    # Factored exact log-domain fallback cached once per site and (b, g) row.
                    if not site_log_ready:
                        if u < 0:
                            for aa in range(nu):
                                for g in range(G):
                                    lv = laws[aa, i, g]
                                    if lv > 0.0:
                                        lpu[aa, g] = math.log(lv)
                                        vu[aa, g] = True
                                    else:
                                        vu[aa, g] = False
                        else:
                            for g in range(G):
                                lpg = slot_laws[u, i, g]
                                if lpg > LOG_ZERO:
                                    lpu[0, g] = lpg
                                    vu[0, g] = True
                                else:
                                    vu[0, g] = False
                        if both_latent:
                            for bb in range(nv):
                                for h in range(G):
                                    lpv[bb, h] = lpu[bb, h]
                                    vv[bb, h] = vu[bb, h]
                        elif v < 0:
                            for bb in range(nv):
                                for h in range(G):
                                    lv = laws[bb, i, h]
                                    if lv > 0.0:
                                        lpv[bb, h] = math.log(lv)
                                        vv[bb, h] = True
                                    else:
                                        vv[bb, h] = False
                        else:
                            for h in range(G):
                                lqh = slot_laws[v, i, h]
                                if lqh > LOG_ZERO:
                                    lpv[0, h] = lqh
                                    vv[0, h] = True
                                else:
                                    vv[0, h] = False
                        if packed:
                            idx = 0
                            for g in range(G):
                                row_g = G * g
                                for h in range(g, G):
                                    rv = raw[idx]
                                    raw_full[row_g + h] = rv
                                    raw_full[G * h + g] = rv
                                    idx += 1
                        site_log_ready = True
                    best = LOG_ZERO
                    has_term = False
                    for g in range(G):
                        lvalid[g] = False
                        if not vu[a, g]:
                            continue
                        if r_stamp[b, g] != i:
                            r_stamp[b, g] = i
                            if R[b, g] >= _FLOOR:
                                log_R[b, g] = math.log(R[b, g])
                                r_ok[b, g] = True
                            else:
                                m_row = LOG_ZERO
                                has_h = False
                                row_g = G * g
                                for h in range(G):
                                    row_valid[h] = False
                                    if not vv[b, h]:
                                        continue
                                    rv = raw_full[row_g + h] if packed else raw[row_g + h]
                                    if not np.isfinite(rv):
                                        continue
                                    vh = lpv[b, h] + (rv - top)
                                    row_terms[h] = vh
                                    row_valid[h] = True
                                    if (not has_h) or vh > m_row:
                                        m_row = vh
                                        has_h = True
                                if not has_h:
                                    r_ok[b, g] = False
                                else:
                                    sh = 0.0
                                    for h in range(G):
                                        if row_valid[h]:
                                            dh = row_terms[h] - m_row
                                            if dh == 0.0:
                                                sh += 1.0
                                            elif dh > -42.0:
                                                sh += math.exp(dh)
                                    log_R[b, g] = m_row if sh == 1.0 else (m_row + math.log(sh))
                                    r_ok[b, g] = True
                        if not r_ok[b, g]:
                            continue
                        term = lpu[a, g] + log_R[b, g]
                        lterms[g] = term
                        lvalid[g] = True
                        if (not has_term) or term > best:
                            best = term
                            has_term = True
                    if not has_term:
                        X[a, b] += log_tiny
                    else:
                        sacc = 0.0
                        for g in range(G):
                            if lvalid[g]:
                                dg = lterms[g] - best
                                if dg == 0.0:
                                    sacc += 1.0
                                elif dg > -42.0:
                                    sacc += math.exp(dg)
                        X[a, b] += best if sacc == 1.0 else (best + math.log(sacc))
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
        # Layout (b, c, a) makes innermost a-loop accesses stride-1 contiguous.
        P = np.ones((n, n, n))
        E = np.zeros((n, n, n), dtype=np.int64)
        X = np.zeros((n, n, n))
        ef = np.empty(G * G)
        eg = np.empty(G * G)
        sf_full = np.empty(G * G)
        sg_full = np.empty(G * G)
        Rf = np.empty((n, G))
        Rg = np.empty((n, G))
        law_i = np.empty((n, G))
        log_laws = np.empty((n, G))
        law_ok = np.empty((n, G), dtype=np.bool_)
        log_Rf = np.empty((n, G))
        rf_ok = np.empty((n, G), dtype=np.bool_)
        rf_stamp = np.full((n, G), -1, dtype=np.int64)
        log_Rg = np.empty((n, G))
        rg_ok = np.empty((n, G), dtype=np.bool_)
        rg_stamp = np.full((n, G), -1, dtype=np.int64)
        prod_bc = np.empty(G)
        lbc = np.empty(G)
        lbc_ok = np.empty(G, dtype=np.bool_)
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
                        rv = Sf[i, idx]
                        if np.isfinite(rv):
                            df = rv - tf
                            ev = 1.0 if df == 0.0 else (0.0 if df < -708.0 else math.exp(df))
                        else:
                            ev = 0.0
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
                            if np.isfinite(rv):
                                df = rv - tf
                                ev = 1.0 if df == 0.0 else (0.0 if df < -708.0 else math.exp(df))
                            else:
                                ev = 0.0
                            ef[row_g + h] = ev
                            ef[G * h + g] = ev
                else:
                    for k in range(G * G):
                        rv = Sf[i, k]
                        if np.isfinite(rv):
                            df = rv - tf
                            ef[k] = 1.0 if df == 0.0 else (0.0 if df < -708.0 else math.exp(df))
                        else:
                            ef[k] = 0.0

            tg = LOG_ZERO
            if packed_g:
                for k in range(n_packed):
                    if Sg[i, k] > tg:
                        tg = Sg[i, k]
                idx = 0
                for g in range(G):
                    row_g = G * g
                    for h in range(g, G):
                        rv = Sg[i, idx]
                        if np.isfinite(rv):
                            dg = rv - tg
                            ev = 1.0 if dg == 0.0 else (0.0 if dg < -708.0 else math.exp(dg))
                        else:
                            ev = 0.0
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
                            if np.isfinite(rv):
                                dg = rv - tg
                                ev = 1.0 if dg == 0.0 else (0.0 if dg < -708.0 else math.exp(dg))
                            else:
                                ev = 0.0
                            eg[row_g + h] = ev
                            eg[G * h + g] = ev
                else:
                    for k in range(G * G):
                        rv = Sg[i, k]
                        if np.isfinite(rv):
                            dg = rv - tg
                            eg[k] = 1.0 if dg == 0.0 else (0.0 if dg < -708.0 else math.exp(dg))
                        else:
                            eg[k] = 0.0

            tops += tf + tg
            for b in range(n):
                for h in range(G):
                    law_i[b, h] = laws[b, i, h]
                for g in range(G):
                    af = 0.0
                    ag = 0.0
                    row_g = G * g
                    for h in range(G):
                        lb = law_i[b, h]
                        af += lb * ef[row_g + h]
                        ag += lb * eg[row_g + h]
                    Rf[b, g] = af
                    Rg[b, g] = ag
            site_log_ready = False
            for b in range(n):
                for c in range(n):
                    for g in range(G):
                        prod_bc[g] = Rf[b, g] * Rg[c, g]
                    bc_log_ready = False
                    for a in range(n):
                        d = 0.0
                        for g in range(G):
                            d += law_i[a, g] * prod_bc[g]
                        if d < _FLOOR:
                            # Exact log-domain fallback cached once per site, (b, g), (c, g), and (b, c).
                            if not site_log_ready:
                                for kk in range(n):
                                    for g in range(G):
                                        lv = law_i[kk, g]
                                        if lv > 0.0:
                                            log_laws[kk, g] = math.log(lv)
                                            law_ok[kk, g] = True
                                        else:
                                            law_ok[kk, g] = False
                                if packed_f:
                                    idx = 0
                                    for g in range(G):
                                        row_g = G * g
                                        for h in range(g, G):
                                            rv = Sf[i, idx]
                                            sf_full[row_g + h] = rv
                                            sf_full[G * h + g] = rv
                                            idx += 1
                                if packed_g:
                                    idx = 0
                                    for g in range(G):
                                        row_g = G * g
                                        for h in range(g, G):
                                            rv = Sg[i, idx]
                                            sg_full[row_g + h] = rv
                                            sg_full[G * h + g] = rv
                                            idx += 1
                                site_log_ready = True
                            if not bc_log_ready:
                                for g in range(G):
                                    row_g = G * g
                                    if rf_stamp[b, g] != i:
                                        rf_stamp[b, g] = i
                                        if Rf[b, g] >= _FLOOR:
                                            log_Rf[b, g] = math.log(Rf[b, g])
                                            rf_ok[b, g] = True
                                        else:
                                            mf = LOG_ZERO
                                            has_f = False
                                            for h in range(G):
                                                v_row[h] = False
                                                if not law_ok[b, h]:
                                                    continue
                                                sfv = sf_full[row_g + h] if packed_f else Sf[i, row_g + h]
                                                if not np.isfinite(sfv):
                                                    continue
                                                vf = log_laws[b, h] + (sfv - tf)
                                                l_row[h] = vf
                                                v_row[h] = True
                                                if (not has_f) or vf > mf:
                                                    mf = vf
                                                    has_f = True
                                            if not has_f:
                                                rf_ok[b, g] = False
                                            else:
                                                sf = 0.0
                                                for h in range(G):
                                                    if v_row[h]:
                                                        dh = l_row[h] - mf
                                                        if dh == 0.0:
                                                            sf += 1.0
                                                        elif dh > -42.0:
                                                            sf += math.exp(dh)
                                                log_Rf[b, g] = mf if sf == 1.0 else (mf + math.log(sf))
                                                rf_ok[b, g] = True
                                    if rg_stamp[c, g] != i:
                                        rg_stamp[c, g] = i
                                        if Rg[c, g] >= _FLOOR:
                                            log_Rg[c, g] = math.log(Rg[c, g])
                                            rg_ok[c, g] = True
                                        else:
                                            mg = LOG_ZERO
                                            has_g = False
                                            for w in range(G):
                                                v_row[w] = False
                                                if not law_ok[c, w]:
                                                    continue
                                                sgv = sg_full[row_g + w] if packed_g else Sg[i, row_g + w]
                                                if not np.isfinite(sgv):
                                                    continue
                                                vg = log_laws[c, w] + (sgv - tg)
                                                l_row[w] = vg
                                                v_row[w] = True
                                                if (not has_g) or vg > mg:
                                                    mg = vg
                                                    has_g = True
                                            if not has_g:
                                                rg_ok[c, g] = False
                                            else:
                                                sg = 0.0
                                                for w in range(G):
                                                    if v_row[w]:
                                                        dw = l_row[w] - mg
                                                        if dw == 0.0:
                                                            sg += 1.0
                                                        elif dw > -42.0:
                                                            sg += math.exp(dw)
                                                log_Rg[c, g] = mg if sg == 1.0 else (mg + math.log(sg))
                                                rg_ok[c, g] = True
                                    if rf_ok[b, g] and rg_ok[c, g]:
                                        lbc[g] = log_Rf[b, g] + log_Rg[c, g]
                                        lbc_ok[g] = True
                                    else:
                                        lbc_ok[g] = False
                                bc_log_ready = True
                            best = LOG_ZERO
                            has_any = False
                            for g in range(G):
                                lvalid[g] = False
                                if not (law_ok[a, g] and lbc_ok[g]):
                                    continue
                                val = log_laws[a, g] + lbc[g]
                                lterms[g] = val
                                lvalid[g] = True
                                if (not has_any) or val > best:
                                    best = val
                                    has_any = True
                            if not has_any:
                                X[b, c, a] += log_tiny
                            else:
                                sacc = 0.0
                                for g in range(G):
                                    if lvalid[g]:
                                        dg = lterms[g] - best
                                        if dg == 0.0:
                                            sacc += 1.0
                                        elif dg > -42.0:
                                            sacc += math.exp(dg)
                                X[b, c, a] += best if sacc == 1.0 else (best + math.log(sacc))
                        else:
                            P[b, c, a] *= d
                            if P[b, c, a] < _SCALE_DOWN:
                                P[b, c, a] *= _SCALE_UP
                                E[b, c, a] -= 1
        for b in range(n):
            for c in range(n):
                for a in range(n):
                    out[t, a, b, c] = tops + math.log(P[b, c, a]) + E[b, c, a] * _LOG_SCALE + X[b, c, a]


__all__ = [
    "FAMILY",
    "FAMILY_SAMPLE",
    "FAMILY_FAMILY",
    "SAMPLE",
    "class_family_table",
    "class_family_tasks",
    "class_half_sib_tasks",
]
