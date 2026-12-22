"""Evaluate full-sib families and their gain screens.

Member sums precede parent laws; float32 screens fall back to exact evaluation within their error allowance.
Method: docs/methods/relatedness.md.
"""

from __future__ import annotations

import math

import numba
import numpy as np

from ...core.kernels import kernel
from .pair_index import pair_indices
from .parameters import LOG_ZERO, SCALE_EXPONENT, SCREEN_FLOOR, SCREEN_SITE_TILE, SPACING_ANCHOR_INTERVAL

_SCREEN_FLOOR = SCREEN_FLOOR
_SCALE_UP = 2.0**SCALE_EXPONENT
_SCALE_DOWN = 2.0**-SCALE_EXPONENT
_LOG_SCALE = float(SCALE_EXPONENT) * np.log(2.0)


@kernel(overloads="f64*5", inline="always", cache=True, nogil=True)
def _family_value(member_sum, change, sign, parent_u, parent_v):
    """The single L13 genotype expression, without a per-site temporary allocation."""
    return (parent_u + parent_v) + (member_sum + sign * change)


@kernel(overloads="f64[1], f64[1], f64, f64[1], f64[1]", inline="always", cache=True, nogil=True)
def _family_site(S, D, sign, Au, Av):
    """L13: member sum first; exact log-sum-exp skipping exp(0) and below-ULP terms."""
    au0, au1, au2 = Au[0], Au[1], Au[2]
    av0, av1, av2 = Av[0], Av[1], Av[2]
    if sign == 0.0:
        v0 = (au0 + av0) + S[0]
        v1 = (au0 + av1) + S[1]
        v2 = (au0 + av2) + S[2]
        v3 = (au1 + av0) + S[3]
        v4 = (au1 + av1) + S[4]
        v5 = (au1 + av2) + S[5]
        v6 = (au2 + av0) + S[6]
        v7 = (au2 + av1) + S[7]
        v8 = (au2 + av2) + S[8]
    else:
        v0 = (au0 + av0) + (S[0] + sign * D[0])
        v1 = (au0 + av1) + (S[1] + sign * D[1])
        v2 = (au0 + av2) + (S[2] + sign * D[2])
        v3 = (au1 + av0) + (S[3] + sign * D[3])
        v4 = (au1 + av1) + (S[4] + sign * D[4])
        v5 = (au1 + av2) + (S[5] + sign * D[5])
        v6 = (au2 + av0) + (S[6] + sign * D[6])
        v7 = (au2 + av1) + (S[7] + sign * D[7])
        v8 = (au2 + av2) + (S[8] + sign * D[8])
    best = v0
    if v1 > best:
        best = v1
    if v2 > best:
        best = v2
    if v3 > best:
        best = v3
    if v4 > best:
        best = v4
    if v5 > best:
        best = v5
    if v6 > best:
        best = v6
    if v7 > best:
        best = v7
    if v8 > best:
        best = v8
    acc = 0.0
    d = v0 - best
    if d == 0.0:
        acc += 1.0
    elif d > -42.0:
        acc += math.exp(d)
    d = v1 - best
    if d == 0.0:
        acc += 1.0
    elif d > -42.0:
        acc += math.exp(d)
    d = v2 - best
    if d == 0.0:
        acc += 1.0
    elif d > -42.0:
        acc += math.exp(d)
    d = v3 - best
    if d == 0.0:
        acc += 1.0
    elif d > -42.0:
        acc += math.exp(d)
    d = v4 - best
    if d == 0.0:
        acc += 1.0
    elif d > -42.0:
        acc += math.exp(d)
    d = v5 - best
    if d == 0.0:
        acc += 1.0
    elif d > -42.0:
        acc += math.exp(d)
    d = v6 - best
    if d == 0.0:
        acc += 1.0
    elif d > -42.0:
        acc += math.exp(d)
    d = v7 - best
    if d == 0.0:
        acc += 1.0
    elif d > -42.0:
        acc += math.exp(d)
    d = v8 - best
    if d == 0.0:
        acc += 1.0
    elif d > -42.0:
        acc += math.exp(d)
    return best if acc == 1.0 else (best + math.log(acc))


@kernel(overloads="f64[2], f64[2], f64, f64[2], f64[2], lit(0)|i64, i64", cache=True, nogil=True)
def family_loglik(S, D, sign, Au, Av, lo, hi):
    """sum over sites [lo, hi) of log sum_{g_u, g_v} exp(Au[g_u] + Av[g_v] + (S + sign D)[3 g_u + g_v]): a full-sib
    family with parent laws Au, Av whose members' child terms sum to S (D added or removed without a copy)."""
    total = 0.0
    for i in range(lo, hi):
        total += _family_site(S[i], D[i], sign, Au[i], Av[i])
    return total


@kernel(overloads="f64[2], f64[2], f64, f64[2], f64[2], i64, i64", parallel=True, cache=True, nogil=True)
def family_loglik_parallel(S, D, sign, Au, Av, lo, hi):
    """family_loglik with its sites' terms evaluated in parallel and summed in site order (the same value)."""
    n = hi - lo
    terms = np.empty(n)
    for t in numba.prange(n):
        i = lo + t
        terms[t] = _family_site(S[i], D[i], sign, Au[i], Av[i])
    total = 0.0
    for t in range(n):
        total += terms[t]
    return total


@kernel(overloads="f64[1]*3", inline="always", cache=True, nogil=True)
def _half_sib_site(Sf_i, Sg_i, logpi_i):
    """Single-site half-sib log-likelihood (one shared latent parent u, two independent latent parents v, w).

    Factors inner sums in the shifted linear domain so each site uses 1 log instead of 7 and skips exp(0)
    and below-ULP terms (exact to float64 precision).
    """
    lp0, lp1, lp2 = logpi_i[0], logpi_i[1], logpi_i[2]
    # gu = 0
    vf0 = lp0 + Sf_i[0]
    vf1 = lp1 + Sf_i[1]
    vf2 = lp2 + Sf_i[2]
    mf = vf0 if vf0 >= vf1 else vf1
    if vf2 > mf:
        mf = vf2
    af = (1.0 if vf0 == mf else (math.exp(vf0 - mf) if vf0 - mf > -42.0 else 0.0))
    af += (1.0 if vf1 == mf else (math.exp(vf1 - mf) if vf1 - mf > -42.0 else 0.0))
    af += (1.0 if vf2 == mf else (math.exp(vf2 - mf) if vf2 - mf > -42.0 else 0.0))
    vg0 = lp0 + Sg_i[0]
    vg1 = lp1 + Sg_i[1]
    vg2 = lp2 + Sg_i[2]
    mg = vg0 if vg0 >= vg1 else vg1
    if vg2 > mg:
        mg = vg2
    ag = (1.0 if vg0 == mg else (math.exp(vg0 - mg) if vg0 - mg > -42.0 else 0.0))
    ag += (1.0 if vg1 == mg else (math.exp(vg1 - mg) if vg1 - mg > -42.0 else 0.0))
    ag += (1.0 if vg2 == mg else (math.exp(vg2 - mg) if vg2 - mg > -42.0 else 0.0))
    e0 = lp0 + mf + mg
    w0 = af * ag
    # gu = 1
    vf0 = lp0 + Sf_i[3]
    vf1 = lp1 + Sf_i[4]
    vf2 = lp2 + Sf_i[5]
    mf = vf0 if vf0 >= vf1 else vf1
    if vf2 > mf:
        mf = vf2
    af = (1.0 if vf0 == mf else (math.exp(vf0 - mf) if vf0 - mf > -42.0 else 0.0))
    af += (1.0 if vf1 == mf else (math.exp(vf1 - mf) if vf1 - mf > -42.0 else 0.0))
    af += (1.0 if vf2 == mf else (math.exp(vf2 - mf) if vf2 - mf > -42.0 else 0.0))
    vg0 = lp0 + Sg_i[3]
    vg1 = lp1 + Sg_i[4]
    vg2 = lp2 + Sg_i[5]
    mg = vg0 if vg0 >= vg1 else vg1
    if vg2 > mg:
        mg = vg2
    ag = (1.0 if vg0 == mg else (math.exp(vg0 - mg) if vg0 - mg > -42.0 else 0.0))
    ag += (1.0 if vg1 == mg else (math.exp(vg1 - mg) if vg1 - mg > -42.0 else 0.0))
    ag += (1.0 if vg2 == mg else (math.exp(vg2 - mg) if vg2 - mg > -42.0 else 0.0))
    e1 = lp1 + mf + mg
    w1 = af * ag
    # gu = 2
    vf0 = lp0 + Sf_i[6]
    vf1 = lp1 + Sf_i[7]
    vf2 = lp2 + Sf_i[8]
    mf = vf0 if vf0 >= vf1 else vf1
    if vf2 > mf:
        mf = vf2
    af = (1.0 if vf0 == mf else (math.exp(vf0 - mf) if vf0 - mf > -42.0 else 0.0))
    af += (1.0 if vf1 == mf else (math.exp(vf1 - mf) if vf1 - mf > -42.0 else 0.0))
    af += (1.0 if vf2 == mf else (math.exp(vf2 - mf) if vf2 - mf > -42.0 else 0.0))
    vg0 = lp0 + Sg_i[6]
    vg1 = lp1 + Sg_i[7]
    vg2 = lp2 + Sg_i[8]
    mg = vg0 if vg0 >= vg1 else vg1
    if vg2 > mg:
        mg = vg2
    ag = (1.0 if vg0 == mg else (math.exp(vg0 - mg) if vg0 - mg > -42.0 else 0.0))
    ag += (1.0 if vg1 == mg else (math.exp(vg1 - mg) if vg1 - mg > -42.0 else 0.0))
    ag += (1.0 if vg2 == mg else (math.exp(vg2 - mg) if vg2 - mg > -42.0 else 0.0))
    e2 = lp2 + mf + mg
    w2 = af * ag
    m = e0 if e0 >= e1 else e1
    if e2 > m:
        m = e2
    acc = w0 * (1.0 if e0 == m else (math.exp(e0 - m) if e0 - m > -42.0 else 0.0))
    acc += w1 * (1.0 if e1 == m else (math.exp(e1 - m) if e1 - m > -42.0 else 0.0))
    acc += w2 * (1.0 if e2 == m else (math.exp(e2 - m) if e2 - m > -42.0 else 0.0))
    return m + math.log(acc)


@kernel(overloads="f64[2]*3, lit(0)|i64, i64", cache=True, nogil=True)
def half_sib_loglik(SF, SG, logpi, lo, hi):
    """Two latent-parent families sharing ONE latent parent u (their other parents independent): per site
    log sum_{g_u} pi(g_u) [sum_{g_v} pi(g_v) exp SF[3 g_u + g_v]] [sum_{g_w} pi(g_w) exp SG[3 g_u + g_w]]."""
    total = 0.0
    for i in range(lo, hi):
        total += _half_sib_site(SF[i], SG[i], logpi[i])
    return total


@kernel(
    overloads="list(f64[2]), i64[2], i64[1], f64[2], f64[3], i64, i64, f64[1]",
    parallel=True, cache=True, nogil=True,
)
def family_logliks(S, slots, families, logpi, logpost, lo, hi, out):
    """out[j] = family_loglik of family families[j] with its slot laws, over sites [lo, hi)."""
    for j in numba.prange(families.shape[0]):
        f = families[j]
        Au = logpi if slots[f, 0] < 0 else logpost[slots[f, 0]]
        Av = logpi if slots[f, 1] < 0 else logpost[slots[f, 1]]
        out[j] = family_loglik(S[f], S[f], 0.0, Au, Av, lo, hi)


@kernel(overloads="f64[2], f64[2], f64[3], b[1], f64[1]", parallel=True, cache=True, nogil=True)
def slot_gains(S_f, Au, logpost, allowed, out):
    """out[p] = family_loglik(S_f, Au, logpost[p]) over all sites for each allowed sample p (NaN otherwise): the
    family with its free parent slot filled by sequenced sample p."""
    M = S_f.shape[0]
    for p in numba.prange(logpost.shape[0]):
        out[p] = family_loglik(S_f, S_f, 0.0, Au, logpost[p], 0, M) if allowed[p] else np.nan


@kernel(
    overloads="list(f64[2]), f64[3], i64[2], f64[1], f64[2], f64[3], i64[1], i64[1], f64[1]",
    parallel=True, cache=True, nogil=True,
)
def join_entries(S, C, slots, ll, logpi, logpost, families, samples, out):
    """out[t] = family_loglik(S[f] + C[c], f's slot laws) - ll[f] over all sites, f = families[t], c = samples[t]
    (join_gains for one sample)."""
    M = logpi.shape[0]
    for t in numba.prange(families.shape[0]):
        f = families[t]
        Au = logpi if slots[f, 0] < 0 else logpost[slots[f, 0]]
        Av = logpi if slots[f, 1] < 0 else logpost[slots[f, 1]]
        out[t] = family_loglik(S[f], C[samples[t]], 1.0, Au, Av, 0, M) - ll[f]


@kernel(
    overloads="list(f64[2]), f64[3], i64[2], f64[1], f64[2], f64[3], i64[1], i64[1], b[1], f64[1]",
    parallel=True, cache=True, nogil=True,
)
def leave_entries(S, C, slots, ll, logpi, logpost, families, samples, single, out):
    """out[t] = the change of family f = families[t] when sample c = samples[t] leaves it: -ll[f] for a one-member
    family (single[t]), else family_loglik(S[f] - C[c], f's slot laws) - ll[f]."""
    M = logpi.shape[0]
    for t in numba.prange(families.shape[0]):
        f = families[t]
        if single[t]:
            out[t] = -ll[f]
        else:
            Au = logpi if slots[f, 0] < 0 else logpost[slots[f, 0]]
            Av = logpi if slots[f, 1] < 0 else logpost[slots[f, 1]]
            out[t] = family_loglik(S[f], C[samples[t]], -1.0, Au, Av, 0, M) - ll[f]


@kernel(overloads="f64[2], f64[3], i64[1], f64[2], f64[3], f64[1]", parallel=True, cache=True, nogil=True)
def member_parent_logliks(S_f, C, members, Au, logpost, out):
    """out[j] = family_loglik(S_f - C[p], Au, logpost[p]) over all sites, p = members[j]: the family without member p
    and with p in its free parent slot."""
    M = S_f.shape[0]
    for j in numba.prange(members.shape[0]):
        p = members[j]
        out[j] = family_loglik(S_f, C[p], -1.0, Au, logpost[p], 0, M)


@kernel(
    overloads="list(f64[2]), f64[1], i64[2], i64[2], f64[2], f64[3], f64, f64[2]",
    parallel=True, cache=True, nogil=True,
)
def merge_gains(S, ll, rows, parents, logpi, logpost, tolerance, out):
    """pair_gains for the merge step: out[t, 0] the full-sib merge gain; out[t, 1] the half-sib link gain, evaluated
    only when both merged slots are latent and the full-sib gain exceeds ``tolerance`` (NaN otherwise: such a pair
    is no merge offer either way)."""
    M = logpi.shape[0]
    for t in numba.prange(rows.shape[0]):
        f, g = rows[t, 0], rows[t, 1]
        pu, pv = parents[t, 0], parents[t, 1]
        Au = logpi if pu < 0 else logpost[pu]
        Av = logpi if pv < 0 else logpost[pv]
        out[t, 0] = family_loglik(S[f], S[g], 1.0, Au, Av, 0, M) - ll[f] - ll[g]
        if pu < 0 and pv < 0 and out[t, 0] > tolerance:
            out[t, 1] = half_sib_loglik(S[f], S[g], logpi, 0, M) - ll[f] - ll[g]
        else:
            out[t, 1] = np.nan


@kernel(overloads="list(f64[2]), f64[1], i64[2], f64[2], f64[1]", parallel=True, cache=True, nogil=True)
def half_sib_gains(S, ll, rows, logpi, out):
    """out[t] = half_sib_loglik(S[f], S[g]) - ll[f] - ll[g] over all sites, (f, g) = rows[t]."""
    M = logpi.shape[0]
    for t in numba.prange(rows.shape[0]):
        f, g = rows[t, 0], rows[t, 1]
        out[t] = half_sib_loglik(S[f], S[g], logpi, 0, M) - ll[f] - ll[g]


@kernel(
    overloads="list(f64[2]), f64[3], i64[2], i64[1], f64[1], i64[1], f64[2], f64[3], i64, i64, f64[2], f64[1], f64[1]",
    parallel=True, cache=True, nogil=True,
)
def unit_terms(S, C, slots, families, base, family_of, logpi, logpost, lo, hi, joins, rest, alone):
    """One support unit (sites [lo, hi)): joins[j, c] = family_loglik(S[f] + C[c], f's laws) - base[j] for every
    live family f = families[j] and sample c; rest[c] = family_loglik(S[f] - C[c], f's laws) for c's own family
    f = families[family_of[c]] (0 for a one-member family, set by the caller); alone[c] = c alone with latent
    parents."""
    F = families.shape[0]
    N = C.shape[0]
    for t in numba.prange(F * N + 2 * N):
        if t < F * N:
            j = t // N
            c = t - j * N
            f = families[j]
            Au = logpi if slots[f, 0] < 0 else logpost[slots[f, 0]]
            Av = logpi if slots[f, 1] < 0 else logpost[slots[f, 1]]
            joins[j, c] = family_loglik(S[f], C[c], 1.0, Au, Av, lo, hi) - base[j]
        elif t < F * N + N:
            c = t - F * N
            f = families[family_of[c]]
            Au = logpi if slots[f, 0] < 0 else logpost[slots[f, 0]]
            Av = logpi if slots[f, 1] < 0 else logpost[slots[f, 1]]
            rest[c] = family_loglik(S[f], C[c], -1.0, Au, Av, lo, hi)
        else:
            c = t - F * N - N
            alone[c] = family_loglik(C[c], C[c], 0.0, logpi, logpi, lo, hi)


@kernel(
    overloads="list(f64[2]), i64[2], i64[1], f64[2], f64[3], i64, i64, f64[2]",
    parallel=True, cache=True, nogil=True,
)
def latent_alternatives(S, slots, families, logpi, logpost, lo, hi, out):
    """out[j, k] = family_loglik of family f = families[j] over sites [lo, hi) with slot k latent and the other slot
    as it is (NaN for a latent slot k): the alternative a sequenced parent must beat."""
    for t in numba.prange(2 * families.shape[0]):
        j = t // 2
        k = t - 2 * j
        f = families[j]
        if slots[f, k] < 0:
            out[j, k] = np.nan
        else:
            Au = logpi if (k == 0 or slots[f, 0] < 0) else logpost[slots[f, 0]]
            Av = logpi if (k == 1 or slots[f, 1] < 0) else logpost[slots[f, 1]]
            out[j, k] = family_loglik(S[f], S[f], 0.0, Au, Av, lo, hi)


@kernel(overloads="f64[3], f64[2], f64[1]", parallel=True, cache=True, nogil=True)
def alone_logliks(C, logpi, out):
    """out[c] = family_loglik(C[c], C[c], 0.0, logpi, logpi) over all sites: sample c alone with latent parents."""
    M = C.shape[1]
    for c in numba.prange(C.shape[0]):
        out[c] = family_loglik(C[c], C[c], 0.0, logpi, logpi, 0, M)


@kernel(overloads="list(f64[2]), i64[1], f64[2]*3, f32[3], f64[2], f32[3]", parallel=True, cache=True, nogil=True)
def screen_shapes(S, families, W2, logpi, m, A, y, Y):
    """For each family f in families (latent slots): m[f, i] = max_k (S[f][i, k] + W2[i, k]) and
    A[f, i, k] = exp(S[f][i, k] + W2[i, k] - m[f, i]) (W2 half the latent pair prior: the full-sib merge screen);
    y[f, i] = max_k S[f][i, k] and Y[f, i, gu] = sum_gv pi(gv) exp(S[f][i, 3 gu + gv] - y[f, i]) (the half-sib
    screen). A and Y in float32."""
    M = logpi.shape[0]
    F = families.shape[0]
    # Fetch each shared row once per site tile: typed-list access retains the array, which must stay outside
    # the scalar inner loops. Sites remain independent and each output cell uses its site-local terms.
    tiles = (M + SCREEN_SITE_TILE - 1) // SCREEN_SITE_TILE
    for t in numba.prange(F * tiles):
        j = t // tiles
        tile = t - j * tiles
        f = families[j]
        Sf = S[f]
        for i in range(tile * SCREEN_SITE_TILE, min(M, (tile + 1) * SCREEN_SITE_TILE)):
            best = LOG_ZERO
            top = LOG_ZERO
            for k in range(9):
                v = Sf[i, k] + W2[i, k]
                if v > best:
                    best = v
                if Sf[i, k] > top:
                    top = Sf[i, k]
            m[f, i] = best
            y[f, i] = top
            for k in range(9):
                A[f, i, k] = np.float32(np.exp(Sf[i, k] + W2[i, k] - best))
            for gu in range(3):
                acc = 0.0
                for gv in range(3):
                    acc += np.exp(logpi[i, gv] + Sf[i, 3 * gu + gv] - top)
                Y[f, i, gu] = np.float32(acc)


@kernel(overloads="list(f64[2]), f64[2], f64[2], i64*3", cache=True, nogil=True)
def _merge_site(S, W, m, f, g, i):
    """The exact log-domain value of one site of the merged family, relative to m[f, i] + m[g, i]."""
    Sf, Sg = S[f], S[g]
    best = LOG_ZERO
    for k in range(9):
        v = W[i, k] + Sf[i, k] + Sg[i, k]
        if v > best:
            best = v
    acc = 0.0
    for k in range(9):
        acc += np.exp(W[i, k] + Sf[i, k] + Sg[i, k] - best)
    return best + np.log(acc) - m[f, i] - m[g, i]


@kernel(overloads="list(f64[2]), f64[2], f64[2], f32[3], i64, i64", cache=True, nogil=True)
def _merge_estimate(S, W, m, A, f, g):
    """sum_i log sum_k A[f, i, k] A[g, i, k], with log-domain sites where the linear sum is too small."""
    M = A.shape[1]
    P = 1.0
    E = 0
    X = 0.0
    for i in range(M):
        d = 0.0
        for k in range(9):
            d += np.float64(A[f, i, k]) * np.float64(A[g, i, k])
        if d < _SCREEN_FLOOR:
            X += _merge_site(S, W, m, f, g, i)
        else:
            P *= d
            if P < _SCALE_DOWN:
                P *= _SCALE_UP
                E -= 1
            elif P > _SCALE_UP:
                P *= _SCALE_DOWN
                E += 1
    return np.log(P) + E * _LOG_SCALE + X


@kernel(
    overloads="list(f64[2]), f64[2], f64[2], f32[3], f64[1], i64, i64, f64[1]",
    parallel=True, cache=True, nogil=True,
)
def screen_all(S, W, m, A, base, n, tile, out):
    """out in packed upper-triangle order (f < g < n): the screen's latent full-sib merge gain estimate,
    base[f] + base[g] + sum_i log sum_k A[f, i, k] A[g, i, k] (base[f] = sum_i m[f, i] - ll[f]). Tiles of tile
    x tile families, each tile's rows read once, sites in order."""
    M = A.shape[1]
    tiles = (n + tile - 1) // tile
    n_tri = (tiles * (tiles + 1)) // 2
    tile_a = np.empty(n_tri, dtype=np.int64)
    tile_b = np.empty(n_tri, dtype=np.int64)
    pos = 0
    for a in range(tiles):
        for b in range(a, tiles):
            tile_a[pos] = a
            tile_b[pos] = b
            pos += 1
    for t in numba.prange(n_tri):
        a = tile_a[t]
        b = tile_b[t]
        f0, f1 = a * tile, min(n, a * tile + tile)
        g0, g1 = b * tile, min(n, b * tile + tile)
        P = np.ones((tile, tile))
        E = np.zeros((tile, tile), dtype=np.int64)
        X = np.zeros((tile, tile))
        for i in range(M):
            for f in range(f0, f1):
                for g in range(max(g0, f + 1), g1):
                    d = 0.0
                    for k in range(9):
                        d += np.float64(A[f, i, k]) * np.float64(A[g, i, k])
                    x, y = f - f0, g - g0
                    if d < _SCREEN_FLOOR:
                        X[x, y] += _merge_site(S, W, m, f, g, i)
                    else:
                        P[x, y] *= d
                        if P[x, y] < _SCALE_DOWN:
                            P[x, y] *= _SCALE_UP
                            E[x, y] -= 1
                        elif P[x, y] > _SCALE_UP:
                            P[x, y] *= _SCALE_DOWN
                            E[x, y] += 1
        for f in range(f0, f1):
            for g in range(max(g0, f + 1), g1):
                x, y = f - f0, g - g0
                index = f * (2 * n - f - 1) // 2 + g - f - 1
                out[index] = base[f] + base[g] + np.log(P[x, y]) + E[x, y] * _LOG_SCALE + X[x, y]


@kernel(
    overloads="list(f64[2]), f64[2], f64[2], f32[3], f64[1], i64, i64[1], f64[1]",
    parallel=True, cache=True, nogil=True,
)
def screen_one(S, W, m, A, base, f, others, out):
    """out[j] = the screen's estimate of the latent full-sib merge gain of family f and family others[j]."""
    for j in numba.prange(others.shape[0]):
        g = others[j]
        out[j] = base[f] + base[g] + _merge_estimate(S, W, m, A, f, g)


@kernel(
    overloads="list(f64[2]), f64[2]*3, f32[3], f64[1], i64[1], i64[1], f64[1]",
    parallel=True, cache=True, nogil=True,
)
def half_screen(S, logpi, pi, y, Y, base, first, second, out):
    """out[t] = the screen's estimate of the half-sib link gain of families f = first[t], g = second[t]:
    base[f] + base[g] + sum_i log sum_gu pi(gu) Y[f, i, gu] Y[g, i, gu] (base[f] = sum_i y[f, i] - ll[f])."""
    M = Y.shape[1]
    for t in numba.prange(first.shape[0]):
        f, g = first[t], second[t]
        Sf, Sg = S[f], S[g]
        P = 1.0
        E = 0
        X = 0.0
        for i in range(M):
            d = (
                pi[i, 0] * np.float64(Y[f, i, 0]) * np.float64(Y[g, i, 0])
                + pi[i, 1] * np.float64(Y[f, i, 1]) * np.float64(Y[g, i, 1])
                + pi[i, 2] * np.float64(Y[f, i, 2]) * np.float64(Y[g, i, 2])
            )
            if d < _SCREEN_FLOOR:
                X += _half_sib_site(Sf[i], Sg[i], logpi[i]) - y[f, i] - y[g, i]
            else:
                P *= d
                if P < _SCALE_DOWN:
                    P *= _SCALE_UP
                    E -= 1
                elif P > _SCALE_UP:
                    P *= _SCALE_DOWN
                    E += 1
        out[t] = base[f] + base[g] + np.log(P) + E * _LOG_SCALE + X


@kernel(overloads="list(f64[2]), f64[1], i64[1], i64[1], f64[2], f64[1]", parallel=True, cache=True, nogil=True)
def full_sib_gains(S, ll, first, second, logpi, out):
    """out[t] = the latent full-sib merge gain of families first[t] < second[t] (pair_gains' first column)."""
    M = logpi.shape[0]
    for t in numba.prange(first.shape[0]):
        f, g = first[t], second[t]
        out[t] = family_loglik(S[f], S[g], 1.0, logpi, logpi, 0, M) - ll[f] - ll[g]


@kernel(overloads="f64[3], f32[3]", parallel=True, cache=True, nogil=True)
def posterior_screen(logpost, out):
    """out[p, i, g] = exp(logpost[p, i, g]) in float32: each sample's genotype posterior, for the slot screen."""
    N, M = logpost.shape[0], logpost.shape[1]
    for t in numba.prange(N * M):
        p = t // M
        i = t - p * M
        for g in range(3):
            out[p, i, g] = np.float32(np.exp(logpost[p, i, g]))


@kernel(overloads="f64[2], f64[2], f32[3], f64[3], f64[1]", parallel=True, cache=True, nogil=True)
def slot_screen(S_f, Au, posterior, logpost, out):
    """out[p] = the screen's estimate of slot_gains' family_loglik(S_f, S_f, 0, Au, logpost[p]) for every sample p:
    sum_i [r_i + log sum_gv posterior[p, i, gv] R[i, gv]], R[i, gv] = sum_gu exp(Au[i, gu] + S_f[i, 3 gu + gv] - r_i)
    (r_i the largest exponent)."""
    M = S_f.shape[0]
    N = posterior.shape[0]
    R = np.empty((M, 3))
    r = np.empty(M)
    for i in numba.prange(M):
        best = LOG_ZERO
        for gu in range(3):
            for gv in range(3):
                v = Au[i, gu] + S_f[i, 3 * gu + gv]
                if v > best:
                    best = v
        r[i] = best
        for gv in range(3):
            acc = 0.0
            for gu in range(3):
                acc += np.exp(Au[i, gu] + S_f[i, 3 * gu + gv] - best)
            R[i, gv] = acc
    rsum = 0.0
    for i in range(M):
        rsum += r[i]
    for p in numba.prange(N):
        P = 1.0
        E = 0
        X = 0.0
        for i in range(M):
            d = (
                np.float64(posterior[p, i, 0]) * R[i, 0]
                + np.float64(posterior[p, i, 1]) * R[i, 1]
                + np.float64(posterior[p, i, 2]) * R[i, 2]
            )
            if d < _SCREEN_FLOOR:
                X += _family_site(S_f[i], S_f[i], 0.0, Au[i], logpost[p, i]) - r[i]
            else:
                P *= d
                if P < _SCALE_DOWN:
                    P *= _SCALE_UP
                    E -= 1
                elif P > _SCALE_UP:
                    P *= _SCALE_DOWN
                    E += 1
        out[p] = rsum + np.log(P) + E * _LOG_SCALE + X


@kernel(overloads="f64[3], f64[2], f32[3]", parallel=True, cache=True, nogil=True)
def sample_screen(C, n, G):
    """n[c, i] = max_k C[c, i, k] and G[c, i, k] = exp(C[c, i, k] - n[c, i]) (float32): each sample's child terms in
    the linear domain, for the join screen."""
    N, M = C.shape[0], C.shape[1]
    for t in numba.prange(N * M):
        c = t // M
        i = t - c * M
        best = LOG_ZERO
        for k in range(9):
            if C[c, i, k] > best:
                best = C[c, i, k]
        n[c, i] = best
        for k in range(9):
            G[c, i, k] = np.float32(np.exp(C[c, i, k] - best))


@kernel(overloads="f64[2]*3, f64[1], f64[2]", parallel=True, cache=True, nogil=True)
def family_screen(S_f, Au, Av, h, H):
    """h[i] = max_k (Au[i, gu] + Av[i, gv] + S_f[i, k]) and H[i, k] = exp(Au + Av + S_f - h[i]) (k = 3 gu + gv): a
    family's terms with its parent laws in the linear domain, for the join screen."""
    M = S_f.shape[0]
    for i in numba.prange(M):
        best = LOG_ZERO
        for gu in range(3):
            for gv in range(3):
                v = Au[i, gu] + Av[i, gv] + S_f[i, 3 * gu + gv]
                if v > best:
                    best = v
        h[i] = best
        for gu in range(3):
            for gv in range(3):
                H[i, 3 * gu + gv] = np.exp(Au[i, gu] + Av[i, gv] + S_f[i, 3 * gu + gv] - best)


@kernel(
    overloads="f64[2]*3, f64[1], f64[2], f64, f64[3], f64[2], f32[3], f64[1], f64[1]",
    parallel=True, cache=True, nogil=True,
)
def join_screen(S_f, Au, Av, h, H, base, C, n, G, nsum, out):
    """out[c] = the screen's estimate of join_entries' family_loglik(S_f + C[c], Au, Av) - ll_f for every sample c:
    base + nsum[c] + sum_i log sum_k H[i, k] G[c, i, k] (base = sum_i h[i] - ll_f, nsum[c] = sum_i n[c, i])."""
    M = S_f.shape[0]
    N = G.shape[0]
    for c in numba.prange(N):
        P = 1.0
        E = 0
        X = 0.0
        for i in range(M):
            d = 0.0
            for k in range(9):
                d += H[i, k] * np.float64(G[c, i, k])
            if d < _SCREEN_FLOOR:
                X += _family_site(S_f[i], C[c, i], 1.0, Au[i], Av[i]) - h[i] - n[c, i]
            else:
                P *= d
                if P < _SCALE_DOWN:
                    P *= _SCALE_UP
                    E -= 1
                elif P > _SCALE_UP:
                    P *= _SCALE_DOWN
                    E += 1
        out[c] = base + nsum[c] + np.log(P) + E * _LOG_SCALE + X


@kernel(overloads="f64[3]:ro", cache=True, nogil=True)
def scan_child_structure(C):
    """Scan 1-source C[N, M, 9] once to check parental-pair symmetry and count observed (non-zero) sites per sample."""
    N, M = C.shape[0], C.shape[1]
    obs_counts = np.zeros(N, dtype=np.int64)
    sym_c = True
    for c in range(N):
        cnt = np.int64(0)
        for i in range(M):
            c0 = C[c, i, 0]
            c1 = C[c, i, 1]
            c2 = C[c, i, 2]
            c3 = C[c, i, 3]
            c4 = C[c, i, 4]
            c5 = C[c, i, 5]
            c6 = C[c, i, 6]
            c7 = C[c, i, 7]
            c8 = C[c, i, 8]
            if sym_c and (c1 != c3 or c2 != c6 or c5 != c7):
                sym_c = False
            if c0 != 0.0 or c1 != 0.0 or c2 != 0.0 or c3 != 0.0 or c4 != 0.0 or c5 != 0.0 or c6 != 0.0 or c7 != 0.0 or c8 != 0.0:
                cnt += 1
        obs_counts[c] = cnt
    return sym_c, obs_counts


@kernel(overloads="f64[3]:ro, i64[1]:ro, i64[1]", parallel=True, cache=True, nogil=True)
def build_obs_sites(C, obs_off, obs_sites):
    """Fill CSR array ``obs_sites`` with ascending observed (non-zero) site indices per sample."""
    N, M = C.shape[0], C.shape[1]
    for c in numba.prange(N):
        pos = obs_off[c]
        for i in range(M):
            if (
                C[c, i, 0] != 0.0 or C[c, i, 1] != 0.0 or C[c, i, 2] != 0.0
                or C[c, i, 3] != 0.0 or C[c, i, 4] != 0.0 or C[c, i, 5] != 0.0
                or C[c, i, 6] != 0.0 or C[c, i, 7] != 0.0 or C[c, i, 8] != 0.0
            ):
                obs_sites[pos] = i
                pos += 1


@kernel(overloads="f64[2]*3, f64[1]", parallel=True, cache=True, nogil=True)
def family_site_ll_kernel(S_f, Au, Av, out):
    """Per-site exact family log-likelihood for sparse observed-site updates."""
    M = S_f.shape[0]
    for i in numba.prange(M):
        out[i] = _family_site(S_f[i], S_f[i], 0.0, Au[i], Av[i])


@kernel(overloads="f64[2]*3, f64[2], f64[1], b", parallel=True, cache=True, nogil=True)
def family_screen_norm(S_f, Au, Av, H_norm, site_ll, sym_c):
    """Normalized per-site family weights ``H_norm`` (summing to 1.0, folded to 6 cols when ``sym_c``) and ``site_ll``."""
    M = S_f.shape[0]
    for i in numba.prange(M):
        au0, au1, au2 = Au[i, 0], Au[i, 1], Au[i, 2]
        av0, av1, av2 = Av[i, 0], Av[i, 1], Av[i, 2]
        v0 = au0 + av0 + S_f[i, 0]
        v1 = au0 + av1 + S_f[i, 1]
        v2 = au0 + av2 + S_f[i, 2]
        v3 = au1 + av0 + S_f[i, 3]
        v4 = au1 + av1 + S_f[i, 4]
        v5 = au1 + av2 + S_f[i, 5]
        v6 = au2 + av0 + S_f[i, 6]
        v7 = au2 + av1 + S_f[i, 7]
        v8 = au2 + av2 + S_f[i, 8]
        best = v0
        if v1 > best:
            best = v1
        if v2 > best:
            best = v2
        if v3 > best:
            best = v3
        if v4 > best:
            best = v4
        if v5 > best:
            best = v5
        if v6 > best:
            best = v6
        if v7 > best:
            best = v7
        if v8 > best:
            best = v8
        e0 = math.exp(v0 - best)
        e1 = math.exp(v1 - best)
        e2 = math.exp(v2 - best)
        e3 = math.exp(v3 - best)
        e4 = math.exp(v4 - best)
        e5 = math.exp(v5 - best)
        e6 = math.exp(v6 - best)
        e7 = math.exp(v7 - best)
        e8 = math.exp(v8 - best)
        h_sum = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8
        inv = 1.0 / h_sum
        site_ll[i] = best + math.log(h_sum)
        if sym_c:
            H_norm[i, 0] = e0 * inv
            H_norm[i, 1] = (e1 + e3) * inv
            H_norm[i, 2] = (e2 + e6) * inv
            H_norm[i, 3] = e4 * inv
            H_norm[i, 4] = (e5 + e7) * inv
            H_norm[i, 5] = e8 * inv
        else:
            H_norm[i, 0] = e0 * inv
            H_norm[i, 1] = e1 * inv
            H_norm[i, 2] = e2 * inv
            H_norm[i, 3] = e3 * inv
            H_norm[i, 4] = e4 * inv
            H_norm[i, 5] = e5 * inv
            H_norm[i, 6] = e6 * inv
            H_norm[i, 7] = e7 * inv
            H_norm[i, 8] = e8 * inv


@kernel(overloads="f64[3]:ro, i64[1]:ro, i64[1]:ro, b, f64[1], f32[2], f64[1]", parallel=True, cache=True, nogil=True)
def sample_screen_sparse(C, obs_off, obs_sites, sym_c, n_vals, G_vals, nsum):
    """Build compact linear-domain sample screen over observed (non-zero) sites only."""
    N = len(obs_off) - 1
    for c in numba.prange(N):
        p0 = obs_off[c]
        p1 = obs_off[c + 1]
        acc = 0.0
        for p in range(p0, p1):
            i = obs_sites[p]
            if sym_c:
                c0 = C[c, i, 0]
                c1 = C[c, i, 1]
                c2 = C[c, i, 2]
                c4 = C[c, i, 4]
                c5 = C[c, i, 5]
                c8 = C[c, i, 8]
                best = c0
                if c1 > best:
                    best = c1
                if c2 > best:
                    best = c2
                if c4 > best:
                    best = c4
                if c5 > best:
                    best = c5
                if c8 > best:
                    best = c8
                n_vals[p] = best
                acc += best
                G_vals[p, 0] = np.float32(1.0 if c0 == best else (math.exp(c0 - best) if c0 - best > -88.0 else 0.0))
                G_vals[p, 1] = np.float32(1.0 if c1 == best else (math.exp(c1 - best) if c1 - best > -88.0 else 0.0))
                G_vals[p, 2] = np.float32(1.0 if c2 == best else (math.exp(c2 - best) if c2 - best > -88.0 else 0.0))
                G_vals[p, 3] = np.float32(1.0 if c4 == best else (math.exp(c4 - best) if c4 - best > -88.0 else 0.0))
                G_vals[p, 4] = np.float32(1.0 if c5 == best else (math.exp(c5 - best) if c5 - best > -88.0 else 0.0))
                G_vals[p, 5] = np.float32(1.0 if c8 == best else (math.exp(c8 - best) if c8 - best > -88.0 else 0.0))
            else:
                best = LOG_ZERO
                for k in range(9):
                    if C[c, i, k] > best:
                        best = C[c, i, k]
                n_vals[p] = best
                acc += best
                for k in range(9):
                    dk = C[c, i, k] - best
                    G_vals[p, k] = np.float32(1.0 if dk == 0.0 else (math.exp(dk) if dk > -88.0 else 0.0))
        nsum[c] = acc


@kernel(
    overloads="f64[2]*3, f64[2], f64[1], f64[3]:ro, f64[1]:ro, f32[2]:ro, f64[1]:ro, i64[1]:ro, i64[1]:ro, b, f64[1]",
    parallel=True, cache=True, nogil=True,
)
def join_screen_sparse(S_f, Au, Av, H_norm, site_ll, C, n_vals, G_vals, nsum, obs_off, obs_sites, sym_c, out):
    """Exact join screen looping strictly over each sample's observed (non-zero) sites."""
    N = len(obs_off) - 1
    for c in numba.prange(N):
        p0 = obs_off[c]
        p1 = obs_off[c + 1]
        P = 1.0
        E = 0
        X = 0.0
        if sym_c:
            for p in range(p0, p1):
                i = obs_sites[p]
                d = (
                    H_norm[i, 0] * np.float64(G_vals[p, 0])
                    + H_norm[i, 1] * np.float64(G_vals[p, 1])
                    + H_norm[i, 2] * np.float64(G_vals[p, 2])
                    + H_norm[i, 3] * np.float64(G_vals[p, 3])
                    + H_norm[i, 4] * np.float64(G_vals[p, 4])
                    + H_norm[i, 5] * np.float64(G_vals[p, 5])
                )
                if d < _SCREEN_FLOOR:
                    X += _family_site(S_f[i], C[c, i], 1.0, Au[i], Av[i]) - site_ll[i] - n_vals[p]
                else:
                    P *= d
                    if P < _SCALE_DOWN:
                        P *= _SCALE_UP
                        E -= 1
                    elif P > _SCALE_UP:
                        P *= _SCALE_DOWN
                        E += 1
        else:
            for p in range(p0, p1):
                i = obs_sites[p]
                d = 0.0
                for k in range(9):
                    d += H_norm[i, k] * np.float64(G_vals[p, k])
                if d < _SCREEN_FLOOR:
                    X += _family_site(S_f[i], C[c, i], 1.0, Au[i], Av[i]) - site_ll[i] - n_vals[p]
                else:
                    P *= d
                    if P < _SCALE_DOWN:
                        P *= _SCALE_UP
                        E -= 1
                    elif P > _SCALE_UP:
                        P *= _SCALE_DOWN
                        E += 1
        out[c] = nsum[c] + math.log(P) + E * _LOG_SCALE + X


@kernel(
    overloads="list(f64[2]), f64[3]:ro, i64[2], list(f64[1]), f64[2], f64[3], i64[1], i64[1], i64[1]:ro, i64[1]:ro, f64[1]",
    parallel=True, cache=True, nogil=True,
)
def join_entries_sparse(S, C, slots, site_lls, logpi, logpost, families, samples, obs_off, obs_sites, out):
    """Exact join_entries summing strictly over each sample's observed (non-zero) sites."""
    for t in numba.prange(families.shape[0]):
        f = families[t]
        c = samples[t]
        Au = logpi if slots[f, 0] < 0 else logpost[slots[f, 0]]
        Av = logpi if slots[f, 1] < 0 else logpost[slots[f, 1]]
        Sf = S[f]
        sll = site_lls[f]
        total = 0.0
        for p in range(obs_off[c], obs_off[c + 1]):
            i = obs_sites[p]
            total += _family_site(Sf[i], C[c, i], 1.0, Au[i], Av[i]) - sll[i]
        out[t] = total


@kernel(
    overloads="list(f64[2]), f64[3]:ro, i64[2], f64[1], list(f64[1]), f64[2], f64[3], i64[1], i64[1], b[1], i64[1]:ro, i64[1]:ro, f64[1]",
    parallel=True, cache=True, nogil=True,
)
def leave_entries_sparse(S, C, slots, ll, site_lls, logpi, logpost, families, samples, single, obs_off, obs_sites, out):
    """Exact leave_entries summing strictly over each sample's observed (non-zero) sites."""
    for t in numba.prange(families.shape[0]):
        f = families[t]
        if single[t]:
            out[t] = -ll[f]
        else:
            c = samples[t]
            Au = logpi if slots[f, 0] < 0 else logpost[slots[f, 0]]
            Av = logpi if slots[f, 1] < 0 else logpost[slots[f, 1]]
            Sf = S[f]
            sll = site_lls[f]
            total = 0.0
            for p in range(obs_off[c], obs_off[c + 1]):
                i = obs_sites[p]
                total += _family_site(Sf[i], C[c, i], -1.0, Au[i], Av[i]) - sll[i]
            out[t] = total


@kernel(overloads="list(f64[2])*3, b, f64[2], f64[3]", parallel=True, cache=True, nogil=True)
def family_screen_batch(S_rows, Au_rows, Av_rows, sym_c, h_rows, H_rows):
    """Prepare ``h_rows[r, i]`` and ``H_rows[r, i, k]`` (6 cols folded if ``sym_c``, else 9) in parallel."""
    R = len(S_rows)
    M = h_rows.shape[1]
    tiles = (M + SCREEN_SITE_TILE - 1) // SCREEN_SITE_TILE
    for job in numba.prange(R * tiles):
        r = job // tiles
        tile = job - r * tiles
        Sf = S_rows[r]
        Au = Au_rows[r]
        Av = Av_rows[r]
        i0 = tile * SCREEN_SITE_TILE
        i1 = min(M, i0 + SCREEN_SITE_TILE)
        for i in range(i0, i1):
            au0, au1, au2 = Au[i, 0], Au[i, 1], Au[i, 2]
            av0, av1, av2 = Av[i, 0], Av[i, 1], Av[i, 2]
            v0 = au0 + av0 + Sf[i, 0]
            v1 = au0 + av1 + Sf[i, 1]
            v2 = au0 + av2 + Sf[i, 2]
            v3 = au1 + av0 + Sf[i, 3]
            v4 = au1 + av1 + Sf[i, 4]
            v5 = au1 + av2 + Sf[i, 5]
            v6 = au2 + av0 + Sf[i, 6]
            v7 = au2 + av1 + Sf[i, 7]
            v8 = au2 + av2 + Sf[i, 8]
            best = v0
            if v1 > best:
                best = v1
            if v2 > best:
                best = v2
            if v3 > best:
                best = v3
            if v4 > best:
                best = v4
            if v5 > best:
                best = v5
            if v6 > best:
                best = v6
            if v7 > best:
                best = v7
            if v8 > best:
                best = v8
            h_rows[r, i] = best
            e0 = math.exp(v0 - best)
            e1 = math.exp(v1 - best)
            e2 = math.exp(v2 - best)
            e3 = math.exp(v3 - best)
            e4 = math.exp(v4 - best)
            e5 = math.exp(v5 - best)
            e6 = math.exp(v6 - best)
            e7 = math.exp(v7 - best)
            e8 = math.exp(v8 - best)
            if sym_c:
                H_rows[r, i, 0] = e0
                H_rows[r, i, 1] = e1 + e3
                H_rows[r, i, 2] = e2 + e6
                H_rows[r, i, 3] = e4
                H_rows[r, i, 4] = e5 + e7
                H_rows[r, i, 5] = e8
            else:
                H_rows[r, i, 0] = e0
                H_rows[r, i, 1] = e1
                H_rows[r, i, 2] = e2
                H_rows[r, i, 3] = e3
                H_rows[r, i, 4] = e4
                H_rows[r, i, 5] = e5
                H_rows[r, i, 6] = e6
                H_rows[r, i, 7] = e7
                H_rows[r, i, 8] = e8


@kernel(
    overloads="list(f64[2])*3, f64[3], f64[2], f64[1], f64[3]:ro, b, f64[2]",
    parallel=True, cache=True, nogil=True,
)
def join_screen_fused(S_rows, Au_rows, Av_rows, H_rows, h_rows, bases, C, sym_c, out):
    """Zero-buffer L1-tiled streaming join_screen across ``R`` dirty families in one pass over ``C``.

    Avoids allocating or copying ``N * step`` screen scratch (``c_buf``, ``n_buf``, ``g_buf``), computes each
    sample-site's linear terms once per 64-site L1 tile, skips unobserved all-zero sites, and folds symmetric
    parental pairs when ``sym_c`` is True.
    """
    R = len(S_rows)
    N = C.shape[0]
    M = C.shape[1]
    TILE = 64
    cols = 6 if sym_c else 9
    for c in numba.prange(N):
        P = np.ones(R, dtype=np.float64)
        E = np.zeros(R, dtype=np.int64)
        X = np.zeros(R, dtype=np.float64)
        g_tile = np.empty((TILE, cols), dtype=np.float32)
        n_tile = np.empty(TILE, dtype=np.float64)
        nsum = 0.0
        for i0 in range(0, M, TILE):
            w = M - i0
            if w > TILE:
                w = TILE
            if sym_c:
                for t in range(w):
                    i = i0 + t
                    c0 = C[c, i, 0]
                    c1 = C[c, i, 1]
                    c2 = C[c, i, 2]
                    c4 = C[c, i, 4]
                    c5 = C[c, i, 5]
                    c8 = C[c, i, 8]
                    if c0 == 0.0 and c1 == 0.0 and c2 == 0.0 and c4 == 0.0 and c5 == 0.0 and c8 == 0.0:
                        n_tile[t] = 0.0
                        g_tile[t, 0] = np.float32(1.0)
                        g_tile[t, 1] = np.float32(1.0)
                        g_tile[t, 2] = np.float32(1.0)
                        g_tile[t, 3] = np.float32(1.0)
                        g_tile[t, 4] = np.float32(1.0)
                        g_tile[t, 5] = np.float32(1.0)
                    else:
                        best = c0
                        if c1 > best:
                            best = c1
                        if c2 > best:
                            best = c2
                        if c4 > best:
                            best = c4
                        if c5 > best:
                            best = c5
                        if c8 > best:
                            best = c8
                        n_tile[t] = best
                        nsum += best
                        g_tile[t, 0] = np.float32(1.0 if c0 == best else (math.exp(c0 - best) if c0 - best > -88.0 else 0.0))
                        g_tile[t, 1] = np.float32(1.0 if c1 == best else (math.exp(c1 - best) if c1 - best > -88.0 else 0.0))
                        g_tile[t, 2] = np.float32(1.0 if c2 == best else (math.exp(c2 - best) if c2 - best > -88.0 else 0.0))
                        g_tile[t, 3] = np.float32(1.0 if c4 == best else (math.exp(c4 - best) if c4 - best > -88.0 else 0.0))
                        g_tile[t, 4] = np.float32(1.0 if c5 == best else (math.exp(c5 - best) if c5 - best > -88.0 else 0.0))
                        g_tile[t, 5] = np.float32(1.0 if c8 == best else (math.exp(c8 - best) if c8 - best > -88.0 else 0.0))
                for r in range(R):
                    pr = P[r]
                    er = E[r]
                    xr = X[r]
                    for t in range(w):
                        i = i0 + t
                        d = (
                            H_rows[r, i, 0] * np.float64(g_tile[t, 0])
                            + H_rows[r, i, 1] * np.float64(g_tile[t, 1])
                            + H_rows[r, i, 2] * np.float64(g_tile[t, 2])
                            + H_rows[r, i, 3] * np.float64(g_tile[t, 3])
                            + H_rows[r, i, 4] * np.float64(g_tile[t, 4])
                            + H_rows[r, i, 5] * np.float64(g_tile[t, 5])
                        )
                        if d < _SCREEN_FLOOR:
                            xr += _family_site(S_rows[r][i], C[c, i], 1.0, Au_rows[r][i], Av_rows[r][i]) - h_rows[r, i] - n_tile[t]
                        else:
                            pr *= d
                            if pr < _SCALE_DOWN:
                                pr *= _SCALE_UP
                                er -= 1
                            elif pr > _SCALE_UP:
                                pr *= _SCALE_DOWN
                                er += 1
                    P[r] = pr
                    E[r] = er
                    X[r] = xr
            else:
                for t in range(w):
                    i = i0 + t
                    best = LOG_ZERO
                    all_zero = True
                    for k in range(9):
                        ck = C[c, i, k]
                        if ck != 0.0:
                            all_zero = False
                        if ck > best:
                            best = ck
                    if all_zero:
                        n_tile[t] = 0.0
                        for k in range(9):
                            g_tile[t, k] = np.float32(1.0)
                    else:
                        n_tile[t] = best
                        nsum += best
                        for k in range(9):
                            dk = C[c, i, k] - best
                            g_tile[t, k] = np.float32(1.0 if dk == 0.0 else (math.exp(dk) if dk > -88.0 else 0.0))
                for r in range(R):
                    pr = P[r]
                    er = E[r]
                    xr = X[r]
                    for t in range(w):
                        i = i0 + t
                        d = 0.0
                        for k in range(9):
                            d += H_rows[r, i, k] * np.float64(g_tile[t, k])
                        if d < _SCREEN_FLOOR:
                            xr += _family_site(S_rows[r][i], C[c, i], 1.0, Au_rows[r][i], Av_rows[r][i]) - h_rows[r, i] - n_tile[t]
                        else:
                            pr *= d
                            if pr < _SCALE_DOWN:
                                pr *= _SCALE_UP
                                er -= 1
                            elif pr > _SCALE_UP:
                                pr *= _SCALE_DOWN
                                er += 1
                    P[r] = pr
                    E[r] = er
                    X[r] = xr
        for r in range(R):
            out[r, c] = bases[r] + nsum + math.log(P[r]) + E[r] * _LOG_SCALE + X[r]


@kernel(overloads="i64[1]:ro, i64[1]:ro, i64, i64, i64", cache=True, nogil=True)
def spaced_sites_kernel(sites, pos, reach_bp, axis_start, axis_end):
    """Space family sites by two-sided peeling between fixed physical anchors (D03-28).

    Anchors use the whole marker axis, independent of quality exclusions.
    Reversing the axis reverses selection. Exact tied short clusters can
    still use the flanking geometry to resolve their orientation.
    """
    n = len(sites)
    out = np.empty(n, dtype=np.int64)
    right_buf = np.empty(n, dtype=np.int64)
    # Fixed points separate the greedy intervals. Choose the first marker
    # within one range inward of each grid line. The central clearance keeps
    # the two grids independent. A cluster crossing a line must have a
    # marker in its window. Skip empty windows by scanning sites, not bp.
    anchor = np.zeros(n, dtype=np.bool_)
    width = SPACING_ANCHOR_INTERVAL * reach_bp
    span = axis_end - axis_start
    for i in range(n):
        left = pos[i] - axis_start
        right = axis_end - pos[i]
        d = min(left, right)
        boundary = (d // width) * width
        if boundary == 0 or 2 * boundary + 4 * reach_bp > span or d - boundary >= reach_bp:
            continue
        if left < right:
            anchor[i] = i == 0 or pos[i - 1] - axis_start < boundary
        else:
            anchor[i] = i == n - 1 or axis_end - pos[i + 1] < boundary
    # Mask neighbours in two linear sweeps. Never peel through an anchor.
    skip = np.zeros(n, dtype=np.bool_)
    last = -1
    for i in range(n):
        if anchor[i]:
            last = i
        elif last >= 0 and pos[i] - pos[last] < reach_bp:
            skip[i] = True
    last = -1
    for i in range(n - 1, -1, -1):
        if anchor[i]:
            last = i
        elif last >= 0 and pos[last] - pos[i] < reach_bp:
            skip[i] = True
    out_n = 0
    c_s = 0
    while c_s < n:
        if skip[c_s] or anchor[c_s]:
            if anchor[c_s]:
                out[out_n] = sites[c_s]
                out_n += 1
            c_s += 1
            continue
        c_e = c_s + 1
        while c_e < n and not skip[c_e] and not anchor[c_e] and pos[c_e] - pos[c_e - 1] < reach_bp:
            c_e += 1
        if c_e - c_s == 1:
            out[out_n] = sites[c_s]
            out_n += 1
            c_s = c_e
            continue
        left_n = 0
        right_n = 0
        l = c_s
        r = c_e - 1
        while l <= r:
            if l == r:
                out[out_n] = sites[l]
                out_n += 1
                left_n += 1
                break
            if pos[r] - pos[l] >= reach_bp:
                out[out_n] = sites[l]
                out_n += 1
                left_n += 1
                right_buf[right_n] = r
                right_n += 1
                next_l = l + 1
                while next_l <= r and pos[next_l] - pos[l] < reach_bp:
                    next_l += 1
                next_r = r - 1
                while next_r >= l and pos[r] - pos[next_r] < reach_bp:
                    next_r -= 1
                l = next_l
                r = next_r
            else:
                span_rem = pos[r] - pos[l]
                min_d = -1
                first_t = -1
                last_t = -1
                n_tied = 0
                for k in range(l, r + 1):
                    d = abs(2 * (pos[k] - pos[l]) - span_rem)
                    if min_d < 0 or d < min_d:
                        min_d = d
                        first_t = k
                        last_t = k
                        n_tied = 1
                    elif d == min_d:
                        last_t = k
                        n_tied += 1
                if n_tied == 1:
                    out[out_n] = sites[first_t]
                    out_n += 1
                    left_n += 1
                elif left_n == 0:
                    lg = pos[c_s] - pos[c_s - 1] if c_s > 0 else (1 << 62)
                    rg = pos[c_e] - pos[c_e - 1] if c_e < n else (1 << 62)
                    rd = pos[n - 1] - pos[c_e - 1]
                    ld = pos[c_s] - pos[0]
                    rn = n - c_e
                    ln = c_s
                    pick_right = False
                    if rg != lg:
                        pick_right = rg > lg
                    elif rd != ld:
                        pick_right = rd > ld
                    elif rn != ln:
                        pick_right = rn > ln
                    else:
                        asymmetric = False
                        for ii in range((n + 1) // 2):
                            d_r = pos[n - 1] - pos[n - 1 - ii]
                            d_l = pos[ii] - pos[0]
                            if d_r != d_l:
                                pick_right = d_r > d_l
                                asymmetric = True
                                break
                        if not asymmetric:
                            # Reflection exchanges the two admissible centres. Neither singleton
                            # is invariant and taking both would violate the read-sharing spacing.
                            break
                    out[out_n] = sites[last_t if pick_right else first_t]
                    out_n += 1
                    left_n += 1
                break
        for k in range(right_n - 1, -1, -1):
            out[out_n] = sites[right_buf[k]]
            out_n += 1
        c_s = c_e
    return out[:out_n]


__all__ = [
    "family_loglik",
    "half_sib_loglik",
    "family_logliks",
    "slot_gains",
    "pair_indices",
    "join_entries",
    "leave_entries",
    "member_parent_logliks",
    "merge_gains",
    "half_sib_gains",
    "unit_terms",
    "latent_alternatives",
    "alone_logliks",
    "family_loglik_parallel",
    "screen_shapes",
    "screen_all",
    "screen_one",
    "half_screen",
    "full_sib_gains",
    "posterior_screen",
    "slot_screen",
    "sample_screen",
    "family_screen",
    "join_screen",
    "scan_child_structure",
    "build_obs_sites",
    "family_site_ll_kernel",
    "family_screen_norm",
    "sample_screen_sparse",
    "join_screen_sparse",
    "join_entries_sparse",
    "leave_entries_sparse",
    "family_screen_batch",
    "join_screen_fused",
    "spaced_sites_kernel",
]
