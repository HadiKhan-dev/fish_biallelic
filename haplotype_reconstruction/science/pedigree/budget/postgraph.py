"""Directional marginal and all-candidate exclusion given the accepted edge graph."""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .cluster import _describe_core, signatures
from .complement import spread
from .directional import _absence_core, error_rates, predict_one
from .lineage import paths
from .parameters import (
    CO_CALLABLE,
    CO_RESIDUAL,
    CORROB_SCALE,
    D_KNOWN,
    DIFFUSE_SCALE,
    ER_PRIVATE,
    H_SCALE,
    KIND_PAIR,
    KIND_PARTIAL,
    KIND_SINGLE,
    KIND_UNRESOLVED,
    KIND_ZERO,
    X_COPARENT_CONFLICT,
    X_COPARENT_VOTE,
    X_OPPORTUNITY,
    X_PAIR_COVERAGE,
    X_PAIR_ERROR,
    X_PAIR_EXCHANGE_DIFF,
    X_PAIR_FAMILY_VOTES,
    X_PAIR_GAP,
    X_PAIR_LONGEST_TRACT,
    X_PAIR_MIN_NOVELTY,
    X_PAIR_NOVELTY,
    X_PAIR_REVERSE,
    X_PANEL_ERROR,
    X_PANEL_HET,
    X_PANEL_MASS,
    X_PANEL_MEAN_NOVELTY,
    X_PANEL_UNEXPLAINED,
    X_SINGLE_CHANGE_DIFF,
    X_SINGLE_CHANGE_RATIO,
    X_SINGLE_CHANGES,
    X_SINGLE_COVERAGE,
    X_SINGLE_DONOR,
    X_SINGLE_ERROR,
    X_SINGLE_EXCHANGE_DIFF,
    X_SINGLE_EXCHANGES,
    X_SINGLE_EXPOSED,
    X_SINGLE_FAMILY_VOTES,
    X_SINGLE_IDENTICAL,
    X_SINGLE_IN_BEST_PAIR,
    X_SINGLE_REV_EXCHANGES,
    X_SINGLE_REVERSE_SCORE,
    X_SINGLE_RUNNER,
    X_SINGLE_SCORE,
    X_SINGLE_TRACT,
)
from .risk import RELEASE_ERROR, estimate, loops
from .transmission import metrics


@kernel(overloads=OVERLOADS["postgraph._descriptors_cached"], cache=True, nogil=True, parallel=True)
def _descriptors_cached(x, p, d, h, b, f, R, r, ends, co, s, e, path_stats, tr, has_tr, cached_spread):
    """Exact parallel equivalent of individual.descriptors reusing precomputed paths, metrics and spread."""
    n = len(p)
    pair, single, depth, off, solo = path_stats
    w = np.zeros((n, 81))
    avail = np.zeros(n, np.bool_)
    avg = np.mean((1.0 - pair) * single) if n > 0 else 0.0
    maxf = np.max(f) if len(f) > 0 else 0.0
    denom_b = max(1, b)
    for c in prange(n):
        ci = np.int64(c)
        a = int(x[ci, X_SINGLE_DONOR])
        if (
            a < 0
            or e[ci, 0] >= 0
            or e[a, 0] == ci
            or e[a, 1] == ci
            or not x[ci, X_SINGLE_SCORE] > x[ci, X_SINGLE_RUNNER]
        ):
            continue
        if d[ci, a, D_KNOWN] == 0 or co[ci, CO_CALLABLE] <= 0:
            continue
        avail[ci] = True
        v = w[ci]
        if has_tr[ci]:
            for k in range(28):
                v[k] = tr[ci, k]
        else:
            m = metrics(x, d, r, ends, ci, a)
            for k in range(28):
                v[k] = m[k]
        v[28] = x[ci, X_PAIR_ERROR]
        v[29] = x[ci, X_PAIR_GAP]
        v[30] = x[ci, X_PAIR_REVERSE]
        v[31] = x[ci, X_PAIR_LONGEST_TRACT]
        v[32] = x[ci, X_PAIR_COVERAGE]
        v[33] = x[ci, X_PANEL_MASS]
        v[34] = x[ci, X_PANEL_HET]
        v[35] = x[ci, X_PANEL_UNEXPLAINED]
        v[36] = x[ci, X_PANEL_ERROR]
        v[37] = x[ci, X_PAIR_NOVELTY]
        v[38] = x[ci, X_PAIR_EXCHANGE_DIFF]
        v[39] = x[ci, X_OPPORTUNITY]
        v[40] = x[ci, X_COPARENT_CONFLICT]
        v[41] = x[ci, X_COPARENT_VOTE]
        c42 = max(0.0, x[ci, X_PAIR_FAMILY_VOTES])
        v[42] = c42 / (c42 + CORROB_SCALE)
        v[43] = x[ci, X_PAIR_MIN_NOVELTY]
        v[44] = x[ci, X_PANEL_MEAN_NOVELTY]
        v[45] = x[ci, X_SINGLE_ERROR]
        v[46] = x[ci, X_SINGLE_TRACT]
        v[47] = x[ci, X_SINGLE_COVERAGE]
        v[48] = x[ci, X_SINGLE_IDENTICAL]
        v[49] = x[ci, X_SINGLE_EXPOSED]
        v[50] = x[ci, X_SINGLE_EXCHANGES]
        v[51] = x[ci, X_SINGLE_REV_EXCHANGES]
        v[52] = x[ci, X_SINGLE_CHANGE_DIFF]
        v[53] = x[ci, X_SINGLE_CHANGES]
        v[54] = x[ci, X_SINGLE_CHANGE_RATIO]
        c55 = max(0.0, x[ci, X_SINGLE_FAMILY_VOTES])
        v[55] = c55 / (c55 + CORROB_SCALE)
        v[56] = x[ci, X_SINGLE_SCORE]
        v[57] = x[ci, X_SINGLE_RUNNER]
        v[58] = x[ci, X_SINGLE_REVERSE_SCORE]
        v[59] = x[ci, X_SINGLE_EXCHANGE_DIFF]
        v[60] = h / (h + H_SCALE)
        v[61] = f[ci]
        v[62] = f[a]
        v[63] = R[a]
        v[64] = maxf
        v[65] = pair[a]
        v[66] = single[a]
        v[67] = pair[ci]
        v[68] = single[ci]
        v[69] = depth[a]
        v[70] = depth[ci]
        c71 = max(0.0, off[a])
        v[71] = c71 / (c71 + CORROB_SCALE)
        c72 = max(0.0, solo[a])
        v[72] = c72 / (c72 + CORROB_SCALE)
        v[73] = avg
        v[74] = co[ci, CO_RESIDUAL]
        v[75] = co[ci, CO_CALLABLE]
        v[76] = s[ci, 0]
        v[77] = s[ci, 1]
        v[78] = s[ci, 2]
        v[79] = 1.0 if (a == p[ci, 0] or a == p[ci, 1] or x[ci, X_SINGLE_IN_BEST_PAIR] > 0.0) else 0.0
        sp = cached_spread[ci] if cached_spread[ci] >= 0 else spread(r, ends, ci, a, e)
        v[80] = sp / denom_b
    return w, avail


@kernel(overloads=OVERLOADS["postgraph._linkscore_core"], cache=True, nogil=True)
def _linkscore_core(
    x, p, d, h, b, f, r, raw, ends, co, scores, edges, base, trees, path_stats, err_rates, tr, has_tr, cached_spread
):
    v, available = _descriptors_cached(
        x, p, d, h, b, f, r, raw, ends, co, scores, edges, path_stats, tr, has_tr, cached_spread
    )
    # Private labels can mark under-sampling or spurious paintings. Evidence
    # of a recurring donor is worth most in a panel with independent family
    # links, and less if reproductive success is highly concentrated.
    mass, _, _, children, solo = path_stats
    dominance = np.maximum(children, solo)
    dom_sum = max(1.0, float(np.sum(dominance)))
    dom_share = dominance / dom_sum
    concentration = np.sum(dom_share * dom_share)
    private = np.mean(err_rates[:, ER_PRIVATE]) if len(err_rates) > 0 else 0.0
    mean_mass = np.mean(mass) if len(mass) > 0 else 0.0
    visibility = math.exp(-private / 0.001) * (-math.expm1(-((mean_mass / 0.25) ** 2)))
    diffuse = math.exp(-((concentration / DIFFUSE_SCALE) ** 2))
    out = np.zeros(len(x))
    for c in range(len(x)):
        if not available[c]:
            continue
        q = v[c]
        a = int(x[c, X_SINGLE_DONOR])
        # Empirical direct identity odds after discounting limited exposure,
        # flat donor candidates and incompatible observations.
        val = predict_one(q, base, trees)
        obs = 2.0 * math.log(0.02 - math.expm1(-(q[0] * b) / 230.0))
        opp = 2.0 * math.log(0.02 - math.expm1(-q[39] / 4.0))
        # A plausible exact singleton helps orient the dyad even
        # when exclusion of the second donor is still uncertain.
        direction = -2.0 * math.expm1(-q[78] / 0.05)
        # A compatible second candidate can be the real parent of a
        # child whose apparent donor is a more distant ancestor.
        rival = math.exp(-3.0 * q[69] - q[74] / 0.025)
        recurrence = -math.expm1(-(((children[a] + solo[a]) / 2.0) ** 2))
        mixed = -math.expm1(-((q[73] / 0.17) ** 2))
        usable = math.exp(-60.0 * q[45]) / (1.0 + (q[64] / 0.08) ** 2)
        evidence = visibility * (3.0 + 2.0 * recurrence * usable * diffuse * mixed)
        out[c] = np.exp2(val + obs + opp - 3.0 * q[64] - 120.0 * q[45] + direction - rival + evidence - 5.0)
    return out


@kernel(overloads=OVERLOADS["postgraph.linkscore"], cache=True, nogil=True)
def linkscore(x, p, d, h, b, f, r, raw, ends, co, scores, edges, base, trees, shared=None):
    n = len(x)
    if shared is None:
        lp = paths(x, p, d, h, b)
        er = error_rates(raw, ends)
        tr = np.zeros((n, 28))
        has_tr = np.zeros(n, np.bool_)
        cached_spread = np.full(n, -1, np.int64)
    else:
        lp, er, tr, has_tr, cached_spread = shared
    return _linkscore_core(
        x, p, d, h, b, f, r, raw, ends, co, scores, edges, base, trees, lp, er, tr, has_tr, cached_spread
    )


@kernel(overloads=OVERLOADS["postgraph._assemble_core"], cache=True, nogil=True)
def _assemble_core(
    x, p, d, h, b, f, r, co, raw, ends, kind, edges, scores, risk, curves, extras,
    lp, er, sig, tr, has_tr, cached_spread,
):
    b1, t1, b2, t2, b3, t3 = extras
    # First settle the exact directed graph. A marginal never overwrites
    # a complete call. Reject simultaneous reversals and longer cycles.
    link = _linkscore_core(
        x, p, d, h, b, f, r, raw, ends, co, scores, edges, b1, t1, lp, er, tr, has_tr, cached_spread
    )
    risk[:, KIND_PARTIAL] = estimate(link, curves[3])
    scores[:, KIND_PARTIAL] = link
    for c in range(len(x)):
        if (
            kind[c] < 0
            and risk[c, KIND_PAIR] > RELEASE_ERROR
            and risk[c, KIND_ZERO] > RELEASE_ERROR
            and risk[c, KIND_SINGLE] > RELEASE_ERROR
            and risk[c, KIND_PARTIAL] <= RELEASE_ERROR
        ):
            kind[c] = KIND_PARTIAL
            edges[c, 0] = int(x[c, X_SINGLE_DONOR])
    cyclic = loops(edges)
    for c in range(len(x)):
        if kind[c] == KIND_PARTIAL and cyclic[c]:
            edges[c, 0] = -1
            kind[c] = KIND_UNRESOLVED
    # Estimate the empty set against every candidate remaining after
    # the named graph is fixed. An unsampled direct parent is a positive
    # hypothesis. A missing comparator cannot be excluded by silence.
    rank0 = _absence_core(d, raw, ends, edges, b2, t2, er)
    v = _describe_core(d, sig, np.full_like(edges, -1), h, raw.shape[1])
    direct = np.zeros(len(x))
    sib = np.zeros(len(x))
    for c in range(len(x)):
        if edges[c, 0] >= 0:
            continue
        if rank0[c] > -100.0:
            direct[c] = np.exp2(rank0[c] - 3.0)
        if v[c, 98] > 0 and v[c, 70] > 0:
            strength = predict_one(v[c, :98], b3, t3)
            evidence = -math.expm1(-v[c, 70] / 0.008)
            sib[c] = np.exp2(strength - 5.0) * evidence
    qd = estimate(direct, curves[4])
    qs = estimate(sib, curves[5])
    # A minimum across different models is only a ranking statistic.
    # Recalibrate the joint selection on the actual remaining population.
    # Use fixed units (inverse error in thousands), independent of the
    # current release allowance. Zero means unavailable for this claim.
    pooled = np.zeros(len(x))
    for c in range(len(x)):
        available = kind[c] == KIND_UNRESOLVED or kind[c] == KIND_ZERO
        if (
            available
            and risk[c, KIND_PAIR] > RELEASE_ERROR
            and risk[c, KIND_SINGLE] > RELEASE_ERROR
            and risk[c, KIND_PARTIAL] > RELEASE_ERROR
        ):
            u = min(risk[c, KIND_ZERO], qd[c], qs[c])
            if 0.0 < u < 1.0:
                pooled[c] = 1.0 / (1000.0 * u)
    selected = estimate(pooled, curves[6])
    for c in range(len(x)):
        scores[c, KIND_ZERO] = pooled[c]
        risk[c, KIND_ZERO] = max(selected[c], min(risk[c, KIND_ZERO], qd[c], qs[c]))
        if kind[c] == KIND_ZERO:
            kind[c] = KIND_UNRESOLVED
        if risk[c, KIND_ZERO] <= RELEASE_ERROR and pooled[c] > 0.0:
            kind[c] = KIND_ZERO
    return direct, sib, link


@kernel(overloads=OVERLOADS["postgraph.assemble"], cache=True, nogil=True)
def assemble(x, p, d, h, b, f, r, co, raw, ends, kind, edges, scores, risk, curves, extras, shared=None):
    n = len(x)
    if shared is None:
        lp = paths(x, p, d, h, b)
        er = error_rates(raw, ends)
        sig = signatures(raw, ends)
        tr = np.zeros((n, 28))
        has_tr = np.zeros(n, np.bool_)
        cached_spread = np.full(n, -1, np.int64)
    else:
        lp, er, sig, tr, has_tr, cached_spread = shared
    return _assemble_core(
        x, p, d, h, b, f, r, co, raw, ends, kind, edges, scores, risk, curves, extras,
        lp, er, sig, tr, has_tr, cached_spread,
    )
