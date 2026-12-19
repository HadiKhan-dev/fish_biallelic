"""Lineage paths, skip-generation threats, risk curves, post-graph assembly, competition withholding, and release."""

import math

import numpy as np
from numba import prange

from ....core.kernels import bounded_team, kernel
from ...shared.parameters import RELEASE_ERROR as RELEASE_ERROR
from ..kernels.budget import OVERLOADS
from .cluster import _describe_core, signatures
from .directional import _absence_core, error_rates, predict_one
from .nonpair_scoring import _nonpair_core, combine, evidence, evidence0, odds, predictors, rank0
from .pair_scoring import pair_evidence, spread
from .parameters import (
    CO_CALLABLE,
    CO_RESIDUAL,
    CORROB_SCALE,
    D_FORCED_EXCHANGES,
    D_INCOMPATIBLE,
    D_KNOWN,
    DIFFUSE_SCALE,
    ER_COVERAGE,
    ER_PRIVATE,
    FLAT_REFERENCE_SAMPLES,
    FLAT_REUSE_WEIGHT,
    H_SCALE,
    KIND_PAIR,
    KIND_PARTIAL,
    KIND_SINGLE,
    KIND_UNRESOLVED,
    KIND_ZERO,
    REUSE_SCALE,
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
    X_PAIR_REPEAT,
    X_PAIR_REVERSE,
    X_PANEL_ERROR,
    X_PANEL_HET,
    X_PANEL_MASS,
    X_PANEL_MEAN_NOVELTY,
    X_PANEL_UNEXPLAINED,
    X_SINGLE_CHANGE_DIFF,
    X_SINGLE_CHANGE_RATIO,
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
from .parameters import (
    GENERATION_SCALE as GENERATION_SCALE,
)
from .preprocessing import account_for_noise
from .scan import metrics, whole_score

# Development scales on the number of singleton labels per diploid position,
# the joint mass of unexplained dyads and ancestry gaps, and the probability
# of seeing an identical unordered genotype in a peer. These are ranking
# scales, not hard thresholds for membership of a design.
PRIVATE_SCALE = 0.005
SHARING_SCALE = 0.14
# Allowance for depth disagreement decays as evidence for transmitted
# switches accumulates. Complement conflicts disfavor a second donor.
DEPTH_SCALE = 0.05
OPPORTUNITY_SCALE = 7.0
PAIR_LOAD = 2.5
MARGINAL_LOAD = 0.5
EXCLUSION_WEIGHT = 30.0
COMPLEMENT_WEIGHT = 12.0


@kernel(overloads=OVERLOADS["graph_release.estimate"], cache=True, nogil=True)
def estimate(scores, knots):
    """Evaluate already fitted monotone risk curves."""
    out = np.ones(len(scores))
    for i, z in enumerate(scores):
        if math.isfinite(z) and z > 0.0:
            t = math.log2(z)
            l = np.searchsorted(knots[:, 0], t)
            if l <= 0:
                out[i] = knots[0, 1]
            elif l >= len(knots):
                out[i] = knots[-1, 1]
            else:
                a = (t - knots[l - 1, 0]) / (knots[l, 0] - knots[l - 1, 0])
                out[i] = math.exp(a * math.log(knots[l, 1]) + (1 - a) * math.log(knots[l - 1, 1]))
    return out


@kernel(overloads=OVERLOADS["graph_release.loops"], cache=True, nogil=True)
def loops(edges):
    """Simultaneous directed-cycle exclusion. In a pass no row depends on traversal order."""
    n = len(edges)
    blocked = np.zeros(n, np.bool_)
    if n == 0:
        return blocked
    # Iterative Tarjan SCC in O(N) (out-degree <= 2): a vertex lies on a directed cycle
    # iff it belongs to an SCC of size >= 2 or carries a self-loop.
    index = np.full(n, -1, np.int32)
    low = np.empty(n, np.int32)
    on_stack = np.zeros(n, np.bool_)
    tarjan = np.empty(n, np.int32)
    call_v = np.empty(n, np.int32)
    call_k = np.empty(n, np.int8)
    t_top = 0
    next_idx = 0
    for start in range(n):
        if index[start] >= 0:
            continue
        if edges[start, 0] < 0 and edges[start, 1] < 0:
            index[start] = next_idx
            next_idx += 1
            continue
        index[start] = next_idx
        low[start] = next_idx
        next_idx += 1
        tarjan[t_top] = start
        t_top += 1
        on_stack[start] = True
        call_v[0] = start
        call_k[0] = 0
        sp = 1
        while sp > 0:
            v = call_v[sp - 1]
            k = call_k[sp - 1]
            if k < 2:
                call_k[sp - 1] = k + 1
                w = edges[v, k]
                if w < 0:
                    continue
                if w == v:
                    blocked[v] = True
                if index[w] < 0:
                    index[w] = next_idx
                    low[w] = next_idx
                    next_idx += 1
                    tarjan[t_top] = w
                    t_top += 1
                    on_stack[w] = True
                    call_v[sp] = w
                    call_k[sp] = 0
                    sp += 1
                elif on_stack[w] and index[w] < low[v]:
                    low[v] = index[w]
            else:
                sp -= 1
                if sp > 0:
                    parent = call_v[sp - 1]
                    if low[v] < low[parent]:
                        low[parent] = low[v]
                if low[v] == index[v]:
                    size = 0
                    while True:
                        t_top -= 1
                        u = tarjan[t_top]
                        on_stack[u] = False
                        size += 1
                        if u == v:
                            break
                    if size > 1:
                        for pos in range(t_top, t_top + size):
                            blocked[tarjan[pos]] = True
    return blocked


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _pair_weight(x, p, i):
    if p[i, 0] < 0:
        return 0.0
    return (
        math.exp(-30.0 * x[i, X_PAIR_ERROR])
        * (-math.expm1(-40.0 * x[i, X_PAIR_GAP]))
        * (-math.expm1(-60.0 * x[i, X_PAIR_REVERSE]))
    )


@kernel(overloads=OVERLOADS["graph_release.paths"], cache=True, nogil=True)
def paths(x, p):
    """Partial sampling as evidence when both donors' own parents need not be sampled."""
    # Treat a convincing dyad as evidence for a preceding generation,
    # including the many samples where no trio can be reconstructed.
    n = len(x)
    pair = np.zeros(n)
    single = np.zeros(n)
    offspring = np.zeros(n)
    solitary = np.zeros(n)
    for i in range(n):
        u = x[i]
        pair[i] = _pair_weight(x, p, i)
        if u[X_SINGLE_DONOR] >= 0:
            edge = math.exp(-55.0 * u[X_SINGLE_ERROR]) * (-math.expm1(-8.0 * u[X_SINGLE_COVERAGE]))
            orientation = 1.0 / (
                1.0 + math.exp(min(700.0, 1.25 - u[X_SINGLE_CHANGE_DIFF] - u[X_SINGLE_EXCHANGE_DIFF]))
            )
            single[i] = edge * orientation * (-math.expm1(-6.0 * max(0.0, u[X_SINGLE_SCORE] - u[X_SINGLE_RUNNER])))
    for i in range(n):
        a = int(x[i, X_SINGLE_DONOR])
        if a >= 0:
            solitary[a] += single[i] * (1.0 - pair[i])
        if p[i, 0] >= 0:
            offspring[p[i, 0]] += pair[i]
            offspring[p[i, 1]] += pair[i]
    w = pair + single * (1.0 - pair)
    depth = w.copy()
    for _level in range(3):
        old = depth.copy()
        for i in range(n):
            a = int(x[i, X_SINGLE_DONOR])
            depth[i] = w[i]
            if p[i, 0] >= 0:
                depth[i] += 0.5 * pair[i] * (old[p[i, 0]] + old[p[i, 1]])
            if a >= 0:
                depth[i] += (1.0 - pair[i]) * single[i] * old[a]
    return pair, single, depth, offspring, solitary


@kernel(overloads=OVERLOADS["graph_release.exposure_from_tables"], cache=True, nogil=True, parallel=True)
def exposure_from_tables(x, p, d, b, path_stats, err_rates, sigs):
    """Streaming competition exposure from precomputed shared tables."""
    w, s, depth, _, _ = path_stats
    n = len(x)
    gap = 0.0
    wsum = 0.0
    for i in range(n):
        wsum += w[i]
        a, c = p[i]
        if a >= 0:
            gap += w[i] * abs(depth[a] - depth[c])
    gap /= 0.001 + wsum
    row_sums = np.zeros(n)
    if b > 0:
        for i in prange(n):
            pi0 = p[i, 0]
            pi1 = p[i, 1]
            xi = int(x[i, X_SINGLE_DONOR])
            wi = w[i]
            si = s[i]
            acc = 0.0
            for j in range(n):
                v = d[i, j, D_KNOWN]
                if v == 0:
                    continue
                mij = math.exp(-35.0 * d[i, j, D_INCOMPATIBLE] / v) * v / b
                if pi0 >= 0:
                    if j == pi0:
                        mij *= 1.0 - wi
                        if i == j:
                            mij *= 1.0 - wi
                    if j == pi1:
                        mij *= 1.0 - wi
                        if i == j:
                            mij *= 1.0 - wi
                if xi >= 0 and j == xi:
                    mij *= 1.0 - si
                    if i == j:
                        mij *= 1.0 - si
                if i != j:
                    pj0 = p[j, 0]
                    if pj0 >= 0:
                        if i == pj0:
                            mij *= 1.0 - w[j]
                        if i == p[j, 1]:
                            mij *= 1.0 - w[j]
                    if int(x[j, X_SINGLE_DONOR]) == i:
                        mij *= 1.0 - s[j]
                acc += mij
            row_sums[i] = acc
    residual = 0.0
    for i in range(n):
        residual += row_sums[i]
    residual /= max(1, n * (n - 1))
    obs = 0
    rare_sum = 0.0
    sharing_sum = 0.0
    for i in range(n):
        if err_rates[i, ER_COVERAGE] > 0.0:
            obs += 1
            rare_sum += err_rates[i, ER_PRIVATE]
            sharing_sum += sigs[i, 3]
    if obs > 0:
        rare = rare_sum / obs
        sharing = sharing_sum / obs
    else:
        rare = np.sum(err_rates[:, ER_PRIVATE]) / max(1, n)
        sharing = np.sum(sigs[:, 3]) / max(1, n)
    return rare, gap * residual, sharing, depth


@kernel(overloads=OVERLOADS["graph_release.context"], cache=True, nogil=True)
def context(x, p, flat, amb, features, path_stats):
    pair, single, depth, _, _ = path_stats
    fraction = np.mean((1.0 - pair) * single) if len(x) > 0 else 0.0
    partial = -math.expm1(-((fraction / 0.21) ** 2))
    flat_eff = FLAT_REFERENCE_SAMPLES * np.mean(flat) if len(flat) > 0 else 0.0
    attenuation = math.exp(-1.6 * flat_eff)
    s = np.zeros(len(x))
    for c in range(len(x)):
        i, j = p[c]
        if i < 0:
            continue
        distance = abs(depth[i] - depth[j])
        opportunity = 1.0 / (1.0 + (4.8 / max(1.0e-10, x[c, X_OPPORTUNITY])) ** 4)
        discount_c = (
            attenuation * math.exp(-2.0 * amb[c, 6] - 35.0 * x[c, X_PAIR_ERROR]) / (1.0 + (distance / 0.45) ** 2)
        )
        s[c] = (
            5.0
            * math.sqrt(features[c, 1] / 500.0)
            * partial
            * opportunity
            * discount_c
            * (1.0 - 1.5 * math.expm1(-2.0 * min(depth[i], depth[j])))
        )
    return s


@kernel(overloads=OVERLOADS["graph_release.ancestry_paths"], cache=True, nogil=True)
def ancestry_paths(x, p):
    # A truncated expected number of preceding supported transmissions.
    w = np.zeros(len(p))
    for i in range(len(p)):
        w[i] = _pair_weight(x, p, i)
    y = w.copy()
    # Three preceding levels give increasing, bounded support even in a cyclic proposal graph.
    for _level in range(3):
        z = y.copy()
        for c in range(len(p)):
            i, j = p[c]
            if i >= 0:
                y[c] = w[c] * (1.0 + 0.5 * (z[i] + z[j]))
    return y


@kernel(overloads=OVERLOADS["graph_release.threat"], cache=True, nogil=True)
def threat(x, p, d, f, b):
    """Observable competing family paths, including when no static samples are visible."""
    n = len(p)
    depth = ancestry_paths(x, p)
    flat_eff = FLAT_REFERENCE_SAMPLES * np.mean(f) if len(f) > 0 else 0.0
    out = np.zeros((n, 8))
    share = np.zeros((n, n))
    unresolved = np.ones(n)
    for k in range(n):
        unresolved[k] -= _pair_weight(x, p, k)
        for j in range(n):
            v = d[k, j, D_KNOWN]
            if v:
                share[k, j] = math.exp(-40.0 * d[k, j, D_INCOMPATIBLE] / v) * v / max(1, b)
    for c in range(n):
        i, j = p[c]
        if i < 0:
            continue
        out[c, 0] = -math.expm1(-0.25 * flat_eff * flat_eff)
        out[c, 1] = abs(depth[i] - depth[j])
        out[c, 2] = x[c, X_PAIR_REPEAT]
        out[c, 3] = max(
            f[i] * d[c, i, D_INCOMPATIBLE] / max(1, d[c, i, D_KNOWN]),
            f[j] * d[c, j, D_INCOMPATIBLE] / max(1, d[c, j, D_KNOWN]),
        )
        out[c, 4] = x[c, X_OPPORTUNITY] / max(x[c, X_PAIR_COVERAGE], 1.0e-12)
        out[c, 5] = min(depth[i], depth[j])
        out[c, 7] = min(d[c, i, D_FORCED_EXCHANGES], d[c, j, D_FORCED_EXCHANGES])
        peer = 0.0
        for k in range(n):
            if k != c and k != i and k != j:
                cand = min(share[i, k], share[j, k]) * unresolved[k]
                if cand > peer:
                    peer = cand
        out[c, 6] = peer
    return out


@kernel(overloads=OVERLOADS["graph_release.discount"], cache=True, nogil=True)
def discount(v):
    view, g, rep, static, opp, depth, peer, exchanges = v
    ancestor = view * (0.4 - math.expm1(-3.0 * g))
    # Adjacent generations may masquerade as a pair, especially when
    # an earlier path cannot be reconstructed for one of the donors.
    missing = math.exp(-3.0 * depth)
    gap = 2.6 * g**4 / (0.48**4 + g**4) / (1.0 + (opp / 11.0) ** 4)
    short = 1.0 / (1.0 + (opp / 3.6) ** 4)
    other = -1.5 * math.expm1(-3.0 * peer**2)
    loss = max(ancestor, missing * gap) + missing * (short + other)
    evidence_v = 1.0 - 0.4 * math.expm1(-2.0 * depth) * math.exp(-g)
    return evidence_v * math.exp(-loss * math.exp(-0.8 * rep) - 210.0 * static - 0.5 * view * math.exp(-exchanges))


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _inflate_partial_risk(base_risk, conflict, hidden, related, same):
    """Apply withhold's direct-evidence risk inflation to a KIND_PARTIAL assertion."""
    load = (same + related) * math.exp(-COMPLEMENT_WEIGHT * conflict)
    load += MARGINAL_LOAD * hidden * math.exp(-EXCLUSION_WEIGHT * conflict)
    return min(1.0, base_risk * math.exp(min(40.0, load)))


@kernel(overloads=OVERLOADS["graph_release.withhold"], cache=True, nogil=True)
def withhold(x, p, co, kind, edges, risk, budget, exposures):
    """Allowance for cryptic competing relationships across a sampled family."""
    private, unexplained, sharing, depth = exposures
    atypical = (private / PRIVATE_SCALE) ** 4
    hidden = atypical / (1.0 + atypical)
    related = (unexplained / GENERATION_SCALE) ** 4
    same = (sharing / SHARING_SCALE) ** 6
    blocked = np.zeros(len(x), np.bool_)
    for i in range(len(x)):
        # Multiple independently supported offspring of the *same couple*
        # protect that pair. A marginal has no analogous joint corroboration.
        a, b = p[i]
        if a >= 0:
            uneven = -math.expm1(-(((depth[a] - depth[b]) / DEPTH_SCALE) ** 2))
            limited = 1.0 / (1.0 + (x[i, X_OPPORTUNITY] / OPPORTUNITY_SCALE) ** 4)
            load = (related + PAIR_LOAD * hidden * uneven * limited) * math.exp(-x[i, X_PAIR_REPEAT])
            risk[i, KIND_PAIR] = min(1.0, risk[i, KIND_PAIR] * math.exp(min(40.0, load)))
        # Even if no other candidate can supply the complement, a name
        # requires reliable direct evidence. This term only inflates risk.
        risk[i, KIND_PARTIAL] = _inflate_partial_risk(
            risk[i, KIND_PARTIAL], co[i, CO_RESIDUAL], hidden, related, same
        )
        if (kind[i] == KIND_PAIR or kind[i] == KIND_PARTIAL) and risk[i, kind[i]] > budget:
            blocked[i] = True
    # Withdrawing a named edge also removes the reverse-direction exclusion
    # it supplied. A singleton depended on pair directions, an absence could
    # depend on any released child. No alternative can enter in these passes.
    for i in range(len(x)):
        if blocked[i] and kind[i] == KIND_PAIR:
            for j in edges[i]:
                if j >= 0 and kind[j] == KIND_SINGLE:
                    blocked[j] = True
    for i in range(len(x)):
        if blocked[i]:
            for j in edges[i]:
                if j >= 0 and kind[j] == KIND_ZERO:
                    blocked[j] = True
    for i in range(len(x)):
        if blocked[i]:
            kind[i] = KIND_UNRESOLVED
            edges[i, 0] = -1
            edges[i, 1] = -1


@kernel(overloads=OVERLOADS["graph_release._evaluate_core"], cache=True, nogil=True)
def _evaluate_core(x, p, d, h, b, f, r, co, raw, ends, curve, model, lp):
    base, trees, intercept, boost = model
    n = len(p)
    features = pair_evidence(x, p, d, h, b, f, r, base, trees)
    rank2 = np.zeros(n)
    amb = threat(x, p, d, f, b)
    for c in range(n):
        g, learned, flat, reuse, _ = features[c]
        exposure = (reuse / REUSE_SCALE) ** 4
        rank2[c] = (
            max(g * (1.0 + exposure * (1.0 + FLAT_REUSE_WEIGHT * flat)), math.sqrt(learned / 500.0))
            / (1.0 + FLAT_REUSE_WEIGHT * exposure * flat)
            * discount(amb[c])
        )
    # Two hypotheses for observing a candidate pair, with and without
    # visible earlier sources. Calibrate only the final competing score.
    alternate = np.maximum(context(x, p, f, amb, features, lp), whole_score(x, p, f, amb, features, lp))
    mass, _, depth, offspring, _ = lp
    total = FLAT_REFERENCE_SAMPLES * np.mean(f) if len(f) > 0 else 0.0
    for c in range(n):
        i, j = p[c]
        if i < 0:
            continue
        # Substitution by a more distant relative is particularly difficult
        # to rule out for donors with inconsistent ancestral paths.
        discrepancy = (depth[i] - depth[j]) ** 2 / (1.0 + 10.0 * min(depth[i], depth[j]))
        short = 1.0 / (1.0 + (x[c, X_OPPORTUNITY] / 8.0) ** 6)
        loss = (
            short
            * (18.0 * x[c, X_PAIR_ERROR] + 2.0 * discrepancy + 0.65 * total)
            * math.exp(-0.5 * x[c, X_PAIR_REPEAT])
            / (1.0 + total**2)
        )
        ordinary = rank2[c] * math.exp(-loss)
        support = max(0.0, min(offspring[i], offspring[j]) - mass[c])
        distinct = -math.expm1(-18.0 * x[c, X_COPARENT_CONFLICT])
        contrast = 1.5 * distinct * math.exp(-16.0 * x[c, X_PAIR_ERROR] - 17.0 * discrepancy)
        contrast /= (1.0 + (total / 0.085) ** 2) * (1.0 + (support / 5.0) ** 2)
        corroborated = max(rank2[c], alternate[c]) * contrast
        rank2[c] = max(ordinary, corroborated) * math.exp(-0.75 * amb[c, 0] * math.exp(-0.25 * amb[c, 2]))
    risk = estimate(rank2, curve)
    edges = p.copy()
    for c in range(n):
        if risk[c] > RELEASE_ERROR:
            edges[c, :] = -1
    blocked = loops(edges)
    for c in range(n):
        if blocked[c]:
            edges[c, :] = -1
    z = evidence0(x, d, b, h, edges)
    v, mask = _nonpair_core(x, p, d, h, b, f, r, co, edges, blocked, features[:, 0], z)
    aux = odds(v, mask, intercept, boost)
    scores = np.zeros((n, 3))
    scores[:, 0] = rank2
    tr = np.zeros((n, 28))
    for c in range(n):
        if blocked[c] or edges[c, 0] >= 0:
            continue
        low, coverage, noise = z[c, :3]
        support = math.sqrt(max(0.0, coverage)) * (-math.expm1(-40.0 * low)) * math.exp(-90.0 * noise)
        scores[c, 1] = max(rank0(z[c]), 0.001 * aux[c, 0] * support)
        if mask[c, 1]:
            scores[c, 2] = v[c, 35] * math.sqrt(min(1.0, aux[c, 1] / 100.0))
            if scores[c, 2] > 0:
                tr[c] = metrics(x, d, raw, ends, c, int(x[c, X_SINGLE_DONOR]))
    return scores, edges, tr, amb, aux


@kernel(overloads=OVERLOADS["graph_release.evaluate"], cache=True, nogil=True)
def evaluate(x, p, d, h, b, f, r, co, raw, ends, curve, model):
    """Skip-generation competition plus inherited-switch support for a named single."""
    return _evaluate_core(x, p, d, h, b, f, r, co, raw, ends, curve, model, paths(x, p))


@kernel(overloads=OVERLOADS["graph_release._descriptors_cached"], cache=True, nogil=True, parallel=True)
def _descriptors_cached(x, p, d, h, b, f, R, r, ends, co, s, e, path_stats, tr, has_tr, cached_spread):
    """Parallel partial-link feature builder reusing precomputed paths, metrics and spread."""
    n = len(p)
    pair, single, depth, off, solo = path_stats
    w = np.zeros((n, 77))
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
        # free_reverse (tr[9]), pair_coverage, single_coverage, single_changes are zero-split in edge.npz (A26-13).
        if has_tr[ci]:
            for k in range(9):
                v[k] = tr[ci, k]
            for k in range(10, 28):
                v[k - 1] = tr[ci, k]
        else:
            m = metrics(x, d, r, ends, ci, a)
            for k in range(9):
                v[k] = m[k]
            for k in range(10, 28):
                v[k - 1] = m[k]
        v[27] = x[ci, X_PAIR_ERROR]
        v[28] = x[ci, X_PAIR_GAP]
        v[29] = x[ci, X_PAIR_REVERSE]
        v[30] = x[ci, X_PAIR_LONGEST_TRACT]
        v[31] = x[ci, X_PANEL_MASS]
        v[32] = x[ci, X_PANEL_HET]
        v[33] = x[ci, X_PANEL_UNEXPLAINED]
        v[34] = x[ci, X_PANEL_ERROR]
        v[35] = x[ci, X_PAIR_NOVELTY]
        v[36] = x[ci, X_PAIR_EXCHANGE_DIFF]
        v[37] = x[ci, X_OPPORTUNITY]
        v[38] = x[ci, X_COPARENT_CONFLICT]
        v[39] = x[ci, X_COPARENT_VOTE]
        c40 = max(0.0, x[ci, X_PAIR_FAMILY_VOTES])
        v[40] = c40 / (c40 + CORROB_SCALE)
        v[41] = x[ci, X_PAIR_MIN_NOVELTY]
        v[42] = x[ci, X_PANEL_MEAN_NOVELTY]
        v[43] = x[ci, X_SINGLE_ERROR]
        v[44] = x[ci, X_SINGLE_TRACT]
        v[45] = x[ci, X_SINGLE_IDENTICAL]
        v[46] = x[ci, X_SINGLE_EXPOSED]
        v[47] = x[ci, X_SINGLE_EXCHANGES]
        v[48] = x[ci, X_SINGLE_REV_EXCHANGES]
        v[49] = x[ci, X_SINGLE_CHANGE_DIFF]
        v[50] = x[ci, X_SINGLE_CHANGE_RATIO]
        c51 = max(0.0, x[ci, X_SINGLE_FAMILY_VOTES])
        v[51] = c51 / (c51 + CORROB_SCALE)
        v[52] = x[ci, X_SINGLE_SCORE]
        v[53] = x[ci, X_SINGLE_RUNNER]
        v[54] = x[ci, X_SINGLE_REVERSE_SCORE]
        v[55] = x[ci, X_SINGLE_EXCHANGE_DIFF]
        v[56] = h / (h + H_SCALE)
        v[57] = f[ci]
        v[58] = f[a]
        v[59] = R[a]
        v[60] = maxf
        v[61] = pair[a]
        v[62] = single[a]
        v[63] = pair[ci]
        v[64] = single[ci]
        v[65] = depth[a]
        v[66] = depth[ci]
        c67 = max(0.0, off[a])
        v[67] = c67 / (c67 + CORROB_SCALE)
        c68 = max(0.0, solo[a])
        v[68] = c68 / (c68 + CORROB_SCALE)
        v[69] = avg
        v[70] = co[ci, CO_RESIDUAL]
        v[71] = co[ci, CO_CALLABLE]
        v[72] = s[ci, 0]
        v[73] = s[ci, 1]
        v[74] = s[ci, 2]
        v[75] = 1.0 if (a == p[ci, 0] or a == p[ci, 1] or x[ci, X_SINGLE_IN_BEST_PAIR] > 0.0) else 0.0
        sp = cached_spread[ci] if cached_spread[ci] >= 0 else spread(r, ends, ci, a, e)
        v[76] = sp / denom_b
    return w, avail


@kernel(overloads=OVERLOADS["graph_release._linkscore_core"], cache=True, nogil=True)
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
        opp = 2.0 * math.log(0.02 - math.expm1(-q[37] / 4.0))
        # A plausible exact singleton helps orient the dyad even
        # when exclusion of the second donor is still uncertain.
        direction = -2.0 * math.expm1(-q[74] / 0.05)
        # A compatible second candidate can be the real parent of a
        # child whose apparent donor is a more distant ancestor.
        rival = math.exp(-3.0 * q[65] - q[70] / 0.025)
        recurrence = -math.expm1(-(((children[a] + solo[a]) / 2.0) ** 2))
        mixed = -math.expm1(-((q[69] / 0.17) ** 2))
        usable = math.exp(-60.0 * q[43]) / (1.0 + (q[60] / 0.08) ** 2)
        evidence_v = visibility * (3.0 + 2.0 * recurrence * usable * diffuse * mixed)
        out[c] = np.exp2(val + obs + opp - 3.0 * q[60] - 120.0 * q[43] + direction - rival + evidence_v - 5.0)
    return out


@kernel(overloads=OVERLOADS["graph_release._assemble_core"], cache=True, nogil=True)
def _assemble_core(
    x,
    p,
    d,
    h,
    b,
    f,
    r,
    co,
    raw,
    ends,
    kind,
    edges,
    scores,
    risk,
    curves,
    extras,
    lp,
    er,
    sig,
    tr,
    has_tr,
    cached_spread,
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
    rank0_dir = _absence_core(d, raw, ends, edges, b2, t2, er)
    v = _describe_core(d, sig, h, raw.shape[1])
    direct = np.zeros(len(x))
    sib = np.zeros(len(x))
    for c in range(len(x)):
        if edges[c, 0] >= 0:
            continue
        if rank0_dir[c] > -100.0:
            direct[c] = np.exp2(rank0_dir[c] - 3.0)
        if v[c, 91] > 0 and v[c, 67] > 0:
            strength = predict_one(v[c, :91], b3, t3)
            evidence_v = -math.expm1(-v[c, 67] / 0.008)
            sib[c] = np.exp2(strength - 5.0) * evidence_v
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
        if pooled[c] > 0.0:
            risk[c, KIND_ZERO] = max(selected[c], min(risk[c, KIND_ZERO], qd[c], qs[c]))
        if kind[c] == KIND_ZERO:
            kind[c] = KIND_UNRESOLVED
        if risk[c, KIND_ZERO] <= RELEASE_ERROR and pooled[c] > 0.0:
            kind[c] = KIND_ZERO
    return direct, sib, link


@kernel(overloads=OVERLOADS["graph_release._single_scores"], cache=True, nogil=True, parallel=True)
def _single_scores(a, base, trees, raw, ends, x, h, b, edges):
    n = len(x)
    out = np.zeros(n)
    cached_spread = np.full(n, -1, np.int64)
    for c in prange(n):
        ci = np.int64(c)
        rep, value = evidence(a[ci], h, base, trees)
        if rep > 0.0:
            rival = spread(raw, ends, ci, int(x[ci, X_SINGLE_DONOR]), edges)
            cached_spread[ci] = rival
            out[ci] = combine(rep, value, rival, b, h, a[ci])
    return out, cached_spread


@kernel(overloads=OVERLOADS["graph_release._assessment_core"], cache=True, nogil=True)
def _assessment_core(x, p, d, h, b, f, r, co, raw, ends, curves, model, lp, er, sig, exp):
    old, base, trees, extras = model
    scores, edges, tr, amb, aux = _evaluate_core(x, p, d, h, b, f, r, co, raw, ends, curves[0], old, lp)
    has_tr = scores[:, 2] > 0.0
    a = predictors(x, scores, tr, co, h, aux)
    single_s, cached_spread = _single_scores(a, base, trees, raw, ends, x, h, b, edges)
    scores[:, 2] = single_s
    full = np.zeros((len(p), 4))
    full[:, :3] = scores
    scores = full
    kind = np.full(len(p), KIND_UNRESOLVED, np.int32)
    risk = np.ones_like(scores)
    for k in range(3):
        risk[:, k] = estimate(scores[:, k], curves[k])
    for c in range(len(p)):
        if edges[c, 0] >= 0:
            kind[c] = KIND_PAIR
        elif risk[c, KIND_PAIR] > RELEASE_ERROR:
            zero = risk[c, KIND_ZERO] <= RELEASE_ERROR
            one = risk[c, KIND_SINGLE] <= RELEASE_ERROR
            if zero and not one:
                kind[c] = KIND_ZERO
            if one and not zero:
                kind[c] = KIND_SINGLE
                edges[c, 0] = int(x[c, X_SINGLE_DONOR])
    bad = loops(edges)
    for c in range(len(p)):
        if kind[c] == KIND_SINGLE and bad[c]:
            edges[c, 0] = -1
            kind[c] = KIND_UNRESOLVED
    for j in range(len(p)):
        if kind[j] == KIND_SINGLE and edges[j, 0] >= 0:
            cached_spread[edges[j, 0]] = -1
    original = scores[:, 1].copy()
    details = _assemble_core(
        x,
        p,
        d,
        h,
        b,
        f,
        r,
        co,
        raw,
        ends,
        kind,
        edges,
        scores,
        risk,
        curves,
        extras,
        lp,
        er,
        sig,
        tr,
        has_tr,
        cached_spread,
    )
    pre_kind = kind.copy()
    pre_edges = edges.copy()
    account_for_noise(x, scores, kind, edges, risk, RELEASE_ERROR)
    withhold(x, p, co, kind, edges, risk, RELEASE_ERROR, exp)
    # A26-06b: if account_for_noise or withhold withdrew any KIND_PAIR/KIND_SINGLE child whose
    # parent holds KIND_PARTIAL, re-evaluate only those affected KIND_PARTIAL parents under the
    # updated complement_spread (0 overhead when none are affected) and withdraw only if risk
    # exceeds RELEASE_ERROR, cascading to any KIND_ZERO parent of a withdrawn KIND_PARTIAL.
    n = len(p)
    affected = np.zeros(n, np.bool_)
    any_affected = False
    for i in range(n):
        if (pre_kind[i] == KIND_PAIR or pre_kind[i] == KIND_SINGLE) and kind[i] == KIND_UNRESOLVED:
            for slot in range(2):
                j = pre_edges[i, slot]
                if j >= 0 and kind[j] == KIND_PARTIAL:
                    affected[j] = True
                    any_affected = True
    if any_affected:
        edges_for_ls = edges.copy()
        for ci in range(n):
            if kind[ci] == KIND_PARTIAL:
                edges_for_ls[ci, 0] = -1
                edges_for_ls[ci, 1] = -1
        scores_for_ls = scores.copy()
        scores_for_ls[:, KIND_ZERO] = original
        # Only affected KIND_PARTIAL parents are read from new_link below; leave unaffected
        # entries at 0 (and mark has_tr_ls True) so _descriptors_cached skips spread() and
        # metrics() for them instead of recomputing all N samples.
        cs_none = np.zeros(n, np.int64)
        has_tr_ls = has_tr.copy()
        for ci in range(n):
            if affected[ci]:
                cs_none[ci] = -1
            else:
                has_tr_ls[ci] = True
        b1, t1, _b2, _t2, _b3, _t3 = extras
        new_link = _linkscore_core(
            x, p, d, h, b, f, r, raw, ends, co, scores_for_ls, edges_for_ls, b1, t1, lp, er, tr, has_tr_ls, cs_none
        )
        new_r_part = estimate(new_link, curves[3])
        private, unexplained, sharing, _depth = exp
        atypical = (private / PRIVATE_SCALE) ** 4
        hidden = atypical / (1.0 + atypical)
        related = (unexplained / GENERATION_SCALE) ** 4
        same = (sharing / SHARING_SCALE) ** 6
        link_out = details[2]
        for j in range(n):
            if not affected[j]:
                continue
            r_upd = _inflate_partial_risk(new_r_part[j], co[j, CO_RESIDUAL], hidden, related, same)
            risk[j, KIND_PARTIAL] = r_upd
            scores[j, KIND_PARTIAL] = new_link[j]
            link_out[j] = new_link[j]
            if r_upd > RELEASE_ERROR:
                gp = edges[j, 0]
                edges[j, 0] = -1
                edges[j, 1] = -1
                kind[j] = KIND_UNRESOLVED
                if gp >= 0 and kind[gp] == KIND_ZERO:
                    kind[gp] = KIND_UNRESOLVED
    return kind, edges, scores, risk, amb, original, details


def assessment(x, p, d, h, b, f, r, co, raw, ends, curves, model, shared=None):
    """Evaluate and assemble calibrated pedigree assertions (Python wrapper delegating to cached 1-overload kernels)."""
    if shared is None:
        lp = paths(x, p)
        with bounded_team(max(1, len(x))):
            er = error_rates(raw, ends)
        with bounded_team(max(1, min(16, max(1, int(b) // 16)))):
            sig = signatures(raw)
        exp = exposure_from_tables(x, p, d, b, lp, er, sig)
    else:
        lp, er, sig, exp = shared
    return _assessment_core(x, p, d, h, b, f, r, co, raw, ends, curves, model, lp, er, sig, exp)


def decide(x, p, d, h, b, f, r, co, raw, ends, curves, model, shared=None):
    """Single shared risk for the complete sampled-parent statement, calibrated on inheritance simulations."""
    kind, edges, scores, risk, amb, _original, _details = assessment(
        x, p, d, h, b, f, r, co, raw, ends, curves, model, shared
    )
    return kind, edges, scores, risk, amb
