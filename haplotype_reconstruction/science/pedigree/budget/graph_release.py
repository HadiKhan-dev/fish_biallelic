"""Lineage paths, skip-generation threats, risk curves, post-graph assembly, competition withholding, and release."""

import math

import numpy as np
from numba import prange

from ....core.kernels import bounded_team, kernel
from ...shared.parameters import RELEASE_ERROR as RELEASE_ERROR
from ..kernels.budget import OVERLOADS
from .cluster import _describe_core, signatures
from .directional import _absence_core, error_rates
from .nonpair_scoring import _evidence_scaled, _nonpair_core, combine, evidence0, odds, predictors, rank0
from .pair_scoring import _spread_soft, pair_evidence
from .preprocessing import _gbdt_eval_scaled, _gbdt_inv_scales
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
from .preprocessing import (
    NAME_CONFLICT_WEIGHT,
    NOISE_WEIGHT,
    PANEL_MASS_SCALE,
    PEER_ERROR_SCALE,
    SINGLETON_SUPPORT_SCALE,
)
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


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _risk_to_edge_prob(r):
    """C1-smooth child-exclusion probability: 1.0 for r <= RELEASE_ERROR, Gaussian tail above (D09-03)."""
    if r <= RELEASE_ERROR:
        return 1.0
    if r >= 1.0:
        return 0.0
    u = (r - RELEASE_ERROR) / (3.0 * RELEASE_ERROR)
    if u >= 8.0:
        return 0.0
    return math.exp(-(u * u))


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _break_cycles(edges, edge_risk, removable):
    """Iteratively break weakest-margin (highest-risk) cycle edges symmetrically until acyclic (D09-04)."""
    n = len(edges)
    broken = np.zeros(n, np.bool_)
    while True:
        cyc = loops(edges)
        max_r = -1.0
        any_rem = False
        for c in range(n):
            if cyc[c] and removable[c] and (edges[c, 0] >= 0 or edges[c, 1] >= 0):
                any_rem = True
                if edge_risk[c] > max_r:
                    max_r = edge_risk[c]
        if not any_rem:
            break
        thresh = max_r - 1.0e-12 * max(1.0, abs(max_r))
        for c in range(n):
            if cyc[c] and removable[c] and (edges[c, 0] >= 0 or edges[c, 1] >= 0) and edge_risk[c] >= thresh:
                edges[c, 0] = -1
                edges[c, 1] = -1
                broken[c] = True
    return broken


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _is_descendant(edges, anc, node):
    """Return True iff ``node`` has a directed path to ``anc`` in ``edges`` (i.e. node is a descendant of anc)."""
    if node < 0 or anc < 0 or node == anc:
        return False
    n = len(edges)
    visited = np.zeros(n, np.bool_)
    stack = np.empty(n, np.int32)
    stack[0] = np.int32(node)
    visited[node] = True
    sp = 1
    while sp > 0:
        sp -= 1
        u = stack[sp]
        for slot in range(2):
            par = edges[u, slot]
            if par < 0:
                continue
            if par == anc:
                return True
            if not visited[par]:
                visited[par] = True
                stack[sp] = par
                sp += 1
    return False


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _incompatible_pair_risk(donor, first, second, risk):
    """Only an exact pair omitting the partial's named parent contradicts that assertion.

    Applied in either direction. A singleton always names this same donor, so it
    too agrees with the partial. Absence contradicts every named parent.
    """
    if donor < 0 or donor == first or donor == second:
        return 1.0
    return risk


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _competing_risk(r_win, r_alt):
    """Coherent multi-hypothesis competition error for r_win against mutually exclusive rival r_alt."""
    if r_win >= 1.0:
        return 1.0
    if r_alt >= 1.0:
        return r_win
    denom = r_win + r_alt
    if denom <= 0.0:
        return 1.0
    scaled = r_alt / (2.0 * RELEASE_ERROR)
    s2 = scaled * scaled
    rival_mass = 1.0 / (1.0 + s2 * s2)
    return min(1.0, r_win + (r_win / denom) * rival_mass)


@kernel(overloads=OVERLOADS["graph_release.estimate"], cache=True, nogil=True)
def estimate(scores, knots):
    """Evaluate already fitted monotone risk curves with smooth extrapolation to 1.0 as z -> 0+."""
    out = np.ones(len(scores))
    if len(knots) == 0:
        return out
    t0 = knots[0, 0]
    r0 = knots[0, 1]
    ln2 = math.log(2.0)
    for i, z in enumerate(scores):
        if math.isfinite(z) and z > 0.0:
            t = math.log2(z)
            if t <= t0:
                dt = t - t0
                ratio = math.exp(dt * ln2) if dt > -1000.0 else 0.0
                out[i] = 1.0 - (1.0 - r0) * ratio
            else:
                l = np.searchsorted(knots[:, 0], t)
                if l >= len(knots):
                    out[i] = knots[-1, 1]
                else:
                    a = (t - knots[l - 1, 0]) / (knots[l, 0] - knots[l - 1, 0])
                    y0 = knots[l - 1, 1]
                    y1 = knots[l, 1]
                    if y0 > 0.0 and y1 > 0.0:
                        out[i] = math.exp(a * math.log(y1) + (1.0 - a) * math.log(y0))
                    else:
                        out[i] = a * y1 + (1.0 - a) * y0
    return out


@kernel(overloads=OVERLOADS["graph_release._raw_zero_risks"], cache=True, nogil=True)
def _raw_zero_risks(scores, risk, knots):
    """Recover the pooled absence risk before competition, for use as a rival.

    _assemble_core reports a risk that already includes competing claims.
    Using that higher risk against those same claims would discount absence
    twice. The score stores the best individual odds in units of 1000.
    """
    out = estimate(scores[:, KIND_ZERO], knots)
    for j in range(len(scores)):
        pooled = scores[j, KIND_ZERO]
        reported = risk[j, KIND_ZERO]
        if pooled > 0.0:
            floor = 1.0 / (1.0 + 1000.0 * pooled)
            out[j] = min(reported, max(out[j], floor))
        else:
            out[j] = reported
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
    cov_sum = 0.0
    rare_sum = 0.0
    sharing_sum = 0.0
    for i in range(n):
        wi = err_rates[i, ER_COVERAGE]
        if wi > 0.0:
            cov_sum += wi
            rare_sum += wi * err_rates[i, ER_PRIVATE]
            sharing_sum += wi * sigs[i, 3]
    if cov_sum > 0.0:
        rare = rare_sum / cov_sum
        sharing = sharing_sum / cov_sum
    else:
        rare = 0.0
        sharing = 0.0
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
        gap_att = -math.expm1(-400.0 * max(0.0, x[c, X_PAIR_GAP]))
        s[c] = (
            5.0
            * math.sqrt(features[c, 1] / 500.0)
            * gap_att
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
        gap_att = -math.expm1(-400.0 * max(0.0, x[c, X_PAIR_GAP]))
        rank2[c] = (
            max(g * (1.0 + exposure * (1.0 + FLAT_REUSE_WEIGHT * flat)), math.sqrt(learned / 500.0) * gap_att)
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
    removable_pair = np.zeros(n, np.bool_)
    for c in range(n):
        if risk[c] > RELEASE_ERROR:
            edges[c, :] = -1
        elif edges[c, 0] >= 0:
            removable_pair[c] = True
    broken_pair = _break_cycles(edges, risk, removable_pair)
    for c in range(n):
        if broken_pair[c]:
            edges[c, :] = -1
            if _is_descendant(edges, c, p[c, 0]) or _is_descendant(edges, c, p[c, 1]):
                rank2[c] = 0.0
    # Build continuous Stage-1 child-exclusion matrix p_edge[j, par] (D09-03).
    p_edge = np.zeros((n, n), np.float64)
    for j in range(n):
        if edges[j, 0] >= 0:
            p_edge[j, edges[j, 0]] = 1.0
            if edges[j, 1] >= 0:
                p_edge[j, edges[j, 1]] = 1.0
        elif not broken_pair[j] and p[j, 0] >= 0:
            wj = _risk_to_edge_prob(risk[j])
            if wj > 0.0:
                p0 = p[j, 0]
                p1 = p[j, 1]
                if edges[p0, 0] != j and edges[p0, 1] != j:
                    p_edge[j, p0] = wj
                if p1 >= 0 and edges[p1, 0] != j and edges[p1, 1] != j:
                    p_edge[j, p1] = wj
    no_block = np.zeros(n, np.bool_)
    z = evidence0(x, d, b, h, edges, p_edge)
    v, mask = _nonpair_core(x, p, d, h, b, f, r, co, edges, no_block, features[:, 0], z, p_edge)
    aux = odds(v, mask, intercept, boost)
    scores = np.zeros((n, 3))
    scores[:, 0] = rank2
    tr = np.zeros((n, 28))
    for c in range(n):
        if edges[c, 0] >= 0:
            continue
        low, coverage, noise = z[c, :3]
        cov_gate = -math.expm1(-50.0 * v[c, 62]) if mask[c, 0] else 0.0
        support = math.sqrt(max(0.0, coverage)) * (-math.expm1(-40.0 * low)) * math.exp(-90.0 * noise)
        scores[c, 1] = max(rank0(z[c]), 0.001 * aux[c, 0] * support * cov_gate)
        if mask[c, 1]:
            scores[c, 2] = v[c, 35] * math.sqrt(min(1.0, aux[c, 1] / 100.0)) * cov_gate
            if scores[c, 2] > 0:
                tr[c] = metrics(x, d, raw, ends, c, int(x[c, X_SINGLE_DONOR]))
    return scores, edges, tr, amb, aux


@kernel(overloads=OVERLOADS["graph_release.evaluate"], cache=True, nogil=True)
def evaluate(x, p, d, h, b, f, r, co, raw, ends, curve, model):
    """Skip-generation competition plus inherited-switch support for a named single."""
    return _evaluate_core(x, p, d, h, b, f, r, co, raw, ends, curve, model, paths(x, p))


@kernel(overloads=OVERLOADS["graph_release._descriptors_cached"], cache=True, nogil=True, parallel=True)
def _descriptors_cached(x, p, d, h, b, f, R, r, ends, co, s, e, path_stats, tr, has_tr, cached_spread, p_edge=None):
    """Parallel partial-link feature builder reusing precomputed paths, metrics and spread."""
    n = len(p)
    p_mat = np.empty((0, 0), np.float64) if p_edge is None else p_edge
    use_soft = p_mat.shape[0] > 0
    pair, single, depth, off, solo = path_stats
    w = np.zeros((n, 77))
    avail = np.zeros(n, np.bool_)
    avg = np.mean((1.0 - pair) * single) if n > 0 else 0.0
    maxf = np.max(f) if len(f) > 0 else 0.0
    denom_b = max(1, b)
    for c in prange(n):
        ci = np.int64(c)
        a = int(x[ci, X_SINGLE_DONOR])
        if a < 0 or e[ci, 0] >= 0 or not x[ci, X_SINGLE_SCORE] > x[ci, X_SINGLE_RUNNER]:
            continue
        p_ac = p_mat[a, ci] if use_soft else (1.0 if (e[a, 0] == ci or e[a, 1] == ci) else 0.0)
        if p_ac >= 1.0 - 1.0e-12:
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
        v[75] = 1.0 if (a == p[ci, 0] or a == p[ci, 1]) else x[ci, X_SINGLE_IN_BEST_PAIR]
        sp = float(cached_spread[ci]) if cached_spread[ci] >= 0 else _spread_soft(r, ends, ci, a, e, p_mat)
        v[76] = sp / denom_b
    return w, avail


@kernel(overloads=OVERLOADS["graph_release._linkscore_core"], cache=True, nogil=True)
def _linkscore_core(
    x,
    p,
    d,
    h,
    b,
    f,
    r,
    raw,
    ends,
    co,
    scores,
    edges,
    base,
    trees,
    path_stats,
    err_rates,
    tr,
    has_tr,
    cached_spread,
    p_edge=None,
):
    if p_edge is None:
        v, available = _descriptors_cached(
            x, p, d, h, b, f, r, raw, ends, co, scores, edges, path_stats, tr, has_tr, cached_spread
        )
    else:
        v, available = _descriptors_cached(
            x, p, d, h, b, f, r, raw, ends, co, scores, edges, path_stats, tr, has_tr, cached_spread, p_edge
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
    inv_tau = _gbdt_inv_scales(trees)
    for c in range(len(x)):
        if not available[c]:
            continue
        q = v[c]
        a = int(x[c, X_SINGLE_DONOR])
        # Empirical direct identity odds after discounting limited exposure,
        # flat donor candidates and incompatible observations.
        val = _gbdt_eval_scaled(q, base, trees, inv_tau)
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
        sm_gate = -math.expm1(-200.0 * max(0.0, x[c, X_SINGLE_SCORE] - x[c, X_SINGLE_RUNNER]))
        cal_gate = -math.expm1(-50.0 * max(0.0, co[c, CO_CALLABLE]))
        w_rev = (1.0 - p_edge[a, c]) if p_edge is not None else 1.0
        out[c] = (
            np.exp2(val + obs + opp - 3.0 * q[60] - 120.0 * q[43] + direction - rival + evidence_v - 5.0)
            * sm_gate
            * cal_gate
            * w_rev
        )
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
    p_edge=None,
):
    b1, t1, b2, t2, b3, t3 = extras
    n = len(x)
    # First settle the exact directed graph. A marginal never overwrites
    # a complete call. Iteratively break weakest-margin cycle edges (D09-04).
    if p_edge is None:
        link = _linkscore_core(
            x, p, d, h, b, f, r, raw, ends, co, scores, edges, b1, t1, lp, er, tr, has_tr, cached_spread
        )
    else:
        link = _linkscore_core(
            x, p, d, h, b, f, r, raw, ends, co, scores, edges, b1, t1, lp, er, tr, has_tr, cached_spread, p_edge
        )
    risk[:, KIND_PARTIAL] = estimate(link, curves[3])
    scores[:, KIND_PARTIAL] = link
    rem_part = np.zeros(n, np.bool_)
    blocked = np.zeros(n, np.bool_)
    for c in range(n):
        if kind[c] < 0:
            # A release-eligible exact assertion that is still unresolved was
            # removed to break a cycle. Preserve that directional abstention.
            # A singleton rejected by an incompatible *count* is different:
            # both counts can agree on naming one parent.
            blocked[c] = risk[c, KIND_PAIR] <= RELEASE_ERROR or _competing_risk(
                risk[c, KIND_SINGLE], min(risk[c, KIND_ZERO], risk[c, KIND_PAIR])
            ) <= RELEASE_ERROR
            if blocked[c]:
                continue
            r_part = risk[c, KIND_PARTIAL]
            r_alt = min(risk[c, KIND_ZERO], _incompatible_pair_risk(
                int(x[c, X_SINGLE_DONOR]), p[c, 0], p[c, 1], risk[c, KIND_PAIR]
            ))
            if _competing_risk(r_part, r_alt) <= RELEASE_ERROR:
                kind[c] = KIND_PARTIAL
                edges[c, 0] = int(x[c, X_SINGLE_DONOR])
                rem_part[c] = True
    broken_part = _break_cycles(edges, risk[:, KIND_PARTIAL], rem_part)
    broken_against_desc = np.zeros(n, np.bool_)
    for c in range(n):
        if broken_part[c]:
            edges[c, 0] = -1
            kind[c] = KIND_UNRESOLVED
            a = int(x[c, X_SINGLE_DONOR])
            if a >= 0 and _is_descendant(edges, c, a):
                broken_against_desc[c] = True
                risk[c, KIND_PARTIAL] = 1.0
    # Update soft edge matrix with Stage-3 competed KIND_PARTIAL weights (D09-03 + D09-14) before _absence_core.
    if p_edge is not None:
        for c in range(n):
            if kind[c] == KIND_PARTIAL and edges[c, 0] >= 0:
                p_edge[c, edges[c, 0]] = 1.0
            elif broken_part[c] or blocked[c]:
                a = int(x[c, X_SINGLE_DONOR])
                if a >= 0:
                    p_edge[c, a] = 0.0
            elif kind[c] == KIND_UNRESOLVED:
                a = int(x[c, X_SINGLE_DONOR])
                if a >= 0 and edges[a, 0] != c and edges[a, 1] != c:
                    r_p_comp = _competing_risk(
                        risk[c, KIND_PARTIAL], min(risk[c, KIND_ZERO], _incompatible_pair_risk(
                            a, p[c, 0], p[c, 1], risk[c, KIND_PAIR]
                        ))
                    )
                    wp = _risk_to_edge_prob(r_p_comp) if r_p_comp > RELEASE_ERROR else 0.0
                    if wp > p_edge[c, a]:
                        p_edge[c, a] = wp
        rank0_dir = _absence_core(d, raw, ends, edges, b2, t2, er, p_edge)
    else:
        rank0_dir = _absence_core(d, raw, ends, edges, b2, t2, er)
    v = _describe_core(d, sig, h, raw.shape[1])
    direct = np.zeros(n)
    sib = np.zeros(n)
    dir_floor = math.ldexp(1.0, -103)
    inv_tau_sib = _gbdt_inv_scales(t3)
    for c in range(n):
        if edges[c, 0] >= 0:
            continue
        if rank0_dir[c] > -100.0:
            d_val = np.exp2(rank0_dir[c] - 3.0) - dir_floor
            if d_val > 0.0:
                direct[c] = d_val
        if v[c, 91] > 0.0 and v[c, 67] > 0.0:
            strength = _gbdt_eval_scaled(v[c, :91], b3, t3, inv_tau_sib)
            evidence_v = -math.expm1(-v[c, 67] / 0.008)
            sib[c] = np.exp2(strength - 5.0) * evidence_v * v[c, 91]
    qd = estimate(direct, curves[4])
    qs = estimate(sib, curves[5])
    # A minimum across different models is only a ranking statistic.
    # Recalibrate the joint selection on the actual remaining population.
    # Use fixed units (inverse error in thousands), independent of the
    # current release allowance. Zero means unavailable for this claim.
    pooled = np.zeros(n)
    for c in range(n):
        available = kind[c] == KIND_UNRESOLVED or kind[c] == KIND_ZERO
        if available:
            u = min(risk[c, KIND_ZERO], qd[c], qs[c])
            if 0.0 < u < 1.0:
                pooled[c] = (1.0 - u) / (1000.0 * u)
    selected = estimate(pooled, curves[6])
    for c in range(n):
        scores[c, KIND_ZERO] = pooled[c]
        if pooled[c] > 0.0:
            r_zero_raw = max(selected[c], min(risk[c, KIND_ZERO], qd[c], qs[c]))
            r_part_eff = 1.0 if broken_against_desc[c] else risk[c, KIND_PARTIAL]
            r_alt = min(risk[c, KIND_PAIR], risk[c, KIND_SINGLE], r_part_eff)
            risk[c, KIND_ZERO] = _competing_risk(r_zero_raw, r_alt)
        if kind[c] == KIND_ZERO:
            kind[c] = KIND_UNRESOLVED
        if risk[c, KIND_ZERO] <= RELEASE_ERROR and pooled[c] > 0.0:
            kind[c] = KIND_ZERO
    return direct, sib, link


@kernel(overloads=OVERLOADS["graph_release._single_scores"], cache=True, nogil=True, parallel=True)
def _single_scores(a, base, trees, raw, ends, x, h, b, edges, p_edge=None):
    n = len(x)
    p_mat = np.empty((0, 0), np.float64) if p_edge is None else p_edge
    out = np.zeros(n)
    cached_spread = np.full(n, -1.0, np.float64)
    inv_tau = _gbdt_inv_scales(trees)
    for c in prange(n):
        ci = np.int64(c)
        rep, value = _evidence_scaled(a[ci], h, base, trees, inv_tau)
        if rep > 0.0:
            rival = _spread_soft(raw, ends, ci, int(x[ci, X_SINGLE_DONOR]), edges, p_mat)
            cached_spread[ci] = rival
            out[ci] = combine(rep, value, rival, b, h, a[ci])
    return out, cached_spread


@kernel(overloads=OVERLOADS["graph_release._assessment_core"], cache=True, nogil=True)
def _assessment_core(x, p, d, h, b, f, r, co, raw, ends, curves, model, lp, er, sig, exp):
    old, base, trees, extras = model
    n = len(p)
    scores, edges, tr, amb, aux = _evaluate_core(x, p, d, h, b, f, r, co, raw, ends, curves[0], old, lp)
    has_tr = scores[:, 2] > 0.0
    # Build Stage-1 soft child-exclusion matrix p_edge (D09-03) for _single_scores and downstream stages.
    risk_pair_s1 = estimate(scores[:, 0], curves[0])
    pair_broken = np.zeros(n, np.bool_)
    p_edge = np.zeros((n, n), np.float64)
    for j in range(n):
        if edges[j, 0] >= 0:
            p_edge[j, edges[j, 0]] = 1.0
            if edges[j, 1] >= 0:
                p_edge[j, edges[j, 1]] = 1.0
        elif p[j, 0] >= 0 and scores[j, 0] > 0.0:
            if risk_pair_s1[j] <= RELEASE_ERROR:
                pair_broken[j] = True
            else:
                wj = _risk_to_edge_prob(risk_pair_s1[j])
                if wj > 0.0:
                    p0 = p[j, 0]
                    p1 = p[j, 1]
                    if edges[p0, 0] != j and edges[p0, 1] != j:
                        p_edge[j, p0] = wj
                    if p1 >= 0 and edges[p1, 0] != j and edges[p1, 1] != j:
                        p_edge[j, p1] = wj
    a = predictors(x, scores, tr, co, h, aux)
    single_s, cached_spread = _single_scores(a, base, trees, raw, ends, x, h, b, edges, p_edge)
    scores[:, 2] = single_s
    full = np.zeros((n, 4))
    full[:, :3] = scores
    scores = full
    kind = np.full(n, KIND_UNRESOLVED, np.int32)
    risk = np.ones_like(scores)
    for k in range(3):
        risk[:, k] = estimate(scores[:, k], curves[k])
    rem_single = np.zeros(n, np.bool_)
    for c in range(n):
        if edges[c, 0] >= 0:
            kind[c] = KIND_PAIR
        else:
            r_pair = risk[c, KIND_PAIR]
            r0 = _competing_risk(risk[c, KIND_ZERO], min(risk[c, KIND_SINGLE], r_pair))
            r1 = _competing_risk(risk[c, KIND_SINGLE], min(risk[c, KIND_ZERO], r_pair))
            if r0 <= RELEASE_ERROR and r0 < r1:
                kind[c] = KIND_ZERO
            elif r1 <= RELEASE_ERROR and r1 < r0:
                kind[c] = KIND_SINGLE
                edges[c, 0] = int(x[c, X_SINGLE_DONOR])
                rem_single[c] = True
    broken_single = _break_cycles(edges, risk[:, KIND_SINGLE], rem_single)
    for c in range(n):
        if broken_single[c]:
            edges[c, 0] = -1
            kind[c] = KIND_UNRESOLVED
            par = int(x[c, X_SINGLE_DONOR])
            if par >= 0 and _is_descendant(edges, c, par):
                risk[c, KIND_SINGLE] = 1.0
    # Update p_edge with Stage-2 competed weights and invalidate affected cached_spread entries.
    for j in range(n):
        if kind[j] == KIND_SINGLE or kind[j] == KIND_ZERO:
            # A resolved single retains exactly its named edge. A resolved
            # absence retains none. Invalidate every affected rival spread.
            par = edges[j, 0] if kind[j] == KIND_SINGLE else -1
            if par >= 0 and p_edge[j, par] < 1.0:
                p_edge[j, par] = 1.0
                cached_spread[par] = -1.0
            for slot in range(2):
                prior = p[j, slot]
                if prior >= 0 and prior != par and p_edge[j, prior] > 0.0:
                    p_edge[j, prior] = 0.0
                    cached_spread[prior] = -1.0
        elif kind[j] == KIND_UNRESOLVED:
            if not pair_broken[j] and p[j, 0] >= 0 and scores[j, 0] > 0.0:
                r_p_s2 = _competing_risk(risk[j, KIND_PAIR], min(risk[j, KIND_ZERO], risk[j, KIND_SINGLE]))
                wp_s2 = _risk_to_edge_prob(r_p_s2) if r_p_s2 > RELEASE_ERROR else 0.0
                for slot in range(2):
                    parent = p[j, slot]
                    if parent < 0:
                        continue
                    # A new reverse edge at this stage cancels earlier soft support.
                    reverse = edges[parent, 0] == j or edges[parent, 1] == j
                    weight = 0.0 if reverse else wp_s2
                    if weight < p_edge[j, parent]:
                        p_edge[j, parent] = weight
                        cached_spread[parent] = -1.0
            if not broken_single[j]:
                par = int(x[j, X_SINGLE_DONOR])
                if par >= 0 and edges[par, 0] != j and edges[par, 1] != j:
                    r_s_comp = _competing_risk(risk[j, KIND_SINGLE], min(risk[j, KIND_ZERO], risk[j, KIND_PAIR]))
                    ws = _risk_to_edge_prob(r_s_comp) if r_s_comp > RELEASE_ERROR else 0.0
                    if ws > p_edge[j, par]:
                        p_edge[j, par] = ws
                        cached_spread[par] = -1.0
    original = scores[:, 1].copy()
    kind_pre_s3 = kind.copy()
    r_zero_s2 = risk[:, KIND_ZERO].copy()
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
        p_edge,
    )
    r_zero_raw = _raw_zero_risks(scores, risk, curves[6])
    part_broken = np.zeros(n, np.bool_)
    for j in range(n):
        if kind_pre_s3[j] == KIND_UNRESOLVED and edges[j, 0] < 0 and kind[j] == KIND_UNRESOLVED:
            r_p_c0 = _competing_risk(
                risk[j, KIND_PARTIAL], min(r_zero_s2[j], _incompatible_pair_risk(
                    int(x[j, X_SINGLE_DONOR]), p[j, 0], p[j, 1], risk[j, KIND_PAIR]
                ))
            )
            if pair_broken[j] or broken_single[j] or r_p_c0 <= RELEASE_ERROR:
                part_broken[j] = True
    pre_edges = edges.copy()
    # Direct noise & exposure risk inflation (D09-05): withdraw only assertions whose OWN inflated
    # risk exceeds RELEASE_ERROR, then re-evaluate affected parents under updated soft weights
    # instead of unconditional 2-3 generation blanket withdrawal.
    denom = max(1, n - 1)
    has_single = False
    for i in range(n):
        if kind[i] == KIND_SINGLE:
            has_single = True
            break
    single_extra = np.zeros(n, np.float64)
    if has_single:
        total_support = 0.0
        for j in range(n):
            total_support += min(1.0, (scores[j, 2] / SINGLETON_SUPPORT_SCALE) ** 3)
        finite_total = math.isfinite(total_support)
        for i in range(n):
            if kind[i] != KIND_SINGLE:
                continue
            own = min(1.0, (scores[i, 2] / SINGLETON_SUPPORT_SCALE) ** 3)
            if finite_total and math.isfinite(own):
                support_s = (total_support - own) / denom
            else:
                support_s = 0.0
                for j in range(n):
                    if j != i:
                        support_s += min(1.0, (scores[j, 2] / SINGLETON_SUPPORT_SCALE) ** 3)
                support_s /= denom
            peer = x[i, X_PANEL_ERROR] / PEER_ERROR_SCALE
            exposure_s = support_s / PANEL_MASS_SCALE
            extra_s = NOISE_WEIGHT * peer**2 / (1.0 + exposure_s**2) + NAME_CONFLICT_WEIGHT * x[i, X_SINGLE_ERROR]
            single_extra[i] = extra_s
            risk[i, KIND_SINGLE] = min(1.0, risk[i, KIND_SINGLE] * math.exp(min(40.0, extra_s)))
            if risk[i, KIND_SINGLE] > RELEASE_ERROR:
                edges[i, 0] = -1
                kind[i] = KIND_UNRESOLVED
    private, unexplained, sharing, depth = exp
    atypical = (private / PRIVATE_SCALE) ** 4
    hidden = atypical / (1.0 + atypical)
    related = (unexplained / GENERATION_SCALE) ** 4
    same = (sharing / SHARING_SCALE) ** 6
    for i in range(n):
        pa, pb = p[i]
        if pa >= 0:
            uneven = -math.expm1(-(((depth[pa] - depth[pb]) / DEPTH_SCALE) ** 2))
            limited = 1.0 / (1.0 + (x[i, X_OPPORTUNITY] / OPPORTUNITY_SCALE) ** 4)
            load = (related + PAIR_LOAD * hidden * uneven * limited) * math.exp(-x[i, X_PAIR_REPEAT])
            risk[i, KIND_PAIR] = min(1.0, risk[i, KIND_PAIR] * math.exp(min(40.0, load)))
        risk[i, KIND_PARTIAL] = _inflate_partial_risk(
            risk[i, KIND_PARTIAL], co[i, CO_RESIDUAL], hidden, related, same
        )
        if (kind[i] == KIND_PAIR or kind[i] == KIND_PARTIAL) and risk[i, kind[i]] > RELEASE_ERROR:
            kind[i] = KIND_UNRESOLVED
            edges[i, 0] = -1
            edges[i, 1] = -1
    any_withdrawn = False
    for i in range(n):
        if pre_edges[i, 0] >= 0 and edges[i, 0] < 0:
            any_withdrawn = True
            break
    if any_withdrawn:
        # Rebuild post-withdrawal soft child-exclusion matrix p_edge_upd strictly from competed
        # risks, skipping confirmed KIND_ZERO founders and cycle-broken edges (D09-03 + D09-14).
        p_edge_upd = np.zeros((n, n), np.float64)
        for j in range(n):
            if edges[j, 0] >= 0:
                p_edge_upd[j, edges[j, 0]] = 1.0
                if edges[j, 1] >= 0:
                    p_edge_upd[j, edges[j, 1]] = 1.0
            elif kind[j] == KIND_UNRESOLVED:
                if not pair_broken[j] and p[j, 0] >= 0 and scores[j, 0] > 0.0:
                    r_p2 = _competing_risk(
                        risk[j, KIND_PAIR], min(r_zero_raw[j], risk[j, KIND_SINGLE], _incompatible_pair_risk(
                            int(x[j, X_SINGLE_DONOR]), p[j, 0], p[j, 1], risk[j, KIND_PARTIAL]
                        ))
                    )
                    wp2 = _risk_to_edge_prob(r_p2) if r_p2 > RELEASE_ERROR else 0.0
                    if wp2 > 0.0:
                        p0, p1 = p[j, 0], p[j, 1]
                        if edges[p0, 0] != j and edges[p0, 1] != j:
                            p_edge_upd[j, p0] = wp2
                        if p1 >= 0 and edges[p1, 0] != j and edges[p1, 1] != j:
                            p_edge_upd[j, p1] = wp2
                sd = int(x[j, X_SINGLE_DONOR])
                if sd >= 0 and edges[sd, 0] != j and edges[sd, 1] != j:
                    ws_s = 0.0
                    if not broken_single[j]:
                        r_sc = _competing_risk(risk[j, KIND_SINGLE], min(r_zero_raw[j], risk[j, KIND_PAIR]))
                        if r_sc > RELEASE_ERROR:
                            ws_s = _risk_to_edge_prob(r_sc)
                    ws_p = 0.0
                    if not part_broken[j]:
                        r_pc = _competing_risk(
                            risk[j, KIND_PARTIAL], min(r_zero_raw[j], _incompatible_pair_risk(
                                sd, p[j, 0], p[j, 1], risk[j, KIND_PAIR]
                            ))
                        )
                        if r_pc > RELEASE_ERROR:
                            ws_p = _risk_to_edge_prob(r_pc)
                    ws2 = ws_s if ws_s > ws_p else ws_p
                    if ws2 > p_edge_upd[j, sd]:
                        p_edge_upd[j, sd] = ws2
        # 1. Synchronously re-evaluate affected KIND_SINGLE parents in fixed-point waves against
        # read-only snapshots so cascades across generations are exact and permutation-invariant (D09-05).
        wave_withdrawn = np.zeros(n, np.bool_)
        prev_edges_wave = pre_edges.copy()
        for i in range(n):
            if pre_edges[i, 0] >= 0 and edges[i, 0] < 0:
                wave_withdrawn[i] = True
        tmp_s = np.zeros(1, np.float64)
        inv_tau = _gbdt_inv_scales(trees)
        for _wave in range(n):
            aff_single = np.zeros(n, np.bool_)
            any_aff_single = False
            for i in range(n):
                if wave_withdrawn[i]:
                    for slot in range(2):
                        j = prev_edges_wave[i, slot]
                        if j >= 0 and kind[j] == KIND_SINGLE:
                            aff_single[j] = True
                            any_aff_single = True
            if not any_aff_single:
                break
            # The first loop only reads edges and weights. All updates occur
            # in the second loop, so no dense N by N copy per wave is needed.
            new_s_arr = np.zeros(n, np.float64)
            new_r_arr = np.ones(n, np.float64)
            withdraw_wave = np.zeros(n, np.bool_)
            for j in range(n):
                if not aff_single[j]:
                    continue
                rep, value = _evidence_scaled(a[j], h, base, trees, inv_tau)
                if rep > 0.0:
                    rival = _spread_soft(raw, ends, j, int(x[j, X_SINGLE_DONOR]), edges, p_edge_upd)
                    s_new = combine(rep, value, rival, b, h, a[j])
                else:
                    s_new = 0.0
                tmp_s[0] = s_new
                r_s_new = estimate(tmp_s, curves[2])[0]
                r_s_new = min(1.0, r_s_new * math.exp(min(40.0, single_extra[j])))
                new_s_arr[j] = s_new
                new_r_arr[j] = r_s_new
                r_s_comp = _competing_risk(r_s_new, min(r_zero_raw[j], risk[j, KIND_PAIR]))
                if r_s_comp > RELEASE_ERROR:
                    withdraw_wave[j] = True
            next_withdrawn = np.zeros(n, np.bool_)
            any_next = False
            for j in range(n):
                if not aff_single[j]:
                    continue
                scores[j, KIND_SINGLE] = new_s_arr[j]
                risk[j, KIND_SINGLE] = new_r_arr[j]
                if withdraw_wave[j]:
                    par_j = edges[j, 0]
                    prev_edges_wave[j, 0] = par_j
                    prev_edges_wave[j, 1] = edges[j, 1]
                    edges[j, 0] = -1
                    edges[j, 1] = -1
                    kind[j] = KIND_UNRESOLVED
                    next_withdrawn[j] = True
                    any_next = True
                    if par_j >= 0:
                        r_sc = _competing_risk(new_r_arr[j], min(r_zero_raw[j], risk[j, KIND_PAIR]))
                        ws_s = _risk_to_edge_prob(r_sc) if r_sc > RELEASE_ERROR else 0.0
                        ws_p = 0.0
                        if not part_broken[j]:
                            r_pc = _competing_risk(
                                risk[j, KIND_PARTIAL],
                                min(r_zero_raw[j], _incompatible_pair_risk(
                                    par_j, p[j, 0], p[j, 1], risk[j, KIND_PAIR]
                                )),
                            )
                            if r_pc > RELEASE_ERROR:
                                ws_p = _risk_to_edge_prob(r_pc)
                        ws_new = ws_s if ws_s > ws_p else ws_p
                        if edges[par_j, 0] == j or edges[par_j, 1] == j:
                            ws_new = 0.0
                        p_edge_upd[j, par_j] = ws_new
            if not any_next:
                break
            wave_withdrawn = next_withdrawn
        # 2. Re-evaluate affected KIND_PARTIAL parents whose child edge was withdrawn (A26-06b + D09-05).
        part_wave_withdrawn = np.zeros(n, np.bool_)
        part_prev_edges = pre_edges.copy()
        for i in range(n):
            if pre_edges[i, 0] >= 0 and edges[i, 0] < 0:
                part_wave_withdrawn[i] = True
        b1, t1, _b2, _t2, _b3, _t3 = extras
        link_out = details[2]
        for _pwave in range(n):
            aff_partial = np.zeros(n, np.bool_)
            any_aff_partial = False
            for i in range(n):
                if part_wave_withdrawn[i]:
                    for slot in range(2):
                        j = part_prev_edges[i, slot]
                        if j >= 0 and kind[j] == KIND_PARTIAL:
                            aff_partial[j] = True
                            any_aff_partial = True
            if not any_aff_partial:
                break
            edges_for_ls = edges.copy()
            for ci in range(n):
                if kind[ci] == KIND_PARTIAL:
                    edges_for_ls[ci, 0] = -1
                    edges_for_ls[ci, 1] = -1
            scores_for_ls = scores.copy()
            scores_for_ls[:, KIND_ZERO] = original
            cs_none = np.zeros(n, np.float64)
            has_tr_ls = has_tr.copy()
            for ci in range(n):
                if aff_partial[ci]:
                    cs_none[ci] = -1.0
                else:
                    has_tr_ls[ci] = True
            new_link = _linkscore_core(
                x,
                p,
                d,
                h,
                b,
                f,
                r,
                raw,
                ends,
                co,
                scores_for_ls,
                edges_for_ls,
                b1,
                t1,
                lp,
                er,
                tr,
                has_tr_ls,
                cs_none,
                p_edge_upd,
            )
            new_r_part = estimate(new_link, curves[3])
            next_p_withdrawn = np.zeros(n, np.bool_)
            any_p_next = False
            for j in range(n):
                if not aff_partial[j]:
                    continue
                r_upd = _inflate_partial_risk(new_r_part[j], co[j, CO_RESIDUAL], hidden, related, same)
                risk[j, KIND_PARTIAL] = r_upd
                scores[j, KIND_PARTIAL] = new_link[j]
                link_out[j] = new_link[j]
                r_p_comp = _competing_risk(
                    r_upd, min(r_zero_raw[j], _incompatible_pair_risk(
                        int(x[j, X_SINGLE_DONOR]), p[j, 0], p[j, 1], risk[j, KIND_PAIR]
                    ))
                )
                if r_p_comp > RELEASE_ERROR:
                    gp = edges[j, 0]
                    part_prev_edges[j, 0] = gp
                    part_prev_edges[j, 1] = edges[j, 1]
                    edges[j, 0] = -1
                    edges[j, 1] = -1
                    kind[j] = KIND_UNRESOLVED
                    next_p_withdrawn[j] = True
                    any_p_next = True
                    if gp >= 0:
                        ws_s = 0.0
                        if not broken_single[j]:
                            r_sc = _competing_risk(risk[j, KIND_SINGLE], min(r_zero_raw[j], risk[j, KIND_PAIR]))
                            if r_sc > RELEASE_ERROR:
                                ws_s = _risk_to_edge_prob(r_sc)
                        ws_p = _risk_to_edge_prob(r_p_comp)
                        ws_new = ws_s if ws_s > ws_p else ws_p
                        if edges[gp, 0] == j or edges[gp, 1] == j:
                            ws_new = 0.0
                        p_edge_upd[j, gp] = ws_new
            if not any_p_next:
                break
            part_wave_withdrawn = next_p_withdrawn
        # 3. Re-evaluate affected KIND_ZERO parents/grandparents whose child edge was withdrawn (D09-05).
        aff_zero = np.zeros(n, np.bool_)
        any_aff_zero = False
        for i in range(n):
            if pre_edges[i, 0] >= 0 and edges[i, 0] < 0:
                for slot in range(2):
                    j = pre_edges[i, slot]
                    if j >= 0 and kind[j] == KIND_ZERO:
                        aff_zero[j] = True
                        any_aff_zero = True
        if any_aff_zero:
            old_base, old_trees, old_intercept, old_boost = old
            feats_z = pair_evidence(x, p, d, h, b, f, r, old_base, old_trees)
            z_upd = evidence0(x, d, b, h, edges, p_edge_upd)
            no_blk = np.zeros(n, np.bool_)
            v_upd, mask_upd = _nonpair_core(x, p, d, h, b, f, r, co, edges, no_blk, feats_z[:, 0], z_upd, p_edge_upd)
            aux_upd = odds(v_upd, mask_upd, old_intercept, old_boost)
            s0_upd = np.zeros(n, np.float64)
            for j in range(n):
                if not aff_zero[j]:
                    continue
                low_j, cov_j, noise_j = z_upd[j, :3]
                cov_gate_j = -math.expm1(-50.0 * v_upd[j, 62]) if mask_upd[j, 0] else 0.0
                sup_j = math.sqrt(max(0.0, cov_j)) * (-math.expm1(-40.0 * low_j)) * math.exp(-90.0 * noise_j)
                s0_upd[j] = max(rank0(z_upd[j]), 0.001 * aux_upd[j, 0] * sup_j * cov_gate_j)
            r0_stage2_upd = estimate(s0_upd, curves[1])
            _b1, _t1, b2, t2, _b3, _t3 = extras
            rank0_dir_upd = _absence_core(d, raw, ends, edges, b2, t2, er, p_edge_upd)
            dir_upd = np.zeros(n, np.float64)
            dir_floor = math.ldexp(1.0, -103)
            for j in range(n):
                if aff_zero[j] and rank0_dir_upd[j] > -100.0:
                    dv = np.exp2(rank0_dir_upd[j] - 3.0) - dir_floor
                    if dv > 0.0:
                        dir_upd[j] = dv
            qd_upd = estimate(dir_upd, curves[4])
            qs_prev = estimate(details[1], curves[5])
            pooled_upd = np.zeros(n, np.float64)
            for j in range(n):
                if not aff_zero[j]:
                    continue
                u_j = min(r0_stage2_upd[j], qd_upd[j], qs_prev[j])
                if 0.0 < u_j < 1.0:
                    pooled_upd[j] = (1.0 - u_j) / (1000.0 * u_j)
            sel_upd = estimate(pooled_upd, curves[6])
            for j in range(n):
                if not aff_zero[j]:
                    continue
                scores[j, KIND_ZERO] = pooled_upd[j]
                if pooled_upd[j] > 0.0:
                    rz_raw = max(sel_upd[j], min(r0_stage2_upd[j], qd_upd[j], qs_prev[j]))
                    r_alt_j = min(risk[j, KIND_PAIR], risk[j, KIND_SINGLE], risk[j, KIND_PARTIAL])
                    rz_new = _competing_risk(rz_raw, r_alt_j)
                else:
                    rz_new = 1.0
                risk[j, KIND_ZERO] = rz_new
                if rz_new > RELEASE_ERROR or pooled_upd[j] <= 0.0:
                    kind[j] = KIND_UNRESOLVED
    # Preserve graph exclusions across the second-parent projection. Risks may
    # have been inflated after cycle breaking, so they cannot recover this mask.
    return kind, edges, scores, risk, amb, original, details, (pair_broken, broken_single, part_broken)


def assessment(x, p, d, h, b, f, r, co, raw, ends, curves, model, shared=None, *, include_cycles=False):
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
    result = _assessment_core(x, p, d, h, b, f, r, co, raw, ends, curves, model, lp, er, sig, exp)
    return result if include_cycles else result[:7]


def decide(x, p, d, h, b, f, r, co, raw, ends, curves, model, shared=None, *, include_cycles=False):
    """Single shared risk for the complete sampled-parent statement, calibrated on inheritance simulations."""
    result = assessment(x, p, d, h, b, f, r, co, raw, ends, curves, model, shared, include_cycles=include_cycles)
    return result[:5] + result[7:]
