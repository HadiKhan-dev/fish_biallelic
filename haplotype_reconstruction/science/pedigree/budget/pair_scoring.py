"""Pair release ranking, feature assembly, pair-table evaluation, complement spread, and single-donor rank."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    CORROB_SCALE,
    D_DONOR_CHANGES,
    D_DONOR_HOMO,
    D_EXPOSED,
    D_FORCED_EXCHANGES,
    D_IDENTICAL,
    D_INCOMPATIBLE,
    D_KNOWN,
    FLAT_REUSE_WEIGHT,
    H_SCALE,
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
    X_SINGLE_CHANGES,
    X_SINGLE_COVERAGE,
    X_SINGLE_ERROR,
    X_SINGLE_EXCHANGE_DIFF,
    X_SINGLE_EXCHANGES,
    X_SINGLE_REV_EXCHANGES,
    X_SINGLE_RUNNER,
    X_SINGLE_SCORE,
    X_SINGLE_TRACT,
)
from .preprocessing import _gbdt_eval_scaled, _gbdt_inv_scales

NAMES: tuple[str, ...] = (
    "opportunity",
    "panel_mass",
    "panel_unexplained",
    "pair_error",
    "pair_longest_tract",
    "pair_gap",
    "pair_reverse",
    "pair_novelty",
    "pair_exchange_diff",
    "coparent_conflict",
    "coparent_vote",
    "pair_family_votes",
    "pair_repeat",
    "pair_min_novelty",
    "parent_flat_max",
    "parent_reuse_max",
    "pair_coverage",
    "panel_het",
    "panel_error",
    "panel_mean_novelty",
    "n_contigs_scaled",
    "parent_incompat_max",
    "parent_identical_max",
    "parent_homo_max",
    "parent_exposed_min",
    "parent_changes_min",
    "parent_changes_max",
    "parent_exchanges_min",
    "parent_exchanges_max",
    "reverse_exchanges_max",
    "change_ratio",
    "parent_flat_min",
    "child_flat",
    "rival_min_error",
    "exchange_diff_min",
    "gap_reverse_min",
    "opportunity_mass_sqrt",
)
assert len(NAMES) == 37 and len(set(NAMES)) == 37


@kernel(overloads=OVERLOADS["pair_scoring.strength"], cache=True, nogil=True)
def strength(a, constant, reuse):
    # opportunity, peer mass, unexplained, mismatch, tract, gap, reverse,
    # novelty, orientation, co-parent incompatibility and support, independent
    # family strength, joint recurrence, lower transition count
    (
        opportunity,
        mass,
        residual,
        err,
        tract,
        gap,
        reverse,
        novel,
        forward,
        conflict,
        vote,
        family,
        repeat,
        changes,
    ) = a
    support = -8.0 * math.expm1(-opportunity / 8.0) * math.sqrt(max(0.0, mass)) * max(0.0, 1.0 - residual) ** 3
    g = max(0.0, min(gap, reverse))
    loss = max(err, 1.5 * tract)
    local = math.exp(-15 * loss - 500 * loss**2 - 1.5 * loss / (g + 0.02)) * (-math.expm1(-50 * g))
    direction = 1.0 / (1.0 + math.exp(min(700.0, 1.6 * (1.4 - novel - forward))))
    mates = 1.0 - math.exp(-35 * conflict) * (1.0 - vote**3)
    corroboration = 1.0 - 0.5 * math.exp(-max(0.0, family) / 0.5) - 0.5 * math.expm1(-repeat / 2.0)
    # Distinguish a copy repeated across candidate sources from a mosaic.
    # General erosion for repeated sources, stronger for a static candidate.
    distinct = 1.0 / (1.0 + (reuse / REUSE_SCALE) ** 4 * (1.0 + FLAT_REUSE_WEIGHT * constant))
    direct = 1.0 - max(constant, math.exp(-0.35 * changes)) * math.exp(-repeat / 1.5)
    return support * local * direction * mates * corroboration * direct * distinct


@kernel(overloads=OVERLOADS["pair_scoring.components"], cache=True, nogil=True)
def components(x, p, flat, reuse):
    out = np.zeros((len(p), 16))
    for i in range(len(p)):
        j, k = p[i]
        if j < 0:
            continue
        u = x[i]
        for s, ix in enumerate(
            (
                X_OPPORTUNITY,
                X_PANEL_MASS,
                X_PANEL_UNEXPLAINED,
                X_PAIR_ERROR,
                X_PAIR_LONGEST_TRACT,
                X_PAIR_GAP,
                X_PAIR_REVERSE,
                X_PAIR_NOVELTY,
                X_PAIR_EXCHANGE_DIFF,
                X_COPARENT_CONFLICT,
                X_COPARENT_VOTE,
                X_PAIR_FAMILY_VOTES,
                X_PAIR_REPEAT,
                X_PAIR_MIN_NOVELTY,
            )
        ):
            out[i, s] = u[ix]
        out[i, 14] = max(flat[j], flat[k])
        out[i, 15] = max(reuse[j], reuse[k])
    return out


@kernel(overloads=OVERLOADS["pair_scoring.ranks"], cache=True, nogil=True)
def ranks(args):
    s = np.zeros(len(args))
    for i in range(len(s)):
        s[i] = strength(args[i, :14], args[i, 14], args[i, 15])
    return s


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _spread_soft(raw, ends, c, a, edges, p_edge):
    """Continuous rival-complement spread with soft child-exclusion weights ``1 - p_edge[j, c]`` (D09-03)."""
    # Holding out the sole component leaves no evidence of exclusion,
    # regardless of the probability that a rival is a child.
    if len(ends) < 2:
        return 0.0
    use_soft = p_edge.shape[0] > 0
    b_tot = float(raw.shape[1])
    least = b_tot
    checked = 0
    for j in range(len(raw)):
        if j == c or j == a:
            continue
        if use_soft:
            p_jc = p_edge[j, c]
        else:
            p_jc = 1.0 if (edges[j, 0] == c or edges[j, 1] == c) else 0.0
        if p_jc >= 1.0 - 1.0e-12:
            continue
        checked += 1
        total = worst = lo = 0
        w_rival = 1.0 - p_jc
        for hi in ends:
            partial = 0
            for k in range(lo, hi):
                p, q = raw[c, k]
                m, n = raw[a, k]
                u, v = raw[j, k]
                if min(p, q, m, n, u, v) < 0:
                    continue
                l = p == m or p == n
                r = q == m or q == n
                if not (l or r):
                    continue
                if l and (q == u or q == v):
                    continue
                if r and (p == u or p == v):
                    continue
                partial += 1
            total += partial
            worst = max(worst, partial)
            lo = hi
            if w_rival * float(total - worst) + p_jc * b_tot >= least:
                break
        cand = w_rival * float(total - worst) + p_jc * b_tot
        if cand < least:
            least = cand
        if least <= 0.0:
            break
    if checked == 0:
        return 0.0
    return least


@kernel(overloads=OVERLOADS["pair_scoring.spread"], cache=True, nogil=True)
def spread(raw, ends, c, a, edges):
    # Can we still exclude every possible complement on the remaining
    # raw components after setting aside that rival's worst component?
    least = raw.shape[1]
    checked = 0
    for j in range(len(raw)):
        if j == c or j == a or edges[j, 0] == c or edges[j, 1] == c:
            continue
        checked += 1
        total = worst = lo = 0
        for hi in ends:
            partial = 0
            for k in range(lo, hi):
                p, q = raw[c, k]
                m, n = raw[a, k]
                u, v = raw[j, k]
                if min(p, q, m, n, u, v) < 0:
                    continue
                l = p == m or p == n
                r = q == m or q == n
                if not (l or r):
                    continue
                if l and (q == u or q == v):
                    continue
                if r and (p == u or p == v):
                    continue
                partial += 1
            total += partial
            worst = max(worst, partial)
            lo = hi
            if total - worst >= least:
                break
        least = min(least, total - worst)
        if not least:
            break
    if checked == 0:
        return 0
    return least


@kernel(overloads=OVERLOADS["pair_scoring.rank"], cache=True, nogil=True)
def rank(v, h, joint, overlap, exposed, ratio):
    """Direct rank for one named and one unsampled parent before the source reuse penalty."""
    donor = (-math.expm1(-v[X_SINGLE_CHANGES] / 4.0)) ** 1.5
    direction = 1.0 / (1.0 + math.exp(min(700.0, 1.5 - v[X_SINGLE_CHANGE_DIFF] - v[X_SINGLE_EXCHANGE_DIFF])))
    margin = math.sqrt(max(0.0, v[X_SINGLE_SCORE] - v[X_SINGLE_RUNNER]))
    fit = math.exp(-40.0 * max(v[X_SINGLE_ERROR], 1.5 * v[X_SINGLE_TRACT])) * v[X_SINGLE_COVERAGE] ** 2
    novelty = (-math.expm1(-v[X_SINGLE_EXCHANGES] - 0.75)) * math.exp(-0.4 * v[X_SINGLE_REV_EXCHANGES])
    intervening = 1.0 / (1.0 + (ratio / 3.0) ** 4)
    context = (
        (-math.expm1(-6.0 * v[X_PANEL_MASS]))
        * math.exp(-35.0 * v[X_PANEL_ERROR])
        * max(0.0, 1.0 - v[X_PANEL_UNEXPLAINED] ** 3)
    )
    diversity = (-math.expm1(-6.0 * exposed)) * v[X_PANEL_HET]
    opportunity = -math.expm1(-h * overlap / 2.0)
    absence = (-math.expm1(-joint / 0.04)) * (-math.expm1(-1.5 * joint / (0.04 + v[X_PAIR_GAP])))
    return donor * direction * margin * fit * novelty * intervening * context * diversity * opportunity * absence


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _pairview_from_components(x, p, d, h, b, f, a):
    z = np.zeros((len(p), 37))
    z[:, :16] = a
    for c in range(len(p)):
        v = x[c]
        i, j = p[c]
        if i < 0:
            continue
        c11 = max(0.0, z[c, 11])
        z[c, 11] = c11 / (c11 + CORROB_SCALE)
        c12 = max(0.0, z[c, 12])
        z[c, 12] = c12 / (c12 + CORROB_SCALE)
        for t, k in enumerate((X_PAIR_COVERAGE, X_PANEL_HET, X_PANEL_ERROR, X_PANEL_MEAN_NOVELTY)):
            z[c, 16 + t] = v[k]
        z[c, 20] = h / (h + H_SCALE)
        z[c, 21] = max(
            d[c, i, D_INCOMPATIBLE] / max(1, d[c, i, D_KNOWN]),
            d[c, j, D_INCOMPATIBLE] / max(1, d[c, j, D_KNOWN]),
        )
        z[c, 22] = max(
            d[c, i, D_IDENTICAL] / max(1, d[c, i, D_KNOWN]),
            d[c, j, D_IDENTICAL] / max(1, d[c, j, D_KNOWN]),
        )
        z[c, 23] = max(
            d[c, i, D_DONOR_HOMO] / max(1, d[c, i, D_KNOWN]),
            d[c, j, D_DONOR_HOMO] / max(1, d[c, j, D_KNOWN]),
        )
        z[c, 24] = min(
            d[c, i, D_EXPOSED] / max(1, d[c, i, D_KNOWN]),
            d[c, j, D_EXPOSED] / max(1, d[c, j, D_KNOWN]),
        )
        z[c, 25] = min(d[c, i, D_DONOR_CHANGES], d[c, j, D_DONOR_CHANGES])
        z[c, 26] = max(d[c, i, D_DONOR_CHANGES], d[c, j, D_DONOR_CHANGES])
        z[c, 27] = min(d[c, i, D_FORCED_EXCHANGES], d[c, j, D_FORCED_EXCHANGES])
        z[c, 28] = max(d[c, i, D_FORCED_EXCHANGES], d[c, j, D_FORCED_EXCHANGES])
        z[c, 29] = max(d[i, c, D_FORCED_EXCHANGES], d[j, c, D_FORCED_EXCHANGES])
        z[c, 30] = (d[i, c, D_DONOR_CHANGES] + d[j, c, D_DONOR_CHANGES] + 2.0) / (
            d[c, i, D_DONOR_CHANGES] + d[c, j, D_DONOR_CHANGES] + 2.0
        )
        z[c, 31] = min(f[i], f[j])
        z[c, 32] = f[c]
        z[c, 33] = 1.0
        for t in range(len(p)):
            if t == i or t == j or t == c or not d[c, t, D_KNOWN]:
                continue
            z[c, 33] = min(z[c, 33], (d[c, t, D_INCOMPATIBLE] + 0.5) / (d[c, t, D_KNOWN] + 1.0))
        z[c, 34] = min(
            d[c, i, D_FORCED_EXCHANGES] - d[i, c, D_FORCED_EXCHANGES],
            d[c, j, D_FORCED_EXCHANGES] - d[j, c, D_FORCED_EXCHANGES],
        )
        z[c, 35] = min(a[c, 5], a[c, 6])
        z[c, 36] = v[X_OPPORTUNITY] * np.sqrt(max(0.0, v[X_PANEL_MASS]))
    return z


@kernel(overloads=OVERLOADS["pair_scoring.pairview"], cache=True, nogil=True)
def pairview(x, p, d, h, b, f, r):
    """Predictive measurements for the leading pair. No sample positions or true pedigree."""
    return _pairview_from_components(x, p, d, h, b, f, components(x, p, f, r))


@kernel(overloads=OVERLOADS["pair_scoring.pair_evidence"], cache=True, nogil=True)
def pair_evidence(x, p, d, h, b, f, r, base, trees):
    """Prediction from the pair-strength ranking and trained pair table."""
    a = components(x, p, f, r)
    proposal = ranks(a)
    v = _pairview_from_components(x, p, d, h, b, f, a)
    out = np.zeros((len(p), 5))
    inv_tau = _gbdt_inv_scales(trees)
    for i in range(len(p)):
        if p[i, 0] < 0:
            continue
        out[i, 0] = proposal[i]
        out[i, 1] = math.exp(min(700.0, _gbdt_eval_scaled(v[i], base, trees, inv_tau)))
        out[i, 2] = v[i, 14]
        out[i, 3] = v[i, 15]
        out[i, 4] = a[i, 12]
    return out
