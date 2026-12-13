"""Observable competing family paths, including when no static samples are visible."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    D_FORCED_EXCHANGES,
    D_INCOMPATIBLE,
    D_KNOWN,
    FLAT_REFERENCE_SAMPLES,
    X_OPPORTUNITY,
    X_PAIR_COVERAGE,
    X_PAIR_ERROR,
    X_PAIR_GAP,
    X_PAIR_REPEAT,
    X_PAIR_REVERSE,
)


@kernel(overloads=OVERLOADS["ancestry.paths"], cache=True, nogil=True)
def paths(x, p):
    # A truncated expected number of preceding supported transmissions.
    w = np.zeros(len(p))
    for i in range(len(p)):
        if p[i, 0] >= 0:
            w[i] = (
                math.exp(-30.0 * x[i, X_PAIR_ERROR])
                * (-math.expm1(-40.0 * x[i, X_PAIR_GAP]))
                * (-math.expm1(-60.0 * x[i, X_PAIR_REVERSE]))
            )
    y = w.copy()
    # Three preceding levels give increasing, bounded support even in a cyclic proposal graph.
    for _level in range(3):
        z = y.copy()
        for c in range(len(p)):
            i, j = p[c]
            if i >= 0:
                y[c] = w[c] * (1.0 + 0.5 * (z[i] + z[j]))
    return y


@kernel(overloads=OVERLOADS["ancestry.threat"], cache=True, nogil=True)
def threat(x, p, d, f, b):
    n = len(p)
    depth = paths(x, p)
    flat_eff = FLAT_REFERENCE_SAMPLES * np.mean(f) if len(f) > 0 else 0.0
    out = np.zeros((n, 8))
    share = np.zeros((n, n))
    unresolved = np.ones(n)
    for k in range(n):
        if p[k, 0] >= 0:
            unresolved[k] -= (
                math.exp(-30.0 * x[k, X_PAIR_ERROR])
                * (-math.expm1(-40.0 * x[k, X_PAIR_GAP]))
                * (-math.expm1(-60.0 * x[k, X_PAIR_REVERSE]))
            )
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


@kernel(overloads=OVERLOADS["ancestry.discount"], cache=True, nogil=True)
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
    evidence = 1.0 - 0.4 * math.expm1(-2.0 * depth) * math.exp(-g)
    return evidence * math.exp(-loss * math.exp(-0.8 * rep) - 210.0 * static - 0.5 * view * math.exp(-exchanges))
