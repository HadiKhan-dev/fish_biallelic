"""Release ranking. These are scores, not probabilities."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    FLAT_REUSE_WEIGHT,
    REUSE_SCALE,
    X_COPARENT_CONFLICT,
    X_COPARENT_VOTE,
    X_OPPORTUNITY,
    X_PAIR_ERROR,
    X_PAIR_EXCHANGE_DIFF,
    X_PAIR_FAMILY_VOTES,
    X_PAIR_GAP,
    X_PAIR_LONGEST_TRACT,
    X_PAIR_MIN_NOVELTY,
    X_PAIR_NOVELTY,
    X_PAIR_REPEAT,
    X_PAIR_REVERSE,
    X_PANEL_MASS,
    X_PANEL_UNEXPLAINED,
)


@kernel(overloads=OVERLOADS["strength.strength"], cache=True, nogil=True)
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


@kernel(overloads=OVERLOADS["strength.components"], cache=True, nogil=True)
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


@kernel(overloads=OVERLOADS["strength.ranks"], cache=True, nogil=True)
def ranks(args):
    s = np.zeros(len(args))
    for i in range(len(s)):
        s[i] = strength(args[i, :14], args[i, 14], args[i, 15])
    return s
