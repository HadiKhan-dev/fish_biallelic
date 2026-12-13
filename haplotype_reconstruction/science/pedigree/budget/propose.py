"""Skip-generation competition plus inherited-switch support for a named single."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .absence import evidence0, rank0
from .ancestry import discount, threat
from .lineage import context, paths
from .pair_model import pair_evidence
from .parameters import (
    CO_RESIDUAL,
    FLAT_REFERENCE_SAMPLES,
    FLAT_REUSE_WEIGHT,
    H_SCALE,
    REUSE_SCALE,
    X_COPARENT_CONFLICT,
    X_OPPORTUNITY,
    X_PAIR_ERROR,
    X_PAIR_REPEAT,
    X_PANEL_ERROR,
    X_PANEL_MASS,
    X_PANEL_UNEXPLAINED,
    X_SINGLE_CHANGE_RATIO,
    X_SINGLE_DONOR,
    X_SINGLE_EXCHANGES,
)
from .risk import RELEASE_ERROR, estimate, loops
from .secondary import nonpair
from .secondary_model import odds
from .transmission import metrics
from .whole import score as coherent

PREDICTOR_NAMES: tuple[str, ...] = (
    "zero_score",
    "single_score",
    "inherited",
    "inherited_chrom",
    "simultaneous",
    "bothforced",
    "parent_only",
    "residual",
    "overlap_sibling",
    "donor_change",
    "child_change",
    "forced_chrom",
    "residual_chrom",
    "raw_error",
    "support",
    "free",
    "inherited_reverse",
    "single_change_ratio",
    "n_contigs_scaled",
    "panel_mass",
    "panel_unexplained",
    "panel_error",
    "complement_residual",
    "single_aux_odds",
    "single_exchanges",
    "opportunity",
)
assert len(PREDICTOR_NAMES) == 26 and len(set(PREDICTOR_NAMES)) == 26


@kernel(overloads=OVERLOADS["propose.evaluate"], cache=True, nogil=True)
def evaluate(x, p, d, h, b, f, r, co, raw, ends, curve, model):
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
    alternate = np.maximum(context(x, p, d, h, b, f, amb, features), coherent(x, p, d, h, b, f, amb, features))
    mass, _, depth, offspring, _ = paths(x, p, d, h, b)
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
    v, mask = nonpair(x, p, d, h, b, f, r, co, edges, blocked, features[:, 0])
    aux = odds(v, mask, intercept, boost)
    z = evidence0(x, d, b, h, edges)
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


@kernel(overloads=OVERLOADS["propose.predictors"], cache=True, nogil=True)
def predictors(x, s, tr, co, h, aux):
    out = np.zeros((len(x), 26))
    for i in range(len(x)):
        t = tr[i]
        out[i, 0] = s[i, 1]
        out[i, 1] = s[i, 2]
        for j, k in enumerate((6, 19, 13, 16, 14, 15, 23, 10, 11, 17, 21, 1, 0, 7, 8)):
            out[i, 2 + j] = t[k]
        out[i, 17] = x[i, X_SINGLE_CHANGE_RATIO]
        out[i, 18] = h / (h + H_SCALE)
        out[i, 19] = x[i, X_PANEL_MASS]
        out[i, 20] = x[i, X_PANEL_UNEXPLAINED]
        out[i, 21] = x[i, X_PANEL_ERROR]
        out[i, 22] = co[i, CO_RESIDUAL]
        out[i, 23] = aux[i, 1]
        out[i, 24] = x[i, X_SINGLE_EXCHANGES]
        out[i, 25] = x[i, X_OPPORTUNITY]
    return out
