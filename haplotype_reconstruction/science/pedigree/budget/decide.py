"""Single shared risk for the complete sampled-parent statement, calibrated on inheritance simulations."""

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .cluster import signatures
from .competition import withhold
from .complement import spread
from .directional import error_rates
from .lineage import exposure_from_tables, paths
from .parameters import KIND_PAIR, KIND_SINGLE, KIND_UNRESOLVED, KIND_ZERO, X_SINGLE_DONOR
from .postgraph import _assemble_core
from .propose import RELEASE_ERROR, estimate, evaluate, loops, predictors
from .single import combine, evidence
from .uncertainty import account_for_noise


@kernel(overloads=OVERLOADS["decide._single_scores"], cache=True, nogil=True, parallel=True)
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


@kernel(overloads=OVERLOADS["decide._assessment_core"], cache=True, nogil=True)
def _assessment_core(x, p, d, h, b, f, r, co, raw, ends, curves, model, lp, er, sig, exp):
    old, base, trees, extras = model
    scores, edges, tr, amb, aux = evaluate(x, p, d, h, b, f, r, co, raw, ends, curves[0], old)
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
        x, p, d, h, b, f, r, co, raw, ends, kind, edges, scores, risk, curves, extras,
        lp, er, sig, tr, has_tr, cached_spread,
    )
    account_for_noise(x, scores, kind, edges, risk, RELEASE_ERROR)
    withhold(x, p, co, kind, edges, risk, RELEASE_ERROR, exp)
    return kind, edges, scores, risk, amb, original, details


@kernel(overloads=OVERLOADS["decide.assessment"], cache=True, nogil=True)
def assessment(x, p, d, h, b, f, r, co, raw, ends, curves, model, shared=None):
    if shared is None:
        lp = paths(x, p, d, h, b)
        er = error_rates(raw, ends)
        sig = signatures(raw, ends)
        exp = exposure_from_tables(x, p, d, b, lp, er, sig)
    else:
        lp, er, sig, exp = shared
    return _assessment_core(x, p, d, h, b, f, r, co, raw, ends, curves, model, lp, er, sig, exp)


@kernel(overloads=OVERLOADS["decide.decide"], cache=True, nogil=True)
def decide(x, p, d, h, b, f, r, co, raw, ends, curves, model, shared=None):
    kind, edges, scores, risk, amb, original, details = assessment(
        x, p, d, h, b, f, r, co, raw, ends, curves, model, shared
    )
    return kind, edges, scores, risk, amb
