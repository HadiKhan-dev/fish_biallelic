"""Single shared risk for the complete sampled-parent statement, calibrated on inheritance simulations."""

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .competition import exposure, withhold
from .complement import spread
from .postgraph import assemble
from .propose import RELEASE_ERROR, estimate, evaluate, loops, predictors
from .single import combine, evidence
from .uncertainty import account_for_noise


@kernel(overloads=OVERLOADS["decide.assessment"], cache=True, nogil=True)
def assessment(x, p, d, h, b, f, r, co, raw, ends, curves, model):
    old, base, trees, extras = model
    scores, edges, tr, amb, aux = evaluate(x, p, d, h, b, f, r, co, raw, ends, curves[0], old)
    a = predictors(x, scores, tr, co, h, aux)
    for c in range(len(x)):
        rep, value = evidence(a[c], base, trees)
        if rep > 0.0:
            rival = spread(raw, ends, c, int(x[c, 78]))
            scores[c, 2] = combine(rep, value, rival, b, a[c])
        else:
            scores[c, 2] = 0.0
    full = np.zeros((len(p), 4))
    full[:, :3] = scores
    scores = full
    kind = np.full(len(p), -1, np.int32)
    risk = np.ones_like(scores)
    for k in range(3):
        risk[:, k] = estimate(scores[:, k], curves[k])
    for c in range(len(p)):
        if edges[c, 0] >= 0:
            kind[c] = 0
        else:
            zero = risk[c, 1] <= RELEASE_ERROR
            one = risk[c, 2] <= RELEASE_ERROR
            if zero and not one:
                kind[c] = 1
            if one and not zero:
                kind[c] = 2
                edges[c, 0] = int(x[c, 78])
    bad = loops(edges)
    for c in range(len(p)):
        if kind[c] == 2 and bad[c]:
            edges[c, 0] = -1
            kind[c] = -1
    account_for_noise(x, scores, kind, edges, risk, RELEASE_ERROR)
    original = scores[:, 1].copy()
    details = assemble(x, p, d, h, b, f, r, co, raw, ends, kind, edges, scores, risk, curves, extras)
    withhold(x, p, co, kind, edges, risk, RELEASE_ERROR, exposure(x, p, d, h, b, raw, ends))
    return kind, edges, scores, risk, amb, original, details


@kernel(overloads=OVERLOADS["decide.decide"], cache=True, nogil=True)
def decide(x, p, d, h, b, f, r, co, raw, ends, curves, model):
    kind, edges, scores, risk, amb, original, details = assessment(x, p, d, h, b, f, r, co, raw, ends, curves, model)
    return kind, edges, scores, risk, amb
