"""Directional marginal and all-candidate exclusion given the accepted edge graph."""

import math

import numpy as np

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .cluster import describe
from .directional import absence, error_rates, predict_one
from .individual import descriptors
from .lineage import paths
from .risk import RELEASE_ERROR, estimate, loops


@kernel(overloads=OVERLOADS["postgraph.linkscore"], cache=True, nogil=True)
def linkscore(x, p, d, h, b, f, r, raw, ends, co, scores, edges, base, trees):
    v, available = descriptors(x, p, d, h, b, f, r, raw, ends, co, scores, edges)
    # Private labels can mark under-sampling or spurious paintings. Evidence
    # of a recurring donor is worth most in a panel with independent family
    # links, and less if reproductive success is highly concentrated.
    mass, _, _, children, solo = paths(x, p, d, h, b)
    dominance = np.maximum(children, solo)
    concentration = np.sum(dominance**2) / max(1.0, np.sum(dominance))
    private = np.mean(error_rates(raw, ends)[:, 1])
    visibility = math.exp(-private / 0.001) * (-math.expm1(-((np.mean(mass) / 0.25) ** 2)))
    diffuse = math.exp(-((concentration / 3.5) ** 2))
    out = np.zeros(len(x))
    for c in range(len(x)):
        if not available[c]:
            continue
        q = v[c]
        # Empirical direct identity odds after discounting limited exposure,
        # flat donor candidates and incompatible observations.
        val = predict_one(q, base, trees)
        obs = 2.0 * math.log(0.02 - math.expm1(-q[0] / 230.0))
        opp = 2.0 * math.log(0.02 - math.expm1(-q[39] / 4.0))
        # A plausible exact singleton helps orient the dyad even
        # when exclusion of the second donor is still uncertain.
        direction = -2.0 * math.expm1(-q[78] / 0.05)
        # A compatible second candidate can be the real parent of a
        # child whose apparent donor is a more distant ancestor.
        rival = math.exp(-3.0 * q[69] - q[74] / 0.025)
        recurrence = -math.expm1(-(((q[71] + q[72]) / 2.0) ** 2))
        mixed = -math.expm1(-((q[73] / 0.17) ** 2))
        usable = math.exp(-60.0 * q[45]) / (1.0 + (q[64] / 0.08) ** 2)
        evidence = visibility * (3.0 + 2.0 * recurrence * usable * diffuse * mixed)
        out[c] = np.exp2(val + obs + opp - 3.0 * q[64] - 120.0 * q[45] + direction - rival + evidence - 5.0)
    return out


@kernel(overloads=OVERLOADS["postgraph.assemble"], cache=True, nogil=True)
def assemble(x, p, d, h, b, f, r, co, raw, ends, kind, edges, scores, risk, curves, extras):
    b1, t1, b2, t2, b3, t3 = extras
    # First settle the exact directed graph. A marginal never overwrites
    # a complete call. Reject simultaneous reversals and longer cycles.
    link = linkscore(x, p, d, h, b, f, r, raw, ends, co, scores, edges, b1, t1)
    risk[:, 3] = estimate(link, curves[3])
    scores[:, 3] = link
    for c in range(len(x)):
        if kind[c] < 0 and risk[c, 0] > RELEASE_ERROR and risk[c, 3] <= RELEASE_ERROR and risk[c, 1] > RELEASE_ERROR:
            kind[c] = 3
            edges[c, 0] = int(x[c, 78])
    cyclic = loops(edges)
    for c in range(len(x)):
        if kind[c] == 3 and cyclic[c]:
            edges[c, 0] = -1
            kind[c] = -1
    # Estimate the empty set against every candidate remaining after
    # the named graph is fixed. An unsampled direct parent is a positive
    # hypothesis. A missing comparator cannot be excluded by silence.
    rank0 = absence(d, raw, ends, edges, b2, t2)
    v = describe(d, raw, ends, np.full_like(edges, -1), h)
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
        available = kind[c] == -1 or kind[c] == 1
        if available and risk[c, 0] > RELEASE_ERROR and risk[c, 2] > RELEASE_ERROR:
            u = min(risk[c, 1], qd[c], qs[c])
            if u < 1.0:
                pooled[c] = 1.0 / (1000.0 * u)
    selected = estimate(pooled, curves[6])
    for c in range(len(x)):
        scores[c, 1] = pooled[c]
        risk[c, 1] = max(selected[c], min(risk[c, 1], qd[c], qs[c]))
        if kind[c] == 1:
            kind[c] = -1
        if risk[c, 1] <= RELEASE_ERROR and pooled[c] > 0.0:
            kind[c] = 1
    return direct, sib, link
