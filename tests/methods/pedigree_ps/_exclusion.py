"""Synthetic exclusion inputs and a slow reference of the per-contig exclusion e-value (ps20, ps21).

E_k = mean over the contig's windows (the whole contig plus half-overlapping windows of each width) and bets of the
product over jointly observed sites in the window of (1 - bet + bet r), r the site ratio under the observation model:
cells mixed with their sample's outlier rate against the redraw likelihood, A' the average joint likelihood of the
two opposite homozygote pairs, D' the largest joint likelihood over the seven Mendelian-compatible pairs."""

from __future__ import annotations

import numpy as np

from haplotype_reconstruction.science.pedigree.exclusion_parameters import ExclusionParameters

COMPATIBLE = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)]
PARAMETERS = ExclusionParameters(window_widths_bp=(1_000_000, 2_000_000))


def misread(gl, d):
    """Independent allele flips with probability d applied to a likelihood row (true dosage <- read dosage)."""
    same, one, both = (1 - d) ** 2, d * (1 - d), d * d
    l0, l1, l2 = gl
    return np.array([same * l0 + 2 * one * l1 + both * l2, one * (l0 + l2) + (same + both) * l1,
                     both * l0 + 2 * one * l1 + same * l2])


def site_ratio(x, y, bx, by, ex, ey, d=0.0):
    a = (1 - ex) * misread(x, d) + ex * bx
    b = (1 - ey) * misread(y, d) + ey * by
    numerator = 0.5 * (a[0] * b[2] + a[2] * b[0])
    return numerator / max(a[i] * b[j] for i, j in COMPATIBLE)


def windows(positions, widths):
    spans = {(0, len(positions))}
    for width in widths:
        for start in range(0, int(positions[-1]) + 1, width // 2):
            first, stop = np.searchsorted(positions, [start, start + width])
            if stop > first:
                spans.add((int(first), int(stop)))
    return sorted(spans)


def log_e(gl, observed, background, positions, a, b, rates, parameters=PARAMETERS, d=0.0, redraw=None):
    """Reference log E_k of dyad (a, b); ``redraw`` (L, 2) optional per-site redraw laws replacing ``background``."""
    joint = observed[a] & observed[b]
    ratio = np.ones(len(positions))
    for site in np.flatnonzero(joint):
        bx, by = background[a, site], background[b, site]
        if redraw is not None and redraw[site] is not None:
            q0, q2 = redraw[site]
            q = np.array([q0, max(0.0, 1 - q0 - q2), q2])
            bx, by = q @ gl[a, site], q @ gl[b, site]
        ratio[site] = site_ratio(gl[a, site], gl[b, site], bx, by, rates[a], rates[b], d)
    terms = []
    for first, stop in windows(positions, parameters.window_widths_bp):
        for bet in parameters.bet_sizes:
            terms.append(np.sum(np.log(1 - bet + bet * ratio[first:stop])))
    terms = np.array(terms)
    top = terms.max()
    return top + np.log(np.mean(np.exp(terms - top)))


def inputs(seed, n=6, sites=80, span=3_000_000):
    """Random sharp-ish GL rows, observation flags, sorted positions and redraw (cohort) likelihoods."""
    rng = np.random.default_rng(seed)
    positions = np.sort(rng.choice(np.arange(1, span), size=sites, replace=False)).astype(np.int64)
    gl = rng.dirichlet((0.3, 0.3, 0.3), size=(n, sites))
    gl = np.maximum(gl, 1e-6)
    gl /= gl.sum(axis=2, keepdims=True)
    observed = rng.uniform(size=(n, sites)) < 0.85
    law = rng.dirichlet((2.0, 2.0, 2.0), size=sites)
    background = np.einsum("nlg,lg->nl", gl, law)
    rates = rng.uniform(1e-4, 5e-3, size=n)
    return gl, observed, background, positions, rates


def opposite_homozygotes(gl, observed, a, b, sites):
    """Make samples a and b sharp opposite homozygotes at ``sites`` (an excluded pair there)."""
    gl = gl.copy()
    observed = observed.copy()
    gl[a, sites] = (0.98, 0.01, 0.01)
    gl[b, sites] = (0.01, 0.01, 0.98)
    observed[a, sites] = observed[b, sites] = True
    return gl, observed
