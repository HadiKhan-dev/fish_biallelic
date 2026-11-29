"""Small synthetic inputs for the relatedness method tests (docs/methods/relatedness.md).

Everything here is an independent, plain NumPy statement of the documented model, used as the reference the package
is compared with; nothing calls the code under test except ``terms`` (which builds the package's own family terms from
simulated genotype likelihoods, the documented input of the family fit).
"""

from __future__ import annotations

import numpy as np

# Mendelian transmission: P(child genotype g | parent genotypes gu, gv), row 3 gu + gv (allele-1 dosages 0, 1, 2).
TRANSMISSION = np.zeros((9, 3))
for _gu in range(3):
    for _gv in range(3):
        _a, _b = _gu / 2.0, _gv / 2.0
        TRANSMISSION[3 * _gu + _gv] = [(1 - _a) * (1 - _b), _a * (1 - _b) + (1 - _a) * _b, _a * _b]


def hardy_weinberg(p):
    """float64 [M, 3]: Hardy-Weinberg genotype probabilities at allele-1 frequency p [M]."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([(1 - p) ** 2, 2 * p * (1 - p), p**2], axis=-1)


def simulate(parents, m, rng, *, p=None, error=0.02, missing=0.0, maf=0.2):
    """Genotypes of a pedigree at ``m`` independent sites and near-certain genotype likelihoods.

    parents: one entry per sample in topological order, None for a founder or (u, v) sample indices of its parents.
    Founders draw Hardy-Weinberg genotypes at p (uniform on [maf, 1 - maf] when not given); children receive one
    allele of each parent. Returns (genotypes int [N, M], gl float64 [N, M, 3], observed bool [N, M], p [M]); a
    genotype likelihood is 1 at the true genotype and ``error`` at the others.
    """
    n = len(parents)
    p = rng.uniform(maf, 1 - maf, m) if p is None else np.broadcast_to(np.asarray(p, dtype=float), (m,)).copy()
    haplotypes = np.zeros((n, 2, m), dtype=np.int64)
    for i, entry in enumerate(parents):
        if entry is None:
            haplotypes[i] = rng.random((2, m)) < p
        else:
            for k, parent in enumerate(entry):
                pick = rng.integers(0, 2, m)
                haplotypes[i, k] = haplotypes[parent, pick, np.arange(m)]
    genotypes = haplotypes.sum(axis=1)
    gl = np.full((n, m, 3), float(error))
    np.put_along_axis(gl, genotypes[:, :, None], 1.0, axis=2)
    observed = rng.random((n, m)) >= missing
    return genotypes, gl, observed, p


def terms(gl, observed, p):
    """The package's family terms (child terms [N, M, 9], log prior [M, 3], log posterior [N, M, 3])."""
    from haplotype_reconstruction.science.relatedness.terms import family_terms

    return family_terms(np.asarray(gl, dtype=np.float64), np.asarray(observed, dtype=bool), np.asarray(p, dtype=float))


def scaled(gl, observed):
    """Reference: genotype likelihoods scaled to a maximum of 1 per cell, unobserved cells 1 (documented rl05)."""
    g = gl / gl.max(axis=2, keepdims=True)
    return np.where(observed[..., None], g, 1.0)


def reference_terms(gl, observed, p, floor=1e-300):
    """Reference rl05 terms, written from the documentation: child term log sum_g T(g | gu, gv) Lt(g), latent prior
    log HW(p), sequenced-parent posterior log of Lt(g) HW(g) normalised, logs floored at ``floor``."""
    g = scaled(gl, observed)
    child = np.log(np.maximum(g @ TRANSMISSION.T, floor))
    prior = hardy_weinberg(p)
    post = g * prior[None]
    post = post / post.sum(axis=2, keepdims=True)
    return child, np.log(prior), np.log(np.maximum(post, floor))


def logsumexp(a, axis):
    top = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(top, axis=axis) + np.log(np.exp(a - top).sum(axis=axis))


def family_loglik(S, Au, Av):
    """Reference rl06 full-sib family log-likelihood: sum over sites of log sum_{gu, gv} exp(Au + Av + S[3 gu + gv])
    (S [M, 9] the members' summed child terms, Au, Av [M, 3] the parent laws)."""
    values = Au[:, :, None] + Av[:, None, :] + S.reshape(-1, 3, 3)
    return float(logsumexp(values.reshape(len(S), 9), axis=1).sum())


def half_sib_loglik(SF, SG, logpi):
    """Reference rl06 half-sib link log-likelihood of two latent families sharing one latent parent u: per site
    log sum_gu pi(gu) [sum_gv pi(gv) exp SF[gu, gv]] [sum_gw pi(gw) exp SG[gu, gw]]."""
    f = logsumexp(logpi[:, None, :] + SF.reshape(-1, 3, 3), axis=2)
    g = logsumexp(logpi[:, None, :] + SG.reshape(-1, 3, 3), axis=2)
    return float(logsumexp(logpi + f + g, axis=1).sum())


def family_members(fitted):
    """The fitted partition as a set of frozensets of sample indices (labels of families are arbitrary)."""
    return {frozenset(int(i) for i in members) for members in fitted.members}


def slots_by_family(fitted):
    """{frozenset(members): frozenset of sequenced slot samples} of a FamilyFit."""
    return {
        frozenset(int(i) for i in members): frozenset(int(p) for p in fitted.parents[f] if p >= 0)
        for f, members in enumerate(fitted.members)
    }


def objective(C, logpi, logpost, fitted):
    """Reference objective of a FamilyFit: the sum of its families' log-likelihoods with their slot laws."""
    total = 0.0
    for f, members in enumerate(fitted.members):
        S = C[np.asarray(members)].sum(axis=0)
        u, v = fitted.parents[f]
        total += family_loglik(S, logpi if u < 0 else logpost[u], logpi if v < 0 else logpost[v])
    return total


def ancestors(fitted, sample):
    """Samples that are ancestors of ``sample`` through the fit's sequenced parent slots."""
    family_of = {int(i): f for f, members in enumerate(fitted.members) for i in members}
    seen, stack = set(), [int(sample)]
    while stack:
        for p in fitted.parents[family_of[stack.pop()]]:
            if p >= 0 and int(p) not in seen:
                seen.add(int(p))
                stack.append(int(p))
    return seen


# Two latent-parent full-sib families of five children each (samples 0-4 and 5-9), unrelated parents not sequenced.
TWO_SIBSHIPS = [(10, 11)] * 5 + [(12, 13)] * 5


def sibships(parent_rows, m, rng, **kwargs):
    """Children of unsequenced parents: ``parent_rows`` lists each child's (u, v) parents among extra founders
    numbered after the children. Returns the children's (genotypes, gl, observed, p)."""
    founders = 1 + max(max(pair) for pair in parent_rows) - len(parent_rows)
    n = len(parent_rows)
    order = [None] * founders + [(u - n, v - n) for u, v in parent_rows]
    genotypes, gl, observed, p = simulate(order, m, rng, **kwargs)
    return genotypes[founders:], gl[founders:], observed[founders:], p


def evidence(gl, observed, cohort, positions, *, loo=None, reach=0, reversed_alleles=False, names=None):
    """A contig's evidence as the family model reads it (science.relatedness.run.Evidence): genotype likelihoods
    [N, L, 3], observation mask [N, L], the cohort genotype law q [L, 3], positions (bp), the leave-one-out
    homozygote frequencies (q0, q2) [N, L, 2] (default: the cohort law's) and the read-sharing range (bp)."""
    from types import SimpleNamespace

    gl = np.asarray(gl, dtype=np.float64)
    cohort = np.asarray(cohort, dtype=np.float64)
    if loo is None:
        loo = np.broadcast_to(cohort[None, :, ::2], gl.shape[:2] + (2,)).copy()
    return SimpleNamespace(
        sample_ids=tuple(names or (f"s{i}" for i in range(gl.shape[0]))),
        positions=np.asarray(positions, dtype=np.int64),
        likelihoods=gl,
        observed=np.asarray(observed, dtype=bool),
        cohort_frequencies=cohort,
        loo_frequencies=np.asarray(loo, dtype=np.float64),
        read_sharing_range=int(reach),
        read_sharing_status="none_detected" if not reach else "resolved_within",
        read_sharing_reach=int(reach),
        search_alleles_reversed=bool(reversed_alleles),
    )


def hw_law(p):
    """Cohort genotype law q [L, 3] in Hardy-Weinberg proportions at p (any law with q1 / 2 + q2 = p would do)."""
    return hardy_weinberg(p)
