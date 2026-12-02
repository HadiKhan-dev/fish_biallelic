"""Small inputs and an independent reference of the selection copying model (docs/methods/selection.md, LS01-LS31).

Registered by this folder's conftest.py as ``selection_ls_builders`` (a bare ``_builders`` could collide with another
folder's module in one process). Nothing here calls the code under test except the thin constructors at the end.

Reference model (LS01, written from the documentation and the module docstring of path_model, not from its kernels):
each of a sample's two homologues copies one of S = K + 1 states (K founder rows, then the unknown state whose copy
draws its allele as Bernoulli(1/2)); prior pi = ((1 - u) f / sum f, u); between adjacent sites each homologue
independently redraws its state from pi with probability r, so one homologue's transition is T = (1 - r) I + r 1 pi^T;
the emission of an ordered state pair is the genotype likelihood of its dosage (an unknown copy mixes its alleles);
unobserved cells emit 1. The reference runs the scaled forward-backward over the S x S ordered pairs, vectorised over
samples, in plain NumPy.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# Simulated blocks
# ---------------------------------------------------------------------------------------------------------------


def distinct_rows(rng, k: int, length: int) -> np.ndarray:
    """int64[k, length] distinct random binary rows in lexicographic order."""
    while True:
        rows = rng.integers(0, 2, size=(k, length))
        unique = np.unique(rows, axis=0)
        if len(unique) == k:
            return unique.astype(np.int64)


def simulate_block(
    rng,
    *,
    n: int = 24,
    length: int = 16,
    k: int = 3,
    depth: float = 4.0,
    error: float = 0.01,
    founders: np.ndarray | None = None,
    copies: np.ndarray | None = None,
    frequencies: np.ndarray | None = None,
):
    """A block of n diploid samples each copying two founder rows (no switches inside the block), sequenced by Poisson
    reads with symmetric base error. Returns dict(gl float64[n, L, 3] normalised to max 1, observed bool[n, L],
    founders int64[k, L], copies int64[n, 2], dosage int64[n, L]). Unobserved cells hold the uniform 1/3."""
    if founders is None:
        founders = distinct_rows(rng, k, length)
    founders = np.asarray(founders, dtype=np.int64)
    k, length = founders.shape
    if copies is None:
        p = None if frequencies is None else np.asarray(frequencies, dtype=float) / np.sum(frequencies)
        copies = rng.choice(k, size=(n, 2), p=p)
    copies = np.asarray(copies, dtype=np.int64)
    n = len(copies)
    dosage = founders[copies[:, 0]] + founders[copies[:, 1]]
    reads = rng.poisson(depth, size=(n, length))
    p_alt = np.array([error, 0.5, 1.0 - error])
    alt = rng.binomial(reads, p_alt[dosage])
    gl = genotype_likelihoods(reads, alt, error)
    observed = reads > 0
    gl[~observed] = 1.0 / 3.0
    return dict(gl=gl, observed=observed, founders=founders, copies=copies, dosage=dosage)


def genotype_likelihoods(reads, alt, error):
    """float64[..., 3]: P(alt of reads | dosage g) normalised to a maximum of 1."""
    p = np.array([error, 0.5, 1.0 - error])
    reads = np.asarray(reads)[..., None]
    alt = np.asarray(alt)[..., None]
    log = alt * np.log(p) + (reads - alt) * np.log1p(-p)
    log -= log.max(axis=-1, keepdims=True)
    return np.exp(log)


def intervals(rng, length: int, low: float = 0.002, high: float = 0.03) -> np.ndarray:
    """float64[L - 1] random interval lengths in Morgans."""
    return rng.uniform(low, high, size=length - 1)


# ---------------------------------------------------------------------------------------------------------------
# Reference copying model
# ---------------------------------------------------------------------------------------------------------------


def dosage_table(panel_column) -> np.ndarray:
    """float64[S, S, 3]: P(dosage | ordered state pair) at one site; the last state is unknown (allele ~ Bernoulli(1/2))."""
    alleles = [np.eye(2)[int(a)] for a in panel_column] + [np.array([0.5, 0.5])]
    s = len(alleles)
    table = np.zeros((s, s, 3))
    for i in range(s):
        for j in range(s):
            table[i, j] = np.convolve(alleles[i], alleles[j])
    return table


def emissions(panel, gl, observed) -> np.ndarray:
    """float64[N, L, S, S] ordered-pair emissions; 1 at unobserved cells."""
    panel = np.asarray(panel)
    n, length = observed.shape
    s = len(panel) + 1
    out = np.ones((n, length, s, s))
    for site in range(length):
        table = dosage_table(panel[:, site])
        value = np.einsum("nd,abd->nab", gl[:, site], table)
        out[observed[:, site], site] = value[observed[:, site]]
    return out


def state_prior(frequencies, unknown_mass) -> np.ndarray:
    f = np.asarray(frequencies, dtype=float)
    return np.r_[(1.0 - unknown_mass) * f / f.sum(), unknown_mass]


def redraw_probabilities(intervals_morgans, rate) -> np.ndarray:
    return 1.0 - np.exp(-rate * np.asarray(intervals_morgans, dtype=float))


def forward_backward(panel, frequencies, gl, observed, rates, unknown_mass):
    """Scaled forward-backward of the ordered-pair chain. Returns dict(
    loglik float64[N] per-sample log likelihoods, posterior float64[N, L, S, S] ordered-pair posteriors,
    destinations float64[S] expected redraw destinations summed over samples, intervals and both homologues)."""
    pi = state_prior(frequencies, unknown_mass)
    e = emissions(panel, gl, observed)
    n, length, s, _ = e.shape
    alpha = np.empty((n, length, s, s))
    scale = np.empty((n, length))
    x = np.broadcast_to(np.outer(pi, pi), (n, s, s)) * e[:, 0]
    for t in range(length):
        if t:
            transition = (1.0 - rates[t - 1]) * np.eye(s) + rates[t - 1] * np.outer(np.ones(s), pi)
            x = np.einsum("ij,nik,kl->njl", transition, alpha[:, t - 1], transition) * e[:, t]
        scale[:, t] = x.sum(axis=(1, 2))
        alpha[:, t] = x / scale[:, t, None, None]
    beta = np.empty_like(alpha)
    beta[:, -1] = 1.0
    for t in range(length - 1, 0, -1):
        transition = (1.0 - rates[t - 1]) * np.eye(s) + rates[t - 1] * np.outer(np.ones(s), pi)
        future = e[:, t] * beta[:, t]
        beta[:, t - 1] = np.einsum("ij,njl,kl->nik", transition, future, transition) / scale[:, t, None, None]
    posterior = alpha * beta
    destinations = np.zeros(s)
    for t in range(1, length):
        r = rates[t - 1]
        transition = (1.0 - r) * np.eye(s) + r * np.outer(np.ones(s), pi)
        future = e[:, t] * beta[:, t] / scale[:, t, None, None]
        # Homologue 1 redraws into b (the other homologue moves by T): r pi_b * sum_a2 [sum_a1 alpha(a1, a2)] T(a2, b2).
        other_1 = np.einsum("nij,jl->nl", alpha[:, t - 1], transition)  # [n, b2]
        first = r * pi[None, :, None] * other_1[:, None, :] * future
        other_2 = np.einsum("nij,ik->nk", alpha[:, t - 1], transition)  # [n, b1]
        second = r * pi[None, None, :] * other_2[:, :, None] * future
        destinations += first.sum(axis=(0, 2)) + second.sum(axis=(0, 1))
    return dict(loglik=np.log(scale).sum(axis=1), posterior=posterior, destinations=destinations, emissions=e)


def loglik(panel, frequencies, gl, observed, rates, unknown_mass) -> np.ndarray:
    """float64[N] per-sample log likelihoods of the reference forward pass."""
    return forward_backward(panel, frequencies, gl, observed, rates, unknown_mass)["loglik"]


def occupancy(posterior) -> np.ndarray:
    """float64[S, L] expected copies per state and site, summed over samples (both homologues)."""
    return posterior.sum(axis=3).sum(axis=0).T + posterior.sum(axis=2).sum(axis=0).T


def carrier_probability(posterior) -> np.ndarray:
    """float64[N, K, L]: P(at least one homologue copies founder a)."""
    n, length, s, _ = posterior.shape
    out = np.empty((n, s - 1, length))
    for a in range(s - 1):
        out[:, a] = posterior[:, :, a, :].sum(axis=2) + posterior[:, :, :, a].sum(axis=2) - posterior[:, :, a, a]
    return out


def unknown_categories(posterior) -> np.ndarray:
    """float64[N, L, 3] posterior masses of 0, 1 and 2 unknown copies."""
    k = posterior.shape[-1] - 1
    two = posterior[:, :, k, k]
    one = posterior[:, :, k, :k].sum(axis=2) + posterior[:, :, :k, k].sum(axis=2)
    none = posterior[:, :, :k, :k].sum(axis=(2, 3))
    return np.stack([none, one, two], axis=-1)


def expected_flip_gains(panel, posterior, gl, observed) -> np.ndarray:
    """float64[K, L] expected complete-emission gains of flipping founder a's allele (both copies of an (a, a) pair):
    sum over observed cells and ordered pairs holding a of posterior x log(new emission / old emission); pair terms
    with zero posterior are skipped (so a log ratio of -inf there contributes nothing)."""
    panel = np.asarray(panel)
    n, length, s, _ = posterior.shape
    k = s - 1
    gains = np.zeros((k, length))
    for a in range(k):
        flipped = panel.copy()
        flipped[a] = 1 - flipped[a]
        mask = np.zeros((s, s), bool)
        mask[a, :] = True
        mask[:, a] = True
        for site in range(length):
            obs = observed[:, site]
            if not obs.any():
                continue
            old = np.einsum("nd,abd->nab", gl[obs, site], dosage_table(panel[:, site]))
            new = np.einsum("nd,abd->nab", gl[obs, site], dosage_table(flipped[:, site]))
            post = posterior[obs, site]
            use = (post > 0) & (old > 0) & mask[None]
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(use, np.log(np.where(use, new, 1.0)) - np.log(np.where(use, old, 1.0)), 0.0)
            gains[a, site] = np.where(use, post * ratio, 0.0).sum()
    return gains


def expected_gains(panel, frequencies, gl, observed, rates, unknown_mass) -> np.ndarray:
    """Expected complete-emission flip gains (K, L) of the reference E-step."""
    result = forward_backward(panel, frequencies, gl, observed, rates, unknown_mass)
    return expected_flip_gains(panel, result["posterior"], gl, observed)


def exact_flip_gains(panel, frequencies, gl, observed, rates, unknown_mass, per_sample: bool = False) -> np.ndarray:
    """Brute-force exact one-bit gains: log L(panel with bit (a, l) flipped) - log L(panel), frequencies fixed.
    float64[K, L] summed over samples, or float64[N, K, L] with ``per_sample``."""
    panel = np.asarray(panel)
    base = loglik(panel, frequencies, gl, observed, rates, unknown_mass)
    k, length = panel.shape
    out = np.empty((len(base), k, length))
    for a in range(k):
        for site in range(length):
            flipped = panel.copy()
            flipped[a, site] = 1 - flipped[a, site]
            out[:, a, site] = loglik(flipped, frequencies, gl, observed, rates, unknown_mass) - base
    return out if per_sample else out.sum(axis=0)


def row_codes(panel, site_frequency=None) -> np.ndarray:
    """float64[K]: each row's code as a haplotype drawn from the cohort, minus the summed log probability of its
    alleles at the sites' ALT frequencies ``site_frequency`` float[L] (None = 1/2 at every site)."""
    panel = np.asarray(panel)
    f = np.full(panel.shape[1], 0.5) if site_frequency is None else np.asarray(site_frequency, dtype=float)
    return -np.where(panel == 1, np.log(f)[None, :], np.log1p(-f)[None, :]).sum(axis=1)


def set_code(panel, site_frequency=None) -> float:
    """Code in nats of the unordered set of the panel's rows as independent draws from the cohort: the rows' codes
    minus log K!."""
    from math import lgamma

    return float(row_codes(panel, site_frequency).sum() - lgamma(len(panel) + 1.0))


# ---------------------------------------------------------------------------------------------------------------
# Thin constructors of package objects
# ---------------------------------------------------------------------------------------------------------------


def prepared(gl, observed, intervals_morgans, *, rate=3.0, unknown_mass=0.01, threads=1, lane_width=None):
    from haplotype_reconstruction.science.selection.path_model import PreparedBlock

    return PreparedBlock(
        np.array(gl, dtype=np.float64),
        np.array(observed, dtype=bool),
        np.asarray(intervals_morgans, dtype=np.float64),
        rate,
        unknown_mass,
        threads=threads,
        lane_width=lane_width,
    )
