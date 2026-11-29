"""Small synthetic pedigree-scoring inputs and slow, obviously-correct references (pedigree.md ps01-ps22).

The components are built from first principles, never from sample names or cohort labels (AGENTS 2.4): every sample
is a target and every other sample a candidate parent. Source laws come from the production source chain
(``read_sources.batch_laws``, one read class) on supplied symmetric log emissions; everything downstream (projection,
child terms, scores) is the production path. The references below are written from the documented formulas in plain
NumPy on tiny inputs (S <= 5 states, B <= 8 bins) and never call the code under test.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from haplotype_reconstruction.contracts.pedigree import (
    HammingTransition,
    PreparedChromosome,
    PreparedComponent,
    SourceLaws,
)
from haplotype_reconstruction.science.pedigree import projection, read_sources
from haplotype_reconstruction.science.pedigree.parameters import PedigreeParameters


# --------------------------------------------------------------------------------------------------- builders
def hamming(bins: int, states: int, rng, *, stay: float = 0.6) -> HammingTransition:
    """A valid painting transition: per boundary, one and two changes drawn small, same = the remainder, so that
    same + 2 (S - 1) one + (S - 1)^2 two = 1 and same > one > two (a copying chain)."""
    boundaries = max(bins - 1, 0)
    free = 1.0 - stay
    split = rng.uniform(0.6, 0.9, size=boundaries)
    one = free * split / (2 * (states - 1))
    two = free * (1 - split) / ((states - 1) ** 2)
    same = 1.0 - 2 * (states - 1) * one - (states - 1) ** 2 * two
    return HammingTransition(same, one, two)


def log_emissions(rng, n: int, states: int, bins: int, scale: float = 2.0) -> np.ndarray:
    """float64 [n, S*S, B] symmetric log bin emissions (the painting's ordered-pair emissions are symmetric)."""
    z = rng.normal(scale=scale, size=(n, bins, states, states))
    z = 0.5 * (z + z.swapaxes(-1, -2))
    return np.ascontiguousarray(z.transpose(0, 2, 3, 1).reshape(n, states * states, bins))


def genotype_likelihoods(rng, n: int, markers: int) -> np.ndarray:
    """Normalised GL rows with a floor (no exact zeros), some sharp, some diffuse."""
    gl = rng.dirichlet((0.4, 0.4, 0.4), size=(n, markers))
    gl = np.maximum(gl, 1e-4)
    return gl / gl.sum(axis=2, keepdims=True)


def component(
    seed: int = 1,
    *,
    n: int = 6,
    states: int = 4,
    bins: int = 5,
    per_bin: int | np.ndarray = 3,
    unavailable: tuple[int, ...] = (),
    observed_share: float = 0.8,
    index: int = 0,
    emissions: np.ndarray | None = None,
    gl: np.ndarray | None = None,
    observed: np.ndarray | None = None,
    named: np.ndarray | None = None,
    selector: np.ndarray | None = None,
) -> PreparedComponent:
    """A prepared component of ``n`` samples, ``states`` labels (BACKGROUND last), ``bins`` bins without read state.

    Named founders carry called and uncalled alleles; ``unavailable`` samples are evidence-free (uniform chain)."""
    rng = np.random.default_rng(seed)
    sizes = np.broadcast_to(np.asarray(per_bin, dtype=np.int64), (bins,)).copy()
    markers = int(sizes.sum())
    transition = hamming(bins, states, rng)
    if emissions is None:
        emissions = log_emissions(rng, n, states, bins)
    if gl is None:
        gl = genotype_likelihoods(rng, n, markers)
    if observed is None:
        observed = rng.uniform(size=(n, markers)) < observed_share
    if named is None:
        named = rng.integers(0, 2, size=(states - 1, markers)).astype(np.int8)
        named[rng.uniform(size=named.shape) < 0.15] = -1
    if selector is None:
        selector = rng.uniform(0.02, 0.2, size=bins - 1)
    available = np.ones(n, dtype=bool)
    available[list(unavailable)] = False
    laws = source_laws(emissions, transition, selector, available, named, sizes, gl, observed)
    classes = rng.integers(-1, states - 1, size=(n, bins, 2)).astype(np.int16)
    anchored = np.concatenate((np.any(named >= 0, axis=1), [False]))
    return PreparedComponent(
        index, np.ascontiguousarray(named, dtype=np.int8), sizes, anchored, transition, laws, 0.02,
        np.ascontiguousarray(selector, dtype=np.float64), np.ascontiguousarray(gl, dtype=np.float64),
        np.ascontiguousarray(observed, dtype=bool), classes,
    )


def source_laws(emissions, transition, selector, available, named, bin_sizes, gl, observed) -> SourceLaws:
    """SourceLaws from the production scalar source chain (read_sources.batch_laws, one read class)."""
    markers = read_sources.MarkerInputs(
        state_alt=projection.marker_state_alt(np.asarray(named, dtype=np.int8)),
        gl=np.ascontiguousarray(gl, dtype=np.float64), observed=np.ascontiguousarray(observed, dtype=bool),
        site=np.arange(int(np.sum(bin_sizes)), dtype=np.int64), bin_sizes=np.asarray(bin_sizes, dtype=np.int64),
    )
    laws = read_sources.batch_laws(np.ascontiguousarray(emissions, dtype=np.float64), transition,
                                   np.ascontiguousarray(selector, dtype=np.float64),
                                   np.ascontiguousarray(available, dtype=bool), markers)
    return SourceLaws(laws["pair_mass"], laws["pi"], laws["diagonal_flow"], laws["outgoing_flow"],
                      laws["incoming_flow"], laws["background_alt"], np.asarray(available, dtype=bool))


def chromosome(contig: str, components: tuple[PreparedComponent, ...], morgans: float = 1.0) -> PreparedChromosome:
    return PreparedChromosome(contig, len(components), tuple(components), None, morgans)


def parameters(**scoring) -> PedigreeParameters:
    config = PedigreeParameters()
    if scoring:
        config = replace(config, scoring=replace(config.scoring, **scoring))
    return config


# --------------------------------------------------------------------------------------------------- references
def ordered_pairs(states: int) -> np.ndarray:
    """int [S*S, 2]: ordered diplotypes (first, second), index first * S + second."""
    return np.array(list(itertools.product(range(states), repeat=2)))


def hamming_matrix(transition: HammingTransition, boundary: int, states: int) -> np.ndarray:
    """Dense S^2 x S^2 ordered-diplotype transition: same / one change / two changes."""
    pairs = ordered_pairs(states)
    changes = (pairs[:, None, 0] != pairs[None, :, 0]).astype(int) + (pairs[:, None, 1] != pairs[None, :, 1])
    values = np.array([transition.same[boundary], transition.one_change[boundary], transition.two_changes[boundary]])
    return values[changes]


def source_reference(emissions_n: np.ndarray, transition: HammingTransition, selector: np.ndarray, states: int):
    """Brute-force source laws of ONE sample from log emissions [S*S, B] (uniform diplotype prior, Hamming
    transition), with an independent meiotic selector (stationary at 1/2, switch probability tau_b).

    Returns (posterior [B, S, S] of the ordered diplotype, pi [B, S], joint transmitted [B-1, S, S])."""
    bins = emissions_n.shape[1]
    size = states * states
    e = np.exp(emissions_n - emissions_n.max(axis=0, keepdims=True))  # [S*S, B], per-bin constants cancel
    alpha = np.empty((bins, size))
    beta = np.empty((bins, size))
    a = np.full(size, 1.0 / size) * e[:, 0]
    alpha[0] = a / a.sum()
    mats = [hamming_matrix(transition, b, states) for b in range(bins - 1)]
    for b in range(1, bins):
        a = (alpha[b - 1] @ mats[b - 1]) * e[:, b]
        alpha[b] = a / a.sum()
    beta[-1] = 1.0
    for b in range(bins - 2, -1, -1):
        v = mats[b] @ (e[:, b + 1] * beta[b + 1])
        beta[b] = v / v.max()
    post = alpha * beta
    post /= post.sum(axis=1, keepdims=True)
    pairs = ordered_pairs(states)
    pi = np.zeros((bins, states))
    for h in range(2):
        np.add.at(pi.T, pairs[:, h], 0.5 * post.T)
    joint = np.zeros((max(bins - 1, 0), states, states))
    for b in range(bins - 1):
        xi = alpha[b][:, None] * mats[b] * (e[:, b + 1] * beta[b + 1])[None, :]
        xi /= xi.sum()
        tau = selector[b]
        for h in range(2):
            for h2 in range(2):
                weight = 0.5 * ((1 - tau) if h == h2 else tau)
                np.add.at(joint[b], (pairs[:, None, h].repeat(size, 1), pairs[None, :, h2].repeat(size, 0)),
                          weight * xi)
    return post.reshape(bins, states, states), pi, joint


def unordered_masses(post: np.ndarray) -> np.ndarray:
    """[B, F] upper-triangle unordered pair masses p(a, b) + p(b, a) (p(a, a) on the diagonal)."""
    states = post.shape[1]
    first, second = np.triu_indices(states)
    return np.where(first == second, post[:, first, second], post[:, first, second] + post[:, second, first])


def site_likelihood(gl: np.ndarray, first_alt: float, second_alt: float, repeated_named: bool) -> float:
    """Child likelihood of one observed marker given the two transmitted ALT probabilities (independent alleles;
    two copies of one named founder share one physical allele). Unscaled: sum_g GL_g P(g)."""
    if repeated_named and 0.0 < first_alt < 1.0:
        return (1 - first_alt) * gl[0] + first_alt * gl[2]
    p0 = (1 - first_alt) * (1 - second_alt)
    p2 = first_alt * second_alt
    return gl[0] * p0 + gl[1] * (1 - p0 - p2) + gl[2] * p2


def dense_bridge(p, candidate: int, boundary: int) -> np.ndarray:
    """S x S bridge of a candidate at a boundary from its documented operator form (projection.py): T = diag(stay) +
    alpha beta^T off the diagonal + the pivot row arm and column arm, then the excursion T' = (1 - k) T + k U."""
    states = p.n_states
    stay, alpha, beta = p.stay[candidate, boundary], p.alpha[candidate, boundary], p.beta[candidate, boundary]
    row_arm, column_arm = p.row_arm[candidate, boundary], p.column_arm[candidate, boundary]
    pivot = int(p.pivot[candidate, boundary])
    t = np.outer(alpha, beta)
    if pivot >= 0:
        t[pivot, :] += row_arm
        t[:, pivot] += column_arm
    np.fill_diagonal(t, stay)
    k = float(p.excursion[candidate, boundary])
    return (1 - k) * t + k / states


def null_kernel(transition: HammingTransition, theta: float, boundary: int, states: int, frequency: np.ndarray):
    """S x S null-slot kernel (ChildTerms): keep with diagonal - off of the single-homologue copying kernel mixed
    with the meiotic selector, otherwise redraw from ``frequency`` (the child's null frequency at bin b + 1)."""
    same, one, two = transition.same[boundary], transition.one_change[boundary], transition.two_changes[boundary]
    diagonal = (1 - theta) * (same + (states - 1) * one) + theta / states
    off = (1 - theta) * (one + (states - 1) * two) + theta / states
    return (diagonal - off) * np.eye(states) + states * off * frequency[None, :]


def null_frequency(pi: np.ndarray, available: np.ndarray, prior: float) -> np.ndarray:
    """[N, B, S] leave-one-out frequency of the other available samples' transmitted states + w / S pseudo-count."""
    states = pi.shape[2]
    weight = available.astype(float)
    total = np.einsum("n,nbs->bs", weight, pi)
    out = np.empty_like(pi)
    for child in range(pi.shape[0]):
        counts = total - weight[child] * pi[child] + prior / states
        out[child] = counts / counts.sum(axis=1, keepdims=True)
    return out


def forward_reference(p, component: PreparedComponent, child: int, first: int, second: int, mode: int,
                      prior: float = 1.0) -> tuple[float, int]:
    """Configuration log likelihood of ``child`` (mode 0: M0, 1: M1 with ``first``, 2: M2 with both) by a dense
    forward pass over the ordered transmitted pair: initial slot laws, at each bin edge the first slot's transition
    then the second's (a candidate's bridge with its excursion, else the null kernel), and the product of the
    observed markers' likelihoods at full strength. Returns (log likelihood without the code's per-marker scale,
    observed marker count)."""
    states, bins = p.n_states, p.n_bins
    nf = null_frequency(np.asarray(p.pi), np.asarray(p.available), prior)[child]
    slot_parent = [first if mode >= 1 else -1, second if mode == 2 else -1]
    laws = [p.pi[q, 0] if q >= 0 else nf[0] for q in slot_parent]
    current = np.outer(laws[0], laws[1])
    total = 0.0
    count = 0
    for b in range(bins):
        if b > 0:
            for axis, q in enumerate(slot_parent):
                t = (dense_bridge(p, q, b - 1) if q >= 0 else
                     null_kernel(component.transition, component.selector_switch_probability[b - 1], b - 1, states,
                                 nf[b]))
                current = t.T @ current if axis == 0 else current @ t
        log_emission = np.zeros((states, states))
        for m in range(p.bin_start[b], p.bin_stop[b]):
            if not component.observed[child, m]:
                continue
            count += 1
            for f in range(states):
                for s in range(states):
                    a = p.candidate_alt[slot_parent[0], m, f] if slot_parent[0] >= 0 else p.state_alt[f, m]
                    c = p.candidate_alt[slot_parent[1], m, s] if slot_parent[1] >= 0 else p.state_alt[s, m]
                    log_emission[f, s] += np.log(site_likelihood(component.genotype_likelihoods[child, m], a, c,
                                                                 f == s and f < states - 1))
        top = log_emission.max()
        current = current * np.exp(log_emission - top)
        mass = current.sum()
        total += np.log(mass) + top
        current = current / mass
    return total, count


def sinkhorn_offdiagonal(row: np.ndarray, column: np.ndarray, iterations: int = 20000) -> np.ndarray:
    """Maximum-entropy nonnegative S x S matrix with zero diagonal and the given row and column sums (iterative
    proportional fitting on the off-diagonal support, a product form r_i c_j there)."""
    states = len(row)
    support = 1.0 - np.eye(states)
    x = support.copy()
    for _ in range(iterations):
        x *= (row / np.maximum(x.sum(axis=1), 1e-300))[:, None]
        x *= (column / np.maximum(x.sum(axis=0), 1e-300))[None, :]
        if np.max(np.abs(x.sum(axis=1) - row)) < 1e-15:
            break
    return x
