"""Exact reference posteriors for tiny two-generation phase families.

The documented joint model of docs/methods/phase.md (fp02-fp04) is summed over every joint configuration of every
family member: free label chains (reset with a destination law), linked slots {copy parental homologue 0, copy
homologue 1, not-a-copy with label l} with the Haldane switch, entry alpha pi_l and exit beta / 2, and each sample's
own site likelihood counted once. No sample is fixed at a MAP state, so a child's reads reach its parent's labels and
return to the child exactly once.

The tiny world has one released site per bin and bin emissions E = log(site ratio), so the bin model of the solve and
the site model of the switch-zone kernel are the same numbers. ``ExactFamily`` runs a forward-backward over the joint
product chain (the sum over all joint paths, organised by site); ``brute_force_loso`` forms the weight of every joint
path explicitly and shares no recursion with it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

import numpy as np

from haplotype_reconstruction.science.phase.parameters import (
    LABEL_SWITCH_MINIMUM,
    MEIOSIS_SWITCH_MINIMUM,
    NOT_COPY_TRANSITION_MINIMUM,
)


@dataclass(frozen=True)
class TinyFamily:
    """par int64 [N, 2] (-1 free; a parent is unlinked and precedes its children), alleles int8 [S, W] (panel allele
    of each label), gl float32 [N, W, 3] (P(reads | genotype)), d_morgans float64 [W - 1], copy_rate (label resets per
    Morgan), failure_rate (per Morgan), failure_length (Morgans), destination float64 [S], epsilon (pair departure
    probability of the release's site model), truth (simulated labels, states and carried alleles, when drawn)."""

    par: np.ndarray
    alleles: np.ndarray
    gl: np.ndarray
    d_morgans: np.ndarray
    copy_rate: float
    failure_rate: float
    failure_length: float
    destination: np.ndarray
    epsilon: float
    truth: dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return int(self.par.shape[0])

    @property
    def S(self) -> int:
        return int(self.alleles.shape[0])

    @property
    def W(self) -> int:
        return int(self.alleles.shape[1])


def edge_laws(fam: TinyFamily) -> dict:
    """Per-edge probabilities with the package's floors (inputs.edge_rates, switch_refine._site_copy_reset_vector,
    transitions.failure_edge_params): label reset, meiosis switch, not-a-copy entry and exit, and the initial
    not-a-copy mass (model.LabelModel)."""
    d = np.asarray(fam.d_morgans, dtype=np.float64)
    reset = np.clip(-np.expm1(-fam.copy_rate * d), LABEL_SWITCH_MINIMUM, 1.0 - LABEL_SWITCH_MINIMUM)
    theta = np.clip(-0.5 * np.expm1(-2.0 * d), MEIOSIS_SWITCH_MINIMUM, 0.5)
    lam, mu = float(fam.failure_rate), 1.0 / float(fam.failure_length)
    share = lam / (lam + mu)
    z = np.maximum(-np.expm1(-(lam + mu) * d), NOT_COPY_TRANSITION_MINIMUM)
    top = np.nextafter(1.0, 0.0)
    occupancy = lam * float(fam.failure_length)
    return {
        "reset": reset,
        "theta": theta,
        "alpha": np.minimum(share * z, top),
        "beta": np.minimum((1.0 - share) * z, top),
        "bottom": occupancy / (1.0 + occupancy),
    }


def site_ratios(fam: TinyFamily) -> np.ndarray:
    """float64 [N, W, S, S]: the release's centred site likelihood ratio of every ordered label pair
    (gauge_fb._site_pair_ratio with no flip, no misread and the uniform cohort law of the test builders): each
    homologue carries its label's panel allele or, with e = 1 - sqrt(1 - epsilon), an allele drawn at 1/2."""
    e = 1.0 - math.sqrt(1.0 - fam.epsilon) if fam.epsilon > 0.0 else 0.0
    keep = 1.0 - e
    a = np.asarray(fam.alleles)
    h0 = keep * (a == 0) + 0.5 * e  # [S, W] probability that the homologue carries allele 0
    h1 = keep * (a == 1) + 0.5 * e
    g = np.asarray(fam.gl, dtype=np.float32).astype(np.float64)  # the kernels read the float32 values
    g = g / g.max(axis=2, keepdims=True)
    g0, g1, g2 = (g[:, :, j][:, :, None, None] for j in range(3))
    a0x, a1x = h0.T[None, :, :, None], h1.T[None, :, :, None]
    a0y, a1y = h0.T[None, :, None, :], h1.T[None, :, None, :]
    value = a0x * a0y * g0 + a1x * a1y * g2 + (a0x * a1y + a1x * a0y) * g1
    background = (g[:, :, 0] + g[:, :, 1] + g[:, :, 2]) / 3.0
    return value / background[:, :, None, None]


def slot_matrices(fam: TinyFamily) -> dict:
    """Transition matrices [W - 1, n, n] and initial laws [n] of a free slot (n = S) and a linked slot (n = S + 2:
    copy 0, copy 1, not-a-copy l), as kernels._slot_log_transition_kernel and kernels.slot_init define them."""
    S, laws = fam.S, edge_laws(fam)
    pi = np.asarray(fam.destination, dtype=np.float64)
    edges = fam.W - 1
    free = np.empty((edges, S, S))
    linked = np.zeros((edges, S + 2, S + 2))
    for e in range(edges):
        rho, theta, alpha, beta = (float(laws[k][e]) for k in ("reset", "theta", "alpha", "beta"))
        free[e] = rho * pi[None, :]
        free[e][np.arange(S), np.arange(S)] = 1.0 - rho * (1.0 - pi)
        linked[e, :2, :2] = (1.0 - alpha) * np.array([[1.0 - theta, theta], [theta, 1.0 - theta]])
        linked[e, :2, 2:] = alpha * pi[None, :]
        linked[e, 2:, :2] = 0.5 * beta
        linked[e, 2:, 2:] = (1.0 - beta) * free[e]
    bottom = float(laws["bottom"])
    init_linked = np.concatenate((np.full(2, 0.5 * (1.0 - bottom)), bottom * pi))
    return {"free": free, "linked": linked, "init_free": pi.copy(), "init_linked": init_linked}


def _sample_factor(par: np.ndarray, n: int, sizes: list[int], ratio: np.ndarray):
    """(involved axes ascending, label index arrays of the two slots over them, factor [W, *involved])."""
    involved = sorted({2 * n, 2 * n + 1} | {2 * int(p) + j for p in par[n] if p >= 0 for j in (0, 1)})
    grid = np.indices([sizes[a] for a in involved])
    pos = {a: j for j, a in enumerate(involved)}
    labels = []
    for k in (0, 1):
        s = grid[pos[2 * n + k]]
        p = int(par[n, k])
        if p < 0:
            labels.append(s)
        else:
            labels.append(np.where(s == 0, grid[pos[2 * p]], np.where(s == 1, grid[pos[2 * p + 1]], s - 2)))
    return involved, labels[0], labels[1], ratio[:, labels[0], labels[1]]


class ExactFamily:
    """Exact posteriors of a TinyFamily by forward-backward over the joint chain of all 2 N slots.

    ``pins``: (sample, site, mask [S, S]) factors on an unlinked sample's ordered label pair, used to fix the
    homologue order of a parent (the joint is symmetric under exchanging a parent's homologues together with its
    children's sources, so a source posterior needs a frame)."""

    def __init__(self, fam: TinyFamily, pins=()):
        par = np.asarray(fam.par, dtype=np.int64)
        N, S, W = fam.N, fam.S, fam.W
        for n in range(N):
            for p in par[n]:
                if p >= 0 and (p >= n or np.any(par[p] >= 0)):
                    raise ValueError("a parent must be unlinked and precede its children")
        self.fam, self.pins = fam, tuple(pins)
        self.nax = 2 * N
        linked = [bool(par[a // 2, a % 2] >= 0) for a in range(self.nax)]
        self.sizes = [S + 2 if flag else S for flag in linked]
        laws = slot_matrices(fam)
        self.trans = [laws["linked"] if flag else laws["free"] for flag in linked]
        init = [laws["init_linked"] if flag else laws["init_free"] for flag in linked]
        ratio = site_ratios(fam)
        self.factors = [_sample_factor(par, n, self.sizes, ratio[n]) for n in range(N)]
        pred = init[0]
        for a in range(1, self.nax):
            pred = np.multiply.outer(pred, init[a])
        self.pred: list = [None] * W  # P(joint state at t, data before t), normalised
        self.back: list = [None] * W  # P(data after t | joint state at t), normalised
        for t in range(W):
            pred = pred / pred.sum()
            self.pred[t] = pred
            if t + 1 < W:
                pred = self._advance(pred * self._emission(t), t, True)
        back = np.ones(self.sizes)
        for t in range(W - 1, -1, -1):
            self.back[t] = back
            if t > 0:
                back = self._advance(back * self._emission(t), t - 1, False)
                back = back / back.sum()

    def _shape(self, involved) -> list[int]:
        return [self.sizes[a] if a in involved else 1 for a in range(self.nax)]

    def _emission(self, t: int, skip: int = -1):
        out = 1.0
        for n, (involved, _, _, factor) in enumerate(self.factors):
            if n != skip:
                out = out * factor[t].reshape(self._shape(involved))
        for n, site, mask in self.pins:
            if site == t:
                out = out * np.asarray(mask, dtype=np.float64).reshape(self._shape((2 * n, 2 * n + 1)))
        return out

    def _advance(self, tensor: np.ndarray, edge: int, forward: bool) -> np.ndarray:
        for a in range(self.nax):
            tensor = np.moveaxis(np.tensordot(tensor, self.trans[a][edge], axes=([a], [0 if forward else 1])), -1, a)
        return tensor

    def posterior(self, c: int, t: int, *, own_site: bool):
        """(label pair [S, S], slot states [n0, n1]) of sample c at site t given every sample's reads, with
        (``own_site``) or without c's own reads at t (the leave-one-site-out convention of the switch zone)."""
        joint = self.pred[t] * self.back[t] * self._emission(t, -1 if own_site else c)
        joint = joint / joint.sum()
        involved, lab0, lab1, _ = self.factors[c]
        marginal = joint.sum(axis=tuple(a for a in range(self.nax) if a not in involved))
        S = self.fam.S
        pair = np.zeros((S, S))
        np.add.at(pair, (lab0, lab1), marginal)
        own = (involved.index(2 * c), involved.index(2 * c + 1))
        states = marginal.sum(axis=tuple(j for j in range(len(involved)) if j not in own))
        return pair, states

    def loso(self, c: int, t: int):
        return self.posterior(c, t, own_site=False)


def brute_force_loso(fam: TinyFamily, c: int, t: int):
    """The same two posteriors as ExactFamily.loso from the explicit weight of every joint path (m ** W of them,
    m the number of joint site states): initial law x transitions x every emission except sample c's at site t."""
    par = np.asarray(fam.par, dtype=np.int64)
    N, S, W = fam.N, fam.S, fam.W
    linked = [bool(par[a // 2, a % 2] >= 0) for a in range(2 * N)]
    sizes = [S + 2 if flag else S for flag in linked]
    states = list(itertools.product(*[range(size) for size in sizes]))
    m = len(states)
    laws, ratio = slot_matrices(fam), site_ratios(fam)

    def label(n: int, k: int, st) -> int:  # kernels.slot_label
        s, p = st[2 * n + k], int(par[n, k])
        if p < 0:
            return s
        return st[2 * p + s] if s < 2 else s - 2

    emission = np.ones((W, m))
    for i in range(W):
        for j, st in enumerate(states):
            for n in range(N):
                if not (n == c and i == t):
                    emission[i, j] *= ratio[n, i, label(n, 0, st), label(n, 1, st)]
    initial = np.ones(m)
    for j, st in enumerate(states):
        for a, s in enumerate(st):
            initial[j] *= (laws["init_linked"] if linked[a] else laws["init_free"])[s]
    weight = initial * emission[0]
    for i in range(1, W):
        step = np.ones((1, 1))
        for a in range(2 * N):  # Kronecker product in axis order = the order of itertools.product
            step = np.kron(step, (laws["linked"] if linked[a] else laws["free"])[i - 1])
        weight = weight[..., None] * step.reshape((1,) * (i - 1) + (m, m)) * emission[i]
    marginal = weight.sum(axis=tuple(i for i in range(W) if i != t))
    marginal = marginal / marginal.sum()
    pair = np.zeros((S, S))
    slots = np.zeros((sizes[2 * c], sizes[2 * c + 1]))
    for j, st in enumerate(states):
        pair[label(c, 0, st), label(c, 1, st)] += marginal[j]
        slots[st[2 * c], st[2 * c + 1]] += marginal[j]
    return pair, slots


def draw_family(
    rng: np.random.Generator,
    par,
    S: int,
    W: int,
    depth,
    d_morgans,
    copy_rate: float,
    *,
    failure_rate: float = 0.2,
    failure_length: float = 0.0025,
    destination=None,
    epsilon: float = 0.005,
    read_error: float = 0.01,
    alleles=None,
) -> TinyFamily:
    """One family drawn from the model the inference assumes: slot chains from the same matrices, carried alleles with
    the site model's departure, reads at Poisson depth ``depth`` [N] with a symmetric error, and their exact
    genotype likelihoods. ``truth``: labels int64 [N, 2, W], states int64 [N, 2, W], carried int8 [N, 2, W]."""
    par = np.asarray(par, dtype=np.int64)
    N = par.shape[0]
    destination = np.full(S, 1.0 / S) if destination is None else np.asarray(destination, dtype=np.float64)
    panel = rng.integers(0, 2, size=(S, W)).astype(np.int8) if alleles is None else np.asarray(alleles, dtype=np.int8)
    d = np.broadcast_to(np.asarray(d_morgans, dtype=np.float64), (W - 1,)).copy()
    shell = TinyFamily(par, panel, np.ones((N, W, 3), np.float32), d, copy_rate, failure_rate, failure_length,
                       destination, epsilon)
    laws = slot_matrices(shell)
    states = np.zeros((N, 2, W), dtype=np.int64)
    labels = np.zeros((N, 2, W), dtype=np.int64)
    for n in range(N):
        for k in range(2):
            p = int(par[n, k])
            trans, init = (laws["linked"], laws["init_linked"]) if p >= 0 else (laws["free"], laws["init_free"])
            s = int(rng.choice(len(init), p=init))
            for i in range(W):
                if i:
                    s = int(rng.choice(len(init), p=trans[i - 1][s]))
                states[n, k, i] = s
                labels[n, k, i] = s if p < 0 else (labels[p, s, i] if s < 2 else s - 2)
    e = 1.0 - math.sqrt(1.0 - epsilon) if epsilon > 0.0 else 0.0
    carried = panel[labels, np.arange(W)[None, None, :]]
    depart = rng.random((N, 2, W)) < e
    carried = np.where(depart, rng.integers(0, 2, size=(N, 2, W)), carried).astype(np.int8)
    total = rng.poisson(np.asarray(depth, dtype=np.float64)[:, None], size=(N, W))
    p_alt = np.array([read_error, 0.5, 1.0 - read_error])
    alt = rng.binomial(total, p_alt[carried.sum(axis=1)])
    gl = p_alt[None, None, :] ** alt[:, :, None] * (1.0 - p_alt[None, None, :]) ** (total - alt)[:, :, None]
    gl = (gl / gl.max(axis=2, keepdims=True)).astype(np.float32)
    truth = {"labels": labels, "states": states, "carried": carried, "depth": total, "alt": alt}
    return TinyFamily(par, panel, gl, d, copy_rate, failure_rate, failure_length, destination, epsilon, truth)
