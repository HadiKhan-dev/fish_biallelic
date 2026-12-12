"""Small synthetic inputs and plain reference statements for the family-phase method tests (docs/methods/phase.md).

The reference functions restate the documented model in plain Python/NumPy (the joint objective J, the block move
semantics, brute-force block enumeration and sum-product posteriors) and never call the code under test. The component
builder makes a tiny but complete PhaseComponentInputs (painting, refit, pedigree, map) from a fixed seed.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from haplotype_reconstruction.contracts.pedigree import ParentEdges
from haplotype_reconstruction.contracts.phase import (
    PhaseBins,
    PhaseComponentInputs,
    PhaseMap,
    PhaseObservations,
    PhasePainting,
    PhaseRates,
    PhaseRefit,
    PhaseStates,
    PhaseTransitions,
)
from haplotype_reconstruction.science.phase.model import LabelModel
from haplotype_reconstruction.science.phase.parameters import PhaseParameters


# ----------------------------------------------------------------------------------------------- model inputs
def symmetric_emissions(rng, N, S, B, scale=2.0):
    """float64 [N, S, S, B] random log emissions, symmetric in the label pair (as the painting's are)."""
    raw = rng.normal(0.0, scale, size=(N, S, S, B))
    return np.ascontiguousarray((raw + raw.transpose(0, 2, 1, 3)) / 2.0)


def random_rates(rng, B, S=None):
    """Per-edge probabilities away from every clip bound; with ``S``, a random (non-uniform) destination law of the
    label resets, else the uniform one."""
    return PhaseRates(
        rng.uniform(0.02, 0.3, B - 1),
        rng.uniform(0.01, 0.3, B - 1),
        rng.uniform(1e-3, 0.05, B - 1),
        rng.uniform(0.05, 0.6, B - 1),
        None if S is None else rng.dirichlet(np.full(S, 2.0)),
    )


def label_model(E, par, rates, config=None, reverse=False):
    return LabelModel(
        E,
        np.asarray(par, dtype=np.int64),
        rates.reset,
        rates.theta_m,
        rates.alpha,
        rates.beta,
        PhaseParameters() if config is None else config,
        reverse=reverse,
        destination=rates.destination,
    )


def depths(par):
    """Ancestry depth of each sample (0 without a linked parent)."""
    par = np.asarray(par)
    depth = np.zeros(len(par), dtype=int)
    for _ in range(len(par) + 1):
        for c in range(len(par)):
            for p in par[c]:
                if p >= 0:
                    depth[c] = max(depth[c], depth[p] + 1)
    return depth


def topological(par):
    depth = depths(par)
    return sorted(range(len(par)), key=lambda i: (depth[i], i))


def random_state(rng, par, S, B, not_copy=0.1):
    """A consistent configuration: random free labels; linked homologues copy a parental homologue (V 0/1), with
    probability ``not_copy`` per bin not a copy (V 2, free label)."""
    par = np.asarray(par)
    N = len(par)
    X = rng.integers(0, S, size=(N, 2, B)).astype(np.int64)
    V = np.full((N, 2, B), -1, dtype=np.int8)
    for n in topological(par):
        for k in range(2):
            p = par[n, k]
            if p >= 0:
                V[n, k] = rng.choice(3, size=B, p=[(1 - not_copy) / 2, (1 - not_copy) / 2, not_copy])
                src = np.where(V[n, k] == 1, X[p, 1], X[p, 0])
                X[n, k] = np.where(V[n, k] < 2, src, X[n, k])
    return X, V


def children_tracks(par, n):
    """Encoded child tracks 2c + k of sample n, ascending."""
    par = np.asarray(par)
    return sorted(2 * c + k for c in range(len(par)) for k in range(2) if par[c, k] == n)


# ----------------------------------------------------------------------------------------------- reference J
class Reference:
    """The documented joint objective J (phase.md FP03 with the FP02 transition laws), in plain Python."""

    def __init__(self, E, par, rates, config=None):
        config = PhaseParameters() if config is None else config
        self.E = np.asarray(E, dtype=np.float64)
        self.par = np.asarray(par)
        self.N, self.S, _, self.B = self.E.shape
        S = self.S
        reset, tm = np.asarray(rates.reset), np.asarray(rates.theta_m)
        al, be = np.asarray(rates.alpha), np.asarray(rates.beta)
        pi = np.full(S, 1.0 / S) if rates.destination is None else np.asarray(rates.destination, dtype=float)
        # a label track resets with probability r and copies a label drawn from pi: it stays on L with 1 - r (1 - pi_L)
        # and moves into L with r pi_L (painting.transitions)
        self.lstay = [[math.log(1 - r * (1 - pi[x])) for x in range(S)] for r in reset]
        self.lmove = [[math.log(r * pi[x]) for x in range(S)] for r in reset]
        self.ldest = [math.log(p) for p in pi]
        self.mstay = [math.log(1 - t) for t in tm]
        self.mmove = [math.log(t) for t in tm]
        self.ain = [math.log(a) for a in al]
        self.astay = [math.log(1 - a) for a in al]
        self.bout = [math.log(b) for b in be]
        self.bstay = [math.log(1 - b) for b in be]
        occupancy = config.failure_rate * config.failure_length
        bottom = occupancy / (1 + occupancy)
        self.init_copy = math.log((1 - bottom) / 2)
        self.init_bottom = math.log(bottom)  # plus the label's ldest

    def slot_transition(self, e, s_prev, x_prev, s, x):
        """log P of a linked homologue's move across edge e (between bins e and e + 1)."""
        if s_prev < 2 and s < 2:
            return self.astay[e] + (self.mstay[e] if s_prev == s else self.mmove[e])
        if s_prev < 2:  # enters not-a-copy: the label is drawn from the destination law
            return self.ain[e] + self.ldest[x]
        if s >= 2:  # stays out: a free label move
            return self.bstay[e] + (self.lstay[e][x] if x_prev == x else self.lmove[e][x])
        return self.bout[e] + math.log(0.5)  # leaves to either parental homologue

    def sample_terms(self, n, X, V):
        """Sample n's terms: emissions in bin order, then each homologue's transition (and initial) terms."""
        terms = [self.E[n, X[n, 0, b], X[n, 1, b], b] for b in range(self.B)]
        for k in range(2):
            if self.par[n, k] < 0:
                terms.append(self.ldest[X[n, k, 0]])  # a free label starts from the destination law
                terms += [
                    self.lstay[b - 1][X[n, k, b]] if X[n, k, b] == X[n, k, b - 1] else self.lmove[b - 1][X[n, k, b]]
                    for b in range(1, self.B)
                ]
            else:
                terms.append(self.init_copy if V[n, k, 0] < 2 else self.init_bottom + self.ldest[X[n, k, 0]])
                terms += [
                    self.slot_transition(b - 1, V[n, k, b - 1], X[n, k, b - 1], V[n, k, b], X[n, k, b])
                    for b in range(1, self.B)
                ]
        return math.fsum(terms)

    def objective(self, X, V):
        return math.fsum(self.sample_terms(n, X, V) for n in range(self.N))


# ----------------------------------------------------------------------------------------------- block moves
def apply_block(par, X, V, n, path0, path1, gpath):
    """The documented block move of sample n on copies of (X, V): a linked slot's state s < 2 copies parental
    homologue s, s >= 2 is not a copy with label s - 2; a free slot's state is its label; gauge 1 reads every child's
    chain for n flipped at that bin; copied labels of descendants follow their parents."""
    par = np.asarray(par)
    X, V = X.copy(), V.copy()
    for k, path in ((0, np.asarray(path0)), (1, np.asarray(path1))):
        p = par[n, k]
        if p >= 0:
            V[n, k] = np.where(path < 2, path, 2)
            X[n, k] = np.where(path >= 2, path - 2, np.where(path == 1, X[p, 1], X[p, 0]))
        else:
            X[n, k] = path
    g = np.asarray(gpath)
    for t in children_tracks(par, n):
        c, k = divmod(t, 2)
        flip = (g == 1) & (V[c, k] < 2)
        V[c, k] = np.where(flip, V[c, k] ^ 1, V[c, k])
    for m in topological(par):
        for k in range(2):
            p = par[m, k]
            if p >= 0:
                src = np.where(V[m, k] == 1, X[p, 1], X[p, 0])
                X[m, k] = np.where(V[m, k] < 2, src, X[m, k])
    return X, V


def block_paths(par, n, S, B):
    """Every path of n's block: (path0, path1, gauge path), the gauge starting at zero at bin 0."""
    par = np.asarray(par)
    n0 = S + 2 if par[n, 0] >= 0 else S
    n1 = S + 2 if par[n, 1] >= 0 else S
    G = 2 if children_tracks(par, n) else 1
    gauges = [(0,) + rest for rest in itertools.product(range(G), repeat=B - 1)]
    for p0 in itertools.product(range(n0), repeat=B):
        for p1 in itertools.product(range(n1), repeat=B):
            for g in gauges:
                yield np.array(p0), np.array(p1), np.array(g)


def enumerate_block(reference, X, V, n):
    """(objective of every block path [P], paths): J after applying each path of n's block to (X, V)."""
    values, paths = [], []
    for path in block_paths(reference.par, n, reference.S, reference.B):
        X1, V1 = apply_block(reference.par, X, V, n, *path)
        values.append(reference.objective(X1, V1))
        paths.append(path)
    return np.asarray(values), paths


def block_states(par, n, path):
    """Per bin, the (state of slot 0, state of slot 1) of a block path."""
    return list(zip(path[0].tolist(), path[1].tolist(), strict=True))


# ----------------------------------------------------------------------------------------------- component inputs
def founder_panel(rng, K, L, min_diff=0.4):
    """int8 [K, L] founder alleles, every pair differing at a large share of sites."""
    while True:
        panel = rng.integers(0, 2, size=(K, L)).astype(np.int8)
        ok = all(np.mean(panel[a] != panel[b]) >= min_diff for a in range(K) for b in range(a + 1, K))
        if ok:
            return panel


def genotype_likelihoods(rng, dosage, depth_error=1e-3, missing=None):
    """float64 [N, L, 3] informative GLs (the true dosage most likely) and observed flags."""
    N, L = dosage.shape
    gl = np.full((N, L, 3), depth_error)
    gl[np.arange(N)[:, None], np.arange(L)[None, :], dosage] = 1.0
    # neighbouring dosages a little more likely than the far one, as reads would make them
    gl *= rng.uniform(0.9, 1.1, size=gl.shape)
    observed = np.ones((N, L), dtype=bool)
    if missing is not None:
        observed[missing] = False
        gl[missing] = 1.0 / 3.0
    return gl, observed


DEFAULT_PEDIGREE = ((-1, -1), (-1, -1), (0, 1), (0, -1), (-1, -1))


def component(
    rng,
    *,
    K=3,
    bins=6,
    sites_per_bin=5,
    pedigree=DEFAULT_PEDIGREE,
    truth=None,
    bins_per_reference_window=1,
    window_index=None,
    epsilon=0.005,
    spacing=1000,
    contig="chrT",
    eligible=True,
    packed=None,
    protected=(),
    missing=None,
    morgans_per_bin=0.01,
):
    """(PhaseComponentInputs, truth labels int [N, 2, M]) of one tiny painted component.

    States are K single-row classes plus BACKGROUND (S = K + 1). ``truth`` int [N, 2, M] founder labels per bin
    (default: unlinked samples carry two distinct founders, children copy a parental homologue with one crossover).
    GLs follow the truth genotypes; the painting's labels are the truth.
    """
    N = len(pedigree)
    par = np.asarray(pedigree, dtype=np.int64)
    M, L = bins, bins * sites_per_bin
    S = K + 1
    positions = (np.arange(L, dtype=np.int64) + 1) * spacing
    panel = founder_panel(rng, K, L)
    if truth is None:
        truth = np.zeros((N, 2, M), dtype=np.int64)
        for n in topological(par):
            for k in range(2):
                p = par[n, k]
                if p < 0:
                    truth[n, k] = rng.integers(0, K) if k == 0 else (truth[n, 0] + 1 + rng.integers(0, K - 1)) % K
                else:
                    cross = rng.integers(1, M)
                    h = rng.integers(0, 2)
                    truth[n, k, :cross] = truth[p, h, :cross]
                    truth[n, k, cross:] = truth[p, 1 - h, cross:]
    truth = np.asarray(truth, dtype=np.int64)
    site_bin = np.repeat(np.arange(M), sites_per_bin)
    alleles = panel[truth[:, :, site_bin], np.arange(L)[None, None, :]]  # [N, 2, L]
    dosage = alleles.sum(axis=1).astype(np.int64)
    gl, observed = genotype_likelihoods(rng, dosage, missing=missing)
    frequency = np.clip(panel.mean(axis=0), 0.05, 0.95)
    loo = np.broadcast_to(np.stack(((1 - frequency) ** 2, frequency**2), axis=-1), (N, L, 2)).copy()
    starts = np.arange(M, dtype=np.int64) * sites_per_bin
    stops = starts + sites_per_bin
    edges = np.r_[positions[starts], positions[-1] + 1].astype(np.int64)
    centers = np.asarray([positions[a:b].mean() for a, b in zip(starts, stops)], dtype=np.float64)
    background = (1.0 + panel.sum(axis=0)) / (2.0 + K)
    states = PhaseStates(positions, panel.copy(), tuple((r,) for r in range(K)), background, S)
    local_keys = np.tile(np.r_[np.arange(K), K].astype(np.int32), (M, 1))
    labels = truth.astype(np.int32)
    member_sets = tuple((r,) for r in range(K)) + ((),)
    win_idx = (
        np.arange(M, dtype=np.int64) // int(bins_per_reference_window)
        if window_index is None
        else np.asarray(window_index, dtype=np.int64)
    )
    painting = PhasePainting(
        states,
        PhaseBins(starts, stops, centers, edges),
        PhaseTransitions(np.full(M - 1, 0.01), np.full(S, 1.0 / S), 0.1),
        local_keys,
        np.full(N, bool(eligible)),
        labels,
        labels.copy(),
        np.zeros((N, 2, M), dtype=np.uint8),
        labels.copy(),
        member_sets,
        packed,
        epsilon,
        -50.0,
        win_idx,
        allele_misread=0.0,
        sample_ids=tuple(f"s{i}" for i in range(N)),
        panel_inference=panel.copy(),
    )
    sample_ids = tuple(f"s{i}" for i in range(N))
    observations = PhaseObservations(
        sample_ids, positions, np.arange(L, dtype=np.int64), gl, observed, np.zeros(N, dtype=bool), loo
    )
    refit = PhaseRefit(positions, panel.copy(), int((panel == 1).sum()), int((panel >= 0).sum()))
    rows = sorted((int(c), int(k), int(par[c, k])) for c in range(N) for k in range(2) if par[c, k] >= 0)
    edges_record = ParentEdges(
        sample_ids,
        np.asarray([r[2] for r in rows], dtype=np.int64),
        np.asarray([r[0] for r in rows], dtype=np.int64),
        np.asarray([r[1] for r in rows], dtype=np.int64),
        np.asarray([(par[n] >= 0).sum() for n in range(N)], dtype=np.int64),
        np.full(N, 2, dtype=np.int64),
    )
    genetic_map = PhaseMap(np.full(M - 1, morgans_per_bin), tuple(protected))
    inputs = PhaseComponentInputs(contig, 0, observations, painting, refit, edges_record, genetic_map)
    return inputs, truth


def reversed_map(function, items):
    """An ordered map that evaluates its items last-first: a stand-in for any worker schedule, without threads."""
    items = list(items)
    out = [None] * len(items)
    for i in range(len(items) - 1, -1, -1):
        out[i] = function(items[i])
    return out


# ----------------------------------------------------------------------------------------------- release contexts
def release_context(site_bin, alleles, gl, *, config=None, break_bins=(), tie_bins=(), epsilon=0.005, windowed=False):
    """ReleaseInputs for one sample with zero panel-allele flips (the sample kept out of founder evidence, so its own
    flip terms are not recomputed) and a uniform cohort law."""
    from haplotype_reconstruction.science.phase.release import ReleaseInputs

    S, m = alleles.shape
    return ReleaseInputs(
        PhaseParameters() if config is None else config,
        np.asarray(site_bin, dtype=np.int64),
        np.asarray(alleles, dtype=np.int8),
        np.asarray(gl, dtype=np.float32),
        np.full((m, 3), 1.0 / 3.0),
        tuple(break_bins),
        tuple(tie_bins),
        np.zeros((S, m)),
        np.zeros((S, m)),
        0.0,
        epsilon,
        True,
        windowed,
        True,
        True,
    )


def het_gl(m):
    """float32 [m, 3] reads that make every site confidently heterozygous."""
    return np.tile(np.array([1e-4, 1.0, 1e-4], dtype=np.float32), (m, 1))


def pair_emissions(pairs, S, strength=20.0):
    """float64 [S, S, B] emissions: 0 for the bin's unordered pair, -strength otherwise."""
    B = len(pairs)
    E = np.full((S, S, B), -strength)
    for b, (x, y) in enumerate(pairs):
        E[x, y, b] = E[y, x, b] = 0.0
    return E
