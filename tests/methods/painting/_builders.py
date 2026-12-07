"""Small synthetic inputs shared by the painting and refit method-unit tests (no pipeline runs).

Everything here is built from fixed seeds with plain NumPy: founder haplotypes, diploid mosaics of them, binomial
read counts turned into normalised genotype likelihoods, component panels and a dense (slow, obviously correct)
reference of the painting's class x fidelity copying chain. Imported as ``tests.methods.painting._builders``.
"""

from __future__ import annotations

import functools
import itertools
import math
from types import SimpleNamespace

import numpy as np

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import ComponentPanel
from haplotype_reconstruction.science.painting.emissions import tempered_emissions
from haplotype_reconstruction.science.painting.parameters import PaintingParameters

READ_ERROR = 0.01
# The unexplained copy's mass of the fixtures (BACKGROUND's destination mass; a fixture value: the painting stage reads
# the contig's estimate from discovery, contracts.discovery.UnexplainedCopyEstimate).
COPY_MASS = 0.01


def genetic_map(rate_cm_per_mb: float = 5.0) -> ChromosomeGeneticMap:
    """A map-free contig at a constant fallback rate (cM/Mb)."""
    return ChromosomeGeneticMap("c1", default_rate_cm_per_mb=rate_cm_per_mb)


def config(**changes) -> PaintingParameters:
    return PaintingParameters(**changes)


def likelihoods_from_dosage(rng, dosage, depth, error=READ_ERROR):
    """(gl float64[N, L, 3] normalised to sum 1, observed bool[N, L]) from binomial reads at Poisson ``depth``.

    An unobserved cell carries the flat row (1/3, 1/3, 1/3)."""
    dosage = np.asarray(dosage)
    reads = rng.poisson(depth, size=dosage.shape)
    alt_probability = np.array([error, 0.5, 1.0 - error])
    alt = rng.binomial(reads, alt_probability[dosage])
    q = alt_probability[None, None, :]
    logs = alt[..., None] * np.log(q) + (reads - alt)[..., None] * np.log1p(-q)
    logs -= logs.max(axis=2, keepdims=True)
    gl = np.exp(logs)
    gl /= gl.sum(axis=2, keepdims=True)
    observed = reads > 0
    gl[~observed] = 1.0 / 3.0
    return np.ascontiguousarray(gl), observed


def mosaic_dosage(haplotypes, labels):
    """int[N, L] dosage of samples copying founder rows ``labels`` int[N, 2, L] of ``haplotypes`` int[K, L]."""
    sites = np.arange(haplotypes.shape[1])[None, :]
    return haplotypes[labels[:, 0], sites] + haplotypes[labels[:, 1], sites]


def random_labels(rng, n_samples, n_founders, n_sites, switches=1):
    """int[N, 2, L]: each track copies a random founder, changing to another at ``switches`` random sites."""
    labels = np.empty((n_samples, 2, n_sites), dtype=np.int64)
    for sample in range(n_samples):
        for track in range(2):
            current = rng.integers(n_founders)
            cuts = np.sort(rng.choice(np.arange(1, n_sites), size=switches, replace=False)) if switches else []
            start = 0
            for cut in list(cuts) + [n_sites]:
                labels[sample, track, start:cut] = current
                current = (current + 1 + rng.integers(n_founders - 1)) % n_founders if n_founders > 1 else 0
                start = cut
    return labels


def make_panel(inference, *, positions=None, kept=None, offsets=(0,), released=None, index=0):
    """A ComponentPanel with ``inference`` int8[K, L] (and released = inference unless given)."""
    inference = np.ascontiguousarray(inference, dtype=np.int8)
    n_founders, n_sites = inference.shape
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * 1000 if positions is None else np.asarray(positions)
    kept = np.ones(n_sites, dtype=np.bool_) if kept is None else np.asarray(kept, dtype=np.bool_)
    released = inference.copy() if released is None else np.ascontiguousarray(released, dtype=np.int8)
    offsets = np.asarray(offsets, dtype=np.int64)
    return ComponentPanel(
        index=index,
        start=0,
        stop=len(offsets),
        positions=np.asarray(positions, dtype=np.int64),
        released=released,
        inference=inference,
        kept=kept,
        alt_probability=np.where(inference >= 0, inference, 0.5).astype(np.float64),
        support=np.zeros(inference.shape, dtype=np.float64),
        atomic_offsets=offsets,
        atomic_site_starts=offsets.copy(),
        rows=np.tile(np.arange(n_founders, dtype=np.int32)[:, None], (1, len(offsets))),
    )


def flat_cohort(n_samples, n_sites, alt_frequency=0.5):
    """float64[N, L, 2] homozygote laws (q0, q2) of a Hardy-Weinberg cohort at a constant ALT frequency."""
    cohort = np.empty((n_samples, n_sites, 2))
    cohort[..., 0] = (1.0 - alt_frequency) ** 2
    cohort[..., 1] = alt_frequency**2
    return cohort


def builder(cohort, **fixed):
    """The resident emission builder under ``cohort`` (an EmissionBuilder)."""
    return functools.partial(tempered_emissions, cohort=cohort, **fixed)


def evidence(likelihoods, observed, cohort, contig="c1"):
    """An in-memory PaintingEvidence (science.painting.run.PaintingEvidence protocol)."""
    return SimpleNamespace(
        contig=contig,
        sample_ids=tuple(f"s{index}" for index in range(likelihoods.shape[0])),
        likelihoods=likelihoods,
        observed=observed,
        loo_frequencies=cohort,
    )


def simulated_component(seed, *, n_founders=3, n_samples=12, n_sites=200, depth=4.0, switches=1, spacing=10_000):
    """Founder haplotypes, sample labels, likelihoods and a one-span panel of a small known-truth component."""
    rng = np.random.default_rng(seed)
    haplotypes = rng.integers(0, 2, size=(n_founders, n_sites))
    # Distinct founders at every bin-sized stretch: re-draw identical columns rarely matters; keep as drawn.
    labels = random_labels(rng, n_samples, n_founders, n_sites, switches=switches)
    gl, observed = likelihoods_from_dosage(rng, mosaic_dosage(haplotypes, labels), depth)
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * spacing
    panel = make_panel(haplotypes.astype(np.int8), positions=positions)
    cohort = flat_cohort(n_samples, n_sites)
    return SimpleNamespace(
        haplotypes=haplotypes, labels=labels, likelihoods=gl, observed=observed, panel=panel, cohort=cohort,
        evidence_sites=np.arange(n_sites, dtype=np.int64), positions=positions,
    )


def fitted_model(case, painting_config, *, observed=None, epsilon=0.01, correlation=0.1):
    """The component's copying model (science.painting.run.component_model) on a simulated case."""
    from haplotype_reconstruction.science.painting.run import component_model

    return component_model(
        case.panel, case.likelihoods, case.observed if observed is None else observed, case.evidence_sites,
        painting_config, genetic_map(), robustness_epsilon=epsilon, site_correlation=correlation,
        batch_samples=case.likelihoods.shape[0], emission_builder=builder(case.cohort), copy_mass=COPY_MASS,
    )


# ------------------------------------------------------------------------- dense reference of the copying chain


def _edge(value, edge):
    """A per-edge parameter: value[edge] for an array, the value itself for a scalar."""
    return float(value[edge]) if np.ndim(value) else float(value)


def random_fidelity(rng, n_edges, share=None):
    """(table float64[E, 2, 2], share, entry a [E], exit b [E]): the panel-error chain's exact per-edge transition
    (fidelity.fidelity_table) for random edge lengths, a random share and rate."""
    from haplotype_reconstruction.science.painting.fidelity import fidelity_table

    share = float(rng.uniform(0.02, 0.2)) if share is None else float(share)
    edge_bp = rng.uniform(0.0, 4e4, size=n_edges)
    table = fidelity_table(edge_bp, share, float(rng.uniform(2e-5, 2e-4)))
    return table, share, table[:, 0, 1].copy(), table[:, 1, 0].copy()


def dense_track_transition(capable, edge, a, b):
    """float64[S', S'] one track's transition over the track states (fidelity.track_states order), from the docs.
    ``edge`` float64[2, S]: [0, L] the probability that a track on label L stays on it, [1, L] that a track on another
    label moves into L (painting.transitions.track_transition); a scalar theta stands for the uniform destination law
    (stay 1 - theta, move theta / (S - 1)). A label that stays keeps or changes its fidelity by the two-state chain
    (faithful -> error a, error -> faithful b); a label that moves draws its fidelity from the chain's stationary law
    (error a / (a + b)); unanchored labels and BACKGROUND are faithful."""
    capable = np.asarray(capable)
    n_labels = len(capable)
    if np.ndim(edge) == 0:
        theta = float(edge)
        edge = np.vstack((np.full(n_labels, 1 - theta), np.full(n_labels, theta / max(n_labels - 1, 1))))
    edge = np.asarray(edge, dtype=float)
    errors = np.flatnonzero(capable)
    labels = np.concatenate((np.arange(n_labels), errors))
    fids = np.concatenate((np.zeros(n_labels, dtype=int), np.ones(len(errors), dtype=int)))
    fidelity = np.array([[1 - a, a], [b, 1 - b]])
    stationary = np.array([b / (a + b), a / (a + b)])
    n = len(labels)
    matrix = np.zeros((n, n))
    for y, z in itertools.product(range(n), repeat=2):
        if labels[y] == labels[z]:
            stay = edge[0, labels[z]]
            if capable[labels[z]]:
                matrix[y, z] = stay * fidelity[fids[y], fids[z]]
            else:
                matrix[y, z] = stay * (fids[z] == 0)
        else:
            move = edge[1, labels[z]]
            matrix[y, z] = move * (stationary[fids[z]] if capable[labels[z]] else float(fids[z] == 0))
    return matrix, labels, fids


def random_transition(rng, n_labels, n_edges, low=0.01, high=0.3):
    """float64[n_edges, 2, S]: reset transitions (painting.transitions.track_transition) with resets drawn in
    [low, high] and a random destination law (every label positive, not uniform)."""
    from haplotype_reconstruction.science.painting.transitions import track_transition

    destination = rng.dirichlet(np.full(n_labels, 2.0))
    return track_transition(rng.uniform(low, high, size=n_edges), destination)


def as_transition(theta, n_labels):
    """float64[E, 2, S]: ``theta`` as the chain's per-edge track transition: a table as it is, or per-edge change
    probabilities theta[E] of the uniform destination law (stay 1 - theta, move into each other label theta / (S - 1))."""
    theta = np.asarray(theta, dtype=float)
    if theta.ndim == 3:
        return np.ascontiguousarray(theta)
    out = np.empty((len(theta), 2, n_labels))
    out[:, 0, :] = (1.0 - theta)[:, None]
    out[:, 1, :] = (theta / max(n_labels - 1, 1))[:, None]
    return out


def chain_args(theta, a, b, n_labels):
    """(track transition [E, 2, S], fidelity table [E, 2, 2], share) of the chain kernels from per-edge theta (or a
    table) and a constant panel-error entry a and exit b (share a / (a + b))."""
    table = as_transition(theta, n_labels)
    fid = np.empty((table.shape[0], 2, 2))
    fid[:, 0, 0], fid[:, 0, 1], fid[:, 1, 0], fid[:, 1, 1] = 1 - a, a, b, 1 - b
    return table, fid, a / (a + b)


def destination_of(theta, n_labels):
    """float64[S]: the destination law of the reset process behind ``theta`` (as_transition): uniform for per-edge
    change probabilities, else the move-into row of the table's edge with the largest reset, normalised (move[L] =
    reset x destination[L])."""
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 3:
        return np.full(n_labels, 1.0 / n_labels)
    edge = int(np.argmax(theta[:, 1].sum(axis=1)))
    return theta[edge, 1] / theta[edge, 1].sum()


def chain_model(theta, a, b, n_labels, rate=1.0):
    """A ChainModel with the per-edge transitions of chain_args and their destination law."""
    from haplotype_reconstruction.science.painting.fidelity import ChainModel

    table, fid, share = chain_args(theta, a, b, n_labels)
    return ChainModel(rate=rate, share=share, error_rate=1e-4, site_correlation=0.0, transition=table, fidelity=fid,
                      destination=destination_of(theta, n_labels))


def dense_initial(capable, a, b, destination=None):
    """float64[S'] weight of each track state at the first bin: the label's stationary law ``destination`` (weight 1
    per label when None) times the stationary fidelity."""
    capable = np.asarray(capable)
    n_labels = len(capable)
    errors = np.flatnonzero(capable)
    labels = np.concatenate((np.arange(n_labels), errors))
    fids = np.concatenate((np.zeros(n_labels, dtype=int), np.ones(len(errors), dtype=int)))
    weight = np.ones(len(labels)) if destination is None else np.asarray(destination, dtype=float)[labels].copy()
    error = a / (a + b)
    anchored = capable[labels] == 1
    weight[anchored & (fids == 0)] *= 1 - error
    weight[anchored & (fids == 1)] *= error
    return weight


def dense_emissions(raw, labels, fids, n_labels):
    """float64[S'^2, B] pair emissions (an error track emits as BACKGROUND) of one sample's label emissions raw
    [S*S, B]."""
    emission = np.where(fids == 1, n_labels - 1, labels)
    first, second = np.meshgrid(emission, emission, indexing="ij")
    return raw[(first * n_labels + second).ravel()]


def dense_forward_backward(raw, capable, theta, a, b):
    """(log-likelihood, posterior float64[B, S'^2], expected label changes float64[B - 1]) of one sample by explicit
    matrices: the slow reference of fidelity.chain_statistics."""
    n_labels = len(capable)
    n_bins = raw.shape[1]
    initial = dense_initial(capable, _edge(a, 0), _edge(b, 0), destination_of(theta, len(capable)))
    _, labels, fids = dense_track_transition(capable, 0.5, _edge(a, 0), _edge(b, 0))
    emissions = dense_emissions(raw, labels, fids, n_labels)
    start = np.kron(initial, initial)
    n_pairs = len(start)
    log_scale = np.max(emissions, axis=0)
    weights = np.exp(emissions - log_scale)
    forward = np.zeros((n_bins, n_pairs))
    norms = np.zeros(n_bins)
    forward[0] = start * weights[:, 0]
    norms[0] = forward[0].sum()
    forward[0] /= norms[0]
    pair_matrices = []
    for edge in range(n_bins - 1):
        single, _, _ = dense_track_transition(capable, theta[edge], _edge(a, edge), _edge(b, edge))
        pair = np.kron(single, single)
        pair_matrices.append(pair)
        forward[edge + 1] = (forward[edge] @ pair) * weights[:, edge + 1]
        norms[edge + 1] = forward[edge + 1].sum()
        forward[edge + 1] /= norms[edge + 1]
    log_likelihood = float(np.sum(np.log(norms)) + np.sum(log_scale))
    backward = np.ones((n_bins, n_pairs))
    for edge in range(n_bins - 2, -1, -1):
        backward[edge] = pair_matrices[edge] @ (weights[:, edge + 1] * backward[edge + 1])
        backward[edge] /= backward[edge].sum()
    posterior = forward * backward
    posterior /= posterior.sum(axis=1, keepdims=True)
    n_track = len(labels)
    first_label = np.repeat(labels, n_track)
    second_label = np.tile(labels, n_track)
    changes = np.zeros(max(n_bins - 1, 0))
    background_stays = np.zeros(max(n_bins - 1, 0))
    background = n_labels - 1
    for edge in range(n_bins - 1):
        xi = forward[edge][:, None] * pair_matrices[edge] * (weights[:, edge + 1] * backward[edge + 1])[None, :]
        xi /= xi.sum()
        moved = (first_label[:, None] != first_label[None, :]).astype(float) + (
            second_label[:, None] != second_label[None, :]
        ).astype(float)
        changes[edge] = float(np.sum(xi * moved))
        stayed = ((first_label[:, None] == background) & (first_label[None, :] == background)).astype(float) + (
            (second_label[:, None] == background) & (second_label[None, :] == background)
        ).astype(float)
        background_stays[edge] = float(np.sum(xi * stayed))
    dense_forward_backward.background_stays = background_stays  # the last call's (tests read it beside the tuple)
    return log_likelihood, posterior, changes


def dense_path_score(raw, capable, theta, a, b, track_path):
    """Log score of one ordered track-state path int[2, B] under the chain (initial law at the first bin)."""
    n_labels = len(capable)
    initial = dense_initial(capable, _edge(a, 0), _edge(b, 0), destination_of(theta, len(capable)))
    _, labels, fids = dense_track_transition(capable, 0.5, _edge(a, 0), _edge(b, 0))
    emissions = dense_emissions(raw, labels, fids, n_labels)
    n_track = len(labels)
    first, second = track_path
    score = math.log(initial[first[0]]) + math.log(initial[second[0]]) + emissions[first[0] * n_track + second[0], 0]
    for edge in range(raw.shape[1] - 1):
        single, _, _ = dense_track_transition(capable, theta[edge], _edge(a, edge), _edge(b, edge))
        score += math.log(single[first[edge], first[edge + 1]]) + math.log(single[second[edge], second[edge + 1]])
        score += emissions[first[edge + 1] * n_track + second[edge + 1], edge + 1]
    return score


def dense_viterbi_score(raw, capable, theta, a, b):
    """The maximum log path score over ordered track-state paths (dense max-product)."""
    n_labels = len(capable)
    initial = dense_initial(capable, _edge(a, 0), _edge(b, 0), destination_of(theta, len(capable)))
    _, labels, fids = dense_track_transition(capable, 0.5, _edge(a, 0), _edge(b, 0))
    emissions = dense_emissions(raw, labels, fids, n_labels)
    with np.errstate(divide="ignore"):
        score = np.log(np.kron(initial, initial)) + emissions[:, 0]
        for edge in range(raw.shape[1] - 1):
            single, _, _ = dense_track_transition(capable, theta[edge], _edge(a, edge), _edge(b, edge))
            pair = np.log(np.kron(single, single))
            score = np.max(score[:, None] + pair, axis=0) + emissions[:, edge + 1]
    return float(np.max(score))


def label_path_score_max(raw, capable, theta, a, b, label_path):
    """The best log score of track-state paths whose labels are ``label_path`` int[2, B] (max over fidelities)."""
    n_labels = len(capable)
    initial = dense_initial(capable, _edge(a, 0), _edge(b, 0), destination_of(theta, len(capable)))
    _, labels, fids = dense_track_transition(capable, 0.5, _edge(a, 0), _edge(b, 0))
    emissions = dense_emissions(raw, labels, fids, n_labels)
    n_track = len(labels)
    allowed = [
        np.flatnonzero(np.outer(labels == label_path[0, bin_index], labels == label_path[1, bin_index]).ravel())
        for bin_index in range(raw.shape[1])
    ]
    with np.errstate(divide="ignore"):
        score = np.full(n_track * n_track, -np.inf)
        idx = allowed[0]
        score[idx] = np.log(np.kron(initial, initial))[idx] + emissions[idx, 0]
        for edge in range(raw.shape[1] - 1):
            single, _, _ = dense_track_transition(capable, theta[edge], _edge(a, edge), _edge(b, edge))
            pair = np.log(np.kron(single, single))
            new = np.full(n_track * n_track, -np.inf)
            idx = allowed[edge + 1]
            new[idx] = np.max(score[:, None] + pair[:, idx], axis=0) + emissions[idx, edge + 1]
            score = new
    return float(np.max(score))


# ------------------------------------------------------------------------------------------- label continuity cases


def _carried_pairs(n_samples, n_founders):
    """Founder pairs (a, b), a <= b, cycling through every pair so that each founder has several carriers."""
    pairs = [(a, b) for a in range(n_founders) for b in range(a, n_founders)]
    return [pairs[index % len(pairs)] for index in range(n_samples)]


def continuity_case(
    seed,
    *,
    n_founders=4,
    n_samples=20,
    n_sites=160,
    offsets=(0, 85),
    exchange_at=85,
    exchange=(0, 1),
    identical=None,
    recombinants=0,
    duplicate=None,
    depth=4.0,
    spacing=10_000,
):
    """A component whose assembly exchanged rows ``exchange`` from site ``exchange_at`` on (None: no exchange).

    Samples copy two founders each over the whole component (no crossover), except ``recombinants`` samples whose
    first track switches from founder exchange[0] to exchange[1] at ``exchange_at`` (a real crossover in one lineage).
    ``identical`` = (start, stop): founders exchange[0] and exchange[1] carry one haplotype on those sites.
    ``duplicate`` = (row, copy): founder ``copy`` is a copy of founder ``row`` (one pooled class)."""
    rng = np.random.default_rng(seed)
    haplotypes = rng.integers(0, 2, size=(n_founders, n_sites))
    first, second = exchange
    if identical is not None:
        haplotypes[second, identical[0] : identical[1]] = haplotypes[first, identical[0] : identical[1]]
    if duplicate is not None:
        haplotypes[duplicate[1]] = haplotypes[duplicate[0]]
    labels = np.empty((n_samples, 2, n_sites), dtype=np.int64)
    for sample, (a, b) in enumerate(_carried_pairs(n_samples, n_founders)):
        labels[sample, 0], labels[sample, 1] = a, b
    if recombinants:
        switch = exchange_at if exchange_at is not None else offsets[1]
        carriers = [s for s in range(n_samples) if labels[s, 0, 0] == first and labels[s, 1, 0] not in exchange]
        for sample in carriers[:recombinants]:
            labels[sample, 0, switch:] = second
    gl, observed = likelihoods_from_dosage(rng, mosaic_dosage(haplotypes, labels), depth)
    inference = haplotypes.astype(np.int8).copy()
    if exchange_at is not None:
        inference[[first, second], exchange_at:] = inference[[second, first], exchange_at:]
    positions = np.arange(1, n_sites + 1, dtype=np.int64) * spacing
    panel = make_panel(inference, positions=positions, offsets=offsets)
    return SimpleNamespace(
        haplotypes=haplotypes, labels=labels, likelihoods=gl, observed=observed, panel=panel,
        cohort=flat_cohort(n_samples, n_sites), evidence_sites=np.arange(n_sites, dtype=np.int64),
        positions=positions,
    )


def relabel(case, painting_config, model, *, batch_samples=None, reverse=False, cache_bytes=1 << 30):
    """science.painting.label_continuity.relabel_component on a continuity case."""
    from haplotype_reconstruction.science.painting.label_continuity import relabel_component

    return relabel_component(
        case.panel, case.likelihoods, case.observed, case.evidence_sites, painting_config, genetic_map(),
        model=model, robustness_epsilon=0.01, site_correlation=0.1,
        batch_samples=case.likelihoods.shape[0] if batch_samples is None else batch_samples, reverse=reverse,
        emission_builder=builder(case.cohort), emission_cache_bytes=cache_bytes,
    )
