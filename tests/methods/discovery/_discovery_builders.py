"""Small synthetic inputs and slow references for the discovery method tests (docs/methods/discovery.md).

The references are written from the documented formulas and read genotype likelihoods directly; they call no
package assignment, update, fit, scoring or release function. Everything here is deterministic given its seed.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from haplotype_reconstruction.science.shared.copying import switch_cost
from haplotype_reconstruction.science.shared.parameters import PATH_DIVISOR


def reset_for(penalty, k):
    """The bin reset probability at which a k-row panel pays ``penalty`` nats per state change between bins
    (the inverse of FixedKWorkspace.switch_cost: path divisor x the copying cost, a copy choosing among the k rows
    and the unknown copy)."""
    states = k + 1
    return states / (math.exp(penalty / PATH_DIVISOR) + states - 1)


# The tests' blocks: a two-row panel pays 10 nats per change (8.5 with one row, 11.1 with three).
BIN_RESET = reset_for(10.0, 2)

# ---------------------------------------------------------------------------------------------------------------
# Synthetic evidence
# ---------------------------------------------------------------------------------------------------------------


def distinct_rows(rng, k, length):
    """int64[k, length] binary rows, pairwise distinct (requires k <= 2**length)."""
    while True:
        rows = rng.integers(0, 2, (k, length), dtype=np.int64)
        if len({row.tobytes() for row in rows}) == k:
            return rows


def read_likelihoods(rng, genotypes, depth, error=0.01):
    """Normalised genotype likelihoods float64[N, L, 3] of binomial reads at Poisson depth, and observed bool[N, L]
    (depth > 0). Unobserved cells are exactly 1/3."""
    counts = rng.poisson(depth, genotypes.shape)
    p_alt = np.array([error, 0.5, 1.0 - error])
    alt = rng.binomial(counts, p_alt[genotypes])
    log_like = alt[..., None] * np.log(p_alt) + (counts - alt)[..., None] * np.log1p(-p_alt)
    log_like -= log_like.max(axis=2, keepdims=True)
    likelihoods = np.exp(log_like)
    likelihoods /= likelihoods.sum(axis=2, keepdims=True)
    observed = counts > 0
    likelihoods[~observed] = 1.0 / 3.0
    return np.ascontiguousarray(likelihoods), np.ascontiguousarray(observed)


def simulate_block(seed, n=24, length=30, k=3, depth=4.0, error=0.01, founders=None):
    """A block of n diploid samples, each a random pair of k distinct founder rows, observed by reads."""
    rng = np.random.default_rng(seed)
    if founders is None:
        founders = distinct_rows(rng, k, length)
    k, length = founders.shape
    pairs = np.sort(rng.integers(0, k, (n, 2)), axis=1)
    genotypes = founders[pairs[:, 0]] + founders[pairs[:, 1]]
    likelihoods, observed = read_likelihoods(rng, genotypes, depth, error)
    return SimpleNamespace(
        founders=founders,
        pairs=pairs,
        genotypes=genotypes,
        likelihoods=likelihoods,
        observed=observed,
        sample_ids=tuple(f"s{index:03d}" for index in range(n)),
    )


def random_likelihoods(rng, n, length, missing=0.2, low=1e-3):
    """Unstructured normalised likelihoods with a random missing mask (unobserved cells exactly 1/3)."""
    likelihoods = rng.uniform(low, 1.0, (n, length, 3))
    likelihoods /= likelihoods.sum(axis=2, keepdims=True)
    observed = rng.random((n, length)) >= missing
    likelihoods[~observed] = 1.0 / 3.0
    return np.ascontiguousarray(likelihoods), np.ascontiguousarray(observed)


def random_cohort(rng, n, length):
    """float64[n, length, 2] cohort homozygote shares (q0, q2) with every genotype share away from zero."""
    shares = rng.dirichlet((2.0, 2.0, 2.0), (n, length))
    return np.ascontiguousarray(shares[..., [0, 2]])


def block_evidence(likelihoods, observed, sample_ids=None, block=0, kept=None, **extra):
    """BlockEvidence of one block whose sites are all discovery sites (unless ``kept`` says otherwise)."""
    from haplotype_reconstruction.science.discovery.run import BlockEvidence

    n, length = observed.shape
    if sample_ids is None:
        sample_ids = tuple(f"s{index:03d}" for index in range(n))
    return BlockEvidence(
        block=block,
        site_start=0,
        positions=np.arange(1, length + 1, dtype=np.int64) * 100,
        kept=np.ones(length, dtype=bool) if kept is None else np.asarray(kept, dtype=bool),
        likelihoods=np.ascontiguousarray(likelihoods, dtype=np.float64),
        observed=np.ascontiguousarray(observed, dtype=bool),
        sample_ids=tuple(sample_ids),
        **extra,
    )


def rows_as_set(rows):
    """The multiset of a panel's rows as sorted bytes (founder order carries no meaning)."""
    return tuple(sorted(np.asarray(row, dtype=np.int8).tobytes() for row in rows))


# ---------------------------------------------------------------------------------------------------------------
# Independent references of the fixed-K model (DI03-DI06)
# ---------------------------------------------------------------------------------------------------------------


def states(k):
    """State order: row pairs (i <= j) row-major, then (i, U) by i, then (U, U); U is written as k."""
    return [(i, j) for i in range(k) for j in range(i, k)] + [(i, k) for i in range(k)] + [(k, k)]


def cohort_shares(likelihoods, cohort=None):
    """(q0, q1, q2, f) float64[N, L]: the cells' cohort genotype shares and ALT allele frequency f = q2 + q1 / 2 from
    homozygote shares ``cohort`` float[N, L, 2]; None = the fair allele law (1/4, 1/2, 1/4), f = 1/2."""
    if cohort is None:
        shape = likelihoods.shape[:2]
        return np.full(shape, 0.25), np.full(shape, 0.5), np.full(shape, 0.25), np.full(shape, 0.5)
    q0, q2 = np.asarray(cohort, dtype=float)[..., 0], np.asarray(cohort, dtype=float)[..., 1]
    q1 = 1.0 - q0 - q2
    return q0, q1, q2, q2 + 0.5 * q1


def site_log_emissions(likelihoods, observed, haplotypes, cohort=None):
    """float64[N, S, L]: per-site log emission of every state, zero at unobserved cells.

    Row pair (i, j): log GL at genotype H_i + H_j; row with an unknown copy (i, U): the unknown copy's allele drawn
    from the cohort, log((1 - f) GL[H_i] + f GL[H_i + 1]); (U, U): the cohort genotype law, log(q . GL)."""
    log_gl = np.log(likelihoods)
    q0, q1, q2, f = cohort_shares(likelihoods, cohort)
    n, length, _ = likelihoods.shape
    k = len(haplotypes)
    sites = np.arange(length)
    out = np.zeros((n, len(states(k)), length))
    for state, (a, b) in enumerate(states(k)):
        if b < k:
            value = log_gl[:, sites, haplotypes[a] + haplotypes[b]]
        elif a < k:
            h = haplotypes[a]
            value = np.log((1.0 - f) * likelihoods[:, sites, h] + f * likelihoods[:, sites, h + 1])
        else:
            value = np.log(q0 * likelihoods[..., 0] + q1 * likelihoods[..., 1] + q2 * likelihoods[..., 2])
        out[:, state] = np.where(observed, value, 0.0)
    return out


def bins_of(length, snps_per_bin):
    """Bin edges: snps_per_bin sites per bin when the block has more sites than that, else one bin per site."""
    width = snps_per_bin if 1 < snps_per_bin < length else 1
    return [(start, min(start + width, length)) for start in range(0, length, width)]


def binned(emissions, snps_per_bin):
    edges = bins_of(emissions.shape[-1], snps_per_bin)
    return np.stack([emissions[..., start:stop].sum(axis=-1) for start, stop in edges], axis=-1)


def unknown_copies(k):
    """float64[S]: the number of unknown copies of every state (states(k) order)."""
    return np.array([(a == k) + (b == k) for a, b in states(k)], dtype=float)


def switching_viterbi_cost(binned_emissions, switch_penalty, entry=None):
    """float64[N]: minus the best path log likelihood over bins, a state switch costing switch_penalty. ``entry``
    float64[S]: what a state pays besides, where it begins (the first bin or a switch into it): the prior odds of its
    unknown copies against rows; None = nothing. At a switch a state pays only the part of its entry its source
    does not hold (an unknown copy that continues through a change of the other copy pays nothing again):
    max(0, entry[to] - entry[from]), by a plain maximum over every source state."""
    entry = np.zeros(binned_emissions.shape[1]) if entry is None else np.asarray(entry, dtype=float)
    alpha = binned_emissions[:, :, 0] - entry[None, :]
    extra = np.maximum(entry[None, :] - entry[:, None], 0.0)  # [from, to]
    for b in range(1, binned_emissions.shape[2]):
        enter = (alpha[:, :, None] - extra[None, :, :]).max(axis=1) - switch_penalty
        alpha = np.maximum(alpha, enter) + binned_emissions[:, :, b]
    return -alpha.max(axis=1)


def multiset_meet(pairs, k):
    """Multiset intersection of founder pairs (U = k never shared), padded with U, sorted."""
    from collections import Counter

    shared = Counter(a for a in pairs[0] if a < k)
    for pair in pairs[1:]:
        shared &= Counter(a for a in pair if a < k)
    copies = sorted(shared.elements())
    return tuple(sorted(copies + [k] * (2 - len(copies))))


def ref_assign(likelihoods, observed, haplotypes, cohort, snps_per_bin, switch_penalty, tie, unknown_entry=0.0):
    """(assignments int64[N,2], per-sample cost float64[N], unknown slots int64[N], mask uint8[N,S], state cost).
    ``unknown_entry``: nats a state pays per unknown copy where it begins (FixedKWorkspace.unknown_entry)."""
    k = len(haplotypes)
    every = states(k)
    n_pairs = k * (k + 1) // 2
    emissions = site_log_emissions(likelihoods, observed, haplotypes, cohort)
    entry = float(unknown_entry) * unknown_copies(k)
    state_cost = -emissions.sum(axis=2) + entry[None, :]
    per_sample = switching_viterbi_cost(binned(emissions, snps_per_bin), switch_penalty, entry)
    n = len(likelihoods)
    assignments = np.full((n, 2), k, dtype=np.int64)
    slots = np.full(n, 2, dtype=np.int64)
    mask = np.zeros((n, len(every)), dtype=np.uint8)
    for s in range(n):
        if not observed[s].any():
            mask[s, -1] = 1
            continue
        threshold = state_cost[s].min() + tie
        for category, (lo, hi) in enumerate(((0, n_pairs), (n_pairs, n_pairs + k), (n_pairs + k, len(every)))):
            members = [index for index in range(lo, hi) if state_cost[s, index] <= threshold]
            if members:
                assignments[s] = multiset_meet([every[index] for index in members], k)
                slots[s] = category
                mask[s, members] = 1
                break
    return assignments, per_sample, slots, mask, state_cost


def update_costs(likelihoods, observed, cohort=None):
    """(genotype cost float64[N,L,3], unknown-partner cost float64[N,L,2]) of the H step: minus the log likelihood
    of the cell under the genotype, and under a known allele beside an unknown copy drawn from the cohort; all zero
    at unobserved cells. No cap: the cell's redraw in the mixed likelihoods is the model's robustness."""
    log_gl = np.where(observed[..., None], np.log(likelihoods), 0.0)
    _q0, _q1, _q2, f = cohort_shares(likelihoods, cohort)
    unknown = -np.log(
        np.stack(
            (
                (1.0 - f) * likelihoods[..., 0] + f * likelihoods[..., 1],
                (1.0 - f) * likelihoods[..., 1] + f * likelihoods[..., 2],
            ),
            axis=2,
        )
    )
    return -log_gl, np.where(observed[..., None], unknown, 0.0)


def ref_update(likelihoods, observed, haplotypes, mask, cohort, tie, schedule_reverse=False):
    """One Gauss-Seidel H sweep from the full membership mask; returns (new rows, changes).

    Founders visited by decreasing expected-copy usage (homozygous states count two copies), equal usage by index
    (descending under the reversed schedule); zero-usage founders keep their rows. Each tied state of a sample
    carries 1/|T| of its evidence. Sums are exactly rounded (math.fsum). Ties within the band keep the allele."""
    k, length = haplotypes.shape
    every = states(k)
    genotype, unknown = update_costs(likelihoods, observed, cohort)
    rows = haplotypes.copy()
    members = [[every[index] for index in np.flatnonzero(row)] for row in mask]
    usage = [
        math.fsum(sum((a == f) + (b == f) for a, b in sample) / len(sample) for sample in members) for f in range(k)
    ]
    order = sorted((f for f in range(k) if usage[f] > 0), key=lambda f: (-usage[f], -f if schedule_reverse else f))
    changes = 0
    for founder in order:
        for site in range(length):
            terms0, terms1 = [], []
            for s, sample in enumerate(members):
                touching = [pair for pair in sample if founder in pair]
                if not touching:
                    continue
                h = sum(a == b == founder for a, b in touching)
                u = sum(b == k for a, b in touching)
                partners = [b if a == founder else a for a, b in touching if a != b and b != k]
                c1 = sum(int(rows[j, site]) for j in partners)
                c0 = len(partners) - c1
                g0, g1, g2 = genotype[s, site]
                u0, u1 = unknown[s, site]
                terms0.append(((h + c0) * g0 + c1 * g1 + u * u0) / len(sample))
                terms1.append((c0 * g1 + (h + c1) * g2 + u * u1) / len(sample))
            nll0, nll1 = math.fsum(terms0), math.fsum(terms1)
            current = rows[founder, site]
            value = current if abs(nll0 - nll1) < tie else int(nll1 < nll0)
            changes += int(value != current)
            rows[founder, site] = value
    return rows, changes


def ref_fit(likelihoods, observed, start, model, quanta, limit, schedule_reverse=False):
    """The fixed-K trajectory H0 -> H(A(H0)) -> ... : stop at a fixed point, at a repeated state (returning the
    cycle's lowest-NLL state, earlier visits winning NLL ties within the nll quantum) or after ``limit`` H steps.
    Returns (rows, assignments, per-sample cost, unknown slots, nll, status in {"fixed_point", "cycle", "limit"})."""
    rows = np.array(start, dtype=np.int64)
    visited, history = {}, []
    completed = 0
    while True:
        assignments, cost, slots, mask, _ = ref_assign(
            likelihoods, observed, rows, None, model.snps_per_bin,
            PATH_DIVISOR * switch_cost(BIN_RESET, len(rows) + 1), quanta.sample, unknown_entry(model, len(rows)),
        )
        nll = math.fsum(cost.tolist())
        key = rows.tobytes()
        if key in visited:
            cycle = history[visited[key]:]
            best = cycle[0]
            for candidate in cycle[1:]:
                if candidate[4] < best[4] - quanta.nll:
                    best = candidate
            return (*best[:5], "cycle")
        visited[key] = len(history)
        history.append((rows.copy(), assignments, cost, slots, nll))
        if completed >= limit:
            return rows, assignments, cost, slots, nll, "limit"
        following, changes = ref_update(
            likelihoods, observed, rows, mask, None, quanta.h_step, schedule_reverse
        )
        completed += 1
        if changes == 0:
            return rows, assignments, cost, slots, nll, "fixed_point"
        rows = following


def unknown_entry(model, k):
    """Nats a state pays per unknown copy where it begins: the path divisor times the copy's prior odds against one of
    the k rows, log((1 - w) / (k w)) at the copy's mass w (never negative)."""
    w = model.unknown_copy_mass
    return PATH_DIVISOR * max(0.0, math.log((1.0 - w) / (k * w)))


def ref_block_scale(likelihoods, observed, cohort=None):
    """The block's null NLL: every sample wholly unexplained, sum over observed cells of -log(q . GL), exactly
    rounded."""
    q0, q1, q2, _f = cohort_shares(likelihoods, cohort)
    values = -np.log(q0 * likelihoods[..., 0] + q1 * likelihoods[..., 1] + q2 * likelihoods[..., 2])[observed]
    return math.fsum(values.tolist())


# ---------------------------------------------------------------------------------------------------------------
# Tie classes and whole-class budgets, re-stated from docs/developer/ties.md and discovery.md
# ---------------------------------------------------------------------------------------------------------------


def chained_classes(values, quantum, descending=False):
    """Class index per element: sort exact values, a new class wherever the consecutive gap exceeds the quantum."""
    values = np.asarray(values, dtype=np.float64)
    sign = -1.0 if descending else 1.0
    order = sorted(range(len(values)), key=lambda i: sign * values[i])
    classes = np.empty(len(values), dtype=np.int64)
    current, previous = -1, None
    for i in order:
        value = sign * values[i]
        if previous is None or (value != previous and value - previous > quantum):
            current += 1
        classes[i] = current
        previous = value
    return classes


def whole_class_admission(class_sizes, width):
    """(admitted class count, omitted-whole flag) of ranked classes under a width with a 2x straddling allowance:
    keep complete classes while fewer than ``width`` are kept; a class that would take the total beyond 2 x width
    is omitted whole and ends admission. A leading class above 2 x width is the exception: whole_class_cut admits its
    first 2 x width members (see whole_class_leading_trim)."""
    kept = 0
    for index, size in enumerate(class_sizes):
        if index and kept >= width:
            return index, False
        if kept + size > 2 * width:
            return index, True
        kept += size
    return len(class_sizes), False


def whole_class_leading_trim(class_sizes, width):
    """Members of an overlarge leading class that whole_class_cut admits (its first max(1, 2 x width)), else 0."""
    if class_sizes and class_sizes[0] > 2 * width:
        return max(1, 2 * width)
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Closed-form cavity score of an edge-free panel (DI10)
# ---------------------------------------------------------------------------------------------------------------


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def ref_edge_free_cavity(likelihoods, haplotypes, mask, params, elbo_tie):
    """float64[N]: each sample's leave-one-out cavity log predictive for a panel whose memberships contain no
    heterozygous row pair (so every founder's mean-field factor is isolated and its update is exact).

    Held-out founder posterior: q = sigmoid(sum over the other samples of share x (log-evidence of ALT - of REF)),
    the logit set to 0 inside the nll band; q = 1/2 for a founder no other sample carries. Homozygous (a, a)
    states contribute log g0 / log g2, (a, U) states log((g0 + g1)/2) / log((g1 + g2)/2). Per-site state
    predictives: (a, a) (1-q)g0 + q g2; (a, b) the independent-copy genotype mixture; (a, U)
    (1-q)(g0+g1)/2 + q(g1+g2)/2; (U, U) g0/4 + g1/2 + g2/4. Dirichlet state prior with the held-out sample's
    shares removed; score = log sum over states of prior x product over sites of predictives."""
    floor = params.likelihood_floor
    gl = np.maximum(likelihoods, floor)
    n, length, _ = likelihoods.shape
    k = len(haplotypes)
    every = states(k)
    n_pairs = k * (k + 1) // 2
    w, alpha = params.unknown_copy_mass, params.state_concentration  # independent copies, each unknown with mass w
    base = np.array(
        [(1 - w) ** 2 * (1.0 if a == b else 2.0) / k**2 for a, b in every[:n_pairs]]
        + [2.0 * w * (1 - w) / k] * k
        + [w * w]
    )
    base /= base.sum()
    share = 1.0 / mask.sum(axis=1)
    counts = (mask * share[:, None]).sum(axis=0)
    log_g = np.log(gl)
    rw = np.log(np.maximum(np.stack((0.5 * (likelihoods[..., 0] + likelihoods[..., 1]),
                                     0.5 * (likelihoods[..., 1] + likelihoods[..., 2])), axis=2), floor))
    logit_terms = np.zeros((n, k, length))
    support = np.zeros((n, k), dtype=bool)
    for s in range(n):
        for state in np.flatnonzero(mask[s]):
            a, b = every[state]
            assert not (a < b < k), "reference covers edge-free panels only"
            if a < k:
                support[s, a] = True
            if a == b < k:
                logit_terms[s, a] += share[s] * (log_g[s, :, 2] - log_g[s, :, 0])
            elif a < k:
                logit_terms[s, a] += share[s] * (rw[s, :, 1] - rw[s, :, 0])
    total = logit_terms.sum(axis=0)
    scores = np.empty(n)
    for s in range(n):
        q = np.full((k, length), 0.5)
        for f in range(k):
            if support[np.arange(n) != s, f].any():
                for site in range(length):
                    logit = total[f, site] - logit_terms[s, f, site]
                    q[f, site] = 0.5 if abs(logit) <= elbo_tie else _sigmoid(logit)
        g0, g1, g2 = likelihoods[s, :, 0], likelihoods[s, :, 1], likelihoods[s, :, 2]
        emission = np.empty(len(every))
        for state, (a, b) in enumerate(every):
            if b < k:
                p2 = q[a] * q[b]
                p0 = (1 - q[a]) * (1 - q[b])
                value = (1 - q[a]) * g0 + q[a] * g2 if a == b else p0 * g0 + (1 - p0 - p2) * g1 + p2 * g2
            elif a < k:
                value = 0.5 * (1 - q[a]) * g0 + 0.5 * g1 + 0.5 * q[a] * g2
            else:
                value = 0.25 * g0 + 0.5 * g1 + 0.25 * g2
            emission[state] = np.log(np.maximum(value, floor)).sum()
        prior = np.log(counts - share[s] * mask[s] + alpha * base) - math.log(n - 1 + alpha)
        terms = prior + emission
        scores[s] = terms.max() + math.log(np.exp(terms - terms.max()).sum())
    return scores
