"""Tail exchange on a refined component: undo a chimeric join that read linkage contradicts.

Owns the move's score (a tempered read-state likelihood of each sample under a panel), the price of every tail exchange from one
forward and one backward pass, and the acceptance rule. No storage, clocks or scheduling: the stage supplies the
per-site read terms (stages.assembly.tail_exchange).
Method: docs/methods/founder_refinement.md#tail-exchange.

Why. A founder row is a path through the prepared rows of its blocks. The joins and the refinement choose that path
by F, a max-path score that treats every site as an independent observation of the genotype. On libraries whose
reads span many sites that is wrong in one direction that matters here: where all of a sample's reads at a stretch
come from one homologue, every site of the stretch repeats the same evidence, and F reads the stretch as a change
of founder. Enough such samples make F prefer a panel in which two founder rows continue each other's haplotype
from some block on (a chimeric join); F then rejects the correct panel. A read class that persists along the read
explains such a stretch without a change of founder, so a score that carries the read class can tell the two
panels apart where F cannot.

The score. Per sample the hidden state at an active site is (founder of homologue 1, founder of homologue 2,
read class). Between consecutive active sites each homologue keeps its founder or redraws it uniformly with the
refinement's map-derived reset probability (the transition whose stay / move ratio is F's switch cost), and the
class moves by the library's fitted class operator composed over the sites the sample skips. The site factor is
exp(weight x term), term the read-state site term of the ordered allele pair and class
(science.painting.read_pairs), weight the painting's path strength 1 / path_divisor. The sample's score sums
over all paths; with weight below one it is a tempered comparison of panels on the same evidence, not a normalised
likelihood (the strength is an empirical choice, docs/methods/founder_refinement.md#tail-exchange). A library without read sharing has memoryless class operators; a sample that bypasses the read
state has one class and the unfloored mixture term.

The move. For rows a < b and a block cut c >= 1 the candidate panel keeps both rows on blocks < c and exchanges
them on blocks >= c. With alpha the forward message after the sample's last active site before the cut and m the
backward message before the transition into its first active site at or after it,

    L_candidate = sum over (x, y, class) of alpha(x, y, class) m(p x, p y, class),   p the transposition (a b),

because the founder transition is the same for every founder and so commutes with a relabelling. One forward and
one backward pass price every (cut, a, b) of a sample: O(L K^2 C^2 + B K^3 C) per sample.

Acceptance. The score differs from F in more than the read state: it sums over founder paths at a tempered
strength where F maximises at full strength, with no floor. Where the read state makes no difference to a
candidate, that remaining disagreement with F is not better evidence than F: on real short-read data the score
preferred an exchange across a stretch where two rows are identical that an independent pedigree phasing excludes.
The move therefore acts only on what modelling read memory contributes. A sample's read-memory gain is its score
gain minus its gain under the same chain with the read class drawn afresh from the site's class law at every site
(no read memory, the same class law everywhere); it is zero for a sample without read sharing. It is not confined
to reads that span the cut: the repairs it supports rest on read memory near the cut explaining stretches that the
memoryless score, like F, reads as founder changes (with the class redrawn on the crossing edge alone their support
does not change). A candidate passes when both the cohort's summed score gain and its summed read-memory gain
exceed the acceptance quantum and stay positive after deleting their most-gaining sample (the diplotype exchange's
rule, science.assembly.exchange step 6, with the same quantum), and its read-memory gain also exceeds the log of the
number of candidates it is chosen among (eligible cuts x row pairs: the code length of naming the move; a small
effect of read memory at the best of thousands of cuts does not pay it). The largest passing score gain is
committed, ties to the lower (cut, a, b); the messages
are recomputed and the search repeats until no candidate passes. The move never changes an allele or the founder
count: it only re-links existing prepared rows.

Numerics. Messages are kept in the linear domain and rescaled per site (a ratio of two sums over the same
messages needs no scale). A candidate's mass is summed directly from non-negative products (the states that use
neither row, from row sums built by additions only, then the relabelled states that use a or b), never as a
difference, so a sample's gain keeps its
relative precision however small the ratio: a strongly negative sample enters the cohort sum and the leave-one-out
test exactly. A sample for which the candidate has no mass at all contributes IMPOSSIBLE."""

from __future__ import annotations

import hashlib
import math

import numpy as np
from numba import prange, types

from haplotype_reconstruction.core.kernels import kernel

from .refinement.overloads import overloads_for
from .refinement.window import (
    capacity,
    cover,
    gap_cost,
    informative_at,
    locate,
    site_cost,
    site_logs,
    sites_of,
)

__all__ = [
    "ordered_code", "site_profile", "evidence_profile", "tail_gains", "tail_gains_for_samples",
    "passing_candidates", "choose_exchange", "candidate_price", "exchange_tails",
]

_B1 = types.boolean[::1]
_B2 = types.boolean[:, ::1]
_EVIDENCE_RO = types.Array(types.float32, 3, "C", readonly=True)
_EVIDENCE_RW = types.Array(types.float32, 3, "C", readonly=False)
_F = types.float64
_F1 = types.float64[::1]
_F2 = types.float64[:, ::1]
_F3 = types.float64[:, :, ::1]
_I1 = types.int64[::1]
_S2 = types.float32[:, ::1]
_F4 = types.float64[:, :, :, ::1]
_H2 = types.int16[:, ::1]

IMPOSSIBLE = -1.0e6
"""A sample's gain (nats) when the candidate panel gives its data no mass: finite, so cohort sums stay finite, and
far below anything the other samples can outweigh."""


@kernel(overloads=((types.int16, types.int16), (types.int64, types.int64)), cache=True, inline="always", nogil=True)
def ordered_code(x, y):
    """The read terms' code of an ordered pair of coded alleles (called 0 / 1, or -2 - prepared row when uncalled;
    science.painting.read_pairs): two copies of one uncalled prepared row share one latent allele (code 9)."""
    if x < 0 and x == y:
        return 9
    return 3 * (x if x >= 0 else 2) + (y if y >= 0 else 2)


def site_profile(window, samples):
    """(active bool[S, L], costs float32[S, L]) of a refinement window: the sites F scores for each sample (kept,
    with at least one called local row, the sample's evidence not uniform) and the homologue switch cost entering
    each (inf where none enters). The move reads exactly the sites and the map F reads."""
    sites = int(sites_of(window))
    active = np.zeros((samples, sites), np.bool_)
    costs = np.full((samples, sites), np.inf, np.float32)
    _site_profile(window, active, costs)
    return active, costs


@kernel(overloads=overloads_for(__name__, "_site_profile"), cache=True, parallel=True, nogil=True)
def _site_profile(window, active, costs):
    samples, sites = active.shape
    span = capacity(window)
    for lo in range(0, sites, span):
        hi = min(sites, lo + span)
        cover(window, lo, hi, 0, samples, False)
        for sample in prange(samples):
            logs = np.zeros(7)
            for site in range(lo, hi):
                forward, column, row = locate(window, sample, site)
                if not site_logs(window, sample, forward, column, row, logs):
                    continue
                active[sample, site] = True
                costs[sample, site] = site_cost(window, sample, forward, column, row)


@kernel(
    overloads=(
        (_EVIDENCE_RO, _B1, _F1, types.int64),
        (_EVIDENCE_RW, _B1, _F1, types.int64),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def evidence_profile(ev, kept, hazards, founders):
    """(active bool[S, L], costs float32[S, L]) directly from component evidence without building Windows.

    Exact equivalent of site_profile(window, samples) for forward orientation: active[s, f] marks every kept
    informative site of sample s and costs[s, f] holds the forward switch cost entering f from s's previous
    informative site (+inf at skipped sites and each sample's first informative site).
    """
    samples, sites = ev.shape[0], ev.shape[1]
    active = np.zeros((samples, sites), np.bool_)
    costs = np.full((samples, sites), np.inf, np.float32)
    K = float(founders)
    unit = np.empty(sites, np.float32)
    for t in range(sites):
        unit[t] = gap_cost(0.0 + hazards[t], K)
    for s in prange(samples):
        seen = False
        mass = 0.0
        last = -1
        for f in range(sites):
            if seen:
                mass += hazards[f]
            if not informative_at(ev, kept, s, f):
                continue
            active[s, f] = True
            if seen:
                if last == f - 1:
                    costs[s, f] = unit[f]
                else:
                    costs[s, f] = gap_cost(mass, K)
            seen = True
            mass = 0.0
            last = f
    return active, costs


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _founder_step(source, target, work, t, founders, classes):
    """target = ((1 - t) I + t 1 1') applied to each homologue of source: stay, or redraw at relative weight t
    (symmetric, so the forward and the backward pass share it)."""
    for c in range(classes):
        for y in range(founders):
            pooled = 0.0
            for x in range(founders):
                pooled += source[x, y, c]
            for x in range(founders):
                work[x, y, c] = (1.0 - t) * source[x, y, c] + t * pooled
        for x in range(founders):
            pooled = 0.0
            for y in range(founders):
                pooled += work[x, y, c]
            for y in range(founders):
                target[x, y, c] = (1.0 - t) * work[x, y, c] + t * pooled


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _sample_tail_gains(
    sample, out_row, alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass, weight, memoryless, gains
):
    """Compute one sample's tail-exchange log-likelihood ratios into ``gains[out_row]``."""
    founders, sites = alleles.shape
    blocks = len(offsets) - 1
    all_classes = terms.shape[3]
    classes = 1 if bypass[sample] else all_classes
    state = np.zeros((founders, founders, classes))
    work = np.zeros((founders, founders, classes))
    other = np.zeros((founders, founders, classes))
    factor = np.zeros((10, classes))
    edge = np.zeros((classes, classes))
    alpha = np.zeros((blocks, founders, founders, classes))
    joint = np.zeros((founders, founders))
    before = np.zeros((founders, founders + 1))     # before[x, j]: joint[x, :j] summed
    after = np.zeros((founders, founders + 1))      # after[x, j]: joint[x, j:] summed
    middle = np.zeros(founders)
    have = np.zeros(blocks, dtype=np.bool_)
    begun = False
    first_active = -1
    cut = 1
    alive = True
    for site in range(sites):
        while cut < blocks and offsets[cut] <= site:
            if begun:
                alpha[cut] = state
                have[cut] = True
            cut += 1
        if not active[sample, site]:
            continue
        if begun:
            cost = np.float64(costs[sample, site])   # F's stored cost; the weight in full precision
            if cost < np.inf:
                _founder_step(state, other, work, math.exp(-cost), founders, classes)
                state[:] = other
            if classes > 1 and memoryless:
                for x in range(founders):
                    for y in range(founders):
                        pooled = 0.0
                        for old in range(classes):
                            pooled += state[x, y, old]
                        for new in range(classes):
                            state[x, y, new] = pooled * site_laws[sample, site, new]
            elif classes > 1:
                for old in range(classes):
                    for new in range(classes):
                        edge[old, new] = math.exp(edges[sample, site, old, new])
                for x in range(founders):
                    for y in range(founders):
                        for new in range(classes):
                            value = 0.0
                            for old in range(classes):
                                value += state[x, y, old] * edge[old, new]
                            other[x, y, new] = value
                state[:] = other
        else:
            for x in range(founders):
                for y in range(founders):
                    for c in range(classes):
                        state[x, y, c] = math.exp(initial[sample, c]) if classes > 1 else 1.0
            begun = True
            first_active = site
        for code in range(10):
            for c in range(classes):
                factor[code, c] = math.exp(weight * terms[sample, site, code, c])
        top = 0.0
        for x in range(founders):
            ax = alleles[x, site]
            for y in range(founders):
                code = ordered_code(ax, alleles[y, site])
                for c in range(classes):
                    value = state[x, y, c] * factor[code, c]
                    state[x, y, c] = value
                    top = max(top, value)
        if not top > 0.0:
            alive = False
            break
        state /= top
    if first_active < 0 or not alive:
        return
    # backward: `state` is the likelihood of every later site given the state after the current site
    state[:] = 1.0
    pending = other
    pending_site = -1
    cut = blocks - 1
    for site in range(sites - 1, first_active - 1, -1):
        if not active[sample, site]:
            continue
        # the cuts between this active site and the next later one take the pending boundary message
        while cut >= 1 and offsets[cut] > site:
            if pending_site >= 0 and offsets[cut] <= pending_site and have[cut]:
                # joint[x, y]: the current panel's mass through founder pair (x, y) at the boundary
                total = 0.0
                for x in range(founders):
                    for y in range(founders):
                        value = 0.0
                        for c in range(classes):
                            value += alpha[cut, x, y, c] * pending[x, y, c]
                        joint[x, y] = value
                        total += value
                if total > 0.0:
                    for x in range(founders):
                        running = 0.0
                        for y in range(founders):
                            before[x, y] = running
                            running += joint[x, y]
                        before[x, founders] = running
                        running = 0.0
                        after[x, founders] = 0.0
                        for y in range(founders - 1, -1, -1):
                            running += joint[x, y]
                            after[x, y] = running
                    pair = 0
                    for a in range(founders):
                        for x in range(founders):
                            middle[x] = 0.0             # joint[x, a + 1 : b] summed, as b advances
                        for b in range(a + 1, founders):
                            # the candidate's mass, every term non-negative: pairs that use neither row keep
                            # their mass (each row's columns below a, between a and b, above b: sums built by
                            # additions only); pairs that use a or b continue on the other row's backward message
                            mass = 0.0
                            for x in range(founders):
                                if x != a and x != b:
                                    mass += before[x, a] + middle[x] + after[x, b + 1]
                                middle[x] += joint[x, b]
                            for c in range(classes):
                                for y in range(founders):
                                    py = b if y == a else (a if y == b else y)
                                    mass += alpha[cut, a, y, c] * pending[b, py, c]
                                    mass += alpha[cut, b, y, c] * pending[a, py, c]
                                for x in range(founders):
                                    if x == a or x == b:
                                        continue
                                    mass += alpha[cut, x, a, c] * pending[x, b, c]
                                    mass += alpha[cut, x, b, c] * pending[x, a, c]
                            gains[out_row, cut, pair] = math.log(mass / total) if mass > 0.0 else IMPOSSIBLE
                            pair += 1
            cut -= 1
        if site == first_active:
            break
        for code in range(10):
            for c in range(classes):
                factor[code, c] = math.exp(weight * terms[sample, site, code, c])
        for x in range(founders):
            ax = alleles[x, site]
            for y in range(founders):
                code = ordered_code(ax, alleles[y, site])
                for c in range(classes):
                    work[x, y, c] = state[x, y, c] * factor[code, c]
        if classes > 1 and memoryless:
            for x in range(founders):
                for y in range(founders):
                    pooled = 0.0
                    for new in range(classes):
                        pooled += site_laws[sample, site, new] * work[x, y, new]
                    for old in range(classes):
                        state[x, y, old] = pooled
        elif classes > 1:
            for old in range(classes):
                for new in range(classes):
                    edge[old, new] = math.exp(edges[sample, site, old, new])
            for x in range(founders):
                for y in range(founders):
                    for old in range(classes):
                        value = 0.0
                        for new in range(classes):
                            value += edge[old, new] * work[x, y, new]
                        state[x, y, old] = value
        else:
            state[:] = work
        cost = np.float64(costs[sample, site])
        if cost < np.inf:
            _founder_step(state, pending, work, math.exp(-cost), founders, classes)
        else:
            pending[:] = state
        top = pending.max()
        if not top > 0.0:
            break
        pending /= top
        pending_site = site
        state[:] = pending


@kernel(
    overloads=((_H2, _I1, _B2, _S2, _F4, _F4, _F2, _F3, _B1, _F, types.boolean),),
    cache=True, parallel=True, nogil=True,
)
def tail_gains(alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass, weight, memoryless):
    """float64[n, B, P]: each sample's log(L_candidate / L_current) for the exchange of rows (a, b) from block cut on
    (pairs a < b in lexicographic order; cut 0 unused). Zero where the sample has no active site on one side of the
    cut, and for a sample without active sites.

    alleles int16[K, L]: the panel's coded alleles (refinement.objective.selected_alleles); offsets int64[B + 1]:
    block bounds on the site axis; active bool[n, L], costs float32[n, L]: site_profile rows of the batch; terms
    float64[n, L, 10, C], edges float64[n, L, C, C], initial float64[n, C], site_laws float64[n, L, C], bypass
    bool[n]: science.painting.read_pairs.ordered_pair_terms; weight: the path strength; memoryless: draw the read
    class afresh from the site's class law at every site instead of moving it by the class operator (the same
    score without read memory; a bypassed sample has one class and is the same either way)."""
    founders = alleles.shape[0]
    blocks = len(offsets) - 1
    pairs = founders * (founders - 1) // 2
    gains = np.zeros((len(active), blocks, pairs))
    for sample in prange(len(active)):
        _sample_tail_gains(
            sample, sample, alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass,
            weight, memoryless, gains,
        )
    return gains


@kernel(
    overloads=((_H2, _I1, _B2, _S2, _F4, _F4, _F2, _F3, _B1, _F, types.boolean, _I1),),
    cache=True, parallel=True, nogil=True,
)
def tail_gains_for_samples(
    alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass, weight, memoryless, sample_indices
):
    """float64[len(sample_indices), B, P]: tail_gains evaluated only for the selected batch sample indices,
    reading directly from the batch arrays without copying terms or edges (skipping bypassed samples on
    memoryless=True passes)."""
    founders = alleles.shape[0]
    blocks = len(offsets) - 1
    pairs = founders * (founders - 1) // 2
    n_selected = len(sample_indices)
    gains = np.zeros((n_selected, blocks, pairs))
    for pos in prange(n_selected):
        sample = sample_indices[pos]
        _sample_tail_gains(
            sample, pos, alleles, offsets, active, costs, terms, edges, initial, site_laws, bypass,
            weight, memoryless, gains,
        )
    return gains


def passing_candidates(total, strongest, quantum, memory=None, memory_strongest=None, price=0.0):
    """bool[B, P]: the candidates that pass the acceptance rule.

    total float64[B, P]: the cohort's summed score gains; strongest float64[B, P]: each candidate's largest sample
    gain. memory, memory_strongest: the same two tables of the read-memory gain (a sample's score gain minus its
    gain under the memoryless class chain). A table passes at a candidate when its sum exceeds the quantum and
    stays positive without its largest sample (science.assembly.exchange step 6); a candidate must pass on the
    score and, when given, on the read-memory gain, whose sum must also exceed ``price``, the log of the number of
    candidates the commitment is chosen among (candidate_price). Cut 0 never passes."""
    total = np.asarray(total, np.float64)
    passing = (total > float(quantum)) & (total - np.asarray(strongest, np.float64) > 0.0)
    if memory is not None:
        memory = np.asarray(memory, np.float64)
        passing &= memory > max(float(quantum), float(price))
        passing &= memory - np.asarray(memory_strongest, np.float64) > 0.0
    passing[0] = False
    return passing


def _symmetric_panel_digest(rows: np.ndarray) -> bytes:
    """Mirror- and row-order-invariant SHA-256 digest of a K x B panel row matrix."""
    arr = np.ascontiguousarray(rows, dtype="<i8")
    per_row = []
    for r in range(arr.shape[0]):
        fwd = arr[r].tobytes()
        rev = arr[r, ::-1].tobytes()
        per_row.append(hashlib.sha256((fwd + rev) if fwd <= rev else (rev + fwd)).digest())
    per_row.sort()
    return hashlib.sha256(b"".join(per_row)).digest()


def _pair_from_index(founders: int, pair: int) -> tuple[int, int]:
    """(a, b) with 0 <= a < b < founders for lexicographic pair index ``pair``."""
    idx = int(pair)
    for a in range(founders):
        span = founders - 1 - a
        if idx < span:
            return a, a + 1 + idx
        idx -= span
    raise IndexError(pair)


def choose_exchange(
    total,
    strongest,
    quantum,
    memory=None,
    memory_strongest=None,
    price=0.0,
    *,
    rows=None,
    pairs=None,
    tie_quantum=None,
):
    """The candidate to commit, or None: (cut, pair index, cohort gain, gain without its strongest sample): the
    largest score gain among passing_candidates. When ``rows`` or ``tie_quantum`` is given, candidates within
    ``tie_quantum`` (default ``quantum``) of the best passing score gain break ties by symmetric canonical digest
    of ``exchange_tails(rows, cut, a, b)`` and center distance ``abs(2 * cut - blocks)``."""
    total = np.asarray(total, np.float64)
    passing = passing_candidates(total, strongest, quantum, memory, memory_strongest, price)
    if not passing.any():
        return None
    best = np.where(passing, total, -np.inf)
    if rows is None and tie_quantum is None:
        cut, pair = np.unravel_index(int(np.argmax(best)), best.shape)  # argmax: the first of equal maxima
        return int(cut), int(pair), float(total[cut, pair]), float(total[cut, pair] - np.asarray(strongest)[cut, pair])
    top = float(np.max(best))
    tq = float(quantum) if tie_quantum is None else float(tie_quantum)
    tied_cuts, tied_pairs = np.nonzero(passing & (total >= top - tq))
    blocks = total.shape[0]
    if len(tied_cuts) == 1:
        cut, pair = int(tied_cuts[0]), int(tied_pairs[0])
    elif rows is not None:
        rows_arr = np.asarray(rows)
        founders = rows_arr.shape[0]
        best_key = None
        cut, pair = int(tied_cuts[0]), int(tied_pairs[0])
        for c_val, p_val in zip(tied_cuts.tolist(), tied_pairs.tolist(), strict=True):
            if pairs is not None:
                a, b = int(pairs[p_val][0]), int(pairs[p_val][1])
            else:
                a, b = _pair_from_index(founders, p_val)
            digest = _symmetric_panel_digest(exchange_tails(rows_arr, c_val, a, b))
            key = (digest, abs(2 * c_val - blocks), c_val, p_val)
            if best_key is None or key < best_key:
                best_key = key
                cut, pair = c_val, p_val
    else:
        best_key = None
        cut, pair = int(tied_cuts[0]), int(tied_pairs[0])
        for c_val, p_val in zip(tied_cuts.tolist(), tied_pairs.tolist(), strict=True):
            key = (abs(2 * c_val - blocks), c_val, p_val)
            if best_key is None or key < best_key:
                best_key = key
                cut, pair = c_val, p_val
    return int(cut), int(pair), float(total[cut, pair]), float(total[cut, pair] - np.asarray(strongest)[cut, pair])


def candidate_price(candidates: int) -> float:
    """log of the number of candidates a commitment is chosen among (eligible cuts x row pairs): the code length
    of naming one of them, which its read-memory gain must exceed. Without it the best of thousands of candidates
    passes on a small effect of read memory."""
    return math.log(max(int(candidates), 1))


def exchange_tails(rows, cut, a, b):
    """A copy of the K x B panel with rows a and b exchanged on blocks >= cut."""
    out = np.array(rows, copy=True)
    out[[a, b], cut:] = rows[[b, a], cut:]
    return out
