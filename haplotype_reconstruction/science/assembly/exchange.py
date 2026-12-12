"""Diplotype and site exchanges on a refined component.

Owns the move's candidates (maximum-path painting, locked runs, anchors), the exchange row, the copy predicate and
the sequential acceptance by the refinement's exact objective. No storage, clocks or scheduling: the stage supplies
the engine that scores a panel (stages.assembly.exchange).
Method: docs/methods/founder_refinement.md#diplotype-exchange.

Why. A founder row is a path through the prepared rows of its blocks. When every carrier of a rare haplotype
carries it with the same partner, a block's genotype data fix the carriers' diplotype but not its split into two
rows, and block stages may hold a split that reuses the wrong neighbour. No path through the existing prepared rows
is the other split; this move builds it.

The move, on one component after its last refinement fit:

1. Paint: every sample's maximum path under the refinement objective F over unordered founder pairs (paint; the
   objective's site terms and map-derived switch costs; canonical ties).
2. Locked runs: row v is locked to u on a maximal run of sites where every sample whose path uses v is in the
   state {u, v}, u != v. Its carriers are the samples that use v anywhere in the run. The run is also offered
   extended: the maximal interval containing it on which some carrier uses v and every carrier using v is in
   {u, v}, with the same carriers. Samples outside the carriers are not read, so one sample whose maximum path
   takes v with another partner (often by a near tie) cannot hide the whole stretch from the search; step 6 still
   charges that sample's loss in full and takes positive evidence from the carriers only.
3. Anchors: every founder w (not u, not v) that a sample using v at an end of the run pairs with v at the
   neighbouring site outside it; an extended run also keeps its strict run's anchors. One candidate per anchor: up
   to min(K - 2, 2 x carriers) per strict run and K - 2 per extended run (the samples at its ends need not be
   carriers); an extended candidate equal to an earlier one is dropped.
4. Exchange row X on the run's objective sites: X = v where u = v; X = 1 - w where u != v; uncalled where a needed
   call is missing. Where u != v the pair {w, X} has the dosage of {u, v}; where u = v != w it is one dose off and the
   exact objective charges it. No allele is estimated from evidence (PreparedPanel.inference stays free of feedback).
5. Copy predicate: X is compatible with a founder row k when no objective site of the run has X and k both called
   and different. A candidate whose X is compatible with ANY of the K rows (v and non-partner rows included) is a
   copy and is never scored: it would put no new called allele content into the panel on the run. Missing calls
   never make X new.
6. Every non-copy candidate must improve the cohort objective, including after deleting its most-gaining sample.
   Its carrier-backed gain must cover the conditional edit cost and remain positive after deleting the strongest
   carrier (shared_exchange_support). Each comparison uses the same acceptance quantum. Commit the largest passing
   cohort gain, breaking ties by (v, start, stop, w), then repaint and derive the candidates again.

An accepted X becomes one appended prepared row in each block of its run: the source row (the row v's path held)
on all four published fields outside the run's sites, X inside. Outside the run an uncalled allele of the appended
row is the SAME latent allele as the source row's (latent identity, component_workspace.coded_leaf), so the
objective's unknown-allele classes there are those of the source row.

Cost per round: one painting O(S L K^2); candidates are at most K locked runs per site, each with at most one
extended run, times A anchors, A <= K - 2; an extended run reads its carriers' states outward from the
strict run to the first site that fails, O(carriers x its length). Each candidate is scored over the whole component
by the refinement engine, O(S L K^2). Exact scoring over the run with boundary messages would remove one factor L and
is not built. Measured on 188 simulated contigs of 17 designs (K 6 to 16), the extended runs raise the scored
candidates from 165 to 857 (x5.2); a pass takes 0.1 to 6 s on 24 threads. Every sample is scored for every
candidate (no carrier-only shortcut). Uncalled alleles are coded in int16 as -2 - row (LEAF_ROW_CAPACITY rows per
block): trial panels are built in batches that respect it, and a committed row that would exceed it raises.

Site exchange prices suffix transpositions by joining forward and backward max-path messages. A trial exchanges
two founder paths from its cut onward, building two prepared rows for an interior cut. The exact score must improve
with and without the strongest sample. See docs/methods/founder_refinement.md#site-exchange.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from heapq import nsmallest
from typing import Any

import numpy as np
from numba import get_num_threads, prange, types

from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.science.shared.emissions import (
    predictive_likelihood,
    robust_log_likelihood,
)

from .refinement.component_workspace import LEAF_ROW_CAPACITY, coded_leaf, frozen
from .refinement.gains import exchange_pairs, pair_index
from .refinement.objective import pair_code7, pair_dosages, transition, unordered_pairs
from .refinement.parameters import ACCEPTANCE_GAIN_FLOOR, DEFAULT_RESET_RATE
from .refinement.reductions import panel_objective
from .refinement.window import gap_cost, informative_at

# Morgan-capped coarse site-exchange grid (H10): max 0.025 cM (0.00025 M) and at most 25 objective sites per step.
SITE_EXCHANGE_MAX_COARSE_MORGANS = 0.00025
SITE_EXCHANGE_MAX_COARSE_SITES = 25
_COARSE_SNAP_REL = 1e-10
_SITE_GAIN_BATCH_BYTES = 256 << 20  # Per-sample trial gains awaiting reduction, in bytes.
# Keep each pricing workspace below the multi-GiB resident scorer and leave room for its other arrays.
_SITE_PRICE_CHUNK_BYTES = 1 << 30  # All workers' backward messages, and separately the refinement request arrays.

_HAPS = types.Array(types.int16, 2, "C", readonly=True)
_EVIDENCE = types.Array(types.float32, 3, "C", readonly=True)
_MASK = types.Array(types.boolean, 1, "C", readonly=True)
_HAZARDS = types.Array(types.float64, 1, "C", readonly=True)
_STATES = types.Array(types.int16, 2, "C", readonly=True)
_I64_ROW = types.int64[::1]
_I64_TABLE = types.int64[:, ::1]
_F64_ROW = types.float64[::1]


@kernel(overloads=((types.Array(types.float32, 1, "C", readonly=True), _F64_ROW),), inline="always")
def _site_terms(likelihood, terms):
    """Robust log terms of the seven pair classes at one informative objective site."""
    p0, p1, p2 = np.float64(likelihood[0]), np.float64(likelihood[1]), np.float64(likelihood[2])
    for code in range(7):
        terms[code] = robust_log_likelihood(predictive_likelihood(p0, p1, p2, code))


@kernel(overloads=((_HAPS, _EVIDENCE, _MASK, _HAZARDS),), parallel=True, nogil=True, cache=True)
def paint(haps, evidence, kept, hazards):
    """int16 (S, L): the unordered founder-pair state (objective.unordered_pairs order) of every sample's maximum
    path under the refinement objective.

    haps: int16 (K, L) coded alleles of the founder paths (component_workspace.coded_leaf gathered along the
    paths); evidence: float32 (S, L, 3) the component's centred scoring view; kept: bool (L) the objective's
    sites; hazards: float64 (L) reset hazards (component_workspace.map_hazards). Site terms: the robust log of the
    pair class's centred likelihood at the sample's informative objective sites; a homologue that changes founder
    pays c = log(1 - rho (1 - 1/K)) - log(rho / K), rho from the hazard summed since the sample's previous
    informative site. Ties: stay, then one homologue, then both; the first maximiser in pair order. A site without
    evidence takes the state of the previous informative site (leading ones the first); -1 for a sample without any.
    Parallel over samples; a sample's result does not depend on the team.
    """
    founders, sites = haps.shape
    samples = evidence.shape[0]
    pairs = founders * (founders + 1) // 2
    first, second = unordered_pairs(founders)
    states = np.full((samples, sites), -1, np.int16)
    for s in prange(samples):
        informative = np.zeros(sites, np.bool_)
        count = 0
        for f in range(sites):
            if informative_at(evidence, kept, s, f):
                informative[f] = True
                count += 1
        if count == 0:
            continue
        back = np.empty((count, pairs), np.int16)
        score = np.zeros(pairs)
        new = np.empty(pairs)
        best_of = np.empty(founders)
        arg_of = np.empty(founders, np.int64)
        e = np.empty(7)
        index = 0
        mass = 0.0
        started = False
        for f in range(sites):
            if started:
                mass += hazards[f]
            if not informative[f]:
                continue
            _site_terms(evidence[s, f], e)
            if not started:
                for z in range(pairs):
                    score[z] = e[pair_code7(haps[first[z], f], haps[second[z], f])]
                    back[index, z] = z
                started = True
            else:
                rho = -np.expm1(-mass)
                if rho <= 0.0:
                    c = np.inf
                elif rho >= 1.0:
                    c = 0.0
                else:
                    c = np.log1p(-rho * (1.0 - 1.0 / founders)) - np.log(rho) + np.log(float(founders))
                for a in range(founders):
                    best_of[a] = -np.inf
                    arg_of[a] = -1
                overall = -np.inf
                overall_arg = -1
                for z in range(pairs):
                    value = score[z]
                    if value > best_of[first[z]]:
                        best_of[first[z]] = value
                        arg_of[first[z]] = z
                    if value > best_of[second[z]]:
                        best_of[second[z]] = value
                        arg_of[second[z]] = z
                    if value > overall:
                        overall = value
                        overall_arg = z
                for z in range(pairs):
                    value = score[z]
                    source = z
                    a, b = first[z], second[z]
                    one = best_of[a] - c
                    one_source = arg_of[a]
                    if best_of[b] - c > one or (best_of[b] - c == one and arg_of[b] < one_source):
                        one = best_of[b] - c
                        one_source = arg_of[b]
                    if one > value:
                        value = one
                        source = one_source
                    if overall - 2.0 * c > value:
                        value = overall - 2.0 * c
                        source = overall_arg
                    new[z] = value + e[pair_code7(haps[a, f], haps[b, f])]
                    back[index, z] = source
                for z in range(pairs):
                    score[z] = new[z]
            mass = 0.0
            index += 1
        state = 0
        for z in range(1, pairs):
            if score[z] > score[state]:
                state = z
        index = count - 1
        f = sites - 1
        while f >= 0:
            states[s, f] = state
            if informative[f]:
                state = back[index, state]
                index -= 1
            f -= 1
    return states


@kernel(
    overloads=((_F64_ROW, _F64_ROW, _I64_TABLE, _I64_ROW, _I64_ROW, _I64_ROW, _F64_ROW),),
    cache=True, nogil=True,
)
def _price_cut(forward, backward, index, pa, pb, trials, gains):
    """Evaluate max(T + B after swapping rows) minus max(T + B), in O(K^2 + K * len(trials)).

    For J = T + B, cache the top three partners of each row. After excluding a and b as rows and
    as partners, one of those three is the best surviving entry of each remaining row. Scan the
    surviving rows in O(K) unless the global maximiser already avoids a and b. Also consider
    the fixed state (a, b). Only the two homozygotes and the states pairing a or b with a third
    row change under the transposition, so all changed sums take another O(K) per trial.
    """
    founders = len(index)
    joint = forward + backward
    top = np.empty((founders, 3), np.int64)
    base = -np.inf
    best_a, best_b = -1, -1
    for x in range(founders):
        m0, m1, m2 = -np.inf, -np.inf, -np.inf
        y0, y1, y2 = -1, -1, -1
        for y in range(founders):
            value = joint[index[x, y]]
            if value > m0:
                m0, m1, m2 = value, m0, m1
                y0, y1, y2 = y, y0, y1
            elif value > m1:
                m1, m2 = value, m1
                y1, y2 = y, y1
            elif value > m2:
                m2, y2 = value, y
        top[x, 0], top[x, 1], top[x, 2] = y0, y1, y2
        if m0 > base:
            base, best_a, best_b = m0, x, y0

    for i in range(len(trials)):
        a, b = pa[trials[i]], pb[trials[i]]
        if best_a != a and best_a != b and best_b != a and best_b != b:
            best = base
        else:
            best = joint[index[a, b]]
            for x in range(founders):
                if x == a or x == b:
                    continue
                for rank in range(3):
                    y = top[x, rank]
                    if y != a and y != b:
                        best = max(best, joint[index[x, y]])
                        break
        aa, bb = index[a, a], index[b, b]
        best = max(best, forward[aa] + backward[bb], forward[bb] + backward[aa])
        for x in range(founders):
            if x != a and x != b:
                ax, bx = index[a, x], index[b, x]
                best = max(best, forward[ax] + backward[bx], forward[bx] + backward[ax])
        gains[i] = best - base


@kernel(
    overloads=((
        types.int8[:, ::1], _EVIDENCE, _MASK, _HAZARDS, _I64_ROW, _I64_ROW, _I64_ROW, _I64_TABLE,
        _I64_ROW, _I64_ROW, _F64_ROW, _F64_ROW, types.int64, types.int64,
    ),),
    parallel=True, nogil=True, cache=True,
)
def _price_sample_batch(dosages, evidence, kept, hazards, cuts, offsets, trials, index, pa, pb,
                        total, strongest, start, stop):
    """One backward and one forward pass per sample. Each cut uses its first informative site to the right."""
    sites, states = dosages.shape
    founders = len(index)
    per_sample = np.zeros((stop - start, len(trials)))
    for s in prange(stop - start):
        sample = start + np.int64(s)
        active = np.empty(sites, np.int64)
        cost = np.empty(sites)
        count = 0
        mass = 0.0
        for site in range(sites):
            mass += hazards[site]
            if informative_at(evidence, kept, sample, site):
                active[count] = site
                cost[count] = gap_cost(mass, float(founders)) if count else np.inf
                count += 1
                mass = 0.0
        if count < 2:
            continue
        lo = np.searchsorted(cuts, active[0], side="right")
        hi = np.searchsorted(cuts, active[count - 1], side="right")
        if lo == hi:
            continue

        backward = np.empty((hi - lo, states))
        row = np.zeros(states)
        maxima = np.empty(founders)
        terms = np.empty(7)
        cut = hi - 1
        for i in range(count - 1, 0, -1):
            site = active[i]
            _site_terms(evidence[sample, site], terms)
            for q in range(states):
                row[q] += terms[dosages[site, q]]
            while cut >= lo and cuts[cut] > active[i - 1]:
                backward[cut - lo, :] = row
                cut -= 1
            if cut < lo:
                break
            transition(row, cost[i], maxima)

        row[:] = 0.0
        cut = lo
        for i in range(count):
            site = active[i]
            transition(row, cost[i], maxima)
            while cut < hi and cuts[cut] <= site:
                left, right = offsets[cut], offsets[cut + 1]
                _price_cut(row, backward[cut - lo], index, pa, pb, trials[left:right], per_sample[s, left:right])
                cut += 1
            if cut == hi:
                break
            _site_terms(evidence[sample, site], terms)
            for q in range(states):
                row[q] += terms[dosages[site, q]]

    # Each cell is independent. Accumulate batches and samples within each batch in sample order.
    for cut in prange(len(cuts)):
        for s in range(stop - start):
            for trial in range(offsets[cut], offsets[cut + 1]):
                gain = per_sample[s, trial]
                total[trial] += gain
                strongest[trial] = max(strongest[trial], gain)


def offers_site_exchange(founders: int, objective_sites: int) -> bool:
    """Whether a component has at least two founders and at least one interior objective-site cut."""
    return int(founders) >= 2 and int(objective_sites) >= 2


def site_exchange_coarse_grid(
    kept: np.ndarray,
    hazards: np.ndarray,
    *,
    max_coarse_morgans: float = SITE_EXCHANGE_MAX_COARSE_MORGANS,
    max_coarse_sites: int = SITE_EXCHANGE_MAX_COARSE_SITES,
    reset_rate: float = DEFAULT_RESET_RATE,
) -> np.ndarray:
    """Symmetric Morgan-capped coarse cut indices in objective-site coordinates {1, ..., M - 1} (H10).

    Marches symmetrically inward from both ends of the objective sites so that every gap between
    consecutive coarse cuts (and at both tails) spans at most ``max_coarse_morgans`` (0.025 cM)
    AND at most ``max_coarse_sites`` (25) objective sites, falling back to single-site resolution
    wherever adjacent objective sites are spaced further apart than ``max_coarse_morgans``.
    Depends only on ``kept`` and ``hazards`` (100% 0/1 REF/ALT invariant and exact chromosome-mirror
    symmetric: ``c in grid <==> (M - c) in grid_reversed``).
    """
    objective = np.flatnonzero(np.asarray(kept, dtype=np.bool_))
    m_sites = len(objective)
    if m_sites < 2:
        return np.empty(0, dtype=np.int64)
    max_sites = max(1, int(max_coarse_sites))
    max_morgans = float(max_coarse_morgans)
    rate = float(reset_rate)
    haz = np.asarray(hazards, dtype=np.float64)
    sub = haz[int(objective[0]) + 1 : int(objective[-1]) + 1]
    rel_starts = objective[:-1] - objective[0]
    edge_hazard = np.add.reduceat(sub, rel_starts)
    edge_m = np.maximum(0.0, edge_hazard / rate) if rate > 0.0 else np.zeros(m_sites - 1, dtype=np.float64)

    # Local Morgan step between adjacent cut midpoints: step_m[c] is the distance from cut c - 1 to cut c
    # (with cut 0 at objective[0] and cut M at objective[M - 1]). Exact reversal of edge_m reverses step_m[1:].
    step_m = np.zeros(m_sites + 1, dtype=np.float64)
    step_m[1] = 0.5 * edge_m[0]
    if m_sites > 2:
        step_m[2:m_sites] = 0.5 * (edge_m[:-1] + edge_m[1:])
    step_m[m_sites] = 0.5 * edge_m[-1]
    steps = step_m.tolist()
    tol_m = max_morgans * (1.0 + _COARSE_SNAP_REL)

    left = 0
    right = m_sites
    left_cuts: list[int] = []
    right_cuts: list[int] = []
    while right - left > 1:
        if right - left <= max_sites and sum(steps[left + 1 : right + 1]) <= tol_m:
            break
        hi_r = min(right - 1, left + max_sites)
        acc = steps[left + 1]
        next_left = left + 1
        for v in range(left + 2, hi_r + 1):
            nxt = acc + steps[v]
            if nxt > tol_m:
                break
            acc = nxt
            next_left = v

        lo_l = max(left + 1, right - max_sites)
        acc = steps[right]
        next_right = right - 1
        for w in range(right - 2, lo_l - 1, -1):
            nxt = acc + steps[w + 1]
            if nxt > tol_m:
                break
            acc = nxt
            next_right = w

        if next_left < next_right:
            left_cuts.append(next_left)
            right_cuts.append(next_right)
            left, right = next_left, next_right
        elif next_left == next_right:
            left_cuts.append(next_left)
            break
        else:
            # Every cut in [next_right, next_left] satisfies both caps on both sides; keep the exact center cut(s).
            mid = (next_right + next_left) // 2
            left_cuts.append(mid)
            if (next_right + next_left) % 2 == 1:
                left_cuts.append(mid + 1)
            break

    if not left_cuts and not right_cuts:
        mid = m_sites // 2
        left_cuts.append(mid)
        if m_sites % 2 == 1 and mid + 1 < m_sites:
            left_cuts.append(mid + 1)
    return np.asarray([*left_cuts, *reversed(right_cuts)], dtype=np.int64)


def _pricing_chunk_cuts(founders: int, samples: int) -> int:
    """Max cuts in a pricing chunk. At K=30, L=330,000 and 76 active threads, unchunked
    backward messages could reach 86.9 GiB. At most 3,797 cuts now use at most 1 GiB in total.

    Allow 128 bytes per possible (cut, pair) for refinement requests, scores and temporary
    arrays, including the per-cut counts and offsets. This also bounds one sample's gain row.
    """
    workers = max(1, min(samples, get_num_threads()))
    states = founders * (founders + 1) // 2
    pairs = founders * (founders - 1) // 2
    return max(1, _SITE_PRICE_CHUNK_BYTES // max(8 * states * workers, 128 * pairs))


def _pricing_dosages(haps):
    first, second = unordered_pairs(len(haps))
    return pair_dosages(frozen(haps, np.int16), first, second, 0, haps.shape[1])


def _price_requests(dosages, founders, evidence, kept, hazards, cuts, offsets, trials):
    """Score a bounded chunk of requests in cut order, with lexicographic pair indices per cut."""
    total = np.zeros(len(trials))
    if not len(trials) or not len(evidence):
        return total, total.copy()
    strongest = np.full(len(trials), -np.inf)
    evidence, kept, hazards = frozen(evidence, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    index = pair_index(founders)
    pa, pb = exchange_pairs(founders)
    batch = max(1, _SITE_GAIN_BATCH_BYTES // (8 * len(trials)))
    for start in range(0, len(evidence), batch):
        _price_sample_batch(
            dosages, evidence, kept, hazards, cuts, offsets, trials, index, pa, pb, total, strongest,
            start, min(start + batch, len(evidence)),
        )
    return total, strongest


def site_exchange_prices(haps, evidence, kept, hazards, stride=None, *, cuts=None, reset_rate: float = DEFAULT_RESET_RATE):
    """Cohort and strongest-sample max-path gains for the lexicographic row pairs at coarse cuts.

    When ``cuts`` (1D objective-site indices in {1, ..., M - 1}) is given, prices ``objective[cuts]``
    and returns arrays of shape ``(len(cuts), pairs)``. When ``stride`` is given (``cuts is None``),
    prices ``objective[::stride]`` with row 0 unused (zeros), preserving uniform-stride callers.
    When both are None, prices ``site_exchange_coarse_grid(kept, hazards, reset_rate=reset_rate)``.

    The inputs have the same meaning as in paint. With Q chunks, work per sample is
    O(Q L K^2 + G K^3). Each chunk takes one backward and one forward pass per sample,
    with the same recurrence at every cut. Chunking and gain batches preserve sample addition order.
    At K=30, L=330,000 and 76 threads an unchunked refinement call could use 86.9 GiB of backward
    messages. The joint limit is now 1 GiB (see _pricing_chunk_cuts).
    """
    founders = len(haps)
    pairs = founders * (founders - 1) // 2
    objective = np.flatnonzero(kept)
    if cuts is None and stride is not None:
        grid = objective[:: int(stride)]
        result = np.zeros((len(grid), pairs))
        top = np.zeros_like(result)
        if len(grid) <= 1 or not pairs:
            return result, top
        dosages = _pricing_dosages(haps)
        chunk = _pricing_chunk_cuts(founders, len(evidence))
        pair_numbers = np.arange(pairs, dtype=np.int64)
        for lo in range(1, len(grid), chunk):
            hi = min(lo + chunk, len(grid))
            total, strongest = _price_requests(
                dosages, founders, evidence, kept, hazards, np.ascontiguousarray(grid[lo:hi]),
                np.arange(hi - lo + 1, dtype=np.int64) * pairs, np.tile(pair_numbers, hi - lo),
            )
            result[lo:hi] = total.reshape(hi - lo, pairs)
            top[lo:hi] = strongest.reshape(hi - lo, pairs)
        return result, top

    grid_obj = (
        site_exchange_coarse_grid(kept, hazards, reset_rate=reset_rate)
        if cuts is None
        else np.asarray(cuts, dtype=np.int64)
    )
    result = np.zeros((len(grid_obj), pairs))
    top = np.zeros_like(result)
    if not len(grid_obj) or not pairs:
        return result, top
    physical = np.ascontiguousarray(objective[grid_obj], dtype=np.int64)
    dosages = _pricing_dosages(haps)
    chunk = _pricing_chunk_cuts(founders, len(evidence))
    pair_numbers = np.arange(pairs, dtype=np.int64)
    for lo in range(0, len(physical), chunk):
        hi = min(lo + chunk, len(physical))
        total, strongest = _price_requests(
            dosages, founders, evidence, kept, hazards, physical[lo:hi],
            np.arange(hi - lo + 1, dtype=np.int64) * pairs, np.tile(pair_numbers, hi - lo),
        )
        result[lo:hi] = total.reshape(hi - lo, pairs)
        top[lo:hi] = strongest.reshape(hi - lo, pairs)
    return result, top


@kernel(overloads=((_STATES, types.int64, types.int64),), parallel=True, nogil=True, cache=True)
def locked_partners(states, founders, chunks):
    """int16 (K, L): the founder u that row v is locked to at each site (every sample using v is in {u, v},
    u != v); -1 where v is unused, used with several partners, or used twice by one sample.

    states: paint's result; chunks: the number of site ranges worked in parallel (sites are independent, so the
    result does not depend on it)."""
    samples, sites = states.shape
    first, second = unordered_pairs(founders)
    partner = np.full((founders, sites), -1, np.int16)
    for chunk in prange(chunks):
        users = np.zeros(founders, np.int64)
        for f in range(sites * chunk // chunks, sites * (chunk + 1) // chunks):
            for v in range(founders):
                users[v] = 0
            for s in range(samples):
                z = states[s, f]
                if z < 0:
                    continue
                a, b = first[z], second[z]
                users[a] += 1
                if users[a] == 1:
                    partner[a, f] = b
                elif partner[a, f] != b:
                    partner[a, f] = -2
                if a != b:
                    users[b] += 1
                    if users[b] == 1:
                        partner[b, f] = a
                    elif partner[b, f] != a:
                        partner[b, f] = -2
            for v in range(founders):
                if partner[v, f] == v or partner[v, f] == -2:
                    partner[v, f] = -1
    return partner


def pair_tables(founders: int) -> tuple[np.ndarray, np.ndarray]:
    """first[q], second[q] of the unordered pairs, in the objective's order."""
    upper = np.triu_indices(int(founders))
    return upper[0].astype(np.int64), upper[1].astype(np.int64)


def _run_anchors(states: np.ndarray, v: int, inside: int, outside: int, first, second) -> set[int]:
    """Founders that a sample using v at site ``inside`` pairs with v at site ``outside`` (an empty set off the
    component)."""
    if outside < 0 or outside >= states.shape[1]:
        return set()
    at_end = states[:, inside]
    users = (at_end >= 0) & ((first[at_end] == v) | (second[at_end] == v))
    beyond = states[users, outside]
    beyond = beyond[beyond >= 0]
    a, b = first[beyond], second[beyond]
    return set(np.where(a == v, b, a)[(a == v) | (b == v)].tolist())


def _extended_bounds(
    states: np.ndarray, v: int, u: int, carriers: np.ndarray, left: int, right: int, first, second
) -> tuple[int, int]:
    """[start, stop): the maximal site interval containing the strict run [left, right) on which some carrier uses v
    and every carrier that uses v is in the state {u, v}. Only the carriers' states are read. Each side is scanned
    outward in windows that double from the run's length; the result does not depend on the windows."""
    sites = states.shape[1]

    def holds(lo: int, hi: int) -> np.ndarray:
        block = states[carriers, lo:hi]
        using = (block >= 0) & ((first[block] == v) | (second[block] == v))
        partner = np.where(first[block] == v, second[block], first[block])
        return using.any(axis=0) & ~(using & (partner != u)).any(axis=0)

    stop, site, width = sites, right, max(1, right - left)
    while site < sites:
        hi = min(sites, site + width)
        failed = np.flatnonzero(~holds(site, hi))
        if len(failed):
            stop = site + int(failed[0])
            break
        site, width = hi, 2 * width
    start, site, width = 0, left, max(1, right - left)
    while site > 0:
        lo = max(0, site - width)
        failed = np.flatnonzero(~holds(lo, site))
        if len(failed):
            start = lo + int(failed[-1]) + 1
            break
        site, width = lo, 2 * width
    return start, stop


def candidates(states: np.ndarray, partner: np.ndarray) -> list[dict[str, Any]]:
    """Locked runs with an anchor, strict and extended: dicts v, u, w, start, stop (component sites, half-open),
    carriers (sample rows), extended (bool).

    states: paint's int16 (S, L); partner: locked_partners' int16 (K, L). A strict run is a maximal run of sites
    where partner[v] = u >= 0; its carriers are every sample whose path uses v at some site of it. Its extended run
    is the maximal interval containing it on which some carrier uses v and every carrier using v is in the state
    {u, v} (samples outside the carriers are not read); it is offered, with the same carriers, when it is longer
    than the strict run. One candidate per distinct anchor w: a founder (not u, not v) that a sample using v at an
    end of the run pairs with v at the neighbouring site outside it; an extended run also keeps its strict run's
    anchors. A candidate equal to an earlier one on (v, u, w, start, stop) is dropped. Painted states only, no
    allele. Order: v, start, stop, w ascending."""
    founders, sites = partner.shape
    first, second = pair_tables(founders)
    found = []
    offered: set[tuple[int, int, int, int, int]] = set()
    for v in range(founders):
        row = partner[v]
        bounds = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, sites]
        for left, right in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            u = int(row[left])
            if u < 0:
                continue
            block = states[:, left:right]
            uses = ((block >= 0) & ((first[block] == v) | (second[block] == v))).any(axis=1)
            carriers = [int(s) for s in np.flatnonzero(uses)]
            anchors = _run_anchors(states, v, left, left - 1, first, second)
            anchors |= _run_anchors(states, v, right - 1, right, first, second)
            for w in sorted(anchors - {u, v}):
                offered.add((v, u, int(w), int(left), int(right)))
                found.append(dict(v=v, u=u, w=int(w), start=int(left), stop=int(right), carriers=carriers,
                                  extended=False))
            start, stop = _extended_bounds(states, v, u, np.asarray(carriers, np.intp), left, right, first, second)
            if (start, stop) == (left, right):
                continue
            anchors |= _run_anchors(states, v, start, start - 1, first, second)
            anchors |= _run_anchors(states, v, stop - 1, stop, first, second)
            for w in sorted(anchors - {u, v}):
                key = (v, u, int(w), int(start), int(stop))
                if key in offered:
                    continue
                offered.add(key)
                found.append(dict(v=v, u=u, w=int(w), start=int(start), stop=int(stop), carriers=carriers,
                                  extended=True))
    found.sort(key=lambda candidate: (candidate["v"], candidate["start"], candidate["stop"], candidate["w"]))
    return found


def exchange_row(v: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """int8: X = v where u = v, else 1 - w; uncalled (-1) where a needed call is missing (v and u always, w where
    u != v). Arguments are alleles 0/1, any negative value meaning uncalled."""
    v, u, w = np.asarray(v), np.asarray(u), np.asarray(w)
    result = np.full(v.shape, -1, np.int8)
    same = (u >= 0) & (v >= 0) & (u == v)
    result[same] = v[same]
    different = (u >= 0) & (v >= 0) & (u != v) & (w >= 0)
    result[different] = 1 - w[different]
    return result


def is_copy(x: np.ndarray, haps: np.ndarray, sites: np.ndarray) -> bool:
    """The copy predicate: True when SOME founder row has no called disagreement with x on the run.

    x: int (l) the exchange row on the run; haps: int (K, l) the founder rows' alleles there (negative = uncalled),
    row v included; sites: bool (l) the run's objective sites. An uncalled allele on either side agrees with
    anything, so missing calls never make x new, and a row that only erases calls of v is a copy of v."""
    x, haps = np.asarray(x), np.asarray(haps)
    both = np.asarray(sites, np.bool_)[None, :] & (haps >= 0) & (x[None, :] >= 0)
    return bool(np.any(~np.any(both & (haps != x[None, :]), axis=1)))


def with_exchange_row(
    panel: PreparedPanel, source: int, start: int, stop: int, alleles: np.ndarray, released: np.ndarray
) -> PreparedPanel:
    """The prepared panel with one exchange row appended.

    The new row is the block's row ``source`` on every field, except on the block-local sites [start, stop) of the
    run. There its inference is ``alleles``, the exchange row built from what assembly reads of the three rows, and
    its released calls are ``released``, the same rule applied to the three rows' released calls (both int8, -1
    uncalled): an allele that local selection withheld from one of the rows is withheld from the exchange row too,
    whatever assembly read there, so the stages after assembly and the published panel hold released alleles only.
    The ALT probability is the read allele (0.5 where uncalled) and no supporter is recorded. Inside the run a call
    at a site outside the objective that belonged to the source row's content is not carried over."""
    alleles, released = np.asarray(alleles, np.int8), np.asarray(released, np.int8)
    if (
        alleles.shape != (stop - start,) or released.shape != alleles.shape
        or not 0 <= start < stop <= panel.sites or not 0 <= source < panel.rows
    ):
        raise ValueError("exchange row needs a source row and the read and released alleles of its site range")
    if panel.rows + 1 > LEAF_ROW_CAPACITY:
        raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")

    def extended(name: str, inside: np.ndarray) -> np.ndarray:
        field = np.asarray(getattr(panel, name))
        row = field[source].copy()
        row[start:stop] = inside
        return np.vstack([field, row[None, :]])

    return replace(
        panel,
        released=extended("released", released),
        inference=extended("inference", alleles),
        alt_probability=extended("alt_probability", np.where(alleles >= 0, alleles, 0.5).astype(np.float64)),
        support=extended("support", np.zeros(stop - start)),
    )


def extended_identity(
    identity: np.ndarray | None, rows: int, sites: int, source: int, start: int, stop: int
) -> np.ndarray:
    """int16 (rows + 1, sites): a block's latent identities with one exchange row appended.

    identity[r, t] is the row whose unknown allele an uncalled cell (r, t) shares (None: every row its own). The
    appended row shares the source row's outside [start, stop) and has its own inside."""
    if identity is None:
        identity = np.repeat(np.arange(rows, dtype=np.int16)[:, None], sites, axis=1)
    row = np.asarray(identity)[source].copy()
    row[start:stop] = rows
    return np.vstack([identity, row[None, :]])


def with_splice_row(panel: PreparedPanel, source: int, donor: int, start: int, stop: int) -> PreparedPanel:
    """Append a prepared row copying donor on [start, stop) and source elsewhere in every published field."""
    if not 0 <= start < stop <= panel.sites or not (0 <= source < panel.rows and 0 <= donor < panel.rows):
        raise ValueError("splice row needs source and donor rows and a block-local site range")
    if panel.rows + 1 > LEAF_ROW_CAPACITY:
        raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")

    def extended(field: np.ndarray) -> np.ndarray:
        row = field[source].copy()
        row[start:stop] = field[donor, start:stop]
        return np.vstack([field, row[None, :]])

    return replace(
        panel,
        released=extended(panel.released),
        inference=extended(panel.inference),
        alt_probability=extended(panel.alt_probability),
        support=extended(panel.support),
    )


def spliced_identity(
    identity: np.ndarray | None, rows: int, sites: int, source: int, donor: int, start: int, stop: int
) -> np.ndarray:
    """Append the latent owner IDs from donor on [start, stop) and source elsewhere."""
    if identity is None:
        identity = np.repeat(np.arange(rows, dtype=np.int16)[:, None], sites, axis=1)
    row = identity[source].copy()
    row[start:stop] = identity[donor, start:stop]
    return np.vstack([identity, row[None, :]])


def coded_alleles(
    panels: Sequence[PreparedPanel], rows: np.ndarray, latent: Sequence[np.ndarray | None]
) -> np.ndarray:
    """int16 (K, L), read-only: the founder paths' coded alleles (coded_leaf of every block, gathered)."""
    parts = [coded_leaf(panel, latent[block])[rows[:, block]] for block, panel in enumerate(panels)]
    return frozen(np.concatenate(parts, axis=1), np.int16)


def released_alleles(panels: Sequence[PreparedPanel], rows: np.ndarray) -> np.ndarray:
    """int8 (K, L), read-only: the founder paths' released calls at kept sites (-1 where local selection withheld the
    allele and at every not-kept site): what the stages after assembly read of these rows."""
    parts = []
    for block, panel in enumerate(panels):
        part = np.array(np.asarray(panel.released)[rows[:, block]], dtype=np.int8)
        part[:, ~np.asarray(panel.kept, np.bool_)] = -1
        parts.append(part)
    return frozen(np.concatenate(parts, axis=1), np.int8)


def _entries(
    candidate: dict[str, Any], x: np.ndarray, released: np.ndarray, rows: np.ndarray, offsets: np.ndarray
) -> list[tuple]:
    """[(block, source row, block-local start, stop, alleles, released alleles)] of one candidate's exchange row."""
    v, left, right = candidate["v"], candidate["start"], candidate["stop"]
    first_block = int(np.searchsorted(offsets, left, side="right") - 1)
    last_block = int(np.searchsorted(offsets, right - 1, side="right") - 1)
    entries = []
    for block in range(first_block, last_block + 1):
        lo, hi = int(offsets[block]), int(offsets[block + 1])
        start, stop = max(left, lo), min(right, hi)
        entries.append((
            block, int(rows[v, block]), start - lo, stop - lo,
            x[start - left : stop - left], released[start - left : stop - left],
        ))
    return entries


def _batches(trials: list[tuple], panels: Sequence[PreparedPanel], capacity: int) -> list[list[tuple]]:
    """The round's candidates in consecutive batches whose appended rows fit ``capacity`` rows in every block."""
    batches: list[list[tuple]] = []
    current: list[tuple] = []
    load: dict[int, int] = {}
    for trial in trials:
        blocks = [entry[0] for entry in trial[1]]
        if any(panels[block].rows + 1 > capacity for block in blocks):
            raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")
        if current and any(panels[block].rows + load.get(block, 0) + 1 > capacity for block in blocks):
            batches.append(current)
            current, load = [], {}
        current.append(trial)
        for block in blocks:
            load[block] = load.get(block, 0) + 1
    if current:
        batches.append(current)
    return batches


def shared_exchange_support(
    delta: np.ndarray, carriers: Sequence[int], founders: int, sites: int
) -> tuple[float, float, float]:
    """Carrier-backed gain, gain after the strongest carrier is removed, and the conditional edit cost in nats.

    Retain every cohort loss. Only old carriers supply positive evidence about the locked row.
    On the old paint a boundary, its inside direction, v and the rank of w given v,u identify a trial up to the
    choice between a strict run and its extension, which the cost does not count (at most log 2 nats more).
    """
    carrier_gain = delta[np.asarray(carriers, np.intp)]
    supported = float(np.minimum(delta, 0.0).sum() + np.maximum(carrier_gain, 0.0).sum())
    residual = supported - max(0.0, float(carrier_gain.max()))
    description = math.log(2 * (sites - 1) * founders * (founders - 2))
    return supported, residual, description


def exchange_pass(
    rows: np.ndarray,
    panels: Sequence[PreparedPanel],
    latent: Sequence[np.ndarray | None],
    evidence: np.ndarray,
    kept: np.ndarray,
    hazards: np.ndarray,
    build: Callable[[Sequence[PreparedPanel], Sequence[np.ndarray | None]], Any],
    team: Any,
    *,
    row_capacity: int = LEAF_ROW_CAPACITY,
) -> tuple[np.ndarray, list[PreparedPanel], list[np.ndarray | None], list[tuple], dict[str, Any]]:
    """Commit exchange rows one at a time until no candidate passes.

    rows: int64 (K, B) the founder paths; panels: the component's prepared panels (earlier exchange rows included);
    latent: their latent identities (None for a block without exchange rows); evidence: float32 (S, L, 3) the
    centred scoring view; kept: bool (L) the objective's sites (ComponentWorkspace.kept; exchange rows never change
    it); hazards: float64 (L); build(panels, latent) -> the refinement engine that scores a panel exactly;
    team: the caller's thread team (engine.per_sample's budget; team.threads() chunks the locked-run scan).

    Returns (rows, panels, latent, entries, report). entries: the appended rows in commitment order
    [(block, source row, start, stop, -1, alleles, released alleles)] (alleles: the row as assembly reads it;
    released alleles: the same rule on the three rows' released calls, with_exchange_row). report: rounds (candidates, copies, scored, passing, F of the
    round's panel), accepted (v, u, w, sites, carriers, extended, per-sample gains, F before and after),
    F_committed (the expected exact score of the returned panel; None without a commitment).
    """
    rows = np.ascontiguousarray(rows, np.int64).copy()
    panels, latent = list(panels), list(latent)
    founders = rows.shape[0]
    report: dict[str, Any] = dict(rounds=[], accepted=[], F_committed=None)
    entries_out: list[tuple] = []
    if founders < 3 or rows.shape[1] < 1:  # no third row to anchor on
        return rows, panels, latent, entries_out, report
    offsets = np.concatenate([[0], np.cumsum([panel.sites for panel in panels])]).astype(np.int64)
    positions = np.concatenate([np.asarray(panel.positions) for panel in panels])
    evidence, kept, hazards = frozen(evidence, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    committed: float | None = None
    while True:
        haps = coded_alleles(panels, rows, latent)
        calls = released_alleles(panels, rows)
        states = paint(haps, evidence, kept, hazards)
        partner = locked_partners(frozen(states, np.int16), founders, max(1, int(team.threads())))
        found = candidates(states, partner)
        record: dict[str, Any] = dict(candidates=len(found), copies=0, scored=0, passing=0, F=None)
        report["rounds"].append(record)
        trials = []
        for candidate in found:
            left, right = candidate["start"], candidate["stop"]
            sites = np.asarray(kept[left:right])
            run = np.where(haps[:, left:right] >= 0, haps[:, left:right], -1).astype(np.int8)
            v, u, w = (run[candidate[name]] for name in ("v", "u", "w"))
            x = np.where(sites, exchange_row(v, u, w), v).astype(np.int8)
            # the row's released calls: the same rule on the released calls of the three rows (not on the reading)
            v_released, u_released, w_released = (calls[candidate[name], left:right] for name in ("v", "u", "w"))
            x_released = np.where(sites, exchange_row(v_released, u_released, w_released), v_released).astype(np.int8)
            if is_copy(x, run, sites):
                record["copies"] += 1
                continue
            called = sites & (v >= 0) & (u >= 0) & (w >= 0)
            candidate.update(
                changed_sites=int((x != v).sum()),
                dose_off_sites=int((called & (v == u) & (w != v)).sum()),
                start_bp=int(positions[left]),
                stop_bp=int(positions[right - 1]),
            )
            trials.append((candidate, _entries(candidate, x, x_released, rows, offsets)))
        if not trials:
            break
        best = None
        for batch in _batches(trials, panels, row_capacity):
            trial_panels, trial_latent, paths = list(panels), list(latent), []
            for candidate, entries in batch:
                path = rows.copy()
                for block, source, start, stop, alleles, released in entries:
                    panel = trial_panels[block]
                    trial_latent[block] = extended_identity(
                        trial_latent[block], panel.rows, panel.sites, source, start, stop
                    )
                    trial_panels[block] = with_exchange_row(panel, source, start, stop, alleles, released)
                    path[candidate["v"], block] = panel.rows
                paths.append(path)
            engine = build(trial_panels, trial_latent)
            base = np.asarray(engine.per_sample(rows, team), np.float64)
            current = float(base.sum())
            if record["F"] is None:
                record["F"] = current
                if committed is not None:
                    # The committed panel on this round's engine: equal to its commitment up to summation order.
                    report["accepted"][-1]["F_recheck"] = current
                    if current < committed - floor:
                        raise InvariantError("an exchange commitment lowered the exact objective")
            for (candidate, entries), path in zip(batch, paths, strict=True):
                delta = np.asarray(engine.per_sample(path, team), np.float64) - base
                gain = float(delta.sum())
                without_top = float(delta.sum() - delta.max())
                candidate.update(gain=gain, gain_without_top=without_top, F_before=current, F_after=current + gain)
                record["scored"] += 1
                if gain > floor and without_top > floor:
                    backed, residual, description = shared_exchange_support(
                        delta, candidate["carriers"], founders, haps.shape[1]
                    )
                    if backed - description <= floor or residual <= floor:
                        continue
                    candidate.update(carrier_backed_gain=backed, carrier_residual=residual,
                                     edit_code_nats=description, component_sites=int(haps.shape[1]))
                    record["passing"] += 1
                    key = (-gain, candidate["v"], candidate["start"], candidate["stop"], candidate["w"])
                    if best is None or key < best[0]:
                        changes = [[int(s), float(delta[s])] for s in np.flatnonzero(delta != 0.0)]
                        best = (key, candidate, entries, changes)
        if best is None:
            break
        _, candidate, entries, changes = best
        for block, source, start, stop, alleles, released in entries:
            panel = panels[block]
            latent[block] = extended_identity(latent[block], panel.rows, panel.sites, source, start, stop)
            panels[block] = with_exchange_row(panel, source, start, stop, alleles, released)
            rows[candidate["v"], block] = panel.rows
            entries_out.append(
                (block, source, start, stop, -1, np.asarray(alleles, np.int8), np.asarray(released, np.int8))
            )
        committed = float(candidate["F_after"])
        report["accepted"].append(
            dict(candidate, sample_gains=changes, rows=len(entries), round=len(report["rounds"]) - 1)
        )
    report["F_committed"] = committed
    return rows, panels, latent, entries_out, report


def _refine_site_groups(
    haps, evidence, kept, hazards, objective, allowed, runs, centres, brackets_lo, brackets_hi, pair_numbers
):
    """Price the union of each group's exact coarse-grid bracket [prev_coarse, next_coarse] in bounded chunks."""
    founders = len(haps)
    pairs = founders * (founders - 1) // 2
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    chunk = _pricing_chunk_cuts(founders, len(evidence))
    dosages = _pricing_dosages(haps)
    best_gain = np.full(len(centres), -np.inf)
    best_deletion = np.empty(len(centres))
    best_cut = np.empty(len(centres), np.int64)

    span_start = max(1, int(brackets_lo.min()))
    span_stop = min(len(objective), int(brackets_hi.max()) + 1)
    for lo in range(span_start, span_stop, chunk):
        hi = min(lo + chunk, span_stop)
        active = np.flatnonzero((brackets_lo < hi) & (brackets_hi >= lo))
        if not len(active):
            continue
        requested = np.zeros((hi - lo, pairs), dtype=bool)
        group_cuts = []
        for g in active:
            a = max(lo, int(brackets_lo[g]))
            b = min(hi, int(brackets_hi[g]) + 1)
            rel = np.arange(a, b, dtype=np.int64)
            inside = allowed[rel] & (runs[rel] == runs[centres[g]])
            valid = rel[inside]
            if len(valid):
                rel_idx = valid - lo
                p = int(pair_numbers[g])
                requested[rel_idx, p] = True
                group_cuts.append((int(g), rel_idx, p))
        counts = np.count_nonzero(requested, axis=1)
        cuts = objective[lo:hi][counts > 0]
        if not len(cuts):
            continue
        offsets = np.r_[0, np.cumsum(counts[counts > 0], dtype=np.int64)]
        total, strongest = _price_requests(
            dosages, founders, evidence, kept, hazards, cuts, offsets, np.flatnonzero(requested) % pairs,
        )
        deletion = total - strongest
        gain_grid = np.full(requested.shape, -np.inf)
        gain_grid[requested] = np.where((total > floor) & (deletion > floor), total, -np.inf)
        deletion_grid = np.empty(requested.shape)
        deletion_grid[requested] = deletion
        for g, rel_idx, p in group_cuts:
            gains = gain_grid[rel_idx, p]
            # Chunks and rel_idx visit each group's sites in ascending order; strict '>' preserves earliest tie.
            pos = int(np.argmax(gains))
            val = float(gains[pos])
            if val > best_gain[g]:
                best_gain[g] = val
                best_deletion[g] = float(deletion_grid[rel_idx[pos], p])
                best_cut[g] = int(rel_idx[pos] + lo)

    pa, pb = exchange_pairs(founders)
    return nsmallest(
        2 * founders,
        (
            (int(pa[pair]), int(pb[pair]), int(objective[best_cut[group]]),
             float(best_gain[group]), float(best_deletion[group]))
            for group in np.flatnonzero(best_gain > floor)
            for pair in (pair_numbers[group],)
        ),
        key=lambda item: (-item[3], item[0], item[1], item[2]),
    )


def _priced_site_candidates(
    haps, evidence, kept, hazards, family_allowed, capacity_allowed, *, reset_rate: float = DEFAULT_RESET_RATE
):
    """Shortlist the best refined sites from eligible runs of passing Morgan-capped coarse cuts."""
    objective = np.flatnonzero(kept)
    m_sites = len(objective)
    coarse_obj = site_exchange_coarse_grid(kept, hazards, reset_rate=reset_rate)
    if not len(coarse_obj) or len(haps) < 2:
        return [], 0, 0
    total, strongest = site_exchange_prices(haps, evidence, kept, hazards, cuts=coarse_obj, reset_rate=reset_rate)
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    passing = (total > floor) & (total - strongest > floor)
    family_obj, capacity_obj = family_allowed[objective], capacity_allowed[objective]
    skipped_family = int(np.count_nonzero(passing[~family_obj[coarse_obj]]))
    skipped_capacity = int(np.count_nonzero(passing[~capacity_obj[coarse_obj]]))
    allowed = family_obj & capacity_obj
    passing &= allowed[coarse_obj, None]

    # Run IDs split even at ineligible sites between two passing grid cuts.
    runs = np.cumsum(~allowed)
    separated = np.diff(runs[coarse_obj]) != 0
    pairs = total.shape[1]
    n_coarse = len(coarse_obj)
    # Exact adjacent coarse-grid bracket [prev_coarse, next_coarse] (inclusive) for each coarse cut.
    bracket_lo = np.empty(n_coarse, dtype=np.int64)
    bracket_hi = np.empty(n_coarse, dtype=np.int64)
    bracket_lo[0] = 1
    if n_coarse > 1:
        bracket_lo[1:] = coarse_obj[:-1]
        bracket_hi[:-1] = coarse_obj[1:]
    bracket_hi[-1] = m_sites - 1

    groups_list = []
    for pair in range(pairs):
        good = passing[:, pair]
        starts = np.flatnonzero(good & np.r_[True, separated | ~good[:-1]])
        stops = np.flatnonzero(good & np.r_[separated | ~good[1:], True]) + 1
        for left, right in zip(starts, stops, strict=True):
            peak = int(left + np.argmax(total[left:right, pair]))
            groups_list.append((int(coarse_obj[peak]), int(bracket_lo[peak]), int(bracket_hi[peak]), pair))
    if not groups_list:
        return [], skipped_family, skipped_capacity

    groups_list.sort(key=lambda item: (item[0], item[3]))
    centres = np.asarray([g[0] for g in groups_list], dtype=np.int64)
    lo_bounds = np.asarray([g[1] for g in groups_list], dtype=np.int64)
    hi_bounds = np.asarray([g[2] for g in groups_list], dtype=np.int64)
    pair_numbers = np.asarray([g[3] for g in groups_list], dtype=np.int64)
    del groups_list, total, strongest, passing
    offered = _refine_site_groups(
        haps, evidence, kept, hazards, objective, allowed, runs, centres, lo_bounds, hi_bounds, pair_numbers,
    )
    return offered, skipped_family, skipped_capacity


def _site_trial(rows, panels, latent, a, b, block, site):
    """Exchange two founder paths after a block-local cut, appending two rows for an interior cut."""
    trial_rows, trial_panels, trial_latent = rows.copy(), list(panels), list(latent)
    entries = []
    if site:
        panel = panels[block]
        for founder, other in ((a, b), (b, a)):
            source, donor = int(rows[founder, block]), int(rows[other, block])
            current = trial_panels[block]
            trial_latent[block] = spliced_identity(
                trial_latent[block], current.rows, panel.sites, source, donor, site, panel.sites
            )
            trial_panels[block] = with_splice_row(current, source, donor, site, panel.sites)
            trial_rows[founder, block] = current.rows
            entries.append((block, source, site, panel.sites, donor, None, None))
    suffix = slice(block + bool(site), None)
    trial_rows[[a, b], suffix] = rows[[b, a], suffix]
    return trial_rows, trial_panels, trial_latent, entries


def site_exchange_pass(
    rows: np.ndarray,
    panels: Sequence[PreparedPanel],
    latent: Sequence[np.ndarray | None],
    evidence: np.ndarray,
    kept: np.ndarray,
    hazards: np.ndarray,
    eligible: np.ndarray,
    build: Callable[[Sequence[PreparedPanel], Sequence[np.ndarray | None]], Any],
    team: Any,
    *,
    row_capacity: int = LEAF_ROW_CAPACITY,
    reset_rate: float = DEFAULT_RESET_RATE,
) -> tuple[np.ndarray, list[PreparedPanel], list[np.ndarray | None], list[tuple], dict[str, Any]]:
    """Offer up to 2K priced cuts per round and commit the best supported gain under the exact objective.

    Inputs and return values follow exchange_pass. A splice entry carries the donor row instead of alleles (both
    allele items None): a splice row copies every field of its two rows, the released calls included.
    eligible is a bool mask of component-local sites permitted by release families. Each round counts passing
    coarse cuts that the family or capacity rule excludes.
    """
    rows = np.ascontiguousarray(rows, np.int64)
    panels, latent = list(panels), list(latent)
    founders = len(rows)
    report: dict[str, Any] = dict(rounds=[], accepted=[], F_committed=None)
    entries_out: list[tuple] = []
    if not offers_site_exchange(founders, np.count_nonzero(kept)):
        return rows, panels, latent, entries_out, report
    offsets = np.concatenate([[0], np.cumsum([panel.sites for panel in panels])])
    evidence, kept, hazards = frozen(evidence, np.float32), frozen(kept, np.bool_), frozen(hazards, np.float64)
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    while True:
        haps = coded_alleles(panels, rows, latent)
        capacity_allowed = np.ones(len(kept), dtype=bool)
        for block, panel in enumerate(panels):
            if panel.rows + 2 > row_capacity:
                capacity_allowed[offsets[block] + 1 : offsets[block + 1]] = False
        offered, skipped_family, skipped_capacity = _priced_site_candidates(
            haps, evidence, kept, hazards, eligible, capacity_allowed, reset_rate=reset_rate
        )
        record: dict[str, Any] = dict(
            offered=len(offered), scored=0, passing=0,
            skipped_capacity=skipped_capacity, skipped_family=skipped_family,
            pricing_disagreements=[], F=None,
        )
        report["rounds"].append(record)
        trials = []
        for a, b, site, priced_gain, priced_without_top in offered:
            block = int(np.searchsorted(offsets, site, side="right") - 1)
            local = int(site - offsets[block])
            trials.append((a, b, site, block, local, priced_gain, priced_without_top))

        committed = report["F_committed"]
        if not trials and committed is None:
            break
        engine = build(panels, latent)
        base = np.asarray(engine.per_sample(rows, team), np.float64)
        current = panel_objective(base)
        record["F"] = current
        if committed is not None:
            report["accepted"][-1]["F_recheck"] = current
            if current < committed - floor:
                raise InvariantError("a site exchange commitment lowered the exact objective")

        best = None
        for a, b, site, block, local, priced_gain, priced_without_top in trials:
            trial = _site_trial(rows, panels, latent, a, b, block, local)
            trial_rows, trial_panels, trial_latent, entries = trial
            scorer = build(trial_panels, trial_latent) if entries else engine
            scores = np.asarray(scorer.per_sample(trial_rows, team), np.float64)
            delta = scores - base
            gain = float(delta.sum())
            without_top = gain - float(delta.max())
            if max(abs(priced_gain - gain), abs(priced_without_top - without_top)) > floor:
                record["pricing_disagreements"].append(dict(
                    site=site, rows=[a, b], priced_gain=priced_gain, gain=gain,
                    priced_gain_without_top=priced_without_top, gain_without_top=without_top,
                ))
            record["scored"] += 1
            if gain > floor and without_top > floor:
                record["passing"] += 1
                key = (-gain, a, b, site)
                if best is None or key < best[0]:
                    accepted = dict(
                        site=site, block=block, block_site=local, rows=[a, b],
                        samples=int(np.count_nonzero(delta > floor)), gain=gain,
                        priced_gain=priced_gain, priced_gain_without_top=priced_without_top,
                        gain_without_top=without_top, F_before=current, F_after=panel_objective(scores),
                        round=len(report["rounds"]) - 1,
                    )
                    best = (key, trial, accepted)
        if best is None:
            break
        _, (rows, panels, latent, entries), accepted = best
        entries_out.extend(entries)
        report["accepted"].append(accepted)
        report["F_committed"] = accepted["F_after"]
    return rows, panels, latent, entries_out, report


__all__ = [
    "SITE_EXCHANGE_MAX_COARSE_MORGANS",
    "SITE_EXCHANGE_MAX_COARSE_SITES",
    "candidates",
    "coded_alleles",
    "released_alleles",
    "exchange_pass",
    "exchange_row",
    "extended_identity",
    "is_copy",
    "locked_partners",
    "offers_site_exchange",
    "paint",
    "pair_tables",
    "site_exchange_coarse_grid",
    "site_exchange_pass",
    "site_exchange_prices",
    "spliced_identity",
    "with_exchange_row",
    "with_splice_row",
]
