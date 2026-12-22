"""Proposal generators of the reversible search (each move proposes start panels; the
fixed-K fitter refits them and the panel score decides).

Owns: the K = 1 initial starts, death, gauge-rewire, data-birth, soft-birth and birth-delete replacement
generators, fitted-panel move screening, their growth tables (GrowthInputs) and the maximum-cut cache.
Must not: score or select released panels (search.py decides), read storage, the environment or a clock,
or log.
Method: docs/methods/discovery.md, units di13-di16 and di19-di20.
Identity: death/gauge start families are admitted whole through twice ``max_proposals_per_expansion``; data births
consume whole excess/coverage tie groups (budgets ``data_birth_attempts``,
``data_birth_children``, ``data_birth_tie_budget_factor``); gauge rewires use the best-found cuts of one
heuristic search at every K, with canonical cut-family truncation; replacements follow births in tie-class order
(``max_replacement_children``). Death, gauge, soft-birth and replacement starts then use their
per-K fixed-row NLL screening widths before complete refits; data births are not screened.

* K = 1 data seeds: HDBSCAN clusters of samples by expected genotype agreement, each pooled
  into one row (fallback: the most decisive sample's dosage row).
* Deaths: every one-row deletion.
* Gauge rewires: for a best-found cut of the assignment graph (rows linked by samples assigned to
  both), flip the sites where both sides are internally constant and differ: per site to the
  better allele for the samples within one side ("sitewise"), and all such sites ("opposite").
* Data births: K + 1 starts from the samples with the largest excess NLL over their sitewise
  genotype oracle (subtraction and dosage seeds).
* Soft births: K + 1 starts from soft-residual consensus rows (residual_births.py).
* Birth-delete replacements: a birth followed by deleting any row (same K).

Proposal order does not use rounding-level differences, perturbation-level differences or array layout. K = 1
similarities use one fixed summation order and are exactly symmetric. Consensus and dosage rows treat values
within the ``probability`` quantum of 1/2 as exactly 1/2 (population ALT fraction, then REF); gauge rewires
need a gain above the ``nll`` quantum. Data births rank samples by tie classes of excess NLL (kind ``sample``;
an all-unknown sample's excess is exactly its all-unknown path cost above its genotype oracle), then observed sites, then canonical sample order,
consuming tied samples as whole groups. Replacements follow births in tie-class order.

Alleles and site order here are those of the block's canonical presentation (presentation.py; run.discover_block
presents every block before its search): allele 0 ("REF", dosage 0, "low") is the cohort-major allele of its site and
the sites are read in the canonical direction. The low/high dosage families, the population-half families, the
at-half defaults and every content order (row bytes, lexicographic row order) are therefore the same founders in
every REF/ALT labelling and direction of the input. ALT fractions are those of the normalised likelihoods
(residual_births.cell_alt_fraction): the search's likelihoods are outlier-mixed and do not sum to 1.
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_left
from collections import Counter, OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2b
from operator import itemgetter
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numba import prange

from haplotype_reconstruction.contracts.roles import record_field
from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.numerics import expansion_sum as _accurate_sum
from haplotype_reconstruction.core.parameters import require_int
from haplotype_reconstruction.core.ties import (
    BOUNDARY_GUARD,
    NOISE_MOTION,
    WIDE_CLASS_QUANTA,
    fixed_policy,
    tie_classes,
)

from .conventions import rev
from .fixed_k.assign import death_drop_costs
from .fixed_k.fit import fit_families, fit_panels, fit_starts
from .fixed_k.workspace import FixedKWorkspace
from .panel import (
    FitResult,
    FixedKSolution,
    _nll_quantum,
    canonical_solution,
    deduplicate,
    has_distinct_rows,
    lexicographic_row_order,
    panel_key,
    sort_solutions,
    unique_rows,
    whole_class_cut,
)
from .parameters import COUNT_CHUNK as _COUNT_CHUNK
from .parameters import (
    DEFAULT_LANDMARK_BUDGET,
    GAUGE_CUT_GW_PLANES,
    GAUGE_CUT_GW_SEED,
    GAUGE_CUT_LOCAL_SWEEPS,
    GAUGE_CUT_SDP_LARGE_K_SWEEPS,
    GAUGE_CUT_SDP_LARGE_K_THRESHOLD,
    GAUGE_CUT_SDP_MAX_RANK,
    GAUGE_CUT_SDP_SWEEPS,
    GAUGE_CUT_SDP_TOLERANCE,
    MAX_CUT_CACHE_ENTRIES,
    MAX_LANDMARK_BUDGET,
    DiscoveryParameters,
    SearchParameters,
)
from .residual_births import (
    HALF_BAND,
    alt_fraction_families,
    cell_alt_fraction,
    half_band_rows,
    hardening_fallbacks,
    note_band,
    sample_sum,
    scalar_log_floored,
    soft_candidates,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable

    from haplotype_reconstruction.core.ties import TieClasses, TieCounter

    from .residual_births import ResidualInputs

__all__ = [
    "MaximumCuts",
    "GrowthInputs",
    "DataBirths",
    "SoftBirths",
    "OrdinaryMoves",
    "growth_inputs",
    "initial_solutions",
    "ordinary_moves",
    "ordinary_moves_batch",
    "data_births",
    "soft_births",
    "replacements",
    "data_birth_order",
    "collect_birth_starts",
    "gauge_cut_family",
]

# Supported lazy overloads for the declared kernel routes.


def _ro_view(array: np.ndarray, dtype) -> np.ndarray:
    """Zero-copy read-only C-contiguous view for single-overload kernel dispatch."""
    view = np.ascontiguousarray(array, dtype=dtype).view()
    view.flags.writeable = False
    return view


# Likelihood floor aligned with FixedKWorkspace, discovery/release.py, discovery/shadows.py, and shared/parameters.py
# so oracle_nll never exceeds FixedKWorkspace's -log(1e-300) floor on zero-likelihood cells.
_TINY = 1e-300
# Maximum-cut results memoised per block search (an exact memo of a pure function).
# Assignment-only replacement screening retains at most this many starts and this estimated
# worst-case compact-membership payload per batch. These are memory bounds, not search budgets.


def _canonical_rows(start: np.ndarray) -> np.ndarray:
    """Contiguous int64 panel with rows in canonical lexicographic order (ensures workspace cache hits)."""
    arr = np.ascontiguousarray(start, dtype=np.int64)
    if arr.shape[0] <= 1:
        return arr
    order = lexicographic_row_order(arr)
    return np.ascontiguousarray(arr[order], dtype=np.int64)


def _screen_starts(workspace, starts, width, phase, omissions):
    """Refit leaders of the fixed-row NLL classes, independently at each K.

    This predictive ranking defines the fitted-panel move neighbourhood; it is not
    an admissible bound on a converged fit. Keep whole classes through twice the
    width, return starts in their original order, and record every exclusion as a
    ranked truncation. A cached assignment-only fit is reusable by the full refit.
    Data-birth seeds have no such ranking assumption and never enter this screen.
    """
    starts = [_canonical_rows(start) for start in starts]
    by_k: dict[int, list[int]] = {}
    for index, start in enumerate(starts):
        by_k.setdefault(len(start), []).append(index)
    chosen = set()
    for k, indices in by_k.items():
        if len(indices) <= width:
            chosen.update(indices)
            continue
        selected_starts = [starts[index] for index in indices]
        fits = fit_starts(workspace, selected_starts, 0)
        classes = tie_classes(
            [float(fit[5]) for fit in fits],
            fixed_policy("discovery.start_screen", workspace.quanta.nll, reverse=workspace.reverse).quantum(),
            content=[np.ascontiguousarray(start, dtype=np.int8).tobytes() for start in selected_starts],
            reverse=workspace.reverse,
        )
        ordered = [indices[int(index)] for index in classes.order]
        ranked = [int(classes.classes[int(index)]) for index in classes.order]
        kept, cut = whole_class_cut(ordered, ranked, width)
        chosen.update(kept)
        leading = ranked.count(ranked[0])
        if cut and len(kept) < leading:
            # The leading class alone exceeds twice the width: whole_class_cut admitted its first 2 x width members in
            # the tie convention's order. The tied members left out are a search limit; lower classes are ranked.
            _note_omission(
                omissions,
                phase + "_screen_tie_class_at_budget",
                leading - len(kept),
                f"K={k} {phase} fixed-row NLL screen",
                kind="tie_class_at_budget",
            )
            if len(indices) > leading:
                _note_omission(
                    omissions,
                    phase + "_screen_ranked_truncation",
                    len(indices) - leading,
                    f"K={k} {phase} fixed-row NLL screen",
                    kind="ranked_truncation",
                )
        else:
            _note_omission(
                omissions,
                phase + "_screen_ranked_truncation",
                len(indices) - len(kept),
                f"K={k} {phase} fixed-row NLL screen",
                kind="ranked_truncation",
            )
    return [start for index, start in enumerate(starts) if index in chosen]


# ---------------------------------------------------------------------------------------------
# K = 1 data seeds
# ---------------------------------------------------------------------------------------------
@kernel(overloads="f64[3]", cache=True, parallel=True, nogil=True)
def expected_agreement(likelihoods):
    """S[i, j] = mean over sites of sum_g P_i(g) P_j(g), each entry summed over sites (then genotypes 0, 1, 2) in
    one fixed order and stored in both triangles, independently of sample order, threads and BLAS layout."""
    n, n_sites, _ = likelihoods.shape
    similarity = np.empty((n, n), dtype=np.float64)
    for i in prange(n):
        for j in range(i, n):
            total = 0.0
            for site in range(n_sites):
                total += (
                    likelihoods[i, site, 0] * likelihoods[j, site, 0]
                    + likelihoods[i, site, 1] * likelihoods[j, site, 1]
                    + likelihoods[i, site, 2] * likelihoods[j, site, 2]
                )
            value = total / n_sites
            similarity[i, j] = value
            similarity[j, i] = value
    return similarity


def _note_omission(omissions, cause, count, scope, count_kind="exact", kind="tie_class_at_budget"):
    if omissions is not None and count:
        omissions.append(dict(kind=kind, cause=cause, count=int(count), scope=scope, count_kind=count_kind))


def _unique_seeds(rows, *, reverse: bool):
    """Distinct binary seeds in admission order for a leading class larger than twice its budget."""
    unique = {np.asarray(row, dtype=np.int8).tobytes(): np.asarray(row, dtype=np.int64) for row in rows}
    return [unique[key] for key in sorted(unique, reverse=reverse)]


def _soft_cluster_seeds(
    likelihoods,
    n_seeds,
    min_cluster_size,
    counter=None,
    omissions=None,
    landmark_budget=DEFAULT_LANDMARK_BUDGET,
    *,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
):
    """Distinct cluster seeds admitted by whole cluster-size classes, largest first.

    Duplicate consensus rows consume one slot. Complete straddling classes extend to twice the
    nominal budget; omitted straddling classes and lower-ranked truncation are counted separately.
    """
    require_int(landmark_budget, "landmark_budget", low=1, high=MAX_LANDMARK_BUDGET, error=ValueError)
    landmark_budget = int(landmark_budget)
    if likelihoods.shape[0] < int(min_cluster_size):
        return []
    likelihoods = np.ascontiguousarray(likelihoods, dtype=np.float64)
    # Unified weighted landmark clustering across all N (eliminates N = 256 -> 257 regime switch, D04-02).
    from .landmarks import seed_groups

    clusters, _stats = seed_groups(likelihoods, landmark_budget, int(min_cluster_size), omissions)
    alt_fraction = cell_alt_fraction(likelihoods)
    population = sample_sum(alt_fraction) / len(alt_fraction)
    marginals = alt_fraction_families(population, False, reverse=reverse, keep=keep)
    note_band(counter, "discovery.k1.half_band", population, 0.5, HALF_BAND)
    rows, classes = [], []
    seen: set[bytes] = set()
    for size in sorted({len(members) for members in clusters}, reverse=True):
        group: list[np.ndarray] = []
        for members in clusters:
            if len(members) != size:
                continue
            mean = sample_sum(alt_fraction[members]) / len(members)
            note_band(counter, "discovery.k1.half_band", mean, 0.5, HALF_BAND)
            group.extend(half_band_rows(mean, marginal).astype(np.int64) for marginal in marginals)
        ordered = _unique_seeds(group, reverse=rev("discovery.k1", reverse=reverse, keep=keep))
        group = [row for row in ordered if row.astype(np.int8).tobytes() not in seen]
        seen.update(row.astype(np.int8).tobytes() for row in group)
        rows.extend(group)
        classes.extend([size] * len(group))
    rows, cut = whole_class_cut(
        rows, classes, n_seeds, omissions, cause="k1_cluster_seed", scope="initial cluster-size classes"
    )
    if counter is not None:
        counter.note("discovery.k1.seed_overflow", inside_tie=cut)
    return rows


def _dosage_extremes(values, counter=None, kind="discovery.dosage.genotype"):
    """Lowest/highest genotype indices in the full probability-q winning class.

    For three sorted probabilities a <= b <= c, the winner includes b iff c-b <= q,
    and includes a iff both adjacent gaps are <= q. This is exactly the central
    descending chained-class definition, independent of genotype enumeration.
    The likelihood values themselves are never changed.
    """
    values = np.asarray(values, dtype=np.float64)
    ordered = np.sort(values, axis=-1)
    gaps = np.diff(ordered, axis=-1)
    upper_tied = gaps[..., 1] <= HALF_BAND
    all_tied = upper_tied & (gaps[..., 0] <= HALF_BAND)
    floor = np.where(all_tied, ordered[..., 0], np.where(upper_tied, ordered[..., 1], ordered[..., 2]))
    members = values >= floor[..., None]
    low = np.argmax(members, axis=-1)
    high = 2 - np.argmax(members[..., ::-1], axis=-1)
    if counter is not None:
        counter.add_counts(
            kind,
            decisions=int(low.size),
            inside_tie=int(np.count_nonzero(low != high)),
            boundary=int(
                np.count_nonzero(
                    (gaps != 0.0) & (np.abs(gaps - HALF_BAND) <= BOUNDARY_GUARD * NOISE_MOTION["probability"])
                )
            ),
        )
        # Three members can span at most 2q, so no winning class reaches the 4q width guard.
    return low, high


def _dosage_families(likelihoods, counter=None, kind="discovery.dosage.genotype"):
    low, high = _dosage_extremes(likelihoods, counter, kind)
    return (low,) if np.array_equal(low, high) else (low, high)


def _dosage_seeds(likelihoods, samples, counter=None, *, reverse: bool, keep: tuple[str, ...] = ()):
    """Complete dosage and population-half families of each decisive sample, deduplicated."""
    samples = np.asarray(samples, dtype=np.int64)
    dosages = _dosage_families(likelihoods[samples], counter, "discovery.k1.dosage")
    population_alt = sample_sum(cell_alt_fraction(likelihoods)) / len(likelihoods)
    population_rows = alt_fraction_families(population_alt, False, reverse=reverse, keep=keep)
    rows = (
        row
        for dosage in dosages
        for population_row in population_rows
        for row in ((dosage == 2) | ((dosage == 1) & population_row[None, :]))
    )
    return _unique_seeds(rows, reverse=rev("discovery.k1", reverse=reverse, keep=keep))


def _most_decisive_class(likelihoods, observed, sample_quantum, *, reverse: bool):
    """The samples tied for the fallback seed: most observed sites (exact), then the best class of decisiveness (sum
    of the largest GL over observed sites; tie classes of kind ``sample``, descending), in sample order."""
    if likelihoods.shape[0] == 0:
        return []
    observed_sites = observed.sum(axis=1)
    candidates = np.flatnonzero(observed_sites == observed_sites.max())
    decisiveness = np.where(observed, likelihoods.max(axis=2), 0.0).sum(axis=1)
    classes = tie_classes(
        cast(Sequence[float], decisiveness[candidates]),
        fixed_policy("discovery.k1", sample_quantum, reverse=reverse).quantum(),
        descending=True,
    )
    first = classes.classes[classes.winner]
    return [int(candidates[i]) for i in range(len(candidates)) if classes.classes[i] == first]


def initial_solutions(
    workspace: FixedKWorkspace,
    likelihoods: np.ndarray,
    active: np.ndarray,
    config: DiscoveryParameters,
    counter: TieCounter | None = None,
    omissions: list[dict] | None = None,
    *,
    keep: tuple[str, ...] = (),
) -> tuple[FixedKSolution, ...]:
    """K=1 starts from whole cluster-size or fallback decisive-sample classes.

    The fallback is used only if clustering supplies no seed class. An overlarge leading seed class
    admits its first 2 x data_seed_count seeds in the tie convention's order (whole_class_cut) and
    records the rest as a search limit; no unscored population row ever substitutes for seeds.
    """
    seed_likelihoods = likelihoods if np.all(active) else np.ascontiguousarray(likelihoods[active])
    if seed_likelihoods.shape[0] == 0:
        return ()
    search = config.search
    omitted: list[dict] = []
    seeds = _soft_cluster_seeds(
        seed_likelihoods,
        search.data_seed_count,
        search.seed_min_cluster_size,
        counter,
        omitted,
        search.seed_landmark_budget,
        reverse=workspace.reverse,
        keep=keep,
    )
    if not seeds and not any("landmark" not in event["cause"] for event in omitted):
        seed_observed = workspace.observed if np.all(active) else workspace.observed[active]
        samples = _most_decisive_class(
            seed_likelihoods, seed_observed, workspace.quanta.sample, reverse=workspace.reverse
        )
        seeds = _dosage_seeds(seed_likelihoods, samples, counter, reverse=workspace.reverse, keep=keep)
        seeds, _ = whole_class_cut(
            seeds,
            [0] * len(seeds),
            search.data_seed_count,
            omitted,
            cause="k1_sample_seed",
            scope="initial decisive-sample class",
        )
    if omissions is not None:
        omissions.extend(omitted)
    families = cast(
        list[tuple[FitResult, ...]],
        fit_families(workspace, [seed[None, :] for seed in seeds], config.model.max_iterations),
    )
    solutions = deduplicate(
        (canonical_solution(fit, workspace) for family in families for fit in family), reverse=workspace.reverse
    )
    ordered = sort_solutions(solutions, workspace.quanta, reverse=workspace.reverse)
    classes = tie_classes(
        [solution.nll for solution in ordered],
        fixed_policy("discovery.k1", workspace.quanta.nll, reverse=workspace.reverse).quantum(),
        reverse=workspace.reverse,
    ).classes
    kept, _ = whole_class_cut(
        ordered,
        classes.tolist(),
        search.data_start_beam_width,
        omissions,
        cause="k1_fit_beam",
        scope="initial fitted NLL classes",
    )
    return tuple(kept)


# ---------------------------------------------------------------------------------------------
# Deaths and gauge rewires
# ---------------------------------------------------------------------------------------------
def death_starts(solution):
    """Every one-row deletion of a fitted panel (K >= 2)."""
    if solution.k <= 1:
        return ()
    return tuple(np.ascontiguousarray(np.delete(solution.haplotypes, index, axis=0)) for index in range(solution.k))


@kernel(overloads="i64[2]:ro, i64", cache=True, nogil=True)
def assignment_graph(assignments, k):
    """Symmetric weights: the number of samples assigned to rows (i, j), i != j."""
    weights = np.zeros((k, k), dtype=np.int64)
    for sample in range(assignments.shape[0]):
        first = assignments[sample, 0]
        second = assignments[sample, 1]
        if first < k and second < k and first != second:
            weights[first, second] += 1
            weights[second, first] += 1
    return weights


@kernel(overloads="i64, i64[1]:ro, i64[1]:ro, i32[1]:ro*3, i16[1]:ro, i16[1]:ro", cache=True, nogil=True)
def _assignment_graph_binned(k, bin_starts, bin_stops, seg_offsets, seg_bstart, seg_bstop, seg_a, seg_b):
    """Symmetric site-weighted co-assignment counts across RLE segments, divided only by their gcd.
    Total weight is at most N times the number of sites in this block."""
    raw = np.zeros((k, k), dtype=np.int64)
    n = len(seg_offsets) - 1
    if n <= 0 or len(bin_stops) == 0:
        return raw
    total_sites = int(bin_stops[len(bin_stops) - 1]) - int(bin_starts[0])
    if total_sites <= 0:
        return raw
    for s in range(n):
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            a = int(seg_a[seg])
            b = int(seg_b[seg])
            if a < k and b < k and a != b:
                w_sites = int(bin_stops[seg_bstop[seg] - 1]) - int(bin_starts[seg_bstart[seg]])
                raw[a, b] += w_sites
                raw[b, a] += w_sites
    # Local search is bounded by sweeps, independently of total weight.
    # Keep the exact integer site counts up to their common factor.
    weights = raw
    g = 0
    for i in range(k - 1):
        for j in range(i + 1, k):
            v = weights[i, j]
            if v > 0:
                if g == 0:
                    g = v
                else:
                    x = g
                    y = v
                    while y != 0:
                        x, y = y, x % y
                    g = x
                if g == 1:
                    break
        if g == 1:
            break
    if g > 1:
        for i in range(k - 1):
            for j in range(i + 1, k):
                v = weights[i, j] // g
                weights[i, j] = v
                weights[j, i] = v
    return weights


@kernel(overloads="i64[2], b[1]", cache=True, nogil=True)
def _cut_score(weights, side):
    cross = 0
    within = 0
    for first in range(len(weights) - 1):
        for second in range(first + 1, len(weights)):
            if side[first] != side[second]:
                cross += weights[first, second]
            else:
                within += weights[first, second]
    return cross, within


@kernel(overloads="i64[2], b[1], i64[1], i64", cache=True, nogil=True)
def _local_search_cut(weights, initial, order, max_sweeps):
    """Strictly improving single-vertex moves in ``order`` with exact integer gains.

    Gain is same-side weight minus cross weight. A move negates its own gain and changes every
    other gain by +2w on the moved side or -2w opposite it. Updating gains costs O(K) per move;
    initialization costs O(K^2). ``max_sweeps`` (when > 0) caps the number of passes so each start
    costs O(max_sweeps K^2) independently of total graph weight W; 0 runs to exact local optimality.
    """
    side = initial.copy()
    k = len(weights)
    gain = np.zeros(k, dtype=np.int64)
    for index in range(k):
        total = 0
        for other in range(k):
            if other == index:
                continue
            if side[index] == side[other]:
                total += weights[index, other]
            else:
                total -= weights[index, other]
        gain[index] = total
    sweeps = 0
    while True:
        changed = False
        for position in range(len(order)):
            index = order[position]
            if gain[index] > 0:
                moved = not side[index]
                side[index] = moved
                gain[index] = -gain[index]
                for other in range(k):
                    if other == index:
                        continue
                    if side[other] == moved:
                        gain[other] += 2 * weights[other, index]
                    else:
                        gain[other] -= 2 * weights[other, index]
                changed = True
        sweeps += 1
        if not changed or (max_sweeps > 0 and sweeps >= max_sweeps):
            return side


@kernel(overloads="f64[2], f64[2], i64, f64", cache=True, nogil=True)
def _mixing_sweeps(weights, vectors, sweeps, tolerance):
    """Burer-Monteiro mixing method for the max-cut SDP (maximise 1/4 sum_ij w_ij (1 - <v_i, v_j>) over unit vectors):
    exact block-coordinate updates v_i <- -normalise(sum_j w_ij v_j) in place, at most ``sweeps`` sweeps, stopping
    when a sweep's squared change is below ``tolerance``. A vertex with no weighted neighbour keeps its vector.
    Returns the sweeps used. O(sweeps K^2 r) for rank r."""
    k, rank = vectors.shape
    direction = np.empty(rank)
    for sweep in range(sweeps):
        change = 0.0
        for i in range(k):
            for c in range(rank):
                direction[c] = 0.0
            for j in range(k):
                if j != i and weights[i, j] != 0.0:
                    for c in range(rank):
                        direction[c] += weights[i, j] * vectors[j, c]
            norm = 0.0
            for c in range(rank):
                norm += direction[c] * direction[c]
            norm = math.sqrt(norm)
            if norm == 0.0:
                continue
            for c in range(rank):
                updated = -direction[c] / norm
                change += (updated - vectors[i, c]) ** 2
                vectors[i, c] = updated
        if change < tolerance:
            return sweep + 1
    return sweeps


def _gauge_cut_starts(weights, planes=None, labels=None):
    """Goemans-Williamson starts for the single-vertex cut search.

    The max-cut SDP is solved in rank min(K, GAUGE_CUT_SDP_MAX_RANK) by the mixing method (Burer-Monteiro) from a random start;
    each of ``planes`` random hyperplanes g gives the cut sign(<v_i, g>) >= 0, complemented so that vertex 0 stays on
    side False (the searches' pinned vertex). Returns the distinct non-empty cuts in hyperplane order.

    Canonical order: with ``labels`` (one content row per vertex, the founder haplotypes) the SDP, its random start
    and the hyperplanes are computed on the weights in founder-content order (rows sorted by their bytes, equal rows
    by input index) and mapped back, with one fixed GAUGE_CUT_GW_SEED independent of edge weights. The weights count samples per row pair, so they do not depend on the sample order; the starts,
    as bipartitions of founders, are then identical under any permutation of distinct founder rows. Without labels
    the input order is used (the production caller passes the canonical, content-sorted panel, so both agree).

    Approximation: the solve is a finite, rank-factorised approximation of the SDP (at most GAUGE_CUT_SDP_SWEEPS
    sweeps; GAUGE_CUT_SDP_TOLERANCE bounds the vectors' movement in one sweep, not the objective error), and no
    dual certificate is computed in production. Its accuracy only decides which extra starts are tried: every start
    is a valid pinned cut, and every end point is found and scored exactly by the integer search, so a poor or
    unconverged solve cannot return an invalid or mis-scored cut. The singleton and alternating starts are always
    searched, so adding GW starts cannot decrease the best cut weight found. The returned family (endpoints tied
    at that weight, truncated to max_ties) can change, and a larger found family can exceed the gauge budget and
    be truncated
    (gauge_cut_family). Cost O(GAUGE_CUT_SDP_SWEEPS K^2 sqrt(K) + planes K sqrt(K))."""
    planes = GAUGE_CUT_GW_PLANES if planes is None else int(planes)
    matrix = np.ascontiguousarray(weights, dtype=np.int64)
    k = len(matrix)
    if planes <= 0 or k < 3 or not np.any(matrix):
        return []
    if labels is None:
        permutation = np.arange(k, dtype=np.int64)
    else:
        keys = [np.ascontiguousarray(row).tobytes() for row in labels]
        permutation = np.asarray(sorted(range(k), key=lambda index: (keys[index], index)), dtype=np.int64)
    canonical = np.ascontiguousarray(matrix[np.ix_(permutation, permutation)])
    # Fixed-seed deterministic RNG (no data-hashed CRC-32 avalanche on ±1 weight edits, D04-16).
    rng = np.random.default_rng(int(GAUGE_CUT_GW_SEED))
    rank = min(k, int(GAUGE_CUT_SDP_MAX_RANK))
    # Smooth C^1 transition of mixing sweeps centered on GAUGE_CUT_SDP_LARGE_K_THRESHOLD (no 8x cliff at K=16->17).
    k_lo = max(2, int(GAUGE_CUT_SDP_LARGE_K_THRESHOLD) - 8)
    k_hi = int(GAUGE_CUT_SDP_LARGE_K_THRESHOLD) + 8
    if k <= k_lo:
        sweeps = int(GAUGE_CUT_SDP_SWEEPS)
    elif k >= k_hi:
        sweeps = int(GAUGE_CUT_SDP_LARGE_K_SWEEPS)
    else:
        u_s = float(k - k_lo) / float(k_hi - k_lo)
        blend = u_s * u_s * (3.0 - 2.0 * u_s)
        sweeps = int(round((1.0 - blend) * float(GAUGE_CUT_SDP_SWEEPS) + blend * float(GAUGE_CUT_SDP_LARGE_K_SWEEPS)))
    vectors = rng.standard_normal((k, rank))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    _mixing_sweeps(canonical.astype(np.float64), vectors, sweeps, float(GAUGE_CUT_SDP_TOLERANCE))
    hyperplanes = rng.standard_normal((planes, rank))
    starts = []
    seen = set()
    for normal in hyperplanes:
        side = np.empty(k, dtype=bool)
        side[permutation] = (vectors @ normal) >= 0.0
        if side[0]:
            side = ~side
        key = side.tobytes()
        if key not in seen and np.any(side):
            seen.add(key)
            starts.append(np.ascontiguousarray(side))
    return starts


class MaximumCuts:
    """Deterministic best-found bipartitions of assignment graphs (memoised per block).

    Vertex 0 stays on side False (complement cuts are one cut). At every K, degree-ordered single-vertex
    improving searches run from every singleton, an alternating start and the Goemans-Williamson starts. Return
    distinct endpoints at the best (cross, within) weight, at most ``max_ties``, in lexicographic bit order
    (reversed under reversed conventions). The cuts are locally optimal with respect to unpinned vertices;
    global maxima are not certified.
    """

    def __init__(self, max_ties: int, *, reverse: bool = False, keep: tuple[str, ...] = ()):
        self.reverse = reverse
        self.keep = tuple(keep)
        self.max_ties = int(max_ties)
        self._cache: OrderedDict = OrderedDict()

    def heuristic(self, k: int) -> bool:
        """Whether gauge cuts of a K-row panel come from the heuristic search: every K > 1."""
        return k > 1

    def partitions(self, weights, max_ties=None, labels=None):
        """Up to ``max_ties`` best-found cuts (default the configured number).

        Return distinct endpoints at the best found (cross, within) weight, locally optimal with respect to
        unpinned vertices. Global maxima are not certified. ``labels`` supplies one founder-content row per
        vertex to put the Goemans-Williamson starts in founder-content order.
        """
        max_ties = self.max_ties if max_ties is None else int(max_ties)
        matrix = np.ascontiguousarray(weights, dtype=np.int64)
        if len(matrix) < 2:
            return ()
        if labels is None:
            perm_key = None
        else:
            row_keys = [np.ascontiguousarray(row).tobytes() for row in labels]
            perm = tuple(sorted(range(len(matrix)), key=lambda index: (row_keys[index], index)))
            perm_key = None if perm == tuple(range(len(matrix))) else perm
        key = (len(matrix), max_ties, matrix.tobytes(), perm_key)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        k = len(matrix)
        reverse = rev("d9", reverse=self.reverse, keep=self.keep)
        order = np.asarray(
            sorted(range(1, k), key=lambda index: (-int(np.sum(matrix[index])), -index if reverse else index)),
            dtype=np.int64,
        )
        local_sweeps = int(GAUGE_CUT_LOCAL_SWEEPS)
        # One O(K²) local search per unpinned vertex is O(K³) in total.
        candidates = []
        for index in range(1, k):
            side = np.zeros(k, dtype=bool)
            side[index] = True
            candidates.append(_local_search_cut(matrix, side, order, local_sweeps))
        alternating = np.zeros(k, dtype=bool)
        alternating[order[::2]] = True
        candidates.append(_local_search_cut(matrix, alternating, order, local_sweeps))
        for side in _gauge_cut_starts(matrix, labels=labels):
            candidates.append(_local_search_cut(matrix, side, order, local_sweeps))
        unique: dict[bytes, np.ndarray] = {}
        for side in candidates:
            if np.any(side):
                unique.setdefault(side.tobytes(), side)
        scored = [(_cut_score(matrix, side), side.tobytes(), side) for side in unique.values()]
        if scored:
            best_cross = max(item[0][0] for item in scored)
            best_within = min(item[0][1] for item in scored if item[0][0] == best_cross)
            winners = sorted(
                (item for item in scored if item[0] == (best_cross, best_within)),
                key=lambda item: item[1],
                reverse=reverse,
            )
            result = tuple(item[2].copy() for item in winners[:max_ties])
        else:
            result = ()
        self._cache[key] = result
        self._cache.move_to_end(key)
        while len(self._cache) > MAX_CUT_CACHE_ENTRIES:
            self._cache.popitem(last=False)
        return result


def gauge_cut_family(cuts, weights, haplotypes, budget, omissions=None):
    """The gauge cuts of a panel: the tied best cuts MaximumCuts finds, at most ``budget`` of them.

    A found family larger than ``budget`` is truncated canonically. The cuts come in lexicographic order of
    their sides (vertex 0, the
    content-first founder of the canonical panel, on side False; reversed under reversed conventions), with the
    vertices in founder-content order (the caller's canonical panel; the Goemans-Williamson starts are computed in
    that order too), so the first ``budget`` cuts are a function of the founders' content, not of their or the
    samples' input order (for distinct founder rows; equal rows keep their input order). The truncation is recorded
    as a tie_class_truncated omission (cause gauge_tie_class_truncated) whose count is the number of distinct cuts
    found at the best found weight: exact for the found family and a lower bound on all cuts of that weight (other
    cuts of that weight may not have been reached; it is not a count of global maximum cuts, which the heuristic
    search does not certify). The scope names the weight and how many were kept. Distinct founder rows are a
    precondition (discovery panels are deduplicated). This cut-family truncation is separate from the later
    whole-class budget on death/gauge start families (max_proposals_per_expansion)."""
    k = len(weights)
    # K singleton/alternating starts plus at most P GW starts bound the complete found family by K + P.
    family = cuts.partitions(weights, k + 2 + max(0, GAUGE_CUT_GW_PLANES), labels=haplotypes)
    if len(family) > budget:
        best_weight = int(_cut_score(np.ascontiguousarray(weights, dtype=np.int64), np.ascontiguousarray(family[0]))[0])
        _note_omission(
            omissions,
            "gauge_tie_class_truncated",
            len(family),
            f"gauge cuts at the best found weight {best_weight} (kept {budget} of {len(family)} found)",
            "lower_bound",
            kind="tie_class_truncated",
        )
    return tuple(family[:budget])


def _gauge_sites(haplotypes, side):
    """Sites where both sides of the cut are internally constant and differ."""
    first_side = np.flatnonzero(~side)
    second_side = np.flatnonzero(side)
    if len(first_side) == 0 or len(second_side) == 0:
        return np.zeros(haplotypes.shape[1], dtype=bool)
    first_anchor = haplotypes[first_side[0]]
    second_anchor = haplotypes[second_side[0]]
    first_constant = np.all(haplotypes[first_side] == first_anchor[None, :], axis=0)
    second_constant = np.all(haplotypes[second_side] == second_anchor[None, :], axis=0)
    return first_constant & second_constant & (first_anchor != second_anchor)


@kernel(
    overloads=(
        "i64[2]:ro, f64[3]:ro, i64[1]:ro, b[1]:ro, i64[1]:ro, i64[1]:ro, i32[1]:ro*3, i16[1]:ro, i16[1]:ro, i64, "
        "f64, f64"
    ),
    cache=True, nogil=True,
)
def _gauge_rle_sitewise_flips(
    haplotypes,
    likelihoods,
    gauge_sites,
    side,
    bin_starts,
    bin_stops,
    seg_offsets,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    k,
    quantum,
    tiny,
):
    """Evaluate all gauge-site flip decisions over RLE segments in one monotonic pass (bit-identical to fsum)."""
    n = len(seg_offsets) - 1
    n_gauge = len(gauge_sites)
    flips = np.zeros(n_gauge, dtype=np.bool_)
    if n == 0 or n_gauge == 0:
        return flips
    cur_seg = np.empty(n, dtype=np.int64)
    for s in range(n):
        cur_seg[s] = int(seg_offsets[s])
    cur_terms = np.empty(n, dtype=np.float64)
    opp_terms = np.empty(n, dtype=np.float64)
    partials = np.empty(n, dtype=np.float64)
    for g_idx in range(n_gauge):
        site = gauge_sites[g_idx]
        count = 0
        for s in range(n):
            ptr = cur_seg[s]
            end = int(seg_offsets[s + 1])
            while ptr < end and bin_stops[seg_bstop[ptr] - 1] <= site:
                ptr += 1
            cur_seg[s] = ptr
            if ptr < end and bin_starts[seg_bstart[ptr]] <= site:
                a = int(seg_a[ptr])
                b = int(seg_b[ptr])
                if a < k and b < k and side[a] == side[b]:
                    dosage = haplotypes[a, site] + haplotypes[b, site]
                    v_cur = likelihoods[s, site, dosage]
                    v_opp = likelihoods[s, site, 2 - dosage]
                    cur_terms[count] = math.log(v_cur if v_cur > tiny else tiny)
                    opp_terms[count] = math.log(v_opp if v_opp > tiny else tiny)
                    count += 1
        if count > 0:
            current = -_accurate_sum(cur_terms[:count], partials)
            opposite = -_accurate_sum(opp_terms[:count], partials)
            if opposite < current - quantum:
                flips[g_idx] = True
    return flips


def gauge_starts(solution, likelihoods, partitions, quantum):
    """Gauge-rewire starts of a fitted panel for the given cuts (sitewise, then opposite per
    cut), skipping panels already proposed or equal to the parent. A sitewise flip needs its
    resolving samples' NLL to fall by more than ``quantum`` (the block's ``nll`` quantum)."""
    haplotypes = solution.haplotypes
    assignments = solution.assignments
    rle = solution.bin_assignments
    use_rle = rle is not None and len(rle.seg_a) > rle.n_samples
    k = solution.k
    first = assignments[:, 0]
    second = assignments[:, 1]
    real = (first < k) & (second < k)
    real_indices = np.flatnonzero(real)
    if use_rle:
        hap_ro = _ro_view(haplotypes, np.int64)
        lik_ro = _ro_view(likelihoods, np.float64)
        rle_bin_starts = _ro_view(rle.bin_starts, np.int64)
        rle_bin_stops = _ro_view(rle.bin_stops, np.int64)
        rle_seg_offsets = _ro_view(rle.seg_offsets, np.int32)
        rle_seg_bstart = _ro_view(rle.seg_bstart, np.int32)
        rle_seg_bstop = _ro_view(rle.seg_bstop, np.int32)
        rle_seg_a = _ro_view(rle.seg_a, np.int16)
        rle_seg_b = _ro_view(rle.seg_b, np.int16)
    starts = []
    seen = {solution.key}
    for raw_side in partitions:
        side = _ro_view(raw_side, np.bool_)
        sites = _gauge_sites(haplotypes, side)
        if not np.any(sites):
            continue
        sitewise = haplotypes.copy()
        if not use_rle:
            same_side = real.copy()
            same_side[real_indices] = side[first[real_indices]] == side[second[real_indices]]
            resolving = np.flatnonzero(same_side)
            if len(resolving) > 0:
                for site in np.flatnonzero(sites):
                    dosage = haplotypes[first[resolving], site] + haplotypes[second[resolving], site]
                    current = -math.fsum(
                        scalar_log_floored(
                            np.ascontiguousarray(likelihoods[resolving, site, dosage], dtype=np.float64), _TINY
                        ).tolist()
                    )
                    opposite = -math.fsum(
                        scalar_log_floored(
                            np.ascontiguousarray(likelihoods[resolving, site, 2 - dosage], dtype=np.float64), _TINY
                        ).tolist()
                    )
                    if opposite < current - quantum:
                        sitewise[:, site] = 1 - sitewise[:, site]
        else:
            gauge_sites = _ro_view(np.flatnonzero(sites), np.int64)
            flips = _gauge_rle_sitewise_flips(
                hap_ro,
                lik_ro,
                gauge_sites,
                side,
                rle_bin_starts,
                rle_bin_stops,
                rle_seg_offsets,
                rle_seg_bstart,
                rle_seg_bstop,
                rle_seg_a,
                rle_seg_b,
                int(k),
                float(quantum),
                float(_TINY),
            )
            if np.any(flips):
                flipped_sites = gauge_sites[flips]
                sitewise[:, flipped_sites] = 1 - sitewise[:, flipped_sites]
        key = panel_key(sitewise)
        if key not in seen:
            seen.add(key)
            starts.append(_canonical_rows(sitewise))
        opposite_panel = haplotypes.copy()
        opposite_panel[:, sites] = 1 - opposite_panel[:, sites]
        key = panel_key(opposite_panel)
        if key not in seen:
            seen.add(key)
            starts.append(_canonical_rows(opposite_panel))
    return starts


# ---------------------------------------------------------------------------------------------
# Data births
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GrowthInputs:
    """Evidence-only inputs of data births (one block): the sitewise genotype-oracle NLL and the
    decisiveness of every sample over its observed sites, low/high winning-class dosage
    vectors and their seed rows (dosage 2 -> 1; dosage 1 or unobserved -> 1 where the observed population ALT
    fraction exceeds 1/2 outside HALF_BAND; both coherent hardenings inside the band), the samples
    with depth, and each sample's number of observed sites."""

    oracle_nll: np.ndarray = record_field("state", dtype="float64", axes=("N",), units="nats")
    decisiveness: np.ndarray = record_field("state", dtype="float64", axes=("N",))
    dosages: tuple[np.ndarray, ...] = record_field("state", dtype="tuple[np.ndarray, ...]")
    seed_rows: tuple[np.ndarray, ...] = record_field("state", dtype="tuple[np.ndarray, ...]")
    active: np.ndarray = record_field("state", dtype="bool", axes=("N",))
    observed_sites: np.ndarray = record_field("state", dtype="int64", axes=("N",))


def growth_inputs(
    likelihoods: np.ndarray,
    observed: np.ndarray,
    counter: TieCounter | None = None,
    *,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
) -> GrowthInputs:
    """The block's per-sample growth tables, computed once per search.

    ``likelihoods``: float64[N, L, 3] genotype likelihoods; ``observed``: bool[N, L]. Returns GrowthInputs: each
    sample's sitewise genotype-oracle NLL (float64[N]) and decisiveness, the extremal dosage families, one dosage
    seed row family per member of the population-half hardening family (alt_fraction_families), the samples with
    depth and their observed-site counts (int64[N]). ``counter`` (optional) receives the dosage band decisions.
    Mutates only ``counter``; raises nothing of its own.
    """
    maximum = np.max(likelihoods, axis=2)
    dosages = _dosage_families(likelihoods, counter)
    active = np.any(observed, axis=1)
    oracle_nll = -np.sum(
        np.where(observed, scalar_log_floored(np.ascontiguousarray(maximum, dtype=np.float64), _TINY), 0.0), axis=1
    )
    decisiveness = np.sum(np.where(observed, maximum, 0.0), axis=1)
    alt_fraction = cell_alt_fraction(likelihoods)
    observed_count = np.sum(observed, axis=0)
    population_alt = np.divide(
        sample_sum(np.where(observed, alt_fraction, 0.0)),
        observed_count,
        out=np.full(likelihoods.shape[1], 0.5),
        where=observed_count > 0,
    )
    seed_rows = []
    population_rows = alt_fraction_families(population_alt, False, reverse=reverse, keep=keep)
    for dosage in dosages:
        for population_row in population_rows:
            rows = np.zeros_like(dosage)
            rows[observed & (dosage == 2)] = 1
            ambiguous = (~observed) | (dosage == 1)
            rows[ambiguous & population_row[None, :]] = 1
            seed_rows.append(rows)
    observed_sites = np.sum(observed, axis=1).astype(np.int64)
    return GrowthInputs(oracle_nll, decisiveness, dosages, tuple(seed_rows), active, observed_sites)


def _viterbi_partner_rows(parent_rows, bin_assignments, sample: int) -> list[np.ndarray]:
    """Strand-continuous, founder-permutation-invariant Viterbi partner mosaics for a multi-segment sample."""
    if bin_assignments is None:
        return []
    s0 = int(bin_assignments.seg_offsets[sample])
    s1 = int(bin_assignments.seg_offsets[sample + 1])
    if s1 - s0 <= 1:
        return []
    k, width = parent_rows.shape
    if width == 0:
        return []
    # Require at least one known founder on every segment so subtraction is 0/1-swap equivariant.
    seg_pairs: list[tuple[int, int, int, int]] = []
    for seg in range(s0, s1):
        a = int(bin_assignments.seg_a[seg])
        b = int(bin_assignments.seg_b[seg])
        if a >= k:
            return []
        lo = int(bin_assignments.bin_starts[bin_assignments.seg_bstart[seg]])
        hi = int(bin_assignments.bin_stops[bin_assignments.seg_bstop[seg] - 1])
        seg_pairs.append((lo, hi, a, b))

    # Stitch maximal-continuity unordered 2-strand trajectories across segments:
    # - 1-homologue transition {A, C} -> {B, C} uniquely keeps C on the same strand ([C|C], [A|B]).
    # - 2-homologue transition {A, B} -> {C, D} branches symmetrically into both pairings (capped at
    #   4 stitchings so seed counts stay strictly bounded and permutation-invariant).
    _, _, a0, b0 = seg_pairs[0]
    lo0, hi0 = (a0, b0) if a0 <= b0 else (b0, a0)
    if lo0 == hi0:
        parent_of = [-1]
        allele_of = [lo0]
        stitchings: dict[tuple[int, int], bool] = {(0, 0): True}
    else:
        parent_of = [-1, -1]
        allele_of = [lo0, hi0]
        stitchings = {(0, 1): False}
    for _, _, p, q in seg_pairs[1:]:
        step_nodes: dict[tuple[int, int], int] = {}

        def _intern(pid: int, val: int) -> int:
            key = (pid, val)
            nid = step_nodes.get(key)
            if nid is None:
                nid = len(allele_of)
                parent_of.append(pid)
                allele_of.append(val)
                step_nodes[key] = nid
            return nid

        next_stitchings: dict[tuple[int, int], bool] = {}
        for (n1, n2), same in stitchings.items():
            u, v = allele_of[n1], allele_of[n2]
            m1 = int(u == p) + int(v == q)
            m2 = int(u == q) + int(v == p)
            if m1 >= m2:
                x, y = (q, p) if (same and p > q) else (p, q)
                next_stitchings[(_intern(n1, x), _intern(n2, y))] = same and (x == y)
            if m2 >= m1:
                x, y = (p, q) if (same and q > p) else (q, p)
                next_stitchings[(_intern(n1, x), _intern(n2, y))] = same and (x == y)
        if len(next_stitchings) > 4:
            return []
        stitchings = next_stitchings

    m_seg = len(seg_pairs)
    seen_strands: set[int] = set()
    by_bytes: dict[bytes, np.ndarray] = {}
    for n1, n2 in stitchings:
        for nid in (n1, n2):
            if nid in seen_strands:
                continue
            seen_strands.add(nid)
            strand = [0] * m_seg
            cur = nid
            has_unknown = False
            for idx in range(m_seg - 1, -1, -1):
                f = allele_of[cur]
                if f >= k:
                    has_unknown = True
                    break
                strand[idx] = f
                cur = parent_of[cur]
            if has_unknown:
                continue
            mosaic = np.empty(width, dtype=np.int64)
            for (lo, hi, _, _), f in zip(seg_pairs, strand):
                mosaic[lo:hi] = parent_rows[f, lo:hi]
            by_bytes.setdefault(mosaic.astype(np.int8).tobytes(), mosaic)
    return [by_bytes[key] for key in sorted(by_bytes)]


def _data_seed_keys(growth, sample, parent_rows, bin_assignments=None):
    """Union dosage, population-half, single-row subtraction and (on multi-segment samples)
    Viterbi-partner-subtracted birth seeds before the whole-class budget."""
    seeds = [row for dosage in growth.dosages for row in np.clip(dosage[sample][None, :] - parent_rows, 0, 1)]
    partner_mosaics = _viterbi_partner_rows(parent_rows, bin_assignments, sample)
    if partner_mosaics:
        mosaic_arr = np.stack(partner_mosaics)
        seeds.extend(row for dosage in growth.dosages for row in np.clip(dosage[sample][None, :] - mosaic_arr, 0, 1))
    seeds.extend(rows[sample] for rows in growth.seed_rows)
    return sorted({np.asarray(row, dtype=np.int8).tobytes() for row in seeds})


@dataclass(frozen=True)
class DataBirths:
    """K+1 data-birth children; tie_cut marks a wholly omitted class at the hard cap.

    omitted counts that class's distinct starts (search limit data_birth_tie_budget).
    """

    children: tuple[FixedKSolution, ...] = record_field("state", dtype="tuple[FixedKSolution, ...]")
    tie_cut: bool = record_field("state", dtype="bool", default=False)
    omitted: int = record_field("state", dtype="int64", default=0)
    omissions: tuple = record_field("state", dtype="tuple", default=())


def data_birth_order(
    excess: np.ndarray, observed_sites: np.ndarray, samples: Iterable[int], quantum: float, *, reverse: bool
) -> tuple[list[int], list[tuple[int, ...]], TieClasses | None]:
    """(samples in data-birth order, their tie-group ids, the TieClasses) of the samples with depth.

    Order: tie classes of excess NLL (kind ``sample``, descending: the most misfit first), then more
    observed sites, then canonical sample order (inside a class wider than 4 quanta, anchored
    1-quantum bands from the class maximum partition chained samples into bounded groups
    ``(cls, band, -observed_sites)``); groups are consumed whole.
    """
    samples = [int(sample) for sample in samples]
    if not samples:
        return [], [], None
    classes = tie_classes(
        [float(excess[sample]) for sample in samples],
        fixed_policy("discovery.data_birth", quantum, reverse=reverse).quantum(),
        secondary=[(-int(observed_sites[sample]),) for sample in samples],
        content=[sample for sample in samples],
        descending=True,
        motion=NOISE_MOTION["sample"],
        reverse=reverse,
    )
    wide = classes.spans > WIDE_CLASS_QUANTA * quantum
    order: list[int] = []
    groups: list[tuple[int, ...]] = []
    if not np.any(wide):
        for index in classes.order:
            sample = samples[int(index)]
            cls = int(classes.classes[int(index)])
            order.append(sample)
            groups.append((cls, int(observed_sites[sample])))
        return order, groups, classes

    cls_max: dict[int, float] = {}
    for index in classes.order:
        cls = int(classes.classes[int(index)])
        if wide[cls]:
            val = float(excess[samples[int(index)]])
            prev = cls_max.get(cls)
            if prev is None or val > prev:
                cls_max[cls] = val

    ranked: list[tuple[tuple[int, ...], int, int, tuple[int, ...]]] = []
    for pos, index in enumerate(classes.order):
        sample = samples[int(index)]
        cls = int(classes.classes[int(index)])
        obs = int(observed_sites[sample])
        if wide[cls]:
            diff = cls_max[cls] - float(excess[sample])
            band = int(math.floor(diff / quantum)) if (quantum > 0.0 and math.isfinite(diff)) else 0
            if band < 0:
                band = 0
            group_id: tuple[int, ...] = (cls, band, -obs)
            sort_key: tuple[int, ...] = (cls, band, -obs)
        else:
            group_id = (cls, obs)
            sort_key = (cls, 0, -obs)
        ranked.append((sort_key, pos, sample, group_id))
    ranked.sort(key=lambda item: (item[0], item[1]))
    for _, _, sample, group_id in ranked:
        order.append(sample)
        groups.append(group_id)
    return order, groups, classes


# Samples per bulk seed array when the omitted data-birth starts are counted (a memory bound only: at most
# (dosage families x K + seed families) x chunk x L int8 cells at a time).


class _InsertedPanelKey:
    """Compact key for inserting one row into a sorted parent tuple without allocating ``(K + 1) * L`` bytes."""

    __slots__ = ("_rows_table", "_first_diff", "parent_index", "ins", "row", "digest")

    def __init__(
        self,
        rows_table: Sequence[tuple[bytes, ...]],
        first_diff: dict[tuple[int, int], int],
        parent_index: int,
        ins: int,
        row: bytes,
        digest: bytes,
    ) -> None:
        self._rows_table = rows_table
        self._first_diff = first_diff
        self.parent_index = parent_index
        self.ins = ins
        self.row = row
        self.digest = digest

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _InsertedPanelKey):
            return NotImplemented
        return self.parent_index == other.parent_index and self.row == other.row

    def __hash__(self) -> int:
        return hash((self.parent_index, self.row))

    def __lt__(self, other: _InsertedPanelKey) -> bool:
        pi, pj = self.parent_index, other.parent_index
        if pi == pj:
            return self.row < other.row
        ri, rj = self._rows_table[pi], self._rows_table[pj]
        ii, ij = self.ins, other.ins
        t = self._first_diff[(pi, pj)]
        if ii < t:
            t = ii
        if ij < t:
            t = ij
        li, lj = len(ri) + 1, len(rj) + 1
        lim = li if li < lj else lj
        while t < lim:
            ai = ri[t] if t < ii else (self.row if t == ii else ri[t - 1])
            aj = rj[t] if t < ij else (other.row if t == ij else rj[t - 1])
            if ai != aj:
                return ai < aj
            t += 1
        return li < lj


class _RevOrderKey:
    """Invert comparison order for a bounded max-heap of the smallest ``hard_cap`` keys."""

    __slots__ = ("key",)

    def __init__(self, key: Any) -> None:
        self.key = key

    def __lt__(self, other: _RevOrderKey) -> bool:
        return other.key < self.key


def _compact_birth_digest(key: Any) -> Any:
    """Map a birth start key to a compact 32-byte BLAKE2b digest when longer than 32 bytes."""
    if isinstance(key, _InsertedPanelKey):
        return key.digest
    if isinstance(key, bytes) and len(key) > 32:
        return blake2b(key, digest_size=32).digest()
    return key


def collect_birth_starts(
    order: Sequence[Any],
    groups: Sequence[Hashable],
    seeds_of: Callable[[Any], Iterable[Any]],
    budget: int,
    hard_cap: int,
    omissions: list[dict] | None = None,
    *,
    key_of: Callable[[Any], Any] = panel_key,
    count_rest: Callable[[Sequence[Any], set[Any]], int] | None = None,
    digest_of: Callable[[Any], Any] | None = None,
    reverse: bool = False,
) -> tuple[list[list[Any]], bool]:
    """Union each excess/coverage class's distinct starts before its hard-cap decision.

    The attempt budget is checked between groups. When the very first group already exceeds
    ``hard_cap`` (``total == 0``), admit its canonical prefix ``sorted(unique, reverse=reverse)[:hard_cap]``
    and record the omitted peers as ``data_birth_tie_class_at_budget`` instead of returning ``[]``;
    any later straddling class crossing ``hard_cap`` is omitted whole.
    ``key_of`` also accepts deferred starts: omitted classes need their identities only.
    ``count_rest(items, seen) -> int`` (optional): once collection has stopped, the number of
    distinct start keys of ``items`` (the rest of ``order``) not in ``seen``, computed in bulk. The omitted
    classes are only counted (the ranked-truncation diagnostic), and the count is the size of the same union,
    so it equals the group-by-group enumeration it replaces.
    ``digest_of`` (optional): compact deduplication key stored in ``seen`` (defaults to 32-byte BLAKE2b
    when ``count_rest`` is omitted, preserving raw keys for external ``count_rest`` callers).
    """
    collected = []
    seen: set[Any] = set()
    to_digest = digest_of if digest_of is not None else (_compact_birth_digest if count_rest is None else None)
    total = position = ranked = 0
    cut = stopped = False
    while position < len(order):
        if stopped and count_rest is not None:
            ranked += count_rest(order[position:], seen)
            break
        group_id = groups[position]
        group_seen: set[Any] = set()
        retain = not stopped and not (total >= budget and total > 0)
        keep_prefix = retain and total == 0 and hard_cap > 0
        unique: dict[Any, Any] | None = {} if retain else None
        prefix_heap: list[tuple[Any, Any]] | None = None
        while position < len(order) and groups[position] == group_id:
            for row in seeds_of(order[position]):
                key = key_of(row)
                dig = key if to_digest is None else to_digest(key)
                if dig in seen or dig in group_seen:
                    continue
                group_seen.add(dig)
                if not retain:
                    continue
                if prefix_heap is not None:
                    if reverse:
                        if prefix_heap[0][0] < key:
                            heapq.heapreplace(prefix_heap, (key, row))
                    else:
                        if key < prefix_heap[0][0].key:
                            heapq.heapreplace(prefix_heap, (_RevOrderKey(key), row))
                elif unique is not None:
                    unique[key] = row
                    if total + len(unique) > hard_cap:
                        if keep_prefix:
                            if reverse:
                                prefix_heap = list(unique.items())
                            else:
                                prefix_heap = [(_RevOrderKey(k), v) for k, v in unique.items()]
                            heapq.heapify(prefix_heap)
                            heapq.heappop(prefix_heap)
                            unique = None
                        else:
                            unique = None
                            retain = False
            position += 1
        seen.update(group_seen)
        group_count = len(group_seen)
        if stopped or (total >= budget and total > 0):
            stopped = True
            ranked += group_count
        elif total + group_count > hard_cap:
            cut = stopped = True
            if total == 0 and hard_cap > 0 and prefix_heap is not None:
                if reverse:
                    prefix_heap.sort(key=itemgetter(0), reverse=True)
                else:
                    prefix_heap.sort(key=lambda item: item[0].key)
                collected.append([row for _, row in prefix_heap])
                total += len(prefix_heap)
                _note_omission(
                    omissions,
                    "data_birth_tie_class_at_budget",
                    group_count - len(prefix_heap),
                    "excess/coverage seed class",
                )
            else:
                _note_omission(omissions, "data_birth_tie_class_at_budget", group_count, "excess/coverage seed class")
        elif unique:
            collected.append([unique[key] for key in sorted(unique)])
            total += len(unique)
    _note_omission(
        omissions,
        "data_birth_ranked_truncation",
        ranked,
        "lower excess/coverage seed classes",
        kind="ranked_truncation",
    )
    return collected, cut


def _prepare_data_births(
    workspace: FixedKWorkspace,
    parents: tuple[FixedKSolution, ...],
    parent_k: int,
    width: int,
    growth: GrowthInputs,
    search: SearchParameters,
):
    """Prepare ranked excess/coverage seed groups for a resolved parent family without fitting."""
    quantum = workspace.quanta.sample
    # Rank parent/sample pairs together and spend one budget for the complete parent family.
    excess = np.concatenate([np.maximum(parent.per_sample_cost - growth.oracle_nll, 0.0) for parent in parents])
    observed_sites = np.tile(growth.observed_sites, len(parents))
    active = np.tile(growth.active, len(parents))
    # A wholly unexplained sample's cost above its genotype oracle: the A step's cost of the all-unknown path, its
    # cells under the cohort law (science.shared.misfit) plus the entry of its two unknown copies.
    unknown_path = workspace.ww_total_cost + 2.0 * max(0.0, workspace.unknown_entry(parent_k))
    unknown_excess = np.tile(np.maximum(unknown_path - growth.oracle_nll, 0.0), len(parents))
    excess = np.where(np.abs(excess - unknown_excess) <= quantum, unknown_excess, excess)
    order, groups, classes = data_birth_order(
        excess, observed_sites, np.flatnonzero(active), quantum, reverse=workspace.reverse
    )
    target = search.data_birth_children(parent_k)
    budget = search.data_birth_attempts(parent_k)
    hard_cap = budget * max(1, int(search.data_birth_tie_budget_factor))
    parent_rows = [
        tuple(parent.key[i * width : (i + 1) * width] for i in range(parent.k))
        if len(parent.key) == parent.k * width
        else tuple(sorted(np.asarray(row, dtype=np.int8).tobytes() for row in parent.haplotypes))
        for parent in parents
    ]
    seen_rows = [{_compact_birth_digest(row_b) for row_b in rows_t} for rows_t in parent_rows]
    single_parent = len(parents) == 1
    parent_alias = list(range(len(parents)))
    first_diff: dict[tuple[int, int], int] = {}
    cross_canon: dict[tuple[int, bytes], tuple[int, bytes, bytes]] = {}
    cross_canon_by_parent: dict[int, dict[bytes, bytes]] = {}
    if not single_parent:
        seen_parents: dict[tuple[bytes, ...], int] = {}
        for idx, rows_t in enumerate(parent_rows):
            prev = seen_parents.get(rows_t)
            if prev is None:
                seen_parents[rows_t] = idx
            else:
                parent_alias[idx] = prev
        canon_indices = [idx for idx, alias in enumerate(parent_alias) if alias == idx]
        counters = {idx: Counter(parent_rows[idx]) for idx in canon_indices}
        panel_rep: dict[tuple[bytes, ...], tuple[int, bytes, bytes]] = {}
        # Two distinct equal-size multisets P_i + {a} and P_j + {b} coincide iff P_j - P_i = {a} and P_i - P_j = {b},
        # so at most m * (m - 1) (parent, row) pairs can ever cross-collide across all m parents.
        for pos_i, i in enumerate(canon_indices):
            ri = parent_rows[i]
            ci = counters[i]
            for j in canon_indices[pos_i + 1 :]:
                rj = parent_rows[j]
                lim = min(len(ri), len(rj))
                r = 0
                while r < lim and ri[r] == rj[r]:
                    r += 1
                first_diff[(i, j)] = first_diff[(j, i)] = r
                if len(ri) != len(rj):
                    continue
                diff_ij = counters[j] - ci
                if sum(diff_ij.values()) == 1:
                    row_i = next(iter(diff_ij.elements()))
                    row_j = next(iter((ci - counters[j]).elements()))
                    ins_i = bisect_left(ri, row_i)
                    merged = ri[:ins_i] + (row_i,) + ri[ins_i:]
                    rep = panel_rep.get(merged)
                    if rep is None:
                        rep = (i, row_i, blake2b(i.to_bytes(8, "little") + row_i, digest_size=32).digest())
                        panel_rep[merged] = rep
                    cross_canon[(i, row_i)] = rep
                    cross_canon[(j, row_j)] = rep
                    cross_canon_by_parent.setdefault(i, {})[_compact_birth_digest(row_i)] = rep[2]
                    cross_canon_by_parent.setdefault(j, {})[_compact_birth_digest(row_j)] = rep[2]

    def seeds_of(pair):
        parent_index, sample = divmod(pair, len(growth.active))
        ai = parent_alias[parent_index]
        parent = parents[parent_index]
        for key in _data_seed_keys(growth, sample, parent.haplotypes, parent.bin_assignments):
            rd = _compact_birth_digest(key)
            if rd in seen_rows[ai]:
                continue
            seen_rows[ai].add(rd)
            if single_parent:
                # Inserting one row into a single fixed sorted parent preserves exact lexicographic order
                # (a < b iff P U {a} < P U {b}), avoiding O(K L) full-panel concatenation.
                yield key, 0, key
            else:
                rep = cross_canon.get((ai, key))
                if rep is not None:
                    ci, crow, cdig = rep
                else:
                    ci, crow = ai, key
                    cdig = blake2b(ai.to_bytes(8, "little") + key, digest_size=32).digest()
                ins = bisect_left(parent_rows[ci], crow)
                yield _InsertedPanelKey(parent_rows, first_diff, ci, ins, crow, cdig), parent_index, key

    def count_rest(pairs, seen_keys) -> int:
        """Distinct start keys of the stopped pairs not in ``seen_keys``: the union of seeds_of over ``pairs``
        (a parent's own rows excluded; its earlier yields are in ``seen_keys``), in sample chunks of whole
        int8 row arrays instead of one Python generator per sample."""
        if width == 0:
            return 0
        pairs = np.asarray(pairs, dtype=np.int64)
        novel_count = 0
        novel_cross: set[bytes] = set()
        for parent_index, parent in enumerate(parents):
            samples = pairs[pairs // len(growth.active) == parent_index] % len(growth.active)
            if not len(samples):
                continue
            ai = parent_alias[parent_index]
            seen_ai = seen_rows[ai]
            haplotypes = np.asarray(parent.haplotypes, dtype=np.int8)
            rows: set[bytes] = set()
            for start in range(0, len(samples), _COUNT_CHUNK):
                chunk = samples[start : start + _COUNT_CHUNK]
                blocks = [
                    np.clip(
                        np.asarray(dosage[chunk], dtype=np.int8)[:, None, :] - haplotypes[None, :, :], 0, 1
                    ).reshape(-1, width)
                    for dosage in growth.dosages
                ]
                blocks.extend(np.asarray(seed[chunk], dtype=np.int8) for seed in growth.seed_rows)
                packed = np.ascontiguousarray(np.concatenate(blocks), dtype=np.int8).tobytes()
                for offset in range(0, len(packed), width):
                    rd = _compact_birth_digest(packed[offset : offset + width])
                    if rd not in seen_ai:
                        rows.add(rd)
                if parent.bin_assignments is not None and len(parent.bin_assignments.seg_a) > parent.bin_assignments.n_samples:
                    for sample_id in chunk:
                        mosaics = _viterbi_partner_rows(parent.haplotypes, parent.bin_assignments, int(sample_id))
                        if mosaics:
                            m_arr = np.stack(mosaics)
                            for dosage in growth.dosages:
                                for sub_row in np.clip(dosage[int(sample_id)][None, :] - m_arr, 0, 1):
                                    rd = _compact_birth_digest(np.asarray(sub_row, dtype=np.int8).tobytes())
                                    if rd not in seen_ai:
                                        rows.add(rd)
            if any(parent_alias[later] == ai for later in range(parent_index + 1, len(parents))):
                seen_ai.update(rows)
            cc = cross_canon_by_parent.get(ai)
            if cc is None:
                novel_count += len(rows)
                continue
            hits = rows & cc.keys()
            novel_count += len(rows) - len(hits)
            for rd in hits:
                cd = cc[rd]
                if cd not in seen_keys:
                    novel_cross.add(cd)
        return novel_count + len(novel_cross)

    omissions: list[dict] = []
    collected, cut = collect_birth_starts(
        order,
        groups,
        seeds_of,
        budget,
        hard_cap,
        omissions,
        key_of=itemgetter(0),
        count_rest=count_rest,
        digest_of=_compact_birth_digest,
        reverse=workspace.reverse,
    )
    return classes, target, budget, hard_cap, collected, cut, omissions


def _finalize_data_births(
    workspace: FixedKWorkspace,
    solution: FixedKSolution,
    parent_k: int,
    classes: TieClasses | None,
    target: int,
    budget: int,
    hard_cap: int,
    collected: list[list[Any]],
    cut: bool,
    omissions: list[dict],
    children: list[FixedKSolution],
    child_keys: set[bytes],
    fitted: list[np.ndarray],
    counter: TieCounter | None,
    cache: dict[bytes, DataBirths] | None,
) -> DataBirths:
    """Finalize omissions, tie counter, fallback assignment-only fits, and cache write for data births."""
    leading_cut = cut and len(collected) == 1 and len(collected[0]) == hard_cap
    tie_cut = leading_cut or (cut and len(child_keys) < target and len(fitted) < budget)
    if not tie_cut:
        # The complete-child target can stop before the planned attempt boundary. Those later
        # classes are ordinary rank truncations, including a previously planned straddling class.
        for item in omissions:
            if item["kind"] == "tie_class_at_budget":
                item.update(kind="ranked_truncation", cause="data_birth_ranked_truncation")
    _note_omission(
        omissions,
        "data_birth_ranked_truncation",
        sum(len(group) for group in collected) - len(fitted),
        "seed classes below complete-child target",
        kind="ranked_truncation",
    )
    if counter is not None and classes is not None:
        counter.note(
            "discovery.data_birth", inside_tie=tie_cut, wide=classes.wide_classes, boundary=len(classes.boundary_gaps)
        )
    if children:
        outcome = DataBirths(tuple(children), tie_cut, sum(item["count"] for item in omissions), tuple(omissions))
        if cache is not None:
            cache[solution.key] = outcome
        return outcome
    fallbacks = [canonical_solution(fit, workspace) for fit in cast(list[FitResult], fit_starts(workspace, fitted, 0))]
    ordered = list(deduplicate((child for child in fallbacks if has_distinct_rows(child)), reverse=workspace.reverse))
    # The fallback reuses ``fallback_classes`` for its int64 class indices.
    fallback_classes = tie_classes(
        [child.nll for child in ordered],
        fixed_policy("discovery.data_birth", workspace.quanta.nll, reverse=workspace.reverse).quantum(),
        reverse=workspace.reverse,
    ).classes
    kept, _ = whole_class_cut(
        ordered,
        fallback_classes.tolist(),
        parent_k + 1,
        omissions,
        cause="data_birth_fallback",
        scope="assignment-only fallback NLL classes",
    )
    outcome = DataBirths(tuple(kept), tie_cut, sum(item["count"] for item in omissions), tuple(omissions))
    if cache is not None:
        cache[solution.key] = outcome
    return outcome


def data_births(
    workspace: FixedKWorkspace,
    solution: FixedKSolution,
    growth: GrowthInputs,
    max_iterations: int,
    search: SearchParameters,
    counter: TieCounter | None = None,
    cache: dict[bytes, DataBirths] | None = None,
) -> DataBirths:
    """K + 1 children of a panel from its most misfit samples (``search``: SearchParameters).

    The parent is first refitted to its complete schedule family (unless the workspace
    certified both schedules fixed). Parent/sample pairs with depth are ranked together by excess NLL over their
    genotype oracle in tie classes (kind
    ``sample``; an excess within the quantum of an all-unknown sample's exact value (its cells under the cohort
    law plus the entry of two unknown copies, less the oracle) is that value, so mathematically equal excesses are equal), then observed sites, then
    canonical sample order (data_birth_order). Each sample contributes both winning-class extremal dosage families: K
    subtraction seeds
    clip(dosage - row, 0, 1) and a direct dosage seed row for each, deduplicated before admission. Tie groups are
    consumed whole: novel seeds
    are collected group by group until the attempt budget (search.data_birth_attempts(K)) is
    reached, then fitted group by group until search.data_birth_children(K) distinct complete
    children exist or the budget is spent, both tested only at group boundaries. A group crossing
    search.data_birth_tie_budget_factor x the budget is omitted whole (``tie_cut``). If no child is
    complete, distinct assignment-only fits are returned by whole NLL classes at width K+1:
    the requested K without moving an unsupported row.
    """
    if cache is not None:
        cached = cache.get(solution.key)
        if cached is not None:
            return cached
    parents: tuple[FixedKSolution, ...]
    if solution.fixed_point and workspace.certifies_fixed_point(solution.haplotypes):
        parents = (solution,)
    else:
        (family,) = cast(list[tuple[FitResult, ...]], fit_families(workspace, [solution.haplotypes], max_iterations))
        distinct: dict[bytes, FixedKSolution] = {}
        for endpoint in family:
            parent = canonical_solution(endpoint, workspace)
            distinct.setdefault(parent.key, parent)
        parents = tuple(distinct[key] for key in sorted(distinct))
    parent_k = solution.k
    classes, target, budget, hard_cap, collected, cut, omissions = _prepare_data_births(
        workspace, parents, parent_k, solution.sites, growth, search
    )
    children: list[FixedKSolution] = []
    child_keys: set[bytes] = set()
    fitted: list[np.ndarray] = []
    for descriptors in collected:
        group = [
            _canonical_rows(
                np.vstack(
                    (parents[parent_index].haplotypes, np.frombuffer(key, dtype=np.int8).astype(np.int64)[None, :])
                )
            )
            for _, parent_index, key in descriptors
        ]
        for family in cast(list[tuple[FitResult, ...]], fit_families(workspace, group, max_iterations)):
            for fit in family:
                child = canonical_solution(fit, workspace)
                if has_distinct_rows(child):
                    children.append(child)
                    child_keys.add(child.key)
        fitted.extend(group)
        if len(child_keys) >= target or len(fitted) >= budget:
            break
    return _finalize_data_births(
        workspace,
        solution,
        parent_k,
        classes,
        target,
        budget,
        hard_cap,
        collected,
        cut,
        omissions,
        children,
        child_keys,
        fitted,
        counter,
        cache,
    )


# ---------------------------------------------------------------------------------------------
# Soft births and birth-delete replacements
# ---------------------------------------------------------------------------------------------
def _hardened_rows(soft, likelihoods, counter=None, *, reverse: bool = False, keep: tuple[str, ...] = ()):
    """Binary rows of soft candidates (> 1/2 is ALT; within HALF_BAND of 1/2 the population ALT
    fraction decides). Both population-half hardenings enter as distinct proposal starts."""
    note_band(counter, "discovery.soft.half_band", soft, 0.5, HALF_BAND)
    fallbacks = hardening_fallbacks(likelihoods, reverse=reverse, keep=keep)
    unique: dict[bytes, np.ndarray] = {}
    for fallback in fallbacks:
        binary = half_band_rows(soft, fallback)
        for row in np.asarray(binary, dtype=np.int64):
            row = np.ascontiguousarray(row, dtype=np.int64)
            unique.setdefault(row.astype(np.int8).tobytes(), row)
    if len(fallbacks) > 1:
        # Canonical order labels the complete union; no within-family prefix is taken.
        return tuple(unique[key] for key in sorted(unique))
    return tuple(unique.values())


@dataclass(frozen=True)
class SoftBirths:
    """K + 1 refits of soft-residual birth starts: children, novel rows emitted, starts
    omitted by generation or fixed-row screening."""

    children: tuple[FixedKSolution, ...] = record_field("state", dtype="tuple[FixedKSolution, ...]")
    emitted: int = record_field("state", dtype="int64")
    omitted: int = record_field("state", dtype="int64")
    omissions: tuple = record_field("state", dtype="tuple", default=())


def soft_births(
    workspace: FixedKWorkspace,
    solution: FixedKSolution,
    likelihoods: np.ndarray,
    residual_inputs: ResidualInputs,
    config: DiscoveryParameters,
    cache: dict[bytes, SoftBirths],
    counter: TieCounter | None = None,
) -> SoftBirths:
    """Soft-residual births of a panel (memoised by panel key in ``cache``; ``counter``: optional
    TieCounter of the band decisions)."""
    key = solution.key
    cached = cache.get(key)
    if cached is not None:
        return cached
    omissions: list[dict] = []
    soft = soft_candidates(
        solution.haplotypes,
        residual_inputs,
        config.residual_births,
        counter,
        limit=config.search.max_proposals_per_expansion,
        omissions=omissions,
    )
    if len(soft) == 0:
        result = SoftBirths((), 0, 0, tuple(omissions))
    else:
        width = solution.sites
        if len(solution.key) == solution.k * width:
            existing = {solution.key[i * width : (i + 1) * width] for i in range(solution.k)}
        else:
            existing = {np.asarray(row, dtype=np.int8).tobytes() for row in solution.haplotypes}
        starts = [
            _canonical_rows(np.vstack((solution.haplotypes, row[None, :])))
            for row in _hardened_rows(soft, likelihoods, counter, reverse=workspace.reverse, keep=residual_inputs.keep)
            if np.asarray(row, dtype=np.int8).tobytes() not in existing
        ]
        emitted = len(starts)
        starts = _screen_starts(workspace, starts, config.search.soft_birth_screen_width, "soft_birth", omissions)
        synchronized, refitted = cast(
            tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]],
            fit_panels(workspace, starts, config.model.max_iterations),
        )
        children = deduplicate((*refitted, *synchronized), reverse=workspace.reverse)
        result = SoftBirths(
            tuple(child for child in children if child.k == solution.k + 1),
            emitted,
            emitted - len(starts),
            tuple(omissions),
        )
    cache[key] = result
    return result


def _row_usage_buckets(solution: FixedKSolution) -> np.ndarray:
    """Exact integer half-copy usage buckets per founder row (0/1-swap, mirror and sample-order invariant)."""
    k = solution.k
    rle = solution.bin_assignments
    if rle is not None and len(rle.seg_a) > rle.n_samples and len(rle.bin_stops) > 0:
        total_sites = int(rle.bin_stops[-1]) - int(rle.bin_starts[0])
        if total_sites > 0:
            site_copies = np.zeros(k, dtype=np.int64)
            lengths = rle.bin_stops[rle.seg_bstop - 1] - rle.bin_starts[rle.seg_bstart]
            valid_a = rle.seg_a < k
            if np.any(valid_a):
                np.add.at(site_copies, rle.seg_a[valid_a].astype(np.intp), lengths[valid_a])
            valid_b = rle.seg_b < k
            if np.any(valid_b):
                np.add.at(site_copies, rle.seg_b[valid_b].astype(np.intp), lengths[valid_b])
            return (2 * site_copies) // total_sites
    counts = np.zeros(k, dtype=np.int64)
    asg = solution.assignments
    for col in (0, 1):
        vals = asg[:, col]
        valid = vals < k
        if np.any(valid):
            np.add.at(counts, vals[valid].astype(np.intp), 1)
    return 2 * counts


def replacements(
    workspace: FixedKWorkspace,
    parent: FixedKSolution,
    births: Iterable[FixedKSolution],
    config: DiscoveryParameters,
    limit: int | None = None,
    omissions: list[dict] | None = None,
    *,
    peers: Sequence[FixedKSolution] = (),
) -> tuple[tuple[FixedKSolution, ...], int]:
    """Same-K starts: every K + 1 birth with any one row deleted, distinct by the remaining rows, taken by whole
    (birth NLL class, deleted-row usage bucket) classes (best NLL, least-used deleted rows first) while at most
    ``limit`` (default ``config.search.replacement_children_limit(parent.k)``) starts are taken. Any straddling
    class is admitted through 2 x limit starts. A larger class is omitted whole, and lower-ranked classes are
    counted separately.

    ``parent`` and ``peers``: the frozen K-founder class. Exclude all of them before admission.
    ``births``: its fitted K + 1 children (others are ignored); ``config``:
    DiscoveryParameters. Fixed-row NLL screening then retains the leading whole classes
    under ``replacement_screen_width`` before the starts are refitted (fit_panels), which updates the workspace's fit
    cache and its fit-schedule, evaluation and sweep counters. Returns (the distinct fitted K-founder children, the
    number of omitted starts). Appends whole-class omissions to ``omissions``; mutates nothing else.
    """
    width = parent.sites
    limit = config.search.replacement_children_limit(parent.k) if limit is None else int(limit)
    pool = [birth for birth in deduplicate(births, reverse=workspace.reverse) if birth.k == parent.k + 1]
    if not pool:
        return (), 0
    classes = tie_classes(
        [birth.nll for birth in pool],
        fixed_policy("discovery.replacement", _nll_quantum(pool, None), reverse=workspace.reverse).quantum(),
        content=[birth.key for birth in pool],
        reverse=workspace.reverse,
    )
    by_class: dict[int, list[int]] = {}
    for index in classes.order:
        birth_idx = int(index)
        by_class.setdefault(int(classes.classes[birth_idx]), []).append(birth_idx)
    # Deduplicate and order deleted-row panels via exact integer row ranks plus a 160-bit XOR/sum signature
    # (collision-verified in O(K)) so K*L-byte concatenated keys are never materialized or sorted in bulk.
    mask_160 = (1 << 160) - 1
    row_hashes: dict[bytes, int] = {}

    def _row_slices(key_bytes: bytes, k_rows: int) -> list[bytes]:
        if width == 0:
            return [b""] * k_rows
        return [key_bytes[i * width : (i + 1) * width] for i in range(k_rows)]

    parent_keys = {parent.key, *(peer.key for peer in peers)}
    parent_row_bytes = [_row_slices(key, parent.k) for key in parent_keys]
    birth_row_bytes = [_row_slices(birth.key, birth.k) for birth in pool]
    for rows_b in (*birth_row_bytes, *parent_row_bytes):
        for row_b in rows_b:
            if row_b not in row_hashes:
                row_hashes[row_b] = int.from_bytes(blake2b(row_b, digest_size=20).digest(), "little")
    ordered_rows = sorted(row_hashes)
    rank_of = {row_b: rank for rank, row_b in enumerate(ordered_rows)}
    hash_by_rank = [row_hashes[row_b] for row_b in ordered_rows]
    birth_ranks = [tuple(rank_of[row_b] for row_b in rows_b) for rows_b in birth_row_bytes]
    all_ranks = [*birth_ranks, *(tuple(rank_of[row_b] for row_b in rows_b) for rows_b in parent_row_bytes)]
    birth_sigs = []
    seen: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for index, ranks in enumerate(all_ranks):
        bxor = 0
        bsum = 0
        for rk in ranks:
            rh = hash_by_rank[rk]
            bxor ^= rh
            bsum = (bsum + rh) & mask_160
        if index < len(pool):
            birth_sigs.append((bxor, bsum))
        else:
            # A deletion recreating any tied parent must not occupy a proposal slot.
            seen.setdefault((bxor, bsum), []).append((index, -1))

    def _without(b_idx: int, deleted: int) -> tuple[int, ...]:
        ranks = all_ranks[b_idx]
        return ranks if deleted < 0 else ranks[:deleted] + ranks[deleted + 1 :]

    def _matches(ba: int, da: int, bb: int, db: int) -> bool:
        return _without(ba, da) == _without(bb, db)

    descriptors: list[tuple[FixedKSolution, int]] = []
    scope = f"K={parent.k} birth NLL classes"
    total_distinct = 0
    ranked_count = 0
    first_bucket = True
    stopped = False
    for cls in sorted(by_class):
        if stopped:
            for b_idx in by_class[cls]:
                ranks = birth_ranks[b_idx]
                bxor, bsum = birth_sigs[b_idx]
                for deleted in range(len(ranks)):
                    rh = hash_by_rank[ranks[deleted]]
                    sig = (bxor ^ rh, (bsum - rh) & mask_160)
                    chain = seen.get(sig)
                    if chain is not None and any(_matches(b_idx, deleted, sb, sd) for sb, sd in chain):
                        continue
                    seen.setdefault(sig, []).append((b_idx, deleted))
                    total_distinct += 1
                    ranked_count += 1
            continue
        unit: dict[tuple[int, int], list[list[int]]] = {}
        for b_idx in by_class[cls]:
            ranks = birth_ranks[b_idx]
            bxor, bsum = birth_sigs[b_idx]
            usage_buckets = _row_usage_buckets(pool[b_idx])
            for deleted in range(len(ranks)):
                rh = hash_by_rank[ranks[deleted]]
                sig = (bxor ^ rh, (bsum - rh) & mask_160)
                chain = seen.get(sig)
                if chain is not None and any(_matches(b_idx, deleted, sb, sd) for sb, sd in chain):
                    continue
                bucket = int(usage_buckets[deleted])
                uchain = unit.get(sig)
                if uchain is None:
                    unit[sig] = [[b_idx, deleted, bucket]]
                else:
                    for rec in uchain:
                        if _matches(b_idx, deleted, rec[0], rec[1]):
                            if bucket < rec[2]:
                                rec[0] = b_idx
                                rec[1] = deleted
                                rec[2] = bucket
                            break
                    else:
                        uchain.append([b_idx, deleted, bucket])
        by_bucket: dict[int, list[tuple[int, int]]] = {}
        for sig, uchain in unit.items():
            seen_chain = seen.setdefault(sig, [])
            for b_idx, deleted, bucket in uchain:
                seen_chain.append((b_idx, deleted))
                by_bucket.setdefault(bucket, []).append((b_idx, deleted))
        for bucket in sorted(by_bucket):
            items = by_bucket[bucket]
            count = len(items)
            total_distinct += count
            if stopped or (not first_bucket and len(descriptors) >= limit):
                stopped = True
                ranked_count += count
                continue
            first_bucket = False
            if len(descriptors) + count > 2 * limit:
                admitted = max(1, 2 * limit) if not descriptors else 0
                if admitted:
                    if workspace.reverse:
                        chosen_items = heapq.nlargest(admitted, items, key=lambda item: _without(item[0], item[1]))
                    else:
                        chosen_items = heapq.nsmallest(admitted, items, key=lambda item: _without(item[0], item[1]))
                    descriptors.extend((pool[b_idx], deleted) for b_idx, deleted in chosen_items)
                if omissions is not None:
                    omissions.append(
                        dict(
                            kind="tie_class_at_budget",
                            cause="replacement_tie_class_at_budget",
                            count=count - admitted,
                            scope=scope,
                            count_kind="exact",
                        )
                    )
                stopped = True
                continue
            ordered_items = sorted(items, key=lambda item: _without(item[0], item[1]), reverse=workspace.reverse)
            descriptors.extend((pool[b_idx], deleted) for b_idx, deleted in ordered_items)
    if ranked_count and omissions is not None:
        omissions.append(
            dict(
                kind="ranked_truncation",
                cause="replacement_ranked_truncation",
                count=ranked_count,
                scope=scope,
                count_kind="exact",
            )
        )
    omitted = total_distinct - len(descriptors)
    starts = [np.ascontiguousarray(np.delete(birth.haplotypes, deleted, axis=0)) for birth, deleted in descriptors]
    admitted = len(starts)
    starts = _screen_starts(workspace, starts, config.search.replacement_screen_width, "replacement", omissions)
    omitted += admitted - len(starts)
    synchronized, refitted = cast(
        tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]],
        fit_panels(workspace, starts, config.model.max_iterations),
    )
    children = deduplicate((*refitted, *synchronized), reverse=workspace.reverse)
    return tuple(child for child in children if child.k == parent.k and child.key not in parent_keys), omitted


@dataclass(frozen=True)
class OrdinaryMoves:
    """One ordinary expansion: every fitted neighbour (deaths, gauge rewires, data births),
    the K + 1 births among them, starts omitted by the generator size, and limitations."""

    children: tuple[FixedKSolution, ...] = record_field("state", dtype="tuple[FixedKSolution, ...]")
    births: tuple[FixedKSolution, ...] = record_field("state", dtype="tuple[FixedKSolution, ...]")
    omitted: int = record_field("state", dtype="int64")
    limits: tuple[str, ...] = record_field("state", dtype="tuple[str, ...]")
    omissions: tuple = record_field("state", dtype="tuple", default=())


def _ordinary_death_gauge_buckets(
    workspace: FixedKWorkspace,
    solution: FixedKSolution,
    likelihoods: np.ndarray,
    cuts: MaximumCuts,
    search: SearchParameters,
):
    """Build death and gauge candidate buckets (with death pre-screening) for one parent."""
    buckets: dict[int, list[np.ndarray]] = {-1: [], 0: []}
    omissions: list[dict] = []
    death_screened = False
    death_total = 0
    if solution.k > 1:
        # Unified exact switching-Viterbi 1-row-drop screening across all K >= 2 (no K=24->25 regime cliff, D04-15).
        raw_deaths = [
            (r, _canonical_rows(np.ascontiguousarray(np.delete(solution.haplotypes, r, axis=0))))
            for r in range(solution.k)
        ]
        by_dkey: dict[tuple[tuple[int, ...], bytes], tuple[int, np.ndarray]] = {}
        for r, start in raw_deaths:
            by_dkey.setdefault((start.shape, start.tobytes()), (r, start))
        d_order_keys = sorted(by_dkey, reverse=rev("d9p", reverse=workspace.reverse, keep=cuts.keep))
        ordered_deaths = [by_dkey[key] for key in d_order_keys]
        death_total = len(ordered_deaths)
        if death_total <= search.death_screen_width:
            buckets[-1].extend(start for _, start in ordered_deaths)
            death_screened = True
        else:
            drop_costs = death_drop_costs(workspace, solution.haplotypes)
            d_starts = [start for _, start in ordered_deaths]
            d_costs = [float(drop_costs[r]) for r, _ in ordered_deaths]
            classes = tie_classes(
                d_costs,
                fixed_policy("discovery.start_screen", workspace.quanta.nll, reverse=workspace.reverse).quantum(),
                content=[np.ascontiguousarray(start, dtype=np.int8).tobytes() for start in d_starts],
                reverse=workspace.reverse,
            )
            ordered_idx = [int(index) for index in classes.order]
            ranked_cls = [int(classes.classes[index]) for index in ordered_idx]
            kept_idx, cut = whole_class_cut(ordered_idx, ranked_cls, search.death_screen_width)
            leading = ranked_cls.count(ranked_cls[0])
            k_del = solution.k - 1
            if cut and len(kept_idx) < leading:
                _note_omission(
                    omissions,
                    "death_screen_tie_class_at_budget",
                    leading - len(kept_idx),
                    f"K={k_del} death fixed-row NLL screen",
                    kind="tie_class_at_budget",
                )
                if death_total > leading:
                    _note_omission(
                        omissions,
                        "death_screen_ranked_truncation",
                        death_total - leading,
                        f"K={k_del} death fixed-row NLL screen",
                        kind="ranked_truncation",
                    )
            elif len(kept_idx) < death_total:
                _note_omission(
                    omissions,
                    "death_screen_ranked_truncation",
                    death_total - len(kept_idx),
                    f"K={k_del} death fixed-row NLL screen",
                    kind="ranked_truncation",
                )
            kept_set = set(kept_idx)
            buckets[-1].extend(start for idx, start in enumerate(d_starts) if idx in kept_set)
            death_screened = True
        rle = solution.bin_assignments
        # Always use the site-weighted RLE assignment graph when bin_assignments exist (no switching toggle, D04-16).
        if rle is not None:
            weights = _assignment_graph_binned(
                solution.k,
                rle.bin_starts,
                rle.bin_stops,
                rle.seg_offsets,
                rle.seg_bstart,
                rle.seg_bstop,
                rle.seg_a,
                rle.seg_b,
            )
        else:
            weights = assignment_graph(solution.assignments, solution.k)
        # Retain the canonical prefix of the complete found cut family and report any truncation.
        cap = 4 * search.max_cut_ties
        partitions = gauge_cut_family(cuts, weights, solution.haplotypes, 2 * cap, omissions)
        buckets[0].extend(gauge_starts(solution, likelihoods, partitions, workspace.quanta.nll))
    unique_deaths = list(buckets[-1])
    by_gkey: dict[tuple[tuple[int, ...], bytes], np.ndarray] = {}
    for start in buckets[0]:
        value = _canonical_rows(start)
        by_gkey.setdefault((value.shape, value.tobytes()), value)
    unique_gauge = [
        by_gkey[key] for key in sorted(by_gkey, reverse=rev("d9p", reverse=workspace.reverse, keep=cuts.keep))
    ]
    return unique_deaths, unique_gauge, death_total, death_screened, omissions


def _finish_death_gauge_retained(
    workspace: FixedKWorkspace,
    unique_deaths: list[np.ndarray],
    unique_gauge: list[np.ndarray],
    death_total: int,
    death_screened: bool,
    search: SearchParameters,
    omissions: list[dict],
) -> tuple[list[np.ndarray], int]:
    """Screen death/gauge buckets and admit whole families through twice max_proposals_per_expansion."""
    total = (death_total if death_screened else len(unique_deaths)) + len(unique_gauge)
    if not death_screened:
        unique_deaths = _screen_starts(workspace, unique_deaths, search.death_screen_width, "death", omissions)
    unique_gauge = _screen_starts(workspace, unique_gauge, search.gauge_screen_width, "gauge", omissions)
    ordered = [*unique_deaths, *unique_gauge]
    classes = [-1] * len(unique_deaths) + [0] * len(unique_gauge)
    retained, _ = whole_class_cut(
        ordered,
        classes,
        search.max_proposals_per_expansion,
        omissions,
        cause="proposal",
        scope="death/gauge proposal families",
    )
    return retained, total - len(retained)


def _finalize_ordinary_moves(
    workspace: FixedKWorkspace,
    solution: FixedKSolution,
    synchronized: tuple[FixedKSolution, ...],
    refitted: tuple[FixedKSolution, ...],
    births_outcome: DataBirths | None,
    omitted: int,
    omissions: list[dict],
) -> OrdinaryMoves:
    """Assemble an OrdinaryMoves record from fitted death/gauge solutions and optional data births."""
    children: list[FixedKSolution] = list(deduplicate((*refitted, *synchronized), reverse=workspace.reverse))
    if births_outcome is not None:
        omissions.extend(births_outcome.omissions)
        children.extend(child for child in births_outcome.children if child.k == solution.k + 1)
    deduped = deduplicate(children, reverse=workspace.reverse)
    births = tuple(child for child in deduped if child.k == solution.k + 1)
    limits = tuple(dict.fromkeys(item["cause"] for item in omissions if item.get("kind") != "ranked_truncation"))
    return OrdinaryMoves(deduped, births, omitted, limits, tuple(omissions))


def ordinary_moves(
    workspace: FixedKWorkspace,
    solution: FixedKSolution,
    likelihoods: np.ndarray,
    growth: GrowthInputs,
    ceiling: int,
    cuts: MaximumCuts,
    config: DiscoveryParameters,
    counter: TieCounter | None = None,
    birth_cache: dict[bytes, DataBirths] | None = None,
) -> OrdinaryMoves:
    """Whole death and gauge proposal families, in that search-priority order, then births.

    Screen death and gauge buckets separately by fixed-row NLL, then admit whole
    families through twice max_proposals_per_expansion. Data births bypass screening.
    """
    search = config.search
    unique_deaths, unique_gauge, death_total, death_screened, omissions = _ordinary_death_gauge_buckets(
        workspace, solution, likelihoods, cuts, search
    )
    retained, omitted = _finish_death_gauge_retained(
        workspace, unique_deaths, unique_gauge, death_total, death_screened, search, omissions
    )
    synchronized, refitted = cast(
        tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]],
        fit_panels(workspace, retained, config.model.max_iterations, omissions=omissions),
    )
    births_outcome: DataBirths | None = None
    if solution.k < ceiling:
        births_outcome = data_births(
            workspace, solution, growth, config.model.max_iterations, search, counter=counter, cache=birth_cache
        )
    return _finalize_ordinary_moves(workspace, solution, synchronized, refitted, births_outcome, omitted, omissions)


def ordinary_moves_batch(
    workspace: FixedKWorkspace,
    solutions: Sequence[FixedKSolution],
    likelihoods: np.ndarray,
    growth: GrowthInputs,
    ceiling: int,
    cuts: MaximumCuts,
    config: DiscoveryParameters,
    counter: TieCounter | None = None,
    birth_cache: dict[bytes, DataBirths] | None = None,
) -> tuple[OrdinaryMoves, ...]:
    """Exact batched ordinary moves across a frozen tied parent class (F162).

    Produces the exact same per-parent ``OrdinaryMoves``, omissions, tie-counter records,
    and ``birth_cache`` entries as sequential ``ordinary_moves`` calls while pooling
    death/gauge fits and lockstep round-by-round ``data_births`` starts across all active
    parents so ``assign_batch_shared_parallel`` amortizes shared founder rows/pairs.
    """
    parents_seq = tuple(solutions)
    n_parents = len(parents_seq)
    if n_parents <= 1:
        return tuple(
            ordinary_moves(
                workspace,
                sol,
                likelihoods,
                growth,
                ceiling,
                cuts,
                config,
                counter=counter,
                birth_cache=birth_cache,
            )
            for sol in parents_seq
        )

    search = config.search
    max_iter = config.model.max_iterations

    # 1. Generate per-parent death/gauge buckets in exact parent order.
    bucket_data = [
        _ordinary_death_gauge_buckets(workspace, sol, likelihoods, cuts, search) for sol in parents_seq
    ]

    # Pre-warm gauge fixed-row NLL screening assignments across parents if any parent needs screening.
    gauge_screen_by_k: dict[int, list[np.ndarray]] = {}
    gauge_screen_seen: set[tuple] = set()
    for _, unique_gauge, _, _, _ in bucket_data:
        if len(unique_gauge) > search.gauge_screen_width:
            for start in unique_gauge:
                canon = _canonical_rows(start)
                s_key = workspace.state_key(canon)
                if s_key not in gauge_screen_seen and workspace.cached_assignment(s_key) is None:
                    gauge_screen_seen.add(s_key)
                    gauge_screen_by_k.setdefault(int(canon.shape[0]), []).append(canon)
    for k_g in sorted(gauge_screen_by_k):
        group_g = gauge_screen_by_k[k_g]
        if len(group_g) >= 2:
            fit_starts(workspace, group_g, 0)

    # Complete per-parent screening and whole-class admission.
    retained_list: list[list[np.ndarray]] = []
    omitted_list: list[int] = []
    omissions_list: list[list[dict]] = []
    for unique_deaths, unique_gauge, death_total, death_screened, omissions in bucket_data:
        retained, omitted = _finish_death_gauge_retained(
            workspace, unique_deaths, unique_gauge, death_total, death_screened, search, omissions
        )
        retained_list.append(retained)
        omitted_list.append(omitted)
        omissions_list.append(omissions)

    # Pool all uncached death/gauge starts across parents by K into one fit_families warm pass
    # before per-parent fit_panels (preserves exact per-parent collapse_budget and omissions).
    warm_by_k: dict[int, list[np.ndarray]] = {}
    warm_seen: set[tuple] = set()
    for retained in retained_list:
        for start in retained:
            rows = np.ascontiguousarray(unique_rows(np.asarray(start)), dtype=np.int64)
            s_key = workspace.state_key(rows)
            if s_key in warm_seen:
                continue
            warm_seen.add(s_key)
            fit_k = workspace.fit_key_from_state(s_key, max_iter, False)
            init_k = workspace.fit_key_from_state(s_key, 0)
            if workspace.cached_fit(fit_k) is None or workspace.cached_fit(init_k) is None:
                warm_by_k.setdefault(int(rows.shape[0]), []).append(rows)
    for k_w in sorted(warm_by_k):
        group_w = warm_by_k[k_w]
        if len(group_w) >= 2:
            fit_families(workspace, group_w, max_iter, with_initial=True)

    fitted_dg: list[tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]]] = [
        cast(
            tuple[tuple[FixedKSolution, ...], tuple[FixedKSolution, ...]],
            fit_panels(workspace, retained_list[i], max_iter, omissions=omissions_list[i]),
        )
        for i in range(n_parents)
    ]

    # 2. Lockstep batched data_births across all uncached parents with k < ceiling.
    births_results: list[DataBirths | None] = [None] * n_parents
    alias_of: dict[int, int] = {}
    seen_birth_keys: dict[bytes, int] = {}
    active_indices: list[int] = []
    for i, sol in enumerate(parents_seq):
        if sol.k >= ceiling:
            continue
        if birth_cache is not None:
            cached = birth_cache.get(sol.key)
            if cached is not None:
                births_results[i] = cached
                continue
            prev_i = seen_birth_keys.get(sol.key)
            if prev_i is not None:
                alias_of[i] = prev_i
                continue
            seen_birth_keys[sol.key] = i
        active_indices.append(i)

    if active_indices:
        # 2a. Batch-resolve uncertified parent schedule families.
        parent_families: dict[int, tuple[FixedKSolution, ...]] = {}
        uncert_by_k: dict[int, list[int]] = {}
        for i in active_indices:
            sol = parents_seq[i]
            if sol.fixed_point and workspace.certifies_fixed_point(sol.haplotypes):
                parent_families[i] = (sol,)
            else:
                uncert_by_k.setdefault(sol.k, []).append(i)
        for k_u in sorted(uncert_by_k):
            idxs = uncert_by_k[k_u]
            fams = cast(
                list[tuple[FitResult, ...]],
                fit_families(workspace, [parents_seq[i].haplotypes for i in idxs], max_iter),
            )
            for i, family in zip(idxs, fams, strict=True):
                distinct: dict[bytes, FixedKSolution] = {}
                for endpoint in family:
                    parent_sol = canonical_solution(endpoint, workspace)
                    distinct.setdefault(parent_sol.key, parent_sol)
                parent_families[i] = tuple(distinct[key] for key in sorted(distinct))

        # 2b. Prepare per-parent ranked seed groups in exact parent order.
        birth_states: list[dict[str, Any]] = []
        for i in active_indices:
            sol = parents_seq[i]
            pfam = parent_families[i]
            classes, target, budget, hard_cap, collected, cut, b_omissions = _prepare_data_births(
                workspace, pfam, sol.k, sol.sites, growth, search
            )
            birth_states.append(
                {
                    "index": i,
                    "solution": sol,
                    "parents": pfam,
                    "parent_k": sol.k,
                    "classes": classes,
                    "target": target,
                    "budget": budget,
                    "hard_cap": hard_cap,
                    "collected": collected,
                    "cut": cut,
                    "omissions": b_omissions,
                    "round_idx": 0,
                    "children": [],
                    "child_keys": set(),
                    "fitted": [],
                }
            )

        # 2c. Advance all active parents lockstep round-by-round with one pooled fit_families per K.
        running = [st for st in birth_states if st["collected"]]
        while running:
            round_groups: list[list[np.ndarray]] = []
            pooled_by_k: dict[int, list[np.ndarray]] = {}
            pooled_map: dict[tuple, tuple[int, int]] = {}
            for st in running:
                pfam = st["parents"]
                descriptors = st["collected"][st["round_idx"]]
                group = [
                    _canonical_rows(
                        np.vstack(
                            (pfam[parent_index].haplotypes, np.frombuffer(key, dtype=np.int8).astype(np.int64)[None, :])
                        )
                    )
                    for _, parent_index, key in descriptors
                ]
                round_groups.append(group)
                for start in group:
                    s_key = workspace.state_key(start)
                    if s_key not in pooled_map:
                        k_s = int(start.shape[0])
                        bucket = pooled_by_k.setdefault(k_s, [])
                        pooled_map[s_key] = (k_s, len(bucket))
                        bucket.append(start)

            fitted_by_k: dict[int, list[tuple[FitResult, ...]]] = {
                k_s: cast(list[tuple[FitResult, ...]], fit_families(workspace, pooled_by_k[k_s], max_iter))
                for k_s in sorted(pooled_by_k)
            }
            canon_cache: dict[tuple[int, int], FixedKSolution] = {}
            next_running: list[dict[str, Any]] = []
            for st, group in zip(running, round_groups, strict=True):
                children = st["children"]
                child_keys = st["child_keys"]
                for start in group:
                    k_s, pos = pooled_map[workspace.state_key(start)]
                    for fit in fitted_by_k[k_s][pos]:
                        c_key = (id(fit[1]), int(fit[4]))
                        child = canon_cache.get(c_key)
                        if child is None:
                            child = canonical_solution(fit, workspace)
                            canon_cache[c_key] = child
                        if has_distinct_rows(child):
                            children.append(child)
                            child_keys.add(child.key)
                st["fitted"].extend(group)
                st["round_idx"] += 1
                if (
                    len(child_keys) < st["target"]
                    and len(st["fitted"]) < st["budget"]
                    and st["round_idx"] < len(st["collected"])
                ):
                    next_running.append(st)
            running = next_running

        # 2d. Finalize counter.note, fallbacks, and birth_cache in exact parent order.
        for st in birth_states:
            births_results[st["index"]] = _finalize_data_births(
                workspace,
                st["solution"],
                st["parent_k"],
                st["classes"],
                st["target"],
                st["budget"],
                st["hard_cap"],
                st["collected"],
                st["cut"],
                st["omissions"],
                st["children"],
                st["child_keys"],
                st["fitted"],
                counter,
                birth_cache,
            )

        for dst_i, src_i in alias_of.items():
            births_results[dst_i] = births_results[src_i]

    # 3. Assemble per-parent OrdinaryMoves in exact parent order.
    return tuple(
        _finalize_ordinary_moves(
            workspace,
            parents_seq[i],
            fitted_dg[i][0],
            fitted_dg[i][1],
            births_results[i],
            omitted_list[i],
            omissions_list[i],
        )
        for i in range(n_parents)
    )
