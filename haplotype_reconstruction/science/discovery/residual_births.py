"""Soft-residual birth candidates of a complete panel (the search's residual phase).

Owns: the soft-residual records and their dominant-partner routes, the level-wise HDBSCAN* used for residual and
K = 1 grouping, residual grouping with its edge-clique cover, the soft consensus with its emission order, and the
population-half hardening rules shared with moves.py.
Must not: fit or score panels, read storage, the environment (the clique statistics are an explicit
BlockDiagnostics option) or a clock, or log.
Method: docs/methods/discovery.md, units di11 and di17-di19.
Identity: global groups first, then the sorted partner routes, merged in source order; emission order as below;
``max_cluster_hamming`` bounds group diameter after lifting. Alternative-group and size-class budgets bound admission.

For a fitted complete panel, each sample's diplotype posterior over unordered row pairs (a softmax of summed
log genotype likelihoods, uniform pair prior) gives each row an expected copy count. Every row with at least
``min_soft_responsibility`` expected copies in a sample is subtracted from that sample: the residual strand's
ALT probability is P(GL | subtracted allele + residual allele), normalized over the residual allele. Residual
strands are called at ``residual_call_probability`` and clustered by missing-aware Hamming distance, globally
and within each (subtracted row, dominant partner) route. Groups include level-wise HDBSCAN clusters and an
edge clique cover of noise, wider clusters and tied stragglers of multi-way merges. Above the landmark budget
the distance bound applies to anchors. Lifted members can be farther apart. Each consensus pools
responsibility-weighted log odds with one capped vote
per sample. Emission requires distinct and effective sample support, sufficient call coverage and no duplicate
of the panel or an earlier emission. Emission order is decreasing distinct-sample support, then the hardened
0/1 row (> 1/2 is ALT, with the population ALT fraction deciding within the ``probability`` band), then source
order. This prefers the better-supported row when near-duplicates compete. Every record enters all
dominant-partner routes within the relative ``probability`` band of its largest partner mass. It remains one
global observation with its weight counted once within each route. Candidates are soft ALT probabilities; the
search hardens them into birth starts and its panel score decides.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from hashlib import blake2b
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import bounded_team, kernel
from haplotype_reconstruction.core.numerics import expansion_sum as _accurate_sum
from haplotype_reconstruction.core.parameters import require_int
from haplotype_reconstruction.core.ties import conv_key, rev, tie_quantum

from ._cliques import lift_groups, screened_components
from .diagnostics import BlockDiagnostics
from .parameters import (
    LOG_ODDS_MAX,
    LOG_ODDS_MIN,
    MAX_LANDMARK_BUDGET,
    MAX_TIED_PARTNER_ROUTES,
    RESIDUAL_GEOMETRY_SLACK,
    ResidualBirthParameters,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from haplotype_reconstruction.core.ties import TieCounter

    from .fixed_k.workspace import FixedKWorkspace

__all__ = [
    "ResidualInputs",
    "soft_candidates",
    "sample_sum",
    "scalar_log_floored",
    "allele_lean",
    "cell_alt_fraction",
    "alt_fraction_rule",
    "alt_fraction_families",
    "half_band_rows",
    "hardening_fallback",
    "hardening_fallbacks",
    "note_band",
    "exact_density_labels",
    "level_density_cluster",
    "level_hierarchy",
    "level_density_labels",
]

# Supported lazy overloads for the declared kernel routes.


def _ro_view(array: np.ndarray, dtype) -> np.ndarray:
    """Zero-copy read-only C-contiguous view for single-overload kernel dispatch."""
    view = np.ascontiguousarray(array, dtype=dtype).view()
    view.flags.writeable = False
    return view


# Probability-kind bands govern the dominant-partner choice (relative to max(1, mass)), record weights and
# effective support. Values within the band of a threshold count as exactly at that threshold, which passes,
# including symmetric masses at 1/2 and effective support at 1.5.
PARTNER_BAND = tie_quantum(0.0, "probability")
MASS_BAND = tie_quantum(0.0, "probability")
# Values within this band of 1/2 count as 1/2. A consensus in the band uses the population ALT fraction; a
# population fraction also in the band takes the exact-equality decision: REF for "> 1/2", ALT for ">= 1/2".
# REF and ALT are here the alleles 0 and 1 of the block's presentation (presentation.py): 0 is the cohort-major
# allele, and a site whose cohort is balanced is coded by its first leaning sample, so neither default reads the
# input's REF/ALT label.
HALF_BAND = tie_quantum(0.0, "probability")


def note_band(counter: TieCounter | None, kind: str, values: ArrayLike, threshold: float, band: float) -> None:
    """Count one batch of threshold decisions for the stage records (counter: core.ties.TieCounter or None):
    decisions = the values compared, inside_tie = those strictly inside the band (0 < |value - threshold| <= band:
    where the band, not the exact comparison, decided)."""
    if counter is None:
        return
    values = np.asarray(values, dtype=np.float64)
    distance = np.abs(values - threshold)
    counter.add_counts(
        kind, decisions=int(values.size), inside_tie=int(np.count_nonzero((distance > 0.0) & (distance <= band)))
    )


def half_band_rows(values: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Binary rows of probabilities: > 1/2 is 1, < 1/2 is 0; within HALF_BAND of 1/2 the
    ``fallback`` row (broadcast) decides."""
    values = np.asarray(values, dtype=np.float64)
    rows = values > 0.5
    tied = np.abs(values - 0.5) <= HALF_BAND
    rows[tied] = np.broadcast_to(fallback, rows.shape)[tied]
    return rows


def alt_fraction_rule(
    population_alt: ArrayLike, at_half: bool, *, reverse: bool = False, keep: tuple[str, ...] = ()
) -> np.ndarray:
    """population ALT fraction > 1/2 (outside the band); within HALF_BAND of 1/2: ``at_half`` (a binary default
    state: the opposite under reversed conventions)."""
    population_alt = np.asarray(population_alt, dtype=np.float64)
    rows = population_alt > 0.5
    rows[np.abs(population_alt - 0.5) <= HALF_BAND] = (
        (not at_half) if rev("d8s", reverse=reverse, keep=keep) else bool(at_half)
    )
    return rows


def alt_fraction_families(
    population_alt: ArrayLike, at_half: bool, *, reverse: bool = False, keep: tuple[str, ...] = ()
) -> tuple[np.ndarray, ...]:
    """Both coherent hardenings of population-half ties, or one untied row.

    The convention only orders this complete two-member proposal family; tied
    sites are not independently enumerated. Callers deduplicate resulting starts.
    """
    first = alt_fraction_rule(population_alt, at_half, reverse=reverse, keep=keep)
    tied = np.abs(np.asarray(population_alt, dtype=np.float64) - 0.5) <= HALF_BAND
    if not np.any(tied):
        return (first,)
    second = first.copy()
    second[tied] = ~second[tied]
    return first, second


@kernel(overloads="f64[2]", cache=True, nogil=True)
def _sample_sum_2d(values):
    result = np.empty(values.shape[1], dtype=np.float64)
    for column in range(values.shape[1]):
        result[column] = _accurate_sum(values[:, column])
    return result


def sample_sum(values: np.ndarray) -> np.ndarray:
    """Accurately sum the sample axis, matching math.fsum of each column."""
    values = np.asarray(values, dtype=np.float64)
    return _sample_sum_2d(values.reshape((values.shape[0], -1))).reshape(values.shape[1:])


def allele_lean(likelihoods: np.ndarray) -> np.ndarray:
    """float64[...]: x - 1/2 of every cell of float64[..., 3] genotype likelihoods of any positive scale, x the
    cell's expected ALT-allele fraction under its normalised likelihoods, (L1 / 2 + L2) / (L0 + L1 + L2):
    (L2 - L0) / (2 ((L0 + L2) + L1)). The likelihoods the search scores are outlier-mixed and do not sum to 1
    (science.shared.observation.mix_likelihoods), so the fraction is normalised here. Exchanging a cell's alleles
    negates its lean exactly (the same operations on exchanged operands), and a cell with L0 == L2 (every
    unobserved cell) has lean exactly 0."""
    hom_ref, het, hom_alt = likelihoods[..., 0], likelihoods[..., 1], likelihoods[..., 2]
    denom = 2.0 * ((hom_ref + hom_alt) + het)
    return np.divide(hom_alt - hom_ref, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0.0)


def cell_alt_fraction(likelihoods: np.ndarray) -> np.ndarray:
    """float64[...]: every cell's expected ALT-allele fraction under its normalised likelihoods (1/2 + allele_lean),
    the probability the population-half and consensus hardening rules compare with 1/2."""
    return 0.5 + allele_lean(likelihoods)


def hardening_fallback(likelihoods: np.ndarray, *, reverse: bool = False, keep: tuple[str, ...] = ()) -> np.ndarray:
    """ALT/REF row hardening uses the population ALT fraction when within HALF_BAND of 1/2; a population fraction
    within HALF_BAND of 1/2 chooses ALT under the >= 1/2 rule."""
    if len(likelihoods) == 0:
        marginal = np.full(likelihoods.shape[1], 0.5, dtype=np.float64)
    else:
        marginal = sample_sum(cell_alt_fraction(likelihoods)) / len(likelihoods)
    return alt_fraction_rule(marginal, True, reverse=reverse, keep=keep)


def hardening_fallbacks(
    likelihoods: np.ndarray, *, reverse: bool = False, keep: tuple[str, ...] = ()
) -> tuple[np.ndarray, ...]:
    """Complete population-half fallback family for soft proposal starts."""
    if len(likelihoods) == 0:
        marginal = np.full(likelihoods.shape[1], 0.5, dtype=np.float64)
    else:
        marginal = sample_sum(cell_alt_fraction(likelihoods)) / len(likelihoods)
    return alt_fraction_families(marginal, True, reverse=reverse, keep=keep)


# Residual kernels use scalar math.log / math.exp, element-wise arithmetic and fixed-order sums. NumPy can
# select CPU-dependent SIMD ufunc paths with different rounding; scalar evaluation keeps residual candidates
# independent of those paths. Discovery makes no BLAS calls.
@kernel(overloads="f64[1]|f64[2]|f64[3], f64", cache=True, nogil=True)
def scalar_log_floored(values, floor):
    """float64 array of log(max(value, floor)) for a C-contiguous float64 array (C library scalar log)."""
    flat = values.reshape(-1)
    out = np.empty(flat.size, dtype=np.float64)
    for index in range(flat.size):
        value = flat[index]
        out[index] = math.log(value if value > floor else floor)
    return out.reshape(values.shape)


@kernel(overloads="f64[1], b[1], f64", cache=True, nogil=True)
def _logistic_confident_where(total, observed, call_probability):
    """ALT probability 1 / (1 + exp(-total)) where observed (0.5 elsewhere) and 0/1-swap-symmetric
    C^1 smoothstep site confidence across ``[max(0.5, call_probability - 0.10), call_probability]`` (D04-47)."""
    n_sites = total.shape[0]
    out = np.full(n_sites, 0.5, dtype=np.float64)
    lo_p = call_probability - 0.10
    if lo_p < 0.5:
        lo_p = 0.5
    span_p = call_probability - lo_p
    confident = 0.0
    for site in range(n_sites):
        if observed[site]:
            value = total[site]
            if value >= 0.0:
                p_major = 1.0 / (1.0 + math.exp(-value))
                out[site] = p_major
            else:
                p_major = 1.0 / (1.0 + math.exp(value))
                exponential = math.exp(value)
                out[site] = exponential / (1.0 + exponential)
            if p_major >= call_probability:
                confident += 1.0
            elif span_p > 0.0 and p_major > lo_p:
                u = (p_major - lo_p) / span_p
                confident += u * u * (3.0 - 2.0 * u)
    return out, (confident / float(n_sites) if n_sites > 0 else 0.0)


@kernel(overloads="f64[2]:?, f64[1]", cache=True, nogil=True)
def _prim_mst(distance, core):
    """Exact O(n^2) Prim's MST on mutual reachability max(distance[i, j], core[i], core[j])."""
    n = distance.shape[0]
    first = np.empty(n - 1, dtype=np.int64)
    second = np.empty(n - 1, dtype=np.int64)
    weight = np.empty(n - 1, dtype=np.float64)
    in_tree = np.zeros(n, dtype=np.bool_)
    cur_dist = np.full(n, np.inf, dtype=np.float64)
    cur_src = np.zeros(n, dtype=np.int64)
    current = 0
    in_tree[0] = True
    for step in range(n - 1):
        ci = core[current]
        best_node = -1
        best_dist = np.inf
        fallback_node = -1
        for j in range(n):
            if in_tree[j]:
                continue
            if fallback_node < 0:
                fallback_node = j
            d = distance[current, j]
            if ci > d:
                d = ci
            cj = core[j]
            if cj > d:
                d = cj
            if d < cur_dist[j]:
                cur_dist[j] = d
                cur_src[j] = current
            dj = cur_dist[j]
            if dj < best_dist:
                best_dist = dj
                best_node = j
        if best_node < 0:
            best_node = fallback_node
            best_dist = cur_dist[best_node]
        first[step] = cur_src[best_node]
        second[step] = best_node
        weight[step] = best_dist
        in_tree[best_node] = True
        current = best_node
    return first, second, weight


@kernel(overloads="f64[2], f64[1], f64", cache=True, nogil=True)
def _weighted_core_distances(distance, weights, target_w):
    """Exact weighted k-NN core distance per column without per-column Python dispatch."""
    n = distance.shape[0]
    core = np.empty(n, dtype=np.float64)
    col_buf = np.empty(n, dtype=np.float64)
    for col in range(n):
        for row in range(n):
            col_buf[row] = distance[row, col]
        order = np.argsort(col_buf)
        cum = 0.0
        hit = n - 1
        for k in range(n):
            cum += weights[order[k]]
            if cum >= target_w:
                hit = k
                break
        core[col] = col_buf[order[hit]]
    return core


def exact_density_labels(
    distance: np.ndarray,
    min_cluster_size: int,
    min_samples: int,
    allow_single_cluster: bool,
    *,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """int64 density-cluster labels (-1 = noise) of a precomputed float64 distance matrix that depend neither on
    the order of the records nor on the order of equal-weight links: :func:`level_density_cluster`."""
    return level_density_cluster(distance, min_cluster_size, min_samples, allow_single_cluster, weights=weights)[0]


def level_density_cluster(
    distance: np.ndarray,
    min_cluster_size: int,
    min_samples: int,
    allow_single_cluster: bool,
    *,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    """(labels int64[n], stragglers bool[n], tree_groups) of level-wise HDBSCAN* on a precomputed float64 distance matrix.

    Mutual reachability uses the distance to the min_samples-th nearest record and a minimum spanning tree
    (precomputed metric, alpha 1) computed directly by exact Prim's algorithm (:func:`_prim_mst`). The hierarchy
    merges all links of one weight simultaneously, as in HDBSCAN* (Campello, Moulavi and Sander 2013; Campello
    et al. 2015). Thus each level is the connected components of links up to that weight, independent of binary
    merge order (:func:`level_density_labels`). Stragglers are points whose grouping a binary merge order would
    decide; :func:`_cluster` offers them as alternative groups. Optional ``weights`` (positive float64[n] sample
    multiplicities per anchor) make landmark-weighted HDBSCAN* exact for duplicates and smooth across the
    landmark budget (D04-02, D04-03).
    """
    mcs = int(min_cluster_size)
    if mcs < 2:
        raise ValueError(f"min_cluster_size must be at least 2; got {min_cluster_size}")
    distance = np.ascontiguousarray(distance, dtype=np.float64)
    n = distance.shape[0]
    w_arr = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.zeros(0, dtype=np.bool_), []
    if n == 1:
        if w_arr is not None and float(w_arr[0]) >= mcs - 1e-12:
            if allow_single_cluster:
                return np.array([0], dtype=np.int64), np.zeros(1, dtype=np.bool_), [(0,)]
            return np.array([-1], dtype=np.int64), np.zeros(1, dtype=np.bool_), [(0,)]
        return np.full(1, -1, dtype=np.int64), np.zeros(1, dtype=np.bool_), []
    if w_arr is None:
        neighbours = max(1, min(n - 1, int(min_samples)))
        if neighbours == 1:
            # Symmetric nonnegative distances, zero diagonal: each endpoint's nearest other distance is <= their
            # mutual distance, so mutual reachability leaves every off-diagonal entry unchanged.
            core = np.full(n, -np.inf, dtype=np.float64)
        else:
            # Copy just the core vector so the partition's dense backing array dies before Prim's MST.
            core = np.ascontiguousarray(np.partition(distance, neighbours, axis=0)[neighbours], dtype=np.float64)
    else:
        if int(min_samples) <= 1:
            core = np.full(n, -np.inf, dtype=np.float64)
        else:
            total_w = float(np.sum(w_arr))
            target_w = min(total_w, float(int(min_samples) + 1)) - 1e-12
            core = _weighted_core_distances(distance, w_arr, float(target_w))
    first, second, weight = _prim_mst(distance, core)
    return level_density_labels(
        n, first, second, weight, mcs, bool(allow_single_cluster), weights=w_arr, core=core
    )


def _level_hierarchy_tree(
    n: int, first: np.ndarray, second: np.ndarray, weight: np.ndarray
) -> tuple[list[list[int]], list[float]]:
    """O(n log n) non-binary single-linkage tree without materialising O(n^2) member lists."""
    parent = list(range(n))

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    component = list(range(n))
    children: list[list[int]] = []
    level: list[float] = []
    weight = np.asarray(weight, dtype=np.float64)
    order = np.argsort(weight, kind="stable")
    n_edges = len(order)
    first_list = first.tolist()
    second_list = second.tolist()
    weight_list = weight.tolist()
    order_list = order.tolist()
    start = 0
    while start < n_edges:
        value = weight_list[order_list[start]]
        stop = start + 1
        while stop < n_edges and weight_list[order_list[stop]] == value:
            stop += 1
        previous: dict[int, int] = {}
        for idx in order_list[start:stop]:
            a = first_list[idx]
            b = second_list[idx]
            previous[a] = component[find(a)]
            previous[b] = component[find(b)]
        for idx in order_list[start:stop]:
            root_a = find(first_list[idx])
            root_b = find(second_list[idx])
            if root_a != root_b:
                parent[root_b] = root_a
        groups: dict[int, set[int]] = {}
        for point, old in previous.items():
            groups.setdefault(find(point), set()).add(old)
        for root, olds_set in groups.items():
            node = n + len(children)
            children.append(sorted(olds_set))
            level.append(float(value))
            component[root] = node
        start = stop
    return children, level


def level_hierarchy(
    n: int, first: np.ndarray, second: np.ndarray, weight: np.ndarray
) -> tuple[list[list[int]], list[float], list[list[int]]]:
    """The non-binary single-linkage hierarchy of a spanning tree on n points (edge i joins first[i] and second[i] at
    weight[i]): all edges of one weight are merged at once, so each node is a connected component of the edges of at
    most its weight, independent of the edge order. Returns (children, level, members) of the merge nodes; node n + i
    is the i-th (children: its component ids, a point index or a node id; level: its weight; members: its points);
    the last node is the root."""
    children, level = _level_hierarchy_tree(n, first, second, weight)
    members: list[list[int]] = []
    for olds in children:
        members.append([p for old in olds for p in (members[old - n] if old >= n else (old,))])
    return children, level, members


def level_density_labels(
    n: int,
    first: np.ndarray,
    second: np.ndarray,
    weight: np.ndarray,
    min_cluster_size: int,
    allow_single_cluster: bool,
    *,
    weights: np.ndarray | None = None,
    core: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    """HDBSCAN* labels on the non-binary hierarchy of a spanning tree (:func:`level_hierarchy`).

    Condensed tree, top down: a cluster that splits at lambda = 1/weight (inf at weight 0) into components makes
    those with at least min_cluster_size points child clusters (born at lambda) when at least two qualify; otherwise
    it persists as its qualifying component, if any, and the points of the other components fall out at lambda. With
    two components this is the standard binary HDBSCAN* rule. Stability of a cluster: sum over its rows of
    (lambda - lambda_birth) x size (points and child clusters; the root is born at 0), summed exactly (math.fsum), so
    no order enters. Excess of mass bottom up: a cluster whose children's (updated) stabilities sum to more than its
    own is replaced by them; otherwise its descendants are dropped; the root takes part only with
    allow_single_cluster, and then labels only its points that fall out at its largest lambda. A point takes the
    selected cluster nearest above where it falls out (-1 if none). Clusters are numbered by their smallest member.
    Returns (labels int64[n], stragglers bool[n], tree_groups): tree_groups are the member sets (sorted tuples, at
    least two points or weighted mass >= 2) of every cluster of the condensed tree, selected or not; stragglers are
    the points of the small components of a node where at least three components merge at one weight, at least one of
    them big and at least two small, i.e. the points whose grouping a binary merge order would decide (pair-ups of
    tied small components).
    """
    mcs = int(min_cluster_size)
    if mcs < 2:
        raise ValueError(f"min_cluster_size must be at least 2; got {min_cluster_size}")
    w_arr = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    children, level = _level_hierarchy_tree(n, first, second, weight)
    stragglers = np.zeros(n, dtype=np.bool_)
    if not children:
        return np.full(n, -1, dtype=np.int64), stragglers, []

    w_list = None if w_arr is None else w_arr.tolist()
    node_size = [1.0] * n if w_list is None else list(w_list)
    if w_list is None:
        for ch in children:
            node_size.append(float(sum(node_size[c] for c in ch)))
    else:
        for ch in children:
            node_size.append(math.fsum(node_size[c] for c in ch))

    def collect_points(component: int) -> list[int]:
        if component < n:
            return [component]
        out: list[int] = []
        sub = [component]
        while sub:
            cur = sub.pop()
            if cur < n:
                out.append(cur)
            else:
                sub.extend(children[cur - n])
        return out

    def _safe_fsum(values: list[float]) -> float:
        for val in values:
            if math.isinf(val):
                return math.inf
        return math.fsum(values)

    terms: list[list[float]]
    child_clusters: list[list[int]]
    cluster_parent, birth, terms, child_clusters = [-1], [0.0], [[]], [[]]
    # (cluster, lambda) where each point falls out; every point falls out once before it is read.
    fall: list[Any] = [None] * n
    root_lambdas = []
    stack = [(n + len(children) - 1, 0)]
    while stack:
        node, cluster = stack.pop()
        if node < n:
            assert w_list is not None
            c_val = 0.0 if core is None else float(core[node])
            lam_leaf = math.inf if c_val <= 0.0 else 1.0 / c_val
            if lam_leaf < birth[cluster]:
                lam_leaf = birth[cluster]
            fall[node] = (cluster, lam_leaf)
            terms[cluster].append(
                0.0 if lam_leaf == birth[cluster] else (lam_leaf - birth[cluster]) * w_list[node]
            )
            if cluster == 0:
                root_lambdas.append(lam_leaf)
            continue
        value = level[node - n]
        lam = math.inf if value <= 0.0 else 1.0 / value
        components = children[node - n]
        if w_list is None:
            big = [c for c in components if c >= n and node_size[c] >= mcs]
            small = [c for c in components if c < n or node_size[c] < mcs]
        else:
            thresh = mcs - 1e-12
            big = [c for c in components if node_size[c] >= thresh]
            small = [c for c in components if node_size[c] < thresh]
        if len(big) >= 2:
            for component in big:
                child = len(birth)
                cluster_parent.append(cluster)
                birth.append(lam)
                terms.append([])
                child_clusters.append([])
                child_clusters[cluster].append(child)
                terms[cluster].append(
                    0.0 if lam == birth[cluster] else (lam - birth[cluster]) * node_size[component]
                )
                if cluster == 0:
                    root_lambdas.append(lam)
                stack.append((component, child))
        elif len(big) == 1:
            stack.append((big[0], cluster))
        else:
            small = components
        is_straggler_split = bool(big) and len(components) >= 3 and len(small) >= 2
        if is_straggler_split:
            # The cluster continues through a big component while several small ones fall out at one lambda: a
            # binary merge order could pair those up into clusters of their own (zero-lifetime leaves that the
            # excess of mass can select) -- the tie-dependent resolutions. Where no component is big, such pairs
            # never beat their parent, so nothing depends on the order.
            for component in small:
                for point in collect_points(component):
                    stragglers[point] = True
                    fall[point] = (cluster, lam)
                    pw = 1.0 if w_list is None else w_list[point]
                    terms[cluster].append(0.0 if lam == birth[cluster] else (lam - birth[cluster]) * pw)
                    if cluster == 0:
                        root_lambdas.append(lam)
        else:
            for component in small:
                for point in collect_points(component):
                    fall[point] = (cluster, lam)
                    pw = 1.0 if w_list is None else w_list[point]
                    terms[cluster].append(0.0 if lam == birth[cluster] else (lam - birth[cluster]) * pw)
                    if cluster == 0:
                        root_lambdas.append(lam)
    n_clusters = len(birth)
    stability = [_safe_fsum(values) for values in terms]
    candidates = list(range(n_clusters - 1, -1 if allow_single_cluster else 0, -1))
    selected = [False] * n_clusters
    for cluster in candidates:
        selected[cluster] = True
    # ``subtree`` holds a stability sum here and cluster-member lists below.
    subtree: Any
    for cluster in candidates:
        subtree = _safe_fsum([stability[child] for child in child_clusters[cluster]])
        if subtree > stability[cluster]:
            selected[cluster] = False
            stability[cluster] = subtree
        else:
            below = list(child_clusters[cluster])
            while below:
                descendant = below.pop()
                selected[descendant] = False
                below.extend(child_clusters[descendant])
    root_cutoff = max(root_lambdas) if root_lambdas else math.inf
    assigned = [-1] * n
    for point in range(n):
        cluster, lam = fall[point]
        while cluster != -1 and not selected[cluster]:
            cluster = cluster_parent[cluster]
        if cluster > 0 or (cluster == 0 and lam >= root_cutoff):
            assigned[point] = cluster
    first_member = {}
    for point in range(n):
        if assigned[point] != -1 and assigned[point] not in first_member:
            first_member[assigned[point]] = point
    # dict.get is total here (keys of the same dict); its stub admits None.
    rank = {cluster: index for index, cluster in enumerate(sorted(first_member, key=first_member.get))}  # type: ignore[arg-type]
    subtree = [[] for _ in range(n_clusters)]
    for point in range(n):
        cluster = fall[point][0]
        while cluster != -1:
            subtree[cluster].append(point)
            cluster = cluster_parent[cluster]
    if w_arr is None:
        tree_groups = sorted(tuple(members) for members in subtree if len(members) >= 2)
    else:
        tree_groups = sorted(
            tuple(members)
            for members in subtree
            if len(members) >= 2 or (len(members) == 1 and float(w_arr[members[0]]) >= 2.0 - 1e-12)
        )
    return np.array([rank[c] if c != -1 else -1 for c in assigned], dtype=np.int64), stragglers, tree_groups


# Residual strand hard-call sentinel.
_UNCALLED = -1
# Residual log odds use log(ALT mass) - log(REF mass), symmetrically clipped to [-LOG_ODDS_MAX, +LOG_ODDS_MAX]
# so REF and ALT extreme evidence carry equal magnitude under 0/1 allele swap. Computing from the two masses
# avoids cancellation in 1 - p when p is near one, which can move near-cancelling consensus sites.
_LOG_ODDS_MAX = LOG_ODDS_MAX
_LOG_ODDS_MIN = LOG_ODDS_MIN
# Maximum entries retained in one search's exact residual-clustering memo (eviction changes work only).
_MAX_CLUSTER_CACHE_ENTRIES = 256


class ResidualInputs:
    """Evidence-only inputs of one block: likelihood (unobserved cells exactly 1/3), optional shared
    ``FixedKWorkspace`` (for fast chunk-table diplotype responsibilities without duplicating the
    3-D log-likelihood array), the observation mask, and exact caches of residual clusterings."""

    def __init__(
        self,
        likelihood: np.ndarray,
        observed: np.ndarray,
        *,
        reverse: bool = False,
        keep: tuple[str, ...] = (),
        diagnostics: BlockDiagnostics | None = None,
        workspace: FixedKWorkspace | None = None,
    ) -> None:
        self.reverse = reverse
        self.keep = tuple(keep)
        self.diagnostics = diagnostics
        self.workspace = workspace
        self.likelihood = np.ascontiguousarray(likelihood, dtype=np.float64)
        self._log_likelihood: np.ndarray | None = None
        self.observed = np.ascontiguousarray(observed, dtype=np.bool_)
        self.cluster_cache: OrderedDict[Any, Any] = OrderedDict()
        self.landmark_cache: dict = {}

    @property
    def log_likelihood(self) -> np.ndarray:
        if self._log_likelihood is None:
            if self.workspace is not None:
                self._log_likelihood = self.workspace.log_probs
            else:
                self._log_likelihood = scalar_log_floored(self.likelihood, np.finfo(np.float64).tiny)
        return self._log_likelihood


@kernel(overloads="f64[3]:ro, i64[2]:ro, i64[1]:ro, i64[1]:ro", cache=True, parallel=True, nogil=True)
def _diplotype_responsibility_kernel(log_likelihood, haplotypes, pair_i, pair_j):
    """Fused C-contiguous sample-parallel diplotype responsibility without 3D temporaries."""
    n_samples = log_likelihood.shape[0]
    n_pairs = pair_i.shape[0]
    n_sites = haplotypes.shape[1]
    responsibility = np.empty((n_samples, n_pairs), dtype=np.float64)
    for sample_index in prange(n_samples):
        row_max = -np.inf
        for pair_index in range(n_pairs):
            a = pair_i[pair_index]
            b = pair_j[pair_index]
            acc = 0.0
            for site_index in range(n_sites):
                genotype = haplotypes[a, site_index] + haplotypes[b, site_index]
                acc += log_likelihood[sample_index, site_index, genotype]
            responsibility[sample_index, pair_index] = acc
            if acc > row_max:
                row_max = acc
        total = 0.0
        for pair_index in range(n_pairs):
            value = math.exp(responsibility[sample_index, pair_index] - row_max)
            responsibility[sample_index, pair_index] = value
            total += value
        for pair_index in range(n_pairs):
            responsibility[sample_index, pair_index] /= total
    return responsibility


@kernel(
    overloads="f64[2]:ro, f64[2], f64[2], i32[2], i32[2], i64[1]:ro, i64[1]:ro, i64",
    cache=True, parallel=True, nogil=True,
)
def _diplotype_responsibility_tiled(c0b, d_tab, w_tab, row_slots_t, pair_slots_t, pair_i, pair_j, k):
    """Sample-tiled (TILE=32) diplotype responsibility contracting via shared PatternTables."""
    n_samples = c0b.shape[0]
    n_bins = c0b.shape[1]
    n_chunks = row_slots_t.shape[0]
    n_pairs = pair_i.shape[0]
    resp = np.empty((n_samples, n_pairs), dtype=np.float64)
    tile_size = 32
    n_tiles = (n_samples + tile_size - 1) // tile_size

    for tile in prange(n_tiles):
        s0 = tile * tile_size
        s_len = tile_size if s0 + tile_size <= n_samples else n_samples - s0
        f_d1 = np.empty((k, tile_size), dtype=np.float64)
        acc_p = np.empty((n_pairs, tile_size), dtype=np.float64)
        base = np.empty(tile_size, dtype=np.float64)
        row_max = np.empty(tile_size, dtype=np.float64)
        row_tot = np.empty(tile_size, dtype=np.float64)
        inv_tot = np.empty(tile_size, dtype=np.float64)
        for u in range(s_len):
            b_acc = 0.0
            s = s0 + u
            for b in range(n_bins):
                b_acc += c0b[s, b]
            base[u] = b_acc
        for r in range(k):
            for u in range(s_len):
                f_d1[r, u] = 0.0
        for c in range(n_chunks):
            r_sl = row_slots_t[c]
            for r in range(k):
                sl = r_sl[r]
                if sl != 0:
                    d_row = d_tab[sl]
                    for u in range(s_len):
                        f_d1[r, u] += d_row[s0 + u]
        for p in range(n_pairs):
            fi = pair_i[p]
            fj = pair_j[p]
            for u in range(s_len):
                acc_p[p, u] = base[u] + f_d1[fi, u] + f_d1[fj, u]
        for c in range(n_chunks):
            p_sl = pair_slots_t[c]
            for p in range(n_pairs):
                sl = p_sl[p]
                if sl != 0:
                    w_row = w_tab[sl]
                    for u in range(s_len):
                        acc_p[p, u] += w_row[s0 + u]
        for u in range(s_len):
            row_max[u] = acc_p[0, u]
            row_tot[u] = 0.0
        for p in range(1, n_pairs):
            for u in range(s_len):
                v = acc_p[p, u]
                if v > row_max[u]:
                    row_max[u] = v
        for p in range(n_pairs):
            for u in range(s_len):
                v = math.exp(acc_p[p, u] - row_max[u])
                acc_p[p, u] = v
                row_tot[u] += v
        for u in range(s_len):
            inv_tot[u] = 1.0 / row_tot[u]
        for p0 in range(0, n_pairs, tile_size):
            p1 = p0 + tile_size if p0 + tile_size <= n_pairs else n_pairs
            for u in range(s_len):
                s = s0 + u
                inv_u = inv_tot[u]
                for p in range(p0, p1):
                    resp[s, p] = acc_p[p, u] * inv_u
    return resp


def _diplotype_responsibility(log_likelihood, haplotypes, pair_i, pair_j, workspace: FixedKWorkspace | None = None):
    """float64[N, pairs] posterior of each sample over the unordered row pairs (uniform prior)."""
    n_samples = workspace.samples if workspace is not None else log_likelihood.shape[0]
    n_pairs = len(pair_i)
    if n_pairs == 0 or n_samples == 0:
        return np.empty((n_samples, n_pairs), dtype=np.float64)
    if n_pairs == 1:
        return np.ones((n_samples, 1), dtype=np.float64)
    if workspace is not None and not workspace.all_unit and workspace.n_chunks > 0:
        from .fixed_k.assign import chunk_patterns

        h = _ro_view(haplotypes, np.int64)
        pi_ro = _ro_view(pair_i, np.int64)
        pj_ro = _ro_view(pair_j, np.int64)
        row_pat, pair_pat = chunk_patterns(h, pi_ro, pj_ro, workspace.chunk_starts, workspace.chunk_stops)
        tables = workspace.patterns
        row_slots_t = np.ascontiguousarray(tables.slots(row_pat).T, dtype=np.int32)
        pair_slots_t = np.ascontiguousarray(tables.slots(pair_pat).T, dtype=np.int32)
        n_tiles = (n_samples + 31) // 32
        with bounded_team(n_tiles):
            return _diplotype_responsibility_tiled(
                workspace.c0b,
                tables.diff1_table,
                tables.w_table,
                row_slots_t,
                pair_slots_t,
                pi_ro,
                pj_ro,
                int(haplotypes.shape[0]),
            )
    ll = workspace.log_probs if workspace is not None else log_likelihood
    with bounded_team(n_samples):
        return _diplotype_responsibility_kernel(
            _ro_view(ll, np.float64),
            _ro_view(haplotypes, np.int64),
            _ro_view(pair_i, np.int64),
            _ro_view(pair_j, np.int64),
        )


@kernel(
    overloads=(
        "f64[2], i64[1], i64[1], i64, f64[3], b[2], i64[2], f64*4",
        "f64[2], i64[1], i64[1], i64, f64[3]:ro, b[2]:ro, i64[2]:ro, f64*4",
    ),
    cache=True, nogil=True,
)
def _residual_records(
    responsibility,
    pair_i,
    pair_j,
    n_rows,
    likelihood,
    observed,
    haplotypes,
    call_probability,
    minimum_responsibility,
    partner_band,
    mass_band,
):
    """Residual strands of every (sample, subtracted row) with enough expected copies.

    Returns sample, subtracted row, weight min(1, expected copies), residual ALT probabilities (0.5 where unobserved),
    hard calls (-1 uncalled), the compatible mask (observed sites with positive residual mass), residual log odds
    log(r1) - log(r0) within [_LOG_ODDS_MIN, _LOG_ODDS_MAX] (zero elsewhere), and the full dominant-partner membership
    mask. A record needs weight + mass_band >= minimum_responsibility. Every partner within
    partner_band * max(1, global maximum mass) receives the same record (A12-19: retired unused reverse & partners).
    """
    n_samples, n_states = responsibility.shape
    n_sites = haplotypes.shape[1]
    maximum_records = n_samples * n_rows
    sample_indices = np.empty(maximum_records, dtype=np.int64)
    subtracted = np.empty(maximum_records, dtype=np.int64)
    partner_membership = np.zeros((maximum_records, n_rows), dtype=np.uint8)
    weights = np.empty(maximum_records, dtype=np.float64)
    copy_mass = np.zeros(n_rows, dtype=np.float64)
    partner_mass = np.zeros((n_rows, n_rows), dtype=np.float64)
    count = 0
    for sample in range(n_samples):
        copy_mass.fill(0.0)
        partner_mass.fill(0.0)
        for state in range(n_states):
            first = pair_i[state]
            second = pair_j[state]
            mass = responsibility[sample, state]
            if first == second:
                copy_mass[first] += 2.0 * mass
                partner_mass[first, first] += 2.0 * mass
            else:
                copy_mass[first] += mass
                copy_mass[second] += mass
                partner_mass[first, second] += mass
                partner_mass[second, first] += mass
        lo_resp = 0.5 * minimum_responsibility
        span_resp = minimum_responsibility - lo_resp
        for row in range(n_rows):
            expected = copy_mass[row]
            weight = min(1.0, expected)
            if weight + mass_band <= lo_resp:
                continue
            # Smooth C^1 weight taper across [0.5 * min_resp, min_resp] eliminating the 0.25 cutoff cliff (D04-18).
            if weight < minimum_responsibility and span_resp > 0.0:
                u_r = (weight - lo_resp) / span_resp
                if u_r <= 0.0:
                    continue
                if u_r > 1.0:
                    u_r = 1.0
                eff_weight = weight * (u_r * u_r * (3.0 - 2.0 * u_r))
            else:
                eff_weight = weight
            best = np.max(partner_mass[row])
            band = partner_band * max(1.0, best)
            for other in range(n_rows):
                if best - partner_mass[row, other] <= band:
                    partner_membership[count, other] = 1
            sample_indices[count] = sample
            subtracted[count] = row
            weights[count] = eff_weight
            count += 1
    soft_alt = np.full((count, n_sites), 0.5, dtype=np.float64)
    hard_calls = np.full((count, n_sites), _UNCALLED, dtype=np.int8)
    compatible = np.zeros((count, n_sites), dtype=np.bool_)
    log_odds = np.zeros((count, n_sites), dtype=np.float64)
    for record in range(count):
        sample = sample_indices[record]
        row = subtracted[record]
        for site in range(n_sites):
            q = float(haplotypes[row, site])
            residual_zero = (1.0 - q) * likelihood[sample, site, 0] + q * likelihood[sample, site, 1]
            residual_one = (1.0 - q) * likelihood[sample, site, 1] + q * likelihood[sample, site, 2]
            denominator = residual_zero + residual_one
            if observed[sample, site] and denominator > 0.0:
                value = residual_one / denominator
                soft_alt[record, site] = value
                compatible[record, site] = True
                if residual_zero <= 0.0:
                    odds = _LOG_ODDS_MAX
                elif residual_one <= 0.0:
                    odds = _LOG_ODDS_MIN
                else:
                    odds = math.log(residual_one) - math.log(residual_zero)
                    if odds > _LOG_ODDS_MAX:
                        odds = _LOG_ODDS_MAX
                    elif odds < _LOG_ODDS_MIN:
                        odds = _LOG_ODDS_MIN
                log_odds[record, site] = odds
                threshold = call_probability * denominator
                if residual_one >= threshold and residual_one > residual_zero:
                    hard_calls[record, site] = 1
                elif residual_zero >= threshold and residual_zero > residual_one:
                    hard_calls[record, site] = 0
    return (
        sample_indices[:count],
        subtracted[:count],
        weights[:count],
        soft_alt,
        hard_calls,
        compatible,
        log_odds,
        partner_membership[:count],
    )


@kernel(
    overloads="f64[2], i64[1], i64[1], i64, f64[3]:ro, b[2]:ro, i64[2]:ro, f64*4",
    parallel=True,
    cache=True,
    nogil=True,
)
def _residual_records_compact(
    responsibility,
    pair_i,
    pair_j,
    n_rows,
    likelihood,
    observed,
    haplotypes,
    call_probability,
    minimum_responsibility,
    partner_band,
    mass_band,
):
    """Same outputs as ``_residual_records`` without allocating the unused ``soft_alt`` float64[R, L] array."""
    n_samples, n_states = responsibility.shape
    n_sites = haplotypes.shape[1]
    maximum_records = n_samples * n_rows
    sample_indices = np.empty(maximum_records, dtype=np.int64)
    subtracted = np.empty(maximum_records, dtype=np.int64)
    partner_membership = np.zeros((maximum_records, n_rows), dtype=np.uint8)
    weights = np.empty(maximum_records, dtype=np.float64)
    count = 0
    if n_samples > 0 and n_rows > 0:
        copy_mass = np.zeros(n_rows, dtype=np.float64)
        partner_mass = np.zeros((n_rows, n_rows), dtype=np.float64)
        for sample in range(n_samples):
            copy_mass.fill(0.0)
            partner_mass.fill(0.0)
            for state in range(n_states):
                first = pair_i[state]
                second = pair_j[state]
                mass = responsibility[sample, state]
                if first == second:
                    copy_mass[first] += 2.0 * mass
                    partner_mass[first, first] += 2.0 * mass
                else:
                    copy_mass[first] += mass
                    copy_mass[second] += mass
                    partner_mass[first, second] += mass
                    partner_mass[second, first] += mass
            lo_resp = 0.5 * minimum_responsibility
            span_resp = minimum_responsibility - lo_resp
            for row in range(n_rows):
                expected = copy_mass[row]
                weight = min(1.0, expected)
                if weight + mass_band <= lo_resp:
                    continue
                if weight < minimum_responsibility and span_resp > 0.0:
                    u_r = (weight - lo_resp) / span_resp
                    if u_r <= 0.0:
                        continue
                    if u_r > 1.0:
                        u_r = 1.0
                    eff_weight = weight * (u_r * u_r * (3.0 - 2.0 * u_r))
                else:
                    eff_weight = weight
                best = np.max(partner_mass[row])
                band = partner_band * max(1.0, best)
                for other in range(n_rows):
                    if best - partner_mass[row, other] <= band:
                        partner_membership[count, other] = 1
                sample_indices[count] = sample
                subtracted[count] = row
                weights[count] = eff_weight
                count += 1
    hard_calls = np.full((count, n_sites), _UNCALLED, dtype=np.int8)
    compatible = np.zeros((count, n_sites), dtype=np.bool_)
    log_odds = np.zeros((count, n_sites), dtype=np.float64)
    for record in prange(count):
        sample = sample_indices[record]
        row = subtracted[record]
        for site in range(n_sites):
            q = float(haplotypes[row, site])
            residual_zero = (1.0 - q) * likelihood[sample, site, 0] + q * likelihood[sample, site, 1]
            residual_one = (1.0 - q) * likelihood[sample, site, 1] + q * likelihood[sample, site, 2]
            denominator = residual_zero + residual_one
            if observed[sample, site] and denominator > 0.0:
                compatible[record, site] = True
                if residual_zero <= 0.0:
                    odds = _LOG_ODDS_MAX
                elif residual_one <= 0.0:
                    odds = _LOG_ODDS_MIN
                else:
                    odds = math.log(residual_one) - math.log(residual_zero)
                    if odds > _LOG_ODDS_MAX:
                        odds = _LOG_ODDS_MAX
                    elif odds < _LOG_ODDS_MIN:
                        odds = _LOG_ODDS_MIN
                log_odds[record, site] = odds
                threshold = call_probability * denominator
                if residual_one >= threshold and residual_one > residual_zero:
                    hard_calls[record, site] = 1
                elif residual_zero >= threshold and residual_zero > residual_one:
                    hard_calls[record, site] = 0
    return (
        sample_indices[:count],
        subtracted[:count],
        weights[:count],
        hard_calls,
        compatible,
        log_odds,
        partner_membership[:count],
    )


@kernel(overloads="u64", cache=True, inline="always", nogil=True)
def _popcount(value):
    """64-bit population count (SWAR reduction)."""
    value = value - ((value >> np.uint64(1)) & np.uint64(0x5555555555555555))
    value = (value & np.uint64(0x3333333333333333)) + ((value >> np.uint64(2)) & np.uint64(0x3333333333333333))
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((value * np.uint64(0x0101010101010101)) >> np.uint64(56))


@kernel(overloads="i8[2], i64", cache=True, nogil=True)
def _hamming_distances(hard_calls, minimum_joint):
    """Compute pairwise mismatch fractions on joint calls using bit-packed records.
    Below ``minimum_joint``, cubic weighting shifts each off-diagonal distance toward 1 at zero overlap."""
    n_records, n_sites = hard_calls.shape
    n_words = (n_sites + 63) // 64
    known_bits = np.zeros((n_records, n_words), dtype=np.uint64)
    allele_bits = np.zeros((n_records, n_words), dtype=np.uint64)
    for record in range(n_records):
        for site in range(n_sites):
            value = hard_calls[record, site]
            if value != _UNCALLED:
                word = site >> 6
                bit = np.uint64(1) << np.uint64(site & 63)
                known_bits[record, word] |= bit
                if value == 1:
                    allele_bits[record, word] |= bit
    distance = np.zeros((n_records, n_records), dtype=np.float64)
    for first in range(n_records - 1):
        for second in range(first + 1, n_records):
            n_joint = 0
            n_mismatch = 0
            for word in range(n_words):
                joint = known_bits[first, word] & known_bits[second, word]
                mismatch = (allele_bits[first, word] ^ allele_bits[second, word]) & joint
                n_joint += _popcount(joint)
                n_mismatch += _popcount(mismatch)
            if n_joint <= 0:
                value = 1.0
            elif n_joint < minimum_joint:
                # Smooth C^1 overlap shrinkage toward 1.0 below minimum_joint (eliminates jump to 1.0, D04-18).
                u_j = float(n_joint) / float(minimum_joint)
                blend = u_j * u_j * (3.0 - 2.0 * u_j)
                value = (1.0 - blend) * 1.0 + blend * (float(n_mismatch) / float(n_joint))
            else:
                value = float(n_mismatch) / float(n_joint)
            distance[first, second] = value
            distance[second, first] = value
    return distance


@kernel(overloads="f64[2], i64[1], f64", cache=True, nogil=True)
def _diameter_within(distance, members, bound):
    """The dense submatrix maximum test, without allocating that submatrix."""
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            if distance[members[i], members[j]] > bound:
                return False
    return True


def _cluster(
    distance,
    maximum_hamming,
    max_groups,
    content_keys,
    omissions=None,
    lifted=None,
    *,
    weights: np.ndarray | None = None,
    compat: np.ndarray | None = None,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
    diagnostics: BlockDiagnostics | None = None,
):
    """Density groups plus a content-ordered maximal edge-clique cover.

    Every compatible alternative pair shares a group before size screening. A
    larger complete-linkage subgroup need not be contained in any cover member.
    Density groups are lifted with their sample weights. The size-class rule
    applies separately to each alternative graph component.
    With lifted=(membership_bits, record_count), sizes/identities use original
    records (and optional ``compat`` enforces the diameter bound on lifted non-anchors, D04-03).
    Content keys are the hard-call descriptors on the distance axis.
    """
    n = distance.shape[0]
    w_arr = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    bound = maximum_hamming + RESIDUAL_GEOMETRY_SLACK
    groups: list[tuple[int, ...]] | tuple[tuple[int, ...], ...]
    if n == 0:
        return (), False
    if n == 1:
        if w_arr is not None and float(w_arr[0]) >= 2.0 - 1e-12:
            groups = ((0,),)
            if lifted is not None:
                groups = tuple(lift_groups(groups, lifted[0], compat=compat))
            return groups, False
        return (), False
    if n == 2:
        cand_groups: list[tuple[int, ...]] = []
        if float(distance[0, 1]) <= bound:
            cand_groups.append((0, 1))
        if w_arr is not None:
            for a in (0, 1):
                if float(w_arr[a]) >= 2.0 - 1e-12:
                    cand_groups.append((a,))
        groups = tuple(sorted(set(cand_groups)))
        if lifted is not None:
            groups = tuple(lift_groups(groups, lifted[0], compat=compat))
        return groups, False
    labels, stragglers, tree_groups = level_density_cluster(distance, 2, 1, True, weights=w_arr)
    # Every cluster of the condensed tree (all density levels, selected or not) within the bound is a group: the
    # excess of mass picks one level per branch, a binary merge order can shift that pick, and the block score can
    # decide instead.
    groups = [
        members for members in tree_groups if _diameter_within(distance, np.asarray(members, dtype=np.int64), bound)
    ]
    pool = set(np.flatnonzero(labels == -1).tolist())
    for label in sorted(set(labels.tolist()) - {-1}):
        members = tuple(np.flatnonzero(labels == label).tolist())
        multi_ok = len(members) >= 2 or (w_arr is not None and len(members) == 1 and float(w_arr[members[0]]) >= 2.0 - 1e-12)
        if not multi_ok:
            pool.update(members)
        elif _diameter_within(distance, np.asarray(members, dtype=np.int64), bound):
            groups.append(members)
        else:
            pool.update(members)
    if w_arr is not None:
        # Propose a singleton anchor with at least two records. Check diameter after lifting.
        for a in range(n):
            if float(w_arr[a]) >= 2.0 - 1e-12:
                groups.append((a,))
    groups = sorted(set(groups))
    pool.update(np.flatnonzero(stragglers).tolist())
    if lifted is not None:
        # Core groups do not consume the alternative budget, even when a clique
        # later lifts to one of these same groups.
        groups = lift_groups(groups, lifted[0], compat=compat)
    overflow = False
    if len(pool) >= 2:
        vertices = sorted(pool)
        # The same upper-triangle comparisons, batched before graph traversal.
        # Python scalar indexing dominated construction of large residual pools.
        vertex_array = np.asarray(vertices, dtype=np.int64)
        compatible = np.triu(distance[np.ix_(vertex_array, vertex_array)] <= bound, 1)
        compatible |= compatible.T
        adjacent = {
            vertex: vertex_array[np.flatnonzero(compatible[position])].tolist()
            for position, vertex in enumerate(vertices)
        }
        components, seen = [], set()
        for vertex in vertices:
            if vertex in seen:
                continue
            component, frontier = {vertex}, [vertex]
            while frontier:
                current = frontier.pop()
                for other in adjacent[current]:
                    if other not in component:
                        component.add(other)
                        frontier.append(other)
            seen |= component
            if len(component) >= 2:
                components.append(tuple(sorted(component)))
        kept, overflow, work, clique_count = screened_components(
            components,
            adjacent,
            content_keys,
            int(max_groups),
            memberships=None if lifted is None else lifted[0],
            records=None if lifted is None else lifted[1],
            omissions=omissions,
            compat=compat,
            reverse=reverse,
            keep=keep,
        )
        if diagnostics is not None:
            diagnostics.record(len(pool), work, overflow, cliques=clique_count)
        known = set(groups)
        cast(list[tuple[int, ...]], groups).extend(clique for clique in kept if clique not in known)
    return tuple(sorted(set(groups))), overflow


def _cluster_cached(
    distance,
    maximum_hamming,
    cache,
    content_keys,
    max_groups=64,
    omissions=None,
    *,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
    diagnostics: BlockDiagnostics | None = None,
):
    # The greedy cover depends on content order as well as geometry.
    value = np.ascontiguousarray(distance)
    content = blake2b(b"".join(content_keys), digest_size=32).digest()
    key = (
        float(maximum_hamming),
        int(max_groups),
        rev("d13", reverse=reverse, keep=keep),
        value.shape,
        content,
        blake2b(memoryview(value).cast("B"), digest_size=32).digest(),
    )
    result = cache.get(key)
    if result is not None:
        if isinstance(cache, OrderedDict):
            cache.move_to_end(key)
    else:
        details: list[dict] = []
        groups, overflow = _cluster(
            distance,
            maximum_hamming,
            max_groups,
            content_keys,
            details,
            reverse=reverse,
            keep=keep,
            diagnostics=diagnostics,
        )
        result = cache[key] = (groups, overflow, tuple(details))
        if isinstance(cache, OrderedDict):
            cache.move_to_end(key)
            while len(cache) > _MAX_CLUSTER_CACHE_ENTRIES:
                cache.popitem(last=False)
        else:
            while len(cache) > _MAX_CLUSTER_CACHE_ENTRIES:
                cache.pop(next(iter(cache)))
    if omissions is not None:
        omissions.extend(result[2])
    return result[:2]


@kernel(overloads="i64[1], i64[1], f64[1], b[2], f64[2]", cache=True, nogil=True)
def _pooled_log_odds(members, sample_indices, weights, compatible, log_odds):
    """Per site, the sum over samples of min(1, w_s) x (the sample's responsibility-weighted
    mean log odds over its records), with the number of contributing samples. ``members`` are
    ordered by sample.

    Each site keeps its contributing samples' terms contiguously, and only those enter the
    site's exact sum. A sample without weight at a site adds an exact +0, which leaves the correctly rounded sum
    unchanged (up to the sign of a zero total, which the logistic maps to 1/2 either way). One partials buffer
    serves every site, and no members x sites matrix is allocated."""
    n_sites = log_odds.shape[1]
    total = np.zeros(n_sites, dtype=np.float64)
    contributing = np.zeros(n_sites, dtype=np.int32)
    if members.shape[0] == 0:
        return total, contributing
    n_terms = 1
    for position in range(1, members.shape[0]):
        if sample_indices[members[position]] != sample_indices[members[position - 1]]:
            n_terms += 1
    site_terms = np.empty((n_sites, n_terms), dtype=np.float64)
    weighted = np.zeros(n_sites, dtype=np.float64)
    weight_at_site = np.zeros(n_sites, dtype=np.float64)
    current = sample_indices[members[0]]
    for position in range(members.shape[0]):
        record = members[position]
        sample = sample_indices[record]
        if sample != current:
            for site in range(n_sites):
                weight = weight_at_site[site]
                if weight > 0.0:
                    sample_weight = 1.0 if weight > 1.0 else weight
                    site_terms[site, contributing[site]] = sample_weight * (weighted[site] / weight)
                    contributing[site] += 1
                    weighted[site] = 0.0
                    weight_at_site[site] = 0.0
            current = sample
        record_weight = weights[record]
        for site in range(n_sites):
            if compatible[record, site]:
                weighted[site] += record_weight * log_odds[record, site]
                weight_at_site[site] += record_weight
    partials = np.empty(n_terms, dtype=np.float64)
    for site in range(n_sites):
        weight = weight_at_site[site]
        if weight > 0.0:
            sample_weight = 1.0 if weight > 1.0 else weight
            site_terms[site, contributing[site]] = sample_weight * (weighted[site] / weight)
            contributing[site] += 1
        total[site] = _accurate_sum(site_terms[site, : contributing[site]], partials)
    return total, contributing


@kernel(overloads="i64[1], i64[1], f64[1]", cache=True, nogil=True)
def _sample_support(ordered, sample_indices, weights):
    """(distinct samples, each sample's capped support min(1, running sum of its records' weights) in member
    order). ``ordered`` is sorted by sample, so each sample is one run (the per-record loop of
    soft_candidates, same arithmetic in the same order)."""
    support = np.empty(ordered.shape[0], dtype=np.float64)
    count = 0
    for position in range(ordered.shape[0]):
        record = ordered[position]
        if position == 0 or sample_indices[record] != sample_indices[ordered[position - 1]]:
            support[count] = min(1.0, 0.0 + weights[record])
            count += 1
        else:
            support[count - 1] = min(1.0, support[count - 1] + weights[record])
    return count, support


def _consensus(members, sample_indices, weights, compatible, log_odds, call_probability):
    """(ALT probability per site, fraction of sites called at ``call_probability``)."""
    total, contributing = _pooled_log_odds(
        np.ascontiguousarray(members, dtype=np.int64), sample_indices, weights, compatible, log_odds
    )
    observed = contributing > 0
    posterior, known_fraction = _logistic_confident_where(total, observed, float(call_probability))
    return np.ascontiguousarray(posterior), float(known_fraction)


@kernel(overloads="b[1], i8[1], i64, b[2], i8[2], i64[1], i64, f64, f64", cache=True, nogil=True)
def _has_near_duplicate_precomp(
    cand_known,
    cand_calls,
    n_cand_known,
    exist_known,
    exist_calls,
    exist_n_known,
    minimum_joint,
    max_distance,
    min_coverage,
):
    """Precomputed-mask near-duplicate check with O(1) overlap upper-bound pruning."""
    dist_bound = max_distance + RESIDUAL_GEOMETRY_SLACK
    n_exist, n_sites = exist_known.shape
    denom_cand = n_cand_known if n_cand_known > 1 else 1
    for other in range(n_exist):
        n_other = exist_n_known[other]
        upper_j = n_cand_known if n_cand_known < n_other else n_other
        if upper_j < minimum_joint:
            continue
        denom_other = n_other if n_other > 1 else 1
        if upper_j / denom_cand < min_coverage or upper_j / denom_other < min_coverage:
            continue
        n_joint = 0
        n_mismatch = 0
        for site in range(n_sites):
            if cand_known[site] and exist_known[other, site]:
                n_joint += 1
                if cand_calls[site] != exist_calls[other, site]:
                    n_mismatch += 1
        if n_joint < minimum_joint:
            continue
        if (n_mismatch / n_joint) <= dist_bound:
            cov = min(n_joint / denom_cand, n_joint / denom_other)
            if cov >= min_coverage:
                return True
    return False


def _has_near_duplicate(
    candidate,
    existing,
    minimum_joint,
    n_sites,
    known_probability,
    max_distance,
    min_coverage,
):
    """Unprecomputed posterior wrapper over ``_has_near_duplicate_precomp`` (A38-B08 dedup)."""
    lower = 1.0 - known_probability + RESIDUAL_GEOMETRY_SLACK
    upper = known_probability - RESIDUAL_GEOMETRY_SLACK
    cand = np.asarray(candidate[:n_sites], dtype=np.float64)
    exist = np.asarray(existing[:, :n_sites], dtype=np.float64)
    cand_known = np.ascontiguousarray((cand <= lower) | (cand >= upper), dtype=np.bool_)
    cand_calls = np.ascontiguousarray(np.rint(cand), dtype=np.int8)
    exist_known = np.ascontiguousarray((exist <= lower) | (exist >= upper), dtype=np.bool_)
    exist_calls = np.ascontiguousarray(np.rint(exist), dtype=np.int8)
    return bool(
        _has_near_duplicate_precomp(
            cand_known,
            cand_calls,
            int(np.count_nonzero(cand_known)),
            exist_known,
            exist_calls,
            np.ascontiguousarray(np.count_nonzero(exist_known, axis=1), dtype=np.int64),
            int(minimum_joint),
            float(max_distance),
            float(min_coverage),
        )
    )


# Soft-candidate consensus cache budget per active support class (bytes of float64[L_b] rows; AUDIT-04:187).
_MAX_CONSENSUS_CACHE_BYTES = 32 << 20


def _packed_hardened_key(candidate: np.ndarray, fallback: np.ndarray) -> bytes:
    """Bit-packed 0/1 emission-order key (exact lexicographic order of ``_hardened_key``, 8x smaller)."""
    bits = np.ascontiguousarray(half_band_rows(candidate, fallback), dtype=np.uint8)
    return np.packbits(bits).tobytes() if bits.size else b""


def _candidate_digest(candidate: np.ndarray) -> bytes:
    """Compact 32-byte BLAKE2b digest of a contiguous float64 candidate row."""
    return blake2b(np.ascontiguousarray(candidate, dtype=np.float64).view(np.uint8), digest_size=32).digest()


def _hardened_key(candidate, fallback) -> bytes:
    """The emission-order key of a soft candidate: its hardened 0/1 row as bytes (> 1/2 is ALT;
    within the probability quantum of 1/2 the ``fallback`` row decides, as moves.half_band_rows)."""
    return np.ascontiguousarray(half_band_rows(candidate, fallback), dtype=np.uint8).tobytes()


def _partner_routes(subtracted, membership, *, max_partners: int = MAX_TIED_PARTNER_ROUTES):
    """Unique original observation indices in each winning partner route.

    Multiple routes are alternative proposal pools, not additional observations or
    copies: the global pool and every within-route consensus keep each weight once.
    When a record has more than ``max_partners`` tied dominant partners, retains the first
    ``max_partners`` partners (in canonical row order) instead of dropping all routes to 0,
    keeping total route membership O(N) without the 8 -> 0 partner-drop cliff (D04-18).
    """
    routes: dict[tuple[int, int], list[int]] = {}
    cap = max(0, int(max_partners))
    for index in range(len(subtracted)):
        partners = np.flatnonzero(membership[index])
        if len(partners) > cap:
            partners = partners[:cap]
        sub = int(subtracted[index])
        for partner in partners:
            routes.setdefault((sub, int(partner)), []).append(index)
    return {route: tuple(indices) for route, indices in routes.items()}


def _residual_pool_groups(
    pool,
    hard_calls,
    distance,
    minimum_joint,
    config,
    cluster_cache,
    landmark_cache,
    *,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
    diagnostics: BlockDiagnostics | None = None,
):
    """Evaluate one pool using the unified diameter-respecting landmark route (D04-03).

    Removes the N = landmark_budget (256 -> 257) regime switch: pools of every size flow through
    ``landmarks.residual_groups`` with weighted density clustering and diameter-bounded lifting.
    When unique records <= landmark_budget every unique record is an anchor, preserving exact
    pairwise geometry; above the budget extra records attach smoothly only when within
    ``max_cluster_hamming`` of every anchor in the clique.
    """
    from .landmarks import residual_groups

    details: list[dict] = []
    local_calls = hard_calls if pool is None else np.ascontiguousarray(hard_calls[list(pool)])
    groups, overflow, _ = residual_groups(
        local_calls,
        config.landmark_budget,
        minimum_joint,
        config,
        details,
        "global residuals" if pool is None else "partner residual route",
        landmark_cache,
        reverse=reverse,
        keep=keep,
        diagnostics=diagnostics,
    )
    return groups, overflow, details


def _residual_pool_results(hard_calls, routes, minimum_joint, config, inputs, omissions):
    records, sites = hard_calls.shape
    tasks = [(None, None)] if records >= 2 else []
    tasks.extend((route, routes[route]) for route in sorted(routes) if len(routes[route]) >= 2)
    if not tasks:
        return {}
    # Pure source-order pool evaluation through the unified residual_groups route (D04-03).
    results = {}
    for route, pool in tasks:
        groups, overflow, details = _residual_pool_groups(
            pool,
            hard_calls,
            None,
            minimum_joint,
            config,
            inputs.cluster_cache,
            inputs.landmark_cache,
            reverse=inputs.reverse,
            keep=inputs.keep,
            diagnostics=inputs.diagnostics,
        )
        if omissions is not None:
            omissions.extend(details)
        results[route] = groups, overflow
    return results


def soft_candidates(
    haplotypes: np.ndarray,
    inputs: ResidualInputs,
    config: ResidualBirthParameters,
    counter: TieCounter | None = None,
    limit: int | None = None,
    omissions: list[dict] | None = None,
) -> np.ndarray:
    """float64[C, L] soft birth candidates of a complete binary panel, in emission order
    (``config``: ResidualBirthParameters; the block's sites are all kept; ``counter``: optional TieCounter of the
    band decisions, kinds discovery.residual.half_band and discovery.residual.mass_band, and of the order-invariant
    bounds, discovery.residual.group_overflow and discovery.residual.emission_overflow; ``limit``: at most this many
    candidates, by whole support classes)."""
    require_int(config.landmark_budget, "landmark_budget", low=1, high=MAX_LANDMARK_BUDGET, error=ValueError)
    rows = np.ascontiguousarray(haplotypes, dtype=np.int64)
    k, n_sites = rows.shape
    if k == 0 or n_sites == 0 or inputs.likelihood.shape[0] == 0:
        return np.empty((0, n_sites), dtype=np.float64)
    pair_i, pair_j = np.triu_indices(k)
    pair_i = np.ascontiguousarray(pair_i, dtype=np.int64)
    pair_j = np.ascontiguousarray(pair_j, dtype=np.int64)
    responsibility = _diplotype_responsibility(
        inputs.log_likelihood if inputs.workspace is None else None,
        rows,
        pair_i,
        pair_j,
        workspace=inputs.workspace,
    )
    (sample_indices, subtracted, weights, hard_calls, compatible, log_odds, partner_membership) = (
        _residual_records_compact(
            responsibility,
            pair_i,
            pair_j,
            k,
            _ro_view(inputs.likelihood, np.float64),
            _ro_view(inputs.observed, np.bool_),
            _ro_view(rows, np.int64),
            float(config.residual_call_probability),
            float(config.min_soft_responsibility),
            float(PARTNER_BAND),
            float(MASS_BAND),
        )
    )
    del responsibility
    n_records = len(sample_indices)
    # Sources: global clusters, then clusters within each (subtracted row, partner) route.
    sources = []
    routes = _partner_routes(subtracted, partner_membership)
    minimum_joint = max(1, int(math.ceil(config.min_residual_joint_known_fraction * n_sites)))
    grouped = _residual_pool_results(hard_calls, routes, minimum_joint, config, inputs, omissions)
    if n_records >= 2:
        groups, overflow = grouped[None]
        sources.extend(groups)
        if counter is not None:
            counter.note("discovery.residual.group_overflow", inside_tie=overflow)
    sizes = np.count_nonzero(partner_membership, axis=1)
    skipped_partner_records = int(np.count_nonzero(sizes > MAX_TIED_PARTNER_ROUTES))
    if omissions is not None and skipped_partner_records > 0:
        omissions.append(
            dict(
                cause="soft_residual_partner_route_tie_class_at_budget",
                kind="tie_class_at_budget",
                count=skipped_partner_records,
                scope="record tied dominant partners",
                count_kind="exact",
            )
        )
    if counter is not None:
        for kind, decisions, tied in (
            ("discovery.residual.partner_routes", n_records, int(np.count_nonzero(sizes > 1))),
            ("discovery.residual.partner_route_memberships", int(sizes.sum()), int(np.maximum(sizes - 1, 0).sum())),
            ("discovery.residual.partner_route_pools", len(routes), 0),
        ):
            counter.add_counts(kind, decisions=decisions, inside_tie=tied)
    for route in sorted(routes):
        pool = routes[route]
        if len(pool) < 2:
            continue
        local_groups, overflow = grouped[route]
        if counter is not None:
            counter.note("discovery.residual.group_overflow", inside_tie=overflow)
        for local in local_groups:
            sources.append(tuple(pool[index] for index in local))
    del hard_calls, partner_membership, grouped, routes, sizes
    if not sources:
        return np.empty((0, n_sites), dtype=np.float64)
    fallback = hardening_fallback(inputs.likelihood, reverse=inputs.reverse, keep=inputs.keep)
    log_odds = np.ascontiguousarray(log_odds)
    # Members ordered by (sample, subtracted row, record index): the rank of every record in that total order,
    # computed once (the same order as sorting each source by that key).
    record_rank = np.empty(n_records, dtype=np.int64)
    record_rank[np.lexsort((np.arange(n_records), subtracted, sample_indices))] = np.arange(n_records)
    min_unique = int(config.min_unique_sample_support)
    min_eff = float(config.min_effective_sample_support)
    min_kf = float(config.min_candidate_known_fraction)
    known_prob = float(config.candidate_call_probability)
    # Group distinct ordered member sets by distinct-sample support BEFORE materializing float64[L_b]
    # consensus rows (AUDIT-04:187), applying smooth C^1 eligibility ramps across [0.75*min_eff, min_eff]
    # and [0.75*min_kf, min_kf] so borderline candidates rank continuously by birth_score (D04-47).
    lo_eff = 0.75 * min_eff
    lo_kf = 0.75 * min_kf

    def _ramp(val: float, lo: float, hi: float) -> float:
        if val >= hi:
            return 1.0
        if val <= lo or hi <= lo:
            return 0.0
        u = (val - lo) / (hi - lo)
        return u * u * (3.0 - 2.0 * u)

    seen_members: dict[tuple[int, ...], tuple[int, float, list[int] | None]] = {}
    by_support: dict[int, list[tuple[tuple[int, ...], float, list[int]]]] = {}
    support_totals: dict[int, int] = {}
    for source_index, members in enumerate(sources):
        member_array = np.asarray(members, dtype=np.int64)
        ordered_array = member_array[np.argsort(record_rank[member_array], kind="stable")]
        ordered = tuple(ordered_array.tolist())
        entry = seen_members.get(ordered)
        if entry is None:
            n_samples_u, support_vec = _sample_support(ordered_array, sample_indices, weights)
            n_samples_i = int(n_samples_u)
            eff_support = math.fsum(support_vec[:n_samples_i].tolist())
            note_band(counter, "discovery.residual.mass_band", [eff_support], min_eff, MASS_BAND)
            if n_samples_i >= min_unique and eff_support + MASS_BAND > lo_eff:
                src_list: list[int] | None = [source_index]
                seen_members[ordered] = (n_samples_i, eff_support, src_list)
                by_support.setdefault(n_samples_i, []).append((ordered, eff_support, src_list))
            else:
                seen_members[ordered] = (n_samples_i, eff_support, None)
                if counter is not None:
                    cand_tmp, _ = _consensus(ordered_array, sample_indices, weights, compatible, log_odds, known_prob)
                    note_band(counter, "discovery.residual.half_band", cand_tmp, 0.5, HALF_BAND)
            support_totals[n_samples_i] = support_totals.get(n_samples_i, 0) + 1
        else:
            n_samples_i, _eff_s, src_list = entry
            support_totals[n_samples_i] += 1
            if src_list is not None:
                src_list.append(source_index)
    del seen_members, sources, record_rank
    # Support classes are processed most supported first. Within each class candidates are ranked by
    # continuous birth_score = eff_support * kf * ramp(eff_support) * ramp(kf) before tie-breaking;
    # a straddling class fills cleanly up to 2 * limit rather than dropping all members to 0 (D04-47).
    lower_bound = 1.0 - known_prob + RESIDUAL_GEOMETRY_SLACK
    upper_bound = known_prob - RESIDUAL_GEOMETRY_SLACK
    panel_known = np.ones((k, n_sites), dtype=np.bool_)
    panel_calls = np.ascontiguousarray(rows, dtype=np.int8)
    panel_n_known = np.full(k, n_sites, dtype=np.int64)
    emitted: list[np.ndarray] = []
    emitted_known: list[np.ndarray] = []
    emitted_calls: list[np.ndarray] = []
    emitted_n_known: list[int] = []
    emitted_bytes: set[bytes] = set()
    minimum_dedup_joint = max(1, int(math.ceil(config.min_dedup_joint_known_fraction * n_sites)))
    overflow = False
    stopped = False
    max_cached = max(1, _MAX_CONSENSUS_CACHE_BYTES // max(1, n_sites * 8))
    for support in sorted(by_support, reverse=True):
        groups_in_class = by_support.pop(support)
        if limit is not None and (stopped or (len(emitted) > 0 and len(emitted) >= int(limit))):
            if counter is None and omissions is None:
                break
            eligible_rem = 0
            for ordered, _eff_s, src_list in groups_in_class:
                cand_tmp, kf = _consensus(
                    np.asarray(ordered, dtype=np.int64), sample_indices, weights, compatible, log_odds, known_prob
                )
                note_band(counter, "discovery.residual.half_band", cand_tmp, 0.5, HALF_BAND)
                if kf > lo_kf:
                    eligible_rem += len(src_list)
            if omissions is not None and eligible_rem > 0:
                omissions.append(
                    dict(
                        cause="soft_residual_proposal_ranked_truncation",
                        kind="ranked_truncation",
                        count=eligible_rem,
                        scope=f"residual support={support} class",
                        count_kind="upper_bound",
                    )
                )
            continue
        eligible_groups: list[tuple[tuple[int, ...], np.ndarray | None]] = []
        class_items: list[tuple[float, bytes, int, int]] = []
        for ordered, eff_s, src_list in groups_in_class:
            cand, kf = _consensus(
                np.asarray(ordered, dtype=np.int64), sample_indices, weights, compatible, log_odds, known_prob
            )
            note_band(counter, "discovery.residual.half_band", cand, 0.5, HALF_BAND)
            w_kf = _ramp(kf, lo_kf, min_kf)
            w_sup = _ramp(eff_s + MASS_BAND, lo_eff, min_eff)
            b_score = eff_s * kf * w_sup * w_kf
            if b_score <= 0.0:
                continue
            pkey = _packed_hardened_key(cand, fallback)
            gid = len(eligible_groups)
            eligible_groups.append((ordered, cand if gid < max_cached else None))
            for src_idx in src_list:
                class_items.append((b_score, pkey, src_idx, gid))
        del groups_in_class
        if not class_items:
            continue
        # Rank within support class by continuous birth_score descending (quantized at 1e-12 to keep exact ties stable).
        class_items.sort(key=lambda item: (-round(item[0], 12), conv_key((item[1], item[2]), reverse=inputs.reverse)))
        if emitted:
            ref_known = np.ascontiguousarray(np.vstack([panel_known, np.stack(emitted_known)]), dtype=np.bool_)
            ref_calls = np.ascontiguousarray(np.vstack([panel_calls, np.stack(emitted_calls)]), dtype=np.int8)
            ref_n_known = np.concatenate([panel_n_known, np.asarray(emitted_n_known, dtype=np.int64)])
        else:
            ref_known = panel_known
            ref_calls = panel_calls
            ref_n_known = panel_n_known
        accepted: list[np.ndarray] = []
        accepted_known: list[np.ndarray] = []
        accepted_calls: list[np.ndarray] = []
        accepted_n_known: list[int] = []
        accepted_bytes: set[bytes] = set()
        extra_dropped = 0
        early_broke = False
        allow_early = limit is not None and support_totals[support] > max(64, 16 * max(1, int(limit)))
        last_gid = -1
        last_cand: np.ndarray | None = None
        for pos, (_b_score, _pkey, _src_idx, gid) in enumerate(class_items):
            if allow_early and len(emitted) + len(accepted) > 2 * int(limit):  # type: ignore[arg-type]
                early_broke = True
                extra_dropped = len(class_items) - pos
                break
            if gid == last_gid and last_cand is not None:
                candidate = last_cand
            else:
                ordered_g, cand_g = eligible_groups[gid]
                if cand_g is None:
                    cand_g, _ = _consensus(
                        np.asarray(ordered_g, dtype=np.int64),
                        sample_indices,
                        weights,
                        compatible,
                        log_odds,
                        known_prob,
                    )
                candidate = cand_g
                last_gid = gid
                last_cand = cand_g
            exact = _candidate_digest(candidate)
            if exact in emitted_bytes or exact in accepted_bytes:
                continue
            cand_known = np.ascontiguousarray((candidate <= lower_bound) | (candidate >= upper_bound), dtype=np.bool_)
            cand_calls = np.ascontiguousarray(candidate >= 0.5, dtype=np.int8)
            n_cand_known = int(np.count_nonzero(cand_known))
            if _has_near_duplicate_precomp(
                cand_known,
                cand_calls,
                n_cand_known,
                ref_known,
                ref_calls,
                ref_n_known,
                minimum_dedup_joint,
                float(config.dedup_hamming_fraction),
                float(config.min_dedup_bidirectional_coverage),
            ):
                continue
            accepted.append(candidate)
            accepted_known.append(cand_known)
            accepted_calls.append(cand_calls)
            accepted_n_known.append(n_cand_known)
            accepted_bytes.add(exact)
        del eligible_groups, class_items, last_cand
        if limit is not None and len(emitted) + len(accepted) > 2 * int(limit):
            overflow = True
            stopped = True
            room = max(0, 2 * int(limit) - len(emitted))
            if room > 0:
                admitted = accepted[:room]
                emitted.extend(admitted)
                emitted_known.extend(accepted_known[:room])
                emitted_calls.extend(accepted_calls[:room])
                emitted_n_known.extend(accepted_n_known[:room])
                emitted_bytes.update(_candidate_digest(cand) for cand in admitted)
                dropped = len(accepted) - len(admitted) + extra_dropped
            else:
                dropped = len(accepted) + extra_dropped
            if omissions is not None and dropped > 0:
                omissions.append(
                    dict(
                        cause="soft_residual_proposal_tie_class_at_budget",
                        kind="tie_class_at_budget",
                        count=dropped,
                        scope=f"residual support={support} class",
                        count_kind="upper_bound" if early_broke else "exact",
                    )
                )
            continue
        emitted.extend(accepted)
        emitted_known.extend(accepted_known)
        emitted_calls.extend(accepted_calls)
        emitted_n_known.extend(accepted_n_known)
        emitted_bytes |= accepted_bytes
    if counter is not None and limit is not None:
        counter.note("discovery.residual.emission_overflow", inside_tie=overflow)
    if not emitted:
        return np.empty((0, n_sites), dtype=np.float64)
    return np.ascontiguousarray(np.stack(emitted))
