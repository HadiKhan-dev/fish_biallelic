"""Strictly 0/1-swap-equivariant dropout-null shadow screening and merge for discovery panels.

Owns: per-pair symmetric allele-dropout statistic (``dropout_null_evidence``), shadow candidate
detection (``shadow_drop_candidates``), and greedy fixed-K shadow merge (``merge_dropout_shadows``).
Must not: read storage, the environment or a clock, or log.
Method: docs/methods/discovery.md#di23.

Under symmetric allele dropout, a heterozygous diploid genotype (``g_x = 1``) carrying founder ``x``
and known partner ``p`` can appear homozygous (``g_r in {0, 2}``) where a deletion or allele loss
hides one copy, whereas heterozygous-over-homozygous (``g_r = 1, g_x in {0, 2}``) and
opposite-homozygous (``g_r != g_x``, both homozygous) genotypes cannot be explained by allele loss.
For a candidate row ``r`` with at least one active known-partner carrier and a nearest other row
``x != r`` in Hamming distance:

    S(r | x) = sum_{OPP_HOM} (ll_r - ll_x)
             + sum_{HET_over_HOM} (ll_r - ll_x)
             + sum_{HOM_over_HET} min(0, ll_r - ll_x)

summed over active known-partner carriers of ``r`` and observed sites where ``H[r] != H[x]``.
This is the exact cell-wise profile log-likelihood ratio of ``r`` against ``x`` with symmetric
allele-loss rate ``m_{s,j} in [0, 1]`` on heterozygous cells, strictly invariant under REF/ALT
(0/1) exchange (``H -> 1 - H``, ``ll -> ll[..., ::-1]``). When ``S(r | x) <= 0``:
- If ``x`` has positive non-dropout support over ``r`` (``car_x >= 1`` and ``S(x | r) > 0``), ``r``
  is an asymmetric dropout shadow of ``x`` and ``H \\ {r}`` is proposed.
- Otherwise (a mutual dropout pair ``S(x | r) <= 0``, or ``car_x == 0``), both ``H \\ {r}`` and
  ``H \\ {x}`` are proposed, refitted at fixed ``K - 1`` with both usage schedules, and compared by
  discovery's panel score and tie-class rule.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from haplotype_reconstruction.core.ties import (
    NOISE_MOTION,
    WIDE_CLASS_QUANTA,
    TieClasses,
    TieCounter,
    fixed_policy,
    tie_classes,
)

from .fixed_k.fit import fit_panels
from .fixed_k.workspace import FixedKWorkspace
from .marginal import PanelScore, ScoreWorkspace, score_solutions
from .panel import FixedKSolution

_LIKELIHOOD_FLOOR = 1e-300

__all__ = ["dropout_null_evidence", "shadow_drop_candidates", "merge_dropout_shadows"]


def dropout_null_evidence(
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    active: np.ndarray,
    log_likelihoods: np.ndarray,
    observed: np.ndarray,
    r: int,
    x: int,
    *,
    carriers: np.ndarray | None = None,
) -> tuple[float, int]:
    """Cell-wise symmetric dropout-null log-likelihood ratio ``S(r | x)`` and carrier count of ``r``.

    ``haplotypes``: int[K, L] binary panel; ``assignments``: int[N, 2] sorted row pairs (``K`` =
    unknown copy); ``active``: bool[N] samples with depth; ``log_likelihoods``: float64[N, L, 3]
    floored mixed log-likelihoods (0 at unobserved cells); ``observed``: bool[N, L].

    Only active known-partner carriers (``b < K``) enter the statistic: an unknown partner ``U``
    has no fixed allele to separate ``HOM_over_HET`` from ``HET_over_HOM`` without introducing
    cohort-frequency bias (matching the known-partner scope of the AJ37 allele-loss gate).
    Rows without any active known-partner carrier return ``(0.0, 0)`` and are protected by the
    carrier guard in ``shadow_drop_candidates``.

    Every term and its summation order are bit-for-bit invariant under REF/ALT (0/1) exchange
    (``haplotypes -> 1 - haplotypes``, ``log_likelihoods -> log_likelihoods[..., ::-1]``).
    """
    k = haplotypes.shape[0]
    a = assignments[:, 0]
    b = assignments[:, 1]
    if carriers is None:
        car = np.flatnonzero(active & (b < k) & ((a == r) | (b == r)))
    else:
        car = carriers
    n_car = int(car.size)
    if n_car == 0:
        return 0.0, 0
    diff_sites = np.flatnonzero(haplotypes[r] != haplotypes[x])
    if diff_sites.size == 0:
        return 0.0, n_car

    a_c = a[car]
    b_c = b[car]
    is_hom_rr = (a_c == r) & (b_c == r)
    partner = np.where(a_c == r, b_c, a_c)

    hr = haplotypes[r, diff_sites]
    hx = haplotypes[x, diff_sites]
    hp = haplotypes[partner][:, diff_sites]
    obs_cd = observed[car][:, diff_sites]
    ll_cd = log_likelihoods[car][:, diff_sites, :]

    m_opp = is_hom_rr[:, None] & obs_cd
    het_car = (~is_hom_rr)[:, None] & obs_cd
    m_hom_het = het_car & (hr[None, :] == hp)
    m_het_hom = het_car & (hr[None, :] != hp)

    g_r = np.where(is_hom_rr[:, None], 2 * hr[None, :], hr[None, :] + hp)
    g_x = np.where(is_hom_rr[:, None], 2 * hx[None, :], hx[None, :] + hp)
    c_idx, d_idx = np.indices(obs_cd.shape)
    delta = ll_cd[c_idx, d_idx, g_r] - ll_cd[c_idx, d_idx, g_x]

    opp_hom = float(delta[m_opp].sum()) if m_opp.any() else 0.0
    het_over_hom = float(delta[m_het_hom].sum()) if m_het_hom.any() else 0.0
    hom_pen = float(np.minimum(0.0, delta[m_hom_het]).sum()) if m_hom_het.any() else 0.0
    return (het_over_hom + opp_hom) + hom_pen, n_car


def shadow_drop_candidates(
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    active: np.ndarray,
    log_likelihoods: np.ndarray,
    observed: np.ndarray,
) -> tuple[int, ...]:
    """Row indices proposed for deletion by the symmetric dropout-null screen.

    For each row ``r`` with at least one active known-partner carrier, every nearest other row
    ``x != r`` in Hamming distance is evaluated (so tied nearest rows never depend on row order).
    Asymmetric shadows (``S(r | x) <= 0 < S(x | r)`` with ``car_x >= 1``) propose dropping only
    ``r``; mutual pairs (``S(r | x) <= 0`` and ``S(x | r) <= 0``, or ``car_x == 0``) propose
    dropping both ``r`` and ``x`` so fixed-K refitting and the panel score decide symmetrically.
    """
    k, length = haplotypes.shape
    if k < 2 or length == 0:
        return ()
    a = assignments[:, 0]
    b = assignments[:, 1]
    known = active & (b < k)
    carriers = [np.flatnonzero(known & ((a == r) | (b == r))) for r in range(k)]
    ham = (haplotypes[:, None, :] != haplotypes[None, :, :]).sum(axis=2)
    np.fill_diagonal(ham, length + 1)

    cache: dict[tuple[int, int], float] = {}

    def stat(row_a: int, row_b: int) -> float:
        pair = (row_a, row_b)
        value = cache.get(pair)
        if value is None:
            value, _ = dropout_null_evidence(
                haplotypes, assignments, active, log_likelihoods, observed, row_a, row_b, carriers=carriers[row_a]
            )
            cache[pair] = value
        return value

    drops: set[int] = set()
    for r in range(k):
        if carriers[r].size == 0:
            continue
        min_h = int(ham[r].min())
        if min_h <= 0 or min_h > length:
            continue
        for x in np.flatnonzero(ham[r] == min_h):
            xi = int(x)
            if stat(r, xi) <= 0.0:
                if carriers[xi].size > 0 and stat(xi, r) > 0.0:
                    drops.add(r)
                else:
                    drops.add(r)
                    drops.add(xi)
    return tuple(sorted(drops))


def _winning_scores(
    values: Sequence[PanelScore],
    quantum: float,
    content: Callable[[FixedKSolution], bytes],
    *,
    reverse: bool,
) -> tuple[tuple[PanelScore, ...], TieClasses]:
    """(winning score class in decision order after the wide-class rule and smaller-K prior, TieClasses)."""
    classes = tie_classes(
        [score.log_score for score in values],
        fixed_policy("discovery.selection", quantum, reverse=reverse).quantum(),
        content=[content(score.solution) for score in values],
        secondary=[(score.k,) for score in values],
        descending=True,
        motion=NOISE_MOTION["nll"],
        reverse=reverse,
    )
    ordered = [values[int(index)] for index in classes.order if int(classes.classes[int(index)]) == 0]
    if classes.spans[0] > WIDE_CLASS_QUANTA * quantum:
        maximum = max(score.log_score for score in ordered)
        ordered = [score for score in ordered if score.log_score == maximum]
    best_k = min(score.k for score in ordered)
    return tuple(score for score in ordered if score.k == best_k), classes


def merge_dropout_shadows(
    winners: tuple[PanelScore, ...],
    *,
    likelihood: np.ndarray,
    observed: np.ndarray,
    active: np.ndarray,
    workspace: FixedKWorkspace,
    score_workspace: ScoreWorkspace,
    score_cache: dict[bytes, PanelScore],
    max_iterations: int,
    quantum: float,
    content: Callable[[FixedKSolution], bytes],
    reverse: bool,
    counter: TieCounter | None = None,
) -> tuple[tuple[PanelScore, ...], int, int, bool]:
    """Greedily eliminate dropout-null shadow rows from the selected panel set.

    Repeats at most ``K - 1`` times while any panel in the current winning set has a dropout shadow:
    collects all candidate ``(K - 1)`` deletions (1 start per asymmetric shadow, both starts per
    mutual pair), refits them via ``fit_panels`` (both usage schedules, recursive collapse), scores
    uncached endpoints via ``score_solutions``, and chooses the winning shadow-free/reduced class
    by discovery's score tie-class rule (recording each post-merge selection decision in
    ``counter`` when provided).

    Returns ``(winning_scores, exact_scores_added, cache_hits_added, merged_any)``.
    """
    if not winners or all(score.k < 2 for score in winners):
        return winners, 0, 0, False

    ll = np.where(observed[:, :, None], np.log(np.maximum(likelihood, _LIKELIHOOD_FLOOR)), 0.0)
    frontier = tuple(winners)
    max_steps = max(0, max(score.k for score in frontier) - 1)
    exact_added = 0
    hits_added = 0
    merged_any = False

    for _ in range(max_steps):
        clean: list[PanelScore] = []
        starts: list[np.ndarray] = []
        dirty_any = False
        for score in frontier:
            drops = shadow_drop_candidates(
                score.solution.haplotypes, score.solution.assignments, active, ll, observed
            )
            if not drops:
                clean.append(score)
                continue
            dirty_any = True
            for d in drops:
                starts.append(np.delete(score.solution.haplotypes, d, axis=0))
        if not dirty_any:
            break
        merged_any = True
        synchronized, refitted = fit_panels(workspace, starts, max_iterations)
        candidates = refitted if refitted else synchronized
        novel = [sol for sol in candidates if sol.key not in score_cache]
        hits_added += len(candidates) - len(novel)
        if novel:
            for scored in score_solutions(score_workspace, novel, active):
                score_cache[scored.solution.key] = scored
            exact_added += len(novel)
        by_key: dict[bytes, PanelScore] = {sc.solution.key: sc for sc in clean}
        for sol in candidates:
            by_key[sol.key] = score_cache[sol.key]
        pool = [by_key[key] for key in sorted(by_key)]
        frontier, classes = _winning_scores(pool, quantum, content, reverse=reverse)
        if counter is not None:
            counter.add("discovery.selection", classes)

    return frontier, exact_added, hits_added, merged_any
