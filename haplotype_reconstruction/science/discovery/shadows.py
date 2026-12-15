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

summed over active known-partner carriers (or known-partner RLE segments with ``seg_b < K``,
NEVER ``seg_cat == 0``, so tied category-0 meets ``(r, K)`` never index out of bounds!) of ``r``
and observed sites where ``H[r] != H[x]``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from haplotype_reconstruction.core.kernels import kernel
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
from .panel import BinAssignments, FixedKSolution

_LIKELIHOOD_FLOOR = 1e-300

__all__ = ["dropout_null_evidence", "shadow_drop_candidates", "merge_dropout_shadows"]


@kernel(
    overloads="i64[2]:?, i64[1]:ro, i64[1]:ro, i32[1]:ro*3, i16[1]:ro, i16[1]:ro, b[1]:?, f64[3]:?, b[2]:?, i64, i64",
    cache=True, nogil=True,
)
def _dropout_null_evidence_binned(
    haplotypes,
    bin_starts,
    bin_stops,
    seg_offsets,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    active,
    log_likelihoods,
    observed,
    r,
    x,
):
    """Exact bit-for-bit 0/1-swap-invariant dropout-null evidence S(r | x) over RLE known-partner segments.

    CRITICAL (Wave 0A Catch #4a): guards known-partner segments strictly on ``seg_b[seg] < k``,
    never ``seg_cat == 0``, because a tied category-0 meet like ``{(r, 1), (r, 2)}`` produces
    ``seg_cat == 0`` with ``seg_a == r, seg_b == k``.
    Returns ``(S(r | x), n_car, n_diff_obs)``.
    """
    k, length = haplotypes.shape
    n = len(active)
    any_diff = False
    for l in range(length):
        if haplotypes[r, l] != haplotypes[x, l]:
            any_diff = True
            break

    if not any_diff:
        n_car = 0
        for s in range(n):
            if not active[s]:
                continue
            for seg in range(seg_offsets[s], seg_offsets[s + 1]):
                a = int(seg_a[seg])
                b = int(seg_b[seg])
                if b < k and (a == r or b == r):
                    n_car += 1
                    break
        return 0.0, n_car, 0

    opp_hom = 0.0
    het_over_hom = 0.0
    hom_pen = 0.0
    n_car = 0
    n_diff_obs = 0
    for s in range(n):
        if not active[s]:
            continue
        has_car = False
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            a = int(seg_a[seg])
            b = int(seg_b[seg])
            if b >= k or (a != r and b != r):
                continue
            has_car = True
            lo = bin_starts[seg_bstart[seg]]
            hi = bin_stops[seg_bstop[seg] - 1]
            if a == r and b == r:
                for l in range(lo, hi):
                    if observed[s, l] and haplotypes[r, l] != haplotypes[x, l]:
                        n_diff_obs += 1
                        gr = 2 * haplotypes[r, l]
                        gx = 2 * haplotypes[x, l]
                        opp_hom += log_likelihoods[s, l, gr] - log_likelihoods[s, l, gx]
            else:
                p = b if a == r else a
                for l in range(lo, hi):
                    if observed[s, l] and haplotypes[r, l] != haplotypes[x, l]:
                        n_diff_obs += 1
                        hr = haplotypes[r, l]
                        hx = haplotypes[x, l]
                        hp = haplotypes[p, l]
                        delta = log_likelihoods[s, l, hr + hp] - log_likelihoods[s, l, hx + hp]
                        if hr != hp:
                            het_over_hom += delta
                        elif delta < 0.0:
                            hom_pen += delta
        if has_car:
            n_car += 1
    if n_car == 0:
        return 0.0, 0, 0
    return (het_over_hom + opp_hom) + hom_pen, n_car, n_diff_obs


@kernel(overloads="i64, i32[1]:ro, i16[1]:ro, i16[1]:ro, b[1]:?", cache=True, nogil=True)
def _binned_known_carrier_counts(k, seg_offsets, seg_a, seg_b, active):
    """Per-founder count of active samples with at least one known-partner segment (seg_b < k)."""
    n = len(active)
    counts = np.zeros(k, dtype=np.int64)
    seen = np.empty(k, dtype=np.int32)
    for f in range(k):
        seen[f] = -1
    for s in range(n):
        if not active[s]:
            continue
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            a = int(seg_a[seg])
            b = int(seg_b[seg])
            if b < k:
                if a < k and seen[a] != s:
                    seen[a] = s
                    counts[a] += 1
                if seen[b] != s:
                    seen[b] = s
                    counts[b] += 1
    return counts


def _dropout_null_evidence_with_obs(
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    active: np.ndarray,
    log_likelihoods: np.ndarray,
    observed: np.ndarray,
    r: int,
    x: int,
    *,
    carriers: np.ndarray | None = None,
    bin_assignments: BinAssignments | None = None,
) -> tuple[float, int, int]:
    """Cell-wise symmetric dropout-null LLR ``S(r | x)``, carrier count, and observed differing cell count."""
    if bin_assignments is not None:
        rle = bin_assignments
        val, n_car, n_diff_obs = _dropout_null_evidence_binned(
            np.ascontiguousarray(haplotypes, dtype=np.int64),
            rle.bin_starts,
            rle.bin_stops,
            rle.seg_offsets,
            rle.seg_bstart,
            rle.seg_bstop,
            rle.seg_a,
            rle.seg_b,
            np.ascontiguousarray(active, dtype=np.bool_),
            np.ascontiguousarray(log_likelihoods, dtype=np.float64),
            np.ascontiguousarray(observed, dtype=np.bool_),
            int(r),
            int(x),
        )
        return float(val), int(n_car), int(n_diff_obs)

    k = haplotypes.shape[0]
    a = assignments[:, 0]
    b = assignments[:, 1]
    if carriers is None:
        car = np.flatnonzero(active & (b < k) & ((a == r) | (b == r)))
    else:
        car = carriers
    n_car = int(car.size)
    if n_car == 0:
        return 0.0, 0, 0
    diff_sites = np.flatnonzero(haplotypes[r] != haplotypes[x])
    if diff_sites.size == 0:
        return 0.0, n_car, 0

    a_c = a[car]
    b_c = b[car]
    is_hom_rr = (a_c == r) & (b_c == r)
    partner = np.where(a_c == r, b_c, a_c)

    hr = haplotypes[r, diff_sites]
    hx = haplotypes[x, diff_sites]
    hp = haplotypes[partner][:, diff_sites]
    obs_cd = observed[car][:, diff_sites]
    n_diff_obs = int(np.count_nonzero(obs_cd))
    if n_diff_obs == 0:
        return 0.0, n_car, 0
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
    return (het_over_hom + opp_hom) + hom_pen, n_car, n_diff_obs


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
    bin_assignments: BinAssignments | None = None,
) -> tuple[float, int]:
    """Cell-wise symmetric dropout-null log-likelihood ratio ``S(r | x)`` and carrier count of ``r``.

    When ``bin_assignments`` is supplied, evaluates ``S(r | x)`` across every known-partner RLE
    segment (guarded strictly on ``seg_b < K``, never ``seg_cat == 0``), bit-for-bit invariant
    under REF/ALT (0/1) exchange.
    """
    val, n_car, _ = _dropout_null_evidence_with_obs(
        haplotypes,
        assignments,
        active,
        log_likelihoods,
        observed,
        r,
        x,
        carriers=carriers,
        bin_assignments=bin_assignments,
    )
    return val, n_car


def shadow_drop_candidates(
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    active: np.ndarray,
    log_likelihoods: np.ndarray,
    observed: np.ndarray,
    *,
    bin_assignments: BinAssignments | None = None,
) -> tuple[int, ...]:
    """Row indices proposed for deletion by the symmetric dropout-null screen."""
    k, length = haplotypes.shape
    if k < 2 or length == 0:
        return ()
    ham = (haplotypes[:, None, :] != haplotypes[None, :, :]).sum(axis=2)
    np.fill_diagonal(ham, length + 1)

    if bin_assignments is not None:
        rle = bin_assignments
        h_arr = np.ascontiguousarray(haplotypes, dtype=np.int64)
        act_arr = np.ascontiguousarray(active, dtype=np.bool_)
        ll_arr = np.ascontiguousarray(log_likelihoods, dtype=np.float64)
        obs_arr = np.ascontiguousarray(observed, dtype=np.bool_)
        carrier_counts = _binned_known_carrier_counts(k, rle.seg_offsets, rle.seg_a, rle.seg_b, act_arr)
        cache: dict[tuple[int, int], tuple[float, int]] = {}

        def stat_binned(row_a: int, row_b: int) -> tuple[float, int]:
            pair = (row_a, row_b)
            value = cache.get(pair)
            if value is None:
                val, _, n_obs = _dropout_null_evidence_binned(
                    h_arr,
                    rle.bin_starts,
                    rle.bin_stops,
                    rle.seg_offsets,
                    rle.seg_bstart,
                    rle.seg_bstop,
                    rle.seg_a,
                    rle.seg_b,
                    act_arr,
                    ll_arr,
                    obs_arr,
                    row_a,
                    row_b,
                )
                value = (float(val), int(n_obs))
                cache[pair] = value
            return value

        drops: set[int] = set()
        for r in range(k):
            if carrier_counts[r] == 0:
                continue
            min_h = int(ham[r].min())
            if min_h <= 0 or min_h > length:
                continue
            for x in np.flatnonzero(ham[r] == min_h):
                xi = int(x)
                val_rx, n_obs_rx = stat_binned(r, xi)
                if n_obs_rx > 0 and val_rx <= 0.0:
                    val_xr, n_obs_xr = stat_binned(xi, r)
                    if carrier_counts[xi] > 0 and n_obs_xr > 0 and val_xr > 0.0:
                        drops.add(r)
                    else:
                        drops.add(r)
                        drops.add(xi)
        return tuple(sorted(drops))

    a = assignments[:, 0]
    b = assignments[:, 1]
    known = active & (b < k)
    carriers = [np.flatnonzero(known & ((a == r) | (b == r))) for r in range(k)]

    cache_whole: dict[tuple[int, int], tuple[float, int]] = {}

    def stat(row_a: int, row_b: int) -> tuple[float, int]:
        pair = (row_a, row_b)
        value = cache_whole.get(pair)
        if value is None:
            val, _, n_obs = _dropout_null_evidence_with_obs(
                haplotypes, assignments, active, log_likelihoods, observed, row_a, row_b, carriers=carriers[row_a]
            )
            value = (val, n_obs)
            cache_whole[pair] = value
        return value

    drops = set()
    for r in range(k):
        if carriers[r].size == 0:
            continue
        min_h = int(ham[r].min())
        if min_h <= 0 or min_h > length:
            continue
        for x in np.flatnonzero(ham[r] == min_h):
            xi = int(x)
            val_rx, n_obs_rx = stat(r, xi)
            if n_obs_rx > 0 and val_rx <= 0.0:
                val_xr, n_obs_xr = stat(xi, r)
                if carriers[xi].size > 0 and n_obs_xr > 0 and val_xr > 0.0:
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
    archive_scores: Mapping[int, tuple[PanelScore, ...]] | None = None,
    clean_cache: dict[bytes, bool] | None = None,
) -> tuple[tuple[PanelScore, ...], int, int, bool]:
    """Greedily eliminate dropout-null shadow rows from the selected panel set.

    When ``archive_scores`` is supplied (e.g. ``SearchState.class_scores``), all shadow-free archived
    panels at founder counts ``<= max(score.k for score in winners)`` compete alongside the reduced
    refits before selecting the surviving winning set (overfitted archived panels above the rejected
    pre-merge founder count are excluded).
    """
    if not winners or all(score.k < 2 for score in winners):
        return winners, 0, 0, False

    ll = workspace.log_probs
    frontier = tuple(winners)
    max_archive_k = max(score.k for score in frontier)
    max_steps = max(0, max_archive_k - 1)
    exact_added = 0
    hits_added = 0
    merged_any = False
    if clean_cache is None:
        clean_cache = {}

    def _is_shadow_free(sc: PanelScore) -> bool:
        key = sc.solution.key
        cached = clean_cache.get(key)
        if cached is not None:
            return cached
        is_clean = not shadow_drop_candidates(
            sc.solution.haplotypes,
            sc.solution.assignments,
            active,
            ll,
            observed,
            bin_assignments=sc.solution.bin_assignments,
        )
        clean_cache[key] = is_clean
        return is_clean

    for _ in range(max_steps):
        clean: list[PanelScore] = []
        starts: list[np.ndarray] = []
        dirty_any = False
        for score in frontier:
            drops = shadow_drop_candidates(
                score.solution.haplotypes,
                score.solution.assignments,
                active,
                ll,
                observed,
                bin_assignments=score.solution.bin_assignments,
            )
            if not drops:
                clean_cache[score.solution.key] = True
                clean.append(score)
                continue
            clean_cache[score.solution.key] = False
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
        if archive_scores is not None:
            for k_cand, archived_group in archive_scores.items():
                if k_cand > max_archive_k:
                    continue
                for archived in archived_group:
                    if archived.solution.key not in by_key and _is_shadow_free(archived):
                        by_key[archived.solution.key] = archived
        pool = [by_key[key] for key in sorted(by_key)]
        frontier, classes = _winning_scores(pool, quantum, content, reverse=reverse)
        if counter is not None:
            counter.add("discovery.selection", classes)

    return frontier, exact_added, hits_added, merged_any
