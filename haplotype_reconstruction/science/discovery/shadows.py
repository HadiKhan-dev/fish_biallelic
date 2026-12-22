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
import hashlib
import math

import numpy as np

from haplotype_reconstruction.core.kernels import kernel, ro_view
from haplotype_reconstruction.core.parameters import require_int
from haplotype_reconstruction.core.ties import (
    NOISE_MOTION,
    TieClasses,
    TieCounter,
    fixed_policy,
    tie_classes,
)

from .fixed_k.assign import death_drop_costs
from .fixed_k.fit import fit_panels, fit_starts
from .fixed_k.workspace import FixedKWorkspace
from .marginal import PanelScore, ScoreWorkspace, score_solutions
from .panel import BinAssignments, FixedKSolution, panel_key, symmetric_class_cut, symmetric_orbit_cap
from .parameters import (
    MAX_SHADOW_BEAM_WIDTH,
    MAX_SHADOW_SCREEN_WIDTH,
    SHADOW_BEAM_WIDTH,
    SHADOW_DROP_PRESCREEN_WIDTH,
)

_LIKELIHOOD_FLOOR = 1e-300
SHADOW_SOFT_MARGIN = 1.0  # nats of S(r | x) over which dropout-shadow penalty tapers C^1 smoothly from 1 to 0 (D04-05)

__all__ = [
    "SHADOW_SOFT_MARGIN",
    "dropout_null_evidence",
    "dropout_shadow_penalty",
    "shadow_drop_candidates",
    "merge_dropout_shadows",
]


@kernel(
    overloads="i64[2]:ro, i64[1]:ro*2, i32[1]:ro*3, i16[1]:ro*2, b[1]:ro, f64[3]:ro, b[2]:ro, i64*2",
    cache=True, nogil=True,
)
def _dropout_null_evidence_binned_kernel(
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
    """Exact bit-for-bit 0/1-swap-invariant dropout-null evidence S(r | x) over RLE known-partner segments."""
    return _dropout_null_evidence_binned_kernel(
        ro_view(haplotypes),
        ro_view(bin_starts),
        ro_view(bin_stops),
        ro_view(seg_offsets),
        ro_view(seg_bstart),
        ro_view(seg_bstop),
        ro_view(seg_a),
        ro_view(seg_b),
        ro_view(active),
        ro_view(log_likelihoods),
        ro_view(observed),
        r,
        x,
    )


@kernel(overloads="i64, i32[1]:ro, i16[1]:ro*2, b[1]:ro", cache=True, nogil=True)
def _build_carrier_seg_index_kernel(k, seg_offsets, seg_a, seg_b, active):
    """Per-founder carrier counts and CSR index of active known-partner segments (seg_b < k) in (s, seg) order."""
    n = len(active)
    counts = np.zeros(k, dtype=np.int64)
    seg_counts = np.zeros(k, dtype=np.int64)
    seen = np.full(k, -1, dtype=np.int32)
    for s in range(n):
        if not active[s]:
            continue
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            a = int(seg_a[seg])
            b = int(seg_b[seg])
            if b < k:
                if seen[a] != s:
                    seen[a] = s
                    counts[a] += 1
                seg_counts[a] += 1
                if b != a:
                    if seen[b] != s:
                        seen[b] = s
                        counts[b] += 1
                    seg_counts[b] += 1
    offsets = np.zeros(k + 1, dtype=np.int64)
    for f in range(k):
        offsets[f + 1] = offsets[f] + seg_counts[f]
    total = int(offsets[k])
    car_sample = np.empty(total, dtype=np.int32)
    car_seg = np.empty(total, dtype=np.int32)
    cursor = offsets[:-1].copy()
    for s in range(n):
        if not active[s]:
            continue
        for seg in range(seg_offsets[s], seg_offsets[s + 1]):
            a = int(seg_a[seg])
            b = int(seg_b[seg])
            if b < k:
                pos = cursor[a]
                car_sample[pos] = np.int32(s)
                car_seg[pos] = np.int32(seg)
                cursor[a] = pos + 1
                if b != a:
                    pos = cursor[b]
                    car_sample[pos] = np.int32(s)
                    car_seg[pos] = np.int32(seg)
                    cursor[b] = pos + 1
    return counts, offsets, car_sample, car_seg


def _build_carrier_seg_index(k, seg_offsets, seg_a, seg_b, active):
    """Per-founder carrier counts and CSR index of active known-partner segments (seg_b < k) in (s, seg) order."""
    return _build_carrier_seg_index_kernel(
        k, ro_view(seg_offsets), ro_view(seg_a), ro_view(seg_b), ro_view(active)
    )


@kernel(
    overloads="i64[2]:ro, i64[1]:ro*2, i32[1]:ro*2, i16[1]:ro*2, f64[3]:ro, b[2]:ro, i64[1]:ro, i32[1]:ro*2, i64*2",
    cache=True, nogil=True,
)
def _dropout_null_evidence_indexed_kernel(
    haplotypes,
    bin_starts,
    bin_stops,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    log_likelihoods,
    observed,
    car_offsets,
    car_sample,
    car_seg,
    r,
    x,
):
    """Exact bit-for-bit indexed S(r | x) scanning only founder r's known-partner segments in (s, seg) order."""
    length = haplotypes.shape[1]
    c0 = car_offsets[r]
    c1 = car_offsets[r + 1]
    if c0 == c1:
        return 0.0, 0.0, 0
    any_diff = False
    for l in range(length):
        if haplotypes[r, l] != haplotypes[x, l]:
            any_diff = True
            break
    if not any_diff:
        return 0.0, 0.0, 0
    opp_hom = 0.0
    het_over_hom = 0.0
    hom_pen = 0.0
    hom_surplus = 0.0
    n_diff_obs = 0
    for idx in range(c0, c1):
        s = int(car_sample[idx])
        seg = int(car_seg[idx])
        a = int(seg_a[seg])
        b = int(seg_b[seg])
        lo = bin_starts[seg_bstart[seg]]
        hi = bin_stops[seg_bstop[seg] - 1]
        if a == r and b == r:
            for l in range(lo, hi):
                if observed[s, l] and haplotypes[r, l] != haplotypes[x, l]:
                    n_diff_obs += 1
                    opp_hom += log_likelihoods[s, l, 2 * haplotypes[r, l]] - log_likelihoods[s, l, 2 * haplotypes[x, l]]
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
                    elif delta > 0.0:
                        hom_surplus += delta
    return (het_over_hom + opp_hom) + hom_pen, hom_surplus, n_diff_obs


def _dropout_null_evidence_indexed_with_surplus(
    haplotypes,
    bin_starts,
    bin_stops,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    log_likelihoods,
    observed,
    car_offsets,
    car_sample,
    car_seg,
    r,
    x,
):
    """Exact indexed ``(S(r | x), D(r | x), n_diff_obs)`` scanning only founder ``r``'s known-partner segments."""
    return _dropout_null_evidence_indexed_kernel(
        ro_view(haplotypes),
        ro_view(bin_starts),
        ro_view(bin_stops),
        ro_view(seg_bstart),
        ro_view(seg_bstop),
        ro_view(seg_a),
        ro_view(seg_b),
        ro_view(log_likelihoods),
        ro_view(observed),
        ro_view(car_offsets),
        ro_view(car_sample),
        ro_view(car_seg),
        r,
        x,
    )


def _dropout_null_evidence_indexed(
    haplotypes,
    bin_starts,
    bin_stops,
    seg_bstart,
    seg_bstop,
    seg_a,
    seg_b,
    log_likelihoods,
    observed,
    car_offsets,
    car_sample,
    car_seg,
    r,
    x,
):
    """Exact bit-for-bit indexed S(r | x) scanning only founder r's known-partner segments in (s, seg) order."""
    val, _surplus, n_obs = _dropout_null_evidence_indexed_with_surplus(
        haplotypes,
        bin_starts,
        bin_stops,
        seg_bstart,
        seg_bstop,
        seg_a,
        seg_b,
        log_likelihoods,
        observed,
        car_offsets,
        car_sample,
        car_seg,
        r,
        x,
    )
    return val, n_obs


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


def _dropout_null_evidence_with_surplus(
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    active: np.ndarray,
    log_likelihoods: np.ndarray,
    observed: np.ndarray,
    r: int,
    x: int,
    *,
    carriers: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Return ``(S(r | x), D(r | x), n_diff_obs)`` on whole-block assignments (0/1-swap invariant)."""
    k = haplotypes.shape[0]
    a = assignments[:, 0]
    b = assignments[:, 1]
    car = np.flatnonzero(active & (b < k) & ((a == r) | (b == r))) if carriers is None else carriers
    if int(car.size) == 0:
        return 0.0, 0.0, 0
    diff_sites = np.flatnonzero(haplotypes[r] != haplotypes[x])
    if diff_sites.size == 0:
        return 0.0, 0.0, 0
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
        return 0.0, 0.0, 0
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
    hom_surplus = float(np.maximum(0.0, delta[m_hom_het]).sum()) if m_hom_het.any() else 0.0
    return (het_over_hom + opp_hom) + hom_pen, hom_surplus, n_diff_obs


def _shadow_weight(s_val: float, tau: float) -> float:
    """C^1 cubic smoothstep weight in [0, 1]: 1.0 at S <= 0, 0.0 at S >= tau (D04-05)."""
    if tau <= 0.0:
        return 1.0 if s_val <= 0.0 else 0.0
    if s_val <= 0.0:
        return 1.0
    if s_val >= tau:
        return 0.0
    u = s_val / tau
    return 1.0 - u * u * (3.0 - 2.0 * u)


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


@kernel(overloads="i64[2]:?", cache=True, nogil=True)
def _pairwise_hamming_i64(haplotypes):
    """Exact pairwise Hamming distance matrix (diagonal = L + 1) without a (K, K, L) temporary."""
    k, length = haplotypes.shape
    ham = np.empty((k, k), dtype=np.int64)
    diag_val = length + 1
    for i in range(k):
        ham[i, i] = diag_val
        for j in range(i + 1, k):
            d = 0
            for l in range(length):
                if haplotypes[i, l] != haplotypes[j, l]:
                    d += 1
            ham[i, j] = d
            ham[j, i] = d
    return ham


def dropout_shadow_penalty(
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    active: np.ndarray,
    log_likelihoods: np.ndarray,
    observed: np.ndarray,
    *,
    bin_assignments: BinAssignments | None = None,
    tau: float = SHADOW_SOFT_MARGIN,
) -> tuple[float, tuple[int, ...]]:
    """Smooth dropout-shadow penalty (nats) and candidate drop rows for a panel (D04-05).

    For every row ``r`` with active known-partner carriers and nearest Hamming partner(s) ``x``:
    computes non-dropout evidence ``S(r | x)`` and dropout-explainable surplus ``D(r | x)``
    (``HOM_over_HET`` positive gain). Applies C^1 smoothstep weight ``w(S)`` on ``[0, tau]``
    (exact 1.0 at ``S <= 0``, exact 0.0 at ``S >= tau``) so the shadow-adjusted panel score
    ``log_score - penalty`` varies smoothly across ``S == 0`` with zero discontinuity while
    stripping pure deletion-shadow surplus cleanly and preserving genuine non-dropout founders.
    Strictly 0/1 REF/ALT swap invariant and row-permutation invariant.
    """
    k, length = haplotypes.shape
    if k < 2 or length == 0:
        return 0.0, ()
    ham = _pairwise_hamming_i64(np.ascontiguousarray(haplotypes, dtype=np.int64))

    if bin_assignments is not None:
        rle = bin_assignments
        h_arr = np.ascontiguousarray(haplotypes, dtype=np.int64)
        act_arr = np.ascontiguousarray(active, dtype=np.bool_)
        ll_arr = np.ascontiguousarray(log_likelihoods, dtype=np.float64)
        obs_arr = np.ascontiguousarray(observed, dtype=np.bool_)
        carrier_counts, car_offsets, car_sample, car_seg = _build_carrier_seg_index(
            k, rle.seg_offsets, rle.seg_a, rle.seg_b, act_arr
        )
        cache: dict[tuple[int, int], tuple[float, float, int]] = {}

        def stat(row_a: int, row_b: int) -> tuple[float, float, int]:
            pair = (row_a, row_b)
            value = cache.get(pair)
            if value is None:
                val, surp, n_obs = _dropout_null_evidence_indexed_with_surplus(
                    h_arr,
                    rle.bin_starts,
                    rle.bin_stops,
                    rle.seg_bstart,
                    rle.seg_bstop,
                    rle.seg_a,
                    rle.seg_b,
                    ll_arr,
                    obs_arr,
                    car_offsets,
                    car_sample,
                    car_seg,
                    row_a,
                    row_b,
                )
                value = (float(val), float(surp), int(n_obs))
                cache[pair] = value
            return value

        has_car = lambda r_idx: int(carrier_counts[r_idx]) > 0
    else:
        a = assignments[:, 0]
        b = assignments[:, 1]
        known = active & (b < k)
        carriers = [np.flatnonzero(known & ((a == r) | (b == r))) for r in range(k)]
        cache_w: dict[tuple[int, int], tuple[float, float, int]] = {}

        def stat(row_a: int, row_b: int) -> tuple[float, float, int]:
            pair = (row_a, row_b)
            value = cache_w.get(pair)
            if value is None:
                val, surp, n_obs = _dropout_null_evidence_with_surplus(
                    haplotypes, assignments, active, log_likelihoods, observed, row_a, row_b, carriers=carriers[row_a]
                )
                value = (float(val), float(surp), int(n_obs))
                cache_w[pair] = value
            return value

        has_car = lambda r_idx: int(carriers[r_idx].size) > 0

    drops: set[int] = set()
    row_penalties: list[float] = []
    for r in range(k):
        if not has_car(r):
            continue
        min_h = int(ham[r].min())
        if min_h <= 0 or min_h > length:
            continue
        best_pen = 0.0
        for x in np.flatnonzero(ham[r] == min_h):
            xi = int(x)
            val_rx, surp_rx, n_obs_rx = stat(r, xi)
            if n_obs_rx <= 0:
                continue
            w_rx = _shadow_weight(val_rx, tau)
            if w_rx > 0.0:
                pen = w_rx * (max(0.0, surp_rx) + 1.0)
                if pen > best_pen:
                    best_pen = pen
                val_xr, _surp_xr, n_obs_xr = stat(xi, r)
                if has_car(xi) and n_obs_xr > 0 and _shadow_weight(val_xr, tau) == 0.0:
                    drops.add(r)
                else:
                    drops.add(r)
                    drops.add(xi)
        if best_pen > 0.0:
            row_penalties.append(best_pen)
    # Sort terms before fsum for exact row-permutation invariance.
    total_penalty = float(math.fsum(sorted(row_penalties))) if row_penalties else 0.0
    return total_penalty, tuple(sorted(drops))


def shadow_drop_candidates(
    haplotypes: np.ndarray,
    assignments: np.ndarray,
    active: np.ndarray,
    log_likelihoods: np.ndarray,
    observed: np.ndarray,
    *,
    bin_assignments: BinAssignments | None = None,
    tau: float = 0.0,
) -> tuple[int, ...]:
    """Row indices proposed for deletion by the symmetric dropout-null screen."""
    _pen, drops = dropout_shadow_penalty(
        haplotypes,
        assignments,
        active,
        log_likelihoods,
        observed,
        bin_assignments=bin_assignments,
        tau=float(tau),
    )
    return drops


_DEFAULT_SHADOW_DROP_CANDIDATES = shadow_drop_candidates


def _winning_scores(
    values: Sequence[PanelScore],
    quantum: float,
    content: Callable[[FixedKSolution], bytes],
    *,
    reverse: bool,
    effective_scores: Sequence[float] | None = None,
) -> tuple[tuple[PanelScore, ...], TieClasses]:
    """(winning score class in decision order under leader-anchored score bands and smaller-K prior, TieClasses)."""
    score_vals = (
        [float(score.log_score) for score in values]
        if effective_scores is None
        else [float(v) for v in effective_scores]
    )
    classes = tie_classes(
        score_vals,
        fixed_policy("discovery.selection", quantum, reverse=reverse).quantum(),
        content=[content(score.solution) for score in values],
        secondary=[(score.k,) for score in values],
        descending=True,
        motion=NOISE_MOTION["nll"],
        reverse=reverse,
    )
    ordered_idx = [int(index) for index in classes.order if int(classes.classes[int(index)]) == 0]
    maximum = max(score_vals[i] for i in ordered_idx)
    band = float(classes.quantum)
    if math.isfinite(maximum):
        ordered_idx = [i for i in ordered_idx if score_vals[i] >= maximum - band]
    else:
        ordered_idx = [i for i in ordered_idx if score_vals[i] == maximum]
    best_k = min(values[i].k for i in ordered_idx)
    return tuple(values[i] for i in ordered_idx if values[i].k == best_k), classes


def _cap_shadow_frontier(
    frontier: tuple[PanelScore, ...],
    cap: int,
    omissions: list[dict] | None,
    *,
    reverse: bool,
) -> tuple[PanelScore, ...]:
    """Bound a tied shadow-merge frontier to ``cap`` using whole (perm, 0/1-swap, mirror) orbits."""
    if len(frontier) <= cap:
        return frontier
    kept, dropped = symmetric_orbit_cap(frontier, lambda sc: sc.solution.haplotypes, cap, reverse=reverse)
    if omissions is not None and dropped > 0:
        omissions.append(
            dict(
                kind="tie_class_at_budget",
                cause="shadow_frontier_tie_class_at_budget",
                count=dropped,
                scope=f"K={frontier[0].k} shadow-merge winning class",
                count_kind="exact",
            )
        )
    return tuple(kept)


def _score_key_digest(key: bytes) -> bytes:
    """Compact 160-bit digest of a panel key for eviction-immune exact-score backstop accounting."""
    return hashlib.blake2b(key, digest_size=20).digest()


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
    beam_width: int = SHADOW_BEAM_WIDTH,
    screen_width: int = SHADOW_DROP_PRESCREEN_WIDTH,
    exact_budget: int | None = None,
    omissions: list[dict] | None = None,
    seen_scored_keys: set[bytes] | None = None,
    scalar_scores: dict[bytes, tuple[float, float, float, float]] | None = None,
) -> tuple[tuple[PanelScore, ...], int, int, bool]:
    """Greedily eliminate dropout-null shadow rows from the selected panel set.

    When ``archive_scores`` is supplied (e.g. ``SearchState.class_scores``), all shadow-free archived
    panels at founder counts ``<= max(score.k for score in winners)`` compete alongside the reduced
    refits before selecting the surviving winning set (overfitted archived panels above the rejected
    pre-merge founder count are excluded).

    The winning frontier is capped to ``2 * beam_width`` by whole symmetric orbits, per-panel drops
    above ``2 * pre_width`` are pre-screened in ``O(N B_hmm K^2)`` via :func:`death_drop_costs`,
    cross-frontier drop starts above ``2 * screen_width`` are screened by fixed-row NLL before
    :func:`fit_panels`, and novel exact scores are bounded by ``exact_budget`` (default ``O(K)``).
    """
    require_int(beam_width, "beam_width", low=1, high=MAX_SHADOW_BEAM_WIDTH, error=ValueError)
    require_int(screen_width, "screen_width", low=1, high=MAX_SHADOW_SCREEN_WIDTH, error=ValueError)
    if exact_budget is not None:
        require_int(exact_budget, "exact_budget", low=0, error=ValueError)
    if not winners or all(score.k < 2 for score in winners):
        return winners, 0, 0, False

    ll = workspace.log_probs
    frontier_cap = 2 * int(beam_width)
    initial_frontier = _cap_shadow_frontier(tuple(winners), frontier_cap, omissions, reverse=reverse)
    initial_keys = tuple(sc.solution.key for sc in initial_frontier)
    frontier = initial_frontier
    max_archive_k = max(score.k for score in frontier)
    max_steps = max(0, max_archive_k - 1)
    budget = max(48, 12 * max_archive_k) if exact_budget is None else int(exact_budget)
    scr_width = int(screen_width)
    pre_width = max(int(SHADOW_DROP_PRESCREEN_WIDTH), scr_width)
    screen_q = fixed_policy("discovery.start_screen", workspace.quanta.nll, reverse=reverse).quantum()
    exact_added = 0
    hits_added = 0
    if clean_cache is None:
        clean_cache = {}
    if seen_scored_keys is None:
        seen_scored_keys = {_score_key_digest(key) for key in score_cache}

    penalty_cache: dict[bytes, tuple[float, tuple[int, ...]]] = {}

    def _panel_shadow_info(sc: PanelScore) -> tuple[float, tuple[int, ...]]:
        key = sc.solution.key
        cached = penalty_cache.get(key)
        if cached is not None:
            return cached
        if shadow_drop_candidates is _DEFAULT_SHADOW_DROP_CANDIDATES:
            pen, drops = dropout_shadow_penalty(
                sc.solution.haplotypes,
                sc.solution.assignments,
                active,
                ll,
                observed,
                bin_assignments=sc.solution.bin_assignments,
                tau=SHADOW_SOFT_MARGIN,
            )
        else:
            drops = tuple(
                shadow_drop_candidates(
                    sc.solution.haplotypes,
                    sc.solution.assignments,
                    active,
                    ll,
                    observed,
                    bin_assignments=sc.solution.bin_assignments,
                )
            )
            pen = float(len(drops))
        res = (float(pen), drops)
        penalty_cache[key] = res
        clean_cache[key] = pen == 0.0
        return res

    for _ in range(max_steps):
        prev_keys = tuple(sc.solution.key for sc in frontier)
        start_by_key: dict[bytes, np.ndarray] = {}
        dirty_any = False
        for score in frontier:
            pen, drops = _panel_shadow_info(score)
            if not drops or pen <= 0.0:
                continue
            dirty_any = True
            if len(drops) > 2 * pre_width and exact_added < budget:
                drop_costs = death_drop_costs(workspace, score.solution.haplotypes)
                cls_res = tie_classes(
                    [float(drop_costs[d]) for d in drops],
                    screen_q,
                    content=[np.ascontiguousarray(score.solution.haplotypes[d], dtype=np.int8).tobytes() for d in drops],
                    reverse=reverse,
                )
                ordered_d = [drops[int(i)] for i in cls_res.order]
                ranked_d = [int(cls_res.classes[int(i)]) for i in cls_res.order]
                kept_d, _ = symmetric_class_cut(
                    ordered_d,
                    ranked_d,
                    pre_width,
                    lambda d, h=score.solution.haplotypes: np.delete(h, d, axis=0),
                    omissions,
                    cause="shadow_drop_prescreen",
                    scope=f"K={score.k - 1} shadow drop pre-screen",
                    reverse=reverse,
                )
            else:
                kept_d = list(drops)
            if exact_added >= budget:
                continue
            for d in kept_d:
                cand = np.ascontiguousarray(np.delete(score.solution.haplotypes, d, axis=0), dtype=np.int64)
                start_by_key.setdefault(panel_key(cand), cand)
        if not dirty_any:
            break
        if exact_added >= budget:
            if omissions is not None:
                is_ranked = exact_added > 0
                omissions.append(
                    dict(
                        kind="backstop" if is_ranked else "tie_class_at_budget",
                        cause="shadow_exact_score_ranked_truncation"
                        if is_ranked
                        else "shadow_exact_score_tie_class_at_budget",
                        count=max(1, sum(1 for sc in frontier if not clean_cache.get(sc.solution.key, False))),
                        scope="shadow-merge novel scored panels",
                        count_kind="lower_bound",
                    )
                )
            break
        starts = [start_by_key[key] for key in sorted(start_by_key, reverse=reverse)]
        if len(starts) > 2 * scr_width:
            by_k: dict[int, list[np.ndarray]] = {}
            for cand in starts:
                by_k.setdefault(int(cand.shape[0]), []).append(cand)
            screened_starts: list[np.ndarray] = []
            for k_s in sorted(by_k):
                group = by_k[k_s]
                if len(group) <= 2 * scr_width:
                    screened_starts.extend(group)
                    continue
                fits = fit_starts(workspace, group, 0)
                cls_res = tie_classes(
                    [float(fit[5]) for fit in fits],
                    screen_q,
                    content=[panel_key(cand) for cand in group],
                    reverse=reverse,
                )
                ordered_s = [group[int(i)] for i in cls_res.order]
                ranked_s = [int(cls_res.classes[int(i)]) for i in cls_res.order]
                kept_s, _ = symmetric_class_cut(
                    ordered_s,
                    ranked_s,
                    scr_width,
                    lambda cand: cand,
                    omissions,
                    cause="shadow_drop_screen",
                    scope=f"K={k_s} shadow drop fixed-row NLL screen",
                    reverse=reverse,
                )
                screened_starts.extend(kept_s)
            starts = screened_starts
        synchronized, refitted = fit_panels(workspace, starts, max_iterations, omissions=omissions)
        candidates = refitted if refitted else synchronized
        cached_scores: dict[bytes, PanelScore] = {}
        novel = []
        novel_keys: set[bytes] = set()
        unseen_count = 0
        for sol in candidates:
            if sol.key in cached_scores or sol.key in novel_keys:
                continue
            digest = _score_key_digest(sol.key)
            hit = score_cache.get(sol.key)
            if hit is not None:
                cached_scores[sol.key] = hit
                seen_scored_keys.add(digest)
                if scalar_scores is not None and digest not in scalar_scores:
                    scalar_scores[digest] = (hit.log_likelihood, hit.log_k_prior, hit.log_set_code, hit.log_score)
            elif scalar_scores is not None and digest in scalar_scores:
                vals = scalar_scores[digest]
                rebuilt = PanelScore(sol, vals[0], vals[1], vals[2], vals[3])
                cached_scores[sol.key] = rebuilt
                score_cache[sol.key] = rebuilt
                seen_scored_keys.add(digest)
            else:
                novel.append(sol)
                novel_keys.add(sol.key)
                if digest not in seen_scored_keys:
                    unseen_count += 1
        if unseen_count and ((exact_added >= budget and exact_added > 0) or exact_added + unseen_count > 2 * budget):
            if omissions is not None:
                is_ranked = exact_added >= budget and exact_added > 0
                omissions.append(
                    dict(
                        kind="backstop" if is_ranked else "tie_class_at_budget",
                        cause="shadow_exact_score_ranked_truncation"
                        if is_ranked
                        else "shadow_exact_score_tie_class_at_budget",
                        count=unseen_count,
                        scope="shadow-merge novel scored panels",
                        count_kind="exact",
                    )
                )
            break
        hits_added += len(candidates) - len(novel)
        if novel:
            for scored in score_solutions(score_workspace, novel, active):
                digest = _score_key_digest(scored.solution.key)
                cached_scores[scored.solution.key] = scored
                score_cache[scored.solution.key] = scored
                seen_scored_keys.add(digest)
                if scalar_scores is not None:
                    scalar_scores[digest] = (
                        scored.log_likelihood,
                        scored.log_k_prior,
                        scored.log_set_code,
                        scored.log_score,
                    )
            exact_added += unseen_count
        # Smooth shadow-adjusted competition (D04-05): keep frontier panels in the pool at
        # ``log_score - dropout_shadow_penalty`` alongside reduced drop refits and archived panels.
        by_key_sc: dict[bytes, PanelScore] = {sc.solution.key: sc for sc in frontier}
        for sol in candidates:
            by_key_sc[sol.key] = cached_scores[sol.key]
        if archive_scores is not None:
            for k_cand, archived_group in archive_scores.items():
                if k_cand > max_archive_k:
                    continue
                for archived in archived_group:
                    by_key_sc.setdefault(archived.solution.key, archived)
        pool = [by_key_sc[key] for key in sorted(by_key_sc)]
        eff_scores = [sc.log_score - _panel_shadow_info(sc)[0] for sc in pool]
        frontier, classes = _winning_scores(pool, quantum, content, reverse=reverse, effective_scores=eff_scores)
        frontier = _cap_shadow_frontier(frontier, frontier_cap, omissions, reverse=reverse)
        if counter is not None:
            counter.add("discovery.selection", classes)
        if tuple(sc.solution.key for sc in frontier) == prev_keys:
            break

    merged_any = tuple(sc.solution.key for sc in frontier) != initial_keys
    return frontier, exact_added, hits_added, merged_any
