"""Binned emissions of one joined batch, centre-anchored Morgan binning, and per-edge switch penalties.

The join scores a panel per sample by a Viterbi programme over unordered pairs of panel paths
(:mod:`.objective`) on *binned* emissions: each input component j is split into centre-anchored Morgan
bins of genetic width at most ``max_bin_morgans`` (empty bins omitted; sparse bins with fewer
than ``min_bin_sites`` sites coalesced mirror-symmetrically up to ``bin_merge_max_morgans``;
zero-span coldspots collapse to one bin), and the emission of the founder pair (a, c) (local rows of block j) at
bin t is the sum over the bin's usable sites of the robust, floored centred log Bayes factor

    e = max(log P~(g | a, c), CENTRED_FLOOR) - CENTER,

where P~(g | a, c) is the sample's centred genotype likelihood (see :mod:`science.shared.emissions`)
under the graded predictive distribution. A certain pair gives dosage a + c.
Different source rows draw independent Bernoulli alleles. Copies from the
same row share one latent allele, so their dosage is always homozygous.

Each non-empty bin carries its endpoint-midpoint cumulative Morgan centre
``0.5 * (M[start] + M[stop - 1])``. The copying-model switch penalty across edge ``(t - 1) -> t``
is ``path_strength(corrected) * c(rho(d_t), K)`` where ``d_t = max(0, M_bin[t] - M_bin[t - 1])``
(floored through :data:`science.shared.copying.RESET_PROBABILITY_FLOOR`) and ``K`` is the largest
founder count among the batch's input components, scaled by the continuous Morgan batch-length
factor with sparse-array site guard
``max(1, sqrt(min(span_morgans / length_reference_morgans, total_sites / length_reference_sites)))``.

Usable sites are kept (discovery) sites at which at least one founder of the block is called; a
sample whose likelihoods are uniform or sum to zero at a site contributes nothing there. Values
are float64, accumulated per (sample, pair, bin) in site order.

Owns: centre-anchored Morgan binning, per-edge switch penalties, emission layout and site/bin aggregation.
Must not: read files, environment, live memory or clocks, or emit logs/warnings.
Method: docs/methods/assembly.md#aj01.
Invariant: Bins never cross blocks; binning is chromosome-mirror symmetric; evidence normalisation
uses float32 and sums use float64.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel, ro_view
from haplotype_reconstruction.science.shared.copying import COPYING_RATE, reset_probability, switch_cost
from haplotype_reconstruction.science.shared.emissions import (
    CENTER,
    centred_likelihoods,
    robust_log_likelihood,
)

from ...shared.symmetry import ceil_snap as _ceil_snap  # noqa: F401
from ...shared.symmetry import split_center_anchored
from ..pairs import emission_pair_index as pair_index  # noqa: F401 (re-exported to join/ and tests)
from ..parameters import JoinParameters, path_strength
from ..prepared import ASSEMBLY_CODES, assembly_likelihood, assembly_pair_code, scoring_alleles

if TYPE_CHECKING:
    from haplotype_reconstruction.contracts.assembly import JoinInputs
    from haplotype_reconstruction.contracts.panels import ComponentPanel


_CEIL_SNAP_TOLERANCE = 1e-11
_MIDPOINT_TOLERANCE = 1e-11
_FLOOR_SNAP_TOLERANCE = 1e-11
_COORD_ULP_SCALE = 1e-13


def _symmetric_coalesce_bins(
    spans: list[tuple[int, int]],
    pos: np.ndarray,
    m: np.ndarray,
    *,
    has_map: bool,
    fallback_rate: float,
    min_sites: int,
    max_merge_morgans: float,
    coord_scale: float,
) -> list[tuple[int, int]]:
    """Mirror-symmetric, parity-cliff-free coalescing of sparse join bins (< ``min_sites``) within a block (D06-34).

    Eliminates discrete ``run_len % 2 / % 4 == 3`` local-minimum graph-contraction cascades while preserving
    exact chromosome-mirror symmetry, ``O(M)`` runtime on sparse arrays, ``<= max_merge_morgans`` span cap,
    and an exact zero-work no-op on dense WGS where every bin already has at least ``min_sites`` sites:

    1. Maximal contiguous runs of sparse bins (``e - s < min_sites``) are coalesced onto a center-anchored
       fixed-width Morgan grid (:func:`split_center_anchored`) targeting ``min_sites + 1`` sites per bin
       (capped at ``max_merge_morgans``), trimming at most the two ends of groups whose outer-endpoint span
       exceeds ``max_merge_morgans``.
    2. Remaining isolated sparse bins are absorbed symmetrically into their closest eligible neighbor
       (``span_dm <= max_merge_morgans``, breaking ties by ``(sites, bp)`` and performing a symmetric
       triple merge on exact mirror ties when within cap; over-cap multi-edge conflicts resolve
       symmetrically without cascading).
    """
    m0 = len(spans)
    if m0 <= 1 or min_sites <= 1 or max_merge_morgans <= 0.0:
        return list(spans)
    if not any(e - s < min_sites for s, e in spans):
        return list(spans)

    dm_tol = max(_CEIL_SNAP_TOLERANCE * max(max_merge_morgans, 1e-6), _COORD_ULP_SCALE * coord_scale)
    # Include subtractive roundoff at both endpoints even at the
    # numerical tolerance itself, after reflecting map coordinates.
    max_dm = max_merge_morgans + dm_tol + 4.0 * np.spacing(max(1.0, coord_scale))

    lo_site = [s for s, _ in spans]
    hi_site = [e for _, e in spans]
    lo_idx = np.fromiter(lo_site, dtype=np.int64, count=m0)
    hi_idx = np.fromiter((e - 1 for e in hi_site), dtype=np.int64, count=m0)
    lo_pos = pos[lo_idx]
    hi_pos = pos[hi_idx]
    lo_m = m[lo_idx] if has_map else None
    hi_m = m[hi_idx] if has_map else None

    def span_dm(u: int, v: int) -> float:
        if not has_map:
            return float((hi_pos[v] - lo_pos[u]) * fallback_rate)
        diff = float(hi_m[v] - lo_m[u])  # type: ignore[index]
        return diff if diff > 0.0 else 0.0

    def split_within_cap(items: list[tuple[int, int]], r_lo: int, r_hi: int, target_width: float) -> list[tuple[int, int]]:
        """Group ``items[r_lo:r_hi]`` mirror-symmetrically so every multi-item group has ``span_dm <= max_dm``."""
        n = r_hi - r_lo
        if n <= 1:
            return [(items[r_lo][0], items[r_hi - 1][1])]
        u_first = items[r_lo][0]
        u_last = items[r_hi - 1][1] - 1
        g_span = span_dm(u_first, u_last)
        w = min(float(target_width), max_merge_morgans)
        if g_span <= max_dm and g_span <= w + dm_tol:
            return [(u_first, u_last + 1)]
        if n == 2 and g_span > max_dm:
            return [items[r_lo], items[r_lo + 1]]

        idx_lo = np.fromiter((items[i][0] for i in range(r_lo, r_hi)), dtype=np.int64, count=n)
        idx_hi = np.fromiter((items[i][1] - 1 for i in range(r_lo, r_hi)), dtype=np.int64, count=n)
        if not has_map:
            p0 = lo_pos[u_first]
            p1 = hi_pos[u_last]
            d_left = 0.5 * ((lo_pos[idx_lo] - p0) + (hi_pos[idx_hi] - p0)).astype(np.float64) * fallback_rate
            d_right = 0.5 * ((p1 - hi_pos[idx_hi]) + (p1 - lo_pos[idx_lo])).astype(np.float64) * fallback_rate
        else:
            m0_val = lo_m[u_first]  # type: ignore[index]
            m1_val = hi_m[u_last]  # type: ignore[index]
            d_left = 0.5 * ((lo_m[idx_lo] - m0_val) + (hi_m[idx_hi] - m0_val))  # type: ignore[index]
            d_right = 0.5 * ((m1_val - hi_m[idx_hi]) + (m1_val - lo_m[idx_lo]))  # type: ignore[index]

        groups = split_center_anchored(r_lo, r_hi, d_left, d_right, g_span, w, coord_scale)
        out_groups: list[tuple[int, int]] = []
        for g_lo, g_hi in groups:
            first_item, last_item = items[g_lo], items[g_hi - 1]
            if g_hi - g_lo == 1 or span_dm(first_item[0], last_item[1] - 1) <= max_dm:
                out_groups.append((first_item[0], last_item[1]))
                continue
            # Item midpoints fit a single grid cell, but endpoints may
            # project past it. After excluding both edge items the entire
            # interior lies between those two midpoints, hence fits. Keep
            # one edge when its inclusion is feasible and strictly tighter.
            # No recursive re-binning, even for nested large gaps.
            keep_left = span_dm(first_item[0], items[g_hi - 2][1] - 1)
            keep_right = span_dm(items[g_lo + 1][0], last_item[1] - 1)
            if keep_left <= max_dm and keep_left < keep_right - dm_tol:
                out_groups.append((first_item[0], items[g_hi - 2][1]))
                out_groups.append(last_item)
            elif keep_right <= max_dm and keep_right < keep_left - dm_tol:
                out_groups.append(first_item)
                out_groups.append((items[g_lo + 1][0], last_item[1]))
            else:
                out_groups.append(first_item)
                if g_hi - g_lo > 2:
                    out_groups.append((items[g_lo + 1][0], items[g_hi - 2][1]))
                out_groups.append(last_item)
        return out_groups

    # Step 1: Center-anchored coalescing of each maximal contiguous run of sparse bins.
    base_items = [(i, i + 1) for i in range(m0)]
    cur: list[tuple[int, int]] = []
    i = 0
    while i < m0:
        if hi_site[i] - lo_site[i] >= min_sites:
            cur.append((i, i + 1))
            i += 1
            continue
        r_lo = i
        while i < m0 and hi_site[i] - lo_site[i] < min_sites:
            i += 1
        r_hi = i
        if r_hi - r_lo == 1:
            cur.append((r_lo, r_hi))
            continue
        run_dm = span_dm(r_lo, r_hi - 1)
        run_sites = hi_site[r_hi - 1] - lo_site[r_lo]
        if run_dm <= max_dm and (run_sites < 2 * min_sites or run_dm <= dm_tol):
            cur.append((r_lo, r_hi))
        else:
            w_run = min(max_merge_morgans, run_dm * (float(min_sites) + 1.0) / max(float(run_sites), 1.0))
            w_run = max(w_run, max(dm_tol, 1e-6 * max_merge_morgans))
            cur.extend(split_within_cap(base_items, r_lo, r_hi, w_run))

    # Step 2: Symmetric absorption of remaining isolated sparse bins into their closest eligible neighbor.
    m1 = len(cur)
    if m1 <= 1:
        return [(lo_site[u0], hi_site[u1 - 1]) for u0, u1 in cur]

    def cur_sites(idx: int) -> int:
        u0, u1 = cur[idx]
        return hi_site[u1 - 1] - lo_site[u0]

    def cur_dm(a: int, b: int) -> float:
        return span_dm(cur[a][0], cur[b][1] - 1)

    def cur_bp(a: int, b: int) -> int:
        return int(hi_pos[cur[b][1] - 1] - lo_pos[cur[a][0]])

    def edge_cmp(a1: int, b1: int, a2: int, b2: int) -> int:
        dm1 = cur_dm(a1, b1)
        dm2 = cur_dm(a2, b2)
        if dm1 < dm2 - dm_tol:
            return -1
        if dm2 < dm1 - dm_tol:
            return 1
        k1 = (hi_site[cur[b1][1] - 1] - lo_site[cur[a1][0]], cur_bp(a1, b1))
        k2 = (hi_site[cur[b2][1] - 1] - lo_site[cur[a2][0]], cur_bp(a2, b2))
        if k1 < k2:
            return -1
        if k2 < k1:
            return 1
        return 0

    merge_edge = [False] * (m1 - 1)
    for idx in range(m1):
        if cur_sites(idx) >= min_sites:
            continue
        can_l = idx > 0 and cur_dm(idx - 1, idx) <= max_dm
        can_r = idx + 1 < m1 and cur_dm(idx, idx + 1) <= max_dm
        if can_l and not can_r:
            merge_edge[idx - 1] = True
        elif can_r and not can_l:
            merge_edge[idx] = True
        elif can_l and can_r:
            c = edge_cmp(idx - 1, idx, idx, idx + 1)
            if c < 0:
                merge_edge[idx - 1] = True
            elif c > 0:
                merge_edge[idx] = True
            elif cur_dm(idx - 1, idx + 1) <= max_dm:
                merge_edge[idx - 1] = True
                merge_edge[idx] = True

    final_items: list[tuple[int, int]] = []
    idx = 0
    while idx < m1:
        c_lo = idx
        while idx < m1 - 1 and merge_edge[idx]:
            idx += 1
        c_hi = idx + 1
        if c_hi - c_lo == 1:
            final_items.append(cur[c_lo])
        elif cur_dm(c_lo, c_hi - 1) <= max_dm:
            final_items.append((cur[c_lo][0], cur[c_hi - 1][1]))
        elif c_hi - c_lo == 3:
            c = edge_cmp(c_lo, c_lo + 1, c_lo + 1, c_lo + 2)
            if c < 0:
                final_items.append((cur[c_lo][0], cur[c_lo + 1][1]))
                final_items.append(cur[c_lo + 2])
            elif c > 0:
                final_items.append(cur[c_lo])
                final_items.append((cur[c_lo + 1][0], cur[c_lo + 2][1]))
            else:
                final_items.extend(cur[c_lo:c_hi])
        else:
            final_items.extend(split_within_cap(cur, c_lo, c_hi, max_merge_morgans))
        idx = c_hi

    return [(lo_site[u0], hi_site[u1 - 1]) for u0, u1 in final_items]


def morgan_bin_count_bound(span_morgans: float, site_count: int, max_bin_morgans: float) -> int:
    """Strict O(1) upper bound on the number of non-empty center-anchored Morgan bins of one component (D06-08).

    Matches :func:`morgan_join_bins` for cost and memory sizing without scanning every site:
    zero-span coldspots, single-site components, and components with ``span <= max_bin_morgans``
    yield 1 bin; empty components yield 0; larger recombining components occupy at most
    ``2 * floor(0.5 * span / width + 0.5) + 1`` buckets on the center-anchored grid.
    """
    sites = int(site_count)
    if sites <= 0:
        return 0
    span = max(0.0, float(span_morgans))
    width = float(max_bin_morgans)
    if sites == 1 or span <= 0.0 or width <= 0.0:
        return 1
    if span <= width + _CEIL_SNAP_TOLERANCE * span:
        return 1
    k_max = max(0, int(math.floor(0.5 * (span / width) + 0.5)))
    return min(sites, 2 * k_max + 1)


@dataclass(frozen=True)
class JoinBinning:
    """Chromosome-mirror-symmetric centre-anchored Morgan binning of one joined batch.

    site_bins: per-block int64[L_j] compressed bin index in ``0 .. bin_counts[j] - 1``.
    bin_counts: number of non-empty bins per input component.
    bin_morgans: float64[total_bins] endpoint-midpoint cumulative Morgan centre of every bin.
    span_morgans: total genetic span ``M[-1] - M[0]`` of the batch (Morgans).
    """

    site_bins: tuple[np.ndarray, ...]
    bin_counts: tuple[int, ...]
    bin_morgans: np.ndarray
    span_morgans: float

    @property
    def total_bins(self) -> int:
        return int(len(self.bin_morgans))

    @property
    def total_sites(self) -> int:
        return sum(len(sb) for sb in self.site_bins)


def morgan_join_bins(
    blocks: Sequence[ComponentPanel],
    genetic_map,
    max_bin_morgans: float = JoinParameters.max_bin_morgans,
    *,
    min_bin_sites: int = JoinParameters.min_bin_sites,
    max_merge_morgans: float = JoinParameters.bin_merge_max_morgans,
) -> JoinBinning:
    """Build mirror-symmetric center-anchored Morgan bins per input component (empty bins omitted; D06-08).

    Inside each component j with genetic span ``S_j > 0``, sites are partitioned onto a center-anchored
    fixed-width grid (:func:`split_center_anchored`) of spacing ``max_bin_morgans``. Empty cells
    are dropped. Sparse cells with fewer than ``min_bin_sites`` sites can occur at the edges of
    dense components too. Merging them requires a joint span at most ``max_merge_morgans``, and
    each kept bin receives the endpoint-midpoint Morgan centre ``0.5 * (M[start] + M[stop - 1])``.
    Components with ``S_j == 0`` (coldspots) or one site collapse to a single bin.
    """
    max_width = float(max_bin_morgans)
    min_sites = int(min_bin_sites)
    max_merge = float(max_merge_morgans)
    site_bins_list: list[np.ndarray] = []
    bin_counts: list[int] = []
    center_parts: list[np.ndarray] = []
    first_pos: int | None = None
    last_pos: int | None = None
    has_map = bool(getattr(genetic_map, "has_map", True))
    fallback_rate = float(getattr(genetic_map, "fallback_rate_per_bp", 0.0)) if not has_map else 0.0
    map_cm = getattr(genetic_map, "map_cm", None) if has_map else None
    map_scale = (
        max(1.0, abs(float(map_cm[-1]) - float(map_cm[0])) / 100.0)
        if map_cm is not None and len(map_cm) > 0
        else 0.0
    )

    for block in blocks:
        pos = np.asarray(block.positions, dtype=np.int64).reshape(-1)
        length = len(pos)
        if length == 0:
            site_bins_list.append(np.empty(0, dtype=np.int64))
            bin_counts.append(0)
            continue
        if first_pos is None:
            first_pos = int(pos[0])
        last_pos = int(pos[-1])
        m = np.asarray(genetic_map.cumulative_morgans(pos), dtype=np.float64).reshape(-1)
        span = max(0.0, float((pos[-1] - pos[0]) * fallback_rate) if not has_map else float(m[-1] - m[0]))
        if span <= 0.0 or max_width <= 0.0 or length == 1:
            site_bins_list.append(np.zeros(length, dtype=np.int64))
            bin_counts.append(1)
            center_parts.append(np.array([0.5 * (m[0] + m[-1])], dtype=np.float64))
            continue
        if not has_map:
            m_left = (pos - pos[0]).astype(np.float64) * fallback_rate
            m_right = (pos[-1] - pos).astype(np.float64) * fallback_rate
            coord_scale = 0.0
        else:
            m_left = m - m[0]
            m_right = m[-1] - m
            coord_scale = max(map_scale, span, abs(float(m[0])), abs(float(m[-1])))
        spans = split_center_anchored(0, length, m_left, m_right, span, max_width, coord_scale)
        n_bins = len(spans)
        if n_bins > 1 and min_sites > 1 and max_merge > 0.0 and any(e - s < min_sites for s, e in spans):
            spans = _symmetric_coalesce_bins(
                spans,
                pos,
                m,
                has_map=has_map,
                fallback_rate=fallback_rate,
                min_sites=min_sites,
                max_merge_morgans=max_merge,
                coord_scale=coord_scale,
            )
            n_bins = len(spans)
        first_idx = np.fromiter((s for s, _ in spans), dtype=np.int64, count=n_bins)
        counts = np.fromiter((e - s for s, e in spans), dtype=np.int64, count=n_bins)
        compressed = np.ascontiguousarray(np.repeat(np.arange(n_bins, dtype=np.int64), counts))
        site_bins_list.append(compressed)
        bin_counts.append(n_bins)
        last_idx = first_idx + counts - 1
        center_parts.append(0.5 * (m[first_idx] + m[last_idx]))

    all_centers = (
        np.ascontiguousarray(np.concatenate(center_parts), dtype=np.float64)
        if center_parts
        else np.empty(0, dtype=np.float64)
    )
    span_morgans = (
        0.0
        if first_pos is None or last_pos is None
        else max(0.0, float(genetic_map.interval_morgans(first_pos, last_pos)))
    )
    return JoinBinning(
        site_bins=tuple(site_bins_list),
        bin_counts=tuple(bin_counts),
        bin_morgans=all_centers,
        span_morgans=span_morgans,
    )


def length_factor(
    span_morgans: float,
    reference_morgans: float = JoinParameters.length_reference_morgans,
    *,
    n_sites: int | None = None,
    reference_sites: int = JoinParameters.length_reference_sites,
) -> float:
    """Continuous Morgan batch-length factor with sparse-array site guard.

    When ``n_sites`` is omitted, returns ``max(1, sqrt(L_M / L_0))``. When ``n_sites`` is
    supplied, returns ``max(1, sqrt(min(L_M / L_0, n_sites / N_0)))`` so sparse arrays with
    fewer than ``reference_sites`` sites do not suffer Morgan penalty explosion while dense WGS
    and zero-recombination coldspots remain governed purely by ``span_morgans / reference_morgans``.
    Exact-mirror symmetric.
    """
    ref = float(reference_morgans)
    if not (math.isfinite(ref) and ref > 0.0):
        raise ValueError("reference_morgans must be finite and positive")
    span = max(0.0, float(span_morgans))
    ratio = span / ref
    if n_sites is not None:
        ref_sites = float(reference_sites)
        if not (math.isfinite(ref_sites) and ref_sites > 0.0):
            raise ValueError("reference_sites must be finite and positive")
        ratio = min(ratio, max(0.0, float(n_sites)) / ref_sites)
    if ratio <= 1.0:
        return 1.0
    return math.sqrt(ratio)


def base_switch_penalties(
    blocks: Sequence[ComponentPanel],
    bin_morgans: np.ndarray,
    corrected: bool,
    *,
    reset_rate: float = COPYING_RATE,
) -> np.ndarray:
    """Per-edge copying-model switch penalties float64[total_bins] (nats; entry 0 is 0.0).

    Entry ``t`` (``1 <= t < total_bins``) prices one homologue's change of path across edge ``(t - 1) -> t`` at
    ``path_strength(corrected) * switch_cost(reset_probability(d_t, reset_rate), K)`` (default
    ``reset_rate = COPYING_RATE``), where ``d_t = max(0.0, bin_morgans[t] - bin_morgans[t - 1])``
    (floored via ``RESET_PROBABILITY_FLOOR`` in :func:`science.shared.copying.reset_probability`)
    and ``K`` is the largest founder count among ``blocks``.
    """
    if isinstance(reset_rate, (bool, np.bool_)) or not (
        math.isfinite(float(reset_rate)) and float(reset_rate) > 0.0
    ):
        raise ValueError(f"reset_rate must be finite and positive, got {reset_rate!r}")
    centres = np.asarray(bin_morgans, dtype=np.float64).reshape(-1)
    total = len(centres)
    penalties = np.zeros(total, dtype=np.float64)
    if total <= 1 or not blocks:
        return penalties
    founders = max(int(block.founders) for block in blocks)
    strength = path_strength(corrected)
    rate = float(reset_rate)
    for t in range(1, total):
        distance = max(0.0, float(centres[t] - centres[t - 1]))
        penalties[t] = strength * switch_cost(reset_probability(distance, rate), founders)
    return penalties


def switch_penalties(
    blocks: Sequence[ComponentPanel],
    binning: JoinBinning,
    corrected: bool,
    *,
    reference_morgans: float = JoinParameters.length_reference_morgans,
    reference_sites: int = JoinParameters.length_reference_sites,
    reset_rate: float = COPYING_RATE,
) -> np.ndarray:
    """Per-edge join switch penalties float64[total_bins]: ``base_switch_penalties * length_factor``."""
    base = base_switch_penalties(blocks, binning.bin_morgans, corrected, reset_rate=reset_rate)
    factor = length_factor(
        binning.span_morgans,
        reference_morgans,
        n_sites=binning.total_sites,
        reference_sites=reference_sites,
    )
    return np.ascontiguousarray(base * factor, dtype=np.float64)


def as_penalties(penalty: np.ndarray | Sequence[float] | float, total_bins: int) -> np.ndarray:
    """Normalise a scalar, edge-length ``(B - 1)`` or bin-length ``B`` penalty specification to
    a writable C-contiguous ``float64[B]`` vector for the join kernels (entry 0 is unused/0.0 and
    entry ``t >= 1`` is the switch cost across edge ``(t - 1) -> t``)."""
    bins = int(total_bins)
    if np.ndim(penalty) == 0:
        out = np.full(bins, float(penalty), dtype=np.float64)
        if bins > 0:
            out[0] = 0.0
        return out
    arr = np.asarray(penalty, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"join penalties must be scalar or 1-d, got shape {arr.shape}")
    if len(arr) == bins:
        if arr.flags.c_contiguous and arr.flags.writeable and arr.dtype == np.float64:
            return arr
        return np.array(arr, dtype=np.float64, order="C", copy=True)
    if bins > 0 and len(arr) == bins - 1:
        out = np.empty(bins, dtype=np.float64)
        out[0] = 0.0
        out[1:] = arr
        return out
    raise ValueError(f"expected join penalty length {bins} or {max(0, bins - 1)}, got {len(arr)}")


class EmissionLayout:
    """The binned emissions of one join in one flat float64 array.

    Element (s, a, c, t) of block j (sample s of the batch, local rows a and c of block j, bin t) is
    ``flat[start[j] + (s * P_j + pair_index(a, c)) * bins_j + t]``, where
    P_j = K_j(K_j + 1)/2; :meth:`block` gives block j's (samples, P_j, bins_j) view.
    The search's kernels read the flat array (taking a block's
    array out of a typed List inside a kernel updated its reference count, an atomic shared by all
    threads, which stopped the kernels scaling with threads).

    samples: S; founders: int64[n] K_j; bins: int64[n] bins of each block; start: int64[n] offset of
    each block in ``flat``; offsets: int64[n + 1] global bin index of each block's first bin (the
    last entry is the total bin count).
    """

    samples: int
    founders: np.ndarray
    bins: np.ndarray
    start: np.ndarray
    offsets: np.ndarray
    flat: np.ndarray

    def __init__(self, samples: int, founders, bins):
        self.samples = int(samples)
        self.founders = np.asarray(founders, dtype=np.int64)
        self.bins = np.asarray(bins, dtype=np.int64)
        sizes = self.samples * (self.founders * (self.founders + 1) // 2) * self.bins
        self.start = np.zeros(len(sizes), dtype=np.int64)
        self.start[1:] = np.cumsum(sizes)[:-1]
        self.offsets = np.zeros(len(self.bins) + 1, dtype=np.int64)
        np.cumsum(self.bins, out=self.offsets[1:])
        self.flat = np.empty(int(sizes.sum()))

    @property
    def total_bins(self) -> int:
        return int(self.offsets[-1])

    def block(self, j: int) -> np.ndarray:
        """Block j's (samples, K_j(K_j + 1)/2, bins_j) packed-pair view."""
        founders, bins = int(self.founders[j]), int(self.bins[j])
        start = int(self.start[j])
        pairs = founders * (founders + 1) // 2
        return self.flat[start : start + self.samples * pairs * bins].reshape((self.samples, pairs, bins))

    def arrays(self):
        """(flat, start, founders, bins): the arrays every join kernel takes first."""
        return self.flat, self.start, self.founders, self.bins


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _scatter_complete_row(acc, alleles, row_idx, founders, l0, l1, l2):
    p = 0
    for second in range(founders):
        if alleles[row_idx, second] == 0:
            v0, v1 = l0, l1
        else:
            v0, v1 = l1, l2
        for first in range(second + 1):
            acc[p] += v1 if alleles[row_idx, first] else v0
            p += 1


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _scatter_incomplete_row(acc, alleles, src, row_idx, founders, p0, p1, p2, logs, seen, stamp):
    p = 0
    for second in range(founders):
        a2 = alleles[row_idx, second]
        s2 = src[row_idx, second]
        for first in range(second + 1):
            code = assembly_pair_code(alleles[row_idx, first], a2, src[row_idx, first] == s2)
            if seen[code] != stamp:
                logs[code] = robust_log_likelihood(assembly_likelihood(p0, p1, p2, code)) - CENTER
                seen[code] = stamp
            acc[p] += logs[code]
            p += 1


_SPARSE_NB_CAP = 4


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _patch_sparse_incomplete_row(
    acc, base_mask, nb_mask, n_nb, nb_f, nb_c0, nb_c1, nb_pp, row_idx, founders, p0, p1, p2, l0, l1, logs, seen, stamp
):
    """Apply exact differential corrections for 1..4 non-binary founders over a deduplicated binary base mask."""
    if n_nb == 1:
        r = int(nb_f[row_idx, 0])
        c0 = int(nb_c0[row_idx, 0])
        c1 = int(nb_c1[row_idx, 0])
        cpp = int(nb_pp[row_idx, 0])
        d0 = (robust_log_likelihood(assembly_likelihood(p0, p1, p2, c0)) - CENTER) - l0
        d1 = (robust_log_likelihood(assembly_likelihood(p0, p1, p2, c1)) - CENTER) - l1
        dpp = (robust_log_likelihood(assembly_likelihood(p0, p1, p2, cpp)) - CENTER) - l0
        r_base = r * (r + 1) // 2
        for j in range(r):
            acc[r_base + j] += d1 if ((base_mask >> np.uint64(j)) & np.uint64(1)) != np.uint64(0) else d0
        acc[r_base + r] += dpp
        for j in range(r + 1, founders):
            acc[j * (j + 1) // 2 + r] += d1 if ((base_mask >> np.uint64(j)) & np.uint64(1)) != np.uint64(0) else d0
        return
    for a in range(n_nb):
        r = int(nb_f[row_idx, a])
        c0 = int(nb_c0[row_idx, a])
        if seen[c0] != stamp:
            logs[c0] = robust_log_likelihood(assembly_likelihood(p0, p1, p2, c0)) - CENTER
            seen[c0] = stamp
        c1 = int(nb_c1[row_idx, a])
        if seen[c1] != stamp:
            logs[c1] = robust_log_likelihood(assembly_likelihood(p0, p1, p2, c1)) - CENTER
            seen[c1] = stamp
        d0 = logs[c0] - l0
        d1 = logs[c1] - l1
        r_base = r * (r + 1) // 2
        for j in range(r):
            if ((nb_mask >> np.uint64(j)) & np.uint64(1)) == np.uint64(0):
                acc[r_base + j] += d1 if ((base_mask >> np.uint64(j)) & np.uint64(1)) != np.uint64(0) else d0
        for j in range(r + 1, founders):
            if ((nb_mask >> np.uint64(j)) & np.uint64(1)) == np.uint64(0):
                acc[j * (j + 1) // 2 + r] += d1 if ((base_mask >> np.uint64(j)) & np.uint64(1)) != np.uint64(0) else d0
    pp_idx = 0
    for b in range(n_nb):
        rb = int(nb_f[row_idx, b])
        rb_base = rb * (rb + 1) // 2
        for a in range(b + 1):
            ra = int(nb_f[row_idx, a])
            cpp = int(nb_pp[row_idx, pp_idx])
            pp_idx += 1
            if seen[cpp] != stamp:
                logs[cpp] = robust_log_likelihood(assembly_likelihood(p0, p1, p2, cpp)) - CENTER
                seen[cpp] = stamp
            acc[rb_base + ra] += logs[cpp] - l0


@kernel(overloads="u64[1], i64", cache=True, nogil=True)
def _mask_order(masks, founders):
    """Stable unsigned-mask order in at most eight byte passes, including a whole coldspot."""
    n = len(masks)
    if n <= 64:  # bounded small bins avoid histogram setup
        return np.argsort(masks, kind="mergesort")
    order = np.arange(n, dtype=np.int64)
    temp = np.empty(n, np.int64)
    offsets = np.empty(256, np.int64)
    # Each stable pass uses the preceding pass's order and prefix counts.
    for shift in range(0, founders, 8):
        offsets[:] = 0
        for i in range(n):
            digit = (masks[i] >> np.uint64(shift)) & np.uint64(255)
            offsets[digit] += 1
        cursor = 0
        for digit in range(256):
            count = offsets[digit]
            offsets[digit] = cursor
            cursor += count
        for i in range(n):
            src = order[i]
            digit = (masks[src] >> np.uint64(shift)) & np.uint64(255)
            temp[offsets[digit]] = src
            offsets[digit] += 1
        order, temp = temp, order
    return order


@kernel(
    overloads="i8[2]:ro, i32[2]:ro, b[1]:ro, b[1]:ro, i64[1]:ro, i64*3",
    cache=True,
    nogil=True,
)
def _prepare_binned_fast(alleles, source_rows, usable, complete, site_bins, founders, sites, n_bins):
    """Group usable sites by bin, deduplicating binary base masks across complete and sparse incomplete sites (K<=64)."""
    comp_counts = np.zeros(n_bins, np.int64)
    sp_counts = np.zeros(n_bins, np.int64)
    inc_counts = np.zeros(n_bins, np.int64)
    site_kind = np.zeros(sites, np.int8)  # 0=skip, 1=complete, 2=sparse incomplete (1..4 nb), 3=dense incomplete
    n_comp = 0
    n_sp = 0
    n_inc = 0
    for site in range(sites):
        if usable[site]:
            b = site_bins[site]
            if complete[site]:
                site_kind[site] = 1
                comp_counts[b] += 1
                n_comp += 1
            else:
                nb = 0
                for f in range(founders):
                    a = alleles[f, site]
                    if a < 0 or a > 1:
                        nb += 1
                        if nb > _SPARSE_NB_CAP:
                            break
                if nb == 0:
                    site_kind[site] = 1
                    comp_counts[b] += 1
                    n_comp += 1
                elif nb <= _SPARSE_NB_CAP:
                    site_kind[site] = 2
                    sp_counts[b] += 1
                    n_sp += 1
                else:
                    site_kind[site] = 3
                    inc_counts[b] += 1
                    n_inc += 1
    comp_starts = np.empty(n_bins + 1, np.int64)
    sp_starts = np.empty(n_bins + 1, np.int64)
    inc_starts = np.empty(n_bins + 1, np.int64)
    comp_starts[0] = 0
    sp_starts[0] = 0
    inc_starts[0] = 0
    for b in range(n_bins):
        comp_starts[b + 1] = comp_starts[b] + comp_counts[b]
        sp_starts[b + 1] = sp_starts[b] + sp_counts[b]
        inc_starts[b + 1] = inc_starts[b] + inc_counts[b]
    comp_sites = np.empty(n_comp, np.int64)
    comp_masks = np.empty(n_comp, np.uint64)
    sp_sites = np.empty(n_sp, np.int64)
    sp_base_masks = np.empty(n_sp, np.uint64)
    sp_nb_masks = np.empty(n_sp, np.uint64)
    sp_n_nb = np.empty(n_sp if n_sp > 0 else 1, np.int8)
    sp_nb_f = np.empty((n_sp if n_sp > 0 else 1, _SPARSE_NB_CAP), np.int8)
    sp_nb_c0 = np.empty((n_sp if n_sp > 0 else 1, _SPARSE_NB_CAP), np.uint8)
    sp_nb_c1 = np.empty((n_sp if n_sp > 0 else 1, _SPARSE_NB_CAP), np.uint8)
    sp_nb_pp = np.empty((n_sp if n_sp > 0 else 1, _SPARSE_NB_CAP * (_SPARSE_NB_CAP + 1) // 2), np.uint8)
    inc_sites = np.empty(n_inc, np.int64)
    inc_alleles = np.empty((n_inc if n_inc > 0 else 1, founders), np.int8)
    inc_src = np.empty((n_inc if n_inc > 0 else 1, founders), np.int32)
    c_cur = comp_starts[:-1].copy()
    s_cur = sp_starts[:-1].copy()
    i_cur = inc_starts[:-1].copy()
    for site in range(sites):
        kind = site_kind[site]
        if kind == 0:
            continue
        b = site_bins[site]
        if kind == 1:
            pos = c_cur[b]
            c_cur[b] = pos + 1
            comp_sites[pos] = site
            mask = np.uint64(0)
            for f in range(founders):
                if alleles[f, site] != 0:
                    mask |= np.uint64(1) << np.uint64(f)
            comp_masks[pos] = mask
        elif kind == 2:
            pos = s_cur[b]
            s_cur[b] = pos + 1
            sp_sites[pos] = site
            bmask = np.uint64(0)
            nmask = np.uint64(0)
            nb = 0
            for f in range(founders):
                a = alleles[f, site]
                if a == 1:
                    bmask |= np.uint64(1) << np.uint64(f)
                elif a < 0 or a > 1:
                    nmask |= np.uint64(1) << np.uint64(f)
                    sp_nb_f[pos, nb] = np.int8(f)
                    sp_nb_c0[pos, nb] = np.uint8(assembly_pair_code(a, np.int8(0), False))
                    sp_nb_c1[pos, nb] = np.uint8(assembly_pair_code(a, np.int8(1), False))
                    nb += 1
            sp_base_masks[pos] = bmask
            sp_nb_masks[pos] = nmask
            sp_n_nb[pos] = np.int8(nb)
            pp_idx = 0
            for b_i in range(nb):
                fb = int(sp_nb_f[pos, b_i])
                ab = alleles[fb, site]
                sb = source_rows[fb, site]
                for a_i in range(b_i + 1):
                    fa = int(sp_nb_f[pos, a_i])
                    sp_nb_pp[pos, pp_idx] = np.uint8(assembly_pair_code(alleles[fa, site], ab, source_rows[fa, site] == sb))
                    pp_idx += 1
        else:
            pos = i_cur[b]
            i_cur[b] = pos + 1
            inc_sites[pos] = site
            for f in range(founders):
                inc_alleles[pos, f] = alleles[f, site]
                inc_src[pos, f] = source_rows[f, site]

    pat_starts = np.empty(n_bins + 1, np.int64)
    pat_starts[0] = 0
    site_pat = np.empty(n_comp, np.int64)
    sp_pat = np.empty(n_sp, np.int64)
    pat_masks = np.empty(n_comp + n_sp, np.uint64)
    n_pats = 0
    max_pats = 1
    for b in range(n_bins):
        c_lo = comp_starts[b]
        c_hi = comp_starts[b + 1]
        s_lo = sp_starts[b]
        s_hi = sp_starts[b + 1]
        nc = c_hi - c_lo
        ns = s_hi - s_lo
        nt = nc + ns
        if nt > 0:
            if ns == 0:
                order = _mask_order(comp_masks[c_lo:c_hi], founders)
                local_pat = 0
                prev_m = comp_masks[c_lo + order[0]]
                pat_masks[n_pats] = prev_m
                site_pat[c_lo + order[0]] = 0
                n_pats += 1
                for i in range(1, nc):
                    m = comp_masks[c_lo + order[i]]
                    if m != prev_m:
                        prev_m = m
                        local_pat += 1
                        pat_masks[n_pats] = m
                        n_pats += 1
                    site_pat[c_lo + order[i]] = local_pat
            elif nc == 0:
                order = _mask_order(sp_base_masks[s_lo:s_hi], founders)
                local_pat = 0
                prev_m = sp_base_masks[s_lo + order[0]]
                pat_masks[n_pats] = prev_m
                sp_pat[s_lo + order[0]] = 0
                n_pats += 1
                for i in range(1, ns):
                    m = sp_base_masks[s_lo + order[i]]
                    if m != prev_m:
                        prev_m = m
                        local_pat += 1
                        pat_masks[n_pats] = m
                        n_pats += 1
                    sp_pat[s_lo + order[i]] = local_pat
            else:
                comb = np.empty(nt, np.uint64)
                for i in range(nc):
                    comb[i] = comp_masks[c_lo + i]
                for i in range(ns):
                    comb[nc + i] = sp_base_masks[s_lo + i]
                order = _mask_order(comb, founders)
                local_pat = 0
                idx0 = order[0]
                prev_m = comb[idx0]
                pat_masks[n_pats] = prev_m
                if idx0 < nc:
                    site_pat[c_lo + idx0] = 0
                else:
                    sp_pat[s_lo + (idx0 - nc)] = 0
                n_pats += 1
                for i in range(1, nt):
                    idx = order[i]
                    m = comb[idx]
                    if m != prev_m:
                        prev_m = m
                        local_pat += 1
                        pat_masks[n_pats] = m
                        n_pats += 1
                    if idx < nc:
                        site_pat[c_lo + idx] = local_pat
                    else:
                        sp_pat[s_lo + (idx - nc)] = local_pat
            npb = local_pat + 1
            if npb > max_pats:
                max_pats = npb
        pat_starts[b + 1] = n_pats

    pat_alleles = np.empty((n_pats, founders), np.int8)
    for pid in range(n_pats):
        m = pat_masks[pid]
        for f in range(founders):
            pat_alleles[pid, f] = 1 if ((m >> np.uint64(f)) & np.uint64(1)) != np.uint64(0) else 0
    return (
        comp_starts, sp_starts, inc_starts, comp_sites, sp_sites, inc_sites,
        sp_base_masks, sp_nb_masks, sp_n_nb, sp_nb_f, sp_nb_c0, sp_nb_c1, sp_nb_pp,
        inc_alleles, inc_src, pat_starts, site_pat, sp_pat, pat_alleles, max_pats,
    )


@kernel(
    overloads=(
        "i64, f64[1], i64, f32[3]:ro|f32[3]:A:ro, i64, i64[1]*6, u64[1]*2, i8[1], i8[2], "
        "u8[2]*3, i8[2], i32[2], i64[1]*3, i8[2], i64*5"
    ),
    cache=True,
    nogil=True,
)
def _binned_emissions_sample_fast(
    sample,
    flat,
    start,
    likelihoods,
    offset,
    comp_starts,
    sp_starts,
    inc_starts,
    comp_sites,
    sp_sites,
    inc_sites,
    sp_base_masks,
    sp_nb_masks,
    sp_n_nb,
    sp_nb_f,
    sp_nb_c0,
    sp_nb_c1,
    sp_nb_pp,
    inc_alleles,
    inc_src,
    pat_starts,
    site_pat,
    sp_pat,
    pat_alleles,
    max_pats,
    founders,
    pairs,
    width,
    n_bins,
):
    """Fill one sample's binned emissions using deduplicated binary base masks + sparse incomplete patches."""
    base = start + sample * width
    for index in range(width):
        flat[base + index] = 0.0
    logs = np.empty(ASSEMBLY_CODES, np.float64)
    seen = np.zeros(ASSEMBLY_CODES, np.int64)
    stamp = np.int64(0)
    acc = np.empty(pairs, np.float64)
    pl0 = np.empty(max_pats, np.float64)
    pl1 = np.empty(max_pats, np.float64)
    pl2 = np.empty(max_pats, np.float64)
    for b in range(n_bins):
        c_lo = comp_starts[b]
        c_hi = comp_starts[b + 1]
        s_lo = sp_starts[b]
        s_hi = sp_starts[b + 1]
        i_lo = inc_starts[b]
        i_hi = inc_starts[b + 1]
        if c_lo == c_hi and s_lo == s_hi and i_lo == i_hi:
            continue
        dirty = False
        if c_lo < c_hi or s_lo < s_hi:
            p_lo = pat_starts[b]
            npb = pat_starts[b + 1] - p_lo
            for k_p in range(npb):
                pl0[k_p] = 0.0
                pl1[k_p] = 0.0
                pl2[k_p] = 0.0
            c_dirty = False
            for u in range(c_lo, c_hi):
                site = comp_sites[u]
                p0, p1, p2 = likelihoods[sample, offset + site]
                informative, p0, p1, p2 = centred_likelihoods(p0, p1, p2)
                if not informative:
                    continue
                c_dirty = True
                pid = site_pat[u]
                pl0[pid] += robust_log_likelihood(np.float64(p0)) - CENTER
                pl1[pid] += robust_log_likelihood(np.float64(p1)) - CENTER
                pl2[pid] += robust_log_likelihood(np.float64(p2)) - CENTER
            for u in range(s_lo, s_hi):
                site = sp_sites[u]
                p0, p1, p2 = likelihoods[sample, offset + site]
                informative, p0, p1, p2 = centred_likelihoods(p0, p1, p2)
                if not informative:
                    continue
                c_dirty = True
                if not dirty:
                    for p in range(pairs):
                        acc[p] = 0.0
                    dirty = True
                l0 = robust_log_likelihood(np.float64(p0)) - CENTER
                l1 = robust_log_likelihood(np.float64(p1)) - CENTER
                l2 = robust_log_likelihood(np.float64(p2)) - CENTER
                pid = sp_pat[u]
                pl0[pid] += l0
                pl1[pid] += l1
                pl2[pid] += l2
                n_nb = int(sp_n_nb[u])
                if n_nb > 1:
                    stamp += np.int64(1)
                _patch_sparse_incomplete_row(
                    acc, sp_base_masks[u], sp_nb_masks[u], n_nb, sp_nb_f, sp_nb_c0, sp_nb_c1, sp_nb_pp,
                    u, founders, p0, p1, p2, l0, l1, logs, seen, stamp,
                )
            if c_dirty:
                if not dirty:
                    for p in range(pairs):
                        acc[p] = 0.0
                    dirty = True
                for k_p in range(npb):
                    l0 = pl0[k_p]
                    l1 = pl1[k_p]
                    l2 = pl2[k_p]
                    if l0 == 0.0 and l1 == 0.0 and l2 == 0.0:
                        continue
                    _scatter_complete_row(acc, pat_alleles, p_lo + k_p, founders, l0, l1, l2)
        if i_lo < i_hi:
            for u in range(i_lo, i_hi):
                site = inc_sites[u]
                p0, p1, p2 = likelihoods[sample, offset + site]
                informative, p0, p1, p2 = centred_likelihoods(p0, p1, p2)
                if not informative:
                    continue
                if not dirty:
                    for p in range(pairs):
                        acc[p] = 0.0
                    dirty = True
                stamp += np.int64(1)
                _scatter_incomplete_row(acc, inc_alleles, inc_src, u, founders, p0, p1, p2, logs, seen, stamp)
        if dirty:
            for p in range(pairs):
                flat[base + p * n_bins + b] = acc[p]


@kernel(
    overloads="i8[2]:ro, i32[2]:ro, b[1]:ro, b[1]:ro, i64[1]:ro, i64*3",
    cache=True,
    nogil=True,
)
def _prepare_binned_wide(alleles, source_rows, usable, complete, site_bins, founders, sites, n_bins):
    """Group usable sites by bin and transpose alleles/source_rows (founders > 64 fallback)."""
    counts = np.zeros(n_bins, np.int64)
    n_usable = 0
    any_incomplete = False
    for site in range(sites):
        if usable[site]:
            counts[site_bins[site]] += 1
            n_usable += 1
            if not complete[site]:
                any_incomplete = True
    bin_starts = np.empty(n_bins + 1, np.int64)
    bin_starts[0] = 0
    for b in range(n_bins):
        bin_starts[b + 1] = bin_starts[b] + counts[b]
    bin_sites = np.empty(n_usable, np.int64)
    bin_complete = np.empty(n_usable, np.bool_)
    alleles_t = np.empty((n_usable, founders), np.int8)
    src_t = np.empty((n_usable if any_incomplete else 1, founders), np.int32)
    cursor = np.empty(n_bins, np.int64)
    for b in range(n_bins):
        cursor[b] = bin_starts[b]
    for site in range(sites):
        if usable[site]:
            b = site_bins[site]
            pos = cursor[b]
            cursor[b] = pos + 1
            bin_sites[pos] = site
            is_comp = complete[site]
            bin_complete[pos] = is_comp
            for f in range(founders):
                alleles_t[pos, f] = alleles[f, site]
            if not is_comp:
                for f in range(founders):
                    src_t[pos, f] = source_rows[f, site]
    return bin_starts, bin_sites, bin_complete, alleles_t, src_t


@kernel(
    overloads="i64, f64[1], i64, f32[3]:ro|f32[3]:A:ro, i64, i64[1]*2, b[1], i8[2], i32[2], i64*4",
    cache=True,
    nogil=True,
)
def _binned_emissions_sample_wide(
    sample, flat, start, likelihoods, offset, bin_starts, bin_sites, bin_complete, alleles_t, src_t,
    founders, pairs, width, n_bins,
):
    """Fill one sample's binned emissions for the founders > 64 fallback path."""
    base = start + sample * width
    for index in range(width):
        flat[base + index] = 0.0
    logs = np.empty(ASSEMBLY_CODES, np.float64)
    seen = np.zeros(ASSEMBLY_CODES, np.int64)
    stamp = np.int64(0)
    acc = np.empty(pairs, np.float64)
    for b in range(n_bins):
        lo = bin_starts[b]
        hi = bin_starts[b + 1]
        if lo == hi:
            continue
        dirty = False
        for u in range(lo, hi):
            site = bin_sites[u]
            p0, p1, p2 = likelihoods[sample, offset + site]
            informative, p0, p1, p2 = centred_likelihoods(p0, p1, p2)
            if not informative:
                continue
            if not dirty:
                for p in range(pairs):
                    acc[p] = 0.0
                dirty = True
            if bin_complete[u]:
                l0 = robust_log_likelihood(np.float64(p0)) - CENTER
                l1 = robust_log_likelihood(np.float64(p1)) - CENTER
                l2 = robust_log_likelihood(np.float64(p2)) - CENTER
                _scatter_complete_row(acc, alleles_t, u, founders, l0, l1, l2)
            else:
                stamp += np.int64(1)
                _scatter_incomplete_row(acc, alleles_t, src_t, u, founders, p0, p1, p2, logs, seen, stamp)
        if dirty:
            for p in range(pairs):
                flat[base + p * n_bins + b] = acc[p]


@kernel(
    overloads="f64[1], i64, f32[3]:ro|f32[3]:A:ro, i64, i8[2]:ro, i32[2]:ro, b[1]:ro, b[1]:ro, i64[1]:ro, i64",
    cache=True,
    parallel=True,
    nogil=True,
)
def _binned_log_emissions_kernel(
    flat, start, likelihoods, offset, alleles, source_rows, usable, complete, site_bins, n_bins
):
    """Fill one block's binned emissions into ``flat`` (EmissionLayout order, from ``start``).

    likelihoods: float[S, L_total, 3] the batch's evidence (C-contiguous or strided view); the block's
    sites are the columns offset .. offset + L - 1. alleles: int8[K, L] inference calls; source_rows:
    int32[K, L]; usable: kept sites with some called founder; complete: every founder called at the site;
    site_bins: int64[L] bin index in ``0 .. n_bins - 1`` of each site.

    At a complete site only the three dosage codes occur, so only their logs are evaluated; the
    values are the same as with all classes (each code's log is computed alone).
    """
    founders, sites = alleles.shape
    pairs = founders * (founders + 1) // 2
    width = pairs * n_bins
    if width == 0:
        return
    # Fast path for founders <= 64: deduplicate binary base allele bitmasks per bin (covering both
    # complete sites and sparse 1..4 non-binary incomplete sites via exact differential patches).
    if founders <= 64:
        (
            comp_starts, sp_starts, inc_starts, comp_sites, sp_sites, inc_sites,
            sp_base_masks, sp_nb_masks, sp_n_nb, sp_nb_f, sp_nb_c0, sp_nb_c1, sp_nb_pp,
            inc_alleles, inc_src, pat_starts, site_pat, sp_pat, pat_alleles, max_pats,
        ) = _prepare_binned_fast(alleles, source_rows, usable, complete, site_bins, founders, sites, n_bins)
        for sample in prange(likelihoods.shape[0]):
            _binned_emissions_sample_fast(
                np.int64(sample), flat, start, likelihoods, offset,
                comp_starts, sp_starts, inc_starts, comp_sites, sp_sites, inc_sites,
                sp_base_masks, sp_nb_masks, sp_n_nb, sp_nb_f, sp_nb_c0, sp_nb_c1, sp_nb_pp,
                inc_alleles, inc_src, pat_starts, site_pat, sp_pat, pat_alleles, max_pats,
                founders, pairs, width, n_bins,
            )
        return
    # Fallback for founders > 64: group usable sites by bin and transpose alleles/source_rows.
    bin_starts, bin_sites, bin_complete, alleles_t, src_t = _prepare_binned_wide(
        alleles, source_rows, usable, complete, site_bins, founders, sites, n_bins
    )
    for sample in prange(likelihoods.shape[0]):
        _binned_emissions_sample_wide(
            np.int64(sample), flat, start, likelihoods, offset,
            bin_starts, bin_sites, bin_complete, alleles_t, src_t, founders, pairs, width, n_bins,
        )


def _binned_log_emissions(
    flat, start, likelihoods, offset, alleles, source_rows, usable, complete, site_bins, n_bins
):
    """Fill one block's binned emissions into ``flat`` via zero-copy read-only views on inputs."""
    return _binned_log_emissions_kernel(
        flat, start, ro_view(likelihoods), offset, ro_view(alleles), ro_view(source_rows),
        ro_view(usable), ro_view(complete), ro_view(site_bins), n_bins,
    )


_binned_log_emissions.kernel_declaration = _binned_log_emissions_kernel.kernel_declaration  # type: ignore[attr-defined]
_binned_log_emissions.overloads = _binned_log_emissions_kernel.overloads  # type: ignore[attr-defined]
_binned_log_emissions.signatures = _binned_log_emissions_kernel.overloads.keys()  # type: ignore[attr-defined]
_binned_log_emissions.py_func = _binned_log_emissions_kernel.py_func  # type: ignore[attr-defined]


def binned_emissions(
    inputs: JoinInputs,
    binning: JoinBinning,
    claim: Callable[[], int] | None = None,
    *,
    block_cache: dict[tuple[int, str], np.ndarray] | None = None,
    block_keys: tuple[str, ...] | None = None,
) -> EmissionLayout:
    """The binned emissions of every block of a join (``inputs``: JoinInputs; ``binning``: JoinBinning).

    Each block reads its graded alleles, its kept mask and its source rows (founders
    copying one prepared row share an unknown allele); the evidence is ``inputs.gl``. The Numba
    team is bound by the optional caller callback before each block.
    """
    blocks = inputs.blocks
    likelihoods = inputs.gl
    layout = EmissionLayout(
        inputs.sample_count,
        [block.founders for block in blocks],
        binning.bin_counts,
    )
    n_blocks = len(blocks)
    for j, block in enumerate(blocks):
        start_j = int(layout.start[j])
        stop_j = int(layout.start[j + 1]) if j + 1 < n_blocks else int(layout.flat.size)
        cache_key = None if (block_cache is None or block_keys is None) else (j, block_keys[j])
        if cache_key is not None:
            cached = block_cache.get(cache_key)
            if cached is not None and len(cached) == stop_j - start_j:
                layout.flat[start_j:stop_j] = cached
                continue
        alleles = scoring_alleles(block)
        called = alleles >= 0
        usable = np.ascontiguousarray(np.asarray(block.kept, dtype=np.bool_) & called.any(axis=0))
        complete = np.ascontiguousarray((called & (alleles <= 1)).all(axis=0))
        site_bins = np.ascontiguousarray(binning.site_bins[j], dtype=np.int64)
        if not site_bins.flags.writeable:
            site_bins = site_bins.copy()
        if claim is not None:
            claim()
        _binned_log_emissions(
            layout.flat,
            start_j,
            likelihoods,
            int(inputs.offsets[j]),
            alleles,
            np.ascontiguousarray(block.source_rows, dtype=np.int32),
            usable,
            complete,
            site_bins,
            int(binning.bin_counts[j]),
        )
        if cache_key is not None and block_cache is not None:
            block_cache[cache_key] = layout.flat[start_j:stop_j].copy()
    return layout


__all__ = [
    "JoinBinning",
    "morgan_bin_count_bound",
    "morgan_join_bins",
    "base_switch_penalties",
    "length_factor",
    "switch_penalties",
    "as_penalties",
    "EmissionLayout",
    "binned_emissions",
]
