"""Binned emissions of one joined batch, equal-Morgan binning, and per-edge switch penalties.

The join scores a panel per sample by a Viterbi programme over unordered pairs of panel paths
(:mod:`.objective`) on *binned* emissions: each input component j is split into equal-Morgan
bins of genetic width at most ``max_bin_morgans`` (empty bins omitted; sparse bins with fewer
than ``min_bin_sites`` sites coalesced mirror-symmetrically up to ``bin_merge_max_morgans``;
zero-span coldspots collapse to one bin), and the emission of the founder pair (a, c) (local rows of block j) at
bin t is the sum over the bin's usable sites of the robust, floored centred log Bayes factor

    e = max(log P~(g | a, c), CENTRED_FLOOR) - CENTER,

where P~(g | a, c) is the sample's centred genotype likelihood (see :mod:`science.shared.emissions`)
under the pair's predictive genotype distribution: the dosage a + c when both alleles are called;
when an allele is unknown, the seven predictive pair codes of the linker (an unknown allele is
Bernoulli(1/2); two founders copying the same prepared row share one latent allele, so a pair of
copies of one unknown allele is homozygous). Every allele is the block's pre-fill inference call.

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

Owns: equal-Morgan binning, per-edge switch penalties, emission layout and site/bin aggregation.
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

from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.science.shared.copying import COPYING_RATE, reset_probability, switch_cost
from haplotype_reconstruction.science.shared.emissions import (
    CENTER,
    centred_likelihoods,
    pair_code,
    predictive_likelihood,
    robust_log_likelihood,
)

from ...shared.symmetry import ceil_snap as _ceil_snap
from ..pairs import emission_pair_index as pair_index
from ..parameters import JoinParameters, path_strength
from .kernels import overloads_for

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
    """Mirror-symmetric round-based coalescing of sparse join bins (< ``min_sites``) within a block.

    Identical outside-in paired contraction logic to ``painting/states.py:_symmetric_coalesce_spans``:
    merges adjacent bins whenever either bin has fewer than ``min_sites`` sites and their combined
    genetic span is at most ``max_merge_morgans`` (within a coordinate-scaled ULP tolerance),
    guaranteeing exact invariance under chromosome reversal.
    """
    if len(spans) <= 1 or min_sites <= 1 or max_merge_morgans <= 0.0:
        return list(spans)

    dm_tol = max(_CEIL_SNAP_TOLERANCE * max(max_merge_morgans, 1e-6), _COORD_ULP_SCALE * coord_scale)

    def span_dm(s_lo: int, e_hi: int) -> float:
        if not has_map:
            return float((pos[e_hi - 1] - pos[s_lo]) * fallback_rate)
        return max(0.0, float(m[e_hi - 1] - m[s_lo]))

    def can_merge(s_lo: int, e_hi: int) -> tuple[bool, float, int, int]:
        dm = span_dm(s_lo, e_hi)
        if dm > max_merge_morgans + dm_tol:
            return False, math.inf, 0, 0
        return True, dm, e_hi - s_lo, int(pos[e_hi - 1] - pos[s_lo])

    current = list(spans)
    while len(current) > 1:
        m_bins = len(current)
        under = [(e - s) < min_sites for s, e in current]
        if not any(under):
            break

        n_edges = m_bins - 1
        eligible = [False] * n_edges
        edge_dm = [0.0] * n_edges
        edge_cnt = [0] * n_edges
        edge_bp = [0] * n_edges
        any_eligible = False
        for i in range(n_edges):
            if not (under[i] or under[i + 1]):
                continue
            ok, dm, cnt, bp = can_merge(current[i][0], current[i + 1][1])
            if ok:
                eligible[i] = True
                edge_dm[i] = dm
                edge_cnt[i] = cnt
                edge_bp[i] = bp
                any_eligible = True
        if not any_eligible:
            break

        def edge_less(a: int, b: int) -> bool:
            if edge_dm[a] < edge_dm[b] - dm_tol:
                return True
            if abs(edge_dm[a] - edge_dm[b]) <= dm_tol:
                return (edge_cnt[a], edge_bp[a]) < (edge_cnt[b], edge_bp[b])
            return False

        blocked = [False] * n_edges
        merged_round = False
        while True:
            active = [eligible[i] and not blocked[i] for i in range(n_edges)]
            if not any(active):
                break
            local_best = [False] * n_edges
            for i in range(n_edges):
                if not active[i]:
                    continue
                if i > 0 and active[i - 1] and edge_less(i - 1, i):
                    continue
                if i + 1 < n_edges and active[i + 1] and edge_less(i + 1, i):
                    continue
                local_best[i] = True

            runs: list[tuple[int, int]] = []
            idx = 0
            while idx < n_edges:
                if local_best[idx]:
                    lo = idx
                    while idx + 1 < n_edges and local_best[idx + 1]:
                        idx += 1
                    runs.append((lo, idx))
                idx += 1

            merges: dict[int, int] = {}
            newly_blocked = False
            for lo, hi in runs:
                run_len = hi - lo + 2
                if run_len % 2 == 0:
                    for w in range(lo, hi + 1, 2):
                        merges[w] = w + 1
                elif run_len % 4 == 3:
                    center = lo + run_len // 2
                    for w in range(lo, center - 1, 2):
                        merges[w] = w + 1
                    if can_merge(current[center - 1][0], current[center + 1][1])[0]:
                        merges[center - 1] = center + 1
                    elif run_len == 3:
                        blocked[lo] = True
                        blocked[hi] = True
                        newly_blocked = True
                    for w in range(center + 2, hi + 1, 2):
                        merges[w] = w + 1
                else:  # run_len % 4 == 1 (run_len >= 5)
                    center = lo + run_len // 2
                    for w in range(lo, center, 2):
                        merges[w] = w + 1
                    for w in range(center + 1, hi + 1, 2):
                        merges[w] = w + 1

            if merges:
                nxt: list[tuple[int, int]] = []
                w = 0
                while w < m_bins:
                    if w in merges:
                        end_w = merges[w]
                        nxt.append((current[w][0], current[end_w][1]))
                        w = end_w + 1
                    else:
                        nxt.append(current[w])
                        w += 1
                current = nxt
                merged_round = True
                break
            if not newly_blocked:
                break

        if not merged_round:
            break
    return current


def morgan_bin_count_bound(span_morgans: float, site_count: int, max_bin_morgans: float) -> int:
    """Strict O(1) upper bound on the number of non-empty equal-Morgan bins of one component.

    Matches :func:`morgan_join_bins` for cost and memory sizing without scanning every site:
    zero-span coldspots and single-site components yield 1 bin, empty components yield 0, and
    recombining components never exceed ``min(site_count, n_int + (n_int even))`` (the optional +1
    covers an exact-midpoint singleton slot under even ``n_int``).
    """
    sites = int(site_count)
    if sites <= 0:
        return 0
    span = max(0.0, float(span_morgans))
    width = float(max_bin_morgans)
    if sites == 1 or span <= 0.0 or width <= 0.0:
        return 1
    n_int = max(1, _ceil_snap(span / width))
    return min(sites, n_int + (1 if (n_int % 2) == 0 else 0))


@dataclass(frozen=True)
class JoinBinning:
    """Chromosome-mirror-symmetric equal-Morgan binning of one joined batch.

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
    """Build mirror-symmetric equal-Morgan bins per input component (empty bins omitted).

    Inside each component j with genetic span ``S_j > 0``, sites are partitioned into
    ``n_int = max(1, _ceil_snap(S_j / max_bin_morgans))`` equal-Morgan intervals measured
    symmetrically from both component ends; sites at the exact midpoint occupy the centre slot so
    mirror symmetry holds for both odd and even ``n_int``. Empty intervals are dropped, sparse
    bins holding fewer than ``min_bin_sites`` sites are coalesced symmetrically while their
    merged genetic span stays at most ``max_merge_morgans`` (an exact no-op on dense WGS), and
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
        n_int = max(1, _ceil_snap(span / max_width))
        if not has_map:
            m_left = (pos - pos[0]).astype(np.float64) * fallback_rate
            m_right = (pos[-1] - pos).astype(np.float64) * fallback_rate
        else:
            m_left = m - m[0]
            m_right = m[-1] - m
        diff = m_left - m_right
        mid_eps = _MIDPOINT_TOLERANCE * span
        left = diff < -mid_eps
        right = diff > mid_eps
        mid = ~(left | right)
        raw = np.empty(length, dtype=np.int64)
        even = (n_int % 2) == 0
        half_max = (n_int // 2 - 1) if even else (n_int // 2)
        right_top = n_int if even else (n_int - 1)
        if np.any(left):
            raw[left] = np.minimum(
                half_max,
                np.floor((m_left[left] / span) * n_int + _FLOOR_SNAP_TOLERANCE).astype(np.int64),
            )
        if np.any(mid):
            raw[mid] = n_int // 2
        if np.any(right):
            raw[right] = right_top - np.minimum(
                half_max,
                np.floor((m_right[right] / span) * n_int + _FLOOR_SNAP_TOLERANCE).astype(np.int64),
            )
        # raw is non-decreasing in genomic order; compress empty intervals away.
        _, first_idx, counts = np.unique(raw, return_index=True, return_counts=True)
        n_bins = int(len(counts))
        if n_bins > 1 and min_sites > 1 and max_merge > 0.0 and np.any(counts < min_sites):
            spans = [(int(f), int(f + c)) for f, c in zip(first_idx, counts, strict=True)]
            coord_scale = max(map_scale, span) if has_map else 0.0
            merged = _symmetric_coalesce_bins(
                spans,
                pos,
                m,
                has_map=has_map,
                fallback_rate=fallback_rate,
                min_sites=min_sites,
                max_merge_morgans=max_merge,
                coord_scale=coord_scale,
            )
            first_idx = np.asarray([s for s, _ in merged], dtype=np.int64)
            counts = np.asarray([e - s for s, e in merged], dtype=np.int64)
            n_bins = int(len(counts))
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

    Entry ``t`` (``1 <= t < total_bins``) prices a state change across edge ``(t - 1) -> t`` at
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


@kernel(overloads=overloads_for(__name__, "_binned_log_emissions"), cache=True, parallel=True, nogil=True)
def _binned_log_emissions(
    flat, start, likelihoods, offset, alleles, source_rows, usable, complete, site_bins, n_bins
):
    """Fill one block's binned emissions into ``flat`` (EmissionLayout order, from ``start``).

    likelihoods: float[S, L_total, 3] the batch's evidence; the block's sites are the columns
    offset .. offset + L - 1. alleles: int8[K, L] inference calls; source_rows: int32[K, L];
    usable: kept sites with some called founder; complete: every founder called at the site;
    site_bins: int64[L] bin index in ``0 .. n_bins - 1`` of each site.

    At a complete site only the three dosage codes occur, so only their logs are evaluated; the
    values are the same as with all seven (each code's log is computed alone).
    """
    founders, sites = alleles.shape
    pairs = founders * (founders + 1) // 2
    width = pairs * n_bins
    if width == 0:
        return
    # Fast path for founders <= 64: deduplicate complete-site allele bitmasks per bin so each sample
    # sums log-likelihoods once per distinct allele pattern before scattering into acc[pairs].
    if founders <= 64:
        comp_counts = np.zeros(n_bins, np.int64)
        inc_counts = np.zeros(n_bins, np.int64)
        n_comp = 0
        n_inc = 0
        for site in range(sites):
            if usable[site]:
                b = site_bins[site]
                if complete[site]:
                    comp_counts[b] += 1
                    n_comp += 1
                else:
                    inc_counts[b] += 1
                    n_inc += 1
        comp_starts = np.empty(n_bins + 1, np.int64)
        inc_starts = np.empty(n_bins + 1, np.int64)
        comp_starts[0] = 0
        inc_starts[0] = 0
        for b in range(n_bins):
            comp_starts[b + 1] = comp_starts[b] + comp_counts[b]
            inc_starts[b + 1] = inc_starts[b] + inc_counts[b]
        comp_sites = np.empty(n_comp, np.int64)
        comp_masks = np.empty(n_comp, np.uint64)
        inc_sites = np.empty(n_inc, np.int64)
        inc_alleles = np.empty((n_inc if n_inc > 0 else 1, founders), np.int8)
        inc_src = np.empty((n_inc if n_inc > 0 else 1, founders), np.int32)
        c_cur = comp_starts[:-1].copy()
        i_cur = inc_starts[:-1].copy()
        for site in range(sites):
            if usable[site]:
                b = site_bins[site]
                if complete[site]:
                    pos = c_cur[b]
                    c_cur[b] = pos + 1
                    comp_sites[pos] = site
                    mask = np.uint64(0)
                    for f in range(founders):
                        if alleles[f, site] != 0:
                            mask |= np.uint64(1) << np.uint64(f)
                    comp_masks[pos] = mask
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
        pat_masks = np.empty(n_comp, np.uint64)
        n_pats = 0
        max_pats = 1
        for b in range(n_bins):
            lo = comp_starts[b]
            hi = comp_starts[b + 1]
            if lo < hi:
                order = np.argsort(comp_masks[lo:hi])
                local_pat = 0
                prev_m = comp_masks[lo + order[0]]
                pat_masks[n_pats] = prev_m
                site_pat[lo + order[0]] = 0
                n_pats += 1
                for i in range(1, hi - lo):
                    m = comp_masks[lo + order[i]]
                    if m != prev_m:
                        prev_m = m
                        local_pat += 1
                        pat_masks[n_pats] = m
                        n_pats += 1
                    site_pat[lo + order[i]] = local_pat
                npb = local_pat + 1
                if npb > max_pats:
                    max_pats = npb
            pat_starts[b + 1] = n_pats

        pat_alleles = np.empty((n_pats, founders), np.int8)
        for pid in range(n_pats):
            m = pat_masks[pid]
            for f in range(founders):
                pat_alleles[pid, f] = 1 if ((m >> np.uint64(f)) & np.uint64(1)) != np.uint64(0) else 0

        for sample in prange(likelihoods.shape[0]):
            base = start + sample * width
            for index in range(width):
                flat[base + index] = 0.0
            logs = np.empty(7, np.float64)
            acc = np.empty(pairs, np.float64)
            pl0 = np.empty(max_pats, np.float64)
            pl1 = np.empty(max_pats, np.float64)
            pl2 = np.empty(max_pats, np.float64)
            for b in range(n_bins):
                c_lo = comp_starts[b]
                c_hi = comp_starts[b + 1]
                i_lo = inc_starts[b]
                i_hi = inc_starts[b + 1]
                if c_lo == c_hi and i_lo == i_hi:
                    continue
                dirty = False
                if c_lo < c_hi:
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
                    if c_dirty:
                        for p in range(pairs):
                            acc[p] = 0.0
                        dirty = True
                        for k_p in range(npb):
                            l0 = pl0[k_p]
                            l1 = pl1[k_p]
                            l2 = pl2[k_p]
                            if l0 == 0.0 and l1 == 0.0 and l2 == 0.0:
                                continue
                            g_pid = p_lo + k_p
                            p = 0
                            for second in range(founders):
                                if pat_alleles[g_pid, second] == 0:
                                    v0 = l0
                                    v1 = l1
                                else:
                                    v0 = l1
                                    v1 = l2
                                for first in range(second + 1):
                                    acc[p] += v1 if pat_alleles[g_pid, first] else v0
                                    p += 1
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
                        for code in range(7):
                            logs[code] = robust_log_likelihood(predictive_likelihood(p0, p1, p2, code)) - CENTER
                        p = 0
                        for second in range(founders):
                            a2 = inc_alleles[u, second]
                            s2 = inc_src[u, second]
                            for first in range(second + 1):
                                acc[p] += logs[pair_code(inc_alleles[u, first], a2, inc_src[u, first] == s2)]
                                p += 1
                if dirty:
                    for p in range(pairs):
                        flat[base + p * n_bins + b] = acc[p]
        return
    # Fallback for founders > 64: group usable sites by bin and transpose alleles/source_rows.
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
    for sample in prange(likelihoods.shape[0]):
        base = start + sample * width
        for index in range(width):
            flat[base + index] = 0.0
        logs = np.empty(7, np.float64)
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
                    p = 0
                    for second in range(founders):
                        if alleles_t[u, second] == 0:
                            v0 = l0
                            v1 = l1
                        else:
                            v0 = l1
                            v1 = l2
                        for first in range(second + 1):
                            acc[p] += v1 if alleles_t[u, first] else v0
                            p += 1
                else:
                    for code in range(7):
                        logs[code] = robust_log_likelihood(predictive_likelihood(p0, p1, p2, code)) - CENTER
                    p = 0
                    for second in range(founders):
                        a2 = alleles_t[u, second]
                        s2 = src_t[u, second]
                        for first in range(second + 1):
                            acc[p] += logs[pair_code(alleles_t[u, first], a2, src_t[u, first] == s2)]
                            p += 1
            if dirty:
                for p in range(pairs):
                    flat[base + p * n_bins + b] = acc[p]


def binned_emissions(
    inputs: JoinInputs,
    binning: JoinBinning,
    claim: Callable[[], int] | None = None,
) -> EmissionLayout:
    """The binned emissions of every block of a join (``inputs``: JoinInputs; ``binning``: JoinBinning).

    Each block reads its pre-fill inference calls, its kept mask and its source rows (founders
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
    for j, block in enumerate(blocks):
        alleles = np.ascontiguousarray(block.inference, dtype=np.int8)
        called = alleles >= 0
        usable = np.ascontiguousarray(np.asarray(block.kept, dtype=np.bool_) & called.any(axis=0))
        complete = np.ascontiguousarray(called.all(axis=0))
        site_bins = np.ascontiguousarray(binning.site_bins[j], dtype=np.int64)
        if not site_bins.flags.writeable:
            site_bins = site_bins.copy()
        if claim is not None:
            claim()
        _binned_log_emissions(
            layout.flat,
            int(layout.start[j]),
            likelihoods,
            int(inputs.offsets[j]),
            alleles,
            np.ascontiguousarray(block.source_rows, dtype=np.int32),
            usable,
            complete,
            site_bins,
            int(binning.bin_counts[j]),
        )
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
