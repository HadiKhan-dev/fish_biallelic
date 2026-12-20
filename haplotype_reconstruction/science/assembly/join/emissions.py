"""Binned emissions of one joined batch, equal-Morgan binning, and per-edge switch penalties.

The join scores a panel per sample by a Viterbi programme over unordered pairs of panel paths
(:mod:`.objective`) on *binned* emissions: each input component j is split into equal-Morgan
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

from haplotype_reconstruction.core.kernels import kernel, ro_view
from haplotype_reconstruction.science.shared.copying import COPYING_RATE, reset_probability, switch_cost
from haplotype_reconstruction.science.shared.emissions import (
    CENTER,
    centred_likelihoods,
    robust_log_likelihood,
)

from ...shared.symmetry import ceil_snap as _ceil_snap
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
    """Mirror-symmetric round-based coalescing of sparse join bins (< ``min_sites``) within a block.

    Identical outside-in paired contraction logic to ``painting/states.py:_symmetric_coalesce_spans``:
    merges adjacent bins whenever either bin has fewer than ``min_sites`` sites and their combined
    genetic span is at most ``max_merge_morgans`` (within a coordinate-scaled ULP tolerance),
    guaranteeing exact invariance under chromosome reversal.
    """
    m0 = len(spans)
    if m0 <= 1 or min_sites <= 1 or max_merge_morgans <= 0.0:
        return list(spans)
    if not any(e - s < min_sites for s, e in spans):
        return list(spans)

    dm_tol = max(_CEIL_SNAP_TOLERANCE * max(max_merge_morgans, 1e-6), _COORD_ULP_SCALE * coord_scale)
    max_dm = max_merge_morgans + dm_tol

    lo_site = [s for s, _ in spans]
    hi_site = [e for _, e in spans]
    lo_idx = np.fromiter(lo_site, dtype=np.int64, count=m0)
    hi_idx = np.fromiter((e - 1 for e in hi_site), dtype=np.int64, count=m0)
    lo_pos = pos[lo_idx].tolist()
    hi_pos = pos[hi_idx].tolist()
    lo_m = m[lo_idx].tolist() if has_map else None
    hi_m = m[hi_idx].tolist() if has_map else None

    def span_dm(u: int, v: int) -> float:
        if not has_map:
            return float((hi_pos[v] - lo_pos[u]) * fallback_rate)
        diff = hi_m[v] - lo_m[u]  # type: ignore[index]
        return diff if diff > 0.0 else 0.0

    # Doubly-linked surviving bins; node u also indexes edge (u, nxt[u]) when nxt[u] != -1.
    prev = [-1] + list(range(m0 - 1))
    nxt = list(range(1, m0)) + [-1]
    alive = [True] * m0
    elig = [False] * m0
    edm = [0.0] * m0
    ecnt = [0] * m0
    ebp = [0] * m0
    is_best1 = [False] * m0
    is_best2 = [False] * m0
    in_stalled1 = [False] * m0
    in_stalled2 = [False] * m0
    stalled1_heads: set[int] = set()
    stalled2_heads: set[int] = set()
    active1_heads: set[int] = set()
    dirty2: set[int] = set()
    visit = [0] * m0
    stamp = 0

    def edge_less(a: int, b: int) -> bool:
        if edm[a] < edm[b] - dm_tol:
            return True
        if abs(edm[a] - edm[b]) <= dm_tol:
            return (ecnt[a], ebp[a]) < (ecnt[b], ebp[b])
        return False

    def recompute_elig(u: int) -> None:
        v = nxt[u]
        if v == -1 or (hi_site[u] - lo_site[u] >= min_sites and hi_site[v] - lo_site[v] >= min_sites):
            elig[u] = False
            return
        dm = span_dm(u, v)
        if dm > max_dm:
            elig[u] = False
            return
        elig[u] = True
        edm[u] = dm
        ecnt[u] = hi_site[v] - lo_site[u]
        ebp[u] = int(hi_pos[v] - lo_pos[u])

    def compute_best1(u: int) -> bool:
        if not elig[u]:
            return False
        pu = prev[u]
        if pu != -1 and elig[pu] and edge_less(pu, u):
            return False
        nu = nxt[u]
        if nu != -1 and elig[nu] and edge_less(nu, u):
            return False
        return True

    def compute_best2(u: int) -> bool:
        if not elig[u] or in_stalled1[u]:
            return False
        has_blocked_nb = False
        pu = prev[u]
        if pu != -1:
            if in_stalled1[pu]:
                has_blocked_nb = True
            elif elig[pu] and edge_less(pu, u):
                return False
        nu = nxt[u]
        if nu != -1:
            if in_stalled1[nu]:
                has_blocked_nb = True
            elif elig[nu] and edge_less(nu, u):
                return False
        return has_blocked_nb

    def mark_dirty2(u: int) -> None:
        dirty2.add(u)
        pu = prev[u]
        if pu != -1:
            dirty2.add(pu)
        nu = nxt[u]
        if nu != -1:
            dirty2.add(nu)

    def clear_stalled1(u: int) -> tuple[int, int]:
        h = u if u in stalled1_heads else prev[u]
        stalled1_heads.remove(h)
        v = nxt[h]
        in_stalled1[h] = False
        in_stalled1[v] = False
        mark_dirty2(h)
        mark_dirty2(v)
        return h, v

    def clear_stalled2(u: int) -> tuple[int, int]:
        h = u if u in stalled2_heads else prev[u]
        stalled2_heads.remove(h)
        v = nxt[h]
        in_stalled2[h] = False
        in_stalled2[v] = False
        return h, v

    def classify_tier1_run(left: int, run_edges: int) -> None:
        if run_edges == 2:
            mid = nxt[left]
            if span_dm(left, nxt[mid]) > max_dm:
                stalled1_heads.add(left)
                in_stalled1[left] = True
                in_stalled1[mid] = True
                mark_dirty2(left)
                mark_dirty2(mid)
                return
        active1_heads.add(left)

    def collect_merges(heads, is_best: list[bool], center_dirty: set[int]) -> list[tuple[int, int]]:
        pending: list[tuple[int, int]] = []
        for h in heads:
            run_nodes: list[int] = []
            cur = h
            while cur != -1 and is_best[cur]:
                run_nodes.append(cur)
                cur = nxt[cur]
            run_edges = len(run_nodes)
            run_len = run_edges + 1
            if run_len % 2 == 0:
                for j in range(0, run_edges, 2):
                    pending.append((run_nodes[j], 2))
            elif run_len % 4 == 3:
                half = run_len // 2
                for j in range(0, half - 1, 2):
                    pending.append((run_nodes[j], 2))
                c_left = run_nodes[half - 1]
                c_mid = run_nodes[half]
                if span_dm(c_left, nxt[c_mid]) <= max_dm:
                    pending.append((c_left, 3))
                else:
                    center_dirty.add(c_left)
                    center_dirty.add(c_mid)
                for j in range(half + 2, run_edges, 2):
                    pending.append((run_nodes[j], 2))
            else:
                half = run_len // 2
                for j in range(0, half, 2):
                    pending.append((run_nodes[j], 2))
                for j in range(half + 1, run_edges, 2):
                    pending.append((run_nodes[j], 2))
        return pending

    any_elig = False
    for u in range(m0 - 1):
        recompute_elig(u)
        if elig[u]:
            any_elig = True
    if not any_elig:
        return list(spans)

    for u in range(m0 - 1):
        if elig[u]:
            is_best1[u] = compute_best1(u)

    idx = 0
    while idx < m0 - 1:
        if is_best1[idx]:
            left = idx
            while idx + 1 < m0 - 1 and is_best1[idx + 1]:
                idx += 1
            classify_tier1_run(left, idx - left + 1)
        idx += 1

    while True:
        dirty_run1: set[int] = set()
        if active1_heads:
            heads1 = list(active1_heads)
            active1_heads.clear()
            pending = collect_merges(heads1, is_best1, dirty_run1)
        elif stalled1_heads:
            # Inner iteration 1 emitted no merges (all local_best runs are unmergeable triples, so
            # every one is blocked). Any local_best edge of iteration 2 must touch a blocked triple,
            # and any iteration-2 unmergeable triple is sealed on both sides so iteration 3 is empty.
            if dirty2:
                dirty_run2: set[int] = set()
                for u in dirty2:
                    if not alive[u]:
                        continue
                    if in_stalled2[u]:
                        h2, v2 = clear_stalled2(u)
                        dirty_run2.add(h2)
                        dirty_run2.add(v2)
                    old_b2 = is_best2[u]
                    new_b2 = compute_best2(u)
                    is_best2[u] = new_b2
                    dirty_run2.add(u)
                    if old_b2 and not new_b2:
                        pu = prev[u]
                        if pu != -1:
                            dirty_run2.add(pu)
                        nu = nxt[u]
                        if nu != -1:
                            dirty_run2.add(nu)
                dirty2.clear()
                stamp += 1
                active2_heads: list[int] = []
                for u in dirty_run2:
                    if not alive[u] or not is_best2[u] or visit[u] == stamp:
                        continue
                    left = u
                    while prev[left] != -1 and is_best2[prev[left]]:
                        left = prev[left]
                    cur = left
                    run_edges = 0
                    while cur != -1 and is_best2[cur]:
                        visit[cur] = stamp
                        if in_stalled2[cur]:
                            clear_stalled2(cur)
                        run_edges += 1
                        cur = nxt[cur]
                    if run_edges == 2 and span_dm(left, nxt[nxt[left]]) > max_dm:
                        mid = nxt[left]
                        stalled2_heads.add(left)
                        in_stalled2[left] = True
                        in_stalled2[mid] = True
                    else:
                        active2_heads.append(left)
            else:
                active2_heads = []
            if not active2_heads:
                break
            pending = collect_merges(active2_heads, is_best2, dirty2)
        else:
            break

        # Clear stalled triples touching any merged node while pre-merge links are still intact.
        for a, span_cnt in pending:
            b = nxt[a]
            nodes = (a, b) if span_cnt == 2 else (a, b, nxt[b])
            for w in nodes:
                if in_stalled1[w]:
                    h1, v1 = clear_stalled1(w)
                    dirty_run1.add(h1)
                    dirty_run1.add(v1)
                if in_stalled2[w]:
                    h2, v2 = clear_stalled2(w)
                    dirty2.add(h2)
                    dirty2.add(v2)

        for a, span_cnt in pending:
            b = nxt[a]
            if span_cnt == 2:
                last = b
                dead = (b,)
            else:
                last = nxt[b]
                dead = (b, last)
            after = nxt[last]
            hi_site[a] = hi_site[last]
            hi_pos[a] = hi_pos[last]
            if has_map:
                hi_m[a] = hi_m[last]  # type: ignore[index]
            nxt[a] = after
            if after != -1:
                prev[after] = a
            for d in dead:
                alive[d] = False
                elig[d] = False
                is_best1[d] = False
                is_best2[d] = False
                prev[d] = -1
                nxt[d] = -1

        dirty_elig: set[int] = set()
        for a, _ in pending:
            dirty_elig.add(a)
            pa = prev[a]
            if pa != -1:
                dirty_elig.add(pa)

        dirty_best1: set[int] = set()
        for u in dirty_elig:
            recompute_elig(u)
            dirty_best1.add(u)
            dirty2.add(u)
            pu = prev[u]
            if pu != -1:
                dirty_best1.add(pu)
                dirty2.add(pu)
            nu = nxt[u]
            if nu != -1:
                dirty_best1.add(nu)
                dirty2.add(nu)

        for u in dirty_best1:
            if in_stalled1[u]:
                h1, v1 = clear_stalled1(u)
                dirty_run1.add(h1)
                dirty_run1.add(v1)
            old_b1 = is_best1[u]
            new_b1 = compute_best1(u)
            is_best1[u] = new_b1
            dirty_run1.add(u)
            if old_b1 and not new_b1:
                pu = prev[u]
                if pu != -1:
                    dirty_run1.add(pu)
                nu = nxt[u]
                if nu != -1:
                    dirty_run1.add(nu)

        stamp += 1
        for u in dirty_run1:
            if not alive[u] or not is_best1[u] or visit[u] == stamp:
                continue
            left = u
            while prev[left] != -1 and is_best1[prev[left]]:
                left = prev[left]
            cur = left
            run_edges = 0
            while cur != -1 and is_best1[cur]:
                visit[cur] = stamp
                if in_stalled1[cur]:
                    clear_stalled1(cur)
                run_edges += 1
                cur = nxt[cur]
            classify_tier1_run(left, run_edges)

    out: list[tuple[int, int]] = []
    cur = 0
    while cur != -1:
        out.append((lo_site[cur], hi_site[cur]))
        cur = nxt[cur]
    return out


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
        # raw is non-decreasing in genomic order; compress empty intervals away in O(L).
        change = np.flatnonzero(raw[1:] != raw[:-1]) + 1
        first_idx = np.concatenate((np.zeros(1, dtype=np.int64), change))
        counts = np.diff(first_idx, append=length)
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
def _scatter_incomplete_row(acc, alleles, src, row_idx, founders, p0, p1, p2, logs):
    classes = 7
    for i in range(founders):
        if alleles[row_idx, i] > 1:
            classes = ASSEMBLY_CODES
            break
    for code in range(classes):
        logs[code] = robust_log_likelihood(assembly_likelihood(p0, p1, p2, code)) - CENTER
    p = 0
    for second in range(founders):
        a2 = alleles[row_idx, second]
        s2 = src[row_idx, second]
        for first in range(second + 1):
            acc[p] += logs[assembly_pair_code(alleles[row_idx, first], a2, src[row_idx, first] == s2)]
            p += 1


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
    """Group usable sites by bin and deduplicate complete-site allele bitmasks (founders <= 64)."""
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
            order = _mask_order(comp_masks[lo:hi], founders)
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
    return comp_starts, inc_starts, comp_sites, inc_sites, inc_alleles, inc_src, pat_starts, site_pat, pat_alleles, max_pats


@kernel(
    overloads="i64, f64[1], i64, f32[3]:ro|f32[3]:A:ro, i64, i64[1]*4, i8[2], i32[2], i64[1]*2, i8[2], i64*5",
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
    inc_starts,
    comp_sites,
    inc_sites,
    inc_alleles,
    inc_src,
    pat_starts,
    site_pat,
    pat_alleles,
    max_pats,
    founders,
    pairs,
    width,
    n_bins,
):
    """Fill one sample's binned emissions using deduplicated complete-site allele patterns."""
    base = start + sample * width
    for index in range(width):
        flat[base + index] = 0.0
    logs = np.empty(ASSEMBLY_CODES, np.float64)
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
                _scatter_incomplete_row(acc, inc_alleles, inc_src, u, founders, p0, p1, p2, logs)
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
                _scatter_incomplete_row(acc, alleles_t, src_t, u, founders, p0, p1, p2, logs)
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
    # Fast path for founders <= 64: deduplicate complete-site allele bitmasks per bin so each sample
    # sums log-likelihoods once per distinct allele pattern before scattering into acc[pairs].
    if founders <= 64:
        (
            comp_starts, inc_starts, comp_sites, inc_sites, inc_alleles, inc_src,
            pat_starts, site_pat, pat_alleles, max_pats,
        ) = _prepare_binned_fast(alleles, source_rows, usable, complete, site_bins, founders, sites, n_bins)
        for sample in prange(likelihoods.shape[0]):
            _binned_emissions_sample_fast(
                np.int64(sample), flat, start, likelihoods, offset,
                comp_starts, inc_starts, comp_sites, inc_sites, inc_alleles, inc_src,
                pat_starts, site_pat, pat_alleles, max_pats, founders, pairs, width, n_bins,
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
    for j, block in enumerate(blocks):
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
