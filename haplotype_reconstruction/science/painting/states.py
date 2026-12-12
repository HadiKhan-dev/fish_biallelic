"""Hidden states, Morgan/physical reference windows, fine bins and Job B calibration folds of one component's painting HMM.

A component's founder rows are pooled into trajectory classes: rows whose
inference calls (-1 / 0 / 1) agree at every selected site cannot be told apart
by any sample and form one class. The HMM state of one homologue (track) is a
class or BACKGROUND, a haplotype the panel does not represent, whose allele at
each site is drawn from the Beta(1, 1) posterior mean of the class alleles
there. A sample's state is an ordered pair of track states.

Selected sites are the component's kept sites where at least one row is called:
a site without any founder call carries no ancestry evidence (q = 0.5 diagonal
versus off-diagonal structure must not create evidence from no observation).

Reference windows (H12) partition selected sites symmetrically in genetic and
physical coordinates (W_M = 0.20 cM, W_bp = 200 kb, W_bp_min = 25 kb,
W_sites_max = 1024, W_sites_min = 25 guarded by <= 2.0 cM). Fine painting bins
(H11) subdivide each reference window symmetrically to <= 0.025 cM and <= 64
sites (omitting empty intervals and mirror-symmetrically coalescing sparse
bins below ``min_bin_sites`` up to ``fine_bin_merge_max_morgans``, an exact
no-op on dense WGS) and record each fine bin's parent window in
``PaintingBins.window_index``. All partitioning depends only on site positions
and the genetic map (strictly 0/1 REF/ALT invariant and chromosome-mirror
symmetric).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from numba import prange, types

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.painting import PaintingBins, PaintingStates
from ...core.kernels import kernel
from .parameters import PaintingParameters

# Sites per gather of the cohort law in with_cohort (bounds its N x sites x 2 temporary).
COHORT_CHUNK_SITES = 65536

_CEIL_SNAP_TOLERANCE = 1e-11
_MIDPOINT_TOLERANCE = 1e-11
_FLOOR_SNAP_TOLERANCE = 1e-11
_COORD_ULP_SCALE = 1e-13


def background_alt_frequency(named_alleles: np.ndarray) -> np.ndarray:
    """BACKGROUND's ALT probability per site: (1 + ALT calls) / (2 + calls).

    ``named_alleles`` int8[C, L] holds -1 / 0 / 1; the result is the Beta(1, 1)
    posterior mean of the called class alleles at each site.
    """
    called = named_alleles >= 0
    alt_calls = np.sum(named_alleles == 1, axis=0)
    calls = np.sum(called, axis=0)
    return (1.0 + alt_calls) / (2.0 + calls)


def with_cohort(panels, loo_frequencies):
    """The component panels with their sites' cohort ALT allele frequency attached (ComponentPanel.cohort_alt): the
    mean over samples of q2 + q1 / 2 of the contig's leave-one-out cohort homozygote shares ``loo_frequencies``
    float[N, L, 2], at each panel's contig sites. A panel that already carries it is returned unchanged; None
    leaves the panels as they are."""
    if loo_frequencies is None:
        return tuple(panels)
    out = []
    for panel in panels:
        if panel.cohort_alt is None:
            columns = panel.site_indices()
            frequency = np.empty(len(columns), dtype=np.float64)
            for start in range(0, len(columns), COHORT_CHUNK_SITES):  # bounded temporaries (N x chunk x 2)
                part = np.asarray(loo_frequencies[:, columns[start : start + COHORT_CHUNK_SITES]], dtype=np.float64)
                q0, q2 = part[..., 0], part[..., 1]
                frequency[start : start + COHORT_CHUNK_SITES] = np.mean(
                    q2 + 0.5 * np.maximum(0.0, 1.0 - q0 - q2), axis=0
                )
            panel = replace(panel, cohort_alt=frequency)
        out.append(panel)
    return tuple(out)


def build_states(
    positions: np.ndarray, inference: np.ndarray, kept: np.ndarray, cohort_alt: np.ndarray | None = None
) -> PaintingStates:
    """Trajectory classes of a component's inference calls at its selected sites.

    ``positions`` int64[L], ``inference`` int8[K, L] (-1 / 0 / 1, the pre-fill
    snapshot) and ``kept`` bool[L] of one component panel. Rows with identical
    calls at every selected site share a class. ``cohort_alt`` float64[L] (ComponentPanel.cohort_alt) is BACKGROUND's
    law, the sites' cohort ALT allele frequency; None = the frequency of the panel's own calls.
    """
    called = inference >= 0
    site_indices = np.flatnonzero(kept & np.any(called, axis=0)).astype(np.int64)
    selected = np.ascontiguousarray(inference[:, site_indices], dtype=np.int8)
    classes: list[list[int]] = []
    seen: dict[bytes, int] = {}
    for row in range(selected.shape[0]):
        signature = selected[row].tobytes()
        index = seen.get(signature)
        if index is None:
            seen[signature] = len(classes)
            classes.append([row])
        else:
            classes[index].append(row)
    representatives = np.asarray([members[0] for members in classes], dtype=np.int64)
    named_alleles = np.ascontiguousarray(selected[representatives]).reshape(len(classes), len(site_indices))
    return PaintingStates(
        site_indices=site_indices,
        positions=np.ascontiguousarray(np.asarray(positions, dtype=np.int64)[site_indices]),
        named_alleles=named_alleles,
        classes=tuple(tuple(members) for members in classes),
        background_frequency=(
            background_alt_frequency(named_alleles)
            if cohort_alt is None
            else np.ascontiguousarray(np.asarray(cohort_alt, dtype=np.float64)[site_indices])
        ),
    )


def _ceil_snap(ratio: float, tol: float = _CEIL_SNAP_TOLERANCE) -> int:
    """Ceiling snapped down when within relative/absolute ``tol`` above an integer."""
    nearest = round(ratio)
    if ratio > nearest and ratio - nearest <= tol * max(1.0, abs(nearest)):
        return int(nearest)
    return int(math.ceil(ratio))


def _map_coord_scale(genetic_map: ChromosomeGeneticMap, morgans: np.ndarray, has_map: bool) -> float:
    """Mirror-symmetric coordinate scale (Morgans) of a chromosome map for ULP-snap tolerances."""
    if not has_map or len(morgans) == 0:
        return 0.0
    map_cm = getattr(genetic_map, "map_cm", None)
    if map_cm is not None and len(map_cm) > 0:
        return max(1.0, abs(float(map_cm[-1]) - float(map_cm[0])) / 100.0)
    return max(1.0, float(morgans[-1] - morgans[0]))


def _split_symmetric_distances(
    s: int,
    e: int,
    d_left: np.ndarray,
    d_right: np.ndarray,
    span: float,
    n_int: int,
    coord_scale: float,
) -> list[tuple[int, int]]:
    """Partition ``[s, e)`` into ``n_int`` mirror-symmetric equal-coordinate buckets, omitting empties."""
    if n_int <= 1 or e - s <= 1 or span <= 0.0:
        return [(s, e)] if e > s else []
    diff = d_left - d_right
    mid_eps = max(_MIDPOINT_TOLERANCE * span, _COORD_ULP_SCALE * coord_scale)
    left = diff < -mid_eps
    right = diff > mid_eps
    mid = ~(left | right)
    if (n_int % 2) == 0 and np.any(mid):
        n_int += 1
    bin_width = span / float(n_int)
    floor_tol = max(_FLOOR_SNAP_TOLERANCE, _COORD_ULP_SCALE * (coord_scale / max(bin_width, 1e-300)))
    raw = np.empty(e - s, dtype=np.int64)
    even = (n_int % 2) == 0
    half_max = (n_int // 2 - 1) if even else (n_int // 2)
    right_top = n_int if even else (n_int - 1)
    if np.any(left):
        raw[left] = np.minimum(
            half_max,
            np.floor((d_left[left] / span) * n_int + floor_tol).astype(np.int64),
        )
    if np.any(mid):
        raw[mid] = n_int // 2
    if np.any(right):
        raw[right] = right_top - np.minimum(
            half_max,
            np.floor((d_right[right] / span) * n_int + floor_tol).astype(np.int64),
        )
    _, first_idx, counts = np.unique(raw, return_index=True, return_counts=True)
    return [(s + int(f), s + int(f + c)) for f, c in zip(first_idx, counts, strict=True)]


def _symmetric_morgan_split(
    positions: np.ndarray,
    morgans: np.ndarray,
    s: int,
    e: int,
    max_morgans: float,
    *,
    has_map: bool,
    fallback_rate: float,
    coord_scale: float | None = None,
) -> list[tuple[int, int]]:
    """Split ``[s, e)`` symmetrically into equal-Morgan intervals of width <= ``max_morgans``, omitting empties."""
    if e <= s:
        return []
    if e - s <= 1 or max_morgans <= 0.0:
        return [(s, e)]
    if not has_map:
        dx_span = int(positions[e - 1] - positions[s])
        span = dx_span * fallback_rate
        if span <= 0.0:
            return [(s, e)]
        n_int = max(1, _ceil_snap(span / max_morgans))
        if n_int <= 1:
            return [(s, e)]
        d_left = (positions[s:e] - positions[s]).astype(np.float64) * fallback_rate
        d_right = (positions[e - 1] - positions[s:e]).astype(np.float64) * fallback_rate
        return _split_symmetric_distances(s, e, d_left, d_right, span, n_int, span)
    m_lo = float(morgans[s])
    m_hi = float(morgans[e - 1])
    span = max(0.0, m_hi - m_lo)
    if span <= 0.0:
        return [(s, e)]
    scale = max(span, float(morgans[-1] - morgans[0])) if coord_scale is None else max(span, float(coord_scale))
    ratio_tol = max(_CEIL_SNAP_TOLERANCE, _COORD_ULP_SCALE * (scale / max_morgans))
    n_int = max(1, _ceil_snap(span / max_morgans, tol=ratio_tol))
    if n_int <= 1:
        return [(s, e)]
    d_left = morgans[s:e] - m_lo
    d_right = m_hi - morgans[s:e]
    return _split_symmetric_distances(s, e, d_left, d_right, span, n_int, scale)


def _symmetric_bp_split(
    positions: np.ndarray,
    s: int,
    e: int,
    max_bp: int,
    *,
    n_parts: int | None = None,
) -> list[tuple[int, int]]:
    """Split ``[s, e)`` symmetrically into equal-bp intervals using exact integer distances, omitting empties."""
    if e <= s:
        return []
    if e - s <= 1:
        return [(s, e)]
    dx_span = int(positions[e - 1] - positions[s])
    if dx_span <= 0:
        return [(s, e)]
    if n_parts is None:
        if max_bp <= 0 or dx_span <= max_bp:
            return [(s, e)]
        n_int = max(1, _ceil_snap(dx_span / float(max_bp)))
    else:
        n_int = int(n_parts)
    if n_int <= 1:
        return [(s, e)]
    d_left = (positions[s:e] - positions[s]).astype(np.float64)
    d_right = (positions[e - 1] - positions[s:e]).astype(np.float64)
    return _split_symmetric_distances(s, e, d_left, d_right, float(dx_span), n_int, float(dx_span))


def _symmetric_site_cap_split(s: int, e: int, max_sites: int) -> list[tuple[int, int]]:
    """Split ``[s, e)`` into a palindromic sequence of bins each containing at most ``max_sites`` sites.

    When ``n = e - s`` is odd and ``ceil(n / max_sites)`` is even, uses ``k = ceil(n / max_sites) + 1``
    (odd) because an even-length palindrome always has even sum; every emitted bin has size in ``[1, max_sites]``
    and reversing the site axis yields the exact mirror partition.
    """
    n = e - s
    if n <= 0:
        return []
    if max_sites <= 0 or n <= max_sites:
        return [(s, e)]
    k = int(math.ceil(n / max_sites))
    if (n % 2 == 1) and (k % 2 == 0):
        k += 1
    base, extra = divmod(n, k)
    sizes = [base] * k
    if extra > 0:
        if (k - extra) % 2 == 0:
            start = (k - extra) // 2
            for idx in range(start, start + extra):
                sizes[idx] += 1
        else:
            center = k // 2
            half = extra // 2
            for idx in range(center - half, center):
                sizes[idx] += 1
            for idx in range(center + 1, center + 1 + half):
                sizes[idx] += 1
    out: list[tuple[int, int]] = []
    cur = s
    for sz in sizes:
        out.append((cur, cur + sz))
        cur += sz
    return out


def _symmetric_coalesce_spans(
    spans: list[tuple[int, int]],
    positions: np.ndarray,
    morgans: np.ndarray,
    *,
    has_map: bool,
    fallback_rate: float,
    min_sites: int,
    max_sites: int,
    min_bp: int,
    max_bp: int,
    max_merge_morgans: float,
    coord_scale: float | None = None,
) -> list[tuple[int, int]]:
    """Mirror-symmetric round-based coalescing of undersized windows.

    Merges windows with ``cnt < min_sites`` or ``bp < min_bp`` while respecting ``max_sites``,
    ``max_merge_morgans``, and (for bp-only merges) ``max_bp``. Every round selects maximal
    contiguous runs of local-best eligible edges using strictly mirror-symmetric costs and
    contracts each run symmetrically, guaranteeing exact invariance under chromosome reversal.
    """
    if len(spans) <= 1 or (min_sites <= 1 and min_bp <= 0):
        return list(spans)

    scale = (
        (max(1.0, float(morgans[-1] - morgans[0])) if has_map and len(morgans) else 0.0)
        if coord_scale is None
        else float(coord_scale)
    )
    dm_tol = max(_CEIL_SNAP_TOLERANCE * max(max_merge_morgans, 1e-6), _COORD_ULP_SCALE * scale)

    def span_dm(s_lo: int, e_hi: int) -> float:
        if not has_map:
            return float((positions[e_hi - 1] - positions[s_lo]) * fallback_rate)
        return max(0.0, float(morgans[e_hi - 1] - morgans[s_lo]))

    def can_merge_span(s_lo: int, e_hi: int, *, needs_sites: bool, needs_bp: bool) -> tuple[bool, float, int, int]:
        cnt = e_hi - s_lo
        if max_sites > 0 and cnt > max_sites:
            return False, math.inf, 0, 0
        dm = span_dm(s_lo, e_hi)
        if dm > max_merge_morgans + dm_tol:
            return False, math.inf, 0, 0
        bp = int(positions[e_hi - 1] - positions[s_lo])
        if (not needs_sites) and needs_bp and max_bp > 0 and bp > max_bp:
            return False, math.inf, 0, 0
        return True, dm, cnt, bp

    current = list(spans)
    while len(current) > 1:
        m_win = len(current)
        under_sites = [(e - s) < min_sites for s, e in current]
        under_bp = [min_bp > 0 and int(positions[e - 1] - positions[s]) < min_bp for s, e in current]
        if not (any(under_sites) or any(under_bp)):
            break

        n_edges = m_win - 1
        eligible = [False] * n_edges
        edge_dm = [0.0] * n_edges
        edge_cnt = [0] * n_edges
        edge_bp = [0] * n_edges
        any_eligible = False
        for i in range(n_edges):
            ns = under_sites[i] or under_sites[i + 1]
            nb = under_bp[i] or under_bp[i + 1]
            if not (ns or nb):
                continue
            ok, dm, cnt, bp = can_merge_span(current[i][0], current[i + 1][1], needs_sites=ns, needs_bp=nb)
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

        # Recompute local-best runs; if an isolated 3-window symmetric tie cannot merge all 3,
        # block both of its tied edges together so remaining symmetric edges can still contract.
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

            # Collect maximal contiguous runs of local-best edges (guaranteed window-disjoint).
            runs: list[tuple[int, int]] = []
            idx = 0
            while idx < n_edges:
                if local_best[idx]:
                    lo = idx
                    while idx + 1 < n_edges and local_best[idx + 1]:
                        idx += 1
                    runs.append((lo, idx))
                idx += 1

            merges: dict[int, int] = {}  # first_win -> last_win (inclusive)
            newly_blocked = False
            for lo, hi in runs:
                length = hi - lo + 2  # number of windows lo .. hi + 1
                if length % 2 == 0:
                    for w in range(lo, hi + 1, 2):
                        merges[w] = w + 1
                elif length % 4 == 3:
                    center = lo + length // 2
                    for w in range(lo, center - 1, 2):
                        merges[w] = w + 1
                    ns3 = under_sites[center - 1] or under_sites[center] or under_sites[center + 1]
                    nb3 = under_bp[center - 1] or under_bp[center] or under_bp[center + 1]
                    ok3 = can_merge_span(
                        current[center - 1][0], current[center + 1][1], needs_sites=ns3, needs_bp=nb3
                    )[0]
                    if ok3:
                        merges[center - 1] = center + 1
                    elif length == 3:
                        blocked[lo] = True
                        blocked[hi] = True
                        newly_blocked = True
                    for w in range(center + 2, hi + 1, 2):
                        merges[w] = w + 1
                else:  # length % 4 == 1 (length >= 5)
                    center = lo + length // 2
                    for w in range(lo, center, 2):
                        merges[w] = w + 1
                    for w in range(center + 1, hi + 1, 2):
                        merges[w] = w + 1

            if merges:
                nxt: list[tuple[int, int]] = []
                w = 0
                while w < m_win:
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


def build_reference_windows(
    positions: np.ndarray,
    genetic_map: ChromosomeGeneticMap,
    parameters: PaintingParameters | None = None,
) -> list[tuple[int, int]]:
    """Build mirror-symmetric coarsened reference windows (H12) over selected ``positions``.

    Respects ``reference_window_morgans`` (0.20 cM), ``reference_window_max_bp`` (200 kb on dense
    windows), ``reference_window_min_bp`` (25 kb, subordinate to ``max_sites`` and
    ``merge_max_morgans``), ``reference_window_max_sites`` (1024), and
    ``reference_window_min_sites`` (25, guarded by ``<= reference_window_merge_max_morgans`` = 2.0 cM).
    """
    cfg = PaintingParameters() if parameters is None else parameters
    positions = np.asarray(positions, dtype=np.int64)
    n_sites = len(positions)
    if n_sites == 0:
        return []
    if n_sites == 1:
        return [(0, 1)]

    has_map = bool(getattr(genetic_map, "has_map", True))
    fallback_rate = float(getattr(genetic_map, "fallback_rate_per_bp", 0.0)) if not has_map else 0.0
    morgans = (
        np.empty(0, dtype=np.float64)
        if not has_map
        else np.asarray(genetic_map.cumulative_morgans(positions), dtype=np.float64).reshape(-1)
    )
    coord_scale = _map_coord_scale(genetic_map, morgans, has_map)

    # Step 1: Equal-Morgan split at <= reference_window_morgans (empty intervals omitted).
    windows = _symmetric_morgan_split(
        positions,
        morgans,
        0,
        n_sites,
        float(cfg.reference_window_morgans),
        has_map=has_map,
        fallback_rate=fallback_rate,
        coord_scale=coord_scale,
    )

    # Step 2: Physical upper cap (dense windows only) and site cap.
    w_bp = int(cfg.reference_window_max_bp)
    w_sites_max = int(cfg.reference_window_max_sites)
    w_sites_min = int(cfg.reference_window_min_sites)
    split_w: list[tuple[int, int]] = []
    for s, e in windows:
        cnt = e - s
        bp_span = int(positions[e - 1] - positions[s])
        pieces = [(s, e)]
        if w_bp > 0 and bp_span > w_bp and (cnt >= max(2, 2 * w_sites_min) or cnt > w_sites_max):
            pieces = _symmetric_bp_split(positions, s, e, w_bp)
        for ps, pe in pieces:
            if w_sites_max > 0 and (pe - ps) > w_sites_max:
                split_w.extend(_symmetric_site_cap_split(ps, pe, w_sites_max))
            else:
                split_w.append((ps, pe))

    # Step 3: Mirror-symmetric coalescing of windows below min_sites or min_bp, guarded by
    # <= reference_window_merge_max_morgans and <= reference_window_max_sites.
    return _symmetric_coalesce_spans(
        split_w,
        positions,
        morgans,
        has_map=has_map,
        fallback_rate=fallback_rate,
        min_sites=w_sites_min,
        max_sites=w_sites_max,
        min_bp=int(cfg.reference_window_min_bp),
        max_bp=w_bp,
        max_merge_morgans=float(cfg.reference_window_merge_max_morgans),
        coord_scale=coord_scale,
    )


def build_bins(
    positions: np.ndarray,
    genetic_map: ChromosomeGeneticMap,
    parameters: PaintingParameters | None = None,
    *,
    reference_only: bool | None = None,
) -> PaintingBins:
    """Build mirror-symmetric painting bins nested strictly inside H12 reference windows.

    First constructs the ``W`` reference windows (:func:`build_reference_windows`). When
    ``reference_only`` is True (or ``parameters.reference_grid`` is True when ``reference_only``
    is None), each reference window is emitted directly as one bin (``B == W``,
    ``window_index = 0..W-1``). Otherwise every reference window is subdivided symmetrically into
    fine bins satisfying ``Delta M <= max_bin_morgans`` and ``sites <= max_bin_sites`` (omitting
    empty intervals and mirror-symmetrically coalescing sparse bins with fewer than
    ``min_bin_sites`` sites up to ``fine_bin_merge_max_morgans``, a no-op on dense WGS), with
    ``window_index[b]`` recording each fine bin's parent reference window.
    """
    cfg = PaintingParameters() if parameters is None else parameters
    positions = np.asarray(positions, dtype=np.int64)
    n_sites = len(positions)
    if n_sites == 0:
        empty = np.zeros(0, dtype=np.int64)
        return PaintingBins(
            empty,
            empty.copy(),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )

    ref_only = bool(cfg.reference_grid) if reference_only is None else bool(reference_only)
    windows = build_reference_windows(positions, genetic_map, cfg)
    starts_list: list[int] = []
    stops_list: list[int] = []
    win_idx_list: list[int] = []

    if ref_only:
        for w, (ws, we) in enumerate(windows):
            starts_list.append(ws)
            stops_list.append(we)
            win_idx_list.append(w)
    else:
        has_map = bool(getattr(genetic_map, "has_map", True))
        fallback_rate = float(getattr(genetic_map, "fallback_rate_per_bp", 0.0)) if not has_map else 0.0
        morgans = (
            np.empty(0, dtype=np.float64)
            if not has_map
            else np.asarray(genetic_map.cumulative_morgans(positions), dtype=np.float64).reshape(-1)
        )
        coord_scale = _map_coord_scale(genetic_map, morgans, has_map)
        max_m = float(cfg.max_bin_morgans)
        max_sites = int(cfg.max_bin_sites)
        fine_min_sites = min(int(cfg.min_bin_sites), max_sites)
        fine_merge_max_m = float(cfg.fine_bin_merge_max_morgans)
        for w, (ws, we) in enumerate(windows):
            fine_m = _symmetric_morgan_split(
                positions,
                morgans,
                ws,
                we,
                max_m,
                has_map=has_map,
                fallback_rate=fallback_rate,
                coord_scale=coord_scale,
            )
            win_fine: list[tuple[int, int]] = []
            for fs, fe in fine_m:
                win_fine.extend(_symmetric_site_cap_split(fs, fe, max_sites))
            if len(win_fine) > 1 and fine_min_sites > 1 and fine_merge_max_m > 0.0:
                win_fine = _symmetric_coalesce_spans(
                    win_fine,
                    positions,
                    morgans,
                    has_map=has_map,
                    fallback_rate=fallback_rate,
                    min_sites=fine_min_sites,
                    max_sites=max_sites,
                    min_bp=0,
                    max_bp=0,
                    max_merge_morgans=fine_merge_max_m,
                    coord_scale=coord_scale,
                )
            for bs, be in win_fine:
                starts_list.append(bs)
                stops_list.append(be)
                win_idx_list.append(w)

    starts = np.asarray(starts_list, dtype=np.int64)
    stops = np.asarray(stops_list, dtype=np.int64)
    window_index = np.asarray(win_idx_list, dtype=np.int64)
    sizes = stops - starts
    # Exact integer sums (far below 2**53) divided by the counts: equal to np.mean per bin and mirror symmetric.
    sums = np.add.reduceat(positions.astype(np.float64), starts)
    centers = sums / sizes
    edges = np.empty(len(starts) + 1, dtype=np.int64)
    edges[0] = positions[0]
    if len(starts) > 1:
        edges[1:-1] = (positions[stops[:-1] - 1] + positions[starts[1:]] + 1) // 2
    edges[-1] = positions[-1] + 1
    return PaintingBins(starts, stops, centers, edges, window_index)


def build_calibration_fold_blocks(
    positions: np.ndarray,
    genetic_map: ChromosomeGeneticMap,
    parameters: PaintingParameters | None = None,
    *,
    read_sharing_reach_bp: int = 0,
    folds: int | None = None,
) -> list[tuple[int, int]]:
    """Build mirror-symmetric read-independent contiguous blocks for Job B calibration folds (H12).

    Target physical width is ``min(max_bp, max(min_bp, 2 * read_sharing_reach_bp))`` (10 kb–100 kb),
    clamped to ``[>= min_sites, <= max_morgans]`` with ``<= max_morgans`` (1.0 cM) strictly taking
    precedence over ``>= min_sites`` (15 sites). When a tiny component collapses to one block while
    carrying at least two sites, splits it symmetrically into ``min(folds, n_sites)`` parts so no
    fold masks the entire component.
    """
    cfg = PaintingParameters() if parameters is None else parameters
    positions = np.asarray(positions, dtype=np.int64)
    n_sites = len(positions)
    if n_sites == 0:
        return []
    if n_sites == 1:
        return [(0, 1)]

    n_folds = int(cfg.observation_fit_folds if folds is None else folds)
    target_bp = min(
        int(cfg.calibration_fold_max_bp),
        max(int(cfg.calibration_fold_min_bp), 2 * max(0, int(read_sharing_reach_bp))),
    )
    min_sites = int(cfg.calibration_fold_min_sites)
    max_morgans = float(cfg.calibration_fold_max_morgans)

    has_map = bool(getattr(genetic_map, "has_map", True))
    fallback_rate = float(getattr(genetic_map, "fallback_rate_per_bp", 0.0)) if not has_map else 0.0
    morgans = (
        np.empty(0, dtype=np.float64)
        if not has_map
        else np.asarray(genetic_map.cumulative_morgans(positions), dtype=np.float64).reshape(-1)
    )
    coord_scale = _map_coord_scale(genetic_map, morgans, has_map)

    # Step 1: Hard genetic ceiling <= max_morgans (takes precedence over min_sites).
    genetic_spans = _symmetric_morgan_split(
        positions,
        morgans,
        0,
        n_sites,
        max_morgans,
        has_map=has_map,
        fallback_rate=fallback_rate,
        coord_scale=coord_scale,
    )

    # Step 2: Subdivide each <= max_morgans span symmetrically toward target_bp while keeping >= min_sites.
    blocks: list[tuple[int, int]] = []
    for s, e in genetic_spans:
        cnt = e - s
        bp_span = int(positions[e - 1] - positions[s])
        if bp_span > target_bp and cnt >= max(2, 2 * min_sites):
            k_bp = max(1, int(math.floor(bp_span / float(target_bp) + 0.5)))
            k_target = min(k_bp, cnt // min_sites)
            if k_target > 1:
                blocks.extend(_symmetric_bp_split(positions, s, e, target_bp, n_parts=k_target))
                continue
        blocks.append((s, e))

    # Step 3: Mirror-symmetric coalescing of blocks below min_sites, strictly guarded by <= max_morgans.
    blocks = _symmetric_coalesce_spans(
        blocks,
        positions,
        morgans,
        has_map=has_map,
        fallback_rate=fallback_rate,
        min_sites=min_sites,
        max_sites=0,
        min_bp=0,
        max_bp=0,
        max_merge_morgans=max_morgans,
        coord_scale=coord_scale,
    )

    # Guard tiny components (< target_bp and < max_morgans) so a single fold never hides 100% of the component.
    if len(blocks) == 1 and n_folds >= 2 and n_sites >= 2:
        k = min(n_folds, n_sites)
        base, extra = divmod(n_sites, k)
        if (n_sites % 2 == 1) and (k % 2 == 0) and k < n_sites:
            k += 1
            base, extra = divmod(n_sites, k)
        sizes = [base] * k
        if extra > 0:
            if (k - extra) % 2 == 0:
                start = (k - extra) // 2
                for idx in range(start, start + extra):
                    sizes[idx] += 1
            else:
                center = k // 2
                half = extra // 2
                for idx in range(center - half, center):
                    sizes[idx] += 1
                for idx in range(center + 1, center + 1 + half):
                    sizes[idx] += 1
        blocks = []
        cur = 0
        for sz in sizes:
            blocks.append((cur, cur + sz))
            cur += sz
    return blocks

# Supported layouts for typed stage routes.
_OVERLOADS = {
    "_local_allele_keys_kernel": (
        (
            types.Array(types.int8, 2, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
            types.Array(types.int64, 1, "C", readonly=False, aligned=True),
        ),
        (
            types.Array(types.int8, 2, "C", readonly=True, aligned=True),
            types.Array(types.int64, 1, "C", readonly=True, aligned=True),
            types.Array(types.int64, 1, "C", readonly=True, aligned=True),
        ),
    ),
}


@kernel(overloads=_OVERLOADS["_local_allele_keys_kernel"], cache=True, parallel=True, nogil=True)
def _local_allele_keys_kernel(named_alleles, bin_starts, bin_stops):
    n_classes, n_sites = named_alleles.shape
    n_bins = len(bin_starts)
    keys = np.empty((n_bins, n_classes + 1), dtype=np.int32)
    anchored = np.zeros(n_classes, dtype=np.bool_)
    for class_index in range(n_classes):
        for site in range(n_sites):
            if named_alleles[class_index, site] >= 0:
                anchored[class_index] = True
                break
    for bin_index in prange(n_bins):
        start = bin_starts[bin_index]
        stop = bin_stops[bin_index]
        poolable = np.zeros(n_classes, dtype=np.bool_)
        for class_index in range(n_classes):
            if anchored[class_index]:
                for site in range(start, stop):
                    if named_alleles[class_index, site] >= 0:
                        poolable[class_index] = True
                        break
        # Partition refinement: a new group is the first-seen pair of
        # (previous group, allele + 1), so groups are exact {-1,0,1} vectors.
        group = np.zeros(n_classes, dtype=np.int64)
        table = np.empty(3 * n_classes, dtype=np.int64)
        for site in range(start, stop):
            table[:] = -1
            next_group = 0
            for class_index in range(n_classes):
                if not poolable[class_index]:
                    continue
                slot = group[class_index] * 3 + named_alleles[class_index, site] + 1
                if table[slot] < 0:
                    table[slot] = next_group
                    next_group += 1
                group[class_index] = table[slot]
        smallest = np.full(n_classes + 1, -1, dtype=np.int64)
        for class_index in range(n_classes):
            if poolable[class_index] and smallest[group[class_index]] < 0:
                smallest[group[class_index]] = class_index
        for class_index in range(n_classes):
            if not anchored[class_index]:
                keys[bin_index, class_index] = n_classes
            elif poolable[class_index]:
                keys[bin_index, class_index] = smallest[group[class_index]]
            else:
                keys[bin_index, class_index] = class_index
        keys[bin_index, n_classes] = n_classes
    return keys


def local_allele_keys(named_alleles: np.ndarray, bins: PaintingBins) -> np.ndarray:
    """Per-bin allele-equivalence keys of the states, int32[B, C + 1].

    A class is poolable in a bin if it is anchored (called at some selected
    site of the component) and called at one of the bin's sites. Poolable
    classes with identical -1/0/1 vectors over the bin share the key of their
    smallest class; other anchored classes key to themselves; unanchored
    classes and BACKGROUND key to the public UNKNOWN index C. Two classes are
    indistinguishable in a bin iff they share a key below C. Exact partition
    refinement, O(C) per site.
    """
    return _local_allele_keys_kernel(
        np.ascontiguousarray(named_alleles, dtype=np.int8),
        np.ascontiguousarray(bins.starts, dtype=np.int64),
        np.ascontiguousarray(bins.stops, dtype=np.int64),
    )


def multi_member_local_states(local_keys: np.ndarray) -> np.ndarray:
    """bool[B, S]: the state's local allele class pools at least two HMM classes in the bin."""
    n_bins, n_states = local_keys.shape
    n_classes = n_states - 1
    rows = np.broadcast_to(np.arange(n_bins)[:, None], (n_bins, n_classes))
    pooled = local_keys[:, :n_classes] < n_classes
    sizes = np.zeros((n_bins, n_states), dtype=np.int64)
    np.add.at(sizes, (rows[pooled], local_keys[:, :n_classes][pooled]), 1)
    result = np.zeros((n_bins, n_states), dtype=np.bool_)
    result[:, :n_classes] = pooled & (
        np.take_along_axis(sizes, np.minimum(local_keys[:, :n_classes], n_classes).astype(np.intp), axis=1) >= 2
    )
    return result
