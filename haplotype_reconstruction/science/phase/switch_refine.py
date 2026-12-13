"""Post-solve topological parent-uncertainty propagation, site-level switch-zone HMM, and interior departure calibration.

Purely downstream inside family_phase (after both LabelModel solves converge; zero upstream feedback):
  1. Per-contig interior departure calibration (``interior_release_epsilon``): filters painting's already-saved
     reference cells to interior bins at least ``INTERIOR_SWITCH_DISTANCE`` bins from every unordered MAP pair switch
     edge in either solve, deterministically strided to at most ``CAL_REF_MAX_CELLS`` cells, and solves the 1-D
     strictly concave common-rate likelihood at painting's saved allele-misread rate.
  2. Topological bin-level parent-uncertainty propagation (B1, ``contract_bin_b1``): propagates each parent's
     exact homologue label marginals into its linked children in exact O(B * S^2) per sample without
     materialising [N, B, S, S].
  3. Sparse site-level switch-zone HMM (exact cap-free O(W * n0 * n1 * G) factorized LOSO forward-backward +
     topological site propagation, ``refine_sample_posteriors``): localises recombination breakpoints within switch
     and high-TV bins over all ordered state pairs using destination-law free-slot transitions (at painting's
     ``copy_switch_rate``), continuous-time non-copy failure transitions, Haldane meiosis transitions (on linked copy
     tracks), read-sharing tempering ``max(bin_de, de_read_sharing)``, soft parent marginal emissions with sparse
     FR10 read-yield likelihoods, exact descendant subtree emissions and gauge coupling when ``G == 2``, and exact
     ``slot_init`` left boundaries, propagating parent site-level marginals down topological generation waves.

Every reduction is strictly symmetric under 0/1 (REF/ALT) allele exchange and independent of worker thread count.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numba import prange, types
from scipy.optimize import brentq

from ...core.errors import InvariantError
from ...core.kernels import bounded_team, kernel
from ..shared.cohort import dosage_window
from ..shared.observation import misread_ordered, misread_unordered
from ..shared.parameters import YIELD_DIFF_TOLERANCE
from ..shared.recombination import haldane_fraction
from ..shared.yield_loss import (
    _DENOM_FLOOR,
    _INV_TOL,
    _PROB_FLOOR,
    PhaseYieldContext,
    betabinom_log_pq,
    library_allele_balance,
)
from .kernels import slot_init
from .parameters import (
    CAL_REF_MAX_CELLS,
    CAL_REF_MIN_CELLS,
    CAL_REF_RATE_FLOOR,
    CAL_REF_RATE_LIMIT,
    IMPOSSIBLE_LOG_WEIGHT,
    INTERIOR_MARGIN_MAX_SITES,
    INTERIOR_MARGIN_MIN_SITES,
    INTERIOR_MARGIN_MORGANS,
    INTERIOR_SWITCH_DISTANCE,
    LABEL_SWITCH_MINIMUM,
    MEIOSIS_SWITCH_MINIMUM,
    NOT_COPY_TRANSITION_MINIMUM,
    SWITCH_ZONE_PAD_BINS,
    SWITCH_ZONE_PAD_MAX_SITES,
    SWITCH_ZONE_PAD_MIN_SITES,
    SWITCH_ZONE_PAD_MORGANS,
    SWITCH_ZONE_READ_CUTOFF_MULTIPLIER,
    SWITCH_ZONE_TV_THRESHOLD,
)

NEG = IMPOSSIBLE_LOG_WEIGHT
_NEG_GUARD = -1e290
_LOG_HALF = math.log(0.5)
_ONE_MINUS_EPS = float(np.nextafter(1.0, 0.0))
# Linear-space factorized forward-backward safety floors and checkpoint stride.
# Whenever every 2-slot transition entry exceeds _LINEAR_TAU_FLOOR (1e-80), any state that underflows below
# 1e-324 (~exp(-745)) is strictly dominated by a 1-step transition from the peak state by >550 nats (>1e238x).
# If any edge falls below _LINEAR_TAU_FLOOR or any normalizer falls below _LINEAR_Z_FLOOR / non-finite, the
# kernel transparently dispatches to the exact O(W * n0 * n1) log-space fallback.
_LINEAR_TAU_FLOOR = 1e-80
_LINEAR_Z_FLOOR = 1e-250
_CHECKPOINT_STRIDE = 128

_F = types.float64
_I = types.int64
_B = types.boolean
_I8 = types.int8
_F1 = types.Array(_F, 1, "C", False, aligned=True)
_F2 = types.Array(_F, 2, "C", False, aligned=True)
_F2_RO = types.Array(_F, 2, "C", True, aligned=True)
_F3 = types.Array(_F, 3, "C", False, aligned=True)
_F4 = types.Array(_F, 4, "C", False, aligned=True)
_F32_2 = types.Array(types.float32, 2, "C", False, aligned=True)
_I1 = types.Array(_I, 1, "C", False, aligned=True)
_I1_RO = types.Array(_I, 1, "C", True, aligned=True)
_I32_1_RO = types.Array(types.int32, 1, "C", True, aligned=True)
_I32_2_RO = types.Array(types.int32, 2, "C", True, aligned=True)
_I2 = types.Array(_I, 2, "C", False, aligned=True)
_I8_2 = types.Array(_I8, 2, "C", False, aligned=True)
_B2 = types.Array(_B, 2, "C", False, aligned=True)

_EMPTY_F2 = np.empty((0, 0), dtype=np.float64)
_EMPTY_F2.setflags(write=False)
_EMPTY_F2_W = np.empty((0, 0), dtype=np.float64)
_EMPTY_F3_W = np.empty((0, 0, 0), dtype=np.float64)
_EMPTY_F4_W = np.empty((0, 0, 0, 0), dtype=np.float64)
_EMPTY_I1_W = np.empty(0, dtype=np.int64)
_EMPTY_I2 = np.empty((0, 0), dtype=np.int64)
_EMPTY_I32_RO = np.empty(0, dtype=np.int32)
_EMPTY_I32_RO.setflags(write=False)
_EMPTY_I32_2_RO = np.empty((0, 2), dtype=np.int32)
_EMPTY_I32_2_RO.setflags(write=False)

_OVERLOADS = {
    "_count_interior_cells": ((_I1_RO, _I32_1_RO, _I, _I1, _B2),),
    "_gather_strided_interior_cells": ((_F2_RO, _I1_RO, _I32_1_RO, _I, _I1, _B2, _I, _I1),),
    "_interior_epsilon_score": ((_F2, _I1, _F, _F),),
    "contract_bin_b1": tuple(
        (
            _F3,
            _I,
            _I,
            types.Array(_F, 2, "C", readonly=ro0, aligned=True),
            types.Array(_F, 2, "C", readonly=ro0, aligned=True),
            types.Array(_F, 2, "C", readonly=ro1, aligned=True),
            types.Array(_F, 2, "C", readonly=ro1, aligned=True),
            _I,
        )
        for ro0 in (False, True)
        for ro1 in (False, True)
    ),
    "_unlinked_parent_bin_marginals": ((_F4, _F4),),
    "contract_site_zone_bin_const": tuple(
        (
            _F3,
            _I,
            _F2,
            _I,
            _I,
            types.Array(_F, 2, "C", readonly=ro0, aligned=True),
            types.Array(_F, 2, "C", readonly=ro0, aligned=True),
            _B,
            types.Array(_F, 2, "C", readonly=ro1, aligned=True),
            types.Array(_F, 2, "C", readonly=ro1, aligned=True),
            _B,
            _I,
            _I,
        )
        for ro0 in (False, True)
        for ro1 in (False, True)
    ),
    "contract_site_zone_meiosis": tuple(
        (
            _F3,
            _I,
            _F3,
            _I,
            _I,
            types.Array(_F, 2, "C", readonly=ro0, aligned=True),
            types.Array(_F, 2, "C", readonly=ro0, aligned=True),
            _B,
            types.Array(_F, 2, "C", readonly=ro1, aligned=True),
            types.Array(_F, 2, "C", readonly=ro1, aligned=True),
            _B,
            _I,
        )
        for ro0 in (False, True)
        for ro1 in (False, True)
    ),
    "_is_flat_gl": ((_F, _F, _F),),
    "read_sharing_temper": ((_I1, _F32_2, _F, _F),),
    "_log_label_pair_message": ((_F2, _I1, _I1, _I),),
    "_lse2": ((_F, _F),),
    "_failure_edge_params": ((_F, _F, _F),),
    "_step_log_fwd_2d": ((_F2, _I, _I, _F, _F, _F, _F, _F, _F1),),
    "_step_log_bwd_2d": ((_F2, _I, _I, _F, _F, _F, _F, _F, _F1),),
    "_step_lin_fwd_2d": ((_F2, _F2, _F2, _F1, _F1, _I, _I, _F, _F, _F, _F, _F1),),
    "_step_lin_bwd_2d": ((_F2, _F2, _F2, _F1, _F1, _I, _I, _F, _F, _F, _F, _F1),),
    "_boundary_step_log_dense": (
        (_F2, _I, _I, _F, _F, _F, _F, _F1, _B, types.Omitted(-1.0)),
        (_F2, _I, _I, _F, _F, _F, _F, _F1, _B, _F),
    ),
    "_site_pair_ratio": ((_I8, _I8, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F),),
    "_site_em_tile_inplace": (
        (
            _F2, _F2, _F1, _F1, _I, _I, _I,
            _F2, _F2, _F2, _F2,
            _I8_2, _F2, _I2, _F2, _F32_2, _F2, _F1, _F, _F, _F, _F1,
            _I32_1_RO, _F2_RO, _I32_2_RO, _F, _F, _F, _F, _F, _F,
        ),
    ),
    "_site_zone_fb_log_dense": (
        (_F3, _F2, _F2, _F1, _F1, _I, _I, _F, _F, _F1, types.Omitted(None)),
        (_F3, _F2, _F2, _F1, _F1, _I, _I, _F, _F, _F1, types.none),
        (_F3, _F2, _F2, _F1, _F1, _I, _I, _F, _F, _F1, _F1),
    ),
    "_site_zone_fb_dense": (
        (_F3, _F2, _F2, _F1, _F1, _I, _I, _F, _F, _F1, types.Omitted(None)),
        (_F3, _F2, _F2, _F1, _F1, _I, _I, _F, _F, _F1, types.none),
        (_F3, _F2, _F2, _F1, _F1, _I, _I, _F, _F, _F1, _F1),
    ),
    "_site_zone_fb_gauge_onthefly_log": (
        (
            _I, _I, _F2, _F2, _F2, _F2,
            _I8_2, _F2, _I2, _F2, _F32_2, _F2, _F1, _F, _F,
            _F3, _F3, _F1, _F1, _F1, _F, _F, _F1,
            _F4, _I1, _F3,
            _I32_1_RO, _F2_RO, _I32_2_RO, _F, _F, _F, _F, _F, _F,
        ),
    ),
    "_site_zone_fb_gauge_onthefly": (
        (
            _I, _I, _F2, _F2, _F2, _F2,
            _I8_2, _F2, _I2, _F2, _F32_2, _F2, _F1, _F, _F,
            _F3, _F3, _F1, _F1, _F1, _F, _F, _F1,
            _F4, _I1, _F3,
            _I32_1_RO, _F2_RO, _I32_2_RO, _F, _F, _F, _F, _F, _F,
        ),
    ),
}


@dataclass(frozen=True)
class CalibrationReference:
    """Painting's saved per-contig held-out calibration reference tape (coefficients, offsets, markers)."""

    coefficients: np.ndarray
    offsets: np.ndarray
    markers: np.ndarray


@dataclass(frozen=True)
class ParentHomologues:
    """Compact parent state retained across topological waves only for samples with children: O(B * S) plus ~1% zones."""

    bin_hom0: np.ndarray
    bin_hom1: np.ndarray
    site_hom: dict[int, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class SwitchRefineContext:
    """Per-sample inputs for post-solve parent propagation and sparse site-level switch-zone refinement."""

    site_pos: np.ndarray
    site_cum_morgans: np.ndarray
    bin_distance_morgans: np.ndarray
    protected: tuple[tuple[int, int], ...]
    bin_first: np.ndarray
    bin_last: np.ndarray
    bin_de: np.ndarray
    carry_bp: float | None
    parent_states: tuple[ParentHomologues | None, ParentHomologues | None]
    return_parent_state: bool = False
    bin_centers: np.ndarray | None = None
    copy_switch_rate: float | None = None


def extract_carry_bp(read_setup: Mapping[str, Any] | None, n_samples: int) -> np.ndarray | None:
    """Extract per-sample exponential read carry_bp float64[N] from painting's fitted read_setup.

    Returns None when ``read_setup`` is absent (read-state disabled or synthetic unit test), so the switch-zone
    HMM falls back conservatively to painting's bin design effect. When ``read_setup`` is present and a library is
    memoryless (``carry_bp is None``), records 0.0 (no read sharing, Kish DE = 1.0).
    """
    if not read_setup:
        return None
    n_samples = int(n_samples)
    out = np.zeros(n_samples, dtype=np.float64)
    if n_samples == 0:
        return out
    lib = np.asarray(read_setup.get("library", np.zeros(n_samples, dtype=np.int64)), dtype=np.int64)
    survivals = read_setup.get("survivals")
    base_surv = read_setup.get("survival")
    base_carry = float(base_surv.get("carry_bp") or 0.0) if isinstance(base_surv, Mapping) else 0.0
    for n in range(n_samples):
        li = int(lib[n]) if n < len(lib) else 0
        s_rec = survivals[li] if survivals is not None and 0 <= li < len(survivals) else None
        if isinstance(s_rec, Mapping):
            val = s_rec.get("carry_bp")
            out[n] = 0.0 if val is None else float(val)
        else:
            out[n] = base_carry
    return out


def topological_waves(par: np.ndarray) -> list[list[int]]:
    """Partition sample indices 0..N-1 into independent topological generation waves W_0, W_1, ....

    wave(n) = 0 if sample n has no linked parents, else 1 + max_{linked parent p} wave(p). Within each wave,
    samples are independent and ordered ascending by canonical sample index. Raises ``InvariantError`` if the
    parent graph contains a directed cycle.
    """
    n_samples = len(par)
    if n_samples == 0:
        return []
    depth = np.zeros(n_samples, dtype=np.int64)
    changed = True
    passes = 0
    while changed:
        passes += 1
        if passes > n_samples:
            raise InvariantError("pedigree parent graph contains a directed cycle")
        changed = False
        for n in range(n_samples):
            d = 0
            for k in range(2):
                p = int(par[n, k])
                if p >= 0 and depth[p] + 1 > d:
                    d = int(depth[p]) + 1
            if d > depth[n]:
                depth[n] = d
                changed = True
    waves: dict[int, list[int]] = {}
    for n in range(n_samples):
        waves.setdefault(int(depth[n]), []).append(n)
    return [waves[k] for k in sorted(waves)]


def component_site_morgans(
    site_pos: np.ndarray,
    bin_centers: np.ndarray,
    bin_distance_morgans: np.ndarray,
) -> np.ndarray:
    """Cumulative genetic coordinate (Morgans) at each released site via piecewise-linear interpolation of bin centres.

    Exact on uniform maps and honours local genetic-map rates on non-uniform maps.
    """
    m = len(site_pos)
    if m == 0 or len(bin_centers) <= 1 or len(bin_distance_morgans) == 0:
        return np.zeros(m, dtype=np.float64)
    centers = np.asarray(bin_centers, dtype=np.float64)
    dm = np.asarray(bin_distance_morgans, dtype=np.float64)
    cum = np.empty(len(centers), dtype=np.float64)
    cum[0] = 0.0
    np.cumsum(dm, out=cum[1:])
    pos_f = np.asarray(site_pos, dtype=np.float64)
    out = np.interp(pos_f, centers, cum)
    dbp_left = centers[1] - centers[0]
    if dbp_left > 0.0:
        left_rate = dm[0] / dbp_left
        left_mask = pos_f < centers[0]
        if left_mask.any():
            out[left_mask] = (pos_f[left_mask] - centers[0]) * left_rate
    dbp_right = centers[-1] - centers[-2]
    if dbp_right > 0.0:
        right_rate = dm[-1] / dbp_right
        right_mask = pos_f > centers[-1]
        if right_mask.any():
            out[right_mask] = cum[-1] + (pos_f[right_mask] - centers[-1]) * right_rate
    return np.ascontiguousarray(out, dtype=np.float64)


def padded_switch_zone(
    sw_edges: np.ndarray,
    n_bins: int,
    bin_distance_morgans: np.ndarray | None,
    bin_site_counts: np.ndarray | None,
    *,
    min_bins: int = SWITCH_ZONE_PAD_BINS,
    min_morgans: float = SWITCH_ZONE_PAD_MORGANS,
    min_sites: int = SWITCH_ZONE_PAD_MIN_SITES,
    max_sites: int = SWITCH_ZONE_PAD_MAX_SITES,
) -> np.ndarray:
    """bool[B]: symmetric padded zone around each switch edge e (between bins e - 1 and e).

    Each flank starts with ``min_bins`` bins (``l .. e - 1`` on the left, ``e .. r`` on the right) and expands
    outward until both ``span_m >= min_morgans`` and ``sites >= min_sites`` are met, stopping once
    ``sites >= max_sites`` so Delta M = 0 coldspots cannot expand past a bounded site cap. Genetic distance is
    accumulated outward from the edge midpoint ``0.5 * dm[e - 1]`` for exact chromosome-mirror symmetry.
    """
    in_zone = np.zeros(n_bins, dtype=np.bool_)
    if len(sw_edges) == 0 or n_bins <= 0 or min_bins <= 0:
        return in_zone
    use_geom = (
        bin_distance_morgans is not None
        and bin_site_counts is not None
        and len(bin_distance_morgans) == max(0, n_bins - 1)
        and len(bin_site_counts) == n_bins
    )
    dm = np.asarray(bin_distance_morgans, dtype=np.float64) if use_geom else None
    counts = np.asarray(bin_site_counts, dtype=np.int64) if use_geom else None
    # Cushion above float64 interval-subtraction ULP drift at 500-1000 cM (~2e-15 M/edge) and far below 0.05 cM.
    m_target = max(0.0, float(min_morgans) - max(1e-11, float(min_morgans) * 1e-9))
    for e_raw in sw_edges:
        e = int(e_raw)
        if not use_geom:
            in_zone[max(0, e - min_bins) : min(n_bins, e + min_bins)] = True
            continue
        # Left flank: bins l .. e - 1
        if 0 < e <= n_bins:
            l = max(0, e - min_bins)
            span_m = 0.5 * float(dm[e - 1]) if e < n_bins else 0.0
            for k in range(e - 2, l - 1, -1):
                span_m += float(dm[k])
            sites = 0
            for k in range(e - 1, l - 1, -1):
                sites += int(counts[k])
            while l > 0:
                if span_m >= m_target and sites >= min_sites:
                    break
                if sites >= max_sites:
                    break
                l -= 1
                span_m += float(dm[l])
                sites += int(counts[l])
            in_zone[l:e] = True
        # Right flank: bins e .. r
        if 0 <= e < n_bins:
            r = min(n_bins - 1, e + min_bins - 1)
            span_m = 0.5 * float(dm[e - 1]) if e > 0 else 0.0
            for k in range(e, r):
                span_m += float(dm[k])
            sites = 0
            for k in range(e, r + 1):
                sites += int(counts[k])
            while r + 1 < n_bins:
                if span_m >= m_target and sites >= min_sites:
                    break
                if sites >= max_sites:
                    break
                r += 1
                span_m += float(dm[r - 1])
                sites += int(counts[r])
            in_zone[e : r + 1] = True
    return in_zone


def interior_bin_mask(
    x_default: np.ndarray,
    x_mirror: np.ndarray,
    min_distance: int = INTERIOR_SWITCH_DISTANCE,
    *,
    bin_distance_morgans: np.ndarray | None = None,
    bin_site_counts: np.ndarray | None = None,
    min_morgans: float = INTERIOR_MARGIN_MORGANS,
    min_sites: int = INTERIOR_MARGIN_MIN_SITES,
    max_sites: int = INTERIOR_MARGIN_MAX_SITES,
) -> np.ndarray:
    """bool[N, B]: True at bins safely interior to every unordered MAP pair switch edge in either solve.

    When ``bin_distance_morgans`` and ``bin_site_counts`` are supplied (H14), excludes a symmetric flank around
    each switch edge covering at least ``min_distance`` bins AND (``min_morgans`` Morgans AND ``min_sites`` sites),
    capped at ``max_sites`` per flank on Delta M = 0 coldspots. Without bin geometry (unit-test fallback), excludes
    ``min_distance`` bins on each side. Strictly symmetric in both solves, under chromosome reversal, and under 0/1
    allele swap.
    """
    n_samples, _, n_bins = x_default.shape
    interior = np.ones((n_samples, n_bins), dtype=np.bool_)
    if n_bins <= 1 or min_distance <= 0:
        return interior
    sw_edge = np.zeros((n_samples, n_bins - 1), dtype=np.bool_)
    for track in (x_default, x_mirror):
        u0 = np.minimum(track[:, 0], track[:, 1])
        u1 = np.maximum(track[:, 0], track[:, 1])
        sw_edge |= (u0[:, 1:] != u0[:, :-1]) | (u1[:, 1:] != u1[:, :-1])
    if bin_distance_morgans is not None and bin_site_counts is not None:
        for n in range(n_samples):
            edges = np.flatnonzero(sw_edge[n]) + 1
            if len(edges) == 0:
                continue
            excl = padded_switch_zone(
                edges,
                n_bins,
                bin_distance_morgans,
                bin_site_counts,
                min_bins=min_distance,
                min_morgans=min_morgans,
                min_sites=min_sites,
                max_sites=max_sites,
            )
            interior[n] &= ~excl
        return np.ascontiguousarray(interior, dtype=np.bool_)
    for offset in range(1 - min_distance, min_distance + 1):
        if offset < 0:
            k = -offset
            if k < n_bins - 1:
                interior[:, : n_bins - 1 - k] &= ~sw_edge[:, k:]
        elif offset == 0:
            interior[:, : n_bins - 1] &= ~sw_edge
        else:
            k = offset
            if k < n_bins:
                interior[:, k:] &= ~sw_edge[:, : n_bins - k]
    return np.ascontiguousarray(interior, dtype=np.bool_)


@kernel(overloads=_OVERLOADS["_count_interior_cells"], parallel=True, cache=True, nogil=True)
def _count_interior_cells(offsets, markers, abs_lo, obs_bins, interior):
    """Per-sample count of cal_ref cells landing on interior (sw >= 2) bins of this component."""
    n_samples = len(offsets) - 1
    span = len(obs_bins)
    counts = np.zeros(n_samples, dtype=np.int64)
    for n in prange(n_samples):
        c = 0
        for i in range(offsets[n], offsets[n + 1]):
            rel = int(markers[i]) - abs_lo
            if 0 <= rel < span:
                b = obs_bins[rel]
                if b >= 0 and interior[n, b]:
                    c += 1
        counts[n] = c
    return counts


@kernel(overloads=_OVERLOADS["_gather_strided_interior_cells"], parallel=True, cache=True, nogil=True)
def _gather_strided_interior_cells(coefficients, offsets, markers, abs_lo, obs_bins, interior, step, new_offsets):
    """Gather every ``step``-th interior cell per sample with sample-staggered phase ``(seen + n) % step == 0``.

    Staggering the starting residue by sample index ``n`` keeps the subset strictly deterministic, thread-invariant,
    and 0/1-swap invariant while distributing sampling evenly across all genomic sites rather than aliasing every
    sample onto the same 1/step subset of sites.
    """
    n_samples = len(offsets) - 1
    span = len(obs_bins)
    out = np.empty((new_offsets[n_samples], 4), dtype=np.float64)
    for n in prange(n_samples):
        dst = new_offsets[n]
        seen = 0
        for i in range(offsets[n], offsets[n + 1]):
            rel = int(markers[i]) - abs_lo
            if 0 <= rel < span:
                b = obs_bins[rel]
                if b >= 0 and interior[n, b]:
                    if (seen + n) % step == 0:
                        out[dst, 0] = coefficients[i, 0]
                        out[dst, 1] = coefficients[i, 1]
                        out[dst, 2] = coefficients[i, 2]
                        out[dst, 3] = coefficients[i, 3]
                        dst += 1
                    seen += 1
    return out


@kernel(overloads=_OVERLOADS["_interior_epsilon_score"], parallel=True, cache=True, nogil=True)
def _interior_epsilon_score(coefficients, offsets, d, eps):
    """Per-sample derivative of negative log likelihood w.r.t. common eps at fixed allele_misread d."""
    n_samples = len(offsets) - 1
    rows = np.empty(n_samples, dtype=np.float64)
    keep = 1.0 - eps
    for n in prange(n_samples):
        score = 0.0
        for i in range(offsets[n], offsets[n + 1]):
            a0 = coefficients[i, 0]
            a1 = coefficients[i, 1]
            a2 = coefficients[i, 2]
            bg = coefficients[i, 3]
            a = a0 + d * (a1 + d * a2)
            q = keep * a + eps * bg
            if q > 0.0:
                score -= (bg - a) / q
        rows[n] = score
    return rows


def _readonly_contiguous(arr: np.ndarray, dtype) -> np.ndarray:
    """Zero-copy read-only view of a C-contiguous ndarray so Numba dispatches one readonly=True overload."""
    out = np.ascontiguousarray(arr, dtype=dtype).view()
    out.setflags(write=False)
    return out


def interior_release_epsilon(
    cal_ref: CalibrationReference | None,
    abs_lo: int,
    obs_bins: np.ndarray,
    interior: np.ndarray,
    allele_misread: float,
    saved_epsilon: float,
    *,
    max_cells: int = CAL_REF_MAX_CELLS,
    min_cells: int = CAL_REF_MIN_CELLS,
) -> float:
    """Fit 1-D strictly concave common outlier rate on strided interior cal_ref cells; return min(saved, eps_int).

    Falls back cleanly to ``saved_epsilon`` when ``cal_ref`` is absent, ``saved_epsilon`` is already at the floor,
    or fewer than ``min_cells`` interior cells exist. Strictly deterministic and 0/1-swap invariant.
    """
    saved = float(saved_epsilon)
    if cal_ref is None or saved <= CAL_REF_RATE_FLOOR or len(obs_bins) == 0 or interior.size == 0:
        return saved
    offsets = _readonly_contiguous(cal_ref.offsets, np.int64)
    n_samples = len(offsets) - 1
    if n_samples != interior.shape[0] or n_samples == 0:
        return saved
    markers = _readonly_contiguous(cal_ref.markers, np.int32)
    coefficients = _readonly_contiguous(cal_ref.coefficients, np.float64)
    obs_bins_w = np.require(obs_bins, dtype=np.int64, requirements=("C", "W"))
    interior_w = np.require(interior, dtype=np.bool_, requirements=("C", "W"))

    with bounded_team(n_samples):
        raw_counts = _count_interior_cells(offsets, markers, int(abs_lo), obs_bins_w, interior_w)
    total_int = int(raw_counts.sum())
    if total_int < int(min_cells):
        return saved

    step = max(1, (total_int + int(max_cells) - 1) // int(max_cells))
    first = (-np.arange(n_samples, dtype=np.int64)) % step
    kept = np.where(raw_counts > first, (raw_counts - first + step - 1) // step, 0).astype(np.int64)
    new_offsets = np.empty(n_samples + 1, dtype=np.int64)
    new_offsets[0] = 0
    np.cumsum(kept, out=new_offsets[1:])
    if int(new_offsets[n_samples]) < int(min_cells):
        return saved

    with bounded_team(n_samples):
        new_coeffs = _gather_strided_interior_cells(
            coefficients, offsets, markers, int(abs_lo), obs_bins_w, interior_w, int(step), new_offsets
        )

    d = float(allele_misread)

    def slope(eps: float) -> float:
        with bounded_team(n_samples):
            rows = _interior_epsilon_score(new_coeffs, new_offsets, d, float(eps))
        return float(rows.sum())

    if slope(CAL_REF_RATE_FLOOR) >= 0.0:
        eps_int = CAL_REF_RATE_FLOOR
    elif slope(CAL_REF_RATE_LIMIT) <= 0.0:
        eps_int = CAL_REF_RATE_LIMIT
    else:
        eps_int = float(brentq(slope, CAL_REF_RATE_FLOOR, CAL_REF_RATE_LIMIT, xtol=CAL_REF_RATE_FLOOR))
    return min(saved, eps_int)


@kernel(overloads=_OVERLOADS["contract_bin_b1"], cache=True, nogil=True)
def contract_bin_b1(post, kind0, kind1, p0_hom0, p0_hom1, p1_hom0, p1_hom1, S):
    """Exact O(B * S^2) sparse contraction of post[B, n0, n1] with parent homologue marginals -> float64[B, S, S].

    Exploits Q_k[b, 2 + s, s] = 1 (identity on non-copy/free states) and Q_k[b, 0..1, :] = parent homologue marginals:
    four exact additive cases (free, free), (copy, free), (free, copy), (copy, copy) with zero Q allocations.
    """
    B = post.shape[0]
    out = np.zeros((B, S, S), dtype=np.float64)
    off0 = 2 if kind0 == 1 else 0
    off1 = 2 if kind1 == 1 else 0
    for b in range(B):
        # Case 1: (free/non-copy, free/non-copy)
        for l0 in range(S):
            i = off0 + l0
            for l1 in range(S):
                out[b, l0, l1] = post[b, i, off1 + l1]
        # Case 2: (copy, free/non-copy)
        if kind0 == 1:
            for l0 in range(S):
                h0 = p0_hom0[b, l0]
                h1 = p0_hom1[b, l0]
                if h0 != 0.0 or h1 != 0.0:
                    for l1 in range(S):
                        j = off1 + l1
                        out[b, l0, l1] += post[b, 0, j] * h0 + post[b, 1, j] * h1
        # Case 3: (free/non-copy, copy)
        if kind1 == 1:
            for l0 in range(S):
                i = off0 + l0
                p0 = post[b, i, 0]
                p1 = post[b, i, 1]
                if p0 != 0.0 or p1 != 0.0:
                    for l1 in range(S):
                        out[b, l0, l1] += p0 * p1_hom0[b, l1] + p1 * p1_hom1[b, l1]
        # Case 4: (copy, copy)
        if kind0 == 1 and kind1 == 1:
            c00 = post[b, 0, 0]
            c01 = post[b, 0, 1]
            c10 = post[b, 1, 0]
            c11 = post[b, 1, 1]
            for l0 in range(S):
                a0 = p0_hom0[b, l0]
                a1 = p0_hom1[b, l0]
                w0 = c00 * a0 + c10 * a1
                w1 = c01 * a0 + c11 * a1
                if w0 != 0.0 or w1 != 0.0:
                    for l1 in range(S):
                        out[b, l0, l1] += w0 * p1_hom0[b, l1] + w1 * p1_hom1[b, l1]
    return out


@kernel(overloads=_OVERLOADS["_unlinked_parent_bin_marginals"], cache=True, nogil=True)
def _unlinked_parent_bin_marginals(alpha, beta):
    """Exact child-frame homologue marginals (hom0[B, S], hom1[B, S]) for an unlinked parent from alpha, beta [B, S, S, G].

    In the child coordinate frame, Q[b, u, v] = P(u, v, g=0) + P(v, u, g=1) (or P(u, v, g=0) when G == 1),
    giving hom0[b, u] = sum_v Q[b, u, v] and hom1[b, v] = sum_u Q[b, u, v] with O(B * S) memory.
    """
    B, S, _, G = alpha.shape
    hom0 = np.zeros((B, S), dtype=np.float64)
    hom1 = np.zeros((B, S), dtype=np.float64)
    for b in range(B):
        top = NEG
        for u in range(S):
            for v in range(S):
                for g in range(G):
                    a = alpha[b, u, v, g]
                    bt = beta[b, u, v, g]
                    if a > _NEG_GUARD and bt > _NEG_GUARD:
                        val = a + bt
                        if val > top:
                            top = val
        if top <= _NEG_GUARD:
            continue
        z = 0.0
        for u in range(S):
            for v in range(S):
                a0 = alpha[b, u, v, 0]
                b0 = beta[b, u, v, 0]
                if a0 > _NEG_GUARD and b0 > _NEG_GUARD:
                    d0 = (a0 + b0) - top
                    if d0 > -745.0:
                        w0 = math.exp(d0)
                        hom0[b, u] += w0
                        hom1[b, v] += w0
                        z += w0
                if G == 2:
                    a1 = alpha[b, u, v, 1]
                    b1 = beta[b, u, v, 1]
                    if a1 > _NEG_GUARD and b1 > _NEG_GUARD:
                        d1 = (a1 + b1) - top
                        if d1 > -745.0:
                            w1 = math.exp(d1)
                            hom0[b, v] += w1
                            hom1[b, u] += w1
                            z += w1
        if z > 0.0:
            inv_z = 1.0 / z
            for s in range(S):
                hom0[b, s] *= inv_z
                hom1[b, s] *= inv_z
    return hom0, hom1


@kernel(overloads=_OVERLOADS["contract_site_zone_bin_const"], cache=True, nogil=True)
def contract_site_zone_bin_const(
    z_gp, out_offset, post_b, kind0, kind1, p0_h0, p0_h1, p0_is_site, p1_h0, p1_h1, p1_is_site, wb, S
):
    """Exact O(wb * S^2) contraction of constant bin-level meiosis posterior post_b[n0, n1] with site-level parent Q."""
    off0 = 2 if kind0 == 1 else 0
    off1 = 2 if kind1 == 1 else 0
    c00 = post_b[0, 0] if (kind0 == 1 and kind1 == 1) else 0.0
    c01 = post_b[0, 1] if (kind0 == 1 and kind1 == 1) else 0.0
    c10 = post_b[1, 0] if (kind0 == 1 and kind1 == 1) else 0.0
    c11 = post_b[1, 1] if (kind0 == 1 and kind1 == 1) else 0.0
    for i in range(wb):
        dst = out_offset + i
        r0 = i if p0_is_site else 0
        r1 = i if p1_is_site else 0
        # Case 1: (free, free)
        for l0 in range(S):
            s0 = off0 + l0
            for l1 in range(S):
                z_gp[dst, l0, l1] = post_b[s0, off1 + l1]
        # Case 2: (copy, free)
        if kind0 == 1:
            for l0 in range(S):
                h0 = p0_h0[r0, l0]
                h1 = p0_h1[r0, l0]
                if h0 != 0.0 or h1 != 0.0:
                    for l1 in range(S):
                        j = off1 + l1
                        z_gp[dst, l0, l1] += post_b[0, j] * h0 + post_b[1, j] * h1
        # Case 3: (free, copy)
        if kind1 == 1:
            for l0 in range(S):
                s0 = off0 + l0
                p0 = post_b[s0, 0]
                p1 = post_b[s0, 1]
                if p0 != 0.0 or p1 != 0.0:
                    for l1 in range(S):
                        z_gp[dst, l0, l1] += p0 * p1_h0[r1, l1] + p1 * p1_h1[r1, l1]
        # Case 4: (copy, copy)
        if kind0 == 1 and kind1 == 1:
            for l0 in range(S):
                a0 = p0_h0[r0, l0]
                a1 = p0_h1[r0, l0]
                w0 = c00 * a0 + c10 * a1
                w1 = c01 * a0 + c11 * a1
                if w0 != 0.0 or w1 != 0.0:
                    for l1 in range(S):
                        z_gp[dst, l0, l1] += w0 * p1_h0[r1, l1] + w1 * p1_h1[r1, l1]


@kernel(overloads=_OVERLOADS["contract_site_zone_meiosis"], cache=True, nogil=True)
def contract_site_zone_meiosis(
    z_gp, out_offset, post_w, kind0, kind1, p0_h0, p0_h1, p0_is_site, p1_h0, p1_h1, p1_is_site, S
):
    """Exact O(wb * S^2) contraction of dense site-level posterior post_w[wb, n0, n1] with parent marginals."""
    wb = post_w.shape[0]
    off0 = 2 if kind0 == 1 else 0
    off1 = 2 if kind1 == 1 else 0
    for i in range(wb):
        dst = out_offset + i
        r0 = i if p0_is_site else 0
        r1 = i if p1_is_site else 0
        # Case 1: (free/non-copy, free/non-copy)
        for l0 in range(S):
            s0 = off0 + l0
            for l1 in range(S):
                z_gp[dst, l0, l1] = post_w[i, s0, off1 + l1]
        # Case 2: (copy, free/non-copy)
        if kind0 == 1:
            for l0 in range(S):
                h0 = p0_h0[r0, l0]
                h1 = p0_h1[r0, l0]
                if h0 != 0.0 or h1 != 0.0:
                    for l1 in range(S):
                        j = off1 + l1
                        z_gp[dst, l0, l1] += post_w[i, 0, j] * h0 + post_w[i, 1, j] * h1
        # Case 3: (free/non-copy, copy)
        if kind1 == 1:
            for l0 in range(S):
                s0 = off0 + l0
                p0 = post_w[i, s0, 0]
                p1 = post_w[i, s0, 1]
                if p0 != 0.0 or p1 != 0.0:
                    for l1 in range(S):
                        z_gp[dst, l0, l1] += p0 * p1_h0[r1, l1] + p1 * p1_h1[r1, l1]
        # Case 4: (copy, copy)
        if kind0 == 1 and kind1 == 1:
            c00 = post_w[i, 0, 0]
            c01 = post_w[i, 0, 1]
            c10 = post_w[i, 1, 0]
            c11 = post_w[i, 1, 1]
            for l0 in range(S):
                a0 = p0_h0[r0, l0]
                a1 = p0_h1[r0, l0]
                w0 = c00 * a0 + c10 * a1
                w1 = c01 * a0 + c11 * a1
                if w0 != 0.0 or w1 != 0.0:
                    for l1 in range(S):
                        z_gp[dst, l0, l1] += w0 * p1_h0[r1, l1] + w1 * p1_h1[r1, l1]


@kernel(overloads=_OVERLOADS["_is_flat_gl"], cache=True, inline="always", nogil=True)
def _is_flat_gl(g0, g1, g2):
    """Symmetric relative-spread test for flat/unobserved float32 genotype likelihoods (robust to float32 rounding)."""
    hi = g0 if g0 >= g1 else g1
    if g2 > hi:
        hi = g2
    lo = g0 if g0 <= g1 else g1
    if g2 < lo:
        lo = g2
    return hi <= 0.0 or (hi - lo) <= 1e-6 * hi


@kernel(overloads=_OVERLOADS["read_sharing_temper"], cache=True, nogil=True)
def read_sharing_temper(pos_z, gl_z, carry_bp, cutoff_mult):
    """Local Kish read-sharing design effect float64[W] from exponential survival exp(-d / carry_bp).

    Returns >= 1.0 everywhere; equals 1.0 exactly when carry_bp <= 0.0, non-finite, or markers are widely spaced.
    """
    W = len(pos_z)
    out = np.ones(W, dtype=np.float64)
    if not (carry_bp > 0.0) or not math.isfinite(carry_bp) or W <= 1:
        return out
    obs = np.empty(W, dtype=np.bool_)
    for i in range(W):
        obs[i] = not _is_flat_gl(float(gl_z[i, 0]), float(gl_z[i, 1]), float(gl_z[i, 2]))
    inv_c = 1.0 / carry_bp
    cutoff = cutoff_mult * carry_bp
    for i in range(W):
        if not obs[i]:
            continue
        acc = 1.0
        j = i - 1
        while j >= 0:
            d = float(pos_z[i] - pos_z[j])
            if d > cutoff:
                break
            if obs[j]:
                acc += math.exp(-d * inv_c)
            j -= 1
        j = i + 1
        while j < W:
            d = float(pos_z[j] - pos_z[i])
            if d > cutoff:
                break
            if obs[j]:
                acc += math.exp(-d * inv_c)
            j += 1
        out[i] = acc
    return out


@kernel(overloads=_OVERLOADS["_log_label_pair_message"], cache=True, nogil=True)
def _log_label_pair_message(msg_bin, labs0_b, labs1_b, S):
    """Log-sum-exp projection of a single-gauge block message [n0, n1] onto ordered label pairs [S, S]."""
    n0, n1 = msg_bin.shape
    out = np.full((S, S), NEG, dtype=np.float64)
    for s0 in range(n0):
        l0 = labs0_b[s0]
        for s1 in range(n1):
            l1 = labs1_b[s1]
            v = msg_bin[s0, s1]
            cur = out[l0, l1]
            if v > cur:
                if cur > _NEG_GUARD:
                    out[l0, l1] = v + math.log1p(math.exp(cur - v))
                else:
                    out[l0, l1] = v
            elif v > _NEG_GUARD:
                out[l0, l1] = cur + math.log1p(math.exp(v - cur))
    return out


@kernel(overloads=_OVERLOADS["_lse2"], cache=True, inline="always", nogil=True)
def _lse2(a, b):
    """Exact log(exp(a) + exp(b)) with NEG impossible-weight sentinel."""
    if a >= b:
        if b <= _NEG_GUARD:
            return a
        return a + math.log1p(math.exp(b - a))
    if a <= _NEG_GUARD:
        return b
    return b + math.log1p(math.exp(a - b))


@kernel(overloads=_OVERLOADS["_failure_edge_params"], cache=True, inline="always", nogil=True)
def _failure_edge_params(d_edge, failure_rate, failure_length):
    """Return (alpha_e, beta_e) for the continuous-time non-copy failure chain across d_edge Morgans."""
    lam = failure_rate
    mu = 1.0 / failure_length
    rate_sum = lam + mu
    share = lam / rate_sum
    z = -math.expm1(-rate_sum * d_edge)
    if z < NOT_COPY_TRANSITION_MINIMUM:
        z = NOT_COPY_TRANSITION_MINIMUM
    alpha_e = share * z
    if alpha_e >= _ONE_MINUS_EPS:
        alpha_e = _ONE_MINUS_EPS
    beta_e = (1.0 - share) * z
    if beta_e >= _ONE_MINUS_EPS:
        beta_e = _ONE_MINUS_EPS
    return alpha_e, beta_e


@kernel(overloads=_OVERLOADS["_step_log_fwd_2d"], cache=True, nogil=True)
def _step_log_fwd_2d(src, kind0, kind1, r_meiosis, rho_copy, d_edge, failure_rate, failure_length, ldest):
    """Exact O(n0 * n1) log-space forward transition: dst[t0, t1] = logsumexp_{s0,s1} (src[s0,s1] + log T0 + log T1)."""
    n0, n1 = src.shape
    S = len(ldest)
    tmp = np.full((n0, n1), NEG, dtype=np.float64)
    dst = np.full((n0, n1), NEG, dtype=np.float64)

    mstay = math.log1p(-r_meiosis) if r_meiosis < 1.0 else NEG
    mmove = math.log(r_meiosis) if r_meiosis > 0.0 else NEG
    cstay = math.log1p(-rho_copy) if rho_copy < 1.0 else NEG
    cmove = math.log(rho_copy) if rho_copy > 0.0 else NEG

    ain = NEG
    l_cstay = NEG
    l_cswap = NEG
    l_half_b = NEG
    l_nc_stay = NEG
    l_nc_move = NEG
    if kind0 == 1 or kind1 == 1:
        alpha_e, beta_e = _failure_edge_params(d_edge, failure_rate, failure_length)
        ain = math.log(alpha_e) if alpha_e > 0.0 else NEG
        astay = math.log1p(-alpha_e) if alpha_e > 0.0 else 0.0
        bout = math.log(beta_e) if beta_e > 0.0 else NEG
        bstay = math.log1p(-beta_e) if beta_e > 0.0 else 0.0
        l_cstay = astay + mstay if (astay > _NEG_GUARD and mstay > _NEG_GUARD) else NEG
        l_cswap = astay + mmove if (astay > _NEG_GUARD and mmove > _NEG_GUARD) else NEG
        l_half_b = bout + _LOG_HALF if bout > _NEG_GUARD else NEG
        l_nc_stay = bstay + cstay if (bstay > _NEG_GUARD and cstay > _NEG_GUARD) else NEG
        l_nc_move = bstay + cmove if (bstay > _NEG_GUARD and cmove > _NEG_GUARD) else NEG

    # Pass 1: Axis 0 (s0 -> t0) for each s1
    if kind0 == 0:
        for s1 in range(n1):
            l_all = NEG
            for s0 in range(n0):
                v = src[s0, s1]
                if v > _NEG_GUARD:
                    l_all = _lse2(l_all, v)
            if l_all <= _NEG_GUARD:
                continue
            l_base = l_all + cmove if cmove > _NEG_GUARD else NEG
            for t0 in range(n0):
                sv = src[t0, s1]
                stay_v = sv + cstay if (sv > _NEG_GUARD and cstay > _NEG_GUARD) else NEG
                lt = ldest[t0]
                move_v = l_base + lt if (l_base > _NEG_GUARD and lt > _NEG_GUARD) else NEG
                tmp[t0, s1] = _lse2(stay_v, move_v)
    else:
        for s1 in range(n1):
            a0 = src[0, s1]
            a1 = src[1, s1]
            l_c = _lse2(a0, a1)
            l_f = NEG
            for s0 in range(2, n0):
                v = src[s0, s1]
                if v > _NEG_GUARD:
                    l_f = _lse2(l_f, v)
            if l_c <= _NEG_GUARD and l_f <= _NEG_GUARD:
                continue
            from_f = l_f + l_half_b if (l_f > _NEG_GUARD and l_half_b > _NEG_GUARD) else NEG
            t00 = a0 + l_cstay if (a0 > _NEG_GUARD and l_cstay > _NEG_GUARD) else NEG
            t10 = a1 + l_cswap if (a1 > _NEG_GUARD and l_cswap > _NEG_GUARD) else NEG
            tmp[0, s1] = _lse2(_lse2(t00, t10), from_f)
            t01 = a0 + l_cswap if (a0 > _NEG_GUARD and l_cswap > _NEG_GUARD) else NEG
            t11 = a1 + l_cstay if (a1 > _NEG_GUARD and l_cstay > _NEG_GUARD) else NEG
            tmp[1, s1] = _lse2(_lse2(t01, t11), from_f)
            m_c = ain + l_c if (ain > _NEG_GUARD and l_c > _NEG_GUARD) else NEG
            m_f = l_nc_move + l_f if (l_nc_move > _NEG_GUARD and l_f > _NEG_GUARD) else NEG
            l_m = _lse2(m_c, m_f)
            for l in range(S):
                t0 = 2 + l
                sv = src[t0, s1]
                stay_v = sv + l_nc_stay if (sv > _NEG_GUARD and l_nc_stay > _NEG_GUARD) else NEG
                lt = ldest[l]
                move_v = l_m + lt if (l_m > _NEG_GUARD and lt > _NEG_GUARD) else NEG
                tmp[t0, s1] = _lse2(stay_v, move_v)

    # Pass 2: Axis 1 (s1 -> t1) for each t0
    if kind1 == 0:
        for t0 in range(n0):
            l_all = NEG
            for s1 in range(n1):
                v = tmp[t0, s1]
                if v > _NEG_GUARD:
                    l_all = _lse2(l_all, v)
            if l_all <= _NEG_GUARD:
                continue
            l_base = l_all + cmove if cmove > _NEG_GUARD else NEG
            for t1 in range(n1):
                sv = tmp[t0, t1]
                stay_v = sv + cstay if (sv > _NEG_GUARD and cstay > _NEG_GUARD) else NEG
                lt = ldest[t1]
                move_v = l_base + lt if (l_base > _NEG_GUARD and lt > _NEG_GUARD) else NEG
                dst[t0, t1] = _lse2(stay_v, move_v)
    else:
        for t0 in range(n0):
            a0 = tmp[t0, 0]
            a1 = tmp[t0, 1]
            l_c = _lse2(a0, a1)
            l_f = NEG
            for s1 in range(2, n1):
                v = tmp[t0, s1]
                if v > _NEG_GUARD:
                    l_f = _lse2(l_f, v)
            if l_c <= _NEG_GUARD and l_f <= _NEG_GUARD:
                continue
            from_f = l_f + l_half_b if (l_f > _NEG_GUARD and l_half_b > _NEG_GUARD) else NEG
            t00 = a0 + l_cstay if (a0 > _NEG_GUARD and l_cstay > _NEG_GUARD) else NEG
            t10 = a1 + l_cswap if (a1 > _NEG_GUARD and l_cswap > _NEG_GUARD) else NEG
            dst[t0, 0] = _lse2(_lse2(t00, t10), from_f)
            t01 = a0 + l_cswap if (a0 > _NEG_GUARD and l_cswap > _NEG_GUARD) else NEG
            t11 = a1 + l_cstay if (a1 > _NEG_GUARD and l_cstay > _NEG_GUARD) else NEG
            dst[t0, 1] = _lse2(_lse2(t01, t11), from_f)
            m_c = ain + l_c if (ain > _NEG_GUARD and l_c > _NEG_GUARD) else NEG
            m_f = l_nc_move + l_f if (l_nc_move > _NEG_GUARD and l_f > _NEG_GUARD) else NEG
            l_m = _lse2(m_c, m_f)
            for l in range(S):
                t1 = 2 + l
                sv = tmp[t0, t1]
                stay_v = sv + l_nc_stay if (sv > _NEG_GUARD and l_nc_stay > _NEG_GUARD) else NEG
                lt = ldest[l]
                move_v = l_m + lt if (l_m > _NEG_GUARD and lt > _NEG_GUARD) else NEG
                dst[t0, t1] = _lse2(stay_v, move_v)

    return dst


@kernel(overloads=_OVERLOADS["_step_log_bwd_2d"], cache=True, nogil=True)
def _step_log_bwd_2d(src, kind0, kind1, r_meiosis, rho_copy, d_edge, failure_rate, failure_length, ldest):
    """Exact O(n0 * n1) log-space backward (adjoint) transition: dst[s0,s1] = logsumexp_{t0,t1} (log T0 + log T1 + src[t0,t1])."""
    n0, n1 = src.shape
    S = len(ldest)
    tmp = np.full((n0, n1), NEG, dtype=np.float64)
    dst = np.full((n0, n1), NEG, dtype=np.float64)

    mstay = math.log1p(-r_meiosis) if r_meiosis < 1.0 else NEG
    mmove = math.log(r_meiosis) if r_meiosis > 0.0 else NEG
    cstay = math.log1p(-rho_copy) if rho_copy < 1.0 else NEG
    cmove = math.log(rho_copy) if rho_copy > 0.0 else NEG

    ain = NEG
    l_cstay = NEG
    l_cswap = NEG
    l_half_b = NEG
    l_nc_stay = NEG
    l_nc_move = NEG
    if kind0 == 1 or kind1 == 1:
        alpha_e, beta_e = _failure_edge_params(d_edge, failure_rate, failure_length)
        ain = math.log(alpha_e) if alpha_e > 0.0 else NEG
        astay = math.log1p(-alpha_e) if alpha_e > 0.0 else 0.0
        bout = math.log(beta_e) if beta_e > 0.0 else NEG
        bstay = math.log1p(-beta_e) if beta_e > 0.0 else 0.0
        l_cstay = astay + mstay if (astay > _NEG_GUARD and mstay > _NEG_GUARD) else NEG
        l_cswap = astay + mmove if (astay > _NEG_GUARD and mmove > _NEG_GUARD) else NEG
        l_half_b = bout + _LOG_HALF if bout > _NEG_GUARD else NEG
        l_nc_stay = bstay + cstay if (bstay > _NEG_GUARD and cstay > _NEG_GUARD) else NEG
        l_nc_move = bstay + cmove if (bstay > _NEG_GUARD and cmove > _NEG_GUARD) else NEG

    # Pass 1: Axis 1 adjoint (t1 -> s1) for each t0
    if kind1 == 0:
        for t0 in range(n0):
            l_pi = NEG
            for t1 in range(n1):
                v = src[t0, t1]
                lt = ldest[t1]
                if v > _NEG_GUARD and lt > _NEG_GUARD:
                    l_pi = _lse2(l_pi, lt + v)
            move_v = cmove + l_pi if (cmove > _NEG_GUARD and l_pi > _NEG_GUARD) else NEG
            for s1 in range(n1):
                sv = src[t0, s1]
                stay_v = cstay + sv if (cstay > _NEG_GUARD and sv > _NEG_GUARD) else NEG
                tmp[t0, s1] = _lse2(stay_v, move_v)
    else:
        for t0 in range(n0):
            b0 = src[t0, 0]
            b1 = src[t0, 1]
            l_c = _lse2(b0, b1)
            l_pi = NEG
            for l in range(S):
                v = src[t0, 2 + l]
                lt = ldest[l]
                if v > _NEG_GUARD and lt > _NEG_GUARD:
                    l_pi = _lse2(l_pi, lt + v)
            to_f = ain + l_pi if (ain > _NEG_GUARD and l_pi > _NEG_GUARD) else NEG
            t00 = l_cstay + b0 if (l_cstay > _NEG_GUARD and b0 > _NEG_GUARD) else NEG
            t01 = l_cswap + b1 if (l_cswap > _NEG_GUARD and b1 > _NEG_GUARD) else NEG
            tmp[t0, 0] = _lse2(_lse2(t00, t01), to_f)
            t10 = l_cswap + b0 if (l_cswap > _NEG_GUARD and b0 > _NEG_GUARD) else NEG
            t11 = l_cstay + b1 if (l_cstay > _NEG_GUARD and b1 > _NEG_GUARD) else NEG
            tmp[t0, 1] = _lse2(_lse2(t10, t11), to_f)
            m_c = l_half_b + l_c if (l_half_b > _NEG_GUARD and l_c > _NEG_GUARD) else NEG
            m_f = l_nc_move + l_pi if (l_nc_move > _NEG_GUARD and l_pi > _NEG_GUARD) else NEG
            l_m = _lse2(m_c, m_f)
            for l in range(S):
                s1 = 2 + l
                sv = src[t0, s1]
                stay_v = l_nc_stay + sv if (l_nc_stay > _NEG_GUARD and sv > _NEG_GUARD) else NEG
                tmp[t0, s1] = _lse2(stay_v, l_m)

    # Pass 2: Axis 0 adjoint (t0 -> s0) for each s1
    if kind0 == 0:
        for s1 in range(n1):
            l_pi = NEG
            for t0 in range(n0):
                v = tmp[t0, s1]
                lt = ldest[t0]
                if v > _NEG_GUARD and lt > _NEG_GUARD:
                    l_pi = _lse2(l_pi, lt + v)
            move_v = cmove + l_pi if (cmove > _NEG_GUARD and l_pi > _NEG_GUARD) else NEG
            for s0 in range(n0):
                sv = tmp[s0, s1]
                stay_v = cstay + sv if (cstay > _NEG_GUARD and sv > _NEG_GUARD) else NEG
                dst[s0, s1] = _lse2(stay_v, move_v)
    else:
        for s1 in range(n1):
            b0 = tmp[0, s1]
            b1 = tmp[1, s1]
            l_c = _lse2(b0, b1)
            l_pi = NEG
            for l in range(S):
                v = tmp[2 + l, s1]
                lt = ldest[l]
                if v > _NEG_GUARD and lt > _NEG_GUARD:
                    l_pi = _lse2(l_pi, lt + v)
            to_f = ain + l_pi if (ain > _NEG_GUARD and l_pi > _NEG_GUARD) else NEG
            t00 = l_cstay + b0 if (l_cstay > _NEG_GUARD and b0 > _NEG_GUARD) else NEG
            t01 = l_cswap + b1 if (l_cswap > _NEG_GUARD and b1 > _NEG_GUARD) else NEG
            dst[0, s1] = _lse2(_lse2(t00, t01), to_f)
            t10 = l_cswap + b0 if (l_cswap > _NEG_GUARD and b0 > _NEG_GUARD) else NEG
            t11 = l_cstay + b1 if (l_cstay > _NEG_GUARD and b1 > _NEG_GUARD) else NEG
            dst[1, s1] = _lse2(_lse2(t10, t11), to_f)
            m_c = l_half_b + l_c if (l_half_b > _NEG_GUARD and l_c > _NEG_GUARD) else NEG
            m_f = l_nc_move + l_pi if (l_nc_move > _NEG_GUARD and l_pi > _NEG_GUARD) else NEG
            l_m = _lse2(m_c, m_f)
            for l in range(S):
                s0 = 2 + l
                sv = tmp[s0, s1]
                stay_v = l_nc_stay + sv if (l_nc_stay > _NEG_GUARD and sv > _NEG_GUARD) else NEG
                dst[s0, s1] = _lse2(stay_v, l_m)

    return dst


@kernel(overloads=_OVERLOADS["_boundary_step_log_dense"], cache=True, nogil=True)
def _boundary_step_log_dense(
    raw_log, kind0, kind1, r_meiosis, d_edge, failure_rate, failure_length, ldest, backward, rho_copy=-1.0
):
    """Exact O(n0 * n1) log-space boundary transition step (forward for left boundary, backward for right)."""
    rho_c = r_meiosis if rho_copy < 0.0 else rho_copy
    if not backward:
        return _step_log_fwd_2d(raw_log, kind0, kind1, r_meiosis, rho_c, d_edge, failure_rate, failure_length, ldest)
    return _step_log_bwd_2d(raw_log, kind0, kind1, r_meiosis, rho_c, d_edge, failure_rate, failure_length, ldest)


@kernel(overloads=_OVERLOADS["_step_lin_fwd_2d"], cache=True, nogil=True)
def _step_lin_fwd_2d(src, tmp, dst, col_a, col_b, kind0, kind1, r_meiosis, rho_copy, alpha_e, beta_e, pi):
    """Zero-allocation O(n0 * n1) linear-space forward transition (100% unit-stride inner loops)."""
    n0, n1 = src.shape
    S = len(pi)
    f_stay = 1.0 - rho_copy
    c_stay = (1.0 - alpha_e) * (1.0 - r_meiosis)
    c_swap = (1.0 - alpha_e) * r_meiosis
    half_beta = 0.5 * beta_e
    nc_stay = (1.0 - beta_e) * f_stay
    nc_move = (1.0 - beta_e) * rho_copy

    # Pass 1: Axis 0 (s0 -> t0), unit-stride along s1
    if kind0 == 0:
        for s1 in range(n1):
            col_a[s1] = 0.0
        for s0 in range(n0):
            for s1 in range(n1):
                col_a[s1] += src[s0, s1]
        for s1 in range(n1):
            col_a[s1] *= rho_copy
        for t0 in range(n0):
            p_t = pi[t0]
            for s1 in range(n1):
                tmp[t0, s1] = f_stay * src[t0, s1] + p_t * col_a[s1]
    else:
        for s1 in range(n1):
            col_a[s1] = 0.0
        for s0 in range(2, n0):
            for s1 in range(n1):
                col_a[s1] += src[s0, s1]
        for s1 in range(n1):
            v0 = src[0, s1]
            v1 = src[1, s1]
            vf = col_a[s1]
            tmp[0, s1] = c_stay * v0 + c_swap * v1 + half_beta * vf
            tmp[1, s1] = c_swap * v0 + c_stay * v1 + half_beta * vf
            col_b[s1] = alpha_e * (v0 + v1) + nc_move * vf
        for l in range(S):
            p_l = pi[l]
            t0 = 2 + l
            for s1 in range(n1):
                tmp[t0, s1] = nc_stay * src[t0, s1] + p_l * col_b[s1]

    # Pass 2: Axis 1 (s1 -> t1), unit-stride along t1
    if kind1 == 0:
        for t0 in range(n0):
            tot = 0.0
            for s1 in range(n1):
                tot += tmp[t0, s1]
            rt = rho_copy * tot
            for t1 in range(n1):
                dst[t0, t1] = f_stay * tmp[t0, t1] + rt * pi[t1]
    else:
        for t0 in range(n0):
            v0 = tmp[t0, 0]
            v1 = tmp[t0, 1]
            vf = 0.0
            for s1 in range(2, n1):
                vf += tmp[t0, s1]
            dst[t0, 0] = c_stay * v0 + c_swap * v1 + half_beta * vf
            dst[t0, 1] = c_swap * v0 + c_stay * v1 + half_beta * vf
            mv = alpha_e * (v0 + v1) + nc_move * vf
            for l in range(S):
                dst[t0, 2 + l] = nc_stay * tmp[t0, 2 + l] + mv * pi[l]


@kernel(overloads=_OVERLOADS["_step_lin_bwd_2d"], cache=True, nogil=True)
def _step_lin_bwd_2d(src, tmp, dst, col_a, col_b, kind0, kind1, r_meiosis, rho_copy, alpha_e, beta_e, pi):
    """Zero-allocation O(n0 * n1) linear-space backward (adjoint) transition (100% unit-stride inner loops)."""
    n0, n1 = src.shape
    S = len(pi)
    f_stay = 1.0 - rho_copy
    c_stay = (1.0 - alpha_e) * (1.0 - r_meiosis)
    c_swap = (1.0 - alpha_e) * r_meiosis
    half_beta = 0.5 * beta_e
    nc_stay = (1.0 - beta_e) * f_stay
    nc_move = (1.0 - beta_e) * rho_copy

    # Pass 1: Axis 1 adjoint (t1 -> s1)
    if kind1 == 0:
        for t0 in range(n0):
            wpi = 0.0
            for t1 in range(n1):
                wpi += pi[t1] * src[t0, t1]
            rw = rho_copy * wpi
            for s1 in range(n1):
                tmp[t0, s1] = f_stay * src[t0, s1] + rw
    else:
        for t0 in range(n0):
            w0 = src[t0, 0]
            w1 = src[t0, 1]
            wpi = 0.0
            for l in range(S):
                wpi += pi[l] * src[t0, 2 + l]
            aw = alpha_e * wpi
            tmp[t0, 0] = c_stay * w0 + c_swap * w1 + aw
            tmp[t0, 1] = c_swap * w0 + c_stay * w1 + aw
            mv = half_beta * (w0 + w1) + nc_move * wpi
            for l in range(S):
                tmp[t0, 2 + l] = nc_stay * src[t0, 2 + l] + mv

    # Pass 2: Axis 0 adjoint (t0 -> s0), unit-stride along s1
    if kind0 == 0:
        for s1 in range(n1):
            col_a[s1] = 0.0
        for t0 in range(n0):
            p_t = pi[t0]
            for s1 in range(n1):
                col_a[s1] += p_t * tmp[t0, s1]
        for s1 in range(n1):
            col_a[s1] *= rho_copy
        for s0 in range(n0):
            for s1 in range(n1):
                dst[s0, s1] = f_stay * tmp[s0, s1] + col_a[s1]
    else:
        for s1 in range(n1):
            col_a[s1] = 0.0
        for l in range(S):
            p_l = pi[l]
            t0 = 2 + l
            for s1 in range(n1):
                col_a[s1] += p_l * tmp[t0, s1]
        for s1 in range(n1):
            w0 = tmp[0, s1]
            w1 = tmp[1, s1]
            wpi = col_a[s1]
            aw = alpha_e * wpi
            dst[0, s1] = c_stay * w0 + c_swap * w1 + aw
            dst[1, s1] = c_swap * w0 + c_stay * w1 + aw
            col_b[s1] = half_beta * (w0 + w1) + nc_move * wpi
        for s0 in range(2, n0):
            for s1 in range(n1):
                dst[s0, s1] = nc_stay * tmp[s0, s1] + col_b[s1]


@kernel(overloads=_OVERLOADS["_site_pair_ratio"], cache=True, inline="always", nogil=True)
def _site_pair_ratio(
    ax, ay, dx, dy, g0s, g1s, g2s, t0s, t1s, t2s, pi0, pi1, bg_s, a_keep, e_dep, allele_misread
):
    """Centred linear site likelihood ratio L(ax, ay) / bg_s on normalized GLs; strictly 0/1-swap symmetric."""
    if ax < 0 or ay < 0:
        return 1.0
    f0x = (1.0 - dx) if ax == 0 else dx
    f1x = dx if ax == 0 else (1.0 - dx)
    f0y = (1.0 - dy) if ay == 0 else dy
    f1y = dy if ay == 0 else (1.0 - dy)
    h00 = a_keep * f0x + e_dep * pi0
    h01 = a_keep * f1x + e_dep * pi1
    h10 = a_keep * f0y + e_dep * pi0
    h11 = a_keep * f1y + e_dep * pi1
    if allele_misread == 0.0:
        val = (h00 * h10 * g0s + h01 * h11 * g2s) + (h00 * h11 + h01 * h10) * g1s
    else:
        aa = a_keep * a_keep
        l00 = aa * f0x * f0y
        l01 = aa * f0x * f1y
        l10 = aa * f1x * f0y
        l11 = aa * f1x * f1y
        term0 = l00 * t0s + (h00 * h10 - l00) * g0s
        term2 = l11 * t2s + (h01 * h11 - l11) * g2s
        l_het = l01 + l10
        term1 = l_het * t1s + ((h00 * h11 + h01 * h10) - l_het) * g1s
        val = (term0 + term2) + term1
    return val / bg_s if val > 0.0 else 0.0


@kernel(overloads=_OVERLOADS["_site_em_tile_inplace"], cache=True, nogil=True)
def _site_em_tile_inplace(
    em_out, rat_scratch, row0, row1, i, kind0, kind1,
    p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
    alleles_z, flips_z, own_state_z, own_flip_z,
    gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, flip_loc,
    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
):
    """Fill em_out[n0, n1] for site i via exact O(S^2) soft-parent marginalization and sparse FR10 yield.

    Returns True iff the site is completely flat/unobserved (all zeros).
    """
    slot = y_slot_z[i] if len(y_slot_z) > 0 else np.int32(-1)
    ref = np.int64(0)
    alt = np.int64(0)
    dp = np.int64(0)
    use_yield = False
    if slot >= 0:
        ref = np.int64(y_counts[slot, 0])
        alt = np.int64(y_counts[slot, 1])
        dp = ref + alt
        if dp > 0:
            use_yield = True

    g0 = float(gl_z[i, 0])
    g1 = float(gl_z[i, 1])
    g2 = float(gl_z[i, 2])
    if not use_yield and _is_flat_gl(g0, g1, g2):
        return True

    S = alleles_z.shape[0]
    n_uniq = 0
    if use_yield:
        uniq_rho = np.empty(S, dtype=np.float64)
        rho_id = np.empty(S, dtype=np.int32)
        for x in range(S):
            rx = y_rho[x, slot]
            found = -1
            for u in range(n_uniq):
                if uniq_rho[u] == rx:
                    found = u
                    break
            if found < 0:
                found = n_uniq
                uniq_rho[n_uniq] = rx
                n_uniq += 1
            rho_id[x] = found
        if n_uniq <= 1:
            use_yield = False
            if _is_flat_gl(g0, g1, g2):
                return True

    q0 = cohort_z[i, 0]
    q1 = cohort_z[i, 1]
    q2 = cohort_z[i, 2]
    pi0 = q0 + 0.5 * q1
    pi1 = q2 + 0.5 * q1

    g_max = g0 if g0 >= g1 else g1
    if g2 > g_max:
        g_max = g2
    if g_max > 0.0:
        inv_gm = 1.0 / g_max
        g0s = g0 * inv_gm
        g1s = g1 * inv_gm
        g2s = g2 * inv_gm
    else:
        g0s = 1.0
        g1s = 1.0
        g2s = 1.0
    bg_s = (q0 * g0s + q2 * g2s) + q1 * g1s
    if bg_s <= 1e-300:
        bg_s = 1e-300
    t0s, t1s, t2s = misread_unordered(g0s, g1s, g2s, allele_misread)

    for s in range(S):
        flip_loc[s] = flips_z[s, i]
    for k in range(2):
        os_k = own_state_z[k, i]
        if os_k >= 0:
            flip_loc[os_k] = own_flip_z[k, i]

    if not use_yield:
        for x in range(S):
            ax = alleles_z[x, i]
            dx = flip_loc[x]
            rat_scratch[x, x] = _site_pair_ratio(
                ax, ax, dx, dx, g0s, g1s, g2s, t0s, t1s, t2s, pi0, pi1, bg_s, a_keep, e_dep, allele_misread
            )
            for y in range(x + 1, S):
                r_xy = _site_pair_ratio(
                    ax, alleles_z[y, i], dx, flip_loc[y],
                    g0s, g1s, g2s, t0s, t1s, t2s, pi0, pi1, bg_s, a_keep, e_dep, allele_misread,
                )
                rat_scratch[x, y] = r_xy
                rat_scratch[y, x] = r_xy
    else:
        use_bb = y_inv > _INV_TOL
        conc = 1.0 / y_inv if use_bb else 0.0
        l00 = alt * y_log_e + ref * y_log_1me
        l11 = ref * y_log_e + alt * y_log_1me
        bb_depth = (math.lgamma(conc) - math.lgamma(dp + conc)) if use_bb else 0.0
        one_me = 1.0 - y_err
        p_eq = y_b_alt * one_me + y_b_ref * y_err
        q_eq = y_b_ref * one_me + y_b_alt * y_err
        l_eq = betabinom_log_pq(alt, ref, p_eq, q_eq, y_inv, conc, bb_depth)
        l_top = l00 if l00 >= l11 else l11
        if l_eq > l_top:
            l_top = l_eq
        l01_tab = np.empty((n_uniq, n_uniq), dtype=np.float64)
        l10_tab = np.empty((n_uniq, n_uniq), dtype=np.float64)
        for ux in range(n_uniq):
            rx = uniq_rho[ux]
            l01_tab[ux, ux] = l_eq
            l10_tab[ux, ux] = l_eq
            for uy in range(ux + 1, n_uniq):
                ry = uniq_rho[uy]
                if abs(rx - ry) > YIELD_DIFF_TOLERANCE:
                    ax10 = rx * y_b_alt
                    ry10 = ry * y_b_ref
                    den10 = ax10 + ry10
                    if den10 > _DENOM_FLOOR:
                        w10 = ax10 / den10
                        v10 = ry10 / den10
                    else:
                        w10 = y_b_alt
                        v10 = y_b_ref
                    l10_v = betabinom_log_pq(
                        alt, ref, w10 * one_me + v10 * y_err, v10 * one_me + w10 * y_err, y_inv, conc, bb_depth
                    )
                    ay01 = ry * y_b_alt
                    rx01 = rx * y_b_ref
                    den01 = ay01 + rx01
                    if den01 > _DENOM_FLOOR:
                        w01 = ay01 / den01
                        v01 = rx01 / den01
                    else:
                        w01 = y_b_alt
                        v01 = y_b_ref
                    l01_v = betabinom_log_pq(
                        alt, ref, w01 * one_me + v01 * y_err, v01 * one_me + w01 * y_err, y_inv, conc, bb_depth
                    )
                else:
                    l01_v = l_eq
                    l10_v = l_eq
                l01_tab[ux, uy] = l01_v
                l10_tab[ux, uy] = l10_v
                l01_tab[uy, ux] = l10_v
                l10_tab[uy, ux] = l01_v
                if l01_v > l_top:
                    l_top = l01_v
                if l10_v > l_top:
                    l_top = l10_v
        g00_c = math.exp(l00 - l_top)
        g11_c = math.exp(l11 - l_top)
        g_eq_c = math.exp(l_eq - l_top)
        bg_c = (q0 * g00_c + q2 * g11_c) + q1 * g_eq_c
        if bg_c <= 1e-250:
            bg_c = 1e-250
        inv_bg_c = 1.0 / bg_c
        g01_tab = np.empty((n_uniq, n_uniq), dtype=np.float64)
        g10_tab = np.empty((n_uniq, n_uniq), dtype=np.float64)
        for ux in range(n_uniq):
            for uy in range(n_uniq):
                g01_tab[ux, uy] = math.exp(l01_tab[ux, uy] - l_top)
                g10_tab[ux, uy] = math.exp(l10_tab[ux, uy] - l_top)
        aa = a_keep * a_keep
        for x in range(S):
            ax = alleles_z[x, i]
            dx = flip_loc[x]
            ux = rho_id[x]
            if ax >= 0:
                f0x = (1.0 - dx) if ax == 0 else dx
                f1x = dx if ax == 0 else (1.0 - dx)
                h00 = a_keep * f0x + e_dep * pi0
                h01 = a_keep * f1x + e_dep * pi1
            else:
                f0x = f1x = h00 = h01 = 0.0
            for y in range(S):
                ay = alleles_z[y, i]
                if ax < 0 or ay < 0:
                    rat_scratch[x, y] = 1.0
                    continue
                dy = flip_loc[y]
                uy = rho_id[y]
                gy01 = g01_tab[ux, uy]
                gy10 = g10_tab[ux, uy]
                f0y = (1.0 - dy) if ay == 0 else dy
                f1y = dy if ay == 0 else (1.0 - dy)
                h10 = a_keep * f0y + e_dep * pi0
                h11 = a_keep * f1y + e_dep * pi1
                if allele_misread == 0.0:
                    val_xy = (h00 * h10 * g00_c + h01 * h11 * g11_c) + (h00 * h11 * gy01 + h01 * h10 * gy10)
                else:
                    c00, c01, c10, c11 = misread_ordered(g00_c, gy01, gy10, g11_c, allele_misread)
                    l00_p = aa * f0x * f0y
                    l01_p = aa * f0x * f1y
                    l10_p = aa * f1x * f0y
                    l11_p = aa * f1x * f1y
                    w00 = l00_p * c00 + (h00 * h10 - l00_p) * g00_c
                    w01 = l01_p * c01 + (h00 * h11 - l01_p) * gy01
                    w10 = l10_p * c10 + (h01 * h10 - l10_p) * gy10
                    w11 = l11_p * c11 + (h01 * h11 - l11_p) * g11_c
                    val_xy = (w00 + w11) + (w01 + w10)
                rat_scratch[x, y] = val_xy * inv_bg_c if val_xy > 0.0 else 0.0

    inv_t = 1.0 / max(1.0, temper_z[i])
    off0 = 2 if kind0 == 1 else 0
    off1 = 2 if kind1 == 1 else 0
    for x in range(S):
        s0 = off0 + x
        for y in range(S):
            r = rat_scratch[x, y]
            em_out[s0, off1 + y] = math.log(r if r > 1e-300 else 1e-300) * inv_t
    if kind0 == 1:
        for y in range(S):
            row0[y] = 0.0
            row1[y] = 0.0
        for x in range(S):
            w0 = p0_h0_z[i, x]
            w1 = p0_h1_z[i, x]
            if w0 != 0.0 or w1 != 0.0:
                for y in range(S):
                    rxy = rat_scratch[x, y]
                    row0[y] += w0 * rxy
                    row1[y] += w1 * rxy
        for y in range(S):
            v0 = row0[y]
            v1 = row1[y]
            em_out[0, off1 + y] = math.log(v0 if v0 > 1e-300 else 1e-300) * inv_t
            em_out[1, off1 + y] = math.log(v1 if v1 > 1e-300 else 1e-300) * inv_t
    if kind1 == 1:
        for x in range(S):
            c0 = 0.0
            c1 = 0.0
            for y in range(S):
                rxy = rat_scratch[x, y]
                c0 += rxy * p1_h0_z[i, y]
                c1 += rxy * p1_h1_z[i, y]
            em_out[off0 + x, 0] = math.log(c0 if c0 > 1e-300 else 1e-300) * inv_t
            em_out[off0 + x, 1] = math.log(c1 if c1 > 1e-300 else 1e-300) * inv_t
    if kind0 == 1 and kind1 == 1:
        m00 = 0.0
        m01 = 0.0
        m10 = 0.0
        m11 = 0.0
        for y in range(S):
            r0y = row0[y]
            r1y = row1[y]
            q0y = p1_h0_z[i, y]
            q1y = p1_h1_z[i, y]
            m00 += r0y * q0y
            m01 += r0y * q1y
            m10 += r1y * q0y
            m11 += r1y * q1y
        em_out[0, 0] = math.log(m00 if m00 > 1e-300 else 1e-300) * inv_t
        em_out[0, 1] = math.log(m01 if m01 > 1e-300 else 1e-300) * inv_t
        em_out[1, 0] = math.log(m10 if m10 > 1e-300 else 1e-300) * inv_t
        em_out[1, 1] = math.log(m11 if m11 > 1e-300 else 1e-300) * inv_t
    return False


@kernel(overloads=_OVERLOADS["_site_zone_fb_log_dense"], cache=True, nogil=True)
def _site_zone_fb_log_dense(
    em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_site=None
):
    """Exact log-space checkpointed O(W * n0 * n1) LOSO forward-backward on precomputed em[W, n0, n1]."""
    W, n0, n1 = em.shape
    post_loso = np.zeros((W, n0, n1), dtype=np.float64)
    log_z_loso = np.full(W, NEG, dtype=np.float64)
    if W == 0 or n0 == 0 or n1 == 0:
        return post_loso, log_z_loso
    rho_arr = r_site if rho_site is None else rho_site

    stride = _CHECKPOINT_STRIDE
    n_chk = (W + stride - 1) // stride
    chk_ap = np.full((n_chk, n0, n1), NEG, dtype=np.float64)
    alpha_cur = np.full((n0, n1), NEG, dtype=np.float64)
    for s0 in range(n0):
        for s1 in range(n1):
            iv = init_log[s0, s1]
            chk_ap[0, s0, s1] = iv
            alpha_cur[s0, s1] = iv + em[0, s0, s1] if iv > _NEG_GUARD else NEG
    for i in range(1, W):
        ap = _step_log_fwd_2d(
            alpha_cur, kind0, kind1, r_site[i - 1], rho_arr[i - 1], d_site[i - 1], failure_rate, failure_length, ldest
        )
        if i % stride == 0:
            chk_ap[i // stride] = ap
        for s0 in range(n0):
            for s1 in range(n1):
                v = ap[s0, s1]
                alpha_cur[s0, s1] = v + em[i, s0, s1] if v > _NEG_GUARD else NEG

    chunk_ap = np.full((min(stride, W), n0, n1), NEG, dtype=np.float64)
    beta_cur = np.empty((n0, n1), dtype=np.float64)
    for s0 in range(n0):
        for s1 in range(n1):
            beta_cur[s0, s1] = end_log[s0, s1]
    b_em = np.full((n0, n1), NEG, dtype=np.float64)

    for c in range(n_chk - 1, -1, -1):
        c_lo = c * stride
        c_hi = min(W, c_lo + stride)
        c_len = c_hi - c_lo
        for s0 in range(n0):
            for s1 in range(n1):
                v = chk_ap[c, s0, s1]
                chunk_ap[0, s0, s1] = v
                alpha_cur[s0, s1] = v + em[c_lo, s0, s1] if v > _NEG_GUARD else NEG
        for k in range(1, c_len):
            gi = c_lo + k
            ap = _step_log_fwd_2d(
                alpha_cur, kind0, kind1, r_site[gi - 1], rho_arr[gi - 1], d_site[gi - 1], failure_rate, failure_length, ldest
            )
            chunk_ap[k] = ap
            for s0 in range(n0):
                for s1 in range(n1):
                    v = ap[s0, s1]
                    alpha_cur[s0, s1] = v + em[gi, s0, s1] if v > _NEG_GUARD else NEG

        for k in range(c_len - 1, -1, -1):
            gi = c_lo + k
            top = NEG
            for s0 in range(n0):
                for s1 in range(n1):
                    av = chunk_ap[k, s0, s1]
                    bv = beta_cur[s0, s1]
                    if av > _NEG_GUARD and bv > _NEG_GUARD:
                        vl = av + bv
                        if vl > top:
                            top = vl
            if top > _NEG_GUARD:
                z_acc = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        av = chunk_ap[k, s0, s1]
                        bv = beta_cur[s0, s1]
                        if av > _NEG_GUARD and bv > _NEG_GUARD:
                            wl = math.exp((av + bv) - top)
                            post_loso[gi, s0, s1] = wl
                            z_acc += wl
                if z_acc > 0.0:
                    log_z_loso[gi] = top + math.log(z_acc)
                    inv_z = 1.0 / z_acc
                    for s0 in range(n0):
                        for s1 in range(n1):
                            post_loso[gi, s0, s1] *= inv_z
            if gi > 0:
                for s0 in range(n0):
                    for s1 in range(n1):
                        bv = beta_cur[s0, s1]
                        b_em[s0, s1] = bv + em[gi, s0, s1] if bv > _NEG_GUARD else NEG
                beta_cur = _step_log_bwd_2d(
                    b_em, kind0, kind1, r_site[gi - 1], rho_arr[gi - 1], d_site[gi - 1], failure_rate, failure_length, ldest
                )

    return post_loso, log_z_loso


@kernel(overloads=_OVERLOADS["_site_zone_fb_dense"], cache=True, nogil=True)
def _site_zone_fb_dense(
    em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_site=None
):
    """Exact cap-free O(W * n0 * n1) checkpointed linear-space LOSO FB with automatic exact log-space fallback."""
    W, n0, n1 = em.shape
    S = len(ldest)
    post_loso = np.zeros((W, n0, n1), dtype=np.float64)
    log_z_loso = np.full(W, NEG, dtype=np.float64)
    if W == 0 or n0 == 0 or n1 == 0:
        return post_loso, log_z_loso
    rho_arr = r_site if rho_site is None else rho_site
    if W == 1:
        top = NEG
        for s0 in range(n0):
            for s1 in range(n1):
                av = init_log[s0, s1]
                bv = end_log[s0, s1]
                if av > _NEG_GUARD and bv > _NEG_GUARD:
                    vl = av + bv
                    if vl > top:
                        top = vl
        if top > _NEG_GUARD:
            z_acc = 0.0
            for s0 in range(n0):
                for s1 in range(n1):
                    av = init_log[s0, s1]
                    bv = end_log[s0, s1]
                    if av > _NEG_GUARD and bv > _NEG_GUARD:
                        wl = math.exp((av + bv) - top)
                        post_loso[0, s0, s1] = wl
                        z_acc += wl
            if z_acc > 0.0:
                log_z_loso[0] = top + math.log(z_acc)
                inv_z = 1.0 / z_acc
                for s0 in range(n0):
                    for s1 in range(n1):
                        post_loso[0, s0, s1] *= inv_z
        return post_loso, log_z_loso

    pi = np.zeros(S, dtype=np.float64)
    min_pi = 1.0
    has_zero_pi = False
    for l in range(S):
        if ldest[l] > _NEG_GUARD:
            p = math.exp(ldest[l])
            pi[l] = p
            if p < min_pi:
                min_pi = p
        else:
            has_zero_pi = True

    safe_linear = not has_zero_pi and math.isfinite(min_pi) and min_pi > 0.0
    if safe_linear:
        for e in range(W - 1):
            r_e = r_site[e]
            rho_e = rho_arr[e]
            if not (0.0 < rho_e <= 1.0):
                safe_linear = False
                break
            if (kind0 == 1 or kind1 == 1) and not (0.0 < r_e <= 1.0):
                safe_linear = False
                break
            a_e = 0.0
            b_e = 0.0
            if kind0 == 1 or kind1 == 1:
                a_e, b_e = _failure_edge_params(d_site[e], failure_rate, failure_length)
            t0_min = 1.0
            if kind0 == 0:
                if S > 1:
                    t0_min = min(1.0 - rho_e + rho_e * min_pi, rho_e * min_pi)
            else:
                t0_min = min(
                    (1.0 - a_e) * min(1.0 - r_e, r_e),
                    a_e * min_pi,
                    0.5 * b_e,
                    (1.0 - b_e) * min(1.0 - rho_e + rho_e * min_pi, rho_e * min_pi),
                )
            t1_min = 1.0
            if kind1 == 0:
                if S > 1:
                    t1_min = min(1.0 - rho_e + rho_e * min_pi, rho_e * min_pi)
            else:
                t1_min = min(
                    (1.0 - a_e) * min(1.0 - r_e, r_e),
                    a_e * min_pi,
                    0.5 * b_e,
                    (1.0 - b_e) * min(1.0 - rho_e + rho_e * min_pi, rho_e * min_pi),
                )
            if not math.isfinite(t0_min * t1_min) or t0_min * t1_min < _LINEAR_TAU_FLOOR:
                safe_linear = False
                break

    if not safe_linear:
        return _site_zone_fb_log_dense(
            em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
        )

    stride = _CHECKPOINT_STRIDE
    n_chk = (W + stride - 1) // stride
    chk_ap = np.empty((n_chk, n0, n1), dtype=np.float64)
    chk_scale = np.zeros(n_chk, dtype=np.float64)

    alpha_cur = np.zeros((n0, n1), dtype=np.float64)
    ap_buf = np.empty((n0, n1), dtype=np.float64)
    tmp_2d = np.empty((n0, n1), dtype=np.float64)
    col_a = np.empty(n1, dtype=np.float64)
    col_b = np.empty(n1, dtype=np.float64)

    # Site 0: exact log-space combine init_log + em[0]
    m0 = NEG
    for s0 in range(n0):
        for s1 in range(n1):
            iv = init_log[s0, s1]
            if iv > _NEG_GUARD:
                v = iv + em[0, s0, s1]
                if v > m0:
                    m0 = v
    if not math.isfinite(m0) or m0 <= _NEG_GUARD:
        return _site_zone_fb_log_dense(
            em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
        )
    z0 = 0.0
    for s0 in range(n0):
        for s1 in range(n1):
            iv = init_log[s0, s1]
            if iv > _NEG_GUARD:
                w = math.exp((iv + em[0, s0, s1]) - m0)
                alpha_cur[s0, s1] = w
                z0 += w
            else:
                alpha_cur[s0, s1] = 0.0
    if not math.isfinite(z0) or z0 <= _LINEAR_Z_FLOOR:
        return _site_zone_fb_log_dense(
            em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
        )
    inv_z = 1.0 / z0
    for s0 in range(n0):
        for s1 in range(n1):
            alpha_cur[s0, s1] *= inv_z
    c_alpha = m0 + math.log(z0)

    chunk_ap = np.empty((min(stride, W), n0, n1), dtype=np.float64)
    chunk_scale = np.zeros(min(stride, W), dtype=np.float64)

    for i in range(1, W):
        r_e = r_site[i - 1]
        rho_e = rho_arr[i - 1]
        a_e = 0.0
        b_e = 0.0
        if kind0 == 1 or kind1 == 1:
            a_e, b_e = _failure_edge_params(d_site[i - 1], failure_rate, failure_length)
        _step_lin_fwd_2d(alpha_cur, tmp_2d, ap_buf, col_a, col_b, kind0, kind1, r_e, rho_e, a_e, b_e, pi)
        c_pred = c_alpha
        if n_chk == 1:
            chunk_ap[i] = ap_buf
            chunk_scale[i] = c_pred
        elif i % stride == 0:
            ci = i // stride
            chk_ap[ci] = ap_buf
            chk_scale[ci] = c_pred

        mi = NEG
        for s0 in range(n0):
            for s1 in range(n1):
                ev = em[i, s0, s1]
                if ev > mi:
                    mi = ev
        if not math.isfinite(mi) or mi <= _NEG_GUARD:
            return _site_zone_fb_log_dense(
                em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
            )
        zi = 0.0
        for s0 in range(n0):
            for s1 in range(n1):
                w = ap_buf[s0, s1] * math.exp(em[i, s0, s1] - mi)
                alpha_cur[s0, s1] = w
                zi += w
        if not math.isfinite(zi) or zi <= _LINEAR_Z_FLOOR:
            return _site_zone_fb_log_dense(
                em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
            )
        inv_z = 1.0 / zi
        for s0 in range(n0):
            for s1 in range(n1):
                alpha_cur[s0, s1] *= inv_z
        c_alpha = c_pred + mi + math.log(zi)

    beta_cur = np.zeros((n0, n1), dtype=np.float64)
    b_em = np.empty((n0, n1), dtype=np.float64)
    c_beta = 0.0

    for c in range(n_chk - 1, -1, -1):
        c_lo = c * stride
        c_hi = min(W, c_lo + stride)
        c_len = c_hi - c_lo

        if n_chk > 1:
            if c_lo == 0:
                z0 = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        iv = init_log[s0, s1]
                        if iv > _NEG_GUARD:
                            w = math.exp((iv + em[0, s0, s1]) - m0)
                            alpha_cur[s0, s1] = w
                            z0 += w
                        else:
                            alpha_cur[s0, s1] = 0.0
                inv_z = 1.0 / z0
                for s0 in range(n0):
                    for s1 in range(n1):
                        alpha_cur[s0, s1] *= inv_z
                c_alpha = m0 + math.log(z0)
            else:
                chunk_ap[0] = chk_ap[c]
                chunk_scale[0] = chk_scale[c]
                mi = NEG
                for s0 in range(n0):
                    for s1 in range(n1):
                        ev = em[c_lo, s0, s1]
                        if ev > mi:
                            mi = ev
                zi = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        w = chunk_ap[0, s0, s1] * math.exp(em[c_lo, s0, s1] - mi)
                        alpha_cur[s0, s1] = w
                        zi += w
                inv_z = 1.0 / zi
                for s0 in range(n0):
                    for s1 in range(n1):
                        alpha_cur[s0, s1] *= inv_z
                c_alpha = chunk_scale[0] + mi + math.log(zi)

            for k in range(1, c_len):
                gi = c_lo + k
                r_e = r_site[gi - 1]
                rho_e = rho_arr[gi - 1]
                a_e = 0.0
                b_e = 0.0
                if kind0 == 1 or kind1 == 1:
                    a_e, b_e = _failure_edge_params(d_site[gi - 1], failure_rate, failure_length)
                _step_lin_fwd_2d(alpha_cur, tmp_2d, ap_buf, col_a, col_b, kind0, kind1, r_e, rho_e, a_e, b_e, pi)
                chunk_ap[k] = ap_buf
                chunk_scale[k] = c_alpha
                if k + 1 < c_len:
                    mi = NEG
                    for s0 in range(n0):
                        for s1 in range(n1):
                            ev = em[gi, s0, s1]
                            if ev > mi:
                                mi = ev
                    zi = 0.0
                    for s0 in range(n0):
                        for s1 in range(n1):
                            w = ap_buf[s0, s1] * math.exp(em[gi, s0, s1] - mi)
                            alpha_cur[s0, s1] = w
                            zi += w
                    inv_z = 1.0 / zi
                    for s0 in range(n0):
                        for s1 in range(n1):
                            alpha_cur[s0, s1] *= inv_z
                    c_alpha = c_alpha + mi + math.log(zi)

        for k in range(c_len - 1, -1, -1):
            gi = c_lo + k
            if gi == W - 1:
                top = NEG
                c_ap = chunk_scale[k]
                for s0 in range(n0):
                    for s1 in range(n1):
                        apv = chunk_ap[k, s0, s1]
                        ev = end_log[s0, s1]
                        if apv > 0.0 and ev > _NEG_GUARD:
                            vl = c_ap + math.log(apv) + ev
                            if vl > top:
                                top = vl
                if top > _NEG_GUARD:
                    z_acc = 0.0
                    for s0 in range(n0):
                        for s1 in range(n1):
                            apv = chunk_ap[k, s0, s1]
                            ev = end_log[s0, s1]
                            if apv > 0.0 and ev > _NEG_GUARD:
                                wl = math.exp((c_ap + math.log(apv) + ev) - top)
                                post_loso[gi, s0, s1] = wl
                                z_acc += wl
                    if z_acc > 0.0:
                        log_z_loso[gi] = top + math.log(z_acc)
                        inv_z = 1.0 / z_acc
                        for s0 in range(n0):
                            for s1 in range(n1):
                                post_loso[gi, s0, s1] *= inv_z

                me = NEG
                for s0 in range(n0):
                    for s1 in range(n1):
                        ev = end_log[s0, s1]
                        if ev > _NEG_GUARD:
                            v = ev + em[gi, s0, s1]
                            if v > me:
                                me = v
                if not math.isfinite(me) or me <= _NEG_GUARD:
                    return _site_zone_fb_log_dense(
                        em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
                    )
                ze = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        ev = end_log[s0, s1]
                        if ev > _NEG_GUARD:
                            w = math.exp((ev + em[gi, s0, s1]) - me)
                            b_em[s0, s1] = w
                            ze += w
                        else:
                            b_em[s0, s1] = 0.0
                if not math.isfinite(ze) or ze <= _LINEAR_Z_FLOOR:
                    return _site_zone_fb_log_dense(
                        em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
                    )
                inv_z = 1.0 / ze
                for s0 in range(n0):
                    for s1 in range(n1):
                        b_em[s0, s1] *= inv_z
                d_b = me + math.log(ze)
                r_e = r_site[gi - 1]
                rho_e = rho_arr[gi - 1]
                a_e = 0.0
                b_e = 0.0
                if kind0 == 1 or kind1 == 1:
                    a_e, b_e = _failure_edge_params(d_site[gi - 1], failure_rate, failure_length)
                _step_lin_bwd_2d(b_em, tmp_2d, beta_cur, col_a, col_b, kind0, kind1, r_e, rho_e, a_e, b_e, pi)
                sb = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        sb += beta_cur[s0, s1]
                if not math.isfinite(sb) or sb <= _LINEAR_Z_FLOOR:
                    return _site_zone_fb_log_dense(
                        em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
                    )
                inv_s = 1.0 / sb
                for s0 in range(n0):
                    for s1 in range(n1):
                        beta_cur[s0, s1] *= inv_s
                c_beta = d_b + math.log(sb)
            elif gi == 0:
                top = NEG
                for s0 in range(n0):
                    for s1 in range(n1):
                        iv = init_log[s0, s1]
                        bv = beta_cur[s0, s1]
                        if iv > _NEG_GUARD and bv > 0.0:
                            vl = iv + c_beta + math.log(bv)
                            if vl > top:
                                top = vl
                if top > _NEG_GUARD:
                    z_acc = 0.0
                    for s0 in range(n0):
                        for s1 in range(n1):
                            iv = init_log[s0, s1]
                            bv = beta_cur[s0, s1]
                            if iv > _NEG_GUARD and bv > 0.0:
                                wl = math.exp((iv + c_beta + math.log(bv)) - top)
                                post_loso[0, s0, s1] = wl
                                z_acc += wl
                    if z_acc > 0.0:
                        log_z_loso[0] = top + math.log(z_acc)
                        inv_z = 1.0 / z_acc
                        for s0 in range(n0):
                            for s1 in range(n1):
                                post_loso[0, s0, s1] *= inv_z
            else:
                z_acc = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        wl = chunk_ap[k, s0, s1] * beta_cur[s0, s1]
                        post_loso[gi, s0, s1] = wl
                        z_acc += wl
                if not math.isfinite(z_acc) or z_acc <= _LINEAR_Z_FLOOR:
                    return _site_zone_fb_log_dense(
                        em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
                    )
                log_z_loso[gi] = chunk_scale[k] + c_beta + math.log(z_acc)
                inv_z = 1.0 / z_acc
                for s0 in range(n0):
                    for s1 in range(n1):
                        post_loso[gi, s0, s1] *= inv_z

                mi = NEG
                for s0 in range(n0):
                    for s1 in range(n1):
                        ev = em[gi, s0, s1]
                        if ev > mi:
                            mi = ev
                if not math.isfinite(mi) or mi <= _NEG_GUARD:
                    return _site_zone_fb_log_dense(
                        em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
                    )
                ze = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        w = beta_cur[s0, s1] * math.exp(em[gi, s0, s1] - mi)
                        b_em[s0, s1] = w
                        ze += w
                if not math.isfinite(ze) or ze <= _LINEAR_Z_FLOOR:
                    return _site_zone_fb_log_dense(
                        em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
                    )
                inv_z = 1.0 / ze
                for s0 in range(n0):
                    for s1 in range(n1):
                        b_em[s0, s1] *= inv_z
                d_b = c_beta + mi + math.log(ze)
                r_e = r_site[gi - 1]
                rho_e = rho_arr[gi - 1]
                a_e = 0.0
                b_e = 0.0
                if kind0 == 1 or kind1 == 1:
                    a_e, b_e = _failure_edge_params(d_site[gi - 1], failure_rate, failure_length)
                _step_lin_bwd_2d(b_em, tmp_2d, beta_cur, col_a, col_b, kind0, kind1, r_e, rho_e, a_e, b_e, pi)
                sb = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        sb += beta_cur[s0, s1]
                if not math.isfinite(sb) or sb <= _LINEAR_Z_FLOOR:
                    return _site_zone_fb_log_dense(
                        em, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest, rho_arr
                    )
                inv_s = 1.0 / sb
                for s0 in range(n0):
                    for s1 in range(n1):
                        beta_cur[s0, s1] *= inv_s
                c_beta = d_b + math.log(sb)

    return post_loso, log_z_loso


@kernel(overloads=_OVERLOADS["_site_zone_fb_gauge_onthefly_log"], cache=True, nogil=True)
def _site_zone_fb_gauge_onthefly_log(
    kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
    alleles_z, flips_z, own_state_z, own_flip_z,
    gl_z, cohort_z, temper_z, eps_em, allele_misread,
    init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
    child_em_site, sb_local, tg_site,
    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
):
    """Exact log-space checkpointed on-the-fly O(W * n0 * n1 * G) LOSO FB with descendant emissions and gauge coupling."""
    W = gl_z.shape[0]
    S = alleles_z.shape[0]
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = init_log_g.shape[2]
    post_loso_g = np.zeros((W, n0, n1, G), dtype=np.float64)
    log_z_loso = np.full(W, NEG, dtype=np.float64)
    if W == 0 or n0 == 0 or n1 == 0 or G == 0:
        return post_loso_g, log_z_loso

    has_child = child_em_site.shape[0] > 0
    has_tg = G == 2 and tg_site.shape[0] > 0
    e_dep = 1.0 - math.sqrt(1.0 - eps_em) if eps_em > 0.0 else 0.0
    a_keep = 1.0 - e_dep
    stride = _CHECKPOINT_STRIDE
    n_chk = (W + stride - 1) // stride
    c_buf = min(stride, W)

    chk_ap = np.full((n_chk, G, n0, n1), NEG, dtype=np.float64)
    em_tile = np.zeros((n0, n1), dtype=np.float64)
    rat_scratch = np.empty((S, S), dtype=np.float64)
    row0 = np.empty(S, dtype=np.float64)
    row1 = np.empty(S, dtype=np.float64)
    flip_loc = np.empty(S, dtype=np.float64)
    alpha_cur = np.full((G, n0, n1), NEG, dtype=np.float64)
    ap_tmp = np.full((G, n0, n1), NEG, dtype=np.float64)
    ap_mix = np.full((G, n0, n1), NEG, dtype=np.float64)

    flat0 = _site_em_tile_inplace(
        em_tile, rat_scratch, row0, row1, np.int64(0), kind0, kind1,
        p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
        alleles_z, flips_z, own_state_z, own_flip_z,
        gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, flip_loc,
        y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
    )
    lb0 = sb_local[0] if has_child else np.int64(0)
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                iv = init_log_g[s0, s1, g]
                chk_ap[0, g, s0, s1] = iv
                if iv > _NEG_GUARD:
                    v = iv if flat0 else iv + em_tile[s0, s1]
                    if has_child:
                        ce = child_em_site[lb0, s0, s1, g]
                        v = v + ce if ce > _NEG_GUARD else NEG
                    alpha_cur[g, s0, s1] = v
                else:
                    alpha_cur[g, s0, s1] = NEG

    for i in range(1, W):
        e = i - 1
        r_e = r_site[e]
        rho_e = rho_site[e]
        d_e = d_site[e]
        for h in range(G):
            ap_tmp[h] = _step_log_fwd_2d(
                alpha_cur[h], kind0, kind1, r_e, rho_e, d_e, failure_rate, failure_length, ldest
            )
        use_mix = False
        if has_tg:
            t00 = tg_site[e, 0, 0]
            t01 = tg_site[e, 0, 1]
            t10 = tg_site[e, 1, 0]
            t11 = tg_site[e, 1, 1]
            if not (t01 <= _NEG_GUARD and t10 <= _NEG_GUARD and t00 == 0.0 and t11 == 0.0):
                use_mix = True
                for s0 in range(n0):
                    for s1 in range(n1):
                        a0 = ap_tmp[0, s0, s1]
                        a1 = ap_tmp[1, s0, s1]
                        v00 = a0 + t00 if (a0 > _NEG_GUARD and t00 > _NEG_GUARD) else NEG
                        v10 = a1 + t10 if (a1 > _NEG_GUARD and t10 > _NEG_GUARD) else NEG
                        ap_mix[0, s0, s1] = _lse2(v00, v10)
                        v01 = a0 + t01 if (a0 > _NEG_GUARD and t01 > _NEG_GUARD) else NEG
                        v11 = a1 + t11 if (a1 > _NEG_GUARD and t11 > _NEG_GUARD) else NEG
                        ap_mix[1, s0, s1] = _lse2(v01, v11)
        ap_src = ap_mix if use_mix else ap_tmp
        if i % stride == 0:
            chk_ap[i // stride] = ap_src
        flat_i = _site_em_tile_inplace(
            em_tile, rat_scratch, row0, row1, i, kind0, kind1,
            p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
            alleles_z, flips_z, own_state_z, own_flip_z,
            gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, flip_loc,
            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
        )
        lbi = sb_local[i] if has_child else np.int64(0)
        for g in range(G):
            for s0 in range(n0):
                for s1 in range(n1):
                    v = ap_src[g, s0, s1]
                    if v > _NEG_GUARD:
                        if not flat_i:
                            v += em_tile[s0, s1]
                        if has_child:
                            ce = child_em_site[lbi, s0, s1, g]
                            v = v + ce if ce > _NEG_GUARD else NEG
                        alpha_cur[g, s0, s1] = v
                    else:
                        alpha_cur[g, s0, s1] = NEG

    chunk_ap = np.full((c_buf, G, n0, n1), NEG, dtype=np.float64)
    chunk_em = np.zeros((c_buf, n0, n1), dtype=np.float64)
    chunk_flat = np.zeros(c_buf, dtype=np.bool_)
    beta_cur = np.empty((G, n0, n1), dtype=np.float64)
    for g in range(G):
        for s0 in range(n0):
            for s1 in range(n1):
                beta_cur[g, s0, s1] = end_log_g[s0, s1, g]
    b_em = np.full((G, n0, n1), NEG, dtype=np.float64)

    for c in range(n_chk - 1, -1, -1):
        c_lo = c * stride
        c_hi = min(W, c_lo + stride)
        c_len = c_hi - c_lo
        for k in range(c_len):
            gi = c_lo + k
            fl_k = _site_em_tile_inplace(
                chunk_em[k], rat_scratch, row0, row1, gi, kind0, kind1,
                p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                alleles_z, flips_z, own_state_z, own_flip_z,
                gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, flip_loc,
                y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
            )
            chunk_flat[k] = fl_k
            if k == 0:
                chunk_ap[0] = chk_ap[c]
            else:
                e = gi - 1
                r_e = r_site[e]
                rho_e = rho_site[e]
                d_e = d_site[e]
                for h in range(G):
                    ap_tmp[h] = _step_log_fwd_2d(
                        alpha_cur[h], kind0, kind1, r_e, rho_e, d_e, failure_rate, failure_length, ldest
                    )
                use_mix = False
                if has_tg:
                    t00 = tg_site[e, 0, 0]
                    t01 = tg_site[e, 0, 1]
                    t10 = tg_site[e, 1, 0]
                    t11 = tg_site[e, 1, 1]
                    if not (t01 <= _NEG_GUARD and t10 <= _NEG_GUARD and t00 == 0.0 and t11 == 0.0):
                        use_mix = True
                        for s0 in range(n0):
                            for s1 in range(n1):
                                a0 = ap_tmp[0, s0, s1]
                                a1 = ap_tmp[1, s0, s1]
                                v00 = a0 + t00 if (a0 > _NEG_GUARD and t00 > _NEG_GUARD) else NEG
                                v10 = a1 + t10 if (a1 > _NEG_GUARD and t10 > _NEG_GUARD) else NEG
                                ap_mix[0, s0, s1] = _lse2(v00, v10)
                                v01 = a0 + t01 if (a0 > _NEG_GUARD and t01 > _NEG_GUARD) else NEG
                                v11 = a1 + t11 if (a1 > _NEG_GUARD and t11 > _NEG_GUARD) else NEG
                                ap_mix[1, s0, s1] = _lse2(v01, v11)
                chunk_ap[k] = ap_mix if use_mix else ap_tmp
            if k + 1 < c_len:
                lbg = sb_local[gi] if has_child else np.int64(0)
                for g in range(G):
                    for s0 in range(n0):
                        for s1 in range(n1):
                            v = chunk_ap[k, g, s0, s1]
                            if v > _NEG_GUARD:
                                if not fl_k:
                                    v += chunk_em[k, s0, s1]
                                if has_child:
                                    ce = child_em_site[lbg, s0, s1, g]
                                    v = v + ce if ce > _NEG_GUARD else NEG
                                alpha_cur[g, s0, s1] = v
                            else:
                                alpha_cur[g, s0, s1] = NEG

        for k in range(c_len - 1, -1, -1):
            gi = c_lo + k
            lbg = sb_local[gi] if has_child else np.int64(0)
            top = NEG
            for g in range(G):
                for s0 in range(n0):
                    for s1 in range(n1):
                        av = chunk_ap[k, g, s0, s1]
                        bv = beta_cur[g, s0, s1]
                        if av > _NEG_GUARD and bv > _NEG_GUARD:
                            vl = av + bv
                            if has_child:
                                ce = child_em_site[lbg, s0, s1, g]
                                if ce <= _NEG_GUARD:
                                    continue
                                vl += ce
                            if vl > top:
                                top = vl
            if top > _NEG_GUARD:
                z_acc = 0.0
                for g in range(G):
                    for s0 in range(n0):
                        for s1 in range(n1):
                            av = chunk_ap[k, g, s0, s1]
                            bv = beta_cur[g, s0, s1]
                            if av > _NEG_GUARD and bv > _NEG_GUARD:
                                vl = av + bv
                                if has_child:
                                    ce = child_em_site[lbg, s0, s1, g]
                                    if ce <= _NEG_GUARD:
                                        continue
                                    vl += ce
                                wl = math.exp(vl - top)
                                post_loso_g[gi, s0, s1, g] = wl
                                z_acc += wl
                if z_acc > 0.0:
                    log_z_loso[gi] = top + math.log(z_acc)
                    inv_z = 1.0 / z_acc
                    for g in range(G):
                        for s0 in range(n0):
                            for s1 in range(n1):
                                post_loso_g[gi, s0, s1, g] *= inv_z
            if gi > 0:
                fl_k = chunk_flat[k]
                for g in range(G):
                    for s0 in range(n0):
                        for s1 in range(n1):
                            bv = beta_cur[g, s0, s1]
                            if bv > _NEG_GUARD:
                                v = bv if fl_k else bv + chunk_em[k, s0, s1]
                                if has_child:
                                    ce = child_em_site[lbg, s0, s1, g]
                                    v = v + ce if ce > _NEG_GUARD else NEG
                                b_em[g, s0, s1] = v
                            else:
                                b_em[g, s0, s1] = NEG
                e = gi - 1
                r_e = r_site[e]
                rho_e = rho_site[e]
                d_e = d_site[e]
                for gp in range(G):
                    ap_tmp[gp] = _step_log_bwd_2d(
                        b_em[gp], kind0, kind1, r_e, rho_e, d_e, failure_rate, failure_length, ldest
                    )
                if has_tg:
                    t00 = tg_site[e, 0, 0]
                    t01 = tg_site[e, 0, 1]
                    t10 = tg_site[e, 1, 0]
                    t11 = tg_site[e, 1, 1]
                    if t01 <= _NEG_GUARD and t10 <= _NEG_GUARD and t00 == 0.0 and t11 == 0.0:
                        for h in range(2):
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    beta_cur[h, s0, s1] = ap_tmp[h, s0, s1]
                    else:
                        for s0 in range(n0):
                            for s1 in range(n1):
                                b0 = ap_tmp[0, s0, s1]
                                b1 = ap_tmp[1, s0, s1]
                                u00 = t00 + b0 if (t00 > _NEG_GUARD and b0 > _NEG_GUARD) else NEG
                                u01 = t01 + b1 if (t01 > _NEG_GUARD and b1 > _NEG_GUARD) else NEG
                                beta_cur[0, s0, s1] = _lse2(u00, u01)
                                u10 = t10 + b0 if (t10 > _NEG_GUARD and b0 > _NEG_GUARD) else NEG
                                u11 = t11 + b1 if (t11 > _NEG_GUARD and b1 > _NEG_GUARD) else NEG
                                beta_cur[1, s0, s1] = _lse2(u10, u11)
                else:
                    for g in range(G):
                        for s0 in range(n0):
                            for s1 in range(n1):
                                beta_cur[g, s0, s1] = ap_tmp[g, s0, s1]

    return post_loso_g, log_z_loso


@kernel(overloads=_OVERLOADS["_site_zone_fb_gauge_onthefly"], cache=True, nogil=True)
def _site_zone_fb_gauge_onthefly(
    kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
    alleles_z, flips_z, own_state_z, own_flip_z,
    gl_z, cohort_z, temper_z, eps_em, allele_misread,
    init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
    child_em_site, sb_local, tg_site,
    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
):
    """Exact cap-free O(W * n0 * n1 * G) checkpointed on-the-fly LOSO FB with per-gauge scaling & automatic log fallback."""
    W = gl_z.shape[0]
    S = alleles_z.shape[0]
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = init_log_g.shape[2]
    post_loso_g = np.zeros((W, n0, n1, G), dtype=np.float64)
    log_z_loso = np.full(W, NEG, dtype=np.float64)
    if W == 0 or n0 == 0 or n1 == 0 or G == 0:
        return post_loso_g, log_z_loso

    has_child = child_em_site.shape[0] > 0
    has_tg = G == 2 and tg_site.shape[0] > 0
    if W == 1:
        lb0 = sb_local[0] if has_child else np.int64(0)
        top = NEG
        for g in range(G):
            for s0 in range(n0):
                for s1 in range(n1):
                    av = init_log_g[s0, s1, g]
                    bv = end_log_g[s0, s1, g]
                    if av > _NEG_GUARD and bv > _NEG_GUARD:
                        vl = av + bv
                        if has_child:
                            ce = child_em_site[lb0, s0, s1, g]
                            if ce <= _NEG_GUARD:
                                continue
                            vl += ce
                        if vl > top:
                            top = vl
        if top > _NEG_GUARD:
            z_acc = 0.0
            for g in range(G):
                for s0 in range(n0):
                    for s1 in range(n1):
                        av = init_log_g[s0, s1, g]
                        bv = end_log_g[s0, s1, g]
                        if av > _NEG_GUARD and bv > _NEG_GUARD:
                            vl = av + bv
                            if has_child:
                                ce = child_em_site[lb0, s0, s1, g]
                                if ce <= _NEG_GUARD:
                                    continue
                                vl += ce
                            wl = math.exp(vl - top)
                            post_loso_g[0, s0, s1, g] = wl
                            z_acc += wl
            if z_acc > 0.0:
                log_z_loso[0] = top + math.log(z_acc)
                inv_z = 1.0 / z_acc
                for g in range(G):
                    for s0 in range(n0):
                        for s1 in range(n1):
                            post_loso_g[0, s0, s1, g] *= inv_z
        return post_loso_g, log_z_loso

    pi = np.zeros(S, dtype=np.float64)
    min_pi = 1.0
    has_zero_pi = False
    for l in range(S):
        if ldest[l] > _NEG_GUARD:
            p = math.exp(ldest[l])
            pi[l] = p
            if p < min_pi:
                min_pi = p
        else:
            has_zero_pi = True

    safe_linear = not has_zero_pi and math.isfinite(min_pi) and min_pi > 0.0
    if safe_linear:
        for e in range(W - 1):
            r_e = r_site[e]
            rho_e = rho_site[e]
            if not (0.0 < rho_e <= 1.0):
                safe_linear = False
                break
            if (kind0 == 1 or kind1 == 1) and not (0.0 < r_e <= 1.0):
                safe_linear = False
                break
            a_e = 0.0
            b_e = 0.0
            if kind0 == 1 or kind1 == 1:
                a_e, b_e = _failure_edge_params(d_site[e], failure_rate, failure_length)
            t0_min = 1.0
            if kind0 == 0:
                if S > 1:
                    t0_min = min(1.0 - rho_e + rho_e * min_pi, rho_e * min_pi)
            else:
                t0_min = min(
                    (1.0 - a_e) * min(1.0 - r_e, r_e),
                    a_e * min_pi,
                    0.5 * b_e,
                    (1.0 - b_e) * min(1.0 - rho_e + rho_e * min_pi, rho_e * min_pi),
                )
            t1_min = 1.0
            if kind1 == 0:
                if S > 1:
                    t1_min = min(1.0 - rho_e + rho_e * min_pi, rho_e * min_pi)
            else:
                t1_min = min(
                    (1.0 - a_e) * min(1.0 - r_e, r_e),
                    a_e * min_pi,
                    0.5 * b_e,
                    (1.0 - b_e) * min(1.0 - rho_e + rho_e * min_pi, rho_e * min_pi),
                )
            if not math.isfinite(t0_min * t1_min) or t0_min * t1_min < _LINEAR_TAU_FLOOR:
                safe_linear = False
                break

    if not safe_linear:
        return _site_zone_fb_gauge_onthefly_log(
            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
            alleles_z, flips_z, own_state_z, own_flip_z,
            gl_z, cohort_z, temper_z, eps_em, allele_misread,
            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
            child_em_site, sb_local, tg_site,
            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
        )

    e_dep = 1.0 - math.sqrt(1.0 - eps_em) if eps_em > 0.0 else 0.0
    a_keep = 1.0 - e_dep
    stride = _CHECKPOINT_STRIDE
    n_chk = (W + stride - 1) // stride
    c_buf = min(stride, W)

    chk_ap = np.empty((n_chk, G, n0, n1), dtype=np.float64)
    chk_scale = np.full((n_chk, G), NEG, dtype=np.float64)
    chunk_ap = np.empty((c_buf, G, n0, n1), dtype=np.float64)
    chunk_scale = np.full((c_buf, G), NEG, dtype=np.float64)
    chunk_em = np.zeros((c_buf, n0, n1), dtype=np.float64)
    chunk_flat = np.zeros(c_buf, dtype=np.bool_)

    alpha_cur = np.zeros((G, n0, n1), dtype=np.float64)
    ap_tmp = np.zeros((G, n0, n1), dtype=np.float64)
    ap_buf = np.zeros((G, n0, n1), dtype=np.float64)
    c_alpha = np.full(G, NEG, dtype=np.float64)
    c_step = np.full(G, NEG, dtype=np.float64)
    c_pred = np.full(G, NEG, dtype=np.float64)
    em_tile = np.zeros((n0, n1), dtype=np.float64)
    tmp_2d = np.empty((n0, n1), dtype=np.float64)
    rat_scratch = np.empty((S, S), dtype=np.float64)
    row0 = np.empty(S, dtype=np.float64)
    row1 = np.empty(S, dtype=np.float64)
    flip_loc = np.empty(S, dtype=np.float64)
    col_a = np.empty(n1, dtype=np.float64)
    col_b = np.empty(n1, dtype=np.float64)

    em0_ref = chunk_em[0] if n_chk == 1 else em_tile
    flat0 = _site_em_tile_inplace(
        em0_ref, rat_scratch, row0, row1, np.int64(0), kind0, kind1,
        p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
        alleles_z, flips_z, own_state_z, own_flip_z,
        gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, flip_loc,
        y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
    )
    if n_chk == 1:
        chunk_flat[0] = flat0
    lb0 = sb_local[0] if has_child else np.int64(0)
    any_alive0 = False
    for g in range(G):
        m0 = NEG
        for s0 in range(n0):
            for s1 in range(n1):
                iv = init_log_g[s0, s1, g]
                if iv > _NEG_GUARD:
                    v = iv if flat0 else iv + em0_ref[s0, s1]
                    if has_child:
                        ce = child_em_site[lb0, s0, s1, g]
                        if ce <= _NEG_GUARD:
                            continue
                        v += ce
                    if v > m0:
                        m0 = v
        if not math.isfinite(m0) or m0 <= _NEG_GUARD:
            c_alpha[g] = NEG
            for s0 in range(n0):
                for s1 in range(n1):
                    alpha_cur[g, s0, s1] = 0.0
            continue
        z0 = 0.0
        for s0 in range(n0):
            for s1 in range(n1):
                iv = init_log_g[s0, s1, g]
                if iv > _NEG_GUARD:
                    v = iv if flat0 else iv + em0_ref[s0, s1]
                    if has_child:
                        ce = child_em_site[lb0, s0, s1, g]
                        if ce <= _NEG_GUARD:
                            alpha_cur[g, s0, s1] = 0.0
                            continue
                        v += ce
                    w = math.exp(v - m0)
                    alpha_cur[g, s0, s1] = w
                    z0 += w
                else:
                    alpha_cur[g, s0, s1] = 0.0
        if not math.isfinite(z0) or z0 <= _LINEAR_Z_FLOOR:
            return _site_zone_fb_gauge_onthefly_log(
                kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                alleles_z, flips_z, own_state_z, own_flip_z,
                gl_z, cohort_z, temper_z, eps_em, allele_misread,
                init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                child_em_site, sb_local, tg_site,
                y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
            )
        inv_z = 1.0 / z0
        for s0 in range(n0):
            for s1 in range(n1):
                alpha_cur[g, s0, s1] *= inv_z
        c_alpha[g] = m0 + math.log(z0)
        any_alive0 = True
    if not any_alive0:
        return _site_zone_fb_gauge_onthefly_log(
            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
            alleles_z, flips_z, own_state_z, own_flip_z,
            gl_z, cohort_z, temper_z, eps_em, allele_misread,
            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
            child_em_site, sb_local, tg_site,
            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
        )
    alpha0_saved = alpha_cur.copy() if n_chk > 1 else alpha_cur
    c_alpha0_saved = c_alpha.copy()

    for i in range(1, W):
        e = i - 1
        r_e = r_site[e]
        rho_e = rho_site[e]
        a_e = 0.0
        b_e = 0.0
        if kind0 == 1 or kind1 == 1:
            a_e, b_e = _failure_edge_params(d_site[e], failure_rate, failure_length)
        for h in range(G):
            if c_alpha[h] > _NEG_GUARD:
                _step_lin_fwd_2d(alpha_cur[h], tmp_2d, ap_tmp[h], col_a, col_b, kind0, kind1, r_e, rho_e, a_e, b_e, pi)
                sa = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        sa += ap_tmp[h, s0, s1]
                if not math.isfinite(sa) or sa <= _LINEAR_Z_FLOOR:
                    return _site_zone_fb_gauge_onthefly_log(
                        kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                        alleles_z, flips_z, own_state_z, own_flip_z,
                        gl_z, cohort_z, temper_z, eps_em, allele_misread,
                        init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                        child_em_site, sb_local, tg_site,
                        y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                    )
                inv_sa = 1.0 / sa
                for s0 in range(n0):
                    for s1 in range(n1):
                        ap_tmp[h, s0, s1] *= inv_sa
                c_step[h] = c_alpha[h] + math.log(sa)
            else:
                c_step[h] = NEG

        if not has_tg:
            for g in range(G):
                c_pred[g] = c_step[g]
                if c_step[g] > _NEG_GUARD:
                    for s0 in range(n0):
                        for s1 in range(n1):
                            ap_buf[g, s0, s1] = ap_tmp[g, s0, s1]
                else:
                    for s0 in range(n0):
                        for s1 in range(n1):
                            ap_buf[g, s0, s1] = 0.0
        else:
            t00 = tg_site[e, 0, 0]
            t01 = tg_site[e, 0, 1]
            t10 = tg_site[e, 1, 0]
            t11 = tg_site[e, 1, 1]
            if t01 <= _NEG_GUARD and t10 <= _NEG_GUARD and t00 == 0.0 and t11 == 0.0:
                for g in range(2):
                    c_pred[g] = c_step[g]
                    if c_step[g] > _NEG_GUARD:
                        for s0 in range(n0):
                            for s1 in range(n1):
                                ap_buf[g, s0, s1] = ap_tmp[g, s0, s1]
                    else:
                        for s0 in range(n0):
                            for s1 in range(n1):
                                ap_buf[g, s0, s1] = 0.0
            else:
                for g in range(2):
                    tg0 = t00 if g == 0 else t01
                    tg1 = t10 if g == 0 else t11
                    l0 = c_step[0] + tg0 if (c_step[0] > _NEG_GUARD and tg0 > _NEG_GUARD) else NEG
                    l1 = c_step[1] + tg1 if (c_step[1] > _NEG_GUARD and tg1 > _NEG_GUARD) else NEG
                    lm = l0 if l0 >= l1 else l1
                    if lm <= _NEG_GUARD:
                        c_pred[g] = NEG
                        for s0 in range(n0):
                            for s1 in range(n1):
                                ap_buf[g, s0, s1] = 0.0
                    else:
                        w0 = math.exp(l0 - lm) if (l0 > _NEG_GUARD and (l0 - lm) > -745.0) else 0.0
                        w1 = math.exp(l1 - lm) if (l1 > _NEG_GUARD and (l1 - lm) > -745.0) else 0.0
                        wsum = w0 + w1
                        if not math.isfinite(wsum) or wsum <= _LINEAR_Z_FLOOR:
                            return _site_zone_fb_gauge_onthefly_log(
                                kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                                alleles_z, flips_z, own_state_z, own_flip_z,
                                gl_z, cohort_z, temper_z, eps_em, allele_misread,
                                init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                                child_em_site, sb_local, tg_site,
                                y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                            )
                        inv_w = 1.0 / wsum
                        w0 *= inv_w
                        w1 *= inv_w
                        c_pred[g] = lm + math.log(wsum)
                        for s0 in range(n0):
                            for s1 in range(n1):
                                val = 0.0
                                if w0 > 0.0:
                                    val += w0 * ap_tmp[0, s0, s1]
                                if w1 > 0.0:
                                    val += w1 * ap_tmp[1, s0, s1]
                                ap_buf[g, s0, s1] = val

        if n_chk == 1:
            chunk_ap[i] = ap_buf
            for g in range(G):
                chunk_scale[i, g] = c_pred[g]
        elif i % stride == 0:
            ci = i // stride
            chk_ap[ci] = ap_buf
            for g in range(G):
                chk_scale[ci, g] = c_pred[g]

        em_dst = chunk_em[i] if n_chk == 1 else em_tile
        flat_i = _site_em_tile_inplace(
            em_dst, rat_scratch, row0, row1, i, kind0, kind1,
            p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
            alleles_z, flips_z, own_state_z, own_flip_z,
            gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, flip_loc,
            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
        )
        if n_chk == 1:
            chunk_flat[i] = flat_i
        if flat_i and not has_child:
            for g in range(G):
                c_alpha[g] = c_pred[g]
                if c_pred[g] > _NEG_GUARD:
                    for s0 in range(n0):
                        for s1 in range(n1):
                            alpha_cur[g, s0, s1] = ap_buf[g, s0, s1]
                else:
                    for s0 in range(n0):
                        for s1 in range(n1):
                            alpha_cur[g, s0, s1] = 0.0
        else:
            lbi = sb_local[i] if has_child else np.int64(0)
            any_alive = False
            for g in range(G):
                if c_pred[g] <= _NEG_GUARD:
                    c_alpha[g] = NEG
                    for s0 in range(n0):
                        for s1 in range(n1):
                            alpha_cur[g, s0, s1] = 0.0
                    continue
                mg = NEG
                for s0 in range(n0):
                    for s1 in range(n1):
                        ev = 0.0 if flat_i else em_dst[s0, s1]
                        if has_child:
                            ce = child_em_site[lbi, s0, s1, g]
                            if ce <= _NEG_GUARD:
                                continue
                            ev += ce
                        if ev > mg:
                            mg = ev
                if not math.isfinite(mg) or mg <= _NEG_GUARD:
                    c_alpha[g] = NEG
                    for s0 in range(n0):
                        for s1 in range(n1):
                            alpha_cur[g, s0, s1] = 0.0
                    continue
                zg = 0.0
                for s0 in range(n0):
                    for s1 in range(n1):
                        ev = 0.0 if flat_i else em_dst[s0, s1]
                        if has_child:
                            ce = child_em_site[lbi, s0, s1, g]
                            if ce <= _NEG_GUARD:
                                alpha_cur[g, s0, s1] = 0.0
                                continue
                            ev += ce
                        w = ap_buf[g, s0, s1] * math.exp(ev - mg)
                        alpha_cur[g, s0, s1] = w
                        zg += w
                if not math.isfinite(zg) or (zg > 0.0 and zg <= _LINEAR_Z_FLOOR):
                    return _site_zone_fb_gauge_onthefly_log(
                        kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                        alleles_z, flips_z, own_state_z, own_flip_z,
                        gl_z, cohort_z, temper_z, eps_em, allele_misread,
                        init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                        child_em_site, sb_local, tg_site,
                        y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                    )
                if zg == 0.0:
                    c_alpha[g] = NEG
                    continue
                inv_z = 1.0 / zg
                for s0 in range(n0):
                    for s1 in range(n1):
                        alpha_cur[g, s0, s1] *= inv_z
                c_alpha[g] = c_pred[g] + mg + math.log(zg)
                any_alive = True
            if not any_alive:
                return _site_zone_fb_gauge_onthefly_log(
                    kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                    alleles_z, flips_z, own_state_z, own_flip_z,
                    gl_z, cohort_z, temper_z, eps_em, allele_misread,
                    init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                    child_em_site, sb_local, tg_site,
                    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                )

    beta_cur = np.zeros((G, n0, n1), dtype=np.float64)
    b_em = np.zeros((G, n0, n1), dtype=np.float64)
    c_beta = np.full(G, NEG, dtype=np.float64)
    d_b = np.full(G, NEG, dtype=np.float64)
    d_step = np.full(G, NEG, dtype=np.float64)
    mc_g = np.full(G, NEG, dtype=np.float64)
    lg_g = np.full(G, NEG, dtype=np.float64)

    for c in range(n_chk - 1, -1, -1):
        c_lo = c * stride
        c_hi = min(W, c_lo + stride)
        c_len = c_hi - c_lo

        if n_chk > 1:
            if c_lo == 0:
                chunk_flat[0] = flat0
                for g in range(G):
                    c_alpha[g] = c_alpha0_saved[g]
                    for s0 in range(n0):
                        for s1 in range(n1):
                            alpha_cur[g, s0, s1] = alpha0_saved[g, s0, s1]
            else:
                chunk_ap[0] = chk_ap[c]
                for g in range(G):
                    chunk_scale[0, g] = chk_scale[c, g]
                fl0 = _site_em_tile_inplace(
                    chunk_em[0], rat_scratch, row0, row1, c_lo, kind0, kind1,
                    p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                    alleles_z, flips_z, own_state_z, own_flip_z,
                    gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, flip_loc,
                    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                )
                chunk_flat[0] = fl0
                if fl0 and not has_child:
                    for g in range(G):
                        c_alpha[g] = chunk_scale[0, g]
                        if c_alpha[g] > _NEG_GUARD:
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    alpha_cur[g, s0, s1] = chunk_ap[0, g, s0, s1]
                        else:
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    alpha_cur[g, s0, s1] = 0.0
                else:
                    lb_c = sb_local[c_lo] if has_child else np.int64(0)
                    for g in range(G):
                        if chunk_scale[0, g] <= _NEG_GUARD:
                            c_alpha[g] = NEG
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    alpha_cur[g, s0, s1] = 0.0
                            continue
                        mg = NEG
                        for s0 in range(n0):
                            for s1 in range(n1):
                                ev = 0.0 if fl0 else chunk_em[0, s0, s1]
                                if has_child:
                                    ce = child_em_site[lb_c, s0, s1, g]
                                    if ce <= _NEG_GUARD:
                                        continue
                                    ev += ce
                                if ev > mg:
                                    mg = ev
                        if mg <= _NEG_GUARD:
                            c_alpha[g] = NEG
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    alpha_cur[g, s0, s1] = 0.0
                            continue
                        zg = 0.0
                        for s0 in range(n0):
                            for s1 in range(n1):
                                ev = 0.0 if fl0 else chunk_em[0, s0, s1]
                                if has_child:
                                    ce = child_em_site[lb_c, s0, s1, g]
                                    if ce <= _NEG_GUARD:
                                        alpha_cur[g, s0, s1] = 0.0
                                        continue
                                    ev += ce
                                w = chunk_ap[0, g, s0, s1] * math.exp(ev - mg)
                                alpha_cur[g, s0, s1] = w
                                zg += w
                        if zg <= 0.0:
                            c_alpha[g] = NEG
                            continue
                        inv_z = 1.0 / zg
                        for s0 in range(n0):
                            for s1 in range(n1):
                                alpha_cur[g, s0, s1] *= inv_z
                        c_alpha[g] = chunk_scale[0, g] + mg + math.log(zg)

            for k in range(1, c_len):
                gi = c_lo + k
                e = gi - 1
                r_e = r_site[e]
                rho_e = rho_site[e]
                a_e = 0.0
                b_e = 0.0
                if kind0 == 1 or kind1 == 1:
                    a_e, b_e = _failure_edge_params(d_site[e], failure_rate, failure_length)
                for h in range(G):
                    if c_alpha[h] > _NEG_GUARD:
                        _step_lin_fwd_2d(alpha_cur[h], tmp_2d, ap_tmp[h], col_a, col_b, kind0, kind1, r_e, rho_e, a_e, b_e, pi)
                        sa = 0.0
                        for s0 in range(n0):
                            for s1 in range(n1):
                                sa += ap_tmp[h, s0, s1]
                        inv_sa = 1.0 / sa
                        for s0 in range(n0):
                            for s1 in range(n1):
                                ap_tmp[h, s0, s1] *= inv_sa
                        c_step[h] = c_alpha[h] + math.log(sa)
                    else:
                        c_step[h] = NEG
                if not has_tg:
                    for g in range(G):
                        c_pred[g] = c_step[g]
                        if c_step[g] > _NEG_GUARD:
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    ap_buf[g, s0, s1] = ap_tmp[g, s0, s1]
                        else:
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    ap_buf[g, s0, s1] = 0.0
                else:
                    t00 = tg_site[e, 0, 0]
                    t01 = tg_site[e, 0, 1]
                    t10 = tg_site[e, 1, 0]
                    t11 = tg_site[e, 1, 1]
                    if t01 <= _NEG_GUARD and t10 <= _NEG_GUARD and t00 == 0.0 and t11 == 0.0:
                        for g in range(2):
                            c_pred[g] = c_step[g]
                            if c_step[g] > _NEG_GUARD:
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        ap_buf[g, s0, s1] = ap_tmp[g, s0, s1]
                            else:
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        ap_buf[g, s0, s1] = 0.0
                    else:
                        for g in range(2):
                            tg0 = t00 if g == 0 else t01
                            tg1 = t10 if g == 0 else t11
                            l0 = c_step[0] + tg0 if (c_step[0] > _NEG_GUARD and tg0 > _NEG_GUARD) else NEG
                            l1 = c_step[1] + tg1 if (c_step[1] > _NEG_GUARD and tg1 > _NEG_GUARD) else NEG
                            lm = l0 if l0 >= l1 else l1
                            if lm <= _NEG_GUARD:
                                c_pred[g] = NEG
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        ap_buf[g, s0, s1] = 0.0
                            else:
                                w0 = math.exp(l0 - lm) if (l0 > _NEG_GUARD and (l0 - lm) > -745.0) else 0.0
                                w1 = math.exp(l1 - lm) if (l1 > _NEG_GUARD and (l1 - lm) > -745.0) else 0.0
                                wsum = w0 + w1
                                inv_w = 1.0 / wsum
                                w0 *= inv_w
                                w1 *= inv_w
                                c_pred[g] = lm + math.log(wsum)
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        val = 0.0
                                        if w0 > 0.0:
                                            val += w0 * ap_tmp[0, s0, s1]
                                        if w1 > 0.0:
                                            val += w1 * ap_tmp[1, s0, s1]
                                        ap_buf[g, s0, s1] = val
                chunk_ap[k] = ap_buf
                for g in range(G):
                    chunk_scale[k, g] = c_pred[g]
                fl_k = _site_em_tile_inplace(
                    chunk_em[k], rat_scratch, row0, row1, gi, kind0, kind1,
                    p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                    alleles_z, flips_z, own_state_z, own_flip_z,
                    gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, flip_loc,
                    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                )
                chunk_flat[k] = fl_k
                if k + 1 < c_len:
                    if fl_k and not has_child:
                        for g in range(G):
                            c_alpha[g] = c_pred[g]
                            if c_pred[g] > _NEG_GUARD:
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        alpha_cur[g, s0, s1] = ap_buf[g, s0, s1]
                            else:
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        alpha_cur[g, s0, s1] = 0.0
                    else:
                        lbg = sb_local[gi] if has_child else np.int64(0)
                        for g in range(G):
                            if c_pred[g] <= _NEG_GUARD:
                                c_alpha[g] = NEG
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        alpha_cur[g, s0, s1] = 0.0
                                continue
                            mg = NEG
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    ev = 0.0 if fl_k else chunk_em[k, s0, s1]
                                    if has_child:
                                        ce = child_em_site[lbg, s0, s1, g]
                                        if ce <= _NEG_GUARD:
                                            continue
                                        ev += ce
                                    if ev > mg:
                                        mg = ev
                            if mg <= _NEG_GUARD:
                                c_alpha[g] = NEG
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        alpha_cur[g, s0, s1] = 0.0
                                continue
                            zg = 0.0
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    ev = 0.0 if fl_k else chunk_em[k, s0, s1]
                                    if has_child:
                                        ce = child_em_site[lbg, s0, s1, g]
                                        if ce <= _NEG_GUARD:
                                            alpha_cur[g, s0, s1] = 0.0
                                            continue
                                        ev += ce
                                    w = ap_buf[g, s0, s1] * math.exp(ev - mg)
                                    alpha_cur[g, s0, s1] = w
                                    zg += w
                            if zg <= 0.0:
                                c_alpha[g] = NEG
                                continue
                            inv_z = 1.0 / zg
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    alpha_cur[g, s0, s1] *= inv_z
                            c_alpha[g] = c_pred[g] + mg + math.log(zg)

        for k in range(c_len - 1, -1, -1):
            gi = c_lo + k
            lbg = sb_local[gi] if has_child else np.int64(0)
            if gi == W - 1:
                top = NEG
                for g in range(G):
                    c_ap = chunk_scale[k, g]
                    if c_ap <= _NEG_GUARD:
                        continue
                    for s0 in range(n0):
                        for s1 in range(n1):
                            apv = chunk_ap[k, g, s0, s1]
                            ev = end_log_g[s0, s1, g]
                            if apv > 0.0 and ev > _NEG_GUARD:
                                vl = c_ap + math.log(apv) + ev
                                if has_child:
                                    ce = child_em_site[lbg, s0, s1, g]
                                    if ce <= _NEG_GUARD:
                                        continue
                                    vl += ce
                                if vl > top:
                                    top = vl
                if top > _NEG_GUARD:
                    z_acc = 0.0
                    for g in range(G):
                        c_ap = chunk_scale[k, g]
                        if c_ap <= _NEG_GUARD:
                            continue
                        for s0 in range(n0):
                            for s1 in range(n1):
                                apv = chunk_ap[k, g, s0, s1]
                                ev = end_log_g[s0, s1, g]
                                if apv > 0.0 and ev > _NEG_GUARD:
                                    vl = c_ap + math.log(apv) + ev
                                    if has_child:
                                        ce = child_em_site[lbg, s0, s1, g]
                                        if ce <= _NEG_GUARD:
                                            continue
                                        vl += ce
                                    wl = math.exp(vl - top)
                                    post_loso_g[gi, s0, s1, g] = wl
                                    z_acc += wl
                    if z_acc > 0.0:
                        log_z_loso[gi] = top + math.log(z_acc)
                        inv_z = 1.0 / z_acc
                        for g in range(G):
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    post_loso_g[gi, s0, s1, g] *= inv_z

                fl_k = chunk_flat[k]
                any_b = False
                for g in range(G):
                    me = NEG
                    for s0 in range(n0):
                        for s1 in range(n1):
                            ev = end_log_g[s0, s1, g]
                            if ev > _NEG_GUARD:
                                v = ev if fl_k else ev + chunk_em[k, s0, s1]
                                if has_child:
                                    ce = child_em_site[lbg, s0, s1, g]
                                    if ce <= _NEG_GUARD:
                                        continue
                                    v += ce
                                if v > me:
                                    me = v
                    if not math.isfinite(me) or me <= _NEG_GUARD:
                        d_b[g] = NEG
                        for s0 in range(n0):
                            for s1 in range(n1):
                                b_em[g, s0, s1] = 0.0
                        continue
                    ze = 0.0
                    for s0 in range(n0):
                        for s1 in range(n1):
                            ev = end_log_g[s0, s1, g]
                            if ev > _NEG_GUARD:
                                v = ev if fl_k else ev + chunk_em[k, s0, s1]
                                if has_child:
                                    ce = child_em_site[lbg, s0, s1, g]
                                    if ce <= _NEG_GUARD:
                                        b_em[g, s0, s1] = 0.0
                                        continue
                                    v += ce
                                w = math.exp(v - me)
                                b_em[g, s0, s1] = w
                                ze += w
                            else:
                                b_em[g, s0, s1] = 0.0
                    if not math.isfinite(ze) or (ze > 0.0 and ze <= _LINEAR_Z_FLOOR):
                        return _site_zone_fb_gauge_onthefly_log(
                            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                            alleles_z, flips_z, own_state_z, own_flip_z,
                            gl_z, cohort_z, temper_z, eps_em, allele_misread,
                            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                            child_em_site, sb_local, tg_site,
                            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                        )
                    if ze == 0.0:
                        d_b[g] = NEG
                        continue
                    inv_z = 1.0 / ze
                    for s0 in range(n0):
                        for s1 in range(n1):
                            b_em[g, s0, s1] *= inv_z
                    d_b[g] = me + math.log(ze)
                    any_b = True
                if not any_b:
                    return _site_zone_fb_gauge_onthefly_log(
                        kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                        alleles_z, flips_z, own_state_z, own_flip_z,
                        gl_z, cohort_z, temper_z, eps_em, allele_misread,
                        init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                        child_em_site, sb_local, tg_site,
                        y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                    )
            elif gi == 0:
                top = NEG
                for g in range(G):
                    cb = c_beta[g]
                    if cb <= _NEG_GUARD:
                        continue
                    for s0 in range(n0):
                        for s1 in range(n1):
                            iv = init_log_g[s0, s1, g]
                            bv = beta_cur[g, s0, s1]
                            if iv > _NEG_GUARD and bv > 0.0:
                                vl = iv + cb + math.log(bv)
                                if has_child:
                                    ce = child_em_site[lbg, s0, s1, g]
                                    if ce <= _NEG_GUARD:
                                        continue
                                    vl += ce
                                if vl > top:
                                    top = vl
                if top > _NEG_GUARD:
                    z_acc = 0.0
                    for g in range(G):
                        cb = c_beta[g]
                        if cb <= _NEG_GUARD:
                            continue
                        for s0 in range(n0):
                            for s1 in range(n1):
                                iv = init_log_g[s0, s1, g]
                                bv = beta_cur[g, s0, s1]
                                if iv > _NEG_GUARD and bv > 0.0:
                                    vl = iv + cb + math.log(bv)
                                    if has_child:
                                        ce = child_em_site[lbg, s0, s1, g]
                                        if ce <= _NEG_GUARD:
                                            continue
                                        vl += ce
                                    wl = math.exp(vl - top)
                                    post_loso_g[0, s0, s1, g] = wl
                                    z_acc += wl
                    if z_acc > 0.0:
                        log_z_loso[0] = top + math.log(z_acc)
                        inv_z = 1.0 / z_acc
                        for g in range(G):
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    post_loso_g[0, s0, s1, g] *= inv_z
                continue
            else:
                if not has_child and G == 1:
                    z_acc = 0.0
                    for s0 in range(n0):
                        for s1 in range(n1):
                            wl = chunk_ap[k, 0, s0, s1] * beta_cur[0, s0, s1]
                            post_loso_g[gi, s0, s1, 0] = wl
                            z_acc += wl
                    if not math.isfinite(z_acc) or z_acc <= _LINEAR_Z_FLOOR:
                        return _site_zone_fb_gauge_onthefly_log(
                            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                            alleles_z, flips_z, own_state_z, own_flip_z,
                            gl_z, cohort_z, temper_z, eps_em, allele_misread,
                            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                            child_em_site, sb_local, tg_site,
                            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                        )
                    log_z_loso[gi] = chunk_scale[k, 0] + c_beta[0] + math.log(z_acc)
                    inv_z = 1.0 / z_acc
                    for s0 in range(n0):
                        for s1 in range(n1):
                            post_loso_g[gi, s0, s1, 0] *= inv_z
                else:
                    lm = NEG
                    for g in range(G):
                        if chunk_scale[k, g] > _NEG_GUARD and c_beta[g] > _NEG_GUARD:
                            if has_child:
                                m_c = NEG
                                for s0 in range(n0):
                                    for s1 in range(n1):
                                        ce = child_em_site[lbg, s0, s1, g]
                                        if ce > m_c:
                                            m_c = ce
                                mc_g[g] = m_c
                                lg_g[g] = chunk_scale[k, g] + c_beta[g] + m_c if m_c > _NEG_GUARD else NEG
                            else:
                                mc_g[g] = 0.0
                                lg_g[g] = chunk_scale[k, g] + c_beta[g]
                            if lg_g[g] > lm:
                                lm = lg_g[g]
                        else:
                            mc_g[g] = NEG
                            lg_g[g] = NEG
                    if lm <= _NEG_GUARD:
                        return _site_zone_fb_gauge_onthefly_log(
                            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                            alleles_z, flips_z, own_state_z, own_flip_z,
                            gl_z, cohort_z, temper_z, eps_em, allele_misread,
                            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                            child_em_site, sb_local, tg_site,
                            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                        )
                    z_acc = 0.0
                    for g in range(G):
                        if lg_g[g] > _NEG_GUARD and (lg_g[g] - lm) > -745.0:
                            wg = math.exp(lg_g[g] - lm)
                            m_c = mc_g[g]
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    if has_child:
                                        ce = child_em_site[lbg, s0, s1, g]
                                        if ce <= _NEG_GUARD:
                                            post_loso_g[gi, s0, s1, g] = 0.0
                                            continue
                                        wl = wg * chunk_ap[k, g, s0, s1] * beta_cur[g, s0, s1] * math.exp(ce - m_c)
                                    else:
                                        wl = wg * chunk_ap[k, g, s0, s1] * beta_cur[g, s0, s1]
                                    post_loso_g[gi, s0, s1, g] = wl
                                    z_acc += wl
                        else:
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    post_loso_g[gi, s0, s1, g] = 0.0
                    if not math.isfinite(z_acc) or z_acc <= _LINEAR_Z_FLOOR:
                        return _site_zone_fb_gauge_onthefly_log(
                            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                            alleles_z, flips_z, own_state_z, own_flip_z,
                            gl_z, cohort_z, temper_z, eps_em, allele_misread,
                            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                            child_em_site, sb_local, tg_site,
                            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                        )
                    log_z_loso[gi] = lm + math.log(z_acc)
                    inv_z = 1.0 / z_acc
                    for g in range(G):
                        for s0 in range(n0):
                            for s1 in range(n1):
                                post_loso_g[gi, s0, s1, g] *= inv_z

                fl_k = chunk_flat[k]
                if fl_k and not has_child:
                    for g in range(G):
                        d_b[g] = c_beta[g]
                        if c_beta[g] > _NEG_GUARD:
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    b_em[g, s0, s1] = beta_cur[g, s0, s1]
                        else:
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    b_em[g, s0, s1] = 0.0
                else:
                    any_b = False
                    for g in range(G):
                        if c_beta[g] <= _NEG_GUARD:
                            d_b[g] = NEG
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    b_em[g, s0, s1] = 0.0
                            continue
                        mg = NEG
                        for s0 in range(n0):
                            for s1 in range(n1):
                                ev = 0.0 if fl_k else chunk_em[k, s0, s1]
                                if has_child:
                                    ce = child_em_site[lbg, s0, s1, g]
                                    if ce <= _NEG_GUARD:
                                        continue
                                    ev += ce
                                if ev > mg:
                                    mg = ev
                        if not math.isfinite(mg) or mg <= _NEG_GUARD:
                            d_b[g] = NEG
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    b_em[g, s0, s1] = 0.0
                            continue
                        ze = 0.0
                        for s0 in range(n0):
                            for s1 in range(n1):
                                ev = 0.0 if fl_k else chunk_em[k, s0, s1]
                                if has_child:
                                    ce = child_em_site[lbg, s0, s1, g]
                                    if ce <= _NEG_GUARD:
                                        b_em[g, s0, s1] = 0.0
                                        continue
                                    ev += ce
                                w = beta_cur[g, s0, s1] * math.exp(ev - mg)
                                b_em[g, s0, s1] = w
                                ze += w
                        if not math.isfinite(ze) or (ze > 0.0 and ze <= _LINEAR_Z_FLOOR):
                            return _site_zone_fb_gauge_onthefly_log(
                                kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                                alleles_z, flips_z, own_state_z, own_flip_z,
                                gl_z, cohort_z, temper_z, eps_em, allele_misread,
                                init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                                child_em_site, sb_local, tg_site,
                                y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                            )
                        if ze == 0.0:
                            d_b[g] = NEG
                            continue
                        inv_z = 1.0 / ze
                        for s0 in range(n0):
                            for s1 in range(n1):
                                b_em[g, s0, s1] *= inv_z
                        d_b[g] = c_beta[g] + mg + math.log(ze)
                        any_b = True
                    if not any_b:
                        return _site_zone_fb_gauge_onthefly_log(
                            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                            alleles_z, flips_z, own_state_z, own_flip_z,
                            gl_z, cohort_z, temper_z, eps_em, allele_misread,
                            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                            child_em_site, sb_local, tg_site,
                            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                        )

            # Backward slot + gauge transition across edge e = gi - 1
            e = gi - 1
            r_e = r_site[e]
            rho_e = rho_site[e]
            a_e = 0.0
            b_e = 0.0
            if kind0 == 1 or kind1 == 1:
                a_e, b_e = _failure_edge_params(d_site[e], failure_rate, failure_length)
            for gp in range(G):
                if d_b[gp] > _NEG_GUARD:
                    _step_lin_bwd_2d(b_em[gp], tmp_2d, ap_tmp[gp], col_a, col_b, kind0, kind1, r_e, rho_e, a_e, b_e, pi)
                    sb = 0.0
                    for s0 in range(n0):
                        for s1 in range(n1):
                            sb += ap_tmp[gp, s0, s1]
                    if not math.isfinite(sb) or sb <= _LINEAR_Z_FLOOR:
                        return _site_zone_fb_gauge_onthefly_log(
                            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                            alleles_z, flips_z, own_state_z, own_flip_z,
                            gl_z, cohort_z, temper_z, eps_em, allele_misread,
                            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                            child_em_site, sb_local, tg_site,
                            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                        )
                    inv_s = 1.0 / sb
                    for s0 in range(n0):
                        for s1 in range(n1):
                            ap_tmp[gp, s0, s1] *= inv_s
                    d_step[gp] = d_b[gp] + math.log(sb)
                else:
                    d_step[gp] = NEG

            if not has_tg:
                for g in range(G):
                    c_beta[g] = d_step[g]
                    if d_step[g] > _NEG_GUARD:
                        for s0 in range(n0):
                            for s1 in range(n1):
                                beta_cur[g, s0, s1] = ap_tmp[g, s0, s1]
                    else:
                        for s0 in range(n0):
                            for s1 in range(n1):
                                beta_cur[g, s0, s1] = 0.0
            else:
                t00 = tg_site[e, 0, 0]
                t01 = tg_site[e, 0, 1]
                t10 = tg_site[e, 1, 0]
                t11 = tg_site[e, 1, 1]
                if t01 <= _NEG_GUARD and t10 <= _NEG_GUARD and t00 == 0.0 and t11 == 0.0:
                    for h in range(2):
                        c_beta[h] = d_step[h]
                        if d_step[h] > _NEG_GUARD:
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    beta_cur[h, s0, s1] = ap_tmp[h, s0, s1]
                        else:
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    beta_cur[h, s0, s1] = 0.0
                else:
                    for h in range(2):
                        tg0 = t00 if h == 0 else t10
                        tg1 = t01 if h == 0 else t11
                        l0 = d_step[0] + tg0 if (d_step[0] > _NEG_GUARD and tg0 > _NEG_GUARD) else NEG
                        l1 = d_step[1] + tg1 if (d_step[1] > _NEG_GUARD and tg1 > _NEG_GUARD) else NEG
                        lm = l0 if l0 >= l1 else l1
                        if lm <= _NEG_GUARD:
                            c_beta[h] = NEG
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    beta_cur[h, s0, s1] = 0.0
                        else:
                            w0 = math.exp(l0 - lm) if (l0 > _NEG_GUARD and (l0 - lm) > -745.0) else 0.0
                            w1 = math.exp(l1 - lm) if (l1 > _NEG_GUARD and (l1 - lm) > -745.0) else 0.0
                            wsum = w0 + w1
                            if not math.isfinite(wsum) or wsum <= _LINEAR_Z_FLOOR:
                                return _site_zone_fb_gauge_onthefly_log(
                                    kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                                    alleles_z, flips_z, own_state_z, own_flip_z,
                                    gl_z, cohort_z, temper_z, eps_em, allele_misread,
                                    init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
                                    child_em_site, sb_local, tg_site,
                                    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                                )
                            inv_w = 1.0 / wsum
                            w0 *= inv_w
                            w1 *= inv_w
                            c_beta[h] = lm + math.log(wsum)
                            for s0 in range(n0):
                                for s1 in range(n1):
                                    val = 0.0
                                    if w0 > 0.0:
                                        val += w0 * ap_tmp[0, s0, s1]
                                    if w1 > 0.0:
                                        val += w1 * ap_tmp[1, s0, s1]
                                    beta_cur[h, s0, s1] = val

    return post_loso_g, log_z_loso


def _onehot_parent_marginals(lab_site: np.ndarray, S: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert legacy integer parent label indices [W, n] into one-hot soft marginal matrices [W, S]."""
    W = lab_site.shape[0]
    h0 = np.zeros((W, S), dtype=np.float64)
    h1 = np.zeros((W, S), dtype=np.float64)
    if W > 0:
        rows = np.arange(W, dtype=np.int64)
        h0[rows, lab_site[:, 0]] = 1.0
        h1[rows, lab_site[:, 1]] = 1.0
    return h0, h1


def _site_zone_fb_onthefly_log(
    kind0, kind1, lab0_site, lab1_site, alleles_z, flips_z, own_state_z, own_flip_z,
    gl_z, cohort_z, temper_z, eps_em, allele_misread,
    init_log, end_log, r_site, d_site, failure_rate, failure_length, ldest,
):
    """Single-gauge compatibility adapter delegating to ``_site_zone_fb_gauge_onthefly_log``."""
    S = alleles_z.shape[0]
    p0_h0, p0_h1 = _onehot_parent_marginals(lab0_site, S) if kind0 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
    p1_h0, p1_h1 = _onehot_parent_marginals(lab1_site, S) if kind1 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
    init_g = np.require(init_log[:, :, None], dtype=np.float64, requirements=("C", "W"))
    end_g = np.require(end_log[:, :, None], dtype=np.float64, requirements=("C", "W"))
    r_w = np.require(r_site, dtype=np.float64, requirements=("C", "W"))
    post_g, lz = _site_zone_fb_gauge_onthefly_log(
        kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1,
        alleles_z, flips_z, own_state_z, own_flip_z,
        gl_z, cohort_z, temper_z, eps_em, allele_misread,
        init_g, end_g, r_w, r_w, d_site, failure_rate, failure_length, ldest,
        _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    return np.ascontiguousarray(post_g[:, :, :, 0], dtype=np.float64), lz


def _site_zone_fb_onthefly(
    kind0, kind1, lab0_site, lab1_site, alleles_z, flips_z, own_state_z, own_flip_z,
    gl_z, cohort_z, temper_z, eps_em, allele_misread,
    init_log, end_log, r_site, d_site, failure_rate, failure_length, ldest,
):
    """Single-gauge compatibility adapter delegating to ``_site_zone_fb_gauge_onthefly``."""
    S = alleles_z.shape[0]
    p0_h0, p0_h1 = _onehot_parent_marginals(lab0_site, S) if kind0 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
    p1_h0, p1_h1 = _onehot_parent_marginals(lab1_site, S) if kind1 == 1 else (_EMPTY_F2_W, _EMPTY_F2_W)
    init_g = np.require(init_log[:, :, None], dtype=np.float64, requirements=("C", "W"))
    end_g = np.require(end_log[:, :, None], dtype=np.float64, requirements=("C", "W"))
    r_w = np.require(r_site, dtype=np.float64, requirements=("C", "W"))
    post_g, lz = _site_zone_fb_gauge_onthefly(
        kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1,
        alleles_z, flips_z, own_state_z, own_flip_z,
        gl_z, cohort_z, temper_z, eps_em, allele_misread,
        init_g, end_g, r_w, r_w, d_site, failure_rate, failure_length, ldest,
        _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W,
        _EMPTY_I32_RO, _EMPTY_F2, _EMPTY_I32_2_RO, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0,
    )
    return np.ascontiguousarray(post_g[:, :, :, 0], dtype=np.float64), lz


def _interval_recomb(left_bp: float, right_bp: float, d_morgans: float, protected: Sequence[tuple[int, int]]) -> float:
    for start, end in protected:
        if right_bp >= start and left_bp <= end:
            return 0.5
    return float(np.clip(haldane_fraction(max(0.0, float(d_morgans))), MEIOSIS_SWITCH_MINIMUM, 0.5))


def _site_recomb_vector(
    pos_z: np.ndarray,
    cum_m_z: np.ndarray,
    protected: Sequence[tuple[int, int]],
) -> np.ndarray:
    d_m = np.maximum(0.0, np.diff(cum_m_z))
    r_site = np.clip(haldane_fraction(d_m), MEIOSIS_SWITCH_MINIMUM, 0.5)
    for start, end in protected:
        r_site[(pos_z[1:] >= start) & (pos_z[:-1] <= end)] = 0.5
    return np.ascontiguousarray(r_site, dtype=np.float64)


def _resolve_copy_switch_rate(model, refine: SwitchRefineContext) -> float:
    """Resolve painting's copying switch rate (Morgan^-1) from context or model.lmove / bin_distance_morgans."""
    if refine.copy_switch_rate is not None:
        rate = float(refine.copy_switch_rate)
        if math.isfinite(rate) and rate > 0.0:
            return rate
    d_m = np.asarray(refine.bin_distance_morgans, dtype=np.float64)
    if len(d_m) > 0 and model.lmove.shape[0] == len(d_m) and model.ldest.shape[0] > 0:
        best_l = int(np.argmax(model.ldest))
        if float(model.ldest[best_l]) > _NEG_GUARD:
            reset = np.exp(model.lmove[:, best_l] - model.ldest[best_l])
            valid = (d_m > 0.0) & np.isfinite(reset) & (reset > 0.0) & (reset < 1.0)
            if np.any(valid):
                rates = -np.log1p(-reset[valid]) / d_m[valid]
                rates = rates[np.isfinite(rates) & (rates > 0.0)]
                if len(rates) > 0:
                    return float(np.median(rates))
    return 1.0


def _interval_copy_reset(d_morgans: float, copy_rate: float) -> float:
    """Copying-process label reset probability over d_morgans (never forced to 0.5 on protected intervals)."""
    return float(
        np.clip(
            -math.expm1(-float(copy_rate) * max(0.0, float(d_morgans))),
            LABEL_SWITCH_MINIMUM,
            1.0 - LABEL_SWITCH_MINIMUM,
        )
    )


def _site_copy_reset_vector(cum_m_z: np.ndarray, copy_rate: float) -> np.ndarray:
    """Per-site-edge copying reset vector float64[W - 1] (never reset on protected meiosis intervals)."""
    d_m = np.maximum(0.0, np.diff(cum_m_z))
    rho_site = np.clip(
        -np.expm1(-float(copy_rate) * d_m),
        LABEL_SWITCH_MINIMUM,
        1.0 - LABEL_SWITCH_MINIMUM,
    )
    return np.ascontiguousarray(rho_site, dtype=np.float64)


def _temper_vector(
    pos_z: np.ndarray,
    gl_z: np.ndarray,
    sb_z: np.ndarray,
    bin_de_n: np.ndarray,
    carry_bp_n: float | None,
) -> np.ndarray:
    bd_t = np.ascontiguousarray(bin_de_n[sb_z], dtype=np.float64)
    if carry_bp_n is None:
        return bd_t
    rs_t = read_sharing_temper(pos_z, gl_z, float(carry_bp_n), SWITCH_ZONE_READ_CUTOFF_MULTIPLIER)
    return np.ascontiguousarray(np.maximum(bd_t, rs_t), dtype=np.float64)


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(lo), int(hi)) for lo, hi in zip(edges[0::2], edges[1::2], strict=True)]


def _logaddexp_scalar(a: float, b: float) -> float:
    hi, lo = (a, b) if a >= b else (b, a)
    if lo <= _NEG_GUARD:
        return hi
    return hi + math.log1p(math.exp(lo - hi))


def _logaddexp_arr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    hi = np.maximum(a, b)
    lo = np.minimum(a, b)
    return np.where(lo > _NEG_GUARD, hi + np.log1p(np.exp(np.clip(lo - hi, -700.0, 0.0))), hi)


def _gauge_product(tg: np.ndarray, start_bin: int, stop_bin: int) -> np.ndarray:
    """Exact 2x2 log-semiring product of ``tg[b]`` for ``b = max(1, start_bin) .. stop_bin``."""
    mat = np.array([[0.0, NEG], [NEG, 0.0]], dtype=np.float64)
    start = max(1, int(start_bin))
    stop = int(stop_bin)
    for b in range(start, stop + 1):
        tb = tg[b]
        nxt = np.full((2, 2), NEG, dtype=np.float64)
        for h in range(2):
            for g in range(2):
                v0 = mat[h, 0] + float(tb[0, g]) if mat[h, 0] > _NEG_GUARD and tb[0, g] > _NEG_GUARD else NEG
                v1 = mat[h, 1] + float(tb[1, g]) if mat[h, 1] > _NEG_GUARD and tb[1, g] > _NEG_GUARD else NEG
                nxt[h, g] = _logaddexp_scalar(v0, v1)
        mat = nxt
    return mat


def _extract_zone_child_factors(
    model,
    n: int,
    tables,
    lo_b: int,
    hi_b: int,
    s_lo: int,
    s_hi: int,
    site_bin: np.ndarray,
    bin_first: np.ndarray,
    bin_last: np.ndarray,
    init_prior: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-site descendant log-emissions ``child_em_site``, local bin indices ``sb_local``, and ``tg_site``."""
    n_bins_z = hi_b - lo_b + 1
    n0, n1 = tables.emissions.shape[1], tables.emissions.shape[2]
    child_em_site = np.zeros((n_bins_z, n0, n1, 2), dtype=np.float64)
    for lb, b in enumerate(range(lo_b, hi_b + 1)):
        w_b = int(bin_last[b] - bin_first[b])
        if w_b <= 0:
            continue
        l0 = tables.labels0[b]
        l1 = tables.labels1[b]
        own_e = np.ascontiguousarray(model.E[n, :, :, b][np.ix_(l0, l1)], dtype=np.float64)
        if b == 0 and init_prior is not None:
            own_e = np.where((own_e > _NEG_GUARD) & (init_prior > _NEG_GUARD), own_e + init_prior, NEG)
        inv_w = 1.0 / float(w_b)
        for g in range(2):
            em_b = tables.emissions[b, :, :, g]
            child_em_site[lb, :, :, g] = np.where(
                own_e > _NEG_GUARD,
                np.where(em_b > _NEG_GUARD, (em_b - own_e) * inv_w, NEG),
                0.0,
            )
    sb_z = site_bin[s_lo:s_hi]
    sb_local = np.ascontiguousarray(sb_z - lo_b, dtype=np.int64)
    W = s_hi - s_lo
    tg_site = np.full((max(0, W - 1), 2, 2), NEG, dtype=np.float64)
    if W > 1:
        tg_site[:, 0, 0] = 0.0
        tg_site[:, 1, 1] = 0.0
        cross = np.flatnonzero(sb_z[1:] != sb_z[:-1])
        for e in cross:
            tg_site[e] = _gauge_product(tables.gauge_transition, int(sb_z[e]) + 1, int(sb_z[e + 1]))
    return child_em_site, sb_local, tg_site


def _zone_gauge_boundaries(
    lo_b: int,
    hi_b: int,
    s_lo: int,
    s_hi: int,
    B: int,
    m: int,
    alpha: np.ndarray,
    beta: np.ndarray,
    emissions: np.ndarray,
    tg: np.ndarray,
    labels0: np.ndarray | None,
    labels1: np.ndarray | None,
    kind0: int,
    kind1: int,
    S: int,
    refine: SwitchRefineContext,
    failure_rate: float,
    failure_length: float,
    ldest: np.ndarray,
    *,
    init_prior: np.ndarray | None = None,
    copy_rate: float | None = None,
    b_first: int | None = None,
    b_last: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact O(n0 * n1 * G) gauge-coupled boundary messages ``(init_log_g, end_log_g)`` of shape ``[n0, n1, G]``.

    Steps left boundaries forward across ``(lo_b - 1 -> b_first)`` and right boundaries backward across
    ``(b_last -> hi_b + 1)`` using separate ``(r_meiosis, rho_copy)`` transitions and exact gauge matrices ``TG``.
    """
    n0 = S + 2 if kind0 == 1 else S
    n1 = S + 2 if kind1 == 1 else S
    G = alpha.shape[3]
    bf = int(lo_b) if b_first is None else int(b_first)
    bl = int(hi_b) if b_last is None else int(b_last)
    ldest_w = np.require(ldest, dtype=np.float64, requirements=("C", "W"))

    init_log_g = np.full((n0, n1, G), NEG, dtype=np.float64)
    end_log_g = np.full((n0, n1, G), NEG, dtype=np.float64)

    if lo_b > 0:
        labs0_l = labs1_l = None
        if labels0 is not None and labels1 is not None:
            labs0_l = np.require(labels0[lo_b - 1], dtype=np.int64, requirements=("C", "W"))
            labs1_l = np.require(labels1[lo_b - 1], dtype=np.int64, requirements=("C", "W"))
        if s_lo > 0:
            d_l = max(0.0, float(refine.site_cum_morgans[s_lo] - refine.site_cum_morgans[s_lo - 1]))
            r_l = _interval_recomb(
                float(refine.site_pos[s_lo - 1]),
                float(refine.site_pos[s_lo]),
                d_l,
                refine.protected,
            )
        else:
            if refine.bin_centers is not None:
                l_bp, r_bp = float(refine.bin_centers[lo_b - 1]), float(refine.bin_centers[lo_b])
            else:
                l_bp = r_bp = float(refine.site_pos[0])
            d_l = max(0.0, float(refine.bin_distance_morgans[lo_b - 1]))
            r_l = _interval_recomb(l_bp, r_bp, d_l, refine.protected)
        rho_l = _interval_copy_reset(d_l, copy_rate) if copy_rate is not None else r_l

        steps_l = []
        for h in range(G):
            a_slice = np.ascontiguousarray(alpha[lo_b - 1, :, :, h], dtype=np.float64)
            init_raw = _log_label_pair_message(a_slice, labs0_l, labs1_l, S) if labs0_l is not None and labs1_l is not None else a_slice
            steps_l.append(
                _boundary_step_log_dense(
                    init_raw, kind0, kind1, r_l, d_l, failure_rate, failure_length, ldest_w, False, rho_l
                )
            )
        if G == 1:
            init_log_g[:, :, 0] = steps_l[0]
        else:
            tg_l = _gauge_product(tg, lo_b, bf)
            for g in range(2):
                v0 = np.where((steps_l[0] > _NEG_GUARD) & (tg_l[0, g] > _NEG_GUARD), steps_l[0] + tg_l[0, g], NEG)
                v1 = np.where((steps_l[1] > _NEG_GUARD) & (tg_l[1, g] > _NEG_GUARD), steps_l[1] + tg_l[1, g], NEG)
                init_log_g[:, :, g] = _logaddexp_arr(v0, v1)
    else:
        base_init = (
            np.zeros((n0, n1), dtype=np.float64)
            if init_prior is None
            else np.ascontiguousarray(init_prior, dtype=np.float64)
        )
        if G == 1:
            init_log_g[:, :, 0] = base_init
        elif bf == 0:
            init_log_g[:, :, 0] = base_init
            init_log_g[:, :, 1] = NEG
        else:
            tg_l = _gauge_product(tg, 1, bf)
            for g in range(2):
                init_log_g[:, :, g] = np.where(
                    (base_init > _NEG_GUARD) & (tg_l[0, g] > _NEG_GUARD), base_init + tg_l[0, g], NEG
                )

    if hi_b + 1 < B:
        r_tot = np.ascontiguousarray(beta[hi_b + 1] + emissions[hi_b + 1], dtype=np.float64)
        labs0_r = labs1_r = None
        if labels0 is not None and labels1 is not None:
            labs0_r = np.require(labels0[hi_b + 1], dtype=np.int64, requirements=("C", "W"))
            labs1_r = np.require(labels1[hi_b + 1], dtype=np.int64, requirements=("C", "W"))
        if s_hi < m:
            d_r = max(0.0, float(refine.site_cum_morgans[s_hi] - refine.site_cum_morgans[s_hi - 1]))
            r_r = _interval_recomb(
                float(refine.site_pos[s_hi - 1]),
                float(refine.site_pos[s_hi]),
                d_r,
                refine.protected,
            )
        else:
            if refine.bin_centers is not None:
                l_bp, r_bp = float(refine.bin_centers[hi_b]), float(refine.bin_centers[hi_b + 1])
            else:
                l_bp = r_bp = float(refine.site_pos[m - 1])
            d_r = max(0.0, float(refine.bin_distance_morgans[hi_b]))
            r_r = _interval_recomb(l_bp, r_bp, d_r, refine.protected)
        rho_r = _interval_copy_reset(d_r, copy_rate) if copy_rate is not None else r_r

        steps_r = []
        for gp in range(G):
            r_slice = np.ascontiguousarray(r_tot[:, :, gp], dtype=np.float64)
            end_raw = _log_label_pair_message(r_slice, labs0_r, labs1_r, S) if labs0_r is not None and labs1_r is not None else r_slice
            steps_r.append(
                _boundary_step_log_dense(
                    end_raw, kind0, kind1, r_r, d_r, failure_rate, failure_length, ldest_w, True, rho_r
                )
            )
        if G == 1:
            end_log_g[:, :, 0] = steps_r[0]
        else:
            tg_r = _gauge_product(tg, bl + 1, hi_b + 1)
            for g in range(2):
                v0 = np.where((tg_r[g, 0] > _NEG_GUARD) & (steps_r[0] > _NEG_GUARD), tg_r[g, 0] + steps_r[0], NEG)
                v1 = np.where((tg_r[g, 1] > _NEG_GUARD) & (steps_r[1] > _NEG_GUARD), tg_r[g, 1] + steps_r[1], NEG)
                end_log_g[:, :, g] = _logaddexp_arr(v0, v1)
    else:
        if G == 1 or bl == hi_b:
            end_log_g[:, :, :] = 0.0
        else:
            tg_r = _gauge_product(tg, bl + 1, hi_b)
            for g in range(2):
                end_log_g[:, :, g] = _logaddexp_scalar(float(tg_r[g, 0]), float(tg_r[g, 1]))

    init_shift = float(np.max(init_log_g))
    if init_shift > _NEG_GUARD:
        init_log_g = np.where(init_log_g > _NEG_GUARD, init_log_g - init_shift, NEG)
    else:
        init_log_g = np.zeros((n0, n1, G), dtype=np.float64)
    end_shift = float(np.max(end_log_g))
    if end_shift > _NEG_GUARD:
        end_log_g = np.where(end_log_g > _NEG_GUARD, end_log_g - end_shift, NEG)
    else:
        end_log_g = np.zeros((n0, n1, G), dtype=np.float64)

    return np.ascontiguousarray(init_log_g, dtype=np.float64), np.ascontiguousarray(end_log_g, dtype=np.float64)


def _zone_sector_boundaries(
    lo_b: int,
    hi_b: int,
    s_lo: int,
    s_hi: int,
    B: int,
    m: int,
    alpha: np.ndarray,
    beta: np.ndarray,
    emissions: np.ndarray,
    tg: np.ndarray,
    labels0: np.ndarray | None,
    labels1: np.ndarray | None,
    kind0: int,
    kind1: int,
    S: int,
    refine: SwitchRefineContext,
    failure_rate: float,
    failure_length: float,
    ldest: np.ndarray,
    init_prior: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Single-gauge compatibility adapter delegating to ``_zone_gauge_boundaries``."""
    init_g, end_g = _zone_gauge_boundaries(
        lo_b, hi_b, s_lo, s_hi, B, m, alpha, beta, emissions, tg, labels0, labels1,
        kind0, kind1, S, refine, failure_rate, failure_length, ldest,
        init_prior=init_prior, copy_rate=None,
    )
    return [
        (np.ascontiguousarray(init_g[:, :, g], dtype=np.float64), np.ascontiguousarray(end_g[:, :, g], dtype=np.float64))
        for g in range(init_g.shape[2])
    ]


def _map_parent_homologues(model, parent_idx: int) -> ParentHomologues:
    """One-hot MAP parent homologue marginals fallback when a linked sample is refined without parent_states."""
    B, S = model.B, model.S
    h0 = np.zeros((B, S), dtype=np.float64)
    h1 = np.zeros((B, S), dtype=np.float64)
    b_idx = np.arange(B, dtype=np.int64)
    h0[b_idx, model.X[parent_idx, 0]] = 1.0
    h1[b_idx, model.X[parent_idx, 1]] = 1.0
    return ParentHomologues(h0, h1, {})


def orient_zone_slice_from_posts(
    z_gp_slice: np.ndarray,
    posts: np.ndarray,
    site_bin_slice: np.ndarray,
    set_breaks: Sequence[int],
) -> np.ndarray:
    """Project unordered site-level z_gp_slice[w, S, S] onto the anchored/framed orientation of ``posts``.

    Each bin ``b`` uses its own ``posts[b]`` orientation for every unordered pair ``{u, v}`` present in ``posts[b]``
    (``posts[b, u, v] + posts[b, v, u] > 1e-12``), preserving bin-local orientation and honest 50/50 unoriented bins.
    Any active unordered pair absent from ``posts[b]`` expands symmetrically outward ``d = 1, 2, ...`` across the
    same unbroken segment ``[seg_lo, seg_hi)`` (never crossing ``set_breaks``), summing ``posts[b - d] + posts[b + d]``
    until resolved (defaulting to 0.5 only if absent from the entire segment). Unanchored partitions
    (``posts[b].sum() <= 0``) stay strictly zero. Depends only on bin ``b``, ``posts``, and ``set_breaks`` so
    ``windowed=True`` and ``windowed=False`` are identical; strictly symmetric under chromosome reversal and 0/1 swap.
    """
    B, S, _ = posts.shape
    w = z_gp_slice.shape[0]
    if w == 0:
        return np.zeros((0, S, S), dtype=np.float64)
    idx = np.arange(S)
    breaks = tuple(sorted({int(c) for c in set_breaks if 0 < c < B}))
    bounds = (0, *breaks, B)
    out = np.zeros((w, S, S), dtype=np.float64)
    i = 0
    while i < w:
        b = int(site_bin_slice[i])
        j = i + 1
        while j < w and int(site_bin_slice[j]) == b:
            j += 1
        if posts[b].sum() > 0.0:
            chunk = z_gp_slice[i:j]
            w_sym = chunk + chunk.transpose(0, 2, 1)
            mat_b = posts[b]
            denom_b = mat_b + mat_b.T
            present = denom_b > 1e-12
            ratio = np.where(present, mat_b / np.maximum(denom_b, 1e-300), 0.5)
            unresolved = (~present) & (w_sym.max(axis=0) > 0.0)
            unresolved[idx, idx] = False
            if unresolved.any():
                seg_lo = 0
                seg_hi = B
                for left_b, right_b in zip(bounds[:-1], bounds[1:], strict=True):
                    if left_b <= b < right_b:
                        seg_lo, seg_hi = left_b, right_b
                        break
                max_d = max(b - seg_lo, seg_hi - 1 - b)
                for d in range(1, max_d + 1):
                    left_i = b - d
                    right_i = b + d
                    if left_i >= seg_lo and right_i < seg_hi:
                        mat_d = posts[left_i] + posts[right_i]
                    elif left_i >= seg_lo:
                        mat_d = posts[left_i]
                    else:
                        mat_d = posts[right_i]
                    denom_d = mat_d + mat_d.T
                    newly = unresolved & (denom_d > 1e-12)
                    if newly.any():
                        ratio[newly] = mat_d[newly] / denom_d[newly]
                        unresolved[newly] = False
                        if not unresolved.any():
                            break
            part = w_sym * ratio[None, :, :]
            part[:, idx, idx] = chunk[:, idx, idx]
            out[i:j] = part
        i = j
    return out


def refine_sample_posteriors(
    model,
    n: int,
    tables,
    alpha: np.ndarray,
    beta: np.ndarray,
    post_bin: np.ndarray,
    gposts: np.ndarray,
    flips: tuple[np.ndarray, np.ndarray, np.ndarray],
    site_bin: np.ndarray,
    site_alleles: np.ndarray,
    site_gl: np.ndarray,
    site_cohort,
    eps_em: float,
    allele_misread: float,
    refine: SwitchRefineContext,
    yield_ctx: PhaseYieldContext | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, np.ndarray]], ParentHomologues | None]:
    """Run B1 bin propagation + exact cap-free O(W * n0 * n1 * G) site-level switch-zone HMM for one sample n.

    Returns:
      - ``prop_bin``: float64[B, S, S] propagated bin-level label-pair posterior (transient to sample n's release)
      - ``zones``: list of ``(s_lo, s_hi, z_gp[W, S, S])`` sparse site-level posteriors on active switch/parent zones
      - ``parent_state``: compact ``ParentHomologues`` iff ``refine.return_parent_state`` is True, else None.
    """
    B, S = model.B, model.S
    m = len(site_bin)
    G = alpha.shape[3]
    kinds = tables.kinds
    kind0, kind1 = int(kinds[0]), int(kinds[1])
    linked = kind0 == 1 or kind1 == 1
    p0_state, p1_state = refine.parent_states
    if kind0 == 1 and p0_state is None:
        p0_state = _map_parent_homologues(model, int(model.par[n, 0]))
    if kind1 == 1 and p1_state is None:
        p1_state = _map_parent_homologues(model, int(model.par[n, 1]))

    # Step 1: Bin-level parent-uncertainty propagation (B1) in exact O(B * S^2)
    if linked:
        p0_h0 = p0_state.bin_hom0 if kind0 == 1 else _EMPTY_F2
        p0_h1 = p0_state.bin_hom1 if kind0 == 1 else _EMPTY_F2
        p1_h0 = p1_state.bin_hom0 if kind1 == 1 else _EMPTY_F2
        p1_h1 = p1_state.bin_hom1 if kind1 == 1 else _EMPTY_F2
        prop_bin = contract_bin_b1(post_bin, kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1, S)
    else:
        prop_bin = gposts

    my_bin_h0 = my_bin_h1 = None
    if refine.return_parent_state:
        if linked:
            my_bin_h0 = np.ascontiguousarray(prop_bin.sum(axis=2), dtype=np.float64)
            my_bin_h1 = np.ascontiguousarray(prop_bin.sum(axis=1), dtype=np.float64)
        else:
            my_bin_h0, my_bin_h1 = _unlinked_parent_bin_marginals(
                np.require(alpha, dtype=np.float64, requirements=("C", "W")),
                np.require(beta, dtype=np.float64, requirements=("C", "W")),
            )

    my_site_hom: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    zones: list[tuple[int, int, np.ndarray]] = []
    if B <= 1 or m == 0:
        parent_out = ParentHomologues(my_bin_h0, my_bin_h1, my_site_hom) if refine.return_parent_state else None
        return prop_bin, zones, parent_out

    bin_first, bin_last = refine.bin_first, refine.bin_last
    bin_site_counts = (bin_last - bin_first).astype(np.int64)
    flips_all, own_state_n, own_flip_n = flips
    pad = SWITCH_ZONE_PAD_BINS
    tv_thresh = SWITCH_ZONE_TV_THRESHOLD
    ldest_w = np.require(model.ldest, dtype=np.float64, requirements=("C", "W"))
    f_rate = float(model.config.failure_rate)
    f_len = float(model.config.failure_length)
    copy_rate = _resolve_copy_switch_rate(model, refine)

    y_active = yield_ctx is not None and not bool(yield_ctx.corrected[n])
    if y_active:
        y_slot_all = yield_ctx.table.site_slot
        y_rho_ro = _readonly_contiguous(yield_ctx.table.state_rho, np.float64)
        y_counts_ro = _readonly_contiguous(yield_ctx.counts_active[n], np.int32)
        y_err = min(max(float(yield_ctx.error[n]), _PROB_FLOOR), 1.0 - _PROB_FLOOR)
        y_het = float(yield_ctx.het[n])
        y_b_alt, y_b_ref = library_allele_balance(y_err, y_het)
        y_log_e = math.log(y_err)
        y_log_1me = math.log1p(-y_err)
        y_inv = float(yield_ctx.inverse)
    else:
        y_slot_all = None
        y_rho_ro = _EMPTY_F2
        y_counts_ro = _EMPTY_I32_2_RO
        y_err = y_log_e = y_log_1me = 0.0
        y_b_alt = y_b_ref = 0.5
        y_inv = 0.0

    if not linked:
        # Unlinked sample: trigger on MAP unordered switch or total-variation jump in symmetrised gposts
        sym_gp = 0.5 * (gposts + gposts.transpose(0, 2, 1))
        tv = 0.5 * np.abs(sym_gp[1:] - sym_gp[:-1]).sum(axis=(1, 2))
        map_x = model.X[n]
        u0 = np.minimum(map_x[0], map_x[1])
        u1 = np.maximum(map_x[0], map_x[1])
        map_sw = (u0[1:] != u0[:-1]) | (u1[1:] != u1[:-1])
        sw_edges = np.flatnonzero(map_sw | (tv > tv_thresh)) + 1
        in_zone = padded_switch_zone(
            sw_edges,
            B,
            refine.bin_distance_morgans,
            bin_site_counts,
            min_bins=pad,
            min_morgans=SWITCH_ZONE_PAD_MORGANS,
            min_sites=SWITCH_ZONE_PAD_MIN_SITES,
            max_sites=SWITCH_ZONE_PAD_MAX_SITES,
        )
        if in_zone.any():
            init_prior_u = None
            if in_zone[0]:
                init_prior_u = np.ascontiguousarray(
                    np.where(
                        (ldest_w[:, None] > _NEG_GUARD) & (ldest_w[None, :] > _NEG_GUARD),
                        ldest_w[:, None] + ldest_w[None, :],
                        NEG,
                    ),
                    dtype=np.float64,
                )
            for lo_b, hi_b_excl in _contiguous_runs(in_zone):
                hi_b = hi_b_excl - 1
                s_lo, s_hi = int(bin_first[lo_b]), int(bin_last[hi_b])
                W = s_hi - s_lo
                if W <= 0:
                    continue
                sb_z = site_bin[s_lo:s_hi]
                b_first_z, b_last_z = int(sb_z[0]), int(sb_z[-1])
                init_g, end_g = _zone_gauge_boundaries(
                    lo_b, hi_b, s_lo, s_hi, B, m, alpha, beta,
                    tables.emissions, tables.gauge_transition, tables.labels0, tables.labels1,
                    0, 0, S, refine, f_rate, f_len, ldest_w,
                    init_prior=init_prior_u if lo_b == 0 else None,
                    copy_rate=copy_rate,
                    b_first=b_first_z,
                    b_last=b_last_z,
                )
                if G == 2:
                    child_em_site, sb_local, tg_site = _extract_zone_child_factors(
                        model, n, tables, lo_b, hi_b, s_lo, s_hi, site_bin, bin_first, bin_last,
                        init_prior_u if lo_b == 0 else None,
                    )
                else:
                    child_em_site, sb_local, tg_site = _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W
                pos_z = np.require(refine.site_pos[s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
                gl_z = np.require(site_gl[s_lo:s_hi], dtype=np.float32, requirements=("C", "W"))
                coh_z = np.require(dosage_window(site_cohort, s_lo, s_hi), dtype=np.float64, requirements=("C", "W"))
                al_z = np.require(site_alleles[:, s_lo:s_hi], dtype=np.int8, requirements=("C", "W"))
                fl_z = np.require(flips_all[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
                os_z = np.require(own_state_n[:, s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
                of_z = np.require(own_flip_n[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
                temper_z = _temper_vector(pos_z, gl_z, sb_z, refine.bin_de, refine.carry_bp)
                cum_m_z = refine.site_cum_morgans[s_lo:s_hi]
                r_site = _site_recomb_vector(pos_z, cum_m_z, refine.protected)
                rho_site = _site_copy_reset_vector(cum_m_z, copy_rate)
                d_site = np.ascontiguousarray(np.maximum(0.0, np.diff(cum_m_z)), dtype=np.float64)
                y_slot_z = (
                    _readonly_contiguous(y_slot_all[s_lo:s_hi], np.int32)
                    if y_active and bool(np.any(y_slot_all[s_lo:s_hi] >= 0))
                    else _EMPTY_I32_RO
                )
                post_g, _ = _site_zone_fb_gauge_onthefly(
                    0, 0, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
                    al_z, fl_z, os_z, of_z, gl_z, coh_z, temper_z,
                    float(eps_em), float(allele_misread),
                    init_g, end_g, r_site, rho_site, d_site, f_rate, f_len, ldest_w,
                    child_em_site, sb_local, tg_site,
                    y_slot_z, y_rho_ro, y_counts_ro, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
                )
                z_gp = np.ascontiguousarray(post_g.sum(axis=3), dtype=np.float64)
                zones.append((s_lo, s_hi, z_gp))
                if refine.return_parent_state:
                    q_cf = (
                        post_g[:, :, :, 0] + post_g[:, :, :, 1].transpose(0, 2, 1)
                        if G == 2
                        else post_g[:, :, :, 0]
                    )
                    h0 = q_cf.sum(axis=2)
                    h1 = q_cf.sum(axis=1)
                    for b in range(lo_b, hi_b + 1):
                        b_lo_i = int(bin_first[b]) - s_lo
                        b_hi_i = int(bin_last[b]) - s_lo
                        if b_hi_i > b_lo_i:
                            my_site_hom[b] = (
                                np.ascontiguousarray(h0[b_lo_i:b_hi_i], dtype=np.float64),
                                np.ascontiguousarray(h1[b_lo_i:b_hi_i], dtype=np.float64),
                            )
        parent_out = ParentHomologues(my_bin_h0, my_bin_h1, my_site_hom) if refine.return_parent_state else None
        return prop_bin, zones, parent_out

    # Linked sample: own meiosis/free switch zones union parent site-level switch zones
    n0, n1 = post_bin.shape[1], post_bin.shape[2]
    cur0 = np.where(model.V[n, 0] < 2, model.V[n, 0], 2 + model.X[n, 0]) if kind0 == 1 else model.X[n, 0]
    cur1 = np.where(model.V[n, 1] < 2, model.V[n, 1], 2 + model.X[n, 1]) if kind1 == 1 else model.X[n, 1]
    own_sw = (cur0[1:] != cur0[:-1]) | (cur1[1:] != cur1[:-1])
    tv_state = 0.5 * np.abs(post_bin[1:] - post_bin[:-1]).sum(axis=(1, 2))
    sw_edges = np.flatnonzero(own_sw | (tv_state > tv_thresh)) + 1
    own_zone = padded_switch_zone(
        sw_edges,
        B,
        refine.bin_distance_morgans,
        bin_site_counts,
        min_bins=pad,
        min_morgans=SWITCH_ZONE_PAD_MORGANS,
        min_sites=SWITCH_ZONE_PAD_MIN_SITES,
        max_sites=SWITCH_ZONE_PAD_MAX_SITES,
    )

    par_zone = np.zeros(B, dtype=np.bool_)
    if kind0 == 1:
        for b in p0_state.site_hom:
            par_zone[b] = True
    if kind1 == 1:
        for b in p1_state.site_hom:
            par_zone[b] = True
    comb_zone = own_zone | par_zone
    if not comb_zone.any():
        parent_out = ParentHomologues(my_bin_h0, my_bin_h1, my_site_hom) if refine.return_parent_state else None
        return prop_bin, zones, parent_out

    own_post_by_bin: dict[int, np.ndarray] = {}
    if own_zone.any():
        init_prior_l = None
        if own_zone[0]:
            i0_vec = np.array(
                [slot_init(kind0, s0, model.init_copy, model.init_bottom, ldest_w) for s0 in range(n0)],
                dtype=np.float64,
            )
            i1_vec = np.array(
                [slot_init(kind1, s1, model.init_copy, model.init_bottom, ldest_w) for s1 in range(n1)],
                dtype=np.float64,
            )
            init_prior_l = np.ascontiguousarray(
                np.where(
                    (i0_vec[:, None] > _NEG_GUARD) & (i1_vec[None, :] > _NEG_GUARD),
                    i0_vec[:, None] + i1_vec[None, :],
                    NEG,
                ),
                dtype=np.float64,
            )
        for lo_b, hi_b_excl in _contiguous_runs(own_zone):
            hi_b = hi_b_excl - 1
            s_lo, s_hi = int(bin_first[lo_b]), int(bin_last[hi_b])
            W = s_hi - s_lo
            if W <= 0:
                continue
            sb_z = site_bin[s_lo:s_hi]
            b_first_z, b_last_z = int(sb_z[0]), int(sb_z[-1])
            init_g, end_g = _zone_gauge_boundaries(
                lo_b, hi_b, s_lo, s_hi, B, m, alpha, beta,
                tables.emissions, tables.gauge_transition, None, None,
                kind0, kind1, S, refine, f_rate, f_len, ldest_w,
                init_prior=init_prior_l if lo_b == 0 else None,
                copy_rate=copy_rate,
                b_first=b_first_z,
                b_last=b_last_z,
            )
            if G == 2:
                child_em_site, sb_local, tg_site = _extract_zone_child_factors(
                    model, n, tables, lo_b, hi_b, s_lo, s_hi, site_bin, bin_first, bin_last,
                    init_prior_l if lo_b == 0 else None,
                )
            else:
                child_em_site, sb_local, tg_site = _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W
            pos_z = np.require(refine.site_pos[s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
            gl_z = np.require(site_gl[s_lo:s_hi], dtype=np.float32, requirements=("C", "W"))
            coh_z = np.require(dosage_window(site_cohort, s_lo, s_hi), dtype=np.float64, requirements=("C", "W"))
            al_z = np.require(site_alleles[:, s_lo:s_hi], dtype=np.int8, requirements=("C", "W"))
            fl_z = np.require(flips_all[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
            os_z = np.require(own_state_n[:, s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
            of_z = np.require(own_flip_n[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
            temper_z = _temper_vector(pos_z, gl_z, sb_z, refine.bin_de, refine.carry_bp)

            p0_h0_z = np.empty((W, S), dtype=np.float64) if kind0 == 1 else _EMPTY_F2_W
            p0_h1_z = np.empty((W, S), dtype=np.float64) if kind0 == 1 else _EMPTY_F2_W
            p1_h0_z = np.empty((W, S), dtype=np.float64) if kind1 == 1 else _EMPTY_F2_W
            p1_h1_z = np.empty((W, S), dtype=np.float64) if kind1 == 1 else _EMPTY_F2_W
            for b in range(lo_b, hi_b + 1):
                b_lo_i = int(bin_first[b]) - s_lo
                b_hi_i = int(bin_last[b]) - s_lo
                if b_hi_i <= b_lo_i:
                    continue
                if kind0 == 1:
                    if b in p0_state.site_hom:
                        ph0, ph1 = p0_state.site_hom[b]
                        p0_h0_z[b_lo_i:b_hi_i] = ph0
                        p0_h1_z[b_lo_i:b_hi_i] = ph1
                    else:
                        p0_h0_z[b_lo_i:b_hi_i] = p0_state.bin_hom0[b][None, :]
                        p0_h1_z[b_lo_i:b_hi_i] = p0_state.bin_hom1[b][None, :]
                if kind1 == 1:
                    if b in p1_state.site_hom:
                        ph0, ph1 = p1_state.site_hom[b]
                        p1_h0_z[b_lo_i:b_hi_i] = ph0
                        p1_h1_z[b_lo_i:b_hi_i] = ph1
                    else:
                        p1_h0_z[b_lo_i:b_hi_i] = p1_state.bin_hom0[b][None, :]
                        p1_h1_z[b_lo_i:b_hi_i] = p1_state.bin_hom1[b][None, :]

            cum_m_z = refine.site_cum_morgans[s_lo:s_hi]
            r_site = _site_recomb_vector(pos_z, cum_m_z, refine.protected)
            rho_site = _site_copy_reset_vector(cum_m_z, copy_rate)
            d_site = np.ascontiguousarray(np.maximum(0.0, np.diff(cum_m_z)), dtype=np.float64)
            y_slot_z = (
                _readonly_contiguous(y_slot_all[s_lo:s_hi], np.int32)
                if y_active and bool(np.any(y_slot_all[s_lo:s_hi] >= 0))
                else _EMPTY_I32_RO
            )
            post_s_g, _ = _site_zone_fb_gauge_onthefly(
                kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
                al_z, fl_z, os_z, of_z, gl_z, coh_z, temper_z,
                float(eps_em), float(allele_misread),
                init_g, end_g, r_site, rho_site, d_site, f_rate, f_len, ldest_w,
                child_em_site, sb_local, tg_site,
                y_slot_z, y_rho_ro, y_counts_ro, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
            )
            post_s_loso = np.ascontiguousarray(post_s_g.sum(axis=3), dtype=np.float64)
            for b in range(lo_b, hi_b + 1):
                b_lo_i = int(bin_first[b]) - s_lo
                b_hi_i = int(bin_last[b]) - s_lo
                if b_hi_i > b_lo_i:
                    own_post_by_bin[b] = np.ascontiguousarray(post_s_loso[b_lo_i:b_hi_i], dtype=np.float64)

    for lo_b, hi_b_excl in _contiguous_runs(comb_zone):
        hi_b = hi_b_excl - 1
        s_lo, s_hi = int(bin_first[lo_b]), int(bin_last[hi_b])
        W = s_hi - s_lo
        if W <= 0:
            continue
        z_gp = np.zeros((W, S, S), dtype=np.float64)
        for b in range(lo_b, hi_b + 1):
            b_lo_i = int(bin_first[b]) - s_lo
            b_hi_i = int(bin_last[b]) - s_lo
            wb = b_hi_i - b_lo_i
            if wb <= 0:
                continue
            if kind0 == 1:
                if b in p0_state.site_hom:
                    q0_h0, q0_h1 = p0_state.site_hom[b]
                    q0_site = True
                else:
                    q0_h0 = p0_state.bin_hom0[b : b + 1]
                    q0_h1 = p0_state.bin_hom1[b : b + 1]
                    q0_site = False
            else:
                q0_h0, q0_h1, q0_site = _EMPTY_F2, _EMPTY_F2, False

            if kind1 == 1:
                if b in p1_state.site_hom:
                    q1_h0, q1_h1 = p1_state.site_hom[b]
                    q1_site = True
                else:
                    q1_h0 = p1_state.bin_hom0[b : b + 1]
                    q1_h1 = p1_state.bin_hom1[b : b + 1]
                    q1_site = False
            else:
                q1_h0, q1_h1, q1_site = _EMPTY_F2, _EMPTY_F2, False

            if b in own_post_by_bin:
                contract_site_zone_meiosis(
                    z_gp, b_lo_i, own_post_by_bin[b], kind0, kind1,
                    q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, S,
                )
            else:
                contract_site_zone_bin_const(
                    z_gp, b_lo_i, post_bin[b], kind0, kind1,
                    q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, wb, S,
                )
        zones.append((s_lo, s_hi, z_gp))
        if refine.return_parent_state:
            h0 = z_gp.sum(axis=2)
            h1 = z_gp.sum(axis=1)
            for b in range(lo_b, hi_b + 1):
                b_lo_i = int(bin_first[b]) - s_lo
                b_hi_i = int(bin_last[b]) - s_lo
                if b_hi_i > b_lo_i:
                    my_site_hom[b] = (
                        np.ascontiguousarray(h0[b_lo_i:b_hi_i], dtype=np.float64),
                        np.ascontiguousarray(h1[b_lo_i:b_hi_i], dtype=np.float64),
                    )

    parent_out = ParentHomologues(my_bin_h0, my_bin_h1, my_site_hom) if refine.return_parent_state else None
    return prop_bin, zones, parent_out


__all__ = [
    "CalibrationReference",
    "ParentHomologues",
    "SwitchRefineContext",
    "component_site_morgans",
    "contract_bin_b1",
    "contract_site_zone_bin_const",
    "contract_site_zone_meiosis",
    "extract_carry_bp",
    "interior_bin_mask",
    "interior_release_epsilon",
    "orient_zone_slice_from_posts",
    "padded_switch_zone",
    "read_sharing_temper",
    "refine_sample_posteriors",
    "topological_waves",
]
