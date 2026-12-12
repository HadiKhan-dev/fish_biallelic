"""Post-solve topological parent-uncertainty propagation, site-level switch-zone HMM, and interior departure calibration.

Purely downstream inside family_phase (after both LabelModel solves converge; zero upstream feedback):
  1. Per-contig interior departure calibration (``interior_release_epsilon``): filters painting's already-saved
     reference cells to interior bins at least ``INTERIOR_SWITCH_DISTANCE`` bins from every unordered MAP pair switch
     edge in either solve, deterministically strided to at most ``CAL_REF_MAX_CELLS`` cells, and solves the 1-D
     strictly concave common-rate likelihood at painting's saved allele-misread rate.
  2. Topological bin-level parent-uncertainty propagation (B1, ``contract_bin_b1``): propagates each parent's
     gauge-aligned homologue label marginals into its linked children in exact O(B * S^2) per sample without
     materialising [N, B, S, S].
  3. Sparse site-level switch-zone HMM (A1 + topological site propagation, ``refine_sample_posteriors``): localises
     recombination breakpoints within switch and high-TV bins using leave-one-site-out forward-backward posteriors
     with capped read-sharing tempering ``min(bin_de, de_read_sharing)`` and propagates parent site-level marginals
     down topological generation waves W_0, W_1, ....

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
from ..shared.observation import misread_unordered
from ..shared.recombination import haldane_fraction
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
    MEIOSIS_SWITCH_MINIMUM,
    NOT_COPY_TRANSITION_MINIMUM,
    SWITCH_ZONE_ACTIVE_MASS,
    SWITCH_ZONE_MAX_STATES,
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
# Relative tie band across SWITCH_ZONE_MAX_STATES: ~10^6x above ULP/swap drift and far below real posterior gaps,
# ensuring truncation never splits a tie/near-tie tier by arbitrary state-index order.
_ACTIVE_PAIR_TIE_REL = 1e-6

_F = types.float64
_I = types.int64
_B = types.boolean
_I8 = types.int8
_F1 = types.Array(_F, 1, "C", False, aligned=True)
_F2 = types.Array(_F, 2, "C", False, aligned=True)
_F2_RO = types.Array(_F, 2, "C", True, aligned=True)
_F3 = types.Array(_F, 3, "C", False, aligned=True)
_F32_2 = types.Array(types.float32, 2, "C", False, aligned=True)
_I1 = types.Array(_I, 1, "C", False, aligned=True)
_I1_RO = types.Array(_I, 1, "C", True, aligned=True)
_I32_1_RO = types.Array(types.int32, 1, "C", True, aligned=True)
_I2 = types.Array(_I, 2, "C", False, aligned=True)
_I8_2 = types.Array(_I8, 2, "C", False, aligned=True)
_B2 = types.Array(_B, 2, "C", False, aligned=True)

_EMPTY_F2 = np.empty((0, 0), dtype=np.float64)
_EMPTY_F2.setflags(write=False)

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
    "align_parent_homologues": tuple(
        (
            _F3,
            types.Array(_I, 1, "C", readonly=ro, aligned=True),
            types.Array(_I, 1, "C", readonly=ro, aligned=True),
        )
        for ro in (False, True)
    ),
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
            _I1,
            _I1,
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
        )
        for ro0 in (False, True)
        for ro1 in (False, True)
    ),
    "_is_flat_gl": ((_F, _F, _F),),
    "read_sharing_temper": ((_I1, _F32_2, _F, _F),),
    "_log_label_pair_message": ((_F2, _I1, _I1, _I),),
    "_boundary_step_log": ((_F1, _I1, _I1, _F, _I, _I),),
    "_linked_slot_log_trans": ((_I, _I, _I, _F, _F, _F, _F, _F, _F, _F, _F, _F1),),
    "_boundary_step_log_linked": ((_F1, _I1, _I1, _F, _F, _I, _I, _F, _F, _F1, _B),),
    "_site_pair_loglik": ((_I8, _I8, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F, _F),),
    "_build_zone_emissions": ((_I1, _I1, _I8_2, _F2, _I2, _F2, _F32_2, _F2, _F1, _F, _F),),
    "_build_meiosis_zone_emissions": ((_I1, _I1, _I2, _I2, _I8_2, _F2, _I2, _F2, _F32_2, _F2, _F1, _F, _F),),
    "_site_zone_fb_em": ((_F2, _I1, _I1, _F1, _F1, _F1, _F1, _I, _I),),
    "_site_zone_fb_em_linked": ((_F2, _I1, _I1, _F1, _F1, _F1, _F1, _I, _I, _F, _F, _F1),),
    "_scatter_zone_posteriors": ((_I1, _I1, _F2, _I),),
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


@kernel(overloads=_OVERLOADS["align_parent_homologues"], cache=True, nogil=True)
def align_parent_homologues(gp_arr, map_x0, map_x1):
    """Gauge-aligned homologue label marginals (hom0[T, S], hom1[T, S]) aligned to parent MAP (map_x0, map_x1).

    Assigns unordered pair mass w(u, v) + w(v, u) to the orientation matching more of (map_x0[t], map_x1[t]),
    preserving ordered mass on ties. Strictly 0/1-swap invariant.
    """
    T = gp_arr.shape[0]
    S = gp_arr.shape[1]
    hom0 = np.zeros((T, S), dtype=np.float64)
    hom1 = np.zeros((T, S), dtype=np.float64)
    for t in range(T):
        a_map = map_x0[t]
        c_map = map_x1[t]
        for u in range(S):
            w = gp_arr[t, u, u]
            if w > 0.0:
                hom0[t, u] += w
                hom1[t, u] += w
            for v in range(u + 1, S):
                w_uv = gp_arr[t, u, v]
                w_vu = gp_arr[t, v, u]
                w_tot = w_uv + w_vu
                if w_tot <= 0.0:
                    continue
                match_uv = (1 if u == a_map else 0) + (1 if v == c_map else 0)
                match_vu = (1 if v == a_map else 0) + (1 if u == c_map else 0)
                if match_uv > match_vu:
                    hom0[t, u] += w_tot
                    hom1[t, v] += w_tot
                elif match_vu > match_uv:
                    hom0[t, v] += w_tot
                    hom1[t, u] += w_tot
                else:
                    hom0[t, u] += w_uv
                    hom1[t, v] += w_uv
                    hom0[t, v] += w_vu
                    hom1[t, u] += w_vu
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
    z_gp, out_offset, ps0, ps1, post_w, kind0, kind1, p0_h0, p0_h1, p0_is_site, p1_h0, p1_h1, p1_is_site, S
):
    """Sparse O(wb * M * S^2) contraction of site-level meiosis posterior post_w[wb, M] with site-level parent Q."""
    wb, M = post_w.shape
    off0 = 2 if kind0 == 1 else 0
    off1 = 2 if kind1 == 1 else 0
    for i in range(wb):
        dst = out_offset + i
        r0 = i if p0_is_site else 0
        r1 = i if p1_is_site else 0
        for m_idx in range(M):
            w = post_w[i, m_idx]
            if w == 0.0:
                continue
            s0 = ps0[m_idx]
            s1 = ps1[m_idx]
            c0 = kind0 == 1 and s0 < 2
            c1 = kind1 == 1 and s1 < 2
            if not c0 and not c1:
                z_gp[dst, s0 - off0, s1 - off1] += w
            elif c0 and not c1:
                l1 = s1 - off1
                if s0 == 0:
                    for l0 in range(S):
                        z_gp[dst, l0, l1] += w * p0_h0[r0, l0]
                else:
                    for l0 in range(S):
                        z_gp[dst, l0, l1] += w * p0_h1[r0, l0]
            elif not c0 and c1:
                l0 = s0 - off0
                if s1 == 0:
                    for l1 in range(S):
                        z_gp[dst, l0, l1] += w * p1_h0[r1, l1]
                else:
                    for l1 in range(S):
                        z_gp[dst, l0, l1] += w * p1_h1[r1, l1]
            else:
                for l0 in range(S):
                    q0 = p0_h0[r0, l0] if s0 == 0 else p0_h1[r0, l0]
                    w0 = w * q0
                    if w0 == 0.0:
                        continue
                    if s1 == 0:
                        for l1 in range(S):
                            z_gp[dst, l0, l1] += w0 * p1_h0[r1, l1]
                    else:
                        for l1 in range(S):
                            z_gp[dst, l0, l1] += w0 * p1_h1[r1, l1]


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

    Returns >= 1.0 everywhere; equals 1.0 exactly when carry_bp <= 0.0 or markers are widely spaced.
    """
    W = len(pos_z)
    out = np.ones(W, dtype=np.float64)
    if carry_bp <= 0.0 or W <= 1:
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


@kernel(overloads=_OVERLOADS["_boundary_step_log"], cache=True, nogil=True)
def _boundary_step_log(raw_log, px, py, r_edge, n_dest0, n_dest1):
    """Single-edge log-transition step for boundary messages init_log / end_log with per-slot destination counts."""
    M = len(px)
    out = np.full(M, NEG, dtype=np.float64)
    ls = math.log1p(-r_edge)
    lr0 = math.log(r_edge) - math.log(max(1.0, float(n_dest0 - 1)))
    lr1 = math.log(r_edge) - math.log(max(1.0, float(n_dest1 - 1)))
    t00 = ls + ls
    t10 = lr0 + ls
    t01 = ls + lr1
    t11 = lr0 + lr1
    for b_i in range(M):
        acc = NEG
        bx = px[b_i]
        by = py[b_i]
        for a_i in range(M):
            if raw_log[a_i] <= _NEG_GUARD:
                continue
            c0 = px[a_i] != bx
            c1 = py[a_i] != by
            if not c0:
                tr = t00 if not c1 else t01
            else:
                tr = t10 if not c1 else t11
            v = raw_log[a_i] + tr
            if v > acc:
                acc = v + math.log1p(math.exp(acc - v)) if acc > _NEG_GUARD else v
            elif v > _NEG_GUARD:
                acc = acc + math.log1p(math.exp(v - acc))
        out[b_i] = acc
    return out


@kernel(overloads=_OVERLOADS["_linked_slot_log_trans"], cache=True, inline="always", nogil=True)
def _linked_slot_log_trans(kind, s, t, r_edge, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest):
    """Exact log P(source s -> t) for one homologue slot.

    For a linked slot (``kind == 1``), matches ``kernels.slot_log_transition`` (at ``reset = r_edge`` with destination
    law ``ldest``). For the free slot of a half-linked sample (``kind == 0``), uses uniform ``r_edge / (S - 1)``
    off-diagonal transitions (consistent with unlinked ``_site_zone_fb_em``) rather than ``ldest``-weighted free
    transitions.
    """
    if kind == 0:
        return mstay if s == t else lr_free
    if s < 2:
        if t < 2:
            return astay + (mstay if s == t else mmove)
        lt = ldest[t - 2]
        return ain + lt if (ain > _NEG_GUARD and lt > _NEG_GUARD) else NEG
    if t >= 2:
        if bstay <= _NEG_GUARD:
            return NEG
        lt = ldest[t - 2]
        if s == t:
            pi_t = math.exp(lt) if lt > _NEG_GUARD else 0.0
            return bstay + math.log1p(-r_edge * (1.0 - pi_t))
        return bstay + mmove + lt if lt > _NEG_GUARD else NEG
    return bout + _LOG_HALF if bout > _NEG_GUARD else NEG


@kernel(overloads=_OVERLOADS["_boundary_step_log_linked"], cache=True, nogil=True)
def _boundary_step_log_linked(
    raw_log, px, py, r_edge, d_edge, kind0, kind1, failure_rate, failure_length, ldest, backward
):
    """Single-edge log-transition step for linked/half-linked boundary messages using the exact non-copy failure law.

    When ``backward`` is False (left boundary), advances ``raw_log`` forward:
        out[b] = logsumexp_a (raw_log[a] + log P(a -> b)).
    When ``backward`` is True (right boundary), advances ``raw_log`` backward:
        out[a] = logsumexp_b (log P(a -> b) + raw_log[b]).
    """
    M = len(px)
    S = len(ldest)
    out = np.full(M, NEG, dtype=np.float64)
    mstay = math.log1p(-r_edge)
    mmove = math.log(r_edge)
    lr_free = mmove - math.log(max(1.0, float(S - 1)))
    lam = failure_rate
    mu = 1.0 / failure_length
    rate_sum = lam + mu
    share = lam / rate_sum
    z = -math.expm1(-rate_sum * d_edge)
    if z < NOT_COPY_TRANSITION_MINIMUM:
        z = NOT_COPY_TRANSITION_MINIMUM
    alpha = share * z
    if alpha >= _ONE_MINUS_EPS:
        alpha = _ONE_MINUS_EPS
    beta = (1.0 - share) * z
    if beta >= _ONE_MINUS_EPS:
        beta = _ONE_MINUS_EPS
    ain = math.log(alpha) if alpha > 0.0 else NEG
    astay = math.log1p(-alpha) if alpha > 0.0 else 0.0
    bout = math.log(beta) if beta > 0.0 else NEG
    bstay = math.log1p(-beta) if beta > 0.0 else 0.0
    if not backward:
        for b_i in range(M):
            acc = NEG
            bx = px[b_i]
            by = py[b_i]
            for a_i in range(M):
                rv = raw_log[a_i]
                if rv <= _NEG_GUARD:
                    continue
                tr0 = _linked_slot_log_trans(
                    kind0, px[a_i], bx, r_edge, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest
                )
                tr1 = _linked_slot_log_trans(
                    kind1, py[a_i], by, r_edge, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest
                )
                if tr0 <= _NEG_GUARD or tr1 <= _NEG_GUARD:
                    continue
                v = rv + tr0 + tr1
                if v > acc:
                    acc = v + math.log1p(math.exp(acc - v)) if acc > _NEG_GUARD else v
                elif v > _NEG_GUARD:
                    acc = acc + math.log1p(math.exp(v - acc))
            out[b_i] = acc
    else:
        for a_i in range(M):
            acc = NEG
            ax = px[a_i]
            ay = py[a_i]
            for b_i in range(M):
                rv = raw_log[b_i]
                if rv <= _NEG_GUARD:
                    continue
                tr0 = _linked_slot_log_trans(
                    kind0, ax, px[b_i], r_edge, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest
                )
                tr1 = _linked_slot_log_trans(
                    kind1, ay, py[b_i], r_edge, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest
                )
                if tr0 <= _NEG_GUARD or tr1 <= _NEG_GUARD:
                    continue
                v = tr0 + tr1 + rv
                if v > acc:
                    acc = v + math.log1p(math.exp(acc - v)) if acc > _NEG_GUARD else v
                elif v > _NEG_GUARD:
                    acc = acc + math.log1p(math.exp(v - acc))
            out[a_i] = acc
    return out


@kernel(overloads=_OVERLOADS["_site_pair_loglik"], cache=True, inline="always", nogil=True)
def _site_pair_loglik(
    ax, ay, dx, dy, g0, g1, g2, t0, t1, t2, pi0, pi1, bg, a_keep, e_dep, allele_misread
):
    """Centred site log-likelihood under ordered label pair alleles (ax, ay) with flips (dx, dy); bit-0/1-symmetric."""
    if ax < 0 or ay < 0:
        return 0.0
    f0x = (1.0 - dx) if ax == 0 else dx
    f1x = dx if ax == 0 else (1.0 - dx)
    f0y = (1.0 - dy) if ay == 0 else dy
    f1y = dy if ay == 0 else (1.0 - dy)
    h00 = a_keep * f0x + e_dep * pi0
    h01 = a_keep * f1x + e_dep * pi1
    h10 = a_keep * f0y + e_dep * pi0
    h11 = a_keep * f1y + e_dep * pi1
    if allele_misread == 0.0:
        val = (h00 * h10 * g0 + h01 * h11 * g2) + (h00 * h11 + h01 * h10) * g1
    else:
        aa = a_keep * a_keep
        l00 = aa * f0x * f0y
        l01 = aa * f0x * f1y
        l10 = aa * f1x * f0y
        l11 = aa * f1x * f1y
        term0 = l00 * t0 + (h00 * h10 - l00) * g0
        term2 = l11 * t2 + (h01 * h11 - l11) * g2
        l_het = l01 + l10
        term1 = l_het * t1 + ((h00 * h11 + h01 * h10) - l_het) * g1
        val = (term0 + term2) + term1
    if val <= 1e-300:
        val = 1e-300
    return math.log(val / bg)


@kernel(overloads=_OVERLOADS["_build_zone_emissions"], cache=True, nogil=True)
def _build_zone_emissions(
    pair_x, pair_y, alleles_z, flips_z, own_state_z, own_flip_z, gl_z, cohort_z, temper_z, eps_em, allele_misread
):
    """Tempered site log emissions float64[W, M] for an unlinked sample's active label pairs (pair_x, pair_y)."""
    W = gl_z.shape[0]
    M = pair_x.shape[0]
    S = alleles_z.shape[0]
    em = np.zeros((W, M), dtype=np.float64)
    e_dep = 1.0 - math.sqrt(1.0 - eps_em) if eps_em > 0.0 else 0.0
    a_keep = 1.0 - e_dep
    flip_loc = np.empty(S, dtype=np.float64)
    for i in range(W):
        g0 = float(gl_z[i, 0])
        g1 = float(gl_z[i, 1])
        g2 = float(gl_z[i, 2])
        if _is_flat_gl(g0, g1, g2):
            continue
        t0, t1, t2 = misread_unordered(g0, g1, g2, allele_misread)
        q0 = cohort_z[i, 0]
        q1 = cohort_z[i, 1]
        q2 = cohort_z[i, 2]
        pi0 = q0 + 0.5 * q1
        pi1 = q2 + 0.5 * q1
        bg = (q0 * g0 + q2 * g2) + q1 * g1
        if bg <= 0.0:
            bg = 1e-300
        for s in range(S):
            flip_loc[s] = flips_z[s, i]
        for k in range(2):
            os_k = own_state_z[k, i]
            if os_k >= 0:
                flip_loc[os_k] = own_flip_z[k, i]
        inv_t = 1.0 / max(1.0, temper_z[i])
        for m_idx in range(M):
            x = pair_x[m_idx]
            y = pair_y[m_idx]
            em[i, m_idx] = (
                _site_pair_loglik(
                    alleles_z[x, i],
                    alleles_z[y, i],
                    flip_loc[x],
                    flip_loc[y],
                    g0,
                    g1,
                    g2,
                    t0,
                    t1,
                    t2,
                    pi0,
                    pi1,
                    bg,
                    a_keep,
                    e_dep,
                    allele_misread,
                )
                * inv_t
            )
    return em


@kernel(overloads=_OVERLOADS["_build_meiosis_zone_emissions"], cache=True, nogil=True)
def _build_meiosis_zone_emissions(
    ps0, ps1, lab0_site, lab1_site, alleles_z, flips_z, own_state_z, own_flip_z, gl_z, cohort_z, temper_z, eps_em, allele_misread
):
    """Tempered site log emissions float64[W, M] for a linked sample's active meiosis/free states (ps0, ps1)."""
    W = gl_z.shape[0]
    M = ps0.shape[0]
    S = alleles_z.shape[0]
    em = np.zeros((W, M), dtype=np.float64)
    e_dep = 1.0 - math.sqrt(1.0 - eps_em) if eps_em > 0.0 else 0.0
    a_keep = 1.0 - e_dep
    flip_loc = np.empty(S, dtype=np.float64)
    for i in range(W):
        g0 = float(gl_z[i, 0])
        g1 = float(gl_z[i, 1])
        g2 = float(gl_z[i, 2])
        if _is_flat_gl(g0, g1, g2):
            continue
        t0, t1, t2 = misread_unordered(g0, g1, g2, allele_misread)
        q0 = cohort_z[i, 0]
        q1 = cohort_z[i, 1]
        q2 = cohort_z[i, 2]
        pi0 = q0 + 0.5 * q1
        pi1 = q2 + 0.5 * q1
        bg = (q0 * g0 + q2 * g2) + q1 * g1
        if bg <= 0.0:
            bg = 1e-300
        for s in range(S):
            flip_loc[s] = flips_z[s, i]
        for k in range(2):
            os_k = own_state_z[k, i]
            if os_k >= 0:
                flip_loc[os_k] = own_flip_z[k, i]
        inv_t = 1.0 / max(1.0, temper_z[i])
        for m_idx in range(M):
            x = lab0_site[i, ps0[m_idx]]
            y = lab1_site[i, ps1[m_idx]]
            em[i, m_idx] = (
                _site_pair_loglik(
                    alleles_z[x, i],
                    alleles_z[y, i],
                    flip_loc[x],
                    flip_loc[y],
                    g0,
                    g1,
                    g2,
                    t0,
                    t1,
                    t2,
                    pi0,
                    pi1,
                    bg,
                    a_keep,
                    e_dep,
                    allele_misread,
                )
                * inv_t
            )
    return em


@kernel(overloads=_OVERLOADS["_site_zone_fb_em"], cache=True, nogil=True)
def _site_zone_fb_em(em, pair_x, pair_y, init_log, end_log, log_r_site, log_stay_site, n_dest0, n_dest1):
    """Exact site-level forward-backward returning (post_loso[W, M], log_z_loso[W]) with per-slot destinations."""
    W, M = em.shape
    post_loso = np.zeros((W, M), dtype=np.float64)
    log_z_loso = np.full(W, NEG, dtype=np.float64)
    if W == 0 or M == 0:
        return post_loso, log_z_loso
    diff = np.empty((M, M), dtype=np.int8)
    for a in range(M):
        for b in range(M):
            code = 0
            if pair_x[a] != pair_x[b]:
                code |= 1
            if pair_y[a] != pair_y[b]:
                code |= 2
            diff[a, b] = code

    alpha_pred = np.full((W, M), NEG, dtype=np.float64)
    alpha = np.full((W, M), NEG, dtype=np.float64)
    for m_idx in range(M):
        iv = init_log[m_idx]
        if iv > _NEG_GUARD:
            alpha_pred[0, m_idx] = iv
            alpha[0, m_idx] = iv + em[0, m_idx]

    log_s_pen0 = math.log(max(1.0, float(n_dest0 - 1)))
    log_s_pen1 = math.log(max(1.0, float(n_dest1 - 1)))
    for i in range(1, W):
        ls = log_stay_site[i - 1]
        lr0 = log_r_site[i - 1] - log_s_pen0
        lr1 = log_r_site[i - 1] - log_s_pen1
        t00 = ls + ls
        t10 = lr0 + ls
        t01 = ls + lr1
        t11 = lr0 + lr1
        for b in range(M):
            acc = NEG
            for a in range(M):
                av = alpha[i - 1, a]
                if av <= _NEG_GUARD:
                    continue
                code = diff[a, b]
                if code == 0:
                    tr = t00
                elif code == 1:
                    tr = t10
                elif code == 2:
                    tr = t01
                else:
                    tr = t11
                v = av + tr
                if v > acc:
                    acc = v + math.log1p(math.exp(acc - v)) if acc > _NEG_GUARD else v
                elif v > _NEG_GUARD:
                    acc = acc + math.log1p(math.exp(v - acc))
            alpha_pred[i, b] = acc
            if acc > _NEG_GUARD:
                alpha[i, b] = acc + em[i, b]

    beta = np.full((W, M), NEG, dtype=np.float64)
    for m_idx in range(M):
        beta[W - 1, m_idx] = end_log[m_idx]
    for i in range(W - 2, -1, -1):
        ls = log_stay_site[i]
        lr0 = log_r_site[i] - log_s_pen0
        lr1 = log_r_site[i] - log_s_pen1
        t00 = ls + ls
        t10 = lr0 + ls
        t01 = ls + lr1
        t11 = lr0 + lr1
        for a in range(M):
            acc = NEG
            for b in range(M):
                bv = beta[i + 1, b]
                if bv <= _NEG_GUARD:
                    continue
                code = diff[a, b]
                if code == 0:
                    tr = t00
                elif code == 1:
                    tr = t10
                elif code == 2:
                    tr = t01
                else:
                    tr = t11
                v = tr + em[i + 1, b] + bv
                if v > acc:
                    acc = v + math.log1p(math.exp(acc - v)) if acc > _NEG_GUARD else v
                elif v > _NEG_GUARD:
                    acc = acc + math.log1p(math.exp(v - acc))
            beta[i, a] = acc

    for i in range(W):
        top = NEG
        for m_idx in range(M):
            ap = alpha_pred[i, m_idx]
            bp = beta[i, m_idx]
            if ap <= _NEG_GUARD or bp <= _NEG_GUARD:
                continue
            vl = ap + bp
            if vl > top:
                top = vl
        if top <= _NEG_GUARD:
            continue
        z = 0.0
        for m_idx in range(M):
            ap = alpha_pred[i, m_idx]
            bp = beta[i, m_idx]
            if ap <= _NEG_GUARD or bp <= _NEG_GUARD:
                continue
            wl = math.exp((ap + bp) - top)
            post_loso[i, m_idx] = wl
            z += wl
        if z > 0.0:
            log_z_loso[i] = top + math.log(z)
            inv_z = 1.0 / z
            for m_idx in range(M):
                post_loso[i, m_idx] *= inv_z
    return post_loso, log_z_loso


@kernel(overloads=_OVERLOADS["_site_zone_fb_em_linked"], cache=True, nogil=True)
def _site_zone_fb_em_linked(
    em, pair_x, pair_y, init_log, end_log, r_site, d_site, kind0, kind1, failure_rate, failure_length, ldest
):
    """Exact site-level forward-backward for linked/half-linked samples with exact non-copy failure transitions."""
    W, M = em.shape
    S = len(ldest)
    post_loso = np.zeros((W, M), dtype=np.float64)
    log_z_loso = np.full(W, NEG, dtype=np.float64)
    if W == 0 or M == 0:
        return post_loso, log_z_loso

    alpha_pred = np.full((W, M), NEG, dtype=np.float64)
    alpha = np.full((W, M), NEG, dtype=np.float64)
    for m_idx in range(M):
        iv = init_log[m_idx]
        if iv > _NEG_GUARD:
            alpha_pred[0, m_idx] = iv
            alpha[0, m_idx] = iv + em[0, m_idx]

    log_s_pen = math.log(max(1.0, float(S - 1)))
    lam = failure_rate
    mu = 1.0 / failure_length
    rate_sum = lam + mu
    share = lam / rate_sum

    for i in range(1, W):
        r_e = r_site[i - 1]
        d_e = d_site[i - 1]
        mstay = math.log1p(-r_e)
        mmove = math.log(r_e)
        lr_free = mmove - log_s_pen
        z = -math.expm1(-rate_sum * d_e)
        if z < NOT_COPY_TRANSITION_MINIMUM:
            z = NOT_COPY_TRANSITION_MINIMUM
        alpha_e = share * z
        if alpha_e >= _ONE_MINUS_EPS:
            alpha_e = _ONE_MINUS_EPS
        beta_e = (1.0 - share) * z
        if beta_e >= _ONE_MINUS_EPS:
            beta_e = _ONE_MINUS_EPS
        ain = math.log(alpha_e) if alpha_e > 0.0 else NEG
        astay = math.log1p(-alpha_e) if alpha_e > 0.0 else 0.0
        bout = math.log(beta_e) if beta_e > 0.0 else NEG
        bstay = math.log1p(-beta_e) if beta_e > 0.0 else 0.0
        for b in range(M):
            acc = NEG
            bx = pair_x[b]
            by = pair_y[b]
            for a in range(M):
                av = alpha[i - 1, a]
                if av <= _NEG_GUARD:
                    continue
                tr0 = _linked_slot_log_trans(
                    kind0, pair_x[a], bx, r_e, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest
                )
                tr1 = _linked_slot_log_trans(
                    kind1, pair_y[a], by, r_e, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest
                )
                if tr0 <= _NEG_GUARD or tr1 <= _NEG_GUARD:
                    continue
                v = av + tr0 + tr1
                if v > acc:
                    acc = v + math.log1p(math.exp(acc - v)) if acc > _NEG_GUARD else v
                elif v > _NEG_GUARD:
                    acc = acc + math.log1p(math.exp(v - acc))
            alpha_pred[i, b] = acc
            if acc > _NEG_GUARD:
                alpha[i, b] = acc + em[i, b]

    beta = np.full((W, M), NEG, dtype=np.float64)
    for m_idx in range(M):
        beta[W - 1, m_idx] = end_log[m_idx]
    for i in range(W - 2, -1, -1):
        r_e = r_site[i]
        d_e = d_site[i]
        mstay = math.log1p(-r_e)
        mmove = math.log(r_e)
        lr_free = mmove - log_s_pen
        z = -math.expm1(-rate_sum * d_e)
        if z < NOT_COPY_TRANSITION_MINIMUM:
            z = NOT_COPY_TRANSITION_MINIMUM
        alpha_e = share * z
        if alpha_e >= _ONE_MINUS_EPS:
            alpha_e = _ONE_MINUS_EPS
        beta_e = (1.0 - share) * z
        if beta_e >= _ONE_MINUS_EPS:
            beta_e = _ONE_MINUS_EPS
        ain = math.log(alpha_e) if alpha_e > 0.0 else NEG
        astay = math.log1p(-alpha_e) if alpha_e > 0.0 else 0.0
        bout = math.log(beta_e) if beta_e > 0.0 else NEG
        bstay = math.log1p(-beta_e) if beta_e > 0.0 else 0.0
        for a in range(M):
            acc = NEG
            ax = pair_x[a]
            ay = pair_y[a]
            for b in range(M):
                bv = beta[i + 1, b]
                if bv <= _NEG_GUARD:
                    continue
                tr0 = _linked_slot_log_trans(
                    kind0, ax, pair_x[b], r_e, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest
                )
                tr1 = _linked_slot_log_trans(
                    kind1, ay, pair_y[b], r_e, mstay, mmove, lr_free, ain, astay, bout, bstay, ldest
                )
                if tr0 <= _NEG_GUARD or tr1 <= _NEG_GUARD:
                    continue
                v = tr0 + tr1 + em[i + 1, b] + bv
                if v > acc:
                    acc = v + math.log1p(math.exp(acc - v)) if acc > _NEG_GUARD else v
                elif v > _NEG_GUARD:
                    acc = acc + math.log1p(math.exp(v - acc))
            beta[i, a] = acc

    for i in range(W):
        top = NEG
        for m_idx in range(M):
            ap = alpha_pred[i, m_idx]
            bp = beta[i, m_idx]
            if ap <= _NEG_GUARD or bp <= _NEG_GUARD:
                continue
            vl = ap + bp
            if vl > top:
                top = vl
        if top <= _NEG_GUARD:
            continue
        z_acc = 0.0
        for m_idx in range(M):
            ap = alpha_pred[i, m_idx]
            bp = beta[i, m_idx]
            if ap <= _NEG_GUARD or bp <= _NEG_GUARD:
                continue
            wl = math.exp((ap + bp) - top)
            post_loso[i, m_idx] = wl
            z_acc += wl
        if z_acc > 0.0:
            log_z_loso[i] = top + math.log(z_acc)
            inv_z = 1.0 / z_acc
            for m_idx in range(M):
                post_loso[i, m_idx] *= inv_z
    return post_loso, log_z_loso


@kernel(overloads=_OVERLOADS["_scatter_zone_posteriors"], cache=True, nogil=True)
def _scatter_zone_posteriors(px, py, post_loso, S):
    """Scatter post_loso[W, M] onto dense label-pair posterior z_gp[W, S, S]."""
    W, M = post_loso.shape
    out = np.zeros((W, S, S), dtype=np.float64)
    for m_idx in range(M):
        x = px[m_idx]
        y = py[m_idx]
        for i in range(W):
            out[i, x, y] = post_loso[i, m_idx]
    return out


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


def _select_active_pairs(
    max_p: np.ndarray,
    map0_slice: np.ndarray,
    map1_slice: np.ndarray,
    *,
    pair_symmetric: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic, 0/1-swap-invariant top <= SWITCH_ZONE_MAX_STATES state pairs in canonical (p0, p1) order.

    Prioritises MAP states ahead of posterior mass in both modes and never splits a tie/near-tie tier across
    ``SWITCH_ZONE_MAX_STATES`` (dropping the whole split tier so truncation is 0/1-swap and founder-permutation
    invariant). When ``pair_symmetric=True`` (unlinked/gauge samples), mirror pairs ``(u, v)`` and ``(v, u)`` are
    ranked, admitted, and dropped together so truncation never splits a mirror pair in half.
    """
    if pair_symmetric:
        S = max_p.shape[0]
        sym_max = np.maximum(max_p, max_p.T)
        active_u = np.triu(sym_max >= SWITCH_ZONE_ACTIVE_MASS)
        is_map_u = np.zeros((S, S), dtype=np.bool_)
        for a, b in zip(map0_slice.tolist(), map1_slice.tolist(), strict=True):
            u, v = (int(a), int(b)) if int(a) <= int(b) else (int(b), int(a))
            active_u[u, v] = True
            is_map_u[u, v] = True
        us, vs = np.nonzero(active_u)
        scores_u = sym_max[us, vs]
        map_u = is_map_u[us, vs]
        order = np.lexsort((vs, us, -scores_u, (~map_u).astype(np.int8)))
        kept: list[tuple[int, int, float, bool]] = []
        n_states = 0
        cut_score: float | None = None
        cut_is_map = False
        for idx_o in order.tolist():
            u, v = int(us[idx_o]), int(vs[idx_o])
            cost = 1 if u == v else 2
            if n_states + cost > SWITCH_ZONE_MAX_STATES:
                cut_score = float(scores_u[idx_o])
                cut_is_map = bool(map_u[idx_o])
                break
            kept.append((u, v, float(scores_u[idx_o]), bool(map_u[idx_o])))
            n_states += cost
        if cut_score is not None:
            thr = cut_score * (1.0 + _ACTIVE_PAIR_TIE_REL) if cut_score > 0.0 else 0.0
            if not cut_is_map:
                kept = [item for item in kept if item[3] or item[2] > thr]
            else:
                kept = [item for item in kept if item[2] > thr]
        px_list: list[int] = []
        py_list: list[int] = []
        for u, v, _, _ in kept:
            px_list.append(u)
            py_list.append(v)
            if u != v:
                px_list.append(v)
                py_list.append(u)
        px = np.asarray(px_list, dtype=np.int64)
        py = np.asarray(py_list, dtype=np.int64)
        if len(px) > 1:
            canon = np.lexsort((py, px))
            px, py = px[canon], py[canon]
        return np.ascontiguousarray(px, dtype=np.int64), np.ascontiguousarray(py, dtype=np.int64)

    active = max_p >= SWITCH_ZONE_ACTIVE_MASS
    is_map = np.zeros(max_p.shape, dtype=np.bool_)
    for a, b in zip(map0_slice.tolist(), map1_slice.tolist(), strict=True):
        ai, bi = int(a), int(b)
        active[ai, bi] = True
        is_map[ai, bi] = True
    px, py = np.nonzero(active)
    if len(px) > SWITCH_ZONE_MAX_STATES:
        scores = max_p[px, py]
        map_flags = is_map[px, py]
        order = np.lexsort((py, px, -scores, (~map_flags).astype(np.int8)))
        px, py = px[order], py[order]
        scores = scores[order]
        map_flags = map_flags[order]
        cut_is_map = bool(map_flags[SWITCH_ZONE_MAX_STATES])
        cut_score = float(scores[SWITCH_ZONE_MAX_STATES])
        px = px[:SWITCH_ZONE_MAX_STATES]
        py = py[:SWITCH_ZONE_MAX_STATES]
        scores = scores[:SWITCH_ZONE_MAX_STATES]
        map_flags = map_flags[:SWITCH_ZONE_MAX_STATES]
        thr = cut_score * (1.0 + _ACTIVE_PAIR_TIE_REL) if cut_score > 0.0 else 0.0
        if not cut_is_map:
            keep = map_flags | (scores > thr)
        else:
            keep = scores > thr
        px, py = px[keep], py[keep]
    if len(px) > 1:
        canon = np.lexsort((py, px))
        px, py = px[canon], py[canon]
    return np.ascontiguousarray(px, dtype=np.int64), np.ascontiguousarray(py, dtype=np.int64)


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
    return np.ascontiguousarray(np.minimum(bd_t, rs_t), dtype=np.float64)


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


def _gauge_zone_transition(tg: np.ndarray, lo_b: int, hi_b: int, B: int) -> np.ndarray:
    """Exact 2x2 log-space gauge transition matrix across zone [lo_b, hi_b].

    Maps gauge at bin ``max(0, lo_b - 1)`` to gauge at bin ``min(B - 1, hi_b + 1)`` by multiplying
    ``TG[b]`` in the log semiring for ``b = max(1, lo_b) .. min(B - 1, hi_b + 1)``.
    """
    start = max(1, int(lo_b))
    stop = min(int(B) - 1, int(hi_b) + 1)
    mat = np.array([[0.0, NEG], [NEG, 0.0]], dtype=np.float64)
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


def _zone_sector_boundaries(
    lo_b: int,
    hi_b: int,
    s_lo: int,
    s_hi: int,
    B: int,
    m: int,
    px: np.ndarray,
    py: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    emissions: np.ndarray,
    tg: np.ndarray,
    labels0: np.ndarray | None,
    labels1: np.ndarray | None,
    n_dest0: int,
    n_dest1: int,
    S: int,
    refine: SwitchRefineContext,
    init_prior: np.ndarray | None = None,
    *,
    linked_transition: tuple[int, int, float, float, np.ndarray] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Compute exact per-left-gauge-sector boundary messages ``[(init_log, end_log), ...]`` for zone [lo_b, hi_b].

    When ``G == 2`` (sample has children), couples left gauge ``g_L`` at ``max(0, lo_b - 1)`` to right gauge ``g_R``
    at ``min(B - 1, hi_b + 1)`` through the exact log-space matrix product ``TG_zone = prod TG[b]``, applying one
    common scalar shift across active sectors so relative sector log-partition weights remain exact. When
    ``linked_transition`` is supplied (linked/half-linked sample), advances boundaries using the exact non-copy
    transition law (forward at the left boundary, backward at the right boundary).
    """
    M = len(px)
    G = alpha.shape[3]
    active_g = (0,) if (G == 1 or lo_b == 0) else (0, 1)
    tg_zone = _gauge_zone_transition(tg, lo_b, hi_b, B) if G == 2 else None

    r_l = 0.0
    d_l = 0.0
    labs0_l = labs1_l = None
    if lo_b > 0:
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

    r_r = 0.0
    d_r = 0.0
    r_tot = None
    labs0_r = labs1_r = None
    if hi_b + 1 < B:
        r_tot = np.ascontiguousarray(beta[hi_b + 1] + emissions[hi_b + 1], dtype=np.float64)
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

    live: list[tuple[np.ndarray, np.ndarray]] = []
    for g_L in active_g:
        if lo_b > 0:
            a_slice = np.ascontiguousarray(alpha[lo_b - 1, :, :, g_L], dtype=np.float64)
            if labs0_l is not None and labs1_l is not None:
                l_msg = _log_label_pair_message(a_slice, labs0_l, labs1_l, S)
                init_raw = np.ascontiguousarray(l_msg[px, py], dtype=np.float64)
            else:
                init_raw = np.ascontiguousarray(a_slice[px, py], dtype=np.float64)
            if linked_transition is not None:
                k0, k1, f_rate, f_len, ldest = linked_transition
                init_g = _boundary_step_log_linked(
                    init_raw, px, py, r_l, d_l, k0, k1, f_rate, f_len, ldest, False
                )
            else:
                init_g = _boundary_step_log(init_raw, px, py, r_l, n_dest0, n_dest1)
        else:
            init_g = np.zeros(M, dtype=np.float64) if init_prior is None else init_prior.copy()

        if hi_b + 1 < B:
            assert r_tot is not None
            if G == 1:
                r_slice = np.ascontiguousarray(r_tot[:, :, 0], dtype=np.float64)
            else:
                assert tg_zone is not None
                t0 = np.where(
                    (tg_zone[g_L, 0] > _NEG_GUARD) & (r_tot[:, :, 0] > _NEG_GUARD),
                    tg_zone[g_L, 0] + r_tot[:, :, 0],
                    NEG,
                )
                t1 = np.where(
                    (tg_zone[g_L, 1] > _NEG_GUARD) & (r_tot[:, :, 1] > _NEG_GUARD),
                    tg_zone[g_L, 1] + r_tot[:, :, 1],
                    NEG,
                )
                r_slice = np.ascontiguousarray(_logaddexp_arr(t0, t1), dtype=np.float64)
            if labs0_r is not None and labs1_r is not None:
                r_msg = _log_label_pair_message(r_slice, labs0_r, labs1_r, S)
                end_raw = np.ascontiguousarray(r_msg[px, py], dtype=np.float64)
            else:
                end_raw = np.ascontiguousarray(r_slice[px, py], dtype=np.float64)
            if linked_transition is not None:
                k0, k1, f_rate, f_len, ldest = linked_transition
                end_g = _boundary_step_log_linked(
                    end_raw, px, py, r_r, d_r, k0, k1, f_rate, f_len, ldest, True
                )
            else:
                end_g = _boundary_step_log(end_raw, px, py, r_r, n_dest0, n_dest1)
        else:
            if G == 2:
                assert tg_zone is not None
                g_end = _logaddexp_scalar(float(tg_zone[g_L, 0]), float(tg_zone[g_L, 1]))
                end_g = np.full(M, g_end, dtype=np.float64)
            else:
                end_g = np.zeros(M, dtype=np.float64)

        if float(np.max(init_g)) > _NEG_GUARD and float(np.max(end_g)) > _NEG_GUARD:
            live.append((init_g, end_g))

    if not live:
        return [(np.zeros(M, dtype=np.float64), np.zeros(M, dtype=np.float64))]

    init_shift = max(float(np.max(ig)) for ig, _ in live)
    end_shift = max(float(np.max(eg)) for _, eg in live)
    return [
        (
            np.ascontiguousarray(np.where(ig > _NEG_GUARD, ig - init_shift, NEG), dtype=np.float64),
            np.ascontiguousarray(np.where(eg > _NEG_GUARD, eg - end_shift, NEG), dtype=np.float64),
        )
        for ig, eg in live
    ]


def _run_zone_fb(
    em: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    sectors: list[tuple[np.ndarray, np.ndarray]],
    log_r_site: np.ndarray,
    log_stay_site: np.ndarray,
    n_dest0: int,
    n_dest1: int,
    *,
    linked_transition: tuple[int, int, float, float, np.ndarray] | None = None,
    r_site: np.ndarray | None = None,
    d_site: np.ndarray | None = None,
) -> np.ndarray:
    """Run exact site-level leave-one-site-out forward-backward across gauge sectors and mix by exact log_z_loso."""
    def _call_one(init_log: np.ndarray, end_log: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if linked_transition is not None:
            assert r_site is not None and d_site is not None
            k0, k1, f_rate, f_len, ldest = linked_transition
            return _site_zone_fb_em_linked(
                em, px, py, init_log, end_log, r_site, d_site, k0, k1, f_rate, f_len, ldest
            )
        return _site_zone_fb_em(em, px, py, init_log, end_log, log_r_site, log_stay_site, n_dest0, n_dest1)

    if len(sectors) == 1:
        post_loso, _ = _call_one(sectors[0][0], sectors[0][1])
        return post_loso
    post0, lz0 = _call_one(sectors[0][0], sectors[0][1])
    post1, lz1 = _call_one(sectors[1][0], sectors[1][1])
    top = np.maximum(lz0, lz1)
    valid = top > _NEG_GUARD
    w0 = np.where(valid & (lz0 > _NEG_GUARD), np.exp(np.clip(lz0 - top, -700.0, 0.0)), 0.0)
    w1 = np.where(valid & (lz1 > _NEG_GUARD), np.exp(np.clip(lz1 - top, -700.0, 0.0)), 0.0)
    w_sum = w0 + w1
    inv_w = np.where(w_sum > 0.0, 1.0 / np.maximum(w_sum, 1e-300), 0.0)
    return np.ascontiguousarray((w0[:, None] * post0 + w1[:, None] * post1) * inv_w[:, None], dtype=np.float64)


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
    Only pairs absent from ``posts[b]`` fall back to immediate within-segment neighbors
    ``[max(seg_lo, b - 1), min(seg_hi - 1, b + 1)]`` (never crossing ``set_breaks``). Unanchored partitions
    (``posts[b].sum() <= 0``) stay strictly zero. Depends only on bin ``b``, ``posts``, and ``set_breaks`` so
    ``windowed=True`` and ``windowed=False`` are bit-for-bit identical; strictly 0/1-swap equivariant.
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
            mat_b = posts[b]
            denom_b = mat_b + mat_b.T
            present = denom_b > 1e-12
            if np.all(present):
                ratio = mat_b / denom_b
            else:
                seg_lo = 0
                seg_hi = B
                for left_b, right_b in zip(bounds[:-1], bounds[1:], strict=True):
                    if left_b <= b < right_b:
                        seg_lo, seg_hi = left_b, right_b
                        break
                lo_nb = max(seg_lo, b - 1)
                hi_nb = min(seg_hi - 1, b + 1)
                mat_nb = posts[lo_nb : hi_nb + 1].sum(axis=0)
                denom_nb = mat_nb + mat_nb.T
                ratio_nb = np.where(denom_nb > 1e-12, mat_nb / np.maximum(denom_nb, 1e-300), 0.5)
                ratio = np.where(present, mat_b / np.maximum(denom_b, 1e-300), ratio_nb)
            chunk = z_gp_slice[i:j]
            w_sym = chunk + chunk.transpose(0, 2, 1)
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
) -> tuple[np.ndarray, list[tuple[int, int, np.ndarray]], ParentHomologues | None]:
    """Run B1 bin propagation + AB_cap sparse site-level switch-zone HMM for one sample n.

    Returns:
      - ``prop_bin``: float64[B, S, S] propagated bin-level label-pair posterior (transient to sample n's release)
      - ``zones``: list of ``(s_lo, s_hi, z_gp[W, S, S])`` sparse site-level posteriors on active switch/parent zones
      - ``parent_state``: compact ``ParentHomologues`` iff ``refine.return_parent_state`` is True, else None.
    """
    B, S = model.B, model.S
    m = len(site_bin)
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
        my_bin_h0, my_bin_h1 = align_parent_homologues(prop_bin, model.X[n, 0], model.X[n, 1])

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
    n_dest0 = 2 if kind0 == 1 else S
    n_dest1 = 2 if kind1 == 1 else S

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
            for lo_b, hi_b_excl in _contiguous_runs(in_zone):
                hi_b = hi_b_excl - 1
                s_lo, s_hi = int(bin_first[lo_b]), int(bin_last[hi_b])
                W = s_hi - s_lo
                if W <= 0:
                    continue
                b_l, b_r = max(0, lo_b - 1), min(B - 1, hi_b + 1)
                max_p = gposts[b_l : b_r + 1].max(axis=0)
                px, py = _select_active_pairs(
                    max_p, map_x[0, b_l : b_r + 1], map_x[1, b_l : b_r + 1], pair_symmetric=True
                )
                if len(px) <= 1:
                    continue
                sectors = _zone_sector_boundaries(
                    lo_b, hi_b, s_lo, s_hi, B, m, px, py, alpha, beta,
                    tables.emissions, tables.gauge_transition, tables.labels0, tables.labels1,
                    n_dest0, n_dest1, S, refine,
                )
                pos_z = np.require(refine.site_pos[s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
                gl_z = np.require(site_gl[s_lo:s_hi], dtype=np.float32, requirements=("C", "W"))
                coh_z = np.require(dosage_window(site_cohort, s_lo, s_hi), dtype=np.float64, requirements=("C", "W"))
                al_z = np.require(site_alleles[:, s_lo:s_hi], dtype=np.int8, requirements=("C", "W"))
                fl_z = np.require(flips_all[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
                os_z = np.require(own_state_n[:, s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
                of_z = np.require(own_flip_n[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
                sb_z = site_bin[s_lo:s_hi]
                temper_z = _temper_vector(pos_z, gl_z, sb_z, refine.bin_de, refine.carry_bp)
                em = _build_zone_emissions(
                    px, py, al_z, fl_z, os_z, of_z, gl_z, coh_z, temper_z, float(eps_em), float(allele_misread)
                )
                r_site = _site_recomb_vector(pos_z, refine.site_cum_morgans[s_lo:s_hi], refine.protected)
                post_loso = _run_zone_fb(
                    em, px, py, sectors, np.log(r_site), np.log1p(-r_site), n_dest0, n_dest1
                )
                # Law-of-Total-Probability residual mass conservation: retain omitted bin posterior mass verbatim
                # so active-set truncation (SWITCH_ZONE_MAX_STATES / SWITCH_ZONE_ACTIVE_MASS) never inflates calls.
                omitted_bins: list[tuple[int, int, np.ndarray]] = []
                for b in range(lo_b, hi_b + 1):
                    b_lo_i = int(bin_first[b]) - s_lo
                    b_hi_i = int(bin_last[b]) - s_lo
                    if b_hi_i <= b_lo_i:
                        continue
                    omitted_b = gposts[b].copy()
                    omitted_b[px, py] = 0.0
                    om_sum = float(omitted_b.sum())
                    if om_sum > 0.0:
                        post_loso[b_lo_i:b_hi_i] *= max(0.0, 1.0 - om_sum)
                        omitted_bins.append((b_lo_i, b_hi_i, omitted_b))
                z_gp = _scatter_zone_posteriors(px, py, post_loso, S)
                for b_lo_i, b_hi_i, omitted_b in omitted_bins:
                    z_gp[b_lo_i:b_hi_i] += omitted_b[None, :, :]
                zones.append((s_lo, s_hi, z_gp))
                if refine.return_parent_state:
                    h0, h1 = align_parent_homologues(z_gp, model.X[n, 0, sb_z], model.X[n, 1, sb_z])
                    for b in range(lo_b, hi_b + 1):
                        b_lo_i = int(bin_first[b]) - s_lo
                        b_hi_i = int(bin_last[b]) - s_lo
                        if b_hi_i > b_lo_i:
                            my_site_hom[b] = (
                                np.ascontiguousarray(h0[b_lo_i:b_hi_i]),
                                np.ascontiguousarray(h1[b_lo_i:b_hi_i]),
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

    own_post_by_bin: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = {}
    if own_zone.any():
        ldest_w = np.require(model.ldest, dtype=np.float64, requirements=("C", "W"))
        linked_tr = (kind0, kind1, float(model.config.failure_rate), float(model.config.failure_length), ldest_w)
        for lo_b, hi_b_excl in _contiguous_runs(own_zone):
            hi_b = hi_b_excl - 1
            s_lo, s_hi = int(bin_first[lo_b]), int(bin_last[hi_b])
            W = s_hi - s_lo
            if W <= 0:
                continue
            b_l, b_r = max(0, lo_b - 1), min(B - 1, hi_b + 1)
            max_ps = post_bin[b_l : b_r + 1].max(axis=0)
            ps0, ps1 = _select_active_pairs(max_ps, cur0[b_l : b_r + 1], cur1[b_l : b_r + 1])
            if len(ps0) <= 1:
                continue
            init_prior = None
            if lo_b == 0:
                init_prior = np.array(
                    [
                        slot_init(kind0, int(s0), model.init_copy, model.init_bottom, ldest_w)
                        + slot_init(kind1, int(s1), model.init_copy, model.init_bottom, ldest_w)
                        for s0, s1 in zip(ps0.tolist(), ps1.tolist(), strict=True)
                    ],
                    dtype=np.float64,
                )
            sectors = _zone_sector_boundaries(
                lo_b, hi_b, s_lo, s_hi, B, m, ps0, ps1, alpha, beta,
                tables.emissions, tables.gauge_transition, None, None,
                n_dest0, n_dest1, S, refine, init_prior=init_prior, linked_transition=linked_tr,
            )
            pos_z = np.require(refine.site_pos[s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
            gl_z = np.require(site_gl[s_lo:s_hi], dtype=np.float32, requirements=("C", "W"))
            coh_z = np.require(dosage_window(site_cohort, s_lo, s_hi), dtype=np.float64, requirements=("C", "W"))
            al_z = np.require(site_alleles[:, s_lo:s_hi], dtype=np.int8, requirements=("C", "W"))
            fl_z = np.require(flips_all[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
            os_z = np.require(own_state_n[:, s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
            of_z = np.require(own_flip_n[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
            sb_z = site_bin[s_lo:s_hi]
            temper_z = _temper_vector(pos_z, gl_z, sb_z, refine.bin_de, refine.carry_bp)

            lab0_site = np.empty((W, n0), dtype=np.int64)
            lab1_site = np.empty((W, n1), dtype=np.int64)
            for b in range(lo_b, hi_b + 1):
                b_lo_i = int(bin_first[b]) - s_lo
                b_hi_i = int(bin_last[b]) - s_lo
                if b_hi_i <= b_lo_i:
                    continue
                lab0_site[b_lo_i:b_hi_i] = tables.labels0[b][None, :]
                lab1_site[b_lo_i:b_hi_i] = tables.labels1[b][None, :]
                if kind0 == 1 and b in p0_state.site_hom:
                    ph0, ph1 = p0_state.site_hom[b]
                    lab0_site[b_lo_i:b_hi_i, 0] = np.argmax(ph0, axis=1)
                    lab0_site[b_lo_i:b_hi_i, 1] = np.argmax(ph1, axis=1)
                if kind1 == 1 and b in p1_state.site_hom:
                    ph0, ph1 = p1_state.site_hom[b]
                    lab1_site[b_lo_i:b_hi_i, 0] = np.argmax(ph0, axis=1)
                    lab1_site[b_lo_i:b_hi_i, 1] = np.argmax(ph1, axis=1)

            em = _build_meiosis_zone_emissions(
                ps0, ps1, lab0_site, lab1_site, al_z, fl_z, os_z, of_z, gl_z, coh_z, temper_z,
                float(eps_em), float(allele_misread),
            )
            cum_m_z = refine.site_cum_morgans[s_lo:s_hi]
            r_site = _site_recomb_vector(pos_z, cum_m_z, refine.protected)
            d_site = np.ascontiguousarray(np.maximum(0.0, np.diff(cum_m_z)), dtype=np.float64)
            post_s_loso = _run_zone_fb(
                em, ps0, ps1, sectors, np.log(r_site), np.log1p(-r_site), n_dest0, n_dest1,
                linked_transition=linked_tr, r_site=r_site, d_site=d_site,
            )
            for b in range(lo_b, hi_b + 1):
                b_lo_i = int(bin_first[b]) - s_lo
                b_hi_i = int(bin_last[b]) - s_lo
                if b_hi_i > b_lo_i:
                    omitted_b = post_bin[b].copy()
                    omitted_b[ps0, ps1] = 0.0
                    om_sum = float(omitted_b.sum())
                    if om_sum > 0.0:
                        post_w = np.ascontiguousarray(
                            post_s_loso[b_lo_i:b_hi_i] * max(0.0, 1.0 - om_sum), dtype=np.float64
                        )
                        own_post_by_bin[b] = (ps0, ps1, post_w, np.ascontiguousarray(omitted_b, dtype=np.float64))
                    else:
                        own_post_by_bin[b] = (
                            ps0, ps1, np.ascontiguousarray(post_s_loso[b_lo_i:b_hi_i], dtype=np.float64), None
                        )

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
                ps0_b, ps1_b, post_w, omitted_b = own_post_by_bin[b]
                # Order matters: contract_site_zone_bin_const overwrites z_gp ('='), whereas
                # contract_site_zone_meiosis accumulates ('+=').
                if omitted_b is not None:
                    contract_site_zone_bin_const(
                        z_gp, b_lo_i, omitted_b, kind0, kind1,
                        q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, wb, S,
                    )
                contract_site_zone_meiosis(
                    z_gp, b_lo_i, ps0_b, ps1_b, post_w, kind0, kind1,
                    q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, S,
                )
            else:
                contract_site_zone_bin_const(
                    z_gp, b_lo_i, post_bin[b], kind0, kind1,
                    q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, wb, S,
                )
        zones.append((s_lo, s_hi, z_gp))
        if refine.return_parent_state:
            sb_z = site_bin[s_lo:s_hi]
            h0, h1 = align_parent_homologues(z_gp, model.X[n, 0, sb_z], model.X[n, 1, sb_z])
            for b in range(lo_b, hi_b + 1):
                b_lo_i = int(bin_first[b]) - s_lo
                b_hi_i = int(bin_last[b]) - s_lo
                if b_hi_i > b_lo_i:
                    my_site_hom[b] = (
                        np.ascontiguousarray(h0[b_lo_i:b_hi_i]),
                        np.ascontiguousarray(h1[b_lo_i:b_hi_i]),
                    )

    parent_out = ParentHomologues(my_bin_h0, my_bin_h1, my_site_hom) if refine.return_parent_state else None
    return prop_bin, zones, parent_out


__all__ = [
    "CalibrationReference",
    "ParentHomologues",
    "SwitchRefineContext",
    "align_parent_homologues",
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
