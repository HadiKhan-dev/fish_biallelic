"""Post-solve topological parent-uncertainty propagation, site-level switch-zone HMM, and interior departure calibration.

Purely downstream inside family_phase (after both LabelModel solves converge; zero upstream feedback):
  1. Per-contig interior departure calibration (``interior_release_epsilon``): filters painting's already-saved
     reference cells to interior bins at least ``INTERIOR_SWITCH_DISTANCE`` bins from every unordered MAP pair switch
     edge in either solve, streams every eligible cell and solves the 1-D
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

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import math
import threading
from typing import Any

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel, overload_table
from ..shared.cohort import dosage_window
from ..shared.recombination import haldane_fraction
from ..shared.yield_loss import (
    _PROB_FLOOR,
    PhaseYieldContext,
    library_allele_balance,
)
from .gauge_fb import (
    EmScratch,
    GaugeGrid,
    GaugeParams,
    GaugeWorkspace,
    ParentZone,
    SiteEvidence,
    YieldData,
    _NEG_GUARD,
    _gl_info_weight,
    site_em_tile_log,
    site_zone_fb_bwd_chunk,
    site_zone_fb_fwd_chunk,
    site_zone_fb_gauge,
    site_zone_fb_gauge_log,
    site_zone_fb_gauge_with_next,
)
from .inputs import apply_protected_edges, index_protected, interval_hits_protected
from .kernels import slot_init
from .model import pedigree_depths
from .parameters import (
    CAL_REF_MIN_CELLS,
    CAL_REF_RATE_FLOOR,
    CAL_REF_RATE_LIMIT,
    INTERIOR_MARGIN_MAX_SITES,
    INTERIOR_MARGIN_MIN_SITES,
    INTERIOR_MARGIN_MORGANS,
    INTERIOR_SWITCH_DISTANCE,
    LABEL_SWITCH_MINIMUM,
    MEIOSIS_SWITCH_MINIMUM,
    SWITCH_ZONE_PAD_BINS,
    SWITCH_ZONE_PAD_MAX_SITES,
    SWITCH_ZONE_PAD_MIN_SITES,
    SWITCH_ZONE_PAD_MORGANS,
    SWITCH_ZONE_READ_CUTOFF_MULTIPLIER,
    SWITCH_ZONE_TV_THRESHOLD,
)
from .transitions import (
    NEG,
    ONE_MINUS_EPS as _ONE_MINUS_EPS,  # noqa: F401
    failure_edge_params as _failure_edge_params,  # noqa: F401
    log_rate_slots,
    step_lin_rates_bwd_2d as _step_lin_bwd_2d,  # noqa: F401
    step_lin_rates_fwd_2d as _step_lin_fwd_2d,  # noqa: F401
    step_log_rates_bwd_2d,
    step_log_rates_fwd_2d,
)

_EMPTY_F2 = np.empty((0, 0), dtype=np.float64)
_EMPTY_F2.setflags(write=False)
_EMPTY_F2_W = np.empty((0, 0), dtype=np.float64)
_EMPTY_F3_W = np.empty((0, 0, 0), dtype=np.float64)
_EMPTY_F4_W = np.empty((0, 0, 0, 0), dtype=np.float64)
_EMPTY_I1_W = np.empty(0, dtype=np.int64)
_EMPTY_I32_RO = np.empty(0, dtype=np.int32)
_EMPTY_I32_RO.setflags(write=False)
_EMPTY_I32_2_RO = np.empty((0, 2), dtype=np.int32)
_EMPTY_I32_2_RO.setflags(write=False)

# Per-query step cap for two-sided sub-threshold half-mass search in _resolve_orient_distances.
# Guarantees strict O((B + B_zone) S^2) worst-case time while staying exact on every segment <= 256 bins
# and on arbitrarily distant sparse pairs (complement-skip jumps traverse zero/sub-complement runs in O(1)).
_MAX_HALF_MASS_STEPS = 256
# Upper site cap and target float64 byte budget for one materialised post_g[W, n0, n1, out_g] chunk (16 MiB).
# Longer runs propagate exact log-space forward/backward boundary checkpoints at the resulting stride;
# chk_alpha + chk_beta is ~2 MiB at W=1M, K=30, stride=16_384 (~9-36 MiB under the 16 MiB chunk cap), and
# _ChunkedZoneRunner also retains per-zone site metadata vectors (temper_z, r_site, rho_site, d_site, sb_local,
# tg_site, y_slot_z) plus child_em_site while the lazy zone posterior remains alive.
_ZONE_CHUNK_SITES = 16_384
_ZONE_CHUNK_BYTES = 16 << 20

# Smooth exponential-decay orientation pooling (D10-17): per-step decay gamma = 1e-12 in log-mass space plus
# conjugate prior mass 1e-12 per bin gives C^inf crossover at local mass ~1e-12 (eliminating both the 1e-12
# presence cliff and the 256-bin cap), shrinks exp(-40) numerical tails smoothly to 0.5, preserves honest 50/50
# local bins and nearest-distance dominance to <1e-11, and never underflows at any B.
_ORIENT_LOG_GAMMA = math.log(1e-12)
_ORIENT_PRIOR_MASS = 1e-12

_OVERLOADS = overload_table(
    {
        "_cal_ref_sample_bounds": "i64[1]:ro, i32[1]:ro, i64, i64",
        "_interior_epsilon_score_stream": "f64[2]:ro, i64[1], i64[1], i32[1]:ro, i64, i64[1], f64[2], f64, f64",
        "_interior_epsilon_score_batch": "f64[2]:ro, i64[1], i64[1], i32[1]:ro, i64, i64[1], f64[2], f64, f64[1]",
        "_interior_epsilon_derivs_stream": "f64[2]:ro, i64[1], i64[1], i32[1]:ro, i64, i64[1], f64[2], f64, f64",
        "_contract_sparse_core": (
            "f64[3], i64, f64[3], b, i64, i64, f64[2]:ro, f64[2]:ro, b, f64[2]:ro, f64[2]:ro, b, i64, i64"
        ),
        "_unlinked_parent_bin_marginals": "f64[4], f64[4]",
        "_joint_bin_posteriors_g": "f64[4], f64[4]",
        "read_sharing_temper": "i64[1], f32[2], f64, f64",
        "_step_log_fwd_2d": "f64[2], i64, i64, f64*5, f64[1]",
        "_step_log_bwd_2d": "f64[2], i64, i64, f64*5, f64[1]",
        "_boundary_step_log_dense": "f64[2], i64, i64, f64*4, f64[1], b, omit(-1.0)|f64",
        "_pool_orient_ratios": "f64[3]:ro, i64[1]:ro, i64[1]:ro",
    }
)

@dataclass(frozen=True)
class CalibrationReference:
    """Painting's saved per-contig held-out calibration reference tape (coefficients, offsets, markers)."""

    coefficients: np.ndarray
    offsets: np.ndarray
    markers: np.ndarray
    # Optional task-local cursor, one next cell per sample plus the last coordinate consumed.
    # The production contig task walks components in order and never shares it across workers.
    cursor: np.ndarray | None = None


@dataclass(frozen=True)
class StreamedCalibrationReference:
    """Lazy sample-slab-streamed calibration reference (O(shard_bytes + N) RAM)."""

    offsets: np.ndarray
    shard_iter: Callable[[], Iterator[tuple[int, int, np.ndarray, Mapping[str, np.ndarray]]]]
    min_marker: int | None = None
    max_marker: int | None = None

    def iter_shards(self) -> Iterator[tuple[int, int, np.ndarray, Mapping[str, np.ndarray]]]:
        return self.shard_iter()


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
    bin_cum_morgans: np.ndarray | None = None
    copy_switch_rate: float | None = None
    protected_index: tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]] | None = None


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
    depth = pedigree_depths(par)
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
    diff = np.zeros(n_bins + 1, dtype=np.int64)
    edges = np.asarray(sw_edges, dtype=np.int64)
    if not use_geom:
        lo = np.maximum(0, edges - min_bins)
        hi = np.minimum(n_bins, edges + min_bins)
        valid = lo < hi
        if valid.any():
            np.add.at(diff, lo[valid], 1)
            np.add.at(diff, hi[valid], -1)
        return np.cumsum(diff[:-1]) > 0
    assert dm is not None and counts is not None
    # Cushion above float64 interval-subtraction ULP drift at 500-1000 cM (~2e-15 M/edge) and far below 0.05 cM.
    m_target = max(0.0, float(min_morgans) - max(1e-11, float(min_morgans) * 1e-9))
    min_s = int(min_sites)
    max_s = int(max_sites)
    # Use forward prefix sums for right flanks and reversed prefix sums for left flanks so chromosome mirroring
    # compares identical float64 sums bit-for-bit, with exact int64 prefix sums for site counts.
    cum_fwd = np.empty(n_bins, dtype=np.float64)
    cum_fwd[0] = 0.0
    np.cumsum(dm, out=cum_fwd[1:])
    cum_rev = np.empty(n_bins, dtype=np.float64)
    cum_rev[0] = 0.0
    np.cumsum(dm[::-1], out=cum_rev[1:])
    cum_c = np.empty(n_bins + 1, dtype=np.int64)
    cum_c[0] = 0
    np.cumsum(counts, out=cum_c[1:])
    # Left flanks: bins l .. e - 1 for 0 < e <= n_bins
    el = edges[(edges > 0) & (edges <= n_bins)]
    if len(el):
        l_init = np.maximum(0, el - min_bins)
        half_m = np.where(el < n_bins, 0.5 * dm[np.minimum(el - 1, max(0, n_bins - 2))], 0.0) if n_bins > 1 else 0.0
        rem = m_target - half_m
        t_init = (n_bins - 1) - l_init
        base = cum_rev[n_bins - el]
        t_m = np.where(rem > 0.0, np.searchsorted(cum_rev, base + rem, side="left"), t_init)
        l_m = (n_bins - 1) - t_m
        c_e = cum_c[el]
        l_min = np.searchsorted(cum_c, c_e - min_s, side="right") - 1
        l_max = np.searchsorted(cum_c, c_e - max_s, side="right") - 1
        l_stop = np.maximum(0, np.minimum(l_init, np.maximum(np.minimum(l_m, l_min), l_max)))
        np.add.at(diff, l_stop, 1)
        np.add.at(diff, el, -1)
    # Right flanks: bins e .. r for 0 <= e < n_bins
    er = edges[(edges >= 0) & (edges < n_bins)]
    if len(er):
        r_init = np.minimum(n_bins - 1, er + min_bins - 1)
        half_m = np.where(er > 0, 0.5 * dm[np.maximum(er - 1, 0)], 0.0) if n_bins > 1 else 0.0
        rem = m_target - half_m
        base = cum_fwd[er]
        r_m = np.where(rem > 0.0, np.searchsorted(cum_fwd, base + rem, side="left"), r_init)
        c_e = cum_c[er]
        r_min = np.searchsorted(cum_c, c_e + min_s, side="left") - 1
        r_max = np.searchsorted(cum_c, c_e + max_s, side="left") - 1
        r_stop = np.minimum(n_bins - 1, np.maximum(r_init, np.minimum(np.maximum(r_m, r_min), r_max)))
        np.add.at(diff, er, 1)
        np.add.at(diff, r_stop + 1, -1)
    return np.cumsum(diff[:-1]) > 0


def _smoothstep_scalar(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _smoothstep_f64(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _taper_band(x: float, cap: float, taper_frac: float) -> float:
    """1.0 for x <= cap, C^1 cubic taper to 0.0 at (1 + taper_frac) * cap."""
    if x <= cap:
        return 1.0
    if cap <= 0.0:
        return 0.0
    span = taper_frac * cap
    if span <= 0.0 or x >= cap + span:
        return 0.0
    return 1.0 - _smoothstep_scalar((x - cap) / span)


def padded_switch_zone_weights(
    edge_weights: np.ndarray,
    n_bins: int,
    bin_distance_morgans: np.ndarray | None,
    bin_site_counts: np.ndarray | None,
    *,
    min_bins: int = SWITCH_ZONE_PAD_BINS,
    min_morgans: float = SWITCH_ZONE_PAD_MORGANS,
    min_sites: int = SWITCH_ZONE_PAD_MIN_SITES,
    max_sites: int = SWITCH_ZONE_PAD_MAX_SITES,
    taper_frac: float = 0.2,
) -> np.ndarray:
    """float64[B] in [0, 1]: C^1-smooth symmetric switch-zone weights around active interior edges (D10-14).

    ``edge_weights`` float64[B - 1] in [0, 1] gives the activation strength of each edge ``e`` (between bins
    ``e - 1`` and ``e``). Core bins within the ``padded_switch_zone`` flank keep weight ``w_e`` verbatim; outer
    margin bins taper C^1-smoothly over a ``taper_frac`` band in ``(min_morgans, min_sites, max_sites)``.
    Strictly chromosome-mirror symmetric.
    """
    out = np.zeros(max(0, int(n_bins)), dtype=np.float64)
    if n_bins <= 1 or min_bins <= 0 or len(edge_weights) == 0:
        return out
    ew = np.asarray(edge_weights, dtype=np.float64)
    active = np.flatnonzero(ew > 0.0)
    if len(active) == 0:
        return out
    use_geom = (
        bin_distance_morgans is not None
        and bin_site_counts is not None
        and len(bin_distance_morgans) == n_bins - 1
        and len(bin_site_counts) == n_bins
    )
    dm = np.asarray(bin_distance_morgans, dtype=np.float64) if use_geom else None
    counts = np.asarray(bin_site_counts, dtype=np.int64) if use_geom else None
    min_m = float(min_morgans)
    min_s = float(min_sites)
    max_s = float(max_sites)
    tf = float(taper_frac)
    for idx in active.tolist():
        e = idx + 1
        w_e = float(ew[idx])
        if w_e > 1.0:
            w_e = 1.0
        # Left flank: b = e - 1, e - 2, ...
        # Track genetic distance & sites accumulated BEFORE entering bin b, matching padded_switch_zone's
        # stop condition so every core bin in padded_switch_zone receives weight 1.0 and outer bins taper C^1.
        dm_before = 0.0
        sites_before = 0
        for step in range(e):
            b = e - 1 - step
            if step < min_bins:
                w_flank = 1.0
            elif not use_geom:
                break
            else:
                w_need = max(_taper_band(dm_before, min_m, tf), _taper_band(float(sites_before), min_s, tf))
                w_cap = _taper_band(float(sites_before), max_s, tf)
                w_flank = w_need * w_cap
                if w_flank <= 0.0:
                    break
            val = w_e * w_flank
            if val > out[b]:
                out[b] = val
            if dm is not None:
                dm_before = 0.5 * float(dm[e - 1]) if step == 0 else dm_before + float(dm[b])
            if counts is not None:
                sites_before += int(counts[b])
        # Right flank: b = e, e + 1, ... (exact mirror of left flank)
        dm_before = 0.0
        sites_before = 0
        for step in range(n_bins - e):
            b = e + step
            if step < min_bins:
                w_flank = 1.0
            elif not use_geom:
                break
            else:
                w_need = max(_taper_band(dm_before, min_m, tf), _taper_band(float(sites_before), min_s, tf))
                w_cap = _taper_band(float(sites_before), max_s, tf)
                w_flank = w_need * w_cap
                if w_flank <= 0.0:
                    break
            val = w_e * w_flank
            if val > out[b]:
                out[b] = val
            if dm is not None:
                dm_before = 0.5 * float(dm[e - 1]) if step == 0 else dm_before + float(dm[b - 1])
            if counts is not None:
                sites_before += int(counts[b])
    return out


def interior_bin_weights(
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
    """float64[N, B] in [0, 1]: C^1-tapered interior weights (1.0 deep interior, 0.0 inside switch margin; D10-14)."""
    n_samples, _, n_bins = x_default.shape
    weights = np.ones((n_samples, n_bins), dtype=np.float64)
    if n_bins <= 1 or min_distance <= 0:
        return weights
    sw_edge = np.zeros((n_samples, n_bins - 1), dtype=np.bool_)
    for track in (x_default, x_mirror):
        u0 = np.minimum(track[:, 0], track[:, 1])
        u1 = np.maximum(track[:, 0], track[:, 1])
        sw_edge |= (u0[:, 1:] != u0[:, :-1]) | (u1[:, 1:] != u1[:, :-1])
    for n in range(n_samples):
        if not sw_edge[n].any():
            continue
        excl = padded_switch_zone_weights(
            sw_edge[n].astype(np.float64),
            n_bins,
            bin_distance_morgans,
            bin_site_counts,
            min_bins=min_distance,
            min_morgans=min_morgans,
            min_sites=min_sites,
            max_sites=max_sites,
        )
        weights[n] = 1.0 - excl
    return np.ascontiguousarray(weights, dtype=np.float64)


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


@kernel(overloads="i64[1]:ro, i32[1]:ro, i64[1], i64*2", parallel=True, cache=True, nogil=True)
def _advance_marker_bounds(offsets, markers, cursor, abs_lo, abs_hi):
    """Linear over one ordered sequence of disjoint components, even with skipped (resumed) spans."""
    size = len(offsets) - 1
    starts = np.empty(size, dtype=np.int64)
    stops = np.empty(size, dtype=np.int64)
    for row in prange(size):
        idx = cursor[row]
        end = offsets[row + 1]
        while idx < end and markers[idx] < abs_lo:
            idx += 1
        starts[row] = idx
        while idx < end and markers[idx] < abs_hi:
            idx += 1
        stops[row] = idx
        cursor[row] = idx
    cursor[size] = abs_hi
    return starts, stops


@kernel(overloads=_OVERLOADS["_cal_ref_sample_bounds"], parallel=True, cache=True, nogil=True)
def _cal_ref_sample_bounds(offsets, markers, abs_lo, abs_hi):
    """Per-sample half-open index range ``[starts[n], stops[n])`` where sorted ``markers`` lie in ``[abs_lo, abs_hi)``."""
    n_samples = len(offsets) - 1
    starts = np.empty(n_samples, dtype=np.int64)
    stops = np.empty(n_samples, dtype=np.int64)
    for n in prange(n_samples):
        o0 = offsets[n]
        o1 = offsets[n + 1]
        lo = o0
        hi = o1
        while lo < hi:
            mid = (lo + hi) >> 1
            if np.int64(markers[mid]) < abs_lo:
                lo = mid + 1
            else:
                hi = mid
        starts[n] = lo
        hi = o1
        while lo < hi:
            mid = (lo + hi) >> 1
            if np.int64(markers[mid]) < abs_hi:
                lo = mid + 1
            else:
                hi = mid
        stops[n] = lo
    return starts, stops


@kernel(overloads=_OVERLOADS["_interior_epsilon_score_stream"], parallel=True, cache=True, nogil=True)
def _interior_epsilon_score_stream(coefficients, starts, stops, markers, abs_lo, obs_bins, interior, d, eps):
    """Exact zero-copy streaming derivative of negative log likelihood w.r.t. common eps over weighted interior cells.

    Accepts either bool[N, B] or continuous float64[N, B] interior weights (D10-13/D10-14). Evaluates every interior
    cell directly in place without striding or copy buffers, so the objective is strictly invariant under chromosome
    mirror, sample permutation, 0/1 allele swap, and periodic site patterns (M-H20, A37-04).
    """
    n_samples = len(starts)
    span = len(obs_bins)
    rows = np.empty(n_samples, dtype=np.float64)
    valid_weights = np.empty(n_samples, dtype=np.float64)
    keep = 1.0 - eps
    for n in prange(n_samples):
        score = 0.0
        w_valid = 0.0
        for i in range(starts[n], stops[n]):
            rel = int(markers[i]) - abs_lo
            if 0 <= rel < span:
                b = obs_bins[rel]
                if b >= 0:
                    w = interior[n, b]
                    if w > 0.0:
                        a0 = coefficients[i, 0]
                        a1 = coefficients[i, 1]
                        a2 = coefficients[i, 2]
                        bg = coefficients[i, 3]
                        a = a0 + d * (a1 + d * a2)
                        q = keep * a + eps * bg
                        if q > 0.0:
                            score -= w * (bg - a) / q
                            w_valid += w
        rows[n] = score
        valid_weights[n] = w_valid
    return rows, valid_weights


@kernel(overloads=_OVERLOADS["_interior_epsilon_score_batch"], parallel=True, cache=True, nogil=True)
def _interior_epsilon_score_batch(coefficients, starts, stops, markers, abs_lo, obs_bins, interior, d, eps_arr):
    """Evaluate exact interior-cell scores and valid weights for ``K`` candidate eps values in one memory pass."""
    n_samples = len(starts)
    k_eps = len(eps_arr)
    span = len(obs_bins)
    rows = np.empty((k_eps, n_samples), dtype=np.float64)
    valid_weights = np.empty((k_eps, n_samples), dtype=np.float64)
    keep_arr = np.empty(k_eps, dtype=np.float64)
    for j in range(k_eps):
        keep_arr[j] = 1.0 - eps_arr[j]
    for n in prange(n_samples):
        sc = np.zeros(k_eps, dtype=np.float64)
        vw = np.zeros(k_eps, dtype=np.float64)
        for i in range(starts[n], stops[n]):
            rel = int(markers[i]) - abs_lo
            if 0 <= rel < span:
                b = obs_bins[rel]
                if b >= 0:
                    w = interior[n, b]
                    if w > 0.0:
                        a0 = coefficients[i, 0]
                        a1 = coefficients[i, 1]
                        a2 = coefficients[i, 2]
                        bg = coefficients[i, 3]
                        a = a0 + d * (a1 + d * a2)
                        diff = bg - a
                        wd = w * diff
                        for j in range(k_eps):
                            q = keep_arr[j] * a + eps_arr[j] * bg
                            if q > 0.0:
                                sc[j] -= wd / q
                                vw[j] += w
        for j in range(k_eps):
            rows[j, n] = sc[j]
            valid_weights[j, n] = vw[j]
    return rows, valid_weights


@kernel(overloads=_OVERLOADS["_interior_epsilon_derivs_stream"], parallel=True, cache=True, nogil=True)
def _interior_epsilon_derivs_stream(coefficients, starts, stops, markers, abs_lo, obs_bins, interior, d, eps):
    """Single-pass exact ``(S_data, S'_data, S''_data, valid_weights)`` at ``eps`` for cubic Halley convergence."""
    n_samples = len(starts)
    span = len(obs_bins)
    s_rows = np.empty(n_samples, dtype=np.float64)
    d1_rows = np.empty(n_samples, dtype=np.float64)
    d2_rows = np.empty(n_samples, dtype=np.float64)
    valid_weights = np.empty(n_samples, dtype=np.float64)
    keep = 1.0 - eps
    for n in prange(n_samples):
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        w_valid = 0.0
        for i in range(starts[n], stops[n]):
            rel = int(markers[i]) - abs_lo
            if 0 <= rel < span:
                b = obs_bins[rel]
                if b >= 0:
                    w = interior[n, b]
                    if w > 0.0:
                        a0 = coefficients[i, 0]
                        a1 = coefficients[i, 1]
                        a2 = coefficients[i, 2]
                        bg = coefficients[i, 3]
                        a = a0 + d * (a1 + d * a2)
                        q = keep * a + eps * bg
                        if q > 0.0:
                            r = (bg - a) / q
                            wr = w * r
                            s0 -= wr
                            wr2 = wr * r
                            s1 += wr2
                            s2 -= 2.0 * wr2 * r
                            w_valid += w
        s_rows[n] = s0
        d1_rows[n] = s1
        d2_rows[n] = s2
        valid_weights[n] = w_valid
    return s_rows, d1_rows, d2_rows, valid_weights


def _solve_eb_root(eval_batch, eval_derivs, m0: float, eps0: float) -> float | None:
    """Solve strictly increasing ``S_EB(eps) = 0`` on ``[CAL_REF_RATE_FLOOR, CAL_REF_RATE_LIMIT]`` in ~4 passes."""
    def _eb_score(data_slope: float, eps: float) -> float:
        if m0 <= 0.0:
            return data_slope
        return data_slope + m0 * (eps - eps0) / (eps * (1.0 - eps))

    def _eb_derivs(d0: float, d1: float, d2: float, eps: float) -> tuple[float, float, float]:
        if m0 <= 0.0:
            return d0, d1, d2
        one_me = 1.0 - eps
        inv_e = 1.0 / eps
        inv_1me = 1.0 / one_me
        s = d0 + m0 * (eps - eps0) * inv_e * inv_1me
        ds = d1 + m0 * ((1.0 - eps0) * inv_1me * inv_1me + eps0 * inv_e * inv_e)
        d2s = d2 + 2.0 * m0 * ((1.0 - eps0) * inv_1me * inv_1me * inv_1me - eps0 * inv_e * inv_e * inv_e)
        return s, ds, d2s

    # Pass 1: 4-point single-pass probe (endpoints + 2 log anchors -> 1 AVX2 vdivpd).
    p1_eps = np.array([CAL_REF_RATE_FLOOR, 1e-6, 1e-3, CAL_REF_RATE_LIMIT], dtype=np.float64)
    p1_res = eval_batch(p1_eps)
    d_lo, w_lo = p1_res[0]
    if w_lo <= 0.0 or not math.isfinite(d_lo):
        return None
    s_lo = _eb_score(d_lo, CAL_REF_RATE_FLOOR)
    if s_lo >= 0.0:
        return CAL_REF_RATE_FLOOR
    d_hi, w_hi = p1_res[-1]
    if w_hi <= 0.0 or not math.isfinite(d_hi):
        return None
    s_hi = _eb_score(d_hi, CAL_REF_RATE_LIMIT)
    if s_hi <= 0.0:
        return CAL_REF_RATE_LIMIT

    br_lo, br_hi = CAL_REF_RATE_FLOOR, CAL_REF_RATE_LIMIT
    for k in range(1, len(p1_eps) - 1):
        dk, wk = p1_res[k]
        if wk > 0.0 and math.isfinite(dk):
            ek = float(p1_eps[k])
            sk = _eb_score(dk, ek)
            if sk == 0.0:
                return ek
            if sk < 0.0:
                br_lo, s_lo = ek, sk
            else:
                br_hi, s_hi = ek, sk
                break

    # Pass 2: 8-point log-spaced refinement inside (br_lo, br_hi) -> narrows bracket to <= ~1.9x width.
    if br_hi - br_lo > CAL_REF_RATE_FLOOR:
        ratio = br_hi / br_lo
        if ratio > 2.0:
            p2_eps = np.geomspace(br_lo, br_hi, 10)[1:-1]
        else:
            p2_eps = np.linspace(br_lo, br_hi, 10)[1:-1]
        p2_res = eval_batch(np.ascontiguousarray(p2_eps, dtype=np.float64))
        for k in range(len(p2_eps)):
            dk, wk = p2_res[k]
            if wk > 0.0 and math.isfinite(dk):
                ek = float(p2_eps[k])
                sk = _eb_score(dk, ek)
                if sk == 0.0:
                    return ek
                if sk < 0.0:
                    br_lo, s_lo = ek, sk
                else:
                    br_hi, s_hi = ek, sk
                    break

    # Safeguarded cubic Halley iterations (typically 2 passes to < CAL_REF_RATE_FLOOR).
    frac = max(0.05, min(0.95, -s_lo / (s_hi - s_lo))) if s_hi > s_lo else 0.5
    eps = br_lo * math.pow(br_hi / br_lo, frac) if (br_hi / br_lo) > 1.5 else (br_lo + frac * (br_hi - br_lo))
    tol = CAL_REF_RATE_FLOOR
    for it in range(32):
        d0, d1, d2, wv = eval_derivs(eps)
        if wv <= 0.0 or not (math.isfinite(d0) and math.isfinite(d1) and math.isfinite(d2)):
            eps = 0.5 * (br_lo + br_hi)
            continue
        s, ds, d2s = _eb_derivs(d0, d1, d2, eps)
        if s == 0.0:
            return eps
        if s < 0.0:
            br_lo, s_lo = eps, s
        else:
            br_hi, s_hi = eps, s
        if br_hi - br_lo <= tol:
            return 0.5 * (br_lo + br_hi)
        if ds > 0.0:
            n_step = s / ds
            denom = ds - 0.5 * n_step * d2s
            h_step = (s / denom) if (denom > 0.0 and math.isfinite(denom)) else n_step
            cand = eps - h_step
            if abs(n_step) <= 0.5 * tol and abs(h_step) <= 0.5 * tol:
                return cand if br_lo < cand < br_hi else eps
            if br_lo < cand < br_hi:
                eps = cand
                continue
        # Safeguard fallback: secant or bisection strictly inside (br_lo, br_hi).
        if it % 2 == 0 and s_hi > s_lo:
            sec = br_lo - s_lo * (br_hi - br_lo) / (s_hi - s_lo)
            margin = 0.05 * (br_hi - br_lo)
            if br_lo + margin < sec < br_hi - margin:
                eps = sec
                continue
        eps = math.sqrt(br_lo * br_hi) if (br_hi / br_lo) > 4.0 else 0.5 * (br_lo + br_hi)
    return 0.5 * (br_lo + br_hi)


def _readonly_contiguous(arr: np.ndarray, dtype) -> np.ndarray:
    """Zero-copy read-only view of a C-contiguous ndarray so Numba dispatches one readonly=True overload."""
    out = np.ascontiguousarray(arr, dtype=dtype).view()
    out.setflags(write=False)
    return out


def interior_release_epsilon(
    cal_ref: CalibrationReference | StreamedCalibrationReference | Any | None,
    abs_lo: int,
    obs_bins: np.ndarray,
    interior: np.ndarray,
    allele_misread: float,
    saved_epsilon: float,
    *,
    min_cells: int = CAL_REF_MIN_CELLS,
) -> float:
    """Empirical-Bayes 1-D strictly concave common outlier rate on weighted interior cal_ref cells (D10-13).

    Adds a conjugate Beta prior of strength ``m_0 = max(0, min_cells)`` pseudo-observations centered at
    ``eps_0 = min(max(saved_epsilon, CAL_REF_RATE_FLOOR), CAL_REF_RATE_LIMIT)``, yielding a strictly monotone
    posterior score ``S_EB(eps) = S_data(eps) + m_0 * (eps - eps_0) / (eps * (1 - eps))`` that transitions C^inf
    smoothly for all cell counts ``n >= 0`` (eliminating the 63 -> 64 cell cliff) and reduces identically to
    ``saved_epsilon`` when zero valid interior cells exist. Returns ``min(saved_epsilon, eps_int)``.
    """
    saved = float(saved_epsilon)
    if cal_ref is None or saved <= CAL_REF_RATE_FLOOR or len(obs_bins) == 0 or interior.size == 0:
        return saved
    offsets = _readonly_contiguous(cal_ref.offsets, np.int64)
    n_samples = len(offsets) - 1
    if n_samples != interior.shape[0] or n_samples == 0 or int(offsets[-1]) == 0:
        return saved
    obs_bins_w = np.require(obs_bins, dtype=np.int64, requirements=("C", "W"))
    interior_w = np.require(interior, dtype=np.float64, requirements=("C", "W"))
    abs_lo_i = int(abs_lo)
    abs_hi_i = abs_lo_i + len(obs_bins_w)
    d = float(allele_misread)
    m0 = float(max(0, int(min_cells)))
    eps0 = min(max(saved, CAL_REF_RATE_FLOOR), CAL_REF_RATE_LIMIT)

    iter_shards_fn = getattr(cal_ref, "iter_shards", None)
    if callable(iter_shards_fn):
        min_marker = getattr(cal_ref, "min_marker", None)
        max_marker = getattr(cal_ref, "max_marker", None)
        if (min_marker is not None and int(min_marker) >= abs_hi_i) or (
            max_marker is not None and int(max_marker) < abs_lo_i
        ):
            return saved

        def _iter_valid_shards():
            for r0, r1, local_offsets, slab in iter_shards_fn():
                r0_i, r1_i = int(r0), int(r1)
                if r1_i <= r0_i:
                    continue
                if r0_i < 0 or r1_i > n_samples:
                    from ...core.errors import InvariantError

                    raise InvariantError(
                        f"calibration reference shard slab ({r0_i}, {r1_i}) exceeds {n_samples} samples"
                    )
                inter_s = interior_w[r0_i:r1_i]
                if not bool(np.any(inter_s > 0)):
                    continue
                loc_off = _readonly_contiguous(local_offsets, np.int64)
                if len(loc_off) != (r1_i - r0_i) + 1:
                    from ...core.errors import InvariantError

                    raise InvariantError(
                        f"calibration reference shard ({r0_i}, {r1_i}) has invalid local offsets length {len(loc_off)}"
                    )
                if int(loc_off[-1]) == 0:
                    continue
                marks_s = _readonly_contiguous(slab["markers"], np.int32)
                coeffs_s = _readonly_contiguous(slab["coefficients"], np.float64)
                with bounded_team(r1_i - r0_i):
                    st_s, sp_s = _cal_ref_sample_bounds(loc_off, marks_s, abs_lo_i, abs_hi_i)
                if int((sp_s - st_s).sum()) == 0:
                    continue
                yield r0_i, r1_i, inter_s, marks_s, coeffs_s, st_s, sp_s

        def _stream_batch(eps_arr: np.ndarray) -> list[tuple[float, float]]:
            k_eps = len(eps_arr)
            row_sums = np.zeros((k_eps, n_samples), dtype=np.float64)
            w_sums = np.zeros((k_eps, n_samples), dtype=np.float64)
            for r0_i, r1_i, inter_s, marks_s, coeffs_s, st_s, sp_s in _iter_valid_shards():
                with bounded_team(r1_i - r0_i):
                    rows_s, vw_s = _interior_epsilon_score_batch(
                        coeffs_s, st_s, sp_s, marks_s, abs_lo_i, obs_bins_w, inter_s, d, eps_arr
                    )
                row_sums[:, r0_i:r1_i] += rows_s
                w_sums[:, r0_i:r1_i] += vw_s
            return [
                (float(np.sort(row_sums[j]).sum()), float(np.sort(w_sums[j]).sum()))
                for j in range(k_eps)
            ]

        def _stream_derivs(eps: float) -> tuple[float, float, float, float]:
            s0_all = np.zeros(n_samples, dtype=np.float64)
            s1_all = np.zeros(n_samples, dtype=np.float64)
            s2_all = np.zeros(n_samples, dtype=np.float64)
            w_all = np.zeros(n_samples, dtype=np.float64)
            ev = float(eps)
            for r0_i, r1_i, inter_s, marks_s, coeffs_s, st_s, sp_s in _iter_valid_shards():
                with bounded_team(r1_i - r0_i):
                    r0_s, r1_s, r2_s, vw_s = _interior_epsilon_derivs_stream(
                        coeffs_s, st_s, sp_s, marks_s, abs_lo_i, obs_bins_w, inter_s, d, ev
                    )
                s0_all[r0_i:r1_i] += r0_s
                s1_all[r0_i:r1_i] += r1_s
                s2_all[r0_i:r1_i] += r2_s
                w_all[r0_i:r1_i] += vw_s
            return (
                float(np.sort(s0_all).sum()),
                float(np.sort(s1_all).sum()),
                float(np.sort(s2_all).sum()),
                float(np.sort(w_all).sum()),
            )

        eps_int = _solve_eb_root(_stream_batch, _stream_derivs, m0, eps0)
        return saved if eps_int is None else min(saved, eps_int)

    markers = _readonly_contiguous(cal_ref.markers, np.int32)
    coefficients = _readonly_contiguous(cal_ref.coefficients, np.float64)
    cursor = getattr(cal_ref, "cursor", None)
    with bounded_team(n_samples):
        if cursor is not None and cursor[-1] <= abs_lo_i:
            starts, stops = _advance_marker_bounds(offsets, markers, cursor, abs_lo_i, abs_hi_i)
        else:
            starts, stops = _cal_ref_sample_bounds(offsets, markers, abs_lo_i, abs_hi_i)
    if int((stops - starts).sum()) == 0:
        return saved

    def _mem_batch(eps_arr: np.ndarray) -> list[tuple[float, float]]:
        with bounded_team(n_samples):
            rows, vweights = _interior_epsilon_score_batch(
                coefficients, starts, stops, markers, abs_lo_i, obs_bins_w, interior_w, d, eps_arr
            )
        return [
            (float(np.sort(rows[j]).sum()), float(np.sort(vweights[j]).sum()))
            for j in range(len(eps_arr))
        ]

    def _mem_derivs(eps: float) -> tuple[float, float, float, float]:
        with bounded_team(n_samples):
            r0, r1, r2, vw = _interior_epsilon_derivs_stream(
                coefficients, starts, stops, markers, abs_lo_i, obs_bins_w, interior_w, d, float(eps)
            )
        return (
            float(np.sort(r0).sum()),
            float(np.sort(r1).sum()),
            float(np.sort(r2).sum()),
            float(np.sort(vw).sum()),
        )

    eps_int = _solve_eb_root(_mem_batch, _mem_derivs, m0, eps0)
    return saved if eps_int is None else min(saved, eps_int)


@kernel(overloads=_OVERLOADS["_contract_sparse_core"], cache=True, nogil=True)
def _contract_sparse_core(
    out, out_offset, post_3d, post_is_const, kind0, kind1,
    p0_h0, p0_h1, p0_is_site, p1_h0, p1_h1, p1_is_site, n_rows, S,
):
    """Unified O(n_rows * S^2) sparse contraction of post_3d with parent homologue marginals into out[out_offset:].

    Exploits Q_k[i, 2 + s, s] = 1 (identity on non-copy/free states) and Q_k[i, 0..1, :] = parent homologue marginals:
    four exact additive cases (free, free), (copy, free), (free, copy), (copy, copy) with zero Q allocations.
    """
    off0 = 2 if kind0 == 1 else 0
    off1 = 2 if kind1 == 1 else 0
    for i in range(n_rows):
        dst = out_offset + i
        pi = 0 if post_is_const else i
        r0 = i if p0_is_site else 0
        r1 = i if p1_is_site else 0
        # Case 1: (free/non-copy, free/non-copy)
        for l0 in range(S):
            s0 = off0 + l0
            for l1 in range(S):
                out[dst, l0, l1] = post_3d[pi, s0, off1 + l1]
        # Case 2: (copy, free/non-copy)
        if kind0 == 1:
            for l0 in range(S):
                h0 = p0_h0[r0, l0]
                h1 = p0_h1[r0, l0]
                if h0 != 0.0 or h1 != 0.0:
                    for l1 in range(S):
                        j = off1 + l1
                        out[dst, l0, l1] += post_3d[pi, 0, j] * h0 + post_3d[pi, 1, j] * h1
        # Case 3: (free/non-copy, copy)
        if kind1 == 1:
            for l0 in range(S):
                s0 = off0 + l0
                p0 = post_3d[pi, s0, 0]
                p1 = post_3d[pi, s0, 1]
                if p0 != 0.0 or p1 != 0.0:
                    for l1 in range(S):
                        out[dst, l0, l1] += p0 * p1_h0[r1, l1] + p1 * p1_h1[r1, l1]
        # Case 4: (copy, copy)
        if kind0 == 1 and kind1 == 1:
            c00 = post_3d[pi, 0, 0]
            c01 = post_3d[pi, 0, 1]
            c10 = post_3d[pi, 1, 0]
            c11 = post_3d[pi, 1, 1]
            for l0 in range(S):
                a0 = p0_h0[r0, l0]
                a1 = p0_h1[r0, l0]
                w0 = c00 * a0 + c10 * a1
                w1 = c01 * a0 + c11 * a1
                if w0 != 0.0 or w1 != 0.0:
                    for l1 in range(S):
                        out[dst, l0, l1] += w0 * p1_h0[r1, l1] + w1 * p1_h1[r1, l1]


def contract_bin_b1(post, kind0, kind1, p0_hom0, p0_hom1, p1_hom0, p1_hom1, S):
    """Exact O(B * S^2) sparse contraction of post[B, n0, n1] with parent homologue marginals -> float64[B, S, S]."""
    post_w = np.require(post, dtype=np.float64, requirements=("C", "W"))
    B = post_w.shape[0]
    S_i = int(S)
    out = np.zeros((B, S_i, S_i), dtype=np.float64)
    _contract_sparse_core(
        out, 0, post_w, False, int(kind0), int(kind1),
        _readonly_contiguous(p0_hom0, np.float64), _readonly_contiguous(p0_hom1, np.float64), True,
        _readonly_contiguous(p1_hom0, np.float64), _readonly_contiguous(p1_hom1, np.float64), True,
        B, S_i,
    )
    return out


def contract_site_zone_bin_const(
    z_gp, out_offset, post_b, kind0, kind1, p0_h0, p0_h1, p0_is_site, p1_h0, p1_h1, p1_is_site, wb, S
):
    """Exact O(wb * S^2) contraction of constant bin-level meiosis posterior post_b[n0, n1] with site-level parent Q."""
    post_3d = np.require(post_b, dtype=np.float64, requirements=("C", "W"))[None, :, :]
    _contract_sparse_core(
        z_gp, int(out_offset), post_3d, True, int(kind0), int(kind1),
        _readonly_contiguous(p0_h0, np.float64), _readonly_contiguous(p0_h1, np.float64), bool(p0_is_site),
        _readonly_contiguous(p1_h0, np.float64), _readonly_contiguous(p1_h1, np.float64), bool(p1_is_site),
        int(wb), int(S),
    )


def contract_site_zone_meiosis(
    z_gp, out_offset, post_w, kind0, kind1, p0_h0, p0_h1, p0_is_site, p1_h0, p1_h1, p1_is_site, S
):
    """Exact O(wb * S^2) contraction of dense site-level posterior post_w[wb, n0, n1] with parent marginals."""
    post_3d = np.require(post_w, dtype=np.float64, requirements=("C", "W"))
    _contract_sparse_core(
        z_gp, int(out_offset), post_3d, False, int(kind0), int(kind1),
        _readonly_contiguous(p0_h0, np.float64), _readonly_contiguous(p0_h1, np.float64), bool(p0_is_site),
        _readonly_contiguous(p1_h0, np.float64), _readonly_contiguous(p1_h1, np.float64), bool(p1_is_site),
        post_3d.shape[0], int(S),
    )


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


@kernel(overloads=_OVERLOADS["_joint_bin_posteriors_g"], cache=True, nogil=True)
def _joint_bin_posteriors_g(alpha, beta):
    """Exact normalized per-gauge bin posteriors float64[B, n0, n1, G] from alpha, beta [B, n0, n1, G]."""
    B, n0, n1, G = alpha.shape
    out = np.zeros((B, n0, n1, G), dtype=np.float64)
    for b in range(B):
        top = NEG
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    a = alpha[b, s0, s1, g]
                    bt = beta[b, s0, s1, g]
                    if a > _NEG_GUARD and bt > _NEG_GUARD:
                        val = a + bt
                        if val > top:
                            top = val
        if top <= _NEG_GUARD:
            continue
        z = 0.0
        for s0 in range(n0):
            for s1 in range(n1):
                for g in range(G):
                    a = alpha[b, s0, s1, g]
                    bt = beta[b, s0, s1, g]
                    if a > _NEG_GUARD and bt > _NEG_GUARD:
                        d = (a + bt) - top
                        if d > -745.0:
                            w = math.exp(d)
                            out[b, s0, s1, g] = w
                            z += w
        if z > 0.0:
            inv_z = 1.0 / z
            for s0 in range(n0):
                for s1 in range(n1):
                    for g in range(G):
                        out[b, s0, s1, g] *= inv_z
    return out


@kernel(overloads=_OVERLOADS["read_sharing_temper"], cache=True, nogil=True)
def read_sharing_temper(pos_z, gl_z, carry_bp, cutoff_mult):
    """Exact O(W) Kish read-sharing design effect float64[W] via forward+backward Laplace recurrence (D10-16).

    Computes ``1 + w[i] * sum_{j != i} w[j] * exp(-|pos[i] - pos[j]| / carry_bp)`` in exact O(W) time using
    smooth site-information weights ``w[i] = _gl_info_weight(gl_z[i])`` in ``[0, 1]`` (``0`` on flat/unobserved GLs,
    ``1`` on covered informative GLs, C^1 smoothstep on ``(1e-6, 1e-3)`` relative spread). Returns >= 1.0 everywhere;
    equals 1.0 exactly when carry_bp <= 0.0, non-finite, or a site is unobserved. Strictly mirror-symmetric.
    """
    W = len(pos_z)
    out = np.ones(W, dtype=np.float64)
    if not (carry_bp > 0.0) or not math.isfinite(carry_bp) or W <= 1:
        return out
    wts = np.empty(W, dtype=np.float64)
    for i in range(W):
        wts[i] = _gl_info_weight(float(gl_z[i, 0]), float(gl_z[i, 1]), float(gl_z[i, 2]))
    inv_c = 1.0 / carry_bp
    acc = 0.0
    prev = pos_z[0]
    for i in range(W):
        d = float(pos_z[i] - prev)
        if d > 0.0:
            x = d * inv_c
            acc = acc * math.exp(-x) if x < 700.0 else 0.0
            prev = pos_z[i]
        wi = wts[i]
        if wi > 0.0:
            out[i] += wi * acc
            acc += wi
    acc = 0.0
    prev = pos_z[W - 1]
    for i in range(W - 1, -1, -1):
        d = float(prev - pos_z[i])
        if d > 0.0:
            x = d * inv_c
            acc = acc * math.exp(-x) if x < 700.0 else 0.0
            prev = pos_z[i]
        wi = wts[i]
        if wi > 0.0:
            out[i] += wi * acc
            acc += wi
    return out


@kernel(overloads=_OVERLOADS["_step_log_fwd_2d"], cache=True, nogil=True)
def _step_log_fwd_2d(src, kind0, kind1, r_meiosis, rho_copy, d_edge, failure_rate, failure_length, ldest):
    """Exact ``O(n0 * n1)`` inclusive log-space forward transition delegating to ``transitions.step_log_rates_fwd_2d``."""
    n0, n1 = src.shape
    S = len(ldest)
    tmp = np.empty((n0, n1), dtype=np.float64)
    dst = np.empty((n0, n1), dtype=np.float64)
    slot0, slot1 = log_rate_slots(
        kind0, kind1, r_meiosis, rho_copy, d_edge, failure_rate, failure_length, ldest, _NEG_GUARD
    )
    step_log_rates_fwd_2d(src, tmp, dst, S, slot0, slot1, _NEG_GUARD)
    return dst


@kernel(overloads=_OVERLOADS["_step_log_bwd_2d"], cache=True, nogil=True)
def _step_log_bwd_2d(src, kind0, kind1, r_meiosis, rho_copy, d_edge, failure_rate, failure_length, ldest):
    """Exact ``O(n0 * n1)`` inclusive log-space backward transition delegating to ``transitions.step_log_rates_bwd_2d``."""
    n0, n1 = src.shape
    S = len(ldest)
    tmp = np.empty((n0, n1), dtype=np.float64)
    dst = np.empty((n0, n1), dtype=np.float64)
    slot0, slot1 = log_rate_slots(
        kind0, kind1, r_meiosis, rho_copy, d_edge, failure_rate, failure_length, ldest, _NEG_GUARD
    )
    step_log_rates_bwd_2d(src, tmp, dst, S, slot0, slot1, _NEG_GUARD)
    return dst


@kernel(overloads=_OVERLOADS["_boundary_step_log_dense"], cache=True, nogil=True)
def _boundary_step_log_dense(
    raw_log, kind0, kind1, r_meiosis, d_edge, failure_rate, failure_length, ldest, backward, rho_copy=-1.0
):
    """Exact ``O(n0 * n1)`` log-space boundary transition step (forward for left boundary, backward for right)."""
    rho_c = r_meiosis if rho_copy < 0.0 else rho_copy
    if not backward:
        return _step_log_fwd_2d(raw_log, kind0, kind1, r_meiosis, rho_c, d_edge, failure_rate, failure_length, ldest)
    return _step_log_bwd_2d(raw_log, kind0, kind1, r_meiosis, rho_c, d_edge, failure_rate, failure_length, ldest)


def _site_em_tile_inplace(
    em_out, rat_scratch, row0, row1, i, kind0, kind1,
    p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
    alleles_z, flips_z, own_state_z, own_flip_z,
    gl_z, cohort_z, temper_z, a_keep, e_dep, allele_misread, flip_loc,
    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
) -> bool:
    """Compatibility wrapper packing ``NamedTuple`` bundles for ``gauge_fb.site_em_tile_log``."""
    return bool(
        site_em_tile_log(
            em_out,
            EmScratch(rat_scratch, row0, row1, flip_loc),
            int(i), int(kind0), int(kind1),
            ParentZone(p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z),
            SiteEvidence(alleles_z, flips_z, own_state_z, own_flip_z, gl_z, cohort_z, temper_z),
            float(a_keep), float(e_dep), float(allele_misread),
            YieldData(y_slot_z, y_rho, y_counts, float(y_err), float(y_log_e), float(y_log_1me), float(y_b_alt), float(y_b_ref), float(y_inv)),
        )
    )


def _pack_gauge_inputs(
    kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
    alleles_z, flips_z, own_state_z, own_flip_z,
    gl_z, cohort_z, temper_z, eps_em, allele_misread,
    init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
    child_em_site, sb_local, tg_site,
    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
):
    """Bundle legacy positional gauge-FB arguments into cohesive Numba ``NamedTuple``s."""
    return (
        GaugeGrid(int(kind0), int(kind1), init_log_g, end_log_g, child_em_site, sb_local, tg_site),
        ParentZone(p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z),
        SiteEvidence(alleles_z, flips_z, own_state_z, own_flip_z, gl_z, cohort_z, temper_z),
        GaugeParams(r_site, rho_site, d_site, float(failure_rate), float(failure_length), ldest, float(eps_em), float(allele_misread)),
        YieldData(y_slot_z, y_rho, y_counts, float(y_err), float(y_log_e), float(y_log_1me), float(y_b_alt), float(y_b_ref), float(y_inv)),
    )


def _site_zone_fb_gauge_onthefly(
    kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
    alleles_z, flips_z, own_state_z, own_flip_z,
    gl_z, cohort_z, temper_z, eps_em, allele_misread,
    init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
    child_em_site, sb_local, tg_site,
    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
    collapse_gauge=False,
):
    """Compatibility wrapper forwarding positional arguments to ``gauge_fb.site_zone_fb_gauge``."""
    return site_zone_fb_gauge(
        *_pack_gauge_inputs(
            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
            alleles_z, flips_z, own_state_z, own_flip_z,
            gl_z, cohort_z, temper_z, eps_em, allele_misread,
            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
            child_em_site, sb_local, tg_site,
            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
        ),
        bool(collapse_gauge),
    )


def _site_zone_fb_gauge_onthefly_log(
    kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
    alleles_z, flips_z, own_state_z, own_flip_z,
    gl_z, cohort_z, temper_z, eps_em, allele_misread,
    init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
    child_em_site, sb_local, tg_site,
    y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
    collapse_gauge=False,
):
    """Compatibility wrapper forwarding positional arguments to ``gauge_fb.site_zone_fb_gauge_log``."""
    return site_zone_fb_gauge_log(
        *_pack_gauge_inputs(
            kind0, kind1, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z,
            alleles_z, flips_z, own_state_z, own_flip_z,
            gl_z, cohort_z, temper_z, eps_em, allele_misread,
            init_log_g, end_log_g, r_site, rho_site, d_site, failure_rate, failure_length, ldest,
            child_em_site, sb_local, tg_site,
            y_slot_z, y_rho, y_counts, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv,
        ),
        bool(collapse_gauge),
    )

def _interval_recomb(
    left_bp: float,
    right_bp: float,
    d_morgans: float,
    protected: Sequence[tuple[int, int]],
    protected_index: tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]] | None = None,
) -> float:
    if protected_index is not None:
        if interval_hits_protected(left_bp, right_bp, protected_index):
            return 0.5
    elif protected and interval_hits_protected(left_bp, right_bp, index_protected(protected)):
        return 0.5
    return float(np.clip(haldane_fraction(max(0.0, float(d_morgans))), MEIOSIS_SWITCH_MINIMUM, 0.5))


def _site_recomb_vector(
    pos_z: np.ndarray,
    cum_m_z: np.ndarray,
    protected: Sequence[tuple[int, int]],
    protected_index: tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]] | None = None,
) -> np.ndarray:
    d_m = np.maximum(0.0, np.diff(cum_m_z))
    r_site = np.clip(haldane_fraction(d_m), MEIOSIS_SWITCH_MINIMUM, 0.5)
    if protected_index is not None:
        apply_protected_edges(r_site, pos_z, protected_index)
    elif protected:
        apply_protected_edges(r_site, pos_z, index_protected(protected))
    return np.ascontiguousarray(r_site, dtype=np.float64)


def copy_switch_rate_from_reset(
    reset: np.ndarray | None,
    bin_distance_morgans: np.ndarray,
    *,
    explicit: float | None = None,
) -> float:
    """Resolve copying-process switch rate (Morgan^-1): explicit positive finite rate, else median
    ``-log1p(-reset) / d_m`` over valid interior edges, fallback ``1.0`` (A28-15)."""
    if explicit is not None:
        rate = float(explicit)
        if math.isfinite(rate) and rate > 0.0:
            return rate
    if reset is not None:
        r_arr = np.asarray(reset, dtype=np.float64)
        d_m = np.asarray(bin_distance_morgans, dtype=np.float64)
        n = min(len(r_arr), len(d_m))
        if n > 0:
            r = r_arr[:n]
            d = d_m[:n]
            valid = np.isfinite(r) & np.isfinite(d) & (d > 0.0) & (r > 0.0) & (r < 1.0)
            if np.any(valid):
                rates = -np.log1p(-r[valid]) / d[valid]
                rates = rates[np.isfinite(rates) & (rates > 0.0)]
                if len(rates) > 0:
                    return float(np.median(rates))
    return 1.0


def _resolve_copy_switch_rate(model, refine: SwitchRefineContext) -> float:
    """Resolve painting's copying switch rate (Morgan^-1) from context or model.lmove / bin_distance_morgans."""
    reset = None
    d_m = np.asarray(refine.bin_distance_morgans, dtype=np.float64)
    if (
        refine.copy_switch_rate is None
        and len(d_m) > 0
        and model.lmove.shape[0] == len(d_m)
        and model.ldest.shape[0] > 0
    ):
        best_l = int(np.argmax(model.ldest))
        if float(model.ldest[best_l]) > _NEG_GUARD:
            reset = np.exp(model.lmove[:, best_l] - model.ldest[best_l])
    return copy_switch_rate_from_reset(reset, d_m, explicit=refine.copy_switch_rate)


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
        own_e = np.where(own_e <= -1e29, NEG, own_e)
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


def _boundary_edge_rates(
    outside_left: bool,
    outside_bin: int,
    inside_site: int,
    inside_bin: int,
    refine: SwitchRefineContext,
    copy_rate: float | None,
    protected_index: tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]] | None = None,
) -> tuple[float, float, float]:
    """Return ``(d_morgans, r_meiosis, rho_copy)`` across one zone-boundary step."""
    # The exterior message is centred on a bin, even if it contains other released sites.
    site_bp = float(refine.site_pos[inside_site])
    adjacent = inside_site + (-1 if outside_left else 1)
    have_site = 0 <= adjacent < len(refine.site_pos)
    if refine.bin_centers is not None:
        centre = float(refine.bin_centers[outside_bin])
    else:
        centre = float(refine.site_pos[adjacent]) if have_site else site_bp
    l_bp, r_bp = (centre, site_bp) if outside_left else (site_bp, centre)
    if refine.bin_cum_morgans is not None:
        d = abs(float(refine.site_cum_morgans[inside_site] - refine.bin_cum_morgans[outside_bin]))
    elif have_site:
        # A site-only map without the absolute centre coordinate (direct science callers).
        d = abs(float(refine.site_cum_morgans[inside_site] - refine.site_cum_morgans[adjacent]))
    else:
        lo, hi = min(outside_bin, inside_bin), max(outside_bin, inside_bin)
        d = max(0.0, float(np.sum(refine.bin_distance_morgans[lo:hi])))
    r = _interval_recomb(l_bp, r_bp, d, refine.protected, protected_index)
    rho = _interval_copy_reset(d, copy_rate) if copy_rate is not None else r
    return d, r, rho


def _shift_log_normalize(arr: np.ndarray) -> np.ndarray:
    """Subtract finite max from a log-boundary tensor (or return zeros when all entries are impossible)."""
    shift = float(np.max(arr))
    if shift > _NEG_GUARD:
        return np.ascontiguousarray(np.where(arr > _NEG_GUARD, arr - shift, NEG), dtype=np.float64)
    return np.zeros(arr.shape, dtype=np.float64)


def _parent_bin_slice(kind: int, state: ParentHomologues | None, b: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(hom0, hom1, is_site)`` for bin ``b`` of a linked parent (or empty sentinels when unlinked)."""
    if kind != 1 or state is None:
        return _EMPTY_F2, _EMPTY_F2, False
    if b in state.site_hom:
        ph0, ph1 = state.site_hom[b]
        return ph0, ph1, True
    return state.bin_hom0[b : b + 1], state.bin_hom1[b : b + 1], False


def _record_site_hom(
    my_site_hom: dict[int, tuple[np.ndarray, np.ndarray]],
    h0: np.ndarray,
    h1: np.ndarray,
    lo_b: int,
    hi_b: int,
    s_lo: int,
    bin_first: np.ndarray,
    bin_last: np.ndarray,
) -> None:
    """Slice contiguous per-bin parent homologue marginals into ``my_site_hom``."""
    for b in range(lo_b, hi_b + 1):
        b_lo_i = int(bin_first[b]) - s_lo
        b_hi_i = int(bin_last[b]) - s_lo
        if b_hi_i > b_lo_i:
            my_site_hom[b] = (
                np.ascontiguousarray(h0[b_lo_i:b_hi_i], dtype=np.float64),
                np.ascontiguousarray(h1[b_lo_i:b_hi_i], dtype=np.float64),
            )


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
    protected_index: tuple[np.ndarray, np.ndarray, tuple[tuple[float, float], ...]] | None = None,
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
        d_l, r_l, rho_l = _boundary_edge_rates(
            True, lo_b - 1, s_lo, bf, refine, copy_rate, protected_index
        )

        steps_l = []
        for h in range(G):
            a_slice = np.ascontiguousarray(alpha[lo_b - 1, :, :, h], dtype=np.float64)
            steps_l.append(
                _boundary_step_log_dense(
                    a_slice, kind0, kind1, r_l, d_l, failure_rate, failure_length, ldest_w, False, rho_l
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
        d_r, r_r, rho_r = _boundary_edge_rates(
            False, hi_b + 1, s_hi - 1, bl, refine, copy_rate, protected_index
        )

        steps_r = []
        for gp in range(G):
            r_slice = np.ascontiguousarray(r_tot[:, :, gp], dtype=np.float64)
            steps_r.append(
                _boundary_step_log_dense(
                    r_slice, kind0, kind1, r_r, d_r, failure_rate, failure_length, ldest_w, True, rho_r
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

    return _shift_log_normalize(init_log_g), _shift_log_normalize(end_log_g)


def _map_parent_homologues(model, parent_idx: int) -> ParentHomologues:
    """One-hot MAP parent homologue marginals fallback when a linked sample is refined without parent_states."""
    B, S = model.B, model.S
    h0 = np.zeros((B, S), dtype=np.float64)
    h1 = np.zeros((B, S), dtype=np.float64)
    b_idx = np.arange(B, dtype=np.int64)
    h0[b_idx, model.X[parent_idx, 0]] = 1.0
    h1[b_idx, model.X[parent_idx, 1]] = 1.0
    return ParentHomologues(h0, h1, {})


@dataclass(frozen=True)
class _ZoneOrientCache:
    """Read-only segment-bounded smooth orientation ratios for ``orient_zone_slice_from_posts`` (D10-17)."""

    breaks: np.ndarray
    q_bins: np.ndarray
    q_ratio: np.ndarray

    @property
    def q_dist(self) -> np.ndarray:
        """Backward-compatible alias exposing the pooled query orientation table."""
        return self.q_ratio


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _combine_orient_pool(a_uv, a_vu, a_log, b_uv, b_vu, b_log):
    """Log-rescaled symmetric combination of two normalized (uv, vu, log_mass) orientation pools."""
    if a_log <= _NEG_GUARD:
        return b_uv, b_vu, b_log
    if b_log <= _NEG_GUARD:
        return a_uv, a_vu, a_log
    hi = a_log if a_log >= b_log else b_log
    wa = math.exp(a_log - hi)
    wb = math.exp(b_log - hi)
    wt = wa + wb
    inv_wt = 1.0 / wt
    return (wa * a_uv + wb * b_uv) * inv_wt, (wa * a_vu + wb * b_vu) * inv_wt, hi + math.log(wt)


@kernel(overloads=_OVERLOADS["_pool_orient_ratios"], cache=True, nogil=True)
def _pool_orient_ratios(posts, breaks, q_bins):
    """O(B * S^2) exact segment-bounded log-rescaled exponential-decay orientation pooling (D10-17).

    Eliminates both the ``1e-12`` local-presence discontinuity and the 256-bin half-mass search cap:
    every bin ``b`` smoothly combines its local ``posts[b, u, v]`` / ``posts[b, v, u]`` with the symmetrically
    decayed in-segment neighbor pool (attenuated by ``alpha_nbr = 1e-10``, preserving honest 50/50 local bins
    to ``< 1e-10``) and a tiny symmetric prior ``1e-300``. Strictly chromosome-mirror symmetric and never
    underflows even across multi-thousand-bin unbroken segments.
    """
    B, S, _ = posts.shape
    n_q = len(q_bins)
    u_off = S * (S - 1) // 2
    n_br = len(breaks)
    q_ratio = np.full((n_q, u_off), 0.5, dtype=np.float64)
    if n_q == 0 or u_off == 0:
        return q_ratio
    pair_u = np.empty(u_off, dtype=np.int32)
    pair_v = np.empty(u_off, dtype=np.int32)
    pi = 0
    for u in range(S):
        for v in range(u + 1, S):
            pair_u[pi] = u
            pair_v[pi] = v
            pi += 1
    left_uv = np.empty(n_q, dtype=np.float64)
    left_vu = np.empty(n_q, dtype=np.float64)
    left_log = np.empty(n_q, dtype=np.float64)
    ql = 0
    br_idx = 0
    while ql < n_q:
        b0 = q_bins[ql]
        while br_idx < n_br and breaks[br_idx] <= b0:
            br_idx += 1
        seg_lo = 0 if br_idx == 0 else breaks[br_idx - 1]
        seg_hi = B if br_idx == n_br else breaks[br_idx]
        qr = ql + 1
        while qr < n_q and q_bins[qr] < seg_hi:
            qr += 1
        for p in range(u_off):
            u = pair_u[p]
            v = pair_v[p]
            l_uv = 0.5
            l_vu = 0.5
            l_log = NEG
            qp = ql
            for k in range(seg_lo, seg_hi):
                while qp < qr and q_bins[qp] == k:
                    left_uv[qp] = l_uv
                    left_vu[qp] = l_vu
                    left_log[qp] = l_log
                    qp += 1
                m_uv = posts[k, u, v]
                m_vu = posts[k, v, u]
                m_s = m_uv + m_vu
                if m_s > 0.0:
                    inv_d = 1.0 / (m_s + _ORIENT_PRIOR_MASS)
                    p_uv = (m_uv + 0.5 * _ORIENT_PRIOR_MASS) * inv_d
                    p_vu = (m_vu + 0.5 * _ORIENT_PRIOR_MASS) * inv_d
                    w_log = math.log(m_s) + math.log(m_s * inv_d)
                    l_uv, l_vu, l_log = _combine_orient_pool(l_uv, l_vu, l_log, p_uv, p_vu, w_log)
                if l_log > _NEG_GUARD:
                    l_log += _ORIENT_LOG_GAMMA
            r_uv = 0.5
            r_vu = 0.5
            r_log = NEG
            qp = qr - 1
            for k in range(seg_hi - 1, seg_lo - 1, -1):
                m_uv = posts[k, u, v]
                m_vu = posts[k, v, u]
                m_s = m_uv + m_vu
                if m_s > 0.0:
                    inv_d = 1.0 / (m_s + _ORIENT_PRIOR_MASS)
                    p_uv = (m_uv + 0.5 * _ORIENT_PRIOR_MASS) * inv_d
                    p_vu = (m_vu + 0.5 * _ORIENT_PRIOR_MASS) * inv_d
                    w_log = math.log(m_s) + math.log(m_s * inv_d)
                else:
                    p_uv = 0.5
                    p_vu = 0.5
                    w_log = NEG
                while qp >= ql and q_bins[qp] == k:
                    c_uv, c_vu, c_log = _combine_orient_pool(
                        left_uv[qp], left_vu[qp], left_log[qp], r_uv, r_vu, r_log
                    )
                    if m_s > 0.0:
                        c_uv, c_vu, c_log = _combine_orient_pool(c_uv, c_vu, c_log, p_uv, p_vu, w_log)
                    q_ratio[qp, p] = c_uv if c_log > _NEG_GUARD else 0.5
                    qp -= 1
                if m_s > 0.0:
                    r_uv, r_vu, r_log = _combine_orient_pool(r_uv, r_vu, r_log, p_uv, p_vu, w_log)
                if r_log > _NEG_GUARD:
                    r_log += _ORIENT_LOG_GAMMA
        ql = qr
    return q_ratio


def build_zone_orient_cache(
    zones: Sequence[tuple[int, int, Any]],
    posts: np.ndarray,
    site_bin: np.ndarray,
    set_breaks: Sequence[int],
) -> _ZoneOrientCache:
    """Precompute segment-bounded smooth orientation ratios across all zone bins in strict ``O(B * S^2)`` (D10-17)."""
    B, S, _ = posts.shape
    breaks = np.asarray(sorted({int(c) for c in set_breaks if 0 < c < B}), dtype=np.int64)
    u_off = S * (S - 1) // 2
    if u_off == 0 or B == 0 or not zones:
        return _ZoneOrientCache(breaks, np.empty(0, dtype=np.int64), np.empty((0, u_off), dtype=np.float64))
    bin_parts = []
    all_sorted = True
    prev_max = -1
    for s_lo, s_hi, _ in zones:
        if s_hi <= s_lo:
            continue
        sb = site_bin[s_lo:s_hi]
        if len(sb) == 1:
            u = np.asarray(sb, dtype=np.int64)
        elif not np.any(sb[1:] < sb[:-1]):
            u = np.asarray(sb[np.r_[True, sb[1:] != sb[:-1]]], dtype=np.int64)
        else:
            all_sorted = False
            u = np.unique(sb).astype(np.int64, copy=False)
        if int(u[0]) <= prev_max:
            all_sorted = False
        prev_max = int(u[-1])
        bin_parts.append(u)
    if not bin_parts:
        return _ZoneOrientCache(breaks, np.empty(0, dtype=np.int64), np.empty((0, u_off), dtype=np.float64))
    all_bins = bin_parts[0] if len(bin_parts) == 1 else np.concatenate(bin_parts)
    if not all_sorted:
        all_bins = np.unique(all_bins)
    posts_ro = _readonly_contiguous(posts, np.float64)
    active = np.array([float(posts_ro[int(b)].sum()) > 0.0 for b in all_bins], dtype=np.bool_)
    q_bins = np.ascontiguousarray(all_bins[active], dtype=np.int64)
    if len(q_bins) == 0:
        return _ZoneOrientCache(breaks, q_bins, np.empty((0, u_off), dtype=np.float64))
    q_ratio = _pool_orient_ratios(
        posts_ro, _readonly_contiguous(breaks, np.int64), _readonly_contiguous(q_bins, np.int64)
    )
    return _ZoneOrientCache(breaks, q_bins, q_ratio)


def orient_zone_slice_from_posts(
    z_gp_slice: np.ndarray,
    posts: np.ndarray,
    site_bin_slice: np.ndarray,
    set_breaks: Sequence[int],
    *,
    _cache: _ZoneOrientCache | None = None,
) -> np.ndarray:
    """Project unordered site-level z_gp_slice[w, S, S] onto the anchored/framed orientation of ``posts`` (D10-17).

    Uses smooth segment-bounded exponential-decay orientation pooling (``_pool_orient_ratios``), preserving honest
    50/50 local bins to ``< 1e-10`` while eliminating both the ``1e-12`` local-presence jump and the 256-bin cap.
    Unanchored partitions (``posts[b].sum() <= 0``) stay strictly zero. Depends only on bin ``b``, ``posts``, and
    ``set_breaks`` so ``windowed=True`` and ``windowed=False`` are identical; strictly mirror- and 0/1-swap symmetric.
    """
    B, S, _ = posts.shape
    w = z_gp_slice.shape[0]
    if w == 0:
        return np.zeros((0, S, S), dtype=np.float64)
    idx = np.arange(S)
    tri_u, tri_v = np.triu_indices(S, 1)
    cache = _cache
    out = np.zeros((w, S, S), dtype=np.float64)
    i = 0
    while i < w:
        b = int(site_bin_slice[i])
        j = i + 1
        while j < w and int(site_bin_slice[j]) == b:
            j += 1
        if posts[b].sum() > 0.0:
            if cache is None:
                cache = build_zone_orient_cache(((0, w, z_gp_slice),), posts, site_bin_slice, set_breaks)
            qi = int(np.searchsorted(cache.q_bins, b, side="left"))
            if qi >= len(cache.q_bins) or int(cache.q_bins[qi]) != b:
                cache = build_zone_orient_cache(((0, w, z_gp_slice),), posts, site_bin_slice, set_breaks)
                qi = int(np.searchsorted(cache.q_bins, b, side="left"))
            chunk = z_gp_slice[i:j]
            w_sym = chunk + chunk.transpose(0, 2, 1)
            ratio = np.full((S, S), 0.5, dtype=np.float64)
            if len(tri_u) > 0:
                r_uv = cache.q_ratio[qi]
                ratio[tri_u, tri_v] = r_uv
                ratio[tri_v, tri_u] = 1.0 - r_uv
            part = w_sym * ratio[None, :, :]
            part[:, idx, idx] = chunk[:, idx, idx]
            out[i:j] = part
        i = j
    return out


def _fill_parent_slice(
    kind: int,
    state: ParentHomologues | None,
    abs_lo: int,
    abs_hi: int,
    lo_b: int,
    hi_b: int,
    bin_first: np.ndarray,
    bin_last: np.ndarray,
    S: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble contiguous ``[abs_hi - abs_lo, S]`` parent homologue marginals for one linked slot slice."""
    if kind != 1 or state is None:
        return _EMPTY_F2_W, _EMPTY_F2_W
    w = abs_hi - abs_lo
    h0 = np.empty((w, S), dtype=np.float64)
    h1 = np.empty((w, S), dtype=np.float64)
    b = max(lo_b, int(np.searchsorted(bin_last, abs_lo, side="right")))
    while b <= hi_b:
        bf = int(bin_first[b])
        if bf >= abs_hi:
            break
        bl = int(bin_last[b])
        ov0 = abs_lo if abs_lo > bf else bf
        ov1 = abs_hi if abs_hi < bl else bl
        if ov1 > ov0:
            ph0, ph1, is_site = _parent_bin_slice(kind, state, b)
            d0 = ov0 - abs_lo
            d1 = ov1 - abs_lo
            if is_site:
                h0[d0:d1] = ph0[ov0 - bf : ov1 - bf]
                h1[d0:d1] = ph1[ov0 - bf : ov1 - bf]
            else:
                h0[d0:d1] = ph0
                h1[d0:d1] = ph1
        b += 1
    return h0, h1


def _init_site_hom_bins(
    my_site_hom: dict[int, tuple[np.ndarray, np.ndarray]],
    lo_b: int,
    hi_b: int,
    bin_first: np.ndarray,
    bin_last: np.ndarray,
    S: int,
) -> None:
    """Pre-allocate per-bin ``my_site_hom`` arrays so chunked sweeps can populate them in place."""
    for b in range(lo_b, hi_b + 1):
        wb = int(bin_last[b] - bin_first[b])
        if wb > 0:
            my_site_hom[b] = (np.empty((wb, S), dtype=np.float64), np.empty((wb, S), dtype=np.float64))


def _record_site_hom_slice(
    my_site_hom: dict[int, tuple[np.ndarray, np.ndarray]],
    h0: np.ndarray,
    h1: np.ndarray,
    abs_lo: int,
    abs_hi: int,
    lo_b: int,
    hi_b: int,
    bin_first: np.ndarray,
    bin_last: np.ndarray,
) -> None:
    """Write one chunk ``[abs_lo, abs_hi)`` of parent homologue marginals into pre-allocated ``my_site_hom`` bins."""
    b = max(lo_b, int(np.searchsorted(bin_last, abs_lo, side="right")))
    while b <= hi_b:
        bf = int(bin_first[b])
        if bf >= abs_hi:
            break
        bl = int(bin_last[b])
        ov0 = abs_lo if abs_lo > bf else bf
        ov1 = abs_hi if abs_hi < bl else bl
        if ov1 > ov0:
            dst0, dst1 = my_site_hom[b]
            dst0[ov0 - bf : ov1 - bf] = h0[ov0 - abs_lo : ov1 - abs_lo]
            dst1[ov0 - bf : ov1 - bf] = h1[ov0 - abs_lo : ov1 - abs_lo]
        b += 1


def _collapse_post_g(post_g: np.ndarray, S: int) -> np.ndarray:
    w = post_g.shape[0]
    if post_g.shape[3] == 1:
        return post_g.reshape(w, S, S)
    return np.ascontiguousarray(post_g.sum(axis=3), dtype=np.float64)


class _ChunkedZonePosterior:
    """Thread-safe lazy ``[W, S, S]`` zone posterior evaluated in bounded ``chunk_size`` slices."""

    __slots__ = ("length", "chunk_size", "S", "_eval_fn")

    def __init__(self, length: int, chunk_size: int, S: int, eval_fn: Callable[[int, int], np.ndarray]) -> None:
        self.length = int(length)
        self.chunk_size = max(1, int(chunk_size))
        self.S = int(S)
        self._eval_fn = eval_fn

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.length, self.S, self.S)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, item: slice) -> np.ndarray:
        if not isinstance(item, slice):
            raise TypeError("_ChunkedZonePosterior supports slice indexing only")
        start, stop, step = item.indices(self.length)
        if step == 1:
            if stop <= start:
                return np.zeros((0, self.S, self.S), dtype=np.float64)
            return self._eval_fn(start, stop)
        if (step > 0 and stop <= start) or (step < 0 and start <= stop):
            return np.zeros((0, self.S, self.S), dtype=np.float64)
        lo = start if step > 0 else max(0, stop + 1)
        hi = stop if step > 0 else min(self.length, start + 1)
        arr = self._eval_fn(lo, hi)
        return np.ascontiguousarray(arr[start - lo : (None if stop < lo else stop - lo) : step], dtype=np.float64)


class _ChunkedZoneRunner:
    """Exact checkpointed site-zone FB evaluator storing only ``[n_chk, n0, n1, G]`` boundary messages."""

    def __init__(
        self,
        lo_b: int,
        hi_b: int,
        s_lo: int,
        s_hi: int,
        k0_z: int,
        k1_z: int,
        S: int,
        collapse_gauge: bool,
        chunk_w: int,
        init_g: np.ndarray,
        end_g: np.ndarray,
        child_em_site: np.ndarray,
        sb_local: np.ndarray,
        tg_site: np.ndarray,
        temper_z: np.ndarray,
        r_site: np.ndarray,
        rho_site: np.ndarray,
        d_site: np.ndarray,
        y_slot_z: np.ndarray,
        p0_state: ParentHomologues | None,
        p1_state: ParentHomologues | None,
        bin_first: np.ndarray,
        bin_last: np.ndarray,
        site_alleles: np.ndarray,
        flips_all: np.ndarray,
        own_state_n: np.ndarray,
        own_flip_n: np.ndarray,
        site_gl: np.ndarray,
        site_cohort: Any,
        scalar_params: tuple[float, float, np.ndarray, float, float],
        yield_tail: tuple[Any, ...],
    ) -> None:
        self.lo_b = lo_b
        self.hi_b = hi_b
        self.s_lo = s_lo
        self.s_hi = s_hi
        self.W = max(0, int(s_hi - s_lo))
        self.k0_z = int(k0_z)
        self.k1_z = int(k1_z)
        self.S = int(S)
        self.n0 = S + 2 if k0_z == 1 else S
        self.n1 = S + 2 if k1_z == 1 else S
        self.G = int(init_g.shape[2])
        self.collapse_gauge = bool(collapse_gauge)
        self.out_g = 1 if self.collapse_gauge else self.G
        self.chunk_w = max(1, int(chunk_w))
        self.child_em_site = child_em_site
        self.sb_local = sb_local
        self.tg_site = tg_site
        self.temper_z = temper_z
        self.r_site = r_site
        self.rho_site = rho_site
        self.d_site = d_site
        self.y_slot_z = y_slot_z
        self.p0_state = p0_state
        self.p1_state = p1_state
        self.bin_first = bin_first
        self.bin_last = bin_last
        self.site_alleles = site_alleles
        self.flips_all = flips_all
        self.own_state_n = own_state_n
        self.own_flip_n = own_flip_n
        self.site_gl = site_gl
        self.site_cohort = site_cohort
        self.scalar_params = scalar_params
        self.yield_tail = yield_tail
        init_g_w = np.require(init_g, dtype=np.float64, requirements=("C", "W"))
        end_g_w = np.require(end_g, dtype=np.float64, requirements=("C", "W"))
        self._end_g_w = end_g_w
        self.n_chk = (self.W + self.chunk_w - 1) // self.chunk_w
        if self.n_chk == 0:
            self.chk_alpha: list[np.ndarray | None] = []
            self.chk_beta: list[np.ndarray] = []
            return
        # Precompute only backward boundary checkpoints upfront; forward chk_alpha[c + 1] is populated for free
        # as chunks are evaluated sequentially left-to-right (or on demand for random access).
        chk_beta_opt: list[np.ndarray | None] = [None] * self.n_chk
        chk_beta_opt[self.n_chk - 1] = end_g_w
        for c in range(self.n_chk - 1, 0, -1):
            i0 = c * self.chunk_w
            i1 = min(self.W, i0 + self.chunk_w)
            cur_b = chk_beta_opt[c]
            assert cur_b is not None
            chk_beta_opt[c - 1] = site_zone_fb_bwd_chunk(*self._bundle(i0, i1, i0 - 1, i1 - 1, init_g_w, cur_b))
        self.chk_alpha = [init_g_w] + [None] * (self.n_chk - 1)
        self.chk_beta = [b for b in chk_beta_opt if b is not None]
        self._chk_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._chunk_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        self._cache_budget = max(0, int(_ZONE_CHUNK_BYTES))

    def _ensure_alpha(self, c: int) -> np.ndarray:
        cur = self.chk_alpha[c]
        if cur is not None:
            return cur
        with self._chk_lock:
            cur = self.chk_alpha[c]
            if cur is not None:
                return cur
            k = c - 1
            while k > 0 and self.chk_alpha[k] is None:
                k -= 1
            a_k = self.chk_alpha[k]
            assert a_k is not None
            while k < c:
                i0 = k * self.chunk_w
                i1 = i0 + self.chunk_w
                a_k = site_zone_fb_fwd_chunk(*self._bundle(i0, i1, i0, i1, a_k, self._end_g_w))
                k += 1
                self.chk_alpha[k] = a_k
            return a_k

    def collapse(self) -> None:
        """Switch to gauge-collapsed evaluation (out_g = 1), collapsing any cached chunks in place."""
        with self._cache_lock:
            self.collapse_gauge = True
            self.out_g = 1
            if self._chunk_cache:
                total = 0
                for c, arr in list(self._chunk_cache.items()):
                    if arr.shape[3] != 1:
                        arr = np.ascontiguousarray(arr.sum(axis=3, keepdims=True), dtype=np.float64)
                        self._chunk_cache[c] = arr
                    total += int(arr.nbytes)
                self._cache_bytes = total
                while self._chunk_cache and self._cache_bytes > self._cache_budget:
                    _, evicted = self._chunk_cache.popitem(last=False)
                    self._cache_bytes -= int(evicted.nbytes)

    def _bundle(
        self, i0: int, i1: int, edge_lo: int, edge_hi: int, init_g_c: np.ndarray, end_g_c: np.ndarray
    ) -> tuple[GaugeGrid, ParentZone, SiteEvidence, GaugeParams, YieldData]:
        abs_lo = self.s_lo + i0
        abs_hi = self.s_lo + i1
        p0_h0, p0_h1 = _fill_parent_slice(
            self.k0_z, self.p0_state, abs_lo, abs_hi, self.lo_b, self.hi_b, self.bin_first, self.bin_last, self.S
        )
        p1_h0, p1_h1 = _fill_parent_slice(
            self.k1_z, self.p1_state, abs_lo, abs_hi, self.lo_b, self.hi_b, self.bin_first, self.bin_last, self.S
        )
        sb_c = (
            np.require(self.sb_local[i0:i1], dtype=np.int64, requirements=("C", "W"))
            if self.sb_local.shape[0] > 0
            else _EMPTY_I1_W
        )
        tg_c = (
            np.require(self.tg_site[edge_lo:edge_hi], dtype=np.float64, requirements=("C", "W"))
            if self.tg_site.shape[0] > 0 and edge_hi > edge_lo
            else _EMPTY_F3_W
        )
        r_c = np.require(self.r_site[edge_lo:edge_hi], dtype=np.float64, requirements=("C", "W"))
        rho_c = np.require(self.rho_site[edge_lo:edge_hi], dtype=np.float64, requirements=("C", "W"))
        d_c = np.require(self.d_site[edge_lo:edge_hi], dtype=np.float64, requirements=("C", "W"))
        ev_c = SiteEvidence(
            np.require(self.site_alleles[:, abs_lo:abs_hi], dtype=np.int8, requirements=("C", "W")),
            np.require(self.flips_all[:, abs_lo:abs_hi], dtype=np.float64, requirements=("C", "W")),
            np.require(self.own_state_n[:, abs_lo:abs_hi], dtype=np.int64, requirements=("C", "W")),
            np.require(self.own_flip_n[:, abs_lo:abs_hi], dtype=np.float64, requirements=("C", "W")),
            np.require(self.site_gl[abs_lo:abs_hi], dtype=np.float32, requirements=("C", "W")),
            np.require(dosage_window(self.site_cohort, abs_lo, abs_hi), dtype=np.float64, requirements=("C", "W")),
            np.require(self.temper_z[i0:i1], dtype=np.float64, requirements=("C", "W")),
        )
        ys_c = (
            _readonly_contiguous(self.y_slot_z[i0:i1], np.int32)
            if self.y_slot_z.shape[0] > 0 and bool(np.any(self.y_slot_z[i0:i1] >= 0))
            else _EMPTY_I32_RO
        )
        f_rate, f_len, ldest_w, eps_em, allele_misread = self.scalar_params
        return (
            GaugeGrid(self.k0_z, self.k1_z, init_g_c, end_g_c, self.child_em_site, sb_c, tg_c),
            ParentZone(p0_h0, p0_h1, p1_h0, p1_h1),
            ev_c,
            GaugeParams(r_c, rho_c, d_c, f_rate, f_len, ldest_w, eps_em, allele_misread),
            YieldData(ys_c, *self.yield_tail),
        )

    def eval_chunk(self, c: int) -> np.ndarray:
        c = int(c)
        with self._cache_lock:
            cached = self._chunk_cache.get(c)
            if cached is not None:
                if self.collapse_gauge and cached.shape[3] != 1:
                    self._cache_bytes -= int(cached.nbytes)
                    cached = np.ascontiguousarray(cached.sum(axis=3, keepdims=True), dtype=np.float64)
                    self._chunk_cache[c] = cached
                    self._cache_bytes += int(cached.nbytes)
                self._chunk_cache.move_to_end(c)
                return cached
            collapse = self.collapse_gauge
        i0 = c * self.chunk_w
        i1 = min(self.W, i0 + self.chunk_w)
        alpha_c = self._ensure_alpha(c)
        need_next = (c + 1 < self.n_chk) and (self.chk_alpha[c + 1] is None)
        if need_next:
            post_g, _, next_a = site_zone_fb_gauge_with_next(
                *self._bundle(i0, i1, i0, i1, alpha_c, self.chk_beta[c]), collapse
            )
            with self._chk_lock:
                if self.chk_alpha[c + 1] is None:
                    self.chk_alpha[c + 1] = next_a
        else:
            post_g, _ = site_zone_fb_gauge(
                *self._bundle(i0, i1, i0, i1 - 1, alpha_c, self.chk_beta[c]), collapse
            )
        with self._cache_lock:
            if self.collapse_gauge and post_g.shape[3] != 1:
                post_g = np.ascontiguousarray(post_g.sum(axis=3, keepdims=True), dtype=np.float64)
            nbytes = int(post_g.nbytes)
            if nbytes <= self._cache_budget:
                prev = self._chunk_cache.pop(c, None)
                if prev is not None:
                    self._cache_bytes -= int(prev.nbytes)
                while self._chunk_cache and self._cache_bytes + nbytes > self._cache_budget:
                    _, evicted = self._chunk_cache.popitem(last=False)
                    self._cache_bytes -= int(evicted.nbytes)
                self._chunk_cache[c] = post_g
                self._cache_bytes += nbytes
        return post_g

    def eval_slice(self, a: int, b: int) -> np.ndarray:
        a = max(0, int(a))
        b = min(self.W, int(b))
        if b <= a:
            return np.zeros((0, self.n0, self.n1, self.out_g), dtype=np.float64)
        c_lo = a // self.chunk_w
        c_hi = (b - 1) // self.chunk_w
        if c_lo == c_hi:
            pc = self.eval_chunk(c_lo)
            i0 = c_lo * self.chunk_w
            if a == i0 and b == i0 + pc.shape[0]:
                return pc
            return np.ascontiguousarray(pc[a - i0 : b - i0], dtype=np.float64)
        out = np.empty((b - a, self.n0, self.n1, self.out_g), dtype=np.float64)
        for c in range(c_lo, c_hi + 1):
            i0 = c * self.chunk_w
            i1 = min(self.W, i0 + self.chunk_w)
            pc = self.eval_chunk(c)
            ov0 = a if a > i0 else i0
            ov1 = b if b < i1 else i1
            out[ov0 - a : ov1 - a] = pc[ov0 - i0 : ov1 - i0]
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
    *,
    return_zones: bool = True,
    lazy_zones: bool = False,
    zone_chunk_sites: int | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, Any]], ParentHomologues | None]:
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
    need_gauge_cf = bool(refine.return_parent_state and G == 2)
    joint_g_bin: np.ndarray | None = None
    my_bin_h0 = my_bin_h1 = None
    if linked:
        p0_h0 = p0_state.bin_hom0 if kind0 == 1 else _EMPTY_F2
        p0_h1 = p0_state.bin_hom1 if kind0 == 1 else _EMPTY_F2
        p1_h0 = p1_state.bin_hom0 if kind1 == 1 else _EMPTY_F2
        p1_h1 = p1_state.bin_hom1 if kind1 == 1 else _EMPTY_F2
        if need_gauge_cf:
            # Linked parent with children (G == 2, M-B05 / A28-01): gauge g=1 swaps F1's two homologues in its
            # children's V_c coordinate frame, so contract g=0 and g=1 separately. Own release stays in F1's
            # parental slot frame (Q_0 + Q_1), while ParentHomologues uses child frame Q_cf = Q_0 + Q_1^T.
            joint_g_bin = _joint_bin_posteriors_g(
                np.require(alpha, dtype=np.float64, requirements=("C", "W")),
                np.require(beta, dtype=np.float64, requirements=("C", "W")),
            )
            prop_g0 = contract_bin_b1(
                np.ascontiguousarray(joint_g_bin[:, :, :, 0]), kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1, S
            )
            prop_g1 = contract_bin_b1(
                np.ascontiguousarray(joint_g_bin[:, :, :, 1]), kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1, S
            )
            prop_bin = prop_g0 + prop_g1
            my_bin_h0 = np.ascontiguousarray(prop_g0.sum(axis=2) + prop_g1.sum(axis=1), dtype=np.float64)
            my_bin_h1 = np.ascontiguousarray(prop_g0.sum(axis=1) + prop_g1.sum(axis=2), dtype=np.float64)
        else:
            prop_bin = contract_bin_b1(post_bin, kind0, kind1, p0_h0, p0_h1, p1_h0, p1_h1, S)
            if refine.return_parent_state:
                my_bin_h0 = np.ascontiguousarray(prop_bin.sum(axis=2), dtype=np.float64)
                my_bin_h1 = np.ascontiguousarray(prop_bin.sum(axis=1), dtype=np.float64)
    else:
        prop_bin = gposts
        if refine.return_parent_state:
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
    prot_index = refine.protected_index if refine.protected_index is not None else index_protected(refine.protected)

    y_active = yield_ctx is not None and yield_ctx.corrected[n] < 1.0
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

    if zone_chunk_sites is None:
        n0_z = S + 2 if kind0 == 1 else S
        n1_z = S + 2 if kind1 == 1 else S
        out_g_z = G if need_gauge_cf else 1
        chunk_limit = max(
            1, min(int(_ZONE_CHUNK_SITES), int(_ZONE_CHUNK_BYTES) // max(1, n0_z * n1_z * out_g_z * 8))
        )
    else:
        chunk_limit = max(1, int(zone_chunk_sites))
    scalar_params = (f_rate, f_len, ldest_w, float(eps_em), float(allele_misread))
    clean_weight = 1.0 - float(yield_ctx.corrected[n]) if y_active else 0.0
    yield_tail = (y_rho_ro, y_counts_ro, y_err, y_log_e, y_log_1me, y_b_alt, y_b_ref, y_inv, clean_weight)

    def _build_zone_meta(
        lo_b: int,
        hi_b: int,
        s_lo: int,
        s_hi: int,
        k0_z: int,
        k1_z: int,
        init_prior_z: np.ndarray | None,
    ):
        sb_z = site_bin[s_lo:s_hi]
        b_first_z, b_last_z = int(sb_z[0]), int(sb_z[-1])
        init_g, end_g = _zone_gauge_boundaries(
            lo_b, hi_b, s_lo, s_hi, B, m, alpha, beta,
            tables.emissions, tables.gauge_transition, None, None,
            k0_z, k1_z, S, refine, f_rate, f_len, ldest_w,
            init_prior=init_prior_z if lo_b == 0 else None,
            copy_rate=copy_rate,
            b_first=b_first_z,
            b_last=b_last_z,
            protected_index=prot_index,
        )
        if G == 2:
            child_em_site, sb_local, tg_site = _extract_zone_child_factors(
                model, n, tables, lo_b, hi_b, s_lo, s_hi, site_bin, bin_first, bin_last,
                init_prior_z if lo_b == 0 else None,
            )
        else:
            child_em_site, sb_local, tg_site = _EMPTY_F4_W, _EMPTY_I1_W, _EMPTY_F3_W
        pos_z = np.require(refine.site_pos[s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
        gl_z = np.require(site_gl[s_lo:s_hi], dtype=np.float32, requirements=("C", "W"))
        temper_z = _temper_vector(pos_z, gl_z, sb_z, refine.bin_de, refine.carry_bp)
        cum_m_z = refine.site_cum_morgans[s_lo:s_hi]
        r_site = _site_recomb_vector(pos_z, cum_m_z, refine.protected, prot_index)
        rho_site = _site_copy_reset_vector(cum_m_z, copy_rate)
        d_site = np.ascontiguousarray(np.maximum(0.0, np.diff(cum_m_z)), dtype=np.float64)
        y_slot_z = (
            _readonly_contiguous(y_slot_all[s_lo:s_hi], np.int32)
            if y_active and bool(np.any(y_slot_all[s_lo:s_hi] >= 0))
            else _EMPTY_I32_RO
        )
        return init_g, end_g, child_em_site, sb_local, tg_site, gl_z, temper_z, r_site, rho_site, d_site, y_slot_z

    def _run_site_zone(
        lo_b: int,
        hi_b: int,
        s_lo: int,
        s_hi: int,
        k0_z: int,
        k1_z: int,
        init_prior_z: np.ndarray | None,
        p0_h0_z: np.ndarray,
        p0_h1_z: np.ndarray,
        p1_h0_z: np.ndarray,
        p1_h1_z: np.ndarray,
    ) -> np.ndarray:
        init_g, end_g, child_em_site, sb_local, tg_site, gl_z, temper_z, r_site, rho_site, d_site, y_slot_z = (
            _build_zone_meta(lo_b, hi_b, s_lo, s_hi, k0_z, k1_z, init_prior_z)
        )
        coh_z = np.require(dosage_window(site_cohort, s_lo, s_hi), dtype=np.float64, requirements=("C", "W"))
        al_z = np.require(site_alleles[:, s_lo:s_hi], dtype=np.int8, requirements=("C", "W"))
        fl_z = np.require(flips_all[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
        os_z = np.require(own_state_n[:, s_lo:s_hi], dtype=np.int64, requirements=("C", "W"))
        of_z = np.require(own_flip_n[:, s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
        post_g, _ = site_zone_fb_gauge(
            GaugeGrid(int(k0_z), int(k1_z), init_g, end_g, child_em_site, sb_local, tg_site),
            ParentZone(p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z),
            SiteEvidence(al_z, fl_z, os_z, of_z, gl_z, coh_z, temper_z),
            GaugeParams(r_site, rho_site, d_site, *scalar_params),
            YieldData(y_slot_z, *yield_tail),
            not need_gauge_cf,
        )
        return post_g

    def _make_chunked_runner(
        lo_b: int,
        hi_b: int,
        s_lo: int,
        s_hi: int,
        k0_z: int,
        k1_z: int,
        init_prior_z: np.ndarray | None,
    ) -> _ChunkedZoneRunner:
        init_g, end_g, child_em_site, sb_local, tg_site, _, temper_z, r_site, rho_site, d_site, y_slot_z = (
            _build_zone_meta(lo_b, hi_b, s_lo, s_hi, k0_z, k1_z, init_prior_z)
        )
        return _ChunkedZoneRunner(
            lo_b, hi_b, s_lo, s_hi, k0_z, k1_z, S, not need_gauge_cf, chunk_limit,
            init_g, end_g, child_em_site, sb_local, tg_site, temper_z, r_site, rho_site, d_site, y_slot_z,
            p0_state if k0_z == 1 else None, p1_state if k1_z == 1 else None,
            bin_first, bin_last, site_alleles, flips_all, own_state_n, own_flip_n, site_gl, site_cohort,
            scalar_params, yield_tail,
        )

    if not linked:
        # Unlinked sample: smooth C^1 switch-zone weights on [0.5 * tv_thresh, tv_thresh] + outer flank taper (D10-14)
        sym_gp = 0.5 * (gposts + gposts.transpose(0, 2, 1))
        tv = 0.5 * np.abs(sym_gp[1:] - sym_gp[:-1]).sum(axis=(1, 2))
        map_x = model.X[n]
        u0 = np.minimum(map_x[0], map_x[1])
        u1 = np.maximum(map_x[0], map_x[1])
        map_sw = (u0[1:] != u0[:-1]) | (u1[1:] != u1[:-1])
        w_tv = _smoothstep_f64((tv - 0.5 * tv_thresh) / max(0.5 * tv_thresh, 1e-12))
        w_edge = np.where(map_sw, 1.0, w_tv)
        zone_w = padded_switch_zone_weights(
            w_edge,
            B,
            refine.bin_distance_morgans,
            bin_site_counts,
            min_bins=pad,
            min_morgans=SWITCH_ZONE_PAD_MORGANS,
            min_sites=SWITCH_ZONE_PAD_MIN_SITES,
            max_sites=SWITCH_ZONE_PAD_MAX_SITES,
        )
        in_zone = zone_w > 0.0
        if in_zone.any() and (return_zones or refine.return_parent_state):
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
            in_runs = _contiguous_runs(in_zone)
            total_in_sites = sum(max(0, int(bin_last[hi - 1]) - int(bin_first[lo])) for lo, hi in in_runs)
            for lo_b, hi_b_excl in in_runs:
                hi_b = hi_b_excl - 1
                s_lo, s_hi = int(bin_first[lo_b]), int(bin_last[hi_b])
                W = s_hi - s_lo
                if W <= 0:
                    continue
                has_taper = bool(np.any(zone_w[lo_b : hi_b + 1] < 1.0))

                def _blend_u_z(z_arr: np.ndarray, abs_lo: int, abs_hi: int, _taper: bool = has_taper) -> np.ndarray:
                    if not _taper or len(z_arr) == 0:
                        return z_arr
                    sb_sub = site_bin[abs_lo:abs_hi]
                    w_sub = zone_w[sb_sub]
                    if bool(np.all(w_sub >= 1.0)):
                        return z_arr
                    w3 = w_sub[:, None, None]
                    return np.ascontiguousarray(w3 * z_arr + (1.0 - w3) * prop_bin[sb_sub], dtype=np.float64)

                def _blend_u_hom(
                    h0_arr: np.ndarray, h1_arr: np.ndarray, abs_lo: int, abs_hi: int, _taper: bool = has_taper
                ) -> tuple[np.ndarray, np.ndarray]:
                    if not _taper or len(h0_arr) == 0:
                        return h0_arr, h1_arr
                    sb_sub = site_bin[abs_lo:abs_hi]
                    w_sub = zone_w[sb_sub]
                    if bool(np.all(w_sub >= 1.0)):
                        return h0_arr, h1_arr
                    w2 = w_sub[:, None]
                    assert my_bin_h0 is not None and my_bin_h1 is not None
                    return (
                        np.ascontiguousarray(w2 * h0_arr + (1.0 - w2) * my_bin_h0[sb_sub], dtype=np.float64),
                        np.ascontiguousarray(w2 * h1_arr + (1.0 - w2) * my_bin_h1[sb_sub], dtype=np.float64),
                    )

                chunk_this = W > chunk_limit or (lazy_zones and total_in_sites > chunk_limit)
                if not chunk_this:
                    post_g = _run_site_zone(
                        lo_b, hi_b, s_lo, s_hi, 0, 0, init_prior_u,
                        _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W, _EMPTY_F2_W,
                    )
                    z_gp = None
                    if return_zones or (refine.return_parent_state and G != 2):
                        z_gp = _blend_u_z(_collapse_post_g(post_g, S), s_lo, s_hi)
                    if return_zones:
                        assert z_gp is not None
                        zones.append((s_lo, s_hi, z_gp))
                    if refine.return_parent_state:
                        if G == 2:
                            h0 = post_g[:, :, :, 0].sum(axis=2) + post_g[:, :, :, 1].sum(axis=1)
                            h1 = post_g[:, :, :, 0].sum(axis=1) + post_g[:, :, :, 1].sum(axis=2)
                            h0, h1 = _blend_u_hom(h0, h1, s_lo, s_hi)
                        else:
                            assert z_gp is not None
                            h0 = z_gp.sum(axis=2)
                            h1 = z_gp.sum(axis=1)
                        _record_site_hom(my_site_hom, h0, h1, lo_b, hi_b, s_lo, bin_first, bin_last)
                    continue
                runner = _make_chunked_runner(lo_b, hi_b, s_lo, s_hi, 0, 0, init_prior_u)
                need_eager_z = return_zones and not lazy_zones
                z_full = np.empty((W, S, S), dtype=np.float64) if need_eager_z else None
                if refine.return_parent_state:
                    _init_site_hom_bins(my_site_hom, lo_b, hi_b, bin_first, bin_last, S)
                if refine.return_parent_state or need_eager_z:
                    for c_idx in range(runner.n_chk):
                        i0 = c_idx * runner.chunk_w
                        i1 = min(W, i0 + runner.chunk_w)
                        pg_c = runner.eval_chunk(c_idx)
                        if z_full is not None:
                            z_full[i0:i1] = _blend_u_z(_collapse_post_g(pg_c, S), s_lo + i0, s_lo + i1)
                        if refine.return_parent_state:
                            if G == 2:
                                h0_c = pg_c[:, :, :, 0].sum(axis=2) + pg_c[:, :, :, 1].sum(axis=1)
                                h1_c = pg_c[:, :, :, 0].sum(axis=1) + pg_c[:, :, :, 1].sum(axis=2)
                            else:
                                z_c = pg_c.reshape(i1 - i0, S, S)
                                h0_c = z_c.sum(axis=2)
                                h1_c = z_c.sum(axis=1)
                            h0_c, h1_c = _blend_u_hom(h0_c, h1_c, s_lo + i0, s_lo + i1)
                            _record_site_hom_slice(
                                my_site_hom, h0_c, h1_c, s_lo + i0, s_lo + i1, lo_b, hi_b, bin_first, bin_last
                            )
                if return_zones:
                    if z_full is not None:
                        zones.append((s_lo, s_hi, z_full))
                    else:
                        if need_gauge_cf:
                            runner.collapse()
                        zones.append((
                            s_lo, s_hi,
                            _ChunkedZonePosterior(
                                W,
                                chunk_limit,
                                S,
                                lambda a, b, _r=runner, _S=S, _sl=s_lo, _bf=_blend_u_z: _bf(
                                    _collapse_post_g(_r.eval_slice(a, b), _S), _sl + a, _sl + b
                                ),
                            ),
                        ))
        parent_out = ParentHomologues(my_bin_h0, my_bin_h1, my_site_hom) if refine.return_parent_state else None
        return prop_bin, zones, parent_out

    # Linked sample: own meiosis/free switch zones union parent site-level switch zones (D10-14)
    n0, n1 = post_bin.shape[1], post_bin.shape[2]
    cur0 = np.where(model.V[n, 0] < 2, model.V[n, 0], 2 + model.X[n, 0]) if kind0 == 1 else model.X[n, 0]
    cur1 = np.where(model.V[n, 1] < 2, model.V[n, 1], 2 + model.X[n, 1]) if kind1 == 1 else model.X[n, 1]
    own_sw = (cur0[1:] != cur0[:-1]) | (cur1[1:] != cur1[:-1])
    tv_state = 0.5 * np.abs(post_bin[1:] - post_bin[:-1]).sum(axis=(1, 2))
    w_tv = _smoothstep_f64((tv_state - 0.5 * tv_thresh) / max(0.5 * tv_thresh, 1e-12))
    w_edge = np.where(own_sw, 1.0, w_tv)
    own_w = padded_switch_zone_weights(
        w_edge,
        B,
        refine.bin_distance_morgans,
        bin_site_counts,
        min_bins=pad,
        min_morgans=SWITCH_ZONE_PAD_MORGANS,
        min_sites=SWITCH_ZONE_PAD_MIN_SITES,
        max_sites=SWITCH_ZONE_PAD_MAX_SITES,
    )
    own_zone = own_w > 0.0

    par_zone = np.zeros(B, dtype=np.bool_)
    if kind0 == 1:
        for b in p0_state.site_hom:
            par_zone[b] = True
    if kind1 == 1:
        for b in p1_state.site_hom:
            par_zone[b] = True
    comb_zone = own_zone | par_zone
    if not comb_zone.any() or (not return_zones and not refine.return_parent_state):
        parent_out = ParentHomologues(my_bin_h0, my_bin_h1, my_site_hom) if refine.return_parent_state else None
        return prop_bin, zones, parent_out

    own_post_by_bin: dict[int, np.ndarray] = {}
    own_post_g_by_bin: dict[int, np.ndarray] = {}
    own_runners: list[tuple[int, int, _ChunkedZoneRunner]] = []
    own_runner_ends: list[int] = []
    use_chunked_own = False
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
        own_runs = _contiguous_runs(own_zone)
        total_own_sites = sum(max(0, int(bin_last[hi - 1]) - int(bin_first[lo])) for lo, hi in own_runs)
        use_chunked_own = total_own_sites > chunk_limit
        for lo_b, hi_b_excl in own_runs:
            hi_b = hi_b_excl - 1
            s_lo, s_hi = int(bin_first[lo_b]), int(bin_last[hi_b])
            W = s_hi - s_lo
            if W <= 0:
                continue
            if use_chunked_own:
                own_runners.append((s_lo, s_hi, _make_chunked_runner(lo_b, hi_b, s_lo, s_hi, kind0, kind1, init_prior_l)))
                own_runner_ends.append(s_hi)
                continue
            p0_h0_z, p0_h1_z = _fill_parent_slice(kind0, p0_state, s_lo, s_hi, lo_b, hi_b, bin_first, bin_last, S)
            p1_h0_z, p1_h1_z = _fill_parent_slice(kind1, p1_state, s_lo, s_hi, lo_b, hi_b, bin_first, bin_last, S)
            post_s_g = _run_site_zone(
                lo_b, hi_b, s_lo, s_hi, kind0, kind1, init_prior_l, p0_h0_z, p0_h1_z, p1_h0_z, p1_h1_z
            )
            if need_gauge_cf:
                for b in range(lo_b, hi_b + 1):
                    b_lo_i = int(bin_first[b]) - s_lo
                    b_hi_i = int(bin_last[b]) - s_lo
                    if b_hi_i > b_lo_i:
                        own_post_g_by_bin[b] = post_s_g[b_lo_i:b_hi_i]
            else:
                post_s_loso = post_s_g.reshape(W, n0, n1)
                for b in range(lo_b, hi_b + 1):
                    b_lo_i = int(bin_first[b]) - s_lo
                    b_hi_i = int(bin_last[b]) - s_lo
                    if b_hi_i > b_lo_i:
                        own_post_by_bin[b] = post_s_loso[b_lo_i:b_hi_i]

    def _make_comb_evaluator(run_lo_b: int, run_hi_b: int):
        def _eval_comb_slice(abs_lo: int, abs_hi: int, *, fill_hom: bool = False) -> np.ndarray:
            w_sub = abs_hi - abs_lo
            if w_sub <= 0:
                return np.zeros((0, S, S), dtype=np.float64)
            z_sub = np.zeros((w_sub, S, S), dtype=np.float64)
            cached_own: list[tuple[int, int, np.ndarray]] = []
            if own_runners:
                ri = bisect_right(own_runner_ends, abs_lo)
                while ri < len(own_runners) and own_runners[ri][0] < abs_hi:
                    r_lo, r_hi, runner = own_runners[ri]
                    ov0 = abs_lo if abs_lo > r_lo else r_lo
                    ov1 = abs_hi if abs_hi < r_hi else r_hi
                    if ov1 > ov0:
                        cached_own.append((ov0, ov1, runner.eval_slice(ov0 - r_lo, ov1 - r_lo)))
                    ri += 1
            co_idx = 0
            b = max(run_lo_b, int(np.searchsorted(bin_last, abs_lo, side="right")))
            while b <= run_hi_b:
                bf = int(bin_first[b])
                if bf >= abs_hi:
                    break
                bl = int(bin_last[b])
                ov0 = abs_lo if abs_lo > bf else bf
                ov1 = abs_hi if abs_hi < bl else bl
                wb = ov1 - ov0
                if wb <= 0:
                    b += 1
                    continue
                q0_h0, q0_h1, q0_site = _parent_bin_slice(kind0, p0_state, b)
                if q0_site:
                    q0_h0 = q0_h0[ov0 - bf : ov1 - bf]
                    q0_h1 = q0_h1[ov0 - bf : ov1 - bf]
                q1_h0, q1_h1, q1_site = _parent_bin_slice(kind1, p1_state, b)
                if q1_site:
                    q1_h0 = q1_h0[ov0 - bf : ov1 - bf]
                    q1_h1 = q1_h1[ov0 - bf : ov1 - bf]
                pg_own = None
                if own_runners:
                    while co_idx < len(cached_own) and cached_own[co_idx][1] <= ov0:
                        co_idx += 1
                    if co_idx < len(cached_own) and cached_own[co_idx][0] <= ov0 and ov1 <= cached_own[co_idx][1]:
                        c_lo, _, c_pg = cached_own[co_idx]
                        pg_own = c_pg[ov0 - c_lo : ov1 - c_lo]
                elif b in own_post_g_by_bin:
                    pg_own = own_post_g_by_bin[b][ov0 - bf : ov1 - bf]
                elif b in own_post_by_bin:
                    pg_own = own_post_by_bin[b][ov0 - bf : ov1 - bf]
                d0 = ov0 - abs_lo
                wb_val = float(own_w[b])
                if need_gauge_cf:
                    z_g0 = np.zeros((wb, S, S), dtype=np.float64)
                    z_g1 = np.zeros((wb, S, S), dtype=np.float64)
                    if pg_own is not None:
                        pg_use = pg_own
                        if wb_val < 1.0:
                            assert joint_g_bin is not None
                            pg_use = wb_val * pg_own + (1.0 - wb_val) * joint_g_bin[b][None, :, :, :]
                        contract_site_zone_meiosis(
                            z_g0, 0, np.ascontiguousarray(pg_use[:, :, :, 0]), kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, S,
                        )
                        contract_site_zone_meiosis(
                            z_g1, 0, np.ascontiguousarray(pg_use[:, :, :, 1]), kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, S,
                        )
                    else:
                        assert joint_g_bin is not None
                        contract_site_zone_bin_const(
                            z_g0, 0, np.ascontiguousarray(joint_g_bin[b, :, :, 0]), kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, wb, S,
                        )
                        contract_site_zone_bin_const(
                            z_g1, 0, np.ascontiguousarray(joint_g_bin[b, :, :, 1]), kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, wb, S,
                        )
                    z_sub[d0 : d0 + wb] = z_g0 + z_g1
                    if fill_hom:
                        dst0, dst1 = my_site_hom[b]
                        dst0[ov0 - bf : ov1 - bf] = z_g0.sum(axis=2) + z_g1.sum(axis=1)
                        dst1[ov0 - bf : ov1 - bf] = z_g0.sum(axis=1) + z_g1.sum(axis=2)
                else:
                    if pg_own is not None:
                        pg_3d = pg_own.reshape(wb, n0, n1) if pg_own.ndim == 4 else pg_own
                        if wb_val < 1.0:
                            pg_3d = np.ascontiguousarray(
                                wb_val * pg_3d + (1.0 - wb_val) * post_bin[b][None, :, :], dtype=np.float64
                            )
                        contract_site_zone_meiosis(
                            z_sub, d0, pg_3d, kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, S,
                        )
                    else:
                        contract_site_zone_bin_const(
                            z_sub, d0, post_bin[b], kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, wb, S,
                        )
                    if fill_hom:
                        zb = z_sub[d0 : d0 + wb]
                        dst0, dst1 = my_site_hom[b]
                        dst0[ov0 - bf : ov1 - bf] = zb.sum(axis=2)
                        dst1[ov0 - bf : ov1 - bf] = zb.sum(axis=1)
                b += 1
            return z_sub

        return _eval_comb_slice

    comb_runs = _contiguous_runs(comb_zone)
    total_comb_sites = sum(max(0, int(bin_last[hi - 1]) - int(bin_first[lo])) for lo, hi in comb_runs)
    for lo_b, hi_b_excl in comb_runs:
        hi_b = hi_b_excl - 1
        s_lo, s_hi = int(bin_first[lo_b]), int(bin_last[hi_b])
        W = s_hi - s_lo
        if W <= 0:
            continue
        chunk_this = use_chunked_own or W > chunk_limit or (lazy_zones and total_comb_sites > chunk_limit)
        if not chunk_this:
            z_gp = np.zeros((W, S, S), dtype=np.float64)
            for b in range(lo_b, hi_b + 1):
                b_lo_i = int(bin_first[b]) - s_lo
                b_hi_i = int(bin_last[b]) - s_lo
                wb = b_hi_i - b_lo_i
                if wb <= 0:
                    continue
                q0_h0, q0_h1, q0_site = _parent_bin_slice(kind0, p0_state, b)
                q1_h0, q1_h1, q1_site = _parent_bin_slice(kind1, p1_state, b)
                wb_val = float(own_w[b])

                if need_gauge_cf:
                    z_g0 = np.zeros((wb, S, S), dtype=np.float64)
                    z_g1 = np.zeros((wb, S, S), dtype=np.float64)
                    if b in own_post_g_by_bin:
                        pg = own_post_g_by_bin[b]
                        if wb_val < 1.0:
                            assert joint_g_bin is not None
                            pg = wb_val * pg + (1.0 - wb_val) * joint_g_bin[b][None, :, :, :]
                        contract_site_zone_meiosis(
                            z_g0, 0, np.ascontiguousarray(pg[:, :, :, 0]), kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, S,
                        )
                        contract_site_zone_meiosis(
                            z_g1, 0, np.ascontiguousarray(pg[:, :, :, 1]), kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, S,
                        )
                    else:
                        assert joint_g_bin is not None
                        contract_site_zone_bin_const(
                            z_g0, 0, np.ascontiguousarray(joint_g_bin[b, :, :, 0]), kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, wb, S,
                        )
                        contract_site_zone_bin_const(
                            z_g1, 0, np.ascontiguousarray(joint_g_bin[b, :, :, 1]), kind0, kind1,
                            q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, wb, S,
                        )
                    if return_zones:
                        z_gp[b_lo_i:b_hi_i] = z_g0 + z_g1
                    my_site_hom[b] = (
                        np.ascontiguousarray(z_g0.sum(axis=2) + z_g1.sum(axis=1), dtype=np.float64),
                        np.ascontiguousarray(z_g0.sum(axis=1) + z_g1.sum(axis=2), dtype=np.float64),
                    )
                elif b in own_post_by_bin:
                    pg_3d = own_post_by_bin[b]
                    if wb_val < 1.0:
                        pg_3d = np.ascontiguousarray(
                            wb_val * pg_3d + (1.0 - wb_val) * post_bin[b][None, :, :], dtype=np.float64
                        )
                    contract_site_zone_meiosis(
                        z_gp, b_lo_i, pg_3d, kind0, kind1,
                        q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, S,
                    )
                else:
                    contract_site_zone_bin_const(
                        z_gp, b_lo_i, post_bin[b], kind0, kind1,
                        q0_h0, q0_h1, q0_site, q1_h0, q1_h1, q1_site, wb, S,
                    )
            if return_zones:
                zones.append((s_lo, s_hi, z_gp))
            if refine.return_parent_state and not need_gauge_cf:
                h0 = z_gp.sum(axis=2)
                h1 = z_gp.sum(axis=1)
                _record_site_hom(my_site_hom, h0, h1, lo_b, hi_b, s_lo, bin_first, bin_last)
            continue
        eval_comb = _make_comb_evaluator(lo_b, hi_b)
        if refine.return_parent_state:
            _init_site_hom_bins(my_site_hom, lo_b, hi_b, bin_first, bin_last, S)
        if not return_zones:
            for off in range(0, W, chunk_limit):
                eval_comb(s_lo + off, s_lo + min(W, off + chunk_limit), fill_hom=refine.return_parent_state)
        elif lazy_zones:
            if refine.return_parent_state:
                for off in range(0, W, chunk_limit):
                    eval_comb(s_lo + off, s_lo + min(W, off + chunk_limit), fill_hom=True)
            zones.append((
                s_lo, s_hi,
                _ChunkedZonePosterior(
                    W, chunk_limit, S, lambda a, b, _sl=s_lo, _fn=eval_comb: _fn(_sl + a, _sl + b)
                ),
            ))
        else:
            z_gp = np.empty((W, S, S), dtype=np.float64)
            for off in range(0, W, chunk_limit):
                off_hi = min(W, off + chunk_limit)
                z_gp[off:off_hi] = eval_comb(s_lo + off, s_lo + off_hi, fill_hom=refine.return_parent_state)
            zones.append((s_lo, s_hi, z_gp))

    if need_gauge_cf and return_zones and lazy_zones:
        # All my_site_hom entries are populated above; release joint_g_bin and evaluate lazy zones collapsed (out_g=1).
        for _, _, runner in own_runners:
            runner.collapse()
        if own_post_g_by_bin:
            for b_k, pg_k in own_post_g_by_bin.items():
                own_post_by_bin[b_k] = np.ascontiguousarray(pg_k.sum(axis=3), dtype=np.float64)
            own_post_g_by_bin.clear()
        joint_g_bin = None
        need_gauge_cf = False

    parent_out = ParentHomologues(my_bin_h0, my_bin_h1, my_site_hom) if refine.return_parent_state else None
    return prop_bin, zones, parent_out


__all__ = [
    "CalibrationReference",
    "EmScratch",
    "GaugeGrid",
    "GaugeParams",
    "GaugeWorkspace",
    "ParentHomologues",
    "ParentZone",
    "SiteEvidence",
    "StreamedCalibrationReference",
    "SwitchRefineContext",
    "YieldData",
    "site_zone_fb_gauge",
    "site_zone_fb_gauge_log",
    "component_site_morgans",
    "contract_bin_b1",
    "contract_site_zone_bin_const",
    "contract_site_zone_meiosis",
    "extract_carry_bp",
    "interior_bin_mask",
    "interior_bin_weights",
    "interior_release_epsilon",
    "orient_zone_slice_from_posts",
    "padded_switch_zone",
    "padded_switch_zone_weights",
    "read_sharing_temper",
    "refine_sample_posteriors",
    "topological_waves",
]
