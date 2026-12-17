"""Physical-bp site races and an independent stationary cascade profile.

Prepare a cascade with realise_profile(extent, Profile(...), profile_rng), using
stream('simulation.profile', seed, contig). Pass the result to draw_sites with
stream('simulation.sites', seed, contig); the genealogy uses its own source stream.
Positions-mode arrays are loaded by the caller. This module performs no file I/O.
Extent accepts a record with start_bp/end_bp or a pair of bounds. All genetic
coordinates subtract the map at extent.start_bp, including maps with origins/tails.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..contracts.roles import frozen_array, record_field, schema_field
from ..core.errors import InputError
from .parameters import (PROFILE_MASKED_FRACTION, PROFILE_MASKED_MEAN_BP, PROFILE_SCALES_BP,
                         PROFILE_SIGMAS, SITE_BISECTION_STEPS, SITE_CHUNK_BP)

__all__ = ['Profile', 'RealisedProfile', 'SiteMode', 'realise_profile', 'profile_values',
           'weight_chunks', 'draw_sites', 'draw_site_set', 'relative_morgans']


@dataclass(frozen=True, eq=False)
class Profile:
    """Cascade parameters: log-intensity SDs, stationary covered share and mean stretch bp."""

    kind: str = record_field('state', dtype='str', default='none')
    sigmas: np.ndarray = record_field('state', axes=('scale',), dtype='float64',
                                      default_factory=lambda: np.array(PROFILE_SIGMAS))
    masked_fraction: float = record_field('state', dtype='float64', default=PROFILE_MASKED_FRACTION)
    masked_mean_bp: float = record_field('state', units='bp', dtype='float64', default=PROFILE_MASKED_MEAN_BP)
    schema: int = schema_field(1)

    def __post_init__(self):
        object.__setattr__(self, 'sigmas', frozen_array(self.sigmas, np.float64))
        if self.kind not in ('none', 'cascade'):
            raise InputError('profile kind must be none or cascade')
        if self.sigmas.shape != (5,) or np.any(~np.isfinite(self.sigmas)) or np.any(self.sigmas < 0):
            raise InputError('profile sigmas must be five finite nonnegative log-intensity standard deviations')
        if not np.isfinite(self.masked_fraction) or not 0 <= self.masked_fraction < 1:
            raise InputError('masked_fraction must be finite and in [0, 1)')
        if not np.isfinite(self.masked_mean_bp) or self.masked_mean_bp < 1.0:
            raise InputError('masked_mean_bp must be finite and at least 1 bp')


@dataclass(frozen=True, eq=False)
class RealisedProfile:
    """Profile draws, made once on the independent profile stream; immutable across chunks."""

    specification: Profile = record_field('state', dtype='Profile')
    bounds: tuple[float, float] = record_field('state', axes=('bound',), units='bp', dtype='float64')
    first_cell: np.ndarray = record_field('state', axes=('scale',), dtype='int64')
    log_cells: tuple[np.ndarray, ...] = record_field('state', axes=('scale', 'cell'), dtype='float64')
    mask_starts: np.ndarray = record_field('state', axes=('stretch',), units='bp', dtype='float64')
    mask_ends: np.ndarray = record_field('state', axes=('stretch',), units='bp', dtype='float64')
    schema: int = schema_field(1)

    def __post_init__(self):
        for name, dtype in (('first_cell', np.int64), ('mask_starts', np.float64), ('mask_ends', np.float64)):
            object.__setattr__(self, name, frozen_array(getattr(self, name), dtype))
        object.__setattr__(self, 'log_cells', tuple(frozen_array(a, np.float64) for a in self.log_cells))


@dataclass(frozen=True, eq=False)
class SiteMode:
    """One mode; positions are the caller-loaded int64 bp vector, never a path."""

    count: int | None = record_field('state', units='sites', dtype='int', default=None)
    per_mb: float | None = record_field('state', units='sites/Mb', dtype='float64', default=None)
    positions: np.ndarray | None = record_field('state', axes=('site',), units='bp', dtype='int64', default=None)
    schema: int = schema_field(1)

    def __post_init__(self):
        if sum(v is not None for v in (self.count, self.per_mb, self.positions)) != 1:
            raise InputError('exactly one of count, per_mb or positions is required')
        if self.count is not None and (isinstance(self.count, (bool, np.bool_)) or
                                      not isinstance(self.count, (int, np.integer)) or self.count < 1):
            raise InputError('count must be a positive integer')
        if self.per_mb is not None and (not np.isfinite(self.per_mb) or self.per_mb <= 0):
            raise InputError('per_mb must be positive and finite')
        if self.positions is not None:
            raw = np.asarray(self.positions)
            if raw.ndim != 1 or raw.dtype.kind not in 'iu' or np.any(raw[1:] <= raw[:-1]):
                raise InputError('positions must be a sorted unique integer bp vector')
            object.__setattr__(self, 'positions', frozen_array(raw, np.int64))


def _bounds(extent):
    start, end = ((extent.start_bp, extent.end_bp) if hasattr(extent, 'start_bp') else extent)
    start, end = float(start), float(end)
    if not np.isfinite(start) or not np.isfinite(end) or start < 1 or end < start or end >= np.iinfo(np.int64).max:
        raise InputError('extent requires finite ordered bp bounds starting at or above 1')
    return start, end


def relative_morgans(extent, chromosome_map, positions):
    """Forward map only: equal coordinates on plateaus are retained."""
    start, _ = _bounds(extent)
    return np.asarray(chromosome_map.cumulative_morgans(positions) - chromosome_map.cumulative_morgans(start),
                      dtype=np.float64)


def realise_profile(extent, profile: Profile, rng: np.random.Generator) -> RealisedProfile:
    """Draw cell normals and exact stationary Poisson Boolean stretches, without bp arrays."""
    start, end = _bounds(extent)
    if not isinstance(rng, np.random.Generator):
        raise InputError('profile requires a numpy Generator')
    first, cells = [], []
    if profile.kind == 'cascade':
        for scale, sigma in zip(PROFILE_SCALES_BP, profile.sigmas):
            a, b = int(np.floor((start - 1) / scale)), int(np.floor((end - 1) / scale))
            first.append(a)
            cells.append(sigma * rng.standard_normal(b - a + 1) - sigma * sigma / 2)
    starts, ends = [], []
    if profile.kind == 'cascade' and profile.masked_fraction > 0:
        if not math.isfinite(profile.masked_mean_bp) or profile.masked_mean_bp < 1.0:
            raise InputError('masked_mean_bp must be finite and at least 1 bp')
        hazard = -np.log1p(-profile.masked_fraction)
        rate = hazard / profile.masked_mean_bp
        # Conditional residual lifetimes of all stretches already covering the left boundary.
        k = rng.poisson(hazard)
        for residual in rng.exponential(profile.masked_mean_bp, k):
            starts.append(start)
            ends.append(start + residual)
        with np.errstate(divide='ignore', over='ignore'):
            scale = math.inf if rate <= 0.0 else 1.0 / rate
        x = start
        while math.isfinite(scale) and scale > 0.0:
            nxt = x + rng.exponential(scale)
            x = nxt if nxt > x else math.nextafter(x, math.inf)
            if x > end:
                break
            starts.append(x)
            ends.append(x + rng.exponential(profile.masked_mean_bp))
    # Conditional stretches start at the left boundary. Subsequent starts are increasing.
    ms, me = [], []
    for a, b in zip(starts, ends, strict=True):
        if me and a <= me[-1]:
            me[-1] = max(me[-1], b)
        else:
            ms.append(a)
            me.append(b)
    return RealisedProfile(profile, (start, end), np.array(first, np.int64), tuple(cells),
                           np.array(ms), np.array(me))


def profile_values(profile, positions):
    """m(y), with cascade cell origin floor((y-1)/scale) and half-open mask intervals."""
    y = np.asarray(positions)
    spec = profile.specification if isinstance(profile, RealisedProfile) else profile
    if spec.kind == 'none':
        return np.ones(y.shape)
    if not isinstance(profile, RealisedProfile):
        raise InputError('prepare cascade with realise_profile on its independent profile stream')
    if np.any(y < profile.bounds[0]) or np.any(y > profile.bounds[1]):
        raise InputError('profile does not cover the requested bp positions')
    logm = np.zeros(y.shape)
    for i, scale in enumerate(PROFILE_SCALES_BP):
        cell = np.floor((y - 1) / scale).astype(np.int64) - profile.first_cell[i]
        logm += profile.log_cells[i][cell]
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        m = np.exp(logm)
    if len(profile.mask_starts):
        from ..core.positions import insertion_indices

        idx = insertion_indices(profile.mask_starts, y, right=True) - 1
        masked = (idx >= 0) & (y < profile.mask_ends[np.maximum(idx, 0)])
        m[masked] = 0
    return m


def _validate_weights(extent, chromosome_map, starts_morgans, S, profile, chunk_size, starts_bp=None):
    start, end = _bounds(extent)
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise InputError('chunk_size must be a positive integer (bp)')
    starts, sep = np.asarray(starts_morgans, dtype=np.float64), np.asarray(S, dtype=np.float64)
    length = float(chromosome_map.interval_morgans(start, end))
    if not np.isfinite(length) or length < 0:
        raise InputError('map length over the extent must be finite and nonnegative (Morgans)')
    if (starts.ndim != 1 or not len(starts) or starts[0] != 0 or sep.shape != starts.shape or
            np.any(~np.isfinite(starts)) or np.any(np.diff(starts) < 0) or starts[-1] > length):
        raise InputError('separating intervals require increasing relative Morgan starts from 0 within the extent')
    equal = starts[1:] == starts[:-1]
    if starts_bp is None and equal.any():
        raise InputError('separating intervals require increasing relative Morgan starts from 0 within the extent')
    if starts_bp is not None:
        if starts_bp.shape != starts.shape or np.any(starts_bp[1:][equal] <= starts_bp[:-1][equal]):
            raise InputError('physical interval starts must increase within a map plateau')
    if np.any(~np.isfinite(sep)) or np.any(sep < 0):
        raise InputError('separating lengths must be finite and nonnegative (generations)')
    if isinstance(profile, RealisedProfile) and profile.bounds != (start, end):
        raise InputError('realised profile extent does not match site extent')
    spec = profile.specification if isinstance(profile, RealisedProfile) else profile
    if not isinstance(spec, Profile):
        raise InputError('profile must be a Profile or RealisedProfile')
    if spec.kind == 'cascade' and not isinstance(profile, RealisedProfile):
        raise InputError('prepare cascade with realise_profile on its independent profile stream')
    return int(np.ceil(start)), int(np.floor(end)), starts, sep


def _separating_rows(extent, chromosome_map, positions, starts, starts_bp):
    from ..core.positions import coordinate_order, insertion_indices, plateau_indices

    if np.any(positions[1:] < positions[:-1]):
        # A vector of trial points from different inverse-map brackets can be unordered.
        order = coordinate_order(positions)
        out = np.empty(len(positions), dtype=np.int64)
        out[order] = _separating_rows(extent, chromosome_map, positions[order], starts, starts_bp)
        return out
    x = relative_morgans(extent, chromosome_map, positions)
    if starts_bp is None:
        return insertion_indices(starts, x, right=True) - 1
    return plateau_indices(starts, starts_bp, x, positions) - 1


def weight_chunks(extent, chromosome_map, starts_morgans, S, profile, *, chunk_size=SITE_CHUNK_BP, starts_bp=None):
    """Yield (integer bp, finite nonnegative S*m) in ascending physical order."""
    lo, hi, starts, sep = _validate_weights(extent, chromosome_map, starts_morgans, S, profile, chunk_size, starts_bp)
    row = 0
    for a in range(lo, hi + 1, chunk_size):
        y = np.arange(a, min(a + chunk_size, hi + 1), dtype=np.int64)
        # Restrict each projection to its own interval slice. A long interval may span many chunks.
        end_x = float(relative_morgans(extent, chromosome_map, y[-1]))
        stop = row + 1
        while stop < len(starts) and (
            starts[stop] < end_x or (starts[stop] == end_x and (starts_bp is None or starts_bp[stop] <= y[-1]))
        ):
            stop += 1
        bp = None if starts_bp is None else starts_bp[row:stop]
        idx = row + _separating_rows(extent, chromosome_map, y, starts[row:stop], bp)
        row = stop - 1
        with np.errstate(over='ignore', invalid='ignore'):
            w = sep[idx] * profile_values(profile, y)
        if np.any(~np.isfinite(w)):
            raise InputError('site weights S*m must be finite')
        yield y, w


def _rle_positive(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compress positive entries of ``w`` into consecutive (value, count) runs."""
    pos = w[w > 0]
    if not len(pos):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    diff = np.empty(len(pos), dtype=np.bool_)
    diff[0] = True
    if len(pos) > 1:
        np.not_equal(pos[1:], pos[:-1], out=diff[1:])
    starts = np.flatnonzero(diff)
    counts = np.diff(np.append(starts, len(pos)))
    return pos[starts].copy(), counts


def _append_rle(val_parts: list[np.ndarray], count_parts: list[np.ndarray], vals: np.ndarray, counts: np.ndarray) -> None:
    """Append a chunk's positive runs, merging across chunk boundaries for exact chunk-size invariance."""
    if not len(vals):
        return
    if val_parts and val_parts[-1][-1] == vals[0]:
        count_parts[-1][-1] += counts[0]
        if len(vals) > 1:
            val_parts.append(vals[1:])
            count_parts.append(counts[1:])
    else:
        val_parts.append(vals)
        count_parts.append(counts)


def _wide_threshold_compressed(u_vals: np.ndarray, m_counts: np.ndarray, target: float, lower: float):
    """Extended-range fallback on compressed positive runs for weights requiring c beyond float64."""
    u_ld = u_vals.astype(np.longdouble)
    m_ld = m_counts.astype(np.longdouble)
    target_ld = np.longdouble(target)

    def expected(c):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return np.sum(m_ld * (-np.expm1(-c * u_ld)))

    ld_max = np.finfo(np.longdouble).max
    ld_half = ld_max / np.longdouble(2)
    max_cap = np.sum(m_ld[u_ld > 0])
    if max_cap <= target_ld:
        return ld_max
    lo = np.longdouble(lower)
    if not np.isfinite(lo) or lo < 0:
        lo = ld_max if lo > 0 else np.longdouble(0)
    hi = lo * np.longdouble(2) if (lo > 0 and lo <= ld_half) else (ld_max if lo > 0 else np.longdouble(1))
    while True:
        val = expected(hi)
        if not np.isfinite(val) or val >= target_ld:
            break
        if not np.isfinite(hi) or hi >= ld_half:
            hi = ld_max
            break
        old_hi = hi
        lo = hi
        hi = hi * np.longdouble(2)
        if not np.isfinite(hi) or hi <= old_hi:
            hi = ld_max
            break
    for _ in range(SITE_BISECTION_STEPS):
        mid = lo + (hi - lo) / 2
        if expected(mid) < target_ld:
            lo = mid
        else:
            hi = mid
    return lo + (hi - lo) / 2


def _threshold_compressed(u_vals: np.ndarray, m_counts: np.ndarray, target: float, maximum: float):
    """Solve sum_r m_r * (1 - exp(-c * u_r)) = target via safeguarded Newton on strictly concave f(c)."""
    m_f = m_counts.astype(np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        mu_f = m_f * u_vals
        w_tot = float(mu_f.sum())
    capacity = float(m_f.sum())
    use_complement = target > 0.5 * capacity
    rem_target = capacity - target
    eps = np.finfo(np.float64).eps
    tiny = np.finfo(np.float64).tiny

    def residual_and_deriv(c: float) -> tuple[float, float]:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            cw = c * u_vals
            exp_neg = np.exp(-cw)
            if use_complement:
                # f(c) - target = (capacity - sum(m * exp(-cw))) - target = rem_target - sum(m * exp(-cw))
                residual = rem_target - float(np.dot(m_f, exp_neg))
            else:
                residual = float(np.dot(m_f, -np.expm1(-cw))) - target
            deriv = float(np.dot(mu_f, exp_neg))
        return residual, deriv

    lo = target / w_tot if (w_tot > 0.0 and np.isfinite(w_tot)) else 0.0
    if lo > 0.0 and residual_and_deriv(lo)[0] >= 0.0:
        lo = 0.0
    hi = 1.0 / maximum if maximum > 0.0 else np.finfo(float).max
    if not np.isfinite(hi) or hi <= lo:
        hi = max(2.0 * lo, tiny) if (lo > 0.0 and np.isfinite(2.0 * lo)) else np.finfo(float).max
    while residual_and_deriv(hi)[0] < 0.0:
        if hi >= np.finfo(float).max / 2.0:
            hi = np.finfo(float).max
            if residual_and_deriv(hi)[0] < 0.0:
                return _wide_threshold_compressed(u_vals, m_counts, target, hi)
            break
        lo = hi
        hi *= 2.0

    c = lo if lo > 0.0 else 0.5 * hi
    for _ in range(SITE_BISECTION_STEPS):
        res, deriv = residual_and_deriv(c)
        if res == 0.0:
            return c
        if res < 0.0:
            lo = max(lo, c)
        else:
            hi = min(hi, c)
        if hi - lo <= 4.0 * eps * max(hi, tiny):
            return lo + 0.5 * (hi - lo)
        if deriv > 0.0 and np.isfinite(deriv):
            cand = c - res / deriv
            if lo < cand < hi:
                if abs(cand - c) <= 4.0 * eps * max(c, tiny):
                    return cand
                c = cand
                continue
        c = lo + 0.5 * (hi - lo)
    return lo + 0.5 * (hi - lo)


def _smallest(clocks, positions, count):
    from ..core.positions import coordinate_order

    if len(clocks) <= count:
        return clocks, positions
    cutoff = np.partition(clocks, count - 1)[count - 1]
    before = np.flatnonzero(clocks < cutoff)
    ties = np.flatnonzero(clocks == cutoff)
    # Exact floating ties (including infinities) resolve by physical position.
    tied = ties[coordinate_order(positions[ties])[:count - len(before)]]
    chosen = np.concatenate((before, tied))
    return clocks[chosen], positions[chosen]


def _smc_bp_starts(extent, chromosome_map, lo: int, hi: int, starts: np.ndarray, starts_bp) -> np.ndarray:
    """Exact integer bp start in [lo, hi + 1] for each separating interval."""
    n_seg = len(starts)
    bp = np.empty(n_seg, dtype=np.int64)
    bp[0] = lo
    if n_seg == 1:
        return bp
    cmap = getattr(chromosome_map, "chromosome", chromosome_map)
    m0 = float(chromosome_map.cumulative_morgans(lo))
    est_f = None
    if hasattr(cmap, "inverse_morgans"):
        try:
            est_f = np.ceil(np.asarray(cmap.inverse_morgans(m0 + starts[1:]), dtype=np.float64))
        except ValueError:
            est_f = None
    if est_f is None:
        est_f = np.full(n_seg - 1, float(lo), dtype=np.float64)
    if starts_bp is not None:
        same = (starts[1:] == starts[:-1]) & np.isfinite(starts_bp[1:])
        if np.any(same):
            est_f = np.where(same, np.ceil(starts_bp[1:]), est_f)
    bp[1:] = np.clip(est_f, float(lo), float(hi + 1)).astype(np.int64)

    # Pull back any overestimate (0-1 step normally; binary search fallback across wide plateaus).
    cand = np.flatnonzero(bp[1:] > lo) + 1
    for _step in range(3):
        if not len(cand):
            break
        rows = _separating_rows(extent, chromosome_map, bp[cand] - 1, starts, starts_bp)
        move = rows >= cand
        if not np.any(move):
            cand = np.empty(0, dtype=np.int64)
            break
        bp[cand[move]] -= 1
        cand = cand[move]
        cand = cand[bp[cand] > lo]
    if len(cand):
        b_lo = np.full(len(cand), lo, dtype=np.int64)
        b_hi = bp[cand].copy()
        while np.any(b_lo < b_hi):
            mid = b_lo + (b_hi - b_lo) // 2
            rows = _separating_rows(extent, chromosome_map, mid, starts, starts_bp)
            go_left = rows >= cand
            b_hi = np.where(go_left, mid, b_hi)
            b_lo = np.where(go_left, b_lo, mid + 1)
        bp[cand] = b_lo

    # Push forward any underestimate (0-1 step normally; binary search fallback across wide plateaus).
    cand = np.flatnonzero(bp[1:] <= hi) + 1
    for _step in range(3):
        if not len(cand):
            break
        rows = _separating_rows(extent, chromosome_map, bp[cand], starts, starts_bp)
        move = rows < cand
        if not np.any(move):
            cand = np.empty(0, dtype=np.int64)
            break
        bp[cand[move]] += 1
        cand = cand[move]
        cand = cand[bp[cand] <= hi]
    if len(cand):
        b_lo = bp[cand].copy()
        b_hi = np.full(len(cand), hi + 1, dtype=np.int64)
        while np.any(b_lo < b_hi):
            mid = b_lo + (b_hi - b_lo) // 2
            rows = _separating_rows(extent, chromosome_map, mid, starts, starts_bp)
            go_right = rows < cand
            b_lo = np.where(go_right, mid + 1, b_lo)
            b_hi = np.where(go_right, b_hi, mid)
        bp[cand] = b_lo
    return bp


def _split_runs_by_excluded(
    r_starts: np.ndarray, r_counts: np.ndarray, r_vals: np.ndarray, excl: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove sorted unique integer positions ``excl`` from sorted disjoint runs ``(r_starts, r_counts, r_vals)``."""
    from ..core.positions import insertion_indices, merge_unique

    if not len(r_starts) or not len(excl):
        return r_starts, r_counts, r_vals
    r_ends = r_starts + r_counts
    idx = insertion_indices(r_starts, excl, right=True) - 1
    hit = (idx >= 0) & (excl < r_ends[np.maximum(idx, 0)])
    if not np.any(hit):
        return r_starts, r_counts, r_vals
    ex = excl[hit]
    cuts = merge_unique(merge_unique(r_starts, r_ends), merge_unique(ex, ex + 1))
    a, b = cuts[:-1], cuts[1:]
    orig = insertion_indices(r_starts, a, right=True) - 1
    in_orig = (orig >= 0) & (a < r_ends[np.maximum(orig, 0)])
    ex_pos = insertion_indices(ex, a)
    is_ex = (ex_pos < len(ex)) & (ex[np.minimum(ex_pos, len(ex) - 1)] == a)
    keep = in_orig & ~is_ex
    return a[keep], (b - a)[keep], r_vals[orig[keep]]


def _exact_runs(
    extent, chromosome_map, lo: int, hi: int, starts: np.ndarray, sep: np.ndarray, profile, excl: np.ndarray, starts_bp
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact positive piecewise-constant weight runs ``(starts, counts, vals)`` without per-bp loops."""
    from ..core.positions import insertion_indices

    if lo > hi:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64)
    seg_bp_start = _smc_bp_starts(extent, chromosome_map, lo, hi, starts, starts_bp)
    spec = profile.specification if isinstance(profile, RealisedProfile) else profile
    excl_in = excl[(excl >= lo) & (excl <= hi)] if len(excl) else excl

    if spec.kind == "none":
        seg_bp_end = np.r_[seg_bp_start[1:], hi + 1]
        counts = seg_bp_end - seg_bp_start
        keep = (counts > 0) & (sep > 0)
        return _split_runs_by_excluded(seg_bp_start[keep], counts[keep], sep[keep], excl_in)

    # Cascade profile: piecewise-constant on 10-bp cells (except rare boundary-straddling cells evaluated per bp).
    base_scale = int(PROFILE_SCALES_BP[0])
    c0 = (lo - 1) // base_scale
    c1 = (hi - 1) // base_scale
    n_cells = int(c1 - c0 + 1)
    cell_idx = np.arange(c0, c1 + 1, dtype=np.int64)
    cell_lo = np.maximum(lo, 1 + cell_idx * base_scale)
    cell_hi = np.minimum(hi + 1, 1 + (cell_idx + 1) * base_scale)
    cell_counts = cell_hi - cell_lo

    logm = profile.log_cells[0][cell_idx - profile.first_cell[0]].copy()
    for scale_i, scale in enumerate(PROFILE_SCALES_BP[1:], start=1):
        mult = int(scale) // base_scale
        logm += profile.log_cells[scale_i][(cell_idx // mult) - profile.first_cell[scale_i]]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        m_val = np.exp(logm)

    dirty = np.zeros(n_cells, dtype=bool)
    if len(profile.mask_starts):
        m_idx = insertion_indices(profile.mask_starts, cell_lo, right=True) - 1
        masked_lo = (m_idx >= 0) & (cell_lo < profile.mask_ends[np.maximum(m_idx, 0)])
        m_val[masked_lo] = 0.0
        for edge_arr in (profile.mask_starts, profile.mask_ends):
            edge_bp = np.ceil(edge_arr).astype(np.int64)
            in_ext = (edge_bp > lo) & (edge_bp <= hi)
            if np.any(in_ext):
                ci = (edge_bp[in_ext] - 1) // base_scale - c0
                dirty[ci] = True
                # A boundary landing at cell_lo only flips the transition between ci-1 and ci;
                # marking ci covers any interior split and ci-1 is untouched unless straddled.
    if len(seg_bp_start) > 1:
        cuts = seg_bp_start[1:]
        in_ext = (cuts > lo) & (cuts <= hi)
        if np.any(in_ext):
            dirty[(cuts[in_ext] - 1) // base_scale - c0] = True
    if len(excl_in):
        dirty[(excl_in - 1) // base_scale - c0] = True

    clean = ~dirty
    c_lo = cell_lo[clean]
    c_cnt = cell_counts[clean]
    s_idx = insertion_indices(seg_bp_start, c_lo, right=True) - 1
    with np.errstate(over="ignore", invalid="ignore"):
        w_clean = sep[s_idx] * m_val[clean]
    if np.any(~np.isfinite(w_clean)):
        raise InputError("site weights S*m must be finite")
    pos_c = w_clean > 0
    r_starts_parts = [c_lo[pos_c]]
    r_counts_parts = [c_cnt[pos_c]]
    r_vals_parts = [w_clean[pos_c]]

    dirty_idx = np.flatnonzero(dirty)
    if len(dirty_idx):
        d_lo = cell_lo[dirty_idx]
        d_cnt = cell_counts[dirty_idx]
        offsets = np.arange(int(d_cnt.sum()), dtype=np.int64) - np.repeat(np.cumsum(d_cnt) - d_cnt, d_cnt)
        y_d = np.repeat(d_lo, d_cnt) + offsets
        idx_d = _separating_rows(extent, chromosome_map, y_d, starts, starts_bp)
        with np.errstate(over="ignore", invalid="ignore"):
            w_d = sep[idx_d] * profile_values(profile, y_d)
        if np.any(~np.isfinite(w_d)):
            raise InputError("site weights S*m must be finite")
        if len(excl_in):
            ep = insertion_indices(excl_in, y_d)
            is_ex = (ep < len(excl_in)) & (excl_in[np.minimum(ep, len(excl_in) - 1)] == y_d)
            w_d[is_ex] = 0.0
        pos_d = w_d > 0
        if np.any(pos_d):
            r_starts_parts.append(y_d[pos_d])
            r_counts_parts.append(np.ones(int(np.count_nonzero(pos_d)), dtype=np.int64))
            r_vals_parts.append(w_d[pos_d])

    if len(r_starts_parts) == 1:
        return r_starts_parts[0], r_counts_parts[0], r_vals_parts[0]
    # Both streams are sorted and disjoint. Each dirty base has its own run.
    regular, split = r_starts_parts
    is_split = np.zeros(len(regular) + len(split), dtype=bool)
    is_split[insertion_indices(regular, split) + np.arange(len(split))] = True

    def merge(parts):
        out = np.empty(len(is_split), dtype=parts[0].dtype)
        out[is_split] = parts[1]
        out[~is_split] = parts[0]
        return out

    return merge(r_starts_parts), merge(r_counts_parts), merge(r_vals_parts)


def _run_hit_probs(threshold, r_vals: np.ndarray) -> np.ndarray:
    """1 - exp(-threshold * w) clipped to [0, 1], handling float64 and longdouble thresholds."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if isinstance(threshold, np.longdouble):
            p = (-np.expm1(-threshold * r_vals.astype(np.longdouble))).astype(np.float64)
        else:
            p = -np.expm1(-float(threshold) * r_vals)
    return np.clip(p, 0.0, 1.0)


def _sample_from_runs(
    r_starts: np.ndarray, r_counts: np.ndarray, k_run: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``k_run[j]`` distinct uniform integer positions from each run ``j``, returning ``(positions, run_indices)``."""
    nz = np.flatnonzero(k_run > 0)
    if not len(nz):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    k_nz = k_run[nz]
    is_one = k_nz == 1
    pos_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    if np.any(is_one):
        j1 = nz[is_one]
        pos_parts.append(r_starts[j1] + rng.integers(0, r_counts[j1]))
        idx_parts.append(j1)
    if not np.all(is_one):
        for j in nz[~is_one].tolist():
            cnt = int(r_counts[j])
            k = int(k_run[j])
            if k == cnt:
                offs = np.arange(cnt, dtype=np.int64)
            else:
                offs = rng.choice(cnt, size=k, replace=False).astype(np.int64)
            pos_parts.append(int(r_starts[j]) + offs)
            idx_parts.append(np.full(k, j, dtype=np.int64))
    pos = np.concatenate(pos_parts) if len(pos_parts) > 1 else pos_parts[0]
    ridx = np.concatenate(idx_parts) if len(idx_parts) > 1 else idx_parts[0]
    return pos, ridx


def _remaining_clocks(starts, counts, weights, need, rng):
    """Finish a short race by memorylessness, with O(need + chunk) scratch.

    Generate at least ``need`` independent residual clocks per full chunk. Retaining the
    best ``need`` so far therefore costs linear work over the remaining eligible bases.
    """
    size = max(SITE_CHUNK_BP, need)
    best = np.empty(0, np.longdouble)
    chosen = np.empty(0, np.int64)
    ends = counts.cumsum()
    row = 0
    for left in range(0, int(ends[-1]), size):
        right = min(left + size, int(ends[-1]))
        first = row
        while ends[row] < right:
            row += 1
        span = slice(first, row + 1)
        widths = counts[span].copy()
        widths[0] -= left - (int(ends[first - 1]) if first else 0)
        widths[-1] -= int(ends[row]) - right
        y = np.arange(left, right) + np.repeat(starts[span] - (ends[span] - counts[span]), widths)
        with np.errstate(over="ignore", under="ignore"):
            clocks = rng.exponential(size=len(y)).astype(np.longdouble) / np.repeat(weights[span], widths)
        best, chosen = _smallest(np.concatenate((best, clocks)), np.concatenate((chosen, y)), need)
    return chosen


def _draw_count_from_runs(
    r_starts: np.ndarray, r_counts: np.ndarray, r_vals: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact Exp(1)/w top-``count`` weighted race directly on piecewise-constant runs."""
    from ..core.positions import coordinate_order

    picked: list[np.ndarray] = []
    rem_starts, rem_counts, rem_vals = r_starts, r_counts, r_vals
    need = int(count)
    zero_streak = 0
    while need > 0:
        rem_cap = int(rem_counts.sum())
        if need >= rem_cap:
            offs = np.arange(rem_cap, dtype=np.int64) - np.repeat(np.cumsum(rem_counts) - rem_counts, rem_counts)
            picked.append(np.repeat(rem_starts, rem_counts) + offs)
            break
        if rem_cap <= max(4096, 2 * need):
            offs = np.arange(rem_cap, dtype=np.int64) - np.repeat(np.cumsum(rem_counts) - rem_counts, rem_counts)
            y = np.repeat(rem_starts, rem_counts) + offs
            w = np.repeat(rem_vals, rem_counts)
            with np.errstate(over="ignore", under="ignore"):
                clocks = rng.exponential(1.0, len(y)).astype(np.longdouble) / w
            _, best_y = _smallest(clocks, y, need)
            picked.append(best_y)
            break
        vmax = float(rem_vals.max())
        if not math.isfinite(vmax) or vmax <= 0.0:
            raise InputError("site weights must be positive and finite")
        q_target = min(rem_cap - 0.5, need + 6.0 * math.sqrt(need) + 32.0)
        work_vals = rem_vals
        c_hi = _threshold_compressed(work_vals, rem_counts, q_target, vmax)
        p_run = _run_hit_probs(c_hi, work_vals)
        expected_hits = float(np.dot(rem_counts, p_run)) if np.all(np.isfinite(p_run)) else 0.0
        if expected_hits < 1.0 and vmax != 1.0:
            with np.errstate(over="ignore", under="ignore"):
                scaled = rem_vals / vmax
            if np.all(np.isfinite(scaled)):
                work_vals = scaled
                c_hi = _threshold_compressed(work_vals, rem_counts, q_target, float(work_vals.max()))
                p_run = _run_hit_probs(c_hi, work_vals)
        if not np.all(np.isfinite(p_run)) or not np.any(p_run > 0.0):
            raise InputError("site weights underflowed sampling probability")
        k_run = rng.binomial(rem_counts, p_run)
        n_fired = int(k_run.sum())
        if n_fired == 0:
            zero_streak += 1
            if zero_streak >= 64:
                raise InputError("site race made no progress: weights underflowed sampling probability")
            continue
        zero_streak = 0
        pos_fired, ridx_fired = _sample_from_runs(rem_starts, rem_counts, k_run, rng)
        if n_fired >= need:
            u = rng.random(n_fired)
            w_f = work_vals[ridx_fired]
            p_f = p_run[ridx_fired]
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                # Exact truncated exponential T | (T <= c_hi): inverse CDF is -log1p(-u * p) / w.
                clocks = (-np.log1p(-u * p_f)).astype(np.longdouble) / w_f.astype(np.longdouble)
            _, best_y = _smallest(clocks, pos_fired, need)
            picked.append(best_y)
            break
        # Fired sites precede every unfired site. Avoid repeatedly scanning and splitting the
        # runs after a short draw. Residual clocks have their original independent exponential law.
        picked.append(pos_fired)
        need -= n_fired
        rem_starts, rem_counts, rem_vals = _split_runs_by_excluded(
            rem_starts, rem_counts, rem_vals, pos_fired[coordinate_order(pos_fired)]
        )
        picked.append(_remaining_clocks(rem_starts, rem_counts, rem_vals, need, rng))
        break
    result = np.concatenate(picked) if picked else np.empty(0, np.int64)
    return result[coordinate_order(result)]


def draw_sites(extent, chromosome_map, starts_morgans, S, profile, mode, rng, *, chunk_size=SITE_CHUNK_BP,
               exclude_positions=(), starts_bp=None):
    """Return sorted unique positions int64[L] and dropped positions int64[D].

    Exact Exp(1)/w weighted site race evaluated on piecewise-constant weight runs
    (SMC' intervals under profile 'none', 10-bp cells with exact boundary splits
    under profile 'cascade'). Chunk size is accepted for interface compatibility
    and never changes the realised site set. Count zero and per_mb endpoints are
    refused by the design.
    """
    from ..core.positions import coordinate_order

    if not isinstance(mode, SiteMode):
        mode = SiteMode(**mode)
    if not isinstance(rng, np.random.Generator):
        raise InputError('site clocks require a numpy Generator')
    lo, hi, starts, sep = _validate_weights(extent, chromosome_map, starts_morgans, S, profile, chunk_size, starts_bp)
    spec = profile.specification if isinstance(profile, RealisedProfile) else profile
    if mode.positions is not None:
        if spec.kind != 'none':
            raise InputError('positions mode requires profile none')
        y = mode.positions
        if np.any(y < lo) or np.any(y > hi):
            raise InputError('listed positions must be within the extent')
        idx = _separating_rows(extent, chromosome_map, y, starts, starts_bp)
        keep = sep[idx] > 0
        return y[keep].copy(), y[~keep].copy()
    excl = np.asarray(exclude_positions, dtype=np.int64)
    if np.any(excl[1:] <= excl[:-1]):
        excl = excl[coordinate_order(excl)]
        excl = excl[np.r_[True, excl[1:] != excl[:-1]]]
    r_starts, r_counts, r_vals = _exact_runs(extent, chromosome_map, lo, hi, starts, sep, profile, excl, starts_bp)
    capacity = int(r_counts.sum())
    maximum = float(r_vals.max(initial=0.0))
    if mode.count is not None:
        if mode.count > capacity:
            raise InputError(f'count {mode.count} exceeds eligible-position capacity {capacity}')
        positions = _draw_count_from_runs(r_starts, r_counts, r_vals, int(mode.count), rng)
        return positions, np.empty(0, np.int64)
    target = mode.per_mb * (hi - lo + 1) / 1e6
    if not np.isfinite(target) or not 0 < target < capacity:
        raise InputError(f'per_mb target {target} must be strictly between zero and capacity {capacity}')
    threshold = _threshold_compressed(r_vals, r_counts, target, maximum)
    p_run = _run_hit_probs(threshold, r_vals)
    k_run = rng.binomial(r_counts, p_run)
    positions, _ = _sample_from_runs(r_starts, r_counts, k_run, rng)
    return positions[coordinate_order(positions)], np.empty(0, np.int64)


def draw_site_set(extent, chromosome_map, starts_morgans, S, profile, mode, fraction, rng,
                  *, chunk_size=SITE_CHUNK_BP, starts_bp=None):
    """Genealogical race followed by a disjoint profile-only race; return the truth mark.

    Count is the final number of sites. Integer allocation uses the nearest number
    of spurious sites (half rounded up). For the other modes the number added is
    nearest to genealogical_count * fraction / (1 - fraction), also half up.
    A spurious position is an unlisted, unmasked profile-positive bp outside the
    genealogical sites, including when some supplied positions were dropped. It
    does not require a positive tree term. Zero fraction uses exactly the old race.
    """
    if not np.isfinite(fraction) or not 0 <= fraction < 1:
        raise InputError('spurious_fraction must be finite and in [0, 1)')
    if not isinstance(mode, SiteMode):
        mode = SiteMode(**mode)
    spurious_count = 0
    gene_mode = mode
    if fraction and mode.count is not None:
        spurious_count = int(np.floor(mode.count * fraction + 0.5))
        gene_count = mode.count - spurious_count
        gene_mode = SiteMode(count=gene_count) if gene_count else None
    if gene_mode is None:
        genealogical, dropped = np.empty(0, np.int64), np.empty(0, np.int64)
    else:
        genealogical, dropped = draw_sites(
            extent, chromosome_map, starts_morgans, S, profile, gene_mode, rng, chunk_size=chunk_size,
            starts_bp=starts_bp,
        )
    if fraction and mode.count is None:
        spurious_count = int(np.floor(len(genealogical) * fraction / (1 - fraction) + 0.5))
    if not spurious_count:
        return genealogical, np.zeros(len(genealogical), bool), dropped
    excluded = mode.positions if mode.positions is not None else genealogical
    spurious, _ = draw_sites(
        extent, chromosome_map, np.array([0.0]), np.array([1.0]), profile,
        SiteMode(count=spurious_count), rng, chunk_size=chunk_size, exclude_positions=excluded
    )
    from ..core.positions import insertion_indices, merge_unique

    positions = merge_unique(genealogical, spurious)
    mark = np.zeros(len(positions), bool)
    mark[insertion_indices(positions, spurious)] = True
    return positions, mark, dropped
