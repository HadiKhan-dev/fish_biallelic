"""Conditional read-history projection for both painting grids and whole-panel label checks.

One instance serves one immutable component. The pilot moves read-origin and donor distributions between
founder pairs at the initial copying rate. Freeze the resulting conditional increments during both EM fits.
The label-exchange screen still uses independent marker scores. Each checked proposal has its own pilot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core.digest import array_digest
from . import emissions
from .parameters import MASS_BOUNDS
from .pilot import coherent_likelihood, history_bytes
from .read_inputs import ReadEmissionBuilder, _gather_site_inputs
from .transitions import destination_law, edge_morgans, reset_probabilities


def cache_row_bytes(n_sites: int, n_labels: int, n_bins: int) -> int:
    """Bytes per sample for exact float64 symmetric-packed untempered scores, two masks and the window design.

    Diploid pair emissions are symmetric in ``(a, b)``, so storing only the ``L * (L + 1) // 2`` upper triangle
    preserves exact float64 values while nearly halving pilot cache memory (F211).
    """
    n_pairs = n_labels * (n_labels + 1) // 2
    return 8 * ((n_pairs + 2) * n_bins + 1) + 2 * n_sites + 512


_SYM_INDEX_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _sym_pair_indices(n_labels: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached ``(upper_flat, expand_flat)`` mapping between ``L*L`` ordered pairs and ``L*(L+1)//2`` packed pairs."""
    hit = _SYM_INDEX_CACHE.get(n_labels)
    if hit is not None:
        return hit
    left, right = np.triu_indices(n_labels)
    upper_flat = np.ascontiguousarray(left * n_labels + right, dtype=np.int64)
    expand = np.empty((n_labels, n_labels), dtype=np.int64)
    expand[left, right] = expand[right, left] = np.arange(len(left), dtype=np.int64)
    expand_flat = np.ascontiguousarray(expand.ravel(), dtype=np.int64)
    upper_flat.setflags(write=False)
    expand_flat.setflags(write=False)
    pair = (upper_flat, expand_flat)
    _SYM_INDEX_CACHE[n_labels] = pair
    return pair


@dataclass(frozen=True, slots=True)
class _Scores:
    """Contiguous rows sharing a single panel, marker selection and bin geometry."""

    start: int
    raw: np.ndarray
    flags: np.ndarray
    informative: np.ndarray
    design: emissions.WindowDesign

    def prefix(self, count: int) -> _Scores:
        if count == len(self.raw):
            return self
        # Do not keep an entire batch alive when the lease admits only its first rows.
        d = self.design
        return _Scores(
            self.start, self.raw[:count].copy(), self.flags[:count].copy(), self.informative[:count].copy(),
            emissions.WindowDesign(d.size[:count].copy(), d.effective[:count].copy(), d.weight[:count].copy()),
        )


class ProjectedBuilder:
    """Build untempered pair likelihoods once and apply either strength to the same increments.

    Caches refer only to this component's immutable input data. A resident evidence tile and its source have
    the same key through their original contig columns. Each panel maps original sample indices to
    contiguous runs of scores. Changing the CPU grant only changes how these rows are requested.
    Changing the grid or founder mapping requires fresh histories. A zero lease disables retention.
    """

    def __init__(self, reads: ReadEmissionBuilder, genetic_map, copy_mass: float, path_correlation: float,
                 *, fixed_panel: bool = False):
        self.reads = reads
        self.genetic_map = genetic_map
        self.mass = float(np.clip(copy_mass, *MASS_BOUNDS))
        self.path_correlation = path_correlation
        self.reads.enable_depth_cache()
        self.fixed_panel = fixed_panel
        self.parts_limit = reads.cache_bytes
        self.packed_budget = 0
        self.cache_bytes = 0
        self.used_bytes = 0
        self.amplitude_cache_bytes = 0
        self._cache: dict[tuple, dict[int, _Scores]] = {}
        self._last_design: tuple[int, int, tuple[str, ...], emissions.WindowDesign] | None = None

    def clear(self):
        """Release trial scores before a newly accepted panel is fitted."""
        self._cache.clear()
        self._last_design = None
        self.used_bytes = 0

    def batch_design(
        self, start: int, stop: int, contig, bin_starts, bin_stops, window_index, informative
    ) -> emissions.WindowDesign | None:
        """Return the WindowDesign just computed for contiguous batch ``[start, stop)`` when axes match (P8-04)."""
        hit = self._last_design
        if hit is None or hit[0] != int(start) or hit[1] != int(stop):
            return None
        sig = (
            array_digest(np.asarray(contig, dtype=np.int64)),
            array_digest(np.asarray(bin_starts, dtype=np.int64)),
            array_digest(np.asarray(bin_stops, dtype=np.int64)),
            array_digest(np.asarray(window_index, dtype=np.int64)),
            array_digest(np.asarray(informative, dtype=np.bool_)),
        )
        return hit[3] if hit[2] == sig else None

    def sample_bytes(self, sites, n_labels: int, n_bins: int, strengths: int, *, search: bool = True) -> int:
        """Conservative per-sample workspace, including a library scatter and transient ordered-pair expansion."""
        if not len(sites):
            return 1
        n = len(sites)
        c = 2 * self.reads.minor + 3
        offsets = self.reads._max_offsets
        span = int(sites[-1]) - int(sites[0]) + 1
        parts = n * (c * c + 5 * c + 1)
        depth = span * (4 + 5 * offsets + c * c) + offsets * offsets
        # Own and augmented chains, per-site likelihoods, conditional factors and compressed unobserved runs.
        width = c + 1
        tape = n * (width * width + width + 4 * c + 35)  # includes sparse donor ratios and site slots
        runs = min(n, (n + n_bins) // 2) * (width * width + 3 + 2 * c * c + c) + 2 * (n + n_bins)
        pairs = n_labels * (n_labels + 1) // 2
        history = history_bytes(n_labels, c) // 8
        scalar = n_labels * n_labels * n_bins
        # Include masks, design vectors, path and strength-specific arrays, plus one transient EM amplitude batch.
        build = 2 * parts + max(depth, tape + runs + history + pairs * n_bins)
        return 8 * (build + 2 * n + (3 + strengths) * scalar + 12 * n_bins) + 16

    def __call__(self, likelihoods, observed, sites, samples, alt_probability, background_frequency,
                 bin_starts, bin_stops, config, *, robustness_epsilon, site_correlation, parts=None, columns=None,
                 window_index=None, path_only=False):
        windows = np.arange(len(bin_starts), dtype=np.int64) if window_index is None else window_index
        reads = self.reads

        def base(selection, correlation):
            return reads.base(
                likelihoods, observed, sites, selection, alt_probability, background_frequency,
                bin_starts, bin_stops, config, robustness_epsilon=robustness_epsilon,
                site_correlation=correlation, parts=parts, window_index=windows,
                **({} if columns is None else {"columns": columns}),
            )

        if parts is not None or not len(sites):
            return base(samples, site_correlation)
        contig = emissions.contig_columns(np.asarray(sites, dtype=np.int64), columns)
        first, stop, step = samples.indices(reads.counts.shape[0])

        n_labels = len(alt_probability) + 1
        upper_flat, expand_flat = _sym_pair_indices(n_labels)

        def build(start, end):
            positions = reads.positions[contig]
            rows = np.arange(start, end, step, dtype=np.int64)
            selection = slice(start, end) if step == 1 else samples
            raw, flags, informative = base(selection, 0.0)
            design = emissions.window_design(positions, informative, bin_starts, bin_stops, windows, reads._sample_carry_bp(rows))
            if not reads._unit_batch(rows, contig):
                gl, seen, miss, factor, override, alt, donor = _gather_site_inputs(
                    likelihoods, observed, sites, selection, flags, alt_probability, background_frequency,
                )
                tape, initial, _ = reads._build_coherent_tape(
                    rows, contig, gl, seen, alt, robustness_epsilon, bin_starts, bin_stops,
                    miss=miss, homozygote_factor=factor, is_override=override, donor=donor,
                )
                starts_i = np.asarray(bin_starts, dtype=np.int64)
                stops_i = np.asarray(bin_stops, dtype=np.int64)
                pos_f = positions.astype(np.float64)
                csum = np.zeros(len(pos_f) + 1, dtype=np.float64)
                np.cumsum(pos_f, out=csum[1:])
                lengths = stops_i - starts_i
                nonempty = lengths > 0
                centers = np.empty(len(starts_i), dtype=np.float64)
                if np.any(nonempty):
                    centers[nonempty] = (csum[stops_i[nonempty]] - csum[starts_i[nonempty]]) / lengths[nonempty]
                if not np.all(nonempty):
                    centers[~nonempty] = pos_f[np.clip(starts_i[~nonempty], 0, len(pos_f) - 1)]
                resets = reset_probabilities(edge_morgans(centers, self.genetic_map), config.initial_switch_rate)
                prior = destination_law(len(alt), self.mass)
                correction = coherent_likelihood(tape, initial, raw, 1.0 / design.divisor(self.path_correlation), prior, resets)
                packed = np.ascontiguousarray(raw[:, upper_flat, :] + correction, dtype=np.float64)
            else:
                packed = np.ascontiguousarray(raw[:, upper_flat, :], dtype=np.float64)
            return _Scores(start, packed, flags, informative, design)

        def _record_design(design_obj: emissions.WindowDesign, info_arr: np.ndarray) -> None:
            if step == 1 and stop > first:
                sig = (
                    array_digest(np.asarray(contig, dtype=np.int64)),
                    array_digest(np.asarray(bin_starts, dtype=np.int64)),
                    array_digest(np.asarray(bin_stops, dtype=np.int64)),
                    array_digest(np.asarray(windows, dtype=np.int64)),
                    array_digest(np.asarray(info_arr, dtype=np.bool_)),
                )
                self._last_design = (first, stop, sig, design_obj)

        if not self.cache_bytes or step != 1 or stop <= first:
            fresh = build(first, stop)
            _record_design(fresh.design, fresh.informative)
            scaled = fresh.raw / fresh.design.divisor(site_correlation)[:, None, :]
            return np.ascontiguousarray(scaled[:, expand_flat, :]), fresh.flags, fresh.informative

        # Histories depend on the complete panel and the original marker axis. They are independent
        # across samples. Strength changes only the final divisor, including on overlapping requests.
        axes = (contig, alt_probability, background_frequency, bin_starts, bin_stops, windows)
        key = (
            float(robustness_epsilon) + 0.0,
            float(config.emission_log_floor) + 0.0,
            float(config.initial_switch_rate) + 0.0,
            *(array_digest(np.asarray(v)) for v in axes),
        )
        cached = self._cache.get(key)
        # P8-11: one-shot label-continuity trials (path_only=True) reuse hits for the current panel but never
        # populate _cache, preventing rejected trials from consuming cache_bytes or lingering in RAM.
        if path_only and cached is None:
            fresh = build(first, stop)
            scaled = fresh.raw / fresh.design.divisor(site_correlation)[:, None, :]
            return np.ascontiguousarray(scaled[:, expand_flat, :]), fresh.flags, fresh.informative
        if cached is None:
            cached = {}
        row_bytes = cache_row_bytes(len(contig), n_labels, len(bin_starts))
        result = None
        design_size = design_eff = design_wt = None
        start = first
        while start < stop:
            block = cached.get(start)
            if block is None:
                # Never redo a hit between two holes. The expensive work stays sample-parallel
                # over each maximal missing range on the current thread team.
                end = start + 1
                while end < stop and end not in cached:
                    end += 1
                block = build(start, end)
                keep = 0 if path_only else min(end - start, (self.cache_bytes - self.used_bytes) // row_bytes)
                if keep > 0:
                    saved = block.prefix(keep)
                    saved.flags.setflags(write=False)
                    saved.informative.setflags(write=False)
                    cached.update(dict.fromkeys(range(start, start + keep), saved))
                    self._cache[key] = cached
                    self.used_bytes += keep * row_bytes
            else:
                end = min(stop, block.start + len(block.raw))

            take = slice(start - block.start, end - block.start)
            design = block.design
            sub_design = emissions.WindowDesign(design.size[take], design.effective[take], design.weight[take])
            divisor = sub_design.divisor(site_correlation)[:, None, :]
            if start == first and end == stop:
                _record_design(sub_design, block.informative[take])
                scaled = block.raw[take] / divisor
                return np.ascontiguousarray(scaled[:, expand_flat, :]), block.flags[take], block.informative[take]
            if result is None:
                result = np.empty((stop - first, n_labels * n_labels, len(bin_starts)), dtype=np.float64)
                flags = np.empty((stop - first, len(contig)), dtype=np.bool_)
                informative = np.empty_like(flags)
                design_size = np.empty((stop - first, len(bin_starts)), dtype=np.float64)
                design_eff = np.empty((stop - first, len(bin_starts)), dtype=np.float64)
                design_wt = np.empty(stop - first, dtype=np.float64)
            dest = slice(start - first, end - first)
            scaled = block.raw[take] / divisor
            result[dest] = scaled[:, expand_flat, :]
            flags[dest] = block.flags[take]
            informative[dest] = block.informative[take]
            design_size[dest] = sub_design.size
            design_eff[dest] = sub_design.effective
            design_wt[dest] = sub_design.weight
            start = end
        if design_size is not None:
            _record_design(emissions.WindowDesign(design_size, design_eff, design_wt), informative)
        return result, flags, informative
