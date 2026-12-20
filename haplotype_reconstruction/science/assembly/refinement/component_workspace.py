"""Inputs of one component's refinement, built once per level and shared by every fit.

Owns immutable component dimensions and surrogate emissions; storage comes from an explicit factory.
Method: docs/methods/founder_refinement.md#workspace (RC01–RC03).

The prepared panels (alleles and evidence masks), the objective's site mask and the binned surrogate
emissions are fixed across count rounds and fits. The component's float32 neutral evidence
shares the chromosome's array only when its site slice is C-contiguous. An adjacent interior
span across multiple samples requires a contiguous copy, as do nonadjacent prepared sites.
The robust log evidence and the switch costs are not held for the whole component; kernels
read them through windows (window.py, `windows`), resident for a small component and streamed
per consumer for a large one.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
from numba import prange
from numba.typed import List
from numpy.typing import NDArray

from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.panels import PreparedPanel
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.core.kernels import kernel, ro_view
from haplotype_reconstruction.science.shared.emissions import (
    CENTER,
    centred_likelihoods,
    predictive_likelihood,
    robust_log_likelihood,
)

from ..prepared import ASSEMBLY_CODES, assembly_likelihood, scoring_alleles
from ...shared.copying import reset_probability, switch_cost
from ..parameters import path_strength
from .capabilities import EvidenceWindows
from .objective import pair_code7
from .overloads import overloads_for
from .parameters import (
    DEFAULT_GENOTYPE_ERROR,
    DEFAULT_RESET_RATE,
    DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK,
    DEFAULT_SURROGATE_ONE_BIN_MORGANS,
    MAP_PROBABILITY_FLOOR,
    alphabet_row_limit,
)
from .window import (
    _SAMPLE_INFO_WEIGHT_FLOOR,
    _site_info_weight,
    informative_samples,
    map_normalisers,
)

# Relative ULP snap for Morgan threshold / bin-boundary comparisons (exact chromosome-mirror symmetry
# even at 500-1000 cM map coordinates where 1 ULP of cumulative Morgans is ~2e-15 M).
_SURROGATE_SNAP_REL = 1e-11


def surrogate_block_bins(
    positions: NDArray[np.int64] | Sequence[int],
    genetic_map: ChromosomeGeneticMap | None,
    *,
    one_bin_morgans: float = DEFAULT_SURROGATE_ONE_BIN_MORGANS,
    max_bins_per_block: int = DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK,
) -> tuple[NDArray[np.int64], int, NDArray[np.float64]]:
    """Assign each site of one prepared block to a Morgan surrogate sub-bin (H10).

    Returns (site_bins int64[L], bin_count, bin_centers_morgans float64[bin_count]).

    Blocks with ``genetic_map is None``, ``L <= 1``, or map span ``ΔM_b <= one_bin_morgans``
    (with ``_SURROGATE_SNAP_REL = 1e-11`` relative ULP snap for exact chromosome-mirror symmetry),
    including 0 cM coldspots and dense WGS blocks, stay ``m_b = 1`` so the one-bin fast paths
    stay active. Wider blocks split symmetrically into
    ``min(max_bins_per_block, max(1, ceil_snap(ΔM_b / one_bin_morgans)))`` equal-Morgan intervals
    using a dedicated midpoint slot for even ``m_b`` (matching ``join/emissions.py`` so odd-L blocks
    with a site at the exact genetic midpoint remain 100% mirror-symmetric, up to ``m_b + 1`` bins
    when occupied), with empty sub-bins omitted.
    """
    pos = np.asarray(positions, dtype=np.int64).reshape(-1)
    length = len(pos)
    if length == 0:
        return np.empty(0, dtype=np.int64), 0, np.empty(0, dtype=np.float64)
    threshold = float(one_bin_morgans)
    max_bins = max(1, int(max_bins_per_block))
    if not (math.isfinite(threshold) and threshold > 0.0):
        raise ValueError("surrogate_one_bin_morgans must be finite and positive")
    if genetic_map is None:
        return np.zeros(length, dtype=np.int64), 1, np.zeros(1, dtype=np.float64)
    m = np.asarray(genetic_map.cumulative_morgans(pos), dtype=np.float64).reshape(-1)
    if length == 1:
        return np.zeros(1, dtype=np.int64), 1, np.array([float(m[0])], dtype=np.float64)
    span = float(genetic_map.interval_morgans(int(pos[0]), int(pos[-1])))
    if span <= 0.0 or span <= threshold * (1.0 + _SURROGATE_SNAP_REL) or max_bins == 1:
        return np.zeros(length, dtype=np.int64), 1, np.array([0.5 * (float(m[0]) + float(m[-1]))], dtype=np.float64)
    ratio = span / threshold
    snapped = ratio - _SURROGATE_SNAP_REL * max(1.0, ratio)
    m_b = min(max_bins, max(1, int(math.ceil(snapped))))
    if m_b <= 1:
        return np.zeros(length, dtype=np.int64), 1, np.array([0.5 * (float(m[0]) + float(m[-1]))], dtype=np.float64)
    d_left = np.maximum(0.0, np.asarray(genetic_map.interval_morgans(int(pos[0]), pos), dtype=np.float64))
    d_right = np.maximum(0.0, np.asarray(genetic_map.interval_morgans(pos, int(pos[-1])), dtype=np.float64))
    diff = d_left - d_right
    mid_eps = _SURROGATE_SNAP_REL * span
    left = diff < -mid_eps
    right = diff > mid_eps
    mid = ~(left | right)
    raw = np.empty(length, dtype=np.int64)
    even = (m_b % 2) == 0
    half_max = (m_b // 2 - 1) if even else (m_b // 2)
    right_top = m_b if even else (m_b - 1)
    if np.any(left):
        raw[left] = np.minimum(
            half_max,
            np.floor((d_left[left] / span) * m_b + _SURROGATE_SNAP_REL).astype(np.int64),
        )
    if np.any(mid):
        raw[mid] = m_b // 2
    if np.any(right):
        raw[right] = right_top - np.minimum(
            half_max,
            np.floor((d_right[right] / span) * m_b + _SURROGATE_SNAP_REL).astype(np.int64),
        )
    # raw is non-decreasing across sorted block positions (length >= 2).
    breaks = np.flatnonzero(raw[1:] != raw[:-1]) + 1
    n_bins = int(len(breaks)) + 1
    first_idx = np.empty(n_bins, dtype=np.int64)
    first_idx[0] = 0
    first_idx[1:] = breaks
    last_idx = np.empty(n_bins, dtype=np.int64)
    last_idx[:-1] = breaks - 1
    last_idx[-1] = length - 1
    comp = np.repeat(np.arange(n_bins, dtype=np.int64), last_idx - first_idx + 1)
    centers = 0.5 * (m[first_idx] + m[last_idx])
    return np.ascontiguousarray(comp, dtype=np.int64), n_bins, np.ascontiguousarray(centers, dtype=np.float64)


def morgan_surrogate_bins(
    panels: Sequence[PreparedPanel],
    genetic_map: ChromosomeGeneticMap | None,
    *,
    one_bin_morgans: float = DEFAULT_SURROGATE_ONE_BIN_MORGANS,
    max_bins_per_block: int = DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK,
) -> tuple[list[NDArray[np.int64]], NDArray[np.int64], NDArray[np.float64]]:
    """Compute per-block Morgan surrogate bin assignments, bin counts, and bin Morgan centres."""
    site_bins: list[NDArray[np.int64]] = []
    bin_counts: list[int] = []
    center_parts: list[NDArray[np.float64]] = []
    for panel in panels:
        sb, count, centers = surrogate_block_bins(
            panel.positions,
            genetic_map,
            one_bin_morgans=one_bin_morgans,
            max_bins_per_block=max_bins_per_block,
        )
        site_bins.append(sb)
        bin_counts.append(count)
        center_parts.append(centers)
    all_centers = np.concatenate(center_parts) if center_parts else np.empty(0, dtype=np.float64)
    return site_bins, np.asarray(bin_counts, dtype=np.int64), np.ascontiguousarray(all_centers, dtype=np.float64)


@kernel(overloads=(), cache=True, nogil=True)
def _be_write_site_codes(local, site, r, is_full, codes, c_pos):
    """Write packed upper-triangle pair codes for one kept ``site`` starting at ``codes[c_pos]``."""
    pos = c_pos
    if is_full:
        for second in range(r):
            a2 = local[second, site]
            for first in range(second + 1):
                codes[pos] = local[first, site] + a2
                pos += 1
    else:
        for second in range(r):
            a2 = local[second, site]
            for first in range(second + 1):
                codes[pos] = pair_code7(local[first, site], a2)
                pos += 1


@kernel(overloads=(), cache=True, nogil=True)
def _be_accum_sample(evidence, sample, off, kept_sites, kept_bins, k0, k1, codes, c_base, n_pairs, is_full, out):
    """Accumulate binned surrogate emissions for one ``(block, sample)`` over ``kept_sites[k0:k1]``."""
    logs = np.empty(ASSEMBLY_CODES, np.float64)
    for ki in range(k0, k1):
        site = kept_sites[ki]
        index = off + site
        informative, p0, p1, p2 = centred_likelihoods(
            evidence[sample, index, 0], evidence[sample, index, 1], evidence[sample, index, 2]
        )
        if not informative:
            continue
        w = _site_info_weight(p0, p1, p2)
        if w < _SAMPLE_INFO_WEIGHT_FLOOR:
            continue
        if is_full:
            logs[0] = w * (robust_log_likelihood(p0) - CENTER)
            logs[1] = w * (robust_log_likelihood(p1) - CENTER)
            logs[2] = w * (robust_log_likelihood(p2) - CENTER)
        else:
            for code in range(7):
                logs[code] = w * (robust_log_likelihood(predictive_likelihood(p0, p1, p2, code)) - CENTER)
        bin_index = kept_bins[ki]
        row_base = c_base + (ki - k0) * n_pairs
        extended = False
        for p in range(n_pairs):
            code = codes[row_base + p]
            if code >= 7 and not extended:
                for c in range(7, ASSEMBLY_CODES):
                    logs[c] = w * (robust_log_likelihood(assembly_likelihood(p0, p1, p2, c)) - CENTER)
                extended = True
            out[sample, p, bin_index] += logs[code]


@kernel(overloads=(), cache=True, nogil=True)
def _be_batch_block(bi, b_start, leaves, keeps, site_bins, full, kept_off, code_off, kept_sites, kept_bins, codes):
    """Collect kept sites, bins and packed pair codes for batch entry ``bi``."""
    block = b_start + bi
    local = leaves[block]
    kept = keeps[block]
    sb = site_bins[block]
    is_full = full[block]
    r = len(local)
    n_pairs = r * (r + 1) // 2
    k_pos = kept_off[bi]
    c_pos = code_off[bi]
    for site in range(local.shape[1]):
        if not kept[site]:
            continue
        kept_sites[k_pos] = site
        kept_bins[k_pos] = sb[site]
        k_pos += 1
        _be_write_site_codes(local, np.int64(site), r, is_full, codes, c_pos)
        c_pos += n_pairs


@kernel(overloads=(), cache=True, nogil=True)
def _be_batch_task(
    task, samples, b_start, evidence, offsets, kept_off, code_off, pairs_arr, full, kept_sites, kept_bins, codes, outputs
):
    """Accumulate one flattened ``(bi, sample)`` task of a batched ``binned_emissions`` sweep."""
    bi = task // samples
    sample = task % samples
    k0 = kept_off[bi]
    k1 = kept_off[bi + 1]
    if k0 == k1:
        return
    block = b_start + bi
    _be_accum_sample(
        evidence,
        sample,
        offsets[block],
        kept_sites,
        kept_bins,
        k0,
        k1,
        codes,
        code_off[bi],
        pairs_arr[bi],
        full[block],
        outputs[block],
    )


@kernel(overloads=overloads_for(__name__, "binned_emissions"), cache=True, parallel=True, nogil=True)
def binned_emissions(evidence, offsets, leaves, keeps, full, site_bins, outputs):
    """Binned surrogate emissions of every block and pair of its local rows, into the zeroed
    outputs[b] float64 (S, R_b(R_b + 1)/2, bins_b) (symmetric in the two rows).

    The model of the join's binned scorer: per kept site with informative evidence the robust
    emission max(log(0.99 P + 0.01/3), -2) - log(1/3), P the pair's genotype likelihood (hard
    dosage when every row of the block is called at its kept sites, else the predictive pair codes
    with unknown alleles marginalised using the same latent identities as the exact score), summed
    into each site's Morgan surrogate sub-bin ``site_bins[block][site]``.

    Per-block kept site indices, bins, and site-major pair codes are hoisted once per block before
    the sample loop in memory-bounded batches (<= 16 MiB), accumulating sequentially in packed
    emission-pair order (``second * (second + 1) // 2 + first == pair_index(first, second)``)."""
    n_blocks = len(leaves)
    samples = len(evidence)
    if n_blocks == 0 or samples == 0:
        return
    max_code_bytes = 16 << 20
    b_start = 0
    while b_start < n_blocks:
        b_stop = b_start
        batch_kept = 0
        batch_codes = 0
        while b_stop < n_blocks:
            kept = keeps[b_stop]
            cnt = 0
            for site in range(len(kept)):
                if kept[site]:
                    cnt += 1
            r = len(leaves[b_stop])
            n_pairs = r * (r + 1) // 2
            add_codes = cnt * n_pairs
            if b_stop > b_start and batch_codes + add_codes > max_code_bytes:
                break
            batch_kept += cnt
            batch_codes += add_codes
            b_stop += 1
        nb = b_stop - b_start
        if nb == 1 and batch_codes > max_code_bytes and batch_kept > 0:
            # Tile a single oversized block's kept sites so `codes` stays <= max_code_bytes (exact left-to-right order).
            block = b_start
            local = leaves[block]
            kept = keeps[block]
            sb = site_bins[block]
            is_full = full[block]
            r = len(local)
            n_pairs = r * (r + 1) // 2
            off = offsets[block]
            out = outputs[block]
            tile_sites = max(1, max_code_bytes // max(1, n_pairs))
            if tile_sites > batch_kept:
                tile_sites = batch_kept
            all_kept_sites = np.empty(batch_kept, np.int64)
            all_kept_bins = np.empty(batch_kept, np.int64)
            k_pos = 0
            for site in range(local.shape[1]):
                if kept[site]:
                    all_kept_sites[k_pos] = site
                    all_kept_bins[k_pos] = sb[site]
                    k_pos += 1
            codes = np.empty(tile_sites * n_pairs, np.int8)
            for t0 in range(0, batch_kept, tile_sites):
                t1 = t0 + tile_sites if t0 + tile_sites < batch_kept else batch_kept
                t_len = t1 - t0
                t0_i = np.int64(t0)
                t1_i = np.int64(t1)
                for ki in prange(t_len):
                    ki_i = np.int64(ki)
                    _be_write_site_codes(local, all_kept_sites[t0_i + ki_i], r, is_full, codes, ki_i * n_pairs)
                for sample in prange(samples):
                    _be_accum_sample(
                        evidence,
                        np.int64(sample),
                        off,
                        all_kept_sites,
                        all_kept_bins,
                        t0_i,
                        t1_i,
                        codes,
                        np.int64(0),
                        n_pairs,
                        is_full,
                        out,
                    )
            b_start = b_stop
            continue
        kept_off = np.empty(nb + 1, np.int64)
        code_off = np.empty(nb + 1, np.int64)
        pairs_arr = np.empty(nb, np.int64)
        kept_off[0] = 0
        code_off[0] = 0
        for bi in range(nb):
            block = b_start + bi
            kept = keeps[block]
            cnt = 0
            for site in range(len(kept)):
                if kept[site]:
                    cnt += 1
            r = len(leaves[block])
            n_pairs = r * (r + 1) // 2
            pairs_arr[bi] = n_pairs
            kept_off[bi + 1] = kept_off[bi] + cnt
            code_off[bi + 1] = code_off[bi] + cnt * n_pairs
        kept_sites = np.empty(batch_kept, np.int64)
        kept_bins = np.empty(batch_kept, np.int64)
        codes = np.empty(batch_codes, np.int8)
        b_start_i = np.int64(b_start)
        samples_i = np.int64(samples)
        for bi in prange(nb):
            _be_batch_block(
                np.int64(bi), b_start_i, leaves, keeps, site_bins, full, kept_off, code_off, kept_sites, kept_bins, codes
            )
        for task in prange(nb * samples):
            _be_batch_task(
                np.int64(task),
                samples_i,
                b_start_i,
                evidence,
                offsets,
                kept_off,
                code_off,
                pairs_arr,
                full,
                kept_sites,
                kept_bins,
                codes,
                outputs,
            )
        b_start = b_stop


_binned_emissions_kernel = binned_emissions


@kernel(
    overloads="f32[3]:ro, i64[1]:ro, list(b[1]), list(i64[1]), i64[1], i64[2]",
    cache=True,
    parallel=True,
    nogil=True,
)
def binned_informative_counts(evidence, offsets, keeps, site_bins, bin_offsets, out):
    """Exact count of informative kept sites per (sample, surrogate_bin) into zeroed ``out`` (int64 (S, total_bins))."""
    n_blocks = len(keeps)
    samples = len(evidence)
    if n_blocks == 0 or samples == 0:
        return
    for s in prange(samples):
        for b in range(n_blocks):
            off = offsets[b]
            kept = keeps[b]
            sb = site_bins[b]
            b_off = bin_offsets[b]
            for site in range(len(kept)):
                if not kept[site]:
                    continue
                index = off + site
                if _site_info_weight(
                    evidence[s, index, 0], evidence[s, index, 1], evidence[s, index, 2]
                ) >= _SAMPLE_INFO_WEIGHT_FLOOR:
                    out[s, b_off + sb[site]] += 1


def binned_emissions(evidence, offsets, leaves, keeps, full, site_bins, outputs):
    """Python boundary normalising ``evidence`` and ``offsets`` to zero-copy read-only views."""
    return _binned_emissions_kernel(ro_view(evidence), ro_view(offsets), leaves, keeps, full, site_bins, outputs)


binned_emissions.__doc__ = _binned_emissions_kernel.__doc__
binned_emissions.kernel_declaration = _binned_emissions_kernel.kernel_declaration  # type: ignore[attr-defined]
binned_emissions.overloads = _binned_emissions_kernel.overloads  # type: ignore[attr-defined]


# ------------------------------------------------------------------ map-derived switch costs
def map_hazards(positions, genetic_map, reset_rate, probability_floor):
    """float64 (L,) -log(no reset) of every physical edge (site j - 1 to j; edge 0 has none):
    reset_rate x Morgans, at least -log(1 - probability_floor) (equal map positions included)."""
    positions = np.asarray(positions, np.int64)
    result = np.zeros(len(positions), np.float64)
    if len(positions) > 1:
        distance = np.asarray(genetic_map.interval_morgans(positions[:-1], positions[1:]), np.float64)
        result[1:] = np.maximum(float(reset_rate) * distance, -math.log1p(-float(probability_floor)))
    return result


# The stage consumes dimension working-set models from costs.py.


def frozen(array, dtype):
    """``array`` as one C-contiguous, read-only ndarray of ``dtype``: a read-only view when it already is contiguous
    (the caller's array keeps its own flags), else a copy. Refinement's shared inputs take this one representation,
    the argument type the warm-up compiles: a strided or writable variant is a kernel type of its own, which every
    worker would compile on first use."""
    part = np.ascontiguousarray(array, dtype).view()
    part.flags.writeable = False
    return part


# An uncalled allele is coded -2 - row in int16 (objective.pair_code7), so a block's prepared rows, exchange rows
# included, are bounded by the code's range. Refinement further requires R_b = O(K) (check_alphabet_bound).
LEAF_ROW_CAPACITY = 32766


def check_alphabet_bound(rows: int, founders: int, *, context: str = "refinement") -> None:
    """Enforce ``rows <= min(LEAF_ROW_CAPACITY, alphabet_row_limit(founders))`` so R stays O(K)."""
    limit = min(LEAF_ROW_CAPACITY, alphabet_row_limit(founders))
    if int(rows) > limit:
        raise InputError(f"{context} alphabet size {int(rows)} exceeds O(K) bound {limit} for K={int(founders)}")


def coded_leaf(panel, identity=None):
    """int16 (R, L): a prepared panel's coded calls: the called allele, or -2 - i where uncalled, i the local row
    whose unknown allele the cell is.

    identity: None (every row its own) or int (R, L), the latent identities of a block with exchange rows
    (science.assembly.exchange): a diplotype row shares its source's owners outside the edited range, and a
    splice shares its source's or donor's owners wherever it copies that row. Two homologues with the same owner
    share one latent allele (pair code 6)."""
    if panel.rows > LEAF_ROW_CAPACITY:
        raise ValueError("a block's prepared rows exceed the int16 code of uncalled alleles")
    owner = np.arange(panel.rows, dtype=np.int16)[:, None] if identity is None else np.asarray(identity, np.int16)
    return np.ascontiguousarray(np.where(panel.inference >= 0, panel.inference, -2 - owner), np.int16)


def scoring_leaf(panel, identity=None):
    """Encode a graded allele and its latent source together.

    Codes below 2 keep their original meanings. The six intermediate
    probabilities use 2 + 6 * owner + grade. At K=30, the refinement
    alphabet has at most 480 owners and fits comfortably in int16.
    """
    values = scoring_alleles(panel)
    if not np.any(values > 1) and np.array_equal(values, panel.inference):
        return coded_leaf(panel, identity)
    owner = np.arange(panel.rows, dtype=np.int32)[:, None] if identity is None else np.asarray(identity, np.int32)
    result = np.where(values < 0, -2 - owner, np.where(values > 1, values + 6 * owner, values))
    if result.max(initial=0) > np.iinfo(np.int16).max or result.min(initial=0) < np.iinfo(np.int16).min:
        raise ValueError("graded prepared row exceeds int16 storage")
    return np.ascontiguousarray(result, np.int16)


def component_evidence(evidence, panels):
    """Frozen float32[S,L_c,3] evidence: a view when the component's site slice is C-contiguous,
    otherwise a contiguous copy, including adjacent interior spans across multiple samples."""
    starts = np.asarray([panel.site_start for panel in panels], np.int64)
    lengths = np.asarray([panel.sites for panel in panels], np.int64)
    if np.all(starts[1:] == starts[:-1] + lengths[:-1]):
        return frozen(evidence[:, starts[0] : starts[-1] + lengths[-1]], np.float32)
    sites = np.concatenate([np.arange(start, start + n) for start, n in zip(starts, lengths, strict=True)])
    return frozen(evidence[:, sites], np.float32)


class ComponentWorkspace:
    """One component's fixed inputs.

    panels: the prepared panels of the component's blocks (model.components.PreparedPanel).
    evidence: float32 (S, L_c, 3) component evidence (component_evidence), frozen (C-contiguous, read-only).
    leaves: typed List of the blocks' coded calls int16 (R_b, L_b): binary alleles, graded
        owner codes and -2 - local row where uncalled (objective.pair_code7). offsets: int64 (B + 1)
        block site offsets, frozen. kept: bool (L_c), frozen, the objective's sites: kept sites with at least one
        called local row (candidate-independent). partial: bool (L_c), frozen, kept sites where a local row is
        uncalled (the only sites where pair codes 3-6 occur). windows: stages.assembly.storage.Windows over them, the
        base and graded predictive log evidence and the switch costs (resident or streamed).
    count_samples: int64 evidence rows of the informative samples (informative_samples), the
        samples the count rule reads (its S); None when every sample is
        informative (or, degenerate, none is: every score is then 0 and every row is kept).
    site_bins: per-block int64 (L_b,) Morgan surrogate sub-bin indices 0..m_b - 1 (morgan_surrogate_bins).
    bin_counts: int64 (B,) surrogate bin count m_b per prepared block.
    bin_centers_morgans: float64 (sum_b m_b,) endpoint-midpoint Morgan centre of every surrogate bin.
    bin_size: summary effective sites per surrogate bin, ceil(L_c / sum_b m_b) (at least 1).
    emissions: per block float64 (S, R_b(R_b + 1)/2, bins_b) binned surrogate emissions.
    penalty: the binned surrogate's uniform cost of a diplotype state change (nats): path strength x the copying
        process's cost of a change across the median Morgan gap between adjacent surrogate bins.
    hazards: float64 (L_c,) physical-edge reset hazards of the genetic map (map_hazards); the windows
        and normalisers(K) derive the objective's switch costs and normalisers from them.
    """

    def __init__(
        self,
        panels: Sequence[PreparedPanel],
        evidence: NDArray[np.float32],
        *,
        surrogate_one_bin_morgans: float = DEFAULT_SURROGATE_ONE_BIN_MORGANS,
        surrogate_max_bins_per_block: int = DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK,
        genetic_map: ChromosomeGeneticMap | None = None,
        genotype_error: float = DEFAULT_GENOTYPE_ERROR,
        reset_rate: float = DEFAULT_RESET_RATE,
        map_probability_floor: float = MAP_PROBABILITY_FLOOR,
        windows_factory: Callable[
            [NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], NDArray[np.float64]], EvidenceWindows
        ]
        | None = None,
        message_step: int | None = None,
        latent: Sequence[NDArray[np.int16] | None] | None = None,
        search_alleles_reversed: bool = False,
        corrected: bool = False,
    ) -> None:
        if genetic_map is None:
            raise ValueError("founder refinement needs the contig's genetic map (map-derived switch costs)")
        if genotype_error != DEFAULT_GENOTYPE_ERROR:
            raise ValueError("the robust emission's genotype error is fixed at 0.01")
        self.panels = tuple(panels)
        self.search_alleles_reversed = search_alleles_reversed
        # One frozen representation before the first consumer (setup kernels, windows, normalisers), whatever the
        # caller passed (a direct replay's own array): a no-copy view of the stage's component_evidence.
        evidence = frozen(evidence, np.float32)
        self.evidence = evidence
        # Coded leaves: the called allele or -2 - local row where uncalled (objective.pair_code7); latent: the
        # latent identities of blocks that hold exchange rows (coded_leaf), None elsewhere.
        self.leaves = List(
            [scoring_leaf(panel, None if latent is None else latent[block]) for block, panel in enumerate(self.panels)]
        )
        # The founder gate examines a binary mutation of a structural row.
        # Keep its latent identities separately from the scoring alphabet.
        self.gate_leaves = [
            coded_leaf(panel, None if latent is None else latent[b]) if np.any(self.leaves[b] > 1)
            else self.leaves[b] for b, panel in enumerate(self.panels)
        ]
        self.offsets = frozen(np.asarray([0, *np.cumsum([panel.sites for panel in self.panels])], np.int64), np.int64)
        self.samples = int(evidence.shape[0])
        site_bins, bin_counts, bin_centers = morgan_surrogate_bins(
            self.panels,
            genetic_map,
            one_bin_morgans=surrogate_one_bin_morgans,
            max_bins_per_block=surrogate_max_bins_per_block,
        )
        self.site_bins = tuple(site_bins)
        self.bin_counts = bin_counts
        self.bin_centers_morgans = bin_centers
        self.bin_size = max(1, math.ceil(int(self.offsets[-1]) / max(1, int(bin_counts.sum()))))
        # The objective's sites are the kept sites with at least one called
        # prepared row (the assembly's usable sites, join/emissions.py; the binned surrogate's mask). A site
        # where every prepared row is uncalled is excluded: there every panel's pairs are unknown-allele codes and
        # the site would only weigh same-row against different-row pairs through the uniform allele prior.
        self.kept = frozen(
            np.concatenate(
                [np.asarray(panel.kept, np.bool_) & np.any(self.leaves[b] >= 0, axis=0) for b, panel in enumerate(self.panels)]
            ),
            np.bool_,
        )
        self.partial = frozen(
            self.kept & np.concatenate([np.any((leaf < 0) | (leaf > 1), axis=0) for leaf in self.leaves]),
            np.bool_,
        )
        informative = informative_samples(evidence, self.kept)
        self.count_samples = None if informative.all() or not informative.any() else np.flatnonzero(informative)
        self.bin_informative_counts: NDArray[np.int64] = np.zeros(
            (self.samples, int(bin_counts.sum())), dtype=np.int64
        )
        self.emissions = self._binned_emissions()
        positions = np.concatenate([np.asarray(panel.positions, np.int64) for panel in self.panels])
        self.hazards = frozen(map_hazards(positions, genetic_map, reset_rate, map_probability_floor), np.float64)
        # The binned surrogate's uniform cost of a diplotype state change: the copying process's cost of a change
        # across this component's typical Morgan gap between adjacent surrogate bins, at assembly's path strength
        # (parameters.path_strength: the cost alone where ``evidence`` carries the read-sharing correction,
        # ``corrected``, else the shared path divisor; docs/methods/genetic_map.md#cp01).
        # It ranks offers only; acceptance uses the per-homologue costs of the map hazards.
        if len(self.bin_centers_morgans) >= 2:
            med_gap = float(np.median(np.maximum(0.0, np.diff(self.bin_centers_morgans))))
        elif len(self.panels) > 0 and len(self.panels[0].positions) > 0 and len(self.panels[-1].positions) > 0:
            med_gap = float(
                genetic_map.interval_morgans(int(self.panels[0].positions[0]), int(self.panels[-1].positions[-1]))
            )
        else:
            med_gap = 0.0
        k_max = max(int(panel.rows) for panel in self.panels)
        self.penalty = path_strength(corrected) * switch_cost(reset_probability(med_gap, reset_rate), k_max)
        self.genetic_map = genetic_map
        self.reset_rate = float(reset_rate)
        self.map_probability_floor = float(map_probability_floor)
        # The stage supplies this factory on every supported construction path.
        self.windows = cast(
            Callable[[NDArray[np.float32], NDArray[np.bool_], NDArray[np.bool_], NDArray[np.float64]], EvidenceWindows],
            windows_factory,
        )(evidence, self.kept, self.partial, self.hazards)
        graded = np.concatenate([np.any(leaf > 1, axis=0) for leaf in self.leaves])
        if graded.any():
            self.windows.set_graded_sites(graded)
        self.message_step = message_step
        self._normalisers: dict[int, NDArray[np.float64]] = {}
        self._cost_lock = threading.Lock()

    def normalisers(self, founders):
        """float64 (S,) per-sample normalisers of K = founders (window.map_normalisers), cached."""
        key = int(founders)
        with self._cost_lock:
            found = self._normalisers.get(key)
        if found is None:
            found = map_normalisers(self.evidence, self.kept, self.hazards, float(founders))
            with self._cost_lock:
                found = self._normalisers.setdefault(key, found)
        return found

    @property
    def blocks(self):
        return len(self.panels)

    @property
    def count_sample_count(self) -> int:
        """S of the count rule: the informative samples (every sample when count_samples is None)."""
        return self.samples if self.count_samples is None else len(self.count_samples)

    def _binned_emissions(self):
        keeps, outputs, site_bins_list, full = List(), List(), List(), []
        for panel, sb, m_b in zip(self.panels, self.site_bins, self.bin_counts.tolist(), strict=True):
            kept = np.asarray(panel.kept, np.bool_)
            leaf = self.leaves[len(full)]
            called = leaf >= 0
            full.append(bool(np.all((called & (leaf <= 1))[:, kept])))
            keeps.append(np.ascontiguousarray(kept & np.any(called, axis=0)))
            sb_arr = (
                np.array(sb, dtype=np.int64, order="C", copy=True)
                if not sb.flags.writeable
                else np.ascontiguousarray(sb, np.int64)
            )
            site_bins_list.append(sb_arr)
            outputs.append(np.zeros((self.samples, panel.rows * (panel.rows + 1) // 2, int(m_b)), np.float64))
        binned_emissions(
            self.evidence, self.offsets, self.leaves, keeps, np.asarray(full, np.bool_), site_bins_list, outputs
        )
        bin_offsets = np.ascontiguousarray(np.r_[0, np.cumsum(self.bin_counts)], dtype=np.int64)
        binned_informative_counts(
            self.evidence, self.offsets, keeps, site_bins_list, bin_offsets, self.bin_informative_counts
        )
        return list(outputs)


__all__ = [
    "LEAF_ROW_CAPACITY",
    "check_alphabet_bound",
    "binned_emissions",
    "binned_informative_counts",
    "coded_leaf",
    "scoring_leaf",
    "map_hazards",
    "morgan_surrogate_bins",
    "surrogate_block_bins",
    "frozen",
    "component_evidence",
    "ComponentWorkspace",
]
