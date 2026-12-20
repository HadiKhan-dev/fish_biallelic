"""Break-aware batch partition of one hierarchy level.

At every level the current components are cut into batches of at most ``batch_size`` adjacent components,
orientation-symmetrically (:func:`symmetric_ranges`: mirroring the chromosome mirrors the partition).
A batch never crosses a phase break: a boundary between two adjacent components where fewer than
``min_boundary_informative_samples`` samples are informative on both sides (a sample is informative
for a component when its evidence is non-uniform at one of the component's informative linking-proxy
sites), or a boundary that an earlier level already marked. The samples informative in every
component of a batch (the intersection) are the batch's samples: inference spans the whole batch,
so a sample uninformative somewhere would have an arbitrary state there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import numba
import numpy as np
from numba import prange
from numba.typed import List

from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.core.kernels import kernel

from ...shared.parameters import FOUNDER_CALL_PROBABILITY
from ..prepared import scoring_alleles, site_informativity
from ..linker.proxies import DEFAULT_COLDSPOT_CAP, DEFAULT_ENDPOINT_ANCHORS, proxy_from_usable

if TYPE_CHECKING:
    from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap

INSUFFICIENT_JOINT_SAMPLES = "insufficient_joint_informative_samples"
# Continuous per-sample effective information scale (nats) and noise-immune weight floor (D05-02).
_SAMPLE_INFO_SCALE_NATS = 0.5
_SAMPLE_INFO_MIN_NATS = 1e-4
_SAMPLE_INFO_MIN_U = _SAMPLE_INFO_MIN_NATS / _SAMPLE_INFO_SCALE_NATS
_INFO_WEIGHT_FLOOR = _SAMPLE_INFO_MIN_U * _SAMPLE_INFO_MIN_U * (3.0 - 2.0 * _SAMPLE_INFO_MIN_U)


def component_sites(component: FounderComponent, prepared) -> tuple[np.ndarray, np.ndarray]:
    """(contig site index int64[L], usable bool[L]) of a component's sites: usable = a discovery
    site where at least one founder has a pre-fill call."""
    panels = prepared[component.start : component.stop]
    sites = np.concatenate(
        [np.arange(panel.site_start, panel.site_start + panel.sites, dtype=np.int64) for panel in panels]
    )
    usable = np.concatenate(
        [panel.kept & np.any(scoring_alleles(panel)[component.rows[:, b]] >= 0, axis=0) for b, panel in enumerate(panels)]
    )
    return sites, usable


def component_site_weights(
    component: FounderComponent,
    prepared,
    *,
    release_level: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(contig site index int64[L], usable bool[L], site_weights float64[L]) with smooth alt_probability
    informativity weights across ``release_level`` (D05-07), falling back cleanly to ``usable`` on
    placeholder 0.5 alt_probability panels."""
    level = FOUNDER_CALL_PROBABILITY if release_level is None else float(release_level)
    panels = prepared[component.start : component.stop]
    sites_parts = []
    usable_parts = []
    weight_parts = []
    for b, panel in enumerate(panels):
        rows = component.rows[:, b]
        kept = np.asarray(panel.kept, dtype=np.bool_)
        sites_parts.append(np.arange(panel.site_start, panel.site_start + panel.sites, dtype=np.int64))
        hard = kept & np.any(panel.inference[rows] >= 0, axis=0)
        w = hard.astype(np.float64)
        alt = getattr(panel, "alt_probability", None)
        if alt is not None:
            alt_arr = np.asarray(alt, dtype=np.float64)
            if alt_arr.size and np.any(np.abs(alt_arr - 0.5) > 1e-12):
                soft = site_informativity(alt_arr[rows], kept, level)
                w = np.maximum(w, soft)
        usable = kept & np.any(scoring_alleles(panel)[rows] >= 0, axis=0)
        usable_parts.append(usable)
        weight_parts.append(np.where(usable, w, 0.0))
    return np.concatenate(sites_parts), np.concatenate(usable_parts), np.concatenate(weight_parts)


def informative_sites(
    component: FounderComponent,
    prepared,
    max_sites: int,
    usable_mask=None,
    *,
    genetic_map: ChromosomeGeneticMap | None = None,
    endpoint_anchors: int = DEFAULT_ENDPOINT_ANCHORS,
    coldspot_cap: int = DEFAULT_COLDSPOT_CAP,
) -> np.ndarray:
    """Contig site indices (int64, ascending) at which a sample counts as informative for the
    component: its usable linking-proxy sites."""
    sites, usable = component_sites(component, prepared)
    if usable_mask is not None:
        usable &= usable_mask
    positions = None
    if genetic_map is not None:
        panels = prepared[component.start : component.stop]
        positions = np.concatenate([panel.positions for panel in panels])
    proxy = proxy_from_usable(
        usable,
        max_sites,
        positions=positions,
        genetic_map=genetic_map,
        endpoint_anchors=endpoint_anchors,
        coldspot_cap=coldspot_cap,
    )
    return np.ascontiguousarray(sites[proxy[usable[proxy]]])


def _informative_sites_and_weights(
    component: FounderComponent,
    prepared,
    max_sites: int,
    usable_mask=None,
    *,
    release_level: float | None = None,
    genetic_map: ChromosomeGeneticMap | None = None,
    endpoint_anchors: int = DEFAULT_ENDPOINT_ANCHORS,
    coldspot_cap: int = DEFAULT_COLDSPOT_CAP,
) -> tuple[np.ndarray, np.ndarray]:
    """(site indices int64[M], smooth weights float64[M]) over a component's proxy sites (D05-02, D05-07)."""
    sites, usable, weights = component_site_weights(component, prepared, release_level=release_level)
    if usable_mask is not None:
        usable = usable & usable_mask
        weights = np.where(usable_mask, weights, 0.0)
    positions = None
    if genetic_map is not None:
        panels = prepared[component.start : component.stop]
        positions = np.concatenate([panel.positions for panel in panels])
    proxy = proxy_from_usable(
        usable,
        max_sites,
        positions=positions,
        genetic_map=genetic_map,
        endpoint_anchors=endpoint_anchors,
        coldspot_cap=coldspot_cap,
    )
    keep = proxy[usable[proxy]]
    return np.ascontiguousarray(sites[keep], dtype=np.int64), np.ascontiguousarray(weights[keep], dtype=np.float64)


@kernel(overloads="f32[3]:?|f64[3]|f64[3]:ro, list(i64[1])", cache=True, parallel=True, nogil=True)
def _informative_samples(neutral, site_sets):
    """bool[n, N]: sample s is informative for component c when its (neutral) evidence carries
    meaningful genotype log-spread (> _SAMPLE_INFO_MIN_NATS, immune to float32 ULP noise, D05-02)."""
    samples = neutral.shape[0]
    result = np.zeros((len(site_sets), samples), np.bool_)
    for index in prange(len(site_sets)):
        sites = site_sets[np.int64(index)]
        for sample in range(samples):
            info = 0.0
            for site in sites:
                a = np.float64(neutral[sample, site, 0])
                b = np.float64(neutral[sample, site, 1])
                c = np.float64(neutral[sample, site, 2])
                v_max = a if a > b else b
                if c > v_max:
                    v_max = c
                v_min = a if a < b else b
                if c < v_min:
                    v_min = c
                if v_max > 0.0 and v_max > v_min:
                    info += math.log(v_max / (v_min + 1e-12 * v_max))
                    if info >= _SAMPLE_INFO_MIN_NATS:
                        result[index, sample] = True
                        break
    return result


@kernel(overloads="f32[3]:?|f64[3]|f64[3]:ro, list(i64[1]), list(f64[1])", cache=True, parallel=True, nogil=True)
def _sample_information_kernel(neutral, site_sets, weight_sets):
    """float64[n, N]: continuous effective sample weight smoothstep(I_{c,s} / tau) in [0, 1] per
    (component, sample) from weighted genotype-likelihood log-spreads (D05-02, D05-07)."""
    samples = neutral.shape[0]
    result = np.zeros((len(site_sets), samples), np.float64)
    for index in prange(len(site_sets)):
        sites = site_sets[np.int64(index)]
        weights = weight_sets[np.int64(index)]
        n_sites = len(sites)
        for sample in range(samples):
            info = 0.0
            for k in range(n_sites):
                wk = weights[k]
                if not (wk > 0.0):
                    continue
                site = sites[k]
                a = np.float64(neutral[sample, site, 0])
                b = np.float64(neutral[sample, site, 1])
                c = np.float64(neutral[sample, site, 2])
                v_max = a if a > b else b
                if c > v_max:
                    v_max = c
                v_min = a if a < b else b
                if c < v_min:
                    v_min = c
                if v_max > 0.0 and v_max > v_min:
                    info += wk * math.log(v_max / (v_min + 1e-12 * v_max))
                    if info >= _SAMPLE_INFO_SCALE_NATS:
                        info = _SAMPLE_INFO_SCALE_NATS
                        break
            if info > 0.0:
                u = info / _SAMPLE_INFO_SCALE_NATS
                result[index, sample] = 1.0 if u >= 1.0 else u * u * (3.0 - 2.0 * u)
    return result


def informative_weights(
    components,
    prepared,
    neutral: np.ndarray,
    max_sites: int,
    *,
    release_level: float | None = None,
    usable_masks=None,
    genetic_map: ChromosomeGeneticMap | None = None,
    endpoint_anchors: int = DEFAULT_ENDPOINT_ANCHORS,
    coldspot_cap: int = DEFAULT_COLDSPOT_CAP,
) -> np.ndarray:
    """float64[n, N] continuous effective sample informativity weights in [0, 1] per component (D05-02, D05-07)."""
    site_sets = List.empty_list(numba.types.int64[::1])
    weight_sets = List.empty_list(numba.types.float64[::1])
    for index, component in enumerate(components):
        shared = None if usable_masks is None else usable_masks[index]
        s_idx, s_w = _informative_sites_and_weights(
            component,
            prepared,
            max_sites,
            shared,
            release_level=release_level,
            genetic_map=genetic_map,
            endpoint_anchors=endpoint_anchors,
            coldspot_cap=coldspot_cap,
        )
        site_sets.append(s_idx)
        weight_sets.append(s_w)
    return _sample_information_kernel(neutral, site_sets, weight_sets)


def informative_masks(
    components,
    prepared,
    neutral: np.ndarray,
    max_sites: int,
    *,
    usable_masks=None,
    genetic_map: ChromosomeGeneticMap | None = None,
    endpoint_anchors: int = DEFAULT_ENDPOINT_ANCHORS,
    coldspot_cap: int = DEFAULT_COLDSPOT_CAP,
) -> np.ndarray:
    """bool[n, N] informative samples of every component (float32/float64 neutral evidence)."""
    site_sets = List.empty_list(numba.types.int64[::1])
    for index, component in enumerate(components):
        shared = None if usable_masks is None else usable_masks[index]
        site_sets.append(
            informative_sites(
                component,
                prepared,
                max_sites,
                shared,
                genetic_map=genetic_map,
                endpoint_anchors=endpoint_anchors,
                coldspot_cap=coldspot_cap,
            )
        )
    return _informative_samples(neutral, site_sets)


@dataclass(frozen=True)
class LevelPartition:
    """components: the level's input components with every phase break marked (break reasons on
    both sides of a break boundary); ranges: batches as [first, end) component indices; masks:
    bool[n, N] informative samples per component; joint: int64[n - 1] samples informative on both
    sides of each boundary; batch_samples: per batch, its informative samples (the intersection);
    effective_joint: float64[n - 1] continuous effective joint information per boundary (D05-02);
    boundary_confidence: float64[n - 1] graded linkage confidence in [0, 1] per boundary (D05-02)."""

    components: tuple[FounderComponent, ...]
    ranges: tuple[tuple[int, int], ...]
    masks: np.ndarray
    joint: np.ndarray
    batch_samples: tuple[np.ndarray, ...]
    effective_joint: np.ndarray | None = None
    boundary_confidence: np.ndarray | None = None


def symmetric_ranges(breaks, batch_size: int) -> list:
    """Orientation-symmetric batches: the components between phase breaks (breaks[i]: a break after component i)
    form segments; a segment
    of L components is cut into m = ceil(L / batch_size) consecutive batches, one more when L is odd and m even (an
    even number of batches has an even total when sizes mirror), with sizes as equal as possible and the larger ones
    placed in mirrored pairs from both ends (one in the middle when the remainder is odd). An odd unbroken segment of
    length 3 with ``batch_size == 2`` has no reducing palindrome of sizes <= 2 (``[1, 1, 1]`` would deadlock the
    hierarchy) and collapses into one symmetric batch ``[3]``. The size sequence is a
    palindrome, so the partition of the mirrored chromosome is the mirror of this one. Returns [(start, stop)]."""
    batch_size = int(batch_size)
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2")
    n = len(breaks)
    ranges = []
    start = 0
    while start < n:
        end = start + 1
        while end < n and not breaks[end - 1]:
            end += 1
        length = end - start
        count = -(-length // batch_size)
        if length % 2 == 1 and count % 2 == 0:
            count += 1
        if length > 1 and count >= length:
            count = 1
        base, extra = divmod(length, count)
        sizes = [base] * count
        if extra % 2 == 1:
            sizes[count // 2] += 1
            extra -= 1
        for position in range(extra // 2):
            sizes[position] += 1
            sizes[count - 1 - position] += 1
        for size in sizes:
            ranges.append((start, start + size))
            start += size
    return ranges


def partition(
    components,
    prepared,
    neutral,
    *,
    release_level: float | None = None,
    batch_size: int,
    min_informative: int,
    max_sites: int,
    masks=None,
    genetic_map: ChromosomeGeneticMap | None = None,
    endpoint_anchors: int = DEFAULT_ENDPOINT_ANCHORS,
    coldspot_cap: int = DEFAULT_COLDSPOT_CAP,
) -> LevelPartition:
    """Mark phase breaks and cut the components into batches (see the module docstring)."""
    components = list(components)
    if masks is None:
        weights = informative_weights(
            components,
            prepared,
            neutral,
            max_sites,
            release_level=release_level,
            genetic_map=genetic_map,
            endpoint_anchors=endpoint_anchors,
            coldspot_cap=coldspot_cap,
        )
        masks = weights >= _INFO_WEIGHT_FLOOR
    else:
        masks = np.asarray(masks, dtype=np.bool_)
        if neutral is not None and prepared:
            weights = informative_weights(
                components,
                prepared,
                neutral,
                max_sites,
                release_level=release_level,
                genetic_map=genetic_map,
                endpoint_anchors=endpoint_anchors,
                coldspot_cap=coldspot_cap,
            )
            weights = np.where(masks, weights, 0.0)
        else:
            weights = masks.astype(np.float64)
    n_bounds = max(0, len(components) - 1)
    joint: np.ndarray = np.zeros(n_bounds, dtype=np.int64)
    effective_joint: np.ndarray = np.zeros(n_bounds, dtype=np.float64)
    boundary_confidence: np.ndarray = np.ones(n_bounds, dtype=np.float64)
    denom_conf = float(max(1, int(min_informative)))
    for boundary in range(n_bounds):
        left, right = components[boundary], components[boundary + 1]
        joint[boundary] = int(np.sum(masks[boundary] & masks[boundary + 1]))
        eff = float(np.sum(weights[boundary] * weights[boundary + 1]))
        effective_joint[boundary] = eff
        boundary_confidence[boundary] = min(1.0, eff / denom_conf) if min_informative > 0 else 1.0
        # Preserve non-joint explicit break reasons permanently; re-evaluate INSUFFICIENT_JOINT_SAMPLES
        # dynamically at each level so a sparse L1 boundary heals once merged components gain joint coverage (D05-02).
        prev_reason = left.break_after or right.break_before
        reason = None if prev_reason == INSUFFICIENT_JOINT_SAMPLES else prev_reason
        if reason is None and min_informative > 0 and eff < float(min_informative) - 1e-9:
            reason = INSUFFICIENT_JOINT_SAMPLES
        if left.break_after != reason:
            components[boundary] = left = replace(left, break_after=reason)
        if right.break_before != reason:
            components[boundary + 1] = replace(right, break_before=reason)
    batch_size = int(batch_size)
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2")
    breaks = [component.break_after is not None for component in components]
    n = len(components)
    ranges: list[tuple[int, int]] = []
    batch_samples_list: list[np.ndarray] = []
    # NumPy 2.5's reduce stubs omit the plain allocating overload (np.ufunc: same object, generic type).
    and_reduce = cast(np.ufunc, np.logical_and).reduce
    seg_start = 0
    while seg_start < n:
        seg_end = seg_start + 1
        while seg_end < n and not breaks[seg_end - 1]:
            seg_end += 1
        seg_len = seg_end - seg_start
        if seg_len == 1:
            ranges.append((seg_start, seg_end))
            batch_samples_list.append(np.flatnonzero(masks[seg_start]).astype(np.int64))
        else:
            seg_breaks = [False] * seg_len
            min_batch = max(1, int(min_informative))
            chosen_ranges: list[tuple[int, int]] | None = None
            chosen_samples: list[np.ndarray] | None = None
            nominal_ranges: list[tuple[int, int]] | None = None
            nominal_samples: list[np.ndarray] | None = None
            for bs in range(min(batch_size, seg_len), 1, -1):
                cand_ranges = [(seg_start + a, seg_start + b) for a, b in symmetric_ranges(seg_breaks, bs)]
                cand_samples = [
                    np.flatnonzero(and_reduce(masks[first:end])).astype(np.int64)
                    for first, end in cand_ranges
                ]
                if nominal_ranges is None:
                    nominal_ranges = cand_ranges
                    nominal_samples = cand_samples
                if all(
                    len(samples) >= min_batch
                    for (first, end), samples in zip(cand_ranges, cand_samples, strict=True)
                    if end - first >= 2
                ):
                    chosen_ranges = cand_ranges
                    chosen_samples = cand_samples
                    break
            if chosen_ranges is None or chosen_samples is None:
                if seg_len == 3:
                    # Sole irreducible odd L == 3 case whose 3-way intersection < min_batch:
                    # use samples informative in >= 2 of the 3 components (mirror-symmetric and >= min_informative).
                    chosen_ranges = [(seg_start, seg_end)]
                    chosen_samples = [np.flatnonzero(np.sum(masks[seg_start:seg_end], axis=0) >= 2).astype(np.int64)]
                else:
                    # Reachable only when min_informative == 0 and adjacent pairs have zero overlap:
                    # fall back to the segment's nominal symmetric partition and full-batch intersection.
                    assert nominal_ranges is not None and nominal_samples is not None
                    chosen_ranges = nominal_ranges
                    chosen_samples = nominal_samples
            ranges.extend(chosen_ranges)
            batch_samples_list.extend(chosen_samples)
        seg_start = seg_end
    return LevelPartition(
        tuple(components),
        tuple(ranges),
        masks,
        joint,
        tuple(batch_samples_list),
        effective_joint=effective_joint,
        boundary_confidence=boundary_confidence,
    )
