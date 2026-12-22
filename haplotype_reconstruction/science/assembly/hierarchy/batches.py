"""Break-aware batch partition of one hierarchy level.

At every level the current components are cut into batches of at most ``batch_size`` adjacent components,
orientation-symmetrically (:func:`symmetric_ranges`: mirroring the chromosome mirrors the partition via
center-anchored palindromic sizing without even/odd parity jumps; D05-09). A batch never crosses a phase
break: a boundary between two adjacent components where fewer than ``min_boundary_informative_samples``
samples are informative on both sides (a sample is informative for a component when its evidence is
non-uniform at one of the component's informative linking-proxy sites), or a boundary that an earlier
level already marked. A multi-component batch's samples are all samples informative in at least two
components of the batch (identical to pairwise intersection for size-2 batches; downstream linker and join
emissions naturally marginalize uniform ``[1, 1, 1]`` likelihoods on unobserved components), eliminating
hard full-batch intersection drop-offs and ``seg_len == 3`` special-case cliffs (D05-09).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numba
import numpy as np
from numba import prange
from numba.typed import List

from haplotype_reconstruction.contracts.panels import FounderComponent
from haplotype_reconstruction.core.digest import array_digest
from haplotype_reconstruction.core.kernels import kernel

from ...shared.parameters import FOUNDER_CALL_PROBABILITY
from ...shared.symmetry import symmetric_site_cap_split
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


_WEIGHT_CACHE_LIMIT = 2048


def _panel_meta_for_cache(panel):
    """Per-panel precomputed masks reused across multi-level hierarchy continuations."""
    kept = np.asarray(panel.kept, dtype=np.bool_)
    inf_called = panel.inference >= 0
    alt = getattr(panel, "alt_probability", None)
    alt_arr = None
    if alt is not None:
        arr = np.asarray(alt, dtype=np.float64)
        if arr.size and np.any(np.abs(arr - 0.5) > 1e-12):
            alt_arr = arr
    sc_called = scoring_alleles(panel) >= 0
    site_idx = np.arange(panel.site_start, panel.site_start + panel.sites, dtype=np.int64)
    return kept, inf_called, alt_arr, sc_called, site_idx


def _component_site_weights_cached(
    component: FounderComponent,
    prepared,
    panel_meta_cache: dict[int, tuple],
    *,
    release_level: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """component_site_weights using per-panel cached masks across components and hierarchy levels."""
    level = FOUNDER_CALL_PROBABILITY if release_level is None else float(release_level)
    panels = prepared[component.start : component.stop]
    sites_parts = []
    usable_parts = []
    weight_parts = []
    for b, panel in enumerate(panels):
        pid = id(panel)
        meta = panel_meta_cache.get(pid)
        if meta is None:
            meta = _panel_meta_for_cache(panel)
            panel_meta_cache[pid] = meta
        kept, inf_called, alt_arr, sc_called, site_idx = meta
        rows = component.rows[:, b]
        sites_parts.append(site_idx)
        hard = kept & np.any(inf_called[rows], axis=0)
        w = hard.astype(np.float64)
        if alt_arr is not None:
            soft = site_informativity(alt_arr[rows], kept, level)
            w = np.maximum(w, soft)
        usable = kept & np.any(sc_called[rows], axis=0)
        usable_parts.append(usable)
        weight_parts.append(np.where(usable, w, 0.0))
    return np.concatenate(sites_parts), np.concatenate(usable_parts), np.concatenate(weight_parts)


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
    weight_cache: dict | None = None,
) -> np.ndarray:
    """float64[n, N] continuous effective sample informativity weights in [0, 1] per component (D05-02, D05-07).

    When ``weight_cache`` is provided (and ``usable_masks is None``), unchanged singleton/terminal/pass-through
    components across L1->L2->L3->L4 reuse their exact weight vectors and per-panel called masks with zero
    redundant neutral scans.
    """
    n_comps = len(components)
    samples = int(neutral.shape[0])
    if n_comps == 0:
        return np.zeros((0, samples), np.float64)

    use_cache = weight_cache is not None and usable_masks is None
    panel_meta: dict[int, tuple] = {}
    comp_store: dict | None = None
    map_key = None
    if use_cache:
        assert weight_cache is not None
        if genetic_map is None:
            map_key = None
        elif hasattr(genetic_map, "_digest") and hasattr(genetic_map, "default_rate_cm_per_mb"):
            map_key = (genetic_map._digest, float(genetic_map.default_rate_cm_per_mb))
        elif callable(getattr(genetic_map, "identity", None)):
            map_key = tuple(sorted(genetic_map.identity().items()))
        else:
            use_cache = False
    if use_cache:
        assert weight_cache is not None
        prepared_ids = tuple(id(p) for p in prepared)
        scope = (prepared_ids, id(neutral), neutral.shape)
        if weight_cache.get("_scope") != scope:
            weight_cache.clear()
            weight_cache["_scope"] = scope
            weight_cache["_panel_meta"] = {}
            weight_cache["_comp_weights"] = {}
        panel_meta = weight_cache["_panel_meta"]
        comp_store = weight_cache["_comp_weights"]

    result = np.zeros((n_comps, samples), np.float64)
    miss_indices: list[int] = []
    miss_keys: list[tuple] = []
    site_sets = List.empty_list(numba.types.int64[::1])
    weight_sets = List.empty_list(numba.types.float64[::1])
    rel_key = None if release_level is None else float(release_level)

    for index, component in enumerate(components):
        if comp_store is not None:
            c_key = (
                int(component.start),
                int(component.stop),
                array_digest(np.ascontiguousarray(component.rows, np.int32)),
                int(max_sites),
                rel_key,
                map_key,
                int(endpoint_anchors),
                int(coldspot_cap),
            )
            cached_row = comp_store.get(c_key)
            if cached_row is not None:
                result[index] = cached_row
                continue
            miss_keys.append(c_key)
            sites, usable, weights = _component_site_weights_cached(
                component, prepared, panel_meta, release_level=release_level
            )
            positions = (
                np.concatenate([panel.positions for panel in prepared[component.start : component.stop]])
                if genetic_map is not None
                else None
            )
            proxy = proxy_from_usable(
                usable,
                max_sites,
                positions=positions,
                genetic_map=genetic_map,
                endpoint_anchors=endpoint_anchors,
                coldspot_cap=coldspot_cap,
            )
            keep = proxy[usable[proxy]]
            s_idx = np.ascontiguousarray(sites[keep], dtype=np.int64)
            s_w = np.ascontiguousarray(weights[keep], dtype=np.float64)
        else:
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
        miss_indices.append(index)
        site_sets.append(s_idx)
        weight_sets.append(s_w)

    if miss_indices:
        computed = _sample_information_kernel(neutral, site_sets, weight_sets)
        for pos, comp_idx in enumerate(miss_indices):
            row = computed[pos]
            result[comp_idx] = row
            if comp_store is not None and len(comp_store) < _WEIGHT_CACHE_LIMIT:
                comp_store[miss_keys[pos]] = row.copy()
    return result


@kernel(overloads="f32[3]:?|f64[3]|f64[3]:ro, b[2], i64[1], list(i64[1])", cache=True, parallel=True, nogil=True)
def _filter_informative_samples(neutral, shared, comp_indices, site_sets):
    """Clear ``shared[comp, sample]`` whenever ``sample`` is not informative on any distinct site set for ``comp``."""
    samples = neutral.shape[0]
    n_sets = len(site_sets)
    if n_sets == 0 or samples == 0:
        return
    # Group by sample across prange(samples) so concurrent writes target distinct (comp, sample) cells.
    for sample in prange(samples):
        for idx in range(n_sets):
            comp = comp_indices[idx]
            if not shared[comp, sample]:
                continue
            sites = site_sets[np.int64(idx)]
            info = 0.0
            ok = False
            for k in range(len(sites)):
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
                    info += math.log(v_max / (v_min + 1e-12 * v_max))
                    if info >= _SAMPLE_INFO_MIN_NATS:
                        ok = True
                        break
            if not ok:
                shared[comp, sample] = False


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


_default_informative_masks = informative_masks


@dataclass(frozen=True)
class LevelPartition:
    """components: the level's input components with every phase break marked (break reasons on
    both sides of a break boundary); ranges: batches as [first, end) component indices; masks:
    bool[n, N] informative samples per component; joint: int64[n - 1] samples informative on both
    sides of each boundary; batch_samples: per batch, samples informative in at least 2 components
    of the batch (or in the single component for size-1 pass-throughs; D05-09);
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
    """Orientation-symmetric center-anchored palindromic batches (D05-09).

    Components between phase breaks (``breaks[i]``: a break after component ``i``) form unbroken
    segments. Each segment of length ``L`` is partitioned via :func:`symmetric_site_cap_split`
    into a center-anchored palindrome of batch sizes in ``[1, batch_size]`` whose batch count is
    monotonically non-decreasing in ``L`` (eliminating the ``L=10 [10] -> L=11 [4,3,4] -> L=12 [6,6]``
    parity jump). An odd unbroken segment of length 3 with ``batch_size == 2`` has no reducing
    palindrome of sizes <= 2 (``[1, 1, 1]`` would deadlock the hierarchy) and collapses into one
    symmetric batch ``[3]``. Mirroring the chromosome produces the exact mirror partition.
    Returns ``[(start, stop)]``."""
    batch_size = int(batch_size)
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2")
    n = len(breaks)
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = start + 1
        while end < n and not breaks[end - 1]:
            end += 1
        length = end - start
        if length == 3 and batch_size == 2:
            ranges.append((start, end))
        else:
            ranges.extend(symmetric_site_cap_split(start, end, batch_size))
        start = end
    return ranges


def batch_cohort(masks: np.ndarray) -> np.ndarray:
    """Samples able to bridge two components, or informative on a single pass-through component."""
    return masks[0].copy() if len(masks) == 1 else np.count_nonzero(masks, axis=0) >= 2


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
    weight_cache: dict | None = None,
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
            weight_cache=weight_cache,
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
                weight_cache=weight_cache,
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
    # Center-anchored palindromic batches with unified >=2-component sample coverage (D05-09):
    # every break-free adjacent pair already shares >= min_informative samples, so every multi-component
    # batch is guaranteed >= min_informative >=2-component samples without collapsing bs -> bs - 1 or
    # special-casing seg_len == 3.
    ranges = symmetric_ranges(breaks, batch_size)
    batch_samples_list = [np.flatnonzero(batch_cohort(masks[first:end])).astype(np.int64) for first, end in ranges]
    return LevelPartition(
        tuple(components),
        tuple(ranges),
        masks,
        joint,
        tuple(batch_samples_list),
        effective_joint=effective_joint,
        boundary_confidence=boundary_confidence,
    )
