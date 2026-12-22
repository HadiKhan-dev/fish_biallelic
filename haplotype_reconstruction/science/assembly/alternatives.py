"""Bounded complete component choices for larger-context comparisons.

Only terminal, scored panels with an established component correspondence can
be input alternatives. An unexplored search history remains explicitly unknown.
The bound limits computation, never the recorded biological family.
"""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import product
from typing import Any

import numpy as np

from haplotype_reconstruction.contracts.assembly import ReleaseFamily
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.kernels import kernel

from .linker.proxies import DEFAULT_COLDSPOT_CAP, DEFAULT_ENDPOINT_ANCHORS
from .orders import panel_key
from .parameters import BRANCH_LIMIT, WIDE_CLASS_QUANTA


@kernel(overloads="b[1]:?, b[2]:?, i32[2]:?|i64[2]:?, b[2], i64", cache=True, nogil=True)
def _fill_block_usable_alts(kept, called, alt_rows, out, lo):
    """Fill out[a, lo + j] = kept[j] and any(called[alt_rows[a, r], j]) with early exit on first called row."""
    n_alts, n_rows = alt_rows.shape
    n_sites = len(kept)
    for j in range(n_sites):
        if not kept[j]:
            for a in range(n_alts):
                out[a, lo + j] = False
            continue
        # Fast path: if every row in the panel is called at site j, every non-empty alternative is usable.
        all_called = True
        for r in range(called.shape[0]):
            if not called[r, j]:
                all_called = False
                break
        if all_called:
            if n_rows > 0:
                for a in range(n_alts):
                    out[a, lo + j] = True
            else:
                for a in range(n_alts):
                    out[a, lo + j] = False
            continue
        for a in range(n_alts):
            ok = False
            for r in range(n_rows):
                if called[alt_rows[a, r], j]:
                    ok = True
                    break
            out[a, lo + j] = ok

# Release-family contract strings; preserve their spelling in recorded payloads.
AMBIGUOUS_K = "ambiguous_k"
COMMON_COHORT_PARENT_JOIN = "common_cohort_parent_join"
COMPONENT_COUNT_NOT_REDUCED = "component_count_not_reduced"
CONTEXT_LEVELS_REACHED = "context_levels_reached"
ONLY_PHASE_BREAKS_REMAIN = "only_phase_breaks_remain"
PARENT_JOIN_ALTERNATIVES = "parent_join_alternatives"
SAME_K_EQUAL_LL = "same_k_equal_LL"
SINGLE_COMPONENT = "single_component"
SMALLER_K_THEN_EXACT_MINIMUM_SWITCHES = "smaller_K_then_exact_minimum_switches"
UNRESOLVED_COMPONENT_CORRESPONDENCE = "unresolved_component_correspondence"
UNRESOLVED_CONTINUATION = "unresolved_continuation"


def component_choices(components, families):
    """(complete choices per component, consumable families, unexamined families)."""
    if not families:
        return tuple((component,) for component in components), (), ()
    options = [{panel_key(component.rows): component} for component in components]
    spans = {(component.start, component.stop): i for i, component in enumerate(components)}
    consumed, pending = [], []
    for family in families:
        family = ReleaseFamily.from_mapping(family)
        index = spans.get((int(family["start"]), int(family["stop"])))
        if index is None or family.get("unresolved_search", False):
            pending.append(family.updated(unresolved_search=True, status=family.get("status", UNRESOLVED_CONTINUATION)))
            continue
        component = components[index]
        panels = {
            panel_key(rows): np.ascontiguousarray(panel_key(rows), dtype=np.int32) for rows in family.get("panels", ())
        }
        if panel_key(component.rows) not in panels:
            pending.append(family.updated(unresolved_search=True, status=UNRESOLVED_COMPONENT_CORRESPONDENCE))
            continue
        options[index].update((key, replace(component, rows=rows)) for key, rows in panels.items())
        consumed.append(family)
    choices = tuple(tuple(values[key] for key in sorted(values)) for values in options)
    return choices, tuple(consumed), tuple(pending)


def joint_choices(choices, limit=BRANCH_LIMIT):
    """All configurations, or no configurations when the complete product is too large."""
    size = math.prod(len(values) for values in choices)
    if size > limit:
        return (), size
    return tuple(product(*choices)), size


def _choice_usable_masks(choices, prepared):
    """Per-input (total_sites, alt_masks bool[A, L]), avoiding fancy-index copies and repeated scoring_alleles."""
    from .prepared import scoring_alleles

    per_input = []
    for values in choices:
        c0 = values[0]
        panels = prepared[c0.start : c0.stop]
        n_alts = len(values)
        total_sites = sum(panel.sites for panel in panels)
        masks = np.empty((n_alts, total_sites), dtype=np.bool_)
        same_k = n_alts > 0 and all(comp.rows.shape[0] == c0.rows.shape[0] for comp in values)
        lo = 0
        for b, panel in enumerate(panels):
            kept = np.ascontiguousarray(panel.kept, dtype=np.bool_)
            called = np.ascontiguousarray(scoring_alleles(panel) >= 0, dtype=np.bool_)
            if same_k:
                alt_rows = np.ascontiguousarray(
                    np.stack([comp.rows[:, b] for comp in values], axis=0), dtype=np.int32
                )
                _fill_block_usable_alts(kept, called, alt_rows, masks, lo)
            else:
                for a, comp in enumerate(values):
                    alt_rows = np.ascontiguousarray(comp.rows[:, b][None, :], dtype=np.int32)
                    _fill_block_usable_alts(kept, called, alt_rows, masks[a : a + 1], lo)
            lo += panel.sites
        per_input.append((total_sites, masks))
    return per_input


def common_site_masks(choices, prepared):
    """Common usable sites and union-minus-intersection losses per input component.

    Every branch keeps the same position/bin/count-cost axes, but only sites usable
    under every alternative may contribute to an across-input comparison.
    """
    shared, lost = [], []
    for _, masks in _choice_usable_masks(choices, prepared):
        if masks.shape[0] == 1:
            common = masks[0].copy()
            shared.append(common)
            lost.append(0)
        else:
            common = np.all(masks, axis=0)
            union = np.any(masks, axis=0)
            shared.append(common)
            lost.append(int(np.count_nonzero(union & ~common)))
    return tuple(shared), tuple(lost)


def common_masks(
    choices,
    prepared,
    neutral,
    max_sites,
    *,
    usable_masks=None,
    genetic_map=None,
    endpoint_anchors: int = DEFAULT_ENDPOINT_ANCHORS,
    coldspot_cap: int = DEFAULT_COLDSPOT_CAP,
):
    """One informative cohort from the shared usable-site proxy of each component.

    Intersecting cohorts chosen on different site sets is insufficient: branch
    likelihoods must also read the same genomic evidence domain. Shared proxies
    must additionally preserve eligibility under every original alternative.
    """
    import numba
    from numba.typed import List

    from .hierarchy import batches as hierarchy_batches
    from .linker.proxies import proxy_from_usable

    informative_masks = hierarchy_batches.informative_masks
    default_usable = usable_masks is None
    if informative_masks is not hierarchy_batches._default_informative_masks:
        if default_usable:
            usable_masks, _ = common_site_masks(choices, prepared)
        shared = informative_masks(
            tuple(values[0] for values in choices),
            prepared,
            neutral,
            max_sites,
            usable_masks=usable_masks,
            genetic_map=genetic_map,
            endpoint_anchors=endpoint_anchors,
            coldspot_cap=coldspot_cap,
        )
        need_original = [
            (index, values) for index, values in enumerate(choices) if len(values) > 1 or not default_usable
        ]
        if need_original:
            flat = tuple(component for _, values in need_original for component in values)
            original = informative_masks(
                flat,
                prepared,
                neutral,
                max_sites,
                genetic_map=genetic_map,
                endpoint_anchors=endpoint_anchors,
                coldspot_cap=coldspot_cap,
            )
            cursor = 0
            for index, values in need_original:
                shared[index] &= np.logical_and.reduce(original[cursor : cursor + len(values)])
                cursor += len(values)
        return shared

    # Fast exact path: compute per-block called matrices, contig site indices and positions ONCE per input
    # component, deduplicate identical usable masks and proxy site sets across alternatives, and filter only
    # surviving samples on genuinely distinct alternative site sets.
    per_input = _choice_usable_masks(choices, prepared)
    if default_usable:
        usable_masks = tuple(
            masks[0] if masks.shape[0] == 1 else np.all(masks, axis=0)
            for _, masks in per_input
        )

    shared_site_sets = List.empty_list(numba.types.int64[::1])
    extra_site_sets = List.empty_list(numba.types.int64[::1])
    extra_comp_indices: list[int] = []
    for index, (values, (_, alt_masks)) in enumerate(zip(choices, per_input, strict=True)):
        c0 = values[0]
        panels = prepared[c0.start : c0.stop]
        sites = np.concatenate(
            [np.arange(panel.site_start, panel.site_start + panel.sites, dtype=np.int64) for panel in panels]
        )
        positions = np.concatenate([panel.positions for panel in panels]) if genetic_map is not None else None
        shared_u = np.asarray(usable_masks[index], dtype=np.bool_)
        eff_shared_u = shared_u if default_usable else (alt_masks[0] & shared_u)
        proxy_shared = proxy_from_usable(
            eff_shared_u,
            max_sites,
            positions=positions,
            genetic_map=genetic_map,
            endpoint_anchors=endpoint_anchors,
            coldspot_cap=coldspot_cap,
        )
        shared_sites = np.ascontiguousarray(sites[proxy_shared[eff_shared_u[proxy_shared]]], dtype=np.int64)
        shared_site_sets.append(shared_sites)

        if len(values) > 1 or not default_usable:
            # Fast vectorized equality check against eff_shared_u skips .tobytes() and proxy_from_usable on equal rows.
            differs = np.any(alt_masks != eff_shared_u[None, :], axis=1)
            if np.any(differs):
                seen_usable = {eff_shared_u.tobytes()}
                seen_proxies = {shared_sites.tobytes()}
                for a_idx in np.flatnonzero(differs).tolist():
                    u_alt = alt_masks[a_idx]
                    u_key = u_alt.tobytes()
                    if u_key in seen_usable:
                        continue
                    seen_usable.add(u_key)
                    proxy_alt = proxy_from_usable(
                        u_alt,
                        max_sites,
                        positions=positions,
                        genetic_map=genetic_map,
                        endpoint_anchors=endpoint_anchors,
                        coldspot_cap=coldspot_cap,
                    )
                    alt_sites = np.ascontiguousarray(sites[proxy_alt[u_alt[proxy_alt]]], dtype=np.int64)
                    p_key = alt_sites.tobytes()
                    if p_key in seen_proxies:
                        continue
                    seen_proxies.add(p_key)
                    extra_site_sets.append(alt_sites)
                    extra_comp_indices.append(index)

    shared = hierarchy_batches._informative_samples(neutral, shared_site_sets)
    if extra_comp_indices:
        hierarchy_batches._filter_informative_samples(
            neutral, shared, np.asarray(extra_comp_indices, dtype=np.int64), extra_site_sets
        )
    return shared


def terminal_winners(
    results,
    *,
    objective="join_ll",
    value=lambda result: result.log_likelihood,
    rows=lambda result: result.rows,
    reverse: bool = False,
):
    """Keep the best common-objective class separately for each supported count.

    Counts reached through different complete continuations are not compared
    by unpenalized likelihood. All surviving counts remain explicit.
    """
    by_count: dict[int, list[Any]] = {}
    for result in results:
        by_count.setdefault(len(rows(result)), []).append(result)
    winners: list[Any] = []
    for group in by_count.values():
        values = [float(value(result)) for result in group]
        scale = max(abs(v) for v in values)
        classes = ties.tie_classes(
            values,
            ties.quantum(objective, scale),
            motion=ties.motion(objective, scale),
            content=[panel_key(rows(result)) for result in group],
            descending=True,
            reverse=reverse,
        )
        win_cls = int(classes.classes[classes.winner])
        members: np.ndarray | list[int] = classes.members(win_cls)
        if float(classes.spans[win_cls]) > WIDE_CLASS_QUANTA * classes.quantum:
            top = max(values[int(index)] for index in members)
            members = [int(index) for index in members if top - values[int(index)] <= classes.quantum]
        winners.extend(group[int(index)] for index in members)
    distinct: dict[tuple, Any] = {}
    for result in winners:
        key = panel_key(rows(result))
        if key not in distinct or value(result) > value(distinct[key]):
            distinct[key] = result
    return tuple(distinct[key] for key in sorted(distinct))
