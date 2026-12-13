"""Continuous-chain piece scoring of one contig with fixed genome retention (DESIGN_417 I1).

Each scored component is cut into pieces at the whole-Morgan cuts of the genome axis (blocks.pieces, from the
contig's genome offset); every piece row is a sum of per-bin increments of chains computed once on the whole
component, so the stacking sums pieces into material units exactly. M2 fallback slots are chosen on original
components, before any aggregation; the junction schedule and its traceback are likewise computed once on each
whole component. Floors are not spread here: the stacking spreads the genome deficit by bins (D7).
"""

from __future__ import annotations

import numpy as np

from ...contracts.pedigree import BlockScores, ChromosomeScores
from ...core.errors import InvariantError
from . import allowances, blocks, exposure, junctions, read_block_forward, relationship, transmission
from .numerical_parameters import DIRECTION_MISMATCH_GRID
from .resident import resident
from .workspace_parameters import PEDIGREE_WORKSPACE


def _DECLARED_GRID_INDEX(parameters) -> int:
    """The grid value that is the declared mismatch (the record's transmission_log_likelihood: what a run that links
    no pair, and fixtures without the grid, read)."""
    return allowances._grid_index(parameters.direction.mismatch_probability)


def _pair_counts(schedule, dyads, description, claim_threads):
    """(incompatible, chance exposure, bins) float64 [pieces, D] of one component: per piece and dyad, over the bins
    where both released pairs are known, each bin weighted by w = max(0, 1 - u_a - u_b) (u the schedule's posterior
    probability that a sample's painted pair is wrong, junctions.ComponentSchedule.pair_error): the weighted bins
    whose pairs share no local class (x), the weighted sum of 1 - q (q the cohort chance of a shared class at the
    bin, relationship.pair_chance), and the weighted bins: the counts of the relationship model's pair allowance
    (science.pedigree.allowances). The pair unit's isolated error is max(floor, u_a + u_b): the floor prices the
    incompatibility the label posterior does not explain, so each bin counts with the posterior's probability that
    its labels are right (w; 1 at a confident bin; 4.36). Sequences come from the relationship model's own parallel
    kernel, in bounded chunks of dyads."""
    show = 1.0 - relationship.pair_chance(schedule.classes, schedule.known)
    pair_error = (np.zeros(schedule.known.shape) if schedule.pair_error is None
                  else np.asarray(schedule.pair_error, dtype=np.float64))
    out = np.zeros((3, len(description), len(dyads)))
    step = int(PEDIGREE_WORKSPACE.relationship_sequence_chunk)
    for first in range(0, len(dyads), step):
        claim_threads()
        last = min(first + step, len(dyads))
        chunk = dyads[first:last]
        sequence = relationship.pair_sequence(schedule.classes, schedule.known, chunk)
        weight = np.maximum(0.0, 1.0 - pair_error[chunk[:, 0]] - pair_error[chunk[:, 1]])
        weight[sequence < 0] = 0.0
        for row, piece in enumerate(description):
            part = sequence[:, piece.first_bin:piece.stop_bin]
            w = weight[:, piece.first_bin:piece.stop_bin]
            out[0, row, first:last] = np.where(part == 1, w, 0.0).sum(axis=1)
            out[1, row, first:last] = w @ show[piece.first_bin:piece.stop_bin]
            out[2, row, first:last] = w.sum(axis=1)
        del sequence, weight
    return out[0], out[1], out[2]


def score(prepared, compact, chromosome, panel, eligibility, parameters, offset, last, claim_threads=lambda: None, *,
          reverse=None, cuts=None, ranked_pieces=None, allow_uniform_fallback: bool = True):
    """The contig's pieces from genome coordinate ``offset`` (its first scored bin) with the genome's last nominal
    unit ``last`` (regimes.axis). ``cuts``: the barrier's cut list of this contig (blocks.cut_list), checked.
    ``allow_uniform_fallback``: whether a zero-span contig falls back to uniform unit bin weights (True only when the
    entire genome has zero unfloored genetic span; defaults to True for direct single-contig callers)."""
    n = len(eligibility.sample_ids)
    if cuts is not None:
        mine = blocks.cut_list(tuple(c.selector_switch_probability for c in prepared.components), offset, last,
                               parameters.material)
        if not np.array_equal(mine, np.asarray(cuts, dtype=np.int64).reshape(-1, 3)):
            raise InvariantError(f"{prepared.contig}: prepared pieces differ from the genome cut list")
    material = parameters.material
    edges = np.ascontiguousarray(np.argwhere(eligibility.parents), dtype=np.int64)
    retained_pairs = np.column_stack((np.repeat(np.arange(n), np.diff(compact.indptr)), compact.parents)).astype(np.int64)
    trios = panel.trios
    rows = np.concatenate((np.column_stack((np.arange(n), np.full((n, 2), -1))),
                           np.column_stack((retained_pairs, np.full(len(retained_pairs), -1))), trios)).astype(np.int64)
    required = eligibility.parents | eligibility.parents.T
    np.fill_diagonal(required, True)
    oriented = required.copy()
    np.fill_diagonal(oriented, False)
    dyads = np.ascontiguousarray(np.argwhere(oriented), dtype=np.int64)
    parts = {key: [] for key in ("zero", "one_raw", "two", "edge_matched", "edge_exposed", "pair_explained",
        "pair_exposed", "junctions", "callable_bins", "transmission_log_likelihood", "total_bins", "informative_markers",
        "transmission_grid", "pair_incompatible", "pair_chance_exposure", "pair_bins")}
    descriptors = []
    reverse = parameters.reverse_conventions if reverse is None else reverse
    comp_weights = [
        exposure.bin_morgan_weights(
            component.selector_switch_probability,
            parameters.exposure.nominal_bin_morgans,
            switch_clip=material.switch_clip,
            fallback_uniform=False,
        )
        for component in prepared.components
    ]
    if allow_uniform_fallback and sum(float(w.sum()) for w in comp_weights) <= 0.0:
        comp_weights = [np.ones(component.n_bins, dtype=np.float64) for component in prepared.components]
    start = float(offset)
    piece_start = 0
    for component, comp_w in zip(prepared.components, comp_weights, strict=True):
        axis, description = blocks.pieces(component.selector_switch_probability, start, last, material,
                                          component.component_index)
        start += blocks.component_length(component.selector_switch_probability, material)
        descriptors.extend(description)
        state = resident(component, parameters, claim_threads, reverse=reverse)
        claim_threads()
        if ranked_pieces is None:
            values = read_block_forward.component_block_scores(state.projection, state.terms, rows, axis,
                                                               len(description), claim_threads)
        else:
            piece_slice = slice(piece_start, piece_start + len(description))
            cached = ranked_pieces[:, piece_slice]
            reuse = ~np.isnan(cached).any(axis=1)
            missing = np.concatenate((np.ones(n + len(retained_pairs), dtype=bool), ~reuse))
            values = np.empty((len(rows), len(description)))
            values[~missing] = cached[reuse]
            values[missing] = read_block_forward.component_block_scores(
                state.projection, state.terms, rows[missing], axis, len(description), claim_threads
            )
        piece_start += len(description)
        parts["zero"].append(values[:n].T)
        parts["one_raw"].append(values[n:n + len(retained_pairs)].T)
        parts["two"].append(values[n + len(retained_pairs):].T)
        schedule = junctions.schedules(component.state_classes, component.named_alleles, component.bin_sizes,
                                       reverse=reverse, label_error=component.label_error,
                                       search_alleles_reversed=prepared.search_alleles_reversed)
        straight = np.count_nonzero(schedule.pairs[:, :-1] != schedule.pairs[:, 1:], axis=2)
        crossed = np.count_nonzero(schedule.pairs[:, :-1] != schedule.pairs[:, 1:, ::-1], axis=2)
        costs = np.minimum(straight, crossed)
        present = np.count_nonzero(component.state_classes >= 0, axis=2)
        for piece in description:
            first, stop = piece.first_bin, piece.stop_bin
            piece_w = comp_w[first:stop]
            matched, exposed, explained, pair_exposed = exposure.expected_structure(
                np.ascontiguousarray(state.pair_masses[:, first:stop]), component.anchored_states,
                required, trios, component.sources.available, claim_threads, bin_weights=piece_w)
            for key, value in (("edge_matched", matched[edges[:, 0], edges[:, 1]]),
                               ("edge_exposed", exposed[edges[:, 0], edges[:, 1]]),
                               ("pair_explained", explained), ("pair_exposed", pair_exposed),
                               ("junctions", costs[:, max(first, 1) - 1:stop - 1].sum(axis=1)),
                               ("callable_bins", present[:, first:stop] @ piece_w)):
                parts[key].append(np.asarray(value, dtype=np.float64)[None])
            parts["total_bins"].append(float(piece_w.sum()))
            parts["informative_markers"].append(int(component.bin_sizes[first:stop].sum()))
        claim_threads()
        # The transmission blocks at every value of the mismatch grid (the decision takes the run's own allowance
        # among them, science.pedigree.allowances), and the pair counts of the relationship model's pair allowance.
        scheduled = (np.array(schedule.pairs, dtype=np.int64, order="C", copy=True),
                     np.array(schedule.classes, dtype=np.int64, order="C", copy=True),
                     np.array(schedule.known, order="C", copy=True))
        switch = np.array(component.selector_switch_probability, copy=True)
        errors = np.array(transmission.homologue_errors(schedule), dtype=np.float64, order="C", copy=True)
        grid_blocks = []
        for mismatch in DIRECTION_MISMATCH_GRID:
            claim_threads()
            grid_blocks.append(transmission.blocks(dyads, *scheduled, switch, int(schedule.n_trajectories),
                                                   float(mismatch), errors, axis, len(description)).T)
        parts["transmission_grid"].append(np.stack(grid_blocks, axis=2))
        parts["transmission_log_likelihood"].append(grid_blocks[_DECLARED_GRID_INDEX(parameters)])
        del grid_blocks
        claim_threads()
        counts = _pair_counts(schedule, dyads, description, claim_threads)
        for key, value in zip(("pair_incompatible", "pair_chance_exposure", "pair_bins"), counts, strict=True):
            parts[key].append(value)
        del state
    data = {key: np.ascontiguousarray(np.concatenate(value), dtype=np.float64)
            for key, value in parts.items() if key not in ("total_bins", "informative_markers")}
    data["total_bins"] = np.asarray(parts["total_bins"], dtype=np.float64)
    data["informative_markers"] = np.asarray(parts["informative_markers"], dtype=np.int64)
    return ChromosomeScores(
        contig=prepared.contig, offset_morgans=float(offset), end_morgans=float(start),
        informative_markers=prepared.informative_markers, component_count=prepared.component_count,
        scored_component_count=len(prepared.components), junction_dyads=dyads,
        floor=np.ascontiguousarray(compact.floors[chromosome], dtype=np.float64),
        working_morgans=float(sum(p.working_morgans for p in descriptors)),
        pieces=BlockScores(tuple(descriptors), retained_pairs, **data))
