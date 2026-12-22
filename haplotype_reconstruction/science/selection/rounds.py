"""Select and release one block while carrying its exact incumbent and memo state.

Owns LS14-LS16 and LS23-LS24: fewest-founder start filtering, outcome selection,
strict incumbent replacement, release reuse and tied-panel consensus. Must not
assemble context, schedule work, read records or inspect process state.
Method: docs/methods/selection.md#ls23.
The fewest fitted K filter precedes start-key deduplication. Equal panel and
frequency arrays reuse the incumbent release. Shared rows retain only calls
agreed by every tied alternative. The next incumbent uses the named convention.
block_task_bytes is an execution estimate and never changes scientific budgets.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from ...contracts.likelihoods import CodedLikelihoods, gather_likelihoods
from ...contracts.observations import PairArray
from ...contracts.panels import LocalPanel, unknown_copy_mass
from ...contracts.roles import freeze_record_arrays, record_field
from ...contracts.selection import BlockSelection, MemoHits, PathFit, SelectionMemo, SelectionSummary
from ...core.digest import array_digest, json_digest
from ...core.errors import InvariantError
from ...core.progress import Progress
from ...core.progress import frame as progress_frame
from ...core.ties import (
    BOUNDARY_GUARD,
    TieCounter,
    census,
    census_enabled,
    conv_key,
    fixed_policy,
    improves,
    reverse_conventions,
    tie_classes,
)
from ..discovery.api import DiscoveryParameters, align_tied_rows, bin_reset, search_bytes
from ..shared.alleles import complement_calls
from ..shared.observation import background_likelihoods, mix_likelihoods
from .bank import candidate_bank
from .fit import canonical as canonical_start
from .fit import canonical_order
from .objective import ContextFounders, selection_objective
from .parameters import (
    BANK_COMPLETION_ROW_FACTOR,
    BANK_FIT_K_EXTRA,
    BANK_FIT_K_FACTOR,
    BANK_MAX_ROWS_FACTOR,
    BANK_MAX_ROWS_FLOOR,
    BANK_MAX_SOURCES,
    BANK_TIE_SET_CAP,
    BATCH_SNAPS_MAX_CALLS,
    BATCH_SNAPS_MAX_STEPS,
    BATCH_START_ROUND,
    BATCH_TRIAL_MAX_STEPS,
    MERGE_EXACT_CODES_PER_ROUND,
    RACE_KEEP,
    RACE_MIN_STARTS,
    RACE_PROBE_ITERATIONS,
    SEARCH_GROWTH,
    SEARCH_MAX_STARTS,
    SNAP_MAX_ITERATIONS,
    TASK_WORKSPACE_BASE_BYTES,
    SelectionParameters,
    search_peak_founders,
)
from ..shared.copying_model import LANE_WIDTH, RELEASE_SAMPLE_BATCH, PreparedBlock, workspace_bytes
from .release import PathRelease, local_panel, release, release_with_witness
from .search import (
    DECISION_MOTION,
    SEARCH_INPUT_KEY_VERSION,
    LikelihoodMemo,
    SearchOutcome,
    context_digest,
    fitted_start,
    search_panel,
    winning_members,
)

__all__ = ["BlockTask", "select_block", "block_task_bytes", "select_task"]


@dataclass(frozen=True)
class BlockTask:
    """Inputs of one block's selection (columns: contig site indices of its discovery sites;
    label: "contig/round/i<index>", the block's key in diagnostics and the valley census;
    alternatives: discovery's NLL-tied alternative latent panels)."""

    index: int = record_field("state", dtype="int")
    block: int = record_field("state", dtype="int")
    site_start: int = record_field("state", dtype="int")
    positions: np.ndarray = record_field("state", axes=("L_block",), units="bp", dtype="int64")
    kept: np.ndarray = record_field("state", axes=("L_block",), units="1", dtype="bool")
    columns: np.ndarray = record_field("state", axes=("L_kept",), units="site", dtype="int64")
    intervals: np.ndarray = record_field("state", axes=("L_kept_minus_one",), units="Morgans", dtype="float64")
    latent: np.ndarray = record_field("state", axes=("K", "L_kept"), units="allele", dtype="int64")
    proposals: tuple = record_field("state", dtype="tuple")
    founders: np.ndarray | None = record_field(
        "state", axes=("K_context", "L_kept"), units="allele", dtype="int8 | None"
    )
    incumbent: SearchOutcome | None = record_field("state", dtype="SearchOutcome | None")
    incumbent_release: PathRelease | None = record_field("state", dtype="PathRelease | None")
    memo: SelectionMemo | None = record_field("state", dtype="SelectionMemo | None")
    keep_memo: bool = record_field("state", dtype="bool")
    label: str = record_field("diagnostic", dtype="str", default="")
    alternatives: tuple = record_field("state", dtype="tuple", default=())
    witness: np.ndarray | None = record_field(
        "state", axes=("K_context", "L_kept"), units="1", dtype="bool | None", default=None
    )
    incumbent_panel: LocalPanel | None = record_field("state", dtype="LocalPanel | None", default=None)
    incumbent_withheld_by_ties: int = record_field("state", dtype="int", default=0)

    def __post_init__(self) -> None:
        freeze_record_arrays(self)


def _best_outcome(outcomes, tolerance, ties, *, reverse: bool) -> tuple[SearchOutcome, list]:
    """(the selected outcome of a multi-start search, the tied alternatives): the best tie class of
    the selection objectives, fewer founders inside it (a stated prior); the distinct panels still
    tied (one outcome each, the representative included; empty when one panel remains). The
    smallest canonical key represents them (a convention: tie_classes reverses it under
    core.ties.reverse_conventions; the release keeps only what all of them agree on)."""
    if len(outcomes) == 1:
        return outcomes[0], []
    objectives = [outcome.selection_objective for outcome in outcomes]
    classes = tie_classes(
        objectives,
        tolerance,
        secondary=[(len(outcome.fit.panel),) for outcome in outcomes],
        content=[outcome.fit.panel.tobytes() for outcome in outcomes],
        descending=True,
        motion=DECISION_MOTION,
        reverse=fixed_policy("selection.start.outcome", tolerance, reverse=reverse).reverse,
    )
    winner = outcomes[int(classes.order[0])]
    fewest = len(winner.fit.panel)
    tied: dict[bytes, SearchOutcome] = {}
    for n in winning_members(classes, objectives):
        outcome = outcomes[int(n)]
        if len(outcome.fit.panel) == fewest:
            tied.setdefault(outcome.fit.panel.tobytes(), outcome)
    ties.note(
        "ls.start.outcome", inside_tie=len(tied) > 1, wide=classes.wide_classes, boundary=len(classes.boundary_gaps)
    )
    tied_list = list(tied.values()) if len(tied) > 1 else []
    if len(tied_list) > SEARCH_MAX_STARTS:
        # Score-ordered retention within the capped tied outcome set instead of arbitrary dict order (D04-30).
        tied_list.sort(
            key=lambda out: (-float(out.selection_objective), conv_key(out.fit.panel.tobytes(), reverse=reverse))
        )
        tied_list = tied_list[:SEARCH_MAX_STARTS]
        ties.note("ls.start.outcome.overflow", inside_tie=True)
    return winner, tied_list


def _smooth_alternative_weight(delta: float, tolerance: float) -> float:
    """C^1 smoothstep taper in [0, 1] across ``delta in [tolerance, 2 * tolerance]`` (D04-30).

    Exact 1.0 inside the tie band (``delta <= tolerance``) and exact 0.0 beyond ``2 * tolerance``,
    eliminating the sharp jump in consensus allele probabilities when a runner-up crosses ``tolerance``.
    """
    if tolerance <= 0.0:
        return 1.0 if delta <= 0.0 else 0.0
    if delta <= tolerance:
        return 1.0
    if delta >= 2.0 * tolerance:
        return 0.0
    u = (delta - tolerance) / tolerance
    return 1.0 - u * u * (3.0 - 2.0 * u)


def _near_outcomes(outcomes, outcome, alternatives, tolerance):
    """Use the same class leader as the exact tie test, independent of representative order."""
    leader = max(float(o.selection_objective) for o in outcomes)
    exact = {o.fit.panel.tobytes() for o in alternatives} | {outcome.fit.panel.tobytes()}
    near = {}
    for cand in outcomes:
        if len(cand.fit.panel) != len(outcome.fit.panel):
            continue
        key = cand.fit.panel.tobytes()
        delta = leader - float(cand.selection_objective)
        if key not in exact and tolerance < delta < 2.0 * tolerance:
            if key not in near or delta < near[key][1]:
                near[key] = (cand, delta)
    return tuple(near.values())


def _blend_near_alternatives_probability(panel: LocalPanel, outcome, near_outcomes, tolerance: float) -> LocalPanel:
    """Smoothly taper ``panel.alt_probability`` toward near-tied runner-up consensus across ``(tol, 2*tol)`` (D04-30)."""
    if not near_outcomes or panel.calls.shape[0] == 0:
        return panel
    k = panel.calls.shape[0]
    kept_mask = np.asarray(panel.kept, dtype=np.bool_)
    base_prob = np.asarray(panel.alt_probability[:, kept_mask], dtype=np.float64)
    out_prob = base_prob.copy()
    win_rows = outcome.fit.panel
    for alt, delta in near_outcomes:
        if len(alt.fit.panel) != k or np.array_equal(alt.fit.panel, win_rows):
            continue
        w = _smooth_alternative_weight(delta, tolerance)
        if w <= 0.0:
            continue
        alt_prob = np.asarray(alt.fit.allele_probability, dtype=np.float64)
        matches = align_tied_rows(win_rows, alt.fit.panel)
        for i, js in enumerate(matches):
            if not js:
                continue
            lat_ok = np.all(alt.fit.panel[list(js)] == win_rows[i : i + 1], axis=0)
            p_stack = np.vstack([base_prob[i : i + 1], alt_prob[list(js)]])
            p_cons = np.where(lat_ok, _least_confident(p_stack), 0.5)
            p_blend = (1.0 - w) * base_prob[i] + w * p_cons
            # Take the value nearer 0.5 across multiple near-tied alternatives (order- & swap-equivariant).
            out_prob[i] = np.where(np.abs(p_blend - 0.5) < np.abs(out_prob[i] - 0.5), p_blend, out_prob[i])
    if np.array_equal(out_prob, base_prob):
        return panel
    full_prob = np.array(panel.alt_probability, dtype=np.float64, copy=True)
    full_prob[:, kept_mask] = out_prob
    return replace(panel, alt_probability=full_prob)


def _least_confident(probabilities) -> np.ndarray:
    """float64[L]: of the alternatives' P(ALT) of one founder allele (float[A, L]), the one nearest 1/2 where they
    all lie on one side of 1/2, and 1/2 where they do not. A reading of it at a level (science.assembly.prepared.
    read_alleles) therefore calls an allele only where EVERY alternative's posterior reaches the level on the same
    side: the agreement the consensus asks of the released calls, asked of the posteriors too. The mean of the
    alternatives would call a cell that one alternative holds at 0.99 and another at 0.75, which the consensus
    withholds. Exchanging REF and ALT (p -> 1 - p) exchanges the two sides."""
    stacked = np.asarray(probabilities, dtype=np.float64)
    low, high = stacked.min(axis=0), stacked.max(axis=0)
    return np.where(low >= 0.5, low, np.where(high <= 0.5, high, 0.5))


def _rescued_cells(own: PathRelease, minimum: float) -> np.ndarray:
    """Released cells that lacked sufficient direct count and carrier mass."""
    direct = own.supporters if own.direct_support is None else own.direct_support
    return (own.calls >= 0) & (direct < minimum)


def _consensus_panel_with_witness(
    task, outcome, path_release, alternatives, prepared, release_config, context=None, *, census_sink=None, reverse: bool = False,
    near=(), tolerance=0.0,
):
    """Consensus LocalPanel across tied alternatives plus (withheld_rows, surviving_context_witnessed)."""
    if len(alternatives) > SEARCH_MAX_STARTS:
        ordered = sorted(alternatives, key=lambda alt: alt.fit.panel.tobytes())
        take = (lambda n: ordered[-n:] if n > 0 else []) if reverse_conventions(reverse) else (lambda n: ordered[:n])
        head = take(SEARCH_MAX_STARTS)
        if any(alt is outcome for alt in ordered) and not any(alt is outcome for alt in head):
            alternatives = [outcome, *take(SEARCH_MAX_STARTS - 1)]
        else:
            alternatives = head
    released = []
    has_ctx = context is not None and task.witness is not None and len(context) > 0
    # Direct release statistics depend only on (panel[:, obs_cols], frequencies, prepared); cache direct
    # releases across tied alternatives differing only at unobserved sites and apply O(K*L) witness rescue.
    use_direct_cache = (
        isinstance(prepared, PreparedBlock)
        and not census_enabled(sink=census_sink)
    )
    obs_cols = np.asarray(prepared.observed, dtype=np.bool_).any(axis=0) if use_direct_cache else None
    direct_cache: dict[tuple[bytes, bytes], PathRelease] = {}
    if use_direct_cache and obs_cols is not None:
        out_obs_key = (
            np.ascontiguousarray(outcome.fit.panel[:, obs_cols], dtype=np.int8).tobytes(),
            np.ascontiguousarray(outcome.fit.frequencies, dtype=np.float64).tobytes(),
        )
        if getattr(path_release, "context_cells", 0) == 0:
            direct_cache[out_obs_key] = path_release
        elif getattr(path_release, "direct_support", None) is not None:
            direct_conf = (path_release.probability >= release_config.min_call_probability) & (
                path_release.direct_support >= release_config.min_supporters
            )
            direct_cache[out_obs_key] = replace(
                path_release,
                calls=np.where(direct_conf, outcome.fit.panel, -1).astype(np.int8),
                context_cells=0,
            )
    for alternative in alternatives:
        same_as_outcome = alternative is outcome or (
            np.array_equal(alternative.fit.panel, outcome.fit.panel)
            and np.array_equal(alternative.fit.frequencies, outcome.fit.frequencies)
        )
        if same_as_outcome:
            own = path_release
        elif use_direct_cache and obs_cols is not None:
            alt_obs_key = (
                np.ascontiguousarray(alternative.fit.panel[:, obs_cols], dtype=np.int8).tobytes(),
                np.ascontiguousarray(alternative.fit.frequencies, dtype=np.float64).tobytes(),
            )
            base_rel = direct_cache.get(alt_obs_key)
            if base_rel is None:
                base_rel = release(alternative.fit, prepared, release_config, census_sink=census_sink)
                direct_cache[alt_obs_key] = base_rel
            else:
                direct_calls = np.where(base_rel.calls >= 0, alternative.fit.panel, -1).astype(np.int8)
                base_rel = replace(base_rel, calls=direct_calls)
            own = (
                release_with_witness(alternative.fit, base_rel, release_config, context=context, witness=task.witness)
                if has_ctx
                else base_rel
            )
        else:
            own = release(
                alternative.fit,
                prepared,
                release_config,
                context=context,
                witness=task.witness,
                census_sink=census_sink,
            )
        if has_ctx and getattr(own, "context_cells", 0) > 0:
            rescued_a = _rescued_cells(own, release_config.min_supporters)
        else:
            rescued_a = np.zeros(own.calls.shape, dtype=np.bool_)
        # Each fit still has its own row labels here. The consensus below can merge
        # indistinguishable founders and sort them into a different order.
        own_panel = local_panel(task.block, task.site_start, task.positions, task.kept, alternative.fit, own)
        if near:
            own_panel = _blend_near_alternatives_probability(own_panel, alternative, near, tolerance)
        released.append((alternative.fit.panel, own_panel, rescued_a))
    m = len(released)
    representative = released[0][1]
    k, length = representative.calls.shape
    kept_mask = np.asarray(representative.kept, dtype=np.bool_)
    slots = np.max(np.vstack([panel.unknown_slots for _fitted, panel, _rescued in released]), axis=0).astype(np.int8)
    if k == 0:
        return (
            replace(
                representative,
                unknown_slots=slots,
                unknown_mass=unknown_copy_mass(slots, representative.has_depth),
            ),
            0,
            0,
        )

    parent = list(range(m * k))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    for a in range(m):
        fitted_a = released[a][0]
        off_a = a * k
        for b in range(a + 1, m):
            fitted_b = released[b][0]
            off_b = b * k
            matches = align_tied_rows(fitted_a, fitted_b)
            for i, js in enumerate(matches):
                u = off_a + i
                for j in js:
                    _union(u, off_b + j)

    components: dict[int, list[tuple[int, int]]] = {}
    for a in range(m):
        off_a = a * k
        for i in range(k):
            root = _find(off_a + i)
            components.setdefault(root, []).append((a, i))

    calls = np.full((k, length), -1, dtype=np.int8)
    alt_probability = np.full((k, length), 0.5, dtype=np.float64)
    mean_probability = np.full((k, length), 0.5, dtype=np.float64)  # the row order's second key only
    support = np.zeros((k, length), dtype=np.float64)
    withheld_rows = 0
    surviving_witnessed = 0
    out_idx = 0
    for members in components.values():
        # Every optimal matching is a bijection, so each component contains m_c rows from each panel.
        m_c = len(members) // m
        lat_stack = np.asarray([released[a][0][i] for a, i in members])
        call_stack = np.asarray([released[a][1].calls[i, kept_mask] for a, i in members], dtype=np.int8)
        prob_stack = np.asarray([released[a][1].alt_probability[i, kept_mask] for a, i in members], dtype=np.float64)
        sup_stack = np.asarray([released[a][1].support[i, kept_mask] for a, i in members], dtype=np.float64)
        rescued_stack = np.asarray([released[a][2][i] for a, i in members], dtype=np.bool_)
        latent_agreed = np.all(lat_stack == lat_stack[0:1], axis=0)
        call_agreed = latent_agreed & (call_stack[0] >= 0) & np.all(call_stack == call_stack[0:1], axis=0)
        if np.any(~latent_agreed):
            withheld_rows += m_c
        surviving_witnessed += m_c * int(np.count_nonzero(call_agreed & np.any(rescued_stack, axis=0)))
        comp_calls = np.where(call_agreed, call_stack[0], -1).astype(np.int8)
        comp_prob = np.where(latent_agreed, _least_confident(prob_stack), 0.5)
        comp_sup = np.where(latent_agreed, np.min(sup_stack, axis=0), 0.0)
        # Sort along axis 0 before averaging so the tie-break key is invariant to panel/row order.
        comp_mean = np.where(latent_agreed, np.mean(np.sort(prob_stack, axis=0), axis=0), 0.5)
        for _ in range(m_c):
            calls[out_idx, kept_mask] = comp_calls
            alt_probability[out_idx, kept_mask] = comp_prob
            support[out_idx, kept_mask] = comp_sup
            mean_probability[out_idx, kept_mask] = comp_mean
            out_idx += 1
    order = np.lexsort(np.vstack([mean_probability.T[::-1], calls.T[::-1]])) if (k > 1 and length > 0) else np.arange(k)
    return (
        replace(
            representative,
            calls=np.ascontiguousarray(calls[order]),
            alt_probability=np.ascontiguousarray(alt_probability[order]),
            support=np.ascontiguousarray(support[order]),
            unknown_slots=slots,
            unknown_mass=unknown_copy_mass(slots, representative.has_depth),
        ),
        int(withheld_rows),
        int(surviving_witnessed),
    )


def _consensus_panel(
    task, outcome, path_release, alternatives, prepared, release_config, context=None, *, census_sink=None, reverse: bool = False
):
    """The LocalPanel released for tied alternative panels, and the count of founder rows with
    any latent tie disagreement."""
    panel, withheld_rows, _surviving = _consensus_panel_with_witness(
        task, outcome, path_release, alternatives, prepared, release_config, context, census_sink=census_sink, reverse=reverse
    )
    return panel, withheld_rows


def _apply_incumbent_tie_mask(
    fresh: LocalPanel,
    fit: PathFit,
    path_release: PathRelease,
    incumbent_panel: LocalPanel,
    prepared: PreparedBlock,
    release_config,
    context: ContextFounders | None,
    witness: np.ndarray | None,
    incumbent_withheld_by_ties: int = 0,
    *,
    direct_release: PathRelease | None = None,
) -> tuple[LocalPanel, int, int]:
    """Apply a retained tie-withheld incumbent panel's consensus conservatism and withholding mask onto a
    freshly released LocalPanel without carrying stale context witnesses or discarding fresh witnesses on
    non-tied sites. Returns ``(masked_panel, withheld_by_ties, surviving_context_witnessed)``."""
    k, length = fresh.calls.shape
    kept_mask = np.asarray(fresh.kept, dtype=np.bool_)
    n_kept = int(np.count_nonzero(kept_mask))
    if k == 0 or incumbent_panel.calls.shape != (k, length):
        return fresh, 0, int(path_release.context_cells)
    inc_calls_kept = incumbent_panel.calls[:, kept_mask]
    inc_prob_kept = incumbent_panel.alt_probability[:, kept_mask]
    inc_sup_kept = incumbent_panel.support[:, kept_mask]
    inc_tie_withheld = (inc_calls_kept < 0) & (inc_prob_kept == 0.5) & (inc_sup_kept == 0.0)
    # Align against consensus MAP alleles derived from (calls, alt_probability) so low-support blocks
    # whose non-tied calls are -1 (prob != 0.5) still disambiguate founders cleanly (0/1-swap & mirror equivariant).
    inc_map_kept = np.where(
        inc_calls_kept >= 0,
        inc_calls_kept,
        np.where(inc_prob_kept > 0.5, 1, np.where(inc_prob_kept < 0.5, 0, -1)),
    ).astype(np.int8)
    aligned = align_tied_rows(fit.panel, inc_map_kept)
    calls = fresh.calls.copy()
    alt_probability = fresh.alt_probability.copy()
    support = fresh.support.copy()
    fresh_neutral = (
        (fresh.calls[:, kept_mask] < 0)
        & (fresh.alt_probability[:, kept_mask] == 0.5)
        & (fresh.support[:, kept_mask] == 0.0)
    )
    direct = direct_release
    if direct is None and np.any(inc_calls_kept < 0):
        direct = release(fit, prepared, release_config)
    min_call_prob = float(release_config.min_call_probability)
    withheld_mask = np.zeros((k, n_kept), dtype=np.bool_)
    withheld_calls_mask = np.zeros((k, n_kept), dtype=np.bool_)
    effective_mask = np.zeros((k, n_kept), dtype=np.bool_)
    for i, matches in enumerate(aligned):
        row_mask = (
            np.ones(n_kept, dtype=np.bool_)
            if not matches
            else np.any(inc_tie_withheld[list(matches)], axis=0)
        )
        withheld_mask[i] = row_mask
        call_disagreed = np.zeros(n_kept, dtype=np.bool_)
        under_confident = np.zeros(n_kept, dtype=np.bool_)
        if matches:
            m_idx = list(matches)
            # Preserve consensus posterior and support conservatism on latent-agreed sites (never leaks witnesses).
            prob_stack = np.vstack([alt_probability[i, kept_mask][None, :], inc_prob_kept[m_idx]])
            clamped_prob = _least_confident(prob_stack)
            alt_probability[i, kept_mask] = clamped_prob
            support[i, kept_mask] = np.minimum(support[i, kept_mask], np.min(inc_sup_kept[m_idx], axis=0))
            if direct is not None:
                # Preserve tie-withheld abstention on direct-called sites where a tied peer withheld,
                # while leaving fresh witness rescues on low-support (direct.calls < 0) non-tied sites intact.
                call_disagreed = (~row_mask) & np.any(inc_calls_kept[m_idx] < 0, axis=0) & (direct.calls[i] >= 0)
                if np.any(call_disagreed):
                    calls[i, kept_mask] = np.where(call_disagreed, -1, calls[i, kept_mask])
            # Never emit a call (direct or witness-rescued) whose clamped posterior fell below min_call_probability.
            calls_i = calls[i, kept_mask]
            call_prob = np.where(calls_i == 1, clamped_prob, 1.0 - clamped_prob)
            under_confident = (~row_mask) & (calls_i >= 0) & (call_prob < min_call_prob)
            if np.any(under_confident):
                calls[i, kept_mask] = np.where(under_confident, -1, calls_i)
        if np.any(row_mask):
            calls[i, kept_mask] = np.where(row_mask, -1, calls[i, kept_mask])
            alt_probability[i, kept_mask] = np.where(row_mask, 0.5, alt_probability[i, kept_mask])
            support[i, kept_mask] = np.where(row_mask, 0.0, support[i, kept_mask])
        effective_mask[i] = (row_mask & ~fresh_neutral[i]) | call_disagreed | under_confident
        withheld_calls_mask[i] = row_mask | call_disagreed | under_confident
    withheld_rows = int(np.count_nonzero(np.any(effective_mask, axis=1)))
    if withheld_rows == 0 and incumbent_withheld_by_ties > 0 and np.any(withheld_mask):
        withheld_rows = min(k, int(incumbent_withheld_by_ties))
    if incumbent_panel.unknown_slots.shape == fresh.unknown_slots.shape:
        slots = np.maximum(fresh.unknown_slots, incumbent_panel.unknown_slots).astype(np.int8)
        u_mass = unknown_copy_mass(slots, fresh.has_depth)
    else:
        slots = fresh.unknown_slots
        u_mass = fresh.unknown_mass
    masked_panel = replace(
        fresh,
        calls=np.ascontiguousarray(calls),
        alt_probability=np.ascontiguousarray(alt_probability),
        support=np.ascontiguousarray(support),
        unknown_slots=slots,
        unknown_mass=u_mass,
    )
    surviving_witnessed = int(path_release.context_cells)
    if surviving_witnessed > 0 and context is not None and witness is not None and len(context):
        rescued_mask = _rescued_cells(path_release, release_config.min_supporters)
        surviving_witnessed = int(np.count_nonzero(rescued_mask & ~withheld_calls_mask))
    return masked_panel, withheld_rows, surviving_witnessed


def _searched_starts(starts, prepared, config, memo, context, ties, reverse, census_sink) -> list:
    """The starts a block searches: with several, the fitted starts' selection objectives decide (the best tie
    class, fewer founders inside it, a stated prior), one search per distinct fitted panel."""
    if len(starts) <= 1:
        return starts
    if len(starts) > SEARCH_MAX_STARTS:
        # Prefer fewer-founder starts before deterministic key tie-break (D04-30).
        keyed = []
        for panel in starts:
            rows, mass = canonical_start(panel)
            keyed.append((len(rows), conv_key((rows.astype(np.int8).tobytes(), mass.tobytes()), reverse=reverse), panel))
        keyed.sort(key=lambda item: (item[0], item[1]))
        starts = [item[2] for item in keyed[:SEARCH_MAX_STARTS]]
        ties.note("ls.start.set.overflow", inside_tie=True)
    tolerance = config.search.decision_tolerance
    fits = [
        fitted_start(start, prepared, config.search, memo, context, reverse=reverse, census_sink=census_sink)
        for start in starts
    ]
    values = [selection_objective(fit, context) for fit in fits]
    classes = tie_classes(
        values,
        tolerance,
        descending=True,
        motion=DECISION_MOTION,
        reverse=fixed_policy("selection.start.set", tolerance, reverse=reverse).reverse,
    )
    best = winning_members(classes, values)
    fewest = min(len(fits[n].panel) for n in best)
    distinct: dict[tuple[bytes, bytes], tuple[float, np.ndarray]] = {}
    for n in best:
        if len(fits[n].panel) == fewest:
            key = (fits[n].panel.tobytes(), fits[n].frequencies.tobytes())
            prev = distinct.get(key)
            if prev is None or values[n] > prev[0]:
                distinct[key] = (float(values[n]), starts[n])
    if len(distinct) > SEARCH_MAX_STARTS:
        ranked_keys = sorted(
            distinct,
            key=lambda key: (-distinct[key][0], conv_key(key, reverse=reverse)),
        )[:SEARCH_MAX_STARTS]
        searched = [distinct[key][1] for key in sorted(ranked_keys)]
        ties.note("ls.start.set.overflow", inside_tie=True)
    else:
        searched = [distinct[key][1] for key in sorted(distinct)]
    ties.note(
        "ls.start.set", inside_tie=len(searched) > 1, wide=classes.wide_classes, boundary=len(classes.boundary_gaps)
    )
    return searched


_BLOCK_KEY_SEP = "|blk:"
_NEAR_KEY_SEP = "|near:"


def near_taper_key(outcome: SearchOutcome | None) -> str | None:
    """Inputs that justify carrying the preceding panel's near-tie probabilities."""
    if outcome is None:
        return None
    return outcome.input_key.partition(_NEAR_KEY_SEP)[2] or None


def _extract_block_key(input_key: str) -> str | None:
    _base, sep, rest = input_key.partition(_BLOCK_KEY_SEP)
    return rest if sep else None


def _stamp_block_key(outcome: SearchOutcome, block_key: str) -> SearchOutcome:
    base = outcome.input_key.partition("|")[0]
    return replace(outcome, input_key=f"{base}{_BLOCK_KEY_SEP}{block_key}")


def _proposal_set_digest(proposal_panels: tuple) -> tuple[str, ...]:
    """Order-preserving digest of distinct normalized proposal panels (all-uncalled rows dropped,
    rows canonically sorted so duplicate panels and row permutations produce identical keys)."""
    seen: set[str] = set()
    digests: list[str] = []
    for panel in proposal_panels:
        arr = np.asarray(panel, dtype=np.int8)
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        informative = (arr >= 0).any(axis=1)
        if not np.any(informative):
            continue
        norm = np.ascontiguousarray(arr[informative], dtype=np.int8)
        order = canonical_order(norm)
        digest = array_digest(np.ascontiguousarray(norm[order], dtype=np.int8))
        if digest not in seen:
            seen.add(digest)
            digests.append(digest)
    return tuple(digests)


def _block_round_input_key(
    task: BlockTask,
    prepared: PreparedBlock,
    settings: tuple[SelectionParameters, DiscoveryParameters, float, float],
    context: ContextFounders | None,
    incumbent_fit: PathFit,
    cohort: np.ndarray | None,
    reverse: bool,
) -> str:
    """Exact digest of a context round's candidate-bank + search + hysteresis inputs."""
    config, discovery_config, redraw_rate, unknown_mass = settings
    return json_digest(
        {
            "version": "selection-block-v2",
            "search_key_version": SEARCH_INPUT_KEY_VERSION,
            "batch_start_round": BATCH_START_ROUND,
            "caps": {
                "merge_exact_codes_per_round": MERGE_EXACT_CODES_PER_ROUND,
                "snap_max_iterations": SNAP_MAX_ITERATIONS,
                "batch_trial_max_steps": BATCH_TRIAL_MAX_STEPS,
                "batch_snaps_max_steps": BATCH_SNAPS_MAX_STEPS,
                "batch_snaps_max_calls": BATCH_SNAPS_MAX_CALLS,
                "bank_completion_row_factor": BANK_COMPLETION_ROW_FACTOR,
                "bank_max_rows_factor": BANK_MAX_ROWS_FACTOR,
                "bank_max_rows_floor": BANK_MAX_ROWS_FLOOR,
                "bank_fit_k_factor": BANK_FIT_K_FACTOR,
                "bank_fit_k_extra": BANK_FIT_K_EXTRA,
                "bank_tie_set_cap": BANK_TIE_SET_CAP,
                "bank_max_sources": BANK_MAX_SOURCES,
                "search_max_starts": SEARCH_MAX_STARTS,
                "race_min_starts": RACE_MIN_STARTS,
                "race_probe_iterations": RACE_PROBE_ITERATIONS,
                "race_keep": RACE_KEEP,
                "search_growth": SEARCH_GROWTH,
            },
            "search_round_backstop": (
                int(config.search.round_backstop(len(incumbent_fit.panel))),
                tuple(int(config.search.round_backstop(k)) for k in (1, 2, 4, 8, 16, 32)),
                "bounded_by_start_k",
            ),
            "bank_round_backstop": (
                int(config.bank.round_backstop(len(incumbent_fit.panel))),
                tuple(int(config.bank.round_backstop(k)) for k in (1, 2, 4, 8, 16, 32)),
            ),
            "reverse": bool(reverse),
            "latent": array_digest(np.asarray(task.latent, dtype=np.int64)),
            "alternatives": tuple(array_digest(np.asarray(panel, dtype=np.int64)) for panel in task.alternatives),
            "proposals": _proposal_set_digest(task.proposals),
            "incumbent_panel": array_digest(incumbent_fit.panel),
            "incumbent_frequencies": array_digest(incumbent_fit.frequencies),
            "context": context_digest(context, prepared.site_frequency),
            "gl": array_digest(prepared.gl),
            "observed": array_digest(prepared.observed),
            "rates": array_digest(prepared.rates),
            "intervals": array_digest(np.asarray(task.intervals, dtype=np.float64)),
            "site_frequency": array_digest(prepared.site_frequency),
            "cohort": None if cohort is None else array_digest(np.asarray(cohort, dtype=np.float64)),
            "redraw_rate": float(redraw_rate),
            "unknown_mass": float(unknown_mass),
            "search": config.search,
            "bank": config.bank,
            "discovery": discovery_config,
        }
    )


def select_block(
    task: BlockTask,
    likelihoods: np.ndarray,
    observed: np.ndarray,
    settings: tuple[SelectionParameters, DiscoveryParameters, float, float],
    *,
    reverse: bool,
    cohort: np.ndarray | None = None,
    census_sink=None,
    threads: int | Callable[[], int] = 1,
    progress: Progress | None = None,
    load_memo: Callable[[], SelectionMemo] | None = None,
) -> BlockSelection:
    """Select one block's panel (``likelihoods``/``observed``: its discovery-site columns). ``threads``: an int,
    or the caller's live share re-read at the block's lane boundaries.

    ``progress``: the block's partial-progress capability (core.progress). Its "block" frame holds everything the
    block computed before and between its searches (the candidate bank and starts, the searched starts, the tie
    counter, the likelihood memo with its hit counts and the completed searches' outcomes); search_panel adds
    its own round state. A resumed block continues from the saved frames and publishes the records the
    uninterrupted block would have published."""
    # (selection parameters, discovery parameters, the copying rate per Morgan, the contig's estimate of the unexplained
    # copy's mass: contracts.discovery.UnexplainedCopyEstimate)
    config, discovery_config, redraw_rate, unknown_mass = settings
    prepared = PreparedBlock(
        likelihoods,
        observed,
        task.intervals,
        redraw_rate,
        unknown_mass,
        threads=threads,
        block_id=task.label or str(task.block),
        cohort=cohort,
    )
    incumbent = task.incumbent
    census_key = task.label or None
    census_active = census_key is not None and census_enabled(sink=census_sink)
    context = None if task.founders is None else ContextFounders(task.founders, site_frequency=prepared.site_frequency)
    tolerance = config.search.decision_tolerance
    is_context_round = bool(_proposal_set_digest(task.proposals)) or task.founders is not None
    block_key = (
        _block_round_input_key(task, prepared, settings, context, incumbent.fit, cohort, reverse)
        if is_context_round and incumbent is not None
        else None
    )
    saved = None if progress is None else progress.take("block")
    reuse_block = (
        saved is None
        and block_key is not None
        and not census_active
        and incumbent is not None
        and _extract_block_key(incumbent.input_key) == block_key
    )
    near = ()
    carry_near = False
    if reuse_block:
        assert incumbent is not None
        ties = TieCounter()
        starts: list = []
        searched: list = []
        bank_summary = None
        attempted = replace(incumbent, search_start="reused", trace=(), work=(("reused_previous_block", 1),))
        alternatives: list = []
        retained = True
        incumbent_margin: float | None = 0.0
        outcome = incumbent
        memo_hits = MemoHits()
        if task.keep_memo:
            incoming_memo = task.memo if task.memo is not None else (None if load_memo is None else load_memo())
            memo_out = (
                LikelihoodMemo(incoming_memo).state(keep_context_free=context is None)
                if incoming_memo is not None
                else SelectionMemo()
            )
        else:
            memo_out = None
    else:
        if saved is not None:
            ties, starts, bank, bank_summary = saved["ties"], saved["starts"], saved["bank"], saved["bank_summary"]
            memo, searched, outcomes = saved["memo"], list(saved["searched"]), list(saved["outcomes"])
            if len(searched) > SEARCH_MAX_STARTS:
                done_count = len(outcomes)
                if done_count >= SEARCH_MAX_STARTS:
                    trimmed = len(searched) > done_count
                    searched = searched[:done_count]
                else:
                    room = SEARCH_MAX_STARTS - done_count
                    tail = searched[done_count:]
                    trimmed = len(tail) > room
                    if trimmed:
                        kept_tail = tail[-room:] if reverse_conventions(reverse) else tail[:room]
                        searched = searched[:done_count] + kept_tail
                if trimmed:
                    ties.note("ls.start.set.overflow", inside_tie=True)
        else:
            ties, outcomes = TieCounter(), []
            incoming_memo = task.memo if task.memo is not None else (None if load_memo is None else load_memo())
            memo = LikelihoodMemo(incoming_memo)
            starts, bank, bank_summary = candidate_bank(
                likelihoods,
                observed,
                task.latent,
                task.proposals,
                discovery_config,
                config.bank,
                incumbent_panel=None if incumbent is None else incumbent.fit.panel,
                ties=ties,
                census_key=census_key,
                alternatives=task.alternatives,
                reverse=reverse,
                cohort=cohort,
                # Map coordinates of the block's discovery sites from the gaps between them.
                bin_reset=bin_reset(np.concatenate(([0.0], np.cumsum(task.intervals))), discovery_config),
                intervals=np.asarray(task.intervals, dtype=np.float64),
                census_sink=census_sink,
                unknown_mass=unknown_mass,
                # The live source, not a count read now: the bank's fixed-K kernels re-read the task's share (and so
                # its kernel team) at their own boundaries as sibling blocks finish.
                threads=threads,
                prepared=prepared,
                redraw_rate=redraw_rate,
                ll_cache=memo.scores,
            )
            searched = _searched_starts(starts, prepared, config, memo, context, ties, reverse, census_sink)

        def block_state():
            return dict(
                ties=ties,
                starts=starts,
                bank=bank,
                bank_summary=bank_summary,
                memo=memo,
                searched=searched,
                outcomes=tuple(outcomes),
            )

        block_max_founders = search_peak_founders(_founders(task))
        with progress_frame(progress, "block", block_state):
            for n in range(len(outcomes), len(searched)):
                outcomes.append(
                    search_panel(
                        searched[n],
                        bank,
                        prepared,
                        config.search,
                        incumbent=incumbent,
                        founders=context,
                        memo=memo,
                        ties=ties,
                        census_key=census_key if n == 0 or census_key is None else f"{census_key}/s{n}",
                        reverse=reverse,
                        census_sink=census_sink,
                        progress=progress,
                        max_founders=block_max_founders,
                    )
                )
        attempted, alternatives = _best_outcome(outcomes, tolerance, ties, reverse=reverse)
        retained = False
        incumbent_margin = None
        if incumbent is not None:
            # Keep-incumbent rule (hysteresis): the new search replaces the previous round's outcome
            # only when it beats it by more than the decision tolerance (both under this round's
            # context code).
            incumbent_objective = selection_objective(incumbent.fit, context)
            incumbent_margin = float(attempted.selection_objective - incumbent_objective)
            tolerance = config.search.decision_tolerance
            retained = not improves(attempted.selection_objective, incumbent_objective, tolerance)
            ties.note(
                "ls.keep_incumbent",
                inside_tie=bool(
                    abs(incumbent_margin) <= tolerance and not np.array_equal(attempted.fit.panel, incumbent.fit.panel)
                ),
                boundary=int(abs(abs(incumbent_margin) - tolerance) <= BOUNDARY_GUARD * DECISION_MOTION),
            )
            if census_active:
                census(
                    "ls.keep",
                    f"{census_key}/keep",
                    (-incumbent_objective, -attempted.selection_objective),
                    sink=census_sink,
                )
        outcome = incumbent if retained else attempted
        assert outcome is not None
        # Near ties belong to this search. Retention must not sharpen the same
        # winning fit, or carry a runner-up across a change of context.
        if len(outcomes) > 1 and (
            not retained or np.array_equal(outcome.fit.panel, attempted.fit.panel)
            or any(np.array_equal(outcome.fit.panel, alt.fit.panel) for alt in alternatives)
        ):
            near = _near_outcomes(outcomes, outcome, alternatives, tolerance)
        # LS14 can pre-empt an inferior start with the incumbent. Losing
        # that runner-up is not new evidence for a sharper probability.
        # Only a single-winner panel has the same row frame as its fit.
        carry_near = (
            retained and not alternatives and not task.incumbent_withheld_by_ties
            and task.incumbent_panel is not None and block_key is not None
            and near_taper_key(incumbent) == block_key
            and any(o.search_start == "incumbent" for o in outcomes)
        )
        if near_taper_key(outcome) is not None:
            outcome = replace(outcome, input_key=outcome.input_key.partition(_NEAR_KEY_SEP)[0])
        if near or carry_near:
            # A taper key authorises probability reuse only. Re-run the
            # search so a genuinely changed set of alternatives can win.
            base = outcome.input_key.partition("|")[0]
            if is_context_round and not alternatives and not (retained and task.incumbent_withheld_by_ties):
                key = block_key if retained else _block_round_input_key(
                    task, prepared, settings, context, outcome.fit, cohort, reverse
                )
                base = f"{base}{_NEAR_KEY_SEP}{key}"
            outcome = replace(outcome, input_key=base)
        elif is_context_round and not alternatives:
            bank_budget_bound = (bank_summary is not None and bank_summary.budget_bound) or any(
                entry.inside_tie > 0
                and entry.kind.endswith(".overflow")
                and (entry.kind.startswith("ls.bank.") or entry.kind == "ls.start.set.overflow")
                for entry in ties.record().entries
            )
            if retained and block_key is not None:
                outcome = _stamp_block_key(outcome, block_key)
            elif (
                not retained
                and outcome.fit.converged
                and len(searched) == 1
                and not bank_budget_bound
                and not outcome.round_backstop
                and not any(name.endswith("backstop") and count for name, count in outcome.work)
            ):
                bank_row_set = {row.tobytes() for row in bank}
                outcome_rows_set = {row.tobytes() for row in outcome.fit.panel}
                l2_k_ref = max(len(task.latent), len(outcome.fit.panel))
                l2_bank_cap = max(BANK_MAX_ROWS_FLOOR, BANK_MAX_ROWS_FACTOR * max(1, l2_k_ref))
                if len(bank) <= l2_bank_cap and outcome_rows_set <= bank_row_set:
                    # candidate_bank(l2) always retains task.latent, starts, and the new incumbent (outcome);
                    # rows from complete_proposals or alternatives not selected by _bank_search are dropped.
                    l2_bank_rows = (
                        {row.tobytes() for row in np.asarray(task.latent, dtype=np.int64)}
                        | {row.tobytes() for s in starts for row in np.asarray(s, dtype=np.int64)}
                        | outcome_rows_set
                    )
                    inc_rows_covered = incumbent is None or all(
                        row.tobytes() in l2_bank_rows for row in incumbent.fit.panel
                    )
                    if inc_rows_covered:
                        next_block_key = _block_round_input_key(
                            task, prepared, settings, context, outcome.fit, cohort, reverse
                        )
                        outcome = _stamp_block_key(outcome, next_block_key)
        memo_hits = MemoHits(**memo.hits)
        memo_out = memo.state(keep_context_free=context is None) if task.keep_memo else None
    assert outcome is not None
    # Context snaps decided inside a tie class (by content), for the selected fit.
    ties.note("ls.snap.tie", inside_tie=bool(getattr(outcome.fit, "snap_ties", 0)))
    # The direct release statistics depend only on (panel, frequencies, prepared), independent of
    # context witnesses. Whenever incumbent_release is a direct release (context_cells == 0) of the
    # same (panel, frequencies), reuse it and apply O(K*L) context-witness rescue directly.
    reuse = (
        incumbent is not None
        and task.incumbent_release is not None
        and not census_active
        and getattr(task.incumbent_release, "context_cells", 0) == 0
        and (
            context is None
            or task.witness is None
            or not len(context)
            or getattr(task.incumbent_release, "direct_support", None) is not None
        )
        and np.array_equal(outcome.fit.panel, incumbent.fit.panel)
        and np.array_equal(outcome.fit.frequencies, incumbent.fit.frequencies)
    )
    path_release = (
        release_with_witness(outcome.fit, task.incumbent_release, config.release, context=context, witness=task.witness)
        if reuse
        else release(
            outcome.fit,
            prepared,
            config.release,
            ties=ties,
            census_key=census_key,
            context=context,
            witness=task.witness,
            census_sink=census_sink,
        )
    )
    assert path_release is not None
    panel = local_panel(task.block, task.site_start, task.positions, task.kept, outcome.fit, path_release)
    withheld_by_ties = 0
    context_witnessed_count = int(path_release.context_cells)
    consensus = bool(alternatives) and (
        not retained or any(np.array_equal(outcome.fit.panel, alt.fit.panel) for alt in alternatives)
    )
    # Taper a fresh posterior exactly once. The incumbent mask below may
    # further limit confidence, but must not be a new input to the blend.
    if near and not consensus:
        panel = _blend_near_alternatives_probability(panel, outcome, near, tolerance)
    if carry_near:
        assert task.incumbent_panel is not None
        panel = replace(panel, alt_probability=_least_confident(
            (panel.alt_probability, task.incumbent_panel.alt_probability)
        ))
    if consensus:
        panel, withheld_by_ties, context_witnessed_count = _consensus_panel_with_witness(
            task, outcome, path_release, alternatives, prepared, config.release, context,
            census_sink=census_sink, reverse=reverse, near=near, tolerance=tolerance,
        )
    elif retained and task.incumbent_panel is not None and task.incumbent_withheld_by_ties:
        if reuse and task.witness is None and not near:
            panel = task.incumbent_panel
            withheld_by_ties = int(task.incumbent_withheld_by_ties)
        else:
            panel, withheld_by_ties, context_witnessed_count = _apply_incumbent_tie_mask(
                panel,
                outcome.fit,
                path_release,
                task.incumbent_panel,
                prepared,
                config.release,
                context,
                task.witness,
                int(task.incumbent_withheld_by_ties),
                direct_release=task.incumbent_release if reuse else None,
            )
    tie_counts = {
        entry.kind: {name: getattr(entry, name) for name in ("decisions", "inside_tie", "wide", "boundary")}
        for entry in ties.record().entries
    }
    summary = SelectionSummary(
        incumbent_retained=bool(retained),
        release_reused=bool(reuse),
        bank=bank_summary,
        attempted_objective=float(attempted.fit.objective),
        selection_objective=float(selection_objective(outcome.fit, context)),
        search_start=attempted.search_start,
        search_rounds=len(attempted.trace),
        start_was_incumbent_panel=bool(attempted.start_was_incumbent_panel),
        incumbent_margin=incumbent_margin,
        round_backstop=bool(attempted.round_backstop),
        update_backstop=bool(outcome.fit.update_backstop),
        trajectory_best=bool(outcome.fit.selected == "trajectory_best"),
        context_snaps=int(getattr(outcome.fit, "context_snaps", 0)),
        context_founders=None if context is None else len(context),
        free_rows=len(outcome.fit.panel) if context is None else context.free(outcome.fit.panel),
        tie_events=ties.record(),
        starts=len(starts),
        searched_starts=len(searched),
        tied_alternatives=len(alternatives),
        withheld_by_ties=withheld_by_ties,
        # Context-witness rescues surviving consensus and incumbent tie-masking.
        context_witnessed=context_witnessed_count,
        cut_overflow=sum(
            int(tie_counts.get(f"ls.rank.{kind}.overflow", {}).get("inside_tie", 0))
            for kind in ("drop", "merge", "add")
        ),
        memo_hits=memo_hits,
    )
    return BlockSelection(
        index=task.index,
        panel=panel,
        outcome=outcome,
        release=path_release,
        memo=memo_out,
        summary=summary,
    )


def _memo_bytes(memo, sites, founders) -> int:
    """Approximate bytes of a block's likelihood memo state (bit-packed fits, scores, bounds)."""
    if not memo:
        return 0
    panel = founders * -(-int(sites) // 8) + 640
    return len(memo.fits) * panel + len(memo.scores) * 160 + len(memo.bounds) * (4 * founders * founders + 200)


def _founders(task: BlockTask) -> int:
    """The largest panel a block task starts from (latent, proposals or incumbent)."""
    return max(
        [len(task.latent), *(len(panel) for panel in task.proposals), *(len(panel) for panel in task.alternatives)]
        + ([len(task.incumbent.fit.panel)] if task.incumbent is not None else [])
    )


def block_task_bytes(task: BlockTask, samples: int, *, threads: int | None = None) -> int:
    """Planned peak additional bytes of one block's selection in a pool worker: the block's GL
    slice, emission tables and lane layouts, trajectories and lane statistics for the largest panel the
    search may reach (one lane block per thread; planned for a thread per lane block, the most a
    task can claim), the release E-step's batch rows, the candidate bank's discovery workspace
    (context rounds) and the incoming likelihood memo (and its growth). Private worker residence is
    planned and held separately for the pool's lifetime."""
    sites = len(task.columns)
    n_samples = max(0, int(samples))
    planned_threads = max(1, -(-n_samples // LANE_WIDTH)) if threads is None else max(1, int(threads))
    peak = search_peak_founders(_founders(task))
    data = 232 * n_samples * sites
    trajectories = workspace_bytes(sites, peak, threads=planned_threads)
    release = (4 * RELEASE_SAMPLE_BATCH + 1) * 8 * (peak + 1) * sites
    bank = search_bytes(n_samples, sites, peak, threads=planned_threads) if task.proposals else 0
    return TASK_WORKSPACE_BASE_BYTES + data + trajectories + release + bank + 2 * _memo_bytes(task.memo, sites, peak)


def _reflect_outcome(outcome: SearchOutcome) -> SearchOutcome:
    """Complement alleles back to input coding without re-sorting rows, preserving canonical-frame row identity
    under REF/ALT exchange (matching discovery and keeping downstream Viterbi/track tie-breaking equivariant)."""
    fit = outcome.fit
    probability = fit.allele_probability
    return replace(
        outcome,
        fit=replace(
            fit,
            panel=np.ascontiguousarray(1 - fit.panel),
            allele_probability=None if probability is None else np.ascontiguousarray(1.0 - probability),
        ),
    )


def select_task(
    block: BlockTask,
    likelihoods: np.ndarray | CodedLikelihoods,
    observed: np.ndarray | PairArray,
    settings: tuple[SelectionParameters, DiscoveryParameters, float, float],
    *,
    cohort: np.ndarray | None,
    outlier_rate: float,
    allele_misread: float = 0.0,
    reverse: bool,
    search_alleles_reversed: bool = False,
    census_sink=None,
    threads: int | Callable[[], int] = 1,
    progress: Progress | None = None,
    load_memo: Callable[[], SelectionMemo] | None = None,
) -> BlockSelection:
    """Select a block from immutable contig arrays, making a private missing-neutral evidence copy.

    Inputs are float64[N,L,3] GL and bool[N,L] observed. Only columns in block.columns
    are read. Missing cells become the literal uniform value before both fitting and
    input-key construction. Mutates no input; shape/index failures propagate.
    ``cohort`` float32[N, L, 2] (the contig's leave-one-out genotype laws) and ``outlier_rate`` (the run's rate before the
    calibration barrier): every genotype law of the block is scored against its mixed likelihoods
    (science.shared.observation); 0 scores the likelihoods themselves.
    """
    local_gl = gather_likelihoods(likelihoods, block.columns)
    if outlier_rate > 0.0 or allele_misread > 0.0:
        if cohort is None:
            raise InvariantError("a block scored with outliers needs its sites' cohort genotype frequencies")
        local_gl = mix_likelihoods(local_gl, background_likelihoods(local_gl, cohort[:, block.columns]), outlier_rate, allele_misread)
    local_observed = np.asarray(observed[:, block.columns], dtype=bool, order="C")
    local_gl[~local_observed] = 1.0 / 3.0
    # The unexplained copy's law of the bank's fixed-K refits (science.shared.misfit), in the block's allele frame.
    local_cohort = None if cohort is None else np.ascontiguousarray(cohort[:, block.columns], dtype=np.float64)
    if local_cohort is not None and search_alleles_reversed:
        local_cohort = np.ascontiguousarray(local_cohort[..., ::-1])
    # The candidate bank, GEM and consensus release see the same allele-byte
    # order under REF/ALT exchange. The cross-round memo stays in this coding.
    if search_alleles_reversed:
        local_gl = np.ascontiguousarray(local_gl[..., ::-1])
        block = replace(
            block,
            latent=1 - block.latent,
            proposals=tuple(complement_calls(panel) for panel in block.proposals),
            alternatives=tuple(1 - panel for panel in block.alternatives),
            founders=None if block.founders is None else complement_calls(block.founders),
            incumbent=None if block.incumbent is None else _reflect_outcome(block.incumbent),
            incumbent_release=None
            if block.incumbent_release is None
            else replace(block.incumbent_release, calls=complement_calls(block.incumbent_release.calls)),
            incumbent_panel=None
            if block.incumbent_panel is None
            else replace(
                block.incumbent_panel,
                calls=complement_calls(block.incumbent_panel.calls),
                alt_probability=1.0 - block.incumbent_panel.alt_probability,
            ),
        )
    result = select_block(
        block,
        local_gl,
        local_observed,
        settings,
        reverse=reverse,
        cohort=local_cohort,
        census_sink=census_sink,
        threads=threads,
        progress=progress,
        load_memo=load_memo,
    )
    if search_alleles_reversed:
        result = replace(
            result,
            panel=replace(
                result.panel,
                calls=complement_calls(result.panel.calls),
                alt_probability=1.0 - result.panel.alt_probability,
            ),
            outcome=_reflect_outcome(result.outcome),
            release=replace(result.release, calls=complement_calls(result.release.calls)),
        )
    return result
