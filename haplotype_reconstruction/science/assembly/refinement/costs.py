"""Declare dimension-only memory estimates for refinement task admission.

Owns component, fit, proposal, beam and guard working-set models; never changes a
scientific cap, candidate, order or fallback. Method: docs/methods/founder_refinement.md#memory
(RC01/RC20, RS06). Parent tasks reserve all simultaneously live child estimates,
including the fixed exact frontier and the seeded search's dimension-derived arrays.
"""

from __future__ import annotations

import numpy as np

from . import checkpoints
from .parameters import (
    COARSE_WINDOW_MAX,
    COARSE_WINDOW_MIN,
    COUNT_FANOUT_BYTES,
    DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK,
    FAMILY_BYTES,
    FINE_WINDOW_MAX,
    FINE_WINDOW_MIN,
    HYBRID_FRONTIER,
    INTERVAL_SEED_STARTS,
    LONG_CORRECTION_MIN,
    LONG_WINDOW_MAX,
    LONG_WINDOW_MIN,
    PAIR_TABLE_BYTES,
    POLISH_BEAM_WIDTH,
    POLISH_SHARE_MAX_BYTES,
    POLISH_SHARE_MIN_BYTES,
    POLISH_SHARE_TEMPLATE_BYTES,
    SCORE_LEDGER_BYTES,
    SEED_STARTS,
    WINDOW_STORE_MAX_BYTES,
    WINDOW_STORE_MIN_BYTES,
    WINDOW_STORE_TEMPLATE_BYTES,
)
from .objective import SCORE_DOSAGE_BYTES
from .polish_cache import search_store_bytes
from .window import PARTIAL_SITE_BYTES, RESIDENT_BYTES, resident_bytes, window_sites

__all__ = [
    "component_bytes",
    "component_work",
    "component_store_bytes",
    "fit_bytes",
    "traceback_bytes",
    "component_task_bytes",
]


def component_store_bytes(templates: int, founders: int) -> tuple[int, int]:
    """Budgets (bytes) of a component's window-result store and of its shared polish answers.

    Dimension-only: proportional to the number of window templates and K^2 (a count pass
    fits O(K) candidates in each of up to K rounds, each sweep solving every template),
    clamped to [WINDOW_STORE_MIN_BYTES, WINDOW_STORE_MAX_BYTES] and [POLISH_SHARE_MIN_BYTES,
    POLISH_SHARE_MAX_BYTES]. The stage reserves both with the component; they bound
    retention only (eviction recomputes the identical problem)."""
    scale = max(1, int(templates)) * max(1, int(founders)) ** 2
    window = min(WINDOW_STORE_MAX_BYTES, max(WINDOW_STORE_MIN_BYTES, WINDOW_STORE_TEMPLATE_BYTES * scale))
    polish = min(POLISH_SHARE_MAX_BYTES, max(POLISH_SHARE_MIN_BYTES, POLISH_SHARE_TEMPLATE_BYTES * scale))
    return int(window), int(polish)


# Bookkeeping and transients of one component task beyond its arrays (bytes); measured on std_n80 L1-L2 components
# (N = 80): whole-task peaks of 62-310 MiB above the worker's starting RSS, fits and window solves included.
COMPONENT_BASE_BYTES = 64 << 20


def seeded_search_bytes(samples, units, bins, rows, founders):
    """Dimension-only peak storage of one seeded focal solve, in bytes.

    Two gathered emission sets and contexts coexist while relevant samples are
    selected. Restriction scores, validity/taken masks, wishes, forward states
    and suffix covectors remain dimension-derived. O(N (B R K+B Q+B^2)+N W^2
    +W(B+K)) bytes; no live-memory or scientific decision enters this estimate.
    """
    states = founders * (founders + 1) // 2
    emissions = 16 * samples * (bins * rows * founders + bins * states + bins**2)
    flanks = 16 * samples * states * (units + 3)
    restrictions = 64 * (samples + 1) * units * (units + 1)
    covectors = 32 * (units + 1) * (bins + founders)
    endpoints = 24 * (1 + SEED_STARTS + INTERVAL_SEED_STARTS) * units
    return emissions + flanks + restrictions + covectors + endpoints


def _max_block_subbins(surrogate_max_bins_per_block: int) -> int:
    """Upper bound on surrogate bins per block, accounting for the dedicated midpoint slot on even caps."""
    cap = max(1, int(surrogate_max_bins_per_block))
    return cap + (1 if cap % 2 == 0 else 0)


def _panel_partials(panels) -> int:
    """Count kept (when present) sites with at least one uncalled prepared allele across panels."""
    total = 0
    for panel in panels:
        inf = getattr(panel, "inference", None)
        if inf is None:
            continue
        has_uncalled = np.any(inf < 0, axis=0)
        kept = getattr(panel, "kept", None)
        if kept is not None and len(kept) == len(has_uncalled):
            total += int(np.count_nonzero(has_uncalled & np.asarray(kept, np.bool_)))
        else:
            total += int(np.count_nonzero(has_uncalled))
    return total


def component_bytes(
    panels,
    samples,
    *,
    surrogate_max_bins_per_block=DEFAULT_SURROGATE_MAX_BINS_PER_BLOCK,
) -> int:
    """Peak bytes of one component's workspace for the stage memory reservation: its log
    evidence and switch costs (window.py: the resident tables of a small component, 24 S L float64 codes 0-2, the
    partial sites' codes 3-6 and up to COST_ARRAYS float32 cost arrays; for a streaming component one window of the
    count pass's own kernels: each search's window is in its fit_bytes), a component evidence copy
    (12 S L float32, reserved even when a contiguous whole-span view is possible), the binned emissions
    (8 S R_b(R_b + 1)/2 bins_b per block) and the coded leaves (R_b x L_b int16, forward and reversed
    orientation), plus COMPONENT_BASE_BYTES. The fits' message arrays, the window solves and the score tables
    reserve their own bytes (additive estimates); the estimates depend only on component dimensions."""
    sites = sum(panel.sites for panel in panels)
    max_subbins = _max_block_subbins(surrogate_max_bins_per_block)
    block_bins = [min(max(1, panel.sites), max_subbins) for panel in panels]
    emissions = sum(
        8 * samples * (panel.rows * (panel.rows + 1) // 2) * b for panel, b in zip(panels, block_bins, strict=True)
    )
    # The original and reversed coded leaves plus the polish beam's canonical byte keys.
    leaves = sum(panel.rows * (6 * panel.sites + 64) for panel in panels)
    # One more cost array: an evicted array can stay referenced by an active search while its
    # replacement is built.
    # The polish beam's compact ragged per-bin table (8 S sum_b b_b (1 + R_b(R_b + 1)/2),
    # beam.rank_table_ragged), informative flags (S J) and bin resets (8 S J).
    bins = sum(block_bins)
    beam_table = (
        sum(8 * samples * (1 + panel.rows * (panel.rows + 1) // 2) * b for panel, b in zip(panels, block_bins, strict=True))
        + 9 * samples * bins
    )
    partials = _panel_partials(panels)
    tables = resident_bytes(samples, sites, partials)
    if not (tables <= RESIDENT_BYTES):
        width = min(sites, window_sites(samples))
        tables = samples * width * 28 + samples * min(partials, width) * PARTIAL_SITE_BYTES
    return tables + 12 * samples * sites + emissions + leaves + beam_table + COMPONENT_BASE_BYTES


def component_work(samples: int, sites: int, founders: int) -> int:
    """Dimension-based work of one component's count search (samples x sites x K^3): a deletion round
    fits O(K) panels whose message passes cost O(K^2) per sample and site. A ranking and threshold
    quantity, not a time: it orders component tasks and decides which record their fits."""
    return int(samples) * int(sites) * int(founders) ** 3


def fit_bytes(workspace, founders, guarded, cached_boundaries, polish=False):
    """Memory reservation of one fixed-K search: the message arrays its pass holds
    (stored backward values, + counts and the forward history of the guard), temporary proposal
    flanks when checkpointed (ProposalCache holds 16-byte digests, not dense boundary copies), and
    the pass transients per junction (f/g starts and ends of up to 3K candidates, the lookahead and
    backward chain), its streaming window of a large component (window.py; 0 for a resident one),
    plus 32 MiB. Guard traceback scratch is reserved separately during acceptance; it is not
    resident during window proposals. A polish fit's chains and lookahead can span a long repair's
    64 blocks."""
    states = founders * (founders + 1) // 2
    arrays = 4 if guarded else 2
    step = workspace.message_step or checkpoints.stride(founders, workspace.blocks, workspace.samples, guarded)
    ncheck = len(checkpoints.boundaries(workspace.blocks, step))
    # Dense step=1 flanks are zero-copy views; checkpointed passes materialise one temporary flank set.
    if step == 1:
        boundaries = (workspace.blocks + 1) * arrays
    else:
        boundaries = (
            ncheck * arrays
            + cached_boundaries
            + (2 if guarded else 1) * checkpoints.CACHE_SEGMENTS * (min(workspace.blocks, step) + 1)
        )
    if guarded:
        boundaries += 2 * ((workspace.blocks - 1) // 16 + 1)
    samples = workspace.samples
    span = max(48, 64) if polish else 48
    transients = 8 * samples * states * (3 * 3 * founders + 2 * span)
    return 8 * boundaries * samples * states + transients + workspace.windows.window_bytes() + (32 << 20)


def traceback_bytes(samples: int, sites: int, founders: int, threads: int) -> int:
    """Peak working set of one guard's full-width tracing beyond its message arrays.

    guard.path_switch_events allocates 2-tier compact event buffers (cap = min(sites, 64) events
    per sample), so both old/new event tensors, removed events, and shared_savings transition
    arrays scale with ``cap`` (~MiB) rather than full chromosome ``sites`` (tens of GiB). Each
    active thread still holds int8[L, Q] traceback routes, int16[L, K] founder-maximum partners,
    and int64 + float64[L] source/cost vectors, while boundary messages add 64 N Q.
    """
    states = founders * (founders + 1) // 2
    active = min(samples, max(1, threads))
    cap = min(max(1, sites), 64)
    return int((373 * samples + 200) * cap + active * sites * (states + 2 * founders + 16) + 64 * samples * states)


def component_task_bytes(
    panels, samples, founders, config, *, context, cores, incoming=()
) -> int:
    """Parent estimate including simultaneously live child work, from dimensions.

    The count pass only deletes founders, so no panel exceeds the largest root K:
    the incoming K or an alternative root panel's own K. Each declared core may own
    one independent fit, proposal or shadow worker; sequential branch histories share
    these buffers. No free-memory reading or admission result enters a scientific decision.
    """
    blocks = len(panels)
    if blocks < 2 or founders < 2:
        return COMPONENT_BASE_BYTES
    sites = sum(panel.sites for panel in panels)
    partials = _panel_partials(panels)
    resident = resident_bytes(samples, sites, partials) <= RESIDENT_BYTES
    roots = [founders]
    for family in incoming:
        roots.extend(len(panel) for panel in family.get("panels", ()) if len(panel))
    maximum_k = max(roots)
    q = maximum_k * (maximum_k + 1) // 2
    max_subbins = _max_block_subbins(config.surrogate_max_bins_per_block)
    bins = [min(max(1, panel.sites), max_subbins) for panel in panels]
    guarded = context is not None
    step = checkpoints.stride(maximum_k, blocks, samples, guarded)
    checks = len(checkpoints.boundaries(blocks, step))
    # Every distinct proposal flank is at a block boundary (two orientations); ProposalCache keeps digests only.
    cached_boundaries = 2 * (blocks + 1)
    arrays = 4 if guarded else 2
    stored = (
        (blocks + 1) * arrays
        if step == 1
        else checks * arrays
        + cached_boundaries
        + (2 if guarded else 1) * checkpoints.CACHE_SEGMENTS * (min(blocks, step) + 1)
    )
    if guarded:
        stored += 2 * ((blocks - 1) // 16 + 1)
    search = 8 * stored * samples * q + 8 * samples * q * (9 * maximum_k + 128) + (32 << 20)
    fine_bins = [sum(bins[a : min(blocks, a + FINE_WINDOW_MAX)]) for a in range(blocks)]
    maximum_bin = max(bins)
    maximum_units = min(FINE_WINDOW_MAX, blocks)
    maximum_total_bins = max(fine_bins)
    coarse = 0
    maximum_rows = max(panel.rows for panel in panels)
    if context is not None:
        groups, paths = context
        coarse_bins = [sum(bins[a:c]) for a, c in groups]
        maximum_bin = max(maximum_bin, max(coarse_bins))
        maximum_total_bins = max(
            maximum_total_bins, max(sum(coarse_bins[a : a + COARSE_WINDOW_MAX]) for a in range(len(groups)))
        )
        widths = [maximum_k + len(rows) for rows in paths]
        maximum_rows = max(maximum_rows, max(widths))
        coarse = sum(
            sorted(
                (
                    8 * samples * (r * (r + 1) // 2) * b + 16 * samples * q * b
                    for r, b in zip(widths, coarse_bins, strict=True)
                ),
                reverse=True,
            )[:COARSE_WINDOW_MAX]
        )
    proposal = (
        8 * samples * q * (4 * maximum_total_bins + 2 * maximum_units + 1)
        + 20 * samples * (q + maximum_k + maximum_bin + 2) * HYBRID_FRONTIER
        + seeded_search_bytes(samples, maximum_units, maximum_total_bins, maximum_rows, maximum_k)
        + coarse
    )
    width = min(sites, window_sites(samples))
    window = 0 if resident else samples * width * (28 + PARTIAL_SITE_BYTES)
    # Guard traceback runs single-owner per active acceptance pass, not `cores` full-chromosome
    # tracebacks concurrently (A36-08).
    guard = traceback_bytes(samples, sites, maximum_k, cores) if guarded else 0
    # Beam long repairs may span up to LONG_WINDOW_MAX blocks; coarse spans can be larger.
    if config.polish:
        beam_bins = max(maximum_total_bins, max(sum(bins[a : a + LONG_WINDOW_MAX]) for a in range(blocks)))
        beam = 8 * samples * q * (6 * POLISH_BEAM_WIDTH + 12 + beam_bins) + 8 * samples * beam_bins * beam_bins
    else:
        beam = 0
    table = sites * q
    # score_panel uses score_direct (0 pair-table bytes) when sites * Q > PAIR_TABLE_BYTES, and
    # chunks pair_dosages into <= SCORE_DOSAGE_BYTES strips otherwise.
    score_table = min(table, max(q, SCORE_DOSAGE_BYTES)) if table <= PAIR_TABLE_BYTES else 0
    score = 2 * maximum_k * sites + score_table + 8 * samples * q + 8 * samples
    # Import at call time: proposals itself imports seeded_search_bytes above.
    # Admission owns only dimensions; it never creates a proposer or a store.
    from .acceptance import gain_cache_bytes, gain_cache_slots
    from .proposals import window_templates

    templates = window_templates(
        blocks,
        None if context is None else context[0],
        fine_window=FINE_WINDOW_MIN,
        coarse_window=COARSE_WINDOW_MIN,
    )
    polish_stores = (
        max(
            search_store_bytes(
                maximum_k,
                blocks,
                templates,
                long_window=lw,
                long_correction=LONG_CORRECTION_MIN,
            )
            for lw in range(LONG_WINDOW_MIN, LONG_WINDOW_MAX + 1)
        )
        if config.polish
        else 0
    )
    # Every search keeps a standing-offer gain table per pass orientation (acceptance.gain_cache).
    gains = 2 * gain_cache_bytes(gain_cache_slots(len(templates)), samples)
    # Polish stores coexist only across concurrent polish fits (at most alternative_branches, single direction),
    # and guard traceback sits at component level rather than multiplied by `cores` (A36-08).
    polish_total = min(max(1, cores), max(1, int(config.alternative_branches))) * polish_stores
    child = search + window + max(proposal, beam, score) + gains
    # The count driver evaluates shadow families in waves whose TOTAL scratch is
    # bounded by COUNT_FANOUT_BYTES. Charging a full FAMILY_BYTES to every CPU
    # made small components reserve tens of GiB for scratch that cannot coexist.
    # One oversized score is already covered by the per-child score estimate.
    families = min(COUNT_FANOUT_BYTES, max(1, cores) * FAMILY_BYTES)
    # One window-result store and one shared polish-answer store serve every fit of the
    # component (roots, branches, polish); concurrent count histories share them.
    stores = sum(component_store_bytes(len(templates), maximum_k))
    # Count histories that run concurrently (count.count_pass: roots, then one continuation generation, each at most
    # alternative_branches) hold, between their fits, one round's candidate panels and score vectors each; their fits
    # are CPU-share children inside the per-core child reservation and their decisions take turns (one fan-out).
    # Histories at different counts can keep two more switch-cost arrays of a resident component referenced each.
    histories = int(config.alternative_branches) * (
        8 * maximum_k * blocks * (maximum_k + 2)
        + 16 * samples * (maximum_k + 2)
        + (8 * samples * sites if resident else 0)
    )
    # The count rule's founder gate holds one max-path traceback per thread of the component's share while a
    # decision it is asked of runs (decisions take turns; count_rule.founder_gate.working_bytes).
    from ..count_rule.founder_gate import working_bytes as gate_bytes

    gate = gate_bytes(sites, maximum_k, cores)
    return (
        component_bytes(panels, samples, surrogate_max_bins_per_block=config.surrogate_max_bins_per_block)
        + max(1, cores) * child
        + guard
        + polish_total
        + families
        + gate
        # Optional score residence includes Python keys/metadata, not just N
        # floats. One shared ledger serves every concurrent fit and branch.
        + SCORE_LEDGER_BYTES
        + stores
        + histories
    )
