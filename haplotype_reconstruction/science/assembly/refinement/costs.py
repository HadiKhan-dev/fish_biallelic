"""Declare dimension-only memory estimates for refinement task admission.

Owns component, fit, proposal, beam and guard working-set models; never changes a
scientific cap, candidate, order or fallback. Method: docs/methods/founder_refinement.md#memory
(RC01/RC20, RS06). Parent tasks reserve all simultaneously live child estimates,
including the fixed exact frontier and the seeded search's dimension-derived arrays.
"""

from __future__ import annotations

import heapq

import numpy as np

from ..prepared import scoring_alleles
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
    LONG_BEAM_WIDTH,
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
from .window import PARTIAL_SITE_BYTES, RESIDENT_BYTES, WINDOW_SITE_BYTES, indexed_hazard_bytes, resident_bytes, window_sites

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
    and suffix covectors remain dimension-derived. Small-bin windows retain
    O(N B^2) background run tables; large-bin windows (``bins > _RUNS_MAX_BINS``)
    run exact O(N B Q) linear DP with zero ``O(N B^2)`` run storage.
    """
    from .seeded_search import _RUNS_MAX_BINS

    states = founders * (founders + 1) // 2
    runs_term = bins**2 if bins <= _RUNS_MAX_BINS else 0
    emissions = 16 * samples * (bins * rows * founders + bins * states + runs_term)
    flanks = 16 * samples * states * (units + 3)
    restrictions = 64 * (samples + 1) * units * (units + 1)
    covectors = 32 * (units + 1) * (bins + (states if bins > _RUNS_MAX_BINS else founders))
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
        if getattr(panel, "reading_level", None) is not None:
            inf = scoring_alleles(panel)
        has_uncalled = np.any((inf < 0) | (inf > 1), axis=0)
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
    leaves = sum(panel.rows * (8 * panel.sites + 64) for panel in panels)
    # One more cost array: an evicted array can stay referenced by an active search while its
    # replacement is built.
    # The polish beam's compact ragged per-bin table is retained only up to BEAM_LOGS_CACHE_BYTES
    # (above that WindowBeam streams directly from workspace.emissions); clamp monotonically at
    # BEAM_LOGS_CACHE_BYTES because block_bins upper-bounds actual sub-bin counts, plus informative
    # flags (S J) and bin resets (8 S J).
    from .beam import BEAM_LOGS_CACHE_BYTES

    bins = sum(block_bins)
    raw_beam_table = sum(
        8 * samples * (1 + panel.rows * (panel.rows + 1) // 2) * b for panel, b in zip(panels, block_bins, strict=True)
    )
    beam_table = min(raw_beam_table, BEAM_LOGS_CACHE_BYTES) + 9 * samples * bins
    partials = _panel_partials(panels)
    tables = resident_bytes(samples, sites, partials)
    if not (tables <= RESIDENT_BYTES):
        width = min(sites, window_sites(samples))
        tables = samples * width * 28 + samples * min(partials, width) * PARTIAL_SITE_BYTES
    return tables + 12 * samples * sites + indexed_hazard_bytes(samples, sites) + emissions + leaves + beam_table + COMPONENT_BASE_BYTES


def component_work(samples: int, sites: int, founders: int) -> int:
    """Dimension-based work of one component's count search (samples x sites x K^3): a deletion round
    fits O(K) panels whose message passes cost O(K^2) per sample and site. A ranking and threshold
    quantity, not a time: it orders component tasks and decides which record their fits."""
    return int(samples) * int(sites) * int(founders) ** 3


def _long_guard_bytes(blocks, samples, states, step, checks):
    """Counted messages for a context-free long repair while the plain set is held.

    Forward and backward scores and switch costs, two normalisers, the carried
    prefix checkpoints and the backward reader's reconstruction cache. The
    offer scorer has released its flanks before this pass uses the private window.
    """
    from .acceptance import JUNCTION_BATCH

    boundaries = 4 * checks + 2 * ((blocks - 1) // JUNCTION_BATCH + 1)
    if step > 1:
        boundaries += 2 * checkpoints.CACHE_SEGMENTS * (min(blocks, step) + 1)
    return 8 * samples * (boundaries * states + 2 * blocks)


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
    bounds = checkpoints.boundaries(workspace.blocks, step)
    ncheck = len(bounds)
    # Dense step=1 flanks are zero-copy views; checkpointed passes keep concurrent fwd/bwd _LazyFlanks
    # views, each with its own CACHE_SEGMENTS reconstruction cache and (when streaming) private window.
    if step == 1:
        boundaries = (workspace.blocks + 1) * arrays
    else:
        flank_cap = 2 * min(
            workspace.blocks + 1,
            max(2, checkpoints.FLANK_CACHE_BYTES // max(1, 8 * workspace.samples * states)),
        )
        boundaries = (
            ncheck * arrays
            + min(int(cached_boundaries), flank_cap)
            + 2 * (2 if guarded else 1) * checkpoints.CACHE_SEGMENTS * (min(workspace.blocks, step) + 1)
        )
    if guarded:
        boundaries += 2 * ((workspace.blocks - 1) // 16 + 1)
    samples = workspace.samples
    span = max(48, 64) if polish else 48
    transients = 8 * samples * states * (3 * 3 * founders + 2 * span)
    potts = 0
    if polish:
        from .beam import potts_message_bytes

        potts = potts_message_bytes(workspace.blocks, samples, founders)
        if not guarded:
            lex_step = workspace.message_step or checkpoints.stride(founders, workspace.blocks, samples, True)
            lex_checks = len(checkpoints.boundaries(workspace.blocks, lex_step))
            transients += _long_guard_bytes(workspace.blocks, samples, states, lex_step, lex_checks)
    win_bytes = workspace.windows.window_bytes()
    private_win = 0
    if step > 1 and win_bytes > 0:
        offsets = getattr(workspace, "offsets", None)
        win_cap = getattr(workspace.windows, "capacity", None)
        if offsets is not None and win_cap is not None and len(bounds) >= 2:
            seg_sites = int(np.max(offsets[bounds[1:]] - offsets[bounds[:-1]]))
            seg_size = min(int(win_cap), max(1, seg_sites))
            part_cap = int(getattr(workspace.windows, "partial_capacity", seg_size))
            seg_bytes = (
                samples * seg_size * WINDOW_SITE_BYTES
                + seg_size * 8
                + samples * max(1, min(seg_size, part_cap)) * PARTIAL_SITE_BYTES
            )
            private_win = 2 * min(win_bytes, seg_bytes)
        else:
            private_win = 2 * win_bytes
    return 8 * boundaries * samples * states + transients + potts + win_bytes + private_win + (32 << 20)


def traceback_bytes(samples: int, sites: int, founders: int, threads: int, *, single_pass=False) -> int:
    """Estimated working set of full-width tracing beyond the message arrays.

    The event estimate uses the initial buffer of min(sites, 64) events per
    sample. Overflow adds storage proportional to the actual event count. Each
    active thread holds two-bit traceback routes, int16[L, K] founder-maximum partners,
    and int64 + float64[L] source/cost vectors. The sample-batch limit belongs
    to one invocation, so never cap a whole component's concurrent searches at it.
    Boundary messages add 64 N Q.
    """
    from .guard import _TRACE_SCRATCH_BUDGET_BYTES

    states = founders * (founders + 1) // 2
    active = min(samples, max(1, threads))
    cap = min(max(1, sites), 64)
    one = sites * (max(1, (states + 3) // 4) + 2 * founders + 16)
    scratch = active * one
    if single_pass:
        scratch = min(scratch, max(one, _TRACE_SCRATCH_BUDGET_BYTES))
    return int((373 * samples + 200) * cap + scratch + 64 * samples * states)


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
    bounds = checkpoints.boundaries(blocks, step)
    checks = len(bounds)
    # ProposalCache keeps 16-byte digests (not dense boundary copies), and checkpointed proposals
    # read flanks through concurrent fwd/bwd checkpoints._LazyFlanks capped at FLANK_CACHE_BYTES
    # per direction, each with its own CACHE_SEGMENTS reconstruction cache and private window.
    per_boundary = max(1, 8 * samples * q)
    cached_boundaries = 2 * min(blocks + 1, max(2, checkpoints.FLANK_CACHE_BYTES // per_boundary))
    arrays = 4 if guarded else 2
    stored = (
        (blocks + 1) * arrays
        if step == 1
        else checks * arrays
        + cached_boundaries
        + 2 * (2 if guarded else 1) * checkpoints.CACHE_SEGMENTS * (min(blocks, step) + 1)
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
            heapq.nlargest(
                COARSE_WINDOW_MAX,
                (
                    8 * samples * (r * (r + 1) // 2) * b + 16 * samples * q * b
                    for r, b in zip(widths, coarse_bins, strict=True)
                ),
            )
        )
    from .proposals import _SEG_TABLE_MAX_BINS

    seg_bins = [u for u in bins if 1 < u <= _SEG_TABLE_MAX_BINS and 6 * u <= q]
    if context is not None:
        seg_bins.extend(u for u in coarse_bins if 1 < u <= _SEG_TABLE_MAX_BINS and 6 * u <= q)
    seg_tables = 48 * samples * sum(heapq.nlargest(maximum_units, (u * u for u in seg_bins))) if seg_bins else 0
    proposal = (
        8 * samples * q * (4 * maximum_total_bins + 2 * maximum_units + 1)
        + seg_tables
        + 20 * samples * (q + maximum_k + maximum_bin + 2) * HYBRID_FRONTIER
        + seeded_search_bytes(samples, maximum_units, maximum_total_bins, maximum_rows, maximum_k)
        + coarse
    )
    width = min(sites, window_sites(samples))
    window = 0 if resident else samples * width * (WINDOW_SITE_BYTES + PARTIAL_SITE_BYTES)
    private_win = 0
    if not resident and step > 1:
        site_counts = [panel.sites for panel in panels]
        seg_sites = max(sum(site_counts[int(a) : int(c)]) for a, c in zip(bounds[:-1], bounds[1:], strict=True))
        seg_width = min(width, max(1, seg_sites))
        private_win = 2 * min(window, samples * seg_width * (WINDOW_SITE_BYTES + PARTIAL_SITE_BYTES))
    # Charge the active threads across guarded searches together (A36-08).
    guard = traceback_bytes(samples, sites, maximum_k, cores) if guarded else 0
    n_polish = min(max(1, cores), max(1, int(config.alternative_branches)))
    # Beam long repairs may span up to LONG_WINDOW_MAX blocks; WindowBeam tiles over samples to keep
    # per-solve and total scratch bounded, checkpoints Potts messages, and caps per-wave unit logs/tables.
    if config.polish:
        from .beam import (
            BEAM_TABLE_BYTES,
            BEAM_UNIT_LOGS_BYTES,
            beam_working_bytes,
            potts_message_bytes,
        )

        max_pairs = maximum_rows * (maximum_rows + 1) // 2
        fine_w = min(blocks, max(maximum_units, FINE_WINDOW_MAX))
        long_w = min(blocks, LONG_WINDOW_MAX)
        c_eff = max(1, cores)

        def _polish_beam_total(t: int) -> int:
            return max(
                beam_working_bytes(samples, maximum_k, fine_w, maximum_bin, POLISH_BEAM_WIDTH, t, max_pairs=max_pairs),
                beam_working_bytes(samples, maximum_k, long_w, max(bins), LONG_BEAM_WIDTH, t, max_pairs=max_pairs),
            )

        beam_total = max(
            (c_eff % m) * _polish_beam_total(c_eff // m + 1) + (m - c_eff % m) * _polish_beam_total(c_eff // m)
            for m in range(1, n_polish + 1)
        )
        beam = (beam_total + c_eff - 1) // c_eff
        potts_bytes = potts_message_bytes(blocks, samples, maximum_k)
        raw_beam_logs = sum(
            8 * samples * (2 + panel.rows * (panel.rows + 1) // 2) * b for panel, b in zip(panels, bins, strict=True)
        )
        raw_beam_tables = sum(8 * samples * ((b + 1) * q + 5 * b * b) for b in bins)
        if context is not None:
            raw_beam_tables = max(
                raw_beam_tables, sum(8 * samples * ((b + 1) * q + 5 * b * b) for b in coarse_bins)
            )
        beam_shared_wave = min(raw_beam_logs, BEAM_UNIT_LOGS_BYTES) + min(raw_beam_tables, BEAM_TABLE_BYTES)
    else:
        beam = 0
        potts_bytes = 0
        beam_shared_wave = 0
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
    gains = 2 * gain_cache_bytes(gain_cache_slots(len(templates), samples), samples)
    # Polish stores, bounded Potts messages and per-wave beam tables coexist only across concurrent
    # polish fits (at most alternative_branches, single direction), and guard traceback sits at
    # component level rather than multiplied by `cores` (A36-08).
    polish_total = n_polish * (polish_stores + potts_bytes + beam_shared_wave)
    if config.polish and not guarded:
        # Count fits and the smaller polish wave run in sequence. An active
        # polish fit can hold both message sets and its own guard traceback.
        lex_step = checkpoints.stride(maximum_k, blocks, samples, True)
        lex_checks = len(checkpoints.boundaries(blocks, lex_step))
        extra = _long_guard_bytes(blocks, samples, q, lex_step, lex_checks)
        extra += traceback_bytes(samples, sites, maximum_k, cores, single_pass=True)
        polish_total += max(0, n_polish * (search + extra) - max(1, cores) * search)
    child = search + window + private_win + max(proposal, beam, score) + gains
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

    gate = gate_bytes(sites, maximum_k, cores, samples=samples)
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
