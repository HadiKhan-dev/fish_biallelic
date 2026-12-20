"""Estimate batch working sets without selecting scientific outcomes.

The measured working-set envelope is reported to the engine. Branches use their maximum,
not their sum because they execute sequentially. No cap truncates a family here.
"""

from dataclasses import replace

from haplotype_reconstruction.contracts.assembly import JoinTask
from haplotype_reconstruction.core.kernels import samples_per_thread

from ..prepared import ASSEMBLY_CODES
from ..join.emissions import morgan_bin_count_bound

# Cost only: estimated Python beam/archive residence in bytes per path-pair.
POOL_BYTES_PER_PATH_PAIR = 200
# Scheduling only: samples per thread of a straggler batch's minimum team, as one 64-sample selection lane block
# (five threads at 304 samples; alone, a K-27 pearly context join kept 5.8 of 8 threads busy).
TEAM_SAMPLES = 64


def _component_bins(task: JoinTask, components=None) -> list[int]:
    """Upper bound on equal-Morgan emission bins per component of ``task`` (O(1) per component)."""
    components = task.components if components is None else components
    max_bin = float(task.settings.join.max_bin_morgans)
    genetic_map = task.settings.genetic_map
    counts: list[int] = []
    for component in components:
        panels = task.prepared[component.start : component.stop]
        sites = sum(panel.sites for panel in panels)
        if sites <= 0:
            counts.append(0)
            continue
        span = float(genetic_map.interval_morgans(int(panels[0].positions[0]), int(panels[-1].positions[-1])))
        counts.append(morgan_bin_count_bound(span, sites, max_bin))
    return counts


def batch_threads(task: JoinTask) -> int:
    """Useful sample width from the binned pair-recursion work of the batch."""
    branches = task.branches or (task.components,)
    bins = max(sum(_component_bins(task, branch)) for branch in branches)
    founders = max(component.founders for branch in branches for component in branch)
    # Forward/backward pair recurrences make high-K samples substantial work.
    # The common work-aware grain keeps small pair grids coarse and lets large
    # ones use the live share even when the cohort contains few samples.
    grain = samples_per_thread(bins * founders * founders)
    return max(1, len(task.samples) // grain)


def batch_team_width(task: JoinTask) -> int:
    """A straggler batch's minimum team: one thread per TEAM_SAMPLES informative samples, within its useful width.

    Per-thread work then stays at least that of TEAM_SAMPLES samples whatever the cohort size, so the team's
    efficiency does not fall with N; the live share may still widen the batch to batch_threads."""
    return max(1, min(batch_threads(task), -(-len(task.samples) // TEAM_SAMPLES)))


def batch_work(task: JoinTask) -> int:
    """Dimension-only ready priority; composition still visits genomic batch order.

    Sample/site work scales with the pair-state recursion and its O(K) refits.
    Incoming alternatives are separate executions on the same evidence domain.
    """
    branches = task.branches or (task.components,)
    sites = sum(panel.sites for panel in task.prepared)
    return len(task.samples) * sites * sum(max(c.founders for c in branch) ** 3 for branch in branches)


def batch_memory_bytes(task: JoinTask, *, max_cores: int | None = None) -> int:
    """Upper estimate of one batch join's peak bytes over its informative samples S.

    The batch keeps a float32 evidence slice of its samples over its sites; as much again covers
    transient copies (the search's flat emission layout while it is built). Linker scans keep up to 52
    float32 log emissions and as many float64 weights per sample and proxy site, plus uint8 pair codes per
    proxy site; its concurrent gap fits keep forward and backward pair messages (2 x 8 S K_b^2 per
    block and gap). The search keeps float64 Morgan-binned emissions (S, K_b * (K_b + 1) // 2, m_b)
    with their static totals (counted 1.25 times: the batch's peak is close to it when it dominates),
    an int32 painting (S, sum m_b), one painting chunk's float64 forward scores (the larger of
    tensor_budget_mb and one sample per thread), one sample's forward scores per thread (``objective.scores_and_uses``), up to
    FORWARDS_KEPT cached exclusion-forward entries (matching ``certify.forwards_budget_bytes``, including
    per-entry metadata and exact scores ``S * (8 + K * (18 + 2 * K))``), up to BIRTH_SETS cached birth-value tables of at most
    ``certify._BIRTH_CACHE_BYTES`` each (during ``refit_seeds``, stale non-active ``births_by_set`` keys
    are pruned and retained entries are trimmed to the partitioned budget before raising ``birth_sets``
    so total retained ``births_by_set`` stays strictly ``<= _BIRTH_CACHE_BYTES = 64 MiB`` throughout
    warmup and the pass), certify per-thread structural-bound scratch (prefix/suffix, B_os_cur, and
    bounded exact-splice totals buffer/prefixes) plus per-worker bounded replace_bounds chunk/scratch,
    per-worker kept-bound dicts (``2 * certify._KEPT_BOUNDS_BYTES`` across ``pool_bounds`` and
    ``structural_move_bounds``), and per-worker structural-bound chunks
    (``8 * S * moves.MOVES_PER_CHUNK``) across up to ``min(threads, K)`` concurrent ``refit_seeds``
    workers (which share the batch's ``threads`` cores), one chunked ``candidate_novelty`` buffer
    (in-place, capped at ``proposals._NOVELTY_CHUNK_BYTES = 64 MiB``), and move arrays and beam lists of
    O(B q K^2) entries up to the saturation ladder's extended backstop (``POOL_EXTENDED_DOUBLINGS``,
    ``q = 16 x 2^6 = 1024`` vs normal ``POOL_QUOTA_DOUBLINGS``, ``q = 16 x 2^4 = 256``).
    Contract with join.search / join.count_step: neither makes dynamic memory-governor reservations, so
    this estimate covers the extended backstop quota (``q = 1024``) and concurrent ``refit_seeds`` worker
    scratch directly. ``certify.trim_forwards_cache`` keeps ``forwards_cache`` within the FORWARDS_KEPT
    full-K byte budget (even while ``refit_seeds`` temporarily raises ``forwards_kept`` for sparse
    ``|wanted| <= 2`` entries), and ``_run_seed_births`` batches ``selected_g`` into chunks of
    ``<= saved_forwards`` fitting ``certify.forwards_budget_bytes`` (calling ``_trim_before_settle`` per
    batch) so live concurrent full-K ``PanelForwards`` during ``settle()`` stay within the same budget.
    The batch's nearest-row log for probability replays is bounded and counted (``geometry.nearest_log_bytes``).
    The linker's concurrent steps reserve nothing beyond this estimate. With equal-Morgan bins (no 2,000-bin coarsening cap), ``m_b`` scales linearly with each
    component's genetic span (and collapses to 1 bin on 0 cM coldspots), keeping the memory governor
    accurate up to K = 30 on chromosome-scale batches (Wave 0B H8: 2.64 GB measured peak HWM at
    K = 30, S = 200, 1.5 M, 3,000 bins).
    Worker private residence is held separately for the pool lifetime.
    """
    if task.branches:
        return max(
            batch_memory_bytes(replace(task, components=branch, branches=()), max_cores=max_cores)
            for branch in task.branches
        )
    from ..count_rule.founder_gate import working_bytes as founder_gate_bytes
    from ..count_rule.geometry import nearest_log_bytes
    from ..count_rule.parameters import BIRTH_SETS
    from ..join import certify as join_certify
    from ..join import moves as join_moves
    from ..join import proposals as join_proposals
    from ..join import splice as join_splice
    from ..join.search import FORWARDS_KEPT
    from ..parameters import POOL_EXTENDED_DOUBLINGS, POOL_QUOTA_DOUBLINGS

    samples = len(task.samples)
    config = task.settings.join
    max_sites = task.settings.linker.max_sites
    site_counts = []
    founders = []
    for component in task.components:
        panels = task.prepared[component.start : component.stop]
        site_counts.append(sum(panel.sites for panel in panels))
        founders.append(component.founders)
    bin_counts = _component_bins(task)
    span = sum(site_counts)
    # One sample tile of posterior messages, emissions and pair masses at a time.
    total = config.tensor_budget_mb * 1024**2 + 2 * 12 * samples * span
    total_bins = 0
    for sites, haps, bins in zip(site_counts, founders, bin_counts, strict=True):
        proxy_sites = min(sites, max_sites)
        ordered = haps * haps
        folded = haps * (haps + 1) // 2
        total_bins += bins
        total += (
            samples * proxy_sites * ASSEMBLY_CODES * 12
            + proxy_sites * (ordered + folded)
            + 10 * samples * folded * (bins + 1)
            + 4 * samples * bins
        )
    rows = max(founders)
    # Normal ladder top is POOL_QUOTA_DOUBLINGS (q = 256); join.search climbs to POOL_EXTENDED_DOUBLINGS
    # (q = 1024) without a separate governor reservation, so debit extended_quota for multi-block pools.
    _normal_quota = config.paths_per_endpoint * 2**POOL_QUOTA_DOUBLINGS
    extended_quota = max(_normal_quota, config.paths_per_endpoint * 2**POOL_EXTENDED_DOUBLINGS)
    blocks = len(task.components)
    fits = (blocks - 1) * 16 * samples * sum(k * k for k in founders)
    useful_threads = batch_threads(task)
    threads = max(
        1,
        min(samples, useful_threads)
        if max_cores is None
        else min(samples, useful_threads, max(1, int(max_cores))),
    )
    b_slots = max(1, blocks - 1)
    n_pairs = rows * (rows + 1) // 2
    queries = rows * (rows - 1) // 2
    widest_bins = max(bin_counts) if bin_counts else 1
    # Certify per-thread scratch in _structural_bounds_sample + exact-splice totals buffer + replace_bounds (A36-16).
    dp_tables_bytes = 8 * blocks * (rows * rows + 2 * rows * (rows + 1)) + 8 * rows * n_pairs
    # objective.scores_and_uses keeps one sample's forward scores per thread (a panel of 2 rows or more; one block too).
    kept_forward_bytes = threads * 8 * total_bins * (n_pairs + rows)
    # A painting chunk holds at least one sample per thread, which can pass tensor_budget_mb (objective._paint_chunks).
    # Per-thread posterior forward table, largest emission block, output
    # and one contiguous block slice. The primary and exploratory passes do not overlap.
    posterior_bytes = threads * 12 * (total_bins + widest_bins) * n_pairs
    total += max(0, max(kept_forward_bytes, posterior_bytes) - config.tensor_budget_mb * 1024**2)
    splice_row_bytes = 8 * b_slots * queries
    splice_buf_bytes = (
        min(samples * splice_row_bytes, max(splice_row_bytes, join_splice._SPLICE_BUFFER_BYTES)) + splice_row_bytes
        if blocks > 1 and queries > 0
        else 0
    )
    splice_per_thread = (
        8 * (b_slots + widest_bins) * n_pairs + splice_row_bytes if blocks > 1 and queries > 0 else 0
    )
    certify_per_thread = dp_tables_bytes + splice_per_thread
    replace_chunk_bytes = (
        min(8 * samples * extended_quota * rows, max(8 * samples, join_certify._REPLACE_CHUNK_BYTES))
        if blocks > 1
        else 0
    )
    bins_per_block = max(1, total_bins // max(1, blocks))
    worker_replace_scratch = (
        min(8 * (blocks + 2) * (rows + 2) * bins_per_block, join_certify._REPLACE_SCRATCH_BYTES)
        if blocks > 1
        else 0
    )
    # refit_seeds may launch up to min(threads, rows) concurrent certify_pass calls via search.concurrent;
    # child teams share `threads` cores total, while each concurrent call may hold its own splice/replace
    # buffers, up to 2 * _KEPT_BOUNDS_BYTES of kept-bound dicts (pool_bounds + structural_move_bounds),
    # one structural-bound chunk (8 * samples * MOVES_PER_CHUNK), and up to _REPLACE_SCRATCH_BYTES of
    # scratch (capped by total threads * worker_replace_scratch).
    # _run_seed_births batches settle() endpoints and calls _trim_before_settle per batch so live
    # concurrent full-K PanelForwards stay within the FORWARDS_KEPT byte budget.
    refit_workers = min(threads, rows) if blocks > 1 else 1
    replace_scratch_bytes = min(threads * worker_replace_scratch, refit_workers * join_certify._REPLACE_SCRATCH_BYTES)
    kept_bounds_bytes = 2 * join_certify._KEPT_BOUNDS_BYTES if blocks > 1 and samples > 0 else 0
    certify_bytes = (
        threads * certify_per_thread
        + refit_workers * (splice_buf_bytes + replace_chunk_bytes + kept_bounds_bytes)
        + replace_scratch_bytes
    )
    # Matches certify.forwards_budget_bytes (including per-entry metadata and exact scores, samples * (8 + rows * (18 + 2 * rows))).
    forwards_bytes = FORWARDS_KEPT * (8 * samples * total_bins * (rows + 2) + samples * (8 + rows * (18 + 2 * rows)))
    # candidate_novelty subtracts and clamps in place, holding 1 chunk <= _NOVELTY_CHUNK_BYTES (64 MiB).
    novelty_chunk_bytes = (
        min(32 * samples * blocks * rows * extended_quota, max(8 * samples, join_proposals._NOVELTY_CHUNK_BYTES))
        if blocks > 1 and samples > 0
        else 0
    )
    # Normal search keeps <= BIRTH_SETS birth-value caches of <= _BIRTH_CACHE_BYTES each; during refit_seeds,
    # count_step prunes inactive sets, trims retained sets, and splits _BIRTH_CACHE_BYTES across active sets
    # before raising birth_sets so total retained births_by_set stays strictly <= 64 MiB throughout warmup.
    birth_cache_bytes = BIRTH_SETS * join_certify._BIRTH_CACHE_BYTES if blocks > 1 and samples > 0 else 0
    pool_bytes = POOL_BYTES_PER_PATH_PAIR * blocks * extended_quota * rows * rows if blocks > 1 else 0
    total += (
        forwards_bytes
        + kept_forward_bytes
        + certify_bytes
        + novelty_chunk_bytes
        + birth_cache_bytes
        + refit_workers * 8 * samples * join_moves.MOVES_PER_CHUNK
        + pool_bytes
        + fits
        # The count rule's founder gate: one max-path traceback over the span per batch thread for a panel of up to
        # K + 1 rows, bounded to the batch's sample count so tiny spans omit the flat 256 MiB RLE floor.
        + founder_gate_bytes(span, rows + 1, threads, samples=samples)
        # The nearest-row questions the batch records for a probability replay (one budget over its searches).
        + nearest_log_bytes(rows)
    )
    return int(total)
