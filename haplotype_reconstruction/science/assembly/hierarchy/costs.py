"""Estimate batch working sets without selecting scientific outcomes.

The measured working-set envelope is reported to the engine. Branches use their maximum,
not their sum because they execute sequentially. No cap truncates a family here.
"""

from dataclasses import replace

from haplotype_reconstruction.contracts.assembly import JoinTask
from haplotype_reconstruction.core.kernels import samples_per_thread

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
    transient copies (the search's flat emission layout while it is built). Linker scans keep seven
    float32 log emissions and seven float64 weights per sample and proxy site, plus uint8 pair codes per
    proxy site; its concurrent gap fits keep forward and backward pair messages (2 x 8 S K_b^2 per
    block and gap). The search keeps float64 Morgan-binned emissions (S, K_b * (K_b + 1) // 2, m_b)
    with their static totals (counted 1.25 times: the batch's peak is close to it when it dominates),
    an int32 painting (S, sum m_b), painting back pointers bounded by tensor_budget_mb, up to
    FORWARDS_KEPT cached exclusion-forward entries (S, sum m_b) per excluded row (at most K + 1),
    certify per-thread structural-bound scratch (prefix/suffix, B_os_cur, and bounded
    exact-splice totals buffer/prefixes) plus bounded replace_bounds chunk/scratch, one chunk of per-sample bounds,
    and move arrays and beam lists of O(B q K^2) entries up to the saturation ladder's normal top
    (quota 16 x 2^4); a search whose ladder climbs on to the backstop, and its concurrent seed refits,
    reserve their own bytes (join.search). The linker's concurrent steps reserve nothing beyond this
    estimate. With equal-Morgan bins (no 2,000-bin coarsening cap), ``m_b`` scales linearly with each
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
    from ..join import certify as join_certify
    from ..join import moves as join_moves
    from ..join import splice as join_splice
    from ..join.search import FORWARDS_KEPT
    from ..parameters import POOL_QUOTA_DOUBLINGS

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
    total = config.tensor_budget_mb * 1024**2 + 2 * 12 * samples * span
    total_bins = 0
    for sites, haps, bins in zip(site_counts, founders, bin_counts, strict=True):
        proxy_sites = min(sites, max_sites)
        ordered = haps * haps
        folded = haps * (haps + 1) // 2
        total_bins += bins
        total += (
            samples * proxy_sites * 7 * 12
            + proxy_sites * (ordered + folded)
            + 10 * samples * folded * (bins + 1)
            + 4 * samples * bins
        )
    rows = max(founders)
    quota = config.paths_per_endpoint * 2**POOL_QUOTA_DOUBLINGS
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
        min(8 * samples * quota * rows, join_certify._REPLACE_CHUNK_BYTES) if blocks > 1 else 0
    )
    bins_per_block = max(1, total_bins // max(1, blocks))
    replace_scratch_bytes = (
        min(threads * 8 * (blocks + 2) * (rows + 2) * bins_per_block, join_certify._REPLACE_SCRATCH_BYTES)
        if blocks > 1
        else 0
    )
    certify_bytes = threads * certify_per_thread + splice_buf_bytes + replace_chunk_bytes + replace_scratch_bytes
    total += (
        FORWARDS_KEPT * 8 * samples * total_bins * (rows + 2)
        + certify_bytes
        + 8 * samples * join_moves.MOVES_PER_CHUNK
        + POOL_BYTES_PER_PATH_PAIR * blocks * quota * rows * rows
        + fits
        # The count rule's founder gate: one max-path traceback over the span per batch thread for a panel of up to
        # K + 1 rows (count_rule.founder_gate.working_bytes).
        + founder_gate_bytes(span, rows + 1, threads)
    )
    return int(total)
