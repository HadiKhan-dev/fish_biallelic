"""Choose exact joint evidence storage from actual byte costs, without a setting.

The count-based model gives the same likelihood for every occurrence of
a depth pair within a sample. The compact layout stores that triple once.
"""

from __future__ import annotations

import numpy as np

from ...contracts.likelihoods import CodedLikelihoods
from ...core.immutable import declare_immutable
from ...core.kernels import bounded_team
from .likelihoods import (
    _ROW_SUM_TOLERANCE,
    COMPACT_GRID_MAX,
    _dedup_tail_from_counts,
    _encode_sample_codes,
    _invalid_likelihood_cells,
    _merge_grid_and_tail,
    _sample_dense_likelihoods_checked,
    _sample_pair_likelihoods_checked,
    _scan_sample_pairs,
    likelihoods_by_sample,
)

# Storage policy only. GL + two int32 depths + bool mask cost 33 bytes/cell.
ROW_METADATA_BYTES = 17
_TAIL_BUF_CAP = 1024
_PLAN_RETENTION_BYTES = 128 << 20
_EMPTY_U64 = np.empty(0, dtype=np.uint64)
_EMPTY_U64.setflags(write=False)


def _ro_view(array, dtype):
    """Zero-copy C-contiguous read-only view so Numba kernels compile one overload."""
    out = np.ascontiguousarray(array, dtype=dtype)
    if out.flags.writeable:
        out = out.view()
        out.setflags(write=False)
    return out


def index_width(distinct):
    """Check D before casting codes 0..D-1; no depth limit or wraparound."""
    for width in (1, 2, 4):
        if distinct <= 1 << (8 * width):
            return width
    return 0


def storage_width(distinct, sites):
    """Code only when exact triples/pairs, codes and maps beat joint dense bytes."""
    width = index_width(distinct)
    return width if width and 32 * distinct + width * sites + ROW_METADATA_BYTES < 33 * sites else 0


def _scan_one_sample(row_ro):
    """Discover distinct (ref, alt) pairs in one O(L) pass via an L1-sized 2D grid, deduplicating only tail counts."""
    grid_seen = np.full((COMPACT_GRID_MAX + 1, COMPACT_GRID_MAX + 1), -1, dtype=np.int32)
    tail_buf = np.empty(_TAIL_BUF_CAP, dtype=np.uint64)
    n_grid, n_tail, deepest = _scan_sample_pairs(row_ro, grid_seen, tail_buf)
    if n_tail == 0:
        tail_unique = _EMPTY_U64
        inverse = np.empty(0, dtype=np.int32)
    elif n_tail <= _TAIL_BUF_CAP:
        unique, inv64 = np.unique(tail_buf[:n_tail], return_inverse=True)
        tail_unique = _ro_view(unique, np.uint64)
        inverse = np.ascontiguousarray(inv64, dtype=np.int32)
    else:
        unique, inverse = _dedup_tail_from_counts(row_ro, COMPACT_GRID_MAX, int(n_tail))
        tail_unique = _ro_view(unique, np.uint64)
    return int(n_grid) + len(tail_unique), int(deepest), grid_seen, tail_unique, inverse


def build_likelihoods(counts, error, heterozygote, het_inverse, lookup_depth, *, statistics=None, map_work=map):
    """Build exact normalised genotype likelihoods in automatic compact or dense storage.

    Because the emission model is a pure deterministic function of each sample's (REF, ALT)
    count pair, distinct pairs are discovered via a 2D lookup grid for common depths (<= 64)
    with tail-only deduplication, GL triples are evaluated and validated once per unique pair
    using the exact same prefix/cell_probabilities arithmetic as ``likelihoods_into``, and
    codes are written directly via the grid or the tail's inverse permutation.
    """
    counts = np.ascontiguousarray(counts, dtype=np.int32)
    error_arr = np.require(error, dtype=np.float64, requirements=("C", "W"))
    het_arr = np.require(heterozygote, dtype=np.float64, requirements=("C", "W"))
    het_inv = float(het_inverse)
    cap_depth = int(lookup_depth)
    n, sites = counts.shape[:2]
    widths = np.zeros(n, np.uint8)
    sizes = np.zeros(n, np.int64)
    deepests = np.zeros(n, np.int64)
    plans: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * n
    # Bound aggregate retained scan plans by total bytes (rather than tight sample/tail cutoffs)
    # so high-depth or N>512 cohorts avoid redundant second-pass rescans while capping peak RAM.
    per_sample_plan_cap = max(64 << 10, _PLAN_RETENTION_BYTES // max(1, n))

    def scan(sample):
        row_ro = _ro_view(counts[sample], np.int32)
        distinct, deepest, grid_seen, tail_unique, inverse = _scan_one_sample(row_ro)
        width = storage_width(distinct, sites)
        plan_bytes = grid_seen.nbytes + tail_unique.nbytes + inverse.nbytes
        plan = (grid_seen, tail_unique, inverse) if (width and plan_bytes <= per_sample_plan_cap) else None
        return distinct, width, deepest, plan

    retained_bytes = 0
    for sample, (distinct, width, deepest, plan) in enumerate(map_work(scan, range(n))):
        sizes[sample] = distinct
        widths[sample] = width
        deepests[sample] = deepest
        if plan is not None:
            pbytes = plan[0].nbytes + plan[1].nbytes + plan[2].nbytes
            if retained_bytes + pbytes <= _PLAN_RETENTION_BYTES:
                plans[sample] = plan
                retained_bytes += pbytes

    # A mixed container's maps also describe dense rows. Do not keep a container
    # whose overhead would outweigh its total saving, even if one row could code.
    encoded = int(np.sum(np.where(widths, 32 * sizes + widths.astype(np.int64) * sites, 33 * sites)))
    if widths.any() and encoded + 17 * n + 8 >= 33 * n * sites:
        widths.fill(0)
    if statistics is not None:
        statistics.update(distinct_pairs=sizes.tolist(), index_bytes=widths.tolist())
    if not widths.any():
        plans.clear()
        # Reuse the dense Numba output allocation at high depth; this path creates no second GL array.
        with bounded_team(max(1, n)):
            out = likelihoods_by_sample(counts, error_arr, het_arr, het_inv, cap_depth)
            invalid = _invalid_likelihood_cells(out, counts, _ROW_SUM_TOLERANCE)
        if invalid:
            raise ValueError("invalid genotype likelihoods")
        out.flags.writeable = False
        return out

    rows = np.empty(n, np.int64)
    offsets = np.zeros(n + 1, np.int64)
    offsets[1:] = np.cumsum(np.where(widths, sizes, 0))
    arrays = {
        name: np.empty((int(np.count_nonzero(widths == width)), sites), dtype)
        for width, name, dtype in ((1, "codes8", np.uint8), (2, "codes16", np.uint16), (4, "codes32", np.uint32))
    }
    arrays.update(
        widths=widths,
        rows=rows,
        offsets=offsets,
        pairs=np.empty((int(offsets[-1]), 2), np.int32),
        values=np.empty((int(offsets[-1]), 3), np.float64),
        dense=np.empty((int(np.count_nonzero(widths == 0)), sites, 3), np.float64),
    )
    next_row = {width: 0 for width in (0, 1, 2, 4)}
    for sample in range(n):
        width = int(widths[sample])
        rows[sample] = next_row[width]
        next_row[width] += 1

    def write(sample):
        """Fill one sample's rows of the final arrays (disjoint from every other sample's)."""
        width, row = int(widths[sample]), int(rows[sample])
        row_ro = _ro_view(counts[sample], np.int32)
        plan = plans[sample]
        plans[sample] = None
        if width:
            if plan is None:
                _, _, grid_seen, tail_unique, inverse = _scan_one_sample(row_ro)
            else:
                grid_seen, tail_unique, inverse = plan
            begin, end = int(offsets[sample]), int(offsets[sample + 1])
            pairs_view = arrays["pairs"][begin:end]
            values_view = arrays["values"][begin:end]
            tail_codes = np.empty(len(tail_unique), dtype=np.int32)
            _merge_grid_and_tail(grid_seen, tail_unique, pairs_view, tail_codes)
            bad = _sample_pair_likelihoods_checked(
                pairs_view,
                float(error_arr[sample]),
                float(het_arr[sample]),
                het_inv,
                int(deepests[sample]),
                values_view,
                _ROW_SUM_TOLERANCE,
            )
            if bad:
                raise ValueError("invalid genotype likelihoods")
            target = arrays[{1: "codes8", 2: "codes16", 4: "codes32"}[width]][row]
            _encode_sample_codes(row_ro, grid_seen, inverse, tail_codes, target)
        else:
            bad = _sample_dense_likelihoods_checked(
                row_ro,
                float(error_arr[sample]),
                float(het_arr[sample]),
                het_inv,
                cap_depth,
                arrays["dense"][row],
                _ROW_SUM_TOLERANCE,
            )
            if bad:
                raise ValueError("invalid genotype likelihoods")

    list(map_work(write, range(n)))
    for array in arrays.values():
        declare_immutable(array)
    return CodedLikelihoods(sites, **arrays)
