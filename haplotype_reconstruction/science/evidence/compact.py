"""Choose exact joint evidence storage from actual byte costs, without a setting.

The dense GL kernels also fill bounded sample/site projections. Packing
copies their bits. A repeated depth pair with different GL bits forces dense.
"""

from __future__ import annotations

import numpy as np

from ...contracts.likelihoods import CodedLikelihoods
from ...core.immutable import declare_immutable
from .likelihoods import (
    _ROW_SUM_TOLERANCE,
    COMPACT_GRID_MAX,
    _collect_tail_keys,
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
# Sites per window of exact-value checking and code writing (memory bound only): about 3 MB of float64 GLs per
# thread. Large windows amortize Python overhead under the GIL: on chr1 at 0.5x with 112 threads, 8,192 sites
# took 3.7 s versus 1.0 s at 131,072.
CHECK_SITES = 131_072
_TAIL_BUF_CAP = 1024
_PLAN_RETENTION_SAMPLES = 512
_PLAN_RETENTION_TAIL = 4096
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


def _keys(counts):
    """One unsigned row; in-place conversion avoids signed/unsigned ufunc promotion."""
    keys = np.empty(len(counts), np.uint64)
    np.copyto(keys, counts[:, 0], casting="unsafe")
    keys <<= np.uint64(32)
    np.bitwise_or(keys, counts[:, 1], out=keys, casting="unsafe", dtype=np.uint64)
    return keys


def _sample_plan(counts, size):
    """One sample's sorted pair keys and exact first-site indices, never N plans."""
    keys = _keys(counts)
    keys.sort()
    keep = np.empty(len(keys), np.bool_)
    if len(keys):
        keep[0] = True
        keep[1:] = keys[1:] != keys[:-1]
    table_keys = keys[keep]
    del keys, keep
    first = np.full(len(table_keys), len(counts), np.int64)
    for left in range(0, len(counts), size):
        right = min(len(counts), left + size)
        indices = np.searchsorted(table_keys, _keys(counts[left:right]))
        np.minimum.at(first, indices, np.arange(left, right, dtype=np.int64))
    return table_keys, first


def encode_likelihoods(counts, fill, *, statistics=None, dense_result=None, map_work=map):
    """Losslessly encode dense projections supplied by fill(samples, out, columns).

    Choose each sample before allocating final storage. Retain only cardinalities
    and widths across samples, then rebuild one sample plan at a time while filling
    final arrays. No N-sample plans or duplicate float64 tables survive allocation
    (the caller bounds concurrent items in ``map_work``). The exact-value safety
    check uses bounded site windows. Dense fallback reuses the dense output, after planning scratch dies.
    """
    n, sites = counts.shape[:2]
    widths = np.zeros(n, np.uint8)
    sizes = np.zeros(n, np.int64)
    size = CHECK_SITES

    def choose(sample):
        """(distinct pairs, storage width or 0, whether a repeated pair had different GL bits)."""
        table_keys, first = _sample_plan(counts[sample], size)
        distinct = len(table_keys)
        width = storage_width(distinct, sites)
        if not width:
            return distinct, 0, False
        table = np.empty((1, distinct, 3), np.float64)
        fill(slice(sample, sample + 1), table, first)
        for left in range(0, sites, size):
            right = min(sites, left + size)
            truth = np.empty((1, right - left, 3), np.float64)
            fill(slice(sample, sample + 1), truth, slice(left, right))
            indices = np.searchsorted(table_keys, _keys(counts[sample, left:right]))
            if not np.array_equal(table[0, indices].view(np.uint64), truth[0].view(np.uint64)):
                return distinct, 0, True
        return distinct, width, False

    nonconstant = []
    for sample, (distinct, width, mismatch) in enumerate(map_work(choose, range(n))):
        sizes[sample] = distinct
        widths[sample] = width
        if mismatch:
            nonconstant.append(sample)
    # A mixed container's maps also describe dense rows. Do not keep a container
    # whose overhead would outweigh its total saving, even if one row could code.
    encoded = int(np.sum(np.where(widths, 32 * sizes + widths.astype(np.int64) * sites, 33 * sites)))
    if widths.any() and encoded + 17 * n + 8 >= 33 * n * sites:
        widths.fill(0)
    if statistics is not None:
        statistics.update(distinct_pairs=sizes.tolist(), index_bytes=widths.tolist(), nonconstant_fallback=nonconstant)
    if not widths.any():
        if dense_result is not None:
            return dense_result()
        out = np.empty((n, sites, 3), np.float64)
        fill(slice(None), out, slice(None))
        declare_immutable(out)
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
        if width:
            keys, first = _sample_plan(counts[sample], size)
            begin, end = offsets[sample : sample + 2]
            arrays["pairs"][begin:end] = counts[sample, first]
            fill(slice(sample, sample + 1), arrays["values"][begin:end].reshape(1, -1, 3), first)
            target = arrays[{1: "codes8", 2: "codes16", 4: "codes32"}[width]][row]
            for left in range(0, sites, size):
                right = min(sites, left + size)
                target[left:right] = np.searchsorted(keys, _keys(counts[sample, left:right]))
        else:
            fill(slice(sample, sample + 1), arrays["dense"][row : row + 1], slice(None))

    list(map_work(write, range(n)))
    for array in arrays.values():
        declare_immutable(array)
    return CodedLikelihoods(sites, **arrays)


def _scan_one_sample(row_ro):
    """Discover distinct (ref, alt) pairs in one O(L) pass via an L1-sized 2D grid, deduplicating only tail counts."""
    grid_seen = np.full((COMPACT_GRID_MAX + 1, COMPACT_GRID_MAX + 1), -1, dtype=np.int32)
    tail_buf = np.empty(_TAIL_BUF_CAP, dtype=np.uint64)
    n_grid, n_tail, deepest = _scan_sample_pairs(row_ro, grid_seen, tail_buf)
    if n_tail == 0:
        tail_unique = _EMPTY_U64
    elif n_tail <= _TAIL_BUF_CAP:
        tail_unique = _ro_view(np.unique(tail_buf[:n_tail]), np.uint64)
    else:
        tail_all = np.empty(n_tail, dtype=np.uint64)
        _collect_tail_keys(row_ro, COMPACT_GRID_MAX, tail_all)
        tail_unique = _ro_view(np.unique(tail_all), np.uint64)
    return int(n_grid) + len(tail_unique), int(deepest), grid_seen, tail_unique


def build_likelihoods(counts, error, heterozygote, het_inverse, lookup_depth, *, statistics=None, map_work=map):
    """Build exact normalised genotype likelihoods in automatic compact or dense storage.

    Because the emission model is a pure deterministic function of each sample's (REF, ALT)
    count pair, distinct pairs are discovered via a 2D lookup grid for common depths (<= 64)
    with tail-only deduplication, GL triples are evaluated and validated once per unique pair
    using the exact same prefix/cell_probabilities arithmetic as ``likelihoods_into``, and
    codes are written directly via O(1) grid lookup (binary search only for tail counts).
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
    retain_plans = n <= _PLAN_RETENTION_SAMPLES
    plans: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n

    def scan(sample):
        row_ro = _ro_view(counts[sample], np.int32)
        distinct, deepest, grid_seen, tail_unique = _scan_one_sample(row_ro)
        width = storage_width(distinct, sites)
        plan = (grid_seen, tail_unique) if (width and retain_plans and len(tail_unique) <= _PLAN_RETENTION_TAIL) else None
        return distinct, width, deepest, plan

    for sample, (distinct, width, deepest, plan) in enumerate(map_work(scan, range(n))):
        sizes[sample] = distinct
        widths[sample] = width
        deepests[sample] = deepest
        plans[sample] = plan

    # A mixed container's maps also describe dense rows. Do not keep a container
    # whose overhead would outweigh its total saving, even if one row could code.
    encoded = int(np.sum(np.where(widths, 32 * sizes + widths.astype(np.int64) * sites, 33 * sites)))
    if widths.any() and encoded + 17 * n + 8 >= 33 * n * sites:
        widths.fill(0)
    if statistics is not None:
        statistics.update(distinct_pairs=sizes.tolist(), index_bytes=widths.tolist(), nonconstant_fallback=[])
    if not widths.any():
        plans.clear()
        # Reuse the dense Numba output allocation at high depth; this path creates no second GL array.
        out = likelihoods_by_sample(counts, error_arr, het_arr, het_inv, cap_depth)
        if _invalid_likelihood_cells(out, counts, _ROW_SUM_TOLERANCE):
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
                _, _, grid_seen, tail_unique = _scan_one_sample(row_ro)
            else:
                grid_seen, tail_unique = plan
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
            _encode_sample_codes(row_ro, grid_seen, tail_unique, tail_codes, target)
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
