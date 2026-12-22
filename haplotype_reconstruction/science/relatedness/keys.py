"""Resolve family search ties by evidence content.

Method: docs/methods/relatedness.md.
"""

from __future__ import annotations

import numba
import numpy as np

from ...core.kernels import bounded_team, kernel
from . import parameters as _rel_params

_LAZY_RANK_HEAD_BYTES = 8 * 1024**2


@kernel(overloads="f64[2]:ro, i64[1], i64[1]:ro, i64[1]:ro, i64[1]:ro, i64, i64[1], i64[1]", cache=True, nogil=True)
def _refine_chunk_groups(mat, order, row_of, g_starts, g_ends, n_groups, out_starts, out_ends):
    """Exact lexicographic column-by-column partition refinement of tied groups in ``order``.

    For each input tied group ``order[g_starts[g]:g_ends[g]]`` (size >= 2), scans columns ``0..D-1``
    of ``mat[row_of[sample], col]``. Identical columns advance in O(group_size) without sorting;
    a differing column sorts the group by that scalar column and recurses only on sub-runs of size >= 2.
    Writes surviving still-tied groups at column ``D`` to ``(out_starts, out_ends)`` and returns their count.
    """
    n_ord = order.shape[0]
    n_cols = mat.shape[1]
    stk_lo = np.empty(n_ord + 1, dtype=np.int64)
    stk_hi = np.empty(n_ord + 1, dtype=np.int64)
    stk_col = np.empty(n_ord + 1, dtype=np.int64)
    vals = np.empty(n_ord, dtype=np.float64)
    tmp_ord = np.empty(n_ord, dtype=np.int64)
    out_n = np.int64(0)
    for g in range(n_groups):
        top = 0
        stk_lo[0] = g_starts[g]
        stk_hi[0] = g_ends[g]
        stk_col[0] = 0
        top = 1
        while top > 0:
            top -= 1
            lo = stk_lo[top]
            hi = stk_hi[top]
            col = stk_col[top]
            split_found = False
            while col < n_cols:
                v0 = mat[row_of[order[lo]], col]
                diff = False
                for p in range(lo + 1, hi):
                    if mat[row_of[order[p]], col] != v0:
                        diff = True
                        break
                if not diff:
                    col += 1
                    continue
                # Sort order[lo:hi] by mat[row_of[s], col].
                k = hi - lo
                if k <= 32:
                    for p in range(lo + 1, hi):
                        s = order[p]
                        vs = mat[row_of[s], col]
                        q = p - 1
                        while q >= lo and mat[row_of[order[q]], col] > vs:
                            order[q + 1] = order[q]
                            q -= 1
                        order[q + 1] = s
                else:
                    for j in range(k):
                        vals[j] = mat[row_of[order[lo + j]], col]
                        tmp_ord[j] = order[lo + j]
                    perm = np.argsort(vals[:k], kind="mergesort")
                    for j in range(k):
                        order[lo + j] = tmp_ord[perm[j]]
                # Partition into equal-value sub-runs; push only runs of size >= 2 (push right-to-left).
                r0 = lo
                sub_start = top
                while r0 < hi:
                    rv = mat[row_of[order[r0]], col]
                    r1 = r0 + 1
                    while r1 < hi and mat[row_of[order[r1]], col] == rv:
                        r1 += 1
                    if r1 - r0 >= 2:
                        if col + 1 < n_cols:
                            stk_lo[top] = r0
                            stk_hi[top] = r1
                            stk_col[top] = col + 1
                            top += 1
                        else:
                            out_starts[out_n] = r0
                            out_ends[out_n] = r1
                            out_n += 1
                    r0 = r1
                # Reverse newly pushed sub-runs so output tied groups remain in ascending order.
                a = sub_start
                b = top - 1
                while a < b:
                    t0, t1, t2 = stk_lo[a], stk_hi[a], stk_col[a]
                    stk_lo[a], stk_hi[a], stk_col[a] = stk_lo[b], stk_hi[b], stk_col[b]
                    stk_lo[b], stk_hi[b], stk_col[b] = t0, t1, t2
                    a += 1
                    b -= 1
                split_found = True
                break
            if not split_found:
                out_starts[out_n] = lo
                out_ends[out_n] = hi
                out_n += 1
    return out_n


@kernel(
    overloads="f32[3]:ro|f64[3]:ro, f64[3]:ro, b[2]:ro, i64[1]:ro*3, i64[1]:ro, i64, i64[1]",
    parallel=True, cache=True, nogil=True,
)
def _find_first_input_diff(scaled, states, observed, order, g_starts, g_ends, g_cur, m_end, out_diff):
    """For each tied group g, find the first site >= g_cur[g] where any member differs in (observed, scaled, states).

    Because LazyAncestryChild's cell values at site m depend solely on (observed[s, m], scaled[s, m], states[s, m]),
    all members are guaranteed bit-identical at every site strictly before out_diff[g].
    """
    n_groups = g_starts.shape[0]
    block = 128
    for g in numba.prange(n_groups):
        lo = g_starts[g]
        hi = g_ends[g]
        rep = order[lo]
        found = m_end
        s0 = g_cur[g]
        while s0 < found:
            s1 = s0 + block
            if s1 > found:
                s1 = found
            for p in range(lo + 1, hi):
                s = order[p]
                for site in range(s0, s1):
                    ob0 = observed[rep, site]
                    if observed[s, site] != ob0:
                        s1 = site
                        found = site
                        break
                    if ob0 and (
                        np.float64(scaled[s, site, 0]) != np.float64(scaled[rep, site, 0])
                        or np.float64(scaled[s, site, 1]) != np.float64(scaled[rep, site, 1])
                        or np.float64(scaled[s, site, 2]) != np.float64(scaled[rep, site, 2])
                        or states[s, site, 0] != states[rep, site, 0]
                        or states[s, site, 1] != states[rep, site, 1]
                        or states[s, site, 2] != states[rep, site, 2]
                    ):
                        s1 = site
                        found = site
                        break
                if s1 == s0:
                    break
            s0 += block
        out_diff[g] = found


def _ranks_from_final_ties(n: int, order: np.ndarray, final_ties: list[tuple[int, int]]) -> np.ndarray:
    tied_prev = np.zeros(n, dtype=np.bool_)
    for lo, hi in final_ties:
        tied_prev[lo + 1 : hi] = True
    ranks = np.empty(n, dtype=np.int64)
    rank = 0
    for j in range(n):
        if j and not tied_prev[j]:
            rank += 1
        ranks[order[j]] = rank
    return ranks


def _ro_int64(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if out.flags.writeable:
        out = out.view()
        out.flags.writeable = False
    return out


def _evidence_ranks_lazy(C):
    """Exact lexicographic ``_evidence_ranks`` for a ``LazyAncestryChild`` without materializing ``[N, M, width]``."""
    n, m, width = (int(d) for d in C.shape)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if m == 0 or width == 0:
        return np.zeros(n, dtype=np.int64)
    head_budget = min(_LAZY_RANK_HEAD_BYTES, max(1, int(_rel_params.ANCESTRY_CHUNK_BYTES)))
    has_inputs = (
        hasattr(C, "scaled")
        and hasattr(C, "states")
        and hasattr(C, "observed")
        and isinstance(C.scaled, np.ndarray)
        and isinstance(C.states, np.ndarray)
        and isinstance(C.observed, np.ndarray)
        and C.scaled.ndim == 3
        and C.states.ndim == 3
        and C.observed.ndim == 2
        and C.scaled.shape[:2] == (n, m)
        and C.states.shape[:2] == (n, m)
        and C.observed.shape == (n, m)
    )
    if has_inputs:
        scaled_ro = C.scaled
        if scaled_ro.flags.writeable:
            scaled_ro = scaled_ro.view()
            scaled_ro.flags.writeable = False
        states_ro = C.states
        if states_ro.flags.writeable:
            states_ro = states_ro.view()
            states_ro.flags.writeable = False
        obs_ro = C.observed
        if obs_ro.flags.writeable:
            obs_ro = obs_ro.view()
            obs_ro.flags.writeable = False

    order = np.arange(n, dtype=np.int64)
    row_of = np.empty(n, dtype=np.int64)
    out_starts = np.empty(n, dtype=np.int64)
    out_ends = np.empty(n, dtype=np.int64)
    # Active tied groups: (lo, hi, cur_site, step_w, input_checked).
    # Initial probe uses a small site window (<= 4 sites) so distinct samples finish in one minimal read.
    init_step = min(m, max(1, min(4, head_budget // max(1, n * width * 8))))
    active: list[tuple[int, int, int, int, bool]] = [(0, n, 0, init_step, not has_inputs)]
    final_ties: list[tuple[int, int]] = []
    while active:
        if has_inputs:
            need_idx = [i for i, item in enumerate(active) if not item[4]]
            if need_idx:
                gs = np.asarray([active[i][0] for i in need_idx], dtype=np.int64)
                ge = np.asarray([active[i][1] for i in need_idx], dtype=np.int64)
                gc = np.asarray([active[i][2] for i in need_idx], dtype=np.int64)
                diffs = np.empty(len(need_idx), dtype=np.int64)
                ord_ro = order.view()
                ord_ro.flags.writeable = False
                with bounded_team(len(need_idx)):
                    _find_first_input_diff(
                        scaled_ro, states_ro, obs_ro, ord_ro,
                        _ro_int64(gs), _ro_int64(ge), _ro_int64(gc), m, diffs,
                    )
                for idx_pos, diff_site in zip(need_idx, diffs.tolist(), strict=True):
                    lo, hi, _cur, step_w, _ = active[idx_pos]
                    active[idx_pos] = (lo, hi, diff_site, step_w, True)
            next_active: list[tuple[int, int, int, int, bool]] = []
            for item in active:
                if item[2] >= m:
                    final_ties.append((item[0], item[1]))
                else:
                    next_active.append(item)
            active = next_active
            if not active:
                break
        # Group active groups sharing the smallest cur_site so identical-prefix batches execute in one call.
        min_site = min(item[2] for item in active)
        bucket: list[tuple[int, int, int, int, bool]] = []
        rest: list[tuple[int, int, int, int, bool]] = []
        for item in active:
            if item[2] == min_site:
                bucket.append(item)
            else:
                rest.append(item)
        active = rest
        n_active_samples = sum(hi - lo for lo, hi, _, _, _ in bucket)
        max_step = max(1, head_budget // max(1, n_active_samples * width * 8))
        want_step = min(max(item[3] for item in bucket), max_step)
        w = min(m - min_site, max(1, want_step))
        sample_ids = np.empty(n_active_samples, dtype=np.int64)
        g_starts = np.empty(len(bucket), dtype=np.int64)
        g_ends = np.empty(len(bucket), dtype=np.int64)
        pos = 0
        for gi, (lo, hi, _, _, _) in enumerate(bucket):
            g_starts[gi] = lo
            g_ends[gi] = hi
            k = hi - lo
            sample_ids[pos : pos + k] = order[lo:hi]
            row_of[order[lo:hi]] = np.arange(pos, pos + k, dtype=np.int64)
            pos += k
        chunk = np.empty((n_active_samples, w, width), dtype=np.float64)
        C.fill_family_sums(
            np.arange(n_active_samples + 1, dtype=np.int64), sample_ids, min_site, min_site + w, chunk
        )
        mat = chunk.reshape(n_active_samples, w * width)
        mat_ro = mat.view()
        mat_ro.flags.writeable = False
        n_surv = int(
            _refine_chunk_groups(
                mat_ro, order, _ro_int64(row_of), _ro_int64(g_starts), _ro_int64(g_ends),
                len(bucket), out_starts, out_ends,
            )
        )
        next_site = min_site + w
        next_step = min(max_step, max(4, w * 4))
        for si in range(n_surv):
            slo = int(out_starts[si])
            shi = int(out_ends[si])
            if next_site >= m:
                final_ties.append((slo, shi))
            else:
                active.append((slo, shi, next_site, next_step, not has_inputs))
    return _ranks_from_final_ties(n, order, final_ties)


def _evidence_ranks(C):
    """Exact lexicographic order of the sample's own retained child-term vector, computed once per fit.

    Terms depend only on that sample's normalised GLs and observed mask, never the cohort allele frequency.
    Production term vectors use the contig search coding, so their numeric lexicographic
    order is invariant to exchanging REF and ALT. Compare in site/parent-genotype order,
    in bounded chunks to stop at the first difference.
    Unlike a digest order, this does not scramble unrelated samples when an upstream fit changes a last bit.
    Equal vectors share a rank: identities within that evidence class are interchangeable, so outputs are
    defined up to their permutation. No name or axis index is appended, and no likelihood tolerance or
    rounding enters the evidence comparison. Canonical member order also fixes restoration's reduction order.
    """
    if getattr(C, "is_lazy_ancestry", False):
        return _evidence_ranks_lazy(C)
    n = len(C)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    vectors = np.ascontiguousarray(C, dtype=np.float64).reshape(n, -1)
    if vectors.shape[1] == 0:
        return np.zeros(n, dtype=np.int64)
    mat_ro = vectors.view()
    mat_ro.flags.writeable = False
    order = np.arange(n, dtype=np.int64)
    row_of = _ro_int64(np.arange(n, dtype=np.int64))
    g_starts = _ro_int64(np.array([0], dtype=np.int64))
    g_ends = _ro_int64(np.array([n], dtype=np.int64))
    out_starts = np.empty(n, dtype=np.int64)
    out_ends = np.empty(n, dtype=np.int64)
    n_surv = int(_refine_chunk_groups(mat_ro, order, row_of, g_starts, g_ends, 1, out_starts, out_ends))
    final_ties = [(int(out_starts[i]), int(out_ends[i])) for i in range(n_surv)]
    return _ranks_from_final_ties(n, order, final_ties)


def _top(gains, keys, tolerance: float) -> int:
    """Index of the largest gain (NaN: not a candidate). Gains within the tolerance of it tie, and the tie goes to the
    largest content key, so the choice follows the data, not sample names or input order."""
    tied = np.flatnonzero(gains >= np.nanmax(gains) - tolerance)
    return int(max(tied, key=lambda j: keys[j]))


def _top_keyed(gains, key, tolerance: float) -> int:
    """_top with the content keys evaluated for the tied gains only (key(j): candidate j's key)."""
    tied = np.flatnonzero(gains >= np.nanmax(gains) - tolerance)
    return int(tied[0]) if len(tied) == 1 else int(max(tied, key=key))


def _ranked(offers, key, tolerance: float):
    """``offers`` (gain first) in decreasing gain. Gains within the tolerance of a run's first gain tie, and are
    ordered by ``key`` (content), not by sample or family index."""
    offers = sorted(offers, key=lambda offer: -offer[0])
    out, start = [], 0
    while start < len(offers):
        stop = start + 1
        while stop < len(offers) and offers[stop][0] >= offers[start][0] - tolerance:
            stop += 1
        out.extend(sorted(offers[start:stop], key=key, reverse=True))
        start = stop
    return out


__all__ = []
