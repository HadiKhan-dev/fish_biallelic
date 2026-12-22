"""Content orders of founder paths and panels, shared by the join and refinement.

Owns canonical founder-path ordering and vectorised path tie classes, not search or storage.
Method: docs/methods/refinement.md#rs09 and #rs12; docs/methods/assembly.md#u14.
"""

import numpy as np

from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.kernels import kernel
from haplotype_reconstruction.core.ties import (
    SharedCounter,
    add_decision,
    census,
    motion,
    quantum,
    truncate,
)

from .refinement.overloads import overloads_for


@kernel(overloads="i32[2]:?|i64[2]:?", cache=True, nogil=True)
def _lex_mergesort_paths(paths):
    """Stable bottom-up mergesort returning int64[n] lexicographic row order with early exit on first differing column."""
    n = paths.shape[0]
    ncols = paths.shape[1]
    order = np.arange(n, dtype=np.int64)
    if n <= 1 or ncols == 0:
        return order
    buf = np.empty(n, dtype=np.int64)
    width = 1
    while width < n:
        step = width * 2
        for lo in range(0, n, step):
            mid = lo + width
            if mid >= n:
                for p in range(lo, n):
                    buf[p] = order[p]
                continue
            hi = lo + step
            if hi > n:
                hi = n
            # Fast-path when already ordered across the merge seam.
            a_last = order[mid - 1]
            b_first = order[mid]
            already = True
            for c in range(ncols):
                va = paths[a_last, c]
                vb = paths[b_first, c]
                if va != vb:
                    already = va < vb
                    break
            if already:
                for p in range(lo, hi):
                    buf[p] = order[p]
                continue
            i = lo
            j = mid
            k = lo
            while i < mid and j < hi:
                ia = order[i]
                ib = order[j]
                take_a = True
                for c in range(ncols):
                    va = paths[ia, c]
                    vb = paths[ib, c]
                    if va != vb:
                        take_a = va < vb
                        break
                if take_a:
                    buf[k] = ia
                    i += 1
                else:
                    buf[k] = ib
                    j += 1
                k += 1
            while i < mid:
                buf[k] = order[i]
                i += 1
                k += 1
            while j < hi:
                buf[k] = order[j]
                j += 1
                k += 1
        order, buf = buf, order
        width = step
    return order


@kernel(overloads="f64[1]:?, i64[2]:?", cache=True, nogil=True)
def _lex_mergesort_values_paths(signed, paths):
    """Stable bottom-up mergesort by (signed[i], paths[i, :]) ascending with early exit on first differing column."""
    n = len(signed)
    ncols = paths.shape[1]
    order = np.arange(n, dtype=np.int64)
    if n <= 1:
        return order
    buf = np.empty(n, dtype=np.int64)
    width = 1
    while width < n:
        step = width * 2
        for lo in range(0, n, step):
            mid = lo + width
            if mid >= n:
                for p in range(lo, n):
                    buf[p] = order[p]
                continue
            hi = lo + step
            if hi > n:
                hi = n
            a_last = order[mid - 1]
            b_first = order[mid]
            sa = signed[a_last]
            sb = signed[b_first]
            if sa < sb:
                already = True
            elif sa > sb:
                already = False
            else:
                already = True
                for c in range(ncols):
                    va = paths[a_last, c]
                    vb = paths[b_first, c]
                    if va != vb:
                        already = va < vb
                        break
            if already:
                for p in range(lo, hi):
                    buf[p] = order[p]
                continue
            i = lo
            j = mid
            k = lo
            while i < mid and j < hi:
                ia = order[i]
                ib = order[j]
                va_s = signed[ia]
                vb_s = signed[ib]
                if va_s < vb_s:
                    take_a = True
                elif va_s > vb_s:
                    take_a = False
                else:
                    take_a = True
                    for c in range(ncols):
                        va = paths[ia, c]
                        vb = paths[ib, c]
                        if va != vb:
                            take_a = va < vb
                            break
                if take_a:
                    buf[k] = ia
                    i += 1
                else:
                    buf[k] = ib
                    j += 1
                k += 1
            while i < mid:
                buf[k] = order[i]
                i += 1
                k += 1
            while j < hi:
                buf[k] = order[j]
                j += 1
                k += 1
        order, buf = buf, order
        width = step
    return order


@kernel(overloads="i64[1]:?, i64[1]:?, i64[2]:?, b", cache=True, nogil=True)
def _lex_mergesort_classes_paths(exact, classes, paths, reverse):
    """Stable sort of ``exact`` by ``(classes[idx], (+/-)paths[idx, :])`` preserving ``exact`` order on equal rows."""
    n = len(exact)
    ncols = paths.shape[1]
    order = np.empty(n, dtype=np.int64)
    for i in range(n):
        order[i] = exact[i]
    if n <= 1 or ncols == 0:
        return order
    # Check if classes[order] is already non-decreasing (guaranteed by _class_membership) to sort only tied runs.
    monotonic = True
    prev_c = classes[order[0]]
    for i in range(1, n):
        cur_c = classes[order[i]]
        if cur_c < prev_c:
            monotonic = False
            break
        prev_c = cur_c
    if monotonic:
        # Sort each contiguous class run of size >= 2 in place using a bounded slice scratch buffer.
        max_run = 1
        r0 = 0
        while r0 < n:
            c0 = classes[order[r0]]
            r1 = r0 + 1
            while r1 < n and classes[order[r1]] == c0:
                r1 += 1
            if r1 - r0 > max_run:
                max_run = r1 - r0
            r0 = r1
        if max_run <= 1:
            return order
        src = np.empty(max_run, dtype=np.int64)
        dst = np.empty(max_run, dtype=np.int64)
        r0 = 0
        while r0 < n:
            c0 = classes[order[r0]]
            r1 = r0 + 1
            while r1 < n and classes[order[r1]] == c0:
                r1 += 1
            m = r1 - r0
            if m > 1:
                for t in range(m):
                    src[t] = order[r0 + t]
                width = 1
                while width < m:
                    step = width * 2
                    for lo in range(0, m, step):
                        mid = lo + width
                        if mid >= m:
                            for p in range(lo, m):
                                dst[p] = src[p]
                            continue
                        hi = lo + step
                        if hi > m:
                            hi = m
                        i = lo
                        j = mid
                        k = lo
                        while i < mid and j < hi:
                            ia = src[i]
                            ib = src[j]
                            take_a = True
                            for col in range(ncols):
                                va = paths[ia, col]
                                vb = paths[ib, col]
                                if va != vb:
                                    take_a = (va > vb) if reverse else (va < vb)
                                    break
                            if take_a:
                                dst[k] = ia
                                i += 1
                            else:
                                dst[k] = ib
                                j += 1
                            k += 1
                        while i < mid:
                            dst[k] = src[i]
                            i += 1
                            k += 1
                        while j < hi:
                            dst[k] = src[j]
                            j += 1
                            k += 1
                    src, dst = dst, src
                    width = step
                for t in range(m):
                    order[r0 + t] = src[t]
            r0 = r1
        return order
    buf = np.empty(n, dtype=np.int64)
    width = 1
    while width < n:
        step = width * 2
        for lo in range(0, n, step):
            mid = lo + width
            if mid >= n:
                for p in range(lo, n):
                    buf[p] = order[p]
                continue
            hi = lo + step
            if hi > n:
                hi = n
            i = lo
            j = mid
            k = lo
            while i < mid and j < hi:
                ia = order[i]
                ib = order[j]
                ca = classes[ia]
                cb = classes[ib]
                if ca < cb:
                    take_a = True
                elif ca > cb:
                    take_a = False
                else:
                    take_a = True
                    for col in range(ncols):
                        va = paths[ia, col]
                        vb = paths[ib, col]
                        if va != vb:
                            take_a = (va > vb) if reverse else (va < vb)
                            break
                if take_a:
                    buf[k] = ia
                    i += 1
                else:
                    buf[k] = ib
                    j += 1
                k += 1
            while i < mid:
                buf[k] = order[i]
                i += 1
                k += 1
            while j < hi:
                buf[k] = order[j]
                j += 1
                k += 1
        order, buf = buf, order
        width = step
    return order


def canonical_order(rows) -> np.ndarray:
    """int64[K] permutation putting the rows of an int matrix (K x B) in lexicographic order (stable)."""
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[0] < 2:
        return np.arange(rows.shape[0] if rows.ndim else 0, dtype=np.int64)
    if rows.dtype in (np.int32, np.int64):
        return _lex_mergesort_paths(np.ascontiguousarray(rows))
    return _lex_mergesort_paths(np.ascontiguousarray(rows, dtype=np.int64))


def canonical_rows(rows) -> tuple[np.ndarray, np.ndarray]:
    """(rows in canonical order, the permutation used: canonical[i] = rows[order[i]])."""
    rows = np.asarray(rows)
    order = canonical_order(rows)
    return np.ascontiguousarray(rows[order]), order


def path_key(path) -> tuple:
    """Exact content key of one founder path (its row indices)."""
    return tuple(int(row) for row in path)


def panel_key(panel) -> tuple:
    """Exact content key of a panel: its paths as sorted tuples (multiplicity kept)."""
    return tuple(sorted(path_key(path) for path in panel))


__all__ = [
    "canonical_order",
    "canonical_rows",
    "path_key",
    "panel_key",
    "quantum",
    "motion",
    "add_decision",
    "census",
    "truncate",
    "SharedCounter",
]


@kernel(overloads=overloads_for(__name__, "_virtual_cmp"), cache=True, nogil=True)
def _virtual_cmp(X, p, f1, f2, g1, g2):
    """Lexicographic comparison (-1, 0, 1) of two virtual founder paths: path(u, v) = X[u, :p], X[v, p:]."""
    for x in range(X.shape[1]):
        a = X[f1, x] if x < p else X[f2, x]
        b = X[g1, x] if x < p else X[g2, x]
        if a != b:
            return -1 if a < b else 1
    return 0


@kernel(overloads=overloads_for(__name__, "_exchange_cmp"), cache=True, nogil=True)
def _exchange_cmp(X, p, a1, b1, a2, b2, reverse):
    """Content order of two suffix exchanges at junction p: their resulting pairs of founder paths (each pair
    sorted, smaller path first) compared lexicographically; inverted under the convention reversal."""
    if _virtual_cmp(X, p, a1, b1, b1, a1) <= 0:
        l1a, l1b, h1a, h1b = a1, b1, b1, a1
    else:
        l1a, l1b, h1a, h1b = b1, a1, a1, b1
    if _virtual_cmp(X, p, a2, b2, b2, a2) <= 0:
        l2a, l2b, h2a, h2b = a2, b2, b2, a2
    else:
        l2a, l2b, h2a, h2b = b2, a2, a2, b2
    c = _virtual_cmp(X, p, l1a, l1b, l2a, l2b)
    if c == 0:
        c = _virtual_cmp(X, p, h1a, h1b, h2a, h2b)
    return -c if reverse else c


@kernel(overloads=overloads_for(__name__, "_exchange_winner"), cache=True, nogil=True)
def _exchange_winner(gains, pa, pb, X, p, q, floor, reverse):
    """The chosen suffix exchange among those with gain > floor: the best leader-anchored tie class of the exact
    gains (best - value <= q, span <= q by construction), inside it the content-smallest exchange (_exchange_cmp).
    Returns (index or -1, class size, wide=False)."""
    # L3: equal values and equal resulting paths keep pair enumeration order.
    # This final stable order is independent of NumPy/Numba quicksort internals.
    n = len(gains)
    eligible = np.empty(n, np.int64)
    m = 0
    for i in range(n):
        if gains[i] > floor:
            eligible[m] = i
            m += 1
    if m == 0:
        return -1, 0, False
    values = np.empty(m)
    for t in range(m):
        values[t] = -gains[eligible[t]]
    order = eligible[np.argsort(values, kind="mergesort")]
    best = gains[order[0]]
    size = 1
    while size < m:
        value = gains[order[size]]
        if value != best and not (best - value <= q):
            break
        size += 1
    wide = False
    winner = order[0]
    for t in range(1, size):
        i = order[t]
        if _exchange_cmp(X, p, pa[i], pb[i], pa[winner], pb[winner], reverse) < 0:
            winner = i
    return winner, size, wide


@kernel(overloads=overloads_for(__name__, "_move_cmp"), cache=True, nogil=True)
def _move_cmp(X, cand_rows, k1, a1, c1, r1, i1, k2, a2, c2, r2, i2, reverse):
    """Content order of two content moves: the moved founder's resulting path (rows cand_rows[r:] on blocks
    [a, c), its current rows elsewhere), then the founder slot, then proposal order."""
    c = 0
    for x in range(X.shape[1]):
        u = cand_rows[r1 + x - a1] if a1 <= x < c1 else X[k1, x]
        v = cand_rows[r2 + x - a2] if a2 <= x < c2 else X[k2, x]
        if u != v:
            c = -1 if u < v else 1
            break
    if c == 0 and k1 != k2:
        c = -1 if k1 < k2 else 1
    if c == 0 and i1 != i2:
        c = -1 if i1 < i2 else 1
    return -c if reverse else c


def sort_panel(panel) -> list:
    """A panel (sequence of path tuples) in canonical order."""
    return sorted(path_key(path) for path in panel)


def path_codes(paths) -> np.ndarray | None:
    """int64[n] mixed-radix codes of the rows of an int matrix whose numeric order is the rows' lexicographic
    order (each column shifted by its minimum, radix its range; the first column most significant), or None
    when the product of the ranges does not fit below 2^62 (callers then sort by the columns)."""
    paths = np.asarray(paths, dtype=np.int64)
    if paths.ndim != 2 or paths.shape[0] == 0:
        return np.zeros(paths.shape[0] if paths.ndim else 0, dtype=np.int64)
    low = paths.min(axis=0)
    ranges = paths.max(axis=0) - low + 1
    total = 1
    limit = 1 << 62
    for value in ranges.tolist():
        total *= int(value)
        if total >= limit:
            return None
    codes = np.zeros(paths.shape[0], dtype=np.int64)
    for column in range(paths.shape[1]):
        codes *= ranges[column]
        codes += paths[:, column] - low[column]
    return codes


def path_class_order(
    values,
    paths,
    quantum_value: float,
    *,
    descending: bool = False,
    motion_value: float | None = None,
    reverse: bool = False,
):
    """Vectorised leader-anchored tie classes of ``values`` with the lexicographic ``paths`` (int[n, B]) as
    content keys, matching core.ties.tie_classes (leader-anchored balls v - v_leader <= q, span <= q by
    construction, content order inside each class, wide = 0).

    Returns (order int64[n] in decision order, classes int64[n] per element (0 = best), wide classes, boundary gaps)."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), 0, ()
    paths = np.asarray(paths, dtype=np.int64).reshape(n, -1)
    if np.isnan(values).any():
        raise ValueError("tie classes of NaN are undefined")
    q = float(quantum_value)
    if not np.isfinite(q) or q <= 0.0:
        raise ValueError("the tie quantum must be positive and finite")
    sign = -1.0 if descending else 1.0
    signed = np.ascontiguousarray(sign * values, dtype=np.float64)
    paths_c = np.ascontiguousarray(paths, dtype=np.int64)
    # Direct early-exit lexicographic mergesort avoids both mixed-radix overflow and B-pass np.lexsort scans,
    # keeping exact stable order regardless of how many block columns vary.
    exact = _lex_mergesort_values_paths(signed, paths_c)
    classes, spans_array, boundary_arr = ties._class_membership(
        values,
        exact,
        sign,
        q,
        0.0 if motion_value is None else ties.BOUNDARY_GUARD * float(motion_value),
        motion_value is not None,
    )
    if len(spans_array) == n:
        order = exact
    else:
        # Content order inside a class: lexicographic paths, reversed under the convention
        # reversal; classes are not reversed.
        order = _lex_mergesort_classes_paths(exact, np.ascontiguousarray(classes, dtype=np.int64), paths_c, bool(reverse))
    return order.astype(np.int64), classes, 0, tuple(boundary_arr.tolist())


def linkage_order(result: ties.TieClasses, links, contents, kind: str = "beam", *, reverse: bool = False) -> list:
    """Decision order of a tie-class decision with a data criterion inside the classes : inside every
    class of ``result`` (not wider than WIDE_CLASS_QUANTA x q; those keep value order) the members are ordered by
    tie classes of ``links`` (descending; quantum ``kind`` at the largest |link| of the class) and only then by the
    content key (reversed under the convention reversal). links: the batch linker's log-probability of each
    candidate's paths (join/beam.path_linkage), the population linkage the sample likelihood could not use to
    separate them. Returns element indices in decision order; symmetric_members(result, links) tells whether
    the winner was still decided by content (a fully symmetric tie, counted and flagged by the callers)."""
    order = [int(i) for i in result.order]
    if links is None or len(order) < 2:
        return order
    classes = result.classes
    out = []
    start = 0
    while start < len(order):
        c = int(classes[order[start]])
        end = start
        while end < len(order) and int(classes[order[end]]) == c:
            end += 1
        members = order[start:end]
        wide = float(result.spans[c]) > ties.WIDE_CLASS_QUANTA * float(result.quantum)
        if len(members) > 1 and not wide:
            values = [float(links[m]) for m in members]
            finite = [abs(v) for v in values if np.isfinite(v)]
            sub = ties.tie_classes(
                values,
                quantum(kind, max(finite) if finite else 0.0),
                content=[contents[m] for m in members],
                descending=True,
                reverse=reverse,
            )
            members = [members[k] for k in sub.order]
        out.extend(members)
        start = end
    return out


def symmetric_members(
    result: ties.TieClasses,
    links,
    kind: str = "beam",
    *,
    contents=None,
    reverse: bool = False,
) -> list:
    """The elements a tie-class decision's winner is still tied with once the data criteria are used: the members
    of its class (not wider than WIDE_CLASS_QUANTA x q) that are also tied with it on the linker score (all of them
    without links). Empty when the data decide. A non-empty list is a fully symmetric decision, decided by the
    content key (counted as kind "<decision>.symmetric" with alternatives released in the events)."""
    if not result.tied_winner:
        return []
    c = int(result.classes[result.winner])
    if float(result.spans[c]) > ties.WIDE_CLASS_QUANTA * float(result.quantum):
        return []
    members = [int(i) for i in result.members(c)]
    if links is None:
        return members
    values = [float(links[m]) for m in members]
    finite = [abs(v) for v in values if np.isfinite(v)]
    sub = ties.tie_classes(
        values,
        quantum(kind, max(finite) if finite else 0.0),
        content=None if contents is None else [contents[m] for m in members],
        descending=True,
        reverse=reverse,
    )
    if not sub.tied_winner:
        return []
    sub_c = int(sub.classes[sub.winner])
    if float(sub.spans[sub_c]) > ties.WIDE_CLASS_QUANTA * float(sub.quantum):
        return []
    return [members[k] for k in sub.members(sub_c)]


__all__ += ["sort_panel", "path_codes", "path_class_order", "linkage_order", "symmetric_members"]
